//! Deterministic virtual-time simulation network for [`PeerNet`] and `agora/boundary/2`.
//!
//! Runs the exact production `SpartaDispatcher`, `elect`, `execute`, `follow`,
//! `boundary::serve`, `boundary::fetch`, `ByteBudget`, [`ProgressTable`],
//! [`StageSchedule`](crate::net::protocol::scheduling::StageSchedule),
//! [`ObserverDirectory`], [`SentinelGate`], and
//! [`BanTable`](crate::net::protocol::sentinel::BanTable) over in-memory QUIC-semantics
//! byte pipes with domain-separated seeded PRNG streams, multi-stage per-endpoint
//! multiplexing, deterministic CPU execution, configurable latency/jitter, gossip
//! drops, live partitions, mid-stream cuts, bit-flips, and flow-control stalls.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering::SeqCst},
    },
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use tokio::{
    sync::{mpsc, oneshot, watch},
    task::JoinSet,
    time::{Instant, sleep, sleep_until},
};
use tokio_util::sync::CancellationToken;

pub use crate::net::transport::budget::Lane;
#[cfg(any(test, feature = "test-hooks"))]
use crate::{
    core::server::stage_worker::{
        FallbackAdmission, FallbackForwardOut, FallbackSession, StageWorker, WorkerLimits,
    },
    models::{
        pipeline::Pipeline,
        spec::{ModelSpec, TokenSpec},
        stage::StageModule,
    },
    net::transport::pipeline::drive_attempt as pipeline_drive,
};
use crate::{
    core::server::{
        owner::AuthorizeCommit,
        stage_worker::{AttemptCancel, OwnedStageInput, WorkerMetrics},
    },
    data::{CorpusId, DocumentCoordinate},
    models::spec::{Digest, ImageStamp, LoadScope, StageId},
    net::{
        protocol::{
            AveragingMode, GroupId, PeerId, RunId,
            all_reduce::Evidence,
            boundary::{BoundaryRequest, RequestBody},
            ledger::{
                AttestationKey, PeerLedgerStats, ReceiptAttestation, ReceiptKey, WorkLedger,
                WorkReceipt,
            },
            matchmaking::{GroupInfo, JoinGroupReq, RoundLimits},
            observer::{
                DocOrder, ObserverDirectory, ObserverFact, ObserverRecordV1, encode_observer,
            },
            pipeline::{
                Attempt, Control as PipelineControl, OpenBody as PipelineOpenBody,
                PIPELINE_GUARDED_ALPN, Summary, sign_open, split_signature,
                verify_open_proof_version,
            },
            pipeline_directory::{
                PipelineDirectory, PipelineFact, PipelineRecordV1, RoutePin, encode_pipeline_record,
            },
            pipeline_sentinel::PipelineSentinelMetrics,
            progress::{Event, LocalProgress, ProgressTable, StageProgress},
            quarantine::{QuarantineTable, QuarantineVote},
            scheduling::{Remotes, RoundLease, SeekingGuard, StageControl},
            sentinel::{Accusation, SentinelConfig, SentinelGate, SentinelMode},
        },
        transport::{
            OrgStore, TransferStats,
            boundary::{
                ArtifactPermit, BoundaryLimits, BoundaryNet, BulkAdmission, ExpectedBoundary,
                FrozenArtifact, InlineBoundaryIo, SelectedSnapshot, SharedCatalog,
                VerifiedDownload, build_frozen_artifact, fetch as boundary_fetch,
                serve as boundary_serve,
            },
            budget::ByteBudget,
            io::{
                CpuExecutor, Membership, ObserverOrg, Organization, PeerNet, PipelineNet,
                PipelineOrg, RecvHalf, SendHalf, SpartaNet, StreamTransport,
            },
            pipeline::{
                AttemptReport, OwnerAttemptHandle, PipelineConfig, PipelineOwnerPort,
                PipelineSharedState, PortForwardOut, ServeEdgeError, serve_edge as pipeline_serve,
            },
            streams::{self, SpartaDispatcher},
        },
    },
    tch::{ApplyKind, Sparta, WireCodec},
};

const DEFAULT_WINDOW: usize = 256 * 1024;
/// Largest QUIC variable-length integer used for application error codes.
const MAX_CODE: u64 = (1 << 62) - 1;
/// Deterministic virtual Unix epoch base (microseconds) for directory freshness checks.
const VIRTUAL_UNIX_BASE_US: u64 = 1_700_000_000_000_000;

/// Deterministic SplitMix64 PRNG for reproducible simulation schedules and faults.
#[derive(Clone, Debug)]
pub struct SimRng(u64);

impl SimRng {
    /// Creates a new PRNG from `seed`.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Generates the next pseudo-random `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Generates an unbiased uniform value in `[0, upper)` via rejection sampling
    /// (returns `0` when `upper <= 1`).
    pub fn gen_range(&mut self, upper: u64) -> u64 {
        if upper <= 1 {
            return 0;
        }
        let zone = u64::MAX - (u64::MAX % upper);
        loop {
            let v = self.next_u64();
            if v < zone {
                return v % upper;
            }
        }
    }

    /// Returns `true` with probability `prob` in `[0.0, 1.0]`.
    pub fn chance(&mut self, prob: f64) -> bool {
        if !prob.is_finite() || prob <= 0.0 {
            return false;
        }
        if prob >= 1.0 {
            return true;
        }
        let unit = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        unit < prob
    }
}

/// Application protocol tag for simulated streams and targeted fault injection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimProtocol {
    /// `agora/sparta/2` matchmaking, reduction, and Observer follow streams.
    Sparta,
    /// `agora/boundary/2` checkpoint bootstrap streams.
    Boundary,
    /// `agora/pipeline/1` Partial Trainer / Fallback forward-backward-commit RPC streams.
    Pipeline,
}

/// Stream half direction for targeted fault injection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Direction {
    /// Client/initiator -> server/responder stream half.
    Request,
    /// Server/responder -> client/initiator stream half.
    Response,
}

/// Deterministic fault injected on matching `(proto, from, to, dir)` simulated stream halves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamFault {
    /// Aborts the stream with reset code 1 once `bytes` have been written.
    CutAt(usize),
    /// XORs the byte at `offset` with `mask` as it traverses the stream.
    FlipAt {
        /// Zero-based byte offset in the stream half.
        offset: usize,
        /// Non-zero bitmask XORed onto the byte at `offset`.
        mask: u8,
    },
    /// Stalls writes once `bytes` have been written until the fault is cleared or aborted.
    StallAt(usize),
}

/// Fault-injection controls for [`SimNetwork`].
#[derive(Clone, Debug)]
pub struct FaultConfig {
    /// Minimum per-message / per-write delivery delay.
    pub min_delay: Duration,
    /// Maximum per-message / per-write delivery delay.
    pub max_delay: Duration,
    /// Probability `[0.0, 1.0]` that a gossip announcement is dropped on a link.
    pub gossip_drop_rate: f64,
    /// Simulated per-stream QUIC receive window in bytes (default 256 KiB).
    pub stream_window: usize,
}

impl FaultConfig {
    /// Validates that latency bounds, drop rate, and flow-control window are sane.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.min_delay <= self.max_delay,
            "min_delay {:?} > max_delay {:?}",
            self.min_delay,
            self.max_delay
        );
        ensure!(
            self.gossip_drop_rate.is_finite() && (0.0..=1.0).contains(&self.gossip_drop_rate),
            "gossip_drop_rate {} must be in [0.0, 1.0]",
            self.gossip_drop_rate
        );
        ensure!(
            self.max_delay.as_nanos() < u128::from(u64::MAX),
            "delay exceeds nanosecond sampler range"
        );
        ensure!(self.stream_window > 0, "stream_window must be > 0");
        Ok(())
    }
}

impl Default for FaultConfig {
    fn default() -> Self {
        Self {
            min_delay: Duration::from_millis(5),
            max_delay: Duration::from_millis(40),
            gossip_drop_rate: 0.0,
            stream_window: DEFAULT_WINDOW,
        }
    }
}

struct PipeState {
    proto: SimProtocol,
    dir: Direction,
    from: PeerId,
    to: PeerId,
    buf: VecDeque<u8>,
    window: usize,
    fin: bool,
    /// All writes commit at delivery, so FIN receipt also acknowledges the data.
    acked: bool,
    eof_delivered: bool,
    reset: Option<u64>,
    stopped: Option<u64>,
    written_total: usize,
    notify: watch::Sender<u64>,
}

impl PipeState {
    fn wake(&self) {
        self.notify.send_modify(|v| *v = v.wrapping_add(1));
    }

    /// A FIN delayed by a partition becomes deliverable when the link wakes.
    fn acknowledge(&mut self, fabric: &FabricState) {
        if self.fin
            && self.reset.is_none()
            && self.stopped.is_none()
            && !fabric.is_link_blocked(self.from, self.to)
        {
            self.acked = true;
        }
        self.wake();
    }

    /// A connection failure cannot undo an acknowledged stream or an earlier stop.
    fn abort(&mut self, code: u64) {
        if !self.acked && self.reset.is_none() && self.stopped.is_none() {
            self.reset = Some(code);
            self.buf.clear();
            self.wake();
        }
    }
}

/// Simulated QUIC send half with flow control, `FIN`, `stopped()`, `reset()`,
/// cancellation-safe write delays, and automatic `FIN` on drop.
pub struct SimSend {
    state: Arc<Mutex<PipeState>>,
    fabric: Arc<FabricState>,
    rx: watch::Receiver<u64>,
    delay: Option<Duration>,
}

/// Simulated QUIC receive half with `stop()` and
/// automatic `STOP_SENDING` on unread drop.
pub struct SimRecv {
    state: Arc<Mutex<PipeState>>,
    fabric: Arc<FabricState>,
    rx: watch::Receiver<u64>,
}

impl Drop for SimSend {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

impl Drop for SimRecv {
    fn drop(&mut self) {
        self.stop(0);
    }
}

fn pipe_pair(
    fabric: Arc<FabricState>,
    proto: SimProtocol,
    dir: Direction,
    from: PeerId,
    to: PeerId,
    window: usize,
    delay: Option<Duration>,
) -> (SimSend, SimRecv) {
    let (notify, rx) = watch::channel(0u64);
    let state = Arc::new(Mutex::new(PipeState {
        proto,
        dir,
        from,
        to,
        buf: VecDeque::new(),
        window: window.max(1),
        fin: false,
        acked: false,
        eof_delivered: false,
        reset: None,
        stopped: None,
        written_total: 0,
        notify,
    }));
    fabric.register_pipe(&state);
    (
        SimSend {
            state: state.clone(),
            fabric: fabric.clone(),
            rx: rx.clone(),
            delay,
        },
        SimRecv { state, fabric, rx },
    )
}

impl SendHalf for SimSend {
    async fn write(&mut self, data: &[u8]) -> Result<usize> {
        if data.is_empty() {
            return Ok(0);
        }
        // A pending write neither consumes flow credit nor exposes bytes.
        // Listen for terminal events even while waiting for delivery latency.
        let mut delivery = None;
        loop {
            let ready_at = {
                let mut s = self.state.lock().unwrap();
                if let Some(code) = s.stopped {
                    bail!("sim stream stopped({code})");
                }
                if let Some(code) = s.reset {
                    bail!("sim stream reset({code})");
                }
                ensure!(!s.fin, "sim write after finish");
                self.rx.mark_unchanged();
                let avail = s.window.saturating_sub(s.buf.len());
                let targeted = self.fabric.stream_fault(s.proto, s.from, s.to, s.dir);
                let legacy_cut = if s.proto == SimProtocol::Sparta && s.dir == Direction::Request {
                    self.fabric.cut_upload(s.from)
                } else {
                    None
                };
                let cut_limit = match (legacy_cut, targeted) {
                    (Some(a), Some(StreamFault::CutAt(b))) => Some(a.min(b)),
                    (Some(a), _) => Some(a),
                    (None, Some(StreamFault::CutAt(b))) => Some(b),
                    (None, _) => None,
                };
                if cut_limit.is_some_and(|n| s.written_total >= n) {
                    s.abort(1);
                    bail!("sim injected mid-stream cut");
                }
                let stall_limit = match targeted {
                    Some(StreamFault::StallAt(n)) => Some(n),
                    _ => None,
                };
                let stalled_now = stall_limit.is_some_and(|n| s.written_total >= n);
                if self.fabric.is_link_blocked(s.from, s.to) || avail == 0 || stalled_now {
                    None
                } else {
                    let at = match delivery {
                        Some(at) => at,
                        None => {
                            let delay = self.delay.unwrap_or_else(|| self.fabric.sample_delay());
                            let at = Instant::now()
                                .checked_add(delay)
                                .context("pipe delay overflow")?;
                            delivery = Some(at);
                            at
                        }
                    };
                    if at <= Instant::now() {
                        let max_by_cut = cut_limit
                            .map(|n| n.saturating_sub(s.written_total))
                            .unwrap_or(usize::MAX);
                        let max_by_stall = stall_limit
                            .map(|n| n.saturating_sub(s.written_total))
                            .unwrap_or(usize::MAX);
                        let n = data.len().min(avail).min(max_by_cut).min(max_by_stall);
                        let start_off = s.written_total;
                        if let Some(StreamFault::FlipAt { offset, mask }) = targeted
                            && offset >= start_off
                            && offset < start_off + n
                        {
                            let mut chunk = data[..n].to_vec();
                            chunk[offset - start_off] ^= mask;
                            s.buf.extend(&chunk);
                        } else {
                            s.buf.extend(&data[..n]);
                        }
                        s.written_total += n;
                        s.wake();
                        return Ok(n);
                    }
                    Some(at)
                }
            };
            if let Some(at) = ready_at {
                tokio::select! {
                    biased;
                    changed = self.rx.changed() => changed?,
                    _ = sleep_until(at) => {}
                }
            } else {
                self.rx.changed().await?;
            }
        }
    }

    fn finish(&mut self) -> Result<()> {
        let mut s = self.state.lock().unwrap();
        if let Some(code) = s.reset {
            bail!("sim stream reset({code})");
        }
        ensure!(!s.fin, "sim stream already finished");
        s.fin = true;
        s.acknowledge(&self.fabric);
        Ok(())
    }

    async fn stopped(&mut self) -> Result<Option<u64>> {
        loop {
            {
                let s = self.state.lock().unwrap();
                if s.acked {
                    return Ok(None);
                }
                if let Some(code) = s.stopped {
                    return Ok(Some(code));
                }
                if let Some(code) = s.reset {
                    bail!("sim stream reset({code})");
                }
                self.rx.mark_unchanged();
            }
            if self.rx.changed().await.is_err() {
                bail!("sim pipe closed");
            }
        }
    }

    fn reset(&mut self, code: u64) {
        let mut s = self.state.lock().unwrap();
        s.abort(code.min(MAX_CODE));
    }
}

impl RecvHalf for SimRecv {
    async fn read(&mut self, dst: &mut [u8]) -> Result<Option<usize>> {
        if dst.is_empty() {
            return Ok(Some(0));
        }
        loop {
            {
                let mut s = self.state.lock().unwrap();
                if let Some(code) = s.reset {
                    bail!("sim stream reset({code})");
                }
                if let Some(code) = s.stopped {
                    bail!("sim recv stopped({code})");
                }
                let blocked = !s.acked && self.fabric.is_link_blocked(s.from, s.to);
                if !blocked {
                    if !s.buf.is_empty() {
                        let n = dst.len().min(s.buf.len());
                        for slot in dst.iter_mut().take(n) {
                            *slot = s.buf.pop_front().unwrap();
                        }
                        s.wake();
                        return Ok(Some(n));
                    }
                    if s.fin {
                        s.eof_delivered = true;
                        s.wake();
                        return Ok(None);
                    }
                }
                self.rx.mark_unchanged();
            }
            if self.rx.changed().await.is_err() {
                bail!("sim pipe closed");
            }
        }
    }

    fn stop(&mut self, code: u64) {
        let mut s = self.state.lock().unwrap();
        if s.reset.is_none() && s.stopped.is_none() && !s.eof_delivered {
            s.stopped = Some(code.min(MAX_CODE));
            s.buf.clear();
            s.wake();
        }
    }
}

struct SimStageState {
    stage_id: u16,
    table: Mutex<ProgressTable<PeerId>>,
    table_tx: watch::Sender<u64>,
    control: StageControl,
    /// Per-stage SENTINEL gate matching production isolation (P1.15).
    sentinel: Arc<Mutex<SentinelGate>>,
    expiry_started: AtomicBool,
}

impl SimStageState {
    /// Expire stale progress independently for this stage on virtual time.
    fn start_expiry(self: &Arc<Self>, endpoint: &Arc<SimEndpointState>, origin: Instant) {
        if tokio::runtime::Handle::try_current().is_err() || self.expiry_started.swap(true, SeqCst)
        {
            return;
        }
        let weak_stage = Arc::downgrade(self);
        let weak_ep = Arc::downgrade(endpoint);
        let mut changes = self.table_tx.subscribe();
        let mut tasks = endpoint.tasks.lock().unwrap();
        if endpoint.closed.load(SeqCst) {
            return;
        }
        tasks.spawn(async move {
            loop {
                changes.mark_unchanged();
                let (Some(stage), Some(ep)) = (weak_stage.upgrade(), weak_ep.upgrade()) else {
                    return;
                };
                if ep.closed.load(SeqCst) {
                    return;
                }
                let next = stage.table.lock().unwrap().next_expiry(origin.elapsed());
                drop((stage, ep));
                tokio::select! {
                    biased;
                    changed = changes.changed() => if changed.is_err() { return; },
                    _ = sleep_until(origin + next.unwrap_or_default()), if next.is_some() => {
                        let (Some(stage), Some(ep)) = (weak_stage.upgrade(), weak_ep.upgrade()) else {
                            return;
                        };
                        if ep.closed.load(SeqCst) {
                            return;
                        }
                        let effects = stage.table.lock().unwrap().handle(origin.elapsed(), Event::Timer);
                        if effects.table_changed {
                            stage.table_tx.send_modify(|v| *v = v.wrapping_add(1));
                        }
                    }
                }
            }
        });
    }
}

struct SimPipelineServiceState {
    config: PipelineConfig,
    owner: SimOwnerPort,
    shared: Arc<Mutex<PipelineSharedState>>,
    stop: CancellationToken,
    report_tx: Option<mpsc::UnboundedSender<AttemptReport>>,
}

type PinCancelEntry = (u64, AttemptCancel, Option<Arc<dyn Fn() + Send + Sync>>);
type PinCancelMap = Mutex<HashMap<PeerId, Vec<PinCancelEntry>>>;

struct SimEndpointState {
    id: PeerId,
    secret_key: Option<iroh::SecretKey>,
    incarnation: u64,
    dispatcher: Arc<SpartaDispatcher<SimSend, SimRecv>>,
    stages: Mutex<BTreeMap<u16, Arc<SimStageState>>>,
    sentinel_cfg: SentinelConfig,
    org: Mutex<OrgStore<Accusation>>,
    ban_tx: watch::Sender<BTreeSet<PeerId>>,
    ledger: Mutex<SimLedgerStore>,
    quarantine: Mutex<SimQuarantineStore>,
    quarantine_tx: watch::Sender<u64>,
    directory: Mutex<ObserverDirectory>,
    directory_tx: watch::Sender<u64>,
    directory_rows: Mutex<BTreeMap<PeerId, (DocOrder, ObserverRecordV1)>>,
    pipeline_directory: Mutex<PipelineDirectory>,
    pipeline_route_tx: watch::Sender<u64>,
    pipeline_rows: Mutex<BTreeMap<PeerId, (DocOrder, PipelineRecordV1)>>,
    pipeline_service: Mutex<Option<Arc<SimPipelineServiceState>>>,
    pipeline_pin_cancels: PinCancelMap,
    next_pin_cancel_id: AtomicU64,
    next_edge_seq: AtomicU64,
    local_doc_ts: Mutex<u64>,
    boundary_catalog: Mutex<Option<SharedCatalog>>,
    boundary_admission: Arc<BulkAdmission>,
    boundary_limits: Mutex<BoundaryLimits>,
    tasks: Mutex<JoinSet<()>>,
    closed: AtomicBool,
}

#[derive(Default)]
struct SimQuarantineStore {
    table: QuarantineTable,
    votes: BTreeSet<QuarantineVote>,
}

impl SimQuarantineStore {
    fn observe(&mut self, vote: QuarantineVote) -> bool {
        let inserted = self.votes.insert(vote);
        let changed = self.table.observe(vote).changed;
        inserted || changed
    }
}

#[derive(Default)]
struct SimLedgerStore {
    ledger: WorkLedger,
    receipts: BTreeMap<ReceiptKey, WorkReceipt>,
    attestations: BTreeMap<AttestationKey, ReceiptAttestation>,
}

impl SimLedgerStore {
    fn observe_receipt(&mut self, receipt: WorkReceipt) -> bool {
        let key = receipt.key();
        if self.ledger.observe_receipt(receipt.clone()) {
            self.receipts.insert(key, receipt);
            true
        } else {
            false
        }
    }

    fn observe_attestation(&mut self, att: ReceiptAttestation) -> bool {
        let key = att.key();
        if self.ledger.observe_attestation(att.clone()) {
            self.attestations.insert(key, att);
            true
        } else {
            false
        }
    }
}

impl SimEndpointState {
    fn reap_tasks(&self) {
        let mut tasks = self.tasks.lock().unwrap();
        while tasks.try_join_next().is_some() {}
    }

    fn is_banned(&self, peer: &PeerId) -> bool {
        self.org.lock().unwrap().bans.is_banned(peer)
    }

    fn next_doc_timestamp_us(&self, now_us: u64) -> u64 {
        let mut ts = self.local_doc_ts.lock().unwrap();
        let next = (*ts + 1).max(now_us);
        *ts = next;
        next
    }

    fn observe_directory_row(&self, order: DocOrder, rec: ObserverRecordV1, mono_us: u64) -> bool {
        if rec.validate().is_err() {
            return false;
        }
        let changed = self.directory.lock().unwrap().observe_at(
            ObserverFact {
                order,
                record: rec.clone(),
            },
            Some(mono_us),
        );
        if changed {
            self.directory_rows
                .lock()
                .unwrap()
                .insert(rec.peer, (order, rec));
            self.directory_tx.send_modify(|v| *v = v.wrapping_add(1));
        }
        changed
    }

    fn observe_pipeline_row(&self, order: DocOrder, rec: PipelineRecordV1, mono_us: u64) -> bool {
        if rec.validate().is_err() {
            return false;
        }
        let (changed, invalidated) = {
            let mut dir = self.pipeline_directory.lock().unwrap();
            let (c, inv) = dir.observe_at_with_invalidated(
                PipelineFact {
                    order,
                    record: rec.clone(),
                },
                Some(mono_us),
            );
            if c {
                // P2-1: Project cached rows identically to the bounded directory so sync terminates!
                let mut rows = self.pipeline_rows.lock().unwrap();
                rows.insert(rec.peer, (order, rec));
                rows.retain(|peer, _| dir.get(peer).is_some());
            }
            (c, inv)
        };
        if !invalidated.is_empty() {
            self.cancel_pinned_attempts(&invalidated);
        }
        if changed {
            self.pipeline_route_tx
                .send_modify(|v| *v = v.wrapping_add(1));
        }
        changed
    }

    fn cancel_pinned_attempts(&self, peers: &[PeerId]) {
        let mut to_cancel = Vec::new();
        {
            let map = self.pipeline_pin_cancels.lock().unwrap();
            for p in peers {
                if let Some(list) = map.get(p) {
                    for (_, cancel, wake) in list {
                        to_cancel.push((cancel.clone(), wake.clone()));
                    }
                }
            }
        }
        for (cancel, wake) in to_cancel {
            cancel.cancel();
            if let Some(w) = wake {
                w();
            }
        }
    }
}

type StreamFaultKey = (SimProtocol, PeerId, PeerId, Direction);

struct FabricState {
    origin: Instant,
    run_id: RunId,
    default_stage_id: u16,
    rng_groups: Mutex<SimRng>,
    rng_gossip: Mutex<SimRng>,
    rng_latency: Mutex<SimRng>,
    rng_incarnation: Mutex<SimRng>,
    faults: Mutex<FaultConfig>,
    partitioned: Mutex<BTreeSet<(PeerId, PeerId)>>,
    stalled_peers: Mutex<BTreeSet<PeerId>>,
    cut_upload_bytes: Mutex<HashMap<PeerId, usize>>,
    stream_faults: Mutex<HashMap<StreamFaultKey, StreamFault>>,
    pipes: Mutex<Vec<Weak<Mutex<PipeState>>>>,
    endpoints: Mutex<BTreeMap<PeerId, Arc<SimEndpointState>>>,
}

impl FabricState {
    fn elapsed(&self) -> Duration {
        self.origin.elapsed()
    }

    fn unix_now_us(&self) -> u64 {
        VIRTUAL_UNIX_BASE_US
            .saturating_add(self.elapsed().as_micros().min(u128::from(u64::MAX)) as u64)
    }

    fn link_key(a: PeerId, b: PeerId) -> (PeerId, PeerId) {
        if a <= b { (a, b) } else { (b, a) }
    }

    fn is_partitioned(&self, a: PeerId, b: PeerId) -> bool {
        self.partitioned
            .lock()
            .unwrap()
            .contains(&Self::link_key(a, b))
    }

    fn is_link_blocked(&self, a: PeerId, b: PeerId) -> bool {
        if self.is_partitioned(a, b) {
            return true;
        }
        let stalled = self.stalled_peers.lock().unwrap();
        stalled.contains(&a) || stalled.contains(&b)
    }

    fn cut_upload(&self, from: PeerId) -> Option<usize> {
        self.cut_upload_bytes.lock().unwrap().get(&from).copied()
    }

    fn stream_fault(
        &self,
        proto: SimProtocol,
        from: PeerId,
        to: PeerId,
        dir: Direction,
    ) -> Option<StreamFault> {
        self.stream_faults
            .lock()
            .unwrap()
            .get(&(proto, from, to, dir))
            .copied()
    }

    fn register_pipe(&self, pipe: &Arc<Mutex<PipeState>>) {
        let mut pipes = self.pipes.lock().unwrap();
        pipes.retain(|w| w.strong_count() > 0);
        pipes.push(Arc::downgrade(pipe));
    }

    fn wake_all_pipes(&self) {
        let mut pipes = self.pipes.lock().unwrap();
        pipes.retain(|w| {
            if let Some(p) = w.upgrade() {
                p.lock().unwrap().acknowledge(self);
                true
            } else {
                false
            }
        });
    }

    fn abort_pipes_matching(&self, code: u64, pred: impl Fn(PeerId, PeerId) -> bool) {
        let mut pipes = self.pipes.lock().unwrap();
        pipes.retain(|w| {
            if let Some(p) = w.upgrade() {
                let mut s = p.lock().unwrap();
                if pred(s.from, s.to) {
                    s.abort(code);
                }
                true
            } else {
                false
            }
        });
    }

    fn sample_delay(&self) -> Duration {
        let cfg = self.faults.lock().unwrap().clone();
        let min = cfg.min_delay.as_nanos() as u64;
        let max = cfg.max_delay.as_nanos() as u64;
        let extra = self.rng_latency.lock().unwrap().gen_range(max - min + 1);
        Duration::from_nanos(min + extra)
    }

    fn deliver_progress(&self, from: PeerId, record: StageProgress<PeerId>) {
        let drop_rate = self.faults.lock().unwrap().gossip_drop_rate;
        let targets: Vec<Arc<SimEndpointState>> = self
            .endpoints
            .lock()
            .unwrap()
            .values()
            .filter(|n| n.id != from && !n.closed.load(SeqCst))
            .cloned()
            .collect();
        let now = self.elapsed();
        for target in targets {
            if self.is_partitioned(from, target.id) || target.is_banned(&from) {
                continue;
            }
            let Some(stage) = target.stages.lock().unwrap().get(&record.stage_id).cloned() else {
                continue;
            };
            if self.rng_gossip.lock().unwrap().chance(drop_rate) {
                continue;
            }
            let effects = stage
                .table
                .lock()
                .unwrap()
                .handle(now, Event::Received(record.clone()));
            if effects.table_changed {
                stage.table_tx.send_modify(|v| *v = v.wrapping_add(1));
            }
        }
    }

    fn deliver_accusation(&self, from: PeerId, acc: Accusation) {
        let drop_rate = self.faults.lock().unwrap().gossip_drop_rate;
        let targets: Vec<Arc<SimEndpointState>> = self
            .endpoints
            .lock()
            .unwrap()
            .values()
            .filter(|n| n.id != from && !n.closed.load(SeqCst))
            .cloned()
            .collect();
        for target in targets {
            if self.is_partitioned(from, target.id)
                || target.is_banned(&from)
                || self.rng_gossip.lock().unwrap().chance(drop_rate)
            {
                continue;
            }
            self.apply_accusation(&target, &acc);
        }
    }

    fn apply_accusation(&self, node: &SimEndpointState, acc: &Accusation) -> bool {
        if !acc.is_valid() {
            return false;
        }
        let update = node.org.lock().unwrap().observe(acc, acc.clone());
        if let Some(banned) = update.newly_banned {
            node.dispatcher.ban(banned);
            node.directory.lock().unwrap().bump_revocation(banned);
            node.pipeline_directory
                .lock()
                .unwrap()
                .bump_revocation(banned);
            if let Some(svc) = node.pipeline_service.lock().unwrap().as_ref() {
                svc.shared.lock().unwrap().on_peer_banned(banned);
            }
            node.cancel_pinned_attempts(&[banned]);
            node.quarantine_tx.send_modify(|v| *v = v.wrapping_add(1));
            node.directory_tx.send_modify(|v| *v = v.wrapping_add(1));
            node.pipeline_route_tx
                .send_modify(|v| *v = v.wrapping_add(1));
            node.ban_tx.send_modify(|set| {
                set.insert(banned);
            });
            let local_id = node.id;
            self.abort_pipes_matching(2, |a, b| {
                (a == local_id && b == banned) || (a == banned && b == local_id)
            });
            let stages: Vec<Arc<SimStageState>> =
                node.stages.lock().unwrap().values().cloned().collect();
            for st in stages {
                st.table.lock().unwrap().remove_peer(&banned);
                st.table_tx.send_modify(|v| *v = v.wrapping_add(1));
            }
        }
        update.newly_recorded
    }

    fn deliver_receipt(&self, from: PeerId, receipt: WorkReceipt) {
        let drop_rate = self.faults.lock().unwrap().gossip_drop_rate;
        let targets: Vec<Arc<SimEndpointState>> = self
            .endpoints
            .lock()
            .unwrap()
            .values()
            .filter(|n| n.id != from && !n.closed.load(SeqCst))
            .cloned()
            .collect();
        for target in targets {
            if self.is_partitioned(from, target.id)
                || target.is_banned(&from)
                || self.rng_gossip.lock().unwrap().chance(drop_rate)
            {
                continue;
            }
            target
                .ledger
                .lock()
                .unwrap()
                .observe_receipt(receipt.clone());
        }
    }

    fn deliver_attestation(&self, from: PeerId, att: ReceiptAttestation) {
        let drop_rate = self.faults.lock().unwrap().gossip_drop_rate;
        let targets: Vec<Arc<SimEndpointState>> = self
            .endpoints
            .lock()
            .unwrap()
            .values()
            .filter(|n| n.id != from && !n.closed.load(SeqCst))
            .cloned()
            .collect();
        for target in targets {
            if self.is_partitioned(from, target.id)
                || target.is_banned(&from)
                || self.rng_gossip.lock().unwrap().chance(drop_rate)
            {
                continue;
            }
            target
                .ledger
                .lock()
                .unwrap()
                .observe_attestation(att.clone());
        }
    }

    fn deliver_observer(&self, from: PeerId, order: DocOrder, rec: ObserverRecordV1) {
        let drop_rate = self.faults.lock().unwrap().gossip_drop_rate;
        let targets: Vec<Arc<SimEndpointState>> = self
            .endpoints
            .lock()
            .unwrap()
            .values()
            .filter(|n| n.id != from && !n.closed.load(SeqCst))
            .cloned()
            .collect();
        for target in targets {
            if self.is_partitioned(from, target.id)
                || target.is_banned(&from)
                || self.rng_gossip.lock().unwrap().chance(drop_rate)
            {
                continue;
            }
            let mono_us = self.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
            target.observe_directory_row(order, rec.clone(), mono_us);
        }
    }

    fn deliver_pipeline(&self, from: PeerId, order: DocOrder, rec: PipelineRecordV1) {
        let drop_rate = self.faults.lock().unwrap().gossip_drop_rate;
        let targets: Vec<Arc<SimEndpointState>> = self
            .endpoints
            .lock()
            .unwrap()
            .values()
            .filter(|n| n.id != from && !n.closed.load(SeqCst))
            .cloned()
            .collect();
        for target in targets {
            if self.is_partitioned(from, target.id)
                || target.is_banned(&from)
                || self.rng_gossip.lock().unwrap().chance(drop_rate)
            {
                continue;
            }
            let mono_us = self.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
            target.observe_pipeline_row(order, rec.clone(), mono_us);
        }
    }

    fn deliver_quarantine_vote(&self, from: PeerId, vote: QuarantineVote) {
        let drop_rate = self.faults.lock().unwrap().gossip_drop_rate;
        let targets: Vec<Arc<SimEndpointState>> = self
            .endpoints
            .lock()
            .unwrap()
            .values()
            .filter(|n| n.id != from && !n.closed.load(SeqCst))
            .cloned()
            .collect();
        for target in targets {
            if self.is_partitioned(from, target.id)
                || target.is_banned(&from)
                || self.rng_gossip.lock().unwrap().chance(drop_rate)
            {
                continue;
            }
            if target.quarantine.lock().unwrap().observe(vote) {
                target.quarantine_tx.send_modify(|v| *v = v.wrapping_add(1));
            }
        }
    }

    /// Replays per-node organization accusation, work-ledger, observer-directory, pipeline-directory,
    /// and quarantine caches across reachable live neighbors until a pass admits nothing.
    fn replay_org_topic(&self) {
        let drop_rate = self.faults.lock().unwrap().gossip_drop_rate;
        let nodes: Vec<Arc<SimEndpointState>> = self
            .endpoints
            .lock()
            .unwrap()
            .values()
            .filter(|n| !n.closed.load(SeqCst))
            .cloned()
            .collect();
        loop {
            let mut changed = false;
            for src in &nodes {
                let cached: Vec<Accusation> = src
                    .org
                    .lock()
                    .unwrap()
                    .envelopes
                    .values()
                    .cloned()
                    .collect();
                let (receipts, attestations) = {
                    let store = src.ledger.lock().unwrap();
                    (
                        store.receipts.values().cloned().collect::<Vec<_>>(),
                        store.attestations.values().cloned().collect::<Vec<_>>(),
                    )
                };
                let obs_rows: Vec<(DocOrder, ObserverRecordV1)> = src
                    .directory_rows
                    .lock()
                    .unwrap()
                    .values()
                    .cloned()
                    .collect();
                let pipe_rows: Vec<(DocOrder, PipelineRecordV1)> = src
                    .pipeline_rows
                    .lock()
                    .unwrap()
                    .values()
                    .cloned()
                    .collect();
                let q_votes: Vec<QuarantineVote> = src
                    .quarantine
                    .lock()
                    .unwrap()
                    .votes
                    .iter()
                    .copied()
                    .collect();
                if cached.is_empty()
                    && receipts.is_empty()
                    && attestations.is_empty()
                    && obs_rows.is_empty()
                    && pipe_rows.is_empty()
                    && q_votes.is_empty()
                {
                    continue;
                }
                for dst in &nodes {
                    if src.id == dst.id
                        || self.is_partitioned(src.id, dst.id)
                        || dst.is_banned(&src.id)
                    {
                        continue;
                    }
                    for acc in &cached {
                        if !self.rng_gossip.lock().unwrap().chance(drop_rate)
                            && self.apply_accusation(dst, acc)
                        {
                            changed = true;
                        }
                    }
                    for r in &receipts {
                        if !self.rng_gossip.lock().unwrap().chance(drop_rate)
                            && dst.ledger.lock().unwrap().observe_receipt(r.clone())
                        {
                            changed = true;
                        }
                    }
                    for a in &attestations {
                        if !self.rng_gossip.lock().unwrap().chance(drop_rate)
                            && dst.ledger.lock().unwrap().observe_attestation(a.clone())
                        {
                            changed = true;
                        }
                    }
                    let mono_us = self.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
                    for (order, rec) in &obs_rows {
                        if !self.rng_gossip.lock().unwrap().chance(drop_rate)
                            && dst.observe_directory_row(*order, rec.clone(), mono_us)
                        {
                            changed = true;
                        }
                    }
                    for (order, rec) in &pipe_rows {
                        if !self.rng_gossip.lock().unwrap().chance(drop_rate)
                            && dst.observe_pipeline_row(*order, rec.clone(), mono_us)
                        {
                            changed = true;
                        }
                    }
                    for &vote in &q_votes {
                        if !self.rng_gossip.lock().unwrap().chance(drop_rate)
                            && dst.quarantine.lock().unwrap().observe(vote)
                        {
                            dst.quarantine_tx.send_modify(|v| *v = v.wrapping_add(1));
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn broadcast_stage_progress(
        self: &Arc<Self>,
        endpoint: &SimEndpointState,
        stage: &SimStageState,
    ) {
        if endpoint.closed.load(SeqCst) {
            return;
        }
        let now = self.elapsed();
        let progress = stage.control.progress();
        let effects = stage
            .table
            .lock()
            .unwrap()
            .handle(now, Event::Update(progress));
        if effects.table_changed {
            stage.table_tx.send_modify(|v| *v = v.wrapping_add(1));
        }
        if let Some(b) = effects.broadcast {
            let record = StageProgress {
                author: endpoint.id,
                incarnation: b.incarnation,
                sequence: b.sequence,
                address: endpoint.id,
                run_id: self.run_id,
                stage_id: stage.stage_id,
                stage_round: b.progress.stage_round,
                closed_round: b.progress.closed_round,
                since_sync_tokens: b.progress.since_sync_tokens,
                bandwidth_mbps: b.progress.bandwidth_mbps,
                mode: b.progress.mode,
                looking_for_round: b.progress.looking_for_round,
                ghost: b.progress.ghost,
            };
            self.deliver_progress(endpoint.id, record);
        }
    }
}

/// A simulated process with twelve byte lanes totaling 32 MiB. Nodes share
/// capacity and metrics, but each can shut down independently.
#[derive(Clone)]
pub struct SharedBudget(Arc<ByteBudget>);

impl Default for SharedBudget {
    fn default() -> Self {
        Self(Arc::new(ByteBudget::isolated()))
    }
}

impl SharedBudget {
    /// Returns total live bytes, peak bytes and peak concurrent jobs.
    pub fn metrics(&self) -> (usize, usize, usize) {
        self.0.metrics()
    }

    /// Returns how many accumulator reservations encountered contention.
    pub fn accumulator_waits(&self) -> usize {
        self.0.accumulator_waits()
    }

    /// Returns the peak reserved bytes observed on `lane`.
    pub fn lane_peak(&self, lane: Lane) -> usize {
        self.0.lane_peak(lane)
    }
}

/// Shared deterministic simulation fabric connecting multiple [`SimNode`]s.
#[derive(Clone)]
pub struct SimNetwork {
    fabric: Arc<FabricState>,
}

impl SimNetwork {
    /// Creates a new virtual-time simulation network seeded by `seed`.
    ///
    /// # Panics
    ///
    /// Panics if [`FaultConfig::validate`] fails.
    pub fn new(seed: u64, run_id: RunId, stage_id: u16, faults: FaultConfig) -> Self {
        faults
            .validate()
            .expect("invalid FaultConfig passed to SimNetwork::new");
        Self {
            fabric: Arc::new(FabricState {
                origin: Instant::now(),
                run_id,
                default_stage_id: stage_id,
                rng_groups: Mutex::new(SimRng::new(seed ^ 0x1111_2222_3333_4444)),
                rng_gossip: Mutex::new(SimRng::new(seed ^ 0x5555_6666_7777_8888)),
                rng_latency: Mutex::new(SimRng::new(seed ^ 0x9999_AAAA_BBBB_CCCC)),
                rng_incarnation: Mutex::new(SimRng::new(seed ^ 0xDDDD_EEEE_FFFF_0001)),
                faults: Mutex::new(faults),
                partitioned: Mutex::default(),
                stalled_peers: Mutex::default(),
                cut_upload_bytes: Mutex::default(),
                stream_faults: Mutex::default(),
                pipes: Mutex::default(),
                endpoints: Mutex::default(),
            }),
        }
    }

    /// Returns the current deterministic virtual Unix timestamp in microseconds.
    pub fn unix_now_us(&self) -> u64 {
        self.fabric.unix_now_us()
    }

    /// Updates fault-injection configuration dynamically mid-simulation.
    ///
    /// # Panics
    ///
    /// Panics if [`FaultConfig::validate`] fails.
    pub fn set_faults(&self, faults: FaultConfig) {
        faults
            .validate()
            .expect("invalid FaultConfig passed to SimNetwork::set_faults");
        *self.fabric.faults.lock().unwrap() = faults;
    }

    /// Partitions communication (gossip + active/new streams) symmetrically between `a` and `b`.
    pub fn partition(&self, a: PeerId, b: PeerId) {
        self.fabric
            .partitioned
            .lock()
            .unwrap()
            .insert(FabricState::link_key(a, b));
        self.fabric.wake_all_pipes();
    }

    /// Heals a partition between `a` and `b`, wakes stalled pipes, and runs org anti-entropy.
    pub fn heal(&self, a: PeerId, b: PeerId) {
        self.fabric
            .partitioned
            .lock()
            .unwrap()
            .remove(&FabricState::link_key(a, b));
        self.fabric.wake_all_pipes();
        self.fabric.replay_org_topic();
    }

    /// Heals all partitions, wakes stalled pipes, and runs org-topic anti-entropy.
    pub fn heal_all(&self) {
        self.fabric.partitioned.lock().unwrap().clear();
        self.fabric.wake_all_pipes();
        self.fabric.replay_org_topic();
    }

    /// Forces all outbound/inbound pipes (existing and future) involving `peer`
    /// to stall silently until unstalled or aborted.
    pub fn set_stalled(&self, peer: PeerId, stalled: bool) {
        let mut set = self.fabric.stalled_peers.lock().unwrap();
        if stalled {
            set.insert(peer);
        } else {
            set.remove(&peer);
        }
        drop(set);
        self.fabric.wake_all_pipes();
    }

    /// Injects a mid-stream reset on `peer`'s outbound SPARTA upload streams after `bytes` written.
    pub fn set_cut_upload(&self, peer: PeerId, bytes: Option<usize>) {
        let mut map = self.fabric.cut_upload_bytes.lock().unwrap();
        match bytes {
            Some(n) => {
                map.insert(peer, n);
            }
            None => {
                map.remove(&peer);
            }
        }
        drop(map);
        self.fabric.wake_all_pipes();
    }

    /// Injects or clears a targeted stream fault on `(proto, from, to, dir)`.
    pub fn set_stream_fault(
        &self,
        proto: SimProtocol,
        from: PeerId,
        to: PeerId,
        dir: Direction,
        fault: Option<StreamFault>,
    ) {
        let mut map = self.fabric.stream_faults.lock().unwrap();
        match fault {
            Some(f) => {
                map.insert((proto, from, to, dir), f);
            }
            None => {
                map.remove(&(proto, from, to, dir));
            }
        }
        drop(map);
        self.fabric.wake_all_pipes();
    }

    /// Clears all targeted stream faults and wakes stalled pipes.
    pub fn clear_stream_faults(&self) {
        self.fabric.stream_faults.lock().unwrap().clear();
        self.fabric.wake_all_pipes();
    }

    /// Replays per-node organization accusations, work ledger, and observer directory
    /// across all reachable nodes.
    pub fn sync_org_topic(&self) {
        self.fabric.replay_org_topic();
    }

    /// Opens a standalone pair of simulated QUIC halves between `from` and `to`
    /// for low-level pipe semantics testing (respects live faults & window).
    pub fn raw_pipe(&self, from: PeerId, to: PeerId, delay: Duration) -> (SimSend, SimRecv) {
        let window = self.fabric.faults.lock().unwrap().stream_window;
        pipe_pair(
            self.fabric.clone(),
            SimProtocol::Sparta,
            Direction::Request,
            from,
            to,
            window,
            Some(delay),
        )
    }

    /// Largest committed prefix on a live SPARTA upload, including stream controls.
    pub fn active_upload_bytes(&self, from: PeerId, to: PeerId) -> usize {
        self.fabric
            .pipes
            .lock()
            .unwrap()
            .iter()
            .filter_map(Weak::upgrade)
            .filter_map(|p| {
                let s = p.lock().unwrap();
                (s.from == from
                    && s.to == to
                    && s.proto == SimProtocol::Sparta
                    && s.dir == Direction::Request
                    && !s.fin
                    && s.reset.is_none()
                    && s.stopped.is_none())
                .then_some(s.written_total)
            })
            .max()
            .unwrap_or_default()
    }

    /// Adds a new peer node to the simulation fabric with its initial default stage.
    pub fn add_node(
        &self,
        id: PeerId,
        initial: LocalProgress,
        sentinel: SentinelConfig,
    ) -> Result<SimNode> {
        self.add_node_with_budget(id, initial, sentinel, &SharedBudget::default())
    }

    /// Adds a node sharing process-wide capacity with the other users of `budget`.
    pub fn add_node_with_budget(
        &self,
        id: PeerId,
        initial: LocalProgress,
        sentinel: SentinelConfig,
        budget: &SharedBudget,
    ) -> Result<SimNode> {
        self.add_node_internal(
            id,
            None,
            self.fabric.default_stage_id,
            initial,
            sentinel,
            budget,
        )
    }

    /// Adds a node at a specific initial pipeline `stage_id` without transiently joining stage 0,
    /// backed by a deterministic Ed25519 keypair derived from `key_seed` so real `agora/pipeline/1`
    /// driver signatures verify cryptographically (ADR 008 §12).
    pub fn add_keyed_node_at(
        &self,
        key_seed: [u8; 32],
        stage_id: StageId,
        initial: LocalProgress,
        sentinel: SentinelConfig,
        budget: &SharedBudget,
    ) -> Result<SimNode> {
        let sk = iroh::SecretKey::from_bytes(&key_seed);
        let id = *sk.public().as_bytes();
        self.add_node_internal(id, Some(sk), stage_id, initial, sentinel, budget)
    }

    fn add_node_internal(
        &self,
        id: PeerId,
        secret_key: Option<iroh::SecretKey>,
        stage_id: StageId,
        initial: LocalProgress,
        sentinel: SentinelConfig,
        budget: &SharedBudget,
    ) -> Result<SimNode> {
        initial.validate()?;
        let gate = SentinelGate::new(sentinel)?;
        let incarnation = self.fabric.rng_incarnation.lock().unwrap().next_u64();
        let (publisher, _local_rx) = watch::channel(initial.clone());
        let control = StageControl::new(initial.clone(), publisher);
        let (table_tx, _) = watch::channel(0u64);
        let table = ProgressTable::new(id, incarnation, self.fabric.run_id, stage_id, initial);
        let stage_state = Arc::new(SimStageState {
            stage_id,
            table: Mutex::new(table),
            table_tx,
            control,
            sentinel: Arc::new(Mutex::new(gate)),
            expiry_started: AtomicBool::new(false),
        });
        let mut stages = BTreeMap::new();
        stages.insert(stage_id, stage_state.clone());
        let (ban_tx, _) = watch::channel(BTreeSet::new());
        let (directory_tx, _) = watch::channel(0u64);
        let (pipeline_route_tx, _) = watch::channel(0u64);
        let ep_budget = budget.0.shared_endpoint();
        let boundary_admission = ep_budget.bulk_admission().clone();

        let (quarantine_tx, _) = watch::channel(0u64);
        let endpoint = Arc::new(SimEndpointState {
            id,
            secret_key,
            incarnation,
            dispatcher: Arc::new(SpartaDispatcher::with_budget(ep_budget)),
            stages: Mutex::new(stages),
            sentinel_cfg: sentinel,
            org: Mutex::new(OrgStore::new(id, sentinel.ban_quorum)),
            ban_tx,
            ledger: Mutex::default(),
            quarantine: Mutex::default(),
            quarantine_tx,
            directory: Mutex::new(ObserverDirectory::default()),
            directory_tx,
            directory_rows: Mutex::default(),
            pipeline_directory: Mutex::new(PipelineDirectory::default()),
            pipeline_route_tx,
            pipeline_rows: Mutex::default(),
            pipeline_service: Mutex::new(None),
            pipeline_pin_cancels: Mutex::default(),
            next_pin_cancel_id: AtomicU64::new(1),
            next_edge_seq: AtomicU64::new(1),
            local_doc_ts: Mutex::new(0),
            boundary_catalog: Mutex::new(None),
            boundary_admission,
            boundary_limits: Mutex::new(BoundaryLimits::default()),
            tasks: Mutex::default(),
            closed: AtomicBool::new(false),
        });
        {
            let mut nodes = self.fabric.endpoints.lock().unwrap();
            ensure!(!nodes.contains_key(&id), "duplicate sim peer");
            nodes.insert(id, endpoint.clone());
        }
        stage_state.start_expiry(&endpoint, self.fabric.origin);
        self.fabric.replay_org_topic();
        let default_stage = SimStage {
            fabric: self.fabric.clone(),
            endpoint: endpoint.clone(),
            stage: stage_state,
        };
        let node = SimNode {
            fabric: self.fabric.clone(),
            endpoint,
            default_stage,
        };
        node.broadcast_progress();
        Ok(node)
    }

    /// Broadcasts every live node's current `StageProgress` on every hosted stage
    /// and reconciles org-topic state.
    pub fn tick_gossip(&self) {
        let nodes: Vec<Arc<SimEndpointState>> = self
            .fabric
            .endpoints
            .lock()
            .unwrap()
            .values()
            .filter(|n| !n.closed.load(SeqCst))
            .cloned()
            .collect();
        for ep in &nodes {
            let stages: Vec<Arc<SimStageState>> =
                ep.stages.lock().unwrap().values().cloned().collect();
            for st in stages {
                self.fabric.broadcast_stage_progress(ep, &st);
            }
        }
        self.fabric.replay_org_topic();
    }

    /// Broadcasts progress only for `stage_id` across all live nodes hosting that stage.
    pub fn tick_stage_gossip(&self, stage_id: u16) {
        let nodes: Vec<Arc<SimEndpointState>> = self
            .fabric
            .endpoints
            .lock()
            .unwrap()
            .values()
            .filter(|n| !n.closed.load(SeqCst))
            .cloned()
            .collect();
        for ep in &nodes {
            if let Some(st) = ep.stages.lock().unwrap().get(&stage_id).cloned() {
                self.fabric.broadcast_stage_progress(ep, &st);
            }
        }
    }
}

/// [`PeerNet`] implementation backed by one stage on a [`SimNode`].
#[derive(Clone)]
pub struct SimPeerNet {
    fabric: Arc<FabricState>,
    endpoint: Arc<SimEndpointState>,
    stage: Arc<SimStageState>,
}

impl StreamTransport for SimPeerNet {
    type Send = SimSend;
    type Recv = SimRecv;

    fn peer_id(&self) -> PeerId {
        self.endpoint.id
    }

    async fn open_bi(&self, peer: PeerId) -> Result<(SimSend, SimRecv)> {
        ensure!(!self.endpoint.closed.load(SeqCst), "local sim node closed");
        ensure!(!self.is_banned(&peer), "remote sim peer is banned");
        ensure!(
            !self.fabric.is_partitioned(self.endpoint.id, peer),
            "sim network partitioned"
        );
        let target = self
            .fabric
            .endpoints
            .lock()
            .unwrap()
            .get(&peer)
            .cloned()
            .context("unknown sim peer")?;
        ensure!(!target.closed.load(SeqCst), "remote sim node closed");
        ensure!(!target.is_banned(&self.endpoint.id), "sim peer banned");
        let delay = self.fabric.sample_delay();
        if !delay.is_zero() {
            sleep(delay).await;
        }
        ensure!(!self.endpoint.closed.load(SeqCst), "local sim node closed");
        ensure!(!target.closed.load(SeqCst), "remote sim node closed");
        ensure!(!self.is_banned(&peer), "remote sim peer is banned");
        ensure!(!target.is_banned(&self.endpoint.id), "sim peer banned");
        ensure!(
            !self.fabric.is_partitioned(self.endpoint.id, peer),
            "sim network partitioned"
        );

        target.reap_tasks();
        let mut tasks = target.tasks.lock().unwrap();
        let window = self.fabric.faults.lock().unwrap().stream_window;
        let (a_tx, b_rx) = pipe_pair(
            self.fabric.clone(),
            SimProtocol::Sparta,
            Direction::Request,
            self.endpoint.id,
            peer,
            window,
            None,
        );
        let (b_tx, a_rx) = pipe_pair(
            self.fabric.clone(),
            SimProtocol::Sparta,
            Direction::Response,
            peer,
            self.endpoint.id,
            window,
            None,
        );
        let from = self.endpoint.id;
        let target_disp = target.dispatcher.clone();
        ensure!(
            !self.endpoint.closed.load(SeqCst)
                && !target.closed.load(SeqCst)
                && !self.is_banned(&peer)
                && !target.is_banned(&from)
                && !self.fabric.is_partitioned(from, peer),
            "sim dial invalidated"
        );
        tasks.spawn(async move {
            target_disp.accept_stream(from, (b_tx, b_rx)).await;
        });
        Ok((a_tx, a_rx))
    }
}

impl Membership for SimPeerNet {
    type Watch = watch::Receiver<u64>;

    fn local_mode(&self) -> AveragingMode {
        self.stage.control.progress().mode
    }

    fn remotes(&self) -> Remotes {
        if self.endpoint.closed.load(SeqCst) {
            return Remotes::default();
        }
        Remotes::from_table(
            &self.stage.table.lock().unwrap(),
            self.fabric.elapsed(),
            |p| self.is_banned(p),
        )
    }

    fn live_observers(&self) -> BTreeSet<PeerId> {
        self.remotes().observers
    }

    fn membership_watch(&self) -> Self::Watch {
        self.stage.start_expiry(&self.endpoint, self.fabric.origin);
        self.stage.table_tx.subscribe()
    }
}

impl CpuExecutor for SimPeerNet {
    async fn run_cpu<T: Send + 'static>(
        &self,
        job: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<T> {
        self.endpoint.dispatcher.budget.cpu_inline(job).await
    }
}

impl Organization for SimPeerNet {
    fn is_banned(&self, peer: &PeerId) -> bool {
        self.endpoint.is_banned(peer)
    }

    fn accuse(&self, acc: Accusation) {
        if self.endpoint.closed.load(SeqCst)
            || !acc.is_valid()
            || acc.accuser != self.endpoint.id
            || self.endpoint.sentinel_cfg.mode != SentinelMode::Enforce
        {
            return;
        }
        let should_send = self
            .endpoint
            .org
            .lock()
            .unwrap()
            .bans
            .should_issue(acc.target, acc.round);
        if !should_send {
            return;
        }
        if self.fabric.apply_accusation(&self.endpoint, &acc) {
            self.fabric.deliver_accusation(self.endpoint.id, acc);
        }
    }

    fn record_work_receipt(&self, receipt: WorkReceipt) {
        if self.endpoint.closed.load(SeqCst)
            || !receipt.is_valid()
            || receipt.issuer != self.endpoint.id
        {
            return;
        }
        if self
            .endpoint
            .ledger
            .lock()
            .unwrap()
            .observe_receipt(receipt.clone())
        {
            self.fabric.deliver_receipt(self.endpoint.id, receipt);
        }
    }

    fn attest_work_receipt(&self, attestation: ReceiptAttestation) {
        if self.endpoint.closed.load(SeqCst)
            || !attestation.is_valid()
            || attestation.attester != self.endpoint.id
        {
            return;
        }
        if self
            .endpoint
            .ledger
            .lock()
            .unwrap()
            .observe_attestation(attestation.clone())
        {
            self.fabric
                .deliver_attestation(self.endpoint.id, attestation);
        }
    }
}

impl crate::net::transport::io::QuarantineOrg for SimPeerNet {
    type QuarantineWatch = watch::Receiver<u64>;

    fn quarantine_watch(&self) -> Self::QuarantineWatch {
        self.endpoint.quarantine_tx.subscribe()
    }

    fn publish_quarantine_vote(&self, vote: QuarantineVote) -> Result<()> {
        ensure!(!self.endpoint.closed.load(SeqCst), "sim node closed");
        ensure!(vote.voter == self.endpoint.id, "quarantine voter mismatch");
        if self.endpoint.quarantine.lock().unwrap().observe(vote) {
            self.endpoint
                .quarantine_tx
                .send_modify(|v| *v = v.wrapping_add(1));
        }
        self.fabric.deliver_quarantine_vote(self.endpoint.id, vote);
        Ok(())
    }

    fn quarantine_snapshot(
        &self,
        corpus: CorpusId,
        quorum: usize,
        limit: usize,
    ) -> Vec<DocumentCoordinate> {
        let local = self.endpoint.id;
        let q = self.endpoint.quarantine.lock().unwrap();
        q.table
            .effective_rows(corpus, local, quorum, |p| self.endpoint.is_banned(p), limit)
    }
}

impl PeerNet for SimPeerNet {
    fn next_group_id(&self) -> GroupId {
        let mut rng = self.fabric.rng_groups.lock().unwrap();
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&rng.next_u64().to_le_bytes());
        out[8..].copy_from_slice(&rng.next_u64().to_le_bytes());
        out
    }
}

impl SpartaNet for SimPeerNet {
    fn dispatcher(&self) -> &Arc<SpartaDispatcher<SimSend, SimRecv>> {
        &self.endpoint.dispatcher
    }
}

/// Simulated `BoundaryNet` implementation backed by [`SimNetwork`] for deterministic
/// `agora/boundary/2` checkpoint serving and fetching tests.
#[derive(Clone)]
pub struct SimBoundaryNet {
    fabric: Arc<FabricState>,
    endpoint: Arc<SimEndpointState>,
    limits: BoundaryLimits,
}

fn sim_request_proof(peer: PeerId, canonical_body: &[u8]) -> ([u8; 32], Digest) {
    let body_hash: Digest = *blake3::hash(canonical_body).as_bytes();
    let mut h = blake3::Hasher::new();
    h.update(b"agora-sim-boundary-proof-v2");
    h.update(&peer);
    h.update(&body_hash);
    (*h.finalize().as_bytes(), body_hash)
}

impl StreamTransport for SimBoundaryNet {
    type Send = SimSend;
    type Recv = SimRecv;

    fn peer_id(&self) -> PeerId {
        self.endpoint.id
    }

    async fn open_bi(&self, peer: PeerId) -> Result<(SimSend, SimRecv)> {
        ensure!(!self.endpoint.closed.load(SeqCst), "local sim node closed");
        ensure!(!self.is_banned(&peer), "remote sim peer is banned");
        ensure!(
            !self.fabric.is_partitioned(self.endpoint.id, peer),
            "sim network partitioned"
        );
        let target = self
            .fabric
            .endpoints
            .lock()
            .unwrap()
            .get(&peer)
            .cloned()
            .context("unknown sim peer")?;
        ensure!(!target.closed.load(SeqCst), "remote sim node closed");
        ensure!(!target.is_banned(&self.endpoint.id), "sim peer banned");
        let delay = self.fabric.sample_delay();
        if !delay.is_zero() {
            sleep(delay).await;
        }
        ensure!(!self.endpoint.closed.load(SeqCst), "local sim node closed");
        ensure!(!target.closed.load(SeqCst), "remote sim node closed");
        ensure!(!self.is_banned(&peer), "remote sim peer is banned");
        ensure!(!target.is_banned(&self.endpoint.id), "sim peer banned");
        ensure!(
            !self.fabric.is_partitioned(self.endpoint.id, peer),
            "sim network partitioned"
        );
        let catalog = target
            .boundary_catalog
            .lock()
            .unwrap()
            .clone()
            .context("remote sim node is not serving boundaries")?;
        let target_limits = *target.boundary_limits.lock().unwrap();
        let target_net = SimBoundaryNet {
            fabric: self.fabric.clone(),
            endpoint: target.clone(),
            limits: target_limits,
        };

        target.reap_tasks();
        let mut tasks = target.tasks.lock().unwrap();
        let window = self.fabric.faults.lock().unwrap().stream_window;
        let (a_tx, b_rx) = pipe_pair(
            self.fabric.clone(),
            SimProtocol::Boundary,
            Direction::Request,
            self.endpoint.id,
            peer,
            window,
            None,
        );
        let (b_tx, a_rx) = pipe_pair(
            self.fabric.clone(),
            SimProtocol::Boundary,
            Direction::Response,
            peer,
            self.endpoint.id,
            window,
            None,
        );
        let from = self.endpoint.id;
        ensure!(
            !self.endpoint.closed.load(SeqCst)
                && !target.closed.load(SeqCst)
                && !self.is_banned(&peer)
                && !target.is_banned(&from)
                && !self.fabric.is_partitioned(from, peer),
            "sim boundary dial invalidated"
        );
        tasks.spawn(async move {
            let _ =
                boundary_serve(&target_net, &InlineBoundaryIo, from, (b_tx, b_rx), &catalog).await;
        });
        Ok((a_tx, a_rx))
    }
}

impl Organization for SimBoundaryNet {
    fn is_banned(&self, peer: &PeerId) -> bool {
        self.endpoint.is_banned(peer)
    }

    fn accuse(&self, _acc: Accusation) {}
    fn record_work_receipt(&self, _receipt: WorkReceipt) {}
    fn attest_work_receipt(&self, _attestation: ReceiptAttestation) {}
}

impl ObserverOrg for SimBoundaryNet {
    type DirWatch = watch::Receiver<u64>;

    fn observer(&self, peer: PeerId) -> Option<ObserverFact> {
        self.endpoint.directory.lock().unwrap().get(&peer).cloned()
    }

    fn directory_watch(&self) -> Self::DirWatch {
        self.endpoint.directory_tx.subscribe()
    }

    async fn publish_observer(&self, rec: ObserverRecordV1) -> Result<DocOrder> {
        ensure!(!self.endpoint.closed.load(SeqCst), "sim node closed");
        ensure!(
            rec.peer == self.endpoint.id,
            "observer record peer mismatch"
        );
        let encoded = encode_observer(&rec)?;
        let ts = self
            .endpoint
            .next_doc_timestamp_us(self.fabric.unix_now_us());
        let order = DocOrder {
            timestamp_us: ts,
            content_hash: *blake3::hash(&encoded).as_bytes(),
        };
        let mono_us = self.fabric.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        if self
            .endpoint
            .observe_directory_row(order, rec.clone(), mono_us)
        {
            self.fabric.deliver_observer(self.endpoint.id, order, rec);
        }
        Ok(order)
    }
}

impl BoundaryNet for SimBoundaryNet {
    fn boundary_limits(&self) -> &BoundaryLimits {
        &self.limits
    }

    fn boundary_stop(&self) -> CancellationToken {
        self.endpoint.dispatcher.stop.clone()
    }

    fn ban_watch(&self) -> watch::Receiver<BTreeSet<PeerId>> {
        self.endpoint.ban_tx.subscribe()
    }

    fn budget(&self) -> &ByteBudget {
        &self.endpoint.dispatcher.budget
    }

    fn bulk_admission(&self) -> &Arc<BulkAdmission> {
        &self.endpoint.boundary_admission
    }

    fn make_request(&self, body: RequestBody) -> Result<BoundaryRequest> {
        let raw = postcard::to_allocvec(&body)?;
        let (proof, _) = sim_request_proof(self.endpoint.id, &raw);
        Ok(BoundaryRequest { body, proof })
    }

    fn verify_request(&self, remote: PeerId, req: &BoundaryRequest) -> Result<Digest> {
        let raw = postcard::to_allocvec(&req.body)?;
        let (expected, hash) = sim_request_proof(remote, &raw);
        ensure!(
            req.proof == expected,
            "invalid simulated boundary request proof"
        );
        Ok(hash)
    }
}

/// Output of one simulated SPARTA round.
pub struct SimRoundResult {
    /// Ephemeral group agreed upon for the round.
    pub group: Arc<GroupInfo>,
    /// Frozen local token weight contributed to the round.
    pub weight: u64,
    /// Number of parameter elements updated on `sparta`.
    pub updated_elems: usize,
    /// Validated per-chunk means (or `None` for `NoOp` / missing).
    pub means: Vec<Option<Vec<f32>>>,
    /// Per-chunk contributor evidence bitmaps.
    pub evidence: Vec<Option<Evidence>>,
    /// Detailed transfer and SENTINEL rejection statistics.
    pub stats: TransferStats,
}

/// Handle to one pipeline stage hosted on a [`SimNode`].
#[derive(Clone)]
pub struct SimStage {
    fabric: Arc<FabricState>,
    endpoint: Arc<SimEndpointState>,
    stage: Arc<SimStageState>,
}

impl SimStage {
    /// Returns this stage's identifier (`0..S`).
    pub fn stage_id(&self) -> u16 {
        self.stage.stage_id
    }

    /// Returns the owning node's peer identifier.
    pub fn peer_id(&self) -> PeerId {
        self.endpoint.id
    }

    /// Returns this stage's [`StageControl`] handle.
    pub fn control(&self) -> StageControl {
        self.stage.control.clone()
    }

    /// Returns a [`SimPeerNet`] handle bound to this stage.
    pub fn net(&self) -> SimPeerNet {
        SimPeerNet {
            fabric: self.fabric.clone(),
            endpoint: self.endpoint.clone(),
            stage: self.stage.clone(),
        }
    }

    /// Records `tokens` from a local optimizer step on this stage and broadcasts progress.
    pub fn record_step(&self, tokens: u64) -> Result<()> {
        self.stage.control.record_step(tokens)?;
        self.broadcast_progress();
        Ok(())
    }

    /// Broadcasts this stage's current `LocalProgress` through the simulated gossip fabric.
    pub fn broadcast_progress(&self) {
        self.fabric
            .broadcast_stage_progress(&self.endpoint, &self.stage);
    }

    /// Announces `looking_for_round = Some(round)` on this stage and broadcasts progress.
    pub fn announce_seek(&self, round: u64) -> Result<()> {
        self.stage.control.seeking(round)?;
        self.broadcast_progress();
        Ok(())
    }

    /// Cancels any pending seek or inflight round on this stage and broadcasts progress.
    pub fn cancel_seek(&self) {
        self.stage.control.cancel_pending(self.fabric.elapsed());
        self.broadcast_progress();
    }

    /// Returns live non-banned remote membership on this stage.
    pub fn remotes(&self) -> Remotes {
        self.net().remotes()
    }

    /// Returns the elected matchmaker for `round` on this stage given current membership.
    pub fn matchmaker_for(&self, round: u64) -> Option<PeerId> {
        let now = self.fabric.elapsed();
        let banned: Vec<PeerId> = self
            .endpoint
            .org
            .lock()
            .unwrap()
            .bans
            .banned_peers()
            .copied()
            .collect();
        self.stage
            .table
            .lock()
            .unwrap()
            .matchmaker_for(now, round, &banned)
    }

    /// Checks whether a round is due according to [`StageSchedule::should_seek_round`](crate::net::protocol::scheduling::StageSchedule::should_seek_round).
    pub fn due(&self, threshold: u64, interval: Duration, drain: bool) -> Result<Option<u64>> {
        let remotes = self.net().remotes();
        self.stage.control.change(|s| {
            s.should_seek_round(self.fabric.elapsed(), remotes, threshold, interval, drain)
        })
    }

    fn clock_fn(&self) -> Arc<dyn Fn() -> Duration + Send + Sync> {
        let fabric = self.fabric.clone();
        Arc::new(move || fabric.elapsed())
    }

    fn broadcast_fn(&self) -> Arc<dyn Fn() + Send + Sync> {
        let fabric = self.fabric.clone();
        let endpoint = self.endpoint.clone();
        let stage = self.stage.clone();
        Arc::new(move || fabric.broadcast_stage_progress(&endpoint, &stage))
    }

    /// Runs a round if [`Self::due`] returns `Some(round)`, otherwise returns `Ok(None)`.
    pub async fn run_due(
        &self,
        threshold: u64,
        interval: Duration,
        drain: bool,
        sparta: &mut Sparta,
        codec: WireCodec,
        limits: RoundLimits,
    ) -> Result<Option<SimRoundResult>> {
        let Some(round) = self.due(threshold, interval, drain)? else {
            return Ok(None);
        };
        self.run_round(round, sparta, codec, limits).await
    }

    /// Runs one complete production `elect -> accept -> execute -> apply` round on `sparta`.
    ///
    /// Supports both `AveragingMode::Normal` (delayed correction) and
    /// `AveragingMode::Observer` (`snapshot_receive_only` + `ApplyKind::ReplaceSelected`).
    pub async fn run_round(
        &self,
        round: u64,
        sparta: &mut Sparta,
        codec: WireCodec,
        limits: RoundLimits,
    ) -> Result<Option<SimRoundResult>> {
        ensure!(!self.endpoint.closed.load(SeqCst), "sim node closed");
        let net = self.net();
        let p = self.stage.control.progress();
        let is_observer = p.mode == AveragingMode::Observer;
        let req = JoinGroupReq {
            run_id: self.fabric.run_id,
            stage_id: self.stage.stage_id,
            round,
            peer_id: self.endpoint.id,
            bandwidth_mbps: p.bandwidth_mbps,
            mode: p.mode,
            layout_fingerprint: sparta.layout_fingerprint(),
            codec,
            partition_elems: sparta.partition_len(round) as u64,
            limits,
        };
        req.validate()?;
        let mut route = self.endpoint.dispatcher.match_route(&req)?;
        self.stage.control.seeking(round)?;
        let mut seek_guard = SeekingGuard::new(
            self.stage.control.clone(),
            self.clock_fn(),
            Some(self.broadcast_fn()),
        );
        self.broadcast_progress();

        let rebroadcast = async {
            loop {
                sleep(Duration::from_millis(200)).await;
                self.broadcast_progress();
            }
        };
        let election = tokio::select! {
            biased;
            _ = self.endpoint.dispatcher.stop.cancelled() => bail!("sim node closed"),
            res = streams::elect(&net, req, &mut route) => res,
            _ = rebroadcast => unreachable!(),
        };
        let mut reservation = match election? {
            Some(res) => res,
            None => {
                drop(seek_guard);
                return Ok(None);
            }
        };
        drop(route);

        ensure!(
            reservation
                .group
                .ordered_peers
                .iter()
                .all(|(p, _)| !self.endpoint.is_banned(p)),
            "banned member"
        );
        let key = reservation.group.key();
        let weight = seek_guard.control().change(|s| s.accept(key))?;
        seek_guard.disarm();
        let mut lease = RoundLease::new(
            self.stage.control.clone(),
            self.clock_fn(),
            Some(self.broadcast_fn()),
            key,
        );
        self.broadcast_progress();

        let snap_key = reservation.group.snapshot_key();
        let snapshot = if is_observer {
            sparta.snapshot_receive_only(snap_key)?
        } else {
            sparta.snapshot(snap_key)?
        };
        let (means, evidence, stats) = tokio::select! {
            biased;
            _ = self.endpoint.dispatcher.stop.cancelled() => bail!("sim node closed"),
            r = streams::execute(
                &net,
                &mut reservation,
                self.stage.sentinel.clone(),
                snapshot.clone(),
                weight,
                None,
            ) => r?,
        };
        ensure!(!self.endpoint.closed.load(SeqCst), "sim node closed");
        let group = reservation.group.clone();
        drop(reservation);

        let kind = if is_observer {
            ApplyKind::ReplaceSelected
        } else {
            ApplyKind::DelayedCorrection
        };
        let updated_elems =
            sparta.apply_chunks_with(&snapshot, group.snapshot_key(), &means, kind)?;
        lease.finish(updated_elems > 0)?;

        Ok(Some(SimRoundResult {
            group,
            weight,
            updated_elems,
            means,
            evidence,
            stats,
        }))
    }
}

/// Simulated peer node running the exact production protocol and transport loops.
pub struct SimNode {
    fabric: Arc<FabricState>,
    endpoint: Arc<SimEndpointState>,
    default_stage: SimStage,
}

impl SimNode {
    /// Returns this node's authenticated peer identity.
    pub fn peer_id(&self) -> PeerId {
        self.endpoint.id
    }

    /// Returns this node's deterministic endpoint incarnation.
    pub fn incarnation(&self) -> u64 {
        self.endpoint.incarnation
    }

    /// Registers an additional logical pipeline stage on this single endpoint.
    pub fn add_stage(&self, stage_id: u16, initial: LocalProgress) -> Result<SimStage> {
        ensure!(!self.endpoint.closed.load(SeqCst), "sim node closed");
        initial.validate()?;
        let gate = SentinelGate::new(self.endpoint.sentinel_cfg)?;
        let (publisher, _local_rx) = watch::channel(initial.clone());
        let control = StageControl::new(initial.clone(), publisher);
        let (table_tx, _) = watch::channel(0u64);
        let table = ProgressTable::new(
            self.endpoint.id,
            self.endpoint.incarnation,
            self.fabric.run_id,
            stage_id,
            initial,
        );
        let stage_state = Arc::new(SimStageState {
            stage_id,
            table: Mutex::new(table),
            table_tx,
            control,
            sentinel: Arc::new(Mutex::new(gate)),
            expiry_started: AtomicBool::new(false),
        });
        {
            let mut map = self.endpoint.stages.lock().unwrap();
            ensure!(
                !map.contains_key(&stage_id),
                "duplicate stage {stage_id} on sim node"
            );
            map.insert(stage_id, stage_state.clone());
        }
        stage_state.start_expiry(&self.endpoint, self.fabric.origin);
        let handle = SimStage {
            fabric: self.fabric.clone(),
            endpoint: self.endpoint.clone(),
            stage: stage_state,
        };
        handle.broadcast_progress();
        Ok(handle)
    }

    /// Returns a handle to `stage_id` if hosted on this endpoint.
    pub fn stage(&self, stage_id: u16) -> Option<SimStage> {
        let stage = self
            .endpoint
            .stages
            .lock()
            .unwrap()
            .get(&stage_id)
            .cloned()?;
        Some(SimStage {
            fabric: self.fabric.clone(),
            endpoint: self.endpoint.clone(),
            stage,
        })
    }

    /// Returns the local [`StageControl`] handle for the default stage.
    pub fn control(&self) -> StageControl {
        self.default_stage.control()
    }

    /// Returns `true` if `peer` is currently banned on this node.
    pub fn is_banned(&self, peer: &PeerId) -> bool {
        self.endpoint.is_banned(peer)
    }

    /// Returns the current number of distinct votes recorded against `target`.
    pub fn ban_votes(&self, target: &PeerId) -> usize {
        self.endpoint.org.lock().unwrap().bans.vote_count(target)
    }

    /// Returns the number of accusations authored by `accuser` recorded on this node.
    pub fn accusations_authored_by(&self, accuser: &PeerId) -> usize {
        self.endpoint
            .org
            .lock()
            .unwrap()
            .envelopes
            .keys()
            .filter(|(_, a)| a == accuser)
            .count()
    }

    /// Pins an operator-configured Observer peer so it is retained across the 512-entry bound.
    pub fn pin_observer(&self, peer: Option<PeerId>) {
        self.endpoint
            .directory
            .lock()
            .unwrap()
            .set_pinned_peer(peer);
    }

    /// Directly injects an accusation into this node and propagates it (for DST ban scenarios).
    pub fn submit_accusation(&self, acc: Accusation) {
        if self.fabric.apply_accusation(&self.endpoint, &acc) {
            self.fabric.deliver_accusation(self.endpoint.id, acc);
        }
    }

    /// Publishes a quarantine vote authored by this simulated node and replicates it.
    pub fn publish_quarantine_vote(&self, vote: QuarantineVote) -> Result<()> {
        ensure!(!self.endpoint.closed.load(SeqCst), "sim node closed");
        ensure!(vote.voter == self.endpoint.id, "quarantine voter mismatch");
        if self.endpoint.quarantine.lock().unwrap().observe(vote) {
            self.endpoint
                .quarantine_tx
                .send_modify(|v| *v = v.wrapping_add(1));
        }
        self.fabric.deliver_quarantine_vote(self.endpoint.id, vote);
        Ok(())
    }

    /// Returns deterministically ordered remote quarantine exclusions for `corpus`.
    pub fn quarantine_snapshot(
        &self,
        corpus: CorpusId,
        quorum: usize,
        limit: usize,
    ) -> Vec<DocumentCoordinate> {
        let local = self.endpoint.id;
        let q = self.endpoint.quarantine.lock().unwrap();
        q.table
            .effective_rows(corpus, local, quorum, |p| self.endpoint.is_banned(p), limit)
    }

    /// Returns the number of eligible non-self non-banned votes for `(corpus, coord)`.
    pub fn quarantine_vote_count(&self, corpus: CorpusId, coord: DocumentCoordinate) -> usize {
        let local = self.endpoint.id;
        let q = self.endpoint.quarantine.lock().unwrap();
        q.table
            .eligible_vote_count(corpus, coord, local, |p| self.endpoint.is_banned(p))
    }

    /// Returns a watch firing whenever quarantine votes or ban eligibility change on this node.
    pub fn quarantine_watch(&self) -> watch::Receiver<u64> {
        self.endpoint.quarantine_tx.subscribe()
    }

    /// Publishes an [`ObserverRecordV1`] into this node's simulated `iroh-docs` directory
    /// and replicates it to reachable non-banned peers.
    pub fn publish_observer(&self, rec: ObserverRecordV1) -> Result<()> {
        ensure!(!self.endpoint.closed.load(SeqCst), "sim node closed");
        ensure!(
            rec.peer == self.endpoint.id,
            "observer record peer mismatch"
        );
        let encoded = encode_observer(&rec)?;
        let ts = self
            .endpoint
            .next_doc_timestamp_us(self.fabric.unix_now_us());
        let order = DocOrder {
            timestamp_us: ts,
            content_hash: *blake3::hash(&encoded).as_bytes(),
        };
        let mono_us = self.fabric.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        if self
            .endpoint
            .observe_directory_row(order, rec.clone(), mono_us)
        {
            self.fabric.deliver_observer(self.endpoint.id, order, rec);
        }
        Ok(())
    }

    /// Returns the latest observed [`ObserverFact`] for `peer`, if any.
    pub fn directory_observer(&self, peer: PeerId) -> Option<ObserverFact> {
        self.endpoint.directory.lock().unwrap().get(&peer).cloned()
    }

    /// Starts serving frozen checkpoints from `catalog` over simulated `agora/boundary/2`.
    pub fn serve_boundaries(&self, catalog: SharedCatalog) {
        *self.endpoint.boundary_catalog.lock().unwrap() = Some(catalog);
    }

    /// Stops accepting new `agora/boundary/2` requests on this node.
    pub fn stop_boundaries(&self) {
        *self.endpoint.boundary_catalog.lock().unwrap() = None;
    }

    /// Configures `agora/boundary/2` timeouts and rate caps on this node.
    pub fn set_boundary_limits(&self, limits: BoundaryLimits) {
        *self.endpoint.boundary_limits.lock().unwrap() = limits;
    }

    /// Builds a content-addressed [`FrozenArtifact`] from owned CPU stage slices.
    pub fn build_artifact(
        &self,
        expected: &ExpectedBoundary,
        stamp: ImageStamp,
        stage_slices: &[(u16, &[f32])],
        permit: ArtifactPermit,
    ) -> Result<Arc<FrozenArtifact>> {
        build_frozen_artifact(expected, stamp, stage_slices, permit)
    }

    /// Selects and pins a fresh serving Observer snapshot from this node's directory.
    pub fn select_snapshot(
        &self,
        peer: PeerId,
        run_id: RunId,
        snapshot_id: Option<Digest>,
    ) -> Result<SelectedSnapshot> {
        ensure!(!self.is_banned(&peer), "observer peer is banned");
        let mono_us = self.fabric.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        let dir = self.endpoint.directory.lock().unwrap();
        let fact = dir.get(&peer).context("observer peer not in directory")?;
        ensure!(
            fact.record.run_id == run_id && fact.record.serving,
            "observer not serving run"
        );
        ensure!(
            dir.is_fresh_at(&peer, self.fabric.unix_now_us(), Some(mono_us)),
            "observer directory entry is stale"
        );
        let snap = fact
            .record
            .snapshot
            .as_ref()
            .context("serving observer missing snapshot summary")?;
        if let Some(pin) = snapshot_id {
            ensure!(snap.snapshot_id == pin, "observer snapshot_id mismatch");
        }
        Ok(SelectedSnapshot {
            fact: fact.clone(),
            snapshot_id: snap.snapshot_id,
            addr: None,
        })
    }

    /// Fetches and verifies a `Full` or `Stage(k)` checkpoint over simulated `agora/boundary/2`.
    pub async fn fetch_boundary(
        &self,
        expected: Arc<ExpectedBoundary>,
        pin: &SelectedSnapshot,
        scope: LoadScope,
        deadline: Instant,
    ) -> Result<VerifiedDownload> {
        let limits = *self.endpoint.boundary_limits.lock().unwrap();
        let bnet = SimBoundaryNet {
            fabric: self.fabric.clone(),
            endpoint: self.endpoint.clone(),
            limits,
        };
        boundary_fetch(&bnet, &InlineBoundaryIo, expected, pin, scope, deadline)
            .await
            .map_err(|e| crate::net::transport_fetch_error_kind(e).1)
    }

    /// Returns a deterministic snapshot of post-SENTINEL attested credits across all peers.
    pub fn ledger_snapshot(&self) -> BTreeMap<PeerId, PeerLedgerStats> {
        let org = self.endpoint.org.lock().unwrap();
        let ledger = self.endpoint.ledger.lock().unwrap();
        ledger.ledger.snapshot(|p| org.bans.is_banned(p))
    }

    /// Returns post-SENTINEL attested credits for a single `peer`.
    pub fn peer_credits(&self, peer: &PeerId) -> PeerLedgerStats {
        let org = self.endpoint.org.lock().unwrap();
        let ledger = self.endpoint.ledger.lock().unwrap();
        ledger.ledger.peer_stats(peer, |p| org.bans.is_banned(p))
    }

    /// Returns `(live_bytes, peak_bytes, peak_cpu_jobs)` for this node's 32 MiB budget.
    pub fn budget_metrics(&self) -> (usize, usize, usize) {
        self.endpoint.dispatcher.budget.metrics()
    }

    /// Returns the peak reserved bytes observed on `lane`.
    pub fn lane_peak(&self, lane: Lane) -> usize {
        self.endpoint.dispatcher.budget.lane_peak(lane)
    }

    /// Returns `(active_match_routes, active_reducer_routes)` for leak assertions.
    pub fn active_routes(&self) -> (usize, usize) {
        self.endpoint.dispatcher.active_routes()
    }

    /// Returns the active Observer follower route count for leak assertions.
    pub fn active_follow_routes(&self) -> usize {
        self.endpoint.dispatcher.active_follow_routes()
    }

    /// Returns a [`SimPeerNet`] handle for the default stage.
    pub fn net(&self) -> SimPeerNet {
        self.default_stage.net()
    }

    /// Records `tokens` from a local optimizer step on the default stage and broadcasts progress.
    pub fn record_step(&self, tokens: u64) -> Result<()> {
        self.default_stage.record_step(tokens)
    }

    /// Broadcasts the default stage's current `LocalProgress`.
    pub fn broadcast_progress(&self) {
        self.default_stage.broadcast_progress();
    }

    /// Checks whether a round is due on the default stage.
    pub fn due(&self, threshold: u64, interval: Duration, drain: bool) -> Result<Option<u64>> {
        self.default_stage.due(threshold, interval, drain)
    }

    /// Runs one complete production SPARTA round on the default stage.
    pub async fn run_round(
        &self,
        round: u64,
        sparta: &mut Sparta,
        codec: WireCodec,
        limits: RoundLimits,
    ) -> Result<Option<SimRoundResult>> {
        self.default_stage
            .run_round(round, sparta, codec, limits)
            .await
    }

    /// Unregister exactly once so stale handles cannot shut down a replacement.
    fn stop(&self) {
        let mut nodes = self.fabric.endpoints.lock().unwrap();
        if self.endpoint.closed.swap(true, SeqCst) {
            return;
        }
        let id = self.endpoint.id;
        self.endpoint.dispatcher.stop.cancel();
        self.endpoint.dispatcher.cancel_followers(None);
        self.endpoint.dispatcher.budget.stop_admission();
        *self.endpoint.boundary_catalog.lock().unwrap() = None;
        if let Some(svc) = self.endpoint.pipeline_service.lock().unwrap().take() {
            svc.stop.cancel();
        }
        let stages: Vec<Arc<SimStageState>> = self
            .endpoint
            .stages
            .lock()
            .unwrap()
            .values()
            .cloned()
            .collect();
        for st in stages {
            st.table_tx.send_modify(|v| *v = v.wrapping_add(1));
            st.control.cancel_pending(self.fabric.elapsed());
        }
        self.fabric
            .abort_pipes_matching(1, |a, b| a == id || b == id);
        nodes.remove(&id);
        self.endpoint.tasks.lock().unwrap().abort_all();
    }

    /// Shuts down all inbound simulation handler tasks, aborts active pipes,
    /// and drains the byte budget.
    pub async fn shutdown(&self) {
        self.stop();
        let mut tasks = std::mem::take(&mut *self.endpoint.tasks.lock().unwrap());
        tasks.shutdown().await;
        self.endpoint.dispatcher.budget.close().await;
    }

    /// Asserts core safety, schedule-cleanliness, and resource-leak invariants across all stages.
    pub fn assert_invariants(&self) -> Result<()> {
        let (live, peak, jobs) = self.budget_metrics();
        ensure!(live == 0, "leaked budget bytes: {live}");
        ensure!(
            peak <= 32 * 1024 * 1024,
            "budget peak exceeded 32 MiB: {peak}"
        );
        ensure!(jobs <= 2, "concurrent CPU jobs exceeded 2: {jobs}");
        let (m, r) = self.active_routes();
        ensure!(
            m == 0 && r == 0,
            "leaked dispatcher routes: match={m} reducer={r}"
        );
        if self.endpoint.closed.load(SeqCst) {
            let f = self.active_follow_routes();
            ensure!(f == 0, "leaked follower routes after shutdown: {f}");
            ensure!(
                self.endpoint.pipeline_service.lock().unwrap().is_none(),
                "leaked pipeline service registration after shutdown"
            );
            ensure!(
                self.endpoint.dispatcher.budget.lane_live(Lane::PipelineTx) == 0
                    && self.endpoint.dispatcher.budget.lane_live(Lane::PipelineRx) == 0,
                "leaked pipeline scratch lane bytes after shutdown"
            );
        }
        let stages: Vec<Arc<SimStageState>> = self
            .endpoint
            .stages
            .lock()
            .unwrap()
            .values()
            .cloned()
            .collect();
        for st in stages {
            st.control.assert_clean()?;
        }
        Ok(())
    }

    /// Returns the latest verified `pipeline/<peer>` directory fact observed by this node.
    pub fn pipeline_fact(&self, peer: PeerId) -> Option<PipelineFact> {
        self.endpoint
            .pipeline_directory
            .lock()
            .unwrap()
            .get(&peer)
            .cloned()
    }

    /// Returns a [`SimPipelineNet`] adapter for driving `agora/pipeline/1` over virtual time.
    pub(crate) fn pipeline_net(&self) -> SimPipelineNet {
        SimPipelineNet {
            fabric: self.fabric.clone(),
            endpoint: self.endpoint.clone(),
        }
    }

    /// Publishes a `pipeline/<local>` record into the simulated org doc and replicates it.
    pub async fn publish_pipeline(&self, record: PipelineRecordV1) -> Result<DocOrder> {
        self.pipeline_net().publish_pipeline(record).await
    }

    /// Registers a simulated `agora/pipeline/1` service backed by `owner` on this node.
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn register_pipeline_service(
        &self,
        config: PipelineConfig,
        owner: SimOwnerPort,
        shared: Arc<Mutex<PipelineSharedState>>,
        report_tx: Option<mpsc::UnboundedSender<AttemptReport>>,
    ) -> Result<()> {
        ensure!(!self.endpoint.closed.load(SeqCst), "sim node closed");
        let svc = Arc::new(SimPipelineServiceState {
            config,
            owner,
            shared,
            stop: self.endpoint.dispatcher.stop.child_token(),
            report_tx,
        });
        *self.endpoint.pipeline_service.lock().unwrap() = Some(svc);
        Ok(())
    }

    /// Unregisters this node's simulated pipeline service and cancels active handlers.
    pub fn unregister_pipeline_service(&self) {
        if let Some(svc) = self.endpoint.pipeline_service.lock().unwrap().take() {
            svc.stop.cancel();
        }
    }

    /// Returns current [`PipelineSentinelMetrics`] if a pipeline service is registered.
    pub fn pipeline_sentinel_metrics(&self) -> Option<PipelineSentinelMetrics> {
        self.endpoint
            .pipeline_service
            .lock()
            .unwrap()
            .as_ref()
            .map(|s| s.shared.lock().unwrap().sentinel.metrics())
    }

    /// Drives one complete `agora/pipeline/1` attempt from this stage-0 node over virtual time.
    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn drive_pipeline_attempt(
        &self,
        cfg: &PipelineConfig,
        owner: &SimOwnerPort,
        shared: &Arc<Mutex<PipelineSharedState>>,
        attempt_seq: u64,
        microbatches: Vec<(Vec<i64>, Vec<u32>)>,
        batch: u16,
        context: u32,
        offered_window: u16,
    ) -> Result<AttemptReport> {
        let net = self.pipeline_net();
        let stop = self.endpoint.dispatcher.stop.child_token();
        let source = crate::net::transport::pipeline::MicrobatchSource::Owned(
            microbatches.into_iter().map(Some).collect(),
        );
        match pipeline_drive(
            &net,
            cfg,
            owner,
            shared,
            attempt_seq,
            source,
            batch,
            context,
            offered_window,
            stop,
        )
        .await
        {
            Ok(rep) => Ok(rep),
            Err(crate::net::transport::pipeline::DriveAttemptError::Uncertain {
                error, ..
            })
            | Err(crate::net::transport::pipeline::DriveAttemptError::Aborted(error)) => Err(error),
            Err(crate::net::transport::pipeline::DriveAttemptError::GuardRejected { report }) => {
                bail!("guard_rejected: {report:?}")
            }
        }
    }

    /// Records a direct accusation on this node and replicates it across the simulated org topic.
    pub fn issue_accusation(&self, acc: Accusation) {
        self.pipeline_net().accuse(acc);
    }
}

impl Drop for SimNode {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Deterministic virtual-time [`PipelineNet`] adapter running the exact production
/// `drive_attempt` and `serve_edge` handlers over simulated QUIC pipes.
#[derive(Clone)]
pub(crate) struct SimPipelineNet {
    fabric: Arc<FabricState>,
    endpoint: Arc<SimEndpointState>,
}

impl SimPipelineNet {
    fn invite_key(&self) -> [u8; 32] {
        blake3::derive_key("agora-sim-invite-key-v1", &self.fabric.run_id)
    }
}

impl StreamTransport for SimPipelineNet {
    type Send = SimSend;
    type Recv = SimRecv;

    fn peer_id(&self) -> PeerId {
        self.endpoint.id
    }

    async fn open_bi(&self, peer: PeerId) -> Result<(SimSend, SimRecv)> {
        let fact = self
            .pipeline_fact(peer)
            .context("missing sim pipeline directory fact for peer")?;
        let pin = RoutePin::from_record(&fact.record);
        self.open_pinned(&pin, &fact.record.address).await
    }
}

impl Organization for SimPipelineNet {
    fn is_banned(&self, peer: &PeerId) -> bool {
        self.endpoint.is_banned(peer)
    }

    fn accuse(&self, acc: Accusation) {
        if self.endpoint.sentinel_cfg.mode != SentinelMode::Enforce
            || self.endpoint.closed.load(SeqCst)
            || !acc.is_valid()
            || acc.accuser != self.endpoint.id
        {
            return;
        }
        let should = self
            .endpoint
            .org
            .lock()
            .unwrap()
            .bans
            .should_issue(acc.target, acc.round);
        if !should {
            return;
        }
        self.fabric.apply_accusation(&self.endpoint, &acc);
        self.fabric.deliver_accusation(self.endpoint.id, acc);
    }

    fn record_work_receipt(&self, receipt: WorkReceipt) {
        if self.endpoint.closed.load(SeqCst)
            || !receipt.is_valid()
            || receipt.issuer != self.endpoint.id
        {
            return;
        }
        self.endpoint
            .ledger
            .lock()
            .unwrap()
            .observe_receipt(receipt.clone());
        self.fabric.deliver_receipt(self.endpoint.id, receipt);
    }

    fn attest_work_receipt(&self, attestation: ReceiptAttestation) {
        if self.endpoint.closed.load(SeqCst)
            || !attestation.is_valid()
            || attestation.attester != self.endpoint.id
        {
            return;
        }
        self.endpoint
            .ledger
            .lock()
            .unwrap()
            .observe_attestation(attestation.clone());
        self.fabric
            .deliver_attestation(self.endpoint.id, attestation);
    }
}

impl PipelineOrg for SimPipelineNet {
    type RouteWatch = watch::Receiver<u64>;

    fn route_watch(&self) -> Self::RouteWatch {
        self.endpoint.pipeline_route_tx.subscribe()
    }

    fn routes(&self, run_id: RunId, stage_id: StageId) -> Vec<PipelineFact> {
        let now_unix = self.fabric.unix_now_us();
        let now_mono = self.fabric.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        let dir = self.endpoint.pipeline_directory.lock().unwrap();
        dir.all()
            .filter(|f| {
                f.record.run_id == run_id
                    && f.record.can_serve_stage(stage_id)
                    && !self.endpoint.is_banned(&f.record.peer)
                    && dir.is_fresh_at(&f.record.peer, now_unix, Some(now_mono))
            })
            .cloned()
            .collect()
    }

    fn pipeline_fact(&self, peer: PeerId) -> Option<PipelineFact> {
        self.endpoint
            .pipeline_directory
            .lock()
            .unwrap()
            .get(&peer)
            .cloned()
    }

    fn is_eligible(&self, peer: PeerId) -> bool {
        let now_unix = self.fabric.unix_now_us();
        let now_mono = self.fabric.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        let dir = self.endpoint.pipeline_directory.lock().unwrap();
        !self.endpoint.is_banned(&peer) && dir.is_eligible_at(&peer, now_unix, Some(now_mono))
    }

    fn acquire_pin(&self, peer: PeerId) -> Option<RoutePin> {
        if self.endpoint.is_banned(&peer) {
            return None;
        }
        self.endpoint
            .pipeline_directory
            .lock()
            .unwrap()
            .acquire_pin(peer)
    }

    fn acquire_pin_eligible(
        &self,
        peer: PeerId,
        run_id: RunId,
        pipeline_digest: Digest,
        stage_count: u16,
        limits: RoundLimits,
    ) -> Option<(RoutePin, PipelineFact)> {
        if self.endpoint.is_banned(&peer) {
            return None;
        }
        let now_unix = self.fabric.unix_now_us();
        let now_mono = self.fabric.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        self.endpoint
            .pipeline_directory
            .lock()
            .unwrap()
            .acquire_pin_eligible(
                peer,
                run_id,
                pipeline_digest,
                stage_count,
                limits,
                now_unix,
                Some(now_mono),
                |_| false,
            )
    }

    fn release_pin(&self, peer: PeerId) {
        self.endpoint
            .pipeline_directory
            .lock()
            .unwrap()
            .release_pin(peer);
    }

    async fn publish_pipeline(&self, row: PipelineRecordV1) -> Result<DocOrder> {
        ensure!(!self.endpoint.closed.load(SeqCst), "sim node closed");
        ensure!(
            row.peer == self.endpoint.id,
            "pipeline record peer mismatch"
        );
        let encoded = encode_pipeline_record(&row)?;
        let ts = self
            .endpoint
            .next_doc_timestamp_us(self.fabric.unix_now_us());
        let order = DocOrder {
            timestamp_us: ts,
            content_hash: *blake3::hash(&encoded).as_bytes(),
        };
        let mono_us = self.fabric.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        if self
            .endpoint
            .observe_pipeline_row(order, row.clone(), mono_us)
        {
            self.fabric.deliver_pipeline(self.endpoint.id, order, row);
        }
        Ok(order)
    }
}

impl PipelineNet for SimPipelineNet {
    fn now(&self) -> Duration {
        self.fabric.elapsed()
    }

    fn now_unix_us(&self) -> u64 {
        self.fabric.unix_now_us()
    }

    fn budget(&self) -> &ByteBudget {
        &self.endpoint.dispatcher.budget
    }

    fn incarnation(&self) -> u64 {
        self.endpoint.incarnation
    }

    fn next_edge_seq(&self) -> Result<u64> {
        let seq = self.endpoint.next_edge_seq.fetch_add(1, SeqCst);
        ensure!(seq > 0 && seq < u64::MAX, "sim edge seq overflow");
        Ok(seq)
    }

    fn sign_intent(&self, intent_hash: Digest) -> Result<[[u8; 32]; 2]> {
        let sk = self
            .endpoint
            .secret_key
            .as_ref()
            .context("sim pipeline node requires add_keyed_node_at for Ed25519 signing")?;
        Ok(split_signature(sk.sign(&intent_hash).to_bytes()))
    }

    fn verify_intent(&self, driver: PeerId, intent_hash: Digest, sig: [[u8; 32]; 2]) -> Result<()> {
        let key = iroh::PublicKey::from_bytes(&driver)?;
        let mut raw = [0u8; 64];
        raw[0..32].copy_from_slice(&sig[0]);
        raw[32..64].copy_from_slice(&sig[1]);
        key.verify(&intent_hash, &iroh::Signature::from_bytes(&raw))?;
        Ok(())
    }

    fn sign_open(&self, body: PipelineOpenBody) -> Result<PipelineControl> {
        sign_open(&self.invite_key(), body)
    }

    fn check_open_version(
        &self,
        remote: PeerId,
        open: &PipelineControl,
        version: u8,
    ) -> Result<Digest> {
        verify_open_proof_version(&self.invite_key(), remote, self.endpoint.id, open, version)
    }

    fn check_pin(&self, pin: &RoutePin) -> bool {
        let dir = self.endpoint.pipeline_directory.lock().unwrap();
        dir.pin_authorized(pin, |p| self.endpoint.is_banned(p))
    }

    fn register_pin_cancel(
        &self,
        peer: PeerId,
        cancel: AttemptCancel,
        wake: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> u64 {
        let id = self.endpoint.next_pin_cancel_id.fetch_add(1, SeqCst);
        self.endpoint
            .pipeline_pin_cancels
            .lock()
            .unwrap()
            .entry(peer)
            .or_default()
            .push((id, cancel, wake));
        id
    }

    fn unregister_pin_cancel(&self, peer: PeerId, reg_id: u64) {
        let mut map = self.endpoint.pipeline_pin_cancels.lock().unwrap();
        if let Some(list) = map.get_mut(&peer) {
            list.retain(|(id, _, _)| *id != reg_id);
            if list.is_empty() {
                map.remove(&peer);
            }
        }
    }

    fn authorize_commit_atomic(
        &self,
        pins: &[RoutePin],
        service_epoch: Option<u64>,
        active_stage: Option<(RunId, StageId, u64)>,
        deadline: Instant,
        writer_deadline: Option<Instant>,
        stop: &CancellationToken,
        cancel: &AttemptCancel,
        commit_now: bool,
        on_authorized: &mut (dyn FnMut() -> Result<()> + Send),
    ) -> Result<()> {
        {
            let stages = self.endpoint.stages.lock().unwrap();
            let svc_guard = self.endpoint.pipeline_service.lock().unwrap();
            let dir = self.endpoint.pipeline_directory.lock().unwrap();
            ensure!(
                !stop.is_cancelled() && !self.endpoint.closed.load(SeqCst),
                "sim cancelled at commit permit"
            );
            let eff_deadline = writer_deadline.map_or(deadline, |wd| deadline.min(wd));
            ensure!(
                Instant::now() < eff_deadline,
                "sim attempt or writer-grace deadline expired at commit permit"
            );
            if let Some((_, stage_id, _)) = active_stage {
                ensure!(
                    stages.contains_key(&stage_id),
                    "sim hosted stage retired at commit permit"
                );
            }
            if let Some(ep) = service_epoch {
                ensure!(
                    svc_guard
                        .as_ref()
                        .is_some_and(|s| s.config.service_epoch == ep && !s.stop.is_cancelled()),
                    "sim pipeline service withdrawn at commit permit"
                );
            }
            for pin in pins {
                ensure!(
                    dir.pin_authorized(pin, |p| self.endpoint.is_banned(p)),
                    "sim pinned route invalidated or banned at commit permit"
                );
            }
            if commit_now {
                cancel.try_issue_commit_permit()?;
            } else {
                cancel.ensure_pending()?;
            }
        }
        on_authorized()
    }

    fn open_pinned_with_alpn<'a>(
        &'a self,
        pin: &'a RoutePin,
        _address: &'a [u8],
        alpn: &'static [u8],
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<(SimSend, SimRecv)>> + Send + 'a>>
    {
        Box::pin(async move {
            let peer = pin.peer;
            ensure!(!self.endpoint.closed.load(SeqCst), "local sim node closed");
            ensure!(self.check_pin(pin), "sim route pin invalidated or banned");
            ensure!(
                !self.fabric.is_partitioned(self.endpoint.id, peer),
                "sim network partitioned"
            );
            let target = self
                .fabric
                .endpoints
                .lock()
                .unwrap()
                .get(&peer)
                .cloned()
                .context("unknown sim pipeline peer")?;
            ensure!(!target.closed.load(SeqCst), "remote sim node closed");
            ensure!(!target.is_banned(&self.endpoint.id), "remote banned local");
            let delay = self.fabric.sample_delay();
            if !delay.is_zero() {
                sleep(delay).await;
            }
            ensure!(!self.endpoint.closed.load(SeqCst), "local sim node closed");
            ensure!(!target.closed.load(SeqCst), "remote sim node closed");
            ensure!(self.check_pin(pin), "sim route pin invalidated during dial");
            ensure!(!target.is_banned(&self.endpoint.id), "remote banned local");
            ensure!(
                !self.fabric.is_partitioned(self.endpoint.id, peer),
                "sim network partitioned"
            );
            let svc = target
                .pipeline_service
                .lock()
                .unwrap()
                .clone()
                .context("remote sim node has no pipeline service")?;
            ensure!(!svc.stop.is_cancelled(), "remote pipeline service stopping");
            let want_guarded = alpn == PIPELINE_GUARDED_ALPN;
            ensure!(
                svc.config.guarded == want_guarded,
                "incompatible_alpn: remote sim pipeline service guarded={} != requested {want_guarded}",
                svc.config.guarded
            );

            target.reap_tasks();
            let mut tasks = target.tasks.lock().unwrap();
            let window = self.fabric.faults.lock().unwrap().stream_window;
            let from = self.endpoint.id;
            let (a_tx, b_rx) = pipe_pair(
                self.fabric.clone(),
                SimProtocol::Pipeline,
                Direction::Request,
                from,
                peer,
                window,
                None,
            );
            let (b_tx, a_rx) = pipe_pair(
                self.fabric.clone(),
                SimProtocol::Pipeline,
                Direction::Response,
                peer,
                from,
                window,
                None,
            );
            let target_net = SimPipelineNet {
                fabric: self.fabric.clone(),
                endpoint: target.clone(),
            };
            let stop = svc.stop.child_token();
            tasks.spawn(async move {
                let res = pipeline_serve(
                    &target_net,
                    &svc.config,
                    &svc.owner,
                    &svc.shared,
                    from,
                    b_tx,
                    b_rx,
                    None,
                    None,
                    stop,
                )
                .await;
                match res {
                    Ok(rep) => {
                        if let Some(rtx) = &svc.report_tx {
                            let _ = rtx.send(rep);
                        }
                    }
                    Err(ServeEdgeError::Uncertain(rep)) => {
                        if let Some(rtx) = &svc.report_tx {
                            let _ = rtx.send(*rep);
                        }
                    }
                    Err(ServeEdgeError::GuardRejected { .. }) | Err(ServeEdgeError::Aborted(_)) => {
                    }
                }
            });
            Ok((a_tx, a_rx))
        })
    }
}

type SimBackwardReply = (Option<Vec<f32>>, Option<Instant>);

/// Command sent to a single-threaded virtual-time DST owner pump (`LocalSet`).
#[cfg_attr(not(any(test, feature = "test-hooks")), allow(dead_code))]
pub(crate) enum SimOwnerCmd {
    BeginAttempt {
        attempt: Attempt,
        service_epoch: u64,
        first: StageId,
        end: StageId,
        batch: u16,
        context: u32,
        micros: u16,
        offered_window: u16,
        deadline: Instant,
        cancel: AttemptCancel,
        reply: oneshot::Sender<Result<(OwnerAttemptHandle, u16)>>,
    },
    ReserveSlot {
        handle: OwnerAttemptHandle,
        i: u16,
        reply: oneshot::Sender<Result<()>>,
    },
    ReleaseSlot {
        handle: OwnerAttemptHandle,
        i: u16,
        reply: oneshot::Sender<Result<()>>,
    },
    ForwardOrLoss {
        handle: OwnerAttemptHandle,
        i: u16,
        input: OwnedStageInput,
        targets_u32: Vec<u32>,
        reply: oneshot::Sender<Result<(PortForwardOut, Option<Instant>)>>,
    },
    BackwardItem {
        handle: OwnerAttemptHandle,
        i: u16,
        grad_values: Vec<f32>,
        reply: oneshot::Sender<Result<SimBackwardReply>>,
    },
    PrepareStep {
        handle: OwnerAttemptHandle,
        reply: oneshot::Sender<Result<Summary>>,
    },
    ScaleStep {
        handle: OwnerAttemptHandle,
        scale: f64,
        reply: oneshot::Sender<Result<()>>,
    },
    MarkCommitStarted {
        handle: OwnerAttemptHandle,
        reply: oneshot::Sender<Result<Option<Instant>>>,
    },
    CommitOrFinish {
        handle: OwnerAttemptHandle,
        authorize: AuthorizeCommit,
        reply: oneshot::Sender<Result<(bool, u64, u64)>>,
    },
    AbortAttempt {
        handle: OwnerAttemptHandle,
        reply: oneshot::Sender<Result<()>>,
    },
    ExtendFallback {
        handle: OwnerAttemptHandle,
        reply: oneshot::Sender<Result<(OwnerAttemptHandle, u16)>>,
    },
    /// Runs a real local Full Trainer optimizer step on `SimFallbackPeer` (credits FallbackAdmission).
    FallbackLocalStep {
        x_ids: Vec<i64>,
        y_ids: Vec<i64>,
        batch: i64,
        context: i64,
        step: usize,
        step_duration: Duration,
        reply: oneshot::Sender<Result<f64>>,
    },
    Metrics {
        reply: oneshot::Sender<WorkerMetrics>,
    },
    SnapshotCanonical {
        reply: oneshot::Sender<Result<Vec<f32>>>,
    },
    Wake,
}

/// Virtual-time [`PipelineOwnerPort`] talking over a bounded queue (`P2-10`) to a `LocalSet`
/// owner pump running real LibTorch `StageWorker` / `FallbackSession` math on CPU.
#[derive(Clone)]
pub(crate) struct SimOwnerPort {
    tx: mpsc::Sender<SimOwnerCmd>,
    fallback: bool,
}

#[cfg(any(test, feature = "test-hooks"))]
impl SimOwnerPort {
    /// Creates a new bounded port backed by `tx`.
    pub(crate) fn new(tx: mpsc::Sender<SimOwnerCmd>, fallback: bool) -> Self {
        Self { tx, fallback }
    }

    /// Queries the simulated owner's [`WorkerMetrics`].
    pub(crate) async fn metrics(&self) -> Result<WorkerMetrics> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SimOwnerCmd::Metrics { reply })
            .await
            .map_err(|_| anyhow::anyhow!("sim owner stopped"))?;
        Ok(rx.await?)
    }

    /// Reads the hosted stage's canonical FP32 parameter vector at an owner safe point.
    pub(crate) async fn snapshot_canonical(&self) -> Result<Vec<f32>> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SimOwnerCmd::SnapshotCanonical { reply })
            .await
            .map_err(|_| anyhow::anyhow!("sim owner stopped"))?;
        rx.await?
    }

    /// Executes one local Full Trainer step on a simulated fallback peer, exercising real
    /// `FallbackAdmission` 8-step token refill and time-debt accounting (P2-10).
    pub(crate) async fn local_full_step(
        &self,
        x_ids: Vec<i64>,
        y_ids: Vec<i64>,
        batch: i64,
        context: i64,
        step: usize,
        step_duration: Duration,
    ) -> Result<f64> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SimOwnerCmd::FallbackLocalStep {
                x_ids,
                y_ids,
                batch,
                context,
                step,
                step_duration,
                reply,
            })
            .await
            .map_err(|_| anyhow::anyhow!("sim owner stopped"))?;
        rx.await?
    }
}

impl PipelineOwnerPort for SimOwnerPort {
    fn is_fallback(&self) -> bool {
        self.fallback
    }

    fn wake_owner(&self) {
        let _ = self.tx.try_send(SimOwnerCmd::Wake);
    }

    fn wake_callback(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        let tx = self.tx.clone();
        Some(Arc::new(move || {
            let _ = tx.try_send(SimOwnerCmd::Wake);
        }))
    }

    async fn begin_attempt(
        &self,
        attempt: Attempt,
        service_epoch: u64,
        first: StageId,
        end: StageId,
        batch: u16,
        context: u32,
        micros: u16,
        offered_window: u16,
        deadline: Instant,
        cancel: AttemptCancel,
    ) -> Result<(OwnerAttemptHandle, u16)> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SimOwnerCmd::BeginAttempt {
                attempt,
                service_epoch,
                first,
                end,
                batch,
                context,
                micros,
                offered_window,
                deadline,
                cancel,
                reply,
            })
            .await
            .map_err(|_| anyhow::anyhow!("sim owner stopped"))?;
        rx.await?
    }

    async fn extend_fallback(
        &self,
        handle: OwnerAttemptHandle,
    ) -> Result<(OwnerAttemptHandle, u16)> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SimOwnerCmd::ExtendFallback { handle, reply })
            .await
            .map_err(|_| anyhow::anyhow!("sim owner stopped"))?;
        rx.await?
    }

    async fn reserve_slot(&self, handle: OwnerAttemptHandle, i: u16) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SimOwnerCmd::ReserveSlot { handle, i, reply })
            .await
            .map_err(|_| anyhow::anyhow!("sim owner stopped"))?;
        rx.await?
    }

    async fn release_slot(&self, handle: OwnerAttemptHandle, i: u16) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SimOwnerCmd::ReleaseSlot { handle, i, reply })
            .await
            .map_err(|_| anyhow::anyhow!("sim owner stopped"))?;
        rx.await?
    }

    async fn forward_or_loss(
        &self,
        handle: OwnerAttemptHandle,
        i: u16,
        input: OwnedStageInput,
        targets_u32: Vec<u32>,
    ) -> Result<(PortForwardOut, Option<Instant>)> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SimOwnerCmd::ForwardOrLoss {
                handle,
                i,
                input,
                targets_u32,
                reply,
            })
            .await
            .map_err(|_| anyhow::anyhow!("sim owner stopped"))?;
        rx.await?
    }

    async fn backward_item(
        &self,
        handle: OwnerAttemptHandle,
        i: u16,
        grad_values: Vec<f32>,
    ) -> Result<(Option<Vec<f32>>, Option<Instant>)> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SimOwnerCmd::BackwardItem {
                handle,
                i,
                grad_values,
                reply,
            })
            .await
            .map_err(|_| anyhow::anyhow!("sim owner stopped"))?;
        rx.await?
    }

    async fn prepare_step(&self, handle: OwnerAttemptHandle) -> Result<Summary> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SimOwnerCmd::PrepareStep { handle, reply })
            .await
            .map_err(|_| anyhow::anyhow!("sim owner stopped"))?;
        rx.await?
    }

    async fn scale_step(&self, handle: OwnerAttemptHandle, scale: f64) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SimOwnerCmd::ScaleStep {
                handle,
                scale,
                reply,
            })
            .await
            .map_err(|_| anyhow::anyhow!("sim owner stopped"))?;
        rx.await?
    }

    async fn check_guard_step(
        &self,
        handle: OwnerAttemptHandle,
        scale: f64,
        _global_norm: f64,
        _mean_loss: f64,
        _is_driver: bool,
    ) -> Result<crate::core::server::owner::GuardCheckOutcome> {
        self.scale_step(handle, scale).await?;
        Ok(crate::core::server::owner::GuardCheckOutcome::Ready)
    }

    async fn record_guard_committed(&self, _mean_loss: f64, _global_norm: f64) -> Result<()> {
        Ok(())
    }

    async fn mark_commit_started(&self, handle: OwnerAttemptHandle) -> Result<Option<Instant>> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SimOwnerCmd::MarkCommitStarted { handle, reply })
            .await
            .map_err(|_| anyhow::anyhow!("sim owner stopped"))?;
        rx.await?
    }

    async fn commit_or_finish(
        &self,
        handle: OwnerAttemptHandle,
        authorize: AuthorizeCommit,
    ) -> Result<(bool, u64, u64)> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SimOwnerCmd::CommitOrFinish {
                handle,
                authorize,
                reply,
            })
            .await
            .map_err(|_| anyhow::anyhow!("sim owner stopped"))?;
        rx.await?
    }

    async fn abort_attempt(&self, handle: OwnerAttemptHandle) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(SimOwnerCmd::AbortAttempt { handle, reply })
            .await
            .map_err(|_| anyhow::anyhow!("sim owner stopped"))?;
        rx.await?
    }
}

/// Virtual-time single-stage Partial owner pump driven on a Tokio `LocalSet` (zero OS threads).
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) async fn run_sim_partial_owner<T: StageModule>(
    mut host: crate::core::server::owner::StageHost<T, crate::core::server::owner::StageOptimizer>,
    pipeline: Pipeline,
    control: StageControl,
    limits: WorkerLimits,
    origin: Instant,
    mut rx: mpsc::Receiver<SimOwnerCmd>,
) {
    let mut worker = StageWorker::new(limits);
    let mut owner_version = 1u64;
    let is_last = host.weights.module.is_last();
    loop {
        let now = origin.elapsed();
        let _ = worker.sweep(now, &mut host.optimizer);
        let next_exp = worker.next_expiry();
        let cmd = tokio::select! {
            biased;
            c = rx.recv() => match c {
                Some(cmd) => cmd,
                None => break,
            },
            _ = sleep_until(origin + next_exp.unwrap_or_default()), if next_exp.is_some() => {
                let _ = worker.sweep(origin.elapsed(), &mut host.optimizer);
                continue;
            }
        };
        let now = origin.elapsed();
        let _ = worker.sweep(now, &mut host.optimizer);
        match cmd {
            SimOwnerCmd::Wake => {}
            SimOwnerCmd::BeginAttempt {
                attempt,
                service_epoch,
                first,
                end,
                batch,
                context,
                micros,
                offered_window,
                deadline,
                cancel,
                reply,
            } => {
                let abs_deadline = deadline.saturating_duration_since(origin);
                let res = if first == host.weights.id && end == host.weights.id + 1 {
                    worker
                        .begin_attempt(
                            &mut host,
                            &pipeline,
                            attempt,
                            service_epoch,
                            batch,
                            context,
                            micros,
                            offered_window,
                            now,
                            abs_deadline,
                            cancel,
                        )
                        .map(|(k, w)| (OwnerAttemptHandle::Partial(k), w))
                } else {
                    Err(anyhow::anyhow!("sim owner stage mismatch"))
                };
                if let Err(Ok((OwnerAttemptHandle::Partial(key), _))) = reply.send(res) {
                    let _ =
                        worker.abort_attempt(Some(key), &mut host.optimizer, false, "lost_reply");
                }
            }
            SimOwnerCmd::ReserveSlot {
                handle: OwnerAttemptHandle::Partial(key),
                i,
                reply,
            } => {
                let _ = reply.send(worker.reserve_slot(&host, key, i, now));
            }
            SimOwnerCmd::ReleaseSlot {
                handle: OwnerAttemptHandle::Partial(key),
                i,
                reply,
            } => {
                let _ = reply.send(worker.release_slot(key, i));
            }
            SimOwnerCmd::ForwardOrLoss {
                handle: OwnerAttemptHandle::Partial(key),
                i,
                input,
                targets_u32,
                reply,
            } => {
                let res = (|| {
                    let out = if is_last {
                        let (loss_sum, valid_tokens, cut_grad) =
                            worker.loss_item(&host, key, i, input, &targets_u32, now)?;
                        PortForwardOut::Terminal {
                            loss_sum,
                            valid_tokens,
                            cut_grad,
                        }
                    } else {
                        PortForwardOut::Hidden(worker.forward_item(&host, key, i, input, now)?)
                    };
                    let slot_exp = worker.verify_post_native_slot(key, i, origin.elapsed())?;
                    Ok((out, slot_exp.map(|d| origin + d)))
                })();
                let _ = reply.send(res);
            }
            SimOwnerCmd::BackwardItem {
                handle: OwnerAttemptHandle::Partial(key),
                i,
                grad_values,
                reply,
            } => {
                let res = (|| {
                    let (grad, slot_exp) =
                        worker
                            .backward_item(&host, key, i, &grad_values, now, || origin.elapsed())?;
                    Ok((grad, slot_exp.map(|d| origin + d)))
                })();
                let _ = reply.send(res);
            }
            SimOwnerCmd::PrepareStep {
                handle: OwnerAttemptHandle::Partial(key),
                reply,
            } => {
                let _ =
                    reply.send(worker.prepare_step(&host, owner_version, Some(&control), key, now));
            }
            SimOwnerCmd::ScaleStep {
                handle: OwnerAttemptHandle::Partial(key),
                scale,
                reply,
            } => {
                let _ = reply.send(worker.scale_step(&mut host, key, scale, now));
            }
            SimOwnerCmd::MarkCommitStarted {
                handle: OwnerAttemptHandle::Partial(key),
                reply,
            } => {
                let _ = reply.send(
                    worker
                        .mark_commit_decision_started(key)
                        .map(|wd| wd.map(|d| origin + d)),
                );
            }
            SimOwnerCmd::CommitOrFinish {
                handle: OwnerAttemptHandle::Partial(key),
                authorize,
                reply,
            } => {
                let res = worker
                    .commit_step(
                        &mut host,
                        &mut owner_version,
                        Some(&control),
                        key,
                        now,
                        |writer_dl, mutate| authorize(writer_dl.map(|d| origin + d), mutate),
                    )
                    .map(|(_, pv, tokens, _, _)| (true, pv, tokens));
                let _ = reply.send(res);
            }
            SimOwnerCmd::AbortAttempt {
                handle: OwnerAttemptHandle::Partial(key),
                reply,
            } => {
                let _ = worker.abort_attempt(Some(key), &mut host.optimizer, false, "abort");
                let _ = reply.send(Ok(()));
            }
            SimOwnerCmd::Metrics { reply } => {
                let _ = reply.send(worker.metrics());
            }
            SimOwnerCmd::ExtendFallback { reply, .. } => {
                let _ = reply.send(Err(anyhow::anyhow!(
                    "extend_fallback is only valid on a Fallback owner"
                )));
            }
            SimOwnerCmd::SnapshotCanonical { reply } => {
                let mut vals = vec![0.0f32; host.sparta.total_elems()];
                let res = host
                    .sparta
                    .read_canonical_slice(0, &mut vals)
                    .map(|()| vals);
                let _ = reply.send(res);
            }
            _ => {}
        }
    }
}

/// Virtual-time Full-Trainer fallback owner pump driven on a Tokio `LocalSet`, exercising
/// production `FallbackSession`, `WorkerLimits`, deadline sweep, and `FallbackAdmission` (P2-10).
#[cfg(any(test, feature = "test-hooks"))]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_sim_fallback_owner<M: ModelSpec>(
    model: M,
    pipeline: Pipeline,
    tokens: TokenSpec,
    mut hosts: Vec<
        crate::core::server::owner::StageHost<M::Stage, crate::core::server::owner::StageOptimizer>,
    >,
    limits: WorkerLimits,
    max_replica_bytes: u64,
    origin: Instant,
    mut rx: mpsc::Receiver<SimOwnerCmd>,
) {
    let mut next_id = 1u64;
    let mut owner_version = 1u64;
    let mut admission = FallbackAdmission::default();
    let mut active: Option<(u64, FallbackSession<M::Stage>)> = None;
    loop {
        let now = origin.elapsed();
        if active
            .as_ref()
            .is_some_and(|(_, s)| s.is_expired_or_cancelled(now))
            && let Some((_, s)) = active.take()
        {
            s.cancel_now();
        }
        let next_exp = active.as_ref().map(|(_, s)| s.next_expiry());
        let cmd = tokio::select! {
            biased;
            c = rx.recv() => match c {
                Some(cmd) => cmd,
                None => break,
            },
            _ = sleep_until(origin + next_exp.unwrap_or_default()), if next_exp.is_some() => {
                continue;
            }
        };
        let now = origin.elapsed();
        if active
            .as_ref()
            .is_some_and(|(_, s)| s.is_expired_or_cancelled(now))
            && let Some((_, s)) = active.take()
        {
            s.cancel_now();
        }
        match cmd {
            SimOwnerCmd::Wake => {}
            SimOwnerCmd::BeginAttempt {
                first,
                end,
                batch,
                context,
                micros,
                offered_window,
                deadline,
                cancel,
                reply,
                ..
            } => {
                let abs_deadline = deadline.saturating_duration_since(origin);
                let res = if active.is_some() {
                    Err(anyhow::anyhow!("busy: sim fallback slot occupied"))
                } else if !admission.try_admit(now) {
                    Err(anyhow::anyhow!(
                        "busy: sim fallback anti-starvation budget exhausted"
                    ))
                } else {
                    FallbackSession::snapshot_from_hosts(
                        &model,
                        &pipeline,
                        &tokens,
                        &hosts,
                        first,
                        end,
                        batch,
                        context,
                        micros,
                        offered_window,
                        limits,
                        max_replica_bytes,
                        now,
                        abs_deadline,
                        cancel,
                    )
                    .map(|mut sess| {
                        sess.set_source_owner_version(owner_version);
                        let id = next_id;
                        next_id += 1;
                        let copied_bytes = sess.copied_bytes();
                        let w = sess.window();
                        active = Some((id, sess));
                        (
                            OwnerAttemptHandle::Fallback {
                                session_id: id,
                                first,
                                end,
                                copied_bytes,
                            },
                            w,
                        )
                    })
                };
                if let Err(Ok((OwnerAttemptHandle::Fallback { session_id, .. }, _))) =
                    reply.send(res)
                    && active.as_ref().is_some_and(|(cur, _)| *cur == session_id)
                    && let Some((_, sess)) = active.take()
                {
                    sess.cancel_now();
                }
            }
            SimOwnerCmd::ExtendFallback {
                handle:
                    OwnerAttemptHandle::Fallback {
                        session_id, first, ..
                    },
                reply,
            } => {
                let res = match active.as_mut() {
                    Some((cur, sess)) if *cur == session_id => sess
                        .extend_one_stage(&model, &pipeline, &tokens, &hosts, owner_version, now)
                        .map(|(new_end, w, copied_bytes)| {
                            (
                                OwnerAttemptHandle::Fallback {
                                    session_id,
                                    first,
                                    end: new_end,
                                    copied_bytes,
                                },
                                w,
                            )
                        }),
                    _ => Err(anyhow::anyhow!("missing sim fallback session")),
                };
                let _ = reply.send(res);
            }
            SimOwnerCmd::ReserveSlot {
                handle: OwnerAttemptHandle::Fallback { session_id, .. },
                i,
                reply,
            } => {
                let res = match active.as_mut() {
                    Some((cur, sess)) if *cur == session_id => sess.reserve_slot(i, now),
                    _ => Err(anyhow::anyhow!("missing sim fallback session")),
                };
                let _ = reply.send(res);
            }
            SimOwnerCmd::ReleaseSlot {
                handle: OwnerAttemptHandle::Fallback { session_id, .. },
                i,
                reply,
            } => {
                if let Some((cur, sess)) = active.as_mut()
                    && *cur == session_id
                {
                    sess.release_slot(i);
                }
                let _ = reply.send(Ok(()));
            }
            SimOwnerCmd::ForwardOrLoss {
                handle: OwnerAttemptHandle::Fallback { session_id, .. },
                i,
                input,
                targets_u32,
                reply,
            } => {
                let res = match active.as_mut() {
                    Some((cur, sess)) if *cur == session_id => (|| {
                        let (out, slot_exp) =
                            sess.forward_item(i, input, &targets_u32, now, || origin.elapsed())?;
                        let mapped = match out {
                            FallbackForwardOut::Hidden(h) => PortForwardOut::Hidden(h),
                            FallbackForwardOut::Terminal {
                                loss_sum,
                                valid_tokens,
                                cut_grad,
                            } => PortForwardOut::Terminal {
                                loss_sum,
                                valid_tokens,
                                cut_grad,
                            },
                        };
                        Ok((mapped, slot_exp.map(|d| origin + d)))
                    })(),
                    _ => Err(anyhow::anyhow!("missing sim fallback session")),
                };
                let _ = reply.send(res);
            }
            SimOwnerCmd::BackwardItem {
                handle: OwnerAttemptHandle::Fallback { session_id, .. },
                i,
                grad_values,
                reply,
            } => {
                let res = match active.as_mut() {
                    Some((cur, sess)) if *cur == session_id => (|| {
                        let (grad, slot_exp) =
                            sess.backward_item(i, &grad_values, now, || origin.elapsed())?;
                        Ok((grad, slot_exp.map(|d| origin + d)))
                    })(),
                    _ => Err(anyhow::anyhow!("missing sim fallback session")),
                };
                let _ = reply.send(res);
            }
            SimOwnerCmd::PrepareStep {
                handle: OwnerAttemptHandle::Fallback { session_id, .. },
                reply,
            } => {
                let res = match active.as_mut() {
                    Some((cur, sess)) if *cur == session_id => sess.inspect_summary(now),
                    _ => Err(anyhow::anyhow!("missing sim fallback session")),
                };
                let _ = reply.send(res);
            }
            SimOwnerCmd::ScaleStep { reply, .. } => {
                let _ = reply.send(Ok(()));
            }
            SimOwnerCmd::MarkCommitStarted { reply, .. } => {
                let _ = reply.send(Ok(None));
            }
            SimOwnerCmd::CommitOrFinish {
                handle: OwnerAttemptHandle::Fallback { session_id, .. },
                authorize,
                reply,
            } => {
                let res = (|| {
                    let (cur, sess) = active
                        .as_ref()
                        .context("stale sim FinishFallback: no active session")?;
                    ensure!(
                        *cur == session_id,
                        "stale sim FinishFallback: session id mismatch"
                    );
                    sess.verify_ready_to_finish(now)?;
                    authorize(None, &mut || Ok(()))?;
                    active = None;
                    Ok((false, 0, 0))
                })();
                let _ = reply.send(res);
            }
            SimOwnerCmd::AbortAttempt {
                handle: OwnerAttemptHandle::Fallback { session_id, .. },
                reply,
            } => {
                if active.as_ref().is_some_and(|(cur, _)| *cur == session_id)
                    && let Some((_, sess)) = active.take()
                {
                    sess.cancel_now();
                }
                let _ = reply.send(Ok(()));
            }
            SimOwnerCmd::FallbackLocalStep {
                x_ids,
                y_ids,
                batch,
                context,
                step,
                step_duration,
                reply,
            } => {
                let res = (|| {
                    let x = tch::Tensor::f_from_slice(&x_ids)?.f_view([batch, context])?;
                    let y = tch::Tensor::f_from_slice(&y_ids)?.f_view([batch, context])?;
                    let mut mods = Vec::with_capacity(hosts.len());
                    let mut opts = Vec::with_capacity(hosts.len());
                    for h in &mut hosts {
                        mods.push(&h.weights.module);
                        opts.push(h.optimizer.as_native_mut()?);
                    }
                    let loss =
                        crate::core::optimization::optimizer_sparta_async_nstep::optimize_pipeline(
                            &mods, &mut opts, &x, &y, step,
                        )?;
                    owner_version += 1;
                    for h in &mut hosts {
                        h.param_version += 1;
                    }
                    admission.record_local_step(step_duration);
                    Ok(loss)
                })();
                let _ = reply.send(res);
            }
            SimOwnerCmd::Metrics { reply } => {
                let mut m = WorkerMetrics::default();
                if let Some((_, sess)) = &active {
                    m.active_leases = sess.active_slots().max(1) as u16;
                }
                let _ = reply.send(m);
            }
            SimOwnerCmd::SnapshotCanonical { reply } => {
                let mut all = Vec::new();
                let mut err = None;
                for h in &hosts {
                    let mut v = vec![0.0f32; h.sparta.total_elems()];
                    if let Err(e) = h.sparta.read_canonical_slice(0, &mut v) {
                        err = Some(e);
                        break;
                    }
                    all.extend_from_slice(&v);
                }
                let _ = reply.send(match err {
                    Some(e) => Err(e),
                    None => Ok(all),
                });
            }
            _ => {}
        }
    }
}

/// Public test helper exposing a high-level virtual-time `ToyCausalLm` Partial/Fallback
/// cluster harness built on top of [`SimNetwork`] for `tests/simulation.rs`.
#[cfg(any(test, feature = "test-hooks"))]
pub mod partial_harness {
    use super::*;
    use crate::{
        models::{
            checkpoint::CheckpointSource, pipeline::PipelineSpec, spec::Split, toy::ToyCausalLm,
        },
        net::protocol::{pipeline_directory::ContactRole, pipeline_sentinel::PipelineSentinel},
    };
    use tch::{Device, nn::OptimizerConfig};

    /// One simulated Partial Trainer node owning a single real `StageHost` on a `LocalSet`.
    pub struct SimPartialPeer {
        /// Underlying simulated network node.
        pub node: SimNode,
        /// Hosted stage ID `k`.
        pub stage_id: StageId,
        /// Pipeline configuration.
        pub(crate) config: PipelineConfig,
        /// Owner port.
        pub(crate) owner: SimOwnerPort,
        /// Shared routing/replay/SENTINEL state.
        pub(crate) shared: Arc<Mutex<PipelineSharedState>>,
    }

    impl SimPartialPeer {
        /// Spawns a simulated Partial Trainer hosting stage `stage_id` of `toy` on `local_set`
        /// with default Toy shape `(batch=4, context=8)`.
        #[allow(clippy::too_many_arguments)]
        pub async fn spawn(
            net: &SimNetwork,
            local_set: &tokio::task::LocalSet,
            toy: &ToyCausalLm,
            assets: &crate::models::spec::VerifiedAssets,
            split: &Split,
            run_id: RunId,
            key_seed: [u8; 32],
            stage_id: StageId,
            lr: f64,
            sentinel: SentinelConfig,
            budget: &SharedBudget,
            max_window: u16,
            max_activation_bytes: u64,
            timeout: Duration,
            lease_ttl: Duration,
        ) -> Result<Self> {
            Self::spawn_with_shape(
                net,
                local_set,
                toy,
                assets,
                split,
                run_id,
                key_seed,
                stage_id,
                4,
                8,
                lr,
                sentinel,
                budget,
                max_window,
                max_activation_bytes,
                timeout,
                lease_ttl,
                None,
            )
            .await
        }

        /// Spawns a simulated Partial Trainer with explicit verified `(batch, context)` and optional step cap.
        #[allow(clippy::too_many_arguments)]
        pub async fn spawn_with_shape(
            net: &SimNetwork,
            local_set: &tokio::task::LocalSet,
            toy: &ToyCausalLm,
            assets: &crate::models::spec::VerifiedAssets,
            split: &Split,
            run_id: RunId,
            key_seed: [u8; 32],
            stage_id: StageId,
            batch: u16,
            context: u32,
            lr: f64,
            sentinel: SentinelConfig,
            budget: &SharedBudget,
            max_window: u16,
            max_activation_bytes: u64,
            timeout: Duration,
            lease_ttl: Duration,
            max_committed_steps: Option<u64>,
        ) -> Result<Self> {
            let pipeline = toy.pipeline(split)?;
            let loaded = toy.load(
                assets,
                &pipeline,
                LoadScope::Stage(stage_id),
                CheckpointSource::Base,
                Device::Cpu,
            )?;
            let weights = loaded.stages.into_iter().next().context("missing stage")?;
            let optimizer = crate::core::server::owner::StageOptimizer::Native(
                tch::nn::AdamW::default().build(&weights.store, lr)?,
            );
            let sparta = Sparta::new(&weights.store, 0)?;
            let host = crate::core::server::owner::StageHost {
                weights,
                optimizer,
                sparta,
                param_version: 1,
                stage_round: 0,
            };
            let node = net.add_keyed_node_at(
                key_seed,
                stage_id,
                LocalProgress::trainer(100.0),
                sentinel,
                budget,
            )?;
            let control = node.stage(stage_id).context("missing stage")?.control();
            let limits = RoundLimits::new(Duration::from_secs(30))?;
            let vocab = toy.metadata()?.tokens.vocab_size;
            let cfg = PipelineConfig::new(
                run_id,
                pipeline.clone(),
                limits,
                batch,
                context,
                vocab,
                ContactRole::Partial(stage_id),
                1,
                max_window,
                max_activation_bytes,
                timeout,
            )?;
            let (tx, rx) = mpsc::channel(32);
            let owner = SimOwnerPort::new(tx, false);
            let wlimits = WorkerLimits {
                max_active_leases: max_window.max(2),
                max_activation_bytes,
                max_inflight_microbatches: max_window,
                lease_ttl,
                writer_grace: timeout / 2,
                max_committed_steps,
            };
            let origin = net.fabric.origin;
            local_set.spawn_local(run_sim_partial_owner(
                host, pipeline, control, wlimits, origin, rx,
            ));

            let gate = PipelineSentinel::new(sentinel, node.peer_id())?;
            let shared = Arc::new(Mutex::new(PipelineSharedState::new(gate)));
            if stage_id > 0 {
                node.register_pipeline_service(cfg.clone(), owner.clone(), shared.clone(), None)?;
            }
            let rec = PipelineRecordV1 {
                version: 1,
                peer: node.peer_id(),
                incarnation: node.incarnation(),
                epoch: 1,
                sequence: 1,
                run_id,
                pipeline_digest: cfg.pipeline.digest(),
                stage_count: cfg.pipeline.stage_count(),
                limits,
                role: ContactRole::Partial(stage_id),
                online: true,
                fallback: false,
                max_window,
                max_activation_bytes,
                address: b"sim-addr".to_vec(),
            };
            node.publish_pipeline(rec).await?;
            Ok(Self {
                node,
                stage_id,
                config: cfg,
                owner,
                shared,
            })
        }

        /// Enables ADR 012 §5 local peer scoring on this simulated Partial node (both outbound
        /// routing and inbound pre-admission enforcement on stage `k > 0`).
        pub fn enable_peer_scoring(&mut self) -> Result<()> {
            self.config.peer_scoring_enabled = true;
            if self.stage_id > 0 {
                self.node.register_pipeline_service(
                    self.config.clone(),
                    self.owner.clone(),
                    self.shared.clone(),
                    None,
                )?;
            }
            Ok(())
        }

        /// Returns a read-only snapshot of one `PipelineEdge` peer score entry from live transport state.
        pub fn edge_score_snapshot(
            &self,
            stage_id: StageId,
            peer: PeerId,
        ) -> Option<crate::net::protocol::peer_score::PeerScoreEntry> {
            let now = self.node.fabric.elapsed();
            self.shared.lock().unwrap().scores.entry_at(
                crate::net::protocol::peer_score::ScoreKey {
                    run_id: self.config.run_id,
                    stage_id,
                    peer,
                    service: crate::net::protocol::peer_score::ServiceKind::PipelineEdge,
                },
                now,
            )
        }

        /// Returns the current `ScoreClass` of `peer` on `(stage_id, PipelineEdge)` in live transport state.
        pub fn edge_score_class(
            &self,
            stage_id: StageId,
            peer: PeerId,
        ) -> crate::net::protocol::peer_score::ScoreClass {
            let now = self.node.fabric.elapsed();
            self.shared.lock().unwrap().scores.classify(
                crate::net::protocol::peer_score::ScoreKey {
                    run_id: self.config.run_id,
                    stage_id,
                    peer,
                    service: crate::net::protocol::peer_score::ServiceKind::PipelineEdge,
                },
                now,
            )
        }

        /// Records a direct `PipelineEdge` score outcome in this node's live transport table for DST.
        pub fn inject_edge_score_for_test(
            &self,
            stage_id: StageId,
            peer: PeerId,
            outcome: crate::net::protocol::peer_score::ScoreOutcome,
        ) {
            let now = self.node.fabric.elapsed();
            self.shared.lock().unwrap().scores.record(
                crate::net::protocol::peer_score::ScoreKey {
                    run_id: self.config.run_id,
                    stage_id,
                    peer,
                    service: crate::net::protocol::peer_score::ServiceKind::PipelineEdge,
                },
                outcome,
                now,
            );
        }

        /// Runs one complete driver attempt from stage 0, returning `(mean_loss, window, forward_bytes, backward_bytes)`.
        pub async fn drive_step(
            &self,
            attempt_seq: u64,
            microbatches: Vec<(Vec<i64>, Vec<u32>)>,
            batch: u16,
            context: u32,
            offered_window: u16,
        ) -> Result<(f64, u16, u64, u64)> {
            let rep = self
                .node
                .drive_pipeline_attempt(
                    &self.config,
                    &self.owner,
                    &self.shared,
                    attempt_seq,
                    microbatches,
                    batch,
                    context,
                    offered_window,
                )
                .await?;
            Ok((
                rep.mean_loss.unwrap_or(f64::NAN),
                rep.window,
                rep.forward_bytes,
                rep.backward_bytes,
            ))
        }

        /// Reads this stage's current canonical FP32 parameter vector.
        pub async fn canonical_weights(&self) -> Result<Vec<f32>> {
            self.owner.snapshot_canonical().await
        }

        /// Queries live/peak lease and byte metrics on this Partial owner.
        pub async fn worker_metrics(&self) -> Result<(u16, u16, u64, u64, u64, u64)> {
            let m = self.owner.metrics().await?;
            Ok((
                m.active_leases,
                m.peak_leases,
                m.active_bytes,
                m.peak_bytes,
                m.ttl_evictions,
                m.committed_steps,
            ))
        }

        /// Asserts zero leaked owner leases/bytes and shuts down cleanly (P2-10).
        pub async fn shutdown(&self) {
            if let Ok(m) = self.owner.metrics().await {
                assert_eq!(
                    m.active_leases, 0,
                    "leaked active_leases on Partial stage {} at shutdown",
                    self.stage_id
                );
                assert_eq!(
                    m.active_bytes, 0,
                    "leaked active_bytes on Partial stage {} at shutdown",
                    self.stage_id
                );
            }
            self.node.shutdown().await;
        }
    }

    /// One simulated Full Trainer node serving frozen-CPU fallback intervals on a `LocalSet`.
    pub struct SimFallbackPeer {
        /// Underlying simulated network node.
        pub node: SimNode,
        /// Owner port.
        pub(crate) owner: SimOwnerPort,
    }

    impl SimFallbackPeer {
        /// Spawns a simulated Full Trainer advertising `fallback = true` over all stages `0..S`.
        #[allow(clippy::too_many_arguments)]
        pub async fn spawn(
            net: &SimNetwork,
            local_set: &tokio::task::LocalSet,
            toy: ToyCausalLm,
            assets: &crate::models::spec::VerifiedAssets,
            split: &Split,
            run_id: RunId,
            key_seed: [u8; 32],
            lr: f64,
            sentinel: SentinelConfig,
            budget: &SharedBudget,
            max_window: u16,
            max_activation_bytes: u64,
            max_replica_bytes: u64,
            timeout: Duration,
        ) -> Result<Self> {
            let pipeline = toy.pipeline(split)?;
            let loaded = toy.load(
                assets,
                &pipeline,
                LoadScope::Full,
                CheckpointSource::Base,
                Device::Cpu,
            )?;
            let mut hosts = Vec::with_capacity(loaded.stages.len());
            for weights in loaded.stages {
                let optimizer = crate::core::server::owner::StageOptimizer::Native(
                    tch::nn::AdamW::default().build(&weights.store, lr)?,
                );
                let sparta = Sparta::new(&weights.store, 0)?;
                hosts.push(crate::core::server::owner::StageHost {
                    weights,
                    optimizer,
                    sparta,
                    param_version: 1,
                    stage_round: 0,
                });
            }
            let node = net.add_keyed_node_at(
                key_seed,
                0,
                LocalProgress::trainer(100.0),
                sentinel,
                budget,
            )?;
            let limits = RoundLimits::new(Duration::from_secs(30))?;
            let tokens = toy.metadata()?.tokens;
            let cfg = PipelineConfig::new(
                run_id,
                pipeline.clone(),
                limits,
                4,
                8,
                tokens.vocab_size,
                ContactRole::Full,
                1,
                max_window,
                max_activation_bytes,
                timeout,
            )?;
            let (tx, rx) = mpsc::channel(32);
            let owner = SimOwnerPort::new(tx, true);
            let wlimits = WorkerLimits {
                max_active_leases: max_window.max(2),
                max_activation_bytes,
                max_inflight_microbatches: max_window,
                lease_ttl: timeout,
                writer_grace: timeout / 2,
                max_committed_steps: None,
            };
            local_set.spawn_local(run_sim_fallback_owner(
                toy,
                pipeline,
                tokens,
                hosts,
                wlimits,
                max_replica_bytes,
                net.fabric.origin,
                rx,
            ));
            let gate = PipelineSentinel::new(sentinel, node.peer_id())?;
            let shared = Arc::new(Mutex::new(PipelineSharedState::new(gate)));
            node.register_pipeline_service(cfg.clone(), owner.clone(), shared, None)?;
            let rec = PipelineRecordV1 {
                version: 1,
                peer: node.peer_id(),
                incarnation: node.incarnation(),
                epoch: 1,
                sequence: 1,
                run_id,
                pipeline_digest: cfg.pipeline.digest(),
                stage_count: cfg.pipeline.stage_count(),
                limits,
                role: ContactRole::Full,
                online: true,
                fallback: true,
                max_window,
                max_activation_bytes,
                address: b"sim-fallback-addr".to_vec(),
            };
            node.publish_pipeline(rec).await?;
            Ok(Self { node, owner })
        }

        /// Runs a local Full Trainer optimization step on this peer (testing zero fallback
        /// contamination of Adam moments AND refilling `FallbackAdmission` 8-step quota, P2-10).
        pub async fn local_step(
            &self,
            x_ids: Vec<i64>,
            y_ids: Vec<i64>,
            batch: i64,
            context: i64,
            step: usize,
            step_duration: Duration,
        ) -> Result<f64> {
            self.owner
                .local_full_step(x_ids, y_ids, batch, context, step, step_duration)
                .await
        }

        /// Reads the Full Trainer's live canonical FP32 parameter vector across all stages.
        pub async fn canonical_weights(&self) -> Result<Vec<f32>> {
            self.owner.snapshot_canonical().await
        }

        /// Asserts zero leaked active fallback session/slots and shuts down cleanly (P2-10).
        pub async fn shutdown(&self) {
            if let Ok(m) = self.owner.metrics().await {
                assert_eq!(
                    m.active_leases, 0,
                    "leaked active fallback session/slots at shutdown"
                );
            }
            self.node.shutdown().await;
        }
    }
}
