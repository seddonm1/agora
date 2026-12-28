//! Deterministic virtual-time simulation network for [`PeerNet`].
//!
//! Runs the exact production `SpartaDispatcher`, `elect`, `execute`,
//! `ByteBudget`, [`ProgressTable`], [`StageSchedule`](crate::net::protocol::scheduling::StageSchedule),
//! [`SentinelGate`], and [`BanTable`](crate::net::protocol::sentinel::BanTable) over in-memory QUIC-semantics byte pipes
//! with domain-separated seeded PRNG streams, in-thread deterministic CPU
//! execution under the workspace budget, configurable latency/jitter, gossip
//! drops, live partitions, mid-stream cuts, and flow-control stalls.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, Ordering::SeqCst},
    },
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use tokio::{
    sync::watch,
    task::JoinSet,
    time::{Instant, sleep, sleep_until},
};

use crate::{
    net::{
        protocol::{
            AveragingMode, GroupId, PeerId, RunId,
            all_reduce::Evidence,
            ledger::{
                AttestationKey, PeerLedgerStats, ReceiptAttestation, ReceiptKey, WorkLedger,
                WorkReceipt,
            },
            matchmaking::{GroupInfo, JoinGroupReq, RoundLimits},
            progress::{Event, LocalProgress, ProgressTable, StageProgress},
            scheduling::{Remotes, RoundLease, SeekingGuard, StageControl},
            sentinel::{Accusation, SentinelConfig, SentinelGate, SentinelMode},
        },
        transport::{
            OrgStore, TransferStats,
            budget::ByteBudget,
            io::{
                CpuExecutor, Membership, Organization, PeerNet, RecvHalf, SendHalf, SpartaNet,
                StreamTransport,
            },
            streams::{self, SpartaDispatcher},
        },
    },
    tch::{Sparta, WireCodec},
};

const DEFAULT_WINDOW: usize = 256 * 1024;
/// Largest QUIC variable-length integer used for application error codes.
const MAX_CODE: u64 = (1 << 62) - 1;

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
    from: PeerId,
    to: PeerId,
    is_upload: bool,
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
    from: PeerId,
    to: PeerId,
    is_upload: bool,
    window: usize,
    delay: Option<Duration>,
) -> (SimSend, SimRecv) {
    let (notify, rx) = watch::channel(0u64);
    let state = Arc::new(Mutex::new(PipeState {
        from,
        to,
        is_upload,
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
                let limit = if s.is_upload {
                    self.fabric.cut_upload(s.from)
                } else {
                    None
                };
                if limit.is_some_and(|n| s.written_total >= n) {
                    s.abort(1);
                    bail!("sim injected mid-stream cut");
                }
                if self.fabric.is_link_blocked(s.from, s.to) || avail == 0 {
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
                        let n = data
                            .len()
                            .min(avail)
                            .min(limit.unwrap_or(usize::MAX) - s.written_total);
                        s.buf.extend(&data[..n]);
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

struct NodeState {
    id: PeerId,
    dispatcher: Arc<SpartaDispatcher<SimSend, SimRecv>>,
    table: Mutex<ProgressTable<PeerId>>,
    table_tx: watch::Sender<u64>,
    control: StageControl,
    sentinel: Arc<Mutex<SentinelGate>>,
    org: Mutex<OrgStore<Accusation>>,
    ledger: Mutex<SimLedgerStore>,
    /// Start a single expiry worker when a Tokio runtime is available.
    expiry_started: AtomicBool,
    tasks: Mutex<JoinSet<()>>,
    closed: AtomicBool,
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

impl NodeState {
    /// Expire stale progress independently of traffic. Heartbeat broadcasts in
    /// the simulator remain explicit so a silent peer really can expire.
    fn start_expiry(self: &Arc<Self>, origin: Instant) {
        if tokio::runtime::Handle::try_current().is_err() || self.expiry_started.swap(true, SeqCst)
        {
            return;
        }
        let weak = Arc::downgrade(self);
        let mut changes = self.table_tx.subscribe();
        let mut tasks = self.tasks.lock().unwrap();
        if self.closed.load(SeqCst) {
            return;
        }
        tasks.spawn(async move {
            loop {
                changes.mark_unchanged();
                let Some(state) = weak.upgrade() else { return };
                let next = state.table.lock().unwrap().next_expiry(origin.elapsed());
                drop(state);
                tokio::select! {
                    biased;
                    changed = changes.changed() => if changed.is_err() { return; },
                    _ = sleep_until(origin + next.unwrap_or_default()), if next.is_some() => {
                        let Some(state) = weak.upgrade() else { return };
                        let effects = state.table.lock().unwrap().handle(origin.elapsed(), Event::Timer);
                        if effects.table_changed {
                            state.table_tx.send_modify(|v| *v = v.wrapping_add(1));
                        }
                    }
                }
            }
        });
    }

    fn reap_tasks(&self) {
        let mut tasks = self.tasks.lock().unwrap();
        while tasks.try_join_next().is_some() {}
    }
}

struct FabricState {
    origin: Instant,
    run_id: RunId,
    stage_id: u16,
    rng_groups: Mutex<SimRng>,
    rng_gossip: Mutex<SimRng>,
    rng_latency: Mutex<SimRng>,
    rng_incarnation: Mutex<SimRng>,
    faults: Mutex<FaultConfig>,
    partitioned: Mutex<BTreeSet<(PeerId, PeerId)>>,
    stalled_peers: Mutex<BTreeSet<PeerId>>,
    cut_upload_bytes: Mutex<HashMap<PeerId, usize>>,
    pipes: Mutex<Vec<Weak<Mutex<PipeState>>>>,
    nodes: Mutex<BTreeMap<PeerId, Arc<NodeState>>>,
}

impl FabricState {
    fn elapsed(&self) -> Duration {
        self.origin.elapsed()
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
        let targets: Vec<Arc<NodeState>> = self
            .nodes
            .lock()
            .unwrap()
            .values()
            .filter(|n| n.id != from && !n.closed.load(SeqCst))
            .cloned()
            .collect();
        let now = self.elapsed();
        for target in targets {
            if self.is_partitioned(from, target.id) {
                continue;
            }
            if target.org.lock().unwrap().bans.is_banned(&from) {
                continue;
            }
            if self.rng_gossip.lock().unwrap().chance(drop_rate) {
                continue;
            }
            let effects = target
                .table
                .lock()
                .unwrap()
                .handle(now, Event::Received(record.clone()));
            if effects.table_changed {
                target.table_tx.send_modify(|v| *v = v.wrapping_add(1));
            }
        }
    }

    fn deliver_accusation(&self, from: PeerId, acc: Accusation) {
        let drop_rate = self.faults.lock().unwrap().gossip_drop_rate;
        let targets: Vec<Arc<NodeState>> = self
            .nodes
            .lock()
            .unwrap()
            .values()
            .filter(|n| n.id != from && !n.closed.load(SeqCst))
            .cloned()
            .collect();
        for target in targets {
            if self.is_partitioned(from, target.id) {
                continue;
            }
            if target.org.lock().unwrap().bans.is_banned(&from) {
                continue;
            }
            if self.rng_gossip.lock().unwrap().chance(drop_rate) {
                continue;
            }
            self.apply_accusation(&target, &acc);
        }
    }

    fn apply_accusation(&self, node: &NodeState, acc: &Accusation) -> bool {
        if !acc.is_valid() {
            return false;
        }
        let update = node.org.lock().unwrap().observe(acc, acc.clone());
        if let Some(banned) = update.newly_banned {
            node.dispatcher.ban(banned);
            let local_id = node.id;
            self.abort_pipes_matching(2, |a, b| {
                (a == local_id && b == banned) || (a == banned && b == local_id)
            });
            node.table.lock().unwrap().remove_peer(&banned);
            node.table_tx.send_modify(|v| *v = v.wrapping_add(1));
        }
        update.newly_recorded
    }

    fn deliver_receipt(&self, from: PeerId, receipt: WorkReceipt) {
        let drop_rate = self.faults.lock().unwrap().gossip_drop_rate;
        let targets: Vec<Arc<NodeState>> = self
            .nodes
            .lock()
            .unwrap()
            .values()
            .filter(|n| n.id != from && !n.closed.load(SeqCst))
            .cloned()
            .collect();
        for target in targets {
            if self.is_partitioned(from, target.id)
                || target.org.lock().unwrap().bans.is_banned(&from)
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
        let targets: Vec<Arc<NodeState>> = self
            .nodes
            .lock()
            .unwrap()
            .values()
            .filter(|n| n.id != from && !n.closed.load(SeqCst))
            .cloned()
            .collect();
        for target in targets {
            if self.is_partitioned(from, target.id)
                || target.org.lock().unwrap().bans.is_banned(&from)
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

    /// Replays per-node organization accusation and work-ledger caches across reachable
    /// live neighbors until a pass admits nothing. With gossip loss enabled,
    /// subsequent ticks can deliver records missed during an earlier pass.
    fn replay_org_topic(&self) {
        let drop_rate = self.faults.lock().unwrap().gossip_drop_rate;
        let nodes: Vec<Arc<NodeState>> = self
            .nodes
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
                if cached.is_empty() && receipts.is_empty() && attestations.is_empty() {
                    continue;
                }
                for dst in &nodes {
                    if src.id == dst.id
                        || self.is_partitioned(src.id, dst.id)
                        || dst.org.lock().unwrap().bans.is_banned(&src.id)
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
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn broadcast_node_progress(self: &Arc<Self>, state: &NodeState) {
        if state.closed.load(SeqCst) {
            return;
        }
        let now = self.elapsed();
        let progress = state.control.progress();
        let effects = state
            .table
            .lock()
            .unwrap()
            .handle(now, Event::Update(progress));
        if effects.table_changed {
            state.table_tx.send_modify(|v| *v = v.wrapping_add(1));
        }
        if let Some(b) = effects.broadcast {
            let record = StageProgress {
                author: state.id,
                incarnation: b.incarnation,
                sequence: b.sequence,
                address: state.id,
                run_id: self.run_id,
                stage_id: self.stage_id,
                stage_round: b.progress.stage_round,
                closed_round: b.progress.closed_round,
                since_sync_tokens: b.progress.since_sync_tokens,
                bandwidth_mbps: b.progress.bandwidth_mbps,
                mode: b.progress.mode,
                looking_for_round: b.progress.looking_for_round,
                ghost: b.progress.ghost,
            };
            self.deliver_progress(state.id, record);
        }
    }
}

/// A simulated process with seven byte lanes totaling 32 MiB. Nodes share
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
                stage_id,
                rng_groups: Mutex::new(SimRng::new(seed ^ 0x1111_2222_3333_4444)),
                rng_gossip: Mutex::new(SimRng::new(seed ^ 0x5555_6666_7777_8888)),
                rng_latency: Mutex::new(SimRng::new(seed ^ 0x9999_AAAA_BBBB_CCCC)),
                rng_incarnation: Mutex::new(SimRng::new(seed ^ 0xDDDD_EEEE_FFFF_0001)),
                faults: Mutex::new(faults),
                partitioned: Mutex::default(),
                stalled_peers: Mutex::default(),
                cut_upload_bytes: Mutex::default(),
                pipes: Mutex::default(),
                nodes: Mutex::default(),
            }),
        }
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

    /// Injects a mid-stream reset on `peer`'s outbound upload streams after `bytes` written.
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

    /// Replays per-node organization-topic accusations across all reachable nodes.
    pub fn sync_org_topic(&self) {
        self.fabric.replay_org_topic();
    }

    /// Opens a standalone pair of simulated QUIC halves between `from` and `to`
    /// for low-level pipe semantics testing (respects live faults & window).
    pub fn raw_pipe(&self, from: PeerId, to: PeerId, delay: Duration) -> (SimSend, SimRecv) {
        let window = self.fabric.faults.lock().unwrap().stream_window;
        pipe_pair(self.fabric.clone(), from, to, true, window, Some(delay))
    }

    /// Largest committed prefix on a live upload, including stream controls.
    /// Useful for arming a fault after the first body fragment reaches the receiver.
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
                    && s.is_upload
                    && !s.fin
                    && s.reset.is_none()
                    && s.stopped.is_none())
                .then_some(s.written_total)
            })
            .max()
            .unwrap_or_default()
    }

    /// Adds a new peer node to the simulation fabric and replays reachable org accusations.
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
        let gate = SentinelGate::new(sentinel)?;
        let (publisher, _local_rx) = watch::channel(initial.clone());
        let control = StageControl::new(initial.clone(), publisher);
        let (table_tx, _) = watch::channel(0u64);
        let table = ProgressTable::new(
            id,
            self.fabric.rng_incarnation.lock().unwrap().next_u64(),
            self.fabric.run_id,
            self.fabric.stage_id,
            initial,
        );
        let state = Arc::new(NodeState {
            id,
            dispatcher: Arc::new(SpartaDispatcher::with_budget(budget.0.shared_endpoint())),
            table: Mutex::new(table),
            table_tx,
            control,
            sentinel: Arc::new(Mutex::new(gate)),
            org: Mutex::new(OrgStore::new(id, sentinel.ban_quorum)),
            ledger: Mutex::default(),
            expiry_started: AtomicBool::new(false),
            tasks: Mutex::default(),
            closed: AtomicBool::new(false),
        });
        {
            let mut nodes = self.fabric.nodes.lock().unwrap();
            ensure!(!nodes.contains_key(&id), "duplicate sim peer");
            nodes.insert(id, state.clone());
        }
        state.start_expiry(self.fabric.origin);
        // Reconcile existing reachable org accusations for late joiners (anti-entropy).
        self.fabric.replay_org_topic();
        let node = SimNode {
            fabric: self.fabric.clone(),
            state,
        };
        node.broadcast_progress();
        Ok(node)
    }

    /// Broadcasts every live node's current `StageProgress` (gossip heartbeat tick).
    pub fn tick_gossip(&self) {
        let nodes: Vec<Arc<NodeState>> = self
            .fabric
            .nodes
            .lock()
            .unwrap()
            .values()
            .filter(|n| !n.closed.load(SeqCst))
            .cloned()
            .collect();
        for node in nodes {
            self.fabric.broadcast_node_progress(&node);
        }
        self.fabric.replay_org_topic();
    }
}

/// [`PeerNet`] implementation backed by [`SimNetwork`].
#[derive(Clone)]
pub struct SimPeerNet {
    fabric: Arc<FabricState>,
    state: Arc<NodeState>,
}

impl StreamTransport for SimPeerNet {
    type Send = SimSend;
    type Recv = SimRecv;

    fn peer_id(&self) -> PeerId {
        self.state.id
    }

    async fn open_bi(&self, peer: PeerId) -> Result<(SimSend, SimRecv)> {
        ensure!(!self.state.closed.load(SeqCst), "local sim node closed");
        ensure!(!self.is_banned(&peer), "remote sim peer is banned");
        ensure!(
            !self.fabric.is_partitioned(self.state.id, peer),
            "sim network partitioned"
        );
        let target = self
            .fabric
            .nodes
            .lock()
            .unwrap()
            .get(&peer)
            .cloned()
            .context("unknown sim peer")?;
        ensure!(!target.closed.load(SeqCst), "remote sim node closed");
        ensure!(
            !target.org.lock().unwrap().bans.is_banned(&self.state.id),
            "sim peer banned"
        );
        let delay = self.fabric.sample_delay();
        if !delay.is_zero() {
            sleep(delay).await;
        }
        // Re-check liveness, partition, and bans after dial latency.
        ensure!(!self.state.closed.load(SeqCst), "local sim node closed");
        ensure!(!target.closed.load(SeqCst), "remote sim node closed");
        ensure!(!self.is_banned(&peer), "remote sim peer is banned");
        ensure!(
            !target.org.lock().unwrap().bans.is_banned(&self.state.id),
            "sim peer banned"
        );
        ensure!(
            !self.fabric.is_partitioned(self.state.id, peer),
            "sim network partitioned"
        );

        target.reap_tasks();
        let mut tasks = target.tasks.lock().unwrap();
        let window = self.fabric.faults.lock().unwrap().stream_window;
        let (a_tx, b_rx) = pipe_pair(self.fabric.clone(), self.state.id, peer, true, window, None);
        let (b_tx, a_rx) = pipe_pair(
            self.fabric.clone(),
            peer,
            self.state.id,
            false,
            window,
            None,
        );
        let from = self.state.id;
        let target_disp = target.dispatcher.clone();
        // Pipes are now visible to shutdown/ban. Serialize the final check and
        // task registration with draining the destination's JoinSet.
        ensure!(
            !self.state.closed.load(SeqCst)
                && !target.closed.load(SeqCst)
                && !self.is_banned(&peer)
                && !target.org.lock().unwrap().bans.is_banned(&from)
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
        self.state.control.progress().mode
    }

    fn remotes(&self) -> Remotes {
        if self.state.closed.load(SeqCst) {
            return Remotes::default();
        }
        Remotes::from_table(
            &self.state.table.lock().unwrap(),
            self.fabric.elapsed(),
            |p| self.is_banned(p),
        )
    }

    fn membership_watch(&self) -> Self::Watch {
        self.state.start_expiry(self.fabric.origin);
        self.state.table_tx.subscribe()
    }
}

impl CpuExecutor for SimPeerNet {
    async fn run_cpu<T: Send + 'static>(
        &self,
        job: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<T> {
        self.state.dispatcher.budget.cpu_inline(job).await
    }
}

impl Organization for SimPeerNet {
    fn is_banned(&self, peer: &PeerId) -> bool {
        self.state.org.lock().unwrap().bans.is_banned(peer)
    }

    fn accuse(&self, acc: Accusation) {
        if self.state.closed.load(SeqCst)
            || !acc.is_valid()
            || acc.accuser != self.state.id
            || self.state.sentinel.lock().unwrap().config().mode != SentinelMode::Enforce
        {
            return;
        }
        let should_send = self
            .state
            .org
            .lock()
            .unwrap()
            .bans
            .should_issue(acc.target, acc.round);
        if !should_send {
            return;
        }
        if self.fabric.apply_accusation(&self.state, &acc) {
            self.fabric.deliver_accusation(self.state.id, acc);
        }
    }

    fn record_work_receipt(&self, receipt: WorkReceipt) {
        if self.state.closed.load(SeqCst) || !receipt.is_valid() || receipt.issuer != self.state.id
        {
            return;
        }
        if self
            .state
            .ledger
            .lock()
            .unwrap()
            .observe_receipt(receipt.clone())
        {
            self.fabric.deliver_receipt(self.state.id, receipt);
        }
    }

    fn attest_work_receipt(&self, attestation: ReceiptAttestation) {
        if self.state.closed.load(SeqCst)
            || !attestation.is_valid()
            || attestation.attester != self.state.id
        {
            return;
        }
        if self
            .state
            .ledger
            .lock()
            .unwrap()
            .observe_attestation(attestation.clone())
        {
            self.fabric.deliver_attestation(self.state.id, attestation);
        }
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
        &self.state.dispatcher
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

/// Simulated peer node running the exact production protocol and transport loops.
pub struct SimNode {
    fabric: Arc<FabricState>,
    state: Arc<NodeState>,
}

impl SimNode {
    /// Returns this node's authenticated peer identity.
    pub fn peer_id(&self) -> PeerId {
        self.state.id
    }

    /// Returns the local [`StageControl`] handle.
    pub fn control(&self) -> StageControl {
        self.state.control.clone()
    }

    /// Returns `true` if `peer` is currently banned on this node.
    pub fn is_banned(&self, peer: &PeerId) -> bool {
        self.state.org.lock().unwrap().bans.is_banned(peer)
    }

    /// Returns the current number of distinct votes recorded against `target`.
    pub fn ban_votes(&self, target: &PeerId) -> usize {
        self.state.org.lock().unwrap().bans.vote_count(target)
    }

    /// Returns a deterministic snapshot of post-SENTINEL attested credits across all peers.
    pub fn ledger_snapshot(&self) -> BTreeMap<PeerId, PeerLedgerStats> {
        let org = self.state.org.lock().unwrap();
        let ledger = self.state.ledger.lock().unwrap();
        ledger.ledger.snapshot(|p| org.bans.is_banned(p))
    }

    /// Returns post-SENTINEL attested credits for a single `peer`.
    pub fn peer_credits(&self, peer: &PeerId) -> PeerLedgerStats {
        let org = self.state.org.lock().unwrap();
        let ledger = self.state.ledger.lock().unwrap();
        ledger.ledger.peer_stats(peer, |p| org.bans.is_banned(p))
    }

    /// Returns `(live_bytes, peak_bytes, peak_cpu_jobs)` for this node's possibly shared 32 MiB budget.
    pub fn budget_metrics(&self) -> (usize, usize, usize) {
        self.state.dispatcher.budget.metrics()
    }

    /// Returns `(active_match_routes, active_reducer_routes)` for leak assertions.
    pub fn active_routes(&self) -> (usize, usize) {
        self.state.dispatcher.active_routes()
    }

    /// Returns a [`SimPeerNet`] handle for this node.
    pub fn net(&self) -> SimPeerNet {
        SimPeerNet {
            fabric: self.fabric.clone(),
            state: self.state.clone(),
        }
    }

    /// Records `tokens` from a local optimizer step and broadcasts updated progress.
    pub fn record_step(&self, tokens: u64) -> Result<()> {
        self.state.control.record_step(tokens)?;
        self.broadcast_progress();
        Ok(())
    }

    /// Broadcasts this node's current `LocalProgress` through the simulated gossip fabric.
    pub fn broadcast_progress(&self) {
        self.fabric.broadcast_node_progress(&self.state);
    }

    /// Checks whether a round is due according to [`StageSchedule::should_seek_round`](crate::net::protocol::scheduling::StageSchedule::should_seek_round).
    pub fn due(&self, threshold: u64, interval: Duration, drain: bool) -> Result<Option<u64>> {
        let remotes = self.net().remotes();
        self.state.control.change(|s| {
            s.should_seek_round(self.fabric.elapsed(), remotes, threshold, interval, drain)
        })
    }

    fn clock_fn(&self) -> Arc<dyn Fn() -> Duration + Send + Sync> {
        let fabric = self.fabric.clone();
        Arc::new(move || fabric.elapsed())
    }

    fn broadcast_fn(&self) -> Arc<dyn Fn() + Send + Sync> {
        let fabric = self.fabric.clone();
        let state = self.state.clone();
        Arc::new(move || fabric.broadcast_node_progress(&state))
    }

    /// Runs one complete production `elect -> accept -> execute -> apply` round on `sparta`.
    ///
    /// Uses the shared RAII `SeekingGuard` and `RoundLease` from `scheduling` so
    /// cancelling the returned future at any `.await` cleanly rolls back seeking/inflight
    /// state and tokens. Returns `Ok(None)` if matchmaking skipped (solo/timeout/no group).
    pub async fn run_round(
        &self,
        round: u64,
        sparta: &mut Sparta,
        codec: WireCodec,
        limits: RoundLimits,
    ) -> Result<Option<SimRoundResult>> {
        ensure!(!self.state.closed.load(SeqCst), "sim node closed");
        let net = self.net();
        let p = self.state.control.progress();
        let req = JoinGroupReq {
            run_id: self.fabric.run_id,
            stage_id: self.fabric.stage_id,
            round,
            peer_id: self.state.id,
            bandwidth_mbps: p.bandwidth_mbps,
            mode: p.mode,
            layout_fingerprint: sparta.layout_fingerprint(),
            codec,
            partition_elems: sparta.partition_len(round) as u64,
            limits,
        };
        req.validate()?;
        let mut route = self.state.dispatcher.match_route(&req)?;
        self.state.control.seeking(round)?;
        let mut seek_guard = SeekingGuard::new(
            self.state.control.clone(),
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
            _ = self.state.dispatcher.stop.cancelled() => bail!("sim node closed"),
            res = streams::elect(&net, req, &mut route) => res,
            _ = rebroadcast => unreachable!(),
        };
        let mut reservation = match election? {
            Some(res) => res,
            None => {
                // Dropping `seek_guard` clears `looking_for_round`, backs off, and broadcasts.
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
                .all(|(p, _)| !self.is_banned(p)),
            "banned member"
        );
        let key = reservation.group.key();
        let weight = seek_guard.control().change(|s| s.accept(key))?;
        seek_guard.disarm();
        let mut lease = RoundLease::new(
            self.state.control.clone(),
            self.clock_fn(),
            Some(self.broadcast_fn()),
            key,
        );
        self.broadcast_progress();

        let snapshot = sparta.snapshot(reservation.group.snapshot_key())?;
        let (means, evidence, stats) = tokio::select! {
            biased;
            _ = self.state.dispatcher.stop.cancelled() => bail!("sim node closed"),
            r = streams::execute(
            &net,
            &mut reservation,
            self.state.sentinel.clone(),
            snapshot.clone(),
            weight,
        ) => r?,
        };
        ensure!(!self.state.closed.load(SeqCst), "sim node closed");
        let group = reservation.group.clone();
        drop(reservation);

        let updated_elems = sparta.apply_chunks(&snapshot, group.snapshot_key(), &means)?;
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

    /// Unregister exactly once so stale handles cannot shut down a replacement.
    fn stop(&self) {
        let mut nodes = self.fabric.nodes.lock().unwrap();
        if self.state.closed.swap(true, SeqCst) {
            return;
        }
        let id = self.state.id;
        self.state.dispatcher.stop.cancel();
        self.state.dispatcher.budget.stop_admission();
        self.state.table_tx.send_modify(|v| *v = v.wrapping_add(1));
        self.state.control.cancel_pending(self.fabric.elapsed());
        self.fabric
            .abort_pipes_matching(1, |a, b| a == id || b == id);
        nodes.remove(&id);
        self.state.tasks.lock().unwrap().abort_all();
    }

    /// Shuts down all inbound simulation handler tasks, aborts active pipes,
    /// and drains the byte budget.
    pub async fn shutdown(&self) {
        self.stop();
        let mut tasks = std::mem::take(&mut *self.state.tasks.lock().unwrap());
        tasks.shutdown().await;
        self.state.dispatcher.budget.close().await;
    }

    /// Asserts core safety, schedule-cleanliness, & resource-leak invariants for this node.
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
        self.state.control.assert_clean()?;
        Ok(())
    }
}

impl Drop for SimNode {
    fn drop(&mut self) {
        self.stop();
    }
}
