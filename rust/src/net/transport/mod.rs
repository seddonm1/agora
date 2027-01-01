//! One process-wide Iroh router. Stages own independent discovery, generation
//! fencing, and round leases.
pub(crate) mod boundary;
pub(crate) mod budget;
pub(crate) mod follow;
mod gossip;
pub mod io;
mod org_doc;
pub(crate) mod org_store;
mod org_v3;
pub(crate) mod pipeline;
pub(crate) mod streams;
#[cfg(feature = "test-hooks")]
pub mod test_hooks;

use crate::{
    core::server::stage_worker::AttemptCancel,
    data::{CorpusId, DocumentCoordinate},
    models::spec::{Digest, LoadScope, StageId},
    net::protocol::{
        AveragingMode, GroupId, PeerId, RunId,
        all_reduce::Evidence,
        boundary::{
            BOUNDARY_ALPN, BoundaryRequest, RequestBody, sign_request, verify_request_proof,
        },
        ledger::{PeerLedgerStats, ReceiptAttestation, WorkLedger, WorkReceipt},
        matchmaking::{GroupInfo, JoinGroupReq, RoundLimits},
        observer::{DocOrder, ObserverDirectory, ObserverFact, ObserverRecordV1},
        pipeline::{
            Control as PipelineControl, OpenBody as PipelineOpenBody, PIPELINE_ALPN,
            PIPELINE_GUARDED_ALPN, RESET_BANNED as PIPELINE_RESET_BANNED,
            RESET_OVERLOADED as PIPELINE_RESET_OVERLOADED, sign_open, split_signature,
            verify_open_proof_version,
        },
        pipeline_directory::{PipelineDirectory, PipelineFact, PipelineRecordV1, RoutePin},
        progress::{LocalProgress, ProgressTable},
        quarantine::{QuarantineTable, QuarantineVote},
        scheduling::{Remotes, RoundLease, SeekingGuard, StageControl},
        sentinel::{Accusation, BanTable, BanUpdate, SentinelConfig, SentinelGate, SentinelMode},
    },
    tch::{ApplyKind, Snapshot, Sparta, WireCodec},
};
use anyhow::{Context, Result, ensure};
pub use boundary::{
    ArtifactPermit, BoundaryCatalog, BoundaryLimits, BoundaryService, ExpectedBoundary,
    FrozenArtifact, SelectedSnapshot, SharedCatalog, StageBlob, VerifiedDownload, VerifiedFull,
    shared_catalog,
};
pub(crate) use boundary::{VerifiedDownloadRich, VerifiedStageInstall};
pub use org_doc::{BlobPinGuard, PersistentOrgHealth};
pub use org_store::StateOrigin;
pub use org_v3::{PersistentV3Config, PersistentV3Replica, RepairProjectionReport};

pub(crate) fn transport_boundary_build(
    expected: &ExpectedBoundary,
    stamp: crate::models::spec::ImageStamp,
    stage_values: &[(crate::models::spec::StageId, &[f32])],
    permit: ArtifactPermit,
) -> Result<Arc<FrozenArtifact>> {
    boundary::build_frozen_artifact(expected, stamp, stage_values, permit)
}

/// Typed classification of boundary fetch attempt errors for bootstrap retry policy (P1.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FetchRetryKind {
    /// Server reported `Stale`: wait for a strictly newer `DocOrder` before retrying.
    Stale,
    /// `Busy` or transient transport error: retry with bounded backoff.
    Retryable,
    /// Protocol, integrity, ban, or incompatibility error: fail immediately.
    Terminal,
}

pub(crate) fn transport_fetch_error_kind(
    err: boundary::FetchAttemptError,
) -> (FetchRetryKind, anyhow::Error) {
    match err {
        boundary::FetchAttemptError::Busy => (
            FetchRetryKind::Retryable,
            anyhow::anyhow!("boundary server busy"),
        ),
        boundary::FetchAttemptError::Stale => (
            FetchRetryKind::Stale,
            anyhow::anyhow!("boundary snapshot stale"),
        ),
        boundary::FetchAttemptError::Transient(e) => (FetchRetryKind::Retryable, e),
        boundary::FetchAttemptError::Terminal(e) => (FetchRetryKind::Terminal, e),
    }
}

pub(crate) async fn transport_backoff_sleep(
    delay: &mut Duration,
    deadline: Instant,
    stop: &CancellationToken,
) -> bool {
    boundary::backoff_sleep(delay, deadline, stop).await
}
pub use gossip::Invite;
use io::{
    CpuExecutor, IrohRecv, IrohSend, Membership, ObserverOrg, Organization, PeerNet, PipelineNet,
    PipelineOrg, QuarantineOrg, SpartaNet, StreamTransport,
};
use iroh::{
    Endpoint, EndpointAddr, EndpointId, RelayMode, RelayUrl, SecretKey,
    address_lookup::memory::MemoryLookup,
    endpoint::{
        AfterHandshakeOutcome, BeforeConnectOutcome, Connection, EndpointHooks,
        QuicTransportConfig, VarInt, presets,
    },
    protocol::{AcceptError, ProtocolHandler, Router},
};
use iroh_blobs::{
    BlobsProtocol,
    store::{
        GcConfig, ProtectOutcome,
        fs::{FsStore, options::Options as FsStoreOptions},
        mem::{MemStore, Options as MemStoreOptions},
    },
};
use iroh_docs::{engine::ProtectCallbackHandler, protocol::Docs};
use iroh_gossip::Gossip;
use org_doc::{OrgFact, OrgWrite};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    net::SocketAddr,
    path::Path,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering},
    },
    time::Duration,
};
pub use streams::{PublishFenceToken, PublishFencedError, SPARTA_ALPN, TransferStats};
use streams::{Reservation, SpartaDispatcher, SpartaProtocol};
use tokio::{
    sync::{mpsc, oneshot, watch},
    task::JoinHandle,
    time::{Instant, sleep, timeout},
};
use tokio_util::{sync::CancellationToken, task::TaskTracker};

const ERR_BANNED: VarInt = VarInt::from_u32(2);
const ERR_NOT_ADMITTING: VarInt = VarInt::from_u32(3);
const MAX_ORG_ENVELOPES: usize = 512;

const GC_GATED: u8 = 0;
const GC_ENABLED: u8 = 1;
pub(super) const GC_SHUTTING_DOWN: u8 = 2;
const GC_STORE_CLOSED: u8 = 3;

/// Advances the persistent GC lifecycle state monotonically (`0 -> 1 -> 2 -> 3`) so
/// `GC_STORE_CLOSED` is strictly terminal and `Drop` can never revert it to `GC_SHUTTING_DOWN` (P0-05).
pub(super) fn advance_gc_state(atom: &AtomicU8, target: u8) {
    let _ = atom.fetch_max(target, Ordering::AcqRel);
}

/// Accept-only delegate for `BlobsProtocol` in persistent mode so `Router::shutdown()` shuts down
/// `Docs` and closes connections FIRST before our shutdown task runs `blobs.sync_db()` and ONE
/// explicit `blobs.shutdown()` (ADR 010 §Shutdown step 4).
#[derive(Clone, Debug)]
pub(super) struct AcceptOnlyBlobsProtocol(pub(super) BlobsProtocol);

impl ProtocolHandler for AcceptOnlyBlobsProtocol {
    async fn accept(&self, conn: Connection) -> std::result::Result<(), AcceptError> {
        self.0.accept(conn).await
    }
}

/// Sync-isolation wrapper around `Docs` rejecting inbound `iroh-docs` sync connections when
/// admission is closed or unexplained row growth isolated remote sync (ADR 012 §11.3).
#[derive(Clone, Debug)]
pub(super) struct SyncGatedDocsProtocol {
    pub(super) docs: Docs,
    pub(super) admitting: Arc<AtomicBool>,
    pub(super) sync_isolated: Arc<AtomicBool>,
}

impl ProtocolHandler for SyncGatedDocsProtocol {
    async fn accept(&self, conn: Connection) -> std::result::Result<(), AcceptError> {
        if !self.admitting.load(Ordering::Acquire) || self.sync_isolated.load(Ordering::Acquire) {
            conn.close(ERR_NOT_ADMITTING, b"sync-isolated");
            return Err(AcceptError::from_err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "sync-isolated",
            )));
        }
        self.docs.accept(conn).await
    }

    async fn shutdown(&self) {
        self.docs.shutdown().await
    }
}

/// Endpoint-level admission & ban gate for persistent Observers (ADR 010 §Startup step 5).
///
/// Filters remembered `iroh-docs` sync peers and inbound/outbound QUIC connections before
/// readiness and whenever a peer is banned, without holding any strong `Endpoint` reference.
#[derive(Clone, Debug)]
pub(super) struct AdmissionEndpointHooks {
    pub(super) admitting: Arc<AtomicBool>,
    pub(super) bans: watch::Receiver<BTreeSet<PeerId>>,
}

impl EndpointHooks for AdmissionEndpointHooks {
    async fn before_connect<'a>(
        &'a self,
        remote_addr: &'a EndpointAddr,
        _alpn: &'a [u8],
    ) -> BeforeConnectOutcome {
        if !self.admitting.load(Ordering::Acquire) {
            return BeforeConnectOutcome::Reject;
        }
        if self.bans.borrow().contains(remote_addr.id.as_bytes()) {
            return BeforeConnectOutcome::Reject;
        }
        BeforeConnectOutcome::Accept
    }

    async fn after_handshake<'a>(&'a self, conn: &'a Connection) -> AfterHandshakeOutcome {
        if !self.admitting.load(Ordering::Acquire) {
            return AfterHandshakeOutcome::Reject {
                error_code: ERR_NOT_ADMITTING,
                reason: b"not-ready".to_vec(),
            };
        }
        if self.bans.borrow().contains(conn.remote_id().as_bytes()) {
            return AfterHandshakeOutcome::Reject {
                error_code: ERR_BANNED,
                reason: b"banned".to_vec(),
            };
        }
        AfterHandshakeOutcome::Accept
    }
}

struct PersistentRuntime {
    blobs: iroh_blobs::api::Store,
    drain: CancellationToken,
    admitting: Arc<AtomicBool>,
    relay_admitting: Arc<AtomicBool>,
    gc_state: Arc<AtomicU8>,
    fatal_tx: watch::Sender<Option<String>>,
    org_task: Mutex<Option<JoinHandle<Result<()>>>>,
    guard: Arc<Mutex<Option<org_store::OrgStateGuard>>>,
    metrics: Arc<org_doc::PersistentOrgMetrics>,
    floors: org_doc::StartupServiceFloors,
}

pub(crate) type StageKey = (RunId, u16);

/// Health state of a live [`StageSession`] subscription.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageHealth {
    /// Initial gossip topic subscription in flight.
    Starting,
    /// Subscribed and exchanging signed progress records.
    Live,
    /// Re-subscribing after transient gossip failure.
    Retrying,
    /// Exhausted retries; terminal failure.
    Failed,
    /// Closed cleanly.
    Closed,
}

/// Typed recoverable error returned when a matched [`GroupOffer`] expired,
/// was superseded, or became ineligible before owner acceptance (P0.8).
#[derive(Clone, Debug)]
pub struct OfferStaleError(pub String);

impl std::fmt::Display for OfferStaleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for OfferStaleError {}

/// Endpoint networking and SENTINEL options for [`Transport`].
#[derive(Clone, Debug, Default)]
pub struct TransportOptions {
    /// Enable public Iroh DNS discovery and default `n0` relays.
    pub internet: bool,
    /// Optional custom Iroh relay URL (connect to a remote relay, or advertise
    /// this URL when `serve_relay` is set behind a TLS proxy/domain).
    pub relay: Option<RelayUrl>,
    /// Optional local socket address on which to run an embedded in-process
    /// `iroh-relay` server inside this node (e.g. `0.0.0.0:3340` on a hosted VM).
    pub serve_relay: Option<SocketAddr>,
    /// Immutable SENTINEL gating and organization ban-voting configuration.
    pub sentinel: SentinelConfig,
    /// Advertised upload capacity in Mbps (0.0 uses default boundary egress cap).
    pub bandwidth_mbps: f32,
}

/// Shared network service for one endpoint.
#[derive(Clone)]
pub struct Transport {
    inner: Arc<TransportInner>,
}

/// Shared, durable outcome of the one endpoint cleanup task.
type Shutdown = watch::Receiver<Option<Result<(), String>>>;

/// A live registration keeps credit reachable even when an execution handle
/// is held by a model owner outside the discovery task.
struct ActiveStage {
    generation: u64,
    control: StageControl,
    /// Generation cancellation latch tripped atomically under `active_generations` on invalidate.
    cancel: CancellationToken,
    /// Per-generation commit lock isolating tensor scatter and Partial commits from retirement (P1.5, P0-4).
    commit_lock: Arc<Mutex<()>>,
}

/// Generation-qualified registry of active `agora/pipeline/1` QUIC connections per peer.
type PipelineConnMap = Arc<Mutex<HashMap<PeerId, Vec<(u64, Connection)>>>>;

pub(super) type PipelinePinCancelEntry = (u64, AttemptCancel, Option<Arc<dyn Fn() + Send + Sync>>);
type PipelinePinCancelMap = Mutex<HashMap<PeerId, Vec<PipelinePinCancelEntry>>>;

pub(super) struct TransportInner {
    /// All shutdown callers share a single result, including after cancellation.
    shutdown: OnceLock<Shutdown>,
    /// Stage subscriptions registered before the endpoint stopped admission.
    subscriptions: TaskTracker,
    router: Router,
    gossip: Gossip,
    lookup: MemoryLookup,
    pub(super) dispatcher: Arc<SpartaDispatcher<IrohSend, IrohRecv>>,
    /// Cached outbound connections for SPARTA `open_bi` (closed atomically on ban, P0.7).
    outbound_conns: Mutex<HashMap<PeerId, Connection>>,
    /// Single-flight per-peer dial locks preventing duplicate concurrent dials across stages (P1.6).
    dialing: Mutex<HashMap<PeerId, Arc<tokio::sync::Mutex<()>>>>,
    /// Accepted inbound SPARTA connections tracked for atomic ban teardown (P0.7).
    inbound_conns: Arc<Mutex<HashMap<PeerId, Vec<Connection>>>>,
    /// Inbound and outbound `agora/boundary/2` connections tracked for atomic ban teardown (P0.3).
    boundary_conns: Arc<Mutex<HashMap<PeerId, Vec<Connection>>>>,
    /// Generation-tracked registered boundary service (P1.7).
    boundary_service: Arc<Mutex<Option<Arc<boundary::RegisteredBoundaryService>>>>,
    next_boundary_id: AtomicU64,
    /// Process-wide non-queuing bulk boundary admission shared via `ByteBudget` (P0.15).
    boundary_admission: Arc<boundary::BulkAdmission>,
    /// Boundary operational deadlines and egress limits.
    boundary_limits: BoundaryLimits,
    /// Inbound and outbound `agora/pipeline/1` connections tracked by generation ID for
    /// atomic ban teardown and exact exit cleanup (ADR 008 §10, P1-28).
    pipeline_conns: PipelineConnMap,
    next_pipeline_conn_id: Arc<AtomicU64>,
    /// Generation-tracked registered pipeline service.
    pipeline_service: Arc<Mutex<Option<Arc<RegisteredPipelineService>>>>,
    next_pipeline_id: AtomicU64,
    next_edge_seq: AtomicU64,
    bandwidth_mbps: f32,
    invite: Invite,
    pub(super) internet: bool,
    origin: Instant,
    incarnation: u64,
    seeds: Mutex<BTreeMap<EndpointId, EndpointAddr>>,
    routes: Mutex<HashMap<(StageKey, EndpointId), EndpointAddr>>,
    /// Source-qualified `pipeline/<peer>` endpoint addresses preserved independently of stage routes (P2-4).
    pipeline_addrs: Mutex<HashMap<EndpointId, EndpointAddr>>,
    /// Per-stage persisted `(gossip_seq, applied_round, closed_round, highest_accepted)`.
    history: Mutex<HashMap<StageKey, (u64, u64, u64, u64)>>,
    /// Currently active stage generation ID per `StageKey` (fences stale outputs, P0.5).
    active_generations: Mutex<HashMap<StageKey, ActiveStage>>,
    next_generation: AtomicU64,
    /// Immutable SENTINEL policy chosen before router & org-doc startup (P0.8).
    sentinel_cfg: SentinelConfig,
    /// Pure Sans-I/O organization state fed by local writes and `iroh-docs` sync.
    org: Mutex<OrgState>,
    bans_tx: watch::Sender<BTreeSet<PeerId>>,
    dir_tx: watch::Sender<u64>,
    route_tx: watch::Sender<u64>,
    quarantine_tx: watch::Sender<u64>,
    dropped_quarantine_writes: AtomicU64,
    pipeline_pin_cancels: PipelinePinCancelMap,
    next_pin_cancel_id: AtomicU64,
    outbound_dial_permits: Arc<tokio::sync::Semaphore>,
    org_writes_tx: mpsc::Sender<OrgWrite>,
    org_sync_tx: watch::Sender<u64>,
    org_task: Mutex<Option<JoinHandle<()>>>,
    persistent: Option<PersistentRuntime>,
    relay_server: Mutex<Option<crate::net::RelayServer>>,
    pub(super) root: CancellationToken,
}

pub(super) struct OrgState {
    pub(super) bans: BanTable,
    pub(super) ledger: WorkLedger,
    pub(super) observers: ObserverDirectory,
    pub(super) pipelines: PipelineDirectory,
    pub(super) quarantine: QuarantineTable,
    pub(super) pinned_observer: Option<PeerId>,
    /// Replayed `observer/<peer>` winning orders retained as history; ineligible for bootstrap
    /// until a strictly newer validated live publication arrives (ADR 010).
    pub(super) replayed_observer_orders: HashMap<PeerId, DocOrder>,
    /// Replayed `pipeline/<peer>` winning orders retained as history; ineligible for routing,
    /// lookup, or seeds until a strictly newer validated live publication arrives (ADR 010).
    pub(super) replayed_pipeline_orders: HashMap<PeerId, DocOrder>,
}

impl OrgState {
    pub(super) fn new(local: PeerId, quorum: usize) -> Self {
        Self {
            bans: BanTable::new(local, quorum),
            ledger: WorkLedger::new(),
            observers: ObserverDirectory::default(),
            pipelines: PipelineDirectory::default(),
            quarantine: QuarantineTable::new(),
            pinned_observer: None,
            replayed_observer_orders: HashMap::new(),
            replayed_pipeline_orders: HashMap::new(),
        }
    }

    pub(super) fn is_observer_live_eligible(&self, peer: &PeerId) -> bool {
        let Some(fact) = self.observers.get(peer) else {
            return false;
        };
        self.replayed_observer_orders
            .get(peer)
            .is_none_or(|replayed| fact.order > *replayed)
    }

    pub(super) fn is_pipeline_live_eligible(&self, peer: &PeerId) -> bool {
        let Some(fact) = self.pipelines.get(peer) else {
            return false;
        };
        self.replayed_pipeline_orders
            .get(peer)
            .is_none_or(|replayed| fact.order > *replayed)
    }
}

/// Bounded per-node admission store used by the deterministic simulator (`sim.rs`).
pub(crate) struct OrgStore<T> {
    pub(crate) bans: BanTable,
    pub(crate) envelopes: BTreeMap<(PeerId, PeerId), T>,
}

impl<T> OrgStore<T> {
    /// Creates an empty organization replica for a single simulated endpoint.
    pub(crate) fn new(local: PeerId, quorum: usize) -> Self {
        Self {
            bans: BanTable::new(local, quorum),
            envelopes: BTreeMap::new(),
        }
    }

    /// Accepts the first valid envelope for each vote up to the retention limit.
    pub(crate) fn observe(&mut self, acc: &Accusation, envelope: T) -> BanUpdate {
        if self.envelopes.len() >= MAX_ORG_ENVELOPES {
            return BanUpdate {
                newly_recorded: false,
                newly_banned: None,
                votes: self.bans.vote_count(&acc.target),
            };
        }
        let update = self.bans.observe(acc);
        if update.newly_recorded {
            self.envelopes.insert((acc.accuser, acc.target), envelope);
        }
        update
    }
}

impl TransportInner {
    pub(super) fn is_banned(&self, peer: &PeerId) -> bool {
        self.org.lock().unwrap().bans.is_banned(peer)
    }

    pub(super) fn org_candidate_addrs(&self) -> Vec<EndpointAddr> {
        let me = self.router.endpoint().id();
        let mut by_id: BTreeMap<EndpointId, EndpointAddr> = BTreeMap::new();
        for (id, addr) in self.seeds.lock().unwrap().iter() {
            if *id != me && !self.is_banned(id.as_bytes()) {
                by_id.insert(*id, addr.clone());
            }
        }
        for addr in self.routes.lock().unwrap().values() {
            if addr.id != me && !self.is_banned(addr.id.as_bytes()) {
                by_id.insert(addr.id, addr.clone());
            }
        }
        {
            let org = self.org.lock().unwrap();
            let now_unix = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_micros()
                .min(u128::from(u64::MAX)) as u64;
            let now_mono = self.origin.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
            for fact in org.pipelines.all() {
                if fact.record.online
                    && !org.bans.is_banned(&fact.record.peer)
                    && org.is_pipeline_live_eligible(&fact.record.peer)
                    && org
                        .pipelines
                        .is_fresh_at(&fact.record.peer, now_unix, Some(now_mono))
                    && let Ok(Some(addr)) =
                        org_doc::validate_pipeline_ticket(&fact.record, self.internet)
                    && addr.id != me
                {
                    by_id.insert(addr.id, addr);
                }
            }
        }
        by_id.remove(&me);
        by_id.into_values().collect()
    }

    /// Returns filtered gossip neighbor seed IDs for `stage = (run_id, stage_id)` (P2-3):
    /// - Includes all fresh online non-banned `pipeline/<peer>` contacts covering `stage_id`.
    /// - For upgraded multi-stage runs (`pipeline/` has entries for `run_id`), keeps unknown
    ///   seeds restricted to org sync unless no compatible coverage exists yet; always excludes
    ///   known incompatible contacts.
    pub(super) fn stage_seed_ids(&self, stage: StageKey) -> BTreeSet<EndpointId> {
        let (run_id, stage_id) = stage;
        let me = *self.router.endpoint().id().as_bytes();
        let mut wanted = BTreeSet::new();
        let org = self.org.lock().unwrap();
        let mut known_incompat = BTreeSet::new();
        let mut has_upgraded_run_records = false;
        let now_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        let now_mono = self.origin.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        for fact in org.pipelines.all() {
            if fact.record.peer == me || org.bans.is_banned(&fact.record.peer) {
                continue;
            }
            if fact.record.run_id == run_id && org.is_pipeline_live_eligible(&fact.record.peer) {
                has_upgraded_run_records = true;
                if fact.record.online
                    && org
                        .pipelines
                        .is_fresh_at(&fact.record.peer, now_unix, Some(now_mono))
                    && fact
                        .record
                        .role
                        .covers_stage(stage_id, fact.record.stage_count)
                {
                    if let Ok(eid) = EndpointId::from_bytes(&fact.record.peer) {
                        wanted.insert(eid);
                    }
                } else if let Ok(eid) = EndpointId::from_bytes(&fact.record.peer) {
                    known_incompat.insert(eid);
                }
            }
        }
        drop(org);
        // Include verified live stage route addresses.
        for (s, id) in self.routes.lock().unwrap().keys() {
            if *s == stage && !self.is_banned(id.as_bytes()) && !known_incompat.contains(id) {
                wanted.insert(*id);
            }
        }
        // Only fall back to raw invite seeds on S=1/legacy runs or before any pipeline/ directory
        // contact for this run has been discovered (P2-3).
        if !has_upgraded_run_records || wanted.is_empty() {
            for &id in self.seeds.lock().unwrap().keys() {
                if !self.is_banned(id.as_bytes()) && !known_incompat.contains(&id) {
                    wanted.insert(id);
                }
            }
        }
        wanted
    }

    /// Immediately cancels and wakes all active pipeline attempts pinned to any peer in `peers`
    /// AFTER the organization lock has been released (P0-5).
    fn cancel_pinned_attempts(&self, peers: &[PeerId]) {
        if peers.is_empty() {
            return;
        }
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

    /// Applies one author-verified [`OrgFact`] from `iroh-docs` or local emission
    /// into the pure Sans-I/O `BanTable` / `WorkLedger` / `ObserverDirectory`.
    fn apply_org_fact(&self, fact: OrgFact) {
        match fact {
            OrgFact::Ban(acc) => {
                let newly_banned = self.org.lock().unwrap().bans.observe(&acc).newly_banned;
                if let Some(target) = newly_banned {
                    self.enforce_ban(target);
                }
            }
            OrgFact::Receipt(receipt) => {
                self.org.lock().unwrap().ledger.observe_receipt(receipt);
            }
            OrgFact::Attestation(att) => {
                self.org.lock().unwrap().ledger.observe_attestation(att);
            }
            OrgFact::Observer(obs) => {
                let mono_us = self.origin.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
                let peer = obs.record.peer;
                let ord = obs.order;
                let changed = {
                    let mut org = self.org.lock().unwrap();
                    let ch = org.observers.observe_at(*obs, Some(mono_us));
                    if ch
                        && org
                            .replayed_observer_orders
                            .get(&peer)
                            .is_some_and(|rep| ord > *rep)
                    {
                        org.replayed_observer_orders.remove(&peer);
                    }
                    ch
                };
                if changed {
                    self.dir_tx.send_modify(|v| *v = v.wrapping_add(1));
                }
            }
            OrgFact::Pipeline(pf) => {
                let mono_us = self.origin.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
                let peer = pf.record.peer;
                let ord = pf.order;
                let online = pf.record.online;
                let addr_opt = if online && !self.is_banned(&peer) {
                    org_doc::validate_pipeline_ticket(&pf.record, self.internet)
                        .ok()
                        .flatten()
                } else {
                    None
                };
                // P2-4 & P0-5: Mutate lookup & cancel pinned attempts ONLY when directory wins!
                let (changed, invalidated) = {
                    let mut org = self.org.lock().unwrap();
                    let res = org
                        .pipelines
                        .observe_at_with_invalidated(*pf, Some(mono_us));
                    if res.0
                        && org
                            .replayed_pipeline_orders
                            .get(&peer)
                            .is_some_and(|rep| ord > *rep)
                    {
                        org.replayed_pipeline_orders.remove(&peer);
                    }
                    res
                };
                if changed {
                    if let Some(addr) = addr_opt {
                        self.pipeline_addrs
                            .lock()
                            .unwrap()
                            .insert(addr.id, addr.clone());
                        self.lookup.set_endpoint_info(addr);
                    } else if let Ok(eid) = EndpointId::from_bytes(&peer) {
                        self.pipeline_addrs.lock().unwrap().remove(&eid);
                        self.recompute_lookup_addr(eid);
                    }
                    self.cancel_pinned_attempts(&invalidated);
                    self.route_tx.send_modify(|v| *v = v.wrapping_add(1));
                }
            }
            OrgFact::Quarantine(vote) => {
                let changed = self.org.lock().unwrap().quarantine.observe(vote).changed;
                if changed {
                    self.quarantine_tx.send_modify(|v| *v = v.wrapping_add(1));
                }
            }
        }
    }

    pub(super) fn pinned_observer(&self) -> Option<PeerId> {
        self.org.lock().unwrap().pinned_observer
    }

    fn enforce_ban(&self, target: PeerId) {
        // Synchronized ban enforcement across dispatcher, active SPARTA, boundary, and pipeline
        // connections, directory revocation counters, seeds, and lookup.
        self.dispatcher.ban(target);
        {
            let mut org = self.org.lock().unwrap();
            org.observers.bump_revocation(target);
            org.pipelines.bump_revocation(target);
        }
        if let Some(svc) = self.pipeline_service.lock().unwrap().as_ref() {
            svc.shared.lock().unwrap().on_peer_banned(target);
        }
        self.cancel_pinned_attempts(&[target]);
        self.dir_tx.send_modify(|v| *v = v.wrapping_add(1));
        self.route_tx.send_modify(|v| *v = v.wrapping_add(1));
        if let Some(conn) = self.outbound_conns.lock().unwrap().remove(&target) {
            conn.close(ERR_BANNED, b"banned");
        }
        let to_close = self
            .inbound_conns
            .lock()
            .unwrap()
            .remove(&target)
            .unwrap_or_default();
        for conn in to_close {
            conn.close(ERR_BANNED, b"banned");
        }
        let b_close = self
            .boundary_conns
            .lock()
            .unwrap()
            .remove(&target)
            .unwrap_or_default();
        for conn in b_close {
            conn.close(ERR_BANNED, b"banned");
        }
        let p_close = self
            .pipeline_conns
            .lock()
            .unwrap()
            .remove(&target)
            .unwrap_or_default();
        for (_, conn) in p_close {
            conn.close(ERR_BANNED, b"banned");
        }
        self.bans_tx.send_modify(|set| {
            set.insert(target);
        });
        self.dir_tx.send_modify(|v| *v = v.wrapping_add(1));
        self.route_tx.send_modify(|v| *v = v.wrapping_add(1));
        self.quarantine_tx.send_modify(|v| *v = v.wrapping_add(1));
        if let Ok(eid) = EndpointId::from_bytes(&target) {
            self.seeds.lock().unwrap().remove(&eid);
            self.routes.lock().unwrap().retain(|(_, id), _| *id != eid);
            self.pipeline_addrs.lock().unwrap().remove(&eid);
            self.lookup.remove_endpoint_info(eid);
        }
    }

    /// Recomputes surviving source-qualified endpoint lookup address for `id` (P2-4).
    fn recompute_lookup_addr(&self, id: EndpointId) {
        if self.is_banned(id.as_bytes()) {
            self.lookup.remove_endpoint_info(id);
            return;
        }
        let surviving = self
            .routes
            .lock()
            .unwrap()
            .values()
            .find(|a| a.id == id)
            .cloned()
            .or_else(|| self.pipeline_addrs.lock().unwrap().get(&id).cloned())
            .or_else(|| self.seeds.lock().unwrap().get(&id).cloned());
        if let Some(a) = surviving {
            self.lookup.set_endpoint_info(a);
        } else {
            self.lookup.remove_endpoint_info(id);
        }
    }

    fn record_accepted_round(&self, stage: StageKey, round: u64) {
        let mut hist = self.history.lock().unwrap();
        let entry = hist.entry(stage).or_default();
        entry.3 = entry.3.max(round);
    }

    fn address(&self, stage: StageKey, id: EndpointId, addr: Option<EndpointAddr>) {
        if addr.is_some() && self.is_banned(id.as_bytes()) {
            return;
        }
        if let Some(a) = addr {
            let mut routes = self.routes.lock().unwrap();
            let changed = routes.get(&(stage, id)) != Some(&a);
            routes.insert((stage, id), a.clone());
            drop(routes);
            if changed {
                self.lookup.set_endpoint_info(a);
                self.org_sync_tx.send_modify(|v| *v = v.wrapping_add(1));
            }
        } else {
            self.routes.lock().unwrap().remove(&(stage, id));
            self.recompute_lookup_addr(id);
        }
    }

    /// Immediately closes all active peer, boundary, and pipeline connections when a persistent
    /// org-doc failure terminates admission (P0-07).
    pub(super) fn close_all_active_connections(&self) {
        let out: Vec<Connection> = self
            .outbound_conns
            .lock()
            .unwrap()
            .drain()
            .map(|(_, c)| c)
            .collect();
        for conn in out {
            conn.close(ERR_NOT_ADMITTING, b"org-store-failed");
        }
        let inb: Vec<Connection> = self
            .inbound_conns
            .lock()
            .unwrap()
            .drain()
            .flat_map(|(_, v)| v)
            .collect();
        for conn in inb {
            conn.close(ERR_NOT_ADMITTING, b"org-store-failed");
        }
        let bnd: Vec<Connection> = self
            .boundary_conns
            .lock()
            .unwrap()
            .drain()
            .flat_map(|(_, v)| v)
            .collect();
        for conn in bnd {
            conn.close(ERR_NOT_ADMITTING, b"org-store-failed");
        }
        let pip: Vec<Connection> = self
            .pipeline_conns
            .lock()
            .unwrap()
            .drain()
            .flat_map(|(_, v)| v.into_iter().map(|(_, c)| c))
            .collect();
        for conn in pip {
            conn.close(ERR_NOT_ADMITTING, b"org-store-failed");
        }
    }
}

impl Drop for TransportInner {
    fn drop(&mut self) {
        self.root.cancel();
        if let Some(h) = self.org_task.lock().unwrap().take() {
            h.abort();
        }
        if let Some(p) = &self.persistent {
            p.admitting.store(false, Ordering::Release);
            p.relay_admitting.store(false, Ordering::Release);
            // Monotonic transition: NEVER reverts `GC_STORE_CLOSED` back to `GC_SHUTTING_DOWN` (P0-05)!
            advance_gc_state(&p.gc_state, GC_SHUTTING_DOWN);
            p.drain.cancel();

            // If explicit shutdown() was NEVER initiated, transfer persistent teardown to an
            // independent Tokio task instead of aborting `org_task` or dropping `DIR/LOCK` early (P0-03)!
            if self.shutdown.get().is_none() {
                self.subscriptions.close();
                self.close_all_active_connections();
                let org_task = p.org_task.lock().unwrap().take();
                let guard = p.guard.lock().unwrap().take();
                let relay_server = self.relay_server.lock().unwrap().take();
                let boundary_svc = self.boundary_service.lock().unwrap().take();
                let pipeline_svc = self.pipeline_service.lock().unwrap().take();
                if let Some(ref svc) = boundary_svc {
                    svc.stop.cancel();
                    svc.tasks.close();
                }
                if let Some(ref svc) = pipeline_svc {
                    svc.stop.cancel();
                    svc.tasks.close();
                }
                let router = self.router.clone();
                let blobs = p.blobs.clone();
                let gc_state = p.gc_state.clone();
                let subscriptions = self.subscriptions.clone();
                let budget = self.dispatcher.budget.clone();

                if let Ok(handle) = tokio::runtime::Handle::try_current() {
                    handle.spawn(async move {
                        let driver_closed_ok = match org_task {
                            Some(h) => matches!(h.await, Ok(Ok(()))),
                            None => true,
                        };
                        let (router_res, _, _, _, _) = tokio::join!(
                            router.shutdown(),
                            subscriptions.wait(),
                            budget.close(),
                            async {
                                if let Some(svc) = boundary_svc {
                                    svc.tasks.wait().await;
                                }
                            },
                            async {
                                if let Some(svc) = pipeline_svc {
                                    svc.tasks.wait().await;
                                }
                            }
                        );
                        let router_closed_ok = router_res.is_ok();
                        let _ = blobs.sync_db().await;
                        let blobs_closed_ok = blobs.shutdown().await.is_ok();
                        if blobs_closed_ok {
                            advance_gc_state(&gc_state, GC_STORE_CLOSED);
                        }
                        if let Some(srv) = relay_server {
                            let _ = srv.shutdown().await;
                        }
                        drop(blobs);
                        if let Some(g) = guard {
                            if driver_closed_ok && router_closed_ok && blobs_closed_ok {
                                drop(g);
                            } else {
                                g.leak_lock_until_exit();
                            }
                        }
                    });
                } else if let Some(g) = guard {
                    // Cannot run async store teardown outside Tokio: never release DIR/LOCK early!
                    g.leak_lock_until_exit();
                }
            }
        }
    }
}

impl Transport {
    /// Attempts to reset a send half and stop a receive half on abnormal exits.
    #[cfg(feature = "test-hooks")]
    pub fn cancellation_attempts(&self) -> (usize, usize) {
        use std::sync::atomic::Ordering::Relaxed;
        let d = &self.inner.dispatcher;
        (d.resets.load(Relaxed), d.stops.load(Relaxed))
    }

    /// Creates a private group with default SENTINEL configuration.
    pub async fn create(internet: bool) -> Result<Self> {
        Self::create_with_sentinel(internet, SentinelConfig::default()).await
    }

    /// Creates a private group with an immutable [`SentinelConfig`].
    pub async fn create_with_sentinel(internet: bool, sentinel: SentinelConfig) -> Result<Self> {
        Self::create_with_options(TransportOptions {
            internet,
            relay: None,
            serve_relay: None,
            sentinel,
            bandwidth_mbps: 0.0,
        })
        .await
    }

    /// Creates a private group with full [`TransportOptions`] (including optional custom/embedded relay).
    pub async fn create_with_options(opts: TransportOptions) -> Result<Self> {
        Self::bind(opts, Invite::create()).await
    }

    /// Binds an endpoint using an already parsed invite and default SENTINEL configuration.
    pub async fn join(internet: bool, invite: Invite) -> Result<Self> {
        Self::join_with_sentinel(internet, invite, SentinelConfig::default()).await
    }

    /// Binds an endpoint using an already parsed invite and immutable [`SentinelConfig`].
    pub async fn join_with_sentinel(
        internet: bool,
        invite: Invite,
        sentinel: SentinelConfig,
    ) -> Result<Self> {
        Self::join_with_options(
            invite,
            TransportOptions {
                internet,
                relay: None,
                serve_relay: None,
                sentinel,
                bandwidth_mbps: 0.0,
            },
        )
        .await
    }

    /// Binds an endpoint using an already parsed invite and full [`TransportOptions`].
    pub async fn join_with_options(invite: Invite, opts: TransportOptions) -> Result<Self> {
        invite
            .validate_scope(opts.internet || opts.relay.is_some() || opts.serve_relay.is_some())?;
        Self::bind(opts, invite).await
    }

    /// Binds immediately for local workers with default SENTINEL configuration.
    pub async fn bind_local(key: [u8; 32]) -> Result<Self> {
        Self::bind_local_with_sentinel(key, SentinelConfig::default()).await
    }

    /// Binds immediately for local workers with an immutable [`SentinelConfig`].
    pub async fn bind_local_with_sentinel(key: [u8; 32], sentinel: SentinelConfig) -> Result<Self> {
        Self::bind(
            TransportOptions {
                internet: false,
                relay: None,
                serve_relay: None,
                sentinel,
                bandwidth_mbps: 0.0,
            },
            Invite { key, seeds: vec![] },
        )
        .await
    }

    /// Returns the URL of the in-process embedded relay server, if `serve_relay` was enabled.
    pub fn served_relay_url(&self) -> Option<RelayUrl> {
        self.inner
            .relay_server
            .lock()
            .unwrap()
            .as_ref()
            .map(|r| r.url().clone())
    }

    /// Current endpoint address for the private bootstrap pipe or directory ticket.
    pub fn address(&self) -> EndpointAddr {
        self.inner.router.endpoint().addr()
    }

    /// Process incarnation ID shared by stage gossip and `observer/<peer>` records.
    pub fn incarnation(&self) -> u64 {
        self.inner.incarnation
    }

    /// Canonical ASCII `EndpointTicket` for advertising this endpoint in `observer/<peer>`.
    pub fn endpoint_ticket_bytes(&self) -> Vec<u8> {
        use iroh_tickets::endpoint::EndpointTicket;
        EndpointTicket::new(self.address()).to_string().into_bytes()
    }

    /// Test-only helper constructing a content-addressed [`FrozenArtifact`] from CPU slices.
    #[cfg(feature = "test-hooks")]
    pub fn build_frozen_artifact_for_test(
        &self,
        expected: &ExpectedBoundary,
        stamp: crate::models::spec::ImageStamp,
        stage_slices: &[(u16, &[f32])],
        permit: ArtifactPermit,
    ) -> Result<Arc<FrozenArtifact>> {
        boundary::build_frozen_artifact(expected, stamp, stage_slices, permit)
    }

    /// Installs a local cohort independently of public ticket size limits.
    pub fn install_local_seeds(&self, roster: &[EndpointAddr]) -> Result<()> {
        ensure!(
            !self.inner.internet && (2..=256).contains(&roster.len()),
            "invalid local roster"
        );
        let mut seeds = BTreeMap::new();
        for a in roster {
            Invite {
                key: [0; 32],
                seeds: vec![a.clone()],
            }
            .validate_scope(false)?;
            ensure!(
                seeds.insert(a.id, a.clone()).is_none(),
                "duplicate local identity"
            );
        }
        ensure!(
            seeds.remove(&self.address().id).is_some(),
            "missing local endpoint"
        );
        let mut installed = self.inner.seeds.lock().unwrap();
        seeds.retain(|id, _| !self.is_banned(id.as_bytes()));
        for a in seeds.values() {
            self.inner.lookup.set_endpoint_info(a.clone());
        }
        *installed = seeds;
        drop(installed);
        self.inner
            .org_sync_tx
            .send_modify(|v| *v = v.wrapping_add(1));
        Ok(())
    }

    pub(crate) async fn bind(opts: TransportOptions, invite: Invite) -> Result<Self> {
        Self::bind_with_signer(opts, invite, None).await
    }

    /// Binds endpoint and document author to the exclusive trainer key. The dispatcher
    /// retains the lock until every outstanding SPARTA reservation is gone.
    pub(crate) async fn bind_trainer(
        opts: TransportOptions,
        invite: Invite,
        mut signer: crate::core::server::custody::TrainerCustodyDir,
    ) -> Result<Self> {
        ensure!(
            signer.binding().org == crate::core::server::descriptor::organization(&invite.key),
            "wrong signer namespace"
        );
        signer.mark_ownership_started()?;
        Self::bind_with_signer(opts, invite, Some(signer)).await
    }

    async fn bind_with_signer(
        opts: TransportOptions,
        invite: Invite,
        signer: Option<crate::core::server::custody::TrainerCustodyDir>,
    ) -> Result<Self> {
        let TransportOptions {
            internet,
            relay,
            serve_relay,
            sentinel: sentinel_cfg,
            bandwidth_mbps,
        } = opts;
        sentinel_cfg.validate()?;
        if let Some(bind_addr) = serve_relay {
            crate::net::relay::validate_relay_advertisement(bind_addr, relay.as_ref())?;
        }
        let (bans_tx, bans_rx) = watch::channel(BTreeSet::new());
        let relay_server = match serve_relay {
            Some(bind_addr) => Some(
                crate::net::RelayServer::spawn_with_ban_watch(bind_addr, relay.clone(), bans_rx)
                    .await?,
            ),
            None => None,
        };
        let effective_relay = relay_server.as_ref().map(|s| s.url().clone()).or(relay);
        let allow_relay = internet || effective_relay.is_some();
        if !invite.seeds.is_empty() {
            invite.validate_scope(allow_relay)?;
        }
        let mut builder = if internet {
            Endpoint::builder(presets::N0)
        } else if effective_relay.is_some() {
            Endpoint::builder(presets::Minimal)
        } else {
            Endpoint::builder(presets::Minimal)
                .clear_ip_transports()
                .bind_addr("127.0.0.1:0")?
        };
        if let Some(url) = effective_relay {
            builder = builder.relay_mode(RelayMode::custom([url]));
        }
        if let Some(custody) = &signer {
            builder = builder.secret_key(custody.endpoint_key());
        }
        let lookup = MemoryLookup::from_endpoint_info(invite.seeds.clone());
        let config = QuicTransportConfig::builder()
            .stream_receive_window(VarInt::from_u32(256 * 1024))
            .receive_window(VarInt::from_u32(1 << 20))
            .send_window(1 << 20)
            .build();
        let endpoint = builder
            .transport_config(config)
            .address_lookup(lookup.clone())
            .bind()
            .await?;
        if allow_relay {
            timeout(Duration::from_secs(30), endpoint.online())
                .await
                .context("Iroh relay unavailable")?;
        }

        // Enable obsolete blob GC protected by live iroh-docs references.
        let (protect_handler, protect_cb) = ProtectCallbackHandler::new();
        let blobs = MemStore::new_with_opts(MemStoreOptions {
            gc_config: Some(GcConfig {
                interval: Duration::from_secs(60),
                add_protected: Some(protect_cb),
            }),
        });
        let gossip = Gossip::builder().spawn(endpoint.clone());
        let docs = Docs::memory()
            .protect_handler(protect_handler)
            .spawn(endpoint.clone(), (*blobs).clone(), gossip.clone())
            .await?;
        budget::verify_workspace()?;
        let mut dispatcher = SpartaDispatcher::default();
        dispatcher.custody = signer.map(|s| Arc::new(Mutex::new(s)));
        let dispatcher = Arc::new(dispatcher);
        let inbound_conns = Arc::new(Mutex::new(HashMap::new()));
        let boundary_conns = Arc::new(Mutex::new(HashMap::new()));
        let boundary_service = Arc::new(Mutex::new(None));
        let boundary_admission = dispatcher.budget.bulk_admission().clone();
        let boundary_limits = BoundaryLimits::for_bandwidth(bandwidth_mbps);
        let pipeline_conns = Arc::new(Mutex::new(HashMap::new()));
        let next_pipeline_conn_id = Arc::new(AtomicU64::new(1));
        let pipeline_service = Arc::new(Mutex::new(None));

        let weak_slot: Arc<OnceLock<std::sync::Weak<TransportInner>>> = Arc::new(OnceLock::new());
        let boundary_proto = DeferredBoundaryProtocol {
            weak_slot: weak_slot.clone(),
            service_slot: boundary_service.clone(),
            admission: boundary_admission.clone(),
            connections: boundary_conns.clone(),
            limits: boundary_limits,
        };
        let pipeline_proto = DeferredPipelineProtocol {
            weak_slot: weak_slot.clone(),
            service_slot: pipeline_service.clone(),
            connections: pipeline_conns.clone(),
            next_conn_id: next_pipeline_conn_id.clone(),
            opening_permits: Arc::new(tokio::sync::Semaphore::new(8)),
            guarded: false,
        };
        let pipeline_guarded_proto = DeferredPipelineProtocol {
            guarded: true,
            ..pipeline_proto.clone()
        };

        let router = Router::builder(endpoint)
            .accept(iroh_blobs::ALPN, BlobsProtocol::new(&blobs, None))
            .accept(iroh_gossip::ALPN, gossip.clone())
            .accept(iroh_docs::ALPN, docs.clone())
            .accept(
                SPARTA_ALPN,
                SpartaProtocol {
                    dispatcher: dispatcher.clone(),
                    connections: inbound_conns.clone(),
                },
            )
            .accept(BOUNDARY_ALPN, boundary_proto)
            .accept(PIPELINE_ALPN, pipeline_proto)
            .accept(PIPELINE_GUARDED_ALPN, pipeline_guarded_proto)
            .spawn();
        let open_res = org_doc::open_org_doc(
            &docs,
            &router.endpoint().secret_key().to_bytes(),
            &invite.key,
            invite.seeds.clone(),
        )
        .await;
        let (doc, author_id, events) = match open_res {
            Ok(v) => v,
            Err(err) => {
                let _ = router.shutdown().await;
                if let Some(srv) = relay_server {
                    let _ = srv.shutdown().await;
                }
                return Err(err);
            }
        };
        let incarnation =
            u64::from_le_bytes(iroh::SecretKey::generate().to_bytes()[..8].try_into()?);
        let seeds = Mutex::new(invite.seeds.iter().map(|a| (a.id, a.clone())).collect());
        let local_id = *router.endpoint().id().as_bytes();
        let org = Mutex::new(OrgState::new(
            local_id,
            usize::from(sentinel_cfg.ban_quorum),
        ));
        let (org_writes_tx, org_writes_rx) = mpsc::channel(512);
        let (org_sync_tx, org_sync_rx) = watch::channel(0u64);
        let (dir_tx, _) = watch::channel(0u64);
        let (route_tx, _) = watch::channel(0u64);
        let (quarantine_tx, _) = watch::channel(0u64);
        let inner = Arc::new(TransportInner {
            shutdown: OnceLock::new(),
            subscriptions: TaskTracker::new(),
            router,
            gossip,
            lookup,
            dispatcher,
            outbound_conns: Mutex::default(),
            dialing: Mutex::default(),
            inbound_conns,
            boundary_conns,
            boundary_service,
            next_boundary_id: AtomicU64::new(1),
            boundary_admission,
            boundary_limits,
            pipeline_conns,
            next_pipeline_conn_id,
            pipeline_service,
            next_pipeline_id: AtomicU64::new(1),
            next_edge_seq: AtomicU64::new(1),
            bandwidth_mbps,
            invite,
            internet: allow_relay,
            origin: Instant::now(),
            incarnation,
            seeds,
            routes: Mutex::default(),
            pipeline_addrs: Mutex::default(),
            history: Mutex::default(),
            active_generations: Mutex::default(),
            next_generation: AtomicU64::new(1),
            sentinel_cfg,
            org,
            bans_tx,
            dir_tx,
            route_tx,
            quarantine_tx,
            dropped_quarantine_writes: AtomicU64::new(0),
            pipeline_pin_cancels: Mutex::default(),
            next_pin_cancel_id: AtomicU64::new(1),
            outbound_dial_permits: Arc::new(tokio::sync::Semaphore::new(2)),
            org_writes_tx,
            org_sync_tx,
            org_task: Mutex::default(),
            persistent: None,
            relay_server: Mutex::new(relay_server),
            root: CancellationToken::new(),
        });
        let _ = weak_slot.set(Arc::downgrade(&inner));
        // Weak reference so dropping the last Transport does not leak TransportInner (P1.13).
        let weak = Arc::downgrade(&inner);
        let org_stop = inner.root.child_token();
        let blob_store: iroh_blobs::api::Store = (*blobs).clone();
        let org_handle = tokio::spawn(org_doc::run_org_doc(org_doc::OrgDocDriver {
            weak,
            doc,
            blobs: blob_store,
            author_id,
            events,
            writes_rx: org_writes_rx,
            sync_wake_rx: org_sync_rx,
            stop: org_stop,
        }));
        *inner.org_task.lock().unwrap() = Some(org_handle);
        Ok(Self { inner })
    }

    /// Returns starting monotonic sequence/epoch floors after persistent startup withdrawal.
    pub(crate) fn startup_service_floors(&self) -> org_doc::StartupServiceFloors {
        self.inner
            .persistent
            .as_ref()
            .map(|p| p.floors)
            .unwrap_or_default()
    }

    /// Returns a consolidated production health snapshot for persistent `iroh-docs` mode (P1-11).
    pub fn persistent_health(&self) -> Option<org_doc::PersistentOrgHealth> {
        self.inner
            .persistent
            .as_ref()
            .map(|p| p.metrics.snapshot(p.admitting.load(Ordering::Acquire)))
    }

    /// Returns a watch firing immediately if the persistent org-doc driver hits a fatal storage,
    /// subscription, quota, or row-limit error (P0-07).
    pub(crate) fn persistent_fatal_watch(&self) -> Option<watch::Receiver<Option<String>>> {
        self.inner
            .persistent
            .as_ref()
            .map(|p| p.fatal_tx.subscribe())
    }

    /// Crate-private Observer transport constructor supporting optional persistent
    /// `iroh-docs` + `FsStore` storage (ADR 010).
    ///
    /// When `state_dir` is `None`, delegates directly to the unchanged ephemeral constructors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn open_observer(
        origin: org_store::StateOrigin,
        join_invite: Option<Invite>,
        opts: TransportOptions,
        state_dir: Option<&Path>,
        forbidden_paths: &[&Path],
        pinned_observer: Option<PeerId>,
        startup_timeout: Duration,
        stop: &CancellationToken,
    ) -> Result<Self> {
        let Some(dir) = state_dir else {
            return match origin {
                org_store::StateOrigin::Create => {
                    Self::bind(opts, join_invite.context("missing plan namespace")?).await
                }
                org_store::StateOrigin::Join => {
                    let invite =
                        join_invite.context("Join participation requires an invite ticket")?;
                    Self::join_with_options(invite, opts).await
                }
            };
        };
        Self::bind_persistent(
            dir,
            forbidden_paths,
            origin,
            join_invite,
            opts,
            pinned_observer,
            startup_timeout,
            stop,
            None,
            Duration::from_secs(60),
            #[cfg(feature = "test-hooks")]
            None,
            #[cfg(feature = "test-hooks")]
            None,
            #[cfg(feature = "test-hooks")]
            None,
        )
        .await
    }

    /// Test-only hook to open a persistent `FsStore` + `Docs::persistent` transport with
    /// injectable disk quota, GC interval, and optional `(reached, release)` pre-`start_sync` barrier.
    #[cfg(feature = "test-hooks")]
    #[allow(clippy::too_many_arguments)]
    pub async fn open_persistent_for_test(
        dir: &Path,
        join_invite: Option<Invite>,
        opts: TransportOptions,
        pinned_observer: Option<PeerId>,
        startup_timeout: Duration,
        stop: &CancellationToken,
        budget_override: Option<u64>,
        gc_interval: Duration,
        pre_sync_barrier: Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
    ) -> Result<Self> {
        Self::open_persistent_for_test_with_hooks(
            dir,
            join_invite,
            opts,
            pinned_observer,
            startup_timeout,
            stop,
            budget_override,
            gc_interval,
            pre_sync_barrier,
            None,
            None,
        )
        .await
    }

    /// Extended test-only hook additionally exposing pre-sync `EndpointAddr` observation and
    /// injectable GC protection aborts for adversarial lifecycle testing.
    #[cfg(feature = "test-hooks")]
    #[allow(clippy::too_many_arguments)]
    pub async fn open_persistent_for_test_with_hooks(
        dir: &Path,
        join_invite: Option<Invite>,
        opts: TransportOptions,
        pinned_observer: Option<PeerId>,
        startup_timeout: Duration,
        stop: &CancellationToken,
        budget_override: Option<u64>,
        gc_interval: Duration,
        pre_sync_barrier: Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
        pre_sync_addr_tx: Option<oneshot::Sender<EndpointAddr>>,
        inject_protect_abort: Option<Arc<AtomicBool>>,
    ) -> Result<Self> {
        let origin = if join_invite.is_some() {
            org_store::StateOrigin::Join
        } else {
            org_store::StateOrigin::Create
        };
        Self::bind_persistent(
            dir,
            &[],
            origin,
            join_invite,
            opts,
            pinned_observer,
            startup_timeout,
            stop,
            budget_override,
            gc_interval,
            pre_sync_barrier,
            pre_sync_addr_tx,
            inject_protect_abort,
        )
        .await
    }

    /// Returns `(row_count, used_bytes, skipped_invalid, protect_failures)` for persistent mode.
    #[cfg(feature = "test-hooks")]
    pub fn persistent_metrics_for_test(&self) -> Option<(usize, u64, u64, u64)> {
        self.inner.persistent.as_ref().map(|p| {
            (
                p.metrics.row_count.load(Ordering::Relaxed),
                p.metrics.used_bytes.load(Ordering::Relaxed),
                p.metrics.skipped_invalid.load(Ordering::Relaxed),
                p.metrics.protect_failures.load(Ordering::Relaxed),
            )
        })
    }

    /// Returns the number of completed GC protection passes observed on the persistent `FsStore`.
    #[cfg(feature = "test-hooks")]
    pub fn persistent_gc_cycles_for_test(&self) -> u64 {
        self.inner
            .persistent
            .as_ref()
            .map(|p| p.metrics.gc_cycles.load(Ordering::Acquire))
            .unwrap_or(0)
    }

    /// Returns a cloned handle to the persistent `FsStore` for GC/corruption acceptance tests.
    #[cfg(feature = "test-hooks")]
    pub fn persistent_blobs_store_for_test(&self) -> Option<iroh_blobs::api::Store> {
        self.inner.persistent.as_ref().map(|p| p.blobs.clone())
    }

    /// Returns `true` if the persistent endpoint admission gate is currently open.
    #[cfg(feature = "test-hooks")]
    pub fn is_admitting_for_test(&self) -> bool {
        self.inner
            .persistent
            .as_ref()
            .is_none_or(|p| p.admitting.load(Ordering::Acquire))
    }

    #[allow(clippy::too_many_arguments)]
    async fn bind_persistent(
        dir: &Path,
        forbidden_paths: &[&Path],
        origin: org_store::StateOrigin,
        join_invite: Option<Invite>,
        opts: TransportOptions,
        pinned_observer: Option<PeerId>,
        startup_timeout: Duration,
        stop: &CancellationToken,
        budget_override: Option<u64>,
        gc_interval: Duration,
        #[cfg(feature = "test-hooks")] pre_sync_barrier: Option<(
            Arc<tokio::sync::Notify>,
            Arc<tokio::sync::Notify>,
        )>,
        #[cfg(feature = "test-hooks")] pre_sync_addr_tx: Option<oneshot::Sender<EndpointAddr>>,
        #[cfg(feature = "test-hooks")] inject_protect_abort: Option<Arc<AtomicBool>>,
    ) -> Result<Self> {
        let TransportOptions {
            internet,
            relay,
            serve_relay,
            sentinel: sentinel_cfg,
            bandwidth_mbps,
        } = opts;
        sentinel_cfg.validate()?;
        if let Some(bind_addr) = serve_relay {
            crate::net::relay::validate_relay_advertisement(bind_addr, relay.as_ref())?;
        }
        let allow_relay = internet || relay.is_some() || serve_relay.is_some();
        let join_seeds = match (&origin, &join_invite) {
            (org_store::StateOrigin::Join, Some(inv)) => {
                inv.validate_scope(allow_relay)?;
                inv.seeds.clone()
            }
            (org_store::StateOrigin::Join, None) => {
                anyhow::bail!("Join origin requires an operator-supplied invite");
            }
            (org_store::StateOrigin::Create, Some(inv)) if inv.seeds.is_empty() => Vec::new(),
            (org_store::StateOrigin::Create, Some(_)) => {
                anyhow::bail!("Create origin cannot supply a join invite");
            }
            (org_store::StateOrigin::Create, None) => Vec::new(),
        };
        let join_key = join_invite.as_ref().map(|i| i.key);
        ensure!(
            !stop.is_cancelled(),
            "persistent observer startup cancelled before opening state directory"
        );

        let startup_deadline = Instant::now() + startup_timeout;

        // Cancellation-safe rollback owner: holds every acquired resource until final transfer
        // into `TransportInner`. If `bind_persistent` errors, times out, OR its future is dropped
        // mid-flight, teardown runs independently and never releases `DIR/LOCK` prematurely (P0-02/03/06/08).
        struct StartupResources {
            guard: Option<org_store::OrgStateGuard>,
            blobs: Option<iroh_blobs::api::Store>,
            endpoint: Option<Endpoint>,
            docs: Option<Docs>,
            router: Option<Router>,
            doc: Option<iroh_docs::api::Doc>,
            relay: Option<crate::net::RelayServer>,
            gc_state: Arc<AtomicU8>,
            admitting: Arc<AtomicBool>,
            relay_admitting: Arc<AtomicBool>,
        }

        async fn teardown_startup_resources(mut res: StartupResources) {
            res.admitting.store(false, Ordering::Release);
            res.relay_admitting.store(false, Ordering::Release);
            advance_gc_state(&res.gc_state, GC_SHUTTING_DOWN);

            let mut doc_closed_ok = true;
            if let Some(d) = res.doc.take() {
                let leave_ok = d.leave().await.is_ok();
                let flush_ok = match res.blobs.as_ref() {
                    Some(b) => org_doc::flush_docs_and_blobs(&d, b).await.is_ok(),
                    None => true,
                };
                let close_ok = d.close().await.is_ok();
                doc_closed_ok = leave_ok && flush_ok && close_ok;
            }

            let router_closed_ok = if let Some(r) = res.router.take() {
                r.shutdown().await.is_ok()
            } else {
                if let Some(d) = res.docs.take() {
                    d.shutdown().await;
                }
                if let Some(ep) = res.endpoint.take() {
                    ep.close().await;
                }
                true
            };

            let mut blobs_closed_ok = true;
            if let Some(b) = res.blobs.take() {
                let _ = b.sync_db().await;
                blobs_closed_ok = b.shutdown().await.is_ok();
                if blobs_closed_ok {
                    advance_gc_state(&res.gc_state, GC_STORE_CLOSED);
                }
                drop(b);
            }

            if let Some(srv) = res.relay.take() {
                let _ = srv.shutdown().await;
            }

            if let Some(g) = res.guard.take() {
                if doc_closed_ok && router_closed_ok && blobs_closed_ok {
                    drop(g);
                } else {
                    g.leak_lock_until_exit();
                }
            }
        }

        struct StartupRollbackGuard {
            res: Option<StartupResources>,
        }

        impl StartupRollbackGuard {
            fn new(
                gc_state: Arc<AtomicU8>,
                admitting: Arc<AtomicBool>,
                relay_admitting: Arc<AtomicBool>,
            ) -> Self {
                Self {
                    res: Some(StartupResources {
                        guard: None,
                        blobs: None,
                        endpoint: None,
                        docs: None,
                        router: None,
                        doc: None,
                        relay: None,
                        gc_state,
                        admitting,
                        relay_admitting,
                    }),
                }
            }

            fn inner_mut(&mut self) -> &mut StartupResources {
                self.res.as_mut().expect("startup resources active")
            }

            async fn rollback(&mut self) {
                if let Some(res) = self.res.take() {
                    // Spawn onto an independent task BEFORE awaiting so cancelling/dropping the
                    // startup future mid-rollback can NEVER release `DIR/LOCK` before stores close!
                    let handle = tokio::spawn(teardown_startup_resources(res));
                    let _ = handle.await;
                }
            }

            fn disarm(&mut self) -> StartupResources {
                self.res.take().expect("startup resources active")
            }
        }

        impl Drop for StartupRollbackGuard {
            fn drop(&mut self) {
                if let Some(res) = self.res.take() {
                    res.admitting.store(false, Ordering::Release);
                    res.relay_admitting.store(false, Ordering::Release);
                    advance_gc_state(&res.gc_state, GC_SHUTTING_DOWN);
                    if let Ok(handle) = tokio::runtime::Handle::try_current() {
                        handle.spawn(teardown_startup_resources(res));
                    } else if let Some(g) = res.guard {
                        g.leak_lock_until_exit();
                    }
                }
            }
        }

        let metrics = Arc::new(org_doc::PersistentOrgMetrics::default());
        let gc_state = Arc::new(AtomicU8::new(GC_GATED));
        let admitting = Arc::new(AtomicBool::new(false));
        let relay_admitting = Arc::new(AtomicBool::new(false));
        let mut rollback =
            StartupRollbackGuard::new(gc_state.clone(), admitting.clone(), relay_admitting.clone());

        // Helper macro enforcing the single unified startup deadline and cancellation token!
        macro_rules! run_bounded {
            ($label:expr, $fut:expr) => {{
                if stop.is_cancelled() {
                    Err(anyhow::anyhow!(
                        "persistent observer startup cancelled during {}",
                        $label
                    ))
                } else {
                    let rem = startup_deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        Err(anyhow::anyhow!(
                            "persistent observer startup timed out during {}",
                            $label
                        ))
                    } else {
                        tokio::select! {
                            biased;
                            _ = stop.cancelled() => Err(anyhow::anyhow!(
                                "persistent observer startup cancelled during {}",
                                $label
                            )),
                            timed = timeout(rem, $fut) => match timed {
                                Ok(inner_res) => inner_res,
                                Err(_) => Err(anyhow::anyhow!(
                                    "persistent observer startup timed out during {}",
                                    $label
                                )),
                            }
                        }
                    }
                }
            }};
        }

        // Phase 1: Acquire exclusive OS lock, validate directory/permissions/manifest/identity,
        // and verify offline state BEFORE binding any socket or relay (ADR 010 §Startup step 1).
        let guard = org_store::OrgStateGuard::open(
            dir,
            forbidden_paths,
            origin,
            join_key,
            budget_override,
        )?;
        let initial_usage = guard.initial_usage();
        metrics.record_disk_usage(initial_usage);
        if initial_usage.warn_80 {
            eprintln!(
                "warning: persistent org state usage at >=80% on open ({} / {} bytes)",
                initial_usage.used_bytes, initial_usage.budget_bytes
            );
        }
        let local_id = guard.peer_id();
        let docs_dir = guard.docs_dir().to_path_buf();
        let blobs_dir = guard.blobs_dir().to_path_buf();
        let endpoint_secret = guard.endpoint_secret();
        let invite_key = guard.invite_key();
        let is_new = guard.is_new();
        rollback.inner_mut().guard = Some(guard);

        let result: Result<Self> = async {
            ensure!(
                pinned_observer != Some(local_id),
                "bootstrap_from_observer cannot pin this Observer's own peer identity"
            );

            let (protect_handler, inner_protect_cb) = ProtectCallbackHandler::new();
            let gc_state_cb = gc_state.clone();
            let metrics_cb = metrics.clone();
            #[cfg(feature = "test-hooks")]
            let inject_abort_cb = inject_protect_abort;
            let gated_protect_cb: iroh_blobs::store::ProtectCb = Arc::new(move |live| {
                let st_before = gc_state_cb.load(Ordering::Acquire);
                let rows = metrics_cb.row_count.load(Ordering::Relaxed);
                let inner_cb = inner_protect_cb.clone();
                let gc_state_inner = gc_state_cb.clone();
                let metrics_inner = metrics_cb.clone();
                #[cfg(feature = "test-hooks")]
                let inject_abort = inject_abort_cb.clone();
                Box::pin(async move {
                    match st_before {
                        GC_STORE_CLOSED => ProtectOutcome::Continue,
                        GC_GATED | GC_SHUTTING_DOWN => ProtectOutcome::Abort,
                        _ => {
                            #[cfg(feature = "test-hooks")]
                            if inject_abort
                                .as_ref()
                                .is_some_and(|f| f.load(Ordering::Acquire))
                            {
                                metrics_inner
                                    .protect_failures
                                    .fetch_add(1, Ordering::Relaxed);
                                return ProtectOutcome::Abort;
                            }
                            if rows >= org_store::MAX_DOC_ROWS
                                || metrics_inner.scan_failed.load(Ordering::Acquire)
                            {
                                metrics_inner
                                    .protect_failures
                                    .fetch_add(1, Ordering::Relaxed);
                                return ProtectOutcome::Abort;
                            }
                            let out = inner_cb(live).await;
                            // Recheck GC state, scan health, AND live hash count AFTER awaiting inner callback (P0-15)!
                            let st_after = gc_state_inner.load(Ordering::Acquire);
                            if st_after == GC_SHUTTING_DOWN
                                || st_after == GC_GATED
                                || metrics_inner.scan_failed.load(Ordering::Acquire)
                                || metrics_inner.row_count.load(Ordering::Relaxed)
                                    >= org_store::MAX_DOC_ROWS
                                || live.len() >= org_store::MAX_DOC_ROWS
                            {
                                return ProtectOutcome::Abort;
                            }
                            if matches!(out, ProtectOutcome::Abort) {
                                metrics_inner
                                    .protect_failures
                                    .fetch_add(1, Ordering::Relaxed);
                            } else {
                                metrics_inner.gc_cycles.fetch_add(1, Ordering::Release);
                            }
                            out
                        }
                    }
                })
            });

            let mut fs_opts = FsStoreOptions::new(&blobs_dir);
            // Inline all admissible org-doc payloads (<= 32 KiB) inside the pre-created 0600 blobs.db.
            fs_opts.inline.max_data_inlined = 65_536;
            fs_opts.inline.max_outboard_inlined = 65_536;
            fs_opts.gc = Some(GcConfig {
                interval: gc_interval,
                add_protected: Some(gated_protect_cb),
            });
            let blobs_fs = run_bounded!(
                "FsStore load",
                async {
                    FsStore::load_with_opts(blobs_dir.join("blobs.db"), fs_opts)
                        .await
                        .context("loading persistent FsStore")
                }
            )?;
            let blobs_store: iroh_blobs::api::Store = (*blobs_fs).clone();
            rollback.inner_mut().blobs = Some(blobs_store.clone());

            let incarnation =
                u64::from_le_bytes(SecretKey::generate().to_bytes()[..8].try_into()?);
            let mut org_state = OrgState::new(local_id, usize::from(sentinel_cfg.ban_quorum));
            org_state.pinned_observer = pinned_observer;
            org_state.observers.set_pinned_peer(pinned_observer);
            let mut caches = org_doc::OrgDriverCaches::new(local_id, incarnation);

            // Stream verified rows from `docs.redb` directly into bounded projections (P0-04, P0-16).
            let mut prior_local = if is_new {
                rollback
                    .inner_mut()
                    .guard
                    .as_ref()
                    .unwrap()
                    .init_fresh_docs_author()?;
                org_doc::PriorLocalService::default()
            } else {
                let offline_stream = rollback
                    .inner_mut()
                    .guard
                    .as_ref()
                    .unwrap()
                    .stream_docs_offline()?;
                run_bounded!(
                    "offline hydration",
                    org_doc::hydrate_stream_offline(
                        offline_stream,
                        &blobs_store,
                        allow_relay,
                        pinned_observer,
                        local_id,
                        &mut org_state,
                        &mut caches,
                        &metrics,
                    )
                )?
            };

            // Phase 2: Seed ban watch & dispatcher BEFORE spawning embedded relay or endpoint!
            let initial_bans: BTreeSet<PeerId> = org_state.bans.banned_peers().copied().collect();
            let (bans_tx, bans_rx) = watch::channel(initial_bans.clone());
            let dispatcher = Arc::new(SpartaDispatcher::default());
            for &banned in &initial_bans {
                dispatcher.ban(banned);
            }

            let effective_relay = match serve_relay {
                Some(bind_addr) => {
                    let srv = run_bounded!(
                        "embedded relay spawn",
                        crate::net::RelayServer::spawn_with_admission_gate(
                            bind_addr,
                            relay.clone(),
                            bans_rx.clone(),
                            relay_admitting.clone(),
                            local_id,
                        )
                    )?;
                    let url = srv.url().clone();
                    rollback.inner_mut().relay = Some(srv);
                    Some(url)
                }
                None => relay,
            };
            let effective_allow_relay = internet || effective_relay.is_some();

            let filtered_seeds: Vec<EndpointAddr> = join_seeds
                .into_iter()
                .filter(|a| *a.id.as_bytes() != local_id && !initial_bans.contains(a.id.as_bytes()))
                .collect();
            let effective_invite = Invite {
                key: invite_key,
                seeds: filtered_seeds.clone(),
            };

            // Phase 3: Bind verified persistent identity with EndpointHooks gating admission,
            // spawn Gossip + Docs::persistent + Router (with AcceptOnlyBlobsProtocol!).
            let (endpoint, lookup) = run_bounded!("endpoint bind", async {
                let mut builder = if internet {
                    Endpoint::builder(presets::N0)
                } else if effective_relay.is_some() {
                    Endpoint::builder(presets::Minimal)
                } else {
                    Endpoint::builder(presets::Minimal)
                        .clear_ip_transports()
                        .bind_addr("127.0.0.1:0")?
                };
                if let Some(url) = effective_relay {
                    builder = builder.relay_mode(RelayMode::custom([url]));
                }
                let lookup = MemoryLookup::from_endpoint_info(filtered_seeds.clone());
                let config = QuicTransportConfig::builder()
                    .stream_receive_window(VarInt::from_u32(256 * 1024))
                    .receive_window(VarInt::from_u32(1 << 20))
                    .send_window(1 << 20)
                    .build();
                let endpoint = builder
                    .secret_key(SecretKey::from_bytes(&endpoint_secret))
                    .hooks(AdmissionEndpointHooks {
                        admitting: admitting.clone(),
                        bans: bans_rx.clone(),
                    })
                    .transport_config(config)
                    .address_lookup(lookup.clone())
                    .bind()
                    .await?;
                ensure!(
                    *endpoint.id().as_bytes() == local_id,
                    "bound endpoint ID disagrees with persisted endpoint.key"
                );
                if effective_allow_relay {
                    let rem = startup_deadline.saturating_duration_since(Instant::now());
                    timeout(rem.min(Duration::from_secs(30)), endpoint.online())
                        .await
                        .context("Iroh relay unavailable")?;
                }
                Ok::<_, anyhow::Error>((endpoint, lookup))
            })?;
            rollback.inner_mut().endpoint = Some(endpoint.clone());

            let gossip = Gossip::builder().spawn(endpoint.clone());
            let docs = run_bounded!("Docs::persistent spawn", async {
                Docs::persistent(docs_dir.clone())
                    .protect_handler(protect_handler)
                    .spawn(endpoint.clone(), blobs_store.clone(), gossip.clone())
                    .await
                    .context("spawning Docs::persistent")
            })?;
            rollback.inner_mut().docs = Some(docs.clone());

            budget::verify_workspace()?;

            let inbound_conns = Arc::new(Mutex::new(HashMap::new()));
            let boundary_conns = Arc::new(Mutex::new(HashMap::new()));
            let boundary_service = Arc::new(Mutex::new(None));
            let boundary_admission = dispatcher.budget.bulk_admission().clone();
            let boundary_limits = BoundaryLimits::for_bandwidth(bandwidth_mbps);
            let pipeline_conns = Arc::new(Mutex::new(HashMap::new()));
            let next_pipeline_conn_id = Arc::new(AtomicU64::new(1));
            let pipeline_service = Arc::new(Mutex::new(None));

            let weak_slot: Arc<OnceLock<std::sync::Weak<TransportInner>>> =
                Arc::new(OnceLock::new());
            let boundary_proto = DeferredBoundaryProtocol {
                weak_slot: weak_slot.clone(),
                service_slot: boundary_service.clone(),
                admission: boundary_admission.clone(),
                connections: boundary_conns.clone(),
                limits: boundary_limits,
            };
            let pipeline_proto = DeferredPipelineProtocol {
                weak_slot: weak_slot.clone(),
                service_slot: pipeline_service.clone(),
                connections: pipeline_conns.clone(),
                next_conn_id: next_pipeline_conn_id.clone(),
                opening_permits: Arc::new(tokio::sync::Semaphore::new(8)),
                guarded: false,
            };
            let pipeline_guarded_proto = DeferredPipelineProtocol {
                guarded: true,
                ..pipeline_proto.clone()
            };

            let router = Router::builder(endpoint)
                .accept(
                    iroh_blobs::ALPN,
                    AcceptOnlyBlobsProtocol(BlobsProtocol::new(&blobs_store, None)),
                )
                .accept(iroh_gossip::ALPN, gossip.clone())
                .accept(
                    iroh_docs::ALPN,
                    SyncGatedDocsProtocol {
                        docs: docs.clone(),
                        admitting: admitting.clone(),
                        sync_isolated: metrics.sync_isolated.clone(),
                    },
                )
                .accept(
                    SPARTA_ALPN,
                    SpartaProtocol {
                        dispatcher: dispatcher.clone(),
                        connections: inbound_conns.clone(),
                    },
                )
                .accept(BOUNDARY_ALPN, boundary_proto)
                .accept(PIPELINE_ALPN, pipeline_proto)
                .accept(PIPELINE_GUARDED_ALPN, pipeline_guarded_proto)
                .spawn();
            // Router now owns endpoint & docs shutdown.
            rollback.inner_mut().endpoint = None;
            rollback.inner_mut().docs = None;
            rollback.inner_mut().router = Some(router);

            // Open persistent org doc WITHOUT starting sync yet (subscribe first!).
            let (doc, author_id, mut events) = run_bounded!(
                "open persistent org doc",
                org_doc::open_org_doc_persistent_no_sync(
                    &docs,
                    rollback.inner_mut().guard.as_ref().unwrap(),
                )
            )?;
            rollback.inner_mut().doc = Some(doc);

            // Phase 4: Reconcile `doc.get_many(Query::all())` through shared decoder, withdraw
            // any obsolete local serving/online service rows, flush BOTH stores unconditionally
            // on every startup, and commit `manifest.json` LAST on fresh init (ADR 010, P0-09)!
            let mut pump = org_doc::EventPumpState::default();
            let floors = run_bounded!("startup reconcile and withdrawal", async {
                let doc_ref = rollback.inner_mut().doc.as_ref().unwrap();
                org_doc::reconcile_doc_initial(
                    doc_ref,
                    &blobs_store,
                    &mut events,
                    &mut pump,
                    effective_allow_relay,
                    pinned_observer,
                    local_id,
                    &mut org_state,
                    &mut caches,
                    &metrics,
                    &mut prior_local,
                )
                .await?;
                let floors = org_doc::withdraw_obsolete_local_service(
                    doc_ref,
                    &blobs_store,
                    &mut events,
                    &mut pump,
                    author_id,
                    local_id,
                    incarnation,
                    &prior_local,
                    &mut org_state,
                    &mut caches,
                    pinned_observer,
                    startup_deadline,
                )
                .await?;
                // Flush BOTH stores on EVERY startup (fresh AND restart!) so withdrawals commit (P0-09)!
                org_doc::flush_docs_and_blobs(doc_ref, &blobs_store).await?;
                let guard_ref = rollback.inner_mut().guard.as_ref().unwrap();
                if is_new {
                    guard_ref.commit_manifest()?;
                }
                let usage = guard_ref.check_disk_usage()?;
                metrics.record_disk_usage(usage);
                if usage.warn_80 {
                    eprintln!(
                        "warning: persistent org state usage at >=80% after init ({} / {} bytes)",
                        usage.used_bytes, usage.budget_bytes
                    );
                }
                ensure!(
                    !usage.stop_90,
                    "persistent state exceeded 90% disk budget ({} / {} bytes) at startup",
                    usage.used_bytes,
                    usage.budget_bytes
                );
                Ok::<_, anyhow::Error>(floors)
            })?;

            // Optional test barrier immediately BEFORE enabling GC/admission and calling start_sync!
            #[cfg(feature = "test-hooks")]
            {
                if let Some(addr_tx) = pre_sync_addr_tx {
                    let _ = addr_tx.send(
                        rollback
                            .inner_mut()
                            .router
                            .as_ref()
                            .unwrap()
                            .endpoint()
                            .addr(),
                    );
                }
                if let Some((reached, release)) = pre_sync_barrier {
                    reached.notify_one();
                    tokio::select! {
                        biased;
                        _ = stop.cancelled() => {
                            anyhow::bail!("persistent observer startup cancelled at pre-sync barrier");
                        }
                        _ = tokio::time::sleep_until(startup_deadline) => {
                            anyhow::bail!("persistent observer startup timed out at pre-sync barrier");
                        }
                        _ = release.notified() => {}
                    }
                }
            }

            // Final cancellation & deadline gate BEFORE enabling admission and calling start_sync (P0-08)!
            ensure!(
                !stop.is_cancelled(),
                "persistent observer startup cancelled before enabling admission"
            );
            ensure!(
                Instant::now() < startup_deadline,
                "persistent observer startup deadline elapsed before enabling admission"
            );

            // Phase 5: Enable protected GC and endpoint/relay admission, start sync with filtered
            // seeds while `rollback` still owns every resource, then transfer ownership cleanly!
            advance_gc_state(&gc_state, GC_ENABLED);
            admitting.store(true, Ordering::Release);
            relay_admitting.store(true, Ordering::Release);
            run_bounded!("doc.start_sync", async {
                rollback
                    .inner_mut()
                    .doc
                    .as_ref()
                    .unwrap()
                    .start_sync(filtered_seeds.clone())
                    .await
                    .context("starting persistent iroh-docs sync")
            })?;

            ensure!(
                !stop.is_cancelled(),
                "persistent observer startup cancelled immediately after start_sync"
            );

            let res = rollback.disarm();
            let guard = res.guard.expect("guard present");
            let router = res.router.expect("router present");
            let doc = res.doc.expect("doc present");
            let relay_server = res.relay;

            let seeds_map: BTreeMap<EndpointId, EndpointAddr> =
                filtered_seeds.iter().map(|a| (a.id, a.clone())).collect();
            let (org_writes_tx, org_writes_rx) = mpsc::channel(512);
            let (org_sync_tx, org_sync_rx) = watch::channel(0u64);
            let (dir_tx, _) = watch::channel(0u64);
            let (route_tx, _) = watch::channel(0u64);
            let (quarantine_tx, _) = watch::channel(0u64);
            let (fatal_tx, _) = watch::channel(None);
            let drain = CancellationToken::new();
            let guard_slot = Arc::new(Mutex::new(Some(guard)));

            let persistent_rt = PersistentRuntime {
                blobs: blobs_store.clone(),
                drain: drain.clone(),
                admitting: admitting.clone(),
                relay_admitting: relay_admitting.clone(),
                gc_state: gc_state.clone(),
                fatal_tx: fatal_tx.clone(),
                org_task: Mutex::default(),
                guard: guard_slot.clone(),
                metrics: metrics.clone(),
                floors,
            };

            let inner = Arc::new(TransportInner {
                shutdown: OnceLock::new(),
                subscriptions: TaskTracker::new(),
                router,
                gossip,
                lookup,
                dispatcher,
                outbound_conns: Mutex::default(),
                dialing: Mutex::default(),
                inbound_conns,
                boundary_conns,
                boundary_service,
                next_boundary_id: AtomicU64::new(1),
                boundary_admission,
                boundary_limits,
                pipeline_conns,
                next_pipeline_conn_id,
                pipeline_service,
                next_pipeline_id: AtomicU64::new(floors.pipeline_epoch.saturating_add(1)),
                next_edge_seq: AtomicU64::new(1),
                bandwidth_mbps,
                invite: effective_invite,
                internet: effective_allow_relay,
                origin: Instant::now(),
                incarnation,
                seeds: Mutex::new(seeds_map),
                routes: Mutex::default(),
                pipeline_addrs: Mutex::default(),
                history: Mutex::default(),
                active_generations: Mutex::default(),
                next_generation: AtomicU64::new(1),
                sentinel_cfg,
                org: Mutex::new(org_state),
                bans_tx,
                dir_tx,
                route_tx,
                quarantine_tx,
                dropped_quarantine_writes: AtomicU64::new(0),
                pipeline_pin_cancels: Mutex::default(),
                next_pin_cancel_id: AtomicU64::new(1),
                outbound_dial_permits: Arc::new(tokio::sync::Semaphore::new(2)),
                org_writes_tx,
                org_sync_tx,
                org_task: Mutex::default(),
                persistent: Some(persistent_rt),
                relay_server: Mutex::new(relay_server),
                root: CancellationToken::new(),
            });
            let _ = weak_slot.set(Arc::downgrade(&inner));

            let weak = Arc::downgrade(&inner);
            let org_handle = tokio::spawn(org_doc::run_org_doc_persistent(
                org_doc::PersistentOrgDriver {
                    weak,
                    doc,
                    blobs: blobs_store,
                    author_id,
                    events,
                    pump,
                    writes_rx: org_writes_rx,
                    sync_wake_rx: org_sync_rx,
                    drain,
                    admitting,
                    relay_admitting,
                    gc_state,
                    fatal_tx,
                    caches,
                    metrics,
                    guard: guard_slot,
                },
            ));
            if let Some(p) = &inner.persistent {
                *p.org_task.lock().unwrap() = Some(org_handle);
            }
            Ok(Self { inner })
        }
        .await;

        if result.is_err() {
            rollback.rollback().await;
        }
        result
    }

    /// Returns the immutable SENTINEL configuration bound to this endpoint.
    pub fn sentinel_config(&self) -> SentinelConfig {
        self.inner.sentinel_cfg
    }

    /// Returns `true` if `peer` has been banned via organization vote quorum.
    pub fn is_banned(&self, peer: &PeerId) -> bool {
        self.inner.is_banned(peer)
    }

    /// Returns a watch firing whenever the organization ban set updates.
    pub fn ban_watch(&self) -> watch::Receiver<BTreeSet<PeerId>> {
        self.inner.bans_tx.subscribe()
    }

    /// Returns a watch firing whenever the `pipeline/<peer>` directory or ban set updates.
    pub fn route_watch(&self) -> watch::Receiver<u64> {
        self.inner.route_tx.subscribe()
    }

    /// Looks up the latest verified [`PipelineFact`] for `peer`.
    pub fn pipeline_fact(&self, peer: PeerId) -> Option<PipelineFact> {
        self.inner.org.lock().unwrap().pipelines.get(&peer).cloned()
    }

    /// Returns a complete snapshot of ALL currently fresh, non-banned `pipeline/<peer>` entries
    /// (including stage-0 `Partial(0)` drivers) for deterministic Stage-0 fallback election (P1-23).
    pub fn pipeline_directory_snapshot(&self) -> Vec<PipelineFact> {
        let now_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        let now_mono = self
            .inner
            .origin
            .elapsed()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        let org = self.inner.org.lock().unwrap();
        org.pipelines
            .all()
            .filter(|f| {
                !org.bans.is_banned(&f.record.peer)
                    && org.is_pipeline_live_eligible(&f.record.peer)
                    && org
                        .pipelines
                        .is_fresh_at(&f.record.peer, now_unix, Some(now_mono))
            })
            .cloned()
            .collect()
    }

    /// Publishes a `pipeline/<local>` record into `iroh-docs` with local write acknowledgement.
    pub async fn publish_pipeline(&self, row: PipelineRecordV1) -> Result<DocOrder> {
        ensure!(!self.inner.root.is_cancelled(), "transport shut down");
        ensure!(row.peer == self.peer_id(), "pipeline record peer mismatch");
        org_doc::validate_pipeline_ticket(&row, self.inner.internet)?;
        let (key, value) = org_doc::encode_pipeline_entry(&row)?;
        let (reply, rx) = oneshot::channel();
        self.inner
            .org_writes_tx
            .send(OrgWrite::Pipeline { key, value, reply })
            .await
            .map_err(|_| anyhow::anyhow!("org driver stopped"))?;
        rx.await.context("pipeline publication cancelled")?
    }

    /// Creates a statically dispatched `IrohPipelineNet` handle for driving `agora/pipeline/1` RPCs.
    pub(crate) fn pipeline_net(&self) -> IrohPipelineNet {
        IrohPipelineNet {
            inner: self.inner.clone(),
        }
    }

    /// Registers this node's configured bandwidth cap with the shared [`budget::PipelinePacer`]
    /// independently of whether an inbound RPC service is active (P1-32: Stage-0 drivers too!).
    pub(crate) fn register_pipeline_bandwidth(&self) -> budget::PipelineRateRegistration {
        let bps = budget::PipelinePacer::bytes_per_sec_for_bandwidth(
            (self.inner.bandwidth_mbps > 0.0).then_some(f64::from(self.inner.bandwidth_mbps)),
        );
        self.inner.dispatcher.budget.pipeline_pacer().register(bps)
    }

    /// Allocates the next strictly increasing positive local pipeline service epoch (P2-5).
    pub(crate) fn next_pipeline_service_epoch(&self) -> Result<u64> {
        let mut cur = self.inner.next_pipeline_id.load(Ordering::Relaxed);
        loop {
            ensure!(
                cur > 0 && cur < u64::MAX,
                "pipeline service epoch exhausted"
            );
            match self.inner.next_pipeline_id.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(cur),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Returns the earliest monotonic delay until any currently fresh online `pipeline/<peer>`
    /// entry expires (for event-driven freshness wakeups, P2-2).
    pub(crate) fn next_pipeline_expiry_delay(&self) -> Option<Duration> {
        let now_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        let now_mono = self
            .inner
            .origin
            .elapsed()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        self.inner
            .org
            .lock()
            .unwrap()
            .pipelines
            .next_expiry_delay_us(now_unix, Some(now_mono))
            .map(Duration::from_micros)
    }

    /// Registers an active `agora/pipeline/1` service handler for inbound stage RPCs with
    /// atomic root/external-stop check under the registration slot lock (P0-4, P1-29).
    pub(crate) fn register_pipeline_service(
        &self,
        config: pipeline::PipelineConfig,
        owner: pipeline::LiveOwnerPort,
        shared: Arc<Mutex<pipeline::PipelineSharedState>>,
        report_tx: Option<mpsc::UnboundedSender<pipeline::AttemptReport>>,
        external_stop: &CancellationToken,
    ) -> Result<PipelineService> {
        let id = config.service_epoch;
        ensure!(id > 0, "pipeline service epoch must be positive");
        let rate_guard = self.register_pipeline_bandwidth();
        let stop = self.inner.root.child_token();
        // P0-4: Link runtime external_stop directly into service cancellation so external stop
        // immediately cancels inbound handlers even before transport shutdown!
        let ext_bridge = if !external_stop.is_cancelled() {
            let ext = external_stop.clone();
            let svc_stop = stop.clone();
            Some(tokio::spawn(async move {
                tokio::select! {
                    _ = ext.cancelled() => svc_stop.cancel(),
                    _ = svc_stop.cancelled() => {}
                }
            }))
        } else {
            stop.cancel();
            None
        };
        let tasks = TaskTracker::new();
        let svc = Arc::new(RegisteredPipelineService {
            id,
            config,
            owner,
            shared,
            report_tx,
            stop: stop.clone(),
            external_stop: external_stop.clone(),
            tasks: tasks.clone(),
            _rate_guard: rate_guard,
        });
        let mut slot = self.inner.pipeline_service.lock().unwrap();
        ensure!(
            !self.inner.root.is_cancelled() && !external_stop.is_cancelled(),
            "transport or runtime shut down"
        );
        ensure!(slot.is_none(), "pipeline service already registered");
        *slot = Some(svc);
        Ok(PipelineService {
            id,
            slot: self.inner.pipeline_service.clone(),
            stop,
            tasks,
            ext_bridge,
        })
    }

    /// Returns a watch firing whenever the `observer/<peer>` directory or ban set updates.
    pub fn directory_watch(&self) -> watch::Receiver<u64> {
        self.inner.dir_tx.subscribe()
    }

    /// Returns all currently retained verified `observer/<peer>` directory entries.
    pub fn observer_directory(&self) -> Vec<ObserverFact> {
        self.inner
            .org
            .lock()
            .unwrap()
            .observers
            .all()
            .cloned()
            .collect()
    }

    /// Looks up the latest verified [`ObserverFact`] for `peer`.
    pub fn observer(&self, peer: PeerId) -> Option<ObserverFact> {
        self.inner.org.lock().unwrap().observers.get(&peer).cloned()
    }

    /// Publishes an `observer/<local>` record into `iroh-docs` with local write acknowledgement.
    pub async fn publish_observer(&self, row: ObserverRecordV1) -> Result<DocOrder> {
        ensure!(!self.inner.root.is_cancelled(), "transport shut down");
        ensure!(row.peer == self.peer_id(), "observer peer mismatch");
        org_doc::validate_observer_ticket(&row, self.inner.internet)?;
        let (key, value) = org_doc::encode_observer_entry(&row)?;
        let (reply, rx) = oneshot::channel();
        self.inner
            .org_writes_tx
            .send(OrgWrite::Observer { key, value, reply })
            .await
            .map_err(|_| anyhow::anyhow!("org driver stopped"))?;
        rx.await.context("observer publication cancelled")?
    }

    /// Pins an operator-configured Observer peer so it is retained across the
    /// directory's 512-entry projection bound (P1.3).
    pub fn pin_observer(&self, peer: Option<PeerId>) {
        let mut org = self.inner.org.lock().unwrap();
        org.pinned_observer = peer;
        org.observers.set_pinned_peer(peer);
    }

    /// Reserves a bounded `Lane::BoundaryBuild` permit for frozen artifact creation (P0.4).
    pub(crate) async fn reserve_boundary_build(
        &self,
        deadline: Instant,
        stop: &CancellationToken,
    ) -> Result<budget::Lease> {
        self.inner
            .dispatcher
            .budget
            .reserve_bounded(
                budget::Lane::BoundaryBuild,
                boundary::BOUNDARY_BLOCK_BYTES,
                deadline,
                stop,
            )
            .await
    }

    /// Atomically verifies ban status, serving status, incarnation, revocation generation,
    /// run binding, and wall+monotonic freshness under the `org` mutex while executing the
    /// infallible host swap closure `commit` (P0.2).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_bootstrap_under_org_lock<T>(
        &self,
        source: PeerId,
        expected_run: RunId,
        pin_incarnation: u64,
        pin_revocation_gen: u64,
        deadline: Instant,
        stop: &CancellationToken,
        commit: impl FnOnce() -> T,
    ) -> Result<T> {
        let now_unix_us = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        let now_mono_us = self
            .inner
            .origin
            .elapsed()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        let org = self.inner.org.lock().unwrap();
        ensure!(
            !stop.is_cancelled() && !self.inner.root.is_cancelled() && Instant::now() < deadline,
            "bootstrap deadline or stop reached before commit"
        );
        ensure!(
            !org.bans.is_banned(&source),
            "observer banned before commit"
        );
        let latest = org
            .observers
            .get(&source)
            .context("observer disappeared before commit")?;
        ensure!(
            org.is_observer_live_eligible(&source)
                && latest.record.serving
                && latest.record.run_id == expected_run
                && latest.record.incarnation == pin_incarnation
                && org.observers.revocation_gen(&source) == pin_revocation_gen
                && org
                    .observers
                    .is_fresh_at(&source, now_unix_us, Some(now_mono_us)),
            "observer withdrew, expired, or restarted before commit"
        );
        Ok(commit())
    }

    /// Selects and validates a live, serving, fresh, non-banned Observer snapshot for `run`.
    pub fn select_snapshot(
        &self,
        peer: PeerId,
        run: RunId,
        snapshot_pin: Option<Digest>,
    ) -> Result<SelectedSnapshot> {
        self.select_snapshot_with_gen(peer, run, snapshot_pin)
            .map(|(snap, _)| snap)
    }

    /// Selects and validates a live, serving, fresh, non-banned Observer snapshot AND captures
    /// its directory revocation generation atomically under ONE `org` lock acquisition (P1-6).
    pub(crate) fn select_snapshot_with_gen(
        &self,
        peer: PeerId,
        run: RunId,
        snapshot_pin: Option<Digest>,
    ) -> Result<(SelectedSnapshot, u64)> {
        ensure!(peer != self.peer_id(), "cannot bootstrap from self");
        let now_unix_us = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        let now_mono_us = self
            .inner
            .origin
            .elapsed()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        let (fact, rev_gen) = {
            let org = self.inner.org.lock().unwrap();
            ensure!(!org.bans.is_banned(&peer), "selected observer is banned");
            ensure!(
                org.is_observer_live_eligible(&peer)
                    && org
                        .observers
                        .is_fresh_at(&peer, now_unix_us, Some(now_mono_us)),
                "observer directory entry is missing or stale"
            );
            let f = org
                .observers
                .get(&peer)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("observer not yet discovered in directory"))?;
            let g = org.observers.revocation_gen(&peer);
            (f, g)
        };
        ensure!(
            fact.record.run_id == run && fact.record.serving,
            "observer is not serving this run"
        );
        let snap = fact
            .record
            .snapshot
            .as_ref()
            .context("serving observer missing snapshot summary")?;
        if let Some(pin) = snapshot_pin {
            ensure!(
                snap.snapshot_id == pin,
                "observer snapshot_id differs from operator pin"
            );
        }
        let addr = org_doc::validate_observer_ticket(&fact.record, self.inner.internet)?;
        Ok((
            SelectedSnapshot {
                snapshot_id: snap.snapshot_id,
                fact,
                addr,
            },
            rev_gen,
        ))
    }

    /// Registers `catalog` to serve immutable checkpoints over `agora/boundary/2`.
    pub fn serve_boundaries(&self, catalog: SharedCatalog) -> Result<BoundaryService> {
        ensure!(!self.inner.root.is_cancelled(), "transport shut down");
        let mut slot = self.inner.boundary_service.lock().unwrap();
        ensure!(slot.is_none(), "boundary service already registered");
        let id = self.inner.next_boundary_id.fetch_add(1, Ordering::Relaxed);
        let stop = self.inner.root.child_token();
        let tasks = TaskTracker::new();
        *slot = Some(Arc::new(boundary::RegisteredBoundaryService {
            id,
            catalog,
            stop: stop.clone(),
            tasks: tasks.clone(),
        }));
        Ok(BoundaryService {
            id,
            service_slot: self.inner.boundary_service.clone(),
            stop,
            tasks,
        })
    }

    /// Fetches and cryptographically verifies a checkpoint from `pin` over `agora/boundary/2`.
    pub async fn fetch_boundary(
        &self,
        expected: Arc<ExpectedBoundary>,
        pin: SelectedSnapshot,
        scope: LoadScope,
        deadline: Instant,
    ) -> Result<VerifiedDownload> {
        let stop = self.inner.root.child_token();
        match self
            .fetch_boundary_attempt(expected, &pin, scope, deadline, stop)
            .await
        {
            Ok(download) => Ok(download),
            Err(boundary::FetchAttemptError::Busy) => anyhow::bail!("boundary server busy"),
            Err(boundary::FetchAttemptError::Stale) => anyhow::bail!("boundary snapshot stale"),
            Err(boundary::FetchAttemptError::Transient(e))
            | Err(boundary::FetchAttemptError::Terminal(e)) => Err(e),
        }
    }

    /// Internal single-attempt fetch exposing retryable [`boundary::FetchAttemptError`]
    /// and caller-controlled cancellation token (P0.3).
    pub(crate) async fn fetch_boundary_attempt(
        &self,
        expected: Arc<ExpectedBoundary>,
        pin: &SelectedSnapshot,
        scope: LoadScope,
        deadline: Instant,
        stop: CancellationToken,
    ) -> std::result::Result<VerifiedDownload, boundary::FetchAttemptError> {
        self.fetch_boundary_attempt_rich(expected, pin, scope, deadline, stop)
            .await
            .map(boundary::VerifiedDownloadRich::into_public)
    }

    /// Internal rich single-attempt fetch preserving full verified
    /// [`crate::models::spec::ImageStamp`] for
    /// both Full and single-stage Partial startup installation.
    pub(crate) async fn fetch_boundary_attempt_rich(
        &self,
        expected: Arc<ExpectedBoundary>,
        pin: &SelectedSnapshot,
        scope: LoadScope,
        deadline: Instant,
        stop: CancellationToken,
    ) -> std::result::Result<boundary::VerifiedDownloadRich, boundary::FetchAttemptError> {
        let mut net = IrohBoundaryNet::new(
            self.inner.clone(),
            self.inner.boundary_admission.clone(),
            self.inner.boundary_limits,
        );
        let linked = self.inner.root.child_token();
        let linked_c = linked.clone();
        let stop_watch = tokio::spawn(async move {
            stop.cancelled().await;
            linked_c.cancel();
        });
        net.set_stop(linked);
        if let Some(addr) = pin.addr.clone() {
            net.set_target_addr(addr);
        }
        let io = boundary::TokioBoundaryIo(self.inner.dispatcher.budget.clone());
        let res = boundary::fetch_rich(&net, &io, expected, pin, scope, deadline).await;
        stop_watch.abort();
        res
    }

    /// Returns the number of distinct accusations currently recorded for `target`.
    pub fn ban_votes(&self, target: &PeerId) -> usize {
        self.inner.org.lock().unwrap().bans.vote_count(target)
    }

    /// Records a local SENTINEL accusation and publishes it into the shared `iroh-docs` org replica.
    pub fn accuse(&self, acc: Accusation) {
        if self.inner.sentinel_cfg.mode != SentinelMode::Enforce
            || self.inner.root.is_cancelled()
            || !acc.is_valid()
            || acc.accuser != self.peer_id()
        {
            return;
        }
        let should_send = {
            let mut org = self.inner.org.lock().unwrap();
            org.bans.should_issue(acc.target, acc.round)
        };
        if !should_send {
            return;
        }
        if let Ok((k, v)) = org_doc::encode_ban(&acc) {
            self.inner.apply_org_fact(OrgFact::Ban(acc));
            if self
                .inner
                .org_writes_tx
                .try_send(OrgWrite::FireAndForget(k, v))
                .is_err()
                && let Some(p) = &self.inner.persistent
            {
                p.metrics.rejected_writes.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Publishes a reducer-signed post-SENTINEL [`WorkReceipt`] into the shared `iroh-docs` org replica.
    pub fn record_work_receipt(&self, receipt: WorkReceipt) {
        if self.inner.root.is_cancelled() || !receipt.is_valid() || receipt.issuer != self.peer_id()
        {
            return;
        }
        if let Ok((k, v)) = org_doc::encode_receipt(&receipt) {
            self.inner.apply_org_fact(OrgFact::Receipt(receipt));
            if self
                .inner
                .org_writes_tx
                .try_send(OrgWrite::FireAndForget(k, v))
                .is_err()
                && let Some(p) = &self.inner.persistent
            {
                p.metrics.rejected_writes.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Publishes a receiver-signed [`ReceiptAttestation`] into the shared `iroh-docs` org replica.
    pub fn attest_work_receipt(&self, attestation: ReceiptAttestation) {
        if self.inner.root.is_cancelled()
            || !attestation.is_valid()
            || attestation.attester != self.peer_id()
        {
            return;
        }
        if let Ok((k, v)) = org_doc::encode_attestation(&attestation) {
            self.inner.apply_org_fact(OrgFact::Attestation(attestation));
            if self
                .inner
                .org_writes_tx
                .try_send(OrgWrite::FireAndForget(k, v))
                .is_err()
                && let Some(p) = &self.inner.persistent
            {
                p.metrics.rejected_writes.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Returns a deterministic snapshot of post-SENTINEL attested credits across all peers.
    pub fn ledger_snapshot(&self) -> BTreeMap<PeerId, PeerLedgerStats> {
        let org = self.inner.org.lock().unwrap();
        org.ledger.snapshot(|p| org.bans.is_banned(p))
    }

    /// Returns post-SENTINEL attested credits for a single `peer`.
    pub fn peer_credits(&self, peer: &PeerId) -> PeerLedgerStats {
        let org = self.inner.org.lock().unwrap();
        org.ledger.peer_stats(peer, |p| org.bans.is_banned(p))
    }

    /// Returns a watch handle firing whenever projected quarantine votes or ban eligibility change.
    pub fn quarantine_watch(&self) -> watch::Receiver<u64> {
        self.inner.quarantine_tx.subscribe()
    }

    /// Publishes an author-bound [`QuarantineVote`] through the bounded org-doc queue,
    /// returning `Ok(true)` when queued and `Ok(false)` if dropped due to queue pressure (ADR 011 P1-14).
    pub fn publish_quarantine_vote(&self, vote: QuarantineVote) -> Result<bool> {
        ensure!(!self.inner.root.is_cancelled(), "transport shut down");
        ensure!(
            vote.voter == self.peer_id(),
            "quarantine vote voter mismatch"
        );
        let (k, v) = org_doc::encode_quarantine(&vote)?;
        self.inner.apply_org_fact(OrgFact::Quarantine(vote));
        if self
            .inner
            .org_writes_tx
            .try_send(OrgWrite::FireAndForget(k, v))
            .is_err()
        {
            self.inner
                .dropped_quarantine_writes
                .fetch_add(1, Ordering::Relaxed);
            if let Some(p) = &self.inner.persistent {
                p.metrics.rejected_writes.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(false);
        }
        Ok(true)
    }

    /// Executes an infallible pull-only recovery host swap atomically under the organization
    /// ban lock after rechecking cancellation, deadline, and every contributing peer's ban
    /// status (ADR 011 P0-07).
    pub(crate) fn commit_pull_recovery_under_org_lock(
        &self,
        sources: &BTreeSet<PeerId>,
        deadline: tokio::time::Instant,
        stop: &CancellationToken,
        swap: &mut dyn FnMut(),
    ) -> Result<()> {
        let org = self.inner.org.lock().unwrap();
        ensure!(
            !stop.is_cancelled() && !self.inner.root.is_cancelled(),
            "pull-only recovery cancelled before promotion"
        );
        ensure!(
            tokio::time::Instant::now() < deadline,
            "pull-only recovery deadline expired before promotion"
        );
        for peer in sources {
            ensure!(
                !org.bans.is_banned(peer),
                "pull-only recovery contributor was banned before promotion"
            );
        }
        swap();
        Ok(())
    }

    /// Returns deterministically ordered remote quarantine exclusions for `corpus`, lazily
    /// filtering out self-authored and banned-peer votes and capped by `limit`.
    pub fn quarantine_snapshot(
        &self,
        corpus: CorpusId,
        quorum: usize,
        limit: usize,
    ) -> Vec<DocumentCoordinate> {
        let local = self.peer_id();
        let org = self.inner.org.lock().unwrap();
        org.quarantine
            .effective_rows(corpus, local, quorum, |p| org.bans.is_banned(p), limit)
    }

    /// Returns the number of retained distinct non-banned votes for `(corpus, coord)`.
    pub fn quarantine_vote_count(&self, corpus: CorpusId, coord: DocumentCoordinate) -> usize {
        let local = self.peer_id();
        let org = self.inner.org.lock().unwrap();
        org.quarantine
            .eligible_vote_count(corpus, coord, local, |p| org.bans.is_banned(p))
    }

    /// Returns the number of retained distinct votes across all peers (including self) for
    /// `(corpus, coord)` for diagnostics and persistent replay verification.
    pub fn quarantine_retained_vote_count(
        &self,
        corpus: CorpusId,
        coord: DocumentCoordinate,
    ) -> usize {
        self.inner
            .org
            .lock()
            .unwrap()
            .quarantine
            .retained_vote_count(corpus, coord)
    }

    /// Returns the count of local quarantine writes dropped because the org-doc queue was full.
    pub fn dropped_quarantine_writes(&self) -> u64 {
        self.inner.dropped_quarantine_writes.load(Ordering::Relaxed)
    }

    /// Public peer identity.
    pub fn peer_id(&self) -> PeerId {
        *self.inner.router.endpoint().id().as_bytes()
    }

    /// Monotonic time used by membership.
    pub fn elapsed(&self) -> Duration {
        self.inner.origin.elapsed()
    }

    /// Live and peak workspace bytes and peak CPU jobs.
    pub fn budget_metrics(&self) -> (usize, usize, usize) {
        self.inner.dispatcher.budget.metrics()
    }

    /// Starts supervised signed stage announcements with persistent sequence,
    /// attempt floors, and an immutable generation ID.
    pub async fn join_stage(
        &self,
        run_id: RunId,
        stage_id: u16,
        mut initial: LocalProgress,
    ) -> Result<StageSession> {
        initial.validate()?;
        let stage = (run_id, stage_id);
        // Serialize registration through task submission with shutdown and
        // retirement of the previous generation. No await under this lock.
        let mut active = self.inner.active_generations.lock().unwrap();
        ensure!(
            !self.inner.root.is_cancelled() && !active.contains_key(&stage),
            "stage already subscribed or transport stopped"
        );
        let generation = self.inner.next_generation.fetch_add(1, Ordering::Relaxed);
        let (seq, applied, closed, accepted) = self
            .inner
            .history
            .lock()
            .unwrap()
            .get(&stage)
            .copied()
            .unwrap_or_default();
        if let Some(custody) = &self.inner.dispatcher.custody {
            let guard = custody.lock().unwrap();
            ensure!(guard.binding().run_id == run_id, "wrong signer run");
            if let Some(s) = guard.selector_floor(stage_id) {
                initial.closed_round = initial.closed_round.max(s.round);
            }
        }
        initial.stage_round = initial.stage_round.max(applied);
        initial.closed_round = initial
            .closed_round
            .max(closed)
            .max(accepted)
            .max(initial.stage_round);
        initial.looking_for_round = None;
        let mut table = ProgressTable::new(
            self.peer_id(),
            self.inner.incarnation,
            run_id,
            stage_id,
            initial.clone(),
        );
        table.resume(seq);
        let (tx, table_rx) = watch::channel(table);
        let (publisher, mut local) = watch::channel(initial.clone());
        let control = StageControl::new(initial, publisher);
        let (health_tx, health_rx) = watch::channel(StageHealth::Starting);
        let (rev_tx, rev_rx) = watch::channel(0u64);
        let inner = self.inner.clone();
        let cancel = inner.root.child_token();
        let stop = cancel.clone();
        let rev_task = rev_tx.clone();
        let sentinel = Arc::new(Mutex::new(SentinelGate::new(self.sentinel_config())?));
        active.insert(
            stage,
            ActiveStage {
                generation,
                control: control.clone(),
                cancel: cancel.clone(),
                commit_lock: Arc::new(Mutex::new(())),
            },
        );
        let task = self.inner.subscriptions.spawn(async move {
            tokio::select! {
                biased;
                _ = stop.cancelled() => {
                    health_tx.send_replace(StageHealth::Closed);
                    rev_task.send_modify(|v| *v = v.wrapping_add(1));
                    Ok(())
                }
                res = async {
                    for retry in 0..=3 {
                        if retry > 0 {
                            health_tx.send_replace(StageHealth::Retrying);
                            rev_task.send_modify(|v| *v = v.wrapping_add(1));
                            sleep(Duration::from_millis(250 << (retry - 1))).await;
                        }
                        let seeds: Vec<_> = inner.stage_seed_ids(stage).into_iter().collect();
                        let result = async {
                            let topic = inner.gossip.subscribe(inner.invite.stage_topic(run_id,stage_id), seeds).await?;
                            health_tx.send_replace(StageHealth::Live);
                            rev_task.send_modify(|v| *v = v.wrapping_add(1));
                            gossip::announce(&inner, topic, stage, generation, &mut local, &tx, &rev_task).await
                        }.await;
                        if retry == 3 {
                            health_tx.send_replace(StageHealth::Failed);
                            rev_task.send_modify(|v| *v = v.wrapping_add(1));
                            return result.context("stage discovery failed after three retries");
                        }
                    }
                    Ok(())
                } => res
            }
        });
        drop(active);
        Ok(StageSession {
            transport: self.clone(),
            stage,
            generation,
            table_rx,
            rev_rx,
            health_rx,
            control,
            sentinel,
            task: Some(task),
            cancel,
        })
    }

    fn start_shutdown(&self) -> Shutdown {
        self.inner
            .shutdown
            .get_or_init(|| {
                let inner = self.inner.clone();
                let (boundary_svc, pipeline_svc) = {
                    let active = inner.active_generations.lock().unwrap();
                    inner.root.cancel();
                    inner.subscriptions.close();
                    inner.dispatcher.stop.cancel();
                    inner.dispatcher.cancel_followers(None);
                    inner.dispatcher.budget.stop_admission();
                    for stage in active.values() {
                        stage.control.cancel_pending(inner.origin.elapsed());
                    }
                    (
                        inner.boundary_service.lock().unwrap().take(),
                        inner.pipeline_service.lock().unwrap().take(),
                    )
                };
                if let Some(ref svc) = boundary_svc {
                    svc.stop.cancel();
                    svc.tasks.close();
                }
                if let Some(ref svc) = pipeline_svc {
                    svc.stop.cancel();
                    svc.tasks.close();
                }
                let p_conns: Vec<Connection> = inner
                    .pipeline_conns
                    .lock()
                    .unwrap()
                    .drain()
                    .flat_map(|(_, v)| v.into_iter().map(|(_, c)| c))
                    .collect();
                for conn in p_conns {
                    conn.close(VarInt::from_u32(1), b"shutdown");
                }
                let org = inner.org_task.lock().unwrap().take();
                let persistent_org = inner
                    .persistent
                    .as_ref()
                    .and_then(|p| p.org_task.lock().unwrap().take());
                if let Some(p) = &inner.persistent {
                    p.admitting.store(false, Ordering::Release);
                    p.relay_admitting.store(false, Ordering::Release);
                    advance_gc_state(&p.gc_state, GC_SHUTTING_DOWN);
                    p.drain.cancel();
                }
                let relay_server = inner.relay_server.lock().unwrap().take();
                let (tx, rx) = watch::channel(None);
                tokio::spawn(async move {
                    if let Some(p) = &inner.persistent {
                        // ADR 010 §Shutdown steps 2–5 (P0-05, P0-06):
                        // Track closure confirmation for BOTH stores independently!
                        let mut errs: Vec<String> = Vec::new();
                        let driver_closed_ok = match persistent_org {
                            Some(h) => match h.await {
                                Ok(Ok(())) => true,
                                Ok(Err(e)) => {
                                    errs.push(format!("org driver: {e:#}"));
                                    false
                                }
                                Err(e) => {
                                    errs.push(format!("org driver join: {e}"));
                                    false
                                }
                            },
                            None => true,
                        };
                        // 2. Shut down Router (shuts down Docs, Gossip, and closes connections;
                        //    AcceptOnlyBlobsProtocol does NOT shut down FsStore yet!).
                        let (router_res, _, _, _, _) = tokio::join!(
                            inner.router.shutdown(),
                            inner.subscriptions.wait(),
                            inner.dispatcher.budget.close(),
                            async {
                                if let Some(svc) = boundary_svc {
                                    svc.tasks.wait().await;
                                }
                            },
                            async {
                                if let Some(svc) = pipeline_svc {
                                    svc.tasks.wait().await;
                                }
                            }
                        );
                        let router_closed_ok = match router_res {
                            Ok(()) => true,
                            Err(e) => {
                                errs.push(format!("router shutdown: {e}"));
                                false
                            }
                        };
                        // 3. Flush blob DB and perform ONE explicit FsStore::shutdown() AFTER Docs!
                        if let Err(e) = p.blobs.sync_db().await {
                            errs.push(format!("blobs sync_db: {e}"));
                        }
                        let blobs_closed_ok = match p.blobs.shutdown().await {
                            Ok(()) => true,
                            Err(e) => {
                                errs.push(format!("blobs shutdown: {e}"));
                                false
                            }
                        };
                        // Only advance to terminal `GC_STORE_CLOSED` when `blobs.shutdown()` confirmed!
                        if blobs_closed_ok {
                            advance_gc_state(&p.gc_state, GC_STORE_CLOSED);
                        }
                        // 4. Shut down embedded relay if active.
                        if let Some(srv) = relay_server
                            && let Err(e) = srv.shutdown().await
                        {
                            errs.push(format!("relay shutdown: {e}"));
                        }
                        // 5. Release DIR/LOCK last ONLY when BOTH Docs and FsStore closure confirmed!
                        if let Some(guard) = p.guard.lock().unwrap().take() {
                            if driver_closed_ok && router_closed_ok && blobs_closed_ok {
                                drop(guard);
                            } else {
                                guard.leak_lock_until_exit();
                            }
                        }
                        let outcome = if errs.is_empty() {
                            Ok(())
                        } else {
                            Err(errs.join("; "))
                        };
                        tx.send_replace(Some(outcome));
                        return;
                    }

                    let (router, _, _, _, _, worker) = tokio::join!(
                        inner.router.shutdown(),
                        inner.subscriptions.wait(),
                        inner.dispatcher.budget.close(),
                        async {
                            if let Some(svc) = boundary_svc {
                                svc.tasks.wait().await;
                            }
                        },
                        async {
                            if let Some(svc) = pipeline_svc {
                                svc.tasks.wait().await;
                            }
                        },
                        async {
                            if let Some(h) = org {
                                h.await?;
                            }
                            Ok::<_, tokio::task::JoinError>(())
                        }
                    );
                    let relay_res = match relay_server {
                        Some(srv) => srv.shutdown().await.map_err(|err| err.to_string()),
                        None => Ok(()),
                    };
                    let outcome = router
                        .map_err(|err| err.to_string())
                        .and_then(|_| worker.map_err(|err| err.to_string()))
                        .and(relay_res);
                    tx.send_replace(Some(outcome));
                });
                rx
            })
            .clone()
    }

    /// Cancels admission once. All callers wait for the same cleanup task and
    /// outcome, even if an earlier waiter was cancelled or exceeded its timeout.
    pub async fn shutdown(&self) -> Result<()> {
        let mut done = self.start_shutdown();
        let budget = if self.inner.persistent.is_some() {
            Duration::from_secs(15)
        } else {
            Duration::from_secs(5)
        };
        let outcome = timeout(budget, done.wait_for(Option::is_some))
            .await
            .context("network cleanup timed out")?
            .context("network cleanup task terminated")?
            .clone()
            .unwrap();
        outcome.map_err(anyhow::Error::msg)
    }

    /// Awaits durable completion of the shared shutdown task without returning early (P1.8).
    pub(crate) async fn wait_closed(&self) -> Result<()> {
        let mut done = self.start_shutdown();
        let outcome = done
            .wait_for(Option::is_some)
            .await
            .context("network cleanup task terminated")?
            .clone()
            .unwrap();
        outcome.map_err(anyhow::Error::msg)
    }
}

#[derive(Clone)]
struct DeferredBoundaryProtocol {
    weak_slot: Arc<OnceLock<std::sync::Weak<TransportInner>>>,
    service_slot: Arc<Mutex<Option<Arc<boundary::RegisteredBoundaryService>>>>,
    admission: Arc<boundary::BulkAdmission>,
    connections: Arc<Mutex<HashMap<PeerId, Vec<Connection>>>>,
    limits: BoundaryLimits,
}

impl std::fmt::Debug for DeferredBoundaryProtocol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BoundaryProtocol")
    }
}

impl ProtocolHandler for DeferredBoundaryProtocol {
    async fn accept(&self, c: Connection) -> Result<(), AcceptError> {
        let Some(weak) = self.weak_slot.get() else {
            return Ok(());
        };
        let proto = boundary::BoundaryProtocol {
            weak: weak.clone(),
            service_slot: self.service_slot.clone(),
            admission: self.admission.clone(),
            connections: self.connections.clone(),
            limits: self.limits,
        };
        proto.accept(c).await
    }
}

/// Generation-tracked registered `agora/pipeline/1` service state.
pub(super) struct RegisteredPipelineService {
    pub(super) id: u64,
    pub(super) config: pipeline::PipelineConfig,
    pub(super) owner: pipeline::LiveOwnerPort,
    pub(super) shared: Arc<Mutex<pipeline::PipelineSharedState>>,
    pub(super) report_tx: Option<mpsc::UnboundedSender<pipeline::AttemptReport>>,
    pub(super) stop: CancellationToken,
    pub(super) external_stop: CancellationToken,
    pub(super) tasks: TaskTracker,
    pub(super) _rate_guard: budget::PipelineRateRegistration,
}

/// RAII handle keeping an `agora/pipeline/1` service registered until explicitly closed or dropped.
pub(crate) struct PipelineService {
    id: u64,
    slot: Arc<Mutex<Option<Arc<RegisteredPipelineService>>>>,
    stop: CancellationToken,
    tasks: TaskTracker,
    ext_bridge: Option<JoinHandle<()>>,
}

/// Maximum simultaneous tracked pipeline QUIC connections across all peers (P1-28).
const MAX_PIPELINE_TRACKED_CONNS: usize = 32;

/// Generation-qualified connection registry guard removing the exact `(peer, conn_id)` entry
/// on exit and pruning empty peer keys (P1-28).
pub(crate) struct PipelineConnGuard {
    connections: PipelineConnMap,
    peer: PeerId,
    conn_id: u64,
}

impl Drop for PipelineConnGuard {
    fn drop(&mut self) {
        let mut map = self.connections.lock().unwrap();
        if let Some(list) = map.get_mut(&self.peer) {
            list.retain(|(id, _)| *id != self.conn_id);
            if list.is_empty() {
                map.remove(&self.peer);
            }
        }
    }
}

/// Outbound pipeline [`io::SendHalf`] wrapping [`IrohSend`] + [`PipelineConnGuard`] so connection
/// registration is always cleaned up on stream completion, reset, or drop (P1-28).
pub(crate) struct PipelineSend {
    inner: IrohSend,
    _conn_guard: Option<PipelineConnGuard>,
}

impl io::SendHalf for PipelineSend {
    async fn write(&mut self, buf: &[u8]) -> Result<usize> {
        self.inner.write(buf).await
    }

    async fn write_all(&mut self, buf: &[u8]) -> Result<()> {
        self.inner.write_all(buf).await
    }

    fn finish(&mut self) -> Result<()> {
        self.inner.finish()
    }

    async fn stopped(&mut self) -> Result<Option<u64>> {
        self.inner.stopped().await
    }

    fn reset(&mut self, code: u64) {
        self.inner.reset(code);
    }
}

impl PipelineService {
    /// Immediately stops accepting NEW inbound pipeline calls (`tasks.close()`) while KEEPING
    /// the registered service epoch live so already-admitted handlers pass commit authorization
    /// during drain, then retires the slot and cancels any stragglers after `drain_budget`!
    pub(crate) async fn drain_and_close(mut self, drain_budget: Duration) {
        {
            let _guard = self.slot.lock().unwrap();
            self.tasks.close();
        }
        if !drain_budget.is_zero() {
            let _ = timeout(drain_budget, self.tasks.wait()).await;
        }
        {
            let mut guard = self.slot.lock().unwrap();
            self.stop.cancel();
            if guard.as_ref().is_some_and(|s| s.id == self.id) {
                *guard = None;
            }
        }
        if let Some(h) = self.ext_bridge.take() {
            h.abort();
        }
        self.tasks.wait().await;
    }

    /// Stops accepting new pipeline streams, closes tracker atomically under slot lock (P1-29),
    /// cancels active handlers immediately, and waits for all tasks to exit.
    pub(crate) async fn close(mut self) {
        {
            let mut guard = self.slot.lock().unwrap();
            self.stop.cancel();
            if guard.as_ref().is_some_and(|s| s.id == self.id) {
                *guard = None;
            }
            self.tasks.close();
        }
        if let Some(h) = self.ext_bridge.take() {
            h.abort();
        }
        self.tasks.wait().await;
    }
}

impl Drop for PipelineService {
    fn drop(&mut self) {
        let mut guard = self.slot.lock().unwrap();
        self.stop.cancel();
        if guard.as_ref().is_some_and(|s| s.id == self.id) {
            *guard = None;
        }
        self.tasks.close();
        if let Some(h) = self.ext_bridge.take() {
            h.abort();
        }
    }
}

#[derive(Clone)]
struct DeferredPipelineProtocol {
    weak_slot: Arc<OnceLock<std::sync::Weak<TransportInner>>>,
    service_slot: Arc<Mutex<Option<Arc<RegisteredPipelineService>>>>,
    connections: PipelineConnMap,
    next_conn_id: Arc<AtomicU64>,
    opening_permits: Arc<tokio::sync::Semaphore>,
    guarded: bool,
}

impl std::fmt::Debug for DeferredPipelineProtocol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PipelineProtocol")
    }
}

impl ProtocolHandler for DeferredPipelineProtocol {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let Some(inner) = self.weak_slot.get().and_then(std::sync::Weak::upgrade) else {
            conn.close(VarInt::from_u32(PIPELINE_RESET_OVERLOADED), b"unready");
            return Ok(());
        };
        let remote = *conn.remote_id().as_bytes();
        if inner.root.is_cancelled() || inner.is_banned(&remote) {
            conn.close(VarInt::from_u32(PIPELINE_RESET_BANNED), b"banned");
            return Ok(());
        }
        // P1-29: Acquire service clone AND tracker enrollment token atomically under `service_slot`!
        let (svc, tracker_token) = {
            let guard = self.service_slot.lock().unwrap();
            let Some(svc) = guard.clone() else {
                conn.close(VarInt::from_u32(PIPELINE_RESET_OVERLOADED), b"disabled");
                return Ok(());
            };
            if svc.stop.is_cancelled() || svc.tasks.is_closed() {
                conn.close(VarInt::from_u32(PIPELINE_RESET_OVERLOADED), b"closing");
                return Ok(());
            }
            if svc.config.guarded != self.guarded {
                conn.close(
                    VarInt::from_u32(PIPELINE_RESET_OVERLOADED),
                    b"alpn-mismatch",
                );
                return Ok(());
            }
            let tok = svc.tasks.token();
            (svc, tok)
        };
        let Ok(open_permit) = self.opening_permits.clone().try_acquire_owned() else {
            conn.close(VarInt::from_u32(PIPELINE_RESET_OVERLOADED), b"busy");
            return Ok(());
        };
        // P1-31: Acquire pipeline scratch pair BEFORE accepting the bidirectional stream!
        let Ok(Some(scratch_pair)) = inner.dispatcher.budget.try_reserve_pipeline_pair() else {
            conn.close(VarInt::from_u32(PIPELINE_RESET_OVERLOADED), b"budget_full");
            return Ok(());
        };
        let conn_guard = {
            let mut conns = self.connections.lock().unwrap();
            let total: usize = conns.values().map(Vec::len).sum();
            if inner.is_banned(&remote) || svc.stop.is_cancelled() {
                conn.close(VarInt::from_u32(PIPELINE_RESET_BANNED), b"banned");
                return Ok(());
            }
            if total >= MAX_PIPELINE_TRACKED_CONNS {
                conn.close(VarInt::from_u32(PIPELINE_RESET_OVERLOADED), b"conn_cap");
                return Ok(());
            }
            let cid = self.next_conn_id.fetch_add(1, Ordering::Relaxed);
            conns.entry(remote).or_default().push((cid, conn.clone()));
            PipelineConnGuard {
                connections: self.connections.clone(),
                peer: remote,
                conn_id: cid,
            }
        };
        let net = IrohPipelineNet { inner };
        let stop = svc.stop.child_token();
        // P1-26: Capture the single absolute acceptance start time BEFORE awaiting `accept_bi()`!
        let accept_time = tokio::time::Instant::now();
        let open_deadline = accept_time + Duration::from_secs(3).min(svc.config.timeout);
        tokio::spawn(async move {
            let _tracker = tracker_token;
            let _permit = open_permit;
            let _conn_guard = conn_guard;
            let accept_res = tokio::select! {
                biased;
                _ = stop.cancelled() => return,
                r = tokio::time::timeout_at(open_deadline, conn.accept_bi()) => r,
            };
            let Ok(Ok((tx, rx))) = accept_res else {
                return;
            };
            let res = pipeline::serve_edge(
                &net,
                &svc.config,
                &svc.owner,
                &svc.shared,
                remote,
                PipelineSend {
                    inner: IrohSend(tx),
                    _conn_guard: None,
                },
                IrohRecv(rx),
                Some(scratch_pair),
                Some(accept_time),
                stop,
            )
            .await;
            match res {
                Ok(report) => {
                    if let Some(rtx) = &svc.report_tx {
                        let _ = rtx.send(report);
                    }
                }
                Err(pipeline::ServeEdgeError::Uncertain(report)) => {
                    if let Some(rtx) = &svc.report_tx {
                        let _ = rtx.send(*report);
                    }
                }
                Err(pipeline::ServeEdgeError::GuardRejected { .. })
                | Err(pipeline::ServeEdgeError::Aborted(_)) => {}
            }
        });
        Ok(())
    }
}

/// Endpoint-scoped `PipelineNet` adapter over real Iroh QUIC (`PIPELINE_ALPN`).
#[derive(Clone)]
pub(crate) struct IrohPipelineNet {
    inner: Arc<TransportInner>,
}

impl StreamTransport for IrohPipelineNet {
    type Send = PipelineSend;
    type Recv = IrohRecv;

    fn peer_id(&self) -> PeerId {
        *self.inner.router.endpoint().id().as_bytes()
    }

    async fn open_bi(&self, peer: PeerId) -> Result<(PipelineSend, IrohRecv)> {
        let fact = self
            .pipeline_fact(peer)
            .ok_or_else(|| anyhow::anyhow!("missing pipeline directory fact for peer"))?;
        let pin = self
            .acquire_pin(peer)
            .ok_or_else(|| anyhow::anyhow!("peer not online in pipeline directory"))?;
        let res = self.open_pinned(&pin, &fact.record.address).await;
        self.release_pin(peer);
        res
    }
}

impl Organization for IrohPipelineNet {
    fn is_banned(&self, peer: &PeerId) -> bool {
        self.inner.is_banned(peer)
    }

    fn accuse(&self, acc: Accusation) {
        Transport {
            inner: self.inner.clone(),
        }
        .accuse(acc);
    }

    fn record_work_receipt(&self, receipt: WorkReceipt) {
        Transport {
            inner: self.inner.clone(),
        }
        .record_work_receipt(receipt);
    }

    fn attest_work_receipt(&self, attestation: ReceiptAttestation) {
        Transport {
            inner: self.inner.clone(),
        }
        .attest_work_receipt(attestation);
    }
}

impl PipelineOrg for IrohPipelineNet {
    type RouteWatch = watch::Receiver<u64>;

    fn route_watch(&self) -> Self::RouteWatch {
        self.inner.route_tx.subscribe()
    }

    fn routes(&self, run_id: RunId, stage_id: StageId) -> Vec<PipelineFact> {
        let org = self.inner.org.lock().unwrap();
        let now_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        let now_mono = self
            .inner
            .origin
            .elapsed()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        org.pipelines
            .all()
            .filter(|f| {
                f.record.run_id == run_id
                    && f.record.can_serve_stage(stage_id)
                    && !org.bans.is_banned(&f.record.peer)
                    && org.is_pipeline_live_eligible(&f.record.peer)
                    && org
                        .pipelines
                        .is_fresh_at(&f.record.peer, now_unix, Some(now_mono))
            })
            .cloned()
            .collect()
    }

    fn pipeline_fact(&self, peer: PeerId) -> Option<PipelineFact> {
        self.inner.org.lock().unwrap().pipelines.get(&peer).cloned()
    }

    fn is_eligible(&self, peer: PeerId) -> bool {
        let now_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        let now_mono = self
            .inner
            .origin
            .elapsed()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        let org = self.inner.org.lock().unwrap();
        !org.bans.is_banned(&peer)
            && org.is_pipeline_live_eligible(&peer)
            && org
                .pipelines
                .is_eligible_at(&peer, now_unix, Some(now_mono))
    }

    fn acquire_pin(&self, peer: PeerId) -> Option<RoutePin> {
        let mut org = self.inner.org.lock().unwrap();
        if org.bans.is_banned(&peer) || !org.is_pipeline_live_eligible(&peer) {
            return None;
        }
        org.pipelines.acquire_pin(peer)
    }

    fn acquire_pin_eligible(
        &self,
        peer: PeerId,
        run_id: RunId,
        pipeline_digest: Digest,
        stage_count: u16,
        limits: RoundLimits,
    ) -> Option<(RoutePin, PipelineFact)> {
        let now_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        let now_mono = self
            .inner
            .origin
            .elapsed()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        let mut org = self.inner.org.lock().unwrap();
        if org.bans.is_banned(&peer) || !org.is_pipeline_live_eligible(&peer) {
            return None;
        }
        org.pipelines.acquire_pin_eligible(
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
        self.inner.org.lock().unwrap().pipelines.release_pin(peer);
    }

    async fn publish_pipeline(&self, row: PipelineRecordV1) -> Result<DocOrder> {
        Transport {
            inner: self.inner.clone(),
        }
        .publish_pipeline(row)
        .await
    }
}

impl PipelineNet for IrohPipelineNet {
    fn now(&self) -> Duration {
        self.inner.origin.elapsed()
    }

    fn now_unix_us(&self) -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64
    }

    fn budget(&self) -> &budget::ByteBudget {
        &self.inner.dispatcher.budget
    }

    fn incarnation(&self) -> u64 {
        self.inner.incarnation
    }

    fn next_edge_seq(&self) -> Result<u64> {
        let mut cur = self.inner.next_edge_seq.load(Ordering::Relaxed);
        loop {
            ensure!(cur > 0 && cur < u64::MAX, "edge sequence exhausted");
            match self.inner.next_edge_seq.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(cur),
                Err(actual) => cur = actual,
            }
        }
    }

    fn sign_intent(&self, intent_hash: Digest) -> Result<[[u8; 32]; 2]> {
        let sig = self.inner.router.endpoint().secret_key().sign(&intent_hash);
        Ok(split_signature(sig.to_bytes()))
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
        sign_open(&self.inner.invite.key, body)
    }

    fn check_open_version(
        &self,
        remote: PeerId,
        open: &PipelineControl,
        version: u8,
    ) -> Result<Digest> {
        verify_open_proof_version(
            &self.inner.invite.key,
            remote,
            self.peer_id(),
            open,
            version,
        )
    }

    fn check_pin(&self, pin: &RoutePin) -> bool {
        let org = self.inner.org.lock().unwrap();
        org.pipelines.pin_authorized(pin, |p| org.bans.is_banned(p))
    }

    fn register_pin_cancel(
        &self,
        peer: PeerId,
        cancel: AttemptCancel,
        wake: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> u64 {
        let id = self
            .inner
            .next_pin_cancel_id
            .fetch_add(1, Ordering::Relaxed);
        self.inner
            .pipeline_pin_cancels
            .lock()
            .unwrap()
            .entry(peer)
            .or_default()
            .push((id, cancel, wake));
        id
    }

    fn unregister_pin_cancel(&self, peer: PeerId, reg_id: u64) {
        let mut map = self.inner.pipeline_pin_cancels.lock().unwrap();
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
        // P0-4: Locate the EXACT pinned stage generation's mutation fence (`commit_lock`) first
        // without holding `active_generations` across lock acquisition (matching
        // `StageSession::invalidate` and `AllReduceOutput::apply` lock ordering:
        // `commit_lock` -> `active_generations` -> `pipeline_service` -> `org` -> `cancel.permit`).
        let commit_lock = if let Some((run_id, stage_id, expected_gen)) = active_stage {
            let gens = self.inner.active_generations.lock().unwrap();
            let entry = gens
                .get(&(run_id, stage_id))
                .filter(|s| s.generation == expected_gen)
                .ok_or_else(|| {
                    anyhow::anyhow!("hosted stage generation retired or replaced at commit permit")
                })?;
            ensure!(
                !entry.cancel.is_cancelled(),
                "hosted stage generation cancelled at commit permit"
            );
            Some(entry.commit_lock.clone())
        } else {
            None
        };
        let _commit_guard = commit_lock.as_ref().map(|l| l.lock().unwrap());

        {
            let gens = self.inner.active_generations.lock().unwrap();
            let svc_guard = self.inner.pipeline_service.lock().unwrap();
            let org = self.inner.org.lock().unwrap();
            ensure!(
                !stop.is_cancelled() && !self.inner.root.is_cancelled(),
                "cancelled at commit permit"
            );
            let eff_deadline = writer_deadline.map_or(deadline, |wd| deadline.min(wd));
            ensure!(
                Instant::now() < eff_deadline,
                "attempt or writer-grace deadline expired at commit permit"
            );
            if let Some((run_id, stage_id, expected_gen)) = active_stage {
                ensure!(
                    gens.get(&(run_id, stage_id))
                        .is_some_and(|s| s.generation == expected_gen && !s.cancel.is_cancelled()),
                    "hosted stage generation retired, replaced, or cancelled at commit permit"
                );
            }
            if let Some(ep) = service_epoch {
                ensure!(
                    svc_guard.as_ref().is_some_and(|s| s.id == ep
                        && !s.stop.is_cancelled()
                        && !s.external_stop.is_cancelled()),
                    "pipeline service withdrawn, stopped, or epoch changed at commit permit"
                );
            }
            for pin in pins {
                ensure!(
                    org.pipelines.pin_authorized(pin, |p| org.bans.is_banned(p)),
                    "pinned route invalidated or banned at commit permit"
                );
            }
            if commit_now {
                cancel.try_issue_commit_permit()?;
            } else {
                cancel.ensure_pending()?;
            }
        }
        // Global transport locks are now released while `_commit_guard` STILL fences
        // `StageSession::invalidate()` across irreversible `AdamW::step() + record_step`!
        on_authorized()
    }

    fn open_pinned_with_alpn<'a>(
        &'a self,
        pin: &'a RoutePin,
        address: &'a [u8],
        alpn: &'static [u8],
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<(PipelineSend, IrohRecv)>> + Send + 'a>,
    > {
        Box::pin(async move {
            ensure!(
                !self.inner.root.is_cancelled() && self.check_pin(pin),
                "route pin invalid or transport stopped"
            );
            let text = std::str::from_utf8(address)?;
            let ticket: iroh_tickets::endpoint::EndpointTicket = text.parse()?;
            let addr = ticket.endpoint_addr().clone();
            ensure!(
                *addr.id.as_bytes() == pin.peer,
                "pipeline ticket peer mismatch"
            );
            Invite {
                key: [0; 32],
                seeds: vec![addr.clone()],
            }
            .validate_scope(self.inner.internet)?;
            // P1-28/31: Acquire one of the 2 outbound dial permits BEFORE initiating QUIC connect!
            let _dial_permit = self
                .inner
                .outbound_dial_permits
                .clone()
                .acquire_owned()
                .await
                .map_err(|_| anyhow::anyhow!("outbound pipeline dial semaphore closed"))?;
            ensure!(
                !self.inner.root.is_cancelled() && self.check_pin(pin),
                "route pin invalidated while awaiting dial permit"
            );
            let conn = self.inner.router.endpoint().connect(addr, alpn).await?;
            let conn_guard = {
                let mut conns = self.inner.pipeline_conns.lock().unwrap();
                let total: usize = conns.values().map(Vec::len).sum();
                if self.inner.root.is_cancelled() || !self.check_pin(pin) {
                    conn.close(VarInt::from_u32(PIPELINE_RESET_BANNED), b"ineligible");
                    anyhow::bail!("route invalidated during pipeline connect");
                }
                if total >= MAX_PIPELINE_TRACKED_CONNS {
                    conn.close(VarInt::from_u32(PIPELINE_RESET_OVERLOADED), b"conn_cap");
                    anyhow::bail!("outbound pipeline connection cap reached");
                }
                let cid = self
                    .inner
                    .next_pipeline_conn_id
                    .fetch_add(1, Ordering::Relaxed);
                conns.entry(pin.peer).or_default().push((cid, conn.clone()));
                PipelineConnGuard {
                    connections: self.inner.pipeline_conns.clone(),
                    peer: pin.peer,
                    conn_id: cid,
                }
            };
            let (tx, rx) = conn.open_bi().await?;
            Ok((
                PipelineSend {
                    inner: IrohSend(tx),
                    _conn_guard: Some(conn_guard),
                },
                IrohRecv(rx),
            ))
        })
    }
}

/// Endpoint-scoped `BoundaryNet` adapter over Iroh QUIC (`BOUNDARY_ALPN`).
#[derive(Clone)]
pub(super) struct IrohBoundaryNet {
    inner: Arc<TransportInner>,
    admission: Arc<boundary::BulkAdmission>,
    limits: BoundaryLimits,
    stop: CancellationToken,
    target_addr: Option<EndpointAddr>,
}

impl IrohBoundaryNet {
    pub(super) fn new(
        inner: Arc<TransportInner>,
        admission: Arc<boundary::BulkAdmission>,
        limits: BoundaryLimits,
    ) -> Self {
        let stop = inner.root.clone();
        Self {
            inner,
            admission,
            limits,
            stop,
            target_addr: None,
        }
    }

    pub(super) fn set_stop(&mut self, stop: CancellationToken) {
        self.stop = stop;
    }

    fn set_target_addr(&mut self, addr: EndpointAddr) {
        self.target_addr = Some(addr);
    }
}

impl StreamTransport for IrohBoundaryNet {
    type Send = IrohSend;
    type Recv = IrohRecv;

    fn peer_id(&self) -> PeerId {
        *self.inner.router.endpoint().id().as_bytes()
    }

    async fn open_bi(&self, peer: PeerId) -> Result<(IrohSend, IrohRecv)> {
        ensure!(
            !self.stop.is_cancelled()
                && !self.inner.root.is_cancelled()
                && !self.inner.is_banned(&peer),
            "transport stopped or peer banned"
        );
        let addr = if let Some(addr) = self
            .target_addr
            .as_ref()
            .filter(|a| *a.id.as_bytes() == peer)
        {
            addr.clone()
        } else {
            let fact = self
                .observer(peer)
                .ok_or_else(|| anyhow::anyhow!("missing observer address for boundary dial"))?;
            org_doc::validate_observer_ticket(&fact.record, self.inner.internet)?
                .ok_or_else(|| anyhow::anyhow!("observer not serving"))?
        };
        let conn = self
            .inner
            .router
            .endpoint()
            .connect(addr, BOUNDARY_ALPN)
            .await?;
        // Register outbound boundary connection so `enforce_ban` terminates it immediately (P0.3).
        {
            let mut conns = self.inner.boundary_conns.lock().unwrap();
            if self.stop.is_cancelled()
                || self.inner.root.is_cancelled()
                || self.inner.is_banned(&peer)
            {
                conn.close(ERR_BANNED, b"ineligible");
                anyhow::bail!("transport stopped or peer banned during boundary connect");
            }
            let list = conns.entry(peer).or_default();
            list.retain(|existing| existing.close_reason().is_none());
            list.push(conn.clone());
        }
        let (tx, rx) = conn.open_bi().await?;
        Ok((IrohSend(tx), IrohRecv(rx)))
    }
}

impl Organization for IrohBoundaryNet {
    fn is_banned(&self, peer: &PeerId) -> bool {
        self.inner.is_banned(peer)
    }

    fn accuse(&self, acc: Accusation) {
        Transport {
            inner: self.inner.clone(),
        }
        .accuse(acc);
    }

    fn record_work_receipt(&self, receipt: WorkReceipt) {
        Transport {
            inner: self.inner.clone(),
        }
        .record_work_receipt(receipt);
    }

    fn attest_work_receipt(&self, attestation: ReceiptAttestation) {
        Transport {
            inner: self.inner.clone(),
        }
        .attest_work_receipt(attestation);
    }
}

impl ObserverOrg for IrohBoundaryNet {
    type DirWatch = watch::Receiver<u64>;

    fn directory_watch(&self) -> Self::DirWatch {
        self.inner.dir_tx.subscribe()
    }

    fn observer(&self, peer: PeerId) -> Option<ObserverFact> {
        self.inner.org.lock().unwrap().observers.get(&peer).cloned()
    }

    async fn publish_observer(&self, row: ObserverRecordV1) -> Result<DocOrder> {
        Transport {
            inner: self.inner.clone(),
        }
        .publish_observer(row)
        .await
    }
}

impl boundary::BoundaryNet for IrohBoundaryNet {
    fn boundary_limits(&self) -> &BoundaryLimits {
        &self.limits
    }

    fn boundary_stop(&self) -> CancellationToken {
        self.stop.clone()
    }

    fn ban_watch(&self) -> watch::Receiver<BTreeSet<PeerId>> {
        self.inner.bans_tx.subscribe()
    }

    fn budget(&self) -> &budget::ByteBudget {
        &self.inner.dispatcher.budget
    }

    fn bulk_admission(&self) -> &Arc<boundary::BulkAdmission> {
        &self.admission
    }

    fn make_request(&self, body: RequestBody) -> Result<BoundaryRequest> {
        sign_request(&self.inner.invite.key, body)
    }

    fn verify_request(&self, remote: PeerId, req: &BoundaryRequest) -> Result<Digest> {
        verify_request_proof(&self.inner.invite.key, remote, self.peer_id(), req)
    }
}

/// A live stage subscription with generation-fenced progress and matchmaking.
pub struct StageSession {
    transport: Transport,
    stage: StageKey,
    generation: u64,
    table_rx: watch::Receiver<ProgressTable<EndpointAddr>>,
    rev_rx: watch::Receiver<u64>,
    health_rx: watch::Receiver<StageHealth>,
    control: StageControl,
    sentinel: Arc<Mutex<SentinelGate>>,
    task: Option<JoinHandle<Result<()>>>,
    cancel: CancellationToken,
}

impl Drop for StageSession {
    fn drop(&mut self) {
        self.invalidate();
        if let Some(h) = self.task.take() {
            h.abort();
        }
        let inner = &self.transport.inner;
        let mut active = inner.active_generations.lock().unwrap();
        let p = self.control.progress();
        let (highest_accepted, _) = self.control.watermarks();
        let mut hist = inner.history.lock().unwrap();
        let h = hist.entry(self.stage).or_default();
        h.1 = h.1.max(p.stage_round);
        h.2 = h.2.max(p.closed_round);
        h.3 = h.3.max(highest_accepted);
        drop(hist);
        let ids = inner
            .routes
            .lock()
            .unwrap()
            .keys()
            .filter_map(|(stage, id)| (*stage == self.stage).then_some(*id))
            .collect::<Vec<_>>();
        for id in ids {
            inner.address(self.stage, id, None);
        }
        if active.get(&self.stage).map(|s| s.generation) == Some(self.generation) {
            active.remove(&self.stage);
        }
    }
}

impl StageSession {
    /// Reusable private bootstrap ticket, never printed by local workers.
    pub fn invite(&self) -> String {
        self.transport.inner.invite.ticket(
            self.transport.address(),
            &self.table_rx.borrow(),
            self.transport.elapsed(),
        )
    }

    /// Authenticated endpoint ID.
    pub fn peer_id(&self) -> PeerId {
        self.transport.peer_id()
    }

    /// Pipeline stage identifier (`0..stage_count`).
    pub fn stage_id(&self) -> u16 {
        self.stage.1
    }

    /// Independent publisher held by the model owner.
    pub fn control(&self) -> StageControl {
        self.control.clone()
    }

    /// Current subscription health state.
    pub fn health(&self) -> StageHealth {
        if self.cancel.is_cancelled() {
            return StageHealth::Closed;
        }
        *self.health_rx.borrow()
    }

    /// Discovery failed or is being restarted.
    pub fn degraded(&self) -> bool {
        matches!(
            self.health(),
            StageHealth::Retrying | StageHealth::Failed | StageHealth::Closed
        ) || self.task.as_ref().is_none_or(|t| t.is_finished())
    }

    /// Waits until the gossip topic subscription reaches [`StageHealth::Live`] or fails.
    pub async fn wait_ready(&self, wait: Duration) -> Result<()> {
        let mut rx = self.health_rx.clone();
        timeout(wait, async {
            loop {
                let state = *rx.borrow_and_update();
                match state {
                    StageHealth::Live => return Ok(()),
                    StageHealth::Failed | StageHealth::Closed => {
                        anyhow::bail!("stage {} failed during startup ({state:?})", self.stage.1)
                    }
                    StageHealth::Starting | StageHealth::Retrying => {
                        if rx.changed().await.is_err() {
                            anyhow::bail!("stage {} health channel closed", self.stage.1);
                        }
                    }
                }
            }
        })
        .await
        .with_context(|| format!("stage {} subscription timed out", self.stage.1))?
    }

    /// Clones a watch firing on every membership, health, or ban update.
    pub fn subscribe_changes(&self) -> watch::Receiver<u64> {
        self.rev_rx.clone()
    }

    /// Current live, eligible, non-banned remote identities and totals.
    pub fn remotes(&self) -> Remotes {
        if self.health() != StageHealth::Live {
            return Remotes::default();
        }
        Remotes::from_table(&self.table_rx.borrow(), self.transport.elapsed(), |p| {
            self.transport.is_banned(p)
        })
    }

    /// Number of eligible remote trainers.
    pub fn live_remote_trainers(&self) -> usize {
        self.remotes().ids.len()
    }

    /// Returns the monotonically increasing local generation identifier for this subscription.
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// Waits for a discovery, health, or ban update without locking progress.
    pub async fn changed(&self) {
        let mut rev = self.rev_rx.clone();
        rev.mark_unchanged();
        if rev.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
    }

    /// Bounded, best-effort discovery.
    pub async fn wait_for_peers(&self, min: usize, wait: Duration) -> usize {
        let _ = timeout(wait, async {
            let mut rev = self.rev_rx.clone();
            loop {
                rev.mark_unchanged();
                if self.live_remote_trainers() >= min || self.degraded() {
                    break;
                }
                if rev.changed().await.is_err() {
                    break;
                }
            }
        })
        .await;
        self.live_remote_trainers()
    }

    /// Returns a due successor, bypassing singleton and stale triggers.
    pub fn due(&self, threshold: u64, interval: Duration, drain: bool) -> Result<Option<u64>> {
        if self.health() != StageHealth::Live {
            return Ok(None);
        }
        let remote = self.remotes();
        self.control.change(|s| {
            s.should_seek_round(self.transport.elapsed(), remote, threshold, interval, drain)
        })
    }

    /// Elects an eligible leader and reserves reducer routes before freezing any tokens.
    pub async fn matchmake(
        &self,
        round: u64,
        layout: [u8; 32],
        codec: WireCodec,
        partition_elems: usize,
        limits: RoundLimits,
    ) -> Result<Option<GroupOffer>> {
        let p = self.control.progress();
        let remotes = self.remotes();
        let has_partner = match p.mode {
            AveragingMode::Normal => !remotes.ids.is_empty() || !remotes.observers.is_empty(),
            AveragingMode::Client => !remotes.ids.is_empty(),
            AveragingMode::Observer => remotes.seeks.iter().any(|(_, r)| *r == round),
        };
        if !has_partner || p.ghost {
            return Ok(None);
        }
        let req = JoinGroupReq {
            run_id: self.stage.0,
            stage_id: self.stage.1,
            round,
            peer_id: self.peer_id(),
            bandwidth_mbps: p.bandwidth_mbps,
            mode: p.mode,
            layout_fingerprint: layout,
            codec,
            partition_elems: partition_elems as u64,
            limits,
        };
        req.validate()?;
        let mut route = self.transport.inner.dispatcher.match_route(&req)?;
        self.control.seeking(round)?;
        let t_clock = self.transport.clone();
        let guard = SeekingGuard::new(
            self.control.clone(),
            Arc::new(move || t_clock.elapsed()),
            None,
        );
        let net = self.peer_net();
        let election = tokio::select! {
            biased;
            _ = self.cancel.cancelled() => return Ok(None),
            result = streams::elect(&net, req, &mut route) => result?
        };
        let Some(reservation) = election else {
            return Ok(None);
        };
        Ok(Some(GroupOffer {
            guard,
            reservation,
            net,
            stage: self.stage,
            generation: self.generation,
            mode: p.mode,
            sentinel: self.sentinel.clone(),
            cancel: self.cancel.child_token(),
        }))
    }

    fn peer_net(&self) -> IrohNet {
        IrohNet {
            cancel: self.cancel.clone(),
            transport: self.transport.clone(),
            table_rx: self.table_rx.clone(),
            rev_rx: self.rev_rx.clone(),
            health_rx: self.health_rx.clone(),
            control: self.control.clone(),
        }
    }

    /// Serialize invalidation with token freeze and per-stage model application (P1.5).
    fn invalidate(&self) {
        let inner = &self.transport.inner;
        let commit_lock = {
            let active = inner.active_generations.lock().unwrap();
            self.cancel.cancel();
            inner.dispatcher.cancel_followers(Some(self.stage));
            active
                .get(&self.stage)
                .filter(|s| s.generation == self.generation)
                .map(|s| s.commit_lock.clone())
        };
        if let Some(lock) = commit_lock {
            let _guard = lock.lock().unwrap();
        }
        self.control.cancel_pending(inner.origin.elapsed());
    }

    /// Stops this subscription without closing unrelated stages.
    pub async fn close(mut self) -> Result<()> {
        self.invalidate();
        if let Some(task) = self.task.take() {
            task.await??;
        }
        Ok(())
    }
}

#[derive(Clone)]
struct IrohNet {
    cancel: CancellationToken,
    transport: Transport,
    table_rx: watch::Receiver<ProgressTable<EndpointAddr>>,
    rev_rx: watch::Receiver<u64>,
    health_rx: watch::Receiver<StageHealth>,
    control: StageControl,
}

impl StreamTransport for IrohNet {
    type Send = IrohSend;
    type Recv = IrohRecv;

    fn peer_id(&self) -> PeerId {
        self.transport.peer_id()
    }

    async fn open_bi(&self, id: PeerId) -> Result<(IrohSend, IrohRecv)> {
        let inner = &self.transport.inner;
        ensure!(
            self.is_active() && !inner.is_banned(&id),
            "stage closed or peer banned"
        );
        let cached = inner
            .outbound_conns
            .lock()
            .unwrap()
            .get(&id)
            .filter(|c| c.close_reason().is_none())
            .cloned();
        let conn = if let Some(c) = cached {
            c
        } else {
            // Single-flight per-peer dial lock so concurrent stages reuse one QUIC connection (P1.6).
            let dial_lock = {
                let mut map = inner.dialing.lock().unwrap();
                if map.len() >= 512 {
                    map.retain(|_, v| Arc::strong_count(v) > 1);
                }
                map.entry(id)
                    .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
                    .clone()
            };
            let _dial_guard = dial_lock.lock().await;
            if let Some(existing) = inner
                .outbound_conns
                .lock()
                .unwrap()
                .get(&id)
                .filter(|c| c.close_reason().is_none())
                .cloned()
            {
                existing
            } else {
                let mut table = self.table_rx.clone();
                let eid = EndpointId::from_bytes(&id).ok();
                let target = loop {
                    ensure!(
                        self.is_active() && !inner.is_banned(&id),
                        "stage closed or peer banned"
                    );
                    // Resolve deterministically: current stage -> sibling stage routes -> seeds (P1.6).
                    if let Some(a) = table
                        .borrow_and_update()
                        .address(self.transport.elapsed(), &id)
                        .cloned()
                    {
                        break a;
                    }
                    if let Some(eid) = eid {
                        if let Some(a) = inner
                            .routes
                            .lock()
                            .unwrap()
                            .iter()
                            .filter(|((_, pid), _)| *pid == eid)
                            .min_by_key(|((sk, _), _)| *sk)
                            .map(|(_, a)| a.clone())
                        {
                            break a;
                        }
                        if let Some(a) = inner.seeds.lock().unwrap().get(&eid).cloned() {
                            break a;
                        }
                    }
                    table.changed().await?;
                };
                let conn = inner.router.endpoint().connect(target, SPARTA_ALPN).await?;
                let mut conns = inner.outbound_conns.lock().unwrap();
                if !self.is_active() || inner.is_banned(&id) {
                    conn.close(ERR_BANNED, b"ineligible");
                    anyhow::bail!("stage closed or peer banned during connect");
                }
                conns.retain(|_, c| c.close_reason().is_none());
                if let Some(existing) = conns.get(&id) {
                    if conn.stable_id() != existing.stable_id() {
                        conn.close(VarInt::from_u32(0), b"redundant");
                    }
                    existing.clone()
                } else {
                    if conns.len() >= 256 {
                        conn.close(VarInt::from_u32(1), b"at capacity");
                        anyhow::bail!("outbound connection limit");
                    }
                    conns.insert(id, conn.clone());
                    conn
                }
            }
        };
        let (tx, rx) = conn.open_bi().await?;
        ensure!(
            self.is_active() && !inner.is_banned(&id),
            "stream invalidated"
        );
        Ok((IrohSend(tx), IrohRecv(rx)))
    }
}

impl Membership for IrohNet {
    type Watch = watch::Receiver<u64>;

    fn local_mode(&self) -> AveragingMode {
        self.control.progress().mode
    }

    fn remotes(&self) -> Remotes {
        if !self.is_active() || *self.health_rx.borrow() != StageHealth::Live {
            return Remotes::default();
        }
        Remotes::from_table(&self.table_rx.borrow(), self.transport.elapsed(), |p| {
            self.transport.is_banned(p)
        })
    }

    fn membership_watch(&self) -> Self::Watch {
        self.rev_rx.clone()
    }

    fn local_cohort(&self, round: u64) -> Option<BTreeSet<PeerId>> {
        if round == 1 && self.transport.inner.invite.seeds.is_empty() {
            let seed_ids: Vec<PeerId> = self
                .transport
                .inner
                .seeds
                .lock()
                .unwrap()
                .keys()
                .map(|id| *id.as_bytes())
                .collect();
            let live = self.remotes().ids;
            (!seed_ids.is_empty()
                && seed_ids.len() == live.len()
                && seed_ids.iter().all(|id| live.contains(id)))
            .then_some(live)
        } else {
            None
        }
    }
}

impl CpuExecutor for IrohNet {
    async fn run_cpu<T: Send + 'static>(
        &self,
        job: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<T> {
        self.transport.inner.dispatcher.budget.cpu(job).await
    }
}

impl Organization for IrohNet {
    fn is_banned(&self, peer: &PeerId) -> bool {
        self.transport.is_banned(peer)
    }

    fn accuse(&self, acc: Accusation) {
        if self.is_active() {
            self.transport.accuse(acc);
        }
    }

    fn record_work_receipt(&self, receipt: WorkReceipt) {
        if self.is_active() {
            self.transport.record_work_receipt(receipt);
        }
    }

    fn attest_work_receipt(&self, attestation: ReceiptAttestation) {
        if self.is_active() {
            self.transport.attest_work_receipt(attestation);
        }
    }
}

impl QuarantineOrg for IrohNet {
    type QuarantineWatch = watch::Receiver<u64>;

    fn quarantine_watch(&self) -> Self::QuarantineWatch {
        self.transport.quarantine_watch()
    }

    fn publish_quarantine_vote(&self, vote: QuarantineVote) -> Result<()> {
        if !self.is_active() {
            return Ok(());
        }
        let _ = self.transport.publish_quarantine_vote(vote)?;
        Ok(())
    }

    fn quarantine_snapshot(
        &self,
        corpus: CorpusId,
        quorum: usize,
        limit: usize,
    ) -> Vec<DocumentCoordinate> {
        self.transport.quarantine_snapshot(corpus, quorum, limit)
    }
}

impl PeerNet for IrohNet {
    fn next_group_id(&self) -> GroupId {
        iroh::SecretKey::generate().to_bytes()[..16]
            .try_into()
            .expect("16-byte group id")
    }
}

impl SpartaNet for IrohNet {
    #[cfg(feature = "test-hooks")]
    const BLOCKING_CPU: bool = true;

    fn is_active(&self) -> bool {
        !self.cancel.is_cancelled()
    }

    fn dispatcher(&self) -> &Arc<SpartaDispatcher<IrohSend, IrohRecv>> {
        &self.transport.inner.dispatcher
    }
}

/// Single-use, validated offer with a reserved route. Dropping it releases the seek.
pub struct GroupOffer {
    guard: SeekingGuard,
    reservation: Reservation<IrohSend, IrohRecv>,
    net: IrohNet,
    stage: StageKey,
    generation: u64,
    mode: AveragingMode,
    sentinel: Arc<Mutex<SentinelGate>>,
    cancel: CancellationToken,
}

impl GroupOffer {
    /// The immutable plan.
    pub fn group(&self) -> &GroupInfo {
        &self.reservation.group
    }

    /// Local averaging mode of this peer for this offer.
    pub fn mode(&self) -> AveragingMode {
        self.mode
    }

    /// Freezes tokens and captures the selected values at a single owner boundary.
    pub fn accept(mut self, sparta: &mut Sparta) -> Result<(AcceptedRound, Arc<Snapshot>)> {
        let key = self.group().key();
        let inner = &self.net.transport.inner;
        let control = self.guard.control().clone();
        let weight = {
            let active = inner.active_generations.lock().unwrap();
            if self.cancel.is_cancelled()
                || Instant::now() >= self.reservation.clock.deadline
                || active.get(&self.stage).map(|s| s.generation) != Some(self.generation)
                || self
                    .group()
                    .ordered_peers
                    .iter()
                    .any(|(p, _)| inner.is_banned(p))
            {
                return Err(OfferStaleError("expired, banned or stale stage offer".into()).into());
            }
            let weight = control.change(|s| s.accept(key))?;
            inner.record_accepted_round(self.stage, key.round);
            weight
        };
        if self.mode == AveragingMode::Observer {
            ensure!(weight == 0, "observer accepted nonzero weight");
        }
        self.guard.disarm();
        let t_clock = self.net.transport.clone();
        let lease = RoundLease::new(control, Arc::new(move || t_clock.elapsed()), None, key);
        let snapshot = if self.mode == AveragingMode::Observer {
            sparta.snapshot_receive_only(self.group().snapshot_key())?
        } else {
            sparta.snapshot(self.group().snapshot_key())?
        };
        Ok((
            AcceptedRound {
                offer: self,
                lease,
                weight,
                binding: Arc::downgrade(&snapshot),
            },
            snapshot,
        ))
    }
}

/// A frozen execution lease that cannot be cloned or replayed.
pub struct AcceptedRound {
    offer: GroupOffer,
    lease: RoundLease,
    weight: u64,
    binding: std::sync::Weak<Snapshot>,
}

impl AcceptedRound {
    /// Drives all streams concurrently. Cancellation rolls back uncommitted credit.
    /// Runs the partitioned AllReduce for this accepted offer without an external publication fence.
    pub async fn execute(self, snapshot: Arc<Snapshot>) -> Result<AllReduceOutput> {
        self.execute_with_fence(snapshot, None).await
    }

    /// Runs the partitioned AllReduce while enforcing a generation-qualified [`PublishFenceToken`]
    /// prior to connection and every chunk transmission (ADR 011 P0-04).
    pub async fn execute_with_fence(
        mut self,
        snapshot: Arc<Snapshot>,
        publish_fence: Option<PublishFenceToken>,
    ) -> Result<AllReduceOutput> {
        ensure!(
            self.binding.ptr_eq(&Arc::downgrade(&snapshot))
                && snapshot.key() == self.offer.group().snapshot_key(),
            "foreign snapshot"
        );
        let cancel = self.offer.cancel.clone();
        let result = tokio::select! {
            biased;
            _ = cancel.cancelled() => anyhow::bail!("stage cancelled"),
            r = streams::execute(
                &self.offer.net,
                &mut self.offer.reservation,
                self.offer.sentinel.clone(),
                snapshot.clone(),
                self.weight,
                publish_fence,
            ) => r?
        };
        Ok(AllReduceOutput {
            cancel,
            lease: self.lease,
            transport: self.offer.net.transport.clone(),
            stage: self.offer.stage,
            generation: self.offer.generation,
            mode: self.offer.mode,
            group: self.offer.reservation.group.clone(),
            snapshot,
            weight: self.weight,
            means: result.0,
            evidence: result.1,
            stats: result.2,
        })
    }
}

/// Uncommitted, single-assignment means bound to a stage generation and rollback lease.
pub struct AllReduceOutput {
    cancel: CancellationToken,
    lease: RoundLease,
    transport: Transport,
    stage: StageKey,
    generation: u64,
    mode: AveragingMode,
    group: Arc<GroupInfo>,
    snapshot: Arc<Snapshot>,
    weight: u64,
    means: Vec<Option<Vec<f32>>>,
    evidence: Vec<Option<Evidence>>,
    stats: TransferStats,
}

impl AllReduceOutput {
    /// Frozen local weight.
    pub fn weight(&self) -> u64 {
        self.weight
    }

    /// Local averaging mode (`Normal`, `Client`, or `Observer`).
    pub fn mode(&self) -> AveragingMode {
        self.mode
    }

    /// Bound snapshot handle (used by incremental Observer freezes to preserve preimages before apply).
    pub fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    /// Agreed roster and ranges.
    pub fn group(&self) -> &GroupInfo {
        &self.group
    }

    /// Validated means in global index order.
    pub fn means(&self) -> &[Option<Vec<f32>>] {
        &self.means
    }

    /// Denominators and positive senders.
    pub fn evidence(&self) -> &[Option<Evidence>] {
        &self.evidence
    }

    /// Completed payloads and partial traffic.
    pub fn stats(&self) -> &TransferStats {
        &self.stats
    }

    /// Commits all covered ranges and finalizes the corresponding token transition.
    ///
    /// Rejects stale outputs whose stage subscription has already closed or been
    /// replaced by a newer generation without mutating `sparta` (P0.5).
    pub fn apply(mut self, sparta: &mut Sparta) -> Result<usize> {
        // Locate this generation's dedicated commit lock under `active_generations`,
        // then drop the global map mutex BEFORE scattering tensors so sibling stage
        // gossip and shutdown are never blocked by device apply (P1.5).
        let commit_lock = {
            let active = self.transport.inner.active_generations.lock().unwrap();
            let entry = active
                .get(&self.stage)
                .filter(|s| s.generation == self.generation)
                .ok_or_else(|| anyhow::anyhow!("stale stage generation"))?;
            ensure!(!self.cancel.is_cancelled(), "stale stage generation");
            entry.commit_lock.clone()
        };
        let _commit_guard = commit_lock.lock().unwrap();
        ensure!(!self.cancel.is_cancelled(), "stale stage generation");
        let kind = if self.mode == AveragingMode::Observer {
            ApplyKind::ReplaceSelected
        } else {
            ApplyKind::DelayedCorrection
        };
        let n = sparta.apply_chunks_with(
            &self.snapshot,
            self.group.snapshot_key(),
            &self.means,
            kind,
        )?;
        self.lease.finish(n > 0)?;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::protocol::sentinel::FaultKind;

    /// Saturation never splits the vote table from the replayable envelope set.
    #[test]
    fn org_store_admits_envelopes_and_votes_together() {
        let mut store = OrgStore::new([0; 32], 2);
        let mut acc = Accusation {
            accuser: [1; 32],
            target: [2; 32],
            run_id: [3; 32],
            stage_id: 1,
            round: 0,
            group_id: [4; 16],
            chunk: 0,
            kind: FaultKind::MalformedPayload,
            score: 0.,
            threshold: 0.,
        };
        assert!(!store.observe(&acc, acc.clone()).newly_recorded);
        assert!(store.envelopes.is_empty());
        acc.round = 1;
        for i in 0..MAX_ORG_ENVELOPES {
            acc.target[..8].copy_from_slice(&((i / 2) as u64).to_le_bytes());
            acc.accuser = [1 + (i % 2) as u8; 32];
            assert!(store.observe(&acc, acc.clone()).newly_recorded);
            assert!(!store.observe(&acc, acc.clone()).newly_recorded);
        }
        assert_eq!(store.envelopes.len(), MAX_ORG_ENVELOPES);
        acc.target = [9; 32];
        assert!(!store.observe(&acc, acc.clone()).newly_recorded);
        assert_eq!(store.bans.vote_count(&acc.target), 0);
        let mut replay = BanTable::new([0; 32], 2);
        for acc in store.envelopes.values().rev() {
            replay.observe(acc);
        }
        assert!(replay.banned_peers().eq(store.bans.banned_peers()));
        assert_eq!(replay.banned_peers().count(), MAX_ORG_ENVELOPES / 2);
    }
}
