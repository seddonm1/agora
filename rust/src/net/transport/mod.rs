//! One process-wide Iroh router. Stages own independent discovery, generation
//! fencing, and round leases.
pub(crate) mod budget;
mod gossip;
pub mod io;
mod org_doc;
pub(crate) mod streams;
#[cfg(feature = "test-hooks")]
pub mod test_hooks;

use crate::{
    net::protocol::{
        AveragingMode, GroupId, PeerId, RunId,
        all_reduce::Evidence,
        ledger::{PeerLedgerStats, ReceiptAttestation, WorkLedger, WorkReceipt},
        matchmaking::{GroupInfo, JoinGroupReq, RoundLimits},
        progress::{LocalProgress, ProgressTable},
        scheduling::{Remotes, RoundLease, SeekingGuard, StageControl},
        sentinel::{Accusation, BanTable, BanUpdate, SentinelConfig, SentinelGate, SentinelMode},
    },
    tch::{Snapshot, Sparta, WireCodec},
};
use anyhow::{Context, Result, ensure};
pub use gossip::Invite;
use io::{
    CpuExecutor, IrohRecv, IrohSend, Membership, Organization, PeerNet, SpartaNet, StreamTransport,
};
use iroh::{
    Endpoint, EndpointAddr, EndpointId, RelayMode, RelayUrl,
    address_lookup::memory::MemoryLookup,
    endpoint::{Connection, QuicTransportConfig, VarInt, presets},
    protocol::Router,
};
use iroh_blobs::{BlobsProtocol, store::mem::MemStore};
use iroh_docs::protocol::Docs;
use iroh_gossip::Gossip;
use org_doc::OrgFact;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    net::SocketAddr,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use streams::{Reservation, SpartaDispatcher, SpartaProtocol};
pub use streams::{SPARTA_ALPN, TransferStats};
use tokio::{
    sync::{mpsc, watch},
    task::JoinHandle,
    time::{Instant, sleep, timeout},
};
use tokio_util::{sync::CancellationToken, task::TaskTracker};

const ERR_BANNED: VarInt = VarInt::from_u32(2);
const MAX_ORG_ENVELOPES: usize = 512;

pub(crate) type StageKey = (RunId, u16);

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
}

struct TransportInner {
    /// All shutdown callers share a single result, including after cancellation.
    shutdown: OnceLock<Shutdown>,
    /// Stage subscriptions registered before the endpoint stopped admission.
    subscriptions: TaskTracker,
    router: Router,
    gossip: Gossip,
    lookup: MemoryLookup,
    dispatcher: Arc<SpartaDispatcher<IrohSend, IrohRecv>>,
    /// Cached outbound connections for `open_bi` (closed atomically on ban, P0.7).
    outbound_conns: Mutex<HashMap<PeerId, Connection>>,
    /// Accepted inbound connections tracked for atomic ban teardown (P0.7).
    inbound_conns: Arc<Mutex<HashMap<PeerId, Vec<Connection>>>>,
    invite: Invite,
    internet: bool,
    origin: Instant,
    incarnation: u64,
    seeds: Mutex<BTreeMap<EndpointId, EndpointAddr>>,
    routes: Mutex<HashMap<(StageKey, EndpointId), EndpointAddr>>,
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
    org_writes_tx: mpsc::Sender<(Vec<u8>, Vec<u8>)>,
    org_sync_tx: watch::Sender<u64>,
    org_task: Mutex<Option<JoinHandle<()>>>,
    relay_server: Mutex<Option<crate::net::RelayServer>>,
    root: CancellationToken,
}

struct OrgState {
    bans: BanTable,
    ledger: WorkLedger,
}

impl OrgState {
    fn new(local: PeerId, quorum: usize) -> Self {
        Self {
            bans: BanTable::new(local, quorum),
            ledger: WorkLedger::new(),
        }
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
        let mut by_id: BTreeMap<EndpointId, EndpointAddr> = BTreeMap::new();
        for (id, addr) in self.seeds.lock().unwrap().iter() {
            if !self.is_banned(id.as_bytes()) {
                by_id.insert(*id, addr.clone());
            }
        }
        for addr in self.routes.lock().unwrap().values() {
            if !self.is_banned(addr.id.as_bytes()) {
                by_id.insert(addr.id, addr.clone());
            }
        }
        by_id.into_values().collect()
    }

    /// Applies one author-verified [`OrgFact`] from `iroh-docs` or local emission
    /// into the pure Sans-I/O `BanTable` / `WorkLedger` state machines.
    pub(super) fn apply_org_fact(&self, fact: OrgFact) {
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
        }
    }

    fn enforce_ban(&self, target: PeerId) {
        // Synchronized ban enforcement across dispatcher, active connections, seeds, and lookup (P0.7).
        self.dispatcher.ban(target);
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
        self.bans_tx.send_modify(|set| {
            set.insert(target);
        });
        if let Ok(eid) = EndpointId::from_bytes(&target) {
            self.seeds.lock().unwrap().remove(&eid);
            self.routes.lock().unwrap().retain(|(_, id), _| *id != eid);
            self.lookup.remove_endpoint_info(eid);
        }
    }

    fn record_accepted_round(&self, stage: StageKey, round: u64) {
        let mut hist = self.history.lock().unwrap();
        let entry = hist.entry(stage).or_default();
        entry.3 = entry.3.max(round);
    }

    fn address(&self, stage: StageKey, id: EndpointId, addr: Option<EndpointAddr>) {
        let mut routes = self.routes.lock().unwrap();
        if addr.is_some() && self.is_banned(id.as_bytes()) {
            return;
        }
        if let Some(a) = addr {
            routes.insert((stage, id), a.clone());
            self.lookup.set_endpoint_info(a);
            self.org_sync_tx.send_modify(|v| *v = v.wrapping_add(1));
        } else {
            routes.remove(&(stage, id));
            let spare = routes
                .values()
                .find(|a| a.id == id)
                .cloned()
                .or_else(|| self.seeds.lock().unwrap().get(&id).cloned());
            if let Some(a) = spare {
                self.lookup.set_endpoint_info(a);
            } else {
                self.lookup.remove_endpoint_info(id);
            }
        }
    }
}

impl Drop for TransportInner {
    fn drop(&mut self) {
        self.root.cancel();
        if let Some(h) = self.org_task.lock().unwrap().take() {
            h.abort();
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

    /// Current endpoint address for the private bootstrap pipe.
    pub fn address(&self) -> EndpointAddr {
        self.inner.router.endpoint().addr()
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

    async fn bind(opts: TransportOptions, invite: Invite) -> Result<Self> {
        let TransportOptions {
            internet,
            relay,
            serve_relay,
            sentinel: sentinel_cfg,
        } = opts;
        sentinel_cfg.validate()?;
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
        let blobs = MemStore::default();
        let gossip = Gossip::builder().spawn(endpoint.clone());
        let docs = Docs::memory()
            .spawn(endpoint.clone(), (*blobs).clone(), gossip.clone())
            .await?;
        budget::verify_workspace()?;
        let dispatcher = Arc::new(SpartaDispatcher::default());
        let inbound_conns = Arc::new(Mutex::new(HashMap::new()));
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
            .spawn();
        let (doc, author_id, events) = org_doc::open_org_doc(
            &docs,
            &router.endpoint().secret_key().to_bytes(),
            &invite.key,
            invite.seeds.clone(),
        )
        .await?;
        let incarnation =
            u64::from_le_bytes(iroh::SecretKey::generate().to_bytes()[..8].try_into()?);
        let seeds = Mutex::new(invite.seeds.iter().map(|a| (a.id, a.clone())).collect());
        let local_id = *router.endpoint().id().as_bytes();
        let org = Mutex::new(OrgState::new(local_id, sentinel_cfg.ban_quorum));
        let (org_writes_tx, org_writes_rx) = mpsc::channel(512);
        let (org_sync_tx, org_sync_rx) = watch::channel(0u64);
        let inner = Arc::new(TransportInner {
            shutdown: OnceLock::new(),
            subscriptions: TaskTracker::new(),
            router,
            gossip,
            lookup,
            dispatcher,
            outbound_conns: Mutex::default(),
            inbound_conns,
            invite,
            internet: allow_relay,
            origin: Instant::now(),
            incarnation,
            seeds,
            routes: Mutex::default(),
            history: Mutex::default(),
            active_generations: Mutex::default(),
            next_generation: AtomicU64::new(1),
            sentinel_cfg,
            org,
            bans_tx,
            org_writes_tx,
            org_sync_tx,
            org_task: Mutex::default(),
            relay_server: Mutex::new(relay_server),
            root: CancellationToken::new(),
        });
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

    /// Returns the immutable SENTINEL configuration bound to this endpoint.
    pub fn sentinel_config(&self) -> SentinelConfig {
        self.inner.sentinel_cfg
    }

    /// Returns `true` if `peer` has been banned via organization vote quorum.
    pub fn is_banned(&self, peer: &PeerId) -> bool {
        self.inner.is_banned(peer)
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
        if let Ok(kv) = org_doc::encode_ban(&acc) {
            self.inner.apply_org_fact(OrgFact::Ban(acc));
            let _ = self.inner.org_writes_tx.try_send(kv);
        }
    }

    /// Publishes a reducer-signed post-SENTINEL [`WorkReceipt`] into the shared `iroh-docs` org replica.
    pub fn record_work_receipt(&self, receipt: WorkReceipt) {
        if self.inner.root.is_cancelled() || !receipt.is_valid() || receipt.issuer != self.peer_id()
        {
            return;
        }
        if let Ok(kv) = org_doc::encode_receipt(&receipt) {
            self.inner.apply_org_fact(OrgFact::Receipt(receipt));
            let _ = self.inner.org_writes_tx.try_send(kv);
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
        if let Ok(kv) = org_doc::encode_attestation(&attestation) {
            self.inner.apply_org_fact(OrgFact::Attestation(attestation));
            let _ = self.inner.org_writes_tx.try_send(kv);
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
        let (health, status) = watch::channel(true);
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
            },
        );
        let task = self.inner.subscriptions.spawn(async move {
            tokio::select! {
                biased;
                _ = stop.cancelled() => Ok(()),
                res = async {
                    for retry in 0..=3 {
                        if retry > 0 {
                            sleep(Duration::from_millis(250 << (retry - 1))).await;
                        }
                        let seeds = inner.seeds.lock().unwrap().keys().copied().collect::<Vec<_>>();
                        let result = async {
                            let topic = inner.gossip.subscribe(inner.invite.stage_topic(stage_id), seeds).await?;
                            health.send_replace(true);
                            rev_task.send_modify(|v| *v = v.wrapping_add(1));
                            gossip::announce(&inner, topic, stage, generation, &mut local, &tx, &rev_task).await
                        }.await;
                        health.send_replace(false);
                        rev_task.send_modify(|v| *v = v.wrapping_add(1));
                        if retry == 3 {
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
            status,
            control,
            sentinel,
            task: Some(task),
            cancel,
        })
    }

    /// Cancels admission once. All callers wait for the same cleanup task and
    /// outcome, even if an earlier waiter was cancelled or exceeded its timeout.
    pub async fn shutdown(&self) -> Result<()> {
        let mut done = self
            .inner
            .shutdown
            .get_or_init(|| {
                let inner = self.inner.clone();
                {
                    let active = inner.active_generations.lock().unwrap();
                    inner.root.cancel();
                    inner.subscriptions.close();
                    inner.dispatcher.stop.cancel();
                    inner.dispatcher.budget.stop_admission();
                    for stage in active.values() {
                        stage.control.cancel_pending(inner.origin.elapsed());
                    }
                }
                let org = inner.org_task.lock().unwrap().take();
                let relay_server = inner.relay_server.lock().unwrap().take();
                let (tx, rx) = watch::channel(None);
                tokio::spawn(async move {
                    let (router, _, _, worker) = tokio::join!(
                        inner.router.shutdown(),
                        inner.subscriptions.wait(),
                        inner.dispatcher.budget.close(),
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
            .clone();
        let outcome = timeout(Duration::from_secs(5), done.wait_for(Option::is_some))
            .await
            .context("network cleanup timed out")?
            .context("network cleanup task terminated")?
            .clone()
            .unwrap();
        outcome.map_err(anyhow::Error::msg)
    }
}

/// A live stage subscription with generation-fenced progress and matchmaking.
pub struct StageSession {
    transport: Transport,
    stage: StageKey,
    generation: u64,
    table_rx: watch::Receiver<ProgressTable<EndpointAddr>>,
    rev_rx: watch::Receiver<u64>,
    status: watch::Receiver<bool>,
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

    /// Independent publisher held by the model owner.
    pub fn control(&self) -> StageControl {
        self.control.clone()
    }

    /// Discovery failed or is being restarted.
    pub fn degraded(&self) -> bool {
        self.cancel.is_cancelled()
            || !*self.status.borrow()
            || self.task.as_ref().is_none_or(|t| t.is_finished())
    }

    /// Current live, eligible, non-banned remote identities and totals.
    pub fn remotes(&self) -> Remotes {
        if self.degraded() {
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
        if self.live_remote_trainers() == 0 || p.ghost {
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
            status: self.status.clone(),
            control: self.control.clone(),
        }
    }

    /// Serialize invalidation with token freeze and model application.
    fn invalidate(&self) {
        let inner = &self.transport.inner;
        let _active = inner.active_generations.lock().unwrap();
        self.cancel.cancel();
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
    status: watch::Receiver<bool>,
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
            let mut table = self.table_rx.clone();
            let target = loop {
                ensure!(
                    self.is_active() && !inner.is_banned(&id),
                    "stage closed or peer banned"
                );
                if let Some(a) = table
                    .borrow_and_update()
                    .address(self.transport.elapsed(), &id)
                    .cloned()
                {
                    break a;
                }
                table.changed().await?;
            };
            let conn = inner.router.endpoint().connect(target, SPARTA_ALPN).await?;
            // Synchronized post-dial ban check + outbound connection registration (P0.7).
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
        if !self.is_active() || !*self.status.borrow() {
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
            let seeds = self.transport.inner.seeds.lock().unwrap();
            let live = self.remotes().ids;
            (!seeds.is_empty()
                && seeds.len() == live.len()
                && seeds.keys().all(|id| live.contains(id.as_bytes())))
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
    sentinel: Arc<Mutex<SentinelGate>>,
    cancel: CancellationToken,
}

impl GroupOffer {
    /// The immutable plan.
    pub fn group(&self) -> &GroupInfo {
        &self.reservation.group
    }

    /// Freezes tokens and captures the selected values at a single owner boundary.
    pub fn accept(mut self, sparta: &mut Sparta) -> Result<(AcceptedRound, Arc<Snapshot>)> {
        let key = self.group().key();
        let inner = &self.net.transport.inner;
        let control = self.guard.control().clone();
        let weight = {
            let active = inner.active_generations.lock().unwrap();
            ensure!(
                !self.cancel.is_cancelled()
                    && Instant::now() < self.reservation.clock.deadline
                    && active.get(&self.stage).map(|s| s.generation) == Some(self.generation)
                    && self
                        .group()
                        .ordered_peers
                        .iter()
                        .all(|(p, _)| !inner.is_banned(p)),
                "expired, banned or stale stage offer"
            );
            let weight = control.change(|s| s.accept(key))?;
            inner.record_accepted_round(self.stage, key.round);
            weight
        };
        self.guard.disarm();
        let t_clock = self.net.transport.clone();
        let lease = RoundLease::new(control, Arc::new(move || t_clock.elapsed()), None, key);
        let snapshot = sparta.snapshot(self.group().snapshot_key())?;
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
    pub async fn execute(mut self, snapshot: Arc<Snapshot>) -> Result<AllReduceOutput> {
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
            ) => r?
        };
        Ok(AllReduceOutput {
            cancel,
            lease: self.lease,
            transport: self.offer.net.transport.clone(),
            stage: self.offer.stage,
            generation: self.offer.generation,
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
        // Keep the generation pinned until both model and credit have committed.
        let active = self.transport.inner.active_generations.lock().unwrap();
        ensure!(
            !self.cancel.is_cancelled()
                && active.get(&self.stage).map(|s| s.generation) == Some(self.generation),
            "stale stage generation"
        );
        let n = sparta.apply_chunks(&self.snapshot, self.group.snapshot_key(), &self.means)?;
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
