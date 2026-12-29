//! Framed control, guarded bidirectional streams and concurrent chunk exchange.
//!
//! All orchestration (`SpartaDispatcher`, `elect`, `execute`, `sender`, `reducer`)
//! is generic over [`super::io::PeerNet`] / [`SendHalf`] / [`RecvHalf`] so the exact same
//! production logic runs over real Iroh QUIC streams and over the deterministic
//! virtual-time simulator in [`crate::net::sim`].

#[cfg(feature = "test-hooks")]
use super::test_hooks::{Point, hit};
use super::{
    StageKey,
    budget::{ByteBudget, Lane, Leased},
    follow::{self, FOLLOW_UNOPENED_GRACE, FollowRoute, FollowSlot, MAX_FOLLOW_HANDLERS},
    io::{IrohRecv, IrohSend, MembershipWatch, RecvHalf, SendHalf, SpartaNet},
};
use crate::{
    net::protocol::{
        AveragingMode, PeerId,
        all_reduce::{BufferCost, Evidence, ReduceStreamHeader, SenderState},
        ledger::{ReceiptAttestation, WorkReceipt},
        matchmaking::{
            AdmissionOutcome, ExchangeFlow, GroupInfo, JoinGroupReq, Matchmaker,
            MatchmakingReply as Reply, Reason,
        },
        scheduling::RoundKey,
        sentinel::{Accusation, FaultKind, GateDecision, SentinelGate, SentinelMode, SignalScore},
    },
    tch::{Snapshot, codec},
};
use anyhow::{Context, Result, bail, ensure};
use futures_util::{StreamExt, stream::FuturesUnordered};
use iroh::{
    endpoint::Connection,
    protocol::{AcceptError, ProtocolHandler},
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot},
    task::JoinSet,
    time::{Instant, sleep, sleep_until, timeout, timeout_at},
};
use tokio_util::sync::CancellationToken;

macro_rules! hook {
    ($id:expr,$p:expr) => {{
        #[cfg(feature = "test-hooks")]
        hit($id, $p).await;
    }};
}

/// Version 2 uses explicit plan binding, admission and indexed frames.
pub const SPARTA_ALPN: &[u8] = b"agora/sparta/2";

/// Generation-qualified publication fence token issued by `ModelOwner` for one healthy epoch
/// (odd epoch = open; closing or re-opening advances the epoch so stale in-flight dispatches
/// fail closed even after recovery completes — ADR 011 P0-04).
#[derive(Clone, Debug)]
pub struct PublishFenceToken {
    epoch: Arc<std::sync::atomic::AtomicU64>,
    expected: u64,
}

impl PublishFenceToken {
    /// Creates a token bound to a specific open (odd) publication epoch.
    pub(crate) fn new(epoch: Arc<std::sync::atomic::AtomicU64>, expected: u64) -> Self {
        Self { epoch, expected }
    }

    /// Returns `true` iff the owner is still open AND in the exact same healthy epoch.
    #[inline]
    pub fn is_valid(&self) -> bool {
        (self.expected & 1) == 1
            && self.epoch.load(std::sync::atomic::Ordering::Acquire) == self.expected
    }
}

/// Typed error returned when an in-flight SPARTA transmission is aborted because the owner's
/// generation-qualified publication fence closed (ADR 011 P0-04).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublishFencedError;

impl std::fmt::Display for PublishFencedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("sparta publication fenced by owner recovery epoch")
    }
}

impl std::error::Error for PublishFencedError {}
const ERR_CANCEL: u64 = 1;
const ERR_BANNED_CODE: iroh::endpoint::VarInt = iroh::endpoint::VarInt::from_u32(2);
const CONTROL: usize = 65536;
type MatchKey = (StageKey, u64);
type RouteKey = (RoundKey, PeerId);
#[cfg(feature = "test-hooks")]
type Attempts = Arc<std::sync::atomic::AtomicUsize>;

pub(super) struct SendGuard<S: SendHalf>(
    pub(super) Option<S>,
    #[cfg(feature = "test-hooks")] Attempts,
);
pub(super) struct RecvGuard<R: RecvHalf>(
    pub(super) Option<R>,
    #[cfg(feature = "test-hooks")] Attempts,
);

impl<S: SendHalf> Drop for SendGuard<S> {
    fn drop(&mut self) {
        if let Some(mut s) = self.0.take() {
            #[cfg(feature = "test-hooks")]
            self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            s.reset(ERR_CANCEL);
        }
    }
}

impl<R: RecvHalf> Drop for RecvGuard<R> {
    fn drop(&mut self) {
        if let Some(mut r) = self.0.take() {
            #[cfg(feature = "test-hooks")]
            self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            r.stop(ERR_CANCEL);
        }
    }
}

impl<S: SendHalf> SendGuard<S> {
    pub(super) fn stream(&mut self) -> &mut S {
        self.0.as_mut().unwrap()
    }
    pub(super) fn send_fin(&mut self) -> Result<()> {
        self.stream().finish()?;
        Ok(())
    }
    pub(super) async fn await_ack(&mut self) -> Result<()> {
        ensure!(
            self.stream().stopped().await?.is_none(),
            "peer stopped reading"
        );
        self.0.take();
        Ok(())
    }
    pub(super) async fn control(&mut self, data: &[u8]) -> Result<()> {
        ensure!(data.len() <= CONTROL, "oversize control");
        self.stream()
            .write_all(&(data.len() as u32).to_le_bytes())
            .await?;
        self.stream().write_all(data).await?;
        Ok(())
    }
}

impl<R: RecvHalf> RecvGuard<R> {
    pub(super) fn stream(&mut self) -> &mut R {
        self.0.as_mut().unwrap()
    }
    pub(super) async fn expect_eof(&mut self) -> Result<()> {
        let Some(rx) = self.0.as_mut() else {
            return Ok(());
        };
        ensure!(rx.read(&mut [0]).await?.is_none(), "trailing stream bytes");
        self.0.take();
        Ok(())
    }
    pub(super) async fn control<T: Serialize + DeserializeOwned>(
        &mut self,
        budget: &ByteBudget,
    ) -> Result<T> {
        let mut prefix = [0; 4];
        self.stream().read_exact(&mut prefix).await?;
        let n = u32::from_le_bytes(prefix) as usize;
        ensure!((1..=CONTROL).contains(&n), "bad control length");
        let _lease = budget.reserve(Lane::Control, CONTROL).await?;
        let mut bytes = vec![0; n];
        self.stream().read_exact(&mut bytes).await?;
        exact(&bytes)
    }
}

fn exact<T: Serialize + DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    let (value, rest) = postcard::take_from_bytes(bytes)?;
    ensure!(rest.is_empty(), "trailing control bytes");
    ensure!(
        postcard::to_allocvec(&value)? == bytes,
        "noncanonical control encoding"
    );
    Ok(value)
}

pub(super) struct Stream<S: SendHalf, R: RecvHalf> {
    pub(super) tx: SendGuard<S>,
    pub(super) rx: RecvGuard<R>,
    _permit: OwnedSemaphorePermit,
}

impl<S: SendHalf, R: RecvHalf> Stream<S, R> {
    fn new(
        (tx, rx): (S, R),
        permit: OwnedSemaphorePermit,
        dispatcher: &SpartaDispatcher<S, R>,
    ) -> Self {
        let (tx, rx) = dispatcher.guard(tx, rx);
        Self {
            tx,
            rx,
            _permit: permit,
        }
    }
    fn replace_permit(&mut self, permit: OwnedSemaphorePermit) {
        self._permit = permit;
    }
    async fn reply(mut self, bytes: &[u8]) -> Result<()> {
        self.tx.control(bytes).await?;
        self.tx.send_fin()?;
        self.tx.await_ack().await
    }
    async fn finish(mut self) -> Result<()> {
        self.tx.send_fin()?;
        tokio::try_join!(self.rx.expect_eof(), self.tx.await_ack())?;
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
pub(super) enum Opening {
    /// Phase 1 legacy join (Normal/Client only, `Formed`).
    JoinGroup(JoinGroupReq),
    /// Phase 1 legacy reduce stream (`Formed`).
    ReduceOpen(ReduceStreamHeader),
    /// Slice 2C capable join (`Formed2C` + `ReducePaced` + optional Observers).
    JoinCapable(JoinGroupReq),
    /// Slice 2C optional Observer pull stream (`weight == 0`, no contribution upload).
    FollowOpen(ReduceStreamHeader),
    /// Slice 2C paced per-chunk accumulator reduce stream (`Formed2C`).
    ReducePaced(ReduceStreamHeader),
}

#[derive(Serialize, Deserialize)]
pub(super) enum Ack {
    Ready,
    Pending,
    Rejected(Reason),
}

struct Join {
    req: JoinGroupReq,
    capable: bool,
    reply: oneshot::Sender<Arc<Vec<u8>>>,
}

struct Incoming<S: SendHalf, R: RecvHalf> {
    header: ReduceStreamHeader,
    stream: Stream<S, R>,
}

struct Inbox<S: SendHalf, R: RecvHalf> {
    tx: mpsc::Sender<Incoming<S, R>>,
    group: Arc<GroupInfo>,
    flow: ExchangeFlow,
    seen: HashSet<PeerId>,
}

/// Transport-agnostic SPARTA stream dispatcher, route registry, and byte budget.
pub struct SpartaDispatcher<S: SendHalf, R: RecvHalf> {
    matches: Mutex<HashMap<MatchKey, mpsc::Sender<Join>>>,
    reducers: Mutex<HashMap<RouteKey, Inbox<S, R>>>,
    followers: Mutex<HashMap<RouteKey, Arc<FollowRoute>>>,
    connections: Arc<Semaphore>,
    /// Bounded parser pool for reading stream openings before role classification (P0.16).
    opening: Arc<Semaphore>,
    /// Independent inbound matchmaking handler pool so active exchanges never starve discovery.
    match_inbound: Arc<Semaphore>,
    /// Independent inbound reduction stream pool.
    reduce_inbound: Arc<Semaphore>,
    outbound: Arc<Semaphore>,
    control_outbound: Arc<Semaphore>,
    /// Independent optional Observer follower pool.
    follow_handlers: Arc<Semaphore>,
    banned: Mutex<HashSet<PeerId>>,
    pub(crate) budget: Arc<ByteBudget>,
    pub(crate) stop: CancellationToken,
    #[cfg(feature = "test-hooks")]
    pub(crate) resets: Attempts,
    #[cfg(feature = "test-hooks")]
    pub(crate) stops: Attempts,
}

impl<S: SendHalf, R: RecvHalf> Default for SpartaDispatcher<S, R> {
    fn default() -> Self {
        Self::with_budget(ByteBudget::default())
    }
}

impl<S: SendHalf, R: RecvHalf> SpartaDispatcher<S, R> {
    /// Creates a dispatcher backed by the given [`ByteBudget`].
    pub(crate) fn with_budget(budget: ByteBudget) -> Self {
        Self {
            matches: Mutex::default(),
            reducers: Mutex::default(),
            followers: Mutex::default(),
            connections: Arc::new(Semaphore::new(256)),
            opening: Arc::new(Semaphore::new(128)),
            match_inbound: Arc::new(Semaphore::new(256)),
            reduce_inbound: Arc::new(Semaphore::new(512)),
            outbound: Arc::new(Semaphore::new(256)),
            control_outbound: Arc::new(Semaphore::new(256)),
            follow_handlers: Arc::new(Semaphore::new(MAX_FOLLOW_HANDLERS)),
            banned: Mutex::default(),
            budget: Arc::new(budget),
            stop: CancellationToken::new(),
            #[cfg(feature = "test-hooks")]
            resets: Arc::default(),
            #[cfg(feature = "test-hooks")]
            stops: Arc::default(),
        }
    }

    /// Marks `peer` banned so all subsequent streams from `peer` are rejected.
    pub(crate) fn ban(&self, peer: PeerId) {
        self.banned.lock().unwrap().insert(peer);
    }

    /// Returns `true` if `peer` is currently banned in this dispatcher.
    pub(crate) fn is_banned(&self, peer: &PeerId) -> bool {
        self.banned.lock().unwrap().contains(peer)
    }

    /// Returns `(active_match_routes, active_reducer_routes)` for leak checks.
    pub(crate) fn active_routes(&self) -> (usize, usize) {
        (
            self.matches.lock().unwrap().len(),
            self.reducers.lock().unwrap().len(),
        )
    }

    /// Returns active optional Observer follower route count for leak checks.
    pub(crate) fn active_follow_routes(&self) -> usize {
        self.followers.lock().unwrap().len()
    }

    /// Cancels and removes all follower routes belonging to `stage` (or all stages if `None`).
    pub(crate) fn cancel_followers(&self, stage: Option<StageKey>) {
        let mut map = self.followers.lock().unwrap();
        map.retain(|(rk, _), route| {
            let remove = stage.is_none_or(|(run, s)| rk.run_id == run && rk.stage_id == s);
            if remove {
                route.cancel();
            }
            !remove
        });
    }

    fn guard(&self, tx: S, rx: R) -> (SendGuard<S>, RecvGuard<R>) {
        (
            SendGuard(
                Some(tx),
                #[cfg(feature = "test-hooks")]
                self.resets.clone(),
            ),
            RecvGuard(
                Some(rx),
                #[cfg(feature = "test-hooks")]
                self.stops.clone(),
            ),
        )
    }

    /// Registers a scoped inbound matchmaking route for `(run_id, stage_id, round)`.
    pub(crate) fn match_route(self: &Arc<Self>, req: &JoinGroupReq) -> Result<MatchRoute<S, R>> {
        let key = ((req.run_id, req.stage_id), req.round);
        let mut routes = self.matches.lock().unwrap();
        ensure!(!self.stop.is_cancelled(), "dispatcher shut down");
        ensure!(!routes.contains_key(&key), "duplicate match route");
        let (tx, rx) = mpsc::channel(req.limits.max_members as usize + 8);
        routes.insert(key, tx);
        Ok(MatchRoute {
            key,
            rx,
            dispatcher: self.clone(),
        })
    }

    /// Admits one inbound bidirectional stream from authenticated `remote`.
    pub(crate) async fn accept_stream(self: &Arc<Self>, remote: PeerId, pair: (S, R)) {
        let Ok(permit) = self.opening.clone().try_acquire_owned() else {
            drop(self.guard(pair.0, pair.1));
            return;
        };
        let stream = Stream::new(pair, permit, self);
        let _ = self.dispatch(remote, stream).await;
    }

    async fn reserve(
        self: &Arc<Self>,
        g: GroupInfo,
        id: PeerId,
        flow: ExchangeFlow,
    ) -> Result<Reservation<S, R>> {
        let clock = RoundClock::new(&g)?;
        hook!(id, Point::Plan);
        hook!(id, Point::Route);
        ensure!(
            !self.stop.is_cancelled()
                && g.ordered_peers
                    .iter()
                    .all(|(peer, _)| !self.is_banned(peer)),
            "ineligible roster"
        );
        let group = Arc::new(g);
        // Always retire any older follower route for this stage on every newer accepted round,
        // regardless of whether this peer is assigned reducer chunks or Observers (P0.6).
        {
            let stage_key = (group.run_id, group.stage_id);
            let mut fmap = self.followers.lock().unwrap();
            fmap.retain(|(rk, _), existing| {
                let same_stage = rk.run_id == stage_key.0 && rk.stage_id == stage_key.1;
                if same_stage && rk.round < group.round {
                    existing.cancel();
                    false
                } else {
                    true
                }
            });
        }
        let (rx, follow) = if let Some(range) = group.chunks_for_reducer(&id) {
            let key = (group.key(), id);
            let mut routes = self.reducers.lock().unwrap();
            ensure!(!routes.contains_key(&key), "duplicate reducer route");
            let (tx, rx) = mpsc::channel(group.ordered_peers.len());
            routes.insert(
                key,
                Inbox {
                    tx,
                    group: group.clone(),
                    flow,
                    seen: HashSet::new(),
                },
            );
            drop(routes);
            let follow_route = if flow == ExchangeFlow::Paced && group.has_observers() {
                let mut fmap = self.followers.lock().unwrap();
                let route = Arc::new(FollowRoute::new(group.clone(), range, clock, &self.stop));
                fmap.insert(key, route.clone());
                Some(route)
            } else {
                None
            };
            (Some(rx), follow_route)
        } else {
            (None, None)
        };
        Ok(Reservation {
            group,
            flow,
            clock,
            dispatcher: self.clone(),
            rx,
            follow,
            id,
        })
    }

    async fn dispatch(self: &Arc<Self>, remote: PeerId, mut stream: Stream<S, R>) -> Result<()> {
        let opening: Opening =
            timeout(Duration::from_secs(10), stream.rx.control(&self.budget)).await??;
        match opening {
            Opening::JoinGroup(req) => {
                let Ok(permit) = self.match_inbound.clone().try_acquire_owned() else {
                    return Ok(());
                };
                stream.replace_permit(permit);
                self.handle_join(remote, stream, req, false).await
            }
            Opening::JoinCapable(req) => {
                let Ok(permit) = self.match_inbound.clone().try_acquire_owned() else {
                    return Ok(());
                };
                stream.replace_permit(permit);
                self.handle_join(remote, stream, req, true).await
            }
            Opening::ReduceOpen(header) => {
                let Ok(permit) = self.reduce_inbound.clone().try_acquire_owned() else {
                    return Ok(());
                };
                stream.replace_permit(permit);
                self.handle_reduce(remote, stream, header, ExchangeFlow::Legacy)
                    .await
            }
            Opening::ReducePaced(header) => {
                let Ok(permit) = self.reduce_inbound.clone().try_acquire_owned() else {
                    return Ok(());
                };
                stream.replace_permit(permit);
                self.handle_reduce(remote, stream, header, ExchangeFlow::Paced)
                    .await
            }
            Opening::FollowOpen(header) => {
                timeout(Duration::from_secs(10), stream.rx.expect_eof()).await??;
                let key = (header.key, header.reducer);
                // Acquire follower handler permit BEFORE claiming the observer slot so a
                // saturated `Pending` reply never permanently blocks retries (P0.16).
                let Ok(follow_permit) = self.follow_handlers.clone().try_acquire_owned() else {
                    let ack = Ack::Pending;
                    let _ = timeout(Duration::from_secs(2), async {
                        stream.tx.control(&postcard::to_allocvec(&ack)?).await?;
                        stream.finish().await
                    })
                    .await;
                    return Ok(());
                };
                stream.replace_permit(follow_permit);
                let maybe_route = if self.is_banned(&remote) {
                    Err(Ack::Rejected(Reason::Banned))
                } else {
                    let routes = self.followers.lock().unwrap();
                    match routes.get(&key).cloned() {
                        None => Err(Ack::Pending),
                        Some(route) => {
                            if header
                                .validate_follow(&route.group, remote, header.reducer)
                                .is_err()
                            {
                                Err(Ack::Rejected(Reason::Incompatible))
                            } else if !route.admit_observer(remote) {
                                Err(Ack::Rejected(Reason::Duplicate))
                            } else {
                                Ok(route)
                            }
                        }
                    }
                };
                match maybe_route {
                    Ok(route) => {
                        let ban_check = self.clone();
                        let _ = follow::serve_follower(
                            route,
                            &self.budget,
                            remote,
                            move |p| ban_check.is_banned(p),
                            stream,
                        )
                        .await;
                        Ok(())
                    }
                    Err(ack) => {
                        timeout(Duration::from_secs(10), async {
                            stream.tx.control(&postcard::to_allocvec(&ack)?).await?;
                            stream.finish().await
                        })
                        .await?
                    }
                }
            }
        }
    }

    async fn handle_join(
        &self,
        remote: PeerId,
        mut stream: Stream<S, R>,
        req: JoinGroupReq,
        capable: bool,
    ) -> Result<()> {
        timeout(Duration::from_secs(10), async {
            stream.rx.expect_eof().await?;
            let key = ((req.run_id, req.stage_id), req.round);
            let (tx, rx) = oneshot::channel();
            let route = self.matches.lock().unwrap().get(&key).cloned();
            let reply = if self.is_banned(&remote) {
                Arc::new(postcard::to_allocvec(&Reply::Rejected(Reason::Banned))?)
            } else if req.peer_id != remote {
                Arc::new(postcard::to_allocvec(&Reply::Rejected(Reason::Identity))?)
            } else if route.is_some_and(|r| {
                r.try_send(Join {
                    req,
                    capable,
                    reply: tx,
                })
                .is_ok()
            }) {
                tokio::select! {
                    biased;
                    _ = stream.tx.stream().stopped() => bail!("join requester disconnected"),
                    response = rx => response?,
                }
            } else {
                Arc::new(postcard::to_allocvec(&Reply::Pending)?)
            };
            stream.reply(&reply).await
        })
        .await?
    }

    async fn handle_reduce(
        &self,
        remote: PeerId,
        mut stream: Stream<S, R>,
        header: ReduceStreamHeader,
        opening_flow: ExchangeFlow,
    ) -> Result<()> {
        timeout(Duration::from_secs(10), async {
            let key = (header.key, header.reducer);
            let ack = if self.is_banned(&remote) {
                Ack::Rejected(Reason::Banned)
            } else {
                let mut routes = self.reducers.lock().unwrap();
                match routes.get_mut(&key) {
                    None => Ack::Pending,
                    Some(r)
                        if r.flow != opening_flow
                            || header
                                .validate_for(&r.group, r.flow, remote, header.reducer)
                                .is_err() =>
                    {
                        Ack::Rejected(Reason::Incompatible)
                    }
                    Some(r) => {
                        if r.seen.insert(remote) {
                            r.tx.try_send(Incoming { header, stream })
                                .map_err(|_| anyhow::anyhow!("closed reservation"))?;
                            return Ok(());
                        }
                        Ack::Rejected(Reason::Duplicate)
                    }
                }
            };
            stream.tx.control(&postcard::to_allocvec(&ack)?).await?;
            stream.finish().await
        })
        .await?
    }
}

/// Scoped matchmaking registration removed automatically on drop.
pub(crate) struct MatchRoute<S: SendHalf, R: RecvHalf> {
    key: MatchKey,
    rx: mpsc::Receiver<Join>,
    dispatcher: Arc<SpartaDispatcher<S, R>>,
}

impl<S: SendHalf, R: RecvHalf> Drop for MatchRoute<S, R> {
    fn drop(&mut self) {
        self.dispatcher.matches.lock().unwrap().remove(&self.key);
    }
}

/// Scoped reducer reservation removed automatically on drop.
pub(crate) struct Reservation<S: SendHalf, R: RecvHalf> {
    pub group: Arc<GroupInfo>,
    pub flow: ExchangeFlow,
    pub clock: RoundClock,
    dispatcher: Arc<SpartaDispatcher<S, R>>,
    rx: Option<mpsc::Receiver<Incoming<S, R>>>,
    follow: Option<Arc<FollowRoute>>,
    id: PeerId,
}

impl<S: SendHalf, R: RecvHalf> Drop for Reservation<S, R> {
    fn drop(&mut self) {
        let key = (self.group.key(), self.id);
        self.dispatcher.reducers.lock().unwrap().remove(&key);
        // If follow route was never handed off to the post-production grace task (e.g. rollback),
        // cancel and remove it immediately so no orphaned route remains.
        if let Some(route) = self.follow.take() {
            route.cancel();
            let mut fmap = self.dispatcher.followers.lock().unwrap();
            if fmap
                .get(&key)
                .is_some_and(|existing| Arc::ptr_eq(existing, &route))
            {
                fmap.remove(&key);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RoundClock {
    start: Instant,
    pub deadline: Instant,
    s: Duration,
}

impl RoundClock {
    fn new(group: &GroupInfo) -> Result<Self> {
        let start = Instant::now();
        Ok(Self {
            start,
            deadline: start
                .checked_add(Duration::from_millis(group.limits.round_ms))
                .context("deadline overflow")?,
            s: Duration::from_millis(group.limits.sender_ms),
        })
    }
    pub(super) fn sender_ms(self) -> u64 {
        self.s.as_millis() as u64
    }
    pub(super) fn s(self) -> Duration {
        self.s
    }
    pub(super) fn initial(self) -> Instant {
        (self.start + self.s).min(self.deadline)
    }
    pub(super) fn by(self, delay: Duration) -> Instant {
        (Instant::now() + delay).min(self.deadline)
    }
}

#[derive(Clone)]
pub(super) struct SpartaProtocol {
    pub dispatcher: Arc<SpartaDispatcher<IrohSend, IrohRecv>>,
    pub connections: Arc<Mutex<HashMap<PeerId, Vec<Connection>>>>,
}

impl std::fmt::Debug for SpartaProtocol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SpartaProtocol")
    }
}

impl ProtocolHandler for SpartaProtocol {
    async fn accept(&self, c: Connection) -> Result<(), AcceptError> {
        let d = &self.dispatcher;
        let id = *c.remote_id().as_bytes();
        if d.is_banned(&id) {
            c.close(ERR_BANNED_CODE, b"banned");
            return Ok(());
        }
        let Ok(_connection) = d.connections.clone().try_acquire_owned() else {
            return Ok(());
        };
        {
            let mut conns = self.connections.lock().unwrap();
            if d.is_banned(&id) {
                c.close(ERR_BANNED_CODE, b"banned");
                return Ok(());
            }
            let list = conns.entry(id).or_default();
            list.retain(|existing| existing.close_reason().is_none());
            list.push(c.clone());
        }
        let mut tasks = JoinSet::new();
        loop {
            tokio::select! {
                biased;
                _ = d.stop.cancelled() => break,
                Some(result) = tasks.join_next(), if !tasks.is_empty() => {
                    if let Err(e) = result {
                        eprintln!("dispatcher task failed: {e}");
                        break;
                    }
                }
                streams = c.accept_bi() => {
                    let Ok(pair) = streams else { break; };
                    if d.is_banned(&id) {
                        c.close(ERR_BANNED_CODE, b"banned");
                        break;
                    }
                    let d = d.clone();
                    tasks.spawn(async move {
                        d.accept_stream(id, (IrohSend(pair.0), IrohRecv(pair.1))).await;
                    });
                }
            }
        }
        tasks.shutdown().await;
        let mut registry = self.connections.lock().unwrap();
        if let Some(list) = registry.get_mut(&id) {
            list.retain(|existing| {
                existing.stable_id() != c.stable_id() && existing.close_reason().is_none()
            });
            if list.is_empty() {
                registry.remove(&id);
            }
        }
        Ok(())
    }
}

pub(super) async fn open_stream<N: SpartaNet>(
    net: &N,
    id: PeerId,
) -> Result<Stream<N::Send, N::Recv>> {
    ensure!(!net.is_banned(&id), "peer is banned");
    let d = net.dispatcher();
    let permit = d.outbound.clone().acquire_owned().await?;
    let pair = net.open_bi(id).await?;
    Ok(Stream::new(pair, permit, d))
}

async fn open_control_stream<N: SpartaNet>(
    net: &N,
    id: PeerId,
) -> Result<Stream<N::Send, N::Recv>> {
    ensure!(!net.is_banned(&id), "peer is banned");
    let d = net.dispatcher();
    let permit = d.control_outbound.clone().acquire_owned().await?;
    let pair = net.open_bi(id).await?;
    Ok(Stream::new(pair, permit, d))
}

enum JoinWireError {
    /// Stream reset/closed before a valid reply header arrived (eligible for legacy fallback).
    ResetBeforeReply(anyhow::Error),
    /// Malformed reply, trailing bytes, or ACK failure after reply arrival (never fall back).
    Protocol(anyhow::Error),
}

async fn request_with<N: SpartaNet>(
    net: &N,
    opening: &Opening,
    leader: PeerId,
) -> std::result::Result<Reply, JoinWireError> {
    let mut stream = open_control_stream(net, leader)
        .await
        .map_err(JoinWireError::ResetBeforeReply)?;
    let encoded = postcard::to_allocvec(opening)
        .map_err(anyhow::Error::from)
        .map_err(JoinWireError::Protocol)?;
    stream
        .tx
        .control(&encoded)
        .await
        .map_err(JoinWireError::ResetBeforeReply)?;
    stream
        .tx
        .send_fin()
        .map_err(JoinWireError::ResetBeforeReply)?;
    let mut prefix = [0u8; 4];
    stream
        .rx
        .stream()
        .read_exact(&mut prefix)
        .await
        .map_err(JoinWireError::ResetBeforeReply)?;
    let n = u32::from_le_bytes(prefix) as usize;
    if !(1..=CONTROL).contains(&n) {
        return Err(JoinWireError::Protocol(anyhow::anyhow!("bad reply length")));
    }
    let _lease = net
        .dispatcher()
        .budget
        .reserve(Lane::Control, CONTROL)
        .await
        .map_err(JoinWireError::Protocol)?;
    let mut bytes = vec![0u8; n];
    stream
        .rx
        .stream()
        .read_exact(&mut bytes)
        .await
        .map_err(JoinWireError::Protocol)?;
    let reply: Reply = exact(&bytes).map_err(JoinWireError::Protocol)?;
    let eof_ack = async {
        stream.rx.expect_eof().await?;
        stream.tx.await_ack().await
    };
    eof_ack.await.map_err(JoinWireError::Protocol)?;
    Ok(reply)
}

async fn request<N: SpartaNet>(
    net: &N,
    req: &JoinGroupReq,
    leader: PeerId,
) -> Result<(Reply, bool)> {
    match request_with(net, &Opening::JoinCapable(req.clone()), leader).await {
        Ok(reply) => Ok((reply, true)),
        Err(JoinWireError::ResetBeforeReply(err))
            if req.mode != AveragingMode::Observer && !net.is_banned(&leader) =>
        {
            // Single legacy Phase 1 fallback ONLY on reset before reply (P1.1).
            match request_with(net, &Opening::JoinGroup(req.clone()), leader).await {
                Ok(reply) => Ok((reply, false)),
                Err(_) => Err(err),
            }
        }
        Err(JoinWireError::ResetBeforeReply(err) | JoinWireError::Protocol(err)) => Err(err),
    }
}

fn pick_leader<N: SpartaNet>(net: &N, r: u64, excluded: &HashSet<PeerId>) -> Option<PeerId> {
    let remotes = net.remotes();
    remotes
        .seeks
        .into_iter()
        .filter_map(|(p, k)| (k == r).then_some(p))
        .chain((net.local_mode() == AveragingMode::Normal).then_some(net.peer_id()))
        .filter(|id| !excluded.contains(id) && !net.is_banned(id))
        .min()
}

/// Runs ephemeral 1-round matchmaking over any [`SpartaNet`].
pub(crate) async fn elect<N: SpartaNet>(
    net: &N,
    req: JoinGroupReq,
    route: &mut MatchRoute<N::Send, N::Recv>,
) -> Result<Option<Reservation<N::Send, N::Recv>>> {
    let window = Duration::from_millis((req.limits.round_ms / 10).clamp(1000, 5000));
    let attempt = window + Duration::from_secs(1);
    let end = Instant::now() + 3 * attempt + Duration::from_millis(300);
    let mut excluded = HashSet::new();
    let d = net.dispatcher();
    let local = net.peer_id();
    let is_observer = req.mode == AveragingMode::Observer;
    hook!(local, Point::Election);
    let mut changes = net.membership_watch();
    let mut redirected = None;
    let cohort = (!is_observer)
        .then(|| net.local_cohort(req.round))
        .flatten();

    for i in 0..3 {
        let by = end.min(Instant::now() + attempt);
        let seal_at = Instant::now() + window;
        let mut window_state = if req.mode == AveragingMode::Normal {
            Some(Matchmaker::new(req.clone())?)
        } else {
            None
        };
        let mut ordinary_waiters = BTreeMap::<PeerId, oneshot::Sender<Arc<Vec<u8>>>>::new();
        let mut observer_waiters = BTreeMap::<PeerId, oneshot::Sender<Arc<Vec<u8>>>>::new();
        let mut delay = Duration::from_millis(25);
        loop {
            changes.mark_unchanged();
            let remotes = net.remotes();
            let hinted = redirected.take().filter(|peer| {
                !excluded.contains(peer)
                    && !net.is_banned(peer)
                    && remotes.ids.contains(peer)
                    && (!is_observer || remotes.seeks.contains(&(*peer, req.round)))
            });
            let first_leader = cohort
                .as_ref()
                .filter(|ids| i == 0 && **ids == remotes.ids)
                .and_then(|ids| ids.iter().copied().find(|id| !net.is_banned(id)));
            let Some(id) = pick_leader(net, req.round, &excluded)
                .into_iter()
                .chain(first_leader)
                .chain(hinted)
                .min()
            else {
                return Ok(None);
            };
            if id != local {
                // Reset local matchmaker whenever leadership is relinquished so redirected
                // waiters are never ghosted if leadership returns in this attempt (P1.11).
                if !ordinary_waiters.is_empty() || !observer_waiters.is_empty() {
                    let redirect = Arc::new(postcard::to_allocvec(&Reply::Redirect(id))?);
                    for (_, waiter) in std::mem::take(&mut ordinary_waiters)
                        .into_iter()
                        .chain(std::mem::take(&mut observer_waiters))
                    {
                        let _ = waiter.send(redirect.clone());
                    }
                    window_state = if req.mode == AveragingMode::Normal {
                        Some(Matchmaker::new(req.clone())?)
                    } else {
                        None
                    };
                }
                let redirect = Arc::new(postcard::to_allocvec(&Reply::Redirect(id))?);
                while let Ok(join) = route.rx.try_recv() {
                    let _ = join.reply.send(redirect.clone());
                }
                if Instant::now() >= by {
                    excluded.insert(id);
                    break;
                }
                let joining = request(net, &req, id);
                tokio::pin!(joining);
                let result = loop {
                    tokio::select! {
                        biased;
                        reply = timeout_at(by, &mut joining) => break reply,
                        Some(join) = route.rx.recv() => { let _ = join.reply.send(redirect.clone()); }
                    }
                };
                match result {
                    Ok(Ok((Reply::Formed(group), _))) => {
                        if is_observer {
                            return Ok(None);
                        }
                        if group
                            .validate_for_flow(&req, id, local, req.limits, ExchangeFlow::Legacy)
                            .is_err()
                        {
                            excluded.insert(id);
                            break;
                        }
                        if group.ordered_peers.iter().any(|(p, _)| net.is_banned(p)) {
                            excluded.insert(id);
                            break;
                        }
                        return Ok(Some(d.reserve(group, local, ExchangeFlow::Legacy).await?));
                    }
                    Ok(Ok((Reply::Formed2C(group), used_capable))) => {
                        if !used_capable
                            || group
                                .validate_for_flow(&req, id, local, req.limits, ExchangeFlow::Paced)
                                .is_err()
                        {
                            excluded.insert(id);
                            break;
                        }
                        if group.ordered_peers.iter().any(|(p, _)| net.is_banned(p)) {
                            excluded.insert(id);
                            break;
                        }
                        return Ok(Some(d.reserve(group, local, ExchangeFlow::Paced).await?));
                    }
                    Ok(Ok((Reply::NoReducers | Reply::SoloSkip, _))) => return Ok(None),
                    Ok(Ok((Reply::Rejected(_), _))) => return Ok(None),
                    Ok(Ok((Reply::Redirect(next), _))) if next < id => {
                        redirected = Some(next);
                        continue;
                    }
                    Ok(Ok((Reply::Pending | Reply::Redirect(_), _))) => {
                        sleep_until(by.min(Instant::now() + delay)).await;
                        delay = (2 * delay).min(Duration::from_millis(200));
                        continue;
                    }
                    _ => {
                        excluded.insert(id);
                        break;
                    }
                }
            }
            let mm = window_state
                .as_mut()
                .context("ineligible local matchmaker")?;
            ordinary_waiters.retain(|peer, reply| {
                let live = !reply.is_closed() && !net.is_banned(peer);
                if !live {
                    mm.withdraw(peer);
                }
                live
            });
            observer_waiters.retain(|peer, reply| {
                let live = !reply.is_closed() && !net.is_banned(peer);
                if !live {
                    mm.withdraw(peer);
                }
                live
            });
            let cohort_complete = cohort.as_ref().is_some_and(|ids| {
                let mut expected: BTreeSet<PeerId> = ids.clone();
                expected.insert(local);
                mm.ordinary_ids() == expected
            });
            if cohort_complete
                || mm.members() == req.limits.max_members as usize
                || Instant::now() >= seal_at
            {
                let group_id = net.next_group_id();
                let live_obs = net.live_observers();
                let sealed = window_state
                    .take()
                    .unwrap()
                    .seal_with_live(group_id, &live_obs)?;
                let reply_bytes = Arc::new(postcard::to_allocvec(&sealed.reply)?);
                let skip_bytes = Arc::new(postcard::to_allocvec(&Reply::SoloSkip)?);
                let reservation = match sealed.reply {
                    Reply::Formed(g) => Some(d.reserve(g, local, ExchangeFlow::Legacy).await?),
                    Reply::Formed2C(g) => Some(d.reserve(g, local, ExchangeFlow::Paced).await?),
                    _ => None,
                };
                for excluded_obs in sealed.excluded_observers {
                    if let Some(w) = observer_waiters.remove(&excluded_obs) {
                        let _ = w.send(skip_bytes.clone());
                    }
                }
                for (peer, waiter) in ordinary_waiters.into_iter().chain(observer_waiters) {
                    if sealed.selected.contains(&peer) {
                        let _ = waiter.send(reply_bytes.clone());
                    } else {
                        let _ = waiter.send(skip_bytes.clone());
                    }
                }
                return Ok(reservation);
            }
            tokio::select! {
                biased;
                Some(inbound) = route.rx.recv() => {
                    let id = inbound.req.peer_id;
                    let req_mode = inbound.req.mode;
                    if net.is_banned(&id) {
                        let _ = inbound.reply.send(Arc::new(postcard::to_allocvec(&Reply::Rejected(Reason::Banned))?));
                    } else if inbound.reply.is_closed() {
                        // dropped waiter
                    } else if req_mode == AveragingMode::Observer && !net.live_observers().contains(&id) {
                        // Gossip lag: Observer not yet visible with matching signed mode in live table.
                        let _ = inbound.reply.send(Arc::new(postcard::to_allocvec(&Reply::Pending)?));
                    } else {
                        match mm.add_request_with_caps(inbound.req, id, inbound.capable) {
                            Ok(AdmissionOutcome::Admitted) => {
                                if req_mode == AveragingMode::Observer {
                                    observer_waiters.insert(id, inbound.reply);
                                } else {
                                    ordinary_waiters.insert(id, inbound.reply);
                                }
                            }
                            Ok(AdmissionOutcome::ObserverCapacityFull) => {
                                let _ = inbound.reply.send(Arc::new(postcard::to_allocvec(&Reply::SoloSkip)?));
                            }
                            Err(_) => {
                                let _ = inbound.reply.send(Arc::new(postcard::to_allocvec(&Reply::Rejected(Reason::Incompatible))?));
                            }
                        }
                    }
                }
                _ = sleep_until(seal_at) => {},
                ok = changes.changed() => if !ok { return Ok(None); },
            }
        }
        if i < 2 {
            sleep(Duration::from_millis(100 << i)).await;
        }
    }
    Ok(None)
}

/// Aggregate counters retained even if another stream fails.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct TransferStats {
    /// Successfully sent codec bytes excluding codec headers.
    pub payload_bytes: u64,
    /// Equivalent FP32 bytes for those same writes.
    pub raw_fp32_bytes: u64,
    /// Sent contribution payload bytes.
    pub contributions: u64,
    /// Sent mean payload bytes.
    pub replies: u64,
    /// Data prefix, evidence and codec header bytes.
    pub framing: u64,
    /// Completed outbound ReduceOpen and Ready controls including length prefixes.
    pub control_bytes: u64,
    /// Chunks never validated locally, excluding explicit zero-weight replies.
    pub missing_chunks: usize,
    /// Validated zero-denominator responses, distinct from missing chunks.
    pub noop_chunks: usize,
    /// True when the absolute execution deadline ended the transfer.
    pub deadline_elapsed: bool,
    /// Actual data stream bytes, including partial writes.
    pub written: u64,
    /// Complete received encoded payload bytes.
    pub received: u64,
    /// Retired inbound contributors.
    pub retired_senders: usize,
    /// Failed remote reducers.
    pub retired_reducers: usize,
    /// Sender contributions rejected by SENTINEL anomaly screening.
    pub sentinel_rejected_senders: usize,
    /// Sender frames flagged in monitoring mode, including malformed frames.
    #[serde(default)]
    pub sentinel_monitored_senders: usize,
    /// Returned means flagged in monitoring mode, including malformed frames.
    #[serde(default)]
    pub sentinel_monitored_means: usize,
    /// Reducer means rejected by SENTINEL, distinct from zero denominators.
    pub sentinel_rejected_means: usize,
    /// Bytes received over optional Observer `FollowOpen` streams.
    #[serde(default)]
    pub follower_bytes: u64,
    /// Number of optional Observer `FollowOpen` reducer streams opened.
    #[serde(default)]
    pub follower_streams: usize,
}

type Stats = Arc<Mutex<TransferStats>>;
enum Slot {
    Mean {
        values: Vec<f32>,
        evidence: Option<Evidence>,
    },
    ZeroDenominator,
    SentinelRejected,
}
type Slots = Arc<Mutex<Vec<Option<Slot>>>>;

pub(super) struct Exchange<N: SpartaNet> {
    pub(super) net: N,
    pub(super) group: Arc<GroupInfo>,
    pub(super) flow: ExchangeFlow,
    pub(super) clock: RoundClock,
    pub(super) local: PeerId,
    pub(super) weight: u64,
    snapshot: Arc<Snapshot>,
    sentinel: Arc<Mutex<SentinelGate>>,
    pub(super) stats: Stats,
    slots: Slots,
    follow: Option<Arc<FollowRoute>>,
    publish_fence: Option<PublishFenceToken>,
}

/// Authenticated origin of a frame, including the deadline for reporting faults.
#[derive(Clone, Copy)]
struct Source {
    peer: PeerId,
    chunk: u32,
    reply: bool,
    by: Instant,
}

impl<N: SpartaNet> Exchange<N> {
    pub(super) fn budget(&self) -> &ByteBudget {
        &self.net.dispatcher().budget
    }

    /// Synchronously enforces the generation-qualified publication fence before dispatching
    /// any weight/mean payload onto the network (ADR 011 P0-04).
    #[inline]
    fn check_publish_fence(&self) -> Result<()> {
        if let Some(tok) = self.publish_fence.as_ref()
            && !tok.is_valid()
        {
            return Err(anyhow::Error::new(PublishFencedError));
        }
        Ok(())
    }
    pub(super) fn ordinal(&self, id: PeerId) -> usize {
        self.group
            .ordered_peers
            .binary_search_by_key(&id, |p| p.0)
            .unwrap()
    }
    /// Ignore late jobs and frames from streams invalidated during decoding.
    fn current(&self, src: Source) -> bool {
        Instant::now() < src.by.min(self.clock.deadline)
            && self.net.is_active()
            && !self.net.is_banned(&src.peer)
    }

    /// Commit all gate decisions, diagnostics and votes on the owning task.
    fn screen(&self, src: Source, score: Option<SignalScore>) -> Result<bool> {
        let (mode, decision) = {
            let mut gate = self.sentinel.lock().unwrap();
            ensure!(self.current(src), "frame no longer eligible");
            let kind = if src.reply {
                FaultKind::MeanAnomaly
            } else {
                FaultKind::ContributionAnomaly
            };
            let decision = match score {
                Some(score) => gate.classify_frame(src.peer, kind, src.chunk, score),
                None => gate.classify_malformed(),
            };
            (gate.config().mode, decision)
        };
        self.report(src, mode, decision);
        Ok(decision.accept)
    }

    /// Count flagged frames by direction and publish only gate-authorized votes.
    fn report(&self, src: Source, mode: SentinelMode, decision: GateDecision) {
        if !decision.flagged {
            return;
        }
        {
            let mut stats = self.stats.lock().unwrap();
            match (mode, src.reply) {
                (SentinelMode::Monitor, true) => stats.sentinel_monitored_means += 1,
                (SentinelMode::Monitor, false) => stats.sentinel_monitored_senders += 1,
                (SentinelMode::Enforce, true) => stats.sentinel_rejected_means += 1,
                (SentinelMode::Enforce, false) => stats.sentinel_rejected_senders += 1,
                (SentinelMode::Off, _) => {}
            }
        }
        if let Some(detail) = decision.accuse {
            let key = self.group.key();
            self.net.accuse(Accusation {
                accuser: self.local,
                target: src.peer,
                run_id: key.run_id,
                stage_id: key.stage_id,
                round: key.round,
                group_id: key.group_id,
                chunk: src.chunk,
                kind: detail.kind,
                score: detail.score,
                threshold: detail.threshold,
            });
        }
    }

    /// Only invalid frame contents are attributable to a peer. Transport failures,
    /// exhausted budgets and cancelled CPU jobs bypass this path.
    fn validate<T>(&self, src: Source, result: Result<T>) -> Result<T> {
        if result.is_err() {
            self.screen(src, None)?;
            if src.reply && self.sentinel.lock().unwrap().config().mode == SentinelMode::Enforce {
                self.record(src.chunk, Slot::SentinelRejected)?;
            }
        }
        result
    }

    /// A trailing byte is a framing violation. A reset or loss is a transport failure.
    async fn end_of_frames(&self, src: Source, rx: &mut RecvGuard<N::Recv>) -> Result<()> {
        if rx.stream().read(&mut [0]).await?.is_some() {
            return self.validate(src, Err(anyhow::anyhow!("trailing stream bytes")));
        }
        rx.0.take();
        Ok(())
    }

    /// Decode and score without transferring any authority to the blocking worker.
    async fn decode(
        &self,
        src: Source,
        frame: Leased<Frame>,
        weight: u64,
    ) -> Result<Option<Leased<Vec<f32>>>> {
        let codec = self.group.codec;
        let range = self.group.elem_range(src.chunk);
        let snapshot = self.snapshot.clone();
        let score = (src.reply || weight > 0)
            && self.sentinel.lock().unwrap().config().mode != SentinelMode::Off;
        let decoded = self
            .cpu(move || {
                let values = codec::decode(&frame.data.bytes, range.len(), codec);
                let result = values.and_then(|values| {
                    let summary = score
                        .then(|| SignalScore::compare(&values, &snapshot.values()[range]))
                        .transpose()?;
                    Ok((
                        Leased {
                            data: values,
                            lease: frame.lease,
                        },
                        summary,
                    ))
                });
                Ok(result)
            })
            .await?;
        let (values, summary) = self.validate(src, decoded)?;
        ensure!(self.current(src), "frame no longer eligible");
        if let Some(summary) = summary
            && !self.screen(src, Some(summary))?
        {
            return Ok(None);
        }
        Ok(Some(values))
    }

    fn record(&self, k: u32, slot: Slot) -> Result<()> {
        let mut slots = self.slots.lock().unwrap();
        ensure!(slots[k as usize].is_none(), "duplicate result");
        if self.net.is_active() && Instant::now() < self.clock.deadline {
            slots[k as usize] = Some(slot);
        }
        Ok(())
    }

    pub(super) fn record_mean(
        &self,
        k: u32,
        values: Vec<f32>,
        evidence: Option<Evidence>,
    ) -> Result<()> {
        self.record(k, Slot::Mean { values, evidence })
    }

    pub(super) fn record_zero(&self, k: u32) -> Result<()> {
        self.record(k, Slot::ZeroDenominator)
    }

    async fn cpu<T: Send + 'static>(
        &self,
        job: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<T> {
        hook!(self.local, Point::Codec);
        #[cfg(feature = "test-hooks")]
        let local = self.local;
        self.net
            .run_cpu(move || {
                #[cfg(feature = "test-hooks")]
                if N::BLOCKING_CPU {
                    tokio::runtime::Handle::current().block_on(hit(local, Point::Start));
                }
                let result = job();
                #[cfg(feature = "test-hooks")]
                if N::BLOCKING_CPU {
                    tokio::runtime::Handle::current().block_on(hit(local, Point::Finish));
                }
                result
            })
            .await
    }
}

struct Frame {
    bytes: Vec<u8>,
    evidence: Option<Evidence>,
}

async fn write_data<N: SpartaNet>(
    e: &Exchange<N>,
    tx: &mut SendGuard<N::Send>,
    k: u32,
    frame: &Frame,
) -> Result<()> {
    e.check_publish_fence()?;
    let body = &frame.bytes;
    let kind = if body.is_empty() {
        2
    } else {
        u8::from(frame.evidence.is_some())
    };
    let mut prefix = [0u8; 57];
    prefix[0] = kind;
    prefix[1..5].copy_from_slice(&k.to_le_bytes());
    prefix[5..9].copy_from_slice(&(body.len() as u32).to_le_bytes());
    let size = if let Some(proof) = frame.evidence {
        prefix[9..41].copy_from_slice(&proof.positive);
        prefix[41..].copy_from_slice(&proof.weight_sum.to_le_bytes());
        57
    } else {
        9
    };
    for mut buf in [&prefix[..size], body.as_slice()] {
        #[cfg(feature = "test-hooks")]
        if kind == 0 && buf.len() == body.len() && body.len() > 9 {
            e.check_publish_fence()?;
            let cut = body.len().div_ceil(2);
            tx.stream().write_all(&buf[..cut]).await?;
            e.stats.lock().unwrap().written += cut as u64;
            hook!(e.local, Point::Upload(k));
            buf = &buf[cut..];
        }
        while !buf.is_empty() {
            e.check_publish_fence()?;
            let sent = tx.stream().write(buf).await?;
            ensure!(sent > 0, "short write");
            e.stats.lock().unwrap().written += sent as u64;
            buf = &buf[sent..];
        }
    }
    let mut stats = e.stats.lock().unwrap();
    stats.framing += size as u64;
    if !body.is_empty() {
        let payload = (body.len() - 9) as u64;
        stats.payload_bytes += payload;
        stats.raw_fp32_bytes += 4 * e.group.elem_range(k).len() as u64;
        stats.framing += 9;
        if kind == 0 {
            stats.contributions += payload;
        } else {
            stats.replies += payload;
        }
    }
    Ok(())
}

async fn read_data<N: SpartaNet>(
    e: &Exchange<N>,
    rx: &mut RecvGuard<N::Recv>,
    src: Source,
) -> Result<Option<Leased<Frame>>> {
    let Source {
        chunk: k, reply, ..
    } = src;
    hook!(e.local, Point::Prefix(k));
    let mut prefix = [0; 9];
    rx.stream().read_exact(&mut prefix).await?;
    let size = u32::from_le_bytes(prefix[5..9].try_into()?) as usize;
    e.validate(
        src,
        (|| {
            ensure!(
                u32::from_le_bytes(prefix[1..5].try_into()?) == k,
                "wrong global chunk index"
            );
            if reply && prefix[0] == 2 {
                ensure!(e.weight == 0 && size == 0, "invalid NoOp");
            } else {
                ensure!(prefix[0] == u8::from(reply), "wrong data direction");
                ensure!(
                    (9..=codec::encoded_bound(e.group.elem_range(k).len(), e.group.codec)?)
                        .contains(&size),
                    "invalid frame size"
                );
            }
            Ok(())
        })(),
    )?;
    if prefix[0] == 2 {
        return Ok(None);
    }
    let evidence = if reply {
        let mut proof = Evidence::default();
        rx.stream().read_exact(&mut proof.positive).await?;
        let mut bytes = [0; 16];
        rx.stream().read_exact(&mut bytes).await?;
        proof.weight_sum = u128::from_le_bytes(bytes);
        e.validate(
            src,
            proof.validate_with_roster(&e.group.ordered_peers, e.ordinal(e.local), e.weight),
        )?;
        Some(proof)
    } else {
        None
    };
    let n = e.group.elem_range(k).len();
    let codec = e.group.codec;
    let mut header = [0; 9];
    rx.stream().read_exact(&mut header).await?;
    e.validate(src, codec::validate_header(&header, size, n, codec))?;
    let cost = BufferCost::new(n, codec)?;
    let lease = if reply {
        e.budget().reserve(Lane::Reply, cost.wire).await?
    } else {
        e.budget()
            .reserve(Lane::Contribution, cost.contribution)
            .await?
    };
    hook!(e.local, Point::Body(k));
    let mut bytes = vec![0; size];
    bytes[..9].copy_from_slice(&header);
    rx.stream().read_exact(&mut bytes[9..]).await?;
    e.stats.lock().unwrap().received += (size - 9) as u64;
    Ok(Some(Leased {
        data: Frame { bytes, evidence },
        lease,
    }))
}

async fn connect_reducer<N: SpartaNet>(
    e: &Exchange<N>,
    id: PeerId,
) -> Result<Stream<N::Send, N::Recv>> {
    hook!(e.local, Point::Address);
    let header = ReduceStreamHeader {
        key: e.group.key(),
        digest: e.group.digest_for(e.flow)?,
        sender: e.local,
        reducer: id,
        weight: e.weight,
    };
    let opening = match e.flow {
        ExchangeFlow::Legacy => Opening::ReduceOpen(header),
        ExchangeFlow::Paced => Opening::ReducePaced(header),
    };
    let data = postcard::to_allocvec(&opening)?;
    let mut delay = Duration::from_millis(25);
    loop {
        ensure!(
            e.net.is_active() && !e.net.is_banned(&id),
            "ineligible reducer"
        );
        let open_by = e.clock.initial();
        if let Ok(Ok(mut stream)) = timeout_at(open_by, open_stream(&e.net, id)).await {
            timeout_at(open_by, stream.tx.control(&data)).await??;
            e.stats.lock().unwrap().control_bytes += data.len() as u64 + 4;
            // In paced flow, after opening is accepted the reducer may wait for local
            // accumulator capacity until the group's hard deadline before sending Ack::Ready.
            let ack_by = match e.flow {
                ExchangeFlow::Legacy => open_by,
                ExchangeFlow::Paced => e.clock.deadline,
            };
            match timeout_at(ack_by, stream.rx.control(e.budget())).await?? {
                Ack::Ready => return Ok(stream),
                Ack::Rejected(r) => bail!("reduction rejected: {r:?}"),
                Ack::Pending => stream.finish().await?,
            }
        }
        sleep(delay).await;
        delay = (delay * 2).min(Duration::from_millis(200));
    }
}

async fn sender<N: SpartaNet>(e: &Exchange<N>, id: PeerId) -> Result<()> {
    e.check_publish_fence()?;
    let connect_by = match e.flow {
        ExchangeFlow::Legacy => e.clock.initial(),
        ExchangeFlow::Paced => e.clock.deadline,
    };
    let mut stream = timeout_at(connect_by, connect_reducer(e, id)).await??;
    let range = e.group.chunks_for_reducer(&id).unwrap();
    let first = range.start;
    let end = range.end;
    let codec = e.group.codec;
    let mut accepted_chunks = 0u32;
    let mut max_weight_sum = 0u128;
    for k in range {
        // In paced flow, chunks after `first` wait for an explicit per-chunk `Ack::Ready`
        // grant from the reducer (up to the hard deadline) before acquiring Write & uploading.
        if e.flow == ExchangeFlow::Paced && k > first {
            match timeout_at(e.clock.deadline, stream.rx.control(e.budget())).await?? {
                Ack::Ready => {}
                Ack::Rejected(r) => bail!("paced chunk {k} rejected: {r:?}"),
                Ack::Pending => bail!("unexpected Pending mid-stream at chunk {k}"),
            }
        }
        let write_by = match e.flow {
            ExchangeFlow::Legacy if k == first => e.clock.initial(),
            _ => e.clock.by(e.clock.s),
        };
        let write = async {
            let snapshot = e.snapshot.clone();
            let r = e.group.elem_range(k);
            let cost = BufferCost::new(r.len(), codec)?;
            let lease = e.budget().reserve(Lane::Write, cost.wire).await?;
            let frame = e
                .cpu(move || {
                    Ok(Leased {
                        lease,
                        data: Frame {
                            bytes: codec::encode(&snapshot.values()[r], codec)?,
                            evidence: None,
                        },
                    })
                })
                .await?;
            write_data(e, &mut stream.tx, k, &frame.data).await
        };
        timeout_at(write_by, write).await??;
        let by = e.clock.by(2 * e.clock.s);
        let read = async {
            let src = Source {
                peer: id,
                chunk: k,
                reply: true,
                by,
            };
            let frame = read_data(e, &mut stream.rx, src).await?;
            if k + 1 == end {
                e.end_of_frames(src, &mut stream.rx).await?;
            }
            ensure!(e.current(src), "late or banned reducer");
            let mut chunk_proof = None;
            let slot = if let Some(frame) = frame {
                let evidence = frame.data.evidence;
                match e.decode(src, frame, e.weight).await? {
                    Some(mean) => {
                        chunk_proof = evidence;
                        Slot::Mean {
                            values: mean.data,
                            evidence,
                        }
                    }
                    None => Slot::SentinelRejected,
                }
            } else {
                Slot::ZeroDenominator
            };
            e.record(k, slot)?;
            hook!(e.local, Point::Recorded(k));
            Ok::<_, anyhow::Error>(chunk_proof)
        };
        let chunk_proof = if k + 1 == end {
            hook!(e.local, Point::Fin);
            stream.tx.send_fin()?;
            timeout_at(by, async { tokio::try_join!(read, stream.tx.await_ack()) })
                .await??
                .0
        } else {
            timeout_at(by, read).await??
        };
        if let Some(proof) = chunk_proof
            && proof.weight_sum > 0
        {
            accepted_chunks = accepted_chunks.saturating_add(1);
            max_weight_sum = max_weight_sum.max(proof.weight_sum);
        }
    }
    if accepted_chunks > 0 && max_weight_sum > 0 && e.net.is_active() && !e.net.is_banned(&id) {
        let key = e.group.key();
        e.net.attest_work_receipt(ReceiptAttestation {
            attester: e.local,
            reducer: id,
            run_id: key.run_id,
            stage_id: key.stage_id,
            round: key.round,
            group_id: key.group_id,
            accepted_chunks,
            max_weight_sum,
        });
    }
    Ok(())
}

struct Participant<S: SendHalf, R: RecvHalf> {
    incoming: Incoming<S, R>,
    state: SenderState,
}
struct Submission<S: SendHalf, R: RecvHalf> {
    peer: Participant<S, R>,
    body: Leased<Frame>,
}
type Response = Arc<Leased<Frame>>;

async fn advance_legacy<N: SpartaNet>(
    e: &Exchange<N>,
    mut peer: Participant<N::Send, N::Recv>,
    k: u32,
    end: u32,
    response: Option<Response>,
) -> Result<Option<Submission<N::Send, N::Recv>>> {
    let stream = &mut peer.incoming.stream;
    if let Some(response) = response {
        let by = e.clock.by(e.clock.s);
        peer.state = SenderState::Replying(k - 1, by - e.clock.start);
        timeout_at(by, async {
            hook!(e.local, Point::Reply(k - 1));
            write_data(e, &mut stream.tx, k - 1, &response.data).await
        })
        .await??;
        drop(response);
        peer.state
            .on_write_done(k - 1, end, e.clock.by(e.clock.s) - e.clock.start)?;
        if k == end {
            stream.tx.send_fin()?;
            hook!(e.local, Point::Ack);
            timeout_at(by, stream.tx.await_ack()).await??;
            return Ok(None);
        }
    } else {
        peer.state.on_open(k)?;
        timeout_at(e.clock.initial(), async {
            hook!(e.local, Point::Ready);
            let ready = postcard::to_allocvec(&Ack::Ready)?;
            stream.tx.control(&ready).await?;
            e.stats.lock().unwrap().control_bytes += ready.len() as u64 + 4;
            Ok::<_, anyhow::Error>(())
        })
        .await??;
    }
    peer.state.begin_read(k)?;
    let by = e.clock.start + peer.state.next_deadline().unwrap();
    let body = timeout_at(by, async {
        let src = Source {
            peer: peer.incoming.header.sender,
            chunk: k,
            reply: false,
            by,
        };
        let frame = read_data(e, &mut stream.rx, src)
            .await?
            .context("missing contribution")?;
        if k + 1 == end {
            e.end_of_frames(src, &mut stream.rx).await?;
        }
        Ok::<_, anyhow::Error>(frame)
    })
    .await??;
    peer.state.validating(k)?;
    Ok(Some(Submission { peer, body }))
}

/// Paced per-chunk grant + contribution read: sends `Ack::Ready` only after the
/// reducer holds the chunk's `Accumulator` lease, then reads chunk `k`.
async fn grant_and_read_paced<N: SpartaNet>(
    e: &Exchange<N>,
    mut peer: Participant<N::Send, N::Recv>,
    k: u32,
    end: u32,
) -> Result<Submission<N::Send, N::Recv>> {
    let stream = &mut peer.incoming.stream;
    let grant_by = e.clock.by(e.clock.s);
    timeout_at(grant_by, async {
        hook!(e.local, Point::Ready);
        let ready = postcard::to_allocvec(&Ack::Ready)?;
        stream.tx.control(&ready).await?;
        e.stats.lock().unwrap().control_bytes += ready.len() as u64 + 4;
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    let read_by = e.clock.by(e.clock.s);
    peer.state.on_grant_sent(k, read_by - e.clock.start)?;
    peer.state.begin_read(k)?;
    let body = timeout_at(read_by, async {
        let src = Source {
            peer: peer.incoming.header.sender,
            chunk: k,
            reply: false,
            by: read_by,
        };
        let frame = read_data(e, &mut stream.rx, src)
            .await?
            .context("missing contribution")?;
        if k + 1 == end {
            e.end_of_frames(src, &mut stream.rx).await?;
        }
        Ok::<_, anyhow::Error>(frame)
    })
    .await??;
    peer.state.validating(k)?;
    Ok(Submission { peer, body })
}

/// Paced reply write: finishes sending chunk `k`'s mean and transitions sender to
/// `AwaitGrant(k + 1)` (or `Finished` + FIN/ACK on the last chunk) before the
/// reducer releases `Broadcast` and asks for the next chunk's `Accumulator`.
async fn write_reply_paced<N: SpartaNet>(
    e: &Exchange<N>,
    mut peer: Participant<N::Send, N::Recv>,
    k: u32,
    end: u32,
    response: Response,
) -> Result<Option<Participant<N::Send, N::Recv>>> {
    let stream = &mut peer.incoming.stream;
    let by = e.clock.by(e.clock.s);
    peer.state = SenderState::Replying(k, by - e.clock.start);
    timeout_at(by, async {
        hook!(e.local, Point::Reply(k));
        write_data(e, &mut stream.tx, k, &response.data).await
    })
    .await??;
    drop(response);
    peer.state.on_write_done_paced(k, end)?;
    if k + 1 == end {
        stream.tx.send_fin()?;
        hook!(e.local, Point::Ack);
        timeout_at(by, stream.tx.await_ack()).await??;
        return Ok(None);
    }
    Ok(Some(peer))
}

struct Accumulator {
    sum: Vec<f64>,
    proof: Evidence,
}
impl Accumulator {
    fn add(&mut self, j: usize, weight: u64, values: &[f32]) -> Result<()> {
        ensure!(values.len() == self.sum.len(), "wrong contribution size");
        // Finite f32 times u64, summed over at most 256 contributors, fits f64.
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "nonfinite contribution"
        );
        self.proof.add(j, weight)?;
        for (dst, &x) in self.sum.iter_mut().zip(values) {
            *dst += f64::from(x) * weight as f64;
        }
        Ok(())
    }
}

async fn reducer_paced<N: SpartaNet>(
    e: &Exchange<N>,
    mut inbox: mpsc::Receiver<Incoming<N::Send, N::Recv>>,
) -> Result<()> {
    let range = e
        .group
        .chunks_for_reducer(&e.local)
        .context("no local range")?;
    let (first, end) = (range.start, range.end);
    let mut pending = e.group.ordinary_peer_count().saturating_sub(1);
    let mut active_peers: Vec<Participant<N::Send, N::Recv>> = Vec::with_capacity(pending);

    // Collect all expected ordinary ReducePaced openings BEFORE acquiring the first
    // Accumulator lease so absent senders never hold the sole 4 MiB accumulator lane.
    while pending > 0 {
        tokio::select! {
            biased;
            Some(inbound) = inbox.recv() => {
                pending -= 1;
                let mut state = SenderState::AwaitOpen(e.clock.s);
                state.on_open_paced(first)?;
                active_peers.push(Participant { incoming: inbound, state });
            }
            _ = sleep_until(e.clock.initial()) => {
                e.stats.lock().unwrap().retired_senders += pending;
                pending = 0;
            }
        }
    }

    let codec = e.group.codec;
    let local = e.ordinal(e.local);
    let w = e.weight;
    let mut receipt_chunks = 0u32;
    let mut receipt_contributors: BTreeMap<PeerId, u64> = BTreeMap::new();
    let rejected_before = e.stats.lock().unwrap().sentinel_rejected_senders;

    for k in range {
        if Instant::now() >= e.clock.deadline {
            break;
        }
        let r = e.group.elem_range(k);
        let n = r.len();
        let cost = BufferCost::new(n, codec)?;
        let snapshot = e.snapshot.clone();

        // Acquire FIFO Accumulator lease ONCE per chunk; release before encoding reply / next chunk.
        let mut acc = Leased {
            lease: e
                .budget()
                .reserve(Lane::Accumulator, cost.accumulator)
                .await?,
            data: Accumulator {
                sum: vec![0.; n],
                proof: Evidence::default(),
            },
        };
        if Instant::now() >= e.clock.deadline {
            drop(acc);
            break;
        }
        acc = e
            .cpu(move || {
                acc.data.proof = Evidence::default();
                acc.data.proof.add(local, w)?;
                acc.data.sum.truncate(n);
                for (dst, &x) in acc.data.sum.iter_mut().zip(&snapshot.values()[r]) {
                    *dst = f64::from(codec.precision().quantize_f32(x)?) * w as f64;
                }
                Ok(acc)
            })
            .await?;

        let mut reads = FuturesUnordered::new();
        for peer in std::mem::take(&mut active_peers) {
            reads.push(grant_and_read_paced(e, peer, k, end));
        }
        let mut submitted = Vec::new();
        let mut queued = std::collections::VecDeque::<Submission<N::Send, N::Recv>>::new();
        let mut idle = Some(acc);
        let mut validating = FuturesUnordered::new();

        while !reads.is_empty() || !queued.is_empty() || !validating.is_empty() {
            if idle.is_some()
                && let Some(Submission { peer, body }) = queued.pop_front()
            {
                let acc = idle.take().unwrap();
                let sender_id = peer.incoming.header.sender;
                let j = e.ordinal(sender_id);
                let weight = peer.incoming.header.weight;
                let src = Source {
                    peer: sender_id,
                    chunk: k,
                    reply: false,
                    by: e.clock.deadline,
                };
                validating.push(async move {
                    let result = e.decode(src, body, weight).await;
                    (acc, peer, j, weight, result)
                });
            }
            tokio::select! {
                biased;
                Some(job) = validating.next(), if !validating.is_empty() => {
                    let (mut acc, mut peer, j, weight, decoded) = job;
                    let accepted = match decoded {
                        Ok(Some(values)) => acc.data.add(j, weight, &values.data).is_ok(),
                        Err(err) if err.downcast_ref::<tokio::task::JoinError>().is_some() => return Err(err),
                        _ => false,
                    };
                    idle = Some(acc);
                    if accepted {
                        peer.state.accept_chunk(k)?;
                        hook!(e.local, Point::Commit(k));
                        submitted.push(peer);
                    } else {
                        e.stats.lock().unwrap().retired_senders += 1;
                    }
                }
                Some(result) = reads.next(), if !reads.is_empty() => {
                    match result {
                        Ok(submission) => queued.push_back(submission),
                        Err(_) => e.stats.lock().unwrap().retired_senders += 1,
                    }
                }
            }
        }

        // Consuming helper moves the ENTIRE `Leased<Accumulator>` (both `sum` and `lease`)
        // into the CPU worker so `acc.lease` drops INSIDE the worker right after quantization
        // (and never early on async cancellation), BEFORE `Broadcast` admission (P0.1).
        fn quantize_owned(
            acc: Leased<Accumulator>,
            codec: crate::tch::WireCodec,
        ) -> Result<(Option<Vec<f32>>, Option<Evidence>)> {
            let Leased { data, lease } = acc;
            let proof = data.proof;
            let res = if proof.weight_sum > 0 {
                let values = data
                    .sum
                    .iter()
                    .map(|&v| {
                        codec
                            .precision()
                            .quantize_f32((v / proof.weight_sum as f64) as f32)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok((Some(values), Some(proof)))
            } else {
                Ok((None, None))
            };
            drop(data);
            drop(lease);
            res
        }

        let acc = idle.context("lost reducer accumulator")?;
        let (values_opt, evidence_opt) = e.cpu(move || quantize_owned(acc, codec)).await?;

        if Instant::now() >= e.clock.deadline {
            break;
        }

        // Only allocate follower Arc when a follower route actually exists, and avoid
        // cloning the ordinary mean by returning ownership alongside encoded bytes (P2.1).
        let follow_slot = e
            .follow
            .as_ref()
            .map(|_| match (&values_opt, evidence_opt) {
                (Some(vals), Some(ev)) => FollowSlot::Mean {
                    values: Arc::from(vals.as_slice()),
                    evidence: ev,
                },
                _ => FollowSlot::ZeroDenominator,
            });

        // Encode reply under Broadcast lane, returning both owned mean and encoded frame.
        let broadcast_lease = e.budget().reserve(Lane::Broadcast, cost.wire).await?;
        let (values_opt, response) = e
            .cpu(move || {
                let mut bytes = Vec::new();
                if let Some(ref vals) = values_opt {
                    codec::encode_into(vals, codec, &mut bytes)?;
                }
                Ok((
                    values_opt,
                    Arc::new(Leased {
                        lease: broadcast_lease,
                        data: Frame {
                            bytes,
                            evidence: evidence_opt,
                        },
                    }),
                ))
            })
            .await?;

        if Instant::now() >= e.clock.deadline {
            break;
        }

        let slot = match (values_opt, evidence_opt) {
            (Some(vals), Some(ev)) => Slot::Mean {
                values: vals,
                evidence: Some(ev),
            },
            _ => Slot::ZeroDenominator,
        };
        e.record(k, slot)?;
        if let (Some(route), Some(fslot)) = (&e.follow, follow_slot) {
            e.check_publish_fence()?;
            route.publish(k, fslot);
        }
        if let Some(proof) = response.data.evidence
            && proof.weight_sum > 0
        {
            receipt_chunks = receipt_chunks.saturating_add(1);
            if e.weight > 0 && proof.contains(local) {
                receipt_contributors.insert(e.local, e.weight);
            }
            for peer in &submitted {
                let sender_id = peer.incoming.header.sender;
                let pw = peer.incoming.header.weight;
                if pw > 0 && proof.contains(e.ordinal(sender_id)) {
                    receipt_contributors.insert(sender_id, pw);
                }
            }
        }

        let mut writes = FuturesUnordered::new();
        for peer in submitted {
            writes.push(write_reply_paced(e, peer, k, end, response.clone()));
        }
        // Drop producer's reference so Broadcast lease releases as soon as last writer finishes.
        drop(response);
        while let Some(res) = writes.next().await {
            match res {
                Ok(Some(peer)) => active_peers.push(peer),
                Ok(None) => {}
                Err(_) => e.stats.lock().unwrap().retired_senders += 1,
            }
        }
    }

    if receipt_chunks > 0 && !receipt_contributors.is_empty() && e.net.is_active() {
        let key = e.group.key();
        let rejected_senders = e
            .stats
            .lock()
            .unwrap()
            .sentinel_rejected_senders
            .saturating_sub(rejected_before) as u32;
        e.net.record_work_receipt(WorkReceipt {
            issuer: e.local,
            run_id: key.run_id,
            stage_id: key.stage_id,
            round: key.round,
            group_id: key.group_id,
            chunk_start: first,
            chunk_end: end,
            accepted_chunks: receipt_chunks,
            rejected_senders,
            contributors: receipt_contributors.into_iter().collect(),
        });
    }
    Ok(())
}

async fn reducer_legacy<N: SpartaNet>(
    e: &Exchange<N>,
    mut inbox: mpsc::Receiver<Incoming<N::Send, N::Recv>>,
) -> Result<()> {
    let range = e
        .group
        .chunks_for_reducer(&e.local)
        .context("no local range")?;
    let (first, end) = (range.start, range.end);
    let mut pending = e.group.ordinary_peer_count().saturating_sub(1);
    let mut operations = FuturesUnordered::new();
    let codec = e.group.codec;
    let mut previous: Option<Leased<Accumulator>> = None;
    let mut receipt_chunks = 0u32;
    let mut receipt_contributors: BTreeMap<PeerId, u64> = BTreeMap::new();
    let rejected_before = e.stats.lock().unwrap().sentinel_rejected_senders;
    for k in range {
        let r = e.group.elem_range(k);
        let n = r.len();
        let cost = BufferCost::new(n, codec)?;
        let snapshot = e.snapshot.clone();
        let local = e.ordinal(e.local);
        let w = e.weight;
        let mut acc = if let Some(old) = previous.take() {
            old
        } else {
            Leased {
                lease: e
                    .budget()
                    .reserve(Lane::Accumulator, cost.accumulator)
                    .await?,
                data: Accumulator {
                    sum: vec![0.; n],
                    proof: Evidence::default(),
                },
            }
        };
        acc = e
            .cpu(move || {
                acc.data.proof = Evidence::default();
                acc.data.proof.add(local, w)?;
                acc.data.sum.truncate(n);
                for (dst, &x) in acc.data.sum.iter_mut().zip(&snapshot.values()[r]) {
                    *dst = f64::from(codec.precision().quantize_f32(x)?) * w as f64;
                }
                Ok(acc)
            })
            .await?;
        let mut submitted = Vec::new();
        let mut queued = std::collections::VecDeque::<Submission<N::Send, N::Recv>>::new();
        let mut idle = Some(acc);
        let mut validating = FuturesUnordered::new();
        while pending > 0 || !operations.is_empty() || !queued.is_empty() || !validating.is_empty()
        {
            if idle.is_some()
                && let Some(Submission { peer, body }) = queued.pop_front()
            {
                let acc = idle.take().unwrap();
                let sender_id = peer.incoming.header.sender;
                let j = e.ordinal(sender_id);
                let weight = peer.incoming.header.weight;
                let src = Source {
                    peer: sender_id,
                    chunk: k,
                    reply: false,
                    by: e.clock.deadline,
                };
                validating.push(async move {
                    let result = e.decode(src, body, weight).await;
                    (acc, peer, j, weight, result)
                });
            }
            tokio::select! {
                biased;
                Some(job) = validating.next(), if !validating.is_empty() => {
                    let (mut acc, mut peer, j, weight, decoded) = job;
                    let accepted = match decoded {
                        Ok(Some(values)) => acc.data.add(j, weight, &values.data).is_ok(),
                        Err(err) if err.downcast_ref::<tokio::task::JoinError>().is_some() => return Err(err),
                        _ => false,
                    };
                    idle = Some(acc);
                    if accepted {
                        peer.state.accept_chunk(k)?;
                        hook!(e.local, Point::Commit(k));
                        submitted.push(peer);
                    } else {
                        e.stats.lock().unwrap().retired_senders += 1;
                    }
                }
                Some(result) = operations.next(), if !operations.is_empty() => {
                    match result {
                        Ok(Some(submission)) => queued.push_back(submission),
                        Err(_) => e.stats.lock().unwrap().retired_senders += 1,
                        Ok(None) => {}
                    }
                }
                Some(inbound) = inbox.recv(), if pending > 0 => {
                    pending -= 1;
                    let peer = Participant { incoming: inbound, state: SenderState::AwaitOpen(e.clock.s) };
                    operations.push(advance_legacy(e, peer, first, end, None));
                }
                _ = sleep_until(e.clock.initial()), if pending > 0 => {
                    e.stats.lock().unwrap().retired_senders += pending;
                    pending = 0;
                }
            }
        }
        let acc = idle.context("lost reducer accumulator")?;
        let lease = e.budget().reserve(Lane::Broadcast, cost.wire).await?;
        let (next, slot, response) = e
            .cpu(move || {
                let proof = acc.data.proof;
                let mut slot = Slot::ZeroDenominator;
                let mut bytes = vec![];
                let mut evidence = None;
                if proof.weight_sum > 0 {
                    let values = acc
                        .data
                        .sum
                        .iter()
                        .map(|&v| {
                            codec
                                .precision()
                                .quantize_f32((v / proof.weight_sum as f64) as f32)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    codec::encode_into(&values, codec, &mut bytes)?;
                    evidence = Some(proof);
                    slot = Slot::Mean { values, evidence };
                }
                let response = Arc::new(Leased {
                    lease,
                    data: Frame { bytes, evidence },
                });
                Ok((acc, slot, response))
            })
            .await?;
        previous = Some(next);
        if Instant::now() >= e.clock.deadline {
            break;
        }
        e.record(k, slot)?;
        if let Some(proof) = response.data.evidence
            && proof.weight_sum > 0
        {
            receipt_chunks = receipt_chunks.saturating_add(1);
            if e.weight > 0 && proof.contains(local) {
                receipt_contributors.insert(e.local, e.weight);
            }
            for peer in &submitted {
                let sender_id = peer.incoming.header.sender;
                let w = peer.incoming.header.weight;
                if w > 0 && proof.contains(e.ordinal(sender_id)) {
                    receipt_contributors.insert(sender_id, w);
                }
            }
        }
        for peer in submitted {
            operations.push(advance_legacy(e, peer, k + 1, end, Some(response.clone())));
        }
    }
    drop(previous);
    while let Some(result) = operations.next().await {
        if result.is_err() {
            e.stats.lock().unwrap().retired_senders += 1;
        }
    }
    if receipt_chunks > 0 && !receipt_contributors.is_empty() && e.net.is_active() {
        let key = e.group.key();
        let rejected_senders = e
            .stats
            .lock()
            .unwrap()
            .sentinel_rejected_senders
            .saturating_sub(rejected_before) as u32;
        e.net.record_work_receipt(WorkReceipt {
            issuer: e.local,
            run_id: key.run_id,
            stage_id: key.stage_id,
            round: key.round,
            group_id: key.group_id,
            chunk_start: first,
            chunk_end: end,
            accepted_chunks: receipt_chunks,
            rejected_senders,
            contributors: receipt_contributors.into_iter().collect(),
        });
    }
    Ok(())
}

/// Output of one partitioned AllReduce execution.
pub(crate) type Output = (Vec<Option<Vec<f32>>>, Vec<Option<Evidence>>, TransferStats);

/// Drives concurrent sender uploads and local reducer work (or Observer pulls) over any [`SpartaNet`].
pub(crate) async fn execute<N: SpartaNet>(
    net: &N,
    r: &mut Reservation<N::Send, N::Recv>,
    sentinel: Arc<Mutex<SentinelGate>>,
    snapshot: Arc<Snapshot>,
    weight: u64,
    publish_fence: Option<PublishFenceToken>,
) -> Result<Output> {
    ensure!(net.is_active(), "inactive stage");
    if let Some(tok) = publish_fence.as_ref()
        && !tok.is_valid()
    {
        return Err(anyhow::Error::new(PublishFencedError));
    }
    if let Some(route) = r.follow.as_ref() {
        route.set_publish_fence(publish_fence.clone());
    }
    let local_mode = net.local_mode();
    if local_mode == AveragingMode::Observer {
        ensure!(weight == 0, "observer cannot execute with nonzero weight");
    } else {
        sentinel.lock().unwrap().begin_round(r.group.round);
    }
    let count = r.group.total_chunks() as usize;
    // Keep `r.follow` armed inside `Reservation` throughout execution so any cancellation
    // drops `Reservation` and removes the follower route immediately (P0.6).
    let e = Exchange {
        net: net.clone(),
        group: r.group.clone(),
        flow: r.flow,
        clock: r.clock,
        local: r.id,
        weight,
        snapshot,
        sentinel,
        stats: Arc::default(),
        slots: Arc::new(Mutex::new((0..count).map(|_| None).collect())),
        follow: r.follow.clone(),
        publish_fence,
    };
    let operations = async {
        if local_mode == AveragingMode::Observer {
            let mut pulls = FuturesUnordered::new();
            for assignment in &e.group.chunk_ranges {
                pulls.push(follow::follow_reducer(&e, assignment.reducer));
            }
            while let Some(result) = pulls.next().await {
                if let Err(err) = result {
                    if err.downcast_ref::<tokio::task::JoinError>().is_some() {
                        return Err(err);
                    }
                    e.stats.lock().unwrap().retired_reducers += 1;
                }
            }
            return Ok::<_, anyhow::Error>(());
        }
        let mut work = FuturesUnordered::new();
        for assignment in &e.group.chunk_ranges {
            if assignment.reducer != e.local {
                work.push(sender(&e, assignment.reducer));
            }
        }
        let senders = async {
            while let Some(result) = work.next().await {
                if let Err(err) = result {
                    if err.downcast_ref::<tokio::task::JoinError>().is_some() {
                        return Err(err);
                    }
                    e.stats.lock().unwrap().retired_reducers += 1;
                }
            }
            Ok::<_, anyhow::Error>(())
        };
        let local = async {
            if let Some(rx) = r.rx.take() {
                match e.flow {
                    ExchangeFlow::Legacy => reducer_legacy(&e, rx).await?,
                    ExchangeFlow::Paced => reducer_paced(&e, rx).await?,
                }
            }
            Ok::<_, anyhow::Error>(())
        };
        tokio::try_join!(senders, local)?;
        Ok::<_, anyhow::Error>(())
    };
    let result = timeout_at(e.clock.deadline, operations).await;

    // Only disarm `r.follow` AFTER execution completes, handing off to a tracked grace task
    // on `budget` so shutdown awaits cleanup and cancellations never leak routes (P0.6).
    if let Some(route) = r.follow.take() {
        route.finish_producer();
        let dispatcher = r.dispatcher.clone();
        let key = (route.key, r.id);
        let grace_until = (Instant::now() + FOLLOW_UNOPENED_GRACE).min(route.deadline);
        r.dispatcher.budget.spawn_tracked(async move {
            tokio::select! {
                biased;
                _ = route.stop.cancelled() => {}
                _ = sleep_until(grace_until) => {
                    while route.active_readers() > 0
                        && !route.stop.is_cancelled()
                        && Instant::now() < route.deadline
                    {
                        tokio::select! {
                            biased;
                            _ = route.stop.cancelled() => break,
                            _ = sleep(Duration::from_millis(25)) => {}
                        }
                    }
                }
            }
            route.cancel();
            let mut fmap = dispatcher.followers.lock().unwrap();
            if fmap
                .get(&key)
                .is_some_and(|existing| Arc::ptr_eq(existing, &route))
            {
                fmap.remove(&key);
            }
        });
    }

    let mut stats = e.stats.lock().unwrap().clone();
    stats.deadline_elapsed = result.is_err() || Instant::now() >= e.clock.deadline;
    if let Ok(inner) = result {
        inner?;
    }
    let mut slots = e.slots.lock().unwrap();
    stats.missing_chunks = slots.iter().filter(|s| s.is_none()).count();
    stats.noop_chunks = slots
        .iter()
        .flatten()
        .filter(|s| matches!(s, Slot::ZeroDenominator))
        .count();
    let (means, evidence) = slots
        .drain(..)
        .map(|slot| match slot {
            Some(Slot::Mean { values, evidence }) => (Some(values), evidence),
            _ => (None, None),
        })
        .unzip();
    Ok((means, evidence, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        net::{
            protocol::{
                matchmaking::RoundLimits, progress::LocalProgress, sentinel::SentinelConfig,
            },
            sim::{FaultConfig, SimNetwork},
        },
        tch::{Sparta, WireCodec, WirePrecision},
    };

    /// Real frame parsing and decoding must agree on fault policy in both
    /// directions. A transport reset alone is never evidence of bad data.
    #[tokio::test(start_paused = true)]
    async fn malformed_headers_and_payloads_follow_mode() -> Result<()> {
        let store = tch::nn::VarStore::new(tch::Device::Cpu);
        let _weights = store.root().ones("weights", &[20]);
        let mut sparta = Sparta::new(&store, 1337)?;
        let local = [1; 32];
        let peer = [2; 32];
        let codec = WireCodec::Raw(WirePrecision::Fp32);
        let group = Arc::new(GroupInfo {
            group_id: [3; 16],
            leader: local,
            run_id: [4; 32],
            stage_id: 0,
            round: 1,
            layout_fingerprint: sparta.layout_fingerprint(),
            codec,
            partition_elems: 1,
            limits: RoundLimits::new(Duration::from_secs(3))?,
            ordered_peers: vec![
                (local, AveragingMode::Normal),
                (peer, AveragingMode::Normal),
            ],
            chunk_ranges: vec![],
        });
        for mode in [
            SentinelMode::Off,
            SentinelMode::Monitor,
            SentinelMode::Enforce,
        ] {
            for reply in [false, true] {
                for case in 0..5 {
                    let cfg = SentinelConfig {
                        mode,
                        ..Default::default()
                    };
                    let fabric = SimNetwork::new(1, group.run_id, 0, FaultConfig::default());
                    let node = fabric.add_node(local, LocalProgress::trainer(1.), cfg)?;
                    let e = Exchange {
                        net: node.net(),
                        group: group.clone(),
                        flow: ExchangeFlow::Legacy,
                        clock: RoundClock::new(&group)?,
                        local,
                        weight: 1,
                        snapshot: sparta.snapshot(group.snapshot_key())?,
                        sentinel: Arc::new(Mutex::new(SentinelGate::new(cfg)?)),
                        stats: Arc::default(),
                        slots: Arc::new(Mutex::new(vec![None])),
                        follow: None,
                        publish_fence: None,
                    };
                    let src = Source {
                        peer,
                        chunk: 0,
                        reply,
                        by: e.clock.deadline,
                    };
                    let mut bytes = codec::encode(&[1.], codec)?;
                    let mut evidence = Evidence::default();
                    evidence.add(0, 1)?;
                    let (tx, rx) = fabric.raw_pipe(peer, local, Duration::ZERO);
                    let (mut tx, mut rx) = e.net.dispatcher().guard(tx, rx);
                    match case {
                        0 => tx.stream().reset(1),
                        1 => tx.stream().write_all(&[9; 9]).await?,
                        _ => {
                            if case == 2 {
                                bytes[0] ^= 0xff;
                            } else if case == 3 {
                                bytes[9..].copy_from_slice(&f32::NAN.to_le_bytes());
                            }
                            write_data(
                                &e,
                                &mut tx,
                                0,
                                &Frame {
                                    bytes,
                                    evidence: reply.then_some(evidence),
                                },
                            )
                            .await?;
                        }
                    }
                    let frame = read_data(&e, &mut rx, src).await;
                    if case == 4 {
                        drop(frame?);
                        tx.stream().write_all(b"x").await?;
                        assert!(e.end_of_frames(src, &mut rx).await.is_err());
                    } else if case == 3 {
                        assert!(e.decode(src, frame?.unwrap(), 1).await.is_err());
                    } else {
                        assert!(frame.is_err());
                    }
                    let stats = e.stats.lock().unwrap().clone();
                    let monitored = usize::from(case != 0 && mode == SentinelMode::Monitor);
                    let rejected = usize::from(case != 0 && mode == SentinelMode::Enforce);
                    assert_eq!(node.ban_votes(&peer), rejected);
                    assert_eq!(
                        (
                            stats.sentinel_monitored_senders,
                            stats.sentinel_monitored_means
                        ),
                        if reply {
                            (0, monitored)
                        } else {
                            (monitored, 0)
                        }
                    );
                    assert_eq!(
                        (
                            stats.sentinel_rejected_senders,
                            stats.sentinel_rejected_means
                        ),
                        if reply { (0, rejected) } else { (rejected, 0) }
                    );
                    node.shutdown().await;
                    node.assert_invariants()?;
                }
            }
        }
        Ok(())
    }

    /// Scenario: Issue a `PublishFenceToken` for an open epoch (1), close the fence (epoch 2),
    /// and later reopen it after recovery (epoch 3) while issuing a fresh token for epoch 3.
    /// Guarantees: The stale epoch-1 token stays permanently invalid across close and reopen
    /// (preventing ABA dispatch leaks), while the fresh epoch-3 token is valid until revoked (P0-04).
    #[test]
    fn publish_fence_token_is_generation_qualified_across_reopen() {
        let epoch = Arc::new(std::sync::atomic::AtomicU64::new(1));
        let tok_gen1 = PublishFenceToken::new(epoch.clone(), 1);
        assert!(tok_gen1.is_valid());

        // Close fence -> epoch 2 (even): token invalid immediately.
        epoch.store(2, std::sync::atomic::Ordering::Release);
        assert!(!tok_gen1.is_valid());

        // Reopen fence -> epoch 3 (odd): stale epoch-1 token MUST stay invalid (no ABA!),
        // while a newly issued epoch-3 token is valid.
        epoch.store(3, std::sync::atomic::Ordering::Release);
        assert!(!tok_gen1.is_valid());
        let tok_gen3 = PublishFenceToken::new(epoch.clone(), 3);
        assert!(tok_gen3.is_valid());

        // Closing again -> epoch 4 invalidates epoch-3 token too.
        epoch.store(4, std::sync::atomic::Ordering::Release);
        assert!(!tok_gen3.is_valid());
    }
}
