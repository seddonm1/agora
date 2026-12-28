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
    io::{IrohRecv, IrohSend, MembershipWatch, RecvHalf, SendHalf, SpartaNet},
};
use crate::{
    net::protocol::{
        AveragingMode, PeerId,
        all_reduce::{BufferCost, Evidence, ReduceStreamHeader, SenderState},
        ledger::{ReceiptAttestation, WorkReceipt},
        matchmaking::{GroupInfo, JoinGroupReq, Matchmaker, MatchmakingReply as Reply, Reason},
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
    collections::{BTreeMap, HashMap, HashSet},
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
const ERR_CANCEL: u64 = 1;
const ERR_BANNED_CODE: iroh::endpoint::VarInt = iroh::endpoint::VarInt::from_u32(2);
const CONTROL: usize = 65536;
type MatchKey = (StageKey, u64);
type RouteKey = (RoundKey, PeerId);
#[cfg(feature = "test-hooks")]
type Attempts = Arc<std::sync::atomic::AtomicUsize>;

struct SendGuard<S: SendHalf>(Option<S>, #[cfg(feature = "test-hooks")] Attempts);
struct RecvGuard<R: RecvHalf>(Option<R>, #[cfg(feature = "test-hooks")] Attempts);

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
    fn stream(&mut self) -> &mut S {
        self.0.as_mut().unwrap()
    }
    fn send_fin(&mut self) -> Result<()> {
        self.stream().finish()?;
        Ok(())
    }
    async fn await_ack(&mut self) -> Result<()> {
        ensure!(
            self.stream().stopped().await?.is_none(),
            "peer stopped reading"
        );
        self.0.take();
        Ok(())
    }
    async fn control(&mut self, data: &[u8]) -> Result<()> {
        ensure!(data.len() <= CONTROL, "oversize control");
        self.stream()
            .write_all(&(data.len() as u32).to_le_bytes())
            .await?;
        self.stream().write_all(data).await?;
        Ok(())
    }
}

impl<R: RecvHalf> RecvGuard<R> {
    fn stream(&mut self) -> &mut R {
        self.0.as_mut().unwrap()
    }
    async fn expect_eof(&mut self) -> Result<()> {
        ensure!(
            self.stream().read(&mut [0]).await?.is_none(),
            "trailing stream bytes"
        );
        self.0.take();
        Ok(())
    }
    async fn control<T: DeserializeOwned>(&mut self, budget: &ByteBudget) -> Result<T> {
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

fn exact<T: DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    let (value, rest) = postcard::take_from_bytes(bytes)?;
    ensure!(rest.is_empty(), "trailing control bytes");
    Ok(value)
}

struct Stream<S: SendHalf, R: RecvHalf> {
    tx: SendGuard<S>,
    rx: RecvGuard<R>,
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
enum Opening {
    JoinGroup(JoinGroupReq),
    ReduceOpen(ReduceStreamHeader),
}

#[derive(Serialize, Deserialize)]
enum Ack {
    Ready,
    Pending,
    Rejected(Reason),
}

struct Join {
    req: JoinGroupReq,
    reply: oneshot::Sender<Arc<Vec<u8>>>,
}

struct Incoming<S: SendHalf, R: RecvHalf> {
    header: ReduceStreamHeader,
    stream: Stream<S, R>,
}

struct Inbox<S: SendHalf, R: RecvHalf> {
    tx: mpsc::Sender<Incoming<S, R>>,
    group: Arc<GroupInfo>,
    seen: HashSet<PeerId>,
}

/// Transport-agnostic SPARTA stream dispatcher, route registry, and byte budget.
pub struct SpartaDispatcher<S: SendHalf, R: RecvHalf> {
    matches: Mutex<HashMap<MatchKey, mpsc::Sender<Join>>>,
    reducers: Mutex<HashMap<RouteKey, Inbox<S, R>>>,
    connections: Arc<Semaphore>,
    inbound: Arc<Semaphore>,
    outbound: Arc<Semaphore>,
    banned: Mutex<HashSet<PeerId>>,
    pub(crate) budget: ByteBudget,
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
            connections: Arc::new(Semaphore::new(256)),
            inbound: Arc::new(Semaphore::new(512)),
            outbound: Arc::new(Semaphore::new(256)),
            banned: Mutex::default(),
            budget,
            stop: CancellationToken::new(),
            #[cfg(feature = "test-hooks")]
            resets: Arc::default(),
            #[cfg(feature = "test-hooks")]
            stops: Arc::default(),
        }
    }

    /// Marks `peer` banned so all subsequent `JoinGroup` and `ReduceOpen` streams
    /// from `peer` are rejected immediately with [`Reason::Banned`].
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
        let (tx, rx) = mpsc::channel(req.limits.max_members as usize);
        routes.insert(key, tx);
        Ok(MatchRoute {
            key,
            rx,
            dispatcher: self.clone(),
        })
    }

    /// Admits one inbound bidirectional stream from authenticated `remote`.
    pub(crate) async fn accept_stream(self: &Arc<Self>, remote: PeerId, pair: (S, R)) {
        let Ok(permit) = self.inbound.clone().try_acquire_owned() else {
            drop(self.guard(pair.0, pair.1));
            return;
        };
        let stream = Stream::new(pair, permit, self);
        let _ = timeout(Duration::from_secs(10), self.dispatch(remote, stream)).await;
    }

    async fn reserve(self: &Arc<Self>, g: GroupInfo, id: PeerId) -> Result<Reservation<S, R>> {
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
        let rx = if group.chunks_for_reducer(&id).is_some() {
            let key = (group.key(), id);
            let mut routes = self.reducers.lock().unwrap();
            ensure!(!routes.contains_key(&key), "duplicate reducer route");
            let (tx, rx) = mpsc::channel(group.ordered_peers.len());
            routes.insert(
                key,
                Inbox {
                    tx,
                    group: group.clone(),
                    seen: HashSet::new(),
                },
            );
            Some(rx)
        } else {
            None
        };
        Ok(Reservation {
            group,
            clock,
            dispatcher: self.clone(),
            rx,
            id,
        })
    }

    async fn dispatch(&self, remote: PeerId, mut stream: Stream<S, R>) -> Result<()> {
        match stream.rx.control(&self.budget).await? {
            Opening::JoinGroup(req) => {
                stream.rx.expect_eof().await?;
                let key = ((req.run_id, req.stage_id), req.round);
                let (tx, rx) = oneshot::channel();
                let route = self.matches.lock().unwrap().get(&key).cloned();
                let reply = if self.is_banned(&remote) {
                    Arc::new(postcard::to_allocvec(&Reply::Rejected(Reason::Banned))?)
                } else if req.peer_id != remote {
                    Arc::new(postcard::to_allocvec(&Reply::Rejected(Reason::Identity))?)
                } else if route.is_some_and(|r| r.try_send(Join { req, reply: tx }).is_ok()) {
                    tokio::select! {
                        biased;
                        _ = stream.tx.stream().stopped() => bail!("join requester disconnected"),
                        response = rx => response?,
                    }
                } else {
                    Arc::new(postcard::to_allocvec(&Reply::Pending)?)
                };
                stream.reply(&reply).await
            }
            Opening::ReduceOpen(header) => {
                let key = (header.key, header.reducer);
                let ack = if self.is_banned(&remote) {
                    Ack::Rejected(Reason::Banned)
                } else {
                    let mut routes = self.reducers.lock().unwrap();
                    match routes.get_mut(&key) {
                        None => Ack::Pending,
                        Some(r) if header.validate(&r.group, remote, header.reducer).is_err() => {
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
            }
        }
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
    pub clock: RoundClock,
    dispatcher: Arc<SpartaDispatcher<S, R>>,
    rx: Option<mpsc::Receiver<Incoming<S, R>>>,
    id: PeerId,
}

impl<S: SendHalf, R: RecvHalf> Drop for Reservation<S, R> {
    fn drop(&mut self) {
        self.dispatcher
            .reducers
            .lock()
            .unwrap()
            .remove(&(self.group.key(), self.id));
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
    fn initial(self) -> Instant {
        self.start + self.s
    }
    fn by(self, delay: Duration) -> Instant {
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

async fn open_stream<N: SpartaNet>(net: &N, id: PeerId) -> Result<Stream<N::Send, N::Recv>> {
    ensure!(!net.is_banned(&id), "peer is banned");
    let d = net.dispatcher();
    let permit = d.outbound.clone().acquire_owned().await?;
    let pair = net.open_bi(id).await?;
    Ok(Stream::new(pair, permit, d))
}

async fn request<N: SpartaNet>(net: &N, req: &JoinGroupReq, leader: PeerId) -> Result<Reply> {
    let mut stream = open_stream(net, leader).await?;
    stream
        .tx
        .control(&postcard::to_allocvec(&Opening::JoinGroup(req.clone()))?)
        .await?;
    stream.tx.send_fin()?;
    let read = async {
        let reply = stream.rx.control(&net.dispatcher().budget).await?;
        stream.rx.expect_eof().await?;
        Ok::<Reply, anyhow::Error>(reply)
    };
    Ok(tokio::try_join!(read, stream.tx.await_ack())?.0)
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
    hook!(local, Point::Election);
    let mut changes = net.membership_watch();
    let mut redirected = None;
    let cohort = net.local_cohort(req.round);

    for i in 0..3 {
        let by = end.min(Instant::now() + attempt);
        let seal_at = Instant::now() + window;
        let mut window_state = if req.mode == AveragingMode::Normal {
            Some(Matchmaker::new(req.clone())?)
        } else {
            None
        };
        let mut waiters =
            std::collections::BTreeMap::<PeerId, oneshot::Sender<Arc<Vec<u8>>>>::new();
        let mut delay = Duration::from_millis(25);
        loop {
            changes.mark_unchanged();
            let remotes = net.remotes();
            let hinted = redirected.take().filter(|peer| {
                !excluded.contains(peer) && !net.is_banned(peer) && remotes.ids.contains(peer)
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
                if !waiters.is_empty() {
                    let redirect = Arc::new(postcard::to_allocvec(&Reply::Redirect(id))?);
                    for (_, waiter) in std::mem::take(&mut waiters) {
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
                    Ok(Ok(Reply::Formed(group))) => {
                        group.validate_for(&req, id, local, req.limits)?;
                        if group.ordered_peers.iter().any(|(p, _)| net.is_banned(p)) {
                            excluded.insert(id);
                            break;
                        }
                        return Ok(Some(d.reserve(group, local).await?));
                    }
                    Ok(Ok(Reply::NoReducers | Reply::SoloSkip)) => return Ok(None),
                    Ok(Ok(Reply::Rejected(reason))) => bail!("join rejected: {reason:?}"),
                    Ok(Ok(Reply::Redirect(next))) if next < id => {
                        redirected = Some(next);
                        continue;
                    }
                    Ok(Ok(Reply::Pending | Reply::Redirect(_))) => {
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
            waiters.retain(|peer, reply| {
                let live = !reply.is_closed() && !net.is_banned(peer);
                if !live {
                    mm.withdraw(peer);
                }
                live
            });
            if cohort
                .as_ref()
                .is_some_and(|ids| mm.members() == ids.len() + 1)
                || mm.members() == req.limits.max_members as usize
                || Instant::now() >= seal_at
            {
                let group_id = net.next_group_id();
                let reply = window_state.take().unwrap().seal(group_id)?;
                let bytes = Arc::new(postcard::to_allocvec(&reply)?);
                let reservation = match reply {
                    Reply::Formed(g) => Some(d.reserve(g, local).await?),
                    _ => None,
                };
                for waiter in waiters.into_values() {
                    let _ = waiter.send(bytes.clone());
                }
                return Ok(reservation);
            }
            tokio::select! {
                biased;
                Some(inbound) = route.rx.recv() => {
                    let id = inbound.req.peer_id;
                    if !net.is_banned(&id)
                        && !inbound.reply.is_closed()
                        && mm.add_request(inbound.req, id).is_ok()
                    {
                        waiters.insert(id, inbound.reply);
                    } else {
                        let reason = if net.is_banned(&id) {
                            Reason::Banned
                        } else {
                            Reason::Incompatible
                        };
                        let _ = inbound.reply.send(Arc::new(postcard::to_allocvec(&Reply::Rejected(reason))?));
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

struct Exchange<N: SpartaNet> {
    net: N,
    group: Arc<GroupInfo>,
    clock: RoundClock,
    local: PeerId,
    weight: u64,
    snapshot: Arc<Snapshot>,
    sentinel: Arc<Mutex<SentinelGate>>,
    stats: Stats,
    slots: Slots,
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
    fn budget(&self) -> &ByteBudget {
        &self.net.dispatcher().budget
    }
    fn ordinal(&self, id: PeerId) -> usize {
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
            let cut = body.len().div_ceil(2);
            tx.stream().write_all(&buf[..cut]).await?;
            e.stats.lock().unwrap().written += cut as u64;
            hook!(e.local, Point::Upload(k));
            buf = &buf[cut..];
        }
        while !buf.is_empty() {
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
            (|| {
                proof.validate(e.group.ordered_peers.len(), e.ordinal(e.local), e.weight)?;
                ensure!(
                    e.group
                        .ordered_peers
                        .iter()
                        .enumerate()
                        .all(|(j, (_, mode))| *mode == AveragingMode::Normal || !proof.contains(j)),
                    "positive weight from ineligible member"
                );
                Ok(())
            })(),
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
        digest: e.group.digest()?,
        sender: e.local,
        reducer: id,
        weight: e.weight,
    };
    let data = postcard::to_allocvec(&Opening::ReduceOpen(header))?;
    let mut delay = Duration::from_millis(25);
    loop {
        ensure!(
            e.net.is_active() && !e.net.is_banned(&id),
            "ineligible reducer"
        );
        if let Ok(mut stream) = open_stream(&e.net, id).await {
            stream.tx.control(&data).await?;
            e.stats.lock().unwrap().control_bytes += data.len() as u64 + 4;
            match stream.rx.control(e.budget()).await? {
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
    let mut stream = timeout_at(e.clock.initial(), connect_reducer(e, id)).await??;
    let range = e.group.chunks_for_reducer(&id).unwrap();
    let first = range.start;
    let end = range.end;
    let codec = e.group.codec;
    let mut accepted_chunks = 0u32;
    let mut max_weight_sum = 0u128;
    for k in range {
        let write_by = if k == first {
            e.clock.initial()
        } else {
            e.clock.by(e.clock.s)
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

async fn advance<N: SpartaNet>(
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

async fn reducer<N: SpartaNet>(
    e: &Exchange<N>,
    mut inbox: mpsc::Receiver<Incoming<N::Send, N::Recv>>,
) -> Result<()> {
    let range = e
        .group
        .chunks_for_reducer(&e.local)
        .context("no local range")?;
    let (first, end) = (range.start, range.end);
    let mut pending = e.group.ordered_peers.len() - 1;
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
                    operations.push(advance(e, peer, first, end, None));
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
            operations.push(advance(e, peer, k + 1, end, Some(response.clone())));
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

/// Drives concurrent sender uploads and local reducer work over any [`SpartaNet`].
pub(crate) async fn execute<N: SpartaNet>(
    net: &N,
    r: &mut Reservation<N::Send, N::Recv>,
    sentinel: Arc<Mutex<SentinelGate>>,
    snapshot: Arc<Snapshot>,
    weight: u64,
) -> Result<Output> {
    ensure!(net.is_active(), "inactive stage");
    sentinel.lock().unwrap().begin_round(r.group.round);
    let count = r.group.total_chunks() as usize;
    let e = Exchange {
        net: net.clone(),
        group: r.group.clone(),
        clock: r.clock,
        local: r.id,
        weight,
        snapshot,
        sentinel,
        stats: Arc::default(),
        slots: Arc::new(Mutex::new((0..count).map(|_| None).collect())),
    };
    let operations = async {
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
                reducer(&e, rx).await?;
            }
            Ok::<_, anyhow::Error>(())
        };
        tokio::try_join!(senders, local)?;
        Ok::<_, anyhow::Error>(())
    };
    let result = timeout_at(e.clock.deadline, operations).await;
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
                        clock: RoundClock::new(&group)?,
                        local,
                        weight: 1,
                        snapshot: sparta.snapshot(group.snapshot_key())?,
                        sentinel: Arc::new(Mutex::new(SentinelGate::new(cfg)?)),
                        stats: Arc::default(),
                        slots: Arc::new(Mutex::new(vec![None])),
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
}
