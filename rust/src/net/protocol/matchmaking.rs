//! Weight-free joins and authenticated, canonical chunk assignments.
use super::{AveragingMode, GroupId, MAX_PEERS, PeerId, RunId, scheduling::RoundKey};
use crate::{
    core::all_reduce::partition::DEFAULT_CHUNK_ELEMS,
    tch::{SnapshotKey, WireCodec},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    time::Duration,
};

/// Maximum optional read-only [`AveragingMode::Observer`] peers admitted per group.
pub const MAX_GROUP_OBSERVERS: usize = 4;

/// Exchange wire flow negotiated at matchmaking seal time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExchangeFlow {
    /// Phase 1 legacy flow (`Formed` + `ReduceOpen`, no Observers).
    Legacy,
    /// Slice 2C paced per-chunk accumulator flow (`Formed2C` + `ReducePaced` + optional `FollowOpen`).
    Paced,
}

/// Admitted join metadata recorded inside a [`Matchmaker`] window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Admission {
    /// Authenticated participant mode.
    pub mode: AveragingMode,
    /// Advertised upload capacity in Mbps.
    pub bandwidth_mbps: f32,
    /// Whether this peer joined via `JoinCapable` (supports `Formed2C` / `ReducePaced`).
    pub capable: bool,
}

/// Outcome of [`Matchmaker::add_request_with_caps`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionOutcome {
    /// Peer was admitted into the leader's window (ordinary member or optional Observer waiter).
    Admitted,
    /// Optional Observer queue already reached [`MAX_GROUP_OBSERVERS`]; reply `SoloSkip` immediately.
    ObserverCapacityFull,
}

/// Sealed window result distinguishing selected members from excluded Observer waiters.
#[derive(Debug)]
pub struct SealedWindow {
    /// Reply sent to selected members of the formed group (or `SoloSkip` / `NoReducers`).
    pub reply: MatchmakingReply,
    /// Peer IDs that were admitted into the final formed group (empty on skip/no-reducers).
    pub selected: BTreeSet<PeerId>,
    /// Peer IDs that waited as optional Observers but were excluded (must receive `SoloSkip`).
    pub excluded_observers: Vec<PeerId>,
}

/// Negotiated bounds, all durations in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoundLimits {
    /// Maximum elements per frame.
    pub chunk_elems: u32,
    /// Maximum roster length.
    pub max_members: u16,
    /// Initial sender and per-write deadline.
    pub sender_ms: u64,
    /// Absolute round budget including snapshot preparation.
    pub round_ms: u64,
}
impl RoundLimits {
    /// Derives the standard sender window and transport dimensions.
    pub fn new(timeout: Duration) -> Result<Self> {
        let round_ms = u64::try_from(timeout.as_millis())?;
        let limits = Self {
            chunk_elems: DEFAULT_CHUNK_ELEMS as u32,
            max_members: MAX_PEERS as u16,
            sender_ms: (round_ms / 3).min(30000),
            round_ms,
        };
        limits.validate()?;
        Ok(limits)
    }
    /// Rejects inconsistent or unsafe clocks and allocations.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=DEFAULT_CHUNK_ELEMS).contains(&(self.chunk_elems as usize))
                && (2..=MAX_PEERS).contains(&(self.max_members as usize)),
            "invalid group limits"
        );
        ensure!(
            self.round_ms <= 86400000 && self.sender_ms > 0 && self.sender_ms <= self.round_ms / 2,
            "invalid deadlines"
        );
        Ok(())
    }
    fn chunks(&self, n: u64) -> Result<u32> {
        self.validate()?;
        ensure!(
            n > 0 && n <= isize::MAX as u64 / 4,
            "invalid partition length"
        );
        Ok(u32::try_from(n.div_ceil(self.chunk_elems.into()))?)
    }
}
/// A peer advertises capacity independently of its still-live token balance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JoinGroupReq {
    /// Compatibility identity.
    pub run_id: RunId,
    /// Stage.
    pub stage_id: u16,
    /// Requested selector.
    pub round: u64,
    /// Authenticated requester.
    pub peer_id: PeerId,
    /// Nonnegative upload capacity.
    pub bandwidth_mbps: f32,
    /// Averaging role.
    pub mode: AveragingMode,
    /// Canonical layout.
    pub layout_fingerprint: [u8; 32],
    /// Full codec binding.
    pub codec: WireCodec,
    /// Selected scalar count.
    pub partition_elems: u64,
    /// Required agreement.
    pub limits: RoundLimits,
}
impl JoinGroupReq {
    /// Checks the request before opening a window.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.round > 0 && self.bandwidth_mbps.is_finite() && self.bandwidth_mbps >= 0.,
            "invalid join"
        );
        self.limits.chunks(self.partition_elems)?;
        Ok(())
    }
}
/// One nonempty half-open range of global chunk indices.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkAssignment {
    /// Serving Normal peer.
    pub reducer: PeerId,
    /// First assigned chunk.
    pub chunk_start: u32,
    /// Exclusive upper bound.
    pub chunk_end: u32,
}
fn bounded<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    de: D,
) -> Result<Vec<T>, D::Error> {
    struct List<T>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for List<T> {
        type Value = Vec<T>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded group entries")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut a: A) -> Result<Vec<T>, A::Error> {
            if a.size_hint().unwrap_or_default() > MAX_PEERS {
                return Err(serde::de::Error::custom("oversize roster"));
            }
            let mut out = vec![];
            while let Some(item) = a.next_element()? {
                if out.len() >= MAX_PEERS {
                    return Err(serde::de::Error::custom("oversize roster"));
                }
                out.push(item);
            }
            Ok(out)
        }
    }
    de.deserialize_seq(List(std::marker::PhantomData))
}
/// Validated, immutable agreement for one exchange.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupInfo {
    /// Ephemeral identifier.
    pub group_id: GroupId,
    /// Authenticated matchmaker.
    pub leader: PeerId,
    /// Training run.
    pub run_id: RunId,
    /// Pipeline stage.
    pub stage_id: u16,
    /// Selector.
    pub round: u64,
    /// Master layout.
    pub layout_fingerprint: [u8; 32],
    /// Wire encoding.
    pub codec: WireCodec,
    /// Partition length.
    pub partition_elems: u64,
    /// Agreed transport dimensions.
    pub limits: RoundLimits,
    /// Strictly sorted roster, also the contributor bitmap order.
    #[serde(deserialize_with = "bounded")]
    pub ordered_peers: Vec<(PeerId, AveragingMode)>,
    /// Exact disjoint covering ranges.
    #[serde(deserialize_with = "bounded")]
    pub chunk_ranges: Vec<ChunkAssignment>,
}
impl GroupInfo {
    /// Checks local identity and every binding for a legacy (`ExchangeFlow::Legacy`) group.
    pub fn validate_for(
        &self,
        req: &JoinGroupReq,
        leader: PeerId,
        local: PeerId,
        limits: RoundLimits,
    ) -> Result<()> {
        self.validate_for_flow(req, leader, local, limits, ExchangeFlow::Legacy)
    }

    /// Checks local identity, flow rules, role constraints, and every binding before reserving a route.
    pub fn validate_for_flow(
        &self,
        req: &JoinGroupReq,
        leader: PeerId,
        local: PeerId,
        limits: RoundLimits,
        flow: ExchangeFlow,
    ) -> Result<()> {
        req.validate()?;
        ensure!(
            self.leader == leader
                && req.peer_id == local
                && self.run_id == req.run_id
                && self.stage_id == req.stage_id
                && self.round == req.round
                && self.layout_fingerprint == req.layout_fingerprint
                && self.codec == req.codec
                && self.partition_elems == req.partition_elems
                && self.limits == limits
                && req.limits == limits,
            "incompatible plan"
        );
        let n = limits.chunks(self.partition_elems)?;
        let peers = &self.ordered_peers;
        let observer_count = peers
            .iter()
            .filter(|(_, m)| *m == AveragingMode::Observer)
            .count();
        match flow {
            ExchangeFlow::Legacy => {
                ensure!(
                    observer_count == 0 && req.mode != AveragingMode::Observer,
                    "legacy group cannot contain observers"
                );
            }
            ExchangeFlow::Paced => {
                ensure!(
                    observer_count <= MAX_GROUP_OBSERVERS,
                    "group exceeds maximum {MAX_GROUP_OBSERVERS} observers"
                );
            }
        }
        ensure!(
            (2..=limits.max_members as usize).contains(&peers.len())
                && peers.windows(2).all(|p| p[0].0 < p[1].0)
                && peers.contains(&(local, req.mode))
                && peers.contains(&(leader, AveragingMode::Normal)),
            "bad roster"
        );
        let mut cursor = 0;
        let mut seen = BTreeSet::new();
        for a in &self.chunk_ranges {
            ensure!(
                a.chunk_start == cursor
                    && cursor < a.chunk_end
                    && a.chunk_end <= n
                    && seen.insert(a.reducer)
                    && peers.contains(&(a.reducer, AveragingMode::Normal)),
                "bad reducer coverage"
            );
            cursor = a.chunk_end;
        }
        ensure!(cursor == n, "incomplete chunk coverage");
        Ok(())
    }

    /// Returns `true` if this group includes at least one optional `Observer` follower.
    pub fn has_observers(&self) -> bool {
        self.ordered_peers
            .iter()
            .any(|(_, m)| *m == AveragingMode::Observer)
    }

    /// Number of ordinary (`Normal` or `Client`) peers in the roster.
    pub fn ordinary_peer_count(&self) -> usize {
        self.ordered_peers
            .iter()
            .filter(|(_, m)| *m != AveragingMode::Observer)
            .count()
    }

    /// Unique round identifier for dispatch and rollback.
    pub fn key(&self) -> RoundKey {
        RoundKey {
            run_id: self.run_id,
            stage_id: self.stage_id,
            round: self.round,
            group_id: self.group_id,
        }
    }
    /// Exact local snapshot requirements.
    pub fn snapshot_key(&self) -> SnapshotKey {
        SnapshotKey {
            run: self.run_id,
            stage: self.stage_id,
            round: self.round,
            group: self.group_id,
            layout: self.layout_fingerprint,
            codec: self.codec,
            partition_elems: self.partition_elems as usize,
            chunk_elems: self.limits.chunk_elems as usize,
        }
    }
    /// Legacy digest bound to Phase 1 stream openings.
    pub fn digest(&self) -> Result<[u8; 32]> {
        Ok(*blake3::hash(&postcard::to_allocvec(self)?).as_bytes())
    }
    /// Flow-bound digest checked on every stream opening (`Legacy` vs `Paced`).
    pub fn digest_for(&self, flow: ExchangeFlow) -> Result<[u8; 32]> {
        match flow {
            ExchangeFlow::Legacy => self.digest(),
            ExchangeFlow::Paced => {
                let bytes = postcard::to_allocvec(self)?;
                let mut h = blake3::Hasher::new();
                h.update(b"agora-sparta-paced-v1");
                h.update(&bytes);
                Ok(*h.finalize().as_bytes())
            }
        }
    }
    /// Number of slots in a validated plan.
    pub fn total_chunks(&self) -> u32 {
        self.partition_elems
            .div_ceil(self.limits.chunk_elems as u64) as u32
    }
    /// Derives a canonical element range including the last partial frame.
    pub fn elem_range(&self, i: u32) -> Range<usize> {
        let start = i as usize * self.limits.chunk_elems as usize;
        start..(start + self.limits.chunk_elems as usize).min(self.partition_elems as usize)
    }
    /// Assigned global indices for one reducer.
    pub fn chunks_for_reducer(&self, id: &PeerId) -> Option<Range<u32>> {
        self.chunk_ranges
            .iter()
            .find(|a| &a.reducer == id)
            .map(|a| a.chunk_start..a.chunk_end)
    }
}
/// Typed response to a weight-free join.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MatchmakingReply {
    /// Try again before the current attempt expires.
    Pending,
    /// A lower eligible leader appeared.
    Redirect(PeerId),
    /// Incompatible or duplicate request.
    Rejected(Reason),
    /// Window expired without a second member (or Observer waiter excluded).
    SoloSkip,
    /// No eligible reducer.
    NoReducers,
    /// A single agreed legacy (Phase 1) plan.
    Formed(GroupInfo),
    /// A single agreed Slice 2C paced plan (`ReducePaced` + optional `FollowOpen`).
    Formed2C(GroupInfo),
}
/// Stable rejection codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Reason {
    /// Authenticated identity differs.
    Identity,
    /// Configuration or plan differs.
    Incompatible,
    /// Already admitted.
    Duplicate,
    /// Peer reached the organization ban quorum and is blocked.
    Banned,
}
/// A bounded leader window separating ordinary participants from optional Observer waiters.
pub struct Matchmaker {
    local: JoinGroupReq,
    members: BTreeMap<PeerId, Admission>,
    observers: BTreeMap<PeerId, f32>,
}
impl Matchmaker {
    /// Opens a window including its capable `Normal` leader.
    pub fn new(local: JoinGroupReq) -> Result<Self> {
        local.validate()?;
        ensure!(local.mode == AveragingMode::Normal, "leader is not normal");
        let members = BTreeMap::from([(
            local.peer_id,
            Admission {
                mode: local.mode,
                bandwidth_mbps: local.bandwidth_mbps,
                capable: true,
            },
        )]);
        Ok(Self {
            local,
            members,
            observers: BTreeMap::new(),
        })
    }
    /// Number of distinct admitted ordinary members (`Normal` + `Client`).
    pub fn members(&self) -> usize {
        self.members.len()
    }
    /// Sorted set of currently admitted ordinary peer IDs.
    pub fn ordinary_ids(&self) -> BTreeSet<PeerId> {
        self.members.keys().copied().collect()
    }
    /// Number of distinct admitted optional Observer waiters.
    pub fn observer_waiters(&self) -> usize {
        self.observers.len()
    }
    /// Admits a capable authenticated join once (convenience wrapper over `add_request_with_caps`).
    pub fn add_request(&mut self, req: JoinGroupReq, remote: PeerId) -> Result<()> {
        let outcome = self.add_request_with_caps(req, remote, true)?;
        ensure!(
            outcome == AdmissionOutcome::Admitted,
            "observer waitlist full"
        );
        Ok(())
    }
    /// Admits a compatible authenticated join once with explicit protocol capability.
    pub fn add_request_with_caps(
        &mut self,
        mut req: JoinGroupReq,
        remote: PeerId,
        capable: bool,
    ) -> Result<AdmissionOutcome> {
        req.validate()?;
        ensure!(
            req.peer_id == remote
                && !self.members.contains_key(&remote)
                && !self.observers.contains_key(&remote),
            "invalid or duplicate join"
        );
        if req.mode == AveragingMode::Observer {
            ensure!(capable, "legacy opening cannot admit observer");
        }
        let entry = Admission {
            mode: req.mode,
            bandwidth_mbps: req.bandwidth_mbps,
            capable,
        };
        req.peer_id = self.local.peer_id;
        req.mode = self.local.mode;
        req.bandwidth_mbps = self.local.bandwidth_mbps;
        ensure!(req == self.local, "incompatible join");

        if entry.mode == AveragingMode::Observer {
            if self.observers.len() >= MAX_GROUP_OBSERVERS {
                return Ok(AdmissionOutcome::ObserverCapacityFull);
            }
            self.observers.insert(remote, entry.bandwidth_mbps);
            return Ok(AdmissionOutcome::Admitted);
        }
        ensure!(
            self.members.len() < self.local.limits.max_members as usize,
            "group full"
        );
        self.members.insert(remote, entry);
        Ok(AdmissionOutcome::Admitted)
    }
    /// Withdraws a remote admission whose reply channel closed or peer was banned.
    pub(crate) fn withdraw(&mut self, peer: &PeerId) {
        if *peer != self.local.peer_id {
            self.members.remove(peer);
            self.observers.remove(peer);
        }
    }

    /// Seals this window treating all admitted Observer waiters as live.
    pub fn seal(self, group_id: GroupId) -> Result<MatchmakingReply> {
        let live: BTreeSet<PeerId> = self.observers.keys().copied().collect();
        Ok(self.seal_with_live(group_id, &live)?.reply)
    }

    /// Seals this window once, prioritizing ordinary members, filtering optional
    /// Observers against `live_observers`, selecting legacy `Formed` if any
    /// ordinary peer is legacy, and allocating chunks across `Normal` peers alone.
    pub fn seal_with_live(
        self,
        group_id: GroupId,
        live_observers: &BTreeSet<PeerId>,
    ) -> Result<SealedWindow> {
        let r = self.local;
        let all_ordinary_capable = self.members.values().all(|a| a.capable);
        let max_members = usize::from(r.limits.max_members);

        let mut selected_observers = Vec::new();
        let mut excluded_observers = Vec::new();
        if all_ordinary_capable {
            let room = max_members
                .saturating_sub(self.members.len())
                .min(MAX_GROUP_OBSERVERS);
            for id in self.observers.keys() {
                if live_observers.contains(id) && selected_observers.len() < room {
                    selected_observers.push(*id);
                } else {
                    excluded_observers.push(*id);
                }
            }
        } else {
            excluded_observers.extend(self.observers.keys().copied());
        }

        let total_selected = self.members.len() + selected_observers.len();
        if total_selected < 2 {
            excluded_observers.extend(selected_observers);
            return Ok(SealedWindow {
                reply: MatchmakingReply::SoloSkip,
                selected: BTreeSet::new(),
                excluded_observers,
            });
        }

        let n = r.limits.chunks(r.partition_elems)?;
        let normal: Vec<_> = self
            .members
            .iter()
            .filter(|(_, a)| a.mode == AveragingMode::Normal)
            .map(|(id, a)| (*id, f64::from(a.bandwidth_mbps)))
            .collect();
        let chunk_ranges = allocate_chunks(&normal, n, r.round)?;
        if chunk_ranges.is_empty() {
            excluded_observers.extend(selected_observers);
            return Ok(SealedWindow {
                reply: MatchmakingReply::NoReducers,
                selected: BTreeSet::new(),
                excluded_observers,
            });
        }

        let mut ordered_peers: Vec<(PeerId, AveragingMode)> = self
            .members
            .iter()
            .map(|(id, a)| (*id, a.mode))
            .chain(
                selected_observers
                    .iter()
                    .map(|id| (*id, AveragingMode::Observer)),
            )
            .collect();
        ordered_peers.sort_by_key(|(id, _)| *id);
        let selected: BTreeSet<PeerId> = ordered_peers.iter().map(|(id, _)| *id).collect();

        let flow = if all_ordinary_capable {
            ExchangeFlow::Paced
        } else {
            ExchangeFlow::Legacy
        };
        let group = GroupInfo {
            leader: r.peer_id,
            group_id,
            run_id: r.run_id,
            stage_id: r.stage_id,
            round: r.round,
            layout_fingerprint: r.layout_fingerprint,
            codec: r.codec,
            partition_elems: r.partition_elems,
            limits: r.limits,
            ordered_peers,
            chunk_ranges,
        };
        group.validate_for_flow(&r, r.peer_id, r.peer_id, r.limits, flow)?;
        let reply = match flow {
            ExchangeFlow::Legacy => MatchmakingReply::Formed(group),
            ExchangeFlow::Paced => MatchmakingReply::Formed2C(group),
        };
        Ok(SealedWindow {
            reply,
            selected,
            excluded_observers,
        })
    }
}
/// Distributes integer chunks across sorted normals, rotating ties each round.
pub fn allocate_chunks(
    normal: &[(PeerId, f64)],
    n: u32,
    round: u64,
) -> Result<Vec<ChunkAssignment>> {
    let count = normal.len();
    if count == 0 {
        return Ok(vec![]);
    }
    ensure!(
        n > 0
            && round > 0
            && count <= MAX_PEERS
            && normal.windows(2).all(|v| v[0].0 < v[1].0)
            && normal.iter().all(|v| v.1.is_finite() && v.1 >= 0.),
        "invalid allocation inputs"
    );
    let sum: f64 = normal.iter().map(|v| v.1).sum();
    ensure!(sum.is_finite(), "capacity overflow");
    let start = ((round - 1) % count as u64) as usize;
    let mut shares = vec![0u32; count];
    let mut fractions = vec![];
    let mut left = n;
    for (i, (_, capacity)) in normal.iter().enumerate() {
        let exact = f64::from(n)
            * if sum == 0. {
                1. / count as f64
            } else {
                capacity / sum
            };
        shares[i] = exact.floor() as u32;
        left = left.checked_sub(shares[i]).context("allocation overflow")?;
        if sum == 0. || *capacity > 0. {
            fractions.push((i, exact.fract()));
        }
    }
    fractions.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| ((a.0 + count - start) % count).cmp(&((b.0 + count - start) % count)))
    });
    ensure!(left as usize <= fractions.len(), "invalid rounding");
    for &(i, _) in fractions.iter().take(left as usize) {
        shares[i] += 1;
    }
    let mut cursor = 0;
    Ok(normal
        .iter()
        .zip(shares)
        .filter(|(_, len)| *len > 0)
        .map(|(entry, len)| {
            let chunk_start = cursor;
            cursor += len;
            ChunkAssignment {
                reducer: entry.0,
                chunk_start,
                chunk_end: cursor,
            }
        })
        .collect())
}

/// Maximum number of global chunks permitted in `agora/sparta/3` (ADR 012 §6.2).
pub const MAX_V3_CHUNKS: u32 = 65_536;
/// Maximum scalar elements per chunk in `agora/sparta/3` (ADR 012 §6.2).
pub const MAX_V3_CHUNK_ELEMS: u64 = 524_288;

/// Permutation-space scheduling slot index (`0..n`), non-interchangeable with [`GlobalChunkIndex`] (ADR 012 §6.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SlotIndex(pub u32);

/// Canonical global tensor chunk index (`0..n`), non-interchangeable with [`SlotIndex`] (ADR 012 §6.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GlobalChunkIndex(pub u32);

/// Half-open primary reducer slot assignment in permutation space (`[slot_start, slot_end)`) (ADR 012 §6.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotAssignment {
    /// Assigned baseline-eligible reducer.
    pub reducer: PeerId,
    /// Inclusive starting permutation slot.
    pub slot_start: SlotIndex,
    /// Exclusive ending permutation slot.
    pub slot_end: SlotIndex,
}

impl SlotAssignment {
    /// Number of assigned slots (`slot_end - slot_start`).
    #[inline]
    pub fn len(&self) -> u32 {
        self.slot_end.0.saturating_sub(self.slot_start.0)
    }

    /// Returns `true` if this assignment spans zero slots.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slot_end.0 <= self.slot_start.0
    }
}

/// Computes the unified ascending `agora/sparta/3` election rank key (ADR 012 §6.1):
/// `rank(p) = (BLAKE3("leader3\0" || run_id || view_digest || le16(stage_id) || le64(round) || p), p)`.
///
/// Defeats low-`PeerId` key grinding and must be used consistently across leader selection,
/// cohort hints, redirects, local step-down, and allocation ordering.
pub fn leader_rank_v3(
    run_id: RunId,
    view_digest: [u8; 32],
    stage_id: u16,
    round: u64,
    peer: PeerId,
) -> ([u8; 32], PeerId) {
    let mut h = blake3::Hasher::new();
    h.update(b"leader3\0");
    h.update(&run_id);
    h.update(&view_digest);
    h.update(&stage_id.to_le_bytes());
    h.update(&round.to_le_bytes());
    h.update(&peer);
    (*h.finalize().as_bytes(), peer)
}

/// Maximum election windows per matchmaking attempt before retrying fresh membership (ADR 012 §6.1).
pub const MAX_ELECTION_WINDOWS_V3: u8 = 3;
/// Initial exponential backoff (ms) when retrying fresh membership after window exhaustion (ADR 012 §6.1).
pub const ELECTION_BACKOFF_BASE_MS: u64 = 250;
/// Maximum exponential backoff (ms) when retrying fresh membership (ADR 012 §6.1).
pub const ELECTION_BACKOFF_CAP_MS: u64 = 5_000;

/// Redirect hint returned by a contacted peer during an `agora/sparta/3` election window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElectionRedirectV3 {
    /// Peer that issued the redirect.
    pub from: PeerId,
    /// Suggested better-ranked leader candidate.
    pub target: PeerId,
    /// Selector claimed by the redirect (must match the active attempt).
    pub selector: u64,
    /// Profile flag claimed by the redirect (`false` = Fresh, `true` = Standing).
    pub profile_standing: bool,
}

/// Terminal reason an `agora/sparta/3` election window closed without agreement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElectionWindowEnd {
    /// No eligible live baseline candidates remain unvisited.
    NoEligibleCandidates,
    /// Redirect referenced a peer already visited (self, failed, refused, or redirected-from).
    RepeatedOrVisitedRedirect,
    /// Redirect target did not strictly improve `leader_rank_v3` over the sender.
    NonImprovingRedirect,
    /// Redirect target is not a live eligible baseline or is locally unsafe (choked/graylisted).
    IneligibleOrUnsafeRedirect,
    /// Redirect selector or profile did not match this election attempt.
    RedirectContextMismatch,
    /// The common rank-minimum candidate is locally unsafe (choked/graylisted); refusing
    /// without silently electing a worse peer prevents cross-peer redirect bounce loops.
    LocallyRefused,
    /// The contacted candidate failed or refused this window.
    TargetRefusedOrFailed,
}

/// Next action emitted by [`ElectionAttemptV3`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElectionStepV3 {
    /// Contact `peer` as the candidate leader for this window.
    ContactLeader(PeerId),
    /// Act as leader for this window (self is the rank-minimum eligible baseline).
    LeadSelf,
    /// End the current window without bouncing; retry next window or back off if windows exhausted.
    EndWindow {
        /// Reason the window ended.
        reason: ElectionWindowEnd,
        /// `true` if all [`MAX_ELECTION_WINDOWS_V3`] windows have been spent and caller must
        /// wait `retry_backoff` before refreshing membership.
        exhausted_windows: bool,
        /// Exponential backoff duration (`250 ms` base, capped at `5 s`) for fresh membership retry.
        retry_backoff: Duration,
    },
}

/// Pure Sans-I/O `agora/sparta/3` election state machine enforcing one unified rank across
/// leader choice, cohort hints, redirects, and local step-down (ADR 012 §6.1).
///
/// Guarantees that a transient local choke on `L` cannot make peer `A` elect `M` while `M`
/// redirects to `L`, remembers all visited/redirected-from/failed/refused/hinted keys per
/// attempt, caps each attempt at 3 windows, and computes 250 ms..=5 s exponential backoff.
#[derive(Clone, Debug)]
pub struct ElectionAttemptV3 {
    run_id: RunId,
    view_digest: [u8; 32],
    stage_id: u16,
    round: u64,
    selector: u64,
    profile_standing: bool,
    self_peer: PeerId,
    self_eligible_baseline: bool,
    window_index: u8,
    retry_count: u32,
    visited: BTreeSet<PeerId>,
    current_target: Option<PeerId>,
}

impl ElectionAttemptV3 {
    /// Creates a new unified election attempt bound to `(run_id, view_digest, stage_id, round, selector, profile)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        run_id: RunId,
        view_digest: [u8; 32],
        stage_id: u16,
        round: u64,
        selector: u64,
        profile_standing: bool,
        self_peer: PeerId,
        self_eligible_baseline: bool,
    ) -> Self {
        Self {
            run_id,
            view_digest,
            stage_id,
            round,
            selector,
            profile_standing,
            self_peer,
            self_eligible_baseline,
            window_index: 0,
            retry_count: 0,
            visited: BTreeSet::new(),
            current_target: None,
        }
    }

    /// Computes exponential retry backoff: `min(5000, 250 * 2^retry_count)` ms (ADR 012 §6.1).
    pub fn backoff_for_retry(retry_count: u32) -> Duration {
        let shift = retry_count.min(10);
        let ms = ELECTION_BACKOFF_BASE_MS
            .saturating_mul(1u64 << shift)
            .min(ELECTION_BACKOFF_CAP_MS);
        Duration::from_millis(ms)
    }

    /// Current 0-based window index (`0..MAX_ELECTION_WINDOWS_V3`).
    #[inline]
    pub fn window_index(&self) -> u8 {
        self.window_index
    }

    /// Number of fresh-membership retry cycles started so far.
    #[inline]
    pub fn retry_count(&self) -> u32 {
        self.retry_count
    }

    /// Keys already visited, failed, refused, redirected-from, or hinted in this attempt.
    #[inline]
    pub fn visited(&self) -> &BTreeSet<PeerId> {
        &self.visited
    }

    /// Computes the common ascending rank key for `peer` in this election attempt.
    #[inline]
    pub fn rank(&self, peer: PeerId) -> ([u8; 32], PeerId) {
        leader_rank_v3(
            self.run_id,
            self.view_digest,
            self.stage_id,
            self.round,
            peer,
        )
    }

    fn end_window(&mut self, reason: ElectionWindowEnd) -> ElectionStepV3 {
        self.current_target = None;
        self.window_index = self.window_index.saturating_add(1);
        let exhausted_windows = self.window_index >= MAX_ELECTION_WINDOWS_V3;
        ElectionStepV3::EndWindow {
            reason,
            exhausted_windows,
            retry_backoff: Self::backoff_for_retry(self.retry_count),
        }
    }

    /// Selects the candidate leader for the current window from `live_eligible_baselines`
    /// (plus `self_peer` when `self_eligible_baseline`), optionally considering a `cohort_hint`.
    ///
    /// Soft local safety (`is_locally_safe`) gates participation ONLY and NEVER re-ranks
    /// the common election: if the unvisited rank-minimum leader `L` is locally unsafe, this
    /// refuses the window instead of contacting a worse-ranked peer `M` that would redirect to `L`.
    pub fn pick_window_target(
        &mut self,
        live_eligible_baselines: &BTreeSet<PeerId>,
        cohort_hint: Option<PeerId>,
        is_locally_safe: impl Fn(PeerId) -> bool,
    ) -> ElectionStepV3 {
        if self.window_index >= MAX_ELECTION_WINDOWS_V3 {
            return ElectionStepV3::EndWindow {
                reason: ElectionWindowEnd::NoEligibleCandidates,
                exhausted_windows: true,
                retry_backoff: Self::backoff_for_retry(self.retry_count),
            };
        }

        // Remember any cohort hint in `visited` if it is stale/ineligible/unsafe so it never loops.
        let mut unvisited: Vec<PeerId> = live_eligible_baselines
            .iter()
            .copied()
            .filter(|p| !self.visited.contains(p))
            .collect();
        if self.self_eligible_baseline
            && !self.visited.contains(&self.self_peer)
            && !live_eligible_baselines.contains(&self.self_peer)
        {
            unvisited.push(self.self_peer);
        }
        if unvisited.is_empty() {
            return self.end_window(ElectionWindowEnd::NoEligibleCandidates);
        }

        // Pick strict minimum by unified `leader_rank_v3`.
        let best = unvisited
            .into_iter()
            .min_by_key(|&p| self.rank(p))
            .expect("non-empty unvisited");

        // Validate optional cohort hint against the SAME unified rank: only prefer hint if it
        // matches `best` (never allow a stale hint to override a better-ranked live peer).
        if let Some(hint) = cohort_hint
            && hint != best
        {
            // Remember stale hint so a subsequent redirect to it cannot bounce.
            if !live_eligible_baselines.contains(&hint) || !is_locally_safe(hint) {
                self.visited.insert(hint);
            }
        }

        self.visited.insert(best);
        if best == self.self_peer {
            self.current_target = Some(self.self_peer);
            return ElectionStepV3::LeadSelf;
        }
        if !is_locally_safe(best) {
            return self.end_window(ElectionWindowEnd::LocallyRefused);
        }
        self.current_target = Some(best);
        ElectionStepV3::ContactLeader(best)
    }

    /// Processes a redirect returned by the currently contacted peer.
    ///
    /// Strictly requires matching `(selector, profile)`, strict `leader_rank_v3` improvement,
    /// an unvisited target, and a live eligible locally-safe target. Any repeated, worse, or
    /// locally unsafe redirect ends the window immediately without bouncing back (ADR 012 §6.1).
    pub fn on_redirect(
        &mut self,
        redir: ElectionRedirectV3,
        live_eligible_baselines: &BTreeSet<PeerId>,
        is_locally_safe: impl Fn(PeerId) -> bool,
    ) -> ElectionStepV3 {
        self.visited.insert(redir.from);
        if redir.selector != self.selector || redir.profile_standing != self.profile_standing {
            return self.end_window(ElectionWindowEnd::RedirectContextMismatch);
        }
        if self.rank(redir.target) >= self.rank(redir.from) {
            return self.end_window(ElectionWindowEnd::NonImprovingRedirect);
        }
        if self.visited.contains(&redir.target) {
            return self.end_window(ElectionWindowEnd::RepeatedOrVisitedRedirect);
        }
        let target_is_self = redir.target == self.self_peer && self.self_eligible_baseline;
        let target_live_eligible =
            target_is_self || live_eligible_baselines.contains(&redir.target);
        if !target_live_eligible || (!target_is_self && !is_locally_safe(redir.target)) {
            self.visited.insert(redir.target);
            return self.end_window(ElectionWindowEnd::IneligibleOrUnsafeRedirect);
        }
        self.visited.insert(redir.target);
        self.current_target = Some(redir.target);
        if target_is_self {
            ElectionStepV3::LeadSelf
        } else {
            ElectionStepV3::ContactLeader(redir.target)
        }
    }

    /// Records that the contacted candidate `peer` failed, timed out, or refused this window.
    pub fn on_target_failed_or_refused(&mut self, peer: PeerId) -> ElectionStepV3 {
        self.visited.insert(peer);
        self.end_window(ElectionWindowEnd::TargetRefusedOrFailed)
    }

    /// Resets per-attempt window state after waiting `retry_backoff` to retry with fresh membership.
    pub fn reset_for_fresh_membership(&mut self) {
        self.retry_count = self.retry_count.saturating_add(1);
        self.window_index = 0;
        self.visited.clear();
        self.current_target = None;
    }
}

/// Equal integer primary slot allocation for `agora/sparta/3` (ADR 012 §6.2).
///
/// Orders all `R` baseline-eligible roster Normals by [`leader_rank_v3`] and assigns
/// `q = n / R`, `r = n % R`, `count(i) = q + [i < r]` using checked `u128` arithmetic,
/// completely independent of self-reported `bandwidth_mbps`. Empty ranges (`n < R`) are omitted.
pub fn allocate_chunks_v3(
    baseline_normals: &[PeerId],
    n: u32,
    run_id: RunId,
    view_digest: [u8; 32],
    stage_id: u16,
    round: u64,
) -> Result<Vec<SlotAssignment>> {
    ensure!(
        (1..=MAX_V3_CHUNKS).contains(&n),
        "v3 chunk count {n} must be in 1..={MAX_V3_CHUNKS}"
    );
    ensure!(round > 0, "round must be >= 1");
    let r_count = baseline_normals.len();
    ensure!(
        (1..=MAX_PEERS).contains(&r_count),
        "baseline reducer count {r_count} must be in 1..={MAX_PEERS}"
    );

    let mut unique = BTreeSet::new();
    let mut ranked: Vec<(([u8; 32], PeerId), PeerId)> = Vec::with_capacity(r_count);
    for &peer in baseline_normals {
        ensure!(unique.insert(peer), "duplicate baseline reducer peer");
        ranked.push((
            leader_rank_v3(run_id, view_digest, stage_id, round, peer),
            peer,
        ));
    }
    ranked.sort_by_key(|a| a.0);

    let n128 = u128::from(n);
    let r128 = u128::try_from(r_count).context("reducer count overflow")?;
    let q = u32::try_from(n128 / r128).context("quotient overflow")?;
    let rem = usize::try_from(n128 % r128).context("remainder overflow")?;

    let mut out = Vec::with_capacity(r_count.min(n as usize));
    let mut cursor: u32 = 0;
    for (idx, (_, reducer)) in ranked.into_iter().enumerate() {
        let len = q
            .checked_add(u32::from(idx < rem))
            .context("slot length overflow")?;
        if len == 0 {
            continue;
        }
        let next = cursor.checked_add(len).context("slot cursor overflow")?;
        out.push(SlotAssignment {
            reducer,
            slot_start: SlotIndex(cursor),
            slot_end: SlotIndex(next),
        });
        cursor = next;
    }
    ensure!(cursor == n, "slot allocation failed exact cover");
    Ok(out)
}

/// Verified bijection between scheduling [`SlotIndex`] and canonical [`GlobalChunkIndex`] (ADR 012 §§6.2–6.3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkPermutation {
    slot_to_global: Vec<GlobalChunkIndex>,
    global_to_slot: Vec<SlotIndex>,
}

impl ChunkPermutation {
    /// Builds the deterministic BLAKE3 XOF Fisher-Yates permutation `pi` of `0..n` from `seed`,
    /// using unbiased rejection sampling bounded to `8 * n + 64` 64-bit XOF words (ADR 012 §6.2).
    pub fn from_seed(seed: [u8; 32], n: u32) -> Result<Self> {
        ensure!(
            (1..=MAX_V3_CHUNKS).contains(&n),
            "permutation size {n} must be in 1..={MAX_V3_CHUNKS}"
        );
        let len = n as usize;
        let mut perm: Vec<u32> = (0..n).collect();
        let mut h = blake3::Hasher::new();
        h.update(b"perm3\0");
        h.update(&seed);
        let mut xof = h.finalize_xof();

        let word_budget = (u64::from(n) * 8).saturating_add(64);
        let mut words_read: u64 = 0;
        let two64: u128 = 1u128 << 64;

        for i in (1..len).rev() {
            let bound = (i as u128) + 1;
            let limit = (two64 / bound) * bound;
            let j = loop {
                ensure!(
                    words_read < word_budget,
                    "permutation XOF exceeded {word_budget}-word rejection budget"
                );
                let mut buf = [0u8; 8];
                xof.fill(&mut buf);
                words_read += 1;
                let x = u128::from(u64::from_le_bytes(buf));
                if x < limit {
                    break (x % bound) as usize;
                }
            };
            perm.swap(i, j);
        }

        // Verify bijection and construct inverse map.
        let mut seen = vec![false; len];
        let mut inv = vec![SlotIndex(0); len];
        for (slot, &g) in perm.iter().enumerate() {
            let gi = g as usize;
            ensure!(
                gi < len && !seen[gi],
                "chunk permutation is not a bijection"
            );
            seen[gi] = true;
            inv[gi] = SlotIndex(slot as u32);
        }
        Ok(Self {
            slot_to_global: perm.into_iter().map(GlobalChunkIndex).collect(),
            global_to_slot: inv,
        })
    }

    /// Number of chunks covered by this permutation (`n`).
    #[inline]
    pub fn len(&self) -> u32 {
        self.slot_to_global.len() as u32
    }

    /// Returns `true` if `len() == 0` (always `false` for validated permutations).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slot_to_global.is_empty()
    }

    /// Maps permutation slot `s` to its canonical [`GlobalChunkIndex`] (`k = pi[s]`).
    #[inline]
    pub fn global_for_slot(&self, slot: SlotIndex) -> Option<GlobalChunkIndex> {
        self.slot_to_global.get(slot.0 as usize).copied()
    }

    /// Maps canonical [`GlobalChunkIndex`] `k` back to its permutation [`SlotIndex`] (`pi^-1[k]`).
    #[inline]
    pub fn slot_for_global(&self, global: GlobalChunkIndex) -> Option<SlotIndex> {
        self.global_to_slot.get(global.0 as usize).copied()
    }

    /// Iterates `(SlotIndex, GlobalChunkIndex)` pairs owned by `assignment` in slot order.
    pub fn slots_iter(
        &self,
        assignment: &SlotAssignment,
    ) -> impl Iterator<Item = (SlotIndex, GlobalChunkIndex)> + '_ {
        (assignment.slot_start.0..assignment.slot_end.0).filter_map(|s| {
            let slot = SlotIndex(s);
            self.global_for_slot(slot).map(|g| (slot, g))
        })
    }

    /// Checked canonical element range `[lo, hi)` for `global` chunk within `partition_elems`,
    /// handling uneven short tail chunks without overflow (ADR 012 §6.3).
    pub fn element_range(
        global: GlobalChunkIndex,
        chunk_elems: u64,
        partition_elems: u64,
    ) -> Result<Range<usize>> {
        ensure!(
            (1..=MAX_V3_CHUNK_ELEMS).contains(&chunk_elems),
            "chunk_elems {chunk_elems} out of range 1..={MAX_V3_CHUNK_ELEMS}"
        );
        ensure!(partition_elems > 0, "partition_elems must be > 0");
        let lo = u64::from(global.0)
            .checked_mul(chunk_elems)
            .context("global chunk offset overflow")?;
        ensure!(
            lo < partition_elems,
            "global chunk {} out of partition bounds {partition_elems}",
            global.0
        );
        let hi = lo
            .checked_add(chunk_elems)
            .map_or(partition_elems, |end| end.min(partition_elems));
        Ok(usize::try_from(lo)?..usize::try_from(hi)?)
    }
}

#[cfg(test)]
mod v3_tests {
    use super::*;

    fn peer(n: u16) -> PeerId {
        let mut p = [0u8; 32];
        p[0..2].copy_from_slice(&n.to_be_bytes());
        p
    }

    /// Scenario: Exercise `allocate_chunks_v3` across edge chunk counts (`n = 1, 3, 5, 11`),
    /// `R = 1`, `n < R`, and every roster size `1..=256`, verifying that leader rank rotates
    /// pseudo-randomly across rounds regardless of leading-zero `PeerId`s.
    /// Guarantees: Allocation covers `0..n` exactly once with zero bandwidth-claim sensitivity,
    /// maximum per-reducer share strictly satisfies `ceil(n / R)`, empty ranges are omitted
    /// when `n < R`, and low-`PeerId` grinding cannot permanently win rank 0 (ADR 012 §§6.1–6.2).
    #[test]
    fn v3_equal_allocation_exact_cover_share_bounds_and_leader_rotation() -> Result<()> {
        let run = [0xAA; 32];
        let view = [0xBB; 32];
        for &r_count in &[1usize, 2, 3, 5, 10, 32, 256] {
            let peers: Vec<PeerId> = (0..r_count as u16).map(peer).collect();
            for &n in &[1u32, 3, 5, 11, 256] {
                let alloc = allocate_chunks_v3(&peers, n, run, view, 0, 7)?;
                let mut total = 0u32;
                let max_expected = n.div_ceil(r_count as u32);
                for (i, a) in alloc.iter().enumerate() {
                    assert!(!a.is_empty());
                    assert_eq!(a.slot_start.0, total);
                    assert!(a.len() <= max_expected);
                    assert!(a.len() >= n / (r_count as u32));
                    if i > 0 {
                        assert_eq!(a.slot_start, alloc[i - 1].slot_end);
                    }
                    total += a.len();
                }
                assert_eq!(total, n);
                assert_eq!(alloc.len(), r_count.min(n as usize));
            }
        }

        // Low-PeerId grinding resistance: peer(0) must NOT win every round's rank 0.
        let peers: Vec<PeerId> = (0..8u16).map(peer).collect();
        let mut winners = BTreeSet::new();
        for round in 1..=32u64 {
            let best = peers
                .iter()
                .copied()
                .min_by_key(|&p| leader_rank_v3(run, view, 0, round, p))
                .unwrap();
            winners.insert(best);
        }
        assert!(
            winners.len() >= 4,
            "keyed leader_rank_v3 must rotate across rounds (got {} winners)",
            winners.len()
        );
        Ok(())
    }

    /// Scenario: Construct `ChunkPermutation` for `n = 4` (with uneven tail `partition_elems = 11`,
    /// `chunk_elems = 3`) and `n = 1024`, then map slots to globals, invert back to slots,
    /// and check canonical element ranges.
    /// Guarantees: `ChunkPermutation` is a verified bijection with exact inverse, handles uneven
    /// tail chunks without overflow or mis-indexing, and maps slot ranges to disjoint global
    /// element spans covering `0..partition_elems` (ADR 012 §6.3).
    #[test]
    fn v3_chunk_permutation_bijection_inverse_and_uneven_tail_ranges() -> Result<()> {
        let p4 = ChunkPermutation::from_seed([0x42; 32], 4)?;
        let mut covered = vec![false; 11];
        for s in 0..4u32 {
            let slot = SlotIndex(s);
            let g = p4.global_for_slot(slot).unwrap();
            assert_eq!(p4.slot_for_global(g), Some(slot));
            let range = ChunkPermutation::element_range(g, 3, 11)?;
            if g.0 == 3 {
                assert_eq!(range, 9..11);
            } else {
                assert_eq!(range.len(), 3);
            }
            for elem in range {
                assert!(!covered[elem], "overlapping element {elem}");
                covered[elem] = true;
            }
        }
        assert!(covered.into_iter().all(|b| b));

        let p1024 = ChunkPermutation::from_seed([0x99; 32], 1024)?;
        assert_eq!(p1024.len(), 1024);
        for s in 0..1024u32 {
            let g = p1024.global_for_slot(SlotIndex(s)).unwrap();
            assert_eq!(p1024.slot_for_global(g), Some(SlotIndex(s)));
        }
        Ok(())
    }

    /// Scenario: Exercise `ElectionAttemptV3` under divergent local chokes (`A` locally chokes
    /// top-ranked leader `L` while `M` redirects `A` to `L`), stale cohort hints, worse/repeated/
    /// mismatched redirects, and 3-window exhaustion with fresh-membership backoff.
    /// Guarantees: Local chokes never re-rank the common election or create A->M->L bounce loops,
    /// invalid/unsafe/visited redirects immediately end the window, windows cap at 3, and retry
    /// backoff follows `250 ms * 2^k` capped at `5 s` (ADR 012 §6.1, P0-01, P1-01).
    #[test]
    fn v3_election_blocks_choke_redirect_loops_and_bounds_windows_and_backoff() {
        let run = [0x33; 32];
        let view = [0x44; 32];
        let self_a = peer(1);
        let p_b = peer(2);
        let p_c = peer(3);
        let p_d = peer(4);

        // Sort [p_b, p_c, p_d] by unified `leader_rank_v3` so L < M < W strictly.
        let mut peers = [p_b, p_c, p_d];
        peers.sort_by_key(|&p| leader_rank_v3(run, view, 0, 9, p));
        let [best_l, mid_m, worst_w] = peers;

        // Case 1: A sees both L and M, and A locally chokes L. A must refuse the window rather
        // than contacting M (which would redirect back to L).
        let live_all: BTreeSet<PeerId> = [best_l, mid_m, worst_w].into_iter().collect();
        let mut att = ElectionAttemptV3::new(run, view, 0, 9, 9, false, self_a, false);
        let step1 = att.pick_window_target(&live_all, Some(mid_m), |p| p != best_l);
        assert!(matches!(
            step1,
            ElectionStepV3::EndWindow {
                reason: ElectionWindowEnd::LocallyRefused,
                exhausted_windows: false,
                retry_backoff,
            } if retry_backoff == Duration::from_millis(250)
        ));
        assert!(att.visited().contains(&best_l));

        // Case 2: A only knows M (partial view), contacts M, and M redirects to L (choked by A).
        // A must reject the unsafe redirect and end the window without bouncing back to M!
        let mut att2 = ElectionAttemptV3::new(run, view, 0, 9, 9, false, self_a, false);
        let live_only_m: BTreeSet<PeerId> = [mid_m].into_iter().collect();
        assert_eq!(
            att2.pick_window_target(&live_only_m, None, |p| p != best_l),
            ElectionStepV3::ContactLeader(mid_m)
        );
        let step_r = att2.on_redirect(
            ElectionRedirectV3 {
                from: mid_m,
                target: best_l,
                selector: 9,
                profile_standing: false,
            },
            &live_all,
            |p| p != best_l,
        );
        assert!(matches!(
            step_r,
            ElectionStepV3::EndWindow {
                reason: ElectionWindowEnd::IneligibleOrUnsafeRedirect,
                exhausted_windows: false,
                ..
            }
        ));
        assert!(att2.visited().contains(&mid_m));
        assert!(att2.visited().contains(&best_l));

        // Worse-ranked redirect (M -> W) and selector mismatch must also end the window.
        let step_worse = att2.on_redirect(
            ElectionRedirectV3 {
                from: mid_m,
                target: worst_w,
                selector: 9,
                profile_standing: false,
            },
            &live_all,
            |_| true,
        );
        assert!(matches!(
            step_worse,
            ElectionStepV3::EndWindow {
                reason: ElectionWindowEnd::NonImprovingRedirect,
                exhausted_windows: false,
                ..
            }
        ));
        // 3rd window exhaustion:
        let step_exhaust = att2.on_redirect(
            ElectionRedirectV3 {
                from: worst_w,
                target: best_l,
                selector: 10, // wrong selector!
                profile_standing: false,
            },
            &live_all,
            |_| true,
        );
        assert!(matches!(
            step_exhaust,
            ElectionStepV3::EndWindow {
                reason: ElectionWindowEnd::RedirectContextMismatch,
                exhausted_windows: true,
                ..
            }
        ));
        assert_eq!(att2.window_index(), MAX_ELECTION_WINDOWS_V3);

        // Fresh-membership backoff progression: 250ms, 500ms, 1000ms, 2000ms, 4000ms, 5000ms, 5000ms.
        let expected_ms = [250, 500, 1000, 2000, 4000, 5000, 5000];
        for (i, &ms) in expected_ms.iter().enumerate() {
            assert_eq!(
                ElectionAttemptV3::backoff_for_retry(i as u32),
                Duration::from_millis(ms)
            );
        }
        att2.reset_for_fresh_membership();
        assert_eq!(att2.retry_count(), 1);
        assert_eq!(att2.window_index(), 0);
        assert!(att2.visited().is_empty());
    }
}
