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
    /// Constructs a validated non-empty half-open slot range `[slot_start, slot_end)`.
    pub fn new(reducer: PeerId, slot_start: SlotIndex, slot_end: SlotIndex) -> Result<Self> {
        ensure!(
            slot_start.0 < slot_end.0,
            "slot assignment must be non-empty ({}..{})",
            slot_start.0,
            slot_end.0
        );
        Ok(Self {
            reducer,
            slot_start,
            slot_end,
        })
    }

    /// Validates that `slot_start < slot_end <= num_chunks`.
    pub fn validate(&self, num_chunks: u32) -> Result<()> {
        ensure!(
            self.slot_start.0 < self.slot_end.0 && self.slot_end.0 <= num_chunks,
            "slot assignment [{}..{}) invalid for {num_chunks} chunks",
            self.slot_start.0,
            self.slot_end.0
        );
        Ok(())
    }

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

/// Validated `agora/sparta/3` chunk layout binding partition dimensions to chunk count `n`
/// (`1 <= n <= MAX_V3_CHUNKS`, `1 <= chunk_elems <= MAX_V3_CHUNK_ELEMS`) (ADR 012 §§6.2–6.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkLayoutV3 {
    partition_elems: u64,
    chunk_elems: u64,
    num_chunks: u32,
}

impl ChunkLayoutV3 {
    /// Validates `(partition_elems, chunk_elems)` and derives `n = ceil(partition_elems / chunk_elems)`.
    pub fn new(partition_elems: u64, chunk_elems: u64) -> Result<Self> {
        ensure!(partition_elems > 0, "partition_elems must be > 0");
        ensure!(
            (1..=MAX_V3_CHUNK_ELEMS).contains(&chunk_elems),
            "chunk_elems {chunk_elems} out of range 1..={MAX_V3_CHUNK_ELEMS}"
        );
        let n_u64 = partition_elems.div_ceil(chunk_elems);
        ensure!(
            (1..=u64::from(MAX_V3_CHUNKS)).contains(&n_u64),
            "derived chunk count {n_u64} out of range 1..={MAX_V3_CHUNKS}"
        );
        let num_chunks = u32::try_from(n_u64).context("chunk count conversion overflow")?;
        Ok(Self {
            partition_elems,
            chunk_elems,
            num_chunks,
        })
    }

    /// Total scalar elements in the selected tensor partition.
    #[inline]
    pub const fn partition_elems(&self) -> u64 {
        self.partition_elems
    }

    /// Maximum scalar elements per chunk (`1..=MAX_V3_CHUNK_ELEMS`).
    #[inline]
    pub const fn chunk_elems(&self) -> u64 {
        self.chunk_elems
    }

    /// Exact derived number of chunks `n` (`1..=MAX_V3_CHUNKS`).
    #[inline]
    pub const fn num_chunks(&self) -> u32 {
        self.num_chunks
    }

    /// Checked canonical element range `[lo, hi)` for `global` chunk (`global.0 < num_chunks`).
    pub fn element_range(&self, global: GlobalChunkIndex) -> Result<Range<usize>> {
        ensure!(
            global.0 < self.num_chunks,
            "global chunk {} out of layout bounds {}",
            global.0,
            self.num_chunks
        );
        let lo = u64::from(global.0)
            .checked_mul(self.chunk_elems)
            .context("global chunk offset overflow")?;
        ensure!(
            lo < self.partition_elems,
            "global chunk {} offset {lo} >= partition_elems {}",
            global.0,
            self.partition_elems
        );
        let hi = lo
            .checked_add(self.chunk_elems)
            .map_or(self.partition_elems, |end| end.min(self.partition_elems));
        Ok(usize::try_from(lo)?..usize::try_from(hi)?)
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
    /// Attempt generation captured when the leader contact began.
    pub generation: u64,
    /// Zero-based window index captured when the leader contact began.
    pub window: u8,
    /// Authenticated peer that issued the redirect (must match the active contacted target).
    pub from: PeerId,
    /// Suggested better-ranked leader candidate.
    pub target: PeerId,
    /// Selector claimed by the redirect (must match the active attempt).
    pub selector: u64,
    /// Profile flag claimed by the redirect (`false` = Fresh, `true` = Standing).
    pub profile_standing: bool,
}

/// Active phase of [`ElectionAttemptV3`] preventing stale or out-of-phase callbacks (ADR 012 §6.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElectionPhaseV3 {
    /// Ready to pick a leader target for the current window.
    Idle,
    /// Waiting on a contacted remote leader candidate in `(generation, window)`.
    AwaitingLeader {
        /// Contacted peer identity.
        target: PeerId,
        /// Active window index (`0..MAX_ELECTION_WINDOWS_V3`).
        window: u8,
        /// Active fresh-membership attempt generation.
        generation: u64,
    },
    /// Acting as leader for `(generation, window)` and collecting joins.
    LeadingSelf {
        /// Active window index (`0..MAX_ELECTION_WINDOWS_V3`).
        window: u8,
        /// Active fresh-membership attempt generation.
        generation: u64,
    },
    /// All windows spent (or attempt soft-refused); requires fresh-membership reset after backoff.
    Exhausted,
    /// Terminated by a hard safety veto (banned/invalid/incompatible top leader).
    HardVetoed,
    /// Terminated because the absolute election deadline elapsed.
    DeadlineExpired,
}

/// Terminal reason an `agora/sparta/3` election window or attempt closed without agreement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElectionWindowEnd {
    /// No eligible live baseline candidates remain unvisited.
    NoEligibleCandidates,
    /// Redirect referenced a peer already visited (self, failed, refused, or redirected-from).
    RepeatedOrVisitedRedirect,
    /// Redirect target did not strictly improve `leader_rank_v3` over the sender.
    NonImprovingRedirect,
    /// Redirect target is not a live eligible baseline or is hard-unsafe.
    IneligibleOrUnsafeRedirect,
    /// Redirect selector or profile did not match this election attempt.
    RedirectContextMismatch,
    /// The common rank-minimum candidate is soft-choked locally: refusing the attempt without
    /// inserting it into `visited` prevents electing a worse peer `M` while `M` redirects to `L`.
    SoftLocallyRefused,
    /// Hard safety veto (e.g., banned or incompatible rank-minimum leader) terminates the attempt.
    HardSafetyVeto,
    /// The contacted candidate failed or refused this window.
    TargetRefusedOrFailed,
    /// The absolute election deadline expired.
    DeadlineExpired,
    /// Self lost baseline eligibility before sealing.
    SelfIneligible,
}

/// Next action emitted by [`ElectionAttemptV3`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElectionStepV3 {
    /// Contact `peer` as the candidate leader for `(generation, window)`.
    ContactLeader {
        /// Leader candidate to contact.
        peer: PeerId,
        /// Active window index.
        window: u8,
        /// Active attempt generation.
        generation: u64,
    },
    /// Act as leader for `(generation, window)`.
    LeadSelf {
        /// Active window index.
        window: u8,
        /// Active attempt generation.
        generation: u64,
    },
    /// Step down from `LeadingSelf`, drain all queued waiters, and contact `new_leader`.
    StepDownAndDrainWaiters {
        /// Strictly better-ranked eligible leader observed while leading.
        new_leader: PeerId,
        /// Active window index.
        window: u8,
        /// Active attempt generation.
        generation: u64,
    },
    /// End the current window without bouncing; retry next window or back off if exhausted.
    EndWindow {
        /// Reason the window/attempt ended.
        reason: ElectionWindowEnd,
        /// `true` if caller must stop trying windows in this attempt and wait `retry_backoff`
        /// before calling [`ElectionAttemptV3::reset_for_fresh_membership`].
        exhausted_windows: bool,
        /// Exponential backoff duration (`250 ms` base, capped at `5 s`) for fresh membership retry.
        retry_backoff: Duration,
    },
    /// Stale or out-of-phase callback (wrong generation, window, or sender) ignored without mutation.
    IgnoredStale,
}

/// Pure Sans-I/O `agora/sparta/3` election state machine enforcing one unified rank across
/// leader choice, cohort hints, redirects, and local step-down (ADR 012 §6.1).
///
/// Enforces explicit attempt phases, `(generation, window, target)` callback binding, dynamic
/// self-eligibility revalidation, absolute deadline enforcement, step-down waiter drainage,
/// and strict separation between hard safety vetoes, soft local chokes (never removing a
/// candidate from common rank to elect a worse peer), and real contact failures.
#[derive(Clone, Debug)]
pub struct ElectionAttemptV3 {
    run_id: RunId,
    view_digest: [u8; 32],
    stage_id: u16,
    round: u64,
    selector: u64,
    profile_standing: bool,
    self_peer: PeerId,
    attempt_deadline: Duration,
    window_index: u8,
    generation: u64,
    retry_count: u32,
    phase: ElectionPhaseV3,
    visited: BTreeSet<PeerId>,
}

impl ElectionAttemptV3 {
    /// Creates a new unified election attempt bound to `(run_id, view_digest, stage_id, round,
    /// selector, profile, attempt_deadline)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        run_id: RunId,
        view_digest: [u8; 32],
        stage_id: u16,
        round: u64,
        selector: u64,
        profile_standing: bool,
        self_peer: PeerId,
        attempt_deadline: Duration,
    ) -> Self {
        Self {
            run_id,
            view_digest,
            stage_id,
            round,
            selector,
            profile_standing,
            self_peer,
            attempt_deadline,
            window_index: 0,
            generation: 1,
            retry_count: 0,
            phase: ElectionPhaseV3::Idle,
            visited: BTreeSet::new(),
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

    /// Current election phase.
    #[inline]
    pub const fn phase(&self) -> ElectionPhaseV3 {
        self.phase
    }

    /// Active attempt generation (incremented on [`Self::reset_for_fresh_membership`]).
    #[inline]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Current 0-based window index (`0..=MAX_ELECTION_WINDOWS_V3`).
    #[inline]
    pub const fn window_index(&self) -> u8 {
        self.window_index
    }

    /// Number of fresh-membership retry cycles started so far.
    #[inline]
    pub const fn retry_count(&self) -> u32 {
        self.retry_count
    }

    /// Keys already failed, refused, redirected-from, or stale-hinted in this attempt.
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

    fn normalized_live_set(
        &self,
        live_eligible_baselines: &BTreeSet<PeerId>,
        self_eligible_now: bool,
    ) -> BTreeSet<PeerId> {
        let mut set = live_eligible_baselines.clone();
        if self_eligible_now {
            set.insert(self.self_peer);
        } else {
            set.remove(&self.self_peer);
        }
        set
    }

    fn expire_deadline(&mut self) -> ElectionStepV3 {
        self.phase = ElectionPhaseV3::DeadlineExpired;
        ElectionStepV3::EndWindow {
            reason: ElectionWindowEnd::DeadlineExpired,
            exhausted_windows: true,
            retry_backoff: Self::backoff_for_retry(self.retry_count),
        }
    }

    fn end_window(&mut self, reason: ElectionWindowEnd) -> ElectionStepV3 {
        self.window_index = self.window_index.saturating_add(1);
        let exhausted_windows = self.window_index >= MAX_ELECTION_WINDOWS_V3;
        self.phase = if exhausted_windows {
            ElectionPhaseV3::Exhausted
        } else {
            ElectionPhaseV3::Idle
        };
        ElectionStepV3::EndWindow {
            reason,
            exhausted_windows,
            retry_backoff: Self::backoff_for_retry(self.retry_count),
        }
    }

    fn terminate_attempt(
        &mut self,
        phase: ElectionPhaseV3,
        reason: ElectionWindowEnd,
    ) -> ElectionStepV3 {
        self.phase = phase;
        ElectionStepV3::EndWindow {
            reason,
            exhausted_windows: true,
            retry_backoff: Self::backoff_for_retry(self.retry_count),
        }
    }

    /// Selects the candidate leader for the current window when in [`ElectionPhaseV3::Idle`].
    ///
    /// - Revalidates `self_eligible_now` through one unified live set.
    /// - Enforces `now < attempt_deadline`.
    /// - Soft local choking (`is_soft_choked`) NEVER removes a candidate from common rank or
    ///   advances to a worse-ranked peer `M`: if the common rank-minimum unvisited peer is
    ///   soft-choked, this terminates the attempt (`SoftLocallyRefused`) until fresh-membership
    ///   retry/backoff so `A` never elects `M` while `M` redirects to `L`.
    /// - Hard safety veto (`is_hard_unsafe`) terminates participation in the attempt (`HardVetoed`).
    #[allow(clippy::too_many_arguments)]
    pub fn pick_window_target(
        &mut self,
        live_eligible_baselines: &BTreeSet<PeerId>,
        self_eligible_now: bool,
        cohort_hint: Option<PeerId>,
        mut is_hard_unsafe: impl FnMut(PeerId) -> bool,
        mut is_soft_choked: impl FnMut(PeerId) -> bool,
        now: Duration,
    ) -> ElectionStepV3 {
        if now >= self.attempt_deadline {
            return self.expire_deadline();
        }
        if self.phase != ElectionPhaseV3::Idle || self.window_index >= MAX_ELECTION_WINDOWS_V3 {
            return ElectionStepV3::IgnoredStale;
        }

        let live = self.normalized_live_set(live_eligible_baselines, self_eligible_now);
        // Remember genuinely stale/ineligible/hard-unsafe cohort hints so later redirects cannot loop.
        if let Some(hint) = cohort_hint
            && (!live.contains(&hint) || (hint != self.self_peer && is_hard_unsafe(hint)))
        {
            self.visited.insert(hint);
        }

        let best = live
            .iter()
            .copied()
            .filter(|p| !self.visited.contains(p))
            .min_by_key(|&p| self.rank(p));
        let Some(best) = best else {
            return self.end_window(ElectionWindowEnd::NoEligibleCandidates);
        };

        if best == self.self_peer {
            self.phase = ElectionPhaseV3::LeadingSelf {
                window: self.window_index,
                generation: self.generation,
            };
            return ElectionStepV3::LeadSelf {
                window: self.window_index,
                generation: self.generation,
            };
        }
        if is_hard_unsafe(best) {
            return self.terminate_attempt(
                ElectionPhaseV3::HardVetoed,
                ElectionWindowEnd::HardSafetyVeto,
            );
        }
        if is_soft_choked(best) {
            // ADR 012 §6.1: Do NOT insert `best` into `visited` or fall through to worse `M`.
            return self.terminate_attempt(
                ElectionPhaseV3::Exhausted,
                ElectionWindowEnd::SoftLocallyRefused,
            );
        }

        self.phase = ElectionPhaseV3::AwaitingLeader {
            target: best,
            window: self.window_index,
            generation: self.generation,
        };
        ElectionStepV3::ContactLeader {
            peer: best,
            window: self.window_index,
            generation: self.generation,
        }
    }

    /// Processes a redirect strictly bound to the currently active `(generation, window, target)`.
    ///
    /// Ignores stale/unmatched callbacks without mutating state. Otherwise enforces matching
    /// `(selector, profile)`, strict `leader_rank_v3` improvement, an unvisited live eligible
    /// target, and local safety; any repeated, worse, ineligible, or unsafe redirect ends the
    /// window/attempt without bouncing back (ADR 012 §6.1).
    #[allow(clippy::too_many_arguments)]
    pub fn on_redirect(
        &mut self,
        redir: ElectionRedirectV3,
        live_eligible_baselines: &BTreeSet<PeerId>,
        self_eligible_now: bool,
        mut is_hard_unsafe: impl FnMut(PeerId) -> bool,
        mut is_soft_choked: impl FnMut(PeerId) -> bool,
        now: Duration,
    ) -> ElectionStepV3 {
        if now >= self.attempt_deadline {
            return self.expire_deadline();
        }
        let ElectionPhaseV3::AwaitingLeader {
            target: active_target,
            window,
            generation,
        } = self.phase
        else {
            return ElectionStepV3::IgnoredStale;
        };
        if redir.generation != generation || redir.window != window || redir.from != active_target {
            return ElectionStepV3::IgnoredStale;
        }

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
        let live = self.normalized_live_set(live_eligible_baselines, self_eligible_now);
        if !live.contains(&redir.target) {
            self.visited.insert(redir.target);
            return self.end_window(ElectionWindowEnd::IneligibleOrUnsafeRedirect);
        }
        if redir.target == self.self_peer {
            self.phase = ElectionPhaseV3::LeadingSelf { window, generation };
            return ElectionStepV3::LeadSelf { window, generation };
        }
        if is_hard_unsafe(redir.target) {
            return self.terminate_attempt(
                ElectionPhaseV3::HardVetoed,
                ElectionWindowEnd::HardSafetyVeto,
            );
        }
        if is_soft_choked(redir.target) {
            return self.terminate_attempt(
                ElectionPhaseV3::Exhausted,
                ElectionWindowEnd::SoftLocallyRefused,
            );
        }

        self.phase = ElectionPhaseV3::AwaitingLeader {
            target: redir.target,
            window,
            generation,
        };
        ElectionStepV3::ContactLeader {
            peer: redir.target,
            window,
            generation,
        }
    }

    /// Records that the currently active leader target failed, timed out, or refused this window.
    /// Stale callbacks (wrong generation, window, or peer) are ignored without mutating state.
    pub fn on_target_failed_or_refused(
        &mut self,
        generation: u64,
        window: u8,
        peer: PeerId,
        now: Duration,
    ) -> ElectionStepV3 {
        if now >= self.attempt_deadline {
            return self.expire_deadline();
        }
        let ElectionPhaseV3::AwaitingLeader {
            target,
            window: active_window,
            generation: active_gen,
        } = self.phase
        else {
            return ElectionStepV3::IgnoredStale;
        };
        if generation != active_gen || window != active_window || peer != target {
            return ElectionStepV3::IgnoredStale;
        }
        self.visited.insert(peer);
        self.end_window(ElectionWindowEnd::TargetRefusedOrFailed)
    }

    /// Revalidates leadership while in [`ElectionPhaseV3::LeadingSelf`] before sealing or when a
    /// live peer joins. Emits [`ElectionStepV3::StepDownAndDrainWaiters`] if a strictly better-
    /// ranked eligible leader exists, or ends cleanly if self lost eligibility or deadline passed.
    #[allow(clippy::too_many_arguments)]
    pub fn revalidate_leadership(
        &mut self,
        generation: u64,
        window: u8,
        live_eligible_baselines: &BTreeSet<PeerId>,
        self_eligible_now: bool,
        mut is_hard_unsafe: impl FnMut(PeerId) -> bool,
        mut is_soft_choked: impl FnMut(PeerId) -> bool,
        now: Duration,
    ) -> ElectionStepV3 {
        if now >= self.attempt_deadline {
            return self.expire_deadline();
        }
        let ElectionPhaseV3::LeadingSelf {
            window: active_window,
            generation: active_gen,
        } = self.phase
        else {
            return ElectionStepV3::IgnoredStale;
        };
        if generation != active_gen || window != active_window {
            return ElectionStepV3::IgnoredStale;
        }
        if !self_eligible_now {
            self.visited.insert(self.self_peer);
            return self.end_window(ElectionWindowEnd::SelfIneligible);
        }
        let live = self.normalized_live_set(live_eligible_baselines, true);
        let best = live
            .iter()
            .copied()
            .filter(|p| !self.visited.contains(p))
            .min_by_key(|&p| self.rank(p));
        match best {
            Some(better)
                if better != self.self_peer && self.rank(better) < self.rank(self.self_peer) =>
            {
                self.visited.insert(self.self_peer);
                if is_hard_unsafe(better) {
                    return self.terminate_attempt(
                        ElectionPhaseV3::HardVetoed,
                        ElectionWindowEnd::HardSafetyVeto,
                    );
                }
                if is_soft_choked(better) {
                    return self.terminate_attempt(
                        ElectionPhaseV3::Exhausted,
                        ElectionWindowEnd::SoftLocallyRefused,
                    );
                }
                self.phase = ElectionPhaseV3::AwaitingLeader {
                    target: better,
                    window: active_window,
                    generation: active_gen,
                };
                ElectionStepV3::StepDownAndDrainWaiters {
                    new_leader: better,
                    window: active_window,
                    generation: active_gen,
                }
            }
            _ => ElectionStepV3::LeadSelf {
                window: active_window,
                generation: active_gen,
            },
        }
    }

    /// Resets per-attempt window state after waiting `retry_backoff` to retry with fresh membership,
    /// advancing `generation` so all prior callbacks are rejected as stale. Returns `false` if
    /// `now >= attempt_deadline` (cannot reset past the absolute election deadline).
    pub fn reset_for_fresh_membership(&mut self, now: Duration) -> bool {
        if now >= self.attempt_deadline {
            self.phase = ElectionPhaseV3::DeadlineExpired;
            return false;
        }
        self.retry_count = self.retry_count.saturating_add(1);
        self.generation = self.generation.saturating_add(1);
        self.window_index = 0;
        self.visited.clear();
        self.phase = ElectionPhaseV3::Idle;
        true
    }
}

/// Derives the canonical ADR 012 §6.2 permutation seed:
/// `seed = BLAKE3("plan3\0" || common_bytes || group_id || leader || ordered_join_suffixes)`.
pub fn derive_plan3_seed(
    common_bytes: &[u8],
    group_id: GroupId,
    leader: PeerId,
    ordered_join_suffixes: &[u8],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"plan3\0");
    h.update(common_bytes);
    h.update(&group_id);
    h.update(&leader);
    h.update(ordered_join_suffixes);
    *h.finalize().as_bytes()
}

/// Pure Sans-I/O `agora/sparta/3` structural group plan binding roster, canonical `plan3` seed,
/// equal integer slot allocation, and verified [`ChunkPermutation`] (ADR 012 §§6.1–6.3, §14 Wave 1).
///
/// Structural validity depends ONLY on the agreed inputs and NEVER consults local peer scores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupPlanV3 {
    /// Compatible training run identifier.
    pub run_id: RunId,
    /// Sealed authority view digest `V`.
    pub view_digest: [u8; 32],
    /// Logical pipeline stage (`0..S`).
    pub stage_id: u16,
    /// SPARTA round / selector.
    pub round: u64,
    /// Random ephemeral group identifier.
    pub group_id: GroupId,
    /// Elected leader peer ID.
    pub leader: PeerId,
    /// Validated chunk layout (`partition_elems`, `chunk_elems`, `num_chunks`).
    pub layout: ChunkLayoutV3,
    /// Sorted unique baseline-eligible Normal roster (`1..=MAX_PEERS`).
    pub baseline_normals: Vec<PeerId>,
    /// Canonical `plan3` seed derived from `(common_bytes, group_id, leader, ordered_join_suffixes)`.
    pub seed: [u8; 32],
    /// Primary slot assignments ordered by [`leader_rank_v3`].
    pub assignments: Vec<SlotAssignment>,
    /// Verified slot-to-global bijection derived from `seed`.
    pub permutation: ChunkPermutation,
}

impl GroupPlanV3 {
    /// Builds a validated `GroupPlanV3` from canonical inputs (ignoring any bandwidth claims or
    /// local peer scores).
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        run_id: RunId,
        view_digest: [u8; 32],
        stage_id: u16,
        round: u64,
        group_id: GroupId,
        leader: PeerId,
        layout: ChunkLayoutV3,
        baseline_normals: &[PeerId],
        common_bytes: &[u8],
        ordered_join_suffixes: &[u8],
    ) -> Result<Self> {
        ensure!(round > 0, "round must be >= 1");
        ensure!(
            (1..=MAX_PEERS).contains(&baseline_normals.len()),
            "baseline roster size out of bounds"
        );
        let mut sorted = baseline_normals.to_vec();
        sorted.sort_unstable();
        ensure!(
            sorted.windows(2).all(|w| w[0] < w[1]),
            "duplicate baseline peer in GroupPlanV3"
        );
        ensure!(
            sorted.binary_search(&leader).is_ok(),
            "leader must be an eligible baseline Normal in roster"
        );

        let seed = derive_plan3_seed(common_bytes, group_id, leader, ordered_join_suffixes);
        let assignments = allocate_chunks_v3(
            &sorted,
            layout.num_chunks(),
            run_id,
            view_digest,
            stage_id,
            round,
        )?;
        let permutation = ChunkPermutation::from_seed(seed, layout.num_chunks())?;
        Ok(Self {
            run_id,
            view_digest,
            stage_id,
            round,
            group_id,
            leader,
            layout,
            baseline_normals: sorted,
            seed,
            assignments,
            permutation,
        })
    }

    /// Recomputes and structurally validates `self` against canonical inputs, rejecting tampered
    /// seeds, reordered/unequal reducer ranges, or non-matching permutations. Completely
    /// independent of any caller's local [`PeerScoreTable`](super::peer_score::PeerScoreTable).
    pub fn validate(&self, common_bytes: &[u8], ordered_join_suffixes: &[u8]) -> Result<()> {
        let expected = Self::build(
            self.run_id,
            self.view_digest,
            self.stage_id,
            self.round,
            self.group_id,
            self.leader,
            self.layout,
            &self.baseline_normals,
            common_bytes,
            ordered_join_suffixes,
        )?;
        ensure!(
            self.seed == expected.seed,
            "GroupPlanV3 permutation seed mismatch"
        );
        ensure!(
            self.assignments == expected.assignments,
            "GroupPlanV3 slot assignments do not match canonical equal ranked allocation"
        );
        ensure!(
            self.permutation == expected.permutation,
            "GroupPlanV3 chunk permutation mismatch"
        );
        Ok(())
    }

    /// Returns the primary reducer owning canonical global chunk `k`, or an error if out of bounds.
    pub fn primary_reducer_for_global(&self, global: GlobalChunkIndex) -> Result<PeerId> {
        let slot = self
            .permutation
            .slot_for_global(global)
            .context("global chunk index out of permutation bounds")?;
        self.assignments
            .iter()
            .find(|a| slot.0 >= a.slot_start.0 && slot.0 < a.slot_end.0)
            .map(|a| a.reducer)
            .context("slot not covered by any primary assignment")
    }
}

/// Pure Sans-I/O slot-aware sender cursor mapping scheduling [`SlotIndex`] to canonical
/// [`GlobalChunkIndex`] via [`ChunkPermutation`] without ever inferring `k + 1` (ADR 012 §6.3).
#[derive(Clone, Debug)]
pub struct SenderCursorV3 {
    reducer: PeerId,
    slot_end: SlotIndex,
    next_slot: SlotIndex,
}

impl SenderCursorV3 {
    /// Initializes a validated cursor for `assignment` against `permutation`.
    pub fn new(assignment: &SlotAssignment, permutation: &ChunkPermutation) -> Result<Self> {
        assignment.validate(permutation.len())?;
        Ok(Self {
            reducer: assignment.reducer,
            slot_end: assignment.slot_end,
            next_slot: assignment.slot_start,
        })
    }

    /// Target reducer owning this slot range.
    #[inline]
    pub const fn reducer(&self) -> PeerId {
        self.reducer
    }

    /// Returns the next expected canonical [`GlobalChunkIndex`] without advancing, or `None` if done.
    pub fn expected_global(&self, permutation: &ChunkPermutation) -> Option<GlobalChunkIndex> {
        if self.next_slot.0 >= self.slot_end.0 {
            return None;
        }
        permutation.global_for_slot(self.next_slot)
    }

    /// Validates an explicit reducer `Ready(granted)` grant against the current slot's mapped
    /// global index and advances the slot cursor by 1 slot. Never computes `granted + 1`.
    pub fn accept_grant(
        &mut self,
        granted: GlobalChunkIndex,
        permutation: &ChunkPermutation,
    ) -> Result<SlotIndex> {
        let expected = self
            .expected_global(permutation)
            .context("sender cursor already exhausted")?;
        ensure!(
            granted == expected,
            "unexpected global chunk grant {} (expected {} for slot {})",
            granted.0,
            expected.0,
            self.next_slot.0
        );
        let consumed = self.next_slot;
        self.next_slot = SlotIndex(
            self.next_slot
                .0
                .checked_add(1)
                .context("slot cursor overflow")?,
        );
        Ok(consumed)
    }

    /// Returns `true` once all assigned slots have been granted and consumed.
    #[inline]
    pub const fn is_complete(&self) -> bool {
        self.next_slot.0 >= self.slot_end.0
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
        let mut h = blake3::Hasher::new();
        h.update(b"perm3\0");
        h.update(&seed);
        let mut xof = h.finalize_xof();
        Self::from_word_source(n, || {
            let mut buf = [0u8; 8];
            xof.fill(&mut buf);
            u64::from_le_bytes(buf)
        })
    }

    /// Builds the Fisher-Yates permutation from an arbitrary 64-bit word stream using unbiased
    /// rejection sampling (`x < floor(2^64 / (i+1)) * (i+1)`) capped at `8 * n + 64` words.
    pub fn from_word_source(n: u32, mut next_word: impl FnMut() -> u64) -> Result<Self> {
        ensure!(
            (1..=MAX_V3_CHUNKS).contains(&n),
            "permutation size {n} must be in 1..={MAX_V3_CHUNKS}"
        );
        let len = n as usize;
        let mut perm: Vec<u32> = (0..n).collect();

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
                let w = next_word();
                words_read += 1;
                let x = u128::from(w);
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

    /// Validates `assignment` (`slot_start < slot_end <= self.len()`) and iterates the exact
    /// checked `(SlotIndex, GlobalChunkIndex)` slice owned by `assignment` (ADR 012 §§6.2–6.3, P0-9).
    pub fn slots_iter(
        &self,
        assignment: &SlotAssignment,
    ) -> Result<impl Iterator<Item = (SlotIndex, GlobalChunkIndex)> + '_> {
        assignment.validate(self.len())?;
        let start = assignment.slot_start.0 as usize;
        let end = assignment.slot_end.0 as usize;
        Ok(self.slot_to_global[start..end]
            .iter()
            .enumerate()
            .map(move |(offset, &g)| (SlotIndex((start + offset) as u32), g)))
    }

    /// Checked canonical element range `[lo, hi)` for `global` chunk within `partition_elems`,
    /// enforcing profile bounds via [`ChunkLayoutV3`] (ADR 012 §6.3, P0-9).
    pub fn element_range(
        global: GlobalChunkIndex,
        chunk_elems: u64,
        partition_elems: u64,
    ) -> Result<Range<usize>> {
        ChunkLayoutV3::new(partition_elems, chunk_elems)?.element_range(global)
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

    /// Scenario: Exhaustively sweep ALL 256 reducer counts (`R = 1..=256`) across edge chunk
    /// counts (`n = 1, 3, 5, 11, 256`), reordered input rosters, duplicate rejection, and
    /// `GroupPlanV3` validation under diverging local peer scores.
    /// Guarantees: Allocation covers `0..n` exactly once in `leader_rank_v3` order with
    /// `len <= ceil(n / R)`, omits empty ranges when `n < R`, ignores input roster order and
    /// bandwidth claims, rejects tampered plans, and validates identically regardless of local
    /// peer scores (ADR 012 §§6.1–6.2, P1-02, P1-16, P1-22).
    #[test]
    fn v3_equal_allocation_exact_cover_share_bounds_and_leader_rotation() -> Result<()> {
        let run = [0xAA; 32];
        let view = [0xBB; 32];

        // Exhaust all 256 reducer counts (P1-22)!
        for r_count in 1..=MAX_PEERS {
            let peers: Vec<PeerId> = (0..r_count as u16).map(peer).collect();
            for &n in &[1u32, 3, 5, 11, 256] {
                let alloc = allocate_chunks_v3(&peers, n, run, view, 0, 7)?;
                let mut total = 0u32;
                let max_expected = n.div_ceil(r_count as u32);
                let min_expected = (n / (r_count as u32)).max(1);
                for (i, a) in alloc.iter().enumerate() {
                    a.validate(n)?;
                    assert_eq!(a.slot_start.0, total);
                    assert!(a.len() >= min_expected && a.len() <= max_expected);
                    if i > 0 {
                        assert_eq!(a.slot_start, alloc[i - 1].slot_end);
                        assert!(
                            leader_rank_v3(run, view, 0, 7, alloc[i - 1].reducer)
                                < leader_rank_v3(run, view, 0, 7, a.reducer),
                            "assignments must be strictly ordered by leader_rank_v3"
                        );
                    }
                    total += a.len();
                }
                assert_eq!(total, n);
                assert_eq!(alloc.len(), r_count.min(n as usize));
            }
        }

        // Reordered roster gives identical allocation; duplicates & invalid dimensions fail closed.
        let mut p_fwd: Vec<PeerId> = (0..8u16).map(peer).collect();
        let mut p_rev = p_fwd.clone();
        p_rev.reverse();
        assert_eq!(
            allocate_chunks_v3(&p_fwd, 17, run, view, 0, 9)?,
            allocate_chunks_v3(&p_rev, 17, run, view, 0, 9)?
        );
        p_fwd.push(peer(0));
        assert!(allocate_chunks_v3(&p_fwd, 17, run, view, 0, 9).is_err());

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
        assert!(winners.len() >= 4);

        // GroupPlanV3 structural validation + SenderCursorV3 explicit global grant check.
        let layout = ChunkLayoutV3::new(11, 3)?;
        let plan = GroupPlanV3::build(
            run,
            view,
            0,
            7,
            [0x55; 16],
            peers[0],
            layout,
            &peers[..3],
            b"common3",
            b"suffixes",
        )?;
        plan.validate(b"common3", b"suffixes")?;
        // Tampered seed or tampered assignment must be rejected!
        let mut bad_seed = plan.clone();
        bad_seed.seed[0] ^= 0x01;
        assert!(bad_seed.validate(b"common3", b"suffixes").is_err());
        let mut bad_alloc = plan.clone();
        bad_alloc.assignments.reverse();
        assert!(bad_alloc.validate(b"common3", b"suffixes").is_err());

        // SenderCursorV3 validates exact mapped globals and rejects wrong grants without `k + 1`.
        let first_assign = &plan.assignments[0];
        let mut cursor = SenderCursorV3::new(first_assign, &plan.permutation)?;
        for (expected_slot, expected_global) in plan.permutation.slots_iter(first_assign)? {
            let wrong = GlobalChunkIndex((expected_global.0 + 1) % plan.permutation.len());
            if wrong != expected_global {
                assert!(cursor.accept_grant(wrong, &plan.permutation).is_err());
            }
            assert_eq!(
                cursor.accept_grant(expected_global, &plan.permutation)?,
                expected_slot
            );
        }
        assert!(cursor.is_complete());
        Ok(())
    }

    /// Scenario: Construct `ChunkPermutation` for uneven tail (`partition_elems = 11, chunk_elems = 3`),
    /// max profile size (`n = 65_536`), malformed `SlotAssignment` ranges (`0..u32::MAX`, reversed,
    /// out-of-bounds), and synthetic word streams hitting `limit - 1`, `limit`, `u64::MAX`, and
    /// exact `8 * n + 64` word-budget exhaustion.
    /// Guarantees: Unbiased rejection sampling accepts `limit - 1` and rejects `limit`/`u64::MAX`,
    /// budget exhaustion fails closed, malformed assignments and `GlobalChunkIndex(65_536)` fail
    /// closed before iteration, and max-size `65_536` permutation is a valid bijection (ADR 012 §§6.2–6.3, P0-9, P1-22).
    #[test]
    fn v3_chunk_permutation_bijection_inverse_and_uneven_tail_ranges() -> Result<()> {
        let layout = ChunkLayoutV3::new(11, 3)?;
        assert_eq!(layout.num_chunks(), 4);
        let p4 = ChunkPermutation::from_seed([0x42; 32], 4)?;
        let mut covered = vec![false; 11];
        for s in 0..4u32 {
            let slot = SlotIndex(s);
            let g = p4.global_for_slot(slot).unwrap();
            assert_eq!(p4.slot_for_global(g), Some(slot));
            let range = layout.element_range(g)?;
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

        // P0-9: Malformed SlotAssignments and GlobalChunkIndex(65_536) MUST fail closed!
        let malicious = SlotAssignment {
            reducer: peer(1),
            slot_start: SlotIndex(0),
            slot_end: SlotIndex(u32::MAX),
        };
        assert!(p4.slots_iter(&malicious).is_err());
        let reversed = SlotAssignment {
            reducer: peer(1),
            slot_start: SlotIndex(3),
            slot_end: SlotIndex(1),
        };
        assert!(p4.slots_iter(&reversed).is_err());
        assert!(
            ChunkPermutation::element_range(GlobalChunkIndex(MAX_V3_CHUNKS), 1, 65_537).is_err()
        );

        // P1-22: Rejection-sampling boundary test for n = 3 (first step i = 2, bound = 3):
        // limit = floor(2^64 / 3) * 3 = 18_446_744_073_709_551_615 (== u64::MAX).
        // For n = 6, first step i = 5, bound = 6: limit = (2^64 / 6) * 6 = u64::MAX - 3!
        let bound6: u128 = 6;
        let limit6 = (((1u128 << 64) / bound6) * bound6) as u64;
        assert!(limit6 < u64::MAX);
        // Feed `u64::MAX` (rejected), `limit6` (rejected), then `limit6 - 1` (accepted -> rem 5),
        // followed by zeros for remaining steps!
        let words = [u64::MAX, limit6, limit6 - 1, 0, 0, 0, 0];
        let mut idx = 0usize;
        let p_bound = ChunkPermutation::from_word_source(6, || {
            let w = words[idx.min(words.len() - 1)];
            idx += 1;
            w
        })?;
        assert_eq!(
            idx, 7,
            "must reject u64::MAX and limit6, then accept limit6-1"
        );
        assert_eq!(
            p_bound.global_for_slot(SlotIndex(5)),
            Some(GlobalChunkIndex(5))
        );

        // Budget exhaustion: always returning `u64::MAX` for bound=6 must fail at 8*6 + 64 = 112 words!
        let mut reads = 0u64;
        let exhausted = ChunkPermutation::from_word_source(6, || {
            reads += 1;
            u64::MAX
        });
        assert!(exhausted.is_err());
        assert_eq!(reads, 8 * 6 + 64);

        // Max profile size n = 65_536 bijection + inverse check!
        let p_max = ChunkPermutation::from_seed([0x99; 32], MAX_V3_CHUNKS)?;
        assert_eq!(p_max.len(), MAX_V3_CHUNKS);
        for s in [0u32, 1, 1024, 32_768, MAX_V3_CHUNKS - 1] {
            let g = p_max.global_for_slot(SlotIndex(s)).unwrap();
            assert_eq!(p_max.slot_for_global(g), Some(SlotIndex(s)));
        }
        Ok(())
    }

    /// Scenario: Exercise `ElectionAttemptV3` across explicit phases, `(generation, window, target)`
    /// callback binding, soft local choke vs hard safety veto, dynamic self-eligibility, step-down
    /// waiter drainage, absolute deadline expiry, and 3-window fresh-membership backoff.
    /// Guarantees: Soft choking `L` NEVER inserts `L` into `visited` to elect worse `M`, stale or
    /// mismatched callbacks are ignored without mutating state, self-ineligibility is rechecked
    /// dynamically, step-down emits explicit waiter drainage, and backoff follows `250 ms..=5 s`
    /// (ADR 012 §6.1, P0-7, P0-8, P1-15).
    #[test]
    fn v3_election_blocks_choke_redirect_loops_and_bounds_windows_and_backoff() {
        let run = [0x33; 32];
        let view = [0x44; 32];
        let self_a = peer(1);
        let p_b = peer(2);
        let p_c = peer(3);
        let p_d = peer(4);
        let t0 = Duration::from_secs(10);
        let dl = Duration::from_secs(100);

        let mut peers = [p_b, p_c, p_d];
        peers.sort_by_key(|&p| leader_rank_v3(run, view, 0, 9, p));
        let [best_l, mid_m, worst_w] = peers;
        let live_all: BTreeSet<PeerId> = [best_l, mid_m, worst_w].into_iter().collect();

        // Case 1 (P0-7): A locally soft-chokes L -> terminates attempt cleanly (`SoftLocallyRefused`)
        // WITHOUT inserting L into `visited` and WITHOUT advancing to elect M!
        let mut att = ElectionAttemptV3::new(run, view, 0, 9, 9, false, self_a, dl);
        let step1 = att.pick_window_target(&live_all, false, None, |_| false, |p| p == best_l, t0);
        assert!(matches!(
            step1,
            ElectionStepV3::EndWindow {
                reason: ElectionWindowEnd::SoftLocallyRefused,
                exhausted_windows: true,
                retry_backoff,
            } if retry_backoff == Duration::from_millis(250)
        ));
        assert!(!att.visited().contains(&best_l));
        assert_eq!(att.phase(), ElectionPhaseV3::Exhausted);
        // Calling pick_window_target again while Exhausted is ignored (must wait backoff + reset)!
        assert_eq!(
            att.pick_window_target(&live_all, false, None, |_| false, |_| false, t0),
            ElectionStepV3::IgnoredStale
        );

        // Case 2 (P0-8): Stale/out-of-phase callbacks (wrong generation, window, or sender) are
        // ignored without mutating state!
        let mut att2 = ElectionAttemptV3::new(run, view, 0, 9, 9, false, self_a, dl);
        // Redirect before contacting any leader -> IgnoredStale!
        assert_eq!(
            att2.on_redirect(
                ElectionRedirectV3 {
                    generation: 1,
                    window: 0,
                    from: mid_m,
                    target: best_l,
                    selector: 9,
                    profile_standing: false,
                },
                &live_all,
                false,
                |_| false,
                |_| false,
                t0,
            ),
            ElectionStepV3::IgnoredStale
        );
        // Contact M (partial view), reject redirect from wrong peer (worst_w) as IgnoredStale!
        let live_only_m: BTreeSet<PeerId> = [mid_m].into_iter().collect();
        assert_eq!(
            att2.pick_window_target(&live_only_m, false, None, |_| false, |_| false, t0),
            ElectionStepV3::ContactLeader {
                peer: mid_m,
                window: 0,
                generation: 1,
            }
        );
        assert_eq!(
            att2.on_redirect(
                ElectionRedirectV3 {
                    generation: 1,
                    window: 0,
                    from: worst_w,
                    target: best_l,
                    selector: 9,
                    profile_standing: false,
                },
                &live_all,
                false,
                |_| false,
                |_| false,
                t0,
            ),
            ElectionStepV3::IgnoredStale
        );
        // Real redirect M -> W (worse rank) ends window 0!
        assert!(matches!(
            att2.on_redirect(
                ElectionRedirectV3 {
                    generation: 1,
                    window: 0,
                    from: mid_m,
                    target: worst_w,
                    selector: 9,
                    profile_standing: false,
                },
                &live_all,
                false,
                |_| false,
                |_| false,
                t0,
            ),
            ElectionStepV3::EndWindow {
                reason: ElectionWindowEnd::NonImprovingRedirect,
                exhausted_windows: false,
                ..
            }
        ));
        assert_eq!(att2.window_index(), 1);
        assert_eq!(att2.phase(), ElectionPhaseV3::Idle);

        // Case 3 (P1-15): Dynamic self-eligibility & leader step-down waiter drainage!
        // Make self lead when alone, then a strictly better leader arrives -> StepDownAndDrainWaiters!
        let better = (10..500u16)
            .map(peer)
            .find(|&p| leader_rank_v3(run, view, 0, 9, p) < leader_rank_v3(run, view, 0, 9, self_a))
            .expect("find better ranked peer");
        let mut att3 = ElectionAttemptV3::new(run, view, 0, 9, 9, false, self_a, dl);
        let empty = BTreeSet::new();
        assert_eq!(
            att3.pick_window_target(&empty, true, None, |_| false, |_| false, t0),
            ElectionStepV3::LeadSelf {
                window: 0,
                generation: 1,
            }
        );
        let with_better: BTreeSet<PeerId> = [better].into_iter().collect();
        assert_eq!(
            att3.revalidate_leadership(1, 0, &with_better, true, |_| false, |_| false, t0),
            ElectionStepV3::StepDownAndDrainWaiters {
                new_leader: better,
                window: 0,
                generation: 1,
            }
        );

        // Reset bumps generation so old callbacks from gen 1 are rejected; deadline blocks reset!
        assert!(att3.reset_for_fresh_membership(t0 + Duration::from_secs(1)));
        assert_eq!(att3.generation(), 2);
        assert_eq!(
            att3.on_target_failed_or_refused(1, 0, better, t0 + Duration::from_secs(1)),
            ElectionStepV3::IgnoredStale
        );
        assert!(!att3.reset_for_fresh_membership(dl));
        assert_eq!(att3.phase(), ElectionPhaseV3::DeadlineExpired);

        // Backoff progression: 250, 500, 1000, 2000, 4000, 5000, 5000 ms.
        let expected_ms = [250, 500, 1000, 2000, 4000, 5000, 5000];
        for (i, &ms) in expected_ms.iter().enumerate() {
            assert_eq!(
                ElectionAttemptV3::backoff_for_retry(i as u32),
                Duration::from_millis(ms)
            );
        }
    }
}
