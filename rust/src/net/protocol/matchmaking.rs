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
