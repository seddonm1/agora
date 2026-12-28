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
            self.round > 0
                && self.bandwidth_mbps.is_finite()
                && self.bandwidth_mbps >= 0.
                && self.mode != AveragingMode::Observer,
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
    /// Checks local identity and every binding before reserving a route.
    pub fn validate_for(
        &self,
        req: &JoinGroupReq,
        leader: PeerId,
        local: PeerId,
        limits: RoundLimits,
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
        ensure!(
            (2..=limits.max_members as usize).contains(&peers.len())
                && peers.windows(2).all(|p| p[0].0 < p[1].0)
                && peers.iter().all(|p| p.1 != AveragingMode::Observer)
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
    /// Digest bound to every stream opening.
    pub fn digest(&self) -> Result<[u8; 32]> {
        Ok(*blake3::hash(&postcard::to_allocvec(self)?).as_bytes())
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
#[derive(Debug, Serialize, Deserialize)]
pub enum MatchmakingReply {
    /// Try again before the current attempt expires.
    Pending,
    /// A lower eligible leader appeared.
    Redirect(PeerId),
    /// Incompatible or duplicate request.
    Rejected(Reason),
    /// Window expired without a second member.
    SoloSkip,
    /// No eligible reducer.
    NoReducers,
    /// A single agreed plan.
    Formed(GroupInfo),
}
/// Stable rejection codes.
#[derive(Debug, Serialize, Deserialize)]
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
/// A bounded leader window.
pub struct Matchmaker {
    local: JoinGroupReq,
    members: BTreeMap<PeerId, (AveragingMode, f32)>,
}
impl Matchmaker {
    /// Opens a window including its leader.
    pub fn new(local: JoinGroupReq) -> Result<Self> {
        local.validate()?;
        ensure!(local.mode == AveragingMode::Normal, "leader is not normal");
        let members = BTreeMap::from([(local.peer_id, (local.mode, local.bandwidth_mbps))]);
        Ok(Self { local, members })
    }
    /// Number of distinct admitted members.
    pub fn members(&self) -> usize {
        self.members.len()
    }
    /// Admits a compatible authenticated join once.
    pub fn add_request(&mut self, mut req: JoinGroupReq, remote: PeerId) -> Result<()> {
        req.validate()?;
        ensure!(
            req.peer_id == remote
                && !self.members.contains_key(&remote)
                && self.members.len() < self.local.limits.max_members as usize,
            "invalid or duplicate join"
        );
        let entry = (req.mode, req.bandwidth_mbps);
        req.peer_id = self.local.peer_id;
        req.mode = self.local.mode;
        req.bandwidth_mbps = self.local.bandwidth_mbps;
        ensure!(req == self.local, "incompatible join");
        self.members.insert(remote, entry);
        Ok(())
    }
    /// Withdraws a remote admission whose reply channel closed or peer was banned.
    pub(crate) fn withdraw(&mut self, peer: &PeerId) {
        if *peer != self.local.peer_id {
            self.members.remove(peer);
        }
    }

    /// Seals this window once, allocating integer work by largest remainder.
    pub fn seal(self, group_id: GroupId) -> Result<MatchmakingReply> {
        if self.members.len() < 2 {
            return Ok(MatchmakingReply::SoloSkip);
        }
        let r = self.local;
        let n = r.limits.chunks(r.partition_elems)?;
        let normal: Vec<_> = self
            .members
            .iter()
            .filter(|(_, v)| v.0 == AveragingMode::Normal)
            .map(|(id, v)| (*id, f64::from(v.1)))
            .collect();
        let chunk_ranges = allocate_chunks(&normal, n, r.round)?;
        if chunk_ranges.is_empty() {
            return Ok(MatchmakingReply::NoReducers);
        }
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
            ordered_peers: self.members.into_iter().map(|(id, v)| (id, v.0)).collect(),
            chunk_ranges,
        };
        group.validate_for(&r, r.peer_id, r.peer_id, r.limits)?;
        Ok(MatchmakingReply::Formed(group))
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
