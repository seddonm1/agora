//! Single-stage `StageProgress` gossip table and round-trigger tracking.
//!
//! Peers broadcast compact progress records deduplicated by
//! `(author, incarnation, sequence)`. Stale entries expire after [`TTL`].
//! Observers and Ghost peers are excluded from round-trigger token sums and
//! matchmaker election.

use std::{collections::BTreeMap, time::Duration};

use serde::{Deserialize, Serialize};

use super::{AveragingMode, MAX_PEERS, PeerId, RunId};

/// Interval between periodic progress heartbeats (5 seconds).
pub const HEARTBEAT: Duration = Duration::from_secs(5);

/// Lifetime of a remote progress record from local receipt (30 seconds).
pub const TTL: Duration = Duration::from_secs(30);

/// Compact authenticated progress announcement for one stage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StageProgress<A> {
    /// Originating peer identity.
    pub author: PeerId,
    /// Process incarnation ID (distinguishes restarts of the same identity).
    pub incarnation: u64,
    /// Strictly increasing sequence number within `(author, incarnation)`.
    pub sequence: u64,
    /// Reachable network address (or simulation handle).
    pub address: A,
    /// Compatible run digest.
    pub run_id: RunId,
    /// Pipeline stage index (0 in single-stage Phase 1).
    pub stage_id: u16,
    /// Highest completed SPARTA round on this peer.
    pub stage_round: u64,
    /// Last terminal attempt, including rolled-back rounds.
    pub closed_round: u64,
    /// Valid tokens applied locally since the last SPARTA snapshot.
    pub since_sync_tokens: u64,
    /// Estimated upload bandwidth in Mbps (used for reducer load balancing only).
    pub bandwidth_mbps: f32,
    /// Participation mode in AllReduce rounds.
    pub mode: AveragingMode,
    /// Round number this peer is currently ready to average, if any.
    pub looking_for_round: Option<u64>,
    /// Whether this peer is in Ghost warmup (excluded from token triggers).
    pub ghost: bool,
}

/// Local state to include in the next signed broadcast.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalProgress {
    /// Highest completed SPARTA round.
    pub stage_round: u64,
    /// Last terminal attempt, including rolled-back rounds.
    pub closed_round: u64,
    /// Valid tokens applied since the last snapshot.
    pub since_sync_tokens: u64,
    /// Estimated upload bandwidth in Mbps.
    pub bandwidth_mbps: f32,
    /// Local averaging mode.
    pub mode: AveragingMode,
    /// Round currently being sought for matchmaking, if any.
    pub looking_for_round: Option<u64>,
    /// Whether the local peer is in Ghost warmup.
    pub ghost: bool,
}

/// Input events to [`ProgressTable::handle`].
pub enum Event<A> {
    /// Periodic heartbeat timer fired.
    Timer,
    /// Immediate broadcast requested (e.g. new gossip neighbor connected).
    Refresh,
    /// Local progress changed; broadcast immediately.
    Update(LocalProgress),
    /// An authenticated remote progress record arrived.
    Received(StageProgress<A>),
}

/// Outbound announcement requested by [`ProgressTable::handle`].
#[derive(Clone, Debug, PartialEq)]
pub struct Broadcast {
    /// Local incarnation ID.
    pub incarnation: u64,
    /// Monotonic sequence number within this incarnation.
    pub sequence: u64,
    /// Current local progress fields.
    pub progress: LocalProgress,
}

/// Effects returned by [`ProgressTable::handle`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Effects<A> {
    /// Newly accepted address, never supplied for replayed announcements.
    pub accepted_address: Option<A>,
    /// Identities removed on this event.
    pub expired: Vec<PeerId>,
    /// Outbound broadcast to publish now, if due.
    pub broadcast: Option<Broadcast>,
    /// Whether a remote peer entry was inserted or updated.
    pub table_changed: bool,
}

struct Entry<A> {
    record: StageProgress<A>,
    expires: Duration,
}

/// Local view of live peers on one stage gossip topic.
pub struct ProgressTable<A> {
    local: PeerId,
    incarnation: u64,
    run_id: RunId,
    stage_id: u16,
    local_state: LocalProgress,
    sequence: u64,
    retired: BTreeMap<(PeerId, u64), (u64, Duration)>,
    next_heartbeat: Duration,
    peers: BTreeMap<PeerId, Entry<A>>,
}

impl<A> ProgressTable<A> {
    pub(crate) fn resume(&mut self, seq: u64) {
        self.sequence = seq;
    }
    /// Creates an empty progress table for `(local, incarnation, run_id, stage_id)`.
    pub fn new(
        local: PeerId,
        incarnation: u64,
        run_id: RunId,
        stage_id: u16,
        initial: LocalProgress,
    ) -> Self {
        Self {
            local,
            incarnation,
            run_id,
            stage_id,
            local_state: initial,
            sequence: 0,
            retired: BTreeMap::new(),
            next_heartbeat: Duration::ZERO,
            peers: BTreeMap::new(),
        }
    }

    /// Removes a peer immediately (e.g. after it is banned on the organization topic).
    pub fn remove_peer(&mut self, peer: &PeerId) -> bool {
        self.peers.remove(peer).is_some()
    }

    /// Returns the local peer identity.
    pub fn local_id(&self) -> PeerId {
        self.local
    }

    /// Returns the compatible run fingerprint.
    pub fn run_id(&self) -> RunId {
        self.run_id
    }

    /// Returns the stage index tracked by this table.
    pub fn stage_id(&self) -> u16 {
        self.stage_id
    }

    /// Returns the absolute timestamp of the next periodic heartbeat.
    pub fn next_heartbeat(&self) -> Duration {
        self.next_heartbeat
    }

    /// Returns the earliest expiry timestamp among currently live remote entries.
    pub fn next_expiry(&self, now: Duration) -> Option<Duration> {
        self.peers.values().map(|e| e.expires.max(now)).min()
    }

    /// Processes one event at `now` and returns any required effects.
    pub fn handle(&mut self, now: Duration, event: Event<A>) -> Effects<A>
    where
        A: Clone,
    {
        self.retired.retain(|_, (_, until)| now < *until);
        let mut expired = vec![];
        self.peers.retain(|id, entry| {
            if now >= entry.expires {
                self.retired.insert(
                    (*id, entry.record.incarnation),
                    (entry.record.sequence, now.saturating_add(2 * TTL)),
                );
                expired.push(*id);
                false
            } else {
                true
            }
        });
        while self.retired.len() > 4 * MAX_PEERS {
            let key = *self
                .retired
                .iter()
                .min_by_key(|(_, (_, until))| *until)
                .unwrap()
                .0;
            self.retired.remove(&key);
        }
        let mut effects = Effects {
            broadcast: None,
            accepted_address: None,
            table_changed: !expired.is_empty(),
            expired,
        };
        let immediate = match event {
            Event::Timer => false,
            Event::Refresh => true,
            Event::Update(local_state) => {
                self.local_state = local_state;
                true
            }
            Event::Received(record) => {
                let address = record.address.clone();
                if self.observe(now, record) {
                    effects.table_changed = true;
                    effects.accepted_address = Some(address);
                }
                false
            }
        };
        if now >= self.next_heartbeat {
            self.next_heartbeat = now.saturating_add(HEARTBEAT);
        } else if !immediate {
            return effects;
        }
        self.sequence += 1;
        effects.broadcast = Some(Broadcast {
            incarnation: self.incarnation,
            sequence: self.sequence,
            progress: self.local_state.clone(),
        });
        effects
    }

    fn observe(&mut self, now: Duration, record: StageProgress<A>) -> bool {
        if record.author == self.local {
            return false;
        }
        if record.run_id != self.run_id || record.stage_id != self.stage_id {
            return false;
        }
        if !record.bandwidth_mbps.is_finite() || record.bandwidth_mbps < 0.0 {
            return false;
        }
        if record.stage_round > record.closed_round
            || record
                .looking_for_round
                .is_some_and(|r| r <= record.closed_round)
            || (record.mode == AveragingMode::Observer
                && (record.ghost || record.since_sync_tokens != 0))
            || self
                .retired
                .get(&(record.author, record.incarnation))
                .is_some_and(|(seq, _)| record.sequence <= *seq)
        {
            return false;
        }
        if let Some(existing) = self.peers.get(&record.author) {
            let old = &existing.record;
            if record.incarnation != old.incarnation
                || record.sequence <= old.sequence
                || record.closed_round < old.closed_round
                || record.stage_round < old.stage_round
            {
                return false;
            }
        } else if self.peers.len() >= MAX_PEERS * 2 {
            return false;
        }
        self.peers.insert(
            record.author,
            Entry {
                record,
                expires: now.saturating_add(TTL),
            },
        );
        true
    }

    /// Iterates over live, compatible remote peer records in ascending [`PeerId`] order.
    pub fn live_peers(&self, now: Duration) -> impl Iterator<Item = &StageProgress<A>> {
        self.peers
            .values()
            .filter(move |e| now < e.expires)
            .map(|e| &e.record)
    }

    /// Looks up a live remote peer's address by identity.
    pub fn address(&self, now: Duration, peer: &PeerId) -> Option<&A> {
        self.peers
            .get(peer)
            .filter(|e| now < e.expires)
            .map(|e| &e.record.address)
    }

    /// Returns the number of live remote `Normal` non-ghost trainers.
    pub fn live_normal_trainers(&self, now: Duration) -> usize {
        self.live_peers(now).filter(|p| p.eligible_normal()).count()
    }

    /// Returns the highest completed `stage_round` among compatible, live,
    /// non-ghost `Normal` trainers (including the local peer if eligible).
    pub fn global_stage_round(&self, now: Duration) -> u64 {
        let local_max = if self.local_state.mode == AveragingMode::Normal && !self.local_state.ghost
        {
            self.local_state.stage_round
        } else {
            0
        };
        self.live_peers(now)
            .filter(|p| p.eligible_normal())
            .map(|p| p.stage_round)
            .fold(local_max, u64::max)
    }

    /// Sums `since_sync_tokens` across all live, compatible, non-ghost `Normal`
    /// trainers (including local if eligible). Observers and Ghosts are excluded.
    pub fn stage_since_sync_tokens(&self, now: Duration) -> u64 {
        let mut total = if self.local_state.mode == AveragingMode::Normal && !self.local_state.ghost
        {
            self.local_state.since_sync_tokens
        } else {
            0
        };
        for p in self.live_peers(now) {
            if p.eligible_normal() {
                total = total.saturating_add(p.since_sync_tokens);
            }
        }
        total
    }

    /// Returns `Some(r)` if any live, compatible, non-ghost `Normal` remote peer
    /// is advertising `looking_for_round == Some(r)` with `r > local_round`.
    pub fn remote_triggered_round(&self, now: Duration, local_round: u64) -> Option<u64> {
        self.live_peers(now)
            .filter(|p| p.eligible_normal())
            .filter_map(|p| p.looking_for_round)
            .filter(|&r| r > local_round)
            .max()
    }

    /// Selects the ephemeral matchmaker for `round`: the lowest `PeerId` among
    /// live `Normal` peers advertising `looking_for_round == Some(round)`
    /// (including local if eligible), skipping any identities in `excluded`.
    pub fn matchmaker_for(&self, now: Duration, round: u64, excluded: &[PeerId]) -> Option<PeerId> {
        let mut candidates: Vec<PeerId> = self
            .live_peers(now)
            .filter(|p| {
                p.eligible_normal()
                    && p.looking_for_round == Some(round)
                    && !excluded.contains(&p.author)
            })
            .map(|p| p.author)
            .collect();
        if self.local_state.mode == AveragingMode::Normal
            && !self.local_state.ghost
            && self.local_state.looking_for_round == Some(round)
            && !excluded.contains(&self.local)
        {
            candidates.push(self.local);
        }
        candidates.into_iter().min()
    }
}
impl<A> StageProgress<A> {
    /// Only live normal trainers can trigger, elect or advance a stage.
    pub fn eligible_normal(&self) -> bool {
        self.mode == AveragingMode::Normal && !self.ghost
    }

    /// Live non-ghost read-only observer eligible to receive averaged means.
    pub fn eligible_observer(&self) -> bool {
        self.mode == AveragingMode::Observer && !self.ghost && self.since_sync_tokens == 0
    }
}
impl LocalProgress {
    /// Initial progress of an ordinary trainer.
    pub fn trainer(bandwidth_mbps: f32) -> Self {
        Self {
            stage_round: 0,
            closed_round: 0,
            since_sync_tokens: 0,
            bandwidth_mbps,
            mode: AveragingMode::Normal,
            looking_for_round: None,
            ghost: false,
        }
    }

    /// Initial progress of a CPU-only Full Observer.
    pub fn observer(bandwidth_mbps: f32) -> Self {
        Self {
            mode: AveragingMode::Observer,
            ..Self::trainer(bandwidth_mbps)
        }
    }

    /// Validates invariants on initial or updated local progress before registration.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.bandwidth_mbps.is_finite() && self.bandwidth_mbps >= 0.0,
            "invalid bandwidth_mbps"
        );
        anyhow::ensure!(
            self.stage_round <= self.closed_round,
            "stage_round {} exceeds closed_round {}",
            self.stage_round,
            self.closed_round
        );
        if let Some(r) = self.looking_for_round {
            anyhow::ensure!(
                r > self.closed_round,
                "looking_for_round {r} must exceed closed_round {}",
                self.closed_round
            );
        }
        if self.mode == AveragingMode::Observer {
            anyhow::ensure!(
                !self.ghost && self.since_sync_tokens == 0,
                "observer cannot be ghost or hold token credit"
            );
        }
        Ok(())
    }
}
