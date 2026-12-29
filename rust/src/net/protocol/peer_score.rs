//! Pure Sans-I/O local peer scoring and BitTorrent-style choking/probing (ADR 012 §5).
//!
//! Combines `rust-libp2p` GossipSub v1.1 local peer scoring (capped positive work,
//! periodic fixed-point decay, asymmetric failure penalties, graylist/choke thresholds)
//! with BitTorrent's local snubbing cooldowns and 1-in-8 optimistic probe selection.
//!
//! All state is strictly local, bounded per `(run, stage)`, driven exclusively by
//! caller-supplied monotonic [`Duration`] timestamps, and never used to invalidate a
//! structurally valid group agreement or re-rank the common leader election.

use std::{collections::BTreeMap, time::Duration};

use super::{PeerId, RunId};

/// Decay tick interval (60 seconds per ADR 012 §5).
pub const SCORE_DECAY_TICK: Duration = Duration::from_secs(60);
/// Maximum positive score cap (`good <= 32`).
pub const MAX_GOOD_SCORE: u16 = 32;
/// Maximum negative penalty cap (`bad <= 128`).
pub const MAX_BAD_SCORE: u16 = 128;
/// Maximum transient disconnect/timeout `bad` ceiling (`bad` from transients alone never exceeds 4).
pub const TRANSIENT_BAD_CEILING: u16 = 4;
/// Maximum tracked consecutive failure strikes (`strikes <= 6`, cooldown capped at 60s).
pub const MAX_STRIKES: u8 = 6;
/// Maximum local refusal cooldown per incident (60 seconds).
pub const MAX_COOLDOWN_SECS: u64 = 60;
/// Score threshold at or below which a peer is graylisted (`L <= -32`).
pub const GRAYLIST_THRESHOLD: i32 = -32;
/// Score threshold strictly below which a peer is choked (`-32 < L < -4`).
pub const CHOKE_THRESHOLD: i32 = -4;
/// Maximum retained local score entries per `(run_id, stage_id)`.
pub const MAX_SCORES_PER_STAGE: usize = 4_096;
/// Maximum active exchange coalescing entries retained per table.
pub const MAX_COALESCED_EXCHANGES: usize = 2_048;
/// Discretionary optimistic probe cadence (1 in every 8 discretionary choices).
pub const PROBE_INTERVAL: u64 = 8;

/// Independent local service scope scored per `(run, stage, peer)` (ADR 012 §5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ServiceKind {
    /// Matchmaking join/offer reliability (never re-ranks common election).
    Election,
    /// Sender contribution delivery observed by a reducer.
    Uploads,
    /// Assigned chunk reduction service observed by recipients.
    Reductions,
    /// Partial pipeline downstream edge RPC reliability.
    PipelineEdge,
    /// Observer checkpoint / follower service reliability.
    Observer,
}

/// Canonical lookup key for one peer's local score on one service.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScoreKey {
    /// Compatible training run identifier.
    pub run_id: RunId,
    /// Logical pipeline stage (`0..S`).
    pub stage_id: u16,
    /// Remote peer identity.
    pub peer: PeerId,
    /// Independent scored service class.
    pub service: ServiceKind,
}

/// Direct locally observed outcome for one exchange or pinned service attempt.
///
/// Ordered strictly by severity so coalescing multiple observations from the same
/// exchange/attempt retains the largest failure (ADR 012 §5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScoreOutcome {
    /// Local pressure, cancellation, downstream failure, unavailable view, or
    /// incomparable/inconclusive audit: causes zero score change.
    NoChange = 0,
    /// Completed useful, timely, validated work (`good = min(32, good + 2)`, `strikes -= 1`).
    Success = 1,
    /// Attributable disconnect or missed service deadline (`bad += 2` up to ceiling `4`).
    TransientFailure = 2,
    /// Direct enforced SENTINEL rejection (`bad += 12`).
    SentinelRejection = 3,
    /// Locally recomputed ADR 012 §9 numerical divergence on identical authenticated inputs
    /// (`bad += 24`, clears `good = 0`).
    NumericalDivergence = 4,
    /// Wrong binding, invalid signature, or malformed payload on authenticated stream
    /// (`bad += 64`, clears `good = 0`).
    ProtocolViolation = 5,
}

/// Local eligibility classification derived from `L = good - bad` and active cooldown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScoreClass {
    /// Peer is eligible for normal service (`L >= -4` and not in refusal cooldown).
    Accept,
    /// Peer is soft-choked (`-32 < L < -4` or in cooldown); eligible for 1-in-8
    /// discretionary probe ONLY once cooldown expires.
    Choked,
    /// Peer is locally graylisted (`L <= -32`); refused for this service without probing.
    Graylisted,
}

/// Per-`(run, stage, peer, service)` local score state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerScoreEntry {
    /// Bounded positive credit (`0..=32`).
    pub good: u16,
    /// Bounded failure penalty (`0..=128`).
    pub bad: u16,
    /// Consecutive failure strike counter (`0..=6`).
    pub strikes: u8,
    /// Monotonic time of last applied 60s decay tick (preserves sub-60s remainder).
    pub last_tick: Duration,
    /// Monotonic refusal cooldown expiry (`<= now` means cooldown expired).
    pub cooldown_until: Duration,
    /// Last monotonic observation time (used for inactive eviction ordering).
    pub last_activity: Duration,
    /// Last monotonic time this entry was selected for an optimistic discretionary probe.
    pub last_probed: Option<Duration>,
    /// Operator-pinned or actively leased entry immune from eviction and probe replacement.
    pub pinned: bool,
}

/// Exact delta applied by one coalesced exchange record so upgrades can undo the prior
/// observation without drift even across caps or interleaved exchanges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CoalescedRecord {
    outcome: ScoreOutcome,
    applied_good: u16,
    applied_bad: u16,
    applied_strikes_add: u8,
    applied_strikes_sub: u8,
    cleared_good: u16,
    prev_cooldown_until: Duration,
    recorded_at: Duration,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct OutcomeDelta {
    applied_good: u16,
    applied_bad: u16,
    applied_strikes_add: u8,
    applied_strikes_sub: u8,
    cleared_good: u16,
    prev_cooldown_until: Duration,
}

impl PeerScoreEntry {
    fn neutral(now: Duration) -> Self {
        Self {
            good: 0,
            bad: 0,
            strikes: 0,
            last_tick: now,
            cooldown_until: Duration::ZERO,
            last_activity: now,
            last_probed: None,
            pinned: false,
        }
    }

    /// Net local score `L = good - bad`.
    #[inline]
    pub fn net_score(&self) -> i32 {
        i32::from(self.good) - i32::from(self.bad)
    }

    /// Returns `true` when all decayed counters are zero and cooldown has elapsed.
    #[inline]
    pub fn is_zero(&self, now: Duration) -> bool {
        self.good == 0 && self.bad == 0 && self.strikes == 0 && now >= self.cooldown_until
    }

    /// Advances whole 60s decay ticks up to `now`, carrying sub-60s remainder and
    /// stopping early once all counters reach zero (ADR 012 §5).
    pub fn apply_decay(&mut self, now: Duration) {
        if now <= self.last_tick {
            return;
        }
        let elapsed = now - self.last_tick;
        let ticks = elapsed.as_secs() / SCORE_DECAY_TICK.as_secs();
        if ticks == 0 {
            return;
        }
        // Carry remainder accurately by advancing `last_tick` by exact whole ticks.
        let advance = Duration::from_secs(ticks.saturating_mul(SCORE_DECAY_TICK.as_secs()));
        self.last_tick = self.last_tick.saturating_add(advance);

        for _ in 0..ticks {
            if self.good == 0 && self.bad == 0 && self.strikes == 0 {
                break;
            }
            self.good = ((u32::from(self.good) * 7) / 8) as u16;
            self.bad = ((u32::from(self.bad) * 3) / 4) as u16;
            self.strikes = self.strikes.saturating_sub(1);
        }
    }

    /// Current classification after decay at monotonic time `now`.
    pub fn class_at(&mut self, now: Duration) -> ScoreClass {
        self.apply_decay(now);
        let l = self.net_score();
        if l <= GRAYLIST_THRESHOLD {
            ScoreClass::Graylisted
        } else if l < CHOKE_THRESHOLD || now < self.cooldown_until {
            ScoreClass::Choked
        } else {
            ScoreClass::Accept
        }
    }

    /// Returns `true` if this entry is currently choked, NOT graylisted, and past its
    /// refusal cooldown (eligible for a 1-in-8 discretionary probe).
    pub fn is_probe_eligible(&mut self, now: Duration) -> bool {
        self.apply_decay(now);
        let l = self.net_score();
        l > GRAYLIST_THRESHOLD && l < CHOKE_THRESHOLD && now >= self.cooldown_until
    }

    fn apply_outcome(
        &mut self,
        outcome: ScoreOutcome,
        service: ServiceKind,
        now: Duration,
    ) -> OutcomeDelta {
        self.apply_decay(now);
        self.last_activity = now;
        let prev_good = self.good;
        let prev_bad = self.bad;
        let prev_strikes = self.strikes;
        let prev_cooldown_until = self.cooldown_until;
        match outcome {
            ScoreOutcome::NoChange => {}
            ScoreOutcome::Success => {
                self.good = self.good.saturating_add(2).min(MAX_GOOD_SCORE);
                self.strikes = self.strikes.saturating_sub(1);
            }
            ScoreOutcome::TransientFailure => {
                if self.bad < TRANSIENT_BAD_CEILING {
                    self.bad = self.bad.saturating_add(2).min(TRANSIENT_BAD_CEILING);
                }
                self.apply_strike_cooldown(now);
            }
            ScoreOutcome::SentinelRejection => {
                self.bad = self.bad.saturating_add(12).min(MAX_BAD_SCORE);
                self.apply_strike_cooldown(now);
            }
            ScoreOutcome::NumericalDivergence => {
                // ADR 012 §5: Add 24 to `bad` for reductions and clear `good`.
                if service == ServiceKind::Reductions {
                    self.bad = self.bad.saturating_add(24).min(MAX_BAD_SCORE);
                    self.good = 0;
                    self.apply_strike_cooldown(now);
                }
            }
            ScoreOutcome::ProtocolViolation => {
                self.bad = self.bad.saturating_add(64).min(MAX_BAD_SCORE);
                self.good = 0;
                self.apply_strike_cooldown(now);
            }
        }
        OutcomeDelta {
            applied_good: self.good.saturating_sub(prev_good),
            applied_bad: self.bad.saturating_sub(prev_bad),
            applied_strikes_add: self.strikes.saturating_sub(prev_strikes),
            applied_strikes_sub: prev_strikes.saturating_sub(self.strikes),
            cleared_good: prev_good.saturating_sub(self.good),
            prev_cooldown_until,
        }
    }

    fn undo_delta(&mut self, rec: CoalescedRecord) {
        self.good = self
            .good
            .saturating_sub(rec.applied_good)
            .saturating_add(rec.cleared_good)
            .min(MAX_GOOD_SCORE);
        self.bad = self.bad.saturating_sub(rec.applied_bad);
        self.strikes = self
            .strikes
            .saturating_sub(rec.applied_strikes_add)
            .saturating_add(rec.applied_strikes_sub)
            .min(MAX_STRIKES);
        if rec.applied_strikes_add > 0 && self.cooldown_until > rec.prev_cooldown_until {
            self.cooldown_until = rec.prev_cooldown_until;
        }
    }

    fn apply_strike_cooldown(&mut self, now: Duration) {
        self.strikes = self.strikes.saturating_add(1).min(MAX_STRIKES);
        let secs = (1u64 << u32::from(self.strikes)).min(MAX_COOLDOWN_SECS);
        let until = now.saturating_add(Duration::from_secs(secs));
        if until > self.cooldown_until {
            self.cooldown_until = until;
        }
    }
}

/// Bounded pure Sans-I/O local peer score table implementing ADR 012 §5.
#[derive(Clone, Debug, Default)]
pub struct PeerScoreTable {
    entries: BTreeMap<ScoreKey, PeerScoreEntry>,
    /// Per-stage entry count enforcing [`MAX_SCORES_PER_STAGE`].
    stage_counts: BTreeMap<(RunId, u16), usize>,
    /// Bounded coalescing map `(exchange_id, key) -> CoalescedRecord` so each
    /// exchange or pinned service attempt applies at most one net outcome per peer.
    coalesced: BTreeMap<(u64, ScoreKey), CoalescedRecord>,
    /// Per-`(run, stage, service)` discretionary choice counter for 1-in-8 probing.
    discretionary_choices: BTreeMap<(RunId, u16, ServiceKind), u64>,
}

impl PeerScoreTable {
    /// Creates an empty local score table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of retained score entries across all stages.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no entries are retained.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of retained entries for `(run_id, stage_id)`.
    pub fn stage_len(&self, run_id: RunId, stage_id: u16) -> usize {
        self.stage_counts
            .get(&(run_id, stage_id))
            .copied()
            .unwrap_or(0)
    }

    /// Marks or clears `pinned` on `key` (pinned entries are immune from eviction).
    pub fn set_pinned(&mut self, key: ScoreKey, pinned: bool, now: Duration) {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.apply_decay(now);
            entry.pinned = pinned;
            entry.last_activity = now;
        } else if pinned && self.ensure_stage_capacity(key.run_id, key.stage_id, now) {
            let mut entry = PeerScoreEntry::neutral(now);
            entry.pinned = true;
            self.entries.insert(key, entry);
            *self
                .stage_counts
                .entry((key.run_id, key.stage_id))
                .or_insert(0) += 1;
        }
    }

    /// Records a direct observation immediately (without exchange coalescing).
    pub fn record(&mut self, key: ScoreKey, outcome: ScoreOutcome, now: Duration) {
        if outcome == ScoreOutcome::NoChange {
            return;
        }
        if !self.entries.contains_key(&key) {
            if !self.ensure_stage_capacity(key.run_id, key.stage_id, now) {
                return;
            }
            self.entries.insert(key, PeerScoreEntry::neutral(now));
            *self
                .stage_counts
                .entry((key.run_id, key.stage_id))
                .or_insert(0) += 1;
        }
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.apply_outcome(outcome, key.service, now);
        }
    }

    /// Coalesces observations for `(exchange_id, key)`: records at most one outcome per
    /// accepted exchange or pinned service attempt, with the largest failure taking precedence
    /// (never multiplying points by chunks or bytes — ADR 012 §5).
    ///
    /// Returns `true` if `outcome` upgraded and mutated the peer's score.
    pub fn record_coalesced(
        &mut self,
        exchange_id: u64,
        key: ScoreKey,
        outcome: ScoreOutcome,
        now: Duration,
    ) -> bool {
        if outcome == ScoreOutcome::NoChange
            || (outcome == ScoreOutcome::NumericalDivergence
                && key.service != ServiceKind::Reductions)
        {
            return false;
        }
        let ckey = (exchange_id, key);
        if let Some(&prev) = self.coalesced.get(&ckey) {
            if outcome <= prev.outcome {
                return false;
            }
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.apply_decay(now);
                entry.undo_delta(prev);
                let delta = entry.apply_outcome(outcome, key.service, now);
                self.coalesced.insert(
                    ckey,
                    CoalescedRecord {
                        outcome,
                        applied_good: delta.applied_good,
                        applied_bad: delta.applied_bad,
                        applied_strikes_add: delta.applied_strikes_add,
                        applied_strikes_sub: delta.applied_strikes_sub,
                        cleared_good: delta.cleared_good,
                        prev_cooldown_until: delta.prev_cooldown_until,
                        recorded_at: now,
                    },
                );
            }
            return true;
        }

        if self.coalesced.len() >= MAX_COALESCED_EXCHANGES {
            // Evict oldest coalescing record deterministically by (timestamp, exchange_id, key).
            if let Some(oldest_k) = self
                .coalesced
                .iter()
                .min_by_key(|((eid, k), rec)| (rec.recorded_at, *eid, *k))
                .map(|(&k, _)| k)
            {
                self.coalesced.remove(&oldest_k);
            }
        }
        if !self.entries.contains_key(&key) {
            if !self.ensure_stage_capacity(key.run_id, key.stage_id, now) {
                return false;
            }
            self.entries.insert(key, PeerScoreEntry::neutral(now));
            *self
                .stage_counts
                .entry((key.run_id, key.stage_id))
                .or_insert(0) += 1;
        }
        let delta = self
            .entries
            .get_mut(&key)
            .expect("entry just ensured")
            .apply_outcome(outcome, key.service, now);
        self.coalesced.insert(
            ckey,
            CoalescedRecord {
                outcome,
                applied_good: delta.applied_good,
                applied_bad: delta.applied_bad,
                applied_strikes_add: delta.applied_strikes_add,
                applied_strikes_sub: delta.applied_strikes_sub,
                cleared_good: delta.cleared_good,
                prev_cooldown_until: delta.prev_cooldown_until,
                recorded_at: now,
            },
        );
        true
    }

    /// Returns the peer's current [`ScoreClass`] after applying elapsed 60s decay ticks.
    ///
    /// Unknown peers start neutral (`good = 0, bad = 0 -> ScoreClass::Accept`).
    pub fn classify(&mut self, key: ScoreKey, now: Duration) -> ScoreClass {
        match self.entries.get_mut(&key) {
            Some(entry) => entry.class_at(now),
            None => ScoreClass::Accept,
        }
    }

    /// Inspects a peer's decayed entry snapshot if present.
    pub fn entry_at(&mut self, key: ScoreKey, now: Duration) -> Option<PeerScoreEntry> {
        let entry = self.entries.get_mut(&key)?;
        entry.apply_decay(now);
        Some(*entry)
    }

    /// Selects an optional 1-in-8 discretionary probe candidate from `choked_candidates`
    /// (all must already have passed role, ban, health, and capacity filters).
    ///
    /// Picks the choked, non-graylisted, post-cooldown candidate with the oldest
    /// `last_probed` timestamp (never probed first), breaking ties by ascending `PeerId`.
    /// Declines probing if all retained entries in `(run_id, stage_id)` are pinned.
    pub fn select_discretionary_probe(
        &mut self,
        run_id: RunId,
        stage_id: u16,
        service: ServiceKind,
        choked_candidates: &[PeerId],
        now: Duration,
    ) -> Option<PeerId> {
        let counter = self
            .discretionary_choices
            .entry((run_id, stage_id, service))
            .or_insert(0);
        *counter = counter.saturating_add(1);
        if !(*counter).is_multiple_of(PROBE_INTERVAL) {
            return None;
        }
        if choked_candidates.is_empty() {
            return None;
        }
        // ADR 012 §5: Decline new probes if all entries in this stage are pinned.
        let stage_entries = self.stage_len(run_id, stage_id);
        if stage_entries >= MAX_SCORES_PER_STAGE
            && self
                .entries
                .iter()
                .filter(|(k, _)| k.run_id == run_id && k.stage_id == stage_id)
                .all(|(_, e)| e.pinned)
        {
            return None;
        }

        let mut best: Option<(Option<Duration>, PeerId)> = None;
        for &peer in choked_candidates {
            let key = ScoreKey {
                run_id,
                stage_id,
                peer,
                service,
            };
            let Some(entry) = self.entries.get_mut(&key) else {
                continue;
            };
            if !entry.is_probe_eligible(now) {
                continue;
            }
            let rank = (entry.last_probed, peer);
            if best.is_none_or(|b| rank < b) {
                best = Some(rank);
            }
        }
        if let Some((_, chosen)) = best {
            let key = ScoreKey {
                run_id,
                stage_id,
                peer: chosen,
                service,
            };
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.last_probed = Some(now);
                entry.last_activity = now;
            }
            Some(chosen)
        } else {
            None
        }
    }

    /// Ensures `(run_id, stage_id)` has capacity for one more entry, evicting inactive zero
    /// entries first, then oldest inactive by `(last_activity, peer, service)` (ADR 012 §5).
    fn ensure_stage_capacity(&mut self, run_id: RunId, stage_id: u16, now: Duration) -> bool {
        if self.stage_len(run_id, stage_id) < MAX_SCORES_PER_STAGE {
            return true;
        }
        // Decay stage entries lazily to discover newly-zeroed inactive entries.
        let mut best_zero: Option<(Duration, ScoreKey)> = None;
        let mut best_oldest: Option<(Duration, ScoreKey)> = None;
        for (&k, e) in &mut self.entries {
            if k.run_id != run_id || k.stage_id != stage_id || e.pinned {
                continue;
            }
            e.apply_decay(now);
            let cand = (e.last_activity, k);
            if e.is_zero(now) {
                if best_zero.is_none_or(|b| cand < b) {
                    best_zero = Some(cand);
                }
            } else if best_oldest.is_none_or(|b| cand < b) {
                best_oldest = Some(cand);
            }
        }
        let victim = best_zero.or(best_oldest).map(|(_, k)| k);
        let Some(victim_key) = victim else {
            return false; // All entries in this stage are pinned!
        };
        if self.entries.remove(&victim_key).is_some()
            && let Some(cnt) = self.stage_counts.get_mut(&(run_id, stage_id))
        {
            *cnt = cnt.saturating_sub(1);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peer(n: u8) -> PeerId {
        let mut id = [0u8; 32];
        id[0] = n;
        id
    }

    fn key(n: u8, service: ServiceKind) -> ScoreKey {
        ScoreKey {
            run_id: [0x11; 32],
            stage_id: 0,
            peer: peer(n),
            service,
        }
    }

    /// Scenario: Inject a burst of transient disconnects/timeouts on a fresh peer, advance
    /// monotonic time across strike cooldowns without completing any round, and verify
    /// decay and transient ceiling behavior.
    /// Guarantees: Transient failures cap `bad` at 4 (never crossing the `L < -4` choke
    /// threshold), impose short `2^strikes` cooldowns (`2s`, `4s`, ..., capped at `60s`),
    /// and expire purely on monotonic time without needing a completed round (ADR 012 §5, P1-2).
    #[test]
    fn transient_burst_caps_at_four_and_uses_short_monotonic_cooldowns() {
        let mut tbl = PeerScoreTable::new();
        let k = key(1, ServiceKind::PipelineEdge);
        let t0 = Duration::from_secs(100);

        // First transient failure: bad=2, strikes=1, cooldown=2s -> Choked during 2s, Accept after!
        tbl.record(k, ScoreOutcome::TransientFailure, t0);
        let e1 = tbl.entry_at(k, t0).unwrap();
        assert_eq!((e1.good, e1.bad, e1.strikes), (0, 2, 1));
        assert_eq!(
            tbl.classify(k, t0 + Duration::from_secs(1)),
            ScoreClass::Choked
        );
        assert_eq!(
            tbl.classify(k, t0 + Duration::from_secs(2)),
            ScoreClass::Accept
        );

        // Second consecutive transient: bad=4 (ceiling!), strikes=2, cooldown=4s -> still L = -4 (Accept after 4s!).
        let t1 = t0 + Duration::from_secs(3);
        tbl.record(k, ScoreOutcome::TransientFailure, t1);
        let e2 = tbl.entry_at(k, t1).unwrap();
        assert_eq!((e2.bad, e2.strikes), (4, 2));
        assert_eq!(
            tbl.classify(k, t1 + Duration::from_secs(3)),
            ScoreClass::Choked
        );
        assert_eq!(
            tbl.classify(k, t1 + Duration::from_secs(4)),
            ScoreClass::Accept
        );

        // Burst of 10 more transients: bad MUST stay capped at 4, strikes capped at 6, cooldown <= 60s.
        let mut t = t1 + Duration::from_secs(5);
        for _ in 0..10 {
            tbl.record(k, ScoreOutcome::TransientFailure, t);
            t += Duration::from_secs(1);
        }
        let eb = tbl.entry_at(k, t).unwrap();
        assert_eq!(eb.bad, TRANSIENT_BAD_CEILING);
        assert_eq!(eb.strikes, MAX_STRIKES);
        assert!(eb.cooldown_until <= t + Duration::from_secs(MAX_COOLDOWN_SECS));
        assert_eq!(
            tbl.classify(k, eb.cooldown_until),
            ScoreClass::Accept,
            "transient burst alone must never cross L < -4 choke threshold after cooldown"
        );
    }

    /// Scenario: Accumulate maximum positive score (`good = 32`), then inject SENTINEL
    /// rejection, numerical divergence, and protocol violation across separate services,
    /// coalescing multiple observations within a single exchange ID.
    /// Guarantees: Positive score caps at 32, failures apply asymmetric penalties isolated
    /// per service, coalescing retains only the largest failure per exchange without
    /// multiplying by chunks, and 60s decay carries remainder cleanly to zero (ADR 012 §5).
    #[test]
    fn asymmetric_penalties_service_isolation_coalescing_and_decay() {
        let mut tbl = PeerScoreTable::new();
        let k_red = key(2, ServiceKind::Reductions);
        let k_edge = key(2, ServiceKind::PipelineEdge);
        let t0 = Duration::from_secs(10);

        for i in 0..30 {
            tbl.record(k_red, ScoreOutcome::Success, t0 + Duration::from_secs(i));
        }
        assert_eq!(
            tbl.entry_at(k_red, t0 + Duration::from_secs(30))
                .unwrap()
                .good,
            MAX_GOOD_SCORE
        );

        // Coalesce: Success followed by SentinelRejection then repeated SentinelRejections on
        // same exchange_id=7 applies ONLY ONE SentinelRejection (+12, not +36) and undoes the +2!
        let t1 = t0 + Duration::from_secs(31);
        assert!(tbl.record_coalesced(7, k_red, ScoreOutcome::Success, t1));
        assert!(tbl.record_coalesced(7, k_red, ScoreOutcome::SentinelRejection, t1));
        assert!(!tbl.record_coalesced(7, k_red, ScoreOutcome::SentinelRejection, t1));
        assert!(!tbl.record_coalesced(7, k_red, ScoreOutcome::TransientFailure, t1));
        let e = tbl.entry_at(k_red, t1).unwrap();
        assert_eq!(e.bad, 12);
        assert_eq!(e.strikes, 1);

        // Numerical divergence clears good=0 and adds bad+=24 -> total bad=36, L=-36 -> Graylisted!
        let t2 = t1 + Duration::from_secs(1);
        tbl.record(k_red, ScoreOutcome::NumericalDivergence, t2);
        let ed = tbl.entry_at(k_red, t2).unwrap();
        assert_eq!((ed.good, ed.bad), (0, 36));
        assert_eq!(tbl.classify(k_red, t2), ScoreClass::Graylisted);

        // Independent service (`PipelineEdge`) for the SAME peer stays untouched (`Accept`)!
        assert_eq!(tbl.classify(k_edge, t2), ScoreClass::Accept);

        // Protocol violation on PipelineEdge immediately graylists (bad=64, good=0 -> L=-64 <= -32).
        tbl.record(k_edge, ScoreOutcome::ProtocolViolation, t2);
        assert_eq!(tbl.classify(k_edge, t2), ScoreClass::Graylisted);

        // Verify exact 60s tick decay with remainder carry: 90s -> 1 tick (64 -> 48), +30s -> 2nd tick (48 -> 36).
        let e90 = tbl.entry_at(k_edge, t2 + Duration::from_secs(90)).unwrap();
        assert_eq!(e90.bad, 48);
        let e120 = tbl.entry_at(k_edge, t2 + Duration::from_secs(120)).unwrap();
        assert_eq!(e120.bad, 36);
        // Eventually decays to neutral zero.
        let e_far = tbl
            .entry_at(k_edge, t2 + Duration::from_secs(60 * 40))
            .unwrap();
        assert!(e_far.is_zero(t2 + Duration::from_secs(60 * 40)));
    }

    /// Scenario: Choke two peers via SENTINEL rejections (`bad = 12`, post-cooldown) and
    /// graylist a third peer (`bad = 64`), then invoke discretionary probe selection 16 times.
    /// Guarantees: Probes trigger strictly on every 8th discretionary choice, never select
    /// graylisted peers, rotate least-recently-probed then lowest `PeerId`, and respect
    /// stage capacity eviction preserving pinned entries (ADR 012 §5).
    #[test]
    fn discretionary_probe_cadence_rotation_and_bounded_eviction() {
        let mut tbl = PeerScoreTable::new();
        let run = [0x11; 32];
        let t0 = Duration::from_secs(10);
        let p1 = peer(1);
        let p2 = peer(2);
        let p3 = peer(3);

        tbl.record(
            key(1, ServiceKind::PipelineEdge),
            ScoreOutcome::SentinelRejection,
            t0,
        );
        tbl.record(
            key(2, ServiceKind::PipelineEdge),
            ScoreOutcome::SentinelRejection,
            t0,
        );
        tbl.record(
            key(3, ServiceKind::PipelineEdge),
            ScoreOutcome::ProtocolViolation,
            t0,
        );

        // Past 2s cooldown, p1 and p2 are Choked (L=-12), p3 is Graylisted (L=-64).
        let t1 = t0 + Duration::from_secs(10);
        let cands = [p2, p1, p3];
        for i in 1..=7 {
            assert_eq!(
                tbl.select_discretionary_probe(run, 0, ServiceKind::PipelineEdge, &cands, t1),
                None,
                "must not probe on choice {i}"
            );
        }
        // 8th choice -> picks lowest PeerId (p1) since neither has been probed yet.
        assert_eq!(
            tbl.select_discretionary_probe(run, 0, ServiceKind::PipelineEdge, &cands, t1),
            Some(p1)
        );
        // Choices 9..15 -> None; 16th choice -> rotates to least-recently-probed (p2), NEVER p3!
        for _ in 9..=15 {
            assert_eq!(
                tbl.select_discretionary_probe(
                    run,
                    0,
                    ServiceKind::PipelineEdge,
                    &cands,
                    t1 + Duration::from_secs(1)
                ),
                None
            );
        }
        assert_eq!(
            tbl.select_discretionary_probe(
                run,
                0,
                ServiceKind::PipelineEdge,
                &cands,
                t1 + Duration::from_secs(1)
            ),
            Some(p2)
        );

        // Verify per-stage 4,096 capacity bound preserves pinned entries.
        let pinned_k = key(1, ServiceKind::PipelineEdge);
        tbl.set_pinned(pinned_k, true, t1 + Duration::from_secs(2));
        for idx in 10u32..(MAX_SCORES_PER_STAGE as u32 + 50) {
            let mut pid = [0u8; 32];
            pid[0..4].copy_from_slice(&idx.to_be_bytes());
            let k = ScoreKey {
                run_id: run,
                stage_id: 0,
                peer: pid,
                service: ServiceKind::Uploads,
            };
            tbl.record(
                k,
                ScoreOutcome::Success,
                t1 + Duration::from_secs(u64::from(idx)),
            );
        }
        assert_eq!(tbl.stage_len(run, 0), MAX_SCORES_PER_STAGE);
        assert!(
            tbl.entry_at(pinned_k, t1 + Duration::from_secs(5000))
                .unwrap()
                .pinned
        );
    }
}
