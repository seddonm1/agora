//! Pure Sans-I/O local peer scoring and BitTorrent-style choking/probing (ADR 012 §5).
//!
//! Combines `rust-libp2p` GossipSub v1.1 local peer scoring (capped positive work,
//! periodic fixed-point decay, asymmetric failure penalties, graylist/choke thresholds)
//! with BitTorrent's local snubbing cooldowns and 1-in-8 optimistic probe selection.
//!
//! Key safety properties:
//! - All state is strictly local, bounded per `(run, stage)`, and driven exclusively by
//!   caller-supplied monotonic [`Duration`] timestamps.
//! - Coalescing uses an explicit incident lifecycle (`observe_incident` / `finalize_incident`
//!   / `cancel_incident`): active incidents pin their score entry against eviction, project
//!   immediate safety refusals during read-only classification, and commit the winning
//!   maximum-severity outcome **exactly once** upon finalization — eliminating delta-undo
//!   drift across saturation caps, decay ticks, and interleaved exchanges.
//! - Soft local scores never invalidate a structurally valid group agreement or re-rank
//!   the common leader election; `ServiceKind::Election` is never probed.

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
/// Maximum simultaneously open active incidents tracked by one table.
pub const MAX_ACTIVE_INCIDENTS: usize = 2_048;
/// Discretionary optimistic probe cadence (1 in every 8 discretionary choices).
pub const PROBE_INTERVAL: u64 = 8;

/// Independent local service scope scored per `(run, stage, peer)` (ADR 012 §5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ServiceKind {
    /// Matchmaking join/offer reliability (never re-ranks common election; never probed).
    Election,
    /// Sender contribution delivery observed by a reducer.
    Uploads,
    /// Assigned chunk reduction service observed by recipients.
    Reductions,
    /// Partial pipeline downstream/upstream edge RPC reliability.
    PipelineEdge,
    /// Observer checkpoint / follower service reliability.
    Observer,
}

impl ServiceKind {
    /// Returns `true` if this service permits 1-in-8 discretionary optimistic probing.
    #[inline]
    pub const fn allows_discretionary_probe(self) -> bool {
        !matches!(self, Self::Election)
    }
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
    /// (`bad += 24`, clears `good = 0`; valid for [`ServiceKind::Reductions`] only).
    NumericalDivergence = 4,
    /// Wrong binding, invalid signature, or malformed payload on authenticated stream
    /// (`bad += 64`, clears `good = 0`).
    ProtocolViolation = 5,
}

impl ScoreOutcome {
    /// Returns `true` when `self` applies a real score transition on `service`.
    #[inline]
    pub const fn is_applicable(self, service: ServiceKind) -> bool {
        match self {
            Self::NoChange => false,
            Self::NumericalDivergence => matches!(service, ServiceKind::Reductions),
            Self::Success
            | Self::TransientFailure
            | Self::SentinelRejection
            | Self::ProtocolViolation => true,
        }
    }

    /// Returns `true` if this outcome represents an attributable failure (strike-bearing).
    #[inline]
    pub const fn is_failure(self) -> bool {
        matches!(
            self,
            Self::TransientFailure
                | Self::SentinelRejection
                | Self::NumericalDivergence
                | Self::ProtocolViolation
        )
    }
}

/// Local eligibility classification derived from `L = good - bad` and active cooldown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScoreClass {
    /// Peer is eligible for normal service (`L >= -4` and not in refusal cooldown).
    Accept,
    /// Peer is soft-choked (`-32 < L < -4` or in cooldown); eligible for 1-in-8
    /// discretionary probe ONLY once cooldown expires and when not pinned.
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
    /// Last monotonic time this entry was actually tried (ordinary dial or optimistic probe).
    pub last_probed: Option<Duration>,
    /// Operator-pinned flag (immune from eviction and probe substitution).
    pub operator_pinned: bool,
    /// Reference count of active leased edges/incidents pinning this entry against eviction.
    pub active_pins: u32,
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
            operator_pinned: false,
            active_pins: 0,
        }
    }

    /// Returns `true` if either operator-pinned or pinned by at least one active lease/incident.
    #[inline]
    pub const fn is_pinned(&self) -> bool {
        self.operator_pinned || self.active_pins > 0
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

    /// Returns `true` if this entry is currently choked, NOT graylisted, NOT pinned, and past
    /// its refusal cooldown (eligible for a 1-in-8 discretionary probe).
    pub fn is_probe_eligible(&mut self, now: Duration) -> bool {
        if self.is_pinned() {
            return false;
        }
        self.apply_decay(now);
        let l = self.net_score();
        l > GRAYLIST_THRESHOLD && l < CHOKE_THRESHOLD && now >= self.cooldown_until
    }

    fn apply_outcome(&mut self, outcome: ScoreOutcome, service: ServiceKind, now: Duration) {
        if !outcome.is_applicable(service) {
            return;
        }
        self.apply_decay(now);
        self.last_activity = now;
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

/// Active exchange/attempt incident coalescing observations until explicit finalization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ActiveIncident {
    max_outcome: ScoreOutcome,
    /// Monotonic time of the first attributable failure in this incident (anchors cooldown start
    /// so later upgrades within the same incident never extend cooldown past the original incident).
    first_failure_at: Option<Duration>,
    last_observed_at: Duration,
}

/// Bounded pure Sans-I/O local peer score table implementing ADR 012 §5.
#[derive(Clone, Debug, Default)]
pub struct PeerScoreTable {
    entries: BTreeMap<ScoreKey, PeerScoreEntry>,
    /// Per-stage entry count enforcing [`MAX_SCORES_PER_STAGE`].
    stage_counts: BTreeMap<(RunId, u16), usize>,
    /// Open incidents keyed by `(exchange_id, key)`. Each open incident holds one `active_pins`
    /// reference on its corresponding `entries` item so score eviction can never drop or orphan it.
    active_incidents: BTreeMap<(u64, ScoreKey), ActiveIncident>,
    /// Per-`(run, stage, service)` genuine discretionary choice counter for 1-in-8 probing.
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

    /// Number of currently open (unfinalized) coalescing incidents.
    pub fn active_incident_count(&self) -> usize {
        self.active_incidents.len()
    }

    /// Number of retained entries for `(run_id, stage_id)`.
    pub fn stage_len(&self, run_id: RunId, stage_id: u16) -> usize {
        self.stage_counts
            .get(&(run_id, stage_id))
            .copied()
            .unwrap_or(0)
    }

    /// Sets or clears the operator-pin flag on `key`. Returns `false` if setting `pinned = true`
    /// failed because `(run_id, stage_id)` is full of pinned entries.
    pub fn set_pinned(&mut self, key: ScoreKey, pinned: bool, now: Duration) -> bool {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.apply_decay(now);
            entry.operator_pinned = pinned;
            entry.last_activity = now;
            true
        } else if pinned {
            if !self.ensure_stage_capacity(key.run_id, key.stage_id, now) {
                return false;
            }
            let mut entry = PeerScoreEntry::neutral(now);
            entry.operator_pinned = true;
            self.entries.insert(key, entry);
            *self
                .stage_counts
                .entry((key.run_id, key.stage_id))
                .or_insert(0) += 1;
            true
        } else {
            true
        }
    }

    /// Acquires one reference-counted active lease/attempt pin on `key`, preventing eviction
    /// and optimistic probe substitution while active. Returns `false` if stage capacity is full
    /// of pinned entries or `active_pins` would overflow.
    pub fn acquire_pin(&mut self, key: ScoreKey, now: Duration) -> bool {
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
        let entry = self.entries.get_mut(&key).expect("entry ensured");
        if let Some(next) = entry.active_pins.checked_add(1) {
            entry.apply_decay(now);
            entry.active_pins = next;
            entry.last_activity = now;
            true
        } else {
            false
        }
    }

    /// Releases one previously acquired reference-counted active pin on `key`.
    pub fn release_pin(&mut self, key: ScoreKey) {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.active_pins = entry.active_pins.saturating_sub(1);
        }
    }

    /// Records a standalone direct observation immediately (for callers that already have one
    /// finalized outcome per exchange). Rejects inapplicable outcomes before touching capacity.
    pub fn record(&mut self, key: ScoreKey, outcome: ScoreOutcome, now: Duration) -> bool {
        if !outcome.is_applicable(key.service) {
            return false;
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
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.apply_outcome(outcome, key.service, now);
            true
        } else {
            false
        }
    }

    /// Records an observation inside an active coalescing incident `(exchange_id, key)`.
    ///
    /// - Keeps the maximum severity observed for `(exchange_id, key)`.
    /// - Automatically pins the score entry against eviction until [`finalize_incident`](Self::finalize_incident)
    ///   or [`cancel_incident`](Self::cancel_incident) is called.
    /// - Checks both [`MAX_ACTIVE_INCIDENTS`] and [`MAX_SCORES_PER_STAGE`] BEFORE mutating state.
    /// - Returns `true` if the incident was created or upgraded to a strictly higher severity.
    pub fn observe_incident(
        &mut self,
        exchange_id: u64,
        key: ScoreKey,
        outcome: ScoreOutcome,
        now: Duration,
    ) -> bool {
        if !outcome.is_applicable(key.service) {
            return false;
        }
        let ikey = (exchange_id, key);
        if let Some(inc) = self.active_incidents.get_mut(&ikey) {
            inc.last_observed_at = now;
            if outcome.is_failure() && inc.first_failure_at.is_none() {
                inc.first_failure_at = Some(now);
            }
            if outcome > inc.max_outcome {
                inc.max_outcome = outcome;
                return true;
            }
            return false;
        }

        // Capacity check BEFORE mutating any table state (ADR 012 §5, P0-6).
        if self.active_incidents.len() >= MAX_ACTIVE_INCIDENTS {
            return false;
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
        let entry = self.entries.get_mut(&key).expect("entry ensured");
        let Some(next_pins) = entry.active_pins.checked_add(1) else {
            return false;
        };
        entry.apply_decay(now);
        entry.active_pins = next_pins;
        entry.last_activity = now;

        self.active_incidents.insert(
            ikey,
            ActiveIncident {
                max_outcome: outcome,
                first_failure_at: outcome.is_failure().then_some(now),
                last_observed_at: now,
            },
        );
        true
    }

    /// Commits the coalesced maximum-severity outcome of incident `(exchange_id, key)` **once**,
    /// releasing its incident pin. Cooldown timing anchors to the first failure timestamp inside
    /// the incident so later severity upgrades never extend cooldown beyond the incident start.
    ///
    /// Returns the committed [`ScoreOutcome`] if an active incident existed.
    pub fn finalize_incident(
        &mut self,
        exchange_id: u64,
        key: ScoreKey,
        now: Duration,
    ) -> Option<ScoreOutcome> {
        let inc = self.active_incidents.remove(&(exchange_id, key))?;
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.active_pins = entry.active_pins.saturating_sub(1);
            let apply_at = if inc.max_outcome.is_failure() {
                inc.first_failure_at.unwrap_or(now)
            } else {
                now
            };
            entry.apply_outcome(inc.max_outcome, key.service, apply_at);
            entry.apply_decay(now);
            entry.last_activity = entry.last_activity.max(now);
        }
        Some(inc.max_outcome)
    }

    /// Discards an active incident without applying any score mutation (e.g., if the exchange
    /// turned out to be locally cancelled / non-attributable), releasing its incident pin.
    pub fn cancel_incident(&mut self, exchange_id: u64, key: ScoreKey) -> bool {
        if self.active_incidents.remove(&(exchange_id, key)).is_some() {
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.active_pins = entry.active_pins.saturating_sub(1);
            }
            true
        } else {
            false
        }
    }

    /// Finalizes all open incidents associated with `exchange_id` at monotonic time `now`.
    pub fn finalize_exchange(&mut self, exchange_id: u64, now: Duration) -> usize {
        let keys: Vec<ScoreKey> = self
            .active_incidents
            .range((exchange_id, Self::min_score_key())..=(exchange_id, Self::max_score_key()))
            .map(|(&(_, k), _)| k)
            .collect();
        let mut count = 0;
        for k in keys {
            if self.finalize_incident(exchange_id, k, now).is_some() {
                count += 1;
            }
        }
        count
    }

    fn min_score_key() -> ScoreKey {
        ScoreKey {
            run_id: [0u8; 32],
            stage_id: 0,
            peer: [0u8; 32],
            service: ServiceKind::Election,
        }
    }

    fn max_score_key() -> ScoreKey {
        ScoreKey {
            run_id: [u8::MAX; 32],
            stage_id: u16::MAX,
            peer: [u8::MAX; 32],
            service: ServiceKind::Observer,
        }
    }

    /// Computes a read-only effective snapshot of `key` at `now`, projecting any currently open
    /// failure incidents on `key` so immediate safety refusals (e.g., graylisting mid-exchange)
    /// take effect immediately without mutating committed counters before finalization.
    fn effective_entry_at(&mut self, key: ScoreKey, now: Duration) -> Option<PeerScoreEntry> {
        let entry = self.entries.get_mut(&key)?;
        entry.apply_decay(now);
        let mut snapshot = *entry;
        // Project open failure incidents for this key in deterministic exchange order.
        let mut pending_failures: Vec<(Duration, ScoreOutcome)> = self
            .active_incidents
            .iter()
            .filter(|((_, k), inc)| *k == key && inc.max_outcome.is_failure())
            .map(|(_, inc)| {
                (
                    inc.first_failure_at.unwrap_or(inc.last_observed_at),
                    inc.max_outcome,
                )
            })
            .collect();
        pending_failures.sort_by_key(|&(ts, _)| ts);
        for (ts, out) in pending_failures {
            snapshot.apply_outcome(out, key.service, ts);
        }
        snapshot.apply_decay(now);
        Some(snapshot)
    }

    /// Returns the peer's current [`ScoreClass`] after applying elapsed 60s decay ticks and
    /// projecting any active in-flight failure incidents.
    ///
    /// Unknown peers start neutral (`good = 0, bad = 0 -> ScoreClass::Accept`).
    pub fn classify(&mut self, key: ScoreKey, now: Duration) -> ScoreClass {
        match self.effective_entry_at(key, now) {
            Some(mut entry) => entry.class_at(now),
            None => ScoreClass::Accept,
        }
    }

    /// Inspects a peer's decayed committed entry snapshot if present.
    pub fn entry_at(&mut self, key: ScoreKey, now: Duration) -> Option<PeerScoreEntry> {
        let entry = self.entries.get_mut(&key)?;
        entry.apply_decay(now);
        Some(*entry)
    }

    /// Returns `true` if `peer` is currently eligible for a discretionary probe on
    /// `(run_id, stage_id, service)` (choked, non-graylisted, unpinned, past cooldown,
    /// no active in-flight failure incident, and `service.allows_discretionary_probe()`).
    pub fn is_probe_eligible(&mut self, key: ScoreKey, now: Duration) -> bool {
        if !key.service.allows_discretionary_probe() {
            return false;
        }
        let Some(mut eff) = self.effective_entry_at(key, now) else {
            return false;
        };
        eff.is_probe_eligible(now)
    }

    /// Records that a genuine discretionary peer choice occurred on `(run_id, stage_id, service)`
    /// and returns `true` when this choice falls on the 1-in-8 optimistic probe cadence
    /// (never returning `true` for [`ServiceKind::Election`]).
    pub fn advance_discretionary_choice(
        &mut self,
        run_id: RunId,
        stage_id: u16,
        service: ServiceKind,
    ) -> bool {
        if !service.allows_discretionary_probe() {
            return false;
        }
        let counter = self
            .discretionary_choices
            .entry((run_id, stage_id, service))
            .or_insert(0);
        *counter = counter.saturating_add(1);
        (*counter).is_multiple_of(PROBE_INTERVAL)
    }

    /// Picks the best probe-eligible candidate from `choked_candidates` WITHOUT stamping
    /// `last_probed` yet (call [`mark_tried`](Self::mark_tried) once the selected peer is
    /// actually dialed/attempted — ADR 012 §5, P1-13).
    ///
    /// Picks least-recently-tried (`None` first, then oldest `last_probed`), breaking ties by
    /// ascending `PeerId`. Declines probing for [`ServiceKind::Election`], individually pinned
    /// entries, or stages where every retained entry is pinned.
    pub fn pick_probe_candidate(
        &mut self,
        run_id: RunId,
        stage_id: u16,
        service: ServiceKind,
        choked_candidates: &[PeerId],
        now: Duration,
    ) -> Option<PeerId> {
        if !service.allows_discretionary_probe() || choked_candidates.is_empty() {
            return None;
        }
        // ADR 012 §5: Decline new probes if all retained entries in this stage are pinned.
        let stage_entries = self.stage_len(run_id, stage_id);
        if stage_entries > 0
            && self
                .entries
                .iter()
                .filter(|(k, _)| k.run_id == run_id && k.stage_id == stage_id)
                .all(|(_, e)| e.is_pinned())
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
            if !self.is_probe_eligible(key, now) {
                continue;
            }
            let last_probed = self.entries.get(&key).and_then(|e| e.last_probed);
            let rank = (last_probed, peer);
            if best.is_none_or(|b| rank < b) {
                best = Some(rank);
            }
        }
        best.map(|(_, peer)| peer)
    }

    /// Stamps `last_probed = Some(now)` when `key` is actually dialed/tried (both ordinary trials
    /// and optimistic probes), ensuring least-recently-tried rotation tracks real attempts.
    pub fn mark_tried(&mut self, key: ScoreKey, now: Duration) {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.apply_decay(now);
            entry.last_probed = Some(now);
            entry.last_activity = now;
        }
    }

    /// Convenience helper combining [`advance_discretionary_choice`](Self::advance_discretionary_choice),
    /// [`pick_probe_candidate`](Self::pick_probe_candidate), and [`mark_tried`](Self::mark_tried)
    /// for callers that immediately attempt the returned probe candidate.
    pub fn select_discretionary_probe(
        &mut self,
        run_id: RunId,
        stage_id: u16,
        service: ServiceKind,
        choked_candidates: &[PeerId],
        now: Duration,
    ) -> Option<PeerId> {
        if !self.advance_discretionary_choice(run_id, stage_id, service) {
            return None;
        }
        let chosen =
            self.pick_probe_candidate(run_id, stage_id, service, choked_candidates, now)?;
        self.mark_tried(
            ScoreKey {
                run_id,
                stage_id,
                peer: chosen,
                service,
            },
            now,
        );
        Some(chosen)
    }

    /// Ensures `(run_id, stage_id)` has capacity for one more entry, evicting inactive zero
    /// entries first, then oldest inactive by `(last_activity, peer, service)` (ADR 012 §5).
    /// Pinned entries (operator-pinned OR holding active leases/incidents) are never evicted.
    fn ensure_stage_capacity(&mut self, run_id: RunId, stage_id: u16, now: Duration) -> bool {
        if self.stage_len(run_id, stage_id) < MAX_SCORES_PER_STAGE {
            return true;
        }
        let mut best_zero: Option<(Duration, ScoreKey)> = None;
        let mut best_oldest: Option<(Duration, ScoreKey)> = None;
        for (&k, e) in &mut self.entries {
            if k.run_id != run_id || k.stage_id != stage_id || e.is_pinned() {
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
    /// threshold), impose exact `2^strikes` cooldowns (`2s, 4s, 8s, 16s, 32s, 60s`),
    /// and expire purely on monotonic time without needing a completed round (ADR 012 §5, P1-2).
    #[test]
    fn transient_burst_caps_at_four_and_uses_short_monotonic_cooldowns() {
        let mut tbl = PeerScoreTable::new();
        let k = key(1, ServiceKind::PipelineEdge);
        let t0 = Duration::from_secs(100);

        // Sweep all 6 strike levels and verify exact cooldown progression: 2, 4, 8, 16, 32, 60s.
        let expected_secs = [2u64, 4, 8, 16, 32, 60];
        let mut t = t0;
        for (i, &cd) in expected_secs.iter().enumerate() {
            assert!(tbl.record(k, ScoreOutcome::TransientFailure, t));
            let e = tbl.entry_at(k, t).unwrap();
            assert_eq!(e.strikes, (i + 1) as u8);
            assert_eq!(e.bad, ((i + 1) as u16 * 2).min(TRANSIENT_BAD_CEILING));
            assert_eq!(e.cooldown_until, t + Duration::from_secs(cd));
            assert_eq!(
                tbl.classify(k, t + Duration::from_secs(cd - 1)),
                ScoreClass::Choked
            );
            assert_eq!(
                tbl.classify(k, t + Duration::from_secs(cd)),
                ScoreClass::Accept,
                "transient cooldown {cd}s must expire purely on monotonic time"
            );
            // Advance 1s (stays under 60s decay tick so strike keeps incrementing cleanly).
            t += Duration::from_secs(1);
        }

        // Additional burst stays capped at bad=4, strikes=6, cooldown <= 60s.
        for _ in 0..5 {
            tbl.record(k, ScoreOutcome::TransientFailure, t);
            t += Duration::from_secs(1);
        }
        let eb = tbl.entry_at(k, t).unwrap();
        assert_eq!(eb.bad, TRANSIENT_BAD_CEILING);
        assert_eq!(eb.strikes, MAX_STRIKES);
        assert!(eb.cooldown_until <= t + Duration::from_secs(MAX_COOLDOWN_SECS));
        assert_eq!(tbl.classify(k, eb.cooldown_until), ScoreClass::Accept);
    }

    /// Scenario: Exercise the explicit incident lifecycle across cap saturation (`good = 30`),
    /// interleaved exchanges (`A` and `B`), intervening 60s decay ticks, transient-to-SENTINEL
    /// upgrades, and eviction pressure up to `MAX_SCORES_PER_STAGE`.
    /// Guarantees: Coalescing commits the maximum severity exactly once at finalization with
    /// zero drift across caps/decay/interleaving, anchors cooldown to the first failure in the
    /// incident, pins active incidents against eviction, projects mid-flight safety refusals,
    /// and rejects inapplicable `NumericalDivergence` on non-`Reductions` services before
    /// touching table capacity (ADR 012 §5, P0-5, P0-6, P2-1).
    #[test]
    fn incident_lifecycle_exact_across_caps_decay_interleaving_and_eviction() {
        let mut tbl = PeerScoreTable::new();
        let k_red = key(2, ServiceKind::Reductions);
        let k_edge = key(2, ServiceKind::PipelineEdge);
        let t0 = Duration::from_secs(10);

        // P2-1: Inapplicable NumericalDivergence on PipelineEdge must NOT create an entry!
        assert!(!tbl.record(k_edge, ScoreOutcome::NumericalDivergence, t0));
        assert!(tbl.entry_at(k_edge, t0).is_none());

        // Case 1 (P0-5 counterexample 1): Start good=30; incident A succeeds, B succeeds, then
        // A upgrades to SentinelRejection -> final good MUST be 32 (from B), NOT 30!
        for i in 0..15 {
            tbl.record(k_red, ScoreOutcome::Success, t0 + Duration::from_secs(i));
        }
        assert_eq!(
            tbl.entry_at(k_red, t0 + Duration::from_secs(15))
                .unwrap()
                .good,
            30
        );
        let t1 = t0 + Duration::from_secs(16);
        assert!(tbl.observe_incident(1, k_red, ScoreOutcome::Success, t1));
        assert!(tbl.observe_incident(2, k_red, ScoreOutcome::Success, t1));
        assert_eq!(
            tbl.finalize_incident(2, k_red, t1),
            Some(ScoreOutcome::Success)
        );
        assert!(tbl.observe_incident(1, k_red, ScoreOutcome::SentinelRejection, t1));
        assert_eq!(
            tbl.finalize_incident(1, k_red, t1),
            Some(ScoreOutcome::SentinelRejection)
        );
        let e1 = tbl.entry_at(k_red, t1).unwrap();
        assert_eq!((e1.good, e1.bad, e1.strikes), (32, 12, 1));

        // Case 2 (P0-5 counterexample 2): Start good=8; incident A observes Success at t=0,
        // 60s decay passes (8 -> 7), A upgrades to SentinelRejection -> good MUST stay 7, NOT 6!
        let k3 = key(3, ServiceKind::Reductions);
        for _ in 0..4 {
            tbl.record(k3, ScoreOutcome::Success, t0);
        }
        assert_eq!(tbl.entry_at(k3, t0).unwrap().good, 8);
        assert!(tbl.observe_incident(10, k3, ScoreOutcome::Success, t0));
        let t_decay = t0 + SCORE_DECAY_TICK;
        assert!(tbl.observe_incident(10, k3, ScoreOutcome::SentinelRejection, t_decay));
        assert_eq!(
            tbl.finalize_incident(10, k3, t_decay),
            Some(ScoreOutcome::SentinelRejection)
        );
        let e2 = tbl.entry_at(k3, t_decay).unwrap();
        assert_eq!((e2.good, e2.bad), (7, 12));

        // Case 3 (P0-5 counterexample 3): Transient at t=200 upgrades to SentinelRejection at t=201
        // -> cooldown MUST anchor to first failure (t=200 + 2s = 202), NOT t=203!
        let k4 = key(4, ServiceKind::PipelineEdge);
        let tc = Duration::from_secs(200);
        assert!(tbl.observe_incident(20, k4, ScoreOutcome::TransientFailure, tc));
        assert!(tbl.observe_incident(
            20,
            k4,
            ScoreOutcome::SentinelRejection,
            tc + Duration::from_secs(1)
        ));
        // Mid-flight projection immediately reports Choked before finalization!
        assert_eq!(
            tbl.classify(k4, tc + Duration::from_secs(1)),
            ScoreClass::Choked
        );
        assert_eq!(
            tbl.finalize_incident(20, k4, tc + Duration::from_secs(1)),
            Some(ScoreOutcome::SentinelRejection)
        );
        let e4 = tbl.entry_at(k4, tc + Duration::from_secs(1)).unwrap();
        assert_eq!(e4.bad, 12);
        assert_eq!(e4.cooldown_until, tc + Duration::from_secs(2));

        // Case 4 (P0-6): Active incident pins its entry immune from stage-4096 eviction!
        let k5 = key(5, ServiceKind::PipelineEdge);
        assert!(tbl.observe_incident(30, k5, ScoreOutcome::Success, tc));
        for idx in 100u32..(MAX_SCORES_PER_STAGE as u32 + 150) {
            let mut pid = [0u8; 32];
            pid[0..4].copy_from_slice(&idx.to_be_bytes());
            let k = ScoreKey {
                run_id: [0x11; 32],
                stage_id: 0,
                peer: pid,
                service: ServiceKind::Uploads,
            };
            tbl.record(
                k,
                ScoreOutcome::Success,
                tc + Duration::from_secs(u64::from(idx)),
            );
        }
        assert_eq!(tbl.stage_len([0x11; 32], 0), MAX_SCORES_PER_STAGE);
        assert!(tbl.observe_incident(
            30,
            k5,
            ScoreOutcome::ProtocolViolation,
            tc + Duration::from_secs(5000)
        ));
        assert_eq!(
            tbl.finalize_incident(30, k5, tc + Duration::from_secs(5000)),
            Some(ScoreOutcome::ProtocolViolation)
        );
        assert_eq!(
            tbl.classify(k5, tc + Duration::from_secs(5000)),
            ScoreClass::Graylisted
        );
    }

    /// Scenario: Choke two peers via SENTINEL rejections (`bad = 12`, post-cooldown), graylist a
    /// third (`bad = 64`), pin one choked peer, and invoke probe selection across `PipelineEdge`
    /// and `Election`.
    /// Guarantees: Probes trigger strictly every 8th discretionary choice, never select graylisted
    /// or individually pinned entries, never probe `ServiceKind::Election`, rotate least-recently-
    /// tried then lowest `PeerId`, and preserve operator-pinned entries under eviction (ADR 012 §5, P1-14).
    #[test]
    fn discretionary_probe_cadence_rotation_pin_exclusion_and_election_ban() {
        let mut tbl = PeerScoreTable::new();
        let run = [0x11; 32];
        let t0 = Duration::from_secs(10);
        let p1 = peer(1);
        let p2 = peer(2);
        let p3 = peer(3);
        let p4 = peer(4);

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
        tbl.record(
            key(4, ServiceKind::PipelineEdge),
            ScoreOutcome::SentinelRejection,
            t0,
        );
        assert!(tbl.set_pinned(key(4, ServiceKind::PipelineEdge), true, t0));

        // Election service MUST NEVER probe!
        tbl.record(
            key(1, ServiceKind::Election),
            ScoreOutcome::SentinelRejection,
            t0,
        );
        let t1 = t0 + Duration::from_secs(10);
        for _ in 0..16 {
            assert_eq!(
                tbl.select_discretionary_probe(run, 0, ServiceKind::Election, &[p1], t1),
                None
            );
        }

        // PipelineEdge: p4 is pinned, p3 is graylisted -> only p1 and p2 are probe-eligible!
        let cands = [p4, p3, p2, p1];
        for i in 1..=7 {
            assert_eq!(
                tbl.select_discretionary_probe(run, 0, ServiceKind::PipelineEdge, &cands, t1),
                None,
                "must not probe on choice {i}"
            );
        }
        assert_eq!(
            tbl.select_discretionary_probe(run, 0, ServiceKind::PipelineEdge, &cands, t1),
            Some(p1)
        );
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
    }
}
