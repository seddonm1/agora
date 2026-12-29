//! Pure Sans-I/O tiered worker self-recovery state machine, SPARTA partition
//! coverage proof, and bounded local document quarantine (ADR 011 §9–§10.2).

use std::collections::BTreeMap;

use anyhow::{Result, ensure};

use crate::{
    core::optimization::spike_guard::SpikeReason,
    data::{CorpusId, DocumentCoordinate, DocumentId},
};

/// Maximum SPARTA partition divisor (`PARTITIONS` in `tch/mod.rs`).
pub const SPARTA_PARTITIONS: usize = 20;

/// Validated escalation and budget thresholds for [`RecoveryController`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecoveryConfig {
    /// Consecutive numerical rejections before Tier 2 AdamW reset (`k2`, `2..=99`).
    pub optimizer_reset_after: u32,
    /// Consecutive numerical rejections before Tier 3 weight replacement (`k3`, `k2 < k3 <= 100`).
    pub heal_after: u32,
    /// Finite lifetime Tier 2 + Tier 3 recovery budget (`1..=32`).
    pub max_recoveries: u32,
    /// Healthy commits required to linearly ramp LR from `lr_start_factor * base_lr` to `base_lr`.
    pub lr_warmup_steps: u32,
    /// Initial LR multiplier after optimizer reset or weight replacement (`(0, 1]`).
    pub lr_start_factor: f64,
    /// Absolute deadline in seconds for one Tier 3 healing transaction (`1..=86_400`).
    pub recovery_timeout_secs: u64,
    /// Maximum receive-only SPARTA pull rounds per stage during Tier 3 healing (`20..=1024`).
    pub max_pull_rounds_per_stage: u32,
    /// Healthy commits between local Solo recovery snapshots (`1..=1_000_000`).
    pub local_snapshot_every: u64,
}

impl Default for RecoveryConfig {
    fn default() -> Self {
        Self {
            optimizer_reset_after: 3,
            heal_after: 5,
            max_recoveries: 4,
            lr_warmup_steps: 20,
            lr_start_factor: 0.1,
            recovery_timeout_secs: 600,
            max_pull_rounds_per_stage: 64,
            local_snapshot_every: 100,
        }
    }
}

impl RecoveryConfig {
    /// Validates every recovery bound before starting training.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.optimizer_reset_after >= 2
                && self.optimizer_reset_after < self.heal_after
                && self.heal_after <= 100,
            "require 2 <= optimizer_reset_after ({}) < heal_after ({}) <= 100",
            self.optimizer_reset_after,
            self.heal_after
        );
        ensure!(
            (1..=32).contains(&self.max_recoveries),
            "recovery.max_recoveries {} must be in 1..=32",
            self.max_recoveries
        );
        ensure!(
            (2..=10_000).contains(&self.lr_warmup_steps),
            "recovery.lr_warmup_steps {} must be in 2..=10_000",
            self.lr_warmup_steps
        );
        ensure!(
            self.lr_start_factor.is_finite()
                && self.lr_start_factor > 0.0
                && self.lr_start_factor <= 1.0,
            "recovery.lr_start_factor {} must be in (0, 1]",
            self.lr_start_factor
        );
        ensure!(
            (1..=86_400).contains(&self.recovery_timeout_secs),
            "recovery.recovery_timeout_secs {} must be in 1..=86_400",
            self.recovery_timeout_secs
        );
        ensure!(
            (20..=1_024).contains(&self.max_pull_rounds_per_stage),
            "recovery.max_pull_rounds_per_stage {} must be in 20..=1_024",
            self.max_pull_rounds_per_stage
        );
        ensure!(
            (1..=1_000_000).contains(&self.local_snapshot_every),
            "recovery.local_snapshot_every {} must be in 1..=1_000_000",
            self.local_snapshot_every
        );
        Ok(())
    }
}

/// Authoritative health state of a guarded training worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerHealth {
    /// Normal training and SPARTA publication permitted.
    Healthy,
    /// Post-reset or post-heal LR warmup ramp in progress; normal publication permitted.
    Stabilizing,
    /// Fencing publication and draining active exchanges before Tier 3 healing.
    Quiescing,
    /// Acquiring a verified replacement image (Observer boundary or pull-only SPARTA).
    Healing,
    /// Validating a candidate replacement before atomic host swap.
    Verifying,
    /// Recovery budget exhausted or unrecoverable failure; worker must stop cleanly.
    FailedClosed,
}

impl WorkerHealth {
    /// Returns `true` iff normal optimizer attempts and SPARTA publications are permitted.
    pub const fn may_publish(self) -> bool {
        matches!(self, Self::Healthy | Self::Stabilizing)
    }
}

/// Command emitted by [`RecoveryController`] for the runtime/owner to execute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryAction {
    /// Tier 1: reject attempt atomically, locally quarantine suspect docs, advance to next batch.
    SkipBatch,
    /// Tier 2: reset AdamW moments & step to zero while keeping healthy weights, start LR ramp.
    ResetOptimizer,
    /// Tier 3: immediately fence publication, quiesce active rounds, and replace weights.
    EnterHealMode,
    /// Recovery verified; open publication fence and resume training in `Stabilizing`.
    Resume,
    /// Terminal fail-closed stop (budget exhausted or unrecoverable fault).
    FailClosed,
}

/// Pure Sans-I/O worker recovery controller tracking rejection streaks, LR warmup ramp,
/// optimizer/recovery generations, and finite lifetime recovery budget (ADR 011 §9).
#[derive(Clone, Debug)]
pub struct RecoveryController {
    config: RecoveryConfig,
    /// Current worker health phase.
    pub health: WorkerHealth,
    /// Consecutive locally established numerical rejections since last healthy commit or Tier 3.
    pub consecutive_rejections: u32,
    /// Lifetime count of numerical rejections.
    pub total_rejections: u64,
    /// Lifetime count of consumed Tier 2 + Tier 3 recoveries (never resets!).
    pub recoveries_used: u32,
    /// Successful healthy commits completed during the current LR warmup ramp.
    pub healthy_ramp_steps: u32,
    /// Monotonic counter incremented on every Tier 2/3 AdamW reset.
    pub optimizer_generation: u64,
    /// Monotonic counter incremented on every Tier 3 healing entry.
    pub recovery_generation: u64,
}

impl RecoveryController {
    /// Validates `config` and initializes a healthy controller.
    pub fn new(config: RecoveryConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            health: WorkerHealth::Healthy,
            consecutive_rejections: 0,
            total_rejections: 0,
            recoveries_used: 0,
            healthy_ramp_steps: 0,
            optimizer_generation: 0,
            recovery_generation: 0,
        })
    }

    /// Returns the validated recovery configuration.
    pub fn config(&self) -> &RecoveryConfig {
        &self.config
    }

    /// Remaining lifetime recovery attempts (`max_recoveries - recoveries_used`).
    pub fn remaining_recoveries(&self) -> u32 {
        self.config
            .max_recoveries
            .saturating_sub(self.recoveries_used)
    }

    /// Computes the effective learning rate for the next optimizer attempt under the
    /// current recovery ramp (`base_lr` when `Healthy`, ramped when `Stabilizing`, ADR 011 §9.5).
    pub fn effective_lr(&self, base_lr: f64) -> f64 {
        if self.health != WorkerHealth::Stabilizing {
            return base_lr;
        }
        let denom = (self.config.lr_warmup_steps - 1) as f64;
        let fraction = (self.healthy_ramp_steps as f64 / denom).min(1.0);
        base_lr * (self.config.lr_start_factor + (1.0 - self.config.lr_start_factor) * fraction)
    }

    /// Processes a locally established numerical rejection and returns the next [`RecoveryAction`].
    pub fn on_rejected(&mut self, existing_weights_unsafe: bool) -> RecoveryAction {
        if self.health == WorkerHealth::FailedClosed {
            return RecoveryAction::FailClosed;
        }
        self.total_rejections = self.total_rejections.saturating_add(1);
        self.consecutive_rejections = self.consecutive_rejections.saturating_add(1);

        if existing_weights_unsafe || self.consecutive_rejections >= self.config.heal_after {
            return self.begin_heal();
        }
        if self.consecutive_rejections == self.config.optimizer_reset_after {
            if self.recoveries_used >= self.config.max_recoveries {
                self.health = WorkerHealth::FailedClosed;
                return RecoveryAction::FailClosed;
            }
            self.recoveries_used = self.recoveries_used.saturating_add(1);
            return RecoveryAction::ResetOptimizer;
        }
        RecoveryAction::SkipBatch
    }

    /// Immediately escalates to Tier 3 (or `FailedClosed` if budget exhausted) when existing
    /// committed parameters are discovered to be non-finite or above hard norm ceilings.
    ///
    /// Idempotent when recovery is already active (`Quiescing | Healing | Verifying`) so
    /// repeated dirty-weight inspections never double-charge `recoveries_used` or bump
    /// `recovery_generation` (ADR 011 P0-03).
    pub fn on_existing_weights_unsafe(&mut self) -> RecoveryAction {
        match self.health {
            WorkerHealth::FailedClosed => RecoveryAction::FailClosed,
            WorkerHealth::Quiescing | WorkerHealth::Healing | WorkerHealth::Verifying => {
                RecoveryAction::EnterHealMode
            }
            WorkerHealth::Healthy | WorkerHealth::Stabilizing => self.begin_heal(),
        }
    }

    /// Upgrades an already-charged Tier 2 `ResetOptimizer` reservation directly into Tier 3
    /// `Quiescing` when pre-reset inspection discovers unsafe existing parameters, without
    /// double-charging `recoveries_used` (ADR 011 P0-10).
    pub fn escalate_tier2_to_tier3(&mut self) -> RecoveryAction {
        match self.health {
            WorkerHealth::FailedClosed => RecoveryAction::FailClosed,
            WorkerHealth::Quiescing | WorkerHealth::Healing | WorkerHealth::Verifying => {
                RecoveryAction::EnterHealMode
            }
            WorkerHealth::Healthy | WorkerHealth::Stabilizing => {
                self.recovery_generation = self.recovery_generation.saturating_add(1);
                self.health = WorkerHealth::Quiescing;
                RecoveryAction::EnterHealMode
            }
        }
    }

    fn begin_heal(&mut self) -> RecoveryAction {
        if self.recoveries_used >= self.config.max_recoveries {
            self.health = WorkerHealth::FailedClosed;
            return RecoveryAction::FailClosed;
        }
        self.recoveries_used = self.recoveries_used.saturating_add(1);
        self.recovery_generation = self.recovery_generation.saturating_add(1);
        self.health = WorkerHealth::Quiescing;
        RecoveryAction::EnterHealMode
    }

    /// Completes a Tier 2 AdamW reset, entering `Stabilizing` with the LR warmup ramp at 0.
    pub fn on_optimizer_reset(&mut self) {
        self.optimizer_generation = self.optimizer_generation.saturating_add(1);
        self.healthy_ramp_steps = 0;
        self.health = WorkerHealth::Stabilizing;
    }

    /// Advances `Quiescing -> Healing` once all active rounds and leases have been reaped.
    pub fn on_heal_started(&mut self) -> Result<()> {
        ensure!(
            self.health == WorkerHealth::Quiescing,
            "cannot start healing from {:?}",
            self.health
        );
        self.health = WorkerHealth::Healing;
        Ok(())
    }

    /// Advances `Healing -> Verifying` when a candidate replacement image is ready for validation.
    pub fn on_verifying(&mut self) -> Result<()> {
        ensure!(
            self.health == WorkerHealth::Healing,
            "cannot verify replacement from {:?}",
            self.health
        );
        self.health = WorkerHealth::Verifying;
        Ok(())
    }

    /// Completes a verified Tier 3 host replacement, clearing consecutive rejections,
    /// advancing `optimizer_generation`, and entering `Stabilizing` at the start of LR warmup.
    pub fn on_replacement_verified(&mut self) -> Result<RecoveryAction> {
        ensure!(
            matches!(self.health, WorkerHealth::Healing | WorkerHealth::Verifying),
            "cannot complete recovery from {:?}",
            self.health
        );
        self.consecutive_rejections = 0;
        self.healthy_ramp_steps = 0;
        self.optimizer_generation = self.optimizer_generation.saturating_add(1);
        self.health = WorkerHealth::Stabilizing;
        Ok(RecoveryAction::Resume)
    }

    /// Records a terminal recovery failure, latching `FailedClosed`.
    pub fn on_recovery_failed(&mut self) -> RecoveryAction {
        self.health = WorkerHealth::FailedClosed;
        RecoveryAction::FailClosed
    }

    /// Records a healthy committed optimizer step: resets `consecutive_rejections` and advances
    /// the LR warmup ramp (transitioning `Stabilizing -> Healthy` after `lr_warmup_steps` commits).
    pub fn on_committed(&mut self) {
        self.consecutive_rejections = 0;
        if self.health == WorkerHealth::Stabilizing {
            self.healthy_ramp_steps = self.healthy_ramp_steps.saturating_add(1);
            if self.healthy_ramp_steps >= self.config.lr_warmup_steps {
                self.health = WorkerHealth::Healthy;
                self.healthy_ramp_steps = 0;
            }
        }
    }
}

/// Exact bitmask coverage proof over every SPARTA selector cycle length `g = min(numel, 20)`
/// present on a hosted stage (ADR 011 §9.9.4).
///
/// Guarantees a receive-only SPARTA scratch replacement has overwritten 100% of every tensor's
/// coordinates before installation!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartitionCoverage {
    required: [u32; SPARTA_PARTITIONS + 1],
    observed: [u32; SPARTA_PARTITIONS + 1],
}

impl PartitionCoverage {
    /// Builds the exact required residue masks for a stage's parameter element counts.
    pub fn from_parameter_sizes(sizes: impl IntoIterator<Item = usize>) -> Self {
        let mut required = [0u32; SPARTA_PARTITIONS + 1];
        for n in sizes {
            if n == 0 {
                continue;
            }
            let g = n.min(SPARTA_PARTITIONS);
            required[g] = (1u32 << g) - 1;
        }
        Self {
            required,
            observed: [0u32; SPARTA_PARTITIONS + 1],
        }
    }

    /// Marks every selector residue `round % g` covered by a completely applied receive-only round.
    pub fn record_round(&mut self, round: u64) {
        for g in 1..=SPARTA_PARTITIONS {
            if self.required[g] != 0 {
                let residue = (round % (g as u64)) as u32;
                self.observed[g] |= 1u32 << residue;
            }
        }
    }

    /// Returns `true` iff every required coordinate across every tensor cycle length has been replaced.
    pub fn is_complete(&self) -> bool {
        (1..=SPARTA_PARTITIONS).all(|g| (self.observed[g] & self.required[g]) == self.required[g])
    }

    /// Total required residue bits across all active cycle lengths.
    pub fn required_partitions(&self) -> u32 {
        (1..=SPARTA_PARTITIONS)
            .map(|g| self.required[g].count_ones())
            .sum()
    }

    /// Total observed required residue bits across all active cycle lengths.
    pub fn completed_partitions(&self) -> u32 {
        (1..=SPARTA_PARTITIONS)
            .map(|g| (self.observed[g] & self.required[g]).count_ones())
            .sum()
    }
}

/// Per-document evidence tracked in [`LocalQuarantine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalEvidence {
    /// Attempt sequence number when this document was first implicated.
    pub first_attempt: u64,
    /// Attempt sequence number when this document was most recently implicated.
    pub last_attempt: u64,
    /// Number of rejected attempts implicating this document.
    pub occurrences: u32,
    /// Primary rejection reason recorded on the most recent hit.
    pub reason: SpikeReason,
}

/// Bounded worker-local document exclusion set (ADR 011 §10.2).
#[derive(Clone, Debug)]
pub struct LocalQuarantine {
    corpus_id: CorpusId,
    max_rows: usize,
    rows: BTreeMap<DocumentCoordinate, LocalEvidence>,
    suppressed: u64,
}

impl LocalQuarantine {
    /// Creates a bounded local quarantine for `corpus_id` capped at `max_rows` (default 4,096).
    pub fn new(corpus_id: CorpusId, max_rows: usize) -> Self {
        Self {
            corpus_id,
            max_rows,
            rows: BTreeMap::new(),
            suppressed: 0,
        }
    }

    /// Records implicated training documents in deterministic first-token order up to `max_rows`.
    /// Returns the number of newly inserted exclusions.
    pub fn record_suspects(
        &mut self,
        docs: &[DocumentId],
        attempt: u64,
        reason: SpikeReason,
    ) -> usize {
        let mut added = 0usize;
        for &doc in docs {
            if doc.corpus_id != self.corpus_id {
                continue;
            }
            let coord = doc.coordinate();
            if let Some(ev) = self.rows.get_mut(&coord) {
                ev.last_attempt = attempt;
                ev.occurrences = ev.occurrences.saturating_add(1);
                ev.reason = reason;
                continue;
            }
            if self.rows.len() >= self.max_rows {
                self.suppressed = self.suppressed.saturating_add(1);
                continue;
            }
            self.rows.insert(
                coord,
                LocalEvidence {
                    first_attempt: attempt,
                    last_attempt: attempt,
                    occurrences: 1,
                    reason,
                },
            );
            added += 1;
        }
        added
    }

    /// Returns all locally excluded coordinates in sorted canonical order.
    pub fn coordinates(&self) -> Vec<DocumentCoordinate> {
        self.rows.keys().copied().collect()
    }

    /// Number of locally excluded coordinates.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Returns `true` if no local exclusions are recorded.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Returns `true` if local capacity (`max_rows`) has been reached.
    pub fn is_saturated(&self) -> bool {
        self.rows.len() >= self.max_rows
    }

    /// Count of suspect rows that could not be inserted due to saturation.
    pub fn suppressed(&self) -> u64 {
        self.suppressed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scenario: Drive five consecutive numerical rejections with healthy weights, then test
    /// immediate existing-weight corruption, LR ramp progression across interleaved failures,
    /// and lifetime recovery budget exhaustion.
    /// Guarantees: Tier 1 handles rejections 1–2, Tier 2 resets once at 3, Tier 3 starts at 5
    /// (or immediately on unsafe weights), LR ramps strictly on healthy commits, and budget never resets.
    #[test]
    fn recovery_ladder_ramp_corrupt_weights_and_finite_budget() -> Result<()> {
        let mut rc = RecoveryController::new(RecoveryConfig::default())?;
        assert!(rc.health.may_publish());

        // Rejections 1 & 2 -> Tier 1 SkipBatch.
        assert_eq!(rc.on_rejected(false), RecoveryAction::SkipBatch);
        assert_eq!(rc.on_rejected(false), RecoveryAction::SkipBatch);
        assert_eq!(rc.recoveries_used, 0);

        // Rejection 3 -> Tier 2 ResetOptimizer (consumes budget 1).
        assert_eq!(rc.on_rejected(false), RecoveryAction::ResetOptimizer);
        assert_eq!(rc.recoveries_used, 1);
        rc.on_optimizer_reset();
        assert_eq!(rc.health, WorkerHealth::Stabilizing);
        assert_eq!(rc.optimizer_generation, 1);

        // LR ramp: starts at 0.1 * base_lr, advances ONLY on committed steps!
        let base = 1e-4;
        assert!((rc.effective_lr(base) - 1e-5).abs() < 1e-12);
        // Rejection 4 (between k2 and k3) -> SkipBatch, does NOT advance ramp or reset again.
        assert_eq!(rc.on_rejected(false), RecoveryAction::SkipBatch);
        assert_eq!(rc.recoveries_used, 1);
        assert!((rc.effective_lr(base) - 1e-5).abs() < 1e-12);

        // Rejection 5 (== k3) -> Tier 3 EnterHealMode (consumes budget 2).
        assert_eq!(rc.on_rejected(false), RecoveryAction::EnterHealMode);
        assert_eq!(rc.recoveries_used, 2);
        assert_eq!(rc.health, WorkerHealth::Quiescing);
        assert!(!rc.health.may_publish());
        rc.on_heal_started()?;
        rc.on_verifying()?;
        assert_eq!(rc.on_replacement_verified()?, RecoveryAction::Resume);
        assert_eq!(rc.health, WorkerHealth::Stabilizing);
        assert_eq!(rc.consecutive_rejections, 0);

        // Complete 20 healthy commits -> returns to Healthy at full base_lr.
        for _ in 0..19 {
            rc.on_committed();
            assert_eq!(rc.health, WorkerHealth::Stabilizing);
        }
        assert!((rc.effective_lr(base) - base).abs() < 1e-12);
        rc.on_committed();
        assert_eq!(rc.health, WorkerHealth::Healthy);

        // Unsafe existing weights -> immediate Tier 3 (budget 3), then again (budget 4), then FailClosed!
        assert_eq!(
            rc.on_existing_weights_unsafe(),
            RecoveryAction::EnterHealMode
        );
        assert_eq!(rc.recoveries_used, 3);
        rc.on_heal_started()?;
        rc.on_replacement_verified()?;
        assert_eq!(rc.on_rejected(true), RecoveryAction::EnterHealMode);
        assert_eq!(rc.recoveries_used, 4);
        rc.on_heal_started()?;
        rc.on_replacement_verified()?;
        assert_eq!(rc.on_existing_weights_unsafe(), RecoveryAction::FailClosed);
        assert_eq!(rc.health, WorkerHealth::FailedClosed);
        Ok(())
    }

    /// Scenario: Verify `PartitionCoverage` against an explicit per-coordinate oracle across
    /// small tensors (`n < 20`), exact multiples of 20, non-divisible tails, repeated residues,
    /// and skipped rounds.
    /// Guarantees: `is_complete()` returns `true` iff 100% of coordinates across every tensor
    /// have been covered by at least one applied round.
    #[test]
    fn partition_coverage_matches_per_coordinate_oracle() {
        let sizes = [1usize, 3, 7, 19, 20, 37, 100];
        let mut cov = PartitionCoverage::from_parameter_sizes(sizes);
        let mut oracle: Vec<Vec<bool>> = sizes.iter().map(|&n| vec![false; n]).collect();

        // Applying 20 rounds with the SAME residue mod 20 (0, 20, 40, ...) must NOT complete!
        for k in 0..20u64 {
            let r = k * 20;
            cov.record_round(r);
            for (ti, &n) in sizes.iter().enumerate() {
                let g = n.min(20);
                let res = (r % (g as u64)) as usize;
                for idx in (res..n).step_by(g) {
                    oracle[ti][idx] = true;
                }
            }
            assert!(!cov.is_complete());
            assert!(!oracle.iter().all(|v| v.iter().all(|&b| b)));
        }

        // Now apply rounds 0..20 (covering every residue mod every g in 1..=20).
        for r in 0..20u64 {
            cov.record_round(r);
            for (ti, &n) in sizes.iter().enumerate() {
                let g = n.min(20);
                let res = (r % (g as u64)) as usize;
                for idx in (res..n).step_by(g) {
                    oracle[ti][idx] = true;
                }
            }
            let oracle_done = oracle.iter().all(|v| v.iter().all(|&b| b));
            assert_eq!(cov.is_complete(), oracle_done);
        }
        assert!(cov.is_complete());
    }
}
