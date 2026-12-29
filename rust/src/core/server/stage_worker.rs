//! Owner-thread-local pipeline stage worker (`StageWorker`), activation lease
//! accounting, replay/retained VJP execution, SPARTA mutation fencing, and
//! frozen-CPU Full Trainer fallback interval workspace (ADR 008 §7–§8).
//!
//! All LibTorch tensors, `VarStore`s, `StageOutput` autograd handles, and `AdamW`
//! optimizers stay strictly confined to the single owning thread (or `LocalSet`
//! owner pump in virtual-time DST).

use std::{
    num::{NonZeroU32, NonZeroU64},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use tch::{Device, Kind, Tensor, nn};
use tokio_util::sync::CancellationToken;

use super::{
    owner::{StageHost, StageOptimizer},
    recovery::RecoveryAction,
};
use crate::{
    core::{
        ComponentObservation, GuardDecision, GuardViolation, SpikeGuard, SpikeReason,
        optimization::{
            guarded_adamw::PreparedAdamW, optimizer_sparta_async_nstep::inspect_vars_grad_summary,
        },
    },
    models::{
        loss::DEFAULT_LOSS_CHUNK_TOKENS,
        pipeline::{ActivationSpec, Pipeline},
        spec::{Digest, ModelSpec, StageId, TokenSpec},
        stage::{LossOptions, StageContext, StageInput, StageModule, StageOutput},
    },
    net::protocol::{
        AveragingMode,
        pipeline::{Attempt, MAX_WINDOW, Summary},
        pipeline_sentinel::check_ce_envelope,
        scheduling::StageControl,
    },
    tch::Sparta,
};

/// Maximum FP32 scalars copied per bounded slice when cloning committed Full weights into a
/// private CPU fallback replica (ADR 008 §8: `<= 16,384` FP32 = 64 KiB).
const FALLBACK_COPY_SLICE_ELEMS: usize = 16_384;

/// Atomic one-shot commit linearization permit shared with [`AttemptCancel`] (P0-4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PermitState {
    /// Attempt is still reversible; may transition to either `Committing` or `Aborted`.
    Pending,
    /// Irreversible local commit was authorized inside the atomic lock transaction.
    Committing,
    /// Attempt was cancelled or aborted; future commit authorization MUST fail.
    Aborted,
}

/// Bidirectional attempt cancellation primitive + atomic one-shot commit permit shared between
/// transport tasks, directory revocation handlers, and the owner thread (P0-4, P0-5, P1-11).
#[derive(Clone, Debug)]
pub(crate) struct AttemptCancel {
    flag: Arc<AtomicBool>,
    token: CancellationToken,
    permit: Arc<std::sync::Mutex<PermitState>>,
}

impl Default for AttemptCancel {
    fn default() -> Self {
        Self::new()
    }
}

impl AttemptCancel {
    /// Creates a fresh uncancelled attempt cancellation latch in `Pending` permit state.
    pub(crate) fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
            token: CancellationToken::new(),
            permit: Arc::new(std::sync::Mutex::new(PermitState::Pending)),
        }
    }

    /// Creates a child cancellation latch linked to `parent`.
    pub(crate) fn child_of(parent: &CancellationToken) -> Self {
        let initial_cancelled = parent.is_cancelled();
        Self {
            flag: Arc::new(AtomicBool::new(initial_cancelled)),
            token: parent.child_token(),
            permit: Arc::new(std::sync::Mutex::new(if initial_cancelled {
                PermitState::Aborted
            } else {
                PermitState::Pending
            })),
        }
    }

    /// Atomically transitions `Pending -> Aborted` and fires the cancellation token.
    /// Once `Committing` has been issued, cancellation cannot roll back or abort the
    /// irreversible local mutation (P0-4).
    pub(crate) fn cancel(&self) {
        let mut st = self.permit.lock().unwrap_or_else(|e| e.into_inner());
        if *st == PermitState::Committing {
            return;
        }
        *st = PermitState::Aborted;
        drop(st);
        self.flag.store(true, Ordering::Release);
        self.token.cancel();
    }

    /// Atomically revokes commit authorization (`Pending -> Aborted`) WITHOUT cancelling the
    /// transport cancellation token so guarded `/2` rejection controls (`GuardRejected` /
    /// `AbortGuard`) can still be transmitted cleanly over the live stream (ADR 011 P0-08).
    pub(crate) fn revoke_commit_only(&self) {
        let mut st = self.permit.lock().unwrap_or_else(|e| e.into_inner());
        if *st == PermitState::Committing {
            return;
        }
        *st = PermitState::Aborted;
        drop(st);
        self.flag.store(true, Ordering::Release);
    }

    /// Atomically transitions `Pending -> Committing` inside the commit linearization lock
    /// transaction (P0-4). Fails closed if the attempt was already cancelled, aborted, or
    /// previously committed.
    pub(crate) fn try_issue_commit_permit(&self) -> Result<()> {
        let mut st = self.permit.lock().unwrap_or_else(|e| e.into_inner());
        if *st != PermitState::Pending
            || self.flag.load(Ordering::Acquire)
            || self.token.is_cancelled()
        {
            if *st == PermitState::Pending {
                *st = PermitState::Aborted;
            }
            bail!("commit permit denied: attempt already cancelled, aborted, or committed");
        }
        *st = PermitState::Committing;
        Ok(())
    }

    /// Verifies the permit is still `Pending` and uncancelled without consuming it (for
    /// pre-transmission checks before `Commit` is written downstream).
    pub(crate) fn ensure_pending(&self) -> Result<()> {
        let st = self.permit.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(
            *st == PermitState::Pending
                && !self.flag.load(Ordering::Acquire)
                && !self.token.is_cancelled(),
            "attempt permit no longer pending"
        );
        Ok(())
    }

    /// Returns `true` if cancelled/aborted by transport, revocation, or owner (never `true` once
    /// `Committing` has been issued).
    pub(crate) fn is_cancelled(&self) -> bool {
        let st = self.permit.lock().unwrap_or_else(|e| e.into_inner());
        if *st == PermitState::Committing {
            return false;
        }
        *st == PermitState::Aborted
            || self.flag.load(Ordering::Acquire)
            || self.token.is_cancelled()
    }

    /// Returns `true` once the irreversible commit permit has been issued.
    #[allow(dead_code)]
    pub(crate) fn is_committing(&self) -> bool {
        matches!(
            *self.permit.lock().unwrap_or_else(|e| e.into_inner()),
            PermitState::Committing
        )
    }

    /// Returns a cloned [`CancellationToken`] for `tokio::select!` waits.
    pub(crate) fn token(&self) -> CancellationToken {
        self.token.clone()
    }
}

/// Authoritative owner-emitted terminal outcome for every admitted Partial attempt (P0-6, P0-8).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum OwnerTerminalEvent {
    /// Irreversible local `AdamW::step()` succeeded and stage credit was recorded.
    Committed {
        attempt: Attempt,
        owner_version: u64,
        param_version: u64,
        committed_steps: u64,
    },
    /// Reversible attempt aborted or evicted cleanly without mutating live weights.
    Aborted {
        attempt: Attempt,
        is_ttl: bool,
        reason: &'static str,
    },
    /// Unrecoverable owner poison (e.g. AdamW or post-commit accounting failure).
    Poisoned { reason: String },
    /// Guarded owner escalated beyond Tier 1 and requires Tier 2 reset, Tier 3 healing, or fail-closed stop.
    RecoveryNeeded {
        action: RecoveryAction,
        reason: SpikeReason,
        recovery_generation: u64,
    },
}

/// Unique owner-minted handle identifying one active pipeline attempt on a worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct AttemptKey {
    /// Wire attempt identifier minted by stage 0.
    pub attempt: Attempt,
    /// Local pipeline service registration epoch.
    pub service_epoch: u64,
    /// Strictly increasing owner-local attempt serial (prevents ABA slot reuse).
    pub local_serial: u64,
}

/// Unique key binding one saved forward lease to its owning attempt, stage, item, and parameter version.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LeaseKey {
    /// Owning attempt key.
    pub key: AttemptKey,
    /// Stage ID (`k`).
    pub stage: StageId,
    /// Microbatch index `0..M`.
    pub i: u16,
    /// Pinned stage parameter version at forward time.
    pub param_version: u64,
}

/// Owned host-side stage input retained for activation-checkpointed replay.
pub(crate) enum OwnedStageInput {
    /// Stage 0 `[b, T]` validated `i64` token IDs.
    Tokens {
        /// Row-major `[rows, time]` token IDs.
        ids: Vec<i64>,
        /// Microbatch row count `b`.
        rows: u16,
        /// Sequence length `T`.
        time: u32,
    },
    /// Stage `k > 0` `[b, T, H]` validated finite FP32 hidden activations.
    Hidden {
        /// Row-major `[rows, time, width]` FP32 values.
        values: Vec<f32>,
        /// Microbatch row count `b`.
        rows: u16,
        /// Sequence length `T`.
        time: u32,
        /// Input hidden width `H`.
        width: u32,
    },
}

impl OwnedStageInput {
    fn to_stage_input(&self, device: Device) -> Result<StageInput> {
        match self {
            Self::Tokens { ids, rows, time } => {
                let t = Tensor::f_from_slice(ids)?
                    .f_view([i64::from(*rows), i64::from(*time)])?
                    .f_to_device(device)?;
                Ok(StageInput::Tokens(t))
            }
            Self::Hidden {
                values,
                rows,
                time,
                width,
            } => {
                let t = Tensor::f_from_slice(values)?
                    .f_view([i64::from(*rows), i64::from(*time), i64::from(*width)])?
                    .f_to_device(device)?;
                Ok(StageInput::Hidden(t))
            }
        }
    }
}

/// Saved forward state for one in-flight microbatch lease (shared by Partial and Fallback).
enum SavedForward {
    /// Slot reserved pre-ingress before forward execution completes (P1-8).
    Reserved,
    /// Default activation checkpointing: owned host input + bitwise BLAKE3 hash of original hidden.
    Replay {
        input: OwnedStageInput,
        hidden_hash: Digest,
    },
    /// Opt-in retained autograd graph when `StageModule::retained_forward_bound` returned `Some(bound)`.
    Retained(StageOutput),
    /// Terminal stage return buffer still in transit until explicitly released by transport (P1-8).
    TerminalPending,
}

struct StageForward {
    key: LeaseKey,
    expires: Duration,
    saved: SavedForward,
    charge_bytes: u64,
}

/// Monotone lifecycle phase of the single trainable `StageWorker` attempt slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorkerPhase {
    /// Ready to accept a new attempt (unless a SPARTA writer is pending).
    Idle,
    /// Attempt admitted and gradients zeroed; receiving microbatches.
    Collecting,
    /// All `M` microbatches backwarded and zero active leases; local summary inspected.
    Prepared,
    /// Guarded `/2` reversible validation in progress (`CheckUpdate` received).
    CheckingUpdate,
    /// Guarded `/2` prospective AdamW candidate staged and verified; ready for final `Commit`.
    GuardReady,
    /// Agreed global clip scale applied to speculative gradients; ready for final commit permit.
    Scaled,
    /// Irreversible local `AdamW::step()` in progress.
    Committing,
    /// Unrecoverable native failure after mutation; owner must stop without saving.
    Poisoned,
}

/// Static capacity limits for [`StageWorker`] and [`FallbackSession`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct WorkerLimits {
    /// Configured maximum active microbatch leases (`1..=8`).
    pub max_active_leases: u16,
    /// Configured maximum simultaneous activation bytes (`64 KiB..=8 GiB`).
    pub max_activation_bytes: u64,
    /// Maximum negotiated window (`1..=min(max_active_leases, 8)`).
    pub max_inflight_microbatches: u16,
    /// Per-item lease TTL.
    pub lease_ttl: Duration,
    /// Maximum grace granted to an in-flight attempt when a SPARTA `Apply` parks.
    pub writer_grace: Duration,
    /// Optional authoritative owner-enforced successful-step limit (P0-7).
    pub max_committed_steps: Option<u64>,
}

/// Diagnostic counters reported in `Progress::PipelineHealth`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WorkerMetrics {
    /// Currently live activation leases.
    pub active_leases: u16,
    /// High-water mark of live activation leases.
    pub peak_leases: u16,
    /// Currently charged activation bytes.
    pub active_bytes: u64,
    /// High-water mark of charged activation bytes.
    pub peak_bytes: u64,
    /// Leases evicted on TTL expiry.
    pub ttl_evictions: u64,
    /// Attempts cancelled/aborted prior to commit.
    pub cancellations: u64,
    /// Replay output hash mismatches detected.
    pub replay_mismatches: u64,
    /// Total committed local optimizer steps driven by pipeline attempts.
    pub committed_steps: u64,
}

/// Computes the conservative per-microbatch-slot activation byte bound `A(J)` from ADR 008 §7:
/// `A(J) = 12*n + sum_{k in J} (2*I_k + 2*O_k + R_k)` where `n = rows * time`.
pub(crate) fn slot_activation_bytes(
    pipeline: &Pipeline,
    first_stage: StageId,
    end_stage: StageId,
    rows: u16,
    time: u32,
    retained_bounds: &[Option<u64>],
) -> Result<u64> {
    ensure!(
        first_stage < end_stage && end_stage <= pipeline.stage_count(),
        "invalid stage interval [{first_stage}, {end_stage})"
    );
    let interval_len = usize::from(end_stage - first_stage);
    ensure!(
        retained_bounds.len() == interval_len,
        "retained_bounds length {} != interval length {interval_len}",
        retained_bounds.len()
    );
    let n = u64::from(rows)
        .checked_mul(u64::from(time))
        .context("slot n overflow")?;
    let mut total = n.checked_mul(12).context("slot target bytes overflow")?;
    for (idx, k) in (first_stage..end_stage).enumerate() {
        let desc = pipeline.stage(k)?;
        let i_k = match desc.input {
            ActivationSpec::TokensI64 => n.checked_mul(8).context("tokens input overflow")?,
            ActivationSpec::HiddenF32 { width } => n
                .checked_mul(4)
                .and_then(|v| v.checked_mul(u64::from(width)))
                .context("hidden input overflow")?,
        };
        let o_k = match desc.output {
            ActivationSpec::TokensI64 => bail!("stage output cannot be TokensI64"),
            ActivationSpec::HiddenF32 { width } => n
                .checked_mul(4)
                .and_then(|v| v.checked_mul(u64::from(width)))
                .context("hidden output overflow")?,
        };
        let r_k = retained_bounds[idx].unwrap_or(0);
        let stage_bytes = i_k
            .checked_mul(2)
            .and_then(|v| v.checked_add(o_k.checked_mul(2)?))
            .and_then(|v| v.checked_add(r_k))
            .context("stage slot bytes overflow")?;
        total = total
            .checked_add(stage_bytes)
            .context("total slot bytes overflow")?;
    }
    ensure!(total > 0, "zero slot activation bytes");
    Ok(total)
}

/// Shared terminal chunked-loss validation helper (P1-16).
fn run_validated_terminal_loss<T: StageModule>(
    module: &T,
    output: StageOutput,
    targets_u32: &[u32],
    rows: u16,
    context: u32,
    batch: u16,
    device: Device,
) -> Result<(f32, u64, Option<Tensor>)> {
    let expected_valid = u64::from(rows) * u64::from(context);
    ensure!(
        targets_u32.len() as u64 == expected_valid,
        "targets length {} != expected {expected_valid}",
        targets_u32.len()
    );
    let vocab = module.context().tokens.vocab_size;
    let mut targets_i64 = Vec::with_capacity(targets_u32.len());
    for &t in targets_u32 {
        ensure!(t < vocab, "target ID {t} out of range 0..{vocab}");
        targets_i64.push(i64::from(t));
    }
    let targets_tensor = Tensor::f_from_slice(&targets_i64)?
        .f_view([i64::from(rows), i64::from(context)])?
        .f_to_device(device)?;
    let norm_tokens =
        NonZeroU64::new(u64::from(batch) * u64::from(context)).context("zero norm tokens")?;
    let loss_out = module.backward_chunked_loss(
        output,
        &targets_tensor,
        LossOptions {
            chunk_tokens: NonZeroU32::new(DEFAULT_LOSS_CHUNK_TOKENS).unwrap(),
            normalization_tokens: norm_tokens,
        },
    )?;
    ensure!(
        loss_out.valid_tokens == expected_valid,
        "loss valid_tokens {} != expected {expected_valid}",
        loss_out.valid_tokens
    );
    let loss_sum = loss_out
        .loss_sum
        .f_to_device(Device::Cpu)?
        .f_double_value(&[])?;
    ensure!(
        loss_sum.is_finite() && loss_sum >= 0.0,
        "non-finite or negative loss_sum {loss_sum}"
    );
    check_ce_envelope(loss_sum / (expected_valid as f64))?;
    let loss_f32 = loss_sum as f32;
    ensure!(
        loss_f32.is_finite() && loss_f32 >= 0.0,
        "FP32 loss overflow"
    );
    Ok((loss_f32, expected_valid, loss_out.input_grad))
}

/// Preflights owner version, stage param version, and SPARTA credit headroom before entering
/// `Prepared` and again immediately before `Committing` (P1-12).
fn preflight_commit_headroom(
    owner_version: u64,
    param_version: u64,
    control: Option<&StageControl>,
    tokens: u64,
) -> Result<(u64, u64)> {
    // Valid hosted stamps require `owner_version < u64::MAX` and `param_version < u64::MAX`.
    let next_owner_ver = owner_version
        .checked_add(1)
        .filter(|&v| v < u64::MAX)
        .context("owner version exhausted")?;
    let next_param_ver = param_version
        .checked_add(1)
        .filter(|&v| v < u64::MAX)
        .context("stage param version exhausted")?;
    if let Some(ctrl) = control {
        let p = ctrl.progress();
        ensure!(
            p.mode == AveragingMode::Normal,
            "non-Normal stage control on partial trainer"
        );
        let next_tok = p
            .since_sync_tokens
            .checked_add(tokens)
            .context("stage token counter overflow")?;
        ensure!(next_tok <= u64::MAX / 2, "stage credit headroom exhausted");
    }
    Ok((next_owner_ver, next_param_ver))
}

/// Active attempt state pinned on a single-stage Partial `StageWorker`.
struct ActiveAttempt {
    key: AttemptKey,
    stage_id: StageId,
    pinned_param_version: u64,
    batch: u16,
    context: u32,
    micros: u16,
    window: u16,
    slot_bytes: u64,
    deadline: Duration,
    cancel: AttemptCancel,
    forwards_done: u16,
    backwards_done: u16,
    leases: Vec<StageForward>,
    prepared_summary: Option<Summary>,
    agreed_scale: Option<f64>,
    prepared_candidate: Option<PreparedAdamW>,
    guarded_global_obs: Option<(f64, f64)>,
    commit_decision_started: bool,
}

/// Single-threaded owner component managing bounded activation leases, replay/retained
/// VJP execution, gradient preparation/scaling/commit, and mutation fencing for one
/// hosted Partial stage (ADR 008 §7).
pub(crate) struct StageWorker {
    limits: WorkerLimits,
    phase: WorkerPhase,
    next_serial: u64,
    active: Option<ActiveAttempt>,
    writer_pending: bool,
    writer_parked_at: Option<Duration>,
    metrics: WorkerMetrics,
}

impl StageWorker {
    /// Creates a new idle worker enforcing `limits`.
    pub(crate) fn new(limits: WorkerLimits) -> Self {
        Self {
            limits,
            phase: WorkerPhase::Idle,
            next_serial: 1,
            active: None,
            writer_pending: false,
            writer_parked_at: None,
            metrics: WorkerMetrics::default(),
        }
    }

    /// Current worker phase.
    pub(crate) const fn phase(&self) -> WorkerPhase {
        self.phase
    }

    /// Returns `true` if the worker holds an active attempt (blocking SPARTA applies).
    pub(crate) const fn is_active(&self) -> bool {
        !matches!(self.phase, WorkerPhase::Idle | WorkerPhase::Poisoned)
    }

    /// Current diagnostic metrics.
    pub(crate) const fn metrics(&self) -> WorkerMetrics {
        self.metrics
    }

    /// Returns `true` if the authoritative committed-step limit has been reached (P0-7).
    pub(crate) const fn step_limit_reached(&self) -> bool {
        match self.limits.max_committed_steps {
            Some(max_steps) => self.metrics.committed_steps >= max_steps,
            None => false,
        }
    }

    /// Marks that a same-stage SPARTA `Apply` is parked waiting for the current step to finish.
    pub(crate) fn mark_writer_pending(&mut self, now: Duration) {
        self.writer_pending = true;
        self.writer_parked_at = Some(now);
    }

    /// Clears the pending SPARTA writer flag after the parked apply executes or drops.
    pub(crate) fn clear_writer_pending(&mut self) {
        self.writer_pending = false;
        self.writer_parked_at = None;
    }

    /// Returns `true` if the parked SPARTA writer grace has expired and a reversible attempt
    /// should be aborted so the writer cannot be starved.
    ///
    /// Per P1-10, ONLY an already-issued local AdamW mutation (`WorkerPhase::Committing`) is
    /// exempt from writer grace; waiting on a remote child's `Applied` remains reversible locally.
    pub(crate) fn writer_grace_expired(&self, now: Duration) -> bool {
        let Some(parked_at) = self.writer_parked_at else {
            return false;
        };
        let Some(active) = &self.active else {
            return false;
        };
        if self.phase == WorkerPhase::Committing {
            return false;
        }
        let grace_at = parked_at.saturating_add(self.limits.writer_grace);
        now >= grace_at.min(active.deadline)
    }

    /// Earliest expiry deadline across the active attempt, its saved leases, and parked writer grace.
    pub(crate) fn next_expiry(&self) -> Option<Duration> {
        let active = self.active.as_ref()?;
        let mut earliest = active.deadline;
        for lease in &active.leases {
            earliest = earliest.min(lease.expires);
        }
        if let Some(parked_at) = self.writer_parked_at
            && self.phase != WorkerPhase::Committing
        {
            earliest = earliest.min(parked_at.saturating_add(self.limits.writer_grace));
        }
        Some(earliest)
    }

    /// Admits one new pipeline attempt on `host`, returning `(AttemptKey, negotiated_window)`.
    ///
    /// Fails closed if a SPARTA writer is pending, another attempt is active, the authoritative
    /// step limit has been reached, capacity is insufficient (`W == 0`), or the owner is poisoned.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_attempt<T: StageModule>(
        &mut self,
        host: &mut StageHost<T, StageOptimizer>,
        pipeline: &Pipeline,
        attempt: Attempt,
        service_epoch: u64,
        batch: u16,
        context: u32,
        micros: u16,
        offered_window: u16,
        now: Duration,
        deadline: Duration,
        cancel: AttemptCancel,
    ) -> Result<(AttemptKey, u16)> {
        ensure!(
            self.phase != WorkerPhase::Poisoned,
            "poisoned: stage worker poisoned"
        );
        ensure!(
            !self.step_limit_reached(),
            "step_limit_reached: downstream stage reached configured step limit"
        );
        ensure!(
            self.phase == WorkerPhase::Idle && self.active.is_none(),
            "busy: stage worker already holds an active attempt"
        );
        ensure!(
            !self.writer_pending,
            "busy: SPARTA apply writer pending on this stage"
        );
        ensure!(now < deadline, "attempt deadline already expired");
        ensure!(!cancel.is_cancelled(), "attempt already cancelled");
        ensure!(
            micros >= 1 && batch >= micros && batch.is_multiple_of(micros),
            "invalid microbatch split {micros} for batch {batch}"
        );
        let rows = batch / micros;
        let stage_id = host.weights.id;
        let retained_bound = host.weights.module.retained_forward_bound(rows, context);
        let slot_bytes = slot_activation_bytes(
            pipeline,
            stage_id,
            stage_id + 1,
            rows,
            context,
            &[retained_bound],
        )?;
        let by_bytes = self.limits.max_activation_bytes / slot_bytes;
        let w_local = micros
            .min(offered_window)
            .min(self.limits.max_inflight_microbatches)
            .min(self.limits.max_active_leases)
            .min(MAX_WINDOW)
            .min(u16::try_from(by_bytes).unwrap_or(u16::MAX));
        ensure!(
            w_local >= 1,
            "too_large: single slot ({slot_bytes} B) exceeds activation budget ({} B)",
            self.limits.max_activation_bytes
        );

        let serial = self.next_serial;
        self.next_serial = self
            .next_serial
            .checked_add(1)
            .context("stage worker attempt serial overflow")?;
        host.optimizer.zero_grad();
        let key = AttemptKey {
            attempt,
            service_epoch,
            local_serial: serial,
        };
        self.active = Some(ActiveAttempt {
            key,
            stage_id,
            pinned_param_version: host.param_version,
            batch,
            context,
            micros,
            window: w_local,
            slot_bytes,
            deadline,
            cancel,
            forwards_done: 0,
            backwards_done: 0,
            leases: Vec::with_capacity(usize::from(w_local)),
            prepared_summary: None,
            agreed_scale: None,
            prepared_candidate: None,
            guarded_global_obs: None,
            commit_decision_started: false,
        });
        self.phase = WorkerPhase::Collecting;
        Ok((key, w_local))
    }

    /// Pre-reserves the logical activation slot for microbatch `i` BEFORE tensor ingress (P1-8),
    /// starting the absolute lease TTL clock from ingress time.
    pub(crate) fn reserve_slot<T: StageModule>(
        &mut self,
        host: &StageHost<T, StageOptimizer>,
        key: AttemptKey,
        i: u16,
        now: Duration,
    ) -> Result<()> {
        self.validate_collecting(host, key, now)?;
        let active = self.active.as_mut().unwrap();
        ensure!(i < active.micros, "reserve_slot index {i} out of range");
        ensure!(
            !active.leases.iter().any(|l| l.key.i == i),
            "duplicate activation slot reservation for item {i}"
        );
        ensure!(
            active.leases.len() < usize::from(active.window)
                && active.leases.len() < usize::from(self.limits.max_active_leases),
            "activation lease window saturated"
        );
        let next_bytes = self
            .metrics
            .active_bytes
            .checked_add(active.slot_bytes)
            .context("active bytes overflow")?;
        ensure!(
            next_bytes <= self.limits.max_activation_bytes,
            "activation byte budget exceeded"
        );
        let expires = active
            .deadline
            .min(now.saturating_add(self.limits.lease_ttl));
        active.leases.push(StageForward {
            key: LeaseKey {
                key,
                stage: active.stage_id,
                i,
                param_version: active.pinned_param_version,
            },
            expires,
            saved: SavedForward::Reserved,
            charge_bytes: active.slot_bytes,
        });
        self.metrics.active_leases = active.leases.len() as u16;
        self.metrics.peak_leases = self.metrics.peak_leases.max(self.metrics.active_leases);
        self.metrics.active_bytes = next_bytes;
        self.metrics.peak_bytes = self.metrics.peak_bytes.max(next_bytes);
        Ok(())
    }

    /// Releases a `TerminalPending` slot lease once the terminal `BackwardResp` buffer has
    /// been written to the stream or discarded (P1-8).
    pub(crate) fn release_slot(&mut self, key: AttemptKey, i: u16) -> Result<()> {
        let Some(active) = self.active.as_mut() else {
            return Ok(());
        };
        if active.key != key {
            return Ok(());
        }
        if let Some(pos) = active
            .leases
            .iter()
            .position(|l| l.key.i == i && matches!(l.saved, SavedForward::TerminalPending))
        {
            let lease = active.leases.remove(pos);
            self.metrics.active_leases = active.leases.len() as u16;
            self.metrics.active_bytes =
                self.metrics.active_bytes.saturating_sub(lease.charge_bytes);
        }
        Ok(())
    }

    /// Executes a non-final stage forward pass for microbatch `i`, upgrading the pre-reserved
    /// ingress slot (or reserving if called directly in unit tests) to either a replay lease
    /// or an audited retained `StageOutput`.
    ///
    /// Returns the contiguous finite FP32 host hidden cut `[b * T * H]`.
    pub(crate) fn forward_item<T: StageModule>(
        &mut self,
        host: &StageHost<T, StageOptimizer>,
        key: AttemptKey,
        i: u16,
        input: OwnedStageInput,
        now: Duration,
    ) -> Result<Vec<f32>> {
        self.validate_collecting(host, key, now)?;
        let has_reserved = self
            .active
            .as_ref()
            .unwrap()
            .leases
            .iter()
            .any(|l| l.key.i == i && matches!(l.saved, SavedForward::Reserved));
        if !has_reserved {
            self.reserve_slot(host, key, i, now)?;
        }
        let active = self.active.as_mut().unwrap();
        ensure!(
            !host.weights.module.is_last(),
            "final stage must use loss_item instead of forward_item"
        );
        ensure!(
            i == active.forwards_done && i < active.micros,
            "out-of-order forward item {i}, expected {}",
            active.forwards_done
        );
        let pos = active
            .leases
            .iter()
            .position(|l| l.key.i == i && matches!(l.saved, SavedForward::Reserved))
            .context("missing reserved slot for forward_item")?;
        ensure!(
            now < active.leases[pos].expires,
            "activation slot expired before forward_item {i}"
        );

        let device = host.weights.module.context().device;
        let stage_in = input.to_stage_input(device)?;
        let output = host.weights.module.forward_stage(stage_in)?;
        let host_hidden = extract_finite_f32(output.hidden_ref())?;
        let hidden_hash = hash_f32_slice(&host_hidden);

        let rows = active.batch / active.micros;
        let saved = if host
            .weights
            .module
            .retained_forward_bound(rows, active.context)
            .is_some()
        {
            SavedForward::Retained(output)
        } else {
            drop(output); // Drop autograd graph immediately before sending over network!
            SavedForward::Replay { input, hidden_hash }
        };

        active.leases[pos].saved = saved;
        active.forwards_done += 1;
        Ok(host_hidden)
    }

    /// Rechecks that the active attempt and slot `i` have NOT expired or been cancelled after
    /// native LibTorch execution (P0-3, P1-26), returning the exact absolute slot expiry offset
    /// (relative to owner origin) if slot `i` is still held!
    pub(crate) fn verify_post_native_slot(
        &self,
        key: AttemptKey,
        i: u16,
        now_after: Duration,
    ) -> Result<Option<Duration>> {
        let active = self.active.as_ref().context("no active attempt")?;
        ensure!(active.key == key, "attempt key mismatch");
        ensure!(
            now_after < active.deadline && !active.cancel.is_cancelled(),
            "attempt expired or cancelled during native stage execution"
        );
        if let Some(lease) = active.leases.iter().find(|l| l.key.i == i) {
            ensure!(
                now_after < lease.expires,
                "activation lease expired during native execution on item {i}"
            );
            return Ok(Some(lease.expires));
        }
        Ok(None)
    }

    /// Executes final-stage forward + chunked FP32 cross-entropy backward in one command
    /// (zero retained graph across network waits), keeping the slot charged as `TerminalPending`
    /// until transport explicitly calls `release_slot` (or immediately releasing when `hold_terminal_slot` is false).
    ///
    /// Returns `(loss_sum_f32, valid_tokens, optional_input_cut_grad)`.
    pub(crate) fn loss_item<T: StageModule>(
        &mut self,
        host: &StageHost<T, StageOptimizer>,
        key: AttemptKey,
        i: u16,
        input: OwnedStageInput,
        targets_u32: &[u32],
        now: Duration,
    ) -> Result<(f32, u64, Option<Vec<f32>>)> {
        self.validate_collecting(host, key, now)?;
        let has_reserved = self
            .active
            .as_ref()
            .unwrap()
            .leases
            .iter()
            .any(|l| l.key.i == i && matches!(l.saved, SavedForward::Reserved));
        let active = self.active.as_mut().unwrap();
        ensure!(
            host.weights.module.is_last(),
            "loss_item is only valid on the final stage"
        );
        ensure!(
            i == active.forwards_done && i == active.backwards_done && i < active.micros,
            "out-of-order final-stage loss item {i}"
        );
        if has_reserved {
            let pos = active
                .leases
                .iter()
                .position(|l| l.key.i == i && matches!(l.saved, SavedForward::Reserved))
                .context("missing reserved slot for loss_item")?;
            ensure!(
                now < active.leases[pos].expires,
                "activation slot expired before loss_item {i}"
            );
        }
        let rows = active.batch / active.micros;
        let device = host.weights.module.context().device;
        let stage_in = input.to_stage_input(device)?;
        let output = host.weights.module.forward_stage(stage_in)?;
        let (loss_f32, expected_valid, grad_opt) = run_validated_terminal_loss(
            &host.weights.module,
            output,
            targets_u32,
            rows,
            active.context,
            active.batch,
            device,
        )?;
        let cut_grad = match grad_opt {
            Some(g) => Some(extract_finite_f32(&g)?),
            None => None,
        };
        if has_reserved
            && let Some(pos) = active
                .leases
                .iter()
                .position(|l| l.key.i == i && matches!(l.saved, SavedForward::Reserved))
        {
            // Keep slot charged with its ingress TTL until transport finishes writing BackwardResp!
            active.leases[pos].saved = SavedForward::TerminalPending;
        }
        active.forwards_done += 1;
        active.backwards_done += 1;
        Ok((loss_f32, expected_valid, cut_grad))
    }

    /// Consumes the saved forward lease for microbatch `i`, runs VJP against `grad_values`,
    /// and returns the detached host input gradient (`None` for stage 0).
    ///
    /// Per P1-8, the lease remains charged throughout replay and VJP and is released ONLY
    /// after the output gradient is extracted cleanly (on error, `abort_attempt` clears all leases).
    pub(crate) fn backward_item<T: StageModule>(
        &mut self,
        host: &StageHost<T, StageOptimizer>,
        key: AttemptKey,
        i: u16,
        grad_values: &[f32],
        now: Duration,
        now_after: impl FnOnce() -> Duration,
    ) -> Result<(Option<Vec<f32>>, Option<Duration>)> {
        self.validate_collecting(host, key, now)?;
        let active = self.active.as_mut().unwrap();
        ensure!(
            i == active.backwards_done && i < active.forwards_done,
            "out-of-order backward item {i}, expected {}",
            active.backwards_done
        );
        let pos = active
            .leases
            .iter()
            .position(|l| {
                l.key.i == i
                    && l.key.key == key
                    && matches!(
                        l.saved,
                        SavedForward::Replay { .. } | SavedForward::Retained(_)
                    )
            })
            .with_context(|| format!("missing saved forward lease for item {i}"))?;

        let slot_expires = active.leases[pos].expires;
        ensure!(
            now < slot_expires,
            "activation lease expired before backward item {i}"
        );
        ensure!(
            active.leases[pos].key.param_version == host.param_version,
            "stale parameter version on backward item {i}"
        );

        // Temporarily swap out SavedForward while keeping the charged slot in `active.leases`
        // until VJP finishes cleanly (P1-8).
        let saved = std::mem::replace(&mut active.leases[pos].saved, SavedForward::Reserved);
        let device = host.weights.module.context().device;
        let output = match saved {
            SavedForward::Retained(out) => out,
            SavedForward::Replay { input, hidden_hash } => {
                let stage_in = input.to_stage_input(device)?;
                let replayed = host.weights.module.forward_stage(stage_in)?;
                let replayed_host = extract_finite_f32(replayed.hidden_ref())?;
                let actual_hash = hash_f32_slice(&replayed_host);
                if actual_hash != hidden_hash {
                    self.metrics.replay_mismatches += 1;
                    bail!("activation replay hidden hash mismatch on item {i}");
                }
                replayed
            }
            SavedForward::Reserved | SavedForward::TerminalPending => unreachable!(),
        };

        let out_shape = output.shape();
        let expected_elems: usize = out_shape.iter().map(|&d| d as usize).product();
        ensure!(
            grad_values.len() == expected_elems,
            "cut gradient length {} != expected {expected_elems}",
            grad_values.len()
        );
        let grad_tensor = Tensor::f_from_slice(grad_values)?
            .f_view(out_shape.as_slice())?
            .f_to_device(device)?;
        let upstream = host
            .weights
            .module
            .backward_from_grad(output, grad_tensor)?;
        let upstream_host = match upstream {
            Some(g) => Some(extract_finite_f32(&g)?),
            None => None,
        };

        // P0-3: Validate post-native attempt deadline, slot expiry, AND cancellation BEFORE
        // removing stage-0's slot (an expired stage-0 VJP MUST fail instead of committing!).
        let done_at = now_after();
        ensure!(
            done_at < active.deadline && done_at < slot_expires && !active.cancel.is_cancelled(),
            "attempt or activation lease expired during native backward execution on item {i}"
        );

        // P0-3: When returning an upstream cut gradient (`Some`), KEEP the slot charged as
        // `TerminalPending` with its original absolute expiry until transport explicitly calls
        // `release_slot` after writing `BackwardResp` (or aborts on error)! Only stage 0 (`None`)
        // releases immediately after passing post-native expiry verification.
        let held_expires = if upstream_host.is_some() {
            active.leases[pos].saved = SavedForward::TerminalPending;
            Some(slot_expires)
        } else {
            let lease = active.leases.remove(pos);
            self.metrics.active_leases = active.leases.len() as u16;
            self.metrics.active_bytes =
                self.metrics.active_bytes.saturating_sub(lease.charge_bytes);
            None
        };
        active.backwards_done += 1;
        Ok((upstream_host, held_expires))
    }

    /// Inspects accumulated gradients after all `M` forwards and backwards finish,
    /// preflighting successor versions and SPARTA credit headroom (P1-12, P0-8), and
    /// transitioning `Collecting -> Prepared`.
    pub(crate) fn prepare_step<T: StageModule>(
        &mut self,
        host: &StageHost<T, StageOptimizer>,
        owner_version: u64,
        control: Option<&StageControl>,
        key: AttemptKey,
        now: Duration,
    ) -> Result<Summary> {
        self.validate_collecting(host, key, now)?;
        let active = self.active.as_mut().unwrap();
        ensure!(
            active.forwards_done == active.micros
                && active.backwards_done == active.micros
                && active.leases.is_empty(),
            "cannot prepare step before all {} microbatches complete and leases release",
            active.micros
        );
        let tokens = u64::from(active.batch) * u64::from(active.context);
        // P0-8: Counter/credit headroom exhaustion is fatal at first detection during Prepare!
        if let Err(err) =
            preflight_commit_headroom(owner_version, host.param_version, control, tokens)
        {
            self.poison_active();
            return Err(
                err.context("owner poisoned: irreversible counter headroom exhausted at prepare")
            );
        }
        let expected_params = host.weights.module.context().descriptor.parameters.len();
        let device = host.weights.module.context().device;
        let summary =
            host.optimizer
                .inspect_grad_summary(active.stage_id, expected_params, device)?;
        active.prepared_summary = Some(summary);
        self.phase = WorkerPhase::Prepared;
        Ok(summary)
    }

    /// Scales accumulated speculative gradients in-place by verified global `scale` in `(0, 1]`,
    /// transitioning `Prepared -> Scaled`.
    pub(crate) fn scale_step<T: StageModule>(
        &mut self,
        host: &mut StageHost<T, StageOptimizer>,
        key: AttemptKey,
        scale: f64,
        now: Duration,
    ) -> Result<()> {
        ensure!(
            self.phase == WorkerPhase::Prepared,
            "cannot scale gradients from phase {:?}",
            self.phase
        );
        let active = self.active.as_mut().context("no active attempt")?;
        ensure!(active.key == key, "attempt key mismatch in scale_step");
        ensure!(
            host.param_version == active.pinned_param_version,
            "parameter version changed before scale_step"
        );
        ensure!(
            now < active.deadline,
            "attempt deadline expired before scale"
        );
        ensure!(
            !active.cancel.is_cancelled(),
            "attempt cancelled before scale"
        );
        host.optimizer.scale_grads(scale)?;
        active.agreed_scale = Some(scale);
        self.phase = WorkerPhase::Scaled;
        Ok(())
    }

    /// Guarded `/2` reversible candidate staging: computes prospective AdamW update without
    /// mutating live weights/moments, checks component/moment/update health via `guard`, and
    /// transitions `Prepared -> CheckingUpdate -> GuardReady` on accept (or cleanly aborts
    /// back to `Idle` on reject, ADR 011 §8.7).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn stage_guard_candidate<T: StageModule>(
        &mut self,
        host: &mut StageHost<T, StageOptimizer>,
        key: AttemptKey,
        scale: f64,
        effective_lr: f64,
        mean_loss: f64,
        global_norm: f64,
        guard: &SpikeGuard,
        now: Duration,
    ) -> Result<
        std::result::Result<
            Vec<ComponentObservation>,
            (GuardViolation, Option<OwnerTerminalEvent>),
        >,
    > {
        ensure!(
            self.phase == WorkerPhase::Prepared,
            "cannot stage guarded candidate from phase {:?}",
            self.phase
        );
        ensure!(
            !self.writer_grace_expired(now),
            "sparta writer grace expired before guarded check"
        );
        let active = self.active.as_ref().context("no active attempt")?;
        ensure!(
            active.key == key,
            "attempt key mismatch in stage_guard_candidate"
        );
        ensure!(
            host.param_version == active.pinned_param_version,
            "parameter version changed before guarded check"
        );
        ensure!(
            now < active.deadline,
            "attempt deadline expired before guarded check"
        );
        ensure!(
            !active.cancel.is_cancelled(),
            "attempt cancelled before guarded check"
        );
        self.phase = WorkerPhase::CheckingUpdate;
        let guarded_opt = host.optimizer.as_guarded()?;
        let cand = match guarded_opt.prepare_update(scale, effective_lr, host.param_version) {
            Ok(c) => c,
            Err(err) => {
                let _ = self.abort_attempt(Some(key), &mut host.optimizer, false, "guard_prepare");
                return Err(err);
            }
        };
        match guard.inspect_components(cand.observations()) {
            GuardDecision::Accept => {
                let obs = cand.observations().to_vec();
                let active = self.active.as_mut().unwrap();
                active.agreed_scale = Some(scale);
                active.prepared_candidate = Some(cand);
                active.guarded_global_obs = Some((mean_loss, global_norm));
                self.phase = WorkerPhase::GuardReady;
                Ok(Ok(obs))
            }
            GuardDecision::Reject(violation) => {
                drop(cand);
                let ev =
                    self.abort_guard_rejected(Some(key), &mut host.optimizer, "guard_rejected");
                Ok(Err((violation, ev)))
            }
        }
    }

    /// Marks that `Commit` has been transmitted downstream (entering the §5 uncertainty window),
    /// returning the active SPARTA writer-grace deadline offset if a writer is parked (P0-4).
    pub(crate) fn mark_commit_decision_started(
        &mut self,
        key: AttemptKey,
    ) -> Result<Option<Duration>> {
        let active = self.active.as_mut().context("no active attempt")?;
        ensure!(active.key == key, "attempt key mismatch");
        active.commit_decision_started = true;
        Ok(self
            .writer_parked_at
            .map(|since| since.saturating_add(self.limits.writer_grace)))
    }

    /// Executes the irreversible local `AdamW::step()`, increments owner & stage versions,
    /// records `N` tokens on `control`, clears gradients, and returns
    /// `(owner_version, param_version, OwnerTerminalEvent)`.
    ///
    /// On any post-AdamW failure (P1-13), transitions to `Poisoned`, clears active state,
    /// cancels the attempt latch, and returns `Err` (caller must mark store poisoned and emit
    /// `OwnerTerminalEvent::Poisoned`).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn commit_step<T: StageModule>(
        &mut self,
        host: &mut StageHost<T, StageOptimizer>,
        owner_version: &mut u64,
        control: Option<&StageControl>,
        key: AttemptKey,
        now: Duration,
        authorize: impl FnOnce(Option<Duration>, &mut (dyn FnMut() -> Result<()> + Send)) -> Result<()>,
    ) -> Result<(u64, u64, u64, Option<(f64, f64)>, OwnerTerminalEvent)> {
        ensure!(
            matches!(self.phase, WorkerPhase::Scaled | WorkerPhase::GuardReady),
            "cannot commit from phase {:?}",
            self.phase
        );
        ensure!(
            !self.writer_grace_expired(now),
            "sparta writer grace expired before commit"
        );
        let active = self.active.as_mut().context("no active attempt")?;
        ensure!(active.key == key, "attempt key mismatch in commit_step");
        ensure!(
            host.param_version == active.pinned_param_version,
            "parameter version changed before commit"
        );
        ensure!(
            now < active.deadline,
            "attempt deadline expired before commit"
        );
        ensure!(
            !active.cancel.is_cancelled(),
            "attempt cancelled before commit"
        );
        let tokens = u64::from(active.batch) * u64::from(active.context);
        let (next_owner_ver, next_param_ver) =
            match preflight_commit_headroom(*owner_version, host.param_version, control, tokens) {
                Ok(pair) => pair,
                Err(err) => {
                    // P0-8: Counter/credit exhaustion is an unrecoverable fatal poison!
                    self.poison_active();
                    return Err(
                        err.context("owner poisoned: irreversible counter headroom exhausted")
                    );
                }
            };

        let attempt = active.key.attempt;
        let guarded_global_obs = active.guarded_global_obs.take();
        let mut staged_cand = if self.phase == WorkerPhase::GuardReady {
            let cand = active
                .prepared_candidate
                .take()
                .context("missing staged guarded candidate at commit")?;
            // P0-01: Preflight candidate layout/step/version BEFORE crossing commit authorization!
            host.optimizer
                .as_guarded()?
                .preflight_commit(&cand, host.param_version)?;
            Some(cand)
        } else {
            None
        };
        let writer_deadline = self
            .writer_parked_at
            .map(|since| since.saturating_add(self.limits.writer_grace));

        // Run caller's atomic permit & org/pin/service/generation/writer-grace authorization check
        // right before irreversible local mutation, keeping the generation mutation fence held
        // across `AdamW::step()` + `ctrl.record_step(tokens)` (P0-4)!
        let mut entered_mutation = false;
        let mut mutate = || {
            entered_mutation = true;
            if let Some(cand) = staged_cand.take() {
                host.optimizer
                    .as_guarded_mut()?
                    .commit_prepared(cand, host.param_version)
                    .context("owner poisoned during guarded AdamW commit")?;
            } else {
                host.optimizer
                    .step_scaled(host.param_version)
                    .context("owner poisoned during AdamW commit")?;
            }
            if let Some(ctrl) = control {
                ctrl.record_step(tokens)
                    .context("owner poisoned during post-AdamW credit accounting")?;
            }
            Ok(())
        };
        if let Err(err) = authorize(writer_deadline, &mut mutate) {
            if entered_mutation {
                self.poison_active();
            }
            return Err(err);
        }

        self.phase = WorkerPhase::Committing;
        *owner_version = next_owner_ver;
        host.param_version = next_param_ver;
        self.metrics.committed_steps += 1;
        let committed_steps = self.metrics.committed_steps;
        self.active = None;
        self.metrics.active_leases = 0;
        self.metrics.active_bytes = 0;
        self.phase = WorkerPhase::Idle;
        Ok((
            next_owner_ver,
            next_param_ver,
            tokens,
            guarded_global_obs,
            OwnerTerminalEvent::Committed {
                attempt,
                owner_version: next_owner_ver,
                param_version: next_param_ver,
                committed_steps,
            },
        ))
    }

    /// Cleans up a numerically rejected `/2` attempt without cancelling the live stream's
    /// transport token, revoking commit authorization only so `GuardRejected`/`AbortGuard`
    /// controls deliver reliably before the stream closes (ADR 011 P0-08).
    pub(crate) fn abort_guard_rejected(
        &mut self,
        key: Option<AttemptKey>,
        optimizer: &mut StageOptimizer,
        reason: &'static str,
    ) -> Option<OwnerTerminalEvent> {
        if self.phase == WorkerPhase::Poisoned || self.phase == WorkerPhase::Idle {
            return None;
        }
        if let (Some(expected), Some(active)) = (key, &self.active)
            && active.key != expected
        {
            return None;
        }
        if self.phase == WorkerPhase::Committing {
            return None;
        }
        let attempt = if let Some(active) = self.active.take() {
            let att = active.key.attempt;
            active.cancel.revoke_commit_only();
            self.metrics.cancellations += 1;
            drop(active);
            Some(att)
        } else {
            None
        };
        optimizer.zero_grad();
        self.metrics.active_leases = 0;
        self.metrics.active_bytes = 0;
        self.phase = WorkerPhase::Idle;
        attempt.map(|attempt| OwnerTerminalEvent::Aborted {
            attempt,
            is_ttl: false,
            reason,
        })
    }

    fn poison_active(&mut self) {
        self.phase = WorkerPhase::Poisoned;
        if let Some(a) = self.active.take() {
            a.cancel.cancel();
        }
        self.metrics.active_leases = 0;
        self.metrics.active_bytes = 0;
    }

    /// Idempotent keyed cleanup aborting a reversible attempt, firing its bidirectional
    /// cancellation token (P1-11), and releasing all storage/permits.
    pub(crate) fn abort_attempt(
        &mut self,
        key: Option<AttemptKey>,
        optimizer: &mut StageOptimizer,
        is_ttl: bool,
        reason: &'static str,
    ) -> Option<OwnerTerminalEvent> {
        if self.phase == WorkerPhase::Poisoned || self.phase == WorkerPhase::Idle {
            return None;
        }
        if let (Some(expected), Some(active)) = (key, &self.active)
            && active.key != expected
        {
            return None;
        }
        if self.phase == WorkerPhase::Committing {
            return None;
        }
        let attempt = if let Some(active) = self.active.take() {
            let att = active.key.attempt;
            active.cancel.cancel();
            if is_ttl {
                self.metrics.ttl_evictions += active.leases.len().max(1) as u64;
            } else {
                self.metrics.cancellations += 1;
            }
            drop(active);
            Some(att)
        } else {
            None
        };
        optimizer.zero_grad();
        self.metrics.active_leases = 0;
        self.metrics.active_bytes = 0;
        self.phase = WorkerPhase::Idle;
        attempt.map(|attempt| OwnerTerminalEvent::Aborted {
            attempt,
            is_ttl,
            reason,
        })
    }

    /// Reaps any expired attempt, expired lease, cancelled attempt, or expired writer grace.
    pub(crate) fn sweep(
        &mut self,
        now: Duration,
        optimizer: &mut StageOptimizer,
    ) -> Option<OwnerTerminalEvent> {
        let active = self.active.as_ref()?;
        if self.phase == WorkerPhase::Committing || self.phase == WorkerPhase::Poisoned {
            return None;
        }
        if active.cancel.is_cancelled() {
            return self.abort_attempt(None, optimizer, false, "cancelled");
        }
        let expired = now >= active.deadline || active.leases.iter().any(|l| now >= l.expires);
        if expired {
            return self.abort_attempt(None, optimizer, true, "ttl_or_deadline");
        }
        if self.writer_grace_expired(now) {
            return self.abort_attempt(None, optimizer, false, "sparta_writer_grace");
        }
        None
    }

    fn validate_collecting<T: StageModule>(
        &self,
        host: &StageHost<T, StageOptimizer>,
        key: AttemptKey,
        now: Duration,
    ) -> Result<()> {
        ensure!(
            self.phase == WorkerPhase::Collecting,
            "unexpected pipeline op in phase {:?}",
            self.phase
        );
        let active = self.active.as_ref().context("no active attempt")?;
        ensure!(active.key == key, "attempt key mismatch");
        ensure!(
            host.weights.id == active.stage_id,
            "stage host mismatch {} != {}",
            host.weights.id,
            active.stage_id
        );
        ensure!(
            host.param_version == active.pinned_param_version,
            "parameter version changed during active attempt"
        );
        ensure!(now < active.deadline, "attempt deadline expired");
        ensure!(!active.cancel.is_cancelled(), "attempt cancelled");
        Ok(())
    }
}

/// One private read-only CPU copy of a single stage inside a [`FallbackSession`].
struct FrozenCopyStage<T> {
    stage_id: StageId,
    store: nn::VarStore,
    module: T,
}

struct FallbackSlot {
    i: u16,
    expires: Duration,
    charge_bytes: u64,
    saved: Option<Vec<SavedForward>>,
    terminal_pending: bool,
}

/// Private CPU fallback workspace executing one contiguous interval `[first, end)` on frozen
/// deep copies of a Full Trainer's committed weights without touching live Full gradients,
/// AdamW moments, or GPU memory (ADR 008 §8).
///
/// Enforces the same activation memory & TTL contract (`P0-3`), bidirectional cancellation
/// & deadline sweep (`P0-2`), audited replay/retention policy (`P1-15`, `P1-17`), and
/// validated terminal loss (`P1-16`) as [`StageWorker`], plus single-stage resumable quanta (`P1-14`).
pub(crate) struct FallbackSession<T> {
    first: StageId,
    end: StageId,
    batch: u16,
    context: u32,
    micros: u16,
    offered_window: u16,
    window: u16,
    slot_bytes: u64,
    limits: WorkerLimits,
    max_replica_bytes: u64,
    deadline: Duration,
    cancel: AttemptCancel,
    stages: Vec<FrozenCopyStage<T>>,
    retained_bounds: Vec<Option<u64>>,
    source_owner_version: u64,
    source_stage_versions: Vec<(StageId, u64)>,
    slots: Vec<FallbackSlot>,
    active_bytes: u64,
    copied_bytes: u64,
    total_params: u64,
    /// Optional in-progress stage-by-stage forward cursor (P1-14).
    fwd_cursor: Option<FallbackForwardCursor>,
    /// Optional in-progress stage-by-stage backward cursor (P1-14).
    bwd_cursor: Option<FallbackBackwardCursor>,
    /// Optional in-progress stage-by-stage gradient summary cursor (P1-14).
    summary_cursor: Option<FallbackSummaryCursor>,
}

struct FallbackSummaryCursor {
    next_stage_idx: usize,
    acc: Summary,
}

struct FallbackForwardCursor {
    i: u16,
    stage_idx: usize,
    cur_input: Option<OwnedStageInput>,
    targets_u32: Vec<u32>,
    saved: Vec<SavedForward>,
}

struct FallbackBackwardCursor {
    i: u16,
    /// Next stage index to backward (counts down from `stages.len() - 1` to `0`).
    next_stage_idx: usize,
    saved: Vec<SavedForward>,
    cur_grad: Option<Vec<f32>>,
    /// Set for terminal intervals to preserve `(loss_sum, valid_tokens)` through reverse stages.
    terminal_loss: Option<(f32, u64)>,
}

/// Result of advancing a single-stage fallback quantum (P1-14).
pub(crate) enum FallbackStepProgress<O> {
    /// One stage executed; caller should yield to owner main queue and issue another quantum.
    Pending,
    /// Full interval finished with output `O`.
    Done(O),
}

impl<T: StageModule> FallbackSession<T> {
    /// Deep-copies committed parameters for `[first, end)` from `hosts` onto private CPU
    /// `VarStore`s using bounded `<= 16,384`-element slices, verifying finiteness, replica byte
    /// budget, and activation window/TTL budget (P0-2, P0-3).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn snapshot_from_hosts<M: ModelSpec<Stage = T>, O>(
        model: &M,
        pipeline: &Pipeline,
        tokens: &TokenSpec,
        hosts: &[StageHost<T, O>],
        first: StageId,
        end: StageId,
        batch: u16,
        context: u32,
        micros: u16,
        offered_window: u16,
        limits: WorkerLimits,
        max_replica_bytes: u64,
        now: Duration,
        deadline: Duration,
        cancel: AttemptCancel,
    ) -> Result<Self> {
        ensure!(
            first < end && end <= pipeline.stage_count(),
            "invalid fallback interval [{first}, {end})"
        );
        ensure!(now < deadline, "fallback deadline already expired");
        ensure!(!cancel.is_cancelled(), "fallback already cancelled");
        ensure!(
            micros >= 1 && batch >= micros && batch.is_multiple_of(micros),
            "invalid fallback microbatch split {micros} for batch {batch}"
        );

        let mut total_params = 0u64;
        for k in first..end {
            let host = hosts
                .iter()
                .find(|h| h.weights.id == k)
                .with_context(|| format!("missing stage {k} on full trainer"))?;
            total_params = total_params
                .checked_add(host.sparta.total_elems() as u64)
                .context("fallback param count overflow")?;
        }
        // ADR 008 §8: charge 8 * sum(P_k) (masters + grads) + 256 KiB copy slice allowance.
        let required_bytes = total_params
            .checked_mul(8)
            .and_then(|v| v.checked_add(256 * 1024))
            .context("fallback replica byte budget overflow")?;
        ensure!(
            required_bytes <= max_replica_bytes,
            "too_large: fallback interval [{first}, {end}) requires {required_bytes} B > cap {max_replica_bytes} B"
        );

        let rows = batch / micros;
        let mut stages = Vec::with_capacity(usize::from(end - first));
        let mut retained_bounds = Vec::with_capacity(usize::from(end - first));
        let mut source_stage_versions = Vec::with_capacity(usize::from(end - first));
        let mut slice_buf = vec![0.0f32; FALLBACK_COPY_SLICE_ELEMS];
        let mut copied_bytes = 0u64;

        for k in first..end {
            let host = hosts
                .iter()
                .find(|h| h.weights.id == k)
                .with_context(|| format!("missing stage {k} on full trainer"))?;
            source_stage_versions.push((k, host.param_version));
            let desc = pipeline.stage(k)?.clone();
            let ctx = Arc::new(StageContext {
                descriptor: desc.clone(),
                stage_count: pipeline.stage_count(),
                tokens: tokens.clone(),
                device: Device::Cpu,
                pipeline_digest: pipeline.digest(),
            });
            let store = nn::VarStore::new(Device::Cpu);
            let module = model.build_stage(&store.root(), ctx)?;
            desc.validate_store(&store, Device::Cpu)?;
            retained_bounds.push(module.retained_forward_bound(rows, context));

            // Deep-copy committed parameters in canonical sorted order via bounded slices.
            let dst_sparta = Sparta::new(&store, 0)?;
            let total = host.sparta.total_elems();
            ensure!(
                dst_sparta.total_elems() == total,
                "fallback replica element count mismatch on stage {k}"
            );
            let mut vars: Vec<(String, Tensor)> = store.variables().into_iter().collect();
            vars.sort_by(|a, b| a.0.cmp(&b.0));

            let mut global_offset = 0usize;
            {
                let _ng = tch::no_grad_guard();
                for (_name, var) in &mut vars {
                    let flat = var.view([-1]);
                    let len = var.numel();
                    let mut local_off = 0usize;
                    while local_off < len {
                        let take = (len - local_off).min(FALLBACK_COPY_SLICE_ELEMS);
                        host.sparta.read_canonical_slice(
                            global_offset + local_off,
                            &mut slice_buf[..take],
                        )?;
                        ensure!(
                            slice_buf[..take].iter().all(|v| v.is_finite()),
                            "non-finite master weight copied into fallback stage {k}"
                        );
                        let src_t = Tensor::f_from_slice(&slice_buf[..take])?;
                        let mut dst_slice = flat.narrow(0, local_off as i64, take as i64);
                        dst_slice.copy_(&src_t);
                        local_off += take;
                    }
                    global_offset += len;
                }
            }
            copied_bytes = copied_bytes.saturating_add((total as u64) * 4);
            stages.push(FrozenCopyStage {
                stage_id: k,
                store,
                module,
            });
        }

        // ADR 008 §7–§8 (P0-3): compute exact interval activation cost A(J) and negotiate window!
        let slot_bytes =
            slot_activation_bytes(pipeline, first, end, rows, context, &retained_bounds)?;
        let by_bytes = limits.max_activation_bytes / slot_bytes;
        let window = micros
            .min(offered_window)
            .min(limits.max_inflight_microbatches)
            .min(limits.max_active_leases)
            .min(MAX_WINDOW)
            .min(u16::try_from(by_bytes).unwrap_or(u16::MAX));
        ensure!(
            window >= 1,
            "too_large: fallback slot ({slot_bytes} B) exceeds activation budget ({} B)",
            limits.max_activation_bytes
        );

        Ok(Self {
            first,
            end,
            batch,
            context,
            micros,
            offered_window,
            window,
            slot_bytes,
            limits,
            max_replica_bytes,
            deadline,
            cancel,
            stages,
            retained_bounds,
            source_owner_version: 0,
            source_stage_versions,
            slots: Vec::with_capacity(usize::from(window)),
            active_bytes: 0,
            copied_bytes,
            total_params,
            fwd_cursor: None,
            bwd_cursor: None,
            summary_cursor: None,
        })
    }

    /// Stamps the owner-level version captured when `snapshot_from_hosts` ran so extension can
    /// detect intervening Full training or SPARTA updates and re-snapshot consistently.
    pub(crate) fn set_source_owner_version(&mut self, owner_version: u64) {
        self.source_owner_version = owner_version;
    }

    /// Extends this active fallback session in-place by one additional stage `[first, end)` ->
    /// `[first, end + 1)` without re-charging `FallbackAdmission` or firing cancellation.
    ///
    /// If any previously copied stage version or `owner_version` changed during intervening
    /// network waits (e.g. a local Full step or SPARTA apply), atomically re-snapshots the
    /// complete `[first, end + 1)` interval so all copied stages come from one consistent version!
    pub(crate) fn extend_one_stage<M: ModelSpec<Stage = T>, O>(
        &mut self,
        model: &M,
        pipeline: &Pipeline,
        tokens: &TokenSpec,
        hosts: &[StageHost<T, O>],
        owner_version: u64,
        now: Duration,
    ) -> Result<(StageId, u16, u64)> {
        ensure!(
            self.slots.is_empty()
                && self.fwd_cursor.is_none()
                && self.bwd_cursor.is_none()
                && self.summary_cursor.is_none(),
            "cannot extend fallback interval after data phase started"
        );
        ensure!(
            !self.is_expired_or_cancelled(now),
            "fallback session expired or cancelled during extension"
        );
        let k = self.end;
        ensure!(
            k < pipeline.stage_count(),
            "fallback interval already reaches final stage"
        );

        let versions_consistent = owner_version == self.source_owner_version
            && self.source_stage_versions.iter().all(|&(sk, prev_pv)| {
                hosts
                    .iter()
                    .find(|h| h.weights.id == sk)
                    .is_some_and(|h| h.param_version == prev_pv)
            });
        if !versions_consistent {
            let mut fresh = Self::snapshot_from_hosts(
                model,
                pipeline,
                tokens,
                hosts,
                self.first,
                k + 1,
                self.batch,
                self.context,
                self.micros,
                self.offered_window,
                self.limits,
                self.max_replica_bytes,
                now,
                self.deadline,
                self.cancel.clone(),
            )?;
            fresh.set_source_owner_version(owner_version);
            let out = (fresh.end, fresh.window, fresh.copied_bytes);
            *self = fresh;
            return Ok(out);
        }

        let host = hosts
            .iter()
            .find(|h| h.weights.id == k)
            .with_context(|| format!("missing stage {k} on full trainer"))?;
        let new_total_params = self
            .total_params
            .checked_add(host.sparta.total_elems() as u64)
            .context("fallback param count overflow")?;
        let required_bytes = new_total_params
            .checked_mul(8)
            .and_then(|v| v.checked_add(256 * 1024))
            .context("fallback replica byte budget overflow")?;
        ensure!(
            required_bytes <= self.max_replica_bytes,
            "too_large: fallback interval [{}, {}) requires {required_bytes} B > cap {} B",
            self.first,
            k + 1,
            self.max_replica_bytes
        );

        let rows = self.batch / self.micros;
        let desc = pipeline.stage(k)?.clone();
        let ctx = Arc::new(StageContext {
            descriptor: desc.clone(),
            stage_count: pipeline.stage_count(),
            tokens: tokens.clone(),
            device: Device::Cpu,
            pipeline_digest: pipeline.digest(),
        });
        let store = nn::VarStore::new(Device::Cpu);
        let module = model.build_stage(&store.root(), ctx)?;
        desc.validate_store(&store, Device::Cpu)?;
        let new_bound = module.retained_forward_bound(rows, self.context);

        let mut candidate_bounds = self.retained_bounds.clone();
        candidate_bounds.push(new_bound);
        let new_slot_bytes = slot_activation_bytes(
            pipeline,
            self.first,
            k + 1,
            rows,
            self.context,
            &candidate_bounds,
        )?;
        let by_bytes = self.limits.max_activation_bytes / new_slot_bytes;
        let new_window = self
            .micros
            .min(self.offered_window)
            .min(self.limits.max_inflight_microbatches)
            .min(self.limits.max_active_leases)
            .min(MAX_WINDOW)
            .min(u16::try_from(by_bytes).unwrap_or(u16::MAX));
        ensure!(
            new_window >= 1,
            "too_large: extended fallback slot ({new_slot_bytes} B) exceeds activation budget ({} B)",
            self.limits.max_activation_bytes
        );

        let dst_sparta = Sparta::new(&store, 0)?;
        let total = host.sparta.total_elems();
        ensure!(
            dst_sparta.total_elems() == total,
            "fallback replica element count mismatch on stage {k}"
        );
        let mut vars: Vec<(String, Tensor)> = store.variables().into_iter().collect();
        vars.sort_by(|a, b| a.0.cmp(&b.0));
        let mut slice_buf = vec![0.0f32; FALLBACK_COPY_SLICE_ELEMS];
        let mut global_offset = 0usize;
        {
            let _ng = tch::no_grad_guard();
            for (_name, var) in &mut vars {
                let flat = var.view([-1]);
                let len = var.numel();
                let mut local_off = 0usize;
                while local_off < len {
                    let take = (len - local_off).min(FALLBACK_COPY_SLICE_ELEMS);
                    host.sparta
                        .read_canonical_slice(global_offset + local_off, &mut slice_buf[..take])?;
                    ensure!(
                        slice_buf[..take].iter().all(|v| v.is_finite()),
                        "non-finite master weight copied into fallback stage {k}"
                    );
                    let src_t = Tensor::f_from_slice(&slice_buf[..take])?;
                    let mut dst_slice = flat.narrow(0, local_off as i64, take as i64);
                    dst_slice.copy_(&src_t);
                    local_off += take;
                }
                global_offset += len;
            }
        }
        self.copied_bytes = self.copied_bytes.saturating_add((total as u64) * 4);
        self.total_params = new_total_params;
        self.end = k + 1;
        self.window = new_window;
        self.slot_bytes = new_slot_bytes;
        self.retained_bounds = candidate_bounds;
        self.source_stage_versions.push((k, host.param_version));
        self.stages.push(FrozenCopyStage {
            stage_id: k,
            store,
            module,
        });
        Ok((self.end, self.window, self.copied_bytes))
    }

    /// Verifies that this fallback session is still live, uncancelled, and has zero pending slots
    /// or active cursors before allowing normal completion cleanup (`FinishFallback`).
    pub(crate) fn verify_ready_to_finish(&self, now: Duration) -> Result<()> {
        ensure!(
            !self.is_expired_or_cancelled(now),
            "fallback session expired or cancelled before finish"
        );
        ensure!(
            self.slots.is_empty()
                && self.fwd_cursor.is_none()
                && self.bwd_cursor.is_none()
                && self.summary_cursor.is_none(),
            "fallback session still has active slots or cursors at finish"
        );
        Ok(())
    }

    /// Rechecks that the session and slot `i` have NOT expired or been cancelled after native
    /// CPU execution (P0-3, P1-26), returning the exact absolute slot expiry offset if still held.
    pub(crate) fn verify_post_native_slot(
        &self,
        i: u16,
        now_after: Duration,
    ) -> Result<Option<Duration>> {
        ensure!(
            !self.is_expired_or_cancelled(now_after),
            "fallback session expired or cancelled during native execution"
        );
        if let Some(slot) = self.slots.iter().find(|s| s.i == i) {
            ensure!(
                now_after < slot.expires,
                "fallback activation slot expired during native execution on item {i}"
            );
            return Ok(Some(slot.expires));
        }
        Ok(None)
    }

    /// Negotiated activation-budgeted window `W` for this fallback interval.
    pub(crate) const fn window(&self) -> u16 {
        self.window
    }

    /// Bytes copied during construction (for diagnostics).
    pub(crate) const fn copied_bytes(&self) -> u64 {
        self.copied_bytes
    }

    /// Active charged fallback activation slots (for leak assertions).
    #[allow(dead_code)]
    pub(crate) fn active_slots(&self) -> usize {
        self.slots.len()
    }

    /// Earliest expiry deadline across the session deadline and all active fallback slots.
    pub(crate) fn next_expiry(&self) -> Duration {
        let mut earliest = self.deadline;
        for s in &self.slots {
            earliest = earliest.min(s.expires);
        }
        earliest
    }

    /// Returns `true` if this fallback session has expired or been cancelled (P0-2).
    pub(crate) fn is_expired_or_cancelled(&self, now: Duration) -> bool {
        self.cancel.is_cancelled()
            || now >= self.deadline
            || self.slots.iter().any(|s| now >= s.expires)
    }

    /// Fires the bidirectional cancellation token when the owner sweeps or drops this session.
    pub(crate) fn first_stage(&self) -> StageId {
        self.first
    }

    pub(crate) fn cancel_now(&self) {
        self.cancel.cancel();
    }

    /// Pre-reserves a fallback activation slot BEFORE tensor ingress (P0-3).
    pub(crate) fn reserve_slot(&mut self, i: u16, now: Duration) -> Result<()> {
        ensure!(
            !self.is_expired_or_cancelled(now),
            "fallback session expired or cancelled"
        );
        ensure!(i < self.micros, "fallback slot index {i} out of range");
        ensure!(
            !self.slots.iter().any(|s| s.i == i),
            "duplicate fallback slot reservation {i}"
        );
        ensure!(
            self.slots.len() < usize::from(self.window)
                && self.slots.len() < usize::from(self.limits.max_active_leases),
            "fallback activation window saturated"
        );
        let next_bytes = self
            .active_bytes
            .checked_add(self.slot_bytes)
            .context("fallback active bytes overflow")?;
        ensure!(
            next_bytes <= self.limits.max_activation_bytes,
            "fallback activation byte budget exceeded"
        );
        let expires = self.deadline.min(now.saturating_add(self.limits.lease_ttl));
        self.slots.push(FallbackSlot {
            i,
            expires,
            charge_bytes: self.slot_bytes,
            saved: None,
            terminal_pending: false,
        });
        self.active_bytes = next_bytes;
        Ok(())
    }

    /// Releases a `terminal_pending` fallback slot after the terminal `BackwardResp` is sent/dropped.
    pub(crate) fn release_slot(&mut self, i: u16) {
        if let Some(pos) = self
            .slots
            .iter()
            .position(|s| s.i == i && s.terminal_pending)
        {
            let slot = self.slots.remove(pos);
            self.active_bytes = self.active_bytes.saturating_sub(slot.charge_bytes);
        }
    }

    /// Initializes a single-stage-per-quantum forward cursor for microbatch `i` (P1-14).
    pub(crate) fn start_forward_cursor(
        &mut self,
        i: u16,
        input: OwnedStageInput,
        targets_u32: Vec<u32>,
        now: Duration,
    ) -> Result<()> {
        ensure!(
            !self.is_expired_or_cancelled(now),
            "fallback session expired or cancelled"
        );
        ensure!(
            self.fwd_cursor.is_none() && self.bwd_cursor.is_none(),
            "fallback cursor already active"
        );
        ensure!(
            i < self.micros,
            "fallback microbatch index {i} out of range"
        );
        if !self.slots.iter().any(|s| s.i == i) {
            self.reserve_slot(i, now)?;
        }
        self.fwd_cursor = Some(FallbackForwardCursor {
            i,
            stage_idx: 0,
            cur_input: Some(input),
            targets_u32,
            saved: Vec::with_capacity(self.stages.len()),
        });
        Ok(())
    }

    /// Advances the active forward cursor by **at most ONE stage** (or one reverse stage for a
    /// terminal suffix), enforcing the §8 single-stage owner quantum guarantee (P1-14) AND
    /// unified replay/retained policy (`P1-15`, `P1-17`), returning the exact absolute slot expiry
    /// on completion (`P0-3`).
    pub(crate) fn step_forward_quantum(
        &mut self,
        now: Duration,
        now_after: impl FnOnce() -> Duration,
    ) -> Result<FallbackStepProgress<(FallbackForwardOut, Option<Duration>)>> {
        ensure!(
            !self.is_expired_or_cancelled(now),
            "fallback session expired or cancelled"
        );
        // If a terminal suffix transitioned into reverse stages, step one reverse stage!
        if self.bwd_cursor.is_some() {
            return match self.step_backward_quantum(now, now_after)? {
                FallbackStepProgress::Pending => Ok(FallbackStepProgress::Pending),
                FallbackStepProgress::Done((
                    cut_grad,
                    Some((loss_sum, valid_tokens)),
                    slot_exp,
                )) => Ok(FallbackStepProgress::Done((
                    FallbackForwardOut::Terminal {
                        loss_sum,
                        valid_tokens,
                        cut_grad,
                    },
                    slot_exp,
                ))),
                FallbackStepProgress::Done((_, None, _)) => {
                    bail!("unexpected non-terminal backward cursor during terminal forward")
                }
            };
        }

        let mut cur = self
            .fwd_cursor
            .take()
            .context("no active fallback forward cursor")?;
        let idx = cur.stage_idx;
        let st = &self.stages[idx];
        let rows = self.batch / self.micros;
        let inp = cur.cur_input.take().context("missing cursor input")?;
        let stage_in = inp.to_stage_input(Device::Cpu)?;
        let out = st.module.forward_stage(stage_in)?;
        let is_last_in_interval = idx + 1 == self.stages.len();

        if is_last_in_interval && st.module.is_last() {
            // Terminal stage: execute validated chunked CE loss + VJP in this quantum (P1-16)!
            let (loss_sum, valid_tokens, grad_opt) = run_validated_terminal_loss(
                &st.module,
                out,
                &cur.targets_u32,
                rows,
                self.context,
                self.batch,
                Device::Cpu,
            )?;
            let cut_grad = match grad_opt {
                Some(g) => Some(extract_finite_f32(&g)?),
                None => None,
            };
            let done_at = now_after();
            ensure!(
                !self.is_expired_or_cancelled(done_at),
                "fallback session or slot expired during native terminal loss"
            );
            if let Some(slot) = self.slots.iter_mut().find(|s| s.i == cur.i) {
                slot.terminal_pending = true;
            }
            if cur.saved.is_empty() {
                let slot_exp = self.verify_post_native_slot(cur.i, done_at)?;
                return Ok(FallbackStepProgress::Done((
                    FallbackForwardOut::Terminal {
                        loss_sum,
                        valid_tokens,
                        cut_grad,
                    },
                    slot_exp,
                )));
            }
            // Transition into stage-by-stage reverse VJP over preceding stages in `[first, S-1)`!
            self.bwd_cursor = Some(FallbackBackwardCursor {
                i: cur.i,
                next_stage_idx: cur.saved.len() - 1,
                saved: cur.saved,
                cur_grad: cut_grad,
                terminal_loss: Some((loss_sum, valid_tokens)),
            });
            return Ok(FallbackStepProgress::Pending);
        }

        let hidden = extract_finite_f32(out.hidden_ref())?;
        let hash = hash_f32_slice(&hidden);
        let retained = st
            .module
            .retained_forward_bound(rows, self.context)
            .is_some();
        let saved_entry = if retained {
            SavedForward::Retained(out)
        } else {
            drop(out);
            SavedForward::Replay {
                input: inp,
                hidden_hash: hash,
            }
        };
        cur.saved.push(saved_entry);
        let done_at = now_after();
        ensure!(
            !self.is_expired_or_cancelled(done_at),
            "fallback session or slot expired during native forward"
        );

        if is_last_in_interval {
            if let Some(slot) = self.slots.iter_mut().find(|s| s.i == cur.i) {
                slot.saved = Some(cur.saved);
            }
            let slot_exp = self.verify_post_native_slot(cur.i, done_at)?;
            return Ok(FallbackStepProgress::Done((
                FallbackForwardOut::Hidden(hidden),
                slot_exp,
            )));
        }

        let width = match st.module.context().descriptor.output {
            ActivationSpec::HiddenF32 { width } => width,
            ActivationSpec::TokensI64 => bail!("invalid token output"),
        };
        cur.stage_idx += 1;
        cur.cur_input = Some(OwnedStageInput::Hidden {
            values: hidden,
            rows,
            time: self.context,
            width,
        });
        self.fwd_cursor = Some(cur);
        Ok(FallbackStepProgress::Pending)
    }

    /// Initializes a single-stage-per-quantum backward cursor for non-terminal item `i` (P1-14).
    pub(crate) fn start_backward_cursor(
        &mut self,
        i: u16,
        grad_values: Vec<f32>,
        now: Duration,
    ) -> Result<()> {
        ensure!(
            !self.is_expired_or_cancelled(now),
            "fallback session expired or cancelled"
        );
        ensure!(
            self.fwd_cursor.is_none() && self.bwd_cursor.is_none(),
            "fallback cursor already active"
        );
        let pos = self
            .slots
            .iter()
            .position(|s| s.i == i && s.saved.is_some())
            .with_context(|| format!("missing fallback saved slot for item {i}"))?;
        ensure!(
            now < self.slots[pos].expires,
            "fallback slot expired before backward item {i}"
        );
        let saved = self.slots[pos].saved.take().unwrap();
        ensure!(!saved.is_empty(), "empty fallback saved stage vector");
        self.bwd_cursor = Some(FallbackBackwardCursor {
            i,
            next_stage_idx: saved.len() - 1,
            saved,
            cur_grad: Some(grad_values),
            terminal_loss: None,
        });
        Ok(())
    }

    /// Advances the active backward cursor by **at most ONE stage** (P1-14, P1-15, P1-17).
    #[allow(clippy::type_complexity)]
    pub(crate) fn step_backward_quantum(
        &mut self,
        now: Duration,
        now_after: impl FnOnce() -> Duration,
    ) -> Result<FallbackStepProgress<(Option<Vec<f32>>, Option<(f32, u64)>, Option<Duration>)>>
    {
        ensure!(
            !self.is_expired_or_cancelled(now),
            "fallback session expired or cancelled"
        );
        let mut cur = self
            .bwd_cursor
            .take()
            .context("no active fallback backward cursor")?;
        let idx = cur.next_stage_idx;
        let st = &self.stages[idx];
        let saved_entry = cur.saved.pop().context("missing saved stage entry")?;
        let out = match saved_entry {
            SavedForward::Retained(o) => o,
            SavedForward::Replay { input, hidden_hash } => {
                let stage_in = input.to_stage_input(Device::Cpu)?;
                let replayed = st.module.forward_stage(stage_in)?;
                let actual_host = extract_finite_f32(replayed.hidden_ref())?;
                ensure!(
                    hash_f32_slice(&actual_host) == hidden_hash,
                    "fallback replay hidden hash mismatch on stage {}",
                    st.stage_id
                );
                replayed
            }
            SavedForward::Reserved | SavedForward::TerminalPending => {
                bail!("corrupt fallback saved state")
            }
        };
        let out_shape = out.shape();
        let g_vals = cur
            .cur_grad
            .take()
            .context("missing fallback upstream gradient")?;
        let g_tensor = Tensor::f_from_slice(&g_vals)?.f_view(out_shape.as_slice())?;
        let prev = st.module.backward_from_grad(out, g_tensor)?;
        let prev_host = match prev {
            Some(g) => Some(extract_finite_f32(&g)?),
            None => None,
        };
        // P0-3: Validate post-native expiry & cancellation BEFORE removing a stage-0 slot!
        let done_at = now_after();
        ensure!(
            !self.is_expired_or_cancelled(done_at),
            "fallback session or activation slot expired during native backward"
        );
        if idx == 0 {
            let mut held_expires = None;
            if let Some(pos) = self.slots.iter().position(|s| s.i == cur.i) {
                let exp = self.slots[pos].expires;
                ensure!(
                    done_at < exp,
                    "fallback activation slot expired during native backward on item {}",
                    cur.i
                );
                if prev_host.is_some() {
                    self.slots[pos].terminal_pending = true;
                    held_expires = Some(exp);
                } else {
                    let slot = self.slots.remove(pos);
                    self.active_bytes = self.active_bytes.saturating_sub(slot.charge_bytes);
                }
            }
            return Ok(FallbackStepProgress::Done((
                prev_host,
                cur.terminal_loss,
                held_expires,
            )));
        }
        cur.next_stage_idx = idx - 1;
        cur.cur_grad = prev_host;
        self.bwd_cursor = Some(cur);
        Ok(FallbackStepProgress::Pending)
    }

    /// Convenience helper running all stages of `forward` to completion (used by DST).
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn forward_item(
        &mut self,
        i: u16,
        input: OwnedStageInput,
        targets_u32: &[u32],
        now: Duration,
        now_after: impl Fn() -> Duration,
    ) -> Result<(FallbackForwardOut, Option<Duration>)> {
        self.start_forward_cursor(i, input, targets_u32.to_vec(), now)?;
        loop {
            match self.step_forward_quantum(now, &now_after)? {
                FallbackStepProgress::Pending => {}
                FallbackStepProgress::Done(out) => return Ok(out),
            }
        }
    }

    /// Convenience helper running all stages of `backward` to completion (used by DST).
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn backward_item(
        &mut self,
        i: u16,
        grad_values: &[f32],
        now: Duration,
        now_after: impl Fn() -> Duration,
    ) -> Result<(Option<Vec<f32>>, Option<Duration>)> {
        self.start_backward_cursor(i, grad_values.to_vec(), now)?;
        loop {
            match self.step_backward_quantum(now, &now_after)? {
                FallbackStepProgress::Pending => {}
                FallbackStepProgress::Done((out, _, slot_exp)) => return Ok((out, slot_exp)),
            }
        }
    }

    /// Initializes a one-stage-per-quantum gradient summary cursor (P1-14).
    pub(crate) fn start_summary_cursor(&mut self, now: Duration) -> Result<()> {
        ensure!(
            !self.is_expired_or_cancelled(now),
            "fallback session expired or cancelled"
        );
        ensure!(
            self.slots.is_empty(),
            "fallback cannot inspect summary while {} activation slots remain active",
            self.slots.len()
        );
        ensure!(
            self.fwd_cursor.is_none() && self.bwd_cursor.is_none() && self.summary_cursor.is_none(),
            "fallback cursor already active"
        );
        self.summary_cursor = Some(FallbackSummaryCursor {
            next_stage_idx: 0,
            acc: Summary::empty(self.first),
        });
        Ok(())
    }

    /// Advances the gradient summary cursor by **at most ONE stage** (P1-14).
    pub(crate) fn step_summary_quantum(
        &mut self,
        now: Duration,
    ) -> Result<FallbackStepProgress<Summary>> {
        ensure!(
            !self.is_expired_or_cancelled(now),
            "fallback session expired or cancelled"
        );
        let mut cur = self
            .summary_cursor
            .take()
            .context("no active fallback summary cursor")?;
        let st = &self.stages[cur.next_stage_idx];
        let expected_params = st.module.context().descriptor.parameters.len();
        let vars = st.store.trainable_variables();
        let s = inspect_vars_grad_summary(st.stage_id, &vars, expected_params, Device::Cpu)?;
        cur.acc = cur.acc.combine(&s)?;
        cur.next_stage_idx += 1;
        if cur.next_stage_idx >= self.stages.len() {
            ensure!(
                cur.acc.first == self.first && cur.acc.end == self.end,
                "fallback summary interval mismatch"
            );
            return Ok(FallbackStepProgress::Done(cur.acc));
        }
        self.summary_cursor = Some(cur);
        Ok(FallbackStepProgress::Pending)
    }

    /// Computes the combined gradient [`Summary`] over all copied stages `[first, end)`
    /// in ascending stage order without mutating any live Full weights (DST convenience).
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn inspect_summary(&mut self, now: Duration) -> Result<Summary> {
        self.start_summary_cursor(now)?;
        loop {
            match self.step_summary_quantum(now)? {
                FallbackStepProgress::Pending => {}
                FallbackStepProgress::Done(summary) => return Ok(summary),
            }
        }
    }
}

/// Output of [`FallbackSession`] forward pass.
pub(crate) enum FallbackForwardOut {
    /// Non-terminal interval produced hidden cut for downstream stage `end`.
    Hidden(Vec<f32>),
    /// Terminal interval `[first, S)` already ran chunked CE loss and reverse VJP.
    Terminal {
        /// Unscaled microbatch loss sum.
        loss_sum: f32,
        /// Valid tokens (`b * T`).
        valid_tokens: u64,
        /// Cut gradient for stage `first - 1` (`None` if `first == 0`).
        cut_grad: Option<Vec<f32>>,
    },
}

/// Anti-starvation admission controller for Full Trainer fallback (ADR 008 §8):
/// - 1 initial token, refills +1 per 8 successful local Full steps (capacity 1).
/// - Signed time balance: +1 us per 9 us of local Full step time (capped above by latest step
///   duration), debited by actual fallback owner time (including copy, forward/VJP, cleanup).
/// - Mixed-mode idle drain replaces both counters with 1 token/second once local Full work ends.
#[derive(Clone, Debug)]
pub(crate) struct FallbackAdmission {
    tokens: u8,
    steps_since_refill: u64,
    time_balance_us: i64,
    first_admitted: bool,
    idle_drain_mode: bool,
    last_idle_refill: Option<Duration>,
    pub calls_admitted: u64,
    pub calls_refused: u64,
    pub total_fallback_ms: u64,
}

impl Default for FallbackAdmission {
    fn default() -> Self {
        Self {
            tokens: 1,
            steps_since_refill: 0,
            time_balance_us: 0,
            first_admitted: false,
            idle_drain_mode: false,
            last_idle_refill: None,
            calls_admitted: 0,
            calls_refused: 0,
            total_fallback_ms: 0,
        }
    }
}

impl FallbackAdmission {
    /// Credits local Full Trainer step time (`+1us` per `9us`, capped at `step_us`, plus 1-in-8 token).
    pub(crate) fn record_local_step(&mut self, step_duration: Duration) {
        self.steps_since_refill = self.steps_since_refill.saturating_add(1);
        if self.steps_since_refill >= 8 {
            self.steps_since_refill = 0;
            self.tokens = 1;
        }
        let step_us = i64::try_from(step_duration.as_micros()).unwrap_or(i64::MAX / 4);
        let earn = (step_us / 9).max(i64::from(step_us > 0));
        self.time_balance_us = self
            .time_balance_us
            .saturating_add(earn)
            .min(step_us.max(1));
    }

    /// Switches into mixed-supervisor idle drain mode (1 token/sec once local Full steps finish).
    pub(crate) fn enable_idle_drain(&mut self, now: Duration) {
        self.idle_drain_mode = true;
        self.tokens = 1;
        self.last_idle_refill = Some(now);
    }

    /// Attempts to admit one new fallback attempt; returns `false` if starved/over-budget.
    pub(crate) fn try_admit(&mut self, now: Duration) -> bool {
        if self.idle_drain_mode {
            if let Some(prev) = self.last_idle_refill
                && now.saturating_sub(prev) >= Duration::from_secs(1)
            {
                self.tokens = 1;
                self.last_idle_refill = Some(now);
            }
            if self.tokens == 0 {
                self.calls_refused += 1;
                return false;
            }
            self.tokens = 0;
            self.last_idle_refill = Some(now);
            self.calls_admitted += 1;
            return true;
        }
        if self.tokens == 0 || (self.first_admitted && self.time_balance_us <= 0) {
            self.calls_refused += 1;
            return false;
        }
        self.tokens = 0;
        self.first_admitted = true;
        self.calls_admitted += 1;
        true
    }

    /// Debits actual owner time spent servicing a fallback quantum.
    pub(crate) fn debit_owner_time(&mut self, elapsed: Duration) {
        let ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX / 4);
        let us = i64::try_from(elapsed.as_micros()).unwrap_or(i64::MAX / 4);
        self.total_fallback_ms = self.total_fallback_ms.saturating_add(ms);
        if !self.idle_drain_mode {
            self.time_balance_us = self.time_balance_us.saturating_sub(us);
        }
    }
}

/// Copies a device FP32 tensor into a contiguous host `Vec<f32>`, checking every value is finite.
pub(crate) fn extract_finite_f32(t: &Tensor) -> Result<Vec<f32>> {
    ensure!(t.defined(), "undefined tensor");
    let cpu = t
        .detach()
        .f_to_kind(Kind::Float)?
        .f_to_device(Device::Cpu)?
        .contiguous();
    let n = cpu.numel();
    let mut out = vec![0.0f32; n];
    cpu.f_copy_data(&mut out, n)?;
    ensure!(
        out.iter().all(|v| v.is_finite()),
        "non-finite scalar in cut tensor"
    );
    Ok(out)
}

/// Bitwise BLAKE3 hash of a contiguous FP32 slice for replay verification.
pub(crate) fn hash_f32_slice(values: &[f32]) -> Digest {
    *blake3::hash(bytemuck::cast_slice(values)).as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attempt_cancel_commit_permit_linearizes_atomically() {
        // Path 1: Pending -> Committing wins; subsequent cancel() cannot abort issued mutation.
        let c1 = AttemptCancel::new();
        assert!(c1.ensure_pending().is_ok());
        assert!(c1.try_issue_commit_permit().is_ok());
        assert!(c1.is_committing());
        assert!(c1.try_issue_commit_permit().is_err(), "permit is one-shot");
        c1.cancel();
        assert!(
            !c1.is_cancelled(),
            "cancel() after Committing must not mark issued mutation cancelled"
        );
        assert!(c1.is_committing());

        // Path 2: Pending -> Aborted wins; subsequent commit permit MUST fail closed!
        let c2 = AttemptCancel::new();
        c2.cancel();
        assert!(c2.is_cancelled());
        assert!(c2.ensure_pending().is_err());
        assert!(c2.try_issue_commit_permit().is_err());
        assert!(!c2.is_committing());

        // Path 3: Parent CancellationToken already cancelled prevents commit permit!
        let parent = CancellationToken::new();
        let c3 = AttemptCancel::child_of(&parent);
        parent.cancel();
        assert!(c3.is_cancelled());
        assert!(c3.try_issue_commit_permit().is_err());
    }
}
