//! Transport-agnostic `agora/pipeline/1` RPC driver (`drive_attempt`) and edge
//! server (`serve_edge`) running identically over real Iroh QUIC and virtual-time DST.
//!
//! Enforces:
//! - One bidirectional stream per adjacent network edge per optimizer attempt.
//! - Pre-admitted 8 KiB `PipelineTx` + `PipelineRx` scratch slots (`try_reserve_pipeline_pair`),
//!   serializing control frames and raw FP32 tensor chunks directly into reserved scratch (P1-30, P1-31).
//! - Raw FP32 1,024-element chunked streaming with per-tensor BLAKE3 trailers and
//!   single-pass streaming `PipelineSentinel` gating strictly BEFORE any owner call.
//! - Zero reentrant mutex locks across external callbacks (P0-9).
//! - SPARTA starvation protection (`has_sparta_pressure()` check + process-shared `PipelinePacer`).
//! - Ordered fill/drain microbatch windows (`W <= 8`), overflow-safe global clipping,
//!   atomic commit linearization (P0-4, P0-5), and authoritative uncertainty reporting (P0-6).

use std::{
    collections::{BTreeMap, BTreeSet},
    future::Future,
    sync::{Arc, Mutex},
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use tokio::time::{Instant, timeout_at};
use tokio_util::sync::CancellationToken;

use super::{
    budget::{ByteBudget, Lease, PIPELINE_SLOT_BYTES},
    io::{PipelineNet, RecvHalf, SendHalf},
};
use crate::{
    core::server::{
        owner::{AuthorizeCommit, GuardCheckOutcome},
        stage_worker::{
            AttemptCancel, AttemptKey, FallbackForwardOut, OwnedStageInput, slot_activation_bytes,
        },
    },
    models::{
        pipeline::{ActivationSpec, Pipeline},
        spec::{Digest, StageId},
    },
    net::protocol::{
        PeerId, RunId,
        matchmaking::RoundLimits,
        peer_score::{PeerScoreTable, ScoreClass, ScoreKey, ScoreOutcome, ServiceKind},
        pipeline::{
            Attempt, Control, EdgeMachine, EdgeTranscript, EndpointRef, GuardRejectionReport,
            MAX_PIPELINE_CONTROL_BYTES, MAX_WINDOW, OpenBody, PIPELINE_ALPN, PIPELINE_GUARDED_ALPN,
            PIPELINE_RECORD_ELEMS, RESET_BANNED, RESET_CANCELLED, RESET_GATED, RESET_OVERLOADED,
            RESET_PROTOCOL, RejectCode, ReplayGuard, Summary, TensorHasher, TensorKind, TensorMeta,
            WindowSchedule, contract_digest, decode_control_body_with_scratch,
            encode_control_frame_into, guard_commit_binding, hash_tagged, item_digest,
            labels_digest, remaining_ms, targets_root_digest,
        },
        pipeline_directory::{
            ContactRole, PipelineDirectory, PipelineFact, RouteCooldownTable, RoutePin,
        },
        pipeline_sentinel::{
            CONTROL_VIOLATION_ITEM, CutDirection, CutPopulationKey, CutStatsAccumulator,
            FrozenThresholds, PendingCutSample, PipelineSentinel, check_ce_envelope,
        },
    },
    tch::codec::{WireCodec, WirePrecision, append_raw_fp32, decode_raw_fp32_into_slice},
};

/// Yield cadence inside tight tensor block loops so cooperative tasks never starve.
const YIELD_EVERY_BLOCKS: u32 = 16;
/// Maximum initial dial + opening parse duration (ADR 008 §10).
const OPENING_CAP: Duration = Duration::from_secs(3);
/// Maximum per-block inactivity timeout during an active tensor transfer (ADR 008 §10).
const ACTIVE_XFER_IDLE_CAP: Duration = Duration::from_secs(5);
/// Raw FP32 codec header bytes: magic `"AG"` (2) + flags (1) + elems u32 (4) + exp_len u16 (2).
const RAW_FP32_HEADER_LEN: usize = 9;

/// Static configuration for one endpoint's `agora/pipeline/1` service/driver.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct PipelineConfig {
    /// Compatible run digest.
    pub run_id: RunId,
    /// Compiled pipeline specification (`S >= 2`).
    pub pipeline: Pipeline,
    /// Run round limits.
    pub limits: RoundLimits,
    /// Precomputed `H("contract", postcard((run_id, pipeline_digest, limits)))`.
    pub contract: Digest,
    /// Verified plan batch dimension `B` (P1-20).
    pub batch: u16,
    /// Verified plan context length `T` (P1-20).
    pub context: u32,
    /// Model vocabulary size (for strict target ID validation).
    pub vocab_size: u32,
    /// Exact parameter scalar count for each stage `0..S`.
    pub stage_param_counts: Vec<u64>,
    /// Total parameter scalar count across all `0..S` stages.
    pub total_params: u64,
    /// Local node role (`Partial(k)` or `Full`).
    pub role: ContactRole,
    /// Local monotonically increasing service registration epoch.
    pub service_epoch: u64,
    /// Pinned local stage subscription generation ID for Partial stages (P0-4).
    pub stage_generation: Option<u64>,
    /// Local configured maximum window (`1..=8`).
    pub max_window: u16,
    /// Local configured activation byte ceiling.
    pub max_activation_bytes: u64,
    /// Maximum whole-attempt duration.
    pub timeout: Duration,
    /// `true` when operating on pre-commit guarded `agora/pipeline/2` (ADR 011 §8.5).
    pub guarded: bool,
    /// `true` when ADR 012 §5 local peer scoring & 1-in-8 probing is enabled for this run.
    /// Defaults to `false` so legacy `/1` and `/2` runs preserve exact ADR 008 routing/cooldowns (P0-1).
    pub peer_scoring_enabled: bool,
}

impl PipelineConfig {
    /// Builds a validated [`PipelineConfig`] bound to verified plan dimensions `(batch, context)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        run_id: RunId,
        pipeline: Pipeline,
        limits: RoundLimits,
        batch: u16,
        context: u32,
        vocab_size: u32,
        role: ContactRole,
        service_epoch: u64,
        max_window: u16,
        max_activation_bytes: u64,
        timeout: Duration,
    ) -> Result<Self> {
        ensure!(
            pipeline.stage_count() >= 2,
            "pipeline service requires stage_count >= 2"
        );
        ensure!(
            batch >= 1 && context >= 1,
            "pipeline config requires positive batch and context"
        );
        let contract = contract_digest(run_id, pipeline.digest(), limits)?;
        let mut stage_param_counts = Vec::with_capacity(usize::from(pipeline.stage_count()));
        let mut total_params = 0u64;
        for k in 0..pipeline.stage_count() {
            let desc = pipeline.stage(k)?;
            let mut count = 0u64;
            for p in &desc.parameters {
                let elems: u64 = p
                    .shape
                    .iter()
                    .try_fold(1u64, |acc, &d| {
                        u64::try_from(d).ok().and_then(|u| acc.checked_mul(u))
                    })
                    .context("parameter element count overflow")?;
                count = count.checked_add(elems).context("stage params overflow")?;
            }
            total_params = total_params
                .checked_add(count)
                .context("total params overflow")?;
            stage_param_counts.push(count);
        }
        Ok(Self {
            run_id,
            pipeline,
            limits,
            contract,
            batch,
            context,
            vocab_size,
            stage_param_counts,
            total_params,
            role,
            service_epoch,
            stage_generation: None,
            max_window: max_window.clamp(1, MAX_WINDOW),
            max_activation_bytes,
            timeout,
            guarded: false,
            peer_scoring_enabled: false,
        })
    }

    /// Enables or disables guarded `agora/pipeline/2` pre-commit validation (ADR 011 §8.5).
    pub(crate) fn with_guarded(mut self, guarded: bool) -> Self {
        self.guarded = guarded;
        self
    }

    /// Enables or disables ADR 012 §5 local peer scoring on this pipeline endpoint (decoupled from
    /// `guarded` because pipeline ALPN and SPARTA run version are independent — P0-1).
    #[allow(dead_code)]
    pub(crate) fn with_peer_scoring(mut self, enabled: bool) -> Self {
        self.peer_scoring_enabled = enabled;
        self
    }

    /// Pins the active local stage subscription generation ID for atomic commit authorization (P0-4).
    pub(crate) fn with_stage_generation(mut self, generation: u64) -> Self {
        self.stage_generation = Some(generation);
        self
    }

    /// Cut hidden width at boundary `from -> from + 1`.
    pub(crate) fn cut_width(&self, from: StageId) -> Result<u32> {
        match self.pipeline.stage(from)?.output {
            ActivationSpec::HiddenF32 { width } => Ok(width),
            ActivationSpec::TokensI64 => bail!("stage {from} output cannot be TokensI64"),
        }
    }

    /// Expected parameter count over stage interval `[first, end)`.
    pub(crate) fn interval_params(&self, first: StageId, end: StageId) -> u64 {
        self.stage_param_counts[usize::from(first)..usize::from(end)]
            .iter()
            .copied()
            .sum()
    }
}

/// Deterministic 64-bit coalescing ID for one pipeline attempt so each attempt applies at
/// most one net [`ScoreOutcome`] per downstream peer (ADR 012 §5).
fn edge_exchange_id(attempt: Attempt) -> u64 {
    let mut h = blake3::Hasher::new();
    h.update(b"pipe-score-exch\0");
    h.update(&attempt.driver);
    h.update(&attempt.incarnation.to_le_bytes());
    h.update(&attempt.seq.to_le_bytes());
    let mut out = [0u8; 8];
    out.copy_from_slice(&h.finalize().as_bytes()[..8]);
    u64::from_le_bytes(out)
}

/// RAII guard holding one reference-counted active pin in [`PeerScoreTable`] while a pipeline
/// edge is dialing or admitted, preventing eviction and probe substitution (P1-14).
struct ScorePinGuard {
    shared: Arc<Mutex<PipelineSharedState>>,
    key: ScoreKey,
}

impl ScorePinGuard {
    fn try_acquire(
        shared: &Arc<Mutex<PipelineSharedState>>,
        key: ScoreKey,
        now: Duration,
    ) -> Option<Self> {
        let ok = shared.lock().unwrap().scores.acquire_pin(key, now);
        ok.then(|| Self {
            shared: shared.clone(),
            key,
        })
    }
}

impl Drop for ScorePinGuard {
    fn drop(&mut self) {
        self.shared.lock().unwrap().scores.release_pin(self.key);
    }
}

/// Shared mutable pipeline routing, replay, scoring, and SENTINEL state for one endpoint.
pub(crate) struct PipelineSharedState {
    pub replay: ReplayGuard,
    pub cooldowns: RouteCooldownTable,
    pub scores: PeerScoreTable,
    pub sentinel: PipelineSentinel,
    pub active_calls: BTreeMap<PeerId, usize>,
    /// Last failed peer per `(run_id, stage)` to rotate alternates across retries (P1-24).
    pub last_failed_route: BTreeMap<(RunId, StageId), PeerId>,
    pub incoming_admitted: usize,
    pub active_callers: BTreeSet<PeerId>,
    /// Count of admitted inbound attempts that aborted cleanly prior to `Commit` (P0-6).
    pub admitted_aborts: u64,
}

impl PipelineSharedState {
    /// Creates fresh shared endpoint state.
    pub(crate) fn new(sentinel: PipelineSentinel) -> Self {
        Self {
            replay: ReplayGuard::default(),
            cooldowns: RouteCooldownTable::default(),
            scores: PeerScoreTable::new(),
            sentinel,
            active_calls: BTreeMap::new(),
            last_failed_route: BTreeMap::new(),
            incoming_admitted: 0,
            active_callers: BTreeSet::new(),
            admitted_aborts: 0,
        }
    }

    /// Observes and immediately finalizes one standalone ADR 012 §5 `PipelineEdge` outcome
    /// (gated on `enabled` so legacy `/1` and `/2` runs stay completely unaffected — P0-1).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_edge_score(
        &mut self,
        enabled: bool,
        run_id: RunId,
        stage_id: StageId,
        peer: PeerId,
        attempt: Attempt,
        outcome: ScoreOutcome,
        now: Duration,
    ) {
        if !enabled || outcome == ScoreOutcome::NoChange {
            return;
        }
        let exch = edge_exchange_id(attempt);
        let key = ScoreKey {
            run_id,
            stage_id,
            peer,
            service: ServiceKind::PipelineEdge,
        };
        if self.scores.observe_incident(exch, key, outcome, now) {
            let _ = self.scores.finalize_incident(exch, key, now);
        }
    }

    /// Clears route cooldowns and failed-route rotation memory for a banned peer.
    /// Active inbound/outbound call guards own their own RAII cleanup on drop/cancellation (P2-4).
    pub(crate) fn on_peer_banned(&mut self, peer: PeerId) {
        self.cooldowns.clear_peer(peer);
        self.last_failed_route.retain(|_, p| *p != peer);
    }
}

/// Owned handle representing an active local Partial or Fallback attempt on the owner.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum OwnerAttemptHandle {
    /// Trainable single-stage Partial owner attempt.
    Partial(AttemptKey),
    /// Frozen-CPU Full Trainer fallback session covering `[first, end)`.
    Fallback {
        session_id: u64,
        first: StageId,
        end: StageId,
        copied_bytes: u64,
    },
}

/// Result of one microbatch forward on the owner port.
pub(crate) enum PortForwardOut {
    /// Non-final stage produced hidden cut for downstream stage.
    Hidden(Vec<f32>),
    /// Terminal stage (or terminal fallback interval) computed loss + reverse VJP immediately.
    Terminal {
        loss_sum: f32,
        valid_tokens: u64,
        cut_grad: Option<Vec<f32>>,
    },
}

/// Statically dispatched owner command port shared by real `PartialOwner`/`TrainerOwner`
/// and virtual-time DST local owner pumps.
pub(crate) trait PipelineOwnerPort: Clone + Send + Sync + 'static {
    /// Returns `true` if this port backs a Full Trainer fallback server rather than a Partial.
    fn is_fallback(&self) -> bool;

    /// Wakes the owner synchronously when an attempt's cancellation latch is set.
    fn wake_owner(&self);

    /// Returns a shareable synchronous waker closure for directory-revocation cancellation (P0-5).
    fn wake_callback(&self) -> Option<Arc<dyn Fn() + Send + Sync>>;

    /// Begins a local attempt over `[first, end)` using caller's absolute `deadline` (P0-2, P1-26),
    /// returning `(handle, negotiated_window)`.
    #[allow(clippy::too_many_arguments)]
    fn begin_attempt(
        &self,
        attempt: Attempt,
        service_epoch: u64,
        first: StageId,
        end: StageId,
        batch: u16,
        context: u32,
        micros: u16,
        offered_window: u16,
        deadline: Instant,
        cancel: AttemptCancel,
    ) -> impl Future<Output = Result<(OwnerAttemptHandle, u16)>> + Send;

    /// Extends an active Full-fallback attempt in-place by one stage (`end -> end + 1`),
    /// returning `(updated_handle, negotiated_window)`.
    fn extend_fallback(
        &self,
        handle: OwnerAttemptHandle,
    ) -> impl Future<Output = Result<(OwnerAttemptHandle, u16)>> + Send;

    /// Pre-reserves the activation slot for microbatch `i` BEFORE tensor ingress (P0-3, P1-8).
    fn reserve_slot(
        &self,
        handle: OwnerAttemptHandle,
        i: u16,
    ) -> impl Future<Output = Result<()>> + Send;

    /// Releases a pending-return activation slot after its `BackwardResp` is written/dropped (P0-3, P1-8).
    fn release_slot(
        &self,
        handle: OwnerAttemptHandle,
        i: u16,
    ) -> impl Future<Output = Result<()>> + Send;

    /// Runs forward (or terminal loss+VJP) for microbatch `i`, returning `(output, absolute_slot_deadline)`.
    fn forward_or_loss(
        &self,
        handle: OwnerAttemptHandle,
        i: u16,
        input: OwnedStageInput,
        targets_u32: Vec<u32>,
    ) -> impl Future<Output = Result<(PortForwardOut, Option<Instant>)>> + Send;

    /// Runs reverse VJP for microbatch `i` using gated cut gradient `grad_values`, returning
    /// `(optional_upstream_grad, absolute_slot_deadline)`. When `Some`, the activation lease stays
    /// charged until explicit `release_slot` after `BackwardResp` is written (P0-3).
    fn backward_item(
        &self,
        handle: OwnerAttemptHandle,
        i: u16,
        grad_values: Vec<f32>,
    ) -> impl Future<Output = Result<(Option<Vec<f32>>, Option<Instant>)>> + Send;

    /// Inspects accumulated gradients and returns the local interval [`Summary`].
    fn prepare_step(
        &self,
        handle: OwnerAttemptHandle,
    ) -> impl Future<Output = Result<Summary>> + Send;

    /// Applies verified global clip `scale` to speculative gradients (no-op for fallback).
    fn scale_step(
        &self,
        handle: OwnerAttemptHandle,
        scale: f64,
    ) -> impl Future<Output = Result<()>> + Send;

    /// Guarded `/2` reversible pre-commit validation: stages candidate AdamW update and inspects
    /// global/component health without mutating live weights or moments (ADR 011 §8.7).
    fn check_guard_step(
        &self,
        handle: OwnerAttemptHandle,
        scale: f64,
        global_norm: f64,
        mean_loss: f64,
        is_driver: bool,
    ) -> impl Future<Output = Result<GuardCheckOutcome>> + Send;

    /// Records a committed guarded Partial step into the owner's `SpikeGuard` and `RecoveryController`.
    fn record_guard_committed(
        &self,
        mean_loss: f64,
        global_norm: f64,
    ) -> impl Future<Output = Result<()>> + Send;

    /// Marks that `Commit` transmission downstream has begun (entering uncertainty window),
    /// returning the active SPARTA writer-grace deadline if a writer is parked (P0-4).
    fn mark_commit_started(
        &self,
        handle: OwnerAttemptHandle,
    ) -> impl Future<Output = Result<Option<Instant>>> + Send;

    /// Commits the local step (or cleans up fallback copies), returning
    /// `(updated, param_version, authoritative_credit_tokens)`.
    fn commit_or_finish(
        &self,
        handle: OwnerAttemptHandle,
        authorize: AuthorizeCommit,
    ) -> impl Future<Output = Result<(bool, u64, u64)>> + Send;

    /// Idempotently aborts a reversible attempt and clears gradients/leases/copies.
    fn abort_attempt(&self, handle: OwnerAttemptHandle) -> impl Future<Output = Result<()>> + Send;
}

/// Real production [`PipelineOwnerPort`] wrapping either [`crate::core::server::owner::PartialOwner`]
/// or [`crate::core::server::owner::TrainerOwner`] fallback.
#[derive(Clone)]
pub(crate) enum LiveOwnerPort {
    /// Single-stage trainable Partial Trainer owner.
    Partial {
        owner: crate::core::server::owner::PartialOwner,
        stage_id: StageId,
        is_last: bool,
    },
    /// Full Trainer frozen-CPU fallback owner.
    Fallback {
        owner: crate::core::server::owner::TrainerOwner,
        max_window: u16,
    },
}

impl PipelineOwnerPort for LiveOwnerPort {
    fn is_fallback(&self) -> bool {
        matches!(self, Self::Fallback { .. })
    }

    fn wake_owner(&self) {
        match self {
            Self::Partial { owner, .. } => owner.waker().wake(),
            Self::Fallback { owner, .. } => owner.waker().wake(),
        }
    }

    fn wake_callback(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        let w = match self {
            Self::Partial { owner, .. } => owner.waker(),
            Self::Fallback { owner, .. } => owner.waker(),
        };
        Some(Arc::new(move || w.wake()))
    }

    async fn begin_attempt(
        &self,
        attempt: Attempt,
        service_epoch: u64,
        first: StageId,
        end: StageId,
        batch: u16,
        context: u32,
        micros: u16,
        offered_window: u16,
        deadline: Instant,
        cancel: AttemptCancel,
    ) -> Result<(OwnerAttemptHandle, u16)> {
        let std_deadline = deadline.into_std();
        match self {
            Self::Partial {
                owner, stage_id, ..
            } => {
                ensure!(
                    first == *stage_id && end == *stage_id + 1,
                    "partial owner stage mismatch"
                );
                let (key, w) = owner
                    .begin_attempt(
                        attempt,
                        service_epoch,
                        batch,
                        context,
                        micros,
                        offered_window,
                        std_deadline,
                        cancel,
                    )
                    .await?;
                Ok((OwnerAttemptHandle::Partial(key), w))
            }
            Self::Fallback { owner, max_window } => {
                let (session_id, w, copied_bytes) = owner
                    .begin_fallback(
                        first,
                        end,
                        batch,
                        context,
                        micros,
                        offered_window.min(*max_window),
                        std_deadline,
                        cancel,
                    )
                    .await?;
                Ok((
                    OwnerAttemptHandle::Fallback {
                        session_id,
                        first,
                        end,
                        copied_bytes,
                    },
                    w,
                ))
            }
        }
    }

    async fn extend_fallback(
        &self,
        handle: OwnerAttemptHandle,
    ) -> Result<(OwnerAttemptHandle, u16)> {
        match (self, handle) {
            (
                Self::Fallback { owner, .. },
                OwnerAttemptHandle::Fallback {
                    session_id, first, ..
                },
            ) => {
                let (new_end, w, copied_bytes) = owner.extend_fallback(session_id).await?;
                Ok((
                    OwnerAttemptHandle::Fallback {
                        session_id,
                        first,
                        end: new_end,
                        copied_bytes,
                    },
                    w,
                ))
            }
            _ => bail!("extend_fallback is only valid on a Fallback owner"),
        }
    }

    async fn reserve_slot(&self, handle: OwnerAttemptHandle, i: u16) -> Result<()> {
        match (self, handle) {
            (Self::Partial { owner, .. }, OwnerAttemptHandle::Partial(key)) => {
                owner.reserve_slot(key, i).await
            }
            (Self::Fallback { owner, .. }, OwnerAttemptHandle::Fallback { session_id, .. }) => {
                owner.fallback_reserve_slot(session_id, i).await
            }
            _ => bail!("mismatched owner handle and port"),
        }
    }

    async fn release_slot(&self, handle: OwnerAttemptHandle, i: u16) -> Result<()> {
        match (self, handle) {
            (Self::Partial { owner, .. }, OwnerAttemptHandle::Partial(key)) => {
                owner.release_slot(key, i).await
            }
            (Self::Fallback { owner, .. }, OwnerAttemptHandle::Fallback { session_id, .. }) => {
                owner.fallback_release_slot(session_id, i).await
            }
            _ => bail!("mismatched owner handle and port"),
        }
    }

    async fn forward_or_loss(
        &self,
        handle: OwnerAttemptHandle,
        i: u16,
        input: OwnedStageInput,
        targets_u32: Vec<u32>,
    ) -> Result<(PortForwardOut, Option<Instant>)> {
        match (self, handle) {
            (Self::Partial { owner, is_last, .. }, OwnerAttemptHandle::Partial(key)) => {
                if *is_last {
                    let (loss_sum, valid_tokens, cut_grad, slot_dl) =
                        owner.loss_item(key, i, input, targets_u32).await?;
                    Ok((
                        PortForwardOut::Terminal {
                            loss_sum,
                            valid_tokens,
                            cut_grad,
                        },
                        slot_dl,
                    ))
                } else {
                    let hidden = owner.forward_item(key, i, input).await?;
                    Ok((PortForwardOut::Hidden(hidden), None))
                }
            }
            (Self::Fallback { owner, .. }, OwnerAttemptHandle::Fallback { session_id, .. }) => {
                let (out, slot_dl) = owner
                    .fallback_forward(session_id, i, input, targets_u32)
                    .await?;
                let mapped = match out {
                    FallbackForwardOut::Hidden(h) => PortForwardOut::Hidden(h),
                    FallbackForwardOut::Terminal {
                        loss_sum,
                        valid_tokens,
                        cut_grad,
                    } => PortForwardOut::Terminal {
                        loss_sum,
                        valid_tokens,
                        cut_grad,
                    },
                };
                Ok((mapped, slot_dl))
            }
            _ => bail!("mismatched owner handle and port"),
        }
    }

    async fn backward_item(
        &self,
        handle: OwnerAttemptHandle,
        i: u16,
        grad_values: Vec<f32>,
    ) -> Result<(Option<Vec<f32>>, Option<Instant>)> {
        match (self, handle) {
            (Self::Partial { owner, .. }, OwnerAttemptHandle::Partial(key)) => {
                owner.backward_item(key, i, grad_values).await
            }
            (Self::Fallback { owner, .. }, OwnerAttemptHandle::Fallback { session_id, .. }) => {
                owner.fallback_backward(session_id, i, grad_values).await
            }
            _ => bail!("mismatched owner handle and port"),
        }
    }

    async fn prepare_step(&self, handle: OwnerAttemptHandle) -> Result<Summary> {
        match (self, handle) {
            (Self::Partial { owner, .. }, OwnerAttemptHandle::Partial(key)) => {
                owner.prepare_step(key).await
            }
            (Self::Fallback { owner, .. }, OwnerAttemptHandle::Fallback { session_id, .. }) => {
                owner.fallback_summary(session_id).await
            }
            _ => bail!("mismatched owner handle and port"),
        }
    }

    async fn scale_step(&self, handle: OwnerAttemptHandle, scale: f64) -> Result<()> {
        match (self, handle) {
            (Self::Partial { owner, .. }, OwnerAttemptHandle::Partial(key)) => {
                owner.scale_step(key, scale).await
            }
            (Self::Fallback { .. }, OwnerAttemptHandle::Fallback { .. }) => Ok(()),
            _ => bail!("mismatched owner handle and port"),
        }
    }

    async fn check_guard_step(
        &self,
        handle: OwnerAttemptHandle,
        scale: f64,
        global_norm: f64,
        mean_loss: f64,
        is_driver: bool,
    ) -> Result<GuardCheckOutcome> {
        match (self, handle) {
            (Self::Partial { owner, .. }, OwnerAttemptHandle::Partial(key)) => {
                owner
                    .check_guard_step(key, scale, global_norm, mean_loss, is_driver)
                    .await
            }
            (Self::Fallback { owner, .. }, OwnerAttemptHandle::Fallback { session_id, .. }) => {
                owner
                    .fallback_check_guard(session_id, global_norm, mean_loss)
                    .await
            }
            _ => bail!("mismatched owner handle and port"),
        }
    }

    async fn record_guard_committed(&self, mean_loss: f64, global_norm: f64) -> Result<()> {
        match self {
            Self::Partial { owner, .. } => {
                owner.record_guard_committed(mean_loss, global_norm).await
            }
            Self::Fallback { .. } => Ok(()),
        }
    }

    async fn mark_commit_started(&self, handle: OwnerAttemptHandle) -> Result<Option<Instant>> {
        match (self, handle) {
            (Self::Partial { owner, .. }, OwnerAttemptHandle::Partial(key)) => {
                owner.mark_commit_decision_started(key).await
            }
            (Self::Fallback { .. }, OwnerAttemptHandle::Fallback { .. }) => Ok(None),
            _ => bail!("mismatched owner handle and port"),
        }
    }

    async fn commit_or_finish(
        &self,
        handle: OwnerAttemptHandle,
        authorize: AuthorizeCommit,
    ) -> Result<(bool, u64, u64)> {
        match (self, handle) {
            (Self::Partial { owner, .. }, OwnerAttemptHandle::Partial(key)) => {
                let (_owner_ver, param_ver, tokens) = owner.commit_step(key, authorize).await?;
                Ok((true, param_ver, tokens))
            }
            (Self::Fallback { owner, .. }, OwnerAttemptHandle::Fallback { session_id, .. }) => {
                owner.finish_fallback(session_id, authorize).await?;
                Ok((false, 0, 0))
            }
            _ => bail!("mismatched owner handle and port"),
        }
    }

    async fn abort_attempt(&self, handle: OwnerAttemptHandle) -> Result<()> {
        match (self, handle) {
            (Self::Partial { owner, .. }, OwnerAttemptHandle::Partial(key)) => {
                let _ = owner.abort_attempt(key).await?;
                Ok(())
            }
            (Self::Fallback { owner, .. }, OwnerAttemptHandle::Fallback { session_id, .. }) => {
                owner.abort_fallback(session_id).await
            }
            _ => bail!("mismatched owner handle and port"),
        }
    }
}

/// Typed error returned by [`drive_attempt`] so post-`Commit` uncertainty and pre-commit
/// guard rejections NEVER rely on error-string matching (P0-6, ADR 011 §8.8).
#[derive(Debug)]
pub(crate) enum DriveAttemptError {
    /// `Commit` was transmitted downstream before failure left remote state uncertain.
    Uncertain {
        report: Box<AttemptReport>,
        #[allow(dead_code)]
        error: anyhow::Error,
    },
    /// Guarded `/2` pre-commit numerical rejection (atomic zero-mutation across entire chain).
    GuardRejected { report: Box<GuardRejectionReport> },
    /// Attempt failed cleanly before `Commit` was transmitted (zero weight mutation).
    Aborted(anyhow::Error),
}

/// Typed error returned by [`serve_edge`] separating post-decision/uncertain reports and
/// pre-commit guard rejections from clean pre-commit aborts (P0-6, ADR 011 §8.8).
#[derive(Debug)]
pub(crate) enum ServeEdgeError {
    /// Local commit executed or `Commit` was forwarded downstream before failure.
    Uncertain(Box<AttemptReport>),
    /// Guarded `/2` pre-commit numerical rejection (atomic zero-mutation).
    GuardRejected {
        #[allow(dead_code)]
        report: Box<GuardRejectionReport>,
    },
    /// Clean pre-decision abort (zero weight mutation).
    #[allow(dead_code)]
    Aborted(anyhow::Error),
}

/// Microbatch source allowing production drivers to hash borrowed `HostBatch` targets
/// incrementally and slice microbatch `i` ONLY after window reservation (P1-5/9), while DST
/// tests can pass pre-constructed microbatches directly.
pub(crate) enum MicrobatchSource {
    /// Production zero-upfront-clone source over a shared `HostBatch`.
    Batch {
        batch: Arc<crate::data::HostBatch>,
        micros: u16,
    },
    /// Owned microbatch list (used by virtual-time DST).
    #[cfg_attr(not(any(test, feature = "test-hooks")), allow(dead_code))]
    Owned(Vec<Option<(Vec<i64>, Vec<u32>)>>),
}

impl MicrobatchSource {
    fn len(&self) -> usize {
        match self {
            Self::Batch { micros, .. } => usize::from(*micros),
            Self::Owned(v) => v.len(),
        }
    }

    fn target_digest(&self, i: u16, expected_valid: u64, vocab_size: u32) -> Result<Digest> {
        match self {
            Self::Batch { batch, micros } => batch.target_labels_digest(i, *micros, vocab_size),
            Self::Owned(v) => {
                let (_, tgt) = v[usize::from(i)]
                    .as_ref()
                    .context("missing owned microbatch")?;
                ensure!(
                    tgt.len() as u64 == expected_valid,
                    "driver target slice length mismatch"
                );
                let mut scratch = Vec::with_capacity((expected_valid as usize) * 4);
                for &id in tgt {
                    ensure!(id < vocab_size, "driver target token out of range");
                    scratch.extend_from_slice(&id.to_le_bytes());
                }
                Ok(labels_digest(i, &scratch))
            }
        }
    }

    fn take_microbatch(&mut self, i: u16, vocab_size: u32) -> Result<(Vec<i64>, Vec<u32>)> {
        match self {
            Self::Batch { batch, micros } => batch.microbatch(i, *micros, vocab_size),
            Self::Owned(v) => v[usize::from(i)]
                .take()
                .context("missing driver microbatch slot"),
        }
    }
}

/// Outcome of one driver-initiated or receiver-served pipeline attempt (P0-6).
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct AttemptReport {
    /// Wire attempt identity.
    pub attempt: Attempt,
    /// Negotiated microbatch window `W`.
    pub window: u16,
    /// Number of microbatches `M`.
    pub micros: u16,
    /// Mean cross-entropy loss across the batch (if completed).
    pub mean_loss: Option<f64>,
    /// Global L2 gradient norm before clipping (if prepared).
    pub global_norm: Option<f64>,
    /// Global clip scale applied (if committed).
    pub clip_scale: Option<f64>,
    /// Whether this local node committed a live parameter update.
    pub local_updated: bool,
    /// New stage parameter version if `local_updated`.
    pub param_version: u64,
    /// Authoritative SPARTA token credit recorded on this attempt (`batch * context` if updated, else `0`).
    pub credit_tokens: u64,
    /// `true` if a `Commit` was transmitted downstream before failure left remote state uncertain.
    pub commit_unknown: bool,
    /// `true` if `Prepared` was reached on this node.
    pub prepared_reached: bool,
    /// `true` if upstream `Applied` receipt was written and ACKed cleanly (always `true` for driver).
    pub applied_delivered: bool,
    /// Forward tensor wire bytes sent/received on edge.
    pub forward_bytes: u64,
    /// Backward tensor wire bytes received/sent on edge.
    pub backward_bytes: u64,
    /// Downstream peer chosen (if non-terminal).
    pub downstream_peer: Option<PeerId>,
    /// Incoming edge digest (for mixed-mode evidence).
    pub incoming_edge: Option<Digest>,
    /// Outgoing edge digest (for mixed-mode evidence).
    pub outgoing_edge: Option<Digest>,
    /// Incoming `Commit` decision control hash received from parent (`None` on driver).
    pub incoming_decision: Option<Digest>,
    /// Outgoing `Commit` decision control hash sent to child (`None` on terminal stage).
    pub outgoing_decision: Option<Digest>,
    /// Local interval covered `[first, end)`.
    pub interval: (StageId, StageId),
}

/// RAII stream guard resetting/stopping both halves on abnormal drop unless disarmed.
struct PipeGuard<S: SendHalf, R: RecvHalf> {
    tx: Option<S>,
    rx: Option<R>,
    code: u64,
}

impl<S: SendHalf, R: RecvHalf> PipeGuard<S, R> {
    fn new(tx: S, rx: R) -> Self {
        Self {
            tx: Some(tx),
            rx: Some(rx),
            code: u64::from(RESET_CANCELLED),
        }
    }

    fn set_code(&mut self, code: u32) {
        self.code = u64::from(code);
    }

    fn disarm(&mut self) {
        self.tx = None;
        self.rx = None;
    }

    /// Cleanly FINishes the send half, disarms TX reset-on-drop, and awaits bounded peer
    /// acknowledgment (`stopped()`) so QUIC delivers terminal controls (`GuardRejected` /
    /// `AbortGuard`) reliably before the handler or service tears down (ADR 011 P0-08).
    async fn finish_and_flush_tx(&mut self, deadline: Instant) {
        if let Some(mut tx) = self.tx.take() {
            let _ = tx.finish();
            let ack_dl = deadline.min(Instant::now() + Duration::from_millis(500));
            let _ = tokio::time::timeout_at(ack_dl, tx.stopped()).await;
        }
    }
}

impl<S: SendHalf, R: RecvHalf> Drop for PipeGuard<S, R> {
    fn drop(&mut self) {
        if let Some(mut tx) = self.tx.take() {
            tx.reset(self.code);
        }
        if let Some(mut rx) = self.rx.take() {
            rx.stop(self.code);
        }
    }
}

/// RAII guard tripping the bidirectional attempt cancellation token and waking the owner on drop.
struct AttemptCancelGuard<H: PipelineOwnerPort> {
    cancel: AttemptCancel,
    port: H,
    armed: bool,
}

impl<H: PipelineOwnerPort> AttemptCancelGuard<H> {
    fn new(cancel: AttemptCancel, port: H) -> Self {
        Self {
            cancel,
            port,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl<H: PipelineOwnerPort> Drop for AttemptCancelGuard<H> {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.cancel();
            self.port.wake_owner();
        }
    }
}

/// RAII guard holding a directory `RoutePin` reference count AND active revocation cancellation
/// registration until the attempt ends (P0-5).
struct RoutePinGuard<N: PipelineNet> {
    net: N,
    pin: RoutePin,
    cancel_reg: Option<u64>,
}

impl<N: PipelineNet> RoutePinGuard<N> {
    /// Atomically verifies eligibility + `matches_run(...)`, acquires a `RoutePin`, AND registers
    /// `cancel` + `wake` so directory withdrawal, update, eviction, or ban IMMEDIATELY cancels
    /// this attempt (P0-5).
    fn acquire_eligible(
        net: &N,
        cfg: &PipelineConfig,
        peer: PeerId,
        cancel: &AttemptCancel,
        wake: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Option<(Self, PipelineFact)> {
        let (pin, fact) = net.acquire_pin_eligible(
            peer,
            cfg.run_id,
            cfg.pipeline.digest(),
            cfg.pipeline.stage_count(),
            cfg.limits,
        )?;
        let reg = net.register_pin_cancel(peer, cancel.clone(), wake);
        // Re-check pin after registering cancel latch so a concurrent revocation between
        // acquire and register is never missed!
        if !net.check_pin(&pin) {
            net.unregister_pin_cancel(peer, reg);
            net.release_pin(peer);
            return None;
        }
        Some((
            Self {
                net: net.clone(),
                pin,
                cancel_reg: Some(reg),
            },
            fact,
        ))
    }

    fn pin(&self) -> RoutePin {
        self.pin
    }
}

impl<N: PipelineNet> Drop for RoutePinGuard<N> {
    fn drop(&mut self) {
        if let Some(reg) = self.cancel_reg.take() {
            self.net.unregister_pin_cancel(self.pin.peer, reg);
        }
        self.net.release_pin(self.pin.peer);
    }
}

/// RAII guard tracking active outbound calls per peer for deterministic route ranking (P1-24).
struct ActiveCallGuard {
    shared: Arc<Mutex<PipelineSharedState>>,
    peer: PeerId,
}

impl ActiveCallGuard {
    fn new(shared: Arc<Mutex<PipelineSharedState>>, peer: PeerId) -> Self {
        {
            let mut st = shared.lock().unwrap();
            *st.active_calls.entry(peer).or_insert(0) += 1;
        }
        Self { shared, peer }
    }
}

impl Drop for ActiveCallGuard {
    fn drop(&mut self) {
        let mut st = self.shared.lock().unwrap();
        if let Some(cnt) = st.active_calls.get_mut(&self.peer) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                st.active_calls.remove(&self.peer);
            }
        }
    }
}

/// Wraps any reversible owner RPC in both the attempt's absolute deadline AND bidirectional
/// cancellation token (P1-11, P1-26).
async fn owner_call<T, F>(deadline: Instant, stop: &CancellationToken, fut: F) -> Result<T>
where
    F: Future<Output = Result<T>>,
{
    tokio::select! {
        biased;
        _ = stop.cancelled() => bail!("attempt cancelled during owner operation"),
        res = timeout_at(deadline, fut) => {
            res.map_err(|_| anyhow::anyhow!("attempt deadline expired during owner operation"))?
        }
    }
}

/// Waits for SPARTA pressure to clear (cancellable 10ms recheck) before bulk pipeline egress
/// or new pipeline reservations (P1-31).
async fn wait_sparta_pressure(
    budget: &ByteBudget,
    deadline: Instant,
    stop: &CancellationToken,
) -> Result<()> {
    while budget.has_sparta_pressure() {
        if stop.is_cancelled() {
            bail!("pipeline cancelled while deferring to SPARTA pressure");
        }
        let now = Instant::now();
        if now >= deadline {
            bail!("pipeline deadline expired while deferring to SPARTA pressure");
        }
        let wake = (now + Duration::from_millis(10)).min(deadline);
        tokio::select! {
            biased;
            _ = stop.cancelled() => bail!("pipeline cancelled"),
            _ = tokio::time::sleep_until(wake) => {}
        }
    }
    Ok(())
}

/// Typed wire error distinguishing local cancellation/parent disconnect from remote transport
/// failure and genuine malformed/trailing-bytes protocol violations (ADR 012 §5, P0-2, P0-4).
enum WireError {
    Cancelled(anyhow::Error),
    ParentDisconnected(anyhow::Error),
    TransportOrTimeout(anyhow::Error),
    Protocol(anyhow::Error),
}

impl WireError {
    fn into_error(self) -> anyhow::Error {
        match self {
            Self::Cancelled(e)
            | Self::ParentDisconnected(e)
            | Self::TransportOrTimeout(e)
            | Self::Protocol(e) => e,
        }
    }

    fn score_outcome(&self) -> ScoreOutcome {
        match self {
            Self::Cancelled(_) | Self::ParentDisconnected(_) => ScoreOutcome::NoChange,
            Self::TransportOrTimeout(_) => ScoreOutcome::TransientFailure,
            Self::Protocol(_) => ScoreOutcome::ProtocolViolation,
        }
    }
}

/// Maps an outbound dial error to a score outcome, avoiding penalizing healthy peers for local
/// cancellation, revoked pins, or local resource/connection caps (P0-2).
fn classify_dial_error(
    err: &anyhow::Error,
    stop: &CancellationToken,
    cancel: &AttemptCancel,
) -> ScoreOutcome {
    if stop.is_cancelled() || cancel.is_cancelled() {
        return ScoreOutcome::NoChange;
    }
    let msg = err.to_string().to_ascii_lowercase();
    if msg.contains("revoked")
        || msg.contains("pin")
        || msg.contains("budget")
        || msg.contains("cancelled")
        || msg.contains("outbound connection")
        || msg.contains("connection limit")
        || msg.contains("cap")
    {
        ScoreOutcome::NoChange
    } else {
        ScoreOutcome::TransientFailure
    }
}

async fn write_all_checked<S: SendHalf>(
    tx: &mut S,
    buf: &[u8],
    deadline: Instant,
    stop: &CancellationToken,
) -> Result<()> {
    tokio::select! {
        biased;
        _ = stop.cancelled() => bail!("pipeline write cancelled"),
        res = timeout_at(deadline, tx.write_all(buf)) => {
            res.map_err(|_| anyhow::anyhow!("pipeline write timed out"))??;
            Ok(())
        }
    }
}

async fn read_exact_typed<R: RecvHalf>(
    rx: &mut R,
    buf: &mut [u8],
    deadline: Instant,
    stop: &CancellationToken,
) -> std::result::Result<(), WireError> {
    tokio::select! {
        biased;
        _ = stop.cancelled() => Err(WireError::Cancelled(anyhow::anyhow!("pipeline read cancelled"))),
        res = timeout_at(deadline, rx.read_exact(buf)) => {
            match res {
                Err(_) => Err(WireError::TransportOrTimeout(anyhow::anyhow!("pipeline read timed out"))),
                Ok(Err(e)) => Err(WireError::TransportOrTimeout(e)),
                Ok(Ok(())) => Ok(()),
            }
        }
    }
}

async fn read_exact_checked<R: RecvHalf>(
    rx: &mut R,
    buf: &mut [u8],
    deadline: Instant,
    stop: &CancellationToken,
) -> Result<()> {
    read_exact_typed(rx, buf, deadline, stop)
        .await
        .map_err(WireError::into_error)
}

/// Reads exact bytes from `rx` while simultaneously monitoring an idle parent send half
/// `parent_tx.stopped()` for upstream cancellation/reset (P1-27).
async fn read_exact_with_parent_typed<R: RecvHalf, PS: SendHalf>(
    rx: &mut R,
    parent_tx: &mut PS,
    buf: &mut [u8],
    deadline: Instant,
    stop: &CancellationToken,
) -> std::result::Result<(), WireError> {
    tokio::select! {
        biased;
        _ = stop.cancelled() => Err(WireError::Cancelled(anyhow::anyhow!("pipeline read cancelled"))),
        _ = parent_tx.stopped() => Err(WireError::ParentDisconnected(anyhow::anyhow!("parent disconnected while waiting on child"))),
        res = timeout_at(deadline, rx.read_exact(buf)) => {
            match res {
                Err(_) => Err(WireError::TransportOrTimeout(anyhow::anyhow!("pipeline read timed out"))),
                Ok(Err(e)) => Err(WireError::TransportOrTimeout(e)),
                Ok(Ok(())) => Ok(()),
            }
        }
    }
}

async fn expect_eof_typed<R: RecvHalf>(
    rx: &mut R,
    deadline: Instant,
    stop: &CancellationToken,
) -> std::result::Result<(), WireError> {
    let mut probe = [0u8; 1];
    tokio::select! {
        biased;
        _ = stop.cancelled() => Err(WireError::Cancelled(anyhow::anyhow!("pipeline EOF wait cancelled"))),
        res = timeout_at(deadline, rx.read(&mut probe)) => {
            match res {
                Err(_) => Err(WireError::TransportOrTimeout(anyhow::anyhow!("pipeline EOF wait timed out"))),
                Ok(Err(e)) => Err(WireError::TransportOrTimeout(e)),
                Ok(Ok(Some(_))) => Err(WireError::Protocol(anyhow::anyhow!("trailing bytes before pipeline EOF"))),
                Ok(Ok(None)) => Ok(()),
            }
        }
    }
}

/// Finishes `tx` and waits for the peer's QUIC ACK of all bytes + FIN (bounded by `deadline`
/// and `stop`) so closing/dropping the connection afterwards cannot race ahead of peer reads!
async fn finish_and_ack<S: SendHalf>(
    tx: &mut S,
    deadline: Instant,
    stop: &CancellationToken,
) -> Result<()> {
    tx.finish()?;
    tokio::select! {
        biased;
        _ = stop.cancelled() => bail!("pipeline finish ack cancelled"),
        res = timeout_at(deadline, tx.stopped()) => {
            match res.map_err(|_| anyhow::anyhow!("pipeline finish ack timed out"))?? {
                None => Ok(()),
                Some(code) => bail!("peer stopped pipeline stream before FIN ack ({code})"),
            }
        }
    }
}

/// Serializes `ctrl` directly into the pre-allocated 8 KiB `tx_scratch` buffer and computes
/// `C = H("control", body)` over those exact bytes with ZERO extra allocation (P1-30).
async fn write_control<S: SendHalf>(
    tx: &mut S,
    ctrl: &Control,
    tx_scratch: &mut Vec<u8>,
    deadline: Instant,
    stop: &CancellationToken,
) -> Result<Digest> {
    let hash = encode_control_frame_into(ctrl, tx_scratch)?;
    ensure!(
        tx_scratch.len() <= PIPELINE_SLOT_BYTES,
        "control frame exceeds reserved scratch slot"
    );
    write_all_checked(tx, tx_scratch, deadline, stop).await?;
    Ok(hash)
}

async fn read_control_typed<R: RecvHalf>(
    rx: &mut R,
    scratch: &mut [u8],
    verify_scratch: &mut Vec<u8>,
    deadline: Instant,
    stop: &CancellationToken,
) -> std::result::Result<(Control, Digest), WireError> {
    let mut len_buf = [0u8; 4];
    read_exact_typed(rx, &mut len_buf, deadline, stop).await?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if !(1..=MAX_PIPELINE_CONTROL_BYTES).contains(&len) || len > scratch.len() {
        return Err(WireError::Protocol(anyhow::anyhow!(
            "pipeline control length {len} out of bounds"
        )));
    }
    read_exact_typed(rx, &mut scratch[..len], deadline, stop).await?;
    let ctrl = decode_control_body_with_scratch(&scratch[..len], verify_scratch)
        .map_err(WireError::Protocol)?;
    let hash = hash_tagged("control", &[&scratch[..len]]);
    Ok((ctrl, hash))
}

/// Reads a child control frame while monitoring parent disconnect via `parent_tx.stopped()` (P1-27).
async fn read_control_with_parent_typed<R: RecvHalf, PS: SendHalf>(
    rx: &mut R,
    parent_tx: &mut PS,
    scratch: &mut [u8],
    verify_scratch: &mut Vec<u8>,
    deadline: Instant,
    stop: &CancellationToken,
) -> std::result::Result<(Control, Digest), WireError> {
    let mut len_buf = [0u8; 4];
    read_exact_with_parent_typed(rx, parent_tx, &mut len_buf, deadline, stop).await?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if !(1..=MAX_PIPELINE_CONTROL_BYTES).contains(&len) || len > scratch.len() {
        return Err(WireError::Protocol(anyhow::anyhow!(
            "pipeline control length {len} out of bounds"
        )));
    }
    read_exact_with_parent_typed(rx, parent_tx, &mut scratch[..len], deadline, stop).await?;
    let ctrl = decode_control_body_with_scratch(&scratch[..len], verify_scratch)
        .map_err(WireError::Protocol)?;
    let hash = hash_tagged("control", &[&scratch[..len]]);
    Ok((ctrl, hash))
}

async fn read_control<R: RecvHalf>(
    rx: &mut R,
    scratch: &mut [u8],
    verify_scratch: &mut Vec<u8>,
    deadline: Instant,
    stop: &CancellationToken,
) -> Result<(Control, Digest)> {
    read_control_typed(rx, scratch, verify_scratch, deadline, stop)
        .await
        .map_err(WireError::into_error)
}

async fn read_control_with_parent<R: RecvHalf, PS: SendHalf>(
    rx: &mut R,
    parent_tx: &mut PS,
    scratch: &mut [u8],
    verify_scratch: &mut Vec<u8>,
    deadline: Instant,
    stop: &CancellationToken,
) -> Result<(Control, Digest)> {
    read_control_with_parent_typed(rx, parent_tx, scratch, verify_scratch, deadline, stop)
        .await
        .map_err(WireError::into_error)
}

/// Streams a `TargetsU32` tensor (`[b, T]`) in bounded 1,024-element records + 32-byte trailer.
#[allow(clippy::too_many_arguments)]
async fn write_targets_tensor<S: SendHalf>(
    tx: &mut S,
    budget: &ByteBudget,
    ctrl_hash: Digest,
    meta: &TensorMeta,
    targets: &[u32],
    tx_scratch: &mut Vec<u8>,
    deadline: Instant,
    stop: &CancellationToken,
) -> Result<(Digest, u64)> {
    ensure!(targets.len() as u64 == meta.elems, "targets count mismatch");
    let mut hasher = TensorHasher::new(ctrl_hash, meta)?;
    let total_records = meta.record_count();
    let mut sent_bytes = 0u64;
    for idx in 0..total_records {
        wait_sparta_pressure(budget, deadline, stop).await?;
        let start = (idx as usize) * PIPELINE_RECORD_ELEMS;
        let n = meta.record_elems(idx)?;
        let payload_len = 4 * n;
        tx_scratch.clear();
        tx_scratch.extend_from_slice(&idx.to_le_bytes());
        tx_scratch.extend_from_slice(&(payload_len as u32).to_le_bytes());
        for &tok in &targets[start..start + n] {
            tx_scratch.extend_from_slice(&tok.to_le_bytes());
        }
        hasher.update_record(idx, &tx_scratch[8..]);
        budget
            .pipeline_pacer()
            .pace(tx_scratch.len(), deadline, stop)
            .await?;
        let block_by = (Instant::now() + ACTIVE_XFER_IDLE_CAP).min(deadline);
        write_all_checked(tx, tx_scratch, block_by, stop).await?;
        sent_bytes += tx_scratch.len() as u64;
        if (idx + 1) % YIELD_EVERY_BLOCKS == 0 {
            tokio::task::yield_now().await;
        }
    }
    let trailer = hasher.finish();
    let block_by = (Instant::now() + ACTIVE_XFER_IDLE_CAP).min(deadline);
    write_all_checked(tx, &trailer, block_by, stop).await?;
    sent_bytes += 32;
    Ok((trailer, sent_bytes))
}

/// Reads and validates a `TargetsU32` tensor in bounded 1,024-element records + trailer,
/// returning `(targets_u32, trailer_digest, Y[i] label_digest, bytes_read)`.
#[allow(clippy::too_many_arguments)]
async fn read_targets_tensor<R: RecvHalf>(
    rx: &mut R,
    ctrl_hash: Digest,
    meta: &TensorMeta,
    item: u16,
    vocab_size: u32,
    rx_scratch: &mut [u8],
    deadline: Instant,
    stop: &CancellationToken,
) -> Result<(Vec<u32>, Digest, Digest, u64)> {
    let mut hasher = TensorHasher::new(ctrl_hash, meta)?;
    let mut label_hasher = blake3::Hasher::new();
    label_hasher.update(b"agora-pipeline-v1/labels\0");
    label_hasher.update(&item.to_le_bytes());

    let mut targets = Vec::with_capacity(meta.elems as usize);
    let total_records = meta.record_count();
    let mut read_bytes = 0u64;
    let mut bad_token = false;

    for idx in 0..total_records {
        let expected_len = meta.record_payload_len(idx)?;
        ensure!(
            expected_len <= rx_scratch.len(),
            "targets record exceeds rx scratch"
        );
        let mut hdr = [0u8; 8];
        let block_by = (Instant::now() + ACTIVE_XFER_IDLE_CAP).min(deadline);
        read_exact_checked(rx, &mut hdr, block_by, stop).await?;
        let wire_idx = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let wire_len = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        ensure!(
            wire_idx == idx && wire_len == expected_len,
            "targets record header mismatch at {idx}"
        );
        read_exact_checked(rx, &mut rx_scratch[..wire_len], block_by, stop).await?;
        hasher.update_record(idx, &rx_scratch[..wire_len]);
        label_hasher.update(&rx_scratch[..wire_len]);
        for word in rx_scratch[..wire_len].as_chunks::<4>().0 {
            let id = u32::from_le_bytes(*word);
            if id >= vocab_size {
                bad_token = true;
            }
            targets.push(id);
        }
        read_bytes += (8 + wire_len) as u64;
        if (idx + 1) % YIELD_EVERY_BLOCKS == 0 {
            tokio::task::yield_now().await;
        }
    }
    let mut wire_trailer = [0u8; 32];
    let block_by = (Instant::now() + ACTIVE_XFER_IDLE_CAP).min(deadline);
    read_exact_checked(rx, &mut wire_trailer, block_by, stop).await?;
    read_bytes += 32;
    let computed = hasher.finish();
    ensure!(
        computed == wire_trailer,
        "targets tensor trailer digest mismatch"
    );
    ensure!(!bad_token, "out_of_range_target: label ID >= vocab_size");
    let label_digest = *label_hasher.finalize().as_bytes();
    Ok((targets, computed, label_digest, read_bytes))
}

/// Streams a `HiddenF32` or `CutGradF32` tensor in bounded 1,024-element Raw(Fp32) frames + trailer,
/// serializing directly into the pre-allocated 8 KiB `tx_scratch` with ZERO extra framing vectors (P1-30).
#[allow(clippy::too_many_arguments)]
async fn write_cut_tensor<S: SendHalf>(
    tx: &mut S,
    budget: &ByteBudget,
    ctrl_hash: Digest,
    meta: &TensorMeta,
    values: &[f32],
    direction: CutDirection,
    norm_tokens: u64,
    tx_scratch: &mut Vec<u8>,
    deadline: Instant,
    stop: &CancellationToken,
) -> Result<(Digest, u64)> {
    ensure!(
        values.len() as u64 == meta.elems,
        "cut tensor count mismatch"
    );
    // Sender checks identical hard safety envelope BEFORE emitting (ADR 008 §9).
    let mut stats = CutStatsAccumulator::new(direction, norm_tokens);
    stats.update(values);
    let features = stats.finish()?;
    ensure!(
        features.within_hard_envelope(),
        "local cut violates hard safety envelope before transmission"
    );

    let mut hasher = TensorHasher::new(ctrl_hash, meta)?;
    let total_records = meta.record_count();
    let mut sent_bytes = 0u64;
    for idx in 0..total_records {
        wait_sparta_pressure(budget, deadline, stop).await?;
        let start = (idx as usize) * PIPELINE_RECORD_ELEMS;
        let n = meta.record_elems(idx)?;
        let frame_len = RAW_FP32_HEADER_LEN + 4 * n;
        ensure!(
            8 + frame_len <= PIPELINE_SLOT_BYTES,
            "cut record exceeds reserved 8 KiB tx scratch"
        );
        // Serialize record header + Raw(Fp32) frame directly into reserved `tx_scratch` (P1-30).
        tx_scratch.clear();
        tx_scratch.extend_from_slice(&idx.to_le_bytes());
        tx_scratch.extend_from_slice(&(frame_len as u32).to_le_bytes());
        let written_len = append_raw_fp32(&values[start..start + n], tx_scratch)?;
        ensure!(written_len == frame_len, "raw FP32 frame length mismatch");
        hasher.update_record(idx, &tx_scratch[8..]);
        budget
            .pipeline_pacer()
            .pace(tx_scratch.len(), deadline, stop)
            .await?;
        let block_by = (Instant::now() + ACTIVE_XFER_IDLE_CAP).min(deadline);
        write_all_checked(tx, tx_scratch, block_by, stop).await?;
        sent_bytes += tx_scratch.len() as u64;
        if (idx + 1) % YIELD_EVERY_BLOCKS == 0 {
            tokio::task::yield_now().await;
        }
    }
    let trailer = hasher.finish();
    let block_by = (Instant::now() + ACTIVE_XFER_IDLE_CAP).min(deadline);
    write_all_checked(tx, &trailer, block_by, stop).await?;
    sent_bytes += 32;
    Ok((trailer, sent_bytes))
}

/// Outcome of reading one cut tensor body (separating framing/trailer errors from
/// complete verified non-finite numeric payloads for ADR 008 §9 strike attribution).
struct ReadCutBody {
    values: Vec<f32>,
    trailer: Digest,
    stats: CutStatsAccumulator,
    bytes: u64,
    had_non_finite_word: bool,
}

#[allow(clippy::too_many_arguments)]
async fn read_cut_tensor<R: RecvHalf>(
    rx: &mut R,
    ctrl_hash: Digest,
    meta: &TensorMeta,
    direction: CutDirection,
    norm_tokens: u64,
    rx_scratch: &mut [u8],
    deadline: Instant,
    stop: &CancellationToken,
) -> Result<ReadCutBody> {
    let mut hasher = TensorHasher::new(ctrl_hash, meta)?;
    let mut stats = CutStatsAccumulator::new(direction, norm_tokens);
    let mut values = vec![0.0f32; meta.elems as usize];
    let total_records = meta.record_count();
    let mut read_bytes = 0u64;
    let mut had_non_finite_word = false;

    for idx in 0..total_records {
        let n = meta.record_elems(idx)?;
        let expected_len = meta.record_payload_len(idx)?;
        ensure!(
            expected_len <= rx_scratch.len(),
            "cut record exceeds rx scratch"
        );
        let mut hdr = [0u8; 8];
        let block_by = (Instant::now() + ACTIVE_XFER_IDLE_CAP).min(deadline);
        read_exact_checked(rx, &mut hdr, block_by, stop).await?;
        let wire_idx = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let wire_len = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        ensure!(
            wire_idx == idx && wire_len == expected_len,
            "cut record header mismatch at {idx}"
        );
        read_exact_checked(rx, &mut rx_scratch[..wire_len], block_by, stop).await?;
        hasher.update_record(idx, &rx_scratch[..wire_len]);
        let start = (idx as usize) * PIPELINE_RECORD_ELEMS;
        if !had_non_finite_word {
            match decode_raw_fp32_into_slice(&rx_scratch[..wire_len], &mut values[start..start + n])
            {
                Ok(()) => stats.update(&values[start..start + n]),
                Err(_) => {
                    crate::tch::codec::validate_header(
                        &rx_scratch[..wire_len],
                        wire_len,
                        n,
                        WireCodec::Raw(WirePrecision::Fp32),
                    )?;
                    had_non_finite_word = true;
                }
            }
        } else {
            crate::tch::codec::validate_header(
                &rx_scratch[..wire_len],
                wire_len,
                n,
                WireCodec::Raw(WirePrecision::Fp32),
            )?;
        }
        read_bytes += (8 + wire_len) as u64;
        if (idx + 1) % YIELD_EVERY_BLOCKS == 0 {
            tokio::task::yield_now().await;
        }
    }
    let mut wire_trailer = [0u8; 32];
    let block_by = (Instant::now() + ACTIVE_XFER_IDLE_CAP).min(deadline);
    read_exact_checked(rx, &mut wire_trailer, block_by, stop).await?;
    read_bytes += 32;
    let computed = hasher.finish();
    ensure!(
        computed == wire_trailer,
        "cut tensor trailer digest mismatch"
    );
    Ok(ReadCutBody {
        values,
        trailer: computed,
        stats,
        bytes: read_bytes,
        had_non_finite_word,
    })
}

/// Selects up to 2 distinct `Partial(target_stage)` candidates (and optionally up to 1 `Full`
/// fallback candidate when `allow_full` is true), filtering shape-incompatible capacities BEFORE
/// truncating and deprioritizing the last failed route for alternate rotation (P1-24).
///
/// When `cfg.peer_scoring_enabled` is `false`, uses the untouched legacy ADR 008 routing path
/// (P0-1). Returns `(candidates, optional_probe_peer, min_slot_bytes)`.
#[allow(clippy::too_many_arguments)]
fn select_edge_candidates(
    cfg: &PipelineConfig,
    self_peer: PeerId,
    target_stage: StageId,
    attempt: Attempt,
    rows: u16,
    context: u32,
    allow_full: bool,
    routes: Vec<PipelineFact>,
    now_unix_us: u64,
    now_mono: Duration,
    is_banned: impl Fn(&PeerId) -> bool,
    shared: &mut PipelineSharedState,
) -> Result<(Vec<PipelineFact>, Option<PeerId>, u64)> {
    // Lower bound on single-stage activation slot bytes for capacity pre-filtering (P1-24).
    let min_slot = slot_activation_bytes(
        &cfg.pipeline,
        target_stage,
        target_stage + 1,
        rows,
        context,
        &[None],
    )?;
    let mut dir = PipelineDirectory::default();
    for fact in routes {
        if fact.record.max_activation_bytes >= min_slot {
            dir.observe(fact);
        }
    }
    let attempt_bytes = postcard::to_allocvec(&attempt)?;
    let excluded = BTreeSet::new();
    let last_failed = shared
        .last_failed_route
        .get(&(cfg.run_id, target_stage))
        .copied();
    if cfg.peer_scoring_enabled {
        let active_calls = &shared.active_calls;
        let cooldowns = &shared.cooldowns;
        let scores = &mut shared.scores;
        let plan = dir.route_candidates_scored_plan(
            cfg.run_id,
            cfg.pipeline.digest(),
            cfg.pipeline.stage_count(),
            cfg.limits,
            target_stage,
            self_peer,
            &attempt_bytes,
            now_unix_us,
            None,
            is_banned,
            &excluded,
            cooldowns,
            now_mono,
            |p| active_calls.get(p).copied().unwrap_or(0),
            allow_full,
            last_failed,
            scores,
        );
        return Ok((plan.candidates, plan.probe_peer, min_slot));
    }

    let mut ranked = dir.route_candidates(
        cfg.run_id,
        cfg.pipeline.digest(),
        cfg.pipeline.stage_count(),
        cfg.limits,
        target_stage,
        self_peer,
        &attempt_bytes,
        now_unix_us,
        None,
        is_banned,
        &excluded,
        &shared.cooldowns,
        now_mono,
        |p| shared.active_calls.get(p).copied().unwrap_or(0),
    );
    // Rotate last failed peer to the back of its role class if alternatives exist (P1-24).
    if let Some(prev_bad) = last_failed
        && let Some(pos) = ranked.iter().position(|f| f.record.peer == prev_bad)
    {
        let role = ranked[pos].record.role;
        let same_role_count = ranked.iter().filter(|f| f.record.role == role).count();
        if same_role_count > 1 {
            let item = ranked.remove(pos);
            let insert_at = ranked
                .iter()
                .rposition(|f| f.record.role == role)
                .map_or(ranked.len(), |i| i + 1);
            ranked.insert(insert_at, item);
        }
    }
    let mut picked = Vec::with_capacity(3);
    let mut partials = 0usize;
    let mut fulls = 0usize;
    for f in ranked {
        match f.record.role {
            ContactRole::Partial(_) if partials < 2 => {
                partials += 1;
                picked.push(f);
            }
            ContactRole::Full if allow_full && fulls < 1 => {
                fulls += 1;
                picked.push(f);
            }
            _ => {}
        }
        if partials == 2 && (!allow_full || fulls == 1) {
            break;
        }
    }
    Ok((picked, None, min_slot))
}

/// Active child edge connection established during reservation (`Admitted` + `Ready` received).
struct ConnectedChild<N: PipelineNet> {
    guard: PipeGuard<N::Send, N::Recv>,
    _tx_lease: Lease,
    _rx_lease: Lease,
    _pin_guard: RoutePinGuard<N>,
    _call_guard: ActiveCallGuard,
    _score_pin: Option<ScorePinGuard>,
    peer: PeerId,
    pin: RoutePin,
    edge: Digest,
    end: u16,
    window: u16,
    path: Digest,
    transcript: EdgeTranscript,
    forward_digests: Vec<Option<Digest>>,
    tx_scratch: Vec<u8>,
    rx_scratch: Vec<u8>,
}

/// Classification of child edge reservation failure (P1-21, P1-22).
enum ReserveEdgeError {
    /// Definitive pre-admission refusal or dial error: caller may extend fallback or retry next attempt.
    DefinitivePreAdmit(anyhow::Error),
    /// Ambiguous outcome after `Open` was sent (or post-`Admitted` failure): NEVER hedge onto another branch!
    TerminalAttempt(anyhow::Error),
}

impl ReserveEdgeError {
    fn into_error(self) -> anyhow::Error {
        match self {
            Self::DefinitivePreAdmit(e) | Self::TerminalAttempt(e) => e,
        }
    }
}

/// Opens and reserves one child edge `from -> from + 1`, acquiring scratch BEFORE dial (P1-31),
/// checking SPARTA pressure before reservation (P1-31), pinning with revocation generation (P0-5),
/// tracking active calls (P1-24), and forbidding hedging on ambiguous admission (P1-21).
#[allow(clippy::too_many_arguments)]
async fn reserve_child_edge<N: PipelineNet>(
    net: &N,
    cfg: &PipelineConfig,
    shared: &Arc<Mutex<PipelineSharedState>>,
    attempt: Attempt,
    driver_epoch: u64,
    driver_signature: [[u8; 32]; 2],
    from: StageId,
    batch: u16,
    context: u32,
    micros: u16,
    offered_window: u16,
    targets_root: Digest,
    allow_full: bool,
    deadline: Instant,
    cancel: &AttemptCancel,
    wake: Option<Arc<dyn Fn() + Send + Sync>>,
    stop: &CancellationToken,
) -> std::result::Result<ConnectedChild<N>, ReserveEdgeError> {
    let to = from + 1;
    let rows = batch / micros;
    if let Err(e) = wait_sparta_pressure(net.budget(), deadline, stop).await {
        return Err(ReserveEdgeError::TerminalAttempt(e));
    }
    let routes = net.routes(cfg.run_id, to);
    let (candidates, probe_peer, min_slot) = {
        let mut st = shared.lock().unwrap();
        select_edge_candidates(
            cfg,
            net.peer_id(),
            to,
            attempt,
            rows,
            context,
            allow_full,
            routes,
            net.now_unix_us(),
            net.now(),
            |p| net.is_banned(p),
            &mut st,
        )
        .map_err(ReserveEdgeError::TerminalAttempt)?
    };
    if candidates.is_empty() {
        return Err(ReserveEdgeError::DefinitivePreAdmit(anyhow::anyhow!(
            "no_route: no eligible candidate for stage {to}"
        )));
    }

    let mut last_err = anyhow::anyhow!("no_route: all candidates failed for stage {to}");
    for cand in candidates {
        if stop.is_cancelled() || Instant::now() >= deadline {
            return Err(ReserveEdgeError::TerminalAttempt(anyhow::anyhow!(
                "cancelled or expired while reserving stage {to}"
            )));
        }
        let target_peer = cand.record.peer;
        // P0-5: Atomically verify eligibility + matches_run, acquire pin, AND register revocation cancel!
        let Some((pin_guard, pinned_fact)) =
            RoutePinGuard::acquire_eligible(net, cfg, target_peer, cancel, wake.clone())
        else {
            continue;
        };
        let pin = pin_guard.pin();
        // P1-18: Revalidate role class, stage coverage, activation capacity, cooldown, and score
        // eligibility against the exact pinned fact before acquiring scratch or dialing!
        if pinned_fact.record.role != cand.record.role
            || pinned_fact.record.max_activation_bytes < min_slot
            || !pinned_fact.record.can_serve_stage(to)
            || (!allow_full && matches!(pinned_fact.record.role, ContactRole::Full))
        {
            continue;
        }
        let edge_key = ScoreKey {
            run_id: cfg.run_id,
            stage_id: to,
            peer: target_peer,
            service: ServiceKind::PipelineEdge,
        };
        let now_pre = net.now();
        let pin_ok = {
            let mut st = shared.lock().unwrap();
            if st.cooldowns.is_cooling(
                cfg.run_id,
                to,
                target_peer,
                pinned_fact.record.epoch,
                now_pre,
            ) {
                false
            } else if cfg.peer_scoring_enabled {
                match st.scores.classify(edge_key, now_pre) {
                    ScoreClass::Accept => true,
                    ScoreClass::Choked => {
                        probe_peer == Some(target_peer)
                            && st.scores.is_probe_eligible(edge_key, now_pre)
                    }
                    ScoreClass::Graylisted => false,
                }
            } else {
                true
            }
        };
        if !pin_ok {
            continue;
        }
        let score_pin = if cfg.peer_scoring_enabled {
            let Some(sp) = ScorePinGuard::try_acquire(shared, edge_key, now_pre) else {
                continue;
            };
            Some(sp)
        } else {
            None
        };
        // Acquire scratch pair BEFORE opening stream (P1-31).
        let Some((tx_lease, rx_lease)) = net
            .budget()
            .try_reserve_pipeline_pair()
            .map_err(ReserveEdgeError::TerminalAttempt)?
        else {
            return Err(ReserveEdgeError::DefinitivePreAdmit(anyhow::anyhow!(
                "budget_full: pipeline scratch lanes exhausted"
            )));
        };
        let call_guard = ActiveCallGuard::new(shared.clone(), target_peer);
        // P1-13: Stamp `last_probed` ONLY once post-pin validation & scratch reservation succeed!
        if cfg.peer_scoring_enabled {
            shared
                .lock()
                .unwrap()
                .scores
                .mark_tried(edge_key, net.now());
        }

        let alpn = if cfg.guarded {
            PIPELINE_GUARDED_ALPN
        } else {
            PIPELINE_ALPN
        };
        let open_by = (Instant::now() + OPENING_CAP).min(deadline);
        let pair_res = tokio::select! {
            biased;
            _ = stop.cancelled() => {
                return Err(ReserveEdgeError::TerminalAttempt(anyhow::anyhow!(
                    "cancelled during child dial"
                )));
            }
            r = timeout_at(open_by, net.open_pinned_with_alpn(&pin, &pinned_fact.record.address, alpn)) => {
                r.map_err(|_| anyhow::anyhow!("child dial timed out"))
                    .and_then(|inner| inner)
            }
        };
        let (tx, rx) = match pair_res {
            Ok(pair) => pair,
            Err(err) => {
                let outcome = classify_dial_error(&err, stop, cancel);
                {
                    let now = net.now();
                    let mut st = shared.lock().unwrap();
                    st.cooldowns.record_failure(
                        cfg.run_id,
                        to,
                        target_peer,
                        pinned_fact.record.epoch,
                        now,
                    );
                    st.commit_edge_score(
                        cfg.peer_scoring_enabled,
                        cfg.run_id,
                        to,
                        target_peer,
                        attempt,
                        outcome,
                        now,
                    );
                    st.last_failed_route.insert((cfg.run_id, to), target_peer);
                }
                last_err = err;
                continue;
            }
        };

        // Recompute remaining_ms IMMEDIATELY before writing Open (P1-26)!
        let rem_ms = remaining_ms(
            Duration::ZERO,
            deadline.saturating_duration_since(Instant::now()),
        );
        if rem_ms == 0 {
            return Err(ReserveEdgeError::TerminalAttempt(anyhow::anyhow!(
                "attempt deadline expired before Open transmission"
            )));
        }
        let edge_seq = net
            .next_edge_seq()
            .map_err(ReserveEdgeError::TerminalAttempt)?;
        let body = OpenBody {
            version: if cfg.guarded { 2 } else { 1 },
            attempt,
            pipeline: cfg.pipeline.digest(),
            contract: cfg.contract,
            client: EndpointRef {
                peer: net.peer_id(),
                incarnation: net.incarnation(),
                epoch: cfg.service_epoch,
            },
            server: EndpointRef {
                peer: target_peer,
                incarnation: pinned_fact.record.incarnation,
                epoch: pinned_fact.record.epoch,
            },
            edge_seq,
            from,
            to,
            stages: cfg.pipeline.stage_count(),
            batch,
            context,
            micros,
            window: offered_window,
            remaining_ms: rem_ms,
            targets_root,
            driver_epoch,
            driver_signature,
        };
        let edge = body
            .edge_digest()
            .map_err(ReserveEdgeError::TerminalAttempt)?;
        let open_ctrl = net
            .sign_open(body)
            .map_err(ReserveEdgeError::TerminalAttempt)?;

        let mut guard = PipeGuard::new(tx, rx);
        let mut tx_scratch = Vec::with_capacity(PIPELINE_SLOT_BYTES);
        let mut rx_scratch = vec![0u8; PIPELINE_SLOT_BYTES];
        if let Err(err) = write_control(
            guard.tx.as_mut().unwrap(),
            &open_ctrl,
            &mut tx_scratch,
            open_by,
            stop,
        )
        .await
        {
            let outcome = if stop.is_cancelled() || cancel.is_cancelled() {
                ScoreOutcome::NoChange
            } else {
                ScoreOutcome::TransientFailure
            };
            {
                let now = net.now();
                let mut st = shared.lock().unwrap();
                st.cooldowns.record_failure(
                    cfg.run_id,
                    to,
                    target_peer,
                    pinned_fact.record.epoch,
                    now,
                );
                st.commit_edge_score(
                    cfg.peer_scoring_enabled,
                    cfg.run_id,
                    to,
                    target_peer,
                    attempt,
                    outcome,
                    now,
                );
                st.last_failed_route.insert((cfg.run_id, to), target_peer);
            }
            // P1-21: Partial Open write may have been received by the peer; never hedge!
            return Err(ReserveEdgeError::TerminalAttempt(
                err.context("ambiguous_admission: write Open failed"),
            ));
        }

        // Expect either Admitted or definitive pre-data Reject with matched edge + clean EOF (P1-21).
        let first_reply = read_control_typed(
            guard.rx.as_mut().unwrap(),
            &mut rx_scratch,
            &mut tx_scratch,
            open_by,
            stop,
        )
        .await;
        match first_reply {
            Ok((Control::Admitted { edge: ack_edge }, _)) if ack_edge == edge => {}
            Ok((
                Control::Reject {
                    edge: rej_edge,
                    code,
                },
                _,
            )) => {
                let _ = guard.tx.as_mut().unwrap().finish();
                let eof_res = expect_eof_typed(guard.rx.as_mut().unwrap(), open_by, stop).await;
                if matches!(
                    code,
                    RejectCode::Busy
                        | RejectCode::Stale
                        | RejectCode::NoRoute
                        | RejectCode::Expired
                ) {
                    let mut st = shared.lock().unwrap();
                    st.cooldowns.record_failure(
                        cfg.run_id,
                        to,
                        target_peer,
                        pinned_fact.record.epoch,
                        net.now(),
                    );
                    st.last_failed_route.insert((cfg.run_id, to), target_peer);
                }
                // P1-21 & P0-2: Only a matched-edge Reject with clean EOF is a definitive
                // pre-admission refusal. Distinguish local cancellation/timeout from actual
                // mismatched-edge or trailing-bytes protocol violation!
                if rej_edge != edge || eof_res.is_err() {
                    let score_outcome = if rej_edge != edge {
                        guard.set_code(RESET_PROTOCOL);
                        ScoreOutcome::ProtocolViolation
                    } else {
                        match &eof_res {
                            Err(WireError::Protocol(_)) => {
                                guard.set_code(RESET_PROTOCOL);
                                ScoreOutcome::ProtocolViolation
                            }
                            Err(w) => w.score_outcome(),
                            Ok(()) => ScoreOutcome::NoChange,
                        }
                    };
                    if score_outcome != ScoreOutcome::NoChange {
                        let now = net.now();
                        let mut st = shared.lock().unwrap();
                        st.commit_edge_score(
                            cfg.peer_scoring_enabled,
                            cfg.run_id,
                            to,
                            target_peer,
                            attempt,
                            score_outcome,
                            now,
                        );
                    }
                    return Err(ReserveEdgeError::TerminalAttempt(anyhow::anyhow!(
                        "ambiguous_admission: mismatched edge or truncated Reject ({code:?})"
                    )));
                }
                guard.disarm();
                last_err = anyhow::anyhow!("child rejected opening with {code:?}");
                continue;
            }
            Ok((other, _)) => {
                guard.set_code(RESET_PROTOCOL);
                {
                    let now = net.now();
                    let mut st = shared.lock().unwrap();
                    st.cooldowns.record_failure(
                        cfg.run_id,
                        to,
                        target_peer,
                        pinned_fact.record.epoch,
                        now,
                    );
                    st.commit_edge_score(
                        cfg.peer_scoring_enabled,
                        cfg.run_id,
                        to,
                        target_peer,
                        attempt,
                        ScoreOutcome::ProtocolViolation,
                        now,
                    );
                    st.last_failed_route.insert((cfg.run_id, to), target_peer);
                }
                // P1-21: Ambiguous reply after Open; never hedge onto a second branch!
                return Err(ReserveEdgeError::TerminalAttempt(anyhow::anyhow!(
                    "ambiguous_admission: unexpected opening reply {other:?}"
                )));
            }
            Err(wire_err) => {
                let outcome = wire_err.score_outcome();
                if matches!(wire_err, WireError::Protocol(_)) {
                    guard.set_code(RESET_PROTOCOL);
                }
                {
                    let now = net.now();
                    let mut st = shared.lock().unwrap();
                    st.cooldowns.record_failure(
                        cfg.run_id,
                        to,
                        target_peer,
                        pinned_fact.record.epoch,
                        now,
                    );
                    st.commit_edge_score(
                        cfg.peer_scoring_enabled,
                        cfg.run_id,
                        to,
                        target_peer,
                        attempt,
                        outcome,
                        now,
                    );
                    st.last_failed_route.insert((cfg.run_id, to), target_peer);
                }
                // P1-21: Child may have already admitted Open before timeout/disconnect -> NEVER hedge!
                return Err(ReserveEdgeError::TerminalAttempt(
                    wire_err
                        .into_error()
                        .context("ambiguous_admission: opening reply lost or timed out"),
                ));
            }
        }

        // Once Admitted, parent makes no other candidate choice in this attempt (ADR 008 §3).
        let (ready_ctrl, _) = match read_control_typed(
            guard.rx.as_mut().unwrap(),
            &mut rx_scratch,
            &mut tx_scratch,
            deadline,
            stop,
        )
        .await
        {
            Ok(v) => v,
            Err(wire_err) => {
                let outcome = wire_err.score_outcome();
                if matches!(wire_err, WireError::Protocol(_)) {
                    guard.set_code(RESET_PROTOCOL);
                }
                let now = net.now();
                let mut st = shared.lock().unwrap();
                st.cooldowns.record_failure(
                    cfg.run_id,
                    to,
                    target_peer,
                    pinned_fact.record.epoch,
                    now,
                );
                st.commit_edge_score(
                    cfg.peer_scoring_enabled,
                    cfg.run_id,
                    to,
                    target_peer,
                    attempt,
                    outcome,
                    now,
                );
                st.last_failed_route.insert((cfg.run_id, to), target_peer);
                return Err(ReserveEdgeError::TerminalAttempt(wire_err.into_error()));
            }
        };
        match ready_ctrl {
            Control::Ready {
                edge: r_edge,
                end,
                window,
                path,
            } => {
                // P1-24: Enforce exact role interval width (`Partial(to)` MUST report `end == to + 1`).
                let end_valid = match pin.role {
                    ContactRole::Partial(k) => k == to && end == to + 1,
                    ContactRole::Full => end > to && end <= cfg.pipeline.stage_count(),
                    ContactRole::Observer => false,
                };
                if r_edge != edge || !end_valid || window < 1 || window > offered_window {
                    guard.set_code(RESET_PROTOCOL);
                    {
                        let now = net.now();
                        let mut st = shared.lock().unwrap();
                        st.commit_edge_score(
                            cfg.peer_scoring_enabled,
                            cfg.run_id,
                            to,
                            target_peer,
                            attempt,
                            ScoreOutcome::ProtocolViolation,
                            now,
                        );
                    }
                    return Err(ReserveEdgeError::TerminalAttempt(anyhow::anyhow!(
                        "invalid Ready fields from child (role={:?}, to={to}, end={end}, w={window})",
                        pin.role
                    )));
                }
                let transcript = EdgeTranscript::start(edge, path);
                return Ok(ConnectedChild {
                    guard,
                    _tx_lease: tx_lease,
                    _rx_lease: rx_lease,
                    _pin_guard: pin_guard,
                    _call_guard: call_guard,
                    _score_pin: score_pin,
                    peer: target_peer,
                    pin,
                    edge,
                    end,
                    window,
                    path,
                    transcript,
                    forward_digests: vec![None; usize::from(micros)],
                    tx_scratch,
                    rx_scratch,
                });
            }
            Control::Reject { code, .. } => {
                {
                    let mut st = shared.lock().unwrap();
                    st.cooldowns.record_failure(
                        cfg.run_id,
                        to,
                        target_peer,
                        pinned_fact.record.epoch,
                        net.now(),
                    );
                    st.last_failed_route.insert((cfg.run_id, to), target_peer);
                }
                let _ = guard.tx.as_mut().unwrap().finish();
                let _ = expect_eof_typed(guard.rx.as_mut().unwrap(), deadline, stop).await;
                guard.disarm();
                return Err(ReserveEdgeError::TerminalAttempt(anyhow::anyhow!(
                    "child rejected after admission: {code:?}"
                )));
            }
            other => {
                guard.set_code(RESET_PROTOCOL);
                {
                    let now = net.now();
                    let mut st = shared.lock().unwrap();
                    st.commit_edge_score(
                        cfg.peer_scoring_enabled,
                        cfg.run_id,
                        to,
                        target_peer,
                        attempt,
                        ScoreOutcome::ProtocolViolation,
                        now,
                    );
                }
                return Err(ReserveEdgeError::TerminalAttempt(anyhow::anyhow!(
                    "unexpected reply after Admitted: {other:?}"
                )));
            }
        }
    }

    Err(ReserveEdgeError::DefinitivePreAdmit(last_err))
}

/// Runs one complete optimizer attempt from the stage-0 driver (`Partial(0)` or fallback prefix)
/// across `0 -> ... -> S-1 -> ... -> 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn drive_attempt<N: PipelineNet, H: PipelineOwnerPort>(
    net: &N,
    cfg: &PipelineConfig,
    owner: &H,
    shared: &Arc<Mutex<PipelineSharedState>>,
    attempt_seq: u64,
    mut microbatches: MicrobatchSource,
    batch: u16,
    context: u32,
    offered_window: u16,
    stop: CancellationToken,
) -> std::result::Result<AttemptReport, DriveAttemptError> {
    if batch != cfg.batch || context != cfg.context {
        return Err(DriveAttemptError::Aborted(anyhow::anyhow!(
            "driver dimensions ({batch}, {context}) disagree with verified plan ({}, {})",
            cfg.batch,
            cfg.context
        )));
    }
    let micros = u16::try_from(microbatches.len())
        .map_err(|e| DriveAttemptError::Aborted(anyhow::Error::from(e)))?;
    if micros < 1 || batch < micros || !batch.is_multiple_of(micros) {
        return Err(DriveAttemptError::Aborted(anyhow::anyhow!(
            "invalid driver microbatch split"
        )));
    }
    let rows = batch / micros;
    let norm_tokens = u64::from(batch) * u64::from(context);
    let expected_valid = u64::from(rows) * u64::from(context);

    let attempt = Attempt {
        run: cfg.run_id,
        driver: net.peer_id(),
        incarnation: net.incarnation(),
        seq: attempt_seq,
    };
    let attempt_tag = hash_tagged(
        "attempt-tag",
        &[&postcard::to_allocvec(&attempt)
            .map_err(|e| DriveAttemptError::Aborted(anyhow::Error::from(e)))?],
    );

    // P1-5/9: Hash borrowed targets incrementally WITHOUT allocating full-batch microbatch vecs!
    let mut y_digests = Vec::with_capacity(usize::from(micros));
    for idx in 0..micros {
        let d = microbatches
            .target_digest(idx, expected_valid, cfg.vocab_size)
            .map_err(DriveAttemptError::Aborted)?;
        y_digests.push(d);
    }
    let targets_root =
        targets_root_digest(attempt, micros, &y_digests).map_err(DriveAttemptError::Aborted)?;
    let wire_version = if cfg.guarded { 2 } else { 1 };
    let intent_hash = crate::net::protocol::pipeline::intent_digest(
        wire_version,
        attempt,
        cfg.service_epoch,
        cfg.pipeline.digest(),
        cfg.contract,
        cfg.pipeline.stage_count(),
        batch,
        context,
        micros,
        targets_root,
    )
    .map_err(DriveAttemptError::Aborted)?;
    let driver_signature = net
        .sign_intent(intent_hash)
        .map_err(DriveAttemptError::Aborted)?;

    let deadline = Instant::now() + cfg.timeout;
    let cancel = AttemptCancel::child_of(&stop);
    let attempt_stop = cancel.token();
    let mut cancel_guard = AttemptCancelGuard::new(cancel.clone(), owner.clone());

    let (mut handle, mut w_local) = match owner_call(
        deadline,
        &attempt_stop,
        owner.begin_attempt(
            attempt,
            cfg.service_epoch,
            0,
            1,
            batch,
            context,
            micros,
            offered_window.min(cfg.max_window).min(micros),
            deadline,
            cancel.clone(),
        ),
    )
    .await
    {
        Ok(pair) => pair,
        Err(err) => {
            // P0-2: Keep cancel_guard ARMED on failed begin_attempt so any raced owner admission
            // is immediately cancelled & woken!
            return Err(DriveAttemptError::Aborted(err));
        }
    };

    // P1-22/23: For Partial(0), local interval is `[0, 1)`. For self-initiated Stage-0 Full
    // fallback, incrementally probe Partials ONLY at `local_end` and extend `[0, local_end)`
    // until a downstream Partial admits!
    let mut local_end: StageId = 1;
    let mut child = if !owner.is_fallback() {
        match reserve_child_edge(
            net,
            cfg,
            shared,
            attempt,
            cfg.service_epoch,
            driver_signature,
            0,
            batch,
            context,
            micros,
            w_local,
            targets_root,
            true,
            deadline,
            &cancel,
            owner.wake_callback(),
            &attempt_stop,
        )
        .await
        {
            Ok(c) => c,
            Err(err) => {
                let _ = owner.abort_attempt(handle).await;
                cancel_guard.disarm();
                return Err(DriveAttemptError::Aborted(err.into_error()));
            }
        }
    } else {
        loop {
            if local_end >= cfg.pipeline.stage_count() {
                let _ = owner.abort_attempt(handle).await;
                cancel_guard.disarm();
                return Err(DriveAttemptError::Aborted(anyhow::anyhow!(
                    "no_route: no downstream Partial available for stage-0 fallback prefix"
                )));
            }
            match reserve_child_edge(
                net,
                cfg,
                shared,
                attempt,
                cfg.service_epoch,
                driver_signature,
                local_end - 1,
                batch,
                context,
                micros,
                w_local,
                targets_root,
                false,
                deadline,
                &cancel,
                owner.wake_callback(),
                &attempt_stop,
            )
            .await
            {
                Ok(c) => break c,
                Err(ReserveEdgeError::DefinitivePreAdmit(_)) => {
                    if local_end + 1 >= cfg.pipeline.stage_count() {
                        let _ = owner.abort_attempt(handle).await;
                        cancel_guard.disarm();
                        return Err(DriveAttemptError::Aborted(anyhow::anyhow!(
                            "no_route: no downstream Partial available for stage-0 fallback prefix"
                        )));
                    }
                    match owner_call(deadline, &attempt_stop, owner.extend_fallback(handle)).await {
                        Ok((new_h, new_w)) => {
                            handle = new_h;
                            w_local = new_w;
                            local_end += 1;
                        }
                        Err(e) => {
                            let _ = owner.abort_attempt(handle).await;
                            cancel_guard.disarm();
                            return Err(DriveAttemptError::Aborted(e));
                        }
                    }
                }
                Err(ReserveEdgeError::TerminalAttempt(e)) => {
                    let _ = owner.abort_attempt(handle).await;
                    cancel_guard.disarm();
                    return Err(DriveAttemptError::Aborted(e));
                }
            }
        }
    };

    let cut_boundary = local_end - 1;
    let cut_width = match cfg.cut_width(cut_boundary) {
        Ok(w) => w,
        Err(e) => {
            let _ = owner.abort_attempt(handle).await;
            cancel_guard.disarm();
            return Err(DriveAttemptError::Aborted(e));
        }
    };
    let bwd_pop = CutPopulationKey {
        run_id: cfg.run_id,
        pipeline_digest: cfg.pipeline.digest(),
        boundary: cut_boundary,
        direction: CutDirection::Backward,
        rows,
        time: context,
        width: cut_width,
        norm_tokens,
    };
    let frozen_bwd: FrozenThresholds = shared.lock().unwrap().sentinel.freeze_thresholds(bwd_pop);
    let mut pending_samples: Vec<PendingCutSample> = Vec::with_capacity(usize::from(micros));

    let (targets_meta, hidden_meta, grad_meta, mut sched) = match (|| -> Result<_> {
        Ok((
            TensorMeta::targets(rows, context)?,
            TensorMeta::cut(TensorKind::HiddenF32, rows, context, cut_width)?,
            TensorMeta::cut(TensorKind::CutGradF32, rows, context, cut_width)?,
            WindowSchedule::new(micros, child.window)?,
        ))
    })() {
        Ok(v) => v,
        Err(e) => {
            let _ = owner.abort_attempt(handle).await;
            cancel_guard.disarm();
            return Err(DriveAttemptError::Aborted(e));
        }
    };
    let mut forward_bytes = 0u64;
    let mut backward_bytes = 0u64;
    let mut loss_sum_f64 = 0.0f64;
    let mut valid_total = 0u64;
    let mut prepared_reached = false;
    let mut commit_sent = false;
    let mut sent_decision_hash: Option<Digest> = None;

    let mut guard_rejected: Option<GuardRejectionReport> = None;
    let mut child_fault: Option<ScoreOutcome> = None;
    let run_result: Result<(f64, f64, f64, bool, u64, u64, Digest)> = async {
        while !sched.is_complete() {
            // Fill window: ascending i (slice each microbatch ON DEMAND after reservation, P1-5/9).
            while let Some(i) = sched.expected_forward() {
                ensure!(
                    !net.is_banned(&child.peer) && net.check_pin(&child.pin),
                    "downstream peer banned or invalidated during fill"
                );
                owner_call(deadline, &attempt_stop, owner.reserve_slot(handle, i)).await?;
                let (x_ids, y_u32) = microbatches.take_microbatch(i, cfg.vocab_size)?;
                let (PortForwardOut::Hidden(hidden), _) = owner_call(
                    deadline,
                    &attempt_stop,
                    owner.forward_or_loss(
                        handle,
                        i,
                        OwnedStageInput::Tokens {
                            ids: x_ids,
                            rows,
                            time: context,
                        },
                        Vec::new(),
                    ),
                )
                .await?
                else {
                    bail!("stage 0 unexpectedly returned Terminal");
                };
                let req = Control::ForwardReq {
                    edge: child.edge,
                    i,
                    targets: targets_meta,
                    hidden: hidden_meta,
                };
                let ctrl_h = match write_control(
                    child.guard.tx.as_mut().unwrap(),
                    &req,
                    &mut child.tx_scratch,
                    deadline,
                    &attempt_stop,
                )
                .await
                {
                    Ok(h) => h,
                    Err(e) => {
                        if !attempt_stop.is_cancelled() {
                            child_fault = Some(ScoreOutcome::TransientFailure);
                        }
                        return Err(e);
                    }
                };
                let (t_dig, t_bytes) = match write_targets_tensor(
                    child.guard.tx.as_mut().unwrap(),
                    net.budget(),
                    ctrl_h,
                    &targets_meta,
                    &y_u32,
                    &mut child.tx_scratch,
                    deadline,
                    &attempt_stop,
                )
                .await
                {
                    Ok(v) => v,
                    Err(e) => {
                        if !attempt_stop.is_cancelled() {
                            child_fault = Some(ScoreOutcome::TransientFailure);
                        }
                        return Err(e);
                    }
                };
                let (h_dig, h_bytes) = match write_cut_tensor(
                    child.guard.tx.as_mut().unwrap(),
                    net.budget(),
                    ctrl_h,
                    &hidden_meta,
                    &hidden,
                    CutDirection::Forward,
                    norm_tokens,
                    &mut child.tx_scratch,
                    deadline,
                    &attempt_stop,
                )
                .await
                {
                    Ok(v) => v,
                    Err(e) => {
                        if !attempt_stop.is_cancelled() {
                            child_fault = Some(ScoreOutcome::TransientFailure);
                        }
                        return Err(e);
                    }
                };
                forward_bytes += t_bytes + h_bytes;
                let fwd_item = item_digest(ctrl_h, &[t_dig, h_dig]);
                child.forward_digests[usize::from(i)] = Some(fwd_item);
                child.transcript.advance(fwd_item);
                sched.record_forward(i)?;
            }

            // Drain window: ascending i.
            while let Some(i) = sched.expected_backward() {
                ensure!(
                    !net.is_banned(&child.peer) && net.check_pin(&child.pin),
                    "downstream peer banned or invalidated during drain"
                );
                let (ctrl, ctrl_h) = match read_control_typed(
                    child.guard.rx.as_mut().unwrap(),
                    &mut child.rx_scratch,
                    &mut child.tx_scratch,
                    deadline,
                    &attempt_stop,
                )
                .await
                {
                    Ok(v) => v,
                    Err(w) => {
                        if matches!(w, WireError::Protocol(_)) {
                            child.guard.set_code(RESET_PROTOCOL);
                        }
                        let out = w.score_outcome();
                        if out != ScoreOutcome::NoChange {
                            child_fault = Some(out);
                        }
                        return Err(w.into_error());
                    }
                };
                let Control::BackwardResp {
                    edge,
                    i: wire_i,
                    forward,
                    loss_bits,
                    valid,
                    grad,
                } = ctrl
                else {
                    child.guard.set_code(RESET_PROTOCOL);
                    child_fault = Some(ScoreOutcome::ProtocolViolation);
                    bail!("expected BackwardResp, got {ctrl:?}");
                };
                let bad_ctrl = edge != child.edge
                    || wire_i != i
                    || Some(forward) != child.forward_digests[usize::from(i)]
                    || valid != expected_valid
                    || grad
                        .validate(TensorKind::CutGradF32, rows, context, cut_width)
                        .is_err()
                    || check_ce_envelope(
                        f64::from(f32::from_bits(loss_bits)) / (expected_valid as f64),
                    )
                    .is_err();
                if bad_ctrl {
                    child.guard.set_code(RESET_PROTOCOL);
                    child_fault = Some(ScoreOutcome::ProtocolViolation);
                    let acc = {
                        shared.lock().unwrap().sentinel.record_protocol_violation(
                            cfg.run_id,
                            cut_boundary,
                            CutDirection::Backward,
                            child.peer,
                            child.edge,
                            attempt_tag,
                            i,
                        )
                    };
                    if let Some(a) = acc {
                        net.accuse(a);
                    }
                    bail!("invalid BackwardResp control on item {i}");
                }
                let loss = f32::from_bits(loss_bits);
                if !(loss.is_finite() && loss >= 0.0) {
                    child.guard.set_code(RESET_PROTOCOL);
                    child_fault = Some(ScoreOutcome::ProtocolViolation);
                    bail!("invalid backward loss");
                }

                let body = match read_cut_tensor(
                    child.guard.rx.as_mut().unwrap(),
                    ctrl_h,
                    &grad_meta,
                    CutDirection::Backward,
                    norm_tokens,
                    &mut child.rx_scratch,
                    deadline,
                    &attempt_stop,
                )
                .await
                {
                    Ok(b) => b,
                    Err(e) => {
                        if !attempt_stop.is_cancelled() {
                            let msg = e.to_string();
                            child_fault =
                                Some(if msg.contains("mismatch") || msg.contains("malformed") {
                                    child.guard.set_code(RESET_PROTOCOL);
                                    ScoreOutcome::ProtocolViolation
                                } else {
                                    ScoreOutcome::TransientFailure
                                });
                        }
                        return Err(e);
                    }
                };
                backward_bytes += body.bytes;
                let features_res = if body.had_non_finite_word {
                    Err(anyhow::anyhow!("non-finite cut gradient word"))
                } else {
                    body.stats.finish()
                };
                let gate = {
                    shared.lock().unwrap().sentinel.screen_cut(
                        bwd_pop,
                        child.peer,
                        child.edge,
                        attempt_tag,
                        i,
                        &frozen_bwd,
                        features_res,
                    )
                };
                if let Some(acc) = gate.accusation {
                    net.accuse(acc);
                }
                if !gate.accept {
                    child.guard.set_code(RESET_GATED);
                    child_fault = Some(ScoreOutcome::SentinelRejection);
                    {
                        let now = net.now();
                        let mut st = shared.lock().unwrap();
                        st.cooldowns.record_sentinel_quarantine(
                            cfg.run_id,
                            local_end,
                            child.peer,
                            child.pin.epoch,
                            now,
                        );
                        st.last_failed_route
                            .insert((cfg.run_id, local_end), child.peer);
                    }
                    bail!("sentinel_rejected: backward cut gradient rejected on item {i}");
                }
                if !gate.adaptive_flagged
                    && let Some(f) = gate.features
                {
                    pending_samples.push(PendingCutSample {
                        item: i,
                        population: bwd_pop,
                        peer: child.peer,
                        features: f.features,
                        is_zero: f.rms == 0.0,
                    });
                }

                let bwd_item = item_digest(ctrl_h, &[body.trailer]);
                child.transcript.advance(bwd_item);
                let (prev, _) = owner_call(
                    deadline,
                    &attempt_stop,
                    owner.backward_item(handle, i, body.values),
                )
                .await?;
                ensure!(
                    prev.is_none(),
                    "stage 0 backward unexpectedly returned cut grad"
                );
                loss_sum_f64 += f64::from(loss);
                valid_total += valid;
                sched.record_backward(i)?;
            }
        }

        // Receive child Prepared and enforce EXACT ordered f64 loss equality (P1-19)!
        let (prep_ctrl, prep_hash) = match read_control_typed(
            child.guard.rx.as_mut().unwrap(),
            &mut child.rx_scratch,
            &mut child.tx_scratch,
            deadline,
            &attempt_stop,
        )
        .await
        {
            Ok(v) => v,
            Err(w) => {
                if matches!(w, WireError::Protocol(_)) {
                    child.guard.set_code(RESET_PROTOCOL);
                }
                let out = w.score_outcome();
                if out != ScoreOutcome::NoChange {
                    child_fault = Some(out);
                }
                return Err(w.into_error());
            }
        };
        let Control::Prepared {
            edge,
            path,
            transcript,
            child: _,
            suffix,
            loss_bits,
            valid,
        } = prep_ctrl
        else {
            child.guard.set_code(RESET_PROTOCOL);
            child_fault = Some(ScoreOutcome::ProtocolViolation);
            bail!("expected Prepared, got {prep_ctrl:?}");
        };
        let wire_loss_sum = f64::from_bits(loss_bits);
        if edge != child.edge
            || path != child.path
            || transcript != child.transcript.digest()
            || valid != norm_tokens
            || valid != valid_total
            || !wire_loss_sum.is_finite()
            || loss_bits != loss_sum_f64.to_bits()
        {
            child.guard.set_code(RESET_PROTOCOL);
            child_fault = Some(ScoreOutcome::ProtocolViolation);
            bail!("Prepared binding or canonical loss mismatch at driver");
        }
        let mean_loss = wire_loss_sum / (norm_tokens as f64);
        check_ce_envelope(mean_loss)?;

        let local_summary = owner_call(deadline, &attempt_stop, owner.prepare_step(handle)).await?;
        prepared_reached = true;
        let total = local_summary.combine(&suffix)?;
        ensure!(
            total.first == 0
                && total.end == cfg.pipeline.stage_count()
                && total.params == cfg.total_params,
            "combined total summary mismatch at driver"
        );
        let global_norm = total.norm()?;
        let scale = total.clip_scale()?;

        let active_stage = match (cfg.role, cfg.stage_generation) {
            (ContactRole::Partial(k), Some(gen_id)) => Some((cfg.run_id, k, gen_id)),
            _ => None,
        };
        let commit_prepared_binding = if cfg.guarded {
            // ADR 011 §8.5–8.6: Driver validates global + local candidate BEFORE CheckUpdate!
            match owner_call(
                deadline,
                &attempt_stop,
                owner.check_guard_step(handle, scale, global_norm, mean_loss, true),
            )
            .await?
            {
                GuardCheckOutcome::Ready => {}
                GuardCheckOutcome::Rejected { report, .. } => {
                    // P0-08: Deliver AbortGuard bounded by 1s using a fresh token (not cancelled
                    // by commit revocation) so downstream cleanly releases candidate storage!
                    let rej_stop = CancellationToken::new();
                    let abort_ctrl = Control::AbortGuard {
                        edge: child.edge,
                        binding: prep_hash,
                        reason: report.reason,
                    };
                    let _ = write_control(
                        child.guard.tx.as_mut().unwrap(),
                        &abort_ctrl,
                        &mut child.tx_scratch,
                        deadline.min(Instant::now() + Duration::from_secs(1)),
                        &rej_stop,
                    )
                    .await;
                    child.guard.finish_and_flush_tx(deadline).await;
                    guard_rejected = Some(report);
                    bail!("guard_rejected: local driver guard rejected attempt");
                }
            }
            let check_ctrl = Control::CheckUpdate {
                edge: child.edge,
                prepared: prep_hash,
                prefix: local_summary,
                total,
                scale_bits: scale.to_bits(),
                loss_bits,
                valid: norm_tokens,
            };
            let check_hash = write_control(
                child.guard.tx.as_mut().unwrap(),
                &check_ctrl,
                &mut child.tx_scratch,
                deadline,
                &attempt_stop,
            )
            .await?;
            let (guard_resp, guard_resp_hash) = read_control(
                child.guard.rx.as_mut().unwrap(),
                &mut child.rx_scratch,
                &mut child.tx_scratch,
                deadline,
                &attempt_stop,
            )
            .await?;
            match guard_resp {
                Control::GuardReady {
                    edge: gr_edge,
                    check: gr_check,
                    child: _,
                    end: gr_end,
                } => {
                    ensure!(
                        gr_edge == child.edge && gr_check == check_hash && gr_end == child.end,
                        "GuardReady binding mismatch at driver"
                    );
                    guard_commit_binding(prep_hash, check_hash, guard_resp_hash)
                }
                Control::GuardRejected {
                    edge: r_edge,
                    binding: r_binding,
                    stage: r_stage,
                    reason: r_reason,
                    source: r_source,
                    component: r_comp,
                    observed_bits,
                    median_bits,
                    mad_bits,
                    threshold_bits,
                } => {
                    ensure!(
                        r_edge == child.edge && r_binding == check_hash,
                        "GuardRejected binding mismatch at driver"
                    );
                    // P0-09: Reject out-of-suffix stage claims and non-finite scalar payloads!
                    ensure!(
                        r_stage >= 1 && r_stage < cfg.pipeline.stage_count(),
                        "GuardRejected stage {r_stage} outside authenticated downstream suffix"
                    );
                    let finite_opt = |b: Option<u64>| -> Option<f64> {
                        b.map(f64::from_bits).filter(|v| v.is_finite())
                    };
                    guard_rejected = Some(GuardRejectionReport {
                        stage: r_stage,
                        reason: r_reason,
                        source: r_source,
                        component: r_comp,
                        component_name: None,
                        mean_loss: mean_loss.is_finite().then_some(mean_loss),
                        global_grad_norm: global_norm.is_finite().then_some(global_norm),
                        observed: finite_opt(observed_bits),
                        median: finite_opt(median_bits),
                        mad: finite_opt(mad_bits),
                        threshold: finite_opt(threshold_bits),
                        existing_weights_unsafe: false,
                        local_origin: false,
                        consecutive_rejections: 0,
                        recovery_tier: 1,
                        local_healthy: false,
                        fail_closed: false,
                    });
                    bail!("guard_rejected: downstream stage {r_stage} rejected candidate");
                }
                other => {
                    child.guard.set_code(RESET_PROTOCOL);
                    child_fault = Some(ScoreOutcome::ProtocolViolation);
                    bail!("expected GuardReady or GuardRejected, got {other:?}");
                }
            }
        } else {
            // Unguarded `/1`: stage scaled gradients locally BEFORE transmitting Commit.
            owner_call(deadline, &attempt_stop, owner.scale_step(handle, scale)).await?;
            prep_hash
        };
        let writer_dl =
            owner_call(deadline, &attempt_stop, owner.mark_commit_started(handle)).await?;
        // P0-4: Reauthorize IMMEDIATELY before downstream Commit transmission (including exact
        // pinned generation ID AND active SPARTA writer-grace deadline)!
        net.authorize_commit_atomic(
            &[child.pin],
            None,
            active_stage,
            deadline,
            writer_dl,
            &attempt_stop,
            &cancel,
            false,
            &mut || Ok(()),
        )?;

        let commit_ctrl = Control::Commit {
            edge: child.edge,
            prepared: commit_prepared_binding,
            prefix: local_summary,
            total,
            scale_bits: scale.to_bits(),
        };
        commit_sent = true;
        let decision_hash = match write_control(
            child.guard.tx.as_mut().unwrap(),
            &commit_ctrl,
            &mut child.tx_scratch,
            deadline,
            &attempt_stop,
        )
        .await
        {
            Ok(h) => h,
            Err(e) => {
                if !attempt_stop.is_cancelled() {
                    child_fault = Some(ScoreOutcome::TransientFailure);
                }
                return Err(e);
            }
        };
        sent_decision_hash = Some(decision_hash);
        child.guard.tx.as_mut().unwrap().finish()?;

        // Await child Applied + clean EOF before committing stage 0.
        let (app_ctrl, _) = match read_control_typed(
            child.guard.rx.as_mut().unwrap(),
            &mut child.rx_scratch,
            &mut child.tx_scratch,
            deadline,
            &attempt_stop,
        )
        .await
        {
            Ok(v) => v,
            Err(w) => {
                if matches!(w, WireError::Protocol(_)) {
                    child.guard.set_code(RESET_PROTOCOL);
                }
                let out = w.score_outcome();
                if out != ScoreOutcome::NoChange {
                    child_fault = Some(out);
                }
                return Err(w.into_error());
            }
        };
        if let Err(w) =
            expect_eof_typed(child.guard.rx.as_mut().unwrap(), deadline, &attempt_stop).await
        {
            if matches!(w, WireError::Protocol(_)) {
                child.guard.set_code(RESET_PROTOCOL);
            }
            let out = w.score_outcome();
            if out != ScoreOutcome::NoChange {
                child_fault = Some(out);
            }
            return Err(w.into_error());
        }
        let Control::Applied {
            edge: app_edge,
            decision,
            child: _,
            end,
            updated,
            param_version: remote_ver,
        } = app_ctrl
        else {
            child.guard.set_code(RESET_PROTOCOL);
            child_fault = Some(ScoreOutcome::ProtocolViolation);
            bail!("expected Applied, got {app_ctrl:?}");
        };
        if app_edge != child.edge || decision != decision_hash || end != child.end {
            child.guard.set_code(RESET_PROTOCOL);
            child_fault = Some(ScoreOutcome::ProtocolViolation);
            bail!("Applied receipt binding mismatch");
        }
        // P1-24: Enforce valid param_version bounds on committed receipts (cold init starts at 1).
        let ver_valid = match child.pin.role {
            ContactRole::Partial(_) => updated && (2..u64::MAX).contains(&remote_ver),
            ContactRole::Full => !updated && remote_ver == 0,
            ContactRole::Observer => false,
        };
        if !ver_valid {
            child.guard.set_code(RESET_PROTOCOL);
            child_fault = Some(ScoreOutcome::ProtocolViolation);
            bail!("invalid Applied receipt role/param_version from downstream");
        }
        child.guard.disarm();

        // P0-4: Atomic linearization point transitioning `cancel.permit` Pending -> Committing
        // inside ONE `(commit_lock, active_generations, service, org, permit)` transaction!
        let pin_c = child.pin;
        let net_c = net.clone();
        let stop_c = attempt_stop.clone();
        let cancel_c = cancel.clone();
        let auth: AuthorizeCommit = Box::new(move |writer_dl, on_auth| {
            net_c.authorize_commit_atomic(
                &[pin_c],
                None,
                active_stage,
                deadline,
                writer_dl,
                &stop_c,
                &cancel_c,
                true,
                on_auth,
            )
        });
        let (local_updated, param_version, credit_tokens) =
            owner.commit_or_finish(handle, auth).await?;
        if cfg.guarded && local_updated {
            let _ = owner.record_guard_committed(mean_loss, global_norm).await;
        }
        Ok((
            mean_loss,
            global_norm,
            scale,
            local_updated,
            param_version,
            credit_tokens,
            decision_hash,
        ))
    }
    .await;

    match run_result {
        Ok((
            mean_loss,
            global_norm,
            clip_scale,
            local_updated,
            param_version,
            credit_tokens,
            decision_hash,
        )) => {
            cancel_guard.disarm();
            {
                let now = net.now();
                let mut st = shared.lock().unwrap();
                st.cooldowns
                    .record_success(cfg.run_id, local_end, child.peer, child.pin.epoch);
                st.commit_edge_score(
                    cfg.peer_scoring_enabled,
                    cfg.run_id,
                    local_end,
                    child.peer,
                    attempt,
                    ScoreOutcome::Success,
                    now,
                );
                if st.last_failed_route.get(&(cfg.run_id, local_end)) == Some(&child.peer) {
                    st.last_failed_route.remove(&(cfg.run_id, local_end));
                }
                st.sentinel.commit_clean_attempt(
                    pending_samples,
                    &[(child.peer, cut_boundary, CutDirection::Backward)],
                );
            }
            Ok(AttemptReport {
                attempt,
                window: child.window,
                micros,
                mean_loss: Some(mean_loss),
                global_norm: Some(global_norm),
                clip_scale: Some(clip_scale),
                local_updated,
                param_version,
                credit_tokens,
                commit_unknown: false,
                prepared_reached,
                applied_delivered: true,
                forward_bytes,
                backward_bytes,
                downstream_peer: Some(child.peer),
                incoming_edge: None,
                outgoing_edge: Some(child.edge),
                incoming_decision: None,
                outgoing_decision: Some(decision_hash),
                interval: (0, local_end),
            })
        }
        Err(err) => {
            let _ = owner.abort_attempt(handle).await;
            cancel_guard.disarm();
            if let Some(report) = guard_rejected {
                return Err(DriveAttemptError::GuardRejected {
                    report: Box::new(report),
                });
            }
            // P1-24 & P0-3: Use typed `child_fault` captured BEFORE owner cleanup (which cancels
            // `attempt_stop`), eliminating string matching and cleanup-induced masking!
            let now = net.now();
            let mut st = shared.lock().unwrap();
            if child_fault != Some(ScoreOutcome::SentinelRejection) {
                st.cooldowns.record_failure(
                    cfg.run_id,
                    local_end,
                    child.peer,
                    child.pin.epoch,
                    now,
                );
                st.last_failed_route
                    .insert((cfg.run_id, local_end), child.peer);
            }
            if let Some(outcome) = child_fault {
                st.commit_edge_score(
                    cfg.peer_scoring_enabled,
                    cfg.run_id,
                    local_end,
                    child.peer,
                    attempt,
                    outcome,
                    now,
                );
            }
            drop(st);
            if commit_sent {
                // P0-6: Return typed Uncertain with complete AttemptReport (zero string matching)!
                return Err(DriveAttemptError::Uncertain {
                    report: Box::new(AttemptReport {
                        attempt,
                        window: child.window,
                        micros,
                        mean_loss: None,
                        global_norm: None,
                        clip_scale: None,
                        local_updated: false,
                        param_version: 0,
                        credit_tokens: 0,
                        commit_unknown: true,
                        prepared_reached,
                        applied_delivered: false,
                        forward_bytes,
                        backward_bytes,
                        downstream_peer: Some(child.peer),
                        incoming_edge: None,
                        outgoing_edge: Some(child.edge),
                        incoming_decision: None,
                        outgoing_decision: sent_decision_hash,
                        interval: (0, local_end),
                    }),
                    error: err.context("commit_unknown: downstream decision already transmitted"),
                });
            }
            Err(DriveAttemptError::Aborted(err))
        }
    }
}

/// Serves one inbound `agora/pipeline/1` stream from stage `k` to stage `k + 1` (Partial or Fallback).
///
/// Accepts optional pre-reserved `(PipelineTx, PipelineRx)` scratch leases acquired BEFORE
/// `accept_bi()` (P1-31); if `None` (e.g. simulator), reserves them up front before reading.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn serve_edge<N: PipelineNet, H: PipelineOwnerPort>(
    net: &N,
    cfg: &PipelineConfig,
    owner: &H,
    shared: &Arc<Mutex<PipelineSharedState>>,
    remote: PeerId,
    tx: N::Send,
    rx: N::Recv,
    pre_reserved: Option<(Lease, Lease)>,
    accept_time_opt: Option<Instant>,
    stop: CancellationToken,
) -> std::result::Result<AttemptReport, ServeEdgeError> {
    let mut guard = PipeGuard::new(tx, rx);
    if stop.is_cancelled() || net.is_banned(&remote) {
        guard.set_code(if net.is_banned(&remote) {
            RESET_BANNED
        } else {
            RESET_CANCELLED
        });
        return Err(ServeEdgeError::Aborted(anyhow::anyhow!(
            "rejected incoming pipeline stream from banned or stopped peer"
        )));
    }

    let (_tx_lease, _rx_lease) = match pre_reserved {
        Some(pair) => pair,
        None => {
            let Some(pair) = net
                .budget()
                .try_reserve_pipeline_pair()
                .map_err(ServeEdgeError::Aborted)?
            else {
                guard.set_code(RESET_OVERLOADED);
                return Err(ServeEdgeError::Aborted(anyhow::anyhow!(
                    "budget_full: pipeline scratch slots exhausted on serve_edge"
                )));
            };
            pair
        }
    };
    let mut rx_scratch = vec![0u8; PIPELINE_SLOT_BYTES];
    let mut tx_scratch = Vec::with_capacity(PIPELINE_SLOT_BYTES);

    // P1-26: Anchor ALL opening & attempt deadlines to `accept_time` (captured BEFORE accept_bi)
    // so opening delays NEVER renew the receiver's local timeout budget!
    let accept_time = accept_time_opt.unwrap_or_else(Instant::now);
    let open_by = accept_time + OPENING_CAP.min(cfg.timeout);
    let (open_ctrl, _) = match read_control_typed(
        guard.rx.as_mut().unwrap(),
        &mut rx_scratch,
        &mut tx_scratch,
        open_by,
        &stop,
    )
    .await
    {
        Ok(v) => v,
        Err(w) => {
            if matches!(w, WireError::Protocol(_)) {
                guard.set_code(RESET_PROTOCOL);
                if cfg.peer_scoring_enabled
                    && let ContactRole::Partial(k) = cfg.role
                    && k > 0
                {
                    let now = net.now();
                    shared.lock().unwrap().scores.record(
                        ScoreKey {
                            run_id: cfg.run_id,
                            stage_id: k - 1,
                            peer: remote,
                            service: ServiceKind::PipelineEdge,
                        },
                        ScoreOutcome::ProtocolViolation,
                        now,
                    );
                }
            }
            return Err(ServeEdgeError::Aborted(w.into_error()));
        }
    };
    // P1-26: Capture receipt instant BEFORE proof/Ed25519 verification so auth latency NEVER
    // extends the sender's advertised `remaining_ms` budget!
    let open_received_at = Instant::now();

    let expected_wire_ver = if cfg.guarded { 2 } else { 1 };
    let edge = match net.check_open_version(remote, &open_ctrl, expected_wire_ver) {
        Ok(e) => e,
        Err(err) => {
            let _ = write_control(
                guard.tx.as_mut().unwrap(),
                &Control::Reject {
                    edge: [0; 32],
                    code: RejectCode::Invalid,
                },
                &mut tx_scratch,
                open_by,
                &stop,
            )
            .await;
            let _ = guard.tx.as_mut().unwrap().finish();
            guard.set_code(RESET_PROTOCOL);
            if cfg.peer_scoring_enabled
                && let ContactRole::Partial(k) = cfg.role
                && k > 0
            {
                let now = net.now();
                shared.lock().unwrap().scores.record(
                    ScoreKey {
                        run_id: cfg.run_id,
                        stage_id: k - 1,
                        peer: remote,
                        service: ServiceKind::PipelineEdge,
                    },
                    ScoreOutcome::ProtocolViolation,
                    now,
                );
            }
            return Err(ServeEdgeError::Aborted(err));
        }
    };
    let Control::Open { body, .. } = open_ctrl else {
        unreachable!()
    };

    // Helper for clean pre-data refusal + FIN + peer ACK using reserved tx_scratch.
    // Returns `true` ONLY when Reject, FIN, and peer ACK all succeeded cleanly.
    async fn send_reject<S: SendHalf>(
        tx: &mut S,
        edge: Digest,
        code: RejectCode,
        tx_scratch: &mut Vec<u8>,
        by: Instant,
        stop: &CancellationToken,
    ) -> bool {
        if write_control(tx, &Control::Reject { edge, code }, tx_scratch, by, stop)
            .await
            .is_ok()
        {
            finish_and_ack(tx, by, stop).await.is_ok()
        } else {
            false
        }
    }

    // Validate local run compatibility, verified plan (batch, context) (P1-20), role, and epoch.
    let expected_stage_ok = match cfg.role {
        ContactRole::Partial(k) => body.to == k,
        ContactRole::Full => body.to > 0 && body.to < cfg.pipeline.stage_count(),
        ContactRole::Observer => false,
    };
    if !expected_stage_ok
        || body.attempt.run != cfg.run_id
        || body.pipeline != cfg.pipeline.digest()
        || body.contract != cfg.contract
        || body.stages != cfg.pipeline.stage_count()
        || body.batch != cfg.batch
        || body.context != cfg.context
        || body.server.incarnation != net.incarnation()
        || body.server.epoch != cfg.service_epoch
    {
        if send_reject(
            guard.tx.as_mut().unwrap(),
            edge,
            RejectCode::Incompatible,
            &mut tx_scratch,
            open_by,
            &stop,
        )
        .await
        {
            guard.disarm();
        }
        return Err(ServeEdgeError::Aborted(anyhow::anyhow!(
            "incompatible pipeline Open request"
        )));
    }

    // Verify driver Ed25519 signature over intent digest BEFORE touching replay guard.
    let intent_hash = body.intent_digest().map_err(ServeEdgeError::Aborted)?;
    if let Err(err) = net.verify_intent(body.attempt.driver, intent_hash, body.driver_signature) {
        let _ = send_reject(
            guard.tx.as_mut().unwrap(),
            edge,
            RejectCode::Invalid,
            &mut tx_scratch,
            open_by,
            &stop,
        )
        .await;
        guard.set_code(RESET_PROTOCOL);
        if cfg.peer_scoring_enabled {
            let now = net.now();
            shared.lock().unwrap().commit_edge_score(
                true,
                cfg.run_id,
                body.from,
                remote,
                body.attempt,
                ScoreOutcome::ProtocolViolation,
                now,
            );
        }
        return Err(ServeEdgeError::Aborted(err));
    }

    // P1-26: Cap the attempt deadline by the original `accept_time + cfg.timeout` AND the
    // advertised remaining budget measured from `open_received_at` (before auth verification)!
    let now_inst = Instant::now();
    let deadline = (accept_time + cfg.timeout)
        .min(open_received_at + Duration::from_millis(u64::from(body.remaining_ms)));
    let machine_deadline = net
        .now()
        .saturating_add(deadline.saturating_duration_since(now_inst));
    let cancel = AttemptCancel::child_of(&stop);
    let attempt_stop = cancel.token();
    let mut cancel_guard = AttemptCancelGuard::new(cancel.clone(), owner.clone());

    // P0-5 + P2-2: Atomically verify ban, freshness, full `matches_run(...)`, acquire pins, AND
    // register revocation cancellation latches for BOTH client & driver!
    let client_acquired =
        RoutePinGuard::acquire_eligible(net, cfg, body.client.peer, &cancel, owner.wake_callback());
    let driver_acquired = RoutePinGuard::acquire_eligible(
        net,
        cfg,
        body.attempt.driver,
        &cancel,
        owner.wake_callback(),
    );
    let (client_pin, driver_pin, _client_pin_guard, _driver_pin_guard) =
        match (client_acquired, driver_acquired) {
            (Some((cpg, cf)), Some((dpg, df)))
                if cf.record.incarnation == body.client.incarnation
                    && cf.record.epoch == body.client.epoch
                    && df.record.incarnation == body.attempt.incarnation
                    && df.record.epoch == body.driver_epoch
                    && cf.record.can_call_from(body.from)
                    && df.record.can_drive() =>
            {
                (cpg.pin(), dpg.pin(), cpg, dpg)
            }
            _ => {
                if send_reject(
                    guard.tx.as_mut().unwrap(),
                    edge,
                    RejectCode::Stale,
                    &mut tx_scratch,
                    open_by,
                    &stop,
                )
                .await
                {
                    guard.disarm();
                }
                cancel_guard.disarm();
                return Err(ServeEdgeError::Aborted(anyhow::anyhow!(
                    "stale or unadvertised client/driver identity in Open"
                )));
            }
        };

    // P1-21 + P1-24 + P0-11: Check inbound forward quarantine, ADR 012 §5 inbound score class,
    // single-admitted slot, and replay check WITHOUT advancing replay marks yet!
    let inbound_score_key = ScoreKey {
        run_id: cfg.run_id,
        stage_id: body.from,
        peer: remote,
        service: ServiceKind::PipelineEdge,
    };
    let pre_reject = {
        let now = net.now();
        let mut st = shared.lock().unwrap();
        if st
            .cooldowns
            .is_cooling(cfg.run_id, body.from, remote, client_pin.epoch, now)
        {
            Some((
                RejectCode::Busy,
                "quarantined: upstream sender under local SENTINEL quarantine",
            ))
        } else if cfg.peer_scoring_enabled
            && matches!(
                st.scores.classify(inbound_score_key, now),
                ScoreClass::Graylisted | ScoreClass::Choked
            )
        {
            Some((
                RejectCode::Busy,
                "score_refused: upstream caller choked or graylisted on PipelineEdge",
            ))
        } else if st.incoming_admitted >= 1 || st.active_callers.contains(&remote) {
            Some((RejectCode::Busy, "busy: incoming pipeline slot occupied"))
        } else if st.replay.check(&body, cfg.service_epoch).is_err() {
            Some((RejectCode::Stale, "stale edge_seq or attempt.seq in Open"))
        } else {
            None
        }
    };
    if let Some((code, reason)) = pre_reject {
        if send_reject(
            guard.tx.as_mut().unwrap(),
            edge,
            code,
            &mut tx_scratch,
            open_by,
            &stop,
        )
        .await
        {
            guard.disarm();
        }
        cancel_guard.disarm();
        return Err(ServeEdgeError::Aborted(anyhow::anyhow!("{reason}")));
    }

    // Reserve incoming slot BEFORE calling owner so concurrent arrivals cannot race,
    // without advancing `replay` until owner admission succeeds (P1-21)!
    struct IncomingSlotGuard {
        shared: Arc<Mutex<PipelineSharedState>>,
        remote: PeerId,
    }
    impl Drop for IncomingSlotGuard {
        fn drop(&mut self) {
            let mut st = self.shared.lock().unwrap();
            st.incoming_admitted = st.incoming_admitted.saturating_sub(1);
            st.active_callers.remove(&self.remote);
        }
    }
    let slot_reserved = {
        let now = net.now();
        let mut st = shared.lock().unwrap();
        let score_ok = !cfg.peer_scoring_enabled
            || st.scores.classify(inbound_score_key, now) == ScoreClass::Accept;
        if !score_ok
            || st.incoming_admitted >= 1
            || st.active_callers.contains(&remote)
            || st.replay.check(&body, cfg.service_epoch).is_err()
        {
            false
        } else {
            st.incoming_admitted += 1;
            st.active_callers.insert(remote);
            true
        }
    };
    if !slot_reserved {
        if send_reject(
            guard.tx.as_mut().unwrap(),
            edge,
            RejectCode::Busy,
            &mut tx_scratch,
            open_by,
            &stop,
        )
        .await
        {
            guard.disarm();
        }
        cancel_guard.disarm();
        return Err(ServeEdgeError::Aborted(anyhow::anyhow!(
            "race during admission"
        )));
    }
    let _slot_guard = IncomingSlotGuard {
        shared: shared.clone(),
        remote,
    };
    let _inbound_score_pin = if cfg.peer_scoring_enabled {
        ScorePinGuard::try_acquire(shared, inbound_score_key, net.now())
    } else {
        None
    };

    // Helper: reserve child while continuously monitoring BOTH parent send half (`stopped()`)
    // AND idle parent receive half (cancel-safe lookahead: parent MUST stay silent before Ready, P1-27).
    #[allow(clippy::too_many_arguments)]
    async fn reserve_child_with_parent<N: PipelineNet>(
        net: &N,
        cfg: &PipelineConfig,
        shared: &Arc<Mutex<PipelineSharedState>>,
        parent_tx: &mut N::Send,
        parent_rx: &mut N::Recv,
        attempt: Attempt,
        driver_epoch: u64,
        driver_signature: [[u8; 32]; 2],
        from: StageId,
        batch: u16,
        context: u32,
        micros: u16,
        offered_window: u16,
        targets_root: Digest,
        allow_full: bool,
        deadline: Instant,
        cancel: &AttemptCancel,
        wake: Option<Arc<dyn Fn() + Send + Sync>>,
        stop: &CancellationToken,
    ) -> std::result::Result<ConnectedChild<N>, ReserveEdgeError> {
        let mut rx_probe = [0u8; 1];
        tokio::select! {
            biased;
            _ = parent_tx.stopped() => Err(ReserveEdgeError::TerminalAttempt(anyhow::anyhow!(
                "parent disconnected during child reservation"
            ))),
            r = parent_rx.read(&mut rx_probe) => Err(ReserveEdgeError::TerminalAttempt(match r {
                Ok(None) => anyhow::anyhow!("parent closed receive half during child reservation"),
                Ok(Some(_)) => anyhow::anyhow!("parent sent unexpected early bytes before Ready"),
                Err(e) => e.context("parent receive half error during child reservation"),
            })),
            res = reserve_child_edge(
                net,
                cfg,
                shared,
                attempt,
                driver_epoch,
                driver_signature,
                from,
                batch,
                context,
                micros,
                offered_window,
                targets_root,
                allow_full,
                deadline,
                cancel,
                wake,
                stop,
            ) => res,
        }
    }

    // P1-22: For Partial, interval is always `[to, to+1)`. For Full fallback, incrementally
    // probe eligible Partials at each boundary and extend `[to, local_end)` on definitive
    // pre-admission failure while verifying replica & activation capacity!
    let mut local_end = body.to + 1;
    let (handle, w_local, mut child): (OwnerAttemptHandle, u16, Option<ConnectedChild<N>>) =
        if !owner.is_fallback() {
            let (h, w) = match owner_call(
                deadline,
                &attempt_stop,
                owner.begin_attempt(
                    body.attempt,
                    cfg.service_epoch,
                    body.to,
                    local_end,
                    body.batch,
                    body.context,
                    body.micros,
                    body.window.min(cfg.max_window),
                    deadline,
                    cancel.clone(),
                ),
            )
            .await
            {
                Ok(pair) => pair,
                Err(err) => {
                    // P0-2: Cancel & wake owner BEFORE sending Reject so a lost-reply timeout
                    // can NEVER strand an owner admission! Keep cancel_guard armed on drop.
                    cancel.cancel();
                    owner.wake_owner();
                    let msg = err.to_string();
                    let code = if msg.contains("too_large") {
                        RejectCode::TooLarge
                    } else {
                        RejectCode::Busy
                    };
                    if send_reject(
                        guard.tx.as_mut().unwrap(),
                        edge,
                        code,
                        &mut tx_scratch,
                        open_by,
                        &stop,
                    )
                    .await
                    {
                        guard.disarm();
                    }
                    return Err(ServeEdgeError::Aborted(err));
                }
            };
            // P1-21: Advance replay marks ONLY after owner admission succeeds and right before Admitted!
            let replay_res = {
                shared
                    .lock()
                    .unwrap()
                    .replay
                    .admit(&body, cfg.service_epoch)
            };
            if let Err(err) = replay_res {
                let _ = owner.abort_attempt(h).await;
                if send_reject(
                    guard.tx.as_mut().unwrap(),
                    edge,
                    RejectCode::Stale,
                    &mut tx_scratch,
                    open_by,
                    &stop,
                )
                .await
                {
                    guard.disarm();
                }
                return Err(ServeEdgeError::Aborted(err));
            }
            // P0-2: Wrap ALL post-admission steps (Admitted write, child reserve, Ready write)
            // so ANY error aborts `h` before returning!
            if let Err(err) = write_control(
                guard.tx.as_mut().unwrap(),
                &Control::Admitted { edge },
                &mut tx_scratch,
                deadline,
                &attempt_stop,
            )
            .await
            {
                let _ = owner.abort_attempt(h).await;
                cancel_guard.disarm();
                shared.lock().unwrap().admitted_aborts += 1;
                return Err(ServeEdgeError::Aborted(err));
            }
            let c = if local_end < cfg.pipeline.stage_count() {
                match reserve_child_with_parent(
                    net,
                    cfg,
                    shared,
                    guard.tx.as_mut().unwrap(),
                    guard.rx.as_mut().unwrap(),
                    body.attempt,
                    body.driver_epoch,
                    body.driver_signature,
                    local_end - 1,
                    body.batch,
                    body.context,
                    body.micros,
                    w,
                    body.targets_root,
                    true,
                    deadline,
                    &cancel,
                    owner.wake_callback(),
                    &attempt_stop,
                )
                .await
                {
                    Ok(c) => Some(c),
                    Err(err) => {
                        if send_reject(
                            guard.tx.as_mut().unwrap(),
                            edge,
                            RejectCode::NoRoute,
                            &mut tx_scratch,
                            deadline,
                            &stop,
                        )
                        .await
                        {
                            guard.disarm();
                        }
                        let _ = owner.abort_attempt(h).await;
                        cancel_guard.disarm();
                        shared.lock().unwrap().admitted_aborts += 1;
                        return Err(ServeEdgeError::Aborted(err.into_error()));
                    }
                }
            } else {
                None
            };
            (h, w, c)
        } else {
            // Incremental Full fallback interval reservation (P0-2, P0-3, P1-22):
            // 1. Reserve `[to, to + 1)` ONCE (consuming 1 FallbackAdmission token).
            // 2. Advance replay marks & send `Control::Admitted` BEFORE downstream Partial probes.
            // 3. Probe Partials ONLY at `local_end`; on definitive pre-admission refusal, extend
            //    the SAME fallback session in-place (`extend_fallback`) without re-charging
            //    `FallbackAdmission` or cancelling `attempt_stop`.
            let (mut cur_handle, mut cur_w) = match owner_call(
                deadline,
                &attempt_stop,
                owner.begin_attempt(
                    body.attempt,
                    cfg.service_epoch,
                    body.to,
                    local_end,
                    body.batch,
                    body.context,
                    body.micros,
                    body.window.min(cfg.max_window),
                    deadline,
                    cancel.clone(),
                ),
            )
            .await
            {
                Ok(v) => v,
                Err(err) => {
                    // P0-2: Cancel & wake owner BEFORE sending Reject; keep cancel_guard armed!
                    cancel.cancel();
                    owner.wake_owner();
                    let msg = err.to_string();
                    let code = if msg.contains("too_large") {
                        RejectCode::TooLarge
                    } else {
                        RejectCode::Busy
                    };
                    if send_reject(
                        guard.tx.as_mut().unwrap(),
                        edge,
                        code,
                        &mut tx_scratch,
                        open_by,
                        &stop,
                    )
                    .await
                    {
                        guard.disarm();
                    }
                    return Err(ServeEdgeError::Aborted(err));
                }
            };
            let fb_replay_res = {
                shared
                    .lock()
                    .unwrap()
                    .replay
                    .admit(&body, cfg.service_epoch)
            };
            if let Err(err) = fb_replay_res {
                let _ = owner.abort_attempt(cur_handle).await;
                if send_reject(
                    guard.tx.as_mut().unwrap(),
                    edge,
                    RejectCode::Stale,
                    &mut tx_scratch,
                    open_by,
                    &stop,
                )
                .await
                {
                    guard.disarm();
                }
                return Err(ServeEdgeError::Aborted(err));
            }
            if let Err(err) = write_control(
                guard.tx.as_mut().unwrap(),
                &Control::Admitted { edge },
                &mut tx_scratch,
                deadline,
                &attempt_stop,
            )
            .await
            {
                let _ = owner.abort_attempt(cur_handle).await;
                cancel_guard.disarm();
                shared.lock().unwrap().admitted_aborts += 1;
                return Err(ServeEdgeError::Aborted(err));
            }

            let mut chosen_child: Option<ConnectedChild<N>> = None;
            while local_end < cfg.pipeline.stage_count() {
                if deadline <= Instant::now() || attempt_stop.is_cancelled() {
                    let _ = owner.abort_attempt(cur_handle).await;
                    cancel_guard.disarm();
                    shared.lock().unwrap().admitted_aborts += 1;
                    return Err(ServeEdgeError::Aborted(anyhow::anyhow!(
                        "fallback expired or cancelled during interval reservation"
                    )));
                }
                // Probe Partials ONLY (never daisy-chain Full -> Full) at `local_end` (P1-22),
                // continuously monitoring BOTH parent halves (P1-27).
                match reserve_child_with_parent(
                    net,
                    cfg,
                    shared,
                    guard.tx.as_mut().unwrap(),
                    guard.rx.as_mut().unwrap(),
                    body.attempt,
                    body.driver_epoch,
                    body.driver_signature,
                    local_end - 1,
                    body.batch,
                    body.context,
                    body.micros,
                    cur_w,
                    body.targets_root,
                    false,
                    deadline,
                    &cancel,
                    owner.wake_callback(),
                    &attempt_stop,
                )
                .await
                {
                    Ok(c) => {
                        chosen_child = Some(c);
                        break;
                    }
                    Err(ReserveEdgeError::DefinitivePreAdmit(_)) => {
                        match owner_call(deadline, &attempt_stop, owner.extend_fallback(cur_handle))
                            .await
                        {
                            Ok((new_h, new_w)) => {
                                cur_handle = new_h;
                                cur_w = new_w;
                                local_end += 1;
                            }
                            Err(err) => {
                                let code = if err.to_string().contains("too_large") {
                                    RejectCode::TooLarge
                                } else {
                                    RejectCode::NoRoute
                                };
                                if send_reject(
                                    guard.tx.as_mut().unwrap(),
                                    edge,
                                    code,
                                    &mut tx_scratch,
                                    deadline,
                                    &stop,
                                )
                                .await
                                {
                                    guard.disarm();
                                }
                                let _ = owner.abort_attempt(cur_handle).await;
                                cancel_guard.disarm();
                                shared.lock().unwrap().admitted_aborts += 1;
                                return Err(ServeEdgeError::Aborted(err));
                            }
                        }
                    }
                    Err(ReserveEdgeError::TerminalAttempt(e)) => {
                        if send_reject(
                            guard.tx.as_mut().unwrap(),
                            edge,
                            RejectCode::NoRoute,
                            &mut tx_scratch,
                            deadline,
                            &stop,
                        )
                        .await
                        {
                            guard.disarm();
                        }
                        let _ = owner.abort_attempt(cur_handle).await;
                        cancel_guard.disarm();
                        shared.lock().unwrap().admitted_aborts += 1;
                        return Err(ServeEdgeError::Aborted(e));
                    }
                }
            }
            (cur_handle, cur_w, chosen_child)
        };

    // P0-2: From this point forward, EVERY error exits through the `match serve_res` cleanup block
    // which unconditionally aborts `handle` (both Partial AND Fallback!) and disarms `cancel_guard`.
    let mut machine = EdgeMachine::new(machine_deadline);
    let negotiated_w = child.as_ref().map_or(w_local, |c| c.window);
    let child_path = child.as_ref().map_or([0u8; 32], |c| c.path);

    let mut pending_samples = Vec::new();
    let mut forward_bytes = 0u64;
    let mut backward_bytes = 0u64;
    let mut prepared_reached = false;
    let mut commit_sent_downstream = false;
    let mut local_committed = false;
    let mut committed_param_ver = 0u64;
    let mut committed_tokens = 0u64;
    let mut incoming_decision_hash: Option<Digest> = None;
    let mut outgoing_decision_hash: Option<Digest> = None;

    type ServeOutcome = (
        bool,
        u64,
        u64,
        Digest,
        Option<Digest>,
        Option<f64>,
        Option<f64>,
        Option<f64>,
        bool,
    );
    let mut local_guard_rejected: Option<GuardRejectionReport> = None;
    let mut parent_fault: Option<ScoreOutcome> = None;
    let mut child_fault: Option<ScoreOutcome> = None;
    let serve_res: Result<ServeOutcome> = async {
        machine.on_admitted(net.now(), edge, body.micros)?;
        let path = machine.on_ready(net.now(), local_end, negotiated_w, child_path)?;
        write_control(
            guard.tx.as_mut().unwrap(),
            &Control::Ready {
                edge,
                end: local_end,
                window: negotiated_w,
                path,
            },
            &mut tx_scratch,
            deadline,
            &attempt_stop,
        )
        .await?;

        let rows = body.microbatch_rows();
        let norm_tokens = body.norm_tokens();
        let expected_valid = body.microbatch_tokens();
        let in_width = cfg.cut_width(body.from)?;
        let targets_meta = TensorMeta::targets(rows, body.context)?;
        let in_hidden_meta = TensorMeta::cut(TensorKind::HiddenF32, rows, body.context, in_width)?;
        let in_grad_meta = TensorMeta::cut(TensorKind::CutGradF32, rows, body.context, in_width)?;

        let attempt_tag = hash_tagged("attempt-tag", &[&postcard::to_allocvec(&body.attempt)?]);
        let fwd_pop = CutPopulationKey {
            run_id: cfg.run_id,
            pipeline_digest: cfg.pipeline.digest(),
            boundary: body.from,
            direction: CutDirection::Forward,
            rows,
            time: body.context,
            width: in_width,
            norm_tokens,
        };
        let frozen_fwd = shared.lock().unwrap().sentinel.freeze_thresholds(fwd_pop);
        let bwd_pop = if child.is_some() {
            let out_width = cfg.cut_width(local_end - 1)?;
            Some(CutPopulationKey {
                run_id: cfg.run_id,
                pipeline_digest: cfg.pipeline.digest(),
                boundary: local_end - 1,
                direction: CutDirection::Backward,
                rows,
                time: body.context,
                width: out_width,
                norm_tokens,
            })
        } else {
            None
        };
        let frozen_bwd = bwd_pop.map(|p| shared.lock().unwrap().sentinel.freeze_thresholds(p));

        type TerminalBufItem = (u16, f32, u64, Vec<f32>, Option<Instant>);
        let mut sched = WindowSchedule::new(body.micros, negotiated_w)?;
        let mut terminal_buf: Vec<TerminalBufItem> = Vec::with_capacity(usize::from(negotiated_w));

        while !sched.is_complete() {
            terminal_buf.clear();
            while let Some(i) = sched.expected_forward() {
                ensure!(
                    !net.is_banned(&remote)
                        && !net.is_banned(&body.attempt.driver)
                        && net.check_pin(&client_pin)
                        && net.check_pin(&driver_pin),
                    "upstream peer or driver invalidated during fill"
                );
                // P1-8 / P0-3: Reserve logical activation slot BEFORE tensor ingress!
                owner_call(deadline, &attempt_stop, owner.reserve_slot(handle, i)).await?;

                let (ctrl, ctrl_h) = match read_control_typed(
                    guard.rx.as_mut().unwrap(),
                    &mut rx_scratch,
                    &mut tx_scratch,
                    deadline,
                    &attempt_stop,
                )
                .await
                {
                    Ok(v) => v,
                    Err(w) => {
                        if matches!(w, WireError::Protocol(_)) {
                            guard.set_code(RESET_PROTOCOL);
                        }
                        let out = w.score_outcome();
                        if out != ScoreOutcome::NoChange {
                            parent_fault = Some(out);
                        }
                        return Err(w.into_error());
                    }
                };
                let Control::ForwardReq {
                    edge: f_edge,
                    i: wire_i,
                    targets,
                    hidden,
                } = ctrl
                else {
                    guard.set_code(RESET_PROTOCOL);
                    parent_fault = Some(ScoreOutcome::ProtocolViolation);
                    bail!("expected ForwardReq, got {ctrl:?}");
                };
                if f_edge != edge
                    || wire_i != i
                    || targets
                        .validate(TensorKind::TargetsU32, rows, body.context, 1)
                        .is_err()
                    || hidden
                        .validate(TensorKind::HiddenF32, rows, body.context, in_width)
                        .is_err()
                {
                    guard.set_code(RESET_PROTOCOL);
                    parent_fault = Some(ScoreOutcome::ProtocolViolation);
                    // P0-9: Release mutex BEFORE calling net.accuse!
                    let acc = {
                        shared.lock().unwrap().sentinel.record_protocol_violation(
                            cfg.run_id,
                            body.from,
                            CutDirection::Forward,
                            remote,
                            edge,
                            attempt_tag,
                            i,
                        )
                    };
                    if let Some(a) = acc {
                        net.accuse(a);
                    }
                    bail!("invalid ForwardReq control on item {i}");
                }
                let (y_u32, t_dig, y_label_dig, t_bytes) = match read_targets_tensor(
                    guard.rx.as_mut().unwrap(),
                    ctrl_h,
                    &targets_meta,
                    i,
                    cfg.vocab_size,
                    &mut rx_scratch,
                    deadline,
                    &attempt_stop,
                )
                .await
                {
                    Ok(v) => v,
                    Err(err) => {
                        if err.to_string().contains("out_of_range_target") {
                            guard.set_code(RESET_PROTOCOL);
                            parent_fault = Some(ScoreOutcome::ProtocolViolation);
                            let acc = {
                                shared.lock().unwrap().sentinel.record_protocol_violation(
                                    cfg.run_id,
                                    body.from,
                                    CutDirection::Forward,
                                    remote,
                                    edge,
                                    attempt_tag,
                                    i,
                                )
                            };
                            if let Some(a) = acc {
                                net.accuse(a);
                            }
                        } else if !attempt_stop.is_cancelled() {
                            parent_fault = Some(ScoreOutcome::TransientFailure);
                        }
                        return Err(err);
                    }
                };
                let h_body = match read_cut_tensor(
                    guard.rx.as_mut().unwrap(),
                    ctrl_h,
                    &in_hidden_meta,
                    CutDirection::Forward,
                    norm_tokens,
                    &mut rx_scratch,
                    deadline,
                    &attempt_stop,
                )
                .await
                {
                    Ok(v) => v,
                    Err(e) => {
                        if !attempt_stop.is_cancelled() {
                            let msg = e.to_string();
                            parent_fault = Some(
                                if msg.contains("mismatch") || msg.contains("malformed") {
                                    guard.set_code(RESET_PROTOCOL);
                                    ScoreOutcome::ProtocolViolation
                                } else {
                                    ScoreOutcome::TransientFailure
                                },
                            );
                        }
                        return Err(e);
                    }
                };
                forward_bytes += t_bytes + h_body.bytes;

                // Gate incoming forward activation BEFORE calling owner!
                let features_res = if h_body.had_non_finite_word {
                    Err(anyhow::anyhow!("non-finite hidden activation word"))
                } else {
                    h_body.stats.finish()
                };
                let gate = {
                    shared.lock().unwrap().sentinel.screen_cut(
                        fwd_pop,
                        remote,
                        edge,
                        attempt_tag,
                        i,
                        &frozen_fwd,
                        features_res,
                    )
                };
                if let Some(acc) = gate.accusation {
                    net.accuse(acc);
                }
                if !gate.accept {
                    guard.set_code(RESET_GATED);
                    parent_fault = Some(ScoreOutcome::SentinelRejection);
                    // P1-24: Record local SENTINEL quarantine on direct forward rejection too!
                    let now = net.now();
                    shared.lock().unwrap().cooldowns.record_sentinel_quarantine(
                        cfg.run_id,
                        body.from,
                        remote,
                        client_pin.epoch,
                        now,
                    );
                    bail!("sentinel_rejected: forward activation rejected on item {i}");
                }
                if !gate.adaptive_flagged
                    && let Some(f) = gate.features
                {
                    pending_samples.push(PendingCutSample {
                        item: i,
                        population: fwd_pop,
                        peer: remote,
                        features: f.features,
                        is_zero: f.rms == 0.0,
                    });
                }

                let fwd_item = item_digest(ctrl_h, &[t_dig, h_body.trailer]);
                machine.on_forward_item(net.now(), i, fwd_item, y_label_dig)?;

                let (out, slot_dl) = owner_call(
                    deadline,
                    &attempt_stop,
                    owner.forward_or_loss(
                        handle,
                        i,
                        OwnedStageInput::Hidden {
                            values: h_body.values,
                            rows,
                            time: body.context,
                            width: in_width,
                        },
                        if child.is_none() {
                            y_u32.clone()
                        } else {
                            Vec::new()
                        },
                    ),
                )
                .await?;

                match (out, child.as_mut()) {
                    (
                        PortForwardOut::Terminal {
                            loss_sum,
                            valid_tokens,
                            cut_grad,
                        },
                        None,
                    ) => {
                        let g = cut_grad.context("terminal stage missing input cut grad")?;
                        terminal_buf.push((i, loss_sum, valid_tokens, g, slot_dl));
                    }
                    (PortForwardOut::Hidden(out_hidden), Some(c)) => {
                        let out_width = cfg.cut_width(local_end - 1)?;
                        let out_hidden_meta =
                            TensorMeta::cut(TensorKind::HiddenF32, rows, body.context, out_width)?;
                        let req = Control::ForwardReq {
                            edge: c.edge,
                            i,
                            targets: targets_meta,
                            hidden: out_hidden_meta,
                        };
                        // P1-27: Monitor parent disconnect throughout child control + tensor writes!
                        let (c_ctrl_h, ct_dig, ch_dig) = tokio::select! {
                            biased;
                            _ = guard.tx.as_mut().unwrap().stopped() => {
                                bail!("parent disconnected during child forward transfer")
                            }
                            r = async {
                                let c_ctrl_h = write_control(
                                    c.guard.tx.as_mut().unwrap(),
                                    &req,
                                    &mut c.tx_scratch,
                                    deadline,
                                    &attempt_stop,
                                )
                                .await?;
                                let (ct_dig, _) = write_targets_tensor(
                                    c.guard.tx.as_mut().unwrap(),
                                    net.budget(),
                                    c_ctrl_h,
                                    &targets_meta,
                                    &y_u32,
                                    &mut c.tx_scratch,
                                    deadline,
                                    &attempt_stop,
                                )
                                .await?;
                                let (ch_dig, _) = write_cut_tensor(
                                    c.guard.tx.as_mut().unwrap(),
                                    net.budget(),
                                    c_ctrl_h,
                                    &out_hidden_meta,
                                    &out_hidden,
                                    CutDirection::Forward,
                                    norm_tokens,
                                    &mut c.tx_scratch,
                                    deadline,
                                    &attempt_stop,
                                )
                                .await?;
                                Ok::<_, anyhow::Error>((c_ctrl_h, ct_dig, ch_dig))
                            } => r?,
                        };
                        let c_fwd_item = item_digest(c_ctrl_h, &[ct_dig, ch_dig]);
                        c.forward_digests[usize::from(i)] = Some(c_fwd_item);
                        c.transcript.advance(c_fwd_item);
                    }
                    _ => bail!("mismatched terminal/intermediate output vs child presence"),
                }
                sched.record_forward(i)?;
            }

            // Drain window: ascending i.
            let mut term_idx = 0usize;
            while let Some(i) = sched.expected_backward() {
                let (loss_bits, valid, up_grad, slot_dl) = if let Some(c) = child.as_mut() {
                    ensure!(
                        !net.is_banned(&c.peer) && net.check_pin(&c.pin),
                        "child peer invalidated during drain"
                    );
                    let out_width = cfg.cut_width(local_end - 1)?;
                    let out_grad_meta =
                        TensorMeta::cut(TensorKind::CutGradF32, rows, body.context, out_width)?;
                    // P1-27: Monitor parent disconnect while awaiting child BackwardResp!
                    let (ctrl, c_ctrl_h) = match read_control_with_parent_typed(
                        c.guard.rx.as_mut().unwrap(),
                        guard.tx.as_mut().unwrap(),
                        &mut c.rx_scratch,
                        &mut c.tx_scratch,
                        deadline,
                        &attempt_stop,
                    )
                    .await
                    {
                        Ok(v) => v,
                        Err(w) => {
                            if matches!(w, WireError::Protocol(_)) {
                                c.guard.set_code(RESET_PROTOCOL);
                            }
                            let out = w.score_outcome();
                            if out != ScoreOutcome::NoChange {
                                child_fault = Some(out);
                            }
                            return Err(w.into_error());
                        }
                    };
                    let Control::BackwardResp {
                        edge: b_edge,
                        i: wire_i,
                        forward,
                        loss_bits,
                        valid,
                        grad,
                    } = ctrl
                    else {
                        c.guard.set_code(RESET_PROTOCOL);
                        child_fault = Some(ScoreOutcome::ProtocolViolation);
                        bail!("expected child BackwardResp, got {ctrl:?}");
                    };
                    if b_edge != c.edge
                        || wire_i != i
                        || Some(forward) != c.forward_digests[usize::from(i)]
                        || valid != expected_valid
                        || grad
                            .validate(TensorKind::CutGradF32, rows, body.context, out_width)
                            .is_err()
                        || check_ce_envelope(
                            f64::from(f32::from_bits(loss_bits)) / (expected_valid as f64),
                        )
                        .is_err()
                    {
                        c.guard.set_code(RESET_PROTOCOL);
                        child_fault = Some(ScoreOutcome::ProtocolViolation);
                        // P0-9: Release mutex BEFORE calling net.accuse!
                        let acc = {
                            shared.lock().unwrap().sentinel.record_protocol_violation(
                                cfg.run_id,
                                local_end - 1,
                                CutDirection::Backward,
                                c.peer,
                                c.edge,
                                attempt_tag,
                                i,
                            )
                        };
                        if let Some(a) = acc {
                            net.accuse(a);
                        }
                        bail!("invalid child BackwardResp on item {i}");
                    }
                    // P1-27: Monitor parent disconnect throughout child backward tensor read!
                    let g_body = tokio::select! {
                        biased;
                        _ = guard.tx.as_mut().unwrap().stopped() => {
                            bail!("parent disconnected during child backward tensor read")
                        }
                        r = read_cut_tensor(
                            c.guard.rx.as_mut().unwrap(),
                            c_ctrl_h,
                            &out_grad_meta,
                            CutDirection::Backward,
                            norm_tokens,
                            &mut c.rx_scratch,
                            deadline,
                            &attempt_stop,
                        ) => match r {
                            Ok(b) => b,
                            Err(e) => {
                                if !attempt_stop.is_cancelled() {
                                    let msg = e.to_string();
                                    child_fault = Some(
                                        if msg.contains("mismatch") || msg.contains("malformed") {
                                            c.guard.set_code(RESET_PROTOCOL);
                                            ScoreOutcome::ProtocolViolation
                                        } else {
                                            ScoreOutcome::TransientFailure
                                        },
                                    );
                                }
                                return Err(e);
                            }
                        },
                    };
                    let features_res = if g_body.had_non_finite_word {
                        Err(anyhow::anyhow!("non-finite child cut gradient word"))
                    } else {
                        g_body.stats.finish()
                    };
                    let pop = bwd_pop.unwrap();
                    let frozen = frozen_bwd.as_ref().unwrap();
                    let gate = {
                        shared.lock().unwrap().sentinel.screen_cut(
                            pop,
                            c.peer,
                            c.edge,
                            attempt_tag,
                            i,
                            frozen,
                            features_res,
                        )
                    };
                    if let Some(acc) = gate.accusation {
                        net.accuse(acc);
                    }
                    if !gate.accept {
                        c.guard.set_code(RESET_GATED);
                        child_fault = Some(ScoreOutcome::SentinelRejection);
                        {
                            let now = net.now();
                            let mut st = shared.lock().unwrap();
                            st.cooldowns.record_sentinel_quarantine(
                                cfg.run_id,
                                local_end,
                                c.peer,
                                c.pin.epoch,
                                now,
                            );
                            st.last_failed_route.insert((cfg.run_id, local_end), c.peer);
                        }
                        bail!(
                            "sentinel_rejected: child backward cut gradient rejected on item {i}"
                        );
                    }
                    if !gate.adaptive_flagged
                        && let Some(f) = gate.features
                    {
                        pending_samples.push(PendingCutSample {
                            item: i,
                            population: pop,
                            peer: c.peer,
                            features: f.features,
                            is_zero: f.rms == 0.0,
                        });
                    }
                    c.transcript
                        .advance(item_digest(c_ctrl_h, &[g_body.trailer]));
                    let (prev_grad_opt, bwd_slot_dl) = owner_call(
                        deadline,
                        &attempt_stop,
                        owner.backward_item(handle, i, g_body.values),
                    )
                    .await?;
                    let prev_grad =
                        prev_grad_opt.context("intermediate stage missing input cut grad")?;
                    (loss_bits, valid, prev_grad, bwd_slot_dl)
                } else {
                    let (bi, loss_sum, valid, g, t_dl) = std::mem::replace(
                        &mut terminal_buf[term_idx],
                        (0, 0.0, 0, Vec::new(), None),
                    );
                    term_idx += 1;
                    ensure!(bi == i, "terminal buffer order mismatch");
                    (loss_sum.to_bits(), valid, g, t_dl)
                };

                // P0-3: Bound upstream BackwardResp write to exact absolute slot deadline (zero renewal)!
                let write_dl = slot_dl.map_or(deadline, |sd| deadline.min(sd));
                let fwd_ref = machine.forward_digests[usize::from(i)]
                    .context("missing saved forward digest")?;
                let resp = Control::BackwardResp {
                    edge,
                    i,
                    forward: fwd_ref,
                    loss_bits,
                    valid,
                    grad: in_grad_meta,
                };
                let b_ctrl_h = write_control(
                    guard.tx.as_mut().unwrap(),
                    &resp,
                    &mut tx_scratch,
                    write_dl,
                    &attempt_stop,
                )
                .await?;
                let (g_dig, g_bytes) = write_cut_tensor(
                    guard.tx.as_mut().unwrap(),
                    net.budget(),
                    b_ctrl_h,
                    &in_grad_meta,
                    &up_grad,
                    CutDirection::Backward,
                    norm_tokens,
                    &mut tx_scratch,
                    write_dl,
                    &attempt_stop,
                )
                .await?;
                // P0-3 + P1-8: Release charged activation slot ONLY after BackwardResp is written
                // on EVERY non-stage-0 path (both terminal AND intermediate)!
                owner_call(deadline, &attempt_stop, owner.release_slot(handle, i)).await?;
                backward_bytes += g_bytes;
                let bwd_item = item_digest(b_ctrl_h, &[g_dig]);
                machine.on_backward_item(net.now(), i, bwd_item, loss_bits, valid)?;
                sched.record_backward(i)?;
            }
        }

        // Collect child Prepared if intermediate, monitoring BOTH parent send half AND idle
        // parent receive half (parent MUST stay silent until we transmit Prepared, P1-27) and
        // checking EXACT ordered f64 loss equality (P1-19)!
        let (child_prep_hash, child_suffix) = if let Some(c) = child.as_mut() {
            let mut rx_probe = [0u8; 1];
            let (cp_ctrl, cp_hash) = tokio::select! {
                biased;
                r = guard.rx.as_mut().unwrap().read(&mut rx_probe) => match r {
                    Ok(None) => bail!("parent closed receive half while awaiting child Prepared"),
                    Ok(Some(_)) => {
                        guard.set_code(RESET_PROTOCOL);
                        parent_fault = Some(ScoreOutcome::ProtocolViolation);
                        bail!("parent sent unexpected early bytes before Prepared");
                    }
                    Err(e) => return Err(e.context("parent receive half error while awaiting child Prepared")),
                },
                res = read_control_with_parent_typed(
                    c.guard.rx.as_mut().unwrap(),
                    guard.tx.as_mut().unwrap(),
                    &mut c.rx_scratch,
                    &mut c.tx_scratch,
                    deadline,
                    &attempt_stop,
                ) => match res {
                    Ok(v) => v,
                    Err(w) => {
                        if matches!(w, WireError::Protocol(_)) {
                            c.guard.set_code(RESET_PROTOCOL);
                        }
                        let out = w.score_outcome();
                        if out != ScoreOutcome::NoChange {
                            child_fault = Some(out);
                        }
                        return Err(w.into_error());
                    }
                },
            };
            let Control::Prepared {
                edge: ce,
                path: cp,
                transcript: ct,
                child: _,
                suffix: cs,
                loss_bits: cl,
                valid: cv,
            } = cp_ctrl
            else {
                c.guard.set_code(RESET_PROTOCOL);
                child_fault = Some(ScoreOutcome::ProtocolViolation);
                bail!("expected child Prepared, got {cp_ctrl:?}");
            };
            let cl_f64 = f64::from_bits(cl);
            if ce != c.edge
                || cp != c.path
                || ct != c.transcript.digest()
                || cv != norm_tokens
                || !cl_f64.is_finite()
                || cl != machine.loss_sum_f64.to_bits()
            {
                c.guard.set_code(RESET_PROTOCOL);
                child_fault = Some(ScoreOutcome::ProtocolViolation);
                bail!("child Prepared binding or canonical loss mismatch");
            }
            (cp_hash, Some(cs))
        } else {
            ([0u8; 32], None)
        };

        let local_summary = owner_call(deadline, &attempt_stop, owner.prepare_step(handle)).await?;
        prepared_reached = true;
        let suffix = match child_suffix {
            Some(cs) => local_summary.combine(&cs)?,
            None => local_summary,
        };
        let expected_suffix_params = cfg.interval_params(body.to, cfg.pipeline.stage_count());
        ensure!(
            suffix.first == body.to
                && suffix.end == cfg.pipeline.stage_count()
                && suffix.params == expected_suffix_params,
            "suffix summary interval/params mismatch"
        );
        ensure!(
            machine.valid_tokens == norm_tokens,
            "valid_tokens {} != N {norm_tokens}",
            machine.valid_tokens
        );

        let prep_ctrl = Control::Prepared {
            edge,
            path,
            transcript: machine.transcript.unwrap().digest(),
            child: child_prep_hash,
            suffix,
            loss_bits: machine.loss_sum_f64.to_bits(),
            valid: norm_tokens,
        };
        // Encode into reserved tx_scratch and validate targets_root via `machine.on_prepared`
        // BEFORE transmitting a single byte of `Prepared` on the wire!
        let prep_hash = encode_control_frame_into(&prep_ctrl, &mut tx_scratch)?;
        ensure!(
            tx_scratch.len() <= PIPELINE_SLOT_BYTES,
            "Prepared control frame exceeds reserved scratch slot"
        );
        machine.on_prepared(net.now(), body.attempt, body.targets_root, prep_hash)?;
        write_all_checked(
            guard.tx.as_mut().unwrap(),
            &tx_scratch,
            deadline,
            &attempt_stop,
        )
        .await?;

        // Guarded `/2` reversible CheckUpdate/GuardReady exchange BEFORE Commit (ADR 011 §8.5–8.7).
        let (expected_commit_prepared, child_expected_commit_prepared, approved_decision) =
            if cfg.guarded {
                let (cu_ctrl, check_hash) = read_control(
                    guard.rx.as_mut().unwrap(),
                    &mut rx_scratch,
                    &mut tx_scratch,
                    deadline,
                    &attempt_stop,
                )
                .await?;
                match cu_ctrl {
                    Control::AbortGuard {
                        edge: ab_edge,
                        binding: ab_binding,
                        reason: ab_reason,
                    } => {
                        ensure!(
                            ab_edge == edge && ab_binding == prep_hash,
                            "AbortGuard binding mismatch"
                        );
                        if let Some(c) = child.as_mut() {
                            let _ = write_control(
                                c.guard.tx.as_mut().unwrap(),
                                &Control::AbortGuard {
                                    edge: c.edge,
                                    binding: child_prep_hash,
                                    reason: ab_reason,
                                },
                                &mut c.tx_scratch,
                                deadline.min(Instant::now() + Duration::from_secs(1)),
                                &attempt_stop,
                            )
                            .await;
                            c.guard.finish_and_flush_tx(deadline).await;
                        }
                        local_guard_rejected = Some(GuardRejectionReport {
                            stage: 0,
                            reason: ab_reason,
                            source: crate::core::SpikeSourceCode::GlobalGradNorm,
                            component: None,
                            component_name: None,
                            mean_loss: None,
                            global_grad_norm: None,
                            observed: None,
                            median: None,
                            mad: None,
                            threshold: None,
                            existing_weights_unsafe: false,
                            local_origin: false,
                            consecutive_rejections: 0,
                            recovery_tier: 1,
                            local_healthy: false,
                            fail_closed: false,
                        });
                        bail!("guard_rejected: upstream aborted prior to commit");
                    }
                    Control::CheckUpdate {
                        edge: cu_edge,
                        prepared: cu_prep,
                        prefix: cu_prefix,
                        total: cu_total,
                        scale_bits: cu_scale_bits,
                        loss_bits: cu_loss_bits,
                        valid: cu_valid,
                    } => {
                        ensure!(
                            cu_edge == edge
                                && cu_prep == prep_hash
                                && cu_loss_bits == machine.loss_sum_f64.to_bits()
                                && cu_valid == norm_tokens,
                            "CheckUpdate edge/prepared/loss binding mismatch"
                        );
                        let cu_scale = Summary::verify_commit_decision(
                            &cu_prefix,
                            &suffix,
                            &local_summary,
                            &cu_total,
                            cu_scale_bits,
                            cfg.pipeline.stage_count(),
                            cfg.total_params,
                        )?;
                        let cu_global_norm = cu_total.norm()?;
                        let cu_mean_loss = machine.loss_sum_f64 / (norm_tokens as f64);

                        match owner_call(
                            deadline,
                            &attempt_stop,
                            owner.check_guard_step(
                                handle,
                                cu_scale,
                                cu_global_norm,
                                cu_mean_loss,
                                false,
                            ),
                        )
                        .await?
                        {
                            GuardCheckOutcome::Ready => {}
                            GuardCheckOutcome::Rejected { report, .. } => {
                                // P0-08: Transmit AbortGuard/GuardRejected using a fresh bounded token
                                // so local commit revocation never cancels rejection delivery!
                                let rej_stop = CancellationToken::new();
                                if let Some(c) = child.as_mut() {
                                    let _ = write_control(
                                        c.guard.tx.as_mut().unwrap(),
                                        &Control::AbortGuard {
                                            edge: c.edge,
                                            binding: child_prep_hash,
                                            reason: report.reason,
                                        },
                                        &mut c.tx_scratch,
                                        deadline.min(Instant::now() + Duration::from_secs(1)),
                                        &rej_stop,
                                    )
                                    .await;
                                    c.guard.finish_and_flush_tx(deadline).await;
                                }
                                let rej_ctrl = Control::GuardRejected {
                                    edge,
                                    binding: check_hash,
                                    stage: report.stage,
                                    reason: report.reason,
                                    source: report.source,
                                    component: report.component,
                                    observed_bits: report.observed.map(f64::to_bits),
                                    median_bits: report.median.map(f64::to_bits),
                                    mad_bits: report.mad.map(f64::to_bits),
                                    threshold_bits: report.threshold.map(f64::to_bits),
                                };
                                let _ = write_control(
                                    guard.tx.as_mut().unwrap(),
                                    &rej_ctrl,
                                    &mut tx_scratch,
                                    deadline.min(Instant::now() + Duration::from_secs(1)),
                                    &rej_stop,
                                )
                                .await;
                                guard.finish_and_flush_tx(deadline).await;
                                local_guard_rejected = Some(report);
                                bail!("guard_rejected: local worker rejected candidate");
                            }
                        }

                        // Forward CheckUpdate downstream if non-terminal.
                        let (child_ready_hash, child_commit_prep) = if let Some(c) = child.as_mut()
                        {
                            let child_prefix = cu_prefix.combine(&local_summary)?;
                            let child_cu = Control::CheckUpdate {
                                edge: c.edge,
                                prepared: child_prep_hash,
                                prefix: child_prefix,
                                total: cu_total,
                                scale_bits: cu_scale_bits,
                                loss_bits: cu_loss_bits,
                                valid: cu_valid,
                            };
                            let c_check_hash = write_control(
                                c.guard.tx.as_mut().unwrap(),
                                &child_cu,
                                &mut c.tx_scratch,
                                deadline,
                                &attempt_stop,
                            )
                            .await?;
                            let (c_resp, c_resp_hash) = read_control_with_parent(
                                c.guard.rx.as_mut().unwrap(),
                                guard.tx.as_mut().unwrap(),
                                &mut c.rx_scratch,
                                &mut c.tx_scratch,
                                deadline,
                                &attempt_stop,
                            )
                            .await?;
                            match c_resp {
                                Control::GuardReady {
                                    edge: cre,
                                    check: crc,
                                    child: _,
                                    end: crend,
                                } => {
                                    ensure!(
                                        cre == c.edge && crc == c_check_hash && crend == c.end,
                                        "child GuardReady binding mismatch"
                                    );
                                    (
                                        c_resp_hash,
                                        guard_commit_binding(
                                            child_prep_hash,
                                            c_check_hash,
                                            c_resp_hash,
                                        ),
                                    )
                                }
                                Control::GuardRejected {
                                    edge: r_edge,
                                    binding: r_binding,
                                    stage: r_stage,
                                    reason: r_reason,
                                    source: r_source,
                                    component: r_comp,
                                    observed_bits,
                                    median_bits,
                                    mad_bits,
                                    threshold_bits,
                                } => {
                                    ensure!(
                                        r_edge == c.edge && r_binding == c_check_hash,
                                        "child GuardRejected binding mismatch"
                                    );
                                    ensure!(
                                        r_stage >= local_end && r_stage < cfg.pipeline.stage_count(),
                                        "child GuardRejected stage {r_stage} outside suffix [{local_end}, {})",
                                        cfg.pipeline.stage_count()
                                    );
                                    let rej_stop = CancellationToken::new();
                                    let fwd_rej = Control::GuardRejected {
                                        edge,
                                        binding: check_hash,
                                        stage: r_stage,
                                        reason: r_reason,
                                        source: r_source,
                                        component: r_comp,
                                        observed_bits,
                                        median_bits,
                                        mad_bits,
                                        threshold_bits,
                                    };
                                    let _ = write_control(
                                        guard.tx.as_mut().unwrap(),
                                        &fwd_rej,
                                        &mut tx_scratch,
                                        deadline.min(Instant::now() + Duration::from_secs(1)),
                                        &rej_stop,
                                    )
                                    .await;
                                    guard.finish_and_flush_tx(deadline).await;
                                    local_guard_rejected = Some(GuardRejectionReport {
                                        stage: r_stage,
                                        reason: r_reason,
                                        source: r_source,
                                        component: r_comp,
                                        component_name: None,
                                        mean_loss: cu_mean_loss.is_finite().then_some(cu_mean_loss),
                                        global_grad_norm: cu_global_norm
                                            .is_finite()
                                            .then_some(cu_global_norm),
                                        observed: observed_bits.map(f64::from_bits),
                                        median: median_bits.map(f64::from_bits),
                                        mad: mad_bits.map(f64::from_bits),
                                        threshold: threshold_bits.map(f64::from_bits),
                                        existing_weights_unsafe: false,
                                        local_origin: false,
                                        consecutive_rejections: 0,
                                        recovery_tier: 1,
                                        local_healthy: false,
                                        fail_closed: false,
                                    });
                                    bail!("guard_rejected: child stage {r_stage} rejected candidate");
                                }
                                other => {
                                    c.guard.set_code(RESET_PROTOCOL);
                                    child_fault = Some(ScoreOutcome::ProtocolViolation);
                                    bail!("expected child GuardReady or GuardRejected, got {other:?}");
                                }
                            }
                        } else {
                            ([0u8; 32], child_prep_hash)
                        };

                        let ready_ctrl = Control::GuardReady {
                            edge,
                            check: check_hash,
                            child: child_ready_hash,
                            end: local_end,
                        };
                        let our_ready_hash = write_control(
                            guard.tx.as_mut().unwrap(),
                            &ready_ctrl,
                            &mut tx_scratch,
                            deadline,
                            &attempt_stop,
                        )
                        .await?;
                        (
                            guard_commit_binding(prep_hash, check_hash, our_ready_hash),
                            child_commit_prep,
                            Some((cu_prefix, cu_total, cu_scale_bits)),
                        )
                    }
                    other => {
                        guard.set_code(RESET_PROTOCOL);
                        parent_fault = Some(ScoreOutcome::ProtocolViolation);
                        bail!("expected CheckUpdate or AbortGuard on /2, got {other:?}");
                    }
                }
            } else {
                (prep_hash, child_prep_hash, None)
            };

        // Wait for parent Commit + clean EOF.
        let (commit_ctrl, decision_hash) = match read_control_typed(
            guard.rx.as_mut().unwrap(),
            &mut rx_scratch,
            &mut tx_scratch,
            deadline,
            &attempt_stop,
        )
        .await
        {
            Ok(v) => v,
            Err(w) => {
                if matches!(w, WireError::Protocol(_)) {
                    guard.set_code(RESET_PROTOCOL);
                }
                let out = w.score_outcome();
                if out != ScoreOutcome::NoChange {
                    parent_fault = Some(out);
                }
                return Err(w.into_error());
            }
        };
        if let Err(w) = expect_eof_typed(guard.rx.as_mut().unwrap(), deadline, &attempt_stop).await {
            if matches!(w, WireError::Protocol(_)) {
                guard.set_code(RESET_PROTOCOL);
            }
            let out = w.score_outcome();
            if out != ScoreOutcome::NoChange {
                parent_fault = Some(out);
            }
            return Err(w.into_error());
        }
        let Control::Commit {
            edge: cm_edge,
            prepared,
            prefix,
            total,
            scale_bits,
        } = commit_ctrl
        else {
            guard.set_code(RESET_PROTOCOL);
            parent_fault = Some(ScoreOutcome::ProtocolViolation);
            bail!("expected Commit, got {commit_ctrl:?}");
        };
        let decision_matches_approved = match approved_decision {
            Some((ap_prefix, ap_total, ap_scale)) => {
                prefix == ap_prefix && total == ap_total && scale_bits == ap_scale
            }
            None => true,
        };
        if cm_edge != edge || prepared != expected_commit_prepared || !decision_matches_approved {
            guard.set_code(RESET_PROTOCOL);
            parent_fault = Some(ScoreOutcome::ProtocolViolation);
            // P0-9: Release mutex BEFORE calling net.accuse!
            let acc = {
                shared.lock().unwrap().sentinel.record_protocol_violation(
                    cfg.run_id,
                    body.from,
                    CutDirection::Forward,
                    remote,
                    edge,
                    attempt_tag,
                    CONTROL_VIOLATION_ITEM,
                )
            };
            if let Some(a) = acc {
                net.accuse(a);
            }
            bail!("Commit edge/prepared/approved-decision binding mismatch");
        }
        let scale = match Summary::verify_commit_decision(
            &prefix,
            &suffix,
            &local_summary,
            &total,
            scale_bits,
            cfg.pipeline.stage_count(),
            cfg.total_params,
        ) {
            Ok(s) => s,
            Err(err) => {
                guard.set_code(RESET_PROTOCOL);
                parent_fault = Some(ScoreOutcome::ProtocolViolation);
                let acc = {
                    shared.lock().unwrap().sentinel.record_protocol_violation(
                        cfg.run_id,
                        body.from,
                        CutDirection::Forward,
                        remote,
                        edge,
                        attempt_tag,
                        CONTROL_VIOLATION_ITEM,
                    )
                };
                if let Some(a) = acc {
                    net.accuse(a);
                }
                return Err(err);
            }
        };
        let global_norm = total.norm()?;
        let mean_loss = machine.loss_sum_f64 / (norm_tokens as f64);

        // On `/1`, stage scaled gradients locally BEFORE forwarding Commit downstream.
        // On `/2`, the guarded candidate is already staged in `WorkerPhase::GuardReady`.
        if !cfg.guarded {
            owner_call(deadline, &attempt_stop, owner.scale_step(handle, scale)).await?;
        }
        let mut commit_pins = vec![client_pin, driver_pin];
        if let Some(c) = child.as_ref() {
            commit_pins.push(c.pin);
        }
        incoming_decision_hash = Some(decision_hash);
        machine.on_commit(net.now(), prep_hash, decision_hash, child.is_some())?;

        let active_stage = match (cfg.role, cfg.stage_generation) {
            (ContactRole::Partial(k), Some(gen_id)) => Some((cfg.run_id, k, gen_id)),
            _ => None,
        };

        // Forward Commit + FIN downstream and wait for Applied + clean EOF.
        let (child_applied_hash, out_dec) = if let Some(c) = child.as_mut() {
            let writer_dl =
                owner_call(deadline, &attempt_stop, owner.mark_commit_started(handle)).await?;
            // P0-4: Reauthorize IMMEDIATELY before downstream Commit transmission (including exact
            // pinned generation ID AND active SPARTA writer-grace deadline)!
            net.authorize_commit_atomic(
                &commit_pins,
                Some(cfg.service_epoch),
                active_stage,
                deadline,
                writer_dl,
                &attempt_stop,
                &cancel,
                false,
                &mut || Ok(()),
            )?;
            let child_prefix = prefix.combine(&local_summary)?;
            let child_commit = Control::Commit {
                edge: c.edge,
                prepared: child_expected_commit_prepared,
                prefix: child_prefix,
                total,
                scale_bits,
            };
            commit_sent_downstream = true;
            // P1-27: Monitor parent disconnect across child Commit write, Applied read, and EOF wait!
            let c_dec_hash = tokio::select! {
                biased;
                _ = guard.tx.as_mut().unwrap().stopped() => {
                    bail!("parent disconnected while forwarding child Commit")
                }
                r = write_control(
                    c.guard.tx.as_mut().unwrap(),
                    &child_commit,
                    &mut c.tx_scratch,
                    deadline,
                    &attempt_stop,
                ) => r?,
            };
            outgoing_decision_hash = Some(c_dec_hash);
            c.guard.tx.as_mut().unwrap().finish()?;
            let (ca_ctrl, ca_hash) = match read_control_with_parent_typed(
                c.guard.rx.as_mut().unwrap(),
                guard.tx.as_mut().unwrap(),
                &mut c.rx_scratch,
                &mut c.tx_scratch,
                deadline,
                &attempt_stop,
            )
            .await
            {
                Ok(v) => v,
                Err(w) => {
                    if matches!(w, WireError::Protocol(_)) {
                        c.guard.set_code(RESET_PROTOCOL);
                    }
                    let out = w.score_outcome();
                    if out != ScoreOutcome::NoChange {
                        child_fault = Some(out);
                    }
                    return Err(w.into_error());
                }
            };
            tokio::select! {
                biased;
                _ = guard.tx.as_mut().unwrap().stopped() => {
                    bail!("parent disconnected while awaiting child Applied EOF")
                }
                r = expect_eof_typed(c.guard.rx.as_mut().unwrap(), deadline, &attempt_stop) => {
                    if let Err(w) = r {
                        if matches!(w, WireError::Protocol(_)) {
                            c.guard.set_code(RESET_PROTOCOL);
                        }
                        let out = w.score_outcome();
                        if out != ScoreOutcome::NoChange {
                            child_fault = Some(out);
                        }
                        return Err(w.into_error());
                    }
                }
            };
            let Control::Applied {
                edge: cae,
                decision: cad,
                end: ca_end,
                updated: ca_upd,
                param_version: ca_ver,
                ..
            } = ca_ctrl
            else {
                c.guard.set_code(RESET_PROTOCOL);
                child_fault = Some(ScoreOutcome::ProtocolViolation);
                bail!("expected child Applied, got {ca_ctrl:?}");
            };
            let child_ver_ok = match c.pin.role {
                ContactRole::Partial(_) => ca_upd && (2..u64::MAX).contains(&ca_ver),
                ContactRole::Full => !ca_upd && ca_ver == 0,
                ContactRole::Observer => false,
            };
            if cae != c.edge || cad != c_dec_hash || ca_end != c.end || !child_ver_ok {
                c.guard.set_code(RESET_PROTOCOL);
                child_fault = Some(ScoreOutcome::ProtocolViolation);
                bail!("child Applied binding or param_version mismatch");
            }
            c.guard.disarm();
            (ca_hash, Some(c_dec_hash))
        } else {
            ([0u8; 32], None)
        };

        // P0-4: Atomic linearization point transitioning `cancel.permit` Pending -> Committing
        // inside ONE `(commit_lock, active_generations, service_slot, org, cancel.permit)` transaction!
        let net_c = net.clone();
        let stop_c = attempt_stop.clone();
        let cancel_c = cancel.clone();
        let svc_epoch = cfg.service_epoch;
        let auth: AuthorizeCommit = Box::new(move |writer_dl, on_auth| {
            net_c.authorize_commit_atomic(
                &commit_pins,
                Some(svc_epoch),
                active_stage,
                deadline,
                writer_dl,
                &stop_c,
                &cancel_c,
                true,
                on_auth,
            )
        });
        let (local_updated, param_version, credit_tokens) =
            owner.commit_or_finish(handle, auth).await?;
        if cfg.guarded && local_updated {
            let _ = owner.record_guard_committed(mean_loss, global_norm).await;
        }
        local_committed = local_updated;
        committed_param_ver = param_version;
        committed_tokens = credit_tokens;

        let app_ctrl = Control::Applied {
            edge,
            decision: decision_hash,
            child: child_applied_hash,
            end: local_end,
            updated: local_updated,
            param_version,
        };
        // P0-6: Preserve bounded receipt flushing for already-issued mutations even if cooperative
        // shutdown fires right after local commit (unless remote peer was banned!).
        let flush_stop = CancellationToken::new();
        let flush_dl = deadline.min(Instant::now() + Duration::from_secs(2));
        let applied_delivered = if net.is_banned(&remote) {
            false
        } else {
            match write_control(
                guard.tx.as_mut().unwrap(),
                &app_ctrl,
                &mut tx_scratch,
                flush_dl,
                &flush_stop,
            )
            .await
            {
                Ok(_) => finish_and_ack(guard.tx.as_mut().unwrap(), flush_dl, &flush_stop)
                    .await
                    .is_ok(),
                Err(_) => false,
            }
        };
        if applied_delivered {
            guard.disarm();
            machine.on_completed()?;
        }
        Ok((
            local_updated,
            param_version,
            credit_tokens,
            decision_hash,
            out_dec,
            Some(mean_loss),
            Some(global_norm),
            Some(scale),
            applied_delivered,
        ))
    }
    .await;

    match serve_res {
        Ok((
            local_updated,
            param_version,
            credit_tokens,
            in_dec,
            out_dec,
            mean_loss,
            global_norm,
            clip_scale,
            applied_delivered,
        )) => {
            cancel_guard.disarm();
            {
                let now = net.now();
                let mut st = shared.lock().unwrap();
                let mut clean_peers = vec![(remote, body.from, CutDirection::Forward)];
                // P0-11: Reward clean validated inbound service symmetrically!
                st.commit_edge_score(
                    cfg.peer_scoring_enabled,
                    cfg.run_id,
                    body.from,
                    remote,
                    body.attempt,
                    ScoreOutcome::Success,
                    now,
                );
                if let Some(c) = &child {
                    st.cooldowns
                        .record_success(cfg.run_id, local_end, c.peer, c.pin.epoch);
                    st.commit_edge_score(
                        cfg.peer_scoring_enabled,
                        cfg.run_id,
                        local_end,
                        c.peer,
                        body.attempt,
                        ScoreOutcome::Success,
                        now,
                    );
                    if st.last_failed_route.get(&(cfg.run_id, local_end)) == Some(&c.peer) {
                        st.last_failed_route.remove(&(cfg.run_id, local_end));
                    }
                    clean_peers.push((c.peer, local_end - 1, CutDirection::Backward));
                }
                st.sentinel
                    .commit_clean_attempt(pending_samples, &clean_peers);
            }
            Ok(AttemptReport {
                attempt: body.attempt,
                window: negotiated_w,
                micros: body.micros,
                mean_loss,
                global_norm,
                clip_scale,
                local_updated,
                param_version,
                credit_tokens,
                commit_unknown: false,
                prepared_reached,
                applied_delivered,
                forward_bytes,
                backward_bytes,
                downstream_peer: child.as_ref().map(|c| c.peer),
                incoming_edge: Some(edge),
                outgoing_edge: child.as_ref().map(|c| c.edge),
                incoming_decision: Some(in_dec),
                outgoing_decision: out_dec,
                interval: (body.to, local_end),
            })
        }
        Err(err) => {
            machine.abort();
            if !local_committed {
                let _ = owner.abort_attempt(handle).await;
            }
            cancel_guard.disarm();
            if let Some(report) = local_guard_rejected {
                return Err(ServeEdgeError::GuardRejected {
                    report: Box::new(report),
                });
            }
            // P1-24 & P0-3 & P0-11: Commit typed `parent_fault` / `child_fault` captured BEFORE
            // owner cleanup (which cancels `attempt_stop`), avoiding cleanup-induced masking!
            {
                let now = net.now();
                let mut st = shared.lock().unwrap();
                if let Some(pf) = parent_fault {
                    st.commit_edge_score(
                        cfg.peer_scoring_enabled,
                        cfg.run_id,
                        body.from,
                        remote,
                        body.attempt,
                        pf,
                        now,
                    );
                }
                if let Some(c) = &child {
                    if child_fault != Some(ScoreOutcome::SentinelRejection) {
                        st.cooldowns.record_failure(
                            cfg.run_id,
                            local_end,
                            c.peer,
                            c.pin.epoch,
                            now,
                        );
                        st.last_failed_route.insert((cfg.run_id, local_end), c.peer);
                    }
                    if let Some(cf) = child_fault {
                        st.commit_edge_score(
                            cfg.peer_scoring_enabled,
                            cfg.run_id,
                            local_end,
                            c.peer,
                            body.attempt,
                            cf,
                            now,
                        );
                    }
                }
            }
            // P0-6: If Commit was transmitted downstream (or local commit already executed),
            // NEVER lose that authoritative fact! Return typed `ServeEdgeError::Uncertain`.
            if commit_sent_downstream || local_committed {
                return Err(ServeEdgeError::Uncertain(Box::new(AttemptReport {
                    attempt: body.attempt,
                    window: negotiated_w,
                    micros: body.micros,
                    mean_loss: None,
                    global_norm: None,
                    clip_scale: None,
                    local_updated: local_committed,
                    param_version: committed_param_ver,
                    credit_tokens: committed_tokens,
                    commit_unknown: commit_sent_downstream && !local_committed,
                    prepared_reached,
                    applied_delivered: false,
                    forward_bytes,
                    backward_bytes,
                    downstream_peer: child.as_ref().map(|c| c.peer),
                    incoming_edge: Some(edge),
                    outgoing_edge: child.as_ref().map(|c| c.edge),
                    incoming_decision: incoming_decision_hash,
                    outgoing_decision: outgoing_decision_hash,
                    interval: (body.to, local_end),
                })));
            }
            shared.lock().unwrap().admitted_aborts += 1;
            Err(ServeEdgeError::Aborted(err))
        }
    }
}
