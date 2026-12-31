//! Dedicated `model-owner` thread hosting one or more independent pipeline stages
//! (`StageHost`), supporting both GPU/CPU Full Trainers (`nn::Optimizer`) and
//! CPU-only Full Observers (`()`), incremental version-coherent CPU freezes,
//! and fenced transactional full-model bootstrap installation.

use std::{
    num::NonZeroU32,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::Thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use tch::{
    Device, Kind, Tensor,
    nn::{self, OptimizerConfig},
};
use tokio::sync::{mpsc, oneshot, watch};

use super::{
    bootstrap::InstallFence,
    descriptor::{RunIdentity, RunInputs, RunPlan, build_run_identity, verify_plan},
    observer::ObserverConfig,
    recovery::{RecoveryAction, RecoveryConfig, RecoveryController, WorkerHealth},
    runtime::{Participation, TrainingConfig},
    safety::TrainingSafetyOptions,
    snapshot::{FrozenImage, FrozenStage, ImagePermit},
    stage_worker::{
        AttemptCancel, AttemptKey, FallbackAdmission, FallbackForwardOut, FallbackSession,
        FallbackStepProgress, OwnedStageInput, OwnerTerminalEvent, StageWorker, WorkerLimits,
        WorkerMetrics,
    },
};
use crate::{
    core::{
        ComponentNormReport, ComponentObservation, DriftWarning,
        optimization::{
            guarded_adamw::{GuardedAdamW, GuardedPipelineOutcome, guarded_optimize_pipeline},
            optimizer_sparta_async_nstep::{
                inspect_stage_grad_summary, inspect_vars_grad_summary, optimize_pipeline,
                scale_stage_grads, step_scaled_stage,
            },
            spike_guard::{
                ComponentDriftMonitor, GuardDecision, GuardViolation, SpikeGuard, SpikeGuardConfig,
                SpikeReason,
            },
        },
    },
    data::{Corpus, CorpusIndex, HostBatch},
    models::{
        checkpoint::{CheckpointSource, LoadedStage, StageStoreRef},
        loss::DEFAULT_LOSS_CHUNK_TOKENS,
        pipeline::evaluate_pipeline,
        spec::{ImageStamp, LoadScope, ModelSpec, StageId, StageStamp, TokenSpec},
        stage::StageContext,
    },
    net::{
        AcceptedRound, AllReduceOutput, GroupOffer, VerifiedFull, VerifiedStageInstall,
        protocol::{
            pipeline::{Attempt, GuardRejectionReport, Summary},
            scheduling::StageControl,
        },
    },
    tch::{Snapshot, Sparta},
};

/// Maximum FP32 scalars copied per incremental freeze maintenance slice on CPU Observers.
const FREEZE_SLICE_ELEMS: usize = 65_536;

/// Per-stage optimizer backing either the legacy unguarded `tch::nn::Optimizer`
/// fast path or the transactional pre-commit [`GuardedAdamW`] engine (ADR 011 §7).
pub(crate) enum StageOptimizer {
    /// Legacy native LibTorch AdamW optimizer (unguarded default path).
    Native(nn::Optimizer),
    /// Transactional FP32 AdamW optimizer validating prospective candidates pre-commit.
    Guarded(Box<GuardedAdamW>),
}

impl StageOptimizer {
    pub(crate) fn zero_grad(&mut self) {
        match self {
            Self::Native(opt) => opt.zero_grad(),
            Self::Guarded(opt) => opt.zero_grad(),
        }
    }

    pub(crate) fn inspect_grad_summary(
        &self,
        stage_id: StageId,
        expected_param_tensors: usize,
        expected_device: Device,
    ) -> Result<Summary> {
        match self {
            Self::Native(opt) => {
                inspect_stage_grad_summary(stage_id, opt, expected_param_tensors, expected_device)
            }
            Self::Guarded(opt) => {
                let vars = opt.trainable_variables();
                inspect_vars_grad_summary(stage_id, &vars, expected_param_tensors, expected_device)
            }
        }
    }

    pub(crate) fn scale_grads(&mut self, scale: f64) -> Result<()> {
        match self {
            Self::Native(opt) => scale_stage_grads(opt, scale),
            Self::Guarded(opt) => {
                ensure!(
                    scale.is_finite() && scale > 0.0 && scale <= 1.0,
                    "invalid gradient scale {scale}"
                );
                let _ng = tch::no_grad_guard();
                let vars = opt.trainable_variables();
                ensure!(!vars.is_empty(), "empty guarded optimizer variable list");
                let mut finites = Vec::with_capacity(vars.len());
                for v in &vars {
                    let mut g = v.grad();
                    ensure!(g.defined(), "missing gradient during scale");
                    let _ = g.f_mul_scalar_(scale)?;
                    finites.push(g.isfinite().all());
                }
                let ok = Tensor::stack(&finites, 0)
                    .all()
                    .to_kind(Kind::Float)
                    .f_to_device(Device::Cpu)?
                    .f_double_value(&[])?;
                ensure!(ok == 1.0, "non-finite scaled gradient");
                Ok(())
            }
        }
    }

    pub(crate) fn step_scaled(&mut self, param_version: u64) -> Result<()> {
        match self {
            Self::Native(opt) => step_scaled_stage(opt),
            Self::Guarded(opt) => {
                let lr = opt.base_lr();
                let cand = opt.prepare_update(1.0, lr, param_version)?;
                opt.commit_prepared(cand, param_version)?;
                opt.zero_grad();
                Ok(())
            }
        }
    }

    pub(crate) fn as_native_mut(&mut self) -> Result<&mut nn::Optimizer> {
        match self {
            Self::Native(opt) => Ok(opt),
            Self::Guarded(_) => bail!("expected native optimizer, found guarded optimizer"),
        }
    }

    pub(crate) fn as_guarded_mut(&mut self) -> Result<&mut GuardedAdamW> {
        match self {
            Self::Guarded(opt) => Ok(opt),
            Self::Native(_) => bail!("expected guarded optimizer, found native optimizer"),
        }
    }

    pub(crate) fn as_guarded(&self) -> Result<&GuardedAdamW> {
        match self {
            Self::Guarded(opt) => Ok(opt),
            Self::Native(_) => bail!("expected guarded optimizer, found native optimizer"),
        }
    }
}

/// Outcome of one guarded Full Trainer optimization attempt on `model-owner`.
#[derive(Clone, Debug)]
pub(crate) enum GuardedStepReport {
    /// Candidate passed every guard check and committed atomically across all stages.
    Committed {
        owner_version: u64,
        mean_loss: f64,
        #[allow(dead_code)]
        global_grad_norm: f64,
        #[allow(dead_code)]
        effective_lr: f64,
        norms: Option<Vec<ComponentNormReport>>,
        drift_warnings: Vec<(String, DriftWarning)>,
    },
    /// Candidate or existing parameter failed guard validation; live weights & moments are untouched.
    Rejected {
        violation: GuardViolation,
        mean_loss: Option<f64>,
        global_grad_norm: Option<f64>,
        component_name: Option<String>,
        consecutive_rejections: u32,
        action: RecoveryAction,
        health: WorkerHealth,
        recovery_generation: u64,
        recoveries_used: u32,
        max_recoveries: u32,
    },
}

/// Outcome of a guarded `/2` Partial pre-commit validation check on `model-owner`.
#[derive(Clone, Debug)]
pub(crate) enum GuardCheckOutcome {
    /// Local stage candidate passed all guard checks and is staged in `WorkerPhase::GuardReady`.
    Ready,
    /// Local global or component guard rejected the candidate atomically before `Commit`.
    Rejected {
        report: GuardRejectionReport,
        #[allow(dead_code)]
        action: RecoveryAction,
        #[allow(dead_code)]
        health: WorkerHealth,
        #[allow(dead_code)]
        recovery_generation: u64,
        #[allow(dead_code)]
        recoveries_used: u32,
        #[allow(dead_code)]
        max_recoveries: u32,
    },
}

/// Outcome of a Tier 2 optimizer reset command on `model-owner`.
#[derive(Clone, Debug)]
pub(crate) enum ResetOptimizerOutcome {
    /// Existing parameters were healthy and all hosted optimizers were atomically reset.
    Reset {
        optimizer_generation: u64,
        effective_lr: f64,
        #[allow(dead_code)]
        health: WorkerHealth,
    },
    /// Existing parameters were discovered unsafe during pre-reset inspection; owner synchronously
    /// latched the publication fence and escalated to Tier 3 (or failed closed if budget exhausted).
    EscalatedUnsafe {
        #[allow(dead_code)]
        violation: GuardViolation,
        action: RecoveryAction,
        #[allow(dead_code)]
        health: WorkerHealth,
        recovery_generation: u64,
        recoveries_used: u32,
        max_recoveries: u32,
    },
}

/// Pure Sans-I/O guard + drift + recovery state confined to the owner thread.
struct TrainerGuardState {
    guard: SpikeGuard,
    drift: ComponentDriftMonitor,
    recovery: RecoveryController,
    base_lr: f64,
    report_every: usize,
    committed_steps: u64,
    #[cfg(feature = "test-hooks")]
    attempt_count: u64,
    #[cfg(feature = "test-hooks")]
    fault_rules: Vec<GuardFaultRule>,
}

#[cfg(feature = "test-hooks")]
#[derive(Clone, Copy, Debug)]
enum GuardFaultKind {
    Spike,
    Drop,
    NanWeights,
    AlwaysSpike,
}

#[cfg(feature = "test-hooks")]
#[derive(Clone, Copy, Debug)]
struct GuardFaultRule {
    attempt: Option<u64>,
    kind: GuardFaultKind,
}

#[cfg(feature = "test-hooks")]
/// Thread-safe, process-env-free fault injection helpers for in-process integration tests
/// (replaces unsafe `std::env::set_var` under multi-threaded Tokio runtimes — ADR 011 P0-12).
pub mod test_faults {
    use std::{collections::VecDeque, sync::Mutex};

    static FAULT_QUEUE: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());

    /// Enqueues one fault directive string (same grammar as `AGORA_GUARD_FAULT`) consumed by
    /// the next guarded trainer/partial owner constructed in this process.
    pub fn push_guard_fault_for_next_owner(spec: impl Into<String>) {
        FAULT_QUEUE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(spec.into());
    }

    /// Clears any unconsumed queued fault directives (called in test teardown).
    pub fn clear_guard_faults() {
        FAULT_QUEUE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    pub(super) fn take_next_fault_spec() -> Option<String> {
        FAULT_QUEUE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
    }
}

#[cfg(feature = "test-hooks")]
fn parse_guard_fault_rules(worker_index: usize) -> Vec<GuardFaultRule> {
    let raw = match test_faults::take_next_fault_spec() {
        Some(s) => s,
        None => match std::env::var("AGORA_GUARD_FAULT") {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        },
    };
    let mut out = Vec::new();
    for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let rest = if let Some(after_w) = token.strip_prefix('w') {
            let Some((idx_s, tail)) = after_w.split_once(':') else {
                continue;
            };
            if idx_s.parse::<usize>().ok() != Some(worker_index) {
                continue;
            }
            tail
        } else {
            token
        };
        if rest == "always_spike" {
            out.push(GuardFaultRule {
                attempt: None,
                kind: GuardFaultKind::AlwaysSpike,
            });
        } else if let Some((kind_s, att_s)) = rest.split_once(':')
            && let Ok(att) = att_s.parse::<u64>()
        {
            let kind = match kind_s {
                "spike" => GuardFaultKind::Spike,
                "drop" => GuardFaultKind::Drop,
                "nan_weights" => GuardFaultKind::NanWeights,
                _ => continue,
            };
            out.push(GuardFaultRule {
                attempt: Some(att),
                kind,
            });
        }
    }
    out
}

impl TrainerGuardState {
    fn new(
        guard_cfg: SpikeGuardConfig,
        rec_cfg: RecoveryConfig,
        base_lr: f64,
        #[cfg(feature = "test-hooks")] worker_index: usize,
    ) -> Result<Self> {
        let report_every = guard_cfg.component_report_every;
        let drift = ComponentDriftMonitor::from_config(&guard_cfg)?;
        Ok(Self {
            guard: SpikeGuard::new(guard_cfg)?,
            drift,
            recovery: RecoveryController::new(rec_cfg)?,
            base_lr,
            report_every,
            committed_steps: 0,
            #[cfg(feature = "test-hooks")]
            attempt_count: 0,
            #[cfg(feature = "test-hooks")]
            fault_rules: parse_guard_fault_rules(worker_index),
        })
    }
}

fn check_existing_weights(
    guard: &SpikeGuard,
    obs: &[ComponentObservation],
) -> Option<GuardViolation> {
    match guard.inspect_components(obs) {
        GuardDecision::Accept => None,
        GuardDecision::Reject(v) => Some(v),
    }
}

fn resolve_component_name<M: ModelSpec>(
    hosts: &HostSet<M, StageOptimizer>,
    stage: Option<u16>,
    component: Option<u16>,
) -> Option<String> {
    let (sid, cid) = (stage?, component?);
    hosts
        .stages
        .iter()
        .find(|h| h.weights.id == sid)
        .and_then(|h| h.optimizer.as_guarded().ok())
        .and_then(|g| g.component_name(cid))
        .map(str::to_string)
}

/// One locally hosted pipeline stage bundling its independent `VarStore`,
/// runnable module, optimizer (or `()` for Observers), and `Sparta` handle.
pub(crate) struct StageHost<T, O = StageOptimizer> {
    pub weights: LoadedStage<T>,
    pub optimizer: O,
    pub sparta: Sparta,
    pub param_version: u64,
    pub stage_round: u64,
}

/// Common prepared metadata returned by both Trainer and Observer owner startup.
pub(crate) struct PreparedCommon {
    pub identity: Arc<RunIdentity>,
    pub device: Device,
    pub parameters: usize,
    pub timings: String,
    pub stamps: ImageStamp,
}

/// Prepared immutable metadata handed back after Trainer owner startup.
pub(crate) struct PreparedTrainer {
    pub common: PreparedCommon,
    pub corpus: Corpus,
    pub base_weights_path: PathBuf,
}

/// Scoped barrier stamp returned by Full (`Full`) or Partial (`One`) owners (ADR 008 §2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum HostedStamp {
    /// Complete dense `0..S` stamp for Full Trainer / Full Observer owners.
    Full(ImageStamp),
    /// Single-stage stamp for a Partial Trainer owner hosting stage `stage.stage_id`.
    One {
        /// Monotonic owner version.
        owner_version: u64,
        /// Hosted stage watermark.
        stage: StageStamp,
    },
}

/// Prepared immutable metadata handed back after Partial Trainer owner startup.
pub(crate) struct PreparedPartial {
    pub identity: Arc<RunIdentity>,
    pub stamp: StageStamp,
    pub owner_version: u64,
    pub device: Device,
    pub parameters: usize,
    pub corpus: Option<Corpus>,
    pub timings: String,
    /// Authoritative owner-emitted terminal outcome stream (P0-6, P0-8).
    pub terminal_rx: mpsc::UnboundedReceiver<OwnerTerminalEvent>,
}

/// Configuration for starting a single-stage Partial Trainer owner.
pub(crate) struct PartialStartConfig {
    pub training: TrainingConfig,
    pub stage_id: StageId,
    pub plan: Option<RunPlan>,
    pub pristine_bootstrap: bool,
    pub worker_limits: WorkerLimits,
    pub safety: TrainingSafetyOptions,
}

/// Shared multi-stage host collection parameterized over optimizer type `O`.
struct HostSet<M: ModelSpec, O> {
    model: M,
    model_dir: PathBuf,
    identity: Arc<RunIdentity>,
    tokens: TokenSpec,
    scope: LoadScope,
    stages: Vec<StageHost<M::Stage, O>>,
    controls: Vec<(StageId, StageControl)>,
    device: Device,
    version: u64,
    started_networking: bool,
    poisoned: bool,
    health: WorkerHealth,
    pending_tier2_reset: bool,
    recovery_generation: u64,
    optimizer_generation: u64,
    weights_dirty_after_apply: bool,
    /// Generation-qualified publication fence: odd = open, even = closed. Every transition
    /// strictly increments the epoch so in-flight SPARTA `PublishFenceToken`s fail closed
    /// even if recovery finishes before a stale dispatch resumes (ADR 011 P0-04).
    publish_epoch: Arc<AtomicU64>,
}

/// Atomically closes the publication fence and advances its epoch to the next even number.
#[inline]
fn close_publish_fence(epoch: &AtomicU64) {
    let mut cur = epoch.load(Ordering::Acquire);
    loop {
        let next = if (cur & 1) == 1 {
            cur.saturating_add(1)
        } else {
            cur.saturating_add(2)
        };
        match epoch.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}

/// Atomically opens the publication fence and advances its epoch to the next odd number.
#[inline]
fn open_publish_fence(epoch: &AtomicU64) {
    let mut cur = epoch.load(Ordering::Acquire);
    loop {
        let next = if (cur & 1) == 0 {
            cur.saturating_add(1)
        } else {
            cur.saturating_add(2)
        };
        match epoch.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}

/// Unified unsafe-existing-weights escalation helper (ADR 011 P0-02, P0-03, P0-04, P0-10):
/// upgrades a pending Tier 2 reservation directly into Tier 3 without double-charging
/// `recoveries_used`, closes the generation-qualified publication fence, and synchronizes
/// `hosts.health` and `hosts.recovery_generation`.
fn escalate_unsafe_weights<M: ModelSpec>(
    hosts: &mut HostSet<M, StageOptimizer>,
    gs: &mut TrainerGuardState,
) -> RecoveryAction {
    let action = if hosts.pending_tier2_reset {
        hosts.pending_tier2_reset = false;
        gs.recovery.escalate_tier2_to_tier3()
    } else {
        gs.recovery.on_existing_weights_unsafe()
    };
    hosts.health = gs.recovery.health;
    hosts.recovery_generation = gs.recovery.recovery_generation;
    close_publish_fence(&hosts.publish_epoch);
    action
}

/// Authoritative owner-emitted recovery notice when any command discovers unsafe existing
/// weights (ADR 011 P0-03).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OwnerRecoveryNotice {
    pub(crate) action: RecoveryAction,
    pub(crate) reason: SpikeReason,
    pub(crate) recovery_generation: u64,
    pub(crate) recoveries_used: u32,
    pub(crate) max_recoveries: u32,
}

impl<M: ModelSpec, O> HostSet<M, O> {
    fn stamp(&self) -> ImageStamp {
        ImageStamp {
            owner_version: self.version,
            stages: self
                .stages
                .iter()
                .map(|s| StageStamp {
                    stage_id: s.weights.id,
                    stage_round: s.stage_round,
                    param_version: s.param_version,
                })
                .collect(),
        }
    }

    fn hosted_stamp(&self) -> Result<HostedStamp> {
        match self.scope {
            LoadScope::Full => Ok(HostedStamp::Full(self.stamp())),
            LoadScope::Stage(k) => {
                let s = self
                    .stages
                    .iter()
                    .find(|h| h.weights.id == k)
                    .with_context(|| format!("stage {k} not installed on partial owner"))?;
                ensure!(
                    s.param_version >= 1
                        && s.param_version <= self.version
                        && self.version < u64::MAX,
                    "invalid partial hosted stamp versions"
                );
                Ok(HostedStamp::One {
                    owner_version: self.version,
                    stage: StageStamp {
                        stage_id: k,
                        stage_round: s.stage_round,
                        param_version: s.param_version,
                    },
                })
            }
        }
    }

    fn stage_mut(&mut self, id: StageId) -> Result<&mut StageHost<M::Stage, O>> {
        self.stages
            .iter_mut()
            .find(|s| s.weights.id == id)
            .with_context(|| format!("stage {id} is not hosted by this owner"))
    }

    fn control_for(&self, id: StageId) -> Option<&StageControl> {
        self.controls
            .iter()
            .find(|(sid, _)| *sid == id)
            .map(|(_, c)| c)
    }

    fn set_controls(&mut self, controls: Vec<(StageId, StageControl)>) -> Result<()> {
        ensure!(
            controls.len() == self.stages.len(),
            "control count {} != stage count {}",
            controls.len(),
            self.stages.len()
        );
        let expected_ids = self.identity.pipeline.scoped_stages(self.scope)?;
        ensure!(
            controls.len() == expected_ids.len(),
            "control count {} != scoped stage count {}",
            controls.len(),
            expected_ids.len()
        );
        for (((id, _), host), expected) in controls.iter().zip(&self.stages).zip(expected_ids) {
            ensure!(
                *id == host.weights.id && *id == expected.id,
                "stage control {id} disagrees with hosted stage {} / expected {}",
                host.weights.id,
                expected.id
            );
        }
        self.controls = controls;
        self.started_networking = true;
        Ok(())
    }

    fn prepare(&mut self, stage: StageId, round: u64) -> Result<usize> {
        ensure!(!self.poisoned, "owner store is poisoned");
        ensure!(
            self.health.may_publish(),
            "owner publication fenced (health={:?}) during prepare",
            self.health
        );
        let host = self.stage_mut(stage)?;
        host.sparta.prepare_indices(round)?;
        Ok(host.sparta.partition_len(round))
    }

    fn accept(
        &mut self,
        stage: StageId,
        offer: GroupOffer,
    ) -> Result<(AcceptedRound, Arc<Snapshot>)> {
        ensure!(!self.poisoned, "owner store is poisoned");
        ensure!(
            self.health.may_publish(),
            "owner publication fenced (health={:?}) during accept",
            self.health
        );
        let expected_layout = self.identity.layouts[usize::from(stage)];
        let g = offer.group();
        ensure!(
            g.run_id == self.identity.plan.run_id
                && g.stage_id == stage
                && g.layout_fingerprint == expected_layout,
            "offer identity mismatch at owner accept for stage {stage}"
        );
        let host = self.stage_mut(stage)?;
        offer.accept(&mut host.sparta)
    }

    fn apply(
        &mut self,
        stage: StageId,
        output: AllReduceOutput,
        active_freeze: &mut Option<ActiveFreeze>,
        #[cfg(feature = "test-hooks")] trace: Option<PathBuf>,
    ) -> Result<usize> {
        ensure!(!self.poisoned, "owner store is poisoned");
        ensure!(
            self.health.may_publish(),
            "owner publication fenced (health={:?}) during apply",
            self.health
        );
        let expected_layout = self.identity.layouts[usize::from(stage)];
        let g = output.group();
        ensure!(
            g.run_id == self.identity.plan.run_id
                && g.stage_id == stage
                && g.layout_fingerprint == expected_layout,
            "output identity mismatch at owner apply for stage {stage}"
        );
        #[cfg(feature = "test-hooks")]
        let key = output.group().snapshot_key();
        let round = output.group().round;
        let next_owner_ver = self
            .version
            .checked_add(1)
            .context("owner version overflow")?;
        let host = self.stage_mut(stage)?;
        let next_param_ver = host
            .param_version
            .checked_add(1)
            .context("stage param version overflow")?;

        // Preserve first-preimage values before mutating live CPU weights so an
        // in-progress incremental Observer freeze never mixes versions.
        if let Some(freeze) = active_freeze.as_mut()
            && let Err(err) = freeze.preserve_before_apply(stage, &host.sparta, output.snapshot())
            && let Some(aborted) = active_freeze.take()
        {
            let _ = aborted.reply.send(Err(err));
        }

        let applied = match output.apply(&mut host.sparta) {
            Ok(n) => n,
            Err(err) => {
                if host.sparta.is_poisoned() {
                    self.poisoned = true;
                    if let Some(aborted) = active_freeze.take() {
                        let _ = aborted
                            .reply
                            .send(Err(anyhow::anyhow!("owner poisoned during apply")));
                    }
                }
                return Err(err);
            }
        };
        if applied > 0 {
            host.param_version = next_param_ver;
            host.stage_round = host.stage_round.max(round);
            self.version = next_owner_ver;
            self.weights_dirty_after_apply = true;
        }
        // Diagnostic trace runs strictly AFTER all authoritative accounting has committed (P1.9).
        #[cfg(feature = "test-hooks")]
        if let Some(path) = trace {
            let host = self.stage_mut(stage)?;
            let selected = host.sparta.snapshot(key)?;
            let digest = blake3::hash(bytemuck::cast_slice(selected.values()));
            std::fs::write(path.with_extension("post"), digest.as_bytes())?;
        }
        Ok(applied)
    }

    fn save(
        &self,
        scope: LoadScope,
        expected_version: Option<u64>,
        dir: &std::path::Path,
        prefix: &str,
    ) -> Result<PathBuf> {
        ensure!(!self.poisoned, "owner store is poisoned");
        ensure!(
            self.health.may_publish(),
            "refusing ordinary save while owner health is {:?} (ADR 011 §9.6)",
            self.health
        );
        if let Some(expected) = expected_version {
            ensure!(
                self.version == expected,
                "model changed before save (expected {expected}, actual {})",
                self.version
            );
        }
        let stores: Vec<StageStoreRef<'_>> = match scope {
            LoadScope::Full => self
                .stages
                .iter()
                .map(|s| StageStoreRef {
                    id: s.weights.id,
                    store: &s.weights.store,
                })
                .collect(),
            LoadScope::Stage(id) => self
                .stages
                .iter()
                .filter(|s| s.weights.id == id)
                .map(|s| StageStoreRef {
                    id: s.weights.id,
                    store: &s.weights.store,
                })
                .collect(),
        };
        self.model
            .save_atomic(&self.identity.pipeline, scope, &stores, dir, prefix)
    }

    fn install_full(
        &mut self,
        verified: VerifiedFull,
        expected_version: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
        mut build_optimizer: impl FnMut(StageId, &nn::VarStore) -> Result<O>,
    ) -> Result<ImageStamp> {
        self.install_full_with_model(
            verified,
            expected_version,
            fence,
            commit_tx,
            |_, sid, store| build_optimizer(sid, store),
        )
    }

    fn install_full_with_model(
        &mut self,
        verified: VerifiedFull,
        expected_version: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
        mut build_optimizer: impl FnMut(&M, StageId, &nn::VarStore) -> Result<O>,
    ) -> Result<ImageStamp> {
        ensure!(!self.poisoned, "owner store is poisoned");
        ensure!(
            !self.started_networking && self.version == expected_version,
            "bootstrap install is only permitted at pristine startup"
        );
        ensure!(
            verified.identity.run_id == self.identity.plan.run_id
                && verified.identity.pipeline.digest() == self.identity.plan.pipeline_digest
                && verified.identity.metadata_digest == self.identity.plan.metadata_digest
                && verified.identity.initial_weights_sha256
                    == self.identity.plan.initial_weights_sha256,
            "verified boundary identity disagrees with local owner identity"
        );
        let stamp = verified.stamp.clone();
        let model_ref = &self.model;
        let installed = verified.set.try_install_all(
            model_ref,
            &self.identity.pipeline,
            self.device,
            |sid, store| build_optimizer(model_ref, sid, store),
        )?;
        let mut new_hosts = Vec::with_capacity(installed.len());
        for s in installed {
            let expected_layout = self.identity.layouts[usize::from(s.stage_id)];
            ensure!(
                s.sparta.layout_fingerprint() == expected_layout,
                "installed stage {} SPARTA layout mismatch",
                s.stage_id
            );
            new_hosts.push(StageHost {
                weights: LoadedStage {
                    id: s.stage_id,
                    store: s.store,
                    module: s.module,
                },
                optimizer: s.optimizer,
                sparta: s.sparta,
                param_version: s.param_version,
                stage_round: s.stage_round,
            });
        }
        // Atomic linearization point: fence + org authorization check + infallible host/version
        // swap execute inside ONE short critical section; old hosts drop strictly outside (P0.2).
        let mut new_hosts = Some(new_hosts);
        let mut old_hosts = None;
        fence.commit_with_tx(|| {
            commit_tx(&mut || {
                self.version = stamp.owner_version;
                old_hosts = Some(std::mem::replace(
                    &mut self.stages,
                    new_hosts.take().unwrap(),
                ));
            })
        })?;
        drop(old_hosts);
        Ok(stamp)
    }

    fn install_stage_with_model(
        &mut self,
        verified: VerifiedStageInstall,
        expected_version: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
        mut build_optimizer: impl FnMut(&M, StageId, &nn::VarStore) -> Result<O>,
    ) -> Result<(u64, StageStamp, usize)> {
        ensure!(!self.poisoned, "owner store is poisoned");
        let LoadScope::Stage(hosted_k) = self.scope else {
            bail!("install_stage is only permitted on a single-stage Partial owner");
        };
        ensure!(
            verified.selected == hosted_k,
            "verified stage {} != hosted stage {hosted_k}",
            verified.selected
        );
        ensure!(
            !self.started_networking && self.version == expected_version,
            "stage bootstrap install is only permitted at pristine startup"
        );
        ensure!(
            verified.identity.run_id == self.identity.plan.run_id
                && verified.identity.pipeline.digest() == self.identity.plan.pipeline_digest
                && verified.identity.metadata_digest == self.identity.plan.metadata_digest
                && verified.identity.initial_weights_sha256
                    == self.identity.plan.initial_weights_sha256,
            "verified stage boundary identity disagrees with local owner identity"
        );
        let stage_stamp = verified.image.stages[usize::from(hosted_k)];
        let owner_version = verified.image.owner_version;
        let desc = self.identity.pipeline.stage(hosted_k)?.clone();
        let ctx = Arc::new(StageContext {
            descriptor: desc.clone(),
            stage_count: self.identity.pipeline.stage_count(),
            device: self.device,
            tokens: self.tokens.clone(),
            pipeline_digest: self.identity.pipeline.digest(),
        });
        let (store, module, sparta) = verified
            .stage
            .try_install(self.device, |root| self.model.build_stage(root, ctx))?;
        desc.validate_store(&store, self.device)?;
        let expected_layout = self.identity.layouts[usize::from(hosted_k)];
        ensure!(
            sparta.layout_fingerprint() == expected_layout,
            "installed stage {hosted_k} SPARTA layout mismatch"
        );
        let params = sparta.total_elems();
        let optimizer = build_optimizer(&self.model, hosted_k, &store)?;
        let mut new_host = Some(vec![StageHost {
            weights: LoadedStage {
                id: hosted_k,
                store,
                module,
            },
            optimizer,
            sparta,
            param_version: stage_stamp.param_version,
            stage_round: stage_stamp.stage_round,
        }]);
        let mut old_hosts = None;
        fence.commit_with_tx(|| {
            commit_tx(&mut || {
                self.version = owner_version;
                old_hosts = Some(std::mem::replace(
                    &mut self.stages,
                    new_host.take().unwrap(),
                ));
            })
        })?;
        drop(old_hosts);
        Ok((owner_version, stage_stamp, params))
    }

    fn build_freeze_stages(&self) -> Result<(ImageStamp, Vec<StageFreezeState>)> {
        ensure!(!self.poisoned, "owner store is poisoned");
        let stamp = self.stamp();
        let mut stages = Vec::with_capacity(self.stages.len());
        for host in &self.stages {
            let total = host.sparta.total_elems();
            let mut buf = Vec::new();
            buf.try_reserve_exact(total).map_err(|_| {
                anyhow::anyhow!("OOM allocating freeze buffer for stage {}", host.weights.id)
            })?;
            buf.resize(total, 0.0f32);
            let bit_words = total.div_ceil(64);
            let mut bits = Vec::new();
            bits.try_reserve_exact(bit_words)
                .map_err(|_| anyhow::anyhow!("OOM allocating preimage bitmap"))?;
            bits.resize(bit_words, 0u64);
            stages.push(StageFreezeState {
                id: host.weights.id,
                cursor: 0,
                values: buf,
                preserved_bits: bits,
            });
        }
        Ok((stamp, stages))
    }
}

struct StageFreezeState {
    id: StageId,
    cursor: usize,
    values: Vec<f32>,
    preserved_bits: Vec<u64>,
}

/// Incremental version-coherent CPU freeze state interleaved with owner commands.
struct ActiveFreeze {
    identity: Arc<RunIdentity>,
    stamp: ImageStamp,
    stages: Vec<StageFreezeState>,
    stage_idx: usize,
    permit: ImagePermit,
    reply: Reply<FrozenImage>,
}

impl ActiveFreeze {
    fn preserve_before_apply(
        &mut self,
        stage_id: StageId,
        sparta: &Sparta,
        snapshot: &Snapshot,
    ) -> Result<()> {
        if let Some(st) = self.stages.get_mut(usize::from(stage_id))
            && st.cursor < st.values.len()
        {
            sparta.preserve_preimages_for_freeze(
                snapshot,
                &mut st.values,
                st.cursor,
                &mut st.preserved_bits,
            )?;
        }
        Ok(())
    }

    /// Advances copying by at most [`FREEZE_SLICE_ELEMS`], returning `true` when complete.
    fn advance_slice<T, O>(&mut self, hosts: &[StageHost<T, O>]) -> Result<bool> {
        let mut budget = FREEZE_SLICE_ELEMS;
        let mut scratch = Vec::new();
        while self.stage_idx < self.stages.len() && budget > 0 {
            let st = &mut self.stages[self.stage_idx];
            let host = &hosts[self.stage_idx];
            let total = st.values.len();
            if st.cursor >= total {
                self.stage_idx += 1;
                continue;
            }
            let take = budget.min(total - st.cursor);
            scratch.resize(take, 0.0f32);
            host.sparta.read_canonical_slice(st.cursor, &mut scratch)?;
            for (offset, &v) in scratch.iter().enumerate() {
                let global = st.cursor + offset;
                let word = global / 64;
                let bit = 1u64 << (global % 64);
                if st.preserved_bits[word] & bit == 0 {
                    st.values[global] = v;
                }
            }
            st.cursor += take;
            budget -= take;
            if st.cursor >= total {
                self.stage_idx += 1;
            }
        }
        Ok(self.stage_idx >= self.stages.len())
    }

    fn finish(self) -> (Reply<FrozenImage>, Result<FrozenImage>) {
        let stages = self
            .stages
            .into_iter()
            .map(|s| FrozenStage {
                id: s.id,
                values: s.values.into_boxed_slice(),
            })
            .collect();
        let img = FrozenImage::new(self.identity, self.stamp, stages, self.permit);
        (self.reply, img)
    }
}

/// Parked same-stage SPARTA apply held outside the normal queue while a Partial
/// pipeline attempt holds the mutation fence (ADR 008 §7).
struct ParkedApply {
    stage: StageId,
    output: Box<AllReduceOutput>,
    #[cfg(feature = "test-hooks")]
    trace: Option<PathBuf>,
    reply: Reply<usize>,
}

/// Optional Full Trainer frozen-CPU fallback service state (ADR 008 §8).
struct FallbackState<T> {
    admission: FallbackAdmission,
    max_replica_bytes: u64,
    worker_limits: WorkerLimits,
    next_id: u64,
    active: Option<(u64, FallbackSession<T>)>,
}

/// Tensor-bearing model state confined exclusively to the `model-owner` OS thread.
enum OwnerState<M: ModelSpec> {
    Trainer {
        hosts: HostSet<M, StageOptimizer>,
        validation: Vec<(Tensor, Tensor)>,
        lr: f64,
        guard_state: Option<Box<TrainerGuardState>>,
        origin: Instant,
        fallback: Option<Box<FallbackState<M::Stage>>>,
        health_tx: watch::Sender<Option<String>>,
        recovery_tx: watch::Sender<Option<OwnerRecoveryNotice>>,
    },
    Observer {
        hosts: HostSet<M, ()>,
    },
    Partial {
        hosts: HostSet<M, StageOptimizer>,
        lr: f64,
        stage_id: StageId,
        guard_state: Option<Box<TrainerGuardState>>,
        worker: Box<StageWorker>,
        parked_apply: Option<ParkedApply>,
        origin: Instant,
        terminal_tx: mpsc::UnboundedSender<OwnerTerminalEvent>,
        health_tx: watch::Sender<Option<String>>,
        recovery_tx: watch::Sender<Option<OwnerRecoveryNotice>>,
    },
}

fn build_stage_optimizer<M: ModelSpec>(
    model: &M,
    identity: &RunIdentity,
    stage_id: StageId,
    store: &nn::VarStore,
    lr: f64,
    guarded: bool,
) -> Result<StageOptimizer> {
    if guarded {
        let desc = identity.pipeline.stage(stage_id)?;
        let groups = model.component_groups(desc)?;
        let opt = GuardedAdamW::new(stage_id, store, desc, groups, lr)?;
        Ok(StageOptimizer::Guarded(Box::new(opt)))
    } else {
        Ok(StageOptimizer::Native(
            nn::AdamW::default().build(store, lr)?,
        ))
    }
}

fn inspect_all_guarded_components<M: ModelSpec>(
    hosts: &HostSet<M, StageOptimizer>,
) -> Result<Vec<ComponentObservation>> {
    let mut obs = Vec::new();
    for host in &hosts.stages {
        let g = host.optimizer.as_guarded()?;
        obs.extend(g.inspect_current_components()?);
    }
    Ok(obs)
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn load_hosts<M: ModelSpec, O>(
    model: M,
    model_dir: PathBuf,
    identity: Arc<RunIdentity>,
    assets: &crate::models::spec::VerifiedAssets,
    scope: LoadScope,
    source: CheckpointSource<'_>,
    device: Device,
    warmup: bool,
    publish_epoch: Arc<AtomicU64>,
    mut build_optimizer: impl FnMut(&M, StageId, &nn::VarStore) -> Result<O>,
) -> Result<(HostSet<M, O>, usize, u128, u128, u128)> {
    let start = Instant::now();
    let loaded = model.load(assets, &identity.pipeline, scope, source, device)?;
    let model_ms = start.elapsed().as_millis();

    let loaded_digest = loaded
        .source
        .full_source_sha256
        .context("model load missing whole-file SHA-256")?;
    ensure!(
        loaded_digest == identity.plan.initial_weights_sha256,
        "loaded initial checkpoint SHA-256 differs from run plan lineage"
    );

    let start = Instant::now();
    let mut hosts = Vec::with_capacity(loaded.stages.len());
    let mut parameters = 0usize;
    let seed = identity.plan.inputs.partition_seed;
    for weights in loaded.stages {
        let expected_layout = identity.layouts[usize::from(weights.id)];
        let optimizer = build_optimizer(&model, weights.id, &weights.store)?;
        let sparta = Sparta::new(&weights.store, seed)?;
        ensure!(
            sparta.layout_fingerprint() == expected_layout,
            "stage {} SPARTA layout mismatch against pipeline metadata",
            weights.id
        );
        parameters += weights
            .store
            .trainable_variables()
            .iter()
            .map(Tensor::numel)
            .sum::<usize>();
        hosts.push(StageHost {
            weights,
            optimizer,
            sparta,
            param_version: 1,
            stage_round: 0,
        });
    }
    let sparta_ms = start.elapsed().as_millis();

    let start = Instant::now();
    if warmup {
        for host in &mut hosts {
            host.sparta.prepare_indices(1)?;
        }
    }
    let warmup_ms = start.elapsed().as_millis();

    let set = HostSet {
        model,
        model_dir,
        identity,
        tokens: assets.metadata().tokens.clone(),
        scope,
        stages: hosts,
        controls: Vec::new(),
        device,
        version: 1,
        started_networking: false,
        poisoned: false,
        health: WorkerHealth::Healthy,
        pending_tier2_reset: false,
        recovery_generation: 0,
        optimizer_generation: 0,
        weights_dirty_after_apply: false,
        publish_epoch,
    };
    Ok((set, parameters, model_ms, sparta_ms, warmup_ms))
}

impl<M: ModelSpec> OwnerState<M> {
    #[allow(clippy::too_many_arguments)]
    fn load_trainer(
        model: M,
        c: &TrainingConfig,
        index: usize,
        plan: Option<RunPlan>,
        fallback_cfg: Option<(u64, WorkerLimits)>,
        safety: &TrainingSafetyOptions,
        health_tx: watch::Sender<Option<String>>,
        recovery_tx: watch::Sender<Option<OwnerRecoveryNotice>>,
        publish_epoch: Arc<AtomicU64>,
    ) -> Result<(Self, PreparedTrainer)> {
        tch::set_num_threads(c.threads);
        let start = Instant::now();
        let index_data = CorpusIndex::inspect(&c.data)?;
        let inspect_ms = start.elapsed().as_millis();

        let start = Instant::now();
        let assets = model.verify_assets(&c.model_dir)?;
        let corpus = Corpus::with_index(index_data, assets.tokenizer());
        let tokenizer_ms = start.elapsed().as_millis();

        let windows = corpus.validation_batches(c.batch, c.context, 4)?;
        let device = c.device.resolve(index, &model)?;
        let validation = windows
            .iter()
            .map(|batch| batch.to_device(device))
            .collect::<Result<_>>()?;

        let source = match c.weights.as_deref() {
            Some(p) => CheckpointSource::Full(p),
            None => CheckpointSource::Base,
        };
        let initial_sha = match c.weights.as_deref() {
            Some(p) => sha256_file(p)?,
            None => assets.metadata().base_weights_sha256,
        };
        let identity = Arc::new(build_run_identity(
            &model,
            &c.split,
            RunInputs::from_training(c)?,
            *corpus.id.as_bytes(),
            initial_sha,
            &c.run_setup(plan.as_ref())?,
        )?);
        // P0-1: Verify any imported RunPlan against locally built identity before binding!
        if let Some(imported) = plan {
            let verified_plan = verify_plan(&model, imported)?;
            ensure!(
                identity.plan.run_id == verified_plan.plan.run_id
                    && identity.plan.pipeline_digest == verified_plan.plan.pipeline_digest
                    && identity.plan.corpus_id == verified_plan.plan.corpus_id
                    && identity.plan.initial_weights_sha256
                        == verified_plan.plan.initial_weights_sha256
                    && identity.plan.inputs == verified_plan.plan.inputs
                    && identity.layouts == verified_plan.layouts
                    && identity.plan.policy.limits == verified_plan.plan.policy.limits,
                "local Full/fallback trainer configuration disagrees with imported --run-plan"
            );
        }

        let lr = c.lr;
        let guarded = safety.is_guarded();
        let guard_state = if let Some(gcfg) = safety.active_guard() {
            Some(Box::new(TrainerGuardState::new(
                gcfg.clone(),
                safety.effective_recovery(),
                lr,
                #[cfg(feature = "test-hooks")]
                index,
            )?))
        } else {
            None
        };
        let warmup = !matches!(c.participation, Participation::Solo);
        let id_ref = identity.clone();
        let (hosts, parameters, model_ms, sparta_ms, warmup_ms) = load_hosts(
            model,
            c.model_dir.clone(),
            identity.clone(),
            &assets,
            LoadScope::Full,
            source,
            device,
            warmup,
            publish_epoch,
            |m, sid, store| build_stage_optimizer(m, &id_ref, sid, store, lr, guarded),
        )?;
        // Validate initial weights against hard guard limits before exposing the model (ADR 011 §9.10).
        if let Some(gs) = guard_state.as_ref() {
            let obs = inspect_all_guarded_components(&hosts)?;
            if let Some(v) = check_existing_weights(&gs.guard, &obs) {
                bail!("initial checkpoint failed spike-guard existing-weight check: {v:?}");
            }
        }
        let stamps = hosts.stamp();
        let timings = format!(
            "requested={:?} inspect_ms={inspect_ms} tokenizer_ms={tokenizer_ms} model_ms={model_ms} sparta_ms={sparta_ms} warmup_ms={warmup_ms}",
            c.device
        );
        let fallback = fallback_cfg.map(|(max_replica_bytes, worker_limits)| {
            Box::new(FallbackState {
                admission: FallbackAdmission::default(),
                max_replica_bytes,
                worker_limits,
                next_id: 1,
                active: None,
            })
        });
        Ok((
            Self::Trainer {
                hosts,
                validation,
                lr,
                guard_state,
                origin: Instant::now(),
                fallback,
                health_tx,
                recovery_tx,
            },
            PreparedTrainer {
                common: PreparedCommon {
                    identity,
                    device,
                    parameters,
                    timings,
                    stamps,
                },
                corpus,
                base_weights_path: c
                    .weights
                    .clone()
                    .unwrap_or_else(|| assets.base_weights_path()),
            },
        ))
    }

    fn load_observer(model: M, c: &ObserverConfig) -> Result<(Self, PreparedCommon)> {
        tch::set_num_threads(c.threads);
        let start = Instant::now();
        let identity = Arc::new(verify_plan(&model, c.plan.clone())?);
        let assets = model.verify_assets(&c.model_dir)?;
        let verify_ms = start.elapsed().as_millis();

        let source = match c.weights.as_deref() {
            Some(p) => CheckpointSource::Full(p),
            None => CheckpointSource::Base,
        };
        let (hosts, parameters, model_ms, sparta_ms, warmup_ms) = load_hosts(
            model,
            c.model_dir.clone(),
            identity.clone(),
            &assets,
            LoadScope::Full,
            source,
            Device::Cpu,
            true,
            Arc::new(AtomicU64::new(1)),
            |_, _, _| Ok(()),
        )?;
        let stamps = hosts.stamp();
        let timings = format!(
            "role=observer verify_ms={verify_ms} model_ms={model_ms} sparta_ms={sparta_ms} warmup_ms={warmup_ms}"
        );
        Ok((
            Self::Observer { hosts },
            PreparedCommon {
                identity,
                device: Device::Cpu,
                parameters,
                timings,
                stamps,
            },
        ))
    }

    fn load_partial(
        model: M,
        cfg: &PartialStartConfig,
        index: usize,
        health_tx: watch::Sender<Option<String>>,
        recovery_tx: watch::Sender<Option<OwnerRecoveryNotice>>,
        publish_epoch: Arc<AtomicU64>,
    ) -> Result<(Self, PreparedPartial)> {
        let c = &cfg.training;
        tch::set_num_threads(c.threads);
        let start = Instant::now();
        let assets = model.verify_assets(&c.model_dir)?;
        let device = c.device.resolve(index, &model)?;
        let assets_ms = start.elapsed().as_millis();

        // P1-3: Library-level enforcement that every Partial bootstrap requires a verified plan.
        if cfg.pristine_bootstrap {
            ensure!(
                cfg.plan.is_some(),
                "partial startup bootstrap from observer requires a verified RunPlan"
            );
        }

        let (identity, corpus, inspect_ms) = if let Some(plan) = cfg.plan.clone() {
            c.run_setup(Some(&plan))?;
            let identity = Arc::new(verify_plan(&model, plan)?);
            let s = identity.pipeline.stage_count();
            ensure!(s >= 2, "partial trainer requires stage_count >= 2");
            ensure!(
                cfg.stage_id < s,
                "partial stage {} out of range for S={s}",
                cfg.stage_id
            );
            // P1-1: Compile configured split and verify exact digest, inputs, and RoundLimits!
            let compiled_split = model.pipeline(&c.split)?;
            ensure!(
                compiled_split.digest() == identity.plan.pipeline_digest,
                "configured pipeline split disagrees with verified run plan"
            );
            let expected_limits = crate::net::protocol::matchmaking::RoundLimits::new(c.timeout)?;
            ensure!(
                expected_limits == identity.plan.policy.limits,
                "configured timeout/limits disagree with verified run plan"
            );
            let expected_inputs = RunInputs::from_training(c)?;
            ensure!(
                expected_inputs == identity.plan.inputs,
                "partial training inputs disagree with verified run plan"
            );
            let t0 = Instant::now();
            let corpus = if cfg.stage_id == 0 {
                let idx = CorpusIndex::inspect(&c.data)?;
                ensure!(
                    idx.corpus_id() == identity.plan.corpus_id,
                    "stage-0 corpus_id disagrees with verified run plan"
                );
                Some(Corpus::with_index(idx, assets.tokenizer()))
            } else {
                None
            };
            (identity, corpus, t0.elapsed().as_millis())
        } else {
            ensure!(
                cfg.stage_id == 0,
                "downstream partial stage {} requires a verified --run-plan",
                cfg.stage_id
            );
            let t0 = Instant::now();
            let idx = CorpusIndex::inspect(&c.data)?;
            let corpus = Corpus::with_index(idx, assets.tokenizer());
            let initial_sha = match c.weights.as_deref() {
                Some(p) => sha256_file(p)?,
                None => assets.metadata().base_weights_sha256,
            };
            let identity = Arc::new(build_run_identity(
                &model,
                &c.split,
                RunInputs::from_training(c)?,
                *corpus.id.as_bytes(),
                initial_sha,
                &c.run_setup(None)?,
            )?);
            ensure!(
                identity.pipeline.stage_count() >= 2,
                "partial trainer requires stage_count >= 2"
            );
            (identity, Some(corpus), t0.elapsed().as_millis())
        };

        let scope = LoadScope::Stage(cfg.stage_id);
        let lr = c.lr;
        let guarded = cfg.safety.is_guarded();
        let guard_state = if let Some(gcfg) = cfg.safety.active_guard() {
            Some(Box::new(TrainerGuardState::new(
                gcfg.clone(),
                cfg.safety.effective_recovery(),
                lr,
                #[cfg(feature = "test-hooks")]
                index,
            )?))
        } else {
            None
        };
        let (hosts, parameters, model_ms, sparta_ms, warmup_ms) = if cfg.pristine_bootstrap {
            ensure!(
                c.weights.is_none(),
                "cannot combine --weights with Observer stage bootstrap"
            );
            let set = HostSet {
                model,
                model_dir: c.model_dir.clone(),
                identity: identity.clone(),
                tokens: assets.metadata().tokens.clone(),
                scope,
                stages: Vec::new(),
                controls: Vec::new(),
                device,
                version: 1,
                started_networking: false,
                poisoned: false,
                health: WorkerHealth::Healthy,
                pending_tier2_reset: false,
                recovery_generation: 0,
                optimizer_generation: 0,
                weights_dirty_after_apply: false,
                publish_epoch: publish_epoch.clone(),
            };
            (set, 0, 0, 0, 0)
        } else {
            let source = match c.weights.as_deref() {
                Some(p) => CheckpointSource::Full(p),
                None => CheckpointSource::Base,
            };
            let id_ref = identity.clone();
            load_hosts(
                model,
                c.model_dir.clone(),
                identity.clone(),
                &assets,
                scope,
                source,
                device,
                true,
                publish_epoch.clone(),
                |m, sid, store| build_stage_optimizer(m, &id_ref, sid, store, lr, guarded),
            )?
        };
        // P0-02: Certify initial Partial weights against SpikeGuard hard limits before startup!
        if !cfg.pristine_bootstrap
            && let Some(gs) = guard_state.as_ref()
        {
            let obs = inspect_all_guarded_components(&hosts)?;
            if let Some(v) = check_existing_weights(&gs.guard, &obs) {
                bail!("initial partial weights failed hard spike-guard check: {v:?}");
            }
        }

        let stamp = StageStamp {
            stage_id: cfg.stage_id,
            stage_round: 0,
            param_version: 1,
        };
        let timings = format!(
            "role=partial stage={} requested={:?} assets_ms={assets_ms} inspect_ms={inspect_ms} model_ms={model_ms} sparta_ms={sparta_ms} warmup_ms={warmup_ms}",
            cfg.stage_id, c.device
        );
        let owner_version = hosts.version;
        let (terminal_tx, terminal_rx) = mpsc::unbounded_channel();
        Ok((
            Self::Partial {
                hosts,
                lr,
                stage_id: cfg.stage_id,
                guard_state,
                worker: Box::new(StageWorker::new(cfg.worker_limits)),
                parked_apply: None,
                origin: Instant::now(),
                terminal_tx,
                health_tx,
                recovery_tx,
            },
            PreparedPartial {
                identity,
                stamp,
                owner_version,
                device,
                parameters,
                corpus,
                timings,
                terminal_rx,
            },
        ))
    }

    fn step(&mut self, batch: HostBatch, step: usize, tokens: u64) -> Result<f64> {
        let Self::Trainer {
            hosts,
            fallback,
            health_tx,
            ..
        } = self
        else {
            bail!("non-full trainer owner cannot execute local full-pipeline steps");
        };
        if hosts.poisoned {
            let _ = health_tx.send(Some("full trainer store is poisoned".into()));
            bail!("owner store is poisoned");
        }
        let step_start = Instant::now();
        // Preflight every version and credit increment BEFORE mutating weights (P1.9).
        let next_owner_ver = hosts
            .version
            .checked_add(1)
            .context("owner version overflow")?;
        for s in &hosts.stages {
            s.param_version
                .checked_add(1)
                .context("stage param version overflow")?;
        }
        for (_, c) in &hosts.controls {
            let p = c.progress();
            ensure!(
                p.mode == crate::net::protocol::AveragingMode::Normal,
                "non-Normal stage control on trainer"
            );
            let next_tok = p
                .since_sync_tokens
                .checked_add(tokens)
                .context("token overflow")?;
            // Conservative upper-bound check against u64::MAX including potential rollback.
            ensure!(next_tok <= u64::MAX / 2, "stage credit headroom exhausted");
        }
        let (x, y) = batch.to_device(hosts.device)?;
        let mut modules = Vec::with_capacity(hosts.stages.len());
        let mut optimizers = Vec::with_capacity(hosts.stages.len());
        for s in &mut hosts.stages {
            modules.push(&s.weights.module);
            optimizers.push(s.optimizer.as_native_mut()?);
        }
        let value = optimize_pipeline(&modules, &mut optimizers, &x, &y, step)?;
        hosts.version = next_owner_ver;
        for s in &mut hosts.stages {
            s.param_version += 1;
        }
        for (_, c) in &hosts.controls {
            c.record_step(tokens)?;
        }
        if let Some(fb) = fallback.as_mut() {
            fb.admission.record_local_step(step_start.elapsed());
        }
        Ok(value)
    }

    fn guarded_step(&mut self, batch: HostBatch, tokens: u64) -> Result<GuardedStepReport> {
        let Self::Trainer {
            hosts,
            guard_state,
            fallback,
            health_tx,
            ..
        } = self
        else {
            bail!("non-full trainer owner cannot execute local guarded steps");
        };
        if hosts.poisoned {
            let _ = health_tx.send(Some("full trainer store is poisoned".into()));
            bail!("owner store is poisoned");
        }
        let gs = guard_state
            .as_mut()
            .context("guarded_step called on unguarded trainer owner")?;
        ensure!(
            hosts.health.may_publish() && !hosts.pending_tier2_reset,
            "guarded training refused while owner health is {:?}",
            hosts.health
        );
        let step_start = Instant::now();
        let next_owner_ver = hosts
            .version
            .checked_add(1)
            .context("owner version overflow")?;
        for s in &hosts.stages {
            s.param_version
                .checked_add(1)
                .context("stage param version overflow")?;
        }
        for (_, c) in &hosts.controls {
            let p = c.progress();
            ensure!(
                p.mode == crate::net::protocol::AveragingMode::Normal,
                "non-Normal stage control on trainer"
            );
            let next_tok = p
                .since_sync_tokens
                .checked_add(tokens)
                .context("token overflow")?;
            ensure!(next_tok <= u64::MAX / 2, "stage credit headroom exhausted");
        }

        #[cfg(feature = "test-hooks")]
        let (inject_grad_scale, inject_loss_override) = {
            gs.attempt_count = gs.attempt_count.saturating_add(1);
            let cur = gs.attempt_count;
            let mut gscale = None;
            let mut loverride = None;
            let mut corrupt_nan = false;
            for rule in &gs.fault_rules {
                match rule.kind {
                    GuardFaultKind::AlwaysSpike => gscale = Some(1e6),
                    GuardFaultKind::Spike if rule.attempt == Some(cur) => gscale = Some(1e6),
                    GuardFaultKind::Drop if rule.attempt == Some(cur) => loverride = Some(0.01),
                    GuardFaultKind::NanWeights if rule.attempt == Some(cur) => corrupt_nan = true,
                    _ => {}
                }
            }
            if corrupt_nan && let Some(s0) = hosts.stages.first() {
                let _ng = tch::no_grad_guard();
                if let Some(v) = s0.weights.store.trainable_variables().first() {
                    let nan_t = tch::Tensor::full_like(v, f64::NAN);
                    let mut v_mut = v.shallow_clone();
                    v_mut.f_copy_(&nan_t)?;
                    hosts.weights_dirty_after_apply = true;
                }
            }
            (gscale, loverride)
        };

        // If SPARTA applied weights since the last verified state, re-check existing parameters
        // BEFORE running forward/backward so unsafe weights latch Tier 3 immediately (ADR 011 §9.7).
        if hosts.weights_dirty_after_apply {
            let existing_obs = inspect_all_guarded_components(hosts)?;
            if let Some(violation) = check_existing_weights(&gs.guard, &existing_obs) {
                let comp_name = resolve_component_name(hosts, violation.stage, violation.component);
                let action = escalate_unsafe_weights(hosts, gs);
                if let Some(fb) = fallback.as_mut()
                    && let Some((_, sess)) = fb.active.take()
                {
                    sess.cancel_now();
                }
                return Ok(GuardedStepReport::Rejected {
                    component_name: comp_name,
                    violation,
                    mean_loss: None,
                    global_grad_norm: None,
                    consecutive_rejections: gs.recovery.consecutive_rejections,
                    action,
                    health: hosts.health,
                    recovery_generation: hosts.recovery_generation,
                    recoveries_used: gs.recovery.recoveries_used,
                    max_recoveries: gs.recovery.config().max_recoveries,
                });
            }
            hosts.weights_dirty_after_apply = false;
        }

        let effective_lr = gs.recovery.effective_lr(gs.base_lr);
        let (x, y) = batch.to_device(hosts.device)?;
        let param_versions: Vec<u64> = hosts.stages.iter().map(|s| s.param_version).collect();
        let mut modules = Vec::with_capacity(hosts.stages.len());
        let mut optimizers = Vec::with_capacity(hosts.stages.len());
        for s in &mut hosts.stages {
            modules.push(&s.weights.module);
            optimizers.push(s.optimizer.as_guarded_mut()?);
        }
        let outcome = guarded_optimize_pipeline(
            &modules,
            &mut optimizers,
            &param_versions,
            &mut gs.guard,
            &x,
            &y,
            effective_lr,
            #[cfg(feature = "test-hooks")]
            inject_grad_scale,
            #[cfg(feature = "test-hooks")]
            inject_loss_override,
        )?;
        match outcome {
            GuardedPipelineOutcome::Committed {
                mean_loss,
                global_grad_norm,
                effective_lr,
                component_observations,
                ..
            } => {
                let mut drift_warnings = Vec::new();
                for obs in &component_observations {
                    if let Some(w) = gs.drift.observe(obs.stage, obs.component, obs.rms_after()) {
                        let name = resolve_component_name(hosts, Some(w.stage), Some(w.component))
                            .unwrap_or_else(|| format!("component.{}", w.component));
                        drift_warnings.push((name, w));
                    }
                }
                gs.recovery.on_committed();
                gs.committed_steps = gs.committed_steps.saturating_add(1);
                hosts.health = gs.recovery.health;
                hosts.version = next_owner_ver;
                for s in &mut hosts.stages {
                    s.param_version += 1;
                }
                for (_, c) in &hosts.controls {
                    if let Err(err) = c.record_step(tokens) {
                        // P0-01: Post-mutation credit accounting failure MUST poison the owner!
                        hosts.poisoned = true;
                        close_publish_fence(&hosts.publish_epoch);
                        let reason =
                            format!("owner poisoned after guarded commit credit failure: {err:#}");
                        let _ = health_tx.send(Some(reason.clone()));
                        bail!(reason);
                    }
                }
                if let Some(fb) = fallback.as_mut() {
                    fb.admission.record_local_step(step_start.elapsed());
                }
                let norms = if gs.report_every > 0
                    && gs.committed_steps.is_multiple_of(gs.report_every as u64)
                {
                    let mut all_reports = Vec::new();
                    for s in &hosts.stages {
                        if let Ok(g) = s.optimizer.as_guarded() {
                            all_reports.extend(g.format_norm_reports(&component_observations));
                        }
                    }
                    Some(all_reports)
                } else {
                    None
                };
                Ok(GuardedStepReport::Committed {
                    owner_version: next_owner_ver,
                    mean_loss,
                    global_grad_norm,
                    effective_lr,
                    norms,
                    drift_warnings,
                })
            }
            GuardedPipelineOutcome::CommitFailed(err) => {
                // P0-01: Irreversible failure AFTER mutation began -> poison synchronously!
                hosts.poisoned = true;
                close_publish_fence(&hosts.publish_epoch);
                if let Some(fb) = fallback.as_mut()
                    && let Some((_, sess)) = fb.active.take()
                {
                    sess.cancel_now();
                }
                let reason = format!("owner poisoned during irreversible guarded commit: {err:#}");
                let _ = health_tx.send(Some(reason.clone()));
                bail!(reason);
            }
            GuardedPipelineOutcome::Rejected {
                violation,
                mean_loss,
                global_grad_norm,
                component_name,
            } => {
                let action = if violation.existing_weights_unsafe {
                    escalate_unsafe_weights(hosts, gs)
                } else {
                    let a = gs.recovery.on_rejected(false);
                    hosts.health = gs.recovery.health;
                    hosts.recovery_generation = gs.recovery.recovery_generation;
                    a
                };
                if matches!(action, RecoveryAction::ResetOptimizer) {
                    hosts.pending_tier2_reset = true;
                }
                if matches!(
                    action,
                    RecoveryAction::EnterHealMode | RecoveryAction::FailClosed
                ) {
                    close_publish_fence(&hosts.publish_epoch);
                    if let Some(fb) = fallback.as_mut()
                        && let Some((_, sess)) = fb.active.take()
                    {
                        sess.cancel_now();
                    }
                    // Note (P0-03 / High P1-1): Do NOT send `recovery_tx` here because this
                    // `guarded_step` returns `GuardedStepReport::Rejected` directly with full
                    // observation and provenance; sending `recovery_tx` would race against it.
                }
                Ok(GuardedStepReport::Rejected {
                    violation,
                    mean_loss,
                    global_grad_norm,
                    component_name,
                    consecutive_rejections: gs.recovery.consecutive_rejections,
                    action,
                    health: hosts.health,
                    recovery_generation: hosts.recovery_generation,
                    recoveries_used: gs.recovery.recoveries_used,
                    max_recoveries: gs.recovery.config().max_recoveries,
                })
            }
        }
    }

    fn reset_optimizer(&mut self) -> Result<ResetOptimizerOutcome> {
        let (hosts, guard_state, fallback, recovery_tx, partial_worker) = match self {
            Self::Trainer {
                hosts,
                guard_state,
                fallback,
                recovery_tx,
                ..
            } => (hosts, guard_state, fallback.as_mut(), recovery_tx, None),
            Self::Partial {
                hosts,
                guard_state,
                worker,
                recovery_tx,
                ..
            } => (hosts, guard_state, None, recovery_tx, Some(worker)),
            Self::Observer { .. } => bail!("observer has no optimizer to reset"),
        };
        ensure!(!hosts.poisoned, "owner store is poisoned");
        // P0-10: Never reset moments while a Partial pipeline attempt is active!
        if let Some(worker) = partial_worker {
            ensure!(
                !worker.is_active(),
                "cannot reset Partial optimizer while an attempt is active"
            );
        }
        let gs = guard_state
            .as_mut()
            .context("reset_optimizer called on unguarded owner")?;
        // Inspect existing weights BEFORE resetting moments; unsafe weights escalate directly to
        // Tier 3 WITHOUT double-charging `recoveries_used` (ADR 011 §9.5, P0-10).
        let existing_obs = inspect_all_guarded_components(hosts)?;
        if let Some(violation) = check_existing_weights(&gs.guard, &existing_obs) {
            let action = escalate_unsafe_weights(hosts, gs);
            if let Some(fb) = fallback
                && let Some((_, sess)) = fb.active.take()
            {
                sess.cancel_now();
            }
            let _ = recovery_tx.send(Some(OwnerRecoveryNotice {
                action,
                reason: violation.reason,
                recovery_generation: hosts.recovery_generation,
                recoveries_used: gs.recovery.recoveries_used,
                max_recoveries: gs.recovery.config().max_recoveries,
            }));
            return Ok(ResetOptimizerOutcome::EscalatedUnsafe {
                violation,
                action,
                health: hosts.health,
                recovery_generation: hosts.recovery_generation,
                recoveries_used: gs.recovery.recoveries_used,
                max_recoveries: gs.recovery.config().max_recoveries,
            });
        }
        // P0-10: Two-phase atomic moment reset across ALL stages (zero mutation on failure!).
        let mut staged_moments = Vec::with_capacity(hosts.stages.len());
        for s in &hosts.stages {
            staged_moments.push(s.optimizer.as_guarded()?.prepare_reset_moments()?);
        }
        let next_opt_gen = hosts
            .optimizer_generation
            .checked_add(1)
            .context("optimizer generation overflow")?;
        for (s, fresh) in hosts.stages.iter_mut().zip(staged_moments) {
            s.optimizer.as_guarded_mut()?.commit_reset_moments(fresh);
        }
        hosts.optimizer_generation = next_opt_gen;
        gs.recovery.on_optimizer_reset();
        hosts.pending_tier2_reset = false;
        hosts.health = gs.recovery.health;
        hosts.weights_dirty_after_apply = false;
        let effective_lr = gs.recovery.effective_lr(gs.base_lr);
        Ok(ResetOptimizerOutcome::Reset {
            optimizer_generation: hosts.optimizer_generation,
            effective_lr,
            health: hosts.health,
        })
    }

    fn begin_recovery(&mut self, _reason: SpikeReason) -> Result<(u64, u64, Vec<StageStamp>)> {
        let (hosts, guard_state, parked_apply, fallback) = match self {
            Self::Trainer {
                hosts,
                guard_state,
                fallback,
                ..
            } => (hosts, guard_state, None, fallback.as_mut()),
            Self::Partial {
                hosts,
                guard_state,
                parked_apply,
                ..
            } => (hosts, guard_state, Some(parked_apply), None),
            Self::Observer { .. } => bail!("observer does not run trainer recovery"),
        };
        ensure!(!hosts.poisoned, "owner store is poisoned");
        let gs = guard_state
            .as_mut()
            .context("begin_recovery called on unguarded owner")?;
        if gs.recovery.health != WorkerHealth::Quiescing
            && gs.recovery.health != WorkerHealth::Healing
        {
            let _ = escalate_unsafe_weights(hosts, gs);
        } else {
            close_publish_fence(&hosts.publish_epoch);
            hosts.pending_tier2_reset = false;
        }
        if gs.recovery.health == WorkerHealth::Quiescing {
            gs.recovery.on_heal_started()?;
        }
        hosts.health = gs.recovery.health;
        hosts.recovery_generation = gs.recovery.recovery_generation;
        // Discard any parked SPARTA apply or active fallback session immediately on fence!
        if let Some(pa) = parked_apply
            && let Some(parked) = pa.take()
        {
            let _ = parked.reply.send(Err(anyhow::anyhow!(
                "owner entered recovery; discarding parked SPARTA apply"
            )));
        }
        if let Some(fb) = fallback
            && let Some((_, sess)) = fb.active.take()
        {
            sess.cancel_now();
        }
        let stamps = hosts
            .stages
            .iter()
            .map(|s| StageStamp {
                stage_id: s.weights.id,
                stage_round: s.stage_round,
                param_version: s.param_version,
            })
            .collect();
        Ok((hosts.recovery_generation, hosts.version, stamps))
    }

    fn install_recovery_checkpoint(
        &mut self,
        path: PathBuf,
        expected_artifact_sha256: [u8; 32],
        expected_recovery_gen: u64,
    ) -> Result<(ImageStamp, u64, f64)> {
        let Self::Trainer {
            hosts,
            lr,
            guard_state,
            ..
        } = self
        else {
            bail!("install_recovery_checkpoint is only valid on Full Trainer owner");
        };
        ensure!(!hosts.poisoned, "owner store is poisoned");
        ensure!(
            matches!(
                hosts.health,
                WorkerHealth::Healing | WorkerHealth::Verifying
            ) && hosts.recovery_generation == expected_recovery_gen,
            "recovery checkpoint install rejected (health={:?}, gen={})",
            hosts.health,
            hosts.recovery_generation
        );
        let gs = guard_state
            .as_mut()
            .context("install_recovery_checkpoint called on unguarded owner")?;
        let actual_sha = sha256_file(&path)?;
        ensure!(
            actual_sha == expected_artifact_sha256,
            "recovery checkpoint SHA-256 mismatch before load"
        );
        let assets = hosts.model.verify_assets(&hosts.model_dir)?;
        let loaded = hosts.model.load(
            &assets,
            &hosts.identity.pipeline,
            LoadScope::Full,
            CheckpointSource::Full(&path),
            hosts.device,
        )?;
        ensure!(
            loaded.source.full_source_sha256 == Some(expected_artifact_sha256),
            "loaded recovery checkpoint SHA-256 differs from verified digest"
        );
        let seed = hosts.identity.plan.inputs.partition_seed;
        let next_owner_ver = hosts
            .version
            .checked_add(1)
            .context("owner version overflow")?;
        ensure!(next_owner_ver < u64::MAX, "owner version ceiling reached");
        let mut new_hosts = Vec::with_capacity(loaded.stages.len());
        let mut new_obs = Vec::new();
        ensure!(
            loaded.stages.len() == hosts.stages.len(),
            "recovery checkpoint stage count {} != hosted {}",
            loaded.stages.len(),
            hosts.stages.len()
        );
        for (weights, old_host) in loaded.stages.into_iter().zip(&hosts.stages) {
            ensure!(
                weights.id == old_host.weights.id,
                "recovery stage ordering mismatch"
            );
            let expected_layout = hosts.identity.layouts[usize::from(weights.id)];
            let sparta = Sparta::new(&weights.store, seed)?;
            ensure!(
                sparta.layout_fingerprint() == expected_layout,
                "recovery stage {} SPARTA layout mismatch",
                weights.id
            );
            let opt = build_stage_optimizer(
                &hosts.model,
                &hosts.identity,
                weights.id,
                &weights.store,
                *lr,
                true,
            )?;
            new_obs.extend(opt.as_guarded()?.inspect_current_components()?);
            let next_pv = old_host
                .param_version
                .checked_add(1)
                .context("stage param version overflow")?;
            new_hosts.push(StageHost {
                weights,
                optimizer: opt,
                sparta,
                param_version: next_pv,
                stage_round: old_host.stage_round,
            });
        }
        if let Some(v) = check_existing_weights(&gs.guard, &new_obs) {
            bail!("recovery checkpoint failed hard weight validation: {v:?}");
        }
        hosts.optimizer_generation = hosts
            .optimizer_generation
            .checked_add(1)
            .context("optimizer generation overflow")?;
        let old = std::mem::replace(&mut hosts.stages, new_hosts);
        hosts.version = next_owner_ver;
        hosts.weights_dirty_after_apply = false;
        gs.guard.reset_baseline();
        gs.drift.reset();
        let _ = gs.recovery.on_replacement_verified()?;
        hosts.health = gs.recovery.health;
        open_publish_fence(&hosts.publish_epoch);
        let eff_lr = gs.recovery.effective_lr(gs.base_lr);
        let stamp = hosts.stamp();
        drop(old);
        Ok((stamp, hosts.optimizer_generation, eff_lr))
    }

    fn install_recovery_full(
        &mut self,
        verified: VerifiedFull,
        expected_version: u64,
        expected_recovery_gen: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
    ) -> Result<(ImageStamp, u64, f64)> {
        let Self::Trainer {
            hosts,
            lr,
            guard_state,
            ..
        } = self
        else {
            bail!("install_recovery_full only valid on Full Trainer owner");
        };
        ensure!(!hosts.poisoned, "owner store is poisoned");
        ensure!(
            matches!(
                hosts.health,
                WorkerHealth::Healing | WorkerHealth::Verifying
            ) && hosts.recovery_generation == expected_recovery_gen
                && hosts.version == expected_version,
            "recovery full install rejected (health={:?}, gen={}, ver={})",
            hosts.health,
            hosts.recovery_generation,
            hosts.version
        );
        ensure!(
            verified.identity.run_id == hosts.identity.plan.run_id
                && verified.identity.pipeline.digest() == hosts.identity.plan.pipeline_digest
                && verified.identity.metadata_digest == hosts.identity.plan.metadata_digest
                && verified.identity.initial_weights_sha256
                    == hosts.identity.plan.initial_weights_sha256,
            "verified recovery boundary identity disagrees with local owner identity"
        );
        let gs = guard_state
            .as_mut()
            .context("install_recovery_full called on unguarded owner")?;
        let incoming_stamp = verified.stamp.clone();
        let lr_val = *lr;
        let model_ref = &hosts.model;
        let id_ref = &hosts.identity;
        let installed = verified.set.try_install_all(
            model_ref,
            &id_ref.pipeline,
            hosts.device,
            |sid, store| build_stage_optimizer(model_ref, id_ref, sid, store, lr_val, true),
        )?;
        ensure!(
            installed.len() == hosts.stages.len(),
            "recovery stage count {} != hosted {}",
            installed.len(),
            hosts.stages.len()
        );
        let next_owner_ver = hosts
            .version
            .max(incoming_stamp.owner_version)
            .checked_add(1)
            .context("owner version overflow")?;
        ensure!(next_owner_ver < u64::MAX, "owner version ceiling reached");
        let mut new_hosts = Vec::with_capacity(installed.len());
        let mut new_obs = Vec::new();
        for (s, old_host) in installed.into_iter().zip(&hosts.stages) {
            ensure!(s.stage_id == old_host.weights.id, "stage id mismatch");
            // P0-05: Strict non-regression against the actual live stage round inside owner!
            ensure!(
                s.stage_round >= old_host.stage_round,
                "refusing regressive recovery image on stage {} (incoming round {} < local {})",
                s.stage_id,
                s.stage_round,
                old_host.stage_round
            );
            let expected_layout = hosts.identity.layouts[usize::from(s.stage_id)];
            ensure!(
                s.sparta.layout_fingerprint() == expected_layout,
                "recovery stage {} SPARTA layout mismatch",
                s.stage_id
            );
            new_obs.extend(s.optimizer.as_guarded()?.inspect_current_components()?);
            let next_pv = old_host
                .param_version
                .max(s.param_version)
                .checked_add(1)
                .context("stage param version overflow")?;
            new_hosts.push(StageHost {
                weights: LoadedStage {
                    id: s.stage_id,
                    store: s.store,
                    module: s.module,
                },
                optimizer: s.optimizer,
                sparta: s.sparta,
                param_version: next_pv.min(next_owner_ver),
                stage_round: old_host.stage_round.max(s.stage_round),
            });
        }
        if let Some(v) = check_existing_weights(&gs.guard, &new_obs) {
            bail!("verified Observer checkpoint failed hard weight validation: {v:?}");
        }
        // P1-12: Validate complete replacement ImageStamp BEFORE swapping any live state!
        let candidate_stamp = ImageStamp {
            owner_version: next_owner_ver,
            stages: new_hosts
                .iter()
                .map(|h| StageStamp {
                    stage_id: h.weights.id,
                    stage_round: h.stage_round,
                    param_version: h.param_version,
                })
                .collect(),
        };
        candidate_stamp.validate(hosts.identity.pipeline.stage_count())?;
        let next_opt_gen = hosts
            .optimizer_generation
            .checked_add(1)
            .context("optimizer generation overflow")?;
        let mut new_hosts_opt = Some(new_hosts);
        let mut old_hosts = None;
        fence.commit_with_tx(|| {
            commit_tx(&mut || {
                hosts.version = next_owner_ver;
                hosts.optimizer_generation = next_opt_gen;
                old_hosts = Some(std::mem::replace(
                    &mut hosts.stages,
                    new_hosts_opt.take().unwrap(),
                ));
            })
        })?;
        drop(old_hosts);
        hosts.weights_dirty_after_apply = false;
        gs.guard.reset_baseline();
        gs.drift.reset();
        // P1-10: Stay fenced in Verifying until runtime rejoins sessions & controls and calls `finish_recovery()`!
        let _ = gs.recovery.on_verifying();
        hosts.health = WorkerHealth::Verifying;
        let eff_lr = gs.recovery.effective_lr(gs.base_lr);
        Ok((hosts.stamp(), hosts.optimizer_generation, eff_lr))
    }

    fn install_recovery_stage(
        &mut self,
        verified: VerifiedStageInstall,
        expected_version: u64,
        expected_recovery_gen: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
    ) -> Result<(u64, StageStamp, u64, f64)> {
        let Self::Partial {
            hosts,
            lr,
            stage_id,
            guard_state,
            ..
        } = self
        else {
            bail!("install_recovery_stage only valid on Partial owner");
        };
        ensure!(!hosts.poisoned, "owner store is poisoned");
        ensure!(
            matches!(
                hosts.health,
                WorkerHealth::Healing | WorkerHealth::Verifying
            ) && hosts.recovery_generation == expected_recovery_gen
                && hosts.version == expected_version,
            "recovery stage install rejected (health={:?}, gen={}, ver={})",
            hosts.health,
            hosts.recovery_generation,
            hosts.version
        );
        ensure!(
            verified.selected == *stage_id,
            "verified recovery stage {} != hosted {}",
            verified.selected,
            *stage_id
        );
        ensure!(
            verified.identity.run_id == hosts.identity.plan.run_id
                && verified.identity.pipeline.digest() == hosts.identity.plan.pipeline_digest
                && verified.identity.metadata_digest == hosts.identity.plan.metadata_digest
                && verified.identity.initial_weights_sha256
                    == hosts.identity.plan.initial_weights_sha256,
            "verified stage recovery identity disagrees with local owner identity"
        );
        let gs = guard_state
            .as_mut()
            .context("install_recovery_stage called on unguarded owner")?;
        let incoming_stage = verified.image.stages[usize::from(*stage_id)];
        let incoming_owner_ver = verified.image.owner_version;
        let desc = hosts.identity.pipeline.stage(*stage_id)?.clone();
        let ctx = Arc::new(StageContext {
            descriptor: desc.clone(),
            stage_count: hosts.identity.pipeline.stage_count(),
            device: hosts.device,
            tokens: hosts.tokens.clone(),
            pipeline_digest: hosts.identity.pipeline.digest(),
        });
        let (store, module, sparta) = verified
            .stage
            .try_install(hosts.device, |root| hosts.model.build_stage(root, ctx))?;
        desc.validate_store(&store, hosts.device)?;
        let expected_layout = hosts.identity.layouts[usize::from(*stage_id)];
        ensure!(
            sparta.layout_fingerprint() == expected_layout,
            "recovery stage {} SPARTA layout mismatch",
            *stage_id
        );
        let optimizer =
            build_stage_optimizer(&hosts.model, &hosts.identity, *stage_id, &store, *lr, true)?;
        let obs = optimizer.as_guarded()?.inspect_current_components()?;
        if let Some(v) = check_existing_weights(&gs.guard, &obs) {
            bail!("verified Observer stage failed hard weight validation: {v:?}");
        }
        let old_host = hosts.stages.first().context("missing hosted stage")?;
        // P0-05: Strict non-regression against the actual live hosted stage round!
        ensure!(
            incoming_stage.stage_round >= old_host.stage_round,
            "refusing regressive recovery image on stage {} (incoming round {} < local {})",
            *stage_id,
            incoming_stage.stage_round,
            old_host.stage_round
        );
        let next_owner_ver = hosts
            .version
            .max(incoming_owner_ver)
            .checked_add(1)
            .context("owner version overflow")?;
        ensure!(next_owner_ver < u64::MAX, "owner version ceiling reached");
        let next_pv = old_host
            .param_version
            .max(incoming_stage.param_version)
            .checked_add(1)
            .context("stage param version overflow")?
            .min(next_owner_ver);
        let new_stage_round = old_host.stage_round.max(incoming_stage.stage_round);
        let next_opt_gen = hosts
            .optimizer_generation
            .checked_add(1)
            .context("optimizer generation overflow")?;
        let mut new_host = Some(vec![StageHost {
            weights: LoadedStage {
                id: *stage_id,
                store,
                module,
            },
            optimizer,
            sparta,
            param_version: next_pv,
            stage_round: new_stage_round,
        }]);
        let mut old_hosts = None;
        fence.commit_with_tx(|| {
            commit_tx(&mut || {
                hosts.version = next_owner_ver;
                hosts.optimizer_generation = next_opt_gen;
                old_hosts = Some(std::mem::replace(
                    &mut hosts.stages,
                    new_host.take().unwrap(),
                ));
            })
        })?;
        drop(old_hosts);
        hosts.weights_dirty_after_apply = false;
        gs.guard.reset_baseline();
        gs.drift.reset();
        let _ = gs.recovery.on_verifying();
        hosts.health = WorkerHealth::Verifying;
        let eff_lr = gs.recovery.effective_lr(gs.base_lr);
        Ok((
            hosts.version,
            StageStamp {
                stage_id: *stage_id,
                stage_round: new_stage_round,
                param_version: next_pv,
            },
            hosts.optimizer_generation,
            eff_lr,
        ))
    }

    fn install_recovery_pull(
        &mut self,
        stages_data: Vec<(StageId, Vec<f32>, u64)>,
        expected_version: u64,
        expected_recovery_gen: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
    ) -> Result<(ImageStamp, u64, f64)> {
        let (hosts, lr, guard_state) = match self {
            Self::Trainer {
                hosts,
                lr,
                guard_state,
                ..
            }
            | Self::Partial {
                hosts,
                lr,
                guard_state,
                ..
            } => (hosts, *lr, guard_state),
            Self::Observer { .. } => bail!("install_recovery_pull invalid on Observer"),
        };
        ensure!(!hosts.poisoned, "owner store is poisoned");
        ensure!(
            matches!(
                hosts.health,
                WorkerHealth::Healing | WorkerHealth::Verifying
            ) && hosts.recovery_generation == expected_recovery_gen
                && hosts.version == expected_version,
            "recovery pull install rejected (health={:?}, gen={}, ver={})",
            hosts.health,
            hosts.recovery_generation,
            hosts.version
        );
        ensure!(
            stages_data.len() == hosts.stages.len(),
            "recovery pull stage count {} != hosted {}",
            stages_data.len(),
            hosts.stages.len()
        );
        let gs = guard_state
            .as_mut()
            .context("install_recovery_pull called on unguarded owner")?;
        let seed = hosts.identity.plan.inputs.partition_seed;
        let next_owner_ver = hosts
            .version
            .checked_add(1)
            .context("owner version overflow")?;
        ensure!(next_owner_ver < u64::MAX, "owner version ceiling reached");
        let mut new_hosts = Vec::with_capacity(stages_data.len());
        let mut new_obs = Vec::new();
        let mut any_nonzero = false;
        for ((sid, values, max_round), old_host) in stages_data.into_iter().zip(&hosts.stages) {
            ensure!(sid == old_host.weights.id, "pull stage id mismatch");
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "non-finite value in pull-only recovery stage {sid}"
            );
            if values.iter().any(|&v| v != 0.0) {
                any_nonzero = true;
            }
            let desc = hosts.identity.pipeline.stage(sid)?.clone();
            let ctx = Arc::new(StageContext {
                descriptor: desc.clone(),
                stage_count: hosts.identity.pipeline.stage_count(),
                device: hosts.device,
                tokens: hosts.tokens.clone(),
                pipeline_digest: hosts.identity.pipeline.digest(),
            });
            let store = nn::VarStore::new(hosts.device);
            let module = hosts.model.build_stage(&store.root(), ctx)?;
            desc.validate_store(&store, hosts.device)?;
            // Copy flat canonical FP32 values into store parameters in descriptor order.
            {
                let _ng = tch::no_grad_guard();
                let mut vars = store.variables();
                let mut offset = 0usize;
                for p in &desc.parameters {
                    let n = p.numel()?;
                    ensure!(
                        offset + n <= values.len(),
                        "pull recovery slice too short for stage {sid}"
                    );
                    let src = Tensor::from_slice(&values[offset..offset + n])
                        .reshape(&p.shape)
                        .to_device(hosts.device);
                    let dst = vars
                        .get_mut(&p.name)
                        .with_context(|| format!("missing var {}", p.name))?;
                    dst.f_copy_(&src)?;
                    offset += n;
                }
                ensure!(
                    offset == values.len(),
                    "pull recovery slice length {} != descriptor elements {offset}",
                    values.len()
                );
            }
            let sparta = Sparta::new(&store, seed)?;
            let expected_layout = hosts.identity.layouts[usize::from(sid)];
            ensure!(
                sparta.layout_fingerprint() == expected_layout,
                "pull recovery stage {sid} SPARTA layout mismatch"
            );
            let opt = build_stage_optimizer(&hosts.model, &hosts.identity, sid, &store, lr, true)?;
            new_obs.extend(opt.as_guarded()?.inspect_current_components()?);
            let next_pv = old_host
                .param_version
                .checked_add(1)
                .context("stage param version overflow")?;
            new_hosts.push(StageHost {
                weights: LoadedStage {
                    id: sid,
                    store,
                    module,
                },
                optimizer: opt,
                sparta,
                param_version: next_pv.min(next_owner_ver),
                stage_round: old_host.stage_round.max(max_round),
            });
        }
        ensure!(
            any_nonzero,
            "pull-only recovery produced implausible all-zero replacement image"
        );
        if let Some(v) = check_existing_weights(&gs.guard, &new_obs) {
            bail!("pull-only recovery image failed hard weight validation: {v:?}");
        }
        let next_opt_gen = hosts
            .optimizer_generation
            .checked_add(1)
            .context("optimizer generation overflow")?;
        // P0-07: Re-verify live ban set, deadline, and cancellation under org lock + fence RIGHT BEFORE swap!
        let mut new_hosts_opt = Some(new_hosts);
        let mut old_hosts = None;
        fence.commit_with_tx(|| {
            commit_tx(&mut || {
                hosts.version = next_owner_ver;
                hosts.optimizer_generation = next_opt_gen;
                old_hosts = Some(std::mem::replace(
                    &mut hosts.stages,
                    new_hosts_opt.take().unwrap(),
                ));
            })
        })?;
        hosts.weights_dirty_after_apply = false;
        gs.guard.reset_baseline();
        gs.drift.reset();
        // P1-10: Remain fenced in Verifying until runtime finishes rejoining sessions & controls!
        let _ = gs.recovery.on_verifying();
        hosts.health = WorkerHealth::Verifying;
        let eff_lr = gs.recovery.effective_lr(gs.base_lr);
        let stamp = hosts.stamp();
        drop(old_hosts);
        Ok((stamp, hosts.optimizer_generation, eff_lr))
    }

    /// Transitions a verified Tier 3 replacement from `Verifying -> Stabilizing` and reopens
    /// the synchronous publication fence ONLY after sessions, controls, and services are live
    /// (ADR 011 P1-10).
    fn finish_recovery(&mut self, expected_recovery_gen: u64) -> Result<f64> {
        let (hosts, guard_state) = match self {
            Self::Trainer {
                hosts, guard_state, ..
            }
            | Self::Partial {
                hosts, guard_state, ..
            } => (hosts, guard_state),
            Self::Observer { .. } => bail!("observer has no recovery to finish"),
        };
        ensure!(!hosts.poisoned, "owner store is poisoned");
        ensure!(
            hosts.health == WorkerHealth::Verifying
                && hosts.recovery_generation == expected_recovery_gen,
            "finish_recovery rejected (health={:?}, gen={})",
            hosts.health,
            hosts.recovery_generation
        );
        let gs = guard_state
            .as_mut()
            .context("finish_recovery called on unguarded owner")?;
        let _ = gs.recovery.on_replacement_verified()?;
        hosts.health = gs.recovery.health;
        open_publish_fence(&hosts.publish_epoch);
        Ok(gs.recovery.effective_lr(gs.base_lr))
    }

    fn fail_recovery(&mut self) {
        match self {
            Self::Trainer {
                hosts,
                guard_state,
                fallback,
                ..
            } => {
                if let Some(gs) = guard_state.as_mut() {
                    gs.recovery.on_recovery_failed();
                }
                hosts.health = WorkerHealth::FailedClosed;
                hosts.pending_tier2_reset = false;
                close_publish_fence(&hosts.publish_epoch);
                if let Some(fb) = fallback.as_mut()
                    && let Some((_, sess)) = fb.active.take()
                {
                    sess.cancel_now();
                }
            }
            Self::Partial {
                hosts, guard_state, ..
            } => {
                if let Some(gs) = guard_state.as_mut() {
                    gs.recovery.on_recovery_failed();
                }
                hosts.health = WorkerHealth::FailedClosed;
                hosts.pending_tier2_reset = false;
                close_publish_fence(&hosts.publish_epoch);
            }
            Self::Observer { .. } => {}
        }
    }

    fn verify_existing_weights(&mut self) -> Result<Option<GuardViolation>> {
        let (hosts, guard_state) = match self {
            Self::Trainer {
                hosts, guard_state, ..
            }
            | Self::Partial {
                hosts, guard_state, ..
            } => (hosts, guard_state),
            Self::Observer { .. } => return Ok(None),
        };
        let Some(gs) = guard_state.as_mut() else {
            return Ok(None);
        };
        let obs = inspect_all_guarded_components(hosts)?;
        if let Some(v) = check_existing_weights(&gs.guard, &obs) {
            let _ = gs.recovery.on_existing_weights_unsafe();
            hosts.health = gs.recovery.health;
            hosts.recovery_generation = gs.recovery.recovery_generation;
            return Ok(Some(v));
        }
        hosts.weights_dirty_after_apply = false;
        Ok(None)
    }

    fn evaluate(&self) -> Result<(u64, f64)> {
        let Self::Trainer {
            hosts, validation, ..
        } = self
        else {
            bail!("only full trainer owner can evaluate full validation windows");
        };
        ensure!(!hosts.poisoned, "owner store is poisoned");
        let _ng = tch::no_grad_guard();
        let modules: Vec<_> = hosts.stages.iter().map(|s| &s.weights.module).collect();
        let chunk = NonZeroU32::new(DEFAULT_LOSS_CHUNK_TOKENS).unwrap();
        let losses = validation
            .iter()
            .map(|(x, y)| evaluate_pipeline(&modules, x, y, chunk))
            .collect::<Result<Vec<_>>>()?;
        let loss = Tensor::stack(&losses, 0)
            .mean(Kind::Float)
            .f_double_value(&[])?;
        ensure!(loss.is_finite(), "non-finite validation loss");
        Ok((hosts.version, loss))
    }

    fn stamp(&self) -> ImageStamp {
        match self {
            Self::Trainer { hosts, .. } => hosts.stamp(),
            Self::Observer { hosts } => hosts.stamp(),
            Self::Partial { hosts, .. } => hosts.stamp(),
        }
    }

    fn hosted_stamp(&self) -> Result<HostedStamp> {
        match self {
            Self::Trainer { hosts, .. } => hosts.hosted_stamp(),
            Self::Observer { hosts } => hosts.hosted_stamp(),
            Self::Partial { hosts, .. } => hosts.hosted_stamp(),
        }
    }

    /// Sweeps expired/cancelled attempts/leases/writer-grace on Partial AND Fallback owners
    /// and flushes parked applies once a Partial worker returns to Idle (ADR 008 §7–§8, P0-2).
    fn sweep_and_flush_parked(&mut self, active_freeze: &mut Option<ActiveFreeze>) {
        match self {
            Self::Partial {
                hosts,
                stage_id,
                guard_state,
                worker,
                parked_apply,
                origin,
                terminal_tx,
                recovery_tx,
                ..
            } => {
                let now = origin.elapsed();
                if let Ok(host) = hosts.stage_mut(*stage_id)
                    && let Some(ev) = worker.sweep(now, &mut host.optimizer)
                {
                    let _ = terminal_tx.send(ev);
                }
                if !worker.is_active()
                    && let Some(parked) = parked_apply.take()
                {
                    worker.clear_writer_pending();
                    if !parked.reply.is_closed() {
                        if !hosts.health.may_publish() {
                            let _ = parked.reply.send(Err(anyhow::anyhow!(
                                "owner entered recovery (health={:?}); discarding parked SPARTA apply",
                                hosts.health
                            )));
                        } else {
                            let res = hosts.apply(
                                parked.stage,
                                *parked.output,
                                active_freeze,
                                #[cfg(feature = "test-hooks")]
                                parked.trace,
                            );
                            // P0-02/P0-03: Synchronously certify weights after parked SPARTA apply!
                            if matches!(res, Ok(n) if n > 0)
                                && let Some(gs) = guard_state.as_mut()
                            {
                                let unsafe_reason = match inspect_all_guarded_components(hosts) {
                                    Ok(obs) => {
                                        check_existing_weights(&gs.guard, &obs).map(|v| v.reason)
                                    }
                                    Err(_) => Some(SpikeReason::NonFinite),
                                };
                                if let Some(reason) = unsafe_reason {
                                    let action = escalate_unsafe_weights(hosts, gs);
                                    let _ = recovery_tx.send(Some(OwnerRecoveryNotice {
                                        action,
                                        reason,
                                        recovery_generation: hosts.recovery_generation,
                                        recoveries_used: gs.recovery.recoveries_used,
                                        max_recoveries: gs.recovery.config().max_recoveries,
                                    }));
                                    let _ = terminal_tx.send(OwnerTerminalEvent::RecoveryNeeded {
                                        action,
                                        reason,
                                        recovery_generation: hosts.recovery_generation,
                                    });
                                } else {
                                    hosts.weights_dirty_after_apply = false;
                                }
                            }
                            let _ = parked.reply.send(res);
                        }
                    }
                }
            }
            Self::Trainer {
                origin,
                fallback: Some(fb),
                ..
            } => {
                let now = origin.elapsed();
                if fb
                    .active
                    .as_ref()
                    .is_some_and(|(_, sess)| sess.is_expired_or_cancelled(now))
                {
                    let t0 = Instant::now();
                    if let Some((_, sess)) = fb.active.take() {
                        sess.cancel_now();
                        drop(sess);
                    }
                    fb.admission.debit_owner_time(t0.elapsed());
                }
            }
            _ => {}
        }
    }

    fn next_park_timeout(&self) -> Option<Duration> {
        match self {
            Self::Partial { worker, origin, .. } => {
                let exp = worker.next_expiry()?;
                Some(exp.saturating_sub(origin.elapsed()))
            }
            Self::Trainer {
                origin,
                fallback: Some(fb),
                ..
            } => {
                let (_, sess) = fb.active.as_ref()?;
                Some(sess.next_expiry().saturating_sub(origin.elapsed()))
            }
            _ => None,
        }
    }

    fn handle(&mut self, cmd: Command, active_freeze: &mut Option<ActiveFreeze>) {
        match cmd {
            Command::SetControls { controls, reply } => {
                if !reply.is_closed() {
                    let res = match self {
                        Self::Trainer { hosts, .. } => hosts.set_controls(controls),
                        Self::Observer { hosts } => hosts.set_controls(controls),
                        Self::Partial { hosts, .. } => hosts.set_controls(controls),
                    };
                    let _ = reply.send(res);
                }
            }
            Command::Step {
                batch,
                step,
                tokens,
                reply,
            } => {
                if !reply.is_closed() {
                    let _ = reply.send(self.step(batch, step, tokens));
                }
            }
            Command::GuardedStep {
                batch,
                tokens,
                reply,
            } => {
                if !reply.is_closed() {
                    let _ = reply.send(self.guarded_step(batch, tokens));
                }
            }
            Command::ResetOptimizer { reply } => {
                if !reply.is_closed() {
                    let _ = reply.send(self.reset_optimizer());
                }
            }
            Command::BeginRecovery { reason, reply } => {
                if !reply.is_closed() {
                    let _ = reply.send(self.begin_recovery(reason));
                }
            }
            Command::InstallRecoveryCheckpoint {
                path,
                expected_artifact_sha256,
                expected_recovery_gen,
                reply,
            } => {
                if !reply.is_closed() {
                    let _ = reply.send(self.install_recovery_checkpoint(
                        path,
                        expected_artifact_sha256,
                        expected_recovery_gen,
                    ));
                }
            }
            Command::InstallRecoveryFull {
                verified,
                expected_version,
                expected_recovery_gen,
                fence,
                commit_tx,
                reply,
            } => {
                if !reply.is_closed() {
                    let _ = reply.send(self.install_recovery_full(
                        *verified,
                        expected_version,
                        expected_recovery_gen,
                        fence,
                        commit_tx,
                    ));
                }
            }
            Command::InstallRecoveryStage {
                verified,
                expected_version,
                expected_recovery_gen,
                fence,
                commit_tx,
                reply,
            } => {
                if !reply.is_closed() {
                    let _ = reply.send(self.install_recovery_stage(
                        *verified,
                        expected_version,
                        expected_recovery_gen,
                        fence,
                        commit_tx,
                    ));
                }
            }
            Command::InstallRecoveryPull {
                stages,
                expected_version,
                expected_recovery_gen,
                fence,
                commit_tx,
                reply,
            } => {
                if !reply.is_closed() {
                    let _ = reply.send(self.install_recovery_pull(
                        stages,
                        expected_version,
                        expected_recovery_gen,
                        fence,
                        commit_tx,
                    ));
                }
            }
            Command::FinishRecovery {
                expected_recovery_gen,
                reply,
            } => {
                if !reply.is_closed() {
                    let _ = reply.send(self.finish_recovery(expected_recovery_gen));
                }
            }
            Command::FailRecovery { reply } => {
                self.fail_recovery();
                let _ = reply.send(Ok(()));
            }
            Command::VerifyExistingWeights { reply } => {
                if !reply.is_closed() {
                    let _ = reply.send(self.verify_existing_weights());
                }
            }
            Command::Evaluate { reply } => {
                if !reply.is_closed() {
                    let _ = reply.send(self.evaluate());
                }
            }
            Command::Prepare {
                stage,
                round,
                reply,
            } => {
                if !reply.is_closed() {
                    let res = match self {
                        Self::Trainer { hosts, .. } => hosts.prepare(stage, round),
                        Self::Observer { hosts } => hosts.prepare(stage, round),
                        Self::Partial { hosts, .. } => hosts.prepare(stage, round),
                    };
                    let _ = reply.send(res);
                }
            }
            Command::Accept {
                stage,
                offer,
                reply,
            } => {
                if !reply.is_closed() {
                    let res = match self {
                        Self::Trainer {
                            hosts,
                            guard_state,
                            fallback,
                            recovery_tx,
                            ..
                        } => {
                            if hosts.weights_dirty_after_apply
                                && let Some(gs) = guard_state.as_mut()
                            {
                                let unsafe_reason = match inspect_all_guarded_components(hosts) {
                                    Ok(obs) => {
                                        check_existing_weights(&gs.guard, &obs).map(|v| v.reason)
                                    }
                                    Err(_) => Some(SpikeReason::NonFinite),
                                };
                                if let Some(reason) = unsafe_reason {
                                    let action = escalate_unsafe_weights(hosts, gs);
                                    if let Some(fb) = fallback.as_mut()
                                        && let Some((_, sess)) = fb.active.take()
                                    {
                                        sess.cancel_now();
                                    }
                                    let _ = recovery_tx.send(Some(OwnerRecoveryNotice {
                                        action,
                                        reason,
                                        recovery_generation: hosts.recovery_generation,
                                        recoveries_used: gs.recovery.recoveries_used,
                                        max_recoveries: gs.recovery.config().max_recoveries,
                                    }));
                                } else {
                                    hosts.weights_dirty_after_apply = false;
                                }
                            }
                            hosts.accept(stage, *offer)
                        }
                        Self::Partial {
                            hosts,
                            guard_state,
                            terminal_tx,
                            recovery_tx,
                            ..
                        } => {
                            if hosts.weights_dirty_after_apply
                                && let Some(gs) = guard_state.as_mut()
                            {
                                let unsafe_reason = match inspect_all_guarded_components(hosts) {
                                    Ok(obs) => {
                                        check_existing_weights(&gs.guard, &obs).map(|v| v.reason)
                                    }
                                    Err(_) => Some(SpikeReason::NonFinite),
                                };
                                if let Some(reason) = unsafe_reason {
                                    let action = escalate_unsafe_weights(hosts, gs);
                                    let _ = recovery_tx.send(Some(OwnerRecoveryNotice {
                                        action,
                                        reason,
                                        recovery_generation: hosts.recovery_generation,
                                        recoveries_used: gs.recovery.recoveries_used,
                                        max_recoveries: gs.recovery.config().max_recoveries,
                                    }));
                                    let _ = terminal_tx.send(OwnerTerminalEvent::RecoveryNeeded {
                                        action,
                                        reason,
                                        recovery_generation: hosts.recovery_generation,
                                    });
                                } else {
                                    hosts.weights_dirty_after_apply = false;
                                }
                            }
                            hosts.accept(stage, *offer)
                        }
                        Self::Observer { hosts } => hosts.accept(stage, *offer),
                    };
                    let _ = reply.send(res);
                }
            }
            Command::Apply {
                stage,
                output,
                #[cfg(feature = "test-hooks")]
                trace,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                match self {
                    Self::Trainer {
                        hosts,
                        guard_state,
                        fallback,
                        recovery_tx,
                        ..
                    } => {
                        let res = hosts.apply(
                            stage,
                            *output,
                            active_freeze,
                            #[cfg(feature = "test-hooks")]
                            trace,
                        );
                        if matches!(res, Ok(n) if n > 0)
                            && let Some(gs) = guard_state.as_mut()
                        {
                            let unsafe_reason = match inspect_all_guarded_components(hosts) {
                                Ok(obs) => {
                                    check_existing_weights(&gs.guard, &obs).map(|v| v.reason)
                                }
                                Err(_) => Some(SpikeReason::NonFinite),
                            };
                            if let Some(reason) = unsafe_reason {
                                let action = escalate_unsafe_weights(hosts, gs);
                                if let Some(fb) = fallback.as_mut()
                                    && let Some((_, sess)) = fb.active.take()
                                {
                                    sess.cancel_now();
                                }
                                let _ = recovery_tx.send(Some(OwnerRecoveryNotice {
                                    action,
                                    reason,
                                    recovery_generation: hosts.recovery_generation,
                                    recoveries_used: gs.recovery.recoveries_used,
                                    max_recoveries: gs.recovery.config().max_recoveries,
                                }));
                            } else {
                                hosts.weights_dirty_after_apply = false;
                            }
                        }
                        let _ = reply.send(res);
                    }
                    Self::Observer { hosts } => {
                        let _ = reply.send(hosts.apply(
                            stage,
                            *output,
                            active_freeze,
                            #[cfg(feature = "test-hooks")]
                            trace,
                        ));
                    }
                    Self::Partial {
                        hosts,
                        guard_state,
                        worker,
                        parked_apply,
                        origin,
                        terminal_tx,
                        recovery_tx,
                        ..
                    } => {
                        if worker.is_active() {
                            if parked_apply.is_some() {
                                let _ = reply.send(Err(anyhow::anyhow!(
                                    "invariant failure: second concurrent SPARTA Apply parked on stage {stage}"
                                )));
                                return;
                            }
                            worker.mark_writer_pending(origin.elapsed());
                            *parked_apply = Some(ParkedApply {
                                stage,
                                output,
                                #[cfg(feature = "test-hooks")]
                                trace,
                                reply,
                            });
                        } else {
                            let res = hosts.apply(
                                stage,
                                *output,
                                active_freeze,
                                #[cfg(feature = "test-hooks")]
                                trace,
                            );
                            if matches!(res, Ok(n) if n > 0)
                                && let Some(gs) = guard_state.as_mut()
                            {
                                let unsafe_reason = match inspect_all_guarded_components(hosts) {
                                    Ok(obs) => {
                                        check_existing_weights(&gs.guard, &obs).map(|v| v.reason)
                                    }
                                    Err(_) => Some(SpikeReason::NonFinite),
                                };
                                if let Some(reason) = unsafe_reason {
                                    let action = escalate_unsafe_weights(hosts, gs);
                                    let _ = recovery_tx.send(Some(OwnerRecoveryNotice {
                                        action,
                                        reason,
                                        recovery_generation: hosts.recovery_generation,
                                        recoveries_used: gs.recovery.recoveries_used,
                                        max_recoveries: gs.recovery.config().max_recoveries,
                                    }));
                                    let _ = terminal_tx.send(OwnerTerminalEvent::RecoveryNeeded {
                                        action,
                                        reason,
                                        recovery_generation: hosts.recovery_generation,
                                    });
                                } else {
                                    hosts.weights_dirty_after_apply = false;
                                }
                            }
                            let _ = reply.send(res);
                        }
                    }
                }
            }
            Command::Save {
                scope,
                expected_version,
                dir,
                prefix,
                reply,
            } => {
                if !reply.is_closed() {
                    let res = match self {
                        Self::Trainer {
                            hosts, guard_state, ..
                        }
                        | Self::Partial {
                            hosts, guard_state, ..
                        } => {
                            // P0-02: Certify guarded weights against hard limits BEFORE saving!
                            if let Some(gs) = guard_state.as_ref() {
                                match inspect_all_guarded_components(hosts) {
                                    Ok(obs) => {
                                        if let Some(v) = check_existing_weights(&gs.guard, &obs) {
                                            Err(anyhow::anyhow!(
                                                "refusing to save unsafe guarded weights: {v:?}"
                                            ))
                                        } else {
                                            hosts.weights_dirty_after_apply = false;
                                            hosts.save(scope, expected_version, &dir, &prefix)
                                        }
                                    }
                                    Err(e) => Err(
                                        e.context("failed certifying guarded weights before save")
                                    ),
                                }
                            } else {
                                hosts.save(scope, expected_version, &dir, &prefix)
                            }
                        }
                        Self::Observer { hosts } => {
                            hosts.save(scope, expected_version, &dir, &prefix)
                        }
                    };
                    let _ = reply.send(res);
                }
            }
            Command::InstallFull {
                verified,
                expected_version,
                fence,
                commit_tx,
                reply,
            } => {
                if !reply.is_closed() {
                    let res = match self {
                        Self::Trainer {
                            hosts,
                            lr,
                            guard_state,
                            ..
                        } => {
                            let lr = *lr;
                            let guarded = guard_state.is_some();
                            let guard_cfg = guard_state.as_ref().map(|g| g.guard.config().clone());
                            let id_ref = hosts.identity.clone();
                            hosts.install_full_with_model(
                                *verified,
                                expected_version,
                                fence,
                                commit_tx,
                                |m, sid, store| {
                                    let opt = build_stage_optimizer(
                                        m, &id_ref, sid, store, lr, guarded,
                                    )?;
                                    if let Some(ref cfg) = guard_cfg {
                                        let tmp_guard = SpikeGuard::new(cfg.clone())?;
                                        let obs =
                                            opt.as_guarded()?.inspect_current_components()?;
                                        if let Some(v) = check_existing_weights(&tmp_guard, &obs) {
                                            bail!("startup bootstrap stage {sid} failed hard spike-guard check: {v:?}");
                                        }
                                    }
                                    Ok(opt)
                                },
                            )
                        }
                        Self::Observer { hosts } => hosts.install_full(
                            *verified,
                            expected_version,
                            fence,
                            commit_tx,
                            |_, _| Ok(()),
                        ),
                        Self::Partial { .. } => {
                            Err(anyhow::anyhow!("install_full invalid on Partial owner"))
                        }
                    };
                    let _ = reply.send(res);
                }
            }
            Command::InstallStage {
                verified,
                expected_version,
                fence,
                commit_tx,
                reply,
            } => {
                if !reply.is_closed() {
                    let res = match self {
                        Self::Partial {
                            hosts,
                            lr,
                            guard_state,
                            ..
                        } => {
                            let lr = *lr;
                            let guarded = guard_state.is_some();
                            let guard_cfg = guard_state.as_ref().map(|g| g.guard.config().clone());
                            let id_ref = hosts.identity.clone();
                            hosts.install_stage_with_model(
                                *verified,
                                expected_version,
                                fence,
                                commit_tx,
                                |m, sid, store| {
                                    let opt = build_stage_optimizer(
                                        m, &id_ref, sid, store, lr, guarded,
                                    )?;
                                    if let Some(ref cfg) = guard_cfg {
                                        let tmp_guard = SpikeGuard::new(cfg.clone())?;
                                        let obs =
                                            opt.as_guarded()?.inspect_current_components()?;
                                        if let Some(v) = check_existing_weights(&tmp_guard, &obs) {
                                            bail!("startup bootstrap stage {sid} failed hard spike-guard check: {v:?}");
                                        }
                                    }
                                    Ok(opt)
                                },
                            )
                        }
                        _ => Err(anyhow::anyhow!(
                            "install_stage is only valid on a Partial owner"
                        )),
                    };
                    let _ = reply.send(res);
                }
            }
            Command::Freeze { permit, reply } => {
                if reply.is_closed() {
                    return;
                }
                match self {
                    Self::Observer { hosts } => {
                        if active_freeze.is_some() {
                            let _ = reply.send(Err(anyhow::anyhow!("freeze already in progress")));
                            return;
                        }
                        match hosts.build_freeze_stages() {
                            Ok((stamp, stages)) => {
                                *active_freeze = Some(ActiveFreeze {
                                    identity: hosts.identity.clone(),
                                    stamp,
                                    stages,
                                    stage_idx: 0,
                                    permit,
                                    reply,
                                });
                            }
                            Err(err) => {
                                let _ = reply.send(Err(err));
                            }
                        }
                    }
                    Self::Trainer { hosts, .. } => {
                        let res = (|| {
                            ensure!(!hosts.poisoned, "owner store is poisoned");
                            let stamp = hosts.stamp();
                            let mut stages = Vec::with_capacity(hosts.stages.len());
                            for h in &hosts.stages {
                                let total = h.sparta.total_elems();
                                let mut buf = vec![0.0f32; total];
                                h.sparta.read_canonical_slice(0, &mut buf)?;
                                stages.push(FrozenStage {
                                    id: h.weights.id,
                                    values: buf.into_boxed_slice(),
                                });
                            }
                            FrozenImage::new(hosts.identity.clone(), stamp, stages, permit)
                        })();
                        let _ = reply.send(res);
                    }
                    Self::Partial { .. } => {
                        let _ = reply.send(Err(anyhow::anyhow!(
                            "full freeze is unavailable on Partial owner"
                        )));
                    }
                }
            }
            Command::Barrier { reply } => {
                if !reply.is_closed() {
                    let _ = reply.send(Ok(self.stamp()));
                }
            }
            Command::BarrierScoped { reply } => {
                if !reply.is_closed() {
                    let _ = reply.send(self.hosted_stamp());
                }
            }
            Command::Pipeline(pcmd) => self.handle_pipeline(pcmd),
        }
    }

    fn handle_pipeline(&mut self, cmd: PipelineCommand) {
        match cmd {
            PipelineCommand::BeginAttempt {
                attempt,
                service_epoch,
                batch,
                context,
                micros,
                offered_window,
                deadline,
                cancel,
                reply,
            } => {
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        guard_state,
                        worker,
                        origin,
                        terminal_tx,
                        recovery_tx,
                        ..
                    } => (|| {
                        ensure!(!hosts.poisoned, "poisoned: owner store is poisoned");
                        // P0-02: Certify dirty SPARTA weights BEFORE admitting a new Partial attempt!
                        if hosts.weights_dirty_after_apply
                            && let Some(gs) = guard_state.as_mut()
                        {
                            let unsafe_reason = match inspect_all_guarded_components(hosts) {
                                Ok(obs) => {
                                    check_existing_weights(&gs.guard, &obs).map(|v| v.reason)
                                }
                                Err(_) => Some(SpikeReason::NonFinite),
                            };
                            if let Some(reason) = unsafe_reason {
                                let action = escalate_unsafe_weights(hosts, gs);
                                let _ = recovery_tx.send(Some(OwnerRecoveryNotice {
                                    action,
                                    reason,
                                    recovery_generation: hosts.recovery_generation,
                                    recoveries_used: gs.recovery.recoveries_used,
                                    max_recoveries: gs.recovery.config().max_recoveries,
                                }));
                                let _ = terminal_tx.send(OwnerTerminalEvent::RecoveryNeeded {
                                    action,
                                    reason,
                                    recovery_generation: hosts.recovery_generation,
                                });
                            } else {
                                hosts.weights_dirty_after_apply = false;
                            }
                        }
                        ensure!(
                            hosts.health.may_publish() && !hosts.pending_tier2_reset,
                            "busy: partial owner is in recovery (health={:?})",
                            hosts.health
                        );
                        let now = origin.elapsed();
                        // P0-2, P1-26: Use caller's original absolute deadline without extending at dequeue!
                        let abs_deadline = deadline
                            .checked_duration_since(*origin)
                            .unwrap_or(Duration::ZERO);
                        let pipeline = hosts.identity.pipeline.clone();
                        let host = hosts.stage_mut(*stage_id)?;
                        worker.begin_attempt(
                            host,
                            &pipeline,
                            attempt,
                            service_epoch,
                            batch,
                            context,
                            micros,
                            offered_window,
                            now,
                            abs_deadline,
                            cancel,
                        )
                    })(),
                    _ => Err(anyhow::anyhow!("BeginAttempt only valid on Partial owner")),
                };
                // Handle failed oneshot delivery directly (no is_closed() TOCTOU race, P0-2).
                if let Err(Ok((key, _))) = reply.send(res)
                    && let Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        terminal_tx,
                        ..
                    } = self
                    && let Ok(host) = hosts.stage_mut(*stage_id)
                    && let Some(ev) =
                        worker.abort_attempt(Some(key), &mut host.optimizer, false, "lost_reply")
                {
                    let _ = terminal_tx.send(ev);
                }
            }
            PipelineCommand::ReserveSlot { key, i, reply } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        origin,
                        ..
                    } => (|| {
                        let host = hosts.stage_mut(*stage_id)?;
                        worker.reserve_slot(host, key, i, origin.elapsed())
                    })(),
                    _ => Err(anyhow::anyhow!("ReserveSlot only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::ReleaseSlot { key, i, reply } => {
                let res = match self {
                    Self::Partial { worker, .. } => worker.release_slot(key, i),
                    _ => Ok(()),
                };
                if let Some(r) = reply {
                    let _ = r.send(res);
                }
            }
            PipelineCommand::ForwardItem {
                key,
                i,
                input,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        origin,
                        ..
                    } => (|| {
                        let host = hosts.stage_mut(*stage_id)?;
                        let out = worker.forward_item(host, key, i, input, origin.elapsed())?;
                        // P0-3, P1-26: Recheck attempt & slot expiry AFTER native LibTorch work!
                        let _ = worker.verify_post_native_slot(key, i, origin.elapsed())?;
                        Ok(out)
                    })(),
                    _ => Err(anyhow::anyhow!("ForwardItem only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::LossItem {
                key,
                i,
                input,
                targets_u32,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        origin,
                        ..
                    } => (|| {
                        let host = hosts.stage_mut(*stage_id)?;
                        let (loss, valid, grad) = worker.loss_item(
                            host,
                            key,
                            i,
                            input,
                            &targets_u32,
                            origin.elapsed(),
                        )?;
                        let slot_exp = worker.verify_post_native_slot(key, i, origin.elapsed())?;
                        let slot_dl = slot_exp.map(|d| tokio::time::Instant::from_std(*origin + d));
                        Ok((loss, valid, grad, slot_dl))
                    })(),
                    _ => Err(anyhow::anyhow!("LossItem only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::BackwardItem {
                key,
                i,
                grad_values,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        origin,
                        ..
                    } => (|| {
                        let host = hosts.stage_mut(*stage_id)?;
                        let now = origin.elapsed();
                        let (grad, slot_exp) =
                            worker.backward_item(host, key, i, &grad_values, now, || {
                                origin.elapsed()
                            })?;
                        let slot_dl = slot_exp.map(|d| tokio::time::Instant::from_std(*origin + d));
                        Ok((grad, slot_dl))
                    })(),
                    _ => Err(anyhow::anyhow!("BackwardItem only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::PrepareStep { key, reply } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        origin,
                        terminal_tx,
                        health_tx,
                        ..
                    } => (|| {
                        ensure!(!hosts.poisoned, "poisoned: owner store is poisoned");
                        let ctrl = hosts.control_for(*stage_id).cloned();
                        let owner_ver = hosts.version;
                        let host = hosts.stage_mut(*stage_id)?;
                        let res = worker.prepare_step(
                            host,
                            owner_ver,
                            ctrl.as_ref(),
                            key,
                            origin.elapsed(),
                        );
                        if let Err(err) = res {
                            // P0-8: Propagate counter/credit exhaustion poison immediately on Prepare!
                            if worker.phase() == super::stage_worker::WorkerPhase::Poisoned {
                                hosts.poisoned = true;
                                let reason = format!("{err:#}");
                                let _ = terminal_tx.send(OwnerTerminalEvent::Poisoned {
                                    reason: reason.clone(),
                                });
                                let _ = health_tx.send(Some(reason));
                            }
                            return Err(err);
                        }
                        res
                    })(),
                    _ => Err(anyhow::anyhow!("PrepareStep only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::ScaleStep { key, scale, reply } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        origin,
                        ..
                    } => (|| {
                        let host = hosts.stage_mut(*stage_id)?;
                        worker.scale_step(host, key, scale, origin.elapsed())
                    })(),
                    _ => Err(anyhow::anyhow!("ScaleStep only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::CheckGuardStep {
                key,
                scale,
                global_norm,
                mean_loss,
                is_driver,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        guard_state,
                        worker,
                        origin,
                        terminal_tx,
                        recovery_tx,
                        ..
                    } => (|| {
                        ensure!(!hosts.poisoned, "poisoned: owner store is poisoned");
                        ensure!(
                            hosts.health.may_publish(),
                            "busy: partial owner is fenced for recovery (health={:?})",
                            hosts.health
                        );
                        let gs = guard_state
                            .as_mut()
                            .context("CheckGuardStep called on unguarded Partial owner")?;
                        let sid = *stage_id;
                        #[cfg(feature = "test-hooks")]
                        let (mean_loss, global_norm) = {
                            gs.attempt_count = gs.attempt_count.saturating_add(1);
                            let cur = gs.attempt_count;
                            let mut ml = mean_loss;
                            let mut gn = global_norm;
                            for rule in &gs.fault_rules {
                                match rule.kind {
                                    GuardFaultKind::AlwaysSpike => {
                                        gn = gs.guard.config().grad_abs_max * 2.0;
                                    }
                                    GuardFaultKind::Spike if rule.attempt == Some(cur) => {
                                        gn = gs.guard.config().grad_abs_max * 2.0;
                                    }
                                    GuardFaultKind::Drop if rule.attempt == Some(cur) => {
                                        ml = 0.01;
                                    }
                                    _ => {}
                                }
                            }
                            (ml, gn)
                        };
                        // 1. Driver runs adaptive + hard global SpikeGuard check; downstream
                        //    stages enforce hard global ceilings independently (ADR 011 §8.7).
                        let global_obs = crate::core::GlobalObservation {
                            mean_loss,
                            global_grad_norm: global_norm,
                            loss_finite: mean_loss.is_finite(),
                            gradients_finite: global_norm.is_finite(),
                        };
                        let global_violation = if is_driver {
                            match gs.guard.inspect_global(&global_obs) {
                                GuardDecision::Accept => None,
                                GuardDecision::Reject(v) => Some(v),
                            }
                        } else if !global_obs.loss_finite
                            || !global_obs.gradients_finite
                            || global_norm > gs.guard.config().grad_abs_max
                        {
                            // Independent hard ceiling enforcement on non-driver stages.
                            match gs.guard.inspect_global(&global_obs) {
                                GuardDecision::Accept => None,
                                GuardDecision::Reject(v) => Some(v),
                            }
                        } else {
                            None
                        };
                        if let Some(v) = global_violation {
                            if let Ok(host) = hosts.stage_mut(sid)
                                && let Some(ev) = worker.abort_guard_rejected(
                                    Some(key),
                                    &mut host.optimizer,
                                    "guard_global_rejected",
                                )
                            {
                                let _ = terminal_tx.send(ev);
                            }
                            let pre_health = hosts.health;
                            let action = if v.existing_weights_unsafe {
                                escalate_unsafe_weights(hosts, gs)
                            } else {
                                let a = gs.recovery.on_rejected(false);
                                hosts.health = gs.recovery.health;
                                hosts.recovery_generation = gs.recovery.recovery_generation;
                                a
                            };
                            if matches!(action, RecoveryAction::ResetOptimizer) {
                                hosts.pending_tier2_reset = true;
                            }
                            if matches!(
                                action,
                                RecoveryAction::EnterHealMode | RecoveryAction::FailClosed
                            ) {
                                close_publish_fence(&hosts.publish_epoch);
                            }
                            // P0-08 / High P1-1: For the stage-0 driver (`is_driver == true`),
                            // do NOT emit an out-of-band `RecoveryNeeded` on `terminal_tx` here:
                            // `drive_attempt` returns `DriveAttemptError::GuardRejected` directly
                            // with full observation, provenance, and recovery tier so `partial.rs`
                            // NEVER races to cancel `drive_attempt` before it reads this reply!
                            if matches!(
                                action,
                                RecoveryAction::ResetOptimizer
                                    | RecoveryAction::EnterHealMode
                                    | RecoveryAction::FailClosed
                            ) {
                                if is_driver {
                                    // High P1-1: Record durable recovery notice on `recovery_tx`
                                    // (never races `drive_attempt` on `terminal_tx`, only consulted
                                    // by `partial.rs` if the RPC deadline aborts before reply delivery!).
                                    let _ = recovery_tx.send(Some(OwnerRecoveryNotice {
                                        action,
                                        reason: v.reason,
                                        recovery_generation: hosts.recovery_generation,
                                        recoveries_used: gs.recovery.recoveries_used,
                                        max_recoveries: gs.recovery.config().max_recoveries,
                                    }));
                                } else {
                                    let _ = terminal_tx.send(OwnerTerminalEvent::RecoveryNeeded {
                                        action,
                                        reason: v.reason,
                                        recovery_generation: hosts.recovery_generation,
                                    });
                                }
                            }
                            let tier = match action {
                                RecoveryAction::SkipBatch | RecoveryAction::Resume => 1,
                                RecoveryAction::ResetOptimizer => 2,
                                RecoveryAction::EnterHealMode | RecoveryAction::FailClosed => 3,
                            };
                            return Ok(GuardCheckOutcome::Rejected {
                                report: GuardRejectionReport {
                                    stage: sid,
                                    reason: v.reason.into(),
                                    source: v.source.into(),
                                    component: v.component,
                                    component_name: None,
                                    mean_loss: mean_loss.is_finite().then_some(mean_loss),
                                    global_grad_norm: global_norm
                                        .is_finite()
                                        .then_some(global_norm),
                                    observed: v.observed,
                                    median: v.median,
                                    mad: v.mad,
                                    threshold: v.threshold,
                                    existing_weights_unsafe: v.existing_weights_unsafe,
                                    local_origin: true,
                                    consecutive_rejections: gs.recovery.consecutive_rejections,
                                    recovery_tier: tier,
                                    local_healthy: pre_health == WorkerHealth::Healthy
                                        && hosts.health == WorkerHealth::Healthy
                                        && matches!(action, RecoveryAction::SkipBatch),
                                    fail_closed: matches!(action, RecoveryAction::FailClosed),
                                },
                                action,
                                health: hosts.health,
                                recovery_generation: hosts.recovery_generation,
                                recoveries_used: gs.recovery.recoveries_used,
                                max_recoveries: gs.recovery.config().max_recoveries,
                            });
                        }

                        // 2. Stage prospective AdamW candidate and check component/moment/update health.
                        let eff_lr = gs.recovery.effective_lr(gs.base_lr);
                        let now = origin.elapsed();
                        let host = hosts.stage_mut(sid)?;
                        match worker.stage_guard_candidate(
                            host,
                            key,
                            scale,
                            eff_lr,
                            mean_loss,
                            global_norm,
                            &gs.guard,
                            now,
                        )? {
                            Ok(_obs) => Ok(GuardCheckOutcome::Ready),
                            Err((v, abort_ev)) => {
                                if let Some(ev) = abort_ev {
                                    let _ = terminal_tx.send(ev);
                                }
                                let comp_name = v
                                    .component
                                    .and_then(|ci| {
                                        host.optimizer
                                            .as_guarded()
                                            .ok()
                                            .and_then(|g| g.component_name(ci))
                                    })
                                    .map(str::to_string);
                                let pre_health = hosts.health;
                                let action = if v.existing_weights_unsafe {
                                    escalate_unsafe_weights(hosts, gs)
                                } else {
                                    let a = gs.recovery.on_rejected(false);
                                    hosts.health = gs.recovery.health;
                                    hosts.recovery_generation = gs.recovery.recovery_generation;
                                    a
                                };
                                if matches!(action, RecoveryAction::ResetOptimizer) {
                                    hosts.pending_tier2_reset = true;
                                }
                                if matches!(
                                    action,
                                    RecoveryAction::EnterHealMode | RecoveryAction::FailClosed
                                ) {
                                    close_publish_fence(&hosts.publish_epoch);
                                }
                                if matches!(
                                    action,
                                    RecoveryAction::ResetOptimizer
                                        | RecoveryAction::EnterHealMode
                                        | RecoveryAction::FailClosed
                                ) {
                                    if is_driver {
                                        let _ = recovery_tx.send(Some(OwnerRecoveryNotice {
                                            action,
                                            reason: v.reason,
                                            recovery_generation: hosts.recovery_generation,
                                            recoveries_used: gs.recovery.recoveries_used,
                                            max_recoveries: gs.recovery.config().max_recoveries,
                                        }));
                                    } else {
                                        let _ =
                                            terminal_tx.send(OwnerTerminalEvent::RecoveryNeeded {
                                                action,
                                                reason: v.reason,
                                                recovery_generation: hosts.recovery_generation,
                                            });
                                    }
                                }
                                let tier = match action {
                                    RecoveryAction::SkipBatch | RecoveryAction::Resume => 1,
                                    RecoveryAction::ResetOptimizer => 2,
                                    RecoveryAction::EnterHealMode | RecoveryAction::FailClosed => 3,
                                };
                                Ok(GuardCheckOutcome::Rejected {
                                    report: GuardRejectionReport {
                                        stage: sid,
                                        reason: v.reason.into(),
                                        source: v.source.into(),
                                        component: v.component,
                                        component_name: comp_name,
                                        mean_loss: mean_loss.is_finite().then_some(mean_loss),
                                        global_grad_norm: global_norm
                                            .is_finite()
                                            .then_some(global_norm),
                                        observed: v.observed,
                                        median: v.median,
                                        mad: v.mad,
                                        threshold: v.threshold,
                                        existing_weights_unsafe: v.existing_weights_unsafe,
                                        local_origin: true,
                                        consecutive_rejections: gs.recovery.consecutive_rejections,
                                        recovery_tier: tier,
                                        local_healthy: pre_health == WorkerHealth::Healthy
                                            && hosts.health == WorkerHealth::Healthy
                                            && matches!(action, RecoveryAction::SkipBatch),
                                        fail_closed: matches!(action, RecoveryAction::FailClosed),
                                    },
                                    action,
                                    health: hosts.health,
                                    recovery_generation: hosts.recovery_generation,
                                    recoveries_used: gs.recovery.recoveries_used,
                                    max_recoveries: gs.recovery.config().max_recoveries,
                                })
                            }
                        }
                    })(),
                    _ => Err(anyhow::anyhow!(
                        "CheckGuardStep only valid on Partial owner"
                    )),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FallbackCheckGuard {
                session_id,
                global_norm,
                mean_loss,
                reply,
            } => {
                // ADR 011 §8.10: Validate frozen fallback global finiteness without mutating live Full
                // optimizer or consuming live recovery budget!
                let res = match self {
                    Self::Trainer {
                        hosts,
                        guard_state,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        ensure!(!hosts.poisoned, "poisoned: full trainer store is poisoned");
                        ensure!(
                            hosts.health.may_publish(),
                            "busy: full trainer fenced for recovery"
                        );
                        let (cur, sess) =
                            fb.active.as_ref().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let fb_stage = sess.first_stage();
                        let max_grad = guard_state
                            .as_ref()
                            .map_or(10_000.0, |g| g.guard.config().grad_abs_max);
                        if !mean_loss.is_finite()
                            || !global_norm.is_finite()
                            || global_norm > max_grad
                        {
                            let reason = if !mean_loss.is_finite() || !global_norm.is_finite() {
                                crate::core::SpikeReasonCode::NonFinite
                            } else {
                                crate::core::SpikeReasonCode::UpwardGradSpike
                            };
                            let source = if !mean_loss.is_finite() {
                                crate::core::SpikeSourceCode::Loss
                            } else {
                                crate::core::SpikeSourceCode::GlobalGradNorm
                            };
                            return Ok(GuardCheckOutcome::Rejected {
                                report: GuardRejectionReport {
                                    stage: fb_stage,
                                    reason,
                                    source,
                                    component: None,
                                    component_name: None,
                                    mean_loss: mean_loss.is_finite().then_some(mean_loss),
                                    global_grad_norm: global_norm
                                        .is_finite()
                                        .then_some(global_norm),
                                    observed: global_norm.is_finite().then_some(global_norm),
                                    median: None,
                                    mad: None,
                                    threshold: Some(max_grad),
                                    existing_weights_unsafe: false,
                                    local_origin: true,
                                    consecutive_rejections: 0,
                                    recovery_tier: 1,
                                    local_healthy: false,
                                    fail_closed: false,
                                },
                                action: RecoveryAction::SkipBatch,
                                health: hosts.health,
                                recovery_generation: hosts.recovery_generation,
                                recoveries_used: 0,
                                max_recoveries: 0,
                            });
                        }
                        Ok(GuardCheckOutcome::Ready)
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::MarkCommitStarted { key, reply } => {
                let res = match self {
                    Self::Partial { worker, origin, .. } => worker
                        .mark_commit_decision_started(key)
                        .map(|wd| wd.map(|d| tokio::time::Instant::from_std(*origin + d))),
                    _ => Err(anyhow::anyhow!(
                        "MarkCommitStarted only valid on Partial owner"
                    )),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::CommitStep {
                key,
                authorize,
                reply,
            } => {
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        guard_state,
                        worker,
                        origin,
                        terminal_tx,
                        health_tx,
                        ..
                    } => (|| {
                        ensure!(!hosts.poisoned, "poisoned: owner store is poisoned");
                        let ctrl = hosts.control_for(*stage_id).cloned();
                        let mut owner_ver = hosts.version;
                        let host = hosts.stage_mut(*stage_id)?;
                        let origin_val = *origin;
                        let res = worker.commit_step(
                            host,
                            &mut owner_ver,
                            ctrl.as_ref(),
                            key,
                            origin.elapsed(),
                            |writer_dl, mutate| {
                                let abs_wd = writer_dl
                                    .map(|d| tokio::time::Instant::from_std(origin_val + d));
                                authorize(abs_wd, mutate)
                            },
                        );
                        match res {
                            Ok((ov, pv, tokens, guarded_obs, ev)) => {
                                hosts.version = ov;
                                // P1-05: Atomically record accepted guarded observation & ramp
                                // progression inside CommitStep right after commit succeeds!
                                if let (Some((mean_loss, global_norm)), Some(gs)) =
                                    (guarded_obs, guard_state.as_mut())
                                {
                                    gs.guard.record_accepted(crate::core::GlobalObservation {
                                        mean_loss,
                                        global_grad_norm: global_norm,
                                        loss_finite: mean_loss.is_finite(),
                                        gradients_finite: global_norm.is_finite(),
                                    });
                                    gs.recovery.on_committed();
                                    gs.committed_steps = gs.committed_steps.saturating_add(1);
                                    hosts.health = gs.recovery.health;
                                }
                                let _ = terminal_tx.send(ev);
                                Ok((ov, pv, tokens))
                            }
                            Err(err) => {
                                if worker.phase() == super::stage_worker::WorkerPhase::Poisoned {
                                    hosts.poisoned = true;
                                    close_publish_fence(&hosts.publish_epoch);
                                    let reason = format!("{err:#}");
                                    let _ = terminal_tx.send(OwnerTerminalEvent::Poisoned {
                                        reason: reason.clone(),
                                    });
                                    let _ = health_tx.send(Some(reason));
                                }
                                Err(err)
                            }
                        }
                    })(),
                    _ => Err(anyhow::anyhow!("CommitStep only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::AbortAttempt { key, reply } => {
                let aborted = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        terminal_tx,
                        ..
                    } => hosts
                        .stage_mut(*stage_id)
                        .map(|h| {
                            if let Some(ev) =
                                worker.abort_attempt(Some(key), &mut h.optimizer, false, "abort")
                            {
                                let _ = terminal_tx.send(ev);
                                true
                            } else {
                                false
                            }
                        })
                        .unwrap_or(false),
                    _ => false,
                };
                if let Some(r) = reply {
                    let _ = r.send(Ok(aborted));
                }
            }
            PipelineCommand::WorkerMetrics { reply } => {
                let res = match self {
                    Self::Partial { worker, .. } => Ok(worker.metrics()),
                    _ => Err(anyhow::anyhow!("WorkerMetrics only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::BeginFallback {
                first,
                end,
                batch,
                context,
                micros,
                offered_window,
                deadline,
                cancel,
                reply,
            } => {
                let res = match self {
                    Self::Trainer {
                        hosts,
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        ensure!(!hosts.poisoned, "poisoned: full trainer store is poisoned");
                        ensure!(
                            hosts.health.may_publish() && !hosts.pending_tier2_reset,
                            "busy: full trainer is in recovery (health={:?})",
                            hosts.health
                        );
                        ensure!(fb.active.is_none(), "busy: fallback slot already occupied");
                        let now = origin.elapsed();
                        let abs_deadline = deadline
                            .checked_duration_since(*origin)
                            .unwrap_or(Duration::ZERO);
                        ensure!(now < abs_deadline, "fallback deadline already expired");
                        ensure!(
                            fb.admission.try_admit(now),
                            "busy: fallback anti-starvation budget exhausted"
                        );
                        let t0 = Instant::now();
                        let session_res = FallbackSession::snapshot_from_hosts(
                            &hosts.model,
                            &hosts.identity.pipeline,
                            &hosts.tokens,
                            &hosts.stages,
                            first,
                            end,
                            batch,
                            context,
                            micros,
                            offered_window,
                            fb.worker_limits,
                            fb.max_replica_bytes,
                            now,
                            abs_deadline,
                            cancel,
                        );
                        fb.admission.debit_owner_time(t0.elapsed());
                        let mut session = session_res?;
                        session.set_source_owner_version(hosts.version);
                        let id = fb.next_id;
                        fb.next_id = fb
                            .next_id
                            .checked_add(1)
                            .context("fallback session id exhausted")?;
                        let window = session.window();
                        let copied = session.copied_bytes();
                        fb.active = Some((id, session));
                        Ok((id, window, copied))
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                // Direct send check eliminates lost-reply race (P0-2).
                if let Err(Ok((id, _, _))) = reply.send(res)
                    && let Self::Trainer {
                        fallback: Some(fb), ..
                    } = self
                    && fb.active.as_ref().is_some_and(|(cur, _)| *cur == id)
                    && let Some((_, sess)) = fb.active.take()
                {
                    sess.cancel_now();
                }
            }
            PipelineCommand::ExtendFallback { session_id, reply } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        hosts,
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        ensure!(!hosts.poisoned, "poisoned: full trainer store is poisoned");
                        ensure!(
                            hosts.health.may_publish() && !hosts.pending_tier2_reset,
                            "busy: full trainer fenced for recovery"
                        );
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let r = sess.extend_one_stage(
                            &hosts.model,
                            &hosts.identity.pipeline,
                            &hosts.tokens,
                            &hosts.stages,
                            hosts.version,
                            origin.elapsed(),
                        );
                        fb.admission.debit_owner_time(t0.elapsed());
                        r
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FallbackReserveSlot {
                session_id,
                i,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let r = sess.reserve_slot(i, origin.elapsed());
                        fb.admission.debit_owner_time(t0.elapsed());
                        r
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FallbackReleaseSlot {
                session_id,
                i,
                reply,
            } => {
                if let Self::Trainer {
                    fallback: Some(fb), ..
                } = self
                    && let Some((cur, sess)) = fb.active.as_mut()
                    && *cur == session_id
                {
                    sess.release_slot(i);
                }
                if let Some(r) = reply {
                    let _ = r.send(Ok(()));
                }
            }
            PipelineCommand::FallbackStartForward {
                session_id,
                i,
                input,
                targets_u32,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let r = sess.start_forward_cursor(i, input, targets_u32, origin.elapsed());
                        fb.admission.debit_owner_time(t0.elapsed());
                        r
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FallbackForwardQuantum {
                session_id,
                i: _i,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let out = sess.step_forward_quantum(origin.elapsed(), || origin.elapsed());
                        fb.admission.debit_owner_time(t0.elapsed());
                        let prog = out?;
                        Ok(match prog {
                            FallbackStepProgress::Pending => FallbackStepProgress::Pending,
                            FallbackStepProgress::Done((v, slot_exp)) => {
                                let slot_dl =
                                    slot_exp.map(|d| tokio::time::Instant::from_std(*origin + d));
                                FallbackStepProgress::Done((v, slot_dl))
                            }
                        })
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FallbackStartBackward {
                session_id,
                i,
                grad_values,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let r = sess.start_backward_cursor(i, grad_values, origin.elapsed());
                        fb.admission.debit_owner_time(t0.elapsed());
                        r
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FallbackBackwardQuantum {
                session_id,
                i: _i,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let out = sess.step_backward_quantum(origin.elapsed(), || origin.elapsed());
                        fb.admission.debit_owner_time(t0.elapsed());
                        let prog = out?;
                        Ok(match prog {
                            FallbackStepProgress::Pending => FallbackStepProgress::Pending,
                            FallbackStepProgress::Done((g, _, slot_exp)) => {
                                let slot_dl =
                                    slot_exp.map(|d| tokio::time::Instant::from_std(*origin + d));
                                FallbackStepProgress::Done((g, slot_dl))
                            }
                        })
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FallbackStartSummary { session_id, reply } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let out = sess.start_summary_cursor(origin.elapsed());
                        fb.admission.debit_owner_time(t0.elapsed());
                        out
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FallbackSummaryQuantum { session_id, reply } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let out = sess.step_summary_quantum(origin.elapsed());
                        fb.admission.debit_owner_time(t0.elapsed());
                        out
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FinishFallback {
                session_id,
                authorize,
                reply,
            } => {
                // Strict normal-completion cleanup: verify healthy owner, exact live completed
                // session, and run atomic commit authorization AT owner execution before dropping
                // private CPU copies WITHOUT firing `cancel_now()`!
                let res = match self {
                    Self::Trainer {
                        hosts,
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        ensure!(!hosts.poisoned, "poisoned: full trainer store is poisoned");
                        ensure!(
                            hosts.health.may_publish() && !hosts.pending_tier2_reset,
                            "stale FinishFallback: full trainer fenced for recovery"
                        );
                        let (cur, sess) = fb
                            .active
                            .as_ref()
                            .context("stale FinishFallback: no active fallback session")?;
                        ensure!(
                            *cur == session_id,
                            "stale FinishFallback: session id mismatch"
                        );
                        sess.verify_ready_to_finish(origin.elapsed())?;
                        authorize(None, &mut || Ok(()))?;
                        let t0 = Instant::now();
                        let _ = fb.active.take();
                        fb.admission.debit_owner_time(t0.elapsed());
                        Ok(())
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::AbortFallback { session_id, reply } => {
                if let Self::Trainer {
                    fallback: Some(fb), ..
                } = self
                    && fb
                        .active
                        .as_ref()
                        .is_some_and(|(cur, _)| *cur == session_id)
                {
                    let t0 = Instant::now();
                    if let Some((_, sess)) = fb.active.take() {
                        sess.cancel_now();
                        drop(sess);
                    }
                    fb.admission.debit_owner_time(t0.elapsed());
                }
                if let Some(r) = reply {
                    let _ = r.send(Ok(()));
                }
            }
            PipelineCommand::EnableFallbackIdleDrain { reply } => {
                if let Self::Trainer {
                    origin,
                    fallback: Some(fb),
                    ..
                } = self
                {
                    fb.admission.enable_idle_drain(origin.elapsed());
                }
                let _ = reply.send(Ok(()));
            }
        }
    }

    fn advance_freeze(&self, active_freeze: &mut Option<ActiveFreeze>) {
        let Some(freeze) = active_freeze.as_mut() else {
            return;
        };
        if freeze.reply.is_closed() {
            *active_freeze = None;
            return;
        }
        let step_res = match self {
            Self::Observer { hosts } => freeze.advance_slice(&hosts.stages),
            Self::Trainer { hosts, .. } => freeze.advance_slice(&hosts.stages),
            Self::Partial { .. } => {
                let failed = active_freeze.take().unwrap();
                let _ = failed
                    .reply
                    .send(Err(anyhow::anyhow!("freeze invalid on Partial owner")));
                return;
            }
        };
        match step_res {
            Ok(true) => {
                let done = active_freeze.take().unwrap();
                let (reply, img) = done.finish();
                let _ = reply.send(img);
            }
            Ok(false) => {}
            Err(err) => {
                let failed = active_freeze.take().unwrap();
                let _ = failed.reply.send(Err(err));
            }
        }
    }
}

fn sha256_file(path: &std::path::Path) -> Result<[u8; 32]> {
    use sha2::{Digest as _, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().into())
}

type Reply<T> = oneshot::Sender<Result<T>>;

/// Transaction closure running org-lock authorization check + infallible host swap (P0.2).
pub(crate) type CommitTx = Box<dyn FnOnce(&mut dyn FnMut()) -> Result<()> + Send>;

/// One-shot authorization closure run immediately prior to irreversible local `AdamW::step()`,
/// executing the mutation closure while the generation fence (`commit_lock`) is held (P0-4).
pub(crate) type AuthorizeCommit = Box<
    dyn FnOnce(Option<tokio::time::Instant>, &mut (dyn FnMut() -> Result<()> + Send)) -> Result<()>
        + Send,
>;

type LossItemReply = (f32, u64, Option<Vec<f32>>, Option<tokio::time::Instant>);
type BackwardItemReply = (Option<Vec<f32>>, Option<tokio::time::Instant>);

enum PipelineCommand {
    BeginAttempt {
        attempt: Attempt,
        service_epoch: u64,
        batch: u16,
        context: u32,
        micros: u16,
        offered_window: u16,
        deadline: Instant,
        cancel: AttemptCancel,
        reply: Reply<(AttemptKey, u16)>,
    },
    ReserveSlot {
        key: AttemptKey,
        i: u16,
        reply: Reply<()>,
    },
    ReleaseSlot {
        key: AttemptKey,
        i: u16,
        reply: Option<Reply<()>>,
    },
    ForwardItem {
        key: AttemptKey,
        i: u16,
        input: OwnedStageInput,
        reply: Reply<Vec<f32>>,
    },
    LossItem {
        key: AttemptKey,
        i: u16,
        input: OwnedStageInput,
        targets_u32: Vec<u32>,
        reply: Reply<LossItemReply>,
    },
    BackwardItem {
        key: AttemptKey,
        i: u16,
        grad_values: Vec<f32>,
        reply: Reply<BackwardItemReply>,
    },
    PrepareStep {
        key: AttemptKey,
        reply: Reply<Summary>,
    },
    ScaleStep {
        key: AttemptKey,
        scale: f64,
        reply: Reply<()>,
    },
    CheckGuardStep {
        key: AttemptKey,
        scale: f64,
        global_norm: f64,
        mean_loss: f64,
        is_driver: bool,
        reply: Reply<GuardCheckOutcome>,
    },
    FallbackCheckGuard {
        session_id: u64,
        global_norm: f64,
        mean_loss: f64,
        reply: Reply<GuardCheckOutcome>,
    },
    MarkCommitStarted {
        key: AttemptKey,
        reply: Reply<Option<tokio::time::Instant>>,
    },
    CommitStep {
        key: AttemptKey,
        authorize: AuthorizeCommit,
        reply: Reply<(u64, u64, u64)>,
    },
    AbortAttempt {
        key: AttemptKey,
        reply: Option<Reply<bool>>,
    },
    WorkerMetrics {
        reply: Reply<WorkerMetrics>,
    },
    BeginFallback {
        first: StageId,
        end: StageId,
        batch: u16,
        context: u32,
        micros: u16,
        offered_window: u16,
        deadline: Instant,
        cancel: AttemptCancel,
        reply: Reply<(u64, u16, u64)>,
    },
    ExtendFallback {
        session_id: u64,
        reply: Reply<(StageId, u16, u64)>,
    },
    FallbackReserveSlot {
        session_id: u64,
        i: u16,
        reply: Reply<()>,
    },
    FallbackReleaseSlot {
        session_id: u64,
        i: u16,
        reply: Option<Reply<()>>,
    },
    FallbackStartForward {
        session_id: u64,
        i: u16,
        input: OwnedStageInput,
        targets_u32: Vec<u32>,
        reply: Reply<()>,
    },
    FallbackForwardQuantum {
        session_id: u64,
        i: u16,
        reply: Reply<FallbackStepProgress<(FallbackForwardOut, Option<tokio::time::Instant>)>>,
    },
    FallbackStartBackward {
        session_id: u64,
        i: u16,
        grad_values: Vec<f32>,
        reply: Reply<()>,
    },
    FallbackBackwardQuantum {
        session_id: u64,
        i: u16,
        reply: Reply<FallbackStepProgress<BackwardItemReply>>,
    },
    FallbackStartSummary {
        session_id: u64,
        reply: Reply<()>,
    },
    FallbackSummaryQuantum {
        session_id: u64,
        reply: Reply<FallbackStepProgress<Summary>>,
    },
    FinishFallback {
        session_id: u64,
        authorize: AuthorizeCommit,
        reply: Reply<()>,
    },
    AbortFallback {
        session_id: u64,
        reply: Option<Reply<()>>,
    },
    EnableFallbackIdleDrain {
        reply: Reply<()>,
    },
}

enum Command {
    SetControls {
        controls: Vec<(StageId, StageControl)>,
        reply: Reply<()>,
    },
    Step {
        batch: HostBatch,
        step: usize,
        tokens: u64,
        reply: Reply<f64>,
    },
    GuardedStep {
        batch: HostBatch,
        tokens: u64,
        reply: Reply<GuardedStepReport>,
    },
    ResetOptimizer {
        reply: Reply<ResetOptimizerOutcome>,
    },
    BeginRecovery {
        reason: SpikeReason,
        reply: Reply<(u64, u64, Vec<StageStamp>)>,
    },
    InstallRecoveryCheckpoint {
        path: PathBuf,
        expected_artifact_sha256: [u8; 32],
        expected_recovery_gen: u64,
        reply: Reply<(ImageStamp, u64, f64)>,
    },
    InstallRecoveryFull {
        verified: Box<VerifiedFull>,
        expected_version: u64,
        expected_recovery_gen: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
        reply: Reply<(ImageStamp, u64, f64)>,
    },
    InstallRecoveryStage {
        verified: Box<VerifiedStageInstall>,
        expected_version: u64,
        expected_recovery_gen: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
        reply: Reply<(u64, StageStamp, u64, f64)>,
    },
    InstallRecoveryPull {
        stages: Vec<(StageId, Vec<f32>, u64)>,
        expected_version: u64,
        expected_recovery_gen: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
        reply: Reply<(ImageStamp, u64, f64)>,
    },
    FinishRecovery {
        expected_recovery_gen: u64,
        reply: Reply<f64>,
    },
    FailRecovery {
        reply: Reply<()>,
    },
    VerifyExistingWeights {
        reply: Reply<Option<GuardViolation>>,
    },
    Evaluate {
        reply: Reply<(u64, f64)>,
    },
    Prepare {
        stage: StageId,
        round: u64,
        reply: Reply<usize>,
    },
    Accept {
        stage: StageId,
        offer: Box<GroupOffer>,
        reply: Reply<(AcceptedRound, Arc<Snapshot>)>,
    },
    Apply {
        stage: StageId,
        output: Box<AllReduceOutput>,
        #[cfg(feature = "test-hooks")]
        trace: Option<PathBuf>,
        reply: Reply<usize>,
    },
    Save {
        scope: LoadScope,
        expected_version: Option<u64>,
        dir: PathBuf,
        prefix: String,
        reply: Reply<PathBuf>,
    },
    InstallFull {
        verified: Box<VerifiedFull>,
        expected_version: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
        reply: Reply<ImageStamp>,
    },
    InstallStage {
        verified: Box<VerifiedStageInstall>,
        expected_version: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
        reply: Reply<(u64, StageStamp, usize)>,
    },
    Freeze {
        permit: ImagePermit,
        reply: Reply<FrozenImage>,
    },
    Barrier {
        reply: Reply<ImageStamp>,
    },
    BarrierScoped {
        reply: Reply<HostedStamp>,
    },
    Pipeline(PipelineCommand),
}

/// Synchronous wake handle unparking the dedicated owner thread whenever a command is
/// enqueued, an attempt cancellation latch is set, or the last handle drops (ADR 008 §7).
pub(crate) struct OwnerWaker {
    thread: Thread,
    woken: AtomicBool,
}

impl OwnerWaker {
    fn new(thread: Thread) -> Self {
        Self {
            thread,
            woken: AtomicBool::new(false),
        }
    }

    /// Synchronously wakes the owner thread (safe to call from Drop / async tasks).
    pub(crate) fn wake(&self) {
        self.woken.store(true, Ordering::Release);
        self.thread.unpark();
    }
}

fn run_owner_loop<M: ModelSpec>(
    mut owner: OwnerState<M>,
    mut rx: mpsc::Receiver<Command>,
    mut pipeline_rx: mpsc::Receiver<PipelineCommand>,
    waker: Arc<OwnerWaker>,
) {
    let mut active_freeze: Option<ActiveFreeze> = None;
    let mut main_closed = false;
    let mut pipe_closed = false;

    loop {
        owner.sweep_and_flush_parked(&mut active_freeze);

        // P1-14: Bounded arbitration — service up to 4 ready ordinary commands (local Full steps,
        // SPARTA Prepare/Accept/Apply, Save, Barrier) before yielding 1 quantum to pipeline_rx,
        // so ready local work always wins without starving active fallback quanta!
        let mut did_work = false;
        if !main_closed {
            for _ in 0..4 {
                match rx.try_recv() {
                    Ok(cmd) => {
                        owner.handle(cmd, &mut active_freeze);
                        owner.sweep_and_flush_parked(&mut active_freeze);
                        did_work = true;
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        main_closed = true;
                        break;
                    }
                }
            }
        }
        if !pipe_closed {
            match pipeline_rx.try_recv() {
                Ok(pcmd) => {
                    owner.handle(Command::Pipeline(pcmd), &mut active_freeze);
                    owner.sweep_and_flush_parked(&mut active_freeze);
                    did_work = true;
                }
                Err(mpsc::error::TryRecvError::Empty) => {}
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    pipe_closed = true;
                }
            }
        }
        if !did_work && active_freeze.is_some() {
            owner.advance_freeze(&mut active_freeze);
            did_work = true;
        }

        if main_closed && pipe_closed && active_freeze.is_none() {
            break;
        }
        if did_work {
            continue;
        }

        // Re-check wake flag before parking so no wake between try_recv and park is lost.
        if waker.woken.swap(false, Ordering::AcqRel) {
            continue;
        }
        match owner.next_park_timeout() {
            Some(dur) if dur.is_zero() => continue,
            Some(dur) => std::thread::park_timeout(dur.min(Duration::from_millis(50))),
            None => std::thread::park_timeout(Duration::from_millis(50)),
        }
    }
}

/// Shared model-agnostic async handle to the dedicated `model-owner` OS thread.
#[derive(Clone)]
pub(crate) struct ModelOwner {
    tx: mpsc::Sender<Command>,
    pipeline_tx: mpsc::Sender<PipelineCommand>,
    waker: Arc<OwnerWaker>,
    health: watch::Receiver<Option<String>>,
    recovery: watch::Receiver<Option<OwnerRecoveryNotice>>,
    publish_epoch: Arc<AtomicU64>,
}

/// Trainer-scoped owner handle exposing `step`, `evaluate`, fallback RPCs, and shared SPARTA/save methods.
#[derive(Clone)]
pub(crate) struct TrainerOwner(ModelOwner);

/// Observer-scoped owner handle with zero training/optimizer capabilities.
#[derive(Clone)]
pub(crate) struct ObserverOwner(ModelOwner);

/// Partial-Trainer-scoped owner handle exposing keyed activation leases, VJP, and commit commands.
#[derive(Clone)]
pub(crate) struct PartialOwner(ModelOwner);

impl TrainerOwner {
    pub(crate) fn shared(&self) -> ModelOwner {
        self.0.clone()
    }

    pub(crate) fn waker(&self) -> Arc<OwnerWaker> {
        self.0.waker.clone()
    }

    pub(crate) async fn step(&self, batch: HostBatch, step: usize, tokens: u64) -> Result<f64> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_main(Command::Step {
                batch,
                step,
                tokens,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn guarded_step(
        &self,
        batch: HostBatch,
        tokens: u64,
    ) -> Result<GuardedStepReport> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_main(Command::GuardedStep {
                batch,
                tokens,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn reset_optimizer(&self) -> Result<ResetOptimizerOutcome> {
        let (reply, rx) = oneshot::channel();
        self.0.send_main(Command::ResetOptimizer { reply }).await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn begin_recovery(
        &self,
        reason: SpikeReason,
    ) -> Result<(u64, u64, Vec<StageStamp>)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_main(Command::BeginRecovery { reason, reply })
            .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn install_recovery_checkpoint(
        &self,
        path: PathBuf,
        expected_artifact_sha256: [u8; 32],
        expected_recovery_gen: u64,
    ) -> Result<(ImageStamp, u64, f64)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_main(Command::InstallRecoveryCheckpoint {
                path,
                expected_artifact_sha256,
                expected_recovery_gen,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    #[allow(dead_code)]
    pub(crate) async fn install_recovery_full(
        &self,
        verified: VerifiedFull,
        expected_version: u64,
        expected_recovery_gen: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
    ) -> Result<(ImageStamp, u64, f64)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_main(Command::InstallRecoveryFull {
                verified: Box::new(verified),
                expected_version,
                expected_recovery_gen,
                fence,
                commit_tx,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn install_recovery_pull(
        &self,
        stages: Vec<(StageId, Vec<f32>, u64)>,
        expected_version: u64,
        expected_recovery_gen: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
    ) -> Result<(ImageStamp, u64, f64)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_main(Command::InstallRecoveryPull {
                stages,
                expected_version,
                expected_recovery_gen,
                fence,
                commit_tx,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn finish_recovery(&self, expected_recovery_gen: u64) -> Result<f64> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_main(Command::FinishRecovery {
                expected_recovery_gen,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn fail_recovery(&self) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0.send_main(Command::FailRecovery { reply }).await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn verify_existing_weights(&self) -> Result<Option<GuardViolation>> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_main(Command::VerifyExistingWeights { reply })
            .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn evaluate(&self) -> Result<(u64, f64)> {
        let (reply, rx) = oneshot::channel();
        self.0.send_main(Command::Evaluate { reply }).await?;
        rx.await.context("model owner failed")?
    }

    /// Snapshots committed weights for `[first, end)` into a private CPU fallback session,
    /// returning `(session_id, negotiated_window, copied_bytes)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn begin_fallback(
        &self,
        first: StageId,
        end: StageId,
        batch: u16,
        context: u32,
        micros: u16,
        offered_window: u16,
        deadline: Instant,
        cancel: AttemptCancel,
    ) -> Result<(u64, u16, u64)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::BeginFallback {
                first,
                end,
                batch,
                context,
                micros,
                offered_window,
                deadline,
                cancel,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    /// Extends an active CPU fallback session by one stage in-place without re-charging
    /// `FallbackAdmission` or firing cancellation.
    pub(crate) async fn extend_fallback(&self, session_id: u64) -> Result<(StageId, u16, u64)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::ExtendFallback { session_id, reply })
            .await?;
        rx.await.context("model owner failed")?
    }

    /// Pre-reserves a fallback activation slot before tensor ingress (P0-3).
    pub(crate) async fn fallback_reserve_slot(&self, session_id: u64, i: u16) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::FallbackReserveSlot {
                session_id,
                i,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    /// Releases a terminal fallback activation slot after `BackwardResp` is written/dropped.
    pub(crate) async fn fallback_release_slot(&self, session_id: u64, i: u16) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::FallbackReleaseSlot {
                session_id,
                i,
                reply: Some(reply),
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    /// Runs one microbatch forward (or terminal loss+VJP) on the active CPU fallback session,
    /// yielding between stages so a ready local Full `Step` waits at most one stage quantum (P1-14).
    pub(crate) async fn fallback_forward(
        &self,
        session_id: u64,
        i: u16,
        input: OwnedStageInput,
        targets_u32: Vec<u32>,
    ) -> Result<(FallbackForwardOut, Option<tokio::time::Instant>)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::FallbackStartForward {
                session_id,
                i,
                input,
                targets_u32,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")??;
        loop {
            let (reply, rx) = oneshot::channel();
            self.0
                .send_pipeline(PipelineCommand::FallbackForwardQuantum {
                    session_id,
                    i,
                    reply,
                })
                .await?;
            match rx.await.context("model owner failed")?? {
                FallbackStepProgress::Pending => continue,
                FallbackStepProgress::Done(out) => return Ok(out),
            }
        }
    }

    /// Runs one reverse microbatch VJP on a non-terminal CPU fallback session one stage per quantum (P1-14).
    pub(crate) async fn fallback_backward(
        &self,
        session_id: u64,
        i: u16,
        grad_values: Vec<f32>,
    ) -> Result<(Option<Vec<f32>>, Option<tokio::time::Instant>)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::FallbackStartBackward {
                session_id,
                i,
                grad_values,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")??;
        loop {
            let (reply, rx) = oneshot::channel();
            self.0
                .send_pipeline(PipelineCommand::FallbackBackwardQuantum {
                    session_id,
                    i,
                    reply,
                })
                .await?;
            match rx.await.context("model owner failed")?? {
                FallbackStepProgress::Pending => continue,
                FallbackStepProgress::Done(out) => return Ok(out),
            }
        }
    }

    /// Computes combined gradient summary over copied CPU fallback stages one stage per quantum (P1-14).
    pub(crate) async fn fallback_summary(&self, session_id: u64) -> Result<Summary> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::FallbackStartSummary { session_id, reply })
            .await?;
        rx.await.context("model owner failed")??;
        loop {
            let (reply, rx) = oneshot::channel();
            self.0
                .send_pipeline(PipelineCommand::FallbackSummaryQuantum { session_id, reply })
                .await?;
            match rx.await.context("model owner failed")?? {
                FallbackStepProgress::Pending => continue,
                FallbackStepProgress::Done(summary) => return Ok(summary),
            }
        }
    }

    /// Authorizes at owner execution and releases the active CPU fallback session cleanly after
    /// normal completion WITHOUT cancelling the attempt token.
    pub(crate) async fn finish_fallback(
        &self,
        session_id: u64,
        authorize: AuthorizeCommit,
    ) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::FinishFallback {
                session_id,
                authorize,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    /// Releases the active CPU fallback session and its private stores.
    pub(crate) async fn abort_fallback(&self, session_id: u64) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::AbortFallback {
                session_id,
                reply: Some(reply),
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    /// Validates guarded `/2` global finiteness on a frozen CPU fallback session without
    /// touching the live Full optimizer or recovery budget (ADR 011 §8.10).
    pub(crate) async fn fallback_check_guard(
        &self,
        session_id: u64,
        global_norm: f64,
        mean_loss: f64,
    ) -> Result<GuardCheckOutcome> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::FallbackCheckGuard {
                session_id,
                global_norm,
                mean_loss,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    /// Switches fallback admission into mixed-mode idle drain (1 token/sec) after local Full steps end.
    pub(crate) async fn enable_fallback_idle_drain(&self) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::EnableFallbackIdleDrain { reply })
            .await?;
        rx.await.context("model owner failed")?
    }
}

impl ObserverOwner {
    pub(crate) fn shared(&self) -> ModelOwner {
        self.0.clone()
    }
}

impl PartialOwner {
    pub(crate) fn shared(&self) -> ModelOwner {
        self.0.clone()
    }

    pub(crate) fn waker(&self) -> Arc<OwnerWaker> {
        self.0.waker.clone()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn begin_attempt(
        &self,
        attempt: Attempt,
        service_epoch: u64,
        batch: u16,
        context: u32,
        micros: u16,
        offered_window: u16,
        deadline: Instant,
        cancel: AttemptCancel,
    ) -> Result<(AttemptKey, u16)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::BeginAttempt {
                attempt,
                service_epoch,
                batch,
                context,
                micros,
                offered_window,
                deadline,
                cancel,
                reply,
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn reserve_slot(&self, key: AttemptKey, i: u16) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::ReserveSlot { key, i, reply })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn release_slot(&self, key: AttemptKey, i: u16) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::ReleaseSlot {
                key,
                i,
                reply: Some(reply),
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn forward_item(
        &self,
        key: AttemptKey,
        i: u16,
        input: OwnedStageInput,
    ) -> Result<Vec<f32>> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::ForwardItem {
                key,
                i,
                input,
                reply,
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn loss_item(
        &self,
        key: AttemptKey,
        i: u16,
        input: OwnedStageInput,
        targets_u32: Vec<u32>,
    ) -> Result<(f32, u64, Option<Vec<f32>>, Option<tokio::time::Instant>)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::LossItem {
                key,
                i,
                input,
                targets_u32,
                reply,
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn backward_item(
        &self,
        key: AttemptKey,
        i: u16,
        grad_values: Vec<f32>,
    ) -> Result<(Option<Vec<f32>>, Option<tokio::time::Instant>)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::BackwardItem {
                key,
                i,
                grad_values,
                reply,
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn prepare_step(&self, key: AttemptKey) -> Result<Summary> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::PrepareStep { key, reply })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn scale_step(&self, key: AttemptKey, scale: f64) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::ScaleStep { key, scale, reply })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn check_guard_step(
        &self,
        key: AttemptKey,
        scale: f64,
        global_norm: f64,
        mean_loss: f64,
        is_driver: bool,
    ) -> Result<GuardCheckOutcome> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::CheckGuardStep {
                key,
                scale,
                global_norm,
                mean_loss,
                is_driver,
                reply,
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn record_guard_committed(
        &self,
        _mean_loss: f64,
        _global_norm: f64,
    ) -> Result<()> {
        // P1-05: Guard history & recovery stabilization are updated atomically inside CommitStep.
        Ok(())
    }

    pub(crate) async fn reset_optimizer(&self) -> Result<ResetOptimizerOutcome> {
        let (reply, rx) = oneshot::channel();
        self.0.send_main(Command::ResetOptimizer { reply }).await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn begin_recovery(
        &self,
        reason: SpikeReason,
    ) -> Result<(u64, u64, Vec<StageStamp>)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_main(Command::BeginRecovery { reason, reply })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn install_recovery_stage(
        &self,
        verified: VerifiedStageInstall,
        expected_version: u64,
        expected_recovery_gen: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
    ) -> Result<(u64, StageStamp, u64, f64)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_main(Command::InstallRecoveryStage {
                verified: Box::new(verified),
                expected_version,
                expected_recovery_gen,
                fence,
                commit_tx,
                reply,
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn install_recovery_pull(
        &self,
        stages: Vec<(StageId, Vec<f32>, u64)>,
        expected_version: u64,
        expected_recovery_gen: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
    ) -> Result<(ImageStamp, u64, f64)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_main(Command::InstallRecoveryPull {
                stages,
                expected_version,
                expected_recovery_gen,
                fence,
                commit_tx,
                reply,
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn finish_recovery(&self, expected_recovery_gen: u64) -> Result<f64> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_main(Command::FinishRecovery {
                expected_recovery_gen,
                reply,
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn fail_recovery(&self) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0.send_main(Command::FailRecovery { reply }).await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn mark_commit_decision_started(
        &self,
        key: AttemptKey,
    ) -> Result<Option<tokio::time::Instant>> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::MarkCommitStarted { key, reply })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn commit_step(
        &self,
        key: AttemptKey,
        authorize: AuthorizeCommit,
    ) -> Result<(u64, u64, u64)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::CommitStep {
                key,
                authorize,
                reply,
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn abort_attempt(&self, key: AttemptKey) -> Result<bool> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::AbortAttempt {
                key,
                reply: Some(reply),
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn worker_metrics(&self) -> Result<WorkerMetrics> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::WorkerMetrics { reply })
            .await?;
        rx.await.context("partial owner failed")?
    }
}

impl ModelOwner {
    async fn send_main(&self, cmd: Command) -> Result<()> {
        self.tx
            .send(cmd)
            .await
            .map_err(|_| anyhow::anyhow!("owner stopped"))?;
        self.waker.wake();
        Ok(())
    }

    async fn send_pipeline(&self, cmd: PipelineCommand) -> Result<()> {
        self.pipeline_tx
            .send(cmd)
            .await
            .map_err(|_| anyhow::anyhow!("owner stopped"))?;
        self.waker.wake();
        Ok(())
    }

    /// Returns a cloned watch receiver that transitions to `Some(reason)` immediately if
    /// the owner enters a fatal poisoned state (P0-8).
    pub(crate) fn health_watch(&self) -> watch::Receiver<Option<String>> {
        self.health.clone()
    }

    /// Returns a cloned watch receiver notifying the runtime whenever any owner command
    /// discovers unsafe existing weights and latches recovery (ADR 011 P0-03).
    pub(crate) fn recovery_watch(&self) -> watch::Receiver<Option<OwnerRecoveryNotice>> {
        self.recovery.clone()
    }

    /// Issues a generation-qualified publication fence token for the current healthy epoch,
    /// or `None` if publication is currently fenced (ADR 011 P0-04).
    pub(crate) fn publish_token(&self) -> Option<crate::net::PublishFenceToken> {
        let cur = self.publish_epoch.load(Ordering::Acquire);
        if (cur & 1) == 1 {
            Some(crate::net::PublishFenceToken::new(
                self.publish_epoch.clone(),
                cur,
            ))
        } else {
            None
        }
    }

    /// Returns `Err` immediately if the owner is already poisoned (P0-8).
    pub(crate) fn check_health(&self) -> Result<()> {
        if let Some(reason) = self.health.borrow().as_ref() {
            bail!("fatal owner poison: {reason}");
        }
        Ok(())
    }

    pub(crate) async fn start_trainer_with_safety<M: ModelSpec>(
        model: M,
        config: TrainingConfig,
        index: usize,
        plan: Option<RunPlan>,
        fallback_cfg: Option<(u64, WorkerLimits)>,
        safety: TrainingSafetyOptions,
    ) -> Result<(TrainerOwner, PreparedTrainer, std::thread::JoinHandle<()>)> {
        let (tx, rx) = mpsc::channel::<Command>(4);
        let (pipeline_tx, pipeline_rx) = mpsc::channel::<PipelineCommand>(4);
        let (health_tx, health) = watch::channel(None);
        let (recovery_tx, recovery) = watch::channel(None);
        let publish_epoch = Arc::new(AtomicU64::new(1));
        let publish_epoch_t = publish_epoch.clone();
        let (ready, wait) = oneshot::channel();
        let handle = std::thread::Builder::new()
            .name("model-owner".into())
            .spawn(move || {
                let waker = Arc::new(OwnerWaker::new(std::thread::current()));
                let (owner, prepared) = match OwnerState::load_trainer(
                    model,
                    &config,
                    index,
                    plan,
                    fallback_cfg,
                    &safety,
                    health_tx,
                    recovery_tx,
                    publish_epoch_t,
                ) {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                if ready.send(Ok((prepared, waker.clone()))).is_err() {
                    return;
                }
                run_owner_loop(owner, rx, pipeline_rx, waker);
            })?;
        match wait
            .await
            .context("model owner failed during preparation")
            .and_then(|r| r)
        {
            Ok((prepared, waker)) => Ok((
                TrainerOwner(Self {
                    tx,
                    pipeline_tx,
                    waker,
                    health,
                    recovery,
                    publish_epoch,
                }),
                prepared,
                handle,
            )),
            Err(err) => {
                let _ = handle.join();
                Err(err)
            }
        }
    }

    pub(crate) async fn start_observer<M: ModelSpec>(
        model: M,
        config: ObserverConfig,
    ) -> Result<(ObserverOwner, PreparedCommon, std::thread::JoinHandle<()>)> {
        let (tx, rx) = mpsc::channel::<Command>(4);
        let (pipeline_tx, pipeline_rx) = mpsc::channel::<PipelineCommand>(4);
        let (_health_tx, health) = watch::channel(None);
        let (_recovery_tx, recovery) = watch::channel(None);
        let publish_epoch = Arc::new(AtomicU64::new(1));
        let (ready, wait) = oneshot::channel();
        let handle = std::thread::Builder::new()
            .name("observer-owner".into())
            .spawn(move || {
                let waker = Arc::new(OwnerWaker::new(std::thread::current()));
                let (owner, prepared) = match OwnerState::load_observer(model, &config) {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                if ready.send(Ok((prepared, waker.clone()))).is_err() {
                    return;
                }
                run_owner_loop(owner, rx, pipeline_rx, waker);
            })?;
        match wait
            .await
            .context("observer owner failed during preparation")
            .and_then(|r| r)
        {
            Ok((prepared, waker)) => Ok((
                ObserverOwner(Self {
                    tx,
                    pipeline_tx,
                    waker,
                    health,
                    recovery,
                    publish_epoch,
                }),
                prepared,
                handle,
            )),
            Err(err) => {
                let _ = handle.join();
                Err(err)
            }
        }
    }

    pub(crate) async fn start_partial<M: ModelSpec>(
        model: M,
        config: PartialStartConfig,
        index: usize,
    ) -> Result<(PartialOwner, PreparedPartial, std::thread::JoinHandle<()>)> {
        let (tx, rx) = mpsc::channel::<Command>(4);
        let (pipeline_tx, pipeline_rx) = mpsc::channel::<PipelineCommand>(4);
        let (health_tx, health) = watch::channel(None);
        let (recovery_tx, recovery) = watch::channel(None);
        let publish_epoch = Arc::new(AtomicU64::new(1));
        let publish_epoch_t = publish_epoch.clone();
        let (ready, wait) = oneshot::channel();
        let handle = std::thread::Builder::new()
            .name(format!("partial-owner-s{}", config.stage_id))
            .spawn(move || {
                let waker = Arc::new(OwnerWaker::new(std::thread::current()));
                let (owner, prepared) = match OwnerState::load_partial(
                    model,
                    &config,
                    index,
                    health_tx,
                    recovery_tx,
                    publish_epoch_t,
                ) {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                if ready.send(Ok((prepared, waker.clone()))).is_err() {
                    return;
                }
                run_owner_loop(owner, rx, pipeline_rx, waker);
            })?;
        match wait
            .await
            .context("partial owner failed during preparation")
            .and_then(|r| r)
        {
            Ok((prepared, waker)) => Ok((
                PartialOwner(Self {
                    tx,
                    pipeline_tx,
                    waker,
                    health,
                    recovery,
                    publish_epoch,
                }),
                prepared,
                handle,
            )),
            Err(err) => {
                let _ = handle.join();
                Err(err)
            }
        }
    }

    pub(crate) async fn set_controls(&self, controls: Vec<(StageId, StageControl)>) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::SetControls { controls, reply })
            .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn prepare(&self, stage: StageId, round: u64) -> Result<usize> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::Prepare {
            stage,
            round,
            reply,
        })
        .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn accept(
        &self,
        stage: StageId,
        offer: GroupOffer,
    ) -> Result<(AcceptedRound, Arc<Snapshot>)> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::Accept {
            stage,
            offer: Box::new(offer),
            reply,
        })
        .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn apply(
        &self,
        stage: StageId,
        output: AllReduceOutput,
        #[cfg(feature = "test-hooks")] trace: Option<PathBuf>,
    ) -> Result<usize> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::Apply {
            stage,
            output: Box::new(output),
            #[cfg(feature = "test-hooks")]
            trace,
            reply,
        })
        .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn save(
        &self,
        scope: LoadScope,
        expected_version: Option<u64>,
        dir: PathBuf,
        prefix: String,
    ) -> Result<PathBuf> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::Save {
            scope,
            expected_version,
            dir,
            prefix,
            reply,
        })
        .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn install_full(
        &self,
        verified: VerifiedFull,
        expected_version: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
    ) -> Result<ImageStamp> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::InstallFull {
            verified: Box::new(verified),
            expected_version,
            fence,
            commit_tx,
            reply,
        })
        .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn install_stage(
        &self,
        verified: VerifiedStageInstall,
        expected_version: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
    ) -> Result<(u64, StageStamp, usize)> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::InstallStage {
            verified: Box::new(verified),
            expected_version,
            fence,
            commit_tx,
            reply,
        })
        .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn freeze(&self, permit: ImagePermit) -> Result<FrozenImage> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::Freeze { permit, reply }).await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn barrier(&self) -> Result<ImageStamp> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::Barrier { reply }).await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn barrier_scoped(&self) -> Result<HostedStamp> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::BarrierScoped { reply }).await?;
        rx.await.context("model owner failed")?
    }
}
