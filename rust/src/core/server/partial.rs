//! Partial Trainer and Full-Trainer Fallback runtimes (`agora/pipeline/1`).
//!
//! - [`PipelineRole::Partial`]: Hosts a single stage `k` (`LoadScope::Stage(k)`),
//!   subscribes ONLY to `org` + `stage-k` SPARTA averaging, advertises itself via
//!   `pipeline/<peer>`, and executes stateless forward/backward/clip/commit attempts
//!   (as Stage 0 driver or Stage `k > 0` worker).
//! - [`PipelineRole::FullFallback`]: Runs normal local Full Trainer optimization and
//!   `0..S` SPARTA averaging while serving bounded frozen-CPU fallback intervals to
//!   Partial Trainers (and initiating stage-0 fallback prefixes when no healthy Partial 0
//!   exists per ADR 008 §8) without touching live GPU weights, gradients, or AdamW moments.

use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use iroh_tickets::endpoint::EndpointTicket;
use tokio::{sync::mpsc, time::timeout};
use tokio_util::sync::CancellationToken;

use super::{
    bootstrap::run_stage_startup_bootstrap,
    descriptor::{RunIdentity, RunPlanV1},
    healing::{
        QuarantineFilterState, RecoveryTarget, emit_step_rejected_events,
        run_clustered_tier3_healing,
    },
    owner::{
        GuardedStepReport, HostedStamp, ModelOwner, PartialStartConfig, ResetOptimizerOutcome,
    },
    recovery::RecoveryAction,
    runtime::{Participation, TrainOptions, TrainingConfig, write_run_plan_atomic},
    safety::TrainingSafetyOptions,
    stage_worker::{OwnerTerminalEvent, WorkerLimits, slot_activation_bytes},
};
use crate::{
    core::{
        GuardViolation, Progress, RecoveryFailureCode, RecoverySource, SpikeReason, SpikeSource,
        averaging::{coordinator::MultiStageCoordinator, state_averager_sparta::StageBinding},
    },
    data::{DocumentFilter, GuardedFeeder, HostBatch},
    models::spec::{LoadScope, ModelSpec, StageId},
    net::{
        StageHealth, Transport, TransportOptions,
        io::PipelineOrg,
        protocol::{
            matchmaking::RoundLimits,
            pipeline::{MAX_PIPELINE_BATCH, MAX_WINDOW},
            pipeline_directory::{
                ContactRole, MAX_ACTIVATION_BYTES, MAX_PIPELINE_WINDOW, MIN_ACTIVATION_BYTES,
                PipelineDirectory, PipelineRecordV1,
            },
            pipeline_sentinel::PipelineSentinel,
            progress::LocalProgress,
        },
        transport_pipeline::{
            AttemptReport, DriveAttemptError, LiveOwnerPort, MicrobatchSource, PipelineConfig,
            PipelineSharedState, drive_attempt,
        },
    },
    tch::WireCodec,
};

/// Default activation lease byte ceiling (256 MiB).
pub const DEFAULT_PIPELINE_ACTIVATION_BYTES: u64 = 268_435_456;
/// Default full-attempt timeout (30 seconds).
pub const DEFAULT_PIPELINE_TIMEOUT: Duration = Duration::from_secs(30);
/// Default Full Trainer CPU fallback replica memory cap (4 GiB).
pub const DEFAULT_FALLBACK_REPLICA_BYTES: u64 = 4_294_967_296;
/// Maximum allowed Full Trainer CPU fallback replica memory cap (64 GiB).
pub const MAX_FALLBACK_REPLICA_BYTES: u64 = 68_719_476_736;
/// Absence timer before the lowest-ID eligible Full Fallback initiates stage-0 fallback (ADR 008 §8).
const STAGE0_FALLBACK_ABSENCE_DELAY: Duration = Duration::from_secs(30);

enum PartialFeeder {
    Unguarded(crate::data::Feeder),
    Guarded(GuardedFeeder),
}

fn guard_rejection_to_violation(
    grej: &crate::net::protocol::pipeline::GuardRejectionReport,
    completed_steps: usize,
) -> GuardViolation {
    let reason = match grej.reason {
        crate::core::SpikeReasonCode::UpwardGradSpike => SpikeReason::UpwardGradSpike,
        crate::core::SpikeReasonCode::DownwardLossDrop => SpikeReason::DownwardLossDrop,
        crate::core::SpikeReasonCode::NonFinite => SpikeReason::NonFinite,
        crate::core::SpikeReasonCode::ParamNormBlowup => SpikeReason::ParamNormBlowup,
    };
    let source = match grej.source {
        crate::core::SpikeSourceCode::Loss => SpikeSource::Loss,
        crate::core::SpikeSourceCode::Gradient => SpikeSource::Gradient,
        crate::core::SpikeSourceCode::GlobalGradNorm => SpikeSource::GlobalGradNorm,
        crate::core::SpikeSourceCode::ExistingParameter => SpikeSource::ExistingParameter,
        crate::core::SpikeSourceCode::CandidateParameter => SpikeSource::CandidateParameter,
        crate::core::SpikeSourceCode::CandidateMoment => SpikeSource::CandidateMoment,
        crate::core::SpikeSourceCode::CandidateUpdate => SpikeSource::CandidateUpdate,
    };
    GuardViolation {
        reason,
        source,
        stage: Some(grej.stage),
        component: grej.component,
        observed: grej.observed,
        non_finite: None,
        median: grej.median,
        mad: grej.mad,
        threshold: grej.threshold,
        accepted_samples: completed_steps,
        existing_weights_unsafe: grej.existing_weights_unsafe,
    }
}

/// Role selection for [`TrainingConfig::run_pipeline_with_stop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PipelineRole {
    /// Partial Trainer hosting exactly one stage `k` (`0 <= k < S`, `S >= 2`).
    Partial(StageId),
    /// Full Trainer hosting `0..S` locally plus opt-in bounded frozen-CPU fallback serving.
    FullFallback,
}

/// Pipeline execution and memory bounds for Partial Trainers and Full Trainer fallback (ADR 008 §11).
#[derive(Clone, Debug)]
pub struct PipelineOptions {
    /// Partial stage role or Full Trainer fallback role.
    pub role: PipelineRole,
    /// Optional verified run plan (required for direct `k > 0` and Partial Observer bootstrap).
    pub plan: Option<RunPlanV1>,
    /// Number of microbatches `M` dividing `batch` (`1..=batch`, default `1`).
    pub microbatches: u16,
    /// Maximum offered in-flight microbatches per window (`1..=8`, default `1`).
    pub max_inflight_microbatches: u16,
    /// Maximum simultaneously held activation leases (`1..=8`, default `2`).
    pub max_active_leases: u16,
    /// Maximum simultaneous activation lease bytes (`64 KiB..=8 GiB`, default `256 MiB`).
    pub max_activation_bytes: u64,
    /// Whole-attempt timeout including reservation and decision (`100ms..=600s`, default `30s`).
    pub timeout: Duration,
    /// Per-item lease TTL (`100ms..=timeout`, default `timeout`).
    pub lease_ttl: Duration,
    /// CPU fallback replica memory cap (`64 KiB..=64 GiB`, default `4 GiB`; fallback only).
    pub fallback_replica_bytes: u64,
    /// When `true` (used by mixed `--local-roles`), keeps a Full Fallback trainer serving
    /// at 1 idle token/sec after its local steps finish until `stop` is cancelled (ADR 008 §11).
    pub idle_drain_until_stop: bool,
    /// Assigned local worker ordinal for `device = auto` resolution (P2-7).
    pub worker_index: usize,
    /// Optional supervisor acknowledgement gate bounding unacknowledged driver successes to `<= 2` (P0-10).
    #[doc(hidden)]
    pub attempt_gate: Option<Arc<tokio::sync::Semaphore>>,
    /// Optional mixed-supervisor start barrier releasing producers once all peers have started.
    #[doc(hidden)]
    pub start_gate: Option<Arc<tokio::sync::Notify>>,
    /// Minimum remote peers (Normal or Observer) required on the hosted stage after `start_gate`
    /// before starting step 1 in mixed local runs (0 = disabled).
    #[doc(hidden)]
    pub min_stage_peers: usize,
}

impl PipelineOptions {
    /// Default options for `role`.
    pub fn for_role(role: PipelineRole) -> Self {
        Self {
            role,
            plan: None,
            microbatches: 1,
            max_inflight_microbatches: 1,
            max_active_leases: 2,
            max_activation_bytes: DEFAULT_PIPELINE_ACTIVATION_BYTES,
            timeout: DEFAULT_PIPELINE_TIMEOUT,
            lease_ttl: DEFAULT_PIPELINE_TIMEOUT,
            fallback_replica_bytes: DEFAULT_FALLBACK_REPLICA_BYTES,
            idle_drain_until_stop: false,
            worker_index: 0,
            attempt_gate: None,
            start_gate: None,
            min_stage_peers: 0,
        }
    }

    /// Validates that a required contiguous fallback interval `[first, end)` fits in both
    /// `fallback_replica_bytes` and `max_activation_bytes` (P1-5/9).
    pub fn validate_fallback_interval<M: ModelSpec>(
        &self,
        training: &TrainingConfig,
        model: &M,
        first: StageId,
        end: StageId,
    ) -> Result<()> {
        let pipeline = model.pipeline(&training.split)?;
        let s = pipeline.stage_count();
        ensure!(
            first < end && end <= s,
            "invalid fallback interval [{first}, {end}) for S={s}"
        );
        let batch_u16 = u16::try_from(training.batch)?;
        let context_u32 = u32::try_from(training.context)?;
        let rows = batch_u16 / self.microbatches;
        let mut total_params = 0u64;
        for k in first..end {
            let desc = pipeline.stage(k)?;
            for p in &desc.parameters {
                let elems: u64 = p
                    .shape
                    .iter()
                    .try_fold(1u64, |acc, &d| {
                        u64::try_from(d).ok().and_then(|u| acc.checked_mul(u))
                    })
                    .context("stage parameter element overflow")?;
                total_params = total_params
                    .checked_add(elems)
                    .context("fallback interval param overflow")?;
            }
        }
        let min_replica = total_params
            .checked_mul(8)
            .and_then(|v| v.checked_add(256 * 1024))
            .context("fallback replica requirement overflow")?;
        ensure!(
            min_replica <= self.fallback_replica_bytes,
            "fallback_replica_bytes ({}) cannot fit required contiguous fallback interval [{first}, {end}) CPU replica ({min_replica} B)",
            self.fallback_replica_bytes
        );
        let bounds = vec![None; usize::from(end - first)];
        let min_slot = slot_activation_bytes(&pipeline, first, end, rows, context_u32, &bounds)?;
        ensure!(
            min_slot <= self.max_activation_bytes,
            "pipeline_max_activation_bytes ({}) cannot fit required contiguous fallback interval [{first}, {end}) activation slot ({min_slot} B)",
            self.max_activation_bytes
        );
        Ok(())
    }

    /// Validates all pipeline configuration bounds AND proves descriptor-level feasibility
    /// against `training` and `model` (P1-5).
    pub fn validate<M: ModelSpec>(&self, training: &TrainingConfig, model: &M) -> Result<()> {
        let pipeline = model.pipeline(&training.split)?;
        let s = pipeline.stage_count();
        ensure!(
            s >= 2,
            "pipeline Partial/Fallback roles require at least 2 stages (got {s})"
        );
        ensure!(
            !matches!(training.participation, Participation::Solo),
            "pipeline Partial/Fallback roles require networked participation (Create or Join)"
        );
        ensure!(
            training.batch >= 1 && training.batch <= usize::from(MAX_PIPELINE_BATCH),
            "pipeline batch {} must be 1..={MAX_PIPELINE_BATCH}",
            training.batch
        );
        let batch_u16 = u16::try_from(training.batch)?;
        let context_u32 = u32::try_from(training.context)?;
        ensure!(
            self.microbatches >= 1
                && self.microbatches <= batch_u16
                && batch_u16 % self.microbatches == 0,
            "pipeline_microbatches {} must divide batch {batch_u16}",
            self.microbatches
        );
        ensure!(
            (1..=MAX_WINDOW).contains(&self.max_inflight_microbatches),
            "pipeline_max_inflight {} must be 1..={MAX_WINDOW}",
            self.max_inflight_microbatches
        );
        ensure!(
            (1..=MAX_WINDOW).contains(&self.max_active_leases),
            "pipeline_max_leases {} must be 1..={MAX_WINDOW}",
            self.max_active_leases
        );
        ensure!(
            self.max_inflight_microbatches <= self.max_active_leases,
            "pipeline_max_inflight ({}) cannot exceed pipeline_max_leases ({})",
            self.max_inflight_microbatches,
            self.max_active_leases
        );
        ensure!(
            (MIN_ACTIVATION_BYTES..=MAX_ACTIVATION_BYTES).contains(&self.max_activation_bytes),
            "pipeline_max_activation_bytes {} out of range {MIN_ACTIVATION_BYTES}..={MAX_ACTIVATION_BYTES}",
            self.max_activation_bytes
        );
        let _ = usize::try_from(self.max_activation_bytes)
            .context("pipeline_max_activation_bytes exceeds platform usize")?;
        ensure!(
            (Duration::from_millis(100)..=Duration::from_secs(600)).contains(&self.timeout),
            "pipeline_timeout_ms must be 100..=600000"
        );
        ensure!(
            self.lease_ttl >= Duration::from_millis(100) && self.lease_ttl <= self.timeout,
            "pipeline_lease_ttl_ms must be 100..=pipeline_timeout_ms"
        );
        ensure!(
            (MIN_ACTIVATION_BYTES..=MAX_FALLBACK_REPLICA_BYTES)
                .contains(&self.fallback_replica_bytes),
            "fallback_replica_bytes out of bounds"
        );
        let _ = usize::try_from(self.fallback_replica_bytes)
            .context("fallback_replica_bytes exceeds platform usize")?;

        let rows = batch_u16 / self.microbatches;
        match self.role {
            PipelineRole::Partial(k) => {
                ensure!(k < s, "partial stage {k} out of range 0..{s}");
                if k > 0 {
                    ensure!(
                        self.plan.is_some(),
                        "downstream partial stage {k} requires a verified --run-plan"
                    );
                }
                // P1-5: Prove a single activation slot fits in max_activation_bytes at startup!
                let min_slot =
                    slot_activation_bytes(&pipeline, k, k + 1, rows, context_u32, &[None])?;
                ensure!(
                    min_slot <= self.max_activation_bytes,
                    "pipeline_max_activation_bytes ({}) cannot fit one stage-{k} activation slot ({min_slot} B)",
                    self.max_activation_bytes
                );
            }
            PipelineRole::FullFallback => {
                // P1-5/9: Explicitly probe CPU tensor execution before advertising CPU fallback
                // (even when the primary Full Trainer runs on MPS/CUDA), and verify every
                // single-stage gap `[k, k+1)` fits in `fallback_replica_bytes` and
                // `max_activation_bytes` while retaining runtime `TooLarge` for optional wider
                // multi-stage fallback intervals!
                let _cpu_probe = tch::Tensor::f_zeros([1], (tch::Kind::Float, tch::Device::Cpu))
                    .context("CPU fallback execution probe failed")?;
                for k in 0..s {
                    let desc = pipeline.stage(k)?;
                    let mut stage_params = 0u64;
                    for p in &desc.parameters {
                        let elems: u64 = p
                            .shape
                            .iter()
                            .try_fold(1u64, |acc, &d| {
                                u64::try_from(d).ok().and_then(|u| acc.checked_mul(u))
                            })
                            .context("stage parameter element overflow")?;
                        stage_params = stage_params
                            .checked_add(elems)
                            .context("stage param overflow")?;
                    }
                    let min_replica = stage_params
                        .checked_mul(8)
                        .and_then(|v| v.checked_add(256 * 1024))
                        .context("fallback replica requirement overflow")?;
                    ensure!(
                        min_replica <= self.fallback_replica_bytes,
                        "fallback_replica_bytes ({}) cannot fit stage-{k} CPU replica ({min_replica} B)",
                        self.fallback_replica_bytes
                    );
                    let min_slot =
                        slot_activation_bytes(&pipeline, k, k + 1, rows, context_u32, &[None])?;
                    ensure!(
                        min_slot <= self.max_activation_bytes,
                        "pipeline_max_activation_bytes ({}) cannot fit one stage-{k} fallback activation slot ({min_slot} B)",
                        self.max_activation_bytes
                    );
                }
            }
        }
        Ok(())
    }
}

/// Coalescing latest-value `pipeline/<local>` publisher (10s heartbeat + bounded startup retry +
/// checked sequence + 2s tombstone shutdown — P2-5).
pub(crate) struct PipelinePublisher {
    stop: CancellationToken,
    task: Option<tokio::task::JoinHandle<Result<()>>>,
}

impl PipelinePublisher {
    /// Spawns a background publisher with bounded startup retries and awaits initial acknowledgement.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn start(
        transport: Transport,
        identity: &RunIdentity,
        role: ContactRole,
        fallback: bool,
        epoch: u64,
        max_window: u16,
        max_activation_bytes: u64,
    ) -> Result<Self> {
        ensure!(epoch > 0, "pipeline publisher epoch must be positive");
        let addr_bytes = EndpointTicket::new(transport.address())
            .to_string()
            .into_bytes();
        let serves = matches!(
            (role, fallback),
            (ContactRole::Partial(_), false) | (ContactRole::Full, true)
        );
        let prior_live_seq = transport
            .pipeline_fact(transport.peer_id())
            .map_or(0, |f| f.record.sequence);
        let initial_seq = transport
            .startup_service_floors()
            .pipeline_seq
            .max(prior_live_seq)
            .checked_add(1)
            .context("pipeline sequence overflow")?;
        let mut template = PipelineRecordV1 {
            version: 1,
            peer: transport.peer_id(),
            incarnation: transport.incarnation(),
            epoch,
            sequence: initial_seq,
            run_id: identity.plan.run_id,
            pipeline_digest: identity.plan.pipeline_digest,
            stage_count: identity.pipeline.stage_count(),
            limits: identity.plan.limits,
            role,
            online: true,
            fallback,
            max_window: if serves {
                max_window.clamp(1, MAX_PIPELINE_WINDOW)
            } else {
                0
            },
            max_activation_bytes: if serves { max_activation_bytes } else { 0 },
            address: addr_bytes,
        };
        // Bounded startup retry (up to 3 tries) before surfacing initial publish failure (P2-5).
        let mut initial_err = None;
        for attempt in 0..3u32 {
            if attempt > 0 {
                tokio::time::sleep(Duration::from_millis(150 * u64::from(attempt))).await;
                template.address = EndpointTicket::new(transport.address())
                    .to_string()
                    .into_bytes();
            }
            match transport.publish_pipeline(template.clone()).await {
                Ok(_) => {
                    initial_err = None;
                    break;
                }
                Err(e) => initial_err = Some(e),
            }
        }
        if let Some(err) = initial_err {
            return Err(err.context("initial pipeline/<local> publication failed"));
        }

        let stop = CancellationToken::new();
        let stop_t = stop.clone();
        let t_bg = transport.clone();
        let base_t = template.clone();
        let task = tokio::spawn(async move {
            // Continue strictly monotonically from the initial published sequence (P0-11)!
            let mut seq = base_t.sequence;
            let mut last_addr = base_t.address.clone();
            let mut retry_delay = Duration::from_millis(250);
            let mut next_heartbeat = tokio::time::Instant::now() + Duration::from_secs(10);
            let mut addr_poll = tokio::time::interval(Duration::from_secs(2));
            addr_poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                let publish_now = tokio::select! {
                    biased;
                    _ = stop_t.cancelled() => break,
                    _ = tokio::time::sleep_until(next_heartbeat) => true,
                    _ = addr_poll.tick() => {
                        let cur_addr = EndpointTicket::new(t_bg.address()).to_string().into_bytes();
                        cur_addr != last_addr
                    }
                };
                if !publish_now {
                    continue;
                }
                let Some(next_seq) = seq.checked_add(1) else {
                    bail!("pipeline record sequence overflow");
                };
                seq = next_seq;
                let mut row = base_t.clone();
                row.sequence = seq;
                row.address = EndpointTicket::new(t_bg.address()).to_string().into_bytes();
                let res = tokio::select! {
                    biased;
                    _ = stop_t.cancelled() => break,
                    r = t_bg.publish_pipeline(row.clone()) => r,
                };
                match res {
                    Ok(_) => {
                        last_addr = row.address;
                        retry_delay = Duration::from_millis(250);
                        next_heartbeat = tokio::time::Instant::now() + Duration::from_secs(10);
                    }
                    Err(_) => {
                        next_heartbeat = tokio::time::Instant::now() + retry_delay;
                        retry_delay = (retry_delay * 2).min(Duration::from_secs(5));
                    }
                }
            }
            // Final offline tombstone bounded strictly to 2s local acknowledgement grace (ADR 008 §10).
            let mut off = base_t;
            off.online = false;
            off.fallback = false;
            off.max_window = 0;
            off.max_activation_bytes = 0;
            off.address.clear();
            off.sequence = seq.checked_add(1).context("tombstone sequence overflow")?;
            timeout(Duration::from_secs(2), t_bg.publish_pipeline(off))
                .await
                .context("timed out publishing offline pipeline/<local> withdrawal")?
                .context("publishing offline pipeline/<local> withdrawal failed")?;
            Ok(())
        });

        Ok(Self {
            stop,
            task: Some(task),
        })
    }

    /// Stops heartbeats immediately and publishes the final offline tombstone (up to 2s grace),
    /// returning any publication or task error (ADR 010, P0-17).
    pub(crate) async fn close_checked(mut self) -> Result<()> {
        self.stop.cancel();
        if let Some(task) = self.task.take() {
            task.await
                .context("pipeline publisher task panicked during shutdown")??;
        }
        Ok(())
    }

    /// Stops heartbeats immediately and publishes the final offline tombstone (up to 2s grace).
    pub(crate) async fn close(self) {
        let _ = self.close_checked().await;
    }
}

impl Drop for PipelinePublisher {
    fn drop(&mut self) {
        // Never leave a detached heartbeat task holding a strong `Transport` reference on early `?`!
        self.stop.cancel();
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

impl TrainingConfig {
    /// Runs a Partial Trainer (`PipelineRole::Partial(k)`) or a Full Trainer with opt-in
    /// frozen-CPU fallback serving (`PipelineRole::FullFallback`) until target steps complete
    /// or `stop` is cancelled (ADR 008 §11).
    pub async fn run_pipeline_with_stop<M: ModelSpec>(
        self,
        model: M,
        train: TrainOptions,
        pipeline: PipelineOptions,
        stop: CancellationToken,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.run_pipeline_with_safety(
            model,
            train,
            pipeline,
            TrainingSafetyOptions::default(),
            stop,
            report,
        )
        .await
    }

    /// Runs a Partial Trainer (`PipelineRole::Partial(k)`) or a Full Trainer with opt-in
    /// frozen-CPU fallback serving and companion [`TrainingSafetyOptions`] (`agora/pipeline/2`
    /// pre-commit guard, quarantine, and recovery; ADR 011).
    pub async fn run_pipeline_with_safety<M: ModelSpec>(
        self,
        model: M,
        train: TrainOptions,
        pipeline: PipelineOptions,
        safety: TrainingSafetyOptions,
        stop: CancellationToken,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.validate(&model)?;
        pipeline.validate(&self, &model)?;
        let stage_count = model.pipeline(&self.split)?.stage_count();
        safety.validate(&self.participation, stage_count)?;
        if let Some(boot) = &train.bootstrap_from_observer {
            ensure!(
                matches!(self.participation, Participation::Join(_)),
                "bootstrap_from_observer requires direct Join participation"
            );
            // P1-3: Library-level enforcement that every Partial Observer bootstrap requires a verified plan.
            if matches!(pipeline.role, PipelineRole::Partial(_)) {
                ensure!(
                    pipeline.plan.is_some(),
                    "partial bootstrap_from_observer requires a verified RunPlanV1"
                );
            }
            let p = model.pipeline(&self.split)?;
            boot.validate(p.stage_count())?;
            ensure!(
                self.weights.is_none(),
                "cannot combine --weights with bootstrap_from_observer"
            );
        }
        if train.write_run_plan.is_some() {
            ensure!(
                pipeline.plan.is_none(),
                "cannot combine --write-run-plan with --run-plan"
            );
        }

        match pipeline.role {
            PipelineRole::Partial(stage_id) => {
                run_partial(self, model, train, pipeline, safety, stage_id, stop, report).await
            }
            PipelineRole::FullFallback => {
                run_full_fallback(self, model, train, pipeline, safety, stop, report).await
            }
        }
    }
}

async fn bind_transport(config: &TrainingConfig) -> Result<Transport> {
    let relay = config
        .relay
        .as_deref()
        .map(str::parse::<crate::net::RelayUrl>)
        .transpose()
        .context("invalid relay URL")?;
    let opts = TransportOptions {
        internet: config.internet,
        relay,
        serve_relay: config.serve_relay,
        sentinel: config.sentinel,
        bandwidth_mbps: config.bandwidth_mbps,
    };
    match &config.participation {
        Participation::Solo => anyhow::bail!("pipeline role cannot run Solo"),
        Participation::Create(_) => Transport::create_with_options(opts).await,
        Participation::Join(invite) => Transport::join_with_options(invite.clone(), opts).await,
    }
}

fn emit_attempt_terminal(
    report: &impl Fn(Progress),
    peer: crate::net::protocol::PeerId,
    rep: &AttemptReport,
    is_fallback: bool,
) {
    report(Progress::PipelineAttemptTerminal {
        driver: rep.attempt.driver,
        attempt_seq: rep.attempt.seq,
        peer,
        interval: rep.interval,
        incoming_edge: rep.incoming_edge,
        outgoing_edge: rep.outgoing_edge,
        incoming_decision: rep.incoming_decision,
        outgoing_decision: rep.outgoing_decision,
        credit_tokens: rep.credit_tokens,
        local_updated: rep.local_updated,
        applied_delivered: rep.applied_delivered,
        is_fallback,
        commit_unknown: rep.commit_unknown,
    });
}

#[allow(clippy::too_many_arguments)]
async fn run_partial<M: ModelSpec>(
    config: TrainingConfig,
    model: M,
    train: TrainOptions,
    opts: PipelineOptions,
    safety: TrainingSafetyOptions,
    stage_id: StageId,
    stop: CancellationToken,
    report: impl Fn(Progress),
) -> Result<()> {
    let guarded = safety.is_guarded();
    let limits = RoundLimits::new(config.timeout)?;
    let target_steps = config.leave_at.unwrap_or(config.steps);
    let writer_grace = opts
        .timeout
        .min(Duration::from_millis(limits.round_ms / 2).max(Duration::from_millis(500)));
    // P0-7: Enforce exact authoritative successful-step cap inside owner admission!
    let worker_limits = WorkerLimits {
        max_active_leases: opts.max_active_leases,
        max_activation_bytes: opts.max_activation_bytes,
        max_inflight_microbatches: opts.max_inflight_microbatches,
        lease_ttl: opts.lease_ttl,
        writer_grace,
        max_committed_steps: Some(target_steps as u64),
    };
    let pristine_bootstrap = train.bootstrap_from_observer.is_some();
    let start_cfg = PartialStartConfig {
        training: config.clone(),
        stage_id,
        plan: opts.plan.clone(),
        pristine_bootstrap,
        worker_limits,
        safety: safety.clone(),
    };

    let vocab_size = model.metadata()?.tokens.vocab_size;
    let (owner, mut prepared, owner_thread) =
        ModelOwner::start_partial(model, start_cfg, opts.worker_index).await?;
    let mut terminal_rx = prepared.terminal_rx;
    let mut health_rx = owner.shared().health_watch();
    let identity = prepared.identity.clone();
    let stage_count = identity.pipeline.stage_count();
    let is_driver = stage_id == 0;
    let is_last = stage_id + 1 == stage_count;

    let transport = match bind_transport(&config).await {
        Ok(t) => t,
        Err(err) => {
            drop(owner);
            let _ = tokio::task::spawn_blocking(move || owner_thread.join()).await;
            return Err(err);
        }
    };
    let peer_id = transport.peer_id();
    let peer_hex: String = peer_id.iter().map(|b| format!("{b:02x}")).collect();

    if let Some(plan_path) = &train.write_run_plan
        && let Err(err) = write_run_plan_atomic(&identity.plan, plan_path)
    {
        drop(owner);
        let _ = transport.wait_closed().await;
        let _ = tokio::task::spawn_blocking(move || owner_thread.join()).await;
        return Err(err);
    }

    let mut installed_stamp = prepared.stamp;
    let mut installed_owner_ver = prepared.owner_version;
    let mut installed_params = prepared.parameters;

    // Optional single-stage Observer bootstrap BEFORE joining stage-k gossip or serving!
    if let Some(boot_cfg) = &train.bootstrap_from_observer {
        let baseline_rounds = vec![0u64; usize::from(stage_count)];
        let outcome = run_stage_startup_bootstrap(
            &transport,
            &owner.shared(),
            &identity,
            stage_id,
            boot_cfg,
            installed_owner_ver,
            &baseline_rounds,
            &stop,
        )
        .await;
        match outcome {
            Ok(out) => {
                installed_stamp = out.stage;
                installed_owner_ver = out.owner_version;
                installed_params = out.parameters;
                report(Progress::StageBootstrapped {
                    source: out.source,
                    snapshot_id: out.snapshot_id,
                    stage_id,
                    stage_round: out.stage.stage_round,
                    param_version: out.stage.param_version,
                    owner_version: out.owner_version,
                });
            }
            Err(err) => {
                drop(owner);
                let _ = transport.wait_closed().await;
                let _ = tokio::task::spawn_blocking(move || owner_thread.join()).await;
                return Err(err);
            }
        }
    }

    // Join ONLY our hosted stage `stage_id` for SPARTA averaging and await readiness (P1-4)!
    let startup_deadline = tokio::time::Instant::now() + config.startup_timeout;
    let mut initial = LocalProgress::trainer(config.bandwidth_mbps);
    initial.stage_round = installed_stamp.stage_round;
    initial.closed_round = installed_stamp.stage_round;
    let mut session = Some(
        match transport
            .join_stage(identity.plan.run_id, stage_id, initial)
            .await
        {
            Ok(s) => Arc::new(s),
            Err(err) => {
                drop(owner);
                let _ = transport.wait_closed().await;
                let _ = tokio::task::spawn_blocking(move || owner_thread.join()).await;
                return Err(err);
            }
        },
    );
    let ready_rem = startup_deadline.saturating_duration_since(tokio::time::Instant::now());
    if let Err(err) = session.as_ref().unwrap().wait_ready(ready_rem).await {
        if let Some(s) = session.take()
            && let Ok(stage) = Arc::try_unwrap(s)
        {
            let _ = stage.close().await;
        }
        drop(owner);
        let _ = transport.wait_closed().await;
        let _ = tokio::task::spawn_blocking(move || owner_thread.join()).await;
        return Err(err);
    }

    let binding = StageBinding {
        run: identity.plan.run_id,
        stage: stage_id,
        layout: identity.layouts[usize::from(stage_id)],
    };
    let codec = WireCodec::ExpSplitZstd(config.wire_precision);
    let (coord_init, mut stage_changes) = match MultiStageCoordinator::new(
        vec![(session.as_ref().unwrap().clone(), binding)],
        owner.shared(),
        codec,
        limits,
    ) {
        Ok(pair) => pair,
        Err(err) => {
            if let Some(s) = session.take()
                && let Ok(stage) = Arc::try_unwrap(s)
            {
                let _ = stage.close().await;
            }
            drop(owner);
            let _ = transport.wait_closed().await;
            let _ = tokio::task::spawn_blocking(move || owner_thread.join()).await;
            return Err(err);
        }
    };
    let mut coordinator: Option<MultiStageCoordinator> = Some(coord_init);

    // P1-32: Register pipeline bandwidth with the shared pacer for BOTH drivers and workers!
    let _driver_rate_guard = if is_driver {
        Some(transport.register_pipeline_bandwidth())
    } else {
        None
    };

    let sentinel = PipelineSentinel::new(config.sentinel, peer_id)?;
    let shared_state = Arc::new(Mutex::new(PipelineSharedState::new(sentinel)));
    let owner_port = LiveOwnerPort::Partial {
        owner: owner.clone(),
        stage_id,
        is_last,
    };
    let (worker_report_tx, mut worker_report_rx) = mpsc::unbounded_channel::<AttemptReport>();
    let mut service = None;
    let mut publisher: Option<PipelinePublisher> = None;
    let mut feeder: Option<PartialFeeder> = None;
    let mut qstate: Option<QuarantineFilterState> = None;
    let mut qwatch = transport.quarantine_watch();
    let mut corpus_index: Option<crate::data::CorpusIndex> = None;
    let mut last_observed_nonempty = 0u64;
    let mut pipe_cfg_opt: Option<PipelineConfig> = None;

    let tokens_per_step = (config.batch as u64) * (config.context as u64);
    let sparta_threshold = tokens_per_step * (config.sync_every as u64);

    let pipe_net = transport.pipeline_net();
    let mut route_watch = transport.route_watch();
    let start_wall = Instant::now();
    let no_progress_budget = config.startup_timeout.max(opts.timeout * 2);
    let mut no_progress_deadline = tokio::time::Instant::now() + no_progress_budget;
    let mut next_attempt_seq = 1u64;
    let mut pending_batch: Option<(Arc<HostBatch>, Option<Arc<DocumentFilter>>)> = None;
    let mut driver_holds_permit = false;
    let mut completed_steps = 0usize;
    let mut authoritative_commits = 0u64;
    let mut reported_commits = 0u64;
    let mut final_report_wait_until: Option<tokio::time::Instant> = None;
    let mut total_attempts = 0u64;
    let mut prepared_attempts = 0u64;
    let mut unknown_decisions = 0u64;
    let mut aborts = 0u64;
    let mut forward_bytes = 0u64;
    let mut backward_bytes = 0u64;
    let mut last_window = opts.max_inflight_microbatches;
    let mut loss_sum = 0.0f64;
    let mut loss_count = 0u64;
    let mut retry_after = tokio::time::Instant::now();
    let mut stage_changes_open = true;
    let mut reconciled_owner_aborts: HashSet<(crate::net::protocol::PeerId, u64)> = HashSet::new();
    let mut reconciled_reports: HashSet<(crate::net::protocol::PeerId, u64)> = HashSet::new();
    let driver_attempt_stop = stop.child_token();

    let mut active_driver_task: Option<
        tokio::task::JoinHandle<std::result::Result<AttemptReport, DriveAttemptError>>,
    > = None;
    let mut active_driver_cancel: Option<CancellationToken> = None;

    let run_res: Result<()> = async {
        owner
            .shared()
            .set_controls(coordinator.as_ref().unwrap().controls())
            .await?;

        let service_epoch = transport.next_pipeline_service_epoch()?;
        let pipe_cfg = PipelineConfig::new(
            identity.plan.run_id,
            identity.pipeline.clone(),
            limits,
            u16::try_from(config.batch)?,
            u32::try_from(config.context)?,
            vocab_size,
            ContactRole::Partial(stage_id),
            service_epoch,
            opts.max_inflight_microbatches,
            opts.max_activation_bytes,
            opts.timeout,
        )?
        .with_stage_generation(session.as_ref().unwrap().generation())
        .with_guarded(guarded);
        if !is_driver {
            service = Some(transport.register_pipeline_service(
                pipe_cfg.clone(),
                owner_port.clone(),
                shared_state.clone(),
                Some(worker_report_tx.clone()),
                &stop,
            )?);
        }
        publisher = Some(
            PipelinePublisher::start(
                transport.clone(),
                &identity,
                ContactRole::Partial(stage_id),
                false,
                service_epoch,
                opts.max_inflight_microbatches,
                opts.max_activation_bytes,
            )
            .await?,
        );
        pipe_cfg_opt = Some(pipe_cfg);

        if let Participation::Create(peers) = config.participation {
            report(Progress::Invite {
                ticket: session.as_ref().unwrap().invite(),
                peers,
            });
        }

        report(Progress::PartialStarted {
            role: if is_driver {
                "partial-driver".into()
            } else {
                "partial-worker".into()
            },
            peer: peer_id,
            run: identity.plan.run_id,
            pipeline_digest: identity.plan.pipeline_digest,
            stages: stage_count,
            stage_id,
            layout: identity.layouts[usize::from(stage_id)],
            device: format!("{:?}", prepared.device),
            parameters: installed_params,
            owner_version: installed_owner_ver,
            stage_stamp: installed_stamp,
            live_stage_normals: session.as_ref().unwrap().remotes().ids.len() + 1,
            max_active_leases: opts.max_active_leases,
            max_activation_bytes: opts.max_activation_bytes,
            documents: prepared.corpus.as_ref().map(|c| c.documents()),
            timings: prepared.timings,
        });

        // Optional Corpus feeder for stage-0 driver only (inside guarded scope so teardown always runs!).
        let seed = u64::from_le_bytes(peer_id[..8].try_into().unwrap());
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(2)
            .clamp(1, 4);
        feeder = match prepared.corpus.take() {
            Some(corpus) => {
                let idx = corpus.index().clone();
                let cid = idx.corpus_id();
                if guarded {
                    qstate = Some(QuarantineFilterState::new(&idx, safety.quarantine.clone()));
                    corpus_index = Some(idx);
                    Some(PartialFeeder::Guarded(
                        corpus
                            .stream_filtered(
                                seed,
                                config.batch,
                                config.context,
                                workers,
                                Arc::new(DocumentFilter::empty(cid)),
                            )?
                            .feed_guarded()?,
                    ))
                } else {
                    Some(PartialFeeder::Unguarded(
                        corpus
                            .stream(seed, config.batch, config.context, workers)?
                            .feed()?,
                    ))
                }
            }
            None => None,
        };
        if let Some(gate) = opts.start_gate.as_ref() {
            tokio::select! {
                biased;
                _ = stop.cancelled() => return Ok(()),
                _ = gate.notified() => {}
            }
            if opts.min_stage_peers > 0 {
                let peer_dl = tokio::time::Instant::now() + config.startup_timeout;
                let sess_ref = session.as_ref().unwrap();
                let mut watch = sess_ref.subscribe_changes();
                let res = tokio::time::timeout_at(peer_dl, async {
                    loop {
                        watch.mark_unchanged();
                        ensure!(!stop.is_cancelled(), "mixed stage discovery cancelled");
                        ensure!(
                            sess_ref.health() != StageHealth::Failed,
                            "stage {stage_id} discovery failed terminally during mixed startup"
                        );
                        let rem = sess_ref.remotes();
                        if rem.ids.len() + rem.observers.len() >= opts.min_stage_peers {
                            return Ok(());
                        }
                        tokio::select! {
                            biased;
                            _ = stop.cancelled() => bail!("mixed stage discovery cancelled"),
                            r = watch.changed() => {
                                r.map_err(|_| anyhow::anyhow!("stage {stage_id} watch closed"))?;
                            }
                        }
                    }
                })
                .await;
                match res {
                    Ok(inner) => inner?,
                    Err(_) => bail!(
                        "stage {stage_id} timed out waiting for {} mixed peer(s)",
                        opts.min_stage_peers
                    ),
                }
            }
        }
        no_progress_deadline = tokio::time::Instant::now() + no_progress_budget;
        let recovery_cfg = safety.effective_recovery();
        // P0-06: Only inherit unqualified startup peer trust (never a single-image snapshot_id pin!).
        let inherited_obs_peer = train
            .bootstrap_from_observer
            .as_ref()
            .filter(|b| b.snapshot_id.is_none())
            .map(|b| b.peer);
        let mut queued_recovery: Option<(RecoveryAction, SpikeReason, u64)> = None;
        let mut handled_recovery_gen: u64 = 0;
        let mut driver_recovery_rx = owner.shared().recovery_watch();
        driver_recovery_rx.borrow_and_update();

        loop {
            owner.shared().check_health()?;
            coordinator.as_ref().unwrap().check_terminal_health()?;
            coordinator
                .as_mut()
                .unwrap()
                .launch_due(sparta_threshold, false)?;

            // Reconcile any buffered authoritative owner terminal events (P0-6, P0-8) and
            // detect guarded Tier 2 / Tier 3 / FailClosed escalations (ADR 011 §9).
            let mut pending_recovery: Option<(RecoveryAction, SpikeReason, u64)> =
                queued_recovery.take();
            while let Ok(ev) = terminal_rx.try_recv() {
                match ev {
                    OwnerTerminalEvent::Committed {
                        committed_steps, ..
                    } => {
                        authoritative_commits = authoritative_commits.max(committed_steps);
                        completed_steps = completed_steps.max(committed_steps as usize);
                    }
                    OwnerTerminalEvent::Aborted { attempt, .. } => {
                        if !is_driver
                            && reconciled_owner_aborts.insert((attempt.driver, attempt.seq))
                            && !reconciled_reports.contains(&(attempt.driver, attempt.seq))
                        {
                            total_attempts += 1;
                            aborts += 1;
                        }
                    }
                    OwnerTerminalEvent::Poisoned { reason } => {
                        bail!("fatal owner poison: {reason}");
                    }
                    OwnerTerminalEvent::RecoveryNeeded {
                        action,
                        reason,
                        recovery_generation,
                    } => {
                        // P0-10: Ignore stale/duplicate Tier 3 notices from an already-handled
                        // recovery generation so parked applies never double-charge after heal!
                        if matches!(action, RecoveryAction::EnterHealMode)
                            && recovery_generation > 0
                            && recovery_generation <= handled_recovery_gen
                        {
                            continue;
                        }
                        pending_recovery = Some((action, reason, recovery_generation));
                    }
                }
            }

            if let Some((mut action, reason, event_rec_gen)) = pending_recovery {
                if matches!(action, RecoveryAction::EnterHealMode)
                    && event_rec_gen > 0
                    && event_rec_gen <= handled_recovery_gen
                {
                    continue;
                }
                // Handle Tier 2 reset -> optional Tier 3 escalation -> or direct Tier 3 / FailClosed.
                if matches!(action, RecoveryAction::ResetOptimizer) {
                    report(Progress::RecoveryStarted {
                        peer: Some(peer_id),
                        tier: 2,
                        recovery_generation: 0,
                        reason: super::safety::spike_reason_code(reason),
                        recoveries_used: 0,
                        max_recoveries: recovery_cfg.max_recoveries,
                    });
                    match owner.reset_optimizer().await? {
                        ResetOptimizerOutcome::Reset {
                            optimizer_generation,
                            effective_lr,
                            ..
                        } => {
                            let st = owner.shared().barrier_scoped().await?;
                            let ov = match st {
                                HostedStamp::One { owner_version, .. } => owner_version,
                                HostedStamp::Full(im) => im.owner_version,
                            };
                            report(Progress::RecoveryCompleted {
                                peer: Some(peer_id),
                                recovery_generation: 0,
                                source: RecoverySource::OptimizerReset,
                                owner_version: ov,
                                optimizer_generation,
                                effective_lr,
                            });
                            continue;
                        }
                        ResetOptimizerOutcome::EscalatedUnsafe {
                            action: next_action,
                            ..
                        } => {
                            action = next_action;
                        }
                    }
                }
                if matches!(action, RecoveryAction::FailClosed) {
                    let _ = owner.fail_recovery().await;
                    report(Progress::RecoveryFailed {
                        peer: Some(peer_id),
                        recovery_generation: 0,
                        recoveries_used: recovery_cfg.max_recoveries,
                        cause: RecoveryFailureCode::BudgetExhausted,
                    });
                    bail!(
                        "partial stage {stage_id} failed closed: recovery budget exhausted ({reason:?})"
                    );
                }
                if matches!(action, RecoveryAction::EnterHealMode) {
                    // P0-13: Cooperatively cancel and reconcile any in-flight driver attempt
                    // BEFORE entering Tier 3 so post-Commit success or uncertainty is NEVER
                    // discarded; if reconciliation still times out, abort + join + FAIL CLOSED
                    // instead of detaching the driver task!
                    if let Some(tok) = active_driver_cancel.take() {
                        tok.cancel();
                    }
                    if let Some(mut h) = active_driver_task.take() {
                        match timeout(opts.timeout + Duration::from_secs(5), &mut h).await {
                            Ok(Ok(Ok(rep))) => {
                                driver_holds_permit = false;
                                if rep.prepared_reached {
                                    prepared_attempts += 1;
                                }
                                if rep.local_updated {
                                    reported_commits += 1;
                                    completed_steps =
                                        authoritative_commits.max(reported_commits) as usize;
                                }
                                if rep.commit_unknown || !rep.applied_delivered {
                                    unknown_decisions += 1;
                                }
                                forward_bytes += rep.forward_bytes;
                                backward_bytes += rep.backward_bytes;
                                emit_attempt_terminal(&report, peer_id, &rep, false);
                            }
                            Ok(Ok(Err(DriveAttemptError::Uncertain { report: rep, .. }))) => {
                                driver_holds_permit = false;
                                unknown_decisions += 1;
                                if rep.prepared_reached {
                                    prepared_attempts += 1;
                                }
                                forward_bytes += rep.forward_bytes;
                                backward_bytes += rep.backward_bytes;
                                emit_attempt_terminal(&report, peer_id, &rep, false);
                            }
                            Ok(Ok(Err(DriveAttemptError::GuardRejected { report: grej }))) => {
                                if driver_holds_permit {
                                    if let Some(gate) = opts.attempt_gate.as_ref() {
                                        gate.add_permits(1);
                                    }
                                    driver_holds_permit = false;
                                }
                                let rejected_batch = pending_batch.take();
                                let violation =
                                    guard_rejection_to_violation(&grej, completed_steps);
                                let seq_id = next_attempt_seq.saturating_sub(1);
                                emit_step_rejected_events(
                                    &report,
                                    Some(peer_id),
                                    identity.plan.run_id,
                                    Some(grej.stage),
                                    seq_id,
                                    completed_steps as u64,
                                    &violation,
                                    grej.mean_loss,
                                    grej.global_grad_norm,
                                    grej.component_name.clone(),
                                    grej.consecutive_rejections,
                                    grej.recovery_tier,
                                    rejected_batch.as_ref().and_then(|(b, f)| {
                                        f.as_deref()
                                            .or_else(|| {
                                                qstate.as_ref().map(|qs| qs.current_filter().as_ref())
                                            })
                                            .map(|flt| (b.provenance(), flt))
                                    }),
                                );
                                if let (Some((b, _)), Some(qs), Some(cidx)) = (
                                    rejected_batch.as_ref(),
                                    qstate.as_mut(),
                                    corpus_index.as_ref(),
                                ) {
                                    let rej_health = if grej.local_healthy {
                                        super::recovery::WorkerHealth::Healthy
                                    } else {
                                        super::recovery::WorkerHealth::Stabilizing
                                    };
                                    if let Some(qev) = qs.on_rejected_batch(
                                        &violation,
                                        rej_health,
                                        grej.local_origin,
                                        seq_id,
                                        b.provenance(),
                                        last_observed_nonempty,
                                        cidx,
                                        Some(&transport),
                                    ) {
                                        report(qev);
                                    }
                                }
                                aborts += 1;
                            }
                            Ok(Ok(Err(DriveAttemptError::Aborted(_)))) => {
                                if driver_holds_permit {
                                    if let Some(gate) = opts.attempt_gate.as_ref() {
                                        gate.add_permits(1);
                                    }
                                    driver_holds_permit = false;
                                }
                                aborts += 1;
                            }
                            Err(_) => {
                                // P0-13: Never detach an unreconciled driver task! Abort, await
                                // termination, and fail closed so post-Commit uncertainty is never lost.
                                h.abort();
                                let _ = h.await;
                                driver_holds_permit = false;
                                unknown_decisions += 1;
                                let _ = owner.fail_recovery().await;
                                report(Progress::RecoveryFailed {
                                    peer: Some(peer_id),
                                    recovery_generation: event_rec_gen,
                                    recoveries_used: recovery_cfg.max_recoveries,
                                    cause: RecoveryFailureCode::DeadlineElapsed,
                                });
                                bail!(
                                    "partial driver failed to reconcile in-flight attempt before Tier 3 recovery"
                                );
                            }
                            Ok(Err(join_err)) => {
                                driver_holds_permit = false;
                                unknown_decisions += 1;
                                let _ = owner.fail_recovery().await;
                                bail!(
                                    "partial driver task panicked during Tier 3 reconciliation: {join_err}"
                                );
                            }
                        }
                    }
                    pending_batch = None;
                    // P0-08: Briefly drain active RPC handlers so any in-flight `GuardRejected`
                    // reply flushes cleanly to the upstream peer before closing the service!
                    if let Some(svc) = service.take() {
                        svc.drain_and_close(Duration::from_secs(1)).await;
                    }
                    if let Some(pub_h) = publisher.take() {
                        pub_h.close().await;
                    }
                    let discarded_credit = session
                        .as_ref()
                        .map_or(0, |s| s.control().progress().since_sync_tokens);
                    if let Some(mut old_coord) = coordinator.take() {
                        old_coord.abort_and_reap().await;
                        let old_sessions = old_coord.close().await;
                        session = None;
                        for s in old_sessions {
                            if let Ok(stage) = Arc::try_unwrap(s) {
                                let _ = stage.close().await;
                            }
                        }
                    }
                    let (rec_gen, old_ov, old_stamps) = owner.begin_recovery(reason).await?;
                    handled_recovery_gen = handled_recovery_gen.max(rec_gen);
                    // P0-05: Key baseline_rounds by exact global StageId!
                    let baseline_rounds: std::collections::BTreeMap<StageId, u64> = old_stamps
                        .iter()
                        .map(|s| (s.stage_id, s.stage_round))
                        .collect();
                    report(Progress::RecoveryStarted {
                        peer: Some(peer_id),
                        tier: 3,
                        recovery_generation: rec_gen,
                        reason: super::safety::spike_reason_code(reason),
                        recoveries_used: rec_gen.min(u64::from(u32::MAX)) as u32,
                        max_recoveries: recovery_cfg.max_recoveries,
                    });
                    let heal_res = run_clustered_tier3_healing(
                        &transport,
                        &identity,
                        RecoveryTarget::Partial {
                            owner: &owner,
                            stage_id,
                        },
                        old_ov,
                        rec_gen,
                        &baseline_rounds,
                        &recovery_cfg,
                        safety.recovery_observer.as_ref(),
                        inherited_obs_peer,
                        config.bandwidth_mbps,
                        config.wire_precision,
                        discarded_credit,
                        &stop,
                        &report,
                    )
                    .await;
                    let healed = match heal_res {
                        Ok(ok) => ok,
                        Err(err) => {
                            let _ = owner.fail_recovery().await;
                            report(Progress::RecoveryFailed {
                                peer: Some(peer_id),
                                recovery_generation: rec_gen,
                                recoveries_used: rec_gen.min(u64::from(u32::MAX)) as u32,
                                cause: err.code,
                            });
                            return Err(err.error);
                        }
                    };
                    // Rejoin normal stage-k SPARTA session, rebuild coordinator, re-register fresh
                    // pipeline service + publisher with incremented service_epoch (ADR 011 §9.11)!
                    let st_round = healed
                        .stamp
                        .stages
                        .iter()
                        .find(|s| s.stage_id == stage_id)
                        .map_or(0, |s| s.stage_round);
                    let mut init = LocalProgress::trainer(config.bandwidth_mbps);
                    init.stage_round = st_round;
                    init.closed_round = st_round;
                    let new_sess = Arc::new(
                        transport
                            .join_stage(identity.plan.run_id, stage_id, init)
                            .await?,
                    );
                    new_sess.wait_ready(config.startup_timeout).await?;
                    let (new_coord, new_changes) = MultiStageCoordinator::new(
                        vec![(new_sess.clone(), binding)],
                        owner.shared(),
                        codec,
                        limits,
                    )?;
                    owner.shared().set_controls(new_coord.controls()).await?;
                    let new_epoch = transport.next_pipeline_service_epoch()?;
                    let new_pipe_cfg = PipelineConfig::new(
                        identity.plan.run_id,
                        identity.pipeline.clone(),
                        limits,
                        u16::try_from(config.batch)?,
                        u32::try_from(config.context)?,
                        vocab_size,
                        ContactRole::Partial(stage_id),
                        new_epoch,
                        opts.max_inflight_microbatches,
                        opts.max_activation_bytes,
                        opts.timeout,
                    )?
                    .with_stage_generation(new_sess.generation())
                    .with_guarded(guarded);
                    if !is_driver {
                        service = Some(transport.register_pipeline_service(
                            new_pipe_cfg.clone(),
                            owner_port.clone(),
                            shared_state.clone(),
                            Some(worker_report_tx.clone()),
                            &stop,
                        )?);
                    }
                    publisher = Some(
                        PipelinePublisher::start(
                            transport.clone(),
                            &identity,
                            ContactRole::Partial(stage_id),
                            false,
                            new_epoch,
                            opts.max_inflight_microbatches,
                            opts.max_activation_bytes,
                        )
                        .await?,
                    );
                    pipe_cfg_opt = Some(new_pipe_cfg);
                    session = Some(new_sess);
                    coordinator = Some(new_coord);
                    stage_changes = new_changes;
                    stage_changes_open = true;
                    no_progress_deadline = tokio::time::Instant::now() + no_progress_budget;
                    // P1-10: Reopen owner publication fence ONLY after sessions, coordinator,
                    // controls, service, and publisher are completely live!
                    let final_lr = owner.finish_recovery(rec_gen).await?;
                    report(Progress::RecoveryCompleted {
                        peer: Some(peer_id),
                        recovery_generation: rec_gen,
                        source: healed.source,
                        owner_version: healed.stamp.owner_version,
                        optimizer_generation: healed.optimizer_generation,
                        effective_lr: final_lr,
                    });
                    continue;
                }
            }

            if stop.is_cancelled() {
                break;
            }
            if completed_steps >= target_steps {
                if is_driver {
                    if active_driver_task.is_none() {
                        break;
                    }
                } else if reported_commits >= target_steps as u64 {
                    break;
                } else {
                    let until = *final_report_wait_until
                        .get_or_insert_with(|| tokio::time::Instant::now() + Duration::from_secs(5));
                    if tokio::time::Instant::now() >= until {
                        break;
                    }
                }
            }

            // Stage-0 driver: launch next attempt when idle, batch ready, supervisor ack gate
            // allows (<= 2 unacknowledged attempts, P0-10), and pacing allows.
            if is_driver
                && completed_steps < target_steps
                && active_driver_task.is_none()
                && let Some((batch_arc, _)) = pending_batch.as_ref()
                && tokio::time::Instant::now() >= retry_after
            {
                let has_route = !pipe_net.routes(identity.plan.run_id, 1).is_empty();
                if has_route {
                    let gate_acquired = match opts.attempt_gate.as_ref() {
                        Some(gate) => match gate.try_acquire() {
                            Ok(permit) => {
                                permit.forget();
                                driver_holds_permit = true;
                                true
                            }
                            Err(_) => false,
                        },
                        None => true,
                    };
                    if gate_acquired {
                        // P1-5/9: Borrow Arc<HostBatch> and slice microbatches ON DEMAND after window admission!
                        let source = MicrobatchSource::Batch {
                            batch: batch_arc.clone(),
                            micros: opts.microbatches,
                        };
                        let seq = next_attempt_seq;
                        next_attempt_seq = next_attempt_seq
                            .checked_add(1)
                            .context("driver attempt sequence overflow")?;
                        total_attempts += 1;
                        let net_c = pipe_net.clone();
                        let cfg_c = pipe_cfg_opt.as_ref().unwrap().clone();
                        let port_c = owner_port.clone();
                        let sh_c = shared_state.clone();
                        let stop_c = driver_attempt_stop.child_token();
                        active_driver_cancel = Some(stop_c.clone());
                        let batch_u16 = config.batch as u16;
                        let ctx_u32 = config.context as u32;
                        let w_offer = opts.max_inflight_microbatches;
                        active_driver_task = Some(tokio::spawn(async move {
                            drive_attempt(
                                &net_c, &cfg_c, &port_c, &sh_c, seq, source, batch_u16, ctx_u32,
                                w_offer, stop_c,
                            )
                            .await
                        }));
                    }
                } else {
                    // P1-25: Advance retry_after by 100ms when no route exists (route_watch wakes sooner).
                    retry_after = tokio::time::Instant::now() + Duration::from_millis(100);
                }
            }

            let expiry_wake = transport
                .next_pipeline_expiry_delay()
                .map(|d| tokio::time::Instant::now() + d.max(Duration::from_millis(50)));
            let mut next_wake = if is_driver {
                // P1-25: Only arm retry_after when a batch is actually pending (prevents spin when idle)!
                if active_driver_task.is_none() && pending_batch.is_some() {
                    retry_after.min(no_progress_deadline)
                } else {
                    // P2-8: Keep enforcing no_progress_deadline even while an attempt is in-flight!
                    no_progress_deadline
                }
            } else {
                tokio::time::Instant::now() + Duration::from_millis(250)
            };
            if let Some(exp) = expiry_wake {
                next_wake = next_wake.min(exp);
            }

            tokio::select! {
                _ = stop.cancelled() => break,
                res = health_rx.changed() => {
                    // P0-8: Unexpected health channel closure (owner thread died) is fatal!
                    match res {
                        Ok(()) => owner.shared().check_health()?,
                        Err(_) => bail!("partial owner health channel closed unexpectedly"),
                    }
                }
                maybe_term = terminal_rx.recv() => {
                    match maybe_term {
                        Some(OwnerTerminalEvent::Committed { committed_steps, .. }) => {
                            authoritative_commits = authoritative_commits.max(committed_steps);
                            completed_steps = completed_steps.max(committed_steps as usize);
                        }
                        Some(OwnerTerminalEvent::Aborted { attempt, .. }) => {
                            if !is_driver
                                && reconciled_owner_aborts.insert((attempt.driver, attempt.seq))
                                && !reconciled_reports.contains(&(attempt.driver, attempt.seq))
                            {
                                total_attempts += 1;
                                aborts += 1;
                            }
                        }
                        Some(OwnerTerminalEvent::Poisoned { reason }) => {
                            bail!("fatal owner poison: {reason}");
                        }
                        Some(OwnerTerminalEvent::RecoveryNeeded {
                            action,
                            reason,
                            recovery_generation,
                        }) => {
                            if !(matches!(action, RecoveryAction::EnterHealMode)
                                && recovery_generation > 0
                                && recovery_generation <= handled_recovery_gen)
                            {
                                queued_recovery = Some((action, reason, recovery_generation));
                            }
                        }
                        None => bail!("partial owner terminal channel closed unexpectedly"),
                    }
                }
                // P0-10: Wake immediately when mixed supervisor acknowledges a verified attempt!
                _ = async {
                    if let Ok(permit) = opts.attempt_gate.as_ref().unwrap().acquire().await {
                        drop(permit);
                    }
                }, if is_driver
                    && completed_steps < target_steps
                    && active_driver_task.is_none()
                    && pending_batch.is_some()
                    && opts.attempt_gate.as_ref().is_some_and(|g| g.available_permits() == 0) => {}
                // P1-02: Refresh quarantine filter proactively when org votes or bans change!
                Ok(()) = qwatch.changed(), if is_driver && guarded => {
                    qwatch.borrow_and_update();
                    if let (Some(qs), Some(cidx)) = (qstate.as_mut(), corpus_index.as_ref())
                        && let Some(ev) = qs.refresh_filter(last_observed_nonempty, cidx, Some(&transport))
                    {
                        report(ev);
                    }
                }
                // P2-8 + P1-01/P1-02: Refresh filter BEFORE fetching next driver HostBatch and
                // retain its exact admitted DocumentFilter alongside the batch!
                b = async {
                    match feeder.as_mut().unwrap() {
                        PartialFeeder::Unguarded(f) => f.next().await.map(|b| (b, 0u64, None)),
                        PartialFeeder::Guarded(gf) => {
                            let filter = qstate.as_ref().unwrap().current_filter().clone();
                            gf.next(filter).await.map(|(b, n, f)| (b, n, Some(f)))
                        }
                    }
                }, if is_driver && pending_batch.is_none() && feeder.is_some() => {
                    let (batch, obs_ne, admitted_filter) = b?;
                    last_observed_nonempty = last_observed_nonempty.max(obs_ne);
                    // High P1-3: Refresh quarantine filter as observed usable docs grow so
                    // quorum exclusions activate promptly once anti-starvation headroom opens!
                    if let (Some(qs), Some(cidx)) = (qstate.as_mut(), corpus_index.as_ref())
                        && let Some(ev) = qs.refresh_filter(last_observed_nonempty, cidx, Some(&transport))
                    {
                        report(ev);
                    }
                    pending_batch = Some((Arc::new(batch), admitted_filter));
                }
                res = async { coordinator.as_mut().unwrap().next_completion().await },
                    if coordinator.as_ref().is_some_and(|c| c.has_pending()) => {
                    if let Some(ev) = res? {
                        report(ev);
                    }
                }
                maybe_stage = stage_changes.recv(), if stage_changes_open => {
                    if maybe_stage.is_none() {
                        stage_changes_open = false;
                    }
                }
                res = async { active_driver_task.as_mut().unwrap().await }, if active_driver_task.is_some() => {
                    active_driver_task = None;
                    active_driver_cancel = None;
                    let attempt_res = res.context("driver attempt task panicked")?;
                    match attempt_res {
                        Ok(rep) => {
                            driver_holds_permit = false;
                            pending_batch = None;
                            if rep.prepared_reached {
                                prepared_attempts += 1;
                            }
                            if rep.local_updated {
                                reported_commits += 1;
                                completed_steps =
                                    authoritative_commits.max(reported_commits) as usize;
                            }
                            if rep.commit_unknown || !rep.applied_delivered {
                                unknown_decisions += 1;
                            }
                            last_window = rep.window;
                            forward_bytes += rep.forward_bytes;
                            backward_bytes += rep.backward_bytes;
                            if let Some(l) = rep.mean_loss {
                                loss_sum += l;
                                loss_count += 1;
                            }
                            emit_attempt_terminal(&report, peer_id, &rep, false);
                            no_progress_deadline = tokio::time::Instant::now() + no_progress_budget;
                            if completed_steps.is_multiple_of(config.sync_every)
                                || completed_steps == target_steps {
                                let elapsed_s = start_wall.elapsed().as_secs_f64().max(1e-6);
                                let mean_loss = (loss_count > 0).then_some(loss_sum / (loss_count as f64));
                                report(Progress::PipelineReport {
                                    role: "driver".into(),
                                    step: completed_steps,
                                    attempts: total_attempts,
                                    prepared: prepared_attempts,
                                    local_commits: authoritative_commits.max(completed_steps as u64),
                                    confirmed_chains: completed_steps as u64,
                                    unknown_decisions,
                                    aborts,
                                    micros: opts.microbatches,
                                    window: last_window,
                                    tokens_per_second: (completed_steps as f64 * tokens_per_step as f64) / elapsed_s,
                                    mean_loss,
                                    forward_bytes,
                                    backward_bytes,
                                });
                            }
                        }
                        Err(DriveAttemptError::Uncertain { report: rep, .. }) => {
                            driver_holds_permit = false;
                            // P0-6: Typed post-Commit uncertainty ALWAYS increments unknown_decisions
                            // and emits terminal evidence; NEVER replays batch!
                            unknown_decisions += 1;
                            if rep.prepared_reached {
                                prepared_attempts += 1;
                            }
                            forward_bytes += rep.forward_bytes;
                            backward_bytes += rep.backward_bytes;
                            pending_batch = None;
                            emit_attempt_terminal(&report, peer_id, &rep, false);
                            retry_after = tokio::time::Instant::now() + Duration::from_millis(100);
                        }
                        Err(DriveAttemptError::GuardRejected { report: grej }) => {
                            // ADR 011 §8.8 + P1-06: Clear pending_batch, restore attempt gate permit,
                            // emit full provenance diagnostics + quarantine update (ONLY publishing
                            // org votes when `grej.local_origin == true` — P0-09!), do NOT count step!
                            if driver_holds_permit {
                                if let Some(gate) = opts.attempt_gate.as_ref() {
                                    gate.add_permits(1);
                                }
                                driver_holds_permit = false;
                            }
                            aborts += 1;
                            let rejected_batch = pending_batch.take();
                            let violation = guard_rejection_to_violation(&grej, completed_steps);
                            let seq_id = next_attempt_seq.saturating_sub(1);
                            emit_step_rejected_events(
                                &report,
                                Some(peer_id),
                                identity.plan.run_id,
                                Some(grej.stage),
                                seq_id,
                                completed_steps as u64,
                                &violation,
                                grej.mean_loss,
                                grej.global_grad_norm,
                                grej.component_name.clone(),
                                grej.consecutive_rejections,
                                grej.recovery_tier,
                                rejected_batch.as_ref().and_then(|(b, f)| {
                                    f.as_deref()
                                        .or_else(|| qstate.as_ref().map(|qs| qs.current_filter().as_ref()))
                                        .map(|flt| (b.provenance(), flt))
                                }),
                            );
                            if let (Some((b, _)), Some(qs), Some(cidx)) = (
                                rejected_batch.as_ref(),
                                qstate.as_mut(),
                                corpus_index.as_ref(),
                            ) {
                                // P0-09: Supply real local worker health (not hardcoded Healthy)
                                // so Stabilizing workers never cast organization quarantine votes!
                                let rej_health = if grej.local_healthy {
                                    super::recovery::WorkerHealth::Healthy
                                } else {
                                    super::recovery::WorkerHealth::Stabilizing
                                };
                                if let Some(qev) = qs.on_rejected_batch(
                                    &violation,
                                    rej_health,
                                    grej.local_origin,
                                    seq_id,
                                    b.provenance(),
                                    last_observed_nonempty,
                                    cidx,
                                    Some(&transport),
                                ) {
                                    report(qev);
                                }
                            }
                            // P0-08 / P0-09 / High P1-1: Drive local Tier 2 / Tier 3 / FailClosed
                            // strictly AFTER emitting rejection telemetry and quarantine so
                            // rejection provenance and health-gated publication never race!
                            driver_recovery_rx.borrow_and_update();
                            if grej.local_origin {
                                if grej.fail_closed {
                                    queued_recovery =
                                        Some((RecoveryAction::FailClosed, violation.reason, 0));
                                } else if grej.recovery_tier == 3 {
                                    queued_recovery = Some((
                                        RecoveryAction::EnterHealMode,
                                        violation.reason,
                                        handled_recovery_gen.saturating_add(1),
                                    ));
                                } else if grej.recovery_tier == 2 {
                                    queued_recovery =
                                        Some((RecoveryAction::ResetOptimizer, violation.reason, 0));
                                }
                            }
                            retry_after = tokio::time::Instant::now() + Duration::from_millis(50);
                        }
                        Err(DriveAttemptError::Aborted(err)) => {
                            if driver_holds_permit {
                                if let Some(gate) = opts.attempt_gate.as_ref() {
                                    gate.add_permits(1);
                                }
                                driver_holds_permit = false;
                            }
                            aborts += 1;
                            // High P1-1: Synchronize with the FIFO owner actor (`barrier_scoped`)
                            // to establish happens-before ordering for any in-flight `CheckGuardStep`
                            // that raced the RPC deadline, then reconcile `driver_recovery_rx` so
                            // rejection provenance and Tier 2/3/FailClosed recovery are never lost!
                            if guarded {
                                let _ = owner.shared().barrier_scoped().await;
                            }
                            if driver_recovery_rx.has_changed().unwrap_or(false)
                                && let Some(notice) = *driver_recovery_rx.borrow_and_update()
                                && !(matches!(notice.action, RecoveryAction::EnterHealMode)
                                    && notice.recovery_generation > 0
                                    && notice.recovery_generation <= handled_recovery_gen)
                            {
                                let rejected_batch = pending_batch.take();
                                let violation = GuardViolation {
                                    reason: notice.reason,
                                    source: SpikeSource::GlobalGradNorm,
                                    stage: Some(stage_id),
                                    component: None,
                                    observed: None,
                                    non_finite: None,
                                    median: None,
                                    mad: None,
                                    threshold: None,
                                    accepted_samples: completed_steps,
                                    existing_weights_unsafe: false,
                                };
                                let seq_id = next_attempt_seq.saturating_sub(1);
                                let tier = match notice.action {
                                    RecoveryAction::SkipBatch | RecoveryAction::Resume => 1,
                                    RecoveryAction::ResetOptimizer => 2,
                                    RecoveryAction::EnterHealMode | RecoveryAction::FailClosed => 3,
                                };
                                emit_step_rejected_events(
                                    &report,
                                    Some(peer_id),
                                    identity.plan.run_id,
                                    Some(stage_id),
                                    seq_id,
                                    completed_steps as u64,
                                    &violation,
                                    None,
                                    None,
                                    None,
                                    0,
                                    tier,
                                    rejected_batch.as_ref().and_then(|(b, f)| {
                                        f.as_deref()
                                            .or_else(|| {
                                                qstate
                                                    .as_ref()
                                                    .map(|qs| qs.current_filter().as_ref())
                                            })
                                            .map(|flt| (b.provenance(), flt))
                                    }),
                                );
                                queued_recovery = Some((
                                    notice.action,
                                    notice.reason,
                                    notice.recovery_generation,
                                ));
                            } else if !err.to_string().contains("no_route")
                                && !err.to_string().contains("Busy")
                            {
                                pending_batch = None;
                            }
                            retry_after = tokio::time::Instant::now() + Duration::from_millis(100);
                        }
                    }
                }
                maybe_rep = worker_report_rx.recv(), if !is_driver => {
                    if let Some(rep) = maybe_rep {
                        let key = (rep.attempt.driver, rep.attempt.seq);
                        reconciled_reports.insert(key);
                        if !reconciled_owner_aborts.remove(&key) {
                            total_attempts += 1;
                        } else {
                            aborts = aborts.saturating_sub(1);
                        }
                        if rep.prepared_reached {
                            prepared_attempts += 1;
                        }
                        if rep.commit_unknown || !rep.applied_delivered {
                            unknown_decisions += 1;
                        }
                        if rep.local_updated {
                            reported_commits += 1;
                            completed_steps = authoritative_commits.max(reported_commits) as usize;
                        } else if !rep.commit_unknown {
                            aborts += 1;
                        }
                        last_window = rep.window;
                        forward_bytes += rep.forward_bytes;
                        backward_bytes += rep.backward_bytes;
                        if let Some(l) = rep.mean_loss {
                            loss_sum += l;
                            loss_count += 1;
                        }
                        emit_attempt_terminal(&report, peer_id, &rep, false);
                        if completed_steps > 0 && (completed_steps.is_multiple_of(config.sync_every)
                                || completed_steps == target_steps) {
                            let elapsed_s = start_wall.elapsed().as_secs_f64().max(1e-6);
                            let mean_loss = (loss_count > 0).then_some(loss_sum / (loss_count as f64));
                            report(Progress::PipelineReport {
                                role: "worker".into(),
                                step: completed_steps,
                                attempts: total_attempts,
                                prepared: prepared_attempts,
                                local_commits: authoritative_commits.max(completed_steps as u64),
                                confirmed_chains: 0,
                                unknown_decisions,
                                aborts,
                                micros: rep.micros,
                                window: last_window,
                                tokens_per_second: (completed_steps as f64 * tokens_per_step as f64) / elapsed_s,
                                mean_loss,
                                forward_bytes,
                                backward_bytes,
                            });
                        }
                    }
                }
                Ok(()) = route_watch.changed() => {
                    route_watch.borrow_and_update();
                    retry_after = tokio::time::Instant::now();
                }
                _ = tokio::time::sleep_until(next_wake) => {
                    if is_driver && tokio::time::Instant::now() >= no_progress_deadline {
                        anyhow::bail!(
                            "partial driver timed out after {:?} without confirming a pipeline step",
                            no_progress_budget
                        );
                    }
                }
            }
        }
        Ok(())
    }
    .await;

    // Graceful teardown (ADR 008 §10, P0-4, P0-6, P0-8, P2-8):
    // 1. On runtime error/stop/poison, cancel reversible driver work BEFORE joining so we never
    //    wait out a stalled attempt, while still collecting any committed or uncertain outcome!
    if run_res.is_err() || stop.is_cancelled() || owner.shared().check_health().is_err() {
        driver_attempt_stop.cancel();
    }
    if let Some(h) = active_driver_task {
        match h.await {
            Ok(Ok(rep)) => {
                if rep.prepared_reached {
                    prepared_attempts += 1;
                }
                if rep.local_updated {
                    reported_commits += 1;
                    completed_steps = authoritative_commits.max(reported_commits) as usize;
                }
                if rep.commit_unknown || !rep.applied_delivered {
                    unknown_decisions += 1;
                }
                forward_bytes += rep.forward_bytes;
                backward_bytes += rep.backward_bytes;
                if let Some(l) = rep.mean_loss {
                    loss_sum += l;
                    loss_count += 1;
                }
                emit_attempt_terminal(&report, peer_id, &rep, false);
            }
            Ok(Err(DriveAttemptError::Uncertain { report: rep, .. })) => {
                unknown_decisions += 1;
                if rep.prepared_reached {
                    prepared_attempts += 1;
                }
                forward_bytes += rep.forward_bytes;
                backward_bytes += rep.backward_bytes;
                emit_attempt_terminal(&report, peer_id, &rep, false);
            }
            Ok(Err(DriveAttemptError::GuardRejected { .. }))
            | Ok(Err(DriveAttemptError::Aborted(_)))
            | Err(_) => {
                aborts += 1;
            }
        }
    }
    if let Some(svc) = service {
        if run_res.is_ok() && !stop.is_cancelled() {
            svc.drain_and_close(opts.timeout.min(Duration::from_secs(10)))
                .await;
        } else {
            svc.close().await;
        }
    }
    if let Some(pub_h) = publisher {
        pub_h.close().await;
    }

    // Reconcile ALL remaining authoritative owner terminal events AND late worker reports (P0-6, P0-8)!
    let mut fatal_poison: Option<anyhow::Error> = None;
    while let Ok(ev) = terminal_rx.try_recv() {
        match ev {
            OwnerTerminalEvent::Committed {
                committed_steps, ..
            } => {
                authoritative_commits = authoritative_commits.max(committed_steps);
                completed_steps = authoritative_commits.max(reported_commits) as usize;
            }
            OwnerTerminalEvent::Aborted { attempt, .. } => {
                if !is_driver
                    && reconciled_owner_aborts.insert((attempt.driver, attempt.seq))
                    && !reconciled_reports.contains(&(attempt.driver, attempt.seq))
                {
                    total_attempts += 1;
                    aborts += 1;
                }
            }
            OwnerTerminalEvent::Poisoned { reason } => {
                fatal_poison.get_or_insert_with(|| anyhow::anyhow!("fatal owner poison: {reason}"));
            }
            OwnerTerminalEvent::RecoveryNeeded { .. } => {}
        }
    }
    while let Ok(rep) = worker_report_rx.try_recv() {
        let key = (rep.attempt.driver, rep.attempt.seq);
        reconciled_reports.insert(key);
        if !reconciled_owner_aborts.remove(&key) {
            total_attempts += 1;
        } else {
            aborts = aborts.saturating_sub(1);
        }
        if rep.prepared_reached {
            prepared_attempts += 1;
        }
        if rep.commit_unknown || !rep.applied_delivered {
            unknown_decisions += 1;
        }
        if rep.local_updated {
            reported_commits += 1;
            completed_steps = authoritative_commits.max(reported_commits) as usize;
        } else if !rep.commit_unknown {
            aborts += 1;
        }
        forward_bytes += rep.forward_bytes;
        backward_bytes += rep.backward_bytes;
        if let Some(l) = rep.mean_loss {
            loss_sum += l;
            loss_count += 1;
        }
        emit_attempt_terminal(&report, peer_id, &rep, false);
    }
    let transport_aborts = shared_state.lock().unwrap().admitted_aborts;
    if !is_driver && transport_aborts > aborts {
        let diff = transport_aborts - aborts;
        aborts = transport_aborts;
        total_attempts += diff;
    }
    // P0-6: ALWAYS emit a final PipelineReport summary unconditionally on teardown!
    {
        let elapsed_s = start_wall.elapsed().as_secs_f64().max(1e-6);
        let mean_loss = (loss_count > 0).then_some(loss_sum / (loss_count as f64));
        report(Progress::PipelineReport {
            role: if is_driver { "driver" } else { "worker" }.into(),
            step: completed_steps,
            attempts: total_attempts,
            prepared: prepared_attempts,
            local_commits: authoritative_commits.max(completed_steps as u64),
            confirmed_chains: if is_driver { completed_steps as u64 } else { 0 },
            unknown_decisions,
            aborts,
            micros: opts.microbatches,
            window: last_window,
            tokens_per_second: (completed_steps as f64 * tokens_per_step as f64) / elapsed_s,
            mean_loss,
            forward_bytes,
            backward_bytes,
        });
    }
    if let Err(health_err) = owner.shared().check_health() {
        fatal_poison.get_or_insert(health_err);
    }

    let owner_healthy = fatal_poison.is_none();
    let retired_via_leave_at = config.leave_at.is_some() && completed_steps >= target_steps;
    if retired_via_leave_at && owner_healthy {
        report(Progress::Leaving(completed_steps));
    }

    // 2. Final SPARTA drain (P2-8): drain existing busy stages FIRST, then on normal non-leave_at
    //    completion launch one final eligible drain round and drain again; check inner errors!
    let mut drain_err: Option<anyhow::Error> = None;
    let mut stage_sparta = (0, 0, 0, 0, 0);
    let mut sessions = Vec::new();
    if let Some(mut coord) = coordinator.take() {
        if run_res.is_ok() && owner_healthy && !stop.is_cancelled() {
            let drain_budget = Duration::from_secs(30).min(config.timeout);
            match timeout(drain_budget, coord.drain(&report)).await {
                Ok(Ok(())) => {
                    if !retired_via_leave_at {
                        if let Err(e) = coord.launch_due(sparta_threshold, true) {
                            drain_err = Some(e);
                        } else {
                            match timeout(drain_budget, coord.drain(&report)).await {
                                Ok(Ok(())) => {}
                                Ok(Err(e)) => drain_err = Some(e),
                                Err(_) => coord.abort_and_reap().await,
                            }
                        }
                    }
                }
                Ok(Err(e)) => drain_err = Some(e),
                Err(_) => coord.abort_and_reap().await,
            }
        } else {
            coord.abort_and_reap().await;
        }
        stage_sparta = coord.stage_counters(stage_id).unwrap_or((0, 0, 0, 0, 0));
        sessions = coord.close().await;
    }

    // 3. Emit final health & PartialReport (with REAL coordinator stats, P2-8) and save checkpoint
    //    ONLY when healthy (P0-8).
    if let Ok(metrics) = owner.worker_metrics().await {
        completed_steps = completed_steps.max(metrics.committed_steps as usize);
        let sent_m = shared_state.lock().unwrap().sentinel.metrics();
        report(Progress::PipelineHealth {
            active_leases: metrics.active_leases,
            peak_leases: metrics.peak_leases,
            active_bytes: metrics.active_bytes,
            peak_bytes: metrics.peak_bytes,
            ttl_evictions: metrics.ttl_evictions,
            cancellations: metrics.cancellations,
            replay_mismatches: metrics.replay_mismatches,
            sentinel_rejected_forward: sent_m.rejected_forward,
            sentinel_rejected_backward: sent_m.rejected_backward,
            sentinel_strikes: sent_m.objective_strikes,
            sentinel_votes: sent_m.accusations_emitted,
        });
    }

    let save_res = if run_res.is_ok()
        && drain_err.is_none()
        && owner.shared().check_health().is_ok()
    {
        match owner.shared().barrier_scoped().await {
            Ok(HostedStamp::One {
                owner_version,
                stage,
            }) => {
                let credit = session
                    .as_ref()
                    .map_or(0, |s| s.control().progress().since_sync_tokens);
                let mean_loss = (loss_count > 0).then_some(loss_sum / (loss_count as f64));
                report(Progress::PartialReport {
                    peer: peer_hex.clone(),
                    stage_id,
                    step: completed_steps,
                    owner_version,
                    param_version: stage.param_version,
                    stage_round: stage.stage_round,
                    credit_tokens: credit,
                    attempts: stage_sparta.0,
                    applied: stage_sparta.1,
                    exchanges: stage_sparta.2,
                    sent: stage_sparta.3,
                    raw: stage_sparta.4,
                    train_loss: mean_loss,
                    final_report: true,
                });
                let save_start = Instant::now();
                let prefix = format!("partial-s{stage_id}-{}", &peer_hex[..12]);
                match owner
                    .shared()
                    .save(
                        LoadScope::Stage(stage_id),
                        Some(owner_version),
                        config.out.clone(),
                        prefix,
                    )
                    .await
                {
                    Ok(path) => {
                        report(Progress::Saved(
                            path,
                            save_start.elapsed().as_millis() as u64,
                        ));
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            Ok(HostedStamp::Full(_)) => Err(anyhow::anyhow!("unexpected Full stamp on Partial")),
            Err(e) => Err(e),
        }
    } else {
        Ok(())
    };

    // 4. Clean resource teardown preserving transport & owner thread join errors (P0-8, P2-8).
    let mut teardown_errs: Vec<String> = Vec::new();
    drop(session);
    for s in sessions {
        if let Ok(stage) = Arc::try_unwrap(s)
            && let Err(e) = stage.close().await
        {
            teardown_errs.push(format!("stage close: {e:#}"));
        }
    }
    if let Some(f) = feeder {
        let _ = tokio::task::spawn_blocking(move || drop(f)).await;
    }
    drop(_driver_rate_guard);
    drop(owner_port);
    drop(owner);
    if let Err(e) = transport.wait_closed().await {
        teardown_errs.push(format!("transport close: {e:#}"));
    }
    match tokio::task::spawn_blocking(move || owner_thread.join()).await {
        Ok(Ok(())) => {}
        Ok(Err(_)) => teardown_errs.push("partial owner thread panicked".into()),
        Err(e) => teardown_errs.push(format!("owner join task failed: {e}")),
    }

    run_res?;
    if let Some(err) = fatal_poison {
        return Err(err);
    }
    if let Some(err) = drain_err {
        return Err(err);
    }
    save_res?;
    if !teardown_errs.is_empty() {
        bail!("partial teardown errors: {}", teardown_errs.join("; "));
    }
    Ok(())
}

/// Checks ADR 008 §8 stage-0 fallback election: returns `true` if no fresh online `Partial(0)`
/// exists for this run, at least one fresh online downstream `Partial(k > 0)` exists, AND
/// `local_peer` is the lowest-ID fresh online fallback Full peer!
///
/// Uses the COMPLETE fresh directory snapshot (including stage-0 `Partial(0)` drivers, P1-23).
fn should_lead_stage0_fallback(
    transport: &Transport,
    identity: &RunIdentity,
    local_peer: crate::net::protocol::PeerId,
) -> bool {
    let mut dir = PipelineDirectory::default();
    for f in transport.pipeline_directory_snapshot() {
        dir.observe(f);
    }
    let s = identity.pipeline.stage_count();
    let now_unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros()
        .min(u128::from(u64::MAX)) as u64;
    let has_partial0 = dir.has_healthy_partial_driver(
        identity.plan.run_id,
        identity.plan.pipeline_digest,
        s,
        identity.plan.limits,
        now_unix,
        None,
        |p| transport.is_banned(p),
    );
    if has_partial0 {
        return false;
    }
    let has_downstream = dir.has_healthy_downstream_partial(
        identity.plan.run_id,
        identity.plan.pipeline_digest,
        s,
        identity.plan.limits,
        now_unix,
        None,
        |p| transport.is_banned(p),
    );
    if !has_downstream {
        return false;
    }
    dir.lowest_fallback_full(
        identity.plan.run_id,
        identity.plan.pipeline_digest,
        s,
        identity.plan.limits,
        now_unix,
        None,
        |p| transport.is_banned(p),
    ) == Some(local_peer)
}

#[allow(clippy::too_many_arguments)]
async fn run_full_fallback<M: ModelSpec>(
    config: TrainingConfig,
    model: M,
    train: TrainOptions,
    opts: PipelineOptions,
    safety: TrainingSafetyOptions,
    stop: CancellationToken,
    report: impl Fn(Progress),
) -> Result<()> {
    let guarded = safety.is_guarded();
    let vocab_size = model.metadata()?.tokens.vocab_size;
    let limits = RoundLimits::new(config.timeout)?;
    let writer_grace = opts
        .timeout
        .min(Duration::from_millis(limits.round_ms / 2).max(Duration::from_millis(500)));
    let fb_worker_limits = WorkerLimits {
        max_active_leases: opts.max_active_leases,
        max_activation_bytes: opts.max_activation_bytes,
        max_inflight_microbatches: opts.max_inflight_microbatches,
        lease_ttl: opts.lease_ttl,
        writer_grace,
        max_committed_steps: None,
    };
    // P0-1 + P0-3 + P2-7: Pass imported plan, full WorkerLimits, and assigned worker_index!
    let (owner, prepared, owner_thread) = ModelOwner::start_trainer_with_safety(
        model,
        config.clone(),
        opts.worker_index,
        opts.plan.clone(),
        Some((opts.fallback_replica_bytes, fb_worker_limits)),
        safety.clone(),
    )
    .await?;
    let mut health_rx = owner.shared().health_watch();
    let identity = prepared.common.identity.clone();
    let stage_count = identity.pipeline.stage_count();
    let transport = match bind_transport(&config).await {
        Ok(t) => t,
        Err(err) => {
            drop(owner);
            let _ = tokio::task::spawn_blocking(move || owner_thread.join()).await;
            return Err(err);
        }
    };
    let peer_id = transport.peer_id();
    let peer_hex: String = peer_id.iter().map(|b| format!("{b:02x}")).collect();

    if let Some(plan_path) = &train.write_run_plan
        && let Err(err) = write_run_plan_atomic(&identity.plan, plan_path)
    {
        drop(owner);
        let _ = transport.wait_closed().await;
        let _ = tokio::task::spawn_blocking(move || owner_thread.join()).await;
        return Err(err);
    }

    let sentinel = PipelineSentinel::new(config.sentinel, peer_id)?;
    let shared_state = Arc::new(Mutex::new(PipelineSharedState::new(sentinel)));
    let owner_port = LiveOwnerPort::Fallback {
        owner: owner.clone(),
        max_window: opts.max_inflight_microbatches,
    };
    let (fb_report_tx, mut fb_report_rx) = mpsc::unbounded_channel::<AttemptReport>();
    let mut sessions: Vec<(Arc<crate::net::StageSession>, StageBinding)> =
        Vec::with_capacity(usize::from(stage_count));
    let mut coordinator: Option<MultiStageCoordinator> = None;
    let mut service = None;
    let mut publisher: Option<PipelinePublisher> = None;
    let mut feeder: Option<PartialFeeder> = None;
    let mut stage0_fb_feeder = None;
    let mut qstate: Option<QuarantineFilterState> = None;
    let mut corpus_index: Option<crate::data::CorpusIndex> = None;
    let mut qwatch = transport.quarantine_watch();
    let mut qwatch_open = guarded && safety.quarantine.quarantine_quorum > 0;
    let mut attempt_seq: u64 = 0;
    let mut last_observed_nonempty: u64 = 0;

    let target_steps = config.leave_at.unwrap_or(config.steps);
    let tokens_per_step = (config.batch as u64) * (config.context as u64);
    let sparta_threshold = tokens_per_step * (config.sync_every as u64);
    let start_wall = Instant::now();
    let mut step_loss_sum = 0.0f64;
    let mut step_loss_count = 0usize;
    let mut last_train_mean = 0.0f64;
    let mut completed_steps = 0usize;
    let mut fallback_calls = 0u64;
    let mut fallback_prepared = 0u64;
    let mut fallback_unknown = 0u64;
    let mut fallback_aborts = 0u64;
    let mut fallback_fwd_bytes = 0u64;
    let mut fallback_bwd_bytes = 0u64;
    let mut stage_changes_open = true;
    let mut stage0_absent_since: Option<tokio::time::Instant> = None;
    let mut stage0_fb_seq = 1u64;
    let stage0_fb_stop = stop.child_token();
    let mut active_stage0_fb: Option<
        tokio::task::JoinHandle<std::result::Result<AttemptReport, DriveAttemptError>>,
    > = None;
    let mut next_stage0_try = tokio::time::Instant::now();

    // Guard ALL startup, bootstrap, publisher, feeder, and loop errors inside `run_res` so
    // common async teardown (service, publisher, coordinator, stage sessions, transport, owner
    // thread join) ALWAYS runs on every error path!
    let run_res: Result<()> = async {
        if let Some(boot_cfg) = &train.bootstrap_from_observer {
            let baseline_rounds: Vec<u64> = prepared
                .common
                .stamps
                .stages
                .iter()
                .map(|s| s.stage_round)
                .collect();
            let outcome = super::bootstrap::run_startup_bootstrap(
                &transport,
                &owner.shared(),
                &identity,
                boot_cfg,
                prepared.common.stamps.owner_version,
                &baseline_rounds,
                &stop,
            )
            .await?;
            report(Progress::Bootstrapped {
                source: outcome.source,
                snapshot_id: outcome.snapshot_id,
                stamp: outcome.stamp,
            });
        }

        // Join all S stages and await readiness BEFORE advertising fallback availability (P1-4)!
        let startup_deadline = tokio::time::Instant::now() + config.startup_timeout;
        let current_stamp = owner.shared().barrier().await?;
        for st in &current_stamp.stages {
            let mut init = LocalProgress::trainer(config.bandwidth_mbps);
            init.stage_round = st.stage_round;
            init.closed_round = st.stage_round;
            let sess = Arc::new(
                transport
                    .join_stage(identity.plan.run_id, st.stage_id, init)
                    .await?,
            );
            let binding = StageBinding {
                run: identity.plan.run_id,
                stage: st.stage_id,
                layout: identity.layouts[usize::from(st.stage_id)],
            };
            sessions.push((sess, binding));
        }
        for (sess, _) in &sessions {
            let rem = startup_deadline.saturating_duration_since(tokio::time::Instant::now());
            sess.wait_ready(rem).await?;
        }

        let codec = WireCodec::ExpSplitZstd(config.wire_precision);
        let (coord, mut stage_changes) =
            MultiStageCoordinator::new(sessions.clone(), owner.shared(), codec, limits)?;
        owner.shared().set_controls(coord.controls()).await?;
        coordinator = Some(coord);

        // Register opt-in frozen-CPU fallback service and advertise `role=Full, fallback=true`.
        let service_epoch = transport.next_pipeline_service_epoch()?;
        let pipe_cfg = PipelineConfig::new(
            identity.plan.run_id,
            identity.pipeline.clone(),
            limits,
            u16::try_from(config.batch)?,
            u32::try_from(config.context)?,
            vocab_size,
            ContactRole::Full,
            service_epoch,
            opts.max_inflight_microbatches,
            opts.max_activation_bytes,
            opts.timeout,
        )?
        .with_guarded(guarded);
        service = Some(transport.register_pipeline_service(
            pipe_cfg.clone(),
            owner_port.clone(),
            shared_state.clone(),
            Some(fb_report_tx),
            &stop,
        )?);
        publisher = Some(
            PipelinePublisher::start(
                transport.clone(),
                &identity,
                ContactRole::Full,
                true,
                service_epoch,
                opts.max_inflight_microbatches,
                opts.max_activation_bytes,
            )
            .await?,
        );

        if let Participation::Create(peers) = config.participation {
            report(Progress::Invite {
                ticket: sessions[0].0.invite(),
                peers,
            });
        }

        let (_, init_val) = owner.evaluate().await?;
        last_train_mean = init_val;
        let trainers_by_stage: Vec<usize> = sessions
            .iter()
            .map(|(s, _)| s.remotes().ids.len() + 1)
            .collect();
        report(Progress::Started {
            name: peer_hex.clone(),
            run: identity.plan.run_id,
            pipeline_digest: identity.plan.pipeline_digest,
            layout: identity.layouts[0],
            layouts: identity.layouts.clone(),
            stages: stage_count,
            device: format!("{:?}", prepared.common.device),
            peers: trainers_by_stage.iter().copied().min().unwrap_or(1),
            trainers_by_stage,
            parameters: prepared.common.parameters,
            documents: prepared.corpus.documents(),
            validation_loss: init_val,
            timings: prepared.common.timings,
        });

        let seed = u64::from_le_bytes(peer_id[..8].try_into().unwrap());
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(2)
            .clamp(1, 4);
        if guarded {
            let idx = prepared.corpus.index().clone();
            let cid = idx.corpus_id();
            qstate = Some(QuarantineFilterState::new(&idx, safety.quarantine.clone()));
            corpus_index = Some(idx);
            feeder = Some(PartialFeeder::Guarded(
                prepared
                    .corpus
                    .stream_filtered(
                        seed,
                        config.batch,
                        config.context,
                        workers,
                        Arc::new(DocumentFilter::empty(cid)),
                    )?
                    .feed_guarded()?,
            ));
        } else {
            feeder = Some(PartialFeeder::Unguarded(
                prepared
                    .corpus
                    .stream(seed, config.batch, config.context, workers)?
                    .feed()?,
            ));
        }
        // P1-23: Separate corpus stream for optional stage-0 fallback prefix initiation!
        stage0_fb_feeder = Some(
            prepared
                .corpus
                .stream(
                    seed.wrapping_add(0x51a9_e0fb),
                    config.batch,
                    config.context,
                    1,
                )?
                .feed()?,
        );

        if let Some(gate) = opts.start_gate.as_ref() {
            tokio::select! {
                biased;
                _ = stop.cancelled() => return Ok(()),
                _ = gate.notified() => {}
            }
            if opts.min_stage_peers > 0 {
                let peer_dl = tokio::time::Instant::now() + config.startup_timeout;
                for (sess, binding) in &sessions {
                    let mut watch = sess.subscribe_changes();
                    let res = tokio::time::timeout_at(peer_dl, async {
                        loop {
                            watch.mark_unchanged();
                            ensure!(!stop.is_cancelled(), "mixed fallback discovery cancelled");
                            ensure!(
                                sess.health() != StageHealth::Failed,
                                "stage {} discovery failed terminally during mixed startup",
                                binding.stage
                            );
                            let rem = sess.remotes();
                            if rem.ids.len() + rem.observers.len() >= opts.min_stage_peers {
                                return Ok(());
                            }
                            tokio::select! {
                                biased;
                                _ = stop.cancelled() => bail!("mixed fallback discovery cancelled"),
                                r = watch.changed() => {
                                    r.map_err(|_| anyhow::anyhow!("stage {} watch closed", binding.stage))?;
                                }
                            }
                        }
                    })
                    .await;
                    match res {
                        Ok(inner) => inner?,
                        Err(_) => bail!(
                            "fallback stage {} timed out waiting for {} mixed peer(s)",
                            binding.stage,
                            opts.min_stage_peers
                        ),
                    }
                }
            }
        }
        let coord = coordinator.as_mut().unwrap();
        while completed_steps < target_steps && !stop.is_cancelled() {
            owner.shared().check_health()?;
            coord.check_terminal_health()?;
            coord.launch_due(sparta_threshold, false)?;

            // P1-23: Track stage-0 Partial absence timer (30s) using complete directory snapshot;
            // re-verify immediately before launching!
            if active_stage0_fb.is_none() && tokio::time::Instant::now() >= next_stage0_try {
                if should_lead_stage0_fallback(&transport, &identity, peer_id) {
                    let since = *stage0_absent_since.get_or_insert_with(tokio::time::Instant::now);
                    if since.elapsed() >= STAGE0_FALLBACK_ABSENCE_DELAY
                        && let Ok(fb_batch) = stage0_fb_feeder.as_mut().unwrap().next().await
                        && should_lead_stage0_fallback(&transport, &identity, peer_id)
                    {
                        let source = MicrobatchSource::Batch {
                            batch: Arc::new(fb_batch),
                            micros: opts.microbatches,
                        };
                        let seq = stage0_fb_seq;
                        stage0_fb_seq = stage0_fb_seq.saturating_add(1);
                        let net_c = transport.pipeline_net();
                        let cfg_c = pipe_cfg.clone();
                        let port_c = owner_port.clone();
                        let sh_c = shared_state.clone();
                        let stop_c = stage0_fb_stop.child_token();
                        let batch_u16 = config.batch as u16;
                        let ctx_u32 = config.context as u32;
                        let w_offer = opts.max_inflight_microbatches;
                        active_stage0_fb = Some(tokio::spawn(async move {
                            drive_attempt(
                                &net_c, &cfg_c, &port_c, &sh_c, seq, source, batch_u16, ctx_u32,
                                w_offer, stop_c,
                            )
                            .await
                        }));
                    }
                } else {
                    stage0_absent_since = None;
                }
            }

            if let (Some(q), Some(idx)) = (qstate.as_mut(), corpus_index.as_ref())
                && let Some(ev) =
                    q.refresh_filter(last_observed_nonempty, idx, Some(&transport))
            {
                report(ev);
            }

            let (batch, observed_nonempty, admitted_filter) = tokio::select! {
                _ = stop.cancelled() => break,
                res = health_rx.changed() => {
                    match res {
                        Ok(()) => owner.shared().check_health()?,
                        Err(_) => bail!("full fallback owner health channel closed unexpectedly"),
                    }
                    continue;
                }
                res = coord.next_completion(), if coord.has_pending() => {
                    if let Some(ev) = res? {
                        report(ev);
                    }
                    continue;
                }
                maybe_stage = stage_changes.recv(), if stage_changes_open => {
                    if maybe_stage.is_none() {
                        stage_changes_open = false;
                    }
                    continue;
                }
                res = qwatch.changed(), if qwatch_open => {
                    if res.is_ok() {
                        if let (Some(q), Some(idx)) = (qstate.as_mut(), corpus_index.as_ref())
                            && let Some(ev) =
                                q.refresh_filter(last_observed_nonempty, idx, Some(&transport))
                        {
                            report(ev);
                        }
                    } else {
                        qwatch_open = false;
                    }
                    continue;
                }
                maybe_fb = fb_report_rx.recv() => {
                    if let Some(rep) = maybe_fb {
                        fallback_calls += 1;
                        if rep.prepared_reached {
                            fallback_prepared += 1;
                        }
                        if rep.commit_unknown || !rep.applied_delivered {
                            fallback_unknown += 1;
                        }
                        fallback_fwd_bytes += rep.forward_bytes;
                        fallback_bwd_bytes += rep.backward_bytes;
                        emit_attempt_terminal(&report, peer_id, &rep, true);
                    }
                    continue;
                }
                res = async { active_stage0_fb.as_mut().unwrap().await }, if active_stage0_fb.is_some() => {
                    active_stage0_fb = None;
                    match res {
                        Ok(Ok(rep)) => {
                            fallback_calls += 1;
                            if rep.prepared_reached {
                                fallback_prepared += 1;
                            }
                            if rep.commit_unknown || !rep.applied_delivered {
                                fallback_unknown += 1;
                            }
                            fallback_fwd_bytes += rep.forward_bytes;
                            fallback_bwd_bytes += rep.backward_bytes;
                            emit_attempt_terminal(&report, peer_id, &rep, true);
                        }
                        Ok(Err(DriveAttemptError::Uncertain { report: rep, .. })) => {
                            fallback_calls += 1;
                            fallback_unknown += 1;
                            if rep.prepared_reached {
                                fallback_prepared += 1;
                            }
                            fallback_fwd_bytes += rep.forward_bytes;
                            fallback_bwd_bytes += rep.backward_bytes;
                            emit_attempt_terminal(&report, peer_id, &rep, true);
                        }
                        Ok(Err(DriveAttemptError::GuardRejected { .. }))
                        | Ok(Err(DriveAttemptError::Aborted(_)))
                        | Err(_) => {
                            fallback_aborts += 1;
                        }
                    }
                    next_stage0_try = tokio::time::Instant::now() + Duration::from_millis(250);
                    continue;
                }
                b = async {
                    match feeder.as_mut().unwrap() {
                        PartialFeeder::Unguarded(f) => f.next().await.map(|b| (b, 0u64, None)),
                        PartialFeeder::Guarded(gf) => {
                            let filter = qstate.as_ref().unwrap().current_filter().clone();
                            gf.next(filter).await.map(|(b, n, f)| (b, n, Some(f)))
                        }
                    }
                } => b?,
            };

            last_observed_nonempty = last_observed_nonempty.max(observed_nonempty);
            attempt_seq = attempt_seq.saturating_add(1);
            let next_step = completed_steps + 1;
            let loss = if guarded {
                let prov = batch.provenance().clone();
                match owner.guarded_step(batch, tokens_per_step).await? {
                    GuardedStepReport::Committed { mean_loss, .. } => mean_loss,
                    GuardedStepReport::Rejected {
                        violation,
                        action,
                        health,
                        mean_loss,
                        global_grad_norm,
                        component_name,
                        consecutive_rejections,
                        ..
                    } => {
                        let tier = match action {
                            RecoveryAction::SkipBatch | RecoveryAction::Resume => 1,
                            RecoveryAction::ResetOptimizer => 2,
                            RecoveryAction::EnterHealMode | RecoveryAction::FailClosed => 3,
                        };
                        if let (Some(q), Some(idx)) = (qstate.as_mut(), corpus_index.as_ref()) {
                            let filter_ref = admitted_filter
                                .as_deref()
                                .unwrap_or_else(|| q.current_filter().as_ref());
                            emit_step_rejected_events(
                                &report,
                                Some(peer_id),
                                identity.plan.run_id,
                                None,
                                attempt_seq,
                                completed_steps as u64,
                                &violation,
                                mean_loss,
                                global_grad_norm,
                                component_name,
                                consecutive_rejections,
                                tier,
                                Some((&prov, filter_ref)),
                            );
                            if let Some(ev) = q.on_rejected_batch(
                                &violation,
                                health,
                                true,
                                attempt_seq,
                                &prov,
                                observed_nonempty,
                                idx,
                                Some(&transport),
                            ) {
                                report(ev);
                            }
                        }
                        if matches!(
                            action,
                            RecoveryAction::EnterHealMode | RecoveryAction::FailClosed
                        ) {
                            let _ = owner.fail_recovery().await;
                            bail!(
                                "full fallback local weights failed guard ({action:?}, reason={:?})",
                                violation.reason
                            );
                        }
                        if matches!(action, RecoveryAction::ResetOptimizer) {
                            let _ = owner.reset_optimizer().await?;
                        }
                        continue;
                    }
                }
            } else {
                owner.step(batch, next_step, tokens_per_step).await?
            };
            completed_steps = next_step;
            step_loss_sum += loss;
            step_loss_count += 1;

            coord.launch_due(sparta_threshold, false)?;
            while let Ok(rep) = fb_report_rx.try_recv() {
                fallback_calls += 1;
                if rep.prepared_reached {
                    fallback_prepared += 1;
                }
                if rep.commit_unknown || !rep.applied_delivered {
                    fallback_unknown += 1;
                }
                fallback_fwd_bytes += rep.forward_bytes;
                fallback_bwd_bytes += rep.backward_bytes;
                emit_attempt_terminal(&report, peer_id, &rep, true);
            }

            if completed_steps.is_multiple_of(config.sync_every) && completed_steps < target_steps {
                let (ver, val_loss) = owner.evaluate().await?;
                let train_mean = step_loss_sum / (step_loss_count.max(1) as f64);
                last_train_mean = train_mean;
                step_loss_sum = 0.0;
                step_loss_count = 0;
                let elapsed_s = start_wall.elapsed().as_secs_f64().max(1e-6);
                let tps = (completed_steps as f64 * tokens_per_step as f64) / elapsed_s;
                report(coord.report(
                    &peer_hex,
                    completed_steps,
                    ver,
                    train_mean,
                    val_loss,
                    tps,
                    false,
                ));
                let cur_aborts = fallback_aborts + shared_state.lock().unwrap().admitted_aborts;
                if fallback_calls > 0 || cur_aborts > 0 || fallback_unknown > 0 {
                    report(Progress::PipelineReport {
                        role: "fallback".into(),
                        step: completed_steps,
                        attempts: fallback_calls + shared_state.lock().unwrap().admitted_aborts,
                        prepared: fallback_prepared,
                        local_commits: 0,
                        confirmed_chains: 0,
                        unknown_decisions: fallback_unknown,
                        aborts: cur_aborts,
                        micros: opts.microbatches,
                        window: opts.max_inflight_microbatches,
                        tokens_per_second: tps,
                        mean_loss: None,
                        forward_bytes: fallback_fwd_bytes,
                        backward_bytes: fallback_bwd_bytes,
                    });
                }
            }
        }
        if step_loss_count > 0 {
            last_train_mean = step_loss_sum / (step_loss_count as f64);
        }
        // P0-11: Emit authoritative LocalTrainingDone BEFORE entering idle drain so the mixed
        // supervisor knows our local Full steps are complete and never stops us prematurely!
        if completed_steps >= target_steps {
            report(Progress::LocalTrainingDone {
                peer: peer_id,
                steps: completed_steps,
            });
        }
        if opts.idle_drain_until_stop && !stop.is_cancelled() {
            owner.enable_fallback_idle_drain().await?;
            while !stop.is_cancelled() {
                owner.shared().check_health()?;
                coord.check_terminal_health()?;
                coord.launch_due(sparta_threshold, false)?;
                tokio::select! {
                    _ = stop.cancelled() => break,
                    res = health_rx.changed() => {
                        match res {
                            Ok(()) => owner.shared().check_health()?,
                            Err(_) => bail!("full fallback owner health channel closed unexpectedly"),
                        }
                    }
                    res = coord.next_completion(), if coord.has_pending() => {
                        if let Some(ev) = res? {
                            report(ev);
                        }
                    }
                    maybe_stage = stage_changes.recv(), if stage_changes_open => {
                        if maybe_stage.is_none() {
                            stage_changes_open = false;
                        }
                    }
                    maybe_fb = fb_report_rx.recv() => {
                        if let Some(rep) = maybe_fb {
                            fallback_calls += 1;
                            if rep.prepared_reached {
                                fallback_prepared += 1;
                            }
                            if rep.commit_unknown || !rep.applied_delivered {
                                fallback_unknown += 1;
                            }
                            fallback_fwd_bytes += rep.forward_bytes;
                            fallback_bwd_bytes += rep.backward_bytes;
                            emit_attempt_terminal(&report, peer_id, &rep, true);
                        }
                    }
                }
            }
        }
        Ok(())
    }
    .await;

    // Teardown: cancel reversible stage-0 fallback prefix on error/stop before joining, stop
    // accepting new fallback calls while draining already-admitted fallback work cleanly on
    // normal completion, publish offline tombstone, drain SPARTA, then evaluate & save!
    if run_res.is_err() || stop.is_cancelled() || owner.shared().check_health().is_err() {
        stage0_fb_stop.cancel();
    }
    if let Some(h) = active_stage0_fb {
        match h.await {
            Ok(Ok(rep)) => {
                fallback_calls += 1;
                if rep.prepared_reached {
                    fallback_prepared += 1;
                }
                if rep.commit_unknown || !rep.applied_delivered {
                    fallback_unknown += 1;
                }
                fallback_fwd_bytes += rep.forward_bytes;
                fallback_bwd_bytes += rep.backward_bytes;
                emit_attempt_terminal(&report, peer_id, &rep, true);
            }
            Ok(Err(DriveAttemptError::Uncertain { report: rep, .. })) => {
                fallback_calls += 1;
                fallback_unknown += 1;
                if rep.prepared_reached {
                    fallback_prepared += 1;
                }
                fallback_fwd_bytes += rep.forward_bytes;
                fallback_bwd_bytes += rep.backward_bytes;
                emit_attempt_terminal(&report, peer_id, &rep, true);
            }
            Ok(Err(DriveAttemptError::GuardRejected { .. }))
            | Ok(Err(DriveAttemptError::Aborted(_)))
            | Err(_) => {
                fallback_aborts += 1;
            }
        }
    }
    if let Some(svc) = service {
        if run_res.is_ok() && !stop.is_cancelled() {
            svc.drain_and_close(opts.timeout.min(Duration::from_secs(10)))
                .await;
        } else {
            svc.close().await;
        }
    }
    if let Some(pub_h) = publisher {
        pub_h.close().await;
    }
    while let Ok(rep) = fb_report_rx.try_recv() {
        fallback_calls += 1;
        if rep.prepared_reached {
            fallback_prepared += 1;
        }
        if rep.commit_unknown || !rep.applied_delivered {
            fallback_unknown += 1;
        }
        fallback_fwd_bytes += rep.forward_bytes;
        fallback_bwd_bytes += rep.backward_bytes;
        emit_attempt_terminal(&report, peer_id, &rep, true);
    }
    let transport_fb_aborts = shared_state.lock().unwrap().admitted_aborts;
    let total_fb_aborts = fallback_aborts + transport_fb_aborts;
    let total_fb_attempts = fallback_calls + fallback_aborts + transport_fb_aborts;
    let fatal_health = owner.shared().check_health().err();

    let retired_via_leave_at = config.leave_at.is_some() && completed_steps >= target_steps;
    if retired_via_leave_at && fatal_health.is_none() {
        report(Progress::Leaving(completed_steps));
    }

    let mut drain_err: Option<anyhow::Error> = None;
    if let Some(coord) = coordinator.as_mut() {
        if run_res.is_ok() && owner.shared().check_health().is_ok() && !stop.is_cancelled() {
            let drain_budget = Duration::from_secs(30).min(config.timeout);
            match timeout(drain_budget, coord.drain(&report)).await {
                Ok(Ok(())) => {
                    if !retired_via_leave_at {
                        if let Err(e) = coord.launch_due(sparta_threshold, true) {
                            drain_err = Some(e);
                        } else {
                            match timeout(drain_budget, coord.drain(&report)).await {
                                Ok(Ok(())) => {}
                                Ok(Err(e)) => drain_err = Some(e),
                                Err(_) => coord.abort_and_reap().await,
                            }
                        }
                    }
                }
                Ok(Err(e)) => drain_err = Some(e),
                Err(_) => coord.abort_and_reap().await,
            }
        } else {
            coord.abort_and_reap().await;
        }
    }

    // P0-6: ALWAYS emit final fallback PipelineReport unconditionally on teardown!
    {
        let elapsed_s = start_wall.elapsed().as_secs_f64().max(1e-6);
        let tps = (completed_steps as f64 * tokens_per_step as f64) / elapsed_s;
        report(Progress::PipelineReport {
            role: "fallback".into(),
            step: completed_steps,
            attempts: total_fb_attempts,
            prepared: fallback_prepared,
            local_commits: 0,
            confirmed_chains: 0,
            unknown_decisions: fallback_unknown,
            aborts: total_fb_aborts,
            micros: opts.microbatches,
            window: opts.max_inflight_microbatches,
            tokens_per_second: tps,
            mean_loss: None,
            forward_bytes: fallback_fwd_bytes,
            backward_bytes: fallback_bwd_bytes,
        });
    }

    // Wrap post-drain evaluate & save inside an async Result scope so ANY failure still runs
    // full coordinator/session/transport/owner-thread teardown!
    let save_res: Result<()> = async {
        if run_res.is_ok()
            && drain_err.is_none()
            && owner.shared().check_health().is_ok()
            && let Some(coord) = coordinator.as_ref()
        {
            // P2-8: Evaluate and save the EXACT same frozen post-drain version!
            let (ver, val_loss) = owner.evaluate().await?;
            let elapsed_s = start_wall.elapsed().as_secs_f64().max(1e-6);
            let tps = (completed_steps as f64 * tokens_per_step as f64) / elapsed_s;
            report(coord.report(
                &peer_hex,
                completed_steps,
                ver,
                last_train_mean,
                val_loss,
                tps,
                true,
            ));
            let save_start = Instant::now();
            let path = owner
                .shared()
                .save(
                    LoadScope::Full,
                    Some(ver),
                    config.out.clone(),
                    format!("fallback-{}", &peer_hex[..12]),
                )
                .await?;
            report(Progress::Saved(
                path,
                save_start.elapsed().as_millis() as u64,
            ));
        }
        Ok(())
    }
    .await;

    let closed_sessions = match coordinator {
        Some(coord) => coord.close().await,
        None => sessions.drain(..).map(|(s, _)| s).collect(),
    };
    let mut teardown_errs: Vec<String> = Vec::new();
    drop(sessions);
    for s in closed_sessions {
        if let Ok(stage) = Arc::try_unwrap(s)
            && let Err(e) = stage.close().await
        {
            teardown_errs.push(format!("stage close: {e:#}"));
        }
    }
    let _ = tokio::task::spawn_blocking(move || {
        drop(feeder);
        drop(stage0_fb_feeder);
    })
    .await;
    drop(owner_port);
    drop(owner);
    if let Err(e) = transport.wait_closed().await {
        teardown_errs.push(format!("transport close: {e:#}"));
    }
    match tokio::task::spawn_blocking(move || owner_thread.join()).await {
        Ok(Ok(())) => {}
        Ok(Err(_)) => teardown_errs.push("fallback owner thread panicked".into()),
        Err(e) => teardown_errs.push(format!("owner join task failed: {e}")),
    }

    let _ = StageHealth::Live;
    run_res?;
    if let Some(err) = fatal_health {
        return Err(err);
    }
    if let Some(err) = drain_err {
        return Err(err);
    }
    save_res?;
    if !teardown_errs.is_empty() {
        bail!("fallback teardown errors: {}", teardown_errs.join("; "));
    }
    Ok(())
}
