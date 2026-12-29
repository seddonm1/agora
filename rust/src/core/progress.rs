//! Structured, serializable observations. Public tickets are restricted to direct runs.
use crate::{
    core::optimization::spike_guard::{NonFiniteKind, SpikeReason, SpikeSource},
    models::spec::{Digest, ImageStamp, StageId, StageStamp},
    net::{
        TransferStats,
        protocol::{AveragingMode, GroupId, PeerId, RunId},
    },
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Serializable spike rejection reason code for [`Progress`] and `/2` pipeline controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpikeReasonCode {
    /// Pre-clip global gradient norm or prospective update exceeded limits.
    UpwardGradSpike,
    /// Sudden downward training-loss collapse.
    DownwardLossDrop,
    /// Non-finite loss, gradient, parameter, or moment.
    NonFinite,
    /// Parameter RMS, max-abs, or one-step jump exceeded hard limits.
    ParamNormBlowup,
}

impl From<SpikeReason> for SpikeReasonCode {
    fn from(r: SpikeReason) -> Self {
        match r {
            SpikeReason::UpwardGradSpike => Self::UpwardGradSpike,
            SpikeReason::DownwardLossDrop => Self::DownwardLossDrop,
            SpikeReason::NonFinite => Self::NonFinite,
            SpikeReason::ParamNormBlowup => Self::ParamNormBlowup,
        }
    }
}

/// Serializable tensor/scalar source code for [`Progress`] and `/2` pipeline controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpikeSourceCode {
    /// Training cross-entropy loss.
    Loss,
    /// Per-parameter gradient.
    Gradient,
    /// Pre-clip global gradient norm.
    GlobalGradNorm,
    /// Existing committed parameter (unsafe live model).
    ExistingParameter,
    /// Prospective candidate parameter.
    CandidateParameter,
    /// Prospective AdamW moment.
    CandidateMoment,
    /// Prospective single-step parameter delta.
    CandidateUpdate,
}

impl From<SpikeSource> for SpikeSourceCode {
    fn from(s: SpikeSource) -> Self {
        match s {
            SpikeSource::Loss => Self::Loss,
            SpikeSource::Gradient => Self::Gradient,
            SpikeSource::GlobalGradNorm => Self::GlobalGradNorm,
            SpikeSource::ExistingParameter => Self::ExistingParameter,
            SpikeSource::CandidateParameter => Self::CandidateParameter,
            SpikeSource::CandidateMoment => Self::CandidateMoment,
            SpikeSource::CandidateUpdate => Self::CandidateUpdate,
        }
    }
}

/// Serializable non-finite classification (avoids invalid JSON NaN/Inf numbers).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NonFiniteCode {
    /// NaN.
    Nan,
    /// +Infinity.
    PosInf,
    /// -Infinity.
    NegInf,
}

impl From<NonFiniteKind> for NonFiniteCode {
    fn from(k: NonFiniteKind) -> Self {
        match k {
            NonFiniteKind::Nan => Self::Nan,
            NonFiniteKind::PosInf => Self::PosInf,
            NonFiniteKind::NegInf => Self::NegInf,
        }
    }
}

/// Serializable provenance occurrence record emitted on batch rejection (ADR 011 §12.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentOccurrenceReport {
    /// Zero-based shard index in sorted corpus order.
    pub shard_idx: u64,
    /// Zero-based physical row within `shard_idx`.
    pub physical_row: u64,
    /// Zero-based epoch of this occurrence.
    pub epoch: u64,
    /// Start token index (inclusive) in the `(N + 1)` window.
    pub token_start: u32,
    /// End token index (exclusive) in the `(N + 1)` window.
    pub token_end: u32,
}

/// Summary provenance header attached to [`Progress::StepRejected`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceReport {
    /// Content-addressed corpus identity (`agora-corpus-v2`).
    pub corpus_id: Digest,
    /// Active [`DocumentFilter`](crate::data::DocumentFilter) digest for this window.
    pub filter_digest: Digest,
    /// Canonical digest of the complete provenance run list.
    pub provenance_digest: Digest,
    /// Total provenance runs in the window.
    pub total_runs: u32,
    /// Total distinct physical documents in the window.
    pub distinct_documents: u32,
    /// Inline preview/full list of contributing occurrences (up to 64 inline; full list via
    /// chunked [`Progress::RejectedBatchRows`] when larger).
    pub preview: Vec<DocumentOccurrenceReport>,
}

/// Per-component parameter norm summary emitted by [`Progress::ComponentNorms`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComponentNormReport {
    /// Hosted stage index.
    pub stage: StageId,
    /// Logical component name (`embeddings`, `block.0.deltanet`, `lm_head`, ...).
    pub component: String,
    /// Total FP32 elements in this component.
    pub elements: u64,
    /// Component RMS `||w||_2 / sqrt(elements)`.
    pub rms: f64,
    /// Maximum absolute element magnitude `max(|w|)`.
    pub max_abs: f64,
}

/// Authoritative recovery source used during Tier 2/3 self-recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecoverySource {
    /// Tier 2 local AdamW moment/step reset.
    OptimizerReset,
    /// Tier 3 verified checkpoint fetched over `agora/boundary/2` from a trusted Observer.
    ObserverBoundary,
    /// Tier 3 receive-only SPARTA pull across complete partition coverage.
    SpartaPullOnly,
    /// Tier 3 Solo rollback to a verified local known-good safetensors checkpoint.
    SoloCheckpoint,
}

/// Typed reason a recovery attempt failed closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecoveryFailureCode {
    /// Lifetime `max_recoveries` budget exhausted.
    BudgetExhausted,
    /// Tier 3 absolute deadline elapsed.
    DeadlineElapsed,
    /// No eligible trusted Observer or healthy SPARTA peer was available.
    NoEligibleSource,
    /// Receive-only SPARTA did not achieve complete partition coverage within limits.
    IncompleteCoverage,
    /// Candidate replacement failed integrity, finite, or norm verification.
    VerificationFailed,
    /// Irreversible native/device owner poison.
    OwnerPoisoned,
    /// All usable training documents were excluded or exhausted.
    CorpusExhausted,
}

/// Terminal disposition of an attempted exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoundOutcome {
    /// Every chunk had remote coverage.
    Full,
    /// Some ranges or remote contributions were missing.
    Partial,
    /// All denominators were zero.
    AllNoOp,
    /// No group formed.
    Skipped,
    /// No usable reply.
    Aborted,
}

/// Progress emitted by the controller, separate from the private startup gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Progress {
    /// Direct create/join bootstrap only.
    Invite {
        /// Secret ticket.
        ticket: String,
        /// Target count, including self.
        peers: usize,
    },
    /// Initial trainer validation and observed membership across all hosted stages.
    Started {
        /// Full identity, or solo.
        name: String,
        /// Compatible training descriptor.
        run: RunId,
        /// Canonical pipeline digest.
        pipeline_digest: Digest,
        /// Primary stage-0 layout identity.
        layout: [u8; 32],
        /// Per-stage layout identities (`0..stages`).
        layouts: Vec<[u8; 32]>,
        /// Number of logical pipeline stages.
        stages: u16,
        /// Effective backend.
        device: String,
        /// Visible peers present across every stage including self.
        peers: usize,
        /// Live trainer count per stage (including self).
        trainers_by_stage: Vec<usize>,
        /// Live FP32 elements.
        parameters: usize,
        /// Physical corpus rows.
        documents: usize,
        /// Mean held-out loss.
        validation_loss: f64,
        /// Preparation timings.
        timings: String,
    },
    /// Initial CPU Full Observer startup (no training data or validation loss).
    ObserverStarted {
        /// Public peer identifier.
        peer: PeerId,
        /// Compatible training descriptor.
        run: RunId,
        /// Canonical pipeline digest.
        pipeline_digest: Digest,
        /// Per-stage layout identities (`0..stages`).
        layouts: Vec<[u8; 32]>,
        /// Live remote trainer count per stage.
        trainers_by_stage: Vec<usize>,
        /// Live FP32 elements.
        parameters: usize,
        /// Initial per-stage round and version stamps.
        stamps: ImageStamp,
        /// Preparation timings.
        timings: String,
    },
    /// Frozen checkpoint artifact promoted and advertised in `observer/<peer>`.
    SnapshotPublished {
        /// Public peer identifier.
        peer: PeerId,
        /// Compatible training descriptor.
        run: RunId,
        /// Content-addressed snapshot root digest.
        snapshot_id: Digest,
        /// Frozen image stamp.
        stamp: ImageStamp,
    },
    /// Startup checkpoint fetched from a trusted Observer and installed transactionally.
    Bootstrapped {
        /// Source checkpoint server identity.
        source: PeerId,
        /// Verified snapshot root digest.
        snapshot_id: Digest,
        /// Installed image stamp.
        stamp: ImageStamp,
    },
    /// Completed interval, evaluated after any required drain.
    Report {
        /// Public trainer identifier.
        peer: String,
        /// Successful steps.
        step: usize,
        /// Frozen model version.
        version: u64,
        /// Interval training mean.
        train_loss: f64,
        /// Four-window validation mean.
        validation_loss: f64,
        /// Throughput.
        tokens_per_second: f64,
        /// Match attempts across all hosted stages.
        attempts: usize,
        /// Applied rounds across all hosted stages.
        applied: usize,
        /// Rounds with positive remote coverage across all hosted stages.
        exchanges: usize,
        /// Successfully written codec payload.
        sent: u64,
        /// Matched FP32 equivalent.
        raw: u64,
        /// Whether this is the unique terminal report.
        final_report: bool,
    },
    /// Per-attempt transfer evidence.
    RoundCompleted {
        /// Public peer identifier.
        peer: PeerId,
        /// Pipeline stage identifier (`0..stages`).
        stage: u16,
        /// Local averaging mode for this attempt.
        mode: AveragingMode,
        /// Actual selector.
        round: u64,
        /// Accepted group if any.
        group: Option<GroupId>,
        /// Sorted roster.
        roster: Vec<PeerId>,
        /// Roster averaging modes aligned 1:1 with `roster`.
        roster_modes: Vec<AveragingMode>,
        /// Local frozen tokens.
        weight: u64,
        /// Committed coverage.
        updated_elems: usize,
        /// Elements with at least one positive remote contributor.
        remote_elems: usize,
        /// Total selected elements.
        total_elems: usize,
        /// Smallest denominator across all slots.
        min_weight_sum: u128,
        /// Smallest positive contributor count.
        min_contributors: usize,
        /// Transfer metrics in both roles.
        stats: TransferStats,
        /// Terminal classification.
        outcome: RoundOutcome,
        /// Reason for degraded coverage.
        reason: String,
        /// Wall time including matchmaking.
        elapsed_ms: u64,
    },
    /// Retiring after the indicated optimizer step.
    Leaving(usize),
    /// Immutable publication and serialization time.
    Saved(PathBuf, u64),
    /// Initial Partial Trainer startup (single hosted stage `stage_id`, no invented full state).
    PartialStarted {
        /// Human-readable role label (`partial-driver` or `partial-worker`).
        role: String,
        /// Public peer identifier.
        peer: PeerId,
        /// Compatible training descriptor.
        run: RunId,
        /// Canonical pipeline digest.
        pipeline_digest: Digest,
        /// Total logical pipeline stage count `S`.
        stages: u16,
        /// Hosted stage identifier `k`.
        stage_id: StageId,
        /// Hosted stage SPARTA layout fingerprint (`layouts[k]`).
        layout: [u8; 32],
        /// Effective compute device.
        device: String,
        /// Hosted FP32 parameter elements on stage `k`.
        parameters: usize,
        /// Owner version at startup.
        owner_version: u64,
        /// Hosted stage watermark at startup.
        stage_stamp: StageStamp,
        /// Live `Normal` peers observed on stage `k` (including self).
        live_stage_normals: usize,
        /// Local maximum active activation leases.
        max_active_leases: u16,
        /// Local activation byte ceiling.
        max_activation_bytes: u64,
        /// Physical corpus document count (present on stage 0 only).
        documents: Option<usize>,
        /// Preparation timings.
        timings: String,
    },
    /// Single-stage checkpoint fetched from a trusted Observer and installed into a Partial owner.
    StageBootstrapped {
        /// Source checkpoint server identity.
        source: PeerId,
        /// Verified snapshot root digest.
        snapshot_id: Digest,
        /// Installed stage identifier `k`.
        stage_id: StageId,
        /// Installed stage applied SPARTA round.
        stage_round: u64,
        /// Installed stage parameter version.
        param_version: u64,
        /// Installed image owner version.
        owner_version: u64,
    },
    /// Periodic or final pipeline execution metrics (driver, worker, or fallback).
    PipelineReport {
        /// Role label (`driver`, `worker`, or `fallback`).
        role: String,
        /// Local confirmed step count.
        step: usize,
        /// Total attempts initiated or admitted.
        attempts: u64,
        /// Attempts that reached `Prepared`.
        prepared: u64,
        /// Attempts that committed locally.
        local_commits: u64,
        /// Confirmed end-to-end chains (driver).
        confirmed_chains: u64,
        /// Attempts failing after `Commit` transmission (`commit_unknown`).
        unknown_decisions: u64,
        /// Attempts aborted prior to `Commit`.
        aborts: u64,
        /// Configured microbatch count `M`.
        micros: u16,
        /// Last negotiated microbatch window `W`.
        window: u16,
        /// Measured committed token throughput.
        tokens_per_second: f64,
        /// Mean cross-entropy loss over recent successful attempts (if any).
        mean_loss: Option<f64>,
        /// Total forward tensor wire bytes sent/received.
        forward_bytes: u64,
        /// Total backward tensor wire bytes sent/received.
        backward_bytes: u64,
    },
    /// Periodic pipeline lease, SENTINEL, and fallback health telemetry.
    PipelineHealth {
        /// Currently active activation leases.
        active_leases: u16,
        /// High-water mark of active activation leases.
        peak_leases: u16,
        /// Currently charged activation bytes.
        active_bytes: u64,
        /// High-water mark of charged activation bytes.
        peak_bytes: u64,
        /// Leases evicted on TTL expiry.
        ttl_evictions: u64,
        /// Cancelled attempts.
        cancellations: u64,
        /// Replay output hash mismatches.
        replay_mismatches: u64,
        /// Forward cuts rejected by Pipeline SENTINEL.
        sentinel_rejected_forward: u64,
        /// Backward cuts rejected by Pipeline SENTINEL.
        sentinel_rejected_backward: u64,
        /// Objective protocol strikes recorded.
        sentinel_strikes: u64,
        /// Signed org accusations emitted.
        sentinel_votes: u64,
    },
    /// Periodic or final Partial Trainer stage summary.
    PartialReport {
        /// Public peer identifier.
        peer: String,
        /// Hosted stage ID `k`.
        stage_id: StageId,
        /// Local committed steps.
        step: usize,
        /// Current owner version.
        owner_version: u64,
        /// Current stage parameter version.
        param_version: u64,
        /// Current applied SPARTA round on stage `k`.
        stage_round: u64,
        /// Unsynchronized local token credit on stage `k`.
        credit_tokens: u64,
        /// SPARTA attempts on stage `k`.
        attempts: usize,
        /// SPARTA applied rounds on stage `k`.
        applied: usize,
        /// SPARTA rounds with positive remote coverage.
        exchanges: usize,
        /// SPARTA codec payload bytes written.
        sent: u64,
        /// SPARTA raw FP32 bytes equivalent.
        raw: u64,
        /// Recent mean training CE loss (when known).
        train_loss: Option<f64>,
        /// Whether this is the unique terminal report.
        final_report: bool,
    },
    /// Per-attempt terminal participant evidence for mixed-local supervisor verification (P0-10).
    PipelineAttemptTerminal {
        /// Driver peer that originated the attempt.
        driver: PeerId,
        /// Driver attempt sequence number.
        attempt_seq: u64,
        /// Reporting participant peer.
        peer: PeerId,
        /// Contiguous stage interval `[first, end)` covered by this participant.
        interval: (StageId, StageId),
        /// Incoming edge digest (`None` for stage 0 driver).
        incoming_edge: Option<Digest>,
        /// Outgoing edge digest (`None` for terminal stage).
        outgoing_edge: Option<Digest>,
        /// Incoming `Commit` decision commitment received from parent (`None` on driver).
        incoming_decision: Option<Digest>,
        /// Outgoing `Commit` decision commitment sent to child (`None` on terminal stage).
        outgoing_decision: Option<Digest>,
        /// Exact owner-recorded SPARTA token credit (`batch * context` if updated Partial, else `0`).
        credit_tokens: u64,
        /// Whether this participant committed a live local update (`true` for Partial, `false` for Fallback).
        local_updated: bool,
        /// Whether upstream `Applied` receipt was written and ACKed cleanly (`true` on driver).
        applied_delivered: bool,
        /// Whether this participant is a Full Fallback replica (`true` => zero Partial credit).
        is_fallback: bool,
        /// Whether remote downstream state became uncertain after transmitting `Commit`.
        commit_unknown: bool,
    },
    /// Authoritative signal that a producer (Full or Fallback) finished its configured local steps
    /// (distinguishing local optimization completion from fallback idle-drain serving, P0-11).
    LocalTrainingDone {
        /// Reporting peer identifier.
        peer: PeerId,
        /// Completed local optimizer steps.
        steps: usize,
    },
    /// Guarded training attempt rejected atomically before mutating committed weights or AdamW (ADR 011 §12.1).
    StepRejected {
        /// Public peer identifier (`None` for Solo).
        peer: Option<PeerId>,
        /// Compatible training descriptor.
        run: RunId,
        /// Affected pipeline stage (when stage-scoped).
        stage: Option<StageId>,
        /// Monotonic attempt sequence number.
        attempt_seq: u64,
        /// Successful committed steps prior to this attempt.
        successful_steps: u64,
        /// Primary spike classification.
        reason: SpikeReasonCode,
        /// Specific triggering source.
        source: SpikeSourceCode,
        /// Observed finite mean cross-entropy loss (if finite).
        mean_loss: Option<f64>,
        /// Observed finite pre-clip global gradient norm (if finite).
        global_grad_norm: Option<f64>,
        /// Primary triggering finite scalar (if finite).
        observed: Option<f64>,
        /// Non-finite classification (when non-finite).
        non_finite_kind: Option<NonFiniteCode>,
        /// Rolling median baseline (when adaptive).
        median: Option<f64>,
        /// Rolling MAD baseline (when adaptive).
        mad: Option<f64>,
        /// Violated threshold (when applicable).
        threshold: Option<f64>,
        /// Component name (when component-scoped).
        component: Option<String>,
        /// Consecutive rejection streak count.
        consecutive_rejections: u32,
        /// Escalated recovery tier (`1`, `2`, or `3`).
        recovery_tier: u8,
        /// Exact provenance header (present on batch-owning driver).
        provenance: Option<ProvenanceReport>,
    },
    /// Bounded ordered provenance chunk for rejected batches exceeding inline preview limits (ADR 011 §12.2).
    RejectedBatchRows {
        /// Monotonic attempt sequence number matching [`Progress::StepRejected`].
        attempt_seq: u64,
        /// Zero-based chunk index.
        chunk_index: u32,
        /// `true` on the final chunk for this attempt.
        final_chunk: bool,
        /// Up to 512 ordered document occurrence records.
        rows: Vec<DocumentOccurrenceReport>,
    },
    /// Periodic or boundary-triggered component norm telemetry snapshot (ADR 011 §6.4–§6.5).
    ComponentNorms {
        /// Public peer identifier (`None` for Solo).
        peer: Option<PeerId>,
        /// Compatible training descriptor.
        run: RunId,
        /// Owner version at measurement time.
        owner_version: u64,
        /// Successful optimizer steps (`None` for Observers).
        successful_steps: Option<u64>,
        /// Component-level RMS and max-abs measurements.
        components: Vec<ComponentNormReport>,
    },
    /// Sustained slow multi-step architectural component growth warning (never rejects batches).
    ComponentDrift {
        /// Public peer identifier (`None` for Solo).
        peer: Option<PeerId>,
        /// Compatible training descriptor.
        run: RunId,
        /// Pipeline stage identifier.
        stage: StageId,
        /// Logical component name.
        component: String,
        /// Early-half window median RMS.
        previous_rms: f64,
        /// Late-half window median RMS.
        current_rms: f64,
        /// Growth ratio `current_rms / max(previous_rms, floor)`.
        growth_ratio: f64,
        /// Samples in the evaluated drift window.
        samples: usize,
    },
    /// Worker entered Tier 2 optimizer reset or Tier 3 weight healing.
    RecoveryStarted {
        /// Public peer identifier (`None` for Solo).
        peer: Option<PeerId>,
        /// Recovery tier (`2` or `3`).
        tier: u8,
        /// Monotonic recovery generation.
        recovery_generation: u64,
        /// Lifetime recoveries consumed including this one.
        recoveries_used: u32,
        /// Configured lifetime recovery cap.
        max_recoveries: u32,
        /// Triggering violation reason.
        reason: SpikeReasonCode,
    },
    /// Intermediate progress during Tier 3 healing (Observer fetch or SPARTA partition coverage).
    RecoveryProgress {
        /// Public peer identifier (`None` for Solo).
        peer: Option<PeerId>,
        /// Monotonic recovery generation.
        recovery_generation: u64,
        /// Hosted stage identifier (when per-stage).
        stage: Option<StageId>,
        /// Active recovery source.
        source: RecoverySource,
        /// Completed required partition residue bits.
        completed_partitions: u32,
        /// Total required partition residue bits.
        required_partitions: u32,
        /// Unsynchronized token credit discarded by replacement.
        discarded_credit: u64,
    },
    /// Worker completed Tier 2 or Tier 3 recovery and resumed in `Stabilizing`.
    RecoveryCompleted {
        /// Public peer identifier (`None` for Solo).
        peer: Option<PeerId>,
        /// Monotonic recovery generation.
        recovery_generation: u64,
        /// Recovery source that succeeded.
        source: RecoverySource,
        /// Post-recovery monotonic owner version.
        owner_version: u64,
        /// Post-recovery optimizer generation.
        optimizer_generation: u64,
        /// Initial ramped learning rate for the next healthy commit.
        effective_lr: f64,
    },
    /// Worker recovery failed closed.
    RecoveryFailed {
        /// Public peer identifier (`None` for Solo).
        peer: Option<PeerId>,
        /// Monotonic recovery generation.
        recovery_generation: u64,
        /// Lifetime recoveries consumed.
        recoveries_used: u32,
        /// Typed terminal cause.
        cause: RecoveryFailureCode,
    },
    /// Effective training document exclusion filter changed (local or quorum quarantine).
    QuarantineChanged {
        /// Content-addressed corpus identity.
        corpus_id: Digest,
        /// Monotonic filter revision.
        revision: u64,
        /// Canonical BLAKE3 filter digest.
        filter_digest: Digest,
        /// Active locally excluded rows.
        local_rows: usize,
        /// Active quorum-excluded remote rows.
        quorum_rows: usize,
        /// Eligible rows suppressed by anti-starvation or capacity limits.
        suppressed_rows: usize,
        /// Whether local or remote projection capacity is saturated.
        saturated: bool,
    },
}
