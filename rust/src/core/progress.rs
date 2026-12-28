//! Structured, serializable observations. Public tickets are restricted to direct runs.
use crate::{
    models::spec::{Digest, ImageStamp, StageId, StageStamp},
    net::{
        TransferStats,
        protocol::{AveragingMode, GroupId, PeerId, RunId},
    },
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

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
}
