//! Structured, serializable observations. Public tickets are restricted to direct runs.
use crate::{
    models::spec::{Digest, ImageStamp},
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
}
