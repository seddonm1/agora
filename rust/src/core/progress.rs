//! Structured, serializable observations. Public tickets are restricted to direct runs.
use crate::net::{
    TransferStats,
    protocol::{GroupId, PeerId, RunId},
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
    /// Initial validation and observed membership.
    Started {
        /// Full identity, or solo.
        name: String,
        /// Compatible training descriptor.
        run: RunId,
        /// Primary stage-0 layout identity.
        layout: [u8; 32],
        /// Number of logical pipeline stages.
        stages: u16,
        /// Effective backend.
        device: String,
        /// Visible peers including self.
        peers: usize,
        /// Live FP32 elements.
        parameters: usize,
        /// Physical corpus rows.
        documents: usize,
        /// Mean held-out loss.
        validation_loss: f64,
        /// Preparation timings.
        timings: String,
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
        /// Match attempts.
        attempts: usize,
        /// Applied rounds including local-only updates.
        applied: usize,
        /// Rounds with positive remote coverage.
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
        /// Actual selector.
        round: u64,
        /// Accepted group if any.
        group: Option<GroupId>,
        /// Sorted roster.
        roster: Vec<PeerId>,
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
