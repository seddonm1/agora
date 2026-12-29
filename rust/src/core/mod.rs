//! Train a local model, optionally exchanging sparse updates with peers across
//! one or more pipeline stages, or observe a cluster on CPU and serve immutable
//! streaming checkpoints.
//!
//! Run a [`TrainingConfig`] or [`ObserverConfig`] with a callback to observe
//! [`Progress`]. The caller supplies an invite directly and decides how to share
//! its own.

mod progress;
pub use optimization::spike_guard::{
    ComponentDriftMonitor, ComponentObservation, DriftWarning, GlobalObservation, GuardDecision,
    GuardViolation, NonFiniteKind, SpikeGuard, SpikeGuardConfig, SpikeReason, SpikeSource,
};
pub use progress::{
    ComponentNormReport, DocumentOccurrenceReport, NonFiniteCode, Progress, ProvenanceReport,
    RecoveryFailureCode, RecoverySource, RoundOutcome, SpikeReasonCode, SpikeSourceCode,
};
pub use server::{
    bootstrap::BootstrapFromObserver,
    descriptor::{RunIdentity, RunInputs, RunPlanV1},
    observer::{ObserverConfig, ObserverOptions},
    partial::{PipelineOptions, PipelineRole},
    recovery::{
        LocalEvidence, LocalQuarantine, PartitionCoverage, RecoveryAction, RecoveryConfig,
        RecoveryController, WorkerHealth,
    },
    runtime::{Participation, TrainOptions, TrainingConfig},
    safety::{
        ComponentMonitoringConfig, ObserverSafetyOptions, QuarantineProjectionConfig,
        RecoveryObserverConfig, TrainingSafetyOptions,
    },
};

#[cfg(feature = "test-hooks")]
pub use server::owner::test_faults;

pub mod all_reduce {
    //! Application packet framing above the partitioned reduction.
    pub mod partition;
}
pub mod averaging {
    //! Asynchronous multi-stage snapshot exchange.
    pub(crate) mod coordinator;
    pub mod state_averager_sparta;
}
pub mod optimization {
    //! Local optimizer work between sparse exchanges.
    pub(crate) mod guarded_adamw;
    pub mod optimizer_sparta_async_nstep;
    pub mod spike_guard;
}
pub mod server {
    //! Each participant runs a peer trainer or CPU Full Observer runtime.
    pub mod bootstrap;
    pub mod descriptor;
    pub mod device;
    pub(crate) mod healing;
    pub mod observer;
    pub(crate) mod owner;
    pub mod partial;
    pub mod recovery;
    pub mod runtime;
    pub mod safety;
    pub(crate) mod snapshot;
    pub(crate) mod stage_worker;
}
