//! Train a local model, optionally exchanging sparse updates with peers.
//!
//! Run a [`TrainingConfig`] with a callback to observe [`Progress`]. The
//! caller supplies an invite directly and decides how to share its own.

mod progress;
pub use progress::{Progress, RoundOutcome};
pub use server::runtime::{Participation, TrainingConfig};

pub mod all_reduce {
    //! Application packet framing above the partitioned reduction.
    pub mod partition;
}
pub mod averaging {
    //! Asynchronous snapshot exchange.
    pub mod state_averager_sparta;
}
pub mod optimization {
    //! Local optimizer work between sparse exchanges.
    pub mod optimizer_sparta_async_nstep;
}
pub mod server {
    //! Each participant runs the same peer runtime.
    pub mod descriptor;
    pub mod device;
    pub(crate) mod owner;
    pub mod runtime;
}
