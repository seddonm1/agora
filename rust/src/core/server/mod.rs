//! Each participant runs a peer trainer or CPU Full Observer runtime.
pub mod bootstrap;
pub mod custody;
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
