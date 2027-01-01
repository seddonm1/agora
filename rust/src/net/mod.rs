//! Peer discovery, ephemeral matchmaking, and fault-tolerant partitioned AllReduce.
//!
//! - [`Transport`] owns the process-wide Iroh endpoint, router, gossip engine,
//!   and shared `MemoryLookup`.
//! - [`StageSession`] drives per-stage `StageProgress` gossip, ephemeral 1-round
//!   matchmaking, and fault-tolerant chunked AllReduce over `agora/sparta/3`.
//! - [`protocol`] exposes the pure Sans-I/O state machines for virtual-clock testing.
//! - [`io`] defines the transport-agnostic [`io::PeerNet`], [`io::SendHalf`], and
//!   [`io::RecvHalf`] traits shared by Iroh and [`sim`].
//! - [`sim`] provides a deterministic virtual-time simulator driving the exact
//!   production matchmaking, AllReduce, `ByteBudget`, `SentinelGate`, and `BanTable`
//!   code with seeded fault injection.

pub mod protocol;
pub mod relay;
pub mod sim;
mod transport;

pub use iroh::RelayUrl;
pub use protocol::boundary::BOUNDARY_ALPN;
pub use protocol::pipeline::PIPELINE_ALPN;
pub use relay::RelayServer;
pub use transport::io;
#[doc(inline)]
pub use transport::{
    AcceptedRound, AllReduceOutput, ArtifactPermit, BlobPinGuard, BoundaryCatalog, BoundaryLimits,
    BoundaryService, ExpectedBoundary, FrozenArtifact, GroupOffer, Invite, OfferStaleError,
    PersistentOrgHealth, PersistentV3Config, PersistentV3Replica, PublishFenceToken,
    PublishFencedError, RepairProjectionReport, SPARTA_ALPN, SelectedSnapshot, SharedCatalog,
    StageBlob, StageHealth, StageSession, StateOrigin, TransferStats, Transport, TransportOptions,
    VerifiedDownload, VerifiedFull, shared_catalog,
};
pub(crate) use transport::{
    FetchRetryKind, VerifiedDownloadRich, VerifiedStageInstall,
    org_store::{derive_namespace_secret, validate_state_dir_path as transport_validate_state_dir},
    pipeline as transport_pipeline, transport_backoff_sleep, transport_boundary_build,
    transport_fetch_error_kind,
};

#[cfg(feature = "test-hooks")]
pub use transport::test_hooks;

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) use transport::org_store::unix_impl::{signer_files, veto_files};
