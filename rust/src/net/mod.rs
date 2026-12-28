//! Peer discovery, ephemeral matchmaking, and fault-tolerant partitioned AllReduce.
//!
//! - [`Transport`] owns the process-wide Iroh endpoint, router, gossip engine,
//!   and shared `MemoryLookup`.
//! - [`StageSession`] drives per-stage `StageProgress` gossip, ephemeral 1-round
//!   matchmaking, and fault-tolerant chunked AllReduce over `agora/sparta/2`.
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
pub use relay::RelayServer;
pub use transport::io;
#[doc(inline)]
pub use transport::{
    AcceptedRound, AllReduceOutput, GroupOffer, Invite, SPARTA_ALPN, StageSession, TransferStats,
    Transport, TransportOptions,
};

#[cfg(feature = "test-hooks")]
pub use transport::test_hooks;
