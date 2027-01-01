//! Consensus-free Sans-I/O state machines for P2P SPARTA training.
//!
//! All modules in [`protocol`](self) operate without I/O using caller-supplied
//! monotonic [`Duration`](std::time::Duration) timestamps and authenticated
//! messages:
//!
//! - [`progress`]: Single-stage `StageProgress` gossip table and round triggers.
//! - [`matchmaking`]: Ephemeral 1-round group formation and bandwidth allocation.
//! - [`all_reduce`]: Sender transitions, contribution evidence and buffer sizes.
//! - [`scheduling`]: Sample-weighted round triggering and token accounting.
//! - [`sentinel`]: SENTINEL anomaly gating and eventually consistent ban voting.
//! - [`ledger`]: Post-SENTINEL attested contribution ledger CRDT.
//! - [`observer`]: Authenticated `observer/<peer>` directory CRDT.
//! - [`boundary`]: Authenticated `agora/boundary/2` checkpoint request/reply protocol.
//! - [`pipeline`]: Authenticated `agora/pipeline/1` forward/backward/commit protocol.
//! - [`pipeline_directory`]: Authenticated `pipeline/<peer>` directory CRDT and route ranking.
//! - [`pipeline_sentinel`]: Pipeline SENTINEL activation/gradient anomaly gating.
//! - [`peer_score`]: Pure Sans-I/O GossipSub v1.1 local peer scoring and BitTorrent choking (ADR 012).
//! - [`commitment`]: Canonical Merkle snapshot roots, `ChunkCommitment v1`, transcripts, and `Proof3` equivocation verification (ADR 012).
//! - [`doc_projection`]: ACI document projection, 7-prefix `/3` schema codecs, paged checkpoint handoff, pre-insert admission gate, and bounded indirect fetch coordinator (ADR 012).

pub mod all_reduce;
pub mod authority;
pub mod boundary;
pub mod commitment;
pub mod doc_projection;
pub mod ledger;
pub mod matchmaking;
pub mod observer;
pub mod peer_score;
pub mod pipeline;
pub mod pipeline_directory;
pub mod pipeline_sentinel;
pub mod progress;
pub mod quarantine;
pub mod scheduling;
pub mod sentinel;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

/// A peer's 32-byte public identity.
pub type PeerId = [u8; 32];

/// A 32-byte digest identifying a compatible training run.
pub type RunId = [u8; 32];

/// A 16-byte random identifier scoped to a single ephemeral AllReduce group.
pub type GroupId = [u8; 16];

/// Maximum number of participants in a single ephemeral averaging group.
pub const MAX_PEERS: usize = 256;

/// Role of a participant during ephemeral SPARTA AllReduce rounds.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum AveragingMode {
    /// Full participant: contributes snapshots, receives averaged chunks, and
    /// acts as a bandwidth-proportional reducer (and eligible ephemeral matchmaker).
    Normal,
    /// Client participant (e.g. Ghost warmup): sends and receives chunks with
    /// zero reducer allocation (`peer_fraction = 0.0`) and never acts as matchmaker.
    Client,
    /// Read-only CPU observer: follows trainer-led SPARTA rounds as an optional
    /// zero-weight receiver without reducing, leading, or skewing averages.
    Observer,
}

/// Checks whether `size` is a supported group size (`1..=MAX_PEERS`).
///
/// Singleton size `1` is valid in consensus-free mode (trains locally without
/// AllReduce until peers arrive).
///
/// # Errors
///
/// Returns an error if `size` is zero or exceeds [`MAX_PEERS`].
pub fn check_size(size: usize) -> Result<()> {
    ensure!(
        (1..=MAX_PEERS).contains(&size),
        "cluster size must be 1..={MAX_PEERS}"
    );
    Ok(())
}
