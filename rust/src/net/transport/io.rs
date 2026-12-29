//! Transport-agnostic capability traits for bidirectional streams, membership,
//! CPU execution, and organization governance.
//!
//! Splits side effects into small, statically dispatched traits so Phase 1
//! SPARTA, Phase 2 Observer checkpoint streaming, Phase 3 Partial Trainer RPCs,
//! and the deterministic simulator ([`crate::net::sim`]) share the exact same
//! production orchestration code with zero dynamic dispatch.

use std::{collections::BTreeSet, future::Future, sync::Arc};

use anyhow::Result;
use iroh::endpoint::{RecvStream, SendStream, VarInt};
use tokio::sync::watch;

use super::{budget::ByteBudget, streams::SpartaDispatcher};
use crate::{
    core::server::stage_worker::AttemptCancel,
    data::{CorpusId, DocumentCoordinate},
    models::spec::{Digest, StageId},
    net::protocol::{
        AveragingMode, GroupId, PeerId, RunId,
        ledger::{ReceiptAttestation, WorkReceipt},
        matchmaking::RoundLimits,
        observer::{DocOrder, ObserverFact, ObserverRecordV1},
        pipeline::{Control as PipelineControl, OpenBody as PipelineOpenBody},
        pipeline_directory::{PipelineFact, PipelineRecordV1, RoutePin},
        quarantine::QuarantineVote,
        scheduling::Remotes,
        sentinel::Accusation,
    },
};

/// Send half of an ordered, reliable byte stream with QUIC-style half-close and reset.
pub trait SendHalf: Send + 'static {
    /// Writes a possibly partial chunk. Cancelling a pending call accepts no bytes.
    fn write(&mut self, buf: &[u8]) -> impl Future<Output = Result<usize>> + Send;

    /// Writes the entire `buf`. Cancellation can leave a prefix sent.
    fn write_all(&mut self, mut buf: &[u8]) -> impl Future<Output = Result<()>> + Send {
        async move {
            while !buf.is_empty() {
                let n = self.write(buf).await?;
                anyhow::ensure!(n > 0, "short write");
                buf = &buf[n..];
            }
            Ok(())
        }
    }

    /// Signals a clean end-of-stream (`FIN`) to the remote receiver.
    ///
    /// Calling `finish()` more than once or after `reset()` returns an error.
    fn finish(&mut self) -> Result<()>;

    /// Waits until the remote receiver acknowledges `FIN` (`Ok(None)`) or stops
    /// reading abnormally with a QUIC application error code (`Ok(Some(code))`).
    /// Acknowledgement does not require the application to read EOF. A local
    /// reset abandons the transmission, so do not wait for a FIN after reset.
    fn stopped(&mut self) -> impl Future<Output = Result<Option<u64>>> + Send;

    /// Aborts the send half immediately with a QUIC application error code.
    /// Best effort on closed streams. Codes saturate at the QUIC 62-bit limit.
    fn reset(&mut self, code: u64);
}

/// Receive half of an ordered, reliable byte stream with QUIC-style EOF and stop.
pub trait RecvHalf: Send + 'static {
    /// Reads up to `buf.len()` bytes, returning `Ok(None)` on clean remote `FIN`.
    /// A cancelled pending call consumes no bytes.
    fn read(&mut self, buf: &mut [u8]) -> impl Future<Output = Result<Option<usize>>> + Send;

    /// Reads exactly `buf.len()` bytes, failing on premature EOF or stream reset.
    /// Cancellation can leave a prefix consumed.
    fn read_exact(&mut self, mut buf: &mut [u8]) -> impl Future<Output = Result<()>> + Send {
        async move {
            while !buf.is_empty() {
                let Some(n) = self.read(buf).await? else {
                    anyhow::bail!("unexpected end of stream");
                };
                anyhow::ensure!(n > 0, "zero-byte read");
                buf = &mut buf[n..];
            }
            Ok(())
        }
    }

    /// Aborts reading immediately and notifies the remote sender with a QUIC error code.
    /// Best effort on closed streams. Codes saturate at the QUIC 62-bit limit.
    fn stop(&mut self, code: u64);
}

/// Change notification handle for live stage membership updates.
///
/// Callers arm `mark_unchanged()` before inspecting membership so concurrent
/// updates cannot be missed before awaiting `changed()`.
pub trait MembershipWatch: Clone + Send + 'static {
    /// Marks the currently observed revision as seen.
    fn mark_unchanged(&mut self);

    /// Waits for the next membership revision, returning `false` if closed.
    fn changed(&mut self) -> impl Future<Output = bool> + Send;
}

impl<T: Send + Sync + 'static> MembershipWatch for watch::Receiver<T> {
    fn mark_unchanged(&mut self) {
        watch::Receiver::mark_unchanged(self);
    }

    async fn changed(&mut self) -> bool {
        watch::Receiver::changed(self).await.is_ok()
    }
}

/// Capability for opening authenticated bidirectional streams to peers.
///
/// Reusable across SPARTA AllReduce, Observer checkpoints, and Partial pipeline RPCs.
pub trait StreamTransport: Clone + Send + Sync + 'static {
    /// Send half type for bidirectional peer streams.
    type Send: SendHalf;
    /// Receive half type for bidirectional peer streams.
    type Recv: RecvHalf;

    /// Local authenticated peer identity.
    fn peer_id(&self) -> PeerId;

    /// Opens a bidirectional stream to `peer`.
    fn open_bi(
        &self,
        peer: PeerId,
    ) -> impl Future<Output = Result<(Self::Send, Self::Recv)>> + Send;
}

/// Capability for observing live stage membership and seek announcements.
pub trait Membership: Clone + Send + Sync + 'static {
    /// Watch handle firing on every progress, health, expiry, or ban change.
    type Watch: MembershipWatch;

    /// Local averaging mode (`Normal`, `Client`, or `Observer`).
    fn local_mode(&self) -> AveragingMode;

    /// Snapshot of currently live, eligible, non-banned remote trainers and seeks.
    fn remotes(&self) -> Remotes;

    /// Live compatible non-banned Observer receiver peer IDs.
    fn live_observers(&self) -> BTreeSet<PeerId> {
        self.remotes().observers
    }

    /// Clones a watch handle that wakes whenever `remotes()` changes.
    fn membership_watch(&self) -> Self::Watch;

    /// Optional pre-verified local cohort for round 1 (empty outside `--local`).
    fn local_cohort(&self, round: u64) -> Option<BTreeSet<PeerId>> {
        let _ = round;
        None
    }
}

/// Capability for executing pure CPU codec/scoring jobs under the transport budget.
///
/// Production dispatches to a bounded blocking pool; deterministic simulation
/// runs in-thread under the same workspace lease so execution order is reproducible.
pub trait CpuExecutor: Clone + Send + Sync + 'static {
    /// Runs a pure CPU closure under the transport's workspace reservation.
    fn run_cpu<T: Send + 'static>(
        &self,
        job: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> impl Future<Output = Result<T>> + Send;
}

/// Capability for cluster-wide organization ban voting, enforcement, and
/// post-SENTINEL work-ledger publication.
pub trait Organization: Clone + Send + Sync + 'static {
    /// Returns `true` if `peer` is banned via organization vote quorum.
    fn is_banned(&self, peer: &PeerId) -> bool;

    /// Records and broadcasts a signed SENTINEL accusation on the organization layer.
    fn accuse(&self, acc: Accusation);

    /// Publishes a reducer-signed post-SENTINEL [`WorkReceipt`].
    fn record_work_receipt(&self, receipt: WorkReceipt);

    /// Publishes a receiver-signed [`ReceiptAttestation`] after receiver-side SENTINEL acceptance.
    fn attest_work_receipt(&self, attestation: ReceiptAttestation);
}

/// Capability for publishing and observing organization-wide document quarantine votes
/// (ADR 011 §10–11).
pub trait QuarantineOrg: Organization {
    /// Watch handle waking whenever projected quarantine votes or ban eligibility change.
    type QuarantineWatch: MembershipWatch;

    /// Clones a watch handle that wakes whenever quarantine state or bans change.
    fn quarantine_watch(&self) -> Self::QuarantineWatch;

    /// Publishes an author-bound [`QuarantineVote`] through the bounded org-doc queue.
    fn publish_quarantine_vote(&self, vote: QuarantineVote) -> Result<()>;

    /// Returns deterministically ordered qualifying remote exclusions for `corpus`,
    /// lazily excluding self-authored and banned-peer votes and capped by `limit`.
    fn quarantine_snapshot(
        &self,
        corpus: CorpusId,
        quorum: usize,
        limit: usize,
    ) -> Vec<DocumentCoordinate>;
}

/// Capability for observing and publishing `observer/<peer>` directory records.
pub trait ObserverOrg: Organization {
    /// Watch handle waking whenever the Observer directory or ban table changes.
    type DirWatch: MembershipWatch;

    /// Clones a directory change watch.
    fn directory_watch(&self) -> Self::DirWatch;

    /// Looks up the latest verified [`ObserverFact`] for `peer`.
    fn observer(&self, peer: PeerId) -> Option<ObserverFact>;

    /// Publishes an `observer/<peer>` record with local acknowledgement of its [`DocOrder`].
    fn publish_observer(
        &self,
        row: ObserverRecordV1,
    ) -> impl Future<Output = Result<DocOrder>> + Send;
}

/// Capability for observing and publishing `pipeline/<peer>` directory records (ADR 008 §10).
pub trait PipelineOrg: Organization {
    /// Watch handle waking whenever the pipeline directory or ban table changes.
    type RouteWatch: MembershipWatch;

    /// Clones a route/ban change watch handle.
    fn route_watch(&self) -> Self::RouteWatch;

    /// Returns all currently eligible [`PipelineFact`]s for `(run_id, stage_id)`.
    fn routes(&self, run_id: RunId, stage_id: StageId) -> Vec<PipelineFact>;

    /// Looks up the latest verified [`PipelineFact`] for `peer`.
    fn pipeline_fact(&self, peer: PeerId) -> Option<PipelineFact>;

    /// Unified eligibility check (online + wall-clock + monotonic freshness, P2-2).
    fn is_eligible(&self, peer: PeerId) -> bool;

    /// Atomically acquires a pin reference capturing `peer`'s current revocation generation (P0-5).
    fn acquire_pin(&self, peer: PeerId) -> Option<RoutePin>;

    /// Atomically verifies ban, freshness, `online`, and full `matches_run(...)` compatibility
    /// before acquiring a [`RoutePin`] and returning the exact pinned [`PipelineFact`] (P0-5).
    fn acquire_pin_eligible(
        &self,
        peer: PeerId,
        run_id: RunId,
        pipeline_digest: Digest,
        stage_count: u16,
        limits: RoundLimits,
    ) -> Option<(RoutePin, PipelineFact)>;

    /// Releases a previously acquired pin reference on `peer` (P0-5).
    fn release_pin(&self, peer: PeerId);

    /// Publishes a `pipeline/<peer>` record with local acknowledgement of its [`DocOrder`].
    fn publish_pipeline(
        &self,
        row: PipelineRecordV1,
    ) -> impl Future<Output = Result<DocOrder>> + Send;
}

/// Boxed future returned by [`PipelineNet::open_pinned`] to avoid recursive opaque-type cycles.
pub(crate) type OpenPinnedFuture<'a, S, R> =
    std::pin::Pin<Box<dyn Future<Output = Result<(S, R)>> + Send + 'a>>;

/// Composite statically dispatched capability driving `agora/pipeline/1` RPCs identically
/// over real Iroh QUIC (`IrohPipelineNet`) and virtual-time DST (`SimPipelineNet`).
pub(crate) trait PipelineNet: StreamTransport + PipelineOrg {
    /// Monotonic elapsed duration on this endpoint's clock.
    fn now(&self) -> std::time::Duration;

    /// Current Unix wall-clock timestamp in microseconds (for docs freshness checks).
    fn now_unix_us(&self) -> u64;

    /// Shared 14-lane process byte budget.
    fn budget(&self) -> &ByteBudget;

    /// Local transport process incarnation.
    fn incarnation(&self) -> u64;

    /// Mints the next strictly increasing positive edge sequence for outbound `Open`.
    fn next_edge_seq(&self) -> Result<u64>;

    /// Signs a driver intent digest `H("intent", ...)` using the local Ed25519 endpoint key.
    fn sign_intent(&self, intent_hash: Digest) -> Result<[[u8; 32]; 2]>;

    /// Verifies an Ed25519 driver signature against `driver`'s public key.
    fn verify_intent(&self, driver: PeerId, intent_hash: Digest, sig: [[u8; 32]; 2]) -> Result<()>;

    /// Signs `body` into an invite-authenticated [`PipelineControl::Open`].
    fn sign_open(&self, body: PipelineOpenBody) -> Result<PipelineControl>;

    /// Verifies an incoming [`PipelineControl::Open`] MAC proof and peer identities for explicit
    /// wire version (`1` for `/1`, `2` for guarded `/2`).
    fn check_open_version(
        &self,
        remote: PeerId,
        open: &PipelineControl,
        version: u8,
    ) -> Result<Digest>;

    /// Verifies that `pin` is still authorized (not banned, not withdrawn/evicted, matching
    /// epoch and revocation generation — P0-5).
    fn check_pin(&self, pin: &RoutePin) -> bool;

    /// Registers an active attempt's cancellation latch + owner waker against pinned `peer`
    /// so directory withdrawal, update, eviction, or ban IMMEDIATELY cancels and wakes the
    /// active attempt (P0-5).
    fn register_pin_cancel(
        &self,
        peer: PeerId,
        cancel: AttemptCancel,
        wake: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> u64;

    /// Unregisters a previously registered pin cancellation latch for `peer`.
    fn unregister_pin_cancel(&self, peer: PeerId, reg_id: u64);

    /// Atomic linearization check immediately prior to irreversible local `AdamW::step()` or
    /// downstream `Commit` transmission (P0-4):
    /// acquires locks in ADR order (`commit_lock` -> `active_generations` -> `service` -> `org`
    /// -> `cancel.permit`), validates active stage generation, direct external stop, effective
    /// attempt + writer-grace deadline, active service epoch, bans, and EVERY direct [`RoutePin`]
    /// (parent + driver + child), transitions `cancel`'s permit `Pending -> Committing` when
    /// `commit_now` is `true`, drops global transport locks, and executes `on_authorized` while
    /// STILL holding the generation's mutation fence (`commit_lock`)!
    #[allow(clippy::too_many_arguments)]
    fn authorize_commit_atomic(
        &self,
        pins: &[RoutePin],
        service_epoch: Option<u64>,
        active_stage: Option<(RunId, StageId, u64)>,
        deadline: tokio::time::Instant,
        writer_deadline: Option<tokio::time::Instant>,
        stop: &tokio_util::sync::CancellationToken,
        cancel: &AttemptCancel,
        commit_now: bool,
        on_authorized: &mut (dyn FnMut() -> Result<()> + Send),
    ) -> Result<()>;

    /// Opens an `agora/pipeline/1` stream to the explicitly pinned route target.
    fn open_pinned<'a>(
        &'a self,
        pin: &'a RoutePin,
        address: &'a [u8],
    ) -> OpenPinnedFuture<'a, Self::Send, Self::Recv> {
        self.open_pinned_with_alpn(pin, address, crate::net::protocol::pipeline::PIPELINE_ALPN)
    }

    /// Opens a pipeline stream with explicit ALPN (`agora/pipeline/1` or guarded `agora/pipeline/2`)
    /// to the explicitly pinned route target.
    fn open_pinned_with_alpn<'a>(
        &'a self,
        pin: &'a RoutePin,
        address: &'a [u8],
        alpn: &'static [u8],
    ) -> OpenPinnedFuture<'a, Self::Send, Self::Recv>;
}

/// Capability for bounded synchronous file I/O off Tokio async workers (or inline in DST).
pub trait BoundaryIo: Clone + Send + Sync + 'static {
    /// Executes a bounded blocking file operation.
    fn run<T: Send + 'static>(
        &self,
        job: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> impl Future<Output = Result<T>> + Send;
}

/// Composite stage-scoped network handle driving SPARTA matchmaking and AllReduce.
pub trait PeerNet: StreamTransport + Membership + CpuExecutor + Organization {
    /// Generates a fresh 16-byte ephemeral group identifier.
    ///
    /// Required on every implementation so deterministic simulators cannot
    /// accidentally fall back to OS entropy.
    fn next_group_id(&self) -> GroupId;
}

/// Internal accessor attaching the crate-private [`SpartaDispatcher`] to a [`PeerNet`].
pub(crate) trait SpartaNet: PeerNet {
    /// Blocking-worker test barriers are inapplicable to inline simulation jobs.
    #[cfg(feature = "test-hooks")]
    const BLOCKING_CPU: bool = false;

    /// Whether this stage may still commit validation results.
    fn is_active(&self) -> bool {
        !self.dispatcher().stop.is_cancelled()
    }

    /// Shared stream dispatcher, byte budget, and route registries for this endpoint.
    fn dispatcher(&self) -> &Arc<SpartaDispatcher<Self::Send, Self::Recv>>;
}

/// Thin [`SendHalf`] wrapper around `iroh::endpoint::SendStream`.
pub struct IrohSend(pub SendStream);

impl SendHalf for IrohSend {
    async fn write(&mut self, buf: &[u8]) -> Result<usize> {
        Ok(self.0.write(buf).await?)
    }

    async fn write_all(&mut self, buf: &[u8]) -> Result<()> {
        Ok(self.0.write_all(buf).await?)
    }

    fn finish(&mut self) -> Result<()> {
        Ok(self.0.finish()?)
    }

    async fn stopped(&mut self) -> Result<Option<u64>> {
        Ok(self.0.stopped().await?.map(VarInt::into_inner))
    }

    fn reset(&mut self, code: u64) {
        let code = VarInt::from_u64(code).unwrap_or(VarInt::MAX);
        let _ = self.0.reset(code);
    }
}

/// Thin [`RecvHalf`] wrapper around `iroh::endpoint::RecvStream`.
pub struct IrohRecv(pub RecvStream);

impl RecvHalf for IrohRecv {
    async fn read(&mut self, buf: &mut [u8]) -> Result<Option<usize>> {
        Ok(self.0.read(buf).await?)
    }

    async fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        Ok(self.0.read_exact(buf).await?)
    }

    fn stop(&mut self, code: u64) {
        let code = VarInt::from_u64(code).unwrap_or(VarInt::MAX);
        let _ = self.0.stop(code);
    }
}
