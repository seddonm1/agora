//! Bounded `agora/boundary/2` checkpoint serving and fetching over [`StreamTransport`].
//!
//! Runs identically over real Iroh QUIC (`BOUNDARY_ALPN`) and over the deterministic
//! virtual-time simulator (`SimBoundaryNet`), enforcing invite-keyed request proofs,
//! live bans, non-queuing bulk admission (max 2 concurrent readers, 1 per peer),
//! rate-limited egress that pauses under SPARTA accumulator pressure, and strict
//! client-side local expectation verification before transactional installation.

use std::{
    collections::{BTreeSet, HashSet},
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use iroh::{
    EndpointAddr,
    endpoint::{Connection, VarInt},
    protocol::{AcceptError, ProtocolHandler},
};
use tokio::{
    sync::watch,
    time::{Instant, sleep, timeout, timeout_at},
};
use tokio_util::{sync::CancellationToken, task::TaskTracker};

use super::{
    budget::{ByteBudget, Lane, Leased},
    io::{BoundaryIo, IrohRecv, IrohSend, ObserverOrg, RecvHalf, SendHalf, StreamTransport},
};
use crate::{
    core::all_reduce::partition::DEFAULT_CHUNK_ELEMS,
    models::{
        pipeline::Pipeline,
        spec::{Digest, ImageStamp, LoadScope, StageId, StageStamp},
    },
    net::protocol::{
        PeerId, RunId,
        boundary::{
            BoundaryReply, BoundaryRequest, MAX_BOUNDARY_CONTROL_BYTES, MAX_FULL_MANIFEST_BYTES,
            RESET_BANNED, RESET_CANCEL, RESET_OVERLOAD, RESET_PROTOCOL, RequestBody,
            STAGE_INDEX_ENTRY_BYTES, SnapshotMeta, StageIndexEntry, compute_snapshot_id,
            decode_control_body, encode_control, expected_raw_stage_stream_len,
        },
        observer::ObserverFact,
    },
    tch::{
        WireCodec, WirePrecision,
        boundary::{BoundaryReader, FullBoundaryManifest, ValidatedBoundary, ValidatedBoundarySet},
    },
};

/// Block size for boundary bulk streaming (64 KiB).
pub(crate) const BOUNDARY_BLOCK_BYTES: usize = 64 * 1024;
/// Maximum concurrent outbound checkpoint downloads served by one node.
pub const MAX_BOUNDARY_SERVERS: usize = 2;
/// Maximum retained artifact generations (active + retiring pinned).
pub const MAX_ARTIFACT_GENERATIONS: usize = 2;
/// Default boundary egress cap (8 MiB/s).
pub const DEFAULT_BOUNDARY_BYTES_PER_SEC: u64 = 8 * 1024 * 1024;

/// Operational deadlines and egress throttling for `agora/boundary/2`.
#[derive(Clone, Copy, Debug)]
pub struct BoundaryLimits {
    /// Opening/request timeout (default 3s).
    pub opening: Duration,
    /// Per-direction idle progress timeout (default 10s).
    pub idle: Duration,
    /// Absolute serving cap (default 600s).
    pub total: Duration,
    /// Aggregate boundary egress cap in bytes per second.
    pub bytes_per_sec: u64,
}

impl Default for BoundaryLimits {
    fn default() -> Self {
        Self {
            opening: Duration::from_secs(3),
            idle: Duration::from_secs(10),
            total: Duration::from_secs(600),
            bytes_per_sec: DEFAULT_BOUNDARY_BYTES_PER_SEC,
        }
    }
}

impl BoundaryLimits {
    /// Computes egress cap from advertised `bandwidth_mbps` (reserving at most 1/4 of link,
    /// capped at 8 MiB/s, defaulting to 8 MiB/s when unspecified).
    pub fn for_bandwidth(bandwidth_mbps: f32) -> Self {
        let bps = if bandwidth_mbps > 0.0 && bandwidth_mbps.is_finite() {
            let raw = (f64::from(bandwidth_mbps) * 1_000_000.0 / 32.0).floor();
            (raw as u64).clamp(1, DEFAULT_BOUNDARY_BYTES_PER_SEC)
        } else {
            DEFAULT_BOUNDARY_BYTES_PER_SEC
        };
        Self {
            bytes_per_sec: bps,
            ..Self::default()
        }
    }
}

/// Trusted local expectations derived strictly from the local run identity (never from peers).
#[derive(Clone, Debug)]
pub struct ExpectedBoundary {
    /// Compatible run digest.
    pub run_id: RunId,
    /// Compiled canonical pipeline.
    pub pipeline: Pipeline,
    /// Canonical model metadata digest.
    pub metadata_digest: Digest,
    /// Whole-file SHA-256 of the run's initial full checkpoint.
    pub initial_weights_sha256: Digest,
    /// Run SPARTA partition seed.
    pub partition_seed: u64,
}

/// Verified, live Observer directory selection bound to an explicit target peer and snapshot pin.
#[derive(Clone, Debug)]
pub struct SelectedSnapshot {
    pub(crate) fact: ObserverFact,
    pub(crate) snapshot_id: Digest,
    pub(crate) addr: Option<EndpointAddr>,
}

impl SelectedSnapshot {
    /// Selected checkpoint server peer identity.
    pub fn peer(&self) -> PeerId {
        self.fact.record.peer
    }

    /// Selected content-addressed snapshot root digest.
    pub fn snapshot_id(&self) -> Digest {
        self.snapshot_id
    }

    /// Selected server's process incarnation.
    pub fn incarnation(&self) -> u64 {
        self.fact.record.incarnation
    }

    /// Underlying verified directory fact.
    pub fn fact(&self) -> &ObserverFact {
        &self.fact
    }
}

/// Completely verified full multi-stage boundary download ready for transactional installation.
pub struct VerifiedFull {
    /// Local expected boundary identity.
    pub identity: Arc<ExpectedBoundary>,
    /// Source checkpoint server peer ID.
    pub source: PeerId,
    /// Verified snapshot root digest.
    pub snapshot_id: Digest,
    /// Verified per-stage applied rounds and parameter versions.
    pub stamp: ImageStamp,
    /// Private validated multi-stage spool set.
    pub set: ValidatedBoundarySet,
}

/// Completely verified single-stage boundary download preserving full image stamp and
/// expected identity for transactional Partial Trainer startup installation (ADR 008 §2).
pub(crate) struct VerifiedStageInstall {
    pub(crate) identity: Arc<ExpectedBoundary>,
    pub(crate) source: PeerId,
    pub(crate) snapshot_id: Digest,
    pub(crate) image: ImageStamp,
    pub(crate) selected: StageId,
    pub(crate) stage: ValidatedBoundary,
}

/// Internal rich download result preserving full verified image metadata for both scopes.
pub(crate) enum VerifiedDownloadRich {
    Full(VerifiedFull),
    Stage(VerifiedStageInstall),
}

impl VerifiedDownloadRich {
    /// Projects into the public [`VerifiedDownload`] representation.
    pub(crate) fn into_public(self) -> VerifiedDownload {
        match self {
            Self::Full(f) => VerifiedDownload::Full(f),
            Self::Stage(s) => VerifiedDownload::Stage {
                source: s.source,
                snapshot_id: s.snapshot_id,
                stamp: s.image.stages[usize::from(s.selected)],
                stage: s.stage,
            },
        }
    }
}

/// Result of a verified `agora/boundary/2` download (`Full` or single `Stage`).
pub enum VerifiedDownload {
    /// Full `0..S` verified stage set.
    Full(VerifiedFull),
    /// Single verified stage `k` (foundation for Phase 3 Partial Trainers).
    Stage {
        /// Source checkpoint server peer ID.
        source: PeerId,
        /// Verified snapshot root digest.
        snapshot_id: Digest,
        /// Verified stage stamp.
        stamp: StageStamp,
        /// Private validated single-stage spool.
        stage: ValidatedBoundary,
    },
}

/// Byte offset, length, and hash of one stage stream `B[k]` inside an immutable [`FrozenArtifact`].
#[derive(Clone, Copy, Debug)]
pub struct StageBlob {
    /// Stage index (`0..S`).
    pub id: StageId,
    /// Byte offset inside the backing private tempfile.
    pub offset: u64,
    /// Exact byte length of `B[k]`.
    pub len: u64,
    /// BLAKE3 hash of `B[k]`.
    pub hash: Digest,
}

/// Permit capping retained artifact generations to 2 active/retiring generations.
pub struct ArtifactPermit {
    pool: Arc<AtomicUsize>,
}

impl Drop for ArtifactPermit {
    fn drop(&mut self) {
        self.pool.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Immutable, pre-encoded multi-stage boundary artifact served to late-joining peers.
pub struct FrozenArtifact {
    /// Bound snapshot metadata (`SnapshotMeta`).
    pub meta: SnapshotMeta,
    /// Content-addressed root pin.
    pub snapshot_id: Digest,
    /// Complete per-stage stamp.
    pub stamp: ImageStamp,
    /// Canonical `FullBoundaryManifest` bytes `F`.
    pub manifest_bytes: Box<[u8]>,
    /// Ordered stage index records `T[0..S]`.
    pub index_entries: Vec<StageIndexEntry>,
    /// Byte layout of each stage stream `B[k]` inside `file`.
    pub stages: Vec<StageBlob>,
    /// Private seekable tempfile holding concatenated `B[0..S]` (auto-deleted on last drop).
    #[cfg(unix)]
    pub(crate) file: File,
    /// Private seekable tempfile protected by a mutex on non-Unix platforms (P1.14).
    #[cfg(not(unix))]
    pub(crate) file: Mutex<File>,
    _permit: ArtifactPermit,
}

impl FrozenArtifact {
    /// Reads `buf.len()` bytes from `self.file` at absolute offset `pos` without mutating any shared cursor.
    #[cfg(unix)]
    fn read_exact_at(&self, mut pos: u64, mut buf: &mut [u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        while !buf.is_empty() {
            let n = self.file.read_at(buf, pos)?;
            ensure!(n > 0, "unexpected EOF reading frozen artifact");
            pos += n as u64;
            buf = &mut buf[n..];
        }
        Ok(())
    }

    #[cfg(not(unix))]
    fn read_exact_at(&self, pos: u64, buf: &mut [u8]) -> Result<()> {
        let mut f = self.file.lock().unwrap();
        f.seek(SeekFrom::Start(pos))?;
        f.read_exact(buf)?;
        Ok(())
    }
}

/// Shared catalog holding the single currently serveable [`FrozenArtifact`].
pub struct BoundaryCatalog {
    current: Option<Arc<FrozenArtifact>>,
    generations: Arc<AtomicUsize>,
}

impl Default for BoundaryCatalog {
    fn default() -> Self {
        Self {
            current: None,
            generations: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl BoundaryCatalog {
    /// Attempts to reserve one of the 2 retained artifact slots.
    pub fn try_reserve_generation(&self) -> Option<ArtifactPermit> {
        let mut cur = self.generations.load(Ordering::SeqCst);
        loop {
            if cur >= MAX_ARTIFACT_GENERATIONS {
                return None;
            }
            match self.generations.compare_exchange(
                cur,
                cur + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => {
                    return Some(ArtifactPermit {
                        pool: self.generations.clone(),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Atomically promotes a new immutable [`FrozenArtifact`] as current.
    pub fn promote(&mut self, artifact: Arc<FrozenArtifact>) {
        self.current = Some(artifact);
    }

    /// Clears the current artifact (e.g. on shutdown or poisoning).
    pub fn clear(&mut self) {
        self.current = None;
    }

    /// Clones a handle to the currently active artifact, if any.
    pub fn current(&self) -> Option<Arc<FrozenArtifact>> {
        self.current.clone()
    }
}

/// Shared thread-safe catalog handle passed to [`BoundaryService`].
pub type SharedCatalog = Arc<Mutex<BoundaryCatalog>>;

/// Creates an empty [`SharedCatalog`].
pub fn shared_catalog() -> SharedCatalog {
    Arc::new(Mutex::new(BoundaryCatalog::default()))
}

/// Non-queuing bulk server admission tracker (max [`MAX_BOUNDARY_SERVERS`] total, 1 per peer).
#[derive(Default)]
pub(crate) struct BulkAdmission {
    active_peers: Mutex<HashSet<PeerId>>,
    token_bucket: Mutex<Option<TokenBucket>>,
}

struct TokenBucket {
    tokens: f64,
    last: Instant,
}

pub(crate) struct BulkPermit {
    admission: Arc<BulkAdmission>,
    peer: PeerId,
}

impl Drop for BulkPermit {
    fn drop(&mut self) {
        self.admission
            .active_peers
            .lock()
            .unwrap()
            .remove(&self.peer);
    }
}

impl BulkAdmission {
    pub(crate) fn try_admit(self: &Arc<Self>, peer: PeerId) -> Option<BulkPermit> {
        let mut set = self.active_peers.lock().unwrap();
        if set.len() >= MAX_BOUNDARY_SERVERS || set.contains(&peer) {
            return None;
        }
        set.insert(peer);
        Some(BulkPermit {
            admission: self.clone(),
            peer,
        })
    }

    /// Rate-limits egress bytes and pauses while SPARTA has queued accumulator waiters.
    pub(crate) async fn throttle(
        &self,
        bytes: usize,
        bytes_per_sec: u64,
        budget: &ByteBudget,
        stop: &CancellationToken,
        deadline: Instant,
    ) -> Result<()> {
        let bps = bytes_per_sec.max(1) as f64;
        let burst = BOUNDARY_BLOCK_BYTES as f64;
        loop {
            ensure!(
                !stop.is_cancelled() && Instant::now() < deadline,
                "boundary egress cancelled or expired"
            );
            if budget.has_sparta_pressure() {
                let wait_until = (Instant::now() + Duration::from_millis(10)).min(deadline);
                tokio::select! {
                    biased;
                    _ = stop.cancelled() => bail!("boundary egress cancelled"),
                    _ = tokio::time::sleep_until(wait_until) => continue,
                }
            }
            let wait = {
                let now = Instant::now();
                let mut guard = self.token_bucket.lock().unwrap();
                let bucket = guard.get_or_insert(TokenBucket {
                    tokens: burst,
                    last: now,
                });
                let elapsed = now.saturating_duration_since(bucket.last).as_secs_f64();
                bucket.tokens = (bucket.tokens + elapsed * bps).min(burst);
                bucket.last = now;
                let need = bytes as f64;
                if bucket.tokens >= need {
                    bucket.tokens -= need;
                    None
                } else {
                    let deficit = need - bucket.tokens;
                    Some(Duration::from_secs_f64((deficit / bps).max(0.001)))
                }
            };
            let Some(delay) = wait else {
                return Ok(());
            };
            let wake = (Instant::now() + delay).min(deadline);
            tokio::select! {
                biased;
                _ = stop.cancelled() => bail!("boundary egress cancelled"),
                _ = tokio::time::sleep_until(wake) => {}
            }
        }
    }
}

/// Transport-agnostic capability trait for `agora/boundary/2` serving and fetching.
pub(crate) trait BoundaryNet: StreamTransport + ObserverOrg {
    fn boundary_limits(&self) -> &BoundaryLimits;
    fn boundary_stop(&self) -> CancellationToken;
    fn ban_watch(&self) -> watch::Receiver<BTreeSet<PeerId>>;
    fn budget(&self) -> &ByteBudget;
    fn bulk_admission(&self) -> &Arc<BulkAdmission>;
    fn make_request(&self, body: RequestBody) -> Result<BoundaryRequest>;
    fn verify_request(&self, remote: PeerId, req: &BoundaryRequest) -> Result<Digest>;
}

/// Production [`BoundaryIo`] dispatching file operations to the endpoint's tracked blocking pool.
#[derive(Clone)]
pub(crate) struct TokioBoundaryIo(pub(crate) Arc<ByteBudget>);

impl BoundaryIo for TokioBoundaryIo {
    async fn run<T: Send + 'static>(
        &self,
        job: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<T> {
        self.0.blocking_io(job).await
    }
}

/// Inline [`BoundaryIo`] used in deterministic simulation (zero OS thread scheduling noise).
#[derive(Clone, Default)]
pub(crate) struct InlineBoundaryIo;

impl BoundaryIo for InlineBoundaryIo {
    async fn run<T: Send + 'static>(
        &self,
        job: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<T> {
        job()
    }
}

/// Builds a [`FrozenArtifact`] on a blocking/inline I/O thread from canonical stage slices.
pub(crate) fn build_frozen_artifact(
    expected: &ExpectedBoundary,
    stamp: ImageStamp,
    stage_values: &[(StageId, &[f32])],
    permit: ArtifactPermit,
) -> Result<Arc<FrozenArtifact>> {
    let stage_count = expected.pipeline.stage_count();
    stamp.validate(stage_count)?;
    ensure!(
        stage_values.len() == usize::from(stage_count),
        "frozen stage count mismatch"
    );
    let codec = WireCodec::Raw(WirePrecision::Fp32);
    let full_manifest = FullBoundaryManifest::expected_per_stage(
        &expected.pipeline,
        expected.run_id,
        expected.initial_weights_sha256,
        expected.partition_seed,
        &stamp,
        codec,
        DEFAULT_CHUNK_ELEMS,
    )?;
    let manifest_bytes = full_manifest.canonical_bytes()?.into_boxed_slice();
    let full_manifest_len = u32::try_from(manifest_bytes.len())?;
    let full_manifest_hash: Digest = *blake3::hash(&manifest_bytes).as_bytes();

    let mut file = tempfile::tempfile()?;
    let mut offset = 0u64;
    let mut stages = Vec::with_capacity(usize::from(stage_count));
    let mut index_entries = Vec::with_capacity(usize::from(stage_count));

    for (idx, ((stage_id, vals), stage_manifest)) in
        stage_values.iter().zip(&full_manifest.stages).enumerate()
    {
        ensure!(
            usize::from(*stage_id) == idx && stage_manifest.stage_id() == *stage_id,
            "out-of-order frozen stage"
        );
        struct HashingWriter<'a, W: Write> {
            inner: &'a mut W,
            hasher: blake3::Hasher,
            written: u64,
        }
        impl<W: Write> Write for HashingWriter<'_, W> {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                let n = self.inner.write(buf)?;
                self.hasher.update(&buf[..n]);
                self.written += n as u64;
                Ok(n)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                self.inner.flush()
            }
        }
        let mut hw = HashingWriter {
            inner: &mut file,
            hasher: blake3::Hasher::new(),
            written: 0,
        };
        crate::tch::boundary::BoundaryWriter::write_from_slice(stage_manifest, vals, &mut hw)?;
        hw.flush()?;
        let expected_len = expected_raw_stage_stream_len(
            stage_manifest.canonical_bytes()?.len(),
            stage_manifest.total_elems(),
            stage_manifest.chunk_elems(),
        )?;
        ensure!(
            hw.written == expected_len,
            "written stage stream length {} != expected {expected_len}",
            hw.written
        );
        let hash: Digest = *hw.hasher.finalize().as_bytes();
        let st = &stamp.stages[idx];
        stages.push(StageBlob {
            id: *stage_id,
            offset,
            len: hw.written,
            hash,
        });
        index_entries.push(StageIndexEntry {
            stage_id: *stage_id,
            stage_round: st.stage_round,
            param_version: st.param_version,
            stream_len: hw.written,
            stream_hash: hash,
        });
        offset = offset
            .checked_add(hw.written)
            .context("frozen artifact offset overflow")?;
    }
    file.flush()?;
    let meta = SnapshotMeta {
        run_id: expected.run_id,
        metadata_digest: expected.metadata_digest,
        pipeline_digest: expected.pipeline.digest(),
        initial_weights_sha256: expected.initial_weights_sha256,
        partition_seed: expected.partition_seed,
        stage_count,
        owner_version: stamp.owner_version,
        stamp_digest: stamp.digest()?,
        full_manifest_len,
        full_manifest_hash,
    };
    let snapshot_id = compute_snapshot_id(&meta, &index_entries)?;
    Ok(Arc::new(FrozenArtifact {
        meta,
        snapshot_id,
        stamp,
        manifest_bytes,
        index_entries,
        stages,
        #[cfg(unix)]
        file,
        #[cfg(not(unix))]
        file: Mutex::new(file),
        _permit: permit,
    }))
}

async fn read_control_frame<R: RecvHalf>(rx: &mut R) -> Result<Vec<u8>> {
    let mut prefix = [0u8; 4];
    rx.read_exact(&mut prefix).await?;
    let len = u32::from_le_bytes(prefix) as usize;
    ensure!(
        (1..=MAX_BOUNDARY_CONTROL_BYTES).contains(&len),
        "invalid boundary control length {len}"
    );
    let mut body = vec![0u8; len];
    rx.read_exact(&mut body).await?;
    Ok(body)
}

/// Serves one inbound `agora/boundary/2` bidirectional stream from authenticated `peer`.
pub(crate) async fn serve<N: BoundaryNet, D: BoundaryIo>(
    net: &N,
    io: &D,
    peer: PeerId,
    (mut tx, mut rx): (N::Send, N::Recv),
    catalog: &SharedCatalog,
) -> Result<()> {
    let limits = *net.boundary_limits();
    let stop = net.boundary_stop();
    let deadline = Instant::now() + limits.total;
    if stop.is_cancelled() || net.is_banned(&peer) {
        tx.reset(u64::from(RESET_BANNED));
        rx.stop(u64::from(RESET_BANNED));
        return Ok(());
    }
    let Some(_bulk_permit) = net.bulk_admission().try_admit(peer) else {
        let busy = encode_control(&BoundaryReply::Busy)?;
        let _ = timeout(limits.opening, async {
            tx.write_all(&busy).await?;
            tx.finish()?;
            let _ = tx.stopped().await;
            Ok::<_, anyhow::Error>(())
        })
        .await;
        return Ok(());
    };
    let Some(tx_lease) = net
        .budget()
        .try_reserve(Lane::BoundaryTx, BOUNDARY_BLOCK_BYTES)?
    else {
        let busy = encode_control(&BoundaryReply::Busy)?;
        let _ = timeout(limits.opening, async {
            tx.write_all(&busy).await?;
            tx.finish()?;
            let _ = tx.stopped().await;
            Ok::<_, anyhow::Error>(())
        })
        .await;
        return Ok(());
    };

    // Read and authenticate request + EOF within opening timeout.
    let open_by = (Instant::now() + limits.opening).min(deadline);
    let req_res = timeout_at(open_by, async {
        let raw = read_control_frame(&mut rx).await?;
        ensure!(
            rx.read(&mut [0]).await?.is_none(),
            "trailing bytes after boundary request"
        );
        let req: BoundaryRequest = decode_control_body(&raw)?;
        let req_hash = net.verify_request(peer, &req)?;
        Ok::<_, anyhow::Error>((req, req_hash))
    })
    .await;
    let Ok(Ok((req, request_hash))) = req_res else {
        tx.reset(u64::from(RESET_PROTOCOL));
        rx.stop(u64::from(RESET_PROTOCOL));
        return Ok(());
    };
    if net.is_banned(&peer) {
        tx.reset(u64::from(RESET_BANNED));
        rx.stop(u64::from(RESET_BANNED));
        return Ok(());
    }

    let current = catalog.lock().unwrap().current();
    let artifact = match current {
        None => {
            send_terminal_reply(&mut tx, &BoundaryReply::Unavailable, open_by).await;
            return Ok(());
        }
        Some(art) => art,
    };

    let b = &req.body;
    let compatible = b.run_id == artifact.meta.run_id
        && b.metadata_digest == artifact.meta.metadata_digest
        && b.pipeline_digest == artifact.meta.pipeline_digest
        && b.initial_weights_sha256 == artifact.meta.initial_weights_sha256
        && match b.scope {
            LoadScope::Full => true,
            LoadScope::Stage(k) => k < artifact.meta.stage_count,
        };
    if !compatible {
        send_terminal_reply(&mut tx, &BoundaryReply::Incompatible, open_by).await;
        return Ok(());
    }
    if b.snapshot_id != artifact.snapshot_id {
        send_terminal_reply(&mut tx, &BoundaryReply::Stale, open_by).await;
        return Ok(());
    }

    let ready = BoundaryReply::Ready {
        request_hash,
        snapshot_id: artifact.snapshot_id,
        scope: b.scope,
        meta: Box::new(artifact.meta.clone()),
    };
    let reply_bytes = encode_control(&ready)?;
    let mut leased_buf = Leased {
        lease: tx_lease,
        data: Vec::with_capacity(BOUNDARY_BLOCK_BYTES),
    };
    let write_res: Result<()> = async {
        let write_by = (Instant::now() + limits.idle).min(deadline);
        timeout_at(write_by, tx.write_all(&reply_bytes)).await??;

        // Stream fixed-size stage index T[0..S] incrementally using the single leased 64 KiB block (P0.4).
        leased_buf.data.clear();
        for entry in &artifact.index_entries {
            if leased_buf.data.len() + STAGE_INDEX_ENTRY_BYTES > BOUNDARY_BLOCK_BYTES {
                net.bulk_admission()
                    .throttle(
                        leased_buf.data.len(),
                        limits.bytes_per_sec,
                        net.budget(),
                        &stop,
                        deadline,
                    )
                    .await?;
                ensure!(!net.is_banned(&peer), "banned during index send");
                let by = (Instant::now() + limits.idle).min(deadline);
                timeout_at(by, tx.write_all(&leased_buf.data)).await??;
                leased_buf.data.clear();
            }
            leased_buf.data.extend_from_slice(&entry.to_bytes());
        }
        if !leased_buf.data.is_empty() {
            net.bulk_admission()
                .throttle(
                    leased_buf.data.len(),
                    limits.bytes_per_sec,
                    net.budget(),
                    &stop,
                    deadline,
                )
                .await?;
            ensure!(!net.is_banned(&peer), "banned during index send");
            let by = (Instant::now() + limits.idle).min(deadline);
            timeout_at(by, tx.write_all(&leased_buf.data)).await??;
            leased_buf.data.clear();
        }

        // Send canonical FullBoundaryManifest bytes F.
        for chunk in artifact.manifest_bytes.chunks(BOUNDARY_BLOCK_BYTES) {
            net.bulk_admission()
                .throttle(
                    chunk.len(),
                    limits.bytes_per_sec,
                    net.budget(),
                    &stop,
                    deadline,
                )
                .await?;
            ensure!(!net.is_banned(&peer), "banned during manifest send");
            let by = (Instant::now() + limits.idle).min(deadline);
            timeout_at(by, tx.write_all(chunk)).await??;
        }

        // Send requested stage bodies: u16 k || u64 len(B[k]) || B[k].
        let stage_ids: Vec<StageId> = match b.scope {
            LoadScope::Full => (0..artifact.meta.stage_count).collect(),
            LoadScope::Stage(k) => vec![k],
        };
        for k in stage_ids {
            let blob = artifact.stages[usize::from(k)];
            let mut stage_hdr = [0u8; 10];
            stage_hdr[0..2].copy_from_slice(&k.to_le_bytes());
            stage_hdr[2..10].copy_from_slice(&blob.len.to_le_bytes());
            let by = (Instant::now() + limits.idle).min(deadline);
            timeout_at(by, tx.write_all(&stage_hdr)).await??;

            let mut sent = 0u64;
            while sent < blob.len {
                ensure!(
                    !stop.is_cancelled() && !net.is_banned(&peer) && Instant::now() < deadline,
                    "cancelled, banned, or expired during body send"
                );
                let take = (blob.len - sent).min(BOUNDARY_BLOCK_BYTES as u64) as usize;
                let art = artifact.clone();
                let pos = blob.offset + sent;
                // Transfer the leased block into the blocking read so its reservation
                // remains held through completion even if cancelled (P0.4).
                let mut block = leased_buf;
                leased_buf = io
                    .run(move || {
                        block.data.resize(take, 0);
                        art.read_exact_at(pos, &mut block.data)?;
                        Ok(block)
                    })
                    .await?;
                net.bulk_admission()
                    .throttle(
                        leased_buf.data.len(),
                        limits.bytes_per_sec,
                        net.budget(),
                        &stop,
                        deadline,
                    )
                    .await?;
                ensure!(!net.is_banned(&peer), "banned mid-stage send");
                let by = (Instant::now() + limits.idle).min(deadline);
                timeout_at(by, tx.write_all(&leased_buf.data)).await??;
                sent += take as u64;
            }
        }
        tx.finish()?;
        let ack_by = (Instant::now() + limits.idle).min(deadline);
        ensure!(
            timeout_at(ack_by, tx.stopped()).await??.is_none(),
            "client stopped reading boundary"
        );
        Ok(())
    }
    .await;
    if write_res.is_err() {
        let code = if net.is_banned(&peer) {
            RESET_BANNED
        } else if stop.is_cancelled() {
            RESET_CANCEL
        } else {
            RESET_PROTOCOL
        };
        tx.reset(u64::from(code));
        rx.stop(u64::from(code));
    }
    Ok(())
}

async fn send_terminal_reply<S: SendHalf>(tx: &mut S, reply: &BoundaryReply, by: Instant) {
    if let Ok(bytes) = encode_control(reply) {
        let _ = timeout_at(by, async {
            tx.write_all(&bytes).await?;
            tx.finish()?;
            let _ = tx.stopped().await;
            Ok::<_, anyhow::Error>(())
        })
        .await;
    }
}

/// Outcome of a single fetch attempt so callers can retry `Busy`/`Stale` cleanly.
#[derive(Debug)]
pub(crate) enum FetchAttemptError {
    /// Server reported `Busy`; retry with backoff within overall deadline.
    Busy,
    /// Server reported `Stale`; re-select newer verified advertisement if allowed.
    Stale,
    /// Transient transport/connection error; may retry with backoff.
    Transient(anyhow::Error),
    /// Terminal integrity, policy, ban, or incompatibility error; do not retry.
    Terminal(anyhow::Error),
}

struct BoundaryStreamGuard<S: SendHalf, R: RecvHalf> {
    tx: Option<S>,
    rx: Option<R>,
}

impl<S: SendHalf, R: RecvHalf> Drop for BoundaryStreamGuard<S, R> {
    fn drop(&mut self) {
        if let Some(mut tx) = self.tx.take() {
            tx.reset(u64::from(RESET_CANCEL));
        }
        if let Some(mut rx) = self.rx.take() {
            rx.stop(u64::from(RESET_CANCEL));
        }
    }
}

async fn wait_banned(ban_watch: &mut watch::Receiver<BTreeSet<PeerId>>, peer: &PeerId) {
    loop {
        if ban_watch.borrow().contains(peer) {
            return;
        }
        if ban_watch.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
    }
}

async fn read_exact_checked<R: RecvHalf>(
    rx: &mut R,
    dst: &mut [u8],
    by: Instant,
    stop: &CancellationToken,
    ban_watch: &mut watch::Receiver<BTreeSet<PeerId>>,
    server: &PeerId,
) -> std::result::Result<(), FetchAttemptError> {
    tokio::select! {
        biased;
        _ = stop.cancelled() => Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "boundary download cancelled"
        ))),
        _ = wait_banned(ban_watch, server) => Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "boundary server banned mid-download"
        ))),
        r = timeout_at(by, rx.read_exact(dst)) => {
            r.map_err(|_| FetchAttemptError::Transient(anyhow::anyhow!("boundary read timed out")))?
                .map_err(FetchAttemptError::Transient)
        }
    }
}

async fn expect_eof_checked<R: RecvHalf>(
    rx: &mut R,
    by: Instant,
    stop: &CancellationToken,
    ban_watch: &mut watch::Receiver<BTreeSet<PeerId>>,
    server: &PeerId,
) -> std::result::Result<(), FetchAttemptError> {
    let mut probe = [0u8; 1];
    let res = tokio::select! {
        biased;
        _ = stop.cancelled() => return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "boundary download cancelled"
        ))),
        _ = wait_banned(ban_watch, server) => return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "boundary server banned"
        ))),
        r = timeout_at(by, rx.read(&mut probe)) => {
            r.map_err(|_| FetchAttemptError::Transient(anyhow::anyhow!("boundary EOF timed out")))?
                .map_err(FetchAttemptError::Transient)?
        }
    };
    if res.is_some() {
        return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "trailing bytes on boundary stream"
        )));
    }
    Ok(())
}

/// Fetches and cryptographically verifies a full or single-stage checkpoint over
/// `agora/boundary/2` into private validated spools without mutating any live state.
pub(crate) async fn fetch<N: BoundaryNet, D: BoundaryIo>(
    net: &N,
    io: &D,
    expected: Arc<ExpectedBoundary>,
    pin: &SelectedSnapshot,
    scope: LoadScope,
    deadline: Instant,
) -> std::result::Result<VerifiedDownload, FetchAttemptError> {
    fetch_rich(net, io, expected, pin, scope, deadline)
        .await
        .map(VerifiedDownloadRich::into_public)
}

/// Internal rich fetch preserving full [`ImageStamp`] and [`ExpectedBoundary`] for both
/// `Full` and single-stage Partial startup installation.
pub(crate) async fn fetch_rich<N: BoundaryNet, D: BoundaryIo>(
    net: &N,
    io: &D,
    expected: Arc<ExpectedBoundary>,
    pin: &SelectedSnapshot,
    scope: LoadScope,
    deadline: Instant,
) -> std::result::Result<VerifiedDownloadRich, FetchAttemptError> {
    let server = pin.peer();
    let limits = *net.boundary_limits();
    let stop = net.boundary_stop();
    let mut ban_watch = net.ban_watch();
    if stop.is_cancelled() || net.is_banned(&server) || Instant::now() >= deadline {
        return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "boundary fetch cancelled, expired, or server banned"
        )));
    }
    if let LoadScope::Stage(k) = scope
        && k >= expected.pipeline.stage_count()
    {
        return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "requested stage {k} out of bounds"
        )));
    }

    // Hold process-wide single-flight download gate continuously through validation (P0.4, P0.15).
    let _fetch_gate = tokio::select! {
        biased;
        _ = stop.cancelled() => return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "boundary fetch cancelled"
        ))),
        _ = wait_banned(&mut ban_watch, &server) => return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "boundary server banned"
        ))),
        _ = tokio::time::sleep_until(deadline) => return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "boundary fetch deadline expired awaiting gate"
        ))),
        permit = net.budget().boundary_fetch_gate().clone().acquire_owned() => {
            permit.map_err(|e| FetchAttemptError::Terminal(e.into()))?
        }
    };

    let body = RequestBody {
        version: 2,
        client: net.peer_id(),
        server,
        run_id: expected.run_id,
        metadata_digest: expected.metadata_digest,
        pipeline_digest: expected.pipeline.digest(),
        initial_weights_sha256: expected.initial_weights_sha256,
        snapshot_id: pin.snapshot_id(),
        scope,
    };
    let expected_req_hash = body.request_hash().map_err(FetchAttemptError::Terminal)?;
    let req = net
        .make_request(body)
        .map_err(FetchAttemptError::Terminal)?;
    let req_bytes = encode_control(&req).map_err(FetchAttemptError::Terminal)?;

    let rx_lease = net
        .budget()
        .reserve_bounded(Lane::BoundaryRx, BOUNDARY_BLOCK_BYTES, deadline, &stop)
        .await
        .map_err(FetchAttemptError::Terminal)?;
    let mut leased_buf = Leased {
        lease: rx_lease,
        data: vec![0u8; BOUNDARY_BLOCK_BYTES],
    };

    let open_by = (Instant::now() + limits.opening).min(deadline);
    let pair = tokio::select! {
        biased;
        _ = stop.cancelled() => return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "boundary fetch cancelled during dial"
        ))),
        _ = wait_banned(&mut ban_watch, &server) => return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "boundary server banned during dial"
        ))),
        res = timeout_at(open_by, net.open_bi(server)) => {
            res.map_err(|_| FetchAttemptError::Transient(anyhow::anyhow!("boundary open timed out")))?
                .map_err(FetchAttemptError::Transient)?
        }
    };
    let mut guard = BoundaryStreamGuard {
        tx: Some(pair.0),
        rx: Some(pair.1),
    };

    // Write request + FIN and read framed reply under one bounded opening deadline.
    tokio::select! {
        biased;
        _ = stop.cancelled() => return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "boundary fetch cancelled during request"
        ))),
        _ = wait_banned(&mut ban_watch, &server) => return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "boundary server banned during request"
        ))),
        res = timeout_at(open_by, async {
            let tx = guard.tx.as_mut().unwrap();
            tx.write_all(&req_bytes).await?;
            tx.finish()?;
            Ok::<_, anyhow::Error>(())
        }) => {
            res.map_err(|_| FetchAttemptError::Transient(anyhow::anyhow!("boundary request timed out")))?
                .map_err(FetchAttemptError::Transient)?;
        }
    }
    let mut len_prefix = [0u8; 4];
    read_exact_checked(
        guard.rx.as_mut().unwrap(),
        &mut len_prefix,
        open_by,
        &stop,
        &mut ban_watch,
        &server,
    )
    .await?;
    let reply_len = u32::from_le_bytes(len_prefix) as usize;
    if !(1..=MAX_BOUNDARY_CONTROL_BYTES).contains(&reply_len) {
        return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "invalid boundary reply length {reply_len}"
        )));
    }
    read_exact_checked(
        guard.rx.as_mut().unwrap(),
        &mut leased_buf.data[..reply_len],
        open_by,
        &stop,
        &mut ban_watch,
        &server,
    )
    .await?;
    // Noncanonical/malformed reply control frame is a protocol violation, not transient (P1.4).
    let reply: BoundaryReply =
        decode_control_body(&leased_buf.data[..reply_len]).map_err(FetchAttemptError::Terminal)?;

    let meta = match reply {
        BoundaryReply::Busy => {
            expect_eof_checked(
                guard.rx.as_mut().unwrap(),
                open_by,
                &stop,
                &mut ban_watch,
                &server,
            )
            .await?;
            guard.rx.take();
            return Err(FetchAttemptError::Busy);
        }
        BoundaryReply::Stale => {
            expect_eof_checked(
                guard.rx.as_mut().unwrap(),
                open_by,
                &stop,
                &mut ban_watch,
                &server,
            )
            .await?;
            guard.rx.take();
            return Err(FetchAttemptError::Stale);
        }
        BoundaryReply::Unavailable => {
            expect_eof_checked(
                guard.rx.as_mut().unwrap(),
                open_by,
                &stop,
                &mut ban_watch,
                &server,
            )
            .await?;
            guard.rx.take();
            return Err(FetchAttemptError::Busy);
        }
        BoundaryReply::Incompatible => {
            let _ = expect_eof_checked(
                guard.rx.as_mut().unwrap(),
                open_by,
                &stop,
                &mut ban_watch,
                &server,
            )
            .await;
            guard.rx.take();
            return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
                "server reported incompatible boundary identity"
            )));
        }
        BoundaryReply::Ready {
            request_hash,
            snapshot_id,
            scope: reply_scope,
            meta,
        } => {
            let valid_header = request_hash == expected_req_hash
                && snapshot_id == pin.snapshot_id()
                && reply_scope == scope
                && meta.run_id == expected.run_id
                && meta.metadata_digest == expected.metadata_digest
                && meta.pipeline_digest == expected.pipeline.digest()
                && meta.initial_weights_sha256 == expected.initial_weights_sha256
                && meta.partition_seed == expected.partition_seed
                && meta.stage_count == expected.pipeline.stage_count()
                && (meta.full_manifest_len as usize) <= MAX_FULL_MANIFEST_BYTES
                && meta.full_manifest_len > 0;
            if !valid_header {
                return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
                    "boundary Ready header mismatch against local expectations"
                )));
            }
            *meta
        }
    };

    // Read all S fixed-size index entries T[0..S] with ban/stop/idle protection.
    let stage_count = usize::from(meta.stage_count);
    let mut index_entries = Vec::with_capacity(stage_count);
    for idx in 0..stage_count {
        let mut raw = [0u8; STAGE_INDEX_ENTRY_BYTES];
        let by = (Instant::now() + limits.idle).min(deadline);
        read_exact_checked(
            guard.rx.as_mut().unwrap(),
            &mut raw,
            by,
            &stop,
            &mut ban_watch,
            &server,
        )
        .await?;
        let entry = StageIndexEntry::from_bytes(&raw);
        if usize::from(entry.stage_id) != idx {
            return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
                "stage index out of order"
            )));
        }
        index_entries.push(entry);
    }

    // Reconstruct ImageStamp from T[0..S] and validate against meta, snapshot_id, and directory summary (P0.9).
    let stamp = ImageStamp {
        owner_version: meta.owner_version,
        stages: index_entries
            .iter()
            .map(|e| StageStamp {
                stage_id: e.stage_id,
                stage_round: e.stage_round,
                param_version: e.param_version,
            })
            .collect(),
    };
    stamp
        .validate(meta.stage_count)
        .map_err(FetchAttemptError::Terminal)?;
    let stamp_digest = stamp.digest().map_err(FetchAttemptError::Terminal)?;
    if stamp_digest != meta.stamp_digest {
        return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "stage index stamp digest mismatch"
        )));
    }
    if let Some(summary) = pin.fact().record.snapshot.as_ref() {
        let matches_summary = summary.snapshot_id == pin.snapshot_id()
            && summary.owner_version == meta.owner_version
            && summary.stamp_digest == stamp_digest
            && summary.min_round == stamp.min_round()
            && summary.max_round == stamp.max_round()
            && (summary.inline.is_empty() || summary.inline == stamp.stages);
        if !matches_summary {
            return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
                "verified boundary metadata disagrees with directory SnapshotSummary"
            )));
        }
    }
    let recomputed_id =
        compute_snapshot_id(&meta, &index_entries).map_err(FetchAttemptError::Terminal)?;
    if recomputed_id != pin.snapshot_id() {
        return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "recomputed snapshot_id mismatch"
        )));
    }

    // Construct local expected FullBoundaryManifest F and compare incoming F byte-for-byte
    // reusing the single leased 64 KiB block (P0.4).
    let raw_codec = WireCodec::Raw(WirePrecision::Fp32);
    let expected_manifest = FullBoundaryManifest::expected_per_stage(
        &expected.pipeline,
        expected.run_id,
        expected.initial_weights_sha256,
        expected.partition_seed,
        &stamp,
        raw_codec,
        DEFAULT_CHUNK_ELEMS,
    )
    .map_err(FetchAttemptError::Terminal)?;
    let expected_f_bytes = expected_manifest
        .canonical_bytes()
        .map_err(FetchAttemptError::Terminal)?;
    let expected_f_hash: Digest = *blake3::hash(&expected_f_bytes).as_bytes();
    if expected_f_bytes.len() != meta.full_manifest_len as usize
        || expected_f_hash != meta.full_manifest_hash
    {
        return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "local expected FullBoundaryManifest disagrees with SnapshotMeta"
        )));
    }

    for (entry, stage_m) in index_entries.iter().zip(&expected_manifest.stages) {
        let m_len = stage_m
            .canonical_bytes()
            .map_err(FetchAttemptError::Terminal)?
            .len();
        let exp_len =
            expected_raw_stage_stream_len(m_len, stage_m.total_elems(), stage_m.chunk_elems())
                .map_err(FetchAttemptError::Terminal)?;
        if entry.stream_len != exp_len {
            return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
                "stage {} stream length {} != local formula {exp_len}",
                entry.stage_id,
                entry.stream_len
            )));
        }
    }

    let mut f_at = 0usize;
    while f_at < expected_f_bytes.len() {
        let take = (expected_f_bytes.len() - f_at).min(BOUNDARY_BLOCK_BYTES);
        let by = (Instant::now() + limits.idle).min(deadline);
        read_exact_checked(
            guard.rx.as_mut().unwrap(),
            &mut leased_buf.data[..take],
            by,
            &stop,
            &mut ban_watch,
            &server,
        )
        .await?;
        if leased_buf.data[..take] != expected_f_bytes[f_at..f_at + take] {
            return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
                "incoming FullBoundaryManifest bytes differ from local expectations"
            )));
        }
        f_at += take;
    }

    // Stream requested stage bodies into one private encoded spool, transferring the single
    // leased 64 KiB block into each blocking write (zero extra allocation, P0.4).
    let requested_ids: Vec<StageId> = match scope {
        LoadScope::Full => (0..meta.stage_count).collect(),
        LoadScope::Stage(k) => vec![k],
    };
    let mut spool = io
        .run(|| Ok(tempfile::tempfile()?))
        .await
        .map_err(FetchAttemptError::Terminal)?;
    let mut spool_slices: Vec<(StageId, u64, u64)> = Vec::with_capacity(requested_ids.len());
    let mut spool_offset = 0u64;

    for k in requested_ids {
        let entry = index_entries[usize::from(k)];
        let mut stage_hdr = [0u8; 10];
        let by = (Instant::now() + limits.idle).min(deadline);
        read_exact_checked(
            guard.rx.as_mut().unwrap(),
            &mut stage_hdr,
            by,
            &stop,
            &mut ban_watch,
            &server,
        )
        .await?;
        let hdr_k = u16::from_le_bytes(stage_hdr[0..2].try_into().unwrap());
        let hdr_len = u64::from_le_bytes(stage_hdr[2..10].try_into().unwrap());
        if hdr_k != k || hdr_len != entry.stream_len {
            return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
                "stage body header mismatch for stage {k}"
            )));
        }
        let mut hasher = blake3::Hasher::new();
        let mut rem = entry.stream_len;
        while rem > 0 {
            let take = rem.min(BOUNDARY_BLOCK_BYTES as u64) as usize;
            let by = (Instant::now() + limits.idle).min(deadline);
            read_exact_checked(
                guard.rx.as_mut().unwrap(),
                &mut leased_buf.data[..take],
                by,
                &stop,
                &mut ban_watch,
                &server,
            )
            .await?;
            hasher.update(&leased_buf.data[..take]);
            let mut f_clone = spool
                .try_clone()
                .map_err(|e| FetchAttemptError::Terminal(e.into()))?;
            let block = leased_buf;
            leased_buf = io
                .run(move || {
                    f_clone.write_all(&block.data[..take])?;
                    Ok(block)
                })
                .await
                .map_err(FetchAttemptError::Terminal)?;
            rem -= take as u64;
        }
        if hasher.finalize().as_bytes() != &entry.stream_hash {
            return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
                "stage {k} body hash mismatch against signed index"
            )));
        }
        spool_slices.push((k, spool_offset, entry.stream_len));
        spool_offset += entry.stream_len;
    }

    // Require clean EOF on receive half AND clean FIN acknowledgement on send half (P0.3).
    let eof_by = (Instant::now() + limits.idle).min(deadline);
    expect_eof_checked(
        guard.rx.as_mut().unwrap(),
        eof_by,
        &stop,
        &mut ban_watch,
        &server,
    )
    .await?;
    guard.rx.take();
    let ack_res = tokio::select! {
        biased;
        _ = stop.cancelled() => return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "boundary download cancelled awaiting ack"
        ))),
        _ = wait_banned(&mut ban_watch, &server) => return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "boundary server banned awaiting ack"
        ))),
        r = timeout_at(eof_by, guard.tx.as_mut().unwrap().stopped()) => {
            r.map_err(|_| FetchAttemptError::Transient(anyhow::anyhow!("boundary ack timed out")))?
                .map_err(FetchAttemptError::Transient)?
        }
    };
    if ack_res.is_some() {
        return Err(FetchAttemptError::Transient(anyhow::anyhow!(
            "boundary server stopped reading request"
        )));
    }
    guard.tx.take();

    // Transfer the single `BoundaryRx` lease into the blocking validation worker (P0.4)
    // and check cooperative cancellation/ban after validation returns (P0.3).
    let snapshot_id = pin.snapshot_id();
    let val_stop = stop.clone();
    let validated = io
        .run(move || {
            let _hold_rx_lease = leased_buf.lease;
            struct SectionReader {
                file: Arc<Mutex<File>>,
                pos: u64,
                end: u64,
                stop: CancellationToken,
            }
            impl Read for SectionReader {
                fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                    if self.stop.is_cancelled() {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::Interrupted,
                            "boundary validation cancelled",
                        ));
                    }
                    let rem = self.end.saturating_sub(self.pos);
                    if rem == 0 {
                        return Ok(0);
                    }
                    let cap = (rem as usize).min(buf.len());
                    let mut f = self.file.lock().unwrap();
                    f.seek(SeekFrom::Start(self.pos))?;
                    let n = f.read(&mut buf[..cap])?;
                    self.pos += n as u64;
                    Ok(n)
                }
            }
            spool.flush()?;
            let shared_spool = Arc::new(Mutex::new(spool));
            match scope {
                LoadScope::Full => {
                    let readers: Vec<SectionReader> = spool_slices
                        .iter()
                        .map(|(_, off, len)| SectionReader {
                            file: shared_spool.clone(),
                            pos: *off,
                            end: off + len,
                            stop: val_stop.clone(),
                        })
                        .collect();
                    let set = BoundaryReader::read_all(&expected_manifest, readers)?;
                    Ok(VerifiedDownloadRich::Full(VerifiedFull {
                        identity: expected,
                        source: server,
                        snapshot_id,
                        stamp,
                        set,
                    }))
                }
                LoadScope::Stage(k) => {
                    let (_, off, len) = spool_slices[0];
                    let reader = SectionReader {
                        file: shared_spool,
                        pos: off,
                        end: off + len,
                        stop: val_stop,
                    };
                    let stage = BoundaryReader::read_from(
                        &expected_manifest.stages[usize::from(k)],
                        reader,
                    )?;
                    Ok(VerifiedDownloadRich::Stage(VerifiedStageInstall {
                        identity: expected,
                        source: server,
                        snapshot_id,
                        image: stamp,
                        selected: k,
                        stage,
                    }))
                }
            }
        })
        .await
        .map_err(FetchAttemptError::Terminal)?;

    if stop.is_cancelled() || net.is_banned(&server) || Instant::now() >= deadline {
        return Err(FetchAttemptError::Terminal(anyhow::anyhow!(
            "boundary download invalidated after validation"
        )));
    }
    Ok(validated)
}

/// Generation-specific registered boundary service owning its stop token and active tasks (P1.7).
pub(super) struct RegisteredBoundaryService {
    pub(super) id: u64,
    pub(super) catalog: SharedCatalog,
    pub(super) stop: CancellationToken,
    pub(super) tasks: TaskTracker,
}

/// Active boundary checkpoint serving handle registered on [`Transport`](super::Transport).
pub struct BoundaryService {
    pub(super) id: u64,
    pub(super) service_slot: Arc<Mutex<Option<Arc<RegisteredBoundaryService>>>>,
    pub(super) stop: CancellationToken,
    pub(super) tasks: TaskTracker,
}

impl BoundaryService {
    /// Stops accepting new boundary downloads, cancels active readers for this generation,
    /// compare-removes only this generation from the transport, and awaits active tasks (P1.7).
    pub async fn close(self) -> Result<()> {
        self.stop.cancel();
        {
            let mut slot = self.service_slot.lock().unwrap();
            if slot.as_ref().is_some_and(|s| s.id == self.id) {
                *slot = None;
            }
        }
        self.tasks.close();
        self.tasks.wait().await;
        Ok(())
    }
}

impl Drop for BoundaryService {
    fn drop(&mut self) {
        self.stop.cancel();
        let mut slot = self.service_slot.lock().unwrap();
        if slot.as_ref().is_some_and(|s| s.id == self.id) {
            *slot = None;
        }
        self.tasks.close();
    }
}

/// Iroh `ProtocolHandler` accepting `BOUNDARY_ALPN` connections on the shared `Router`.
#[derive(Clone)]
pub(super) struct BoundaryProtocol {
    pub(super) weak: std::sync::Weak<super::TransportInner>,
    pub(super) service_slot: Arc<Mutex<Option<Arc<RegisteredBoundaryService>>>>,
    pub(super) admission: Arc<BulkAdmission>,
    pub(super) connections: Arc<Mutex<std::collections::HashMap<PeerId, Vec<Connection>>>>,
    pub(super) limits: BoundaryLimits,
}

impl std::fmt::Debug for BoundaryProtocol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BoundaryProtocol")
    }
}

impl ProtocolHandler for BoundaryProtocol {
    async fn accept(&self, c: Connection) -> Result<(), AcceptError> {
        let Some(inner) = self.weak.upgrade() else {
            return Ok(());
        };
        let peer = *c.remote_id().as_bytes();
        if inner.is_banned(&peer) {
            c.close(VarInt::from_u32(RESET_BANNED), b"banned");
            return Ok(());
        }
        let Some(svc) = self.service_slot.lock().unwrap().clone() else {
            c.close(VarInt::from_u32(RESET_OVERLOAD), b"unavailable");
            return Ok(());
        };
        if svc.stop.is_cancelled() {
            c.close(VarInt::from_u32(RESET_CANCEL), b"closing");
            return Ok(());
        }
        {
            let mut conns = self.connections.lock().unwrap();
            if inner.is_banned(&peer) {
                c.close(VarInt::from_u32(RESET_BANNED), b"banned");
                return Ok(());
            }
            let list = conns.entry(peer).or_default();
            list.retain(|existing| existing.close_reason().is_none());
            list.push(c.clone());
        }
        let open_by = Instant::now() + self.limits.opening;
        let accept_res = tokio::select! {
            biased;
            _ = svc.stop.cancelled() => Err(()),
            r = timeout_at(open_by, c.accept_bi()) => r.map_err(|_| ()),
        };
        if let Ok(Ok(pair)) = accept_res
            && !inner.is_banned(&peer)
            && !svc.stop.is_cancelled()
        {
            let mut net =
                super::IrohBoundaryNet::new(inner.clone(), self.admission.clone(), self.limits);
            net.set_stop(svc.stop.clone());
            let io = TokioBoundaryIo(inner.dispatcher.budget.clone());
            let catalog = svc.catalog.clone();
            let done_notify = Arc::new(tokio::sync::Notify::new());
            let notify_c = done_notify.clone();
            svc.tasks.spawn(async move {
                let _ = serve(
                    &net,
                    &io,
                    peer,
                    (IrohSend(pair.0), IrohRecv(pair.1)),
                    &catalog,
                )
                .await;
                notify_c.notify_one();
            });
            loop {
                tokio::select! {
                    biased;
                    _ = svc.stop.cancelled() => {
                        c.close(VarInt::from_u32(RESET_CANCEL), b"service closing");
                        break;
                    }
                    _ = done_notify.notified() => break,
                    extra = c.accept_bi() => {
                        if let Ok((mut s, mut r)) = extra {
                            let _ = s.reset(VarInt::from_u32(RESET_PROTOCOL));
                            let _ = r.stop(VarInt::from_u32(RESET_PROTOCOL));
                        } else {
                            break;
                        }
                    }
                }
            }
        }
        let mut conns = self.connections.lock().unwrap();
        if let Some(list) = conns.get_mut(&peer) {
            list.retain(|existing| {
                existing.stable_id() != c.stable_id() && existing.close_reason().is_none()
            });
            if list.is_empty() {
                conns.remove(&peer);
            }
        }
        Ok(())
    }
}

/// Helper for backoff loops when retrying `Busy`/`Transient` fetch failures.
pub(crate) async fn backoff_sleep(
    delay: &mut Duration,
    deadline: Instant,
    stop: &CancellationToken,
) -> bool {
    let wake = (Instant::now() + *delay).min(deadline);
    *delay = (*delay * 2).min(Duration::from_secs(5));
    tokio::select! {
        biased;
        _ = stop.cancelled() => false,
        _ = sleep(wake.saturating_duration_since(Instant::now())) => Instant::now() < deadline,
    }
}
