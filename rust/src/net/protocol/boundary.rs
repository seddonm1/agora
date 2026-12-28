//! Pure Sans-I/O `agora/boundary/2` checkpoint request/reply wire contract.
//!
//! Defines the invite-keyed request proof, canonical postcard control framing,
//! exact `StageIndexEntry` (`T[k]`), deterministic `snapshot_id` commitment,
//! and exact stage stream byte-length formula.

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use super::{PeerId, RunId};
use crate::{
    core::all_reduce::partition::DEFAULT_CHUNK_ELEMS,
    models::spec::{Digest, LoadScope, StageId},
};

/// Dedicated ALPN isolating bulk checkpoint transfer from SPARTA control/reduction traffic.
pub const BOUNDARY_ALPN: &[u8] = b"agora/boundary/2";
/// Maximum control message byte length for `BoundaryRequest` and `BoundaryReply`.
pub const MAX_BOUNDARY_CONTROL_BYTES: usize = 1_024;
/// Maximum serialized byte length of a single stage manifest `M[k]`.
pub const MAX_STAGE_MANIFEST_BYTES: usize = 1 << 20;
/// Maximum serialized byte length of a complete `FullBoundaryManifest` `F`.
pub const MAX_FULL_MANIFEST_BYTES: usize = 8 << 20;
/// Fixed serialized byte length of one stage index record `T[k]`.
pub const STAGE_INDEX_ENTRY_BYTES: usize = 2 + 8 + 8 + 8 + 32; // 58 bytes

/// Reset/stop error code: normal cancellation.
pub const RESET_CANCEL: u32 = 1;
/// Reset/stop error code: peer banned.
pub const RESET_BANNED: u32 = 2;
/// Reset/stop error code: bulk admission overload.
pub const RESET_OVERLOAD: u32 = 3;
/// Reset/stop error code: protocol/integrity/auth failure.
pub const RESET_PROTOCOL: u32 = 4;

/// Authenticated request body sent by a late-joining peer over `agora/boundary/2`.
///
/// Field order is normative for canonical postcard encoding and MAC signing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestBody {
    /// Wire version (must equal `2`).
    pub version: u8,
    /// Authenticated QUIC client peer ID.
    pub client: PeerId,
    /// Authenticated QUIC server peer ID.
    pub server: PeerId,
    /// Expected compatible run digest.
    pub run_id: RunId,
    /// Expected [`ModelMetadata::digest()`](crate::models::spec::ModelMetadata::digest).
    pub metadata_digest: Digest,
    /// Expected [`Pipeline::digest()`](crate::models::pipeline::Pipeline::digest).
    pub pipeline_digest: Digest,
    /// Expected whole-file SHA-256 of the run's initial full checkpoint.
    pub initial_weights_sha256: Digest,
    /// Pinned snapshot root digest selected from the verified directory or operator config.
    pub snapshot_id: Digest,
    /// Requested scope (`LoadScope::Full` or `LoadScope::Stage(k)`).
    pub scope: LoadScope,
}

impl RequestBody {
    /// Canonical postcard encoding of this request body.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        ensure!(
            self.version == 2,
            "unsupported boundary request version {}",
            self.version
        );
        ensure!(self.client != self.server, "self boundary request");
        Ok(postcard::to_allocvec(self)?)
    }

    /// BLAKE3 hash of the canonical request body bound into [`BoundaryReply::Ready`].
    pub fn request_hash(&self) -> Result<Digest> {
        Ok(*blake3::hash(&self.canonical_bytes()?).as_bytes())
    }
}

/// Complete invite-authenticated boundary request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundaryRequest {
    /// Request parameters.
    pub body: RequestBody,
    /// Keyed BLAKE3 MAC proving invite possession without transmitting the secret.
    pub proof: Digest,
}

/// Metadata header returned inside [`BoundaryReply::Ready`] and bound into `snapshot_id`.
///
/// Field order is normative for canonical postcard encoding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotMeta {
    /// Compatible run digest.
    pub run_id: RunId,
    /// Canonical model metadata digest.
    pub metadata_digest: Digest,
    /// Canonical pipeline digest.
    pub pipeline_digest: Digest,
    /// Initial full checkpoint SHA-256 lineage.
    pub initial_weights_sha256: Digest,
    /// Run SPARTA partition seed.
    pub partition_seed: u64,
    /// Total number of pipeline stages `S`.
    pub stage_count: u16,
    /// Complete model owner version at snapshot capture.
    pub owner_version: u64,
    /// Canonical [`ImageStamp::digest()`](crate::models::spec::ImageStamp::digest).
    pub stamp_digest: Digest,
    /// Exact byte length of canonical `FullBoundaryManifest` `F`.
    pub full_manifest_len: u32,
    /// BLAKE3 hash of `F`.
    pub full_manifest_hash: Digest,
}

/// Single control reply sent by the checkpoint server before streaming `T || F || bodies`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoundaryReply {
    /// Request accepted; payload stream follows immediately.
    Ready {
        /// `BLAKE3(postcard(request.body))`.
        request_hash: Digest,
        /// Exact served snapshot root digest.
        snapshot_id: Digest,
        /// Echoed requested scope.
        scope: LoadScope,
        /// Bound snapshot metadata.
        meta: Box<SnapshotMeta>,
    },
    /// Server bulk admission is saturated; client may retry with backoff.
    Busy,
    /// Requested `snapshot_id` is no longer the active catalog artifact.
    Stale,
    /// Server currently has no active frozen artifact.
    Unavailable,
    /// Identity, lineage, or scope is incompatible with the served run.
    Incompatible,
}

/// Fixed 58-byte stage index entry `T[k]` transmitted for every stage `0..S`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageIndexEntry {
    /// Stage identifier (`0..S`).
    pub stage_id: StageId,
    /// Stage applied SPARTA round watermark.
    pub stage_round: u64,
    /// Stage local parameter version (`1..=owner_version`).
    pub param_version: u64,
    /// Exact total byte length of stage stream `B[k]`.
    pub stream_len: u64,
    /// BLAKE3 hash of complete stage stream `B[k]` (preamble + records + trailer).
    pub stream_hash: Digest,
}

impl StageIndexEntry {
    /// Encodes `T[k]` into its exact 58-byte little-endian layout.
    pub fn to_bytes(&self) -> [u8; STAGE_INDEX_ENTRY_BYTES] {
        let mut out = [0u8; STAGE_INDEX_ENTRY_BYTES];
        out[0..2].copy_from_slice(&self.stage_id.to_le_bytes());
        out[2..10].copy_from_slice(&self.stage_round.to_le_bytes());
        out[10..18].copy_from_slice(&self.param_version.to_le_bytes());
        out[18..26].copy_from_slice(&self.stream_len.to_le_bytes());
        out[26..58].copy_from_slice(&self.stream_hash);
        out
    }

    /// Decodes `T[k]` from its exact 58-byte little-endian layout.
    pub fn from_bytes(bytes: &[u8; STAGE_INDEX_ENTRY_BYTES]) -> Self {
        Self {
            stage_id: u16::from_le_bytes(bytes[0..2].try_into().unwrap()),
            stage_round: u64::from_le_bytes(bytes[2..10].try_into().unwrap()),
            param_version: u64::from_le_bytes(bytes[10..18].try_into().unwrap()),
            stream_len: u64::from_le_bytes(bytes[18..26].try_into().unwrap()),
            stream_hash: bytes[26..58].try_into().unwrap(),
        }
    }
}

/// Computes the invite-derived request MAC key for `agora/boundary/2`.
pub fn derive_request_key(invite_key: &[u8; 32]) -> [u8; 32] {
    blake3::derive_key("agora-v4 boundary-request-v2", invite_key)
}

/// Signs `body` into an authenticated [`BoundaryRequest`] using `invite_key`.
pub fn sign_request(invite_key: &[u8; 32], body: RequestBody) -> Result<BoundaryRequest> {
    let raw = body.canonical_bytes()?;
    let key = derive_request_key(invite_key);
    let proof = *blake3::keyed_hash(&key, &raw).as_bytes();
    Ok(BoundaryRequest { body, proof })
}

/// Verifies `req`'s MAC proof and authenticated `(remote, local)` peer identities.
pub fn verify_request_proof(
    invite_key: &[u8; 32],
    remote: PeerId,
    local: PeerId,
    req: &BoundaryRequest,
) -> Result<Digest> {
    ensure!(
        req.body.version == 2 && req.body.client == remote && req.body.server == local,
        "boundary request identity or version mismatch"
    );
    let raw = req.body.canonical_bytes()?;
    let key = derive_request_key(invite_key);
    let expected = blake3::keyed_hash(&key, &raw);
    let actual = blake3::Hash::from_bytes(req.proof);
    ensure!(expected == actual, "invalid boundary request proof");
    Ok(*blake3::hash(&raw).as_bytes())
}

/// Computes the exact byte length of a `Raw(Fp32)` stage boundary stream `B[k]`:
/// `4 + len(M[k]) + 4*P + 61*ceil(P/chunk_elems) + 32`.
pub fn expected_raw_stage_stream_len(
    manifest_len: usize,
    param_elems: u64,
    chunk_elems: usize,
) -> Result<u64> {
    ensure!(
        manifest_len > 0 && manifest_len <= MAX_STAGE_MANIFEST_BYTES,
        "stage manifest length out of bounds"
    );
    ensure!(
        (1..=DEFAULT_CHUNK_ELEMS).contains(&chunk_elems),
        "invalid boundary chunk_elems"
    );
    ensure!(param_elems > 0, "empty stage parameters");
    let frames = param_elems.div_ceil(chunk_elems as u64);
    let data_bytes = param_elems
        .checked_mul(4)
        .context("boundary FP32 data overflow")?;
    // Per frame: 20-byte header + 9-byte Raw(Fp32) codec header + 32-byte BLAKE3 tag = 61 bytes.
    let frame_overhead = frames
        .checked_mul(61)
        .context("boundary frame overhead overflow")?;
    4u64.checked_add(u64::try_from(manifest_len)?)
        .and_then(|v| v.checked_add(data_bytes))
        .and_then(|v| v.checked_add(frame_overhead))
        .and_then(|v| v.checked_add(32))
        .context("boundary stream length overflow")
}

/// Computes the canonical content-addressed root `snapshot_id`:
/// `BLAKE3("agora-boundary-snapshot-v2" || postcard(meta) || T[0] || ... || T[S-1])`.
pub fn compute_snapshot_id(meta: &SnapshotMeta, entries: &[StageIndexEntry]) -> Result<Digest> {
    ensure!(
        entries.len() == usize::from(meta.stage_count) && meta.stage_count > 0,
        "snapshot index length mismatch"
    );
    ensure!(
        meta.full_manifest_len > 0 && (meta.full_manifest_len as usize) <= MAX_FULL_MANIFEST_BYTES,
        "full manifest length out of bounds"
    );
    let meta_bytes = postcard::to_allocvec(meta)?;
    let mut h = blake3::Hasher::new();
    h.update(b"agora-boundary-snapshot-v2");
    h.update(&meta_bytes);
    for (idx, e) in entries.iter().enumerate() {
        ensure!(
            usize::from(e.stage_id) == idx,
            "stage index entry {} out of order at {idx}",
            e.stage_id
        );
        h.update(&e.to_bytes());
    }
    Ok(*h.finalize().as_bytes())
}

/// Encodes a bounded `agora/boundary/2` control frame (`u32 LE len || exact postcard`).
pub fn encode_control<T: Serialize>(msg: &T) -> Result<Vec<u8>> {
    let body = postcard::to_allocvec(msg)?;
    ensure!(
        (1..=MAX_BOUNDARY_CONTROL_BYTES).contains(&body.len()),
        "boundary control frame exceeds {MAX_BOUNDARY_CONTROL_BYTES} bytes"
    );
    let mut framed = Vec::with_capacity(4 + body.len());
    framed.extend_from_slice(&(body.len() as u32).to_le_bytes());
    framed.extend_from_slice(&body);
    Ok(framed)
}

/// Decodes and canonically verifies a bounded `agora/boundary/2` control body.
pub fn decode_control_body<T: Serialize + DeserializeOwned>(body: &[u8]) -> Result<T> {
    ensure!(
        (1..=MAX_BOUNDARY_CONTROL_BYTES).contains(&body.len()),
        "boundary control body length out of bounds"
    );
    let (val, trailing): (T, &[u8]) = postcard::take_from_bytes(body)?;
    ensure!(trailing.is_empty(), "trailing bytes in boundary control");
    let canonical = postcard::to_allocvec(&val)?;
    if canonical != body {
        bail!("noncanonical postcard encoding in boundary control");
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_control_proof_and_length_math() -> Result<()> {
        let key = [0x42; 32];
        let body = RequestBody {
            version: 2,
            client: [1; 32],
            server: [2; 32],
            run_id: [3; 32],
            metadata_digest: [4; 32],
            pipeline_digest: [5; 32],
            initial_weights_sha256: [6; 32],
            snapshot_id: [7; 32],
            scope: LoadScope::Full,
        };
        let req = sign_request(&key, body.clone())?;
        let hash = verify_request_proof(&key, [1; 32], [2; 32], &req)?;
        assert_eq!(hash, body.request_hash()?);

        // Wrong key or wrong peer fails proof.
        assert!(verify_request_proof(&[0x43; 32], [1; 32], [2; 32], &req).is_err());
        assert!(verify_request_proof(&key, [9; 32], [2; 32], &req).is_err());

        // Control roundtrip and trailing-byte rejection.
        let framed = encode_control(&req)?;
        let len = u32::from_le_bytes(framed[0..4].try_into().unwrap()) as usize;
        assert_eq!(len + 4, framed.len());
        let decoded: BoundaryRequest = decode_control_body(&framed[4..])?;
        assert_eq!(decoded, req);

        // Exact OLMicro unsplit 526-frame math check.
        let p = 275_493_760u64;
        let expected_frames = p.div_ceil(524_288);
        assert_eq!(expected_frames, 526);
        let len = expected_raw_stage_stream_len(1234, p, 524_288)?;
        assert_eq!(len, 4 + 1234 + 4 * p + 61 * 526 + 32);

        // Snapshot ID binds every stage index entry.
        let e0 = StageIndexEntry {
            stage_id: 0,
            stage_round: 3,
            param_version: 5,
            stream_len: 1000,
            stream_hash: [0xaa; 32],
        };
        assert_eq!(StageIndexEntry::from_bytes(&e0.to_bytes()), e0);
        let meta = SnapshotMeta {
            run_id: [3; 32],
            metadata_digest: [4; 32],
            pipeline_digest: [5; 32],
            initial_weights_sha256: [6; 32],
            partition_seed: 1337,
            stage_count: 1,
            owner_version: 5,
            stamp_digest: [8; 32],
            full_manifest_len: 200,
            full_manifest_hash: [9; 32],
        };
        let id1 = compute_snapshot_id(&meta, &[e0])?;
        let mut e0_mut = e0;
        e0_mut.stream_hash[0] ^= 1;
        let id2 = compute_snapshot_id(&meta, &[e0_mut])?;
        assert_ne!(id1, id2);
        Ok(())
    }
}
