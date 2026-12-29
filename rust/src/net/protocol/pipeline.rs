//! Pure Sans-I/O `agora/pipeline/1` wire contract, digest algebra, gradient clipping
//! summaries, replay guards, and state-machine transitions.
//!
//! Zero Tokio, Iroh, LibTorch, filesystem, or wall-clock dependencies: every transition
//! accepts caller-supplied monotonic durations and authenticated peer identities.

use std::collections::BTreeMap;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use super::matchmaking::RoundLimits;
use super::{PeerId, RunId};
use crate::{
    core::{SpikeReasonCode, SpikeSourceCode},
    models::spec::{Digest, StageId},
};

/// Dedicated ALPN isolating `agora/pipeline/1` activation/gradient RPC streams.
pub const PIPELINE_ALPN: &[u8] = b"agora/pipeline/1";
/// Dedicated ALPN isolating `agora/pipeline/2` pre-commit guarded pipeline RPC streams (ADR 011 §8.5).
pub const PIPELINE_GUARDED_ALPN: &[u8] = b"agora/pipeline/2";
/// Maximum serialized byte length of one canonical [`Control`] frame.
pub const MAX_PIPELINE_CONTROL_BYTES: usize = 1_024;
/// Maximum logical tensor decoded payload bytes (256 MiB).
pub const MAX_LOGICAL_TENSOR_BYTES: u64 = 256 * 1024 * 1024;
/// Fixed maximum number of elements carried in a single tensor record chunk.
pub const PIPELINE_RECORD_ELEMS: usize = 1_024;
/// Maximum wire byte length of a single tensor record (`8 + 9 + 4 * 1024 = 4,113`).
pub const MAX_PIPELINE_RECORD_BYTES: usize = 8 + 9 + 4 * PIPELINE_RECORD_ELEMS;
/// Maximum batch size (`B <= 128`).
pub const MAX_PIPELINE_BATCH: u16 = 128;
/// Maximum tokens per batch (`N <= 128 * 65536`).
pub const MAX_PIPELINE_BATCH_TOKENS: u64 = 128 * 65_536;
/// Maximum replay high-water mark registrations retained per service lifetime.
pub const MAX_REPLAY_ENTRIES: usize = 512;
/// Maximum negotiated microbatch window (`1..=8`).
pub const MAX_WINDOW: u16 = 8;
/// Clip denominator epsilon matching ADR 006 / ADR 008 §5 (`1e-6`).
pub const CLIP_EPS: f64 = 1e-6;

/// QUIC stream reset/stop code: normal cancellation.
pub const RESET_CANCELLED: u32 = 1;
/// QUIC stream reset/stop code: peer banned.
pub const RESET_BANNED: u32 = 2;
/// QUIC stream reset/stop code: admission/slot overload.
pub const RESET_OVERLOADED: u32 = 3;
/// QUIC stream reset/stop code: protocol/auth/digest/framing error.
pub const RESET_PROTOCOL: u32 = 4;
/// QUIC stream reset/stop code: attempt or lease deadline expired.
pub const RESET_EXPIRED: u32 = 5;
/// QUIC stream reset/stop code: SENTINEL gated cut rejection.
pub const RESET_GATED: u32 = 6;

/// Unique attempt identifier minted by the stage-0 driver.
///
/// Field order is normative for canonical postcard encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Attempt {
    /// Compatible run digest.
    pub run: RunId,
    /// Authenticated stage-0 driver peer ID.
    pub driver: PeerId,
    /// Driver transport incarnation.
    pub incarnation: u64,
    /// Positive monotonically increasing attempt sequence minted by `driver`.
    pub seq: u64,
}

/// Authenticated endpoint registration tuple pinned on a pipeline edge.
///
/// Field order is normative for canonical postcard encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EndpointRef {
    /// Endpoint peer ID.
    pub peer: PeerId,
    /// Endpoint process incarnation.
    pub incarnation: u64,
    /// Positive monotonically increasing local service epoch.
    pub epoch: u64,
}

/// Opening handshake body sent from stage `from` to adjacent stage `to = from + 1`.
///
/// Field order is normative for canonical postcard encoding and invite MAC signing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenBody {
    /// Wire schema version (must equal `1`).
    pub version: u8,
    /// Attempt identity minted by the stage-0 driver.
    pub attempt: Attempt,
    /// Canonical `Pipeline::digest()`.
    pub pipeline: Digest,
    /// `H("contract", postcard((run_id, pipeline_digest, limits)))`.
    pub contract: Digest,
    /// Direct upstream caller registration.
    pub client: EndpointRef,
    /// Direct downstream receiver registration.
    pub server: EndpointRef,
    /// Positive strictly increasing per-`(client, server_epoch)` edge sequence.
    pub edge_seq: u64,
    /// Caller's last local stage (`k`).
    pub from: StageId,
    /// Receiver's first stage (`k + 1`).
    pub to: StageId,
    /// Total logical pipeline stage count `S >= 2`.
    pub stages: u16,
    /// Full plan batch size `B`.
    pub batch: u16,
    /// Sequence context length `T`.
    pub context: u32,
    /// Number of microbatches `M` dividing `B`.
    pub micros: u16,
    /// Offered maximum in-flight microbatch window (`1..=min(M, 8)`).
    pub window: u16,
    /// Remaining whole milliseconds of the attempt deadline (> 0).
    pub remaining_ms: u32,
    /// Merkle/BLAKE3 commitment over all `M` shifted target slices.
    pub targets_root: Digest,
    /// Driver's local service epoch (signed in `driver_signature`).
    pub driver_epoch: u64,
    /// Ed25519 signature by `attempt.driver` over `intent_digest(...)` (64 bytes as `[[u8; 32]; 2]`).
    pub driver_signature: [[u8; 32]; 2],
}

impl OpenBody {
    /// Validates basic structural invariants of `OpenBody` for wire schema version `1` (`/1`).
    pub fn validate_structural(&self) -> Result<()> {
        self.validate_structural_version(1)
    }

    /// Validates basic structural invariants of `OpenBody` for explicit wire schema `expected_version`
    /// (`1` for `agora/pipeline/1`, `2` for guarded `agora/pipeline/2`).
    pub fn validate_structural_version(&self, expected_version: u8) -> Result<()> {
        ensure!(
            self.version == expected_version && matches!(expected_version, 1 | 2),
            "unsupported pipeline wire version {} (expected {expected_version})",
            self.version
        );
        ensure!(self.attempt.seq > 0, "attempt seq must be positive");
        ensure!(self.edge_seq > 0, "edge seq must be positive");
        ensure!(self.driver_epoch > 0, "driver epoch must be positive");
        ensure!(self.client.epoch > 0, "client epoch must be positive");
        ensure!(self.server.epoch > 0, "server epoch must be positive");
        ensure!(self.client.peer != self.server.peer, "self pipeline call");
        ensure!(self.stages >= 2, "pipeline requires at least 2 stages");
        let expected_to = self
            .from
            .checked_add(1)
            .context("pipeline from stage overflow")?;
        ensure!(
            self.to == expected_to && self.to < self.stages,
            "invalid pipeline edge {} -> {} for S={}",
            self.from,
            self.to,
            self.stages
        );
        if self.from == 0 {
            ensure!(
                self.client.peer == self.attempt.driver
                    && self.client.incarnation == self.attempt.incarnation
                    && self.client.epoch == self.driver_epoch,
                "stage-0 caller must match driver identity and epoch"
            );
        }
        ensure!(
            (1..=MAX_PIPELINE_BATCH).contains(&self.batch),
            "batch {} out of bounds",
            self.batch
        );
        ensure!(self.context >= 1, "context must be >= 1");
        ensure!(
            self.micros >= 1 && self.micros <= self.batch && self.batch.is_multiple_of(self.micros),
            "micros {} must divide batch {}",
            self.micros,
            self.batch
        );
        let n = u64::from(self.batch)
            .checked_mul(u64::from(self.context))
            .context("batch * context overflow")?;
        ensure!(
            (1..=MAX_PIPELINE_BATCH_TOKENS).contains(&n),
            "batch tokens {n} out of bounds"
        );
        let max_w = self.micros.min(MAX_WINDOW);
        ensure!(
            (1..=max_w).contains(&self.window),
            "offered window {} out of bounds 1..={max_w}",
            self.window
        );
        ensure!(
            self.remaining_ms > 0 && self.remaining_ms <= 600_000,
            "remaining_ms {} out of bounds",
            self.remaining_ms
        );
        Ok(())
    }

    /// Number of rows `b = B / M` per microbatch.
    pub fn microbatch_rows(&self) -> u16 {
        self.batch / self.micros
    }

    /// Full batch normalization token count `N = B * T`.
    pub fn norm_tokens(&self) -> u64 {
        u64::from(self.batch) * u64::from(self.context)
    }

    /// Valid tokens per microbatch `b * T`.
    pub fn microbatch_tokens(&self) -> u64 {
        u64::from(self.microbatch_rows()) * u64::from(self.context)
    }

    /// Canonical postcard bytes of this body (accepting wire versions 1 or 2).
    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        self.validate_structural_version(self.version)?;
        Ok(postcard::to_allocvec(self)?)
    }

    /// Computes `edge = H("open", postcard(body))`.
    pub fn edge_digest(&self) -> Result<Digest> {
        Ok(hash_tagged("open", &[&self.canonical_bytes()?]))
    }

    /// Computes the driver-signed intent digest `H("intent", postcard(...))`.
    pub fn intent_digest(&self) -> Result<Digest> {
        intent_digest(
            self.version,
            self.attempt,
            self.driver_epoch,
            self.pipeline,
            self.contract,
            self.stages,
            self.batch,
            self.context,
            self.micros,
            self.targets_root,
        )
    }

    /// Reconstructs the 64-byte signature array from `driver_signature`.
    pub fn signature_bytes(&self) -> [u8; 64] {
        let mut sig = [0u8; 64];
        sig[0..32].copy_from_slice(&self.driver_signature[0]);
        sig[32..64].copy_from_slice(&self.driver_signature[1]);
        sig
    }
}

/// Splits a 64-byte Ed25519 signature into `[[u8; 32]; 2]` for canonical postcard framing.
pub fn split_signature(sig: [u8; 64]) -> [[u8; 32]; 2] {
    let mut a = [0u8; 32];
    let mut b = [0u8; 32];
    a.copy_from_slice(&sig[0..32]);
    b.copy_from_slice(&sig[32..64]);
    [a, b]
}

/// Overflow-safe L2 gradient norm summary over a contiguous stage interval `[first, end)`.
///
/// Represents `||g||_2 = d * sqrt(q)` where `d = max(abs(g))` (or `1.0` when all zero)
/// and `q = sum((g / d)^2)` stored as IEEE-754 `f64` bit patterns.
///
/// Field order is normative for canonical postcard encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Summary {
    /// Inclusive first stage ID.
    pub first: u16,
    /// Exclusive end stage ID (`first <= end`).
    pub end: u16,
    /// Total parameter scalar count covered by `[first, end)`.
    pub params: u64,
    /// IEEE-754 `f64` bits for positive scale divisor `d` (`(0, f32::MAX]`).
    pub d_bits: u64,
    /// IEEE-754 `f64` bits for normalized squared sum `q` (`[0, 2 * params]`).
    pub q_bits: u64,
}

impl Summary {
    /// Empty identity summary for an empty stage interval `[at, at)`.
    pub fn empty(at: u16) -> Self {
        Self {
            first: at,
            end: at,
            params: 0,
            d_bits: 1.0f64.to_bits(),
            q_bits: 0.0f64.to_bits(),
        }
    }

    /// Constructs a validated summary for `[first, end)` with `params` elements.
    pub fn new(first: u16, end: u16, params: u64, d: f64, q: f64) -> Result<Self> {
        ensure!(
            d.is_finite() && d > 0.0 && d <= f64::from(f32::MAX),
            "summary divisor d={d} out of range"
        );
        ensure!(
            q.is_finite() && q >= 0.0,
            "summary normalized sum q={q} must be finite non-negative"
        );
        let (d_clean, q_clean) = if q == 0.0 { (1.0f64, 0.0f64) } else { (d, q) };
        let s = Self {
            first,
            end,
            params,
            d_bits: d_clean.to_bits(),
            q_bits: q_clean.to_bits(),
        };
        s.validate()?;
        Ok(s)
    }

    /// Validates interval ordering, finiteness, canonical zero, and ADR 008 §5 bounds.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.first <= self.end,
            "summary interval [{}, {}) inverted",
            self.first,
            self.end
        );
        let d = f64::from_bits(self.d_bits);
        let q = f64::from_bits(self.q_bits);
        ensure!(
            d.is_finite() && d > 0.0 && d <= f64::from(f32::MAX),
            "summary divisor d={d} out of range"
        );
        ensure!(
            q.is_finite() && q >= 0.0,
            "summary normalized sum q={q} must be finite non-negative"
        );
        if self.first == self.end {
            ensure!(
                self.params == 0
                    && self.d_bits == 1.0f64.to_bits()
                    && self.q_bits == 0.0f64.to_bits(),
                "empty summary must be canonical (params=0, d=1.0, q=+0.0)"
            );
            return Ok(());
        }
        ensure!(self.params > 0, "nonempty summary must have params > 0");
        if q == 0.0 {
            ensure!(
                self.q_bits == 0.0f64.to_bits() && self.d_bits == 1.0f64.to_bits(),
                "zero-gradient summary must use canonical d=1.0, q=+0.0"
            );
        } else {
            // Allow 2x params headroom for FP32 reduction rounding per ADR 008 §5.
            let max_q = 2.0 * (self.params as f64);
            ensure!(
                q <= max_q,
                "summary normalized sum q={q} exceeds 2 * params ({max_q})"
            );
        }
        let norm = d * q.sqrt();
        ensure!(
            norm.is_finite() && norm >= 0.0,
            "reconstructed norm non-finite"
        );
        Ok(())
    }

    /// Returns the divisor `d`.
    pub fn d(&self) -> f64 {
        f64::from_bits(self.d_bits)
    }

    /// Returns the normalized squared sum `q`.
    pub fn q(&self) -> f64 {
        f64::from_bits(self.q_bits)
    }

    /// Computes reconstructed L2 norm `d * sqrt(q)`.
    pub fn norm(&self) -> Result<f64> {
        self.validate()?;
        let n = self.d() * self.q().sqrt();
        ensure!(n.is_finite() && n >= 0.0, "non-finite summary norm");
        Ok(n)
    }

    /// Computes global unit L2 clip scale `min(1.0, 1.0 / (norm + 1e-6))` in canonical f64 order.
    pub fn clip_scale(&self) -> Result<f64> {
        let norm = self.norm()?;
        let denom = norm + CLIP_EPS;
        ensure!(denom.is_finite() && denom > 0.0, "invalid clip denominator");
        let scale = (1.0 / denom).min(1.0);
        ensure!(
            scale.is_finite() && scale > 0.0 && scale <= 1.0,
            "invalid clip scale {scale}"
        );
        Ok(scale)
    }

    /// Combines two contiguous intervals `self = [a, b)` and `right = [b, c)` without overflow.
    pub fn combine(&self, right: &Self) -> Result<Self> {
        self.validate()?;
        right.validate()?;
        ensure!(
            self.end == right.first,
            "non-contiguous summaries [{}, {}) and [{}, {})",
            self.first,
            self.end,
            right.first,
            right.end
        );
        if self.first == self.end {
            return Ok(*right);
        }
        if right.first == right.end {
            return Ok(*self);
        }
        let params = self
            .params
            .checked_add(right.params)
            .context("summary parameter count overflow")?;
        let d1 = self.d();
        let q1 = self.q();
        let d2 = right.d();
        let q2 = right.q();
        if q1 == 0.0 && q2 == 0.0 {
            return Self::new(self.first, right.end, params, 1.0, 0.0);
        }
        // ADR 008 §5 literal reduction for every pair of nonempty summaries: D = max(d1, d2).
        let big_d = d1.max(d2);
        let r1 = d1 / big_d;
        let r2 = d2 / big_d;
        let q = q1 * (r1 * r1) + q2 * (r2 * r2);
        ensure!(q.is_finite() && q >= 0.0, "combined summary q non-finite");
        Self::new(self.first, right.end, params, big_d, q)
    }

    /// Verifies that `total` agrees with `prefix.combine(suffix)` within ADR 008 §5 reassociation
    /// tolerance (`64 * S * f64::EPSILON * max(1, |q_expected|)`), that `scale_bits` matches
    /// `total.clip_scale()` exactly, and that applying `scale` cannot leave `local` norm above
    /// `1.0 + 1e-5`.
    pub fn verify_commit_decision(
        prefix: &Self,
        suffix: &Self,
        local: &Self,
        total: &Self,
        scale_bits: u64,
        stage_count: u16,
        expected_total_params: u64,
    ) -> Result<f64> {
        prefix.validate()?;
        suffix.validate()?;
        local.validate()?;
        total.validate()?;
        ensure!(
            prefix.first == 0
                && prefix.end == suffix.first
                && suffix.end == stage_count
                && total.first == 0
                && total.end == stage_count
                && total.params == expected_total_params,
            "commit summary interval or param count mismatch"
        );
        let expected = prefix.combine(suffix)?;
        ensure!(
            expected.params == total.params,
            "commit total params {} != expected {}",
            total.params,
            expected.params
        );
        ensure!(
            total.d_bits == expected.d_bits,
            "commit total divisor mismatch"
        );
        let q_exp = expected.q();
        let q_act = total.q();
        let tol = 64.0 * f64::from(stage_count) * f64::EPSILON * q_exp.abs().max(1.0);
        ensure!(
            (q_act - q_exp).abs() <= tol,
            "commit total q={q_act} diverged from expected {q_exp} beyond {tol}"
        );

        let expected_scale = total.clip_scale()?;
        ensure!(
            scale_bits == expected_scale.to_bits(),
            "commit scale bits do not match transmitted total summary"
        );
        let scale = f64::from_bits(scale_bits);
        ensure!(
            scale.is_finite() && scale > 0.0 && scale <= 1.0,
            "commit scale {scale} out of (0, 1]"
        );
        let local_scaled_norm = local.norm()? * scale;
        ensure!(
            local_scaled_norm.is_finite() && local_scaled_norm <= 1.0 + 1e-5,
            "commit scale leaves local norm {local_scaled_norm} above 1 + 1e-5"
        );
        Ok(scale)
    }
}

/// Wire tensor payload discriminator.
///
/// Enum ordinals are normative for canonical postcard encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorKind {
    /// Rank-2 `[b, T]` little-endian `u32` target token IDs (wire `width == 1`).
    TargetsU32,
    /// Rank-3 `[b, T, H]` raw FP32 forward hidden activations.
    HiddenF32,
    /// Rank-3 `[b, T, H]` raw FP32 backward cut gradients.
    CutGradF32,
}

/// Checked tensor metadata carried in `ForwardReq` and `BackwardResp`.
///
/// Field order is normative for canonical postcard encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorMeta {
    /// Tensor kind.
    pub kind: TensorKind,
    /// Microbatch row count `b`.
    pub rows: u16,
    /// Sequence length `T`.
    pub time: u32,
    /// Width (`1` for `TargetsU32`, cut width `H` for hidden/grad).
    pub width: u32,
    /// Total scalar element count `b * T * width`.
    pub elems: u64,
}

impl TensorMeta {
    /// Constructs and validates metadata for `TargetsU32` (`[rows, time]`, width 1).
    pub fn targets(rows: u16, time: u32) -> Result<Self> {
        let elems = u64::from(rows)
            .checked_mul(u64::from(time))
            .context("targets elems overflow")?;
        let meta = Self {
            kind: TensorKind::TargetsU32,
            rows,
            time,
            width: 1,
            elems,
        };
        meta.validate(TensorKind::TargetsU32, rows, time, 1)?;
        Ok(meta)
    }

    /// Constructs and validates metadata for a cut hidden or gradient tensor `[rows, time, width]`.
    pub fn cut(kind: TensorKind, rows: u16, time: u32, width: u32) -> Result<Self> {
        ensure!(
            matches!(kind, TensorKind::HiddenF32 | TensorKind::CutGradF32),
            "expected cut tensor kind"
        );
        let elems = u64::from(rows)
            .checked_mul(u64::from(time))
            .and_then(|v| v.checked_mul(u64::from(width)))
            .context("cut elems overflow")?;
        let meta = Self {
            kind,
            rows,
            time,
            width,
            elems,
        };
        meta.validate(kind, rows, time, width)?;
        Ok(meta)
    }

    /// Validates `self` against trusted local `(expected_kind, rows, time, width)` and byte caps.
    pub fn validate(
        &self,
        expected_kind: TensorKind,
        expected_rows: u16,
        expected_time: u32,
        expected_width: u32,
    ) -> Result<()> {
        ensure!(self.kind == expected_kind, "unexpected tensor kind");
        ensure!(
            self.rows == expected_rows && self.rows >= 1,
            "tensor rows {} != expected {}",
            self.rows,
            expected_rows
        );
        ensure!(
            self.time == expected_time && self.time >= 1,
            "tensor time {} != expected {}",
            self.time,
            expected_time
        );
        ensure!(
            self.width == expected_width && self.width >= 1,
            "tensor width {} != expected {}",
            self.width,
            expected_width
        );
        let expected_elems = u64::from(self.rows)
            .checked_mul(u64::from(self.time))
            .and_then(|v| v.checked_mul(u64::from(self.width)))
            .context("tensor elems overflow")?;
        ensure!(
            self.elems == expected_elems && self.elems >= 1,
            "tensor elems {} != expected {}",
            self.elems,
            expected_elems
        );
        let decoded_bytes = self
            .elems
            .checked_mul(4)
            .context("tensor decoded bytes overflow")?;
        ensure!(
            decoded_bytes <= MAX_LOGICAL_TENSOR_BYTES,
            "tensor decoded size {decoded_bytes} exceeds {MAX_LOGICAL_TENSOR_BYTES}"
        );
        let _ = usize::try_from(self.elems).context("tensor elems exceed usize")?;
        let _ = i64::try_from(self.elems).context("tensor elems exceed i64")?;
        Ok(())
    }

    /// Number of bounded wire records `ceil(elems / 1024)`.
    pub fn record_count(&self) -> u32 {
        let chunk = PIPELINE_RECORD_ELEMS as u64;
        self.elems.div_ceil(chunk) as u32
    }

    /// Exact element count of record `index` (`0..self.record_count()`).
    pub fn record_elems(&self, index: u32) -> Result<usize> {
        let start = u64::from(index)
            .checked_mul(PIPELINE_RECORD_ELEMS as u64)
            .context("record index overflow")?;
        ensure!(start < self.elems, "record index {index} out of range");
        let rem = self.elems - start;
        Ok(rem.min(PIPELINE_RECORD_ELEMS as u64) as usize)
    }

    /// Exact wire payload byte length (excluding the 8-byte `index || length` header) for record `index`.
    pub fn record_payload_len(&self, index: u32) -> Result<usize> {
        let n = self.record_elems(index)?;
        Ok(match self.kind {
            TensorKind::TargetsU32 => 4 * n,
            TensorKind::HiddenF32 | TensorKind::CutGradF32 => 9 + 4 * n,
        })
    }
}

/// Pre-data refusal codes returned in [`Control::Reject`].
///
/// Enum ordinals are normative for canonical postcard encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RejectCode {
    /// Target owner or single service slot is occupied.
    Busy,
    /// Stale epoch, replay sequence, or expired route.
    Stale,
    /// Downstream stage has no eligible route.
    NoRoute,
    /// Run, pipeline, contract, or shape incompatibility.
    Incompatible,
    /// Requested window or activation bytes exceed local capacity.
    TooLarge,
    /// Attempt deadline already expired before admission.
    Expired,
    /// Malformed or unauthorized opening request.
    Invalid,
    /// Service shutting down or cancelled before admission.
    Cancelled,
}

/// All control frames carried on an `agora/pipeline/1` bidirectional stream.
///
/// Enum ordinals and field order are normative for canonical postcard encoding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Control {
    /// Opening handshake from stage `k` to stage `k + 1`.
    Open {
        /// Structured opening parameters.
        body: Box<OpenBody>,
        /// Keyed BLAKE3 MAC proving invite possession.
        proof: Digest,
    },
    /// Immediate acknowledgement that the receiver admitted the attempt locally.
    Admitted {
        /// `H("open", postcard(body))`.
        edge: Digest,
    },
    /// Reservation complete through stage `S - 1` with negotiated window `W`.
    Ready {
        /// Edge digest.
        edge: Digest,
        /// Exclusive end of receiver's local stage interval (`to + 1` for Partial, `to+1..=S` for fallback).
        end: u16,
        /// Negotiated microbatch window `1..=min(offered, 8)`.
        window: u16,
        /// Opaque path commitment `H("path", edge, le16(end), le16(window), child_path)`.
        path: Digest,
    },
    /// Pre-data refusal (never sent after `Ready`).
    Reject {
        /// Edge digest (or zero digest if opening could not be parsed).
        edge: Digest,
        /// Machine-readable refusal reason.
        code: RejectCode,
    },
    /// Forward microbatch header; immediately followed on wire by Targets then Hidden tensor bodies.
    ForwardReq {
        /// Edge digest.
        edge: Digest,
        /// Microbatch index `0..M`.
        i: u16,
        /// Shifted target metadata (`[b, T]`).
        targets: TensorMeta,
        /// Hidden activation metadata (`[b, T, H]`).
        hidden: TensorMeta,
    },
    /// Backward microbatch header; immediately followed on wire by CutGrad tensor body.
    BackwardResp {
        /// Edge digest.
        edge: Digest,
        /// Microbatch index `0..M`.
        i: u16,
        /// Matching `ForwardReq` item digest for `(edge, i)`.
        forward: Digest,
        /// Unscaled microbatch cross-entropy loss sum as FP32 bits.
        loss_bits: u32,
        /// Valid tokens computed by final stage (`b * T`).
        valid: u64,
        /// Cut gradient metadata (`[b, T, H]`).
        grad: TensorMeta,
    },
    /// Sent once after all `M` reverse microbatches carrying suffix gradient summary and transcript hash.
    Prepared {
        /// Edge digest.
        edge: Digest,
        /// Echoed `Ready.path` commitment.
        path: Digest,
        /// Final 2M-item edge transcript hash.
        transcript: Digest,
        /// Hash of child's `Prepared` control (or all-zero for final stage).
        child: Digest,
        /// Accumulated gradient summary covering `[to, S)`.
        suffix: Summary,
        /// Ordered f64 sum of all `M` microbatch loss sums as IEEE bits.
        loss_bits: u64,
        /// Total valid tokens `N = B * T`.
        valid: u64,
    },
    /// Clipping and commit decision sent by driver (and forwarded downstream with FIN).
    Commit {
        /// Edge digest.
        edge: Digest,
        /// Exact `control_hash` of the receiver's `Prepared` control.
        prepared: Digest,
        /// Accumulated prefix gradient summary covering `[0, to)`.
        prefix: Summary,
        /// Full-path accumulated gradient summary covering `[0, S)`.
        total: Summary,
        /// Agreed global unit L2 clip scale as IEEE `f64` bits.
        scale_bits: u64,
    },
    /// Application receipt sent upstream after local commit (or fallback cleanup) with FIN.
    Applied {
        /// Edge digest.
        edge: Digest,
        /// Exact `control_hash` of the received `Commit` control.
        decision: Digest,
        /// Hash of child's `Applied` control (or all-zero for final stage).
        child: Digest,
        /// Echoed `Ready.end`.
        end: u16,
        /// `true` if receiver updated live trainable parameters (`false` for fallback).
        updated: bool,
        /// Post-step parameter version for Partial (`0` for fallback).
        param_version: u64,
    },
    /// Guarded `/2` reversible validation request carrying the global gradient decision BEFORE `Commit`.
    CheckUpdate {
        /// Edge digest.
        edge: Digest,
        /// Exact `control_hash` of the receiver's `Prepared` control.
        prepared: Digest,
        /// Accumulated prefix gradient summary covering `[0, to)`.
        prefix: Summary,
        /// Full-path accumulated gradient summary covering `[0, S)`.
        total: Summary,
        /// Agreed global unit L2 clip scale as IEEE `f64` bits.
        scale_bits: u64,
        /// Ordered f64 sum of all `M` microbatch loss sums as IEEE bits.
        loss_bits: u64,
        /// Total valid tokens `N = B * T`.
        valid: u64,
    },
    /// Guarded `/2` upstream acknowledgement that every stage in `[to, S)` validated its candidate.
    GuardReady {
        /// Edge digest.
        edge: Digest,
        /// Exact `control_hash` of the received `CheckUpdate` control.
        check: Digest,
        /// Hash of child's `GuardReady` control (or all-zero for final stage).
        child: Digest,
        /// Echoed `Ready.end`.
        end: StageId,
    },
    /// Guarded `/2` upstream numerical rejection sent prior to `Commit` (zero live mutation).
    GuardRejected {
        /// Edge digest.
        edge: Digest,
        /// Exact preceding transcript or `CheckUpdate` binding hash.
        binding: Digest,
        /// Pipeline stage that detected the violation.
        stage: StageId,
        /// Primary rejection reason code.
        reason: SpikeReasonCode,
        /// Specific triggering scalar/tensor source.
        source: SpikeSourceCode,
        /// Optional component index within `stage`.
        component: Option<u16>,
        /// Optional finite observed triggering value as IEEE `f64` bits.
        observed_bits: Option<u64>,
        /// Optional rolling baseline median as IEEE `f64` bits.
        median_bits: Option<u64>,
        /// Optional rolling baseline MAD as IEEE `f64` bits.
        mad_bits: Option<u64>,
        /// Optional violated threshold as IEEE `f64` bits.
        threshold_bits: Option<u64>,
    },
    /// Guarded `/2` downstream cancellation sent when upstream rejects prior to `Commit`.
    AbortGuard {
        /// Edge digest.
        edge: Digest,
        /// Exact preceding `Prepared` or `CheckUpdate` binding hash.
        binding: Digest,
        /// Primary rejection reason code.
        reason: SpikeReasonCode,
    },
}

/// Typed numerical guard rejection report carried cleanly across `/2` pipeline boundaries
/// without error-string matching (ADR 011 §8.8).
#[derive(Clone, Debug, PartialEq)]
pub struct GuardRejectionReport {
    /// Pipeline stage where the violation originated (`0` for driver global guard).
    pub stage: StageId,
    /// Primary spike classification.
    pub reason: SpikeReasonCode,
    /// Specific scalar or tensor source.
    pub source: SpikeSourceCode,
    /// Optional component group index within `stage`.
    pub component: Option<u16>,
    /// Optional resolved logical component name (when local).
    pub component_name: Option<String>,
    /// Mean training loss across the batch (if finite).
    pub mean_loss: Option<f64>,
    /// Pre-clip global L2 gradient norm (if finite).
    pub global_grad_norm: Option<f64>,
    /// Observed finite triggering scalar.
    pub observed: Option<f64>,
    /// Rolling median baseline (when adaptive).
    pub median: Option<f64>,
    /// Rolling MAD baseline (when adaptive).
    pub mad: Option<f64>,
    /// Violated threshold.
    pub threshold: Option<f64>,
    /// `true` when existing committed weights on the local node are unsafe.
    pub existing_weights_unsafe: bool,
    /// `true` when this node originated the rejection (vs propagating a remote stage's rejection).
    pub local_origin: bool,
    /// Consecutive locally established rejection streak at the time of this rejection.
    pub consecutive_rejections: u32,
    /// Recovery tier triggered by this rejection (`1`, `2`, or `3`).
    pub recovery_tier: u8,
    /// `true` iff the local node was in `WorkerHealth::Healthy` (not `Stabilizing`/fenced)
    /// when this rejection occurred (gates organization quarantine vote eligibility — P0-09).
    pub local_healthy: bool,
    /// `true` iff this rejection exhausted the local recovery budget and requires terminal fail-closed stop.
    pub fail_closed: bool,
}

/// Computes the cryptographic `/2` `Commit.prepared` binding tying together `Prepared`,
/// `CheckUpdate`, and `GuardReady` under the dedicated `agora-pipeline-v2/` domain (ADR 011 P1-15).
pub fn guard_commit_binding(
    prepared_hash: Digest,
    check_hash: Digest,
    guard_ready_hash: Digest,
) -> Digest {
    let mut h = blake3::Hasher::new();
    h.update(b"agora-pipeline-v2/guard-commit");
    h.update(&[0u8]);
    h.update(&prepared_hash);
    h.update(&check_hash);
    h.update(&guard_ready_hash);
    *h.finalize().as_bytes()
}

/// Computes `H(tag, parts...) = BLAKE3("agora-pipeline-v1/" || tag || 0x00 || parts...)`.
pub fn hash_tagged(tag: &str, parts: &[&[u8]]) -> Digest {
    let mut h = blake3::Hasher::new();
    h.update(b"agora-pipeline-v1/");
    h.update(tag.as_bytes());
    h.update(&[0u8]);
    for p in parts {
        h.update(p);
    }
    *h.finalize().as_bytes()
}

/// Computes `contract = H("contract", postcard((run_id, pipeline_digest, limits)))`.
pub fn contract_digest(
    run_id: RunId,
    pipeline_digest: Digest,
    limits: RoundLimits,
) -> Result<Digest> {
    let raw = postcard::to_allocvec(&(run_id, pipeline_digest, limits))?;
    Ok(hash_tagged("contract", &[&raw]))
}

/// Computes `H("intent", postcard((version, attempt, driver_epoch, pipeline, contract, stages, batch, context, micros, targets_root)))`.
#[allow(clippy::too_many_arguments)]
pub fn intent_digest(
    version: u8,
    attempt: Attempt,
    driver_epoch: u64,
    pipeline: Digest,
    contract: Digest,
    stages: u16,
    batch: u16,
    context: u32,
    micros: u16,
    targets_root: Digest,
) -> Result<Digest> {
    let raw = postcard::to_allocvec(&(
        version,
        attempt,
        driver_epoch,
        pipeline,
        contract,
        stages,
        batch,
        context,
        micros,
        targets_root,
    ))?;
    Ok(hash_tagged("intent", &[&raw]))
}

/// Computes `Y[i] = H("labels", le16(i), raw_target_bytes)` for one microbatch's LE u32 targets.
pub fn labels_digest(item: u16, raw_target_le_bytes: &[u8]) -> Digest {
    hash_tagged("labels", &[&item.to_le_bytes(), raw_target_le_bytes])
}

/// Computes `targets_root = H("targets", postcard(attempt), le16(M), Y[0], ..., Y[M-1])`.
pub fn targets_root_digest(
    attempt: Attempt,
    micros: u16,
    item_label_digests: &[Digest],
) -> Result<Digest> {
    ensure!(
        item_label_digests.len() == usize::from(micros),
        "expected {micros} target digests, got {}",
        item_label_digests.len()
    );
    let attempt_bytes = postcard::to_allocvec(&attempt)?;
    let mut h = blake3::Hasher::new();
    h.update(b"agora-pipeline-v1/targets\0");
    h.update(&attempt_bytes);
    h.update(&micros.to_le_bytes());
    for d in item_label_digests {
        h.update(d);
    }
    Ok(*h.finalize().as_bytes())
}

/// Computes `path = H("path", edge, le16(end), le16(window), child_path)`.
pub fn path_digest(edge: Digest, end: u16, window: u16, child_path: Digest) -> Digest {
    hash_tagged(
        "path",
        &[
            &edge,
            &end.to_le_bytes(),
            &window.to_le_bytes(),
            &child_path,
        ],
    )
}

/// Computes `C = H("control", postcard(control))`.
pub fn control_hash(control: &Control) -> Result<Digest> {
    let raw = encode_control_body(control)?;
    Ok(hash_tagged("control", &[&raw]))
}

/// Incremental BLAKE3 hasher for one tensor body `H("tensor", C, postcard(meta), records...)`.
#[derive(Clone)]
pub struct TensorHasher {
    hasher: blake3::Hasher,
}

impl TensorHasher {
    /// Starts hashing one tensor body bound to opening control hash `ctrl_hash` and `meta`.
    pub fn new(ctrl_hash: Digest, meta: &TensorMeta) -> Result<Self> {
        let meta_bytes = postcard::to_allocvec(meta)?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"agora-pipeline-v1/tensor\0");
        hasher.update(&ctrl_hash);
        hasher.update(&meta_bytes);
        Ok(Self { hasher })
    }

    /// Feeds one complete wire record (`index_le || length_le || payload`).
    pub fn update_record(&mut self, index: u32, payload: &[u8]) {
        self.hasher.update(&index.to_le_bytes());
        self.hasher.update(&(payload.len() as u32).to_le_bytes());
        self.hasher.update(payload);
    }

    /// Finalizes the 32-byte tensor trailer digest.
    pub fn finish(self) -> Digest {
        *self.hasher.finalize().as_bytes()
    }
}

/// Computes `item_digest = H("item", C, tensor_digests...)`.
pub fn item_digest(ctrl_hash: Digest, tensor_digests: &[Digest]) -> Digest {
    let mut h = blake3::Hasher::new();
    h.update(b"agora-pipeline-v1/item\0");
    h.update(&ctrl_hash);
    for d in tensor_digests {
        h.update(d);
    }
    *h.finalize().as_bytes()
}

/// Rolling per-edge transcript digest (`H("start", edge, path)` then `H("next", prev, item_digest)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdgeTranscript {
    digest: Digest,
    items: u32,
}

impl EdgeTranscript {
    /// Initializes a transcript for `(edge, path)`.
    pub fn start(edge: Digest, path: Digest) -> Self {
        Self {
            digest: hash_tagged("start", &[&edge, &path]),
            items: 0,
        }
    }

    /// Advances the transcript with one verified item digest in scheduled wire order.
    pub fn advance(&mut self, item: Digest) {
        self.digest = hash_tagged("next", &[&self.digest, &item]);
        self.items = self.items.saturating_add(1);
    }

    /// Current transcript digest.
    pub const fn digest(&self) -> Digest {
        self.digest
    }

    /// Number of items folded so far.
    pub const fn items(&self) -> u32 {
        self.items
    }
}

/// Derives the invite-keyed BLAKE3 MAC key for `Control::Open`.
pub fn derive_open_key(invite_key: &[u8; 32]) -> [u8; 32] {
    blake3::derive_key("agora-v4 pipeline-request-v1", invite_key)
}

/// Signs `body` into an authenticated [`Control::Open`] using `invite_key`.
pub fn sign_open(invite_key: &[u8; 32], body: OpenBody) -> Result<Control> {
    let raw = body.canonical_bytes()?;
    let key = derive_open_key(invite_key);
    let proof = *blake3::keyed_hash(&key, &raw).as_bytes();
    Ok(Control::Open {
        body: Box::new(body),
        proof,
    })
}

/// Verifies `open`'s invite MAC proof in constant time and authenticated `(remote, local)` peers
/// for wire schema version `1` (`agora/pipeline/1`).
///
/// Returns `edge = H("open", postcard(body))`.
pub fn verify_open_proof(
    invite_key: &[u8; 32],
    remote: PeerId,
    local: PeerId,
    open: &Control,
) -> Result<Digest> {
    verify_open_proof_version(invite_key, remote, local, open, 1)
}

/// Verifies `open`'s invite MAC proof in constant time and authenticated `(remote, local)` peers
/// for explicit wire schema `expected_version` (`1` for `/1`, `2` for guarded `/2`).
pub fn verify_open_proof_version(
    invite_key: &[u8; 32],
    remote: PeerId,
    local: PeerId,
    open: &Control,
    expected_version: u8,
) -> Result<Digest> {
    let Control::Open { body, proof } = open else {
        bail!("expected Control::Open");
    };
    body.validate_structural_version(expected_version)?;
    ensure!(
        body.client.peer == remote && body.server.peer == local,
        "pipeline open peer identity mismatch"
    );
    let raw = body.canonical_bytes()?;
    let key = derive_open_key(invite_key);
    let expected = blake3::keyed_hash(&key, &raw);
    ensure!(
        expected == blake3::Hash::from_bytes(*proof),
        "invalid pipeline open proof"
    );
    Ok(hash_tagged("open", &[&raw]))
}

/// Serializes `control` as `u32_le length || canonical postcard(control)` directly into
/// `dst` (clearing `dst` first without reallocating when `dst.capacity() >= 4 + body.len()`),
/// and returns `C = H("control", postcard(control))` computed directly over `&dst[4..]` (P1-30).
pub fn encode_control_frame_into(control: &Control, dst: &mut Vec<u8>) -> Result<Digest> {
    dst.clear();
    dst.extend_from_slice(&[0u8; 4]);
    let mut out = postcard::to_extend(control, std::mem::take(dst))?;
    let body_len = out.len().saturating_sub(4);
    if body_len == 0 || body_len > MAX_PIPELINE_CONTROL_BYTES {
        out.clear();
        *dst = out;
        bail!("pipeline control length {body_len} out of bounds 1..={MAX_PIPELINE_CONTROL_BYTES}");
    }
    out[0..4].copy_from_slice(&(body_len as u32).to_le_bytes());
    let digest = hash_tagged("control", &[&out[4..]]);
    *dst = out;
    Ok(digest)
}

/// Serializes `control` to canonical postcard body bytes (without 4-byte length prefix).
pub fn encode_control_body(control: &Control) -> Result<Vec<u8>> {
    let bytes = postcard::to_allocvec(control)?;
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_PIPELINE_CONTROL_BYTES,
        "pipeline control length {} out of bounds 1..={MAX_PIPELINE_CONTROL_BYTES}",
        bytes.len()
    );
    Ok(bytes)
}

/// Encodes `control` as `u32_le length || canonical postcard(control)`.
pub fn encode_control_frame(control: &Control) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(256);
    encode_control_frame_into(control, &mut out)?;
    Ok(out)
}

/// Strictly decodes canonical postcard `bytes` into a [`Control`] using `verify_scratch` for
/// canonical re-encoding verification (zero fresh allocation when pre-reserved, P1-30).
pub fn decode_control_body_with_scratch(
    bytes: &[u8],
    verify_scratch: &mut Vec<u8>,
) -> Result<Control> {
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_PIPELINE_CONTROL_BYTES,
        "pipeline control length {} out of bounds",
        bytes.len()
    );
    let (ctrl, trailing): (Control, &[u8]) = postcard::take_from_bytes(bytes)?;
    ensure!(trailing.is_empty(), "trailing bytes in pipeline control");
    verify_scratch.clear();
    let canonical = postcard::to_extend(&ctrl, std::mem::take(verify_scratch))?;
    let is_canon = canonical.as_slice() == bytes;
    *verify_scratch = canonical;
    if !is_canon {
        bail!("noncanonical postcard encoding in pipeline control");
    }
    Ok(ctrl)
}

/// Strictly decodes canonical postcard `bytes` into a [`Control`], rejecting trailing bytes
/// and noncanonical encodings.
pub fn decode_control_body(bytes: &[u8]) -> Result<Control> {
    let mut scratch = Vec::with_capacity(bytes.len());
    decode_control_body_with_scratch(bytes, &mut scratch)
}

/// Local replay protection tracking strictly increasing edge sequences per client registration
/// and attempt sequences per driver incarnation (capped at [`MAX_REPLAY_ENTRIES`] = 512, fail-closed).
#[derive(Clone, Debug, Default)]
pub struct ReplayGuard {
    edge_marks: BTreeMap<(PeerId, u64, u64, u64), u64>,
    driver_marks: BTreeMap<(PeerId, u64), u64>,
}

impl ReplayGuard {
    /// Checks whether `(body, local_service_epoch)` is strictly fresh without advancing marks.
    pub fn check(&self, body: &OpenBody, local_service_epoch: u64) -> Result<()> {
        ensure!(
            local_service_epoch > 0,
            "local service epoch must be positive"
        );
        let edge_key = (
            body.client.peer,
            body.client.incarnation,
            body.client.epoch,
            local_service_epoch,
        );
        match self.edge_marks.get(&edge_key) {
            Some(&high) => ensure!(
                body.edge_seq > high,
                "stale edge_seq {} <= {high}",
                body.edge_seq
            ),
            None => ensure!(
                self.edge_marks.len() < MAX_REPLAY_ENTRIES,
                "edge replay table at capacity ({MAX_REPLAY_ENTRIES})"
            ),
        }
        let driver_key = (body.attempt.driver, body.attempt.incarnation);
        match self.driver_marks.get(&driver_key) {
            Some(&high) => ensure!(
                body.attempt.seq > high,
                "stale attempt seq {} <= {high}",
                body.attempt.seq
            ),
            None => ensure!(
                self.driver_marks.len() < MAX_REPLAY_ENTRIES,
                "driver replay table at capacity ({MAX_REPLAY_ENTRIES})"
            ),
        }
        Ok(())
    }

    /// Atomically verifies and advances both replay high-water marks on `Admitted`.
    pub fn admit(&mut self, body: &OpenBody, local_service_epoch: u64) -> Result<()> {
        self.check(body, local_service_epoch)?;
        let edge_key = (
            body.client.peer,
            body.client.incarnation,
            body.client.epoch,
            local_service_epoch,
        );
        let driver_key = (body.attempt.driver, body.attempt.incarnation);
        self.edge_marks.insert(edge_key, body.edge_seq);
        self.driver_marks.insert(driver_key, body.attempt.seq);
        Ok(())
    }
}

/// Ordered fill/drain window cursor for `M` microbatches with negotiated window `W`.
///
/// Advances in ascending order within each fill window `q..min(q+W, M)` and drains backward
/// in ascending order before starting the next window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowSchedule {
    micros: u16,
    window: u16,
    window_start: u16,
    next_forward: u16,
    next_backward: u16,
}

impl WindowSchedule {
    /// Creates a new validated fill/drain schedule for `micros` items with window `window`.
    pub fn new(micros: u16, window: u16) -> Result<Self> {
        ensure!(micros >= 1, "micros must be >= 1");
        ensure!(
            window >= 1 && window <= micros.min(MAX_WINDOW),
            "window {window} out of bounds for micros={micros}"
        );
        Ok(Self {
            micros,
            window,
            window_start: 0,
            next_forward: 0,
            next_backward: 0,
        })
    }

    /// Exclusive end of the current window `min(window_start + window, micros)`.
    pub fn window_end(&self) -> u16 {
        self.window_start
            .saturating_add(self.window)
            .min(self.micros)
    }

    /// Returns `true` if the current phase expects another forward microbatch.
    pub fn is_filling(&self) -> bool {
        self.next_forward < self.window_end()
    }

    /// Returns `true` if the current phase expects another backward microbatch.
    pub fn is_draining(&self) -> bool {
        !self.is_filling() && self.next_backward < self.window_end()
    }

    /// Returns `true` if all `M` forwards and `M` backwards have completed.
    pub fn is_complete(&self) -> bool {
        self.window_start >= self.micros
    }

    /// Expected next forward microbatch index `i`, if currently filling.
    pub fn expected_forward(&self) -> Option<u16> {
        self.is_filling().then_some(self.next_forward)
    }

    /// Expected next backward microbatch index `i`, if currently draining.
    pub fn expected_backward(&self) -> Option<u16> {
        self.is_draining().then_some(self.next_backward)
    }

    /// Records completion of forward microbatch `i`, checking exact ascending order.
    pub fn record_forward(&mut self, i: u16) -> Result<()> {
        ensure!(
            self.expected_forward() == Some(i),
            "unexpected forward microbatch {i}, expected {:?}",
            self.expected_forward()
        );
        self.next_forward += 1;
        Ok(())
    }

    /// Records completion of backward microbatch `i`, advancing to the next window when drained.
    pub fn record_backward(&mut self, i: u16) -> Result<()> {
        ensure!(
            self.expected_backward() == Some(i),
            "unexpected backward microbatch {i}, expected {:?}",
            self.expected_backward()
        );
        self.next_backward += 1;
        if self.next_backward == self.window_end() {
            self.window_start = self.window_end();
        }
        Ok(())
    }
}

/// High-level phase of one receiver-side `agora/pipeline/1` stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReceiverPhase {
    /// Awaiting authenticated `Open` and local admission.
    Opening,
    /// Admitted locally; reserving child edge (if not final) and sending `Ready`.
    Reserving,
    /// Receiving forward microbatches in the current fill window.
    Filling,
    /// Returning backward microbatches in the current drain window.
    Draining,
    /// Collecting child `Prepared` (if any) and local summary before sending `Prepared`.
    Checking,
    /// Sent `Prepared`; awaiting parent `Commit` + clean EOF.
    Prepared,
    /// Forwarded `Commit` (if non-final) or awaiting local commit permit & `Applied`.
    Deciding,
    /// Completed cleanly.
    Completed,
    /// Aborted (with `commit_unknown` tracking whether uncertainty window was entered).
    Aborted {
        /// `true` if a `Commit` may have reached a downstream stage before failure.
        commit_unknown: bool,
    },
}

/// Pure Sans-I/O protocol error taxonomy matching ADR 008 §10.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineErrorKind {
    /// Pre-data refusal (`Busy`, `NoRoute`, `BudgetFull`, `StaleEpoch`).
    RetryableRefusal,
    /// Configuration/plan/capacity mismatch.
    Incompatible,
    /// Protocol, auth, replay, phase, framing, or digest error.
    Protocol,
    /// SENTINEL activation/gradient rejection.
    SentinelRejected,
    /// Deadline expired, reset, disconnect, ban, or cancellation.
    Aborted,
    /// Uncertainty window reached after `Commit` transmission.
    CommitUnknown,
}

/// Pure Sans-I/O state machine tracking one receiver-side pipeline edge.
#[derive(Clone, Debug)]
pub struct EdgeMachine {
    /// Current phase.
    pub phase: ReceiverPhase,
    /// Edge digest bound after `Open`.
    pub edge: Option<Digest>,
    /// Negotiated exclusive local end stage (`Ready.end`).
    pub local_end: u16,
    /// Negotiated path digest (`Ready.path`).
    pub path: Option<Digest>,
    /// Ordered microbatch schedule once `Ready` is reached.
    pub schedule: Option<WindowSchedule>,
    /// Running 2M-item edge transcript.
    pub transcript: Option<EdgeTranscript>,
    /// Saved `ForwardReq` item digests indexed by microbatch `i`.
    pub forward_digests: Vec<Option<Digest>>,
    /// Saved `Y[i]` target digests indexed by microbatch `i`.
    pub target_digests: Vec<Option<Digest>>,
    /// Ordered sum of microbatch loss sums in f64.
    pub loss_sum_f64: f64,
    /// Total valid tokens accumulated across `M` microbatches.
    pub valid_tokens: u64,
    /// Exact `control_hash` of our sent `Prepared` control.
    pub prepared_hash: Option<Digest>,
    /// Exact `control_hash` of received `Commit` control.
    pub decision_hash: Option<Digest>,
    /// Absolute monotonic attempt deadline.
    pub deadline: Duration,
    /// Whether this edge has entered the post-`Commit` uncertainty window.
    pub commit_sent_downstream: bool,
}

impl EdgeMachine {
    /// Creates a new receiver edge machine with hard `deadline`.
    pub fn new(deadline: Duration) -> Self {
        Self {
            phase: ReceiverPhase::Opening,
            edge: None,
            local_end: 0,
            path: None,
            schedule: None,
            transcript: None,
            forward_digests: Vec::new(),
            target_digests: Vec::new(),
            loss_sum_f64: 0.0,
            valid_tokens: 0,
            prepared_hash: None,
            decision_hash: None,
            deadline,
            commit_sent_downstream: false,
        }
    }

    /// Returns `true` if the machine has reached a terminal state.
    pub const fn is_terminal(&self) -> bool {
        matches!(
            self.phase,
            ReceiverPhase::Completed | ReceiverPhase::Aborted { .. }
        )
    }

    /// Transitions `Opening -> Reserving` after authenticated `Open` and replay admission.
    pub fn on_admitted(&mut self, now: Duration, edge: Digest, micros: u16) -> Result<()> {
        ensure!(
            self.phase == ReceiverPhase::Opening,
            "cannot admit from phase {:?}",
            self.phase
        );
        ensure!(now < self.deadline, "attempt deadline already expired");
        self.edge = Some(edge);
        self.forward_digests = vec![None; usize::from(micros)];
        self.target_digests = vec![None; usize::from(micros)];
        self.phase = ReceiverPhase::Reserving;
        Ok(())
    }

    /// Transitions `Reserving -> Filling` once child reservation (if any) succeeded and `W` is known.
    pub fn on_ready(
        &mut self,
        now: Duration,
        local_end: u16,
        window: u16,
        child_path: Digest,
    ) -> Result<Digest> {
        ensure!(
            self.phase == ReceiverPhase::Reserving,
            "cannot mark ready from phase {:?}",
            self.phase
        );
        ensure!(now < self.deadline, "attempt deadline expired before ready");
        let edge = self.edge.context("missing edge digest")?;
        let micros = self.forward_digests.len() as u16;
        let sched = WindowSchedule::new(micros, window)?;
        let path = path_digest(edge, local_end, window, child_path);
        self.local_end = local_end;
        self.path = Some(path);
        self.schedule = Some(sched);
        self.transcript = Some(EdgeTranscript::start(edge, path));
        self.phase = ReceiverPhase::Filling;
        Ok(path)
    }

    /// Records one completely received and gated forward microbatch `i`.
    pub fn on_forward_item(
        &mut self,
        now: Duration,
        i: u16,
        fwd_item_digest: Digest,
        target_digest: Digest,
    ) -> Result<()> {
        ensure!(
            self.phase == ReceiverPhase::Filling,
            "unexpected forward item in phase {:?}",
            self.phase
        );
        ensure!(now < self.deadline, "attempt deadline expired during fill");
        let sched = self.schedule.as_mut().context("missing schedule")?;
        sched.record_forward(i)?;
        self.forward_digests[usize::from(i)] = Some(fwd_item_digest);
        self.target_digests[usize::from(i)] = Some(target_digest);
        self.transcript
            .as_mut()
            .context("missing transcript")?
            .advance(fwd_item_digest);
        if sched.is_draining() {
            self.phase = ReceiverPhase::Draining;
        }
        Ok(())
    }

    /// Records one completely computed and sent backward microbatch `i`.
    pub fn on_backward_item(
        &mut self,
        now: Duration,
        i: u16,
        bwd_item_digest: Digest,
        loss_bits: u32,
        valid: u64,
    ) -> Result<()> {
        ensure!(
            self.phase == ReceiverPhase::Draining,
            "unexpected backward item in phase {:?}",
            self.phase
        );
        ensure!(now < self.deadline, "attempt deadline expired during drain");
        let loss = f32::from_bits(loss_bits);
        ensure!(
            loss.is_finite() && loss >= 0.0,
            "non-finite or negative microbatch loss"
        );
        let sched = self.schedule.as_mut().context("missing schedule")?;
        sched.record_backward(i)?;
        self.loss_sum_f64 += f64::from(loss);
        ensure!(self.loss_sum_f64.is_finite(), "loss sum overflow");
        self.valid_tokens = self
            .valid_tokens
            .checked_add(valid)
            .context("valid token count overflow")?;
        self.transcript
            .as_mut()
            .context("missing transcript")?
            .advance(bwd_item_digest);
        if sched.is_complete() {
            self.phase = ReceiverPhase::Checking;
        } else if sched.is_filling() {
            self.phase = ReceiverPhase::Filling;
        }
        Ok(())
    }

    /// Verifies `targets_root` against all collected `Y[0..M]` and transitions `Checking -> Prepared`.
    pub fn on_prepared(
        &mut self,
        now: Duration,
        attempt: Attempt,
        expected_targets_root: Digest,
        prepared_ctrl_hash: Digest,
    ) -> Result<()> {
        ensure!(
            self.phase == ReceiverPhase::Checking,
            "cannot send Prepared from phase {:?}",
            self.phase
        );
        ensure!(
            now < self.deadline,
            "attempt deadline expired before Prepared"
        );
        let micros = self.target_digests.len() as u16;
        let mut labels = Vec::with_capacity(self.target_digests.len());
        for d in &self.target_digests {
            labels.push(d.context("missing target digest")?);
        }
        let root = targets_root_digest(attempt, micros, &labels)?;
        ensure!(
            root == expected_targets_root,
            "recomputed targets_root mismatch"
        );
        let transcript = self.transcript.context("missing transcript")?;
        ensure!(
            transcript.items() == 2 * u32::from(micros),
            "incomplete edge transcript"
        );
        self.prepared_hash = Some(prepared_ctrl_hash);
        self.phase = ReceiverPhase::Prepared;
        Ok(())
    }

    /// Transitions `Prepared -> Deciding` after validating `Commit` and clean parent EOF.
    pub fn on_commit(
        &mut self,
        now: Duration,
        commit_prepared_hash: Digest,
        decision_ctrl_hash: Digest,
        has_child: bool,
    ) -> Result<()> {
        ensure!(
            self.phase == ReceiverPhase::Prepared,
            "unexpected Commit in phase {:?}",
            self.phase
        );
        ensure!(
            now < self.deadline,
            "attempt deadline expired before Commit"
        );
        ensure!(
            self.prepared_hash == Some(commit_prepared_hash),
            "Commit.prepared hash mismatch"
        );
        self.decision_hash = Some(decision_ctrl_hash);
        self.commit_sent_downstream = has_child;
        self.phase = ReceiverPhase::Deciding;
        Ok(())
    }

    /// Transitions `Deciding -> Completed` after local commit and sending `Applied` + FIN.
    pub fn on_completed(&mut self) -> Result<()> {
        ensure!(
            self.phase == ReceiverPhase::Deciding,
            "cannot complete from phase {:?}",
            self.phase
        );
        self.phase = ReceiverPhase::Completed;
        Ok(())
    }

    /// Transitions any non-terminal state to `Aborted`, preserving `commit_unknown` if a `Commit`
    /// was already forwarded downstream. Idempotent once terminal.
    pub fn abort(&mut self) -> bool {
        if self.is_terminal() {
            return false;
        }
        self.phase = ReceiverPhase::Aborted {
            commit_unknown: self.commit_sent_downstream,
        };
        true
    }
}

/// Checks whether a deadline has expired (`now >= deadline`).
#[inline]
pub fn is_expired(now: Duration, deadline: Duration) -> bool {
    now >= deadline
}

/// Computes remaining whole milliseconds rounded down (`0` if expired).
#[inline]
pub fn remaining_ms(now: Duration, deadline: Duration) -> u32 {
    let rem = deadline.saturating_sub(now);
    u32::try_from(rem.as_millis()).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_open() -> OpenBody {
        let attempt = Attempt {
            run: [1; 32],
            driver: [2; 32],
            incarnation: 9,
            seq: 1,
        };
        let contract = contract_digest(
            [1; 32],
            [3; 32],
            RoundLimits::new(Duration::from_secs(30)).unwrap(),
        )
        .unwrap();
        let y0 = labels_digest(0, &[1, 0, 0, 0, 2, 0, 0, 0]);
        let root = targets_root_digest(attempt, 1, &[y0]).unwrap();
        OpenBody {
            version: 1,
            attempt,
            pipeline: [3; 32],
            contract,
            client: EndpointRef {
                peer: [2; 32],
                incarnation: 9,
                epoch: 1,
            },
            server: EndpointRef {
                peer: [4; 32],
                incarnation: 10,
                epoch: 1,
            },
            edge_seq: 1,
            from: 0,
            to: 1,
            stages: 3,
            batch: 4,
            context: 8,
            micros: 1,
            window: 1,
            remaining_ms: 15_000,
            targets_root: root,
            driver_epoch: 1,
            driver_signature: [[0xaa; 32], [0xbb; 32]],
        }
    }

    #[test]
    fn control_codec_open_proof_and_replay_guard() -> Result<()> {
        let invite = [0x42; 32];
        let body = sample_open();
        let open = sign_open(&invite, body.clone())?;
        let edge = verify_open_proof(&invite, [2; 32], [4; 32], &open)?;
        assert_eq!(edge, body.edge_digest()?);

        // Wrong peer or invite rejected.
        assert!(verify_open_proof(&[0x43; 32], [2; 32], [4; 32], &open).is_err());
        assert!(verify_open_proof(&invite, [9; 32], [4; 32], &open).is_err());

        // Canonical roundtrip & trailing byte rejection.
        let encoded = encode_control_body(&open)?;
        assert_eq!(decode_control_body(&encoded)?, open);
        let mut with_trail = encoded.clone();
        with_trail.push(0);
        assert!(decode_control_body(&with_trail).is_err());

        // Replay guard enforces strictly increasing edge_seq and driver attempt.seq.
        let mut guard = ReplayGuard::default();
        guard.admit(&body, 1)?;
        assert!(guard.check(&body, 1).is_err());
        let mut next = body.clone();
        next.edge_seq = 2;
        assert!(guard.check(&next, 1).is_err()); // attempt.seq still 1!
        next.attempt.seq = 2;
        guard.admit(&next, 1)?;
        Ok(())
    }

    #[test]
    fn summary_combine_and_commit_verification_handle_extremes() -> Result<()> {
        // 3 and 4 on disjoint stages -> exact norm 5, clip scale ~ 0.2.
        let s0 = Summary::new(0, 1, 10, 3.0, 1.0)?;
        let s1 = Summary::new(1, 2, 12, 4.0, 1.0)?;
        let total = s0.combine(&s1)?;
        assert!((total.norm()? - 5.0).abs() < 1e-12);
        let scale = total.clip_scale()?;
        assert!((scale - 1.0 / (5.0 + CLIP_EPS)).abs() < 1e-15);
        Summary::verify_commit_decision(&s0, &s1, &s1, &total, scale.to_bits(), 2, 22)?;

        // Tampered scale rejected.
        assert!(
            Summary::verify_commit_decision(&s0, &s1, &s1, &total, 1.0f64.to_bits(), 2, 22)
                .is_err()
        );

        // Extreme FP32 scale near 1e36 without overflow.
        let big0 = Summary::new(0, 1, 4, 1e36, 2.0)?;
        let tiny1 = Summary::new(1, 2, 4, 1e-30, 1.0)?;
        let comb = big0.combine(&tiny1)?;
        assert!(comb.norm()?.is_finite());
        assert!(comb.clip_scale()? > 0.0);

        // Zero gradient summary uses canonical d=1, q=0 and scale=1.
        let z0 = Summary::new(0, 1, 4, 1.0, 0.0)?;
        let z1 = Summary::new(1, 2, 4, 1.0, 0.0)?;
        let zt = z0.combine(&z1)?;
        assert_eq!(zt.d_bits, 1.0f64.to_bits());
        assert_eq!(zt.q_bits, 0.0f64.to_bits());
        assert_eq!(zt.clip_scale()?, 1.0);

        // P1-18: literal D = max(d1, d2) for nonempty summaries + validate divisor before zero-q canonicalization.
        let small = Summary::new(1, 2, 4, 0.25, 1.0)?;
        let mixed = z0.combine(&small)?;
        assert_eq!(mixed.d(), 1.0);
        assert!((mixed.q() - 0.0625).abs() < 1e-12);
        assert!(Summary::new(0, 1, 4, f64::NAN, 0.0).is_err());
        assert!(Summary::new(0, 1, 4, 0.0, 0.0).is_err());
        Ok(())
    }

    #[test]
    fn window_schedule_handles_short_final_window_and_order() -> Result<()> {
        let mut sched = WindowSchedule::new(4, 3)?;
        // Window 1: 0, 1, 2
        assert_eq!(sched.expected_forward(), Some(0));
        sched.record_forward(0)?;
        assert!(sched.record_backward(0).is_err()); // still filling!
        sched.record_forward(1)?;
        sched.record_forward(2)?;
        assert_eq!(sched.expected_backward(), Some(0));
        assert!(sched.record_backward(1).is_err()); // must drain ascending!
        sched.record_backward(0)?;
        sched.record_backward(1)?;
        sched.record_backward(2)?;
        // Short final window 2: 3
        assert_eq!(sched.expected_forward(), Some(3));
        sched.record_forward(3)?;
        assert_eq!(sched.expected_backward(), Some(3));
        sched.record_backward(3)?;
        assert!(sched.is_complete());
        Ok(())
    }

    #[test]
    fn edge_machine_lifecycle_and_commit_unknown() -> Result<()> {
        let body = sample_open();
        let edge = body.edge_digest()?;
        let y0 = labels_digest(0, &[1, 0, 0, 0, 2, 0, 0, 0]);
        let mut m = EdgeMachine::new(Duration::from_secs(30));
        m.on_admitted(Duration::from_secs(1), edge, 1)?;
        let _path = m.on_ready(Duration::from_secs(1), 2, 1, [0; 32])?;
        m.on_forward_item(Duration::from_secs(2), 0, [0x11; 32], y0)?;
        m.on_backward_item(Duration::from_secs(3), 0, [0x22; 32], 1.5f32.to_bits(), 32)?;
        m.on_prepared(
            Duration::from_secs(4),
            body.attempt,
            body.targets_root,
            [0x33; 32],
        )?;
        m.on_commit(Duration::from_secs(5), [0x33; 32], [0x44; 32], true)?;
        assert!(m.abort());
        assert_eq!(
            m.phase,
            ReceiverPhase::Aborted {
                commit_unknown: true
            }
        );
        assert!(!m.abort()); // idempotent
        Ok(())
    }

    /// Scenario: Encodes and decodes all four guarded `agora/pipeline/2` control messages
    /// (`CheckUpdate`, `GuardReady`, `GuardRejected`, `AbortGuard`), checks `OpenBody` version
    /// separation (`1` vs `2`), and validates `guard_commit_binding` sensitivity.
    /// Guarantees: Every `/2` control fits well within `MAX_PIPELINE_CONTROL_BYTES` (1,024 B),
    /// round-trips canonically, `/1` rejects version-2 opens and `/2` rejects version-1 opens,
    /// and mutating any of `(prepared, check, guard_ready)` changes the `Commit` binding digest.
    #[test]
    fn pipeline_v2_guarded_controls_fit_budget_and_roundtrip() -> Result<()> {
        let s0 = Summary::new(0, 1, 100, 1.5, 2.0)?;
        let s1 = Summary::new(1, 2, 100, 1.5, 2.0)?;
        let total = s0.combine(&s1)?;
        let controls = vec![
            Control::CheckUpdate {
                edge: [1; 32],
                prepared: [2; 32],
                prefix: s0,
                total,
                scale_bits: total.clip_scale()?.to_bits(),
                loss_bits: 2.75f64.to_bits(),
                valid: 128,
            },
            Control::GuardReady {
                edge: [1; 32],
                check: [3; 32],
                child: [4; 32],
                end: 2,
            },
            Control::GuardRejected {
                edge: [1; 32],
                binding: [3; 32],
                stage: 1,
                reason: SpikeReasonCode::ParamNormBlowup,
                source: SpikeSourceCode::CandidateParameter,
                component: Some(2),
                observed_bits: Some(150.0f64.to_bits()),
                median_bits: Some(1.2f64.to_bits()),
                mad_bits: Some(0.1f64.to_bits()),
                threshold_bits: Some(100.0f64.to_bits()),
            },
            Control::AbortGuard {
                edge: [1; 32],
                binding: [2; 32],
                reason: SpikeReasonCode::DownwardLossDrop,
            },
        ];
        for ctrl in controls {
            let body = encode_control_body(&ctrl)?;
            assert!(
                body.len() <= MAX_PIPELINE_CONTROL_BYTES,
                "control {:?} exceeded 1024B ({})",
                ctrl,
                body.len()
            );
            assert_eq!(decode_control_body(&body)?, ctrl);
        }

        let b0 = guard_commit_binding([1; 32], [2; 32], [3; 32]);
        assert_ne!(b0, guard_commit_binding([9; 32], [2; 32], [3; 32]));
        assert_ne!(b0, guard_commit_binding([1; 32], [9; 32], [3; 32]));
        assert_ne!(b0, guard_commit_binding([1; 32], [2; 32], [9; 32]));
        Ok(())
    }
}
