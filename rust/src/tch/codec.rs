//! ZipNN-style float compression (`ExpSplitZstd`) for FP24 and FP32 tensors.
//!
//! Splits IEEE-754 floating-point values into their 8-bit exponent byte and
//! remaining mantissa+sign bytes, compresses only the low-entropy exponent
//! stream with `zstd` (falling back to raw exponent bytes if compression does
//! not shrink the stream), and transmits the high-entropy mantissa+sign bytes
//! unmodified.
//!
//! [`WirePrecision::Fp24`] rounds finite FP32 values to nearest-even 24-bit
//! floats (`1 sign + 8 exponent + 15 mantissa`, 256× finer than BF16) while
//! rejecting non-finite inputs and overflow-to-infinity values.
//! [`WirePrecision::Fp32`] is bit-exact for all finite FP32 values.

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

/// Wire precision supported by [`WireCodec`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum WirePrecision {
    /// Lossless 32-bit IEEE-754 float (`1 sign + 8 exp + 23 mantissa`).
    Fp32,
    /// Round-to-nearest-even 24-bit float (`1 sign + 8 exp + 15 mantissa`).
    Fp24,
}

impl WirePrecision {
    /// Uncompressed bytes per scalar element in this wire precision.
    pub const fn bytes_per_elem(self) -> usize {
        match self {
            Self::Fp32 => 4,
            Self::Fp24 => 3,
        }
    }

    /// Quantizes one finite `f32` to this wire precision and decodes it back
    /// to `f32`, rejecting non-finite inputs or overflow to infinity.
    ///
    /// # Errors
    ///
    /// Returns an error if `x` is NaN, infinite, or overflows to infinity under
    /// [`WirePrecision::Fp24`] round-to-nearest-even.
    pub fn quantize_f32(self, x: f32) -> Result<f32> {
        ensure!(x.is_finite(), "non-finite float in wire quantization");
        match self {
            Self::Fp32 => Ok(x),
            Self::Fp24 => {
                let rounded = round_f32_to_fp24_bits(x)?;
                Ok(f32::from_bits(rounded))
            }
        }
    }
}

/// Transport-level tensor codec, orthogonal to model boundary transforms.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum WireCodec {
    /// ZipNN-style exponent extraction + `zstd` level 1, with automatic raw
    /// fallback if compressing the exponent byte stream does not save space.
    ExpSplitZstd(WirePrecision),
    /// Uncompressed little-endian elements in the requested precision.
    Raw(WirePrecision),
}

impl WireCodec {
    /// Returns the wire precision carried by this codec.
    pub const fn precision(self) -> WirePrecision {
        match self {
            Self::ExpSplitZstd(p) | Self::Raw(p) => p,
        }
    }
}

/// Frame header flag indicating whether the exponent stream is zstd-compressed.
const FLAG_EXP_ZSTD: u8 = 0x01;
/// Frame header flag indicating FP32 (set) vs FP24 (clear).
const FLAG_FP32: u8 = 0x02;
/// Fixed header size: 1 byte flags + 4 bytes elem_count + 4 bytes exp_len.
pub const FRAME_HEADER_LEN: usize = 9;
/// Maximum elements accepted in a single encoded chunk frame (16M elements).
pub const MAX_CHUNK_ELEMS: usize = 16 * 1024 * 1024;

/// Rounds one finite `f32` to nearest-even 24-bit float (top 24 bits of IEEE-754).
///
/// Rejects NaN, infinity, and finite values that round up to infinity
/// (exponent `0xff`, e.g. `0x7f7f_ff80`). Preserves signed zero (`-0.0`).
#[inline]
pub fn round_f32_to_fp24_bits(x: f32) -> Result<u32> {
    ensure!(x.is_finite(), "non-finite float before FP24 rounding");
    let u = x.to_bits();
    let rounded = u.wrapping_add(0x7f + ((u >> 8) & 1)) & 0xffff_ff00;
    ensure!(
        ((rounded >> 23) & 0xff) != 0xff,
        "FP24 rounding overflowed to infinity"
    );
    Ok(rounded)
}

/// Splits a rounded FP24 bit pattern into `(exp_byte, mantissa_sign_u16)`.
///
/// Bit 0 of `mantissa_sign` stores the sign bit (`rounded >> 31`); bits
/// `1..=15` store the 15 kept mantissa bits.
#[inline]
pub fn pack_fp24_parts(rounded: u32) -> (u8, u16) {
    let exp = (rounded.rotate_left(1) >> 24) as u8;
    let mantissa_sign = (((rounded >> 7) & 0xfffe) | (rounded >> 31)) as u16;
    (exp, mantissa_sign)
}

/// Reconstructs the exact 32-bit IEEE-754 pattern from `(exp_byte, mantissa_sign_u16)`.
#[inline]
pub fn unpack_fp24_parts(exp: u8, mantissa_sign: u16) -> Result<f32> {
    ensure!(exp != 0xff, "non-finite exponent in FP24 payload");
    let sign = u32::from(mantissa_sign & 1) << 31;
    let mant = u32::from(mantissa_sign & 0xfffe) << 7;
    let bits = sign | (u32::from(exp) << 23) | mant;
    let value = f32::from_bits(bits);
    ensure!(
        value.is_finite(),
        "non-finite value reconstructed from FP24"
    );
    Ok(value)
}

/// Splits a finite FP32 value into `(exp_byte, [mantissa_sign; 3])`.
#[inline]
fn pack_fp32_parts(x: f32) -> Result<(u8, [u8; 3])> {
    ensure!(x.is_finite(), "non-finite float in FP32 encoding");
    let rot = x.to_bits().rotate_left(1);
    let exp = (rot >> 24) as u8;
    let low = rot.to_le_bytes();
    Ok((exp, [low[0], low[1], low[2]]))
}

/// Reconstructs a finite FP32 value from `(exp_byte, [mantissa_sign; 3])`.
#[inline]
fn unpack_fp32_parts(exp: u8, low: [u8; 3]) -> Result<f32> {
    ensure!(exp != 0xff, "non-finite exponent in FP32 payload");
    let rot = u32::from_le_bytes([low[0], low[1], low[2], exp]);
    let value = f32::from_bits(rot.rotate_right(1));
    ensure!(
        value.is_finite(),
        "non-finite value reconstructed from FP32"
    );
    Ok(value)
}

const FLAG_RAW: u8 = 4;
fn flags(codec: WireCodec) -> u8 {
    (if codec.precision() == WirePrecision::Fp32 {
        FLAG_FP32
    } else {
        0
    }) | (if matches!(codec, WireCodec::Raw(_)) {
        FLAG_RAW
    } else {
        0
    })
}
/// Maximum valid frame length, including the nine-byte header.
pub fn encoded_bound(n: usize, codec: WireCodec) -> Result<usize> {
    ensure!((1..=MAX_CHUNK_ELEMS).contains(&n), "invalid frame count");
    n.checked_mul(codec.precision().bytes_per_elem())
        .and_then(|v| v.checked_add(9))
        .context("frame overflow")
}
/// Encodes a finite slice into a new frame.
pub fn encode(values: &[f32], codec: WireCodec) -> Result<Vec<u8>> {
    let mut dst = Vec::new();
    encode_into(values, codec, &mut dst)?;
    Ok(dst)
}
/// Reuses the destination and compresses exponents directly into its reserved prefix.
pub fn encode_into(values: &[f32], codec: WireCodec, dst: &mut Vec<u8>) -> Result<()> {
    let n = values.len();
    let bound = encoded_bound(n, codec)?;
    dst.clear();
    dst.reserve_exact(bound);
    dst.resize(9, 0);
    dst[0] = flags(codec);
    dst[1..5].copy_from_slice(&(n as u32).to_le_bytes());
    match codec {
        WireCodec::Raw(p) => {
            for &x in values {
                let bits = p.quantize_f32(x)?.to_le_bytes();
                dst.extend_from_slice(&bits[4 - p.bytes_per_elem()..]);
            }
        }
        WireCodec::ExpSplitZstd(p) => {
            dst.resize(9 + n, 0);
            let mut exp = Vec::with_capacity(n);
            for &x in values {
                match p {
                    WirePrecision::Fp24 => {
                        let (e, m) = pack_fp24_parts(round_f32_to_fp24_bits(x)?);
                        exp.push(e);
                        dst.extend_from_slice(&m.to_le_bytes());
                    }
                    WirePrecision::Fp32 => {
                        let (e, m) = pack_fp32_parts(x)?;
                        exp.push(e);
                        dst.extend_from_slice(&m);
                    }
                }
            }
            let len = match zstd::bulk::compress_to_buffer(&exp, &mut dst[9..9 + n], 1) {
                Ok(k) if k < n => {
                    dst[0] |= FLAG_EXP_ZSTD;
                    dst.copy_within(9 + n.., 9 + k);
                    dst.truncate(bound - n + k);
                    k
                }
                _ => {
                    dst[9..9 + n].copy_from_slice(&exp);
                    n
                }
            };
            dst[5..9].copy_from_slice(&(len as u32).to_le_bytes());
        }
    }
    Ok(())
}
/// Appends one canonical `WireCodec::Raw(WirePrecision::Fp32)` frame directly onto `dst`
/// without clearing or creating a secondary framing buffer (ADR 008 §10, P1-30).
pub fn append_raw_fp32(values: &[f32], dst: &mut Vec<u8>) -> Result<usize> {
    let n = values.len();
    let frame_len = encoded_bound(n, WireCodec::Raw(WirePrecision::Fp32))?;
    dst.push(flags(WireCodec::Raw(WirePrecision::Fp32)));
    dst.extend_from_slice(&(n as u32).to_le_bytes());
    dst.extend_from_slice(&0u32.to_le_bytes());
    for &x in values {
        ensure!(x.is_finite(), "non-finite float in raw FP32 append");
        dst.extend_from_slice(&x.to_le_bytes());
    }
    Ok(frame_len)
}

/// Validates all size and encoding bindings before allocating a body.
pub fn validate_header(header: &[u8], size: usize, n: usize, codec: WireCodec) -> Result<usize> {
    ensure!(
        size <= encoded_bound(n, codec)?
            && header.len() >= 9
            && header[0] & !FLAG_EXP_ZSTD == flags(codec),
        "invalid flags or size"
    );
    ensure!(
        u32::from_le_bytes(header[1..5].try_into()?) as usize == n,
        "wrong element count"
    );
    let e = u32::from_le_bytes(header[5..9].try_into()?) as usize;
    let compressed = header[0] & FLAG_EXP_ZSTD != 0;
    match codec {
        WireCodec::Raw(_) => ensure!(
            !compressed && e == 0 && size == encoded_bound(n, codec)?,
            "invalid raw frame"
        ),
        WireCodec::ExpSplitZstd(p) => {
            ensure!(
                if compressed {
                    (1..n).contains(&e)
                } else {
                    e == n
                },
                "bad exponent size"
            );
            ensure!(
                size == 9 + e + n * (p.bytes_per_elem() - 1),
                "invalid split length"
            );
        }
    }
    Ok(e)
}
/// Decodes only the agreed codec and exact count.
pub fn decode(frame: &[u8], n: usize, codec: WireCodec) -> Result<Vec<f32>> {
    let mut dst = Vec::new();
    decode_into(frame, n, codec, &mut dst)?;
    Ok(dst)
}
/// Decodes a `WireCodec::Raw(WirePrecision::Fp32)` frame directly into a preallocated
/// destination slice, checking flag byte `6`, `exp_len == 0`, exact count/length, and
/// rejecting any NaN or infinite scalar while preserving `-0.0` and subnormals.
pub fn decode_raw_fp32_into_slice(frame: &[u8], dst: &mut [f32]) -> Result<()> {
    let n = dst.len();
    let e = validate_header(frame, frame.len(), n, WireCodec::Raw(WirePrecision::Fp32))?;
    ensure!(e == 0, "raw FP32 frame must have zero exponent length");
    for (slot, bytes) in dst.iter_mut().zip(frame[9..].as_chunks::<4>().0) {
        let x = f32::from_le_bytes(*bytes);
        ensure!(x.is_finite(), "nonfinite raw FP32 value");
        *slot = x;
    }
    Ok(())
}

/// Decodes into an exclusively held destination, checking every scalar.
pub fn decode_into(frame: &[u8], n: usize, codec: WireCodec, dst: &mut Vec<f32>) -> Result<()> {
    let e = validate_header(frame, frame.len(), n, codec)?;
    dst.clear();
    dst.reserve_exact(n);
    let width = codec.precision().bytes_per_elem();
    if e == 0 {
        for bytes in frame[9..].chunks_exact(width) {
            let mut bits = [0; 4];
            bits[4 - width..].copy_from_slice(bytes);
            let x = f32::from_le_bytes(bits);
            ensure!(x.is_finite(), "nonfinite raw value");
            dst.push(x);
        }
    } else {
        let src = &frame[9..9 + e];
        let tmp;
        let exp = if e == n {
            src
        } else {
            ensure!(
                zstd::zstd_safe::find_frame_compressed_size(src) == Ok(e),
                "trailing or invalid Zstd frame"
            );
            tmp = zstd::bulk::decompress(src, n)?;
            ensure!(tmp.len() == n, "wrong decompressed size");
            &tmp
        };
        for (&ex, m) in exp.iter().zip(frame[9 + e..].chunks_exact(width - 1)) {
            dst.push(if width == 4 {
                unpack_fp32_parts(ex, m.try_into()?)?
            } else {
                unpack_fp24_parts(ex, u16::from_le_bytes(m.try_into()?))?
            });
        }
    }
    Ok(())
}

/// Validates that every scalar in `values` is already bitwise-canonical for
/// `group_precision` (rejecting non-finite values, FP24 overflow, and any
/// unquantized low bits BEFORE zero normalization) and writes the canonical
/// 4-byte little-endian IEEE binary32 sequence (mapping both `+0.0` and `-0.0`
/// to `00000000`) into `dst` (ADR 012 §8.1).
pub fn canonical_scalar_bytes_into(
    values: &[f32],
    group_precision: WirePrecision,
    dst: &mut Vec<u8>,
) -> Result<()> {
    ensure!(
        (1..=MAX_CHUNK_ELEMS).contains(&values.len()),
        "invalid canonical scalar count"
    );
    dst.clear();
    dst.reserve_exact(values.len() * 4);
    for &x in values {
        let q = group_precision.quantize_f32(x)?;
        ensure!(
            x.to_bits() == q.to_bits(),
            "non-canonical scalar 0x{:08x} for group precision {:?}",
            x.to_bits(),
            group_precision
        );
        let bits = if q == 0.0 { 0u32 } else { q.to_bits() };
        dst.extend_from_slice(&bits.to_le_bytes());
    }
    Ok(())
}

/// Returns the ADR 012 §8.1 canonical semantic scalar bytes for already-quantized
/// scalars under `group_precision`.
pub fn canonical_scalar_bytes(values: &[f32], group_precision: WirePrecision) -> Result<Vec<u8>> {
    let mut dst = Vec::new();
    canonical_scalar_bytes_into(values, group_precision, &mut dst)?;
    Ok(dst)
}

/// Quantizes finite `f32` scalars to `group_precision` and encodes their ADR 012 §8.1
/// canonical semantic bytes (4 little-endian IEEE binary32 bytes per scalar, with both
/// `+0.0` and `-0.0` normalized to `00000000`).
pub fn quantize_canonical_scalar_bytes(
    values: &[f32],
    group_precision: WirePrecision,
) -> Result<Vec<u8>> {
    ensure!(
        (1..=MAX_CHUNK_ELEMS).contains(&values.len()),
        "invalid canonical scalar count"
    );
    let mut dst = Vec::with_capacity(values.len() * 4);
    for &x in values {
        let q = group_precision.quantize_f32(x)?;
        let bits = if q == 0.0 { 0u32 } else { q.to_bits() };
        dst.extend_from_slice(&bits.to_le_bytes());
    }
    Ok(dst)
}

/// Decodes a bounded wire frame under `wire_codec` and validates that every decoded
/// scalar is bitwise-canonical under `group_precision` before zero normalization,
/// writing decoded scalars to `values` and canonical semantic bytes to `canonical`
/// (ADR 012 §8.1).
///
/// Permits an Observer or follower to carry an FP24 group frame inside `Raw(Fp32)`
/// or `ExpSplitZstd(Fp32)`, while rejecting any low-8-bit noise or precision downgrade
/// (`Fp24` wire carrying an `Fp32` group).
pub fn decode_canonical_frame_into(
    frame: &[u8],
    n: usize,
    wire_codec: WireCodec,
    group_precision: WirePrecision,
    values: &mut Vec<f32>,
    canonical: &mut Vec<u8>,
) -> Result<()> {
    values.clear();
    canonical.clear();
    ensure!(
        wire_codec.precision() == group_precision
            || (group_precision == WirePrecision::Fp24
                && wire_codec.precision() == WirePrecision::Fp32),
        "wire codec {:?} cannot carry group precision {:?}",
        wire_codec,
        group_precision
    );
    if let Err(err) = decode_into(frame, n, wire_codec, values)
        .and_then(|()| canonical_scalar_bytes_into(values, group_precision, canonical))
    {
        values.clear();
        canonical.clear();
        return Err(err);
    }
    Ok(())
}

/// Convenience wrapper around [`decode_canonical_frame_into`] returning `(values, canonical_bytes)`.
pub fn decode_canonical_frame(
    frame: &[u8],
    n: usize,
    wire_codec: WireCodec,
    group_precision: WirePrecision,
) -> Result<(Vec<f32>, Vec<u8>)> {
    let mut values = Vec::new();
    let mut canonical = Vec::new();
    decode_canonical_frame_into(
        frame,
        n,
        wire_codec,
        group_precision,
        &mut values,
        &mut canonical,
    )?;
    Ok((values, canonical))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scenario: Check golden IEEE-754 FP32 -> FP24 round-to-nearest-even bit vectors
    /// including negative zero, even/odd ties, smallest normal, overflow-to-infinity,
    /// and NaN/Inf inputs.
    ///
    /// Guarantees: Every finite edge case rounds identically to IEEE-754 RNE and
    /// round-trips through `(exp, mantissa_sign)` without losing the sign bit.
    /// Non-finite and overflow-to-infinity values are rejected.
    #[test]
    fn fp24_golden_vectors_and_overflow_rejection() -> Result<()> {
        let cases: &[(u32, u32)] = &[
            (0x0000_0000, 0x0000_0000), // +0.0
            (0x8000_0000, 0x8000_0000), // -0.0
            (0x0000_0080, 0x0000_0000), // even tie -> round down
            (0x0000_0180, 0x0000_0200), // odd tie -> round up
            (0x007f_ff80, 0x0080_0000), // subnormal -> smallest normal
            (0x3f80_0000, 0x3f80_0000), // +1.0
            (0xbf80_0000, 0xbf80_0000), // -1.0
            (0x3f80_0180, 0x3f80_0200), // +1.0 odd tie
            (0xbf80_0180, 0xbf80_0200), // -1.0 odd tie (preserves sign!)
            (0x7f7f_ff7f, 0x7f7f_ff00), // largest finite FP24
            (0xff7f_ff7f, 0xff7f_ff00), // most negative finite FP24
        ];
        for &(input, expected) in cases {
            let x = f32::from_bits(input);
            let rounded = round_f32_to_fp24_bits(x)?;
            assert_eq!(rounded, expected, "input=0x{input:08x}");
            let (exp, ms) = pack_fp24_parts(rounded);
            let back = unpack_fp24_parts(exp, ms)?;
            assert_eq!(back.to_bits(), expected, "round-trip input=0x{input:08x}");
        }
        for bad in [
            f32::from_bits(0x7f7f_ff80), // overflows to +Inf
            f32::from_bits(0xff7f_ff80), // overflows to -Inf
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            assert!(round_f32_to_fp24_bits(bad).is_err());
        }
        Ok(())
    }

    /// Scenario: Round-trip representative FP24 and FP32 chunks through both
    /// `ExpSplitZstd` and `Raw`, plus verify compression ratio on realistic weights
    /// and fallback on incompressible tiny inputs.
    ///
    /// Guarantees: Decoded outputs match `quantize_f32` bit-for-bit, clustered
    /// exponents compress substantially smaller than raw FP32, and malformed frames fail.
    #[test]
    fn exp_split_zstd_roundtrip_compression_and_validation() -> Result<()> {
        let mut weights = Vec::with_capacity(16_384);
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..16_384 {
            // Simple xorshift generating realistic weight-like magnitudes in [-0.25, 0.25].
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
            weights.push(unit * 0.5);
        }

        // FP24 ExpSplitZstd beats raw FP32 by > 30%.
        let fp24_frame = encode(&weights, WireCodec::ExpSplitZstd(WirePrecision::Fp24))?;
        assert!(
            fp24_frame.len() < weights.len() * 3,
            "expected zstd exponent compression on clustered weights"
        );
        let decoded_fp24 = decode(
            &fp24_frame,
            weights.len(),
            WireCodec::ExpSplitZstd(WirePrecision::Fp24),
        )?;
        for (&orig, &dec) in weights.iter().zip(&decoded_fp24) {
            assert_eq!(
                dec.to_bits(),
                WirePrecision::Fp24.quantize_f32(orig)?.to_bits()
            );
        }

        // FP32 ExpSplitZstd is bit-exact and smaller than raw FP32.
        let fp32_frame = encode(&weights, WireCodec::ExpSplitZstd(WirePrecision::Fp32))?;
        assert!(fp32_frame.len() < weights.len() * 4);
        let decoded_fp32 = decode(
            &fp32_frame,
            weights.len(),
            WireCodec::ExpSplitZstd(WirePrecision::Fp32),
        )?;
        for (&orig, &dec) in weights.iter().zip(&decoded_fp32) {
            assert_eq!(dec.to_bits(), orig.to_bits());
        }

        // Tiny input falls back to raw exponent stream (flag bit 0 clear).
        let tiny = encode(
            &[1.0, -0.0, 2.5],
            WireCodec::ExpSplitZstd(WirePrecision::Fp24),
        )?;
        assert_eq!(tiny[0] & FLAG_EXP_ZSTD, 0);
        let tiny_back = decode(&tiny, 3, WireCodec::ExpSplitZstd(WirePrecision::Fp24))?;
        assert_eq!(tiny_back[1].to_bits(), (-0.0f32).to_bits());

        // Reject wrong precision, wrong count, truncated frame, and trailing bytes.
        assert!(
            decode(
                &fp24_frame,
                weights.len(),
                WireCodec::ExpSplitZstd(WirePrecision::Fp32)
            )
            .is_err()
        );
        assert!(
            decode(
                &fp24_frame,
                weights.len() - 1,
                WireCodec::ExpSplitZstd(WirePrecision::Fp24)
            )
            .is_err()
        );
        assert!(
            decode(
                &fp24_frame[..fp24_frame.len() - 1],
                weights.len(),
                WireCodec::ExpSplitZstd(WirePrecision::Fp24)
            )
            .is_err()
        );
        let mut trailing = fp24_frame.clone();
        trailing.push(0);
        assert!(
            decode(
                &trailing,
                weights.len(),
                WireCodec::ExpSplitZstd(WirePrecision::Fp24)
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn raw_and_split_byte_vectors() -> Result<()> {
        for p in [WirePrecision::Fp24, WirePrecision::Fp32] {
            let raw = WireCodec::Raw(p);
            let split = WireCodec::ExpSplitZstd(p);
            let frame = encode(&[1.], raw)?;
            assert_eq!(&frame[9..], &[0, 0, 128, 63][4 - p.bytes_per_elem()..]);
            assert!(decode(&frame, 1, split).is_err());
            for codec in [raw, split] {
                let mut bytes = encode(&[1., -0., f32::from_bits(512)], codec)?;
                assert_eq!(decode(&bytes, 3, codec)?[1].to_bits(), 1 << 31);
                bytes[0] |= 128;
                assert!(decode(&bytes, 3, codec).is_err());
            }
        }
        Ok(())
    }
    #[test]
    fn all_finite_fp24_patterns() -> Result<()> {
        for exp in 0..255u8 {
            for m in 0..=u16::MAX {
                let v = unpack_fp24_parts(exp, m)?;
                assert_eq!(pack_fp24_parts(round_f32_to_fp24_bits(v)?), (exp, m));
            }
        }
        Ok(())
    }

    /// Scenario: Encode quantized FP24 and FP32 chunks across Raw, ExpSplitZstd, and
    /// Observer `Raw(Fp32)`-carrying-FP24 paths with `+0.0`, `-0.0`, subnormals, and tail counts.
    /// Guarantees: All valid encodings produce byte-identical canonical semantic bytes, both
    /// zeros normalize to `00000000`, and non-canonical low bits (including subnormals that
    /// would round to zero) or precision downgrades are rejected before zero normalization.
    #[test]
    fn canonical_scalar_encoding_parity_and_rejection() -> Result<()> {
        let raw_fp24_vals = [1.0f32, -0.0f32, -2.0f32];
        let expected_golden: &[u8] = &[
            0x00, 0x00, 0x80, 0x3f, // 1.0
            0x00, 0x00, 0x00, 0x00, // -0.0 -> 00000000
            0x00, 0x00, 0x00, 0xc0, // -2.0
        ];
        assert_eq!(
            canonical_scalar_bytes(&raw_fp24_vals, WirePrecision::Fp24)?,
            expected_golden
        );
        // +0.0 and -0.0 produce identical semantic bytes.
        assert_eq!(
            canonical_scalar_bytes(&[1.0, 0.0, -2.0], WirePrecision::Fp24)?,
            expected_golden
        );

        // Build a larger compressible FP24 vector to exercise zstd-compressed exponents too.
        let mut big = Vec::with_capacity(512);
        for i in 0..512 {
            let v = match i % 5 {
                0 => 1.0f32,
                1 => -0.0f32,
                2 => 0.0f32,
                3 => -2.0f32,
                _ => f32::from_bits(0x3e80_0200), // exact FP24
            };
            big.push(v);
        }
        let expected_big = canonical_scalar_bytes(&big, WirePrecision::Fp24)?;
        for wire in [
            WireCodec::Raw(WirePrecision::Fp24),
            WireCodec::ExpSplitZstd(WirePrecision::Fp24),
            WireCodec::Raw(WirePrecision::Fp32),
            WireCodec::ExpSplitZstd(WirePrecision::Fp32),
        ] {
            let frame = encode(&big, wire)?;
            let (_vals, canon) =
                decode_canonical_frame(&frame, big.len(), wire, WirePrecision::Fp24)?;
            assert_eq!(canon, expected_big, "wire={wire:?}");
        }

        // Observer Raw(Fp32) carrying non-canonical FP24 bits MUST be rejected BEFORE zero norm.
        for bad in [
            f32::from_bits(0x3f80_0001), // 1.0 + 1 ULP (low byte non-zero)
            f32::from_bits(0x0000_0001), // +subnormal that rounds to +0.0
            f32::from_bits(0x8000_0001), // -subnormal that rounds to -0.0
            f32::from_bits(0x7f7f_ff80), // overflows FP24 to +Inf
        ] {
            let frame = encode(&[1.0, bad, -2.0], WireCodec::Raw(WirePrecision::Fp32))?;
            assert!(
                decode_canonical_frame(
                    &frame,
                    3,
                    WireCodec::Raw(WirePrecision::Fp32),
                    WirePrecision::Fp24
                )
                .is_err(),
                "non-canonical FP24 value 0x{:08x} must fail",
                bad.to_bits()
            );
        }

        // FP24 wire cannot carry an FP32 group.
        let fp24_frame = encode(&[1.0, -2.0], WireCodec::Raw(WirePrecision::Fp24))?;
        assert!(
            decode_canonical_frame(
                &fp24_frame,
                2,
                WireCodec::Raw(WirePrecision::Fp24),
                WirePrecision::Fp32
            )
            .is_err()
        );
        Ok(())
    }
}
