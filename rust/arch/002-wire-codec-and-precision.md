# ADR 002: FP32 Masters, Chunked Cross-Entropy, and ZipNN `ExpSplitZstd`

## Context

The initial Rust build kept master weights in BF16 and exchanged custom NF12
tiled BF16 frames. However, AI2's `olmo-core` originally trained OLMicro with
FP32 master weights and FP32 AdamW, and Python Agora trains in FP32. Moreover,
BF16's 7-bit mantissa is lossy for small SPARTA weight corrections
($\hat{\mu} - q_i$), and materializing `[B*T, 100352]` FP32 logits in a single
autograd graph causes severe memory spikes on long contexts.

## Decision

1. **FP32 master weights + FP32 AdamW:** Load verified BF16 or FP32 checkpoints
   into device-resident FP32 master parameters (`VarStore`) and run FP32 AdamW.
2. **Memory-bounded chunked FP32 cross-entropy:** `chunked_head_backward`
   processes `LOSS_CHUNK_TOKENS = 256` tokens at a time, freeing each chunk's
   `[256, 100352]` logits autograd graph immediately while accumulating `lm_head`
   gradients and `grad_h` on device with zero per-chunk host synchronization.
3. **Remove BF16 wire and NF12; adopt ZipNN-style `ExpSplitZstd` (`fp24` / `fp32`):**
   - Split IEEE-754 floats into 8-bit exponent bytes and mantissa+sign bytes,
     compressing only the low-entropy exponent stream with `zstd` level 1
     (falling back automatically to raw exponents if compression does not shrink
     the stream).
   - Default **`fp24`** uses round-to-nearest-even (`1 sign + 8 exp + 15 mantissa`,
     256× finer than BF16; ~41% smaller than raw FP32 on the OLMicro smoke
     fixture: ~32.6 MB vs 55.1 MB for a 5% slice, though ratios are
     workload-dependent and incompressible exponents fall back to raw bytes
     plus header framing).
   - Opt-in **`fp32`** is bit-exact lossless FP32 (typically ~16–30% smaller
     than raw FP32 on trained neural network weights, falling back to raw
     exponents when incompressible).
   - `WireCodec::Raw(Fp24 | Fp32)` emits little-endian uncompressed elements.
   - All codecs reject NaN, Inf, overflow-to-Inf, trailing bytes, and
     concatenated zstd frames.

## Alternatives Considered

- **NF12 / BF16 wire:** Rejected — too coarse for FP32 SPARTA delayed deltas
  and tied to BF16 storage.
- **Pure ternary (`+1 / 0 / -1`) updates:** Rejected as a replacement for
  SPARTA. Full-model ternary every step uses ~33× *more* bandwidth per step than
  5% FP24 SPARTA every 20 steps (~1.58 vs ~0.047 bits/param/step), requires an
  extra full FP32 VRAM buffer for error feedback, and delta-only updates cannot
  self-heal weight drift after packet loss or late joins. Block-scaled ternary
  pseudo-gradients remain an optional future hybrid alongside SPARTA anchors.
- **Orthogonal boundary transforms:** `WireCodec` remains completely separate
  from future Phase 3 differentiable activation compression (`Dense` /
  `LearnedBottleneck` / `Subspace`).
