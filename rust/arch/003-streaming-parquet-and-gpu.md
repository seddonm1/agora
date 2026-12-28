# ADR 003: Zero-Cache Streaming Parquet, `ModelOwner` GPU Thread, and Safe Checkpoints

## Context

The original workflow required a separate `agora-server prepare --parquet ...`
command that materialized `.u32.bin` files on disk, capped datasets at 10,000
documents, and loaded the full token stream into RAM. Meanwhile, training was
hardcoded to `Device::Cpu`, `tch`'s `clip_grad_norm` did not reject NaN global
norms when loss remained finite, and `store.save` truncated checkpoints in place.

## Decision

1. **Zero-cache multi-threaded Parquet streaming ([data.rs](../src/data.rs)):**
   - Remove the `prepare` subcommand and `.agora-cache` disk files entirely.
   - `CorpusIndex::inspect` hashes shards in parallel (up to 4 scoped threads)
     while folding `CorpusIdV2` and physical row offsets in deterministic
     lexicographical order.
   - `Readers::visit_text_rows` uses `ByteArrayColumnReader` to borrow `&str`
     directly from decoded Parquet pages without copying whole rows into
     intermediate `String`s.
   - Arbitrarily long UTF-8 documents (>64 KiB) split via `document_chunks` on
     nearby whitespace (falling back to UTF-8 char boundaries) and emit `EOS`
     (`100257`) strictly once at the true end of the document in both validation
     (`row % 100 == 99`) and training splits.
   - A supervised `PoolGuard` (1 reader + 1..4 tokenizer workers + bounded
     16 MiB leases via a single `Mutex`/`Condvar`) guarantees deterministic
     reordering, panic/error latching with immediate consumer wakeup, and clean
     thread joining on drop.
2. **Dedicated `ModelOwner` thread and real GPU support ([device.rs](../src/core/server/device.rs), [runtime.rs](../src/core/server/runtime.rs)):**
   - `DevicePolicy` (`auto`, `cpu`, `cuda:N`, `mps`) runs a throwaway training
     capability probe (SDPA, conv1d, gated delta recurrence, `index_select` /
     `index_copy_`, AdamW) before allocating the 275M model.
   - A dedicated `model-owner` OS thread serializes steps, SPARTA snapshots,
     atomic commits, validation, and checkpoint saves through typed `oneshot`
     commands, while CPU background tokenizers prefetch `HostBatch` windows.
3. **NaN-safe AdamW and atomic checkpoints:**
   - `checked_clip_and_step` packs `[loss, all_finite, divisor, scaled_sq_sum]`
     (where `divisor` is the safe normalization denominator `d`, clamped to `1.0`
     for all-zero gradients) into a **single** 4-scalar host transfer per step,
     computes an overflow-safe scaled global L2 norm, and aborts the step
     (clearing grads, preserving AdamW moments and masters) if any loss,
     gradient, or norm is non-finite.
   - `save_atomic` writes to a same-directory temp file, flushes, `sync_all`s,
     reloads and verifies exact FP32 tensor equality, publishes via unique
     no-clobber naming, and syncs the parent directory on Unix platforms.
4. **Minimal CLI:** Keep only `fetch` and `train` with 7 user-facing flags on
   `train` (including strict JSON `--config` with `deny_unknown_fields`).
