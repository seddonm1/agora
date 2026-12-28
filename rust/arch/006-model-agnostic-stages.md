# ADR 006: Model-Agnostic `ModelSpec`, `PipelineSpec`, and `StageModule` Split

## Context

In Phase 1, `OLMicro` was wired directly into `ModelOwner`, `TrainingConfig`,
`Corpus`, `DevicePolicy`, and `checkpoint.rs`. Adding a new model architecture
(e.g., Llama, Qwen, or custom hybrid transformers) or splitting a model across
pipeline stages for Full Observers (Slice 2C) and Partial Trainers (Phase 3)
required decoupling model architecture details from the training runtime,
optimizer, SPARTA state averager, data loader, and checkpoint I/O.

## Decision

Introduce a three-layer model abstraction under `src/models/` with zero OLMicro
coupling anywhere in `src/core/`, `src/data.rs`, `src/net/`, or `src/tch/`:

1. **`ModelSpec` & `PipelineSpec` (`src/models/spec.rs`, `src/models/pipeline.rs`):**
   - Pure metadata traits describing blocks (`BlockSchema`), stem/head
     parameters, activation cut contracts (`ActivationSpec`), and tokenization
     policy (`TokenSpec` + `VerifiedTokenizer` / `VerifiedAssets`).
   - `Split::Balanced { stages }` and `Split::Cuts(Vec<u32>)` compile into an
     immutable, canonical `Pipeline` with deterministic BLAKE3 `Pipeline::digest()`
     and per-stage `StageDescriptor::layout_fingerprint(seed)` computed purely
     from sorted parameter metadata — **without allocating tensors**.
   - Every `StageDescriptor` binds its exact sorted parameter table and computes
     the identical `agora-layout-v2` SPARTA layout fingerprint used by
     `Sparta::new(&store, seed)`.

2. **`StageModule` & Generic Chunked Loss (`src/models/stage.rs`, `src/models/loss.rs`):**
   - Each stage implements `StageModule` (`forward_hidden`, `project_logits`,
     `context`). Default validated methods implement `forward`,
     `backward_from_grad`, and chunked FP32 cross-entropy `backward_loss` via
     `models::loss`.
   - `backward_pipeline` and `evaluate_pipeline` execute arbitrary `S`-stage
     pipelines through `StageModule` with detached cut boundaries and exact
     gradient continuity (`backward_from_grad`).

3. **One Independent `VarStore` / `Optimizer` / `Sparta` per Stage (`StageHost`):**
   - Because `tch::nn::Optimizer` registers every trainable variable in its
     `VarStore`, each hosted stage owns its own `VarStore`, `M::Stage`,
     `nn::Optimizer`, and `Sparta` instance inside `StageHost<M::Stage>`.
   - `optimize_pipeline` / `checked_clip_and_step_multi` performs **global L2
     gradient clipping (`max_norm = 1.0`) across all hosted stages** with a
     single packed device-to-host status transfer (`[loss, all_finite, d_0, s_0, ...]`),
     guaranteeing mathematical parity between `S = 1` and `S > 1` runs and
     atomic rejection on any non-finite gradient.
   - `StageHost` gives Full Trainers and future Partial Trainers bit-identical
     per-stage SPARTA masks, layout fingerprints, and independent round
     snapshots on stage `k`.

4. **Header-Driven Selective Safetensors Loader (`src/models/checkpoint.rs`):**
   - Parses the safetensors JSON header directly using a strict duplicate-key
     rejecting visitor, hashes the full file with streaming SHA-256, and loads
     only tensors required by `LoadScope::Full` or `LoadScope::Stage(k)` while
     validating skipped tensors' raw BF16/FP32 finiteness in bounded streaming
     buffers.
   - Supports canonical merged full checkpoints (cross-split compatible across
     any `S`) and metadata-bound stage-scoped checkpoints (`agora.scope=stage`).

5. **Run Descriptors (`src/core/server/descriptor.rs`):**
   - Preserves byte-identical `RunDescriptorV2` digests when
     `model.legacy_v2_tag(pipeline)` returns `Some(...)` (Phase 1 single-stage
     OLMicro compatibility).
   - Emits `RunDescriptorV3` for all multi-stage pipelines and new model
     families, binding `ModelMetadata::digest()`, `Pipeline::digest()`, and all
     stage SPARTA layout fingerprints.

6. **Proof of Zero Coupling (`src/models/toy.rs`):**
   - Test-only `ToyCausalLm` (3-block residual tanh LM, `vocab=17`, `EOS=3`,
     `width=8`, `max_context=32`) exercises the entire stack — `Corpus`,
     `DevicePolicy`, `ModelOwner`, `TrainingConfig::run`, `optimize_pipeline`,
     selective `LoadScope::Stage(k)`, cross-split checkpoints, `Sparta`, and
     transactional multi-stage `Boundary` streams — without touching OLMicro.

## Consequences

- `Olmicro` (`src/models/olmicro/`) is strictly one pluggable implementation of
  `ModelSpec` + `PipelineSpec` + `StageModule` selected only at the binary edge
  (`src/cli/catalog.rs`).
- Multi-stage networked training (`S > 1` with `Create`/`Join`) is rejected at
  validation time until Slice 2C adds multi-topic `stage-k` transport sessions
  and Full Observers.
- Partial Trainers (Phase 3) can load `LoadScope::Stage(k)` directly with
  constant memory proportional to one stage and exchange SPARTA weights
  identically with Full Trainers and Full Observers hosting stage `k`.
