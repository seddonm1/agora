# ADR 011 — Gradient and Loss Spike Guard, Deterministic Data Provenance, Document Quarantine and Worker Self-Recovery

**Status — Implemented**  
**Baseline — `504d06339f19aa2b5f235ac18be8883ece733117`**  
**Crate root — `rust/`**

## 1. Context and objective

A trainer must detect massive changes before committing them, reject the
affected optimizer attempt without contaminating its own state or its peers,
and recover automatically when a healthy training state is available.

This decision addresses [Backlog Item 1](../TODO.md), informed by the
[Marin pretraining Q&A](https://openathena.ai/blog/scaling-marins-open-llm-pre-training/#closing-qa).

Healthy pretraining generally changes gradually. Three observations require
different responses.

| Observation | Possible explanation | Response |
| --- | --- | --- |
| Sudden upward global gradient norm or optimizer update | Pathological batch, numerical instability, faulty computation | Reject before mutation, inspect provenance and assess worker health |
| Sudden downward training loss | Contaminated, repeated or memorized material | Reject before mutation and identify contributing documents |
| Sustained growth in embedding, recurrent, attention, MLP or output norms | Architecture or optimizer dynamics | Report component drift and retain the training history |

A non-finite or catastrophically large **existing parameter** is a fourth
case. The worker already has an unsafe model and must immediately stop
contributing weights.

A statistical anomaly establishes that an attempt was unusual. It does
not establish which document caused it, whether a peer acted maliciously,
or whether the model architecture is faulty.

### Related decisions

- [ADR 003](003-streaming-parquet-and-gpu.md) defines deterministic streaming,
  the model-owner thread and safe checkpoints.
- [ADR 004](004-sentinel-and-org-ban-voting.md) defines SPARTA SENTINEL and
  eventually consistent organization bans.
- [ADR 006](006-model-agnostic-stages.md) defines model-independent stages,
  independent optimizers and global gradient clipping.
- [ADR 007](007-multi-stage-observer.md) defines Observer following, frozen
  images and checkpoint bootstrap.
- [ADR 008](008-partial-trainers.md) defines Partial training, activation
  leases, global clipping, commit authorization and failure semantics.
- [ADR 009](009-olmicro-intermediate-checkpoints.md) defines checkpoint
  identity and fresh optimizer initialization.
- [ADR 010](010-persistent-iroh-docs.md) defines persistent organization
  replay, storage limits and shutdown.

This ADR extends those contracts while preserving their existing run
identities, checkpoint lineage, stage layouts, token accounting and
organization namespace.

All source line references below refer to the baseline commit.

## 2. Decision summary

Introduce five cooperating components.

1. A bounded provenance representation carried by every `HostBatch`.
2. A pure `SpikeGuard` that evaluates scalar observations before commit.
3. A guarded AdamW execution path that can inspect prospective weights and
   moments before applying them.
4. A per-worker recovery state machine with three escalating tiers and
   finite recovery budgets.
5. An optional, bounded organization-wide document quarantine projection
   replicated through the existing `iroh-docs` organization document.

Keep spike detection, SPARTA SENTINEL, pipeline SENTINEL and document
quarantine separate.

| Mechanism | Evaluates | Authority |
| --- | --- | --- |
| `SpikeGuard` | Local training attempt and candidate optimizer update | Reject local attempt or initiate recovery |
| `SentinelGate` | SPARTA contributions and returned means | Accept, reject, monitor and potentially accuse a peer |
| `PipelineSentinel` | Remote activation and gradient cuts | Reject pathological remote traffic and apply existing strike policy |
| `QuarantineTable` | Authenticated document votes | Derive a locally applicable document exclusion set |
| `RecoveryController` | Worker health and rejection history | Reset optimizer, replace weights, resume or stop |

Preserve consensus-free operation. A worker can reject a batch, quarantine
it locally and continue without waiting for another peer.

### 2.1 Non-negotiable invariants

For a guarded attempt rejected before its commit decision:

- Every hosted FP32 master parameter remains byte-identical.
- Every AdamW `exp_avg`, `exp_avg_sq` and bias-correction step remains
  byte-identical.
- No stage parameter version or owner version advances.
- No optimizer-step credit is recorded.
- No rejected gradient or candidate parameter can enter a SPARTA snapshot.
- No successful-step counter, accepted-loss accumulator, LR ramp or
  statistical baseline advances.
- All speculative gradients, activation leases and candidate buffers are
  released or cleared.
- The driver retains exact provenance for diagnosis.
- The next optimizer attempt consumes a fresh training window.

Recovery actions happen **after** the rejection transaction has completed.
An intentional optimizer reset or verified weight replacement is a separate,
observable state transition.

Previously accepted SPARTA exchanges remain independent operations.
A batch rejection does not reverse a previously committed exchange.

For Partial training, these guarantees cover every honest participant
before the first `Commit` transmission. Retain ADR 008's uncertainty rules
after decision transmission.

### 2.2 Scope

The guarded implementation must support:

- Solo Full Trainers.
- Clustered Full Trainers with `S = 1`.
- Clustered Full Trainers with `S >= 2`.
- `PipelineRole::Partial(k)` for every `0 <= k < S`.
- Local training and frozen CPU participation by
  `PipelineRole::FullFallback`.
- CPU Full Observers.
- `--local` and mixed `--local-roles` supervision.
- The production Iroh adapter and deterministic simulation adapter.

The initial rollout is opt-in. Existing configurations without guard
settings retain their existing training behavior. The current mandatory
finite checks remain enabled in all configurations.

## 3. Baseline audit

Several implementation details constrain this decision.

| Source | Existing behavior | Required extension |
| --- | --- | --- |
| [`data.rs:24–45`](../src/data.rs#L24) | Bounded stream limits and `HostBatch { ids, batch, context }` | Carry bounded provenance |
| [`data.rs:203–295`](../src/data.rs#L203) | Per-shard inspection followed by conversion to global physical row offsets | Retain shard-local physical offsets |
| [`data.rs:301–361`](../src/data.rs#L301) | `Readers::visit_text_rows` passes a global physical row and optional text | Preserve identity through shuffle and tokenization |
| [`data.rs:660–748`](../src/data.rs#L660) | Ordered token consumption, one-token overlap and two-batch feeder | Keep provenance aligned and prevent stale prefetched batches |
| [`optimizer_sparta_async_nstep.rs:35–87`](../src/core/optimization/optimizer_sparta_async_nstep.rs#L35) | Full pipeline validation, backward and global optimization | Split inspection, decision and application |
| [`optimizer_sparta_async_nstep.rs:115–228`](../src/core/optimization/optimizer_sparta_async_nstep.rs#L115) | Single packed status read followed by gradient scaling and `opt.step()` | Expose pre-clip norm and prospective update validation |
| [`optimizer_sparta_async_nstep.rs:230–346`](../src/core/optimization/optimizer_sparta_async_nstep.rs#L230) | Partial gradient `Summary`, scaling, then AdamW and post-step finite checks | Stage a candidate update before decision |
| [`owner.rs:61–66`](../src/core/server/owner.rs#L61) | Generic `StageHost<T, O>` holds weights, optimizer, SPARTA and versions | Add guarded optimizer and per-stage health state |
| [`owner.rs:1020–1075`](../src/core/server/owner.rs#L1020) | Full steps increment versions and record credit after `optimize_pipeline` | Return a typed accepted or rejected outcome |
| [`runtime.rs:536–705`](../src/core/server/runtime.rs#L536) | Successful owner replies advance loop counters and reporting | Count accepted attempts only |
| [`partial.rs:587–1531`](../src/core/server/partial.rs#L587) | Partial driver, worker supervision, attempt reconciliation and stage saves | Distinguish numerical rejection from routing failure and uncertainty |
| [`stage_worker.rs:1045–1279`](../src/core/server/stage_worker.rs#L1045) | Prepared, scaled, committed and aborted worker states | Insert prospective update validation |
| [`transport/pipeline.rs:2318–2406`](../src/net/transport/pipeline.rs#L2318) | Driver verifies loss, combines gradient summaries and sends `Commit` | Decide global anomalies and obtain downstream guard approval first |
| [`transport/pipeline.rs:3826–3982`](../src/net/transport/pipeline.rs#L3826) | Downstream stages currently learn the global scale through `Commit` | Add a reversible validation exchange |
| [`owner.rs:349–487`](../src/core/server/owner.rs#L349) | Verified install is restricted to pristine startup | Introduce a distinct recovery installation transaction |
| [`observer.rs:433–650`](../src/core/server/observer.rs#L433) | Observer freezes and exports CPU images, promotes serveable artifacts and reports progress | Compute component telemetry and validate images before promotion |
| [`org_doc.rs:327–334`](../src/net/transport/org_doc.rs#L327) | Five memory-mode download prefixes | Add `quarantine/` |
| [`org_doc.rs:1193–1200`](../src/net/transport/org_doc.rs#L1193) | Five persistent-mode download prefixes | Install the same six-prefix policy |
| [`org_store.rs:560–714`](../src/net/transport/org_store.rs#L560) | Signature-verified offline document streaming | Preserve replay integrity for the sixth family |
| [`sim.rs:2073–2184`](../src/net/sim.rs#L2073) | Simulated trainer and Observer SPARTA execution | Exercise the same recovery coverage rules |
| [`sim.rs:3204–3635`](../src/net/sim.rs#L3204) | Virtual-time owner port and real `StageWorker` pump | Exercise guarded commit and recovery transitions |

Three baseline limitations materially affect the design.

**AdamW state is opaque.** The locked `tch = 0.28.0` implementation exposes
`nn::Optimizer::step`, `zero_grad`, `set_lr` and
`trainable_variables`. It does not expose transactional access to native
AdamW moments and bias-correction counters. Calling `step()` and subsequently
restoring the parameters cannot satisfy atomic rejection.

**A normal zero-credit SPARTA round is insufficient for healing.**
Normal trainers still snapshot their masters and apply delayed corrections.
The Observer path already supports receive-only snapshots and direct
replacement of selected coordinates.

**A SPARTA round covers a partition.** The current selector uses up to
20 partitions per tensor. A single successful round cannot generally
replace an entire corrupted model.

The remaining sections address each limitation explicitly.

---

## 4. Deterministic data provenance

### 4.1 Canonical document identity

Use the following identities in `src/data.rs`.

```rust
pub type CorpusId = [u8; 32];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DocumentId {
    pub corpus_id: CorpusId,
    pub shard_idx: u64,
    pub physical_row: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DocumentOccurrence {
    pub document: DocumentId,
    pub epoch: u64,
}
```

`shard_idx` is the zero-based index in the sorted file order used by
`CorpusIndex::inspect`.

`physical_row` is the zero-based physical row within that shard, including
nulls, empty strings, validation rows and preceding row groups.

`epoch` is the occurrence's zero-based training epoch.

A quarantine applies to `DocumentId` across all future epochs. An anomaly
report identifies `DocumentOccurrence`, retaining the exact training
occurrence that contributed tokens.

Keep the dataset's existing identity.

- Do not alter `agora-corpus-v2`.
- Do not add file paths, quarantine state or epochs to the corpus digest.
- Do not alter the digest folding order.
- Do not change [`DATA_POLICY`](../src/core/server/descriptor.rs#L19).
- Do not renumber rows after filtering.
- Do not introduce another Parquet inspection or content-hashing pass.

A changed shard changes `corpus_id` and therefore creates a separate
quarantine namespace.

### 4.2 Preserve physical coordinates during inspection

[`inspect_shard`](../src/data.rs#L203) initially records row-group offsets
relative to the shard. `CorpusIndex::inspect` subsequently adds the total
number of rows in all preceding files.

Extend the private `Shard` structure.

```rust
struct Shard {
    path: PathBuf,
    stamp: Stamp,
    text_column: usize,
    groups: Vec<(usize, usize)>,
    first_global_row: usize,
    physical_rows: usize,
}
```

Populate both additional fields during the existing ordered fold at
[`data.rs:275–286`](../src/data.rs#L275).

The existing `Readers::visit_text_rows` callback receives `global`.
Construct the shard-local coordinate using checked subtraction.

```rust
let physical_row = global
    .checked_sub(shard.first_global_row)
    .context("physical row precedes shard")?;

ensure!(physical_row < shard.physical_rows, "row outside shard");
```

Continue using the existing global coordinate for the validation split.

```rust
let validation = global % 100 == 99;
```

A shard boundary must never restart the physical holdout calculation.

Expose a checked metadata-only resolver.

```rust
impl CorpusIndex {
    pub fn resolve_document(
        &self,
        global_row: u64,
    ) -> Result<DocumentId>;

    pub fn contains_training_document(
        &self,
        document: DocumentId,
    ) -> bool;
}
```

`contains_training_document` validates the corpus, shard, physical bounds
and holdout exclusion without opening a file. It cannot determine whether
the physical text is null or empty from the existing index alone.

### 4.3 Carry provenance through shuffle, chunking and tokenization

The existing reader shuffles three levels.

1. Files using `[seed, epoch]`.
2. Row groups using `[seed, epoch, file]`.
3. Document windows using `[seed, epoch, file, group, number]`.

Preserve these inputs, the existing Fisher–Yates implementation, the
256-document window, the 2 MiB shuffle limit and the singleton treatment
of exceptionally large documents.

Replace the reader's text-only `Cow<'_, str>` entries with tagged entries.

```rust
struct PendingDocument<'a> {
    global_row: u64,
    text: Cow<'a, str>,
}

struct JobChunk {
    global_row: u64,
    text: String,
    last: bool,
}
```

Each `Job` belongs to one epoch. Carry that epoch once on the job.

```rust
struct Job {
    seq: u64,
    epoch: u64,
    chunks: Vec<JobChunk>,
    lease: Lease,
}
```

The reader constructs the same logical document windows before applying
document exclusions. Shuffle tagged documents together.

Filtering before constructing shuffle windows would change window boundaries
and the relative order of otherwise unaffected documents. Apply filtering
after the original window has been established and shuffled, and before
encoding excluded documents.

`document_chunks` continues to split long UTF-8 documents exactly as it does
at [`data.rs:364–382`](../src/data.rs#L364).

Every chunk inherits the same physical row. Only the final chunk receives
EOS. EOS belongs to that physical document.

The tokenizer worker records token boundaries around its existing call to
`Encoder::encode`.

```rust
let start = ids.len();
encoder.encode(&chunk.text, chunk.last, &mut scratch, &mut ids)?;
let end = ids.len();

if end > start {
    append_run(&mut runs, chunk.global_row, end)?;
}
```

Use a bounded run table alongside the encoded IDs.

```rust
struct EncodedRun {
    end: u32,
    global_row: u64,
}

struct Encoded {
    epoch: u64,
    ids: Vec<u32>,
    runs: Vec<EncodedRun>,
    _lease: Lease,
}
```

Adjacent encoded chunks from the same document may be coalesced. Empty
tokenizer output from an intermediate chunk contributes no run.

Preserve the existing ordered `BTreeMap<u64, Encoded>` and sequence-number
discipline at [`data.rs:564–570`](../src/data.rs#L564).

A skipped job still completes its sequence number, either as an empty
ordered result or as an explicit skip record. Never create a sequence gap.

### 4.4 Bounded `HostBatch` representation

A training window contains exactly `N + 1` tokens, where `N = B * T`.

Attach a compact run-length representation to that window.

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CorpusSplit {
    Training,
    Validation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProvenanceRun {
    pub global_row: u64,
    pub end: u32,
    pub epoch_delta: u32,
}

pub struct BatchProvenance {
    corpus_id: CorpusId,
    split: CorpusSplit,
    first_epoch: u64,
    runs: Box<[ProvenanceRun]>,
    shard_bounds: Arc<[ShardBounds]>,
}

pub struct HostBatch {
    ids: Vec<i64>,
    batch: usize,
    context: usize,
    provenance: BatchProvenance,
}
```

`ShardBounds` is immutable metadata shared by all batches from an index.
It contains only the global starting row and physical row count of each
shard.

The in-memory `global_row` is a compact, lossless encoding of
`(shard_idx, physical_row)`.

A run covers the half-open token interval from the preceding run's `end`
to its own exclusive `end`. The first run starts at zero.

Require:

- Strictly increasing run ends.
- A final run end equal to `ids.len()`.
- Positive run lengths.
- No adjacent runs with identical occurrence identity.
- Checked conversions and additions.
- Every run resolving to a valid row in the indicated split.
- Nondecreasing epochs.

Expose read-only accessors.

```rust
impl HostBatch {
    pub fn provenance(&self) -> &BatchProvenance;

    pub fn occurrences(
        &self,
    ) -> impl Iterator<Item = DocumentOccurrence> + '_;

    pub fn occurrences_in(
        &self,
        token_range: std::ops::Range<usize>,
    ) -> Result<impl Iterator<Item = DocumentOccurrence> + '_>;
}
```

The representation is bounded by the number of tokens in the window.

```text
runs <= N + 1
N <= 128 * 65,536
size_of::<ProvenanceRun>() == 16
maximum run storage <= 16 * (N + 1) bytes
```

Assert the run layout in tests. Use checked allocation and bounded vector
growth. A worst-case supported window can require approximately 128 MiB of
run metadata. Include this cost in host-memory planning and avoid
duplicating provenance for each microbatch.

The usual case scales with the number of contributing documents, which
can be much smaller than `N`.

Account for job chunk metadata, encoded run tables and any retained raw
chunks in `StreamLimits::LEASE`. Recompute the existing 16 MiB lease
limit using the expanded costs, keeping the worker count in `1..=4`.

Do not assume that the existing 4 KiB job allowance covers all new fields.

### 4.5 Token overlap and packed sequences

[`TokenStream::read`](../src/data.rs#L679) currently carries the last
shifted target into the next training window.

Replace `overlap: Option<i64>` with an overlapping token and occurrence.

```rust
struct Overlap {
    id: i64,
    global_row: u64,
    epoch: u64,
}
```

Carry the row and epoch even when the overlap crosses a job, file or
epoch boundary.

For microbatch `i` of `M`, let `b = B / M`.

```text
r = i * b * T

input provenance       [r,     r + b*T)
target provenance      [r + 1, r + b*T + 1)
combined provenance    [r,     r + b*T + 1)
```

Retain the existing `HostBatch::microbatch`,
`HostBatch::target_labels_digest` and `HostBatch::to_device` behavior at
[`data.rs:57–156`](../src/data.rs#L57).

Provenance remains on the CPU. Never include it in tensor serialization,
GPU transfers, target-label digests or model inputs.

Example:

```text
Document A             tokens [11, 12, EOS]
Document B             tokens [21, 22, EOS]
Document C             tokens [31, 32, EOS]

B = 1, T = 4

Window 1               [11, 12, EOS, 21, 22]
Provenance             A:[0,3), B:[3,5)

Window 2               [22, EOS, 31, 32, EOS]
Provenance             B:[0,2), C:[2,5)
```

A rejection of Window 1 reports A and B. If B becomes quarantined before
the next window is admitted, discard B's overlapping token and remaining
encoded tokens before constructing the next window.

### 4.6 Validation provenance

Extend [`Corpus::validation_batches`](../src/data.rs#L470) using the same
run representation.

Validation continues to use physical rows `99, 199, ...` and the existing
wraparound behavior. Assign epoch zero to the first traversal and increment
the validation occurrence epoch on each wraparound through the collected
validation token sequence.

Use `CorpusSplit::Validation` to distinguish validation occurrences.

Training quarantine never changes the validation set. Validation losses
never enter the training spike baseline.

### 4.7 Deterministic quarantine filtering

Introduce a pure, immutable document exclusion snapshot.

```rust
pub struct DocumentFilter {
    pub corpus_id: CorpusId,
    pub revision: u64,
    pub digest: [u8; 32],
    excluded: Box<[DocumentCoordinate]>,
}

pub struct DocumentCoordinate {
    pub shard_idx: u64,
    pub physical_row: u64,
}
```

Sort and deduplicate coordinates. Bind `digest` to the corpus identity and
canonical sorted coordinates using a versioned BLAKE3 domain.

The loader receives a filter snapshot through a narrow API. `data.rs`
must not depend on Iroh, `Transport`, `BanTable` or any network service.

```rust
impl Corpus {
    pub fn stream_filtered(
        &self,
        seed: u64,
        batch: usize,
        context: usize,
        workers: usize,
        initial_filter: Arc<DocumentFilter>,
    ) -> Result<TokenStream>;
}
```

The existing `Corpus::stream` remains available and supplies an empty
filter.

#### Filter application boundaries

For guarded training, use a demand-driven feeder that accepts an immutable
filter for each requested logical training window.

The existing tokenizer pool may continue bounded speculative work.
The guarded feeder must not build two complete future `HostBatch` values
under an obsolete filter.

Implement the following ordering.

1. The training controller requests a window with its current filter.
2. The ordered consumer pins this filter for the complete window.
3. The reader tags documents before shuffle and applies exclusions before
   tokenization wherever the current filter is already available.
4. Workers return ordered results with their source coordinates.
5. The consumer rechecks every buffered run and the overlap against the
   pinned filter before appending tokens.
6. A newly excluded document contributes no retained token, including EOS.
7. A filter change takes effect at the next logical window boundary.
   Already admitted attempts keep their original filter.

A filter can shrink when a voter becomes banned. Speculative filtering
must therefore preserve enough information to reconstruct an excluded
chunk if it becomes eligible before consumption.

For guarded streams, retain the original bounded `JobChunk` text for
speculatively skipped chunks until their ordered cursor is consumed.
Encode a newly eligible chunk from that retained text using the same
verified tokenizer and EOS policy. Charge retained text against the
job lease. Release it when the consumer advances past the chunk.

This avoids rereading Parquet and prevents speculative worker completion
order from determining the effective token stream.

A filter revision must never cause a restart from the beginning of the
dataset. Preserve the physical reader cursor and original shuffle order.

#### Determinism contract

Given identical:

- Corpus bytes and verified tokenizer.
- Producer seed.
- Batch and context dimensions.
- Sequence of filter snapshots at logical window boundaries.

The resulting token IDs and provenance must be identical across worker
counts and scheduling orders.

With an empty filter, the token stream must remain byte-for-byte identical
to the baseline implementation.

With a populated filter, the output is the original ordered document stream
with excluded document occurrences removed. Normal repacking can change
subsequent batch boundaries.

Asynchronous organization delivery can change when a filter becomes
effective on different workers. Reproducibility therefore includes the
filter revision history. Record the canonical filter digest and activation
window number for every change.

### 4.8 Preventing stream exhaustion

The current reader checks `seq > start` at
[`data.rs:875`](../src/data.rs#L875). Empty skip records make this check
insufficient.

Add ordered end-of-epoch markers carrying:

- Epoch number.
- Number of physical training rows visited.
- Number of nonempty training documents.
- Number of tokens emitted after filtering.

Track usable documents from the ordered physical traversal. Every nonempty
training document emits at least its final EOS under the current tokenizer
contract.

If a complete epoch produces zero eligible tokens:

1. Stop the stream.
2. Wake every blocked reader, worker and consumer.
3. Return a typed `NoUsableTrainingDocuments` error.
4. Report the corpus, filter digest, local exclusions and quorum exclusions.
5. Never spin through successive empty epochs.

Count only actual admitted tokens when determining progress.

The network-derived exclusion limits in §10 additionally prevent remote
votes from consuming the entire observed usable corpus.

---

## 5. Pure pre-commit spike guard

### 5.1 Module boundary

Add:

```text
src/core/optimization/spike_guard.rs
src/core/optimization/guarded_adamw.rs
src/core/server/recovery.rs
src/net/protocol/quarantine.rs
```

Register the optimization modules in the inline `optimization` module
in [`src/core/mod.rs`](../src/core/mod.rs).

`spike_guard.rs` is pure Sans-I/O Rust.

It must contain no:

- `Tensor`, `VarStore` or device access.
- Tokio tasks, channels or timers.
- Network capability.
- Filesystem access.
- Randomness.
- Serialization or wire encoding.
- Wall-clock reads.

All time, attempt identity and scalar observations are supplied by callers.

The same implementation runs in unit tests, production model owners and
DST owner pumps.

### 5.2 Configuration

Use explicit validated numerical settings.

```rust
#[derive(Clone, Debug, PartialEq)]
pub struct SpikeGuardConfig {
    pub window_size: usize,
    pub warmup_steps: usize,

    pub grad_mad_multiplier: f64,
    pub grad_ratio: f64,
    pub grad_abs_max: f64,
    pub grad_min_delta: f64,

    pub loss_mad_multiplier: f64,
    pub loss_drop_fraction: f64,
    pub loss_min_drop: f64,
    pub loss_floor: f64,

    pub max_param_rms: f64,
    pub max_param_abs: f64,
    pub max_component_jump: f64,
    pub component_rms_floor: f64,

    pub max_update_relative: f64,
    pub max_update_abs: f64,

    pub component_report_every: usize,
    pub drift_window: usize,
    pub drift_ratio: f64,
}
```

Initial guarded-profile defaults:

| Setting | Default | Meaning |
| --- | ---: | --- |
| `window_size` | 64 | Maximum accepted observations |
| `warmup_steps` | 32 | Accepted observations required for adaptive checks |
| `grad_mad_multiplier` | 10.0 | Robust gradient deviation multiplier |
| `grad_ratio` | 5.0 | Minimum gradient amplification relative to the median |
| `grad_abs_max` | 10,000.0 | Absolute pre-clip global gradient ceiling |
| `grad_min_delta` | 0.1 | Minimum meaningful gradient increase |
| `loss_mad_multiplier` | 10.0 | Robust loss deviation multiplier |
| `loss_drop_fraction` | 0.50 | Minimum proportional loss reduction |
| `loss_min_drop` | 0.5 | Minimum absolute loss reduction in nats per token |
| `loss_floor` | 0.5 | Disable adaptive downward detection near convergence |
| `max_param_rms` | 100.0 | Absolute component RMS ceiling |
| `max_param_abs` | 1,000.0 | Absolute individual parameter ceiling |
| `max_component_jump` | 4.0 | Maximum one-step component RMS growth factor |
| `component_rms_floor` | 0.01 | Denominator protection for small or zero-initialized components |
| `max_update_relative` | 2.0 | Maximum component update RMS relative to protected parameter RMS |
| `max_update_abs` | 1.0 | Maximum absolute individual parameter change |
| `component_report_every` | 100 | Healthy optimizer steps between telemetry samples |
| `drift_window` | 8 | Number of component telemetry samples |
| `drift_ratio` | 1.5 | Sustained growth warning threshold |

These are conservative initial engineering defaults. They require
calibration against healthy OLMicro training traces before default
enablement.

Validate:

```text
8 <= window_size <= 1024
4 <= warmup_steps <= window_size
grad_mad_multiplier >= 1
grad_ratio > 1
0 < loss_drop_fraction < 1
max_component_jump > 1
1 <= component_report_every <= 1,000,000
4 <= drift_window <= 256
drift_ratio > 1
```

All numerical thresholds must be finite and positive. Reject configurations
whose arithmetic can produce invalid bounds.

### 5.3 Observation and decision types

Use compact scalar inputs.

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpikeReason {
    UpwardGradSpike,
    DownwardLossDrop,
    NonFinite,
    ParamNormBlowup,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpikeSource {
    Loss,
    Gradient,
    GlobalGradNorm,
    ExistingParameter,
    CandidateParameter,
    CandidateMoment,
    CandidateUpdate,
}

pub struct GlobalObservation {
    pub mean_loss: f64,
    pub global_grad_norm: f64,
    pub loss_finite: bool,
    pub gradients_finite: bool,
}

pub struct ComponentObservation {
    pub stage: u16,
    pub component: u16,
    pub elements: u64,
    pub before_l2: f64,
    pub after_l2: f64,
    pub max_abs_before: f64,
    pub max_abs_after: f64,
    pub update_l2: f64,
    pub update_max_abs: f64,
    pub moments_finite: bool,
}

pub struct GuardViolation {
    pub reason: SpikeReason,
    pub source: SpikeSource,
    pub stage: Option<u16>,
    pub component: Option<u16>,
    pub observed: Option<f64>,
    pub median: Option<f64>,
    pub mad: Option<f64>,
    pub threshold: Option<f64>,
    pub accepted_samples: usize,
    pub existing_weights_unsafe: bool,
}

pub enum GuardDecision {
    Accept,
    Reject(GuardViolation),
}
```

Use a separate classification for positive infinity, negative infinity and
NaN when converting a non-finite value to a telemetry record. Avoid emitting
non-finite JSON numbers.

Keep the statistical state independent of the batch's document list.

```rust
pub struct SpikeGuard {
    config: SpikeGuardConfig,
    gradients: VecDeque<f64>,
    losses: VecDeque<f64>,
    accepted: u64,
}
```

Recommended interface:

```rust
impl SpikeGuard {
    pub fn new(config: SpikeGuardConfig) -> Result<Self>;

    pub fn inspect_global(
        &self,
        observation: &GlobalObservation,
    ) -> GuardDecision;

    pub fn inspect_components(
        &self,
        components: &[ComponentObservation],
    ) -> GuardDecision;

    pub fn record_accepted(
        &mut self,
        observation: GlobalObservation,
    );

    pub fn reset_baseline(&mut self);
}
```

Inspection is read-only.

Only a successful optimizer commit may call `record_accepted`. If a
prospective update fails after global inspection, the global observation
is discarded.

A guard instance belongs to a particular training population. Never share
one rolling history between unrelated runs, validation data, frozen
fallback requests and ordinary Full training.

### 5.4 Robust rolling statistics

Maintain bounded rolling histories of accepted pre-clip gradient norms and
accepted training losses.

Use the median and median absolute deviation.

```text
m       = median(history)
MAD     = median(abs(x - m))
sigma   = 1.4826 * MAD
```

Use sorted finite `f64` values and `f64::total_cmp`. For an even-length
sample, calculate the midpoint of the two central values using
overflow-safe arithmetic.

Recompute from the bounded history during inspection. A window of at most
1,024 values does not justify an approximate distributed quantile
implementation.

Keep the observation order equal to the successful local commit order.

The current candidate never participates in its own baseline.

### 5.5 Upward gradient spikes

Measure the global gradient norm before clipping.

Preserve the overflow-safe reduction already implemented at
[`optimizer_sparta_async_nstep.rs:149–209`](../src/core/optimization/optimizer_sparta_async_nstep.rs#L149).

For each stage:

```text
d_k = max(abs(g_k)) when positive, otherwise 1
s_k = sum((g_k / d_k)^2)
```

Combine in host `f64`.

```text
D = max(d_k)
G = D * sqrt(sum(s_k * (d_k / D)^2))
```

Retain the existing clipping scale.

```text
scale = min(1, 1 / (G + 1e-6))
```

Reject immediately if:

- Training loss is non-finite.
- Any gradient is non-finite.
- Any required gradient-norm scalar is non-finite.
- The reconstructed global norm is non-finite.
- `G > grad_abs_max`.

The absolute ceiling remains active throughout warmup and recovery.

After warmup:

```text
G_adaptive = max(
    median_G + grad_mad_multiplier * sigma_G,
    median_G * grad_ratio,
    median_G + grad_min_delta
)

G_limit = min(grad_abs_max, G_adaptive)
```

Reject when `G > G_limit`.

Using both a ratio and an absolute minimum increase protects against a
collapsed MAD or a nearly zero gradient baseline.

Example:

```text
Accepted gradient median       2.0
MAD                            0.2
Robust sigma                   0.29652
Adaptive limit                 max(4.9652, 10.0, 2.1) = 10.0

Candidate gradient norm        92.0
Decision                       UpwardGradSpike
```

Global clipping still applies to accepted updates. Clipping alone cannot
identify a pathological batch because it removes information about the
original magnitude.

### 5.6 Sudden downward loss drops

Use the mean training cross-entropy in nats per token.

Full training already returns this quantity through
[`backward_pipeline_with_target_flag`](../src/models/pipeline.rs#L459).
Partial training reconstructs it from the ordered sum of returned
microbatch losses divided by `N = B*T`.

Keep all existing target validity, valid-token and cross-entropy envelope
checks.

After warmup, compute:

```text
drop_limit = max(
    loss_mad_multiplier * sigma_L,
    loss_drop_fraction * median_L,
    loss_min_drop
)

lower_limit = median_L - drop_limit
```

Reject only if every condition holds.

```text
median_L > loss_floor
previous_accepted_loss > loss_floor
lower_limit > 0
candidate_loss < lower_limit
previous_accepted_loss - candidate_loss > loss_min_drop
candidate_loss < previous_accepted_loss * (1 - loss_drop_fraction)
```

The final two checks distinguish a sudden change from smooth convergence
through an older rolling baseline.

Example:

```text
Accepted loss median           3.20
Previous accepted loss         3.18
MAD                            0.05
Robust sigma                   0.07413
Drop limit                     max(0.7413, 1.60, 0.50) = 1.60
Lower limit                    1.60

Candidate loss                 0.12
Decision                       DownwardLossDrop
```

Normal low-loss convergence:

```text
Accepted loss median           0.31
Previous accepted loss         0.29
Candidate loss                 0.20
Decision                       Accept
Reason                         Loss floor protection
```

An invalid target is a structural or data-contract failure. It must fail
closed and be reported separately from contamination detection.

### 5.7 Parameter and optimizer update anomalies

For each component with `n` elements, calculate:

```text
R_before = before_l2 / sqrt(n)
R_after  = after_l2 / sqrt(n)
U        = update_l2 / sqrt(n)

reference = max(R_before, component_rms_floor)

jump            = R_after / reference
relative_update = U / reference
```

Evaluate the following hard checks on every guarded attempt.

| Condition | Reason | Recovery implication |
| --- | --- | --- |
| Existing parameter is non-finite | `NonFinite` | Immediate Tier 3 |
| Existing RMS or maximum absolute parameter exceeds its ceiling | `ParamNormBlowup` | Immediate Tier 3 |
| Candidate parameter or moment is non-finite | `NonFinite` | Reject candidate, assess live weights and optimizer |
| Candidate component RMS exceeds `max_param_rms` | `ParamNormBlowup` | Reject candidate |
| Candidate maximum absolute parameter exceeds `max_param_abs` | `ParamNormBlowup` | Reject candidate |
| `jump > max_component_jump` | `ParamNormBlowup` | Reject candidate |
| `relative_update > max_update_relative` | `UpwardGradSpike`, source `CandidateUpdate` | Reject candidate |
| `update_max_abs > max_update_abs` | `UpwardGradSpike`, source `CandidateUpdate` | Reject candidate |

A finite but unexpectedly large update can originate from accumulated AdamW
state even if the current gradient appears healthy.

The distinction between existing and prospective parameters is essential.
A rejected prospective update does not establish that the currently
committed model has diverged.

Use stable violation priority:

1. Unsafe existing parameters.
2. Non-finite loss, gradients, candidate moments or candidate parameters.
3. Absolute parameter and update ceilings.
4. Global gradient spike.
5. Adaptive downward loss drop.
6. Other candidate component jump limits.

For simultaneous violations retain the primary reason and a bounded list
of secondary violations in local diagnostics.

### 5.8 Slow component drift

Use a separate `ComponentDriftMonitor`.

Maintain a bounded history of accepted, cadence-sampled component RMS values.

For a full drift window of length `D`:

```text
early = median(first D/2 samples)
late  = median(last D/2 samples)

growth = late / max(early, component_rms_floor)
```

Emit a warning when:

- `growth >= drift_ratio`.
- At least three quarters of the consecutive sample differences are
  nonnegative.
- The component remains within all hard parameter and update limits.

Include the elapsed accepted steps, stage rounds and component identity.

Do not reject a batch, quarantine documents, reset AdamW or accuse a peer
solely because of sustained drift.

A component that eventually crosses an absolute safety ceiling is handled
by the hard guard.

Use hysteresis when clearing a warning. Clear after two consecutive complete
windows with growth below `1 + (drift_ratio - 1) / 2`.

---

## 6. Model-independent component norms

### 6.1 Metadata contract

Extend [`ModelSpec`](../src/models/spec.rs#L320) with a defaulted metadata
method.

```rust
pub struct ComponentGroup {
    pub name: String,
    pub parameter_indices: Vec<usize>,
}

pub trait ModelSpec: PipelineSpec + Send + Sync + Sized + 'static {
    // Existing methods remain unchanged.

    fn component_groups(
        &self,
        descriptor: &StageDescriptor,
    ) -> Result<Vec<ComponentGroup>> {
        Ok(vec![ComponentGroup {
            name: "stage".to_owned(),
            parameter_indices: (0..descriptor.parameters.len()).collect(),
        }])
    }
}
```

The default preserves existing third-party model implementations.

Indices refer to the canonical sorted `StageDescriptor::parameters` table
at [`models/pipeline.rs:85–86`](../src/models/pipeline.rs#L85).

Do not assume that `nn::Optimizer::trainable_variables()` returns tensors
in canonical descriptor order.

At owner construction:

1. Call `StageDescriptor::validate_store`.
2. Resolve each canonical parameter name through the stage's `VarStore`.
3. Verify shape, device, FP32 kind, trainability and uniqueness.
4. Validate the component groups.
5. Cache the mapping and tensor handles for the lifetime of that host.

Require:

- At least one group.
- At most 1,024 groups per stage.
- Unique, nonempty names of at most 96 ASCII bytes.
- Every group covering at least one parameter.
- Every parameter assigned exactly once.
- Checked element counts.
- Deterministic group ordering.

Rebuild the mapping on every successful host replacement.

The mapping has no effect on `Pipeline::digest`, parameter layouts,
checkpoint names, partition masks or run descriptors.

### 6.2 OLMicro implementation

Implement OLMicro-specific grouping within
[`models/olmicro/mod.rs`](../src/models/olmicro/mod.rs#L32) or its private
[`schema.rs`](../src/models/olmicro/schema.rs#L12).

The current ten-block OLMicro schema uses full attention in blocks 4 and 9.
The other eight blocks use gated DeltaNet.

| Component name | Canonical parameters |
| --- | --- |
| `embeddings` | `model.embed_tokens.weight` |
| `embed_norm` | `model.embed_norm.weight` |
| `block.{i}.deltanet` | `model.layers.{i}.linear_attn.*` |
| `block.{i}.attention` | `model.layers.{i}.self_attn.*` |
| `block.{i}.mlp` | `model.layers.{i}.mlp.*` |
| `block.{i}.norms` | `input_layernorm`, `post_attention_layernorm`, `ffn_layernorm`, `post_feedforward_layernorm` |
| `final_norm` | `model.norm.weight` |
| `lm_head` | `lm_head.weight` |

DeltaNet grouping includes its projections, convolution weights, `A_log`,
`dt_bias` and output normalization.

Full-attention grouping includes the projections, attention gate and
query/key normalization.

Use the canonical schema to recognize all expected parameters. Reject
unclassified parameters in the OLMicro implementation so future schema
changes cannot silently disappear from monitoring.

Keep input embeddings and `lm_head` separate to expose independent growth.

### 6.3 ToyCausalLm implementation

Implement grouping in [`models/toy.rs:165–252`](../src/models/toy.rs#L165).

| Component | Parameters |
| --- | --- |
| `embeddings` | `toy.embed.weight` |
| `block.{i}.residual` | `toy.blocks.{i}.weight`, `toy.blocks.{i}.bias` |
| `lm_head` | `toy.head.weight` |

Test every supported Toy split, including custom cuts.

No code in `core/`, `data.rs`, `net/` or `tch/` may import OLMicro to
interpret parameter names.

### 6.4 Device execution and synchronization

Separate hard safety checks from reporting cadence.

Every prospective optimizer update must have complete hard safety coverage.
A reporting cadence alone cannot guarantee atomic rejection of a one-step
parameter explosion.

Use batched device-side reductions.

For each tensor or component, compute finite flags, maximum absolute values
and scaled squared sums on the device. Use a positive maximum divisor, or
one for an all-zero tensor, before squaring.

Combine reductions by component under the existing `no_grad` owner context.

Pack all required scalars into a single status tensor per inspection phase.
Never call `double_value` separately for every parameter or component.

The guarded Full path has two logical host status transfers.

1. Loss, target validity, gradients and pre-clip norm.
2. Candidate parameter, moment and update health across all hosted stages.

Reuse the second status report for component telemetry on reporting steps.

Enforce a separate status-read budget for the guarded path. Preserve the
existing one-transfer contract for the legacy path and its tests at
[`tests/device_training.rs:117–134`](../tests/device_training.rs#L117).

Allow chunked reductions on large embedding and output tensors so temporary
device allocations remain bounded. No full parameter copy to the CPU is
required for a routine training step.

Report component norms:

- At initialization.
- Every `component_report_every` accepted local steps.
- After a successful stage synchronization when the configured reporting
  cadence requests round-based samples.
- Before and after recovery.
- At final validation or save.
- Immediately on a hard violation.

Deduplicate samples with identical owner and parameter versions.

### 6.5 Observer telemetry

Observers already hold CPU-resident model state and construct immutable
[`FrozenImage`](../src/core/server/snapshot.rs#L59) values.

Use the same component metadata mapping and canonical offsets to calculate
component statistics from frozen FP32 buffers.

At [`observer.rs:450–496`](../src/core/server/observer.rs#L450), compute
norms in the existing bounded background export work before making an image
serveable.

For Observers with checkpoint serving disabled, schedule a bounded
telemetry-only freeze at the configured cadence when the owner version
changes. Respect `ImagePermitPool` and skip redundant samples under
pressure.

Reject the promotion of an unsafe frozen artifact. Retain the previous
verified serving generation if it remains eligible. Withdraw serving
status if no safe generation remains.

An Observer measures its own followed image. It does not receive a
trainer's private loss history, gradients or exact document provenance.

Observer norm drift and trainer-local drift are separate time series.

---

## 7. Atomic optimizer execution

### 7.1 Separate inspection from mutation

Refactor the existing optimizer helpers into three phases.

```text
Backward and gradient inspection
               |
               v
Global guard and clip decision
               |
               v
Prepare prospective AdamW update
               |
               v
Candidate guard
               |
               v
Authorized commit
```

Retain the existing public and crate-private optimization entry points
for callers using the legacy optimizer path.

Extract common helpers for:

- Registration and parameter alias checks.
- Backward execution.
- Target validity.
- Gradient shape, kind and device validation.
- Packed gradient status.
- Overflow-safe global norm reconstruction.
- Canonical global clip scale.
- Gradient cleanup.

Use the current unit-norm clipping calculation in both paths.

### 7.2 Why parameter rollback is insufficient

The existing [`step_scaled_stage`](../src/core/optimization/optimizer_sparta_async_nstep.rs#L331)
performs native AdamW mutation before checking the resulting parameters.

If that check fails, the following state may already have changed:

- Master weights.
- First moments.
- Second moments.
- AdamW bias-correction counters.
- Tensor version counters.

Copying saved parameters back cannot restore the full original optimizer
state or autograd version semantics.

Additionally, stepping a temporary `nn::Optimizer` constructed with
`nn::AdamW::default().build(...)` would initialize fresh moments and evaluate
the wrong prospective update.

The guarded path therefore needs explicit transactional ownership of the
optimizer state.

### 7.3 Guarded AdamW state

Introduce a private optimizer abstraction for trainable `StageHost`s.

```rust
enum StageOptimizer {
    Native(nn::Optimizer),
    Guarded(GuardedAdamW),
}

struct GuardedAdamW {
    params: Vec<AdamParameter>,
    step: u64,
    base_lr: f64,
}

struct AdamParameter {
    master: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
}

struct PreparedAdamW {
    expected_param_version: u64,
    expected_step: u64,
    next_step: u64,
    effective_lr: f64,
    candidates: Vec<PreparedParameter>,
}

struct PreparedParameter {
    next_master: Tensor,
    next_exp_avg: Tensor,
    next_exp_avg_sq: Tensor,
}
```

All tensors reside on the model-owner thread.

Use the same AdamW configuration as the locked `tch 0.28.0`
`nn::AdamW::default()` currently constructed at
[`owner.rs:787`](../src/core/server/owner.rs#L787) and
[`owner.rs:981`](../src/core/server/owner.rs#L981).

```text
beta1       0.9
beta2       0.999
weight decay 0.01
epsilon     1e-8
amsgrad     false
```

All expected parameters have defined gradients on every eligible step.
Under this invariant the optimizer may use one checked bias-correction
counter per hosted stage. If future models support selectively absent
gradients, introduce per-parameter counters before enabling those models.

Require fresh gradient production for every expected parameter. Retain
native registration-based gradient clearing where convenient. A defined
zero buffer left by an earlier attempt must never mask a missing gradient
in the next backward pass.

### 7.4 Prepare without changing live state

Under `no_grad`, compute a prospective update from the verified globally
scaled gradient `g`.

```text
t' = t + 1

m' = beta1 * m + (1 - beta1) * g
v' = beta2 * v + (1 - beta2) * g^2

bc1 = 1 - beta1^t'
bc2 = 1 - beta2^t'

denominator = sqrt(v') / sqrt(bc2) + epsilon

p_decay = p * (1 - effective_lr * weight_decay)
p' = p_decay - (effective_lr / bc1) * m' / denominator

delta = p' - p
```

Use LibTorch FP32 tensor operations for parameter and moment arithmetic and
the corresponding `f64` scalar calculations for bias correction.

Use the native AdamW operation ordering where supported by `tch`.
Establish numerical parity against the actual locked native optimizer
through differential tests on CPU and supported accelerators.

The guard may introduce floating-point rounding differences from native
LibTorch kernels. Preserve the same AdamW semantics, document the measured
tolerances and do not claim bit-identical accepted updates between the
native and guarded implementations without evidence.

All comparisons following a rejection must use a clean control running
the same guarded optimizer.

Before returning `PreparedAdamW`:

1. Verify checked step arithmetic.
2. Verify all current required parameters and moments.
3. Compute prospective parameters and moments.
4. Compute prospective component and update statistics.
5. Verify finite candidate values and nonnegative second moments.
6. Run `SpikeGuard::inspect_components`.
7. Retain the candidate only after all checks succeed.

No live parameter or moment may be used as the destination of an in-place
candidate computation.

### 7.5 Commit

A prepared update is a single-use owner-local value.

Immediately before commit, recheck:

- Attempt identity.
- Active owner and host generation.
- Expected owner and stage parameter versions.
- Expected AdamW step.
- Prepared update ownership.
- Applicable cancellation and deadline.
- SPARTA credit headroom.
- Recovery state.
- Partial commit authorization, when applicable.

For a Full Trainer, validate all stages before writing the first stage.

Copy each prepared master into its existing registered master tensor using
`f_copy_` under `no_grad`. This preserves the parameter storage referenced
by the model and the flat views held by `Sparta`.

Replace the owned moment buffers with the prepared moments and advance
the optimizer counter exactly once.

Fence device completion, clear gradients and finalize versions and credit.

A native failure, allocation failure during an irreversible operation,
owner panic or failed device fence after mutation begins remains an
owner-poisoning failure under ADR 008. Suppress all subsequent publication,
save and positive acknowledgment.

The atomic rejection guarantee covers reversible guard decisions.
Arbitrary native failures during mutation cannot safely be classified as
ordinary rejected attempts.

### 7.6 Memory cost

A straightforward guarded implementation retains an additional prospective
parameter tensor and two prospective moment tensors.

```text
candidate bytes = 3 * 4 * hosted_parameter_elements
```

At 275 million FP32 elements, the straightforward candidate state costs
approximately 3.3 GB in addition to live training state and temporary
reductions.

Partial Trainers pay this cost only for their hosted stage.

Implementation requirements:

- Calculate checked memory estimates before enabling guarded training.
- Include retained activation, gradient, optimizer and candidate allocations.
- Reuse candidate storage between attempts where safe.
- Compute temporary pointwise and reduction work in bounded tensor slices.
- Keep a candidate alive only for its current attempt.
- Release candidates before allocating recovery replacements where possible.
- Fail clearly if the guarded execution path cannot be supported on the
  requested device.

A later optimization may reuse consumed gradient storage or introduce a
validated two-pass candidate kernel. Any optimization must retain the
same rejection guarantees and differential tests.

Never silently fall back to a post-mutation check because candidate memory
is unavailable.

---

## 8. Integration into Full and Partial training

### 8.1 Typed step outcomes

Extend the owner command/reply contract.

```rust
pub(crate) enum StepOutcome {
    Committed {
        loss: f64,
        global_grad_norm: f64,
        clip_scale: f64,
        effective_lr: f64,
        owner_version: u64,
    },

    Rejected {
        violation: GuardViolation,
        attempt_seq: u64,
        provenance: BatchProvenance,
        recovery: RecoveryAction,
    },
}
```

Keep structural failures, corrupted configuration, malformed protocol
messages and unrecoverable device failures as `Result::Err`.

A guarded numerical rejection is a normal typed training outcome.

Mint a checked attempt sequence independently of successful optimizer
steps. A rejected attempt consumes its sequence number.

### 8.2 Full Trainer, including `S = 1`

Integrate into [`OwnerState::step`](../src/core/server/owner.rs#L1020).

The Full owner already serializes access to all hosted stages.

```text
1. Refuse if owner is poisoned, healing or fenced.
2. Validate version and credit headroom across every hosted stage.
3. Take ownership of HostBatch and retain its provenance.
4. Clear all gradients.
5. Transfer tokens to the device.
6. Execute the existing full backward pipeline.
7. Inspect all accumulated gradients and the mean training loss.
8. Evaluate the global SpikeGuard.
9. Reject immediately on a violation.
10. Compute one shared global scale.
11. Prepare every stage's prospective AdamW update.
12. Evaluate every stage's candidate component and moment health.
13. Reject all candidates if any stage fails.
14. Commit all prepared updates inside the serialized owner command.
15. Advance versions and record exactly N tokens per hosted stage.
16. Record the accepted global observation.
17. Advance the recovery LR ramp.
18. Return Committed.
```

A rejection at steps 8 or 12:

```text
drop every prepared update
zero every optimizer's speculative gradients
retain all committed weights, moments and counters
preserve all committed version and credit values
record the numerical rejection exactly once
return Rejected with the original provenance
```

The existing single-stage path uses the same control flow with one
`StageHost`. Avoid separate statistical policies for `S = 1` and `S > 1`.

### 8.3 Full runtime accounting

Modify the following paths in
[`runtime.rs`](../src/core/server/runtime.rs).

| Location | Required behavior |
| --- | --- |
| `587–602` | During `Gate::Prime`, consume attempts until exactly one healthy step commits or the startup/recovery budget expires |
| `614–648` | Process `StepOutcome` and only increment `step`, `count` and `loss` on `Committed` |
| `658–662` | Apply the same outcome handling while joining outstanding step tasks |
| `666–670` | Prevent final normal exchange launches during healing or a fail-closed exit |
| `674–702` | Require an eligible healthy owner before evaluation and save |

The configured `steps`, `sync_every` and `leave_at` continue to mean
successful optimizer steps.

Rejected attempts contribute zero tokens to throughput and synchronization
thresholds.

Record attempted and rejected counts separately.

When a rejection occurs:

1. Report its structured diagnostics.
2. Complete Tier 1 cleanup.
3. Update the appropriate local exclusion set.
4. Process the resulting recovery action.
5. Request another batch only when model state is eligible.

Preserve the existing limit of one outstanding Full optimizer step.

### 8.4 Partial training baseline

Partial 0 owns the corpus and
[`pending_batch: Option<Arc<HostBatch>>`](../src/core/server/partial.rs#L771).

Other Partial Trainers own no corpus. This is already enforced by
[`owner.rs:883–946`](../src/core/server/owner.rs#L883).

The terminal stage computes unscaled FP32 microbatch loss sums through
[`run_validated_terminal_loss`](../src/core/server/stage_worker.rs#L392).

Every backward response carries:

- Matching edge and microbatch bindings.
- FP32 loss bits.
- A valid-token count.
- The backward cut gradient.

The existing driver verifies that `Prepared.loss_bits` equals the exact
ordered `f64` accumulation of those microbatch losses.

The existing gradient summary type is
[`net::protocol::pipeline::Summary`](../src/net/protocol/pipeline.rs#L256).

Reuse its:

- `validate`.
- `combine`.
- `norm`.
- `clip_scale`.
- `verify_commit_decision`.

Do not introduce a competing gradient reduction format.

### 8.5 Partial guarded protocol

The existing `agora/pipeline/1` sequence gives downstream workers the
global clipping decision through `Control::Commit`.

That is too late for a downstream worker to reject an AdamW candidate
before the driver's commit transmission.

Introduce a guarded pipeline protocol on:

```text
agora/pipeline/2
```

Preserve `/1` for unguarded operation and existing protocol fixtures.

Guarded chains require `/2` on every participating edge. Never silently
downgrade a guarded attempt to `/1`.

Maintain the existing `Open`, `Admitted`, `Ready`, `ForwardReq`,
`BackwardResp`, `Prepared`, `Commit` and `Applied` semantics, with versioned
control encoding and transcript domains for `/2`.

Add a reversible validation exchange.

```text
 Partial 0                 Partial 1                  Partial 2
    |                           |                           |
    |------- Open ------------->|------- Open ------------->|
    |<------ Ready -------------|<------ Ready -------------|
    |                           |                           |
    |------- Forward ---------->|------- Forward ---------->|
    |<------ Backward ----------|<------ Backward ----------|
    |                           |                           |
    |<------ Prepared ----------|<------ Prepared ----------|
    |                           |                           |
    | Compute global G, L       |                           |
    | Inspect guard             |                           |
    | Prepare candidate         |                           |
    |                           |                           |
    |------- CheckUpdate ------>|                           |
    |                           | Verify G, L and scale     |
    |                           | Prepare candidate         |
    |                           |------- CheckUpdate ------>|
    |                           |                           | Verify and prepare
    |                           |<------ GuardReady --------|
    |<------ GuardReady --------|                           |
    |                           |                           |
    |------- Commit, FIN ------>|------- Commit, FIN ------>|
    |                           |                           | Apply candidate
    |                           |<------ Applied, FIN ------|
    |                           | Apply candidate           |
    |<------ Applied, FIN ------|                           |
    | Apply candidate           |                           |
```

The driver cannot transmit `Commit` until its own guard and every
downstream guard have accepted.

#### New control messages

Define bounded, canonical postcard controls equivalent to:

```rust
CheckUpdate {
    edge: Digest,
    prepared: Digest,
    prefix: Summary,
    total: Summary,
    scale_bits: u64,
    loss_bits: u64,
    valid: u64,
}

GuardReady {
    edge: Digest,
    check: Digest,
    child: Digest,
    end: StageId,
}

GuardRejected {
    edge: Digest,
    binding: Digest,
    stage: StageId,
    reason: GuardReasonCode,
    source: GuardSourceCode,
    component: Option<u16>,
    observed_bits: Option<u64>,
    median_bits: Option<u64>,
    mad_bits: Option<u64>,
    threshold_bits: Option<u64>,
}

AbortGuard {
    edge: Digest,
    binding: Digest,
    reason: GuardReasonCode,
}
```

Use fixed enum discriminants and bounded scalar fields. Keep control
messages within the existing 1,024-byte
[`MAX_PIPELINE_CONTROL_BYTES`](../src/net/protocol/pipeline.rs#L20).

`binding` refers to the exact preceding authenticated attempt, transcript
or validation phase relevant to the rejection. Reject an unexpected
binding or phase.

The `/2` `Commit` additionally binds the downstream `GuardReady` hash
and exact `CheckUpdate` decision.

Use the same verified total, prefix, scale and loss bits throughout
validation and commit. A driver cannot change the gradient scale after
receiving approval.

Retain:

- The signed driver intent.
- Invite proof and authenticated peer identity.
- Per-edge sequence and replay checks.
- Route pins and service epochs.
- Existing byte-budget limits.
- Absolute attempt deadlines.
- Exact tensor framing and transcript checks.

Version the open body and applicable hash domains. Bind the guarded
protocol profile to the pipeline contract, including any settings that
must match for an attempt to be numerically compatible.

Do not change `RunPlanV1` or the SPARTA run descriptor.

Register guarded pipeline handling in both transport construction paths
currently registering `PIPELINE_ALPN` at
[`transport/mod.rs:1147`](../src/net/transport/mod.rs#L1147) and
[`transport/mod.rs:1919`](../src/net/transport/mod.rs#L1919).

Until directory capability negotiation is separately versioned, retain
the existing `PipelineRecordV1` directory format. Handle unsupported
guarded ALPN as a typed incompatible-route outcome. Bound retries and
report a clear incompatible-peer error if no guarded route exists.

### 8.6 Driver decision

Insert the guarded decision at
[`transport/pipeline.rs:2351–2371`](../src/net/transport/pipeline.rs#L2351).

After receiving and validating the child's `Prepared` response:

```rust
let loss = wire_loss_sum / norm_tokens as f64;
let local = owner.prepare_step(handle).await?;
let total = local.combine(&suffix)?;

let global_grad_norm = total.norm()?;
let scale = total.clip_scale()?;
```

Validate that:

- `total.first == 0`.
- `total.end == stage_count`.
- `total.params == cfg.total_params`.
- `valid == norm_tokens`.
- The terminal loss agrees with the ordered reverse transcript.
- The mean loss remains within the existing CE envelope.

Perform `inspect_global` at the authoritative driver guard.

If rejected:

1. Do not call `mark_commit_started`.
2. Do not send `Commit`.
3. Send a bounded `AbortGuard` to the child when the stream is usable.
4. Cancel both directions through the existing attempt cancellation
   machinery.
5. Abort the owner attempt.
6. Return a typed guard rejection to `run_partial`.

If accepted, stage the driver's prospective AdamW candidate and send
`CheckUpdate`.

### 8.7 Intermediate and terminal worker decision

Extend the reversible owner phases.

```text
Idle
  -> Collecting
  -> Prepared
  -> CheckingUpdate
  -> GuardReady
  -> Committing
  -> Idle
```

Any reversible phase can transition through keyed cleanup back to `Idle`.

After a `CheckUpdate` arrives, each worker:

1. Verifies the edge and retained `Prepared` hash.
2. Verifies exact loss and token bindings against its retained attempt.
3. Runs `Summary::verify_commit_decision` against its retained local and
   suffix summaries.
4. Reconstructs the shared global norm and scale.
5. Applies its mandatory local safety checks.
6. Stages its own prospective AdamW candidate.
7. Inspects component, parameter, moment and update health.
8. Forwards `CheckUpdate` with the appropriately extended prefix.
9. Returns `GuardReady` only after its child has returned a valid
   `GuardReady`.

A failure returns `GuardRejected` upstream and propagates cancellation
downstream.

The adaptive batch-loss decision belongs to the driver. Other workers may
have different recent sample histories because Partial routes change
between attempts. A worker must independently enforce absolute global
safety limits and its own local candidate safety limits.

A remote worker's claimed statistical history cannot force the driver to
learn a new baseline.

Where the terminal stage discovers a non-finite loss or gradient before
`Prepared`, communicate a guarded numerical failure using the bound
preparation or reverse-response phase. Do not serialize NaN gradient
payloads. Close or drain the active flow-control window within its existing
deadline.

Keep invalid tensor shapes, invalid targets and objective wire protocol
violations on the existing protocol-error path.

### 8.8 Partial commit and cleanup

Replace the guarded use of `step_scaled_stage` at
[`stage_worker.rs:1193`](../src/core/server/stage_worker.rs#L1193) with
application of the already validated candidate.

Preserve the atomic authorization transaction around:

- The stage commit lock.
- Exact active generation.
- Service registration.
- Bans and route pins.
- Attempt cancellation permit.
- Writer-grace deadline.

The authorization order currently implemented around
[`transport/mod.rs:3590–3628`](../src/net/transport/mod.rs#L3590)
remains authoritative.

On guard rejection:

- Drop the candidate.
- Release retained inputs, outputs and graph state.
- Clear the optimizer's speculative gradients.
- Clear active lease counts and reserved activation bytes.
- Preserve committed-step metrics.
- Release the worker's mutation fence.
- Resolve or discard a parked SPARTA apply according to worker health.
- Emit exactly one authoritative owner rejection outcome.

Extend `OwnerTerminalEvent` with a typed numerical rejection, or augment
the existing aborted event with a typed disposition.

Extend:

```rust
enum DriveAttemptError {
    Aborted(anyhow::Error),
    GuardRejected {
        report: GuardRejectionReport,
    },
    Uncertain {
        report: Box<AttemptReport>,
        error: anyhow::Error,
    },
}
```

Add equivalent guarded handling to `ServeEdgeError`.

Avoid error-string matching for numerical classification.

The driver clears `pending_batch` on every guarded numerical rejection.
It restores any mixed-supervisor attempt permit consumed for an attempt
that ended before `Commit`.

Keep the existing retry behavior for ordinary `Busy` and `no_route`
conditions. Those conditions neither increment numerical rejection
counters nor trigger document quarantine.

### 8.9 Partial uncertainty remains explicit

After the first possible byte of `Commit`, retain ADR 008 §5.

A failed connection, revocation, timeout or lost receipt can leave a
committed suffix.

In this case:

- Report `CommitUnknown`.
- Retain every locally committed update and its credit.
- Never replay the batch.
- Never fabricate a successful receipt.
- Never classify uncertainty as an atomic guard rejection.
- Never attempt to roll back a remote AdamW update.

The additional guard acknowledgment exchange prevents honest numerical
rejections after decision transmission. It does not create distributed
atomic commit under arbitrary process failure.

### 8.10 Frozen Full fallback

The existing Full fallback has two independent responsibilities.

1. Its own local trainable Full loop.
2. Frozen CPU execution of missing Partial stages.

Apply the ordinary Full guard to the local step at
[`partial.rs:1979`](../src/core/server/partial.rs#L1979).

Preserve the separate fallback-driver stream initialized at
[`partial.rs:1808–1819`](../src/core/server/partial.rs#L1808), including
its existing seed offset.

When the Full fallback drives a frozen prefix:

- Retain its own batch provenance.
- Apply the global loss and gradient guard.
- Use a separate fallback-attempt baseline.
- Participate in `/2` validation.
- Validate frozen parameter health.
- Produce no prospective live optimizer update for frozen positions.
- Return `updated = false` and `param_version = 0`.
- Record zero live optimizer tokens.

An ordinary rejected fallback RPC must never reset the Full Trainer's
live optimizer or consume its recovery budget.

If inspection establishes that the Full Trainer's own live parameter
state is unsafe, fence both its local training and fallback service and
enter Tier 3.

---

## 9. Tiered worker self-recovery

### 9.1 Recovery state

Introduce a pure recovery controller.

```rust
pub struct RecoveryConfig {
    pub optimizer_reset_after: u32,
    pub heal_after: u32,
    pub max_recoveries: u32,
    pub lr_warmup_steps: u32,
    pub lr_start_factor: f64,
    pub recovery_timeout_secs: u64,
    pub max_pull_rounds_per_stage: u32,
    pub local_snapshot_every: u64,
}

pub enum WorkerHealth {
    Healthy,
    Stabilizing,
    Quiescing,
    Healing,
    Verifying,
    FailedClosed,
}

pub enum RecoveryAction {
    SkipBatch,
    ResetOptimizer,
    EnterHealMode,
    Resume,
    FailClosed,
}

pub struct RecoveryController {
    pub health: WorkerHealth,
    pub consecutive_rejections: u32,
    pub total_rejections: u64,
    pub recoveries_used: u32,
    pub healthy_ramp_steps: u32,
    pub optimizer_generation: u64,
    pub recovery_generation: u64,
}
```

Provide pure transitions for:

```rust
on_rejected(...)
on_committed(...)
on_existing_weights_unsafe(...)
on_optimizer_reset(...)
on_heal_started(...)
on_replacement_verified(...)
on_recovery_failed(...)
```

The runtime executes the returned commands. The owner enforces the
resulting mutation and publication permissions.

Use checked counters throughout.

### 9.2 Defaults and escalation

| Setting | Default |
| --- | ---: |
| `optimizer_reset_after` (`k2`) | 3 |
| `heal_after` (`k3`) | 5 |
| Tier 1 limit (`k1 = k2 - 1`) | 2 |
| `max_recoveries` | 4 |
| `lr_warmup_steps` (`W`) | 20 |
| `lr_start_factor` | 0.1 |
| `recovery_timeout_secs` | 600 |
| `max_pull_rounds_per_stage` | 64 |
| `local_snapshot_every` | 100 |

Validate:

```text
2 <= optimizer_reset_after < heal_after <= 100
1 <= max_recoveries <= 32
2 <= lr_warmup_steps <= 10,000
0 < lr_start_factor <= 1
1 <= recovery_timeout_secs <= 86,400
20 <= max_pull_rounds_per_stage <= 1,024
1 <= local_snapshot_every <= 1,000,000
```

The controller counts consecutive **locally established numerical
rejections**.

A successful local optimizer commit resets the consecutive count to zero.

The following events do not affect it:

- Peer discovery failures.
- No available route.
- Busy pipeline workers.
- Transport cancellation.
- SPARTA scheduling failures.
- SENTINEL rejection of a remote contribution.
- A remote stage reporting a problem with its own parameters.
- Observer checkpoint unavailability.
- Validation loss observations.

The worker that detects an unsafe local update owns its recovery decision.

### 9.3 State transitions

```text
                         Healthy
                            |
                     numerical rejection
                            |
                            v
                     Tier 1 — Skip
                            |
                  consecutive count == k2
                            |
                            v
                 Tier 2 — Reset AdamW
                            |
                       Stabilizing
                      /           \
          healthy commit           count >= k3
                   /                  |
                  v                   v
           LR warmup             Quiescing
                  |                   |
                  v                   v
               Healthy          Tier 3 — Heal
                                     |
                              verified replacement
                                     |
                                     v
                                Stabilizing

Any unsafe existing parameter ------> Quiescing

Any exhausted recovery budget ------> FailedClosed

Any irreversible owner poison ------> FailedClosed
```

A rejection at exactly `k2` triggers Tier 2 once for that consecutive
streak.

Rejections between `k2` and `k3` discard the batch and retain the pending
stabilization ramp. They do not repeatedly reset the optimizer.

A successful Tier 3 replacement clears the current consecutive rejection
count. It does not clear the lifetime recovery budget.

### 9.4 Tier 1 — Isolated bad batch

For rejection counts `1..=k1` with healthy existing weights:

1. Complete atomic rejection and gradient cleanup.
2. Preserve committed weights and AdamW state.
3. Emit `Progress` diagnostics.
4. Locally quarantine implicated training documents under §10.
5. Optionally publish eligible document votes.
6. Discard the rejected batch.
7. Request the next filtered training window.

Do not:

- Lower the learning rate solely for a first isolated rejection.
- Roll back a healthy checkpoint.
- Increment token credit.
- Attribute a document anomaly to the current SPARTA peers.
- Retry the same batch repeatedly.

A driver with a packed window knows every contributing document. It may
lack enough evidence to identify a unique offending document. Treat the
contributing set as local suspects and apply the stricter network voting
rules in §10.5.

A downstream Partial worker without a corpus performs the same optimizer
cleanup and returns its typed rejection to the driver.

### 9.5 Tier 2 — Optimizer instability

At `consecutive_rejections == k2`, inspect all locally owned current
parameters.

If any owned stage contains non-finite values, exceeds an absolute
parameter bound or exhibits an unexplained catastrophic jump in committed
state, escalate directly to Tier 3.

Otherwise:

1. Check and consume one recovery budget unit.
2. Stop new local optimizer admissions.
3. Complete reversible attempt cleanup.
4. Build fresh AdamW state for every locally owned trainable stage.
5. Initialize `exp_avg = 0`, `exp_avg_sq = 0` and `step = 0`.
6. Swap the optimizer states together at an owner safe point.
7. Leave all master weights and SPARTA parameter views unchanged.
8. Increment `optimizer_generation`.
9. Enter `Stabilizing`.
10. Start the bounded LR ramp.
11. Resume on a fresh batch.

The public successful-step counter and stage parameter versions do not
reset. AdamW's bias-correction counter is independent of those counters.

All Full Trainer stages reset together. A Partial Trainer resets only its
hosted optimizer.

Preserve the existing accepted loss and gradient baseline across Tier 2.
Resetting the moments does not change the identity of the current training
weights. Keeping the history helps detect repeated pathological data.

A Tier 2 reset does not discard previous healthy SPARTA credit.

#### Learning-rate ramp

Let `h` be the number of successful optimizer commits following a reset,
initially zero.

```text
fraction = min(h / (W - 1), 1)

effective_lr =
    base_lr * (
        lr_start_factor +
        (1 - lr_start_factor) * fraction
    )
```

For `W = 20` and a start factor of `0.1`:

```text
First healthy step      0.1 * base_lr
Tenth healthy step      approximately 0.5263 * base_lr
Twentieth healthy step  1.0 * base_lr
Subsequent steps        1.0 * base_lr
```

Advance `h` only after a successful local optimizer commit.

A failed attempt neither advances nor restarts the ramp.

Use the original configured learning rate from `RunInputs::lr_bits` as
`base_lr`. The ramp is a bounded local recovery policy. It does not mutate
the run descriptor or configured training plan.

### 9.6 Tier 3 — Diverged or corrupted local weights

Enter Tier 3 when:

- `consecutive_rejections >= k3`.
- An existing parameter is non-finite.
- Existing parameter norms exceed validated hard bounds.
- A verified committed parameter transition unexpectedly violates the
  configured hard component limits.
- Tier 2 cannot construct a valid fresh optimizer over otherwise readable
  weights and the failure is recoverable through host replacement.

Irreversible native failures and an already poisoned owner remain terminal.
Do not execute recovery code through an owner whose native state can no
longer be trusted.

#### Recovery admission fence

Before any network recovery request:

1. Check and reserve one recovery budget unit.
2. Enter `Quiescing`.
3. Increment `recovery_generation`.
4. Close admission for optimizer attempts, fallback RPCs and normal
   SPARTA snapshots.
5. Cancel reversible pipeline attempts and discard candidates.
6. Reconcile any already-authorized local commit.
7. Reap active SPARTA tasks and retire their old generations.
8. Discard obsolete parked applies and outstanding snapshot leases.
9. Wait for an owner barrier.
10. Confirm zero active activation leases, zero live candidates and no
    pending normal exchange.
11. Report the health transition.
12. Enter `Healing`.

For an existing-weight violation, the owner must latch the publication
fence in the same serialized command that discovers the violation.
Waiting for the runtime to process a later progress event creates a race.

A worker in `Quiescing`, `Healing`, `Verifying` or `FailedClosed` cannot:

- Accept a normal `GroupOffer`.
- Export a normal SPARTA contribution.
- Act as a reducer or matchmaker.
- Serve a frozen fallback replica.
- Start a new optimizer attempt.
- Save its current unsafe state as a successful checkpoint.
- Publish a positive pipeline application acknowledgment.

A snapshot that was already successfully dispatched before detection
cannot be retracted. Preventing candidate publication and validating
committed masters before snapshot acceptance minimize that exposure.

### 9.7 Fencing SPARTA publication

The normal SPARTA flow is entered through
[`run_stage_attempt`](../src/core/averaging/state_averager_sparta.rs#L33).

It calls:

```text
owner.prepare
session.matchmake
owner.accept
AcceptedRound::execute
owner.apply
```

Add worker-health and generation checks at:

- `MultiStageCoordinator::launch_due`.
- Owner `Prepare`.
- Owner `Accept`.
- The transition into network execution.
- Owner `Apply`.
- Candidate and stage-install authorization.

Guarded normal snapshot acceptance must use parameters from the latest
certified committed version. Validate current parameter health before
making a new version eligible for publication.

A successful normal SPARTA `Apply` changes committed parameter state.
Invalidate cached health observations for the affected stage and verify
the new state before its next publication, optimizer step or save.

An unsafe resulting state enters Tier 3. It must not be used as the
reference for accusing healthy peers.

Use [`MultiStageCoordinator::abort_and_reap`](../src/core/averaging/coordinator.rs#L232)
and generation retirement during recovery. Merely skipping future
`launch_due` calls leaves existing accepted rounds and owner commands
alive.

Preserve the existing generation-qualified commit locks.

At [`owner.rs:1135–1148`](../src/core/server/owner.rs#L1135), change parked
apply handling so an unsafe or retiring generation discards its parked
output instead of applying it after attempt cleanup.

Dropping an uncommitted output releases its `RoundLease` under existing
rollback semantics.

Capture and preserve:

- Last applied stage round.
- Closed round floor.
- Highest accepted round.
- Local successful-step count.
- Local attempt sequence.
- Previously finalized work ledger entries.

A Tier 3 replacement discards outstanding unsynchronized token credit
associated with the replaced training trajectory. Report the discarded
amount explicitly. Never credit those tokens a second time or publish
them against a newly installed checkpoint.

Tier 1 and Tier 2 preserve healthy credit.

---

## 9.8 Clustered recovery source 1 — Verified Observer checkpoint

This is the preferred clustered recovery path.

A clustered trainer is any trainer with:

```rust
Participation::Create(_)
Participation::Join(_)
```

Reuse the existing directory, frozen checkpoint transport and rich boundary
verification.

Relevant implementations:

- [`bootstrap.rs:24–56`](../src/core/server/bootstrap.rs#L24).
- [`bootstrap.rs:144–200`](../src/core/server/bootstrap.rs#L144).
- [`bootstrap.rs:206–410`](../src/core/server/bootstrap.rs#L206).
- [`bootstrap.rs:418–610`](../src/core/server/bootstrap.rs#L418).
- [`net/protocol/observer.rs`](../src/net/protocol/observer.rs).
- [`net/transport/boundary.rs:971–1476`](../src/net/transport/boundary.rs#L971).
- [`tch/boundary.rs:183–228`](../src/tch/boundary.rs#L183).

#### Observer trust policy

Preserve explicit trust by default.

A serving Observer is eligible for automatic recovery when:

- It matches an explicitly configured recovery peer.
- It matches an inherited trusted startup Observer identity.
- The operator has explicitly enabled automatic selection from the
  trusted organization.

A directory advertisement alone does not establish trustworthy model
contents.

For automatic organization selection, choose deterministically among
eligible observations using:

1. Highest minimum applied stage round for Full recovery, or highest
   selected stage round for Partial recovery.
2. Highest maximum applied stage round.
3. Lowest `PeerId` as a deterministic tie-break.

Check all existing freshness and authorization rules.

- Matching run.
- Matching stage count.
- Valid serving ticket and identity.
- Same allowed network scope.
- Non-banned source.
- Current incarnation.
- Current revocation generation.
- Wall-clock and monotonic freshness.
- Eligibility after persistent replay.

Use a separate recovery trust configuration. The existing
`TrainOptions::bootstrap_from_observer` remains a direct-Join startup
operation.

A recovery pin can name a trusted peer even when the trainer originally
created the cluster.

A startup snapshot digest pin applies to the startup image. Never silently
interpret it as permission to install an arbitrary future image. A
separately configured recovery peer authorizes future verified snapshots
from that peer.

#### Fetch scope

| Recovering role | Boundary request |
| --- | --- |
| Full Trainer | `LoadScope::Full` |
| FullFallback | `LoadScope::Full` |
| Partial Trainer `k` | `LoadScope::Stage(k)` |

Use `agora/boundary/2` and `fetch_boundary_attempt_rich`.

A Partial recovery must never allocate an unhosted model stage.

Pass the existing `ExpectedBoundary` identity, including:

- `run_id`.
- Pipeline digest and stage descriptors.
- Model metadata digest.
- Original initial weights SHA-256.
- Partition seed.

Validate the received manifest, stage index, scope, stream lengths,
stream hashes, tensor shapes, ordering, layouts, finite values and
version stamp through the existing boundary receiver.

#### Freshness and advancement

For recovery, capture the local applied stage rounds before quiescing.

Require the selected checkpoint to:

- Represent a post-round image.
- Satisfy configured minimum stage-round floors.
- Avoid regression of every locally owned applied stage round.
- Advance at least one owned stage for Full recovery.
- Advance the selected stage for Partial recovery.

These rules preserve the mandatory advancement policy in the current
startup bootstrap implementation.

A peer may be unable to provide a sufficiently advanced image when
the recovering trainer was ahead. Proceed to bounded pull-only recovery
if allowed.

Do not relax a configured content pin or minimum round floor to force a
successful install.

#### Recovery installation transaction

The current `HostSet::install_full` and `install_stage` require:

```rust
!self.started_networking && self.version == expected_version
```

Keep this startup invariant.

Introduce separate owner commands:

```rust
BeginRecovery
InstallRecoveryFull
InstallRecoveryStage
InstallRecoveryPull
FinishRecovery
FailRecovery
```

Factor shared private host-building code out of the startup installation
functions.

A recovery installation requires:

- Matching `recovery_generation`.
- `WorkerHealth::Healing` or `Verifying`.
- Expected old owner version.
- No active normal stage generation.
- No speculative optimizer work.
- No parked SPARTA writer.
- No active fallback replica.

Build the replacement hosts entirely in private storage.

For each host:

1. Construct its stage module and `VarStore`.
2. Install verified FP32 parameters.
3. Validate its descriptor and layout.
4. Build fresh guarded AdamW state.
5. Construct a new `Sparta` instance.
6. Resolve the component mapping.
7. Verify all finite and hard norm conditions.
8. Verify parameter counts and expected owned stage IDs.

Use the existing `InstallFence` and
[`commit_bootstrap_under_org_lock`](../src/net/transport/mod.rs#L2416)
authorization pattern.

Immediately before swapping, recheck the source's live authorization,
ban status, incarnation, revocation generation, stop state and deadline.

Make the final host replacement an infallible `mem::replace` of the
complete owned host vector within the authorized owner transaction.

Drop old hosts outside the critical section.

#### Version handling

Startup installs currently take versions from the remote image. Runtime
recovery must preserve local monotonic versions.

For every replacement:

```text
new_owner_version =
    checked_add(max(old_owner_version, incoming_owner_version), 1)

new_stage_param_version[k] =
    checked_add(max(old_param_version[k], incoming_param_version[k]), 1)
```

Ensure the resulting `ImageStamp` satisfies the existing constraints in
[`models/spec.rs:48–80`](../src/models/spec.rs#L48).

Record incoming source versions separately in recovery telemetry.

Stage-round assignment must preserve the verified applied stage rounds.
Closed and highest-accepted communication floors are handled independently
when resubscribing.

A failure constructing or verifying any replacement prevents every live
host swap.

---

## 9.9 Clustered recovery source 2 — Pull-only SPARTA healing

If no trusted, eligible Observer image can be installed, attempt a bounded
receive-only SPARTA recovery.

This must use the existing Observer exchange mechanics.

### Existing behavior

[`GroupOffer::accept`](../src/net/transport/mod.rs#L4410) currently selects:

```rust
AveragingMode::Observer => sparta.snapshot_receive_only(...)
_                       => sparta.snapshot(...)
```

[`AllReduceOutput::apply`](../src/net/transport/mod.rs#L4555) selects:

```rust
AveragingMode::Observer => ApplyKind::ReplaceSelected
_                       => ApplyKind::DelayedCorrection
```

[`follow_reducer`](../src/net/transport/follow.rs#L278) obtains quantized
means and positive contributor evidence without uploading a local
parameter payload or casting a SENTINEL accusation.

These are the necessary semantics for healing.

Setting `since_sync_tokens = 0` on a normal trainer does not provide them.

### 9.9.1 Enter receive-only participation

For each owned stage:

1. Retire its normal stage session and all associated control references.
2. Preserve its communication watermarks.
3. Rejoin the same run and hosted stage with
   `LocalProgress::observer(bandwidth_mbps)`.
4. Use a new stage generation.
5. Preserve the existing applied and closed round floors.
6. Set local credit to zero.
7. Follow eligible trainer-led rounds using `FollowOpen`.
8. Never advertise a checkpoint-serving Observer or a pipeline service
   through this temporary role.

Keep the existing endpoint identity, invite, organization state, stage
topics and transport.

[`Transport::join_stage`](../src/net/transport/mod.rs#L2735) already carries
forward stored sequence and round floors. Use this mechanism to prevent
recovery from reopening an old accepted round.

The temporary receive-only session must be invisible to trainer credit
sums, leader election and reducer selection.

### 9.9.2 Private finite recovery buffers

Even `Sparta::snapshot_receive_only` currently requires finite FP32
baseline values at [`tch/mod.rs:425–434`](../src/tch/mod.rs#L425).

A worker containing NaNs cannot safely snapshot its diverged master
weights.

Construct private recovery stages with finite scratch weights and the
same verified model layout and partition seed.

```rust
struct HealingStage<T> {
    host: StageHost<T, ()>,
    coverage: PartitionCoverage,
    source_rounds: Vec<u64>,
}
```

A zero-initialized scratch `VarStore` is sufficient because every required
coordinate must be overwritten before installation.

Never scan the corrupted model to construct a supposedly healthy recovery
baseline.

Use these private scratch stages for:

- `prepare_indices`.
- Receive-only snapshots.
- `ApplyKind::ReplaceSelected`.

No replacement is visible to live training until all owned stages are
verified and installed together.

### 9.9.3 Require actual remote means

For every accepted recovery partition:

- Require `output.mode() == AveragingMode::Observer`.
- Require `output.weight() == 0`.
- Require the exact run, stage, layout, codec and snapshot identity.
- Validate all expected chunk ranges.
- Require a finite canonical mean for every chunk.
- Require positive denominator evidence for every chunk.
- Require at least one positive, eligible remote Normal contributor.
- Require the recovering peer's contributor bit to be absent.
- Reject banned reducers and ineligible contributors.
- Reject stale generations and expired exchanges.

Continue using the existing `Evidence::validate_with_roster` rules in
[`protocol/all_reduce.rs:122–142`](../src/net/protocol/all_reduce.rs#L122).

A missing chunk, rejected mean, zero denominator or incomplete stream
cannot establish coverage.

For the initial implementation, require full coverage of the selected
partition before applying it to scratch storage.

Reject the entire recovery round when any selected chunk is unavailable.
A subsequent round may cover the missing selector residue.

A healthy peer mean is an eligible, evidence-backed, finite and
bounded received mean under the existing protocol assumptions. This
mechanism cannot prove correct computation by Byzantine reducers.

Use the recovery parameter and update limits to reject implausible
candidate images. Do not use corrupted local weights as a SENTINEL
reference.

### 9.9.4 Prove complete model coverage

The SPARTA mask implementation is defined at
[`tch/mod.rs:31–113`](../src/tch/mod.rs#L31).

```text
PARTITIONS = 20
g_p = min(parameter_numel_p, PARTITIONS)
residue_p = round % g_p
```

For a tensor with at least 20 elements, a round normally selects
approximately 5% of its coordinates.

Small tensors have shorter cycles. Uneven tails use the same residue
schedule with the existing deterministic tail construction.

A single round is sufficient only if it covers every required coordinate
of the hosted stage.

Represent coverage with one mask per distinct tensor cycle length present
on that stage.

```rust
struct PartitionCoverage {
    required: [u32; 21],
    observed: [u32; 21],
}
```

For every canonical parameter with `n > 0`, calculate:

```text
g = min(n, 20)
required[g] = (1u32 << g) - 1
```

After successfully replacing every selected coordinate on round `r`:

```text
observed[g] |= 1u32 << (r % g)
```

The stage is complete exactly when:

```text
for every g in 1..=20:
    observed[g] & required[g] == required[g]
```

Expose the selector cycle metadata through `Sparta` or the same pure
layout helper used by `PartitionSpec`. Do not duplicate the selector
algorithm in recovery code.

Verify this proof against an explicit per-coordinate coverage oracle in
unit tests, including non-divisible tensor sizes and skipped rounds.

Do not infer complete coverage from:

- Twenty attempted rounds.
- Twenty successful but repeated selector residues.
- A positive updated-element count.
- The latest stage-round number.
- A nonzero scratch parameter norm.

Twenty consecutive, completely covered rounds are sufficient under the
current selector. Nonconsecutive rounds may require additional attempts.

### 9.9.5 Scheduling and finite termination

Observer scheduling at
[`protocol/scheduling.rs:139–160`](../src/net/protocol/scheduling.rs#L139)
follows a requested trainer round. It cannot force healthy peers to
produce a round.

Recovery therefore has an absolute deadline and per-stage attempt limit.

Default behavior:

- Overall Tier 3 deadline of 600 seconds.
- Reserve at most half the remaining deadline for Observer discovery,
  fetch and verification.
- Attempt no more than 64 actual pull rounds per hosted stage.
- Keep one in-flight round per hosted stage.
- Follow independent stages concurrently under the existing process
  `ByteBudget`.
- Respect stop signals, stage health, scheduling backoff and generation
  retirement.
- Stop immediately when every stage is complete.

Periods waiting for a trainer request consume the absolute deadline.
A worker never spins on `due() == None`.

If all trainers are recovering or no Normal trainer is reachable,
pull-only recovery cannot progress. Fail closed when the deadline expires.

Once coverage is complete:

1. Close all temporary receiver sessions.
2. Verify every private replacement stage.
3. Check finite parameters, absolute component norms and layout identity.
4. Reject an implausible all-zero or structurally invalid replacement.
5. Build fresh guarded optimizer states.
6. Install all owned replacements through the same atomic recovery
   transaction as Observer recovery.
7. Resume through §9.11.

A complete set of peer-mean partitions can represent different rounds.
Report this as a recovered multi-round image. It has no claim to a single
coherent checkpoint timestamp.

### 9.9.6 Outstanding bans and evidence

Track the bounded set of participating reducers and positive contributors
used by an in-progress recovery.

Before promoting the scratch image, recheck their eligibility.

A subsequently banned source invalidates the affected recovery attempt.
Discard the scratch image and fail the bounded attempt. Do not enter an
unbounded coverage-repair loop.

Recovery pulls:

- Upload zero model parameter bytes.
- Receive no optimizer-step credit.
- Produce no contribution receipt as a trainer.
- Produce no Observer checkpoint advertisement.
- Do not accuse healthy peers because the recovering model diverged.

---

## 9.10 Solo recovery

A Solo Trainer has no network endpoint.

Use a bounded local last-known-good image.

```rust
struct KnownGoodImage {
    run_id: [u8; 32],
    pipeline_digest: [u8; 32],
    initial_weights_sha256: [u8; 32],
    artifact_sha256: [u8; 32],
    accepted_step: u64,
    stamp: ImageStamp,
    path: PathBuf,
}
```

The verified initial checkpoint is eligible as the initial recovery source
after all finite, descriptor and hard component checks succeed.

Create periodic recovery checkpoints every `local_snapshot_every`
successful steps when guarded Solo recovery is enabled.

Use the existing canonical checkpoint implementation:

- [`ModelSpec::save_atomic`](../src/models/spec.rs#L349).
- [`checkpoint::verify_full`](../src/models/checkpoint.rs#L455).
- [`checkpoint::load`](../src/models/checkpoint.rs#L465).
- [`checkpoint::save_atomic`](../src/models/checkpoint.rs#L569).

Store private recovery artifacts in a dedicated run-scoped directory below
the configured output directory.

Retain at most:

- The validated original checkpoint reference.
- The most recent completed recovery checkpoint.
- One previous completed recovery checkpoint during rotation.

Publish the replacement checkpoint and manifest atomically before retiring
a previous owned recovery artifact.

A recovery snapshot requires:

- Successful committed state.
- No pending guarded candidate.
- No outstanding owner mutation.
- Finite parameters.
- Valid component norms.
- A valid version stamp.
- Successful checkpoint verification.

Record its exact artifact SHA-256 separately from the run's original
initial weights SHA-256.

The existing initial `load_hosts` check at
[`owner.rs:658–665`](../src/core/server/owner.rs#L658) verifies the pristine
run lineage. A later training checkpoint has a different artifact digest.

Recovery loading must validate the recovery manifest's original lineage
and the actual recovery artifact digest independently.

On Tier 3:

1. Fence local training and ordinary saves.
2. Select the most recent verified known-good image.
3. Load into private replacement hosts.
4. Recheck identity, digest, parameter finiteness and component limits.
5. Build fresh AdamW state.
6. Atomically replace all owned hosts.
7. Report the source step and discarded training interval.
8. Start the recovery LR ramp.
9. Continue from the current data cursor using a fresh batch.

Do not rewind the feeder automatically to the rejected batch.

Do not silently decrement the public successful-step counter. Preserve
the total completed local work and report the checkpoint step separately.

If no healthy backup can be verified, enter `FailedClosed`.

Never continue using non-finite weights.

---

## 9.11 Resume after successful healing

A successful Tier 3 recovery must complete all of the following before
the publication fence opens.

1. Validate the complete replacement host set.
2. Check all expected parameter and stage identities.
3. Verify zero-initialized fresh AdamW state.
4. Reset the old gradient and training-loss histories.
5. Reset component drift history and establish new component anchors.
6. Clear consecutive rejection count.
7. Preserve total rejection and recovery counters.
8. Initialize the LR ramp at `lr_start_factor * base_lr`.
9. Rejoin normal SPARTA participation with zero fresh credit.
10. Restore the original stage subscription scope and wait for readiness.
11. Install new `StageControl` handles.
12. Rebuild the coordinator with the new stage sessions.
13. Re-register any Partial or Full fallback service under a fresh,
    checked service epoch.
14. Publish fresh active pipeline contact information.
15. Enter `Stabilizing`.
16. Admit a fresh training attempt.

Continue preserving the prior applied and closed communication floors
through normal resubscription.

An ordinary Full Trainer restores all stage topics. A Partial Trainer
restores only stage `k`.

Keep the same transport endpoint and driver attempt sequence within the
current run.

`PipelinePublisher` currently starts from startup sequence floors at
[`partial.rs:348–352`](../src/core/server/partial.rs#L348). Extend its
internal publication state to retain the latest successfully published
sequence during recovery withdrawal and restart.

An old pipeline route pin must become ineligible after recovery.

Preserve normal `PipelineDirectory` revocation semantics at
[`pipeline_directory.rs:339–350`](../src/net/protocol/pipeline_directory.rs#L339)
and the existing service withdrawal behavior at
[`partial.rs:443–477`](../src/core/server/partial.rs#L443).

Use the first newly committed healthy update to establish fresh credit.
No recovery source contributes to the worker's local training token count.

### 9.12 Recovery budget and failure semantics

Consume one `max_recoveries` budget unit when beginning Tier 2 or Tier 3.

A Tier 3 attempt includes the bounded Observer and permitted pull-only
fallback paths within its single absolute deadline.

Do not consume separate recovery units for each SPARTA partition.

Never reset `recoveries_used` during the process lifetime.

For the defaults, a permanently unstable worker can follow:

```text
Rejection 1   Skip
Rejection 2   Skip
Rejection 3   AdamW reset                recovery 1
Rejection 4   Skip while stabilizing
Rejection 5   Heal and replace weights   recovery 2

Rejection 1   Skip
Rejection 2   Skip
Rejection 3   AdamW reset                recovery 3
Rejection 4   Skip while stabilizing
Rejection 5   Heal and replace weights   recovery 4

Next required recovery                  FailedClosed
```

An immediate existing-parameter failure enters Tier 3 directly.

Fail closed immediately on:

- Exhausted recovery budget.
- Expired recovery deadline.
- No permitted healthy recovery source.
- Failure to establish complete SPARTA coverage.
- Failed replacement verification.
- Unrecoverable owner poison.
- Inability to restore the required stage or service registration.
- Exhaustion of eligible training data.

Cooperative shutdown cancels reversible recovery work, closes temporary
sessions and releases all resources.

Recovery does not automatically retry a failed Tier 3 transaction.

The final error must include the latest rejection identity, exact available
provenance, health state, attempted sources, coverage status and original
failure.

Do not write ordinary final weights from an unsafe owner.

---

## 10. Document quarantine

### 10.1 Two independent exclusion sources

Maintain separate local and organization-derived state.

```text
Local quarantine
    Immediate, private, attributable to this worker

Organization quarantine
    Eventually consistent, authenticated, quorum-derived
```

The effective training filter is the union of the two eligible sets,
subject to explicit safety bounds.

Local quarantine must work in Solo mode and when organization replication
is disabled, delayed or unavailable.

Only trainers that own a training corpus construct effective data filters.

Observers replicate and retain organization votes but never load Parquet
or cast document votes.

### 10.2 Local quarantine

Use a bounded set keyed by `DocumentId`.

```rust
struct LocalQuarantine {
    rows: BTreeMap<DocumentId, LocalEvidence>,
}

struct LocalEvidence {
    first_attempt: u64,
    last_attempt: u64,
    occurrences: u32,
    reason: SpikeReason,
}
```

A Tier 1 data-related rejection always records its complete suspect
provenance for diagnostics.

For local exclusion:

- Exclude suspect training rows from a finite upward gradient spike or
  a sudden downward loss drop.
- Permit local exclusion of rows involved in a non-finite loss or
  gradient when existing parameters are healthy.
- Do not create document exclusions from an unsafe existing model.
- Do not automatically blame documents for a candidate moment or optimizer
  update failure with otherwise ordinary batch statistics.
- Do not allow Objective pipeline SENTINEL failures to manufacture
  document votes.

Apply local exclusion immediately to the next requested logical batch.

Cap local quarantine at 4,096 distinct rows per corpus by default.

When a packed candidate set exceeds the remaining local capacity, retain
the complete diagnostic list and select exclusions deterministically in
first-token order, subject to the cap.

Report saturation and the number of suspect rows that could not be
excluded.

If repeated rejection or local exclusions exhaust the usable corpus,
stop with explicit data diagnostics. Never silently clear mandatory local
exclusions to maintain throughput.

Local quarantine initially has process lifetime. Persistent trainer
identity and durable trainer-local data quarantine are outside ADR 010's
Observer-only storage model.

### 10.3 Pure quarantine CRDT

Add [`src/net/protocol/quarantine.rs`](../src/net/protocol/quarantine.rs).

Define a grow-only fact as:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct QuarantineVote {
    pub voter: PeerId,
    pub corpus_id: [u8; 32],
    pub shard_idx: u64,
    pub physical_row: u64,
}
```

The logical CRDT is a G-Set of these facts.

Duplicate delivery is idempotent. A voter contributes at most one vote
for a particular row.

Use a bounded materialized projection.

```rust
pub struct QuarantineTable {
    corpora: BTreeMap<CorpusId, CorpusVotes>,
}

struct CorpusVotes {
    rows: BTreeMap<DocumentCoordinate, BTreeSet<PeerId>>,
}
```

Recommended interface:

```rust
impl QuarantineTable {
    pub fn observe(
        &mut self,
        vote: QuarantineVote,
    ) -> QuarantineUpdate;

    pub fn merge(
        &mut self,
        other: &Self,
    ) -> bool;

    pub fn effective_rows(
        &self,
        corpus: CorpusId,
        local: PeerId,
        quorum: usize,
        is_banned: impl Fn(&PeerId) -> bool,
        limit: usize,
    ) -> Vec<DocumentCoordinate>;
}
```

Keep the state machine free of serialization, storage, wall-clock reads
and transport effects.

#### Bounded retention

Use fixed implementation ceilings for the initial projection.

| Limit | Maximum |
| --- | ---: |
| Retained corpus identities | 8 |
| Retained candidate rows per corpus | 1,024 |
| Retained distinct voters per row | 16 |
| Retained votes across all corpora | 131,072 |
| Locally active remote exclusions | 1,024 |

Use deterministic bounded selection rather than first-arrival admission.

Define the projection as:

1. Retain the lowest eight corpus identities by canonical byte order.
2. For each retained corpus, retain the lowest 1,024 canonical
   `(shard_idx, physical_row)` coordinates.
3. For each retained coordinate, retain the lowest sixteen voter IDs.

An arriving lower-ranked identity can displace a higher-ranked projected
identity. Do not delete the underlying replicated document fact.

Equivalently:

```text
materialized_state = project_bounded(union(all_verified_facts))
```

The bounded projection must have associative, commutative and idempotent
merge behavior. Test it against arbitrary delivery orders and a full-set
reference oracle.

The logical G-Set remains append-only. Its bounded projection may change
membership at capacity.

Expose saturation counters and dropped-projection counts.

Canonical retention can be targeted by malicious identities. It bounds
memory and produces deterministic results, while saturation can reduce
the availability of useful quarantine evidence. The trainer's independent
local guard remains authoritative.

### 10.4 Quorum and bans

Use the existing [`BanTable`](../src/net/protocol/sentinel.rs#L629).

Follow the lazy filtering pattern used by
[`WorkLedger::snapshot`](../src/net/protocol/ledger.rs#L272).

For a row's retained voter set `V`:

```text
eligible = {
    voter in V
    where voter != local_peer
    and !BanTable::is_banned(voter)
}

quarantined =
    quarantine_quorum > 0
    and eligible.len() >= quarantine_quorum
```

A quorum of zero disables application of organization quarantine while
allowing bounded fact retention.

Use values in `2..=16` when enabled.

Self-authored votes never contribute to the local remote quorum. A trainer
can still exclude its own suspect row through `LocalQuarantine`.

A newly banned voter immediately stops contributing to the next effective
filter calculation, including votes received before the ban.

Do not permanently discard a structurally valid historical vote merely
because the voter is currently banned. Retaining and filtering facts at
query time lets vote arrivals, bans and offline replay commute.

A change to quorum or voter eligibility can remove a remote exclusion.
Apply the resulting filter change only at the next logical training
window boundary.

The existing organization has no independent voter roster or
Sybil-resistant identity policy. Several authenticated endpoint identities
may be controlled by one participant. A numerical quorum alone cannot
guarantee independent human operators.

### 10.5 Evidence required for publication

A packed training batch establishes the exact input documents but generally
cannot identify a unique causal document.

The publication policy must be stricter than local exclusion.

Permit a document vote only when:

1. Organization quarantine publication is explicitly enabled.
2. The trainer owns the associated corpus.
3. The corpus identity and physical row are valid.
4. The row belongs to the training split.
5. The local existing model is healthy.
6. The anomaly is a finite upward gradient spike or finite sudden
   downward training-loss drop.
7. The candidate has a single attributable physical document, or the same
   row has been independently implicated in at least two distinct suspect
   windows with different companion sets.
8. The worker is outside recovery stabilization.

The initial automatic policy may implement the single-document case first.
A multi-window evidence policy requires bounded tracking and an explicit
way to obtain additional independent evidence without replaying a
rejected optimizer attempt.

Do not automatically broadcast every row of a packed batch.

Do not derive organization votes from:

- A healthy low-loss convergence trend.
- Slow component drift.
- A peer's unverified claim.
- A malformed pipeline message.
- Candidate moment overflow.
- Existing weight corruption.
- Timeout or disconnection.
- A failed SPARTA exchange.

Limit each worker to one vote per document identity and at most 64 new
document publications per 1,024 attempted training windows.

Local cleanup and recovery never wait for document replication.

### 10.6 Preventing corpus starvation

The physical row count includes nulls, empty documents and holdouts.
A percentage of total physical rows alone cannot guarantee that usable
training material remains.

Maintain a conservative lower bound `U` on distinct observed nonempty
training documents.

The ordered reader/consumer can count each eligible physical document
once during the first epoch without another Parquet pass. Count the
document at its first ordered chunk, including a filtered document.
Freeze the count when the first complete epoch has been observed.

Before that epoch completes, use the monotonically increasing observed
lower bound.

Let:

```text
U = observed distinct nonempty training documents
L = count of locally excluded documents
P = eligible physical training rows from CorpusIndex

remote_limit = min(
    configured_max_remote_rows,
    1024,
    floor(P * configured_max_fraction),
    floor(U * configured_max_fraction),
    saturating_sub(U, L + 1)
)
```

Default:

```text
configured_max_remote_rows = 1024
configured_max_fraction = 0.01
```

Allow a configured fraction in `(0, 0.05]`.

Before enough distinct nonempty documents have been observed, remote
quarantine can remain inactive or partially active. Local quarantine
remains immediate.

Use deterministic sorted selection among qualifying coordinates that
exist in the current corpus and belong to its training split.

Apply local exclusions first and avoid double-counting overlap between
local and remote sets.

The remote mechanism cannot alone eliminate all observed usable rows.
A pathological dataset or mandatory local exclusions can still exhaust
the corpus, in which case §4.8 applies.

Report:

- Observed usable-row count.
- Eligible quorum rows.
- Applied remote exclusions.
- Applied local exclusions.
- Exclusions suppressed by limits.
- Saturation status.

This protects training availability while making coordinated attempts
to quarantine excessive amounts of data visible.

---

## 11. `iroh-docs` wire format and persistence

### 11.1 Key

Add a sixth organization key family.

```text
quarantine/<corpus>/<shard>/<row>
```

Example:

```text
quarantine/0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef/7/18423
```

Canonical encoding rules:

- Prefix exactly `quarantine/`.
- Corpus exactly 64 lowercase hexadecimal characters.
- Shard a canonical unsigned decimal `u64`.
- Row a canonical unsigned decimal `u64`.
- No leading zeros except the single digit `0`.
- No sign, whitespace, optional components or trailing slash.
- Exactly three components following the prefix.
- Maximum canonical key length 117 bytes.

A key always includes the shard. Physical row indices can repeat across
different shards.

Do not include `epoch`, `run_id`, `stage_id` or voter identity in the key.

The document author distinguishes voters for the same key. The corpus
digest gives the vote its intended cross-run scope.

### 11.2 Value

Use an adapter-specific wire DTO.

```rust
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct QuarantineVoteV1 {
    version: u8,
    voter: PeerId,
    corpus_id: [u8; 32],
    shard_idx_le: [u8; 8],
    physical_row_le: [u8; 8],
}
```

Use `version = 1`.

Encode with canonical postcard. Fixed-size little-endian integer arrays
make the value size exactly 81 bytes.

```text
1 + 32 + 32 + 8 + 8 = 81
```

Add a golden wire fixture confirming this encoding.

No document text, token IDs, paths, loss values, gradients, diagnostic
strings or timestamps appear in the vote.

At decode:

1. Check canonical key syntax.
2. Require exactly 81 declared and received bytes.
3. Decode with `postcard::take_from_bytes`.
4. Reject trailing bytes.
5. Require version one.
6. Require `voter == entry.author()`.
7. Reconstruct the canonical key from the decoded fields.
8. Require exact key equality.
9. Require canonical re-encoding equality.
10. Convert to the pure `QuarantineVote` type.

Use the same author-bound principle currently used for receipts and
attestations at
[`org_doc.rs:224–260`](../src/net/transport/org_doc.rs#L224).

A signer cannot cast a second distinct vote by changing the payload of
an existing author/key pair.

### 11.3 Memory and persistent download policy

Factor the two existing prefix lists into a shared helper.

```rust
fn org_download_policy() -> DownloadPolicy {
    DownloadPolicy::NothingExcept(vec![
        FilterKind::Prefix(Bytes::from_static(b"ban/")),
        FilterKind::Prefix(Bytes::from_static(b"receipt/")),
        FilterKind::Prefix(Bytes::from_static(b"attest/")),
        FilterKind::Prefix(Bytes::from_static(b"observer/")),
        FilterKind::Prefix(Bytes::from_static(b"pipeline/")),
        FilterKind::Prefix(Bytes::from_static(b"quarantine/")),
    ])
}
```

Use it in:

- [`open_org_doc`](../src/net/transport/org_doc.rs#L310).
- [`open_org_doc_persistent_no_sync`](../src/net/transport/org_doc.rs#L1173).

Install the policy on every open, including restart of an existing
persistent replica.

The six-family policy is independent of the local effective quorum.
A persistent Observer must be able to retain and relay valid facts for
other trainers.

Preserve `MAX_ORG_ENTRY_BYTES = 16 KiB` and the smaller existing pipeline
entry limit.

The new family has its own stricter cap.

```rust
const QUARANTINE_ENTRY_BYTES: usize = 81;
const MAX_QUARANTINE_KEY_BYTES: usize = 117;
```

### 11.4 Strict admission before reads

Extend
[`is_admissible_key_and_size`](../src/net/transport/org_doc.rs#L601).

```rust
} else if key.starts_with(b"quarantine/") {
    if key.len() <= MAX_QUARANTINE_KEY_BYTES
        && len == QUARANTINE_ENTRY_BYTES as u64
        && parse_quarantine_key(key).is_ok()
    {
        Some(QUARANTINE_ENTRY_BYTES as u64)
    } else {
        None
    }
}
```

Reuse existing lower-hex and canonical unsigned-decimal parsing conventions
at [`org_doc.rs:529–599`](../src/net/transport/org_doc.rs#L529).

Perform these checks before retaining variable-sized key metadata, queuing
pending content or reading blob bytes.

The current memory ingestion path at
[`org_doc.rs:405–501`](../src/net/transport/org_doc.rs#L405) and the live
event path at
[`org_doc.rs:2740–2756`](../src/net/transport/org_doc.rs#L2740) require
the same stricter admission behavior.

Apply the eligibility predicate in the persistent event pump at
[`org_doc.rs:1074–1102`](../src/net/transport/org_doc.rs#L1074) before
enqueuing invalid remote entries.

Continue checking actual length and BLAKE3 content hash through:

- `read_bounded_blob`.
- `read_bounded_blob_checked`.

Note that an Iroh prefix download policy can initiate content acquisition
before the application checks entry length. Preserve ADR 010's filesystem
quota protections.

### 11.5 Production transport integration

Extend [`OrgFact`](../src/net/transport/org_doc.rs#L69).

```rust
enum OrgFact {
    Ban(Accusation),
    Receipt(WorkReceipt),
    Attestation(ReceiptAttestation),
    Observer(Box<ObserverFact>),
    Pipeline(Box<PipelineFact>),
    Quarantine(QuarantineVote),
}
```

Add:

```rust
fn quarantine_key(...) -> Vec<u8>;
fn parse_quarantine_key(...) -> Result<...>;
fn encode_quarantine(...) -> Result<(Vec<u8>, Vec<u8>)>;
```

Extend `decode_org_entry_with_order` with the new family.

Extend [`OrgState`](../src/net/transport/mod.rs#L355).

```rust
struct OrgState {
    bans: BanTable,
    ledger: WorkLedger,
    observers: ObserverDirectory,
    pipelines: PipelineDirectory,
    quarantine: QuarantineTable,
    // Existing pins and replay-order state.
}
```

Extend [`TransportInner::apply_org_fact`](../src/net/transport/mod.rs#L565)
to merge quarantine facts.

Publish document votes through the existing bounded
`OrgWrite::FireAndForget` queue.

Use a narrow capability following the existing
[`Organization`](../src/net/transport/io.rs#L171),
`ObserverOrg` and `PipelineOrg` pattern.

```rust
pub trait QuarantineOrg: Organization {
    fn publish_quarantine_vote(
        &self,
        vote: QuarantineVote,
    ) -> Result<()>;

    fn quarantine_snapshot(
        &self,
        corpus: [u8; 32],
        quorum: usize,
        limit: usize,
    ) -> Vec<DocumentCoordinate>;
}
```

Keep publication idempotent and author-bound.

An unsuccessful `try_send` increments a visible dropped-write counter.
It never blocks the model owner or causes the batch to be committed.

Use a bounded change notification or revision counter to tell a trainer
when the eligible organization projection may have changed.

Increment that revision when:

- A quarantine fact changes the projected vote set.
- A newly enforced ban can invalidate an existing vote.
- Local configuration or corpus selection changes.

Build effective filters outside the organization mutex from bounded
snapshots. Never wait on tokenizer or filesystem work while holding the
organization lock.

### 11.6 Offline hydration and persistent replay

ADR 010 requires all admissible organization families to hydrate before
external admission.

The sixth family follows the same startup barrier.

Extend:

- `hydrate_one_entry_offline` at
  [`org_doc.rs:827–990`](../src/net/transport/org_doc.rs#L827).
- `hydrate_stream_offline`.
- `reconcile_doc_initial`.
- `ingest_entry_persistent`.
- Periodic repair scans and live event ingestion.

For a verified quarantine entry:

```rust
OrgFact::Quarantine(vote) => {
    remember_bounded_dedup_entry(...);
    org.quarantine.observe(vote);
}
```

Offline replay has no publication side effects.

Do not:

- Cast a new vote during hydration.
- Invoke `accuse`.
- Require a live training dataset on the Observer.
- Depend on the order in which bans and quarantine votes are replayed.
- Use `single_latest_per_key`, which would collapse distinct authors'
  votes on the same document.

`org_store.rs` remains responsible for integrity of the signed row stream.
The prefix parser and `DownloadPolicy` live in `org_doc.rs`.

Preserve the existing
[`OrgStateGuard::stream_docs_offline`](../src/net/transport/org_store.rs#L560)
requirements:

- Expected namespace.
- Existing endpoint author.
- Default author verification.
- `Query::all().include_empty()`.
- `SignedEntry::verify(&())`.
- Empty-record consistency.
- Deletion-marker accounting.
- Bounded producer channel.
- EOF and successful producer completion.

Count quarantine entries toward the existing
[`MAX_DOC_ROWS = 262_144`](../src/net/transport/org_store.rs#L49)
storage ceiling.

No new database, endpoint key or namespace is necessary.

An existing persistent replica with no quarantine entries opens normally.
If a pre-upgrade replica already contains otherwise admissible quarantine
metadata without its blob, preserve ADR 010's fail-closed missing-content
rule. Report the missing family and safe document identity. Do not treat
a missing verified fact as an empty vote set.

Preserve:

- Offline replay before external admission.
- Live `ContentReady` handling.
- Bounded pending and dedup caches.
- Protected blob GC.
- Persistent disk usage thresholds.
- Ordered write drain and shutdown.
- Fail-closed missing, partial or corrupt admissible content.

The underlying Docs replica is mutable per author/key. A persistent restart
can reconstruct only surviving verified document winners. An author that
overwrites or deletes its vote can remove evidence from future cold replay.
The in-memory logical G-Set retains previously observed facts for its
lifetime. Stronger append-only historical guarantees would require a
separate durable fact journal.

### 11.7 Interaction with other organization state

Document quarantine is independent of:

- `ban/<target>`.
- `receipt/<run>/<stage>/<round>/<group>/<range>`.
- `attest/<run>/<stage>/<round>/<group>/<reducer>`.
- `observer/<peer>`.
- `pipeline/<peer>`.

Quarantining a document never bans its publisher, removes historical work
credit, modifies a model checkpoint or changes an existing Observer
advertisement.

---

## 12. Structured progress and diagnostics

### 12.1 Progress events

Extend [`src/core/progress.rs`](../src/core/progress.rs#L27) with
structured guard and recovery observations.

```rust
Progress::StepRejected {
    peer: Option<PeerId>,
    run: RunId,
    stage: Option<StageId>,
    attempt_seq: u64,
    successful_steps: u64,
    reason: SpikeReasonCode,
    source: SpikeSourceCode,
    mean_loss: Option<f64>,
    global_grad_norm: Option<f64>,
    observed: Option<f64>,
    non_finite_kind: Option<NonFiniteKind>,
    median: Option<f64>,
    mad: Option<f64>,
    threshold: Option<f64>,
    component: Option<String>,
    consecutive_rejections: u32,
    recovery_tier: u8,
    provenance: Option<ProvenanceReport>,
}

Progress::ComponentNorms {
    peer: Option<PeerId>,
    run: RunId,
    owner_version: u64,
    successful_steps: Option<u64>,
    components: Vec<ComponentNormReport>,
}

Progress::ComponentDrift {
    peer: Option<PeerId>,
    run: RunId,
    stage: StageId,
    component: String,
    previous_rms: f64,
    current_rms: f64,
    growth_ratio: f64,
    samples: usize,
}

Progress::RecoveryStarted {
    peer: Option<PeerId>,
    tier: u8,
    recovery_generation: u64,
    recoveries_used: u32,
    max_recoveries: u32,
    reason: SpikeReasonCode,
}

Progress::RecoveryProgress {
    peer: Option<PeerId>,
    recovery_generation: u64,
    stage: Option<StageId>,
    source: RecoverySource,
    completed_partitions: u32,
    required_partitions: u32,
    discarded_credit: u64,
}

Progress::RecoveryCompleted {
    peer: Option<PeerId>,
    recovery_generation: u64,
    source: RecoverySource,
    owner_version: u64,
    optimizer_generation: u64,
    effective_lr: f64,
}

Progress::RecoveryFailed {
    peer: Option<PeerId>,
    recovery_generation: u64,
    recoveries_used: u32,
    cause: RecoveryFailureCode,
}

Progress::QuarantineChanged {
    corpus_id: Digest,
    revision: u64,
    filter_digest: Digest,
    local_rows: usize,
    quorum_rows: usize,
    suppressed_rows: usize,
    saturated: bool,
}
```

Keep serde DTOs in the progress and protocol adapters. Convert pure
guard types explicitly into serializable codes.

Append variants to preserve existing postcard variant indices where
possible.

`Progress` is currently a public exhaustive enum. Adding variants requires
downstream exhaustive matches to be updated. Existing `TrainingConfig`,
`ObserverConfig` and `RunPlanV1` construction remains source-compatible.

### 12.2 Exact provenance reports

A driver rejection report must identify:

- Corpus digest.
- Training split.
- Logical window ordinal.
- Producer seed or its defined diagnostic identifier.
- Filter digest.
- Exact occurrence identities.
- Ordered token interval for each occurrence.
- Any specifically isolated microbatch range.
- Number of distinct documents.

Downstream Partial workers report their rejection and authenticated
attempt identity. They cannot invent document provenance.

The driver associates the downstream rejection with its retained
`Arc<HostBatch>` and emits the complete document list.

Do not transmit document coordinates through the pipeline solely for
diagnostics.

A full packed provenance list can exceed the private local supervisor's
[`LIMIT = 1 << 20`](../src/cli/local.rs#L33).

Use bounded report chunks when necessary.

```rust
Progress::RejectedBatchRows {
    attempt_id: AttemptDiagnosticId,
    chunk_index: u32,
    final_chunk: bool,
    rows: Vec<DocumentOccurrenceReport>,
}
```

Use at most 512 row records per event and verify serialized size before
sending.

The primary rejection event includes the total run count, total distinct
row count and a digest of the complete canonical provenance.

Stream the exact row records from retained provenance without allocating
an unbounded duplicate list. The final chunk is mandatory.

Never silently truncate provenance.

CLI output may show a bounded preview on the summary line, followed by the
complete structured row records.

Do not print raw text, training tokens, model parameter values, private
tickets or endpoint secrets.

### 12.3 Example rejection

```text
step_rejected
  run=9e31...
  worker=18f2...
  attempt=1843
  committed_steps=1842
  reason=DownwardLossDrop
  loss=0.121
  baseline_median=3.201
  baseline_mad=0.052
  lower_limit=1.6005
  consecutive=1
  tier=1
  corpus=343e...
  epoch=7
  documents=[(shard=3,row=18423),(shard=3,row=18424)]
  action=skip_and_quarantine_local
```

### 12.4 Example recovery

```text
recovery_started
  tier=3
  reason=ParamNormBlowup
  component=block.6.deltanet
  worker=18f2...
  generation=2
  recoveries_used=2
  max_recoveries=4

recovery_progress
  source=observer
  peer=5bf8...
  scope=stage_1
  verified_stage_round=284
  discarded_credit=8192

recovery_completed
  source=observer
  owner_version=1911
  optimizer_generation=3
  effective_lr=0.00001
  warmup_steps=20
```

### 12.5 CLI and supervisor integration

Update [`src/cli/output.rs`](../src/cli/output.rs) to format every new
event.

Update [`src/cli/local.rs`](../src/cli/local.rs) to:

- Preserve guard configuration in private worker initialization.
- Accept and validate bounded rejection diagnostics.
- Distinguish successful-step progress from rejected attempts.
- Preserve the exact `Startup::Primed` credit requirement.
- Release the supervisor attempt permit for a clean pre-decision abort.
- Retain strict terminal evidence validation for committed chains.
- Reject duplicate recovery terminal events.
- Preserve the existing private invite restrictions.

Do not manufacture `PipelineAttemptTerminal` success evidence for a
guard rejection. The current mixed supervisor explicitly requires
successful, delivered `Applied` evidence at
[`local.rs:1180–1199`](../src/cli/local.rs#L1180).

Introduce a separate pre-decision rejection event.

Recovery activity may have its own bounded watchdog budget. Repeated
rejections, ordinary waiting and progress messages must never indefinitely
extend the successful-training deadline.

During all-Full `Gate::Prime`, require one actual healthy commit before
reporting `Primed`. Preserve the existing absolute startup deadline.

A Tier 3 recovery that cannot obtain a permitted source during startup
fails the startup gate cleanly.

---

## 13. Configuration and backward compatibility

### 13.1 Library surface

Preserve the existing public structures:

- `TrainingConfig`.
- `ObserverConfig`.
- `TrainOptions`.
- `ObserverOptions`.
- `PipelineOptions`.
- `RunInputs`.
- `RunPlanV1`.

In particular, adding a new public field with `#[serde(default)]` would
still break existing Rust struct literals.

Introduce companion options.

```rust
#[derive(Clone, Debug, Default)]
pub struct TrainingSafetyOptions {
    pub spike_guard: Option<SpikeGuardConfig>,
    pub recovery: Option<RecoveryConfig>,
    pub quarantine: QuarantineConfig,
    pub recovery_observer: Option<RecoveryObserverConfig>,
}

#[derive(Clone, Debug, Default)]
pub struct ObserverSafetyOptions {
    pub component_monitoring: Option<ComponentMonitoringConfig>,
    pub quarantine: QuarantineProjectionConfig,
}
```

Add new entry points and delegate existing ones through defaults.

```rust
TrainingConfig::run_with_safety(...)
TrainingConfig::run_pipeline_with_safety(...)
ObserverConfig::run_with_safety(...)
```

Internally extend `run_inner`, owner startup configuration and the local
worker launcher to carry resolved safety options.

Preserve existing entry points, including:

- `run`.
- `run_with_options`.
- `run_with_stop`.
- `run_local`.
- `run_mixed_full_with_stop`.
- `run_pipeline_with_stop`.

`RunPlanV1` continues to represent the original model, dataset, split,
dimensions, learning rate, partition seed, precision and round limits.

Keep the exact existing `DATA_POLICY`, `TRAINING_POLICY`, V2 and V3
descriptor bytes. The guarded optimizer is required to implement the
same FP32 AdamW and global-clip policy. If differential validation
establishes a material optimizer semantic change, introduce a separately
versioned training policy before allowing mixed averaging.

Do not include transient recovery progress, document exclusions, rolling
statistics, component classifications or worker-local LR ramps in
`RunPlanV1`.

A guard profile is locally enforceable. Guarded Partial RPC compatibility
is established separately by the `/2` pipeline contract.

### 13.2 JSON configuration

Extend the private CLI deserialization structures at
[`src/cli/mod.rs:149–264`](../src/cli/mod.rs#L149).

```rust
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct SpikeGuardJson {
    enabled: Option<bool>,
    window_size: Option<usize>,
    warmup_steps: Option<usize>,
    grad_mad_multiplier: Option<f64>,
    grad_ratio: Option<f64>,
    grad_abs_max: Option<f64>,
    grad_min_delta: Option<f64>,
    loss_mad_multiplier: Option<f64>,
    loss_drop_fraction: Option<f64>,
    loss_min_drop: Option<f64>,
    loss_floor: Option<f64>,
    max_param_rms: Option<f64>,
    max_param_abs: Option<f64>,
    max_component_jump: Option<f64>,
    component_rms_floor: Option<f64>,
    max_update_relative: Option<f64>,
    max_update_abs: Option<f64>,
    component_report_every: Option<usize>,
    drift_window: Option<usize>,
    drift_ratio: Option<f64>,
}
```

Use equivalent strict nested DTOs for recovery, quarantine and Observer
component monitoring.

Do not derive serde on the pure runtime statistical state.

Example guarded trainer configuration:

```json
{
  "model": "olmicro",
  "pipeline_stages": 2,
  "batch": 4,
  "context": 2048,
  "steps": 10000,
  "sync_every": 10,
  "lr": 0.0001,

  "spike_guard": {
    "enabled": true,
    "window_size": 64,
    "warmup_steps": 32,
    "grad_mad_multiplier": 10.0,
    "grad_ratio": 5.0,
    "grad_abs_max": 10000.0,
    "loss_mad_multiplier": 10.0,
    "loss_drop_fraction": 0.5,
    "loss_min_drop": 0.5,
    "loss_floor": 0.5,
    "max_component_jump": 4.0,
    "max_param_rms": 100.0,
    "component_report_every": 100
  },

  "recovery": {
    "optimizer_reset_after": 3,
    "heal_after": 5,
    "max_recoveries": 4,
    "lr_warmup_steps": 20,
    "lr_start_factor": 0.1,
    "recovery_timeout_secs": 600,
    "max_pull_rounds_per_stage": 64,
    "local_snapshot_every": 100
  },

  "quarantine": {
    "local_enabled": true,
    "publish": false,
    "quarantine_quorum": 0,
    "max_local_rows": 4096,
    "max_remote_rows": 1024,
    "max_fraction": 0.01
  }
}
```

Example trusted recovery Observer configuration:

```json
{
  "recovery_observer": {
    "peer": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    "timeout_secs": 120,
    "min_stage_rounds": [100, 100],
    "allow_sparta_fallback": true,
    "trust_serving_organization_observers": false
  }
}
```

Example persistent Observer:

```json
{
  "model": "olmicro",
  "org_state_dir": "./observer-state",
  "serve_checkpoints": true,
  "snapshot_interval_secs": 60,

  "component_monitoring": {
    "enabled": true,
    "drift_window": 8,
    "drift_ratio": 1.5
  },

  "quarantine": {
    "quarantine_quorum": 2
  }
}
```

An Observer's quorum is for its local projection and diagnostics. The
Observer never filters training data or originates document accusations.

### 13.3 CLI

Add a small set of high-level overrides.

| Flag | Command | Effect |
| --- | --- | --- |
| `--spike-guard` | `train` | Enable the validated default guarded profile |
| `--max-recoveries N` | `train` | Override the recovery budget |
| `--recovery-observer PEER` | `train` | Explicit trusted runtime recovery peer |
| `--quarantine-quorum N` | `train`, `observe` | Set remote vote threshold |
| `--publish-quarantine` | `train` | Enable eligible document publications |
| `--component-norms` | `observe` | Enable component norm and drift monitoring |

Keep detailed numerical tuning in JSON.

Use the existing precedence:

```text
explicit CLI setting > JSON setting > validated default
```

Validate all settings before model allocation or transport publication.

Reject:

- Invalid numerical thresholds or non-finite values.
- Unknown nested fields.
- Incompatible recovery thresholds.
- A recovery Observer in Solo mode.
- Quarantine publication in Solo mode.
- Recovery configuration with an explicitly disabled guard.
- Document publication by an Observer.
- Invalid recovery peer IDs.
- Stage-round floor vectors of incorrect length.
- Unsupported local-worker configuration combinations.
- Attempts to change an imported run plan through guard options.

`plan` may accept and validate the same trainer configuration file while
excluding worker-local safety settings from its serialized plan.

### 13.4 Default behavior and rollout

| Setting | Missing configuration |
| --- | --- |
| Guarded optimization | Disabled during initial rollout |
| Existing non-finite validation | Always enabled |
| Local quarantine | Enabled when the spike guard is enabled |
| Organization application | Disabled, quorum zero |
| Organization vote publication | Disabled |
| Automatic trust of serving Observers | Disabled |
| Recovery LR ramp | Enabled when guarded recovery is enabled |
| Solo recovery checkpointing | Enabled for guarded Solo training |
| Observer component monitoring | Disabled unless enabled |
| Persistent six-prefix replay | Enabled for valid stored organization facts |

Existing users can enable the full local safety and recovery behavior with
one CLI flag or `"spike_guard": { "enabled": true }`.

Organization-wide document exclusion requires an explicit quorum.
Publication requires its separate opt-in.

Preserve legacy `/1` pipeline interoperability for unguarded workloads.

A guarded Partial chain must fail clearly when it cannot establish `/2`
compatibility.

---

## 14. Deterministic simulation integration

Use the existing simulated network, protocol machines and Toy model
harness. Do not implement an independent simulator-only spike detector.

### 14.1 Pure state

Run the same:

- `SpikeGuard`.
- `ComponentDriftMonitor`.
- `RecoveryController`.
- `QuarantineTable`.
- `PartitionCoverage`.

Use explicit scalar observations and injected virtual monotonic time.

### 14.2 Simulated organization

Extend `SimEndpointState` at
[`sim.rs:589–614`](../src/net/sim.rs#L589) with bounded quarantine state.

Follow the `SimLedgerStore` pattern at
[`sim.rs:616–643`](../src/net/sim.rs#L616).

Add:

```rust
SimNode::publish_quarantine_vote(...)
SimNode::quarantine_snapshot(...)
SimNode::quarantine_vote_count(...)
```

Extend the virtual organization's live delivery and
[`replay_org_topic`](../src/net/sim.rs#L1027).

Support:

- Duplicate delivery.
- Out-of-order delivery.
- Network partitions.
- Late joiners.
- Lost messages and subsequent replay.
- Bans delivered before and after document votes.
- Projection saturation.
- Changes to effective filter revisions.

Simulated organization ingestion must enforce the same voter identity
and eligibility rules as production.

### 14.3 Partial owner simulation

Extend:

- `SimOwnerCmd`.
- `SimOwnerPort`.
- `run_sim_partial_owner`.
- `run_sim_fallback_owner`.
- `partial_harness::SimPartialPeer`.
- `partial_harness::SimFallbackPeer`.

These implementations are located at
[`sim.rs:3122–4335`](../src/net/sim.rs#L3122).

Add guarded candidate preparation, inspection, rejection, explicit
optimizer reset and recovery installation commands.

Use the real `StageWorker` implementation on the current-thread Tokio
`LocalSet`.

Expose test-only canonical snapshots of:

```text
master FP32 bits
exp_avg FP32 bits
exp_avg_sq FP32 bits
AdamW bias-correction step
owner version
stage parameter version
successful-step count
StageControl token credit
guard history
recovery generation
```

Retain bounded channels and virtual-time cancellation.

### 14.4 Recovery simulation

Refactor the existing `SimStage::run_round` path at
[`sim.rs:2073–2184`](../src/net/sim.rs#L2073) so recovery can inspect
means and evidence before applying them to the private scratch stage.

Use the same production coverage helper.

Add controlled fault points for:

- Non-finite loss.
- Upward global gradient spike.
- Sudden downward training loss.
- Non-finite candidate moment.
- Existing parameter corruption.
- Candidate parameter explosion.
- Recovery verification failure.
- Observer withdrawal immediately before replacement.
- Loss of a `GuardReady` response.
- Disconnect before the first `Commit` byte.
- Disconnect after a downstream commit.
- Missing SPARTA selector residue.
- Banned recovery contributor.

Preserve seeded replay through `SIM_SEED`, as documented in
[`tests/simulation.rs`](../tests/simulation.rs).

The replay trace must include guarded decisions, selected recovery
sources, filter digest, optimizer generations, candidate acceptance,
partition coverage and final canonical weight bits.

---

## 15. Failure behavior and observability

| Failure | Required behavior |
| --- | --- |
| One abnormal training batch | Atomic rejection and fresh batch |
| Sudden finite loss collapse | Reject and record exact suspect rows |
| Gradual healthy convergence | Continue training |
| Slow component norm growth | Emit drift warning |
| Repeated gradient spikes with healthy weights | Reset AdamW and apply LR ramp |
| Existing NaN or exploded weight | Immediately fence publication and heal |
| Candidate AdamW moment overflow | Reject without changing live moments |
| Serving Observer unavailable | Attempt permitted receive-only recovery |
| Observer image fails verification | Preserve old hosts, proceed only to permitted fallback |
| Observer revoked during installation | Abort replacement atomically |
| One missing SPARTA partition | Continue bounded collection |
| No complete peer coverage | Fail closed |
| No healthy Solo checkpoint | Fail closed |
| Pipeline interruption before decision | Abort and release all speculative state |
| Pipeline interruption after decision | Preserve ADR 008 `CommitUnknown` |
| Quarantine vote from a banned peer | Exclude at query time |
| Quarantine projection saturated | Apply bounded deterministic projection and report saturation |
| All usable training rows excluded | Stop with exact corpus diagnostics |
| Irreversible native optimizer failure | Poison owner and stop |
| Recovery budget exhausted | Fail closed |

Key operational counters:

```text
guard_attempts
guard_accepted
guard_rejected_total
guard_rejected_upward_grad
guard_rejected_downward_loss
guard_rejected_nonfinite
guard_rejected_param_norm

guard_consecutive_rejections
guard_component_drift_warnings

recovery_optimizer_resets
recovery_heal_started
recovery_observer_installs
recovery_sparta_installs
recovery_solo_rollbacks
recovery_failed
recovery_discarded_credit
recovery_attempts_remaining

quarantine_local_rows
quarantine_remote_rows
quarantine_votes_received
quarantine_votes_published
quarantine_votes_ignored_banned
quarantine_votes_ignored_self
quarantine_rows_suppressed
quarantine_projection_saturated
quarantine_write_failures

provenance_runs
filtered_training_documents
filtered_training_tokens
```

Keep metric labels bounded. Do not use arbitrary document coordinates,
peer IDs or component strings as unbounded metric dimensions.

Exact document identity belongs in the structured diagnostic events.

---

## 16. Offline acceptance test matrix

All new tests must include Rust documentation comments containing both:

```rust
/// Scenario: Describe the training, data or failure situation.
/// Guarantees: State the invariant and observable assertions.
```

Use generated Parquet files, `ToyCausalLm` fixtures, generated Iroh keys,
temporary private storage roots and deterministic fault injection.

No new acceptance test requires Internet access, public relays, external
model downloads or a live third-party service.

Existing opt-in OLMicro and accelerator tests retain their current
prerequisites.

### 16.1 Data loader unit tests

Add to `src/data.rs`.

| Test | Required Rust documentation |
| --- | --- |
| `provenance_preserves_corpus_id_and_tokens` | `/// Scenario: Stream identical multi-shard Parquet data through the baseline and provenance-enabled loaders.`<br>`/// Guarantees: Corpus digest, holdout selection, token IDs and shifted targets are byte-identical with an empty filter.` |
| `provenance_resolves_physical_rows` | `/// Scenario: Use multiple shards and row groups containing nulls, empty strings and global validation rows.`<br>`/// Guarantees: Every occurrence resolves to the correct zero-based shard-local physical row without renumbering.` |
| `provenance_parallel_order_is_deterministic` | `/// Scenario: Run identical seeded loaders with one through four workers and deliberately reordered job completion.`<br>`/// Guarantees: Every token and provenance run matches across worker counts.` |
| `provenance_packed_windows_and_overlap` | `/// Scenario: Pack multiple documents into a window and carry the final target into the next batch.`<br>`/// Guarantees: Every input, target, EOS and overlapping token has the exact source occurrence.` |
| `provenance_long_utf8_document` | `/// Scenario: Stream one UTF-8 document spanning multiple 64 KiB chunks, jobs and batches.`<br>`/// Guarantees: All chunks retain one physical identity and exactly one final EOS.` |
| `provenance_epoch_and_validation_wrap` | `/// Scenario: Construct training and validation windows spanning repeated traversals.`<br>`/// Guarantees: Epoch transitions and validation wraparound remain exact and split identities remain distinct.` |
| `provenance_microbatch_ranges` | `/// Scenario: Slice a packed HostBatch into every valid microbatch division.`<br>`/// Guarantees: Provenance ranges include each shifted target and target-label digests remain unchanged.` |
| `filter_preserves_shuffle_order` | `/// Scenario: Exclude selected rows before encoding after constructing the original shuffle windows.`<br>`/// Guarantees: Retained document occurrences preserve their original relative order and excluded rows emit no tokens.` |
| `filter_invalidates_prefetch_and_overlap` | `/// Scenario: Quarantine the overlapping document while later jobs and a partially consumed encoded run are buffered.`<br>`/// Guarantees: The next admitted window contains no tokens or EOS from that document.` |
| `filter_revision_reenables_buffered_rows` | `/// Scenario: Remove a remote exclusion before a speculatively skipped chunk reaches the ordered consumer.`<br>`/// Guarantees: The retained raw chunk is encoded exactly once for the effective stream without additional Parquet reads.` |
| `filter_empty_jobs_do_not_stall` | `/// Scenario: Skip all rows in several consecutive tokenizer jobs before a healthy job.`<br>`/// Guarantees: Sequence ordering advances, leases release and the consumer obtains the next eligible tokens.` |
| `filter_empty_epoch_fails_closed` | `/// Scenario: Exclude every usable training document.`<br>`/// Guarantees: One complete empty epoch returns a typed error and all reader and tokenizer threads terminate.` |
| `provenance_memory_bound` | `/// Scenario: Generate the maximum supported number of short document occurrences per window.`<br>`/// Guarantees: Runs never exceed N+1, metadata arithmetic is checked and the tokenizer lease budget is respected.` |

Retain and extend the existing loader tests for inspection ordering,
physical holdout, worker panics, long documents and full-queue shutdown
at [`data.rs:939–1289`](../src/data.rs#L939).

### 16.2 Spike guard and recovery unit tests

Add to `src/core/optimization/spike_guard.rs` and
`src/core/server/recovery.rs`.

| Test | Required Rust documentation |
| --- | --- |
| `guard_accepts_smooth_pretraining` | `/// Scenario: Feed thousands of gradually decreasing losses and bounded gradient norms.`<br>`/// Guarantees: No false hard rejection or recovery occurs and rolling histories remain bounded.` |
| `guard_warmup_enforces_absolute_limits` | `/// Scenario: Inject non-finite values and a gradient above the absolute ceiling during warmup.`<br>`/// Guarantees: Absolute safety checks remain active before adaptive statistics are ready.` |
| `guard_detects_upward_gradient_spike` | `/// Scenario: Warm a stable gradient baseline and inject a finite gradient several multiples above its threshold.`<br>`/// Guarantees: The pre-clip norm triggers UpwardGradSpike with the exact median, MAD and limit.` |
| `guard_detects_downward_loss_drop` | `/// Scenario: Warm a stable training-loss baseline and inject a sudden finite loss collapse.`<br>`/// Guarantees: DownwardLossDrop is emitted before mutation.` |
| `guard_respects_low_loss_floor` | `/// Scenario: Converge below the configured loss floor and continue training at low finite losses.`<br>`/// Guarantees: Normal low-loss convergence cannot trigger the adaptive downward-loss detector.` |
| `guard_zero_mad_and_tiny_gradient` | `/// Scenario: Use constant observations, zero MAD and very small gradients.`<br>`/// Guarantees: Thresholds remain finite and the absolute change floor prevents numerical-noise rejections.` |
| `guard_rejected_samples_do_not_train_baseline` | `/// Scenario: Present repeated rejected observations between two accepted updates.`<br>`/// Guarantees: The final baseline equals the clean accepted-only reference exactly.` |
| `guard_component_jump_and_moment_failure` | `/// Scenario: Inject exploding prospective parameters, invalid moments and an excessive finite optimizer update.`<br>`/// Guarantees: Each candidate is rejected with the correct source and existing healthy weights remain distinguishable.` |
| `guard_slow_drift_is_warning_only` | `/// Scenario: Increase a component norm gradually across multiple telemetry windows while respecting hard limits.`<br>`/// Guarantees: Drift telemetry is emitted without rejecting a batch or changing recovery state.` |
| `recovery_ladder_exact_thresholds` | `/// Scenario: Generate five consecutive numerical rejections with finite existing weights.`<br>`/// Guarantees: Tier 1 handles attempts one and two, Tier 2 resets once at three and Tier 3 begins at five.` |
| `recovery_corrupt_weights_immediate_heal` | `/// Scenario: Detect an existing NaN or catastrophically large component on the first attempt.`<br>`/// Guarantees: Publication closes and Tier 3 begins without waiting for k3.` |
| `recovery_ramp_counts_only_healthy_commits` | `/// Scenario: Interleave successful commits, rejections, route failures and cancellations during a learning-rate ramp.`<br>`/// Guarantees: Exactly W successful commits move the effective rate from the configured starting factor to the base rate.` |
| `recovery_budget_never_resets` | `/// Scenario: Alternate successful healing and subsequent optimizer instability until the recovery limit is reached.`<br>`/// Guarantees: Recoveries consume a finite lifetime budget and the next required recovery fails closed.` |
| `recovery_transport_failures_are_neutral` | `/// Scenario: Inject Busy, no-route, timeout, peer ban and CommitUnknown outcomes.`<br>`/// Guarantees: Network failures cannot manufacture numerical strikes, document votes or optimizer resets.` |

### 16.3 Optimizer and owner tests

Add to the optimizer, owner and stage-worker test modules.

Create a reusable state oracle that captures canonical master and moment
bits, AdamW step, owner version, stage versions, optimizer generation,
token credit and accepted guard history.

Warm both subject and control optimizers with at least three successful
steps before injecting a failure. A never-used optimizer is insufficient
to demonstrate moment preservation.

| Test | Required Rust documentation |
| --- | --- |
| `guarded_adamw_matches_native` | `/// Scenario: Apply an identical fixed gradient sequence using native tch AdamW and guarded AdamW.`<br>`/// Guarantees: Accepted parameters stay within established FP32 tolerances for the native AdamW configuration and clipping semantics.` |
| `guarded_adamw_rejection_is_byte_atomic` | `/// Scenario: Reject a finite statistical spike after moments have accumulated.`<br>`/// Guarantees: All master and moment bits, AdamW step, versions and token credit exactly equal their pre-attempt values.` |
| `guarded_adamw_next_step_matches_clean_control` | `/// Scenario: Insert a rejected attempt between two healthy updates in only one of two identical guarded optimizers.`<br>`/// Guarantees: The next healthy step produces byte-identical parameters and optimizer state in both controls.` |
| `full_multistage_late_candidate_rejection` | `/// Scenario: Prepare healthy candidates for all but the final hosted stage and inject a final-stage parameter explosion.`<br>`/// Guarantees: No earlier stage commits and all speculative candidates and gradients are cleared.` |
| `full_nonfinite_loss_and_gradients` | `/// Scenario: Inject NaN loss, infinite gradients and overflow-scale finite gradients separately.`<br>`/// Guarantees: Correct typed rejection occurs before any parameter, moment, counter or credit mutation.` |
| `full_guarded_status_read_budget` | `/// Scenario: Run guarded Full training with one and multiple stages and many component groups.`<br>`/// Guarantees: Status transfer count is bounded by inspection phases and does not scale with parameter or component count.` |
| `tier2_resets_state_without_weight_change` | `/// Scenario: Trigger optimizer reset after several healthy steps and consecutive candidate failures.`<br>`/// Guarantees: Fresh zero moments and step zero are installed while all master bits, stage layouts and existing healthy credit remain unchanged.` |
| `recovery_install_is_transactional` | `/// Scenario: Fail private construction or validation of the last replacement stage.`<br>`/// Guarantees: No live stage is replaced and the publication fence stays closed.` |
| `recovery_versions_are_monotonic` | `/// Scenario: Install an eligible checkpoint with different owner and parameter versions.`<br>`/// Guarantees: All local versions advance monotonically and old owner commands cannot mutate the replacement.` |
| `parked_apply_during_heal` | `/// Scenario: Park a SPARTA writer behind a Partial attempt that discovers corrupt existing weights.`<br>`/// Guarantees: The parked output is discarded, its lease is finalized safely and no unsafe state becomes publishable.` |
| `component_groups_cover_all_parameters` | `/// Scenario: Resolve Toy and OLMicro metadata for balanced and explicit-cut stage layouts.`<br>`/// Guarantees: Every canonical parameter belongs to exactly one correct component and all layout and run digest goldens remain unchanged.` |
| `solo_recovery_snapshot_validation` | `/// Scenario: Corrupt the newest owned Solo recovery artifact while retaining the previous healthy artifact.`<br>`/// Guarantees: Digest verification rejects corrupt data and only a valid known-good image can be installed.` |

### 16.4 Quarantine protocol and storage unit tests

Add to `src/net/protocol/quarantine.rs` and
`src/net/transport/org_doc.rs`.

| Test | Required Rust documentation |
| --- | --- |
| `quarantine_gset_merge_laws` | `/// Scenario: Deliver identical verified vote sets through different permutations, duplicates and partitions.`<br>`/// Guarantees: Projection merge is associative, commutative and idempotent.` |
| `quarantine_quorum_excludes_self_and_banned` | `/// Scenario: Combine self votes, duplicate votes, eligible remote votes and subsequently banned voters.`<br>`/// Guarantees: Only distinct currently eligible remote voters count and losing quorum removes the effective remote exclusion.` |
| `quarantine_cross_corpus_and_shard_isolation` | `/// Scenario: Vote on identical physical row numbers in different shards and different corpus identities.`<br>`/// Guarantees: Only the exact corpus and shard coordinate can become excluded.` |
| `quarantine_saturation_is_bounded` | `/// Scenario: Deliver greater-than-capacity corpus, row and voter identities in adversarial orders.`<br>`/// Guarantees: All memory ceilings hold and the final bounded projection equals the canonical reference projection.` |
| `quarantine_sparse_corpus_protection` | `/// Scenario: Present many physical rows with only a few usable training documents and excessive quorum votes.`<br>`/// Guarantees: Remote application respects the observed nonempty-row bound and cannot consume every observed usable document.` |
| `quarantine_wire_canonical` | `/// Scenario: Encode a known vote and mutate its version, author, key, case, decimal form, trailing bytes and length.`<br>`/// Guarantees: The canonical value has its golden 81-byte representation and every malformed or author-mismatched input is rejected.` |
| `quarantine_download_policy_both_modes` | `/// Scenario: Open memory and persistent organization documents.`<br>`/// Guarantees: Both install exactly the same six download prefixes and retain their existing entry limits.` |
| `quarantine_admission_before_blob_read` | `/// Scenario: Present malformed or oversized quarantine keys and content metadata before content is available.`<br>`/// Guarantees: Invalid entries cause no application blob read, pending admission or vote projection.` |
| `quarantine_vote_rate_limit` | `/// Scenario: Reject many packed batches and repeat the same eligible document evidence.`<br>`/// Guarantees: Publication remains bounded, idempotent and restricted to eligible evidence.` |

### 16.5 Virtual-time DST — `tests/simulation.rs`

Extend the existing deterministic simulation suite.

Use paused Tokio time, seeded faults, bounded `ByteBudget` metrics, real
owner state machines and the tested production protocol transitions.

| Test | Required Rust documentation |
| --- | --- |
| `dst_guard_seed_replay` | `/// Scenario: Repeat a seeded sequence of healthy steps, spikes, exclusions, resets and recovery.`<br>`/// Guarantees: Decision traces, accepted observations, filter digests, recovery generations and final weight bits match exactly.` |
| `dst_partial_global_gradient_rejection` | `/// Scenario: Inject a finite extreme gradient at the final stage of a three-stage Partial chain.`<br>`/// Guarantees: Partial 0 observes the true global norm, rejects before Commit and every stage preserves masters, moments, versions and credit.` |
| `dst_partial_terminal_loss_drop` | `/// Scenario: Inject a sudden finite terminal loss drop after driver baseline warmup.`<br>`/// Guarantees: The driver rejects before Commit, releases the complete chain and reports the original batch's exact document occurrences.` |
| `dst_partial_downstream_candidate_rejection` | `/// Scenario: Permit the global norm but inject an invalid prospective update on the middle stage.`<br>`/// Guarantees: GuardRejected reaches the driver, no Commit is transmitted and every stage releases candidate and activation storage.` |
| `dst_guard_ready_disconnect` | `/// Scenario: Disconnect after downstream candidate preparation but before delivery of GuardReady.`<br>`/// Guarantees: All honest owners abort reversibly with no optimizer mutation or leaked leases.` |
| `dst_guard_commit_unknown` | `/// Scenario: Disconnect after the terminal stage commits but before the upstream Applied receipt arrives.`<br>`/// Guarantees: Committed suffix semantics, exact credit and CommitUnknown survive without classification as a guard rejection.` |
| `dst_tier2_optimizer_stabilizes` | `/// Scenario: Inject three optimizer-instability observations followed by healthy data.`<br>`/// Guarantees: The worker resets moments once, retains weights, ramps the LR and resumes successful training.` |
| `dst_heal_observer_full_and_stage` | `/// Scenario: Corrupt Full and Partial owner weights independently while a trusted Observer serves an eligible frozen image.`<br>`/// Guarantees: Each owner requests the correct scope, verifies the replacement and resumes with fresh optimizer state.` |
| `dst_heal_observer_revoked` | `/// Scenario: Ban or withdraw the serving Observer immediately before installation.`<br>`/// Guarantees: Authorization prevents the host swap and permits only the configured bounded fallback.` |
| `dst_heal_pull_only_complete_coverage` | `/// Scenario: Start with NaN local weights and join healthy trainers as a temporary receive-only follower.`<br>`/// Guarantees: No local parameter payload is uploaded and every installed coordinate comes from a valid remote mean across complete selector coverage.` |
| `dst_heal_missing_partition` | `/// Scenario: Drop every response carrying one required selector residue.`<br>`/// Guarantees: No partially healed stage becomes live and the worker fails within the configured deadline or round cap.` |
| `dst_heal_small_tensor_and_tail_coverage` | `/// Scenario: Heal tensors with sizes below 20, non-divisible tails and repeated global round residues.`<br>`/// Guarantees: The compact coverage proof matches a per-coordinate coverage oracle.` |
| `dst_no_false_sentinel_ban_during_heal` | `/// Scenario: Diverge one honest trainer while peers continue ordinary SPARTA exchange.`<br>`/// Guarantees: The diverged worker cannot upload unsafe state and no SENTINEL accusation arises from the healing pull itself.` |
| `dst_quarantine_partition_and_rejoin` | `/// Scenario: Partition voting peers, deliver conflicting arrival orders, reconnect and add a late trainer.`<br>`/// Guarantees: Eligible projected votes converge under matching policy and the late trainer applies the correct bounded filter.` |
| `dst_quarantine_later_ban` | `/// Scenario: Reach document quorum and subsequently ban one of the voters.`<br>`/// Guarantees: The next effective filter excludes the banned vote regardless of original arrival order.` |
| `dst_fallback_guard_isolation` | `/// Scenario: Reject a frozen fallback attempt while the Full owner continues independent local training.`<br>`/// Guarantees: The rejected remote attempt modifies neither the Full owner's optimizer, local guard history, recovery budget nor training credit.` |
| `dst_permanently_broken_worker_stops` | `/// Scenario: Repeatedly reproduce numerical failure after apparently successful recovery.`<br>`/// Guarantees: The lifetime recovery cap terminates the worker and releases every route, candidate, lease and byte reservation.` |

Extend `SimNode::assert_invariants` to cover recovery mode, active candidate
ownership and the absence of stale publication authority.

### 16.6 Real Iroh loopback — `tests/elastic.rs`

Build on the live Partial and Observer fixtures at
[`tests/elastic.rs:1134`](../tests/elastic.rs#L1134),
[`1641`](../tests/elastic.rs#L1641) and
[`1921`](../tests/elastic.rs#L1921).

Compile fault hooks only with `test-hooks`.

| Test | Required Rust documentation |
| --- | --- |
| `live_full_spike_guard_atomic_rejection` | `/// Scenario: Run two Toy Full Trainers and inject an extreme candidate update on one peer.`<br>`/// Guarantees: The rejected state never appears in a SPARTA snapshot, healthy peers retain valid weights and training resumes.` |
| `live_partial_guarded_chain` | `/// Scenario: Run a guarded three-stage chain and reject both global and downstream-local anomalies.`<br>`/// Guarantees: Every pre-decision failure leaves all trainable stage states unchanged and the next healthy attempt commits exactly once.` |
| `live_partial_guard_protocol_compatibility` | `/// Scenario: Present a guarded driver with an unguarded pipeline endpoint.`<br>`/// Guarantees: No silent protocol downgrade occurs and unsupported routes terminate with a bounded, intelligible failure.` |
| `live_heal_trusted_observer_full` | `/// Scenario: Corrupt a clustered Full Trainer after a trusted CPU Observer has published an eligible image.`<br>`/// Guarantees: All stages install together, normal participation is restored and subsequent optimizer steps succeed.` |
| `live_heal_trusted_observer_partial` | `/// Scenario: Corrupt a single Partial stage while a serving Observer holds a complete image.`<br>`/// Guarantees: Only the requested stage is transferred and installed, preserving stage subscription isolation.` |
| `live_heal_without_serving_observer` | `/// Scenario: Remove checkpoint-serving Observers while healthy Normal peers continue producing SPARTA rounds.`<br>`/// Guarantees: The worker uses genuine FollowOpen streams with zero weight and no model upload, establishes full coverage and rejoins normal training.` |
| `live_heal_stale_output_and_service_pin` | `/// Scenario: Hold an old AllReduceOutput and pipeline route pin across recovery replacement.`<br>`/// Guarantees: Both old authorities are rejected after generation retirement without modifying replacement weights.` |
| `live_quarantine_convergence` | `/// Scenario: Two independent trainers vote for a document while a third trainer joins late.`<br>`/// Guarantees: The real organization document preserves distinct author votes, reaches quorum and filters the intended row.` |
| `live_heal_deadline_and_cleanup` | `/// Scenario: Stall every eligible recovery source and request cancellation during a recovery phase.`<br>`/// Guarantees: The deadline or cancellation terminates recovery without ordinary save, dangling stage generations or byte-budget leaks.` |

Include assertions for actual normal contribution payload bytes, follower
bytes, active routes, generation IDs, token credit, ban votes and released
budgets.

### 16.7 Persistent `iroh-docs` restart

Extend the existing persistent tests beginning at
[`tests/elastic.rs:2036`](../tests/elastic.rs#L2036).

```rust
/// Scenario: Replicate authenticated quarantine votes, bans, work ledger
/// entries and directory records through a persistent Observer, shut down
/// every peer, then restart the Observer with no reachable seed.
/// Guarantees: All surviving valid quarantine votes hydrate before external
/// admission, distinct authors remain distinct, bans are applied lazily,
/// and a fresh peer subsequently converges without duplicate votes.
async fn persistent_quarantine_restart_and_late_join() -> Result<()>
```

Required procedure:

1. Create a temporary persistent Observer root.
2. Start two eligible voting peers and an independent late-joining trainer.
3. Publish quarantine votes for the same physical document from distinct
   authors.
4. Publish votes for a second corpus and another shard with the same row
   number.
5. Replicate existing ban, receipt, attestation, Observer and pipeline
   families.
6. Await verified local projection, including distinct voter counts.
7. Trigger protected GC.
8. Shut down and drop all endpoints.
9. Reopen the same root with the same invite identity and no reachable
   seed.
10. Pause immediately before `start_sync`.
11. Assert stable Observer identity and fresh transport incarnation.
12. Assert exact retained quarantine facts and effective voter filtering.
13. Assert no external admission, publication or routing before hydration.
14. Resume admission and join a fresh trainer.
15. Verify late convergence and duplicate suppression.
16. Ban a voter and verify effective quorum removal.
17. Restart again and verify the same ban-filtered result.
18. Confirm normal ordered shutdown and immediate exclusive reopen.

Additional persistent cases:

| Test | Required Rust documentation |
| --- | --- |
| `persistent_quarantine_missing_blob` | `/// Scenario: Remove or truncate an otherwise admissible quarantine blob before restart.`<br>`/// Guarantees: Offline hydration fails closed before endpoint admission and never silently creates an empty replica.` |
| `persistent_quarantine_bad_author_and_key` | `/// Scenario: Persist structurally signed entries containing mismatched payload authors, invalid physical keys or unsupported versions.`<br>`/// Guarantees: Semantically invalid entries never create eligible votes or advance application state.` |
| `persistent_quarantine_gc_and_limits` | `/// Scenario: Exercise repeated garbage collection, projection saturation, row limits and disk-pressure injection.`<br>`/// Guarantees: Referenced votes remain protected, in-memory projection remains bounded and ADR 010 quota failures terminate cleanly.` |
| `persistent_quarantine_changed_quorum` | `/// Scenario: Restart a persistent Observer using a different valid document quorum.`<br>`/// Guarantees: The effective projection is recomputed from surviving authenticated facts without republishing votes.` |

### 16.8 Multi-process training — `tests/training.rs`

Build on the generated Toy training and mixed-role fixtures at
[`tests/training.rs:406`](../tests/training.rs#L406) and
[`525`](../tests/training.rs#L525).

| Test | Required Rust documentation |
| --- | --- |
| `toy_solo_guard_rejects_and_resumes` | `/// Scenario: Inject an isolated upward spike and a downward loss anomaly into Solo training.`<br>`/// Guarantees: Both attempts are rejected, exact physical provenance is reported and the configured number of healthy optimizer steps completes.` |
| `toy_solo_checkpoint_rollback` | `/// Scenario: Corrupt Solo master weights after a healthy recovery checkpoint has been published.`<br>`/// Guarantees: The most recent verified replacement is installed, AdamW resets and training continues on fresh data.` |
| `toy_solo_no_healthy_backup` | `/// Scenario: Make all permitted local recovery images unavailable or invalid.`<br>`/// Guarantees: Solo training fails closed without saving a non-finite final model.` |
| `toy_local_prime_rejection` | `/// Scenario: Reject the first attempted update in one all-Full local worker during Gate::Prime.`<br>`/// Guarantees: The supervisor receives Primed only after exactly one healthy update and exact per-stage token credit.` |
| `toy_local_guarded_training` | `/// Scenario: Train multiple Full worker processes with different injected anomaly schedules.`<br>`/// Guarantees: Workers recover independently, accepted-step accounting remains correct and final checkpoints contain finite parameters.` |
| `toy_local_mixed_guarded_training` | `/// Scenario: Run guarded Partial, FullFallback and Observer workers under mixed local supervision.`<br>`/// Guarantees: Rejections release attempt permits, successful chains retain complete terminal evidence and fallback participation creates no live optimizer credit.` |
| `toy_local_diagnostic_chunking` | `/// Scenario: Reject a batch whose complete provenance exceeds the private supervisor frame limit.`<br>`/// Guarantees: Every provenance row is delivered through bounded ordered frames with the expected final digest and no silent truncation.` |
| `toy_recovery_budget_exhausted` | `/// Scenario: Permanently inject optimizer instability into one worker process.`<br>`/// Guarantees: Recovery attempts terminate within the configured limit, the supervisor reports failure and no unsafe checkpoint is presented as successful.` |
| `guard_cli_json_compatibility` | `/// Scenario: Parse legacy configurations, optional guarded configurations, nested unknown fields and invalid CLI overrides.`<br>`/// Guarantees: Old configuration literals compile, strict JSON behavior remains intact and existing run-plan digest goldens are unchanged.` |

Test-only numerical injection must use explicit one-shot hooks scoped to a
worker, stage, attempt and phase.

Never expose numerical fault injection through ordinary production flags.

### 16.9 Device and performance gates

Extend `tests/device_training.rs` and existing model-specific tests.

```rust
/// Scenario: Execute guarded Toy training on CPU and each available
/// supported accelerator with identical accepted and rejected attempts.
/// Guarantees: Numerical decisions preserve atomic rollback semantics,
/// device status transfers remain bounded and all retained candidate
/// buffers are released after rejection.
```

Measure, using the same model shape and batch:

- Legacy versus guarded optimizer throughput.
- Peak allocated and reserved device memory.
- Median and upper-percentile step latency.
- Device-to-host status transfer count.
- Tokenizer throughput with and without provenance.
- Host-memory use for packed short documents.
- Additional Partial pipeline decision latency.
- Recovery time and actual partition coverage.
- Observer export and component-monitoring overhead.

Run the optional pinned OLMicro device tests only when the corresponding
assets and hardware are available locally.

Do not promote the guard to default-enabled until the prospective optimizer
memory cost, native numerical parity, healthy-training false-positive
rate and accelerator overhead have been measured and reviewed.

### 16.10 Release commands

From `rust/` with LibTorch configured, preserve all existing suites.

```sh
cargo fmt --all -- --check

cargo test --locked --offline

cargo test --locked --offline --features test-hooks -- --test-threads=1

cargo test --locked --offline --features test-hooks --test simulation -- --test-threads=1

cargo test --locked --offline --features test-hooks --test elastic -- --test-threads=1

cargo test --locked --offline --features test-hooks --test training -- --test-threads=1

cargo test --locked --offline --features test-hooks --test device_training -- --test-threads=1
```

A deterministic replay must also be available through:

```sh
SIM_SEED=42 cargo test --locked --offline --features test-hooks \
  --test simulation dst_guard_seed_replay -- --nocapture
```

These are acceptance requirements for the proposed implementation.

---

## 17. Implementation sequence

### Wave 1 — Provenance and filtering

- Preserve shard-local physical coordinates.
- Tag shuffled documents, jobs and encoded token runs.
- Extend `HostBatch` and validation windows.
- Implement immutable document filters and guarded feeder admission.
- Verify byte-identical unfiltered streams.
- Establish bounded metadata and empty-epoch behavior.

**Exit gate:** Every training token resolves to an exact physical document
occurrence. Existing data and descriptor goldens remain unchanged.

### Wave 2 — Pure guard and component metadata

- Implement `SpikeGuard` and robust rolling statistics.
- Implement the pure recovery controller.
- Introduce validated `ModelSpec::component_groups`.
- Implement OLMicro and Toy grouping.
- Add bounded drift telemetry and structured progress DTOs.

**Exit gate:** The pure machines detect upward, downward and component
anomalies deterministically, with gradual growth remaining warning-only.

### Wave 3 — Transactional Full optimization and Solo recovery

- Factor gradient inspection out of existing optimizer mutation.
- Implement explicit guarded AdamW state.
- Add prospective parameter, moment and update checks.
- Integrate `StepOutcome` into Full runtime and local priming.
- Implement Tier 1 and Tier 2.
- Implement verified Solo recovery images.

**Exit gate:** Rejections preserve complete optimizer state and the next
healthy update matches a clean guarded control. Solo failures either
recover or stop safely.

### Wave 4 — Guarded Partial protocol

- Add `/2` control framing and `CheckUpdate` exchange.
- Extend pure pipeline receiver transitions.
- Extend `StageWorker`, `PipelineOwnerPort` and all corresponding
  simulation adapters.
- Integrate driver provenance and typed pre-decision rejection.
- Preserve fallback isolation and mixed-local evidence accounting.

**Exit gate:** A rejected candidate on any Partial stage prevents the
transmission of `Commit` and every stage retains its original state.

### Wave 5 — Clustered recovery

- Implement synchronous owner publication fencing.
- Retire normal stage generations and fallback services.
- Implement verified runtime Observer replacement.
- Implement receive-only SPARTA scratch stages and exact coverage proofs.
- Restore normal subscriptions and fresh service epochs.
- Enforce deadlines, credit disposition and lifetime recovery budgets.

**Exit gate:** A locally corrupted trainer can recover through either
eligible source without publishing diverged weights or training on an
incomplete replacement.

### Wave 6 — Organization quarantine and persistent replay

- Implement the pure bounded quarantine projection.
- Add canonical wire encoding and strict admission.
- Install the six-prefix download policy.
- Extend `OrgState`, production capability and simulation replication.
- Extend ADR 010 offline hydration and restart tests.
- Integrate quorum-derived training filters.

**Exit gate:** Eligible document facts converge across live delivery,
partitions, late joining and persistent restart under matching policy.

### Wave 7 — Operational validation

- Complete CLI, JSON and private supervisor integration.
- Run all offline acceptance suites.
- Measure memory, throughput and numerical parity.
- Calibrate statistical thresholds against representative healthy traces.
- Document rollout and recovery diagnostics.
- Update [the architecture index](README.md) and
  [the research backlog](../TODO.md) when implementation gates pass.

---

## 18. Alternatives considered

### Rely exclusively on global gradient clipping

Clipping bounds the applied gradient norm but leaves pathological examples
in the optimizer's moment history. It also cannot identify sudden downward
loss anomalies or explain which physical documents contributed.

Retain clipping alongside pre-commit rejection.

### Detect spikes only after AdamW

Native AdamW mutates its internal first moments, second moments and
bias-correction state. Restoring parameters alone leaves contaminated
optimizer history.

Use prospective update validation.

### Reset AdamW after every rejected batch

One contaminated document can occur during otherwise healthy training.
Resetting useful optimizer history on every isolated rejection would
unnecessarily disrupt convergence.

Escalate only after consecutive locally established failures.

### Always reload a checkpoint after a spike

A checkpoint replacement discards locally useful progress and may require
large network transfers.

First preserve healthy weights through atomic rejection and optimizer
reset. Replace weights when existing state is unsafe or instability
persists.

### Use a normal trainer round with `weight = 0`

A normal session can still serialize local parameter values, participate
in reduction and apply delayed corrections against a potentially corrupted
reference.

Use the existing Observer receive-only exchange semantics.

### Resume after one successful SPARTA round

The current partition selector ordinarily covers approximately 5% of a
large tensor. Remaining coordinates may still contain corrupted values.

Require verified complete coverage.

### Broadcast every suspicious packed document

A packed example can contain many healthy documents. A malicious or
unstable worker could manufacture excessive exclusions.

Separate exact provenance, bounded local suspicion and stricter
organization voting.

### Include quarantine state in the run descriptor

Votes arrive asynchronously and can become ineligible when a voter is
banned. Binding every transient projection to run identity would
fragment the averaging cluster.

Retain the immutable corpus identity and record the effective filter
revision separately.

### Require cluster consensus for document exclusion

A worker needs immediate local protection even during a partition.
Existing eventually consistent organization replication is sufficient
for optional shared exclusions under explicit local safety limits.

---

## 19. Consequences and limitations

### Benefits

- Pathological training attempts can be rejected without modifying
  committed model or optimizer state.
- Exact physical document provenance survives packing, asynchronous
  tokenization and shifted targets.
- Honest workers can stabilize locally without immediately discarding
  healthy weights.
- Diverged workers can recover without uploading unsafe models.
- Full and Partial training use the same safety principles.
- Observers expose model-independent architectural growth.
- Document evidence can be shared through the existing organization
  infrastructure.
- Recovery and quarantine behavior are reproducible through DST.

### Costs and remaining limitations

- Transactional AdamW increases device-memory requirements and adds
  prospective update computation.
- Guarded Partial execution adds a validation round trip.
- Recovery via SPARTA can require many trainer-led rounds.
- A complete peer-mean image can span multiple SPARTA rounds.
- A statistical anomaly cannot prove document contamination.
- A packed batch's exact provenance can identify multiple suspects
  without identifying a unique cause.
- Organization quorum does not prevent identity multiplication by a
  participant with access to the invite.
- Bounded quarantine projection can lose useful evidence at capacity.
- Asynchronous filter activation means exact replay requires the effective
  filter revision history.
- Model-owner failure during irreversible native operations remains
  fail-closed.
- Distributed commit uncertainty after `Commit` transmission remains
  governed by ADR 008.
- Recovery cannot guarantee progress when no healthy backup or reachable
  source exists.

## 20. Completion criteria

ADR 011 is implemented when the following end-to-end behavior is
demonstrated.

1. An upward gradient spike or sudden downward loss drop rejects the
   affected attempt before any optimizer mutation.
2. A prospective parameter or optimizer-state explosion is caught before
   it becomes committed state.
3. Every rejected driver attempt reports the exact contributing physical
   document occurrences.
4. Locally quarantined rows disappear from subsequent eligible training
   windows without changing the immutable corpus identity.
5. One isolated rejection leaves healthy weights and optimizer moments
   untouched.
6. Repeated instability resets AdamW and applies a bounded healthy-step
   learning-rate ramp.
7. A trainer with corrupted existing weights immediately loses normal
   publication authority.
8. A clustered trainer installs a verified Observer checkpoint or a
   completely covered receive-only SPARTA replacement.
9. A Solo Trainer restores a verified known-good image or stops safely.
10. A permanently broken worker terminates after a finite recovery budget.
11. A rejected Partial attempt cannot send `Commit` or mutate any honest
    participating stage.
12. Slow component growth is visible through trainer and Observer telemetry
    without triggering document rejection.
13. Quorum document exclusions survive verified persistent Observer restart
    and exclude self-authored and banned-peer votes.
14. Existing configuration literals, corpus digests, run descriptors,
    checkpoint identities, layout fingerprints and unguarded protocol
    behavior remain compatible.
15. All new offline acceptance tests pass, including deterministic replay,
    real Iroh loopback and multi-process training.

The governing principle is that every worker must be able to reject a
massive change before publication, preserve whatever state remains healthy,
and return to useful training through a bounded, observable recovery path.
