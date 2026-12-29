# Agora server for Rust

Each trainer runs an FP32 causal language model (default
[OLMicro 275M](https://huggingface.co/allenai/olmicro-275m-base)) partitioned
into `S >= 1` independent pipeline stages, one AdamW optimizer per stage, and
an independent producer of token windows. Full Trainers exchange sparse
corrections concurrently across all stages while continuing local steps;
**Partial Trainers** (`--stage K`) host a single stage `K`, pipeline raw FP32
activations and cut gradients across `agora/pipeline/1` with exact global
gradient clipping and `PipelineSentinel` gating, and participate in stage-`K`
SPARTA averaging (with optional frozen-CPU **Full Trainer fallback** via
`--serve-fallback`). Optional CPU-only **Full Observers** (`agora-server observe`)
follow all stages via zero-weight `FollowOpen` pull streams, publish
`observer/<peer>` watermarks to `iroh-docs`, serve streaming `agora/boundary/2`
checkpoints for late joiners (full or single-stage), and write canonical FP32
safetensors checkpoints. Each node shares one process-wide Iroh endpoint, signed
per-stage gossip, an `iroh-docs` organization replica, and an optional embedded
relay. Rust and Python use different protocols.

## A two-worker smoke run

Run these commands from `rust/` with stable Rust, the cached Cargo dependencies
and the LibTorch build matching `tch` 0.28. On macOS with Homebrew use

```sh
export LIBTORCH=/opt/homebrew/opt/pytorch
export DYLD_LIBRARY_PATH=/opt/homebrew/opt/pytorch/lib
cargo build --locked --offline
cargo test --locked --offline --test training -- --ignored --nocapture
```

The test expects the [pinned Stage 1 (`stage1-step0081000`) assets](src/models/olmicro/SHA256SUMS) in
`models/olmicro-275m-base`. On a networked host, `target/debug/agora-server fetch`
uses curl to install missing files. It verifies existing files, refuses to replace
invalid ones and limits each download to 610 seconds. The training test creates
101 Parquet rows, launches the binary, checks both workers, reloads the two
checkpoints, recomputes validation and removes its temporary directory.

For a persistent run with your own data, use

```sh
printf '%s\n' '{"steps":1,"sync_every":1,"batch":1,"context":2,"threads":3,"device":"cpu","wire_precision":"fp24"}' > /tmp/agora-smoke.json
target/debug/agora-server train --local 2 --data data --config /tmp/agora-smoke.json --out runs/check
```

Check for distinct peer IDs, a common run and group, `round=1`, `peers=2`,
`weight=2`, `min_contributors=2`, `min_weight_sum=4`, `outcome=Full` and
`updated_elems=13774708 remote_elems=13774708` for **each** peer. The final
report should show `version=3`, `exchanges=1` and
`0 < bytes_sent < raw_fp32_bytes`. One debug CPU run on the macOS arm64 host
gave the following measurements. The values vary with the independently seeded
streams and the machine.

| Worker | Payload bytes | Equivalent FP32 bytes | Final validation | Reloaded validation |
|---|---:|---:|---:|---:|
| 1 | 32,580,073 | 55,098,832 | 5.29470825 | 5.29470825 |
| 2 | 32,580,159 | 55,098,832 | 5.55322027 | 5.55322027 |

Both reloads checked all 192 tensors. The full test took 47.20 seconds.
SPARTA metadata construction took 3 ms per worker and the first masks took
1.29 and 1.30 seconds. These are measurements for this fixture.

## Configuration

| Train option | Meaning |
|---|---|
| `--data PATH` | Parquet file or directory, default `data` |
| `--out DIR` | Publication directory, default `runs/olmicro` |
| `--config FILE` | Strict JSON up to 1 MiB |
| `--weights FILE` | Full checkpoint safetensors overriding JSON `weights` and default base |
| `--write-run-plan FILE` | Write verified `RunPlanV1` JSON atomically before publishing invite |
| `--run-plan FILE` | Verified `RunPlanV1` JSON (required for downstream `--stage K` where `K > 0`) |
| `--stage K` | Run as a single-stage Partial Trainer hosting only stage `K` (`0 <= K < S`, `S >= 2`) |
| `--serve-fallback` | Opt-in Full Trainer frozen-CPU fallback service for missing pipeline stages (`S >= 2`) |
| `--join INVITE` | An `agora4` ticket or `@path`, at most 16,384 bytes before trimming |
| `--local N` | Launch 2 through 256 loopback processes |
| `--local-roles SPEC` | Mixed local roles (`stage=K`, `observer`, `full`, `fallback`), one per `--local` peer |
| `--solo` | Run without an endpoint |
| `--internet` | Allow public discovery and relays for direct create or join |

Additional top-level commands:

- `agora-server fetch [--model MODEL] [--model-dir DIR] [--revision <branch-or-commit> [--weights-sha256 <hex>]]` —
  without `--revision`, installs and verifies the pinned Stage-1 base checkpoint
  (`stage1-step0081000`) with zero-network cache hits; with `--revision`, resolves
  an explicit OLMicro intermediate branch or commit, verifies ABI compatibility
  against all three JSON assets before downloading weights, validates all tensors
  via streaming scan, and atomically publishes `DIR/checkpoints/<commit>.safetensors`
  and its provenance manifest sidecar (see [ADR 009](arch/009-olmicro-intermediate-checkpoints.md)).
- `agora-server plan --config FILE --data PATH [--weights FILE] --out RUN_PLAN.json` — computes
  and writes a verified `RunPlanV1` offline. It loads the full checkpoint on
  CPU to verify it and opens no network sockets.
- `agora-server observe --run-plan RUN_PLAN.json [--config FILE] [--weights FILE] [--state-dir DIR] [--join INVITE] [--out DIR] [--internet]` —
  runs a CPU-only Full Observer following all `S` pipeline stages, serving
  streaming `agora/boundary/2` checkpoints, and saving canonical safetensors on
  schedule and graceful `Ctrl-C`/`SIGTERM` shutdown. Pass `--state-dir DIR`
  (or JSON `"org_state_dir"`) to persist `iroh-docs` + `FsStore` organization
  state and stable endpoint identity across restarts (see [ADR 010](arch/010-persistent-iroh-docs.md)).
  Run persistent Observers with a private file-creation mask (`umask 077`) on a
  dedicated local filesystem or hard quota disjoint from `--out`, `model_dir`,
  and weights; treat `DIR` (including keys and databases) as secret material.
  A stable identity keeps `bootstrap_from_observer.peer` pins and ban history
  attached to that endpoint across restarts (never run two writers on one root);
  if partial initialization or corruption fails startup closed, preserve `DIR`
  for inspection and restore a private cold backup or provision a fresh root.

Choose at most one of join, local and solo. Omitting all three creates a
private group. Direct trainers print a secret ticket. Share it privately with
trusted participants. In loopback mode every seed needs a loopback IP and
relays are forbidden. An invite provides discovery only. Late joiners load
their own initial checkpoint unless they explicitly configure a trusted
`bootstrap_from_observer` peer pin in JSON config to fetch a verified live
checkpoint over `agora/boundary/2` before joining stages.

CLI paths take precedence. Every JSON field is optional and unknown keys fail.
The defaults are

```json
{
  "model": "olmicro",
  "pipeline_stages": null,
  "pipeline_cuts": null,
  "model_dir": "models/olmicro-275m-base",
  "data": "data",
  "out": "runs/olmicro",
  "weights": null,
  "steps": 400,
  "sync_every": 20,
  "batch": 1,
  "context": 64,
  "threads": 2,
  "lr": 0.0001,
  "timeout_secs": 600,
  "startup_timeout_secs": 180,
  "wire_precision": "fp24",
  "partition_seed": 1337,
  "bandwidth_mbps": 0,
  "device": "auto",
  "leave_at": null,
  "relay": null,
  "serve_relay": null,
  "sentinel": "enforce",
  "ban_quorum": 2
}
```

To enable pre-commit gradient/loss spike protection, exact physical document
provenance on rejections, local/quorum document quarantine, and tiered worker
self-recovery (ADR 011), pass `--spike-guard` (with optional `--max-recoveries N`,
`--recovery-observer PEER`, `--quarantine-quorum N`, `--publish-quarantine` on
`train`, and `--component-norms` / `--quarantine-quorum N` on `observe`) or
configure nested `"spike_guard"`, `"recovery"`, `"quarantine"`,
`"recovery_observer"`, and `"component_monitoring"` sections in JSON. Guarded
Partial chains automatically negotiate the pre-commit `/2` pipeline protocol
(`agora/pipeline/2`) and refuse silent downgrade to `/1`.

Any publicly reachable node (such as a hosted VM trainer or Full Observer) can
host an in-process `iroh-relay` server by setting `"serve_relay"` in its JSON
`--config` (binding to a wildcard like `"0.0.0.0:3340"` requires an explicit
public `"relay": "https://relay.example.com"` URL so nodes never advertise an
unspecified address). Quorum-banned peers are automatically denied by the
in-process relay, and other nodes behind firewalls/NATs connect through it by
setting `"relay": "https://relay.example.com"` (or `"http://<vm-ip>:3340"` on a
private network) in their `--config`.

Both timeouts accept 1 through 86,400 seconds. `bandwidth_mbps` is finite
and nonnegative. All unspecified capacities get equal shares. With positive
capacities, zero-capacity peers only send contributions. Rounding ties rotate
by round. Bandwidth never determines the contribution weight.

Each process probes its backend before model construction. Auto assigns a
CUDA ordinal by worker index, tries Apple MPS for index zero when appropriate,
and otherwise uses CPU. Explicit `cpu`, `cuda:N` or `mps` applies to every
worker. An unavailable explicit backend fails. Leave MPS CPU fallback disabled.
Sharing a GPU requires enough memory for all requested processes. A trainer
needs about 1.10 GB for FP32 masters alone, plus gradients, two AdamW moments,
activations and staging. Long contexts require substantially more. The model
owner serializes steps, snapshots, commits, evaluation and publication.
Chunked cross entropy frees logits graphs between chunks. The gradient guard
reads a single packed status vector before applying unit-norm clipping.

## Startup and sampling

Supply immutable shards with exactly one top-level required or optional
UTF8 string column named `text`. Uncompressed, Snappy, Zstd and Gzip pages are
enabled. Up to four workers inspect shards in parallel, checking metadata
and row counts and hashing **all bytes** of each shard. The corpus ID and
physical row offsets always follow lexicographic file order. At least 100
physical rows are required before model access. Runtime checks reject changed
shards. Keep the files fixed throughout the run.

The validation split is physical row 99, 199 and so on across files. Nulls
and empty strings occupy their positions and emit nothing. Whitespace is
preserved. Training and validation tokenize long documents in ordered UTF-8
chunks of at most 64 KiB. Each cut falls before nearby whitespace when
possible, otherwise at a character boundary. Each usable document ends with
exactly one EOS (100257). At least two usable held-out tokens are needed.
A fixed prefix wraps to fill four validation windows.

Training rejects an epoch without usable documents. Each epoch independently
shuffles files, row groups, then windows of up to 256 documents or 2 MiB.
Documents larger than the window stream directly from the decoded Parquet
page, one document at a time. Every eligible row occurs once. Stream order
depends on producer seed and epoch, independently of membership and
tokenizer worker count.

One to four CPU workers share at most 16 MiB of leased job buffers. The
shuffle window, tokenizer scratch, overlapping batches, Parquet page decoding,
footer cache and tokenizer internals cost additional memory. No disk token
cache is created. Startup also verifies and constructs the tokenizer, loads
and hashes the exact model bytes, prepares device indices, discovers peers
and evaluates initial validation windows.

The local parent resolves configuration once. It sends each child a private
framed Init message over a pipe, collects bound addresses, distributes the
roster and checks mutual discovery and compatibility. It waits for one
successful step per worker before allowing matching. The startup timeout
covers spawn through Go. Subsequent rounds are elastic. Local launch exits
nonzero if any worker lacks a saved final report or positive coverage in a
shared exchange. Inspect partial outcomes separately. Direct discovery is
best effort. `discovery_target` is a target and `peers` reports observations.

## Exchange and recovery

Upgrade all peers together. Signed progress schema 2, run descriptor 2,
partition version 2 and `agora/sparta/2` are incompatible with the original
exchange. The run binds model revision, configuration, tokenizer, whole
corpus, initial checkpoint SHA-256, algorithm, layout, precision, partition
seed, batch dimensions, optimizer and cadence. A different checkpoint starts
a separate lineage. Masks depend on globally named tensor shapes and the
partition seed. Each block of up to 20 entries rotates its selected position.
The first OLMicro partition spans 27 chunks with a 143,220-element tail.

A stage seeks when live eligible tokens reach the threshold, its interval
expires with local work, or a compatible peer requests the next round.
Singletons keep their tokens. A match freezes local credit at the snapshot.
Subsequent steps immediately earn new credit. Applied and closed rounds
advance separately. Failed attempts restore their frozen credit once. Each
validated mean carries a contributor bitmap and exact denominator. Missing
ranges preserve live values. A valid range applies
`live += Q(mean) - Q(saved)` and consumes the frozen balance even for zero
delta. Zero total weight yields NoOp. A positive remote contributor is
required for exchange credit.

**SENTINEL anomaly gating and organization ban voting**

Each endpoint uses an immutable `SentinelConfig`. All modes reject malformed
data. A disconnect or timeout alone never generates an accusation. Valid
zero-weight contributions skip statistical screening. Each stage tracks
separate baselines for contributions and returned means, grouped by the
base-two exponent of the local reference RMS. Thresholds are fixed within
each round. See [ADR 004](arch/004-sentinel-and-org-ban-voting.md) for the
adaptive threshold and strike rules.

| `sentinel` setting | Behavior |
| --- | --- |
| `enforce` (default) | Retire anomalous senders and discard rejected means. Report rejections separately from zero denominators. Vote on severe or repeated faults and malformed data. |
| `monitor` | Keep valid contributions and means. Count flagged frames in `sentinel_monitored_senders` and `sentinel_monitored_means`, including malformed frames. Issue no votes. |
| `off` | Skip scoring and local voting. |

All modes honor incoming organization votes unless `ban_quorum` is zero.
An endpoint counts distinct accusers across runs and stages sharing the
invite. Once its quorum is reached, it filters the target from membership
and matchmaking and closes the target's SPARTA connections. Already
committed chunks survive. Organization state (signed ban votes, post-SENTINEL attested work-ledger
receipts/attestations, `observer/<peer>` checkpoint watermarks, and
`pipeline/<peer>` route contacts) is replicated behind the `Organization`,
`ObserverOrg`, and `PipelineOrg` traits using `iroh-docs` + `iroh-blobs`
range-based set reconciliation over a namespace derived from the `agora4`
invite secret, with a strict prefix download policy (`ban/`, `receipt/`,
`attest/`, `observer/`, `pipeline/`), a 16 KiB per-entry size cap, and pure
Sans-I/O CRDT state machines. Invite possession does not establish independent
voter identities.

Frames contain at most 524,288 values. FP24 uses round-to-nearest-even with
15 mantissa bits. FP32 is lossless. Split encoding compresses only exponents
with Zstd when smaller. The library's raw encoding is little-endian IEEE
FP32 or the top 24 rounded bits. Reduction uses f64 scratch and a checked
integer denominator before quantizing the quotient. A process-wide 32 MiB
reservation covers active tensor and codec work, including two CPU jobs.
The 4 MiB accumulator lane permits one maximum-size reducer at a time.
Snapshots, result slots, device indices, preimages, QUIC windows, connection
state and allocator overhead are separate. The bound is independent of the
number of peers. Measure process RSS separately.

Discovery expires at 30 seconds. The normal sender timeout is one third of
the round budget capped at 30 seconds. Responses have up to twice that
window. A single hard deadline includes snapshot and transfer work.
Completed chunks survive remote failure. Cancellation before commit restores
credit. Training drains outstanding work before final validation and may
try one extra exchange for unsynced work. Retirement via `leave_at` skips the
extra attempt. Fatal numerical errors prevent publication.

`bytes_sent` counts completed contribution and mean payloads only. Compare
it with the FP32 bytes for the same writes. Framing and partial writes are
separate. Final validation and the checkpoint describe the same frozen
version. A same-directory temporary is flushed, synced and reloaded before
unique no-clobber publication. A directory sync failure reports the already
published path. Expect about 1.10 GB per saved checkpoint. Disk load accepts
verified BF16 or FP32 and starts a new optimizer. The library also supports
transactional manifest-bound weight transfer in 526 frames through a
private FP32 spool and fresh replacement store.

## Verification

Run the standard gates from this directory with the environment above.

```sh
cargo fmt --all --check
cargo clippy --all-targets --all-features --offline -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --offline --no-deps --document-private-items
cargo test --offline --lib --bins --test matchmaking_and_all_reduce --test training --test simulation
cargo test --offline --doc
cargo test --offline --features test-hooks --test elastic -- --test-threads=1
cargo test --offline --lib published_checkpoint -- --ignored
cargo test --offline --test training -- --ignored
```

`tests/simulation.rs` runs virtual-time Deterministic Simulation Testing (DST)
over the exact production `elect`, `execute`, `ByteBudget`, `ProgressTable`,
`StageSchedule`, `SentinelGate`, and `BanTable` using seeded PRNG streams and
inline CPU execution. Replay uses a paused, single-thread Tokio runtime.
`SIM_SEED=<u64>` selects one randomized chaos seed. Regression tests also
compare fixed-seed traces in fresh processes and exercise active upload
faults, cancellation, expiry and shared reducer admission. Each simulated
node has its own 32 MiB pool by default. `SimNetwork::add_node_with_budget`
accepts a `SharedBudget` for nodes in one simulated process.

Simulated gossip uses explicit heartbeats and synchronous delivery with
seeded loss and partitions. Expiry runs independently. The simulator
models per-stream flow control and acknowledges FIN at delivery. It omits
packet retransmission, connection-wide QUIC windows, gossip signatures
and mesh formation. `tests/elastic.rs` checks the shared stream contract
against real Iroh loopback and exercises signed gossip. The `test-hooks`
feature enables fault barriers and cancellation tests. Loopback timing
does not predict internet throughput.

## Architecture and references

See [arch/](arch/README.md) for the Architecture Decision Records covering
consensus-free SPARTA, FP24/FP32 ZipNN compression, zero-cache streaming
Parquet, GPU ownership, SENTINEL ban voting, and the three-role roadmap.

### References

- **OLMicro 275M Base:** AI2 hybrid gated-delta / full-attention decoder —
  [allenai/olmicro-275m-base](https://huggingface.co/allenai/olmicro-275m-base)
- **SPARTA:** Sparse Asynchronous Parameter Averaging for decentralized
  training (basis for per-tensor rotating partition averaging and delayed
  corrections) — [Python Agora](../agora_server/src/agora_server)
- **ZipNN:** Lossless / exponent-split floating-point compression for neural
  network weights — [ZipNN](https://arxiv.org/abs/2411.05239)
- **SENTINEL:** H. Mohaghegh Dolatabadi et al., *SENTINEL: Stagewise Integrity
  Verification for Pipeline Parallel Decentralized Training* (2026) —
  [arXiv:2603.03592v1](https://arxiv.org/html/2603.03592v1)
- **Iroh & iroh-gossip:** Peer-to-peer QUIC transport, NAT traversal, and
  topic-scoped gossip — [iroh.computer](https://www.iroh.computer/)
