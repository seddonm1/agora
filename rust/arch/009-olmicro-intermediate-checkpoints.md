# ADR 009 — OLMicro intermediate checkpoints

**Accepted & Implemented** · [Backlog item 2](../TODO.md) · Paths relative to `rust/`

An explicit revision selects the **initial full weights** for a new Agora run.
Keep the compiled model, tokenizer, pipeline, optimizer policy and protocol
unchanged. Fetch verifies provenance. The existing loader verifies the bytes
each participant actually consumes.

## CLI and ownership

```text
agora-server fetch [--model MODEL] [--model-dir DIR]
                   [--revision <git-branch-or-commit> [--weights-sha256 <hex>]]
agora-server {plan,train,observe} ... [--weights <FILE>]
```

- **No revision** calls today's `src/cli/fetch.rs::model(dir)` unchanged.
  Keep all four names, paths, checks, output, retry/deadline behavior and
  network-free cache hits. [`arguments::REVISION`](../src/models/olmicro/arguments.rs)
  stays `bba704d4cb1889a68ca89cc97054313df4c48edc` (`stage1-step0081000`).
  [`SHA256SUMS`](../src/models/olmicro/SHA256SUMS) stays the authority.
  No sidecar or new HTTP requirement for this mode.
- **Explicit revision**, including the pinned commit, always uses separate
  storage. Omit `--out-weights`. With `C` the resolved lowercase commit and
  `R` the lowercase SHA-256 of the exact requested ASCII spelling, publish
  `DIR/checkpoints/<C>.safetensors` and `DIR/checkpoints/<C>.<R>.json`.
  Aliases share bytes and retain separate provenance. A moved branch gets a
  new path. No raw ref, server filename or mutable “latest” link enters a path.
  On success print `weights=`, `manifest=`, `resolved_commit=` and
  `weights_sha256=` on separate lines. Explicit fetches require network
  access for resolution and ABI checks, even on a cache hit.
- In [`src/cli/mod.rs`](../src/cli/mod.rs), flatten generic Clap
  `FetchOptions { revision: Option<String>, weights_sha256: Option<Digest> }`
  into `Cli::Fetch`. Use `ModelId::default()`, `requires = "revision"` and
  `descriptor::parse_hex_digest` (64 lowercase hex digits). Pass options to
  [`src/cli/catalog.rs`](../src/cli/catalog.rs) via
  `ModelId::fetch(self, dir: &Path, opts: FetchOptions)`. Dispatch explicit
  revisions to `fetch::intermediate`. Reject revision options for `test-hooks`
  Toy before creating a fixture.
- **CLI gap** — `weights` currently exists only in trainer and Observer JSON
  and the corresponding config structs. Add `#[arg(long, value_name = "FILE")]`
  `weights: Option<PathBuf>` to `PlanArgs`, `TrainArgs` and `ObserveArgs`.
  Resolve each with `self.weights.or(file.weights)`. Add `weights` to
  `--worker` conflicts. Keep fetch flags out of training configs and the library.

Example after implementation, using the default model directory and a trusted
`EXPECTED_SHA256`. Set `W` to the path printed as `weights=`. For a two-stage
run, `train.json` can contain just `{"pipeline_stages":2}`.

```sh
agora-server fetch --revision stage1-step0100000 --weights-sha256 "$EXPECTED_SHA256"
agora-server plan --config train.json --data data --weights "$W" --out plan.json
agora-server train --config train.json --data data --weights "$W" --stage 0 --run-plan plan.json
agora-server train --stage 1 --run-plan plan.json --weights "$W" --join @invite
agora-server observe --run-plan plan.json --weights "$W" --join @invite
```

Run the participants separately. Save the stage-0 ticket in `invite`. A Full Trainer can
use `train --config train.json --data data --weights "$W"`. With a custom
directory, set `model_dir` in each applicable JSON config.

## Resolve once and verify every input

Keep repository policy, curl and manifest handling in
[`src/cli/fetch.rs`](../src/cli/fetch.rs). Define private types
`enum Revision { Branch(String), Commit(String) }` and
`struct Resolved { commit: String, weights_sha256: Digest }`. Use the fixed prefix
`https://huggingface.co/allenai/olmicro-275m-base/resolve`.
[AI2 publishes checkpoint branches](https://huggingface.co/allenai/olmicro-275m-base#checkpoints).
Do not list or hard-code steps.

1. **Parse before I/O.** `Revision::parse` accepts a full 40-digit lowercase
   hex commit or a single branch matching ASCII
   `[A-Za-z0-9][A-Za-z0-9._-]{0,127}` over the entire input. Reserve all-hex
   strings for commits. Reject `HEAD`, `..` anywhere, trailing dot and
   `.lock` suffix. Never trim, decode or expand input. This rejects slash,
   backslash, percent escapes, flag prefixes, whitespace, controls, Unicode,
   URL delimiters and Git expressions. Use the same commit parser for headers.
   Append the revision and a fixed filename as separate segments
   using `url::Url` and `PathSegmentsMut::push`. The serializer handles percent
   encoding once. Add `url` 2.5.9 directly to `Cargo.toml` and refresh
   `Cargo.lock` offline (already transitive).
2. **Resolve.** HEAD `/<requested>/model.safetensors` without following
   redirects. Accept 200 or a 301/302/303/307/308 with `Location`.
   Read the Hub's [commit and linked object headers](https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/file_download.py)
   on that response. Require `X-Repo-Commit` for a branch. For a commit use the
   input and require equality if the header exists. A missing branch commit
   fails with guidance to pass a full commit. Every GET now uses **only C**.
3. **Establish an expected SHA-256 before downloading weights.** Collect the
   CLI pin, HEAD `X-Linked-Etag` (bare or one pair of double quotes around
   64 hex digits, normalized to lowercase) and, if `C == REVISION`,
   `arguments::pinned_digest("model.safetensors")`. Require at least one and
   agreement among all. If missing, request `--weights-sha256`. A commit,
   [ordinary ETag](https://huggingface.co/docs/huggingface_hub/en/package_reference/file_download#huggingface_hub.hf_hub_url),
   Xet identifier or local manifest cannot supply this pin. Hub-only verification
   trusts the Hub over TLS. An independently obtained CLI pin also constrains
   the Hub. Reproduce a selection with the exact commit and digest.
4. **Prove ABI compatibility.** GET `config.json`, `tokenizer.json` and
   `tokenizer_config.json` in that order at C, even when DIR already has
   valid copies. Check the downloaded bytes and each existing local copy with
   `arguments::verify(name, file)`. Stage downloads privately. Stop before any
   weights GET on failure. Report C, filename and mismatch. This rejects the 64k
   Stage 3 config, including through `main` or a commit, and even formatting
   drift. Stage 2 passes only on exact equality. Preserve the 8,192 limit.
   `Olmicro::verify_assets` alone checks only the local config and tokenizer.
5. **Verify the full checkpoint** using the shared scanner below, whether
   already installed, just downloaded from `/<C>/model.safetensors`, or won
   by another fetch. Require its digest to equal the expected SHA-256.

### Bounded HTTP

Spawn [curl](https://curl.se/docs/manpage.html) with `tokio::process::Command`,
one argument per token, no shell or user-supplied endpoint. For explicit
revisions start with `--disable` to ignore curlrc, then `--globoff --fail
--silent --show-error --proto =https --proto-redir =https
--suppress-connect-headers --connect-timeout 10 --max-time 300`.
Add `--head` for resolution or `--location --max-redirs 5 --dump-header <private-temp>`
for GET. End with `--` and one URL. Never log signed redirects or raw headers.

- Bound HEAD output and parsed GET headers to 64 KiB per request. Parse
  separate HTTP status blocks, skipping 1xx, retaining the first origin
  response even when the final CDN 200 lacks metadata. Require final GET 200.
  Match names case-insensitively, trim HTTP space/tab only, reject malformed,
  folded, duplicate (within a block) or conflicting identity headers. Require
  any reported commit to match C and any weights `X-Linked-Etag` to match
  the expected digest. Later hops can never provide a missing pin.
- Stream GET stdout into a same-directory `NamedTempFile` through a
  `limit + 1` reader. Reject overflow even without Content-Length. Use 16 MiB
  per JSON and 1,120,000,000 bytes for weights (covers 8 + 16 MiB header +
  4 × 275,493,760). Use `tokio::io::copy` and `tokio::fs::File::from_std`
  on a reopened handle, enabling Tokio's `fs` feature in `Cargo.toml`. Flush before reopening.
  Run the CPU scan via `spawn_blocking`.
- Keep `kill_on_drop(true)` and a 610 s overall deadline per resource covering
  pipe drain and wait. Kill and reap on overflow, write error or timeout.
  Retry transient failures at most twice within the deadline, with fresh
  header and body temporaries. Never concatenate attempts or retry validation
  failures. Require successful process exit.

## One safetensors validator

In [`src/models/checkpoint.rs`](../src/models/checkpoint.rs) expose one generic
`pub fn verify_full(file: File, pipeline: &Pipeline) -> Result<Digest>`.
Start at offset zero. Factor the existing `load` path into shared header/schema
checks and a payload loop taking optional destinations. Preserve stage metadata
checks, device copies and base pin enforcement in the loading path.

- Call `parse_header` with the same SHA-256 state used for the payload. Require
  absent or `full` `agora.scope`, unique names, exact count and shape across
  all `pipeline.stages()`, checked sizes, contiguous offsets and exact EOF.
  Normal HF metadata such as `format=pt` remains valid.
- Reuse `dtype_elem_bytes` and `validate_raw_finite` on every chunk, including
  unselected tensors. Accept only BF16 or F32 per tensor. Hash the original
  length prefix, padded header and payload once. Cap the header at 16 MiB
  and scratch at 524,288 elements (2 MiB maximum). With no destinations,
  build no stages, tensors, optimizers or `VarStore`s.
- Only the fetch caller selects `Olmicro.pipeline(&Split::default())?`.
  [The schema](../src/models/olmicro/schema.rs) supplies all 192 parameters
  (275,493,760 scalars). Do not duplicate this table or call
  `ModelSpec::load` during fetch.

## Publication and recovery

Assume an operator-controlled directory with cooperating fetch processes.
Use `symlink_metadata` to reject symlinked `checkpoints` and non-regular
file targets, including dangling links. Treat only `NotFound` as absent. Never open
a final path for writing. The explicit path never reads, creates or replaces
`DIR/model.safetensors`, even when it is absent. Install the three verified
JSON files at the usual DIR paths so a fresh directory works with `--weights`.

Define `CheckpointManifestV1` in `src/cli/fetch.rs` with
`Serialize, Deserialize, Eq, PartialEq` and `#[serde(deny_unknown_fields)]`.
Limit JSON to 4 KiB. Require exactly these fields, with no paths or timestamps.

| Field | Value |
| --- | --- |
| `version` | Integer 1 |
| `repo` | `allenai/olmicro-275m-base` |
| `requested_revision`, `resolved_commit` | Validated input and C |
| `weights_sha256` | Verified whole-file SHA-256 |
| `config_sha256`, `tokenizer_sha256`, `tokenizer_config_sha256` | Corresponding verified `arguments::pinned_digest` values |

Store `version` as `u8` and the other fields as `String`.
Use lowercase hex strings for digests via `descriptor::format_hex_digest`.
Build the expected record from verified inputs. Compare all fields on read.

1. Check existing targets before publication. For each missing file, verify
   the temporary, flush and `sync_all`, then use `persist_noclobber`. On
   `AlreadyExists`, reopen and fully verify the winner by the same rules.
   Factor the no-clobber match out of `publish` so the revision callback
   receives `&Path` and checks the file type **before** opening the winner.
   Preserve the default callback. Sync containing directories on Unix,
   including after creating `checkpoints/`.
2. Publish assets and weights before the manifest. Write, reopen and validate
   the temporary JSON, then publish it last. Report success only after the
   final sync. On sync failure name any published path and report uncertain
   durability. Drop private temporaries on error. Never roll back shared files.
3. A matching pair still requires fresh resolution, remote ABI checks,
   verification of local assets and a full local scan. Skip the weights GET.
   A valid orphan weights file can acquire a missing manifest after those
   checks. A manifest without weights, an invalid file or any disagreement
   fails closed without replacement. Recheck weights after observing a
   manifest to avoid a stale absence during a race. The manifest is an
   atomic completion record. Each file publishes independently. On filesystems
   where [`persist_noclobber`](https://docs.rs/tempfile/latest/tempfile/struct.NamedTempFile.html#method.persist_noclobber)
   uses link then unlink, a crash may also leave a private temporary name.
   Never treat that name as an installed file.

## Run identity and startup

`Some(weights)` maps to `CheckpointSource::Full(path)` at every role.
`None` selects `Base` for local loads. The loader enforces the base pin for a Full
path equal to `assets.base_weights_path()`. That comparison is lexical and
cannot provide filesystem isolation. Keep the separate storage rule.

| Existing path | Effect |
| --- | --- |
| `catalog.rs::write_plan` | Verifies local assets, loads the full checkpoint on CPU, then takes `source.full_source_sha256` for `RunPlanV1.initial_weights_sha256`. Budget for FP32 masters here. |
| `catalog.rs::{expected_identity,build_plan}` | Hash the supplied file for local supervision. These hashes alone do not validate a checkpoint. Mixed workers already inherit `cfg.weights` in `src/cli/local.rs`. |
| [`owner.rs`](../src/core/server/owner.rs) `load_trainer`, `load_observer`, `load_hosts` | Full and fallback trainers prehash the file. Observers verify the mandatory plan and load on CPU. Every normal load compares the consumed full SHA to the plan before building host optimizers. Ordinary Full CLI runs cannot import `--run-plan`. |
| `owner.rs::load_partial` | Use the same full file with `LoadScope::Stage(k)`. Hash and validate every byte, allocate only k. A standalone stage file lacks full lineage. Stage 0 uses the corpus and can derive a plan. Downstream stages require `--run-plan` and forbid data. [`partial.rs`](../src/core/server/partial.rs) rejects weights with Observer bootstrap for Partial and FullFallback. Pristine Partial bootstrap requires a plan and skips local weights. |

Keep [`ModelMetadata`](../src/models/spec.rs), `legacy_v2_tag` and
[`descriptor.rs`](../src/core/server/descriptor.rs) unchanged. V2 binds the
compiled revision and initial SHA. V3 binds the static metadata digest,
pipeline, layouts and initial SHA. For fixed settings and corpus, identical
bytes through different refs produce identical run IDs. Different bytes
change the run ID while leaving metadata, pipeline and layouts intact.

The loader accepts compatible full checkpoints and ignores sidecars.
Protect the installed files and compare the exported plan's
`initial_weights_sha256` with the trusted pin before sharing it. A valid
replacement before planning could otherwise start a different run.

## Optimizer decision

Start fresh per-stage `nn::AdamW::default()` at the configured learning rate.
Observers have no optimizer. Exclude the [separate olmo-core training buckets](https://github.com/allenai/olmicro#models),
Python helpers, DCP `.metadata`, `.distcp` and `.pt` imports.
[PyTorch's DCP reader](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/distributed/checkpoint/filesystem.py#L855-L859)
unpickles metadata. [Untrusted pickle can execute code](https://docs.python.org/3/library/pickle.html).
The Rust/tch LibTorch C++ API supplies no safe equivalent for this Python
state graph and distributed shard mapping.

SPARTA averages parameters. Moments, bias-correction counters and data
position are local. Even safetensors moments would need explicit parameter
mapping, groups, step semantics, initialization on every role and a versioned
policy binding the state to run identity. Defer any warm-start to a separate
ADR. This feature restores neither upstream step nor training trajectory.

## Offline acceptance tests

Use temporary directories and per-test injection. No Hub or model download.
Pass a `&Pipeline`, three pins and an ABI verifier to the private installer.
Production supplies `arguments::verify` and the compiled pins. Allow HTTP
loopback only under `#[cfg(test)]`. Never expose an endpoint override in the
CLI or environment.

| Location | Cases and assertions |
| --- | --- |
| `src/cli/mod.rs`, `src/cli/catalog.rs` | Accept default, branch, commit and pin. Reject duplicate flags, pin without revision, 63/65 digits, nonhex, uppercase pins, Toy revision and `--worker --weights`. Check CLI over JSON over None for all three consumers, including direct stages. |
| `src/cli/fetch.rs` default mode | Assert fixed commit and four `files()` entries, existing `verified=` output and no sidecar. Check caller dispatch without curl. With the optional local assets, run plain `fetch` against a populated directory with curl unavailable. Keep `concurrent_install_verifies_winner` and `fetch_deadline_reaps_curl`. |
| `src/cli/fetch.rs` unit tests | Accept `main`, stage endpoints, safe dotted branch and full commit. Reject empty, 129 bytes, short SHA, `--revision=--output`, `../x`, `a/b`, backslash, `%2F`, `?`, `#`, braces, CR/LF, NUL, spaces and Unicode before I/O. Assert exact argv, single URL after `--`, HTTPS-only redirects and fixed filenames. |
| `src/cli/fetch.rs` loopback | Inject private test-only origin, tiny pipeline and three fixture pins into the internal fetch function. Run real curl against `std::net::TcpListener` on `127.0.0.1:0` with `--noproxy '*'`. Script HEAD 302 with mixed-case headers, then commit-only GETs and redirect to a headerless 200. Move the branch after HEAD. Assert only C on the three asset GETs and one weights GET. Refetch the moved branch and assert a new path. |
| Same harness, failures | Accept pin only, linked SHA only, both agreeing, and commit input without a commit header. Reject missing proof, missing branch commit, weak/duplicate/malformed headers, conflicting commit or SHA, incorrect body, redirect loop, 404, truncation, oversize, timeout and failed child. Mutate each remote JSON with valid local copies. Assert zero weights GETs and no publication on ABI mismatch. Exercise a retry after a partial body and verify that it uses fresh temporaries. |
| Same harness, storage | Empty DIR, sentinel base, explicit pinned revision, branch/commit aliases, refetch without a weights GET, changed pin, corrupt local JSON, weights or sidecar, wrong repo/ref/commit/digests/version, oversize or duplicate/unknown/missing fields, symlinks, both orphan cases. Race two publishers and inject an invalid winner at each target. Fail before manifest publish, retry, check unchanged base and winners, complete JSON and no leaked temps. |
| `src/models/checkpoint.rs`, `src/models/olmicro/mod.rs` | Tiny mixed BF16/F32 fixture, padded header, chunk boundary and independent SHA. Match full and selective loads. Verify zero stage builds during scanning. Reject missing/extra/duplicate names, wrong shape, stage scope, bad dtype/offsets, trailing bytes and NaN/±Inf in either dtype including a skipped stage. Check all 192 names and shapes using a generated header and a sparse file of the declared length in the shared header check. |
| `tests/training.rs` with `test-hooks` | Extend the two-stage Toy plan and mixed-role fixtures with a distinct finite full checkpoint. Assert the plan SHA, Full/Partial/Observer agreement and rejection of a different valid file against the plan. Test downstream data/plan and bootstrap exclusions. |
| `src/core/server/descriptor.rs` and `src/models/olmicro/mod.rs` tests | Keep `v2_legacy_and_v3_pipeline_goldens_match` and `olmicro_metadata_pipeline_and_stage_layout_goldens` byte-identical. Add same/different initial SHA assertions for S=1 and S=2. |

Run from `rust/` with the [documented LibTorch environment](../README.md#a-two-worker-smoke-run).

```sh
cargo test --locked --offline --lib --bins
cargo test --locked --offline --features test-hooks --lib --bins --test training -- --test-threads=1
```

With the pinned model already installed, also run
`cargo test --locked --offline --lib published_checkpoint -- --ignored`
and compare the scanner digest with the compiled base pin in that test.
