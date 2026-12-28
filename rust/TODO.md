# Rust Agora TODO & Research Backlog

## 1. Gradient Spikes, Data Provenance & CRDT Coordination
- **Reference:** [Scaling Marin's Open LLM Pre-Training — Closing Q&A](https://openathena.ai/blog/scaling-marins-open-llm-pre-training/#closing-qa)
- **Core insight (Will Held / Marin):**
  - At scale, healthy pretraining moves **smoothly and slowly**: eventual consistency via CRDTs over the mandatory cluster-wide gossip topic (`agora-v4 org`) is sufficient for coordination (peer bans, post-SENTINEL work ledger, and optional bad-document quarantine), while **fast sudden movements** signal either a Byzantine peer or a bad/contaminated training document.
  - Because `data.rs` already has a deterministic Parquet data loader (`corpus_id`, `producer_seed`, `epoch`, physical row index), any sudden **hard gradient spike** (upward) or **sudden downward loss spike** (contaminated/memorized document slipping past filtering) can immediately be traced to the exact `(shard, physical_row)` window trained on in the last few steps.
  - Gradual unexpected growth across many steps points to architecture/optimizer dynamics (e.g., embedding / `lm_head` norm drift) rather than a single bad step.
- **Concrete items to implement:**
  - Record exact `(shard, physical_row)` provenance for every `HostBatch` window in `data.rs` so spike logs immediately print which document(s) triggered an upward grad-norm spike or downward loss-drop anomaly.
  - Add a local pre-commit **spike guard** (upward grad-norm spike + downward loss-drop detector) alongside `checked_clip_and_step` so honest peers skip/log bad batches locally *before* they propagate into SPARTA weights (preventing false SENTINEL accusations against honest peers).
  - Track per-component norm telemetry (embeddings, DeltaNet blocks, full-attention blocks, `lm_head`) over rounds so Observers can spot slow architectural growth distinct from hard single-step spikes.
  - Explore an optional G-Set **Data Quarantine CRDT** on `agora-v4 org` so quorum-flagged poisoned `(corpus_id, physical_row)` documents can be skipped cluster-wide without consensus.

## 2. OLMicro Intermediate Checkpoints (`allenai/olmicro`)
- **Reference:** [github.com/allenai/olmicro](https://github.com/allenai/olmicro) (`allenai/olmicro-275m-base` publishes ~1,707 intermediate checkpoints across `stage1-stepNNNNNNN`, `stage2-...`, and `stage3-...` branches, plus full `olmo-core` optimizer states).
- **Task:**
  - Support an optional `--revision <git-branch-or-commit>` on `agora-server fetch` (with manifest/SHA-256 pinning) so continued pretraining can start from an un-annealed **Stage 1** intermediate checkpoint rather than only the final Stage 3 annealed `main` checkpoint.
  - Optionally support importing `olmo-core` optimizer state when resuming from a specific step.

## 3. Replace Custom Org Replay with `iroh-docs` + Post-SENTINEL Contribution Ledger ✅ (Slice 2A Done)
- **Implemented:** `iroh-docs = "0.101"` + `iroh-blobs = "0.103"` + `iroh-gossip = "0.101"` behind `Organization` (`src/net/transport/org_doc.rs`) feeding pure Sans-I/O `BanTable` and `WorkLedger` (`src/net/protocol/ledger.rs`), covering `ban/<target>`, `receipt/<run>/<stage>/<round>/<group>/<start>-<end>`, and `attest/<run>/<stage>/<round>/<group>/<reducer>` with prefix `DownloadPolicy` and 16 KiB entry cap.
- **Next keys on the same org doc (Phases 2B/2C):**
  - `quarantine/<corpus>/<row>` — optional quorum-flagged poisoned/contaminated document rows
  - `observer/<peer>` — Phase 2 Full Observer directory & checkpoint watermarks
  - Optional persistent `Docs::persistent` + `FsStore` mode for long-running Observers.

## 4. Remaining Hardening & Phase 2/3 Roadmap
- **Astra review follow-ups (remaining P1/P2):**
  - Partition `SentinelGate` baselines by parameter/scale class and decay strikes on explicit round boundaries (P1.9).
  - Unify malformed-payload handling and expose `Monitor`-mode anomaly metrics/distributions (P1.8).
  - Add versioned organization policy / voter epoch metadata (P1.7).
- **Phase 2B (Done):** Model-agnostic `ModelSpec` / `PipelineSpec` / `StageModule` split, independent per-stage `StageHost`, global multi-stage gradient clipping, header-driven selective safetensors loading, `RunDescriptorV3`, and `ToyCausalLm` proof of zero OLMicro coupling (see `arch/006-model-agnostic-stages.md`).
- **Phase 2C (Done):** Multi-topic `stage-k` subscriptions on one `Transport`, paced per-chunk accumulator SPARTA averaging across `0..S` stages (P1.15), per-stage virtual-time expiry DST (P1.12), CPU-only **Full Observer** (`agora-server observe` / `plan`) with `FollowOpen` pull streams, incremental CPU freeze, `observer/<peer>` CRDT on `iroh-docs` with protected blob GC, and streaming `agora/boundary/2` checkpoint bootstrap (see `arch/007-multi-stage-observer.md`).
- **Phase 3 (Done):** **Partial Trainers** (`--stage K`), `pipeline/<peer>` discovery on `iroh-docs`, stateless `agora/pipeline/1` forward/backward/clip/commit RPCs, bounded activation leases & SPARTA mutation fencing, `PipelineSentinel` activation/gradient gating, frozen-CPU **Full Trainer fallback** (`--serve-fallback`), single-stage Observer bootstrap, and mixed `--local --local-roles` supervision (see `arch/008-partial-trainers.md`).
