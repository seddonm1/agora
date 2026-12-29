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

## 2. OLMicro Intermediate Checkpoints (`allenai/olmicro`) ✅ Done
- [AI2 lists 1,707 checkpoints across five model sizes](https://github.com/allenai/olmicro#models). The [275M model card](https://huggingface.co/allenai/olmicro-275m-base#checkpoints) lists 212 intermediate branches.
- Implemented per [ADR 009](arch/009-olmicro-intermediate-checkpoints.md): `agora-server fetch [--revision <branch-or-commit> [--weights-sha256 <hex>]]` resolves branches once via HEAD, proves ABI compatibility against `config.json` / `tokenizer.json` / `tokenizer_config.json` before downloading weights, runs streaming full-checkpoint verification (`checkpoint::verify_full`), and atomically publishes `checkpoints/<commit>.safetensors` + `checkpoints/<commit>.<req_sha256>.json` without touching the default Stage-1 midpoint (`stage1-step0081000`).
- Exposed `--weights <FILE>` on `plan`, `train`, and `observe` (CLI > JSON > default base), starting each trainer stage with fresh AdamW state (Python-pickled `olmo-core` DCP import explicitly excluded).

## 3. Replace Custom Org Replay with `iroh-docs` + Post-SENTINEL Contribution Ledger ✅ (Slice 2A + Persistent Mode Done)
- **Implemented:** `iroh-docs = "0.101"` + `iroh-blobs = "0.103"` + `iroh-gossip = "0.101"` behind `Organization` (`src/net/transport/org_doc.rs`) feeding pure Sans-I/O `BanTable` and `WorkLedger` (`src/net/protocol/ledger.rs`), covering `ban/<target>`, `receipt/<run>/<stage>/<round>/<group>/<start>-<end>`, `attest/<run>/<stage>/<round>/<group>/<reducer>`, `observer/<peer>`, and `pipeline/<peer>` with prefix `DownloadPolicy` and 16 KiB entry cap.
- **Persistent Observer mode (Done per [ADR 010](arch/010-persistent-iroh-docs.md)):** Opt-in `--state-dir DIR` / `"org_state_dir"` on `agora-server observe` backed by `Docs::persistent` + `FsStore`, exclusive `DIR/LOCK`, stable `endpoint.key` / creator `seed.key` / strict `manifest.json`, offline signature-verified replay before admission, obsolete local service withdrawal, protected GC + disk/row quota guards, and ordered drain/flush/close shutdown.
- **Remaining optional key:**
  - `quarantine/<corpus>/<row>` — optional quorum-flagged poisoned/contaminated document rows (Item 1).

## 4. Remaining Hardening & Phase 2/3 Roadmap
- **Astra review follow-ups (remaining P1/P2):**
  - Partition `SentinelGate` baselines by parameter/scale class and decay strikes on explicit round boundaries (P1.9).
  - Unify malformed-payload handling and expose `Monitor`-mode anomaly metrics/distributions (P1.8).
  - Add versioned organization policy / voter epoch metadata (P1.7).
- **Phase 2B (Done):** Model-agnostic `ModelSpec` / `PipelineSpec` / `StageModule` split, independent per-stage `StageHost`, global multi-stage gradient clipping, header-driven selective safetensors loading, `RunDescriptorV3`, and `ToyCausalLm` proof of zero OLMicro coupling (see `arch/006-model-agnostic-stages.md`).
- **Phase 2C (Done):** Multi-topic `stage-k` subscriptions on one `Transport`, paced per-chunk accumulator SPARTA averaging across `0..S` stages (P1.15), per-stage virtual-time expiry DST (P1.12), CPU-only **Full Observer** (`agora-server observe` / `plan`) with `FollowOpen` pull streams, incremental CPU freeze, `observer/<peer>` CRDT on `iroh-docs` with protected blob GC, and streaming `agora/boundary/2` checkpoint bootstrap (see `arch/007-multi-stage-observer.md`).
- **Phase 3 (Done):** **Partial Trainers** (`--stage K`), `pipeline/<peer>` discovery on `iroh-docs`, stateless `agora/pipeline/1` forward/backward/clip/commit RPCs, bounded activation leases & SPARTA mutation fencing, `PipelineSentinel` activation/gradient gating, frozen-CPU **Full Trainer fallback** (`--serve-fallback`), single-stage Observer bootstrap, and mixed `--local --local-roles` supervision (see `arch/008-partial-trainers.md`).
