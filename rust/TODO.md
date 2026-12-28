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

## 3. Replace Custom Org Replay with `iroh-docs` + Post-SENTINEL Contribution Ledger
- **Goal:** Use battle-tested `iroh-docs` (multi-author signed KV store with range-based set reconciliation over `iroh-gossip` + `iroh-blobs`) behind the `Organization` capability trait instead of maintaining a hand-rolled org replay cache, covering:
  - `ban/<target_peer>` — SENTINEL accusations & quorum bans
  - `receipt/<run>/<stage>/<round>/<chunk>` — signed post-SENTINEL **Work Receipts** bound to `(run_id, stage_id, round, group_id, chunk_range, accepted_evidence_bitmap, accepted_weight_sum, reducer_id)` with reducer + receiver cross-attestation so neither senders nor rogue reducers can forge credit
  - `quarantine/<corpus>/<row>` — optional quorum-flagged poisoned/contaminated document rows
  - `observer/<peer>` — Phase 2 Full Observer directory & checkpoint watermarks
- **Dependency alignment verified:**
  - `iroh = "1.7.0"` + `iroh-docs = "0.101"` + `iroh-blobs = "0.103"` + `iroh-gossip = "0.101"` (all target `iroh ^1` and share a single `Endpoint` / `Router` / `Gossip` instance).
  - Keep strict `DownloadPolicy` / entry-size limits on the org doc and keep `BanTable` + ledger aggregation purely Sans-I/O so `tests/simulation.rs` stays virtual-time deterministic behind the `Organization` trait.

## 4. Remaining Hardening & Phase 2/3 Roadmap
- **Astra review follow-ups (remaining P1/P2):**
  - Partition `SentinelGate` baselines by parameter/scale class and decay strikes on explicit round boundaries (P1.9).
  - Unify malformed-payload handling and expose `Monitor`-mode anomaly metrics/distributions (P1.8).
  - Add versioned organization policy / voter epoch metadata (P1.7).
  - Add multi-stage shared `ByteBudget` contention tests in `tests/simulation.rs` (P1.15).
  - Schedule `ProgressTable::next_expiry` / `Event::Timer` expiry ticks inside `SimNetwork` (P1.12).
- **Phase 2 (Model-Agnostic Stages & Full Observer):**
  - Introduce generic `ModelSpec` / `PipelineSpec` / `StageModule` traits so the training loop, `ModelOwner`, SPARTA, checkpoints, and pipeline routing are **completely model-agnostic** — `Olmicro` (`src/models/olmicro/`) becomes just one pluggable implementation alongside future architectures (e.g., Llama / Qwen / custom transformers).
  - Multi-topic `stage-k` subscriptions and CPU-only **Full Observer** nodes serving live streaming checkpoints + `iroh-docs` ledger snapshots.
- **Phase 3:** **Partial Trainers** hosting individual pipeline stages with stateless forward/backward QUIC RPCs, bounded VRAM activation leases, and SENTINEL gating on inter-stage activations and gradients.
