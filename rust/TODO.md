# Rust Agora TODO & Research Backlog

## 0. Earned Trust, GossipSub v1.1 Peer Scoring & BitTorrent SPARTA Resilience (`agora/sparta/3`) 🚧 In Progress
- **Design:** [ADR 012](arch/012-earned-trust-reputation-and-resilience.md) (reviewed by Astra Max & Carbon, all 46 review findings reconciled; long-term economic settlement deferred to ADR 013).
- **Waves:**
  - **Wave 1:** Pure Sans-I/O GossipSub v1.1 local peer scoring & BitTorrent choking (`PeerScoreTable`), structural chunk-share caps, distinct `SlotIndex`/`GlobalChunkIndex` + keyed `BLAKE3` permutation, baseline-only `SentinelGate` calibration, and newcomer aggregation weight capping.
  - **Wave 2:** Canonical 326-byte SIMD `BLAKE3` + Ed25519 `ChunkCommitment v1`, single per-round `SnapshotMerkleRoot`, and permanent `Proof3` equivocation revocations.
  - **Wave 3:** Long-lived overlapping `AuthorityView` grants, modulo-ring single-namespace `iroh-docs` `/3` families, and ACI-verified bounded `ReputationWindow` / `WorkLedgerV3`.
  - **Wave 4:** Parallel multi-chunk Probationary trials, reusable witness corroboration, qualified voting, and diagnostic `r = 2` audits.
  - **Wave 5:** Executable Endgame backup failover state machine, `2-of-3` anchor resilience, Observer `WaitFinalized` integration, and full `/3` DST + live loopback matrix.

## 1. Gradient Spikes, Data Provenance & CRDT Coordination ✅ Done
- **Reference:** [Scaling Marin's Open LLM Pre-Training — Closing Q&A](https://openathena.ai/blog/scaling-marins-open-llm-pre-training/#closing-qa)
- **Implemented per [ADR 011](arch/011-spike-guard-provenance-recovery.md):**
  - Exact shard-local physical document provenance `(corpus_id, shard_idx, physical_row, epoch)` through multi-threaded Parquet tokenization, packing, shifted targets, and immutable `DocumentFilter` / `GuardedFeeder` (`src/data.rs`).
  - Pure Sans-I/O `SpikeGuard` (upward pre-clip grad spikes, sudden downward loss drops, non-finite & component parameter/moment/update ceilings), `ComponentDriftMonitor` (slow architectural drift warnings), `RecoveryController` (Tier 1 atomic reject + Tier 2 AdamW reset with LR warmup + Tier 3 weight healing + finite lifetime recovery budget), `PartitionCoverage`, and `LocalQuarantine` (`src/core/optimization/spike_guard.rs`, `src/core/server/recovery.rs`).
  - Transactional `GuardedAdamW` (`src/core/optimization/guarded_adamw.rs`) preserving byte-identical master/moment/step state on rejection, guarded `/2` Partial pipeline protocol (`agora/pipeline/2`), Observer CPU component-norm monitoring, Solo verified recovery checkpoint rollback, and clustered Tier 3 healing via trusted Observer `agora/boundary/2` checkpoints or receive-only SPARTA pull-only recovery (`src/core/server/healing.rs`).
  - Bounded G-Set `QuarantineTable` CRDT (`src/net/protocol/quarantine.rs`) replicated over the 6-prefix `iroh-docs` organization document (`quarantine/<corpus>/<shard>/<row>`) with lazy ban filtering, persistent restart survival, and CLI/JSON opt-in (`--spike-guard`, `--max-recoveries`, `--recovery-observer`, `--quarantine-quorum`, `--publish-quarantine`, `--component-norms`).

## 2. OLMicro Intermediate Checkpoints (`allenai/olmicro`) ✅ Done
- [AI2 lists 1,707 checkpoints across five model sizes](https://github.com/allenai/olmicro#models). The [275M model card](https://huggingface.co/allenai/olmicro-275m-base#checkpoints) lists 212 intermediate branches.
- Implemented per [ADR 009](arch/009-olmicro-intermediate-checkpoints.md): `agora-server fetch [--revision <branch-or-commit> [--weights-sha256 <hex>]]` resolves branches once via HEAD, proves ABI compatibility against `config.json` / `tokenizer.json` / `tokenizer_config.json` before downloading weights, runs streaming full-checkpoint verification (`checkpoint::verify_full`), and atomically publishes `checkpoints/<commit>.safetensors` + `checkpoints/<commit>.<req_sha256>.json` without touching the default Stage-1 midpoint (`stage1-step0081000`).
- Exposed `--weights <FILE>` on `plan`, `train`, and `observe` (CLI > JSON > default base), starting each trainer stage with fresh AdamW state (Python-pickled `olmo-core` DCP import explicitly excluded).

## 3. Replace Custom Org Replay with `iroh-docs` + Post-SENTINEL Contribution Ledger ✅ (Slice 2A + Persistent Mode Done)
- **Implemented:** `iroh-docs = "0.101"` + `iroh-blobs = "0.103"` + `iroh-gossip = "0.101"` behind `Organization` (`src/net/transport/org_doc.rs`) feeding pure Sans-I/O `BanTable`, `WorkLedger`, and `QuarantineTable` (`src/net/protocol/ledger.rs`, `src/net/protocol/quarantine.rs`), covering all 6 prefixes (`ban/`, `receipt/`, `attest/`, `observer/`, `pipeline/`, and `quarantine/`) with unified `DownloadPolicy` and 16 KiB entry cap.
- **Persistent Observer mode (Done per [ADR 010](arch/010-persistent-iroh-docs.md)):** Opt-in `--state-dir DIR` / `"org_state_dir"` on `agora-server observe` backed by `Docs::persistent` + `FsStore`, exclusive `DIR/LOCK`, stable `endpoint.key` / creator `seed.key` / strict `manifest.json`, offline signature-verified replay before admission, obsolete local service withdrawal, protected GC + disk/row quota guards, and ordered drain/flush/close shutdown.

## 4. Remaining Hardening & Phase 2/3 Roadmap
- **Astra review follow-ups (remaining P1/P2):**
  - Partition `SentinelGate` baselines by parameter/scale class and decay strikes on explicit round boundaries (P1.9).
  - Unify malformed-payload handling and expose `Monitor`-mode anomaly metrics/distributions (P1.8).
  - Add versioned organization policy / voter epoch metadata (P1.7).
- **Phase 2B (Done):** Model-agnostic `ModelSpec` / `PipelineSpec` / `StageModule` split, independent per-stage `StageHost`, global multi-stage gradient clipping, header-driven selective safetensors loading, `RunDescriptorV3`, and `ToyCausalLm` proof of zero OLMicro coupling (see `arch/006-model-agnostic-stages.md`).
- **Phase 2C (Done):** Multi-topic `stage-k` subscriptions on one `Transport`, paced per-chunk accumulator SPARTA averaging across `0..S` stages (P1.15), per-stage virtual-time expiry DST (P1.12), CPU-only **Full Observer** (`agora-server observe` / `plan`) with `FollowOpen` pull streams, incremental CPU freeze, `observer/<peer>` CRDT on `iroh-docs` with protected blob GC, and streaming `agora/boundary/2` checkpoint bootstrap (see `arch/007-multi-stage-observer.md`).
- **Phase 3 (Done):** **Partial Trainers** (`--stage K`), `pipeline/<peer>` discovery on `iroh-docs`, stateless `agora/pipeline/1` forward/backward/clip/commit RPCs, bounded activation leases & SPARTA mutation fencing, `PipelineSentinel` activation/gradient gating, frozen-CPU **Full Trainer fallback** (`--serve-fallback`), single-stage Observer bootstrap, and mixed `--local --local-roles` supervision (see `arch/008-partial-trainers.md`).
