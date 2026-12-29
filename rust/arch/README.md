# Rust Agora Architecture Decisions

This directory documents the core architectural decisions behind the Rust
`agora-server` implementation, why alternatives were rejected, and how Phase 1
evolves cleanly into Phase 2 (Full Observer + multi-topic directory) and Phase 3
(Partial Trainers / pipeline parallelism).

## Decision Index

| ADR | Topic | Status |
| --- | --- | --- |
| [001-consensus-free-sparta.md](001-consensus-free-sparta.md) | Consensus-free ephemeral matchmaking, partitioned AllReduce, and SPARTA Partition v2 | Implemented (Phase 1) |
| [002-wire-codec-and-precision.md](002-wire-codec-and-precision.md) | FP32 masters, chunked FP32 cross-entropy, and ZipNN `ExpSplitZstd` (`fp24` / `fp32`) | Implemented (Phase 1) |
| [003-streaming-parquet-and-gpu.md](003-streaming-parquet-and-gpu.md) | Zero-cache multi-threaded Parquet streaming, `ModelOwner` GPU thread, and safe AdamW/saves | Implemented (Phase 1) |
| [004-sentinel-and-org-ban-voting.md](004-sentinel-and-org-ban-voting.md) | SENTINEL anomaly gating (`arXiv:2603.03592v1`) and eventually consistent org-topic ban voting | Implemented (Phase 1) |
| [005-multi-role-topology.md](005-multi-role-topology.md) | Three-role topology (`Full Observer`, `Full Trainer`, `Partial Trainer`), multi-topic gossip, and 526-frame streaming checkpoints | Foundation in Phase 1; Observer/Partial in Phases 2–3 |
| [006-model-agnostic-stages.md](006-model-agnostic-stages.md) | Model-agnostic `ModelSpec`, `PipelineSpec`, `StageModule`, per-stage `StageHost`, and selective checkpoints | Implemented (Slice 2B) |
| [007-multi-stage-observer.md](007-multi-stage-observer.md) | Concurrent stage sessions, CPU Full Observers, streaming checkpoint bootstrap and verification plan | Implemented (Slice 2C) |
| [008-partial-trainers.md](008-partial-trainers.md) | Partial Trainers, stateless `agora/pipeline/1` RPCs, bounded activation leases, Full fallback, and pipeline SENTINEL | Implemented (Phase 3) |
| [009-olmicro-intermediate-checkpoints.md](009-olmicro-intermediate-checkpoints.md) | Verified OLMicro intermediate weights, initial checkpoint identity and fresh AdamW state | Implemented |
| [010-persistent-iroh-docs.md](010-persistent-iroh-docs.md) | Persistent `iroh-docs` and `FsStore` for long-running Observers | Implemented |
| [011-spike-guard-provenance-recovery.md](011-spike-guard-provenance-recovery.md) | Gradient/loss spike guard, deterministic data provenance, document quarantine, and tiered worker self-recovery | Implemented |
| [012-earned-trust-reputation-and-resilience.md](012-earned-trust-reputation-and-resilience.md) | BitTorrent/GossipSub-inspired earned trust, local peer scoring, capped permuted allocation, signed semantic commitments, and Endgame failover (`agora/sparta/3`) | In Progress (Wave 1) |

## Phased Roadmap

- **Phase 1 (Done):** Single-stage Full Trainers over Iroh QUIC (`agora/sparta/2`) + signed gossip (`agora-v4 stage 0`), FP32 masters on CPU/MPS/CUDA, multi-threaded streaming Parquet, 526-frame `Boundary` checkpoint primitives, SENTINEL + G-Set CRDT ban voting, decoupled capability traits (`StreamTransport` / `Membership` / `CpuExecutor` / `Organization` / `PeerNet`), and a virtual-time Deterministic Simulation Testing (DST) harness (`src/net/sim.rs`, `tests/simulation.rs`).
- **Phase 2A (Done):** `iroh-docs` + `iroh-blobs` organization replication behind `Organization`, pure Sans-I/O post-SENTINEL `WorkLedger` CRDT, and optional in-process `iroh-relay` server (`serve_relay`) with live ban access control.
- **Phase 2B (Done):** Model-agnostic `ModelSpec` / `PipelineSpec` / `StageModule` split, independent per-stage `StageHost` (`VarStore` + `AdamW` + `Sparta`), global multi-stage gradient clipping, header-driven selective safetensors loading, `RunDescriptorV3` (preserving `RunDescriptorV2` for `S=1` OLMicro), and `ToyCausalLm` proof of zero OLMicro coupling.
- **Phase 2C (Done):** Multi-topic `stage-k` subscriptions on one `Transport`, paced per-chunk accumulator SPARTA averaging across `0..S` stages without cross-stage barriers, CPU-only **Full Observer** (`agora-server observe` + `agora-server plan` + `RunPlanV1`) with zero-weight `FollowOpen` pull streams, incremental version-coherent CPU freeze, `observer/<peer>` CRDT on `iroh-docs` with protected blob GC, and streaming `agora/boundary/2` checkpoint bootstrap.
- **Phase 3 (Done):** **Partial Trainers** (`agora-server train --stage K`), `pipeline/<peer>` discovery on `iroh-docs`, stateless bidirectional `agora/pipeline/1` forward/backward/clip/commit streams, 14-lane 32 MiB process `ByteBudget`, owner-thread `StageWorker` activation checkpointing & SPARTA mutation fencing, `PipelineSentinel` activation/gradient gating + org ban voting, frozen-CPU **Full Trainer fallback** (`--serve-fallback`), single-stage Observer bootstrap, and mixed `--local --local-roles` supervision (see `arch/008-partial-trainers.md`).
