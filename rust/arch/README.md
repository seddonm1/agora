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

## Phased Roadmap

- **Phase 1 (Current):** Single-stage Full Trainers over Iroh QUIC (`agora/sparta/2`) + signed gossip (`agora-v4 stage 0` and `agora-v4 org`), FP32 masters on CPU/MPS/CUDA, multi-threaded streaming Parquet, 526-frame `Boundary` checkpoint primitives, SENTINEL + G-Set CRDT ban voting, decoupled capability traits (`StreamTransport` / `Membership` / `CpuExecutor` / `Organization` / `PeerNet`), and a virtual-time Deterministic Simulation Testing (DST) harness (`src/net/sim.rs`, `tests/simulation.rs`).
- **Phase 2 (Next):** `PipelineSpec`/`StageModule` trait split, multi-topic `stage-k` subscriptions, and CPU-only **Full Observer** nodes that track all stages and serve live streaming checkpoints to late joiners.
- **Phase 3 (Planned):** **Partial Trainers** hosting individual pipeline stages with stateless forward/backward QUIC RPCs, bounded VRAM activation leases, Full Trainer fallback routing, and SENTINEL gating directly on inter-stage activations and gradients.
