# ADR 005: Three-Role Topology, Multi-Topic Gossip, and Streaming Checkpoints

## Context

Python Agora supports only Full Trainers (every node holds 100% of the model).
To allow resource-constrained GPUs to participate in training models larger than
single-GPU VRAM — and to provide clean checkpoint bootstrap without burdening
active trainers — the Rust v3 design introduces three interoperable node roles
under one shared `agora4` invite key.

## Decision

1. **Three roles:**
   - **Full Observer (Phase 2):** CPU-only node subscribed to `org` and all
     `stage-k` topics. Never trains and is excluded from matchmaking/AllReduce
     (`AveragingMode::Observer`), tracks live stage state, and serves verified
     full checkpoints to late joiners.
   - **Full Trainer (Phase 1+):** Holds all stages on a larger GPU, runs local
     forward/backward at full speed, averages each stage on `stage-k`, and in
     Phase 3 can act as a fallback peer for missing stages in Partial pipelines.
   - **Partial Trainer (Phase 3):** Holds one pipeline stage (`StageModule`),
     participates in `stage-k` SPARTA averaging only for its hosted stage, and
     forms stateless forward/backward microbatch chains (`Stage 0 -> ... -> S-1
     -> ... -> Stage 0`) with bounded VRAM activation leases.
2. **Multi-topic Iroh gossip:** One `agora4` invite secret deterministically
   derives `1 + S` topics via BLAKE3 key derivation:
   - `agora-v4 org` (organization topic: ban votes in Phase 1, plus cluster
     directory and Observer discovery in Phase 2)
   - `agora-v4 stage <k>` (per-stage progress gossip; unsubscribed topics carry
     zero traffic on a node)
3. **526-frame streaming checkpoint boundary ([boundary.rs](../src/tch/boundary.rs)):**
   Built in Phase 1 so Phase 2 Observers can stream OLMicro's 275,493,760 FP32
   parameters in 526 bounded chunks (`<= 524,288` elements each) with canonical
   `BoundaryManifestV2` validation, per-frame BLAKE3 digests, whole-stream
   trailer verification, device-safe CPU staging, and transactional installation
   into a fresh `VarStore` via a private auto-deleted FP32 spool.
4. **Deterministic Simulation Testing (DST — implemented in Phase 1):**
   Transport side effects are decoupled behind small statically dispatched
   capability traits (`StreamTransport`, `Membership`, `CpuExecutor`,
   `Organization`, and `PeerNet` in [io.rs](../src/net/transport/io.rs)).
   [sim.rs](../src/net/sim.rs) and [simulation.rs](../tests/simulation.rs)
   execute the exact production `elect`, `execute`, `ByteBudget`,
   `ProgressTable`, `StageSchedule`, `SentinelGate`, and `BanTable` over
   virtual time with domain-separated PRNG streams, in-thread deterministic CPU
   execution, live fault injection (jitter, gossip drops, partitions, cuts,
   stalls), and bit-exact seed replay before Phase 2/3 Observer and Partial
   protocols are built on the same capability traits.
