# ADR 001: Consensus-Free SPARTA, Ephemeral Matchmaking, and Partition v2

## Context

The earliest Rust prototype used fixed-rank rings (`N-1` hops) and a Paxos-like
majority-voting reconfiguration protocol to handle joins, leaves, and crashes.
This diverged from Python Agora (`agora_server`), required strict majority
quorums (`> N/2`) to survive crashes, stalled when peers dropped mid-epoch, and
computed 275M-element Fisher–Yates permutations sequentially at startup (>3 min
in debug builds).

## Decision

1. **Zero Paxos, zero persistent ring epochs:** Align with Python Agora's
   consensus-free model:
   - Signed `StageProgress` gossip (`agora-v4 stage <k>`) advertises local
     progress (`stage_round`, `closed_round`, `since_sync_tokens`,
     `bandwidth_mbps`, `mode`, `looking_for_round`).
   - Ephemeral 1-round matchmaking (`Matchmaker`) forms a fresh group of
     `2..=256` peers per round, elects the lowest eligible `PeerId` as leader,
     and allocates integer chunk ranges proportionally to upload bandwidth via
     largest-remainder rounding with round-rotating tie breaks.
   - Fault-tolerant partitioned AllReduce (`agora/sparta/2`) drives all peers
     concurrently under a single absolute round deadline and a process-wide
     32 MiB 7-lane `ByteBudget` separating upload (`Write`/`Contribution`) and
     reply (`Reply`/`Broadcast`) reservations to avoid circular buffer waits.
     Note that the 4 MiB `Accumulator` lane holds one full-sized `f64`
     reduction buffer at a time across a process, so concurrent stages share
     admission rather than exceeding the 32 MiB bound.
   - Per-sender validation/decode errors or timeouts retire only the offending
     sender without affecting healthy senders; failed reducers degrade only
     their assigned chunks to `NoOp`, while healthy completed chunks still
     apply atomically via the symmetric delayed SPARTA correction
     $\theta_i \mathrel{+}= Q(\hat{\mu}) - Q(\theta_i^{\text{snap}})$. Local
     cancellation or fatal transport errors abort the local exchange and roll
     back frozen credit via the shared RAII `RoundLease`.
2. **Separate round watermarks & stage-generation fencing:** `StageSchedule`
   tracks `highest_accepted`, `closed_round`, `stage_round`, and `inflight`
   independently so an all-`NoOp` or cancelled round rolls back frozen tokens
   once without reusing an already consumed round number. Each `StageSession`
   holds a monotonic stage generation checked in `GroupOffer::accept` and
   `AllReduceOutput::apply`, preventing stale outputs from a closed session
   from mutating weights after resubscription.
3. **SPARTA Partition v2:** Replace full-model Fisher–Yates label arrays with
   per-parameter, block-strided deterministic selection seeded by
   `blake3("agora-sparta-mask-v2", version, seed, name, shape)`. Each block of
   `g = min(n, PARTITIONS)` elements needs only 1 phase byte (~13.8 MB total for
   OLMicro vs 2.2 GB), materializing the first mask in ~1.3 s in debug CPU
   builds on macOS arm64 (vs >3 min previously) while guaranteeing identical
   masks for shared parameters across Full and Partial stage layouts.

## Consequences

- Any peer can join, leave, or crash at any time without majority voting or
  global stalls.
- Membership-independent data sampling (per-peer seeded shuffling) removes all
  rank/size coupling from the data loader.
- Protocol upgrades bump `PARTITION_VERSION = 2` and ALPN `agora/sparta/2`;
  mixed v1/v2 clusters are cleanly rejected at handshake.
