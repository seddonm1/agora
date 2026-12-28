# ADR 004: SENTINEL Anomaly Gating and Eventually Consistent Organization Ban Voting

## Context

In open or semi-trusted decentralized training, finite-float validation alone is
not enough: a Byzantine sender can submit finite, sign-flipped, or scaled
weights that corrupt an averaging group, and a malicious reducer can fabricate a
finite-but-poisoned chunk mean. Traditional data-parallel defenses do not
directly extend to Phase 3 pipeline parallelism, and consensus-based banning
would reintroduce Paxos complexity.

## Decision

### Screening

The [stage gate](../src/net/protocol/sentinel.rs) uses a single-pass
`f64` comparison inspired by [SENTINEL](https://arxiv.org/html/2603.03592v1).
The relative L2 denominator is `norm(reference) + sqrt(n) * 0.01`.
The gate also measures cosine distance and maximum absolute elementwise
delta. Relative and cosine checks require a delta above
`min_abs_delta_floor`. All three hard ceilings remain active after warmup.

Each direction (contribution or mean) has separate rolling histories for
each `floor(log2(reference RMS))` bucket and an all-zero bucket. After
`min_warmup` accepted observations, the adaptive relative L2 limit is
`max(Q3 + k * IQR, EMA * (1 + k), min_rel_l2_floor)`. Thresholds stay
fixed during an exchange. At the next round boundary, the gate folds
at most the last `window_size` unflagged samples per bucket into history
in global chunk and peer order. Blocking workers return decoded data and
scores. The owning protocol task checks eligibility and deadlines before
classifying them.

Enforcement counts at most one strike per peer and direction per round.
Each intervening round without a flag removes one strike. Clean chunks
within an anomalous round leave the count unchanged. Histories with zero
strikes are removed and the oldest anomalous round is evicted at capacity,
breaking ties by peer and direction. Reaching `strikes_to_accuse` triggers a
vote. Hard violations and malformed frames qualify immediately.

All modes check frame structure, evidence and finite values. Transport
failures alone never generate votes. Valid zero-weight contributions
bypass scoring. The modes affect local behavior as follows.

- **Enforce** retires an anomalous sender or rejects the returned mean.
  A rejected mean carries no applicable data or contributor evidence and
  is distinct from a zero denominator.
- **Monitor** keeps statistically unusual valid frames, counts flagged
  contributions and means in `sentinel_monitored_senders` and
  `sentinel_monitored_means`, and issues no accusations. The counters
  also include malformed frames, which fail validation.
- **Off** skips statistical scoring and local accusations.

Future activation and gradient screening will require separate calibration.

### Vote scope, post-SENTINEL work ledger, and `iroh-docs` replication

The endpoint validates its immutable policy before starting discovery.
Organization state spans all runs and stages sharing the invite and is
abstracted behind the `Organization` capability trait (`src/net/transport/io.rs`):

- **Production adapter ([org_doc.rs](../src/net/transport/org_doc.rs)):**
  Backed by `iroh-docs` + `iroh-blobs` (`Docs::memory` + `MemStore`) over a
  shared `NamespaceSecret` derived from `Invite::key`. Each node imports its
  own Iroh Ed25519 keypair as its `iroh-docs` `Author`, so every entry is
  cryptographically bound to its `PeerId` (`entry.author() == payload author`).
  A prefix `DownloadPolicy` restricts automatic blob fetches to `ban/`,
  `receipt/`, and `attest/`, and entries above 16 KiB are rejected before read.
  Range-based set reconciliation syncs bans and ledger records to live and
  late-joining peers automatically.
- **Pure Sans-I/O CRDTs ([sentinel.rs](../src/net/protocol/sentinel.rs), [ledger.rs](../src/net/protocol/ledger.rs)):**
  - `BanTable` is a monotonic G-Set CRDT over `(accuser, target)` facts. All
    modes enforce incoming votes with a positive local quorum (default two);
    a quorum of zero disables bans while retaining votes, and no endpoint bans
    itself.
  - `WorkLedger` is a monotonic G-Set CRDT over reducer-signed post-SENTINEL
    `WorkReceipt`s and receiver-signed `ReceiptAttestation`s (filtering banned
    issuers/attesters lazily at query time so receipts, attestations, and bans
    commute in any delivery order and multi-reducer rounds never double-count
    contributor weights).
- **DST adapter ([sim.rs](../src/net/sim.rs)):** Feeds the exact same Sans-I/O
  `BanTable` and `WorkLedger` state machines over virtual time with live fault
  and partition injection.

A local ban filters membership and matchmaking, rejects new SPARTA
streams, removes routes and closes registered inbound and outbound
SPARTA connections. Chunks already committed remain valid.

## Tradeoffs and limitations

Replicas with the same retained facts and quorum compute the same banned
set, apart from self-protection. Partitions, subscription failures, loss
of the last replica or different admission orders at capacity can prevent
agreement. Local policy differences can also produce different outcomes.

The invite and ephemeral Iroh keys authenticate endpoint votes. Phase 1
assumes trusted invite distribution and has no independent voter roster or
shared policy epoch. A participant who retains the invite can restart with
another identity. Statistical screening assumes representative warmup data
and provides no proof of correct computation.
