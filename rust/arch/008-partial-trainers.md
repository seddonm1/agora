# ADR 008 — Phase 3 Partial Trainers

**Status — Decided for implementation** · Baseline `72d0cc5` (Slice 2C) · Rust crate root `rust/`

A Partial Trainer owns one stage, trains through adjacent peers and averages
as an ordinary trainer on that stage. Stage 0 drives one batch through a
temporary chain. The chain lasts for **one optimizer attempt**. Each network
edge uses one bidirectional `agora/pipeline/1` stream for all microbatches,
the reverse gradients, the clipping decision and the application receipt.
Closing the stream before the decision abandons the attempt. There are no
remotely addressable saved graphs and no rank assignment between steps.

Keep [ADR 006](006-model-agnostic-stages.md) training math and
[ADR 007](007-multi-stage-observer.md) run identity, SPARTA, Observer,
checkpoint and organization contracts. This record completes the Partial
role in [ADR 005](005-multi-role-topology.md). It changes the allocation of
512 KiB inside ADR 007's process budget. It introduces no new SPARTA mode,
gossip topic, checkpoint format, optimizer recovery or consensus service.

**Jump to** [Roles](#1-roles-and-invariants) · [Startup](#2-run-identity-and-one-stage-startup) ·
[Discovery](#3-directory-and-routing) · [Execution](#4-one-attempt-on-a-chain) ·
[Optimizer](#5-gradient-math-and-commit) · [Wire](#6-agorapipeline1-wire-contract) ·
[Owner](#7-owner-leases-and-weight-safety) · [Fallback](#8-full-trainer-fallback) ·
[SENTINEL](#9-pipeline-sentinel-and-work) · [Transport](#10-transport-bounds-and-teardown) ·
[CLI](#11-runtime-cli-and-local-groups) · [Waves](#12-implementation-waves) ·
[Verification](#13-verification-and-release-gates)

### One successful attempt, S = 3

```text
  Corpus.feed           Partial 0              Partial 1              Partial 2
   [B*T + 1]  --------> driver                 worker                 loss
                          |--- Open ------------>|--- Open ------------>|
                          |<-- Ready ------------|<-- Ready ------------|
 for each window          |                      |                      |
   i in ascending order   |--- h0, targets ------>|--- h1, targets ------>|
   i in ascending order   |<-- dh0, loss_sum ----|<-- dh1, loss_sum ----|
 end                      |<-- Prepared(1..3) ---|<-- Prepared(2..3) ---|
                 check g0 |                      |                      |
        compute one scale |--- Commit, FIN ----->|--- Commit, FIN ----->| step 2
                   step 0 |<-- Applied, FIN -----| step 1 <--- Applied -|
                          |                      |                      |
 independent SPARTA     stage-0                stage-1                stage-2
                          ^                      ^                      ^
                    Full Trainer hosts 0,1,2 on the same three topics
                    Full Observer pulls selected means on all three
                    Late Partial 1 fetches only B[1] via agora/boundary/2
```

Arrows show logical data dependencies. An owner never waits on an arrow.
A transport task may await several owner replies while the owner continues
to service its other queues. A SPARTA round number has no ordering relation
to a pipeline attempt number.

## 1. Roles and invariants

| Endpoint | State and subscriptions | Authority |
| --- | --- | --- |
| Partial 0 | `LoadScope::Stage(0)`, org doc, `stage-0`, corpus and one feeder | Select a chain, initiate steps, train and credit stage 0 |
| Partial k, `0 < k < S` | `LoadScope::Stage(k)`, org doc, `stage-k`, no dataset | Accept from the preceding stage, continue the chain or compute loss, train and credit k |
| Full | `Full`, org doc, all S stage topics, independent corpus | Continue the existing local pipeline. Optional fallback supplies derivatives at a frozen copy of missing stages |
| Full Observer | `Full`, org doc, all S topics, CPU, no AdamW or feeder | Follow only, publish frozen images and serve full or single-stage bootstrap |

* One endpoint, router, organization replica, optional relay and serialized
  owner per node. One `Normal` control per hosted trainer stage. No progress,
  seeks, SPARTA streams, snapshots, tensor forwarding on gossip or proxy
  membership on behalf of an unhosted stage. The org doc carries small
  cross-stage facts. An adjacent pipeline call is explicit point-to-point
  traffic. Zero unsubscribed **stage traffic** does not imply zero org,
  address discovery, connection attempts by strangers or relay traffic.
* `S` is the logical stage count. `k` is a global `u16` stage ID. Use
  half-open intervals `[a,b)` throughout. Partial owners host `[k,k+1)`
  even for the final stage. Enable pipeline RPCs only for `S >= 2`. Preserve
  Solo, legacy V2, ordinary Full and Observer behavior with RPCs disabled.
* One trainable attempt per hosted Partial at a time. Choose a new path at
  the next attempt. No pipelining across optimizer steps on the same
  parameters. Distinct paths, stage rounds and independent Full steps can
  run concurrently. A worker needs neither a stable predecessor nor
  simultaneous availability of every trainer in the organization.
* On a healthy all-Partial path the objective is exactly the unmasked mean
  cross-entropy for the plan batch, with a single global unit L2 clip.
  Numerical reduction order can differ. On a fallback path differentiate
  the **whole** composite model and update only its Partial coordinates.
  A Full's live optimizer never accepts a remote update.
* Atomic rejection holds locally before mutation. A pre-decision abort by
  honest participants discards **all** microbatches in that attempt. After
  decision transmission, failures can leave a committed suffix. No protocol
  over volatile peers here claims distributed all-or-nothing AdamW. See §5.
* Safety is independent of eventual delivery. Progress requires a compatible,
  reachable chain, adequate local memory and enough time for the work.
  No loss guarantee against arbitrary data, learning rates, partitions,
  fabricated finite derivatives or a malicious driver. Release requires
  measured loss reduction on actual loopback training (§13).

### Baseline audit

| At `72d0cc5` | Consequence for Phase 3 |
| --- | --- |
| [spec.rs](../src/models/spec.rs), [pipeline.rs](../src/models/pipeline.rs) | `Pipeline::scoped_stages` already selects by ID. `ImageStamp::validate` and `validate_pipeline_stages` require complete dense order. Keep those checks strict |
| [stage.rs](../src/models/stage.rs), [loss.rs](../src/models/loss.rs) | The linear handle is `StageOutput`. `forward_stage` creates a detached input leaf. `backward_from_grad` and `backward_chunked_loss` write parameter gradients. There is no transactional autograd accumulator |
| [toy.rs](../src/models/toy.rs), [checkpoint.rs](../src/models/checkpoint.rs) | Toy already exercises detached cuts, selective loading and layout equality. A stage artifact has no `full_source_sha256` |
| [owner.rs](../src/core/server/owner.rs) | `load_hosts` asks for Full, `load_trainer` always reads Parquet and validation windows, `HostSet::set_controls` requires ID equal to position. `stage_mut` already searches by ID. `run_owner_loop` can sleep forever in `blocking_recv` |
| [runtime.rs](../src/core/server/runtime.rs), [coordinator.rs](../src/core/averaging/coordinator.rs) | Full joins every stage, enumerates slots, evaluates a whole model and saves Full. Coordinator construction and completion index by ID. A lone stage 2 would fail twice |
| [bootstrap.rs](../src/core/server/bootstrap.rs), [boundary transport](../src/net/transport/boundary.rs) | Fetch already verifies a Stage body against the entire index. Startup requests Full and rejects the Stage variant. Only the selected stamp survives the public Stage return |
| [optimizer](../src/core/optimization/optimizer_sparta_async_nstep.rs) | `checked_clip_and_step_multi_with_flag` zeroes, evaluates the closure, checks, clips and steps in one call. Calling it per hop or per microbatch changes the math |
| [transport](../src/net/transport/mod.rs), [gossip.rs](../src/net/transport/gossip.rs), [org_doc.rs](../src/net/transport/org_doc.rs) | Org is implemented by docs. Stage subscriptions currently seed from **all** contacts in the invite. Two k-peers given only a k−1 seed need another way to find each other |
| [scheduling.rs](../src/net/protocol/scheduling.rs), [follow.rs](../src/net/transport/follow.rs) | One positive Normal plus an Observer can form a round. Followers replace covered values and never attest. Distinguish following a mean from corroborating a receipt |
| [io.rs](../src/net/transport/io.rs), [sim.rs](../src/net/sim.rs) | `open_bi` has no protocol argument. `SimNetwork::add_node` auto-subscribes the default stage. `SimStage::run_round` borrows Sparta through I/O. Neither shortcut models a sparse owner interleaving training and apply |

## 2. Run identity and one-stage startup

### Compatibility

Use [descriptor.rs](../src/core/server/descriptor.rs) unchanged for hashing.
A trusted `RunPlanV1` contains the whole split, corpus ID, initial **full
file** SHA-256, `RunInputs`, metadata and pipeline digests, standard
`RoundLimits` and run ID. The invite conveys none of these. Run
`verify_plan(model, plan)`, recompile the split, check all layouts and
verify local assets. Compare explicit config to the verified values, including
LR bits, seed, sync cadence, SPARTA precision and limits. Compare equivalent
splits by compiled digest. Round limits are validated separately from V3.
Use `ModelMetadata::digest()` for model identity. The initial SHA-256 remains
a separate lineage field, including its existing meaning in AGORAB02.

Keep V3's `fp32/adamw-tch028/global-clip1-v1/ce-mean256-v1`. Wire v1
uses lossless FP32 cuts. Microbatching partitions one batch without changing
its normalization, optimizer frequency or target policy. Carry the execution
parameters in the RPC. Do not silently enable local clipping, compressed
lossy derivatives, stale weights within a step or another objective under
this contract. Changing optimizer semantics requires an explicit compatible
policy/version decision. Neither hosting scope, capacity, peer order, stage
stamp nor current checkpoint changes the run ID.

Use the generic `M: ModelSpec`, `M::Stage: StageModule`, `StageContext`,
`ActivationSpec`, `TokenSpec` and verified assets for every path. Never
infer a width from a parameter name, assume equal consecutive widths or
special-case a head, padding token, block count, device or directory.
Keep family-specific production references in `src/models/olmicro/`,
`src/cli/catalog.rs` and `src/cli/fetch.rs`. Move remaining concrete default
selection and path help in `src/cli/mod.rs` behind `ModelId::default()` and
catalog methods. Family-specific fixtures belong in model tests. No new
required trait method, layer adapter, numeric constants from one model or
network implementation per architecture.

### Hosted state

Declarations specify names, types and field order, omitting visibility,
derives and rustdoc where clear. `Digest`, `RunId` and `PeerId` are 32 bytes.

```rust
enum HostedStamp {
    Full(ImageStamp),
    One { owner_version: u64, stage: StageStamp },
}
struct PreparedPartial {
    identity: Arc<RunIdentity>, stamp: StageStamp, owner_version: u64,
    device: Device, parameters: usize, corpus: Option<Corpus>, timings: String,
}
struct PartialOwner(ModelOwner);
struct VerifiedStageInstall {
    identity: Arc<ExpectedBoundary>, source: PeerId, snapshot_id: Digest,
    image: ImageStamp, selected: StageId, stage: ValidatedBoundary,
}
```

1. Bind a `LoadScope` to `HostSet`. Require the sorted host IDs to equal
   `pipeline.scoped_stages(scope)` exactly. Look up stage-specific hosts,
   controls, slots and completions by `StageId`, using a checked map or
   binary search. Use global indexing only in dense metadata such as
   `identity.layouts[k]`. Require session, binding, run, generation and host
   IDs to agree. Preserve dense checks for Full and the empty Solo session
   set. `HostedStamp::One` validates the actual k and
   `1 <= param_version <= owner_version < u64::MAX` and nonterminal round.
   Never fabricate the other stamps. Full freeze and evaluation remain
   unavailable on Partial handles.
2. Resolve the device on the owner via `DevicePolicy::resolve`. Verify
   config/tokenizer with `model.verify_assets`. On stage 0 inspect
   `CorpusIndex`, require the planned corpus ID and build `Corpus::with_index`.
   With no imported plan, stage 0 derives the same identity as a Full via
   `build_run_identity`. Downstream stages import a plan and do no corpus
   I/O. No Partial constructs a full validation set on device.
3. For a cold start, pass `LoadScope::Stage(k)` into `model.load` with
   `CheckpointSource::Base` or `Full(path)`. Check
   `loaded.source.full_source_sha256 == Some(plan.initial_weights_sha256)`.
   Skipped tensors are still streamed, hashed and checked by the loader.
   Build exactly one `StageHost`, validate its store, initialize fresh
   `nn::AdamW::default().build(store, lr)`, `Sparta::new(store, seed)` and
   check the stage layout. Initialize owner/parameter versions to 1, round
   and credit to 0. Warm indices for the checked successor only.
4. A stage-only safetensors save is an export. Its scope, model and pipeline
   metadata do not authenticate the originating full file, optimizer or
   round. Do not accept it as `weights` for a network start. A future
   independently pinned stage manifest could supply that proof. Local
   inspection/reload still uses `CheckpointSource::Stage { path, stage_id }`.
5. Establish subscriptions only after cold load or the transaction below.
   Join **one** `join_stage(run,k,LocalProgress::trainer(...))` with
   `stage_round = closed_round = installed.stage_round`, zero tokens and no
   seek. Subscribe and wait for health, install the exact control set and
   bind the pipeline service to the active generation. Publish availability
   last. Do not wait for a fellow Normal on k to start serving k−1. Use the
   hosted session's invite for a direct creator. A direct driver may export
   the verified plan before exposing its ticket.

Publish Full and Observer mesh contacts immediately after their own local
subscriptions are live, before waiting for remote progress. The existing
Full discovery wait is best effort. Bypass `wait_for_peers_all_stages`
for mixed workers and fallback Fulls. Use the mixed barrier or direct
local readiness. Never delay local optimization for a missing k-peer.
A Full may publish coverage with serving disabled during setup, then
enable fallback under a new epoch after the owner is ready.

### Single-stage Observer bootstrap

Retain explicit operator trust from ADR 007. Any live compatible Full
Observer can be the configured source. Never elect the highest advertiser.
Require direct Join, verified plan, source peer pin, optional snapshot ID,
timeout and optional S floors. Pin the directory entry **before** selection.
Use a Partial owner in a pristine, uninstalled state for this mode. It needs
verified assets and the trusted plan, with a corpus check for stage 0.
Avoid requiring or allocating the base weights as well. A conflicting
local source is a configuration error. No silent cold start after failure.

* Generalize `run_startup_bootstrap` by scope. Reuse `select_snapshot`,
  eligibility, directory/ban watches, stale-order suppression, bounded
  backoff, cancellation and the single absolute discovery/fetch/install
  deadline. Require **k itself** to advance over its local baseline
  (initially 0) and meet its floor. Check every supplied floor against
  the full verified index, even if the summary has no inline stamps.
  An update on another stage cannot satisfy this condition. Full startup
  retains its existing any-newer and no-regression rule.
* Request `LoadScope::Stage(k)` on `agora/boundary/2`. Keep the existing
  proof, complete `T[0..S]`, canonical full manifest, snapshot commitment,
  per-stage hashes, lengths, exact EOF and private spool. Only `B[k]` crosses
  the wire as tensor data. Preserve the verified `ImageStamp` and expected
  identity **inside** the fetch adapter before it projects to
  `VerifiedDownload::Stage { source, snapshot_id, stamp, stage }`. Use a
  private rich result for startup and retain the public projection for
  existing callers. Verify scope, selected ID, source, lineage and stamp
  again at handoff. No new ALPN or Observer changes are needed for fetch.
* On the owner, stage a fresh `StageContext` for k, call
  `ValidatedBoundary::try_install(device, |root| model.build_stage(root, ctx))`,
  validate descriptor/store and layout, build fresh AdamW and install
  `param_version`, applied round and image owner version. Do all allocation,
  tensor operations and validation **before** the swap. Reuse `InstallFence`
  and `commit_bootstrap_under_org_lock` for the infallible swap, with
  pristine-owner, expected version, peer, incarnation, revocation generation,
  cancellation, deadline and ban checks. Ordinary rotation may finish a
  pinned fetch. Withdrawal followed by republication cannot revive it.
  If cancellation loses the race, await and report the committed result.
* A stale unpinned artifact waits for a newer order. A pinned stale or
  invalid artifact fails. Drop all private files, hosts and permits on
  every failure and release the pin on exit. No optimizer state, data cursor
  or SPARTA credit is transferred. Publish a stage-specific bootstrap event
  before any stage announcement. Reject reinstallation after registration.

## 3. Directory and routing

### One author, one advertisement

Extend the existing invite-derived `iroh-docs` namespace with
`pipeline/<peer>` where `peer` is the 64 lowercase hex characters of
`PeerId` (9 + 64 ASCII bytes). A transport registers at most one advertised run and role at once.
Use one latest-value key per author. A Full's coverage is implicit. An
Observer and a Full with fallback off may supply **mesh contacts** but have
zero RPC capacity. Publish contacts for all upgraded networked S > 1 roles.
A Slice 2C peer that ignores the prefix continues to exchange SPARTA and
serve/fetch checkpoints. It cannot be selected for pipeline service.

```rust
enum ContactRole { Partial(StageId), Full, Observer }
struct PipelineRecordV1 {
    version: u8, peer: PeerId, incarnation: u64, epoch: u64, sequence: u64,
    run_id: RunId, pipeline_digest: Digest, stage_count: u16, limits: RoundLimits,
    role: ContactRole, online: bool, fallback: bool,
    max_window: u16, max_activation_bytes: u64, address: Vec<u8>,
}
struct PipelineFact { order: DocOrder, record: PipelineRecordV1 }
struct RoutePin {
    peer: PeerId, incarnation: u64, epoch: u64, role: ContactRole,
    run_id: RunId, pipeline_digest: Digest,
}
```

* Exact order above, version 1, enum ordinals in declaration order. Maximum
  4,096 postcard bytes. `address` is length-prefixed bounded bytes, at most
  2,048, canonical ASCII `EndpointTicket`, nonempty iff online. Require
  `author == key suffix == peer == ticket.endpoint_addr().id` when online.
  Validate as in `validate_observer_ticket`, including byte-for-byte
  re-encoding and `Invite::validate_scope`. Never include an invite key,
  secret ticket, tensors, per-batch progress, loss, seek or token balance.
  Reject wrong lengths, author, trailing bytes, invalid enum/booleans,
  oversize allocation hints and noncanonical postcard. Use a bounded visitor.
* `incarnation` is the transport's existing value. `epoch` is a positive,
  checked, monotonically increasing local service registration number.
  Change it on every restart, role, coverage, run or service-policy change.
  The last publication for an epoch is offline. Sequence starts at 1 and
  increases for each fresh publication. Never reuse a counter after overflow.
  `S >= 2`, `k < S`, standard limits, `fallback` only on an online Full.
  Online Partials (including the driver) and fallback Fulls advertise
  configured ceilings, `1..=8` leases per window and a legal byte cap (§11).
  Other contacts and tombstones have zero ceilings. Actual availability
  is decided by admission. An online stage 0 never accepts remote token
  input. A withdrawal retains identity and role, sets `online=false`,
  clears address, fallback and capacity. No docs delete or expiry-as-delete.
* Add the prefix to `DownloadPolicy::NothingExcept`, `OrgFact::Pipeline`,
  an acknowledged `OrgWrite` and a bounded `PipelineDirectory` independent
  of `ObserverDirectory`. Validate key/author/length before reading contents.
  Bound the read to cap + 1, check declared length and content hash. Use
  immediate `InsertRemote`, pending `ContentReady`, local readback and
  periodic reconciliation through the **same** decoder. Validate before
  advancing an order cache. Retain existing bounded pending/dedup queues,
  protected blob GC and subscribe-before-sync. A prefix policy limits
  automatic downloads by key. It cannot bound all Iroh metadata or
  malicious blob storage. Never claim those bytes as transfer scratch.
* As in ADR 007, merge by maximum authenticated `DocOrder(timestamp_us,
  content_hash)` per peer, then project to the lowest 512 peer IDs
  including retained tombstones. Keep order caches under the same projection.
  No last-arrival ordering, sequence-as-clock, or infinite eviction map.
  Merge of facts is commutative, associative and idempotent. Liveness and
  route health are local projections. Never refresh first-seen monotonic
  time for an identical or older order. Suppress self in routing. At
  capacity some honest peers can be invisible. Ban and eviction cancel
  affected local pins even when an entry is subsequently replaced.
* Serialize writes with one coalescing publisher per endpoint. Publish on
  registration, address change and every 10 s, with bounded 250 ms to 5 s
  retry on failed writes. Check `set_bytes` then `get_exact` hash and
  order before acknowledging locally. One outstanding write, one latest
  desired row. Reserve fair turns for org ingestion, votes and Observer
  publication. Never enqueue a write per step or every Busy transition.
  Stop heartbeats and fence queued writes before a final tombstone.
  A local acknowledgement is no remote visibility guarantee.
* Use the Observer freshness constants. A usable fact is at most 30 s old
  by both docs Unix timestamp and elapsed time since first local observation,
  at most 5 s in the future. Recheck at each selection and acceptance.
  Schedule the next freshness transition and wake route watchers without
  polling stage tables. Arm watch revisions before reading state. Expiry
  suppresses **new** calls. A once-admitted stream has its own hard deadline.
  An explicit withdrawal, different incarnation/epoch/run/role, ban or
  eviction invalidates admitted work too. A heartbeat or ticket rotation
  in the same epoch may finish on an authenticated connection. Latch
  invalidation in attempt cancellation tokens under the org authorization
  lock. A coalesced wake or missed tombstone followed by a **new epoch**
  cannot reauthorize an old token. A partition can delay revocation.

A maximum-size heartbeat costs 409.6 payload bytes/s per publisher before
replication overhead. Fan-in is O(live peers), independent of S and step
rate. Per-stage rows would produce S writes/refreshes per Full and allow
partially withdrawn coverage. Advertising on the successor's stage topic
requires a forbidden subscription. Announcing on every predecessor topic
also makes a worker a member of unrelated meshes. Probing random invite
seeds cannot discover coverage reliably. Use docs for hints and QUIC for
liveness and immediate backpressure.

### Two consumers, different authority

1. **Same-stage discovery.** Keep invite addresses as org sync seeds. Add
   a filtered contact provider to `Transport::join_stage` and
   `gossip::announce`, including initial subscribe, retry and `join_peers`.
   Mix fresh same-run contacts covering **this** k with already verified
   k progress. A Full and an Observer cover all k. A Partial covers just
   its declared k. Use the known roster in mixed local mode. Do not
   unconditionally join every org seed from every topic. An older peer
   can enter by sending its own signed progress after connecting, by a
   known compatible Observer ticket, or via a shared upgraded stage peer.
   For upgraded S > 1 sessions unknown seeds start org-only, even on a
   Full. Otherwise a first subscriber could send a join to a Partial
   before it learns its role. Keep the legacy seed path for S = 1.
   Filter known incompatible contacts on each reconciliation. A legacy
   initiator can still probe any supplied address. Two isolated meshes
   may need a shared upgraded contact.
2. **Next-stage RPC.** Read a separate index over the same retained rows.
   Resolve to a pinned ticket for `agora/pipeline/1`. Never add a downstream
   peer to the caller's `ProgressTable`, `Remotes`, local cohort or SPARTA
   route cache. Only signed accepted `WireProgress` creates stage membership.
   Keep docs, stage and pipeline address lifetimes distinct. Supply the
   ticket explicitly for RPC dials. If lookup is needed for gossip, retain
   a source-qualified address until its last valid use. A stage expiry
   cannot erase a sibling's seed. A ban removes every source.

### Route selection

For the next uncovered stage j, take a snapshot ordered by peer ID and
filter to fresh, matching run, pipeline, count and limits, live service
epoch, compatible capacity and scope. Exclude self, banned peers, peers
already tried at this boundary in this attempt and peers in cooldown.
A server validates the requester's authenticated identity and fresh
advertisement covering j−1 too. Incomplete replication is retryable.
Never use remote-reported health to disable a third party.

* Try Partial(j) first. Within a class sort by local active calls, then
  descending BLAKE3 of `"agora-pipeline-route-v1" || postcard(attempt) ||
  le16(j) || peer`, then peer bytes. On overload or unavailable Partials
  try a Full explicitly advertising fallback. No Full-only calls when an
  eligible Partial can serve. A Full already in the chain can extend its
  interval locally (§8). No self-dial. Strictly increasing stage IDs and
  immediate Busy on an occupied owner prevent waiting on another chain.
* Each edge can try two distinct Partials and one Full during reservation.
  A failed branch that already began reserving its own suffix returns
  `NoRoute` up the chain. Avoid exponential search by allowing a second
  choice **only** on an immediate pre-reservation rejection, failed dial
  or failed first admission. After `Admitted` the parent makes no other
  choice in this attempt. A timeout with uncertain admission closes the
  whole attempt. No hedging. Preserve a rotating alternate across failed
  attempts so an attractive but broken prefix cannot monopolize a route.
* On Busy, refused dial, timeout, reset or a failed suffix, cool the tried
  edge for `min(5 s, 100 ms * 2^min(failures-1,6))` plus deterministic
  jitter in `[0,25]` ms from a separate route hash, capped at 5 s total.
  Key by run, j, peer, epoch. Retain at most 512 entries, evict least
  recently touched then lowest key. Reset on successful completion or
  epoch change. On direct SENTINEL rejection quarantine the direct source
  locally for 5 s and rotate immediately. A failed suffix is a routing
  signal only. Never propagate blame for a third party.
* When no peer is eligible, drop all reservations first. The driver waits
  on directory/ban/stop changes or the next cooldown with bounded pacing.
  No spin on repeated heartbeat updates. Use at least 100 ms between
  unsuccessful attempts. Fail visibly at the no-progress limit (§11).
  Non-drivers return promptly. A new path always has a new attempt ID.

## 4. One attempt on a chain

### Alternatives

| Question | One bidirectional stream per edge | Independent Forward and Backward RPCs |
| --- | --- | --- |
| Who owns the graph? | One handler owns an owner-issued guard until consumption, cancellation or expiry | A successful Forward must leave a table entry after its stream disappears. Backward must authenticate the caller and a fresh, unforgeable, generation-bound, single-use lease |
| Failure | Reset/stop propagates immediately down and up the path. TTL covers silent loss | Lost Forward reply strands a lease. Lost Backward reply creates ambiguity about consumption. Needs cancel RPC, tombstones, idempotency and orphan sweep even on normal disconnect |
| Concurrency | Ordered windows on independent edges provide bounded overlap. Head-of-line delay is confined to the attempt | Can reorder gradients or reconnect independently. Must reserve backward stream, parser, owner and memory capacity **before** accepting forwards or all resources can wait on backward |
| Clipping | Keep the same edge for suffix summary and returned decision | Still requires a step cohort, a reduction of accumulated gradients, a decision fan-out and acknowledgements. A lease ID alone solves none of these |
| Commitment | No peer may step merely because it sent a gradient. Failure after decision is uncertain | Replayed callbacks require equivalent decision fencing, plus a longer-lived outcome cache. Splitting transport cannot give atomic commitment |

Choose the first. A separate stream per microbatch would also require a
step registry, parallel completion ordering and a separate decision route.
Use **one bidi per adjacent network edge per step**. With M = 1 this is
exactly one forward/backward RPC. Stateless means no conversational state
survives the attempt beyond weights, optimizer, monotone replay protection,
bounded routing/statistics and counters. No caller can reconnect to a lease.
No leader election or persistent pipeline membership.

### Inputs, window and order

Let `B = plan.inputs.batch`, `T = context`, `N = B*T` checked in u64.
The driver chooses M dividing B, `1 <= M <= B <= 128`, and `b = B/M`.
Default M = 1. Every microbatch has b complete sequences at context T.
Split **rows**, never the time dimension. No padding, mask, ignored IDs,
hidden recurrent state across windows, or per-hop re-tokenization.

* [data.rs](../src/data.rs) already samples one contiguous `N+1` host
  window with one-token overlap, using the per-peer seeded shuffler. Add
  checked read-only `HostBatch::microbatch(i,m)` or equivalent, preserving
  `x = ids[r..r+b*T]` and `y = ids[r+1..r+b*T+1]`, `r=i*b*T`.
  Check every ID before embedding or projecting. Only the driver sees x
  as tokens. Carry exactly the shifted targets as row-major LE u32 and
  their commitment on **every** forward edge. Intermediate stages validate
  and pass them through. This costs `4*b*T` bytes per hop. A hash alone
  cannot compute the CE. Targets disclose most of the source sequence to
  invited participants. Do not log or persist payloads.
* Reserve the path **before** starting autograd. One credit per local
  attempt slot, no waiting for a busy owner. Each hop sends `Admitted`,
  reserves its child and returns `Ready` containing the minimum window
  supported by its suffix. The requested upper bound is
  `min(M, max_inflight_microbatches, 8)`. Each participant reduces the
  offer by its local concurrency, lease count and byte fit. Pass the
  reduced value downstream. Reject zero. The final minimum W travels back
  unchanged. No hop can increase W. Every hop knows W before data.
* For indices `q..min(q+W,M)`, run a fill then a drain. Stage 0 forwards
  in increasing order. Each intermediate consumes a complete gated item,
  forwards it before taking the next, and retains one lease. Distinct
  stages can process different i concurrently. The final stage consumes
  the **entire** window before starting response writes. It may compute
  CE/backward on arrival and buffer each bounded returned gradient. It
  must not block reading the next forward on writing the previous result.
* Drain backward in **ascending i** for reproducible gradient accumulation.
  The intermediate validates the matching downstream cut before running
  its VJP, returns the gradient of its input and passes the exact unscaled
  loss sum back. Stage 0 consumes its own VJP and requires `None` past
  the embedding. Only after consuming all W responses may it begin the
  next fill. A short final window has no placeholders. Queue depths are
  derived from W. No out-of-order completion or dynamic window growth.
* An intermediate computes with its own input width and produces its own
  output width. Use `StageInput::Tokens` on 0, `StageInput::Hidden`
  elsewhere. Validate every `StageOutput` against `StageContext`.
  `next_input()` is a detached view for local adjacency. Make a private
  contiguous FP32 host copy for a remote cut. Never serialize a Tensor,
  a view of mutable storage or an autograd handle.

This schedule favors simple bounded progress over steady-state 1F1B.
Simultaneously writing next forward and previous backward on both halves
without concurrently draining them can deadlock under QUIC flow control.
Here each data phase has one direction, a known finite count, pre-admitted
buffers and a terminal consumer. Control replies have a designated reader.
No owner is held across network I/O, no queue is needed to free a slot
that an admission waiter holds, and no child waits for its parent to run
backward before returning a gradient. Absolute timers also bound silence.
The cost is a fill/drain bubble, additional forward compute for replay and
one decision round trip. Independent chains can overlap on different peers.

## 5. Gradient math and commit

### Reduce after accumulation

On admission zero each participating gradient bank exactly once. For the
final stage use `backward_chunked_loss(output, targets, LossOptions {
chunk_tokens: NonZeroU32(256), normalization_tokens: NonZeroU64(N) })`
with the existing `DEFAULT_LOSS_CHUNK_TOKENS` and checked constructors.
Require `valid_tokens = b*T`, valid targets, a finite nonnegative scalar
`loss_sum` and the expected input gradient. No `[N,vocab]` logits buffer.
Return the unscaled FP32 sum as bits for each i. Propagate the input
gradient exactly as computed. Never divide cut gradients by M, T or N
again. `backward_from_grad` consumes the matching output with a detached
FP32 upstream gradient. Only stage 0 returns no cut.

For parameters θₖ at the pinned versions and differentiable loss sums Lᵢ,

```text
L          = (Σᵢ Lᵢ) / N
gₖ         = Σᵢ ∂(Lᵢ / N) / ∂θₖ
||g||₂²    = Σₖ ||gₖ||₂²
           = Σₖ [ Σᵢ ||gₖᵢ||₂² + 2 Σᵢ<ⱼ <gₖᵢ, gₖⱼ> ]
clip       = min(1, 1 / (||g||₂ + 1e-6))
update(k)  = AdamW.step(clip * gₖ) once for every trainable k
```

Parameter sets are disjoint by `Pipeline::from_blocks` and
`StageDescriptor::validate_store`. Exclude cut gradients, input leaves,
loss scalars, Adam moments and weight decay from the norm. Include every
trainable parameter exactly once, including embedding, normalization and
head. For a frozen fallback interval compute the same raw parameter
derivatives on its private copy and include them in the norm. Project
the clipped update onto Partial stages only (§8). Aggregate loss sums in
index order in f64 and divide once. Guard both sum and mean. Keep the
existing Full packed transfer and FP32 reporting behavior.

**Counterexamples.** Two scalar contributions +3 and −3 on one parameter
have zero accumulated norm. Sending 9 + 9 invents 18. On two disjoint
stages with accumulated norms 3 and 4 the correct global norm is 5 and
both get the same scale near 0.2. Independent unit clipping gives a joint
norm near √2 and changes direction. Clipping before passing the VJP also
changes every earlier gradient. Independently filling a worker's batch
from unrelated drivers mixes denominators, versions and objectives.
V1 forbids all four shortcuts, including a timeout downgrade to local clip.

### Numerically safe summaries

Factor the existing optimizer into shared private helpers for checking
registrations, collecting device status, folding norms, computing scale
and applying a verified scale. Preserve the Full path's single packed
device-to-host transfer and status-read tests. The networked path must
separate inspection from mutation.

```text
dₖ = max(abs(gₖ)) if positive, else 1
sₖ = Σ (gₖ / dₖ)²                    device FP32, as in the current optimizer
combine((d,s),(e,t)):
    D = max(d,e)
    return (D, s*(d/D)² + t*(e/D)²)  host f64, empty interval is the identity
norm((D,Q)) = D * sqrt(Q)
```

Require defined, shape/device-matched, finite gradients for every expected
parameter, finite loss and status, positive finite d and nonnegative finite
s. Validate each cut independently. Missing gradient, arithmetic overflow,
invalid count or non-finite status aborts the attempt, including failures
after some CE chunks wrote gradients. Never square an unscaled FP32 norm.
At each node fold local stages in increasing ID order then combine with
the child's prepared suffix. Include the interval and exact parameter
count computed from descriptors. Require `0 < D <= f32::MAX` and
`0 <= Q <= 2 * parameter_count` for nonempty summaries, canonical positive
zero for zero totals, finite reconstructed norm and no negative, NaN or
infinite scalar. The upper bound allows FP32 sum rounding. For a wholly
zero gradient use `(1,0)` and scale 1. Use the actual ratios in the
existing optimizer, including sub-unit positive divisors.

`Prepared` is sent **once**, after M reverse items, with the summary of
the entire suffix, total loss sum, exact N and transcript binding (§6).
The driver combines with its local prefix, normally stage 0. Send the same
total and exact f64 scale bits back to every hop. At a receiver starting
at j, require the **prefix** to cover [0,j), its retained **suffix** to
cover [j,S) and the total to cover [0,S), with the exact parameter counts.
Recompute the total from prefix and retained suffix. Check D exactly and
Q within
`64 * S * f64::EPSILON * max(1, abs(Q_expected))` for reassociation.
Verify the scale bits from the **transmitted** total using the specified
ordered operations, finite `0 < clip <= 1`, and check locally that this
cannot increase the local gradient or leave its norm above
`1 + 1e-5`. A child receives prefix combined with the local interval.
The driver's checked scale is used everywhere. Preserve the same
operation order in DST. Test near-zero, cancellation and extreme values.

This is exact global clipping in real arithmetic for the gradients on
**this** path. It excludes independent trainers and assumes truthful
derivatives. Reassociation, FP32 kernels and microbatch partitioning
can affect low bits. Different stages may start with different applied
SPARTA rounds. Each stays fixed through its own attempted update.

### Local linearization and the unavoidable failure window

1. **Open → collecting.** Allocate one attempt and gradient bank, pin
   generation, parameter versions and local deadline. Initial counters
   are zero. No microbatch changes a master, Adam moment, version, logical
   step, SPARTA balance, baseline or receipt. A rejection invalidates
   the entire bank. A worker never mixes attempts.
2. **Collecting → prepared.** Require all M forwards and backwards exactly
   once, all gates passed, matching loss/count commitments, an unbroken
   child transcript and zero graph leases. Check status and preflight
   version, step and credit headroom. The gradient bank remains exclusively
   owned and mutation-fenced. The reverse summary is a promise to validate
   a timely decision, never permission to step. Prepared has a deadline.
3. **Decision.** The driver checks the whole result and stages its own
   scaled gradients under `no_grad`. Verify finite scaled gradients and
   current eligibility. The **first possible byte** of `Commit` starts
   the uncertainty window. Each downstream receiver requires an exact
   decision, parent FIN and clean EOF with no trailing bytes, verifies the
   prefix, suffix, scale, counts and transcript, stages its scaled gradients
   and rechecks local authorization before transmitting to its child.
   No node forwards a decision after a failed local check. No vote,
   ledger fact, FIN alone or timer can substitute for the decision.
4. **Apply from the end back.** The final owner may now commit. An
   intermediate or driver may commit only after matching child
   `Applied` **and clean EOF**. Fallback returns a checked participation
   acknowledgement with no live update. Use a one-shot local commit
   permit (§7). Inside the serialized command call `optimizer.step()`
   exactly once on the already scaled bank. Fence device completion,
   check resulting weights, increment owner and k parameter versions once
   and record exactly N on k's `StageControl`. Increment the owner's
   authoritative successful-step counter even if the network reply has
   disappeared. Clear gradients, publish the local outcome, then send the
   application receipt upstream and FIN. The driver counts an end-to-end
   success only after its own commit. A frozen prefix driver counts
   a completed fallback call after the first Partial's verified receipt
   and local cleanup. It never increments the Full's step counter.
   QUIC `stopped() == None` acknowledges transport delivery of FIN,
   never an optimizer step.
5. **Abort before decision.** Invalidate the guard, cancel both adjacent
   streams, drop saved inputs/outputs, zero the affected optimizer's grads,
   discard pending metrics/baseline samples and wake parked applies.
   Earlier microbatch VJPs are speculative. No need to subtract them or
   restore Adam. Preserve unrelated optimizer, SPARTA and credit state.
   Compare subsequent Adam updates with a clean control.
6. **Loss after decision.** On timeout, ban or disconnect before local
   commitment, abort locally and report `CommitUnknown` if a child might
   have acted. Under honest ordered execution the possibly committed
   stages form a suffix, excluding frozen positions. A lost receipt can
   leave one side uncertain even when the other side knows it applied.
   Retain any locally committed update and its credit. Do not retry the
   batch, resend a decision, negate gradients, synthesize a receipt,
   or claim rollback of another peer. Close and use a fresh data window
   and attempt ID. Expose lost decisions and divergent step counts.
   SPARTA can subsequently exchange covered weights. It cannot undo Adam
   history or guarantee identical models.
7. **Local failure in AdamW.** The tch optimizer has an infallible-looking
   `step()` API backed by native operations. Validation precedes mutation.
   A panic, failed fence or non-finite result after mutation poisons the
   owner. Stop, suppress publication/save/positive acknowledgement and
   require restart. No in-memory transaction can roll back arbitrary
   native failures or process death. Durable coordinated commit, replicated
   logs, optimizer snapshots and recovery are outside this design.

The suffix property assumes honest forwarding and functioning local
optimizers. A malicious intermediate can withhold a decision or fabricate
a downstream acknowledgement. Each party verifies its direct transcript.
There is no proof of remote execution or Byzantine atomic commit.

## 6. `agora/pipeline/1` wire contract

### Framing and bindings

Define `PIPELINE_ALPN = b"agora/pipeline/1"` in
`src/net/protocol/pipeline.rs`. Keep pure DTOs, bounds, hash functions,
transition validation, scoring inputs and outputs here or in sibling
protocol modules. The caller supplies authenticated peer IDs, clock
values, entropy-derived local IDs and events. No Tokio, Iroh, tch Tensor,
file handle, system time, sleeps, thread spawn, callback into an owner or
global random source in the state machines.

Use one ALPN-specific connection class. A stream carries a single attempt.
No early data, redial, continuation, multiplexed step IDs or stream pooling
after failure. Each control is `u32_le length || canonical postcard(Control)`,
length `1..=1024`, no implicit padding. Require `take_from_bytes` with no
remainder and identical re-encoding. Cap reads before allocation. All
enum ordinals start at zero in declaration order. Digests and IDs are
fixed arrays. Postcard integers follow postcard rules. Fixed LE lengths
and tensor bytes outside controls are specified separately. Floats in
control are IEEE bit patterns, checked on receipt. No unbounded vector,
string, nested error or sender-selected allocation.

```rust
struct Attempt { run: RunId, driver: PeerId, incarnation: u64, seq: u64 }
struct EndpointRef { peer: PeerId, incarnation: u64, epoch: u64 }
struct OpenBody {
    version: u8, attempt: Attempt, pipeline: Digest, contract: Digest,
    client: EndpointRef, server: EndpointRef, edge_seq: u64,
    from: StageId, to: StageId, stages: u16,
    batch: u16, context: u32, micros: u16, window: u16,
    remaining_ms: u32, targets_root: Digest,
    driver_epoch: u64, driver_signature: [[u8; 32]; 2],
}
struct Summary { first: u16, end: u16, params: u64, d_bits: u64, q_bits: u64 }
enum TensorKind { TargetsU32, HiddenF32, CutGradF32 }
struct TensorMeta { kind: TensorKind, rows: u16, time: u32, width: u32, elems: u64 }
enum RejectCode { Busy, Stale, NoRoute, Incompatible, TooLarge, Expired, Invalid, Cancelled }
enum Control {
    Open { body: OpenBody, proof: Digest },
    Admitted { edge: Digest },
    Ready { edge: Digest, end: u16, window: u16, path: Digest },
    Reject { edge: Digest, code: RejectCode },
    ForwardReq { edge: Digest, i: u16, targets: TensorMeta, hidden: TensorMeta },
    BackwardResp { edge: Digest, i: u16, forward: Digest, loss_bits: u32,
                   valid: u64, grad: TensorMeta },
    Prepared { edge: Digest, path: Digest, transcript: Digest, child: Digest,
               suffix: Summary, loss_bits: u64, valid: u64 },
    Commit { edge: Digest, prepared: Digest, prefix: Summary, total: Summary,
             scale_bits: u64 },
    Applied { edge: Digest, decision: Digest, child: Digest, end: u16,
              updated: bool, param_version: u64 },
}
```

The following definitions fix digest inputs. `H(tag, ...)` means BLAKE3
over ASCII `agora-pipeline-v1/` followed by the indicated tag and one
zero byte, then concatenated arguments. Encode one structured argument
as canonical postcard, individual digests as their 32 raw bytes, indices
as LE u16, counters as LE u64. Use exactly the named tags. A control
hash includes its enum tag and payload without the length prefix.

* `contract = H("contract", postcard((run_id, pipeline_digest, limits)))`.
  V3 already binds model, layouts, training policy, inputs and lineage.
  `edge = H("open", postcard(body))`. Proof is keyed BLAKE3 over the
  canonical body using
  `blake3::derive_key("agora-v4 pipeline-request-v1", invite_key)`.
  Use the constant-time hash equality pattern in
  [boundary.rs](../src/net/protocol/boundary.rs). Verify before admitting
  body data. QUIC remote must equal client, local must equal server.
  Require different endpoints, live matching epochs, expected predecessor,
  `from + 1 == to < S` with checked addition, role coverage, version 1,
  matching run, contract and shape, valid budget and time. When from is
  0 the driver is the client. The driver is a compatible stage-0 Partial
  or explicitly enabled fallback root. No wire request to stage 0.
* The driver signs `H("intent", postcard((version, attempt, driver_epoch,
  pipeline, contract, stages, batch, context, micros, targets_root)))`
  once with its endpoint key. Carry the 64 signature bytes as two fixed
  arrays in order. Forward all signed fields unchanged. Every adapter
  checks the signature against `attempt.driver` as in `gossip::decode`,
  and pins that driver's fresh role, incarnation and service epoch in
  addition to the direct neighbor. Check both for bans and invalidation.
  Verify **before** advancing any admission counter. A shared invite
  proof alone would let a relay invent another driver's sequence number.
  The signature covers the intent, leaving window, next hop and remaining
  time to each edge. It does not authorize an optimizer step.
* Attempt seq and per-sender edge seq are positive checked monotone u64s
  minted locally, independent of SPARTA rounds. The driver never reuses
  an attempt. Forward the same attempt, M and targets root through the path.
  Bind the driver to a fresh compatible directory identity. Reserve a
  strictly increasing authenticated edge sequence at admission per
  `(client,incarnation,epoch,local_service_epoch)`. Keep high-water marks
  for the lifetime of the local service, at most 512 distinct client
  registrations. Fail closed at capacity. Do not evict marks to admit
  replays. Restart with a new advertised epoch after draining. Track the
  highest admitted signed sequence separately by driver and incarnation
  with the same bound. Advance both marks together only on Admitted.
  Enforce them across different predecessors. No reconnect to an active
  or terminal attempt. Reordering can cause a safe stale rejection.
  A repeated microbatch, phase or decision on an open stream is invalid.
  Replay protection is local to a service lifetime. It cannot prove fresh
  examples or prevent a dishonest relay from forking a valid intent to
  different receivers.
* `Ready.end` is the exclusive end of the receiver's local interval, exactly
  `to+1` for a Partial and in `to+1..=S` for fallback. Define
  `path = H("path", edge, le16(end), le16(W), child_path)` with an all-zero
  digest for absent child. A parent checks the immediate interval, window
  and equality of the opaque commitment in Prepared. Only the node that
  constructed it knows its child's path and can check that preimage.
  No remote list can instruct the receiver which addresses to dial.
* `targets_root = H("targets", postcard(attempt), le16(M), Y[0],...,Y[M-1])`
  where `Y[i] = H("labels", le16(i), raw_target_bytes)`. Recompute
  incrementally at every hop. Require equality before Prepared. Verify the
  immediate per-item body digests **before** dispatch (§6 below). Re-check
  the final loss total against the ordered sum of the echoed item loss
  bits. These bind messages to one stream. The final stage supplies no
  end-to-end derivative signature.

### Tensor records

Immediately after `ForwardReq` send Targets then Hidden. After
`BackwardResp` send CutGrad only. `i` starts at 0. For edge k → k+1
derive H from `pipeline.stage(k).output` and require the next input to
match. Targets are rank 2 `[b,T]` with wire width 1, exactly `b*T` unsigned
IDs strictly below the verified vocab. Convert to Int64 only on the owner.
Hidden and CutGrad are rank 3 `[b,T,H]`, exactly `b*T*H` FP32 values,
contiguous row-major, same cut on both directions. Verify the exact type,
rank by kind, dimensions, count, context limit, byte products and all
conversions to usize, i64 and offsets against trusted metadata first.
Require `N <= 128 * 65536` as in the data window limit. Cap each logical
tensor at 256 MiB of decoded data and additionally at the local admission
limit. Reject or choose more microbatches before opening. Never truncate.

For each tensor send exactly `ceil(elems/1024)` records, followed by a
32-byte tensor digest. Each record is

```text
  index:u32_le || length:u32_le || payload[length]
  n = min(1024, elems - 1024 * index),  index = 0,1,..., no gaps
  Targets    payload = 4*n little-endian bytes
  Hidden/dH  payload = codec::Raw(Fp32) frame, length = 9 + 4*n
```

Use [codec.rs](../src/tch/codec.rs) `WireCodec::Raw(WirePrecision::Fp32)`,
`encoded_bound`, `validate_header` and the existing finite FP32 pack/unpack
logic. Factor a slice destination for direct decoding into the leased
host input. For raw FP32 check flag byte 6, exact count, exponent length
zero and exact payload length. No FP24 negotiation, exponent compression
or Zstd workspace. Preserve signed zero and subnormals. Reject NaN/Inf
on both send and receive and out-of-range labels before a kernel. Check
record header against the locally implied index, size and remaining
count before reading. Maximum record is 4,113 bytes. A large cut streams
through fixed scratch. Hash and score across the **whole** tensor without
concatenating wire frames or accepting a partially verified gradient.

* `C = H("control", postcard(control))` for the opening data control of an
  item. Tensor digest is `H("tensor", C, postcard(meta), records)` where
  records include all index and length bytes in order. Transmit and check
  this trailer per tensor. Item digest is `H("item", C, tensor_digests...)`
  in the indicated body order. `BackwardResp.forward` must match the
  saved ForwardReq item digest at the same edge and index.
* Maintain per-edge `transcript = H("start", edge, path)`, then replace
  with `H("next", transcript, item_digest)` in the scheduled wire order.
  Require exactly 2M items. `Prepared.transcript` must match and
  `Prepared.child` binds the hash of the child's Prepared control.
  `Commit.prepared` is the exact hash of the receiver's Prepared control.
  `Applied.decision` is the hash of the Commit on this edge and
  `Applied.child` the hash of the downstream Applied. Use the same
  `H("control", ...)` rule and zero for absent child. Retain the local
  child hashes until terminal. `Applied.end` equals Ready.end. Require
  `updated=true` and a valid post-step version for a Partial, false
  and version 0 for fallback. Use no claimed remote version as local truth.

Raw FP32 makes the Full parity oracle meaningful, keeps directional
screening independent of SPARTA precision and avoids competing for the
two native workspaces. Each hidden plus returned cut costs `8*b*T*H`
raw bytes plus targets and framing. For b = 1, T = 64, H = 640 that is
320 KiB plus 256 bytes of targets. FP32 ExpSplit could save bandwidth at
additional CPU cost. FP24 changes both the forward inputs and VJP and
requires specifying the derivative of the compression boundary. Reserve
those choices for a measured, separately versioned extension.

### Pure transitions and termination

Implement `AttemptMachine`, `EdgeMachine`, `ItemCursor` and
`PipelineError`. Feed `handle(now: Duration, event)` validated controls,
record progress, body completion, owner results, peer invalidation and
deadline events. Return bounded actions such as `Reserve`, `OpenChild`,
`ReadTensor`, `Gate`, `RunForward`, `RunBackward`, `Prepare`, `Authorize`,
`Write`, `Abort`, `Release`. Keep IDs and expected phases on every action.
A late owner result can only release its own resources.

| Receiver state | Allowed input/action | Next |
| --- | --- | --- |
| Opening | One authenticated Open, local try-admission | Reject + FIN or Admitted |
| Reserving | Ready child or local terminal, active guard | Ready, or terminal Reject + FIN before data |
| Filling | Expected ForwardReq, two exact bodies, gate, owner, send or finish locally | Next forward or Draining at window count |
| Draining | Expected backward item or terminal local result, gate and VJP | Next reverse, next window, or Checking |
| Checking | Exact child Prepared if applicable, valid local status, zero leases | Send Prepared or driver decides |
| Prepared | Matching Commit and clean parent EOF, authorization | Forward Commit + FIN or apply leaf |
| Deciding | Matching child Applied + EOF if required | Local commit, send Applied + FIN, complete |
| Any nonterminal | Reset, stop, wrong input, deadline, ban, stale generation, cancellation | One terminal cleanup, with uncertainty if decision sent |

Client validates the dual sequence. A rejected opening never receives
tensor data. Finish its request half after Reject and consume clean EOF.
Only a pre-data rejection has an in-band Reject. After Ready, abort both
halves on failure. There is no interleaved abort frame inside a tensor.
Keep the request half open through Commit. A FIN at any earlier required
read is failure. Never parse more than the next legal item or drop a
partially consumed `read_exact` and resume as if it read nothing. Retain
parser offsets across unrelated wakes or retire the stream. Use
cancellation-safe `read` and `write` for resumable progress. Poll both
halves for reset/stop and continue servicing parent cancellation during
child work. A bounded one-byte lookahead can detect EOF/reset while the
next control is pending. Preserve a legal early byte for the parser.
Suspend lookahead while it is full. Use one mutable operation per half,
polling `stopped()` only while the send half is idle and dropping that
wait before the next write. A reset hidden by buffered bytes can be
observed late. The opposite half, latch and absolute expiry remain live.
Race terminal ACK waits with reads, cancellation and deadline. Do not
require either side to await a FIN acknowledgement before servicing the
other half. On drop reset send and stop receive unless already disarmed.
Use codes 1 cancelled, 2 banned, 3 overloaded, 4 protocol, 5 expired,
6 gated. Reset codes supplied by another peer never authorize votes.

## 7. Owner leases and weight safety

### Single writer

Extend [owner.rs](../src/core/server/owner.rs) with a Partial variant and
a private `StageWorker` component in `src/core/server/stage_worker.rs`.
The component runs **inside** the existing owner thread. Do not create a
second GPU executor. Keep every `VarStore`, module, Tensor, optimizer,
SPARTA handle, autograd graph and tensor destructor on that thread. Tasks
carry checked shapes, owned host buffers with reservations, versioned
handles, immutable status and oneshots. Never expose a borrowed tensor
through a pointer, `Arc<Mutex<StageHost>>` or a blocking codec closure.

```rust
struct AttemptKey { attempt: Attempt, service_epoch: u64, local_serial: u64 }
struct LeaseKey { key: AttemptKey, stage: StageId, i: u16, param_version: u64 }
enum SavedForward {
    Replay { input: OwnedStageInput, hidden_hash: Digest },
    Retained(StageOutput),
}
struct StageForward {
    key: LeaseKey, expires: Duration, saved: SavedForward, charge: ActivationPermit,
}
enum WorkerPhase { Idle, Reserved, Collecting, Prepared, Scaled, Committing, Poisoned }
```

Only the owner can construct, consume or remove an entry. Use a bounded
slot array with checked monotonically increasing serials, no clone of a
lease, no lookup by index alone. Each command carries its expected key,
interval, sequence, generation, phase and a cancellation latch. A reply to
a different serial cannot consume a newly reused slot.

| Command | Work at one owner safe point |
| --- | --- |
| `BeginAttempt` | Validate active hosted IDs, generation, shape, caps, control and idle bank. Record parameter versions. Reserve capacity, zero grads, return local key and admissible window |
| `ForwardItem` | Check current key/expiry, construct validated device input, call `forward_stage`, stage an owned host cut, save the lease and return metadata |
| `LossItem` | Final stage forward and chunked backward in one command, returning host cut and loss. Drop output immediately |
| `BackwardItem` | Require a validated gradient capability for this item, remove exactly one lease, check version, run VJP, verify and copy out input gradient, release resources |
| `PrepareStep`, `ScaleStep` | Check coverage, bank, finite status, counters and norm. Then apply and validate the agreed scale to speculative grads only |
| `CommitStep` | Consume single-use authorization, execute §5, publish local terminal outcome and release the mutation fence |
| `AbortAttempt`, `ReapExpired` | Idempotent keyed cleanup. No abandoned reply or task is needed to make this run |
| `Prepare`, `Accept`, `Apply`, `Barrier`, `Save` | Preserve existing SPARTA/session semantics. Apply the mutation rules below. A Partial barrier returns a scoped stamp |

### What the byte limit covers

`StageOutput.hidden_ref().numel() * 4` misses input aliases, internal saved
tensors, attention intermediates and backward workspace. Neither
`StageDescriptor` nor tch exposes a reliable byte upper bound for an
arbitrary autograd graph. **Default to activation checkpointing at the
stage input.** The saved forward lease is a bounded, owned host input
plus metadata, with zero network-wait graphs on GPU. This choice makes a
silent or malicious child unable to hold arbitrary graph memory.

* In the generic path run `forward_stage` in training mode, check finite
  output and copy out canonical values. Save the exact input bytes, hash
  the original contiguous hidden values and drop the entire `StageOutput`
  and every tensor view before sending. For VJP, reconstruct the same
  input on the same owner and pinned module, run `forward_stage` again,
  compare shape and the bitwise hidden hash, then immediately consume
  this **new** output with `backward_from_grad`. No yield or intervening
  command between replay and VJP. Never use Eval as an assumed substitute
  for Train. The final stage needs no replay. The extra S−1 forwards are
  a real cost.
* The generic path requires replay-equivalent training forwards, including
  their derivatives. Both current stage implementations are stateless per
  window. No production model registration changes are required. Document
  that a matching output hash alone cannot prove a matching Jacobian.
  For a stochastic stage, preserve the exact randomness via a model's
  replay contract or keep its original graph. Never reseed a process-wide
  RNG in an RPC, advance running buffers twice or silently accept mismatched
  replay. A mismatch aborts locally without a peer strike. A module with
  hidden mutable state across calls already needs an explicit transactional
  training contract to support rollback.
* Support `Retained` only with an **audited maximum** for all retained
  storage, including saved internals and views. Provide an optional
  `StageModule::retained_forward_bound(rows,time) -> Option<u64>` with
  default `None`. A finite bound opts into retention and is charged in
  full before forward. Retain the original linear `StageOutput` and
  consume it exactly once, checking pointer identity and mode using
  the existing wrapper. Unknown size selects replay, never a guessed
  multiplier. A non-replayable module must supply a safe bound or fail
  capability validation. Exercise both paths using a bounded test stage.
  No hard-coded bounds for specific models in core.
* Reserve by **logical microbatch** at this endpoint. One Partial lease
  covers one stage. A fallback lease covers the whole admitted interval.
  Split its byte permit into disjoint per-stage subentries and shared
  target storage. Count the whole slot once until its last use. The final stage's
  buffered return also occupies a slot until consumed. `max_active_leases`
  limits these slots. Enforce `max_activation_bytes` independently over the
  sum of reservations, including queued host results and cancelled jobs
  still running. No caller can allocate another tensor by lying about H.

Use a checked conservative per-slot bound for a local interval J. For
`n=b*T`, let `Iₖ=8*n` for tokens or `4*n*input_widthₖ` for hidden,
`Oₖ=4*n*output_widthₖ`, `Rₖ` the full retained bound or zero for replay.

```text
A(J) = 12*n + Σₖ∈J (2*Iₖ + 2*Oₖ + Rₖ)
W_local = min(M, max_inflight_microbatches, max_active_leases,
              floor(available_activation_bytes / A(J)))
```

This covers u32 targets and an Int64 copy, owner inputs, host cuts, VJPs
and return buffers. Reuse these allocations in place, including input
replay, and move ownership rather than cloning buffers between queues.
Charge any additional live copy before allocation. Bound metadata by
S, W and M separately. Try-reserve the proposed window before Ready,
shrink to negotiated W, preallocate exact-capacity slots fallibly and
reuse only after last use. Never wait for another slot in a fill. A
slot's clock starts on first acquisition for the item, **before** reading
its first tensor. Include incomplete ingress and buffered replies. Use
`min(attempt_deadline, acquired_at + lease_ttl)`. No refresh by progress.
A partially filled window cannot survive its earliest expiry.

The cap bounds activation **leases**, including host replay storage and
any retained graph. The process byte budget (§10) covers transport scratch.
Resident FP32 weights, parameter grads, Adam moments, device indices,
SPARTA results, the existing feeder and a single command's transient
kernels are separate. Size for at least 4P bytes each of masters and
gradients, roughly 8P bytes of two Adam moments after first use, plus
backend temporaries, allocator headroom and the chunked loss workspace.
Warm/probe the configured maximum shape before service, verify the chosen
mode fits and reject impossible settings. No number inferred from the cut
can guarantee that an arbitrary module's **one** forward/backward fits a
physical device. Never advertise such a guarantee. The bound prevents
unbounded multiplication by network concurrency. Treat allocation failure
before mutation as a local resource fault and native process failure as
outside recovery. Test live tensor lifetimes separately from allocator
caches and RSS.

### Mutation fence

`Sparta::apply_chunks_with` in [tch/mod.rs](../src/tch/mod.rs) scatters
through flat parameter views using `f_index_copy_` under `no_grad`.
A view and a detached tensor can share storage and version counters with
their base. Autograd saves versions for values it needs. A no-grad write
can still increment a saved counter. A later VJP needing the original
matrix can error. Operations that did not save that matrix may instead
complete on inconsistent state. Writing the old bytes back can increment
the counter again. A single OS thread prevents concurrent kernel submission
by application tasks but permits this invalid interleaving across commands.

**Fence the entire step from BeginAttempt through terminal cleanup.** Pin
the actual stage generation, store identity and `param_version` on the
owner. Recheck before every forward, replay, VJP, prepare and commit.
Keep a writer exclusion even after the last graph disappears and while
only accumulated gradients are live. A version assertion is a diagnostic
backstop. It cannot make a write to a referenced parameter safe.

1. `prepare_indices`, eligible `GroupOffer::accept` and snapshot reads
   can run between commands. They see only committed masters and credit.
   Network election, contribution, reduction, follower service and
   receipt publication continue. Never run snapshot mutation, optimizer
   step, bootstrap install, parameter copy, replacement or mutable
   validation on a fenced store. The **owning** step may write only after
   every lease has been consumed and its permit issued.
2. Park at most **one** same-stage `Command::Apply` with its original
   `AllReduceOutput`, reply and `RoundLease` outside the normal queue.
   Mark a writer pending and refuse the next pipeline admission. Keep
   polling the owner. Never await a lease or block the queue at Apply.
   `MultiStageCoordinator` already enforces one attempt per stage.
   A second parked output is an invariant failure. Do not extend the
   transfer clock or hold any SPARTA scratch while parked.
3. Let the current step finish until the earlier of its deadline and the
   configured writer grace `min(pipeline_timeout, round_ms / 2)` from
   parking. On expiry cancel any still reversible step, reap and run
   the writer. If decision transmission began, follow §5 uncertainty
   rules. An already issued local mutation completes first. Service the
   parked writer **before** admitting another attempt, even under floods.
   Reject a new step if its headroom or control checks fail. No sequence
   of new forward items can postpone a writer indefinitely.
4. Recheck the reply, store, run, layout, stage and generation at dequeue.
   Use unchanged `HostSet::apply` → `AllReduceOutput::apply` including its
   per-generation commit lock, `ApplyKind::DelayedCorrection`, preimages,
   poison handling and `RoundLease::finish`. A completed transfer's
   existing validated slots remain usable at an owner safe point. A
   cancelled or superseded output drops its lease exactly once. No late
   generation writes. Preserve the existing cutoff for accepting network
   data. Increment versions and stage round only on positive application.
5. With a snapshot at θ, an intervening successful AdamW step Δ and a
   validated mean μ the live selected values become
   `(θ + Δ) + (Q(μ) - Q(θ_snap))`. The N tokens earned after acceptance
   stay unfrozen. A failed exchange restores only its frozen tokens.
   Retain independent stage progress. A Partial never fabricates a local
   round to advance the fence. A Full fallback copy shares no storage
   with these masters, so live Full updates need no remote fence.

### Cancellation is an owner operation

* Replace the pipeline-enabled owner's unconditional idle `blocking_recv`
  with a wakeable loop. Keep the existing bounded command channel (4),
  add a bounded pipeline mailbox (4) and one coalesced high-priority
  cancellation latch per live attempt. Use `try_recv` plus
  `thread::park_timeout` to the nearest expiry and `unpark` after every
  successful enqueue, cancel and final sender close, or an equivalent
  condition-variable predicate loop. Recheck predicates after wake.
  Owner shutdown must wake a parked thread. No unbounded drop queue.
* Network RAII `AttemptGuard::drop` sets a monotone abort bit and wakes
  the owner synchronously, including on dropped futures or oneshots.
  A timeout task and owner-side clock both cover silent peers. Sweep
  expiry, cancellation, retired generations and closed replies before
  commands, after each native operation and while otherwise idle. In DST
  inject the same monotonic time and explicitly deliver these wakes.
  Do not depend on a saturated ordinary mailbox to cancel. A lost Begin
  reply must still abort the newly opened attempt. Suppress stale output
  after a native call. Release permits only after actual storage drops.
* Keep a one-shot state `Pending → Aborted | Committing → Committed |
  Poisoned`. At local commit preflight exact counters, version successor
  and sufficient token headroom including possible `RoundLease` rollback.
  Check expiry, service/host generation, stop, latch and all direct peer
  pins and the driver pin under a short fence ordered with session invalidation
  and the org ban lock. Transition to Committing there. A concurrent
  ban/cancel wins before that point or observes irreversible local work.
  No native operation, channel wait, connection close or user callback
  under those locks. Retire a generation only after issued mutations
  finish. Keep terminal counters in the owner, independent of the reply.
* Cancellation immediately makes a lease unusable. Physical release is
  at the first owner safe point. A native kernel cannot be preempted
  by dropping a Rust future. Wait for completion/fence before recycling.
  Clear all input leaves, output graphs, scratch grads, buffered host
  results, pending samples and keys on abort. Never touch a newer attempt.
  Test idempotent cleanup even when EOF, ban, expiry and owner stop race.

## 8. Full Trainer fallback

### Serving policy

Fallback is explicit opt-in and capacity limited. Full training always
uses the existing `TrainerOwner::step`, full validation, local feeder,
all S AdamW optimizers and independent SPARTA schedules. Do not hold
live Full parameters frozen across a network wait or allow a remote
backward to accumulate in their `.grad`. Both choices couple local
training to an arbitrary remote deadline.

**Use one private, read-only CPU copy of one contiguous interval per
admitted fallback attempt.** This costs host RAM and CPU time but adds
no resident GPU graphs, GPU model replica or optimizer. Use the same
owner and the existing generic module builder. There is no separate
training thread, optimizer or shadow SPARTA schedule.

* An enabled Full covers `[0,S)` in one record. For a request at j > 0
  start by reserving j before Admitted. If j+1 exists, attempt an eligible
  Partial there. If none is eligible or the bounded pre-admission probes
  fail, extend the local range and repeat. Check and reserve the larger
  interval and reduce the window offer **before** each new probe. Freeze
  the interval on child Admitted or reaching S. No extension after a
  possibly successful admission. Prefer P0 → Full[1,2) → P2 when P2
  can serve. Consecutive missing stages collapse into one interval,
  including a terminal suffix. A later distinct Full can serve a second
  gap. A Full never recursively dials itself. Its single slot returns
  Busy on reentry. Use the same pre-admission retry and deadline rules.
  If a suffix previously failed after admission, use the local cooldown
  at that boundary on the next attempt. Coalescing can then cover a
  longer gap. Reject when the chosen interval cannot fit, never wait for
  another slot. Propagate a failed admitted branch upstream.
* An enabled Full may also supply stage 0 **locally**. When no healthy
  Partial 0 is advertised for a full freshness interval and at least one
  downstream Partial is visible, the lowest eligible Full ID locally
  initiates one fallback prefix using its own separate, domain-separated
  corpus stream. Stop new prefix launches when a healthy Partial 0
  returns. Require an admitted downstream Partial before doing numerical
  work. Never create a second all-Full training loop, accept arbitrary
  token injection at a remote stage 0, steal batches from the normal
  feeder or claim double credit. This is a best-effort routing heuristic.
  Different views can produce independent batches. No election consensus.
* Before Ready, compute an interval-specific memory bound and reserve
  the single fallback slot, activation capacity and CPU replica allowance.
  Probe CPU compatibility and verify capacity before advertising. The
  default replica allowance is 4 GiB for FP32 masters and gradients
  together. Charge `8 * Σ Pₖ` plus any permanent model buffers and a
  256 KiB copy allowance shared by all live slice buffers, including
  any temporary host tensor used by the transfer. Use ≤ 16,384 FP32
  values per slice and reuse the buffers. Charge other persistent
  state separately before admission. Check all individual advertised stages
  at startup. Wider intervals that exceed the allowance return TooLarge.
  The CPU execution workspace and activation budget still apply separately.
  A Full can disable fallback on local resource failure without ending
  healthy training. Withdraw that capability with a new service epoch.
* Build fresh CPU stores and contexts with the same descriptor, token
  contract and pipeline digest, validate stores, and deep-copy current
  committed values in canonical parameter order at one serialized safe
  point. Use bounded D2H slices, e.g. `Sparta::read_canonical_slice` into
  preallocated host storage, and private tensor copies. Check copied
  counts, finiteness and source versions. No aliasing even for CPU Fulls.
  No full checkpoint export, sampled mask reconstruction or call to
  `model.load(Full)`. A copy across multiple safe points must restart
  on a version change. V1 uses one bounded copy command. Hash or record
  the captured versions for diagnostics. Once copied, live Full weights
  can advance immediately. Start with fresh trainable CPU leaves and
  empty gradients. Use the shared parameter-bank checks directly on
  the private VarStores. Frozen means no writes to parameter values.
  Autograd must still compute their gradients.
* Execute the same fill, drain, gate, prepare and decision algorithm on
  these copies. Internal adjacent stages use local checked cuts and the
  same target and normalization, with no RPC or accusation against self.
  Return the correct VJP for j−1 and include each copied stage's accumulated
  parameter norm exactly once. Discard the private derivatives and stores
  on completion or cancellation. Return `updated=false`. No integration
  into Full grads, Adam moments, step count, SPARTA credit or WorkLedger.
  A failure cannot corrupt the Full trainer's bank. The path trains a
  subset of coordinates at a fixed set of sampled versions. Only local
  Full batches update the Full's own copy of those coordinates.

### Prevent starvation

Use one try-admitted slot across all Full stages and both directions of
initiation. Zero queued callers. Separate mailbox, at most one submitted
fallback command at a time. Dispatch at owner-command boundaries. Reap
cancellations first. Give a ready local step the first normal turn and
alternate local and SPARTA turns when both queues stay nonempty. Offer
one pending fallback quantum after a local turn, deferring to a due
SPARTA writer first. No second fallback quantum ahead of a ready local
step. With no local work ready, recheck all queues after each quantum.
A quantum is one bounded copy, one stage forward, one stage replay/VJP,
one bounded final-stage loss and backward, or one stage check. Split multi-stage work at these boundaries.
Never hold a live training graph between quanta. Local `Step` remains
indivisible. If the next fallback quantum cannot run in time, abort it.

Limit *new* fallback attempts to one initial token and one refill per
eight successful local steps, capacity one. Spend on admission, including
self-initiated prefixes. In addition maintain a signed time balance,
initially zero. Earn one ms per nine ms spent on local training, capped
above by the latest completed step duration. Debit actual owner time
for fallback including failed jobs, snapshot, device fence and cleanup.
After the first admission require both a token and positive balance.
If either is missing refuse immediately. Carry negative balance forward.
Apply this test only at admission. An admitted attempt can finish its
bounded quanta without waiting for further earnings. Reaping and reply
delivery never require tokens. When direct training finishes, stop new
admissions and allow the active attempt to finish within its deadline
unless cancelled. The mixed supervisor has a separate idle drain (§11).

This targets at most 10% of combined local and service owner time under
sustained demand, with overshoot bounded by one admitted attempt (M,
interval, memory and deadline limited) including any final native call.
A ready local step can encounter at most one running service quantum.
`--serve-fallback` cannot promise zero wall-clock cost on a shared CPU,
memory bus or link. With fallback off or no demand the Full has no
extra per-step tensor work. With demand its own steps never wait for
pipeline I/O. Very slow CPU copies can make fallback unavailable. Report
the measured cost, debts, refused calls and local throughput. Never solve
overload by increasing the number of native workers or extending leases.

## 9. Pipeline SENTINEL and work

### Score the right population

[ADR 004](004-sentinel-and-org-ban-voting.md) compares a contribution or
mean to a **corresponding local snapshot**. Different text produces
different hidden states. There is no such snapshot for a received cut.
Comparing an activation with the previous batch by cosine or applying
the weight-delta floor to a CE gradient would classify honest variation
as an attack. Implement a dedicated pure `PipelineSentinel` in
`src/net/protocol/pipeline_sentinel.rs`. Share bounded history, order
statistics and strike bookkeeping helpers with
[sentinel.rs](../src/net/protocol/sentinel.rs) without changing its
wire ordinals or its SPARTA thresholds. The current gate uses EMA and
IQR. MAD is an addition for pipeline signals.

| Boundary k → k+1 | Classify at | Mandatory before |
| --- | --- | --- |
| Hidden, direction Forward | k+1 on bytes from authenticated k | Constructing the input leaf or running any forward on it |
| dHidden, direction Backward | k on bytes from authenticated k+1 | Replaying a forward or calling `backward_from_grad` |
| Targets, loss, count, norm and scale | Every consumer | Indexing, propagating, preparing or mutating |

A gated host buffer is a private linear capability
`CheckedCut { key, boundary, direction, item_digest, storage }` created
only after complete validation. Match it against the expected lease and
output contract. Apply the same rules to a fallback **network** edge.
Local numerical failures are owner faults. No one can vote against an
unseen peer on the strength of a forwarded claim.

### V1 scoring rule

Use checked counts and one streaming f64 pass over **all** decoded scalars
in canonical order. Verify structural bindings and finiteness in every
mode. For statistics let z be the hidden value, or `N * dHidden` for a
gradient to remove the known CE denominator. Never change the gradient
used for the VJP. Let `p=b*T*H`, `e=2^-40`.

```text
r = sqrt(sum(z²)/p)            a = max(abs(z))
u = abs(sum(z)/p)/(r+e)        v = a/(r+e)
x = [log2(r+e), log2(a+e), log2(1+v), u]
```

1. Enforce a shared protocol safety envelope even on the first sample
   and in Off and Monitor. All components and intermediates must be
   finite, `a <= 2^20`, `r <= 2^16`, per-token mean CE in `[0,2^20]`,
   labels in range, exact valid counts, sums and summaries as in §5.
   Sender checks the identical envelope **before** emission. A legitimate
   local out-of-envelope result stops that attempt locally, without
   sending a vote-worthy tensor. The generous fixed v1 bounds protect
   warmup from gross explosions. Treat these bounds as engineering
   ceilings. Fail visible capability and health checks if a workload
   needs a different numerical contract.
2. Key populations by `(run_id, pipeline_digest, boundary, direction,
   b,T,H,N,RawFp32)`. No sharing with SPARTA or across adjacent cuts.
   Keep a base distribution of the first two coordinates on **all**
   unflagged committed examples in the population. Use separate shape
   histories for the last two keyed by the base history's **previous**
   median log-RMS bucket `floor(median(x[0]))`, with a separate bucket
   when the reference population is all zero. During initial warmup use
   the available previous median, empty starts in the zero bucket.
   The candidate cannot choose a fresh scale bucket to evade the base
   check. Zero and near-zero gradients are legal. Do not divide by zero
   or reject small gradients merely for being small.
3. Freeze a history view at BeginAttempt. For each coordinate with at
   least `min_warmup` accepted samples compute median, Q1 and Q3 by
   sorted indices `n/2, n/4, 3*n/4` and MAD as the median of absolute
   deviations from that median. Use f64 total ordering, the existing
   EMA update with `ema_alpha`, and `k = iqr_k`. Flag an upper excursion
   only when `x > max(Q3 + k*IQR, median + 1.4826*k*MAD,
   EMA + margin, median + margin)`. Margins in coordinate order are
   `[4,4,2,0.5]`. Thus even a constant norm history tolerates about
   16-fold scale movement. These are initial local policy defaults.
   Calibrate with real traces before release. No statistical rejection
   during that coordinate's warmup.
4. Default `Enforce` rejects any flagged item before math. `Monitor`
   counts adaptive flags but passes otherwise valid frames. `Off` skips
   adaptive classification. Neither issues votes. Structural, hard
   numerical and finite checks always reject. Record only unflagged
   samples from locally successful, completely checked attempts. Merge
   in `(i,boundary,direction,peer)` order after the terminal decision,
   last `window_size` samples per history. Failed attempts, duplicated
   items, flags and late results cannot train their own threshold.
   Bound to 128 populations per endpoint, eight shape buckets per
   population, existing window range 4..=1024 (default 64, warmup 16),
   deterministic least-recently-used eviction with lexical ties. Bound
   pending samples by M and the two external edges. Eviction restarts
   warmup with hard checks intact.

### Strikes and organization votes

* Separate **local rejection** from a durable org accusation. Count
  at most one strike per authenticated peer, boundary, direction and
  distinct admitted attempt. Never multiply by chunk count, upstream
  resets, replayed controls or repeated timer wakes. Keep local adaptive
  and objective violation counters separate. Decay each by one on a
  subsequent completely clean attempt with that same peer and direction.
  Cap counters at the configured threshold, evict zero entries, retain
  at most `2 * MAX_PEERS` keys, oldest event first then lexical key.
  Do not let a sender-supplied sequence jump advance a local strike clock.
* In Enforce a statistical excursion rejects, increments local suspicion
  and triggers route cooldown. **Statistical variation alone cannot cast
  a permanent org vote.** Only attributable, complete protocol violations
  count toward accusation, including non-finite payloads, impossible
  authenticated shapes/IDs and gross finite envelope violations. Require
  `strikes_to_accuse` distinct offending attempts (default two), including
  during warmup. No accusation on incomplete bodies, timeouts, disconnect,
  local overload, incompatible plans, unknown epochs, cancellation, stale
  replies, an unverified opening, a third-party Reject or a local kernel
  failure. A digest mismatch alone aborts without a vote. Do not reuse
  SPARTA's immediate `classify_malformed` shortcut for the pipeline.
* Define completeness at the offending unit. A canonical authenticated
  control with impossible fixed shape is complete by itself. Reject it
  before allocating the advertised body. For a bad numeric word in an
  otherwise well-framed tensor latch rejection immediately. Never expose
  that buffer to the owner. To record a strike, finish hashing only the
  remaining locally expected records of that tensor under the original
  caps and deadline, discarding the bytes, then verify its trailer.
  A cut, reset, framing error or bad trailer during that check ends it
  without a numeric strike. No further tensor is needed.
* Reuse the existing postcard `Accusation` and `FaultKind::MalformedPayload`
  for objective violations so Slice 2C replicas can count them. Define
  a pipeline evidence convention with `accuser=local`, `target=direct
  sender`, `run_id`, `stage_id=k` (left cut), a positive checked local
  incident sequence as `round`, first 16 bytes of
  `H("incident", edge, le16(i), [direction])` as `group_id`, and
  `chunk=0x80000000 | (direction << 16) | i` (Forward 0, Backward 1).
  Use i = 65535 for a step control. Use finite clamped score/threshold
  or zero/zero for malformed data. These fields are diagnostics, never
  scheduler inputs. Identity comes from the signed author.
* Call `Organization::accuse` through the real and simulated adapters.
  Keep `BanTable::should_issue(target,round)` deduplication and the
  signed `ban/<target>` key. A cross-protocol incident-number collision
  can suppress a redundant vote by the **same** author. Quorum counts
  distinct author/target pairs, never directions, stages or roles.
  Default quorum two, zero disables ban enforcement, never ban self.
  Apply received quorum bans in every mode. Local rejection does not
  wait for quorum. A lone victim cannot manufacture a second vote.
  Test real org reconciliation with two independent witnesses.
* On ban, atomically invalidate new dials, route pins, admission and
  reversible commit permits. Cancel all directly affected attempts,
  including both halves and their child operations, remove routes and
  close registered inbound and outbound pipeline connections along with
  existing SPARTA/boundary teardown. Wake route, stage and relay watchers.
  Propagate failure, never a forwarded accusation. Already committed work
  stands. Eventual replication can race a remote decision.

No unsupervised statistic guarantees both acceptance of every honest
distribution and detection of arbitrary poisoning. Finite in-range
sign changes, label substitution, malicious small gradients, false norms,
collusion, poisoned warmup, dishonest votes and new identities remain
possible. A local adaptive false positive loses a batch but cannot alone
ban a peer. Monitor and Off give weaker protection. Retain the trusted
invite and voter assumptions of ADR 004.

### Stage work

Use `StageControl::record_step(N)` once after a successful local Partial
commit. Threshold stays `N * sync_every`. `StageSchedule` freezes credit
at owner acceptance, restores it on rollback and leaves post-snapshot
credit for the next round. Keep `JoinCapable`, paced grants, evidence,
post-SENTINEL reducer `WorkReceipt`, ordinary receiver
`ReceiptAttestation` and `WorkLedger::snapshot` unchanged. An admitted
Partial can lead, reduce, send and attest on its own k. A Full continues
crediting every live stage only for its **own** local steps.

A CPU Observer can trigger participation as the sole receiver of one
positive Normal. It sends `FollowOpen`, pulls covered quantized means,
checks evidence and applies `ReplaceSelected` without contributing,
scoring against stale weights or attesting. A reducer's receipt in this
case can remain **unattested**. Assert attested work with an independent
ordinary receiver, including the ledger's matching evidence-sum check.
Deduplicate within `(peer,run,stage,round,group)` across reducer ranges.
Stage token totals measure work on stages. Summing them over S counts
one example multiple times. Report unique driver tokens separately.
Pipeline receipts and timings are local diagnostics only. They mint no
credit or votes and prove no computation.

## 10. Transport bounds and teardown

### Capabilities and dispatch

Add a private `IrohPipelineNet` and `SimPipelineNet`. Both implement
`StreamTransport` for this ALPN and the existing `Organization` capability.
Do not call `IrohNet::open_bi` on a remote-stage ID. It is stage-scoped
and selects SPARTA. Do not extend `PeerNet` with unrelated methods.
Add statically dispatched capabilities in `src/net/transport/io.rs`.

```rust
trait PipelineOrg: Organization {
    type Watch: MembershipWatch;
    fn route_watch(&self) -> Self::Watch;
    fn routes(&self, run: RunId, stage: StageId) -> Vec<PipelineFact>;
    fn publish_pipeline(&self, row: PipelineRecordV1)
        -> impl Future<Output = Result<DocOrder>> + Send;
}
trait PipelineNet: StreamTransport + PipelineOrg {
    fn now(&self) -> Duration;
    fn budget(&self) -> &ByteBudget;
    fn next_edge_seq(&self) -> Result<u64>;
    fn sign_intent(&self, intent_hash: Digest) -> Result<[[u8; 32]; 2]>;
    fn sign_open(&self, body: OpenBody) -> Result<Control>;
    fn check_open(&self, remote: PeerId, open: &Control) -> Result<Digest>;
    fn pin(&self, route: RoutePin) -> Result<PinnedCall<Self>>;
}
```

`PinnedCall` binds a deployment-specific target ticket, invalidation
signal and generation to a clone used for `open_bi`. Also expose stop,
deadline wake, guarded registration and the local authorization operation
through this private capability. Use concrete associated futures and a
typed owner command port. Both the network adapter and the DST owner pump
drive identical `drive_attempt<N: PipelineNet>` and `serve_edge<N: PipelineNet>`
in `src/net/transport/pipeline.rs`. Only adapters touch QUIC, docs, blocking
execution or virtual clocks. Core supplies the typed port and hosts the
driver and lifecycle in `src/core/server/partial.rs`. The protocol never
imports `Transport` or the owner.

* Register a deferred protocol on the existing router as for
  `DeferredBoundaryProtocol`. Bind a weak transport reference and one
  generation-tagged `PipelineService` slot. A disabled service refuses
  immediately. No second endpoint, gossip engine, relay or SPARTA
  `Opening` variant. A service drop cancels only its matching generation.
  Do not hold a strong router → service → transport cycle.
* Keep a separate bounded registry of pipeline connections and pinned
  streams. Use one bidi per connection in v1. Try-admit at most eight
  inbound openings and two outbound dials per endpoint, one admitted
  incoming attempt, one child and at most one reservation from a given
  caller. Include unauthenticated/idle connections. Take permits before
  spawning handlers. Reject excess by reset/close. Track and reap tasks
  including opening timeouts. No deferred list of Busy callers.
* Check bans before dial, after connect, at stream registration, on
  every delayed owner result and at final mutation. Check actual QUIC
  peer against the pinned endpoint. Serialize registration and ban
  invalidation so a just-dialed connection cannot escape teardown.
  Remove by connection ID and service generation. Take handles under
  locks and close outside locks. Keep existing stage commit ordering.
  Use the active-generation lookup, short service admission guard,
  org authorization and attempt latch in that order for permits.
  Never acquire those maps in reverse from a ban callback. Ban first
  records the fact under org, releases it, then tears down resources.
  Recheck bans inside the permit transaction. No lock spans an await.
* Share the existing half-close semantics and RAII pattern in
  [streams.rs](../src/net/transport/streams.rs). Use separate opening
  controls and lanes. The SPARTA 64 KiB control helper and 1.5 MiB
  `ByteBudget::cpu` workspace are inappropriate for raw pipeline blocks.
  Decode/hash one bounded block at a time, accumulate scalar scores and
  yield at most every 16 blocks even on an always-ready socket. No
  blocking Zstd jobs or per-tensor async task explosion.

### Process-wide accounting

Change [budget.rs](../src/net/transport/budget.rs) `LANE_COUNT` from 12
to 14. Append lanes 12 and 13. Carve 512 KiB from Write only. Keep all
existing lane ordinals, default process statics, `isolated`, `shared_endpoint`,
counter arrays and endpoint-local tracker semantics aligned.

| Lane | KiB | Guarantee |
| --- | ---: | --- |
| Accumulator | 4096 | One full f64 chunk, existing FIFO pacing |
| Contribution | 9728 | Two maximum encoded + decoded submissions |
| Reply | 5632 | Two maximum encoded reply reads plus scratch |
| Write | 5632 | Two maximum SPARTA encodes/uploads after the change |
| Broadcast | 3072 | One maximum shared response |
| Workspace | 3072 | Two 1536 KiB jobs |
| Control | 512 | Eight 64 KiB controls |
| FollowTx | 128 | Eight 16 KiB outbound blocks |
| FollowRx | 128 | Eight 16 KiB inbound blocks |
| BoundaryTx | 128 | Two 64 KiB outbound blocks |
| BoundaryRx | 64 | One 64 KiB inbound block |
| BoundaryBuild | 64 | One 64 KiB build block |
| PipelineTx | 256 | 32 independent 8 KiB send slots |
| PipelineRx | 256 | 32 independent 8 KiB receive slots |
| **Total** | **32768** | **32 MiB** |

At `DEFAULT_CHUNK_ELEMS = 524288`, `BufferCost::new` gives
`wire = 9 + 5*n = 2,621,449`, `contribution = 9 + 9*n = 4,718,601`
and `accumulator = 8*n = 4,194,304` bytes. Two maximum Write reservations
need 5,242,898 bytes, below 5,767,168. Two maximum contributions need
9,437,202 bytes, below 9,961,472. Preserve all existing maximum-frame
tests and add compile-time or unit assertions for these inequalities.

* Before opening or accepting, try-reserve **both** 8 KiB slots at that
  local end. On either failure release both and refuse, without awaiting
  capacity. Hold the pair through terminal stream cleanup. One middle
  peer uses two pairs. In a shared test process count **both ends** of
  every edge, so at most 16 simultaneous complete edges fit. Fail excess
  reservations promptly even when peers share lanes. Never queue while
  holding a slot another call needs to finish. No late acquisition for
  reverse traffic. Avoid separate large control allocations, re-encode
  in bounded scratch and use one record at a time.
* These leases own all transient framing/serialization bytes. Decode
  directly into precharged final activation storage (§7), then move it
  between owner and transport. No uncharged full wire tensor, duplicate
  staging pool, `read_to_end`, per-record growable queue or unbounded
  channel. A dropped async waiter cannot release a permit held by a
  running operation. Keep QUIC windows, OS buffers, docs, model and
  activation storage distinct from scratch metrics as in ADR 007.
* No pipeline use of SPARTA, follower, boundary or workspace lanes.
  Preserve paced accumulator release before Broadcast and fair CPU
  turns. Gate **new** pipeline reservations and bulk record writes on
  `has_sparta_pressure()`, with a cancellable 10 ms recheck. Continue
  reads, tiny controls, timers and teardown. Apply a process-shared
  token bucket for tensor egress with 64 KiB burst and default
  32 MiB/s if unspecified. Otherwise cap at half advertised bytes/s
  (`max(1, floor(mbps * 1_000_000 / 16))`). Use the minimum positive
  configured rate across active services sharing the budget. The
  boundary bucket retains its existing quarter-link policy. Charge
  actual record bytes before writing. Throttling never extends deadlines.
  It can expire an overloaded pipeline. Dedicated lanes protect SPARTA
  admission, without guaranteeing physical link or GPU quality of service.

### Deadlines, errors and shutdown

Use elapsed monotonic `Duration` in the core. Set a driver deadline at
reservation start. Propagate **remaining** whole milliseconds at each
child Open, checked positive and rounded down. On receive compute the
earlier of the local configured timeout from opening and receipt time
plus the advertised remainder. Recheck the parent deadline independently.
Transmission delay can make a child's local expiration later than its
parent's. Cancellation and the child's own hard TTL bound the orphan.
Never compare different machines' monotonic clocks or use docs time for
execution. No retry, heartbeat, control, partial body, CPU completion or
ACK renews a deadline.

Cap initial dial/first Open parsing at `min(3 s, remaining)`. After
authentication every read, write, owner enqueue/reply, throttle,
reservation, decision and FIN is bounded by the earlier applicable
item/attempt deadline. Bound lack of progress **within an active tensor
transfer** to `min(5 s, remaining)`. A peer legitimately waiting for
downstream computation is governed by its absolute lease and attempt
clocks. Check `now >= deadline` before accepting results. On ambiguous
races prioritize stop/ban/expiry over new work, subject to §5's already
issued commit permit.

| Internal error | Action | Vote |
| --- | --- | --- |
| `Busy`, `NoRoute`, `BudgetFull`, `StaleEpoch` | Bounded pre-data refusal, retry policy §3 | Never |
| `Incompatible`, `TooLarge`, `BadPlan` | Skip incompatible candidate, fail local impossibility before launch | Never |
| `Auth`, `Replay`, `WrongPhase`, `Malformed`, `BadDigest` | Reject/reset offending stream and abort reversible work | Only §9 attributable violations |
| `ActivationRejected`, `GradientRejected` | Drop before forward/VJP, cancel path, quarantine source | Only §9 objective strikes |
| `Expired`, `Reset`, `PeerGone`, `Banned`, `Cancelled` | Invalidate keys, close both edges, reap and rotate | Never |
| `InvalidLoss`, `InvalidGrad`, `ReplayMismatch`, `StaleVersion` | Discard bank, surface local failure, stop on invariant breach, no fabricated peer fault | Never from local math |
| `CommitUnknown` | Record actual local state and uncertainty, no replay | Never |
| `Poisoned`, `OwnerStopped`, `CounterExhausted`, `Invariant` | Stop service and runtime, suppress unsafe save, preserve error | Never |

On cooperative termination stop launching and accepting attempts first.
Cancel reversible work, wait for issued owner mutations, flush terminal
responses within the original deadline, close service admission and
publish the offline record with up to 2 s local acknowledgement grace.
Cancel and reap every handler, guard, wake timer, dial, watcher and child
task. Drop senders and await owner reap acknowledgement. Process or drop
parked outputs before waiting on coordinator drain. Stop launching rounds,
drain accepted ones, perform the existing final eligible drain on normal
completion only, and abort/reap stragglers on stop within
`min(30 s, round_timeout)`. Keep session generations live until issued
work finishes. Verify `StageControl::assert_clean()`, await the scoped
barrier and save only a healthy owner version. Allow follower grace.
Close each session and feeder, then use shared `Transport::wait_closed`
and join the owner off-runtime. Stop relay last in transport teardown.

Extend `Transport::start_shutdown` to fence pipeline registrations, cancel
streams, invalidate service slots, and await pipeline trackers as well as
budget jobs on every error path. Retain `OnceLock<Shutdown>` and the
separate public five-second waiter. A cancelled waiter cannot cancel the
cleanup task. Never wait for a sibling endpoint's shared bytes to reach
zero before shutting down this endpoint. Report primary and cleanup errors.

## 11. Runtime, CLI and local groups

### Library and command surface

Keep existing `TrainingConfig`, `TrainOptions`, `ObserverConfig` literals,
`run`, `run_with_options`, `run_with_stop`, `run_local` and offline plan
generation working. Introduce an additive API re-exported by
`src/core/mod.rs`. Factor shared startup/teardown in `runtime.rs`.

```rust
enum PipelineRole { Partial(StageId), FullFallback }
struct PipelineOptions {
    role: PipelineRole, plan: Option<RunPlanV1>,
    microbatches: u16, max_inflight_microbatches: u16, max_active_leases: u16,
    max_activation_bytes: u64, timeout: Duration, lease_ttl: Duration,
    fallback_replica_bytes: u64,
}
impl TrainingConfig {
    async fn run_pipeline_with_stop<M: ModelSpec>(
        self, model: M, train: TrainOptions, pipeline: PipelineOptions,
        stop: CancellationToken, report: impl Fn(Progress),
    ) -> Result<()>;
}
```

The existing APIs select ordinary Full. Use a shared internal runtime
with optional pipeline options or an equivalent typed role dispatch.
The CLI resolves plan-derived inputs before calling validation. The
library verifies them again against the supplied config. No new global
environment variables. Keep wire DTOs, owner commands, guards, stores
and commit permits crate-private. Document public types and errors.

Extend `TrainArgs`, `FileConfig` and `ResolvedTrain` in
[src/cli/mod.rs](../src/cli/mod.rs). Use typed optional fields so
explicit values can be distinguished from defaults. CLI overrides JSON,
then use the verified plan for omitted shared inputs, then existing
defaults. Accept the corresponding snake_case JSON names in this table
under the existing strict 1 MiB trainer config. Keep `role="trainer"`
for both trainer scopes. The optional role guard rejects Observer config.
Do not add any of these fields to `ObserverFileConfig`.

| Train flag | JSON field | Default and validation |
| --- | --- | --- |
| `--stage K` | `stage` | Absent means Full. Zero-based u16, `0 <= K < S`, S ≥ 2 |
| `--run-plan FILE` | `run_plan` | Required for direct k > 0 and for Partial Observer bootstrap. Optional on driver and Full fallback. Bounded strict `RunPlanV1` |
| `--serve-fallback` | `serve_fallback` | false. Opt-in Full only, S ≥ 2, requires networking |
| `--pipeline-microbatches M` | `pipeline_microbatches` | 1. Driver choice, `1..=B`, B divisible by M |
| `--pipeline-max-inflight W` | `pipeline_max_inflight` | 1. `1..=8`, negotiated downward per attempt |
| `--pipeline-max-leases L` | `pipeline_max_leases` | 2. `1..=8`, require configured W ≤ L |
| `--pipeline-max-activation-bytes A` | `pipeline_max_activation_bytes` | 268435456. Integer `65536..=8589934592`, checked usize, enforce §7 |
| `--pipeline-timeout-ms D` | `pipeline_timeout_ms` | 30000. Integer `100..=600000`, whole attempt including reservation and decision |
| `--pipeline-lease-ttl-ms T` | `pipeline_lease_ttl_ms` | D. Integer `100..=D`, item residency limit |
| `--fallback-replica-bytes C` | `fallback_replica_bytes` | 4294967296. Integer `65536..=68719476736`, checked usize, fallback only |
| `--local-roles LIST` | `local_roles` | Absent means existing all-Full protocol. Comma-separated CLI or JSON array of `stage=K`, `full`, `fallback`, `observer`, in worker order |

* Preserve `--join INVITE` / `@path` and direct Create when omitted.
  No `--stage` plus `--serve-fallback`, no Solo pipeline flags, no
  pipeline settings on an unconfigured ordinary Full, no direct worker
  settings with `--local-roles`, no private `--worker` overrides.
  Reject direct role selectors with `--local`. Only the role list
  selects mixed workers. Reject `--local-roles` without `--local N`.
  `plan` rejects role selectors, imported plans and serving options.
  Keep `pipeline_stages` versus `pipeline_cuts` exclusive. An imported
  plan supplies the split if neither was given. Reject conflicting fields,
  run identity, limits, forged scope and impossible arithmetic before
  binding a public service.
* Only Full and stage 0 need `--data`. Reject explicit data on a direct
  k > 0, never inspect the default path there. Use the local catalog
  model and `model_dir` even with an imported plan. Full and stage 0
  can use `--write-run-plan` for direct runs deriving a plan. Reject
  simultaneous import/export. Keep JSON `bootstrap_from_observer` with
  lowercase hex `peer`, optional `snapshot_id`, `timeout_secs` (existing
  resolver default 600) and `min_stage_rounds`. No automatic trust.
* Treat M on a non-driver as a config value for local validation/examples
  only. Validate and accept any legal driver M that fits. No downstream
  resplitting. Reject an explicit impossible driver shape before starting.
  Use checked step and rollback headroom as in `TrainingConfig::validate`.
  Keep `sentinel` and `ban_quorum` as existing local policy. Device,
  threads, admission and timeout settings are local. Continue rejecting
  local-mode internet, relay and embedded relay settings.

Example direct run with a shared two-stage trainer config and a worker
config containing local asset paths, with the driver's emitted invite
stored privately in `invite.txt`.

```sh
agora-server plan --config two.json --data data --out run.json
agora-server train --stage 0 --config two.json --run-plan run.json --data data
agora-server train --stage 1 --config worker.json --run-plan run.json --join @invite.txt
agora-server observe --run-plan run.json --join @invite.txt
agora-server train --config two.json --data data --serve-fallback --join @invite.txt
```

### Driver, worker and reporting

Use the current fair selection over coordinator completions, membership
wakes, health, stop and ticks. Add at most one tracked driver attempt,
service completions and terminal owner events. Never await an entire
network step inside the branch that must drive SPARTA. Only pull a
driver window when a route may be usable and the previous attempt is
terminal. If no body was sent, the unsent window can be reused with a
fresh ID. After data dispatch discard an aborted window, including the
not-yet-sent rows. Continue with the next window. Renew the driver
no-progress deadline only on a confirmed success. Use
`max(startup_timeout, 2 * pipeline_timeout)` for initial path discovery
and subsequent no-progress intervals. Exit with an explicit error after
expiry, preserving diagnostics and orderly cleanup.

For direct Partial 0, `steps` counts successful end-to-end updates.
For direct k > 0 it caps successful local updates across all drivers.
A worker remains available while idle until its limit, a configured
`leave_at`, stop or terminal health failure. A driver finishing cannot
unilaterally stop a shared worker. Heterogeneous routes can leave workers
idle or terminate a route early. Use the supervisor for finite group
lifetime. Full `steps` and `leave_at` count only local Full optimization.
Keep Full validation and final Full save unchanged. A Partial's final
save uses `save(LoadScope::Stage(k), Some(owner_version), ...)` and a
stage-qualified no-clobber prefix. No invented full validation loss,
unhosted peer counts or complete image stamp. Evaluate a composed
checkpoint separately for held-out validation.

Add structured, serializable `Progress` variants in `src/core/progress.rs`
and exhaustively handle them in [output.rs](../src/cli/output.rs) and
the supervisor. Keep existing Full/Observer lines and `RoundCompleted`
semantics. Emit counters at the reporting cadence and a final summary.
Coalesce repeated transient faults. Use bounded labels and explicit
optional values.

| Event | Required fields |
| --- | --- |
| `PartialStarted` | role, peer, run, pipeline digest, S, k, layout[k], device, hosted parameters, owner version, stage stamp, live k Normals, local limits, optional driver corpus count |
| `StageBootstrapped` | source, snapshot ID, selected k, applied round, param and owner versions |
| `PipelineReport` | driver/worker/fallback, step, attempts, prepared, local commits, confirmed chains, unknown decisions, aborts by class, M, negotiated W, real tokens/s, optional successful mean CE, forward/backward bytes and latency, route changes, Busy and unavailable counts |
| `PipelineHealth` | active/peak leases and bytes, TTL and cancellation counts, replay mismatches, pending apply age, pipeline lane peaks, sentinel monitored/rejected by direction, strikes, votes, bans, fallback calls, copied bytes, CPU time/debt, local Full step rate |
| `PartialReport` | k, step, owner and parameter versions, round, credit, SPARTA attempts/applies/remote coverage and bytes, optional loss, final flag |

Report full IDs only where existing operator output uses public identifiers.
Never print tokens, tensor contents, directory tickets, proofs, private
control frames, invite keys or sensitive model data. Preserve the intended
direct `Progress::Invite` exception. No ticket in local logs or telemetry.

### Mixed `--local`

```sh
agora-server train --config two.json --local 3 --local-roles stage=0,stage=1,observer
agora-server train --config two.json --local 2 --local-roles stage=0,fallback
agora-server train --config three.json --local 4 --local-roles stage=0,stage=1,stage=2,observer
```

Keep the existing all-Full supervisor, `compute_local_cohort_digest`,
Prime/Primed assertions and worker fault tests intact for an omitted role
list. In [local.rs](../src/cli/local.rs) add a distinct versioned private
mixed path. Use the same bounded 1 MiB canonical frames, one randomly
generated invite key, child watchdog, startup deadline and all-child
kill/reap policy. Validate list length equals N in `2..=256`, a Partial
0 exists, every later position is covered by a Partial or enabled fallback,
and IDs, roles, plan and memory limits are valid. Reject `leave_at`,
direct bootstrap, public plan export and a fallback-only config field
when no fallback worker exists. Require a reachable path within the
configured interval caps. A plain Full supplies no missing RPC stage.

1. Parent derives the expected plan and all layouts independently from
   the catalog, corpus and source. Pass a typed role, plan, limits,
   index and key in private Init. Use existing `Transport::bind_local_with_sentinel`
   in each child. Inject the prebound transport into the Observer runtime
   too. On all Bound responses, deliver the complete unique address/role
   roster for org sync and a per-stage contact projection for gossip.
   The parent does not construct a second model or a second endpoint.
2. Compute for each k sorted `Normals[k]` = Fulls plus Partial(k), and
   sorted `Observers[k]` separately. Use
   `H("local", postcard((run,pipeline,layouts,sorted_peer_roles)))`
   plus the child's exact hosted IDs and observed sets in Ready. Compare
   all fields at the parent. Verify the live projected sets on every
   hosted stage and matching fresh pipeline contacts. Do not compare to
   an all-worker intersection or seed a round-one cohort from the entire
   roster. Disable the existing all-seed shortcut for mixed workers.
3. Replace the mixed Prime barrier by `Ready → Serve → Serving → Go`.
   Publish the §3 record after local controls are installed and **before**
   waiting for any other contact. Keep RPC admission closed until Serve.
   Ready certifies model, contacts and controls. Serve enables receive
   loops and Observer pulls. Serving means a worker can accept without
   taking a training step or waiting on a driver. Only after every
   Serving acknowledgement does Go release drivers and local Full steps.
   No barrier requires a downstream gradient before its producer starts.
4. Parent supervises the configured successful steps per driver and Full,
   keeping all services, observers and stage coordinators live until
   producers have finished. Downstream Partials in mixed mode run to
   parent Stop, with checked credit limits derived from driver counts
   and actual local commits. A Full finishing first parks its feeder
   and stays available for a bounded idle service drain. While there
   is **no** local work left in this mode, refill one idle service
   token per second, replacing both §8 admission counters in this phase.
   Keep one attempt in flight and all resource and deadline limits.
   This avoids starving the remaining driver. Do not extend
   direct Full lifetime this way. Parent bounds lack of progress as for
   a driver. Require actual first path and per-role credit evidence.
5. Add a private `WorkerMsg::PipelineTerminal` per admitted attempt
   per worker, separate from coalesced operator output. Include attempt,
   reporting peer, interval, adjacent IDs, incoming/outgoing edge and
   decision hashes when present, disposition and local credit. Emit
   after owner cleanup even if the transport reply was lost. Match
   both ends of each edge on confirmed paths. Keep at most two unmatched
   attempts per driver at the parent. In mixed mode withhold the next
   driver start until evidence for its preceding success is acknowledged.
   Retire clean pre-decision aborts on the driver's terminal event,
   keeping a sequence watermark to discard late abort reports. Any
   contradictory positive credit fails the run. Bound waits with the
   supervisor watchdog. Fail the fixed-roster run
   on uncertainty, holes, duplicate or overflowing evidence. Require
   contiguous coverage, matching endpoint IDs, zero Observer participation
   and exactly N credit on each committing Partial, no fallback credit.
   Validate SPARTA agreements by `(run,k,round,group_id)` with matching
   sorted rosters and modes on both ends. A stage with two Normals needs
   a shared positive remote exchange. A singleton with an Observer needs
   an actual covered pull and matching trainer group. A lone Normal with
   no receiver has no possible exchange. Require a real local step and
   its credit there. Do not demand a trainer's `remote_elems > 0` when
   its only peer has zero weight. Require each declared Partial to have
   done work or report incomplete topology coverage.
6. Hold services open for the bounded final eligible rounds. Stop new
   attempts, drain, collect final scoped reports, Observer full save,
   trainer saves and Done, and validate actual exit status. On malformed
   evidence, stalled phases, missing coverage or a failed child, stop
   and reap all workers. Keep independent direct-process tests for late
   join and failure scenarios outside this fixed local roster.

## 12. Implementation waves

Each wave adds its own unit and negative tests. Keep public serving off
until the end-to-end gates pass. Paths are relative to the crate root.
Declare new modules in the inline tree in `src/core/mod.rs`,
`src/net/protocol/mod.rs`, `src/net/transport/mod.rs` and `src/net/mod.rs`.
Preserve `#![deny(missing_docs, rustdoc::broken_intra_doc_links)]`.

| Wave | Files and changes | Exit condition |
| --- | --- | --- |
| **3A — Sparse ownership and bootstrap** | `src/core/server/{owner,runtime,descriptor,bootstrap}.rs`, `src/core/averaging/{coordinator,state_averager_sparta}.rs`, `src/net/transport/boundary.rs`, `src/tch/boundary.rs`, `src/models/{spec,checkpoint,toy}.rs`. Add scope-aware loading and stamps, ID-keyed control and completion, private verified Stage install and scoped save | A lone stage 2 starts from a plan without Parquet, installs exactly one verified store and averages on 2. V2/V3, Full/Observer and boundary goldens unchanged |
| **3B — Owner and optimizer** | `src/data.rs`, `src/models/{stage,loss,pipeline}.rs`, `src/core/optimization/optimizer_sparta_async_nstep.rs`, `src/core/server/{owner,stage_worker}.rs`, `src/tch/mod.rs`. Extract checked status/clip helpers, row splitting, keyed leases, replay, abort, commit and writer fence | Local in-memory S=2,3 oracle passes, including M > 1, no leaked graph, no stale VJP, parked apply completes |
| **3C — Pure protocol and gates** | `src/net/protocol/{pipeline,pipeline_directory,pipeline_sentinel,sentinel}.rs`, `src/tch/codec.rs`. Canonical wire, transitions, summaries, eligibility, deadlines, replay and gate histories | Golden bytes, adversarial parser, schedule and score tests pass with supplied clocks. No network or tensor dependency in transitions |
| **3D — Routing and transport** | `src/net/transport/{io,mod,org_doc,gossip,pipeline,budget,streams}.rs`, `src/net/sim.rs`. Typed capabilities, real docs, service lifetime, raw block driver, ban teardown, fourteen lanes and virtual pipes | S=2,3 simulated and real bounded exchanges use the same handlers, no other-stage progress or scratch starvation, cancellation at every handoff |
| **3E — Partial runtime** | `src/core/server/{partial,runtime,owner,stage_worker}.rs`, `src/core/progress.rs`, `src/cli/{mod,catalog,output}.rs`. Wire driver, worker, coordinator, reporting, plan import and stage-only saves | Actual Toy Partial steps, loss reduction, SPARTA and late Observer bootstrap over loopback, attack and uncertainty cases |
| **3F — Full fallback and mixed groups** | `src/core/server/{fallback,owner,runtime,observer}.rs`, `src/cli/{local,mod,catalog,output}.rs`, `src/net/transport/test_hooks.rs`. Frozen CPU intervals, service accounting, separate mixed startup and evidence | Full baseline survives hostile demand, priority and gap tests pass, mixed supervisor verifies steps, saves and graceful stop |
| **3G — Release** | `tests/{simulation,elastic,training,transport_scale,device_training}.rs`, `tests/support/{mod,watchdog}.rs`, `README.md`, `arch/README.md`, `TODO.md` | Complete §13, publish resource and throughput measurements, CLI and trust limits. Mark implemented only after these gates |

### Deterministic simulation adapter

Extend [sim.rs](../src/net/sim.rs) within 3D. Use **one** fabric and
one `SimEndpointState` per peer. Keep the existing `add_node` wrappers
for legacy tests. Add `add_node_at(id,k,initial,sentinel,budget)` for a
single real initial stage, and a pre-subscription endpoint path for
bootstrap. Never transiently join or broadcast 0 for an unhosted node.
Keep `SimStageState::start_expiry` per registered stage. Use an additional
directory freshness wake and attempt deadline wake, without polling or
a duplicate stage timer.

* Add `SimProtocol::Pipeline`, a service slot, route watch, latest verified
  rows, connection/guard registry and per-lane live counts. Replicate
  signed-author-equivalent docs facts through partition, drop, replay
  and `sync_org_topic`, using virtual Unix and monotonic clocks. Reuse
  production order, validation, revocation, ranking, admission and gate
  code. Use a deterministic invite key and seeded endpoint keys with
  their actual public peer IDs for pipeline tests. Check the real driver
  signature and edge proof. Derive separate RNG streams for routing
  jitter, data and fault scheduling. Do not consume SPARTA group bytes
  or production entropy. Iterate ordered maps, use deterministic tie
  breaks and explicit timers.
* `SimPipelineNet::open_bi` creates two `pipe_pair` halves with correct
  sender IDs and `Direction::{Request,Response}`. Reuse the window,
  partial-write, FIN/ACK, reset/stop and cancellation model. Recheck
  bans, partition, both registrations and stop after simulated dial
  latency. Track handlers in the target's task set. `apply_accusation`
  and node stop invalidate the same guards as Iroh. Never use the
  no-op accusation methods of `SimBoundaryNet`.
* Use current-thread paused Tokio. Place non-Send CPU Toy tensor state
  in a serialized local owner pump, e.g. a `LocalSet` owner with the
  same typed command ports and `StageWorker` handlers. No real owner
  thread, elapsed wall timer or `spawn_blocking` deciding simulated order.
  Run numerical commands inline, one at a time, with deterministic
  injected cost events and explicit yield points. A blocked completion
  still owns its permit. Use the same status, clipping and commit code.
* Factor `SimStage::run_round` into owner snapshot and apply callbacks
  around the real `elect` and `execute`, preserving the current wrapper.
  Move a validated result and live `RoundLease` through the same parked
  writer path. Never borrow `&mut Sparta` or a tensor lock across a
  network await in the interleaving tests. Use actual live masters for
  both VJPs and SPARTA. Two independent mock arrays cannot catch a
  LibTorch version-counter bug.
* Add keyed barriers at admitted, first label, first/last hidden block,
  forward saved, child waiting, last gradient byte, gated, VJP complete,
  Prepared, scale checked, decision first byte, local permit, Adam step,
  before Applied, FIN, cancellation and parked apply. Use
  `StreamFault::{CutAt,FlipAt,StallAt}` for wire damage. Add a distinct
  test-only sender transform **before** encoding/hashing so Byzantine
  tests can submit correctly framed hostile data. To test non-finite
  raw words bypass only the test sender's finite check and recompute
  the trailer. Never add a production bypass.

## 13. Verification and release gates

The following are acceptance tests for the implementation. Test hooks
are behind `test-hooks`. Live tests use channels, watch revisions, owner
barriers and finite watchdogs. Do not rely on an arbitrary sleep to let
another peer join. Keep all existing regressions.

### 13.1 Pure and owner tests

| Suite | Required checks |
| --- | --- |
| Plan and scope | Balanced and equivalent cuts agree. Mismatched assets, skipped non-finite tensor, source hash, corpus, LR bits, limits, seed, stage index, dense fake stamp and duplicate ID fail. Stage 2 is slot 0. Test `ToyCausalLm::built_stage_count` with no access to a downstream data directory |
| Bootstrap | Unequal rounds [7,4,9] and versions [9,6,11], owner 14. Fetch stage 1, verify image floors, install round 4/version 6, next eligible successor 5 absent a higher remote floor. Reject wrong ID, stale k with newer sibling, changed incarnation, revoked pin, malformed spool and cancelled install. Test absent inline index, failed optimizer build and no live swap |
| Directory | Golden key, cap, canonical postcard, author/key/address substitution, relay policy, missing content, wrong hash, invalid higher order, equal timestamp tie, replay, local clock jump, future skew, eviction, failed publish, offline/online coalescing and rotation. Permute merges. Verify monotonic first-seen and retained order bounds |
| Codec | Fixed byte vectors for every control, raw signed zero, subnormal, tail, target 0 and vocab−1. Reject wrong proof, substituted driver, forged high sequence without moving either replay mark, wrong source, role, run, recipient, contract, cut width, index, counts, codec, FP24 substitution, invalid ID, overflow, huge length, noncanonical varint, duplicate, trailing data, premature FIN and invalid body/trailer. Exercise one-byte input and every truncation prefix |
| Machine | Enumerate actions in every phase, stale owner results, simultaneous stop/expiry, repeated decision, invalid prefix, missing Prepared, early Applied, duplicate i, underflow and counter wrap. Assert one cleanup, one irreversible transition at most and no action after termination |
| Optimizer | Norm 3/4, +3/−3 cross terms, zero, tiny and extreme gradients, invalid CE in a later chunk, missing gradient, bogus scale and suffix, loss mismatch. Compare the next two steps to a clean optimizer to catch hidden moment updates. Retain existing Full one-status-read assertions |
| Owner | Keep a real saved matrix VJP alive and deliberately mutate an isolated negative-control store via `no_grad` and `index_copy_`. Require a fallible backward error on a saved weight. Repeat with actual queued SPARTA and Adam commands under the fence. Require unchanged tensor `internal_version()` while live, correct VJP and delayed correction. Test replay hash mismatch separately. No test passes by merely swallowing a panic |
| SENTINEL | Default warmup 16, threshold frozen within attempt, bounded EMA/IQR/MAD, scale jump after warmup, nearly zero honest cuts, different b/T and boundaries, simultaneous attack directions, history eviction/decay and duplicate suppression. Off/Monitor never accuse. Hard violations fail in all modes. No vote on ordinary high variance or cancellation |
| Admission | Exact byte sum and maximum `BufferCost`, impossible window, double slot acquisition, dropped Begin reply, queue saturation, cancelled native operation, parked writer expiry and post-commit cancellation. Assert counts only drop when actual owners release storage |

### 13.2 Shared numerical fixture

Use [ToyCausalLm](../src/models/toy.rs) under
`cfg(any(test, feature = "test-hooks"))`. Create a single verified fixture,
open it read-only in children. Write 200 nonempty rows of `"abc"` via
`tests/support/mod.rs::parquet`. With Toy tokens this yields repeated
`[0,1,2,3]` including EOS. Physical validation rows 99 and 199 are
excluded from training. The deliberately easy distribution makes the
loss test insensitive to per-peer document shuffling. Include a second
asymmetric varying-row fixture for index and target-shift parity.

Use CPU, one tensor thread, B=4, T=8, N=32, LR=0.01, default AdamW,
FP32 cuts, FP32 SPARTA, `sync_every=4`, M=1 and M=4/W=2, and a short
last window M=4/W=3 (L ≥ 3 at all hops) in the ordering test.
Use 32 confirmed steps for the learning test. Compare the **same four fixed held-out windows** on
the initial and final composed model at safe points. Require finite
loss and gradients throughout, final held-out CE at least 0.1 lower,
and mean CE of the last four successful batches below that of the first
four. Also require positive parameter changes on each trainable stage.
For parity freeze SPARTA and fallback, use identical initial values and
one preselected batch. Check the first clipped step and a subsequent
step with nonzero Adam moments. For real training enable SPARTA separately.
Do not use an Observer's moving partial coverage as the numerical oracle.

### 13.3 Virtual time — `tests/simulation.rs`

Use `#[tokio::test(start_paused = true)]`, current-thread scheduling,
`SIM_SEED` overrides and replay seeds 3, 17 and 991. Start with a
1,024-byte window, 0–2 ms link latency, no loss, 30 s attempt deadline
and a 300 s virtual watchdog. Use explicit smaller deadlines for fault
cases. Generate exact fault offsets from recorded canonical controls
and counts. Check success and useful progress before deadlines.

| Proposed test | Stimulus and oracle |
| --- | --- |
| `dst_partial_chain_learns_and_replays` | S=2 then 3, one real stage per distinct endpoint. Run the fixture for M=1 and M=4/W=2. Require 32 commits and 1,024 local tokens per stage before exchanges, exact VJP indices, no unhosted state and loss reduction. Repeat with concurrent rounds and Observer. Replay traces twice and in a fresh process |
| `dst_partial_window_flow_control` | S=3, M=4/W=3/L=3 then tail 1, tiny 7-byte windows, slow reverse reader, one receiver negotiates W=1, varying cut widths in a test model. Assert actual overlap of different forwards when W > 1, ordered VJPs, no writer waiting for a reverse read during fill, zero duplicate application |
| `dst_partial_directory_recovers` | Two stage-1 contacts know only a stage-0 seed. Drop first advertisement, reconcile, expire at 30 s, replay old order, publish higher epoch, rotate address, withdraw/re-advertise during a pinned attempt. Check selective subscriptions, cooldown, healthy Partial before fallback and zero unhosted progress deliveries |
| `dst_partial_lease_exhaustion_and_expiry` | Two drivers contend for one middle owner. Max leases 1 then 2. For L=2 and W offered at 2, inject residual admission capacity A−1, A and 2A with a test reservation inside the legal byte cap. Require TooLarge, W=1 and W=2 respectively. Stall after first forward, advance to TTL−1 tick and check Busy does no work. Abort exactly at TTL, zero state after reap, next honest attempt succeeds |
| `dst_partial_cut_cancel_and_death` | Cut both halves separately at each handoff, stop or partition the last and middle peers, cancel the driver after i=1 VJP, abandon a reply while a command runs. Before decision compare all pre-step weight/version/credit hashes and the next Adam step with a clean control. Heal and reroute using fresh IDs |
| `dst_partial_commit_uncertainty` | Cut before Commit, midway through Commit, after final local permit and after child Adam before Applied, and after Applied before EOF. Require no pre-decision mutation, valid suffix-only outcomes thereafter, exact per-stage credit and uncertainty reporting. Replay old controls and a retired service generation. No double step |
| `dst_partial_sentinel_bans_both_directions` | Warm 16 clean observations. Send a valid-digest finite spike over the hard limit on Forward and separately on Backward. Inject NaN, Inf, shape and adaptive-only outliers. Check zero affected forward/VJP calls and zero committed bank. Two independent direct receivers each witness two distinct hard failures after cooldown. Verify two distinct votes, quorum, partition/heal, late replica, honest retry and fallback. Repeat Monitor, Off and quorum 0 |
| `dst_partial_ban_during_attempt` | Cross quorum during dial, mid-target, after gating, while waiting on a child, after Prepared and on either side of the permit. Inspect route eviction, connection stop, sibling sessions, immediate cancellation latch and no stale result. Never accuse a forwarding neighbor on a child's reset |
| `dst_partial_sparta_apply_fence` | Two k replicas and an Observer. Hold a real retained Toy graph, accept a positive round, finish paced exchange and park Apply. Complete remaining VJPs and commit, then assert the exact delayed correction and unfrozen N credit. Repeat abort, TTL, writer grace, no-op and resubscribe. Test both replay and retained variants with a later microbatch already accumulated |
| `dst_partial_shared_budget_pressure` | Repeat with isolated budgets and one `SharedBudget` across nodes. Saturate pipeline pairs and a slow boundary reader while two full 524,288-element SPARTA chunks plus tails contend on two stages. Require healthy coverage before round deadline, peak accumulator 4 MiB, two maximum writes possible, tasks ≤ two native workspace jobs, no retired healthy sender. Force over-capacity refusal and recovery |
| `dst_partial_fallback_fairness` | Remove stage 1, use Full[1,2) then Full[1,3), restore healthy Partial priority. Exercise a fallback prefix without a Partial 0. Flood Busy, expire copies and withhold decisions. Compare Full weights, local credit and local-step count with the identical Full input sequence and schedule. Require no remote mutation, bounded service time debt and continuing local turns |
| `dst_partial_observer_install` | Pull a positive round for each k, publish unequal verified stamps, start an unregistered stage 2 node, fetch only stage 2 and run its first real attempt. Fail at final validation and revocation races. No phantom default stage, partial swap or leaked private spool |

For seed replay compare serialized canonical traces including IDs, routes,
window grants, per-edge item/gradient bits or digests, loss and norm bits,
scale, phase order, failure offsets, local decisions, step counts, version
and credit transitions, SPARTA means/evidence, bans, lane peaks and final
sorted FP32 parameter hashes. Exclude file paths, OS timing and pointer
values. Bit-exact means the same build, backend, CPU thread count and
seed. Cross-device comparisons use tolerances.

After **every** scenario close and reap all tasks. Extend
`SimNode::assert_invariants` for no pipeline service pins, routes, pending
decisions, owner entries, parked writers, active graphs, timer tasks,
host/activation permits or live Tx/Rx bytes. Check existing match,
reducer and follower routes, `StageControl::assert_clean()` on every
hosted stage, watermark monotonicity, zero final shared bytes after all
siblings close, peak ≤ 33,554,432 and no jobs left. Fail tests on a
panic, watchdog expiry or a path that only ever rejected work.

### 13.4 Live Iroh — `tests/elastic.rs`

Use real loopback transports, the shared org doc, Iroh QUIC and the
actual owner OS threads. No direct invocation of remote numerical
handlers, preinstalled route map or synthetic positive credit. Run the
Toy fixture without fetched assets. Use a 120 s watchdog per small
topology, explicit per-phase gates and a longer 300 s watchdog for
the attack and pressure cases. Stop on failed assertions and join all
tasks. Gate individual hooks by endpoint, service epoch, attempt, stage,
direction and item. One peer's hook must not pause another peer.

1. **`live_partial_fp32_parity`.** Run S=2 and S=3 with a single-process
   Full `ModelOwner` on the identical split/input as reference, no
   exchange or fallback. Capture detached numeric copies at owner test
   hooks before scaling, after scaling and after step. Compare each
   hidden, cut VJP, every named parameter gradient, loss sum/mean,
   valid count, d/s pair, global norm, scale and post-step masters. Check
   raw wire round-trip by bits. For CPU M=1 require
   `abs(actual-expected) <= 1e-6 + 1e-5*abs(expected)`. For M=4/W=2
   compare against an identically microbatched local oracle with that
   tolerance, and against the unsplit batch **loss and gradients**
   with `1e-5 + 1e-4*abs(expected)`. Use a case whose clip is active.
   Check a second step against the matching accumulation order. Near-zero
   gradient differences can be amplified by Adam. Diagnose the first
   divergent tensor instead of weakening every tolerance. Repeat with
   FP24 SPARTA configured and no exchange. Cut bytes stay lossless.
2. **`live_partial_learning_s2_s3`.** For each S run S distinct Partial
   endpoints and a CPU Observer. Start with a verified plan and one
   invite. Exercise both Observer-as-seed and stage-0-only seed. Wait
   for directory acknowledgements, stage membership and actual receiver
   presence. Assert each Partial has exactly one session, store,
   optimizer and control, including nonzero k. Require 32 confirmed
   updates with the §13.2 loss oracles. At a barrier compose the actual
   stage-scoped saves by validated canonical name into a test Full model
   for evaluation. Check no gaps or aliases. Require at least one
   matching positive covered paced round per stage, at least one
   recorded follower stream, expected denominator and exact Observer
   selected values with no Observer bit, receipt attestation or upload.
3. **`live_partial_late_stage_bootstrap_and_ledger`.** Keep the above
   workers live. After actual applies on each stage wait for an
   acknowledged `SnapshotPublished` with all required rounds positive.
   Pause training at a safe boundary, capture the pinned image and
   start a late nonzero k with a fresh model spec counter and no corpus.
   Verify request scope, bytes for exactly one body, all tensor bits,
   layout, source, owner and stage stamps, zero initial credit, fresh
   optimizer and exactly one built stage **before** its first announcement.
   Rotate the catalog after Ready and finish on the pinned image.
   Repeat with withdrawal and with ban before swap and require no install.
   Resume, route real work to each k replica, verify next eligible
   successor and a shared positive round on k with two Normals and the
   Observer. Require independent ordinary attestation, matching ledger
   credit across replicas and a late org client. Verify a singleton
   trainer-plus-Observer receipt stays unattested. Save the Observer
   and reload its full file with S=1 and the original S.
4. **`live_partial_full_fallback`.** P0 + opted-in Full, S=2. Exercise
   repeated fallback stage-1 derivatives during local Full optimization.
   Hold the response at a barrier and require an independent Full step
   and SPARTA snapshot before release. Compare the derivative to the
   actual frozen copy, verify P0 changes, finite declining driver loss,
   no extra Full tokens or Adam updates, actual shared stage-0 SPARTA
   and no stage-1 subscription by P0. Force a flood, cancellation and
   headroom rejection. Compare the Full against a local-only control
   at fixed input and replayed SPARTA points. Add a healthy P1, require
   its selection before fallback, kill it mid-window, and require fresh
   retry via Full. Repeat S=3 with a middle gap, contiguous suffix,
   opt-out, zero capacity and no self-dial. Use the mixed idle drain
   or enough Full steps to fund the measured service quota.
5. **`live_pipeline_sentinel_org_quorum`.** Test each direction separately.
   For gradients use one dishonest final server and two honest drivers.
   For activations use one dishonest stage-0 sender and two distinct
   honest stage-1 receivers. Force a correctly hashed, finite hard
   violation twice per victim on fresh attempts, respecting cooldown.
   Assert the affected owner never enters the forbidden forward or VJP,
   no local commits/credit from either bad attempt and a clean subsequent
   optimizer comparison. Wait for two genuine `ban/<target>` author
   entries, `ban_votes == 2` on an independent endpoint, ban watch,
   connection closure, route removal and convergence at a late joiner.
   Require real work on an honest replacement or fallback. Verify
   self-protection on the offender. Repeat an adaptive-only high-variance
   outlier and a reset with zero new votes. Never inject votes directly
   for the end-to-end quorum test.
6. **`live_pipeline_apply_and_cleanup`.** Force an actual paced output
   onto a k owner between forward and VJP while another stage finishes,
   then again during Prepared, cancellation and service close/rejoin.
   Hold a child silent beyond TTL. Assert one correct delayed application
   or canceled-lease rollback, unchanged pre-VJP versions, no panic or
   stale writer, continuing independent progress and clean later step.
   Exercise rejected openings, simultaneous ACK and stop, cancelled
   shutdown waiter, address rotation and port reuse. Repeat a short
   pipeline through an embedded loopback relay with direct paths disabled
   and assert selected relay paths. Keep existing relay and boundary tests.

### 13.5 Process, scale and device tests

* In `tests/training.rs`, add `toy_mixed_partial_local` for all three
  §11 commands under `tests/support/watchdog.rs`. Generate a plan with
  the binary. Verify the parent computes the same identity and exact
  hosted sets. Require actual worker reports, positive driver and
  downstream commits, observed fallback calls where needed, correct
  scoped safetensors, no ticket leakage, no duplicate terminal messages
  and successful reaping. Test `steps=1` as well as a longer run.
  Keep `toy_two_stage_local_pair_and_offline_plan` unchanged.
* Add `partial_cli_and_supervisor_failures` with malformed list, hole
  without fallback, out-of-range k, S=1, conflicting flags, impossible
  memory/window, unknown JSON, mismatched limits, absent plan, corpus
  mismatch, forged Ready, missing stage receipt, duplicate terminal,
  unsolicited invite, truncated frame, stalled worker, owner panic and
  signal shutdown. Require bounded failure with every child reaped.
* Extend `tests/transport_scale.rs` to run competing real maximum
  SPARTA exchanges, follower pulls, saturated pipeline handlers and a
  checkpoint download. Record healthy and overload runs separately.
  Verify the original paced coverage under healthy load, bounded overload
  rejection, no lane cross-use and zero leaked live bytes. Measure
  per-lane peaks, wait times, owner queue ages, activation peak, RSS,
  local Full tokens/s with fallback off, idle and saturated, and actual
  copy/compute duty cycle. Report the cost of replay against retention.
* In `tests/device_training.rs` and model-specific tests, run opt-in
  OLMicro on available explicit CPU, CUDA and MPS backends. Compare
  S=2 stage gradients, VJPs and clipped steps at fixed inputs against
  the matching local split. Exercise a cut larger than QUIC windows
  and a final loss spanning more than 256 tokens. Require device
  consistency, no implicit fallback, repeated TTL and ban cleanup,
  no growth in live tensors after steady state and no version errors
  during concurrent paced apply. Measure active device allocation and
  synchronization separately from cached reserve. No GPU timing or
  cross-backend bitwise promise in virtual-time tests.

### Release commands

Run from `rust/` with the toolchain and LibTorch environment in the
[crate README](../README.md) after implementing the waves.

```sh
cargo fmt --all -- --check
cargo test --locked --offline --lib --bins --test matchmaking_and_all_reduce --test simulation --test training
cargo test --locked --offline --doc
cargo test --locked --offline --features test-hooks --lib --bins -- --test-threads=1
cargo test --locked --offline --features test-hooks --test simulation -- --test-threads=1
SIM_SEED=17 cargo test --locked --offline --features test-hooks --test simulation dst_partial_chain_learns_and_replays -- --exact --test-threads=1
cargo test --locked --offline --features test-hooks --test elastic --test training -- --test-threads=1
cargo test --locked --offline --release --features test-hooks --test transport_scale -- --ignored --test-threads=1
cargo test --locked --offline --lib olmicro_526_frame_restore -- --ignored
AGORA_TEST_DEVICE=cpu cargo test --locked --offline --features test-hooks --test device_training -- --ignored --test-threads=1
```

The last three are capacity and provisioned-asset gates. Repeat the device
gate on designated accelerator runners. Fast CI must prove actual Toy
training, numerical parity, interoperable stage work, bootstrap, failover
and resource cleanup without downloading model weights. Do not mark
Phase 3 implemented on protocol tests or simulation results alone.
