# ADR 007 — Slice 2C multi-stage SPARTA and the Full Observer

**Status: Implemented (Slice 2C)** · Baseline `1e859f6` · Rust crate root `rust/`

A Full Trainer runs one pipeline step and exchanges each stage independently.
A Full Observer follows those exchanges on CPU and serves immutable checkpoints.
Both use one endpoint, one invite, one gossip engine, one organization replica
and one optional embedded relay. Each stage has its own schedule, gate and
generation. There is no cross-stage round barrier.

This proposal replaces the Observer exclusion in [ADR 005](005-multi-role-topology.md)
and the temporary networking restriction in [ADR 006](006-model-agnostic-stages.md).
It preserves the existing training descriptors, mask algorithm, optimizer math
and canonical full safetensors format. Phase 3 execution, optimizer recovery,
consensus and persistent endpoint identities are outside this slice.

**Jump to** [Run identity and CLI](#2-run-identity-api-and-cli) ·
[Stage protocol](#3-stage-protocol) · [Runtime](#4-one-endpoint-and-one-owner) ·
[Directory](#5-observer-directory) · [Checkpoint wire](#6-frozen-checkpoint-and-boundary-wire) ·
[Budgets](#7-admission-budgets-and-cleanup) · [Trust](#8-failure-model-and-trust) ·
[Simulator](#9-simulator-changes) · [Implementation order](#10-implementation-sequence-by-file) ·
[Tests](#11-verification-matrix)

### End-to-end flow for S = 2

Each vertical path below is an independent task or service. Concurrent
network work reaches tensors through the same serialized owner queue.

```text
Full Trainer                           Full Observer
  one pipeline step                       no local steps
        |                                   |
        v                                   v
  owner [host 0, host 1]              owner [host 0, host 1]
     | n      | n                          ^ mean   ^ mean
     v        v                            |        |
   sync 0   sync 1                       sync 0   sync 1
     |        |                            |        |
  Transport A <--- stage groups 0,1 ---> Transport B
     |       (other trainers omitted)      |        |
  org replica <----- observer/<id> --------+        +---- optional relay
                                           |
                                      frozen catalog <--- owner capture
                                           |
                         agora/boundary/2  |  immutable file
                                           v
                        late peer verifies all streams privately
                                           |
                              owner swaps the complete set
                                           |
                            subscribe 0,1 and begin training
```

## 1. Guarantees and limits

* **Trainer** — Credit `batch * context` to each hosted stage once after one
  successful globally clipped pipeline step. Count it once for throughput.
  Each accepted stage independently freezes, consumes or restores its credit.
* **Observer** — Always has zero credit, sends no tensor contribution, never
  reduces or leads and never changes a trainer denominator. It can join a
  trainer-led group as a named, authenticated receiver. A slow or absent
  Observer cannot become a required input to a trainer's reduction.
* **Convergence** — On each covered position the Observer stores the returned
  quantized mean exactly. Missing positions retain their previous FP32 values.
  With fixed trainers, complete groups, no intervening steps and exactly
  representable values, a complete selector cycle gives equality. In general,
  trainers retain post-snapshot optimizer work and FP24 rounding residuals.
  A checkpoint captures one host's actual state. It cannot certify a globally
  agreed model. Concurrent groups can even have the same round number.
* **Catch-up** — Late arrival cannot reconstruct missed partitions from
  progress, votes or receipts. Start from the verified initial weights or
  explicitly fetch a trusted frozen set before joining the rounds. An Observer
  joining an established run should bootstrap too. The next live seek drives
  the next exchange. There is no promise to receive a group that already sealed.
* **Resource bound** — 32 MiB across all active transfer scratch lanes per
  process, including one 4 MiB accumulator lane. Independently bound live
  model state, result retention, temporary files, connection counts, buffers
  and queues. The reservation counter is not an RSS measurement.

### Baseline audit

| Path and symbols | What the current implementation actually does | Required change |
| --- | --- | --- |
| [runtime.rs](../src/core/server/runtime.rs) `validate`, `run_inner` | Three single-stage guards, one stage-0 join, one session-derived control, one synchronizer | Register the complete pipeline before discovery, multiplex all completions and drain every stage |
| [owner.rs](../src/core/server/owner.rs) `OwnerState::load/step/apply` and [device.rs](../src/core/server/device.rs) | Hosts are already independent. Step loops over supplied controls. Load inspects Parquet and builds AdamW. Even CPU device resolution probes AdamW and backward | Split initialization and command capabilities, bypass the probe for Observers |
| [descriptor.rs](../src/core/server/descriptor.rs) | V2 and V3 bind corpus, initial file SHA-256 and training policy. The invite contains none of them. Round timeout must also match at join | Export the inputs and verify them locally |
| [transport/mod.rs](../src/net/transport/mod.rs) and [gossip.rs](../src/net/transport/gossip.rs) | Registration is `active_generations` and `history` keyed by `(RunId,u16)`. Topics derive from invite key and stage only. The signed body binds run and stage. Subscribing is asynchronous | Keep per-stage tables. Distinguish registration, subscription readiness, discovery and terminal failure |
| [streams.rs](../src/net/transport/streams.rs) `SpartaDispatcher::dispatch` | Actual inbound router. Match routes use `((run,stage),round)`, reducer routes use `(RoundKey,reducer)`. `RoundKey` includes group. RAII removes routes | Reuse routing. Fix resource contention, optional receiver routes and cancellation |
| [progress.rs](../src/net/protocol/progress.rs), [scheduling.rs](../src/net/protocol/scheduling.rs), [matchmaking.rs](../src/net/protocol/matchmaking.rs) | Only non-ghost Normals enter `Remotes`. No Observer initializer. Both join and roster validation explicitly reject Observers. Schedule requires remote Normals and currently accepts arbitrary local step credit | Define separate receiver presence, seeking and admission rules |
| [all_reduce.rs](../src/net/protocol/all_reduce.rs), [streams.rs](../src/net/transport/streams.rs) | Non-Normal header weight must be zero. Evidence excludes zero weights. Current reducer waits for **every** other roster member. A zero-weight sender still uploads. Decode scores `src.reply \|\| weight > 0`. Sender can attest with weight zero | Give Observers their own receive path. Preserve zero-weight Normal and Client semantics |
| [tch/mod.rs](../src/tch/mod.rs) | Delayed correction adds `Q(mean) - Q(saved)` to live values | Share validation, generation checks and rollback with exact replacement for Observers |
| [boundary.rs](../src/tch/boundary.rs) | Borrowed synchronous writer, serialize-only manifests, uniform identity in `FullBoundaryManifest::expected`, strict EOF per reader. Installed stages omit watermarks | Freeze per-stage metadata, compare local canonical bytes, isolate each embedded stream and carry stamps through install |
| [org_doc.rs](../src/net/transport/org_doc.rs), [relay.rs](../src/net/relay.rs) | Three prefixes. Writes are best effort. A wildcard bind defaults to an unusable advertised address. Relay access checks new connections | Add directory replication, acknowledged writes, bounded serving and explicit public advertisement |
| [sim.rs](../src/net/sim.rs), [simulation.rs](../tests/simulation.rs) | `NodeState::start_expiry` already schedules `next_expiry` and `Event::Timer`. Existing shared-budget test uses two peers on stage 0. Zero-weight test uses Normal | Extend these paths to multiple stages on one simulated endpoint. Do not add a second timer |

## 2. Run identity, API and CLI

Use **`agora-server observe`**. The role has a different lifecycle and required
inputs. Its parser has no training data, optimizer, step, validation, device,
local-worker or retirement arguments. The command determines the role.
Accept optional JSON `"role":"observer"` on this command and `"role":"trainer"`
on train. Reject conflicts and unknown fields before allocating or binding.
Keep `train` defaults, existing `TrainingConfig` literals and `agora4` parsing.

### Trusted plan

In `core/server/descriptor.rs` introduce these data types. Struct declarations
throughout this document specify field names and types, omitting visibility,
derives, documentation and module imports where clear. `Digest`, `RunId` and
`PeerId` are 32 bytes. `StageId` is `u16`. Use checked arithmetic throughout.

```rust
struct RunInputs {
    partition_seed: u64, batch: u64, context: u64, lr_bits: u64,
    sync_every: u64, wire_precision: WirePrecision,
}
struct RunPlanV1 {
    version: u8,                       // 1
    run_id: RunId, split: Split,
    metadata_digest: Digest, pipeline_digest: Digest,
    corpus_id: Digest, initial_weights_sha256: Digest,
    inputs: RunInputs, limits: RoundLimits,
}
struct RunIdentity {
    plan: RunPlanV1, pipeline: Pipeline, layouts: Vec<Digest>,
}
fn digest_from_inputs<M: ModelSpec>(
    model: &M, pipeline: &Pipeline, inputs: &RunInputs,
    corpus: Digest, initial: Digest,
) -> Result<RunId>;
fn verify_plan<M: ModelSpec>(model: &M, p: RunPlanV1) -> Result<RunIdentity>;
```

* Factor the existing V2/V3 hash bodies to read `RunInputs`. Keep
  `compute_run_digest` as a trainer wrapper. Preserve exact field order, little
  endian widths, `lr.to_bits()`, legacy tag selection, policy strings and
  `SPARTA_ALPN`. Role, address, timeout, Observer settings, bootstrap snapshot
  and current checkpoint bytes never change an existing run ID.
* The trainer derives the plan from verified `Corpus.id`, `loaded.source.full_source_sha256`,
  `model.metadata()?.digest()`, the compiled pipeline and `RoundLimits::new(timeout)`.
  Use a common validation helper for dimensions, finite positive LR, seed,
  checked threshold, split, model and limits. Recompute all three identity
  digests and every layout on import. Require the standard limits derived from
  `round_ms` and the trainer timeout range. Reject mismatches even for V2.
  Equivalent splits compare by compiled digest. Validate against the verified
  local config, tokenizer and initial full checkpoint, including custom
  `--weights` equivalents in JSON. Never require a corpus on an Observer.
* **Digest distinction** — `BoundaryIdentity.model_digest` currently means the
  *initial full file SHA-256*. Preserve that meaning in every AGORAB02 stage.
  Carry `metadata_digest = ModelMetadata::digest()` separately. Check both.
  `layout_digest = pipeline.stage(k)?.layout_fingerprint(partition_seed)?`.
  Neither a peer-supplied manifest nor a newly saved file may redefine lineage.
* Export via `train --write-run-plan FILE` before direct invite publication.
  Also provide `agora-server plan --config trainer.json --out run.json` to
  prepare an Observer-created cluster offline. Reuse corpus inspection, asset
  verification and full source verification on the **trainer** machine. The
  offline path can load on CPU and discard stores. No optimizer or network.
  Write via a same-directory no-clobber temporary after successful validation.
  Reject export from local workers. The plan omits paths and invite secrets.
  Use bounded JSON (1 MiB), strict struct fields, lowercase hex digests, existing
  serde `Split` and `WirePrecision` variants, integer `lr_bits` and milliseconds.
  Treat this file as operator supplied. The invite is a separate secret.

### Runtime surface

```rust
struct BootstrapFromObserver {
    peer: PeerId, snapshot_id: Option<Digest>, timeout: Duration,
    min_stage_rounds: Option<Vec<u64>>,
}
#[derive(Default)]
struct TrainOptions {
    write_run_plan: Option<PathBuf>,
    bootstrap_from_observer: Option<BootstrapFromObserver>,
}
struct ObserverConfig {
    plan: RunPlanV1, model_dir: PathBuf, weights: Option<PathBuf>, out: PathBuf,
    participation: Participation, internet: bool, relay: Option<String>,
    serve_relay: Option<SocketAddr>, sentinel: SentinelConfig,
    threads: i32, bandwidth_mbps: f32, startup_timeout: Duration,
    bootstrap_from_observer: Option<BootstrapFromObserver>,
    snapshot_interval: Duration, save_interval: Option<Duration>,
    serve_checkpoints: bool,
}
impl TrainingConfig {
    async fn run_with_options<M: ModelSpec>(
        self, model: M, opts: TrainOptions, report: impl Fn(Progress)
    ) -> Result<()>;
}
impl ObserverConfig {
    fn validate<M: ModelSpec>(&self, model: &M) -> Result<()>;
    async fn run<M: ModelSpec>(
        self, model: M, stop: CancellationToken, report: impl Fn(Progress)
    ) -> Result<()>;
}
```

`run` forwards default options. `run_local` stays private-pipe compatible in
purpose, uses default options and rejects bootstrap, relay and internet
settings. Solo stays offline. Direct trainers and Observers can use
`--join <ticket|@file>`. Observer creation without `--join` uses `Create(1)`
as a seed with zero initial trainers. It immediately prints one reusable
invite after subscriptions are ready. Disallow Observer Solo and local modes.
Use `ObserverFileConfig` with the common paths, relay, thread, bandwidth,
startup and SENTINEL settings from `FileConfig`, plus the settings below.
Keep model choice in `cli/catalog.rs`. Load the plan through required
`observe --run-plan FILE`. Round settings come from that plan.

```sh
agora-server plan --config trainer.json --out run.json
agora-server observe --run-plan run.json --config observer.json --join @cluster.ticket
agora-server train --config late.json --join @cluster.ticket
```

Example Observer JSON for a VM behind a configured public proxy.

```json
{
  "role": "observer",
  "model": "olmicro",
  "out": "runs/observer",
  "threads": 2,
  "snapshot_interval_secs": 60,
  "save_interval_secs": 900,
  "serve_checkpoints": true,
  "serve_relay": "0.0.0.0:3340",
  "relay": "https://relay.example.com"
}
```

Use `snapshot_interval_secs=60`, `serve_checkpoints=true`, no periodic
safetensors save and a final save on graceful exit by default. Intervals,
startup and bootstrap timeouts are 1–86,400 seconds. Startup defaults to 180,
bootstrap to 600. Use name `bootstrap_from_observer` in trainer and Observer
JSON with fields `peer` (required lowercase 64-hex endpoint ID),
`snapshot_id` (optional 64-hex), `timeout_secs`, `min_stage_rounds` (optional
S entries). Only direct Join can request bootstrap. Reject malformed pins,
self, conflicting settings, mismatched dimensions, or unavailable required
bootstrap. Omission disables it. Never automatically trust the highest advertised
counter. A failed explicit bootstrap cannot silently start training from base.

Use Tokio signal support at the binary edge to translate Ctrl-C and Unix
SIGTERM into `stop.cancel()`. Await the run through cleanup. Do not drop the
run future on the first signal.

## 3. Stage protocol

### 3.1 Progress and scheduling

Keep signed `WireProgress` version 2, field order, topic derivation, 4,096-byte
limit, existing signature over the invite-keyed body and ticket, heartbeat
5 s and TTL 30 s. Keep postcard enum indices Normal 0, Client 1, Observer 2.
No weight field goes on gossip or join. The execution weight comes from the
owner's freeze. Require finite nonnegative bandwidth, checked clocks and
`stage_round <= closed_round`. A seek must exceed that author's closed floor.
Reject invalid records before refreshing address, sequence or expiry.

```rust
impl LocalProgress {
    pub fn observer(bandwidth_mbps: f32) -> Self {
        Self { mode: AveragingMode::Observer, ..Self::trainer(bandwidth_mbps) }
    }
}
struct Remotes {
    ids: BTreeSet<PeerId>, floor: u64, tokens: u128,
    seeks: BTreeSet<(PeerId, u64)>,
    observers: BTreeSet<PeerId>,
}
```

Validate initial values in real and simulated registration. Observer implies
`!ghost && since_sync_tokens == 0`. Initialize both round fields from installed
applied stamps, otherwise zero. Preserve higher same-endpoint history on
resubscription. Observer `looking_for_round` is allowed only during a follower
attempt. Reject `record_step` on Observer, including via the public control.
Reject nonzero credit at Observer acceptance, header and execute. Never infer
role from zero tokens or zero bandwidth.

| Decision | Normal | Observer |
| --- | --- | --- |
| Progress sums, remote floor, trainer count, leader election | Live non-ghost, non-banned only | Excluded |
| Presence | `Remotes.ids` | `Remotes.observers` only, from compatible unexpired non-banned records |
| Due | Existing exact-successor token, requested, interval or final drain checks | Follow an actual Normal seek for the exact successor only |
| Accepted weight | Checked frozen balance, possibly zero | Exactly zero |
| Chunk assignment | Positive or fallback Normal bandwidth | Never |
| Ledger | Existing accepted work and receiver attestations | No receipts, credit or attestations |

1. Share the decision function in `StageSchedule`. Busy, ghost or closed means
   no launch. Compute `next = checked_add(max(highest_accepted, stage_round,
   remote.floor), 1)`. Ignore invalid overflow-inducing remote watermarks and
   reject unrepresentable local successors. Only eligible Normals supply floor,
   tokens and seeks. A peer cannot advance training just by advertising an
   Observer watermark. Client remains a nonleader, zero-weight upload client.
2. A Normal with another live Normal uses today's rules. Also allow **one
   Normal with receivers** when it has positive local tokens and its own
   threshold, interval or drain is due. Receiver presence only enables a
   recipient. It supplies no work or seek. With no peers, keep local credit.
   Update both `StageSession::matchmake`'s early return and the simulator.
   A one-Normal exchange applies its own covered mean and consumes the frozen
   balance per existing coverage semantics. It earns zero remote exchange
   credit on that trainer. Without a second admitted member return SoloSkip.
3. For an Observer, `!drain && now >= next_retry_at && remote.seeks` contains
   a live Normal seeking `next` is the sole trigger. It need not know the
   token threshold, have local work, or see another Observer. Never elect
   itself, use a local cohort hint or become leader on redirect. Arm the
   membership watch before inspection. Recheck the seek after prepare and
   before opening. Only follow redirects to a live Normal seeking the same
   round. On disappearing leaders return a skip and clear seeking. A new
   eligible ID or new matching seek resets the existing 250 ms–5 s backoff.
   Keep the repeated seek announcement while the window is open. An early
   threshold-only attempt that finds no leader must never strand the follower.
4. `Looking -> Accepted -> Applied | RolledBack` uses existing `SeekingGuard`,
   `RoundKey` and `RoundLease`. Skip before acceptance changes no watermark.
   Accept moves the balance once and clears seeking. On any committed coverage
   set applied and closed to the accepted round. With zero coverage, NoOp,
   cancellation or failure restore frozen tokens once and advance only closed.
   Steps during flight stay credited. Each attempt is stage-local. An Observer
   that misses a selector can follow a later one via the Normal floor.
   Keep newer pending steps on a different stage independent.

### 3.2 Agreement and compatibility

Retain `agora/sparta/2`, including little-endian u32 control lengths in
`1..=65536`, exact postcard, canonical re-encoding for new messages and
the existing request FIN, response FIN, EOF and acknowledgement rules.
Append variants, never reorder old discriminants.

```rust
// Existing Opening indices 0 JoinGroup, 1 ReduceOpen
// New indices
JoinCapable(JoinGroupReq),        // 2
FollowOpen(ReduceStreamHeader),   // 3
ReducePaced(ReduceStreamHeader),  // 4

// MatchmakingReply retains 0 Pending, 1 Redirect, 2 Rejected,
// 3 SoloSkip, 4 NoReducers, 5 Formed
Formed2C(GroupInfo),              // 6

enum ExchangeFlow { Legacy, Paced }
struct Admission { mode: AveragingMode, bandwidth_mbps: f32, capable: bool }
```

* All new joiners use `JoinCapable`. A legacy opening accepts only Normal
  or Client. On an unknown-opening reset before a valid reply, a Normal or
  Client may retry once with legacy `JoinGroup` within the original attempt
  deadline. Never downgrade an Observer, invalid agreement, explicit rejection
  or ban. Older peers can skip an unsupported attempt. Operate an upgraded
  cohort for guaranteed 2C features. Preserve standard trainer-only legacy
  bytes and test both directions. A new leader is capable.
* In `JoinGroupReq::validate` allow Observer with the usual round, dimensions,
  limits, layout, run and codec checks. `Matchmaker::new` remains Normal only.
  Pass the opening capability to `add_request_with_caps`, with plain
  `add_request` modeling a capable peer for pure tests. Reject duplicate
  authenticated identities across roles. Add
  `Membership::live_observers() -> BTreeSet<PeerId>` as a default projection
  of `remotes().observers`. Require the Observer's matching
  signed mode in the leader's live table. Return Pending during gossip lag.
  Admission does not depend on its observing a threshold. Keep a separate
  sorted queue of at most four Observer waiters. Immediately answer a fifth
  distinct Observer with SoloSkip. Return one agreement to selected peers
  only. Maintain distinct waiter lists so an excluded peer can never see
  a Formed response. Never let receiver admissions trigger
  early seal, crowd out a trainer, or satisfy a required local cohort.
* At seal withdraw closed and banned waiters. Compute the ordinary
  roster first. Filter receiver waiters against live matching mode again.
  If any ordinary member is legacy, reply SoloSkip to waiting
  Observers and use legacy Formed for eligible ordinary peers. Otherwise
  append up to `min(4, max_members - ordinary_count)` live Observers in
  peer order and sort the final roster by ID. Reject excess followers with
  SoloSkip. Check minimum size **after** selection. Use Formed2C for the
  capable plan. Retain the existing bounded election windows. A full ordinary
  roster can seal immediately. For round-1 local fast sealing require exact
  cohort ID set equality, replacing the current length comparison.
* `GroupInfo::validate_for` must check flow, own exact role, 2 through
  `max_members <= 256` unique strictly sorted peers, at most four Observers
  and zero on legacy, a Normal leader, complete disjoint contiguous chunk
  coverage and exclusively Normal reducers. Keep all request equalities.
  Allocate by the original largest-remainder rule on **Normals alone**.
  All peers use the same roster, including Observer positions in the bitmap.
  Carry flow in `Reservation`, check the matching opening type and use
  `BLAKE3("agora-sparta-paced-v1" || postcard(group))` as the 2C header
  digest. Legacy digest remains `GroupInfo::digest()`. Check before claiming
  any route or seen bit. A forged positive Observer bit invalidates a mean.
* `elect` must return a recoverable skip on missed optional admission,
  unsupported protocol, disappearing or banned peer, or incompatible remote
  offer. Invalid remote plans never reach the owner. Bound retries by the
  existing election deadline. Never turn a rejection by a remote peer into
  loss of every local stage. Distinguish local configuration, poisoned model,
  task panic and invariant failures as fatal.

### 3.3 Trainer transfer and fairness

Keep the existing contribution and mean wire frame, precision, evidence,
f64 accumulation and quantized quotient. Enforce `Normal || weight == 0`
for ordinary participants. Reject Observer on both ordinary openings.
`pending` counts **non-Observer peers other than the local reducer**.
Only positive Normal weights set bits, enter the denominator or appear in
a receipt. Skip arithmetic for zero after validating finite input. A zero
denominator emits kind 2 with zero size and no evidence or model update.
Require evidence on every positive mean, including the local reducer result.

The baseline retains `previous: Leased<Accumulator>` over a reducer's whole
range. Other stages can time out waiting even to send Ready. Simply dropping
it at each iteration can deadlock if the next iteration waits for a lane
while still owning unpolled reply futures. Use this order for Formed2C.

1. Reserve reducer and optional follower routes before exposing a plan.
   Authenticate `ReducePaced` once on the existing bidi stream. Keep the
   original header fields and sender/route identity checks. Queue accepted
   openings without tensor reservations. For each assigned chunk acquire
   exactly `8*n` FIFO accumulator bytes **once per chunk**. Use a single
   queued acquire future, never cancel and requeue it on membership wakes.
   For the first chunk collect all expected ordinary openings or expire
   missing senders **before** acquiring Accumulator. No absent sender can
   spend its entire opening timeout holding the only accumulator. Recheck
   the group's absolute deadline before each grant.
2. Send the existing framed `Ack::Ready` (index 0) before **each** contribution,
   in implicit ascending assigned index order. Pending (1) and Rejected (2)
   are legal only at opening. First Ready replaces the existing initial Ready.
   Later Ready follows the preceding response. Only then can the sender
   acquire Write, encode and send that chunk. No pipelining the next upload.
   Arm open-arrival deadlines independently of local budget waits.
   Retire missing opens at
   `min(start+sender_ms, hard_deadline)`. A sender that has sent its opening
   waits for Ready until the hard deadline. A reducer waiting its turn holds
   only bounded stream state. Use `sender_ms` from each Ready for body/write
   and twice that for a reply, clamped to the hard deadline. Initial dial
   and opening write keep their original bounded deadline. A peer that never
   responds can cost at most one round. Extend `SenderState` for paced
   streams with `AwaitGrant(u32)` between open or previous reply and the
   next Ready. It has no remote timeout while queued for local capacity.
   A successful Ready write transitions to `AwaitFrame(k, by)`. Only this
   expected index can enter Reading. After the last write enter Finished.
   Keep `on_open` and `on_write_done` legacy transitions for old groups.
3. Poll all actionable reads, deadlines and validations concurrently. Lease
   Contribution after validated headers, decode one submission at a time
   into the accumulator and release its lease. Release Write before reading
   the response. Use workspace only while computing. Never wait on stream
   I/O or another byte lane inside a CPU job. Recheck current generation,
   deadline and live ban after every delayed result.
4. Produce the quantized slot, release Accumulator and all incoming leases,
   then encode the response under Broadcast. Record it once, notify followers
   and drive all independent writes under their own deadlines. Drop the
   producer's response reference too. Finish or retire these writes and
   release Broadcast **before** asking for the next accumulator. Separate
   `advance` into reply, grant and read operations for paced streams. Preserve
   last contribution FIN, last reply FIN, EOF and bounded ACKs. Keep legacy
   `advance` for Formed. No lock spans an await.
5. Each stage retains its original absolute `RoundClock` starting at
   reservation, including owner wait and snapshot. Check before/after
   non-cancellable work. Timeout returns only already recorded slots.
   No pause, budget wait or new grant extends this clock. Timeouts never
   vote. Busy stages retry on later attempts. Fair admission cannot guarantee
   full coverage under partitions or undersized deadlines.

### 3.4 Observer stream and apply

Use an **optional pull** from each assigned reducer on the same SPARTA
connection. A follower executes via the same `AcceptedRound`, stage lease,
output slots and commit path. It takes a local selection for binding only.

* `FollowOpen` uses the group key, paced digest, authenticated Observer ID,
  intended Normal reducer and `weight=0`. Request then FIN, no contribution
  frames. Check all bindings, exact role pair and duplicate status.
  Reuse Ack Pending for a missing route with bounded 25–200 ms retry,
  Rejected for an invalid request, and Ready once for the whole range.
  Validate request EOF before admission. Never enqueue this in the reducer
  inbox. Reserve a separate bounded handler and spawn it under transport
  supervision, outside the 10 s opening timeout.
* Stream the assigned contiguous range in order. Each positive response is
  the existing 57-byte mean prefix (kind 1, u32 index, u32 encoded length,
  32-byte bitmap, u128 sum, integers LE), followed by a **Raw(Fp32)** codec
  frame containing the already quantized values, even for an FP24 group.
  Length is exactly `9+4*n`. Check codec header, finiteness and
  `Q_group(x).to_bits() == x.to_bits()`. Denominator zero uses the existing
  9-byte kind 2 prefix. A missing or failed slot terminates with reset,
  never invented NoOp. Check contiguous indices, positive proof via
  `Evidence::validate(roster.len(), my_index, 0)`, only Normal bits, live
  reducer at admission and record, final FIN/EOF and stopped. Preserve
  earlier recorded slots after a later fault. No response after deadline.
* In `transport/follow.rs`, register `FollowRoute { key, generation, group,
  slots, revision, stop, deadline }` by `(RoundKey, reducer)`. A single
  immutable copy of each locally produced slot is shared by all readers.
  Store `Arc<[f32]>` and evidence or explicit NoOp, never an accumulator or
  leased broadcast buffer. Allocate only for groups with followers. Bound
  retention to one assigned partition per hosted stage plus one block per
  active writer. Readers copy a block under a short borrow and drop slot
  references before await. Wake via revision watch armed before inspection.
  A delayed follower may arrive after reduction. On **successful local
  producer completion** keep the route until the earliest of all readers
  finished, next accepted same-stage round, hard deadline, or 2 s after
  production for **unopened** readers. For admitted readers, keep streaming
  past the open grace until completion, replacement by the next accepted
  round, cancellation or the hard deadline. Mark missing slots terminal
  on partial completion. Abort unpublished routes on rollback. Transfer ownership to a tracked task
  before dropping `Reservation`. Remove by matching key **and generation**.
  Invalidation, ban, timeout and shutdown wake and cancel affected readers.
  Trainer application, credit, normal sender stats and receipts never wait
  for optional readers. Allow a bounded final flush before closing sessions.
* Receive means directly into the final slot allocation with bounded LE
  conversion scratch. A follower has no statistically comparable trained
  snapshot. Do **not** call `classify_frame`, update adaptive baselines,
  issue accusations or publish receipt attestations on this path. Still
  reject bad framing, evidence, non-finite or noncanonical data and count
  faults locally. Respect all incoming bans. This exception is tied to the
  authenticated Observer role. Normal zero-weight receivers still screen
  returned means. Keep the existing trainer SENTINEL behavior and strike
  isolation by stage. A fabricated finite mean remains possible. See §8.
* In `tch/mod.rs`, factor `apply_chunks` through
  `apply_chunks_with(snapshot,key,means, ApplyKind)` with
  `DelayedCorrection` and `ReplaceSelected`. Existing public method keeps
  delayed behavior. Only the verified local Observer selects replacement
  in `AllReduceOutput::apply` and `SimNode` via the same helper.
  Replace covered values directly with the decoded mean. Avoid subtract/add
  cancellation and quantization residuals. Keep the existing full key,
  generation, span, preimage, finite-candidate, rollback, device fence
  and poison checks. Do not make an Observer's unused local values pass
  FP24 encoding just to receive a mean. Add a bound receive-only snapshot
  mode that checks finite FP32 and cannot be used as a contribution.
  No local step or second snapshot can intervene on this stage.
* Full coverage means all selected elements have a **positive remote**
  contributor and no relevant faults. Partial, aborted, skipped and all-NoOp
  keep their existing distinctions. Increment owner and stage versions only
  on applied coverage. Observer `RoundCompleted.weight` and contribution
  bytes are always zero. Count follower traffic separately. Ledger receipts
  continue to be keyed by stage. Two stages can each credit the same step's
  tokens as stage work. Never sum ledger credits to report trained tokens.

## 4. One endpoint and one owner

### 4.1 Transport lifecycle

Use `Transport::bind` once. The pinned gossip implementation dispatches by
topic ID. `Gossip::subscribe` returns a subscription before any neighbors
join. The existing per-stage subscription, table, sequence history, seek
refresh, route fallback, child cancellation token and gate are suitable for
distinct stage IDs. One `Docs` instance already uses the same gossip engine
and separate invite-derived namespace.

* Add `StageHealth::{Starting,Live,Retrying,Failed,Closed}`. Publish Live
  after subscribe, before any peer is required. Keep the existing three
  bounded retries. A terminal failure wakes the controller even if the
  watch sender drops. Signed records from another run on the same topic
  cannot change this table. Do not key subscriptions by stage alone.
* Join every `(run,k)` in ascending order, retaining each successful handle
  immediately in an owning collection. A failed join unwinds prior stages.
  Never hold a registration mutex across subscribe, a watch wait or close.
  Wait concurrently for **subscription** readiness under one absolute
  startup deadline. Only then emit one direct invite via stage 0. Its
  local endpoint, invite secret and at most three non-banned live seeds
  bootstrap every stage and the organization. Do not concatenate tickets.
  Filter stale or banned addresses during ticket construction, bound the
  result to 16 KiB, and never print private worker tickets.
* Run discovery with one common deadline, never `S * timeout`. Wait for
  `n-1` remote Normals on every stage for trainer Create(n), one for Join,
  zero for Observer Create. Direct discovery is best effort within
  `min(timeout,30s)`. Local uses the remaining startup deadline and requires
  the exact cohort on **each** stage. Arm every revision receiver before
  checking all tables. Recheck all stages in a single pass after a wake.
  A previous per-stage success may already have expired. During operation
  suspend new attempts on retrying stages, continue healthy stages, fail
  local on degradation and fail supervised direct runs on terminal failure.
* Keep `routes[(stage_key,endpoint_id)]` and the fallback to another live
  stage or seed when one route expires. Deduplicate identical address updates
  across stages before waking org sync. Use stable ordering when choosing
  among alternatives. Never remove a peer's other stage routes on stage
  close. Ban removes **all** routes and seeds. Clone IDs under the seeds lock
  before looking at membership in `local_cohort`. Avoid nested seeds/routes
  locks, guard lookup writes against racing ban and preserve active-generation
  checks before stale tasks can write routes, history or announcements.
* Keep SPARTA's peer connection cache separate from boundary connections.
  Coalesce concurrent stage dials via bounded per-peer async single-flight
  entries. Recheck cache, live stage, target identity and ban after waiting,
  dialing and opening. Wait for a stage address without owning the dial lock.
  Cancellation of the initiating stage must release admission for siblings.
  Bound orphan keys and never close a shared connection on ordinary stage
  cancellation. Remove a failed connection only by matching stable ID.
  No shared maps or watch guards may be held over an await.
* Preserve generation fencing around acceptance, commit and retirement.
  Move long tensor work out of the global registration mutex via a
  per-generation commit guard shared by offer, output and closer. Pin the
  generation, check live state, perform scatter and finish credit in one
  critical section. Close invalidates under that same guard before cancelling
  credit and saving history. Never wait for a guard while holding the map.
  Shutdown first closes admission, snapshots guards, then invalidates them.
  A commit already inside the guard finishes before retirement. Offload
  potentially blocking retirement waits from Tokio workers. Stale leases
  cannot clear a new generation's seek or remove its routes.

### 4.2 Owners and commands

```rust
struct HostSet<M: ModelSpec, O> {
    model: M, identity: Arc<RunIdentity>, stages: Vec<StageHost<M::Stage, O>>,
    device: Device, version: u64,
}
enum OwnerState<M: ModelSpec> {
    Trainer { hosts: HostSet<M, nn::Optimizer>, validation: Vec<(Tensor,Tensor)>,
              lr: f64 },
    Observer { hosts: HostSet<M, ()> },
}
struct PreparedCommon {
    identity: Arc<RunIdentity>, device: Device, parameters: usize,
    timings: String, stamps: Vec<StageStamp>,
}
struct PreparedTrainer { common: PreparedCommon, corpus: Corpus }
struct StageStamp { stage_id: StageId, stage_round: u64, param_version: u64 }
struct ImageStamp { owner_version: u64, stages: Vec<StageStamp> }
struct ModelOwner(mpsc::Sender<Command>); // shared operations, cloneable
struct TrainerOwner(ModelOwner);          // step and evaluate methods only here
struct ObserverOwner(ModelOwner);         // no training methods
```

Use `start_trainer<M>(model, cfg, index)` and `start_observer<M>(model, cfg)`
returning the typed handle, respective prepared data and one OS thread join
handle. Factor common host construction over
`FnMut(StageId,&nn::VarStore) -> Result<O>`. Dispatch common operations via
a match on `OwnerState` to generic `HostSet` methods. Reject misplaced private
commands even if typed handles are bypassed. Keep the bounded capacity-4
command channel, single writer, reply cancellation checks and oneshot
responses. No tensors or borrowed VarStores enter the async runtime.

* Trainer retains current model and corpus verification, evaluation and
  `optimize_pipeline`. Observer verifies the plan and assets, loads a full
  model with `Device::Cpu` and `|_,_| Ok(())`, then constructs FP32 Sparta
  views. Never call `DevicePolicy::resolve`, `probe_device`, `CorpusIndex`,
  `Corpus`, validation batches, feeder, autograd backward, or AdamW. Use
  no-grad for tensor copies and apply. Leave the registered leaves compatible
  with `StageDescriptor::validate_store`, which checks `requires_grad`.
* Preserve `Prepare(stage,round)`, `Accept(stage,offer)`, `Apply(stage,output)`
  and final `Save(scope,expected_version,...)`. Check run, stage ID, generation,
  layout, partition length and codec against the local host before snapshot
  or mutation. Keep apply and all version/stamp writes in the same command.
  Preflight checked increments before modifying tensors. Update versions
  before any fallible post-apply trace. Never create an extra snapshot for
  logging while the real one is active.
* Add `InstallFull { input: Box<VerifiedFull>, expected_version: u64,
  fence: InstallFence, reply: Reply<ImageStamp> }`,
  `Freeze { permit: ImagePermit, reply: Reply<FrozenImage> }` and
  `Barrier { reply: Reply<ImageStamp> }`. Install is startup-only, before
  any live stage or training command. Freeze returns owned, immutable CPU
  data. Barrier is a FIFO owner fence for shutdown and final save.
* Base version and parameter versions start at 1, applied rounds at 0.
  A successful step increments every parameter version and owner version
  once. One nonempty committed stage apply increments just its parameter
  version and owner version once. Each applied round records the exact selector.
  A validated install imports one coherent set of stamps. These counters
  are local to this lineage of copies. No cluster-wide version counter exists.

### 4.3 Coordinator

```rust
struct Synchronizer {
    session: Arc<StageSession>, binding: StageBinding, busy: bool,
    counters: StageCounters,
}
struct MultiStageCoordinator {
    stages: Vec<Synchronizer>,                 // index == binding.stage
    owner: ModelOwner, codec: WireCodec, limits: RoundLimits,
    pending: JoinSet<Result<(StageId, Progress)>>,
    changes: mpsc::Receiver<StageId>,           // coalesced, capacity max(S,1)
    watchers: JoinSet<()>, stop: CancellationToken, cursor: usize,
}
impl MultiStageCoordinator {
    fn controls(&self) -> Vec<StageControl>;
    fn launch_due(&mut self, threshold: u64, drain: bool) -> Result<()>;
    async fn next_completion(&mut self) -> Result<Progress>;
    async fn drain(&mut self, report: &impl Fn(Progress)) -> Result<()>;
    async fn close(self) -> Result<()>;
}
```

Move the existing matching future to `Synchronizer::attempt`. Clone only the
session, shared handle and immutable inputs into the task. The controller
owns all counters and emits callbacks. One shared JoinSet avoids polling S
idle queues or dropping in-flight work in a cancelled select arm. Each stage
has at most one outstanding prepare, match, execution or uncommitted apply.
The full attempt occupies its busy slot through owner acknowledgement.

1. Use an empty stage vector for Solo. Otherwise zip pipeline IDs, layouts,
   initialized controls and sessions with checked lengths and ascending IDs.
   Install the controls once on the trainer owner before its first step,
   replacing the unlabelled per-step vector with `Vec<(StageId,StageControl)>`
   held in trainer state. Reject duplicate, missing or out-of-order bindings.
   At step preflight verify credit plus inflight plus new work for all stages.
   The single writer and a checked bound on total configured step credit
   prevent mid-loop overflow. Only after optimizer success publish `n` to
   each control. A cancelled reply after execution cannot undo a committed step.
2. Expose `StageSession::subscribe_changes() -> watch::Receiver<u64>`.
   One watcher per session forwards `changed()` by `try_send`. A full queue
   is safe because the controller scans **all** stages on every wake. Closed
   channels signal failure once. Check watcher task failures. Subscribe before
   the initial scan. Never recreate a watch and mark past an unseen update.
3. Rotate the initial scan index for admission fairness. For each free healthy
   stage call `due`, mark busy, count one attempt and spawn. Reap by stage ID,
   validate the event, clear busy exactly once, add its stats and report.
   Keep the existing 100 ms fallback tick for intervals/backoff. Reassess
   after any step, membership revision or completion. One bounded step task
   runs alongside these futures. Ensure a busy completion stream cannot
   starve steps, ticks, stop or snapshot jobs. Use a fair select or bounded
   batches. No tensor work in the coordinator.
4. Trainer end stops new steps, drains existing attempts for **all** stages,
   then scans once with drain=true and drains again, except retirement skips
   the extra scan. No new regular launches during either drain. If the local
   Prime step was also the last, the final scan still runs for ordinary
   completion. Local runs configured to retire before any shared coverage
   fail the same evidence requirement. Evaluate and save the same final
   version only after the last apply and owner fence.
5. Observer has no feeder, step or evaluation branch. It services membership,
   follower completions, snapshot/save interval events, publication results
   and cancellation. Build the first serveable image immediately, coalesce
   dirty notifications while a build is pending and rebuild at the interval.
   Graceful stop drains current attempts within a bounded grace period,
   cancels the rest with rollback, then saves the final committed version.
   No drain-triggered seeks on Observer.

### 4.4 Events and private launcher

* Keep `Progress::Started` for trainers, including `layout=layouts[0]`,
  `stages`, documents and validation loss. Add `pipeline_digest: Digest`,
  `layouts: Vec<Digest>` and `trainers_by_stage: Vec<usize>`. `peers` counts
  the intersection of live trainer IDs across every stage, including self
  once. Solo reports one. Emit `ObserverStarted { peer, run, pipeline_digest,
  layouts, trainers_by_stage, parameters, stamps }` instead of fabricated loss,
  steps or document counts. Add `SnapshotPublished { peer, run, snapshot_id,
  stamp }` and `Bootstrapped { source, snapshot_id, stamp }` after success.
* `RoundCompleted` **already has stage**. Preserve group, roster, outcome,
  coverage, frozen weight, minima and timing. Add `mode: AveragingMode`,
  `roster_modes: Vec<AveragingMode>` aligned with roster, plus follower
  counters on `TransferStats` with serde defaults. Skips have empty rosters.
  Keep Report totals as sums of per-stage attempts, applied rounds, remote
  exchanges and bytes. Emit one final trainer Report and Saved. Keep stable
  single-stage output keys. Scope test hooks and trace filenames by peer,
  stage and round. Update readers in `tests/training.rs`.
* In `cli/local.rs`, preserve Init, Bound, Bootstrap, Ready, Prime, Primed,
  Go and the absolute parent deadline. The worker verifies each live set
  plus self exactly equals the supplied sorted roster. Send
  `Ready { ids: Vec<PeerId>, stage_count: u16, cohort_digest: Digest }`
  after Started. Digest input is `b"agora-local-cohort-v1"`, run, pipeline,
  S LE16, then for every stage its LE16 ID, layout, LE16 count and sorted
  peer bytes. Parent recomputes from its own roster and compiled plan.
  Send `Primed { tokens: u64, by_stage: Vec<u64> }` after exactly one
  successful step credited on all stages and before launching any round.
  Validate all entries equal `batch*context`. Keep private 1 MiB frame cap.
* Parent identity becomes `(run,pipeline_digest,layouts)`. Check lengths,
  primary layout, expected split and layouts, bound worker ID, counts,
  phase and uniqueness. Key evidence by `(run,stage,round,group)`. Require
  identical sorted, unique in-cohort rosters and roles, positive remote
  and applied elements, actual payload and two distinct reporting members
  of that same agreement. Track verified stages **per worker**. A successful
  final report requires such evidence on every stage, a matching aggregate
  exchange count, one real saved file and clean child exit. No stage-0-only
  pass or group-ID collision can satisfy a missing stage. Preserve the
  existing kill, reap and pipe-drain error path.

## 5. Observer directory

### 5.1 Canonical document entry

Keep the existing namespace, endpoint-derived docs Author and author signature
verification. Use exactly `b"observer/" || lowercase_hex(peer_id)` (73 ASCII
bytes, no trailing slash). One current value per author and endpoint. One
endpoint advertises one full run at a time. The org still spans multiple runs.

```rust
// net/protocol/observer.rs, postcard field order as declared
struct ObserverRecordV1 {
    version: u8,                // 1
    peer: PeerId,
    incarnation: u64,           // same process value as signed progress
    sequence: u64,              // starts at 1, checked increment per publication
    run_id: RunId,
    metadata_digest: Digest,
    initial_weights_sha256: Digest,
    pipeline_digest: Digest,
    stage_count: u16,
    serving: bool,
    address: Vec<u8>,           // canonical ASCII EndpointTicket, <= 2048 bytes
    snapshot: Option<SnapshotSummary>,
}
struct SnapshotSummary {
    snapshot_id: Digest,
    owner_version: u64,
    min_round: u64,
    max_round: u64,
    stamp_digest: Digest,
    inline: Vec<StageStamp>,    // S records for S <= 256, empty for larger S
}
struct DocOrder { timestamp_us: u64, content_hash: Digest }
struct ObserverFact { order: DocOrder, record: ObserverRecordV1 }
struct ObserverDirectory { entries: BTreeMap<PeerId, ObserverFact> }
impl ObserverDirectory {
    fn observe(&mut self, verified: ObserverFact) -> bool;
    fn merge(&mut self, other: &Self) -> bool;
    fn get(&self, peer: &PeerId) -> Option<&ObserverFact>;
    fn candidates(&self, run: RunId, unix_us: u64,
                  banned: impl Fn(&PeerId) -> bool) -> Vec<&ObserverFact>;
}
```

* Serialize exact postcard, at most **16,384 bytes** including version.
  Fixed arrays serialize inline. Struct order is normative. Use bounded
  serde visitors for both vectors, checking size hint and each push before
  allocation. Reject trailing bytes, noncanonical varints via re-encoding,
  invalid booleans/options, unsupported versions, zero sequence, empty
  stage set, nonascending IDs, inconsistent counts, invalid stamp ranges
  and `serving != snapshot.is_some()`. Active rows require a nonempty ticket.
  Offline rows use empty address and None. The live directory can publish
  an unavailable row during startup or when serving is disabled.
* Use `version = 1` and `sequence = 1` on first publication. For S=256
  the inline vector is at most `256*(3+10+10)+2 = 5890` bytes for u16 and
  u64 varints. A 2,048-byte ticket and fixed fields fit below the entry
  cap. Treat disconnected, expired, disabled and withdrawn rows as
  ineligible for bootstrap.
* On the adapter side require `entry.author == peer == key suffix == ticket.id`
  for a serving row. Verify canonical ticket round trip, no raw invite in
  the ticket, nonempty usable addresses, concrete IP and nonzero port,
  and the same local/relay scope policy as invites. Reject unexpected
  address transports and relay URLs outside local policy. Do not install
  random directory routes into shared lookup. Resolve the chosen peer
  using its checked endpoint ticket. Recheck the authenticated QUIC ID.
* A stamp contains `(stage_id,stage_round,param_version)` in that order.
  Require IDs 0 through S−1, `1 <= param_version <= owner_version`, and
  checked room for future increments. Applied selectors can skip numbers
  and can exceed parameter versions. Exclude terminal u64 values that
  cannot advance. `stamp_digest = BLAKE3(b"agora-stamps-v1" ||
  postcard(ImageStamp))`. Min and max are across the complete applied vector.
  Validate inline values against the summary, and always verify the full
  vector when fetching. For large S the stream carries it. Never infer S
  identical watermarks. Record just the **currently serveable frozen**
  version, even if the model has advanced. Do not advertise an in-progress
  freeze. A directory entry carries no tensor payload or secret.
* `DocOrder` is authenticated document metadata supplied by the adapter,
  outside the postcard value. Match the pinned iroh-docs `Record::cmp`
  with lexicographic maximum of (timestamp in Unix microseconds, 32 raw
  hash bytes). Do not order by random incarnation, arrival, high round or
  author-provided sequence. Use this order even for identical payloads
  written anew. A deterministic bounded map retains the lowest 512 peer
  IDs after per-key max. This top-set projection commutes with union and
  per-key max. It is idempotent, associative and commutative for the same
  verified fact set. Use a separately bounded exact-key watch for the one
  configured pin so directory pressure cannot evict it. No first-arrival
  eviction. Use tombstone **values** for offline status. Retain high-water
  facts on expiry and ban, filtering at query time. Never synthesize a
  record by merging coordinates across snapshots.
* Refresh at 10 s and immediately on promotion, address change or graceful
  withdrawal. Consider a row a discovery candidate for 30 s from the signed
  docs timestamp, with up to 5 s future skew. Check `now` supplied by the
  caller, use saturating arithmetic and reject farther-future records at
  query. The adapter also limits the same unchanged order to 30 s of
  monotonic elapsed time after first observation. Replays and scans cannot
  renew it. Clocks can make discovery unavailable. QUIC contact with the
  pinned identity and exact snapshot is still mandatory. An incarnation
  change invalidates previously selected requests. Sequence is diagnostic,
  monotone for a well-behaved publisher. The docs order resolves conflicts.
  Do not use directory freshness to set `StageSchedule` floors.

### 5.2 Adapter and replication

Add `OrgFact::Observer(ObserverFact)`, `observer_key`, `encode_observer`,
a checked entry decoder with order metadata and
`FilterKind::Prefix(Bytes::from_static(b"observer/"))` to
`DownloadPolicy::NothingExcept`. Subscribe before starting sync as today.
Have the same decoder feed local successful writes, InsertRemote,
ContentReady, scans and late sync. Verify entry key length and claimed
length before retaining it, read via the blob reader with a 16,385-byte
limit, and require actual length and content hash. Avoid unbounded
`get_bytes` for unchecked content.

```rust
// io.rs. Keep receipt and accusation methods on Organization.
trait ObserverOrg: Organization {
    type Watch: MembershipWatch;
    fn directory_watch(&self) -> Self::Watch;
    fn observer(&self, peer: PeerId) -> Option<ObserverFact>;
    fn publish_observer(&self, row: ObserverRecordV1)
        -> impl Future<Output = Result<DocOrder>> + Send;
}
```

Implement for an endpoint-scoped handle backed by `Transport` and the
simulated endpoint. Factor existing `Organization` forwarding out of the
stage-only implementation. `OrgState` holds the pure directory, a revision
watch and local freshness bookkeeping alongside bans and ledger. Snapshot
state in short synchronous sections. Never call transport I/O under the org
lock. Wake discovery on insert, replacement, expiry, invalidation or ban.

* Use a serialized latest-value publication task with at most one in-flight
  write and one coalesced desired row. Keep ban and ledger queue capacity.
  Do not use lossy `try_send` for the only advertisement. Acknowledge after
  `set_bytes` and `get_exact(author,key,false)` return the matching hash
  and a newer docs order. Retry transient errors with bounded backoff,
  supersede stale jobs and report persistent failure. Never ack a superseded
  row as published. Ensure fair servicing of inbound events, scans and writes.
  Local ack does not imply remote delivery.
* Replace append-only observer dedup by latest order per retained author.
  Dedup by hash alone or the old `(author,key,hash)` cannot represent
  refreshes. Bound pending **entries** at 512 total, including aliases of
  a hash, coalesce replacements and expire unresolved work. Scans recover
  dropped events. Bound existing dedup caches too, allowing idempotent replay.
  Enable obsolete blob collection with `ProtectCallbackHandler::new()`,
  `MemStore::new_with_opts` with a 60 s `GcConfig` and its protection
  callback, and `Docs::memory().protect_handler(handler)`. Protect all
  current doc references. Retain the store handle and shut it down.
* Prefix policy filters keys. It does **not** enforce a byte cap on the
  underlying automatic blob fetch before application validation. Keep
  private invitations and treat organization membership as a trust boundary.
  A malicious namespace writer can still exhaust the stock in-memory
  replica with unrelated keys or large blobs. The 32 MiB bound concerns
  transfer scratch. Do not claim it covers docs storage. Deployments
  admitting untrusted writers need separately quota-enforced storage and
  intake controls. No checkpoint bodies enter iroh-blobs.
* Retain `Transport::ledger_snapshot()` and expose the same snapshot on the
  Observer. On successful checkpoint save, optionally persist the already
  replicated view as a separate atomic JSON sidecar keyed by hex peer ID,
  with run, image stamp and observation time. Label credits as org-wide
  stage work observed at that time. Do not imply a transactional cut across
  docs and model or rewrite authoritative receipts.

## 6. Frozen checkpoint and boundary wire

### 6.1 Freeze and publication

Model ownership and network lifetime are independent. A request can only
pin an existing immutable artifact. It cannot run an owner command, start
a save, select arbitrary files, choose a codec, or allocate a new model.

```rust
struct FrozenImage {
    identity: Arc<RunIdentity>, stamp: ImageStamp,
    stages: Vec<FrozenStage>, permit: ImagePermit,
}
struct FrozenStage { id: StageId, values: Box<[f32]> } // canonical param order
struct StageBlob { id: StageId, offset: u64, len: u64, hash: Digest }
struct FrozenArtifact {
    meta: SnapshotMeta, snapshot_id: Digest, manifest_bytes: Box<[u8]>,
    stages: Vec<StageBlob>, file: File, permit: ArtifactPermit,
}
struct BoundaryCatalog { current: Option<Arc<FrozenArtifact>> }
```

1. Reserve an image slot **before** scheduling a freeze. Limit to one
   background image per endpoint, exactly `4 * pipeline.parameter_count()`
   bytes of owned values plus locally bounded metadata. Validate sizes and
   use fallible allocations. A failed reservation skips this tick. Keep at
   most one dirty request. No per-request copies. Never use shallow tensor
   clones or `Sparta::snapshot` as a full freeze. The latter selects a
   partition and supersedes the active generation.
2. On the CPU Observer, implement an incremental freeze at owner command
   boundaries. Capture the complete stamp once. Maintain one private
   canonical destination with a copied-prefix cursor per stage. Copy at most
   65,536 FP32 values per maintenance turn, then service queued commands.
   Before an **apply to k** that can change uncopied values, preserve the
   preimage of its selected positions beyond that cursor from the bound
   FP32 snapshot and its exact active indices. Track first preimages in a
   one-bit-per-element bitmap. Skip already preserved positions on later
   applies and during prefix copy. This needs at most `ceil(P/8)` extra
   bytes for P parameters. Indices are owner-local and CPU-resident.
   Check the snapshot generation before using it. Preserve before scatter,
   even on a later rollback. If capture fails, discard that image and
   proceed with a valid apply. A poisoned owner discards the image and
   stops. Never mix versions by merely copying a later stage on a later tick.
   Test the algorithm against a synchronous deep-copy oracle.
3. The owner loop alternates bounded maintenance turns with queued commands,
   including when the command channel is continuously busy. When idle during
   capture, continue copying without blocking on another command. Save the
   pending freeze reply until completion. Cancel and reclaim on closed reply
   or shutdown. Keep all disk, hashing, encoding and network waits off the
   owner. Normal trainers have **no periodic freeze work** by default.
   The serving API accepts a frozen artifact from any peer, including a
   trainer's existing quiescent startup or drained final save. For live
   opt-in trainer exports use a complete owned CPU deep copy at a serialized
   safe point before the next dense step. Measure and report this O(P)
   copy pause. Never use sparse first-preimage tracking across AdamW. No
   active trainer waits on a downloader. A zero-pause dense copy is outside
   the guarantee.
4. One supervised blocking exporter consumes the owned image. Refactor
   `BoundaryWriter` to write from ordered FP32 blocks or the existing
   borrowed source. Build **one** private seekable temporary with all stage
   streams, per-stage offsets, lengths and BLAKE3 hashes. Use checked
   positioned reads or separate handles with independent cursors. File
   clones sharing a seek offset cannot back concurrent readers. Flush,
   verify expected lengths and canonical bytes, then atomically replace the
   catalog's Arc. Advertise only after promotion. A race against an old
   advertised ID returns Stale and causes rediscovery. An already admitted
   reader pins its generation. Failed exports leave the prior artifact intact.
5. Cap artifact storage at **two generations including construction and
   retired pins**. If a retired generation is pinned, coalesce further builds.
   Acquire permits before allocation and return them on last drop. Bound
   each artifact by the local length formula in §6.2. Limit each receiver
   to one encoded spool plus one validated FP32 set. Failed writes, ENOSPC,
   reader loss, timeouts and cancellation remove private files. Use temporary
   files with no public pathname and local disk quota checks. Operator
   requested durable .safetensors files are separate retention.
6. Reuse this exact image for periodic canonical full saves. Refactor the
   sorted `write_canonical_safetensors` and verification loops to also accept
   immutable FP32 slices by parameter name across stages. Preserve the
   existing header, little-endian data, sync, reopen, exact verification,
   no-clobber rename and directory sync. Coalesce save ticks during build,
   skip an already saved version, retry failures on the next interval.
   Graceful final save may reuse existing owner `save(Full,...)` after
   drain. Report errors and already-published paths. Never publish a partial
   image as current.

### 6.2 Exact `agora/boundary/2` contract

Register `BOUNDARY_ALPN: &[u8] = b"agora/boundary/2"` on the same Router.
Use a dedicated ALPN connection per fetch, one client-initiated bidirectional
stream, one request and one response. The server refuses extra streams.
This avoids sharing connection flow control with training and allows
bootstrap before stage progress exists. Preserve the existing
`StreamTransport::open_bi(peer)` signature. Implement it on an ALPN-specific
`IrohBoundaryNet` and `SimBoundaryNet` alongside the existing SPARTA adapters.
No changes to unrelated implementers of the public trait.

```rust
// net/protocol/boundary.rs. Postcard field and variant order are normative.
struct RequestBody {
    version: u8,              // 2
    client: PeerId, server: PeerId, run_id: RunId,
    metadata_digest: Digest, pipeline_digest: Digest,
    initial_weights_sha256: Digest, snapshot_id: Digest,
    scope: LoadScope,         // Full=0, Stage=1 followed by postcard u16
}
struct BoundaryRequest { body: RequestBody, proof: Digest }
enum BoundaryReply {
    Ready { request_hash: Digest, snapshot_id: Digest,
            scope: LoadScope, meta: SnapshotMeta },  // 0
    Busy,                                           // 1
    Stale,                                          // 2
    Unavailable,                                    // 3
    Incompatible,                                   // 4
}
struct SnapshotMeta {
    run_id: RunId, metadata_digest: Digest, pipeline_digest: Digest,
    initial_weights_sha256: Digest, partition_seed: u64,
    stage_count: u16, owner_version: u64, stamp_digest: Digest,
    full_manifest_len: u32, full_manifest_hash: Digest,
}
```

**Primitives.** All explicit fixed-width integers below are unsigned little
endian. Postcard fields use the crate's normal serde representation, including
varints. A control is `u32 byte_len || exact postcard`, length 1–1,024.
Reject illegal tags, trailing bytes and any bytes differing from re-encoding.
All digests are raw 32 bytes. Concatenation is denoted by `||`. Domain strings
are exact ASCII with no terminator. Hash is BLAKE3. Checked conversions and
exact reads apply to all lengths. Never cast a peer count directly to a
capacity.

**Authorization.** QUIC authenticates endpoint identity. A public endpoint
also needs proof that the requester holds the private invitation. Use
`key = blake3::derive_key("agora-v4 boundary-request-v2", &invite.key)`,
`proof = blake3::keyed_hash(&key, &postcard(body))`. Verify with the
library's hash equality. Bind client and server to the actual authenticated
remote and local IDs. Reject self, bad proof, identity, ban, or malformed
opening by reset before disclosing metadata. Never log the proof or invite.
A repeated valid request by that same authenticated member is an idempotent
read subject to admission and the exact current snapshot. Use ordinary
authenticated connections, no early-data requests. `request_hash` is
`hash(postcard(body))`. This authorization covers checkpoint reads only.

**Snapshot construction.** Use lossless `WireCodec::Raw(WirePrecision::Fp32)`
and `DEFAULT_CHUNK_ELEMS=524288` for boundary v2 regardless of SPARTA precision.
This fixes lengths and avoids Zstd workspace contention. Add
`FullBoundaryManifest::expected_per_stage(pipeline, run_id, initial_sha256,
partition_seed, &ImageStamp, codec, chunk_elems)` returning `Result<Self>`.
Keep the current uniform `expected` helper for existing callers. Build every
`BoundaryManifestV2::expected` with the corresponding stage's stamp.
Expose checked `canonical_bytes()` on both manifest types. No wire
deserialization of their tensor descriptors. Compute canonical full manifest
bytes `F = postcard(FullBoundaryManifest)` in existing field order, with all
S stages, including for single-stage transfers. Stage manifest bytes are
`M[k]`. Require each M at most 1 MiB, F at most 8 MiB. Preflight the
local metadata with maximum-width counters before enabling service or
bootstrap. These limits apply to boundary service only.

A stage stream `B[k]` is exactly the existing `BoundaryWriter` output.

| Part | Bytes |
| --- | --- |
| Preamble | `u32 len(M[k]) \|\| M[k]`, magic AGORAB02 and version 2 inside the manifest |
| Each of `C=ceil(P/524288)` records, P = stage parameter count | `H = u32 index \|\| u64 element_offset \|\| u32 count \|\| u32 encoded_len` (20 bytes). `D = 0x06 \|\| u32 count \|\| u32 0 \|\| count` finite FP32 LE values. `encoded_len = 9 + 4*count`. Then 32 bytes `hash(H \|\| D)` |
| Trailer | `hash(M[k] \|\| all ordered (H \|\| D \|\| frame_hash))`. The manifest length prefix is excluded |
| Exact total | `4 + len(M[k]) + 4*P + 61*C + 32` bytes |

Indices start at zero. Offsets, tail lengths, partition version and seed,
codec, names, dimensions, offsets and layout all come from local expected
metadata. The 526-frame OLMicro count applies to the unsplit model. For
S stages sum the S separate ceiling divisions.

For each stage form exactly 58 bytes
`T[k] = u16 k || u64 stage_round || u64 param_version || u64 len(B[k]) ||
hash(B[k])`. Set `meta.full_manifest_hash = hash(F)` and use §5's stamp
digest. Compute the content pin independent of serving address and scope.

```text
snapshot_id = BLAKE3(b"agora-boundary-snapshot-v2" ||
                     postcard(meta) || T[0] || ... || T[S-1])
```

**Exchange.** The client sends one BoundaryRequest control and FIN. Require
request EOF. The server sends one BoundaryReply control. An error has FIN
immediately. On Ready send exactly the following bytes, in order, then FIN.

```text
T[0] ... T[S-1]                         // complete fixed-size index
F                                      // exactly meta.full_manifest_len
for k in requested stage IDs:
    u16 k || u64 len(B[k]) || B[k]      // Full: 0..S in order, Stage(k): k only
```

The authenticated server computes scope from the request and validated
pipeline. Unknown scope or incompatible identity returns Incompatible.
Unavailable means no active artifact, Stale means expected ID differs, Busy
means optional work cannot be admitted. Capacity exhaustion before reading
an authenticated request permits immediate reset. A failure after Ready
resets both halves. Use reset/stop 1 on cancel, 2 on ban, 3 on overload,
4 on protocol failure. Never append a second reply. Require clean EOF on
both directions and bound `stopped()` waits. A FIN acknowledgement only
confirms transport delivery.

Client checks reply hash, scope, exact directory and optional operator pin,
identity, stage count and limits **before** accepting the index. Read exactly
S rows, hashing incrementally. Check stage order, stamps, calculated lengths,
summary, recomputed root and locally constructed F length and hash. Compare
incoming F byte-for-byte to expected bytes in bounded blocks. Reject
duplicates, omissions, permutations, foreign runs, wrong cuts, layout, seed,
codec, lineage and any trailing bytes. Check every selected body length
against both the index and local formula, then hash every selected body
including preamble and trailer. Never trust the sender to define expectations.
Single-stage requests verify the full index and F but transfer and allocate
only the requested body and replacement store.

### 6.3 Network and synchronous I/O boundary

```rust
// net/transport/boundary.rs
trait BoundaryNet: StreamTransport + ObserverOrg {
    fn boundary_limits(&self) -> &BoundaryLimits;
    fn boundary_stop(&self) -> CancellationToken;
    fn ban_watch(&self) -> watch::Receiver<BTreeSet<PeerId>>;
    fn budget(&self) -> &ByteBudget;
}
struct BoundaryLimits {
    opening: Duration, idle: Duration, total: Duration, bytes_per_sec: u64,
}
struct ExpectedBoundary {
    run_id: RunId, pipeline: Pipeline, metadata_digest: Digest,
    initial_weights_sha256: Digest, partition_seed: u64,
}
struct VerifiedFull {
    identity: Arc<ExpectedBoundary>, source: PeerId, snapshot_id: Digest,
    stamp: ImageStamp, set: ValidatedBoundarySet,
}
enum VerifiedDownload {
    Full(VerifiedFull),
    Stage { source: PeerId, snapshot_id: Digest, stamp: StageStamp,
            stage: ValidatedBoundary },
}
async fn fetch<N: BoundaryNet, D: BoundaryIo>(
    net: &N, io: &D, expected: Arc<ExpectedBoundary>, pin: &SelectedSnapshot,
    scope: LoadScope, deadline: tokio::time::Instant,
) -> Result<VerifiedDownload>;
async fn serve<N: BoundaryNet, D: BoundaryIo>(
    net: &N, io: &D, peer: PeerId, pair: (N::Send,N::Recv),
    catalog: &SharedCatalog,
) -> Result<()>;
```

Define the shared stamp types once in `tch/boundary.rs` and wire DTOs in
`net/protocol/{observer,boundary}.rs`. The controller projects `RunIdentity`
into `ExpectedBoundary` from local inputs. No network type depends on a
training config or owner. Keep constructors of accepted selections and
verified downloads private. Re-export a safe facade from `net/mod.rs`.

```rust
impl Transport {
    fn observer_directory(&self) -> Vec<ObserverFact>;
    fn serve_boundaries(&self, catalog: SharedCatalog) -> Result<BoundaryService>;
    async fn fetch_boundary(&self, expected: Arc<ExpectedBoundary>,
        pin: SelectedSnapshot, scope: LoadScope, deadline: tokio::time::Instant)
        -> Result<VerifiedDownload>;
}
impl BoundaryService {
    async fn close(self) -> Result<()>;
}
```

Registration binds a catalog once to the endpoint handler. A dropped service
closes admission and triggers tracked cleanup. The endpoint-level service
is independent of training role. A trainer explicitly serving a frozen image
can publish the same directory schema. Its signed stage role stays Normal.
Expose a safe `Transport::select_snapshot(peer, run, snapshot_id)` returning
`Result<SelectedSnapshot>`. Define `SelectedSnapshot` as a verified, live
`ObserverFact` plus the checked ticket route and required snapshot ID.
`SharedCatalog = Arc<Mutex<BoundaryCatalog>>`. Implement membership proof
signing/verification as endpoint methods on `BoundaryNet` named
`make_request(&self, body: RequestBody) -> Result<BoundaryRequest>` and
`verify_request(&self, remote: PeerId, req: &BoundaryRequest) -> Result<()>`.
The raw invite key stays in the endpoint adapter. Reuse identical proof
code with a deterministic test secret in sim.

```rust
trait BoundaryIo: Clone + Send + Sync + 'static {
    fn run<T: Send + 'static>(&self, job: impl FnOnce() -> Result<T> + Send + 'static)
        -> impl Future<Output = Result<T>> + Send;
}
```

Production runs file operations through a tracked, bounded blocking executor.
Simulation invokes the same jobs inline on tiny fixture files. No wall-clock
timeouts, OS entropy for protocol decisions or blocking-pool ordering in DST.
A worker owns its file, byte lease and admission token until completion, even
if an async waiter is cancelled. Register before checking stop. Check a
cancellation flag between blocks. No blocking worker ever waits for QUIC.

1. Pull at most 64 KiB at a time from a positional artifact reader, write
   it completely with backpressure, then fetch the next block. Avoid an
   implicit Tokio file buffer or unbounded producer channel. A small bounded
   controller handles opening, index and manifest comparison separately.
2. Download selected bodies to a single private encoded tempfile using
   sequential bounded writes. Track exact checked `(offset,len)` per stage.
   Require hashes, transport EOF and identities before installation. The
   extra encoded spool is intentional. It bridges async `RecvHalf` and
   synchronous `Read` without a worker blocked on a network channel.
3. Pass one independent `Read` slice per selected stage with EOF exactly
   at its length. Full uses `BoundaryReader::read_all(&expected, slices)`.
   Stage uses `BoundaryReader::read_from(&expected.stages[k],slice)` and
   later `ValidatedBoundary::try_install` with the local StageContext and
   store validation. Never call read_all on a truncated stage list.
   Harden read_all to check nested run, order, shared lineage and seed plus
   expected pipeline binding. The validated wrapper carries trusted stamps
   alongside the private set. Release the encoded spool on completion.
4. For raw FP32 add a streaming branch in the existing writer and reader.
   Reuse `record`, `codec::validate_header`, tag and trailer checks. Incrementally
   hash LE blocks, validate every scalar and write native FP32 into the
   same private spool. On bad tag discard the entire spool. Compare manifest
   bytes incrementally. Keep old split-codec paths for local callers.
   Golden-test byte identity with existing BoundaryWriter and cross-read
   both implementations. Avoid 2 MiB frame plus 2 MiB decode allocations
   on the new service path. Allocate expected metadata only after deriving
   dimensions from the trusted pipeline. Validate `meta.stage_count` against
   it before reading any index row. Reuse one local expected F and compare
   windows. Never buffer a second peer-supplied F.

### 6.4 Install transaction

**Order** — verify local plan and base, bind transport and start org, choose
and fetch a candidate, privately install, then join stages, evaluate and start
the feeder. Org sync starts from invite seeds at bind and the record carries
a verified address. There is no need to announce a Normal at round zero while
it downloads. Keep original run ID, corpus, pipeline, partition seed, initial
file digest and trainer device. Loading the downloaded bytes through the
ordinary `weights` path would change the run ID.

* Arm the directory and ban watches before selection. Require the configured
  peer, serving row, live compatible identity and pin. For the requested scope
  require no applied round below the local baseline or configured floors,
  and at least one strictly newer applied round. Same-source, same-incarnation
  refreshes with identical rounds may advance only when a previous verified
  stamp exists, owner version increases and no parameter version regresses.
  Never order different peers by owner version. A first base-only image at
  round zero is ineligible for catch-up. Skip stale candidates until timeout.
  Before Ready, a replaced ID returns Stale. Retry from byte zero within
  the original deadline. An operator-pinned ID never follows a different
  snapshot. **Ready pins the selected ID for this entire transfer.** A
  heartbeat or a later publication by the same live, serving incarnation
  for the same run cannot invalidate it. Bind the received root to the
  original verified advertisement. Continue to require a live serving row,
  no withdrawal, no change of identity, and the original local freshness
  floors. Track revocation in the fence even if the source later reappears.
  At 8 MiB/s an OLMicro image needs over 131 s, so insisting on the latest
  ID at commit would starve a client during 60 s publication cycles.
* Before issuing InstallFull check membership ban, publication and
  cancellation again. The owner checks the expected starting version and
  pristine startup state, exact identity and set owner version. Call
  `try_install_all(&model,&pipeline,device,build_optimizer)` privately.
  Trainer builds fresh AdamW with the configured LR, Observer builds `()`.
  Verify all layouts, devices, IDs, counts and stages. Wrap installed stores
  and modules in `LoadedStage`, then `StageHost` with their own stamps.
  Prepare any warmup indices on the private hosts. No optimizer state,
  local steps, token debt or open attempts are imported.
* Use a one-shot `InstallFence` with states Pending, Cancelled and Committed.
  Guard final authorization under the same short lock as updates to the
  selected org entry and ban state. Recheck the source, incarnation,
  pinned transfer ID, current serving status and freshness, deadline and
  stop. Transition Pending to Committed together with one infallible
  host-vector and version swap.
  Drop old stores outside the lock. Cancellation wins before that point or
  observes the committed result. A dropped reply cannot be reported as an
  aborted transaction after commit. Wait for the owner fence to resolve if
  a deadline races commit. Never hold org locks during model construction.
* Initialize each session with its **own** applied round as `stage_round`
  and initial `closed_round`. `StageSchedule::new` seeds highest accepted
  from closed. Earlier local history can only raise the fence. A remote
  aborted selector conveys no usable weights. Start with zero tokens,
  no seek and no inflight lease. The next Normal floor handles skipped
  attempts. Full owners reject Stage-only installs. Stage downloads are a
  validated API for future single-stage consumers.
* Any precommit failure drops all replacement hosts, optimizers, spools
  and permits. Base tensors, versions, controls and ledger remain unchanged.
  No partial fallback or in-run hot swap. A ban learned after commit prevents
  future service and fetches. It cannot retroactively undo committed tensors.

## 7. Admission, budgets and cleanup

### 7.1 Resource ownership

Keep the process-wide `LANES` in [budget.rs](../src/net/transport/budget.rs)
and the endpoint-local stop and job tracker. Split only the old 1 MiB Control
allowance into disjoint sublanes. No borrow from Accumulator or Workspace.

| Lane | KiB | Lifetime |
| --- | ---: | --- |
| Accumulator | 4096 | One maximum 524,288-element f64 reduction or smaller FIFO admissions |
| Contribution | 9728 | Encoded input, split scratch and decoded FP32 through accumulation |
| Reply | 5632 | Received mean wire and split scratch until decoded into result storage |
| Write | 6144 | Sender encode and upload, released before reply |
| Broadcast | 3072 | One shared encoded response through last trainer write |
| Workspace | 3072 | Two 1,536 KiB CPU jobs, retained until actual return |
| Control | 512 | Eight existing 64 KiB SPARTA control reads |
| FollowTx | 128 | Eight independent 16 KiB raw follower write blocks |
| FollowRx | 128 | Eight independent 16 KiB raw follower read blocks |
| BoundaryTx | 128 | Two 64 KiB outbound checkpoint blocks |
| BoundaryRx | 64 | One 64 KiB inbound block or raw spool validator |
| BoundaryBuild | 64 | One 64 KiB local raw artifact encoding block |
| **Total** | **32768** | **32 MiB** |

Use the same caps and counters in `default`, `isolated` and `shared_endpoint`.
Replace hard-coded array lengths with a common lane count. Count peak per
lane, waits and current jobs as well as global high water and peak jobs.
Share **capacity and aggregate counters** at process scope, while preserving
per-transport live counters for existing independent cleanup assertions.
Do not wait for another endpoint's bytes at shutdown. Simulated endpoints
in one SharedBudget keep shared aggregate metrics. Test aggregate quiescence
only after all participating stages or endpoints quiesce.

* Keep transport scratch inside byte leases. Fixed control headers, locally
  sized expected metadata, immutable model images, received result slots,
  host preimages, device indices, tensor installation buffers, task state,
  docs, QUIC windows and allocator overhead have separate bounds.
  An Observer needs a live 4P-byte master, at most 4P bytes of freeze
  storage plus a first-preimage bitmap, selected state and tensor overhead.
  A startup install may briefly need two complete models on the target
  device. Keep install and export mutually exclusive. Reject insufficient
  configured storage before accepting work. Treat a native allocator abort
  as process failure, outside the recoverable transaction contract.
  A maximum FP32 transfer costs `wire=2,621,449`,
  `contribution=4,718,601`, `accumulator=4,194,304` bytes. Verify two
  simultaneous maximum contributions fit. One stage owns at most one
  active selected snapshot and output. A producer retains at most one extra
  copy of its assigned means. Count actual `Sparta::partition_len` including
  tiny tensors. The upper bound per stage is the sum of `ceil(numel/20)`
  over tensors. Measure RSS, reserved model bytes and temporary disk separately.
* FollowTx and FollowRx use distinct capacity even when simulated peers
  share one process. Lease one block at a time. Do not wait for an
  unpublished slot while holding a block. Fix the maximum active follower
  handlers per endpoint at 32, with one per admitted Observer/reducer/key.
  Try-admit separately from SPARTA data streams. Use a short write deadline
  `min(sender_ms,2s)` per block and the group deadline. Never make the
  training reduction wait on follower admission. No follower holds
  Contribution, Write, Broadcast, Accumulator or Workspace.
* SPARTA currently caps inbound connections at 256, inbound streams at
  512 and outbound at 256. These limits apply to the whole endpoint.
  Separate short matchmaking permits from long exchange permits, reserving
  an independent bounded set of 256 short inbound and 256 short outbound
  controls. Keep 512 inbound and 256 outbound data slots. Use at most
  512 short opening parsers before classification. Apply try-admission
  before spawning independent handler tasks and reap completed handlers.
  Keep the byte lanes fixed. Excess work returns bounded Pending or reset.
  Do not wait for capacity while holding a peer's stream needed by the
  current chunk. Keep all sender futures independently polled. Use FIFO
  outbound credit with bounded initial deadline and round-robin stage starts.
  On saturation retire missing opens and release permits at the deadline.
  Partial coverage is possible when S times fanout exceeds capacity. Report
  pressure and retry with rotating stage priority. Do not promise 256
  simultaneous complete rosters on arbitrarily many stages.
* Use process-scoped bulk admission coupled to the budget instance.
  At most two serving connections, one per remote ID, one outbound fetch,
  one active build. Try-acquire before spawning/allocating and bound every
  pre-request connection to 3 s. Use a separate nonqueueing admission
  for inbound services. Never accept a waiting list of downloading clients.
  Use the reserved block for control scratch too. No simultaneous Tx and
  Rx lease requirement in a single endpoint task. Drop the receive block
  before handing the same slot to the validator. Build holds only Build.
  A network flood cannot trigger a freeze or duplicate a spool.
* Defaults for boundary operations are 3 s to open/read the request, 10 s
  without data progress per direction, absolute serving cap 600 s and
  client deadline from configuration including discovery, retries, validation
  and precommit authorization. The effective stream cap is the earlier
  deadline on that side. Retry Busy and transient connection loss with
  250 ms–5 s bounded exponential backoff, releasing all files and slots first.
  Retry Stale only on a newer verified advertisement. Identity, integrity,
  policy or authorization failure is terminal. Keep deadlines absolute
  across partial reads and writes. A one-byte trickle cannot reset total time.
* Rate-limit aggregate boundary egress with one process token bucket, burst
  64 KiB, 8 MiB/s default if bandwidth is unspecified. Otherwise use
  `min(8 MiB/s, floor(bandwidth_mbps * 1_000_000 / 32))` bytes/s, with
  checked conversion and a minimum 1 byte/s. This reserves at most a quarter
  of the advertised link for bulk reads. Pause new bulk writes while local
  SPARTA has a queued accumulator or blocked trainer writes. Recheck on
  a bounded timer and respect the same deadlines. Never hold a trainer lane
  during throttling. Large downloads can time out on slow links. Dedicated
  ALPN and caps isolate app resources, without promising physical network QoS.

### 7.2 Ban handling, relay and shutdown

* Add a `BoundaryProtocol` handler at router construction with an initially
  empty catalog, weak endpoint reference or initialized weak slot, independent
  bulk admission and task tracker. No router-to-Transport strong cycle.
  One connection registry covers both ALPNs by peer and stable connection
  ID, or use separate bounded registries purged together in `enforce_ban`.
  Never reuse an outbound SPARTA connection as a boundary connection.
  Do not hold the org mutex when closing connections or waking watchers.
* Check bans before and after dial, at authenticated accept, atomically
  during registry insertion, before accepting each stream, before pinning
  an artifact, on each block and at installation. Register the ban watcher
  **before** inspection. A new ban removes routes, rejects new coverage,
  cancels active underlying connections and wakes blocked reads, writes,
  admission and download validation. Use cancellation guards to reset and
  stop abnormal streams. Shutdown, overload, stale snapshots, packet loss
  and integrity failures do not create SENTINEL votes. The existing
  `BanTable` retains distinct author votes across all stages. A second
  stage never counts as a second voter. Keep filtered query semantics.
* Normalize `allow_relay = internet || relay.is_some() || serve_relay.is_some()`
  at CLI, both configs and `Transport::join_with_options`. Today's
  `TrainingConfig::validate` checks only internet. Reject relay options in
  Solo, local parent and worker. A loopback bind with port 0 can still
  advertise its actual bound address. For `0.0.0.0:3340` or `[::]:3340`
  require an explicit reachable `relay` URL and reject unspecified hosts.
  Use the same URL for the Observer endpoint's custom relay and clients.
  `serve_relay` is the listener, `relay` is its advertisement when both
  are set. Validate before spawn. A public TLS proxy must route back to
  the bound HTTP server and be reachable from the VM. Wait for
  `endpoint.online()` as today. A bare wildcard is insufficient.
* The embedded relay's `BanAccessControl::on_connect` denies new connections
  from banned IDs. It does not evict existing relay clients or require an
  invite. Apply stage and boundary bans independently. Restrict exposure
  of a public relay separately. The docs and gossip ALPNs also retain their
  own protocol access semantics.
* **Shutdown order** — stop new launches, publishes and boundary admission.
  Publish unavailable with an acknowledged local write and at most 2 s
  grace before stopping docs. Cancel downloads, active bulk readers and
  stale freeze requests. Drain or cancel rounds as in §4, reaping every
  JoinSet and watcher. Use a bounded grace of `min(30s,round_timeout)` on
  Observer stop. A failed or cancelled queued owner reply must drop its
  guard/output. Await Barrier to serialize any already executing command.
  Verify clean controls. Perform the final save if the owner is healthy.
  Finish or cancel exporter and follower workers. Stop and drop the feeder
  on a blocking thread. Release session clones and close **each** owned
  session, collecting all errors. Treat failed `Arc::try_unwrap` as a
  lifecycle bug and invalidate via the coordinator's cancellation handle.
  Today's optional `Arc::into_inner` path can silently skip close.
* Call the shared `Transport::shutdown` once from the supervisor, including
  startup errors. Preserve `OnceLock<Shutdown>` and the durable outcome
  for concurrent or cancelled callers. Under the admission fence stop task
  registration, cancel root, invalidate remaining generations and stop
  budget admission. Await subscriptions, opening/stream trackers, blocking
  jobs and org driver, close docs/router and blob store in dependency order,
  then stop relay last. Keep the current five-second public waiter timeout
  distinct from ongoing cleanup. Provide an internal `wait_closed` for the
  supervisor to await the same durable result after a timeout. Release all
  owner senders and join the OS thread off-runtime. Preserve the original
  error plus cleanup errors. Use a bind guard to unwind partial relay,
  endpoint, router or doc startup. No service may detach a task that retains
  an owner handle, generation, byte permit or file after its supervisor exits.

## 8. Failure model and trust

| Event | Required result |
| --- | --- |
| Missing peers on one topic | Direct discovery reports actual counts. Local gate fails before Prime. Healthy direct stages continue |
| Lagged watcher, same peer on several topics | Reinspect all tables after coalesced wake. One expiry cannot evict a sibling's address |
| Busy owner, expired offer, different group, stale generation | Refuse before mutation. Clear seek or roll back the exact lease. Never consume a later attempt |
| Accumulator queue, cancelled codec, late writer | Fair per-chunk grants, finite deadlines, keep lease through worker completion. Preserve earlier committed chunks |
| Receiver absent, no positive evidence, rejected mean | Optional handler terminates independently. No invented mean, receipt or remote coverage. Missing coordinates stay unchanged |
| Shutdown or ban during install | One linearization point decides commit versus cancellation. Precommit failure leaves all live stages and counters intact |
| Same round in multiple groups or stages | Match all run, stage, selector and group fields. Bind stream roles, digest and generation. Never use round alone as identity |
| Forged directory key, replay, inflated watermark | Reject wrong author, format and stale order. Require pin and actual endpoint. Directory cannot drive scheduler or preallocate tensor state |
| Snapshot rotated during transfer | After Ready finish the pinned generation through ordinary rotation. Abort on withdrawal, ban or incarnation change. Never splice checkpoints |
| Missing stage, invalid proof, disk full, bad frame, trailing data, wrong optimizer | Abort the whole requested transaction. No automatic fallback, vote, promoted file or leaked spool |
| Numerically poisoned live store or rollback failure | Stop owner, invalidate serving, suppress new snapshots and final publication, surface fatal error |

**Trust boundary.** A valid invite authorizes a group member. It cannot
establish honest training, independent voters or correct finite weights.
Postcard validation, QUIC identity, hashes and lineage checks establish
consistency with the selected source. A malicious source can compute valid
hashes for poisoned weights. Require an out-of-band trusted peer pin,
prefer an independently supplied content pin, and optionally verify an
independently evaluated safetensors release before using a high-value
checkpoint. A hash copied from the same untrusted directory adds no
independent trust. An operator pin is also trust in the advertised counters.
Do not treat the work ledger as a commitment to model contents. The Observer
receives structurally verified reducer results without casting statistical
votes from a stale reference. A malicious reducer can equivocate. Independent
training validation or external content approval is needed to detect that
case reliably. Regenerated endpoint identities require explicit re-pinning.
The threat model retains the existing limits of invite-based membership
and quorum voting.

## 9. Simulator changes

Model an endpoint explicitly. Two unrelated SimNetworks with a shared
semaphore cannot test dispatch, org or lifecycle isolation.

```rust
struct SimEndpointState {
    id: PeerId, incarnation: u64,
    stages: Mutex<BTreeMap<StageKey, Arc<SimStageState>>>,
    dispatcher: Arc<SpartaDispatcher<SimSend,SimRecv>>,
    org: Mutex<SimOrg>, catalog: SharedCatalog, tasks: Mutex<JoinSet<()>>,
    closed: AtomicBool,
}
struct SimStageState {
    key: StageKey, generation: u64, table: Mutex<ProgressTable<PeerId>>,
    table_tx: watch::Sender<u64>, control: StageControl,
    sentinel: Arc<Mutex<SentinelGate>>, expiry_started: AtomicBool,
    stop: CancellationToken,
}
struct SimStage { endpoint: Arc<SimEndpointState>, stage: Arc<SimStageState>,
                  fabric: Arc<FabricState> }
enum SimProtocol { Sparta, Boundary }
enum Direction { Request, Response }
enum StreamFault { CutAt(usize), FlipAt { offset: usize, mask: u8 }, StallAt(usize) }
impl SimNode {
    fn join_stage(&self, run: RunId, stage: StageId, init: LocalProgress)
        -> Result<SimStage>;
    fn stage(&self, run: RunId, stage: StageId) -> Result<SimStage>;
    fn boundary_net(&self) -> SimBoundaryNet;
}
impl SimNetwork {
    fn set_stream_fault(&self, from: PeerId, to: PeerId, protocol: SimProtocol,
                        dir: Direction, fault: Option<StreamFault>);
}
```

* Preserve `SimNetwork::new(seed,run,stage,faults)` and `add_node[_with_budget]`
  as constructors of the default stage. Existing `SimNode` APIs delegate to
  that stage. Only SimNode owns endpoint shutdown. SimStage handles clone
  without closing siblings. Explicit `close_stage` cancels only its generation.
  One dispatcher and one shared_endpoint handle per endpoint. One live
  `SimOrg` combines the existing votes, ledger, directory, order counter
  and ban notifications. Derive virtual Unix time from a fixed test epoch
  plus the fabric's paused-clock elapsed time.
* Move table access, progress delivery and run_round to the selected stage.
  Route by the record's actual key and current generation. Use the same
  production due predicate, join capability, accept, paced execute, optional
  reader, replacement policy and lease transitions. Keep `run_round` as a
  low-level explicit attempt for fault tests. Add
  `SimStage::run_due(&self, sparta: &mut Sparta, codec: WireCodec,
  limits: RoundLimits, threshold: u64, interval: Duration, drain: bool)
  -> Result<Option<SimRoundResult>>` as an async schedule-driven attempt.
  Tests drive it on revision changes and virtual ticks. Never synthesize
  an Observer seek to make a test pass.
* Move the current single expiry worker to each stage. Arm its revision
  receiver before `next_expiry`, sleep until the absolute deadline, then
  call `handle(now, Event::Timer)` and wake on `table_changed`. Keep
  explicit heartbeat delivery. Do not auto-rebroadcast the silent peer.
  Recompute when a refresh moves the nearest expiry. Use weak ownership
  and cancel per stage. On ban invalidate pipes and wake **all** affected
  stages plus directory and boundary watchers. Retain replay fences.
* Reuse the sim dial path with a protocol enum and the same final
  post-latency checks and task registration fence. Dispatch to
  `SpartaDispatcher::accept_stream` or production `serve`. Extend
  `PipeState` with protocol and direction. Apply faults at absolute committed
  byte offsets, including prefixes. Cut and flip response data, not only
  current upload faults. Handle a fault crossing a partial write exactly
  once. Expose bytes in flight by direction for precisely timed cancellation.
  Use deterministic per-domain seeds and ordered endpoint/stage iteration.
* Extend anti-entropy with latest verified directory facts. Replay preserves
  original author and order through intermediate nodes. Keep simulated
  signatures at the authenticated-fact boundary. Real docs signatures and
  QUIC identities are tested on loopback. Track live routes, streams, tasks,
  jobs, images, artifacts, reader pins and tempfiles. Check stage invariants
  separately from endpoint and pool quiescence.

## 10. Implementation sequence by file

Each row is a reviewable change with its tests. Keep the runtime gates in
place until stage control, data flow and cleanup are ready together.

| Order | Files relative to this crate | Deliverable |
| --- | --- | --- |
| 1 | `src/core/server/descriptor.rs`, `src/models/spec.rs`, `src/models/pipeline.rs` | Extract plan inputs and verified identity. Reuse metadata, scope, split and layout APIs. Keep V2 and V3 goldens |
| 2 | `src/net/protocol/mod.rs`, `progress.rs`, `scheduling.rs` | Observer initializer and validation, receiver set, due predicate, overflow and role guards, stage-aware lease tests |
| 3 | `src/net/protocol/matchmaking.rs`, `all_reduce.rs`, `sentinel.rs`, `ledger.rs` | Capable admissions, ordinary priority, canonical roster and flow-bound headers, proof-role validation. Add tests for no receiver votes or credits. Preserve trainer gate and CRDT math |
| 4 | `src/tch/mod.rs`, `src/net/transport/budget.rs`, `streams.rs`, new `follow.rs` | Replacement and preimage API, split lanes and metrics, bounded handler admission, paced reducer, optional frozen result routes, typed peer errors |
| 5 | `src/net/transport/mod.rs`, `gossip.rs`, `io.rs`, `test_hooks.rs`, `src/net/mod.rs` | Session health and watches, cloned route selection, shared dials, generation commit fencing, tracked close and stage-qualified barriers |
| 6 | `src/core/server/owner.rs`, `runtime.rs`, new `observer.rs`, `src/core/averaging/state_averager_sparta.rs`, new `coordinator.rs`, `src/core/mod.rs`, `progress.rs` | Typed owners, S controls and coordinated attempts, drains and events. Keep `device.rs` and `optimization/optimizer_sparta_async_nstep.rs` training-only. Remove the two validation guards and local run guard |
| 7 | `src/cli/local.rs`, `output.rs`, `mod.rs`, `catalog.rs` | Full cohort and evidence verification, worker frames, per-stage traces, strict config and direct plan, train and observe dispatch. Leave fetch untouched |
| 8 | New `src/net/protocol/observer.rs`, `src/net/transport/org_doc.rs`, `mod.rs`, `io.rs` | Author-bound directory and order tests, bounded watch/ack and sync integration, protected blob collection, endpoint-level org capability |
| 9 | `src/tch/boundary.rs`, `src/models/checkpoint.rs`, new `src/core/server/snapshot.rs` | Per-stage manifests and validated stamps, raw byte-stream compatibility, frozen image cursor, atomic artifact catalog and canonical save |
| 10 | New `src/net/protocol/boundary.rs`, `src/net/transport/boundary.rs`, `mod.rs`, `src/net/relay.rs` | Pure control and length validation, ALPN, request proof, generic streaming, tracked I/O, bans, endpoint cleanup, correct wildcard handling |
| 11 | New `src/core/server/bootstrap.rs`, `owner.rs`, `observer.rs`, `runtime.rs`, `src/main.rs`, `Cargo.toml`, `Cargo.lock` | Startup selection, fenced install, interval scheduling, signals and shutdown. Enable Tokio signal feature and update lock only if resolution changes |
| 12 | `src/net/sim.rs`, `tests/simulation.rs`, `tests/matchmaking_and_all_reduce.rs` | Shared endpoint simulation and independent stage expiry, stage rounds, directory and download fault tests. Land simulator changes alongside the protocol they exercise |
| 13 | `src/models/mod.rs`, `toy.rs`, `tests/support/mod.rs`, `tests/elastic.rs`, `tests/training.rs`, `tests/transport_scale.rs` | Fast fixtures, live network, private worker faults, relay-only mode, restore and scale coverage |
| 14 | `src/lib.rs`, `README.md`, `arch/README.md`, ADRs 005/006, `TODO.md` | Document public types, CLI, trust and resource model. Mark implementation and P1.12/P1.15 coverage complete only after gates pass |

Declare new modules in the existing inline `core/mod.rs` tree and
`net/protocol/mod.rs`, `net/transport/mod.rs` and re-export public config,
progress, plan and safe boundary types. Keep `ByteBudget`, typed owner
commands, unchecked wire DTOs and installation constructors crate-private.
The crate denies missing rustdoc and broken intra-doc links.

## 11. Verification matrix

All tests below are acceptance criteria for the implementation. Use real
production transitions, channel and timer barriers, finite watchdogs and
negative assertions. No dependence on arbitrary wall-clock sleeps for
elections or receiver readiness.

### 11.1 Unit and pure protocol tests

| Area | Cases and assertions |
| --- | --- |
| Identity | Existing V2/V3 and mask goldens unchanged. Trainer and data-free Observer agree for balanced and equivalent explicit cuts, custom weights and Toy. Mutate corpus, base, metadata, cut, layout, seed, LR bits, cadence, limits and precision independently |
| Config | Replace the CLI expectation that networked S=2 fails. Test Create, Join, local, Solo, mutually exclusive cuts, strict role and trust pins, unsupported Observer training fields, invalid timeouts, ambiguous wildcard advertisement and relay-only scope |
| Schedule | Zero Observer tokens always. Reject fabricated step, positive announcement and header. No Observer-only or ghost-led rounds. Normal threshold plus one receiver, zero local work, backoff, lost seek, stale seek, jump, expiry, drain, cancelled lease, overflow and exact restoration |
| Matchmaking | Replace the blanket Observer rejection in `validate_every_binding`. Keep forbidden leader/reducer and mismatched mode tests. Challenge every plan binding, flow, positive bit, size, duplicate, optional overflow, legacy fallback and cohort identity. No capacity-dependent Observer assignment |
| Math | Distinguish Normal zero credit, Client and Observer. Quantized weighted means, all-zero NoOp, subnormal, signed zero, extreme stale reference, FP24 residual, missing chunk and stale output. Trainer delayed step preserved. Observer receives exact bits. Malformed frames rejected in all modes |
| Freeze | Compare a staged capture to a synchronous whole-model oracle. Apply twice to an uncopied position, cross a cursor and tensor boundary, inject rollback, rotate while two readers pin, interrupt export and simulate full disk. Check original and saved FP32 bytes and no leaked permits |
| Directory | Fixed postcard vectors, exact key and verified ticket, wrong author, oversized hint and blob, trailing bytes, future time, tie by content hash, reordered updates, tombstone, expiry and pin pressure. Permute merge inputs, repeat through relay peers and check commutativity, associativity and idempotence |
| Boundary | Golden request and response, proof, F, T and B lengths and hashes. Wrong run, seed, metadata, source, pipeline, layout, codec, stamp, owner, scope, count, frame order, index, count, offsets, extra bytes, bad tag/trailer and NaN. Recompute outer hashes on inner faults to exercise inner checks |
| Transaction | Distinct stamps such as rounds [7,4], versions [9,6], owner 14. Fail last stage validation, construction, copy or optimizer build after stage 0 succeeded. Assert unchanged tensors, versions, store identities, credit, optimizer and generation. Stage(k) builds exactly one module |
| Gates and ledger | Under Enforce a stale Observer creates zero strikes/votes and zero credits/attestations. A malicious positive trainer still trips existing tests. Same author on two stages supplies one quorum vote. Stage work deduplicates across reducers within each stage only |

### 11.2 Virtual time — `tests/simulation.rs`

Use current-thread `#[tokio::test(start_paused = true)]`, deterministic
seeds, `SIM_SEED` replay and a test-wide virtual timeout. Assert completion
and actual coverage, not merely eventual cancellation at the hard deadline.

| Proposed test | Setup and oracle |
| --- | --- |
| `dst_two_stages_one_dispatcher_contend` (P1.15) | Two peers each host 0 and 1 on one dispatcher. Use one SharedBudget for the stress run and repeat with one per process. Force the same endpoint to reduce both stages via capacities 100/0. Nonzero, distinct constants per stage. Use Raw FP32, at least one full 524,288-value chunk per stage, one short tail and equal round numbers. Observe both leases inflight and increased accumulator waits. Require full correct means and proofs on both before deadline, zero retirements, accumulator peak exactly 4 MiB, aggregate at most 32 MiB, jobs at most two |
| `dst_stage_cancel_during_admission` | Cancel one queued attempt, then the current reducer in a separate run. Assert only its lease rolls back, sibling progresses, route counts clean, next successor works, all shared counts zero after drain. Repeat with simultaneous sender/reducer roles, many chunks and slow credits |
| `dst_observer_follows_trainers_two_stages` | Three Normals with credits [1,1,2], values [1,1.25,1.5] and twice those on stage 1, lowest-ID Observer at −1000 with high bandwidth. Trigger via schedule threshold 4, then gossip seek. Expect exact means 1.3125 and 2.625, denominator 4, three bits, no Observer bit/upload/assignment/attestation/votes. Compare with no-Observer control. Repeat 20 selectors for 40-element tensors with no intervening training updates and renewed credit. Check full FP32 equality, then test FP24 residuals and simultaneous trainer steps separately |
| `dst_receiver_liveness_and_faults` | Observer-only idle through multiple intervals. Add one trainer, verify positive-only trigger. Lose first seek, drop optional reader before Ready and stall mid-response. Healthy trainers finish without waiting for it. Rejoin at higher floor, zero denominator, malicious proof, banned reducer and expired leader. Distinguish missed from applied selectors |
| `dst_boundary_full_and_stage` | Publish a real Toy S=2 artifact with unequal stamps, replicate through a partition and heal. Fetch Full then Stage(1) over matching simulated ALPN with small windows. Verify all tensors, independent stamps, next schedule, one selected store and untouched skipped stage |
| `dst_boundary_aborts_atomically` | Cut after the first stage and inside stage 1, flip manifest, body, trailer and length, inject clean premature FIN and trailing bytes, cancel during spool and before commit. Compare complete before/after hashes and metadata. No live mutation or retained files, readers, permits or tasks |
| `dst_boundary_bans_and_pressure` | Pre-ban blocks both directions. Ban during dial, after first block, while stalled and after validation before swap. Flood beyond two serves while two full-size stage rounds run. Assert bounded reject latency, no download job waiting on a trainer lane, V2 stage traffic completes, admitted reader survives unrelated close, clean retry and no new accusations |
| `dst_expiry_changes_due_and_leader_by_stage` (P1.12) | Retain `dst_membership_watch_observes_expiry`. Stagger per-stage refreshes at 0 and TTL/2, partition the trainer and stop ticks. Check no early wake, expire only stage 0 at TTL and stage 1 at 1.5 TTL. Verify revision without polling for discovery, vanished ID, floor, tokens, seek, leader and Observer eligibility. Refresh moves deadline, replay cannot revive, higher sequence recovers. Cover a local update racing the timer and timer cleanup |
| `dst_two_stage_seed_replay` | Compare same-seed traces in-process and in a fresh process including stage, group, proof bits, counters, snapshot ID, failure offsets and final hashes. Exclude diagnostics with real file names, thread timing or OS randomness |

After every case assert `StageControl::assert_clean()` for all stages,
monotonic `applied <= closed == highest_accepted` when idle, zero active
match/reducer/follower routes after grace, zero final bytes and workers,
closed timers and no dangling model or file permits.

### 11.3 Real Iroh and fast CI

* `src/models/toy.rs` currently compiles only under `cfg(test)`, invisible
  to integration tests. Use `cfg(any(test, feature="test-hooks"))` in
  `models/mod.rs`, keep unit-only imports gated, and use the existing
  `ToyCausalLm::create_fixture`. Share one tiny deterministic model directory
  and a 100+ row Toy-alphabet Parquet fixture written by `tests/support`.
  Gate optional Toy binary catalog selection behind test-hooks. Reopen
  existing fixture metadata in child processes without racing fixture
  creation or rewriting files. No Toy option in production builds.
* In `tests/elastic.rs`, run two trainers and one CPU Observer with S=2,
  on **three** transports. Start the Observer first as the invite seed
  using the exported plan. Use a startup barrier after both trainers see
  each other and receiver presence on each topic. Release one trainer step
  on both. Verify two distinct stage agreements, correct credit per stage,
  full Observer selected means and zero votes. Wait for an acknowledged
  post-apply artifact. Keep training alive via a test gate, fetch as a
  fourth late peer before it announces progress and compare every tensor
  and watermark with that frozen generation. Then release steps and
  check the late trainer's first successor and optimizer update. Force a
  second publication during a throttled fetch and require installation of
  the original pinned bytes. Repeat with withdrawal and require rollback. Shut down,
  reload Observer safetensors as S=1 and S=2 and compare bits.
* Repeat through an embedded relay on `127.0.0.1:0`, passing its actual
  URL to every joiner with `internet=false`. The existing test checks
  attachment and permits direct loopback. For a forced relay case use
  test-only `clear_ip_transports()` with the custom relay, and inspect
  `conn.paths().iter().any(|p| p.is_selected() && p.is_relay())` for
  SPARTA and boundary. Verify docs sync, new banned relay client denied,
  still-open application stream cancelled, relay port reusable after
  shutdown. Separately test wildcard plus concrete advertisement and
  bind or online failure cleanup. A loopback test cannot verify external
  DNS, proxy or VM reachability.
* Additional live cases cover simultaneous same-peer dials on both stages,
  stage 0 close/rejoin with a stale output while stage 1 finishes, address
  fallback, discovery retry exhaustion, auth mismatch, stalled download,
  two slow readers and a third rejected client, live docs ban and later
  directory reconciliation, cancelled first shutdown waiter and repeated
  shutdown. Use stage-qualified `test_hooks` at routing, grant, snapshot,
  apply, block, handoff and final commit. Require all sessions and services
  to stop and socket reuse to succeed.
* `tests/training.rs` runs Toy through `train --local 2` with S=2 and one
  primed step. Inject missing stage-1 evidence, mismatched layout or roster,
  repeated group bytes across stages, incomplete credit, startup stall and
  early exit. Check no ticket reaches worker output. Keep single-stage
  local, retirement, Solo, delayed correction and S=1 interoperability
  regressions. Run opt-in OLMicro 526-frame and device tests separately.
* Extend `tests/transport_scale.rs` with concurrently active topics, skewed
  capacities, max fanout and slow followers. Report per-stage waits, elapsed
  time, missed grants, aggregate peaks, RSS, disk bytes and cleanup. Include
  one honest load below capacity and an overloaded case with bounded failure.

Suggested gates from this directory after implementation, with LibTorch set
as in the [crate README](../README.md).

```sh
cargo fmt --all -- --check
cargo test --locked --offline --lib --bins --test matchmaking_and_all_reduce --test simulation --test training
cargo test --locked --offline --doc
cargo test --locked --offline --features test-hooks --test simulation -- --test-threads=1
cargo test --locked --offline --features test-hooks --test elastic --test training -- --test-threads=1
cargo test --locked --offline --release --test transport_scale -- --ignored --test-threads=1
cargo test --locked --offline --lib olmicro_526_frame_restore -- --ignored
```

The last two commands are capacity and asset gates. Fast CI must complete
the Toy network, local, relay, boundary and failure suites without downloaded
OLMicro weights. Ship only with preserved descriptor goldens, demonstrable
per-stage coverage and rollback, bounded scratch under simultaneous service,
and no orphan task, socket, file, owner or stage generation.
