# ADR 012 — Earned trust and operational resilience for SPARTA

**Accepted · Single canonical SPARTA protocol (updated in place; pre-release, no parallel legacy versions)**

This decision changes matchmaking and reduction in
[ADR 001](001-consensus-free-sparta.md), trust and voting in
[ADR 004](004-sentinel-and-org-ban-voting.md), following in
[ADR 007](007-multi-stage-observer.md), routing in
[ADR 008](008-partial-trainers.md), persistence in
[ADR 010](010-persistent-iroh-docs.md) and the evidence used by
[ADR 011](011-spike-guard-provenance-recovery.md). It preserves the numerical
codec of [ADR 002](002-wire-codec-and-precision.md) and partition v2. The code
links describe the baseline at `69ba1e4`. All `/3` behavior below is proposed.

## 1. Decision and limits

Use three separate decisions at each node.

1. **Who may serve?** A cached, operator-signed `AuthorityView` fixes the
   eligible identities and roles. A standing grant keeps existing stages
   running through signer outages. Validate a plan from that view and the
   signed agreement alone. No synchronized receipt replica, score exchange,
   voting round or call to the operator during matchmaking, reduction or model
   application.
2. **Whom should I use?** Score directly observed service locally. Limit the
   share of any reducer, bound new senders' combined numerical weight, offer
   supervised trials and reserve time for a second source. A local refusal
   can cost an exchange. It cannot change another node's authority.
3. **What may I apply?** Check signed results, source eligibility, contributor
   evidence and local health. Pick at most one result per global chunk.
   Missing work can become `NoOp`. A recovering worker needs complete verified
   coverage before it can replace a partition.

A bandwidth claim, a small public key and a count of mutually attesting
identities are poor evidence for any of these decisions. Even an authenticated
trainer can misreport tokens. A signature identifies a claim, SENTINEL tests
local plausibility and redundant execution supplies a comparison. None proves
GPU work, honest gradients, an unbiased mean or independence of operators.

Assume authenticated endpoints, exclusive signing keys, collision-resistant
hashes, trustworthy local storage and clocks as specified below. Production
also assumes a non-equivocating checkpoint signer with durable storage,
independently administered anchors and enough honest witnesses for the
chosen policy. Compromised roots, colluding qualified peers, denial of
service, selective omissions and identity replacement remain risks. Distinct
groups may finish the same selector with different means. SPARTA provides
neither consensus on a model nor guaranteed progress under partition.

### Deferred to ADR 013

The only persistent work summary here is a bounded `ReputationWindow` for
service eligibility. Local frozen training tokens remain scheduler state.
There is no lifetime total, payout, transferable balance, forfeiture,
`ServiceReceiptV1`, scarcity multiplier, rewards CLI or settlement namespace.

Future **ADR 013** must separately specify a `FinalizedWorkLedger` and
`RewardSettlement` before promising any of those products. It must define
the unit of work, deduplication across groups and retries, disputes, cumulative
authenticated checkpoints, a settlement frontier, vesting and transfers.
Stage work can count the same example on several stages. Unique driver
throughput is a separate measure. Billing would need authenticated requests,
unique necessary completions, independent beneficiaries, replay and
self-dealing checks, service caps and a common finalized scarcity census.
Directory freshness, pipeline timings, fallback calls and Observer service
confer no training credit. This decision creates no settlement records.

## 2. rust-libp2p, GossipSub v1.1, BitTorrent and Iroh

[GossipSub v1.1 peer scoring](https://github.com/libp2p/specs/blob/master/pubsub/gossipsub/gossipsub-v1.1.md#peer-scoring)
combines local observations, capped positive terms, decaying counters,
strong penalties for invalid deliveries and different thresholds for different
actions. [rust-libp2p's score thresholds](https://docs.rs/libp2p-gossipsub/0.49.2/libp2p_gossipsub/struct.PeerScoreThresholds.html)
govern pubsub behavior. A delivery in a gossip mesh does not imply a valid
SPARTA contribution. Adapt the scoring ideas to explicit Rust events in a
pure Sans-I/O module. Do not import mesh membership, message-delivery rates
or IP co-location as trainer credentials.

[BitTorrent BEP 3](https://www.bittorrent.org/beps/bep_0003.html) uses
bounded concurrent service, occasional optimistic unchoking and cancellation
of redundant requests near completion. Giving a reliable peer more future
work makes repeated cooperation useful. Capping that benefit, penalizing
bad service faster than good service accrues and rotating trials limit
entrenchment. Unlike a stored piece, a recomputed mean depends on its input
set. A backup needs its own signed obligation and an acceptance rule.

| Choice | Consequence for Agora |
|---|---|
| Move to a rust-libp2p swarm | A mesh and peer-scoring implementation would be available. We would need to migrate or bridge endpoint identities, relay and discovery behavior, authenticated streams, document authors, blob protection, restart and simulation. Mesh scores supply neither weighted reductions nor durable revocations. |
| Keep the [Iroh stack](../Cargo.toml) and implement the policy in Rust | `iroh` carries authenticated QUIC streams and ALPN, `iroh-gossip` distributes live progress, `iroh-docs` reconciles signed entries, `iroh-blobs` stores bounded content and `iroh-relay` provides relay connectivity. Existing route pins, byte leases and offline replay remain usable. We own calibration, persistence and verification of SPARTA scoring. |

Choose the second option. [Protocol modules](../src/net/protocol/mod.rs)
consume authenticated events, explicit clock readings and bounded bytes.
They emit decisions and effects. Tokio, Iroh, key custody, file I/O, timers
and tensor execution stay in adapters. Keep deterministic integer decisions
separate from floating-point diagnostics. Use an explicit dependency for
strict Ed25519 verification if the endpoint API cannot provide it. Never
rely on a transitive `ed25519-dalek` or implicit serialization of `Evidence`.

## 3. Identifiers, plan schema and identity ownership

### 3.1 Single canonical protocol (in-place upgrade)

Because Agora has not shipped, do **not** maintain parallel legacy versions
(`RunPlanV1`/`RunPlanV2`, `RunDescriptorV2`/`V3`/`V4`, dual `agora/sparta/2`
and `agora/sparta/3` wire flows, or legacy fallback codecs). Evolve the single
canonical [`RunDescriptor`](../src/core/server/descriptor.rs), `RunPlan`
(strict JSON decoder: 1 MiB maximum, reject unknown fields), and
`crate::net::SPARTA_ALPN` **in place**, updating existing test fixtures directly
as each wave lands. Recompute the run digest on every participant.

For protocol domains `H(tag, bytes) = BLAKE3-256(ASCII(tag) || 00 || bytes)`. Use
the SIMD-capable [blake3 dependency](../Cargo.toml) for canonical tensors too.
Preserve `initial_weights_sha256` and use Iroh's native blob hash for content
addressing. Unless a layout says otherwise, use unsigned little-endian
fixed-width integers, raw fixed arrays, one-byte enum tags, `0/1` presence tags
for options, and a `u32` count before each list or variable byte string.
Concatenate fields in stated order. Sort maps by raw key bytes, reject
duplicates, unknown tags, nonminimal forms, trailing data, overflow and
excessive counts before allocating. No native struct layout, JSON text, floats
or map iteration order in signed encodings. Encode any required floating
configuration as validated finite IEEE bits. Ed25519 signs the indicated bytes
directly. Verify strictly against the specified 32-byte public key. Signatures
are 64 bytes.

```
layouts = stage_count:u16 || concat(i:u16 || layout[i][32] for i in 0..stage_count)
org     = *derive_namespace_secret(invite.key).id().as_bytes()
alpn    = le32(14) || ASCII("agora/sparta/3")
run_id  = H("agora-run-v4", inputs_digest || model_digest || pipeline_digest ||
            layouts || org || incarnation || alpn || policy_digest)
```

Use the [existing namespace derivation](../src/net/transport/org_store.rs)
including the exact `blake3::derive_key("agora-v4 org-doc-namespace", invite_key)`
and the public namespace ID, never the secret, invite string or its hash.
Export this 32-byte ID in the trusted `RunPlan`. A participant with an invite
must recompute and compare. Use a fresh invite and independent 32-byte
incarnation nonce per run. Require `1..=16` stages, ascending contiguous
zero-based indices, exactly `2+34*stage_count` bytes, no second length.
Always recompute `pipeline.stage_layouts(inputs.partition_seed)` (including for
single-stage runs). The first three digests are the 32-byte results of
`digest_from_inputs`, `ModelMetadata::digest` and `Pipeline::digest`.
`RunPlan` carries the run inputs, split, digests, limits, `run_id`, `org`,
`incarnation` and policy directly in one canonical schema. Use lower-case hex
for all 32-byte values in plan JSON.

Canonical `run_id` framing fixture with opaque digest inputs. Take invite key
bytes `00,01,...,1f`. Use 32 repetitions of hex `01,02,03` for the first
three digests, `04,05` for the two layout digests in order and `06,07`
for incarnation and policy digest. The layout block occupies 70 bytes.

```text
org     98f472949f53de5c30f3cff186ffe3c13b6f5c598e79dfdb1c4b858088d2305e
run_id  9f0b4bb46233e063e1a7dc55dec60b2f8bceefd731d8e4781357d478cfe45d08
```

`policy_digest = H("policy3", canonical_policy)`. For policy 1 encode

```text
version:u8=1, mode:u8 (production 0, Small 1, experimental 2),
operator_key[32], genesis_unix_ms:u64, score_period_ms:u64=3600000,
clock_error_ms:u32=2000, stage_count:u16,
for each stage in order: stage:u16, counted sorted seed/cohort keys,
chunk_elems:u32, max_members:u16, sender_ms:u64, round_ms:u64,
sentinel_mode:u8 (Off 0, Monitor 1, Enforce 2), ema_alpha:f32bits,
window_size:u16, min_warmup:u16, iqr_k:f32bits, min_rel_l2_floor:f32bits,
min_abs_delta_floor:f32bits, hard_rel_l2:f32bits, hard_cosine_dist:f32bits,
hard_max_delta:f32bits, strikes_to_accuse:u32, ban_quorum:u16,
quarantine_quorum:u8
```

Small appends its counted pair of sorted pins after each seed list.
Require one or both pins in the seed list. Bind the experimental cohort
as its seed list. Validate the [SENTINEL fields](../src/net/protocol/sentinel.rs)
and standard `RoundLimits::new` (`1,000..=86,400,000` ms). Policy encoding fixes
the remaining constants and algorithms in §§4–13. Local budgets, observations,
opt-ins and changing views stay outside the digest.
Bind `run_id` into progress topics, contacts, pipeline, boundary, bootstrap
and checkpoint checks. Pipeline and boundary retain their own ALPNs.
An incompatible plan, ALPN mismatch, or policy change closes the attempt before
admission. Remove the old unverified join fallback in
[streams.rs](../src/net/transport/streams.rs) rather than carrying parallel
flows. Do not import old unverified receipt, accusation, quarantine or directory
state as authority. Provision any initial exclusions explicitly at genesis.

### 3.2 Stable trainers and crash fencing

Provision a persistent private identity directory for **each** `/3` trainer,
including each Partial. Bind endpoint, document author and result signer to
the same stable public key. Bind the directory to the organization, allowed
run, policy and writer generation. Require private permissions, exclusive
process lock, one host or a fenced single-writer signing service and durable
monotonic storage. A file lock cannot fence a copied key on another host.
Reject ambiguous ownership, state rollback, missing keys and duplicate live
incarnations. Never create a fresh trainer key implicitly on restart.

Put this directory, including the journal, on durable storage that
survives GPU replacement. A mounted persistent directory suffices. The
exclusive lock, writer generation and rollback fence cover the keys and
their floors together. Never restore a key from an older backup alone.
A missing or ambiguous journal disables **that signer**. Fence the old
host, restore a provably current copy or retire the identity and explicitly
admit a fresh key with zero history. An anchor replacement requires a new
policy/run. Loss of a journal is no evidence of fraud.

At startup advance and sync the writer generation, invalidate old handles,
restore the signed tip, proof union, outbox, publication slots, gossip and
per-stage selector watermarks. Mark every interrupted selector closed.
Advertise a fresh transport incarnation. Fence each request by writer and stage
generation. A coordinator may seal at most one plan per selector. For every
accepted role durably **reserve the entire selector** `(run,stage,round,A)` and
its signed agreement before releasing any input, result or attestation for it.
Combine a leader reservation with its seal and sync before sending it. Retain
the highest agreement per stage for recovery even after closing its data
routes. One crash-safe append and sync per accepted selector suffices for data
signing. Group queue maintenance and durable safety events are separate.

Within this process use a single-assignment cell for the sender root,
each `(A,role,k)` result and each witness obligation. Publish immutable
bytes only after installing the cell. Retries join it, replay identical
bytes or refuse. Keep a closed bit if the bytes are gone. Never reconstruct
a result for a retry. On process loss **refuse every re-signature** at or
below the synced floor, even if nothing reached the wire. This avoids
per-chunk fsync and also fences interrupted elections. Compact after all
routes close. Operator signatures have their own exclusive sequence journal.

### 3.3 Clustered restart

[Transport watermarks](../src/net/transport/mod.rs) survive subscription
replacement in memory. [SoloKnownGoodHistory](../src/core/server/healing.rs)
serves Solo. Neither is a clustered owner checkpoint. Initial weights are
permitted only at a genuine genesis start. On clustered restart after
ownership, including uncertain scatter, withdraw service, invalidate parked
outputs and enter ADR 011 Tier 3 before serving, training or saving. Persist
a started marker before first ownership. Treat missing lineage as uncertain.
Discard and report abandoned trajectory credit, clear pending lease state
and preserve lifetime recovery limits and exclusions across restarts.

First request a pinned or policy-authorized non-regressing Observer
boundary image. Otherwise use private receive-only scratch for **all**
owned stages under §13.3. Use the durable accepted floor as a conservative
minimum on restart. Keep `closed_round >= accepted_floor` during pulls.
Never install a floor as proof of weights, replay a pending correction or
resume a 1/20 update on the initial checkpoint. Atomically install verified
weights and actual per-stage applied rounds, take the maximum of all fences
for subsequent seeks, reset AdamW, credit and warmup as in ADR 011 and
publish under a new healthy generation. No image or exhausted recovery
budget leaves the worker withdrawn. A lost cluster with no live source
needs an explicit fresh run.

## 4. Authority and time

### 4.1 Long-lived grants and an independent score clock

A single pinned, non-equivocating operator certifies admissions and closed
history **off path**. It can delay promotions and publication of new policy
decisions. No exchange needs its presence, a live quorum certificate or
a replicated receipt scan. Distinguish three numbers.

| Counter | Advance | Effect |
|---|---|---|
| Stage selector | [StageSchedule](../src/net/protocol/scheduling.rs) on that stage | Partition choice and replay fence only |
| Score epoch `e` | Trusted UTC hours since genesis, closed by signed checkpoint | One participation bucket per stage, including empty ones |
| View sequence `v` | Genesis, a change of effective rights or scheduled renewal | Stable roster, role and assignment input |

Use checked arithmetic and a monotonic timer anchored to trusted time
(error ≤2 s), persist a high-water mark and revalidate after suspend.
Rollback, unknown time, overflow, a corrupt checkpoint or a detected fork
fails closed. Remote progress, inferred round completion, cancellations,
late votes, document timestamps and peer clocks cannot advance authority.

The operator signs `V = H("view3", AuthorityView body)`. Encode

```text
version:u8=1, org, run_id, policy_digest, v:u64, parent_V,
valid_from_ms:u64, valid_until_ms:u64, stage_table_root,
admission_root, exclusion_root, continuity_root, trial_key[32]
```

Use 32-byte roots over canonical counted lists, ordered by stage then
key (or key alone for run-wide lists), under `stages3`, `admissions3`,
`exclusions3` and `continuity3`. The stage table specifies keys, modes,
baseline and seed flags, tiers, restrictions and established latch. Include
trial order and pass eligibility. The admission table tracks assigned
author/stage slots including retirements. The exclusion list is cumulative.
The continuity table is the standing subset below. Genesis has
sequence zero and zero parent. New views increment by one. Never recycle
a retired slot. Allow ≤256 active Normals per stage. A Full key qualifies
independently on each hosted stage. No transfer of tests or points.
Admit at most 256 distinct fact-producing keys per stage **across all
views of one score hour**. Queue further admissions for the next hour.
Revocations always proceed. This keeps the §11 quotas valid under churn.

**Fresh service.** Each view has a 7-day interval `[from,until)`. Renew by day
5, providing 48 h of planned overlap. Issue a successor on admission,
promotion, loss of rights or revocation without waiting for renewal. A fresh
start requires `now-2000 >= from` and `now+2000+round_ms < until`. With the
longest supported round the overlap has `172800000-86400000-4000 = 86396000` ms
of slack. There is no hourly test. Verify on receipt and pin the newest
mutually available eligible view at seek. Advertise digest and sequence in
compatible seeks. A peer may use a cached common predecessor during overlap
only for still permitted roles. Check **all** participating privileges under
the latest installed restrictions, including downgrades, before use. New powers
require the new digest. Recheck the start guard at acceptance using the
remaining time to the original deadline D, never another full window. Keep
accepted plans on their pinned view through D, subject to vetoes, loss of
required privileges and owner fences. A harmless refresh never cancels an
apply.

**Standing service.** Finite windows cannot by themselves tolerate an
indefinite outage. At genesis and every install also certify a non-expiring
continuity roster for this run. It contains the established, admitted policy
seeds (with the Small recovery exception below) or experimental cohort, their
permitted followers and all current Normal admissions as senders. Only those
fixed baselines lead or reduce in this profile. Treat even earned non-seeds as
newcomers here. Bind `profile=1` and the chosen certified `V` in every
agreement. Use the same caps, minimum live baselines, gates, signatures and
negative fences. No new admissions, trials, reputation, votes or new privileges
from standing service. A verified proof always takes effect. Do not require a
learner, renewal or time gap before switching. When no common fresh grant fits,
try the shared standing grant immediately. Advertise the current and previous
signed views plus the immutable genesis standing grant. Prefer highest common
sequence, fresh first, among the eligible baseline seekers. Ignore incompatible
unsolicited hints. Bind one profile and digest per attempt. For standing
fallback require all roles on the ancestor to remain permitted locally. Retain
genesis as a common floor for surviving original members. An unavailable
learner must not block them. Never convert a revoked, expired earned or unknown
identity into an anchor.

Thus an offline signer alone cannot stop an established stage with its
configured live seed minimum and common grant, even after day 7. Training
and a subsequent fresh renewal need no replay of expired intervals.
Simultaneous loss of those seeds, a partition hiding newer revocations,
unavailable data or a bad clock remains a risk. Standing operation accepts
delayed discovery of administrative exclusions in return for availability.
A brand-new join needs a trusted current checkpoint. Existing members
retain their local floor even when disconnected.

### 4.2 Final, provisional and immediate effects

Let `T_e = genesis_ms + e*3600000`. Bind observations to the score hour
of completion, corroborated by the signers' trusted clocks, independently
of the selector or view start. A round may span hours. Boundary uncertainty
can cost a sample, never a round. Sign facts only for the hour containing
the whole uncertainty interval at observation. Accept delivery through
`T_(e+1)+300000` (exclusive on the operator clock). Freeze the complete
validated records present at that cut, close in increasing order and drop
late ordinary evidence. No inclusion guarantee. Retain at most current and
previous open hours. Defer facts from unknown views, reject future buckets
and bound pending fetches under §11. Recheck still-current voting and
witness eligibility at the cut against the pre-transition table. Lost
eligibility in the same transition takes effect prospectively.

The operator signs each checkpoint digest `C_i=H("checkpoint3", version:u8=1 ||
org || run_id || policy_digest || i:u64 || parent_C || V || closed_hours:u64 ||
input_root || state_root)`. Index zero has zero parent, genesis `V` and zero
closed hours. Increment `i` on each cut and event transition. Keep `V`
unchanged when only score state changes. `input_root` commits to the ordered
§11 projection under `inputs3`. `state_root` commits to the complete §11
manifest under `state3`. Persist before publication. Missed unsealed cuts with
no durable frozen set close empty, never by backdating a newly arrived fact.
Encode consecutive empty cuts as a signed count and apply exactly the same
decay, pass clearing and expiry as individual closures. After 16 empty ages the
score state is zero. The returning signer closes gaps before certifying new
rights. Missed cuts never silently cancel cached service grants. No peer can
fast-forward this sequence by advertising a larger number.

| State | Inputs and effects |
|---|---|
| Final | Install a verified checkpoint atomically. Preserve historical eligibility, decisions, applied models and credit outcomes. |
| Provisional | Local previews of complete open facts may change. They neither confer authority nor trigger irreversible ban enforcement. |
| Immediate local veto | A verified conflict fences the signer immediately under §8. Service refusals in §5 are local. Neither rewrites closed history. |

At closure validate against the **named** signed governing view, including
the agreement's exact roles, and the above current restrictions. Project
by §11, decide votes under §10, update scores under §9, then union proofs,
vote exclusions and retirements before deriving the next roles. A proof
in hour 7 against a voter in hour 5 cannot undo a closed ban. Proofs have
no delivery cutoff. A verified exclusion takes precedence over pending work.

Persist the admission table, latches, stage tables, 16 score buckets,
participation and trial floors, pass state, trial order, signed view,
vote decisions, current qualified support, retirements and permanent
proof union. This suffices for the next transition. No reconstruction
from disappearing document versions. Verify parents on successive heads,
retain pinned plans plus genesis, previous and current grants, keep at
most one staged successor and halt on conflicting certified
histories. For gaps install a later **self-contained**, pinned-key signed
snapshot under §11 with both sequence floors monotone, all prior immutable
registry assignments and exclusions preserved, same genesis and no
sequence rollback. In particular reject a certified future cut before
its earliest possible cut time. Never activate a future grant early.
This trusts the non-forking signer for skipped history. A partition can
hide a fork. Never install a bare pointer or replace a good head while a
download is partial. Return retryable `ViewUnavailable` before freezing
tokens if neither permitted profile matches.

### 4.3 Bootstrap and degraded operation

A verified genesis sets `established` once. A stage is Ready with the
required eligible live capacity and Degraded otherwise. Never clear that
latch on decay, directory loss, restart or missing quorum. Recovery of live
capacity restores service. A role count always counts distinct keys.

| Mode | Genesis | Group admission |
|---|---|---|
| Anchored production | At least three independently administered Normal anchors per stage. Reject fewer. | At least **two** eligible Trusted Normals including the primary. Earned Trusted peers may substitute under fresh grants. Two survivors of three can train, witness and serve a healing Observer. |
| Small trusted group | Exactly two explicit pins, both seeds by default. No organization votes. | Both Normals normally. **One** surviving pinned Normal with the other pin in receive-only healing mode is sufficient. No trials, attestations, promotion, new trust or backup for that singleton. |
| Unanchored experimental | Zero anchors. Freeze a provisional cohort of 2–256 Normals, with no prior tests. | Two live provisional baselines. Extra admissions start as newcomers. No production authority, organization votes or trust export. |

For a two-member **earning** experiment Small may instead designate one
seed and one learner explicitly at genesis (encode the one seed in §3 and
bind both pins in the genesis table). The seed supervises the other.
Both are pinned recovery sources by express opt-in. A surviving learner
can supply **only** its own positive snapshot to the other pin in an
isolated healing exchange. It gains no general baseline rights or points.
In ordinary Small require both and at least one qualified seed. In
singleton recovery the surviving pin is the sole eligible leader and
reducer. It must never form an ordinary group under this exception. Never
allow a one-seed production plan. An experimental cohort can collude.
Changing modes requires a new run. With insufficient capacity return `NoReducers` or
`SoloSkip` without freezing credit. Local training may continue.

## 5. Local service scoring and routing

For each `(run, stage, peer, service)` keep independent state for elections,
uploads, reductions, pipeline edges and Observer service. Reference time
is injected monotonic time. Start `good=bad=strikes=0`. Advance at every
whole 60 s tick since initialization, carrying the remainder. For each
tick set `good=floor(7*good/8)`, `bad=floor(3*bad/4)` and subtract one
strike down to zero. Apply elapsed ticks before events, stopping when all
values reach zero. Reconnect never resets a live entry.

Coalesce by accepted exchange or pinned service attempt and peer. Record
one outcome at most, with the largest failure taking precedence. Block
further unsafe traffic immediately on observation. Do not multiply points
by chunks or bytes.

| Direct observation | Local update |
|---|---|
| Completed useful, timely, validated work | `good=min(32,good+2)`, reduce strikes by one to a minimum of zero |
| Attributable disconnect or missed service deadline | Add 2 to `bad` up to a **transient ceiling of 4**, leaving larger values unchanged |
| Direct enforced SENTINEL rejection | Add 12 to `bad` |
| Locally recomputed §9 numerical divergence on identical authenticated inputs | Add 24 to `bad` for reductions and clear `good` |
| Wrong binding, invalid signature or malformed payload on this authenticated stream | Add 64 to `bad` and clear `good` |
| Local pressure, cancellation, downstream failure, unavailable view, incomparable or inconclusive audit | No change |

Cap `bad` at 128. Each failure increments strikes up to 6 and starts a
refusal of `min(60,2^strikes)` seconds once per incident. A fresh transient
costs 2 s, a second consecutive one 4 s. Even a burst of transient events
alone cannot cross the score choke threshold. Use `L=good-bad`. Graylist
at `L<=-32`, choke at `-32<L<-4` or during cooldown, accept otherwise.
Graylist refuses the affected service. After cooldown offer one choked,
non-graylisted candidate every eighth **discretionary** choice, least
recently tried then lowest key. Never bypass a role, ban, health or capacity
check. Do not penalize both a relay and an alleged origin for one report.

| Service | Decision and permitted probe |
|---|---|
| Election | Measure join/offer reliability. Never filter or re-rank the common election by score. A hard safety refusal ends this attempt under §6. No probe. |
| Uploads | Reducer observes actual sender service. A leader may defer a choked upload candidate at roster admission, or use a probe seat. Preserve required baseline and healing seats. |
| Reductions | Recipient measures assigned result service. A leader can prefer healthy voluntary admissions before sealing. A mandatory unsafe assignment permits withdrawal. No probing or reassignment of a signed range. |
| Pipeline and Observer service | Probe only an otherwise eligible discretionary alternative within its class. Never replace an operator pin. |

After acceptance, honor all assigned grants, uploads, backup duties and
waiters irrespective of a soft score change. Invalid inputs and local
safety vetoes still fail. Trial supervision has its own queue. Bound scores
to 4,096 entries per stage. Evict inactive zero entries then oldest inactive
by time and key. Decline new probes if all pinned. Scores may restart neutral.
Keep permanent exclusions outside this cache.

Extend
[PipelineDirectory::route_candidates](../src/net/protocol/pipeline_directory.rs)
after the current freshness, matching run, scope, service capacity, self,
exclusion, cooldown and attempted-edge filters. Keep Partial before explicit
Full fallback, then fewer active calls, then descending `route_rank_hash` and
ascending peer bytes. Scores gate eligibility only. A probe replaces a choice
within its class. Preserve failed-route rotation, at most two distinct Partials
and one Full per boundary, pre-admission alternatives only, route pins, service
epochs, owner capacity, uncertain-admission abort and ADR 008's no-hedging
rule. No automatic switch of an operator-pinned Observer. A sparse directory
can inform a local routing hint only.

## 6. Matchmaking, allocation and coordinates

### 6.1 Election and validation

Keep the [stage scheduler](../src/net/protocol/scheduling.rs) for training
triggers and local credit. It has no authority over trust time. Use exactly
one ascending election key for eligible, compatible, live **baseline** Normal
seekers (including self) for the requested selector and profile.

```text
rank(p) = (H("leader3", run_id || V || stage:u16 || round:u64 || p), p)
```

Use it for [pick_leader, cohort hints, redirects, local step-down and
window sealing](../src/net/transport/streams.rs) and in simulation. Recheck
candidate eligibility on every path. Observers follow an actual seek.
A redirect must strictly improve the **same** rank, match the
selector and profile and reference an eligible, live, unvisited target.
A transient local choke on L cannot make A elect M while M redirects to L.
On step-down drain waiters. Remember redirected-from, failed and refused
keys for this attempt, including self and cohort hints. A repeated,
worse or locally unsafe redirect ends the window. Never bounce it back.
Use at most three windows under the existing absolute election deadline,
then retry fresh membership with 250 ms exponential backoff capped at 5 s,
even without a completed round. Soft scores cannot invalidate a plan.
Neither a common live set nor success against censorship is guaranteed.

`Join3` signs `H("join3", common || peer || mode || writer_generation:u64 ||
join_nonce[16] || flags:u8)`. Use flags bit 0 for trial readiness, 1
for standby capacity and 2 for authenticated healing, all other bits zero.
`common` encodes flow tag 3, org, run, `v:u64`, `V`, profile (fresh 0,
standing 1), stage `u16`, selector `u64`, layout fingerprint, codec,
partition element count `u64` and negotiated `RoundLimits` in
[field order](../src/net/protocol/matchmaking.rs). Use Normal 0, Client 1,
Observer 2 and codec tags Raw 0, ExpSplitZstd 1 followed by precision as
in §8. Check endpoint equality, role and the live join. Freeze no weight.

`Formed3` contains common, random 16-byte `GroupId`, leader key, counted
peer-sorted signed join suffixes, counted primary ranges in order, a 32-byte
leader trial deferral bitmap (§9.2), counted diagnostic assignments and Endgame
policy version 1. Sign `A = H("agreement3", Formed3 body)` with the leader key.
Each range is the reducer key and two `u32` slot bounds. Each diagnostic is the
global index `u32`, auditor key and kind (trial 0, redundant 1) in assignment
order. Reconstruct signed joins with common. Derive assignments without a cycle
through `A`. All openings bind round key, `V`, `A`, authenticated sender,
recipient and role. Replies, statements, receipts and votes bind the same
context where applicable.

Before issuing an offer or freezing tokens, `GroupInfo::validate_for_flow` must
verify the chosen grant, signatures, requested leader, exact local nonce and
mode, compatibility, sorted unique roster of 2–256 (at most four Observers),
live-mode minima, all role permissions, budgets, exact coverage, permutation
and derived assignments below. Enforce the 65,536-byte control limit, including
all signatures. With 256 suffixes of 122 bytes, 256 ranges of 40 bytes and
eight diagnostics of 37 bytes, the three lists use 41,780 bytes including
counts. Reserve a healing seat for a seeking admitted recovering trainer before
filling discretionary seats. Keep the four-Observer and total roster caps.
Reject excess before allocating. The leader reserves its routes before exposing
the plan. Others reserve after validation and before accept. Bound and release
provisional reservations on refusal, timeout or cancellation.

A leader can omit peers. Validators cannot prove that a missing lower-ranked
peer was available. Never reconstruct a live census, local EWMA, service
score or open receipt subset. Treat local refusals and verified fraud vetoes
as withdrawal, distinct from invalid structure. A veto before acceptance
costs no tokens. After acceptance use §13. Remaining peers can see absent
senders and incomplete results.

### 6.2 A single integer allocation

Let `n = ceil(partition_elems / chunk_elems)` with positive dimensions,
`chunk_elems <= 524288` and `1 <= n <= 65536` in this profile. Validate
the count against local metadata and memory limits. Use checked `u128`
intermediates, checked conversions and nonzero divisors throughout.
Order **all** baseline-eligible roster Normals by `rank`. For their count
`R`, reject zero. Give reducer `i` (zero-based) exactly

```text
q = n div R
r = n mod R
count(i) = q + [i < r]
```

Take consecutive half-open slot ranges by prefix sum. Omit empty ranges.
This equal allocation gives `R*q+r=n` and a maximum primary share of
`ceil(n/R)/n < 1/R + 1/n`. For `R=1` it is 100%. With two reducers and
three chunks it is 2/3. For `n<R` only the first `n` get one chunk each.
All bandwidth values, including an all-zero median, have no effect.
Reliability informs local participation and service choice. Earned
eligibility controls membership in `R`. This cap measures primary chunk
count only. Audits and backup assignments have separate limits in §12.

Define `seed = H("plan3", common || group_id || leader || ordered join
suffix list)`. Shuffle the identity array of `n` global indices using
BLAKE3 XOF over `ASCII("perm3") || 00 || seed`. For `i=n-1` down to 1
read successive little-endian `u64` words until `x < floor(2^64/(i+1))*(i+1)`,
then swap entries `i` and `x mod (i+1)`. Compute the threshold in `u128`.
Reject a plan after `8*n+64` words. Verify bijection and build the inverse.
This is public load spreading. A leader choosing the group ID can bias it.

### 6.3 Two distinct types

Use non-interchangeable `SlotIndex(u32)` and `GlobalChunkIndex(u32)`.
Only assignment ranges and scheduling cursors use slots. For slot `s`,

```text
k = pi[s]                                      // GlobalChunkIndex
lo = k * chunk_elems
hi = min(lo + chunk_elems, partition_elems)
element_range(k) = [lo,hi)
```

Map the original ADR 001 selected tensor partition through this range.
Use checked arithmetic even for the final short chunk. Store the inverse
for assignment checks. Replace `chunks_for_reducer` with a slot iterator
yielding global indices. `SenderState` advances its slot cursor, checks
`Ready(k)` and the explicit global frame index, then maps the next slot.
Never increment the last global index to infer the next grant.

Use global indices for contributions, result/backup openings, frames,
bitmap-associated evidence, input transcripts, commitments, receipt leaves,
SENTINEL samples, follower lookups, selection, statistics and application.
[FollowRoute](../src/net/transport/follow.rs) uses a global map or checked
`inverse[k]-slot_start` after membership validation. Keep thresholds fixed for
the exchange. For `pi=[2,0,3,1]`, slots `0..2` send chunks 2 then 0. The short
tail is chunk 3 at slot 2. Apply in order `[0,1,2,3]` with explicit missing
entries.

## 7. Bound numerical influence before accumulation

### 7.1 Statement and admission

Keep the full scheduler balance `frozen:u64` in the single `RoundLease`. For a
Normal, declare `d=min(frozen,W)` where `W=min(batch * context * sync_every,
2^32-1)` in token units. Use checked wide multiplication or early saturation at
the cap. A Client or Observer must declare zero. Reject any larger declaration,
inconsistent per-stream weight or positive non-Normal before decoding tensor
bodies. No inference of genuine work from a declaration. The frozen balance and
the actual numerical coefficient are separate values.

After the selector fence, each positive Normal builds one
`SnapshotMerkleRoot` over its frozen, quantized partition in **global**
chunk order. Let `h=ceil(log2 n)` (zero at one), `N=2^h`. Use §8's
canonical scalar bytes and exactly these domains.

```text
payload_hash[k] = H("values3", scalar_bytes[k])
leaf[k] = H("leaf3", k:u32 || elements:u32 || payload_hash[k])   for k < n
leaf[k] = H("pad3", k:u32)                                      for n <= k < N
parent  = H("node3", left[32] || right[32])
signed_digest = H("snapshot3", A || peer || d:u64 || n:u32 || root[32])
```

Pair adjacent nodes left to right until one remains. Ed25519-sign
`signed_digest` **once** per positive sender and accepted agreement.
`ReduceOpen3` carries that same declaration, root and signature for all
roles. `A` binds the complete plan. With `d=0` send only the authenticated
opening with no root or body. Local inputs take the identical positive path.
Each contribution carries `k:u32`, the bounded codec frame and exactly
`h` sibling hashes (≤512 bytes) from leaf up, with the running node on
the right iff bit `j` of `k` is set at height `j`. Verify index, shape,
precision, signature, hash and full branch before admission. Reject padding
indices and extra levels. Cache the first validated declaration and root
per `(A,peer)`. Reject conflicts, never replace a pinned root. An invalid
relay cannot speak for a sender. A zero declaration is no positive claim.

### 7.2 Concurrent collection, deterministic reduction

Define baselines by §4 for the pinned profile. The sole Small healing
source is a baseline for that fixed recovery pair alone. Every other
nonbaseline Normal, including a supervised learner, is a newcomer. Run
this algorithm on Primary, Audit, Backup and local paths.

1. Reserve the bounded spool in §12. Send grants and poll openings,
   baseline **and** newcomer reads concurrently as in
   [reducer_paced](../src/net/transport/streams.rs). Start one absolute
   collection timer for this chunk at grant eligibility. Openings, grants,
   body reads and screening share `min(start+sender_ms,phase_end)`.
   Grant ready streams as they appear. Never run a separate full open
   timeout or a second newcomer wait. Retire stalled peers concurrently
   at that boundary and close early when complete. One dead or 255 dead
   senders cost at most **one** sender window for this collection.
   Carry retirement across the rest of this paced stream. Drain replies
   independently under deadlines so the next grant has no roster-order
   network dependency.
2. Fairly multiplex bounded blocks into independent private extents. Check
   lengths before reserving, process completed bodies as they arrive with
   bounded decode/branch/SENTINEL workers and write validated canonical
   bytes by roster index. Keep no full decode lease on a slow socket.
   Do not hold `Lane::Accumulator` during any network, grant or screening
   wait. Retire late or invalid inputs. Local overload is never remote
   misconduct. The wait bound assumes adequate CPU and link capacity.
3. Seal the screened positive set. Let `B=1024`, `F=sum(B*d)` over its
   baselines and `m_pos` be the number of **distinct accepted positive
   newcomers for this k**. Absent, duplicate, zero, late, refused and rejected
   inputs cannot dilute another sender. If `F=0`, add nothing. With complete,
   valid responses use a Primary/Audit `ZeroDenominator` even if some uncapped
   proposals were positive. With missing or rejected responses and no baseline
   weight, report Missing. Insufficient Backup coverage expires. For `F>0` skip
   the newcomer pass for `m_pos=0` or set `c=floor(F/(3*m_pos))`.
4. Acquire the accumulator only for replay. Initialize the newcomer sum
   `U=0`. From positive zero add
   baselines by ascending roster index with `w=B*d`, then newcomers by
   ascending index with `w=min(B*d,c)`. Check every binding, content hash,
   `0<w<=B*W` and, for a newcomer, `U+w<=floor(F/3)` **before**
   `Accumulator::add`. After each newcomer add, set `U=U+w`. Use checked
   `u64` coefficients and a `u128` total.
   No privileged self initialization. Use §9.2 arithmetic. Release before
   encoding or broadcast. Post-freeze corruption, veto or loss invalidates
   the obligation. Never subtract a contributor while retaining its cap.

For `F>0`, `U<=m_pos*floor(F/(3*m_pos))<=F/3` when newcomers participate,
and `U=0` otherwise. Thus `U/(F+U)<=1/4`. With at least one baseline,
`F>=1024`, `m_pos<=255`, hence `c>=1` whenever used. Even a one-token
admitted newcomer has positive weight. The total is strictly below
`256*1024*2^32=2^50`, exact in binary64. These are coefficient bounds.
They cannot certify work or bound displacement by arbitrary tensors.

**Adaptive isolation.** Split [SentinelGate](../src/net/protocol/sentinel.rs)
classification from history insertion. Freeze thresholds at `begin_round`.
Screen **every** positive proposal against the same hard and adaptive
limits for its direction and reference bucket, respecting Off/Monitor/
Enforce. Stage only clean accepted **remote baseline** contribution
samples on ordinary reductions. For the mean monitor use only clean
selected results from baseline reducers with baseline-only positive
transcripts. Never feed a mixed mean back as a baseline observation.
Deduplicate by `(direction,k,peer)`. Retain the last window in sorted
global-index/peer order per bucket, fold at the next round only after
successful local settlement. Exclude shadows, retries, zero weights,
Observers and canceled work. With no eligible samples keep history,
Q3/IQR and EMA unchanged, including warmup. Keep direct fault strikes
separate. Baselines themselves can still drift or collude.

### 7.3 Compact, reconstructible transcripts

A result stream supplies a sorted dictionary delta **before first use**
of each positive bitmap index on that stream. Each entry is
`i:u8,d:u64,root[32],signature[64]` (105 bytes). With a `u32` count the
maximum is 26,884 bytes. Relays carry original signatures. Pin by agreement
and roster index across all streams and roles, require byte equality on
cache hits and coalesce concurrent verification. Reject duplicates in a
stream, unknown entries, substitutions and wrong roles. A valid exchange
needs ≤256 distinct sender root verifications per recipient, in addition
to join and result verification. Limit invalid attempts by closing the
offending stream. No cache hit crosses an agreement.

Reconstruct the positive claim from the bitmap (low bit first) and this
dictionary. Recompute `F,m_pos,c,w` under §7.2. In strictly increasing
index order encode

```text
transcript = count:u32 || concat(i:u8 || d:u64 || root[32] || w:u64)
input_digest = H("input3", A || k:u32 || transcript)   for a Mean
```

The signed root and global index uniquely name the committed input at
that position. Reducers verify the branch against actual bytes. Ordinary
recipients verify the selected commitments, all weights, exact bitmap,
roster tail bits and `u128` sum. They cannot infer remote omissions or
prove execution. The 12,548-byte maximum expanded transcript is streamed
into the hash locally. Only the bitmap and dictionary deltas travel with
results. Receipts include all used dictionary entries and the expanded
claim. No mutable dictionary dependency survives retirement.

A positive local Normal requires its own original entry, leaf and derived
positive coefficient in each usable mean. Zero senders require absence.
Use that actual coefficient in [Evidence::validate_with_roster](../src/net/protocol/all_reduce.rs).
A skipped positive local input makes that range missing. A zero result follows
§8's independent validator and is never applied. Preserve up to 16 sampled
evidence bundles per stage per hour for the last 16 hours, including one's
own branch, agreement, statement and claim. Reserve 256 × 128 KiB per
stage or decline optional evidence participation. Proofs are independent.

## 8. Semantic results and permanent revocation

### 8.1 ChunkCommitment v1

Use the negotiated **group** precision. Decode a bounded frame, check its
count, reject nonfinite values and FP24 overflow, and require each decoded
value to equal its [quantized representation](../src/tch/codec.rs) bitwise
before zero normalization. This includes an Observer receiving an already
quantized `Raw(Fp32)` frame. Encode each quantized number as the four
little-endian bytes of its IEEE binary32 bits, mapping both zeros to
`00000000`. FP24 has its low eight bits clear. Concatenate in global
element order. A mean has `mean_hash=H("mean3", scalar bytes)`, positive
evidence and exactly `hi-lo` values. Compression flags, exponent packing,
stream segmentation and Observer transport never enter this hash.

`ZeroDenominator` has the scheduled element count, no scalar payload,
zero bitmap, zero sum, `H("input3", le32(0))` and a 32-byte all-zero
`mean_hash`. A timeout, rejection or insufficient backup is a local missing
outcome, never a manufactured signed zero.

Sign the following **326 bytes** directly. Intervals are half-open.
No lengths, padding or alignment beyond the specified bytes.

| Offset | Bytes | Field |
|---|---:|---|
| 0..16 | 16 | ASCII `agora-chunk-v3` followed by two zero bytes |
| 16..17 | 1 | commitment version 1 |
| 17..18 | 1 | role, Primary 0, Audit 1, Backup 2 |
| 18..19 | 1 | result kind, Mean 0, ZeroDenominator 1 |
| 19..20 | 1 | group precision, FP24 0, FP32 1 |
| 20..52 | 32 | `org` |
| 52..84 | 32 | `run_id` including incarnation binding |
| 84..116 | 32 | `V` |
| 116..148 | 32 | `A` |
| 148..150 | 2 | stage |
| 150..158 | 8 | round |
| 158..174 | 16 | `GroupId` |
| 174..178 | 4 | `GlobalChunkIndex` |
| 178..210 | 32 | reducer public key |
| 210..214 | 4 | scheduled element count |
| 214..246 | 32 | positive bitmap |
| 246..262 | 16 | accepted weight sum |
| 262..294 | 32 | `input_digest` |
| 294..326 | 32 | `mean_hash` |

A signed statement occupies 390 bytes. Send the dictionary delta then
`k:u32, role:u8, kind:u8, elements:u32, bitmap[32], sum:u128` and the
**96-byte suffix** `mean_hash || signature`. Fixed metadata is 154
bytes plus the counted delta. Rebuild the exact signed bytes with §7,
verify the signature and bounded decoded body before screening. Followers
reuse the same statement, including after transcoding. At 65,536 chunks
the fixed portion including empty counts is 10,354,688 bytes. Even 256
full primary stream dictionaries add at most `256*256*105=6,881,280`
bytes per recipient. No sender-by-chunk signature matrix. Merkle branches
cost up to 32 MiB per sender over all primary uploads. Reducers still sign
each distinct final obligation, with the one durable fence of §3.

#### Golden vectors

These are serialization and signature fixtures with opaque test digests.
Use Ed25519 seed bytes `00,01,...,1f`, reducer public key
`03a107bff3ce10be1d70dd18e74bc09967e4d6309ba50d5f1ddc8664125531b8`.
Set `org,run_id,V,A` to 32 repetitions of hex `11,22,33,44` respectively,
group to 16 bytes `55`, stage 1, round 9, chunk 2, count 3, Primary, FP24.
First sign Mean with bitmap `03` then 31 zero bytes, sum 2048, input digest
32 bytes `66` and values `[1,-0,-2]`. Independent second fixture tests
ZeroDenominator with §8.1's empty fields. Never emit both in a live round.
For the sender fixture use the same key as `peer`, `d=2`, `n=3`,
chunks `[1,2,3]`, `[4,5,6]`, `[1,-0,-2]` and branch for `k=2`.
The result fixtures use opaque positive input digest bytes independently
of this sender fixture. BLAKE3(signed 326) is untagged for display.
Concatenate each signature's two lines.

```text
values3(k=2)         67efd84ed373658f5ad0fecf224616dabb771704f12c74683361956a096a8d27
sibling 0            1e6233c922dbd26667e827f9d943361c5d0c6199496a6642c0de058da110e266
sibling 1            7dd0553e802fc75d6f6decb0729bd02b8b307d1e2c8471cdb76158e206eb5744
SnapshotMerkleRoot   bda68036296b9fd985cc2341b633661af941f7d1ca49e0d38cd55a1b1f40ab6e
snapshot3            16e7a6a1084d4d0fef0874867678467ab4360e800721e962ec00148092afdffb
root signature       a6fbbc0157429f1dd598bbdc3dc420be69d615c487acbd57faac7037105b6630
                     3f751637837325b23ba9fd2e745171472b727b7ee9d87e05bef360639675b202

Mean scalar bytes    0000803f00000000000000c0
mean_hash            25e87fa8d5bc9a92300aea9126ec7b95f17f96f98d5a017508447977e6b0b1d3
BLAKE3(signed 326)   378d01f9d97b2750e530a6a6a9c69eb5a0e10508c28d5500394365e56698c409
signature            52b3aa3a34b194cba4564c9c7628f838501765eac3ee8483fcc7485dab206dd3
                     fffd14dddb2ab06b99b5b7293faae85333e108a56c9bf68aa57555df4b003502

Zero input_digest    a1862076285f353f82426a5fb96bcd3fac573dee04881c4e545982b9a182e02e
BLAKE3(signed 326)   ef120fcc3d9c931a698d4572f4ba56720bcb8614d5f3b80a5c2953e44fef7a38
signature            dc8ed23e902e4deb459010096b040f0a018dd72c636d8bca6646624122c112d4
                     bcf3433e9cbd69784d9c1c8416506a0b3daddd9fb52b53cb5e34be1bea8fb004
```

### 8.2 Objective evidence

The signing rule covers **every** statement in this domain, even when a
reporter no longer has the agreement. A signer must only sign its own
authorized assignment. One obligation has a single final result for all
recipients. Require equality of bytes `[0,18)` and `[19,214)` of two
canonical v1 statements, including role, precision, agreement, group,
reducer, index and scheduled length. Require a difference in byte 18 or
`[214,326)`. Check scope, tags, positive round, possible counts, bitmap/sum
consistency, canonical zero fields and both strict signatures under that
same reducer key. Reject identical payloads even with different signatures.
This proves incompatible final claims, independently of which computation
was right. Different roles, agreements, groups, senders or execution keys
cannot form this proof. A mere audit mismatch is insufficient.

`Proof3` is version byte 1 followed by the two 390-byte signed statements
sorted by signed payload (781 bytes). `proof_id=H("proof3", Proof3)`.
Deduplicate by proof ID, enforce once per `(org,run_id,reducer)`. Evidence
must meet another signature to expose a split response. There is no
guaranteed detection time. An invalid signature from one stream permits
a local penalty only.

On verification immediately fence the key, cancel affected work, close
connections, revoke directory entries and pins, notify watches and seed
the dispatcher under the [existing enforcement path](../src/net/transport/mod.rs).
Durably add the verified pair and target to the local monotone veto
set and publication outbox before resuming admission. On persistence
failure stop, preserve the dirty fence and reconcile before serving.
Abort affected uncommitted work, including local signing by that key.
Previously committed actions stand.

Keep one verified pair per admitted target for the run, independently of
a 2,048-entry hot cache. Accept late proofs against historical members.
Unknown keys have no authority and cannot allocate permanent slots.
Publish through `fraud3/`, retry from local storage until a verified
signed checkpoint includes a valid proof for the target. Different valid
pairs for that key have identical effect. Never discard the local veto
on overwrite, reporter departure, deletion, restart or cache eviction.
Preserve permanent vote exclusions and retirement fences alongside proof
targets. Reserve capacity before admission. On exhaustion or missing
required records stop and restore or expand storage. A shared disk with
bounded reservations is sufficient. No independent archive service.

## 9. Corroboration, diagnostics and promotion

### 9.1 Complete units and reusable witnesses

Use two independent kinds of singleton claim in fresh service. The primary of
`pi[0]` may issue one participation sample. **Each** assigned trial
candidate may independently publish a matching pair for its assigned
chunk even if the primary withholds its participation receipt. Neither
needs an extra endorsement from the other publisher. Never infer evidence
for an unsampled chunk. Backup work earns nothing.

`ReceiptDigest=H("receipt3",body)` with canonical body

```text
version:u8=1, org, run_id, e:u64, V, A, stage:u16, round:u64, group_id,
kind:u8 (sample 0, trial 1), issuer, publication_slot:u8,
primary, slot_start:u32, slot_end:u32, leaf_count:u32=1, global_chunk:u32,
signed_primary[390], complete_dictionary, expanded_positive_transcript,
optional_signed_audit[390] (present exactly for a trial)
```

After collecting witnesses the issuer signs this digest. Attach a
length-prefixed leader-signed `Formed3` including the joins and a counted list
of witness entries `(key[32],signature[64])` sorted by key. Retain this whole
`ReceiptUnit3` or none. Verify domain, issuer/author, controlling view, signed
roster, range, inverse permutation, roles, dictionary for exactly the positive
indices, every sender signature, `w`, sum, bitmap, transcript and result
signature. Trials require a positive candidate contribution and exact §9.2
match. Changing weights even with the same total changes the digest. Replicas
verify claims without re-executing the computation. Omission can deny a point.
An affected sender can present its retained evidence, never fabricate a
replacement or prove a remote received a packet.

Derive witnesses from roster roles **before** considering the bitmap. For
production with `R` baselines require `min(2,R-1)` distinct Trusted Normals
other than the primary. With two, this means the signed primary and one other
Trusted peer. This provides less independent evidence than a three-baseline
group. Experimental needs one other baseline. Small needs the other pinned
Normal for a sample. For a Small trial with only a seed and learner, the sole
eligible witness is the seed primary. Require its additional signature on the
complete pair. A candidate cannot witness its own trial. Every credited key
needs a verifier distinct from itself, counting the signing primary for inputs.
Clients and Observers never attest.

Rank the eligible pool by `(H("witness3",A || k:u32 || kind || key),key)`.
Solicit the first required count plus up to two alternates concurrently. Keep
exactly the required count in pool order among valid replies by deadline. On
ingestion require that count from the first `required+2` eligible peers or the
entire smaller pool. Reject duplicates and the issuer's own key. A witness
checks its independent screened primary observation including decoded hash,
local inclusion and complete claim. For a trial it also checks the designated
auditor's signed result against that hash and identical inputs. Require a
single witness signature on `H("witness-receipt3", ReceiptDigest ||
witness_key)` per `(A,kind,k,witness)`. Never sign a variant. Conflicts fail
§11's read-only filter. A witness can serve up to nine distinct claims per
agreement, then **immediately reuse capacity for other selectors**. No global
spend of sixteen witness tickets. Per-stage state has two bounded rounds of
nine cells, one current and one draining. Preempt stale optional work, keep a
closed fence and free cells on completion, expiry or crash. One primary cannot
reserve a future round's cells. A new writer refuses all old requests under
§3.2.

Run collection off the apply path after verified observations. On the same
SPARTA ALPN use one authenticated `Witness3` exchange per invited pair and
claim. Send the proposed body with the already signed results (≤48 KiB, no
tensor or duplicate agreement) against cached `A`. Receive one signature or
refusal (≤128 bytes). Bind both endpoints and §6 context. End by the earlier of
30 s after observation and the §4 cut. A signature over a missing, rejected,
zero or replaced observation is forbidden. No waiting for an operator. Journal
publication slots, with independent per-issuer per-stage per-hour quotas of 16
samples and two **successful** trials (all that can count for a candidate). A
failed solicitation uses no permanent witness quota. Reserve a tentative free
publication slot during collection. Release it on failure without signing a
unit. Once complete, atomically freeze one signed unit per slot before release.
Never change it or sign twice. Trial slots are independent of sample pressure.
Repeated solicitation for an abandoned agreement is refused.

### 9.2 Supervised trials and local verification

Use a 256-seat circular queue per stage. At a seal, admit Probationary
keys with fewer than two passes into vacant seats. Lock their
admitted keys **before** the signer draws an unpredictable fresh 32-byte
`trial_key` for the batch. Sign the resulting queue in the view. Within
the batch sort by

```text
(BLAKE3_keyed(trial_key, ASCII("trial3") || 00 || run_id || stage:u16 || key), key)
```

Place the sorted batch into successive free seats in ascending seat order.
Never move a surviving waiter or reroll a key on request. Raw key prefixes
confer no priority. Security depends on honest seed choice and closed
enrollment before disclosure. Many admissions still buy many places. Free
completed and ineligible seats at seals. Empty queue or standing service means
no trial.

Let `b=min(n,8)`. Use a fixed stride `s` equal to the smallest `b` over the
stage's possible partitions (bind it as a `u8` in the signed stage table,
`1<=s<=b`). For each nonempty tensor of size `z`, `g=min(z,20)`, the minimum
selected length is `floor(z/g)`. The minima coincide at `round mod 20 = 19`
because only `g=20` can have a tail. Sum across tensors, take the chunk
ceiling, then cap at eight. Reject inconsistent strides. Start at
`((round-1)*s) mod 256` using checked wide arithmetic. Scan once cyclically.
Skip empty seats, absent, unready, deferred and already chosen identities. Take
up to `b` distinct Probationary Normal candidates and assign the j-th to
`pi[j]`, zero-based, in parallel. Check exactly this derivation in `Formed3`.
The signed deferral bitmap may name only present queued candidates. It exposes
leader discretion, grants no roles and cannot invalidate a candidate elsewhere.
A leader that directly observes trial silence past the deadline or same-input
divergence defers that candidate for its next 1, 2, then at most 4 local
selection opportunities, expiring within 60 s. Clear on match. No cooldown on
mere unequal inputs, local overload or a third-party report. A malicious leader
can still omit or defer peers. Rotation and independent publication remove any
unique hourly gate. No progress guarantee against sustained censorship.

With no trial in fresh service and at least two baselines, allow one redundant
baseline audit of `pi[0]` when `le64(H("audit3",seed)[0..8]) mod 10000 < 500`.
Use the next baseline by rank and suppress it if it takes the only feasible
distinct backup. This is public sampling. Leader choice of group, roster and
nonce can bias it. Promise no independent detection probability.

A diagnostic reducer uses the same once-signed contributions, the same
baseline-first roster order and the same numerical path as the primary.
Start binary64 sums at positive zero. Multiply expanded quantized binary32
values by exact binary64 weights, round each product and addition to
nearest-even binary64, no contraction or reassociation, divide by the
exact denominator, round to binary32 and quantize once at group precision.
Preserve subnormals. Equal mathematical inputs alone do not suffice.
Different screening histories can yield different accepted inputs.

An `AuditReport3` names `V,A,k`, assigned keys and roles, reporter,
both signed statements when present, their verified ordered transcripts,
observed scalar hashes and outcome. Sign its canonical body under
`audit-report3`. Keep it locally for diagnostics. The only replicated
positive evidence is §9.1's complete units.

| First applicable condition | Outcome and action |
|---|---|
| A separately valid §8 proof for one obligation | `IndependentlyConfirmedFault` through the proof path alone |
| Missing, invalid, unobserved or zero result | `InsufficientEvidence`. No trial point |
| Different signed sender statements or accepted weights, even with equal bitmap and sum | `IncomparableInputs`. No numerical verdict |
| Same positive transcript, different semantic outputs | `NumericalDivergence`. The auditor uses the local rule below |
| Same positive transcript and identical verified semantic values | `Matched`. Eligible for a corroborated trial point |

Only an auditor that itself verified every branch and recomputed using
the pinned inputs and prescribed arithmetic may reject the inconsistent
Primary locally and apply §5's reductions penalty. It may select its own
verified mean under §13.1 or request Backup. No third party adopts an
auditor's answer or penalty. A designated trial candidate still has no
general reduction privilege. Missing or unequal input evidence establishes
no numerical fault.

Use exact semantic equality for a positive match. For diagnostics in
binary64 let `M=max(1,max_i(abs(a_i),abs(b_i)))`, `d=max_i abs(a_i-b_i)`
and `r=norm2(a-b)/max(norm2(a),norm2(b),2^-126)`. Flag a large diagnostic
difference if **either** `d > t*M` **or** `r > t`, where `t=2^-15` for
FP24 and `2^-23` for FP32. These logging thresholds are heuristics.
One coordinate can trigger a flag regardless of vector length. Equal-weight
`[512,512,512,512.03125,2^-13,2^-43,2^-43,2^-43]` yields FP24 `256`
versus `256.0078125` with reversed accumulation. Neither result identifies
a culprit. Disagreement never causes an organization vote,
loss of earned points, automatic demotion or fraud proof. An independently
malformed stream retains its own handling.

### 9.3 ReputationWindow and reachability

Process complete retained units by increasing selector at closure. Count
one success per `(peer,run,stage,round)` for positive inclusion in the
participation sample, collapsing groups. A trial unit independently gives
its positive designated candidate one success and one pass, even without
the sample. Deduplicate the two indicators separately, so the same
selector cannot give two successes or two passes. Use separate sealed
high-water marks per indicator. Ignore older or equal selectors for that
indicator and advance only to the greatest counted one. An advertisement,
a timeout or a duplicated claim cannot advance either. No bonus for bytes,
tokens, leadership or multiple leaves.

Let `c_j=min(16,distinct successes in sealed epoch j)`. For the score at the
opening of epoch `e+1` define

```text
D = [1024,861,724,609,512,431,362,304,256,215,181,152,128,108,91,76]
S = sum over a=0..15 of floor(100 * c_(e-a) * D[a] / 1024)
```

Missing buckets are zero. Cap before multiplication and floor once per
bucket. Half-life is fixed at four epochs. The table is the rounded
`1024 * 2^(-a/4)` for the retained ages. Age 16 would have coefficient
64 and is discarded by the **separate** window cutoff. No persistence
time is promised for a key just over a threshold.

Maintain a pass counter capped at two, from distinct selectors while
Probationary. Clear passes and qualification whenever `S<400` or on
removal. Otherwise carry them forward, including through a drop below
the Trusted threshold. Apply the first matching row at each seal.

| Condition | Effective role |
|---|---|
| Revoked, retired, vote-excluded or outside the admitted set | Excluded |
| Active configured seed or frozen experimental cohort | Baseline by policy, provisional in experiments |
| `S >= 1200` and two passes | Trusted, provisional in experiments |
| `S >= 400` | Probationary, sender and possible supervised auditor only |
| Otherwise | Untrusted, sender only |

Only baseline Normals can lead, produce results for others, witness in
production or serve as backup. The small-group witness exception is in
§9.1. Qualified peers below 1200 retain their passes while rebuilding
points. No unilateral audit outcome changes this table.

**Reachability.** Assume fresh service, stable attendance,
sufficient positive baseline work, timely corroboration before each cut,
available capacity and at least four successes per hour for the candidate.
For consecutive selectors every round scans at least `s` successive
seats, even with churn elsewhere. A full pass takes at most
`ceil(256/s)` rounds. Two take at most `2*ceil(256/s)` if both trials
match. With 250 waiters and at least eight chunks per selector, that is
32 rounds for a first turn and at most 64 for two. Even `n=1` progresses.
If at most `b` candidates are ready, all are served immediately.
Selector gaps, active deferrals or absence can cost turns. Repeated
fair service and two matching trials are necessary.

- With four successes per epoch the successive lower bounds are `400`,
  `736`, `1018` and `1255`. The last is `400+336+282+237` and remains a
  lower bound while activity continues. A fresh key is Probationary
  after one seal. Continued activity preserves the score while waiting.
- For **32 trainers**, `sync_every=32` and one step each, aggregate progress
  can trigger every synchronization. Each positive contribution earns
  100 points. Sixteen successes give **1600** at the first seal. Sixteen
  more give **2945** at the next, including `floor(1600*861/1024)=1345`.
  If served in that second hour with two matches the candidate is Trusted
  at the next opening. Otherwise it keeps earning while it queues.
- The proof uses no division of points by group size, local token rate or
  `sync_every`. §7 gives at least one accepted unit even at maximal newcomer
  count. It covers two trainers in small mode, three production seeds and
  all larger supported rosters through 256, including heterogeneous Full
  and Partial contributors meeting the same per-stage opportunity bounds.

## 10. Qualified voting

Replace the pre-ADR-012 [BanTable](../src/net/protocol/sentinel.rs) and
[81-byte quarantine payload](../src/net/protocol/quarantine.rs) in place with
signed `BanVote` and `QuarantineVote` records (no parallel legacy vote codecs). Each signs the
tagged hash (`ban-vote3` or `quarantine-vote3`) of version 1, `org, run_id, e,
V, stage, voter, publication_slot:u8`, subject and a tagged incident. Verify
the document author, slot, signature, source stage membership and incident
scope before retaining anything.

- Ban subject is the target key, distinct from the voter. A SPARTA
  incident carries `A,round,group_id,k,direction,FaultKind` and the evidence
  digest. A pipeline incident carries the pipeline digest, source service
  epoch, attempt ID, edge, local incident sequence, fault kind and evidence
  digest. That sequence is **never** a SPARTA round. Apply the existing
  direct SENTINEL or PipelineSentinel publication criteria. Monitor and Off
  do not issue statistical accusations. Timeouts, indirect blame and
  numerical audit disagreements cannot authorize one.
- Quarantine subject is `corpus_id[32], shard_idx:u64, physical_row:u64`.
  Bind the training split, local window ID, evidence kind and provenance
  digest. Keep [ADR 011 §10.5](011-spike-guard-provenance-recovery.md#105-evidence-required-for-publication)
  including explicit opt-in, corpus ownership, health and attribution,
  one vote per document and at most 64 new publications per 1,024 attempted
  windows. Local exclusions remain independent.

Only fresh production Trusted Normals for the named stage **in the governing
view** qualify. No Observer, Client, provisional or probationary vote.
Reserve four publication slots per voter, stage, family and epoch, in
addition to the existing rate limits. Deduplicate a voter across stages
for one subject. Apply a fixed per-run `ban_quorum` of 0 or 2–256, default
2. At the seal count distinct eligible accusations against each target
in that epoch alone. Zero records evidence and disables vote bans. Positive
quorum adds a run-wide exclusion from the next view, including for an
anchor. Preserve already finalized exclusions. Never call local self-ban
from statistical votes. If the signed view excludes this node, withdraw
from the run. The proof path remains independent of quorum.

For [QuarantineTable](../src/net/protocol/quarantine.rs) raise the
**/3** voter cap from 16 to 32. Verify historical eligibility first.
At each seal remove currently disqualified supporters (including stage
loss, retirement and veto) from carried support, merge new qualified facts
and deduplicate by voter key across stages. Keep the least
`(e,stage,incident_digest)` per key. Drop empty rows. Retain the lowest
8 corpora, 1,024 numeric coordinates per corpus and 32 distinct eligible
keys by byte order per row. This deterministic seal transition takes the
previous checkpoint and the complete frozen projection, never a sequence
of in-place evictions interleaved with bans. Discarded surplus cannot
refill a later vacancy without new evidence. No retroactive decision change.

Use a permanent run author index `u16`, issuing stage `u8`, governing
view sequence `u64` and incident digest `[32]` (43 bytes per supporter).
The digest covers the signed vote including its hour. With a counted corpus
list, a 32-byte corpus ID and `u32` row count per corpus, two `u64`
coordinates and a `u8` support count per row, the maximum is
`4+8*36+8192*(17+32*43)=11,411,748` bytes (<12 MiB), excluding the shared
author table. Do not expand a stage-by-key bitmap matrix.

For local use, subtract self and immediate vetoes, then count distinct
remaining keys. `quarantine_quorum` is zero (remote application disabled)
or 2–16. Do not discard evidence simply because application is disabled.
Apply the first qualifying nonlocal rows in canonical order up to

```text
min(configured_max_remote_rows, 1024, floor(P*f), floor(U*f),
    saturating_sub(U,L+1))
```

Here `P` counts eligible physical training rows, `U` distinct observed
nonempty training documents, `L` local exclusions and `f` the configured
fraction (default 0.01). Retain ADR 011's observed lower bound, exhaustion
checks and local precedence. Change filters only at a logical window
boundary. Losing current quorum can remove a remote filter without
changing the record of a previous training window.

## 11. Bounded evidence and physical storage

### 11.1 Projection law

Define independent buckets by `(org,run,epoch,stage,family)` over validated
**complete** records. A logical slot is `(bucket,author,slot_number)`.
For conflicting payloads in one slot keep the minimum
`(H("record3",canonical_bytes),canonical_bytes)`. Rank the survivors by
`(slot_number,author,payload_order)`, ascending, with the same order at
both levels. Slot fields precede the conflict tie-breaker, so replacing a
winner never worsens the slot rank. A receipt's natural identity includes
`A,issuer,kind,k`. Duplicate claims across slots earn no extra success.
Do not rank by arrival time, mutable scores, wall time or current bans.

For a set `S` with slot conflicts normalized as above, define

```text
P(S) = global_top_K(union_a author_top_Q(S[a]))
X join Y = P(X union Y)
```

Normalize slots on every union. Use separate per-stage families for
participation `(Q=16,K=4096)`, trial `(2,512)` and each vote type `(4,1024)`.
Require `0<=slot<Q`. All legal slots of 256 active authors fit. Reserve those
budgets independently. Exclusions never compete for a quota.

**Absorption.** Consider a discarded record and any superset of its
original input. A losing variant remains dominated by the same or a
better variant in its slot. An author rejection has at least `Q` better
distinct slots of its author forever. For a global rejection `x`, let
`b_a` be the number of author `a`'s distinct slots strictly better than
`x`. The count of better records after the author pass is
`sum_a min(Q,b_a) >= K`. Adding records cannot decrease that count, even
when a better slot displaces another. Thus no rejected item can become
a winner in a larger union. Every winner in the full union survives in
each input that contained it. Retaining just those projections preserves
all winners and their ordering. In particular

```text
P(P(X) union P(Y)) = P(X union Y).
```

This proves associativity by reducing either parenthesization to the same
union, commutativity by symmetry and idempotence on projected states
(`P(P(X))=P(X)`). Global-first fails for `K=2,Q=1,A1<A2<B1`.
This law applies to a fixed set of valid facts and fixed frontier. It
does not make different document histories identical.

**Witness conflicts.** After projection, group attestations by
`(A,kind,k,witness)`. Keep the least `(ReceiptDigest,signature)` in
each group. Require all necessary signers to win. Recompute this read-only
filter at the cut, with no recursive refill, feedback into `P` or orphan
attestations. Distinct agreements can reuse all witnesses. Freeze the
normalized projection before filtering. Its ACI guarantee covers a fixed
universe of valid inputs. Authority and time change only by §4.

### 11.2 Exact document schema

Use **one** [ADR 010 store](../src/net/transport/org_store.rs), one
`Docs::persistent`, one `FsStore`, one protection callback and one
invite-derived namespace per endpoint for the run. Keep the
[router](../src/net/transport/mod.rs) and root ownership model. Directory
entries survive seals, repairs, renewal and catch-up. Never publish an
invite or `NamespaceSecret` in Docs, a manifest or a blob. No second
generation, live database trim or prefix deletion. Legacy and new runs
use separate provisioned identities. The following are the entire
`DownloadPolicy::NothingExcept` family lists per profile. Legacy peer,
target, run and corpus components are 64 lower-case hex digits, group 32,
numbers canonical decimal. Keep existing byte formats and limits.

| Frozen `/2` prefix and key | Value and author | Maximum bytes | Semantics |
|---|---|---:|---|
| `ban/<t>` | Accusation by accuser | 16384 | Legacy distinct accusers |
| `receipt/<r>/<stage>/<round>/<g>/<start>-<end>` | WorkReceipt by issuer | 16384 | Legacy range |
| `attest/<r>/<stage>/<round>/<g>/<p>` | ReceiptAttestation by attester, `p` reducer | 16384 | Legacy group claim |
| `observer/<p>` | ObserverRecordV1 by `p` | 16384 | Latest directory order |
| `pipeline/<p>` | PipelineRecordV1 by `p` | 4096 | Latest directory order |
| `quarantine/<c>/<shard>/<row>` | QuarantineVoteV1 by voter | exactly 81 | Legacy coordinate |

Use a separate **seven-prefix** decoder for /3. Keys are exact ASCII.
`ss` is a two-digit zero-padded decimal stage from `00` through `15`.
`b` is the single digit `e mod 2` for facts and `i mod 2` for a checkpoint.
`p` is the author's 64 lower-case hex digits. Slots, sequence numbers,
absolute hours and content hashes belong **in values**. Fixed widths
avoid the prefix collision between decimal 1 and 10. No empty values.

| /3 prefix and full key | Author and version 1 value | Maximum bytes | Meaning of a live winner |
|---|---|---:|---|
| `authority3/<b>` | Operator, signed checkpoint header, signed view and manifest reference | 16384 | Latest verified sequence on that side of ring |
| `receipt3/<ss>/<b>` | Issuer, signed list of up to 16 sample and 2 trial unit references | 4096 | Cumulative list for that author, stage and hour |
| `ban3/<ss>/<b>` | Voter, up to four BanVote3 | 8192 | Independent ban bucket |
| `quarantine3/<ss>/<b>` | Voter, up to four QuarantineVote3 | 8192 | Independent quarantine bucket |
| `fraud3/head` | Admitted reporter, signed pending proof set reference | 512 | Cumulative unsealed proofs |
| `observer/<p>` | `p`, ObserverRecordV1 bound to run | 16384 | Latest valid `DocOrder` and fresh heartbeat |
| `pipeline/<p>` | `p`, PipelineRecordV1 bound to run | 4096 | Latest valid `DocOrder` and fresh service epoch |

The pinned checkpoint key is also the dedicated operator Docs author.
Provision keys, plan, signed initial head and Iroh invite/seeds using the
existing private launch channel. Enrollment is operator configuration and
a signed view update. **No operator RPC, intake ACK, archive upload,
discovery protocol or additional ALPN.** Use existing Docs sync and
`iroh-blobs` fetch by exact hash from the publisher or known replica.
The signed checkpoint itself confirms durable decisions. Missing ordinary
facts may miss a cut. No implied acknowledgment from queue admission.

For fact rows sign `H("row3", version:u8=1 || family:u8 || org || run_id ||
author || stage:u16 || e:u64 || counted_items)`. Use receipt 0, ban 1,
quarantine 2. Sort by `(kind,slot)` (votes use their slot alone), reject
duplicates and check every inner scope, key, signature, size and full epoch.
Votes are length-prefixed signed records ≤1,024 bytes each. A receipt item
encodes `kind:u8,slot:u8, unit_digest[32],blob_hash[32],length:u32`. Use
`unit_digest=H("record3",canonical_unit)`. Pin the unit before announcing.
Limit one unit to 128 KiB, sufficient for a 65,536-byte agreement, 26,884
dictionary bytes, 12,548 transcript bytes, two signed statements and all
wrappers. Fetch all or discard. Never follow arbitrary links. For fraud sign
the version, scope, reporter and blob hash/length under `fraud-set3`. The blob
contains at most 8,192 target-sorted distinct `Proof3` pairs (`4+8192*781`
bytes). Verify each independently. Deduplicate permanent local content by
target and stream redundant reports, retaining no per-reporter archive. Retry
outstanding proofs across ring wraps.

Mutate a row by serial, increasing Iroh document order, unioning the
current hour's legal items until closed. Verify the read-back winner.
Refuse timestamp rollback. Iroh LWW selects a physical winner for
`(namespace,author,key)`. Validate full values before projecting them.
An overwritten variant unseen by the signer is not in its sealed input.
Merge all complete observed variants using §11.1. A late old bank can
never reopen a closed hour. At `e+2` the old cut has passed. Reuse the
bank only after covered state is durable, or explicitly abandon unsealed
optional publications that missed their deadline. Never infer votes,
tombstones or historical agreement from missing rows. Do not wait for
all offline peers. Outages lose unsealed opportunities, never bans.

Use the same bounded decoders for memory, persistent startup, live insert,
`ContentReady`, repair, simulator and offline paths. Preserve [org_doc](../src/net/transport/org_doc.rs)
author checks, 256-byte key limit, 512 pending references, 4,096 dedup
entries, 512 queued writes, rescans, signature verification, scan EOF and
producer success. A pending reference grants nothing. Reject invalid
bindings before reading. No irreversible operation relies on
`OrgWrite::FireAndForget`. Durably sync the local outbox first.

### 11.3 Lifetime sizing, installation and protection

Check **lifetime** counts including departed authors. Cap the append-only
registry at 8,192 distinct member keys across all roles and independently
8,192 distinct `(author,stage)` writing pairs. New keys consume new slots.
Allow 512 active directory entries per family. Reserve the dedicated
operator separately. For all legal writers over arbitrarily many hours

```text
3 fact families * 2 banks * 8192 pairs    = 49,152
2 directory keys * 8192 member authors    = 16,384
1 proof head * 8192 member authors        =  8,192
2 authority banks * 1 operator            =      2
total                                     = 73,730 < 262,144
```

A 32-peer group with 16 sampled rounds on a stage has ≤16 sample units,
≤32 embedded sample witnesses and no separate attestation rows. Even
with 16 stages the full current roster's one-hour receipt budget is
`16*256*18=73728` complete units (9 GiB at maximum encoding). Account
for both banks, stale authors and outbox pins. At the lifetime pair cap
the two-bank maximum is `8192*2*18*128 KiB=36 GiB` if all indirect units
are cached. Stream verification and keep digests where bodies are optional.
Never require a full local copy of all ephemeral units on a worker.

**Admission boundary.** A ring alone bounds conforming keys. An invite
holder can generate new authors, unknown keys or tombstones. The current
download filter only controls content fetching. For an enforced
hostile-writer bound require an Iroh Docs admission hook **before store
insertion** on local, direct remote and reconciliation writes. Check the
signed registry, exact permitted author/key pair, nonempty length within
family limit and cumulative distinct-row ceiling atomically. Reject
unregistered keys and deletions before LWW or prefix effects. Defer new
authors until a verified membership snapshot, then resync. Only the pinned
operator's head rows can bootstrap that table. This requires an integration
at the pinned Docs replica validation paths, including reconciliation.
A post-insert handler is too late. Keep the ADR 010 root format. Gate
untrusted-writer rollout on that test. With stock Docs restrict write
capability to cooperative deployments and explicitly retain the storage
denial-of-service risk. Exclusion does not revoke knowledge of an invite.

Count all physical rows including unknown and empty entries on startup,
repair and before GC. Alert on exceeding the envelope, isolate sync on
unexplained growth and fail closed at `>= MAX_DOC_ROWS = 262_144`.
Do not attempt an in-place purge. On a shared filesystem budget redb
high-water space, blobs, partial downloads, temporary spools, outbox and
journal headroom together. Limit indirect fetch to four concurrent, one
per source, 1 MiB working bytes each, streaming larger blobs in blocks.
Preflight checked hard reservations, track free space at least every 10 s,
warn at 80% and stop admission and sync at 90% or the ADR 010 free-space
floor. Resume only after repair or capacity expansion. Quotas also cover
pre-validation downloads. No mandatory separate volume.

**Checkpoint handoff.** The manifest is a counted, canonical ordered list of up
to 32 page references `(blob_hash[32],length:u32)`, each page ≤1 MiB.
Concatenate pages in order to recover §4 state, including the signed author
registry, §10 support, roles, queues, permanent proofs and the referenced view
tables. Hash only the page list for `state_root`. Exclude the head to avoid a
self-reference. Order stages numerically and member tables by raw key. Omit
derived caches from the signed bytes. Use ≤12 MiB for support, ≤7 MiB for
proofs and ≤13 MiB for other state. Verify declared lengths, all roots, genesis
and monotonicity. The head includes the manifest's Iroh hash and length, signed
together with `C_i` under `head3`. Pin pages and manifest, sync and reread
snapshot, operator head and parent directory before publication. Retain the
latest two complete signed snapshots and compact only covered facts. A stale or
missing replica fetches one self-contained head by the same path.

Install by syncing a private state file, atomic rename and directory
sync, with permanent exclusions unioned before opening service. Crash
replays old or new complete state plus the local veto journal. Keep ADR
010's startup barrier and shutdown order. Preserve all Docs references
through the existing protection callback. Tag indirect pages, published
units, pending proofs and active readers explicitly until superseded and
safe to release. Abort collection during startup, shutdown, failed scans
or protection errors. Never delete individual store files, forget a veto
or clear `pipeline/` or `observer/` to reclaim space.

## 12. Endgame and diagnostic execution

### 12.1 Assignments, transport and budgets

In allocation and coverage formulas `R` is a count. In timelines and deadline
comparisons use `R_time` for the reduction cutoff. The primary for `k` owns
`inverse[k]`. The optional auditor is from §9. Assign a Backup only when
`R>=3`, the §12.2 clock permits, and a distinct non-auditing baseline
advertised standby capacity. Choose the first such baseline cyclically after
the primary by rank, skipping the auditor and primary. Skip a non-ready sender
on solicitation. A newcomer flag cannot disable another peer's Backup.
Recompute even for a Backup with **no primary range**. A two-baseline
production group can train and heal without Backup. No recursion. A missing
optional trial cannot disable a primary. Suppress a backup if the number of
ready nonprimary baselines cannot meet §12.3. Never reduce the quorum
denominator for unready senders.

Extend [reserve, handle_reduce and Reservation](../src/net/transport/streams.rs)
with generation-qualified primary, audit and standby inboxes installed
before accept. Use one compact per-agreement standby route with a checked
assignment predicate, a bounded table of activated chunks and bounded
sender bitmaps. No per-chunk tensor reservations in standby. Keys include
local generation, round key, `A`, role, reducer, direction and remote.
Per-chunk streams add `k`. Ordinary paced streams retain their own
expected slot cursor. Track trigger, solicited upload, follower and reply
separately. A sender's ordinary stream cannot suppress a backup upload.

Use authenticated bidirectional streams on `agora/sparta/3`. Prefix each
control with its little-endian `u32` length (≤65,536 excluding the prefix) and
an included opcode byte. Opening tags are Join3 0, ReduceOpen3 1, AuditOpen3 2,
EndgameOpen3 3, FollowOpen3 4, Witness3 5 and HealingFloor3 6 (§13.3). Use §6
bindings, bounded role-specific state machines and matching reply opcodes. For
tensor records use separately checked metadata and codec lengths, each `u32`,
before bytes. Reject wrong state, duplicate, surplus or oversize frames before
allocation. No operator messages here.

Each ordinary requester opens at most one stream to a given producer per role
and agreement. Open standby channels from ready senders and ordinary requesters
to each possible Backup. Multiplex by `k` in both directions for triggers,
solicitations, uploads and replies. Solicit on the existing reverse direction,
never dial another upload per activation. Include `V,A,RoundKey,k,PrimaryId,
BackupId,requester`, message kind and optionally the signed primary for
comparison. A timeout needs no signed primary. Validate authenticated endpoint,
roles, view, explicit index, generation, deadlines and quotas before accepting
bodies. Local actions use the same guards without a socket. A failed or
unopened standby channel retires that remote only.

Let `E=min(4,max(1,n div 4))`. For each accepted local agreement allow

- at most `E` distinct triggered chunks per requesting ordinary peer,
  `E` distinct solicited uploads per sending Normal **across all backups**
  and `E` distinct activated chunks per backup across all requesters,
- one upload per `(A,k,sender,role)`, one reply per authorized recipient
  there and at most 256 sender entries per activation. Single-flight
  duplicate triggers attach to the existing state without allocating work.
  A closed slot cannot be reopened,
- at most eight concurrent distinct audit assignments in the group, one
  per auditor. One upload per Normal per assignment and one response to
  each authorized recipient. The single redundant copy alternative has
  the same per-assignment limits.

For each new operation atomically require `used < limit` and
`cost <= byte_limit - charged` on **all** relevant counters before
incrementing and admitting it. Never refund an attempt for a timeout.
Charge actual bytes against reservations and keep any unused allowance
unavailable for retries of that operation. Return bounded `Busy` or
`Unavailable` without accepting a body on pressure.

For each auxiliary chunk and remote reserve `C(k)=4*(hi-lo)+65536` bytes **per
direction** for one bounded exchange, including control, frame header,
transcript, evidence, signature, cancellation and framing. Constrain combined
non-scalar overhead to 65,536 bytes including codec overhead. Use the bounded
raw fallback if compression expands. Enforce cumulative byte counts, including
failed writes and partial reads. Limit an ordinary sender to `E*Cmax` per
direction for backup and `8*Cmax` for audits, `Cmax=4*chunk_elems+65536`.
Reserve aggregate Backup ingress and egress separately at most `min(576
MiB,256*E*Cmax)` each. Reserve for the full solicited roster and waiting
receivers before activation. A full-size 256-way obligation costs ≤528 MiB per
direction, so only one such activation fits despite `E=4`. An auditor
separately reserves `256*Cmax` per direction. Cap auxiliary unsolicited/refused
controls at 1 MiB per agreement per direction, then reset. Charge witnesses
separately (≤36 invitations and 36 responses per direction per agreement under
§9). Cap followers at four, one pull per role and chunk each, ≤`4*n*Cmax` bytes
per direction per producer role. No general 25% byte claim.

#### Stream reservations

The existing [SpartaDispatcher](../src/net/transport/streams.rs) has
128 opening, 256 outbound and 512 inbound reduction permits. Its
`try_acquire` drops excess before useful work. For /3 reserve this
envelope per concurrently admitted local stage, **per direction**.
Separate pools prevent optional work consuming ordinary permits.

| Pool | Permits | Upper bound |
|---|---:|---|
| Primary | 256 | 255 remote senders or producers |
| Audit | 256 | 255 to one auditor, ≤8 outbound uploads |
| Standby | 256 | 255 channels, shared across all `E` |
| Prior detached standby | 256 | One draining agreement only |
| Follow | 512 | ≤255 remote producers per Observer, one duplex route per producer for both roles, current and one prior agreement |
| Witness | 72 | ≤9 claims × 4 invitees × 2 rounds |
| Matchmaking/control | 256 | ≤255 simultaneous remote joins |

Provide `reduce_inbound` and `outbound` 1,024 data permits each, with the four
reserved slices above. Follow, Witness and matchmaking are separate. Allow
1,864 opening descriptors in each direction, replacing a parser permit with its
class reservation immediately after classification. Reserve 256 connection
slots per stage **per dial direction and live roster**, reusing one connection
per endpoint pair. Budget for two rosters and one seeking window (768 total per
direction). Configure and verify QUIC stream limits for all admitted stages and
both directions (reserve 32 bidirectional streams per remote per stage per
initiator, including two rounds of up to nine Witness exchanges). Coalesce
duplicate openings. Never hold a parser, byte lane or connection setup lock
waiting for work in another pool. Bound unknown peers separately, reject with
Busy or reset promptly on pressure. Count deadlines from first contact. Size
endpoint pools by the sum of configured concurrent reservations, including
queued readers and retained generations. Decline an offer before freezing if it
cannot fit. No assumption that a 256-permit endpoint serves 16 full stages.

#### Bytes and retained storage

Retain all fourteen process-wide [ByteBudget](../src/net/transport/budget.rs)
lanes totaling 32 MiB, including boundary and pipeline reservations. For
`x=hi-lo` check the /3 extension to
[BufferCost](../src/net/protocol/all_reduce.rs) with checked arithmetic

```text
metadata      <= 32768  (all framing, 154 fixed + 26884 delta or branch)
wire           = codec::encoded_bound(x,codec) + x + 32768
contribution   = wire + 4*x
accumulator    = 8*x
```

At `x=524288` the FP32 bound includes the nine-byte codec header.
`wire=2654217` bytes, `contribution=4751369` bytes, and the accumulator
is 4 MiB. Two contribution decodes fit 9.5 MiB. One full decode fits
`Reply` (5.5 MiB), encoded scratch fits `Write` (5.5 MiB) and one wire
buffer fits `Broadcast` (3 MiB). Reserve Zstd `Workspace` separately.
Read the length prefix in fixed parser state then lease `Control` for
bounded blocks. Stream the transcript hash without materializing a
second vector. A 26,884-byte delta plus metadata spans **two** 16 KiB
[FOLLOW_BLOCK_BYTES](../src/net/transport/follow.rs) blocks. Frame and
parse incrementally on `FollowTx/Rx` (eight leases each), releasing each
block before requesting the next. Reserve the decoded destination outside
these blocks. Never assume a whole message fits a follower lease.

Transfer to/from private bounded spools with fair nonblocking block polls.
Rotate on Pending, releasing shared leases. Keep offset and partial bytes in
the charged extent. Give baseline traffic guaranteed progress. Never park a
full wire buffer, `Control` or `Write` on a stalled peer. A local reduction
owns at most one current primary chunk, one audit and up to `E` activated
backup chunks per agreement. Reserve another `E` if an older detached standby
is still serving. Per collecting chunk reserve `256*C(k)` for staged input,
converting each slot in place from wire to canonical representation using
leased decode scratch. Verify hashes on replay. Charge partial sends, reply
spools and retained caches separately. Use private encrypted storage where
required and delete on terminal cleanup. Serialize ready replays fairly across
stages. Blocking jobs own their leases through exit. No waiting for the network
or an unrelated lease while holding the accumulator.

Preflight separate hard quotas for QUIC windows, parser/task state,
scratch files, live and detached snapshots, Merkle nodes (`(2*N-1)*32`
bytes per tree), dictionary, evidence, root signatures, signed outputs,
follower data and the contiguous owner buffers. Include at least
`4*partition_elems` per FP32 image, `n` result descriptors, branches and
temporary scatter/rollback copies. Bound retained streams by reserved
slots and staged bytes by their envelopes. Reject a plan on overflow or
insufficient mandatory capacity. The 32 MiB transient budget cannot
represent total process or model memory.

### 12.2 Absolute clock

Retain the original local hard deadline `D=t0+T`, including snapshot
preparation, with `T=round_ms`. No peer resets another's clock. Enable
Endgame for `T>=15000 ms`. Set each boundary to `t0+floor(T*p/100)`.

| End | p | At 60 s | Required progress |
|---|---:|---:|---|
| P | 65 | 39 s | Finish ordinary and audit work, including grant waits and local validation. Trigger on a missing primary at P |
| G | 70 | 42 s | Last trigger admission at the backup |
| C | 85 | 51 s | Close backup collection |
| R_time | 92 | 55.2 s | Finish reduction, verification by producer and signing |
| S | 98 | 58.8 s | Finish receiving, validating and selecting replies |
| D | 100 | 60 s | Finish network cleanup and hand off or cancel |

Intervals exclude their upper boundary. Use the earlier of each relevant
phase end, existing per-operation timeout and `D`. Clamp **all** ordinary
paced waits, including `AwaitGrant`, to P when Endgame is enabled. For
short rounds or plans without backup assignments, use S for ordinary work,
skip the backup phases and retain D. Do not idle healthy groups solely for
an absent optional audit. Allow early triggers on terminal primary failure.
Require `now<G` and at least `floor(30*T/100)` ms until D at admission.
Both endpoints check their own time. Excessive start skew or insufficient
bandwidth can cost the attempt. The existing `sender_ms=min(T/3,30000)`
is a wait bound, never a requirement for three whole spare waits.

### 12.3 State machine per backup obligation

```text
Reserved -> Standby -> Collecting -> Reducing -> Finalized -> Expired
     \          \           \           \            \
      +----------+-----------+-----------+-------------> Cancelled
```

Expiry without success is also terminal from any unfinished state.
An aborted slot stays terminal until the generation is removed.

| State | Event, guard and action |
|---|---|
| Reserved | Validate and install independent inboxes. No tensor read, grant or signature. Reject stale offers. Owner acceptance pins the exact immutable snapshot, cancellation token, lease owner and generation, then enters Standby. |
| Standby | Keep serving even if local ordinary operations complete. On first authorized trigger from a nonprimary Normal or Client before G, acquire quotas, coalesce requests and enter Collecting. A backup may trigger locally. Expire unactivated routes at G. |
| Collecting | Solicit every standby-ready nonprimary Normal once in parallel including the local snapshot. All responses share §7's deadline clamped to C. Retire missing, zero, invalid, late and rejected inputs individually. Close when complete or at the cut. Freeze every admitted positive. Expire if the quorum below fails. |
| Reducing | Replay exactly the frozen set under §7, checking eligibility, health and signing fences. Produce once before R_time or expire. |
| Finalized | Cache a single immutable signed Backup. Wake attached waiters, broadcast to authorized recipients and expose a bounded follower slot. No new upload or recomputation. End replies by S and retire by D. |
| Expired / Cancelled | Stop grants, cancel streams, notify all waiters, reap workers, close follow slots and release owned leases. Remove only matching generations. Never reopen. |

**Coverage.** Count `R` from the original immutable baseline Normal
roster **including the planned primary**. Exclude that primary from all
Backup inputs even if it returns. For distinct positive baselines `p`
require `p>=2` and `3*p>=2*R`. Thus `R=3,4,5,6` requires `2,3,4,4`.
A verifier checks both inequalities from the signed bitmap and roster,
primary bit clear, valid root dictionary and exact weights, including
its own required membership. The excluded primary cannot apply this
copy to itself. Newcomers are optional and capped over actual positives.
No zero signatures or unsigned promises about absent peers. Failure gives
`NoOp`. A permitted Backup is a new subset mean and can differ from
Primary. A disappeared primary plus all silent newcomers cannot veto two
positive survivors of three. This coverage rule provides no consensus.

Cancellation, loss of eligibility of a required source, owner retirement,
SpikeGuard publication fencing or an invalid generation can cancel any
affected state, including a finalized but uncommitted result. A revoked
primary cannot serve its result. A valid backup that excludes it can
still be selected if the local round remains active. A requester cancel
removes only that waiter. Do not cancel another requester's shared
reduction or reopen a terminal slot.

### 12.4 Route lifetime

An accepted exchange owns all live operations and the single lease until
handoff. Keep Normal solicitation service through C for ready senders, backups
through G or completion, and replies/followers through their deadlines, even
after ordinary completion. Replace unconditional teardown in `execute` and
`Reservation::drop`. To avoid waiting 85% of every healthy round, transfer the
**already reserved** standby channels and immutable signed snapshot to one
bounded detached service per stage. Keep its original writer, health and
publication fences. It can answer previously authorized obligations only. No
owner mutation, lease, new agreement or post-crash replay. Keep per-obligation
signing cells until it drains. If occupied, advertise standby unavailable for
the next plan. Do not cancel a promised service to make room. Followers can
share that retained cache. Close superseded unattached follow routes. If the
prior reader pool is full, decline new optional followers before accepting.
Bound unopened primary follow grace to 2 s capped by D. Reserve a distinct
backup follow route **through G** even if primary service ended earlier. Keep
activated slots and subscriptions through S or terminal failure. Do not let a
primary timeout close an outstanding backup waiter on the same producer stream.

Seal local selections by S and join all owner-affecting jobs before
handing off. If this cannot finish by D cancel. Idle detached tasks hold
no tensor lane. A tracked reaper may drain noninterruptible jobs with
publication fenced. Veto, retirement or shutdown wakes waiters, invalidates
matching generations and releases reservations exactly once. A new
subscription cannot inherit an old route.

## 13. Selection, application and recovery

### 13.1 One selection per GlobalChunkIndex

Use a single owner-serialized state per `k` in place of early writes to
[Exchange::record](../src/net/transport/streams.rs).

```text
PendingPrimary -> Selected(Primary)
PendingPrimary -> CheckingLocal -> Selected(Primary | LocalVerified)
PendingPrimary or CheckingLocal -> AwaitBackup -> Selected(Backup)
any nonselected state -> Missing
```

Only a complete, timely, authorized positive mean passing §§7–8,
role-specific coverage, local gates and generation checks is selectable.
A designated auditor with a primary candidate holds it in `CheckingLocal`
until its comparison finishes or the ordinary cutoff. Compare before
making a terminal selection. When §9.2 proves **local** divergence on
identical authenticated inputs, reject Primary for this slot and apply
the direct penalty once. Prefer its own timely, signed, screened,
recomputed mean with the identical transcript as `LocalVerified`. This
is local to the executing auditor. Preserve the Audit role and source in
provenance. No remote may substitute this result, including an Observer.
If unusable, take the Backup path. Incomparable or absent audits cannot
convict a primary or substitute for it. An otherwise valid Primary may
stand. A contradictory observation before owner commit aborts an already
sealed bad output, never reopens a terminal slot.

On terminal failure, zero, rejection or P timeout, close the primary
path and spend at most one authorized trigger. Without a usable Backup
choose Missing. An Observer uses §13.3 instead. Use S as the ordinary
cutoff when Backup is disabled. Ignore later primaries for selection.
Timeout wins ties. A Backup must validate before S. Cancel surplus
waiters after a terminal transition. Later invalidation of any selected
source cancels this uncommitted output. Healthy peers may choose differently.

The immutable output has exactly `n` entries in global order. Each selected
entry contains the finite canonical values, evidence, ordered verified
transcript or its retained validated handle, `A,V,k`, actual reducer and role,
signed statement and source set. Missing entries carry neither values nor
evidence. Record separate failure reasons for unavailable, rejected, expired
and zero results. Apply §7.2's adaptive history rule only at settlement. Keep
rejected alternatives out of live history.

### 13.2 Owner and credit transaction

Preserve the owner sequence and [RoundLease](../src/net/protocol/scheduling.rs)
in [GroupOffer, AcceptedRound and AllReduceOutput](../src/net/transport/mod.rs).

1. Before accept, check seek, pinned grant, current vetoes, roster,
   health, prepared partition, stage generation and deadline. A failed seek
   drops `SeekingGuard` with no frozen state. On accept atomically advance
   the accepted floor and freeze the **entire** local unsynchronized
   balance once. Arm exactly one lease immediately. Bind the one snapshot
   and its identity. No independent accept, token movement or lease for
   audits, retries, followers or failover.
2. Recheck the exact owner publication epoch (`PublishFenceToken`), stage
   generation, pinned grant, vetoes, cancellation and deadline before dialing,
   granting, signing, publishing, handoff and apply. Reject stale callbacks,
   including after a fence closes and reopens. A queued owner apply still needs
   a valid deadline and authorization. Close, cancel and reap on ADR 011
   retirement. Discard parked outputs for unsafe generations.
3. The sole consuming apply path takes the generation commit lock shared
   with retirement and terminal lease settlement. Revalidate the active
   generation, cancellation, owner health, exact snapshot, source eligibility
   and pending lease key under that lock. Serialize veto publication with
   the commit decision. Before this decision cancellation wins. Afterwards
   finish the transaction without interruption. Do not hold the global
   generation map during device I/O.
4. For an admissible output call
   [`Sparta::apply_chunks_with`](../src/tch/mod.rs) **once** on the global
   vector with `DelayedCorrection` for ordinary participants and
   `ReplaceSelected` only for the authenticated Observer. Use `live +=
   Q(mean)-Q(saved)` for ordinary present ranges. Missing ranges stay
   untouched. A valid all-missing vector may return zero. Never call apply once
   per role or scatter a provisional mean.
5. Split the current [binary scheduler settlement](../src/net/protocol/scheduling.rs)
   into `finish3(applied,participated)` on **the same lease**.
   `applied` means the scatter returned a positive element count.
   `participated` additionally requires a Normal with a verified positive
   local coefficient in an actually installed range. Only that case
   consumes the frozen balance once, including any excess above the
   coefficient cap. A skipped, omitted or zero-weight newcomer never
   spends tokens because peers made progress. Positive self omission
   already makes that range Missing. Zero coverage, cancellation, precommit
   error and drop restore once. Preserve steps earned after the freeze and
   prevalidate all settlement arithmetic. Advance `closed_round` on either
   outcome and `stage_round` only on application, including Observer pulls.
   `cancel_pending`, drop and finish race for the same terminal transition.
   Never retry an uncertain scatter. Poison on uncertain device commit,
   failed rollback or failed settlement and require §3.3 replacement.

The exactly-once property is local to the accepted lease and owner
generation. A crash with uncertain owner state follows §3.3. It confers
no distributed or billing guarantee. Recheck health before later training,
saving or publication. On Tier 3 replacement report and discard outstanding
credit on the abandoned trajectory as required by ADR 011.

### 13.3 Following and pull-only healing

Use `FollowOpen3` with explicit global indices, actual producer, role
and agreement. An Observer never triggers work, uploads bytes of a model,
earns points, attests, audits, accuses or supplies a SENTINEL reference.
Preserve checkpoint pins, freshness, incremental preimage capture and
raw FP32 transport of already quantized values. Clients retain zero
weight and ordinary screening.

After a primary failure or P timeout issue one bounded `WaitFinalized` for the
assigned Backup on its follow route. Under the same route lock, check for a
cached result or terminal failure, otherwise subscribe before rechecking state.
In Standby attach **without** activating. Never allocate a tensor or spend an
activation for a follow request. Wake on activation, expiry at G without a
trigger, finalization, cancellation, generation change or deadline. In
Collecting/Reducing wait through `R_time` for publication. Read, verify and
select before S, bounded by D. The wait subscription consumes a follower slot
but no tensor lease or sender timeout. Limit to four distinct Observers and one
waiter per `(A,k,observer)`, with a compact bitmap per follower. Bound actual
reads by the remaining deadline. No polling race or power to extend the round.
If no ordinary requester triggers, the follower gets Missing.

Use [single-Normal scheduling](../src/net/protocol/scheduling.rs) in Small with
the other pin healing. Only a live positive Normal initiates. The Observer
follows a real seek above its durable floor. In production two eligible
survivors can form normally. Avoid a closed-floor stalemate by continuing
positive ordinary seeks and letting a healing Observer skip selectors at or
below its floor. For a Small singleton with a higher recovering floor, carry a
signed healing request naming its last accepted selector and prior
leader-signed agreement. On the same /3 ALPN use opening 6 (`HealingFloor3`)
with signed `H("heal-floor3",run_id || stage:u16 || pin || selector:u64 || A)`
and a separately length-checked agreement (≤65,536 bytes). Use one bounded
control exchange per pin per seek, on the matchmaking permits, subject to the
same deadline and backoff. Reject unknown callers before reading the agreement.
Validate matching run, stage, recovering pin, membership and selector before
using that selector as an additional **seek floor only** on both sides. Never
infer coverage, trust time or a data signature from it. A stage without
positive work or a usable training path can still lack a recovery image. Budget
for all required cycles. The [defaults](../src/core/server/recovery.rs) of 64
attempts per stage and 600 s total do not guarantee 20 successful rounds.

For [ADR 011 pull-only healing](../src/core/server/healing.rs) require an
Observer output with frozen weight zero, the exact run, stage, selector,
generation, layout, codec and receive-only snapshot. Keep private finite
scratch storage. For **every** global index check the actual signed reducer,
role and assignment, length `hi-lo`, positive denominator, at least one
eligible positive remote Normal and no self bit. Verify every positive
contributor and all backup requirements. A banned actual source invalidates
the candidate even if the planned primary remains healthy. Never derive
provenance by iterating planned primary ranges alone.

Reject the entire scratch partition on a missing, incomplete, zero, expired
or rejected result. Preflight all entries, record the actual source set and
per-index commitment, and require `ReplaceSelected` to return exactly
`partition_elems` installed scalars. On any mismatch discard that scratch
attempt. **Only then** union the actual reducers and positive contributors
into recovery provenance and call the unchanged `PartitionCoverage::record_round`
once. For each present tensor cycle `g=min(numel,20)` it marks
`round mod g`. Permuting transfer order never changes this mask.

Before promotion recheck all accumulated source identities and their
applicable roles, generation, coverage of every required residue, health
and ADR 011 candidate limits. Bound provenance by the configured recovery
attempt limit times the roster and chunk limits. Exhaustion, later veto
or invalid coverage discards the scratch image. No partial credit for
coverage, unbounded repair loop, checkpoint advertisement or poisoning
accusation from a recovering model.

## 14. Implementation and acceptance gates

Because Agora is pre-release, waves upgrade the single canonical `RunPlan`,
`RunDescriptor`, SPARTA protocol, pipeline routing, and `iroh-docs` store
**in place** — removing superseded pre-release codepaths and updating test
fixtures directly rather than maintaining parallel versioned paths. The
following tests are release requirements. The last column uses the original
review's numbering. The additional gates below use Carbon's numbering.

| Wave | Deliverable | Exit gate | Status |
|---:|---|---|---|
| 1 | Pure local score, unified election, integer allocation, permutation, weighted admission and Partial routing | Different local scores cannot invalidate a structurally valid agreement. Coefficient and coordinate properties hold | **Done** (`6d38064`, `e2bbdba`) |
| 0 | Threat model, operator and trainer custody, single canonical `RunPlan` + `RunDescriptor` (in-place upgrade), clocks, seals, modes and withdrawal; remove temporary legacy score toggle | Canonical framing golden matches, unknown plan fields and mismatched policies/ALPNs rejected before admission, fork and stale-writer fencing, explicit degraded behavior | **Done** (`8a0da9c`) |
| 2 | Canonical contributions and results, signing journal, independent proof verifier and durable local veto | Golden signatures, encoding parity and role separation. No unsafe second signature | **Done** (`44d4eec`, `32d623d`) |
| 3 | Single-namespace 2-bank `iroh-docs` families, normalized ACI projection, pre-insert admission, signed snapshots and permanent vetoes | Live, restarted and late joiners install equivalent sealed state under reordered deliveries and crashes | **Done** |
| 4 | Witness selection, stage reputation, qualified voting and diagnostic trials | Honest promotion under §9 assumptions across all supported sizes. No irreversible audit verdict | Next |
| 5 | Standby routes, Endgame, selection, owner, Observer and recovery integration (replacing old matchmaking/collection/accumulator paths in place) | Deadline and budget safety, one terminal lease outcome, no stale publication and full recovery provenance | Pending |

### Adversarial verification matrix

Run pure property tests, virtual-time deterministic simulations (DST),
real Iroh loopback, persistent restart and Toy model owner tests as indicated.
Fault injection must exercise both success and refusal paths.

| Wave / harness | Scenario | Required observation | Review findings |
|---|---|---|---|
| 0 · fixtures and loopback | Canonical `RunPlan` + `RunDescriptor` framing golden, unknown plan fields, ALPN mismatch and policy changes | Golden digest matches, incompatible plans/policies/ALPNs rejected before admission | P1-10 |
| 0 · schema | Inspect plan, checkpoint and diagnostic surfaces for lifetime, service and scarcity balances | No billing fields, settlement prefixes or economic claims. Preserve the distinction between stage work and unique driver throughput | P0-14, P1-09 |
| 0 · persistent | Clone writer, restart between reserve, sign, journal flush and send, rotate key | Single writer, identical replay or refusal, no selector reuse or inherited authority | P1-10 |
| 0 · DST | Zero, one, two and three anchors, one trainer plus Observer, seed departure, all earned peers decay | Only declared modes start. No circular witnesses or fallback after establishment | P0-04 |
| 0/3 · DST | Two-epoch partition, forged future progress, canceled stages, clock rollback, fork, empty and skipped periods | No unsolicited advance, no unqualified escalation, standing grant continues without new rights, verified catch-up restores same history | P0-02, P0-03 |
| 1 · DST | Different receipt subsets and local chokes, stale cohort hint, refused redirect loop, missing leader | Bounded agreement or retry, no leaked reservations, no credit freeze on rejection | P0-01, P1-01 |
| 1 · properties | Extreme and zero bandwidth, `n=1,3,5,11`, `R=1`, `n<R`, all roster sizes | Exact cover, share bound and stable tie order independent of claims | P1-02 |
| 1 · properties | Oversize declarations, zero baseline, 255 newcomers, missing senders, local reducer contribution | No unchecked add, exact evidence, total newcomer fraction at most one quarter when defined | P0-05 |
| 1 · DST | Choked or busy Partial, failed suffix, pinned fallback, expired service epoch | Existing alternatives, cooldown, rotation and no hedging preserved | P2-05 |
| 1 · DST | Burst of invalid replies after clean service, duplicate failures, cooldown without a completed round | Positive cap, one asymmetric penalty, graylist and probe transitions stay local to the affected service | P1-01, P2-05 |
| 2 · codec and loopback | Raw and compressed frames, Observer FP32 carry of FP24, signed zeros, zero denominator, tail count | Identical semantic bytes and golden signatures, malformed and noncanonical frames rejected | P0-10, P2-01 |
| 2/3 · persistent | Same signer with different roles or agreements, then real split claim, late proof against earlier voter, 2,049 targets | Only same-obligation conflict revokes. Old decisions stable. All targets remain excluded through cache eviction and restart | P0-02, P0-11 |
| 3 · properties | Exhaust small sets and all delivery orders, author/global saturation, slot conflicts, conflicting witness assignments | ACI and absorption, stable winners, no split corroboration or quota multiplication | P0-08 |
| 3 · persistent | Conflicting payloads, deletes, partial blobs, full scan, offline repair, restart at 17, 32 and 100 epochs | Same sealed roles, buckets, votes and exclusions, no invented lifetime balances | P0-02, P1-07 |
| 3 · persistent | Full healthy issuance, tombstones, unknown prefixes, quota pressure, crash at each bank overwrite and checkpoint install, protected GC | Row and byte guards stop unsafe growth, replayable signed head, all live references and revocations intact | P1-05, P1-06 |
| 4 · properties and DST | 2–256 honest trainers, one-step 32-peer synchronization, heterogeneous rates, Full and Partial stages, single chunk | §9 score bounds and rotating trial opportunities, no cross-stage promotion or duplicate points | P0-06, P2-02, P2-03 |
| 4 · DST | Forged or omitted leaf, equal bitmap and sum with different weights or payloads, witness dropout, same selector in two groups | Changed digest, no credit for unsupported claims, deterministic replacements and deduplication | P0-07, P1-05 |
| 4 · numerical | Erroneous verifier, reversed FP24 example, cancellation, subnormals, largest weights, single-coordinate error and short tails | Incomparable inputs distinguished from divergence. Local same-input rejection only, fair retrial | P0-09, P1-03, P1-04 |
| 4 · DST | Ineligible voters crowd a row, quorum zero, banned voter, self vote, sparse corpus, pipeline incident sequence | Eligibility before projection, stable past decisions, current filters respect local limits and window boundaries | P1-08 |
| 5 · DST and loopback | 60 s clock, delayed grants, standby with no primary work, overload, absent backup, duplicate triggers, late primary | Each timeout bounded, no reopening, no leaked routes or leases, exact chunk and byte limits | P0-12, P2-04, P2-06 |
| 5 · DST and owner | Subset sends, one-person backup, complete permitted backup, failed primary, concurrent cancellation | Insufficient set yields missing. One selection per chunk, one credit settlement, no duplicate scatter | P0-12 |
| 5 · Toy and recovery | `pi=[2,0,3,1]`, uneven tail, actual backup later banned, incomplete follower, short tensor cycles | Correct scalar placement and source attribution, no premature coverage or promotion | P0-13 |
| 5 · owner and persistent | SpikeGuard retires a parked apply or active upload, late blocking job, device rollback error | No stale signing, publication or apply. Uncertain generation isolated and recovered | P0-12, P0-13 |

### Additional /3 gates

| Carbon | Adversarial test and pass condition |
|---|---|
| P0-1 | Sweep every boundary at ±2 s with 60 s, 600 s and 24 h deadlines. Simulate a 30-day signer outage, overlapping grants and an immediate veto. No periodic blackout or stale promotion. |
| P0-2 | Wrap the two banks 100 times with churn, offline replicas, malformed/tombstone writes and a revoked invite holder. One router/store, no lost directories, no unauthorized physical growth under the admission hook. |
| P0-3 | Flood 64 adaptive samples and 250 zero or absent joins. Baselines and positive caps unchanged. Exercise zero, partially covered and skipped local settlement. |
| P0-4 | Stall first and last baseline, permute every completion, saturate spool and CPU. One sender window, no idle accumulator, deterministic identical-input results. |
| P0-5 | 250 waiters, short tails, leading-zero keys, absent head, suppression, cooldown and leader changes. Check §9 opportunity counts and independent trial publication. |
| P0-6 | Silence every newcomer and move one baseline above/below the quorum boundary. Exclude Primary, admit only sufficient sets and expire without zero attestations. |
| P0-7 | Interrupt one of three anchors and either Small pin during healing. Exercise mismatched floors and exact residue coverage, then exhaust the recovery deadline. |
| P0-8 | Withhold 16 completed collections and issue 64 further rounds with nine claims each. No cross-selector starvation or duplicate signing. |
| P1-1 | Disconnect the operator, delete an ordinary row, reconnect from a signed head. No operator RPC or invented receipt acknowledgment. |
| P1-2 | Time single strikes and bursts, A/M/L redirects, pre-accept probes and 1,000 pipeline ranks. Healthy routing order unchanged. |
| P1-3 | Same-input bad Primary, unequal input, late diagnosis, dishonest auditor. Only a local verified discrepancy can use the local result, once. |
| P1-4 | Exercise 1, 3 and 65,536 leaves, bad padding/branch, 256 roots, dictionary substitution and power loss before/after the selector reservation. |
| P1-5 | Simultaneous 256-way traffic, eight audits, detached standby, delayed Backup and multi-block Follow. Check per-class permits, all lane peaks, wakeups and cleanup. |
| P1-6 | Corrupt journal, ephemeral disk replacement, swapped layouts and wrong namespace. Never sign twice or resume a partial image on genesis weights. |
| P2-1 | Overfill a row with ineligible and eligible voters, lose quorum after sealing, exhaust shared disk. Enforce the 32-key cap, local precedence and durable exclusions. |
| P2-2 | Compare BLAKE3 and Ed25519 fixtures on raw, compressed and follower paths. Preserve canonical run descriptor and checkpoint hashes. |

Report bounded counters for view lag and forks, refused elections,
local score classes, omitted evidence, trial queue age, cap hits, backup
states and bytes, lease outcomes, row and disk pressure, last durable
checkpoint and revocation backlog. Do not log keys' secret material, raw
model values or training documents. Review operational defaults against
measured latency and capacity before freezing the protocol.
