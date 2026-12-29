# ADR 010 — Persistent iroh-docs and FsStore for long-running Observers

**Accepted & Implemented** · [Backlog item 3](../TODO.md) · Paths relative to `rust/`

**A direct Full Observer can opt into disk storage with `--state-dir`.**
On restart it keeps its pinned peer identity, enforces locally proven bans
and reports attested work even if every other replica is offline. Rebuild
all four in-memory projections before admitting traffic.

Persist organization facts across runs sharing an invite. Restore no
weights, optimizer, stage progress, active leases or frozen checkpoints.
Keep plan verification, model load and optional trusted bootstrap as in
[ADR 007](007-multi-stage-observer.md) and [ADR 008](008-partial-trainers.md).
A stable peer can restart at lower rounds. Use a snapshot pin or stage-round
floors when bootstrapping from it.

## Configuration and ownership

```sh
agora-server observe --run-plan plan.json --join @invite --state-dir /srv/agora/observer-a
```

The equivalent Observer config entry is `{"org_state_dir":"/srv/agora/observer-a"}`.
Omit `--join` to create or resume a seed. Keep state separate from `--out`.

- In [the CLI](../src/cli/mod.rs), add `ObserveArgs.state_dir: Option<PathBuf>`
  and `ObserverFileConfig.org_state_dir`. Resolve with
  `self.state_dir.or(file.org_state_dir)`. Preserve the role guard, bounded
  JSON and `deny_unknown_fields`. Missing or null selects memory. Reject an
  empty or unsafe path. Never infer a directory from a model, plan or environment.
- Carry `ObserverOptions { org_state_dir: Option<PathBuf> }` beside the config
  in `ResolvedObserve`. Follow the [TrainOptions](../src/core/server/runtime.rs)
  pattern. Pass it through [ModelId::observe_with_options](../src/cli/catalog.rs)
  to [ObserverConfig::run_with_options](../src/core/server/observer.rs).
  Keep `validate_observer` and both model branches. Validate the options for
  CLI and library calls before allocation. Keep `observe` and `run` as
  default-options wrappers. Neither public `ObserverConfig` nor
  `TransportOptions` gains a required struct-literal field.
- Give [Transport::bind](../src/net/transport/mod.rs) a private storage
  argument. Only a crate-private Observer constructor can select disk.
  All existing constructors, including `bind_local_with_sentinel`, retain
  fresh keys, `MemStore::new_with_opts`, protected 60 s GC, `Docs::memory()`,
  current startup timing and shutdown. No new filesystem operations in that path.
- Keep `TrainArgs`, trainer/plan `FileConfig` and [worker messages](../src/cli/local.rs)
  unchanged. Clap rejects the flag on `train` (including `--solo`, `--local`,
  `--local-roles` and hidden `--worker`), `plan` and `fetch`. Observer arguments
  reject launcher flags. Trainer JSON rejects the key even for mixed groups.
  Their Observers stay ephemeral. Defer direct trainers until restart rules
  cover their voting, receipt issuance and pipeline service epochs.

## One directory, one writer, one identity

```text
DIR/
  LOCK                 permanent file, exclusive OS lock while open
  manifest.json        version, origin (create or join), namespace_id, peer_id
  endpoint.key         32 raw secret bytes
  seed.key             32 raw Invite.key bytes, creator only
  docs/
    docs.redb          replicas, capabilities and author secrets
    default-author     iroh-docs default author ID
  blobs/
    blobs.db           FsStore metadata, tags and inline data
    data/
    temp/
```

1. Use a dedicated local filesystem under trusted ancestors. Require an
   absolute path without `..` and disjoint from model assets, weights and
   checkpoint output, including aliases. Walk from a trusted directory handle,
   opening **each** component with no-follow semantics. On Unix use
   [descriptor-relative opens](https://man7.org/linux/man-pages/man2/open.2.html)
   (e.g. `rustix::fs::openat`) with directory-only flags for ancestors.
   Reject symlinks including dangling links, unsafe writable ancestors, foreign
   ownership in DIR, special files, multiply linked files and nested mounts.
   Check the entire existing tree under lock before handing paths to iroh.
   Its path-based opens require a private tree that other users cannot replace.
   Fail closed on unsupported filesystems or platforms.
2. Create DIR and subdirectories as `0700` on Unix. Use `0600` from creation
   for keys, lock and manifest, including temporaries. Protect both databases
   as secrets too. Run with a private file-creation mask (`077` on Unix),
   verify modes and reject broader existing access. Never change a running
   process's global umask or silently repair permissions. Keep data and temp
   on the same device.
3. Open or create `LOCK` read/write without truncating or following links.
   Validate its owner, type and permissions on the open descriptor. Take
   [File::try_lock](https://doc.rust-lang.org/std/fs/struct.File.html#method.try_lock)
   before reading secrets or opening either store. Recheck the locked inode.
   Contention and unsupported locks are errors. All Agora openers must
   cooperate. Never unlink the lock, steal it by PID or treat its existence
   as ownership. The cleanup task retains the descriptor through the last
   store close, including cancellation and bind failure.
4. Initialize only if DIR contains nothing except the acquired lock. Stage
   each secret in DIR, write exactly 32 bytes, flush, `sync_all` and install without
   replacement. After initializing and flushing both stores, publish the
   bounded, strict version-1 manifest last by the same method. Encode public
   IDs as 64 lowercase hex digits. [Sync containing directories](https://man7.org/linux/man-pages/man2/fsync.2.html)
   after creation and publication. On reopen, require the complete layout,
   nonempty databases, exact key lengths and a matching manifest (≤ 4 KiB,
   no unknown or duplicate fields) before calling any create-on-open API.
   Treat a partial initialization as a recovery case.

**Keep the EndpointId, renew the incarnation.** Generate the endpoint secret
once with `iroh::SecretKey::generate()`. Restore with `SecretKey::from_bytes`
and `Endpoint::builder(...).secret_key(key)` before bind. Import that same
secret via `Author::from_bytes` on initialization. Verify the stored author,
manifest peer and bound endpoint agree on reopen. Always sign as this author,
independently of `default-author`. Never derive a peer secret from the shared
invite. Protect backups like the keys. Keep secrets out of diagnostics, state
paths, plans and directory records. Preserve the existing explicit seed
invite output.

- **Create(1)** generates `Invite::create()` once. Reconstruct the invite from
  `seed.key` and empty seeds thereafter. Emit a fresh ticket after stage readiness.
  A stable ID does not keep old socket addresses reachable.
- **Join** requires the invite on every launch. Revalidate its current seeds
  and relay scope. Compute `NamespaceSecret::from_bytes` from
  `blake3::derive_key("agora-v4 org-doc-namespace", &invite.key)` exactly as
  [open_org_doc](../src/net/transport/org_doc.rs) does. Compare the derived
  public namespace ID in both modes. Reject changed origin, wrong namespace,
  unexpected replicas, missing author or changed key before import or sync.
  A new run under the same invite is allowed.
- Generate a new random transport incarnation on every bind. Start fresh
  per-incarnation sequences and leases. Existing `bootstrap_from_observer.peer`
  pins still identify this endpoint. A restart grants no additional distinct
  ban vote and preserves other nodes' bans of this ID. Keep Observer voting
  policy unchanged. Observers never cast statistical votes. Peers may need
  the old [stage progress](../src/net/protocol/progress.rs) entry to expire
  (30 s TTL) before accepting a new incarnation.
- For rotation withdraw under the old key, stop the writer, then use a **new
  directory**. Distribute new tickets and update affected pins out of band.
  Never run two copies of an identity or transplant the replica. Only the
  old key can withdraw `observer/<old-peer>` or `pipeline/<old-peer>`.
  Otherwise let them expire. Votes and bans stay tied to that ID.

## Storage adapter

[Cargo.toml](../Cargo.toml) requests `iroh-docs` 0.101.0 and `iroh-blobs`
0.103.0. [Cargo.lock](../Cargo.lock) and the installed registry resolve
0.101.0 and **0.103.1** respectively. Both enable `fs-store` by default.
The [0.103.0 FsStore API](https://docs.rs/iroh-blobs/0.103.0/iroh_blobs/store/fs/struct.FsStore.html)
and the locked implementation support the same construction. Keep this resolution.

| Owner | Contract |
| --- | --- |
| [FsStore](https://docs.rs/crate/iroh-blobs/0.103.0/source/src/store/fs.rs) | `FsStore::load(root).await?` opens or creates `root/blobs.db` with GC disabled. For production use `store::fs::options::Options::new(&root)`, set `options.gc`, then `FsStore::load_with_opts(root.join("blobs.db"), options).await?` with `root = DIR/blobs`. |
| [Docs](https://docs.rs/crate/iroh-docs/0.101.0/source/src/protocol.rs) | Pass the directory as a `PathBuf` to `Docs::persistent(docs_dir).protect_handler(handler).spawn(endpoint.clone(), store.clone(), gossip.clone()).await?`. The builder appends `docs.redb` and `default-author`. |
| Transport | Both blob backends dereference to `iroh_blobs::api::Store`. Share one cloned handle across Docs, `BlobsProtocol::new(&store, None)` and the org driver. Retain explicit shutdown ownership for the persistent store. |

## Startup barrier and reconciliation

Today `bind` spawns the router, `open_org_doc` subscribes then starts sync,
and [run_org_doc](../src/net/transport/org_doc.rs) begins with empty caches.
Its first timer is 500 ms away. `scan_doc` silently returns on query failure
and stops on an item error. Neither a timer nor `SyncFinished` proves local
replay completed.

Split the persistent driver's startup into an awaited local phase and a live
loop. **No external admission, sync, publication, bootstrap or stage joins
until all five families have been replayed.** Bound replay by the configured
startup timeout, honor stop and retain the existing stage readiness budget.

1. **Hydrate offline.** Before binding even the embedded relay, initialize
   `OrgState::new(local, sentinel_cfg.ban_quorum)`, the driver's dedup and
   order caches, and the configured bootstrap pin. Reject a self pin here.
   Open FsStore with GC gated.
   On restart open [iroh_docs::store::Store::persistent](https://docs.rs/crate/iroh-docs/0.101.0/source/src/store/fs.rs)
   on the validated `docs.redb` in a blocking task. Check `list_namespaces`
   for exactly the expected write capability. Confirm `get_author` reconstructs
   the endpoint key and the recorded default author exists.
   Stream `get_many(namespace, Query::all().include_empty())` through a bounded
   channel. Verify namespace, `SignedEntry::verify(&())` and `validate_empty()`
   here because high-level `Doc::get_many` yields `Entry` without signatures.
   Count deletion markers and feed only nonempty `entry()` values to the
   common decoder. Require EOF **and** producer success. Drop the iterator and
   low-level store before opening `Docs::persistent`. A new root starts empty.
2. **Install the projection.** Factor decoding and pure merges out of
   `ingest_entry` and `apply_org_fact`. Fold into private state without network
   effects. Seed the ban watch with the full set before spawning
   [RelayServer](../src/net/relay.rs), initialize the dispatcher with the same
   bans and filter seeds and `MemoryLookup`. Preserve all `enforce_ban`
   revocation, cancellation and watch effects on live transitions. Never wait
   for I/O holding the org mutex.
3. **Open without syncing.** Bind the verified identity, spawn gossip and Docs.
   Import the author and `Capability::Write` only for a new replica. Otherwise
   `docs.open(namespace)` must succeed. Set `DownloadPolicy::NothingExcept`
   with exactly the five prefixes below on every open. Subscribe before
   `start_sync`. Gate the router with the endpoint hooks below.
   Install the hydrated state in `TransportInner`. Give `run_org_doc` the
   **same** caches. First reconcile via `doc.get_many(Query::all())` through
   the shared decoder. Propagate query and item errors. Never use
   `single_latest_per_key`, which collapses distinct authors' votes.
4. **Withdraw obsolete local service.** Before sharing the replica, replace
   prior local serving/online rows with acknowledged offline **values** under
   their original keys, including when serving is now disabled or the new run
   has only one stage. Retain enough old metadata for a valid multi-stage
   withdrawal regardless of changed ticket scope. Set `serving=false` or
   `online=false` with the new incarnation. Clear address, snapshot, fallback
   and capacity as applicable. Send these writes directly from the driver
   before polling its queue to avoid waiting on itself. Continue
   checked sequences from these writes in the normal publishers. Never call
   prefix `del`. Verify a strictly newer `DocOrder` and exact local readback.
   Bound retries on clock rollback and fail startup if the old row still wins.
   Flush initialization writes and commit a new root's manifest before admission.
5. **Go live.** Enable protected GC and peer admission. Start sync with
   filtered non-self candidates, then resolve a one-shot readiness result to
   `bind`. [Docs also adds remembered sync peers](https://docs.rs/crate/iroh-docs/0.101.0/source/src/engine/live.rs).
   Filter at the endpoint too, using Iroh 1.7 `EndpointHooks::before_connect`
   and `after_handshake` backed by the admission flag and ban watch. Do not
   rely on an empty seed list to isolate a restart. Start the normal event
   loop without resubscribing. Await local readiness only, independent of
   remote availability. Cancellation, timeout, worker exit or an error before
   readiness tears down the partially built transport and fails the run.

### Replay and live ingestion

Check prefix, bounded canonical key shape, author and declared size before
retaining metadata or reading bytes. Preserve `MAX_ORG_ENTRY_BYTES` (16 KiB)
and `MAX_PIPELINE_ENTRY_BYTES` (4 KiB). Stream at most the applicable
limit plus one, require exact length and BLAKE3 hash, then reuse
`decode_org_entry_with_order` for postcard validation, trailing-byte rejection,
canonical keys, author/payload binding and ticket identity and scope.
Distinguish invalid remote input from I/O failure in the current `Option` paths.

| Prefix | Replay rule |
| --- | --- |
| `ban/` | [BanTable::observe](../src/net/protocol/sentinel.rs) counts distinct (accuser, target) pairs, including votes by subsequently banned peers. Recompute under today's quorum. Zero retains votes, self remains protected. Never call `accuse` during replay. |
| `receipt/`, `attest/` | Call [WorkLedger](../src/net/protocol/ledger.rs) `observe_receipt` and `observe_attestation` across runs. Preserve first admission, 8,192 receipt and 16,384 attestation limits and lazy ban filtering. A saturated projection uses deterministic author/key scan order and can differ from an earlier live arrival order. |
| `observer/`, `pipeline/` | Feed [ObserverDirectory](../src/net/protocol/observer.rs) and [PipelineDirectory](../src/net/protocol/pipeline_directory.rs). Advance caches only for validated winners by (signed timestamp in µs, content hash). Keep the lowest 512 IDs per directory plus the explicit Observer pin. Track own orders even if projected out. |

Keep replayed directory winners as history. Mark retained orders ineligible
in the adapter until a strictly newer valid publication arrives. Apply this check
to bootstrap selection and commit, lookup updates, sync candidates, stage
seeding and route pins. Replayed addresses cannot override current invite
seeds. Rescans and duplicate events never renew liveness. Preserve the 30 s
wall and monotonic age checks, 5 s future tolerance, run compatibility, bans
and revocation generations. Never infer ownership or retarget a trusted pin
from an old peer's row.

After readiness, [Observer startup](../src/core/server/observer.rs) still
runs [trusted bootstrap](../src/core/server/bootstrap.rs) before stage joins.
Publish the zero-capacity `ContactRole::Observer` contact
only after all stages are ready for S ≥ 2. Advertise serving only after a
new `FrozenArtifact` is promoted. Preserve 10 s refreshes and report
`SnapshotPublished` only after local acknowledgement. If reconciliation
later returns a higher local order from an old incarnation, quarantine it
and reassert current state or withdraw. Never adopt its snapshot.

Retain `InsertRemote`, `ContentReady`, sync completion and periodic repair
scans. Keep pending entries (512), dedup (4,096) and the write channel (512)
bounded. Interleave scan batches with writes, events and shutdown.
Rescan after pending overflow. Surface a lost subscription or persistent
storage failure to the Observer supervisor and close admission.

## Disk budget, GC and recovery

- Pair `ProtectCallbackHandler::new()` with the Docs builder and
  `options.gc = Some(GcConfig { interval: Duration::from_secs(60), add_protected: Some(callback) })`.
  Wrap the paired callback to return `ProtectOutcome::Abort` during startup
  and teardown or on protection failure. Preserve every referenced content
  hash, including entries outside the projected directories or ledger.
  [GC](https://docs.rs/crate/iroh-blobs/0.103.0/source/src/store/gc.rs)
  also marks persistent tags and temporary tags. `Doc::set_bytes` already
  holds a temporary tag through insertion. For separate in-flight operations
  hold `store.tags().temp_tag(hash).await?` through handoff. Avoid permanent
  tags per heartbeat. Never sweep files manually or delete unrelated tags.
- [Boundary stage blobs](../src/net/transport/boundary.rs) are slices of a
  private tempfile. Keep the current two-generation permits and `Arc` reader
  pins through the last transfer. The org blob contains only the advertisement.
  If artifacts ever move to FsStore, pin every component before publication,
  retain through retirement and the last reader, then release only owned tags.
- **Require a hard filesystem quota or a dedicated bounded volume** for DIR
  in production. Size it separately from saves and boundary spools. Prefix
  filtering can start a download before the application checks size. GC
  cannot cap live references, redb allocation, partial downloads or even
  metadata for unknown prefixes. As a second guard, check total usage at
  open and every 10 s, including both databases, data, temp and partials.
  Use the enforced quota or volume capacity as the budget. Fail if it
  cannot be determined. Warn at 80% and stop admission and sync at 90%,
  leaving space to shut down. Also stop at 262,144 document rows including
  deletion markers to bound normal replay memory. Check counts at startup,
  on live scans and before GC. Abort collection on overflow. Report usage,
  row counts, protection failures and last successful scan. Never evict votes.
- Skip and count unknown, oversized or semantically invalid remote entries.
  During live sync, pending content cannot affect state until validated.
  At startup **fail closed** on any missing or partial blob for an otherwise
  admissible entry. Fail on corrupt complete blobs, bad signatures, truncated
  scans or store errors at any time. An interrupted download can therefore
  prevent automatic restart. Surface the failing
  operation and safe identifiers. Never retry with an empty replica, delete a
  database, regenerate a key or silently fall back to memory.
- On quota exhaustion, stop and expand capacity. On corruption, stop the
  writer, preserve the entire root and restore a consistent, private cold
  backup under the same checks. If unrecoverable, explicitly provision a new
  root, rejoin from a trusted replica and re-pin the new ID. Treat lost
  secrets as compromised. A fresh join has no local ban history. Reconciliation
  cannot recover facts missing from every replica.

## Shutdown and durability

Keep [the shared shutdown task](../src/net/transport/mod.rs) and its one
outcome. The 5 s `shutdown()` timeout bounds only the waiter. Observer
cleanup uses `wait_closed()` even after an earlier timeout or cancellation.
Let a supervisor own the directory guard from first open through cleanup.
Keep the driver's weak transport reference to avoid a reference cycle.

1. Stop heartbeats and service admission, await publishers and attempt both
   applicable offline values with the existing 2 s local acknowledgement
   grace. Record failures. Preserve export completion, follower drain and
   reap, owner barrier, final save and stage close. Run cleanup on errors too.
2. Close peer and write admission. Give the persistent driver a drain signal
   independent of root cancellation. Stop resync, finish accepted writes and
   settle replies while consuming events. Count rejected `try_send` and failed
   `FireAndForget` writes. A local merge or enqueue promises no persistence.
   For directory acknowledgements compare `get_exact` against the requested
   bytes' hash and length, validate and apply the winner.
3. Call `doc.leave()`, await `store.sync_db()` for blob metadata, then consume
   `doc.get_many(Query::all().limit(1))` through EOF with error checking.
   In 0.101.0 `snapshot_owned()` flushes pending docs writes on this path.
   Use the same two checks at initialization. There is no `Docs::flush()`.
   Await `doc.close()` and join the worker before router shutdown. The
   [Docs handler](https://docs.rs/crate/iroh-docs/0.101.0/source/src/protocol.rs)
   requests engine shutdown and logs internal errors. Neither local
   acknowledgement nor router success guarantees atomic power-loss durability
   across the two databases.
4. [Router shutdown](https://docs.rs/crate/iroh/1.7.0/source/src/protocol.rs)
   runs protocol shutdown hooks concurrently. The stock
   [BlobsProtocol](https://docs.rs/crate/iroh-blobs/0.103.0/source/src/net_protocol.rs)
   already calls `Store::shutdown`. In persistent mode register an accept-only
   delegate for blobs so the router shuts down Docs and closes connections
   first. Then await `store.sync_db()` and **one** explicit
   `store.shutdown().await`. Before router ownership, invoke the Docs
   shutdown hook directly on rollback. Never race or double-close stores.
   Reserve `wait_idle()` for tests after quiescing writers.
   `ProtectOutcome::Abort` skips one GC pass. It does not stop the loop.
   After confirmed store shutdown only, let the next GC pass observe the
   closed database and exit. Never capture the transport or lock in the callback.
5. Drain tracked tasks and the relay, drop handles, release the lock last,
   then publish the shared result. Attempt every cleanup step and propagate
   observed failures. Cancellation or `Drop` must transfer ownership to
   cleanup. If closure cannot be confirmed, keep the lock until process exit.
   After an abrupt exit, replay only surviving verified document winners.
   Docs is a mutable per-author/key replica. It cannot reconstruct overwritten
   or deleted facts, uncommitted votes or the order of historical admissions.

## Offline acceptance tests

Keep storage behind the production adapter. Preserve [Sans-I/O](../src/net/transport/io.rs)
`Organization`, `ObserverOrg`, `PipelineOrg` and `PeerNet`, protocol machines,
ALPNs, codecs, run identity and [DST virtual time](../src/net/sim.rs).
Use temporary private roots, generated keys, tiny fixtures,
loopback only and bounded waits on observable events. Inject clocks, quotas,
GC intervals and failure points per test.

| Test | Required evidence |
| --- | --- |
| CLI and catalog | Missing/null, JSON only, CLI precedence, duplicate/empty/unsafe arguments, unknown fields, role and launcher exclusions. Old config literals compile. Memory mode creates no state and rebinds with a new ID. |
| Filesystem and identity | Race two **processes** on one root. Exactly one opens the stores. Kill the holder and reacquire the existing lock. Reject symlinked ancestors, root, lock, key, DB and nested blob, hard links, permissive modes, wrong owner, missing/truncated key, partial initialization and wrong manifest. Seed resumes the same namespace. A new address for the same invite key works. Wrong invite, swapped author or origin fails before sync. |
| Real restart on loopback | Run a persistent Observer with real `FsStore` and `Docs::persistent` and two independent memory peers. Replicate two votes against a fourth ID, a matching receipt/attestation pair and both directory families. Await validated convergence, capture credits and orders, shut down and drop **all** peers. Reopen the same root with the same invite and no reachable seed. Pause immediately before `start_sync` and assert same ID, different incarnation, exact votes, enforced ban, watch, credits and retained orders. Release the barrier, join a fresh peer through the Observer and verify old and new facts converge without double counting. |
| Admission and liveness | Pause replay and assert no publication, stage, bootstrap, peer stream or relay admission. Test a banned remembered peer, changed quorum, self protection, pinned ID beyond 512, duplicate and out-of-order events, expiry, future skew and clock rollback. Crash while serving, restart with serving disabled or S=1. Old rows cannot route. New heartbeats restore eligibility. A Toy client bootstraps from the same pin only after a fresh verified snapshot. |
| Validation and repair | Exercise all five prefixes, wrong author/key/ticket/scope, trailing bytes, exact size limits and limit + 1, false lengths, missing/partial blobs, bad hash/signature, damaged redb, mid-stream errors, pending overflow and late `ContentReady`. Assert invalid data cannot advance order or credit. Failed startup releases resources without publishing. |
| GC and limits | Force multiple short GC cycles across replacement and restart. Verify current doc content, tagged data and a retiring boundary reader survive, obsolete untagged data disappears and protection failure skips collection. Inject row/byte pressure and ENOSPC. Check fail-closed behavior and recovery from a cold backup. |
| Shutdown | Cancel the first waiter, race clones, fill the queue and fault each initialization, drain and flush step. Assert one shutdown result, no lock release while writes remain, no leaked tasks or budget, and immediate clean reopen. |

From `rust/` with [LibTorch configured](../README.md#a-two-worker-smoke-run),
keep all existing suites and ignored-test prerequisites intact. Extend
[elastic](../tests/elastic.rs) and [training](../tests/training.rs) under
`test-hooks`. Run the default and feature-enabled suites, including
[simulation](../tests/simulation.rs).

```sh
cargo test --locked --offline
cargo test --locked --offline --features test-hooks -- --test-threads=1
```
