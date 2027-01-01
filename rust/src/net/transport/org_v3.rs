//! Persistent ADR 012 Wave 3 organization replica adapter (`authority3/`, `receipt3/`,
//! `ban3/`, `quarantine3/`, `fraud3/`, `observer/`, `pipeline/`).
//!
//! Uses **one** ADR 010 [`OrgStateGuard`] root, **one** `Docs::persistent`, **one** `FsStore`,
//! **one** unified GC protection callback ([`ProtectCallbackHandler`] + [`ProtectedBlobPins`]),
//! **one** invite-derived namespace, **one** [`Router`] (`SyncGatedDocsProtocol` +
//! `AcceptOnlyBlobsProtocol` + `Gossip` + `AdmissionEndpointHooks`), and the exact 7-prefix
//! [`v3_download_policy`] (ADR 012 §§11.2, 11.3).
//!
//! # Stock `iroh-docs 0.101.0` Admission Boundary
//!
//! Because stock `iroh-docs 0.101.0` validates incoming remote sync/gossip entries through a
//! private hardcoded `Replica::validate_entry` without exposing a custom pre-insert hook,
//! [`PersistentV3Replica`] enforces [`AdmissionGate`] across every local write, offline
//! `docs.redb` verification pass, live/reconciled ingestion, and full repair scan — alerting
//! above [`LEGAL_ROW_ENVELOPE`] (`73,730`), isolating remote sync via [`SyncGatedDocsProtocol`]
//! on unexplained physical row growth, and failing closed at [`MAX_DOC_ROWS`] (`262,144`).
//! Untrusted hostile-writer deployments remain gated on patching the pinned replica validation
//! path as documented in ADR 012 §11.3.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU8, Ordering},
    },
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use futures_util::StreamExt;
use iroh::{
    Endpoint, EndpointAddr, SecretKey,
    address_lookup::memory::MemoryLookup,
    endpoint::{QuicTransportConfig, VarInt, presets},
    protocol::Router,
};
use iroh_blobs::{
    BlobsProtocol, Hash,
    api::blobs::BlobStatus,
    store::{
        GcConfig, ProtectOutcome,
        fs::{FsStore, options::Options as FsStoreOptions},
    },
};
use iroh_docs::{
    Author, AuthorId, Capability, Entry, api::Doc, engine::ProtectCallbackHandler, protocol::Docs,
    store::Query,
};
use iroh_gossip::Gossip;
use tokio::{io::AsyncReadExt, sync::watch, time};

use super::{
    AcceptOnlyBlobsProtocol, AdmissionEndpointHooks, GC_ENABLED, GC_GATED, GC_SHUTTING_DOWN,
    GC_STORE_CLOSED, SyncGatedDocsProtocol, advance_gc_state,
    org_doc::{
        BlobPinGuard, PersistentOrgHealth, PersistentOrgMetrics, ProtectedBlobPins,
        encode_observer_entry, encode_pipeline_entry, flush_docs_and_blobs,
        validate_observer_ticket, validate_pipeline_ticket,
    },
    org_store::{MAX_DOC_ROWS, OfflineDocRow, OrgStateGuard, StateOrigin, derive_namespace_secret},
};
use crate::{
    core::{
        RunPolicy,
        server::custody::{LocalVetoStore, SealedPagedCheckpoint},
    },
    models::spec::Digest,
    net::protocol::{
        PeerId,
        authority::{AuthorityStore, Binding},
        commitment::Proof3,
        doc_projection::{
            AdmissionDecision, AdmissionGate, AuthorityHead3, CheckpointManifest, DocKey3,
            EpochProjection, FactRow3Items, FraudHead3, IndirectBlobKind, IndirectFetchCoordinator,
            MAX_CHECKPOINT_MANIFEST_BYTES, MAX_CHECKPOINT_PAGE_BYTES, PagedCheckpointState,
            PersistedAuthorityState, ProjectionFamily, ReceiptItemRef, ReceiptUnit3,
            SignedBanVote3, SignedFactRow3, SignedQuarantineVote3, VerifiedPagedSnapshot,
            contains_forbidden_secret, encode_fraud_set_blob, record3_digest, v3_download_policy,
        },
        observer::{DocOrder, ObserverDirectory, ObserverFact, ObserverRecordV1, decode_observer},
        pipeline_directory::{
            PipelineDirectory, PipelineFact, PipelineRecordV1, decode_pipeline_record,
        },
    },
};

/// Configuration for opening or initializing a [`PersistentV3Replica`].
pub struct PersistentV3Config {
    /// Absolute private ADR 010 state directory path.
    pub state_dir: PathBuf,
    /// Disjoint paths (`model_dir`, `weights`, `out`) forbidden from overlapping `state_dir`.
    pub forbidden_paths: Vec<PathBuf>,
    /// Create vs Join origin bound into `manifest.json`.
    pub origin: StateOrigin,
    /// 32-byte organization invite key (NEVER written into Docs, manifests, or blobs).
    pub invite_key: [u8; 32],
    /// Optional explicit 32-byte endpoint/author secret key (binds custody signer to endpoint).
    pub endpoint_secret: Option<[u8; 32]>,
    /// Immutable run binding (`org`, `run_id`, `policy_digest`).
    pub binding: Binding,
    /// Immutable validated run policy.
    pub policy: RunPolicy,
    /// Provisioned trusted genesis paged checkpoint snapshot (immutable run origin).
    pub genesis: SealedPagedCheckpoint,
    /// Initial trusted UTC millisecond reading for `ScoreClock`.
    pub initial_utc_ms: u64,
    /// Optional explicit disk quota override in bytes (for deterministic quota testing).
    pub budget_override: Option<u64>,
    /// Protected `FsStore` GC interval.
    pub gc_interval: Duration,
    /// Initial non-banned sync seed addresses.
    pub initial_seeds: Vec<EndpointAddr>,
    /// Optional test flag to inject GC protection aborts.
    #[cfg(feature = "test-hooks")]
    pub inject_protect_abort: Option<Arc<AtomicBool>>,
}

/// Output of a full repair scan & epoch projection pass on [`PersistentV3Replica`].
#[derive(Clone, Debug)]
pub struct RepairProjectionReport {
    /// Total physical rows scanned in `docs.redb` (including unknown and empty/deletion rows).
    pub physical_rows: usize,
    /// Count of unknown/unregistered or empty rows observed during the scan.
    pub unregistered_or_empty_rows: usize,
    /// Projected ACI buckets & quota-free verified `Proof3` union for the requested epoch.
    pub projection: EpochProjection,
    /// Complete verified [`ReceiptUnit3`] blobs recovered for the requested epoch (ready for
    /// read-only [`crate::net::protocol::doc_projection::filter_witness_conflicts`]).
    pub receipt_units: Vec<ReceiptUnit3>,
    /// Number of complete validated `BanVote3` items projected for the requested epoch.
    pub ban_votes: Vec<SignedBanVote3>,
    /// Number of complete validated `QuarantineVote3` items projected for the requested epoch.
    pub quarantine_votes: Vec<SignedQuarantineVote3>,
}

/// Persistent ADR 012 Wave 3 organization replica holding ONE `OrgStateGuard`, ONE
/// `Docs::persistent`, ONE `FsStore`, ONE protection callback, and ONE invite-derived namespace.
pub struct PersistentV3Replica {
    guard: Option<OrgStateGuard>,
    router: Router,
    lookup: MemoryLookup,
    doc: Doc,
    blobs: iroh_blobs::api::Store,
    author_id: AuthorId,
    local_peer: PeerId,
    invite_key: [u8; 32],
    ns_secret_bytes: [u8; 32],
    binding: Binding,
    policy: RunPolicy,
    authority: AuthorityStore,
    persisted_state: PersistedAuthorityState,
    current_paged_state: PagedCheckpointState,
    gate: AdmissionGate,
    fetch_coord: IndirectFetchCoordinator,
    pins: Arc<ProtectedBlobPins>,
    metrics: Arc<PersistentOrgMetrics>,
    admitting: Arc<AtomicBool>,
    gc_state: Arc<AtomicU8>,
    bans_tx: watch::Sender<BTreeSet<PeerId>>,
    observers: ObserverDirectory,
    pipelines: PipelineDirectory,
    last_written_orders: BTreeMap<Vec<u8>, DocOrder>,
    local_receipt_rows: BTreeMap<(u16, u64), Vec<ReceiptItemRef>>,
    local_ban_rows: BTreeMap<(u16, u64), Vec<SignedBanVote3>>,
    local_quarantine_rows: BTreeMap<(u16, u64), Vec<SignedQuarantineVote3>>,
    closed: bool,
}

impl PersistentV3Replica {
    /// Opens or initializes a persistent Wave 3 replica, executing offline verification,
    /// atomic checkpoint restoration, permanent [`LocalVetoStore`] exclusion unioning,
    /// and protected GC gating BEFORE opening network admission (ADR 012 §11.3).
    pub async fn open(
        cfg: PersistentV3Config,
        veto_store: Option<&LocalVetoStore>,
    ) -> Result<Self> {
        cfg.policy.validate()?;
        let ns_secret = derive_namespace_secret(&cfg.invite_key);
        let ns_secret_bytes = ns_secret.to_bytes();
        ensure!(
            *ns_secret.id().as_bytes() == cfg.binding.org,
            "binding.org disagrees with invite-derived namespace ID"
        );
        ensure!(
            cfg.policy.digest()? == cfg.binding.policy_digest,
            "binding.policy_digest disagrees with policy"
        );

        let verified_genesis = VerifiedPagedSnapshot::verify_complete(
            cfg.genesis.head.clone(),
            &cfg.genesis.manifest_bytes,
            &cfg.genesis.pages,
            &cfg.policy,
            cfg.binding,
        )
        .context("verifying provisioned genesis paged snapshot")?;
        ensure!(
            verified_genesis.head.signed_checkpoint.checkpoint.i == 0
                && verified_genesis
                    .head
                    .signed_checkpoint
                    .checkpoint
                    .closed_hours
                    == 0,
            "provisioned genesis checkpoint must have i=0, closed_hours=0"
        );

        let forbidden_refs: Vec<&Path> = cfg.forbidden_paths.iter().map(PathBuf::as_path).collect();
        let guard = OrgStateGuard::open_with_endpoint_secret(
            &cfg.state_dir,
            &forbidden_refs,
            cfg.origin,
            Some(cfg.invite_key),
            cfg.endpoint_secret,
            cfg.budget_override,
        )?;
        let is_new = guard.is_new();
        let local_peer = guard.peer_id();
        let endpoint_secret = guard.endpoint_secret();
        let docs_dir = guard.docs_dir().to_path_buf();
        let blobs_dir = guard.blobs_dir().to_path_buf();

        let metrics = Arc::new(PersistentOrgMetrics::default());
        let (initial_usage, _initial_free) = guard.check_disk_usage_with_free()?;
        metrics.record_disk_usage(initial_usage);
        ensure!(
            !initial_usage.stop_90,
            "persistent v3 state exceeded 90% disk budget at open"
        );

        let pins = Arc::new(ProtectedBlobPins::default());
        let gc_state = Arc::new(AtomicU8::new(GC_GATED));
        let admitting = Arc::new(AtomicBool::new(false));
        let (protect_handler, inner_protect_cb) = ProtectCallbackHandler::new();

        // Single unified FsStore GC protection callback covering BOTH direct iroh-docs hashes
        // AND explicitly tagged indirect hashes (latest 2 snapshots, published units, pending
        // proofs, active readers), aborting on startup/shutdown/failed scans/protection errors!
        let gc_state_cb = gc_state.clone();
        let metrics_cb = metrics.clone();
        let pins_cb = pins.clone();
        #[cfg(feature = "test-hooks")]
        let inject_abort_cb = cfg.inject_protect_abort.clone();
        let gated_protect_cb: iroh_blobs::store::ProtectCb = Arc::new(move |live| {
            let st_before = gc_state_cb.load(Ordering::Acquire);
            let rows = metrics_cb.row_count.load(Ordering::Relaxed);
            let inner_cb = inner_protect_cb.clone();
            let gc_state_inner = gc_state_cb.clone();
            let metrics_inner = metrics_cb.clone();
            let pins_inner = pins_cb.clone();
            #[cfg(feature = "test-hooks")]
            let inject_abort = inject_abort_cb.clone();
            Box::pin(async move {
                match st_before {
                    GC_STORE_CLOSED => ProtectOutcome::Continue,
                    GC_GATED | GC_SHUTTING_DOWN => ProtectOutcome::Abort,
                    _ => {
                        #[cfg(feature = "test-hooks")]
                        if inject_abort
                            .as_ref()
                            .is_some_and(|f| f.load(Ordering::Acquire))
                        {
                            metrics_inner
                                .protect_failures
                                .fetch_add(1, Ordering::Relaxed);
                            return ProtectOutcome::Abort;
                        }
                        if rows >= MAX_DOC_ROWS || metrics_inner.scan_failed.load(Ordering::Acquire)
                        {
                            metrics_inner
                                .protect_failures
                                .fetch_add(1, Ordering::Relaxed);
                            return ProtectOutcome::Abort;
                        }
                        let out = inner_cb(live).await;
                        if matches!(out, ProtectOutcome::Abort) {
                            metrics_inner
                                .protect_failures
                                .fetch_add(1, Ordering::Relaxed);
                            return ProtectOutcome::Abort;
                        }
                        pins_inner.insert_all_into(live);
                        let st_after = gc_state_inner.load(Ordering::Acquire);
                        if st_after == GC_SHUTTING_DOWN
                            || st_after == GC_GATED
                            || metrics_inner.scan_failed.load(Ordering::Acquire)
                            || metrics_inner.row_count.load(Ordering::Relaxed) >= MAX_DOC_ROWS
                            || live.len() >= MAX_DOC_ROWS
                        {
                            return ProtectOutcome::Abort;
                        }
                        metrics_inner.gc_cycles.fetch_add(1, Ordering::Release);
                        ProtectOutcome::Continue
                    }
                }
            })
        });

        let mut fs_opts = FsStoreOptions::new(&blobs_dir);
        fs_opts.inline.max_data_inlined = 65_536;
        fs_opts.inline.max_outboard_inlined = 65_536;
        fs_opts.gc = Some(GcConfig {
            interval: cfg.gc_interval,
            add_protected: Some(gated_protect_cb),
        });
        let blobs_fs = FsStore::load_with_opts(blobs_dir.join("blobs.db"), fs_opts)
            .await
            .context("loading persistent v3 FsStore")?;
        let blobs: iroh_blobs::api::Store = (*blobs_fs).clone();

        let mut authority = AuthorityStore::new_paged(
            cfg.binding,
            cfg.policy.clone(),
            verified_genesis.to_authority_snapshot(vec![]),
            verified_genesis.manifest_state_root,
            cfg.initial_utc_ms,
        )
        .map_err(|e| anyhow::anyhow!("initializing genesis AuthorityStore: {e}"))?;
        let mut gate = AdmissionGate::new(cfg.policy.operator_key, cfg.policy.stages.len() as u16)?;
        gate.apply_verified_view(&verified_genesis.state.signed_view.view)?;

        let mut observers = ObserverDirectory::default();
        let mut pipelines = PipelineDirectory::default();
        let mut last_written_orders: BTreeMap<Vec<u8>, DocOrder> = BTreeMap::new();

        // Phase 1: Offline initialization or recovery BEFORE opening Docs::persistent or sockets!
        let (persisted_state, current_paged_state) = if is_new {
            guard.init_fresh_docs_author()?;
            // Pin & store genesis manifest and pages in FsStore before installing authority.state.
            let gen_hashes: Vec<Hash> = verified_genesis
                .pinned_blob_hashes()
                .into_iter()
                .map(Hash::from_bytes)
                .collect();
            pins.install_snapshots(gen_hashes, None);
            store_blob_temp_pinned(
                &blobs,
                &cfg.genesis.manifest_bytes,
                &cfg.invite_key,
                &ns_secret_bytes,
            )
            .await?;
            for page in &cfg.genesis.pages {
                store_blob_temp_pinned(&blobs, page, &cfg.invite_key, &ns_secret_bytes).await?;
            }
            blobs.sync_db().await.context("syncing genesis blobs")?;

            let ps = PersistedAuthorityState {
                last_trusted_utc_ms: cfg.initial_utc_ms,
                current: (cfg.genesis.head.clone(), cfg.genesis.manifest.clone()),
                previous: None,
            };
            guard.install_authority_state(&ps.encode_bytes(cfg.binding)?)?;
            authority
                .observe_time(Some(cfg.initial_utc_ms), Duration::ZERO)
                .map_err(|e| anyhow::anyhow!("setting initial clock: {e}"))?;
            (ps, verified_genesis.state)
        } else {
            // Reopen: load & verify atomic authority.state (and clean stale .tmp.authority.state.*).
            let raw_state = guard
                .load_authority_state()?
                .context("missing persisted authority.state on reopened v3 state dir")?;
            let ps = PersistedAuthorityState::decode_verified(&raw_state, &cfg.policy, cfg.binding)
                .context("verifying persisted authority.state")?;

            let effective_utc = cfg.initial_utc_ms.max(ps.last_trusted_utc_ms);
            authority
                .observe_time(Some(effective_utc), Duration::ZERO)
                .map_err(|e| anyhow::anyhow!("observing persisted UTC floor: {e}"))?;

            // Reassemble & verify previous (if present) and current complete snapshots from FsStore!
            let prev_hashes = if let Some((ref ph, ref pm)) = ps.previous {
                let prev_snap = load_verified_snapshot_from_blobs(
                    &blobs,
                    ph.clone(),
                    pm,
                    &cfg.policy,
                    cfg.binding,
                )
                .await
                .context("verifying persisted previous snapshot blobs on restart")?;
                if ph.signed_checkpoint.checkpoint.i > 0 {
                    authority
                        .catch_up_paged(
                            prev_snap.to_authority_snapshot(vec![]),
                            prev_snap.manifest_state_root,
                        )
                        .map_err(|e| anyhow::anyhow!("restoring previous snapshot: {e}"))?;
                    gate.apply_verified_view(&prev_snap.state.signed_view.view)?;
                }
                Some(
                    prev_snap
                        .pinned_blob_hashes()
                        .into_iter()
                        .map(Hash::from_bytes)
                        .collect(),
                )
            } else {
                None
            };

            let cur_snap = load_verified_snapshot_from_blobs(
                &blobs,
                ps.current.0.clone(),
                &ps.current.1,
                &cfg.policy,
                cfg.binding,
            )
            .await
            .context("verifying persisted current snapshot blobs on restart")?;
            let cur_hashes: Vec<Hash> = cur_snap
                .pinned_blob_hashes()
                .into_iter()
                .map(Hash::from_bytes)
                .collect();
            pins.install_snapshots(cur_hashes, prev_hashes);

            if cur_snap.head.signed_checkpoint.checkpoint.i > authority.head().seal.checkpoint.i {
                let res = if cur_snap.head.signed_checkpoint.checkpoint.i
                    == authority.head().seal.checkpoint.i + 1
                {
                    authority.install_paged(
                        cur_snap.to_authority_snapshot(vec![]),
                        cur_snap.manifest_state_root,
                    )
                } else {
                    authority.catch_up_paged(
                        cur_snap.to_authority_snapshot(vec![]),
                        cur_snap.manifest_state_root,
                    )
                };
                res.map_err(|e| anyhow::anyhow!("restoring current snapshot: {e}"))?;
            }
            gate.apply_verified_view(&cur_snap.state.signed_view.view)?;

            // Stream offline docs.redb verification (SignedEntry::verify, physical row count,
            // AdmissionGate envelope check, and directory preservation!).
            let mut offline = guard.stream_docs_offline()?;
            let mut total_rows = 0usize;
            let mut unregistered_rows = 0usize;
            let mut fold_err: Option<anyhow::Error> = None;
            while let Some(item) = offline.next_row().await {
                match item {
                    Ok(OfflineDocRow::DeletionMarker) => {
                        total_rows += 1;
                        unregistered_rows += 1;
                        if total_rows >= MAX_DOC_ROWS {
                            fold_err = Some(anyhow::anyhow!(
                                "persisted v3 docs reached MAX_DOC_ROWS ({MAX_DOC_ROWS})"
                            ));
                            break;
                        }
                    }
                    Ok(OfflineDocRow::Entry(entry)) => {
                        total_rows += 1;
                        if total_rows >= MAX_DOC_ROWS {
                            fold_err = Some(anyhow::anyhow!(
                                "persisted v3 docs reached MAX_DOC_ROWS ({MAX_DOC_ROWS})"
                            ));
                            break;
                        }
                        let author = *entry.author().as_bytes();
                        let decision = gate.admit_and_record(
                            author,
                            entry.key(),
                            entry.content_len(),
                            entry.is_empty(),
                        );
                        if decision != AdmissionDecision::Admit {
                            unregistered_rows += 1;
                            metrics.skipped_invalid.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        if author == local_peer {
                            let ord = DocOrder {
                                timestamp_us: entry.timestamp(),
                                content_hash: *entry.content_hash().as_bytes(),
                            };
                            last_written_orders
                                .entry(entry.key().to_vec())
                                .and_modify(|prev| {
                                    if ord > *prev {
                                        *prev = ord;
                                    }
                                })
                                .or_insert(ord);
                        }
                        if let Ok(key3) = DocKey3::parse(entry.key()) {
                            match key3 {
                                DocKey3::Observer { .. } => {
                                    if let Ok(bytes) = read_local_blob_exact(
                                        &blobs,
                                        entry.content_hash(),
                                        entry.content_len(),
                                        key3.max_value_bytes() as u64,
                                    )
                                    .await
                                        && let Ok(rec) = decode_observer(&bytes)
                                        && rec.peer == author
                                        && rec.run_id == cfg.binding.run_id
                                        && validate_observer_ticket(&rec, false).is_ok()
                                    {
                                        observers.observe_at(
                                            ObserverFact {
                                                order: DocOrder {
                                                    timestamp_us: entry.timestamp(),
                                                    content_hash: *entry.content_hash().as_bytes(),
                                                },
                                                record: rec,
                                            },
                                            None,
                                        );
                                    }
                                }
                                DocKey3::Pipeline { .. } => {
                                    if let Ok(bytes) = read_local_blob_exact(
                                        &blobs,
                                        entry.content_hash(),
                                        entry.content_len(),
                                        key3.max_value_bytes() as u64,
                                    )
                                    .await
                                        && let Ok(rec) = decode_pipeline_record(&bytes)
                                        && rec.peer == author
                                        && rec.run_id == cfg.binding.run_id
                                        && validate_pipeline_ticket(&rec, false).is_ok()
                                    {
                                        let _ = pipelines.observe_at_with_invalidated(
                                            PipelineFact {
                                                order: DocOrder {
                                                    timestamp_us: entry.timestamp(),
                                                    content_hash: *entry.content_hash().as_bytes(),
                                                },
                                                record: rec,
                                            },
                                            None,
                                        );
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    Err(e) => {
                        fold_err = Some(e);
                        break;
                    }
                }
            }
            let prod_res = offline.finish(fold_err.is_some()).await;
            if let Some(err) = fold_err {
                let _ = blobs.shutdown().await;
                return Err(err);
            }
            if let Err(err) = prod_res {
                let _ = blobs.shutdown().await;
                return Err(err);
            }
            gate.observe_physical_row_scan(total_rows, unregistered_rows);
            metrics.record_row_count(total_rows);
            if gate.envelope_alert() {
                metrics.envelope_alert.store(true, Ordering::Release);
            }
            if gate.sync_isolated() {
                metrics.sync_isolated.store(true, Ordering::Release);
            }
            if gate.hard_stopped() {
                let _ = blobs.shutdown().await;
                bail!(
                    "persistent v3 docs reached hard row ceiling ({total_rows} >= {MAX_DOC_ROWS})"
                );
            }
            (ps, cur_snap.state)
        };

        // Phase 2: Union permanent LocalVetoStore + sealed exclusions BEFORE opening service!
        if let Some(vs) = veto_store {
            vs.sync_authority(&mut authority);
        }
        let mut initial_bans: BTreeSet<PeerId> = authority.head().grant.view.exclusions.clone();
        initial_bans.extend(authority.vetoes().iter().copied());
        for &banned in &initial_bans {
            gate.install_local_veto(banned);
            observers.bump_revocation(banned);
            pipelines.bump_revocation(banned);
        }
        let (bans_tx, bans_rx) = watch::channel(initial_bans.clone());

        // Phase 3: Bind ONE Endpoint, ONE Gossip, ONE Docs::persistent, ONE Router!
        let filtered_seeds: Vec<EndpointAddr> = cfg
            .initial_seeds
            .into_iter()
            .filter(|a| *a.id.as_bytes() != local_peer && !initial_bans.contains(a.id.as_bytes()))
            .collect();
        let lookup = MemoryLookup::from_endpoint_info(filtered_seeds.clone());
        let quic_cfg = QuicTransportConfig::builder()
            .stream_receive_window(VarInt::from_u32(256 * 1024))
            .receive_window(VarInt::from_u32(1 << 20))
            .send_window(1 << 20)
            .build();
        let endpoint = Endpoint::builder(presets::Minimal)
            .clear_ip_transports()
            .bind_addr("127.0.0.1:0")?
            .secret_key(SecretKey::from_bytes(&endpoint_secret))
            .hooks(AdmissionEndpointHooks {
                admitting: admitting.clone(),
                bans: bans_rx,
            })
            .transport_config(quic_cfg)
            .address_lookup(lookup.clone())
            .bind()
            .await?;
        ensure!(
            *endpoint.id().as_bytes() == local_peer,
            "bound v3 endpoint ID disagrees with persisted endpoint.key"
        );

        let gossip = Gossip::builder().spawn(endpoint.clone());
        let docs = Docs::persistent(docs_dir)
            .protect_handler(protect_handler)
            .spawn(endpoint.clone(), blobs.clone(), gossip.clone())
            .await
            .context("spawning Docs::persistent for v3")?;

        let router = Router::builder(endpoint)
            .accept(
                iroh_blobs::ALPN,
                AcceptOnlyBlobsProtocol(BlobsProtocol::new(&blobs, None)),
            )
            .accept(iroh_gossip::ALPN, gossip.clone())
            .accept(
                iroh_docs::ALPN,
                SyncGatedDocsProtocol {
                    docs: docs.clone(),
                    admitting: admitting.clone(),
                    sync_isolated: metrics.sync_isolated.clone(),
                },
            )
            .spawn();

        let author = Author::from_bytes(&endpoint_secret);
        let author_id = author.id();
        let doc = if is_new {
            docs.author_import(author).await?;
            docs.import_namespace(Capability::Write(ns_secret)).await?
        } else {
            docs.open(guard.namespace_id())
                .await?
                .context("persisted v3 org namespace missing when opening Docs::persistent")?
        };
        // Install exact 7-prefix canonical /3 DownloadPolicy::NothingExcept!
        doc.set_download_policy(v3_download_policy()).await?;
        flush_docs_and_blobs(&doc, &blobs).await?;
        if is_new {
            guard.commit_manifest()?;
        }

        let (usage, free_bytes) = guard.check_disk_usage_with_free()?;
        metrics.record_disk_usage(usage);
        ensure!(
            !usage.stop_90,
            "persistent v3 state exceeded 90% disk budget after init"
        );
        let fetch_coord =
            IndirectFetchCoordinator::new(usage.used_bytes, usage.budget_bytes, free_bytes);

        // Phase 4: Open protected GC and admission (keeping sync isolated if envelope tripped).
        // Always call `doc.start_sync(filtered_seeds)` even when `filtered_seeds` is empty so
        // `iroh-docs` opens the namespace for inbound sync requests (matches `org_doc.rs`).
        advance_gc_state(&gc_state, GC_ENABLED);
        if !metrics.sync_isolated.load(Ordering::Acquire) {
            admitting.store(true, Ordering::Release);
            doc.start_sync(filtered_seeds).await?;
        } else {
            admitting.store(true, Ordering::Release);
        }

        Ok(Self {
            guard: Some(guard),
            router,
            lookup,
            doc,
            blobs,
            author_id,
            local_peer,
            invite_key: cfg.invite_key,
            ns_secret_bytes,
            binding: cfg.binding,
            policy: cfg.policy,
            authority,
            persisted_state,
            current_paged_state,
            gate,
            fetch_coord,
            pins,
            metrics,
            admitting,
            gc_state,
            bans_tx,
            observers,
            pipelines,
            last_written_orders,
            local_receipt_rows: BTreeMap::new(),
            local_ban_rows: BTreeMap::new(),
            local_quarantine_rows: BTreeMap::new(),
            closed: false,
        })
    }

    /// Returns this node's stable public identity (endpoint == Docs author == signer).
    pub const fn peer_id(&self) -> PeerId {
        self.local_peer
    }

    /// Current loopback/endpoint address for syncing with peers.
    pub fn address(&self) -> EndpointAddr {
        self.router.endpoint().addr()
    }

    /// Current verified [`AuthorityStore`].
    pub fn authority(&self) -> &AuthorityStore {
        &self.authority
    }

    /// Current verified [`PagedCheckpointState`] recovered from the latest installed checkpoint.
    pub fn current_paged_state(&self) -> &PagedCheckpointState {
        &self.current_paged_state
    }

    /// Current [`PersistedAuthorityState`] (latest 2 complete signed snapshots).
    pub fn persisted_authority_state(&self) -> &PersistedAuthorityState {
        &self.persisted_state
    }

    /// Current [`AdmissionGate`].
    pub fn admission_gate(&self) -> &AdmissionGate {
        &self.gate
    }

    /// Current [`IndirectFetchCoordinator`].
    pub fn fetch_coordinator(&self) -> &IndirectFetchCoordinator {
        &self.fetch_coord
    }

    /// Current preserved `observer/<p>` directory.
    pub fn observer_directory(&self) -> &ObserverDirectory {
        &self.observers
    }

    /// Current preserved `pipeline/<p>` directory.
    pub fn pipeline_directory(&self) -> &PipelineDirectory {
        &self.pipelines
    }

    /// Current operational health snapshot (rows, disk pressure, GC cycles, envelope/isolation).
    pub fn health(&self) -> PersistentOrgHealth {
        self.metrics
            .snapshot(self.admitting.load(Ordering::Acquire))
    }

    /// Number of distinct explicitly pinned indirect blob hashes protected from GC.
    pub fn pinned_indirect_blob_count(&self) -> usize {
        self.pins.distinct_pinned_count()
    }

    /// Advances trusted time on the local [`AuthorityStore`].
    pub fn observe_time(&mut self, utc: Option<u64>, mono: Duration) -> Result<()> {
        self.authority
            .observe_time(utc, mono)
            .map_err(|e| anyhow::anyhow!("AuthorityStore observe_time failed: {e}"))
    }

    /// Immediately enforces a permanent local veto (e.g., from a verified [`Proof3`]) across
    /// `AuthorityStore`, `AdmissionGate`, directories, and endpoint `AdmissionEndpointHooks`.
    pub fn install_local_veto(&mut self, target: PeerId) {
        self.authority.install_local_veto(target);
        self.gate.install_local_veto(target);
        self.observers.bump_revocation(target);
        self.pipelines.bump_revocation(target);
        self.bans_tx.send_modify(|set| {
            set.insert(target);
        });
    }

    /// Checks disk usage and free headroom, updating metrics and stopping admission/sync at 90%
    /// or free-space floor WITHOUT deleting store files, vetoes, or directories (§11.3).
    pub fn check_disk_quota(&mut self) -> Result<bool> {
        let guard = self.guard.as_ref().context("replica already shut down")?;
        let (usage, free_bytes) = guard.check_disk_usage_with_free()?;
        self.metrics.record_disk_usage(usage);
        let status =
            self.fetch_coord
                .update_disk_status(usage.used_bytes, usage.budget_bytes, free_bytes);
        if status.stop_90 || usage.stop_90 {
            self.admitting.store(false, Ordering::Release);
            self.metrics.sync_isolated.store(true, Ordering::Release);
            return Ok(false);
        }
        Ok(true)
    }

    /// Registers non-banned peer addresses and triggers `iroh-docs` set-reconciliation sync
    /// unless sync is isolated or admission is closed.
    pub async fn start_sync_with(&mut self, peers: Vec<EndpointAddr>) -> Result<()> {
        ensure!(
            self.admitting.load(Ordering::Acquire)
                && !self.metrics.sync_isolated.load(Ordering::Acquire),
            "sync is isolated or admission closed"
        );
        let bans = self.bans_tx.borrow().clone();
        let filtered: Vec<EndpointAddr> = peers
            .into_iter()
            .filter(|a| *a.id.as_bytes() != self.local_peer && !bans.contains(a.id.as_bytes()))
            .collect();
        for a in &filtered {
            self.lookup.set_endpoint_info(a.clone());
        }
        if !filtered.is_empty() {
            self.doc.start_sync(filtered).await?;
        }
        Ok(())
    }

    /// Publishes an operator-sealed paged checkpoint (`SealedPagedCheckpoint`):
    /// 1. Verifies no invite or `NamespaceSecret` leaks into head, manifest, or pages.
    /// 2. Pins manifest & pages in `ProtectedBlobPins`, writes them to `FsStore`, syncs, and
    ///    rereads + self-verifies the complete snapshot BEFORE publishing `authority3/<b>`.
    /// 3. Publishes `authority3/<b>` serially with read-back winner verification.
    /// 4. Atomically installs `authority.state` locally (retaining latest 2 complete snapshots)
    ///    and compacts ONLY covered published unit pins (§11.3).
    pub async fn publish_checkpoint(&mut self, sealed: &SealedPagedCheckpoint) -> Result<()> {
        ensure!(
            self.local_peer == self.policy.operator_key,
            "only the dedicated pinned operator may publish authority3/<b>"
        );
        let head_bytes = sealed.head.to_bytes();
        self.check_no_secret_leak(&head_bytes)?;
        self.check_no_secret_leak(&sealed.manifest_bytes)?;
        for page in &sealed.pages {
            self.check_no_secret_leak(page)?;
        }

        // Pin staged snapshot hashes BEFORE writing to FsStore so GC cannot race!
        let mut staged_hashes = Vec::with_capacity(1 + sealed.manifest.pages.len());
        staged_hashes.push(Hash::from_bytes(sealed.head.manifest_hash));
        for p in &sealed.manifest.pages {
            staged_hashes.push(Hash::from_bytes(p.blob_hash));
        }
        self.pins.set_staged_snapshot(staged_hashes);

        let write_res: Result<VerifiedPagedSnapshot> = async {
            store_blob_temp_pinned(
                &self.blobs,
                &sealed.manifest_bytes,
                &self.invite_key,
                &self.ns_secret_bytes,
            )
            .await?;
            for page in &sealed.pages {
                store_blob_temp_pinned(&self.blobs, page, &self.invite_key, &self.ns_secret_bytes)
                    .await?;
            }
            self.blobs
                .sync_db()
                .await
                .context("syncing checkpoint blobs")?;
            // Reread and self-verify complete snapshot from FsStore BEFORE publication (§11.3)!
            load_verified_snapshot_from_blobs(
                &self.blobs,
                sealed.head.clone(),
                &sealed.manifest,
                &self.policy,
                self.binding,
            )
            .await
        }
        .await;

        let verified = match write_res {
            Ok(v) => v,
            Err(e) => {
                self.pins.clear_staged_snapshot();
                return Err(e);
            }
        };

        let key = sealed.head.doc_key().to_bytes();
        if let Err(e) = self.write_admitted_row(&key, &head_bytes).await {
            self.pins.clear_staged_snapshot();
            return Err(e);
        }
        flush_docs_and_blobs(&self.doc, &self.blobs).await?;
        self.install_verified_snapshot(verified, None)
    }

    /// Scans `authority3/0` and `authority3/1` authored by the pinned operator, fetches the
    /// manifest and pages of any newer verified head through [`IndirectFetchCoordinator`],
    /// installs it atomically into [`AuthorityStore`] and `authority.state`, retains the latest
    /// 2 complete snapshots in the blob protection pin set, unions permanent exclusions, and
    /// updates [`AdmissionGate`] (returning `true` if a newer checkpoint was installed).
    pub async fn sync_and_install_checkpoint(
        &mut self,
        source_peers: &[EndpointAddr],
        veto_store: Option<&mut LocalVetoStore>,
    ) -> Result<bool> {
        let op_author = AuthorId::from(self.policy.operator_key);
        let mut best_head: Option<AuthorityHead3> = None;
        for bank in 0..=1u8 {
            let key = DocKey3::Authority { bank }.to_bytes();
            let Some(entry) = self.doc.get_exact(op_author, key, false).await? else {
                continue;
            };
            if entry.is_empty() || entry.content_len() == 0 {
                continue;
            }
            let Ok(bytes) = read_local_blob_exact(
                &self.blobs,
                entry.content_hash(),
                entry.content_len(),
                DocKey3::Authority { bank }.max_value_bytes() as u64,
            )
            .await
            else {
                continue;
            };
            let head =
                AuthorityHead3::decode_verified(&bytes, &self.policy, self.binding, Some(bank))?;
            if best_head.as_ref().is_none_or(|b| {
                head.signed_checkpoint.checkpoint.i > b.signed_checkpoint.checkpoint.i
            }) {
                best_head = Some(head);
            }
        }

        let Some(head) = best_head else {
            return Ok(false);
        };
        let cur_i = self.authority.head().seal.checkpoint.i;
        let cur_digest = self.authority.head().seal.checkpoint.digest();
        let cand_digest = head.signed_checkpoint.checkpoint.digest();
        if cand_digest == cur_digest || head.signed_checkpoint.checkpoint.i < cur_i {
            return Ok(false);
        }

        // Fetch manifest + pages through bounded IndirectFetchCoordinator with active-reader pins.
        let manifest_hash = Hash::from_bytes(head.manifest_hash);
        let _man_reader = self.pins.pin_active_reader(manifest_hash);
        let manifest_bytes = self
            .fetch_indirect_blob(
                head.manifest_hash,
                u64::from(head.manifest_len),
                IndirectBlobKind::CheckpointManifest,
                source_peers,
            )
            .await
            .context("fetching checkpoint manifest blob")?;
        let manifest = CheckpointManifest::decode_bytes(&manifest_bytes)?;
        ensure!(
            manifest.state_root()? == head.signed_checkpoint.checkpoint.state_root,
            "fetched checkpoint manifest state_root mismatch"
        );

        // Pin all staged snapshot blobs BEFORE fetching pages so GC cannot evict completed pages!
        let mut staged_hashes = Vec::with_capacity(1 + manifest.pages.len());
        staged_hashes.push(manifest_hash);
        for p in &manifest.pages {
            staged_hashes.push(Hash::from_bytes(p.blob_hash));
        }
        self.pins.set_staged_snapshot(staged_hashes);

        let fetch_pages_res: Result<Vec<Vec<u8>>> = async {
            let mut pages = Vec::with_capacity(manifest.pages.len());
            for pref in &manifest.pages {
                let ph = Hash::from_bytes(pref.blob_hash);
                let _page_reader = self.pins.pin_active_reader(ph);
                let page = self
                    .fetch_indirect_blob(
                        pref.blob_hash,
                        u64::from(pref.length),
                        IndirectBlobKind::CheckpointPage,
                        source_peers,
                    )
                    .await?;
                pages.push(page);
            }
            Ok(pages)
        }
        .await;

        let pages = match fetch_pages_res {
            Ok(p) => p,
            Err(e) => {
                // Partial/failed download NEVER replaces a good head!
                self.pins.clear_staged_snapshot();
                return Err(e);
            }
        };

        let verified = match VerifiedPagedSnapshot::verify_complete(
            head,
            &manifest_bytes,
            &pages,
            &self.policy,
            self.binding,
        ) {
            Ok(v) => v,
            Err(e) => {
                self.pins.clear_staged_snapshot();
                return Err(e);
            }
        };

        self.blobs.sync_db().await?;
        let unblocked = self.install_verified_snapshot_inner(verified, veto_store)?;
        if unblocked
            && !source_peers.is_empty()
            && !self.metrics.sync_isolated.load(Ordering::Acquire)
        {
            let _ = self.start_sync_with(source_peers.to_vec()).await;
        }
        Ok(true)
    }

    fn install_verified_snapshot(
        &mut self,
        verified: VerifiedPagedSnapshot,
        veto_store: Option<&mut LocalVetoStore>,
    ) -> Result<()> {
        let _ = self.install_verified_snapshot_inner(verified, veto_store)?;
        Ok(())
    }

    fn install_verified_snapshot_inner(
        &mut self,
        verified: VerifiedPagedSnapshot,
        veto_store: Option<&mut LocalVetoStore>,
    ) -> Result<bool> {
        let next_i = verified.head.signed_checkpoint.checkpoint.i;
        let cur_i = self.authority.head().seal.checkpoint.i;
        if next_i > cur_i {
            let res = if next_i == cur_i + 1 {
                self.authority.install_paged(
                    verified.to_authority_snapshot(vec![]),
                    verified.manifest_state_root,
                )
            } else {
                self.authority.catch_up_paged(
                    verified.to_authority_snapshot(vec![]),
                    verified.manifest_state_root,
                )
            };
            res.map_err(|e| anyhow::anyhow!("AuthorityStore checkpoint install failed: {e}"))?;
        }

        // Union permanent Proof3s & exclusions into LocalVetoStore, AuthorityStore, Gate, bans.
        // Always propagate durable LocalVetoStore persistence/capacity failures fail-closed (§8.2).
        let mut newly_excluded = verified.state.signed_view.view.exclusions.clone();
        let mut verified_proofs = Vec::with_capacity(verified.state.proofs.len());
        for proof in &verified.state.proofs {
            let vp = proof.verify(&self.binding.org, &self.binding.run_id)?;
            newly_excluded.insert(vp.target);
            verified_proofs.push((proof, vp));
        }
        for &ex in &newly_excluded {
            self.authority.install_local_veto(ex);
            self.gate.install_local_veto(ex);
            self.observers.bump_revocation(ex);
            self.pipelines.bump_revocation(ex);
        }
        self.bans_tx.send_modify(|set| {
            set.extend(&newly_excluded);
            set.extend(self.authority.vetoes().iter().copied());
        });
        if let Some(vs) = veto_store {
            for (proof, vp) in &verified_proofs {
                vs.record_proof(proof, true)?;
                vs.mark_checkpoint_published(vp.target, vp.proof_id, next_i)?;
            }
            vs.sync_authority(&mut self.authority);
        }

        let unblocked = self
            .gate
            .apply_verified_view(&verified.state.signed_view.view)?;

        // Atomically persist latest 2 complete signed snapshots in authority.state!
        let prev_slot = if next_i
            > self
                .persisted_state
                .current
                .0
                .signed_checkpoint
                .checkpoint
                .i
        {
            Some(self.persisted_state.current.clone())
        } else {
            self.persisted_state.previous.clone()
        };
        let next_persisted = PersistedAuthorityState {
            last_trusted_utc_ms: self.authority.clock().last_trusted_utc_ms(),
            current: (verified.head.clone(), verified.manifest.clone()),
            previous: prev_slot,
        };
        let guard = self.guard.as_ref().context("replica already shut down")?;
        guard.install_authority_state(&next_persisted.encode_bytes(self.binding)?)?;

        // Update GC pins to retain strictly the latest 2 complete snapshots and compact ONLY
        // covered published unit pins (never clearing observer/ or pipeline/)!
        let cur_hashes: Vec<Hash> = verified
            .pinned_blob_hashes()
            .into_iter()
            .map(Hash::from_bytes)
            .collect();
        let prev_hashes = next_persisted.previous.as_ref().map(|(ph, pm)| {
            let mut v = Vec::with_capacity(1 + pm.pages.len());
            v.push(Hash::from_bytes(ph.manifest_hash));
            for p in &pm.pages {
                v.push(Hash::from_bytes(p.blob_hash));
            }
            v
        });
        self.pins.install_snapshots(cur_hashes, prev_hashes);
        let closed_hours = verified.head.signed_checkpoint.checkpoint.closed_hours;
        self.pins.compact_covered_units(closed_hours);
        self.local_receipt_rows
            .retain(|&(_, e), _| e >= closed_hours);
        self.local_ban_rows.retain(|&(_, e), _| e >= closed_hours);
        self.local_quarantine_rows
            .retain(|&(_, e), _| e >= closed_hours);

        self.persisted_state = next_persisted;
        self.current_paged_state = verified.state;
        Ok(unblocked)
    }

    /// Pins and stores a complete corroborated [`ReceiptUnit3`] blob in `FsStore` BEFORE
    /// announcing it in the cumulative signed `receipt3/<ss>/<b>` row (§11.2).
    pub async fn publish_receipt_unit(
        &mut self,
        unit: &ReceiptUnit3,
        signer: &SecretKey,
        abandon_unsealed: bool,
    ) -> Result<ReceiptItemRef> {
        ensure!(
            *signer.public().as_bytes() == self.local_peer && unit.issuer == self.local_peer,
            "receipt publisher key disagrees with replica identity"
        );
        self.check_bank_reuse_safe(unit.epoch, abandon_unsealed)?;
        let (item_ref, unit_bytes) = unit.to_item_ref()?;
        self.check_no_secret_leak(&unit_bytes)?;

        // Pin unit BEFORE adding to FsStore and BEFORE announcing in Docs!
        let blob_hash = Hash::from_bytes(item_ref.blob_hash);
        self.pins.pin_published_unit(blob_hash, unit.epoch);
        store_blob_temp_pinned(
            &self.blobs,
            &unit_bytes,
            &self.invite_key,
            &self.ns_secret_bytes,
        )
        .await?;
        self.blobs.sync_db().await?;

        let mut items = self
            .local_receipt_rows
            .get(&(unit.stage, unit.epoch))
            .cloned()
            .unwrap_or_default();
        if let Some(pos) = items
            .iter()
            .position(|r| r.sort_key() == item_ref.sort_key())
        {
            ensure!(
                items[pos] == item_ref,
                "refusing conflicting item in already-used publication slot"
            );
        } else {
            items.push(item_ref);
            items.sort_by_key(ReceiptItemRef::sort_key);
        }
        let row = SignedFactRow3::sign(
            self.binding.org,
            self.binding.run_id,
            unit.stage,
            unit.epoch,
            FactRow3Items::Receipts(items.clone()),
            signer,
        )?;
        let key = row.doc_key().to_bytes();
        let value = row.to_bytes()?;
        self.write_admitted_row(&key, &value).await?;
        self.local_receipt_rows
            .insert((unit.stage, unit.epoch), items);
        Ok(item_ref)
    }

    /// Publishes a signed [`SignedBanVote3`] into the cumulative `ban3/<ss>/<b>` row.
    pub async fn publish_ban_vote(
        &mut self,
        vote: SignedBanVote3,
        signer: &SecretKey,
        abandon_unsealed: bool,
    ) -> Result<()> {
        ensure!(
            *signer.public().as_bytes() == self.local_peer && vote.vote.voter == self.local_peer,
            "ban vote publisher disagrees with replica identity"
        );
        self.check_bank_reuse_safe(vote.vote.epoch, abandon_unsealed)?;
        let mut items = self
            .local_ban_rows
            .get(&(vote.vote.stage, vote.vote.epoch))
            .cloned()
            .unwrap_or_default();
        if let Some(pos) = items
            .iter()
            .position(|v| v.vote.publication_slot == vote.vote.publication_slot)
        {
            ensure!(
                items[pos] == vote,
                "refusing conflicting BanVote3 in already-used publication slot"
            );
        } else {
            items.push(vote);
            items.sort_by_key(|v| v.vote.publication_slot);
        }
        let row = SignedFactRow3::sign(
            self.binding.org,
            self.binding.run_id,
            vote.vote.stage,
            vote.vote.epoch,
            FactRow3Items::BanVotes(items.clone()),
            signer,
        )?;
        let key = row.doc_key().to_bytes();
        let value = row.to_bytes()?;
        self.write_admitted_row(&key, &value).await?;
        self.local_ban_rows
            .insert((vote.vote.stage, vote.vote.epoch), items);
        Ok(())
    }

    /// Publishes a signed [`SignedQuarantineVote3`] into the cumulative `quarantine3/<ss>/<b>` row.
    pub async fn publish_quarantine_vote(
        &mut self,
        vote: SignedQuarantineVote3,
        signer: &SecretKey,
        abandon_unsealed: bool,
    ) -> Result<()> {
        ensure!(
            *signer.public().as_bytes() == self.local_peer && vote.vote.voter == self.local_peer,
            "quarantine vote publisher disagrees with replica identity"
        );
        self.check_bank_reuse_safe(vote.vote.epoch, abandon_unsealed)?;
        let mut items = self
            .local_quarantine_rows
            .get(&(vote.vote.stage, vote.vote.epoch))
            .cloned()
            .unwrap_or_default();
        if let Some(pos) = items
            .iter()
            .position(|v| v.vote.publication_slot == vote.vote.publication_slot)
        {
            ensure!(
                items[pos] == vote,
                "refusing conflicting QuarantineVote3 in already-used publication slot"
            );
        } else {
            items.push(vote);
            items.sort_by_key(|v| v.vote.publication_slot);
        }
        let row = SignedFactRow3::sign(
            self.binding.org,
            self.binding.run_id,
            vote.vote.stage,
            vote.vote.epoch,
            FactRow3Items::QuarantineVotes(items.clone()),
            signer,
        )?;
        let key = row.doc_key().to_bytes();
        let value = row.to_bytes()?;
        self.write_admitted_row(&key, &value).await?;
        self.local_quarantine_rows
            .insert((vote.vote.stage, vote.vote.epoch), items);
        Ok(())
    }

    /// Encodes a target-sorted `Proof3` set blob, pins it in `ProtectedBlobPins`, writes it to
    /// `FsStore`, and publishes its signed `fraud3/head` (§11.2).
    pub async fn publish_fraud_set(
        &mut self,
        proofs: &[Proof3],
        reporter_key: &SecretKey,
    ) -> Result<FraudHead3> {
        ensure!(
            *reporter_key.public().as_bytes() == self.local_peer,
            "fraud reporter key disagrees with replica identity"
        );
        let (blob, blob_hash) =
            encode_fraud_set_blob(proofs, &self.binding.org, &self.binding.run_id)?;
        self.check_no_secret_leak(&blob)?;
        self.pins.pin_pending_proof(Hash::from_bytes(blob_hash));
        store_blob_temp_pinned(&self.blobs, &blob, &self.invite_key, &self.ns_secret_bytes).await?;
        self.blobs.sync_db().await?;
        let head = FraudHead3::sign(
            self.binding.org,
            self.binding.run_id,
            blob_hash,
            u32::try_from(blob.len()).context("fraud blob len overflows u32")?,
            reporter_key,
        )?;
        let key = DocKey3::FraudHead.to_bytes();
        let val = head.to_bytes()?;
        self.write_admitted_row(&key, &val).await?;
        Ok(head)
    }

    /// Publishes an `observer/<local>` directory record through `AdmissionGate`.
    pub async fn publish_observer(&mut self, record: &ObserverRecordV1) -> Result<DocOrder> {
        ensure!(
            record.peer == self.local_peer && record.run_id == self.binding.run_id,
            "observer record peer or run_id mismatch"
        );
        validate_observer_ticket(record, false)?;
        let (key, value) = encode_observer_entry(record)?;
        self.write_admitted_row(&key, &value).await?;
        let order = self.last_written_orders[&key];
        self.observers.observe_at(
            ObserverFact {
                order,
                record: record.clone(),
            },
            None,
        );
        Ok(order)
    }

    /// Publishes a `pipeline/<local>` directory record through `AdmissionGate`.
    pub async fn publish_pipeline(&mut self, record: &PipelineRecordV1) -> Result<DocOrder> {
        ensure!(
            record.peer == self.local_peer && record.run_id == self.binding.run_id,
            "pipeline record peer or run_id mismatch"
        );
        validate_pipeline_ticket(record, false)?;
        let (key, value) = encode_pipeline_entry(record)?;
        self.write_admitted_row(&key, &value).await?;
        let order = self.last_written_orders[&key];
        let _ = self.pipelines.observe_at_with_invalidated(
            PipelineFact {
                order,
                record: record.clone(),
            },
            None,
        );
        Ok(order)
    }

    /// Runs a full `Query::all().include_empty()` repair scan across `docs.redb`:
    /// - Counts ALL physical rows (including unknown prefixes and empty/deletion markers),
    /// - Alerts above `73,730`, isolates sync on unexplained growth, hard fails closed at `262,144`,
    /// - Aborts GC if scanning fails (`scan_failed = true`),
    /// - Preserves `observer/<p>` and `pipeline/<p>` directories,
    /// - Streams & enforces `fraud3/head` proofs into `LocalVetoStore` & `AuthorityStore`,
    /// - Projects complete validated `target_epoch` facts into an ACI [`EpochProjection`] (never
    ///   reopening already closed hours `target_epoch < closed_hours`).
    pub async fn repair_scan_and_project(
        &mut self,
        target_epoch: u64,
        source_peers: &[EndpointAddr],
        mut veto_store: Option<&mut LocalVetoStore>,
    ) -> Result<RepairProjectionReport> {
        let stream = match self.doc.get_many(Query::all().include_empty()).await {
            Ok(s) => s,
            Err(e) => {
                self.metrics.scan_failed.store(true, Ordering::Release);
                return Err(e.context("starting v3 full repair scan"));
            }
        };
        tokio::pin!(stream);

        let mut entries: Vec<Entry> = Vec::new();
        let mut physical_rows = 0usize;
        let mut unregistered_or_empty_rows = 0usize;
        while let Some(item) = stream.next().await {
            let entry = match item {
                Ok(e) => e,
                Err(e) => {
                    self.metrics.scan_failed.store(true, Ordering::Release);
                    return Err(e.context("reading entry during v3 full repair scan"));
                }
            };
            physical_rows += 1;
            if physical_rows >= MAX_DOC_ROWS {
                self.metrics.record_row_count(physical_rows);
                self.metrics.scan_failed.store(true, Ordering::Release);
                self.admitting.store(false, Ordering::Release);
                self.metrics.sync_isolated.store(true, Ordering::Release);
                bail!("persistent v3 docs reached MAX_DOC_ROWS ({MAX_DOC_ROWS})");
            }
            if entry.is_empty() || entry.content_len() == 0 {
                unregistered_or_empty_rows += 1;
                continue;
            }
            let author = *entry.author().as_bytes();
            let decision = self.gate.admit_and_record(
                author,
                entry.key(),
                entry.content_len(),
                entry.is_empty(),
            );
            if decision != AdmissionDecision::Admit {
                unregistered_or_empty_rows += 1;
                self.metrics.skipped_invalid.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            entries.push(entry);
        }

        self.gate
            .observe_physical_row_scan(physical_rows, unregistered_or_empty_rows);
        self.metrics.record_row_count(physical_rows);
        if self.gate.envelope_alert() {
            self.metrics.envelope_alert.store(true, Ordering::Release);
        }
        if self.gate.sync_isolated() {
            self.metrics.sync_isolated.store(true, Ordering::Release);
        }
        self.metrics.scan_failed.store(false, Ordering::Release);

        // First catch up to any newer operator checkpoint so registry & closed_hours are current.
        // Network fetch errors are non-fatal during local repair, but fork halt or veto-store
        // persistence failure MUST fail closed immediately.
        if let Err(err) = self
            .sync_and_install_checkpoint(source_peers, veto_store.as_deref_mut())
            .await
            && (self.authority.is_halted()
                || veto_store
                    .as_deref()
                    .is_some_and(LocalVetoStore::is_dirty_fenced))
        {
            return Err(err);
        }

        let closed_hours = self.authority.head().seal.checkpoint.closed_hours;
        let allow_epoch_projection = target_epoch >= closed_hours;
        let mut projection =
            EpochProjection::new(self.binding.org, self.binding.run_id, target_epoch);
        let mut receipt_units = Vec::new();
        let mut ban_votes = Vec::new();
        let mut quarantine_votes = Vec::new();
        let mut active_fraud_hashes = BTreeSet::new();

        for entry in entries {
            let author = *entry.author().as_bytes();
            let Ok(key3) = DocKey3::parse(entry.key()) else {
                continue;
            };
            let Ok(bytes) = read_local_blob_exact(
                &self.blobs,
                entry.content_hash(),
                entry.content_len(),
                key3.max_value_bytes() as u64,
            )
            .await
            else {
                continue;
            };
            match key3 {
                DocKey3::Authority { .. } => {}
                DocKey3::Observer { .. } => {
                    if let Ok(rec) = decode_observer(&bytes)
                        && rec.peer == author
                        && rec.run_id == self.binding.run_id
                        && validate_observer_ticket(&rec, false).is_ok()
                    {
                        self.observers.observe_at(
                            ObserverFact {
                                order: DocOrder {
                                    timestamp_us: entry.timestamp(),
                                    content_hash: *entry.content_hash().as_bytes(),
                                },
                                record: rec,
                            },
                            None,
                        );
                    }
                }
                DocKey3::Pipeline { .. } => {
                    if let Ok(rec) = decode_pipeline_record(&bytes)
                        && rec.peer == author
                        && rec.run_id == self.binding.run_id
                        && validate_pipeline_ticket(&rec, false).is_ok()
                    {
                        let _ = self.pipelines.observe_at_with_invalidated(
                            PipelineFact {
                                order: DocOrder {
                                    timestamp_us: entry.timestamp(),
                                    content_hash: *entry.content_hash().as_bytes(),
                                },
                                record: rec,
                            },
                            None,
                        );
                    }
                }
                DocKey3::FraudHead => {
                    if let Ok(head) = FraudHead3::decode_verified(
                        &self.binding.org,
                        &self.binding.run_id,
                        &author,
                        &bytes,
                    ) {
                        let fh = Hash::from_bytes(head.blob_hash);
                        let _reader = self.pins.pin_active_reader(fh);
                        if let Ok(verified_proofs) = self
                            .stream_fetch_fraud_set(head.blob_hash, head.blob_len, source_peers)
                            .await
                        {
                            let mut any_unsealed = false;
                            for vp in verified_proofs {
                                let known = self
                                    .gate
                                    .registry()
                                    .is_some_and(|r| r.is_known_member(&vp.target));
                                if !known {
                                    // Unknown keys have no authority and cannot allocate slots (§8.2).
                                    continue;
                                }
                                let _ = projection.insert_proof(&vp.proof);
                                if !self
                                    .authority
                                    .head()
                                    .grant
                                    .view
                                    .exclusions
                                    .contains(&vp.target)
                                {
                                    any_unsealed = true;
                                }
                                self.install_local_veto(vp.target);
                                if let Some(vs) = veto_store.as_deref_mut() {
                                    vs.record_proof(&vp.proof, true)?;
                                }
                            }
                            if any_unsealed {
                                active_fraud_hashes.insert(fh);
                            }
                        }
                    }
                }
                DocKey3::Receipt { .. } | DocKey3::Ban { .. } | DocKey3::Quarantine { .. } => {
                    if !allow_epoch_projection {
                        // A late old bank can NEVER reopen an already closed hour (§11.2)!
                        continue;
                    }
                    let Ok(row) = SignedFactRow3::decode_verified(
                        &self.binding.org,
                        &self.binding.run_id,
                        &author,
                        key3,
                        &bytes,
                    ) else {
                        continue;
                    };
                    if row.epoch != target_epoch {
                        continue;
                    }
                    match row.items {
                        FactRow3Items::Receipts(refs) => {
                            for iref in refs {
                                let uh = Hash::from_bytes(iref.blob_hash);
                                let _reader = self.pins.pin_active_reader(uh);
                                let Ok(unit_bytes) = self
                                    .fetch_indirect_blob(
                                        iref.blob_hash,
                                        u64::from(iref.length),
                                        IndirectBlobKind::ReceiptUnit,
                                        source_peers,
                                    )
                                    .await
                                else {
                                    // Partial or missing unit blob is discarded cleanly!
                                    continue;
                                };
                                if record3_digest(&unit_bytes) != iref.unit_digest {
                                    continue;
                                }
                                let Ok(unit) = ReceiptUnit3::from_bytes_verified(&unit_bytes)
                                else {
                                    continue;
                                };
                                if unit.org != self.binding.org
                                    || unit.run_id != self.binding.run_id
                                    || unit.epoch != target_epoch
                                    || unit.stage != row.stage
                                    || unit.issuer != row.author
                                    || unit.kind != iref.kind
                                    || unit.publication_slot != iref.slot
                                {
                                    continue;
                                }
                                let _ = projection.insert_fact(
                                    row.stage,
                                    iref.kind.projection_family(),
                                    row.author,
                                    iref.slot,
                                    unit_bytes,
                                );
                                receipt_units.push(unit);
                            }
                        }
                        FactRow3Items::BanVotes(votes) => {
                            for sv in votes {
                                if let Ok(vb) = sv.to_bytes() {
                                    let _ = projection.insert_fact(
                                        row.stage,
                                        ProjectionFamily::BanVote,
                                        row.author,
                                        sv.vote.publication_slot,
                                        vb,
                                    );
                                    ban_votes.push(sv);
                                }
                            }
                        }
                        FactRow3Items::QuarantineVotes(votes) => {
                            for sv in votes {
                                if let Ok(vb) = sv.to_bytes() {
                                    let _ = projection.insert_fact(
                                        row.stage,
                                        ProjectionFamily::QuarantineVote,
                                        row.author,
                                        sv.vote.publication_slot,
                                        vb,
                                    );
                                    quarantine_votes.push(sv);
                                }
                            }
                        }
                    }
                }
            }
        }
        self.pins.replace_pending_proofs(active_fraud_hashes);

        Ok(RepairProjectionReport {
            physical_rows,
            unregistered_or_empty_rows,
            projection,
            receipt_units,
            ban_votes,
            quarantine_votes,
        })
    }

    fn check_bank_reuse_safe(&self, epoch: u64, abandon_unsealed: bool) -> Result<()> {
        let closed_hours = self.authority.head().seal.checkpoint.closed_hours;
        ensure!(
            epoch >= closed_hours,
            "refusing write to closed score hour {epoch} (closed_hours={closed_hours})"
        );
        if epoch >= 2 && !abandon_unsealed {
            ensure!(
                closed_hours > epoch - 2,
                "cannot overwrite bank {} for epoch {epoch} while prior epoch {} is not durably sealed (pass abandon_unsealed=true to abandon optional publications)",
                epoch % 2,
                epoch - 2
            );
        }
        Ok(())
    }

    fn check_no_secret_leak(&self, bytes: &[u8]) -> Result<()> {
        ensure!(
            !contains_forbidden_secret(bytes, &self.invite_key, &self.ns_secret_bytes),
            "refusing publication containing invite key or NamespaceSecret material"
        );
        Ok(())
    }

    async fn write_admitted_row(&mut self, key: &[u8], value: &[u8]) -> Result<()> {
        self.check_no_secret_leak(value)?;
        let decision =
            self.gate
                .check_insert(self.local_peer, key, value.len() as u64, value.is_empty());
        ensure!(
            decision == AdmissionDecision::Admit,
            "local write rejected by pre-insert AdmissionGate: {decision:?}"
        );
        let expected_hash = Hash::new(value);
        let expected_len = value.len() as u64;
        let prev_order = self.last_written_orders.get(key).copied();

        for attempt in 0..16u32 {
            if attempt > 0 {
                time::sleep(Duration::from_millis(2)).await;
            }
            match self
                .doc
                .set_bytes(self.author_id, key.to_vec(), value.to_vec())
                .await
            {
                Ok(_) => {
                    self.blobs.sync_db().await?;
                    let entry = self
                        .doc
                        .get_exact(self.author_id, key.to_vec(), false)
                        .await?
                        .context("written v3 row missing on readback")?;
                    let ord = DocOrder {
                        timestamp_us: entry.timestamp(),
                        content_hash: *entry.content_hash().as_bytes(),
                    };
                    if let Some(prev) = prev_order {
                        if ord.timestamp_us < prev.timestamp_us {
                            bail!(
                                "refusing timestamp rollback on row readback ({} < {})",
                                ord.timestamp_us,
                                prev.timestamp_us
                            );
                        }
                        if ord <= prev {
                            continue;
                        }
                    }
                    if entry.content_hash() == expected_hash && entry.content_len() == expected_len
                    {
                        self.last_written_orders.insert(key.to_vec(), ord);
                        let _ =
                            self.gate
                                .admit_and_record(self.local_peer, key, expected_len, false);
                        return Ok(());
                    }
                }
                Err(e) => {
                    let msg = format!("{e:#}").to_ascii_lowercase();
                    if msg.contains("newerentryexists") || msg.contains("newer entry") {
                        // Distinguish same-microsecond burst from genuine wall-clock rollback!
                        if let Ok(Some(existing)) = self
                            .doc
                            .get_exact(self.author_id, key.to_vec(), false)
                            .await
                        {
                            let now_us = std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .unwrap_or_default()
                                .as_micros() as u64;
                            if now_us + 10_000 < existing.timestamp() {
                                bail!(
                                    "refusing timestamp rollback (clock {now_us} < winner {})",
                                    existing.timestamp()
                                );
                            }
                        }
                        continue;
                    }
                    return Err(e.context("writing admitted v3 row"));
                }
            }
        }
        bail!("failed to observe winning serial readback for v3 row")
    }

    async fn fetch_indirect_blob(
        &mut self,
        hash_bytes: Digest,
        declared_len: u64,
        kind: IndirectBlobKind,
        source_peers: &[EndpointAddr],
    ) -> Result<Vec<u8>> {
        let iroh_hash = Hash::from_bytes(hash_bytes);
        let max_len = kind.max_bytes();
        ensure!(
            declared_len > 0 && declared_len <= max_len,
            "indirect blob length {declared_len} out of bounds 1..={max_len}"
        );
        // Fast path: already complete in local FsStore.
        if let Ok(bytes) =
            read_local_blob_exact(&self.blobs, iroh_hash, declared_len, max_len).await
        {
            return Ok(bytes);
        }
        // Remote fetch gated by IndirectFetchCoordinator preflight hard reservation!
        let _ = self.check_disk_quota()?;
        let bans = self.bans_tx.borrow().clone();
        for peer in source_peers {
            let pid = *peer.id.as_bytes();
            if pid == self.local_peer || bans.contains(&pid) {
                continue;
            }
            let ticket = match self
                .fetch_coord
                .try_reserve(pid, hash_bytes, kind, declared_len)
            {
                Ok(t) => t,
                Err(_) => continue,
            };
            self.lookup.set_endpoint_info(peer.clone());
            let downloader = self.blobs.downloader(self.router.endpoint());
            let dl_res = time::timeout(
                Duration::from_secs(10),
                downloader.download(iroh_hash, [peer.id]),
            )
            .await;
            let read_res = match dl_res {
                Ok(Ok(_)) => {
                    read_local_blob_exact(&self.blobs, iroh_hash, declared_len, max_len).await
                }
                Ok(Err(e)) => Err(anyhow::anyhow!("indirect blob download failed: {e}")),
                Err(_) => Err(anyhow::anyhow!("indirect blob download timed out")),
            };
            self.fetch_coord.release(ticket.id);
            if let Ok(bytes) = read_res {
                return Ok(bytes);
            }
        }
        bail!(
            "indirect {:?} blob {} unavailable from local store or {} sources",
            kind,
            iroh_hash,
            source_peers.len()
        )
    }

    /// Streams a `fraud3` proof-set blob (up to 6.4 MiB) in bounded `<= 1 MiB` working blocks
    /// through [`IndirectFetchCoordinator`] without materializing a per-reporter archive (§11.2).
    async fn stream_fetch_fraud_set(
        &mut self,
        hash_bytes: Digest,
        declared_len: u32,
        source_peers: &[EndpointAddr],
    ) -> Result<Vec<crate::net::protocol::commitment::VerifiedProof3>> {
        let count = FraudHead3::validate_blob_len(declared_len)?;
        let iroh_hash = Hash::from_bytes(hash_bytes);

        let is_complete_local = matches!(
            self.blobs.blobs().status(iroh_hash).await,
            Ok(BlobStatus::Complete { size }) if size == u64::from(declared_len)
        );
        if !is_complete_local {
            let _ = self.check_disk_quota()?;
            let bans = self.bans_tx.borrow().clone();
            let mut fetched = false;
            for peer in source_peers {
                let pid = *peer.id.as_bytes();
                if pid == self.local_peer || bans.contains(&pid) {
                    continue;
                }
                let ticket = match self.fetch_coord.try_reserve(
                    pid,
                    hash_bytes,
                    IndirectBlobKind::FraudSet,
                    u64::from(declared_len),
                ) {
                    Ok(t) => t,
                    Err(_) => continue,
                };
                self.lookup.set_endpoint_info(peer.clone());
                let downloader = self.blobs.downloader(self.router.endpoint());
                let ok = matches!(
                    time::timeout(
                        Duration::from_secs(15),
                        downloader.download(iroh_hash, [peer.id]),
                    )
                    .await,
                    Ok(Ok(_))
                );
                self.fetch_coord.release(ticket.id);
                if ok {
                    fetched = true;
                    break;
                }
            }
            ensure!(fetched, "fraud3 blob {iroh_hash} unavailable from peers");
        }

        // Stream directly from FsStore in fixed 781-byte Proof3 steps (<< 1 MiB working bytes)!
        let mut reader = self
            .blobs
            .blobs()
            .reader(iroh_hash)
            .take(u64::from(declared_len) + 1);
        let mut hasher = blake3::Hasher::new();
        let mut header = [0u8; 4];
        reader.read_exact(&mut header).await?;
        hasher.update(&header);
        let declared_count = u32::from_le_bytes(header) as usize;
        ensure!(
            declared_count == count,
            "fraud set count {declared_count} != expected {count}"
        );
        let mut buf = [0u8; crate::net::protocol::commitment::PROOF3_LEN];
        let mut out = Vec::with_capacity(count);
        let mut prev_target: Option<PeerId> = None;
        for _ in 0..count {
            reader.read_exact(&mut buf).await?;
            hasher.update(&buf);
            let proof = Proof3::from_bytes(&buf)?;
            let vp = proof.verify(&self.binding.org, &self.binding.run_id)?;
            if let Some(prev) = prev_target {
                ensure!(vp.target > prev, "fraud set targets not strictly ascending");
            }
            prev_target = Some(vp.target);
            out.push(vp);
        }
        let mut extra = [0u8; 1];
        ensure!(
            reader.read(&mut extra).await? == 0,
            "trailing bytes in fraud3 blob"
        );
        ensure!(
            *hasher.finalize().as_bytes() == hash_bytes,
            "fraud3 blob BLAKE3 hash mismatch"
        );
        Ok(out)
    }

    /// Ordered ADR 010 shutdown: stop admission -> `GC_SHUTTING_DOWN` -> leave/flush/close doc ->
    /// `router.shutdown()` -> `blobs.sync_db()` -> `blobs.shutdown()` -> `GC_STORE_CLOSED` ->
    /// release exclusive `DIR/LOCK` (or leak lock on unconfirmed close).
    pub async fn shutdown(mut self) -> Result<()> {
        self.closed = true;
        self.admitting.store(false, Ordering::Release);
        self.metrics.sync_isolated.store(true, Ordering::Release);
        advance_gc_state(&self.gc_state, GC_SHUTTING_DOWN);

        let leave_res = self.doc.leave().await;
        let flush_res = flush_docs_and_blobs(&self.doc, &self.blobs).await;
        let close_res = self.doc.close().await;
        let router_res = self.router.shutdown().await;
        let _ = self.blobs.sync_db().await;
        let blobs_res = self.blobs.shutdown().await;
        let blobs_ok = blobs_res.is_ok();
        if blobs_ok {
            advance_gc_state(&self.gc_state, GC_STORE_CLOSED);
        }
        let clean = leave_res.is_ok()
            && flush_res.is_ok()
            && close_res.is_ok()
            && router_res.is_ok()
            && blobs_ok;
        if let Some(guard) = self.guard.take() {
            if clean {
                drop(guard);
            } else {
                guard.leak_lock_until_exit();
            }
        }
        leave_res?;
        flush_res?;
        close_res?;
        router_res?;
        blobs_res.map_err(|e| anyhow::anyhow!("FsStore shutdown failed: {e}"))?;
        Ok(())
    }

    /// Test-only access to the underlying `FsStore` handle (for GC/corruption verification).
    #[cfg(feature = "test-hooks")]
    pub fn blobs_store_for_test(&self) -> iroh_blobs::api::Store {
        self.blobs.clone()
    }

    /// Test-only access to the underlying `iroh-docs` `Doc` handle (for adversarial injection of
    /// tombstones, deleted ordinary rows, unknown keys, or unauthenticated remote writes).
    #[cfg(feature = "test-hooks")]
    pub fn doc_handle_for_test(&self) -> Doc {
        self.doc.clone()
    }

    /// Test-only access to the local `AuthorId`.
    #[cfg(feature = "test-hooks")]
    pub fn author_id_for_test(&self) -> AuthorId {
        self.author_id
    }

    /// Test-only helper setting `scan_failed` to verify GC aborts on failed scan (§11.3).
    #[cfg(feature = "test-hooks")]
    pub fn set_scan_failed_for_test(&self, failed: bool) {
        self.metrics.scan_failed.store(failed, Ordering::Release);
    }

    /// Pin a blob hash as actively read by an in-flight handler so protected GC cannot reclaim it
    /// until the returned [`BlobPinGuard`] is dropped (§11.3).
    pub fn pin_active_reader(&self, hash: Hash) -> BlobPinGuard {
        self.pins.pin_active_reader(hash)
    }

    /// Test-only helper returning an active-reader [`BlobPinGuard`] for GC pin testing.
    #[cfg(feature = "test-hooks")]
    pub fn pin_active_reader_for_test(&self, hash: Hash) -> BlobPinGuard {
        self.pin_active_reader(hash)
    }
}

impl Drop for PersistentV3Replica {
    fn drop(&mut self) {
        if !self.closed {
            self.admitting.store(false, Ordering::Release);
            advance_gc_state(&self.gc_state, GC_SHUTTING_DOWN);
            if let Some(g) = self.guard.take() {
                g.leak_lock_until_exit();
            }
        }
    }
}

async fn store_blob_temp_pinned(
    blobs: &iroh_blobs::api::Store,
    data: &[u8],
    invite_key: &[u8; 32],
    ns_secret: &[u8; 32],
) -> Result<Hash> {
    ensure!(
        !contains_forbidden_secret(data, invite_key, ns_secret),
        "refusing blob containing invite key or NamespaceSecret"
    );
    let expected = Hash::new(data);
    let tt = blobs
        .blobs()
        .add_bytes(data.to_vec())
        .temp_tag()
        .await
        .map_err(|e| anyhow::anyhow!("storing blob in FsStore: {e}"))?;
    ensure!(
        tt.hash() == expected,
        "FsStore blob hash mismatch after add"
    );
    Ok(expected)
}

async fn read_local_blob_exact(
    blobs: &iroh_blobs::api::Store,
    hash: Hash,
    expected_len: u64,
    max_len: u64,
) -> Result<Vec<u8>> {
    ensure!(
        expected_len > 0 && expected_len <= max_len,
        "blob expected length {expected_len} out of bounds 1..={max_len}"
    );
    match blobs.blobs().status(hash).await? {
        BlobStatus::Complete { size } => {
            ensure!(
                size == expected_len,
                "complete blob size {size} != expected {expected_len}"
            );
        }
        BlobStatus::Partial { size } => {
            bail!("blob {hash} is only partial ({size:?} / {expected_len} bytes)");
        }
        BlobStatus::NotFound => {
            bail!("blob {hash} not found in local FsStore");
        }
    }
    let mut reader = blobs.blobs().reader(hash).take(expected_len + 1);
    let mut out = Vec::with_capacity(expected_len as usize);
    reader.read_to_end(&mut out).await?;
    ensure!(
        out.len() as u64 == expected_len,
        "blob read length {} != expected {expected_len}",
        out.len()
    );
    ensure!(Hash::new(&out) == hash, "blob BLAKE3 verification failed");
    Ok(out)
}

async fn load_verified_snapshot_from_blobs(
    blobs: &iroh_blobs::api::Store,
    head: AuthorityHead3,
    expected_manifest: &CheckpointManifest,
    policy: &RunPolicy,
    binding: Binding,
) -> Result<VerifiedPagedSnapshot> {
    let manifest_bytes = read_local_blob_exact(
        blobs,
        Hash::from_bytes(head.manifest_hash),
        u64::from(head.manifest_len),
        MAX_CHECKPOINT_MANIFEST_BYTES as u64,
    )
    .await
    .context("reading persisted checkpoint manifest blob")?;
    let manifest = CheckpointManifest::decode_bytes(&manifest_bytes)?;
    ensure!(
        manifest == *expected_manifest,
        "loaded checkpoint manifest disagrees with persisted manifest"
    );
    let mut pages = Vec::with_capacity(manifest.pages.len());
    for pref in &manifest.pages {
        let page = read_local_blob_exact(
            blobs,
            Hash::from_bytes(pref.blob_hash),
            u64::from(pref.length),
            MAX_CHECKPOINT_PAGE_BYTES as u64,
        )
        .await
        .with_context(|| {
            format!(
                "reading persisted checkpoint page {}",
                Hash::from_bytes(pref.blob_hash)
            )
        })?;
        pages.push(page);
    }
    VerifiedPagedSnapshot::verify_complete(head, &manifest_bytes, &pages, policy, binding)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        RunMode, StagePolicy,
        server::{
            custody::{CustodyMode, OperatorSequenceJournal},
            descriptor::organization,
        },
    };
    use crate::net::protocol::authority::AuthorityView;
    use iroh_docs::{Author, Capability, store::Store as DocsStore};
    use std::os::unix::fs::PermissionsExt;

    /// Scenario: Exercise real `OrgStateGuard` atomic `authority.state` installation, pre-rename
    /// `.tmp.authority.state.*` crash recovery, wrong-namespace/wrong-key reopen rejection, 90%
    /// disk quota stop, real `FsStore` protected GC retaining latest 2 complete signed snapshots +
    /// active readers + published units + pending proofs while aborting on `scan_failed`/error,
    /// and real `DocsStore::persistent` offline `SignedEntry::verify` replay without network sockets
    /// (ADR 012 §§11.2, 11.3, Carbon P1-6).
    /// Guarantees: Atomic checkpoint install and `FsStore` protected GC enforce every Wave 3
    /// durability and retention invariant on real local filesystems inside the sandbox.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn org_v3_disk_atomic_checkpoint_protected_gc_and_offline_docs_store() -> Result<()> {
        let td = tempfile::tempdir()?;
        let root = td.path().canonicalize()?;
        let invite_key = [0x6c; 32];
        let ns_secret = derive_namespace_secret(&invite_key);
        let ns_secret_bytes = ns_secret.to_bytes();
        let org = organization(&invite_key);

        let op_key = SecretKey::from_bytes(&[0x77; 32]);
        let mut seeds = [
            SecretKey::from_bytes(&[0x01; 32]),
            SecretKey::from_bytes(&[0x02; 32]),
            SecretKey::from_bytes(&[0x03; 32]),
        ];
        seeds.sort_by_key(|k| *k.public().as_bytes());
        let policy = RunPolicy::new(
            RunMode::Production,
            *op_key.public().as_bytes(),
            10_000_000,
            vec![StagePolicy {
                seed_keys: seeds.iter().map(|k| *k.public().as_bytes()).collect(),
                small_pins: None,
            }],
            Duration::from_secs(60),
        )?;
        let binding = Binding {
            org,
            run_id: [0x22; 32],
            policy_digest: policy.digest()?,
        };
        let v0 = AuthorityView::genesis(binding, &policy, [0x44; 32])?;
        let mut op_j = OperatorSequenceJournal::open_or_init(
            &root.join("op-j"),
            binding,
            CustodyMode::Provision(op_key.clone()),
        )?;
        let s0 = op_j.seal_genesis_paged(v0, &policy, 512)?;
        let s1 = op_j.seal_next_paged(
            &s0,
            s0.snapshot.grant.view.clone(),
            &policy,
            1,
            vec![],
            s0.state.clone(),
            512,
        )?;
        let s2 = op_j.seal_next_paged(
            &s1,
            s1.snapshot.grant.view.clone(),
            &policy,
            2,
            vec![],
            s1.state.clone(),
            512,
        )?;

        let state_dir = root.join("v3-disk");
        let guard = OrgStateGuard::open_with_endpoint_secret(
            &state_dir,
            &[],
            StateOrigin::Create,
            Some(invite_key),
            Some(op_key.to_bytes()),
            Some(256 * 1024 * 1024),
        )?;
        guard.init_fresh_docs_author()?;

        // Real FsStore with single ProtectedBlobPins callback + fast 60 ms GC.
        let pins = Arc::new(ProtectedBlobPins::default());
        let gc_state = Arc::new(AtomicU8::new(GC_GATED));
        let metrics = Arc::new(PersistentOrgMetrics::default());
        let gc_cb_state = gc_state.clone();
        let gc_cb_metrics = metrics.clone();
        let gc_cb_pins = pins.clone();
        let protect_cb: iroh_blobs::store::ProtectCb = Arc::new(move |live| {
            let st = gc_cb_state.load(Ordering::Acquire);
            let m = gc_cb_metrics.clone();
            let p = gc_cb_pins.clone();
            Box::pin(async move {
                match st {
                    GC_STORE_CLOSED => ProtectOutcome::Continue,
                    GC_GATED | GC_SHUTTING_DOWN => ProtectOutcome::Abort,
                    _ => {
                        if m.scan_failed.load(Ordering::Acquire) {
                            m.protect_failures.fetch_add(1, Ordering::Relaxed);
                            return ProtectOutcome::Abort;
                        }
                        p.insert_all_into(live);
                        m.gc_cycles.fetch_add(1, Ordering::Release);
                        ProtectOutcome::Continue
                    }
                }
            })
        });

        let mut fs_opts = FsStoreOptions::new(guard.blobs_dir());
        fs_opts.inline.max_data_inlined = 65_536;
        fs_opts.inline.max_outboard_inlined = 65_536;
        fs_opts.gc = Some(GcConfig {
            interval: Duration::from_millis(60),
            add_protected: Some(protect_cb),
        });
        let blobs_fs = FsStore::load_with_opts(guard.blobs_dir().join("blobs.db"), fs_opts).await?;
        let blobs: iroh_blobs::api::Store = (*blobs_fs).clone();

        // Store s0, s1, s2 blobs and pin ONLY latest 2 snapshots (s1, s2) + active reader +
        // published unit (epoch 2) + pending proof; s0 is superseded!
        for snap in [&s0, &s1, &s2] {
            store_blob_temp_pinned(&blobs, &snap.manifest_bytes, &invite_key, &ns_secret_bytes)
                .await?;
            for page in &snap.pages {
                store_blob_temp_pinned(&blobs, page, &invite_key, &ns_secret_bytes).await?;
            }
        }
        let s1_hashes: Vec<Hash> = std::iter::once(Hash::from_bytes(s1.head.manifest_hash))
            .chain(
                s1.manifest
                    .pages
                    .iter()
                    .map(|p| Hash::from_bytes(p.blob_hash)),
            )
            .collect();
        let s2_hashes: Vec<Hash> = std::iter::once(Hash::from_bytes(s2.head.manifest_hash))
            .chain(
                s2.manifest
                    .pages
                    .iter()
                    .map(|p| Hash::from_bytes(p.blob_hash)),
            )
            .collect();
        pins.install_snapshots(s2_hashes, Some(s1_hashes));

        let unit_data = b"published-unit-epoch-2".to_vec();
        let unit_hash = Hash::new(&unit_data);
        pins.pin_published_unit(unit_hash, 2);
        store_blob_temp_pinned(&blobs, &unit_data, &invite_key, &ns_secret_bytes).await?;

        let proof_data = b"pending-fraud3-blob".to_vec();
        let proof_hash = Hash::new(&proof_data);
        pins.pin_pending_proof(proof_hash);
        store_blob_temp_pinned(&blobs, &proof_data, &invite_key, &ns_secret_bytes).await?;

        let reader_data = b"active-reader-blob".to_vec();
        let reader_hash = Hash::new(&reader_data);
        let _reader_guard = pins.pin_active_reader(reader_hash);
        store_blob_temp_pinned(&blobs, &reader_data, &invite_key, &ns_secret_bytes).await?;

        // Populate docs.redb with a valid signed authority3/0 row so offline replay verifies it!
        {
            let mut ds = DocsStore::persistent(guard.docs_dir().join("docs.redb"))?;
            let author = Author::from_bytes(&op_key.to_bytes());
            let ns_id = ns_secret.id();
            ds.import_namespace(Capability::Write(ns_secret))?;
            let head_bytes = s2.head.to_bytes();
            let head_hash =
                store_blob_temp_pinned(&blobs, &head_bytes, &invite_key, &ns_secret_bytes).await?;
            {
                let mut rep = ds.open_replica(&ns_id)?;
                rep.insert(
                    s2.head.doc_key().to_bytes(),
                    &author,
                    head_hash,
                    head_bytes.len() as u64,
                )
                .await?;
            }
            ds.close_replica(ns_id);
        }
        blobs.sync_db().await?;

        // Atomically install PersistedAuthorityState (s2 current, s1 previous) and manifest.json!
        let persisted = PersistedAuthorityState {
            last_trusted_utc_ms: 10_000_000 + 2 * 3_600_000 + 300_000,
            current: (s2.head.clone(), s2.manifest.clone()),
            previous: Some((s1.head.clone(), s1.manifest.clone())),
        };
        guard.install_authority_state(&persisted.encode_bytes(binding)?)?;
        guard.commit_manifest()?;

        // Enable GC and wait for >= 3 cycles!
        advance_gc_state(&gc_state, GC_ENABLED);
        time::timeout(Duration::from_secs(5), async {
            loop {
                if metrics.gc_cycles.load(Ordering::Acquire) >= 3 {
                    break;
                }
                time::sleep(Duration::from_millis(30)).await;
            }
        })
        .await
        .context("GC cycles did not run")?;

        // Latest 2 snapshots (s1, s2), unit, pending proof, and active reader MUST survive GC!
        for h in [
            Hash::from_bytes(s1.head.manifest_hash),
            Hash::from_bytes(s2.head.manifest_hash),
            unit_hash,
            proof_hash,
            reader_hash,
        ] {
            assert!(matches!(
                blobs.blobs().status(h).await?,
                BlobStatus::Complete { .. }
            ));
        }

        // Verify scan_failed aborts GC fail-closed!
        let pf_before = metrics.protect_failures.load(Ordering::Relaxed);
        metrics.scan_failed.store(true, Ordering::Release);
        time::timeout(Duration::from_secs(5), async {
            loop {
                if metrics.protect_failures.load(Ordering::Relaxed) > pf_before {
                    break;
                }
                time::sleep(Duration::from_millis(30)).await;
            }
        })
        .await
        .context("scan_failed GC abort did not fire")?;
        metrics.scan_failed.store(false, Ordering::Release);

        // Clean shutdown of FsStore + guard.
        advance_gc_state(&gc_state, GC_SHUTTING_DOWN);
        blobs.sync_db().await?;
        blobs.shutdown().await?;
        advance_gc_state(&gc_state, GC_STORE_CLOSED);
        drop(_reader_guard);
        drop(blobs_fs);
        drop(guard);

        // Plant crashed pre-rename `.tmp.authority.state.deadbeef` (0600) and verify reopen
        // recovers intact `authority.state`, cleans stale temp, and replays signed `docs.redb`!
        let stale_tmp = state_dir.join(".tmp.authority.state.deadbeef");
        std::fs::write(&stale_tmp, b"partial-before-rename")?;
        std::fs::set_permissions(&stale_tmp, std::fs::Permissions::from_mode(0o600))?;

        let guard2 = OrgStateGuard::open_with_endpoint_secret(
            &state_dir,
            &[],
            StateOrigin::Create,
            Some(invite_key),
            Some(op_key.to_bytes()),
            Some(256 * 1024 * 1024),
        )?;
        assert!(!guard2.is_new());
        let raw_auth = guard2
            .load_authority_state()?
            .expect("authority.state present");
        assert!(!stale_tmp.exists(), "stale staging temp must be removed");
        let decoded_auth = PersistedAuthorityState::decode_verified(&raw_auth, &policy, binding)?;
        assert_eq!(decoded_auth, persisted);

        let mut offline = guard2.stream_docs_offline()?;
        let mut verified_rows = 0usize;
        while let Some(row) = offline.next_row().await {
            if matches!(row?, OfflineDocRow::Entry(_)) {
                verified_rows += 1;
            }
        }
        offline.finish(false).await?;
        assert_eq!(verified_rows, 1);
        drop(guard2);

        // Wrong custody key, wrong invite, and 90% disk quota stop all fail closed!
        assert!(
            OrgStateGuard::open_with_endpoint_secret(
                &state_dir,
                &[],
                StateOrigin::Create,
                Some(invite_key),
                Some(seeds[0].to_bytes()),
                Some(256 * 1024 * 1024),
            )
            .is_err()
        );
        let mut bad_inv = invite_key;
        bad_inv[0] ^= 0xff;
        assert!(
            OrgStateGuard::open_with_endpoint_secret(
                &state_dir,
                &[],
                StateOrigin::Create,
                Some(bad_inv),
                Some(op_key.to_bytes()),
                Some(256 * 1024 * 1024),
            )
            .is_err()
        );
        assert!(
            OrgStateGuard::open_with_endpoint_secret(
                &state_dir,
                &[],
                StateOrigin::Create,
                Some(invite_key),
                Some(op_key.to_bytes()),
                Some(1024),
            )
            .is_err()
        );
        // Failed quota open NEVER deletes store files!
        assert!(state_dir.join("authority.state").is_file());
        assert!(state_dir.join("docs/docs.redb").is_file());
        assert!(state_dir.join("blobs/blobs.db").is_file());
        Ok(())
    }
}
