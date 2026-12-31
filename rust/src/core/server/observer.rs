//! CPU-only Full Observer runtime: follows all `S` pipeline stages via zero-weight
//! SPARTA `FollowOpen` pulls, periodically freezes immutable `FrozenArtifact`s for
//! `agora/boundary/2` checkpoint serving, publishes `observer/<peer>` watermarks to
//! `iroh-docs` via a serialized latest-value publisher, and saves canonical full
//! safetensors checkpoints on schedule and graceful stop.

use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use tokio::{
    sync::{mpsc, watch},
    task::JoinSet,
    time::timeout,
};
use tokio_util::sync::CancellationToken;

use super::{
    bootstrap::{BootstrapFromObserver, run_startup_bootstrap},
    descriptor::{RunIdentity, RunPlan, verify_plan},
    owner::ModelOwner,
    runtime::Participation,
    safety::{
        ComponentMonitoringConfig, ObserverSafetyOptions, collect_pipeline_component_groups,
        inspect_frozen_image_components,
    },
    snapshot::{FrozenImage, ImagePermitPool},
};
use crate::{
    core::{
        ComponentDriftMonitor, ComponentNormReport, ComponentObservation, Progress,
        averaging::{coordinator::MultiStageCoordinator, state_averager_sparta::StageBinding},
    },
    models::spec::{ComponentGroup, LoadScope, ModelSpec, StageId},
    net::{
        FrozenArtifact, SharedCatalog, Transport, TransportOptions,
        protocol::{
            check_size,
            observer::{MAX_INLINE_STAMPS, ObserverRecordV1, SnapshotSummary},
            progress::LocalProgress,
            sentinel::SentinelConfig,
        },
        shared_catalog,
    },
    tch::WireCodec,
};

/// Optional runtime extensions for [`ObserverConfig::run_with_options`] (ADR 010).
///
/// Carried alongside [`ObserverConfig`] (following [`crate::core::TrainOptions`]) so existing
/// `ObserverConfig` struct literals remain source-compatible without new required fields.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ObserverOptions {
    /// Optional private directory for persistent `iroh-docs` + `FsStore` organization state
    /// and stable endpoint identity across restarts. `None` selects ephemeral memory storage.
    pub org_state_dir: Option<PathBuf>,
}

/// Configuration for a CPU-only Full Observer node (`agora-server observe`).
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct ObserverConfig {
    /// Verified operator-supplied run plan binding `run_id`, `split`, `corpus_id`,
    /// `initial_weights_sha256`, hyperparameters, and `RoundLimits`.
    pub plan: RunPlan,
    /// Location of the pinned model configuration, tokenizer, and base weights.
    pub model_dir: PathBuf,
    /// Optional initial full checkpoint to use instead of base weights.
    pub weights: Option<PathBuf>,
    /// Output directory for periodic and graceful-shutdown canonical safetensors checkpoints.
    pub out: PathBuf,
    /// Cluster participation (`Create(1)` seed or `Join(invite)`; `Solo` is forbidden).
    pub participation: Participation,
    /// Enable public Iroh address discovery and default relays.
    pub internet: bool,
    /// Optional custom Iroh relay URL (or public URL advertised when `serve_relay` is set).
    pub relay: Option<String>,
    /// Optional local socket address on which to host an in-process `iroh-relay` server.
    pub serve_relay: Option<std::net::SocketAddr>,
    /// SENTINEL configuration (Observers respect incoming bans and never cast statistical votes).
    pub sentinel: SentinelConfig,
    /// Number of CPU threads for tensor operations (`1..=256`).
    pub threads: i32,
    /// Advertised upload capacity in Mbps (used to bound `agora/boundary/2` egress rate).
    pub bandwidth_mbps: f32,
    /// Absolute local startup budget (`1..=86400` seconds).
    pub startup_timeout: Duration,
    /// Optional explicit trusted Observer pin for startup catch-up bootstrap.
    pub bootstrap_from_observer: Option<BootstrapFromObserver>,
    /// Cadence at which dirty models are frozen and promoted for `agora/boundary/2` serving.
    pub snapshot_interval: Duration,
    /// Optional cadence for background canonical safetensors saves to `out`.
    pub save_interval: Option<Duration>,
    /// Whether to serve frozen checkpoints over `agora/boundary/2` and advertise in `observer/<peer>`.
    pub serve_checkpoints: bool,
}

type MonitoringOutput = (
    Vec<(StageId, Vec<ComponentObservation>)>,
    Vec<ComponentNormReport>,
);

enum ExportResult {
    Served {
        artifact: Arc<FrozenArtifact>,
        saved: Option<(PathBuf, u64)>,
        monitoring: Option<MonitoringOutput>,
    },
    SavedOnly {
        version: u64,
        path: PathBuf,
        elapsed_ms: u64,
        monitoring: Option<MonitoringOutput>,
    },
    RejectedUnsafe {
        version: u64,
        norms: Vec<ComponentNormReport>,
        reason: String,
    },
}

impl ObserverConfig {
    /// Validates every configuration invariant against `model` before allocating tensors or sockets.
    pub fn validate<M: ModelSpec>(&self, model: &M) -> Result<RunIdentity> {
        let identity = verify_plan(model, self.plan.clone())?;
        ensure!(
            self.sentinel == self.plan.policy.sentinel,
            "observer SENTINEL disagrees with run policy"
        );
        let allow_relay = self.internet || self.relay.is_some() || self.serve_relay.is_some();
        match &self.participation {
            Participation::Solo => {
                anyhow::bail!("observer cannot run in Solo mode; use Create(1) or Join(invite)")
            }
            Participation::Create(size, setup) => {
                self.plan.verify_invite(&setup.invite_key)?;
                ensure!(
                    setup.incarnation == self.plan.incarnation
                        && setup.policy.digest()? == self.plan.policy_digest,
                    "observer run setup mismatch"
                );
                check_size(*size)?;
                ensure!(
                    self.bootstrap_from_observer.is_none(),
                    "bootstrap_from_observer is only valid with Join"
                );
            }
            Participation::Join(invite) => {
                self.plan.verify_invite(&invite.key)?;
                invite.validate_scope(allow_relay)?;
            }
        }
        ensure!((1..=256).contains(&self.threads), "threads must be 1..=256");
        ensure!(
            self.bandwidth_mbps.is_finite() && self.bandwidth_mbps >= 0.0,
            "invalid bandwidth"
        );
        ensure!(
            (Duration::from_secs(1)..=Duration::from_secs(86_400)).contains(&self.startup_timeout),
            "invalid startup_timeout"
        );
        ensure!(
            (Duration::from_secs(1)..=Duration::from_secs(86_400))
                .contains(&self.snapshot_interval),
            "invalid snapshot_interval"
        );
        if let Some(save) = self.save_interval {
            ensure!(
                (Duration::from_secs(1)..=Duration::from_secs(86_400)).contains(&save),
                "invalid save_interval"
            );
        }
        self.sentinel.validate()?;
        let relay_url = self
            .relay
            .as_deref()
            .map(str::parse::<crate::net::RelayUrl>)
            .transpose()
            .context("invalid relay URL")?;
        if let Some(bind) = self.serve_relay {
            crate::net::relay::validate_relay_advertisement(bind, relay_url.as_ref())?;
        }
        if let Some(boot) = &self.bootstrap_from_observer {
            boot.validate(identity.pipeline.stage_count())?;
        }
        Ok(identity)
    }

    /// Validates every configuration invariant and [`ObserverOptions`] against `model` before
    /// allocating tensors or sockets.
    pub fn validate_with_options<M: ModelSpec>(
        &self,
        model: &M,
        options: &ObserverOptions,
    ) -> Result<RunIdentity> {
        let identity = self.validate(model)?;
        if let Some(dir) = &options.org_state_dir {
            ensure!(
                matches!(
                    self.participation,
                    Participation::Create(1, _) | Participation::Join(_)
                ),
                "persistent org_state_dir requires Create(1) or Join(invite)"
            );
            let mut forbidden: Vec<&std::path::Path> =
                vec![self.model_dir.as_path(), self.out.as_path()];
            if let Some(w) = &self.weights {
                forbidden.push(w.as_path());
            }
            crate::net::transport_validate_state_dir(dir, &forbidden)?;
        }
        Ok(identity)
    }

    /// Validates every configuration invariant, [`ObserverOptions`], and [`ObserverSafetyOptions`]
    /// against `model` before allocating tensors or sockets.
    pub fn validate_with_safety<M: ModelSpec>(
        &self,
        model: &M,
        options: &ObserverOptions,
        safety: &ObserverSafetyOptions,
    ) -> Result<RunIdentity> {
        let identity = self.validate_with_options(model, options)?;
        safety.validate()?;
        Ok(identity)
    }

    /// Runs the CPU-only Full Observer with default (ephemeral) [`ObserverOptions`].
    pub async fn run<M: ModelSpec>(
        self,
        model: M,
        stop: CancellationToken,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.run_with_options(model, ObserverOptions::default(), stop, report)
            .await
    }

    /// Runs the CPU-only Full Observer with explicit [`ObserverOptions`] until `stop` is
    /// cancelled, then drains and reaps active follower rounds before serializing the final
    /// full safetensors checkpoint and tearing down durably.
    pub async fn run_with_options<M: ModelSpec>(
        self,
        model: M,
        options: ObserverOptions,
        stop: CancellationToken,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.run_with_safety(
            model,
            options,
            ObserverSafetyOptions::default(),
            stop,
            report,
        )
        .await
    }

    /// Runs the CPU-only Full Observer with explicit [`ObserverOptions`] and
    /// [`ObserverSafetyOptions`] (CPU component norm & drift monitoring, ADR 011 §5.4).
    pub async fn run_with_safety<M: ModelSpec>(
        self,
        model: M,
        options: ObserverOptions,
        safety: ObserverSafetyOptions,
        stop: CancellationToken,
        report: impl Fn(Progress),
    ) -> Result<()> {
        let pre_identity = self.validate_with_safety(&model, &options, &safety)?;
        let monitoring_cfg: Option<(ComponentMonitoringConfig, Arc<Vec<Vec<ComponentGroup>>>)> =
            match &safety.component_monitoring {
                Some(cm) if cm.enabled => {
                    let groups = collect_pipeline_component_groups(&model, &pre_identity.pipeline)?;
                    Some((cm.clone(), Arc::new(groups)))
                }
                _ => None,
            };
        let mut drift_monitor: Option<ComponentDriftMonitor> = match &monitoring_cfg {
            Some((cm, _)) => Some(ComponentDriftMonitor::new(
                cm.drift_window,
                cm.drift_ratio,
                1e-4,
            )?),
            None => None,
        };
        let mut owner_thread = None;
        let mut transport: Option<Transport> = None;
        let mut sessions = Vec::new();
        let mut boundary_service = None;

        let result = async {
            let (owner_typed, prepared, handle) =
                ModelOwner::start_observer(model, self.clone()).await?;
            owner_thread = Some(handle);
            let owner = owner_typed.shared();
            let identity = prepared.identity.clone();
            let stage_count = identity.pipeline.stage_count();

            let relay = self
                .relay
                .as_deref()
                .map(str::parse::<crate::net::RelayUrl>)
                .transpose()
                .context("invalid relay URL")?;
            let opts = TransportOptions {
                internet: self.internet,
                relay,
                serve_relay: self.serve_relay,
                sentinel: self.sentinel,
                bandwidth_mbps: self.bandwidth_mbps,
            };
            let mut forbidden: Vec<&std::path::Path> =
                vec![self.model_dir.as_path(), self.out.as_path()];
            if let Some(w) = &self.weights {
                forbidden.push(w.as_path());
            }
            let pinned_observer = self.bootstrap_from_observer.as_ref().map(|b| b.peer);
            let net = match &self.participation {
                Participation::Create(_,setup) => {
                    Transport::open_observer(
                        crate::net::StateOrigin::Create,
                        Some(setup.invite()),
                        opts,
                        options.org_state_dir.as_deref(),
                        &forbidden,
                        pinned_observer,
                        self.startup_timeout,
                        &stop,
                    )
                    .await?
                }
                Participation::Join(invite) => {
                    Transport::open_observer(
                        crate::net::StateOrigin::Join,
                        Some(invite.clone()),
                        opts,
                        options.org_state_dir.as_deref(),
                        &forbidden,
                        pinned_observer,
                        self.startup_timeout,
                        &stop,
                    )
                    .await?
                }
                Participation::Solo => unreachable!(),
            };
            transport = Some(net.clone());
            let floors = net.startup_service_floors();

            // Optional startup bootstrap from an explicitly trusted Observer BEFORE joining stages.
            let mut stamps = prepared.stamps.clone();
            if let Some(boot_cfg) = &self.bootstrap_from_observer {
                let baseline_rounds: Vec<u64> =
                    stamps.stages.iter().map(|s| s.stage_round).collect();
                let outcome = run_startup_bootstrap(
                    &net,
                    &owner,
                    &identity,
                    boot_cfg,
                    stamps.owner_version,
                    &baseline_rounds,
                    &stop,
                )
                .await?;
                stamps = outcome.stamp.clone();
                report(Progress::Bootstrapped {
                    source: outcome.source,
                    snapshot_id: outcome.snapshot_id,
                    stamp: outcome.stamp,
                });
            }

            // Join all S stages concurrently on the single endpoint with zero-weight Observer progress.
            let startup_deadline = tokio::time::Instant::now() + self.startup_timeout;
            let mut joined = Vec::with_capacity(usize::from(stage_count));
            for stage_id in 0..stage_count {
                let mut init = LocalProgress::observer(self.bandwidth_mbps);
                let st = &stamps.stages[usize::from(stage_id)];
                init.stage_round = st.stage_round;
                init.closed_round = st.stage_round;
                let session = net
                    .join_stage(identity.plan.run_id, stage_id, init)
                    .await?;
                joined.push(Arc::new(session));
            }
            for s in &joined {
                let rem = startup_deadline.saturating_duration_since(tokio::time::Instant::now());
                s.wait_ready(rem).await?;
            }

            // Advertise Observer mesh contacts in `pipeline/<peer>` for S >= 2 (zero RPC capacity).
            let mut pipe_pub = if stage_count >= 2 {
                let pipe_epoch = floors
                    .pipeline_epoch
                    .checked_add(1)
                    .context("pipeline epoch overflow")?;
                Some(
                    super::partial::PipelinePublisher::start(
                        net.clone(),
                        &identity,
                        crate::net::protocol::pipeline_directory::ContactRole::Observer,
                        false,
                        pipe_epoch,
                        0,
                        0,
                    )
                    .await?,
                )
            } else {
                None
            };

            // Emit one reusable invite (via stage 0) after all subscriptions are live.
            if matches!(self.participation, Participation::Create(..)) {
                report(Progress::Invite {
                    ticket: joined[0].invite(),
                    peers: 1,
                });
            }

            let trainers_by_stage: Vec<usize> =
                joined.iter().map(|s| s.live_remote_trainers()).collect();
            report(Progress::ObserverStarted {
                peer: net.peer_id(),
                run: identity.plan.run_id,
                pipeline_digest: identity.plan.pipeline_digest,
                layouts: identity.layouts.clone(),
                trainers_by_stage,
                parameters: prepared.parameters,
                stamps: stamps.clone(),
                timings: prepared.timings,
            });

            let pairs: Vec<_> = joined
                .into_iter()
                .enumerate()
                .map(|(idx, session)| {
                    let binding = StageBinding {
                        run: identity.plan.run_id,
                        stage: idx as u16,
                        layout: identity.layouts[idx],
                    };
                    (session, binding)
                })
                .collect();
            let codec = WireCodec::ExpSplitZstd(identity.plan.inputs.wire_precision);
            let (mut coordinator, mut stage_changes) =
                MultiStageCoordinator::new(pairs, owner.clone(), codec, identity.plan.policy.limits)?;
            owner.set_controls(coordinator.controls()).await?;

            // Set up frozen checkpoint catalog + boundary serving if enabled.
            let catalog: SharedCatalog = shared_catalog();
            if self.serve_checkpoints {
                boundary_service = Some(net.serve_boundaries(catalog.clone())?);
            }

            // Dedicated serialized latest-value directory publisher (P0.11):
            // never blocks stage supervision on `iroh-docs` writes, coalesces newer records,
            // and emits `SnapshotPublished` ONLY after acknowledged local write.
            let (pub_tx, mut pub_rx) =
                watch::channel::<Option<(ObserverRecordV1, Option<Progress>)>>(None);
            let (pub_ack_tx, mut pub_ack_rx) = mpsc::channel::<Progress>(16);
            let pub_stop = stop.child_token();
            let pub_net = net.clone();
            let pub_stop_task = pub_stop.clone();
            let pub_task = tokio::spawn(async move {
                loop {
                    let item = { pub_rx.borrow_and_update().clone() };
                    if let Some((row, ev)) = item {
                        let mut delay = Duration::from_millis(200);
                        loop {
                            if pub_stop_task.is_cancelled() {
                                return;
                            }
                            match pub_net.publish_observer(row.clone()).await {
                                Ok(_) => {
                                    if let Some(progress) = ev {
                                        let _ = pub_ack_tx.send(progress).await;
                                    }
                                    break;
                                }
                                Err(_) => {
                                    tokio::select! {
                                        _ = pub_stop_task.cancelled() => return,
                                        _ = pub_rx.changed() => break,
                                        _ = tokio::time::sleep(delay) => {
                                            delay = (delay * 2).min(Duration::from_secs(5));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    tokio::select! {
                        _ = pub_stop_task.cancelled() => return,
                        res = pub_rx.changed() => {
                            if res.is_err() {
                                return;
                            }
                        }
                    }
                }
            });

            let image_pool = ImagePermitPool::default();
            let mut dir_seq: u64 = floors.observer_seq;
            let mut current_artifact: Option<Arc<FrozenArtifact>> = None;
            let mut last_saved_version: u64 = 0;
            let mut serve_dirty = self.serve_checkpoints;
            let mut save_pending = false;
            let mut export_jobs: JoinSet<Result<ExportResult>> = JoinSet::new();
            let mut stage_changes_open = true;

            let mut tick = tokio::time::interval(Duration::from_millis(100));
            let mut snap_tick = tokio::time::interval(self.snapshot_interval);
            let mut dir_tick = tokio::time::interval(Duration::from_secs(10));
            let mut save_tick = self.save_interval.map(tokio::time::interval);

            let run_hex = blake3::Hash::from_bytes(identity.plan.run_id);
            let peer_hex = blake3::Hash::from_bytes(net.peer_id());
            let save_prefix = format!("observer-{run_hex}-{peer_hex}");

            // Helper closure logic to spawn an export/save job without starving either path (P0.12).
            let spawn_export = |export_jobs: &mut JoinSet<Result<ExportResult>>,
                                want_serve: bool,
                                want_save: bool,
                                last_saved_ver: u64| {
                let Some(img_permit) = image_pool.try_acquire() else {
                    return false;
                };
                let art_permit = if want_serve {
                    match catalog.lock().unwrap().try_reserve_generation() {
                        Some(p) => Some(p),
                        None => return false,
                    }
                } else {
                    None
                };
                let owner_c = owner.clone();
                let net_c = net.clone();
                let stop_c = stop.clone();
                let out_dir = self.out.clone();
                let prefix = save_prefix.clone();
                let mon_c = monitoring_cfg.clone();
                export_jobs.spawn(async move {
                    let img: FrozenImage = owner_c.freeze(img_permit).await?;
                    let ver = img.stamp.owner_version;
                    if let Some(permit) = art_permit {
                        // Reserve Lane::BoundaryBuild through blocking export (P0.4).
                        let build_deadline =
                            tokio::time::Instant::now() + Duration::from_secs(120);
                        let build_lease =
                            net_c.reserve_boundary_build(build_deadline, &stop_c).await?;
                        tokio::task::spawn_blocking(move || {
                            let _hold_build = build_lease;
                            let monitoring = if let Some((cm, groups)) = mon_c.as_ref() {
                                let (per_stage, norms, unsafe_reason) =
                                    inspect_frozen_image_components(groups, &img, cm)?;
                                if let Some(reason) = unsafe_reason {
                                    drop(permit);
                                    return Ok(ExportResult::RejectedUnsafe {
                                        version: ver,
                                        norms,
                                        reason,
                                    });
                                }
                                Some((per_stage, norms))
                            } else {
                                None
                            };
                            let saved = if want_save && ver != last_saved_ver {
                                let t0 = Instant::now();
                                let p = img.save_safetensors(&out_dir, &prefix)?;
                                Some((p, t0.elapsed().as_millis() as u64))
                            } else {
                                None
                            };
                            let art = img.export_artifact(permit)?;
                            Ok::<_, anyhow::Error>(ExportResult::Served {
                                artifact: art,
                                saved,
                                monitoring,
                            })
                        })
                        .await?
                    } else {
                        tokio::task::spawn_blocking(move || {
                            let monitoring = if let Some((cm, groups)) = mon_c.as_ref() {
                                let (per_stage, norms, unsafe_reason) =
                                    inspect_frozen_image_components(groups, &img, cm)?;
                                if let Some(reason) = unsafe_reason {
                                    return Ok(ExportResult::RejectedUnsafe {
                                        version: ver,
                                        norms,
                                        reason,
                                    });
                                }
                                Some((per_stage, norms))
                            } else {
                                None
                            };
                            let t0 = Instant::now();
                            let path = img.save_safetensors(&out_dir, &prefix)?;
                            let elapsed_ms = t0.elapsed().as_millis() as u64;
                            Ok::<_, anyhow::Error>(ExportResult::SavedOnly {
                                version: ver,
                                path,
                                elapsed_ms,
                                monitoring,
                            })
                        })
                        .await?
                    }
                });
                true
            };

            // Kick off initial serveable artifact build immediately so late joiners see serving status.
            if self.serve_checkpoints && spawn_export(&mut export_jobs, true, false, last_saved_version)
            {
                serve_dirty = false;
            }

            let mut persistent_fatal = net.persistent_fatal_watch();
            // P1-19: Diagnostic organization quarantine projection when quorum > 0.
            let diag_quarantine_quorum = safety.quarantine.quarantine_quorum;
            let mut qwatch = net.quarantine_watch();
            let mut qwatch_open = diag_quarantine_quorum > 0;
            let mut diag_q_rev: u64 = 0;
            let mut diag_q_digest: Option<[u8; 32]> = None;
            let mut maybe_emit_observer_quarantine = |net_ref: &Transport| {
                if diag_quarantine_quorum == 0 {
                    return;
                }
                let rows = net_ref.quarantine_snapshot(
                    identity.plan.corpus_id,
                    diag_quarantine_quorum,
                    crate::net::protocol::quarantine::MAX_ACTIVE_REMOTE_EXCLUSIONS,
                );
                let next_rev = diag_q_rev.saturating_add(1);
                let filter = crate::data::DocumentFilter::new(
                    identity.plan.corpus_id,
                    next_rev,
                    rows,
                );
                if diag_q_digest == Some(filter.digest) || (diag_q_digest.is_none() && filter.is_empty()) {
                    return;
                }
                diag_q_rev = next_rev;
                diag_q_digest = Some(filter.digest);
                report(Progress::QuarantineChanged {
                    corpus_id: identity.plan.corpus_id,
                    revision: diag_q_rev,
                    filter_digest: filter.digest,
                    local_rows: 0,
                    quorum_rows: filter.len(),
                    suppressed_rows: 0,
                    saturated: false,
                });
            };
            maybe_emit_observer_quarantine(&net);

            // Main supervision loop separated from the mandatory cleanup epilogue so EVERY error
            // (coordinator fault, persistent storage failure, sequence overflow, or normal stop)
            // runs withdrawals, publisher join, export wait, follower drain/reap, barrier, and
            // final checkpoint save (ADR 010, P0-07, P0-17)!
            let loop_res: Result<()> = async {
                loop {
                    if stop.is_cancelled() {
                        break;
                    }
                    if let Some(rx) = persistent_fatal.as_ref()
                        && let Some(err_msg) = rx.borrow().as_ref()
                    {
                        anyhow::bail!("persistent org-doc failure: {err_msg}");
                    }
                    coordinator.check_terminal_health()?;
                    coordinator.launch_due(0, false)?;

                    // Fair select so sustained stage traffic cannot starve saves, snapshots, or acks (P1.13).
                    tokio::select! {
                        _ = stop.cancelled() => break,
                        _ = async {
                            if let Some(rx) = persistent_fatal.as_mut() {
                                let _ = rx.changed().await;
                            } else {
                                std::future::pending::<()>().await;
                            }
                        } => {
                            if let Some(rx) = persistent_fatal.as_ref()
                                && let Some(err_msg) = rx.borrow().as_ref()
                            {
                                anyhow::bail!("persistent org-doc failure: {err_msg}");
                            }
                        }
                        res = coordinator.next_completion(), if coordinator.has_pending() => {
                            if let Some(ev) = res? {
                                if let Progress::RoundCompleted { updated_elems, .. } = &ev
                                    && *updated_elems > 0
                                {
                                    serve_dirty = self.serve_checkpoints;
                                }
                                report(ev);
                            }
                        }
                        Some(ack_ev) = pub_ack_rx.recv() => {
                            report(ack_ev);
                        }
                        Some(exp_res) = export_jobs.join_next(), if !export_jobs.is_empty() => {
                            // Recoverable export/save failures keep the previous serving artifact
                            // intact and retry on the next tick instead of killing the Observer (P0.12).
                            match exp_res {
                                Ok(Ok(ExportResult::Served {
                                    artifact,
                                    saved,
                                    monitoring,
                                })) => {
                                    if let Some((per_stage, norms)) = monitoring {
                                        report(Progress::ComponentNorms {
                                            peer: Some(net.peer_id()),
                                            run: identity.plan.run_id,
                                            owner_version: artifact.stamp.owner_version,
                                            successful_steps: None,
                                            components: norms,
                                        });
                                        if let Some(dm) = drift_monitor.as_mut()
                                            && let Some((_, groups)) = monitoring_cfg.as_ref()
                                        {
                                            for (_, stage_obs) in per_stage {
                                                for obs in stage_obs {
                                                    if let Some(w) = dm.observe(
                                                        obs.stage,
                                                        obs.component,
                                                        obs.rms_after(),
                                                    ) {
                                                        let comp_name = groups
                                                            .get(usize::from(w.stage))
                                                            .and_then(|v| {
                                                                v.get(usize::from(w.component))
                                                            })
                                                            .map(|g| g.name.clone())
                                                            .unwrap_or_else(|| {
                                                                format!("component.{}", w.component)
                                                            });
                                                        report(Progress::ComponentDrift {
                                                            peer: Some(net.peer_id()),
                                                            run: identity.plan.run_id,
                                                            stage: w.stage,
                                                            component: comp_name,
                                                            previous_rms: w.previous_rms,
                                                            current_rms: w.current_rms,
                                                            growth_ratio: w.growth_ratio,
                                                            samples: w.samples,
                                                        });
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if let Some((path, ms)) = saved {
                                        last_saved_version = artifact.stamp.owner_version;
                                        report(Progress::Saved(path, ms));
                                    }
                                    if self.serve_checkpoints {
                                        catalog.lock().unwrap().promote(artifact.clone());
                                        current_artifact = Some(artifact.clone());
                                        dir_seq = dir_seq
                                            .checked_add(1)
                                            .context("observer directory sequence overflow")?;
                                        if let Ok(row) = build_observer_record(
                                            &net,
                                            &identity,
                                            dir_seq,
                                            Some(&artifact),
                                        ) {
                                            let ev = Progress::SnapshotPublished {
                                                peer: net.peer_id(),
                                                run: identity.plan.run_id,
                                                snapshot_id: artifact.snapshot_id,
                                                stamp: artifact.stamp.clone(),
                                            };
                                            let _ = pub_tx.send(Some((row, Some(ev))));
                                        }
                                    }
                                }
                                Ok(Ok(ExportResult::SavedOnly {
                                    version,
                                    path,
                                    elapsed_ms,
                                    monitoring,
                                })) => {
                                    if let Some((per_stage, norms)) = monitoring {
                                        report(Progress::ComponentNorms {
                                            peer: Some(net.peer_id()),
                                            run: identity.plan.run_id,
                                            owner_version: version,
                                            successful_steps: None,
                                            components: norms,
                                        });
                                        if let Some(dm) = drift_monitor.as_mut()
                                            && let Some((_, groups)) = monitoring_cfg.as_ref()
                                        {
                                            for (_, stage_obs) in per_stage {
                                                for obs in stage_obs {
                                                    if let Some(w) = dm.observe(
                                                        obs.stage,
                                                        obs.component,
                                                        obs.rms_after(),
                                                    ) {
                                                        let comp_name = groups
                                                            .get(usize::from(w.stage))
                                                            .and_then(|v| {
                                                                v.get(usize::from(w.component))
                                                            })
                                                            .map(|g| g.name.clone())
                                                            .unwrap_or_else(|| {
                                                                format!("component.{}", w.component)
                                                            });
                                                        report(Progress::ComponentDrift {
                                                            peer: Some(net.peer_id()),
                                                            run: identity.plan.run_id,
                                                            stage: w.stage,
                                                            component: comp_name,
                                                            previous_rms: w.previous_rms,
                                                            current_rms: w.current_rms,
                                                            growth_ratio: w.growth_ratio,
                                                            samples: w.samples,
                                                        });
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    last_saved_version = version;
                                    report(Progress::Saved(path, elapsed_ms));
                                }
                                Ok(Ok(ExportResult::RejectedUnsafe {
                                    version,
                                    norms,
                                    reason,
                                })) => {
                                    // Refuse to promote unsafe frozen image; keep prior healthy artifact intact!
                                    eprintln!(
                                        "observer refused unsafe frozen image at version {version}: {reason}"
                                    );
                                    report(Progress::ComponentNorms {
                                        peer: Some(net.peer_id()),
                                        run: identity.plan.run_id,
                                        owner_version: version,
                                        successful_steps: None,
                                        components: norms,
                                    });
                                }
                                Ok(Err(_)) | Err(_) => {
                                    if self.serve_checkpoints {
                                        serve_dirty = true;
                                    }
                                }
                            }
                        }
                        maybe_ch = stage_changes.recv(), if stage_changes_open => {
                            if maybe_ch.is_none() {
                                stage_changes_open = false;
                            }
                        }
                        res = qwatch.changed(), if qwatch_open => {
                            if res.is_ok() {
                                maybe_emit_observer_quarantine(&net);
                            } else {
                                qwatch_open = false;
                            }
                        }
                        _ = snap_tick.tick() => {
                            if self.serve_checkpoints && serve_dirty && export_jobs.is_empty() {
                                let do_save = save_pending;
                                if spawn_export(&mut export_jobs, true, do_save, last_saved_version) {
                                    serve_dirty = false;
                                    if do_save {
                                        save_pending = false;
                                    }
                                }
                            }
                        }
                        _ = dir_tick.tick() => {
                            if self.serve_checkpoints
                                && let Some(art) = current_artifact.as_ref()
                            {
                                dir_seq = dir_seq
                                    .checked_add(1)
                                    .context("observer directory sequence overflow")?;
                                if let Ok(row) =
                                    build_observer_record(&net, &identity, dir_seq, Some(art))
                                {
                                    let _ = pub_tx.send(Some((row, None)));
                                }
                            }
                        }
                        _ = async {
                            if let Some(t) = save_tick.as_mut() {
                                t.tick().await;
                            } else {
                                std::future::pending::<()>().await;
                            }
                        } => {
                            // Independent periodic save works even with serve_checkpoints=false
                            // or save_interval < snapshot_interval (P0.12).
                            save_pending = true;
                            if export_jobs.is_empty() {
                                let want_serve = self.serve_checkpoints && serve_dirty;
                                if spawn_export(&mut export_jobs, want_serve, true, last_saved_version) {
                                    save_pending = false;
                                    if want_serve {
                                        serve_dirty = false;
                                    }
                                }
                            }
                        }
                        _ = tick.tick() => {}
                    }
                }
                Ok(())
            }
            .await;

            // Mandatory shutdown epilogue (runs on BOTH normal exit AND error, ADR 007 §7.2, ADR 010, P0-17):
            let mut epilogue_errs: Vec<String> = Vec::new();
            // 1. Stop heartbeats & service admission, join publishers, attempt both withdrawals (<= 2s).
            if let Some(p) = pipe_pub.take()
                && let Err(e) = p.close_checked().await
            {
                epilogue_errs.push(format!("pipeline withdrawal: {e:#}"));
            }
            pub_stop.cancel();
            if let Err(e) = pub_task.await {
                epilogue_errs.push(format!("observer publisher join: {e}"));
            }
            if let Some(svc) = boundary_service.take()
                && let Err(e) = svc.close().await
            {
                epilogue_errs.push(format!("boundary service close: {e:#}"));
            }
            catalog.lock().unwrap().clear();
            if self.serve_checkpoints {
                match dir_seq
                    .checked_add(1)
                    .context("observer withdrawal sequence overflow")
                {
                    Ok(next_seq) => {
                        dir_seq = next_seq;
                        match build_observer_record(&net, &identity, dir_seq, None) {
                            Ok(off) => match timeout(Duration::from_secs(2), net.publish_observer(off)).await {
                                Ok(Ok(_)) => {}
                                Ok(Err(e)) => epilogue_errs
                                    .push(format!("observer offline withdrawal: {e:#}")),
                                Err(_) => epilogue_errs
                                    .push("observer offline withdrawal timed out after 2s".into()),
                            },
                            Err(e) => {
                                epilogue_errs.push(format!("building observer withdrawal: {e:#}"));
                            }
                        }
                    }
                    Err(e) => epilogue_errs.push(format!("{e:#}")),
                }
            }
            // Wait for any in-flight blocking export/save jobs to finish cleanly.
            while export_jobs.join_next().await.is_some() {}

            // 2. Drain active follower rounds within grace, then EXPLICITLY abort and reap
            //    any stragglers BEFORE barrier + final save so zero model writers remain (P0.5)!
            let grace = Duration::from_millis(identity.plan.policy.limits.round_ms.min(30_000));
            match timeout(grace, coordinator.drain(&report)).await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => epilogue_errs.push(format!("follower drain: {e:#}")),
                Err(_) => {}
            }
            coordinator.abort_and_reap().await;
            sessions = coordinator.close().await;

            // 3. Serialize owner via Barrier and save final full safetensors checkpoint.
            match owner.barrier().await {
                Ok(final_stamp) => {
                    let saving = Instant::now();
                    match owner
                        .save(
                            LoadScope::Full,
                            Some(final_stamp.owner_version),
                            self.out.clone(),
                            save_prefix.clone(),
                        )
                        .await
                    {
                        Ok(path) => {
                            report(Progress::Saved(path, saving.elapsed().as_millis() as u64));
                        }
                        Err(e) => epilogue_errs.push(format!("final checkpoint save: {e:#}")),
                    }
                }
                Err(e) => epilogue_errs.push(format!("final owner barrier: {e:#}")),
            }

            if let Err(err) = loop_res {
                if !epilogue_errs.is_empty() {
                    anyhow::bail!("{err:#}; cleanup errors: {}", epilogue_errs.join("; "));
                }
                return Err(err);
            }
            if !epilogue_errs.is_empty() {
                anyhow::bail!("observer cleanup failed: {}", epilogue_errs.join("; "));
            }
            Ok::<_, anyhow::Error>(())
        }
        .await;

        let mut failures = Vec::new();
        if let Some(svc) = boundary_service
            && let Err(e) = svc.close().await
        {
            failures.push(e.to_string());
        }
        for s in sessions {
            match Arc::try_unwrap(s) {
                Ok(stage) => {
                    if let Err(e) = stage.close().await {
                        failures.push(e.to_string());
                    }
                }
                Err(_) => failures.push("dangling observer stage session clone".into()),
            }
        }
        if let Some(t) = transport
            && let Err(e) = t.wait_closed().await
        {
            failures.push(e.to_string());
        }
        if let Some(h) = owner_thread
            && tokio::task::spawn_blocking(move || h.join().is_err()).await?
        {
            failures.push("observer owner panicked".into());
        }
        if !failures.is_empty() {
            anyhow::bail!("observer {result:?}, cleanup {failures:?}");
        }
        result
    }
}

fn build_observer_record(
    net: &Transport,
    identity: &RunIdentity,
    sequence: u64,
    artifact: Option<&FrozenArtifact>,
) -> Result<ObserverRecordV1> {
    let stage_count = identity.pipeline.stage_count();
    let (serving, address, snapshot) = match artifact {
        Some(art) => {
            let inline = if usize::from(stage_count) <= MAX_INLINE_STAMPS {
                art.stamp.stages.clone()
            } else {
                Vec::new()
            };
            (
                true,
                net.endpoint_ticket_bytes(),
                Some(SnapshotSummary {
                    snapshot_id: art.snapshot_id,
                    owner_version: art.stamp.owner_version,
                    min_round: art.stamp.min_round(),
                    max_round: art.stamp.max_round(),
                    stamp_digest: art.stamp.digest()?,
                    inline,
                }),
            )
        }
        None => (false, Vec::new(), None),
    };
    let rec = ObserverRecordV1 {
        version: 1,
        peer: net.peer_id(),
        incarnation: net.incarnation(),
        sequence,
        run_id: identity.plan.run_id,
        metadata_digest: identity.plan.metadata_digest,
        initial_weights_sha256: identity.plan.initial_weights_sha256,
        pipeline_digest: identity.plan.pipeline_digest,
        stage_count,
        serving,
        address,
        snapshot,
    };
    rec.validate()?;
    Ok(rec)
}
