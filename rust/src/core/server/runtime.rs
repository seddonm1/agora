//! Drive local FP32 `AdamW` steps and concurrent multi-stage SPARTA rounds
//! for any [`ModelSpec`] implementation.
//!
//! Each Full Trainer loads all `S` pipeline stages into independent FP32
//! `VarStore`s, samples an independent seeded token stream over the corpus
//! (no rank/size dependency), runs chunked FP32 cross-entropy backward steps
//! with global gradient clipping across all hosted stages, and concurrently
//! exchanges 5% SPARTA partitions independently on each stage `0..S`.

use crate::{
    core::{
        Progress,
        averaging::{coordinator::MultiStageCoordinator, state_averager_sparta::StageBinding},
        server::{
            bootstrap::{BootstrapFromObserver, run_startup_bootstrap},
            descriptor::{RunInputs, RunPlanV1},
            owner::ModelOwner,
        },
    },
    models::spec::{Digest, LoadScope, ModelSpec, Split},
    net::{
        StageSession, Transport,
        protocol::{
            PeerId, check_size, matchmaking::RoundLimits, progress::LocalProgress,
            sentinel::SentinelConfig,
        },
    },
    tch::{WireCodec, WirePrecision},
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::BTreeSet,
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinSet,
};
use tokio_util::sync::CancellationToken;

/// How this trainer discovers peers.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub enum Participation {
    /// Train locally without opening a network endpoint.
    Solo,
    /// Create a new private gossip group; optionally wait briefly for `peers` total trainers.
    Create(usize),
    /// Join an existing group using a reusable `agora4` invite ticket.
    Join(crate::net::Invite),
}

/// Optional direct-run extensions (run-plan export and startup Observer bootstrap).
#[derive(Clone, Debug, Default)]
pub struct TrainOptions {
    /// Optional path to write the verified [`RunPlanV1`] JSON before publishing an invite.
    pub write_run_plan: Option<PathBuf>,
    /// Optional explicit trusted Observer pin for startup catch-up bootstrap (direct `Join` only).
    pub bootstrap_from_observer: Option<BootstrapFromObserver>,
}

/// Paths, optimizer settings, pipeline split, and networking options for one trainer.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct TrainingConfig {
    /// Requested compute backend.
    pub device: super::device::DevicePolicy,
    /// Advertised upload capacity, zero for unspecified.
    pub bandwidth_mbps: f32,
    /// Absolute local startup budget.
    pub startup_timeout: Duration,
    /// Location of the pinned model configuration and base weights.
    pub model_dir: PathBuf,
    /// Optional checkpoint to use instead of the base weights.
    pub weights: Option<PathBuf>,
    /// Logical pipeline partition (`Split::Balanced { stages: 1 }` by default).
    #[serde(default)]
    pub split: Split,
    /// How this trainer joins or creates a gossip cluster.
    pub participation: Participation,
    /// Enable public Iroh address discovery and relays.
    pub internet: bool,
    /// Optional custom Iroh relay URL (remote relay or public URL advertised for `serve_relay`).
    pub relay: Option<String>,
    /// Optional local socket address on which to host an in-process `iroh-relay` server.
    pub serve_relay: Option<std::net::SocketAddr>,
    /// Optional step at which to retire gracefully and save local weights.
    pub leave_at: Option<usize>,
    /// Location of a `.parquet` file or directory of `.parquet` files.
    pub data: PathBuf,
    /// Directory for the final or retired model weights.
    pub out: PathBuf,
    /// Total number of local optimizer steps.
    pub steps: usize,
    /// Optimizer steps between reports and target SPARTA synchronization cadence.
    pub sync_every: usize,
    /// Sequences per optimizer step.
    pub batch: usize,
    /// Tokens per sequence.
    pub context: usize,
    /// Number of CPU threads for tensor operations.
    pub threads: i32,
    /// Learning rate for local FP32 `AdamW` updates.
    pub lr: f64,
    /// Per-round timeout budget.
    pub timeout: Duration,
    /// Wire precision for SPARTA exchanges (`Fp24` default, or lossless `Fp32`).
    pub wire_precision: WirePrecision,
    /// Independent deterministic SPARTA partition seed.
    pub partition_seed: u64,
    /// SENTINEL anomaly gating and organization ban-voting configuration.
    pub sentinel: SentinelConfig,
}

impl TrainingConfig {
    /// Checks settings against `model` before allocating tensors or opening a socket.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid dimensions, pipeline splits, timing, membership,
    /// or optimizer settings.
    pub fn validate<M: ModelSpec>(&self, model: &M) -> Result<()> {
        let meta = model.metadata()?;
        meta.tokens.validate()?;
        let _pipeline = model.pipeline(&self.split)?;
        let allow_relay = self.internet || self.relay.is_some() || self.serve_relay.is_some();
        match &self.participation {
            Participation::Solo => ensure!(
                !allow_relay && self.leave_at.is_none(),
                "solo training cannot use group or relay settings"
            ),
            Participation::Create(size) => {
                check_size(*size)?;
            }
            Participation::Join(invite) => {
                invite.validate_scope(allow_relay)?;
            }
        }
        RunInputs::from_training(self)?.validate(&meta)?;
        ensure!((1..=256).contains(&self.threads), "threads must be 1..=256");
        ensure!(
            (1..=1_000_000_000).contains(&self.steps) && self.sync_every > 0,
            "invalid step count or sync interval"
        );
        let step_tokens = u64::try_from(self.batch)
            .ok()
            .and_then(|b| b.checked_mul(u64::try_from(self.context).ok()?))
            .context("step token window overflows u64")?;
        let total_tokens = step_tokens
            .checked_mul(u64::try_from(self.steps).context("steps overflow u64")?)
            .context("total configured step tokens overflow u64")?;
        ensure!(
            total_tokens <= u64::MAX / 2,
            "total configured token credit exceeds safe headroom"
        );
        if let Some(step) = self.leave_at {
            ensure!(
                step > 0 && step <= self.steps,
                "departure step must be within 1..=steps"
            );
        }
        ensure!(
            (Duration::from_secs(1)..=Duration::from_secs(86400)).contains(&self.timeout),
            "timeout must be 1..=86400 seconds"
        );
        RoundLimits::new(self.timeout)?;
        ensure!(
            self.bandwidth_mbps.is_finite() && self.bandwidth_mbps >= 0.,
            "invalid bandwidth"
        );
        ensure!(
            (Duration::from_secs(1)..=Duration::from_secs(86400)).contains(&self.startup_timeout),
            "invalid startup timeout"
        );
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
        Ok(())
    }

    /// Runs a direct trainer for `model`, cleaning up the owner, feeder and router on all exits.
    pub async fn run<M: ModelSpec>(self, model: M, report: impl Fn(Progress)) -> Result<()> {
        self.run_with_options(model, TrainOptions::default(), report)
            .await
    }

    /// Runs a direct trainer with optional run-plan export and startup Observer bootstrap.
    pub async fn run_with_options<M: ModelSpec>(
        self,
        model: M,
        opts: TrainOptions,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.run_with_stop(model, opts, CancellationToken::new(), report)
            .await
    }

    /// Runs a direct trainer honoring cooperative shutdown via `stop` (P0.13).
    pub async fn run_with_stop<M: ModelSpec>(
        self,
        model: M,
        opts: TrainOptions,
        stop: CancellationToken,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.run_inner(model, None, opts, stop, false, None, report)
            .await
    }

    /// Runs an ordinary Full Trainer inside a mixed `--local-roles` group, bypassing the
    /// standalone all-stage peer discovery wait and pausing at `start_gate` until the parent
    /// supervisor confirms every mixed peer has started and registered its services.
    #[doc(hidden)]
    pub async fn run_mixed_full_with_stop<M: ModelSpec>(
        self,
        model: M,
        opts: TrainOptions,
        stop: CancellationToken,
        start_gate: Arc<tokio::sync::Notify>,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.run_inner(model, None, opts, stop, true, Some(start_gate), report)
            .await
    }

    /// Runs a prebound worker for `model` under the one-time local startup gate.
    pub async fn run_local<M: ModelSpec>(
        self,
        model: M,
        worker: LocalWorker,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.run_inner(
            model,
            Some(worker),
            TrainOptions::default(),
            CancellationToken::new(),
            false,
            None,
            report,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_inner<M: ModelSpec>(
        self,
        model: M,
        mut local: Option<LocalWorker>,
        opts: TrainOptions,
        stop: CancellationToken,
        skip_discovery_wait: bool,
        start_gate: Option<Arc<tokio::sync::Notify>>,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.validate(&model)?;
        let pipeline = model.pipeline(&self.split)?;
        let stage_count = pipeline.stage_count();

        if let Some(boot) = &opts.bootstrap_from_observer {
            ensure!(
                local.is_none() && matches!(self.participation, Participation::Join(_)),
                "bootstrap_from_observer is only allowed on direct Join runs"
            );
            boot.validate(stage_count)?;
        }
        if opts.write_run_plan.is_some() {
            ensure!(
                local.is_none(),
                "write_run_plan cannot be used by local workers"
            );
        }

        let expected_local_peers = if let Some(worker) = local.as_ref() {
            ensure!(
                !self.internet && self.relay.is_none() && self.serve_relay.is_none(),
                "local worker cannot enable internet or relay options"
            );
            let Participation::Create(n) = self.participation else {
                anyhow::bail!("run_local requires Participation::Create(n)");
            };
            ensure!(
                (2..=256).contains(&n),
                "local training requires 2..=256 peers"
            );
            ensure!(
                worker.index < n,
                "local worker index {} out of range for {n} peers",
                worker.index
            );
            Some(n)
        } else {
            None
        };

        let index = local.as_ref().map_or(0, |w| w.index);
        let mut network = local.as_ref().map(|w| w.transport.clone());
        let mut owner_thread = None;
        let mut owned_sessions: Vec<Arc<StageSession>> = Vec::new();
        let mut saved = None;

        let result = async {
            let (owner, prepared, handle) =
                ModelOwner::start_trainer(model, self.clone(), index).await?;
            owner_thread = Some(handle);
            let identity = prepared.common.identity.clone();
            let shared_owner = owner.shared();

            if let Some(plan_path) = &opts.write_run_plan {
                write_run_plan_atomic(&identity.plan, plan_path)?;
            }

            let mut cohort = None;
            if let Some(worker) = local.as_mut() {
                let expected = expected_local_peers.unwrap();
                let roster = (&mut worker.roster).await?;
                ensure!(
                    roster.len() == expected,
                    "local roster size {} != expected {expected}",
                    roster.len()
                );
                let ids: BTreeSet<_> = roster.iter().map(|a| *a.id.as_bytes()).collect();
                ensure!(
                    ids.len() == expected && ids.contains(&worker.transport.peer_id()),
                    "local roster contains duplicate or missing peer IDs"
                );
                worker.transport.install_local_seeds(&roster)?;
                cohort = Some(ids);
            } else {
                let relay = self
                    .relay
                    .as_deref()
                    .map(str::parse::<crate::net::RelayUrl>)
                    .transpose()
                    .context("invalid relay URL")?;
                let topts = crate::net::TransportOptions {
                    internet: self.internet,
                    relay,
                    serve_relay: self.serve_relay,
                    sentinel: self.sentinel,
                    bandwidth_mbps: self.bandwidth_mbps,
                };
                network = match &self.participation {
                    Participation::Solo => None,
                    Participation::Create(_) => Some(Transport::create_with_options(topts).await?),
                    Participation::Join(invite) => {
                        Some(Transport::join_with_options(invite.clone(), topts).await?)
                    }
                };
            }

            // Optional startup checkpoint bootstrap from a trusted Observer BEFORE joining stages.
            let mut stamps = prepared.common.stamps.clone();
            if let (Some(boot_cfg), Some(net)) = (&opts.bootstrap_from_observer, &network) {
                let baseline_rounds: Vec<u64> =
                    stamps.stages.iter().map(|s| s.stage_round).collect();
                let outcome = run_startup_bootstrap(
                    net,
                    &shared_owner,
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

            let discovery_start = Instant::now();
            let mut stage_sessions: Vec<Arc<StageSession>> = Vec::new();
            let mut pipe_pub: Option<super::partial::PipelinePublisher> = None;
            if let Some(t) = &network {
                let startup_deadline = tokio::time::Instant::now() + self.startup_timeout;
                let join_res: Result<()> = async {
                    for stage_id in 0..stage_count {
                        let mut init = LocalProgress::trainer(self.bandwidth_mbps);
                        let st = &stamps.stages[usize::from(stage_id)];
                        init.stage_round = st.stage_round;
                        init.closed_round = st.stage_round;
                        let session = t.join_stage(identity.plan.run_id, stage_id, init).await?;
                        stage_sessions.push(Arc::new(session));
                    }
                    for s in &stage_sessions {
                        let rem =
                            startup_deadline.saturating_duration_since(tokio::time::Instant::now());
                        s.wait_ready(rem).await?;
                    }
                    Ok(())
                }
                .await;
                if let Err(err) = join_res {
                    owned_sessions = stage_sessions;
                    return Err(err);
                }

                // Advertise Full mesh contacts in `pipeline/<peer>` for S >= 2 (fallback=false).
                let mut pipe_pub_guard = if stage_count >= 2 {
                    Some(
                        super::partial::PipelinePublisher::start(
                            t.clone(),
                            &identity,
                            crate::net::protocol::pipeline_directory::ContactRole::Full,
                            false,
                            1,
                            0,
                            0,
                        )
                        .await?,
                    )
                } else {
                    None
                };

                let peers = match self.participation {
                    Participation::Create(n) => n,
                    _ => 2,
                };
                if local.is_none() && matches!(self.participation, Participation::Create(_)) {
                    report(Progress::Invite {
                        ticket: stage_sessions[0].invite(),
                        peers,
                    });
                }
                if !skip_discovery_wait {
                    let wait = if local.is_some() {
                        self.startup_timeout
                    } else {
                        self.timeout.min(Duration::from_secs(30))
                    };
                    wait_for_peers_all_stages(&stage_sessions, peers - 1, wait, &stop).await;
                }
                if let Some(p) = pipe_pub_guard.take() {
                    // Move into outer scope via Option handled below.
                    let _ = pipe_pub.insert(p);
                }
            }
            let discovery_ms = discovery_start.elapsed().as_millis();

            let id = network.as_ref().map(Transport::peer_id);
            let name = id.map_or_else(
                || "solo".into(),
                |id| blake3::Hash::from_bytes(id).to_string(),
            );
            let seed = id.map_or(self.partition_seed, |id| {
                u64::from_le_bytes(id[..8].try_into().unwrap())
            });
            let workers = std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(2)
                .clamp(1, 4);

            let stage0_layout = *identity
                .layouts
                .first()
                .context("pipeline must contain at least one stage")?;
            let validation_loss = owner.evaluate().await?.1;

            let trainers_by_stage: Vec<usize> = if stage_sessions.is_empty() {
                vec![1; usize::from(stage_count)]
            } else {
                stage_sessions
                    .iter()
                    .map(|s| s.live_remote_trainers() + 1)
                    .collect()
            };
            let common_peers = if stage_sessions.is_empty() {
                1
            } else {
                let mut iter = stage_sessions.iter().map(|s| s.remotes().ids);
                let mut intersect = iter.next().unwrap_or_default();
                for set in iter {
                    intersect.retain(|p| set.contains(p));
                }
                intersect.len() + 1
            };

            report(Progress::Started {
                name: name.clone(),
                run: identity.plan.run_id,
                pipeline_digest: identity.plan.pipeline_digest,
                layout: stage0_layout,
                layouts: identity.layouts.clone(),
                stages: stage_count,
                device: format!("{:?}", prepared.common.device),
                peers: common_peers,
                trainers_by_stage,
                parameters: prepared.common.parameters,
                documents: prepared.corpus.documents(),
                validation_loss,
                timings: format!("{} discovery_ms={discovery_ms}", prepared.common.timings),
            });

            let discovery_sessions = if start_gate.is_some() {
                stage_sessions.clone()
            } else {
                Vec::new()
            };
            let pairs: Vec<_> = stage_sessions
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
            let (mut coordinator, mut stage_changes) = MultiStageCoordinator::new(
                pairs,
                shared_owner.clone(),
                WireCodec::ExpSplitZstd(self.wire_precision),
                identity.plan.limits,
            )?;
            let controls = coordinator.controls();
            if !controls.is_empty() {
                shared_owner.set_controls(controls.clone()).await?;
            }

            let mut feeder = prepared
                .corpus
                .stream(seed, self.batch, self.context, workers)?
                .feed()?;
            let n = (self.batch * self.context) as u64;
            let threshold = n * self.sync_every as u64;
            let mut loss = 0.;
            let mut count = 0usize;
            let mut step = 0usize;
            let start = Instant::now();
            let mut steps = JoinSet::new();

            let train = async {
                if let Some(gate) = start_gate.as_ref() {
                    tokio::select! {
                        biased;
                        _ = stop.cancelled() => return Ok(()),
                        _ = gate.notified() => {}
                    }
                    // After the mixed start barrier fires, REQUIRE every hosted stage to observe
                    // at least one live remote trainer in its ProgressTable before stepping (fail
                    // closed on timeout or terminal StageHealth::Failed).
                    let req_res = require_peers_all_stages(
                        &discovery_sessions,
                        1,
                        self.startup_timeout,
                        &stop,
                    )
                    .await;
                    drop(discovery_sessions);
                    req_res?;
                } else {
                    drop(discovery_sessions);
                }
                if let Some(w) = local.as_mut() {
                    let my_id = id.unwrap();
                    let expected_cohort = cohort.as_ref().unwrap();
                    coordinator.verify_local_cohort(my_id, expected_cohort)?;
                    let cohort_digest = compute_local_cohort_digest(
                        identity.plan.run_id,
                        identity.plan.pipeline_digest,
                        &identity.layouts,
                        expected_cohort,
                    )?;
                    w.ready
                        .send(Startup::Ready {
                            ids: expected_cohort.iter().copied().collect(),
                            stage_count,
                            cohort_digest,
                        })
                        .await?;
                    ensure!(w.gate.recv().await == Some(Gate::Prime), "expected Prime");
                    let batch = feeder.next().await?;
                    loss = owner.step(batch, 1, n).await?;
                    step = 1;
                    count = 1;
                    let by_stage: Vec<u64> = controls
                        .iter()
                        .map(|(_, c)| c.progress().since_sync_tokens)
                        .collect();
                    w.ready
                        .send(Startup::Primed {
                            tokens: n,
                            by_stage,
                        })
                        .await?;
                    ensure!(w.gate.recv().await == Some(Gate::Go), "expected Go");
                }

                let end = self.leave_at.unwrap_or(self.steps);
                let mut tick = tokio::time::interval(Duration::from_millis(100));
                let mut stage_changes_open = !controls.is_empty();
                while step < end && !stop.is_cancelled() {
                    if local.is_some() {
                        ensure!(!coordinator.any_degraded(), "local discovery degraded");
                    } else {
                        coordinator.check_terminal_health()?;
                    }
                    coordinator.launch_due(threshold, false)?;
                    tokio::select! {
                        _ = stop.cancelled() => break,
                        res = coordinator.next_completion(), if coordinator.has_pending() => {
                            if let Some(ev) = res? {
                                report(ev);
                            }
                        }
                        result = steps.join_next(), if !steps.is_empty() => {
                            loss += result.unwrap()??;
                            count += 1;
                            step += 1;
                            if step < end && step.is_multiple_of(self.sync_every) {
                                let (version, val) = owner.evaluate().await?;
                                let rate = step as f64 * n as f64 / start.elapsed().as_secs_f64();
                                report(coordinator.report(
                                    &name,
                                    step,
                                    version,
                                    loss / count as f64,
                                    val,
                                    rate,
                                    false,
                                ));
                                count = 0;
                                loss = 0.;
                            }
                        }
                        batch = feeder.next(), if steps.is_empty() => {
                            let batch = batch?;
                            let owner = owner.clone();
                            let next = step + 1;
                            steps.spawn(async move {
                                owner.step(batch, next, n).await
                            });
                        }
                        maybe_ch = stage_changes.recv(), if stage_changes_open => {
                            if maybe_ch.is_none() {
                                stage_changes_open = false;
                            }
                        }
                        _ = tick.tick() => {}
                    }
                }
                while let Some(result) = steps.join_next().await {
                    loss += result??;
                    count += 1;
                    step += 1;
                }
                if self.leave_at.is_some() || stop.is_cancelled() {
                    report(Progress::Leaving(step));
                }
                coordinator.drain(&report).await?;
                if self.leave_at.is_none() && !stop.is_cancelled() {
                    coordinator.launch_due(threshold, true)?;
                    coordinator.drain(&report).await?;
                }
                if local.is_some() {
                    ensure!(!coordinator.any_degraded(), "local discovery degraded");
                }
                let _ = shared_owner.barrier().await?;
                let (version, val) = owner.evaluate().await?;
                let run = blake3::Hash::from_bytes(identity.plan.run_id);
                let retired = if self.leave_at.is_some() || stop.is_cancelled() {
                    format!("retired-{step}-")
                } else {
                    String::new()
                };
                let prefix = format!("{retired}{run}-{name}");
                let saving = Instant::now();
                let path = shared_owner
                    .save(LoadScope::Full, Some(version), self.out.clone(), prefix)
                    .await?;
                saved = Some(path.clone());
                let mean_loss = if count > 0 {
                    loss / count as f64
                } else {
                    f64::NAN
                };
                report(coordinator.report(
                    &name,
                    step,
                    version,
                    mean_loss,
                    val,
                    step as f64 * n as f64 / start.elapsed().as_secs_f64(),
                    true,
                ));
                report(Progress::Saved(path, saving.elapsed().as_millis() as u64));
                Ok::<_, anyhow::Error>(())
            }
            .await;

            steps.shutdown().await;
            if let Some(p) = pipe_pub.take() {
                p.close().await;
            }
            owned_sessions = coordinator.close().await;
            tokio::task::spawn_blocking(move || drop(feeder)).await?;
            train
        }
        .await;

        let mut failures = Vec::new();
        for s in owned_sessions {
            match Arc::try_unwrap(s) {
                Ok(stage) => {
                    if let Err(e) = stage.close().await {
                        failures.push(e.to_string());
                    }
                }
                Err(_) => failures.push("dangling stage session clone".into()),
            }
        }
        if let Some(t) = network
            && let Err(e) = t.wait_closed().await
        {
            failures.push(e.to_string());
        }
        if let Some(h) = owner_thread
            && tokio::task::spawn_blocking(move || h.join().is_err()).await?
        {
            failures.push("owner panicked".into());
        }
        if !failures.is_empty() {
            anyhow::bail!("training {result:?}, saved {saved:?}, cleanup {failures:?}");
        }
        result
    }
}

/// Fail-closed mixed-local discovery wait: requires every stage in `sessions` to observe
/// at least `min` live remote trainers before returning `Ok(())`, ignoring transient retries
/// and returning an error on terminal failure or startup timeout.
async fn require_peers_all_stages(
    sessions: &[Arc<StageSession>],
    min: usize,
    wait: Duration,
    stop: &CancellationToken,
) -> Result<()> {
    if min == 0 || sessions.is_empty() {
        return Ok(());
    }
    let deadline = tokio::time::Instant::now() + wait;
    let mut watches: Vec<_> = sessions.iter().map(|s| s.subscribe_changes()).collect();
    let res = tokio::time::timeout_at(deadline, async {
        loop {
            for w in &mut watches {
                w.mark_unchanged();
            }
            ensure!(!stop.is_cancelled(), "mixed startup discovery cancelled");
            for s in sessions {
                ensure!(
                    s.health() != crate::net::StageHealth::Failed,
                    "stage discovery failed terminally during mixed startup"
                );
            }
            if sessions.iter().all(|s| s.live_remote_trainers() >= min) {
                return Ok(());
            }
            let mut any_wake = futures_util::stream::FuturesUnordered::new();
            for w in &mut watches {
                any_wake.push(w.changed());
            }
            use futures_util::StreamExt;
            tokio::select! {
                biased;
                _ = stop.cancelled() => anyhow::bail!("mixed startup discovery cancelled"),
                maybe = any_wake.next() => {
                    if !matches!(maybe, Some(Ok(()))) {
                        anyhow::bail!("stage discovery watch closed during mixed startup");
                    }
                }
            }
        }
    })
    .await;
    match res {
        Ok(inner) => inner,
        Err(_) => anyhow::bail!(
            "timed out waiting for at least {min} live remote trainer(s) on all {} stages",
            sessions.len()
        ),
    }
}

/// Waits up to a single shared `wait` budget for all stages `0..S` to observe at least `min`
/// remote trainers simultaneously.
async fn wait_for_peers_all_stages(
    sessions: &[Arc<StageSession>],
    min: usize,
    wait: Duration,
    stop: &CancellationToken,
) {
    if min == 0 || sessions.is_empty() || stop.is_cancelled() {
        return;
    }
    let deadline = tokio::time::Instant::now() + wait;
    let mut watches: Vec<_> = sessions.iter().map(|s| s.subscribe_changes()).collect();
    let _ = tokio::time::timeout_at(deadline, async {
        loop {
            for w in &mut watches {
                w.mark_unchanged();
            }
            if stop.is_cancelled()
                || sessions.iter().all(|s| s.live_remote_trainers() >= min)
                || sessions.iter().any(|s| s.degraded())
            {
                break;
            }
            let mut any_wake = futures_util::stream::FuturesUnordered::new();
            for w in &mut watches {
                any_wake.push(w.changed());
            }
            use futures_util::StreamExt;
            tokio::select! {
                biased;
                _ = stop.cancelled() => break,
                _ = any_wake.next() => {}
            }
        }
    })
    .await;
}

/// Canonical cohort digest binding `(run, pipeline, stage layouts, sorted peer IDs)`
/// across all stages for `--local` multi-stage verification.
pub fn compute_local_cohort_digest(
    run: Digest,
    pipeline_digest: Digest,
    layouts: &[Digest],
    cohort: &BTreeSet<PeerId>,
) -> Result<Digest> {
    let stage_count = u16::try_from(layouts.len())?;
    let peer_count = u16::try_from(cohort.len())?;
    let mut h = blake3::Hasher::new();
    h.update(b"agora-local-cohort-v1")
        .update(&run)
        .update(&pipeline_digest)
        .update(&stage_count.to_le_bytes());
    for (idx, layout) in layouts.iter().enumerate() {
        h.update(&u16::try_from(idx)?.to_le_bytes())
            .update(layout)
            .update(&peer_count.to_le_bytes());
        for peer in cohort {
            h.update(peer);
        }
    }
    Ok(*h.finalize().as_bytes())
}

/// Atomically writes a verified [`RunPlanV1`] JSON file via a same-directory no-clobber temporary.
pub fn write_run_plan_atomic(plan: &RunPlanV1, path: &Path) -> Result<()> {
    let bytes = plan.to_json_bytes()?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(&bytes)?;
    tmp.flush()?;
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(path)
        .map_err(|e| anyhow::anyhow!("writing run plan {}: {}", path.display(), e.error))?;
    Ok(())
}

/// Local startup signals, carried only on the private worker pipe.
#[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Gate {
    /// The parent has checked every worker's initial validation and roster.
    Prime,
    /// Every child has finished exactly one step.
    Go,
}
/// Callbacks and private discovery channels for one local worker.
pub struct LocalWorker {
    /// Local device ordinal.
    pub index: usize,
    /// Already bound transport.
    pub transport: Transport,
    /// Complete addresses supplied by the parent.
    pub roster: oneshot::Receiver<Vec<iroh::EndpointAddr>>,
    /// Prime and Go commands.
    pub gate: mpsc::Receiver<Gate>,
    /// Returns verified live IDs and the first successful step to the parent.
    pub ready: mpsc::Sender<Startup>,
}
/// Training-side startup responses.
pub enum Startup {
    /// Exact live cohort verified across all stages including the local endpoint.
    Ready {
        /// Sorted live cohort peer IDs.
        ids: Vec<[u8; 32]>,
        /// Number of hosted pipeline stages.
        stage_count: u16,
        /// Canonical multi-stage cohort digest.
        cohort_digest: Digest,
    },
    /// Successful first step and token counts credited on every stage.
    Primed {
        /// Tokens per step (`batch * context`).
        tokens: u64,
        /// Per-stage token credit verified on each stage control.
        by_stage: Vec<u64>,
    },
}
