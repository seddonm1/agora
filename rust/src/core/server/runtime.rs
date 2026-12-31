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
        Progress, RecoveryFailureCode, RecoverySource,
        averaging::{coordinator::MultiStageCoordinator, state_averager_sparta::StageBinding},
        server::{
            bootstrap::{BootstrapFromObserver, run_startup_bootstrap},
            descriptor::{RunInputs, RunPlan, RunSetup},
            healing::{
                QuarantineFilterState, RecoveryTarget, SoloKnownGoodHistory,
                emit_step_rejected_events, run_clustered_tier3_healing, verify_solo_candidate,
            },
            owner::{GuardedStepReport, ModelOwner, ResetOptimizerOutcome},
            recovery::RecoveryAction,
            safety::{TrainingSafetyOptions, spike_reason_code},
        },
    },
    data::{DocumentFilter, GuardedFeeder},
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
    Create(usize, Box<RunSetup>),
    /// Join an existing group using a reusable `agora4` invite ticket.
    Join(crate::net::Invite),
}

/// Optional direct-run extensions (run-plan export and startup Observer bootstrap).
#[derive(Clone, Debug, Default)]
pub struct TrainOptions {
    /// Private trainer directory and restart fence. By default initialization is create-only
    /// in a sibling of the output directory, one per worker.
    pub custody: Option<super::custody::TrainerStart>,
    /// Trusted plan supplied to a joining Full trainer.
    pub plan: Option<RunPlan>,
    /// Optional path to write the verified [`RunPlan`] JSON before publishing an invite.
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
    /// Resolves private run parameters and checks local restrictions before admission.
    pub fn run_setup(&self, plan: Option<&RunPlan>) -> Result<RunSetup> {
        let setup = match &self.participation {
            Participation::Solo => {
                RunSetup::experimental(&self.split, self.timeout, self.sentinel)?
            }
            Participation::Create(_, origin) => (**origin).clone(),
            Participation::Join(invite) => RunSetup::from_plan(
                plan.context("joining a run requires its verified --run-plan")?,
                invite.key,
            )?,
        };
        if let Some(plan) = plan {
            plan.verify_invite(&setup.invite_key)?;
            ensure!(
                setup.incarnation == plan.incarnation
                    && setup.policy.digest()? == plan.policy_digest,
                "creator parameters disagree with plan"
            );
        }
        ensure!(
            crate::net::protocol::matchmaking::RoundLimits::new(self.timeout)?
                == setup.policy.limits
                && self.sentinel == setup.policy.sentinel,
            "configured limits or SENTINEL disagree with run policy"
        );
        Ok(setup)
    }

    /// Opens a local subprocess transport with the same durable fencing as a direct trainer.
    pub async fn bind_local_trainer(
        &self,
        plan: &RunPlan,
        index: usize,
        custody: Option<super::custody::TrainerStart>,
    ) -> Result<Transport> {
        ensure!(
            matches!(self.participation,Participation::Create(n,_) if index<n),
            "invalid worker index"
        );
        self.bind_cluster(
            plan,
            index,
            &mut TrainOptions {
                custody,
                ..Default::default()
            },
        )
        .await
    }

    pub(super) async fn bind_cluster(
        &self,
        plan: &RunPlan,
        index: usize,
        options: &mut TrainOptions,
    ) -> Result<Transport> {
        use super::custody::TrainerStart;
        let invite = match &self.participation {
            Participation::Solo => anyhow::bail!("Solo cannot bind a trainer"),
            Participation::Create(_, setup) => setup.invite(),
            Participation::Join(invite) => invite.clone(),
        };
        plan.verify_invite(&invite.key)?;
        if options.custody.is_none()
            && let Participation::Create(_, setup) = &self.participation
        {
            options.custody = setup.provision(plan, &self.out)?.into_iter().nth(index);
        }
        let start = if let Some(start) = options.custody.take() {
            start
        } else {
            let out = std::path::absolute(&self.out)?;
            let parent = out.parent().context("output directory requires a parent")?;
            fs::create_dir_all(parent)?;
            let name = out.file_name().context("missing output name")?;
            let path = parent
                .canonicalize()?
                .join(name)
                .with_added_extension(format!("trainer-{index}"));
            TrainerStart::Init(path)
        };
        let binding = crate::net::protocol::authority::Binding::from_plan(plan);
        let signer = tokio::task::spawn_blocking(move || start.open(binding)).await??;
        if signer.requires_clustered_recovery() {
            let boot = options.bootstrap_from_observer.as_mut().context(
                "clustered restart requires a pinned Tier 3 Observer image, remaining withdrawn",
            )?;
            let floors = boot
                .min_stage_rounds
                .get_or_insert_with(|| vec![0; plan.policy.stages.len()]);
            ensure!(
                floors.len() == plan.policy.stages.len(),
                "recovery floor count mismatch"
            );
            for (i, floor) in floors.iter_mut().enumerate() {
                if let Some(s) = signer.selector_floor(i as u16) {
                    *floor = (*floor).max(s.round);
                }
            }
        }
        let relay = self
            .relay
            .as_deref()
            .map(str::parse::<crate::net::RelayUrl>)
            .transpose()
            .context("invalid relay URL")?;
        let opts = crate::net::TransportOptions {
            internet: self.internet,
            relay,
            serve_relay: self.serve_relay,
            sentinel: self.sentinel,
            bandwidth_mbps: self.bandwidth_mbps,
        };
        Transport::bind_trainer(opts, invite, signer).await
    }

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
            Participation::Create(size, _) => {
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
        self.run_with_safety(model, opts, TrainingSafetyOptions::default(), stop, report)
            .await
    }

    /// Runs a direct trainer with companion [`TrainingSafetyOptions`] (pre-commit spike guard,
    /// tiered recovery, local/organization document quarantine, and Solo rollback; ADR 011).
    pub async fn run_with_safety<M: ModelSpec>(
        self,
        model: M,
        opts: TrainOptions,
        safety: TrainingSafetyOptions,
        stop: CancellationToken,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.run_inner(model, None, opts, safety, stop, false, None, report)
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
        self.run_mixed_full_with_safety(
            model,
            opts,
            TrainingSafetyOptions::default(),
            stop,
            start_gate,
            report,
        )
        .await
    }

    /// Runs an ordinary Full Trainer inside a mixed `--local-roles` group with companion
    /// [`TrainingSafetyOptions`] (ADR 011).
    #[doc(hidden)]
    pub async fn run_mixed_full_with_safety<M: ModelSpec>(
        self,
        model: M,
        opts: TrainOptions,
        safety: TrainingSafetyOptions,
        stop: CancellationToken,
        start_gate: Arc<tokio::sync::Notify>,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.run_inner(
            model,
            None,
            opts,
            safety,
            stop,
            true,
            Some(start_gate),
            report,
        )
        .await
    }

    /// Runs a prebound worker for `model` under the one-time local startup gate.
    pub async fn run_local<M: ModelSpec>(
        self,
        model: M,
        worker: LocalWorker,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.run_local_with_safety(model, worker, TrainingSafetyOptions::default(), report)
            .await
    }

    /// Runs a prebound worker for `model` with companion [`TrainingSafetyOptions`] under the
    /// one-time local startup gate (ADR 011 §12.5).
    pub async fn run_local_with_safety<M: ModelSpec>(
        self,
        model: M,
        worker: LocalWorker,
        safety: TrainingSafetyOptions,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.run_inner(
            model,
            Some(worker),
            TrainOptions::default(),
            safety,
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
        mut opts: TrainOptions,
        safety: TrainingSafetyOptions,
        stop: CancellationToken,
        skip_discovery_wait: bool,
        start_gate: Option<Arc<tokio::sync::Notify>>,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.validate(&model)?;
        let pipeline = model.pipeline(&self.split)?;
        let stage_count = pipeline.stage_count();
        safety.validate(&self.participation, stage_count)?;
        let guarded = safety.is_guarded();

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
            let Participation::Create(n, _) = self.participation else {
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
            let (owner, prepared, handle) = ModelOwner::start_trainer_with_safety(
                model,
                self.clone(),
                index,
                opts.plan.clone(),
                None,
                safety.clone(),
            )
            .await?;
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
            } else if !matches!(self.participation, Participation::Solo) {
                network=Some(self.bind_cluster(&identity.plan,index,&mut opts).await?);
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
                    Participation::Create(n,_) => n,
                    _ => 2,
                };
                if local.is_none() && matches!(self.participation, Participation::Create(..)) {
                    report(Progress::Invite {
                        ticket: stage_sessions[0].invite(),
                        peers,
                    });
                }
                if !skip_discovery_wait {
                    let wait = if local.is_some() {
                        self.startup_timeout
                    } else {
                        // Peer discovery consumes the remaining local startup budget.
                        // The agreed SPARTA deadline cannot be shortened by a late joiner.
                        startup_deadline
                            .saturating_duration_since(tokio::time::Instant::now())
                            .min(self.timeout)
                            .min(Duration::from_secs(30))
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
            let (coordinator_init, mut stage_changes) = MultiStageCoordinator::new(
                pairs,
                shared_owner.clone(),
                WireCodec::ExpSplitZstd(self.wire_precision),
                identity.plan.policy.limits,
            )?;
            let controls = coordinator_init.controls();
            let mut coordinator = Some(coordinator_init);
            if !controls.is_empty() {
                shared_owner.set_controls(controls.clone()).await?;
            }

            enum RuntimeFeeder {
                Unguarded(crate::data::Feeder),
                Guarded(GuardedFeeder),
            }

            let corpus_id = prepared.corpus.index().corpus_id();
            let mut feeder = if guarded {
                RuntimeFeeder::Guarded(
                    prepared
                        .corpus
                        .stream_filtered(
                            seed,
                            self.batch,
                            self.context,
                            workers,
                            Arc::new(DocumentFilter::empty(corpus_id)),
                        )?
                        .feed_guarded()?,
                )
            } else {
                RuntimeFeeder::Unguarded(
                    prepared
                        .corpus
                        .stream(seed, self.batch, self.context, workers)?
                        .feed()?,
                )
            };
            let mut qstate =
                QuarantineFilterState::new(prepared.corpus.index(), safety.quarantine.clone());
            let mut qwatch = network.as_ref().map(Transport::quarantine_watch);
            let recovery_cfg = safety.effective_recovery();
            let mut solo_history = if guarded && matches!(self.participation, Participation::Solo) {
                Some(SoloKnownGoodHistory::new(
                    &self.out,
                    identity.plan.run_id,
                    prepared.base_weights_path.clone(),
                    identity.plan.initial_weights_sha256,
                ))
            } else {
                None
            };
            let n = (self.batch * self.context) as u64;
            let threshold = n * self.sync_every as u64;
            let mut loss = 0.;
            let mut count = 0usize;
            let mut step = 0usize;
            let mut attempt_seq = 0u64;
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
                    coordinator
                        .as_ref()
                        .unwrap()
                        .verify_local_cohort(my_id, expected_cohort)?;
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
                    if guarded {
                        // ADR 011 §12.5: During Gate::Prime, require 1 actual healthy commit
                        // within the startup timeout before reporting Startup::Primed.
                        let prime_deadline = tokio::time::Instant::now() + self.startup_timeout;
                        let RuntimeFeeder::Guarded(ref mut gf) = feeder else {
                            unreachable!();
                        };
                        loop {
                            ensure!(
                                tokio::time::Instant::now() < prime_deadline && !stop.is_cancelled(),
                                "guarded Gate::Prime timed out before achieving 1 healthy commit"
                            );
                            if let Some(ev) = qstate.refresh_filter(
                                0,
                                prepared.corpus.index(),
                                network.as_ref(),
                            ) {
                                report(ev);
                            }
                            let (batch, observed_nonempty, admitted_filter) = gf
                                .next(qstate.current_filter().clone())
                                .await?;
                            attempt_seq = attempt_seq.saturating_add(1);
                            let prov = Some(batch.provenance().clone());
                            match owner.guarded_step(batch, n).await? {
                                GuardedStepReport::Committed {
                                    owner_version,
                                    mean_loss,
                                    norms,
                                    drift_warnings,
                                    ..
                                } => {
                                    loss = mean_loss;
                                    step = 1;
                                    count = 1;
                                    if let Some(components) = norms {
                                        report(Progress::ComponentNorms {
                                            peer: id,
                                            run: identity.plan.run_id,
                                            owner_version,
                                            successful_steps: Some(step as u64),
                                            components,
                                        });
                                    }
                                    for (comp_name, dw) in drift_warnings {
                                        report(Progress::ComponentDrift {
                                            peer: id,
                                            run: identity.plan.run_id,
                                            stage: dw.stage,
                                            component: comp_name,
                                            previous_rms: dw.previous_rms,
                                            current_rms: dw.current_rms,
                                            growth_ratio: dw.growth_ratio,
                                            samples: dw.samples,
                                        });
                                    }
                                    break;
                                }
                                GuardedStepReport::Rejected {
                                    violation,
                                    mean_loss,
                                    global_grad_norm,
                                    component_name,
                                    consecutive_rejections,
                                    action,
                                    health,
                                    recovery_generation,
                                    recoveries_used,
                                    max_recoveries,
                                } => {
                                    let tier = match action {
                                        RecoveryAction::SkipBatch | RecoveryAction::Resume => 1,
                                        RecoveryAction::ResetOptimizer => 2,
                                        RecoveryAction::EnterHealMode
                                        | RecoveryAction::FailClosed => 3,
                                    };
                                    emit_step_rejected_events(
                                        &report,
                                        id,
                                        identity.plan.run_id,
                                        violation.stage,
                                        attempt_seq,
                                        step as u64,
                                        &violation,
                                        mean_loss,
                                        global_grad_norm,
                                        component_name,
                                        consecutive_rejections,
                                        tier,
                                        prov.as_ref().map(|p| (p, admitted_filter.as_ref())),
                                    );
                                    if let Some(p) = prov.as_ref()
                                        && let Some(qev) = qstate.on_rejected_batch(
                                            &violation,
                                            health,
                                            true,
                                            attempt_seq,
                                            p,
                                            observed_nonempty,
                                            prepared.corpus.index(),
                                            network.as_ref(),
                                        )
                                    {
                                        report(qev);
                                    }
                                    match action {
                                        RecoveryAction::SkipBatch | RecoveryAction::Resume => continue,
                                        RecoveryAction::ResetOptimizer => {
                                            report(Progress::RecoveryStarted {
                                                peer: id,
                                                tier: 2,
                                                recovery_generation,
                                                recoveries_used,
                                                max_recoveries,
                                                reason: spike_reason_code(violation.reason),
                                            });
                                            match owner.reset_optimizer().await? {
                                                ResetOptimizerOutcome::Reset {
                                                    optimizer_generation,
                                                    effective_lr,
                                                    ..
                                                } => {
                                                    let ov = shared_owner.barrier().await?.owner_version;
                                                    report(Progress::RecoveryCompleted {
                                                        peer: id,
                                                        recovery_generation,
                                                        source: RecoverySource::OptimizerReset,
                                                        owner_version: ov,
                                                        optimizer_generation,
                                                        effective_lr,
                                                    });
                                                }
                                                ResetOptimizerOutcome::EscalatedUnsafe { .. } => {
                                                    let _ = owner.fail_recovery().await;
                                                    report(Progress::RecoveryFailed {
                                                        peer: id,
                                                        recovery_generation,
                                                        recoveries_used,
                                                        cause: RecoveryFailureCode::NoEligibleSource,
                                                    });
                                                    anyhow::bail!(
                                                        "existing weights became unsafe during guarded Gate::Prime"
                                                    );
                                                }
                                            }
                                        }
                                        RecoveryAction::EnterHealMode | RecoveryAction::FailClosed => {
                                            let _ = owner.fail_recovery().await;
                                            let cause = if matches!(action, RecoveryAction::FailClosed) {
                                                RecoveryFailureCode::BudgetExhausted
                                            } else {
                                                RecoveryFailureCode::NoEligibleSource
                                            };
                                            report(Progress::RecoveryFailed {
                                                peer: id,
                                                recovery_generation,
                                                recoveries_used,
                                                cause,
                                            });
                                            anyhow::bail!(
                                                "guarded Gate::Prime failed closed ({cause:?}, reason={:?})",
                                                violation.reason
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        let RuntimeFeeder::Unguarded(ref mut uf) = feeder else {
                            unreachable!();
                        };
                        let batch = uf.next().await?;
                        loss = owner.step(batch, 1, n).await?;
                        step = 1;
                        count = 1;
                    }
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

                if !guarded {
                    let RuntimeFeeder::Unguarded(ref mut uf) = feeder else {
                        unreachable!();
                    };
                    while step < end && !stop.is_cancelled() {
                        let coord = coordinator.as_mut().unwrap();
                        if local.is_some() {
                            ensure!(!coord.any_degraded(), "local discovery degraded");
                        } else {
                            coord.check_terminal_health()?;
                        }
                        coord.launch_due(threshold, false)?;
                        tokio::select! {
                            _ = stop.cancelled() => break,
                            res = coord.next_completion(), if coord.has_pending() => {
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
                                    report(coord.report(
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
                            batch = uf.next(), if steps.is_empty() => {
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
                } else {
                    let RuntimeFeeder::Guarded(ref mut gf) = feeder else {
                        unreachable!();
                    };
                    let mut last_observed_nonempty = 0u64;
                    type GuardedTaskOut = Result<(
                        GuardedStepReport,
                        Option<crate::data::BatchProvenance>,
                        Arc<DocumentFilter>,
                        u64,
                        u64,
                    )>;
                    let mut pending_guarded: JoinSet<GuardedTaskOut> = JoinSet::new();
                    let mut recovery_rx = shared_owner.recovery_watch();
                    let mut handled_recovery_gen = 0u64;

                    while step < end && !stop.is_cancelled() {
                        {
                            let coord = coordinator.as_mut().unwrap();
                            if local.is_some() {
                                ensure!(!coord.any_degraded(), "local discovery degraded");
                            } else {
                                coord.check_terminal_health()?;
                            }
                            coord.launch_due(threshold, false)?;
                        }

                        // P1-02: Refresh filter BEFORE requesting the next guarded window!
                        if pending_guarded.is_empty()
                            && let Some(ev) = qstate.refresh_filter(
                                last_observed_nonempty,
                                prepared.corpus.index(),
                                network.as_ref(),
                            )
                        {
                            report(ev);
                        }

                        let mut maybe_outcome = None;
                        let mut owner_async_recovery = None;
                        tokio::select! {
                            _ = stop.cancelled() => break,
                            Ok(()) = recovery_rx.changed() => {
                                if let Some(notice) = *recovery_rx.borrow_and_update()
                                    && notice.recovery_generation > handled_recovery_gen
                                {
                                    owner_async_recovery = Some(notice);
                                }
                            }
                            res = coordinator.as_mut().unwrap().next_completion(), if coordinator.as_ref().is_some_and(MultiStageCoordinator::has_pending) => {
                                match res {
                                    Ok(Some(ev)) => report(ev),
                                    Ok(None) => {}
                                    Err(err) => {
                                        // P0-03: Check BOTH async recovery_rx AND any in-flight
                                        // guarded_step that may have just latched recovery/fencing
                                        // concurrently with this SPARTA completion!
                                        if let Some(notice) = *recovery_rx.borrow_and_update()
                                            && notice.recovery_generation > handled_recovery_gen
                                        {
                                            owner_async_recovery = Some(notice);
                                        } else if !pending_guarded.is_empty() {
                                            let mut intercepted = false;
                                            while let Some(step_res) = pending_guarded.join_next().await {
                                                match step_res {
                                                    Ok(Ok(
                                                        rej @ (
                                                            GuardedStepReport::Rejected {
                                                                action:
                                                                    RecoveryAction::EnterHealMode
                                                                    | RecoveryAction::FailClosed,
                                                                ..
                                                            },
                                                            _,
                                                            _,
                                                            _,
                                                            _,
                                                        ),
                                                    )) => {
                                                        maybe_outcome = Some(rej);
                                                        intercepted = true;
                                                    }
                                                    Ok(Ok((
                                                        GuardedStepReport::Committed {
                                                            mean_loss, ..
                                                        },
                                                        _,
                                                        _,
                                                        _,
                                                        _,
                                                    ))) => {
                                                        loss += mean_loss;
                                                        count += 1;
                                                        step += 1;
                                                    }
                                                    _ => {}
                                                }
                                            }
                                            if !intercepted {
                                                if let Some(notice) =
                                                    *recovery_rx.borrow_and_update()
                                                    && notice.recovery_generation
                                                        > handled_recovery_gen
                                                {
                                                    owner_async_recovery = Some(notice);
                                                } else {
                                                    return Err(err);
                                                }
                                            }
                                        } else {
                                            return Err(err);
                                        }
                                    }
                                }
                            }
                            result = pending_guarded.join_next(), if !pending_guarded.is_empty() => {
                                match result.unwrap()? {
                                    Ok(out) => maybe_outcome = Some(out),
                                    Err(err) => {
                                        // P0-03: If an async SPARTA Apply/Accept fenced the owner
                                        // right before this guarded_step executed, route into recovery!
                                        if let Some(notice) = *recovery_rx.borrow_and_update()
                                            && notice.recovery_generation > handled_recovery_gen
                                        {
                                            owner_async_recovery = Some(notice);
                                        } else {
                                            return Err(err);
                                        }
                                    }
                                }
                            }
                            _ = async {
                                if let Some(rx) = qwatch.as_mut() {
                                    let _ = rx.changed().await;
                                } else {
                                    std::future::pending::<()>().await;
                                }
                            } => {
                                if let Some(ev) = qstate.refresh_filter(
                                    last_observed_nonempty,
                                    prepared.corpus.index(),
                                    network.as_ref(),
                                ) {
                                    report(ev);
                                }
                            }
                            batch_res = gf.next(qstate.current_filter().clone()), if pending_guarded.is_empty() => {
                                let (batch, obs_nonempty, admitted_filter) = batch_res?;
                                last_observed_nonempty = last_observed_nonempty.max(obs_nonempty);
                                attempt_seq = attempt_seq.saturating_add(1);
                                let this_attempt = attempt_seq;
                                let prov = Some(batch.provenance().clone());
                                let owner_c = owner.clone();
                                pending_guarded.spawn(async move {
                                    let rep = owner_c.guarded_step(batch, n).await?;
                                    Ok((rep, prov, admitted_filter, this_attempt, obs_nonempty))
                                });
                            }
                            maybe_ch = stage_changes.recv(), if stage_changes_open => {
                                if maybe_ch.is_none() {
                                    stage_changes_open = false;
                                }
                            }
                            _ = tick.tick() => {}
                        }

                        // P0-03 & High P1-1: If an async owner command (SPARTA Apply/Accept)
                        // discovered unsafe weights while no guarded step returned yet, drain
                        // any in-flight guarded step FIRST, preserving any genuine rejection
                        // and its provenance before synthesizing an ExistingParameter trigger!
                        if maybe_outcome.is_none()
                            && let Some(notice) = owner_async_recovery
                        {
                            while let Some(res) = pending_guarded.join_next().await {
                                match res {
                                    Ok(Ok((GuardedStepReport::Committed { mean_loss, .. }, _, _, _, _))) => {
                                        loss += mean_loss;
                                        count += 1;
                                        step += 1;
                                    }
                                    Ok(Ok(rej @ (GuardedStepReport::Rejected { .. }, _, _, _, _))) => {
                                        maybe_outcome = Some(rej);
                                    }
                                    _ => {}
                                }
                            }
                            if maybe_outcome.is_none() {
                                maybe_outcome = Some((
                                    GuardedStepReport::Rejected {
                                        violation: crate::core::GuardViolation {
                                            reason: notice.reason,
                                            source: crate::core::SpikeSource::ExistingParameter,
                                            stage: None,
                                            component: None,
                                            observed: None,
                                            non_finite: None,
                                            median: None,
                                            mad: None,
                                            threshold: None,
                                            accepted_samples: step,
                                            existing_weights_unsafe: true,
                                        },
                                        mean_loss: None,
                                        global_grad_norm: None,
                                        component_name: None,
                                        consecutive_rejections: 0,
                                        action: notice.action,
                                        health: super::recovery::WorkerHealth::Quiescing,
                                        recovery_generation: notice.recovery_generation,
                                        recoveries_used: notice.recoveries_used,
                                        max_recoveries: notice.max_recoveries,
                                    },
                                    None,
                                    qstate.current_filter().clone(),
                                    attempt_seq,
                                    last_observed_nonempty,
                                ));
                            }
                        }

                        if let Some((rep, prov, admitted_filter, this_attempt, obs_nonempty)) = maybe_outcome {
                            match rep {
                                GuardedStepReport::Committed {
                                    owner_version,
                                    mean_loss,
                                    norms,
                                    drift_warnings,
                                    ..
                                } => {
                                    loss += mean_loss;
                                    count += 1;
                                    step += 1;
                                    if let Some(components) = norms {
                                        report(Progress::ComponentNorms {
                                            peer: id,
                                            run: identity.plan.run_id,
                                            owner_version,
                                            successful_steps: Some(step as u64),
                                            components,
                                        });
                                    }
                                    for (comp_name, dw) in drift_warnings {
                                        report(Progress::ComponentDrift {
                                            peer: id,
                                            run: identity.plan.run_id,
                                            stage: dw.stage,
                                            component: comp_name,
                                            previous_rms: dw.previous_rms,
                                            current_rms: dw.current_rms,
                                            growth_ratio: dw.growth_ratio,
                                            samples: dw.samples,
                                        });
                                    }
                                    // Solo periodic known-good checkpointing (ADR 011 §9.10).
                                    if let Some(hist) = solo_history.as_mut()
                                        && (step as u64)
                                            .is_multiple_of(recovery_cfg.local_snapshot_every)
                                    {
                                        hist.snapshot_and_verify(
                                            &shared_owner,
                                            &identity,
                                            owner_version,
                                            step as u64,
                                        )
                                        .await?;
                                    }
                                    if step < end && step.is_multiple_of(self.sync_every) {
                                        let (version, val) = owner.evaluate().await?;
                                        let rate =
                                            step as f64 * n as f64 / start.elapsed().as_secs_f64();
                                        report(coordinator.as_ref().unwrap().report(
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
                                GuardedStepReport::Rejected {
                                    violation,
                                    mean_loss,
                                    global_grad_norm,
                                    component_name,
                                    consecutive_rejections,
                                    action,
                                    health,
                                    recovery_generation,
                                    recoveries_used,
                                    max_recoveries,
                                } => {
                                    let tier = match action {
                                        RecoveryAction::SkipBatch | RecoveryAction::Resume => 1,
                                        RecoveryAction::ResetOptimizer => 2,
                                        RecoveryAction::EnterHealMode
                                        | RecoveryAction::FailClosed => 3,
                                    };
                                    emit_step_rejected_events(
                                        &report,
                                        id,
                                        identity.plan.run_id,
                                        violation.stage,
                                        this_attempt,
                                        step as u64,
                                        &violation,
                                        mean_loss,
                                        global_grad_norm,
                                        component_name,
                                        consecutive_rejections,
                                        tier,
                                        prov.as_ref().map(|p| (p, admitted_filter.as_ref())),
                                    );
                                    if let Some(p) = prov.as_ref()
                                        && let Some(qev) = qstate.on_rejected_batch(
                                            &violation,
                                            health,
                                            true,
                                            this_attempt,
                                            p,
                                            obs_nonempty,
                                            prepared.corpus.index(),
                                            network.as_ref(),
                                        )
                                    {
                                        report(qev);
                                    }

                                    let mut need_tier3: Option<(u64, u32, u32)> = None;
                                    match action {
                                        RecoveryAction::SkipBatch | RecoveryAction::Resume => {}
                                        RecoveryAction::ResetOptimizer => {
                                            report(Progress::RecoveryStarted {
                                                peer: id,
                                                tier: 2,
                                                recovery_generation,
                                                recoveries_used,
                                                max_recoveries,
                                                reason: spike_reason_code(violation.reason),
                                            });
                                            match owner.reset_optimizer().await? {
                                                ResetOptimizerOutcome::Reset {
                                                    optimizer_generation,
                                                    effective_lr,
                                                    ..
                                                } => {
                                                    let ov =
                                                        shared_owner.barrier().await?.owner_version;
                                                    report(Progress::RecoveryCompleted {
                                                        peer: id,
                                                        recovery_generation,
                                                        source: RecoverySource::OptimizerReset,
                                                        owner_version: ov,
                                                        optimizer_generation,
                                                        effective_lr,
                                                    });
                                                }
                                                ResetOptimizerOutcome::EscalatedUnsafe {
                                                    action: esc_action,
                                                    recovery_generation: esc_gen,
                                                    recoveries_used: esc_used,
                                                    max_recoveries: esc_max,
                                                    ..
                                                } => {
                                                    if matches!(
                                                        esc_action,
                                                        RecoveryAction::FailClosed
                                                    ) {
                                                        let _ = owner.fail_recovery().await;
                                                        report(Progress::RecoveryFailed {
                                                            peer: id,
                                                            recovery_generation: esc_gen,
                                                            recoveries_used: esc_used,
                                                            cause: RecoveryFailureCode::BudgetExhausted,
                                                        });
                                                        anyhow::bail!(
                                                            "recovery budget exhausted ({esc_used}/{esc_max}) after unsafe existing weights at attempt {this_attempt}"
                                                        );
                                                    }
                                                    need_tier3 = Some((esc_gen, esc_used, esc_max));
                                                }
                                            }
                                        }
                                        RecoveryAction::EnterHealMode => {
                                            need_tier3 = Some((
                                                recovery_generation,
                                                recoveries_used,
                                                max_recoveries,
                                            ));
                                        }
                                        RecoveryAction::FailClosed => {
                                            let _ = owner.fail_recovery().await;
                                            report(Progress::RecoveryFailed {
                                                peer: id,
                                                recovery_generation,
                                                recoveries_used,
                                                cause: RecoveryFailureCode::BudgetExhausted,
                                            });
                                            anyhow::bail!(
                                                "spike guard failed closed: recovery budget exhausted ({recoveries_used}/{max_recoveries}) at attempt {this_attempt} (reason={:?})",
                                                violation.reason
                                            );
                                        }
                                    }

                                    if let Some((rec_gen, rec_used, rec_max)) = need_tier3 {
                                        handled_recovery_gen = handled_recovery_gen.max(rec_gen);
                                        report(Progress::RecoveryStarted {
                                            peer: id,
                                            tier: 3,
                                            recovery_generation: rec_gen,
                                            recoveries_used: rec_used,
                                            max_recoveries: rec_max,
                                            reason: spike_reason_code(violation.reason),
                                        });
                                        // Quiesce active SPARTA tasks before healing!
                                        if let Some(c) = coordinator.as_mut() {
                                            c.abort_and_reap().await;
                                        }
                                        let (active_gen, _owner_ver, _stage_stamps) =
                                            owner.begin_recovery(violation.reason).await?;
                                        if let Some(hist) = solo_history.as_ref() {
                                            // Solo Tier 3: rollback to most recent verified KnownGoodImage (ADR 011 §9.10).
                                            let mut restored = None;
                                            let mut last_err = None;
                                            for cand in hist.candidates_newest_first() {
                                                let id_c = identity.clone();
                                                let cand_c = cand.clone();
                                                let ver_res = tokio::task::spawn_blocking(move || {
                                                    verify_solo_candidate(&cand_c, &id_c)
                                                })
                                                .await?;
                                                if let Err(e) = ver_res {
                                                    last_err = Some(e);
                                                    continue;
                                                }
                                                match owner
                                                    .install_recovery_checkpoint(
                                                        cand.path.clone(),
                                                        cand.artifact_sha256,
                                                        active_gen,
                                                    )
                                                    .await
                                                {
                                                    Ok((new_stamp, opt_gen, eff_lr)) => {
                                                        restored =
                                                            Some((cand, new_stamp, opt_gen, eff_lr));
                                                        break;
                                                    }
                                                    Err(e) => {
                                                        last_err = Some(e);
                                                    }
                                                }
                                            }
                                            if let Some((_cand, new_stamp, opt_gen, eff_lr)) =
                                                restored
                                            {
                                                report(Progress::RecoveryProgress {
                                                    peer: id,
                                                    recovery_generation: active_gen,
                                                    stage: None,
                                                    source: RecoverySource::SoloCheckpoint,
                                                    completed_partitions: 1,
                                                    required_partitions: 1,
                                                    discarded_credit: 0,
                                                });
                                                report(Progress::RecoveryCompleted {
                                                    peer: id,
                                                    recovery_generation: active_gen,
                                                    source: RecoverySource::SoloCheckpoint,
                                                    owner_version: new_stamp.owner_version,
                                                    optimizer_generation: opt_gen,
                                                    effective_lr: eff_lr,
                                                });
                                            } else {
                                                let _ = owner.fail_recovery().await;
                                                report(Progress::RecoveryFailed {
                                                    peer: id,
                                                    recovery_generation: active_gen,
                                                    recoveries_used: rec_used,
                                                    cause: RecoveryFailureCode::VerificationFailed,
                                                });
                                                anyhow::bail!(
                                                    "solo Tier 3 rollback failed closed: no verified known-good checkpoint available ({last_err:?})"
                                                );
                                            }
                                        } else if let Some(net) = network.as_ref() {
                                            // Clustered Tier 3 healing: retire normal sessions + pipeline publisher,
                                            // run verified Observer / receive-only SPARTA pull healing, and resume (ADR 011 §§9.8–9.11).
                                            let discarded_credit: u64 = coordinator
                                                .as_ref()
                                                .map(|c| {
                                                    c.controls()
                                                        .iter()
                                                        .map(|(_, ctrl)| {
                                                            ctrl.progress().since_sync_tokens
                                                        })
                                                        .max()
                                                        .unwrap_or(0)
                                                })
                                                .unwrap_or(0);
                                            if let Some(p) = pipe_pub.take() {
                                                p.close().await;
                                            }
                                            if let Some(old_coord) = coordinator.take() {
                                                let old_sessions = old_coord.close().await;
                                                for s in old_sessions {
                                                    if let Ok(stage) = Arc::try_unwrap(s) {
                                                        let _ = stage.close().await;
                                                    }
                                                }
                                            }
                                            let baseline_rounds: std::collections::BTreeMap<
                                                crate::models::spec::StageId,
                                                u64,
                                            > = _stage_stamps
                                                .iter()
                                                .map(|s| (s.stage_id, s.stage_round))
                                                .collect();
                                            // P0-06: Only inherit unqualified startup peer trust
                                            // (NEVER when startup was pinned to a single snapshot_id!).
                                            let inherited_obs = opts
                                                .bootstrap_from_observer
                                                .as_ref()
                                                .filter(|b| b.snapshot_id.is_none())
                                                .map(|b| b.peer);
                                            match run_clustered_tier3_healing(
                                                net,
                                                &identity,
                                                RecoveryTarget::Full(&owner),
                                                _owner_ver,
                                                active_gen,
                                                &baseline_rounds,
                                                &recovery_cfg,
                                                safety.recovery_observer.as_ref(),
                                                inherited_obs,
                                                self.bandwidth_mbps,
                                                self.wire_precision,
                                                discarded_credit,
                                                &stop,
                                                &report,
                                            )
                                            .await
                                            {
                                                Ok(healed) => {
                                                    // Resume §9.11: rejoin normal trainer stage sessions with zero fresh credit!
                                                    let resume_dl = tokio::time::Instant::now()
                                                        + self.startup_timeout;
                                                    let mut new_sessions = Vec::with_capacity(
                                                        usize::from(stage_count),
                                                    );
                                                    for sid in 0..stage_count {
                                                        let mut init = LocalProgress::trainer(
                                                            self.bandwidth_mbps,
                                                        );
                                                        let sr = healed
                                                            .stamp
                                                            .stages
                                                            .get(usize::from(sid))
                                                            .map_or(0, |s| s.stage_round);
                                                        init.stage_round = sr;
                                                        init.closed_round = sr;
                                                        let sess = net
                                                            .join_stage(
                                                                identity.plan.run_id,
                                                                sid,
                                                                init,
                                                            )
                                                            .await?;
                                                        let rem = resume_dl
                                                            .saturating_duration_since(
                                                                tokio::time::Instant::now(),
                                                            );
                                                        sess.wait_ready(rem).await?;
                                                        new_sessions.push((
                                                            Arc::new(sess),
                                                            StageBinding {
                                                                run: identity.plan.run_id,
                                                                stage: sid,
                                                                layout: identity.layouts
                                                                    [usize::from(sid)],
                                                            },
                                                        ));
                                                    }
                                                    let (new_coord, new_changes) =
                                                        MultiStageCoordinator::new(
                                                            new_sessions,
                                                            shared_owner.clone(),
                                                            WireCodec::ExpSplitZstd(
                                                                self.wire_precision,
                                                            ),
                                                            identity.plan.policy.limits,
                                                        )?;
                                                    coordinator = Some(new_coord);
                                                    stage_changes = new_changes;
                                                    stage_changes_open = true;
                                                    shared_owner
                                                        .set_controls(
                                                            coordinator.as_ref().unwrap().controls(),
                                                        )
                                                        .await?;
                                                    if stage_count >= 2 {
                                                        let next_ep =
                                                            net.next_pipeline_service_epoch()?;
                                                        pipe_pub = Some(
                                                            super::partial::PipelinePublisher::start(
                                                                net.clone(),
                                                                &identity,
                                                                crate::net::protocol::pipeline_directory::ContactRole::Full,
                                                                false,
                                                                next_ep,
                                                                0,
                                                                0,
                                                            )
                                                            .await?,
                                                        );
                                                    }
                                                    // P1-10: Reopen owner publication fence ONLY
                                                    // after sessions, coordinator, controls, and
                                                    // pipeline publisher are completely live!
                                                    let final_lr =
                                                        owner.finish_recovery(active_gen).await?;
                                                    handled_recovery_gen =
                                                        handled_recovery_gen.max(active_gen);
                                                    report(Progress::RecoveryCompleted {
                                                        peer: id,
                                                        recovery_generation: active_gen,
                                                        source: healed.source,
                                                        owner_version: healed.stamp.owner_version,
                                                        optimizer_generation: healed
                                                            .optimizer_generation,
                                                        effective_lr: final_lr,
                                                    });
                                                }
                                                Err(heal_err) => {
                                                    let _ = owner.fail_recovery().await;
                                                    report(Progress::RecoveryFailed {
                                                        peer: id,
                                                        recovery_generation: active_gen,
                                                        recoveries_used: rec_used,
                                                        cause: heal_err.code,
                                                    });
                                                    return Err(heal_err.error.context(format!(
                                                        "clustered Tier 3 healing failed closed at attempt {this_attempt} (reason={:?})",
                                                        violation.reason
                                                    )));
                                                }
                                            }
                                        } else {
                                            let _ = owner.fail_recovery().await;
                                            report(Progress::RecoveryFailed {
                                                peer: id,
                                                recovery_generation: active_gen,
                                                recoveries_used: rec_used,
                                                cause: RecoveryFailureCode::NoEligibleSource,
                                            });
                                            anyhow::bail!(
                                                "Tier 3 healing found no eligible source at attempt {this_attempt} (reason={:?})",
                                                violation.reason
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // P0-11: Reconcile any already-submitted in-flight GuardedStep BEFORE
                    // evaluating/saving so a committed step on shutdown is never miscounted!
                    while let Some(res) = pending_guarded.join_next().await {
                        if let Ok(Ok((GuardedStepReport::Committed { mean_loss, .. }, _, _, _, _))) =
                            res
                        {
                            loss += mean_loss;
                            count += 1;
                            step += 1;
                        }
                    }
                }
                if self.leave_at.is_some() || stop.is_cancelled() {
                    report(Progress::Leaving(step));
                }
                if let Some(coord) = coordinator.as_mut() {
                    coord.drain(&report).await?;
                    if self.leave_at.is_none() && !stop.is_cancelled() {
                        coord.launch_due(threshold, true)?;
                        coord.drain(&report).await?;
                    }
                    if local.is_some() {
                        ensure!(!coord.any_degraded(), "local discovery degraded");
                    }
                }
                if guarded
                    && let Some(v) = owner.verify_existing_weights().await?
                {
                    let _ = owner.fail_recovery().await;
                    anyhow::bail!(
                        "refusing to save unsafe final weights after training: {v:?}"
                    );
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
                if let Some(coord) = coordinator.as_ref() {
                    report(coord.report(
                        &name,
                        step,
                        version,
                        mean_loss,
                        val,
                        step as f64 * n as f64 / start.elapsed().as_secs_f64(),
                        true,
                    ));
                }
                report(Progress::Saved(path, saving.elapsed().as_millis() as u64));
                if let Some(hist) = solo_history.as_mut() {
                    hist.cleanup_owned();
                }
                Ok::<_, anyhow::Error>(())
            }
            .await;

            steps.shutdown().await;
            if let Some(p) = pipe_pub.take() {
                p.close().await;
            }
            if let Some(coord) = coordinator.take() {
                owned_sessions = coord.close().await;
            }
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

/// Atomically writes a verified [`RunPlan`] JSON file via a same-directory no-clobber temporary.
pub fn write_run_plan_atomic(plan: &RunPlan, path: &Path) -> Result<()> {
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
