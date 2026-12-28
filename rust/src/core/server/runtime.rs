//! Drive local FP32 `AdamW` steps and asynchronous, consensus-free SPARTA rounds
//! for any [`ModelSpec`] implementation.
//!
//! Each trainer loads its model stages into independent FP32 `VarStore`s,
//! samples an independent seeded token stream over the corpus (no rank/size
//! dependency), runs chunked FP32 cross-entropy backward steps with global
//! gradient clipping across all hosted stages, and periodically exchanges 5%
//! SPARTA partitions with live stage peers via ephemeral 1-round matchmaking
//! and fault-tolerant partitioned AllReduce.

use crate::{
    core::{
        Progress,
        averaging::state_averager_sparta::{StageBinding, Synchronizer},
        server::owner::ModelOwner,
    },
    models::spec::{LoadScope, ModelSpec, Split},
    net::{
        Transport,
        protocol::{check_size, progress::LocalProgress, sentinel::SentinelConfig},
    },
    tch::{WireCodec, WirePrecision},
};
use anyhow::{Context, Result, ensure};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinSet,
};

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
        let pipeline = model.pipeline(&self.split)?;
        match &self.participation {
            Participation::Solo => ensure!(
                !self.internet && self.leave_at.is_none(),
                "solo training cannot use group settings"
            ),
            Participation::Create(size) => {
                check_size(*size)?;
                ensure!(
                    pipeline.stage_count() == 1,
                    "multi-stage networked training requires multi-stage transport (Slice 2C)"
                );
            }
            Participation::Join(invite) => {
                invite.validate_scope(self.internet)?;
                ensure!(
                    pipeline.stage_count() == 1,
                    "multi-stage networked training requires multi-stage transport (Slice 2C)"
                );
            }
        }
        let max_context = usize::try_from(meta.tokens.max_context)
            .context("model max_context overflows usize")?;
        ensure!(
            (1..=max_context).contains(&self.context),
            "context must be 1..={max_context}"
        );
        ensure!((1..=128).contains(&self.batch), "batch must be 1..=128");
        ensure!((1..=256).contains(&self.threads), "threads must be 1..=256");
        ensure!(
            (1..=1_000_000_000).contains(&self.steps) && self.sync_every > 0,
            "invalid step count or sync interval"
        );
        if let Some(step) = self.leave_at {
            ensure!(
                step > 0 && step <= self.steps,
                "departure step must be within 1..=steps"
            );
        }
        ensure!(self.lr.is_finite() && self.lr > 0., "invalid learning rate");
        ensure!(
            (Duration::from_secs(1)..=Duration::from_secs(86400)).contains(&self.timeout),
            "timeout must be 1..=86400 seconds"
        );
        ensure!(
            self.bandwidth_mbps.is_finite() && self.bandwidth_mbps >= 0.,
            "invalid bandwidth"
        );
        ensure!(
            (Duration::from_secs(1)..=Duration::from_secs(86400)).contains(&self.startup_timeout),
            "invalid startup timeout"
        );
        self.sentinel.validate()?;
        if let Some(relay) = &self.relay {
            relay
                .parse::<crate::net::RelayUrl>()
                .with_context(|| format!("invalid relay URL: {relay}"))?;
        }
        let n = self
            .batch
            .checked_mul(self.context)
            .context("batch overflow")?;
        n.checked_mul(4)
            .and_then(|x| x.checked_add(1))
            .context("window overflow")?;
        n.checked_mul(self.sync_every)
            .context("sync threshold overflow")?;
        Ok(())
    }

    /// Runs a direct trainer for `model`, cleaning up the owner, feeder and router on all exits.
    pub async fn run<M: ModelSpec>(self, model: M, report: impl Fn(Progress)) -> Result<()> {
        self.run_inner(model, None, report).await
    }

    /// Runs a prebound worker for `model` under the one-time local startup gate.
    pub async fn run_local<M: ModelSpec>(
        self,
        model: M,
        worker: LocalWorker,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.run_inner(model, Some(worker), report).await
    }

    async fn run_inner<M: ModelSpec>(
        self,
        model: M,
        mut local: Option<LocalWorker>,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.validate(&model)?;
        let expected_local_peers = if let Some(worker) = local.as_ref() {
            let pipeline = model.pipeline(&self.split)?;
            ensure!(
                pipeline.stage_count() == 1,
                "multi-stage local networking requires multi-stage transport (Slice 2C)"
            );
            ensure!(!self.internet, "local worker cannot enable internet mode");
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
        let mut session = None;
        let mut saved = None;
        let result = async {
            let (owner, prepared, handle) = ModelOwner::start(model, self.clone(), index).await?;
            owner_thread = Some(handle);
            let mut cohort = None;
            if let Some(worker) = local.as_mut() {
                let expected = expected_local_peers.unwrap();
                let roster = (&mut worker.roster).await?;
                ensure!(
                    roster.len() == expected,
                    "local roster size {} != expected {expected}",
                    roster.len()
                );
                let ids: std::collections::BTreeSet<_> =
                    roster.iter().map(|a| *a.id.as_bytes()).collect();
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
                let opts = crate::net::TransportOptions {
                    internet: self.internet,
                    relay,
                    serve_relay: self.serve_relay,
                    sentinel: self.sentinel,
                };
                network = match &self.participation {
                    Participation::Solo => None,
                    Participation::Create(_) => Some(Transport::create_with_options(opts).await?),
                    Participation::Join(invite) => {
                        Some(Transport::join_with_options(invite.clone(), opts).await?)
                    }
                };
            }
            let start = Instant::now();
            if let Some(t) = &network {
                let stage = t
                    .join_stage(prepared.run, 0, LocalProgress::trainer(self.bandwidth_mbps))
                    .await?;
                let peers = match self.participation {
                    Participation::Create(n) => n,
                    _ => 2,
                };
                if local.is_none() {
                    report(Progress::Invite {
                        ticket: stage.invite(),
                        peers,
                    });
                }
                let wait = if local.is_some() {
                    self.startup_timeout
                } else {
                    self.timeout.min(Duration::from_secs(30))
                };
                stage.wait_for_peers(peers - 1, wait).await;
                session = Some(Arc::new(stage));
            }
            let discovery_ms = start.elapsed().as_millis();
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

            let stage0_layout = *prepared
                .stage_layouts
                .first()
                .context("pipeline must contain at least one stage")?;
            let validation_loss = owner.evaluate().await?.1;
            report(Progress::Started {
                name: name.clone(),
                run: prepared.run,
                layout: stage0_layout,
                stages: prepared.pipeline.stage_count(),
                device: format!("{:?}", prepared.device),
                peers: session.as_ref().map_or(1, |s| s.live_remote_trainers() + 1),
                parameters: prepared.parameters,
                documents: prepared.corpus.documents(),
                validation_loss,
                timings: format!("{} discovery_ms={discovery_ms}", prepared.timings),
            });
            let mut sync = Synchronizer::new(
                session.clone(),
                owner.clone(),
                StageBinding {
                    run: prepared.run,
                    stage: 0,
                    layout: stage0_layout,
                },
                WireCodec::ExpSplitZstd(self.wire_precision),
                self.timeout,
            )?;
            let mut feeder = prepared
                .corpus
                .stream(seed, self.batch, self.context, workers)?
                .feed()?;
            let n = (self.batch * self.context) as u64;
            let threshold = n * self.sync_every as u64;
            let controls: Vec<_> = session.iter().map(|s| s.control()).collect();
            let mut loss = 0.;
            let mut count = 0usize;
            let mut step = 0usize;
            let start = Instant::now();
            let mut steps = JoinSet::new();
            let train = async {
                if let Some(w) = local.as_mut() {
                    let mut live = session.as_ref().unwrap().remotes().ids;
                    live.insert(id.unwrap());
                    ensure!(
                        Some(&live) == cohort.as_ref(),
                        "local cohort discovery incomplete"
                    );
                    w.ready
                        .send(Startup::Ready(live.into_iter().collect()))
                        .await?;
                    ensure!(w.gate.recv().await == Some(Gate::Prime), "expected Prime");
                    let batch = feeder.next().await?;
                    loss = owner.step(batch, 1, controls.clone(), n).await?;
                    step = 1;
                    count = 1;
                    w.ready.send(Startup::Primed(n)).await?;
                    ensure!(w.gate.recv().await == Some(Gate::Go), "expected Go");
                }
                let end = self.leave_at.unwrap_or(self.steps);
                let mut tick = tokio::time::interval(Duration::from_millis(100));
                while step < end {
                    if local.is_some() {
                        ensure!(
                            !session.as_ref().unwrap().degraded(),
                            "local discovery degraded"
                        );
                    }
                    sync.try_launch(threshold, false)?;
                    tokio::select! {
                        biased;
                        result = sync.pending.join_next(), if !sync.pending.is_empty() => {
                            sync.finish_pending(result.unwrap()??, &report);
                        }
                        result = steps.join_next(), if !steps.is_empty() => {
                            loss += result.unwrap()??;
                            count += 1;
                            step += 1;
                            if step < end && step.is_multiple_of(self.sync_every) {
                                let (version, val) = owner.evaluate().await?;
                                let rate = step as f64 * n as f64 / start.elapsed().as_secs_f64();
                                report(sync.report(&name, step, version, loss / count as f64, val, rate, false));
                                count = 0;
                                loss = 0.;
                            }
                        }
                        batch = feeder.next(), if steps.is_empty() => {
                            let batch = batch?;
                            let owner = owner.clone();
                            let publishers = controls.clone();
                            let next = step + 1;
                            steps.spawn(async move {
                                owner.step(batch, next, publishers, n).await
                            });
                        }
                        _ = async {
                            if let Some(s) = &session {
                                s.changed().await;
                            } else {
                                std::future::pending::<()>().await;
                            }
                        } => {}
                        _ = tick.tick() => {}
                    }
                }
                if self.leave_at.is_some() {
                    report(Progress::Leaving(step));
                }
                sync.drain(&report).await?;
                if self.leave_at.is_none() {
                    sync.try_launch(threshold, true)?;
                    sync.drain(&report).await?;
                }
                if local.is_some() {
                    ensure!(
                        !session.as_ref().unwrap().degraded(),
                        "local discovery degraded"
                    );
                }
                let (version, val) = owner.evaluate().await?;
                let run = blake3::Hash::from_bytes(prepared.run);
                let retired = if self.leave_at.is_some() {
                    format!("retired-{step}-")
                } else {
                    String::new()
                };
                let prefix = format!("{retired}{run}-{name}");
                let saving = Instant::now();
                let path = owner
                    .save(LoadScope::Full, version, self.out.clone(), prefix)
                    .await?;
                saved = Some(path.clone());
                report(sync.report(
                    &name,
                    step,
                    version,
                    loss / count as f64,
                    val,
                    step as f64 * n as f64 / start.elapsed().as_secs_f64(),
                    true,
                ));
                report(Progress::Saved(path, saving.elapsed().as_millis() as u64));
                Ok::<_, anyhow::Error>(())
            }.await;
            steps.shutdown().await;
            sync.close().await;
            tokio::task::spawn_blocking(move || drop(feeder)).await?;
            train
        }.await;
        let mut failures = vec![];
        if let Some(s) = session
            && let Some(stage) = Arc::into_inner(s)
            && let Err(e) = stage.close().await
        {
            failures.push(e.to_string());
        }
        if let Some(t) = network
            && let Err(e) = t.shutdown().await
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
    /// Exact live cohort including the local endpoint.
    Ready(Vec<[u8; 32]>),
    /// Successful first step and token count.
    Primed(u64),
}
