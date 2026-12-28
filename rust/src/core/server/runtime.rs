//! Drive local FP32 `AdamW` steps and asynchronous, consensus-free SPARTA rounds.
//!
//! Each trainer loads `OLMicro` into FP32 master parameters, samples an
//! independent seeded token stream over the corpus (no rank/size dependency),
//! runs chunked FP32 cross-entropy backward steps, and periodically exchanges
//! 5% SPARTA partitions with live stage peers via ephemeral 1-round matchmaking
//! and fault-tolerant partitioned AllReduce.

use crate::{
    core::{
        Progress, averaging::state_averager_sparta::Synchronizer,
        optimization::optimizer_sparta_async_nstep::optimize,
    },
    data::{Corpus, HostBatch},
    models::olmicro::{
        LoadedOlmicro, Olmicro,
        arguments::{self, CONTEXT},
        save_atomic,
    },
    net::{
        Transport,
        protocol::{
            check_size, progress::LocalProgress, scheduling::StageControl, sentinel::SentinelConfig,
        },
    },
    tch::{PARTITION_VERSION, PARTITIONS, Sparta, WireCodec, WirePrecision},
};
use anyhow::{Context, Result, ensure};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
use tch::{
    Device, Kind, Tensor,
    nn::{self, OptimizerConfig},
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

/// Paths, optimizer settings, and networking options for one trainer.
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
    /// Checks settings before allocating the model or opening an endpoint.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid dimensions, timing, membership, or optimizer settings.
    pub fn validate(&self) -> Result<()> {
        match &self.participation {
            Participation::Solo => ensure!(
                !self.internet && self.leave_at.is_none(),
                "solo training cannot use group settings"
            ),
            Participation::Create(size) => check_size(*size)?,
            Participation::Join(invite) => invite.validate_scope(self.internet)?,
        }
        ensure!(
            (1..=CONTEXT).contains(&self.context),
            "context must be 1..={CONTEXT}"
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
struct RunDescriptorV2<'a> {
    config: &'a TrainingConfig,
    corpus: [u8; 32],
    layout: [u8; 32],
    weights: [u8; 32],
}
impl RunDescriptorV2<'_> {
    fn digest(&self) -> Result<[u8; 32]> {
        let c = self.config;
        let mut h = blake3::Hasher::new();
        for bytes in [
            b"agora-run-v2".as_slice(),
            crate::net::SPARTA_ALPN,
            arguments::REVISION.as_bytes(),
            b"OLMicro-v1/fp32/AdamW-default/clip1",
            b"physical100:99/skip-null-empty/shuffle-v2/256/2097152",
        ] {
            h.update(&u32::try_from(bytes.len())?.to_le_bytes())
                .update(bytes);
        }
        for digest in [
            arguments::pinned_digest("config.json")?,
            arguments::pinned_digest("tokenizer.json")?,
            self.corpus,
            self.weights,
            self.layout,
        ] {
            h.update(&digest);
        }
        h.update(&arguments::EOS.to_le_bytes())
            .update(&PARTITION_VERSION.to_le_bytes());
        for n in [
            PARTITIONS as u64,
            c.partition_seed,
            c.batch as u64,
            c.context as u64,
            c.lr.to_bits(),
            c.sync_every as u64,
        ] {
            h.update(&n.to_le_bytes());
        }
        h.update(&[
            1,
            match c.wire_precision {
                WirePrecision::Fp24 => 0,
                WirePrecision::Fp32 => 1,
            },
        ]);
        Ok(*h.finalize().as_bytes())
    }
}
struct Prepared {
    corpus: Corpus,
    run: [u8; 32],
    layout: [u8; 32],
    device: Device,
    parameters: usize,
    timings: String,
}
pub(crate) struct OwnerState {
    bundle: LoadedOlmicro,
    optimizer: nn::Optimizer,
    pub sparta: Sparta,
    validation: Vec<(Tensor, Tensor)>,
    pub version: u64,
}
impl OwnerState {
    fn load(c: &TrainingConfig, index: usize) -> Result<(Self, Prepared)> {
        tch::set_num_threads(c.threads);
        let start = Instant::now();
        let index_data = crate::data::CorpusIndex::inspect(&c.data)?;
        let inspect_ms = start.elapsed().as_millis();
        let start = Instant::now();
        let corpus = Corpus::with_index(index_data, &c.model_dir)?;
        let tokenizer_ms = start.elapsed().as_millis();
        let windows = corpus.validation_batches(c.batch, c.context, 4)?;
        let device = c.device.resolve(index)?;
        let validation = windows
            .iter()
            .map(|batch| batch.to_device(device))
            .collect::<Result<_>>()?;
        let start = Instant::now();
        let bundle = Olmicro::load(&c.model_dir, device, c.weights.as_deref())?;
        let optimizer = nn::AdamW::default().build(&bundle.store, c.lr)?;
        let model_ms = start.elapsed().as_millis();
        let parameters = bundle
            .store
            .trainable_variables()
            .iter()
            .map(Tensor::numel)
            .sum();
        let start = Instant::now();
        let mut sparta = Sparta::new(&bundle.store, c.partition_seed)?;
        let sparta_ms = start.elapsed().as_millis();
        let start = Instant::now();
        if !matches!(c.participation, Participation::Solo) {
            sparta.prepare_indices(1)?;
        }
        let warmup_ms = start.elapsed().as_millis();
        let layout = sparta.layout_fingerprint();
        let run = RunDescriptorV2 {
            config: c,
            corpus: *corpus.id.as_bytes(),
            layout,
            weights: bundle.source_digest,
        }
        .digest()?;
        let timings = format!(
            "requested={:?} inspect_ms={inspect_ms} tokenizer_ms={tokenizer_ms} model_ms={model_ms} sparta_ms={sparta_ms} warmup_ms={warmup_ms}",
            c.device
        );
        Ok((
            Self {
                bundle,
                optimizer,
                sparta,
                validation,
                version: 1,
            },
            Prepared {
                corpus,
                run,
                layout,
                device,
                parameters,
                timings,
            },
        ))
    }
    fn step(
        &mut self,
        batch: HostBatch,
        step: usize,
        control: Option<StageControl>,
        n: u64,
    ) -> Result<f64> {
        let (x, y) = batch.to_device(self.bundle.store.device())?;
        let value = optimize(&self.bundle.model, &mut self.optimizer, &x, &y, step)?;
        self.version += 1;
        if let Some(c) = control {
            c.record_step(n)?;
        }
        Ok(value)
    }
    fn evaluate(&mut self) -> Result<(u64, f64)> {
        let _ng = tch::no_grad_guard();
        let losses = self
            .validation
            .iter()
            .map(|(x, y)| self.bundle.model.loss(x, y))
            .collect::<Vec<_>>();
        let loss = Tensor::stack(&losses, 0)
            .mean(Kind::Float)
            .f_double_value(&[])?;
        ensure!(loss.is_finite(), "non-finite validation loss");
        Ok((self.version, loss))
    }
}
// Each command captures a typed oneshot response. The single outstanding step
// cannot overtake a queued snapshot or commit.
type Command = Box<dyn FnOnce(&mut OwnerState) + Send>;
#[derive(Clone)]
pub(crate) struct ModelOwner(mpsc::Sender<Command>);
impl ModelOwner {
    async fn start(
        config: TrainingConfig,
        index: usize,
    ) -> Result<(Self, Prepared, std::thread::JoinHandle<()>)> {
        let (tx, mut rx) = mpsc::channel::<Command>(4);
        let (ready, wait) = oneshot::channel();
        let handle = std::thread::Builder::new()
            .name("model-owner".into())
            .spawn(move || {
                let (mut owner, prepared) = match OwnerState::load(&config, index) {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                if ready.send(Ok(prepared)).is_err() {
                    return;
                }
                while let Some(cmd) = rx.blocking_recv() {
                    cmd(&mut owner);
                }
            })?;
        match wait
            .await
            .context("model owner failed during preparation")
            .and_then(|r| r)
        {
            Ok(prepared) => Ok((Self(tx), prepared, handle)),
            Err(err) => {
                let _ = handle.join();
                Err(err)
            }
        }
    }
    pub async fn call<T: Send + 'static>(
        &self,
        f: impl FnOnce(&mut OwnerState) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let (tx, rx) = oneshot::channel();
        self.0
            .send(Box::new(move |owner| {
                if !tx.is_closed() {
                    let _ = tx.send(f(owner));
                }
            }))
            .await
            .map_err(|_| anyhow::anyhow!("owner stopped"))?;
        rx.await.context("model owner failed")?
    }
}
impl TrainingConfig {
    /// Runs a direct trainer, cleaning up the owner, feeder and router on all exits.
    pub async fn run(self, report: impl Fn(Progress)) -> Result<()> {
        self.run_inner(None, report).await
    }
    /// Runs a prebound worker under the one-time local startup gate.
    pub async fn run_local(self, worker: LocalWorker, report: impl Fn(Progress)) -> Result<()> {
        self.run_inner(Some(worker), report).await
    }
    async fn run_inner(
        self,
        mut local: Option<LocalWorker>,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.validate()?;
        let index = local.as_ref().map_or(0, |w| w.index);
        let mut network = local.as_ref().map(|w| w.transport.clone());
        let mut owner_thread = None;
        let mut session = None;
        let mut saved = None;
        let result = async {
            let (owner, prepared, handle) = ModelOwner::start(self.clone(), index).await?;
            owner_thread = Some(handle);
            let mut cohort = None;
            if let Some(worker) = local.as_mut() {
                let roster = (&mut worker.roster).await?;
                worker.transport.install_local_seeds(&roster)?;
                cohort = Some(
                    roster
                        .iter()
                        .map(|a| *a.id.as_bytes())
                        .collect::<std::collections::BTreeSet<_>>(),
                );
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

            let validation_loss = owner.call(OwnerState::evaluate).await?.1;
            report(Progress::Started {
                name: name.clone(),
                run: prepared.run,
                layout: prepared.layout,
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
                prepared.layout,
                WireCodec::ExpSplitZstd(self.wire_precision),
                self.timeout,
            )?;
            let mut feeder = prepared
                .corpus
                .stream(seed, self.batch, self.context, workers)?
                .feed()?;
            let n = (self.batch * self.context) as u64;
            let threshold = n * self.sync_every as u64;
            let control = session.as_ref().map(|s| s.control());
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
                    let publisher = control.clone();
                    loss = owner.call(move |o| o.step(batch, 1, publisher, n)).await?;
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
                                let (version, val) = owner.call(OwnerState::evaluate).await?;
                                let rate = step as f64 * n as f64 / start.elapsed().as_secs_f64();
                                report(sync.report(&name, step, version, loss / count as f64, val, rate, false));
                                count = 0;
                                loss = 0.;
                            }
                        }
                        batch = feeder.next(), if steps.is_empty() => {
                            let batch = batch?;
                            let owner = owner.clone();
                            let publisher = control.clone();
                            let next = step + 1;
                            steps.spawn(async move {
                                owner.call(move |o| o.step(batch, next, publisher, n)).await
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
                let (version, val) = owner.call(OwnerState::evaluate).await?;
                let run = blake3::Hash::from_bytes(prepared.run);
                let retired = if self.leave_at.is_some() {
                    format!("retired-{step}-")
                } else {
                    String::new()
                };
                let prefix = format!("{retired}{run}-{name}");
                let dir = self.out.clone();
                let saving = Instant::now();
                let path = owner
                    .call(move |o| {
                        ensure!(o.version == version, "model changed after validation");
                        save_atomic(&o.bundle.store, &dir, &prefix)
                    })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::server::device::DevicePolicy;
    #[test]
    fn compatibility_descriptor_is_canonical() -> Result<()> {
        let mut cfg = TrainingConfig {
            model_dir: "model".into(),
            weights: None,
            participation: Participation::Solo,
            internet: false,
            relay: None,
            serve_relay: None,
            leave_at: None,
            data: "data".into(),
            out: "out".into(),
            steps: 1,
            sync_every: 20,
            batch: 1,
            context: 64,
            threads: 2,
            lr: 0.0001,
            timeout: Duration::from_secs(600),
            wire_precision: WirePrecision::Fp24,
            partition_seed: 1337,
            device: DevicePolicy::Cpu,
            bandwidth_mbps: 0.,
            startup_timeout: Duration::from_secs(180),
            sentinel: SentinelConfig::default(),
        };
        let digest = |c: &TrainingConfig, w| {
            RunDescriptorV2 {
                config: c,
                corpus: [1; 32],
                layout: [2; 32],
                weights: [w; 32],
            }
            .digest()
        };
        // Golden descriptor includes the Stage 1 step 81000 revision and manifest.
        let baseline = digest(&cfg, 3)?;
        assert_eq!(
            blake3::Hash::from_bytes(baseline).to_string(),
            "1761144ab3d813d76a57febd2405077856eae37c31d45855396459439af5f16b"
        );
        cfg.participation = Participation::Create(3);
        cfg.steps = 777;
        cfg.data = "elsewhere".into();
        cfg.device = DevicePolicy::Mps;
        cfg.bandwidth_mbps = 123.;
        assert_eq!(baseline, digest(&cfg, 3)?);
        assert_ne!(baseline, digest(&cfg, 4)?);
        for i in 0..6 {
            let mut other = cfg.clone();
            match i {
                0 => other.lr *= 2.,
                1 => other.context += 1,
                2 => other.batch += 1,
                3 => other.partition_seed += 1,
                4 => other.sync_every += 1,
                _ => other.wire_precision = WirePrecision::Fp32,
            }
            assert_ne!(baseline, digest(&other, 3)?);
        }
        Ok(())
    }
}
