//! Dedicated `model-owner` thread hosting one or more independent pipeline stages
//! (`StageHost`), serializing steps, evaluation, SPARTA snapshots/commits, and
//! atomic checkpoint saves through typed commands.

use std::{num::NonZeroU32, path::PathBuf, sync::Arc, time::Instant};

use anyhow::{Context, Result, ensure};
use tch::{
    Device, Kind, Tensor,
    nn::{self, OptimizerConfig},
};
use tokio::sync::{mpsc, oneshot};

use super::{
    descriptor::compute_run_digest,
    runtime::{Participation, TrainingConfig},
};
use crate::{
    core::optimization::optimizer_sparta_async_nstep::optimize_pipeline,
    data::{Corpus, CorpusIndex, HostBatch},
    models::{
        checkpoint::{CheckpointSource, LoadedStage, StageStoreRef},
        loss::DEFAULT_LOSS_CHUNK_TOKENS,
        pipeline::{Pipeline, evaluate_pipeline},
        spec::{Digest, LoadScope, ModelSpec, StageId},
    },
    net::{AcceptedRound, AllReduceOutput, GroupOffer, protocol::scheduling::StageControl},
    tch::{Snapshot, Sparta},
};

/// One locally hosted pipeline stage bundling its independent `VarStore`,
/// runnable module, optimizer (or `()` for Observers), and `Sparta` handle.
pub(crate) struct StageHost<T, O = nn::Optimizer> {
    pub weights: LoadedStage<T>,
    pub optimizer: O,
    pub sparta: Sparta,
    pub param_version: u64,
    pub stage_round: u64,
}

/// Prepared immutable metadata handed back to the async controller after
/// `ModelOwner` startup succeeds.
pub(crate) struct Prepared {
    pub corpus: Corpus,
    pub run: Digest,
    pub stage_layouts: Vec<Digest>,
    pub pipeline: Pipeline,
    pub device: Device,
    pub parameters: usize,
    pub timings: String,
}

/// Tensor-bearing model state confined exclusively to the `model-owner` OS thread.
pub(crate) struct OwnerState<M: ModelSpec> {
    model: M,
    pipeline: Pipeline,
    stages: Vec<StageHost<M::Stage>>,
    validation: Vec<(Tensor, Tensor)>,
    device: Device,
    version: u64,
}

impl<M: ModelSpec> OwnerState<M> {
    fn load(model: M, c: &TrainingConfig, index: usize) -> Result<(Self, Prepared)> {
        tch::set_num_threads(c.threads);
        let pipeline = model.pipeline(&c.split)?;

        let start = Instant::now();
        let index_data = CorpusIndex::inspect(&c.data)?;
        let inspect_ms = start.elapsed().as_millis();

        let start = Instant::now();
        let assets = model.verify_assets(&c.model_dir)?;
        let corpus = Corpus::with_index(index_data, assets.tokenizer());
        let tokenizer_ms = start.elapsed().as_millis();

        let windows = corpus.validation_batches(c.batch, c.context, 4)?;
        let device = c.device.resolve(index, &model)?;
        let validation = windows
            .iter()
            .map(|batch| batch.to_device(device))
            .collect::<Result<_>>()?;

        let start = Instant::now();
        let source = match c.weights.as_deref() {
            Some(p) => CheckpointSource::Full(p),
            None => CheckpointSource::Base,
        };
        let loaded = model.load(&assets, &pipeline, LoadScope::Full, source, device)?;
        let model_ms = start.elapsed().as_millis();

        let start = Instant::now();
        let mut hosts = Vec::with_capacity(loaded.stages.len());
        let mut stage_layouts = Vec::with_capacity(loaded.stages.len());
        let mut parameters = 0usize;
        for weights in loaded.stages {
            let expected_layout = pipeline
                .stage(weights.id)?
                .layout_fingerprint(c.partition_seed)?;
            let optimizer = nn::AdamW::default().build(&weights.store, c.lr)?;
            let sparta = Sparta::new(&weights.store, c.partition_seed)?;
            ensure!(
                sparta.layout_fingerprint() == expected_layout,
                "stage {} SPARTA layout mismatch against pipeline metadata",
                weights.id
            );
            stage_layouts.push(expected_layout);
            parameters += weights
                .store
                .trainable_variables()
                .iter()
                .map(Tensor::numel)
                .sum::<usize>();
            hosts.push(StageHost {
                weights,
                optimizer,
                sparta,
                param_version: 1,
                stage_round: 0,
            });
        }
        let sparta_ms = start.elapsed().as_millis();

        let start = Instant::now();
        if !matches!(c.participation, Participation::Solo) {
            for host in &mut hosts {
                host.sparta.prepare_indices(1)?;
            }
        }
        let warmup_ms = start.elapsed().as_millis();

        let full_weights_digest = loaded
            .source
            .full_source_sha256
            .context("full training requires a full checkpoint digest")?;
        let run = compute_run_digest(
            &model,
            &pipeline,
            c,
            *corpus.id.as_bytes(),
            full_weights_digest,
        )?;
        let timings = format!(
            "requested={:?} inspect_ms={inspect_ms} tokenizer_ms={tokenizer_ms} model_ms={model_ms} sparta_ms={sparta_ms} warmup_ms={warmup_ms}",
            c.device
        );
        Ok((
            Self {
                model,
                pipeline: pipeline.clone(),
                stages: hosts,
                validation,
                device,
                version: 1,
            },
            Prepared {
                corpus,
                run,
                stage_layouts,
                pipeline,
                device,
                parameters,
                timings,
            },
        ))
    }

    fn stage_mut(&mut self, id: StageId) -> Result<&mut StageHost<M::Stage>> {
        self.stages
            .iter_mut()
            .find(|s| s.weights.id == id)
            .with_context(|| format!("stage {id} is not hosted by this owner"))
    }

    fn step(
        &mut self,
        batch: HostBatch,
        step: usize,
        controls: Vec<StageControl>,
        tokens: u64,
    ) -> Result<f64> {
        let (x, y) = batch.to_device(self.device)?;
        let (modules, mut optimizers): (Vec<_>, Vec<_>) = self
            .stages
            .iter_mut()
            .map(|s| (&s.weights.module, &mut s.optimizer))
            .unzip();
        let value = optimize_pipeline(&modules, &mut optimizers, &x, &y, step)?;
        self.version += 1;
        for s in &mut self.stages {
            s.param_version += 1;
        }
        for c in controls {
            c.record_step(tokens)?;
        }
        Ok(value)
    }

    fn evaluate(&self) -> Result<(u64, f64)> {
        let _ng = tch::no_grad_guard();
        let modules: Vec<_> = self.stages.iter().map(|s| &s.weights.module).collect();
        let chunk = NonZeroU32::new(DEFAULT_LOSS_CHUNK_TOKENS).unwrap();
        let losses = self
            .validation
            .iter()
            .map(|(x, y)| evaluate_pipeline(&modules, x, y, chunk))
            .collect::<Result<Vec<_>>>()?;
        let loss = Tensor::stack(&losses, 0)
            .mean(Kind::Float)
            .f_double_value(&[])?;
        ensure!(loss.is_finite(), "non-finite validation loss");
        Ok((self.version, loss))
    }

    fn prepare(&mut self, stage: StageId, round: u64) -> Result<usize> {
        let host = self.stage_mut(stage)?;
        host.sparta.prepare_indices(round)?;
        Ok(host.sparta.partition_len(round))
    }

    fn accept(
        &mut self,
        stage: StageId,
        offer: GroupOffer,
    ) -> Result<(AcceptedRound, Arc<Snapshot>)> {
        let host = self.stage_mut(stage)?;
        offer.accept(&mut host.sparta)
    }

    fn apply(
        &mut self,
        stage: StageId,
        output: AllReduceOutput,
        #[cfg(feature = "test-hooks")] trace: Option<PathBuf>,
    ) -> Result<usize> {
        #[cfg(feature = "test-hooks")]
        let key = output.group().snapshot_key();
        let round = output.group().round;
        let host = self.stage_mut(stage)?;
        let applied = output.apply(&mut host.sparta)?;
        #[cfg(feature = "test-hooks")]
        if let Some(path) = trace {
            let selected = host.sparta.snapshot(key)?;
            let digest = blake3::hash(bytemuck::cast_slice(selected.values()));
            std::fs::write(path.with_extension("post"), digest.as_bytes())?;
        }
        if applied > 0 {
            host.param_version += 1;
            host.stage_round = host.stage_round.max(round);
            self.version += 1;
        }
        Ok(applied)
    }

    fn save(
        &self,
        scope: LoadScope,
        expected_version: u64,
        dir: &std::path::Path,
        prefix: &str,
    ) -> Result<PathBuf> {
        ensure!(
            self.version == expected_version,
            "model changed during final validation"
        );
        let stores: Vec<StageStoreRef<'_>> = match scope {
            LoadScope::Full => self
                .stages
                .iter()
                .map(|s| StageStoreRef {
                    id: s.weights.id,
                    store: &s.weights.store,
                })
                .collect(),
            LoadScope::Stage(id) => self
                .stages
                .iter()
                .filter(|s| s.weights.id == id)
                .map(|s| StageStoreRef {
                    id: s.weights.id,
                    store: &s.weights.store,
                })
                .collect(),
        };
        self.model
            .save_atomic(&self.pipeline, scope, &stores, dir, prefix)
    }
}

type Reply<T> = oneshot::Sender<Result<T>>;

enum Command {
    Step {
        batch: HostBatch,
        step: usize,
        controls: Vec<StageControl>,
        tokens: u64,
        reply: Reply<f64>,
    },
    Evaluate {
        reply: Reply<(u64, f64)>,
    },
    Prepare {
        stage: StageId,
        round: u64,
        reply: Reply<usize>,
    },
    Accept {
        stage: StageId,
        offer: Box<GroupOffer>,
        reply: Reply<(AcceptedRound, Arc<Snapshot>)>,
    },
    Apply {
        stage: StageId,
        output: Box<AllReduceOutput>,
        #[cfg(feature = "test-hooks")]
        trace: Option<PathBuf>,
        reply: Reply<usize>,
    },
    Save {
        scope: LoadScope,
        expected_version: u64,
        dir: PathBuf,
        prefix: String,
        reply: Reply<PathBuf>,
    },
}

/// Model-agnostic async handle to the dedicated `model-owner` thread.
#[derive(Clone)]
pub(crate) struct ModelOwner(mpsc::Sender<Command>);

impl ModelOwner {
    pub(crate) async fn start<M: ModelSpec>(
        model: M,
        config: TrainingConfig,
        index: usize,
    ) -> Result<(Self, Prepared, std::thread::JoinHandle<()>)> {
        let (tx, mut rx) = mpsc::channel::<Command>(4);
        let (ready, wait) = oneshot::channel();
        let handle = std::thread::Builder::new()
            .name("model-owner".into())
            .spawn(move || {
                let (mut owner, prepared) = match OwnerState::load(model, &config, index) {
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
                    match cmd {
                        Command::Step {
                            batch,
                            step,
                            controls,
                            tokens,
                            reply,
                        } => {
                            if !reply.is_closed() {
                                let _ = reply.send(owner.step(batch, step, controls, tokens));
                            }
                        }
                        Command::Evaluate { reply } => {
                            if !reply.is_closed() {
                                let _ = reply.send(owner.evaluate());
                            }
                        }
                        Command::Prepare {
                            stage,
                            round,
                            reply,
                        } => {
                            if !reply.is_closed() {
                                let _ = reply.send(owner.prepare(stage, round));
                            }
                        }
                        Command::Accept {
                            stage,
                            offer,
                            reply,
                        } => {
                            if !reply.is_closed() {
                                let _ = reply.send(owner.accept(stage, *offer));
                            }
                        }
                        Command::Apply {
                            stage,
                            output,
                            #[cfg(feature = "test-hooks")]
                            trace,
                            reply,
                        } => {
                            if !reply.is_closed() {
                                let _ = reply.send(owner.apply(
                                    stage,
                                    *output,
                                    #[cfg(feature = "test-hooks")]
                                    trace,
                                ));
                            }
                        }
                        Command::Save {
                            scope,
                            expected_version,
                            dir,
                            prefix,
                            reply,
                        } => {
                            if !reply.is_closed() {
                                let _ =
                                    reply.send(owner.save(scope, expected_version, &dir, &prefix));
                            }
                        }
                    }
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

    pub(crate) async fn step(
        &self,
        batch: HostBatch,
        step: usize,
        controls: Vec<StageControl>,
        tokens: u64,
    ) -> Result<f64> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send(Command::Step {
                batch,
                step,
                controls,
                tokens,
                reply,
            })
            .await
            .map_err(|_| anyhow::anyhow!("owner stopped"))?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn evaluate(&self) -> Result<(u64, f64)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send(Command::Evaluate { reply })
            .await
            .map_err(|_| anyhow::anyhow!("owner stopped"))?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn prepare(&self, stage: StageId, round: u64) -> Result<usize> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send(Command::Prepare {
                stage,
                round,
                reply,
            })
            .await
            .map_err(|_| anyhow::anyhow!("owner stopped"))?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn accept(
        &self,
        stage: StageId,
        offer: GroupOffer,
    ) -> Result<(AcceptedRound, Arc<Snapshot>)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send(Command::Accept {
                stage,
                offer: Box::new(offer),
                reply,
            })
            .await
            .map_err(|_| anyhow::anyhow!("owner stopped"))?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn apply(
        &self,
        stage: StageId,
        output: AllReduceOutput,
        #[cfg(feature = "test-hooks")] trace: Option<PathBuf>,
    ) -> Result<usize> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send(Command::Apply {
                stage,
                output: Box::new(output),
                #[cfg(feature = "test-hooks")]
                trace,
                reply,
            })
            .await
            .map_err(|_| anyhow::anyhow!("owner stopped"))?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn save(
        &self,
        scope: LoadScope,
        expected_version: u64,
        dir: PathBuf,
        prefix: String,
    ) -> Result<PathBuf> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send(Command::Save {
                scope,
                expected_version,
                dir,
                prefix,
                reply,
            })
            .await
            .map_err(|_| anyhow::anyhow!("owner stopped"))?;
        rx.await.context("model owner failed")?
    }
}
