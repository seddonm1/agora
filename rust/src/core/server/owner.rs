//! Dedicated `model-owner` thread hosting one or more independent pipeline stages
//! (`StageHost`), supporting both GPU/CPU Full Trainers (`nn::Optimizer`) and
//! CPU-only Full Observers (`()`), incremental version-coherent CPU freezes,
//! and fenced transactional full-model bootstrap installation.

use std::{num::NonZeroU32, path::PathBuf, sync::Arc, time::Instant};

use anyhow::{Context, Result, bail, ensure};
use tch::{
    Device, Kind, Tensor,
    nn::{self, OptimizerConfig},
};
use tokio::sync::{mpsc, oneshot};

use super::{
    bootstrap::InstallFence,
    descriptor::{RunIdentity, RunInputs, build_run_identity, verify_plan},
    observer::ObserverConfig,
    runtime::{Participation, TrainingConfig},
    snapshot::{FrozenImage, FrozenStage, ImagePermit},
};
use crate::{
    core::optimization::optimizer_sparta_async_nstep::optimize_pipeline,
    data::{Corpus, CorpusIndex, HostBatch},
    models::{
        checkpoint::{CheckpointSource, LoadedStage, StageStoreRef},
        loss::DEFAULT_LOSS_CHUNK_TOKENS,
        pipeline::evaluate_pipeline,
        spec::{ImageStamp, LoadScope, ModelSpec, StageId, StageStamp},
    },
    net::{
        AcceptedRound, AllReduceOutput, GroupOffer, VerifiedFull,
        protocol::scheduling::StageControl,
    },
    tch::{Snapshot, Sparta},
};

/// Maximum FP32 scalars copied per incremental freeze maintenance slice on CPU Observers.
const FREEZE_SLICE_ELEMS: usize = 65_536;

/// One locally hosted pipeline stage bundling its independent `VarStore`,
/// runnable module, optimizer (or `()` for Observers), and `Sparta` handle.
pub(crate) struct StageHost<T, O = nn::Optimizer> {
    pub weights: LoadedStage<T>,
    pub optimizer: O,
    pub sparta: Sparta,
    pub param_version: u64,
    pub stage_round: u64,
}

/// Common prepared metadata returned by both Trainer and Observer owner startup.
pub(crate) struct PreparedCommon {
    pub identity: Arc<RunIdentity>,
    pub device: Device,
    pub parameters: usize,
    pub timings: String,
    pub stamps: ImageStamp,
}

/// Prepared immutable metadata handed back after Trainer owner startup.
pub(crate) struct PreparedTrainer {
    pub common: PreparedCommon,
    pub corpus: Corpus,
}

/// Shared multi-stage host collection parameterized over optimizer type `O`.
struct HostSet<M: ModelSpec, O> {
    model: M,
    identity: Arc<RunIdentity>,
    stages: Vec<StageHost<M::Stage, O>>,
    controls: Vec<(StageId, StageControl)>,
    device: Device,
    version: u64,
    started_networking: bool,
    poisoned: bool,
}

impl<M: ModelSpec, O> HostSet<M, O> {
    fn stamp(&self) -> ImageStamp {
        ImageStamp {
            owner_version: self.version,
            stages: self
                .stages
                .iter()
                .map(|s| StageStamp {
                    stage_id: s.weights.id,
                    stage_round: s.stage_round,
                    param_version: s.param_version,
                })
                .collect(),
        }
    }

    fn stage_mut(&mut self, id: StageId) -> Result<&mut StageHost<M::Stage, O>> {
        self.stages
            .iter_mut()
            .find(|s| s.weights.id == id)
            .with_context(|| format!("stage {id} is not hosted by this owner"))
    }

    fn set_controls(&mut self, controls: Vec<(StageId, StageControl)>) -> Result<()> {
        ensure!(
            controls.len() == self.stages.len(),
            "control count {} != stage count {}",
            controls.len(),
            self.stages.len()
        );
        for (idx, ((id, _), host)) in controls.iter().zip(&self.stages).enumerate() {
            ensure!(
                usize::from(*id) == idx && *id == host.weights.id,
                "out-of-order stage control {id} at index {idx}"
            );
        }
        self.controls = controls;
        self.started_networking = true;
        Ok(())
    }

    fn prepare(&mut self, stage: StageId, round: u64) -> Result<usize> {
        ensure!(!self.poisoned, "owner store is poisoned");
        let host = self.stage_mut(stage)?;
        host.sparta.prepare_indices(round)?;
        Ok(host.sparta.partition_len(round))
    }

    fn accept(
        &mut self,
        stage: StageId,
        offer: GroupOffer,
    ) -> Result<(AcceptedRound, Arc<Snapshot>)> {
        ensure!(!self.poisoned, "owner store is poisoned");
        let expected_layout = self.identity.layouts[usize::from(stage)];
        let g = offer.group();
        ensure!(
            g.run_id == self.identity.plan.run_id
                && g.stage_id == stage
                && g.layout_fingerprint == expected_layout,
            "offer identity mismatch at owner accept for stage {stage}"
        );
        let host = self.stage_mut(stage)?;
        offer.accept(&mut host.sparta)
    }

    fn apply(
        &mut self,
        stage: StageId,
        output: AllReduceOutput,
        active_freeze: &mut Option<ActiveFreeze>,
        #[cfg(feature = "test-hooks")] trace: Option<PathBuf>,
    ) -> Result<usize> {
        ensure!(!self.poisoned, "owner store is poisoned");
        let expected_layout = self.identity.layouts[usize::from(stage)];
        let g = output.group();
        ensure!(
            g.run_id == self.identity.plan.run_id
                && g.stage_id == stage
                && g.layout_fingerprint == expected_layout,
            "output identity mismatch at owner apply for stage {stage}"
        );
        #[cfg(feature = "test-hooks")]
        let key = output.group().snapshot_key();
        let round = output.group().round;
        let next_owner_ver = self
            .version
            .checked_add(1)
            .context("owner version overflow")?;
        let host = self.stage_mut(stage)?;
        let next_param_ver = host
            .param_version
            .checked_add(1)
            .context("stage param version overflow")?;

        // Preserve first-preimage values before mutating live CPU weights so an
        // in-progress incremental Observer freeze never mixes versions.
        if let Some(freeze) = active_freeze.as_mut()
            && let Err(err) = freeze.preserve_before_apply(stage, &host.sparta, output.snapshot())
            && let Some(aborted) = active_freeze.take()
        {
            let _ = aborted.reply.send(Err(err));
        }

        let applied = match output.apply(&mut host.sparta) {
            Ok(n) => n,
            Err(err) => {
                if host.sparta.is_poisoned() {
                    self.poisoned = true;
                    if let Some(aborted) = active_freeze.take() {
                        let _ = aborted
                            .reply
                            .send(Err(anyhow::anyhow!("owner poisoned during apply")));
                    }
                }
                return Err(err);
            }
        };
        if applied > 0 {
            host.param_version = next_param_ver;
            host.stage_round = host.stage_round.max(round);
            self.version = next_owner_ver;
        }
        // Diagnostic trace runs strictly AFTER all authoritative accounting has committed (P1.9).
        #[cfg(feature = "test-hooks")]
        if let Some(path) = trace {
            let host = self.stage_mut(stage)?;
            let selected = host.sparta.snapshot(key)?;
            let digest = blake3::hash(bytemuck::cast_slice(selected.values()));
            std::fs::write(path.with_extension("post"), digest.as_bytes())?;
        }
        Ok(applied)
    }

    fn save(
        &self,
        scope: LoadScope,
        expected_version: Option<u64>,
        dir: &std::path::Path,
        prefix: &str,
    ) -> Result<PathBuf> {
        ensure!(!self.poisoned, "owner store is poisoned");
        if let Some(expected) = expected_version {
            ensure!(
                self.version == expected,
                "model changed before save (expected {expected}, actual {})",
                self.version
            );
        }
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
            .save_atomic(&self.identity.pipeline, scope, &stores, dir, prefix)
    }

    fn install_full(
        &mut self,
        verified: VerifiedFull,
        expected_version: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
        build_optimizer: impl FnMut(StageId, &nn::VarStore) -> Result<O>,
    ) -> Result<ImageStamp> {
        ensure!(!self.poisoned, "owner store is poisoned");
        ensure!(
            !self.started_networking && self.version == expected_version,
            "bootstrap install is only permitted at pristine startup"
        );
        ensure!(
            verified.identity.run_id == self.identity.plan.run_id
                && verified.identity.pipeline.digest() == self.identity.plan.pipeline_digest
                && verified.identity.metadata_digest == self.identity.plan.metadata_digest
                && verified.identity.initial_weights_sha256
                    == self.identity.plan.initial_weights_sha256,
            "verified boundary identity disagrees with local owner identity"
        );
        let stamp = verified.stamp.clone();
        let installed = verified.set.try_install_all(
            &self.model,
            &self.identity.pipeline,
            self.device,
            build_optimizer,
        )?;
        let mut new_hosts = Vec::with_capacity(installed.len());
        for s in installed {
            let expected_layout = self.identity.layouts[usize::from(s.stage_id)];
            ensure!(
                s.sparta.layout_fingerprint() == expected_layout,
                "installed stage {} SPARTA layout mismatch",
                s.stage_id
            );
            new_hosts.push(StageHost {
                weights: LoadedStage {
                    id: s.stage_id,
                    store: s.store,
                    module: s.module,
                },
                optimizer: s.optimizer,
                sparta: s.sparta,
                param_version: s.param_version,
                stage_round: s.stage_round,
            });
        }
        // Atomic linearization point: fence + org authorization check + infallible host/version
        // swap execute inside ONE short critical section; old hosts drop strictly outside (P0.2).
        let mut new_hosts = Some(new_hosts);
        let mut old_hosts = None;
        fence.commit_with_tx(|| {
            commit_tx(&mut || {
                self.version = stamp.owner_version;
                old_hosts = Some(std::mem::replace(
                    &mut self.stages,
                    new_hosts.take().unwrap(),
                ));
            })
        })?;
        drop(old_hosts);
        Ok(stamp)
    }

    fn build_freeze_stages(&self) -> Result<(ImageStamp, Vec<StageFreezeState>)> {
        ensure!(!self.poisoned, "owner store is poisoned");
        let stamp = self.stamp();
        let mut stages = Vec::with_capacity(self.stages.len());
        for host in &self.stages {
            let total = host.sparta.total_elems();
            let mut buf = Vec::new();
            buf.try_reserve_exact(total).map_err(|_| {
                anyhow::anyhow!("OOM allocating freeze buffer for stage {}", host.weights.id)
            })?;
            buf.resize(total, 0.0f32);
            let bit_words = total.div_ceil(64);
            let mut bits = Vec::new();
            bits.try_reserve_exact(bit_words)
                .map_err(|_| anyhow::anyhow!("OOM allocating preimage bitmap"))?;
            bits.resize(bit_words, 0u64);
            stages.push(StageFreezeState {
                id: host.weights.id,
                cursor: 0,
                values: buf,
                preserved_bits: bits,
            });
        }
        Ok((stamp, stages))
    }
}

struct StageFreezeState {
    id: StageId,
    cursor: usize,
    values: Vec<f32>,
    preserved_bits: Vec<u64>,
}

/// Incremental version-coherent CPU freeze state interleaved with owner commands.
struct ActiveFreeze {
    identity: Arc<RunIdentity>,
    stamp: ImageStamp,
    stages: Vec<StageFreezeState>,
    stage_idx: usize,
    permit: ImagePermit,
    reply: Reply<FrozenImage>,
}

impl ActiveFreeze {
    fn preserve_before_apply(
        &mut self,
        stage_id: StageId,
        sparta: &Sparta,
        snapshot: &Snapshot,
    ) -> Result<()> {
        if let Some(st) = self.stages.get_mut(usize::from(stage_id))
            && st.cursor < st.values.len()
        {
            sparta.preserve_preimages_for_freeze(
                snapshot,
                &mut st.values,
                st.cursor,
                &mut st.preserved_bits,
            )?;
        }
        Ok(())
    }

    /// Advances copying by at most [`FREEZE_SLICE_ELEMS`], returning `true` when complete.
    fn advance_slice<T, O>(&mut self, hosts: &[StageHost<T, O>]) -> Result<bool> {
        let mut budget = FREEZE_SLICE_ELEMS;
        let mut scratch = Vec::new();
        while self.stage_idx < self.stages.len() && budget > 0 {
            let st = &mut self.stages[self.stage_idx];
            let host = &hosts[self.stage_idx];
            let total = st.values.len();
            if st.cursor >= total {
                self.stage_idx += 1;
                continue;
            }
            let take = budget.min(total - st.cursor);
            scratch.resize(take, 0.0f32);
            host.sparta.read_canonical_slice(st.cursor, &mut scratch)?;
            for (offset, &v) in scratch.iter().enumerate() {
                let global = st.cursor + offset;
                let word = global / 64;
                let bit = 1u64 << (global % 64);
                if st.preserved_bits[word] & bit == 0 {
                    st.values[global] = v;
                }
            }
            st.cursor += take;
            budget -= take;
            if st.cursor >= total {
                self.stage_idx += 1;
            }
        }
        Ok(self.stage_idx >= self.stages.len())
    }

    fn finish(self) -> (Reply<FrozenImage>, Result<FrozenImage>) {
        let stages = self
            .stages
            .into_iter()
            .map(|s| FrozenStage {
                id: s.id,
                values: s.values.into_boxed_slice(),
            })
            .collect();
        let img = FrozenImage::new(self.identity, self.stamp, stages, self.permit);
        (self.reply, img)
    }
}

/// Tensor-bearing model state confined exclusively to the `model-owner` OS thread.
enum OwnerState<M: ModelSpec> {
    Trainer {
        hosts: HostSet<M, nn::Optimizer>,
        validation: Vec<(Tensor, Tensor)>,
        lr: f64,
    },
    Observer {
        hosts: HostSet<M, ()>,
    },
}

#[allow(clippy::type_complexity)]
fn load_hosts<M: ModelSpec, O>(
    model: M,
    identity: Arc<RunIdentity>,
    assets: &crate::models::spec::VerifiedAssets,
    source: CheckpointSource<'_>,
    device: Device,
    warmup: bool,
    mut build_optimizer: impl FnMut(StageId, &nn::VarStore) -> Result<O>,
) -> Result<(HostSet<M, O>, usize, u128, u128, u128)> {
    let start = Instant::now();
    let loaded = model.load(assets, &identity.pipeline, LoadScope::Full, source, device)?;
    let model_ms = start.elapsed().as_millis();

    let loaded_digest = loaded
        .source
        .full_source_sha256
        .context("full model load missing whole-file SHA-256")?;
    ensure!(
        loaded_digest == identity.plan.initial_weights_sha256,
        "loaded initial checkpoint SHA-256 differs from run plan lineage"
    );

    let start = Instant::now();
    let mut hosts = Vec::with_capacity(loaded.stages.len());
    let mut parameters = 0usize;
    let seed = identity.plan.inputs.partition_seed;
    for weights in loaded.stages {
        let expected_layout = identity.layouts[usize::from(weights.id)];
        let optimizer = build_optimizer(weights.id, &weights.store)?;
        let sparta = Sparta::new(&weights.store, seed)?;
        ensure!(
            sparta.layout_fingerprint() == expected_layout,
            "stage {} SPARTA layout mismatch against pipeline metadata",
            weights.id
        );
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
    if warmup {
        for host in &mut hosts {
            host.sparta.prepare_indices(1)?;
        }
    }
    let warmup_ms = start.elapsed().as_millis();

    let set = HostSet {
        model,
        identity,
        stages: hosts,
        controls: Vec::new(),
        device,
        version: 1,
        started_networking: false,
        poisoned: false,
    };
    Ok((set, parameters, model_ms, sparta_ms, warmup_ms))
}

impl<M: ModelSpec> OwnerState<M> {
    fn load_trainer(model: M, c: &TrainingConfig, index: usize) -> Result<(Self, PreparedTrainer)> {
        tch::set_num_threads(c.threads);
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

        let source = match c.weights.as_deref() {
            Some(p) => CheckpointSource::Full(p),
            None => CheckpointSource::Base,
        };
        let initial_sha = match c.weights.as_deref() {
            Some(p) => sha256_file(p)?,
            None => assets.metadata().base_weights_sha256,
        };
        let identity = Arc::new(build_run_identity(
            &model,
            &c.split,
            RunInputs::from_training(c)?,
            *corpus.id.as_bytes(),
            initial_sha,
            c.timeout,
        )?);

        let lr = c.lr;
        let warmup = !matches!(c.participation, Participation::Solo);
        let (hosts, parameters, model_ms, sparta_ms, warmup_ms) = load_hosts(
            model,
            identity.clone(),
            &assets,
            source,
            device,
            warmup,
            |_, store| Ok(nn::AdamW::default().build(store, lr)?),
        )?;
        let stamps = hosts.stamp();
        let timings = format!(
            "requested={:?} inspect_ms={inspect_ms} tokenizer_ms={tokenizer_ms} model_ms={model_ms} sparta_ms={sparta_ms} warmup_ms={warmup_ms}",
            c.device
        );
        Ok((
            Self::Trainer {
                hosts,
                validation,
                lr,
            },
            PreparedTrainer {
                common: PreparedCommon {
                    identity,
                    device,
                    parameters,
                    timings,
                    stamps,
                },
                corpus,
            },
        ))
    }

    fn load_observer(model: M, c: &ObserverConfig) -> Result<(Self, PreparedCommon)> {
        tch::set_num_threads(c.threads);
        let start = Instant::now();
        let identity = Arc::new(verify_plan(&model, c.plan.clone())?);
        let assets = model.verify_assets(&c.model_dir)?;
        let verify_ms = start.elapsed().as_millis();

        let source = match c.weights.as_deref() {
            Some(p) => CheckpointSource::Full(p),
            None => CheckpointSource::Base,
        };
        let (hosts, parameters, model_ms, sparta_ms, warmup_ms) = load_hosts(
            model,
            identity.clone(),
            &assets,
            source,
            Device::Cpu,
            true,
            |_, _| Ok(()),
        )?;
        let stamps = hosts.stamp();
        let timings = format!(
            "role=observer verify_ms={verify_ms} model_ms={model_ms} sparta_ms={sparta_ms} warmup_ms={warmup_ms}"
        );
        Ok((
            Self::Observer { hosts },
            PreparedCommon {
                identity,
                device: Device::Cpu,
                parameters,
                timings,
                stamps,
            },
        ))
    }

    fn step(&mut self, batch: HostBatch, step: usize, tokens: u64) -> Result<f64> {
        let Self::Trainer { hosts, .. } = self else {
            bail!("observer owner cannot execute training steps");
        };
        ensure!(!hosts.poisoned, "owner store is poisoned");
        // Preflight every version and credit increment BEFORE mutating weights (P1.9).
        let next_owner_ver = hosts
            .version
            .checked_add(1)
            .context("owner version overflow")?;
        for s in &hosts.stages {
            s.param_version
                .checked_add(1)
                .context("stage param version overflow")?;
        }
        for (_, c) in &hosts.controls {
            let p = c.progress();
            ensure!(
                p.mode == crate::net::protocol::AveragingMode::Normal,
                "non-Normal stage control on trainer"
            );
            let next_tok = p
                .since_sync_tokens
                .checked_add(tokens)
                .context("token overflow")?;
            // Conservative upper-bound check against u64::MAX including potential rollback.
            ensure!(next_tok <= u64::MAX / 2, "stage credit headroom exhausted");
        }
        let (x, y) = batch.to_device(hosts.device)?;
        let (modules, mut optimizers): (Vec<_>, Vec<_>) = hosts
            .stages
            .iter_mut()
            .map(|s| (&s.weights.module, &mut s.optimizer))
            .unzip();
        let value = optimize_pipeline(&modules, &mut optimizers, &x, &y, step)?;
        hosts.version = next_owner_ver;
        for s in &mut hosts.stages {
            s.param_version += 1;
        }
        for (_, c) in &hosts.controls {
            c.record_step(tokens)?;
        }
        Ok(value)
    }

    fn evaluate(&self) -> Result<(u64, f64)> {
        let Self::Trainer {
            hosts, validation, ..
        } = self
        else {
            bail!("observer owner cannot evaluate training validation windows");
        };
        ensure!(!hosts.poisoned, "owner store is poisoned");
        let _ng = tch::no_grad_guard();
        let modules: Vec<_> = hosts.stages.iter().map(|s| &s.weights.module).collect();
        let chunk = NonZeroU32::new(DEFAULT_LOSS_CHUNK_TOKENS).unwrap();
        let losses = validation
            .iter()
            .map(|(x, y)| evaluate_pipeline(&modules, x, y, chunk))
            .collect::<Result<Vec<_>>>()?;
        let loss = Tensor::stack(&losses, 0)
            .mean(Kind::Float)
            .f_double_value(&[])?;
        ensure!(loss.is_finite(), "non-finite validation loss");
        Ok((hosts.version, loss))
    }

    fn stamp(&self) -> ImageStamp {
        match self {
            Self::Trainer { hosts, .. } => hosts.stamp(),
            Self::Observer { hosts } => hosts.stamp(),
        }
    }

    fn handle(&mut self, cmd: Command, active_freeze: &mut Option<ActiveFreeze>) {
        match cmd {
            Command::SetControls { controls, reply } => {
                if !reply.is_closed() {
                    let res = match self {
                        Self::Trainer { hosts, .. } => hosts.set_controls(controls),
                        Self::Observer { hosts } => hosts.set_controls(controls),
                    };
                    let _ = reply.send(res);
                }
            }
            Command::Step {
                batch,
                step,
                tokens,
                reply,
            } => {
                if !reply.is_closed() {
                    let _ = reply.send(self.step(batch, step, tokens));
                }
            }
            Command::Evaluate { reply } => {
                if !reply.is_closed() {
                    let _ = reply.send(self.evaluate());
                }
            }
            Command::Prepare {
                stage,
                round,
                reply,
            } => {
                if !reply.is_closed() {
                    let res = match self {
                        Self::Trainer { hosts, .. } => hosts.prepare(stage, round),
                        Self::Observer { hosts } => hosts.prepare(stage, round),
                    };
                    let _ = reply.send(res);
                }
            }
            Command::Accept {
                stage,
                offer,
                reply,
            } => {
                if !reply.is_closed() {
                    let res = match self {
                        Self::Trainer { hosts, .. } => hosts.accept(stage, *offer),
                        Self::Observer { hosts } => hosts.accept(stage, *offer),
                    };
                    let _ = reply.send(res);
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
                    let res = match self {
                        Self::Trainer { hosts, .. } => hosts.apply(
                            stage,
                            *output,
                            active_freeze,
                            #[cfg(feature = "test-hooks")]
                            trace,
                        ),
                        Self::Observer { hosts } => hosts.apply(
                            stage,
                            *output,
                            active_freeze,
                            #[cfg(feature = "test-hooks")]
                            trace,
                        ),
                    };
                    let _ = reply.send(res);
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
                    let res = match self {
                        Self::Trainer { hosts, .. } => {
                            hosts.save(scope, expected_version, &dir, &prefix)
                        }
                        Self::Observer { hosts } => {
                            hosts.save(scope, expected_version, &dir, &prefix)
                        }
                    };
                    let _ = reply.send(res);
                }
            }
            Command::InstallFull {
                verified,
                expected_version,
                fence,
                commit_tx,
                reply,
            } => {
                if !reply.is_closed() {
                    let res = match self {
                        Self::Trainer { hosts, lr, .. } => {
                            let lr = *lr;
                            hosts.install_full(
                                *verified,
                                expected_version,
                                fence,
                                commit_tx,
                                |_, store| Ok(nn::AdamW::default().build(store, lr)?),
                            )
                        }
                        Self::Observer { hosts } => hosts.install_full(
                            *verified,
                            expected_version,
                            fence,
                            commit_tx,
                            |_, _| Ok(()),
                        ),
                    };
                    let _ = reply.send(res);
                }
            }
            Command::Freeze { permit, reply } => {
                if reply.is_closed() {
                    return;
                }
                match self {
                    Self::Observer { hosts } => {
                        if active_freeze.is_some() {
                            let _ = reply.send(Err(anyhow::anyhow!("freeze already in progress")));
                            return;
                        }
                        match hosts.build_freeze_stages() {
                            Ok((stamp, stages)) => {
                                *active_freeze = Some(ActiveFreeze {
                                    identity: hosts.identity.clone(),
                                    stamp,
                                    stages,
                                    stage_idx: 0,
                                    permit,
                                    reply,
                                });
                            }
                            Err(err) => {
                                let _ = reply.send(Err(err));
                            }
                        }
                    }
                    Self::Trainer { hosts, .. } => {
                        // Opt-in synchronous deep copy on Trainer safe point.
                        let res = (|| {
                            ensure!(!hosts.poisoned, "owner store is poisoned");
                            let stamp = hosts.stamp();
                            let mut stages = Vec::with_capacity(hosts.stages.len());
                            for h in &hosts.stages {
                                let total = h.sparta.total_elems();
                                let mut buf = vec![0.0f32; total];
                                h.sparta.read_canonical_slice(0, &mut buf)?;
                                stages.push(FrozenStage {
                                    id: h.weights.id,
                                    values: buf.into_boxed_slice(),
                                });
                            }
                            FrozenImage::new(hosts.identity.clone(), stamp, stages, permit)
                        })();
                        let _ = reply.send(res);
                    }
                }
            }
            Command::Barrier { reply } => {
                if !reply.is_closed() {
                    let _ = reply.send(Ok(self.stamp()));
                }
            }
        }
    }

    fn advance_freeze(&self, active_freeze: &mut Option<ActiveFreeze>) {
        let Some(freeze) = active_freeze.as_mut() else {
            return;
        };
        if freeze.reply.is_closed() {
            *active_freeze = None;
            return;
        }
        let step_res = match self {
            Self::Observer { hosts } => freeze.advance_slice(&hosts.stages),
            Self::Trainer { hosts, .. } => freeze.advance_slice(&hosts.stages),
        };
        match step_res {
            Ok(true) => {
                let done = active_freeze.take().unwrap();
                let (reply, img) = done.finish();
                let _ = reply.send(img);
            }
            Ok(false) => {}
            Err(err) => {
                let failed = active_freeze.take().unwrap();
                let _ = failed.reply.send(Err(err));
            }
        }
    }
}

fn sha256_file(path: &std::path::Path) -> Result<[u8; 32]> {
    use sha2::{Digest as _, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().into())
}

type Reply<T> = oneshot::Sender<Result<T>>;

/// Transaction closure running org-lock authorization check + infallible host swap (P0.2).
pub(crate) type CommitTx = Box<dyn FnOnce(&mut dyn FnMut()) -> Result<()> + Send>;

enum Command {
    SetControls {
        controls: Vec<(StageId, StageControl)>,
        reply: Reply<()>,
    },
    Step {
        batch: HostBatch,
        step: usize,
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
        expected_version: Option<u64>,
        dir: PathBuf,
        prefix: String,
        reply: Reply<PathBuf>,
    },
    InstallFull {
        verified: Box<VerifiedFull>,
        expected_version: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
        reply: Reply<ImageStamp>,
    },
    Freeze {
        permit: ImagePermit,
        reply: Reply<FrozenImage>,
    },
    Barrier {
        reply: Reply<ImageStamp>,
    },
}

fn run_owner_loop<M: ModelSpec>(mut owner: OwnerState<M>, mut rx: mpsc::Receiver<Command>) {
    let mut active_freeze: Option<ActiveFreeze> = None;
    loop {
        if active_freeze.is_some() {
            // Strictly ONE 65,536-scalar freeze slice per queue inspection (P1.10).
            match rx.try_recv() {
                Ok(cmd) => owner.handle(cmd, &mut active_freeze),
                Err(mpsc::error::TryRecvError::Empty) => {
                    owner.advance_freeze(&mut active_freeze);
                }
                Err(mpsc::error::TryRecvError::Disconnected) => break,
            }
        } else {
            let Some(cmd) = rx.blocking_recv() else {
                break;
            };
            owner.handle(cmd, &mut active_freeze);
        }
    }
}

/// Shared model-agnostic async handle to the dedicated `model-owner` OS thread.
#[derive(Clone)]
pub(crate) struct ModelOwner(mpsc::Sender<Command>);

/// Trainer-scoped owner handle exposing `step`, `evaluate`, and shared SPARTA/save methods.
#[derive(Clone)]
pub(crate) struct TrainerOwner(ModelOwner);

/// Observer-scoped owner handle with zero training/optimizer capabilities.
#[derive(Clone)]
pub(crate) struct ObserverOwner(ModelOwner);

impl TrainerOwner {
    pub(crate) fn shared(&self) -> ModelOwner {
        self.0.clone()
    }

    pub(crate) async fn step(&self, batch: HostBatch, step: usize, tokens: u64) -> Result<f64> {
        let (reply, rx) = oneshot::channel();
        self.0
            .0
            .send(Command::Step {
                batch,
                step,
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
            .0
            .send(Command::Evaluate { reply })
            .await
            .map_err(|_| anyhow::anyhow!("owner stopped"))?;
        rx.await.context("model owner failed")?
    }
}

impl ObserverOwner {
    pub(crate) fn shared(&self) -> ModelOwner {
        self.0.clone()
    }
}

impl ModelOwner {
    pub(crate) async fn start_trainer<M: ModelSpec>(
        model: M,
        config: TrainingConfig,
        index: usize,
    ) -> Result<(TrainerOwner, PreparedTrainer, std::thread::JoinHandle<()>)> {
        let (tx, rx) = mpsc::channel::<Command>(4);
        let (ready, wait) = oneshot::channel();
        let handle = std::thread::Builder::new()
            .name("model-owner".into())
            .spawn(move || {
                let (owner, prepared) = match OwnerState::load_trainer(model, &config, index) {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                if ready.send(Ok(prepared)).is_err() {
                    return;
                }
                run_owner_loop(owner, rx);
            })?;
        match wait
            .await
            .context("model owner failed during preparation")
            .and_then(|r| r)
        {
            Ok(prepared) => Ok((TrainerOwner(Self(tx)), prepared, handle)),
            Err(err) => {
                let _ = handle.join();
                Err(err)
            }
        }
    }

    pub(crate) async fn start_observer<M: ModelSpec>(
        model: M,
        config: ObserverConfig,
    ) -> Result<(ObserverOwner, PreparedCommon, std::thread::JoinHandle<()>)> {
        let (tx, rx) = mpsc::channel::<Command>(4);
        let (ready, wait) = oneshot::channel();
        let handle = std::thread::Builder::new()
            .name("observer-owner".into())
            .spawn(move || {
                let (owner, prepared) = match OwnerState::load_observer(model, &config) {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                if ready.send(Ok(prepared)).is_err() {
                    return;
                }
                run_owner_loop(owner, rx);
            })?;
        match wait
            .await
            .context("observer owner failed during preparation")
            .and_then(|r| r)
        {
            Ok(prepared) => Ok((ObserverOwner(Self(tx)), prepared, handle)),
            Err(err) => {
                let _ = handle.join();
                Err(err)
            }
        }
    }

    pub(crate) async fn set_controls(&self, controls: Vec<(StageId, StageControl)>) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send(Command::SetControls { controls, reply })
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
        expected_version: Option<u64>,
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

    pub(crate) async fn install_full(
        &self,
        verified: VerifiedFull,
        expected_version: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
    ) -> Result<ImageStamp> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send(Command::InstallFull {
                verified: Box::new(verified),
                expected_version,
                fence,
                commit_tx,
                reply,
            })
            .await
            .map_err(|_| anyhow::anyhow!("owner stopped"))?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn freeze(&self, permit: ImagePermit) -> Result<FrozenImage> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send(Command::Freeze { permit, reply })
            .await
            .map_err(|_| anyhow::anyhow!("owner stopped"))?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn barrier(&self) -> Result<ImageStamp> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send(Command::Barrier { reply })
            .await
            .map_err(|_| anyhow::anyhow!("owner stopped"))?;
        rx.await.context("model owner failed")?
    }
}
