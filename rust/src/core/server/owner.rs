//! Dedicated `model-owner` thread hosting one or more independent pipeline stages
//! (`StageHost`), supporting both GPU/CPU Full Trainers (`nn::Optimizer`) and
//! CPU-only Full Observers (`()`), incremental version-coherent CPU freezes,
//! and fenced transactional full-model bootstrap installation.

use std::{
    num::NonZeroU32,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::Thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use tch::{
    Device, Kind, Tensor,
    nn::{self, OptimizerConfig},
};
use tokio::sync::{mpsc, oneshot, watch};

use super::{
    bootstrap::InstallFence,
    descriptor::{RunIdentity, RunInputs, RunPlanV1, build_run_identity, verify_plan},
    observer::ObserverConfig,
    runtime::{Participation, TrainingConfig},
    snapshot::{FrozenImage, FrozenStage, ImagePermit},
    stage_worker::{
        AttemptCancel, AttemptKey, FallbackAdmission, FallbackForwardOut, FallbackSession,
        FallbackStepProgress, OwnedStageInput, OwnerTerminalEvent, StageWorker, WorkerLimits,
        WorkerMetrics,
    },
};
use crate::{
    core::optimization::optimizer_sparta_async_nstep::optimize_pipeline,
    data::{Corpus, CorpusIndex, HostBatch},
    models::{
        checkpoint::{CheckpointSource, LoadedStage, StageStoreRef},
        loss::DEFAULT_LOSS_CHUNK_TOKENS,
        pipeline::evaluate_pipeline,
        spec::{ImageStamp, LoadScope, ModelSpec, StageId, StageStamp, TokenSpec},
        stage::StageContext,
    },
    net::{
        AcceptedRound, AllReduceOutput, GroupOffer, VerifiedFull, VerifiedStageInstall,
        protocol::{
            pipeline::{Attempt, Summary},
            scheduling::StageControl,
        },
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

/// Scoped barrier stamp returned by Full (`Full`) or Partial (`One`) owners (ADR 008 §2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum HostedStamp {
    /// Complete dense `0..S` stamp for Full Trainer / Full Observer owners.
    Full(ImageStamp),
    /// Single-stage stamp for a Partial Trainer owner hosting stage `stage.stage_id`.
    One {
        /// Monotonic owner version.
        owner_version: u64,
        /// Hosted stage watermark.
        stage: StageStamp,
    },
}

/// Prepared immutable metadata handed back after Partial Trainer owner startup.
pub(crate) struct PreparedPartial {
    pub identity: Arc<RunIdentity>,
    pub stamp: StageStamp,
    pub owner_version: u64,
    pub device: Device,
    pub parameters: usize,
    pub corpus: Option<Corpus>,
    pub timings: String,
    /// Authoritative owner-emitted terminal outcome stream (P0-6, P0-8).
    pub terminal_rx: mpsc::UnboundedReceiver<OwnerTerminalEvent>,
}

/// Configuration for starting a single-stage Partial Trainer owner.
pub(crate) struct PartialStartConfig {
    pub training: TrainingConfig,
    pub stage_id: StageId,
    pub plan: Option<RunPlanV1>,
    pub pristine_bootstrap: bool,
    pub worker_limits: WorkerLimits,
}

/// Shared multi-stage host collection parameterized over optimizer type `O`.
struct HostSet<M: ModelSpec, O> {
    model: M,
    identity: Arc<RunIdentity>,
    tokens: TokenSpec,
    scope: LoadScope,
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

    fn hosted_stamp(&self) -> Result<HostedStamp> {
        match self.scope {
            LoadScope::Full => Ok(HostedStamp::Full(self.stamp())),
            LoadScope::Stage(k) => {
                let s = self
                    .stages
                    .iter()
                    .find(|h| h.weights.id == k)
                    .with_context(|| format!("stage {k} not installed on partial owner"))?;
                ensure!(
                    s.param_version >= 1
                        && s.param_version <= self.version
                        && self.version < u64::MAX,
                    "invalid partial hosted stamp versions"
                );
                Ok(HostedStamp::One {
                    owner_version: self.version,
                    stage: StageStamp {
                        stage_id: k,
                        stage_round: s.stage_round,
                        param_version: s.param_version,
                    },
                })
            }
        }
    }

    fn stage_mut(&mut self, id: StageId) -> Result<&mut StageHost<M::Stage, O>> {
        self.stages
            .iter_mut()
            .find(|s| s.weights.id == id)
            .with_context(|| format!("stage {id} is not hosted by this owner"))
    }

    fn control_for(&self, id: StageId) -> Option<&StageControl> {
        self.controls
            .iter()
            .find(|(sid, _)| *sid == id)
            .map(|(_, c)| c)
    }

    fn set_controls(&mut self, controls: Vec<(StageId, StageControl)>) -> Result<()> {
        ensure!(
            controls.len() == self.stages.len(),
            "control count {} != stage count {}",
            controls.len(),
            self.stages.len()
        );
        let expected_ids = self.identity.pipeline.scoped_stages(self.scope)?;
        ensure!(
            controls.len() == expected_ids.len(),
            "control count {} != scoped stage count {}",
            controls.len(),
            expected_ids.len()
        );
        for (((id, _), host), expected) in controls.iter().zip(&self.stages).zip(expected_ids) {
            ensure!(
                *id == host.weights.id && *id == expected.id,
                "stage control {id} disagrees with hosted stage {} / expected {}",
                host.weights.id,
                expected.id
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

    fn install_stage(
        &mut self,
        verified: VerifiedStageInstall,
        expected_version: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
        mut build_optimizer: impl FnMut(StageId, &nn::VarStore) -> Result<O>,
    ) -> Result<(u64, StageStamp, usize)> {
        ensure!(!self.poisoned, "owner store is poisoned");
        let LoadScope::Stage(hosted_k) = self.scope else {
            bail!("install_stage is only permitted on a single-stage Partial owner");
        };
        ensure!(
            verified.selected == hosted_k,
            "verified stage {} != hosted stage {hosted_k}",
            verified.selected
        );
        ensure!(
            !self.started_networking && self.version == expected_version,
            "stage bootstrap install is only permitted at pristine startup"
        );
        ensure!(
            verified.identity.run_id == self.identity.plan.run_id
                && verified.identity.pipeline.digest() == self.identity.plan.pipeline_digest
                && verified.identity.metadata_digest == self.identity.plan.metadata_digest
                && verified.identity.initial_weights_sha256
                    == self.identity.plan.initial_weights_sha256,
            "verified stage boundary identity disagrees with local owner identity"
        );
        let stage_stamp = verified.image.stages[usize::from(hosted_k)];
        let owner_version = verified.image.owner_version;
        let desc = self.identity.pipeline.stage(hosted_k)?.clone();
        let ctx = Arc::new(StageContext {
            descriptor: desc.clone(),
            stage_count: self.identity.pipeline.stage_count(),
            device: self.device,
            tokens: self.tokens.clone(),
            pipeline_digest: self.identity.pipeline.digest(),
        });
        let (store, module, sparta) = verified
            .stage
            .try_install(self.device, |root| self.model.build_stage(root, ctx))?;
        desc.validate_store(&store, self.device)?;
        let expected_layout = self.identity.layouts[usize::from(hosted_k)];
        ensure!(
            sparta.layout_fingerprint() == expected_layout,
            "installed stage {hosted_k} SPARTA layout mismatch"
        );
        let params = sparta.total_elems();
        let optimizer = build_optimizer(hosted_k, &store)?;
        let mut new_host = Some(vec![StageHost {
            weights: LoadedStage {
                id: hosted_k,
                store,
                module,
            },
            optimizer,
            sparta,
            param_version: stage_stamp.param_version,
            stage_round: stage_stamp.stage_round,
        }]);
        let mut old_hosts = None;
        fence.commit_with_tx(|| {
            commit_tx(&mut || {
                self.version = owner_version;
                old_hosts = Some(std::mem::replace(
                    &mut self.stages,
                    new_host.take().unwrap(),
                ));
            })
        })?;
        drop(old_hosts);
        Ok((owner_version, stage_stamp, params))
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

/// Parked same-stage SPARTA apply held outside the normal queue while a Partial
/// pipeline attempt holds the mutation fence (ADR 008 §7).
struct ParkedApply {
    stage: StageId,
    output: Box<AllReduceOutput>,
    #[cfg(feature = "test-hooks")]
    trace: Option<PathBuf>,
    reply: Reply<usize>,
}

/// Optional Full Trainer frozen-CPU fallback service state (ADR 008 §8).
struct FallbackState<T> {
    admission: FallbackAdmission,
    max_replica_bytes: u64,
    worker_limits: WorkerLimits,
    next_id: u64,
    active: Option<(u64, FallbackSession<T>)>,
}

/// Tensor-bearing model state confined exclusively to the `model-owner` OS thread.
enum OwnerState<M: ModelSpec> {
    Trainer {
        hosts: HostSet<M, nn::Optimizer>,
        validation: Vec<(Tensor, Tensor)>,
        lr: f64,
        origin: Instant,
        fallback: Option<Box<FallbackState<M::Stage>>>,
        health_tx: watch::Sender<Option<String>>,
    },
    Observer {
        hosts: HostSet<M, ()>,
    },
    Partial {
        hosts: HostSet<M, nn::Optimizer>,
        lr: f64,
        stage_id: StageId,
        worker: Box<StageWorker>,
        parked_apply: Option<ParkedApply>,
        origin: Instant,
        terminal_tx: mpsc::UnboundedSender<OwnerTerminalEvent>,
        health_tx: watch::Sender<Option<String>>,
    },
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn load_hosts<M: ModelSpec, O>(
    model: M,
    identity: Arc<RunIdentity>,
    assets: &crate::models::spec::VerifiedAssets,
    scope: LoadScope,
    source: CheckpointSource<'_>,
    device: Device,
    warmup: bool,
    mut build_optimizer: impl FnMut(StageId, &nn::VarStore) -> Result<O>,
) -> Result<(HostSet<M, O>, usize, u128, u128, u128)> {
    let start = Instant::now();
    let loaded = model.load(assets, &identity.pipeline, scope, source, device)?;
    let model_ms = start.elapsed().as_millis();

    let loaded_digest = loaded
        .source
        .full_source_sha256
        .context("model load missing whole-file SHA-256")?;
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
        tokens: assets.metadata().tokens.clone(),
        scope,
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
    fn load_trainer(
        model: M,
        c: &TrainingConfig,
        index: usize,
        plan: Option<RunPlanV1>,
        fallback_cfg: Option<(u64, WorkerLimits)>,
        health_tx: watch::Sender<Option<String>>,
    ) -> Result<(Self, PreparedTrainer)> {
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
        // P0-1: Verify any imported RunPlanV1 against locally built identity before binding!
        if let Some(imported) = plan {
            let verified_plan = verify_plan(&model, imported)?;
            ensure!(
                identity.plan.run_id == verified_plan.plan.run_id
                    && identity.plan.pipeline_digest == verified_plan.plan.pipeline_digest
                    && identity.plan.corpus_id == verified_plan.plan.corpus_id
                    && identity.plan.initial_weights_sha256
                        == verified_plan.plan.initial_weights_sha256
                    && identity.plan.inputs == verified_plan.plan.inputs
                    && identity.layouts == verified_plan.layouts
                    && identity.plan.limits == verified_plan.plan.limits,
                "local Full/fallback trainer configuration disagrees with imported --run-plan"
            );
        }

        let lr = c.lr;
        let warmup = !matches!(c.participation, Participation::Solo);
        let (hosts, parameters, model_ms, sparta_ms, warmup_ms) = load_hosts(
            model,
            identity.clone(),
            &assets,
            LoadScope::Full,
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
        let fallback = fallback_cfg.map(|(max_replica_bytes, worker_limits)| {
            Box::new(FallbackState {
                admission: FallbackAdmission::default(),
                max_replica_bytes,
                worker_limits,
                next_id: 1,
                active: None,
            })
        });
        Ok((
            Self::Trainer {
                hosts,
                validation,
                lr,
                origin: Instant::now(),
                fallback,
                health_tx,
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
            LoadScope::Full,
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

    fn load_partial(
        model: M,
        cfg: &PartialStartConfig,
        index: usize,
        health_tx: watch::Sender<Option<String>>,
    ) -> Result<(Self, PreparedPartial)> {
        let c = &cfg.training;
        tch::set_num_threads(c.threads);
        let start = Instant::now();
        let assets = model.verify_assets(&c.model_dir)?;
        let device = c.device.resolve(index, &model)?;
        let assets_ms = start.elapsed().as_millis();

        // P1-3: Library-level enforcement that every Partial bootstrap requires a verified plan.
        if cfg.pristine_bootstrap {
            ensure!(
                cfg.plan.is_some(),
                "partial startup bootstrap from observer requires a verified RunPlanV1"
            );
        }

        let (identity, corpus, inspect_ms) = if let Some(plan) = cfg.plan.clone() {
            let identity = Arc::new(verify_plan(&model, plan)?);
            let s = identity.pipeline.stage_count();
            ensure!(s >= 2, "partial trainer requires stage_count >= 2");
            ensure!(
                cfg.stage_id < s,
                "partial stage {} out of range for S={s}",
                cfg.stage_id
            );
            // P1-1: Compile configured split and verify exact digest, inputs, and RoundLimits!
            let compiled_split = model.pipeline(&c.split)?;
            ensure!(
                compiled_split.digest() == identity.plan.pipeline_digest,
                "configured pipeline split disagrees with verified run plan"
            );
            let expected_limits = crate::net::protocol::matchmaking::RoundLimits::new(c.timeout)?;
            ensure!(
                expected_limits == identity.plan.limits,
                "configured timeout/limits disagree with verified run plan"
            );
            let expected_inputs = RunInputs::from_training(c)?;
            ensure!(
                expected_inputs == identity.plan.inputs,
                "partial training inputs disagree with verified run plan"
            );
            let t0 = Instant::now();
            let corpus = if cfg.stage_id == 0 {
                let idx = CorpusIndex::inspect(&c.data)?;
                ensure!(
                    idx.corpus_id() == identity.plan.corpus_id,
                    "stage-0 corpus_id disagrees with verified run plan"
                );
                Some(Corpus::with_index(idx, assets.tokenizer()))
            } else {
                None
            };
            (identity, corpus, t0.elapsed().as_millis())
        } else {
            ensure!(
                cfg.stage_id == 0,
                "downstream partial stage {} requires a verified --run-plan",
                cfg.stage_id
            );
            let t0 = Instant::now();
            let idx = CorpusIndex::inspect(&c.data)?;
            let corpus = Corpus::with_index(idx, assets.tokenizer());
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
            ensure!(
                identity.pipeline.stage_count() >= 2,
                "partial trainer requires stage_count >= 2"
            );
            (identity, Some(corpus), t0.elapsed().as_millis())
        };

        let scope = LoadScope::Stage(cfg.stage_id);
        let lr = c.lr;
        let (hosts, parameters, model_ms, sparta_ms, warmup_ms) = if cfg.pristine_bootstrap {
            ensure!(
                c.weights.is_none(),
                "cannot combine --weights with Observer stage bootstrap"
            );
            let set = HostSet {
                model,
                identity: identity.clone(),
                tokens: assets.metadata().tokens.clone(),
                scope,
                stages: Vec::new(),
                controls: Vec::new(),
                device,
                version: 1,
                started_networking: false,
                poisoned: false,
            };
            (set, 0, 0, 0, 0)
        } else {
            let source = match c.weights.as_deref() {
                Some(p) => CheckpointSource::Full(p),
                None => CheckpointSource::Base,
            };
            load_hosts(
                model,
                identity.clone(),
                &assets,
                scope,
                source,
                device,
                true,
                |_, store| Ok(nn::AdamW::default().build(store, lr)?),
            )?
        };

        let stamp = StageStamp {
            stage_id: cfg.stage_id,
            stage_round: 0,
            param_version: 1,
        };
        let timings = format!(
            "role=partial stage={} requested={:?} assets_ms={assets_ms} inspect_ms={inspect_ms} model_ms={model_ms} sparta_ms={sparta_ms} warmup_ms={warmup_ms}",
            cfg.stage_id, c.device
        );
        let owner_version = hosts.version;
        let (terminal_tx, terminal_rx) = mpsc::unbounded_channel();
        Ok((
            Self::Partial {
                hosts,
                lr,
                stage_id: cfg.stage_id,
                worker: Box::new(StageWorker::new(cfg.worker_limits)),
                parked_apply: None,
                origin: Instant::now(),
                terminal_tx,
                health_tx,
            },
            PreparedPartial {
                identity,
                stamp,
                owner_version,
                device,
                parameters,
                corpus,
                timings,
                terminal_rx,
            },
        ))
    }

    fn step(&mut self, batch: HostBatch, step: usize, tokens: u64) -> Result<f64> {
        let Self::Trainer {
            hosts,
            fallback,
            health_tx,
            ..
        } = self
        else {
            bail!("non-full trainer owner cannot execute local full-pipeline steps");
        };
        if hosts.poisoned {
            let _ = health_tx.send(Some("full trainer store is poisoned".into()));
            bail!("owner store is poisoned");
        }
        let step_start = Instant::now();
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
        if let Some(fb) = fallback.as_mut() {
            fb.admission.record_local_step(step_start.elapsed());
        }
        Ok(value)
    }

    fn evaluate(&self) -> Result<(u64, f64)> {
        let Self::Trainer {
            hosts, validation, ..
        } = self
        else {
            bail!("only full trainer owner can evaluate full validation windows");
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
            Self::Partial { hosts, .. } => hosts.stamp(),
        }
    }

    fn hosted_stamp(&self) -> Result<HostedStamp> {
        match self {
            Self::Trainer { hosts, .. } => hosts.hosted_stamp(),
            Self::Observer { hosts } => hosts.hosted_stamp(),
            Self::Partial { hosts, .. } => hosts.hosted_stamp(),
        }
    }

    /// Sweeps expired/cancelled attempts/leases/writer-grace on Partial AND Fallback owners
    /// and flushes parked applies once a Partial worker returns to Idle (ADR 008 §7–§8, P0-2).
    fn sweep_and_flush_parked(&mut self, active_freeze: &mut Option<ActiveFreeze>) {
        match self {
            Self::Partial {
                hosts,
                stage_id,
                worker,
                parked_apply,
                origin,
                terminal_tx,
                ..
            } => {
                let now = origin.elapsed();
                if let Ok(host) = hosts.stage_mut(*stage_id)
                    && let Some(ev) = worker.sweep(now, &mut host.optimizer)
                {
                    let _ = terminal_tx.send(ev);
                }
                if !worker.is_active()
                    && let Some(parked) = parked_apply.take()
                {
                    worker.clear_writer_pending();
                    if !parked.reply.is_closed() {
                        let res = hosts.apply(
                            parked.stage,
                            *parked.output,
                            active_freeze,
                            #[cfg(feature = "test-hooks")]
                            parked.trace,
                        );
                        let _ = parked.reply.send(res);
                    }
                }
            }
            Self::Trainer {
                origin,
                fallback: Some(fb),
                ..
            } => {
                let now = origin.elapsed();
                if fb
                    .active
                    .as_ref()
                    .is_some_and(|(_, sess)| sess.is_expired_or_cancelled(now))
                {
                    let t0 = Instant::now();
                    if let Some((_, sess)) = fb.active.take() {
                        sess.cancel_now();
                        drop(sess);
                    }
                    fb.admission.debit_owner_time(t0.elapsed());
                }
            }
            _ => {}
        }
    }

    fn next_park_timeout(&self) -> Option<Duration> {
        match self {
            Self::Partial { worker, origin, .. } => {
                let exp = worker.next_expiry()?;
                Some(exp.saturating_sub(origin.elapsed()))
            }
            Self::Trainer {
                origin,
                fallback: Some(fb),
                ..
            } => {
                let (_, sess) = fb.active.as_ref()?;
                Some(sess.next_expiry().saturating_sub(origin.elapsed()))
            }
            _ => None,
        }
    }

    fn handle(&mut self, cmd: Command, active_freeze: &mut Option<ActiveFreeze>) {
        match cmd {
            Command::SetControls { controls, reply } => {
                if !reply.is_closed() {
                    let res = match self {
                        Self::Trainer { hosts, .. } => hosts.set_controls(controls),
                        Self::Observer { hosts } => hosts.set_controls(controls),
                        Self::Partial { hosts, .. } => hosts.set_controls(controls),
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
                        Self::Partial { hosts, .. } => hosts.prepare(stage, round),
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
                        Self::Partial { hosts, .. } => hosts.accept(stage, *offer),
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
                if reply.is_closed() {
                    return;
                }
                match self {
                    Self::Trainer { hosts, .. } => {
                        let _ = reply.send(hosts.apply(
                            stage,
                            *output,
                            active_freeze,
                            #[cfg(feature = "test-hooks")]
                            trace,
                        ));
                    }
                    Self::Observer { hosts } => {
                        let _ = reply.send(hosts.apply(
                            stage,
                            *output,
                            active_freeze,
                            #[cfg(feature = "test-hooks")]
                            trace,
                        ));
                    }
                    Self::Partial {
                        hosts,
                        worker,
                        parked_apply,
                        origin,
                        ..
                    } => {
                        if worker.is_active() {
                            if parked_apply.is_some() {
                                let _ = reply.send(Err(anyhow::anyhow!(
                                    "invariant failure: second concurrent SPARTA Apply parked on stage {stage}"
                                )));
                                return;
                            }
                            worker.mark_writer_pending(origin.elapsed());
                            *parked_apply = Some(ParkedApply {
                                stage,
                                output,
                                #[cfg(feature = "test-hooks")]
                                trace,
                                reply,
                            });
                        } else {
                            let _ = reply.send(hosts.apply(
                                stage,
                                *output,
                                active_freeze,
                                #[cfg(feature = "test-hooks")]
                                trace,
                            ));
                        }
                    }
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
                        Self::Partial { hosts, .. } => {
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
                        Self::Partial { .. } => {
                            Err(anyhow::anyhow!("install_full invalid on Partial owner"))
                        }
                    };
                    let _ = reply.send(res);
                }
            }
            Command::InstallStage {
                verified,
                expected_version,
                fence,
                commit_tx,
                reply,
            } => {
                if !reply.is_closed() {
                    let res = match self {
                        Self::Partial { hosts, lr, .. } => {
                            let lr = *lr;
                            hosts.install_stage(
                                *verified,
                                expected_version,
                                fence,
                                commit_tx,
                                |_, store| Ok(nn::AdamW::default().build(store, lr)?),
                            )
                        }
                        _ => Err(anyhow::anyhow!(
                            "install_stage is only valid on a Partial owner"
                        )),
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
                    Self::Partial { .. } => {
                        let _ = reply.send(Err(anyhow::anyhow!(
                            "full freeze is unavailable on Partial owner"
                        )));
                    }
                }
            }
            Command::Barrier { reply } => {
                if !reply.is_closed() {
                    let _ = reply.send(Ok(self.stamp()));
                }
            }
            Command::BarrierScoped { reply } => {
                if !reply.is_closed() {
                    let _ = reply.send(self.hosted_stamp());
                }
            }
            Command::Pipeline(pcmd) => self.handle_pipeline(pcmd),
        }
    }

    fn handle_pipeline(&mut self, cmd: PipelineCommand) {
        match cmd {
            PipelineCommand::BeginAttempt {
                attempt,
                service_epoch,
                batch,
                context,
                micros,
                offered_window,
                deadline,
                cancel,
                reply,
            } => {
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        origin,
                        ..
                    } => (|| {
                        ensure!(!hosts.poisoned, "poisoned: owner store is poisoned");
                        let now = origin.elapsed();
                        // P0-2, P1-26: Use caller's original absolute deadline without extending at dequeue!
                        let abs_deadline = deadline
                            .checked_duration_since(*origin)
                            .unwrap_or(Duration::ZERO);
                        let pipeline = hosts.identity.pipeline.clone();
                        let host = hosts.stage_mut(*stage_id)?;
                        worker.begin_attempt(
                            host,
                            &pipeline,
                            attempt,
                            service_epoch,
                            batch,
                            context,
                            micros,
                            offered_window,
                            now,
                            abs_deadline,
                            cancel,
                        )
                    })(),
                    _ => Err(anyhow::anyhow!("BeginAttempt only valid on Partial owner")),
                };
                // Handle failed oneshot delivery directly (no is_closed() TOCTOU race, P0-2).
                if let Err(Ok((key, _))) = reply.send(res)
                    && let Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        terminal_tx,
                        ..
                    } = self
                    && let Ok(host) = hosts.stage_mut(*stage_id)
                    && let Some(ev) =
                        worker.abort_attempt(Some(key), &mut host.optimizer, false, "lost_reply")
                {
                    let _ = terminal_tx.send(ev);
                }
            }
            PipelineCommand::ReserveSlot { key, i, reply } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        origin,
                        ..
                    } => (|| {
                        let host = hosts.stage_mut(*stage_id)?;
                        worker.reserve_slot(host, key, i, origin.elapsed())
                    })(),
                    _ => Err(anyhow::anyhow!("ReserveSlot only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::ReleaseSlot { key, i, reply } => {
                let res = match self {
                    Self::Partial { worker, .. } => worker.release_slot(key, i),
                    _ => Ok(()),
                };
                if let Some(r) = reply {
                    let _ = r.send(res);
                }
            }
            PipelineCommand::ForwardItem {
                key,
                i,
                input,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        origin,
                        ..
                    } => (|| {
                        let host = hosts.stage_mut(*stage_id)?;
                        let out = worker.forward_item(host, key, i, input, origin.elapsed())?;
                        // P0-3, P1-26: Recheck attempt & slot expiry AFTER native LibTorch work!
                        let _ = worker.verify_post_native_slot(key, i, origin.elapsed())?;
                        Ok(out)
                    })(),
                    _ => Err(anyhow::anyhow!("ForwardItem only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::LossItem {
                key,
                i,
                input,
                targets_u32,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        origin,
                        ..
                    } => (|| {
                        let host = hosts.stage_mut(*stage_id)?;
                        let (loss, valid, grad) = worker.loss_item(
                            host,
                            key,
                            i,
                            input,
                            &targets_u32,
                            origin.elapsed(),
                        )?;
                        let slot_exp = worker.verify_post_native_slot(key, i, origin.elapsed())?;
                        let slot_dl = slot_exp.map(|d| tokio::time::Instant::from_std(*origin + d));
                        Ok((loss, valid, grad, slot_dl))
                    })(),
                    _ => Err(anyhow::anyhow!("LossItem only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::BackwardItem {
                key,
                i,
                grad_values,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        origin,
                        ..
                    } => (|| {
                        let host = hosts.stage_mut(*stage_id)?;
                        let now = origin.elapsed();
                        let (grad, slot_exp) =
                            worker.backward_item(host, key, i, &grad_values, now, || {
                                origin.elapsed()
                            })?;
                        let slot_dl = slot_exp.map(|d| tokio::time::Instant::from_std(*origin + d));
                        Ok((grad, slot_dl))
                    })(),
                    _ => Err(anyhow::anyhow!("BackwardItem only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::PrepareStep { key, reply } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        origin,
                        terminal_tx,
                        health_tx,
                        ..
                    } => (|| {
                        ensure!(!hosts.poisoned, "poisoned: owner store is poisoned");
                        let ctrl = hosts.control_for(*stage_id).cloned();
                        let owner_ver = hosts.version;
                        let host = hosts.stage_mut(*stage_id)?;
                        let res = worker.prepare_step(
                            host,
                            owner_ver,
                            ctrl.as_ref(),
                            key,
                            origin.elapsed(),
                        );
                        if let Err(err) = res {
                            // P0-8: Propagate counter/credit exhaustion poison immediately on Prepare!
                            if worker.phase() == super::stage_worker::WorkerPhase::Poisoned {
                                hosts.poisoned = true;
                                let reason = format!("{err:#}");
                                let _ = terminal_tx.send(OwnerTerminalEvent::Poisoned {
                                    reason: reason.clone(),
                                });
                                let _ = health_tx.send(Some(reason));
                            }
                            return Err(err);
                        }
                        res
                    })(),
                    _ => Err(anyhow::anyhow!("PrepareStep only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::ScaleStep { key, scale, reply } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        origin,
                        ..
                    } => (|| {
                        let host = hosts.stage_mut(*stage_id)?;
                        worker.scale_step(host, key, scale, origin.elapsed())
                    })(),
                    _ => Err(anyhow::anyhow!("ScaleStep only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::MarkCommitStarted { key, reply } => {
                let res = match self {
                    Self::Partial { worker, origin, .. } => worker
                        .mark_commit_decision_started(key)
                        .map(|wd| wd.map(|d| tokio::time::Instant::from_std(*origin + d))),
                    _ => Err(anyhow::anyhow!(
                        "MarkCommitStarted only valid on Partial owner"
                    )),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::CommitStep {
                key,
                authorize,
                reply,
            } => {
                let res = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        origin,
                        terminal_tx,
                        health_tx,
                        ..
                    } => (|| {
                        ensure!(!hosts.poisoned, "poisoned: owner store is poisoned");
                        let ctrl = hosts.control_for(*stage_id).cloned();
                        let mut owner_ver = hosts.version;
                        let host = hosts.stage_mut(*stage_id)?;
                        let origin_val = *origin;
                        let res = worker.commit_step(
                            host,
                            &mut owner_ver,
                            ctrl.as_ref(),
                            key,
                            origin.elapsed(),
                            |writer_dl, mutate| {
                                let abs_wd = writer_dl
                                    .map(|d| tokio::time::Instant::from_std(origin_val + d));
                                authorize(abs_wd, mutate)
                            },
                        );
                        match res {
                            Ok((ov, pv, tokens, ev)) => {
                                hosts.version = ov;
                                let _ = terminal_tx.send(ev);
                                Ok((ov, pv, tokens))
                            }
                            Err(err) => {
                                if worker.phase() == super::stage_worker::WorkerPhase::Poisoned {
                                    hosts.poisoned = true;
                                    let reason = format!("{err:#}");
                                    let _ = terminal_tx.send(OwnerTerminalEvent::Poisoned {
                                        reason: reason.clone(),
                                    });
                                    let _ = health_tx.send(Some(reason));
                                }
                                Err(err)
                            }
                        }
                    })(),
                    _ => Err(anyhow::anyhow!("CommitStep only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::AbortAttempt { key, reply } => {
                let aborted = match self {
                    Self::Partial {
                        hosts,
                        stage_id,
                        worker,
                        terminal_tx,
                        ..
                    } => hosts
                        .stage_mut(*stage_id)
                        .map(|h| {
                            if let Some(ev) =
                                worker.abort_attempt(Some(key), &mut h.optimizer, false, "abort")
                            {
                                let _ = terminal_tx.send(ev);
                                true
                            } else {
                                false
                            }
                        })
                        .unwrap_or(false),
                    _ => false,
                };
                if let Some(r) = reply {
                    let _ = r.send(Ok(aborted));
                }
            }
            PipelineCommand::WorkerMetrics { reply } => {
                let res = match self {
                    Self::Partial { worker, .. } => Ok(worker.metrics()),
                    _ => Err(anyhow::anyhow!("WorkerMetrics only valid on Partial owner")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::BeginFallback {
                first,
                end,
                batch,
                context,
                micros,
                offered_window,
                deadline,
                cancel,
                reply,
            } => {
                let res = match self {
                    Self::Trainer {
                        hosts,
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        ensure!(!hosts.poisoned, "poisoned: full trainer store is poisoned");
                        ensure!(fb.active.is_none(), "busy: fallback slot already occupied");
                        let now = origin.elapsed();
                        let abs_deadline = deadline
                            .checked_duration_since(*origin)
                            .unwrap_or(Duration::ZERO);
                        ensure!(now < abs_deadline, "fallback deadline already expired");
                        ensure!(
                            fb.admission.try_admit(now),
                            "busy: fallback anti-starvation budget exhausted"
                        );
                        let t0 = Instant::now();
                        let session_res = FallbackSession::snapshot_from_hosts(
                            &hosts.model,
                            &hosts.identity.pipeline,
                            &hosts.tokens,
                            &hosts.stages,
                            first,
                            end,
                            batch,
                            context,
                            micros,
                            offered_window,
                            fb.worker_limits,
                            fb.max_replica_bytes,
                            now,
                            abs_deadline,
                            cancel,
                        );
                        fb.admission.debit_owner_time(t0.elapsed());
                        let mut session = session_res?;
                        session.set_source_owner_version(hosts.version);
                        let id = fb.next_id;
                        fb.next_id = fb
                            .next_id
                            .checked_add(1)
                            .context("fallback session id exhausted")?;
                        let window = session.window();
                        let copied = session.copied_bytes();
                        fb.active = Some((id, session));
                        Ok((id, window, copied))
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                // Direct send check eliminates lost-reply race (P0-2).
                if let Err(Ok((id, _, _))) = reply.send(res)
                    && let Self::Trainer {
                        fallback: Some(fb), ..
                    } = self
                    && fb.active.as_ref().is_some_and(|(cur, _)| *cur == id)
                    && let Some((_, sess)) = fb.active.take()
                {
                    sess.cancel_now();
                }
            }
            PipelineCommand::ExtendFallback { session_id, reply } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        hosts,
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        ensure!(!hosts.poisoned, "poisoned: full trainer store is poisoned");
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let r = sess.extend_one_stage(
                            &hosts.model,
                            &hosts.identity.pipeline,
                            &hosts.tokens,
                            &hosts.stages,
                            hosts.version,
                            origin.elapsed(),
                        );
                        fb.admission.debit_owner_time(t0.elapsed());
                        r
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FallbackReserveSlot {
                session_id,
                i,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let r = sess.reserve_slot(i, origin.elapsed());
                        fb.admission.debit_owner_time(t0.elapsed());
                        r
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FallbackReleaseSlot {
                session_id,
                i,
                reply,
            } => {
                if let Self::Trainer {
                    fallback: Some(fb), ..
                } = self
                    && let Some((cur, sess)) = fb.active.as_mut()
                    && *cur == session_id
                {
                    sess.release_slot(i);
                }
                if let Some(r) = reply {
                    let _ = r.send(Ok(()));
                }
            }
            PipelineCommand::FallbackStartForward {
                session_id,
                i,
                input,
                targets_u32,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let r = sess.start_forward_cursor(i, input, targets_u32, origin.elapsed());
                        fb.admission.debit_owner_time(t0.elapsed());
                        r
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FallbackForwardQuantum {
                session_id,
                i: _i,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let out = sess.step_forward_quantum(origin.elapsed(), || origin.elapsed());
                        fb.admission.debit_owner_time(t0.elapsed());
                        let prog = out?;
                        Ok(match prog {
                            FallbackStepProgress::Pending => FallbackStepProgress::Pending,
                            FallbackStepProgress::Done((v, slot_exp)) => {
                                let slot_dl =
                                    slot_exp.map(|d| tokio::time::Instant::from_std(*origin + d));
                                FallbackStepProgress::Done((v, slot_dl))
                            }
                        })
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FallbackStartBackward {
                session_id,
                i,
                grad_values,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let r = sess.start_backward_cursor(i, grad_values, origin.elapsed());
                        fb.admission.debit_owner_time(t0.elapsed());
                        r
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FallbackBackwardQuantum {
                session_id,
                i: _i,
                reply,
            } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let out = sess.step_backward_quantum(origin.elapsed(), || origin.elapsed());
                        fb.admission.debit_owner_time(t0.elapsed());
                        let prog = out?;
                        Ok(match prog {
                            FallbackStepProgress::Pending => FallbackStepProgress::Pending,
                            FallbackStepProgress::Done((g, _, slot_exp)) => {
                                let slot_dl =
                                    slot_exp.map(|d| tokio::time::Instant::from_std(*origin + d));
                                FallbackStepProgress::Done((g, slot_dl))
                            }
                        })
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FallbackStartSummary { session_id, reply } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let out = sess.start_summary_cursor(origin.elapsed());
                        fb.admission.debit_owner_time(t0.elapsed());
                        out
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FallbackSummaryQuantum { session_id, reply } => {
                if reply.is_closed() {
                    return;
                }
                let res = match self {
                    Self::Trainer {
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        let (cur, sess) =
                            fb.active.as_mut().context("no active fallback session")?;
                        ensure!(*cur == session_id, "fallback session id mismatch");
                        let t0 = Instant::now();
                        let out = sess.step_summary_quantum(origin.elapsed());
                        fb.admission.debit_owner_time(t0.elapsed());
                        out
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::FinishFallback {
                session_id,
                authorize,
                reply,
            } => {
                // Strict normal-completion cleanup: verify healthy owner, exact live completed
                // session, and run atomic commit authorization AT owner execution before dropping
                // private CPU copies WITHOUT firing `cancel_now()`!
                let res = match self {
                    Self::Trainer {
                        hosts,
                        origin,
                        fallback: Some(fb),
                        ..
                    } => (|| {
                        ensure!(!hosts.poisoned, "poisoned: full trainer store is poisoned");
                        let (cur, sess) = fb
                            .active
                            .as_ref()
                            .context("stale FinishFallback: no active fallback session")?;
                        ensure!(
                            *cur == session_id,
                            "stale FinishFallback: session id mismatch"
                        );
                        sess.verify_ready_to_finish(origin.elapsed())?;
                        authorize(None, &mut || Ok(()))?;
                        let t0 = Instant::now();
                        let _ = fb.active.take();
                        fb.admission.debit_owner_time(t0.elapsed());
                        Ok(())
                    })(),
                    _ => Err(anyhow::anyhow!("fallback service is not enabled")),
                };
                let _ = reply.send(res);
            }
            PipelineCommand::AbortFallback { session_id, reply } => {
                if let Self::Trainer {
                    fallback: Some(fb), ..
                } = self
                    && fb
                        .active
                        .as_ref()
                        .is_some_and(|(cur, _)| *cur == session_id)
                {
                    let t0 = Instant::now();
                    if let Some((_, sess)) = fb.active.take() {
                        sess.cancel_now();
                        drop(sess);
                    }
                    fb.admission.debit_owner_time(t0.elapsed());
                }
                if let Some(r) = reply {
                    let _ = r.send(Ok(()));
                }
            }
            PipelineCommand::EnableFallbackIdleDrain { reply } => {
                if let Self::Trainer {
                    origin,
                    fallback: Some(fb),
                    ..
                } = self
                {
                    fb.admission.enable_idle_drain(origin.elapsed());
                }
                let _ = reply.send(Ok(()));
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
            Self::Partial { .. } => {
                let failed = active_freeze.take().unwrap();
                let _ = failed
                    .reply
                    .send(Err(anyhow::anyhow!("freeze invalid on Partial owner")));
                return;
            }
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

/// One-shot authorization closure run immediately prior to irreversible local `AdamW::step()`,
/// executing the mutation closure while the generation fence (`commit_lock`) is held (P0-4).
pub(crate) type AuthorizeCommit = Box<
    dyn FnOnce(Option<tokio::time::Instant>, &mut (dyn FnMut() -> Result<()> + Send)) -> Result<()>
        + Send,
>;

type LossItemReply = (f32, u64, Option<Vec<f32>>, Option<tokio::time::Instant>);
type BackwardItemReply = (Option<Vec<f32>>, Option<tokio::time::Instant>);

enum PipelineCommand {
    BeginAttempt {
        attempt: Attempt,
        service_epoch: u64,
        batch: u16,
        context: u32,
        micros: u16,
        offered_window: u16,
        deadline: Instant,
        cancel: AttemptCancel,
        reply: Reply<(AttemptKey, u16)>,
    },
    ReserveSlot {
        key: AttemptKey,
        i: u16,
        reply: Reply<()>,
    },
    ReleaseSlot {
        key: AttemptKey,
        i: u16,
        reply: Option<Reply<()>>,
    },
    ForwardItem {
        key: AttemptKey,
        i: u16,
        input: OwnedStageInput,
        reply: Reply<Vec<f32>>,
    },
    LossItem {
        key: AttemptKey,
        i: u16,
        input: OwnedStageInput,
        targets_u32: Vec<u32>,
        reply: Reply<LossItemReply>,
    },
    BackwardItem {
        key: AttemptKey,
        i: u16,
        grad_values: Vec<f32>,
        reply: Reply<BackwardItemReply>,
    },
    PrepareStep {
        key: AttemptKey,
        reply: Reply<Summary>,
    },
    ScaleStep {
        key: AttemptKey,
        scale: f64,
        reply: Reply<()>,
    },
    MarkCommitStarted {
        key: AttemptKey,
        reply: Reply<Option<tokio::time::Instant>>,
    },
    CommitStep {
        key: AttemptKey,
        authorize: AuthorizeCommit,
        reply: Reply<(u64, u64, u64)>,
    },
    AbortAttempt {
        key: AttemptKey,
        reply: Option<Reply<bool>>,
    },
    WorkerMetrics {
        reply: Reply<WorkerMetrics>,
    },
    BeginFallback {
        first: StageId,
        end: StageId,
        batch: u16,
        context: u32,
        micros: u16,
        offered_window: u16,
        deadline: Instant,
        cancel: AttemptCancel,
        reply: Reply<(u64, u16, u64)>,
    },
    ExtendFallback {
        session_id: u64,
        reply: Reply<(StageId, u16, u64)>,
    },
    FallbackReserveSlot {
        session_id: u64,
        i: u16,
        reply: Reply<()>,
    },
    FallbackReleaseSlot {
        session_id: u64,
        i: u16,
        reply: Option<Reply<()>>,
    },
    FallbackStartForward {
        session_id: u64,
        i: u16,
        input: OwnedStageInput,
        targets_u32: Vec<u32>,
        reply: Reply<()>,
    },
    FallbackForwardQuantum {
        session_id: u64,
        i: u16,
        reply: Reply<FallbackStepProgress<(FallbackForwardOut, Option<tokio::time::Instant>)>>,
    },
    FallbackStartBackward {
        session_id: u64,
        i: u16,
        grad_values: Vec<f32>,
        reply: Reply<()>,
    },
    FallbackBackwardQuantum {
        session_id: u64,
        i: u16,
        reply: Reply<FallbackStepProgress<BackwardItemReply>>,
    },
    FallbackStartSummary {
        session_id: u64,
        reply: Reply<()>,
    },
    FallbackSummaryQuantum {
        session_id: u64,
        reply: Reply<FallbackStepProgress<Summary>>,
    },
    FinishFallback {
        session_id: u64,
        authorize: AuthorizeCommit,
        reply: Reply<()>,
    },
    AbortFallback {
        session_id: u64,
        reply: Option<Reply<()>>,
    },
    EnableFallbackIdleDrain {
        reply: Reply<()>,
    },
}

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
    InstallStage {
        verified: Box<VerifiedStageInstall>,
        expected_version: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
        reply: Reply<(u64, StageStamp, usize)>,
    },
    Freeze {
        permit: ImagePermit,
        reply: Reply<FrozenImage>,
    },
    Barrier {
        reply: Reply<ImageStamp>,
    },
    BarrierScoped {
        reply: Reply<HostedStamp>,
    },
    Pipeline(PipelineCommand),
}

/// Synchronous wake handle unparking the dedicated owner thread whenever a command is
/// enqueued, an attempt cancellation latch is set, or the last handle drops (ADR 008 §7).
pub(crate) struct OwnerWaker {
    thread: Thread,
    woken: AtomicBool,
}

impl OwnerWaker {
    fn new(thread: Thread) -> Self {
        Self {
            thread,
            woken: AtomicBool::new(false),
        }
    }

    /// Synchronously wakes the owner thread (safe to call from Drop / async tasks).
    pub(crate) fn wake(&self) {
        self.woken.store(true, Ordering::Release);
        self.thread.unpark();
    }
}

fn run_owner_loop<M: ModelSpec>(
    mut owner: OwnerState<M>,
    mut rx: mpsc::Receiver<Command>,
    mut pipeline_rx: mpsc::Receiver<PipelineCommand>,
    waker: Arc<OwnerWaker>,
) {
    let mut active_freeze: Option<ActiveFreeze> = None;
    let mut main_closed = false;
    let mut pipe_closed = false;

    loop {
        owner.sweep_and_flush_parked(&mut active_freeze);

        // P1-14: Bounded arbitration — service up to 4 ready ordinary commands (local Full steps,
        // SPARTA Prepare/Accept/Apply, Save, Barrier) before yielding 1 quantum to pipeline_rx,
        // so ready local work always wins without starving active fallback quanta!
        let mut did_work = false;
        if !main_closed {
            for _ in 0..4 {
                match rx.try_recv() {
                    Ok(cmd) => {
                        owner.handle(cmd, &mut active_freeze);
                        owner.sweep_and_flush_parked(&mut active_freeze);
                        did_work = true;
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        main_closed = true;
                        break;
                    }
                }
            }
        }
        if !pipe_closed {
            match pipeline_rx.try_recv() {
                Ok(pcmd) => {
                    owner.handle(Command::Pipeline(pcmd), &mut active_freeze);
                    owner.sweep_and_flush_parked(&mut active_freeze);
                    did_work = true;
                }
                Err(mpsc::error::TryRecvError::Empty) => {}
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    pipe_closed = true;
                }
            }
        }
        if !did_work && active_freeze.is_some() {
            owner.advance_freeze(&mut active_freeze);
            did_work = true;
        }

        if main_closed && pipe_closed && active_freeze.is_none() {
            break;
        }
        if did_work {
            continue;
        }

        // Re-check wake flag before parking so no wake between try_recv and park is lost.
        if waker.woken.swap(false, Ordering::AcqRel) {
            continue;
        }
        match owner.next_park_timeout() {
            Some(dur) if dur.is_zero() => continue,
            Some(dur) => std::thread::park_timeout(dur.min(Duration::from_millis(50))),
            None => std::thread::park_timeout(Duration::from_millis(50)),
        }
    }
}

/// Shared model-agnostic async handle to the dedicated `model-owner` OS thread.
#[derive(Clone)]
pub(crate) struct ModelOwner {
    tx: mpsc::Sender<Command>,
    pipeline_tx: mpsc::Sender<PipelineCommand>,
    waker: Arc<OwnerWaker>,
    health: watch::Receiver<Option<String>>,
}

/// Trainer-scoped owner handle exposing `step`, `evaluate`, fallback RPCs, and shared SPARTA/save methods.
#[derive(Clone)]
pub(crate) struct TrainerOwner(ModelOwner);

/// Observer-scoped owner handle with zero training/optimizer capabilities.
#[derive(Clone)]
pub(crate) struct ObserverOwner(ModelOwner);

/// Partial-Trainer-scoped owner handle exposing keyed activation leases, VJP, and commit commands.
#[derive(Clone)]
pub(crate) struct PartialOwner(ModelOwner);

impl TrainerOwner {
    pub(crate) fn shared(&self) -> ModelOwner {
        self.0.clone()
    }

    pub(crate) fn waker(&self) -> Arc<OwnerWaker> {
        self.0.waker.clone()
    }

    pub(crate) async fn step(&self, batch: HostBatch, step: usize, tokens: u64) -> Result<f64> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_main(Command::Step {
                batch,
                step,
                tokens,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn evaluate(&self) -> Result<(u64, f64)> {
        let (reply, rx) = oneshot::channel();
        self.0.send_main(Command::Evaluate { reply }).await?;
        rx.await.context("model owner failed")?
    }

    /// Snapshots committed weights for `[first, end)` into a private CPU fallback session,
    /// returning `(session_id, negotiated_window, copied_bytes)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn begin_fallback(
        &self,
        first: StageId,
        end: StageId,
        batch: u16,
        context: u32,
        micros: u16,
        offered_window: u16,
        deadline: Instant,
        cancel: AttemptCancel,
    ) -> Result<(u64, u16, u64)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::BeginFallback {
                first,
                end,
                batch,
                context,
                micros,
                offered_window,
                deadline,
                cancel,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    /// Extends an active CPU fallback session by one stage in-place without re-charging
    /// `FallbackAdmission` or firing cancellation.
    pub(crate) async fn extend_fallback(&self, session_id: u64) -> Result<(StageId, u16, u64)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::ExtendFallback { session_id, reply })
            .await?;
        rx.await.context("model owner failed")?
    }

    /// Pre-reserves a fallback activation slot before tensor ingress (P0-3).
    pub(crate) async fn fallback_reserve_slot(&self, session_id: u64, i: u16) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::FallbackReserveSlot {
                session_id,
                i,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    /// Releases a terminal fallback activation slot after `BackwardResp` is written/dropped.
    pub(crate) async fn fallback_release_slot(&self, session_id: u64, i: u16) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::FallbackReleaseSlot {
                session_id,
                i,
                reply: Some(reply),
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    /// Runs one microbatch forward (or terminal loss+VJP) on the active CPU fallback session,
    /// yielding between stages so a ready local Full `Step` waits at most one stage quantum (P1-14).
    pub(crate) async fn fallback_forward(
        &self,
        session_id: u64,
        i: u16,
        input: OwnedStageInput,
        targets_u32: Vec<u32>,
    ) -> Result<(FallbackForwardOut, Option<tokio::time::Instant>)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::FallbackStartForward {
                session_id,
                i,
                input,
                targets_u32,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")??;
        loop {
            let (reply, rx) = oneshot::channel();
            self.0
                .send_pipeline(PipelineCommand::FallbackForwardQuantum {
                    session_id,
                    i,
                    reply,
                })
                .await?;
            match rx.await.context("model owner failed")?? {
                FallbackStepProgress::Pending => continue,
                FallbackStepProgress::Done(out) => return Ok(out),
            }
        }
    }

    /// Runs one reverse microbatch VJP on a non-terminal CPU fallback session one stage per quantum (P1-14).
    pub(crate) async fn fallback_backward(
        &self,
        session_id: u64,
        i: u16,
        grad_values: Vec<f32>,
    ) -> Result<(Option<Vec<f32>>, Option<tokio::time::Instant>)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::FallbackStartBackward {
                session_id,
                i,
                grad_values,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")??;
        loop {
            let (reply, rx) = oneshot::channel();
            self.0
                .send_pipeline(PipelineCommand::FallbackBackwardQuantum {
                    session_id,
                    i,
                    reply,
                })
                .await?;
            match rx.await.context("model owner failed")?? {
                FallbackStepProgress::Pending => continue,
                FallbackStepProgress::Done(out) => return Ok(out),
            }
        }
    }

    /// Computes combined gradient summary over copied CPU fallback stages one stage per quantum (P1-14).
    pub(crate) async fn fallback_summary(&self, session_id: u64) -> Result<Summary> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::FallbackStartSummary { session_id, reply })
            .await?;
        rx.await.context("model owner failed")??;
        loop {
            let (reply, rx) = oneshot::channel();
            self.0
                .send_pipeline(PipelineCommand::FallbackSummaryQuantum { session_id, reply })
                .await?;
            match rx.await.context("model owner failed")?? {
                FallbackStepProgress::Pending => continue,
                FallbackStepProgress::Done(summary) => return Ok(summary),
            }
        }
    }

    /// Authorizes at owner execution and releases the active CPU fallback session cleanly after
    /// normal completion WITHOUT cancelling the attempt token.
    pub(crate) async fn finish_fallback(
        &self,
        session_id: u64,
        authorize: AuthorizeCommit,
    ) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::FinishFallback {
                session_id,
                authorize,
                reply,
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    /// Releases the active CPU fallback session and its private stores.
    pub(crate) async fn abort_fallback(&self, session_id: u64) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::AbortFallback {
                session_id,
                reply: Some(reply),
            })
            .await?;
        rx.await.context("model owner failed")?
    }

    /// Switches fallback admission into mixed-mode idle drain (1 token/sec) after local Full steps end.
    pub(crate) async fn enable_fallback_idle_drain(&self) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::EnableFallbackIdleDrain { reply })
            .await?;
        rx.await.context("model owner failed")?
    }
}

impl ObserverOwner {
    pub(crate) fn shared(&self) -> ModelOwner {
        self.0.clone()
    }
}

impl PartialOwner {
    pub(crate) fn shared(&self) -> ModelOwner {
        self.0.clone()
    }

    pub(crate) fn waker(&self) -> Arc<OwnerWaker> {
        self.0.waker.clone()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn begin_attempt(
        &self,
        attempt: Attempt,
        service_epoch: u64,
        batch: u16,
        context: u32,
        micros: u16,
        offered_window: u16,
        deadline: Instant,
        cancel: AttemptCancel,
    ) -> Result<(AttemptKey, u16)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::BeginAttempt {
                attempt,
                service_epoch,
                batch,
                context,
                micros,
                offered_window,
                deadline,
                cancel,
                reply,
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn reserve_slot(&self, key: AttemptKey, i: u16) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::ReserveSlot { key, i, reply })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn release_slot(&self, key: AttemptKey, i: u16) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::ReleaseSlot {
                key,
                i,
                reply: Some(reply),
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn forward_item(
        &self,
        key: AttemptKey,
        i: u16,
        input: OwnedStageInput,
    ) -> Result<Vec<f32>> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::ForwardItem {
                key,
                i,
                input,
                reply,
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn loss_item(
        &self,
        key: AttemptKey,
        i: u16,
        input: OwnedStageInput,
        targets_u32: Vec<u32>,
    ) -> Result<(f32, u64, Option<Vec<f32>>, Option<tokio::time::Instant>)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::LossItem {
                key,
                i,
                input,
                targets_u32,
                reply,
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn backward_item(
        &self,
        key: AttemptKey,
        i: u16,
        grad_values: Vec<f32>,
    ) -> Result<(Option<Vec<f32>>, Option<tokio::time::Instant>)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::BackwardItem {
                key,
                i,
                grad_values,
                reply,
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn prepare_step(&self, key: AttemptKey) -> Result<Summary> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::PrepareStep { key, reply })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn scale_step(&self, key: AttemptKey, scale: f64) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::ScaleStep { key, scale, reply })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn mark_commit_decision_started(
        &self,
        key: AttemptKey,
    ) -> Result<Option<tokio::time::Instant>> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::MarkCommitStarted { key, reply })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn commit_step(
        &self,
        key: AttemptKey,
        authorize: AuthorizeCommit,
    ) -> Result<(u64, u64, u64)> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::CommitStep {
                key,
                authorize,
                reply,
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn abort_attempt(&self, key: AttemptKey) -> Result<bool> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::AbortAttempt {
                key,
                reply: Some(reply),
            })
            .await?;
        rx.await.context("partial owner failed")?
    }

    pub(crate) async fn worker_metrics(&self) -> Result<WorkerMetrics> {
        let (reply, rx) = oneshot::channel();
        self.0
            .send_pipeline(PipelineCommand::WorkerMetrics { reply })
            .await?;
        rx.await.context("partial owner failed")?
    }
}

impl ModelOwner {
    async fn send_main(&self, cmd: Command) -> Result<()> {
        self.tx
            .send(cmd)
            .await
            .map_err(|_| anyhow::anyhow!("owner stopped"))?;
        self.waker.wake();
        Ok(())
    }

    async fn send_pipeline(&self, cmd: PipelineCommand) -> Result<()> {
        self.pipeline_tx
            .send(cmd)
            .await
            .map_err(|_| anyhow::anyhow!("owner stopped"))?;
        self.waker.wake();
        Ok(())
    }

    /// Returns a cloned watch receiver that transitions to `Some(reason)` immediately if
    /// the owner enters a fatal poisoned state (P0-8).
    pub(crate) fn health_watch(&self) -> watch::Receiver<Option<String>> {
        self.health.clone()
    }

    /// Returns `Err` immediately if the owner is already poisoned (P0-8).
    pub(crate) fn check_health(&self) -> Result<()> {
        if let Some(reason) = self.health.borrow().as_ref() {
            bail!("fatal owner poison: {reason}");
        }
        Ok(())
    }

    pub(crate) async fn start_trainer<M: ModelSpec>(
        model: M,
        config: TrainingConfig,
        index: usize,
    ) -> Result<(TrainerOwner, PreparedTrainer, std::thread::JoinHandle<()>)> {
        Self::start_trainer_with_fallback(model, config, index, None, None).await
    }

    pub(crate) async fn start_trainer_with_fallback<M: ModelSpec>(
        model: M,
        config: TrainingConfig,
        index: usize,
        plan: Option<RunPlanV1>,
        fallback_cfg: Option<(u64, WorkerLimits)>,
    ) -> Result<(TrainerOwner, PreparedTrainer, std::thread::JoinHandle<()>)> {
        let (tx, rx) = mpsc::channel::<Command>(4);
        let (pipeline_tx, pipeline_rx) = mpsc::channel::<PipelineCommand>(4);
        let (health_tx, health) = watch::channel(None);
        let (ready, wait) = oneshot::channel();
        let handle = std::thread::Builder::new()
            .name("model-owner".into())
            .spawn(move || {
                let waker = Arc::new(OwnerWaker::new(std::thread::current()));
                let (owner, prepared) = match OwnerState::load_trainer(
                    model,
                    &config,
                    index,
                    plan,
                    fallback_cfg,
                    health_tx,
                ) {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                if ready.send(Ok((prepared, waker.clone()))).is_err() {
                    return;
                }
                run_owner_loop(owner, rx, pipeline_rx, waker);
            })?;
        match wait
            .await
            .context("model owner failed during preparation")
            .and_then(|r| r)
        {
            Ok((prepared, waker)) => Ok((
                TrainerOwner(Self {
                    tx,
                    pipeline_tx,
                    waker,
                    health,
                }),
                prepared,
                handle,
            )),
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
        let (pipeline_tx, pipeline_rx) = mpsc::channel::<PipelineCommand>(4);
        let (_health_tx, health) = watch::channel(None);
        let (ready, wait) = oneshot::channel();
        let handle = std::thread::Builder::new()
            .name("observer-owner".into())
            .spawn(move || {
                let waker = Arc::new(OwnerWaker::new(std::thread::current()));
                let (owner, prepared) = match OwnerState::load_observer(model, &config) {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                if ready.send(Ok((prepared, waker.clone()))).is_err() {
                    return;
                }
                run_owner_loop(owner, rx, pipeline_rx, waker);
            })?;
        match wait
            .await
            .context("observer owner failed during preparation")
            .and_then(|r| r)
        {
            Ok((prepared, waker)) => Ok((
                ObserverOwner(Self {
                    tx,
                    pipeline_tx,
                    waker,
                    health,
                }),
                prepared,
                handle,
            )),
            Err(err) => {
                let _ = handle.join();
                Err(err)
            }
        }
    }

    pub(crate) async fn start_partial<M: ModelSpec>(
        model: M,
        config: PartialStartConfig,
        index: usize,
    ) -> Result<(PartialOwner, PreparedPartial, std::thread::JoinHandle<()>)> {
        let (tx, rx) = mpsc::channel::<Command>(4);
        let (pipeline_tx, pipeline_rx) = mpsc::channel::<PipelineCommand>(4);
        let (health_tx, health) = watch::channel(None);
        let (ready, wait) = oneshot::channel();
        let handle = std::thread::Builder::new()
            .name(format!("partial-owner-s{}", config.stage_id))
            .spawn(move || {
                let waker = Arc::new(OwnerWaker::new(std::thread::current()));
                let (owner, prepared) =
                    match OwnerState::load_partial(model, &config, index, health_tx) {
                        Ok(pair) => pair,
                        Err(e) => {
                            let _ = ready.send(Err(e));
                            return;
                        }
                    };
                if ready.send(Ok((prepared, waker.clone()))).is_err() {
                    return;
                }
                run_owner_loop(owner, rx, pipeline_rx, waker);
            })?;
        match wait
            .await
            .context("partial owner failed during preparation")
            .and_then(|r| r)
        {
            Ok((prepared, waker)) => Ok((
                PartialOwner(Self {
                    tx,
                    pipeline_tx,
                    waker,
                    health,
                }),
                prepared,
                handle,
            )),
            Err(err) => {
                let _ = handle.join();
                Err(err)
            }
        }
    }

    pub(crate) async fn set_controls(&self, controls: Vec<(StageId, StageControl)>) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::SetControls { controls, reply })
            .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn prepare(&self, stage: StageId, round: u64) -> Result<usize> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::Prepare {
            stage,
            round,
            reply,
        })
        .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn accept(
        &self,
        stage: StageId,
        offer: GroupOffer,
    ) -> Result<(AcceptedRound, Arc<Snapshot>)> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::Accept {
            stage,
            offer: Box::new(offer),
            reply,
        })
        .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn apply(
        &self,
        stage: StageId,
        output: AllReduceOutput,
        #[cfg(feature = "test-hooks")] trace: Option<PathBuf>,
    ) -> Result<usize> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::Apply {
            stage,
            output: Box::new(output),
            #[cfg(feature = "test-hooks")]
            trace,
            reply,
        })
        .await?;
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
        self.send_main(Command::Save {
            scope,
            expected_version,
            dir,
            prefix,
            reply,
        })
        .await?;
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
        self.send_main(Command::InstallFull {
            verified: Box::new(verified),
            expected_version,
            fence,
            commit_tx,
            reply,
        })
        .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn install_stage(
        &self,
        verified: VerifiedStageInstall,
        expected_version: u64,
        fence: InstallFence,
        commit_tx: CommitTx,
    ) -> Result<(u64, StageStamp, usize)> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::InstallStage {
            verified: Box::new(verified),
            expected_version,
            fence,
            commit_tx,
            reply,
        })
        .await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn freeze(&self, permit: ImagePermit) -> Result<FrozenImage> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::Freeze { permit, reply }).await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn barrier(&self) -> Result<ImageStamp> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::Barrier { reply }).await?;
        rx.await.context("model owner failed")?
    }

    pub(crate) async fn barrier_scoped(&self) -> Result<HostedStamp> {
        let (reply, rx) = oneshot::channel();
        self.send_main(Command::BarrierScoped { reply }).await?;
        rx.await.context("model owner failed")?
    }
}
