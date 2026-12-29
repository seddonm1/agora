//! Binary-only model catalog mapping CLI/config model identifiers onto concrete
//! [`ModelSpec`](agora_server::models::spec::ModelSpec) implementations.

use std::path::Path;

use agora_server::{
    core::{
        ObserverConfig, ObserverOptions, PipelineOptions, Progress, RunPlanV1, TrainOptions,
        TrainingConfig,
        server::{
            descriptor::{RunInputs, build_run_identity},
            runtime::{LocalWorker, write_run_plan_atomic},
        },
    },
    data::CorpusIndex,
    models::{
        checkpoint::CheckpointSource,
        olmicro::Olmicro,
        pipeline::PipelineSpec,
        spec::{Digest, LoadScope, ModelSpec},
    },
    net::protocol::RunId,
};
use anyhow::{Context, Result};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use tch::Device;
use tokio_util::sync::CancellationToken;

use super::{FetchOptions, fetch};

/// Supported built-in model families selectable from JSON config or CLI.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub(super) enum ModelId {
    /// Pinned OLMicro 275M Stage 1 midpoint (`stage1-step0081000`).
    #[default]
    Olmicro,
    /// Tiny 3-block deterministic language model for integration tests.
    #[cfg(feature = "test-hooks")]
    Toy,
}

impl ModelId {
    /// Default local directory for pinned model assets.
    pub(super) const fn default_model_dir(self) -> &'static str {
        match self {
            Self::Olmicro => "models/olmicro-275m-base",
            #[cfg(feature = "test-hooks")]
            Self::Toy => "models/toy-lm",
        }
    }

    /// Default output directory for checkpoints.
    pub(super) const fn default_out_dir(self) -> &'static str {
        match self {
            Self::Olmicro => "runs/olmicro",
            #[cfg(feature = "test-hooks")]
            Self::Toy => "runs/toy",
        }
    }

    /// Downloads and verifies the pinned assets for this model family (or an explicit
    /// intermediate revision for OLMicro per ADR 009).
    pub(super) async fn fetch(self, dir: &Path, opts: FetchOptions) -> Result<()> {
        match self {
            Self::Olmicro => match opts.revision.as_deref() {
                None => fetch::model(dir).await,
                Some(rev) => fetch::intermediate(dir, rev, opts.weights_sha256).await,
            },
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                anyhow::ensure!(
                    opts.revision.is_none() && opts.weights_sha256.is_none(),
                    "toy model does not support --revision or --weights-sha256"
                );
                agora_server::models::toy::ToyCausalLm::create_fixture(dir)?;
                Ok(())
            }
        }
    }

    /// Validates `cfg` against the chosen model specification.
    pub(super) fn validate(self, cfg: &TrainingConfig) -> Result<()> {
        match self {
            Self::Olmicro => cfg.validate(&Olmicro),
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) = agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)
                    .with_context(|| {
                        format!("opening toy fixture at {}", cfg.model_dir.display())
                    })?;
                cfg.validate(&toy)
            }
        }
    }

    /// Validates an [`ObserverConfig`] against the chosen model specification (default options).
    #[allow(dead_code)]
    pub(super) fn validate_observer(self, cfg: &ObserverConfig) -> Result<()> {
        self.validate_observer_with_options(cfg, &ObserverOptions::default())
    }

    /// Validates an [`ObserverConfig`] and [`ObserverOptions`] against the chosen model specification.
    pub(super) fn validate_observer_with_options(
        self,
        cfg: &ObserverConfig,
        options: &ObserverOptions,
    ) -> Result<()> {
        match self {
            Self::Olmicro => {
                cfg.validate_with_options(&Olmicro, options)?;
                Ok(())
            }
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) = agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)
                    .with_context(|| {
                        format!("opening toy fixture at {}", cfg.model_dir.display())
                    })?;
                cfg.validate_with_options(&toy, options)?;
                Ok(())
            }
        }
    }

    /// Independently computes expected `(run_id, pipeline_digest, layouts)` for the
    /// `--local` supervisor so parent verification never trusts self-reported worker identity (P0.14).
    pub(super) fn expected_identity(
        self,
        cfg: &TrainingConfig,
    ) -> Result<(RunId, Digest, Vec<[u8; 32]>)> {
        let index = CorpusIndex::inspect(&cfg.data)?;
        let inputs = RunInputs::from_training(cfg)?;
        let corpus_id = index.corpus_id();
        let initial_sha = match &cfg.weights {
            Some(path) => sha256_file(path)
                .with_context(|| format!("hashing initial weights {}", path.display()))?,
            None => match self {
                Self::Olmicro => Olmicro.metadata()?.base_weights_sha256,
                #[cfg(feature = "test-hooks")]
                Self::Toy => {
                    let (toy, _) =
                        agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)?;
                    toy.metadata()?.base_weights_sha256
                }
            },
        };
        let identity = match self {
            Self::Olmicro => build_run_identity(
                &Olmicro,
                &cfg.split,
                inputs,
                corpus_id,
                initial_sha,
                cfg.timeout,
            )?,
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) =
                    agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)?;
                build_run_identity(
                    &toy,
                    &cfg.split,
                    inputs,
                    corpus_id,
                    initial_sha,
                    cfg.timeout,
                )?
            }
        };
        Ok((
            identity.plan.run_id,
            identity.plan.pipeline_digest,
            identity.layouts,
        ))
    }

    /// Computes and atomically writes a verified [`RunPlanV1`](agora_server::core::RunPlanV1)
    /// after verifying model assets, corpus index, and full checkpoint loadability on CPU (P1.11).
    pub(super) fn write_plan(self, cfg: &TrainingConfig, out: &Path) -> Result<()> {
        self.validate(cfg)?;
        let index = CorpusIndex::inspect(&cfg.data)?;
        let inputs = RunInputs::from_training(cfg)?;
        let corpus_id = index.corpus_id();
        let source = match cfg.weights.as_deref() {
            Some(p) => CheckpointSource::Full(p),
            None => CheckpointSource::Base,
        };
        let identity = match self {
            Self::Olmicro => {
                let assets = Olmicro.verify_assets(&cfg.model_dir)?;
                let pipeline = Olmicro.pipeline(&cfg.split)?;
                let loaded =
                    Olmicro.load(&assets, &pipeline, LoadScope::Full, source, Device::Cpu)?;
                let initial_sha = loaded
                    .source
                    .full_source_sha256
                    .context("verified checkpoint missing whole-file SHA-256")?;
                drop(loaded);
                build_run_identity(
                    &Olmicro,
                    &cfg.split,
                    inputs,
                    corpus_id,
                    initial_sha,
                    cfg.timeout,
                )?
            }
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, assets) =
                    agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)?;
                let pipeline = toy.pipeline(&cfg.split)?;
                let loaded = toy.load(&assets, &pipeline, LoadScope::Full, source, Device::Cpu)?;
                let initial_sha = loaded
                    .source
                    .full_source_sha256
                    .context("verified checkpoint missing whole-file SHA-256")?;
                drop(loaded);
                build_run_identity(
                    &toy,
                    &cfg.split,
                    inputs,
                    corpus_id,
                    initial_sha,
                    cfg.timeout,
                )?
            }
        };
        write_run_plan_atomic(&identity.plan, out)?;
        println!(
            "run_plan={} run={} pipeline={} stages={}",
            out.display(),
            blake3::Hash::from_bytes(identity.plan.run_id),
            blake3::Hash::from_bytes(identity.plan.pipeline_digest),
            identity.pipeline.stage_count()
        );
        Ok(())
    }

    /// Validates `cfg` and `opts` against the chosen model specification.
    pub(super) fn validate_pipeline(
        self,
        cfg: &TrainingConfig,
        opts: &PipelineOptions,
    ) -> Result<()> {
        match self {
            Self::Olmicro => {
                cfg.validate(&Olmicro)?;
                opts.validate(cfg, &Olmicro)
            }
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) = agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)
                    .with_context(|| {
                        format!("opening toy fixture at {}", cfg.model_dir.display())
                    })?;
                cfg.validate(&toy)?;
                opts.validate(cfg, &toy)
            }
        }
    }

    /// Validates that a required contiguous fallback interval `[first, end)` fits in
    /// `opts.fallback_replica_bytes` and `opts.max_activation_bytes` (P1-5/9).
    pub(super) fn validate_fallback_interval(
        self,
        cfg: &TrainingConfig,
        opts: &PipelineOptions,
        first: u16,
        end: u16,
    ) -> Result<()> {
        match self {
            Self::Olmicro => opts.validate_fallback_interval(cfg, &Olmicro, first, end),
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) = agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)
                    .with_context(|| {
                        format!("opening toy fixture at {}", cfg.model_dir.display())
                    })?;
                opts.validate_fallback_interval(cfg, &toy, first, end)
            }
        }
    }

    /// Computes a verified [`RunPlanV1`] in memory for mixed `--local-roles` supervision.
    pub(super) fn build_plan(self, cfg: &TrainingConfig) -> Result<RunPlanV1> {
        self.validate(cfg)?;
        let index = CorpusIndex::inspect(&cfg.data)?;
        let inputs = RunInputs::from_training(cfg)?;
        let corpus_id = index.corpus_id();
        let initial_sha = match &cfg.weights {
            Some(path) => sha256_file(path)?,
            None => match self {
                Self::Olmicro => Olmicro.metadata()?.base_weights_sha256,
                #[cfg(feature = "test-hooks")]
                Self::Toy => {
                    let (toy, _) =
                        agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)?;
                    toy.metadata()?.base_weights_sha256
                }
            },
        };
        let identity = match self {
            Self::Olmicro => build_run_identity(
                &Olmicro,
                &cfg.split,
                inputs,
                corpus_id,
                initial_sha,
                cfg.timeout,
            )?,
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) =
                    agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)?;
                build_run_identity(
                    &toy,
                    &cfg.split,
                    inputs,
                    corpus_id,
                    initial_sha,
                    cfg.timeout,
                )?
            }
        };
        Ok(identity.plan)
    }

    /// Runs a direct Partial Trainer or Full-Fallback Trainer honoring cooperative shutdown.
    pub(super) async fn run_pipeline_with_stop(
        self,
        cfg: TrainingConfig,
        train: TrainOptions,
        pipeline: PipelineOptions,
        stop: CancellationToken,
        report: impl Fn(Progress),
    ) -> Result<()> {
        match self {
            Self::Olmicro => {
                cfg.run_pipeline_with_stop(Olmicro, train, pipeline, stop, report)
                    .await
            }
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) =
                    agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)?;
                cfg.run_pipeline_with_stop(toy, train, pipeline, stop, report)
                    .await
            }
        }
    }

    /// Runs an ordinary Full Trainer inside a mixed `--local-roles` group using the supervisor
    /// start barrier (bypassing standalone all-stage peer discovery wait).
    pub(super) async fn run_mixed_full_with_stop(
        self,
        cfg: TrainingConfig,
        opts: TrainOptions,
        stop: CancellationToken,
        start_gate: std::sync::Arc<tokio::sync::Notify>,
        report: impl Fn(Progress),
    ) -> Result<()> {
        match self {
            Self::Olmicro => {
                cfg.run_mixed_full_with_stop(Olmicro, opts, stop, start_gate, report)
                    .await
            }
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) =
                    agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)?;
                cfg.run_mixed_full_with_stop(toy, opts, stop, start_gate, report)
                    .await
            }
        }
    }

    /// Runs a direct trainer for this model honoring cooperative shutdown via `stop` (P0.13).
    pub(super) async fn run_with_stop(
        self,
        cfg: TrainingConfig,
        opts: TrainOptions,
        stop: CancellationToken,
        report: impl Fn(Progress),
    ) -> Result<()> {
        match self {
            Self::Olmicro => cfg.run_with_stop(Olmicro, opts, stop, report).await,
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) =
                    agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)?;
                cfg.run_with_stop(toy, opts, stop, report).await
            }
        }
    }

    /// Runs a prebound local worker for this model.
    pub(super) async fn run_local(
        self,
        cfg: TrainingConfig,
        worker: LocalWorker,
        report: impl Fn(Progress),
    ) -> Result<()> {
        match self {
            Self::Olmicro => cfg.run_local(Olmicro, worker, report).await,
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) =
                    agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)?;
                cfg.run_local(toy, worker, report).await
            }
        }
    }

    /// Runs a CPU-only Full Observer with default (ephemeral) options until `stop` is cancelled.
    #[allow(dead_code)]
    pub(super) async fn observe(
        self,
        cfg: ObserverConfig,
        stop: CancellationToken,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.observe_with_options(cfg, ObserverOptions::default(), stop, report)
            .await
    }

    /// Runs a CPU-only Full Observer with explicit [`ObserverOptions`] until `stop` is cancelled.
    pub(super) async fn observe_with_options(
        self,
        cfg: ObserverConfig,
        options: ObserverOptions,
        stop: CancellationToken,
        report: impl Fn(Progress),
    ) -> Result<()> {
        match self {
            Self::Olmicro => cfg.run_with_options(Olmicro, options, stop, report).await,
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) =
                    agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)?;
                cfg.run_with_options(toy, options, stop, report).await
            }
        }
    }
}

fn sha256_file(path: &Path) -> Result<[u8; 32]> {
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
