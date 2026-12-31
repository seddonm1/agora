//! Binary-only model catalog mapping CLI/config model identifiers onto concrete
//! [`ModelSpec`](agora_server::models::spec::ModelSpec) implementations.

use std::path::Path;

use agora_server::{
    core::{
        ObserverConfig, ObserverOptions, ObserverSafetyOptions, PipelineOptions, Progress, RunPlan,
        TrainOptions, TrainingConfig, TrainingSafetyOptions,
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
        self.validate_observer_with_safety(
            cfg,
            &ObserverOptions::default(),
            &ObserverSafetyOptions::default(),
        )
    }

    /// Returns the stage count resolved from `cfg.split` without opening the corpus.
    pub(super) fn stage_count(self, cfg: &TrainingConfig) -> Result<u16> {
        match self {
            Self::Olmicro => Ok(Olmicro.pipeline(&cfg.split)?.stage_count()),
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) = agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)
                    .with_context(|| {
                        format!("opening toy fixture at {}", cfg.model_dir.display())
                    })?;
                Ok(toy.pipeline(&cfg.split)?.stage_count())
            }
        }
    }

    /// Validates an [`ObserverConfig`] and [`ObserverOptions`] against the chosen model specification.
    pub(super) fn validate_observer_with_safety(
        self,
        cfg: &ObserverConfig,
        options: &ObserverOptions,
        safety: &ObserverSafetyOptions,
    ) -> Result<()> {
        match self {
            Self::Olmicro => {
                cfg.validate_with_safety(&Olmicro, options, safety)?;
                Ok(())
            }
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) = agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)
                    .with_context(|| {
                        format!("opening toy fixture at {}", cfg.model_dir.display())
                    })?;
                cfg.validate_with_safety(&toy, options, safety)?;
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
                &cfg.run_setup(None)?,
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
                    &cfg.run_setup(None)?,
                )?
            }
        };
        Ok((
            identity.plan.run_id,
            identity.plan.pipeline_digest,
            identity.layouts,
        ))
    }

    /// Computes and atomically writes a verified [`RunPlan`](agora_server::core::RunPlan)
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
        let setup = cfg.run_setup(None)?;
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
                build_run_identity(&Olmicro, &cfg.split, inputs, corpus_id, initial_sha, &setup)?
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
                build_run_identity(&toy, &cfg.split, inputs, corpus_id, initial_sha, &setup)?
            }
        };
        setup.provision(&identity.plan, out)?;
        write_creator_key(&setup, out)?;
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

    /// Computes a verified [`RunPlan`] in memory for mixed `--local-roles` supervision.
    pub(super) fn build_plan(self, cfg: &TrainingConfig) -> Result<RunPlan> {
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
                &cfg.run_setup(None)?,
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
                    &cfg.run_setup(None)?,
                )?
            }
        };
        Ok(identity.plan)
    }

    /// Runs a direct Partial Trainer or Full-Fallback Trainer with companion safety options.
    pub(super) async fn run_pipeline_with_safety(
        self,
        cfg: TrainingConfig,
        train: TrainOptions,
        pipeline: PipelineOptions,
        safety: TrainingSafetyOptions,
        stop: CancellationToken,
        report: impl Fn(Progress),
    ) -> Result<()> {
        match self {
            Self::Olmicro => {
                cfg.run_pipeline_with_safety(Olmicro, train, pipeline, safety, stop, report)
                    .await
            }
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) =
                    agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)?;
                cfg.run_pipeline_with_safety(toy, train, pipeline, safety, stop, report)
                    .await
            }
        }
    }

    /// Runs an ordinary Full Trainer inside a mixed `--local-roles` group with companion safety options.
    pub(super) async fn run_mixed_full_with_safety(
        self,
        cfg: TrainingConfig,
        opts: TrainOptions,
        safety: TrainingSafetyOptions,
        stop: CancellationToken,
        start_gate: std::sync::Arc<tokio::sync::Notify>,
        report: impl Fn(Progress),
    ) -> Result<()> {
        match self {
            Self::Olmicro => {
                cfg.run_mixed_full_with_safety(Olmicro, opts, safety, stop, start_gate, report)
                    .await
            }
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) =
                    agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)?;
                cfg.run_mixed_full_with_safety(toy, opts, safety, stop, start_gate, report)
                    .await
            }
        }
    }

    /// Runs a direct trainer for this model with companion safety options (P0.13, ADR 011).
    pub(super) async fn run_with_safety(
        self,
        cfg: TrainingConfig,
        opts: TrainOptions,
        safety: TrainingSafetyOptions,
        stop: CancellationToken,
        report: impl Fn(Progress),
    ) -> Result<()> {
        match self {
            Self::Olmicro => {
                cfg.run_with_safety(Olmicro, opts, safety, stop, report)
                    .await
            }
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) =
                    agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)?;
                cfg.run_with_safety(toy, opts, safety, stop, report).await
            }
        }
    }

    /// Runs a prebound local worker for this model with companion safety options.
    pub(super) async fn run_local_with_safety(
        self,
        cfg: TrainingConfig,
        worker: LocalWorker,
        safety: TrainingSafetyOptions,
        report: impl Fn(Progress),
    ) -> Result<()> {
        match self {
            Self::Olmicro => {
                cfg.run_local_with_safety(Olmicro, worker, safety, report)
                    .await
            }
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) =
                    agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)?;
                cfg.run_local_with_safety(toy, worker, safety, report).await
            }
        }
    }

    /// Runs a CPU-only Full Observer with default (ephemeral) options until `stop` is cancelled.
    pub(super) async fn observe(
        self,
        cfg: ObserverConfig,
        stop: CancellationToken,
        report: impl Fn(Progress),
    ) -> Result<()> {
        self.observe_with_safety(
            cfg,
            ObserverOptions::default(),
            ObserverSafetyOptions::default(),
            stop,
            report,
        )
        .await
    }

    /// Runs a CPU-only Full Observer with explicit [`ObserverOptions`] and [`ObserverSafetyOptions`].
    pub(super) async fn observe_with_safety(
        self,
        cfg: ObserverConfig,
        options: ObserverOptions,
        safety: ObserverSafetyOptions,
        stop: CancellationToken,
        report: impl Fn(Progress),
    ) -> Result<()> {
        match self {
            Self::Olmicro => {
                cfg.run_with_safety(Olmicro, options, safety, stop, report)
                    .await
            }
            #[cfg(feature = "test-hooks")]
            Self::Toy => {
                let (toy, _) =
                    agora_server::models::toy::ToyCausalLm::open_fixture(&cfg.model_dir)?;
                cfg.run_with_safety(toy, options, safety, stop, report)
                    .await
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

/// Store creator material separately from the distributable public plan.
pub(super) fn write_creator_key(setup: &agora_server::core::RunSetup, out: &Path) -> Result<()> {
    use std::io::Write;
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut key = tempfile::NamedTempFile::new_in(parent)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        key.as_file()
            .set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    key.write_all(&setup.invite_key)?;
    key.as_file().sync_all()?;
    key.persist_noclobber(out.with_added_extension("invite-key"))?;
    std::fs::File::open(parent)?.sync_all()?;
    Ok(())
}
