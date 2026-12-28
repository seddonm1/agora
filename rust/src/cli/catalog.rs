//! Binary-only model catalog mapping CLI/config model identifiers onto concrete
//! [`ModelSpec`](agora_server::models::spec::ModelSpec) implementations.

use std::path::Path;

use agora_server::{
    core::{Progress, TrainingConfig, server::runtime::LocalWorker},
    models::olmicro::Olmicro,
};
use anyhow::Result;
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use super::fetch;

/// Supported built-in model families selectable from JSON config or CLI.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub(super) enum ModelId {
    /// Pinned OLMicro 275M Stage 1 midpoint (`stage1-step0081000`).
    #[default]
    Olmicro,
}

impl ModelId {
    /// Default local directory for pinned model assets.
    pub(super) const fn default_model_dir(self) -> &'static str {
        match self {
            Self::Olmicro => "models/olmicro-275m-base",
        }
    }

    /// Default output directory for checkpoints.
    pub(super) const fn default_out_dir(self) -> &'static str {
        match self {
            Self::Olmicro => "runs/olmicro",
        }
    }

    /// Downloads and verifies the pinned assets for this model family.
    pub(super) async fn fetch(self, dir: &Path) -> Result<()> {
        match self {
            Self::Olmicro => fetch::model(dir).await,
        }
    }

    /// Validates `cfg` against the chosen model specification.
    pub(super) fn validate(self, cfg: &TrainingConfig) -> Result<()> {
        match self {
            Self::Olmicro => cfg.validate(&Olmicro),
        }
    }

    /// Runs a direct trainer for this model.
    pub(super) async fn run(self, cfg: TrainingConfig, report: impl Fn(Progress)) -> Result<()> {
        match self {
            Self::Olmicro => cfg.run(Olmicro, report).await,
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
        }
    }
}
