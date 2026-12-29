//! Model-agnostic metadata, verified assets, and [`ModelSpec`] trait.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use tch::{Device, nn};
use tokenizers::Tokenizer;

use super::{
    checkpoint::{self, CheckpointSource, LoadedModel, StageStoreRef},
    pipeline::{Pipeline, PipelineSpec},
    stage::{StageContext, StageModule},
};

/// 32-byte cryptographic digest (SHA-256 or BLAKE3).
pub type Digest = [u8; 32];

/// Zero-based pipeline stage identifier (`0..stage_count`).
pub type StageId = u16;

/// Per-stage applied round and local parameter version watermark.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StageStamp {
    /// Pipeline stage identifier (`0..stage_count`).
    pub stage_id: StageId,
    /// Highest applied SPARTA round selector for this stage.
    pub stage_round: u64,
    /// Local parameter version for this stage (`>= 1`).
    pub param_version: u64,
}

/// Complete multi-stage version stamp captured at one owner safe point.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ImageStamp {
    /// Owner-wide monotonic version (`>= 1`).
    pub owner_version: u64,
    /// Ordered per-stage stamps (`0..stage_count`).
    pub stages: Vec<StageStamp>,
}

impl ImageStamp {
    /// Validates stage ordering, non-empty stage list, and checked version bounds.
    pub fn validate(&self, stage_count: u16) -> Result<()> {
        ensure!(stage_count > 0, "empty stage count");
        ensure!(
            self.stages.len() == usize::from(stage_count),
            "stamp stage count {} != expected {stage_count}",
            self.stages.len()
        );
        ensure!(
            self.owner_version >= 1 && self.owner_version < u64::MAX,
            "invalid owner_version {}",
            self.owner_version
        );
        for (idx, s) in self.stages.iter().enumerate() {
            ensure!(
                usize::from(s.stage_id) == idx,
                "stamp stage_id {} != index {idx}",
                s.stage_id
            );
            ensure!(
                s.param_version >= 1 && s.param_version <= self.owner_version,
                "invalid stage {} param_version {} for owner_version {}",
                s.stage_id,
                s.param_version,
                self.owner_version
            );
            ensure!(
                s.stage_round < u64::MAX,
                "stage {} round at terminal u64::MAX",
                s.stage_id
            );
        }
        Ok(())
    }

    /// Canonical BLAKE3 stamp digest `BLAKE3("agora-stamps-v1" || postcard(self))`.
    pub fn digest(&self) -> Result<Digest> {
        let body = postcard::to_allocvec(self)?;
        let mut h = blake3::Hasher::new();
        h.update(b"agora-stamps-v1");
        h.update(&body);
        Ok(*h.finalize().as_bytes())
    }

    /// Minimum applied stage round across all stages.
    pub fn min_round(&self) -> u64 {
        self.stages.iter().map(|s| s.stage_round).min().unwrap_or(0)
    }

    /// Maximum applied stage round across all stages.
    pub fn max_round(&self) -> u64 {
        self.stages.iter().map(|s| s.stage_round).max().unwrap_or(0)
    }
}

/// Which subset of pipeline stages to load, save, or validate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LoadScope {
    /// All stages `0..stage_count` of the logical model.
    Full,
    /// Exactly one pipeline stage `id`.
    Stage(StageId),
}

/// How a model's sequential blocks are partitioned across pipeline stages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Split {
    /// Evenly distribute blocks across `stages` contiguous stages (`>= 1`).
    Balanced {
        /// Number of pipeline stages.
        stages: u16,
    },
    /// Explicit strictly increasing interior block endpoints (exclusive) between stages.
    ///
    /// For example, `[3, 7]` on a 10-block model produces stages `0..3`, `3..7`, `7..10`.
    Cuts(Vec<u32>),
}

impl Default for Split {
    fn default() -> Self {
        Self::Balanced { stages: 1 }
    }
}

/// Model-specific tokenization and sequence bounds consumed by the data loader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenSpec {
    /// End-of-document token ID appended once per usable document.
    pub eos_id: u32,
    /// Canonical string representation of the EOS token in the tokenizer vocabulary.
    pub eos_token: &'static str,
    /// Total model vocabulary size (all emitted token IDs must satisfy `id < vocab_size`).
    pub vocab_size: u32,
    /// Maximum supported sequence length in tokens.
    pub max_context: u32,
}

impl TokenSpec {
    /// Validates basic invariants (`vocab_size > 0`, `eos_id < vocab_size`, `max_context > 0`).
    pub fn validate(&self) -> Result<()> {
        ensure!(self.vocab_size > 0, "empty vocabulary");
        ensure!(
            self.eos_id < self.vocab_size,
            "eos_id {} >= vocab_size {}",
            self.eos_id,
            self.vocab_size
        );
        ensure!(self.max_context > 0, "max_context must be positive");
        ensure!(!self.eos_token.is_empty(), "empty eos_token");
        Ok(())
    }
}

/// Immutable architectural and asset identity for one concrete model revision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelMetadata {
    /// Short model family identifier (e.g., `"causal-lm"`).
    pub family: &'static str,
    /// Pinned checkpoint revision string.
    pub revision: &'static str,
    /// Version of the mathematical model semantics (increment on any math change).
    pub math_abi: u32,
    /// Tokenization and context contract.
    pub tokens: TokenSpec,
    /// Pinned SHA-256 of the model configuration asset.
    pub config_sha256: Digest,
    /// Pinned SHA-256 of the tokenizer asset.
    pub tokenizer_sha256: Digest,
    /// Pinned SHA-256 of the base model weights asset.
    pub base_weights_sha256: Digest,
}

impl ModelMetadata {
    /// Canonical BLAKE3 model digest `D` bound into `RunDescriptorV3` and stage checkpoints.
    pub fn digest(&self) -> Digest {
        let mut h = blake3::Hasher::new();
        h.update(b"agora-model-v1");
        update_lp(&mut h, self.family.as_bytes());
        update_lp(&mut h, self.revision.as_bytes());
        h.update(&self.math_abi.to_le_bytes());
        h.update(&self.config_sha256);
        h.update(&self.tokenizer_sha256);
        update_lp(&mut h, self.tokens.eos_token.as_bytes());
        h.update(&self.tokens.eos_id.to_le_bytes());
        h.update(&self.tokens.vocab_size.to_le_bytes());
        h.update(&self.tokens.max_context.to_le_bytes());
        *h.finalize().as_bytes()
    }
}

pub(crate) fn update_lp(h: &mut blake3::Hasher, bytes: &[u8]) {
    let len = u32::try_from(bytes.len()).expect("canonical field exceeds u32");
    h.update(&len.to_le_bytes());
    h.update(bytes);
}

/// Verified tokenizer paired with its model's [`TokenSpec`].
pub struct VerifiedTokenizer {
    tokenizer: Tokenizer,
    tokens: TokenSpec,
}

impl VerifiedTokenizer {
    /// Constructs a verified tokenizer after checking `tokens` and verifying the EOS token ID.
    pub(crate) fn new(tokenizer: Tokenizer, tokens: TokenSpec) -> Result<Self> {
        tokens.validate()?;
        ensure!(
            tokenizer.token_to_id(tokens.eos_token) == Some(tokens.eos_id),
            "tokenizer EOS mismatch for {:?}",
            tokens.eos_token
        );
        Ok(Self { tokenizer, tokens })
    }

    /// Underlying verified Hugging Face tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Validated token specification.
    pub fn tokens(&self) -> &TokenSpec {
        &self.tokens
    }
}

/// Privately constructed proof that a model directory's config and tokenizer
/// passed verification before corpus construction or model loading.
pub struct VerifiedAssets {
    metadata: ModelMetadata,
    directory: PathBuf,
    tokenizer: Arc<VerifiedTokenizer>,
}

impl VerifiedAssets {
    /// Verifies `config_bytes` and `tokenizer_bytes` against the pinned SHA-256
    /// digests in `metadata`, constructs the verified tokenizer, and returns a
    /// [`VerifiedAssets`] proof.
    pub fn verify_from_bytes(
        metadata: ModelMetadata,
        directory: PathBuf,
        config_bytes: &[u8],
        tokenizer_bytes: &[u8],
    ) -> Result<Self> {
        metadata.tokens.validate()?;
        let config_digest: Digest = Sha256::digest(config_bytes).into();
        ensure!(
            config_digest == metadata.config_sha256,
            "config.json SHA-256 mismatch for model family {}",
            metadata.family
        );
        let tok_digest: Digest = Sha256::digest(tokenizer_bytes).into();
        ensure!(
            tok_digest == metadata.tokenizer_sha256,
            "tokenizer.json SHA-256 mismatch for model family {}",
            metadata.family
        );
        let tokenizer = tokenizers::from_bytes(tokenizer_bytes)
            .map_err(anyhow::Error::from_boxed)
            .context("constructing tokenizer")?;
        let verified = Arc::new(VerifiedTokenizer::new(tokenizer, metadata.tokens.clone())?);
        Ok(Self {
            metadata,
            directory,
            tokenizer: verified,
        })
    }

    /// Internal constructor when the caller already verified digests via an
    /// architecture-specific asset verifier.
    pub(crate) fn new(
        metadata: ModelMetadata,
        directory: PathBuf,
        tokenizer: Arc<VerifiedTokenizer>,
    ) -> Result<Self> {
        metadata.tokens.validate()?;
        ensure!(
            *tokenizer.tokens() == metadata.tokens,
            "verified tokenizer spec differs from model metadata"
        );
        Ok(Self {
            metadata,
            directory,
            tokenizer,
        })
    }

    /// Verified model metadata.
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Directory containing verified config, tokenizer, and base weights.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Path to the base safetensors weight file inside `directory`.
    pub fn base_weights_path(&self) -> PathBuf {
        self.directory.join("model.safetensors")
    }

    /// Verified tokenizer handle shared with the streaming data loader.
    pub fn tokenizer(&self) -> Arc<VerifiedTokenizer> {
        self.tokenizer.clone()
    }
}

/// Named logical parameter subset within a [`StageDescriptor`](super::pipeline::StageDescriptor)
/// used for model-agnostic component norm checks and slow-drift telemetry (ADR 011 §6.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentGroup {
    /// Unique ASCII component name (`1..=96` bytes, e.g. `embeddings`, `block.0.deltanet`, `lm_head`).
    pub name: String,
    /// Indices into canonical sorted `StageDescriptor::parameters`.
    pub parameter_indices: Vec<usize>,
}

/// Validates that `groups` forms a complete, disjoint partition of `descriptor.parameters`
/// meeting ADR 011 §6.1 bounds (at least 1 group, at most 1,024 groups, unique ASCII names <= 96B).
pub fn validate_component_groups(
    descriptor: &super::pipeline::StageDescriptor,
    groups: &[ComponentGroup],
) -> Result<()> {
    let n = descriptor.parameters.len();
    ensure!(
        !groups.is_empty() && groups.len() <= 1_024,
        "component_groups count {} must be in 1..=1024",
        groups.len()
    );
    let mut names = std::collections::HashSet::with_capacity(groups.len());
    let mut covered = vec![false; n];
    for g in groups {
        ensure!(
            !g.name.is_empty() && g.name.len() <= 96 && g.name.is_ascii(),
            "invalid component group name {:?}",
            g.name
        );
        ensure!(
            names.insert(g.name.as_str()),
            "duplicate component group name {:?}",
            g.name
        );
        ensure!(
            !g.parameter_indices.is_empty(),
            "component group {:?} must cover at least one parameter",
            g.name
        );
        for &idx in &g.parameter_indices {
            ensure!(
                idx < n,
                "component group {:?} parameter index {idx} out of bounds 0..{n}",
                g.name
            );
            ensure!(
                !covered[idx],
                "parameter index {idx} ({}) assigned to multiple component groups",
                descriptor.parameters[idx].name
            );
            covered[idx] = true;
        }
    }
    for (idx, &ok) in covered.iter().enumerate() {
        ensure!(
            ok,
            "canonical parameter {idx} ({}) not covered by any component group",
            descriptor.parameters[idx].name
        );
    }
    Ok(())
}

/// Compile-time pluggable specification for a trainable causal language model family.
///
/// Implementing [`ModelSpec`] + [`PipelineSpec`] + [`StageModule`] allows any
/// architecture to run through the exact same `ModelOwner`, optimizer, SPARTA
/// averager, streaming checkpoint boundary, and data loader without modifying
/// core or networking code.
pub trait ModelSpec: PipelineSpec + Send + Sync + Sized + 'static {
    /// Concrete stage implementation constructed for each hosted stage.
    type Stage: StageModule;

    /// Returns static architectural and asset metadata for this model revision.
    fn metadata(&self) -> Result<ModelMetadata>;

    /// Verifies model configuration and tokenizer bytes on disk before loading weights.
    fn verify_assets(&self, dir: &Path) -> Result<VerifiedAssets>;

    /// Runs a lightweight, model-specific throwaway forward/backward capability probe on `device`.
    fn probe_device(&self, device: Device) -> Result<()>;

    /// Registers one stage's canonical parameters on `root` and returns the runnable stage.
    fn build_stage(&self, root: &nn::Path<'_>, context: Arc<StageContext>) -> Result<Self::Stage>;

    /// Returns a complete, disjoint logical grouping of `descriptor.parameters` for
    /// component-level parameter norm checks and slow-drift telemetry (ADR 011 §6.1).
    fn component_groups(
        &self,
        descriptor: &super::pipeline::StageDescriptor,
    ) -> Result<Vec<ComponentGroup>> {
        Ok(vec![ComponentGroup {
            name: "stage".to_owned(),
            parameter_indices: (0..descriptor.parameters.len()).collect(),
        }])
    }

    /// Loads `scope` (`Full` or `Stage(k)`) with bounded memory from `source`.
    fn load(
        &self,
        assets: &VerifiedAssets,
        pipeline: &Pipeline,
        scope: LoadScope,
        source: CheckpointSource<'_>,
        device: Device,
    ) -> Result<LoadedModel<Self::Stage>> {
        checkpoint::load(self, assets, pipeline, scope, source, device)
    }

    /// Atomically saves `scope` (`Full` or `Stage(k)`) as canonical FP32 safetensors.
    fn save_atomic(
        &self,
        pipeline: &Pipeline,
        scope: LoadScope,
        stores: &[StageStoreRef<'_>],
        dir: &Path,
        prefix: &str,
    ) -> Result<PathBuf> {
        checkpoint::save_atomic(self, pipeline, scope, stores, dir, prefix)
    }

    /// Optional Phase 1 `RunDescriptorV2` legacy training tag for backward compatibility.
    ///
    /// Returns `None` for multi-stage plans and newly added model families, which
    /// use `RunDescriptorV3`.
    fn legacy_v2_tag(&self, _pipeline: &Pipeline) -> Option<&'static [u8]> {
        None
    }

    /// Helper for loading a verified tokenizer JSON file directly from disk.
    fn load_verified_tokenizer(
        &self,
        bytes: &[u8],
        tokens: TokenSpec,
    ) -> Result<Arc<VerifiedTokenizer>> {
        let tokenizer = tokenizers::from_bytes(bytes)
            .map_err(anyhow::Error::from_boxed)
            .context("constructing tokenizer")?;
        Ok(Arc::new(VerifiedTokenizer::new(tokenizer, tokens)?))
    }
}
