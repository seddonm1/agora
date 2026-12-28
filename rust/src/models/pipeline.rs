//! Device-independent pipeline metadata, split validation, and local pipeline execution.

use std::{
    collections::{BTreeSet, HashSet},
    num::NonZeroU32,
    ops::Range,
};

use anyhow::{Context, Result, ensure};
use tch::{Device, Kind, Tensor, nn};

use super::{
    spec::{Digest, LoadScope, Split, StageId, update_lp},
    stage::{LossOptions, StageInput, StageModule, StageOutput},
};

/// Contract for tensors entering or leaving a pipeline stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActivationSpec {
    /// Two-dimensional `[B, T]` `Int64` token IDs (valid only as input to stage `0`).
    TokensI64,
    /// Three-dimensional `[B, T, width]` FP32 hidden activations.
    HiddenF32 {
        /// Hidden channel dimension `H`.
        width: u32,
    },
}

/// Canonical parameter name and FP32 master shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamSpec {
    /// Canonical Hugging Face parameter name (e.g. `model.layers.5.mlp.gate_proj.weight`).
    pub name: String,
    /// Expected tensor dimensions (all strictly positive).
    pub shape: Vec<i64>,
}

impl ParamSpec {
    /// Creates a parameter specification from a canonical name and shape.
    pub fn new(name: impl Into<String>, shape: impl Into<Vec<i64>>) -> Self {
        Self {
            name: name.into(),
            shape: shape.into(),
        }
    }

    /// Checked element count of this parameter.
    pub fn numel(&self) -> Result<usize> {
        ensure!(!self.shape.is_empty(), "scalar parameter {}", self.name);
        let mut total = 1usize;
        for &d in &self.shape {
            ensure!(d > 0, "non-positive dimension {d} in {}", self.name);
            total = total
                .checked_mul(usize::try_from(d)?)
                .with_context(|| format!("parameter size overflow in {}", self.name))?;
        }
        i64::try_from(total)?;
        Ok(total)
    }
}

/// Metadata for one atomic sequential block of an architecture (zero tensor allocation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSchema {
    /// Canonical parameters owned when this block is hosted in a stage.
    ///
    /// Associate input-only parameters (e.g., embeddings) with block `0` and
    /// output-only parameters (e.g., final norm, `lm_head`) with the final block.
    pub parameters: Vec<ParamSpec>,
    /// Output hidden width produced by this block.
    pub output_width: u32,
}

/// Immutable validated description of one contiguous pipeline stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageDescriptor {
    /// Zero-based stage identifier (`0..stage_count`).
    pub id: StageId,
    /// Global half-open block index range hosted by this stage.
    pub blocks: Range<u32>,
    /// Required input contract for this stage.
    pub input: ActivationSpec,
    /// Output hidden activation contract produced by this stage.
    pub output: ActivationSpec,
    /// Canonical parameters sorted lexicographically by name.
    pub parameters: Vec<ParamSpec>,
}

impl StageDescriptor {
    /// Total FP32 elements owned by this stage.
    pub fn parameter_count(&self) -> usize {
        self.parameters
            .iter()
            .map(|p| p.numel().expect("validated param spec"))
            .sum()
    }

    /// Computes this stage's metadata-only SPARTA layout fingerprint without
    /// allocating any tensors or `VarStore`.
    pub fn layout_fingerprint(&self, partition_seed: u64) -> Result<Digest> {
        crate::tch::layout_fingerprint_for(
            self.parameters
                .iter()
                .map(|p| (p.name.as_str(), p.shape.as_slice())),
            partition_seed,
        )
    }

    /// Verifies that a freshly built `VarStore` registered the exact canonical
    /// parameter names, shapes, FP32 dtype, contiguity, trainability, leaf status,
    /// optimizer registration, and device without aliasing.
    pub fn validate_store(&self, store: &nn::VarStore, device: Device) -> Result<()> {
        let vars = store.variables();
        let trainables = store.trainable_variables();
        ensure!(
            vars.len() == self.parameters.len(),
            "stage {} registered {} parameters, expected {}",
            self.id,
            vars.len(),
            self.parameters.len()
        );
        ensure!(
            trainables.len() == self.parameters.len(),
            "stage {} registered {} trainable variables in VarStore, expected {}",
            self.id,
            trainables.len(),
            self.parameters.len()
        );
        let mut trainable_ptrs = HashSet::with_capacity(trainables.len());
        for t in &trainables {
            ensure!(
                trainable_ptrs.insert(t.data_ptr() as usize),
                "stage {} has aliased trainable parameters in VarStore",
                self.id
            );
        }
        let mut seen_named_ptrs = HashSet::with_capacity(self.parameters.len());
        for spec in &self.parameters {
            let tensor = vars.get(&spec.name).with_context(|| {
                format!(
                    "stage {} missing canonical parameter {}",
                    self.id, spec.name
                )
            })?;
            ensure!(
                tensor.size() == spec.shape,
                "stage {} parameter {} shape {:?} != expected {:?}",
                self.id,
                spec.name,
                tensor.size(),
                spec.shape
            );
            let ptr = tensor.data_ptr() as usize;
            ensure!(
                tensor.kind() == Kind::Float
                    && tensor.is_contiguous()
                    && tensor.device() == device
                    && tensor.requires_grad()
                    && tensor.is_leaf()
                    && trainable_ptrs.contains(&ptr)
                    && seen_named_ptrs.insert(ptr),
                "stage {} parameter {} must be a unique registered contiguous trainable FP32 leaf on {device:?}",
                self.id,
                spec.name
            );
        }
        Ok(())
    }
}

/// Validated, immutable, device-independent pipeline partition for one model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pipeline {
    stages: Box<[StageDescriptor]>,
    digest: Digest,
    total_parameters: usize,
}

impl Pipeline {
    /// Builds and validates a canonical [`Pipeline`] from sequential [`BlockSchema`] metadata.
    pub fn from_blocks(blocks: Vec<BlockSchema>, split: &Split) -> Result<Self> {
        ensure!(!blocks.is_empty(), "model has zero blocks");
        let n = u32::try_from(blocks.len()).context("block count exceeds u32")?;
        let ranges = resolve_split_ranges(n, split)?;
        ensure!(
            ranges.len() <= usize::from(u16::MAX),
            "stage count exceeds u16"
        );

        let mut global_names = BTreeSet::new();
        let mut stages = Vec::with_capacity(ranges.len());
        let mut total_parameters = 0usize;
        let mut prev_output: Option<ActivationSpec> = None;

        for (idx, range) in ranges.into_iter().enumerate() {
            let id = u16::try_from(idx)?;
            ensure!(
                range.start < range.end && range.end <= n,
                "invalid block range {range:?}"
            );
            let input = match &prev_output {
                None => ActivationSpec::TokensI64,
                Some(prev) => prev.clone(),
            };
            let out_width = blocks[(range.end - 1) as usize].output_width;
            ensure!(out_width > 0, "stage {id} output width must be positive");
            let output = ActivationSpec::HiddenF32 { width: out_width };

            let mut params = Vec::new();
            for b in range.clone() {
                for p in &blocks[b as usize].parameters {
                    ensure!(!p.name.is_empty(), "empty parameter name in block {b}");
                    ensure!(
                        global_names.insert(p.name.clone()),
                        "duplicate or cross-stage parameter name: {}",
                        p.name
                    );
                    let count = p.numel()?;
                    total_parameters = total_parameters
                        .checked_add(count)
                        .context("pipeline parameter count overflow")?;
                    params.push(p.clone());
                }
            }
            ensure!(!params.is_empty(), "stage {id} owns zero parameters");
            params.sort_by(|a, b| a.name.cmp(&b.name));

            prev_output = Some(output.clone());
            stages.push(StageDescriptor {
                id,
                blocks: range,
                input,
                output,
                parameters: params,
            });
        }

        let digest = compute_pipeline_digest(&stages);
        Ok(Self {
            stages: stages.into_boxed_slice(),
            digest,
            total_parameters,
        })
    }

    /// Number of pipeline stages `S >= 1`.
    pub fn stage_count(&self) -> u16 {
        self.stages.len() as u16
    }

    /// Returns the descriptor for `id`, or an error if out of range.
    pub fn stage(&self, id: StageId) -> Result<&StageDescriptor> {
        self.stages
            .get(usize::from(id))
            .with_context(|| format!("invalid stage id {id} (stage_count={})", self.stages.len()))
    }

    /// Ordered slice of all stage descriptors `0..S`.
    pub fn stages(&self) -> &[StageDescriptor] {
        &self.stages
    }

    /// Canonical BLAKE3 pipeline digest `P`.
    pub fn digest(&self) -> Digest {
        self.digest
    }

    /// Total FP32 parameters across all stages.
    pub fn parameter_count(&self) -> usize {
        self.total_parameters
    }

    /// Validates that `scope` refers to valid stage(s) in this pipeline.
    pub fn validate_scope(&self, scope: LoadScope) -> Result<()> {
        match scope {
            LoadScope::Full => Ok(()),
            LoadScope::Stage(id) => {
                let _ = self.stage(id)?;
                Ok(())
            }
        }
    }

    /// Returns the ordered stage descriptors selected by `scope`.
    pub fn scoped_stages(&self, scope: LoadScope) -> Result<&[StageDescriptor]> {
        match scope {
            LoadScope::Full => Ok(&self.stages),
            LoadScope::Stage(id) => {
                let idx = usize::from(id);
                ensure!(
                    idx < self.stages.len(),
                    "invalid stage id {id} (stage_count={})",
                    self.stages.len()
                );
                Ok(&self.stages[idx..=idx])
            }
        }
    }

    /// Computes metadata-only SPARTA layout fingerprints for every stage `0..S`.
    pub fn stage_layouts(&self, partition_seed: u64) -> Result<Vec<Digest>> {
        self.stages
            .iter()
            .map(|s| s.layout_fingerprint(partition_seed))
            .collect()
    }
}

fn resolve_split_ranges(block_count: u32, split: &Split) -> Result<Vec<Range<u32>>> {
    match split {
        Split::Balanced { stages } => {
            let s = u32::from(*stages);
            ensure!(
                s >= 1 && s <= block_count,
                "balanced stages {s} must be in 1..={block_count}"
            );
            let base = block_count / s;
            let rem = block_count % s;
            let mut ranges = Vec::with_capacity(s as usize);
            for k in 0..s {
                let start = k * base + k.min(rem);
                let len = base + u32::from(k < rem);
                ranges.push(start..start + len);
            }
            Ok(ranges)
        }
        Split::Cuts(cuts) => {
            let mut ranges = Vec::with_capacity(cuts.len() + 1);
            let mut start = 0u32;
            for &cut in cuts {
                ensure!(
                    cut > start && cut < block_count,
                    "pipeline cuts {cuts:?} must be strictly increasing within 1..{block_count}"
                );
                ranges.push(start..cut);
                start = cut;
            }
            ranges.push(start..block_count);
            Ok(ranges)
        }
    }
}

fn encode_activation(h: &mut blake3::Hasher, spec: &ActivationSpec) {
    match spec {
        ActivationSpec::TokensI64 => {
            h.update(&[0u8]);
        }
        ActivationSpec::HiddenF32 { width } => {
            h.update(&[1u8]);
            h.update(&width.to_le_bytes());
        }
    }
}

fn compute_pipeline_digest(stages: &[StageDescriptor]) -> Digest {
    let mut h = blake3::Hasher::new();
    h.update(b"agora-pipeline-v1");
    h.update(&(stages.len() as u16).to_le_bytes());
    for stage in stages {
        h.update(&stage.id.to_le_bytes());
        h.update(&stage.blocks.start.to_le_bytes());
        h.update(&stage.blocks.end.to_le_bytes());
        encode_activation(&mut h, &stage.input);
        encode_activation(&mut h, &stage.output);
        h.update(
            &u32::try_from(stage.parameters.len())
                .expect("param count")
                .to_le_bytes(),
        );
        for p in &stage.parameters {
            update_lp(&mut h, p.name.as_bytes());
            h.update(&[1u8]); // FP32 master tag
            h.update(&u32::try_from(p.shape.len()).expect("rank").to_le_bytes());
            for &dim in &p.shape {
                h.update(&(dim as u64).to_le_bytes());
            }
        }
    }
    *h.finalize().as_bytes()
}

/// Architecture-specific metadata provider for pipeline partitioning.
pub trait PipelineSpec {
    /// Returns the sequential block metadata of the model without allocating tensors.
    fn block_schema(&self) -> Result<Vec<BlockSchema>>;

    /// Builds a validated canonical [`Pipeline`] for `split`.
    fn pipeline(&self, split: &Split) -> Result<Pipeline> {
        Pipeline::from_blocks(self.block_schema()?, split)
    }
}

/// Prevalidates that `stages` forms one complete, ordered, mutually compatible
/// pipeline sharing a single `pipeline_digest`, `stage_count`, `device`,
/// `TokenSpec`, and matching adjacent activation contracts.
pub(crate) fn validate_pipeline_stages<T: StageModule>(stages: &[&T]) -> Result<()> {
    ensure!(!stages.is_empty(), "empty pipeline");
    let first = stages[0].context();
    let expected_count = usize::from(first.stage_count);
    ensure!(
        stages.len() == expected_count,
        "incomplete pipeline: got {} of {expected_count} stages",
        stages.len()
    );
    for (idx, stage) in stages.iter().enumerate() {
        let ctx = stage.context();
        ensure!(
            ctx.pipeline_digest == first.pipeline_digest,
            "stage {idx} pipeline_digest mismatch against stage 0"
        );
        ensure!(
            ctx.stage_count == first.stage_count,
            "stage {idx} stage_count {} != {}",
            ctx.stage_count,
            first.stage_count
        );
        ensure!(
            usize::from(ctx.descriptor.id) == idx,
            "out-of-order stage {} at position {idx}",
            ctx.descriptor.id
        );
        ensure!(
            ctx.device == first.device,
            "stage {idx} device {:?} != stage 0 device {:?}",
            ctx.device,
            first.device
        );
        ensure!(
            ctx.tokens == first.tokens,
            "stage {idx} token specification differs from stage 0"
        );
        if idx == 0 {
            ensure!(
                matches!(ctx.descriptor.input, ActivationSpec::TokensI64),
                "stage 0 must accept TokensI64"
            );
        } else {
            let prev_out = &stages[idx - 1].context().descriptor.output;
            ensure!(
                &ctx.descriptor.input == prev_out,
                "stage {idx} input contract {:?} != stage {} output {:?}",
                ctx.descriptor.input,
                idx - 1,
                prev_out
            );
        }
        ensure!(
            matches!(ctx.descriptor.output, ActivationSpec::HiddenF32 { .. }),
            "stage {idx} output must be HiddenF32"
        );
    }
    Ok(())
}

/// Runs a complete local forward + backward pass across all stages `0..S`
/// using detached inter-stage activation boundaries, returning `(mean_loss, targets_valid)`
/// without forcing a device-to-host sync on `targets_valid`.
pub(crate) fn backward_pipeline_with_target_flag<T: StageModule>(
    stages: &[&T],
    tokens: &Tensor,
    targets: &Tensor,
    options: LossOptions,
) -> Result<(Tensor, Tensor)> {
    validate_pipeline_stages(stages)?;
    let mut outputs: Vec<StageOutput> = Vec::with_capacity(stages.len());
    let mut input = StageInput::Tokens(tokens.shallow_clone());
    for (idx, stage) in stages.iter().enumerate() {
        let out = stage.forward_stage(input)?;
        if idx + 1 < stages.len() {
            input = out.next_input()?;
        } else {
            input = StageInput::Tokens(Tensor::new());
        }
        outputs.push(out);
    }

    let last_out = outputs.pop().unwrap();
    let last_stage = stages[stages.len() - 1];
    let (loss, targets_valid) = crate::models::loss::backward_deferred_target_check(
        last_stage, last_out, targets, options,
    )?;
    let mut upstream = loss.input_grad;

    for (stage, out) in stages[..stages.len() - 1].iter().zip(outputs).rev() {
        let grad = upstream.context("missing upstream activation gradient")?;
        upstream = stage.backward_from_grad(out, grad)?;
    }
    ensure!(upstream.is_none(), "unexpected gradient past stage 0");
    let mean_loss = loss
        .loss_sum
        .f_div_scalar(options.normalization_tokens.get() as f64)?;
    Ok((mean_loss, targets_valid))
}

/// Runs a complete local forward + backward pass across all stages `0..S`
/// using detached inter-stage activation boundaries, returning the detached mean loss.
pub fn backward_pipeline<T: StageModule>(
    stages: &[&T],
    tokens: &Tensor,
    targets: &Tensor,
    options: LossOptions,
) -> Result<Tensor> {
    let (mean_loss, targets_valid) =
        backward_pipeline_with_target_flag(stages, tokens, targets, options)?;
    ensure!(
        targets_valid.f_int64_value(&[])? == 1,
        "target token ID out of range [0, {})",
        stages[0].context().tokens.vocab_size
    );
    Ok(mean_loss)
}

/// Runs a `no_grad` evaluation pass across all stages `0..S`, releasing intermediate
/// activations immediately as each stage finishes.
pub fn evaluate_pipeline<T: StageModule>(
    stages: &[&T],
    tokens: &Tensor,
    targets: &Tensor,
    chunk_tokens: NonZeroU32,
) -> Result<Tensor> {
    let _ng = tch::no_grad_guard();
    validate_pipeline_stages(stages)?;
    let mut input = StageInput::Tokens(tokens.shallow_clone());
    let mut final_out = None;
    for (idx, stage) in stages.iter().enumerate() {
        let out = stage.forward_eval(input)?;
        if idx + 1 < stages.len() {
            input = out.next_input()?;
        } else {
            final_out = Some(out);
            break;
        }
    }
    let last_stage = stages[stages.len() - 1];
    last_stage.eval_loss(final_out.unwrap(), targets, chunk_tokens)
}
