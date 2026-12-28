//! Stage execution trait, detached activation boundaries, and intermediate autograd.

use std::{
    num::{NonZeroU32, NonZeroU64},
    sync::Arc,
};

use anyhow::{Result, ensure};
use tch::{Device, Kind, Tensor};

use super::{
    loss,
    pipeline::{ActivationSpec, StageDescriptor},
    spec::{Digest, StageId, TokenSpec},
};

/// Input passed into [`StageModule::forward_stage`] or [`StageModule::forward_eval`].
pub enum StageInput {
    /// `[B, T]` `Int64` token IDs (valid only on stage `0`).
    Tokens(Tensor),
    /// `[B, T, H]` FP32 hidden activations (valid only on stages `k > 0`).
    Hidden(Tensor),
}

/// Whether a stage forward pass retains autograd state for backpropagation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardMode {
    /// Training mode: retain autograd graph and detached boundary input leaf.
    Train,
    /// Evaluation mode: run under `no_grad` with zero retained autograd graph.
    Eval,
}

/// Immutable per-stage execution context bound by pointer identity to each [`StageOutput`].
pub struct StageContext {
    /// Validated stage descriptor (ID, block range, activation specs, parameter list).
    pub descriptor: StageDescriptor,
    /// Total number of stages `S` in the logical pipeline.
    pub stage_count: u16,
    /// Compute device hosting this stage's FP32 masters.
    pub device: Device,
    /// Model vocabulary and sequence-length contract.
    pub tokens: TokenSpec,
    /// Canonical pipeline digest `P`.
    pub pipeline_digest: Digest,
}

/// Linear (non-cloneable) handle holding a stage's forward output and input leaf
/// until consumed by backward or evaluation.
pub struct StageOutput {
    pub(super) context: Arc<StageContext>,
    pub(super) hidden: Tensor,
    pub(super) input_leaf: Option<Tensor>,
    pub(super) mode: ForwardMode,
}

impl StageOutput {
    /// Produces a detached read-only [`StageInput::Hidden`] for the next stage
    /// without copying or leaving the compute device.
    pub fn next_input(&self) -> Result<StageInput> {
        ensure!(
            self.context.descriptor.id + 1 < self.context.stage_count,
            "final stage {} has no downstream stage",
            self.context.descriptor.id
        );
        Ok(StageInput::Hidden(self.hidden.detach()))
    }

    /// Stage ID that produced this output.
    pub fn stage_id(&self) -> StageId {
        self.context.descriptor.id
    }

    /// Shape `[B, T, H]` of the produced hidden tensor.
    pub fn shape(&self) -> Vec<i64> {
        self.hidden.size()
    }

    /// Borrows the underlying hidden tensor (for tests/verification).
    pub fn hidden_ref(&self) -> &Tensor {
        &self.hidden
    }
}

/// Configuration for memory-bounded chunked cross-entropy backward on the final stage.
#[derive(Debug, Clone, Copy)]
pub struct LossOptions {
    /// Maximum tokens materialized in a single `[C, V]` logits chunk.
    pub chunk_tokens: NonZeroU32,
    /// Explicit global token denominator for loss scaling (supports multi-microbatch steps).
    pub normalization_tokens: NonZeroU64,
}

/// Result of final-stage chunked cross-entropy backward.
pub struct LossBackward {
    /// Detached unscaled FP32 sum of cross-entropy losses over `valid_tokens`.
    pub loss_sum: Tensor,
    /// Number of tokens included in the loss sum.
    pub valid_tokens: u64,
    /// Detached gradient w.r.t. the final stage's boundary input (`None` when `S == 1`).
    pub input_grad: Option<Tensor>,
}

/// Runnable pipeline stage implemented by each concrete model architecture.
///
/// Architectures only implement [`context`](Self::context), [`forward_hidden`](Self::forward_hidden),
/// and (on the final stage) [`project_logits`](Self::project_logits); all detached
/// boundary validation, intermediate VJP backpropagation, and chunked FP32 loss
/// execution are shared across every model family.
pub trait StageModule: Sized + 'static {
    /// Immutable context for this stage instance.
    fn context(&self) -> &Arc<StageContext>;

    /// Zero-based stage identifier.
    fn stage_id(&self) -> StageId {
        self.context().descriptor.id
    }

    /// Returns `true` iff this is the first stage (`stage_id == 0`).
    fn is_first(&self) -> bool {
        self.stage_id() == 0
    }

    /// Returns `true` iff this is the final stage (`stage_id + 1 == stage_count`).
    fn is_last(&self) -> bool {
        self.stage_id() + 1 == self.context().stage_count
    }

    /// Architecture-specific hidden computation for this stage.
    fn forward_hidden(&self, input: StageInput, mode: ForwardMode) -> Result<Tensor>;

    /// Projects flattened `[C, H]` hidden states to `[C, V]` logits (final stage only).
    fn project_logits(&self, hidden: &Tensor) -> Result<Tensor>;

    /// Optional audited upper bound (in bytes) on all retained autograd storage for one
    /// `(rows, time)` forward pass.
    ///
    /// Defaults to `None`, selecting activation-checkpointed replay at the stage input
    /// so untrusted remote peers can never pin unbounded GPU graph memory (ADR 008 §7).
    fn retained_forward_bound(&self, _rows: u16, _time: u32) -> Option<u64> {
        None
    }

    /// Runs a validated training forward pass, retaining the boundary input leaf.
    fn forward_stage(&self, input: StageInput) -> Result<StageOutput> {
        forward(self, input, ForwardMode::Train)
    }

    /// Runs a validated `no_grad` evaluation forward pass.
    fn forward_eval(&self, input: StageInput) -> Result<StageOutput> {
        forward(self, input, ForwardMode::Eval)
    }

    /// Backpropagates an externally supplied `[B, T, H]` gradient through this
    /// non-final stage, accumulating parameter gradients and returning the
    /// detached upstream activation gradient (`None` for stage `0`).
    fn backward_from_grad(&self, output: StageOutput, grad: Tensor) -> Result<Option<Tensor>> {
        backward_from_grad(self, output, grad)
    }

    /// Computes chunked FP32 cross-entropy backward on the final stage, accumulating
    /// head and backbone gradients and returning the upstream boundary gradient.
    fn backward_chunked_loss(
        &self,
        output: StageOutput,
        targets: &Tensor,
        options: LossOptions,
    ) -> Result<LossBackward> {
        loss::backward(self, output, targets, options)
    }

    /// Evaluates mean FP32 cross-entropy loss in bounded chunks under `no_grad`.
    fn eval_loss(
        &self,
        output: StageOutput,
        targets: &Tensor,
        chunk_tokens: NonZeroU32,
    ) -> Result<Tensor> {
        loss::evaluate(self, output, targets, chunk_tokens)
    }
}

pub(super) fn validate_output_owner<T: StageModule>(
    stage: &T,
    output: &StageOutput,
    expected_mode: ForwardMode,
) -> Result<()> {
    ensure!(
        Arc::ptr_eq(stage.context(), &output.context),
        "StageOutput belongs to a different stage instance"
    );
    ensure!(
        output.mode == expected_mode,
        "StageOutput mode {:?} != expected {:?}",
        output.mode,
        expected_mode
    );
    Ok(())
}

/// Shared validated forward wrapper for [`StageModule::forward_stage`] and [`StageModule::forward_eval`].
pub(super) fn forward<T: StageModule>(
    stage: &T,
    input: StageInput,
    mode: ForwardMode,
) -> Result<StageOutput> {
    let ctx = stage.context();
    let (validated_input, input_leaf, expected_bt) = match (&ctx.descriptor.input, input) {
        (ActivationSpec::TokensI64, StageInput::Tokens(tokens)) => {
            ensure!(stage.is_first(), "tokens only valid on stage 0");
            let sz = tokens.size();
            ensure!(
                sz.len() == 2 && sz[0] > 0 && sz[1] > 0,
                "tokens must have shape [B, T], got {sz:?}"
            );
            ensure!(
                sz[1] <= i64::from(ctx.tokens.max_context),
                "sequence length {} exceeds max_context {}",
                sz[1],
                ctx.tokens.max_context
            );
            ensure!(
                tokens.kind() == Kind::Int64 && tokens.device() == ctx.device,
                "tokens must be Int64 on {:?}",
                ctx.device
            );
            (StageInput::Tokens(tokens), None, (sz[0], sz[1]))
        }
        (ActivationSpec::HiddenF32 { width }, StageInput::Hidden(hidden)) => {
            ensure!(!stage.is_first(), "hidden input invalid on stage 0");
            let sz = hidden.size();
            ensure!(
                sz.len() == 3 && sz[0] > 0 && sz[1] > 0 && sz[2] == i64::from(*width),
                "hidden input must have shape [B, T, {width}], got {sz:?}"
            );
            ensure!(
                sz[1] <= i64::from(ctx.tokens.max_context),
                "hidden sequence length {} exceeds max_context {}",
                sz[1],
                ctx.tokens.max_context
            );
            ensure!(
                hidden.kind() == Kind::Float && hidden.device() == ctx.device,
                "hidden input must be FP32 on {:?}",
                ctx.device
            );
            match mode {
                ForwardMode::Train => {
                    let leaf = hidden.detach().set_requires_grad(true);
                    (
                        StageInput::Hidden(leaf.shallow_clone()),
                        Some(leaf),
                        (sz[0], sz[1]),
                    )
                }
                ForwardMode::Eval => (StageInput::Hidden(hidden.detach()), None, (sz[0], sz[1])),
            }
        }
        (expected, _) => anyhow::bail!(
            "stage {} input mismatch: expected {expected:?}",
            ctx.descriptor.id
        ),
    };

    let hidden = match mode {
        ForwardMode::Train => stage.forward_hidden(validated_input, ForwardMode::Train)?,
        ForwardMode::Eval => {
            let _ng = tch::no_grad_guard();
            stage.forward_hidden(validated_input, ForwardMode::Eval)?
        }
    };

    let ActivationSpec::HiddenF32 { width } = ctx.descriptor.output else {
        anyhow::bail!("stage {} output must be HiddenF32", ctx.descriptor.id);
    };
    let out_sz = hidden.size();
    ensure!(
        out_sz == [expected_bt.0, expected_bt.1, i64::from(width)],
        "stage {} output shape {out_sz:?} != expected [{}, {}, {width}]",
        ctx.descriptor.id,
        expected_bt.0,
        expected_bt.1
    );
    ensure!(
        hidden.kind() == Kind::Float && hidden.device() == ctx.device,
        "stage {} output must be FP32 on {:?}",
        ctx.descriptor.id,
        ctx.device
    );

    Ok(StageOutput {
        context: ctx.clone(),
        hidden,
        input_leaf,
        mode,
    })
}

/// Shared validated intermediate-stage VJP backpropagation.
pub(super) fn backward_from_grad<T: StageModule>(
    stage: &T,
    output: StageOutput,
    grad: Tensor,
) -> Result<Option<Tensor>> {
    validate_output_owner(stage, &output, ForwardMode::Train)?;
    ensure!(
        !stage.is_last(),
        "backward_from_grad is for non-final stages; use backward_chunked_loss on the final stage"
    );
    let ctx = stage.context();
    ensure!(
        grad.defined(),
        "undefined upstream gradient for stage {}",
        ctx.descriptor.id
    );
    ensure!(
        grad.size() == output.hidden.size()
            && grad.kind() == Kind::Float
            && grad.device() == ctx.device,
        "invalid upstream gradient for stage {}: shape={:?} expected={:?} kind={:?} device={:?}",
        ctx.descriptor.id,
        grad.size(),
        output.hidden.size(),
        grad.kind(),
        grad.device()
    );
    let grad = grad.detach();
    (&output.hidden * &grad).sum(Kind::Float).f_backward()?;

    match output.input_leaf {
        Some(leaf) => {
            let dx = leaf.grad();
            ensure!(
                dx.defined() && dx.size() == leaf.size(),
                "missing input gradient on stage {}",
                ctx.descriptor.id
            );
            Ok(Some(dx.detach()))
        }
        None => Ok(None),
    }
}
