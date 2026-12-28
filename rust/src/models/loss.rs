//! Model-agnostic memory-bounded FP32 chunked cross-entropy loss and evaluation.

use std::num::NonZeroU32;

use anyhow::{Result, ensure};
use tch::{Kind, Reduction, Tensor};

use super::{
    pipeline::ActivationSpec,
    stage::{
        ForwardMode, LossBackward, LossOptions, StageModule, StageOutput, validate_output_owner,
    },
};

/// Default token chunk size for memory-bounded `[C, V]` logits computation.
pub const DEFAULT_LOSS_CHUNK_TOKENS: u32 = 256;

fn validate_targets<T: StageModule>(
    stage: &T,
    output: &StageOutput,
    targets: &Tensor,
) -> Result<(i64, i64, i64)> {
    ensure!(
        stage.is_last(),
        "loss computation requires the final stage, got stage {}",
        stage.stage_id()
    );
    ensure!(targets.defined(), "undefined targets tensor");
    let ctx = stage.context();
    let hidden_sz = output.hidden.size();
    let target_sz = targets.size();
    ensure!(
        target_sz.len() == 2 && target_sz[0] == hidden_sz[0] && target_sz[1] == hidden_sz[1],
        "targets shape {target_sz:?} != [B, T] [{}, {}]",
        hidden_sz[0],
        hidden_sz[1]
    );
    ensure!(
        targets.kind() == Kind::Int64 && targets.device() == ctx.device,
        "targets must be Int64 on {:?}",
        ctx.device
    );
    let ActivationSpec::HiddenF32 { width } = ctx.descriptor.output else {
        anyhow::bail!("final stage output must be HiddenF32");
    };
    let total = hidden_sz[0]
        .checked_mul(hidden_sz[1])
        .ok_or_else(|| anyhow::anyhow!("token count overflow"))?;
    ensure!(total > 0, "empty target batch");
    let vocab = i64::from(ctx.tokens.vocab_size);
    ensure!(vocab > 0, "empty model vocabulary");
    Ok((total, i64::from(width), vocab))
}

/// Runs chunked FP32 cross-entropy backward on the final stage without forcing a
/// synchronous device-to-host check on target range; returns `(LossBackward, targets_valid)`
/// so callers executing a packed device-to-host transfer can fold `targets_valid`
/// into the single status vector.
pub(crate) fn backward_deferred_target_check<T: StageModule>(
    stage: &T,
    output: StageOutput,
    targets: &Tensor,
    options: LossOptions,
) -> Result<(LossBackward, Tensor)> {
    validate_output_owner(stage, &output, ForwardMode::Train)?;
    let (total, width, vocab) = validate_targets(stage, &output, targets)?;
    let device = stage.context().device;
    let chunk_tokens = i64::from(options.chunk_tokens.get());
    let scale = 1.0 / (options.normalization_tokens.get() as f64);

    let flat_hidden = output.hidden.f_reshape([total, width])?;
    let flat_targets = targets.f_reshape([total])?;

    // Validate all labels lie in [0, vocab) on-device without a D2H sync.
    // Clamping only the kernel index prevents LibTorch asserts on invalid IDs
    // while `targets_valid` poisons `loss_sum` to NaN and reports false to the caller.
    let targets_valid = flat_targets
        .f_ge(0)?
        .f_logical_and(&flat_targets.f_lt(vocab)?)?
        .f_all()?;
    let safe_targets = flat_targets.f_clamp(0, vocab - 1)?;

    let grad_h = Tensor::f_zeros([total, width], (Kind::Float, device))?;
    let mut loss_sum = Tensor::f_zeros([], (Kind::Float, device))?;

    for start in (0..total).step_by(chunk_tokens as usize) {
        let len = (total - start).min(chunk_tokens);
        let h_chunk = flat_hidden
            .f_narrow(0, start, len)?
            .detach()
            .set_requires_grad(true);
        let t_chunk = safe_targets.f_narrow(0, start, len)?;
        let logits = stage.project_logits(&h_chunk)?.f_to_kind(Kind::Float)?;
        ensure!(
            logits.size() == [len, vocab] && logits.device() == device,
            "project_logits returned {:?} on {:?}, expected [{len}, {vocab}] on {device:?}",
            logits.size(),
            logits.device()
        );
        // `ignore_index = -1` ensures no valid token ID in [0, vocab) is ignored.
        let chunk_loss =
            logits.f_cross_entropy_loss::<Tensor>(&t_chunk, None, Reduction::Sum, -1, 0.0)?;
        loss_sum = loss_sum.f_add(&chunk_loss.detach())?;
        chunk_loss.f_mul_scalar(scale)?.f_backward()?;
        let dh = h_chunk.grad();
        ensure!(dh.defined(), "missing chunk hidden gradient");
        let _ng = tch::no_grad_guard();
        grad_h.f_narrow(0, start, len)?.f_copy_(&dh)?;
    }

    flat_hidden
        .f_mul(&grad_h)?
        .f_sum(Kind::Float)?
        .f_backward()?;

    let input_grad = match output.input_leaf {
        Some(leaf) => {
            let dx = leaf.grad();
            ensure!(
                dx.defined() && dx.size() == leaf.size(),
                "missing input gradient on final stage {}",
                stage.stage_id()
            );
            Some(dx.detach())
        }
        None => None,
    };

    let nan_scalar = Tensor::f_full([], f64::NAN, (Kind::Float, device))?;
    let guarded_loss_sum = loss_sum.f_where_self(&targets_valid, &nan_scalar)?;

    Ok((
        LossBackward {
            loss_sum: guarded_loss_sum,
            valid_tokens: u64::try_from(total)?,
            input_grad,
        },
        targets_valid,
    ))
}

/// Runs chunked FP32 cross-entropy backward on the final stage, freeing each
/// `[C, V]` logits autograd graph immediately while accumulating head gradients,
/// then backpropagating through the final stage's backbone.
pub(super) fn backward<T: StageModule>(
    stage: &T,
    output: StageOutput,
    targets: &Tensor,
    options: LossOptions,
) -> Result<LossBackward> {
    let vocab = stage.context().tokens.vocab_size;
    let (res, targets_valid) = backward_deferred_target_check(stage, output, targets, options)?;
    ensure!(
        targets_valid.f_int64_value(&[])? == 1,
        "target token ID out of range [0, {vocab})"
    );
    Ok(res)
}

/// Evaluates mean FP32 cross-entropy loss in bounded chunks under `no_grad`.
pub(super) fn evaluate<T: StageModule>(
    stage: &T,
    output: StageOutput,
    targets: &Tensor,
    chunk_tokens: NonZeroU32,
) -> Result<Tensor> {
    let _ng = tch::no_grad_guard();
    validate_output_owner(stage, &output, ForwardMode::Eval)?;
    let (total, width, vocab) = validate_targets(stage, &output, targets)?;
    let device = stage.context().device;
    let step = i64::from(chunk_tokens.get());
    let flat_hidden = output.hidden.f_reshape([total, width])?;
    let flat_targets = targets.f_reshape([total])?;
    let targets_valid = flat_targets
        .f_ge(0)?
        .f_logical_and(&flat_targets.f_lt(vocab)?)?
        .f_all()?;
    ensure!(
        targets_valid.f_int64_value(&[])? == 1,
        "target token ID out of range [0, {vocab})"
    );
    let mut sum = Tensor::f_zeros([], (Kind::Float, device))?;
    for start in (0..total).step_by(step as usize) {
        let len = (total - start).min(step);
        let h_chunk = flat_hidden.f_narrow(0, start, len)?;
        let t_chunk = flat_targets.f_narrow(0, start, len)?;
        let logits = stage.project_logits(&h_chunk)?.f_to_kind(Kind::Float)?;
        ensure!(
            logits.size() == [len, vocab] && logits.device() == device,
            "project_logits returned {:?} on {:?}, expected [{len}, {vocab}] on {device:?}",
            logits.size(),
            logits.device()
        );
        sum = sum.f_add(&logits.f_cross_entropy_loss::<Tensor>(
            &t_chunk,
            None,
            Reduction::Sum,
            -1,
            0.0,
        )?)?;
    }
    Ok(sum.f_div_scalar(total as f64)?)
}
