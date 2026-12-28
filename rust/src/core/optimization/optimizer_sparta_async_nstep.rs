//! Finite, scaled global-norm checks before committing AdamW across one or more
//! pipeline stage optimizers with a single packed device-to-host transfer.

use std::{
    collections::HashSet,
    num::{NonZeroU32, NonZeroU64},
};

use anyhow::{Context, Result, ensure};
use tch::{Device, Kind, Tensor, nn};

use crate::{
    models::{
        loss::DEFAULT_LOSS_CHUNK_TOKENS,
        pipeline::{backward_pipeline_with_target_flag, validate_pipeline_stages},
        spec::StageId,
        stage::{LossOptions, StageModule},
    },
    net::protocol::pipeline::Summary,
};

#[cfg(feature = "test-hooks")]
thread_local! {
    static STATUS_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Number of packed step reports read on this owner thread.
#[cfg(feature = "test-hooks")]
pub fn status_reads() -> usize {
    STATUS_READS.get()
}

/// Runs one checked, globally unit-norm-clipped optimizer step across all hosted
/// stages (`modules` and `optimizers` in matching ascending stage order).
pub fn optimize_pipeline<T: StageModule>(
    modules: &[&T],
    optimizers: &mut [&mut nn::Optimizer],
    input: &Tensor,
    targets: &Tensor,
    step: usize,
) -> Result<f64> {
    validate_pipeline_stages(modules)?;
    ensure!(
        modules.len() == optimizers.len(),
        "optimizer count {} != stage count {}",
        optimizers.len(),
        modules.len()
    );
    let expected_device = modules[0].context().device;
    let mut seen_ptrs = HashSet::new();
    for (idx, (stage, opt)) in modules.iter().zip(optimizers.iter()).enumerate() {
        let vars = opt.trainable_variables();
        let expected_params = stage.context().descriptor.parameters.len();
        ensure!(
            vars.len() == expected_params,
            "stage {idx} optimizer registered {} trainable variables, expected {expected_params}",
            vars.len()
        );
        for v in &vars {
            ensure!(
                v.device() == expected_device,
                "stage {idx} optimizer variable device {:?} != expected {expected_device:?}",
                v.device()
            );
            ensure!(
                seen_ptrs.insert(v.data_ptr() as usize),
                "duplicate or aliased optimizer parameter registration at stage {idx}"
            );
        }
    }
    ensure!(targets.defined(), "undefined targets tensor");
    let sz = targets.size();
    ensure!(
        sz.len() == 2 && sz[0] > 0 && sz[1] > 0,
        "invalid targets shape"
    );
    let norm_tokens =
        NonZeroU64::new(u64::try_from(sz[0] * sz[1])?).context("zero normalization tokens")?;
    let options = LossOptions {
        chunk_tokens: NonZeroU32::new(DEFAULT_LOSS_CHUNK_TOKENS).unwrap(),
        normalization_tokens: norm_tokens,
    };
    checked_clip_and_step_multi_with_flag(optimizers, || {
        backward_pipeline_with_target_flag(modules, input, targets, options)
    })
    .with_context(|| format!("optimizer rejected step {step}"))
}

/// Runs one checked, unit-norm-clipped optimizer step for a single optimizer.
pub(crate) fn checked_clip_and_step(
    opt: &mut nn::Optimizer,
    backward: impl FnOnce() -> Result<Tensor>,
) -> Result<f64> {
    let mut opts = [opt];
    checked_clip_and_step_multi(&mut opts, backward)
}

/// Executes `backward` across all `optimizers` with a single packed device-to-host transfer.
pub(crate) fn checked_clip_and_step_multi(
    optimizers: &mut [&mut nn::Optimizer],
    backward: impl FnOnce() -> Result<Tensor>,
) -> Result<f64> {
    checked_clip_and_step_multi_with_flag(optimizers, || {
        let loss = backward()?;
        let ok = Tensor::f_full([], 1i64, (Kind::Bool, loss.device()))?;
        Ok((loss, ok))
    })
}

/// Executes `backward`, computes overflow-safe global L2 norm and finiteness
/// across all `optimizers` in a **single** packed device-to-host transfer,
/// applies one shared clipping multiplier, and steps every optimizer atomically
/// (or zeroes all gradients on any non-finite/missing gradient or invalid target
/// without mutating any weights or AdamW moments).
pub(crate) fn checked_clip_and_step_multi_with_flag(
    optimizers: &mut [&mut nn::Optimizer],
    backward: impl FnOnce() -> Result<(Tensor, Tensor)>,
) -> Result<f64> {
    ensure!(!optimizers.is_empty(), "no optimizers supplied");
    {
        let mut seen_ptrs = HashSet::new();
        for (idx, opt) in optimizers.iter().enumerate() {
            let vars = opt.trainable_variables();
            ensure!(
                !vars.is_empty(),
                "optimizer {idx} has no trainable variables"
            );
            for v in &vars {
                ensure!(
                    seen_ptrs.insert(v.data_ptr() as usize),
                    "duplicate or aliased parameter across optimizers"
                );
            }
        }
    }
    for opt in optimizers.iter_mut() {
        opt.zero_grad();
    }
    let result = (|| {
        let (loss, extra_ok) = backward()?;
        let _guard = tch::no_grad_guard();
        let mut stage_grads: Vec<Vec<Tensor>> = Vec::with_capacity(optimizers.len());
        let mut all_ok = loss.isfinite().logical_and(&extra_ok);
        let mut status_elems: Vec<Tensor> = Vec::with_capacity(2 + 2 * optimizers.len());
        status_elems.push(loss.to_kind(Kind::Float));
        // Placeholder for `all_ok` at index 1.
        status_elems.push(Tensor::new());

        let mut ds_pairs: Vec<(Tensor, Tensor)> = Vec::with_capacity(optimizers.len());
        for opt in optimizers.iter() {
            let grads: Vec<Tensor> = opt.trainable_variables().iter().map(Tensor::grad).collect();
            ensure!(
                !grads.is_empty() && grads.iter().all(Tensor::defined),
                "missing gradient"
            );
            let reduce = |f: fn(&Tensor) -> Tensor| {
                Tensor::stack(&grads.iter().map(f).collect::<Vec<_>>(), 0)
            };
            all_ok = all_ok.logical_and(&reduce(|g| g.isfinite().all()).all());
            let m = reduce(|g| g.abs().max()).max();
            let d = m.where_self(&m.gt(0.), &m.ones_like());
            let sums = grads
                .iter()
                .map(|g| (g / &d).square().sum(Kind::Float))
                .collect::<Vec<_>>();
            let s = Tensor::stack(&sums, 0).sum(Kind::Float);
            ds_pairs.push((d, s));
            stage_grads.push(grads);
        }

        status_elems[1] = all_ok.to_kind(Kind::Float);
        for (d, s) in ds_pairs {
            status_elems.push(d);
            status_elems.push(s);
        }

        // Single packed device-to-host transfer across all stages:
        // [loss, all_finite, d_0, s_0, d_1, s_1, ...]
        let status = Tensor::stack(&status_elems, 0).f_to_device(Device::Cpu)?;
        let v = Vec::<f32>::try_from(status)?;
        #[cfg(feature = "test-hooks")]
        STATUS_READS.set(STATUS_READS.get() + 1);

        ensure!(
            v[1] == 1. && v.iter().all(|x| x.is_finite()),
            "non-finite loss or gradient"
        );

        let norm = if optimizers.len() == 1 {
            f64::from(v[2]) * f64::from(v[3]).sqrt()
        } else {
            let mut max_d = 0.0f64;
            for k in 0..optimizers.len() {
                max_d = max_d.max(f64::from(v[2 + 2 * k]));
            }
            if max_d == 0.0 {
                0.0
            } else {
                let mut scaled_sq = 0.0f64;
                for k in 0..optimizers.len() {
                    let dk = f64::from(v[2 + 2 * k]);
                    let sk = f64::from(v[3 + 2 * k]);
                    let ratio = dk / max_d;
                    scaled_sq += ratio * ratio * sk;
                }
                max_d * scaled_sq.sqrt()
            }
        };
        ensure!(norm.is_finite(), "non-finite global gradient norm");

        let scale = (1. / (norm + 1e-6)).min(1.);
        for grads in &mut stage_grads {
            for g in grads {
                let _ = g.f_mul_scalar_(scale)?;
            }
        }
        for opt in optimizers.iter_mut() {
            opt.step();
        }
        Ok(f64::from(v[0]))
    })();
    if result.is_err() {
        for opt in optimizers.iter_mut() {
            opt.zero_grad();
        }
    }
    result
}

/// Computes an overflow-safe gradient [`Summary`] over `vars` belonging to `stage_id`,
/// verifying every expected parameter has a defined, shape-valid, device-matched, finite
/// gradient in a single packed device-to-host transfer.
pub(crate) fn inspect_vars_grad_summary(
    stage_id: StageId,
    vars: &[Tensor],
    expected_param_tensors: usize,
    expected_device: Device,
) -> Result<Summary> {
    ensure!(
        vars.len() == expected_param_tensors && !vars.is_empty(),
        "stage {stage_id} variable count {} != expected {expected_param_tensors}",
        vars.len()
    );
    let _ng = tch::no_grad_guard();
    let mut seen_ptrs = HashSet::with_capacity(vars.len());
    let mut grads = Vec::with_capacity(vars.len());
    let mut total_elems = 0u64;
    for v in vars {
        ensure!(
            v.device() == expected_device,
            "stage {stage_id} variable device {:?} != {expected_device:?}",
            v.device()
        );
        ensure!(
            seen_ptrs.insert(v.data_ptr() as usize),
            "duplicate parameter variable on stage {stage_id}"
        );
        let g = v.grad();
        ensure!(g.defined(), "missing gradient on stage {stage_id}");
        ensure!(
            g.size() == v.size() && g.device() == expected_device && g.kind() == Kind::Float,
            "gradient shape/device/kind mismatch on stage {stage_id}"
        );
        total_elems = total_elems
            .checked_add(u64::try_from(v.numel())?)
            .context("stage parameter element count overflow")?;
        grads.push(g);
    }

    let reduce =
        |f: fn(&Tensor) -> Tensor| Tensor::stack(&grads.iter().map(f).collect::<Vec<_>>(), 0);
    let all_ok = reduce(|g| g.isfinite().all()).all().to_kind(Kind::Float);
    let m = reduce(|g| g.abs().max()).max();
    let d = m.where_self(&m.gt(0.), &m.ones_like());
    let sums = grads
        .iter()
        .map(|g| (g / &d).square().sum(Kind::Float))
        .collect::<Vec<_>>();
    let s = Tensor::stack(&sums, 0).sum(Kind::Float);
    let status = Tensor::stack(&[all_ok, d, s], 0).f_to_device(Device::Cpu)?;
    let v = Vec::<f32>::try_from(status)?;
    ensure!(
        v.len() == 3 && v[0] == 1.0 && v.iter().all(|x| x.is_finite()),
        "non-finite gradient on stage {stage_id}"
    );
    let d_val = f64::from(v[1]);
    let s_val = f64::from(v[2]);
    let end = stage_id.checked_add(1).context("stage id overflow")?;
    Summary::new(stage_id, end, total_elems, d_val, s_val)
}

/// Inspects a trainable stage optimizer's accumulated gradients without mutating them.
pub(crate) fn inspect_stage_grad_summary(
    stage_id: StageId,
    opt: &nn::Optimizer,
    expected_param_tensors: usize,
    expected_device: Device,
) -> Result<Summary> {
    let vars = opt.trainable_variables();
    inspect_vars_grad_summary(stage_id, &vars, expected_param_tensors, expected_device)
}

/// Scales all accumulated gradients of `opt` in-place under `no_grad` by verified `scale`
/// in `(0, 1]`, checking that every scaled gradient remains finite.
pub(crate) fn scale_stage_grads(opt: &mut nn::Optimizer, scale: f64) -> Result<()> {
    ensure!(
        scale.is_finite() && scale > 0.0 && scale <= 1.0,
        "invalid gradient scale {scale}"
    );
    let _ng = tch::no_grad_guard();
    let vars = opt.trainable_variables();
    ensure!(!vars.is_empty(), "empty optimizer variable list");
    let mut finites = Vec::with_capacity(vars.len());
    for v in &vars {
        let mut g = v.grad();
        ensure!(g.defined(), "missing gradient during scale");
        let _ = g.f_mul_scalar_(scale)?;
        finites.push(g.isfinite().all());
    }
    let ok = Tensor::stack(&finites, 0)
        .all()
        .to_kind(Kind::Float)
        .f_to_device(Device::Cpu)?
        .f_double_value(&[])?;
    ensure!(ok == 1.0, "non-finite scaled gradient");
    Ok(())
}

/// Executes `opt.step()` once on already-scaled gradients, verifies all resulting trainable
/// parameter values are finite, and clears gradients.
pub(crate) fn step_scaled_stage(opt: &mut nn::Optimizer) -> Result<()> {
    opt.step();
    let ok = {
        let _ng = tch::no_grad_guard();
        let vars = opt.trainable_variables();
        let finites: Vec<Tensor> = vars.iter().map(|v| v.isfinite().all()).collect();
        Tensor::stack(&finites, 0)
            .all()
            .to_kind(Kind::Float)
            .f_to_device(Device::Cpu)?
            .f_double_value(&[])?
    };
    opt.zero_grad();
    ensure!(ok == 1.0, "non-finite parameter after AdamW step");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{
        checkpoint::CheckpointSource,
        olmicro::Olmicro,
        pipeline::PipelineSpec,
        spec::{LoadScope, ModelSpec, Split},
        stage::StageContext,
    };
    use std::sync::Arc;
    use tch::nn::OptimizerConfig;

    #[test]
    fn invalid_grad_skips_adamw() -> Result<()> {
        let run = |inject: bool| -> Result<f64> {
            let store = nn::VarStore::new(Device::Cpu);
            let x = store.root().ones("x", &[2]);
            let mut opt = nn::AdamW::default().build(&store, 0.01)?;
            let loss = |factor: f64| {
                let v = (&x * factor).mean(Kind::Float);
                v.f_backward()?;
                Ok(v.detach())
            };
            for f in [0., 1e35] {
                checked_clip_and_step(&mut opt, || loss(f))?;
            }
            if inject {
                for f in [f64::NAN, f64::INFINITY] {
                    let before = x.copy();
                    assert!(checked_clip_and_step(&mut opt, || loss(f)).is_err());
                    assert!(x.equal(&before));
                }
                assert!(checked_clip_and_step(&mut opt, || Ok(Tensor::from(1f32))).is_err());
            }
            checked_clip_and_step(&mut opt, || loss(-0.25))?;
            Ok(x.double_value(&[0]))
        };
        assert_eq!(run(true)?, run(false)?);
        Ok(())
    }

    #[test]
    fn multi_stage_global_clip_matches_single_store_and_rejects_atomically() -> Result<()> {
        // Two independent stores with gradient norms 3 and 4 -> global norm 5 -> scale 0.2 on both!
        let s0 = nn::VarStore::new(Device::Cpu);
        let s1 = nn::VarStore::new(Device::Cpu);
        let a = s0.root().ones("a", &[1]);
        let b = s1.root().ones("b", &[1]);
        let mut o0 = nn::AdamW::default().build(&s0, 0.1)?;
        let mut o1 = nn::AdamW::default().build(&s1, 0.1)?;

        let ref_s = nn::VarStore::new(Device::Cpu);
        let ra = ref_s.root().ones("a", &[1]);
        let rb = ref_s.root().ones("b", &[1]);
        let mut ro = nn::AdamW::default().build(&ref_s, 0.1)?;

        let mut opts = [&mut o0, &mut o1];
        checked_clip_and_step_multi(&mut opts, || {
            let l = (&a * 3.0 + &b * 4.0).sum(Kind::Float);
            l.f_backward()?;
            Ok(l.detach())
        })?;
        checked_clip_and_step(&mut ro, || {
            let l = (&ra * 3.0 + &rb * 4.0).sum(Kind::Float);
            l.f_backward()?;
            Ok(l.detach())
        })?;
        assert!((a.double_value(&[0]) - ra.double_value(&[0])).abs() < 1e-6);
        assert!((b.double_value(&[0]) - rb.double_value(&[0])).abs() < 1e-6);

        // Inject NaN only in stage 1 -> neither stage 0 nor stage 1 mutates weights or moments!
        let a_before = a.copy();
        let b_before = b.copy();
        let err = checked_clip_and_step_multi(&mut opts, || {
            let l = (&a * 1.0 + &b * f64::NAN).sum(Kind::Float);
            l.f_backward()?;
            Ok(Tensor::from(1.0f32))
        });
        assert!(err.is_err());
        assert!(a.equal(&a_before));
        assert!(b.equal(&b_before));
        Ok(())
    }

    #[test]
    #[ignore = "full 275M CPU gradient failure fixture"]
    fn finite_loss_nan_gradient_olmicro() -> Result<()> {
        tch::set_num_threads(3);
        let pipeline = Olmicro.pipeline(&Split::Balanced { stages: 1 })?;
        let store = nn::VarStore::new(Device::Cpu);
        let meta = Olmicro.metadata()?;
        let ctx = Arc::new(StageContext {
            descriptor: pipeline.stage(0)?.clone(),
            stage_count: 1,
            device: Device::Cpu,
            tokens: meta.tokens,
            pipeline_digest: pipeline.digest(),
        });
        let stage = Olmicro.build_stage(&store.root(), ctx)?;
        let params = store.variables();
        let _ = tch::no_grad(|| params["lm_head.weight"].get(5).fill_(1e38));
        let mut opt = nn::AdamW::default().build(&store, 1e-4)?;
        let x = Tensor::from_slice(&[4i64]).view([1, 1]);
        let y = &x + 1;
        let mods = [&stage];
        let mut opts = [&mut opt];
        assert!(optimize_pipeline(&mods, &mut opts, &x, &y, 1).is_err());
        let embedding = &params["model.embed_tokens.weight"];
        assert!(
            !embedding.grad().defined() || embedding.grad().abs().max().double_value(&[]) == 0.
        );
        for (name, p) in params {
            if name == "lm_head.weight" {
                assert_eq!(p.get(5).min().double_value(&[]), 1e38f32 as f64);
            } else if name.ends_with("norm.weight") {
                assert_eq!(p.min().double_value(&[]), 1.);
            } else {
                assert_eq!(p.abs().max().double_value(&[]), 0., "{name}");
            }
        }
        let _ = (CheckpointSource::Base, LoadScope::Full);
        Ok(())
    }
}
