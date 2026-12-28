//! Finite, scaled global-norm checks before every AdamW step.
use crate::models::olmicro::{Olmicro, experts::LOSS_CHUNK_TOKENS};
use anyhow::{Context, Result, ensure};
use tch::{Device, Kind, Tensor, nn};

#[cfg(feature = "test-hooks")]
thread_local! {
    static STATUS_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
/// Number of packed step reports read on this owner thread.
#[cfg(feature = "test-hooks")]
pub fn status_reads() -> usize {
    STATUS_READS.get()
}

/// Runs one checked, unit-norm-clipped optimizer step.
pub fn optimize(
    model: &Olmicro,
    optimizer: &mut nn::Optimizer,
    input: &Tensor,
    targets: &Tensor,
    step: usize,
) -> Result<f64> {
    checked_clip_and_step(optimizer, || {
        model.backward_chunked_loss(input, targets, LOSS_CHUNK_TOKENS)
    })
    .with_context(|| format!("optimizer rejected step {step}"))
}

pub(crate) fn checked_clip_and_step(
    opt: &mut nn::Optimizer,
    backward: impl FnOnce() -> Result<Tensor>,
) -> Result<f64> {
    opt.zero_grad();
    let result = (|| {
        let loss = backward()?;
        let _guard = tch::no_grad_guard();
        let mut grads: Vec<_> = opt.trainable_variables().iter().map(Tensor::grad).collect();
        ensure!(
            !grads.is_empty() && grads.iter().all(Tensor::defined),
            "missing gradient"
        );
        let reduce =
            |f: fn(&Tensor) -> Tensor| Tensor::stack(&grads.iter().map(f).collect::<Vec<_>>(), 0);
        let ok = reduce(|g| g.isfinite().all())
            .all()
            .logical_and(&loss.isfinite())
            .to_kind(Kind::Float);
        let m = reduce(|g| g.abs().max()).max();
        let d = m.where_self(&m.gt(0.), &m.ones_like());
        let sums = grads
            .iter()
            .map(|g| (g / &d).square().sum(Kind::Float))
            .collect::<Vec<_>>();
        let s = Tensor::stack(&sums, 0).sum(Kind::Float);
        let status = Tensor::stack(&[loss, ok, d, s], 0).f_to_device(Device::Cpu)?;
        let v = Vec::<f32>::try_from(status)?;
        #[cfg(feature = "test-hooks")]
        STATUS_READS.set(STATUS_READS.get() + 1);
        let norm = f64::from(v[2]) * f64::from(v[3]).sqrt();
        ensure!(
            v[1] == 1. && v.iter().all(|x| x.is_finite()) && norm.is_finite(),
            "non-finite loss, gradient or norm"
        );
        let scale = (1. / (norm + 1e-6)).min(1.);
        for g in &mut grads {
            let _ = g.f_mul_scalar_(scale)?;
        }
        opt.step();
        Ok(f64::from(v[0]))
    })();
    if result.is_err() {
        opt.zero_grad();
    }
    result
}
#[cfg(test)]
mod tests {
    use super::*;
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
    #[ignore = "full 275M CPU gradient failure fixture"]
    fn finite_loss_nan_gradient_olmicro() -> Result<()> {
        tch::set_num_threads(3);
        let store = nn::VarStore::new(Device::Cpu);
        let model = Olmicro::new(&store.root());
        let params = store.variables();
        let _ = tch::no_grad(|| params["lm_head.weight"].get(5).fill_(1e38));
        let mut opt = nn::AdamW::default().build(&store, 1e-4)?;
        let x = Tensor::from_slice(&[4i64]).view([1, 1]);
        let y = &x + 1;
        let loss = model.backward_chunked_loss(&x, &y, 1)?;
        assert!((loss.double_value(&[]) - 11.51644).abs() < 1e-4);
        let embedding = &params["model.embed_tokens.weight"];
        assert_eq!(embedding.grad().isnan().any().int64_value(&[]), 1);
        assert!(optimize(&model, &mut opt, &x, &y, 1).is_err());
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
        Ok(())
    }
}
