//! Lightweight OLMicro-specific accelerator capability probe (SDPA, depthwise conv1d,
//! and gated delta recurrence forward/backward).

use anyhow::{Result, ensure};
use tch::{
    Device, Kind, Tensor,
    nn::{self, OptimizerConfig},
};

use super::components::recurrence;
use crate::core::optimization::optimizer_sparta_async_nstep::checked_clip_and_step;

/// Exercises OLMicro's SDPA, causal depthwise convolution, and gated delta recurrence
/// in a tiny throwaway graph on `device`.
pub(super) fn probe_device(device: Device) -> Result<()> {
    let store = nn::VarStore::new(device);
    let x = store.root().f_ones("probe", &[1, 2, 65, 4])?;
    let kernel = Tensor::f_ones([2, 1, 4], (Kind::Float, device))?;
    let mut opt = nn::AdamW::default().build(&store, 1e-4)?;
    checked_clip_and_step(&mut opt, || {
        let a = Tensor::f_scaled_dot_product_attention(
            &x,
            &x,
            &x,
            None::<&Tensor>,
            0.,
            true,
            None,
            false,
        )?;
        let b = x.f_view([1, 2, -1])?.f_constant_pad_nd([3, 0])?.f_conv1d(
            &kernel,
            None::<&Tensor>,
            1,
            0,
            1,
            2,
        )?;
        let rate = Tensor::f_full([1, 2, 65, 1], 0.01, (Kind::Float, device))?;
        let r = recurrence(&x, &x, &x, &rate.neg(), &rate, device == Device::Mps);
        ensure!(
            a.device() == device && b.device() == device && r.device() == device,
            "unexpected CPU fallback in OLMicro probe"
        );
        let loss = a.mean(Kind::Float) + b.mean(Kind::Float) + r.mean(Kind::Float);
        loss.f_backward()?;
        Ok(loss.detach())
    })?;
    Ok(())
}
