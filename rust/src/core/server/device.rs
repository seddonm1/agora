//! Backend selection and throwaway training probe.
use crate::{
    core::optimization::optimizer_sparta_async_nstep::checked_clip_and_step,
    models::olmicro::components::recurrence,
};
use anyhow::{Result, bail, ensure};
use std::str::FromStr;
use tch::{
    Cuda, Device, Kind, Tensor,
    nn::{self, OptimizerConfig},
};

/// Requested backend, independent of the run compatibility descriptor.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub enum DevicePolicy {
    /// Select an accelerator by local worker index, with CPU fallback before startup.
    Auto,
    /// CPU only.
    Cpu,
    /// Explicit CUDA ordinal.
    Cuda(usize),
    /// Apple Metal.
    Mps,
}
impl FromStr for DevicePolicy {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "auto" => Self::Auto,
            "cpu" => Self::Cpu,
            "mps" => Self::Mps,
            _ => {
                let Some(n) = s.strip_prefix("cuda:") else {
                    bail!("expected auto, cpu, cuda:N or mps")
                };
                ensure!(n.bytes().all(|b| b.is_ascii_digit()), "invalid CUDA index");
                Self::Cuda(n.parse()?)
            }
        })
    }
}
impl DevicePolicy {
    /// Verifies training operations before constructing a live model.
    pub fn resolve(self, index: usize) -> Result<Device> {
        let mut candidates = vec![];
        match self {
            Self::Auto => {
                if Device::cuda_if_available().is_cuda() && index < Cuda::device_count() as usize {
                    candidates.push(Device::Cuda(index));
                }
                if index == 0 && tch::utils::has_mps() {
                    candidates.push(Device::Mps);
                }
                candidates.push(Device::Cpu);
            }
            Self::Cuda(i) => {
                ensure!(
                    Cuda::is_available() && i < Cuda::device_count() as usize,
                    "CUDA device {i} unavailable"
                );
                candidates.push(Device::Cuda(i));
            }
            Self::Mps => {
                ensure!(tch::utils::has_mps(), "MPS unavailable");
                candidates.push(Device::Mps);
            }
            Self::Cpu => candidates.push(Device::Cpu),
        }
        for d in candidates {
            let result = std::panic::catch_unwind(|| probe(d)).unwrap_or_else(|e| {
                Err(anyhow::anyhow!(
                    "backend probe panicked: {}",
                    e.downcast_ref::<String>()
                        .map_or("backend error", String::as_str)
                ))
            });
            match result {
                Ok(()) => return Ok(d),
                Err(e) if matches!(self, Self::Auto) && d != Device::Cpu => {
                    eprintln!("unsupported {d:?}: {e:#}")
                }
                Err(e) => return Err(e.context(format!("probing {d:?}"))),
            }
        }
        bail!("no supported device")
    }
}
fn probe(d: Device) -> Result<()> {
    ensure!(
        d != Device::Mps || std::env::var("PYTORCH_ENABLE_MPS_FALLBACK").as_deref() != Ok("1"),
        "disable MPS CPU fallback"
    );
    let store = nn::VarStore::new(d);
    let x = store.root().f_ones("probe", &[1, 2, 65, 4])?;
    let kernel = Tensor::f_ones([2, 1, 4], (Kind::Float, d))?;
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
        let rate = Tensor::f_full([1, 2, 65, 1], 0.01, (Kind::Float, d))?;
        let r = recurrence(&x, &x, &x, &rate.neg(), &rate, d == Device::Mps);
        let idx = Tensor::f_arange(8, (Kind::Int64, d))?.f_remainder(4)?;
        let mut buf = Tensor::f_zeros([8], (Kind::Float, d))?;
        let _ = buf.f_index_copy_(0, &idx, &x.f_view([-1])?.f_index_select(0, &idx)?)?;
        ensure!(
            a.device() == d && b.device() == d && r.device() == d && idx.device() == d,
            "unexpected CPU fallback"
        );
        let loss = a.mean(Kind::Float) + b.mean(Kind::Float) + r.mean(Kind::Float);
        loss.f_backward()?;
        Ok(loss.detach())
    })?;
    Ok(())
}
