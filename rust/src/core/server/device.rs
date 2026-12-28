//! Model-agnostic backend selection and throwaway training capability probe.

use std::str::FromStr;

use anyhow::{Result, bail, ensure};
use tch::{
    Cuda, Device, Kind, Tensor,
    nn::{self, OptimizerConfig},
};

use crate::{
    core::optimization::optimizer_sparta_async_nstep::checked_clip_and_step,
    models::spec::ModelSpec,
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
    /// Verifies common FP32/AdamW/SPARTA-index operations plus `model.probe_device(d)`
    /// before constructing a live model.
    pub fn resolve<M: ModelSpec>(self, index: usize, model: &M) -> Result<Device> {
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
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                probe_common(d)?;
                model.probe_device(d)
            }))
            .unwrap_or_else(|e| {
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

fn probe_common(d: Device) -> Result<()> {
    ensure!(
        d != Device::Mps || std::env::var("PYTORCH_ENABLE_MPS_FALLBACK").as_deref() != Ok("1"),
        "disable MPS CPU fallback"
    );
    let store = nn::VarStore::new(d);
    let x = store.root().f_ones("probe", &[8])?;
    let mut opt = nn::AdamW::default().build(&store, 1e-4)?;
    checked_clip_and_step(&mut opt, || {
        let idx = Tensor::f_arange(8, (Kind::Int64, d))?.f_remainder(4)?;
        let mut buf = Tensor::f_zeros([8], (Kind::Float, d))?;
        let selected = x.f_index_select(0, &idx)?;
        let _ = buf.f_index_copy_(0, &idx, &selected)?;
        ensure!(
            idx.device() == d && buf.device() == d && selected.device() == d,
            "unexpected CPU fallback in common probe"
        );
        let loss = selected.square().mean(Kind::Float);
        loss.f_backward()?;
        Ok(loss.detach())
    })?;
    Ok(())
}
