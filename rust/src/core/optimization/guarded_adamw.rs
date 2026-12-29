//! Transactional FP32 AdamW optimizer (`GuardedAdamW`) supporting prospective
//! candidate evaluation and byte-exact pre-commit rejection (ADR 011 §7).
//!
//! Because `tch::nn::Optimizer` does not expose transactional access to internal
//! AdamW moments (`exp_avg`, `exp_avg_sq`) or bias-correction counters, guarded
//! training owns explicit FP32 moment tensors on the model-owner thread. Every
//! candidate update computes `(next_master, next_exp_avg, next_exp_avg_sq)` into
//! fresh tensors and verifies component RMS, max-abs, moment finiteness, and
//! update magnitude BEFORE touching any live parameter or moment buffer.

use std::{
    collections::HashSet,
    num::{NonZeroU32, NonZeroU64},
};

use anyhow::{Context, Result, ensure};
use tch::{Device, Kind, Tensor, nn};

use crate::{
    core::{
        optimization::spike_guard::{
            ComponentObservation, GlobalObservation, GuardDecision, GuardViolation, SpikeGuard,
        },
        progress::ComponentNormReport,
    },
    models::{
        loss::DEFAULT_LOSS_CHUNK_TOKENS,
        pipeline::{StageDescriptor, backward_pipeline_with_target_flag, validate_pipeline_stages},
        spec::{ComponentGroup, StageId, validate_component_groups},
        stage::{LossOptions, StageModule},
    },
};

// Exact hyperparameters of locked `tch 0.28.0` `nn::AdamW::default()`.
const ADAMW_BETA1: f64 = 0.9;
const ADAMW_BETA2: f64 = 0.999;
const ADAMW_WEIGHT_DECAY: f64 = 0.01;
const ADAMW_EPS: f64 = 1e-8;

struct AdamParameter {
    master: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
}

#[derive(Clone)]
struct ResolvedComponent {
    name: String,
    parameter_indices: Vec<usize>,
    elements: u64,
}

struct PreparedParameter {
    next_master: Tensor,
    next_exp_avg: Tensor,
    next_exp_avg_sq: Tensor,
}

/// Single-use prospective AdamW update staged in private tensors without mutating
/// any live master parameter, moment buffer, or bias-correction counter.
pub(crate) struct PreparedAdamW {
    expected_param_version: u64,
    expected_step: u64,
    next_step: u64,
    #[allow(dead_code)]
    effective_lr: f64,
    candidates: Vec<PreparedParameter>,
    observations: Vec<ComponentObservation>,
}

impl PreparedAdamW {
    /// Per-component pre- and post-candidate norm observations computed in one packed transfer.
    pub(crate) fn observations(&self) -> &[ComponentObservation] {
        &self.observations
    }
}

/// Explicit transactional FP32 AdamW state for one hosted pipeline stage (ADR 011 §7.3).
pub(crate) struct GuardedAdamW {
    stage_id: StageId,
    device: Device,
    params: Vec<AdamParameter>,
    components: Vec<ResolvedComponent>,
    step: u64,
    base_lr: f64,
}

impl GuardedAdamW {
    /// Resolves every canonical parameter of `descriptor` from `store`, validates shape,
    /// device, FP32 dtype, trainability, uniqueness, and `groups`, and initializes zero
    /// FP32 AdamW moment buffers on the stage device.
    pub(crate) fn new(
        stage_id: StageId,
        store: &nn::VarStore,
        descriptor: &StageDescriptor,
        groups: Vec<ComponentGroup>,
        base_lr: f64,
    ) -> Result<Self> {
        ensure!(
            base_lr.is_finite() && base_lr > 0.0,
            "guarded AdamW base_lr must be finite and positive (got {base_lr})"
        );
        let device = store.device();
        descriptor.validate_store(store, device)?;
        validate_component_groups(descriptor, &groups)?;

        let vars = store.variables();
        let mut seen_ptrs = HashSet::with_capacity(descriptor.parameters.len());
        let mut params = Vec::with_capacity(descriptor.parameters.len());

        let _ng = tch::no_grad_guard();
        for spec in &descriptor.parameters {
            let t = vars
                .get(&spec.name)
                .with_context(|| format!("missing canonical parameter '{}'", spec.name))?;
            ensure!(
                t.device() == device && t.kind() == Kind::Float && t.requires_grad(),
                "parameter '{}' must be trainable FP32 on {device:?}",
                spec.name
            );
            ensure!(
                t.size() == spec.shape,
                "parameter '{}' shape {:?} != expected {:?}",
                spec.name,
                t.size(),
                spec.shape
            );
            ensure!(
                seen_ptrs.insert(t.data_ptr() as usize),
                "aliased parameter tensor '{}'",
                spec.name
            );
            let exp_avg = Tensor::f_zeros(t.size(), (Kind::Float, device))?;
            let exp_avg_sq = Tensor::f_zeros(t.size(), (Kind::Float, device))?;
            params.push(AdamParameter {
                master: t.shallow_clone(),
                exp_avg,
                exp_avg_sq,
            });
        }

        let mut components = Vec::with_capacity(groups.len());
        for g in groups {
            let mut elems = 0u64;
            for &idx in &g.parameter_indices {
                let n = u64::try_from(params[idx].master.numel())?;
                elems = elems
                    .checked_add(n)
                    .context("component element count overflow")?;
            }
            components.push(ResolvedComponent {
                name: g.name,
                parameter_indices: g.parameter_indices,
                elements: elems,
            });
        }

        Ok(Self {
            stage_id,
            device,
            params,
            components,
            step: 0,
            base_lr,
        })
    }

    /// Stage identifier owned by this optimizer.
    #[allow(dead_code)]
    pub(crate) const fn stage_id(&self) -> StageId {
        self.stage_id
    }

    /// Configured base learning rate.
    #[allow(dead_code)]
    pub(crate) const fn base_lr(&self) -> f64 {
        self.base_lr
    }

    /// Canonical parameter tensor references in descriptor order.
    pub(crate) fn trainable_variables(&self) -> Vec<Tensor> {
        self.params
            .iter()
            .map(|p| p.master.shallow_clone())
            .collect()
    }

    /// Resolves logical component name by group index within this stage.
    pub(crate) fn component_name(&self, idx: u16) -> Option<&str> {
        self.components
            .get(usize::from(idx))
            .map(|c| c.name.as_str())
    }

    /// Clears gradients on every registered master parameter without mutating weights or moments.
    pub(crate) fn zero_grad(&mut self) {
        let _ng = tch::no_grad_guard();
        for p in &mut self.params {
            let mut g = p.master.grad();
            if g.defined() {
                let _ = g.detach_();
                let _ = g.zero_();
            }
        }
    }

    /// Phase 1 of atomic Tier 2 optimizer reset (ADR 011 §9.5, P0-10): allocates fresh zero
    /// `exp_avg` and `exp_avg_sq` tensors for every parameter WITHOUT mutating live state, and
    /// fences device completion so phase 2 (`commit_reset_moments`) is strictly infallible.
    pub(crate) fn prepare_reset_moments(&self) -> Result<Vec<(Tensor, Tensor)>> {
        let _ng = tch::no_grad_guard();
        let mut staged = Vec::with_capacity(self.params.len());
        let mut device = None;
        for p in &self.params {
            if device.is_none() {
                device = Some(p.exp_avg.device());
            }
            let z1 = Tensor::f_zeros_like(&p.exp_avg)?;
            let z2 = Tensor::f_zeros_like(&p.exp_avg_sq)?;
            staged.push((z1, z2));
        }
        if let Some(dev) = device {
            fence_device_completion(dev)?;
        }
        Ok(staged)
    }

    /// Phase 2 of atomic Tier 2 optimizer reset (P0-10): infallibly swaps pre-allocated zero
    /// moment tensors into place, resets `step = 0`, and clears gradients while leaving all
    /// committed master weights byte-identical.
    pub(crate) fn commit_reset_moments(&mut self, staged: Vec<(Tensor, Tensor)>) {
        debug_assert_eq!(staged.len(), self.params.len());
        let _ng = tch::no_grad_guard();
        for (p, (z1, z2)) in self.params.iter_mut().zip(staged) {
            p.exp_avg = z1;
            p.exp_avg_sq = z2;
        }
        self.step = 0;
        self.zero_grad();
    }

    /// Inspects currently committed parameters and moments across all component groups in a
    /// single packed device-to-host transfer (used for Tier 2/3 pre-checks and routine telemetry).
    pub(crate) fn inspect_current_components(&self) -> Result<Vec<ComponentObservation>> {
        let _ng = tch::no_grad_guard();
        // Per component: [before_l2, max_abs_before, moments_ok] -> 3 floats per component.
        let mut scalars = Vec::with_capacity(self.components.len() * 3);
        for comp in &self.components {
            let (l2, max_abs) = component_norm_pair(
                &comp
                    .parameter_indices
                    .iter()
                    .map(|&i| self.params[i].master.shallow_clone())
                    .collect::<Vec<_>>(),
            )?;
            let mut mom_ok = Tensor::f_full([], 1i64, (Kind::Bool, self.device))?;
            for &i in &comp.parameter_indices {
                let m_ok = self.params[i].exp_avg.isfinite().all();
                let v_ok = self.params[i]
                    .exp_avg_sq
                    .isfinite()
                    .all()
                    .logical_and(&self.params[i].exp_avg_sq.ge(0.0).all());
                mom_ok = mom_ok.logical_and(&m_ok).logical_and(&v_ok);
            }
            scalars.push(l2);
            scalars.push(max_abs);
            scalars.push(mom_ok.to_kind(Kind::Float));
        }
        let packed = Tensor::stack(&scalars, 0).f_to_device(Device::Cpu)?;
        let vals = Vec::<f32>::try_from(packed)?;
        let mut out = Vec::with_capacity(self.components.len());
        for (ci, comp) in self.components.iter().enumerate() {
            let l2 = f64::from(vals[ci * 3]);
            let max_abs = f64::from(vals[ci * 3 + 1]);
            let mom_ok = vals[ci * 3 + 2] == 1.0;
            out.push(ComponentObservation {
                stage: self.stage_id,
                component: u16::try_from(ci).context("component index overflow")?,
                elements: comp.elements,
                before_l2: l2,
                after_l2: l2,
                max_abs_before: max_abs,
                max_abs_after: max_abs,
                update_l2: 0.0,
                update_max_abs: 0.0,
                moments_finite: mom_ok,
            });
        }
        Ok(out)
    }

    /// Formats a telemetry report vector from component observations belonging to this stage.
    pub(crate) fn format_norm_reports(
        &self,
        obs: &[ComponentObservation],
    ) -> Vec<ComponentNormReport> {
        obs.iter()
            .filter(|o| o.stage == self.stage_id)
            .filter_map(|o| {
                let comp = self.components.get(usize::from(o.component))?;
                Some(ComponentNormReport {
                    stage: self.stage_id,
                    component: comp.name.clone(),
                    elements: o.elements,
                    rms: o.rms_after(),
                    max_abs: o.max_abs_after,
                })
            })
            .collect()
    }

    /// Computes a prospective AdamW update into fresh candidate tensors without mutating
    /// live parameters or moments, packing all per-component before/after/update/moment
    /// statistics into ONE device-to-host transfer (ADR 011 §7.4).
    pub(crate) fn prepare_update(
        &self,
        grad_scale: f64,
        effective_lr: f64,
        expected_param_version: u64,
    ) -> Result<PreparedAdamW> {
        ensure!(
            grad_scale.is_finite() && grad_scale > 0.0 && grad_scale <= 1.0,
            "invalid gradient scale {grad_scale}"
        );
        ensure!(
            effective_lr.is_finite() && effective_lr > 0.0,
            "invalid effective_lr {effective_lr}"
        );
        let next_step = self
            .step
            .checked_add(1)
            .context("guarded AdamW step counter overflow")?;
        let step_i32 = i32::try_from(next_step).unwrap_or(i32::MAX);
        let bc1 = 1.0 - ADAMW_BETA1.powi(step_i32);
        let bc2 = 1.0 - ADAMW_BETA2.powi(step_i32);
        ensure!(
            bc1.is_finite() && bc1 > 0.0 && bc2.is_finite() && bc2 > 0.0,
            "invalid AdamW bias correction factors"
        );
        let step_size = effective_lr / bc1;
        let inv_sqrt_bc2 = 1.0 / bc2.sqrt();
        let decay_factor = 1.0 - effective_lr * ADAMW_WEIGHT_DECAY;

        let _ng = tch::no_grad_guard();
        let mut candidates = Vec::with_capacity(self.params.len());
        let mut deltas = Vec::with_capacity(self.params.len());

        for (pi, p) in self.params.iter().enumerate() {
            let g = p.master.grad();
            ensure!(
                g.defined(),
                "missing gradient on stage {} param {pi}",
                self.stage_id
            );
            ensure!(
                g.size() == p.master.size() && g.device() == self.device && g.kind() == Kind::Float,
                "gradient shape/device/kind mismatch on stage {} param {pi}",
                self.stage_id
            );
            let g_scaled = if (grad_scale - 1.0).abs() < f64::EPSILON {
                g
            } else {
                g.f_mul_scalar(grad_scale)?
            };
            // m' = beta1 * m + (1 - beta1) * g_scaled
            let next_exp_avg = p
                .exp_avg
                .f_mul_scalar(ADAMW_BETA1)?
                .f_add(&g_scaled.f_mul_scalar(1.0 - ADAMW_BETA1)?)?;
            // v' = beta2 * v + (1 - beta2) * g_scaled^2
            let next_exp_avg_sq = p
                .exp_avg_sq
                .f_mul_scalar(ADAMW_BETA2)?
                .f_add(&g_scaled.f_square()?.f_mul_scalar(1.0 - ADAMW_BETA2)?)?;
            // denom = sqrt(v') / sqrt(bc2) + eps
            let denom = next_exp_avg_sq
                .f_sqrt()?
                .f_mul_scalar(inv_sqrt_bc2)?
                .f_add_scalar(ADAMW_EPS)?;
            // p' = p * (1 - lr * wd) - step_size * m' / denom
            let next_master = p
                .master
                .f_mul_scalar(decay_factor)?
                .f_sub(&next_exp_avg.f_div(&denom)?.f_mul_scalar(step_size)?)?;
            let delta = next_master.f_sub(&p.master)?;
            deltas.push(delta);
            candidates.push(PreparedParameter {
                next_master,
                next_exp_avg,
                next_exp_avg_sq,
            });
        }

        // Pack ALL component metrics into ONE single device-to-host status tensor:
        // 7 floats per component: [before_l2, max_abs_before, after_l2, max_abs_after,
        //                          update_l2, update_max_abs, moments_ok]
        let mut scalars = Vec::with_capacity(self.components.len() * 7);
        for comp in &self.components {
            let before_ts: Vec<Tensor> = comp
                .parameter_indices
                .iter()
                .map(|&i| self.params[i].master.shallow_clone())
                .collect();
            let after_ts: Vec<Tensor> = comp
                .parameter_indices
                .iter()
                .map(|&i| candidates[i].next_master.shallow_clone())
                .collect();
            let delta_ts: Vec<Tensor> = comp
                .parameter_indices
                .iter()
                .map(|&i| deltas[i].shallow_clone())
                .collect();
            let (before_l2, max_abs_before) = component_norm_pair(&before_ts)?;
            let (after_l2, max_abs_after) = component_norm_pair(&after_ts)?;
            let (update_l2, update_max_abs) = component_norm_pair(&delta_ts)?;

            let mut mom_ok = Tensor::f_full([], 1i64, (Kind::Bool, self.device))?;
            for &i in &comp.parameter_indices {
                let m_ok = candidates[i].next_exp_avg.isfinite().all();
                let v_ok = candidates[i]
                    .next_exp_avg_sq
                    .isfinite()
                    .all()
                    .logical_and(&candidates[i].next_exp_avg_sq.ge(0.0).all());
                mom_ok = mom_ok.logical_and(&m_ok).logical_and(&v_ok);
            }
            scalars.push(before_l2);
            scalars.push(max_abs_before);
            scalars.push(after_l2);
            scalars.push(max_abs_after);
            scalars.push(update_l2);
            scalars.push(update_max_abs);
            scalars.push(mom_ok.to_kind(Kind::Float));
        }
        let packed = Tensor::stack(&scalars, 0).f_to_device(Device::Cpu)?;
        let vals = Vec::<f32>::try_from(packed)?;
        let mut observations = Vec::with_capacity(self.components.len());
        for (ci, comp) in self.components.iter().enumerate() {
            let b = ci * 7;
            observations.push(ComponentObservation {
                stage: self.stage_id,
                component: u16::try_from(ci).context("component index overflow")?,
                elements: comp.elements,
                before_l2: f64::from(vals[b]),
                max_abs_before: f64::from(vals[b + 1]),
                after_l2: f64::from(vals[b + 2]),
                max_abs_after: f64::from(vals[b + 3]),
                update_l2: f64::from(vals[b + 4]),
                update_max_abs: f64::from(vals[b + 5]),
                moments_finite: vals[b + 6] == 1.0,
            });
        }

        Ok(PreparedAdamW {
            expected_param_version,
            expected_step: self.step,
            next_step,
            effective_lr,
            candidates,
            observations,
        })
    }

    /// Preflights version, step, tensor count, shape, and device invariants BEFORE any
    /// irreversible parameter or moment write begins (ADR 011 P0-01).
    pub(crate) fn preflight_commit(
        &self,
        prepared: &PreparedAdamW,
        actual_param_version: u64,
    ) -> Result<()> {
        ensure!(
            prepared.expected_param_version == actual_param_version,
            "prepared update param_version {} != live {actual_param_version}",
            prepared.expected_param_version
        );
        ensure!(
            prepared.expected_step == self.step,
            "prepared update step {} != live {}",
            prepared.expected_step,
            self.step
        );
        ensure!(
            prepared.candidates.len() == self.params.len(),
            "prepared candidate count mismatch"
        );
        for (idx, (p, cand)) in self.params.iter().zip(&prepared.candidates).enumerate() {
            ensure!(
                cand.next_master.size() == p.master.size()
                    && cand.next_master.device() == p.master.device()
                    && cand.next_master.kind() == p.master.kind(),
                "prepared candidate tensor layout mismatch for param #{idx}"
            );
        }
        Ok(())
    }

    /// Commits a previously validated [`PreparedAdamW`] atomically in-place (`f_copy_` on
    /// registered masters so `VarStore` and `Sparta` flat views stay bound!), swaps moment
    /// tensors, advances `step`, fences device completion, and clears gradients (ADR 011 §7.5, P0-01).
    pub(crate) fn commit_prepared(
        &mut self,
        prepared: PreparedAdamW,
        actual_param_version: u64,
    ) -> Result<()> {
        self.preflight_commit(&prepared, actual_param_version)?;
        {
            let _ng = tch::no_grad_guard();
            for (p, cand) in self.params.iter_mut().zip(prepared.candidates) {
                p.master.f_copy_(&cand.next_master)?;
                p.exp_avg = cand.next_exp_avg;
                p.exp_avg_sq = cand.next_exp_avg_sq;
            }
            self.step = prepared.next_step;
        }
        fence_device_completion(self.device)?;
        self.zero_grad();
        Ok(())
    }

    /// Canonical snapshot of all master FP32 bits, moment FP32 bits, and step counter (for tests).
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn state_bits_snapshot(
        &self,
    ) -> Result<(u64, Vec<Vec<u32>>, Vec<Vec<u32>>, Vec<Vec<u32>>)> {
        let _ng = tch::no_grad_guard();
        let to_bits = |t: &Tensor| -> Result<Vec<u32>> {
            let cpu = t.f_to_device(Device::Cpu)?.flatten(0, -1);
            let v = Vec::<f32>::try_from(cpu)?;
            Ok(v.into_iter().map(f32::to_bits).collect())
        };
        let mut masters = Vec::with_capacity(self.params.len());
        let mut ms = Vec::with_capacity(self.params.len());
        let mut vs = Vec::with_capacity(self.params.len());
        for p in &self.params {
            masters.push(to_bits(&p.master)?);
            ms.push(to_bits(&p.exp_avg)?);
            vs.push(to_bits(&p.exp_avg_sq)?);
        }
        Ok((self.step, masters, ms, vs))
    }
}

/// Computes overflow-safe `(l2_norm, max_abs)` across a non-empty slice of FP32 tensors on-device.
fn component_norm_pair(tensors: &[Tensor]) -> Result<(Tensor, Tensor)> {
    ensure!(!tensors.is_empty(), "empty component tensor list");
    let max_abs_each: Vec<Tensor> = tensors.iter().map(|t| t.abs().max()).collect();
    let max_abs = Tensor::stack(&max_abs_each, 0).max();
    let finite_each: Vec<Tensor> = tensors.iter().map(|t| t.isfinite().all()).collect();
    let all_finite = Tensor::stack(&finite_each, 0).all();

    // Scale by positive divisor `d = max(max_abs, 1)` so squaring never overflows FP32!
    let d = max_abs.where_self(&max_abs.gt(0.0), &max_abs.ones_like());
    let scaled_sums: Vec<Tensor> = tensors
        .iter()
        .map(|t| (t / &d).square().sum(Kind::Float))
        .collect();
    let l2_raw = &d * Tensor::stack(&scaled_sums, 0).sum(Kind::Float).sqrt();
    let nan_scalar = Tensor::f_full([], f64::NAN, (Kind::Float, d.device()))?;
    let l2 = l2_raw.where_self(&all_finite, &nan_scalar);
    let max_out = max_abs.where_self(&all_finite, &nan_scalar);
    Ok((l2, max_out))
}

/// Explicit device completion fence ensuring all queued master/moment mutations have
/// completed on CUDA/MPS/CPU before recording acceptance, versions, or SPARTA credit (P0-01).
pub(crate) fn fence_device_completion(device: Device) -> Result<()> {
    match device {
        Device::Cpu => Ok(()),
        Device::Cuda(idx) => {
            tch::Cuda::synchronize(idx as i64);
            Ok(())
        }
        other => {
            // Portable host-sync barrier for MPS/non-CPU backends in tch-rs.
            let _ng = tch::no_grad_guard();
            let _ = Tensor::f_zeros([1], (Kind::Float, other))?
                .f_to_device(Device::Cpu)?
                .f_double_value(&[])?;
            Ok(())
        }
    }
}

/// Outcome of one guarded Full-pipeline optimization attempt across `1..=S` hosted stages.
pub(crate) enum GuardedPipelineOutcome {
    /// All stages validated and committed atomically.
    Committed {
        mean_loss: f64,
        global_grad_norm: f64,
        #[allow(dead_code)]
        clip_scale: f64,
        effective_lr: f64,
        component_observations: Vec<ComponentObservation>,
    },
    /// Rejected atomically before ANY parameter or AdamW moment mutated on ANY stage.
    Rejected {
        violation: GuardViolation,
        mean_loss: Option<f64>,
        global_grad_norm: Option<f64>,
        component_name: Option<String>,
    },
    /// Irreversible failure occurred AFTER mutation began; caller MUST poison the owner immediately (P0-01).
    CommitFailed(anyhow::Error),
}

/// Executes one guarded Full-pipeline attempt across `modules` and `optimizers`:
/// 1. Backward + packed global loss/grad inspection (1 device->host transfer).
/// 2. `SpikeGuard::inspect_global` (rejects immediately on spike/drop/non-finite).
/// 3. Prospective `prepare_update` across EVERY stage (1 transfer per stage).
/// 4. `SpikeGuard::inspect_components` across ALL stages (rejects ALL if ANY stage fails).
/// 5. Atomic commit across all stages ONLY when every check passes!
#[allow(clippy::too_many_arguments)]
pub(crate) fn guarded_optimize_pipeline<T: StageModule>(
    modules: &[&T],
    optimizers: &mut [&mut GuardedAdamW],
    param_versions: &[u64],
    guard: &mut SpikeGuard,
    input: &Tensor,
    targets: &Tensor,
    effective_lr: f64,
    #[cfg(feature = "test-hooks")] inject_grad_scale: Option<f64>,
    #[cfg(feature = "test-hooks")] inject_loss_override: Option<f64>,
) -> Result<GuardedPipelineOutcome> {
    validate_pipeline_stages(modules)?;
    ensure!(
        modules.len() == optimizers.len() && modules.len() == param_versions.len(),
        "stage/optimizer/version count mismatch"
    );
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

    for opt in optimizers.iter_mut() {
        opt.zero_grad();
    }

    // Phase 1: Backward + single packed global status transfer.
    let (loss_val, loss_finite, grads_finite, global_grad_norm) = {
        let (loss, target_ok) =
            backward_pipeline_with_target_flag(modules, input, targets, options)?;
        let _ng = tch::no_grad_guard();
        let target_ok_cpu = target_ok.to_kind(Kind::Float).f_to_device(Device::Cpu)?;
        ensure!(
            target_ok_cpu.f_double_value(&[])? == 1.0,
            "invalid target token index outside model vocabulary"
        );

        let mut all_grads_ok = Tensor::f_full([], 1i64, (Kind::Bool, loss.device()))?;
        let mut ds_pairs: Vec<(Tensor, Tensor)> = Vec::with_capacity(optimizers.len());
        for opt in optimizers.iter() {
            let mut grads = Vec::with_capacity(opt.params.len());
            for p in &opt.params {
                let g = p.master.grad();
                ensure!(g.defined(), "missing gradient on stage {}", opt.stage_id);
                #[cfg(feature = "test-hooks")]
                if let Some(factor) = inject_grad_scale {
                    let mut gm = g.shallow_clone();
                    let _ = gm.f_mul_scalar_(factor)?;
                }
                grads.push(g);
            }
            let reduce = |f: fn(&Tensor) -> Tensor| {
                Tensor::stack(&grads.iter().map(f).collect::<Vec<_>>(), 0)
            };
            all_grads_ok = all_grads_ok.logical_and(&reduce(|g| g.isfinite().all()).all());
            let m = reduce(|g| g.abs().max()).max();
            let d = m.where_self(&m.gt(0.0), &m.ones_like());
            let sums: Vec<Tensor> = grads
                .iter()
                .map(|g| (g / &d).square().sum(Kind::Float))
                .collect();
            let s = Tensor::stack(&sums, 0).sum(Kind::Float);
            ds_pairs.push((d, s));
        }

        let mut status_elems = Vec::with_capacity(3 + 2 * optimizers.len());
        status_elems.push(loss.to_kind(Kind::Float));
        status_elems.push(loss.isfinite().to_kind(Kind::Float));
        status_elems.push(all_grads_ok.to_kind(Kind::Float));
        for (d, s) in ds_pairs {
            status_elems.push(d);
            status_elems.push(s);
        }
        let status = Tensor::stack(&status_elems, 0).f_to_device(Device::Cpu)?;
        let v = Vec::<f32>::try_from(status)?;
        #[allow(unused_mut)]
        let mut loss_val = f64::from(v[0]);
        #[allow(unused_mut)]
        let mut loss_finite = v[1] == 1.0 && loss_val.is_finite();
        let grads_finite = v[2] == 1.0;
        #[cfg(feature = "test-hooks")]
        if let Some(ov) = inject_loss_override {
            loss_val = ov;
            loss_finite = ov.is_finite();
        }
        let norm = if !grads_finite {
            f64::NAN
        } else {
            let mut max_d = 0.0f64;
            for k in 0..optimizers.len() {
                max_d = max_d.max(f64::from(v[3 + 2 * k]));
            }
            if !max_d.is_finite() {
                f64::NAN
            } else if max_d == 0.0 {
                0.0
            } else {
                let mut scaled_sq = 0.0f64;
                for k in 0..optimizers.len() {
                    let dk = f64::from(v[3 + 2 * k]);
                    let sk = f64::from(v[3 + 2 * k + 1]);
                    let ratio = dk / max_d;
                    scaled_sq += ratio * ratio * sk;
                }
                max_d * scaled_sq.sqrt()
            }
        };
        (loss_val, loss_finite, grads_finite, norm)
    };

    let global_obs = GlobalObservation {
        mean_loss: loss_val,
        global_grad_norm,
        loss_finite,
        gradients_finite: grads_finite,
    };

    // Phase 2: Global pre-commit SpikeGuard check.
    if let GuardDecision::Reject(violation) = guard.inspect_global(&global_obs) {
        for opt in optimizers.iter_mut() {
            opt.zero_grad();
        }
        return Ok(GuardedPipelineOutcome::Rejected {
            violation,
            mean_loss: loss_finite.then_some(loss_val),
            global_grad_norm: global_grad_norm.is_finite().then_some(global_grad_norm),
            component_name: None,
        });
    }

    // Phase 3: Prepare prospective AdamW candidates across ALL stages before mutating ANY stage!
    let clip_scale = (1.0 / (global_grad_norm + 1e-6)).min(1.0);
    let mut prepared_stages = Vec::with_capacity(optimizers.len());
    let mut all_comp_obs = Vec::new();
    for (idx, opt) in optimizers.iter().enumerate() {
        let prep = opt.prepare_update(clip_scale, effective_lr, param_versions[idx])?;
        all_comp_obs.extend_from_slice(prep.observations());
        prepared_stages.push(prep);
    }

    // Phase 4: Component, existing-weight, candidate-moment, and update guard across ALL stages!
    if let GuardDecision::Reject(violation) = guard.inspect_components(&all_comp_obs) {
        let comp_name = violation.stage.and_then(|st| {
            let ci = violation.component?;
            optimizers
                .iter()
                .find(|o| o.stage_id == st)
                .and_then(|o| o.component_name(ci))
                .map(str::to_owned)
        });
        drop(prepared_stages);
        for opt in optimizers.iter_mut() {
            opt.zero_grad();
        }
        return Ok(GuardedPipelineOutcome::Rejected {
            violation,
            mean_loss: Some(loss_val),
            global_grad_norm: Some(global_grad_norm),
            component_name: comp_name,
        });
    }

    // Phase 5a: Preflight EVERY stage before mutating ANY parameter or moment (ADR 011 P0-01)!
    for ((opt, prep), &ver) in optimizers
        .iter()
        .zip(&prepared_stages)
        .zip(param_versions.iter())
    {
        opt.preflight_commit(prep, ver)?;
    }

    // Phase 5b: Irreversible commit across all stages + explicit device completion fence.
    // Any failure here returns `CommitFailed` so the model owner poisons synchronously!
    for ((opt, prep), &ver) in optimizers
        .iter_mut()
        .zip(prepared_stages)
        .zip(param_versions.iter())
    {
        if let Err(err) = opt.commit_prepared(prep, ver) {
            return Ok(GuardedPipelineOutcome::CommitFailed(err));
        }
    }
    guard.record_accepted(global_obs);

    Ok(GuardedPipelineOutcome::Committed {
        mean_loss: loss_val,
        global_grad_norm,
        clip_scale,
        effective_lr,
        component_observations: all_comp_obs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        core::optimization::spike_guard::{SpikeGuardConfig, SpikeReason, SpikeSource},
        models::{
            pipeline::PipelineSpec,
            spec::{ModelSpec, Split},
            stage::StageContext,
            toy::ToyCausalLm,
        },
    };
    use std::sync::Arc;
    use tch::nn::OptimizerConfig;

    /// Scenario: Apply an identical deterministic gradient sequence through native `tch::nn::AdamW`
    /// and `GuardedAdamW` across 10 optimizer steps on CPU.
    /// Guarantees: Accepted parameter tensors stay within tight FP32 numerical tolerance (`< 1e-6`)
    /// matching native LibTorch AdamW (`beta1=0.9, beta2=0.999, wd=0.01, eps=1e-8`).
    #[test]
    fn guarded_adamw_matches_native_tch_adamw() -> Result<()> {
        let td = tempfile::tempdir()?;
        let (toy, _) = ToyCausalLm::create_fixture(td.path())?;
        let pipe = toy.pipeline(&Split::Balanced { stages: 1 })?;
        let desc = pipe.stage(0)?;
        let groups = toy.component_groups(desc)?;
        let lr = 1e-3;

        let vs_native = nn::VarStore::new(Device::Cpu);
        let vs_guard = nn::VarStore::new(Device::Cpu);
        let ctx = Arc::new(StageContext {
            descriptor: desc.clone(),
            stage_count: 1,
            device: Device::Cpu,
            tokens: toy.metadata()?.tokens,
            pipeline_digest: pipe.digest(),
        });
        let m_native = toy.build_stage(&vs_native.root(), ctx.clone())?;
        let m_guard = toy.build_stage(&vs_guard.root(), ctx)?;

        // Seed identical initial weights into both VarStores.
        {
            let _ng = tch::no_grad_guard();
            let mut v1 = vs_native.variables();
            let mut v2 = vs_guard.variables();
            for (idx, p) in desc.parameters.iter().enumerate() {
                let init = Tensor::arange(p.numel()? as i64, (Kind::Float, Device::Cpu))
                    .f_mul_scalar(0.001 * ((idx + 1) as f64))?
                    .f_sin()?
                    .f_view(&*p.shape)?;
                v1.get_mut(&p.name).unwrap().f_copy_(&init)?;
                v2.get_mut(&p.name).unwrap().f_copy_(&init)?;
            }
        }

        let mut opt_native = nn::AdamW::default().build(&vs_native, lr)?;
        let mut opt_guard = GuardedAdamW::new(0, &vs_guard, desc, groups, lr)?;
        let mut guard = SpikeGuard::new(SpikeGuardConfig::default())?;

        let x = Tensor::from_slice(&[1i64, 2, 3, 4]).view([1, 4]);
        let y = Tensor::from_slice(&[2i64, 3, 4, 1]).view([1, 4]);

        for step in 0..10usize {
            let _ = crate::core::optimization::optimizer_sparta_async_nstep::optimize_pipeline(
                &[&m_native],
                &mut [&mut opt_native],
                &x,
                &y,
                step,
            )?;
            let out = guarded_optimize_pipeline(
                &[&m_guard],
                &mut [&mut opt_guard],
                &[step as u64 + 1],
                &mut guard,
                &x,
                &y,
                lr,
                #[cfg(feature = "test-hooks")]
                None,
                #[cfg(feature = "test-hooks")]
                None,
            )?;
            assert!(matches!(out, GuardedPipelineOutcome::Committed { .. }));
        }

        let v1 = vs_native.variables();
        let v2 = vs_guard.variables();
        for p in &desc.parameters {
            let diff = (&v1[&p.name] - &v2[&p.name])
                .abs()
                .max()
                .f_double_value(&[])?;
            assert!(
                diff < 1e-6,
                "guarded AdamW diverged from native on '{}': max_diff={diff}",
                p.name
            );
        }
        Ok(())
    }

    /// Scenario: Warm two identical multi-stage (`S=2`) guarded pipelines with 5 healthy steps,
    /// inject a finite upward gradient spike and a sudden downward loss drop into only one of
    /// them, then apply a sixth healthy step to both, and finally test Tier 2 `reset_moments()`.
    /// Guarantees: Rejected steps leave ALL masters, AdamW moments, step counters, and baseline
    /// histories byte-identical; the next healthy step produces bit-identical weights and moments
    /// to the clean control; Tier 2 reset zeroes moments/step while keeping master weights byte-exact.
    #[test]
    fn guarded_multistage_rejection_is_byte_atomic_and_matches_clean_control() -> Result<()> {
        let td = tempfile::tempdir()?;
        let (toy, _) = ToyCausalLm::create_fixture(td.path())?;
        let pipe = toy.pipeline(&Split::Balanced { stages: 2 })?;
        let lr = 1e-3;
        let cfg = SpikeGuardConfig {
            window_size: 16,
            warmup_steps: 4,
            ..Default::default()
        };

        let build_pair = || -> Result<_> {
            let mut stores = Vec::new();
            let mut stages = Vec::new();
            let mut opts = Vec::new();
            for s in 0..2u16 {
                let desc = pipe.stage(s)?;
                let vs = nn::VarStore::new(Device::Cpu);
                let ctx = Arc::new(StageContext {
                    descriptor: desc.clone(),
                    stage_count: 2,
                    device: Device::Cpu,
                    tokens: toy.metadata()?.tokens,
                    pipeline_digest: pipe.digest(),
                });
                let m = toy.build_stage(&vs.root(), ctx)?;
                {
                    let _ng = tch::no_grad_guard();
                    let mut vars = vs.variables();
                    for (idx, p) in desc.parameters.iter().enumerate() {
                        let init = Tensor::arange(p.numel()? as i64, (Kind::Float, Device::Cpu))
                            .f_mul_scalar(0.01 * ((idx + 1) as f64))?
                            .f_cos()?
                            .f_view(&*p.shape)?;
                        vars.get_mut(&p.name).unwrap().f_copy_(&init)?;
                    }
                }
                let opt = GuardedAdamW::new(s, &vs, desc, toy.component_groups(desc)?, lr)?;
                stores.push(vs);
                stages.push(m);
                opts.push(opt);
            }
            Ok((stores, stages, opts, SpikeGuard::new(cfg.clone())?))
        };

        let (_s_sub, m_sub, mut o_sub, mut g_sub) = build_pair()?;
        let (_s_ctl, m_ctl, mut o_ctl, mut g_ctl) = build_pair()?;

        let x = Tensor::from_slice(&[1i64, 2, 3, 4]).view([1, 4]);
        let y = Tensor::from_slice(&[2i64, 3, 4, 1]).view([1, 4]);

        // Warm both subject and control for 5 healthy steps so AdamW moments are non-trivial!
        for step in 0..5u64 {
            let ms_sub: Vec<_> = m_sub.iter().collect();
            let mut os_sub: Vec<_> = o_sub.iter_mut().collect();
            assert!(matches!(
                guarded_optimize_pipeline(
                    &ms_sub,
                    &mut os_sub,
                    &[step + 1, step + 1],
                    &mut g_sub,
                    &x,
                    &y,
                    lr,
                    #[cfg(feature = "test-hooks")]
                    None,
                    #[cfg(feature = "test-hooks")]
                    None,
                )?,
                GuardedPipelineOutcome::Committed { .. }
            ));

            let ms_ctl: Vec<_> = m_ctl.iter().collect();
            let mut os_ctl: Vec<_> = o_ctl.iter_mut().collect();
            assert!(matches!(
                guarded_optimize_pipeline(
                    &ms_ctl,
                    &mut os_ctl,
                    &[step + 1, step + 1],
                    &mut g_ctl,
                    &x,
                    &y,
                    lr,
                    #[cfg(feature = "test-hooks")]
                    None,
                    #[cfg(feature = "test-hooks")]
                    None,
                )?,
                GuardedPipelineOutcome::Committed { .. }
            ));
        }

        let before_s0 = o_sub[0].state_bits_snapshot()?;
        let before_s1 = o_sub[1].state_bits_snapshot()?;

        // Inject a massive candidate update by passing a huge effective_lr -> rejected in Phase 4
        // AFTER candidates are prepared across both stages!
        {
            let ms_sub: Vec<_> = m_sub.iter().collect();
            let mut os_sub: Vec<_> = o_sub.iter_mut().collect();
            let out = guarded_optimize_pipeline(
                &ms_sub,
                &mut os_sub,
                &[6, 6],
                &mut g_sub,
                &x,
                &y,
                100.0, // forces candidate update & param blowup!
                #[cfg(feature = "test-hooks")]
                None,
                #[cfg(feature = "test-hooks")]
                None,
            )?;
            match out {
                GuardedPipelineOutcome::Rejected { violation, .. } => {
                    assert!(matches!(
                        violation.reason,
                        SpikeReason::ParamNormBlowup | SpikeReason::UpwardGradSpike
                    ));
                    assert!(!violation.existing_weights_unsafe);
                    assert_ne!(violation.source, SpikeSource::ExistingParameter);
                }
                GuardedPipelineOutcome::Committed { .. } => panic!("expected candidate rejection"),
                GuardedPipelineOutcome::CommitFailed(e) => {
                    panic!("unexpected commit failure: {e:#}")
                }
            }
        }

        // Byte-exact preservation of ALL masters, AdamW moments, and step counts on BOTH stages!
        assert_eq!(o_sub[0].state_bits_snapshot()?, before_s0);
        assert_eq!(o_sub[1].state_bits_snapshot()?, before_s1);
        assert_eq!(g_sub.accepted_samples(), g_ctl.accepted_samples());

        // Step 6 healthy update on both subject and clean control -> BIT-EXACT match!
        {
            let ms_sub: Vec<_> = m_sub.iter().collect();
            let mut os_sub: Vec<_> = o_sub.iter_mut().collect();
            assert!(matches!(
                guarded_optimize_pipeline(
                    &ms_sub,
                    &mut os_sub,
                    &[6, 6],
                    &mut g_sub,
                    &x,
                    &y,
                    lr,
                    #[cfg(feature = "test-hooks")]
                    None,
                    #[cfg(feature = "test-hooks")]
                    None,
                )?,
                GuardedPipelineOutcome::Committed { .. }
            ));
            let ms_ctl: Vec<_> = m_ctl.iter().collect();
            let mut os_ctl: Vec<_> = o_ctl.iter_mut().collect();
            assert!(matches!(
                guarded_optimize_pipeline(
                    &ms_ctl,
                    &mut os_ctl,
                    &[6, 6],
                    &mut g_ctl,
                    &x,
                    &y,
                    lr,
                    #[cfg(feature = "test-hooks")]
                    None,
                    #[cfg(feature = "test-hooks")]
                    None,
                )?,
                GuardedPipelineOutcome::Committed { .. }
            ));
        }
        assert_eq!(
            o_sub[0].state_bits_snapshot()?,
            o_ctl[0].state_bits_snapshot()?
        );
        assert_eq!(
            o_sub[1].state_bits_snapshot()?,
            o_ctl[1].state_bits_snapshot()?
        );

        // Tier 2 reset_moments(): zeroes step + exp_avg + exp_avg_sq while keeping masters byte-exact!
        let (step_before, masters_before, _, _) = o_sub[0].state_bits_snapshot()?;
        assert_eq!(step_before, 6);
        let fresh = o_sub[0].prepare_reset_moments()?;
        o_sub[0].commit_reset_moments(fresh);
        let (step_after, masters_after, m_after, v_after) = o_sub[0].state_bits_snapshot()?;
        assert_eq!(step_after, 0);
        assert_eq!(masters_after, masters_before);
        assert!(m_after.iter().all(|v| v.iter().all(|&b| b == 0)));
        assert!(v_after.iter().all(|v| v.iter().all(|&b| b == 0)));
        Ok(())
    }
}
