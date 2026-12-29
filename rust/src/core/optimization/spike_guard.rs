//! Pure Sans-I/O pre-commit gradient/loss/parameter spike guard and slow
//! component-drift monitor (ADR 011 §5).
//!
//! Contains zero tensor, device, async, network, filesystem, randomness,
//! serialization, or wall-clock dependencies so the exact same state machine
//! executes in unit tests, production model owners, and virtual-time DST.

use std::collections::{BTreeMap, VecDeque};

use anyhow::{Result, ensure};

/// Validated numerical thresholds for [`SpikeGuard`] and [`ComponentDriftMonitor`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SpikeGuardConfig {
    /// Maximum accepted observations retained in rolling gradient and loss windows (`8..=1024`).
    pub window_size: usize,
    /// Minimum accepted observations before adaptive median/MAD checks activate (`4..=window_size`).
    pub warmup_steps: usize,

    /// Robust sigma (`1.4826 * MAD`) multiplier for upward gradient spikes (`>= 1.0`).
    pub grad_mad_multiplier: f64,
    /// Minimum multiplicative amplification above median gradient norm (`> 1.0`).
    pub grad_ratio: f64,
    /// Hard absolute pre-clip global gradient norm ceiling (active during warmup too).
    pub grad_abs_max: f64,
    /// Minimum meaningful absolute gradient increase above median (`> 0.0`).
    pub grad_min_delta: f64,

    /// Robust sigma multiplier for sudden downward training-loss drops (`>= 1.0`).
    pub loss_mad_multiplier: f64,
    /// Minimum fractional loss drop relative to median and previous accepted loss (`0..1`).
    pub loss_drop_fraction: f64,
    /// Minimum absolute loss drop in nats/token (`> 0.0`).
    pub loss_min_drop: f64,
    /// Low-loss floor below which adaptive downward-loss rejection is disabled (`> 0.0`).
    pub loss_floor: f64,

    /// Hard absolute ceiling on any component's parameter RMS (`> 0.0`).
    pub max_param_rms: f64,
    /// Hard absolute ceiling on any individual parameter's magnitude (`> 0.0`).
    pub max_param_abs: f64,
    /// Maximum single-step component RMS amplification factor (`> 1.0`).
    pub max_component_jump: f64,
    /// Denominator floor protecting small/zero-initialized components (`> 0.0`).
    pub component_rms_floor: f64,

    /// Maximum single-step component update RMS relative to protected parameter RMS (`> 0.0`).
    pub max_update_relative: f64,
    /// Maximum single-step absolute individual parameter delta (`> 0.0`).
    pub max_update_abs: f64,

    /// Healthy optimizer steps between routine component norm telemetry reports (`1..=1_000_000`).
    pub component_report_every: usize,
    /// Number of component telemetry samples evaluated for slow architectural drift (`4..=256`).
    pub drift_window: usize,
    /// Sustained late/early median RMS growth threshold emitting a drift warning (`> 1.0`).
    pub drift_ratio: f64,
}

impl Default for SpikeGuardConfig {
    fn default() -> Self {
        Self {
            window_size: 64,
            warmup_steps: 32,
            grad_mad_multiplier: 10.0,
            grad_ratio: 5.0,
            grad_abs_max: 10_000.0,
            grad_min_delta: 0.1,
            loss_mad_multiplier: 10.0,
            loss_drop_fraction: 0.50,
            loss_min_drop: 0.5,
            loss_floor: 0.5,
            max_param_rms: 100.0,
            max_param_abs: 1_000.0,
            max_component_jump: 4.0,
            component_rms_floor: 0.01,
            max_update_relative: 2.0,
            max_update_abs: 1.0,
            component_report_every: 100,
            drift_window: 8,
            drift_ratio: 1.5,
        }
    }
}

impl SpikeGuardConfig {
    /// Validates every threshold and window bound before model or optimizer allocation.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (8..=1024).contains(&self.window_size),
            "spike_guard.window_size {} must be in 8..=1024",
            self.window_size
        );
        ensure!(
            (4..=self.window_size).contains(&self.warmup_steps),
            "spike_guard.warmup_steps {} must be in 4..={}",
            self.warmup_steps,
            self.window_size
        );
        let finite_pos = |name: &str, v: f64| -> Result<()> {
            ensure!(
                v.is_finite() && v > 0.0,
                "spike_guard.{name} must be finite and positive (got {v})"
            );
            Ok(())
        };
        finite_pos("grad_mad_multiplier", self.grad_mad_multiplier)?;
        ensure!(
            self.grad_mad_multiplier >= 1.0,
            "spike_guard.grad_mad_multiplier must be >= 1.0"
        );
        finite_pos("grad_ratio", self.grad_ratio)?;
        ensure!(
            self.grad_ratio > 1.0,
            "spike_guard.grad_ratio must be > 1.0"
        );
        finite_pos("grad_abs_max", self.grad_abs_max)?;
        finite_pos("grad_min_delta", self.grad_min_delta)?;

        finite_pos("loss_mad_multiplier", self.loss_mad_multiplier)?;
        ensure!(
            self.loss_mad_multiplier >= 1.0,
            "spike_guard.loss_mad_multiplier must be >= 1.0"
        );
        finite_pos("loss_drop_fraction", self.loss_drop_fraction)?;
        ensure!(
            self.loss_drop_fraction < 1.0,
            "spike_guard.loss_drop_fraction must be in (0, 1)"
        );
        finite_pos("loss_min_drop", self.loss_min_drop)?;
        finite_pos("loss_floor", self.loss_floor)?;

        finite_pos("max_param_rms", self.max_param_rms)?;
        finite_pos("max_param_abs", self.max_param_abs)?;
        finite_pos("max_component_jump", self.max_component_jump)?;
        ensure!(
            self.max_component_jump > 1.0,
            "spike_guard.max_component_jump must be > 1.0"
        );
        finite_pos("component_rms_floor", self.component_rms_floor)?;
        finite_pos("max_update_relative", self.max_update_relative)?;
        finite_pos("max_update_abs", self.max_update_abs)?;

        ensure!(
            (1..=1_000_000).contains(&self.component_report_every),
            "spike_guard.component_report_every {} must be in 1..=1_000_000",
            self.component_report_every
        );
        ensure!(
            (4..=256).contains(&self.drift_window),
            "spike_guard.drift_window {} must be in 4..=256",
            self.drift_window
        );
        finite_pos("drift_ratio", self.drift_ratio)?;
        ensure!(
            self.drift_ratio > 1.0,
            "spike_guard.drift_ratio must be > 1.0"
        );
        assert_eq!(median_slice(&[-f64::MAX, f64::MAX]), 0.0);
        assert!(median_slice(&[f64::MAX, f64::MAX]).is_finite());
        Ok(())
    }
}

/// Primary classification of a pre-commit guard rejection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpikeReason {
    /// Pre-clip global gradient norm or prospective AdamW update exceeded limits.
    UpwardGradSpike,
    /// Training cross-entropy plunged suddenly below rolling baseline (possible contamination).
    DownwardLossDrop,
    /// Loss, gradient, parameter, or optimizer moment was NaN or infinite.
    NonFinite,
    /// Existing or prospective parameter RMS / max-abs / one-step jump exceeded hard limits.
    ParamNormBlowup,
}

/// Specific scalar or tensor family that triggered a [`GuardViolation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpikeSource {
    /// Training cross-entropy loss.
    Loss,
    /// Per-parameter gradient tensor.
    Gradient,
    /// Overflow-safe pre-clip global L2 gradient norm.
    GlobalGradNorm,
    /// Currently committed model master parameter (unsafe live model => immediate Tier 3!).
    ExistingParameter,
    /// Prospective post-AdamW candidate parameter.
    CandidateParameter,
    /// Prospective post-AdamW first or second moment (`exp_avg` / `exp_avg_sq`).
    CandidateMoment,
    /// Prospective single-step parameter delta (`p' - p`).
    CandidateUpdate,
}

/// Safe non-finite classification (never emits invalid JSON numbers in telemetry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonFiniteKind {
    /// IEEE-754 NaN.
    Nan,
    /// IEEE-754 +Inf.
    PosInf,
    /// IEEE-754 -Inf.
    NegInf,
}

impl NonFiniteKind {
    /// Classifies `v` if non-finite, or returns `None` when finite.
    pub fn classify(v: f64) -> Option<Self> {
        if v.is_nan() {
            Some(Self::Nan)
        } else if v.is_infinite() {
            Some(if v.is_sign_positive() {
                Self::PosInf
            } else {
                Self::NegInf
            })
        } else {
            None
        }
    }
}

/// Scalar global loss and pre-clip gradient observation for one training attempt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlobalObservation {
    /// Mean training cross-entropy loss in nats per token.
    pub mean_loss: f64,
    /// Overflow-safe pre-clip global L2 gradient norm across all stages.
    pub global_grad_norm: f64,
    /// Whether the raw device loss scalar was finite.
    pub loss_finite: bool,
    /// Whether every expected parameter gradient tensor was finite.
    pub gradients_finite: bool,
}

/// Pre- and post-candidate norm statistics for one model component on one stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComponentObservation {
    /// Pipeline stage index.
    pub stage: u16,
    /// Component group index within `stage`.
    pub component: u16,
    /// Total FP32 elements in this component (`>= 1`).
    pub elements: u64,
    /// L2 norm of committed parameters before the candidate step.
    pub before_l2: f64,
    /// L2 norm of prospective candidate parameters.
    pub after_l2: f64,
    /// Maximum absolute committed parameter before the candidate step.
    pub max_abs_before: f64,
    /// Maximum absolute prospective candidate parameter.
    pub max_abs_after: f64,
    /// L2 norm of the prospective update delta `p' - p`.
    pub update_l2: f64,
    /// Maximum absolute elementwise prospective update `|p' - p|`.
    pub update_max_abs: f64,
    /// Whether prospective `exp_avg` and `exp_avg_sq` are finite and `exp_avg_sq >= 0`.
    pub moments_finite: bool,
}

impl ComponentObservation {
    /// Committed parameter RMS before the candidate step.
    pub fn rms_before(&self) -> f64 {
        self.before_l2 / (self.elements.max(1) as f64).sqrt()
    }

    /// Prospective candidate parameter RMS after the candidate step.
    pub fn rms_after(&self) -> f64 {
        self.after_l2 / (self.elements.max(1) as f64).sqrt()
    }

    /// Prospective update RMS `||p' - p||_2 / sqrt(n)`.
    pub fn update_rms(&self) -> f64 {
        self.update_l2 / (self.elements.max(1) as f64).sqrt()
    }
}

/// Structured diagnostic describing why a pre-commit guard rejected an attempt.
#[derive(Clone, Debug, PartialEq)]
pub struct GuardViolation {
    /// Primary rejection reason.
    pub reason: SpikeReason,
    /// Specific scalar/tensor source.
    pub source: SpikeSource,
    /// Affected stage when component-scoped.
    pub stage: Option<u16>,
    /// Affected component index when component-scoped.
    pub component: Option<u16>,
    /// Observed finite scalar value (or `None` if non-finite).
    pub observed: Option<f64>,
    /// Non-finite classification when `observed` is `None`.
    pub non_finite: Option<NonFiniteKind>,
    /// Rolling median baseline at inspection time (when adaptive).
    pub median: Option<f64>,
    /// Rolling MAD baseline at inspection time (when adaptive).
    pub mad: Option<f64>,
    /// Effective threshold violated (when applicable).
    pub threshold: Option<f64>,
    /// Number of accepted baseline samples at inspection time.
    pub accepted_samples: usize,
    /// `true` iff currently committed live weights are already unsafe (requires immediate Tier 3).
    pub existing_weights_unsafe: bool,
}

/// Read-only decision emitted by [`SpikeGuard`].
#[derive(Clone, Debug, PartialEq)]
pub enum GuardDecision {
    /// Candidate is within all hard and adaptive safety bounds.
    Accept,
    /// Candidate must be rejected atomically before any weight or AdamW mutation.
    Reject(GuardViolation),
}

/// Pure Sans-I/O pre-commit spike detector maintaining bounded rolling histories of
/// accepted pre-clip gradient norms and accepted training cross-entropy losses.
#[derive(Clone, Debug)]
pub struct SpikeGuard {
    config: SpikeGuardConfig,
    gradients: VecDeque<f64>,
    losses: VecDeque<f64>,
    accepted: u64,
}

impl SpikeGuard {
    /// Validates `config` and constructs a fresh guard with empty rolling histories.
    pub fn new(config: SpikeGuardConfig) -> Result<Self> {
        config.validate()?;
        let cap = config.window_size;
        Ok(Self {
            config,
            gradients: VecDeque::with_capacity(cap),
            losses: VecDeque::with_capacity(cap),
            accepted: 0,
        })
    }

    /// Returns the validated configuration.
    pub fn config(&self) -> &SpikeGuardConfig {
        &self.config
    }

    /// Total accepted training commits recorded since creation or last baseline reset.
    pub fn accepted_samples(&self) -> usize {
        self.gradients.len()
    }

    /// Total lifetime accepted commits recorded on this guard instance.
    pub fn total_accepted(&self) -> u64 {
        self.accepted
    }

    /// Read-only inspection of global loss and pre-clip gradient norm (ADR 011 §5.5–§5.6).
    ///
    /// Never mutates rolling histories; callers must invoke [`Self::record_accepted`] ONLY
    /// after the optimizer update commits cleanly.
    pub fn inspect_global(&self, obs: &GlobalObservation) -> GuardDecision {
        let samples = self.gradients.len();

        // Priority 1: Non-finite loss, gradients, or reconstructed global norm.
        if !obs.loss_finite || !obs.mean_loss.is_finite() {
            return GuardDecision::Reject(GuardViolation {
                reason: SpikeReason::NonFinite,
                source: SpikeSource::Loss,
                stage: None,
                component: None,
                observed: None,
                non_finite: NonFiniteKind::classify(obs.mean_loss).or(Some(NonFiniteKind::Nan)),
                median: None,
                mad: None,
                threshold: None,
                accepted_samples: samples,
                existing_weights_unsafe: false,
            });
        }
        if !obs.gradients_finite {
            return GuardDecision::Reject(GuardViolation {
                reason: SpikeReason::NonFinite,
                source: SpikeSource::Gradient,
                stage: None,
                component: None,
                observed: None,
                non_finite: Some(NonFiniteKind::Nan),
                median: None,
                mad: None,
                threshold: None,
                accepted_samples: samples,
                existing_weights_unsafe: false,
            });
        }
        if !obs.global_grad_norm.is_finite() || obs.global_grad_norm < 0.0 {
            return GuardDecision::Reject(GuardViolation {
                reason: SpikeReason::NonFinite,
                source: SpikeSource::GlobalGradNorm,
                stage: None,
                component: None,
                observed: None,
                non_finite: NonFiniteKind::classify(obs.global_grad_norm)
                    .or(Some(NonFiniteKind::Nan)),
                median: None,
                mad: None,
                threshold: None,
                accepted_samples: samples,
                existing_weights_unsafe: false,
            });
        }

        // Priority 2: Hard absolute gradient ceiling (active even during warmup).
        if obs.global_grad_norm > self.config.grad_abs_max {
            return GuardDecision::Reject(GuardViolation {
                reason: SpikeReason::UpwardGradSpike,
                source: SpikeSource::GlobalGradNorm,
                stage: None,
                component: None,
                observed: Some(obs.global_grad_norm),
                non_finite: None,
                median: None,
                mad: None,
                threshold: Some(self.config.grad_abs_max),
                accepted_samples: samples,
                existing_weights_unsafe: false,
            });
        }

        // Adaptive checks activate strictly once warmup_steps accepted observations exist.
        if samples < self.config.warmup_steps {
            return GuardDecision::Accept;
        }

        // Priority 3: Adaptive upward gradient spike (median + MAD / ratio / min_delta).
        let (med_g, mad_g) = median_and_mad(&self.gradients);
        let sigma_g = 1.4826 * mad_g;
        let adaptive_g = (med_g + self.config.grad_mad_multiplier * sigma_g)
            .max(med_g * self.config.grad_ratio)
            .max(med_g + self.config.grad_min_delta);
        let limit_g = self.config.grad_abs_max.min(adaptive_g);
        if obs.global_grad_norm > limit_g {
            return GuardDecision::Reject(GuardViolation {
                reason: SpikeReason::UpwardGradSpike,
                source: SpikeSource::GlobalGradNorm,
                stage: None,
                component: None,
                observed: Some(obs.global_grad_norm),
                non_finite: None,
                median: Some(med_g),
                mad: Some(mad_g),
                threshold: Some(limit_g),
                accepted_samples: samples,
                existing_weights_unsafe: false,
            });
        }

        // Priority 4: Adaptive sudden downward loss drop (contaminated/memorized batch).
        let (med_l, mad_l) = median_and_mad(&self.losses);
        let prev_l = *self.losses.back().expect("warmup_steps >= 4");
        let sigma_l = 1.4826 * mad_l;
        let drop_limit = (self.config.loss_mad_multiplier * sigma_l)
            .max(self.config.loss_drop_fraction * med_l)
            .max(self.config.loss_min_drop);
        let lower_limit = med_l - drop_limit;
        if med_l > self.config.loss_floor
            && prev_l > self.config.loss_floor
            && lower_limit > 0.0
            && obs.mean_loss < lower_limit
            && (prev_l - obs.mean_loss) > self.config.loss_min_drop
            && obs.mean_loss < prev_l * (1.0 - self.config.loss_drop_fraction)
        {
            return GuardDecision::Reject(GuardViolation {
                reason: SpikeReason::DownwardLossDrop,
                source: SpikeSource::Loss,
                stage: None,
                component: None,
                observed: Some(obs.mean_loss),
                non_finite: None,
                median: Some(med_l),
                mad: Some(mad_l),
                threshold: Some(lower_limit),
                accepted_samples: samples,
                existing_weights_unsafe: false,
            });
        }

        GuardDecision::Accept
    }

    /// Read-only inspection of existing parameter health, prospective candidate parameters,
    /// prospective AdamW moments, and single-step updates across all components (ADR 011 §5.7).
    ///
    /// Enforces stable violation priority: unsafe existing weights take precedence over all
    /// candidate violations so a corrupted live model immediately escalates to Tier 3!
    pub fn inspect_components(&self, components: &[ComponentObservation]) -> GuardDecision {
        let samples = self.gradients.len();

        // Pass 1 (Highest priority): Unsafe EXISTING committed weights => immediate Tier 3!
        for c in components {
            let rms_before = c.rms_before();
            if !c.before_l2.is_finite() || !c.max_abs_before.is_finite() || !rms_before.is_finite()
            {
                return GuardDecision::Reject(GuardViolation {
                    reason: SpikeReason::NonFinite,
                    source: SpikeSource::ExistingParameter,
                    stage: Some(c.stage),
                    component: Some(c.component),
                    observed: None,
                    non_finite: NonFiniteKind::classify(c.max_abs_before)
                        .or_else(|| NonFiniteKind::classify(rms_before))
                        .or(Some(NonFiniteKind::Nan)),
                    median: None,
                    mad: None,
                    threshold: None,
                    accepted_samples: samples,
                    existing_weights_unsafe: true,
                });
            }
            if rms_before > self.config.max_param_rms {
                return GuardDecision::Reject(GuardViolation {
                    reason: SpikeReason::ParamNormBlowup,
                    source: SpikeSource::ExistingParameter,
                    stage: Some(c.stage),
                    component: Some(c.component),
                    observed: Some(rms_before),
                    non_finite: None,
                    median: None,
                    mad: None,
                    threshold: Some(self.config.max_param_rms),
                    accepted_samples: samples,
                    existing_weights_unsafe: true,
                });
            }
            if c.max_abs_before > self.config.max_param_abs {
                return GuardDecision::Reject(GuardViolation {
                    reason: SpikeReason::ParamNormBlowup,
                    source: SpikeSource::ExistingParameter,
                    stage: Some(c.stage),
                    component: Some(c.component),
                    observed: Some(c.max_abs_before),
                    non_finite: None,
                    median: None,
                    mad: None,
                    threshold: Some(self.config.max_param_abs),
                    accepted_samples: samples,
                    existing_weights_unsafe: true,
                });
            }
        }

        // Pass 2: Non-finite candidate moments, parameters, or updates.
        for c in components {
            if !c.moments_finite {
                return GuardDecision::Reject(GuardViolation {
                    reason: SpikeReason::NonFinite,
                    source: SpikeSource::CandidateMoment,
                    stage: Some(c.stage),
                    component: Some(c.component),
                    observed: None,
                    non_finite: Some(NonFiniteKind::Nan),
                    median: None,
                    mad: None,
                    threshold: None,
                    accepted_samples: samples,
                    existing_weights_unsafe: false,
                });
            }
            let rms_after = c.rms_after();
            if !c.after_l2.is_finite() || !c.max_abs_after.is_finite() || !rms_after.is_finite() {
                return GuardDecision::Reject(GuardViolation {
                    reason: SpikeReason::NonFinite,
                    source: SpikeSource::CandidateParameter,
                    stage: Some(c.stage),
                    component: Some(c.component),
                    observed: None,
                    non_finite: NonFiniteKind::classify(c.max_abs_after)
                        .or_else(|| NonFiniteKind::classify(rms_after))
                        .or(Some(NonFiniteKind::Nan)),
                    median: None,
                    mad: None,
                    threshold: None,
                    accepted_samples: samples,
                    existing_weights_unsafe: false,
                });
            }
            let upd_rms = c.update_rms();
            if !c.update_l2.is_finite() || !c.update_max_abs.is_finite() || !upd_rms.is_finite() {
                return GuardDecision::Reject(GuardViolation {
                    reason: SpikeReason::NonFinite,
                    source: SpikeSource::CandidateUpdate,
                    stage: Some(c.stage),
                    component: Some(c.component),
                    observed: None,
                    non_finite: NonFiniteKind::classify(c.update_max_abs)
                        .or_else(|| NonFiniteKind::classify(upd_rms))
                        .or(Some(NonFiniteKind::Nan)),
                    median: None,
                    mad: None,
                    threshold: None,
                    accepted_samples: samples,
                    existing_weights_unsafe: false,
                });
            }
        }

        // Pass 3: Hard absolute parameter and update ceilings.
        for c in components {
            let rms_after = c.rms_after();
            if rms_after > self.config.max_param_rms {
                return GuardDecision::Reject(GuardViolation {
                    reason: SpikeReason::ParamNormBlowup,
                    source: SpikeSource::CandidateParameter,
                    stage: Some(c.stage),
                    component: Some(c.component),
                    observed: Some(rms_after),
                    non_finite: None,
                    median: None,
                    mad: None,
                    threshold: Some(self.config.max_param_rms),
                    accepted_samples: samples,
                    existing_weights_unsafe: false,
                });
            }
            if c.max_abs_after > self.config.max_param_abs {
                return GuardDecision::Reject(GuardViolation {
                    reason: SpikeReason::ParamNormBlowup,
                    source: SpikeSource::CandidateParameter,
                    stage: Some(c.stage),
                    component: Some(c.component),
                    observed: Some(c.max_abs_after),
                    non_finite: None,
                    median: None,
                    mad: None,
                    threshold: Some(self.config.max_param_abs),
                    accepted_samples: samples,
                    existing_weights_unsafe: false,
                });
            }
            if c.update_max_abs > self.config.max_update_abs {
                return GuardDecision::Reject(GuardViolation {
                    reason: SpikeReason::UpwardGradSpike,
                    source: SpikeSource::CandidateUpdate,
                    stage: Some(c.stage),
                    component: Some(c.component),
                    observed: Some(c.update_max_abs),
                    non_finite: None,
                    median: None,
                    mad: None,
                    threshold: Some(self.config.max_update_abs),
                    accepted_samples: samples,
                    existing_weights_unsafe: false,
                });
            }
            let reference = c.rms_before().max(self.config.component_rms_floor);
            let rel_update = c.update_rms() / reference;
            if rel_update > self.config.max_update_relative {
                return GuardDecision::Reject(GuardViolation {
                    reason: SpikeReason::UpwardGradSpike,
                    source: SpikeSource::CandidateUpdate,
                    stage: Some(c.stage),
                    component: Some(c.component),
                    observed: Some(rel_update),
                    non_finite: None,
                    median: None,
                    mad: None,
                    threshold: Some(self.config.max_update_relative),
                    accepted_samples: samples,
                    existing_weights_unsafe: false,
                });
            }
        }

        // Pass 4: One-step component RMS amplification jump check.
        for c in components {
            let reference = c.rms_before().max(self.config.component_rms_floor);
            let jump = c.rms_after() / reference;
            if jump > self.config.max_component_jump {
                return GuardDecision::Reject(GuardViolation {
                    reason: SpikeReason::ParamNormBlowup,
                    source: SpikeSource::CandidateParameter,
                    stage: Some(c.stage),
                    component: Some(c.component),
                    observed: Some(jump),
                    non_finite: None,
                    median: None,
                    mad: None,
                    threshold: Some(self.config.max_component_jump),
                    accepted_samples: samples,
                    existing_weights_unsafe: false,
                });
            }
        }

        GuardDecision::Accept
    }

    /// Records a committed step's finite observations into the bounded rolling histories.
    pub fn record_accepted(&mut self, obs: GlobalObservation) {
        if !obs.loss_finite
            || !obs.gradients_finite
            || !obs.mean_loss.is_finite()
            || !obs.global_grad_norm.is_finite()
        {
            return;
        }
        if self.gradients.len() == self.config.window_size {
            self.gradients.pop_front();
        }
        if self.losses.len() == self.config.window_size {
            self.losses.pop_front();
        }
        self.gradients.push_back(obs.global_grad_norm);
        self.losses.push_back(obs.mean_loss);
        self.accepted = self.accepted.saturating_add(1);
    }

    /// Clears rolling histories (called after a Tier 3 weight replacement).
    pub fn reset_baseline(&mut self) {
        self.gradients.clear();
        self.losses.clear();
    }
}

/// Warning emitted by [`ComponentDriftMonitor`] on sustained architectural norm growth.
#[derive(Clone, Debug, PartialEq)]
pub struct DriftWarning {
    /// Pipeline stage identifier.
    pub stage: u16,
    /// Component group index.
    pub component: u16,
    /// Early-half window median RMS.
    pub previous_rms: f64,
    /// Late-half window median RMS.
    pub current_rms: f64,
    /// Sustained growth ratio `current_rms / max(previous_rms, floor)`.
    pub growth_ratio: f64,
    /// Number of samples in the evaluated drift window.
    pub samples: usize,
}

#[derive(Clone, Debug, Default)]
struct ComponentSeries {
    samples: VecDeque<f64>,
    active_warning: bool,
    calm_windows: u8,
}

/// Separate slow-growth telemetry monitor distinguishing multi-step architectural drift
/// from hard single-step data spikes (ADR 011 §5.8).
///
/// Never rejects a batch, quarantines a document, resets AdamW, or accuses a peer.
#[derive(Clone, Debug)]
pub struct ComponentDriftMonitor {
    window: usize,
    drift_ratio: f64,
    rms_floor: f64,
    series: BTreeMap<(u16, u16), ComponentSeries>,
}

impl ComponentDriftMonitor {
    /// Constructs a drift monitor from validated parameters.
    pub fn new(window: usize, drift_ratio: f64, rms_floor: f64) -> Result<Self> {
        ensure!(
            (4..=256).contains(&window),
            "drift_window {window} must be in 4..=256"
        );
        ensure!(
            drift_ratio.is_finite() && drift_ratio > 1.0,
            "drift_ratio must be finite and > 1.0"
        );
        ensure!(
            rms_floor.is_finite() && rms_floor > 0.0,
            "component_rms_floor must be finite and > 0.0"
        );
        Ok(Self {
            window,
            drift_ratio,
            rms_floor,
            series: BTreeMap::new(),
        })
    }

    /// Constructs a drift monitor matching `cfg`.
    pub fn from_config(cfg: &SpikeGuardConfig) -> Result<Self> {
        cfg.validate()?;
        Self::new(cfg.drift_window, cfg.drift_ratio, cfg.component_rms_floor)
    }

    /// Records one cadence-sampled component RMS and returns `Some(DriftWarning)` when
    /// sustained growth crosses `drift_ratio` with >= 75% non-decreasing steps.
    pub fn observe(&mut self, stage: u16, component: u16, rms: f64) -> Option<DriftWarning> {
        if !rms.is_finite() || rms < 0.0 {
            return None;
        }
        let entry = self.series.entry((stage, component)).or_default();
        if entry.samples.len() == self.window {
            entry.samples.pop_front();
        }
        entry.samples.push_back(rms);
        if entry.samples.len() < self.window {
            return None;
        }

        let half = self.window / 2;
        let early = median_slice(&entry.samples.iter().take(half).copied().collect::<Vec<_>>());
        let late = median_slice(
            &entry
                .samples
                .iter()
                .skip(self.window - half)
                .copied()
                .collect::<Vec<_>>(),
        );
        let growth = late / early.max(self.rms_floor);

        // Require at least 3/4 of consecutive sample differences to be non-negative.
        let diffs = self.window - 1;
        let nonneg = entry
            .samples
            .iter()
            .zip(entry.samples.iter().skip(1))
            .filter(|(a, b)| *b >= *a)
            .count();
        let sustained = nonneg * 4 >= diffs * 3;

        if growth >= self.drift_ratio && sustained {
            entry.active_warning = true;
            entry.calm_windows = 0;
            return Some(DriftWarning {
                stage,
                component,
                previous_rms: early,
                current_rms: late,
                growth_ratio: growth,
                samples: self.window,
            });
        }

        // Hysteresis clear after two consecutive calm windows below `1 + (drift_ratio - 1) / 2`.
        let clear_ratio = 1.0 + (self.drift_ratio - 1.0) * 0.5;
        if entry.active_warning && growth < clear_ratio {
            entry.calm_windows = entry.calm_windows.saturating_add(1);
            if entry.calm_windows >= 2 {
                entry.active_warning = false;
                entry.calm_windows = 0;
            }
        } else if entry.active_warning {
            entry.calm_windows = 0;
        }
        None
    }

    /// Returns `true` if a drift warning is currently latched for `(stage, component)`.
    pub fn is_warning_active(&self, stage: u16, component: u16) -> bool {
        self.series
            .get(&(stage, component))
            .is_some_and(|s| s.active_warning)
    }

    /// Resets all component histories (called after Tier 3 weight replacement).
    pub fn reset(&mut self) {
        self.series.clear();
    }
}

fn median_slice(vals: &[f64]) -> f64 {
    debug_assert!(!vals.is_empty());
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        // Overflow-safe midpoint even for opposite-sign extreme finite floats (ADR 011 P2-01).
        f64::midpoint(sorted[mid - 1], sorted[mid])
    }
}

fn median_and_mad(window: &VecDeque<f64>) -> (f64, f64) {
    let vals: Vec<f64> = window.iter().copied().collect();
    let med = median_slice(&vals);
    let devs: Vec<f64> = vals.into_iter().map(|v| (v - med).abs()).collect();
    let mad = median_slice(&devs);
    (med, mad)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok_obs(loss: f64, grad: f64) -> GlobalObservation {
        GlobalObservation {
            mean_loss: loss,
            global_grad_norm: grad,
            loss_finite: loss.is_finite(),
            gradients_finite: grad.is_finite(),
        }
    }

    /// Scenario: Feed hundreds of smoothly decreasing training losses and bounded gradient norms
    /// into `SpikeGuard`, plus low-loss convergence below `loss_floor` and zero-MAD constant runs.
    /// Guarantees: Zero false rejections occur during smooth pretraining, low-loss floor prevents
    /// false downward-loss alarms, zero-MAD runs remain finite, and history stays bounded.
    #[test]
    fn guard_accepts_smooth_pretraining_low_loss_floor_and_zero_mad() -> Result<()> {
        let cfg = SpikeGuardConfig {
            window_size: 32,
            warmup_steps: 16,
            ..Default::default()
        };
        let mut g = SpikeGuard::new(cfg.clone())?;
        for step in 0..300u32 {
            let loss = 3.5 * (-0.01 * f64::from(step)).exp() + 0.15;
            let grad = 1.5 + 0.1 * (f64::from(step) * 0.3).sin();
            let obs = ok_obs(loss, grad);
            assert_eq!(g.inspect_global(&obs), GuardDecision::Accept);
            g.record_accepted(obs);
        }
        assert_eq!(g.accepted_samples(), 32);
        assert_eq!(g.total_accepted(), 300);

        // Zero-MAD constant tiny-gradient baseline must not reject normal tiny jitter.
        let mut g2 = SpikeGuard::new(cfg)?;
        for _ in 0..20 {
            let obs = ok_obs(2.5, 0.001);
            assert_eq!(g2.inspect_global(&obs), GuardDecision::Accept);
            g2.record_accepted(obs);
        }
        assert_eq!(g2.inspect_global(&ok_obs(2.5, 0.05)), GuardDecision::Accept);
        Ok(())
    }

    /// Scenario: Inject non-finite values and an above-ceiling gradient during warmup, then after
    /// warmup inject an upward gradient spike, a sudden downward loss collapse, and repeated
    /// rejected samples between healthy updates.
    /// Guarantees: Warmup enforces absolute/finite limits, post-warmup triggers exact
    /// `UpwardGradSpike` and `DownwardLossDrop` with baseline stats, and rejected samples never
    /// contaminate the rolling baseline.
    #[test]
    fn guard_warmup_upward_downward_and_unpolluted_baseline() -> Result<()> {
        let cfg = SpikeGuardConfig {
            window_size: 16,
            warmup_steps: 8,
            ..Default::default()
        };
        let mut g = SpikeGuard::new(cfg.clone())?;
        let mut clean = SpikeGuard::new(cfg)?;

        // Warmup enforces non-finite & grad_abs_max immediately.
        assert!(matches!(
            g.inspect_global(&ok_obs(f64::NAN, 1.0)),
            GuardDecision::Reject(v) if v.reason == SpikeReason::NonFinite && v.source == SpikeSource::Loss
        ));
        assert!(matches!(
            g.inspect_global(&ok_obs(2.0, 20_000.0)),
            GuardDecision::Reject(v) if v.reason == SpikeReason::UpwardGradSpike
        ));

        for i in 0..10u32 {
            let obs = ok_obs(3.20 - 0.005 * f64::from(i), 2.0 + 0.05 * f64::from(i % 3));
            assert_eq!(g.inspect_global(&obs), GuardDecision::Accept);
            g.record_accepted(obs);
            clean.record_accepted(obs);
        }

        // Upward gradient spike.
        match g.inspect_global(&ok_obs(3.15, 92.0)) {
            GuardDecision::Reject(v) => {
                assert_eq!(v.reason, SpikeReason::UpwardGradSpike);
                assert_eq!(v.source, SpikeSource::GlobalGradNorm);
                assert!(v.median.is_some() && v.mad.is_some() && v.threshold.is_some());
                assert!(!v.existing_weights_unsafe);
            }
            GuardDecision::Accept => panic!("expected UpwardGradSpike"),
        }

        // Sudden downward loss drop.
        match g.inspect_global(&ok_obs(0.12, 2.0)) {
            GuardDecision::Reject(v) => {
                assert_eq!(v.reason, SpikeReason::DownwardLossDrop);
                assert_eq!(v.source, SpikeSource::Loss);
                assert!(v.median.is_some() && v.threshold.is_some());
            }
            GuardDecision::Accept => panic!("expected DownwardLossDrop"),
        }

        // Rejected attempts did not pollute baseline compared to `clean`.
        assert_eq!(g.gradients, clean.gradients);
        assert_eq!(g.losses, clean.losses);
        Ok(())
    }

    /// Scenario: Inspect existing unsafe weights, non-finite candidate moments, excessive
    /// prospective updates, and slow monotonic multi-window component growth.
    /// Guarantees: Unsafe existing parameters set `existing_weights_unsafe = true` with highest
    /// priority, candidate moment/update/jump violations keep `existing_weights_unsafe = false`,
    /// and slow component growth emits a drift warning with hysteresis without rejecting steps.
    #[test]
    fn guard_component_checks_and_slow_drift_monitor() -> Result<()> {
        let cfg = SpikeGuardConfig::default();
        let g = SpikeGuard::new(cfg.clone())?;
        let healthy = ComponentObservation {
            stage: 0,
            component: 0,
            elements: 100,
            before_l2: 10.0,
            after_l2: 10.1,
            max_abs_before: 2.0,
            max_abs_after: 2.05,
            update_l2: 0.1,
            update_max_abs: 0.05,
            moments_finite: true,
        };
        assert_eq!(g.inspect_components(&[healthy]), GuardDecision::Accept);

        let mut bad_moment = healthy;
        bad_moment.moments_finite = false;
        assert!(matches!(
            g.inspect_components(&[bad_moment]),
            GuardDecision::Reject(v) if v.reason == SpikeReason::NonFinite && v.source == SpikeSource::CandidateMoment && !v.existing_weights_unsafe
        ));

        let mut bad_existing = healthy;
        bad_existing.before_l2 = f64::NAN;
        assert!(matches!(
            g.inspect_components(&[bad_moment, bad_existing]),
            GuardDecision::Reject(v) if v.source == SpikeSource::ExistingParameter && v.existing_weights_unsafe
        ));

        let mut big_jump = healthy;
        big_jump.after_l2 = 60.0;
        big_jump.update_l2 = 5.0;
        big_jump.update_max_abs = 0.5;
        assert!(matches!(
            g.inspect_components(&[big_jump]),
            GuardDecision::Reject(v) if v.reason == SpikeReason::ParamNormBlowup && !v.existing_weights_unsafe
        ));

        // Slow drift warning + hysteresis clearing.
        let mut drift = ComponentDriftMonitor::from_config(&cfg)?;
        let mut warned = false;
        for step in 0..8u32 {
            let rms = 1.0 + 0.18 * f64::from(step);
            if drift.observe(0, 2, rms).is_some() {
                warned = true;
            }
        }
        assert!(warned);
        assert!(drift.is_warning_active(0, 2));
        for _ in 0..10 {
            let _ = drift.observe(0, 2, 2.26);
        }
        assert!(!drift.is_warning_active(0, 2));
        assert_eq!(median_slice(&[-f64::MAX, f64::MAX]), 0.0);
        assert!(median_slice(&[f64::MAX, f64::MAX]).is_finite());
        Ok(())
    }
}
