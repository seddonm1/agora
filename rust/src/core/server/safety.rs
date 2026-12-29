//! Companion runtime safety, recovery, quarantine, and Observer component-monitoring
//! options and DTO conversion helpers (ADR 011 §§12–13).
//!
//! Carried alongside [`TrainingConfig`](super::runtime::TrainingConfig) and
//! [`ObserverConfig`](super::observer::ObserverConfig) so existing public struct
//! literals, `RunInputs`, and `RunPlanV1` remain 100% source- and wire-compatible.

use std::time::Duration;

use anyhow::{Result, ensure};

use super::{
    recovery::{RecoveryConfig, WorkerHealth},
    runtime::Participation,
    snapshot::FrozenImage,
};
use crate::{
    core::{
        ComponentNormReport, ComponentObservation, DocumentOccurrenceReport, NonFiniteCode,
        NonFiniteKind, ProvenanceReport, SpikeGuardConfig, SpikeReason, SpikeReasonCode,
        SpikeSource, SpikeSourceCode,
    },
    data::{BatchProvenance, CorpusId, DocumentFilter},
    models::{
        pipeline::Pipeline,
        spec::{ComponentGroup, Digest, ModelSpec, StageId},
    },
    net::protocol::{PeerId, quarantine::QuarantineConfig},
};

/// Maximum number of document occurrence rows emitted in a single
/// [`Progress::RejectedBatchRows`](crate::core::Progress::RejectedBatchRows) event (ADR 011 §12.2).
pub const MAX_PROVENANCE_ROWS_PER_CHUNK: usize = 512;

/// Maximum inline preview rows carried directly on [`ProvenanceReport::preview`].
pub const MAX_PROVENANCE_PREVIEW_ROWS: usize = 64;

/// Operator configuration for runtime Tier 3 recovery from a trusted Observer checkpoint
/// (ADR 011 §9.8 & §13.2).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RecoveryObserverConfig {
    /// Explicitly trusted runtime recovery Observer peer ID (optional if
    /// `trust_serving_organization_observers` is enabled).
    pub peer: Option<PeerId>,
    /// Maximum time allowed for Observer discovery, fetch, and verification within Tier 3.
    pub timeout: Duration,
    /// Optional per-stage minimum applied round floors (`S` entries if supplied).
    pub min_stage_rounds: Option<Vec<u64>>,
    /// Whether bounded receive-only SPARTA pull-only healing is permitted when no eligible
    /// Observer image can be installed.
    pub allow_sparta_fallback: bool,
    /// Explicit opt-in permitting deterministic selection among fresh, serving, non-banned
    /// organization Observers when no explicit `peer` is pinned.
    pub trust_serving_organization_observers: bool,
}

impl Default for RecoveryObserverConfig {
    fn default() -> Self {
        Self {
            peer: None,
            timeout: Duration::from_secs(120),
            min_stage_rounds: None,
            allow_sparta_fallback: true,
            trust_serving_organization_observers: false,
        }
    }
}

impl RecoveryObserverConfig {
    /// Validates timeout bounds and optional per-stage round floor count.
    pub fn validate(&self, stage_count: u16) -> Result<()> {
        ensure!(
            (Duration::from_secs(1)..=Duration::from_secs(86_400)).contains(&self.timeout),
            "recovery_observer.timeout must be 1..=86400 seconds"
        );
        if let Some(floors) = &self.min_stage_rounds {
            ensure!(
                floors.len() == usize::from(stage_count),
                "recovery_observer.min_stage_rounds length {} != stage_count {stage_count}",
                floors.len()
            );
        }
        Ok(())
    }
}

/// CPU-side component parameter norm and drift monitoring settings for Full Observers
/// (ADR 011 §5.4 & §13.2).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ComponentMonitoringConfig {
    /// Enable CPU component norm checks, telemetry, and drift monitoring on frozen images.
    pub enabled: bool,
    /// Number of frozen images in each drift comparison window (`4..=256`).
    pub drift_window: usize,
    /// Ratio threshold triggering `Progress::ComponentDrift` (`> 1.0`, finite).
    pub drift_ratio: f64,
    /// Hard parameter RMS ceiling above which a frozen image is refused for promotion.
    pub max_param_rms: f64,
    /// Hard parameter absolute value ceiling above which a frozen image is refused for promotion.
    pub max_param_abs: f64,
}

impl Default for ComponentMonitoringConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            drift_window: 8,
            drift_ratio: 1.5,
            max_param_rms: 100.0,
            max_param_abs: 1000.0,
        }
    }
}

impl ComponentMonitoringConfig {
    /// Validates monitoring thresholds and bounds.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (4..=256).contains(&self.drift_window),
            "component_monitoring.drift_window must be 4..=256"
        );
        ensure!(
            self.drift_ratio.is_finite() && self.drift_ratio > 1.0 && self.drift_ratio <= 1_000.0,
            "component_monitoring.drift_ratio must be finite and in (1.0, 1000.0]"
        );
        ensure!(
            self.max_param_rms.is_finite() && self.max_param_rms > 0.0,
            "component_monitoring.max_param_rms must be finite and > 0"
        );
        ensure!(
            self.max_param_abs.is_finite() && self.max_param_abs > 0.0,
            "component_monitoring.max_param_abs must be finite and > 0"
        );
        Ok(())
    }
}

/// Observer-side quarantine projection diagnostics configuration (ADR 011 §13.2).
///
/// Observers replicate and retain valid `quarantine/` organization votes regardless of
/// `quarantine_quorum`; this setting controls only local diagnostic projection.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct QuarantineProjectionConfig {
    /// Local projection quorum (`0` or `2..=16`).
    pub quarantine_quorum: usize,
}

impl QuarantineProjectionConfig {
    /// Validates the quorum range.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.quarantine_quorum == 0 || (2..=16).contains(&self.quarantine_quorum),
            "quarantine_quorum must be 0 or in 2..=16"
        );
        Ok(())
    }
}

/// Companion safety, recovery, and document-quarantine options for Trainers (ADR 011 §13.1).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TrainingSafetyOptions {
    /// Optional pre-commit spike guard configuration (`None` or `enabled=false` runs unguarded).
    pub spike_guard: Option<SpikeGuardConfig>,
    /// Optional tiered recovery configuration (defaults applied when `spike_guard` is enabled).
    pub recovery: Option<RecoveryConfig>,
    /// Local and organization document-quarantine policy.
    pub quarantine: QuarantineConfig,
    /// Optional trusted Observer configuration for clustered Tier 3 healing.
    pub recovery_observer: Option<RecoveryObserverConfig>,
}

impl TrainingSafetyOptions {
    /// Returns a validated default guarded profile (equivalent to `--spike-guard`).
    pub fn guarded_default() -> Self {
        Self {
            spike_guard: Some(SpikeGuardConfig::default()),
            recovery: Some(RecoveryConfig::default()),
            quarantine: QuarantineConfig::default(),
            recovery_observer: None,
        }
    }

    /// Returns `true` when pre-commit guarded optimization is active.
    pub fn is_guarded(&self) -> bool {
        self.spike_guard.is_some()
    }

    /// Returns the active [`SpikeGuardConfig`] when guarded mode is enabled.
    pub fn active_guard(&self) -> Option<&SpikeGuardConfig> {
        self.spike_guard.as_ref()
    }

    /// Returns the effective [`RecoveryConfig`] when guarded mode is enabled.
    pub fn effective_recovery(&self) -> RecoveryConfig {
        self.recovery.clone().unwrap_or_default()
    }

    /// Validates all safety, recovery, quarantine, and Observer trust settings before
    /// allocating tensors or opening sockets (ADR 011 §13.3).
    pub fn validate(&self, participation: &Participation, stage_count: u16) -> Result<()> {
        if let Some(g) = &self.spike_guard {
            g.validate()?;
        }
        if let Some(r) = &self.recovery {
            ensure!(
                self.is_guarded(),
                "recovery options require spike_guard to be enabled"
            );
            r.validate()?;
        }
        self.quarantine.validate()?;
        if !self.is_guarded() {
            ensure!(
                !self.quarantine.publish && self.quarantine.quarantine_quorum == 0,
                "quarantine publication and remote quorum require spike_guard to be enabled"
            );
        }
        if matches!(participation, Participation::Solo) {
            ensure!(
                !self.quarantine.publish,
                "quarantine publication is forbidden in Solo mode"
            );
            ensure!(
                self.recovery_observer.is_none(),
                "recovery_observer is forbidden in Solo mode"
            );
        }
        if let Some(ro) = &self.recovery_observer {
            ensure!(
                self.is_guarded(),
                "recovery_observer requires spike_guard to be enabled"
            );
            ro.validate(stage_count)?;
        }
        Ok(())
    }
}

/// Companion component-monitoring and quarantine-projection options for Full Observers
/// (ADR 011 §13.1).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ObserverSafetyOptions {
    /// Optional CPU component parameter norm and drift monitoring settings.
    pub component_monitoring: Option<ComponentMonitoringConfig>,
    /// Local quarantine projection settings (does not affect 6-prefix replication).
    pub quarantine: QuarantineProjectionConfig,
}

impl ObserverSafetyOptions {
    /// Validates Observer safety options before startup.
    pub fn validate(&self) -> Result<()> {
        if let Some(cm) = &self.component_monitoring {
            cm.validate()?;
        }
        self.quarantine.validate()?;
        Ok(())
    }
}

/// Converts a pure [`SpikeReason`] into its serializable [`SpikeReasonCode`].
pub fn spike_reason_code(reason: SpikeReason) -> SpikeReasonCode {
    SpikeReasonCode::from(reason)
}

/// Converts a pure [`SpikeSource`] into its serializable [`SpikeSourceCode`].
pub fn spike_source_code(source: SpikeSource) -> SpikeSourceCode {
    SpikeSourceCode::from(source)
}

/// Converts a pure [`NonFiniteKind`] into its serializable [`NonFiniteCode`].
pub fn non_finite_code(kind: NonFiniteKind) -> NonFiniteCode {
    NonFiniteCode::from(kind)
}

/// Formats a [`WorkerHealth`] label for diagnostics.
pub fn health_label(health: WorkerHealth) -> &'static str {
    match health {
        WorkerHealth::Healthy => "healthy",
        WorkerHealth::Stabilizing => "stabilizing",
        WorkerHealth::Quiescing => "quiescing",
        WorkerHealth::Healing => "healing",
        WorkerHealth::Verifying => "verifying",
        WorkerHealth::FailedClosed => "failed_closed",
    }
}

/// Builds the summary [`ProvenanceReport`] plus bounded `<= 512`-row chunks for
/// [`Progress::RejectedBatchRows`](crate::core::Progress::RejectedBatchRows) without silently
/// truncating any contributing physical row (ADR 011 §12.2).
pub fn build_provenance_report(
    provenance: &BatchProvenance,
    filter: &DocumentFilter,
    microbatch_range: Option<(u32, u32)>,
) -> (ProvenanceReport, Vec<Vec<DocumentOccurrenceReport>>) {
    let runs = provenance.runs();
    let mut all_rows = Vec::with_capacity(runs.len());
    let mut prev_end = 0u32;
    for r in runs {
        let token_start = prev_end;
        let token_end = r.end;
        prev_end = r.end;
        if let Some((lo, hi)) = microbatch_range
            && (token_end <= lo || token_start >= hi)
        {
            continue;
        }
        if let Ok(occ) = provenance.resolve_run(r) {
            all_rows.push(DocumentOccurrenceReport {
                shard_idx: occ.document.shard_idx,
                physical_row: occ.document.physical_row,
                epoch: occ.epoch,
                token_start,
                token_end,
            });
        }
    }
    let distinct = provenance.distinct_documents().len();
    let preview = all_rows
        .iter()
        .take(MAX_PROVENANCE_PREVIEW_ROWS)
        .copied()
        .collect();
    let report = ProvenanceReport {
        corpus_id: provenance.corpus_id(),
        filter_digest: filter.digest,
        provenance_digest: provenance.digest(),
        total_runs: u32::try_from(all_rows.len()).unwrap_or(u32::MAX),
        distinct_documents: u32::try_from(distinct).unwrap_or(u32::MAX),
        preview,
    };
    let chunks: Vec<Vec<DocumentOccurrenceReport>> = all_rows
        .chunks(MAX_PROVENANCE_ROWS_PER_CHUNK)
        .map(<[DocumentOccurrenceReport]>::to_vec)
        .collect();
    (report, chunks)
}

/// Returns `true` when `(reason, source)` implicates training data rows for local quarantine
/// (ADR 011 §10.2).
pub fn is_data_attributable_violation(reason: SpikeReason, source: SpikeSource) -> bool {
    match source {
        SpikeSource::Loss | SpikeSource::Gradient | SpikeSource::GlobalGradNorm => matches!(
            reason,
            SpikeReason::UpwardGradSpike | SpikeReason::DownwardLossDrop | SpikeReason::NonFinite
        ),
        SpikeSource::ExistingParameter
        | SpikeSource::CandidateParameter
        | SpikeSource::CandidateMoment
        | SpikeSource::CandidateUpdate => false,
    }
}

/// Returns `true` when `(reason, source)` is eligible for optional network quarantine vote
/// publication (ADR 011 §10.5 — strictly finite upward grad spike or sudden downward loss drop).
pub fn is_publishable_quarantine_violation(reason: SpikeReason, source: SpikeSource) -> bool {
    matches!(
        (reason, source),
        (SpikeReason::UpwardGradSpike, SpikeSource::GlobalGradNorm)
            | (SpikeReason::DownwardLossDrop, SpikeSource::Loss)
    )
}

/// Precomputes validated [`ComponentGroup`] lists for every stage in `pipeline` once
/// before moving `model` into the dedicated owner thread.
pub fn collect_pipeline_component_groups<M: ModelSpec>(
    model: &M,
    pipeline: &Pipeline,
) -> Result<Vec<Vec<ComponentGroup>>> {
    let mut out = Vec::with_capacity(usize::from(pipeline.stage_count()));
    for sid in 0..pipeline.stage_count() {
        let desc = pipeline.stage(sid)?;
        out.push(model.component_groups(desc)?);
    }
    Ok(out)
}

/// Evaluates CPU-side per-component parameter RMS, max-abs, and finiteness over a
/// [`FrozenImage`] using precomputed per-stage [`ComponentGroup`]s (ADR 011 §5.4).
///
/// Returns `(per_stage_observations, flat_norm_reports, first_violation_msg)`.
#[allow(clippy::type_complexity)]
pub(crate) fn inspect_frozen_image_components(
    stage_groups: &[Vec<ComponentGroup>],
    img: &FrozenImage,
    cfg: &ComponentMonitoringConfig,
) -> Result<(
    Vec<(StageId, Vec<ComponentObservation>)>,
    Vec<ComponentNormReport>,
    Option<String>,
)> {
    let mut per_stage = Vec::with_capacity(img.stages.len());
    let mut reports = Vec::new();
    let mut unsafe_reason: Option<String> = None;

    for frozen in &img.stages {
        let desc = img.identity.pipeline.stage(frozen.id)?;
        let groups = stage_groups
            .get(usize::from(frozen.id))
            .ok_or_else(|| anyhow::anyhow!("missing component groups for stage {}", frozen.id))?;
        let mut param_spans: Vec<(usize, usize)> = Vec::with_capacity(desc.parameters.len());
        let mut offset = 0usize;
        for p in &desc.parameters {
            let n = p.numel()?;
            ensure!(
                offset + n <= frozen.values.len(),
                "frozen stage {} shorter than descriptor parameters",
                frozen.id
            );
            param_spans.push((offset, offset + n));
            offset += n;
        }
        ensure!(
            offset == frozen.values.len(),
            "frozen stage {} length {} != descriptor elements {offset}",
            frozen.id,
            frozen.values.len()
        );

        let mut stage_obs = Vec::with_capacity(groups.len());
        for (ci, g) in groups.iter().enumerate() {
            let mut sum_sq = 0.0f64;
            let mut max_abs = 0.0f64;
            let mut total_elems = 0usize;
            let mut nf: Option<NonFiniteKind> = None;
            for &pidx in &g.parameter_indices {
                let &(lo, hi) = param_spans
                    .get(pidx)
                    .ok_or_else(|| anyhow::anyhow!("missing param index {pidx} in frozen stage"))?;
                for &v in &frozen.values[lo..hi] {
                    let vf = f64::from(v);
                    if !vf.is_finite() {
                        if nf.is_none() {
                            nf = NonFiniteKind::classify(vf).or(Some(NonFiniteKind::Nan));
                        }
                    } else {
                        sum_sq += vf * vf;
                        let a = vf.abs();
                        if a > max_abs {
                            max_abs = a;
                        }
                    }
                    total_elems += 1;
                }
            }
            let l2 = if nf.is_some() {
                f64::NAN
            } else {
                sum_sq.sqrt()
            };
            let rms = if nf.is_some() {
                f64::NAN
            } else if total_elems > 0 {
                (sum_sq / total_elems as f64).sqrt()
            } else {
                0.0
            };

            if unsafe_reason.is_none() {
                if let Some(kind) = nf {
                    unsafe_reason = Some(format!(
                        "stage {} component {} contains non-finite value ({kind:?})",
                        frozen.id, g.name
                    ));
                } else if rms > cfg.max_param_rms {
                    unsafe_reason = Some(format!(
                        "stage {} component {} param RMS {:.4} exceeds limit {:.4}",
                        frozen.id, g.name, rms, cfg.max_param_rms
                    ));
                } else if max_abs > cfg.max_param_abs {
                    unsafe_reason = Some(format!(
                        "stage {} component {} max abs {:.4} exceeds limit {:.4}",
                        frozen.id, g.name, max_abs, cfg.max_param_abs
                    ));
                }
            }

            reports.push(ComponentNormReport {
                stage: frozen.id,
                component: g.name.clone(),
                elements: total_elems as u64,
                rms,
                max_abs,
            });
            stage_obs.push(ComponentObservation {
                stage: frozen.id,
                component: u16::try_from(ci).unwrap_or(u16::MAX),
                elements: total_elems as u64,
                before_l2: l2,
                after_l2: l2,
                max_abs_before: max_abs,
                max_abs_after: max_abs,
                update_l2: 0.0,
                update_max_abs: 0.0,
                moments_finite: nf.is_none(),
            });
        }
        per_stage.push((frozen.id, stage_obs));
    }

    Ok((per_stage, reports, unsafe_reason))
}

/// Computes a deterministic digest of `(corpus_id, filter_digest)` for diagnostics.
#[allow(dead_code)]
pub(crate) fn corpus_filter_digest(corpus_id: CorpusId, filter_digest: Digest) -> Digest {
    let mut h = blake3::Hasher::new();
    h.update(b"agora-corpus-filter-v1")
        .update(&corpus_id)
        .update(&filter_digest);
    *h.finalize().as_bytes()
}
