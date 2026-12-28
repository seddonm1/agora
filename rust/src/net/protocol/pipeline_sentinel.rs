//! Pure Sans-I/O SENTINEL anomaly gating for `agora/pipeline/1` activations and cut gradients.
//!
//! Implements ADR 008 §9:
//! - Hard safety envelope active in all modes (`Off`, `Monitor`, `Enforce`) and from the very
//!   first sample: all scalars finite, `max(|z|) <= 2^20`, `rms(z) <= 2^16`, per-token mean CE
//!   in `[0, 2^20]`.
//! - Adaptive EMA + IQR + MAD screening over `[log2(r+e), log2(a+e), log2(1+v), u]` with
//!   base distribution for `[x0, x1]` and scale-bucketed shape histories for `[x2, x3]`.
//! - Strict separation between local adaptive suspicion (rejects & cools down, NEVER casts an
//!   org ban vote) and attributable complete objective protocol violations (`strikes_to_accuse`
//!   distinct offending attempts -> signed [`Accusation`] with [`FaultKind::MalformedPayload`]).

use std::collections::{BTreeMap, VecDeque};

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use super::sentinel::{Accusation, FaultKind, SentinelConfig, SentinelMode};
use super::{MAX_PEERS, PeerId, RunId};
use crate::models::spec::{Digest, StageId};

/// Hard scalar absolute ceiling `2^20` (`1,048,576.0`).
pub const HARD_ABS_CEILING: f64 = 1_048_576.0;
/// Hard RMS ceiling `2^16` (`65,536.0`).
pub const HARD_RMS_CEILING: f64 = 65_536.0;
/// Hard per-token mean cross-entropy ceiling `2^20`.
pub const HARD_CE_CEILING: f64 = 1_048_576.0;
/// Small floor `e = 2^-40` preventing `log2(0)` and zero-division.
const EPS: f64 = 9.094_947_017_729_282e-13; // 2^-40
/// Additive safety margins `[4, 4, 2, 0.5]` for `[x0, x1, x2, x3]`.
const MARGINS: [f64; 4] = [4.0, 4.0, 2.0, 0.5];
/// MAD-to-sigma Gaussian consistency factor.
const MAD_SCALE: f64 = 1.4826;
/// Maximum retained distinct population keys per endpoint.
pub const MAX_POPULATIONS: usize = 128;
/// Maximum retained scale buckets per population.
pub const MAX_SHAPE_BUCKETS: usize = 8;
/// Maximum retained strike records (`2 * MAX_PEERS`).
pub const MAX_STRIKE_KEYS: usize = 2 * MAX_PEERS;
/// Bit flag marking pipeline evidence chunks in [`Accusation::chunk`].
pub const PIPELINE_CHUNK_FLAG: u32 = 0x8000_0000;
/// Microbatch sentinel value for step-level control violations.
pub const CONTROL_VIOLATION_ITEM: u16 = u16::MAX;

/// Direction of a cut tensor crossing boundary `k -> k+1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CutDirection {
    /// Forward activation (`stage k -> stage k+1`).
    Forward = 0,
    /// Backward cut gradient (`stage k+1 -> stage k`).
    Backward = 1,
}

impl CutDirection {
    /// Wire byte ordinal (`0` for Forward, `1` for Backward).
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Forward => 0,
            Self::Backward => 1,
        }
    }
}

/// Population key isolating pipeline SENTINEL baselines by run, boundary, direction, and shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CutPopulationKey {
    /// Run digest.
    pub run_id: RunId,
    /// Pipeline digest.
    pub pipeline_digest: Digest,
    /// Left stage `k` of boundary `k -> k+1`.
    pub boundary: StageId,
    /// Forward activation or backward cut gradient.
    pub direction: CutDirection,
    /// Microbatch rows `b`.
    pub rows: u16,
    /// Sequence length `T`.
    pub time: u32,
    /// Cut hidden width `H`.
    pub width: u32,
    /// Full batch normalization token count `N = B * T`.
    pub norm_tokens: u64,
}

/// Streaming single-pass `f64` statistics accumulator over decoded FP32 cut scalars.
///
/// For `CutDirection::Backward`, scales each scalar by `norm_tokens` (`z = N * dHidden`)
/// to remove the known CE denominator without modifying the tensor used for VJP.
#[derive(Clone, Debug)]
pub struct CutStatsAccumulator {
    direction: CutDirection,
    scale: f64,
    count: u64,
    sum: f64,
    sum_sq: f64,
    max_abs: f64,
    non_finite: bool,
}

impl CutStatsAccumulator {
    /// Starts a fresh streaming accumulator for one tensor.
    pub fn new(direction: CutDirection, norm_tokens: u64) -> Self {
        let scale = match direction {
            CutDirection::Forward => 1.0,
            CutDirection::Backward => norm_tokens as f64,
        };
        Self {
            direction,
            scale,
            count: 0,
            sum: 0.0,
            sum_sq: 0.0,
            max_abs: 0.0,
            non_finite: false,
        }
    }

    /// Feeds one decoded FP32 block into the streaming accumulator.
    ///
    /// Sets `non_finite = true` if any scalar or scaled value is NaN/Inf.
    pub fn update(&mut self, values: &[f32]) {
        for &raw in values {
            if !raw.is_finite() {
                self.non_finite = true;
                return;
            }
            let z = f64::from(raw) * self.scale;
            if !z.is_finite() {
                self.non_finite = true;
                return;
            }
            let az = z.abs();
            if az > self.max_abs {
                self.max_abs = az;
            }
            self.sum += z;
            self.sum_sq += z * z;
            self.count = self.count.saturating_add(1);
            if !self.sum.is_finite() || !self.sum_sq.is_finite() {
                self.non_finite = true;
                return;
            }
        }
    }

    /// Finalizes the streaming pass into a [`CutFeatures`] vector, returning `Err` if empty
    /// or non-finite.
    pub fn finish(&self) -> Result<CutFeatures> {
        ensure!(!self.non_finite, "non-finite scalar or intermediate in cut");
        ensure!(self.count > 0, "empty cut tensor");
        let p = self.count as f64;
        let rms = (self.sum_sq / p).sqrt();
        let max_abs = self.max_abs;
        let denom = rms + EPS;
        let u = (self.sum / p).abs() / denom;
        let v = max_abs / denom;
        let x0 = (rms + EPS).log2();
        let x1 = (max_abs + EPS).log2();
        let x2 = (1.0 + v).log2();
        let x3 = u;
        ensure!(
            rms.is_finite()
                && max_abs.is_finite()
                && x0.is_finite()
                && x1.is_finite()
                && x2.is_finite()
                && x3.is_finite(),
            "non-finite derived cut features"
        );
        Ok(CutFeatures {
            direction: self.direction,
            rms,
            max_abs,
            features: [x0, x1, x2, x3],
        })
    }
}

/// Summary features computed from one complete cut tensor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CutFeatures {
    /// Cut direction.
    pub direction: CutDirection,
    /// Root mean square `r`.
    pub rms: f64,
    /// Maximum absolute magnitude `a`.
    pub max_abs: f64,
    /// Four-coordinate vector `[log2(r+e), log2(a+e), log2(1+v), u]`.
    pub features: [f64; 4],
}

impl CutFeatures {
    /// Checks the shared hard safety envelope (`a <= 2^20`, `r <= 2^16`).
    pub fn within_hard_envelope(&self) -> bool {
        self.rms.is_finite()
            && self.max_abs.is_finite()
            && self.max_abs <= HARD_ABS_CEILING
            && self.rms <= HARD_RMS_CEILING
            && self.features.iter().all(|v| v.is_finite())
    }
}

/// Validates a per-token mean cross-entropy value against the hard safety envelope `[0, 2^20]`.
pub fn check_ce_envelope(mean_ce: f64) -> Result<()> {
    ensure!(
        mean_ce.is_finite() && (0.0..=HARD_CE_CEILING).contains(&mean_ce),
        "per-token mean CE {mean_ce} violates hard safety envelope [0, {HARD_CE_CEILING}]"
    );
    Ok(())
}

/// Result of screening one complete cut tensor through [`PipelineSentinel`].
#[derive(Clone, Debug, PartialEq)]
pub struct PipelineGateDecision {
    /// Whether the caller may pass this cut to the owner.
    pub accept: bool,
    /// Whether a hard safety envelope violation occurred (attributable objective fault).
    pub hard_violation: bool,
    /// Whether an adaptive statistical excursion occurred (local rejection only in `Enforce`).
    pub adaptive_flagged: bool,
    /// If non-`None`, an attributable objective fault reached `strikes_to_accuse` and should
    /// emit an org ban vote [`Accusation`] over the organization transport.
    pub accusation: Option<Accusation>,
    /// Computed cut features (when finite).
    pub features: Option<CutFeatures>,
}

/// Frozen snapshot of one population's adaptive thresholds taken at `BeginAttempt`.
#[derive(Clone, Debug, Default)]
pub struct FrozenThresholds {
    /// Thresholds for `[x0, x1, x2, x3]`; `None` means that coordinate is still in warmup.
    pub bounds: [Option<f64>; 4],
}

#[derive(Clone, Debug)]
struct CoordHistory {
    ema: Option<f64>,
    values: VecDeque<f64>,
}

impl CoordHistory {
    fn new(cap: usize) -> Self {
        Self {
            ema: None,
            values: VecDeque::with_capacity(cap),
        }
    }

    fn record(&mut self, value: f64, cfg: &SentinelConfig) {
        let alpha = f64::from(cfg.ema_alpha);
        self.ema = Some(match self.ema {
            Some(prev) => prev * (1.0 - alpha) + value * alpha,
            None => value,
        });
        if self.values.len() == cfg.window_size {
            self.values.pop_front();
        }
        self.values.push_back(value);
    }

    fn median(&self) -> Option<f64> {
        if self.values.is_empty() {
            return None;
        }
        let mut sorted: Vec<f64> = self.values.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        Some(sorted[sorted.len() / 2])
    }

    fn threshold(&self, cfg: &SentinelConfig, margin: f64) -> Option<f64> {
        if self.values.len() < cfg.min_warmup {
            return None;
        }
        let mut sorted: Vec<f64> = self.values.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        let median = sorted[n / 2];
        let q1 = sorted[n / 4];
        let q3 = sorted[(3 * n) / 4];
        let iqr = (q3 - q1).max(0.0);

        let mut abs_dev: Vec<f64> = sorted.iter().map(|&v| (v - median).abs()).collect();
        abs_dev.sort_by(f64::total_cmp);
        let mad = abs_dev[n / 2];

        let k = f64::from(cfg.iqr_k);
        let ema = self.ema.unwrap_or(median);
        let b1 = q3 + k * iqr;
        let b2 = median + MAD_SCALE * k * mad;
        let b3 = ema + margin;
        let b4 = median + margin;
        Some(b1.max(b2).max(b3).max(b4))
    }
}

#[derive(Clone, Debug)]
struct ShapeBucket {
    coords: [CoordHistory; 2], // x2, x3
    last_used: u64,
}

impl ShapeBucket {
    fn new(cap: usize, tick: u64) -> Self {
        Self {
            coords: [CoordHistory::new(cap), CoordHistory::new(cap)],
            last_used: tick,
        }
    }
}

/// Bucket identifier for shape histories (`None` = zero-RMS reference class, `Some(b)` = `floor(median(x0))`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ScaleBucket {
    Zero,
    Log2(i32),
}

#[derive(Clone, Debug)]
struct PopulationState {
    base: [CoordHistory; 2], // x0, x1
    /// Parallel history of whether each recorded reference cut had exact zero RMS (P2-6).
    zero_rms: VecDeque<bool>,
    shapes: BTreeMap<ScaleBucket, ShapeBucket>,
    last_used: u64,
}

impl PopulationState {
    fn new(cap: usize, tick: u64) -> Self {
        Self {
            base: [CoordHistory::new(cap), CoordHistory::new(cap)],
            zero_rms: VecDeque::with_capacity(cap),
            shapes: BTreeMap::new(),
            last_used: tick,
        }
    }

    fn current_bucket(&self) -> ScaleBucket {
        if self.zero_rms.is_empty() || self.zero_rms.iter().all(|&z| z) {
            return ScaleBucket::Zero;
        }
        match self.base[0].median() {
            None => ScaleBucket::Zero,
            Some(m) => ScaleBucket::Log2(m.floor() as i32),
        }
    }

    fn freeze(&self, cfg: &SentinelConfig) -> FrozenThresholds {
        let bucket = self.current_bucket();
        let t0 = self.base[0].threshold(cfg, MARGINS[0]);
        let t1 = self.base[1].threshold(cfg, MARGINS[1]);
        let (t2, t3) = match self.shapes.get(&bucket) {
            Some(sb) => (
                sb.coords[0].threshold(cfg, MARGINS[2]),
                sb.coords[1].threshold(cfg, MARGINS[3]),
            ),
            None => (None, None),
        };
        FrozenThresholds {
            bounds: [t0, t1, t2, t3],
        }
    }

    fn record(&mut self, features: [f64; 4], is_zero: bool, cfg: &SentinelConfig, tick: u64) {
        self.last_used = tick;
        let bucket = self.current_bucket();
        self.base[0].record(features[0], cfg);
        self.base[1].record(features[1], cfg);
        if self.zero_rms.len() == cfg.window_size {
            self.zero_rms.pop_front();
        }
        self.zero_rms.push_back(is_zero);
        if !self.shapes.contains_key(&bucket)
            && self.shapes.len() >= MAX_SHAPE_BUCKETS
            && let Some(victim) = self
                .shapes
                .iter()
                .min_by(|(ka, va), (kb, vb)| va.last_used.cmp(&vb.last_used).then(ka.cmp(kb)))
                .map(|(k, _)| *k)
        {
            self.shapes.remove(&victim);
        }
        let sb = self
            .shapes
            .entry(bucket)
            .or_insert_with(|| ShapeBucket::new(cfg.window_size, tick));
        sb.last_used = tick;
        sb.coords[0].record(features[2], cfg);
        sb.coords[1].record(features[3], cfg);
    }
}

/// Key tracking per-peer strikes and adaptive suspicion separately per direction and boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct StrikeKey {
    peer: PeerId,
    boundary: StageId,
    direction: CutDirection,
}

#[derive(Clone, Copy, Debug)]
struct StrikeEntry {
    count: u32,
    last_attempt: Digest,
    last_tick: u64,
}

/// One staged unflagged sample held until the attempt commits locally.
#[derive(Clone, Copy, Debug)]
pub struct PendingCutSample {
    /// Microbatch index `i`.
    pub item: u16,
    /// Population key.
    pub population: CutPopulationKey,
    /// Authenticated peer that sent this cut.
    pub peer: PeerId,
    /// Computed features.
    pub features: [f64; 4],
    /// Whether this cut had exact zero RMS (P2-6).
    pub is_zero: bool,
}

/// Telemetry counters exposed by [`PipelineSentinel`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineSentinelMetrics {
    /// Forward cuts flagged in `Monitor` mode.
    pub monitored_forward: u64,
    /// Backward cuts flagged in `Monitor` mode.
    pub monitored_backward: u64,
    /// Forward cuts rejected (hard or adaptive).
    pub rejected_forward: u64,
    /// Backward cuts rejected (hard or adaptive).
    pub rejected_backward: u64,
    /// Attributable objective strikes recorded.
    pub objective_strikes: u64,
    /// Signed org accusations emitted.
    pub accusations_emitted: u64,
}

/// Pure Sans-I/O pipeline SENTINEL gate for one endpoint.
#[derive(Clone, Debug)]
pub struct PipelineSentinel {
    cfg: SentinelConfig,
    local_peer: PeerId,
    populations: BTreeMap<CutPopulationKey, PopulationState>,
    objective_strikes: BTreeMap<StrikeKey, StrikeEntry>,
    adaptive_suspicion: BTreeMap<StrikeKey, StrikeEntry>,
    incident_seq: u64,
    tick: u64,
    metrics: PipelineSentinelMetrics,
}

impl PipelineSentinel {
    /// Creates a new validated pipeline SENTINEL gate for `local_peer`.
    pub fn new(cfg: SentinelConfig, local_peer: PeerId) -> Result<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            local_peer,
            populations: BTreeMap::new(),
            objective_strikes: BTreeMap::new(),
            adaptive_suspicion: BTreeMap::new(),
            incident_seq: 0,
            tick: 0,
            metrics: PipelineSentinelMetrics::default(),
        })
    }

    /// Returns the active [`SentinelConfig`].
    pub const fn config(&self) -> SentinelConfig {
        self.cfg
    }

    /// Returns current telemetry counters.
    pub const fn metrics(&self) -> PipelineSentinelMetrics {
        self.metrics
    }

    /// Freezes the current adaptive threshold snapshot for `key` at `BeginAttempt`.
    pub fn freeze_thresholds(&self, key: CutPopulationKey) -> FrozenThresholds {
        self.populations
            .get(&key)
            .map(|p| p.freeze(&self.cfg))
            .unwrap_or_default()
    }

    /// Screens one complete cut tensor (after full wire framing & trailer digest verification).
    ///
    /// - Hard violations (non-finite or outside `[a <= 2^20, r <= 2^16]`) ALWAYS reject in all
    ///   modes and count toward attributable objective strikes (emitting an [`Accusation`] at
    ///   `strikes_to_accuse` distinct attempts when mode is `Enforce`).
    /// - Adaptive excursions reject only in `Enforce`, count in `Monitor`, and NEVER emit an org
    ///   accusation.
    #[allow(clippy::too_many_arguments)]
    pub fn screen_cut(
        &mut self,
        population: CutPopulationKey,
        remote: PeerId,
        edge: Digest,
        attempt_tag: Digest,
        item: u16,
        frozen: &FrozenThresholds,
        features_res: Result<CutFeatures>,
    ) -> PipelineGateDecision {
        let dir = population.direction;
        let Ok(features) = features_res else {
            // Non-finite complete verified tensor -> objective violation.
            return self.handle_objective_violation(
                population.run_id,
                population.boundary,
                dir,
                remote,
                edge,
                attempt_tag,
                item,
                0.0,
                0.0,
            );
        };

        if !features.within_hard_envelope() {
            let (score, threshold) = if features.max_abs > HARD_ABS_CEILING {
                (features.max_abs, HARD_ABS_CEILING)
            } else {
                (features.rms, HARD_RMS_CEILING)
            };
            let mut dec = self.handle_objective_violation(
                population.run_id,
                population.boundary,
                dir,
                remote,
                edge,
                attempt_tag,
                item,
                score,
                threshold,
            );
            dec.features = Some(features);
            return dec;
        }

        if self.cfg.mode == SentinelMode::Off {
            return PipelineGateDecision {
                accept: true,
                hard_violation: false,
                adaptive_flagged: false,
                accusation: None,
                features: Some(features),
            };
        }

        let mut adaptive_flagged = false;
        for (idx, bound) in frozen.bounds.iter().enumerate() {
            if let Some(limit) = bound
                && features.features[idx] > *limit
            {
                adaptive_flagged = true;
                break;
            }
        }

        if !adaptive_flagged {
            return PipelineGateDecision {
                accept: true,
                hard_violation: false,
                adaptive_flagged: false,
                accusation: None,
                features: Some(features),
            };
        }

        match self.cfg.mode {
            SentinelMode::Off => unreachable!(),
            SentinelMode::Monitor => {
                match dir {
                    CutDirection::Forward => self.metrics.monitored_forward += 1,
                    CutDirection::Backward => self.metrics.monitored_backward += 1,
                }
                PipelineGateDecision {
                    accept: true,
                    hard_violation: false,
                    adaptive_flagged: true,
                    accusation: None,
                    features: Some(features),
                }
            }
            SentinelMode::Enforce => {
                match dir {
                    CutDirection::Forward => self.metrics.rejected_forward += 1,
                    CutDirection::Backward => self.metrics.rejected_backward += 1,
                }
                self.bump_counter(
                    true,
                    StrikeKey {
                        peer: remote,
                        boundary: population.boundary,
                        direction: dir,
                    },
                    attempt_tag,
                );
                PipelineGateDecision {
                    accept: false,
                    hard_violation: false,
                    adaptive_flagged: true,
                    accusation: None, // Adaptive variation alone NEVER votes!
                    features: Some(features),
                }
            }
        }
    }

    /// Records an attributable, complete protocol violation on a canonical authenticated control
    /// (e.g., impossible fixed shape, out-of-range label ID, invalid summary/CE envelope).
    ///
    /// Returns an [`Accusation`] once `remote` reaches `strikes_to_accuse` distinct attempts in
    /// `Enforce` mode (and never in `Off` or `Monitor`, and never against self).
    #[allow(clippy::too_many_arguments)]
    pub fn record_protocol_violation(
        &mut self,
        run_id: RunId,
        boundary: StageId,
        direction: CutDirection,
        remote: PeerId,
        edge: Digest,
        attempt_tag: Digest,
        item: u16,
    ) -> Option<Accusation> {
        self.handle_objective_violation(
            run_id,
            boundary,
            direction,
            remote,
            edge,
            attempt_tag,
            item,
            0.0,
            0.0,
        )
        .accusation
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_objective_violation(
        &mut self,
        run_id: RunId,
        boundary: StageId,
        direction: CutDirection,
        remote: PeerId,
        edge: Digest,
        attempt_tag: Digest,
        item: u16,
        score: f64,
        threshold: f64,
    ) -> PipelineGateDecision {
        match direction {
            CutDirection::Forward => self.metrics.rejected_forward += 1,
            CutDirection::Backward => self.metrics.rejected_backward += 1,
        }
        let key = StrikeKey {
            peer: remote,
            boundary,
            direction,
        };
        let strikes = self.bump_counter(false, key, attempt_tag);
        let accusation = if self.cfg.mode == SentinelMode::Enforce
            && remote != self.local_peer
            && strikes >= self.cfg.strikes_to_accuse
        {
            self.incident_seq = self.incident_seq.saturating_add(1).max(1);
            self.metrics.accusations_emitted += 1;
            Some(build_pipeline_accusation(
                self.local_peer,
                remote,
                run_id,
                boundary,
                direction,
                edge,
                item,
                self.incident_seq,
                score,
                threshold,
            ))
        } else {
            None
        };
        PipelineGateDecision {
            accept: false,
            hard_violation: true,
            adaptive_flagged: false,
            accusation,
            features: None,
        }
    }

    /// Commits unflagged samples from a completely verified, locally committed attempt in
    /// canonical `(item, boundary, direction, peer)` order and decays clean-peer strike counters.
    pub fn commit_clean_attempt(
        &mut self,
        mut samples: Vec<PendingCutSample>,
        clean_peers: &[(PeerId, StageId, CutDirection)],
    ) {
        samples.sort_by(|a, b| {
            a.item
                .cmp(&b.item)
                .then(a.population.boundary.cmp(&b.population.boundary))
                .then(a.population.direction.cmp(&b.population.direction))
                .then(a.peer.cmp(&b.peer))
        });
        for s in samples {
            self.tick = self.tick.saturating_add(1);
            let tick = self.tick;
            if !self.populations.contains_key(&s.population)
                && self.populations.len() >= MAX_POPULATIONS
                && let Some(victim) = self
                    .populations
                    .iter()
                    .min_by(|(ka, va), (kb, vb)| va.last_used.cmp(&vb.last_used).then(ka.cmp(kb)))
                    .map(|(k, _)| *k)
            {
                self.populations.remove(&victim);
            }
            let pop = self
                .populations
                .entry(s.population)
                .or_insert_with(|| PopulationState::new(self.cfg.window_size, tick));
            pop.record(s.features, s.is_zero, &self.cfg, tick);
        }

        for &(peer, boundary, direction) in clean_peers {
            let key = StrikeKey {
                peer,
                boundary,
                direction,
            };
            decay_entry(&mut self.objective_strikes, key);
            decay_entry(&mut self.adaptive_suspicion, key);
        }
    }

    fn bump_counter(&mut self, adaptive: bool, key: StrikeKey, attempt_tag: Digest) -> u32 {
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;
        let cap = self.cfg.strikes_to_accuse.max(1);
        let map = if adaptive {
            &mut self.adaptive_suspicion
        } else {
            &mut self.objective_strikes
        };
        if let Some(entry) = map.get_mut(&key) {
            if entry.last_attempt == attempt_tag {
                // At most one strike per (peer, boundary, direction, distinct attempt).
                return entry.count;
            }
            entry.count = entry.count.saturating_add(1).min(cap);
            entry.last_attempt = attempt_tag;
            entry.last_tick = tick;
            if !adaptive {
                self.metrics.objective_strikes += 1;
            }
            return entry.count;
        }
        if map.len() >= MAX_STRIKE_KEYS
            && let Some(victim) = map
                .iter()
                .min_by(|(ka, ea), (kb, eb)| ea.last_tick.cmp(&eb.last_tick).then(ka.cmp(kb)))
                .map(|(k, _)| *k)
        {
            map.remove(&victim);
        }
        map.insert(
            key,
            StrikeEntry {
                count: 1,
                last_attempt: attempt_tag,
                last_tick: tick,
            },
        );
        if !adaptive {
            self.metrics.objective_strikes += 1;
        }
        1
    }
}

fn decay_entry(map: &mut BTreeMap<StrikeKey, StrikeEntry>, key: StrikeKey) {
    if let Some(entry) = map.get_mut(&key) {
        entry.count = entry.count.saturating_sub(1);
        if entry.count == 0 {
            map.remove(&key);
        }
    }
}

fn clamp_wire_f32(v: f64) -> f32 {
    if !v.is_finite() || v <= 0.0 {
        0.0
    } else if v >= f64::from(f32::MAX) {
        f32::MAX
    } else {
        v as f32
    }
}

/// Builds a Slice 2C-compatible [`Accusation`] carrying ADR 008 §9 pipeline evidence fields.
#[allow(clippy::too_many_arguments)]
pub fn build_pipeline_accusation(
    accuser: PeerId,
    target: PeerId,
    run_id: RunId,
    boundary: StageId,
    direction: CutDirection,
    edge: Digest,
    item: u16,
    incident_seq: u64,
    score: f64,
    threshold: f64,
) -> Accusation {
    let mut h = blake3::Hasher::new();
    h.update(b"agora-pipeline-v1/incident\0");
    h.update(&edge);
    h.update(&item.to_le_bytes());
    h.update(&[direction.as_u8()]);
    let digest = h.finalize();
    let group_id: [u8; 16] = digest.as_bytes()[0..16].try_into().unwrap();
    let chunk = PIPELINE_CHUNK_FLAG | (u32::from(direction.as_u8()) << 16) | u32::from(item);
    Accusation {
        accuser,
        target,
        run_id,
        stage_id: boundary,
        round: incident_seq.max(1),
        group_id,
        chunk,
        kind: FaultKind::MalformedPayload,
        score: clamp_wire_f32(score),
        threshold: clamp_wire_f32(threshold),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_pop(dir: CutDirection) -> CutPopulationKey {
        CutPopulationKey {
            run_id: [1; 32],
            pipeline_digest: [2; 32],
            boundary: 0,
            direction: dir,
            rows: 2,
            time: 4,
            width: 8,
            norm_tokens: 16,
        }
    }

    #[test]
    fn hard_envelope_rejects_and_accuses_after_two_distinct_attempts() -> Result<()> {
        let cfg = SentinelConfig::default();
        let mut gate = PipelineSentinel::new(cfg, [1; 32])?;
        let pop = sample_pop(CutDirection::Backward);
        let frozen = gate.freeze_thresholds(pop);
        let peer = [2; 32];

        // First attempt with > 2^20 spike: rejected, 1 strike, no accusation yet.
        let mut acc1 = CutStatsAccumulator::new(CutDirection::Backward, 16);
        acc1.update(&[100_000.0; 64]); // scaled by N=16 -> 1.6e6 > 2^20
        let d1 = gate.screen_cut(pop, peer, [10; 32], [11; 32], 0, &frozen, acc1.finish());
        assert!(!d1.accept && d1.hard_violation && d1.accusation.is_none());

        // Duplicate item within the SAME attempt does not double-count strikes.
        let d1_dup = gate.screen_cut(pop, peer, [10; 32], [11; 32], 1, &frozen, acc1.finish());
        assert!(!d1_dup.accept && d1_dup.hard_violation && d1_dup.accusation.is_none());

        // Second distinct attempt with NaN: hits strikes_to_accuse == 2 -> emits Accusation!
        let mut acc2 = CutStatsAccumulator::new(CutDirection::Backward, 16);
        acc2.update(&[f32::NAN; 64]);
        let d2 = gate.screen_cut(pop, peer, [20; 32], [21; 32], 0, &frozen, acc2.finish());
        assert!(!d2.accept && d2.hard_violation);
        let acc = d2
            .accusation
            .expect("must accuse on second distinct attempt");
        assert_eq!(acc.kind, FaultKind::MalformedPayload);
        assert_eq!(acc.target, peer);
        assert_eq!(acc.accuser, [1; 32]);
        assert_eq!(acc.chunk, PIPELINE_CHUNK_FLAG | (1 << 16));
        Ok(())
    }

    #[test]
    fn adaptive_warmup_flags_spike_without_casting_org_vote() -> Result<()> {
        let cfg = SentinelConfig {
            min_warmup: 4,
            window_size: 16,
            ..SentinelConfig::default()
        };
        let mut gate = PipelineSentinel::new(cfg, [1; 32])?;
        let pop = sample_pop(CutDirection::Forward);
        let peer = [3; 32];

        // Feed 8 clean low-variance observations around 1.0.
        for step in 0..8u8 {
            let mut acc = CutStatsAccumulator::new(CutDirection::Forward, 16);
            let v = 1.0 + 0.01 * f32::from(step);
            acc.update(&[v; 64]);
            let f = acc.finish()?;
            gate.commit_clean_attempt(
                vec![PendingCutSample {
                    item: 0,
                    population: pop,
                    peer,
                    features: f.features,
                    is_zero: f.rms == 0.0,
                }],
                &[(peer, 0, CutDirection::Forward)],
            );
        }

        // Freeze thresholds and feed a 100x scale jump (still well under 2^16 hard ceiling).
        let frozen = gate.freeze_thresholds(pop);
        let mut spike = CutStatsAccumulator::new(CutDirection::Forward, 16);
        spike.update(&[100.0; 64]);
        for attempt_id in 1..=4u8 {
            let dec = gate.screen_cut(
                pop,
                peer,
                [attempt_id; 32],
                [attempt_id; 32],
                0,
                &frozen,
                spike.finish(),
            );
            assert!(!dec.accept);
            assert!(dec.adaptive_flagged);
            assert!(!dec.hard_violation);
            assert!(
                dec.accusation.is_none(),
                "adaptive excursion alone must NEVER cast an org ban vote"
            );
        }

        // Zero and near-zero honest cuts are legal and accepted.
        let mut zeros = CutStatsAccumulator::new(CutDirection::Forward, 16);
        zeros.update(&[0.0; 64]);
        let z_dec = gate.screen_cut(pop, peer, [99; 32], [99; 32], 0, &frozen, zeros.finish());
        assert!(z_dec.accept);
        Ok(())
    }
}
