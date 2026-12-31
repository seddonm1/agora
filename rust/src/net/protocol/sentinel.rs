//! Sans-I/O SENTINEL anomaly gating and eventually consistent ban voting.
//!
//! Inspired by *SENTINEL: Stagewise Integrity Verification for Pipeline Parallel
//! Decentralized Training* (arXiv:2603.03592), [`SentinelGate`] tracks
//! momentum-based exponential moving averages (EMA) and adaptive interquartile
//! range (IQR) thresholds over inter-peer tensor divergences without redundant
//! model computation.
//!
//! - [`SignalScore::compare`] is pure and lock-free so callers can compute it
//!   inside blocking codec jobs and apply state transitions on the owning async
//!   task after verifying cancellation and deadlines.
//! - Zero-weight contributions (`weight == 0`) bypass statistical anomaly
//!   gating and voting after structural/finiteness validation because they
//!   contribute zero mathematical influence to the weighted mean.
//! - [`BanTable`] is a pure grow-only set (G-Set CRDT) over authenticated
//!   `(target, accuser)` vote facts: any arrival order of the same vote set
//!   yields the exact same banned set.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use super::{GroupId, MAX_PEERS, PeerId, RunId};

/// Enforcement mode for [`SentinelGate`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SentinelMode {
    /// Disable SENTINEL checks completely (skips all scoring and voting).
    Off,
    /// Compute scores and track baselines without rejecting payloads or voting.
    Monitor,
    /// Reject anomalous payloads and emit signed accusations for ban voting.
    #[default]
    Enforce,
}

/// Tuning parameters for [`SentinelGate`] and [`BanTable`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SentinelConfig {
    /// Whether SENTINEL is off, monitoring only, or actively enforcing.
    pub mode: SentinelMode,
    /// Exponential moving average smoothing factor in `(0, 1]`.
    pub ema_alpha: f32,
    /// Rolling history length used for adaptive IQR calibration.
    pub window_size: usize,
    /// Minimum accepted observations before enabling tight IQR gating.
    pub min_warmup: usize,
    /// Tukey IQR multiplier (`Q3 + iqr_k * IQR`).
    pub iqr_k: f32,
    /// Minimum relative-L2 noise floor so converged clusters do not false-positive.
    pub min_rel_l2_floor: f32,
    /// Minimum absolute elementwise delta required before relative/cosine anomalies trigger.
    pub min_abs_delta_floor: f32,
    /// Hard relative-L2 ceiling active even during warmup.
    pub hard_rel_l2: f32,
    /// Hard cosine-distance ceiling (`1 - cos`, in `[0, 2]`) active during warmup.
    pub hard_cosine_dist: f32,
    /// Hard elementwise absolute delta ceiling active during warmup.
    pub hard_max_delta: f32,
    /// Anomalous rounds from one peer in the same direction before broadcasting an accusation.
    pub strikes_to_accuse: u32,
    /// Number of distinct accusing peers required to ban a client (`0` disables bans).
    pub ban_quorum: u16,
}

impl Default for SentinelConfig {
    fn default() -> Self {
        Self {
            mode: SentinelMode::Enforce,
            ema_alpha: 0.15,
            window_size: 64,
            min_warmup: 16,
            iqr_k: 3.0,
            min_rel_l2_floor: 0.05,
            min_abs_delta_floor: 1e-2,
            hard_rel_l2: 100.0,
            hard_cosine_dist: 1.0,
            hard_max_delta: 1000.0,
            strikes_to_accuse: 2,
            ban_quorum: 2,
        }
    }
}

impl SentinelConfig {
    /// Validates all thresholds and window sizes.
    ///
    /// # Errors
    ///
    /// Returns an error if any threshold is non-finite, out of range, or inconsistent.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.ema_alpha.is_finite() && self.ema_alpha > 0.0 && self.ema_alpha <= 1.0,
            "sentinel ema_alpha must be in (0, 1]"
        );
        ensure!(
            (4..=1024).contains(&self.window_size),
            "sentinel window_size must be 4..=1024"
        );
        ensure!(
            self.min_warmup >= 4 && self.min_warmup <= self.window_size,
            "sentinel min_warmup must be 4..=window_size"
        );
        ensure!(
            self.iqr_k.is_finite() && self.iqr_k > 0.0,
            "sentinel iqr_k must be positive"
        );
        ensure!(
            self.min_rel_l2_floor.is_finite() && self.min_rel_l2_floor >= 0.0,
            "sentinel min_rel_l2_floor must be non-negative"
        );
        ensure!(
            self.min_abs_delta_floor.is_finite() && self.min_abs_delta_floor >= 0.0,
            "sentinel min_abs_delta_floor must be non-negative"
        );
        ensure!(
            self.hard_rel_l2.is_finite() && self.hard_rel_l2 > 0.0,
            "sentinel hard_rel_l2 must be positive"
        );
        ensure!(
            self.hard_cosine_dist.is_finite()
                && self.hard_cosine_dist > 0.0
                && self.hard_cosine_dist <= 2.0,
            "sentinel hard_cosine_dist must be in (0, 2]"
        );
        ensure!(
            self.hard_max_delta.is_finite() && self.hard_max_delta > 0.0,
            "sentinel hard_max_delta must be positive"
        );
        ensure!(
            self.strikes_to_accuse >= 1,
            "sentinel strikes_to_accuse must be >= 1"
        );
        ensure!(
            usize::from(self.ban_quorum) <= MAX_PEERS,
            "sentinel ban_quorum must be <= {MAX_PEERS}"
        );
        Ok(())
    }
}

/// Category of anomaly or fault reported in an [`Accusation`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum FaultKind {
    /// A sender's chunk contribution failed SENTINEL screening at a reducer.
    ContributionAnomaly,
    /// A reducer's returned mean failed SENTINEL screening at a receiver.
    MeanAnomaly,
    /// A peer sent an invalid or non-finite frame payload.
    MalformedPayload,
}

/// Single-pass `f64` divergence summary between a candidate tensor slice and a local reference.
///
/// Computed in `f64` to avoid intermediate `f32` overflow on extreme but finite
/// values (e.g. `[1e34]` vs `[0.0]`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SignalScore {
    /// Scale-aware relative L2 deviation: `||c - r||_2 / (||r||_2 + sqrt(n) * 1e-2)`.
    pub rel_l2: f64,
    /// Cosine distance `1 - cos(c, r)` in `[0, 2]` (`0` when either norm is tiny).
    pub cosine_dist: f64,
    /// Maximum elementwise absolute difference `max |c[i] - r[i]|`.
    pub max_delta: f64,
    /// Base-two exponent of the reference RMS, with a separate class for all zeros.
    pub reference_bucket: i16,
}

impl SignalScore {
    /// Computes divergence metrics between `candidate` and `reference` in one `f64` pass.
    ///
    /// # Errors
    ///
    /// Returns an error on length mismatch, empty slice, or any non-finite value.
    pub fn compare(candidate: &[f32], reference: &[f32]) -> Result<Self> {
        ensure!(
            !candidate.is_empty() && candidate.len() == reference.len(),
            "sentinel slice length mismatch"
        );
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        let mut cand_sq = 0.0f64;
        let mut dot = 0.0f64;
        let mut max_delta = 0.0f64;
        for (&c, &r) in candidate.iter().zip(reference) {
            ensure!(c.is_finite() && r.is_finite(), "non-finite sentinel input");
            let cf = f64::from(c);
            let rf = f64::from(r);
            let d = cf - rf;
            diff_sq += d * d;
            ref_sq += rf * rf;
            cand_sq += cf * cf;
            dot += cf * rf;
            let ad = d.abs();
            if ad > max_delta {
                max_delta = ad;
            }
        }
        let ref_norm = ref_sq.sqrt();
        let cand_norm = cand_sq.sqrt();
        let scale_floor = (candidate.len() as f64).sqrt() * 1e-2;
        let rel_l2 = diff_sq.sqrt() / (ref_norm + scale_floor);
        let cosine_dist = if ref_norm > scale_floor && cand_norm > scale_floor {
            let cos = (dot / (ref_norm * cand_norm)).clamp(-1.0, 1.0);
            1.0 - cos
        } else {
            0.0
        };
        ensure!(
            rel_l2.is_finite() && cosine_dist.is_finite() && max_delta.is_finite(),
            "non-finite sentinel score"
        );
        Ok(Self {
            rel_l2,
            cosine_dist,
            max_delta,
            reference_bucket: if ref_norm == 0.0 {
                i16::MIN
            } else {
                (ref_norm / (candidate.len() as f64).sqrt()).log2().floor() as i16
            },
        })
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

/// Details attached when [`SentinelGate`] recommends broadcasting a signed [`Accusation`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AccusationDetail {
    /// Category of fault.
    pub kind: FaultKind,
    /// Primary observed divergence score (clamped to finite wire `f32`).
    pub score: f32,
    /// Threshold that was exceeded (clamped to finite wire `f32`).
    pub threshold: f32,
}

/// Result of screening one remote payload through [`SentinelGate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateDecision {
    /// Whether the caller should accept and apply/accumulate this payload.
    pub accept: bool,
    /// Whether the payload tripped a hard or adaptive SENTINEL threshold.
    pub flagged: bool,
    /// Set when the peer reached the strike threshold (or tripped a severe hard cap)
    /// and a signed [`Accusation`] should be broadcast on the organization topic.
    pub accuse: Option<AccusationDetail>,
    /// Observed signal summary.
    pub score: SignalScore,
}

/// Rolling EMA + IQR adaptive detector for one scalar divergence stream.
struct AdaptiveMonitor {
    ema: Option<f64>,
    history: VecDeque<f64>,
    scratch: Vec<f64>,
    /// At most one window of accepted samples in canonical (chunk, peer) order.
    pending: BTreeMap<(u32, PeerId), f64>,
}

impl AdaptiveMonitor {
    fn new(cap: usize) -> Self {
        Self {
            ema: None,
            history: VecDeque::with_capacity(cap),
            scratch: Vec::with_capacity(cap),
            pending: BTreeMap::new(),
        }
    }

    fn threshold(&mut self, cfg: &SentinelConfig) -> Option<f64> {
        if self.history.len() < cfg.min_warmup {
            return None;
        }
        self.scratch.clear();
        self.scratch.extend(self.history.iter().copied());
        self.scratch.sort_by(f64::total_cmp);
        let n = self.scratch.len();
        let q1 = self.scratch[n / 4];
        let q3 = self.scratch[(3 * n) / 4];
        let iqr = (q3 - q1).max(0.0);
        let ema = self.ema.unwrap_or(q3);
        let k = f64::from(cfg.iqr_k);
        let iqr_bound = q3 + k * iqr;
        let ema_bound = ema * (1.0 + k);
        Some(
            iqr_bound
                .max(ema_bound)
                .max(f64::from(cfg.min_rel_l2_floor)),
        )
    }

    fn record(&mut self, value: f64, cfg: &SentinelConfig) {
        let alpha = f64::from(cfg.ema_alpha);
        self.ema = Some(match self.ema {
            Some(prev) => prev * (1.0 - alpha) + value * alpha,
            None => value,
        });
        if self.history.len() == cfg.window_size {
            self.history.pop_front();
        }
        self.history.push_back(value);
    }
}

/// Settlement token binding staged ADR 012 §7.2 baseline samples to one specific round
/// generation so cancelled, fenced, or unsettled rounds never pollute adaptive history (P0-10).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SentinelRoundToken {
    /// Round number bound to this token.
    pub round: u64,
    /// Monotonically increasing generation preventing stale/replayed callbacks from mutating state.
    pub generation: u64,
}

/// Read-only snapshot of one `(FaultKind, reference_bucket)` adaptive monitor for verification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MonitorSnapshot {
    /// Bit pattern of the current EMA (`None` prior to first committed round).
    pub ema_bits: Option<u64>,
    /// Number of retained samples in the sliding IQR window.
    pub history_len: usize,
    /// Current frozen adaptive threshold (`None` before warmup).
    pub threshold: Option<f64>,
    /// Number of settled pending samples queued for the next round boundary.
    pub pending_len: usize,
}

/// Stateful SENTINEL gate for one stage, screening contributions and returned means.
/// Call [`Self::begin_round`] (legacy) or [`Self::begin_round_settlement`] + [`Self::settle_round`]
/// (ADR 012 §7.2) at each round boundary to publish accepted samples to the next round's baseline.
pub struct SentinelGate {
    cfg: SentinelConfig,
    monitors: BTreeMap<(FaultKind, i16), AdaptiveMonitor>,
    /// Unsettled ADR 012 §7.2 baseline samples for `active_token`; dropped automatically on
    /// round advance or [`Self::discard_round`] unless explicitly committed via [`Self::settle_round`].
    staged_isolated: BTreeMap<(FaultKind, i16), BTreeMap<(u32, PeerId), f64>>,
    active_token: Option<SentinelRoundToken>,
    next_generation: u64,
    /// Count and most recent anomalous round for each direction.
    strikes: BTreeMap<(PeerId, FaultKind), (u32, u64)>,
    round: u64,
    sample: u32,
    monitored_anomalies: u64,
}

impl SentinelGate {
    /// Creates a new validated gate.
    ///
    /// # Errors
    ///
    /// Returns an error if `cfg` is invalid.
    pub fn new(cfg: SentinelConfig) -> Result<Self> {
        cfg.validate()?;
        Ok(Self {
            monitors: BTreeMap::new(),
            staged_isolated: BTreeMap::new(),
            active_token: None,
            next_generation: 1,
            round: 0,
            sample: 0,
            strikes: BTreeMap::new(),
            monitored_anomalies: 0,
            cfg,
        })
    }

    /// Returns the active configuration.
    pub fn config(&self) -> SentinelConfig {
        self.cfg
    }

    /// Cumulative count of anomalies observed in `Monitor` or `Enforce` mode.
    pub fn monitored_anomalies(&self) -> u64 {
        self.monitored_anomalies
    }

    /// Returns a read-only snapshot of one adaptive monitor's EMA, window, and threshold.
    pub fn monitor_snapshot(
        &mut self,
        kind: FaultKind,
        reference_bucket: i16,
    ) -> Option<MonitorSnapshot> {
        let m = self.monitors.get_mut(&(kind, reference_bucket))?;
        Some(MonitorSnapshot {
            ema_bits: m.ema.map(f64::to_bits),
            history_len: m.history.len(),
            threshold: m.threshold(&self.cfg),
            pending_len: m.pending.len(),
        })
    }

    /// Advances the stage to a new round. Thresholds stay fixed throughout a round.
    /// Any unsettled isolated samples from a previous round are discarded automatically (P0-10).
    /// A peer earns at most one strike per direction per round, and loses one for
    /// each intervening round without a flag. Repeated or stale calls are harmless.
    pub fn begin_round(&mut self, round: u64) {
        if round <= self.round {
            return;
        }
        self.staged_isolated.clear();
        self.active_token = None;
        for monitor in self.monitors.values_mut() {
            for value in std::mem::take(&mut monitor.pending).into_values() {
                monitor.record(value, &self.cfg);
            }
        }
        self.strikes.retain(|_, (count, last)| {
            let clean = round - self.round - u64::from(*last == self.round);
            *count = count.saturating_sub(u32::try_from(clean).unwrap_or(u32::MAX));
            *count > 0
        });
        self.round = round;
        self.sample = 0;
    }

    /// Advances to `round` (if greater than current) and opens a fresh settlement-bound token
    /// for ADR 012 §7.2 isolated adaptive history. Unsettled samples from any prior token are
    /// dropped automatically.
    pub fn begin_round_settlement(&mut self, round: u64) -> SentinelRoundToken {
        self.begin_round(round);
        self.staged_isolated.clear();
        let generation = self.next_generation;
        self.next_generation = self.next_generation.saturating_add(1);
        let token = SentinelRoundToken {
            round: self.round,
            generation,
        };
        self.active_token = Some(token);
        token
    }

    /// Commits staged baseline samples bound to `token` into `pending` (to be folded on the
    /// next [`Self::begin_round`]), closing `token` so late callbacks cannot append history.
    /// Returns `false` if `token` is stale or already settled/discarded.
    pub fn settle_round(&mut self, token: SentinelRoundToken) -> bool {
        if self.active_token != Some(token) {
            return false;
        }
        self.active_token = None;
        let staged = std::mem::take(&mut self.staged_isolated);
        for (key, samples) in staged {
            let monitor = self
                .monitors
                .entry(key)
                .or_insert_with(|| AdaptiveMonitor::new(self.cfg.window_size));
            for (sample_key, val) in samples {
                monitor.pending.insert(sample_key, val);
                if monitor.pending.len() > self.cfg.window_size {
                    monitor.pending.pop_first();
                }
            }
        }
        true
    }

    /// Discards staged baseline samples bound to `token` (e.g., on cancellation, zero coverage,
    /// or failed local settlement). Stale tokens are ignored and cannot clear a newer round.
    pub fn discard_round(&mut self, token: SentinelRoundToken) -> bool {
        if self.active_token != Some(token) {
            return false;
        }
        self.active_token = None;
        self.staged_isolated.clear();
        true
    }

    /// Invalid framing or codec data always fails validation. Only enforcement votes.
    pub fn classify_malformed(&mut self) -> GateDecision {
        let flagged = self.cfg.mode != SentinelMode::Off;
        if flagged {
            self.monitored_anomalies = self.monitored_anomalies.saturating_add(1);
        }
        GateDecision {
            accept: false,
            flagged,
            accuse: (self.cfg.mode == SentinelMode::Enforce).then_some(AccusationDetail {
                kind: FaultKind::MalformedPayload,
                score: 0.0,
                threshold: 0.0,
            }),
            score: SignalScore::default(),
        }
    }

    /// Convenience helper combining [`SignalScore::compare`] and [`classify_contribution`](Self::classify_contribution).
    pub fn evaluate_contribution(
        &mut self,
        sender: PeerId,
        weight: u64,
        candidate: &[f32],
        local_ref: &[f32],
    ) -> Result<GateDecision> {
        if self.cfg.mode == SentinelMode::Off || weight == 0 {
            ensure!(
                !candidate.is_empty()
                    && candidate.len() == local_ref.len()
                    && candidate.iter().all(|x| x.is_finite()),
                "invalid sentinel payload"
            );
            return Ok(GateDecision {
                accept: true,
                flagged: false,
                accuse: None,
                score: SignalScore::default(),
            });
        }
        let score = SignalScore::compare(candidate, local_ref)?;
        Ok(self.classify_contribution(sender, weight, score))
    }

    /// Convenience helper combining [`SignalScore::compare`] and [`classify_mean`](Self::classify_mean).
    pub fn evaluate_mean(
        &mut self,
        reducer: PeerId,
        candidate: &[f32],
        local_ref: &[f32],
    ) -> Result<GateDecision> {
        if self.cfg.mode == SentinelMode::Off {
            ensure!(
                !candidate.is_empty()
                    && candidate.len() == local_ref.len()
                    && candidate.iter().all(|x| x.is_finite()),
                "invalid sentinel payload"
            );
            return Ok(GateDecision {
                accept: true,
                flagged: false,
                accuse: None,
                score: SignalScore::default(),
            });
        }
        let score = SignalScore::compare(candidate, local_ref)?;
        Ok(self.classify_mean(reducer, score))
    }

    /// Classifies a pre-computed contribution score on the owning async task.
    ///
    /// Zero-weight contributions always pass without mutating baselines or strikes.
    pub fn classify_contribution(
        &mut self,
        sender: PeerId,
        weight: u64,
        score: SignalScore,
    ) -> GateDecision {
        if self.cfg.mode == SentinelMode::Off || weight == 0 {
            return GateDecision {
                accept: true,
                flagged: false,
                accuse: None,
                score,
            };
        }
        self.sample = self.sample.saturating_add(1);
        self.classify_frame(sender, FaultKind::ContributionAnomaly, self.sample, score)
    }

    /// Classifies a pre-computed reducer mean score on the owning async task.
    pub fn classify_mean(&mut self, reducer: PeerId, score: SignalScore) -> GateDecision {
        if self.cfg.mode == SentinelMode::Off {
            return GateDecision {
                accept: true,
                flagged: false,
                accuse: None,
                score,
            };
        }
        self.sample = self.sample.saturating_add(1);
        self.classify_frame(reducer, FaultKind::MeanAnomaly, self.sample, score)
    }

    /// Classifies a pre-computed contribution score with explicit ADR 012 §7.2 baseline
    /// adaptive isolation bound to `token`:
    /// - Rejects any non-finite `SignalScore` immediately without staging history (P2-3).
    /// - Screens EVERY positive proposal (baseline or newcomer) against frozen round thresholds.
    /// - Stages ONLY clean remote **baseline** contributions into `staged_isolated` when `token`
    ///   matches the active unsettled round; history is committed ONLY via [`Self::settle_round`].
    pub fn classify_contribution_isolated_for(
        &mut self,
        token: SentinelRoundToken,
        sender: PeerId,
        chunk: u32,
        weight: u64,
        score: SignalScore,
        is_baseline: bool,
    ) -> GateDecision {
        if !score.rel_l2.is_finite()
            || !score.cosine_dist.is_finite()
            || !score.max_delta.is_finite()
        {
            return self.classify_malformed();
        }
        if self.cfg.mode == SentinelMode::Off || weight == 0 {
            return GateDecision {
                accept: true,
                flagged: false,
                accuse: None,
                score,
            };
        }
        let stage_token = is_baseline.then_some(token);
        self.classify_frame_with_history(
            sender,
            FaultKind::ContributionAnomaly,
            chunk,
            score,
            HistoryStaging::SettledToken(stage_token),
        )
    }

    /// Classifies a pre-computed reducer mean score with explicit ADR 012 §7.2 baseline
    /// adaptive isolation bound to `token`:
    /// - Rejects any non-finite `SignalScore` immediately without staging history (P2-3).
    /// - Stages samples ONLY when `baseline_only_transcript` is `true` AND `token` is active;
    ///   history is committed ONLY via [`Self::settle_round`].
    pub fn classify_mean_isolated_for(
        &mut self,
        token: SentinelRoundToken,
        reducer: PeerId,
        chunk: u32,
        score: SignalScore,
        baseline_only_transcript: bool,
    ) -> GateDecision {
        if !score.rel_l2.is_finite()
            || !score.cosine_dist.is_finite()
            || !score.max_delta.is_finite()
        {
            return self.classify_malformed();
        }
        if self.cfg.mode == SentinelMode::Off {
            return GateDecision {
                accept: true,
                flagged: false,
                accuse: None,
                score,
            };
        }
        let stage_token = baseline_only_transcript.then_some(token);
        self.classify_frame_with_history(
            reducer,
            FaultKind::MeanAnomaly,
            chunk,
            score,
            HistoryStaging::SettledToken(stage_token),
        )
    }

    /// Classifies a scored, positive-influence frame using its global chunk index (legacy `/2` path).
    pub(crate) fn classify_frame(
        &mut self,
        peer: PeerId,
        kind: FaultKind,
        chunk: u32,
        score: SignalScore,
    ) -> GateDecision {
        if !score.rel_l2.is_finite()
            || !score.cosine_dist.is_finite()
            || !score.max_delta.is_finite()
        {
            return self.classify_malformed();
        }
        self.classify_frame_with_history(peer, kind, chunk, score, HistoryStaging::LegacyDirect)
    }

    fn classify_frame_with_history(
        &mut self,
        peer: PeerId,
        kind: FaultKind,
        chunk: u32,
        score: SignalScore,
        staging: HistoryStaging,
    ) -> GateDecision {
        let monitor_key = (kind, score.reference_bucket);
        let monitor = self
            .monitors
            .entry(monitor_key)
            .or_insert_with(|| AdaptiveMonitor::new(self.cfg.window_size));

        let abs_floor = f64::from(self.cfg.min_abs_delta_floor);
        let severe_hit = if score.max_delta > f64::from(self.cfg.hard_max_delta) {
            Some((score.max_delta, f64::from(self.cfg.hard_max_delta)))
        } else if score.max_delta > abs_floor && score.rel_l2 > f64::from(self.cfg.hard_rel_l2) {
            Some((score.rel_l2, f64::from(self.cfg.hard_rel_l2)))
        } else if score.max_delta > abs_floor
            && score.cosine_dist > f64::from(self.cfg.hard_cosine_dist)
        {
            Some((score.cosine_dist, f64::from(self.cfg.hard_cosine_dist)))
        } else {
            None
        };

        let adaptive_hit = if score.max_delta > abs_floor {
            monitor
                .threshold(&self.cfg)
                .filter(|&limit| score.rel_l2 > limit)
                .map(|limit| (score.rel_l2, limit))
        } else {
            None
        };

        let Some((observed, limit)) = severe_hit.or(adaptive_hit) else {
            match staging {
                HistoryStaging::LegacyDirect => {
                    monitor.pending.insert((chunk, peer), score.rel_l2);
                    if monitor.pending.len() > self.cfg.window_size {
                        monitor.pending.pop_first();
                    }
                }
                HistoryStaging::SettledToken(Some(tok)) if self.active_token == Some(tok) => {
                    let staged = self.staged_isolated.entry(monitor_key).or_default();
                    staged.insert((chunk, peer), score.rel_l2);
                    if staged.len() > self.cfg.window_size {
                        staged.pop_first();
                    }
                }
                HistoryStaging::SettledToken(_) => {}
            }
            return GateDecision {
                accept: true,
                flagged: false,
                accuse: None,
                score,
            };
        };

        self.monitored_anomalies = self.monitored_anomalies.saturating_add(1);
        let severe = severe_hit.is_some();
        if self.cfg.mode == SentinelMode::Monitor {
            return GateDecision {
                accept: true,
                flagged: true,
                accuse: None,
                score,
            };
        }

        let key = (peer, kind);
        let cap = MAX_PEERS * 2;
        if self.strikes.len() >= cap
            && !self.strikes.contains_key(&key)
            && let Some(oldest) = self
                .strikes
                .iter()
                .min_by_key(|(_, (_, last))| *last)
                .map(|(k, _)| *k)
        {
            self.strikes.remove(&oldest);
        }
        let entry = self.strikes.entry(key).or_insert((0, self.round));
        if entry.0 == 0 || entry.1 != self.round {
            entry.0 = entry.0.saturating_add(1);
            entry.1 = self.round;
        }
        let should_accuse = severe || entry.0 >= self.cfg.strikes_to_accuse;
        GateDecision {
            accept: false,
            flagged: true,
            accuse: should_accuse.then_some(AccusationDetail {
                kind,
                score: clamp_wire_f32(observed),
                threshold: clamp_wire_f32(limit),
            }),
            score,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum HistoryStaging {
    LegacyDirect,
    SettledToken(Option<SentinelRoundToken>),
}

/// Fixed-point scaling factor `B = 1024` for ADR 012 §7.2 aggregation coefficients.
pub const AGGREGATION_SCALE_B: u64 = 1_024;
/// Maximum declared token weight per peer per round (`2^32 - 1`).
pub const MAX_DECLARED_WEIGHT_W: u64 = u32::MAX as u64;
/// Strict upper bound `2^50` ensuring every total aggregation coefficient is exact in `f64`.
pub const MAX_TOTAL_AGGREGATION_WEIGHT: u128 = 1u128 << 50;

/// Immutable, checked per-chunk numerical aggregation weights enforcing the ADR 012 §7.2
/// 25% aggregate newcomer influence bound (`U / (F + U) <= 1/4`) before accumulation (P2-2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AggregationWeightPlan {
    baselines: Vec<(PeerId, u64)>,
    newcomers: Vec<(PeerId, u64)>,
    baseline_total: u128,
    newcomer_total: u128,
    newcomer_cap: u64,
}

impl AggregationWeightPlan {
    /// Positive baseline contributors in ascending `PeerId` order with scaled weight `w = B * d`.
    #[inline]
    pub fn baselines(&self) -> &[(PeerId, u64)] {
        &self.baselines
    }

    /// Positive newcomer contributors in ascending `PeerId` order with capped weight `w = min(B * d, c)`.
    #[inline]
    pub fn newcomers(&self) -> &[(PeerId, u64)] {
        &self.newcomers
    }

    /// Sum of baseline scaled weights `F = sum(B * d)`.
    #[inline]
    pub const fn baseline_total(&self) -> u128 {
        self.baseline_total
    }

    /// Sum of capped newcomer scaled weights `U <= floor(F / 3)`.
    #[inline]
    pub const fn newcomer_total(&self) -> u128 {
        self.newcomer_total
    }

    /// Per-newcomer coefficient ceiling `c = floor(F / (3 * m_pos))` (`0` when no newcomers or `F == 0`).
    #[inline]
    pub const fn newcomer_cap(&self) -> u64 {
        self.newcomer_cap
    }

    /// Combined exact denominator `F + U` (`< 2^50`).
    #[inline]
    pub const fn total_weight(&self) -> u128 {
        self.baseline_total + self.newcomer_total
    }

    /// Returns `true` when `F == 0` (chunk has zero baseline support -> `ZeroDenominator` or `Missing`).
    #[inline]
    pub const fn is_zero_denominator(&self) -> bool {
        self.baseline_total == 0
    }

    /// Looks up the exact checked scaled coefficient for `peer` (`None` if zero or omitted).
    pub fn weight_for(&self, peer: &PeerId) -> Option<u64> {
        if let Ok(i) = self.baselines.binary_search_by_key(peer, |&(p, _)| p) {
            return Some(self.baselines[i].1);
        }
        if let Ok(i) = self.newcomers.binary_search_by_key(peer, |&(p, _)| p) {
            return Some(self.newcomers[i].1);
        }
        None
    }
}

/// Result of deterministic ADR 012 §7.2 screened weighted accumulation for one chunk.
#[derive(Clone, Debug, PartialEq)]
pub enum AccumulationOutcomeV3 {
    /// Reduced finite weighted mean in canonical ascending `PeerId` order with exact checked
    /// denominator `F + U` and sorted positive contributor evidence `(peer, scaled_weight)`.
    Reduced {
        /// Weighted mean vector (`len == chunk_len`).
        mean: Vec<f32>,
        /// Exact denominator `F + U` (`1..MAX_TOTAL_AGGREGATION_WEIGHT`).
        denominator: u128,
        /// Sorted positive contributors whose values were actually accumulated.
        evidence: Vec<(PeerId, u64)>,
        /// `true` iff every positive contributor in `evidence` was a baseline peer.
        baseline_only: bool,
    },
    /// Every present baseline participant had zero weight (`F == 0`), so no newcomer may anchor
    /// the chunk (`ZeroDenominator`).
    ZeroDenominator,
    /// Required baseline coverage was missing or incomplete (`Missing`).
    MissingBaselineCoverage,
}

/// Pure Sans-I/O deterministic `/3` screened weighted accumulator enforcing that EVERY
/// contributor (including the local reducer itself) enters strictly through a checked
/// [`AggregationWeightPlan`] in canonical ascending `PeerId` order (ADR 012 §7.2, P1-17).
#[derive(Clone, Debug)]
pub struct ScreenedAccumulatorV3 {
    chunk_len: usize,
    max_declaration_w: u64,
    baselines: BTreeMap<PeerId, (u64, Vec<f32>)>,
    newcomers: BTreeMap<PeerId, (u64, Vec<f32>)>,
    missing_or_rejected_baselines: usize,
}

impl ScreenedAccumulatorV3 {
    /// Creates an empty screened accumulator for a chunk of `chunk_len` scalars.
    pub fn new(chunk_len: usize, max_declaration_w: u64) -> Result<Self> {
        ensure!(chunk_len > 0, "chunk_len must be > 0");
        ensure!(
            (1..=MAX_DECLARED_WEIGHT_W).contains(&max_declaration_w),
            "max_declaration_w out of bounds"
        );
        Ok(Self {
            chunk_len,
            max_declaration_w,
            baselines: BTreeMap::new(),
            newcomers: BTreeMap::new(),
            missing_or_rejected_baselines: 0,
        })
    }

    /// Records a screened contribution (including the reducer's own local tensor when applicable).
    /// Rejects duplicate peers, wrong lengths, non-finite scalars, and oversize declarations.
    pub fn push_screened(
        &mut self,
        peer: PeerId,
        declared_weight: u64,
        is_baseline: bool,
        values: Vec<f32>,
    ) -> Result<()> {
        ensure!(
            !self.baselines.contains_key(&peer) && !self.newcomers.contains_key(&peer),
            "duplicate peer in ScreenedAccumulatorV3"
        );
        ensure!(
            declared_weight <= self.max_declaration_w,
            "declared weight {declared_weight} exceeds W={}",
            self.max_declaration_w
        );
        ensure!(
            values.len() == self.chunk_len,
            "chunk length mismatch: got {}, expected {}",
            values.len(),
            self.chunk_len
        );
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "non-finite scalar in screened contribution"
        );
        if is_baseline {
            self.baselines.insert(peer, (declared_weight, values));
        } else {
            self.newcomers.insert(peer, (declared_weight, values));
        }
        Ok(())
    }

    /// Records that an expected baseline sender was absent or rejected during screening.
    pub fn note_missing_or_rejected_baseline(&mut self) {
        self.missing_or_rejected_baselines = self.missing_or_rejected_baselines.saturating_add(1);
    }

    /// Seals the screened set, computes the checked [`AggregationWeightPlan`], and deterministically
    /// accumulates every positive contributor in ascending `PeerId` order using `f64` intermediates.
    ///
    /// `min_positive_baselines` enforces backup/quorum baseline minima (use `1` for ordinary primary).
    pub fn finalize(&self, min_positive_baselines: usize) -> Result<AccumulationOutcomeV3> {
        let base_decls: Vec<(PeerId, u64)> =
            self.baselines.iter().map(|(&p, &(d, _))| (p, d)).collect();
        let new_decls: Vec<(PeerId, u64)> =
            self.newcomers.iter().map(|(&p, &(d, _))| (p, d)).collect();
        let plan = compute_aggregation_weights(&base_decls, &new_decls, self.max_declaration_w)?;
        if plan.is_zero_denominator() {
            return Ok(if self.missing_or_rejected_baselines > 0 {
                AccumulationOutcomeV3::MissingBaselineCoverage
            } else {
                AccumulationOutcomeV3::ZeroDenominator
            });
        }
        if plan.baselines().len() < min_positive_baselines {
            return Ok(AccumulationOutcomeV3::MissingBaselineCoverage);
        }

        // Canonical ascending PeerId replay order independent of network arrival order!
        let mut ordered: Vec<(PeerId, u64, &[f32])> =
            Vec::with_capacity(plan.baselines().len() + plan.newcomers().len());
        for &(p, w) in plan.baselines() {
            let (_, vals) = self
                .baselines
                .get(&p)
                .context("missing baseline tensor for planned weight")?;
            ordered.push((p, w, vals.as_slice()));
        }
        for &(p, w) in plan.newcomers() {
            let (_, vals) = self
                .newcomers
                .get(&p)
                .context("missing newcomer tensor for planned weight")?;
            ordered.push((p, w, vals.as_slice()));
        }
        ordered.sort_by_key(|&(p, _, _)| p);

        let denom = plan.total_weight();
        let denom_f64 = denom as f64;
        let mut acc = vec![0.0f64; self.chunk_len];
        let mut evidence = Vec::with_capacity(ordered.len());
        for (p, w, vals) in ordered {
            let wf = w as f64;
            for (slot, &v) in acc.iter_mut().zip(vals.iter()) {
                *slot += wf * f64::from(v);
            }
            evidence.push((p, w));
        }
        let mut mean = Vec::with_capacity(self.chunk_len);
        for sum in acc {
            let m = (sum / denom_f64) as f32;
            ensure!(m.is_finite(), "non-finite weighted mean after reduction");
            mean.push(m);
        }
        Ok(AccumulationOutcomeV3::Reduced {
            mean,
            denominator: denom,
            evidence,
            baseline_only: plan.newcomers().is_empty(),
        })
    }
}

/// Computes exact scaled aggregation weights for one chunk's screened positive set (ADR 012 §7.2).
///
/// - Rejects invalid `max_declaration_w`, duplicate peers across/within sets, > [`MAX_PEERS`] total
///   participants, or any declared weight `d > max_declaration_w`.
/// - Zero-declaration (`d == 0`) entries are excluded from `m_pos` so absent or zero-work peers
///   never dilute active newcomers.
/// - When `F == 0`, returns an empty plan (`baseline_total = 0`, `newcomer_total = 0`).
/// - When `F > 0`, computes `c = floor(F / (3 * m_pos))` (`>= 1`) and caps every newcomer at
///   `min(B * d, c)` while enforcing `U + w <= floor(F / 3)` and `F + U < 2^50`.
pub fn compute_aggregation_weights(
    baselines: &[(PeerId, u64)],
    newcomers: &[(PeerId, u64)],
    max_declaration_w: u64,
) -> Result<AggregationWeightPlan> {
    ensure!(
        (1..=MAX_DECLARED_WEIGHT_W).contains(&max_declaration_w),
        "max_declaration_w {max_declaration_w} must be in 1..={MAX_DECLARED_WEIGHT_W}"
    );
    ensure!(
        baselines.len().saturating_add(newcomers.len()) <= MAX_PEERS,
        "participant count exceeds MAX_PEERS ({MAX_PEERS})"
    );

    let mut seen = BTreeSet::new();
    let mut pos_base = BTreeMap::new();
    let mut pos_new = BTreeMap::new();

    for &(peer, d) in baselines {
        ensure!(seen.insert(peer), "duplicate baseline peer in weight plan");
        ensure!(
            d <= max_declaration_w,
            "baseline declaration {d} exceeds W={max_declaration_w}"
        );
        if d > 0 {
            pos_base.insert(peer, d);
        }
    }
    for &(peer, d) in newcomers {
        ensure!(seen.insert(peer), "duplicate newcomer peer in weight plan");
        ensure!(
            d <= max_declaration_w,
            "newcomer declaration {d} exceeds W={max_declaration_w}"
        );
        if d > 0 {
            pos_new.insert(peer, d);
        }
    }

    let b128 = u128::from(AGGREGATION_SCALE_B);
    let max_scaled = u64::try_from(b128 * u128::from(max_declaration_w))
        .context("scaled declaration bound overflow")?;

    let mut baseline_out = Vec::with_capacity(pos_base.len());
    let mut f_total: u128 = 0;
    for (peer, d) in pos_base {
        let w = d
            .checked_mul(AGGREGATION_SCALE_B)
            .context("baseline scaled weight overflow")?;
        ensure!(
            w > 0 && w <= max_scaled,
            "baseline scaled weight out of bounds"
        );
        f_total = f_total
            .checked_add(u128::from(w))
            .context("baseline total overflow")?;
        baseline_out.push((peer, w));
    }

    if f_total == 0 {
        return Ok(AggregationWeightPlan {
            baselines: Vec::new(),
            newcomers: Vec::new(),
            baseline_total: 0,
            newcomer_total: 0,
            newcomer_cap: 0,
        });
    }

    let m_pos = pos_new.len() as u128;
    if m_pos == 0 {
        ensure!(
            f_total < MAX_TOTAL_AGGREGATION_WEIGHT,
            "total baseline weight exceeds exact binary64 bound"
        );
        return Ok(AggregationWeightPlan {
            baselines: baseline_out,
            newcomers: Vec::new(),
            baseline_total: f_total,
            newcomer_total: 0,
            newcomer_cap: 0,
        });
    }

    let third_f = f_total / 3;
    let c_u128 = f_total / (3u128 * m_pos);
    let cap = u64::try_from(c_u128).context("newcomer cap overflow")?;
    ensure!(cap >= 1, "newcomer cap underflowed below 1");

    let mut newcomer_out = Vec::with_capacity(pos_new.len());
    let mut u_total: u128 = 0;
    for (peer, d) in pos_new {
        let raw = d
            .checked_mul(AGGREGATION_SCALE_B)
            .context("newcomer scaled weight overflow")?;
        let w = raw.min(cap);
        ensure!(
            w > 0 && w <= max_scaled,
            "newcomer scaled weight out of bounds"
        );
        let next_u = u_total
            .checked_add(u128::from(w))
            .context("newcomer total overflow")?;
        ensure!(
            next_u <= third_f,
            "newcomer aggregate {next_u} exceeds floor(F/3)={third_f}"
        );
        u_total = next_u;
        newcomer_out.push((peer, w));
    }
    let combined = f_total
        .checked_add(u_total)
        .context("combined weight overflow")?;
    ensure!(
        combined < MAX_TOTAL_AGGREGATION_WEIGHT,
        "combined weight {combined} exceeds 2^50 exact binary64 bound"
    );
    Ok(AggregationWeightPlan {
        baselines: baseline_out,
        newcomers: newcomer_out,
        baseline_total: f_total,
        newcomer_total: u_total,
        newcomer_cap: cap,
    })
}

/// Signed peer fault accusation broadcast on the organization gossip topic.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Accusation {
    /// Authenticated peer issuing this vote.
    pub accuser: PeerId,
    /// Accused peer identity.
    pub target: PeerId,
    /// Compatible training run.
    pub run_id: RunId,
    /// Stage where the fault occurred.
    pub stage_id: u16,
    /// SPARTA round number.
    pub round: u64,
    /// Ephemeral group identifier.
    pub group_id: GroupId,
    /// Global chunk index where the fault was observed.
    pub chunk: u32,
    /// Type of fault detected.
    pub kind: FaultKind,
    /// Observed divergence metric.
    pub score: f32,
    /// Active threshold that was violated.
    pub threshold: f32,
}

impl Accusation {
    /// Checks structural sanity of an accusation before admitting it to [`BanTable`].
    pub fn is_valid(&self) -> bool {
        self.accuser != self.target
            && self.round > 0
            && self.score.is_finite()
            && self.score >= 0.0
            && self.threshold.is_finite()
            && self.threshold >= 0.0
    }
}

/// Outcome of merging an [`Accusation`] into [`BanTable`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BanUpdate {
    /// Whether this vote was newly recorded (deduplicated by `(accuser, target)`).
    pub newly_recorded: bool,
    /// Set when `target` crossed the `ban_quorum` threshold on this update.
    pub newly_banned: Option<PeerId>,
    /// Current count of distinct accusers recorded for `target`.
    pub votes: usize,
}

/// Pure grow-only set (G-Set CRDT) aggregating peer ban votes across the organization.
/// Transport stores limit admission before merging facts so every counted vote is replayable.
///
/// Vote facts `(target, accuser)` are retained independently of arrival order
/// and never retroactively invalidated by intermediate ban transitions. Because
/// set union is commutative, associative, and idempotent, any two replicas
/// holding the same set of valid accusations always compute the exact same
/// banned set (excluding local self-protection).
pub struct BanTable {
    local: PeerId,
    quorum: usize,
    votes: BTreeMap<PeerId, BTreeSet<PeerId>>,
    banned: BTreeSet<PeerId>,
    issued_set: BTreeSet<(PeerId, u64)>,
    issued_fifo: VecDeque<(PeerId, u64)>,
}

impl BanTable {
    /// Creates an empty ban table for `local` with ban threshold `quorum` (`0` disables bans).
    pub fn new(local: PeerId, quorum: usize) -> Self {
        Self {
            local,
            quorum,
            votes: BTreeMap::new(),
            banned: BTreeSet::new(),
            issued_set: BTreeSet::new(),
            issued_fifo: VecDeque::new(),
        }
    }

    /// Configured distinct-accuser threshold required to ban a peer.
    pub fn quorum(&self) -> usize {
        self.quorum
    }

    /// Returns `true` if `peer` has reached the ban quorum and must be blocked.
    pub fn is_banned(&self, peer: &PeerId) -> bool {
        self.banned.contains(peer)
    }

    /// Returns the current number of distinct accusers recorded for `target`.
    pub fn vote_count(&self, target: &PeerId) -> usize {
        self.votes.get(target).map_or(0, BTreeSet::len)
    }

    /// Iterates over all currently banned peer identities.
    pub fn banned_peers(&self) -> impl Iterator<Item = &PeerId> {
        self.banned.iter()
    }

    /// Deduplicates outbound local accusations to at most one per `(target, round)`
    /// using a bounded FIFO ring (no full-table clears).
    pub fn should_issue(&mut self, target: PeerId, round: u64) -> bool {
        if round == 0 || target == self.local || self.is_banned(&target) {
            return false;
        }
        let key = (target, round);
        if self.issued_set.contains(&key) {
            return false;
        }
        let cap = MAX_PEERS * 4;
        if self.issued_fifo.len() >= cap
            && let Some(oldest) = self.issued_fifo.pop_front()
        {
            self.issued_set.remove(&oldest);
        }
        self.issued_set.insert(key);
        self.issued_fifo.push_back(key);
        true
    }

    /// Merges one authenticated [`Accusation`] into the pure G-Set CRDT.
    ///
    /// Order-independent: retains every valid `(accuser, target)` vote fact
    /// (never filtering by current ban state) and marks `target` banned as soon
    /// as `votes[target].len() >= quorum` (never banning `local`).
    pub fn observe(&mut self, acc: &Accusation) -> BanUpdate {
        if !acc.is_valid() {
            return BanUpdate {
                newly_recorded: false,
                newly_banned: None,
                votes: self.vote_count(&acc.target),
            };
        }
        let set = self.votes.entry(acc.target).or_default();
        let newly_recorded = set.insert(acc.accuser);
        let votes = set.len();
        let newly_banned = if acc.target != self.local
            && self.quorum > 0
            && votes >= self.quorum
            && self.banned.insert(acc.target)
        {
            Some(acc.target)
        } else {
            None
        };
        BanUpdate {
            newly_recorded,
            newly_banned,
            votes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peer(id: u8) -> PeerId {
        [id; 32]
    }

    fn sample_acc(accuser: u8, target: u8, round: u64) -> Accusation {
        Accusation {
            accuser: peer(accuser),
            target: peer(target),
            run_id: [9; 32],
            stage_id: 0,
            round,
            group_id: [3; 16],
            chunk: 0,
            kind: FaultKind::ContributionAnomaly,
            score: 12.0,
            threshold: 1.5,
        }
    }

    #[test]
    fn sentinel_warmup_iqr_and_attack_rejection() -> Result<()> {
        let mut gate = SentinelGate::new(SentinelConfig::default())?;
        let base = vec![1.0f32; 64];

        // Warm up with 20 normal small training perturbations (~1% rel L2).
        for step in 0..20u32 {
            let mut honest = base.clone();
            for (i, v) in honest.iter_mut().enumerate() {
                *v += 0.01 * (((i as u32 + step) % 5) as f32 - 2.0) * 0.5;
            }
            let d = gate.evaluate_contribution(peer(2), 1, &honest, &base)?;
            assert!(d.accept && !d.flagged && d.accuse.is_none());
        }

        // Subtle 25% perturbation trips adaptive IQR; requires 2 strikes to accuse.
        let noisy: Vec<f32> = base.iter().map(|&v| v + 0.25).collect();
        gate.begin_round(1);
        let first = gate.evaluate_contribution(peer(3), 1, &noisy, &base)?;
        assert!(!first.accept && first.flagged && first.accuse.is_none());
        gate.begin_round(2);
        let second = gate.evaluate_contribution(peer(3), 1, &noisy, &base)?;
        assert!(!second.accept && second.flagged && second.accuse.is_some());

        // Sign-flip attack trips hard cosine ceiling immediately on strike 1.
        let flipped: Vec<f32> = base.iter().map(|&v| -v).collect();
        let d = gate.evaluate_mean(peer(4), &flipped, &base)?;
        assert!(!d.accept && d.flagged && d.accuse.is_some());
        assert_eq!(d.accuse.unwrap().kind, FaultKind::MeanAnomaly);

        // Scaling attack trips hard ceiling immediately on strike 1.
        let scaled: Vec<f32> = base.iter().map(|&v| v * 5000.0).collect();
        let d = gate.evaluate_contribution(peer(5), 1, &scaled, &base)?;
        assert!(!d.accept && d.flagged && d.accuse.is_some());

        // Zero-weight peer near zero reference is NEVER rejected or accused (P0.3).
        let d = gate.evaluate_contribution(peer(6), 0, &[0.0002], &[0.0])?;
        assert!(d.accept && !d.flagged && d.accuse.is_none());
        // Even positive-weight tiny delta near zero reference stays below abs floor.
        let d = gate.evaluate_contribution(peer(7), 1, &[0.0002], &[0.0])?;
        assert!(d.accept && !d.flagged && d.accuse.is_none());

        // Extreme finite [1e34] vs [0.0] does NOT overflow score conversion (P0.10).
        let d = gate.evaluate_contribution(peer(8), 1, &[1e34], &[0.0])?;
        assert!(!d.accept && d.flagged && d.accuse.is_some());
        let mut off = SentinelGate::new(SentinelConfig {
            mode: SentinelMode::Off,
            ..Default::default()
        })?;
        let d_off = off.evaluate_contribution(peer(8), 1, &[1e34], &[0.0])?;
        assert!(d_off.accept && !d_off.flagged);
        Ok(())
    }

    /// Baselines depend on reference scale and direction, strikes only on
    /// anomalous rounds for the same direction.
    #[test]
    fn scale_isolation_and_round_decay() -> Result<()> {
        let mut gate = SentinelGate::new(SentinelConfig {
            min_warmup: 4,
            ..Default::default()
        })?;
        gate.begin_round(1);
        for _ in 0..4 {
            assert!(
                gate.evaluate_contribution(peer(1), 1, &[1.01], &[1.])?
                    .accept
            );
        }
        gate.begin_round(2);
        for _ in 0..3 {
            let noisy = gate.evaluate_contribution(peer(2), 1, &[1.25], &[1.])?;
            assert!(noisy.flagged && noisy.accuse.is_none());
            assert!(
                gate.evaluate_contribution(peer(2), 1, &[125.], &[100.])?
                    .accept
            );
            assert!(gate.evaluate_mean(peer(2), &[1.25], &[1.])?.accept);
            assert!(gate.evaluate_contribution(peer(2), 1, &[1.], &[1.])?.accept);
        }
        gate.begin_round(2);
        gate.begin_round(1);
        gate.begin_round(3);
        assert!(
            gate.evaluate_contribution(peer(2), 1, &[1.25], &[1.])?
                .accuse
                .is_some()
        );
        gate.begin_round(6);
        assert!(gate.strikes.is_empty());
        let after_gap = gate.evaluate_contribution(peer(2), 1, &[1.25], &[1.])?;
        assert!(after_gap.flagged && after_gap.accuse.is_none());
        Ok(())
    }

    /// Sample completion order cannot change the next round's EMA or IQR window.
    #[test]
    fn canonical_samples_and_bounded_strikes() -> Result<()> {
        let mut gates = [
            SentinelGate::new(SentinelConfig::default())?,
            SentinelGate::new(SentinelConfig::default())?,
        ];
        for (index, gate) in gates.iter_mut().enumerate() {
            for i in 0..100 {
                let k = if index == 0 { i } else { 99 - i };
                let score = SignalScore::compare(&[1. + k as f32 * 0.001], &[1.])?;
                gate.classify_frame(peer(1), FaultKind::MeanAnomaly, k, score);
            }
            gate.begin_round(1);
            for i in 0..1000u32 {
                let mut id = peer(2);
                id[..4].copy_from_slice(&i.to_le_bytes());
                gate.evaluate_contribution(id, 1, &[-1.], &[1.])?;
            }
            assert_eq!(gate.strikes.len(), MAX_PEERS * 2);
        }
        let [a, b] = gates
            .each_ref()
            .map(|gate| &gate.monitors[&(FaultKind::MeanAnomaly, 0)]);
        assert_eq!(a.history, b.history);
        assert_eq!(a.ema, b.ema);
        assert_eq!(a.history.len(), 64);
        Ok(())
    }

    /// Invalid and duplicate votes do not change retained facts. Quorum zero
    /// still permits observation, and issuance forgets only the oldest entry.
    #[test]
    fn vote_validation_quorum_and_fifo() {
        let mut table = BanTable::new(peer(1), 0);
        assert!(!table.observe(&sample_acc(1, 1, 1)).newly_recorded);
        assert!(!table.observe(&sample_acc(1, 2, 0)).newly_recorded);
        assert!(table.observe(&sample_acc(3, 2, 1)).newly_recorded);
        assert!(table.observe(&sample_acc(2, 3, 1)).newly_recorded);
        assert!(!table.observe(&sample_acc(3, 2, 2)).newly_recorded);
        assert_eq!(table.vote_count(&peer(2)), 1);
        assert_eq!(table.banned_peers().count(), 0);
        assert!(!table.should_issue(peer(2), 0));
        let last = (MAX_PEERS * 4 + 1) as u64;
        for round in 1..=last {
            assert!(table.should_issue(peer(2), round));
        }
        assert!(!table.should_issue(peer(2), last));
        assert!(table.should_issue(peer(2), 1));
        assert_eq!(table.issued_set.len(), MAX_PEERS * 4);
    }

    #[test]
    fn ban_table_all_permutations_converge() {
        // Reproduces P0.2 interacting votes: {3->5, 4->5, 1->3, 2->3} in all 24 orders.
        let votes = [
            sample_acc(3, 5, 1),
            sample_acc(4, 5, 1),
            sample_acc(1, 3, 1),
            sample_acc(2, 3, 1),
        ];
        let mut perms = vec![];
        fn gen_perms(arr: &mut [usize; 4], k: usize, out: &mut Vec<[usize; 4]>) {
            if k == 4 {
                out.push(*arr);
                return;
            }
            for i in k..4 {
                arr.swap(k, i);
                gen_perms(arr, k + 1, out);
                arr.swap(k, i);
            }
        }
        gen_perms(&mut [0, 1, 2, 3], 0, &mut perms);
        assert_eq!(perms.len(), 24);

        let expected: BTreeSet<PeerId> = [peer(3), peer(5)].into_iter().collect();
        for p in perms {
            let mut table = BanTable::new(peer(99), 2);
            for idx in p {
                table.observe(&votes[idx]);
                // Duplicate delivery must be idempotent.
                table.observe(&votes[idx]);
            }
            let actual: BTreeSet<PeerId> = table.banned_peers().copied().collect();
            assert_eq!(actual, expected, "diverged on order {p:?}");
        }

        // Local self-protection: node 3 never bans itself even when quorum votes target it.
        let mut node3 = BanTable::new(peer(3), 2);
        for v in &votes {
            node3.observe(v);
        }
        assert!(!node3.is_banned(&peer(3)));
        assert!(node3.is_banned(&peer(5)));
    }

    /// Scenario: Calibrate `SentinelGate` via settlement-bound rounds (`begin_round_settlement` /
    /// `settle_round`), flood 64 accepted newcomer contributions (`is_baseline = false`) and mixed
    /// newcomer means (`classify_mean_isolated_for(..., false)`), cancel/discard an unsettled round,
    /// replay late callbacks with stale tokens, and inject a NaN `SignalScore`.
    /// Guarantees: Exact EMA bits, history lengths, warmup counts, and frozen thresholds stay
    /// byte-identical to an unflooded reference gate; unsettled/discarded rounds and stale tokens
    /// never pollute adaptive history; and non-finite scores fail closed (ADR 012 §7.2, P0-10, P1-19, P2-3).
    #[test]
    fn adaptive_isolation_blocks_sybil_quantile_poisoning() -> Result<()> {
        let cfg = SentinelConfig {
            window_size: 16,
            min_warmup: 4,
            iqr_k: 3.0,
            ..SentinelConfig::default()
        };
        let mut gate = SentinelGate::new(cfg)?;
        let mut clean_gate = SentinelGate::new(cfg)?;

        let clean_s = SignalScore {
            rel_l2: 0.02,
            cosine_dist: 0.001,
            max_delta: 0.05,
            reference_bucket: 0,
        };
        // Warm up both gates with identical settled baseline contributions + baseline-only means.
        for r in 1..=6u64 {
            let t_g = gate.begin_round_settlement(r);
            let t_c = clean_gate.begin_round_settlement(r);
            assert!(
                gate.classify_contribution_isolated_for(t_g, peer(1), 0, 100, clean_s, true)
                    .accept
            );
            assert!(
                clean_gate
                    .classify_contribution_isolated_for(t_c, peer(1), 0, 100, clean_s, true)
                    .accept
            );
            assert!(
                gate.classify_mean_isolated_for(t_g, peer(1), 0, clean_s, true)
                    .accept
            );
            assert!(
                clean_gate
                    .classify_mean_isolated_for(t_c, peer(1), 0, clean_s, true)
                    .accept
            );
            assert!(gate.settle_round(t_g));
            assert!(clean_gate.settle_round(t_c));
        }

        // Round 7: Flood 64 accepted newcomer contributions + 8 mixed newcomer means into `gate`,
        // plus inject a NaN score (P2-3), and settle cleanly.
        let t_g7 = gate.begin_round_settlement(7);
        let t_c7 = clean_gate.begin_round_settlement(7);
        let sybil_score = SignalScore {
            rel_l2: 0.049,
            cosine_dist: 0.01,
            max_delta: 0.05,
            reference_bucket: 0,
        };
        for i in 10..74u8 {
            assert!(
                gate.classify_contribution_isolated_for(
                    t_g7,
                    peer(i),
                    u32::from(i),
                    100,
                    sybil_score,
                    false
                )
                .accept
            );
        }
        for i in 100..108u8 {
            assert!(
                gate.classify_mean_isolated_for(t_g7, peer(i), u32::from(i), sybil_score, false)
                    .accept
            );
        }
        let nan_score = SignalScore {
            rel_l2: f64::NAN,
            cosine_dist: 0.0,
            max_delta: 0.0,
            reference_bucket: 0,
        };
        assert!(
            !gate
                .classify_contribution_isolated_for(t_g7, peer(250), 0, 100, nan_score, true)
                .accept
        );
        assert!(gate.settle_round(t_g7));
        assert!(clean_gate.settle_round(t_c7));

        // Round 8: Stage a baseline sample in `gate`, then DISCARD (cancelled round) AND test a
        // late callback with the discarded token `t_g8`!
        let t_g8 = gate.begin_round_settlement(8);
        let t_c8 = clean_gate.begin_round_settlement(8);
        let cancelled_s = SignalScore {
            rel_l2: 0.048,
            cosine_dist: 0.01,
            max_delta: 0.05,
            reference_bucket: 0,
        };
        assert!(
            gate.classify_contribution_isolated_for(t_g8, peer(2), 0, 100, cancelled_s, true)
                .accept
        );
        assert!(gate.discard_round(t_g8));
        // Late callback on discarded token MUST NOT stage or settle!
        assert!(
            gate.classify_contribution_isolated_for(t_g8, peer(3), 1, 100, cancelled_s, true)
                .accept
        );
        assert!(!gate.settle_round(t_g8));
        assert!(clean_gate.discard_round(t_c8));

        // Round 9: Unsettled round (never calling settle_round) auto-discards on round 10!
        let t_g9 = gate.begin_round_settlement(9);
        assert!(
            gate.classify_contribution_isolated_for(t_g9, peer(4), 0, 100, cancelled_s, true)
                .accept
        );
        let _t_g10 = gate.begin_round_settlement(10);
        let _t_c10 = clean_gate.begin_round_settlement(10);
        // Late discard with old token `t_g9` MUST NOT clear round 10!
        assert!(!gate.discard_round(t_g9));

        // Direct EMA bits, history length, and threshold equality across BOTH monitors (P1-19)!
        for kind in [FaultKind::ContributionAnomaly, FaultKind::MeanAnomaly] {
            let snap_g = gate.monitor_snapshot(kind, 0).unwrap();
            let snap_c = clean_gate.monitor_snapshot(kind, 0).unwrap();
            assert_eq!(snap_g, snap_c, "monitor snapshot drifted for {kind:?}");
            assert_eq!(snap_g.history_len, 6);
        }
        Ok(())
    }

    /// Scenario: Compute ADR 012 §7.2 aggregation weight plans across zero-baseline, oversize
    /// declaration, 250 zero-work Sybil dilution, 255 positive-newcomer flood, and deterministic
    /// replay through `ScreenedAccumulatorV3` under reversed arrival orders.
    /// Guarantees: Oversize declarations fail closed, zero baseline yields `ZeroDenominator` (or
    /// `MissingBaselineCoverage` when a baseline dropped), 250 zero-work newcomers do NOT dilute
    /// `m_pos`, 255 positive newcomers satisfy `U / (F + U) <= 1/4`, `c >= 1`, `F + U < 2^50`, and
    /// `ScreenedAccumulatorV3` produces bit-identical means regardless of arrival order (ADR 012 §7.2, P0-05, P1-17, P2-2).
    #[test]
    fn newcomer_aggregation_weight_cap_and_zero_dilution_immunity() -> Result<()> {
        let w_max = 10_000u64;
        let peer16 = |n: u16| {
            let mut p = [0u8; 32];
            p[0..2].copy_from_slice(&n.to_be_bytes());
            p
        };

        // 1. Oversize declaration rejected.
        assert!(compute_aggregation_weights(&[(peer16(1), w_max + 1)], &[], w_max).is_err());

        // 2. Zero baseline -> empty zero-denominator plan even with positive newcomers.
        let zero_plan = compute_aggregation_weights(&[], &[(peer16(2), 100)], w_max)?;
        assert!(zero_plan.is_zero_denominator());
        assert!(zero_plan.newcomers().is_empty());
        assert_eq!(zero_plan.total_weight(), 0);

        // 3. Exactly 250 zero-work Sybils + 1 honest newcomer alongside 1 baseline -> m_pos == 1!
        let mut sybil_roster: Vec<(PeerId, u64)> =
            (10..260u16).map(|i| (peer16(i), 0u64)).collect();
        assert_eq!(sybil_roster.len(), 250);
        sybil_roster.push((peer16(5), 500));
        let plan_no_dilute =
            compute_aggregation_weights(&[(peer16(1), 1000)], &sybil_roster, w_max)?;
        assert_eq!(plan_no_dilute.newcomers().len(), 1);
        assert_eq!(plan_no_dilute.newcomer_cap(), (1000 * 1024) / 3);
        assert_eq!(
            plan_no_dilute.newcomers()[0].1,
            plan_no_dilute.newcomer_cap()
        );

        // 4. 1 minimal-weight baseline (d=1) + 255 max-weight newcomers -> c >= 1 and 4*U <= F+U < 2^50!
        let big_newcomers: Vec<(PeerId, u64)> = (1..=255u16).map(|i| (peer16(i), w_max)).collect();
        let flood_plan = compute_aggregation_weights(&[(peer16(0), 1)], &big_newcomers, w_max)?;
        assert!(flood_plan.newcomer_cap() >= 1);
        assert!(4 * flood_plan.newcomer_total() <= flood_plan.total_weight());
        assert!(flood_plan.total_weight() < MAX_TOTAL_AGGREGATION_WEIGHT);

        // 5. Extreme W = u32::MAX with 1 baseline + 255 newcomers stays exact in binary64 (< 2^50).
        let max_newcomers: Vec<(PeerId, u64)> = (1..=255u16)
            .map(|i| (peer16(i), MAX_DECLARED_WEIGHT_W))
            .collect();
        let extreme = compute_aggregation_weights(
            &[(peer16(0), MAX_DECLARED_WEIGHT_W)],
            &max_newcomers,
            MAX_DECLARED_WEIGHT_W,
        )?;
        assert!(4 * extreme.newcomer_total() <= extreme.total_weight());
        assert!(extreme.total_weight() < MAX_TOTAL_AGGREGATION_WEIGHT);

        // 6. ScreenedAccumulatorV3 deterministic canonical order & Missing vs ZeroDenominator (P1-17).
        let mut acc_a = ScreenedAccumulatorV3::new(3, w_max)?;
        acc_a.push_screened(peer16(1), 100, true, vec![1.0, 2.0, 3.0])?;
        acc_a.push_screened(peer16(2), 100, false, vec![9.0, 9.0, 9.0])?;
        let mut acc_b = ScreenedAccumulatorV3::new(3, w_max)?;
        acc_b.push_screened(peer16(2), 100, false, vec![9.0, 9.0, 9.0])?;
        acc_b.push_screened(peer16(1), 100, true, vec![1.0, 2.0, 3.0])?;
        let out_a = acc_a.finalize(1)?;
        let out_b = acc_b.finalize(1)?;
        assert_eq!(out_a, out_b);
        let AccumulationOutcomeV3::Reduced {
            mean,
            baseline_only,
            evidence,
            ..
        } = out_a
        else {
            panic!("expected Reduced outcome");
        };
        assert!(!baseline_only);
        assert_eq!(evidence.len(), 2);
        // Baseline weight = 102400, newcomer capped at floor(102400/3) = 34133 (<= 1/4 of total).
        // Mean of (1.0 with 3/4 weight, 9.0 with 1/4 weight) <= 3.0!
        assert!(mean[0] <= 3.0001 && mean[0] >= 2.999);

        let mut acc_zero = ScreenedAccumulatorV3::new(2, w_max)?;
        acc_zero.push_screened(peer16(1), 0, true, vec![0.0, 0.0])?;
        assert_eq!(
            acc_zero.finalize(1)?,
            AccumulationOutcomeV3::ZeroDenominator
        );
        acc_zero.note_missing_or_rejected_baseline();
        assert_eq!(
            acc_zero.finalize(1)?,
            AccumulationOutcomeV3::MissingBaselineCoverage
        );
        Ok(())
    }
}
