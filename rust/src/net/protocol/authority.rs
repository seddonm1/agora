//! Operator-certified grants, closed score hours and immediate service fences.
//!
//! No wall clock, network or storage access. The caller supplies trusted UTC observations,
//! persists the high-water mark and sealed snapshot, and supplies authenticated live keys.
//! A single pinned operator can withhold updates or equivocate. A partition can conceal
//! equivocation until the conflicting certificates meet.

use super::{AveragingMode, PeerId, RunId};
use crate::{
    core::{RunMode, RunPlan, RunPolicy, server::descriptor::domain_hash},
    models::spec::Digest,
};
use iroh::{PublicKey, SecretKey, Signature};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Duration,
};

/// Fresh grant lifetime in milliseconds.
pub const GRANT_MS: u64 = 7 * 86_400_000;
/// Scheduled renewal after five days gives two days of overlap.
pub const RENEW_MS: u64 = 5 * 86_400_000;
const LATE_MS: u64 = 300_000;
const ZERO: Digest = [0; 32];
const SLOTS: usize = 8192;

/// Reasons for refusing a time sample, certificate or service attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuthorityError {
    /// Unknown time, rollback, suspend drift or arithmetic overflow.
    Clock,
    /// Malformed, unbound or incorrectly signed data.
    Invalid,
    /// Advance before a cut, rollback or incomplete parent chain.
    Sequence,
    /// Two incompatible operator-certified histories. Service is halted.
    ForkDetected,
    /// No eligible common grant. Retry without freezing credit.
    ViewUnavailable,
    /// The stage has exhausted this hour's distinct writer capacity.
    Capacity,
}
impl std::fmt::Display for AuthorityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for AuthorityError {}
use AuthorityError::*;
type Result<T> = std::result::Result<T, AuthorityError>;

/// Trusted UTC anchored to caller-supplied monotonic time.
#[derive(Debug)]
pub struct ScoreClock {
    genesis: u64,
    period: u64,
    error: u64,
    anchor: Option<(u64, Duration)>,
    valid: bool,
    last_mono: Duration,
    last_trusted_utc_ms: u64,
}
impl ScoreClock {
    /// Restores a persisted UTC floor. Service requires a successful first observation.
    pub fn new(policy: &RunPolicy, last_trusted_utc_ms: u64) -> Result<Self> {
        policy.validate().map_err(|_| Invalid)?;
        Ok(Self {
            genesis: policy.genesis_unix_ms,
            period: policy.score_period_ms,
            error: policy.clock_error_ms.into(),
            anchor: None,
            valid: false,
            last_mono: Duration::ZERO,
            last_trusted_utc_ms,
        })
    }

    /// Validates a trusted clock observation, including after suspend. Failure disarms service.
    pub fn observe(&mut self, utc: Option<u64>, mono: Duration) -> Result<u64> {
        self.valid = false;
        let prior = self.anchor;
        let utc = utc.ok_or(Clock)?;
        if utc < self.last_trusted_utc_ms || mono < self.last_mono {
            return Err(Clock);
        }
        if let Some((base, at)) = prior {
            let elapsed =
                u64::try_from(mono.checked_sub(at).ok_or(Clock)?.as_millis()).map_err(|_| Clock)?;
            if base.checked_add(elapsed).ok_or(Clock)?.abs_diff(utc) > self.error {
                return Err(Clock);
            }
        }
        utc.checked_sub(self.error).ok_or(Clock)?;
        utc.checked_add(self.error).ok_or(Clock)?;
        self.anchor.get_or_insert((utc, mono));
        self.valid = true;
        self.last_mono = mono;
        self.last_trusted_utc_ms = utc;
        Ok(utc)
    }
    /// Persist this value across restarts.
    pub fn last_trusted_utc_ms(&self) -> u64 {
        self.last_trusted_utc_ms
    }
    /// Last validated sample. Revalidate at seek, acceptance and after suspend.
    pub fn now_ms(&self) -> Result<u64> {
        self.valid.then_some(self.last_trusted_utc_ms).ok_or(Clock)
    }
    /// Checked UTC boundary for score hour `e`.
    pub fn epoch_start_ms(&self, e: u64) -> Result<u64> {
        self.genesis
            .checked_add(e.checked_mul(self.period).ok_or(Clock)?)
            .ok_or(Clock)
    }
    /// Exclusive delivery deadline for facts observed in hour `e`.
    pub fn delivery_cutoff_ms(&self, e: u64) -> Result<u64> {
        self.epoch_start_ms(e.checked_add(1).ok_or(Clock)?)?
            .checked_add(LATE_MS)
            .ok_or(Clock)
    }
    /// Only unambiguous observations count. Uncertain samples do not affect service.
    pub fn observation_epoch(&self) -> Result<Option<u64>> {
        let now = self.now_ms()?;
        let Some(elapsed) = now.checked_sub(self.genesis) else {
            return Ok(None);
        };
        let e = elapsed / self.period;
        let end = self.epoch_start_ms(e.checked_add(1).ok_or(Clock)?)?;
        Ok((now - self.error > self.epoch_start_ms(e)? && now + self.error < end).then_some(e))
    }
}

/// Run binding shared by both signed bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Binding {
    /// Public namespace ID.
    pub org: Digest,
    /// Hash of the descriptor.
    pub run_id: RunId,
    /// Hash of the immutable policy.
    pub policy_digest: Digest,
}
impl Binding {
    /// Extracts the binding from a locally verified plan.
    pub fn from_plan(plan: &RunPlan) -> Self {
        Self {
            org: plan.org,
            run_id: plan.run_id,
            policy_digest: plan.policy_digest,
        }
    }
    fn prefix(self) -> Vec<u8> {
        let mut b = vec![1];
        b.extend(self.org);
        b.extend(self.run_id);
        b.extend(self.policy_digest);
        b
    }
}

/// Per-stage effective qualification.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    /// No positive history.
    Newcomer,
    /// May be supervised under a fresh grant.
    Probationary,
    /// Production or Small baseline.
    Trusted,
    /// Experimental baseline with no production privileges.
    Provisional,
}

/// One certified stage entry. Flags are bound to the stage and public key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Member {
    /// Normal, Client or Observer.
    pub mode: AveragingMode,
    /// Fixed policy seed. Experimental members are never seeds.
    pub seed: bool,
    /// Current effective tier. Only Trusted and Provisional can be baselines.
    pub tier: Tier,
    /// Administrative suspension of all service privileges.
    pub restricted: bool,
    /// Optional position in the supervised trial queue.
    pub trial_order: Option<u16>,
    /// Trial pass eligibility.
    pub pass_eligible: bool,
}
impl Member {
    /// Admitted Normal sender without earned privileges.
    pub fn newcomer() -> Self {
        Self {
            mode: AveragingMode::Normal,
            seed: false,
            tier: Tier::Newcomer,
            restricted: false,
            trial_order: None,
            pass_eligible: false,
        }
    }
    fn baseline(self) -> bool {
        self.mode == AveragingMode::Normal
            && matches!(self.tier, Tier::Trusted | Tier::Provisional)
            && !self.restricted
    }
    fn encode(self, b: &mut Vec<u8>) {
        b.extend([
            match self.mode {
                AveragingMode::Normal => 0,
                AveragingMode::Client => 1,
                AveragingMode::Observer => 2,
            },
            self.baseline() as u8,
            self.seed as u8,
            self.tier as u8,
            self.restricted as u8,
            self.trial_order.is_some() as u8,
        ]);
        if let Some(order) = self.trial_order {
            b.extend(order.to_le_bytes());
        }
        b.push(self.pass_eligible as u8);
    }
}

/// Stable registry slot. Retired slots remain present forever.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Admission {
    /// Globally unique author-stage slot.
    pub slot: u16,
    /// Irreversible retirement.
    pub retired: bool,
}

/// One stage's latch and sorted active roster.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageTable {
    /// Set at genesis, even if every baseline later departs.
    pub established: bool,
    /// Active roles keyed by raw public key.
    pub members: BTreeMap<PeerId, Member>,
}

/// Self-contained grant. Roots are derived from the supplied tables before verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorityView {
    /// Immutable run binding.
    pub binding: Binding,
    /// Consecutive grant sequence.
    pub v: u64,
    /// Digest of the preceding grant, zero at genesis.
    pub parent_v: Digest,
    /// Inclusive start of the fresh interval.
    pub valid_from_ms: u64,
    /// Exclusive end of the fresh interval.
    pub valid_until_ms: u64,
    /// Stage tables in ascending contiguous order.
    pub stages: Vec<StageTable>,
    /// Lifetime assignment registry, including all retirements.
    pub admissions: BTreeMap<(u16, PeerId), Admission>,
    /// Permanent run-wide exclusions.
    pub exclusions: BTreeSet<PeerId>,
    /// Public seed for deterministic trial ordering.
    pub trial_key: Digest,
}

fn count(b: &mut Vec<u8>, n: usize) {
    b.extend((n as u32).to_le_bytes())
}
fn fixed(policy: &RunPolicy, stage: u16, key: &PeerId) -> bool {
    policy.stages[stage as usize]
        .seed_keys
        .binary_search(key)
        .is_ok()
}
impl AuthorityView {
    /// Constructs a policy genesis, including both Small recovery pins.
    pub fn genesis(binding: Binding, policy: &RunPolicy, trial_key: Digest) -> Result<Self> {
        policy.validate().map_err(|_| Invalid)?;
        let mut view = Self {
            binding,
            v: 0,
            parent_v: ZERO,
            valid_from_ms: policy.genesis_unix_ms,
            valid_until_ms: policy.genesis_unix_ms.checked_add(GRANT_MS).ok_or(Clock)?,
            stages: Vec::new(),
            admissions: BTreeMap::new(),
            exclusions: BTreeSet::new(),
            trial_key,
        };
        for (i, stage) in policy.stages.iter().enumerate() {
            let mut members = BTreeMap::new();
            for &key in stage
                .small_pins
                .as_ref()
                .map_or(stage.seed_keys.as_slice(), |p| p.as_slice())
            {
                let mut m = Member::newcomer();
                if fixed(policy, i as u16, &key) {
                    m.seed = policy.mode != RunMode::Experimental;
                    m.tier = if m.seed {
                        Tier::Trusted
                    } else {
                        Tier::Provisional
                    };
                }
                members.insert(key, m);
                view.admissions.insert(
                    (i as u16, key),
                    Admission {
                        slot: view.admissions.len() as u16,
                        retired: false,
                    },
                );
            }
            view.stages.push(StageTable {
                established: true,
                members,
            });
        }
        view.validate(policy)?;
        Ok(view)
    }

    /// Starts a successor that can be edited before certification.
    pub fn successor(&self, policy: &RunPolicy, from: u64) -> Result<Self> {
        let mut next = self.clone();
        next.parent_v = self.digest(policy)?;
        next.v = self.v.checked_add(1).ok_or(Sequence)?;
        next.valid_from_ms = from;
        next.valid_until_ms = from.checked_add(GRANT_MS).ok_or(Clock)?;
        Ok(next)
    }

    fn validate(&self, p: &RunPolicy) -> Result<()> {
        if self.binding.policy_digest != p.digest().map_err(|_| Invalid)?
            || self.stages.len() != p.stages.len()
            || self.valid_from_ms < p.genesis_unix_ms
            || (self.v == 0) != (self.parent_v == ZERO)
            || self.valid_from_ms.checked_add(GRANT_MS) != Some(self.valid_until_ms)
            || self.admissions.len() > SLOTS
            || self.exclusions.len() > SLOTS
        {
            return Err(Invalid);
        }
        let mut slots = BTreeSet::new();
        for (&(i, key), a) in &self.admissions {
            let s = self.stages.get(i as usize).ok_or(Invalid)?;
            if a.slot as usize >= SLOTS
                || !slots.insert(a.slot)
                || (a.retired && s.members.contains_key(&key))
            {
                return Err(Invalid);
            }
        }
        for (i, stage) in self.stages.iter().enumerate() {
            let i = i as u16;
            let config = &p.stages[i as usize];
            if !stage.established
                || stage.members.len() > SLOTS
                || stage
                    .members
                    .values()
                    .filter(|m| m.mode == AveragingMode::Normal)
                    .count()
                    > 256
            {
                return Err(Invalid);
            }
            if self.v == 0 {
                for key in config
                    .small_pins
                    .as_ref()
                    .map_or(config.seed_keys.as_slice(), |pins| pins.as_slice())
                {
                    let m = stage.members.get(key).ok_or(Invalid)?;
                    if m.mode != AveragingMode::Normal
                        || m.restricted
                        || self.exclusions.contains(key)
                        || m.baseline() != fixed(p, i, key)
                    {
                        return Err(Invalid);
                    }
                }
            }
            let mut order = BTreeSet::new();
            for (&key, m) in &stage.members {
                let configured = fixed(p, i, &key);
                if !self.admissions.contains_key(&(i, key))
                    || m.seed != (configured && p.mode != RunMode::Experimental)
                    || (configured
                        && (m.mode != AveragingMode::Normal
                            || !matches!(m.tier, Tier::Trusted | Tier::Provisional)))
                    || (m.tier == Tier::Provisional && p.mode != RunMode::Experimental)
                    || (m.tier == Tier::Trusted && p.mode == RunMode::Experimental)
                    || (m.mode != AveragingMode::Normal && m.tier != Tier::Newcomer)
                    || (self.v == 0 && !configured && m.tier != Tier::Newcomer)
                    || (p.mode == RunMode::Small
                        && m.mode == AveragingMode::Normal
                        && !config.small_pins.ok_or(Invalid)?.contains(&key))
                    || m.trial_order.is_some_and(|x| x >= 256 || !order.insert(x))
                    || (m.pass_eligible && m.tier != Tier::Probationary)
                {
                    return Err(Invalid);
                }
            }
        }
        Ok(())
    }

    fn member(&self, i: u16, key: &PeerId) -> Option<Member> {
        let m = *self.stages.get(i as usize)?.members.get(key)?;
        (!m.restricted && !self.exclusions.contains(key)).then_some(m)
    }

    fn writers(&self) -> impl Iterator<Item = (u16, PeerId)> + '_ {
        self.stages.iter().enumerate().flat_map(move |(i, s)| {
            let stage = i as u16;
            s.members.iter().filter_map(move |(&key, m)| {
                (m.mode == AveragingMode::Normal && self.member(stage, &key).is_some())
                    .then_some((stage, key))
            })
        })
    }

    /// Exact version-one body, including four independently domain-separated table roots.
    pub fn canonical_bytes(&self, p: &RunPolicy) -> Result<Vec<u8>> {
        self.validate(p)?;
        let mut stages = Vec::new();
        let mut continuity = Vec::new();
        count(&mut stages, self.stages.len());
        count(&mut continuity, self.stages.len());
        for (i, s) in self.stages.iter().enumerate() {
            let i = i as u16;
            stages.extend(i.to_le_bytes());
            stages.push(s.established as u8);
            count(&mut stages, s.members.len());
            continuity.extend(i.to_le_bytes());
            let live = s
                .members
                .keys()
                .filter(|k| self.member(i, k).is_some())
                .count();
            count(&mut continuity, live);
            for (&key, m) in &s.members {
                stages.extend(key);
                m.encode(&mut stages);
                if self.member(i, &key).is_some() {
                    let mut standing = *m;
                    if !fixed(p, i, &key) {
                        standing.tier = Tier::Newcomer;
                    }
                    standing.trial_order = None;
                    standing.pass_eligible = false;
                    continuity.extend(key);
                    standing.encode(&mut continuity);
                }
            }
        }
        let mut admissions = Vec::new();
        count(&mut admissions, self.admissions.len());
        for (&(i, key), a) in &self.admissions {
            admissions.extend(i.to_le_bytes());
            admissions.extend(key);
            admissions.extend(a.slot.to_le_bytes());
            admissions.push(a.retired as u8);
        }
        let mut exclusions = Vec::new();
        count(&mut exclusions, self.exclusions.len());
        for key in &self.exclusions {
            exclusions.extend(key);
        }
        let mut b = self.binding.prefix();
        b.extend(self.v.to_le_bytes());
        b.extend(self.parent_v);
        b.extend(self.valid_from_ms.to_le_bytes());
        b.extend(self.valid_until_ms.to_le_bytes());
        b.extend(domain_hash("stages3", &stages));
        b.extend(domain_hash("admissions3", &admissions));
        b.extend(domain_hash("exclusions3", &exclusions));
        b.extend(domain_hash("continuity3", &continuity));
        b.extend(self.trial_key);
        Ok(b)
    }

    /// Signed grant digest V.
    pub fn digest(&self, p: &RunPolicy) -> Result<Digest> {
        Ok(domain_hash("view3", &self.canonical_bytes(p)?))
    }
}

/// Operator certificate over a view digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignedAuthorityView {
    /// Self-contained unsigned tables.
    pub view: AuthorityView,
    /// Direct Ed25519 signature over V.
    pub signature: [u8; 64],
}
fn verify(p: &RunPolicy, d: &Digest, sig: &[u8; 64]) -> Result<()> {
    PublicKey::from_bytes(&p.operator_key)
        .map_err(|_| Invalid)?
        .verify(d, &Signature::from_bytes(sig))
        .map_err(|_| Invalid)
}
impl SignedAuthorityView {
    /// Signs the canonical digest. The operator must reserve its sequence before publication.
    pub fn sign(view: AuthorityView, p: &RunPolicy, key: &SecretKey) -> Result<Self> {
        let signature = key.sign(&view.digest(p)?).to_bytes();
        Ok(Self { view, signature })
    }
    /// Rebuilds all roots and verifies against the pinned key.
    pub fn verify(&self, p: &RunPolicy) -> Result<Digest> {
        let v = self.view.digest(p)?;
        verify(p, &v, &self.signature)?;
        Ok(v)
    }
}

/// Signed checkpoint body. Empty runs are committed through the input root and closed count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checkpoint {
    /// Organization, run and policy.
    pub binding: Binding,
    /// Sequence of sealed transitions.
    pub i: u64,
    /// Preceding checkpoint digest.
    pub parent_c: Digest,
    /// Certified view digest.
    pub v_digest: Digest,
    /// Number of closed score hours.
    pub closed_hours: u64,
    /// Ordered projection commitment.
    pub input_root: Digest,
    /// Complete state manifest commitment.
    pub state_root: Digest,
}
impl Checkpoint {
    /// Exact checkpoint body in protocol order.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut b = self.binding.prefix();
        b.extend(self.i.to_le_bytes());
        b.extend(self.parent_c);
        b.extend(self.v_digest);
        b.extend(self.closed_hours.to_le_bytes());
        b.extend(self.input_root);
        b.extend(self.state_root);
        b
    }
    /// Signed checkpoint digest.
    pub fn digest(&self) -> Digest {
        domain_hash("checkpoint3", &self.canonical_bytes())
    }
}

/// Sealed operator history.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignedCheckpoint {
    /// Canonical checkpoint fields.
    pub checkpoint: Checkpoint,
    /// Ed25519 signature over the checkpoint digest.
    pub signature: [u8; 64],
}
impl SignedCheckpoint {
    /// Signs a checkpoint digest directly.
    pub fn sign(checkpoint: Checkpoint, key: &SecretKey) -> Self {
        let signature = key.sign(&checkpoint.digest()).to_bytes();
        Self {
            checkpoint,
            signature,
        }
    }
    /// Verifies the signature and immutable policy commitment.
    pub fn verify(&self, p: &RunPolicy) -> Result<Digest> {
        if self.checkpoint.binding.policy_digest != p.digest().map_err(|_| Invalid)? {
            return Err(Invalid);
        }
        let d = self.checkpoint.digest();
        verify(p, &d, &self.signature)?;
        Ok(d)
    }
}

/// Retained sealed buckets, newest first.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScoreState {
    /// Distinct successes per closed hour, capped at sixteen.
    pub buckets: [u8; 16],
    /// Pass qualification accumulated while probationary.
    pub passes: u8,
}
impl ScoreState {
    /// Integer score at the current seal.
    pub fn score(&self) -> u32 {
        const D: [u32; 16] = [
            1024, 861, 724, 609, 512, 431, 362, 304, 256, 215, 181, 152, 128, 108, 91, 76,
        ];
        self.buckets
            .iter()
            .zip(D)
            .map(|(&c, d)| 100 * u32::from(c.min(16)) * d / 1024)
            .sum()
    }
    /// Consecutive empty cuts, equivalent to individual closures even for very large gaps.
    pub fn close_empty(&mut self, n: u64) {
        if n == 0 {
            return;
        }
        let n = n.min(16) as usize;
        self.buckets.rotate_right(n);
        self.buckets[..n].fill(0);
        if self.score() < 400 {
            self.passes = 0;
        }
    }
}

/// Complete sealed Wave 0 state. The signed view supplies the registry, latch and exclusions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedState {
    /// Genesis view digest, retained across gaps.
    pub genesis_v: Digest,
    /// Per-stage, per-key closed buckets.
    pub scores: BTreeMap<(u16, PeerId), ScoreState>,
    /// Cumulative fact producers during the named hour, including departed writers.
    pub writers: BTreeSet<(u16, PeerId)>,
    /// Score hour of the writer set.
    pub writer_epoch: u64,
}
impl SealedState {
    /// Commits all state, including the governing view and genesis identity.
    pub fn root(&self, v: Digest) -> Result<Digest> {
        if self.scores.len() > SLOTS || self.writers.len() > 4096 {
            return Err(Capacity);
        }
        let mut b = self.genesis_v.to_vec();
        b.extend(v);
        b.extend(self.writer_epoch.to_le_bytes());
        count(&mut b, self.writers.len());
        for &(i, k) in &self.writers {
            b.extend(i.to_le_bytes());
            b.extend(k);
        }
        count(&mut b, self.scores.len());
        for (&(i, k), s) in &self.scores {
            if s.passes > 2 || s.buckets.iter().any(|c| *c > 16) {
                return Err(Invalid);
            }
            b.extend(i.to_le_bytes());
            b.extend(k);
            b.extend(s.buckets);
            b.push(s.passes);
        }
        Ok(domain_hash("state3", &b))
    }
    /// Ages every sealed score without consulting live peers.
    pub fn close_empty(&mut self, n: u64) {
        for score in self.scores.values_mut() {
            score.close_empty(n)
        }
    }
    /// Updates the cumulative hourly writer set across a view transition, preserving eligible
    /// writers from `prior` whenever `view` activates midway through a new score hour.
    pub fn include_transition(
        &mut self,
        prior: &AuthorityView,
        view: &AuthorityView,
        policy: &RunPolicy,
    ) -> Result<()> {
        let elapsed = view
            .valid_from_ms
            .checked_sub(policy.genesis_unix_ms)
            .ok_or(Sequence)?;
        let epoch = elapsed / policy.score_period_ms;
        if self.writer_epoch < epoch && !elapsed.is_multiple_of(policy.score_period_ms) {
            self.writer_epoch = epoch;
            self.writers = prior.writers().collect();
        }
        self.include_view(view, policy)
    }

    /// Incorporates writers before signing. All views within an hour share the same cap.
    pub fn include_view(&mut self, view: &AuthorityView, p: &RunPolicy) -> Result<()> {
        view.validate(p)?;
        let epoch = (view.valid_from_ms - p.genesis_unix_ms) / p.score_period_ms;
        if epoch < self.writer_epoch {
            return Err(Sequence);
        }
        let mut writers = if epoch == self.writer_epoch {
            self.writers.clone()
        } else {
            BTreeSet::new()
        };
        writers.extend(view.writers());
        let mut totals = [0u16; 16];
        for &(i, k) in &writers {
            if !view.admissions.contains_key(&(i, k)) {
                return Err(Invalid);
            }
            let n = totals.get_mut(i as usize).ok_or(Invalid)?;
            *n += 1;
            if *n > 256 {
                return Err(Capacity);
            }
        }
        self.writers = writers;
        self.writer_epoch = epoch;
        Ok(())
    }
}

/// A complete downloadable transition. Empty counts are signed through `input_root`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthoritySnapshot {
    /// Operator-certified view and tables.
    pub grant: SignedAuthorityView,
    /// Head certificate.
    pub seal: SignedCheckpoint,
    /// Fully materialized state.
    pub state: SealedState,
    /// Number of consecutive empty cuts in this transition, zero for events or ordinary cuts.
    pub empty_cuts: u64,
    /// Canonical projection bytes supplied by the sealer for nonempty transitions.
    pub inputs: Vec<u8>,
}
impl AuthoritySnapshot {
    /// Projection root, binding the signed empty count separately from ordinary records.
    pub fn input_root(empty_cuts: u64, inputs: &[u8]) -> Result<Digest> {
        if empty_cuts > 0 && !inputs.is_empty() {
            return Err(Invalid);
        }
        let mut b = empty_cuts.to_le_bytes().to_vec();
        b.extend(
            u32::try_from(inputs.len())
                .map_err(|_| Capacity)?
                .to_le_bytes(),
        );
        b.extend(inputs);
        Ok(domain_hash("inputs3", &b))
    }
    pub(crate) fn verify(&self, p: &RunPolicy, b: Binding) -> Result<Digest> {
        self.verify_with_state_root(p, b, None, true)
    }

    /// Verifies the snapshot using either the inline Wave 0 `SealedState::root` (`None`) or an
    /// independently verified Wave 3 paged manifest root `H("state3", manifest_bytes)` (`Some`).
    ///
    /// When `require_inputs_match` is `false` (self-contained compacted paged snapshot handoff),
    /// `input_root` is still strictly verified whenever `empty_cuts > 0` or `!self.inputs.is_empty()`.
    pub(crate) fn verify_with_state_root(
        &self,
        p: &RunPolicy,
        b: Binding,
        manifest_state_root: Option<Digest>,
        require_inputs_match: bool,
    ) -> Result<Digest> {
        let c = &self.seal.checkpoint;
        let v = &self.grant.view;
        if c.binding != b || v.binding != b || c.v_digest != self.grant.verify(p)? {
            return Err(Invalid);
        }
        let digest = self.seal.verify(p)?;
        let expected_state_root = match manifest_state_root {
            Some(root) => root,
            None => self.state.root(c.v_digest)?,
        };
        if (require_inputs_match || self.empty_cuts > 0 || !self.inputs.is_empty())
            && c.input_root != Self::input_root(self.empty_cuts, &self.inputs)?
        {
            return Err(Invalid);
        }
        if self.empty_cuts > c.closed_hours
            || c.state_root != expected_state_root
            || (c.i == 0) != (c.parent_c == ZERO)
            || self
                .state
                .scores
                .keys()
                .any(|k| !v.admissions.contains_key(k))
        {
            return Err(Invalid);
        }
        let mut state = self.state.clone();
        state.include_view(v, p)?;
        if state != self.state {
            return Err(Invalid);
        }
        Ok(digest)
    }
}

/// Identifies which set of rights applies to a pinned agreement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Profile {
    /// Time-bounded standard service.
    Fresh = 0,
    /// Non-expiring continuity service, no positive history or trials.
    Standing = 1,
}

/// Individual privileges checked again at acceptance and use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Privilege {
    /// Ordinary Normal contribution.
    Send,
    /// Receive-only Client or Observer.
    Follow,
    /// Coordinate or reduce.
    Reduce,
    /// Serve a backup chunk.
    Backup,
    /// Participate in a trial.
    Trial,
    /// Sign an attestation.
    Attest,
    /// Sole positive snapshot provided to the other Small pin.
    HealingSource,
    /// Isolated receive-only recovery of the other Small pin.
    HealingReceiver,
    /// Cast an organization vote.
    Vote,
}

/// Result before acquiring a lease or freezing credit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageReadiness {
    /// Sufficient eligible live keys in this mode.
    Ready,
    /// Multiple seekers but insufficient eligible capacity.
    DegradedNoReducers,
    /// No other eligible partner.
    DegradedSoloSkip,
    /// No common permitted profile.
    ViewUnavailable,
}

/// An authenticated common view held through the original absolute deadline.
#[derive(Clone, Debug)]
pub struct Grant {
    issuer: Arc<()>,
    roles: Vec<(u16, PeerId, Privilege)>,
    view: Arc<AuthorityView>,
    digest: Digest,
    profile: Profile,
    deadline: u64,
}
impl Grant {
    /// Certified digest to bind into the agreement.
    pub fn digest(&self) -> Digest {
        self.digest
    }
    /// Fresh or standing.
    pub fn profile(&self) -> Profile {
        self.profile
    }
    /// Pinned view sequence.
    pub fn sequence(&self) -> u64 {
        self.view.v
    }
    /// Original absolute deadline in trusted UTC milliseconds.
    pub fn deadline_ms(&self) -> u64 {
        self.deadline
    }
}

/// Verified history with immutable genesis, two recent grants and one staged successor.
pub struct AuthorityStore {
    issuer: Arc<()>,
    policy: RunPolicy,
    clock: ScoreClock,
    head: AuthoritySnapshot,
    genesis: Arc<AuthorityView>,
    active: Arc<AuthorityView>,
    previous: Option<Arc<AuthorityView>>,
    staged: Option<Arc<AuthorityView>>,
    vetoes: BTreeSet<PeerId>,
    halted: bool,
}

impl AuthorityStore {
    /// Installs only an independently verified genesis, bound to the trusted run.
    pub fn new(
        binding: Binding,
        policy: RunPolicy,
        genesis: AuthoritySnapshot,
        utc_floor: u64,
    ) -> Result<Self> {
        Self::new_internal(binding, policy, genesis, None, utc_floor)
    }

    /// Installs an independently verified genesis whose `state_root` commits to a verified
    /// §11.3 paged checkpoint manifest (`H("state3", manifest_bytes)`).
    pub fn new_paged(
        binding: Binding,
        policy: RunPolicy,
        genesis: AuthoritySnapshot,
        manifest_state_root: Digest,
        utc_floor: u64,
    ) -> Result<Self> {
        Self::new_internal(
            binding,
            policy,
            genesis,
            Some(manifest_state_root),
            utc_floor,
        )
    }

    fn new_internal(
        binding: Binding,
        policy: RunPolicy,
        genesis: AuthoritySnapshot,
        manifest_state_root: Option<Digest>,
        utc_floor: u64,
    ) -> Result<Self> {
        genesis.verify_with_state_root(&policy, binding, manifest_state_root, true)?;
        let c = &genesis.seal.checkpoint;
        if c.i != 0
            || c.closed_hours != 0
            || genesis.grant.view.v != 0
            || genesis.state.genesis_v != c.v_digest
            || !genesis.state.scores.is_empty()
            || !genesis.inputs.is_empty()
        {
            return Err(Invalid);
        }
        let active = Arc::new(genesis.grant.view.clone());
        Ok(Self {
            issuer: Arc::new(()),
            clock: ScoreClock::new(&policy, utc_floor)?,
            policy,
            head: genesis,
            genesis: active.clone(),
            active,
            previous: None,
            staged: None,
            vetoes: BTreeSet::new(),
            halted: false,
        })
    }
    /// Last verified closed history. Local vetoes never mutate this value.
    pub fn head(&self) -> &AuthoritySnapshot {
        &self.head
    }
    /// Read the current score clock and its persistence floor.
    pub fn clock(&self) -> &ScoreClock {
        &self.clock
    }
    /// Immutable run policy bound to this store.
    pub fn policy(&self) -> &RunPolicy {
        &self.policy
    }
    /// Returns `true` if a certified fork permanently halted service.
    pub fn is_halted(&self) -> bool {
        self.halted
    }
    /// Permanently installed local vetoes.
    pub fn vetoes(&self) -> &BTreeSet<PeerId> {
        &self.vetoes
    }
    /// A verified genesis establishes every configured stage permanently.
    pub fn established(&self, stage: u16) -> bool {
        self.genesis
            .stages
            .get(stage as usize)
            .is_some_and(|s| s.established)
    }
    fn live(&self) -> Result<u64> {
        if self.halted {
            return Err(ForkDetected);
        }
        self.clock.now_ms()
    }
    /// Updates trusted time, activating a staged grant only after the lower bound reaches it.
    pub fn observe_time(&mut self, utc: Option<u64>, mono: Duration) -> Result<()> {
        if self.halted {
            return Err(ForkDetected);
        }
        let t = self.clock.observe(utc, mono)?;
        if self
            .staged
            .as_ref()
            .is_some_and(|v| v.valid_from_ms <= t - self.clock.error)
        {
            self.previous = Some(std::mem::replace(
                &mut self.active,
                self.staged.take().unwrap(),
            ));
        }
        Ok(())
    }
    /// Applies an already verified conflict immediately, independent of checkpoint timing.
    pub fn install_local_veto(&mut self, key: PeerId) {
        self.vetoes.insert(key);
    }
    /// Installs a successive sealed event or a counted empty transition.
    pub fn install(&mut self, next: AuthoritySnapshot) -> Result<()> {
        self.advance_internal(next, false, None, true)
    }
    /// Installs a complete signed snapshot across a gap, trusting the pinned signer for skipped parents.
    pub fn catch_up(&mut self, next: AuthoritySnapshot) -> Result<()> {
        self.advance_internal(next, true, None, true)
    }
    /// Installs a successive verified §11.3 paged checkpoint snapshot.
    pub fn install_paged(
        &mut self,
        next: AuthoritySnapshot,
        manifest_state_root: Digest,
    ) -> Result<()> {
        self.advance_internal(next, false, Some(manifest_state_root), false)
    }
    /// Installs a self-contained verified §11.3 paged checkpoint snapshot across a gap.
    pub fn catch_up_paged(
        &mut self,
        next: AuthoritySnapshot,
        manifest_state_root: Digest,
    ) -> Result<()> {
        self.advance_internal(next, true, Some(manifest_state_root), false)
    }

    fn advance_internal(
        &mut self,
        next: AuthoritySnapshot,
        gap: bool,
        manifest_state_root: Option<Digest>,
        require_inputs_match: bool,
    ) -> Result<()> {
        let now = self.live()?;
        let old = &self.head.seal.checkpoint;
        let prior = &self.head.grant.view;
        let c = &next.seal.checkpoint;
        let v = &next.grant.view;
        let d = next.verify_with_state_root(
            &self.policy,
            old.binding,
            manifest_state_root,
            require_inputs_match,
        )?;
        let parent = old.digest();
        if parent == d {
            return Ok(());
        }
        if c.i == old.i
            || (c.i.checked_add(1) == Some(old.i) && old.parent_c != d)
            || (v.v == prior.v && c.v_digest != old.v_digest)
            || (v.v.checked_add(1) == Some(prior.v) && prior.parent_v != c.v_digest)
            || self
                .candidates()
                .chain(self.staged.iter())
                .any(|known| known.v == v.v && **known != *v)
        {
            self.halted = true;
            return Err(ForkDetected);
        }
        let di = c.i.checked_sub(old.i).ok_or(Sequence)?;
        let dv = v.v.checked_sub(prior.v).ok_or(Sequence)?;
        let dh = c
            .closed_hours
            .checked_sub(old.closed_hours)
            .ok_or(Sequence)?;
        if (di == 1 && c.parent_c != parent)
            || (dv == 1 && v.parent_v != old.v_digest)
            || next.state.genesis_v != self.head.state.genesis_v
        {
            self.halted = true;
            return Err(ForkDetected);
        }
        let empty_zero_input_root = AuthoritySnapshot::input_root(0, &[])?;
        let has_empty_inputs = next.inputs.is_empty()
            && (require_inputs_match || c.input_root == empty_zero_input_root);
        if (!gap && di != 1)
            || dv > di
            || v.valid_from_ms < prior.valid_from_ms
            || (di == 1 && dh == 0 && next.state.scores != self.head.state.scores)
            || (di == 1 && dh > 0 && has_empty_inputs && next.empty_cuts != dh)
            || (di == 1 && dh > 1 && next.empty_cuts != dh)
            || (di == 1 && next.empty_cuts != 0 && next.empty_cuts != dh)
        {
            return Err(Sequence);
        }
        if c.closed_hours > 0 && now < self.clock.delivery_cutoff_ms(c.closed_hours - 1)? {
            return Err(Sequence);
        }
        if !v.exclusions.is_superset(&prior.exclusions)
            || prior.admissions.iter().any(|(k, a)| {
                !v.admissions
                    .get(k)
                    .is_some_and(|b| a.slot == b.slot && (!a.retired || b.retired))
            })
            || (next.state.writer_epoch == self.head.state.writer_epoch
                && !next.state.writers.is_superset(&self.head.state.writers))
        {
            return Err(Invalid);
        }
        if dv == 1 {
            let mut required = self.head.state.clone();
            required.include_transition(prior, v, &self.policy)?;
            if !next.state.writers.is_superset(&required.writers) {
                return Err(Invalid);
            }
        }
        if next.empty_cuts >= 16
            && (next
                .state
                .scores
                .values()
                .any(|s| *s != ScoreState::default())
                || v.stages.iter().enumerate().any(|(i, stage)| {
                    stage.members.iter().any(|(key, m)| {
                        !fixed(&self.policy, i as u16, key) && m.tier != Tier::Newcomer
                    })
                }))
        {
            return Err(Invalid);
        }
        if di == 1 && next.empty_cuts > 0 {
            let mut aged = self.head.state.clone();
            aged.close_empty(dh);
            if aged.scores != next.state.scores {
                return Err(Invalid);
            }
        }
        if dv > 0 {
            let grant = Arc::new(v.clone());
            if now - self.clock.error < v.valid_from_ms {
                self.staged = Some(grant);
            } else {
                self.staged = None;
                self.previous = Some(std::mem::replace(&mut self.active, grant));
            }
        }
        self.head = next;
        Ok(())
    }

    fn candidates(&self) -> impl Iterator<Item = &Arc<AuthorityView>> {
        std::iter::once(&self.active)
            .chain(self.previous.iter())
            .chain(std::iter::once(&self.genesis))
    }
    /// Current, previous and immutable genesis digests, newest first.
    pub fn advertised(&self) -> Result<Vec<Digest>> {
        self.live()?;
        let mut result = self
            .candidates()
            .map(|v| v.digest(&self.policy))
            .collect::<Result<Vec<_>>>()?;
        result.dedup();
        Ok(result)
    }

    fn permitted(
        &self,
        v: &AuthorityView,
        profile: Profile,
        i: u16,
        key: PeerId,
        role: Privilege,
    ) -> bool {
        if self.vetoes.contains(&key) || self.head.grant.view.exclusions.contains(&key) {
            return false;
        }
        let Some(m) = v.member(i, &key) else {
            return false;
        };
        let normal = m.mode == AveragingMode::Normal;
        let baseline = m.baseline() && (profile == Profile::Fresh || fixed(&self.policy, i, &key));
        match role {
            Privilege::HealingSource | Privilege::HealingReceiver => {
                normal
                    && self.policy.stages[i as usize]
                        .small_pins
                        .is_some_and(|pins| pins.contains(&key))
            }
            Privilege::Send => normal,
            Privilege::Follow => !normal,
            Privilege::Reduce | Privilege::Backup => baseline,
            Privilege::Attest => baseline && profile == Profile::Fresh,
            Privilege::Vote => {
                baseline && profile == Profile::Fresh && self.policy.mode == RunMode::Production
            }
            Privilege::Trial => {
                normal
                    && profile == Profile::Fresh
                    && m.tier == Tier::Probationary
                    && m.pass_eligible
                    && m.trial_order.is_some()
            }
        }
    }
    fn allowed(
        &self,
        v: &AuthorityView,
        profile: Profile,
        i: u16,
        key: PeerId,
        role: Privilege,
    ) -> bool {
        self.permitted(v, profile, i, key, role)
            && self.permitted(&self.active, profile, i, key, role)
            && self.permitted(&self.head.grant.view, profile, i, key, role)
    }
    fn fits(&self, v: &AuthorityView, profile: Profile, deadline: u64) -> Result<bool> {
        let now = self.live()?;
        if now >= deadline || now - self.clock.error < v.valid_from_ms {
            return Ok(false);
        }
        Ok(profile == Profile::Standing
            || deadline.checked_add(self.clock.error).ok_or(Clock)? < v.valid_until_ms)
    }
    // Every ordinary stage must have live capacity in the pinned grant *and* still
    // have it after applying newer restrictions. A sender losing baseline status
    // can invalidate capacity even if its explicit Send role has not changed.
    fn group_allowed(
        &self,
        view: &AuthorityView,
        profile: Profile,
        roles: &[(u16, PeerId, Privilege)],
    ) -> bool {
        if !roles
            .iter()
            .all(|&(i, k, r)| self.allowed(view, profile, i, k, r))
        {
            return false;
        }
        if roles
            .iter()
            .any(|r| matches!(r.2, Privilege::HealingSource | Privilege::HealingReceiver))
        {
            return matches!(roles, [(i, a, Privilege::HealingSource), (j, b, Privilege::HealingReceiver)]
                | [(i, a, Privilege::HealingReceiver), (j, b, Privilege::HealingSource)]
                if i == j && a != b);
        }
        let mut stages = BTreeMap::<u16, Vec<PeerId>>::new();
        for &(stage, key, _) in roles {
            stages.entry(stage).or_default().push(key);
        }
        stages
            .into_iter()
            .all(|(i, live)| self.capacity(view, i, &live, None, profile) == StageReadiness::Ready)
    }

    /// Pins the newest compatible digest, preferring fresh grants. Every participant must
    /// be permitted both by the pinned view and by the latest restrictions.
    pub fn seek(&self, common: &[Digest], roles: &[(u16, PeerId, Privilege)]) -> Result<Grant> {
        if roles.is_empty() || roles.len() > SLOTS {
            return Err(ViewUnavailable);
        }
        let deadline = self
            .live()?
            .checked_add(self.policy.limits.round_ms)
            .ok_or(Clock)?;
        for profile in [Profile::Fresh, Profile::Standing] {
            for view in self.candidates() {
                let digest = view.digest(&self.policy)?;
                if common.contains(&digest)
                    && self.fits(view, profile, deadline)?
                    && self.group_allowed(view, profile, roles)
                {
                    return Ok(Grant {
                        issuer: self.issuer.clone(),
                        roles: roles.to_vec(),
                        view: view.clone(),
                        digest,
                        profile,
                        deadline,
                    });
                }
            }
        }
        Err(ViewUnavailable)
    }
    /// Rechecks all pinned roles through D without extending the original window.
    pub fn accept(&self, grant: &Grant, roles: &[(u16, PeerId, Privilege)]) -> Result<()> {
        if !Arc::ptr_eq(&grant.issuer, &self.issuer)
            || roles != grant.roles
            || grant.view.binding != self.active.binding
            || grant.view.v > self.active.v
            || !self.fits(&grant.view, grant.profile, grant.deadline)?
            || !self.group_allowed(&grant.view, grant.profile, roles)
        {
            return Err(ViewUnavailable);
        }
        Ok(())
    }
    /// Counts distinct eligible live Normals. A healing pin is receive-only and excluded
    /// from ordinary capacity. The Small exception authorizes only an isolated snapshot.
    pub fn evaluate_stage_readiness(
        &self,
        stage: u16,
        live_seekers: &[PeerId],
        healing_pin: Option<PeerId>,
        profile: Profile,
    ) -> StageReadiness {
        let unavailable = StageReadiness::ViewUnavailable;
        let Ok(now) = self.live() else {
            return unavailable;
        };
        let Some(deadline) = now.checked_add(self.policy.limits.round_ms) else {
            return unavailable;
        };
        if self.fits(&self.active, profile, deadline) != Ok(true) {
            return unavailable;
        }
        self.capacity(&self.active, stage, live_seekers, healing_pin, profile)
    }

    fn capacity(
        &self,
        view: &AuthorityView,
        stage: u16,
        live_seekers: &[PeerId],
        healing_pin: Option<PeerId>,
        profile: Profile,
    ) -> StageReadiness {
        use StageReadiness::{DegradedNoReducers, DegradedSoloSkip, Ready};
        let Some(s) = self.policy.stages.get(stage as usize) else {
            return StageReadiness::ViewUnavailable;
        };
        let allowed = |k, r| self.allowed(view, profile, stage, k, r);
        let live: BTreeSet<_> = live_seekers
            .iter()
            .copied()
            .filter(|&k| Some(k) != healing_pin && allowed(k, Privilege::Send))
            .collect();
        let baselines = live
            .iter()
            .filter(|&&k| allowed(k, Privilege::Reduce))
            .count();
        let ready = match self.policy.mode {
            RunMode::Production => baselines >= 2,
            RunMode::Experimental => {
                live.iter()
                    .filter(|&&k| fixed(&self.policy, stage, &k) && allowed(k, Privilege::Reduce))
                    .count()
                    >= 2
            }
            RunMode::Small => {
                let pins = s.small_pins.expect("validated policy");
                if let Some(other) = healing_pin {
                    pins.contains(&other)
                        && allowed(other, Privilege::Send)
                        && live.len() == 1
                        && live.iter().all(|k| pins.contains(k))
                } else {
                    pins.iter().all(|k| live.contains(k))
                        && s.seed_keys.iter().any(|&k| allowed(k, Privilege::Reduce))
                }
            }
        };
        if ready {
            Ready
        } else if live.len() < 2 {
            DegradedSoloSkip
        } else {
            DegradedNoReducers
        }
    }
}

/// Material for sealing a transition with the operator's key.
impl AuthoritySnapshot {
    /// Constructs the initial complete zero-hour checkpoint.
    pub fn genesis(view: AuthorityView, p: &RunPolicy, key: &SecretKey) -> Result<Self> {
        Self::genesis_internal(view, p, key, None)
    }

    /// Constructs the initial complete zero-hour checkpoint committing to a §11.3 paged
    /// manifest `state_root = H("state3", manifest_bytes)`.
    pub fn genesis_with_state_root(
        view: AuthorityView,
        p: &RunPolicy,
        key: &SecretKey,
        manifest_state_root: Digest,
    ) -> Result<Self> {
        Self::genesis_internal(view, p, key, Some(manifest_state_root))
    }

    fn genesis_internal(
        view: AuthorityView,
        p: &RunPolicy,
        key: &SecretKey,
        manifest_state_root: Option<Digest>,
    ) -> Result<Self> {
        if view.v != 0 {
            return Err(Sequence);
        }
        let state = SealedState {
            genesis_v: view.digest(p)?,
            scores: BTreeMap::new(),
            writers: BTreeSet::new(),
            writer_epoch: 0,
        };
        Self::certify_internal(None, view, p, key, state, 0, vec![], manifest_state_root)
    }

    /// Seals an event, one ordinary cut, or a counted run of missed cuts. Pass an empty
    /// projection for missed cuts. Reserve the operator sequence before publishing.
    pub fn successor(
        &self,
        view: AuthorityView,
        p: &RunPolicy,
        key: &SecretKey,
        closed_hours: u64,
        inputs: Vec<u8>,
        state: SealedState,
    ) -> Result<Self> {
        self.successor_internal(view, p, key, closed_hours, inputs, state, None)
    }

    /// Seals a successor transition whose `state_root` commits to a §11.3 paged checkpoint
    /// manifest (`H("state3", manifest_bytes)`).
    #[allow(clippy::too_many_arguments)]
    pub fn successor_with_state_root(
        &self,
        view: AuthorityView,
        p: &RunPolicy,
        key: &SecretKey,
        closed_hours: u64,
        inputs: Vec<u8>,
        state: SealedState,
        manifest_state_root: Digest,
    ) -> Result<Self> {
        self.successor_internal(
            view,
            p,
            key,
            closed_hours,
            inputs,
            state,
            Some(manifest_state_root),
        )
    }

    /// Computes the exact post-aging, post-transition `(SealedState, empty_cuts)` for a
    /// successor without signing any throwaway checkpoint with the operator key.
    pub fn project_successor_state(
        &self,
        view: &AuthorityView,
        p: &RunPolicy,
        closed_hours: u64,
        inputs: &[u8],
        mut state: SealedState,
    ) -> Result<(SealedState, u64)> {
        p.validate().map_err(|_| Invalid)?;
        let delta = closed_hours
            .checked_sub(self.seal.checkpoint.closed_hours)
            .ok_or(Sequence)?;
        let empty_cuts = if inputs.is_empty() {
            state.close_empty(delta);
            delta
        } else {
            if delta > 1 {
                return Err(Sequence);
            }
            0
        };
        state.include_transition(&self.grant.view, view, p)?;
        let _ = view.digest(p)?;
        Ok((state, empty_cuts))
    }

    #[allow(clippy::too_many_arguments)]
    fn successor_internal(
        &self,
        view: AuthorityView,
        p: &RunPolicy,
        key: &SecretKey,
        closed_hours: u64,
        inputs: Vec<u8>,
        mut state: SealedState,
        manifest_state_root: Option<Digest>,
    ) -> Result<Self> {
        let delta = closed_hours
            .checked_sub(self.seal.checkpoint.closed_hours)
            .ok_or(Sequence)?;
        if inputs.is_empty() {
            state.close_empty(delta)
        } else if delta > 1 {
            return Err(Sequence);
        }
        Self::certify_internal(
            Some(self),
            view,
            p,
            key,
            state,
            closed_hours,
            inputs,
            manifest_state_root,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn certify_internal(
        parent: Option<&Self>,
        view: AuthorityView,
        p: &RunPolicy,
        key: &SecretKey,
        mut state: SealedState,
        closed_hours: u64,
        inputs: Vec<u8>,
        manifest_state_root: Option<Digest>,
    ) -> Result<Self> {
        if key.public().as_bytes() != &p.operator_key {
            return Err(Invalid);
        }
        let (i, parent_c, previous_hours) = if let Some(s) = parent {
            let c = &s.seal.checkpoint;
            (
                c.i.checked_add(1).ok_or(Sequence)?,
                c.digest(),
                c.closed_hours,
            )
        } else {
            (0, ZERO, 0)
        };
        let empty_cuts = if inputs.is_empty() {
            closed_hours.checked_sub(previous_hours).ok_or(Sequence)?
        } else {
            0
        };
        if let Some(parent) = parent {
            p.validate().map_err(|_| Invalid)?;
            state.include_transition(&parent.grant.view, &view, p)?;
        } else {
            state.include_view(&view, p)?;
        }
        let v_digest = view.digest(p)?;
        let state_root = match manifest_state_root {
            Some(root) => root,
            None => state.root(v_digest)?,
        };
        let checkpoint = Checkpoint {
            binding: view.binding,
            i,
            parent_c,
            v_digest,
            closed_hours,
            input_root: Self::input_root(empty_cuts, &inputs)?,
            state_root,
        };
        Ok(Self {
            grant: SignedAuthorityView::sign(view, p, key)?,
            seal: SignedCheckpoint::sign(checkpoint, key),
            state,
            empty_cuts,
            inputs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::StagePolicy;
    const T: u64 = 10_000_000;
    const H: u64 = 3_600_000;

    fn setup() -> Result<(RunPolicy, SecretKey, AuthoritySnapshot)> {
        let key = SecretKey::from_bytes(&[88; 32]);
        let p = RunPolicy::new(
            RunMode::Production,
            *key.public().as_bytes(),
            T,
            vec![StagePolicy {
                seed_keys: vec![[1; 32], [2; 32], [3; 32]],
                small_pins: None,
            }],
            Duration::from_secs(600),
        )
        .map_err(|_| Invalid)?;
        let binding = Binding {
            org: [11; 32],
            run_id: [12; 32],
            policy_digest: p.digest().map_err(|_| Invalid)?,
        };
        let v = AuthorityView::genesis(binding, &p, [14; 32])?;
        let g = AuthoritySnapshot::genesis(v, &p, &key)?;
        Ok((p, key, g))
    }
    fn store(p: &RunPolicy, g: &AuthoritySnapshot, elapsed: u64) -> Result<AuthorityStore> {
        let mut s = AuthorityStore::new(g.grant.view.binding, p.clone(), g.clone(), T)?;
        s.observe_time(Some(T + elapsed), Duration::from_millis(elapsed))?;
        Ok(s)
    }

    /// Scenario: Supply unknown, regressing, overflowed and suspend-drifted UTC samples.
    /// Guarantees: Only trusted monotonic samples advance the floor and ambiguous hours lose only facts.
    #[test]
    fn checked_clock_and_delivery() -> Result<()> {
        let (p, _, _) = setup()?;
        let mut c = ScoreClock::new(&p, T)?;
        assert_eq!(c.now_ms(), Err(Clock));
        assert_eq!(c.observe(Some(T - 1), Duration::ZERO), Err(Clock));
        for t in [0, 2000, 2001, H - 2001, H - 2000, H, H + 2000, H + 2001] {
            c.observe(Some(T + t), Duration::from_millis(t))?;
            assert_eq!(
                c.observation_epoch()?,
                if t % H > 2000 && t % H < H - 2000 {
                    Some(t / H)
                } else {
                    None
                }
            );
        }
        assert_eq!(c.delivery_cutoff_ms(0)?, T + H + 300_000);
        assert_eq!(c.epoch_start_ms(u64::MAX), Err(Clock));
        assert_eq!(c.delivery_cutoff_ms(u64::MAX), Err(Clock));
        assert_eq!(
            c.observe(Some(T + H + 99_000), Duration::from_millis(H + 2002)),
            Err(Clock)
        );
        assert_eq!(c.now_ms(), Err(Clock));
        assert_eq!(c.observe(None, Duration::MAX), Err(Clock));
        assert_eq!(c.observe(Some(u64::MAX), Duration::MAX), Err(Clock));
        assert_eq!(c.last_trusted_utc_ms(), T + H + 2001);
        Ok(())
    }

    /// Scenario: Mutate each signed table family, the trial key and the sealed roots.
    /// Guarantees: Signatures cover the exact fixed-width bodies and untrusted input cannot replace history.
    #[test]
    fn certificates_bind_every_table_and_checkpoint() -> Result<()> {
        let (p, _, g) = setup()?;
        let b = g.grant.view.canonical_bytes(&p)?;
        assert_eq!(b.len(), 313);
        assert_eq!(&b[1..33], &[11; 32]);
        assert_eq!(&b[137..145], &T.to_le_bytes());
        assert_eq!(domain_hash("view3", &b), g.grant.verify(&p)?);
        let body = g.seal.checkpoint.canonical_bytes();
        assert_eq!(body.len(), 241);
        assert_eq!(domain_hash("checkpoint3", &body), g.seal.verify(&p)?);
        for n in 0..7 {
            let mut bad = g.clone();
            match n {
                0 => bad.grant.view.trial_key[0] ^= 1,
                1 => {
                    bad.grant
                        .view
                        .admissions
                        .get_mut(&(0, [1; 32]))
                        .unwrap()
                        .slot = 10
                }
                2 => {
                    bad.grant.view.exclusions.insert([22; 32]);
                }
                3 => bad.grant.view.stages[0].established = false,
                4 => bad.seal.signature[63] ^= 128,
                5 => bad.seal.checkpoint.state_root[0] ^= 1,
                _ => bad.grant.signature = [0; 64],
            }
            assert!(bad.verify(&p, g.grant.view.binding).is_err());
        }
        Ok(())
    }

    /// Scenario: Retire an author and then try to clear its exclusion, slot or established latch.
    /// Guarantees: Signed catch-up cannot recycle the registry or remove negative fences.
    #[test]
    fn registry_and_latch_survive_retirement() -> Result<()> {
        let (p, key, g) = setup()?;
        let mut s = store(&p, &g, H)?;
        let mut v = g.grant.view.successor(&p, T + 3000)?;
        v.exclusions.insert([1; 32]);
        v.stages[0].members.remove(&[1; 32]);
        v.admissions.get_mut(&(0, [1; 32])).unwrap().retired = true;
        let h = g.successor(v.clone(), &p, &key, 0, vec![], g.state.clone())?;
        s.install(h.clone())?;
        for n in 0..3 {
            let mut bad = v.successor(&p, T + 5000)?;
            match n {
                0 => bad.exclusions.clear(),
                1 => bad.admissions.get_mut(&(0, [1; 32])).unwrap().retired = false,
                _ => bad.admissions.get_mut(&(0, [1; 32])).unwrap().slot = 9,
            }
            let signed = h.successor(bad, &p, &key, 0, vec![], h.state.clone())?;
            assert_eq!(s.catch_up(signed), Err(Invalid));
        }
        v.stages[0].established = false;
        assert_eq!(v.digest(&p), Err(Invalid));
        assert!(s.established(0));
        assert_eq!(s.head(), &h);
        Ok(())
    }

    /// Scenario: Rotate a full 256-key roster in one score hour, then enter the next hour.
    /// Guarantees: Departure does not free an hourly writing slot and revocation can always proceed.
    #[test]
    fn distinct_hourly_writers_bounded_across_views() -> Result<()> {
        let (p, _, g) = setup()?;
        let mut v = g.grant.view.successor(&p, T + 2000)?;
        let mut state = g.state.clone();
        for n in 4..=256u16 {
            let mut k = [0; 32];
            k[..2].copy_from_slice(&n.to_le_bytes());
            v.stages[0].members.insert(k, Member::newcomer());
            v.admissions.insert(
                (0, k),
                Admission {
                    slot: n - 1,
                    retired: false,
                },
            );
        }
        state.include_view(&v, &p)?;
        let mut over = v.successor(&p, T + 3000)?;
        over.stages[0].members.insert([55; 32], Member::newcomer());
        over.admissions.insert(
            (0, [55; 32]),
            Admission {
                slot: 256,
                retired: false,
            },
        );
        assert!(over.digest(&p).is_err());
        v.stages[0].members.remove(&[1; 32]);
        v.exclusions.insert([1; 32]);
        state.include_view(&v, &p)?;
        over.stages[0].members.remove(&[1; 32]);
        assert_eq!(state.include_view(&over, &p), Err(Capacity));
        over.valid_from_ms = T + H;
        over.valid_until_ms = T + H + GRANT_MS;
        let mut midway = over.clone();
        midway.valid_from_ms += 10_000;
        midway.valid_until_ms += 10_000;
        let mut full = v.clone();
        full.exclusions.clear();
        full.stages[0]
            .members
            .insert([1; 32], g.grant.view.stages[0].members[&[1; 32]]);
        assert_eq!(
            state.clone().include_transition(&full, &midway, &p),
            Err(Capacity)
        );
        state.include_transition(&full, &over, &p)?;
        assert_eq!(state.writers.len(), 256);
        Ok(())
    }

    /// Scenario: Certify incompatible heads and attempt to continue from a valid ancestor, plus
    /// verify that a staged future grant is cleared when superseded by a newer active grant.
    /// Guarantees: A certified fork latches a halt and disables both service profiles, and a stale
    /// staged grant can never downgrade `active` when trusted time later advances.
    #[test]
    fn conflicting_heads_halt_service() -> Result<()> {
        let (p, key, g) = setup()?;
        let mut s = store(&p, &g, H)?;
        // Stage v=1 at T + 2*H, then install v=2 with valid_from_ms = T + 2*H after observing
        // time T + 2*H + 3000 without calling observe_time between v=1 staging and catch-up.
        let v1 = g.grant.view.successor(&p, T + 2 * H)?;
        let s1 = g.successor(v1.clone(), &p, &key, 0, vec![], g.state.clone())?;
        s.install(s1.clone())?;
        assert_eq!(s.active.v, 0);
        assert_eq!(s.staged.as_ref().map(|v| v.v), Some(1));
        // Conflicting v=1 against staged grant must halt immediately!
        let mut fork_s = store(&p, &g, H)?;
        fork_s.install(s1.clone())?;
        let mut v1_bad = v1.clone();
        v1_bad.trial_key[0] ^= 0xFF;
        let s1_bad = g.successor(v1_bad, &p, &key, 0, vec![], g.state.clone())?;
        assert_eq!(fork_s.install(s1_bad), Err(ForkDetected));

        // Now advance time past v1's start -> v1 activates, clearing staged; also test direct
        // active replacement clears any previously staged grant without downgrading!
        let v2 = v1.successor(&p, T + 2 * H)?;
        let s2 = s1.successor(v2, &p, &key, 0, vec![], s1.state.clone())?;
        s.observe_time(Some(T + 2 * H + 3000), Duration::from_millis(2 * H + 3000))?;
        s.install(s2)?;
        assert_eq!(s.active.v, 2);
        assert!(s.staged.is_none());
        s.observe_time(Some(T + 3 * H), Duration::from_millis(3 * H))?;
        assert_eq!(s.active.v, 2);

        let mut h_store = store(&p, &g, H)?;
        let event = |b| g.successor(g.grant.view.clone(), &p, &key, 0, vec![b], g.state.clone());
        h_store.install(event(1)?)?;
        assert_eq!(h_store.install(event(2)?), Err(ForkDetected));
        assert_eq!(h_store.advertised(), Err(ForkDetected));
        assert_eq!(h_store.install(g), Err(ForkDetected));
        Ok(())
    }
}
