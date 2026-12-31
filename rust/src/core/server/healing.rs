//! Guarded runtime helpers shared across Full and Partial trainers:
//! - Deterministic `LocalQuarantine` + organization `QuarantineOrg` filter synthesis
//!   with anti-starvation usable-row capping and vote publication rate limiting (ADR 011 §10).
//! - Bounded `Progress::StepRejected` + chunked `Progress::RejectedBatchRows` reporting (§12.2).
//! - Verified Solo `KnownGoodImage` checkpoint rotation and rollback (§9.10).
//! - Clustered Tier 3 healing orchestration (§9.8–9.11, wired in Wave 5).

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use super::{
    bootstrap::InstallFence,
    descriptor::RunIdentity,
    owner::{ModelOwner, PartialOwner, TrainerOwner},
    recovery::{LocalQuarantine, PartitionCoverage, RecoveryConfig, WorkerHealth},
    safety::{
        RecoveryObserverConfig, build_provenance_report, is_data_attributable_violation,
        is_publishable_quarantine_violation, non_finite_code, spike_reason_code, spike_source_code,
    },
};
use crate::{
    core::{
        Progress, RecoveryFailureCode, RecoverySource, optimization::spike_guard::GuardViolation,
    },
    data::{
        BatchProvenance, CorpusId, CorpusIndex, DocumentCoordinate, DocumentFilter, DocumentId,
    },
    models::{
        checkpoint,
        spec::{ImageStamp, LoadScope, StageId},
    },
    net::{
        ExpectedBoundary, StageSession, Transport, VerifiedDownloadRich,
        protocol::{
            AveragingMode, PeerId, RunId,
            observer::DocOrder,
            progress::LocalProgress,
            quarantine::{QuarantineConfig, QuarantineTable, QuarantineVote},
        },
        transport_backoff_sleep, transport_fetch_error_kind,
    },
    tch::{Sparta, WireCodec, WirePrecision},
};

/// Maximum new organization quarantine votes published per rolling 1,024-attempt window (ADR 011 §10.5).
const MAX_VOTES_PER_WINDOW: usize = 64;
const VOTE_RATE_WINDOW_ATTEMPTS: u64 = 1_024;

/// Combines immediate local quarantine with bounded, anti-starvation-capped organization
/// quarantine into an immutable [`DocumentFilter`] for [`crate::data::GuardedFeeder`].
pub(crate) struct QuarantineFilterState {
    corpus_id: CorpusId,
    eligible_physical_rows: u64,
    cfg: QuarantineConfig,
    local: LocalQuarantine,
    published_docs: BTreeSet<DocumentCoordinate>,
    publish_attempt_history: VecDeque<u64>,
    current_filter: Arc<DocumentFilter>,
    revision: u64,
    last_observed_nonempty: u64,
}

impl QuarantineFilterState {
    pub(crate) fn new(corpus_index: &CorpusIndex, cfg: QuarantineConfig) -> Self {
        let corpus_id = corpus_index.corpus_id();
        let local = LocalQuarantine::new(corpus_id, cfg.max_local_rows);
        Self {
            corpus_id,
            eligible_physical_rows: corpus_index.training_physical_rows(),
            cfg,
            local,
            published_docs: BTreeSet::new(),
            publish_attempt_history: VecDeque::new(),
            current_filter: Arc::new(DocumentFilter::empty(corpus_id)),
            revision: 0,
            last_observed_nonempty: 0,
        }
    }

    pub(crate) fn current_filter(&self) -> &Arc<DocumentFilter> {
        &self.current_filter
    }

    /// Rebuilds the effective [`DocumentFilter`] from local + organization quarantine state,
    /// returning `Some(Progress::QuarantineChanged)` whenever the filter digest or summary changes.
    pub(crate) fn refresh_filter(
        &mut self,
        observed_nonempty: u64,
        corpus_index: &CorpusIndex,
        network: Option<&Transport>,
    ) -> Option<Progress> {
        self.last_observed_nonempty = self.last_observed_nonempty.max(observed_nonempty);
        let corpus_id = self.corpus_id;
        let local_coords: BTreeSet<DocumentCoordinate> = self
            .local
            .coordinates()
            .into_iter()
            .filter(|&c| {
                corpus_index.contains_training_document(DocumentId {
                    corpus_id,
                    shard_idx: c.shard_idx,
                    physical_row: c.physical_row,
                })
            })
            .collect();
        let local_count = local_coords.len();

        let (remote_applied, suppressed_rows) = if self.cfg.quarantine_quorum > 0
            && let Some(net) = network
        {
            let remote_limit = QuarantineTable::compute_remote_limit(
                &self.cfg,
                self.eligible_physical_rows,
                self.last_observed_nonempty,
                local_count,
            );
            // P1-13: Fetch the full bounded 1,024-row projection BEFORE filtering corpus
            // membership and local overlap, then truncate to `remote_limit`.
            let raw_quorum = net.quarantine_snapshot(
                self.corpus_id,
                self.cfg.quarantine_quorum,
                crate::net::protocol::quarantine::MAX_ACTIVE_REMOTE_EXCLUSIONS,
            );
            let mut eligible_remote: Vec<DocumentCoordinate> = raw_quorum
                .into_iter()
                .filter(|&c| {
                    corpus_index.contains_training_document(DocumentId {
                        corpus_id,
                        shard_idx: c.shard_idx,
                        physical_row: c.physical_row,
                    }) && !local_coords.contains(&c)
                })
                .collect();
            let total_quorum = eligible_remote.len();
            eligible_remote.truncate(remote_limit);
            let suppressed = total_quorum.saturating_sub(eligible_remote.len());
            (eligible_remote, suppressed)
        } else {
            (Vec::new(), 0)
        };

        let mut combined = local_coords;
        let quorum_rows = remote_applied.len();
        combined.extend(remote_applied);
        let next_rev = self.revision.saturating_add(1);
        let new_filter =
            DocumentFilter::new(self.corpus_id, next_rev, combined.into_iter().collect());
        if new_filter.digest == self.current_filter.digest && self.revision > 0 {
            return None;
        }
        self.revision = next_rev;
        let filter_digest = new_filter.digest;
        self.current_filter = Arc::new(new_filter);
        Some(Progress::QuarantineChanged {
            corpus_id: self.corpus_id,
            revision: self.revision,
            filter_digest,
            local_rows: local_count,
            quorum_rows,
            suppressed_rows,
            saturated: self.local.is_saturated(),
        })
    }

    /// Records suspect documents from a rejected training batch into local quarantine and,
    /// when all §10.5 publication conditions hold (including `local_origin == true` — P0-09),
    /// publishes a single-document vote (decoupled from `local_enabled` — P1-14).
    ///
    /// Unverified remote rejections (`local_origin == false`) never mutate `LocalQuarantine`
    /// and never publish organization votes (preventing single-peer poisoning — P0-09).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_rejected_batch(
        &mut self,
        violation: &GuardViolation,
        health: WorkerHealth,
        local_origin: bool,
        attempt_seq: u64,
        provenance: &BatchProvenance,
        observed_nonempty: u64,
        corpus_index: &CorpusIndex,
        network: Option<&Transport>,
    ) -> Option<Progress> {
        if !local_origin
            || violation.existing_weights_unsafe
            || !is_data_attributable_violation(violation.reason, violation.source)
        {
            return None;
        }

        let distinct_docs: Vec<DocumentId> = provenance
            .distinct_documents()
            .into_iter()
            .filter(|&d| {
                d.corpus_id == self.corpus_id && corpus_index.contains_training_document(d)
            })
            .collect();
        if distinct_docs.is_empty() {
            return None;
        }
        if self.cfg.local_enabled {
            let _ = self
                .local
                .record_suspects(&distinct_docs, attempt_seq, violation.reason);
        }

        // Strict §10.5 publication policy (P0-09, P1-14): explicit opt-in, independently
        // established LOCAL evidence (`local_origin`), healthy/non-stabilizing worker,
        // finite upward grad spike or downward loss drop, single attributable document,
        // <= 64 publications per 1,024 attempted windows, and only mark published when queued!
        if should_publish_quarantine_vote(
            &self.cfg,
            local_origin,
            health,
            violation,
            distinct_docs.len(),
        ) && let Some(net) = network
        {
            let doc = distinct_docs[0];
            let coord = doc.coordinate();
            while self
                .publish_attempt_history
                .front()
                .is_some_and(|&a| attempt_seq.saturating_sub(a) >= VOTE_RATE_WINDOW_ATTEMPTS)
            {
                self.publish_attempt_history.pop_front();
            }
            if !self.published_docs.contains(&coord)
                && self.publish_attempt_history.len() < MAX_VOTES_PER_WINDOW
            {
                let vote = QuarantineVote {
                    voter: net.peer_id(),
                    corpus_id: self.corpus_id,
                    shard_idx: coord.shard_idx,
                    physical_row: coord.physical_row,
                };
                if matches!(net.publish_quarantine_vote(vote), Ok(true)) {
                    self.published_docs.insert(coord);
                    self.publish_attempt_history.push_back(attempt_seq);
                }
            }
        }

        self.refresh_filter(observed_nonempty, corpus_index, network)
    }
}

/// Emits `Progress::StepRejected` followed by bounded `<= 512`-row `Progress::RejectedBatchRows`
/// chunks covering every contributing document occurrence without truncation (ADR 011 §12.2).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_step_rejected_events(
    report: &impl Fn(Progress),
    peer: Option<PeerId>,
    run: RunId,
    stage: Option<u16>,
    attempt_seq: u64,
    successful_steps: u64,
    violation: &GuardViolation,
    mean_loss: Option<f64>,
    global_grad_norm: Option<f64>,
    component_name: Option<String>,
    consecutive_rejections: u32,
    recovery_tier: u8,
    provenance: Option<(&BatchProvenance, &DocumentFilter)>,
) {
    let (prov_report, chunks) = match provenance {
        Some((prov, filter)) => {
            let (rep, ch) = build_provenance_report(prov, filter, None);
            (Some(rep), ch)
        }
        None => (None, Vec::new()),
    };
    report(Progress::StepRejected {
        peer,
        run,
        stage,
        attempt_seq,
        successful_steps,
        reason: spike_reason_code(violation.reason),
        source: spike_source_code(violation.source),
        mean_loss,
        global_grad_norm,
        observed: violation.observed,
        non_finite_kind: violation.non_finite.map(non_finite_code),
        median: violation.median,
        mad: violation.mad,
        threshold: violation.threshold,
        component: component_name,
        consecutive_rejections,
        recovery_tier,
        provenance: prov_report,
    });
    let total_chunks = chunks.len();
    for (idx, rows) in chunks.into_iter().enumerate() {
        report(Progress::RejectedBatchRows {
            attempt_seq,
            chunk_index: idx as u32,
            final_chunk: idx + 1 == total_chunks,
            rows,
        });
    }
}

/// Verified known-good checkpoint descriptor for Solo Tier 3 recovery (ADR 011 §9.10).
#[derive(Clone, Debug)]
pub(crate) struct KnownGoodImage {
    pub(crate) artifact_sha256: [u8; 32],
    pub(crate) owner_version: u64,
    pub(crate) accepted_step: u64,
    pub(crate) path: PathBuf,
    pub(crate) owned_by_recovery: bool,
}

/// Sidecar lineage manifest persisted atomically next to each owned Solo recovery checkpoint
/// so rollback verifies run identity, pipeline digest, initial weights, and version (P1-11).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct SoloRecoveryManifest {
    run_id: [u8; 32],
    pipeline_digest: [u8; 32],
    initial_weights_sha256: [u8; 32],
    artifact_sha256: [u8; 32],
    owner_version: u64,
    accepted_step: u64,
}

fn manifest_path_for(checkpoint_path: &Path) -> PathBuf {
    let mut os = checkpoint_path.as_os_str().to_os_string();
    os.push(".lineage.json");
    PathBuf::from(os)
}

fn write_manifest_atomic(path: &Path, manifest: &SoloRecoveryManifest) -> Result<()> {
    use std::io::Write;
    let bytes =
        serde_json::to_vec_pretty(manifest).context("serializing solo recovery manifest")?;
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = PathBuf::from(tmp_os);
    {
        let mut f = fs::File::create(&tmp_path)
            .with_context(|| format!("creating solo recovery manifest {}", tmp_path.display()))?;
        f.write_all(&bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "renaming solo recovery manifest {} -> {}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

/// Manages the verified initial checkpoint reference plus up to 2 rotated private recovery
/// checkpoints stored below `<out>/.agora-recovery-<run_hex>/` (ADR 011 §9.10).
pub(crate) struct SoloKnownGoodHistory {
    recovery_dir: PathBuf,
    base: KnownGoodImage,
    rotated: VecDeque<KnownGoodImage>,
}

impl SoloKnownGoodHistory {
    pub(crate) fn new(
        out_dir: &Path,
        run_id: RunId,
        base_path: PathBuf,
        base_sha256: [u8; 32],
    ) -> Self {
        let run_hex = blake3::Hash::from_bytes(run_id).to_string();
        let recovery_dir = out_dir.join(format!(".agora-recovery-{}", &run_hex[..16]));
        Self {
            recovery_dir,
            base: KnownGoodImage {
                artifact_sha256: base_sha256,
                owner_version: 0,
                accepted_step: 0,
                path: base_path,
                owned_by_recovery: false,
            },
            rotated: VecDeque::new(),
        }
    }

    /// Saves and verifies a new Solo recovery checkpoint and its sidecar lineage manifest at
    /// `accepted_step`, rotating out any owned artifact beyond the latest 2 completed checkpoints.
    pub(crate) async fn snapshot_and_verify(
        &mut self,
        owner: &ModelOwner,
        identity: &Arc<RunIdentity>,
        expected_version: u64,
        accepted_step: u64,
    ) -> Result<()> {
        let dir = self.recovery_dir.clone();
        let prefix = format!("recovery-step-{accepted_step}-v{expected_version}");
        let path = owner
            .save(LoadScope::Full, Some(expected_version), dir, prefix)
            .await?;
        let pipeline = identity.pipeline.clone();
        let run_id = identity.plan.run_id;
        let pipeline_digest = identity.plan.pipeline_digest;
        let initial_weights_sha256 = identity.plan.initial_weights_sha256;
        let path_c = path.clone();
        let sha = tokio::task::spawn_blocking(move || -> Result<[u8; 32]> {
            let f = fs::File::open(&path_c)
                .with_context(|| format!("opening recovery checkpoint {}", path_c.display()))?;
            let sha = checkpoint::verify_full(f, &pipeline)?;
            let manifest = SoloRecoveryManifest {
                run_id,
                pipeline_digest,
                initial_weights_sha256,
                artifact_sha256: sha,
                owner_version: expected_version,
                accepted_step,
            };
            write_manifest_atomic(&manifest_path_for(&path_c), &manifest)?;
            Ok(sha)
        })
        .await??;
        self.rotated.push_back(KnownGoodImage {
            artifact_sha256: sha,
            owner_version: expected_version,
            accepted_step,
            path,
            owned_by_recovery: true,
        });
        while self.rotated.len() > 2 {
            if let Some(old) = self.rotated.pop_front()
                && old.owned_by_recovery
            {
                let _ = fs::remove_file(&old.path);
                let _ = fs::remove_file(manifest_path_for(&old.path));
            }
        }
        Ok(())
    }

    /// Returns candidate recovery images ordered from most recent to base.
    pub(crate) fn candidates_newest_first(&self) -> Vec<KnownGoodImage> {
        let mut out: Vec<KnownGoodImage> = self.rotated.iter().rev().cloned().collect();
        out.push(self.base.clone());
        out
    }

    /// Best-effort cleanup of owned private recovery artifacts and lineage manifests on normal exit.
    pub(crate) fn cleanup_owned(&mut self) {
        while let Some(old) = self.rotated.pop_front() {
            if old.owned_by_recovery {
                let _ = fs::remove_file(&old.path);
                let _ = fs::remove_file(manifest_path_for(&old.path));
            }
        }
        let _ = fs::remove_dir(&self.recovery_dir);
    }
}

/// Verifies `path` on disk against `pipeline`, `expected_sha256`, and (for owned recovery
/// checkpoints) its sidecar lineage manifest before Solo rollback (P1-11).
pub(crate) fn verify_solo_candidate(
    candidate: &KnownGoodImage,
    identity: &RunIdentity,
) -> Result<()> {
    let f = fs::File::open(&candidate.path)
        .with_context(|| format!("opening known-good checkpoint {}", candidate.path.display()))?;
    let actual = checkpoint::verify_full(f, &identity.pipeline)?;
    ensure!(
        actual == candidate.artifact_sha256,
        "known-good checkpoint {} (step {}) SHA-256 mismatch",
        candidate.path.display(),
        candidate.accepted_step
    );
    if candidate.owned_by_recovery {
        let mpath = manifest_path_for(&candidate.path);
        let raw = fs::read(&mpath)
            .with_context(|| format!("reading solo recovery manifest {}", mpath.display()))?;
        let manifest: SoloRecoveryManifest = serde_json::from_slice(&raw)
            .with_context(|| format!("parsing solo recovery manifest {}", mpath.display()))?;
        ensure!(
            manifest.run_id == identity.plan.run_id
                && manifest.pipeline_digest == identity.plan.pipeline_digest
                && manifest.initial_weights_sha256 == identity.plan.initial_weights_sha256
                && manifest.artifact_sha256 == actual
                && manifest.owner_version == candidate.owner_version
                && manifest.accepted_step == candidate.accepted_step,
            "solo recovery lineage manifest mismatch for {}",
            candidate.path.display()
        );
    }
    Ok(())
}

/// Target owner for clustered Tier 3 healing (Full Trainer or single-stage Partial Trainer).
pub(crate) enum RecoveryTarget<'a> {
    Full(&'a TrainerOwner),
    Partial {
        owner: &'a PartialOwner,
        stage_id: StageId,
    },
}

/// Successful outcome of clustered Tier 3 healing (Observer checkpoint or pull-only SPARTA).
#[derive(Clone, Debug)]
pub(crate) struct ClusteredHealOutcome {
    pub(crate) source: RecoverySource,
    pub(crate) stamp: ImageStamp,
    pub(crate) optimizer_generation: u64,
}

/// Typed clustered Tier 3 failure carrying the structured [`RecoveryFailureCode`].
#[derive(Debug)]
pub(crate) struct ClusteredHealError {
    pub(crate) code: RecoveryFailureCode,
    pub(crate) error: anyhow::Error,
}

impl ClusteredHealError {
    fn new(code: RecoveryFailureCode, error: anyhow::Error) -> Self {
        Self { code, error }
    }
}

/// Executes bounded clustered Tier 3 healing (ADR 011 §§9.8–9.9):
/// 1. Preferred: Verified checkpoint from a trusted Observer over `agora/boundary/2`
///    (`LoadScope::Full` or `LoadScope::Stage(k)`), consuming at most half the remaining budget.
/// 2. Fallback (if allowed): Receive-only SPARTA pull into private finite CPU scratch stores
///    with exact `PartitionCoverage` bitmask proof across every tensor cycle length `g = min(numel, 20)`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_clustered_tier3_healing(
    transport: &Transport,
    identity: &Arc<RunIdentity>,
    target: RecoveryTarget<'_>,
    owner_version: u64,
    recovery_gen: u64,
    baseline_rounds: &BTreeMap<StageId, u64>,
    recovery_cfg: &RecoveryConfig,
    recovery_obs: Option<&RecoveryObserverConfig>,
    inherited_obs_peer: Option<PeerId>,
    bandwidth_mbps: f32,
    wire_precision: WirePrecision,
    discarded_credit: u64,
    stop: &CancellationToken,
    report: &impl Fn(Progress),
) -> std::result::Result<ClusteredHealOutcome, ClusteredHealError> {
    let overall_deadline = Instant::now() + Duration::from_secs(recovery_cfg.recovery_timeout_secs);
    let allow_sparta = recovery_obs.is_none_or(|r| r.allow_sparta_fallback);

    // 1. Try verified Observer boundary checkpoint if an explicit, inherited, or opted-in org
    //    Observer is authorized (ADR 011 §9.8).
    let explicit_peer = recovery_obs.and_then(|r| r.peer).or(inherited_obs_peer);
    let trust_org = recovery_obs.is_some_and(|r| r.trust_serving_organization_observers);
    let mut observer_err: Option<anyhow::Error> = None;

    if explicit_peer.is_some() || trust_org {
        let rem = overall_deadline.saturating_duration_since(Instant::now());
        let max_obs_budget = if allow_sparta { rem / 2 } else { rem };
        let configured_obs_timeout = recovery_obs.map_or(Duration::from_secs(120), |r| r.timeout);
        let obs_deadline = Instant::now() + configured_obs_timeout.min(max_obs_budget);
        let min_floors = recovery_obs.and_then(|r| r.min_stage_rounds.as_deref());

        match try_recover_from_observer(
            transport,
            identity,
            &target,
            owner_version,
            recovery_gen,
            baseline_rounds,
            explicit_peer,
            trust_org,
            min_floors,
            obs_deadline,
            discarded_credit,
            stop,
            report,
        )
        .await
        {
            Ok(outcome) => return Ok(outcome),
            Err(err) => {
                observer_err = Some(err);
            }
        }
    }

    // 2. Fallback: Bounded receive-only SPARTA pull-only healing into private finite scratch
    //    VarStores with exact PartitionCoverage proof (ADR 011 §9.9).
    if !allow_sparta {
        let err = observer_err.unwrap_or_else(|| {
            anyhow::anyhow!("observer recovery unavailable and SPARTA fallback disabled")
        });
        return Err(ClusteredHealError::new(
            RecoveryFailureCode::NoEligibleSource,
            err,
        ));
    }
    if stop.is_cancelled() || Instant::now() >= overall_deadline {
        return Err(ClusteredHealError::new(
            RecoveryFailureCode::DeadlineElapsed,
            anyhow::anyhow!("Tier 3 deadline expired before SPARTA pull-only fallback"),
        ));
    }

    recover_via_sparta_pull_only(
        transport,
        identity,
        &target,
        owner_version,
        recovery_gen,
        baseline_rounds,
        recovery_cfg,
        bandwidth_mbps,
        wire_precision,
        discarded_credit,
        overall_deadline,
        stop,
        report,
    )
    .await
}

/// Pure ADR 011 §10.5 + P0-09 predicate deciding whether a rejected training batch may
/// publish an organization quarantine vote.
pub(crate) fn should_publish_quarantine_vote(
    cfg: &QuarantineConfig,
    local_origin: bool,
    health: WorkerHealth,
    violation: &GuardViolation,
    distinct_doc_count: usize,
) -> bool {
    cfg.publish
        && local_origin
        && health == WorkerHealth::Healthy
        && !violation.existing_weights_unsafe
        && is_publishable_quarantine_violation(violation.reason, violation.source)
        && distinct_doc_count == 1
}

/// Pure deterministic Observer selection over directory facts (ADR 011 §9.8, P0-05, P1-08):
/// filters banned, non-serving, stale, and regressing Observers BEFORE ranking by
/// `(highest min owned stage round, highest max stage round, lowest PeerId)`.
#[allow(clippy::too_many_arguments)]
fn select_recovery_observer_from_facts<'a>(
    facts: impl IntoIterator<Item = &'a crate::net::protocol::observer::ObserverFact>,
    me: PeerId,
    run_id: RunId,
    scope: LoadScope,
    baseline_rounds: &BTreeMap<StageId, u64>,
    min_floors: Option<&[u64]>,
    stale_orders: &std::collections::HashMap<PeerId, DocOrder>,
    is_eligible_peer: impl Fn(PeerId) -> bool,
) -> Option<PeerId> {
    type ObserverRank = (u64, u64, std::cmp::Reverse<PeerId>);
    let mut best: Option<(ObserverRank, PeerId)> = None;
    for fact in facts {
        let peer = fact.record.peer;
        if peer == me || !fact.record.serving || fact.record.run_id != run_id {
            continue;
        }
        if stale_orders
            .get(&peer)
            .is_some_and(|old| fact.order <= *old)
        {
            continue;
        }
        if !is_eligible_peer(peer) {
            continue;
        }
        let Some(snap) = fact.record.snapshot.as_ref() else {
            continue;
        };
        if snap.max_round == 0 {
            continue;
        }
        let mut eligible = true;
        let mut any_strictly_ahead = false;
        let min_owned = match scope {
            LoadScope::Full => {
                if !snap.inline.is_empty() {
                    for st in &snap.inline {
                        let base = baseline_rounds.get(&st.stage_id).copied().unwrap_or(0);
                        let floor = min_floors
                            .and_then(|v| v.get(usize::from(st.stage_id)).copied())
                            .unwrap_or(0);
                        if st.stage_round < base.max(floor) {
                            eligible = false;
                            break;
                        }
                        if st.stage_round > base {
                            any_strictly_ahead = true;
                        }
                    }
                    if !any_strictly_ahead {
                        eligible = false;
                    }
                    snap.inline
                        .iter()
                        .map(|s| s.stage_round)
                        .min()
                        .unwrap_or(snap.min_round)
                } else {
                    snap.min_round
                }
            }
            LoadScope::Stage(k) => {
                let base = baseline_rounds.get(&k).copied().unwrap_or(0);
                let floor = min_floors
                    .and_then(|v| v.get(usize::from(k)).copied())
                    .unwrap_or(0);
                if let Some(st) = snap.inline.iter().find(|s| s.stage_id == k) {
                    if st.stage_round < base.max(floor) || st.stage_round <= base {
                        eligible = false;
                    }
                    st.stage_round
                } else {
                    snap.min_round
                }
            }
        };
        if !eligible {
            continue;
        }
        let key = (min_owned, snap.max_round, std::cmp::Reverse(peer));
        if best.as_ref().is_none_or(|(bk, _)| key > *bk) {
            best = Some((key, peer));
        }
    }
    best.map(|(_, p)| p)
}

/// Deterministically selects the best eligible, non-regressing serving Observer from the
/// organization directory according to ADR 011 §9.8 & P1-08.
#[allow(clippy::too_many_arguments)]
fn select_recovery_observer_peer(
    transport: &Transport,
    run_id: RunId,
    scope: LoadScope,
    baseline_rounds: &BTreeMap<StageId, u64>,
    min_floors: Option<&[u64]>,
    stale_orders: &std::collections::HashMap<PeerId, DocOrder>,
    explicit_peer: Option<PeerId>,
    trust_org: bool,
) -> Option<PeerId> {
    if let Some(p) = explicit_peer {
        return Some(p);
    }
    if !trust_org {
        return None;
    }
    let facts = transport.observer_directory();
    select_recovery_observer_from_facts(
        facts.iter(),
        transport.peer_id(),
        run_id,
        scope,
        baseline_rounds,
        min_floors,
        stale_orders,
        |peer| !transport.is_banned(&peer) && transport.select_snapshot(peer, run_id, None).is_ok(),
    )
}

#[allow(clippy::too_many_arguments)]
async fn try_recover_from_observer(
    transport: &Transport,
    identity: &Arc<RunIdentity>,
    target: &RecoveryTarget<'_>,
    owner_version: u64,
    recovery_gen: u64,
    baseline_rounds: &BTreeMap<StageId, u64>,
    explicit_peer: Option<PeerId>,
    trust_org: bool,
    min_floors: Option<&[u64]>,
    deadline: Instant,
    discarded_credit: u64,
    stop: &CancellationToken,
    report: &impl Fn(Progress),
) -> Result<ClusteredHealOutcome> {
    let scope = match target {
        RecoveryTarget::Full(_) => LoadScope::Full,
        RecoveryTarget::Partial { stage_id, .. } => LoadScope::Stage(*stage_id),
    };
    if let Some(p) = explicit_peer {
        ensure!(p != transport.peer_id(), "cannot recover from self");
        transport.pin_observer(Some(p));
    }
    struct Unpin<'a>(&'a Transport, bool);
    impl Drop for Unpin<'_> {
        fn drop(&mut self) {
            if self.1 {
                self.0.pin_observer(None);
            }
        }
    }
    let _unpin = Unpin(transport, explicit_peer.is_some());

    let expected = Arc::new(ExpectedBoundary {
        run_id: identity.plan.run_id,
        pipeline: identity.pipeline.clone(),
        metadata_digest: identity.plan.metadata_digest,
        initial_weights_sha256: identity.plan.initial_weights_sha256,
        partition_seed: identity.plan.inputs.partition_seed,
    });
    let mut dir_watch = transport.directory_watch();
    let mut ban_watch = transport.ban_watch();
    let mut retry_delay = Duration::from_millis(200);
    let mut stale_orders: std::collections::HashMap<PeerId, DocOrder> =
        std::collections::HashMap::new();

    loop {
        dir_watch.mark_unchanged();
        ban_watch.mark_unchanged();
        ensure!(
            !stop.is_cancelled() && Instant::now() < deadline,
            "observer Tier 3 recovery timed out or cancelled"
        );
        if let Some(p) = explicit_peer {
            ensure!(
                !transport.is_banned(&p),
                "configured recovery observer is banned"
            );
        }

        let peer_opt = select_recovery_observer_peer(
            transport,
            identity.plan.run_id,
            scope,
            baseline_rounds,
            min_floors,
            &stale_orders,
            explicit_peer,
            trust_org,
        );
        let selected = peer_opt.and_then(|peer| {
            let (pin, rev_gen) = transport
                .select_snapshot_with_gen(peer, identity.plan.run_id, None)
                .ok()?;
            if stale_orders
                .get(&peer)
                .is_some_and(|old| pin.fact().order <= *old)
            {
                return None;
            }
            let snap = pin.fact().record.snapshot.as_ref()?;
            if snap.max_round == 0 {
                return None;
            }
            Some((peer, pin, rev_gen))
        });

        let Some((peer, pin, pin_revocation_gen)) = selected else {
            tokio::select! {
                biased;
                _ = stop.cancelled() => bail!("observer Tier 3 recovery cancelled"),
                _ = tokio::time::sleep_until(deadline) => {
                    bail!("no eligible serving observer found before Tier 3 observer deadline")
                }
                res = dir_watch.changed() => {
                    if res.is_err() {
                        bail!("directory watch closed during Tier 3 observer recovery");
                    }
                }
                res = ban_watch.changed() => {
                    if res.is_err() {
                        bail!("ban watch closed during Tier 3 observer recovery");
                    }
                }
            }
            continue;
        };

        let pin_order = pin.fact().order;
        let pin_incarnation = pin.incarnation();
        let fetch_res = transport
            .fetch_boundary_attempt_rich(expected.clone(), &pin, scope, deadline, stop.clone())
            .await;

        match fetch_res {
            Ok(VerifiedDownloadRich::Full(verified)) => {
                let RecoveryTarget::Full(owner) = target else {
                    bail!("received full checkpoint for partial recovery target");
                };
                // Enforce post-round non-regression, configured floors, and strict advancement.
                let mut ok = verified.stamp.max_round() > 0;
                let mut any_newer = false;
                for st in &verified.stamp.stages {
                    let base = *baseline_rounds.get(&st.stage_id).with_context(|| {
                        format!("missing recovery baseline for stage {}", st.stage_id)
                    })?;
                    let floor = min_floors
                        .and_then(|v| v.get(usize::from(st.stage_id)).copied())
                        .unwrap_or(0);
                    if st.stage_round < base.max(floor) {
                        ok = false;
                    }
                    if st.stage_round > base {
                        any_newer = true;
                    }
                }
                if !ok || !any_newer {
                    stale_orders.insert(peer, pin_order);
                    continue;
                }
                let fence = InstallFence::default();
                let source = verified.source;
                let expected_run = identity.plan.run_id;
                let t_check = transport.clone();
                let stop_check = stop.clone();
                let commit_tx: super::owner::CommitTx = Box::new(move |swap| {
                    t_check.commit_bootstrap_under_org_lock(
                        source,
                        expected_run,
                        pin_incarnation,
                        pin_revocation_gen,
                        deadline,
                        &stop_check,
                        swap,
                    )
                });
                let (stamp, opt_gen, _eff_lr) = owner
                    .install_recovery_full(verified, owner_version, recovery_gen, fence, commit_tx)
                    .await?;
                report(Progress::RecoveryProgress {
                    peer: Some(transport.peer_id()),
                    recovery_generation: recovery_gen,
                    stage: None,
                    source: RecoverySource::ObserverBoundary,
                    completed_partitions: 1,
                    required_partitions: 1,
                    discarded_credit,
                });
                return Ok(ClusteredHealOutcome {
                    source: RecoverySource::ObserverBoundary,
                    stamp,
                    optimizer_generation: opt_gen,
                });
            }
            Ok(VerifiedDownloadRich::Stage(verified)) => {
                let RecoveryTarget::Partial { owner, stage_id } = target else {
                    bail!("received stage checkpoint for full recovery target");
                };
                let sel_idx = usize::from(*stage_id);
                let sel_st = verified.image.stages[sel_idx];
                // P0-05: Look up exact StageId baseline (never index a 1-elem Vec by global stage_id!).
                let base = *baseline_rounds.get(stage_id).with_context(|| {
                    format!("missing recovery baseline for partial stage {stage_id}")
                })?;
                let floor = min_floors
                    .and_then(|v| v.get(sel_idx).copied())
                    .unwrap_or(0);
                if verified.image.max_round() == 0
                    || sel_st.stage_round < base.max(floor)
                    || sel_st.stage_round <= base
                {
                    stale_orders.insert(peer, pin_order);
                    continue;
                }
                let fence = InstallFence::default();
                let source = verified.source;
                let expected_run = identity.plan.run_id;
                let t_check = transport.clone();
                let stop_check = stop.clone();
                let commit_tx: super::owner::CommitTx = Box::new(move |swap| {
                    t_check.commit_bootstrap_under_org_lock(
                        source,
                        expected_run,
                        pin_incarnation,
                        pin_revocation_gen,
                        deadline,
                        &stop_check,
                        swap,
                    )
                });
                let (new_ov, new_st, opt_gen, _eff_lr) = owner
                    .install_recovery_stage(verified, owner_version, recovery_gen, fence, commit_tx)
                    .await?;
                report(Progress::RecoveryProgress {
                    peer: Some(transport.peer_id()),
                    recovery_generation: recovery_gen,
                    stage: Some(*stage_id),
                    source: RecoverySource::ObserverBoundary,
                    completed_partitions: 1,
                    required_partitions: 1,
                    discarded_credit,
                });
                return Ok(ClusteredHealOutcome {
                    source: RecoverySource::ObserverBoundary,
                    stamp: ImageStamp {
                        owner_version: new_ov,
                        stages: vec![new_st],
                    },
                    optimizer_generation: opt_gen,
                });
            }
            Err(err) => {
                let (kind, msg) = transport_fetch_error_kind(err);
                match kind {
                    crate::net::FetchRetryKind::Stale => {
                        stale_orders.insert(peer, pin_order);
                    }
                    crate::net::FetchRetryKind::Retryable => {
                        if !transport_backoff_sleep(&mut retry_delay, deadline, stop).await {
                            return Err(msg.context("observer recovery timed out while retrying"));
                        }
                    }
                    crate::net::FetchRetryKind::Terminal => {
                        return Err(msg);
                    }
                }
            }
        }
    }
}

/// Private zero-initialized finite scratch store + exact `PartitionCoverage` tracker
/// for one hosted stage during receive-only SPARTA pull healing (ADR 011 §9.9.2–9.9.4).
struct PullHealStage {
    stage_id: StageId,
    session: StageSession,
    watch: tokio::sync::watch::Receiver<u64>,
    _store: tch::nn::VarStore,
    sparta: Sparta,
    coverage: PartitionCoverage,
    attempts: u32,
    max_round: u64,
    layout: [u8; 32],
}

fn build_zero_scratch_stage(
    identity: &RunIdentity,
    stage_id: StageId,
) -> Result<(tch::nn::VarStore, Sparta, PartitionCoverage)> {
    let desc = identity.pipeline.stage(stage_id)?;
    let store = tch::nn::VarStore::new(tch::Device::Cpu);
    let root = store.root();
    let mut sizes = Vec::with_capacity(desc.parameters.len());
    for p in &desc.parameters {
        let mut path = &root;
        let parts: Vec<&str> = p.name.split('.').collect();
        let mut owned_paths = Vec::with_capacity(parts.len());
        if parts.len() > 1 {
            let mut cur = root.sub(parts[0]);
            for part in &parts[1..parts.len() - 1] {
                cur = cur.sub(*part);
            }
            owned_paths.push(cur);
            path = owned_paths.last().unwrap();
        }
        let leaf = *parts.last().context("empty parameter name")?;
        let _ = path.zeros(leaf, &p.shape);
        sizes.push(p.numel()?);
    }
    desc.validate_store(&store, tch::Device::Cpu)?;
    let sparta = Sparta::new(&store, identity.plan.inputs.partition_seed)?;
    let expected_layout = identity.layouts[usize::from(stage_id)];
    ensure!(
        sparta.layout_fingerprint() == expected_layout,
        "scratch pull stage {stage_id} SPARTA layout mismatch"
    );
    let coverage = PartitionCoverage::from_parameter_sizes(sizes);
    Ok((store, sparta, coverage))
}

#[allow(clippy::too_many_arguments)]
async fn recover_via_sparta_pull_only(
    transport: &Transport,
    identity: &Arc<RunIdentity>,
    target: &RecoveryTarget<'_>,
    owner_version: u64,
    recovery_gen: u64,
    baseline_rounds: &BTreeMap<StageId, u64>,
    recovery_cfg: &RecoveryConfig,
    bandwidth_mbps: f32,
    wire_precision: WirePrecision,
    discarded_credit: u64,
    deadline: Instant,
    stop: &CancellationToken,
    report: &impl Fn(Progress),
) -> std::result::Result<ClusteredHealOutcome, ClusteredHealError> {
    let owned_stages: Vec<StageId> = match target {
        RecoveryTarget::Full(_) => (0..identity.pipeline.stage_count()).collect(),
        RecoveryTarget::Partial { stage_id, .. } => vec![*stage_id],
    };
    let codec = WireCodec::ExpSplitZstd(wire_precision);
    let limits = identity.plan.policy.limits;
    let me = transport.peer_id();
    let mut heal_stages: Vec<PullHealStage> = Vec::with_capacity(owned_stages.len());

    // Open temporary receive-only Observer sessions + private zero-initialized CPU scratch stores.
    let setup_res: Result<()> = async {
        for &sid in &owned_stages {
            let base_r = *baseline_rounds
                .get(&sid)
                .with_context(|| format!("missing pull-only recovery baseline for stage {sid}"))?;
            let mut init = LocalProgress::observer(bandwidth_mbps);
            init.stage_round = base_r;
            init.closed_round = base_r;
            let session = transport
                .join_stage(identity.plan.run_id, sid, init)
                .await?;
            let rem = deadline.saturating_duration_since(Instant::now());
            if let Err(err) = session.wait_ready(rem).await {
                let _ = session.close().await;
                return Err(err);
            }
            let watch = session.subscribe_changes();
            let (store, sparta, coverage) = match build_zero_scratch_stage(identity, sid) {
                Ok(v) => v,
                Err(err) => {
                    let _ = session.close().await;
                    return Err(err);
                }
            };
            heal_stages.push(PullHealStage {
                stage_id: sid,
                session,
                watch,
                _store: store,
                sparta,
                coverage,
                attempts: 0,
                max_round: base_r,
                layout: identity.layouts[usize::from(sid)],
            });
        }
        Ok(())
    }
    .await;

    if let Err(err) = setup_res {
        for hs in heal_stages {
            let _ = hs.session.close().await;
        }
        return Err(ClusteredHealError::new(
            RecoveryFailureCode::NoEligibleSource,
            err,
        ));
    }

    let mut used_sources: BTreeSet<PeerId> = BTreeSet::new();
    let mut pull_err: Option<ClusteredHealError> = None;

    // Bounded receive-only pull loop across all owned stages until 100% PartitionCoverage!
    let mut tick = tokio::time::interval(Duration::from_millis(15));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        // P0-07: Check cancellation & deadline BEFORE breaking on coverage completion!
        if stop.is_cancelled() {
            pull_err = Some(ClusteredHealError::new(
                RecoveryFailureCode::DeadlineElapsed,
                anyhow::anyhow!("SPARTA pull-only recovery cancelled"),
            ));
            break;
        }
        if Instant::now() >= deadline {
            pull_err = Some(ClusteredHealError::new(
                RecoveryFailureCode::DeadlineElapsed,
                anyhow::anyhow!(
                    "SPARTA pull-only recovery deadline elapsed before complete coverage"
                ),
            ));
            break;
        }
        if heal_stages.iter().all(|s| s.coverage.is_complete()) {
            break;
        }
        if heal_stages.iter().any(|s| {
            !s.coverage.is_complete() && s.attempts >= recovery_cfg.max_pull_rounds_per_stage
        }) {
            pull_err = Some(ClusteredHealError::new(
                RecoveryFailureCode::IncompleteCoverage,
                anyhow::anyhow!(
                    "SPARTA pull-only recovery exceeded max_pull_rounds_per_stage ({})",
                    recovery_cfg.max_pull_rounds_per_stage
                ),
            ));
            break;
        }

        let mut progressed = false;
        for hs in &mut heal_stages {
            if hs.coverage.is_complete() {
                continue;
            }
            hs.watch.mark_unchanged();
            let due_round = hs
                .session
                .due(0, Duration::from_millis(15), false)
                .unwrap_or_default();
            let Some(round) = due_round else {
                continue;
            };
            hs.attempts = hs.attempts.saturating_add(1);
            if hs.sparta.prepare_indices(round).is_err() {
                continue;
            }
            let part_len = hs.sparta.partition_len(round);
            let offer_res = tokio::select! {
                biased;
                _ = stop.cancelled() => break,
                _ = tokio::time::sleep_until(deadline) => break,
                r = hs.session.matchmake(round, hs.layout, codec, part_len, limits) => r,
            };
            let Ok(Some(offer)) = offer_res else {
                continue;
            };
            let Ok((accepted, snap)) = offer.accept(&mut hs.sparta) else {
                continue;
            };
            let exec_res = tokio::select! {
                biased;
                _ = stop.cancelled() => break,
                _ = tokio::time::sleep_until(deadline) => break,
                r = accepted.execute(snap) => r,
            };
            let Ok(output) = exec_res else {
                continue;
            };
            // ADR 011 §9.9.3: Strict receive-only validation: Observer mode, zero weight,
            // non-banned reducers & contributors, every chunk covered with positive remote evidence!
            if output.mode() != AveragingMode::Observer || output.weight() != 0 {
                continue;
            }
            let group = output.group().clone();
            let total_chunks = group
                .chunk_ranges
                .iter()
                .map(|r| r.chunk_end as usize)
                .max()
                .unwrap_or(0);
            if total_chunks == 0
                || output.means().len() != total_chunks
                || output.evidence().len() != total_chunks
            {
                continue;
            }
            let mut round_sources = BTreeSet::new();
            let mut all_chunks_valid = true;
            for r in &group.chunk_ranges {
                if r.reducer == me || transport.is_banned(&r.reducer) {
                    all_chunks_valid = false;
                    break;
                }
                round_sources.insert(r.reducer);
            }
            if !all_chunks_valid {
                continue;
            }
            for (mean_opt, ev_opt) in output.means().iter().zip(output.evidence().iter()) {
                let (Some(mean), Some(ev)) = (mean_opt, ev_opt) else {
                    all_chunks_valid = false;
                    break;
                };
                if mean.is_empty() || !mean.iter().all(|v| v.is_finite()) || ev.weight_sum == 0 {
                    all_chunks_valid = false;
                    break;
                }
                let mut has_remote_normal = false;
                for (j, (peer, mode)) in group.ordered_peers.iter().enumerate() {
                    if !ev.contains(j) {
                        continue;
                    }
                    if *peer == me || transport.is_banned(peer) || *mode != AveragingMode::Normal {
                        all_chunks_valid = false;
                        break;
                    }
                    has_remote_normal = true;
                    round_sources.insert(*peer);
                }
                if !all_chunks_valid || !has_remote_normal {
                    all_chunks_valid = false;
                    break;
                }
            }
            if !all_chunks_valid {
                continue;
            }
            if let Ok(applied) = output.apply(&mut hs.sparta)
                && applied > 0
            {
                used_sources.extend(round_sources);
                hs.coverage.record_round(round);
                hs.max_round = hs.max_round.max(round);
                progressed = true;
                report(Progress::RecoveryProgress {
                    peer: Some(me),
                    recovery_generation: recovery_gen,
                    stage: Some(hs.stage_id),
                    source: RecoverySource::SpartaPullOnly,
                    completed_partitions: hs.coverage.completed_partitions(),
                    required_partitions: hs.coverage.required_partitions(),
                    discarded_credit,
                });
            }
        }

        if !progressed {
            tokio::select! {
                biased;
                _ = stop.cancelled() => {}
                _ = tokio::time::sleep_until(deadline) => {}
                _ = tick.tick() => {}
            }
        }
    }

    // Close every temporary receive-only StageSession unconditionally!
    let mut stage_payloads: Vec<(StageId, Vec<f32>, u64)> = Vec::with_capacity(heal_stages.len());
    for hs in heal_stages {
        let _ = hs.session.close().await;
        if pull_err.is_none() {
            let total = hs.sparta.total_elems();
            let mut values = vec![0.0f32; total];
            if let Err(e) = hs.sparta.read_canonical_slice(0, &mut values) {
                pull_err = Some(ClusteredHealError::new(
                    RecoveryFailureCode::VerificationFailed,
                    e,
                ));
            } else {
                stage_payloads.push((hs.stage_id, values, hs.max_round));
            }
        }
    }

    if let Some(err) = pull_err {
        return Err(err);
    }

    // ADR 011 §9.9.6 + P0-07: Re-verify live ban set, deadline, and cancellation BOTH now
    // AND atomically inside the owner swap under the shared organization ban lock!
    for peer in &used_sources {
        if transport.is_banned(peer) {
            return Err(ClusteredHealError::new(
                RecoveryFailureCode::VerificationFailed,
                anyhow::anyhow!(
                    "SPARTA pull-only recovery source peer was banned before promotion"
                ),
            ));
        }
    }
    let fence = InstallFence::default();
    let t_check = transport.clone();
    let stop_check = stop.clone();
    let sources_check = used_sources;
    let commit_tx: super::owner::CommitTx = Box::new(move |swap| {
        t_check.commit_pull_recovery_under_org_lock(&sources_check, deadline, &stop_check, swap)
    });

    let install_res = match target {
        RecoveryTarget::Full(owner) => {
            owner
                .install_recovery_pull(
                    stage_payloads,
                    owner_version,
                    recovery_gen,
                    fence,
                    commit_tx,
                )
                .await
        }
        RecoveryTarget::Partial { owner, .. } => {
            owner
                .install_recovery_pull(
                    stage_payloads,
                    owner_version,
                    recovery_gen,
                    fence,
                    commit_tx,
                )
                .await
        }
    };
    match install_res {
        Ok((stamp, opt_gen, _eff_lr)) => Ok(ClusteredHealOutcome {
            source: RecoverySource::SpartaPullOnly,
            stamp,
            optimizer_generation: opt_gen,
        }),
        Err(err) => Err(ClusteredHealError::new(
            RecoveryFailureCode::VerificationFailed,
            err,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        core::{SpikeReason, SpikeSource},
        models::spec::StageStamp,
        net::protocol::observer::{ObserverFact, ObserverRecordV1, SnapshotSummary},
    };

    fn fake_fact(peer_byte: u8, run_id: RunId, stages: &[(u16, u64)]) -> ObserverFact {
        let min_round = stages.iter().map(|(_, r)| *r).min().unwrap_or(0);
        let max_round = stages.iter().map(|(_, r)| *r).max().unwrap_or(0);
        let inline: Vec<StageStamp> = stages
            .iter()
            .map(|&(stage_id, stage_round)| StageStamp {
                stage_id,
                stage_round,
                param_version: stage_round,
            })
            .collect();
        ObserverFact {
            order: DocOrder {
                timestamp_us: 100,
                content_hash: [peer_byte; 32],
            },
            record: ObserverRecordV1 {
                version: 1,
                peer: [peer_byte; 32],
                incarnation: 1,
                sequence: 1,
                run_id,
                metadata_digest: [0x22; 32],
                initial_weights_sha256: [0x33; 32],
                pipeline_digest: [0x11; 32],
                stage_count: stages.len() as u16,
                serving: true,
                address: b"endpoint-ticket".to_vec(),
                snapshot: Some(SnapshotSummary {
                    snapshot_id: [peer_byte; 32],
                    owner_version: max_round,
                    min_round,
                    max_round,
                    stamp_digest: [peer_byte; 32],
                    inline,
                }),
            },
        }
    }

    /// Scenario: Two serving Observers advertise snapshots; Observer A has a higher `max_round`
    /// overall but regresses on stage 1 relative to the worker's baseline, while Observer B has
    /// a lower `max_round` but strictly advances without regressing any stage.
    /// Guarantees: Both `LoadScope::Stage(1)` (single-stage Partial `k > 0`) and `LoadScope::Full`
    /// filter out the regressing Observer BEFORE ranking and select Observer B (P0-05, P1-08).
    #[test]
    fn recovery_observer_selection_filters_regressing_stages_before_ranking() {
        let run = [0xAA; 32];
        let me = [0x01; 32];
        let obs_a = fake_fact(0x0A, run, &[(0, 100), (1, 8)]);
        let obs_b = fake_fact(0x0B, run, &[(0, 12), (1, 12)]);
        let stale = std::collections::HashMap::new();

        // Single-stage Partial k=1 with baseline {1: 10}: obs_a regresses (8 < 10), obs_b wins!
        let mut partial_base = BTreeMap::new();
        partial_base.insert(1, 10);
        let picked_stage1 = select_recovery_observer_from_facts(
            [&obs_a, &obs_b],
            me,
            run,
            LoadScope::Stage(1),
            &partial_base,
            None,
            &stale,
            |_| true,
        );
        assert_eq!(picked_stage1, Some([0x0B; 32]));

        // Full Trainer with baseline {0: 10, 1: 10}: obs_a regresses stage 1 (8 < 10), obs_b wins!
        let mut full_base = BTreeMap::new();
        full_base.insert(0, 10);
        full_base.insert(1, 10);
        let picked_full = select_recovery_observer_from_facts(
            [&obs_a, &obs_b],
            me,
            run,
            LoadScope::Full,
            &full_base,
            None,
            &stale,
            |_| true,
        );
        assert_eq!(picked_full, Some([0x0B; 32]));
    }

    /// Scenario: Evaluate the organization quarantine vote publication predicate across local vs
    /// remote-originated rejections, non-healthy worker states, and decoupled `local_enabled`.
    /// Guarantees: Remote-originated rejections (`local_origin = false`) NEVER publish votes
    /// (P0-09), unhealthy/stabilizing workers never publish, and `publish = true` remains valid
    /// even when `local_enabled = false` (P1-14).
    #[test]
    fn quarantine_vote_publication_requires_local_origin_and_healthy_state() {
        let cfg = QuarantineConfig {
            local_enabled: false,
            publish: true,
            ..QuarantineConfig::default()
        };
        let v = GuardViolation {
            reason: SpikeReason::UpwardGradSpike,
            source: SpikeSource::GlobalGradNorm,
            stage: None,
            observed: Some(50.0),
            non_finite: None,
            median: Some(1.0),
            mad: Some(0.1),
            threshold: Some(10.0),
            component: None,
            accepted_samples: 5,
            existing_weights_unsafe: false,
        };
        assert!(should_publish_quarantine_vote(
            &cfg,
            true,
            WorkerHealth::Healthy,
            &v,
            1
        ));
        assert!(!should_publish_quarantine_vote(
            &cfg,
            false,
            WorkerHealth::Healthy,
            &v,
            1
        ));
        assert!(!should_publish_quarantine_vote(
            &cfg,
            true,
            WorkerHealth::Stabilizing,
            &v,
            1
        ));
        assert!(!should_publish_quarantine_vote(
            &cfg,
            true,
            WorkerHealth::Healthy,
            &v,
            2
        ));
    }

    /// Scenario: Persist a Solo recovery checkpoint alongside its `.lineage.json` manifest and
    /// then tamper with `run_id`, `owner_version`, or delete the manifest before verification.
    /// Guarantees: `verify_solo_candidate` passes for an intact lineage manifest and rejects
    /// missing or tampered lineage metadata (P1-11).
    #[test]
    fn solo_recovery_manifest_rejects_tampered_lineage() -> Result<()> {
        use crate::{
            core::server::descriptor::{RunInputs, build_run_identity},
            models::{pipeline::PipelineSpec, spec::Split, toy::ToyCausalLm},
            tch::WirePrecision,
        };

        let dir = tempfile::tempdir()?;
        let model_dir = dir.path().join("toy");
        let (toy, _assets) = ToyCausalLm::create_fixture(&model_dir)?;
        let base_path = model_dir.join("model.safetensors");
        let base_sha = checkpoint::verify_full(
            fs::File::open(&base_path)?,
            &toy.pipeline(&Split::Balanced { stages: 1 })?,
        )?;
        let identity = build_run_identity(
            &toy,
            &Split::Balanced { stages: 1 },
            RunInputs {
                batch: 2,
                context: 8,
                sync_every: 2,
                lr_bits: 1e-4_f64.to_bits(),
                wire_precision: WirePrecision::Fp32,
                partition_seed: 7,
            },
            [0x55; 32],
            base_sha,
            &crate::core::RunSetup::experimental(
                &Split::Balanced { stages: 1 },
                Duration::from_secs(10),
                Default::default(),
            )?,
        )?;
        let sha = base_sha;

        let ckpt_copy = dir.path().join("recovery-step-2-v4.safetensors");
        fs::copy(&base_path, &ckpt_copy)?;
        let manifest = SoloRecoveryManifest {
            run_id: identity.plan.run_id,
            pipeline_digest: identity.plan.pipeline_digest,
            initial_weights_sha256: identity.plan.initial_weights_sha256,
            artifact_sha256: sha,
            owner_version: 4,
            accepted_step: 2,
        };
        write_manifest_atomic(&manifest_path_for(&ckpt_copy), &manifest)?;

        let cand = KnownGoodImage {
            artifact_sha256: sha,
            owner_version: 4,
            accepted_step: 2,
            path: ckpt_copy.clone(),
            owned_by_recovery: true,
        };
        verify_solo_candidate(&cand, &identity)?;

        // Tamper with run_id -> must fail!
        let mut bad_run = manifest.clone();
        bad_run.run_id[0] ^= 0xFF;
        write_manifest_atomic(&manifest_path_for(&ckpt_copy), &bad_run)?;
        assert!(verify_solo_candidate(&cand, &identity).is_err());

        // Tamper with owner_version -> must fail!
        let mut bad_ver = manifest;
        bad_ver.owner_version = 99;
        write_manifest_atomic(&manifest_path_for(&ckpt_copy), &bad_ver)?;
        assert!(verify_solo_candidate(&cand, &identity).is_err());

        // Delete manifest -> must fail!
        fs::remove_file(manifest_path_for(&ckpt_copy))?;
        assert!(verify_solo_candidate(&cand, &identity).is_err());
        Ok(())
    }
}
