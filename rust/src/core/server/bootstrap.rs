//! Startup checkpoint bootstrap from an explicitly trusted Full Observer over
//! `agora/boundary/2` with fenced, org-serialized, all-or-nothing installation into `ModelOwner`.

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use super::{descriptor::RunIdentity, owner::ModelOwner};
use crate::{
    models::spec::{Digest, ImageStamp, LoadScope, StageId, StageStamp},
    net::{
        ExpectedBoundary, SelectedSnapshot, Transport, VerifiedDownloadRich,
        protocol::{PeerId, observer::DocOrder},
        transport_backoff_sleep, transport_fetch_error_kind,
    },
};

/// Operator-configured trust pin for fetching a live checkpoint at startup.
///
/// Bootstrap is strictly opt-in: late joiners never automatically trust an
/// arbitrary highest-round advertisement from the directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BootstrapFromObserver {
    /// Explicitly trusted Observer endpoint identity (required).
    pub peer: PeerId,
    /// Optional content-addressed snapshot root digest pin.
    pub snapshot_id: Option<Digest>,
    /// Overall startup bootstrap budget (discovery + fetch + install).
    pub timeout: Duration,
    /// Optional per-stage minimum applied round floors (`S` entries if supplied).
    pub min_stage_rounds: Option<Vec<u64>>,
}

impl BootstrapFromObserver {
    /// Validates timeout bounds and optional per-stage round floor count.
    pub fn validate(&self, stage_count: u16) -> Result<()> {
        ensure!(
            (Duration::from_secs(1)..=Duration::from_secs(86_400)).contains(&self.timeout),
            "bootstrap timeout must be 1..=86400 seconds"
        );
        if let Some(floors) = &self.min_stage_rounds {
            ensure!(
                floors.len() == usize::from(stage_count),
                "min_stage_rounds length {} != stage_count {stage_count}",
                floors.len()
            );
        }
        Ok(())
    }
}

/// Linearization state for startup transactional installation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FenceState {
    Pending,
    Cancelled,
    Committed,
}

/// One-shot synchronization fence ensuring a racing cancellation/ban either aborts
/// installation before the swap or observes the committed result.
#[derive(Clone)]
pub(crate) struct InstallFence {
    state: Arc<Mutex<FenceState>>,
}

impl Default for InstallFence {
    fn default() -> Self {
        Self {
            state: Arc::new(Mutex::new(FenceState::Pending)),
        }
    }
}

impl InstallFence {
    /// Attempts to cancel the install before commit, returning `true` if cancelled.
    pub(crate) fn cancel(&self) -> bool {
        let mut s = self.state.lock().unwrap();
        if *s == FenceState::Pending {
            *s = FenceState::Cancelled;
            true
        } else {
            false
        }
    }

    /// Atomically transitions `Pending -> Committed` while invoking `tx_commit`, which
    /// runs the infallible host swap inside the shared organization authorization lock (P0.2).
    pub(crate) fn commit_with_tx<T>(&self, tx_commit: impl FnOnce() -> Result<T>) -> Result<T> {
        let mut s = self.state.lock().unwrap();
        ensure!(*s == FenceState::Pending, "install fence already closed");
        let out = tx_commit()?;
        *s = FenceState::Committed;
        Ok(out)
    }

    /// Returns `true` if the swap committed.
    pub(crate) fn is_committed(&self) -> bool {
        *self.state.lock().unwrap() == FenceState::Committed
    }
}

/// Result of a completed startup bootstrap transaction.
#[derive(Clone, Debug)]
pub(crate) struct BootstrapOutcome {
    pub(crate) source: PeerId,
    pub(crate) snapshot_id: Digest,
    pub(crate) stamp: ImageStamp,
}

/// Result of a completed single-stage Partial Trainer startup bootstrap transaction.
#[derive(Clone, Debug)]
pub(crate) struct StageBootstrapOutcome {
    pub(crate) source: PeerId,
    pub(crate) snapshot_id: Digest,
    pub(crate) owner_version: u64,
    pub(crate) stage: StageStamp,
    pub(crate) parameters: usize,
}

/// Three-way inline eligibility classification (P1-7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SelectionEligibility {
    Eligible,
    WaitStale,
    FailPinnedStale,
}

/// RAII guard ensuring `transport.pin_observer(None)` is always released on exit.
struct ObserverPinGuard<'a>(&'a Transport);
impl Drop for ObserverPinGuard<'_> {
    fn drop(&mut self) {
        self.0.pin_observer(None);
    }
}

/// Enforces mandatory advancement and floor eligibility independently of content pinning (P0.9, P1-7).
fn check_eligibility(
    pin: &SelectedSnapshot,
    cfg: &BootstrapFromObserver,
    scope: LoadScope,
    local_baseline_rounds: &[u64],
    stale_after: Option<DocOrder>,
) -> SelectionEligibility {
    let stale_result = if cfg.snapshot_id.is_some() {
        SelectionEligibility::FailPinnedStale
    } else {
        SelectionEligibility::WaitStale
    };
    if stale_after.is_some_and(|old| pin.fact().order <= old) {
        return SelectionEligibility::WaitStale;
    }
    let Some(snap) = pin.fact().record.snapshot.as_ref() else {
        return SelectionEligibility::WaitStale;
    };
    // First bootstrap ALWAYS requires a post-round image (round-0 base-only is forbidden, P0.9).
    if snap.max_round == 0 {
        return stale_result;
    }
    if !snap.inline.is_empty() {
        let mut any_strictly_newer = false;
        let mut selected_strictly_newer = false;
        for (idx, st) in snap.inline.iter().enumerate() {
            let base = local_baseline_rounds.get(idx).copied().unwrap_or(0);
            let floor = cfg
                .min_stage_rounds
                .as_ref()
                .and_then(|v| v.get(idx).copied())
                .unwrap_or(0);
            if st.stage_round < base.max(floor) {
                return stale_result;
            }
            if st.stage_round > base {
                any_strictly_newer = true;
                if matches!(scope, LoadScope::Stage(k) if usize::from(k) == idx) {
                    selected_strictly_newer = true;
                }
            }
        }
        match scope {
            LoadScope::Full => {
                if !any_strictly_newer {
                    return stale_result;
                }
            }
            LoadScope::Stage(_) => {
                if !selected_strictly_newer {
                    return stale_result;
                }
            }
        }
    }
    SelectionEligibility::Eligible
}

/// Discovers the configured trusted Observer on `iroh-docs`, fetches its pinned
/// full checkpoint over `agora/boundary/2`, verifies every stage and watermark,
/// and transactionally swaps all `S` hosts into `owner` under the org commit lock
/// before any stage joins (P0.2, P0.3, P0.9, P1.3, P1.4).
pub(crate) async fn run_startup_bootstrap(
    transport: &Transport,
    owner: &ModelOwner,
    identity: &Arc<RunIdentity>,
    cfg: &BootstrapFromObserver,
    baseline_version: u64,
    baseline_rounds: &[u64],
    stop: &CancellationToken,
) -> Result<BootstrapOutcome> {
    cfg.validate(identity.pipeline.stage_count())?;
    ensure!(
        cfg.peer != transport.peer_id(),
        "bootstrap_from_observer.peer cannot equal local peer ID"
    );
    transport.pin_observer(Some(cfg.peer));
    let _pin_guard = ObserverPinGuard(transport);
    let deadline = Instant::now() + cfg.timeout;
    let expected = Arc::new(ExpectedBoundary {
        run_id: identity.plan.run_id,
        pipeline: identity.pipeline.clone(),
        metadata_digest: identity.plan.metadata_digest,
        initial_weights_sha256: identity.plan.initial_weights_sha256,
        partition_seed: identity.plan.inputs.partition_seed,
    });

    let mut dir_watch = transport.directory_watch();
    let mut ban_watch = transport.ban_watch();
    let mut retry_delay = Duration::from_millis(250);
    let mut stale_order: Option<DocOrder> = None;

    loop {
        dir_watch.mark_unchanged();
        ban_watch.mark_unchanged();
        ensure!(
            !stop.is_cancelled() && Instant::now() < deadline,
            "startup bootstrap from observer timed out or cancelled"
        );
        ensure!(
            !transport.is_banned(&cfg.peer),
            "configured bootstrap observer is banned"
        );

        let selected = match transport
            .select_snapshot_with_gen(cfg.peer, identity.plan.run_id, cfg.snapshot_id)
            .ok()
        {
            Some((pin, rev_gen)) => {
                match check_eligibility(&pin, cfg, LoadScope::Full, baseline_rounds, stale_order) {
                    SelectionEligibility::Eligible => Some((pin, rev_gen)),
                    SelectionEligibility::WaitStale => None,
                    SelectionEligibility::FailPinnedStale => {
                        anyhow::bail!(
                            "pinned inline snapshot did not satisfy mandatory advancement and stage round floors"
                        );
                    }
                }
            }
            None => None,
        };

        let Some((pin, pin_revocation_gen)) = selected else {
            tokio::select! {
                biased;
                _ = stop.cancelled() => anyhow::bail!("bootstrap cancelled"),
                _ = tokio::time::sleep_until(deadline) => {
                    anyhow::bail!("timed out waiting for fresh eligible serving observer in directory")
                }
                res = dir_watch.changed() => {
                    if res.is_err() {
                        anyhow::bail!("directory watch closed during bootstrap");
                    }
                }
                res = ban_watch.changed() => {
                    if res.is_err() {
                        anyhow::bail!("ban watch closed during bootstrap");
                    }
                }
            }
            continue;
        };

        let pin_order = pin.fact().order;
        let pin_incarnation = pin.incarnation();

        let fetch_res = transport
            .fetch_boundary_attempt_rich(
                expected.clone(),
                &pin,
                LoadScope::Full,
                deadline,
                stop.clone(),
            )
            .await;

        match fetch_res {
            Ok(VerifiedDownloadRich::Full(verified)) => {
                // Verify per-stage round floors and mandatory advancement against exact verified stamp (P0.9).
                let mut floors_ok = verified.stamp.max_round() > 0;
                let mut any_newer = false;
                for (idx, st) in verified.stamp.stages.iter().enumerate() {
                    let base = baseline_rounds.get(idx).copied().unwrap_or(0);
                    let floor = cfg
                        .min_stage_rounds
                        .as_ref()
                        .and_then(|v| v.get(idx).copied())
                        .unwrap_or(0);
                    if st.stage_round < base.max(floor) {
                        floors_ok = false;
                    }
                    if st.stage_round > base {
                        any_newer = true;
                    }
                }
                if !floors_ok || !any_newer {
                    if cfg.snapshot_id.is_some() {
                        anyhow::bail!(
                            "pinned snapshot did not satisfy mandatory advancement and stage round floors"
                        );
                    }
                    // For large pipelines without inline stamps, wait for a strictly newer order (P0.9).
                    stale_order = Some(pin_order);
                    continue;
                }

                // Atomic linearization point: construct hosts outside lock, then run final
                // org authorization check AND infallible host swap inside ONE org lock (P0.2).
                let fence = InstallFence::default();
                let source = verified.source;
                let snapshot_id = verified.snapshot_id;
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
                let install_fut =
                    owner.install_full(verified, baseline_version, fence.clone(), commit_tx);
                tokio::pin!(install_fut);
                let installed_stamp = tokio::select! {
                    biased;
                    res = &mut install_fut => res?,
                    _ = stop.cancelled() => {
                        if fence.cancel() {
                            anyhow::bail!("bootstrap cancelled before commit");
                        }
                        let stamp = install_fut.await?;
                        ensure!(fence.is_committed(), "install fence inconsistent after stop");
                        stamp
                    }
                    _ = async {
                        loop {
                            if ban_watch.borrow().contains(&source) {
                                break;
                            }
                            if ban_watch.changed().await.is_err() {
                                std::future::pending::<()>().await;
                            }
                        }
                    } => {
                        if fence.cancel() {
                            anyhow::bail!("bootstrap observer banned before commit");
                        }
                        let stamp = install_fut.await?;
                        ensure!(fence.is_committed(), "install fence inconsistent after ban");
                        stamp
                    }
                };
                return Ok(BootstrapOutcome {
                    source,
                    snapshot_id,
                    stamp: installed_stamp,
                });
            }
            Ok(VerifiedDownloadRich::Stage(_)) => {
                anyhow::bail!("unexpected stage-only download for Full bootstrap")
            }
            Err(err) => {
                let (kind, msg) = transport_fetch_error_kind(err);
                match kind {
                    crate::net::FetchRetryKind::Stale => {
                        if cfg.snapshot_id.is_some() {
                            return Err(msg);
                        }
                        stale_order = Some(pin_order);
                    }
                    crate::net::FetchRetryKind::Retryable => {
                        if !transport_backoff_sleep(&mut retry_delay, deadline, stop).await {
                            return Err(msg.context("bootstrap timed out while retrying"));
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

/// Discovers the configured trusted Observer on `iroh-docs`, fetches ONLY stage `k` (`B[k]`)
/// over `agora/boundary/2`, verifies every stage floor in `T[0..S]` and strict advancement of
/// stage `k` itself, and transactionally installs the single stage into a pristine Partial owner
/// under the org commit lock (ADR 008 §2).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_stage_startup_bootstrap(
    transport: &Transport,
    owner: &ModelOwner,
    identity: &Arc<RunIdentity>,
    stage_id: StageId,
    cfg: &BootstrapFromObserver,
    baseline_version: u64,
    baseline_rounds: &[u64],
    stop: &CancellationToken,
) -> Result<StageBootstrapOutcome> {
    let stage_count = identity.pipeline.stage_count();
    ensure!(
        stage_id < stage_count,
        "bootstrap stage {stage_id} out of bounds for {stage_count}"
    );
    cfg.validate(stage_count)?;
    ensure!(
        cfg.peer != transport.peer_id(),
        "bootstrap_from_observer.peer cannot equal local peer ID"
    );
    transport.pin_observer(Some(cfg.peer));
    let _pin_guard = ObserverPinGuard(transport);
    let deadline = Instant::now() + cfg.timeout;
    let scope = LoadScope::Stage(stage_id);
    let expected = Arc::new(ExpectedBoundary {
        run_id: identity.plan.run_id,
        pipeline: identity.pipeline.clone(),
        metadata_digest: identity.plan.metadata_digest,
        initial_weights_sha256: identity.plan.initial_weights_sha256,
        partition_seed: identity.plan.inputs.partition_seed,
    });

    let mut dir_watch = transport.directory_watch();
    let mut ban_watch = transport.ban_watch();
    let mut retry_delay = Duration::from_millis(250);
    let mut stale_order: Option<DocOrder> = None;

    loop {
        dir_watch.mark_unchanged();
        ban_watch.mark_unchanged();
        ensure!(
            !stop.is_cancelled() && Instant::now() < deadline,
            "stage startup bootstrap from observer timed out or cancelled"
        );
        ensure!(
            !transport.is_banned(&cfg.peer),
            "configured bootstrap observer is banned"
        );

        let selected = match transport
            .select_snapshot_with_gen(cfg.peer, identity.plan.run_id, cfg.snapshot_id)
            .ok()
        {
            Some((pin, rev_gen)) => {
                match check_eligibility(&pin, cfg, scope, baseline_rounds, stale_order) {
                    SelectionEligibility::Eligible => Some((pin, rev_gen)),
                    SelectionEligibility::WaitStale => None,
                    SelectionEligibility::FailPinnedStale => {
                        anyhow::bail!(
                            "pinned inline snapshot did not advance stage {stage_id} or satisfy floors"
                        );
                    }
                }
            }
            None => None,
        };

        let Some((pin, pin_revocation_gen)) = selected else {
            tokio::select! {
                biased;
                _ = stop.cancelled() => anyhow::bail!("stage bootstrap cancelled"),
                _ = tokio::time::sleep_until(deadline) => {
                    anyhow::bail!("timed out waiting for fresh eligible serving observer in directory")
                }
                res = dir_watch.changed() => {
                    if res.is_err() {
                        anyhow::bail!("directory watch closed during stage bootstrap");
                    }
                }
                res = ban_watch.changed() => {
                    if res.is_err() {
                        anyhow::bail!("ban watch closed during stage bootstrap");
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
            Ok(VerifiedDownloadRich::Stage(verified)) => {
                // Check every supplied floor across 0..S AND require stage k itself to advance strictly.
                let mut floors_ok = verified.image.max_round() > 0;
                for (idx, st) in verified.image.stages.iter().enumerate() {
                    let base = baseline_rounds.get(idx).copied().unwrap_or(0);
                    let floor = cfg
                        .min_stage_rounds
                        .as_ref()
                        .and_then(|v| v.get(idx).copied())
                        .unwrap_or(0);
                    if st.stage_round < base.max(floor) {
                        floors_ok = false;
                    }
                }
                let base_k = baseline_rounds
                    .get(usize::from(stage_id))
                    .copied()
                    .unwrap_or(0);
                let sel_stamp = verified.image.stages[usize::from(stage_id)];
                let k_advanced = sel_stamp.stage_round > base_k;
                if !floors_ok || !k_advanced {
                    if cfg.snapshot_id.is_some() {
                        anyhow::bail!(
                            "pinned snapshot did not advance stage {stage_id} or satisfy floors"
                        );
                    }
                    stale_order = Some(pin_order);
                    continue;
                }

                let fence = InstallFence::default();
                let source = verified.source;
                let snapshot_id = verified.snapshot_id;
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
                let install_fut =
                    owner.install_stage(verified, baseline_version, fence.clone(), commit_tx);
                tokio::pin!(install_fut);
                let (owner_version, stage_stamp, parameters) = tokio::select! {
                    biased;
                    res = &mut install_fut => res?,
                    _ = stop.cancelled() => {
                        if fence.cancel() {
                            anyhow::bail!("stage bootstrap cancelled before commit");
                        }
                        let res = install_fut.await?;
                        ensure!(fence.is_committed(), "install fence inconsistent after stop");
                        res
                    }
                    _ = async {
                        loop {
                            if ban_watch.borrow().contains(&source) {
                                break;
                            }
                            if ban_watch.changed().await.is_err() {
                                std::future::pending::<()>().await;
                            }
                        }
                    } => {
                        if fence.cancel() {
                            anyhow::bail!("bootstrap observer banned before commit");
                        }
                        let res = install_fut.await?;
                        ensure!(fence.is_committed(), "install fence inconsistent after ban");
                        res
                    }
                };
                return Ok(StageBootstrapOutcome {
                    source,
                    snapshot_id,
                    owner_version,
                    stage: stage_stamp,
                    parameters,
                });
            }
            Ok(VerifiedDownloadRich::Full(_)) => {
                anyhow::bail!("unexpected full download for Stage bootstrap")
            }
            Err(err) => {
                let (kind, msg) = transport_fetch_error_kind(err);
                match kind {
                    crate::net::FetchRetryKind::Stale => {
                        if cfg.snapshot_id.is_some() {
                            return Err(msg);
                        }
                        stale_order = Some(pin_order);
                    }
                    crate::net::FetchRetryKind::Retryable => {
                        if !transport_backoff_sleep(&mut retry_delay, deadline, stop).await {
                            return Err(msg.context("stage bootstrap timed out while retrying"));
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
