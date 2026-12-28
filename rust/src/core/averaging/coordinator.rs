//! Concurrent multi-stage SPARTA coordinator managing `S` independent
//! [`StageSession`]s over one shared [`ModelOwner`] and one `JoinSet`.

use std::{collections::BTreeSet, sync::Arc, time::Duration};

use anyhow::{Context, Result, ensure};
use tokio::{sync::mpsc, task::JoinSet};
use tokio_util::sync::CancellationToken;

use super::state_averager_sparta::{StageBinding, StageCounters, run_stage_attempt};
use crate::{
    core::{Progress, server::owner::ModelOwner},
    models::spec::StageId,
    net::{
        StageHealth, StageSession,
        protocol::{PeerId, matchmaking::RoundLimits, scheduling::StageControl},
    },
    tch::WireCodec,
};

struct StageSlot {
    session: Arc<StageSession>,
    binding: StageBinding,
    busy: bool,
    counters: StageCounters,
}

/// Multiplexes `0..S` independent SPARTA stage sessions without cross-stage round barriers.
pub(crate) struct MultiStageCoordinator {
    stages: Vec<StageSlot>,
    owner: ModelOwner,
    codec: WireCodec,
    limits: RoundLimits,
    pending: JoinSet<Result<(StageId, Progress)>>,
    watchers: JoinSet<()>,
    stop: CancellationToken,
    cursor: usize,
}

impl MultiStageCoordinator {
    /// Creates a coordinator over `sessions` in ascending stage order `0..S` (empty for Solo),
    /// returning `(coordinator, changes_rx)` so callers can select on completions and membership
    /// changes simultaneously without overlapping mutable borrows.
    pub(crate) fn new(
        sessions: Vec<(Arc<StageSession>, StageBinding)>,
        owner: ModelOwner,
        codec: WireCodec,
        limits: RoundLimits,
    ) -> Result<(Self, mpsc::Receiver<StageId>)> {
        let cap = sessions.len().max(1);
        let (changes_tx, changes_rx) = mpsc::channel(cap);
        let stop = CancellationToken::new();
        let mut watchers = JoinSet::new();
        let mut stages = Vec::with_capacity(sessions.len());

        let mut prev_stage: Option<StageId> = None;
        for (session, binding) in sessions {
            ensure!(
                session.stage_id() == binding.stage,
                "stage session {} disagrees with binding {}",
                session.stage_id(),
                binding.stage
            );
            if let Some(prev) = prev_stage {
                ensure!(
                    binding.stage > prev,
                    "stage sessions must be strictly ascending ({} after {prev})",
                    binding.stage
                );
            }
            prev_stage = Some(binding.stage);
            let mut rx = session.subscribe_changes();
            let tx = changes_tx.clone();
            let stage_id = binding.stage;
            let w_stop = stop.clone();
            watchers.spawn(async move {
                loop {
                    tokio::select! {
                        biased;
                        _ = w_stop.cancelled() => break,
                        res = rx.changed() => {
                            let _ = tx.try_send(stage_id);
                            if res.is_err() {
                                break;
                            }
                        }
                    }
                }
            });
            stages.push(StageSlot {
                session,
                binding,
                busy: false,
                counters: StageCounters::default(),
            });
        }

        Ok((
            Self {
                stages,
                owner,
                codec,
                limits,
                pending: JoinSet::new(),
                watchers,
                stop,
                cursor: 0,
            },
            changes_rx,
        ))
    }

    /// Returns `(stage_id, StageControl)` pairs in ascending order for owner registration.
    pub(crate) fn controls(&self) -> Vec<(StageId, StageControl)> {
        self.stages
            .iter()
            .map(|s| (s.binding.stage, s.session.control()))
            .collect()
    }

    /// Verifies that every hosted stage observes the exact expected local trainer cohort.
    pub(crate) fn verify_local_cohort(
        &self,
        my_id: PeerId,
        expected: &BTreeSet<PeerId>,
    ) -> Result<()> {
        for slot in &self.stages {
            let mut live: BTreeSet<PeerId> = slot.session.remotes().ids.into_iter().collect();
            live.insert(my_id);
            ensure!(
                live == *expected,
                "stage {} local cohort mismatch: expected {} peers, observed {}",
                slot.binding.stage,
                expected.len(),
                live.len()
            );
        }
        Ok(())
    }

    /// Returns `true` if any hosted stage has an in-flight SPARTA attempt.
    pub(crate) fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Returns `true` if any hosted stage subscription is degraded.
    pub(crate) fn any_degraded(&self) -> bool {
        self.stages.iter().any(|s| s.session.degraded())
    }

    /// Checks whether any hosted stage suffered a terminal [`StageHealth::Failed`].
    pub(crate) fn check_terminal_health(&self) -> Result<()> {
        for s in &self.stages {
            ensure!(
                s.session.health() != StageHealth::Failed,
                "stage {} discovery failed terminally",
                s.binding.stage
            );
        }
        Ok(())
    }

    /// Scans all free healthy stages in rotating priority order and launches any due attempts.
    pub(crate) fn launch_due(&mut self, threshold: u64, drain: bool) -> Result<()> {
        let count = self.stages.len();
        if count == 0 {
            return Ok(());
        }
        let interval = Duration::from_millis(self.limits.round_ms.min(120_000));
        let start = self.cursor % count;
        self.cursor = self.cursor.wrapping_add(1);
        for offset in 0..count {
            let idx = (start + offset) % count;
            let slot = &mut self.stages[idx];
            if slot.busy || slot.session.health() != StageHealth::Live {
                continue;
            }
            let Some(round) = slot.session.due(threshold, interval, drain)? else {
                continue;
            };
            slot.busy = true;
            slot.counters.attempts += 1;
            let session = slot.session.clone();
            let owner = self.owner.clone();
            let binding = slot.binding;
            let codec = self.codec;
            let limits = self.limits;
            self.pending.spawn(run_stage_attempt(
                session, owner, binding, codec, limits, round,
            ));
        }
        Ok(())
    }

    /// Waits for the next completed SPARTA attempt across all hosted stages.
    pub(crate) async fn next_completion(&mut self) -> Result<Option<Progress>> {
        let Some(res) = self.pending.join_next().await else {
            return Ok(None);
        };
        let (stage, event) = res.context("sparta stage task panicked")??;
        let slot = self
            .stages
            .iter_mut()
            .find(|s| s.binding.stage == stage)
            .context("completion for unknown stage")?;
        slot.busy = false;
        if let Progress::RoundCompleted {
            stats,
            updated_elems,
            remote_elems,
            ..
        } = &event
        {
            slot.counters.sent += stats.payload_bytes;
            slot.counters.raw += stats.raw_fp32_bytes;
            slot.counters.applied += usize::from(*updated_elems > 0);
            slot.counters.exchanges += usize::from(*remote_elems > 0);
        }
        Ok(Some(event))
    }

    /// Drains all currently in-flight attempts across all hosted stages.
    pub(crate) async fn drain(&mut self, report: &impl Fn(Progress)) -> Result<()> {
        while let Some(event) = self.next_completion().await? {
            report(event);
        }
        Ok(())
    }

    /// Aborts any remaining in-flight stage attempts and waits until every worker
    /// task has terminated cleanly, preventing post-shutdown owner writes (P0.5).
    pub(crate) async fn abort_and_reap(&mut self) {
        self.pending.shutdown().await;
        for slot in &mut self.stages {
            slot.busy = false;
        }
    }

    /// Cancels watchers and aborts any remaining tasks cleanly, returning owned `StageSession`s.
    pub(crate) async fn close(mut self) -> Vec<Arc<StageSession>> {
        self.stop.cancel();
        self.pending.shutdown().await;
        self.watchers.shutdown().await;
        self.stages.into_iter().map(|s| s.session).collect()
    }

    /// Returns SPARTA `(attempts, applied, exchanges, sent_bytes, raw_bytes)` counters for `stage`.
    pub(crate) fn stage_counters(&self, stage: StageId) -> Option<(usize, usize, usize, u64, u64)> {
        self.stages
            .iter()
            .find(|s| s.binding.stage == stage)
            .map(|s| {
                (
                    s.counters.attempts,
                    s.counters.applied,
                    s.counters.exchanges,
                    s.counters.sent,
                    s.counters.raw,
                )
            })
    }

    /// Builds an aggregate [`Progress::Report`] summing attempts/applied/exchanges/bytes across stages.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn report(
        &self,
        peer: &str,
        step: usize,
        version: u64,
        train_loss: f64,
        validation_loss: f64,
        tokens_per_second: f64,
        final_report: bool,
    ) -> Progress {
        let mut attempts = 0;
        let mut applied = 0;
        let mut exchanges = 0;
        let mut sent = 0;
        let mut raw = 0;
        for s in &self.stages {
            attempts += s.counters.attempts;
            applied += s.counters.applied;
            exchanges += s.counters.exchanges;
            sent += s.counters.sent;
            raw += s.counters.raw;
        }
        Progress::Report {
            peer: peer.into(),
            step,
            version,
            train_loss,
            validation_loss,
            tokens_per_second,
            attempts,
            applied,
            exchanges,
            sent,
            raw,
            final_report,
        }
    }
}
