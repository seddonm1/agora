//! Controller-owned matching, remote evidence and commit accounting.
use crate::{
    core::{Progress, RoundOutcome, server::owner::ModelOwner},
    models::spec::{Digest, StageId},
    net::{StageSession, TransferStats, protocol::matchmaking::RoundLimits},
    tch::WireCodec,
};
use anyhow::{Result, ensure};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::task::JoinSet;

/// Immutable stage identity verified on every matched SPARTA round.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StageBinding {
    pub run: Digest,
    pub stage: StageId,
    pub layout: Digest,
}

pub(crate) struct Synchronizer {
    session: Option<Arc<StageSession>>,
    owner: ModelOwner,
    binding: StageBinding,
    codec: WireCodec,
    limits: RoundLimits,
    pub pending: JoinSet<Result<Progress>>,
    attempts: usize,
    applied: usize,
    exchanges: usize,
    sent: u64,
    raw: u64,
}
impl Synchronizer {
    pub fn new(
        session: Option<Arc<StageSession>>,
        owner: ModelOwner,
        binding: StageBinding,
        codec: WireCodec,
        timeout: Duration,
    ) -> Result<Self> {
        Ok(Self {
            session,
            owner,
            binding,
            codec,
            limits: RoundLimits::new(timeout)?,
            pending: JoinSet::new(),
            attempts: 0,
            applied: 0,
            exchanges: 0,
            sent: 0,
            raw: 0,
        })
    }
    pub fn try_launch(&mut self, threshold: u64, drain: bool) -> Result<()> {
        let Some(session) = self.session.clone() else {
            return Ok(());
        };
        if !self.pending.is_empty() {
            return Ok(());
        }
        let interval = Duration::from_millis(self.limits.round_ms.min(120000));
        let Some(round) = session.due(threshold, interval, drain)? else {
            return Ok(());
        };
        let owner = self.owner.clone();
        let binding = self.binding;
        let codec = self.codec;
        let limits = self.limits;
        self.attempts += 1;
        self.pending.spawn(async move {
            let start = Instant::now();
            let peer = session.peer_id();
            let total_elems = owner.prepare(binding.stage, round).await?;
            let Some(offer) = session
                .matchmake(round, binding.layout, codec, total_elems, limits)
                .await?
            else {
                return Ok(Progress::RoundCompleted {
                    stage: binding.stage,
                    round,
                    peer,
                    group: None,
                    roster: vec![],
                    weight: 0,
                    updated_elems: 0,
                    remote_elems: 0,
                    total_elems,
                    min_weight_sum: 0,
                    min_contributors: 0,
                    stats: TransferStats::default(),
                    outcome: RoundOutcome::Skipped,
                    reason: "no_group".into(),
                    elapsed_ms: start.elapsed().as_millis() as u64,
                });
            };
            let offer_group = offer.group();
            ensure!(
                offer_group.run_id == binding.run
                    && offer_group.stage_id == binding.stage
                    && offer_group.layout_fingerprint == binding.layout
                    && offer_group.codec == codec,
                "offered group identity mismatch for stage {}",
                binding.stage
            );
            let (accepted, snapshot) = owner.accept(binding.stage, offer).await?;
            #[cfg(feature = "test-hooks")]
            let trace = std::env::var_os("AGORA_TEST_TRACE_DIR").map(|dir| {
                std::path::PathBuf::from(dir)
                    .join(format!("{}-{round}", blake3::Hash::from_bytes(peer)))
            });
            #[cfg(feature = "test-hooks")]
            if let Some(path) = trace.clone() {
                let saved = snapshot.clone();
                tokio::task::spawn_blocking(move || {
                    std::fs::write(
                        path.with_extension("pre"),
                        bytemuck::cast_slice(saved.values()),
                    )
                })
                .await??;
            }
            let output = accepted.execute(snapshot).await?;
            let g = output.group();
            ensure!(
                g.run_id == binding.run
                    && g.stage_id == binding.stage
                    && g.layout_fingerprint == binding.layout
                    && g.codec == codec,
                "matched group identity mismatch for stage {}",
                binding.stage
            );
            let group = Some(g.group_id);
            let roster = g.ordered_peers.iter().map(|p| p.0).collect::<Vec<_>>();
            let weight = output.weight();
            let stats = output.stats().clone();
            let mut remote_elems = 0;
            let mut min_weight_sum = u128::MAX;
            let mut min_contributors = usize::MAX;
            for (i, proof) in output.evidence().iter().enumerate() {
                let proof = proof.unwrap_or_default();
                min_weight_sum = min_weight_sum.min(proof.weight_sum);
                min_contributors = min_contributors
                    .min(proof.positive.iter().map(|b| b.count_ones() as usize).sum());
                if roster
                    .iter()
                    .enumerate()
                    .any(|(j, id)| *id != peer && proof.contains(j))
                {
                    remote_elems += g.elem_range(i as u32).len();
                }
            }
            let updated_elems = owner
                .apply(
                    binding.stage,
                    output,
                    #[cfg(feature = "test-hooks")]
                    trace,
                )
                .await?;
            let (outcome, reason) = if remote_elems == total_elems
                && stats.retired_reducers + stats.retired_senders == 0
                && !stats.deadline_elapsed
            {
                (RoundOutcome::Full, "complete")
            } else if updated_elems > 0 {
                (
                    RoundOutcome::Partial,
                    if stats.deadline_elapsed {
                        "deadline"
                    } else {
                        "partial_coverage"
                    },
                )
            } else if stats.sentinel_rejected_means > 0 && stats.missing_chunks == 0 {
                (RoundOutcome::Aborted, "sentinel_rejected")
            } else if stats.noop_chunks > 0 && stats.missing_chunks == 0 {
                (RoundOutcome::AllNoOp, "zero_denominator")
            } else {
                (RoundOutcome::Aborted, "no_usable_means")
            };
            Ok(Progress::RoundCompleted {
                stage: binding.stage,
                round,
                peer,
                group,
                roster,
                weight,
                updated_elems,
                remote_elems,
                total_elems,
                min_weight_sum,
                min_contributors,
                stats,
                outcome,
                reason: reason.into(),
                elapsed_ms: start.elapsed().as_millis() as u64,
            })
        });
        Ok(())
    }
    pub fn finish_pending(&mut self, event: Progress, report: &impl Fn(Progress)) {
        if let Progress::RoundCompleted {
            stats,
            updated_elems,
            remote_elems,
            ..
        } = &event
        {
            self.sent += stats.payload_bytes;
            self.raw += stats.raw_fp32_bytes;
            self.applied += usize::from(*updated_elems > 0);
            self.exchanges += usize::from(*remote_elems > 0);
        }
        report(event);
    }
    pub async fn drain(&mut self, report: &impl Fn(Progress)) -> Result<()> {
        while let Some(result) = self.pending.join_next().await {
            self.finish_pending(result??, report);
        }
        Ok(())
    }
    pub async fn close(&mut self) {
        self.pending.shutdown().await;
    }
    #[allow(clippy::too_many_arguments)]
    pub fn report(
        &self,
        peer: &str,
        step: usize,
        version: u64,
        train_loss: f64,
        validation_loss: f64,
        tokens_per_second: f64,
        final_report: bool,
    ) -> Progress {
        Progress::Report {
            peer: peer.into(),
            step,
            version,
            train_loss,
            validation_loss,
            tokens_per_second,
            attempts: self.attempts,
            applied: self.applied,
            exchanges: self.exchanges,
            sent: self.sent,
            raw: self.raw,
            final_report,
        }
    }
}
