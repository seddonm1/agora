//! Per-stage SPARTA attempt execution bound to an immutable `StageBinding`.
use crate::{
    core::{Progress, RoundOutcome, server::owner::ModelOwner},
    models::spec::{Digest, StageId},
    net::{
        StageSession, TransferStats,
        protocol::{AveragingMode, matchmaking::RoundLimits},
    },
    tch::WireCodec,
};
use anyhow::{Result, ensure};
use std::{sync::Arc, time::Instant};

/// Immutable stage identity verified on every matched SPARTA round.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StageBinding {
    pub run: Digest,
    pub stage: StageId,
    pub layout: Digest,
}

/// Per-stage aggregate exchange counters owned by [`super::coordinator::MultiStageCoordinator`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StageCounters {
    pub attempts: usize,
    pub applied: usize,
    pub exchanges: usize,
    pub sent: u64,
    pub raw: u64,
}

/// Runs one bound SPARTA matchmaking + AllReduce + commit attempt for `binding.stage`.
pub(crate) async fn run_stage_attempt(
    session: Arc<StageSession>,
    owner: ModelOwner,
    binding: StageBinding,
    codec: WireCodec,
    limits: RoundLimits,
    round: u64,
) -> Result<(StageId, Progress)> {
    let start = Instant::now();
    let peer = session.peer_id();
    let mode = session.control().progress().mode;
    let total_elems = owner.prepare(binding.stage, round).await?;
    let Some(offer) = session
        .matchmake(round, binding.layout, codec, total_elems, limits)
        .await?
    else {
        return Ok((
            binding.stage,
            Progress::RoundCompleted {
                stage: binding.stage,
                mode,
                round,
                peer,
                group: None,
                roster: vec![],
                roster_modes: vec![],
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
            },
        ));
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
    let (accepted, snapshot) = match owner.accept(binding.stage, offer).await {
        Ok(pair) => pair,
        // Recoverable scheduling race (offer expired/superseded/peer banned while queued
        // behind owner work): skip this stage round without killing sibling stages (P0.8).
        Err(err) if err.downcast_ref::<crate::net::OfferStaleError>().is_some() => {
            return Ok((
                binding.stage,
                Progress::RoundCompleted {
                    stage: binding.stage,
                    mode,
                    round,
                    peer,
                    group: None,
                    roster: vec![],
                    roster_modes: vec![],
                    weight: 0,
                    updated_elems: 0,
                    remote_elems: 0,
                    total_elems,
                    min_weight_sum: 0,
                    min_contributors: 0,
                    stats: TransferStats::default(),
                    outcome: RoundOutcome::Skipped,
                    reason: "offer_stale_or_ineligible".into(),
                    elapsed_ms: start.elapsed().as_millis() as u64,
                },
            ));
        }
        Err(err) => return Err(err),
    };
    #[cfg(feature = "test-hooks")]
    let trace = std::env::var_os("AGORA_TEST_TRACE_DIR").map(|dir| {
        std::path::PathBuf::from(dir).join(format!(
            "{}-s{}-{round}",
            blake3::Hash::from_bytes(peer),
            binding.stage
        ))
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
    // P0-04: Capture a generation-qualified owner publication fence token BEFORE dispatching
    // onto the network and enforce it continuously inside `streams::execute` / `write_data`!
    let publish_token = if mode == AveragingMode::Normal {
        let Some(tok) = owner.publish_token() else {
            drop(accepted);
            return Ok((
                binding.stage,
                Progress::RoundCompleted {
                    stage: binding.stage,
                    mode,
                    round,
                    peer,
                    group: None,
                    roster: vec![],
                    roster_modes: vec![],
                    weight: 0,
                    updated_elems: 0,
                    remote_elems: 0,
                    total_elems,
                    min_weight_sum: 0,
                    min_contributors: 0,
                    stats: TransferStats::default(),
                    outcome: RoundOutcome::Skipped,
                    reason: "recovery_fenced".into(),
                    elapsed_ms: start.elapsed().as_millis() as u64,
                },
            ));
        };
        Some(tok)
    } else {
        None
    };
    let output = match accepted.execute_with_fence(snapshot, publish_token).await {
        Ok(out) => out,
        Err(err)
            if err
                .downcast_ref::<crate::net::PublishFencedError>()
                .is_some() =>
        {
            return Ok((
                binding.stage,
                Progress::RoundCompleted {
                    stage: binding.stage,
                    mode,
                    round,
                    peer,
                    group: None,
                    roster: vec![],
                    roster_modes: vec![],
                    weight: 0,
                    updated_elems: 0,
                    remote_elems: 0,
                    total_elems,
                    min_weight_sum: 0,
                    min_contributors: 0,
                    stats: TransferStats::default(),
                    outcome: RoundOutcome::Skipped,
                    reason: "recovery_fenced".into(),
                    elapsed_ms: start.elapsed().as_millis() as u64,
                },
            ));
        }
        Err(err) => return Err(err),
    };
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
    let roster_modes = g.ordered_peers.iter().map(|p| p.1).collect::<Vec<_>>();
    let weight = output.weight();
    let stats = output.stats().clone();
    let mut remote_elems = 0;
    let mut min_weight_sum = u128::MAX;
    let mut min_contributors = usize::MAX;
    for (i, proof) in output.evidence().iter().enumerate() {
        let proof = proof.unwrap_or_default();
        min_weight_sum = min_weight_sum.min(proof.weight_sum);
        min_contributors =
            min_contributors.min(proof.positive.iter().map(|b| b.count_ones() as usize).sum());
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
    } else if (stats.noop_chunks > 0 || (mode == AveragingMode::Observer && updated_elems == 0))
        && stats.missing_chunks == 0
    {
        (RoundOutcome::AllNoOp, "zero_denominator")
    } else {
        (RoundOutcome::Aborted, "no_usable_means")
    };
    Ok((
        binding.stage,
        Progress::RoundCompleted {
            stage: binding.stage,
            mode,
            round,
            peer,
            group,
            roster,
            roster_modes,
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
        },
    ))
}
