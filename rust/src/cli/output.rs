//! Public training and observer metrics. Local bootstrap messages never reach this formatter.
use agora_server::core::Progress;

fn hex(id: &[u8]) -> String {
    id.iter().map(|v| format!("{v:02x}")).collect()
}

pub(super) fn report(event: Progress) {
    match event {
        Progress::Invite { ticket, peers } => {
            println!("invite={ticket}\ndiscovery_target={peers} via=iroh-gossip")
        }
        Progress::Started {
            name,
            run,
            pipeline_digest,
            layout,
            layouts,
            stages,
            device,
            peers,
            trainers_by_stage,
            parameters,
            documents,
            validation_loss,
            timings,
        } => {
            let by_stage = trainers_by_stage
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let layout_list = layouts.iter().map(|l| hex(l)).collect::<Vec<_>>().join(",");
            println!(
                "peer={name} run={} pipeline={} layout={} layouts={layout_list} stages={stages} device={device} peers={peers} trainers_by_stage={by_stage} params={parameters} documents={documents} step=0 val_loss={validation_loss:.8} {timings}",
                hex(&run),
                hex(&pipeline_digest),
                hex(&layout)
            )
        }
        Progress::ObserverStarted {
            peer,
            run,
            pipeline_digest,
            layouts,
            trainers_by_stage,
            parameters,
            stamps,
            timings,
        } => {
            let by_stage = trainers_by_stage
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let layout_list = layouts.iter().map(|l| hex(l)).collect::<Vec<_>>().join(",");
            println!(
                "role=observer peer={} run={} pipeline={} stages={} layouts={layout_list} trainers_by_stage={by_stage} params={parameters} owner_version={} min_round={} max_round={} {timings}",
                hex(&peer),
                hex(&run),
                hex(&pipeline_digest),
                layouts.len(),
                stamps.owner_version,
                stamps.min_round(),
                stamps.max_round()
            )
        }
        Progress::SnapshotPublished {
            peer,
            run,
            snapshot_id,
            stamp,
        } => println!(
            "snapshot_published=true peer={} run={} snapshot_id={} owner_version={} min_round={} max_round={}",
            hex(&peer),
            hex(&run),
            hex(&snapshot_id),
            stamp.owner_version,
            stamp.min_round(),
            stamp.max_round()
        ),
        Progress::Bootstrapped {
            source,
            snapshot_id,
            stamp,
        } => {
            let stage_rounds = stamp
                .stages
                .iter()
                .map(|s| format!("{}:r{}:v{}", s.stage_id, s.stage_round, s.param_version))
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "bootstrapped=true source={} snapshot_id={} owner_version={} min_round={} max_round={} stage_stamps={stage_rounds}",
                hex(&source),
                hex(&snapshot_id),
                stamp.owner_version,
                stamp.min_round(),
                stamp.max_round()
            )
        }
        Progress::Report {
            peer,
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
        } => println!(
            "step={step} peer={peer} version={version} train_loss={train_loss:.8} val_loss={validation_loss:.8} tokens/s={tokens_per_second:.3} attempts={attempts} applied={applied} exchanges={exchanges} bytes_sent={sent} payload_bytes={sent} raw_fp32_bytes={raw} final={final_report}"
        ),
        Progress::RoundCompleted {
            peer,
            stage,
            mode,
            round,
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
            reason,
            elapsed_ms,
        } => {
            let ids = roster
                .iter()
                .map(|id| hex(id))
                .collect::<Vec<_>>()
                .join(",");
            let modes = roster_modes
                .iter()
                .map(|m| format!("{m:?}"))
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "round={round} stage={stage} mode={mode:?} peer={} group={} peers={} roster={ids} roster_modes={modes} weight={weight} updated_elems={updated_elems} remote_elems={remote_elems} total_elems={total_elems} min_weight_sum={min_weight_sum} min_contributors={min_contributors} contribution_bytes={} mean_bytes={} framing_bytes={} control_bytes={} follower_bytes={} follower_streams={} missing_chunks={} noop_chunks={} deadline_elapsed={} written={} received={} retired_senders={} retired_reducers={} sentinel_rejected_senders={} sentinel_rejected_means={} sentinel_monitored_senders={} sentinel_monitored_means={} outcome={outcome:?} reason={reason} elapsed_ms={elapsed_ms}",
                hex(&peer),
                group.map_or_else(|| "none".into(), |id| hex(&id)),
                roster.len(),
                stats.contributions,
                stats.replies,
                stats.framing,
                stats.control_bytes,
                stats.follower_bytes,
                stats.follower_streams,
                stats.missing_chunks,
                stats.noop_chunks,
                stats.deadline_elapsed,
                stats.written,
                stats.received,
                stats.retired_senders,
                stats.retired_reducers,
                stats.sentinel_rejected_senders,
                stats.sentinel_rejected_means,
                stats.sentinel_monitored_senders,
                stats.sentinel_monitored_means
            );
        }
        Progress::Leaving(n) => println!("leaving step={n}"),
        Progress::Saved(path, ms) => println!("checkpoint={} save_ms={ms}", path.display()),
    }
}
