//! Public training metrics. Local bootstrap messages never reach this formatter.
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
            layout,
            stages,
            device,
            peers,
            parameters,
            documents,
            validation_loss,
            timings,
        } => println!(
            "peer={name} run={} layout={} stages={stages} device={device} peers={peers} params={parameters} documents={documents} step=0 val_loss={validation_loss:.8} {timings}",
            hex(&run),
            hex(&layout)
        ),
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
            round,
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
            reason,
            elapsed_ms,
        } => {
            let ids = roster
                .iter()
                .map(|id| hex(id))
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "round={round} stage={stage} peer={} group={} peers={} roster={ids} weight={weight} updated_elems={updated_elems} remote_elems={remote_elems} total_elems={total_elems} min_weight_sum={min_weight_sum} min_contributors={min_contributors} contribution_bytes={} mean_bytes={} framing_bytes={} control_bytes={} missing_chunks={} noop_chunks={} deadline_elapsed={} written={} received={} retired_senders={} retired_reducers={} sentinel_rejected_senders={} sentinel_rejected_means={} sentinel_monitored_senders={} sentinel_monitored_means={} outcome={outcome:?} reason={reason} elapsed_ms={elapsed_ms}",
                hex(&peer),
                group.map_or_else(|| "none".into(), |id| hex(&id)),
                roster.len(),
                stats.contributions,
                stats.replies,
                stats.framing,
                stats.control_bytes,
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
