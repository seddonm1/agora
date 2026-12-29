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
        Progress::PartialStarted {
            role,
            peer,
            run,
            pipeline_digest,
            stages,
            stage_id,
            layout,
            device,
            parameters,
            owner_version,
            stage_stamp,
            live_stage_normals,
            max_active_leases,
            max_activation_bytes,
            documents,
            timings,
        } => {
            let docs = documents.map_or_else(|| "none".into(), |d| d.to_string());
            println!(
                "role={role} peer={} run={} pipeline={} stages={stages} stage={stage_id} layout={} device={device} params={parameters} owner_version={owner_version} stage_round={} param_version={} live_normals={live_stage_normals} max_leases={max_active_leases} max_act_bytes={max_activation_bytes} documents={docs} {timings}",
                hex(&peer),
                hex(&run),
                hex(&pipeline_digest),
                hex(&layout),
                stage_stamp.stage_round,
                stage_stamp.param_version,
            )
        }
        Progress::StageBootstrapped {
            source,
            snapshot_id,
            stage_id,
            stage_round,
            param_version,
            owner_version,
        } => println!(
            "stage_bootstrapped=true source={} snapshot_id={} stage={stage_id} stage_round={stage_round} param_version={param_version} owner_version={owner_version}",
            hex(&source),
            hex(&snapshot_id),
        ),
        Progress::PipelineReport {
            role,
            step,
            attempts,
            prepared,
            local_commits,
            confirmed_chains,
            unknown_decisions,
            aborts,
            micros,
            window,
            tokens_per_second,
            mean_loss,
            forward_bytes,
            backward_bytes,
        } => {
            let loss = mean_loss.map_or_else(|| "none".into(), |v| format!("{v:.8}"));
            println!(
                "pipeline_report=true role={role} step={step} attempts={attempts} prepared={prepared} local_commits={local_commits} confirmed={confirmed_chains} unknown={unknown_decisions} aborts={aborts} micros={micros} window={window} tokens/s={tokens_per_second:.3} loss={loss} fwd_bytes={forward_bytes} bwd_bytes={backward_bytes}"
            )
        }
        Progress::PipelineHealth {
            active_leases,
            peak_leases,
            active_bytes,
            peak_bytes,
            ttl_evictions,
            cancellations,
            replay_mismatches,
            sentinel_rejected_forward,
            sentinel_rejected_backward,
            sentinel_strikes,
            sentinel_votes,
        } => println!(
            "pipeline_health=true active_leases={active_leases} peak_leases={peak_leases} active_bytes={active_bytes} peak_bytes={peak_bytes} ttl_evictions={ttl_evictions} cancellations={cancellations} replay_mismatches={replay_mismatches} sentinel_rej_fwd={sentinel_rejected_forward} sentinel_rej_bwd={sentinel_rejected_backward} sentinel_strikes={sentinel_strikes} sentinel_votes={sentinel_votes}"
        ),
        Progress::PartialReport {
            peer,
            stage_id,
            step,
            owner_version,
            param_version,
            stage_round,
            credit_tokens,
            attempts,
            applied,
            exchanges,
            sent,
            raw,
            train_loss,
            final_report,
        } => {
            let loss = train_loss.map_or_else(|| "none".into(), |v| format!("{v:.8}"));
            println!(
                "partial_report=true peer={peer} stage={stage_id} step={step} owner_version={owner_version} param_version={param_version} stage_round={stage_round} credit_tokens={credit_tokens} attempts={attempts} applied={applied} exchanges={exchanges} payload_bytes={sent} raw_fp32_bytes={raw} train_loss={loss} final={final_report}"
            )
        }
        Progress::PipelineAttemptTerminal {
            attempt_seq,
            local_updated,
            applied_delivered,
            commit_unknown,
            ..
        } => {
            if commit_unknown || !applied_delivered {
                println!(
                    "pipeline_outcome_warning=true attempt_seq={attempt_seq} local_updated={local_updated} applied_delivered={applied_delivered} commit_unknown={commit_unknown}"
                );
            }
        }
        Progress::LocalTrainingDone { .. } => {}
        Progress::StepRejected {
            attempt_seq,
            successful_steps,
            reason,
            source,
            mean_loss,
            global_grad_norm,
            observed,
            consecutive_rejections,
            recovery_tier,
            component,
            provenance,
            ..
        } => {
            let loss_s = mean_loss.map_or_else(|| "nonfinite".into(), |v| format!("{v:.6}"));
            let grad_s = global_grad_norm.map_or_else(|| "nonfinite".into(), |v| format!("{v:.6}"));
            let obs_s = observed.map_or_else(|| "nonfinite".into(), |v| format!("{v:.6}"));
            let comp_s = component.as_deref().unwrap_or("none");
            let docs_s = provenance.as_ref().map_or_else(
                || "none".into(),
                |p| {
                    let preview: Vec<String> = p
                        .preview
                        .iter()
                        .take(8)
                        .map(|d| format!("({}:{}@e{})", d.shard_idx, d.physical_row, d.epoch))
                        .collect();
                    format!("distinct={} [{}]", p.distinct_documents, preview.join(","))
                },
            );
            println!(
                "step_rejected=true attempt={attempt_seq} committed_steps={successful_steps} reason={reason:?} source={source:?} loss={loss_s} grad_norm={grad_s} observed={obs_s} component={comp_s} consecutive={consecutive_rejections} tier={recovery_tier} docs={docs_s}"
            );
        }
        Progress::RejectedBatchRows {
            attempt_seq,
            chunk_index,
            final_chunk,
            rows,
        } => {
            let items: Vec<String> = rows
                .iter()
                .map(|r| {
                    format!(
                        "{}:{}@e{}[{}..{})",
                        r.shard_idx, r.physical_row, r.epoch, r.token_start, r.token_end
                    )
                })
                .collect();
            println!(
                "rejected_batch_rows=true attempt={attempt_seq} chunk={chunk_index} final={final_chunk} count={} rows={}",
                rows.len(),
                items.join(",")
            );
        }
        Progress::ComponentNorms {
            owner_version,
            successful_steps,
            components,
            ..
        } => {
            let step_s = successful_steps.map_or_else(|| "observer".into(), |s| s.to_string());
            let max_rms = components.iter().map(|c| c.rms).fold(0.0f64, f64::max);
            println!(
                "component_norms=true owner_version={owner_version} step={step_s} count={} max_rms={max_rms:.6}",
                components.len()
            );
        }
        Progress::ComponentDrift {
            stage,
            component,
            previous_rms,
            current_rms,
            growth_ratio,
            samples,
            ..
        } => {
            println!(
                "component_drift=true stage={stage} component={component} previous_rms={previous_rms:.6} current_rms={current_rms:.6} growth_ratio={growth_ratio:.4} samples={samples}"
            );
        }
        Progress::RecoveryStarted {
            tier,
            recovery_generation,
            recoveries_used,
            max_recoveries,
            reason,
            ..
        } => {
            println!(
                "recovery_started=true tier={tier} generation={recovery_generation} used={recoveries_used}/{max_recoveries} reason={reason:?}"
            );
        }
        Progress::RecoveryProgress {
            recovery_generation,
            stage,
            source,
            completed_partitions,
            required_partitions,
            discarded_credit,
            ..
        } => {
            let stage_s = stage.map_or_else(|| "all".into(), |s| s.to_string());
            println!(
                "recovery_progress=true generation={recovery_generation} stage={stage_s} source={source:?} coverage={completed_partitions}/{required_partitions} discarded_credit={discarded_credit}"
            );
        }
        Progress::RecoveryCompleted {
            recovery_generation,
            source,
            owner_version,
            optimizer_generation,
            effective_lr,
            ..
        } => {
            println!(
                "recovery_completed=true generation={recovery_generation} source={source:?} owner_version={owner_version} opt_gen={optimizer_generation} effective_lr={effective_lr:.8}"
            );
        }
        Progress::RecoveryFailed {
            recovery_generation,
            recoveries_used,
            cause,
            ..
        } => {
            println!(
                "recovery_failed=true generation={recovery_generation} used={recoveries_used} cause={cause:?}"
            );
        }
        Progress::QuarantineChanged {
            revision,
            local_rows,
            quorum_rows,
            suppressed_rows,
            saturated,
            ..
        } => {
            println!(
                "quarantine_changed=true revision={revision} local_rows={local_rows} quorum_rows={quorum_rows} suppressed={suppressed_rows} saturated={saturated}"
            );
        }
    }
}
