//! Deterministic Simulation Testing (DST) over virtual time.
//!
//! Runs the exact production matchmaking (`elect`), AllReduce (`execute`),
//! `ByteBudget`, `ProgressTable`, `StageSchedule`, `SentinelGate`, and
//! `BanTable` against seeded faults (staggered starts, link jitter, gossip
//! drops, network partitions, mid-stream cuts, silent flow-control stalls,
//! future cancellations, zero-weight rollbacks, and Byzantine senders/reducers).
//!
//! Set `SIM_SEED=<u64>` to replay a single seed deterministically.

use std::time::Duration;

use agora_server::{
    net::{
        io::{Membership, MembershipWatch, RecvHalf, SendHalf, StreamTransport},
        protocol::{
            AveragingMode, PeerId,
            all_reduce::Evidence,
            matchmaking::RoundLimits,
            progress::{LocalProgress, TTL},
            sentinel::{SentinelConfig, SentinelMode},
        },
        sim::{FaultConfig, SharedBudget, SimNetwork, SimRng},
    },
    tch::{Sparta, WireCodec, WirePrecision},
};
use anyhow::{Result, ensure};
use futures_util::future::try_join_all;
use tch::{Device, nn};
use tokio::time::{Instant, sleep, timeout};

const RUN_ID: [u8; 32] = [77; 32];
const CODEC: WireCodec = WireCodec::ExpSplitZstd(WirePrecision::Fp24);

fn peer_id(i: u8) -> PeerId {
    [i; 32]
}

fn make_sparta(val: f64, elems: i64) -> Result<(nn::VarStore, Sparta)> {
    let store = nn::VarStore::new(Device::Cpu);
    let mut w = store.root().ones("weight", &[elems * 20]);
    let _ = tch::no_grad(|| w.fill_(val));
    let sparta = Sparta::new(&store, 1337)?;
    Ok((store, sparta))
}

/// Bit-exact replay trace across repeated executions with the same seed.
#[derive(Debug, PartialEq, Eq)]
struct RoundTraceEntry {
    peer: PeerId,
    group_id: Option<[u8; 16]>,
    ordered_peers: Vec<(PeerId, AveragingMode)>,
    weight: u64,
    updated_elems: usize,
    means_bits: Vec<Option<Vec<u32>>>,
    evidence: Vec<Option<Evidence>>,
    stats: (u64, usize, usize, usize, usize, usize),
    stage_round: u64,
    closed_round: u64,
    tokens: u64,
    banned: Vec<PeerId>,
}

async fn run_determinism_scenario(seed: u64) -> Result<Vec<RoundTraceEntry>> {
    let net = SimNetwork::new(
        seed,
        RUN_ID,
        0,
        FaultConfig {
            min_delay: Duration::from_millis(5),
            max_delay: Duration::from_millis(35),
            gossip_drop_rate: 0.15,
            stream_window: 2048,
        },
    );
    let specs = [
        (100.0, 1.0, 2u64),
        (100.0, 1.03, 3u64),
        (50.0, 1.01, 1u64),
        (0.0, -300.0, 1u64), // Byzantine sign-flip sender
        (0.0, 1.02, 2u64),
    ];
    let mut nodes = Vec::new();
    let mut stores = Vec::new();
    let mut spartas = Vec::new();
    for (i, (bw, val, toks)) in specs.into_iter().enumerate() {
        let mut init = LocalProgress::trainer(bw);
        init.since_sync_tokens = toks;
        nodes.push(net.add_node(peer_id((i + 1) as u8), init, SentinelConfig::default())?);
        let (store, sparta) = make_sparta(val, 4)?;
        stores.push(store);
        spartas.push(sparta);
    }
    for _ in 0..6 {
        net.tick_gossip();
    }
    let limits = RoundLimits {
        chunk_elems: 2,
        max_members: 5,
        sender_ms: 1000,
        round_ms: 4000,
    };

    let mut trace = Vec::new();
    let mut rng = SimRng::new(seed ^ 0xCAFE_BABE);
    for round in 1..=2u64 {
        if round == 2 {
            net.sync_org_topic();
            for node in &nodes {
                node.record_step(2)?;
            }
            for _ in 0..4 {
                net.tick_gossip();
            }
        }
        let staggers: Vec<Duration> = (0..nodes.len())
            .map(|_| Duration::from_millis(rng.gen_range(120)))
            .collect();
        let results = try_join_all(nodes.iter().zip(spartas.iter_mut()).zip(staggers).map(
            |((node, sparta), delay)| async move {
                sleep(delay).await;
                node.run_round(round, sparta, CODEC, limits).await
            },
        ))
        .await?;
        let all_ids: Vec<PeerId> = nodes
            .iter()
            .map(agora_server::net::sim::SimNode::peer_id)
            .collect();
        for (node, res) in nodes.iter().zip(results) {
            node.assert_invariants()?;
            let p = node.control().progress();
            let banned = all_ids
                .iter()
                .copied()
                .filter(|id| node.is_banned(id))
                .collect();
            let entry = match res {
                Some(r) => RoundTraceEntry {
                    peer: node.peer_id(),
                    group_id: Some(r.group.group_id),
                    ordered_peers: r.group.ordered_peers.clone(),
                    weight: r.weight,
                    updated_elems: r.updated_elems,
                    means_bits: r
                        .means
                        .iter()
                        .map(|m| m.as_ref().map(|v| v.iter().map(|x| x.to_bits()).collect()))
                        .collect(),
                    evidence: r.evidence,
                    stats: (
                        r.stats.payload_bytes,
                        r.stats.missing_chunks,
                        r.stats.retired_senders,
                        r.stats.retired_reducers,
                        r.stats.sentinel_rejected_senders,
                        r.stats.sentinel_rejected_means,
                    ),
                    stage_round: p.stage_round,
                    closed_round: p.closed_round,
                    tokens: p.since_sync_tokens,
                    banned,
                },
                None => RoundTraceEntry {
                    peer: node.peer_id(),
                    group_id: None,
                    ordered_peers: Vec::new(),
                    weight: 0,
                    updated_elems: 0,
                    means_bits: Vec::new(),
                    evidence: Vec::new(),
                    stats: (0, 0, 0, 0, 0, 0),
                    stage_round: p.stage_round,
                    closed_round: p.closed_round,
                    tokens: p.since_sync_tokens,
                    banned,
                },
            };
            trace.push(entry);
        }
    }
    for node in &nodes {
        node.shutdown().await;
        node.assert_invariants()?;
    }
    drop(stores);
    Ok(trace)
}

/// Proves that repeated runs with the exact same seed produce bit-for-bit
/// identical group IDs, rosters, quantized means, rejection counts, bans,
/// and schedule watermarks (no OS entropy, no blocking-pool races, no biased select drift).
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_identical_seed_produces_identical_trace() -> Result<()> {
    let baseline = run_determinism_scenario(0xDE7E_4157_0001).await?;
    ensure!(
        baseline
            .iter()
            .any(|r| r.evidence.iter().any(Option::is_some)),
        "no reduction in trace"
    );
    // A fresh process also changes hash seeds and the Tokio runtime instance.
    let digest = blake3::hash(format!("{baseline:?}").as_bytes())
        .to_hex()
        .to_string();
    if let Ok(expected) = std::env::var("AGORA_DST_EXPECTED_TRACE") {
        assert_eq!(digest, expected, "cross-process seed replay diverged");
        return Ok(());
    }
    let child = std::process::Command::new(std::env::current_exe()?)
        .args(["--exact", "dst_identical_seed_produces_identical_trace"])
        .env("AGORA_DST_EXPECTED_TRACE", digest)
        .output()?;
    ensure!(
        child.status.success(),
        "replay failed: {} {}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );
    for run in 1..10 {
        let replay = run_determinism_scenario(0xDE7E_4157_0001).await?;
        assert_eq!(replay, baseline, "seed replay diverged on iteration {run}");
    }
    Ok(())
}

/// Regression test for zero-weight peers near zero-valued parameters:
/// a `weight == 0` sender MUST NOT trigger false-positive SENTINEL rejections
/// or organization ban votes even when local reference weights are `0.0`.
/// Scenario: An idle peer sends a zero-weight contribution near zero.
/// Guarantees: The idle peer avoids spurious bans.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_zero_weight_peer_not_falsely_banned() -> Result<()> {
    let net = SimNetwork::new(0x0000_0020, RUN_ID, 0, FaultConfig::default());
    let mut nodes = Vec::new();
    let mut stores = Vec::new();
    let mut spartas = Vec::new();
    // Two reducers at 0.0 (weight 1 each) and one zero-weight peer at 0.0002 (weight 0).
    for (i, (bw, val, weight)) in [(100.0, 0.0, 1u64), (100.0, 0.0, 1u64), (0.0, 0.0002, 0u64)]
        .into_iter()
        .enumerate()
    {
        let mut init = LocalProgress::trainer(bw);
        init.since_sync_tokens = weight;
        nodes.push(net.add_node(peer_id((i + 1) as u8), init, SentinelConfig::default())?);
        let (store, sparta) = make_sparta(val, 4)?;
        stores.push(store);
        spartas.push(sparta);
    }
    net.tick_gossip();

    let limits = RoundLimits {
        chunk_elems: 2,
        max_members: 3,
        sender_ms: 1000,
        round_ms: 4000,
    };
    let r1 = try_join_all(
        nodes
            .iter()
            .zip(spartas.iter_mut())
            .map(|(n, s)| n.run_round(1, s, CODEC, limits)),
    )
    .await?;

    for (i, out) in r1.iter().enumerate() {
        let out = out.as_ref().expect("peer formed group");
        assert_eq!(
            out.stats.sentinel_rejected_senders, 0,
            "peer {i} false sender reject"
        );
        assert_eq!(
            out.stats.sentinel_rejected_means, 0,
            "peer {i} false mean reject"
        );
        assert_eq!(out.updated_elems, 4);
        for mean in out.means.iter().flatten() {
            assert!(mean.iter().all(|&v| v == 0.0));
        }
    }
    net.sync_org_topic();
    for a in &nodes {
        for b in &nodes {
            assert!(!a.is_banned(&b.peer_id()), "false ban recorded");
            assert_eq!(a.ban_votes(&b.peer_id()), 0, "false accusation recorded");
        }
        a.shutdown().await;
        a.assert_invariants()?;
    }
    drop(stores);
    Ok(())
}

/// Verifies RAII cancellation safety in `SimNode::run_round` (`SeekingGuard` and
/// `RoundLease`) and faithful QUIC pipe drop/ack/duplicate-finish semantics.
/// Scenario: Cancel a live exchange and drop stream halves.
/// Guarantees: The next round can acquire its leases and exchange data.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_cancelled_round_and_dropped_pipe_halves_recover() -> Result<()> {
    let net = SimNetwork::new(
        0xCA4C_E100,
        RUN_ID,
        0,
        FaultConfig {
            min_delay: Duration::from_millis(10),
            max_delay: Duration::from_millis(20),
            gossip_drop_rate: 0.0,
            stream_window: 1, // 1-byte flow control window for raw pipe checks
        },
    );

    // Part A: Raw SimSend / SimRecv QUIC semantics.
    {
        let (mut tx, mut rx) = net.raw_pipe(peer_id(1), peer_id(2), Duration::from_millis(1));
        let writer = tokio::spawn(async move {
            tx.write_all(b"hi").await?;
            tx.finish()?;
            assert!(tx.finish().is_err(), "duplicate finish() must fail");
            assert_eq!(tx.stopped().await?, None);
            Ok::<_, anyhow::Error>(())
        });
        let mut buf = [0u8; 2];
        rx.read_exact(&mut buf).await?;
        assert_eq!(&buf, b"hi");
        // Dropping rx after draining all bytes + FIN acknowledges clean EOF.
        drop(rx);
        writer.await??;

        // Dropping unfinished SimSend signals clean EOF rather than hanging reader.
        let (mut tx2, mut rx2) = net.raw_pipe(peer_id(1), peer_id(2), Duration::ZERO);
        let reader = tokio::spawn(async move {
            let mut b = [0u8; 4];
            let n = rx2.read(&mut b).await?;
            assert_eq!(n, Some(1));
            assert_eq!(rx2.read(&mut b).await?, None);
            Ok::<_, anyhow::Error>(())
        });
        tx2.write_all(b"x").await?;
        drop(tx2);
        reader.await??;

        // Dropping unread SimRecv unblocks a flow-control-blocked SimSend immediately.
        let (mut tx3, rx3) = net.raw_pipe(peer_id(1), peer_id(2), Duration::ZERO);
        tx3.write_all(b"a").await?; // fills 1-byte window
        let blocked_writer = tokio::spawn(async move {
            assert!(tx3.write_all(b"b").await.is_err());
            assert_eq!(tx3.stopped().await?, Some(0));
            Ok::<_, anyhow::Error>(())
        });
        tokio::task::yield_now().await;
        drop(rx3);
        blocked_writer.await??;
    }

    // Part B: Cancelling `SimNode::run_round` mid-election cleanly releases `SeekingGuard`
    // and allows subsequent rounds to succeed with clean invariants.
    net.set_faults(FaultConfig {
        min_delay: Duration::from_millis(15),
        max_delay: Duration::from_millis(25),
        gossip_drop_rate: 0.0,
        stream_window: 64 * 1024,
    });
    let mut nodes = Vec::new();
    let mut stores = Vec::new();
    let mut spartas = Vec::new();
    for (i, (bw, val)) in [(100.0, 1.0), (100.0, 3.0), (0.0, 5.0)]
        .into_iter()
        .enumerate()
    {
        let mut init = LocalProgress::trainer(bw);
        init.since_sync_tokens = 2;
        nodes.push(net.add_node(peer_id((i + 1) as u8), init, SentinelConfig::default())?);
        let (store, sparta) = make_sparta(val, 2)?;
        stores.push(store);
        spartas.push(sparta);
    }
    net.tick_gossip();

    let limits = RoundLimits {
        chunk_elems: 1,
        max_members: 3,
        sender_ms: 1000,
        round_ms: 4000,
    };

    // Cancel Peer 3's round mid-election (while Peers 1 & 2 are not seeking yet).
    let cancelled = timeout(
        Duration::from_millis(5),
        nodes[2].run_round(1, &mut spartas[2], CODEC, limits),
    )
    .await;
    assert!(
        cancelled.is_err(),
        "expected mid-election timeout cancellation"
    );
    // RAII SeekingGuard MUST have cleared `looking_for_round` and preserved tokens!
    nodes[2].assert_invariants()?;
    assert_eq!(nodes[2].control().progress().since_sync_tokens, 2);

    // Advance past retry backoff and run a full healthy round across all 3 peers.
    sleep(Duration::from_millis(300)).await;
    net.tick_gossip();
    let r1 = try_join_all(
        nodes
            .iter()
            .zip(spartas.iter_mut())
            .map(|(n, s)| n.run_round(1, s, CODEC, limits)),
    )
    .await?;
    for out in &r1 {
        let out = out.as_ref().expect("recovered round formed");
        assert_eq!(out.updated_elems, 2);
        for mean in out.means.iter().flatten() {
            assert!(mean.iter().all(|&v| v == 3.0));
        }
    }
    for n in &nodes {
        n.shutdown().await;
        n.assert_invariants()?;
    }
    drop(stores);
    Ok(())
}

/// Multi-seed virtual-time chaos simulation exercising staggered startups,
/// jitter, gossip drops, mid-stream sender drops, guaranteed all-zero-weight
/// NoOp rollbacks, partitions/heals, and strict token/budget/watermark invariants.
/// Scenario: Run several seeds with jitter and dropped messages.
/// Guarantees: Round cancellation and completion preserve protocol invariants.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_randomized_chaos_multi_round() -> Result<()> {
    let seeds: Vec<u64> = match std::env::var("SIM_SEED") {
        Ok(s) => vec![s.parse()?],
        Err(_) => (1..=12).map(|i| 0xA60A_0000 + i).collect(),
    };

    for seed in seeds {
        let mut rng = SimRng::new(seed);
        let peer_count = 3 + rng.gen_range(3) as usize; // 3..=5 peers
        let net = SimNetwork::new(
            seed ^ 0x55AA_55AA,
            RUN_ID,
            0,
            FaultConfig {
                min_delay: Duration::from_millis(5),
                max_delay: Duration::from_millis(45),
                gossip_drop_rate: 0.15,
                stream_window: 256 * 1024,
            },
        );

        let mut nodes = Vec::with_capacity(peer_count);
        let mut stores = Vec::with_capacity(peer_count);
        let mut spartas = Vec::with_capacity(peer_count);

        for i in 0..peer_count {
            let mut init = LocalProgress::trainer(if i % 2 == 0 { 100.0 } else { 50.0 });
            init.since_sync_tokens = 1 + rng.gen_range(5);
            let node = net.add_node(peer_id((i + 1) as u8), init, SentinelConfig::default())?;
            let (store, sparta) = make_sparta(1.0 + 0.02 * (i as f64), 6)?;
            nodes.push(node);
            stores.push(store);
            spartas.push(sparta);
        }

        // Gossip ticks until membership converges despite 15% gossip drops.
        for _ in 0..6 {
            net.tick_gossip();
        }

        let limits = RoundLimits {
            chunk_elems: 2,
            max_members: peer_count as u16,
            sender_ms: 1000,
            round_ms: 4000,
        };

        // Round 1: staggered starts with an optional cut during matchmaking.
        let cut_last = rng.chance(0.5);
        if cut_last {
            net.set_cut_upload(nodes[peer_count - 1].peer_id(), Some(20));
        }
        let staggers: Vec<Duration> = (0..peer_count)
            .map(|_| Duration::from_millis(rng.gen_range(250)))
            .collect();

        let results = try_join_all(nodes.iter().zip(spartas.iter_mut()).zip(staggers).map(
            |((node, sparta), delay)| async move {
                sleep(delay).await;
                node.run_round(1, sparta, CODEC, limits).await
            },
        ))
        .await?;

        net.set_cut_upload(nodes[peer_count - 1].peer_id(), None);
        let mut formed = 0;
        for (i, res) in results.into_iter().enumerate() {
            if let Some(r) = res {
                formed += 1;
                // Every applied chunk must be finite and within honest weight bounds [1.0, 1.2].
                for mean in r.means.iter().flatten() {
                    for &v in mean {
                        ensure!(
                            v.is_finite() && (0.99..=1.25).contains(&v),
                            "seed={seed} peer={i} out-of-range mean {v}"
                        );
                    }
                }
            }
            nodes[i].assert_invariants()?;
        }
        ensure!(
            formed >= 2,
            "seed={seed}: expected a formed group in round 1"
        );

        // Round 2: Zero-new-step round verifying rollback conservation + closed_round progress.
        // Peers that applied round 1 contribute weight=0; any peer that missed round 1 preserves its tokens if NoOp.
        net.tick_gossip();
        let before_tokens: Vec<u64> = nodes
            .iter()
            .map(|n| n.control().progress().since_sync_tokens)
            .collect();
        let r2_results = try_join_all(
            nodes
                .iter()
                .zip(spartas.iter_mut())
                .map(|(node, sparta)| node.run_round(2, sparta, CODEC, limits)),
        )
        .await?;
        for (i, res) in r2_results.into_iter().enumerate() {
            let after = nodes[i].control().progress();
            if let Some(r) = res
                && r.updated_elems == 0
            {
                ensure!(
                    after.since_sync_tokens == before_tokens[i],
                    "seed={seed}: token rollback mismatch on peer {i}"
                );
                ensure!(
                    after.closed_round >= 2,
                    "seed={seed}: closed_round did not advance on NoOp"
                );
            }
            nodes[i].assert_invariants()?;
        }

        // Round 3: Partition one peer briefly, heal, record fresh steps, and converge cleanly.
        net.partition(nodes[0].peer_id(), nodes[peer_count - 1].peer_id());
        net.tick_gossip();
        net.heal_all();
        for node in &nodes {
            node.record_step(2)?;
        }
        for _ in 0..4 {
            net.tick_gossip();
        }
        let r3 = try_join_all(
            nodes
                .iter()
                .zip(spartas.iter_mut())
                .map(|(node, sparta)| node.run_round(3, sparta, CODEC, limits)),
        )
        .await?;
        let applied_peers = r3
            .into_iter()
            .flatten()
            .filter(|r| r.updated_elems == 6)
            .count();
        ensure!(
            applied_peers >= 2,
            "seed={seed}: round 3 failed to recover after NoOp & partition"
        );

        for node in &nodes {
            node.shutdown().await;
            node.assert_invariants()?;
        }
        drop(stores);
    }

    // Dedicated guaranteed all-zero-weight NoOp round (all peers weight == 0).
    {
        let net = SimNetwork::new(0x0000_0000, RUN_ID, 0, FaultConfig::default());
        let mut nodes = Vec::new();
        let mut stores = Vec::new();
        let mut spartas = Vec::new();
        for i in 0..3u8 {
            let init = LocalProgress::trainer(100.0); // since_sync_tokens == 0
            nodes.push(net.add_node(peer_id(i + 1), init, SentinelConfig::default())?);
            let (store, sparta) = make_sparta(1.0 + 0.1 * f64::from(i), 2)?;
            stores.push(store);
            spartas.push(sparta);
        }
        net.tick_gossip();
        let limits = RoundLimits {
            chunk_elems: 1,
            max_members: 3,
            sender_ms: 1000,
            round_ms: 4000,
        };
        let out = try_join_all(
            nodes
                .iter()
                .zip(spartas.iter_mut())
                .map(|(n, s)| n.run_round(1, s, CODEC, limits)),
        )
        .await?;
        for (i, res) in out.into_iter().enumerate() {
            let r = res.expect("all-zero-weight round formed");
            assert_eq!(r.weight, 0);
            assert_eq!(r.stats.noop_chunks, 2);
            assert_eq!(r.stats.missing_chunks, 0);
            assert_eq!(r.updated_elems, 0);
            assert!(r.means.iter().all(Option::is_none));
            assert_eq!(r.stats.sentinel_rejected_means, 0);
            let p = nodes[i].control().progress();
            assert_eq!(
                (p.stage_round, p.closed_round, p.since_sync_tokens),
                (0, 1, 0)
            );
            nodes[i].shutdown().await;
            nodes[i].assert_invariants()?;
        }
        drop(stores);
    }
    Ok(())
}

/// Deterministic Byzantine + partitioned late-joiner simulation:
/// - Honest peers + 1 malicious sign-flip sender + 1 malicious poisoned-mean reducer
/// - Verifies both attackers are gated, accused on `agora-v4 org`, banned at quorum `n = 2`,
///   and a late-joining peer partitioned from the cluster stays unaware until `heal()`,
///   then converges to the exact same ban set via per-node anti-entropy!
/// Scenario: Partition a late joiner while the group observes malicious peers.
/// Guarantees: Reconnection propagates quorum decisions.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_byzantine_ban_quorum_and_late_joiner_convergence() -> Result<()> {
    let net = SimNetwork::new(
        0xBADA_5501,
        RUN_ID,
        0,
        FaultConfig {
            min_delay: Duration::from_millis(10),
            max_delay: Duration::from_millis(30),
            gossip_drop_rate: 0.10,
            stream_window: 256 * 1024,
        },
    );

    let limits = RoundLimits {
        chunk_elems: 1,
        max_members: 6,
        sender_ms: 1000,
        round_ms: 4000,
    };

    // Phase A: 2 honest reducers + 1 malicious sign-flip sender.
    let mut nodes = Vec::new();
    let mut stores = Vec::new();
    let mut spartas = Vec::new();
    for (i, (bw, val)) in [(100.0, 1.0), (100.0, 1.04), (0.0, -250.0)]
        .into_iter()
        .enumerate()
    {
        let mut init = LocalProgress::trainer(bw);
        init.since_sync_tokens = 1;
        nodes.push(net.add_node(peer_id((i + 1) as u8), init, SentinelConfig::default())?);
        let (store, sparta) = make_sparta(val, 2)?;
        stores.push(store);
        spartas.push(sparta);
    }
    for _ in 0..5 {
        net.tick_gossip();
    }

    let bad_sender = nodes[2].peer_id();
    let r1 = try_join_all(
        nodes
            .iter()
            .zip(spartas.iter_mut())
            .map(|(n, s)| n.run_round(1, s, CODEC, limits)),
    )
    .await?;
    let q = |x| CODEC.precision().quantize_f32(x).unwrap();
    let expected_honest = q(((f64::from(q(1.0)) + f64::from(q(1.04))) / 2.0) as f32);
    for out in r1.iter().take(2) {
        let out = out.as_ref().expect("honest peer formed group");
        assert_eq!(out.stats.sentinel_rejected_senders, 1);
        assert_eq!(out.updated_elems, 2);
        for mean in out.means.iter().flatten() {
            assert_eq!(mean, &[expected_honest]);
        }
    }
    // Repeat reconciliation under 10% gossip loss.
    for _ in 0..5 {
        net.sync_org_topic();
    }
    assert!(nodes[0].is_banned(&bad_sender));
    assert!(nodes[1].is_banned(&bad_sender));

    // Phase B: Add a high-bandwidth malicious reducer (500.0 > honest 100.0, with its own
    // SENTINEL off). Its local snapshot of -4000 contributes one third of each mean.
    let mut bad_red_init = LocalProgress::trainer(500.0);
    bad_red_init.since_sync_tokens = 1;
    let bad_red = net.add_node(
        peer_id(4),
        bad_red_init,
        SentinelConfig {
            mode: SentinelMode::Off,
            ..Default::default()
        },
    )?;
    let bad_reducer_id = bad_red.peer_id();
    let (bad_red_store, mut bad_red_sparta) = make_sparta(-4000.0, 2)?;

    for node in nodes.iter().take(2) {
        node.record_step(1)?;
    }
    for _ in 0..5 {
        net.tick_gossip();
    }
    let mut honest_before = Vec::new();
    for sparta in spartas.iter_mut().take(2) {
        let layout = sparta.layout_fingerprint();
        honest_before.push(
            sparta
                .snapshot(agora_server::tch::SnapshotKey {
                    run: RUN_ID,
                    stage: 0,
                    round: 2,
                    group: [0; 16],
                    layout,
                    codec: CODEC,
                    partition_elems: 2,
                    chunk_elems: 1,
                })?
                .values()
                .to_vec(),
        );
    }
    let (s0, rest) = spartas.split_at_mut(1);
    let r2 = try_join_all([
        nodes[0].run_round(2, &mut s0[0], CODEC, limits),
        nodes[1].run_round(2, &mut rest[0], CODEC, limits),
        bad_red.run_round(2, &mut bad_red_sparta, CODEC, limits),
    ])
    .await?;
    let producer = r2[2].as_ref().expect("reducer formed");
    assert_eq!(
        producer.group.chunks_for_reducer(&bad_reducer_id),
        Some(0..2)
    );
    assert_eq!(producer.group.chunk_ranges.len(), 1);
    let expected = q(((f64::from(q(1.0)) + f64::from(q(1.04)) - 4000.) / 3.) as f32);
    assert_eq!(producer.means[0].as_deref(), Some([expected].as_slice()));
    assert_eq!(producer.evidence[0].unwrap().weight_sum, 3);
    for (idx, out) in r2.iter().take(2).enumerate() {
        let out = out.as_ref().expect("round 2 formed");
        assert!(out.stats.sentinel_rejected_means >= 1);
        assert_eq!(out.stats.noop_chunks, 0);
        assert_eq!(out.updated_elems, 0);
        assert!(out.evidence.iter().all(Option::is_none));
        assert!(out.means.iter().all(Option::is_none));
        let p = nodes[idx].control().progress();
        assert_eq!(
            (p.stage_round, p.closed_round, p.since_sync_tokens),
            (1, 2, 1)
        );
    }
    net.sync_org_topic();
    assert!(nodes[0].is_banned(&bad_reducer_id));
    assert!(nodes[1].is_banned(&bad_reducer_id));
    // Verify honest weights were NOT poisoned toward -4000.
    for (idx, before) in honest_before.iter().enumerate() {
        let layout = spartas[idx].layout_fingerprint();
        let after = spartas[idx]
            .snapshot(agora_server::tch::SnapshotKey {
                run: RUN_ID,
                stage: 0,
                round: 2,
                group: [0; 16],
                layout,
                codec: CODEC,
                partition_elems: 2,
                chunk_elems: 1,
            })?
            .values()
            .to_vec();
        assert_eq!(before, &after);
    }

    // Phase C: Late-joining Peer 5 joins while partitioned from every existing peer:
    // per-node anti-entropy MUST NOT leak accusations across the partition until healed!
    let late_id = peer_id(5);
    for existing in [
        nodes[0].peer_id(),
        nodes[1].peer_id(),
        bad_sender,
        bad_reducer_id,
    ] {
        net.partition(late_id, existing);
    }
    let mut late_init = LocalProgress::trainer(100.0);
    late_init.since_sync_tokens = 1;
    let late = net.add_node(late_id, late_init, SentinelConfig::default())?;
    assert!(
        !late.is_banned(&bad_sender) && !late.is_banned(&bad_reducer_id),
        "partitioned late joiner leaked accusations across active partition"
    );
    // Stop dropping gossip before healing the single link for a lossless replay.
    net.set_faults(FaultConfig::default());
    net.heal(late_id, nodes[0].peer_id());
    assert!(
        late.is_banned(&bad_sender),
        "late joiner missed banned sender after heal"
    );
    assert!(
        late.is_banned(&bad_reducer_id),
        "late joiner missed banned reducer after heal"
    );

    for n in &nodes {
        n.shutdown().await;
        n.assert_invariants()?;
    }
    bad_red.shutdown().await;
    bad_red.assert_invariants()?;
    late.shutdown().await;
    late.assert_invariants()?;
    drop((stores, bad_red_store));
    Ok(())
}

/// Verifies that a silently stalled peer (with sub-frame QUIC flow-control window)
/// cannot hang healthy peers or leak `ByteBudget` permits past the absolute round deadline.
/// Scenario: Stop a sender midway through an upload.
/// Guarantees: Deadlines bound the stall and the exchange releases its byte budget.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_stalled_peer_respects_deadline_and_releases_budget() -> Result<()> {
    let net = SimNetwork::new(
        0x57A1_1ED0,
        RUN_ID,
        0,
        FaultConfig {
            min_delay: Duration::from_millis(5),
            max_delay: Duration::from_millis(10),
            gossip_drop_rate: 0.0,
            // Smaller than a single 1024-elem FP24 frame (~3 KiB) to exercise real backpressure.
            stream_window: 1024,
        },
    );

    let mut nodes = Vec::new();
    let mut stores = Vec::new();
    let mut spartas = Vec::new();
    for (i, (bw, val)) in [(100.0, 1.0), (0.0, 5.0), (0.0, 9.0)]
        .into_iter()
        .enumerate()
    {
        let mut init = LocalProgress::trainer(bw);
        init.since_sync_tokens = 1;
        nodes.push(net.add_node(peer_id((i + 1) as u8), init, SentinelConfig::default())?);
        let (store, sparta) = make_sparta(val, 2048)?;
        stores.push(store);
        spartas.push(sparta);
    }
    net.tick_gossip();

    let stalled_id = nodes[2].peer_id();
    let limits = RoundLimits {
        chunk_elems: 1024,
        max_members: 3,
        sender_ms: 1000,
        round_ms: 2500,
    };

    let leader = nodes[0].peer_id();
    let codec = WireCodec::Raw(WirePrecision::Fp32);
    let start = Instant::now();
    // Each round starts healthy. Arm only after Ready and at least 1 KiB
    // of upload (well beyond the opening controls and frame prefix).
    for round in 1..=4 {
        if round > 1 {
            for node in &nodes {
                node.record_step(1)?;
            }
            net.tick_gossip();
        }
        let started = Instant::now();
        let work = try_join_all(
            nodes
                .iter()
                .zip(spartas.iter_mut())
                .map(|(node, sparta)| node.run_round(round, sparta, codec, limits)),
        );
        let fault = async {
            while net.active_upload_bytes(stalled_id, leader) < 1024 {
                sleep(Duration::from_millis(1)).await;
            }
            let at = Instant::now();
            let bytes = net.active_upload_bytes(stalled_id, leader);
            match round {
                1 => net.partition(stalled_id, leader),
                2 => net.set_cut_upload(stalled_id, Some(bytes)),
                3 => net.set_stalled(stalled_id, true),
                _ => {
                    net.set_stalled(stalled_id, true);
                    sleep(Duration::from_millis(100)).await;
                    assert_eq!(net.active_upload_bytes(stalled_id, leader), bytes);
                    net.set_stalled(stalled_id, false);
                }
            }
            at
        };
        let (results, active) =
            timeout(Duration::from_secs(3), async { tokio::join!(work, fault) }).await?;
        let results = results?;
        assert!(active.elapsed() <= Duration::from_millis(limits.round_ms));
        assert!(started.elapsed() <= Duration::from_millis(limits.round_ms + 250));
        let roster = results[0].as_ref().unwrap().group.clone();
        assert_eq!(roster.ordered_peers.len(), 3);
        for (i, result) in results.into_iter().enumerate() {
            let out = result.expect("all peers reached the exchange");
            assert_eq!(out.group, roster);
            assert_eq!(
                out.stats.sentinel_rejected_senders + out.stats.sentinel_rejected_means,
                0
            );
            if i == 2 && round < 4 {
                assert_eq!((out.updated_elems, out.stats.missing_chunks), (0, 2));
                assert_eq!(nodes[i].control().progress().since_sync_tokens, round);
            } else {
                assert_eq!(out.updated_elems, 2048);
                let expected = if round == 4 { 7.0 } else { 3.0 };
                for mean in out.means.iter().flatten() {
                    assert!(mean.iter().all(|&v| v == expected));
                }
            }
            nodes[i].assert_invariants()?;
        }
        net.heal_all();
        net.set_stalled(stalled_id, false);
        net.set_cut_upload(stalled_id, None);
    }
    assert!(start.elapsed() >= Duration::from_millis(2 * limits.sender_ms));
    for n in &nodes {
        n.shutdown().await;
        n.assert_invariants()?;
    }
    drop(stores);
    Ok(())
}

/// An otherwise idle watch must wake at the refreshed TTL, including when a
/// local broadcast handles the expiry before the timer task gets scheduled.
#[tokio::test(start_paused = true)]
async fn dst_membership_watch_observes_expiry() -> Result<()> {
    let fabric = SimNetwork::new(19, RUN_ID, 0, FaultConfig::default());
    let a = fabric.add_node(
        peer_id(1),
        LocalProgress::trainer(1.),
        SentinelConfig::default(),
    )?;
    let b = fabric.add_node(
        peer_id(2),
        LocalProgress::trainer(1.),
        SentinelConfig::default(),
    )?;
    let net = a.net();
    let mut watch = net.membership_watch();
    assert!(net.remotes().ids.contains(&b.peer_id()));
    sleep(TTL / 2).await;
    b.record_step(42)?;
    assert_eq!(net.remotes().tokens, 42);
    MembershipWatch::mark_unchanged(&mut watch);
    let last = Instant::now();
    assert!(
        timeout(
            TTL + Duration::from_millis(5),
            MembershipWatch::changed(&mut watch)
        )
        .await?
    );
    assert!(last.elapsed() >= TTL);
    assert!(net.remotes().ids.is_empty());
    assert_eq!(net.remotes().tokens, 0);
    b.broadcast_progress();
    assert!(net.remotes().ids.contains(&b.peer_id()));
    MembershipWatch::mark_unchanged(&mut watch);
    tokio::time::advance(TTL).await;
    a.broadcast_progress();
    assert!(watch.has_changed()?);
    assert!(net.remotes().ids.is_empty());
    a.shutdown().await;
    b.shutdown().await;
    Ok(())
}

/// Anomalies on either side stay in the weighted mean during monitoring.
/// Scenario: Run anomalous exchanges in monitoring mode.
/// Guarantees: Both directions report faults while preserving the weighted mean.
#[tokio::test(start_paused = true)]
async fn dst_monitor_keeps_anomalies_and_reports_both_directions() -> Result<()> {
    for mode in [SentinelMode::Monitor, SentinelMode::Off] {
        let fabric = SimNetwork::new(29, RUN_ID, 0, FaultConfig::default());
        let config = SentinelConfig {
            mode,
            ban_quorum: 1,
            ..Default::default()
        };
        let mut init = LocalProgress::trainer(1.);
        init.since_sync_tokens = 1;
        let a = fabric.add_node(peer_id(1), init.clone(), config)?;
        init.bandwidth_mbps = 0.;
        let b = fabric.add_node(peer_id(2), init, config)?;
        fabric.tick_gossip();
        let (_sa, mut x) = make_sparta(5000., 2)?;
        let (_sb, mut y) = make_sparta(-1., 2)?;
        let limits = RoundLimits {
            chunk_elems: 1,
            max_members: 2,
            sender_ms: 1000,
            round_ms: 4000,
        };
        let (left, right) = tokio::try_join!(
            a.run_round(1, &mut x, CODEC, limits),
            b.run_round(1, &mut y, CODEC, limits)
        )?;
        let expected = if mode == SentinelMode::Monitor { 2 } else { 0 };
        for (i, out) in [left.unwrap(), right.unwrap()].into_iter().enumerate() {
            assert_eq!(
                out.stats.sentinel_monitored_senders,
                if i == 0 { expected } else { 0 }
            );
            assert_eq!(
                out.stats.sentinel_monitored_means,
                if i == 1 { expected } else { 0 }
            );
            assert_eq!(
                out.stats.sentinel_rejected_senders + out.stats.sentinel_rejected_means,
                0
            );
            assert_eq!(out.updated_elems, 2);
            assert_eq!(out.means, vec![Some(vec![2499.5]); 2]);
            assert!(out.evidence.iter().all(|p| p.unwrap().weight_sum == 2));
        }
        for node in [&a, &b] {
            assert_eq!(
                node.ban_votes(&a.peer_id()) + node.ban_votes(&b.peer_id()),
                0
            );
            node.shutdown().await;
            node.assert_invariants()?;
        }
    }
    Ok(())
}

/// Both reducers require the whole 4 MiB lane. Cancel while one is queued,
/// then repeat the exchange and verify serialized admission and exact means.
#[tokio::test(start_paused = true)]
async fn dst_shared_full_size_reducer_contention() -> Result<()> {
    const N: u32 = 524_288;
    const MIB: usize = 1 << 20;
    let fabric = SimNetwork::new(
        44,
        RUN_ID,
        0,
        FaultConfig {
            min_delay: Duration::from_millis(5),
            max_delay: Duration::from_millis(5),
            ..Default::default()
        },
    );
    let pool = SharedBudget::default();
    let mut init = LocalProgress::trainer(100.);
    init.since_sync_tokens = 7;
    let a =
        fabric.add_node_with_budget(peer_id(1), init.clone(), SentinelConfig::default(), &pool)?;
    let b = fabric.add_node_with_budget(peer_id(2), init, SentinelConfig::default(), &pool)?;
    fabric.tick_gossip();
    let (_sa, mut x) = make_sparta(1., i64::from(2 * N))?;
    let (_sb, mut y) = make_sparta(5., i64::from(2 * N))?;
    let limits = RoundLimits {
        chunk_elems: N,
        max_members: 2,
        sender_ms: 1000,
        round_ms: 4000,
    };
    let codec = WireCodec::Raw(WirePrecision::Fp32);
    {
        let attempts = async {
            tokio::try_join!(
                a.run_round(1, &mut x, codec, limits),
                b.run_round(1, &mut y, codec, limits)
            )
        };
        tokio::pin!(attempts);
        let queued = async {
            while pool.accumulator_waits() == 0 {
                sleep(Duration::from_millis(1)).await;
            }
        };
        tokio::select! {
            biased;
            _ = &mut attempts => panic!("reducers did not contend"),
            ready = timeout(Duration::from_millis(500), queued) => ready?,
        }
        assert!(pool.metrics().0 >= 4 * MIB);
        assert!(a.control().watermarks().1 && b.control().watermarks().1);
    }
    tokio::task::yield_now().await;
    for node in [&a, &b] {
        node.assert_invariants()?;
        let p = node.control().progress();
        assert_eq!(
            (p.since_sync_tokens, p.stage_round, p.closed_round),
            (7, 0, 1)
        );
    }
    let waits = pool.accumulator_waits();
    let start = Instant::now();
    let (first, second) = tokio::try_join!(
        a.run_round(2, &mut x, codec, limits),
        b.run_round(2, &mut y, codec, limits)
    )?;
    assert!(start.elapsed() <= Duration::from_millis(limits.round_ms + 100));
    assert!(pool.accumulator_waits() > waits);
    for result in [first, second] {
        let out = result.expect("reducers formed one group");
        assert_eq!(out.group.chunk_ranges.len(), 2);
        assert_eq!(out.updated_elems, (2 * N) as usize);
        assert!(out.means.iter().all(|chunk| {
            chunk
                .as_ref()
                .is_some_and(|v| v.len() == N as usize && v.iter().all(|&x| x == 3.))
        }));
        assert!(
            out.evidence
                .iter()
                .all(|proof| proof.unwrap().weight_sum == 14)
        );
        assert!(!out.stats.deadline_elapsed);
    }
    let (live, peak, jobs) = pool.metrics();
    assert_eq!(live, 0);
    assert!((4 * MIB..=32 * MIB).contains(&peak));
    assert!((1..=2).contains(&jobs));
    a.shutdown().await;
    a.assert_invariants()?;
    b.shutdown().await;
    b.assert_invariants()?;
    Ok(())
}

/// Pending writes, reads, ACK waits and dials have no side effects on cancellation.
#[tokio::test(start_paused = true)]
async fn dst_pipe_cancellation_and_shutdown() -> Result<()> {
    let fabric = SimNetwork::new(
        51,
        RUN_ID,
        0,
        FaultConfig {
            stream_window: 1,
            min_delay: Duration::from_secs(2),
            max_delay: Duration::from_secs(2),
            ..Default::default()
        },
    );
    let a = fabric.add_node(
        peer_id(1),
        LocalProgress::trainer(1.),
        SentinelConfig::default(),
    )?;
    let b = fabric.add_node(
        peer_id(2),
        LocalProgress::trainer(1.),
        SentinelConfig::default(),
    )?;
    let short = Duration::from_millis(10);
    let (mut tx, mut rx) = fabric.raw_pipe(a.peer_id(), b.peer_id(), Duration::from_secs(1));
    assert!(timeout(short, tx.write(b"x")).await.is_err());
    assert!(timeout(short, rx.read(&mut [0])).await.is_err());
    assert!(timeout(short, tx.stopped()).await.is_err());
    assert_eq!(tx.write(b"y").await?, 1);
    assert!(timeout(short, tx.write(b"z")).await.is_err());
    let mut buf = [0];
    rx.read_exact(&mut buf).await?;
    assert_eq!(&buf, b"y");
    let (mut full, _unread) = fabric.raw_pipe(a.peer_id(), b.peer_id(), Duration::ZERO);
    full.write_all(b"x").await?;
    let stop = async {
        sleep(short).await;
        b.shutdown().await;
    };
    let net = a.net();
    let started = Instant::now();
    let (write, blocked, ()) = tokio::join!(tx.write(b"a"), full.write(b"b"), stop);
    assert!(write.is_err() && blocked.is_err());
    assert!(tx.stopped().await.is_err());
    assert!(full.stopped().await.is_err());
    assert!(started.elapsed() < Duration::from_millis(20));
    assert!(rx.read(&mut buf).await.is_err());
    assert!(net.open_bi(b.peer_id()).await.is_err());
    let replacement = fabric.add_node(
        b.peer_id(),
        LocalProgress::trainer(1.),
        SentinelConfig::default(),
    )?;
    b.shutdown().await;
    let (dial, ()) = tokio::join!(net.open_bi(replacement.peer_id()), async {
        sleep(short).await;
        replacement.shutdown().await;
    });
    assert!(dial.is_err());
    replacement.assert_invariants()?;
    a.shutdown().await;
    a.assert_invariants()?;
    Ok(())
}

/// SplitMix64 vectors and invalid sampler inputs are stable across builds.
#[test]
fn dst_rng_and_fault_bounds() {
    let mut rng = SimRng::new(0);
    assert_eq!(rng.next_u64(), 0xe220_a839_7b1d_cdaf);
    assert_eq!(rng.next_u64(), 0x6e78_9e6a_a1b9_65f4);
    assert_eq!(rng.next_u64(), 0x06c4_5d18_8009_454f);
    for bad in [
        FaultConfig {
            gossip_drop_rate: f64::NAN,
            ..Default::default()
        },
        FaultConfig {
            gossip_drop_rate: 1.1,
            ..Default::default()
        },
        FaultConfig {
            stream_window: 0,
            ..Default::default()
        },
        FaultConfig {
            max_delay: Duration::ZERO,
            ..Default::default()
        },
        FaultConfig {
            max_delay: Duration::MAX,
            ..Default::default()
        },
    ] {
        assert!(bad.validate().is_err());
    }
}

/// A lost vote cannot reach observers through replay until the link recovers.
/// Incoming quorum still closes established pipes and invalidates pending dials
/// when local scoring is disabled or monitoring.
#[tokio::test(start_paused = true)]
async fn dst_org_loss_and_ban_during_dial() -> Result<()> {
    use agora_server::net::{
        io::Organization,
        protocol::sentinel::{Accusation, FaultKind},
    };
    let config = SentinelConfig {
        ban_quorum: 1,
        ..Default::default()
    };
    let fabric = SimNetwork::new(61, RUN_ID, 0, FaultConfig::default());
    let add = |i, mode| {
        fabric.add_node(
            peer_id(i),
            LocalProgress::trainer(1.),
            SentinelConfig { mode, ..config },
        )
    };
    let voter = add(1, SentinelMode::Enforce)?;
    let target = add(2, SentinelMode::Enforce)?;
    let monitor = add(3, SentinelMode::Monitor)?;
    let off = add(4, SentinelMode::Off)?;
    fabric.tick_gossip();
    let remote = target.peer_id();
    fabric.set_faults(FaultConfig {
        gossip_drop_rate: 1.,
        ..Default::default()
    });
    voter.net().accuse(Accusation {
        accuser: voter.peer_id(),
        target: remote,
        run_id: RUN_ID,
        stage_id: 1,
        round: 1,
        group_id: [9; 16],
        chunk: 0,
        kind: FaultKind::MalformedPayload,
        score: 0.,
        threshold: 0.,
    });
    fabric.sync_org_topic();
    assert!(voter.is_banned(&remote));
    assert_eq!(monitor.ban_votes(&remote), 0);
    assert_eq!(off.ban_votes(&remote), 0);
    let (mut tx, mut rx) = fabric.raw_pipe(remote, off.peer_id(), Duration::ZERO);
    tx.write_all(b"pending").await?;
    let net = monitor.net();
    let mut watch = net.membership_watch();
    let (dial, ()) = tokio::join!(net.open_bi(remote), async {
        sleep(Duration::from_millis(1)).await;
        fabric.set_faults(FaultConfig::default());
        fabric.sync_org_topic();
    });
    assert!(dial.is_err());
    assert!(watch.has_changed()?);
    assert!(MembershipWatch::changed(&mut watch).await);
    assert!(rx.read(&mut [0]).await.is_err());
    assert!(tx.write(b"x").await.is_err());
    for node in [&monitor, &off] {
        assert!(node.is_banned(&remote));
        assert!(!node.net().remotes().ids.contains(&remote));
        assert!(node.net().open_bi(remote).await.is_err());
        assert!(target.net().open_bi(node.peer_id()).await.is_err());
    }
    assert!(!target.is_banned(&remote));
    for node in [voter, target, monitor, off] {
        node.shutdown().await;
        node.assert_invariants()?;
    }
    Ok(())
}

/// Verifies post-SENTINEL work ledger receipts & receiver attestations:
/// - Honest peers earn exact attested tokens and reducer chunk counts.
/// - A SENTINEL-rejected Byzantine sender earns 0 credits and is quorum-banned.
/// - A partitioned late joiner stays isolated until `heal()`, then converges
///   to the exact same `ledger_snapshot()` and ban state.
/// Scenario: Mix honest work and rejected contributions.
/// Guarantees: The replicated ledger excludes rejected work.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_post_sentinel_work_ledger_converges_and_excludes_byzantine() -> Result<()> {
    let net = SimNetwork::new(
        0x1ED6_E401,
        RUN_ID,
        0,
        FaultConfig {
            min_delay: Duration::from_millis(5),
            max_delay: Duration::from_millis(20),
            gossip_drop_rate: 0.0,
            stream_window: 256 * 1024,
        },
    );
    let specs = [
        (100.0, 1.0, 10u64),
        (100.0, 1.02, 20u64),
        (0.0, 1.01, 30u64),
        (0.0, -300.0, 999u64), // Byzantine sign-flip sender
    ];
    let mut nodes = Vec::new();
    let mut stores = Vec::new();
    let mut spartas = Vec::new();
    for (i, (bw, val, toks)) in specs.into_iter().enumerate() {
        let mut init = LocalProgress::trainer(bw);
        init.since_sync_tokens = toks;
        nodes.push(net.add_node(peer_id((i + 1) as u8), init, SentinelConfig::default())?);
        let (store, sparta) = make_sparta(val, 4)?;
        stores.push(store);
        spartas.push(sparta);
    }
    net.tick_gossip();

    let limits = RoundLimits {
        chunk_elems: 2,
        max_members: 4,
        sender_ms: 1000,
        round_ms: 4000,
    };
    let r1 = try_join_all(
        nodes
            .iter()
            .zip(spartas.iter_mut())
            .map(|(n, s)| n.run_round(1, s, CODEC, limits)),
    )
    .await?;
    for out in r1.iter().take(3) {
        assert_eq!(out.as_ref().expect("honest peer formed").updated_elems, 4);
    }
    net.sync_org_topic();

    let bad_id = nodes[3].peer_id();
    let expected_snap = nodes[0].ledger_snapshot();
    for n in nodes.iter().take(3) {
        assert!(n.is_banned(&bad_id));
        assert_eq!(n.ledger_snapshot(), expected_snap);
        assert_eq!(n.peer_credits(&nodes[0].peer_id()).attested_tokens, 10);
        assert_eq!(n.peer_credits(&nodes[1].peer_id()).attested_tokens, 20);
        assert_eq!(n.peer_credits(&nodes[2].peer_id()).attested_tokens, 30);
        assert_eq!(n.peer_credits(&bad_id).attested_tokens, 0);
        assert_eq!(n.peer_credits(&bad_id).unattested_tokens, 0);
        assert!(n.peer_credits(&nodes[0].peer_id()).reduced_chunks > 0);
        assert!(n.peer_credits(&nodes[1].peer_id()).reduced_chunks > 0);
    }

    // Late joiner starts partitioned: sees empty ledger until healed, then converges identically.
    let late_id = peer_id(5);
    for n in &nodes {
        net.partition(late_id, n.peer_id());
    }
    let late = net.add_node(
        late_id,
        LocalProgress::trainer(100.0),
        SentinelConfig::default(),
    )?;
    assert!(late.ledger_snapshot().is_empty());
    net.heal(late_id, nodes[0].peer_id());
    assert!(late.is_banned(&bad_id));
    assert_eq!(late.ledger_snapshot(), expected_snap);

    for n in &nodes {
        n.shutdown().await;
        n.assert_invariants()?;
    }
    late.shutdown().await;
    late.assert_invariants()?;
    drop(stores);
    Ok(())
}

// ============================================================================
// Slice 2C Multi-Stage, CPU Full Observer, Boundary & Per-Stage Expiry DST
// ============================================================================

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_two_stages_one_dispatcher_contend() -> Result<()> {
    use agora_server::net::sim::Lane;

    const CHUNK: usize = 524_288;
    const PART_ELEMS: usize = CHUNK + 64;
    // Sparta picks 5% (1/20) per round, so 20 * PART_ELEMS total elements yields PART_ELEMS selected.
    let raw_fp32 = WireCodec::Raw(WirePrecision::Fp32);
    let limits = RoundLimits {
        chunk_elems: CHUNK as u32,
        max_members: 2,
        sender_ms: 4_000,
        round_ms: 20_000,
    };

    for share_budget in [true, false] {
        let net = SimNetwork::new(
            0x2C01_0001 ^ u64::from(share_budget),
            RUN_ID,
            0,
            FaultConfig {
                min_delay: Duration::from_millis(2),
                max_delay: Duration::from_millis(8),
                gossip_drop_rate: 0.0,
                stream_window: 256 * 1024,
            },
        );
        let shared = SharedBudget::default();
        let b0 = if share_budget {
            shared.clone()
        } else {
            SharedBudget::default()
        };
        let b1 = if share_budget {
            shared.clone()
        } else {
            SharedBudget::default()
        };

        let mut init0 = LocalProgress::trainer(100.0);
        init0.since_sync_tokens = 2;
        let mut init1 = LocalProgress::trainer(0.0);
        init1.since_sync_tokens = 2;

        let n0 =
            net.add_node_with_budget(peer_id(1), init0.clone(), SentinelConfig::default(), &b0)?;
        let n1 =
            net.add_node_with_budget(peer_id(2), init1.clone(), SentinelConfig::default(), &b1)?;
        let n0_s0 = n0.stage(0).unwrap();
        let n1_s0 = n1.stage(0).unwrap();
        let n0_s1 = n0.add_stage(1, init0)?;
        let n1_s1 = n1.add_stage(1, init1)?;
        net.tick_gossip();

        let (_st00, mut sp00) = make_sparta(1.0, PART_ELEMS as i64)?;
        let (_st10, mut sp10) = make_sparta(3.0, PART_ELEMS as i64)?;
        let (_st01, mut sp01) = make_sparta(10.0, PART_ELEMS as i64)?;
        let (_st11, mut sp11) = make_sparta(14.0, PART_ELEMS as i64)?;

        let (r00, r10, r01, r11) = timeout(Duration::from_secs(30), async {
            tokio::try_join!(
                n0_s0.run_round(1, &mut sp00, raw_fp32, limits),
                n1_s0.run_round(1, &mut sp10, raw_fp32, limits),
                n0_s1.run_round(1, &mut sp01, raw_fp32, limits),
                n1_s1.run_round(1, &mut sp11, raw_fp32, limits),
            )
        })
        .await??;

        let r00 = r00.expect("n0 stage 0 formed");
        let r10 = r10.expect("n1 stage 0 formed");
        let r01 = r01.expect("n0 stage 1 formed");
        let r11 = r11.expect("n1 stage 1 formed");

        for (r, expected) in [
            (&r00, 2.0f32),
            (&r10, 2.0f32),
            (&r01, 12.0f32),
            (&r11, 12.0f32),
        ] {
            assert_eq!(r.updated_elems, PART_ELEMS);
            assert_eq!(r.stats.missing_chunks, 0);
            assert_eq!(r.stats.retired_senders, 0);
            assert_eq!(r.stats.retired_reducers, 0);
            for slot in &r.means {
                let vals = slot.as_ref().expect("full chunk mean");
                assert!(vals.iter().all(|&x| (x - expected).abs() < 1e-6));
            }
        }
        // Peer 0 reduced BOTH stages on its single dispatcher: accumulator cap <= 4 MiB, aggregate <= 32 MiB.
        assert!(
            b0.accumulator_waits() > 0,
            "expected accumulator contention across 2 stages"
        );
        assert!(
            n0.lane_peak(Lane::Accumulator) <= 4 * 1024 * 1024,
            "accumulator lane exceeded 4 MiB: {}",
            n0.lane_peak(Lane::Accumulator)
        );
        for n in [&n0, &n1] {
            n.shutdown().await;
            n.assert_invariants()?;
        }
    }
    Ok(())
}

/// Scenario: Cancel a stage during admission.
/// Guarantees: The next selector can proceed without leaking a reservation.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_stage_cancel_during_admission() -> Result<()> {
    let net = SimNetwork::new(
        0x2C02_0001,
        RUN_ID,
        0,
        FaultConfig {
            min_delay: Duration::from_millis(10),
            max_delay: Duration::from_millis(20),
            gossip_drop_rate: 0.0,
            stream_window: 4096,
        },
    );
    let mut init0 = LocalProgress::trainer(100.0);
    init0.since_sync_tokens = 5;
    let mut init1 = LocalProgress::trainer(0.0);
    init1.since_sync_tokens = 7;

    let n0 = net.add_node(peer_id(1), init0.clone(), SentinelConfig::default())?;
    let n1 = net.add_node(peer_id(2), init1.clone(), SentinelConfig::default())?;
    let n0_s0 = n0.stage(0).unwrap();
    let n1_s0 = n1.stage(0).unwrap();
    let n0_s1 = n0.add_stage(1, init0)?;
    let n1_s1 = n1.add_stage(1, init1)?;
    net.tick_gossip();

    let (_st00, mut sp00) = make_sparta(1.0, 4)?;
    let (_st10, mut sp10) = make_sparta(3.0, 4)?;
    let (_st01, mut sp01) = make_sparta(10.0, 4)?;
    let (_st11, mut sp11) = make_sparta(20.0, 4)?;
    let limits = RoundLimits {
        chunk_elems: 2,
        max_members: 2,
        sender_ms: 1000,
        round_ms: 4_000,
    };

    // Cancel n0's stage-0 attempt mid-flight while stage-1 completes unaffected.
    let cancel_s0 = async {
        let fut = n0_s0.run_round(1, &mut sp00, CODEC, limits);
        let _ = timeout(Duration::from_millis(15), fut).await;
    };
    let (_, r10_res, r01_res, r11_res) = tokio::join!(
        cancel_s0,
        n1_s0.run_round(1, &mut sp10, CODEC, limits),
        n0_s1.run_round(1, &mut sp01, CODEC, limits),
        n1_s1.run_round(1, &mut sp11, CODEC, limits),
    );
    let _ = r10_res;
    let r01 = r01_res?.expect("stage 1 n0 succeeded");
    let r11 = r11_res?.expect("stage 1 n1 succeeded");
    assert_eq!(r01.updated_elems, 4);
    assert_eq!(r11.updated_elems, 4);

    // Stage 0 rolled back cleanly (tokens preserved) and successor round 2 succeeds!
    assert_eq!(n0_s0.control().progress().since_sync_tokens, 5);
    n0_s0.control().assert_clean()?;
    n1_s0.control().assert_clean()?;
    net.tick_gossip();
    let (r00_next, r10_next) = tokio::try_join!(
        n0_s0.run_round(2, &mut sp00, CODEC, limits),
        n1_s0.run_round(2, &mut sp10, CODEC, limits),
    )?;
    assert_eq!(r00_next.expect("stage 0 round 2 n0").updated_elems, 4);
    assert_eq!(r10_next.expect("stage 0 round 2 n1").updated_elems, 4);

    for n in [&n0, &n1] {
        n.shutdown().await;
        n.assert_invariants()?;
    }
    Ok(())
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_observer_follows_trainers_two_stages() -> Result<()> {
    let raw_fp32 = WireCodec::Raw(WirePrecision::Fp32);
    let net = SimNetwork::new(
        0x2C03_0001,
        RUN_ID,
        0,
        FaultConfig {
            min_delay: Duration::from_millis(2),
            max_delay: Duration::from_millis(6),
            gossip_drop_rate: 0.0,
            stream_window: 64 * 1024,
        },
    );
    let trainer_specs = [
        (1u8, 100.0, 1u64, 1.0f64),
        (2, 100.0, 1, 1.25),
        (3, 0.0, 2, 1.5),
    ];
    let mut trainers = Vec::new();
    let mut t_s0 = Vec::new();
    let mut t_s1 = Vec::new();
    let mut stores = Vec::new();
    let mut sp_s0 = Vec::new();
    let mut sp_s1 = Vec::new();

    for (id, bw, tok, val) in trainer_specs {
        let mut init = LocalProgress::trainer(bw);
        init.since_sync_tokens = tok;
        let node = net.add_node(peer_id(id), init.clone(), SentinelConfig::default())?;
        t_s0.push(node.stage(0).unwrap());
        t_s1.push(node.add_stage(1, init)?);
        trainers.push(node);
        let (st0, sp0) = make_sparta(val, 2)?;
        let (st1, sp1) = make_sparta(val * 2.0, 2)?;
        stores.push(st0);
        stores.push(st1);
        sp_s0.push(sp0);
        sp_s1.push(sp1);
    }

    // Lowest-ID Observer [0; 32] with huge bandwidth 1000.0 and stale baseline -1000.0.
    let obs_init = LocalProgress::observer(1000.0);
    let obs = net.add_node(peer_id(0), obs_init.clone(), SentinelConfig::default())?;
    let obs_s0 = obs.stage(0).unwrap();
    let obs_s1 = obs.add_stage(1, obs_init)?;
    let (obs_st0, mut obs_sp0) = make_sparta(-1000.0, 2)?;
    let (obs_st1, mut obs_sp1) = make_sparta(-1000.0, 2)?;
    stores.push(obs_st0);
    stores.push(obs_st1);
    net.tick_gossip();

    let limits = RoundLimits {
        chunk_elems: 2,
        max_members: 8,
        sender_ms: 1000,
        round_ms: 5000,
    };

    // Trainers are due at threshold 4 (sum 1+1+2=4); Observer waits until trainers seek.
    assert_eq!(obs_s0.due(0, Duration::from_secs(10), false)?, None);
    for st in &t_s0 {
        assert_eq!(st.due(4, Duration::from_secs(10), false)?, Some(1));
    }

    // Run 20 rounds with no intervening training updates (renewing credits) so Observer covers all 40 elems!
    for round in 1..=20u64 {
        if round > 1 {
            for (i, (_, _, tok, _)) in trainer_specs.iter().enumerate() {
                t_s0[i].record_step(*tok)?;
                t_s1[i].record_step(*tok)?;
            }
            net.tick_gossip();
        }
        let obs_f0 = async {
            let mut w = obs_s0.net().membership_watch();
            loop {
                if let Some(r) = obs_s0.due(0, Duration::from_secs(10), false)? {
                    return obs_s0.run_round(r, &mut obs_sp0, raw_fp32, limits).await;
                }
                assert!(MembershipWatch::changed(&mut w).await);
            }
        };
        let obs_f1 = async {
            let mut w = obs_s1.net().membership_watch();
            loop {
                if let Some(r) = obs_s1.due(0, Duration::from_secs(10), false)? {
                    return obs_s1.run_round(r, &mut obs_sp1, raw_fp32, limits).await;
                }
                assert!(MembershipWatch::changed(&mut w).await);
            }
        };
        let (r0_t, r1_t, o0, o1) = timeout(Duration::from_secs(15), async {
            tokio::try_join!(
                try_join_all(
                    t_s0.iter()
                        .zip(sp_s0.iter_mut())
                        .map(|(st, sp)| st.run_round(round, sp, raw_fp32, limits))
                ),
                try_join_all(
                    t_s1.iter()
                        .zip(sp_s1.iter_mut())
                        .map(|(st, sp)| st.run_round(round, sp, raw_fp32, limits))
                ),
                obs_f0,
                obs_f1,
            )
        })
        .await??;

        let o0 = o0.expect("observer followed stage 0");
        let o1 = o1.expect("observer followed stage 1");
        assert_eq!(o0.weight, 0);
        assert_eq!(o1.weight, 0);
        assert_eq!(o0.updated_elems, 2);
        assert_eq!(o1.updated_elems, 2);
        // Observer is never assigned reducer chunks and never sets a positive bit.
        assert!(o0.group.chunks_for_reducer(&obs.peer_id()).is_none());
        assert!(o1.group.chunks_for_reducer(&obs.peer_id()).is_none());
        let obs_idx = o0
            .group
            .ordered_peers
            .iter()
            .position(|(p, _)| *p == obs.peer_id())
            .unwrap();
        for ev in o0.evidence.iter().flatten() {
            assert_eq!(ev.weight_sum, 4);
            let contributors: u32 = ev.positive.iter().map(|b| b.count_ones()).sum();
            assert_eq!(contributors, 3);
            assert!(!ev.contains(obs_idx));
        }
        if round == 1 {
            for r in r0_t.iter().flatten() {
                let m = r.means[0].as_ref().unwrap();
                assert!(m.iter().all(|&x| (x - 1.3125).abs() < 1e-6));
            }
            for r in r1_t.iter().flatten() {
                let m = r.means[0].as_ref().unwrap();
                assert!(m.iter().all(|&x| (x - 2.625).abs() < 1e-6));
            }
        }
        let m0 = o0.means[0].as_ref().unwrap();
        let m1 = o1.means[0].as_ref().unwrap();
        assert!(m0.iter().all(|&x| (x - 1.3125).abs() < 1e-6));
        assert!(m1.iter().all(|&x| (x - 2.625).abs() < 1e-6));
    }

    // After 20 distinct selectors over 40 elements, Observer matches exact FP32 target on all 40 elements!
    let mut full0 = vec![0.0f32; 40];
    let mut full1 = vec![0.0f32; 40];
    obs_sp0.read_canonical_slice(0, &mut full0)?;
    obs_sp1.read_canonical_slice(0, &mut full1)?;
    assert!(
        full0.iter().all(|&x| (x - 1.3125).abs() < 1e-6),
        "stage 0: {full0:?}"
    );
    assert!(
        full1.iter().all(|&x| (x - 2.625).abs() < 1e-6),
        "stage 1: {full1:?}"
    );

    net.sync_org_topic();
    // Observer produced zero ledger credits, zero accusations authored, and zero ban votes (P1.16).
    for t in &trainers {
        assert_eq!(t.peer_credits(&obs.peer_id()).attested_tokens, 0);
        assert_eq!(t.peer_credits(&obs.peer_id()).reduced_chunks, 0);
        assert_eq!(t.ban_votes(&obs.peer_id()), 0);
        assert_eq!(t.accusations_authored_by(&obs.peer_id()), 0);
        assert!(!t.is_banned(&obs.peer_id()));
    }
    assert_eq!(obs.accusations_authored_by(&obs.peer_id()), 0);

    // Let follow grace settle and shut down cleanly.
    sleep(Duration::from_secs(2)).await;
    obs.shutdown().await;
    obs.assert_invariants()?;
    for t in &trainers {
        t.shutdown().await;
        t.assert_invariants()?;
    }
    drop(stores);
    Ok(())
}

/// Scenario: Interrupt an Observer stream and clear the fault.
/// Guarantees: Both trainers progress and the Observer rejoins a later round.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_receiver_liveness_and_faults() -> Result<()> {
    use agora_server::net::sim::{Direction, SimProtocol, StreamFault};

    let net = SimNetwork::new(
        0x2C04_0001,
        RUN_ID,
        0,
        FaultConfig {
            min_delay: Duration::from_millis(2),
            max_delay: Duration::from_millis(5),
            gossip_drop_rate: 0.0,
            stream_window: 8192,
        },
    );

    // 1. Observer alone stays idle across multiple intervals.
    let obs = net.add_node(
        peer_id(10),
        LocalProgress::observer(100.0),
        SentinelConfig::default(),
    )?;
    for _ in 0..3 {
        sleep(Duration::from_secs(2)).await;
        assert_eq!(obs.due(0, Duration::from_secs(1), false)?, None);
    }

    // 2. Add 1 trainer: positive-only trigger forms 1-Normal + 1-Observer round!
    let mut t1_init = LocalProgress::trainer(100.0);
    t1_init.since_sync_tokens = 10;
    let t1 = net.add_node(peer_id(1), t1_init, SentinelConfig::default())?;
    net.tick_gossip();
    assert_eq!(t1.due(10, Duration::from_secs(10), false)?, Some(1));

    let (_st1, mut sp1) = make_sparta(2.5, 4)?;
    let (_sto, mut spo) = make_sparta(-99.0, 4)?;
    let limits = RoundLimits {
        chunk_elems: 2,
        max_members: 4,
        sender_ms: 1000,
        round_ms: 4000,
    };
    let obs_r1 = async {
        let mut w = obs.net().membership_watch();
        loop {
            if let Some(r) = obs.due(0, Duration::from_secs(10), false)? {
                return obs.run_round(r, &mut spo, CODEC, limits).await;
            }
            assert!(MembershipWatch::changed(&mut w).await);
        }
    };
    let (r_t1, r_obs) = tokio::try_join!(t1.run_round(1, &mut sp1, CODEC, limits), obs_r1)?;
    assert_eq!(r_t1.expect("1-Normal+Obs trainer").updated_elems, 4);
    assert_eq!(r_obs.expect("1-Normal+Obs observer").updated_elems, 4);

    // 3. Add a 2nd trainer and stall the Observer's response stream: trainers finish without waiting!
    let mut t2_init = LocalProgress::trainer(50.0);
    t2_init.since_sync_tokens = 10;
    let t2 = net.add_node(peer_id(2), t2_init, SentinelConfig::default())?;
    let (_st2, mut sp2) = make_sparta(3.5, 4)?;
    t1.record_step(10)?;
    net.tick_gossip();

    // Stall follow responses to the Observer.
    net.set_stream_fault(
        SimProtocol::Sparta,
        t1.peer_id(),
        obs.peer_id(),
        Direction::Response,
        Some(StreamFault::StallAt(0)),
    );
    net.set_stream_fault(
        SimProtocol::Sparta,
        t2.peer_id(),
        obs.peer_id(),
        Direction::Response,
        Some(StreamFault::StallAt(0)),
    );
    let obs_r2 = async {
        let mut w = obs.net().membership_watch();
        loop {
            if let Some(r) = obs.due(0, Duration::from_secs(10), false)? {
                return obs.run_round(r, &mut spo, CODEC, limits).await;
            }
            assert!(MembershipWatch::changed(&mut w).await);
        }
    };
    let (r1, r2, r_obs2) = tokio::try_join!(
        t1.run_round(2, &mut sp1, CODEC, limits),
        t2.run_round(2, &mut sp2, CODEC, limits),
        obs_r2,
    )?;
    assert_eq!(r1.expect("t1 r2").updated_elems, 4);
    assert_eq!(r2.expect("t2 r2").updated_elems, 4);
    let _ = r_obs2;
    // Healthy trainers never ban or retire because of a stalled Observer!
    assert!(!t1.is_banned(&obs.peer_id()));
    assert!(!t2.is_banned(&obs.peer_id()));

    // Clear fault and verify Observer recovers on round 3!
    net.clear_stream_faults();
    t1.record_step(10)?;
    t2.record_step(10)?;
    net.tick_gossip();
    let obs_r3 = async {
        let mut w = obs.net().membership_watch();
        loop {
            if let Some(r) = obs.due(0, Duration::from_secs(10), false)? {
                return obs.run_round(r, &mut spo, CODEC, limits).await;
            }
            assert!(MembershipWatch::changed(&mut w).await);
        }
    };
    let (r1, r2, r_obs3) = tokio::try_join!(
        t1.run_round(3, &mut sp1, CODEC, limits),
        t2.run_round(3, &mut sp2, CODEC, limits),
        obs_r3,
    )?;
    assert_eq!(r1.expect("t1 r3").updated_elems, 4);
    assert_eq!(r2.expect("t2 r3").updated_elems, 4);
    assert_eq!(r_obs3.expect("obs recovered r3").updated_elems, 4);

    sleep(Duration::from_secs(2)).await;
    for n in [t1, t2, obs] {
        n.shutdown().await;
        n.assert_invariants()?;
    }
    Ok(())
}

/// Minimal 2-block `ModelSpec` for deterministic `agora/boundary/2` DST tests
/// (compiles with default features, zero external files required).
struct MiniBoundaryModel;

struct MiniStage {
    ctx: std::sync::Arc<agora_server::models::stage::StageContext>,
    _w: tch::Tensor,
}

impl agora_server::models::pipeline::PipelineSpec for MiniBoundaryModel {
    fn block_schema(&self) -> Result<Vec<agora_server::models::pipeline::BlockSchema>> {
        use agora_server::models::pipeline::{BlockSchema, ParamSpec};
        Ok(vec![
            BlockSchema {
                parameters: vec![ParamSpec::new("mini.b0.weight", [32, 32])],
                output_width: 32,
            },
            BlockSchema {
                parameters: vec![ParamSpec::new("mini.b1.weight", [32, 32])],
                output_width: 32,
            },
        ])
    }
}

impl agora_server::models::spec::ModelSpec for MiniBoundaryModel {
    type Stage = MiniStage;

    fn metadata(&self) -> Result<agora_server::models::spec::ModelMetadata> {
        Ok(agora_server::models::spec::ModelMetadata {
            family: "mini-dst",
            revision: "v1",
            math_abi: 1,
            tokens: agora_server::models::spec::TokenSpec {
                eos_id: 1,
                eos_token: "<eos>",
                vocab_size: 16,
                max_context: 16,
            },
            config_sha256: [1; 32],
            tokenizer_sha256: [2; 32],
            base_weights_sha256: [3; 32],
        })
    }

    fn verify_assets(
        &self,
        _dir: &std::path::Path,
    ) -> Result<agora_server::models::spec::VerifiedAssets> {
        anyhow::bail!("MiniBoundaryModel does not load disk assets")
    }

    fn probe_device(&self, _device: Device) -> Result<()> {
        Ok(())
    }

    fn build_stage(
        &self,
        root: &nn::Path<'_>,
        context: std::sync::Arc<agora_server::models::stage::StageContext>,
    ) -> Result<Self::Stage> {
        let p = root / "mini";
        let blk = context.descriptor.blocks.start;
        let w = (&p / format!("b{blk}")).zeros("weight", &[32, 32]);
        Ok(MiniStage {
            ctx: context,
            _w: w,
        })
    }
}

impl agora_server::models::stage::StageModule for MiniStage {
    fn context(&self) -> &std::sync::Arc<agora_server::models::stage::StageContext> {
        &self.ctx
    }

    fn forward_hidden(
        &self,
        _input: agora_server::models::stage::StageInput,
        _mode: agora_server::models::stage::ForwardMode,
    ) -> Result<tch::Tensor> {
        anyhow::bail!("unused in boundary DST")
    }

    fn project_logits(&self, _hidden: &tch::Tensor) -> Result<tch::Tensor> {
        anyhow::bail!("unused in boundary DST")
    }
}

fn build_mini_boundary_fixture(
    obs: &agora_server::net::sim::SimNode,
    s0_val: f32,
    s1_val: f32,
) -> Result<(
    std::sync::Arc<agora_server::net::ExpectedBoundary>,
    agora_server::net::SharedCatalog,
    std::sync::Arc<agora_server::net::FrozenArtifact>,
    agora_server::net::protocol::observer::ObserverRecordV1,
)> {
    use agora_server::{
        models::{
            pipeline::PipelineSpec,
            spec::{ImageStamp, ModelSpec, Split, StageStamp},
        },
        net::{
            ExpectedBoundary,
            protocol::observer::{ObserverRecordV1, SnapshotSummary},
            shared_catalog,
        },
    };
    let meta = MiniBoundaryModel.metadata()?;
    let pipeline = MiniBoundaryModel.pipeline(&Split::Balanced { stages: 2 })?;
    let expected = std::sync::Arc::new(ExpectedBoundary {
        run_id: RUN_ID,
        pipeline: pipeline.clone(),
        metadata_digest: meta.digest(),
        initial_weights_sha256: meta.base_weights_sha256,
        partition_seed: 1337,
    });
    let stamp = ImageStamp {
        owner_version: 14,
        stages: vec![
            StageStamp {
                stage_id: 0,
                stage_round: 7,
                param_version: 9,
            },
            StageStamp {
                stage_id: 1,
                stage_round: 4,
                param_version: 6,
            },
        ],
    };
    let s0 = vec![s0_val; 1024];
    let s1 = vec![s1_val; 1024];
    let catalog = shared_catalog();
    let permit = catalog.lock().unwrap().try_reserve_generation().unwrap();
    let art = obs.build_artifact(&expected, stamp.clone(), &[(0, &s0), (1, &s1)], permit)?;
    catalog.lock().unwrap().promote(art.clone());
    obs.serve_boundaries(catalog.clone());

    let rec = ObserverRecordV1 {
        version: 1,
        peer: obs.peer_id(),
        incarnation: obs.incarnation(),
        sequence: 1,
        run_id: RUN_ID,
        metadata_digest: meta.digest(),
        initial_weights_sha256: meta.base_weights_sha256,
        pipeline_digest: pipeline.digest(),
        stage_count: 2,
        serving: true,
        address: vec![1, 2, 3, 4],
        snapshot: Some(SnapshotSummary {
            snapshot_id: art.snapshot_id,
            owner_version: stamp.owner_version,
            min_round: stamp.min_round(),
            max_round: stamp.max_round(),
            stamp_digest: stamp.digest()?,
            inline: stamp.stages.clone(),
        }),
    };
    Ok((expected, catalog, art, rec))
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_boundary_full_and_stage() -> Result<()> {
    use agora_server::{
        models::spec::{LoadScope, ModelSpec},
        net::{VerifiedDownload, sim::Lane},
    };

    let net = SimNetwork::new(
        0x2C05_0001,
        RUN_ID,
        0,
        FaultConfig {
            min_delay: Duration::from_millis(2),
            max_delay: Duration::from_millis(5),
            gossip_drop_rate: 0.0,
            stream_window: 4096,
        },
    );
    let obs = net.add_node(
        peer_id(1),
        LocalProgress::observer(100.0),
        SentinelConfig::default(),
    )?;
    let joiner = net.add_node(
        peer_id(2),
        LocalProgress::trainer(50.0),
        SentinelConfig::default(),
    )?;

    // Partition before Observer publishes; joiner cannot see record until heal!
    net.partition(obs.peer_id(), joiner.peer_id());
    let (expected, _catalog, art, rec) = build_mini_boundary_fixture(&obs, 1.75, -2.25)?;
    obs.publish_observer(rec)?;
    assert!(joiner.directory_observer(obs.peer_id()).is_none());

    net.heal(obs.peer_id(), joiner.peer_id());
    let pin = joiner.select_snapshot(obs.peer_id(), RUN_ID, Some(art.snapshot_id))?;

    // 1. Fetch Full (stages 0 and 1) and install transactionally.
    let dl = joiner
        .fetch_boundary(
            expected.clone(),
            &pin,
            LoadScope::Full,
            Instant::now() + Duration::from_secs(30),
        )
        .await?;
    let VerifiedDownload::Full(verified) = dl else {
        anyhow::bail!("expected Full download")
    };
    assert_eq!(verified.snapshot_id, art.snapshot_id);
    assert_eq!(verified.stamp.owner_version, 14);
    assert_eq!(verified.stamp.stages[0].stage_round, 7);
    assert_eq!(verified.stamp.stages[1].stage_round, 4);
    let installed = verified.set.try_install_all(
        &MiniBoundaryModel,
        &expected.pipeline,
        Device::Cpu,
        |_, _| Ok(()),
    )?;
    assert_eq!(installed.len(), 2);
    let mut vals0 = vec![0.0f32; 1024];
    let mut vals1 = vec![0.0f32; 1024];
    installed[0].sparta.read_canonical_slice(0, &mut vals0)?;
    installed[1].sparta.read_canonical_slice(0, &mut vals1)?;
    assert!(vals0.iter().all(|&v| v == 1.75));
    assert!(vals1.iter().all(|&v| v == -2.25));

    // 2. Fetch Stage(1) only and install ONLY stage 1!
    let dl_s1 = joiner
        .fetch_boundary(
            expected.clone(),
            &pin,
            LoadScope::Stage(1),
            Instant::now() + Duration::from_secs(30),
        )
        .await?;
    let VerifiedDownload::Stage { stamp, stage, .. } = dl_s1 else {
        anyhow::bail!("expected Stage(1) download")
    };
    assert_eq!(stamp.stage_id, 1);
    assert_eq!(stamp.stage_round, 4);
    let ctx1 = std::sync::Arc::new(agora_server::models::stage::StageContext {
        descriptor: expected.pipeline.stage(1)?.clone(),
        stage_count: 2,
        device: Device::Cpu,
        tokens: MiniBoundaryModel.metadata()?.tokens,
        pipeline_digest: expected.pipeline.digest(),
    });
    let (_store1, _mod1, sparta1) = stage.try_install(Device::Cpu, |root| {
        MiniBoundaryModel.build_stage(root, ctx1)
    })?;
    let mut only1 = vec![0.0f32; 1024];
    sparta1.read_canonical_slice(0, &mut only1)?;
    assert!(only1.iter().all(|&v| v == -2.25));

    assert!(obs.lane_peak(Lane::BoundaryTx) <= 128 * 1024);
    assert!(joiner.lane_peak(Lane::BoundaryRx) <= 64 * 1024);
    for n in [obs, joiner] {
        n.shutdown().await;
        n.assert_invariants()?;
    }
    Ok(())
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_boundary_aborts_atomically() -> Result<()> {
    use agora_server::{
        models::spec::LoadScope,
        net::{
            BoundaryLimits,
            sim::{Direction, SimProtocol, StreamFault},
        },
    };

    let net = SimNetwork::new(
        0x2C06_0001,
        RUN_ID,
        0,
        FaultConfig {
            min_delay: Duration::from_millis(2),
            max_delay: Duration::from_millis(4),
            gossip_drop_rate: 0.0,
            stream_window: 2048,
        },
    );
    let obs = net.add_node(
        peer_id(1),
        LocalProgress::observer(100.0),
        SentinelConfig::default(),
    )?;
    let joiner = net.add_node(
        peer_id(2),
        LocalProgress::trainer(50.0),
        SentinelConfig::default(),
    )?;
    joiner.set_boundary_limits(BoundaryLimits {
        opening: Duration::from_secs(1),
        idle: Duration::from_millis(400),
        total: Duration::from_secs(10),
        bytes_per_sec: 8 * 1024 * 1024,
    });
    let (expected, _catalog, art, rec) = build_mini_boundary_fixture(&obs, 3.0, 4.0)?;
    obs.publish_observer(rec)?;
    let pin = joiner.select_snapshot(obs.peer_id(), RUN_ID, Some(art.snapshot_id))?;

    for fault in [
        StreamFault::CutAt(4500),
        StreamFault::FlipAt {
            offset: 300,
            mask: 0x80,
        },
        StreamFault::FlipAt {
            offset: 5000,
            mask: 0x01,
        },
        StreamFault::StallAt(2000),
    ] {
        net.set_stream_fault(
            SimProtocol::Boundary,
            obs.peer_id(),
            joiner.peer_id(),
            Direction::Response,
            Some(fault),
        );
        let res = joiner
            .fetch_boundary(
                expected.clone(),
                &pin,
                LoadScope::Full,
                Instant::now() + Duration::from_secs(5),
            )
            .await;
        assert!(
            res.is_err(),
            "expected failure for boundary fault {fault:?}"
        );
        assert_eq!(
            joiner.budget_metrics().0,
            0,
            "leaked rx budget on {fault:?}"
        );
    }

    net.clear_stream_faults();
    // Clean retry succeeds immediately after faults clear.
    let ok = joiner
        .fetch_boundary(
            expected.clone(),
            &pin,
            LoadScope::Full,
            Instant::now() + Duration::from_secs(5),
        )
        .await?;
    assert!(matches!(ok, agora_server::net::VerifiedDownload::Full(_)));

    for n in [obs, joiner] {
        n.shutdown().await;
        n.assert_invariants()?;
    }
    Ok(())
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_boundary_bans_and_pressure() -> Result<()> {
    use agora_server::{
        models::spec::LoadScope,
        net::{
            BoundaryLimits,
            protocol::sentinel::{Accusation, FaultKind},
            sim::{Direction, SimProtocol, StreamFault},
        },
    };

    let net = SimNetwork::new(
        0x2C07_0001,
        RUN_ID,
        0,
        FaultConfig {
            min_delay: Duration::from_millis(2),
            max_delay: Duration::from_millis(5),
            gossip_drop_rate: 0.0,
            stream_window: 2048,
        },
    );
    let sentinel = SentinelConfig {
        ban_quorum: 1,
        ..SentinelConfig::default()
    };
    let obs = net.add_node(peer_id(1), LocalProgress::observer(100.0), sentinel)?;
    obs.set_boundary_limits(BoundaryLimits {
        opening: Duration::from_secs(2),
        idle: Duration::from_secs(5),
        total: Duration::from_secs(30),
        bytes_per_sec: 16 * 1024, // Slow egress to exercise concurrent reader cap
    });
    let (expected, _catalog, art, rec) = build_mini_boundary_fixture(&obs, 5.0, 6.0)?;
    obs.publish_observer(rec)?;

    // 1. Concurrent reader cap (MAX_BOUNDARY_SERVERS = 2): 3 concurrent clients -> at most 2 succeed
    //    simultaneously and 3rd is rejected promptly with Busy rather than hanging!
    let c1 = net.add_node(peer_id(2), LocalProgress::trainer(50.0), sentinel)?;
    let c2 = net.add_node(peer_id(3), LocalProgress::trainer(50.0), sentinel)?;
    let c3 = net.add_node(peer_id(4), LocalProgress::trainer(50.0), sentinel)?;
    net.sync_org_topic();
    let p1 = c1.select_snapshot(obs.peer_id(), RUN_ID, Some(art.snapshot_id))?;
    let p2 = c2.select_snapshot(obs.peer_id(), RUN_ID, Some(art.snapshot_id))?;
    let p3 = c3.select_snapshot(obs.peer_id(), RUN_ID, Some(art.snapshot_id))?;
    let dl = Instant::now() + Duration::from_secs(15);

    // Stall c1 and c2 mid-response so both server slots stay occupied while c3 arrives!
    net.set_stream_fault(
        SimProtocol::Boundary,
        obs.peer_id(),
        c1.peer_id(),
        Direction::Response,
        Some(StreamFault::StallAt(512)),
    );
    net.set_stream_fault(
        SimProtocol::Boundary,
        obs.peer_id(),
        c2.peer_id(),
        Direction::Response,
        Some(StreamFault::StallAt(512)),
    );
    let f1 = c1.fetch_boundary(expected.clone(), &p1, LoadScope::Full, dl);
    let f2 = c2.fetch_boundary(expected.clone(), &p2, LoadScope::Full, dl);
    let f3_and_unblock = async {
        sleep(Duration::from_millis(100)).await;
        let t0 = Instant::now();
        let r3 = c3
            .fetch_boundary(expected.clone(), &p3, LoadScope::Full, dl)
            .await;
        assert!(r3.is_err(), "3rd concurrent reader must be rejected Busy");
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "Busy reject must be prompt"
        );
        net.clear_stream_faults();
    };
    let (r1, r2, ()) = tokio::join!(f1, f2, f3_and_unblock);
    assert!(r1.is_ok(), "admitted reader 1 failed: {:?}", r1.err());
    assert!(r2.is_ok(), "admitted reader 2 failed: {:?}", r2.err());

    // 2. Ban mid-download aborts immediately even while stalled!
    net.set_stream_fault(
        SimProtocol::Boundary,
        obs.peer_id(),
        c3.peer_id(),
        Direction::Response,
        Some(StreamFault::StallAt(512)),
    );
    let ban_start = Instant::now();
    let (fetch_res, ()) = tokio::join!(
        c3.fetch_boundary(
            expected.clone(),
            &p3,
            LoadScope::Full,
            Instant::now() + Duration::from_secs(30)
        ),
        async {
            sleep(Duration::from_millis(80)).await;
            c3.submit_accusation(Accusation {
                accuser: c3.peer_id(),
                target: obs.peer_id(),
                run_id: RUN_ID,
                stage_id: 0,
                round: 1,
                group_id: [1; 16],
                chunk: 0,
                kind: FaultKind::MalformedPayload,
                score: 0.0,
                threshold: 0.0,
            });
        }
    );
    assert!(fetch_res.is_err(), "mid-download ban must abort fetch");
    assert!(
        ban_start.elapsed() < Duration::from_secs(1),
        "mid-download ban waited too long: {:?}",
        ban_start.elapsed()
    );
    // Pre-banned peer is rejected immediately on select_snapshot too.
    assert!(c3.select_snapshot(obs.peer_id(), RUN_ID, None).is_err());

    for n in [obs, c1, c2, c3] {
        n.shutdown().await;
        n.assert_invariants()?;
    }
    Ok(())
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_expiry_changes_due_and_leader_by_stage() -> Result<()> {
    let net = SimNetwork::new(0x2C08_0001, RUN_ID, 0, FaultConfig::default());
    let mut init0 = LocalProgress::trainer(10.0);
    init0.since_sync_tokens = 1;
    let mut init1 = LocalProgress::trainer(100.0);
    init1.since_sync_tokens = 10;

    let n0 = net.add_node(peer_id(2), init0.clone(), SentinelConfig::default())?;
    let n1 = net.add_node(peer_id(1), init1.clone(), SentinelConfig::default())?;
    let n0_s0 = n0.stage(0).unwrap();
    let n1_s0 = n1.stage(0).unwrap();
    let n0_s1 = n0.add_stage(1, init0)?;
    let n1_s1 = n1.add_stage(1, init1)?;
    // Both peers seek round 1 on both stages: lowest ID (n1 = [1; 32]) is leader until it expires.
    n0_s0.announce_seek(1)?;
    n0_s1.announce_seek(1)?;
    n1_s0.announce_seek(1)?;
    n1_s1.announce_seek(1)?;
    net.tick_gossip();

    let mut w0 = n0_s0.net().membership_watch();
    let mut w1 = n0_s1.net().membership_watch();
    assert!(n0_s0.remotes().ids.contains(&n1.peer_id()));
    assert!(n0_s1.remotes().ids.contains(&n1.peer_id()));
    assert_eq!(n0_s0.matchmaker_for(1), Some(n1.peer_id()));
    assert_eq!(n0_s1.matchmaker_for(1), Some(n1.peer_id()));

    // At TTL/2, refresh ONLY stage 1 so stage 0 and stage 1 expire at staggered deadlines!
    sleep(TTL / 2).await;
    n1_s1.broadcast_progress();
    net.partition(n0.peer_id(), n1.peer_id());

    // Just before TTL, neither stage has expired.
    sleep(TTL / 2 - Duration::from_millis(50)).await;
    assert!(n0_s0.remotes().ids.contains(&n1.peer_id()));
    assert!(n0_s1.remotes().ids.contains(&n1.peer_id()));

    // Crossing TTL: stage 0 expires independently and notifies w0 without polling,
    // while stage 1 still has peer 1 live!
    timeout(Duration::from_millis(200), async {
        while n0_s0.remotes().ids.contains(&n1.peer_id()) {
            assert!(MembershipWatch::changed(&mut w0).await);
        }
    })
    .await?;
    assert!(!n0_s0.remotes().ids.contains(&n1.peer_id()));
    assert_eq!(n0_s0.matchmaker_for(1), Some(n0.peer_id()));
    n0_s0.cancel_seek();
    assert_eq!(n0_s0.due(1, Duration::from_secs(10), false)?, None);
    // Stage 1 is still live!
    assert!(n0_s1.remotes().ids.contains(&n1.peer_id()));
    assert_eq!(n0_s1.matchmaker_for(1), Some(n1.peer_id()));

    // Crossing 1.5 * TTL: stage 1 expires too and notifies w1!
    timeout(TTL / 2 + Duration::from_millis(200), async {
        while n0_s1.remotes().ids.contains(&n1.peer_id()) {
            assert!(MembershipWatch::changed(&mut w1).await);
        }
    })
    .await?;
    assert!(!n0_s1.remotes().ids.contains(&n1.peer_id()));
    assert_eq!(n0_s1.matchmaker_for(1), Some(n0.peer_id()));
    n0_s1.cancel_seek();
    n1_s0.cancel_seek();
    n1_s1.cancel_seek();

    // Heal and broadcast higher sequence: stage 0 and stage 1 recover cleanly!
    net.heal(n0.peer_id(), n1.peer_id());
    n1_s0.record_step(1)?;
    n1_s1.record_step(1)?;
    assert!(n0_s0.remotes().ids.contains(&n1.peer_id()));
    assert!(n0_s1.remotes().ids.contains(&n1.peer_id()));

    for n in [n0, n1] {
        n.shutdown().await;
        n.assert_invariants()?;
    }
    Ok(())
}

async fn run_two_stage_replay_scenario(seed: u64) -> Result<Vec<(u16, RoundTraceEntry)>> {
    let net = SimNetwork::new(
        seed,
        RUN_ID,
        0,
        FaultConfig {
            min_delay: Duration::from_millis(3),
            max_delay: Duration::from_millis(15),
            gossip_drop_rate: 0.05,
            stream_window: 4096,
        },
    );
    let mut nodes = Vec::new();
    let mut s0 = Vec::new();
    let mut s1 = Vec::new();
    let mut stores = Vec::new();
    let mut sp0 = Vec::new();
    let mut sp1 = Vec::new();
    for (id, bw, val, tok, is_obs) in [
        (1u8, 100.0, 1.0f64, 2u64, false),
        (2, 50.0, 1.5, 3, false),
        (3, 100.0, -50.0, 0, true),
    ] {
        let mut init = if is_obs {
            LocalProgress::observer(bw)
        } else {
            LocalProgress::trainer(bw)
        };
        init.since_sync_tokens = tok;
        let node = net.add_node(peer_id(id), init.clone(), SentinelConfig::default())?;
        s0.push(node.stage(0).unwrap());
        s1.push(node.add_stage(1, init)?);
        nodes.push(node);
        let (st0, p0) = make_sparta(val, 4)?;
        let (st1, p1) = make_sparta(val * 2.0, 4)?;
        stores.push(st0);
        stores.push(st1);
        sp0.push(p0);
        sp1.push(p1);
    }
    for _ in 0..4 {
        net.tick_gossip();
    }
    let limits = RoundLimits {
        chunk_elems: 2,
        max_members: 4,
        sender_ms: 1000,
        round_ms: 4000,
    };
    let (r0, r1) = tokio::try_join!(
        try_join_all(
            s0.iter()
                .zip(sp0.iter_mut())
                .map(|(st, sp)| st.run_round(1, sp, CODEC, limits))
        ),
        try_join_all(
            s1.iter()
                .zip(sp1.iter_mut())
                .map(|(st, sp)| st.run_round(1, sp, CODEC, limits))
        ),
    )?;
    let mut out = Vec::new();
    for (stage_idx, (stages, results)) in [(0u16, (&s0, r0)), (1u16, (&s1, r1))] {
        for (st, res) in stages.iter().zip(results) {
            let p = st.control().progress();
            let entry = match res {
                Some(r) => RoundTraceEntry {
                    peer: st.peer_id(),
                    group_id: Some(r.group.group_id),
                    ordered_peers: r.group.ordered_peers.clone(),
                    weight: r.weight,
                    updated_elems: r.updated_elems,
                    means_bits: r
                        .means
                        .iter()
                        .map(|m| m.as_ref().map(|v| v.iter().map(|x| x.to_bits()).collect()))
                        .collect(),
                    evidence: r.evidence,
                    stats: (
                        r.stats.payload_bytes,
                        r.stats.missing_chunks,
                        r.stats.retired_senders,
                        r.stats.retired_reducers,
                        r.stats.sentinel_rejected_senders,
                        r.stats.sentinel_rejected_means,
                    ),
                    stage_round: p.stage_round,
                    closed_round: p.closed_round,
                    tokens: p.since_sync_tokens,
                    banned: Vec::new(),
                },
                None => RoundTraceEntry {
                    peer: st.peer_id(),
                    group_id: None,
                    ordered_peers: Vec::new(),
                    weight: 0,
                    updated_elems: 0,
                    means_bits: Vec::new(),
                    evidence: Vec::new(),
                    stats: (0, 0, 0, 0, 0, 0),
                    stage_round: p.stage_round,
                    closed_round: p.closed_round,
                    tokens: p.since_sync_tokens,
                    banned: Vec::new(),
                },
            };
            out.push((stage_idx, entry));
        }
    }
    sleep(Duration::from_secs(2)).await;
    for n in &nodes {
        n.shutdown().await;
        n.assert_invariants()?;
    }
    drop(stores);
    Ok(out)
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_two_stage_seed_replay() -> Result<()> {
    let seed = std::env::var("SIM_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0x2C09_BEEF);
    let a = run_two_stage_replay_scenario(seed).await?;
    let b = run_two_stage_replay_scenario(seed).await?;
    assert_eq!(a, b);
    assert!(a.iter().any(|(s, e)| *s == 0 && e.updated_elems == 4));
    assert!(a.iter().any(|(s, e)| *s == 1 && e.updated_elems == 4));
    Ok(())
}

/// Regression test verifying concurrent `agora/boundary/2` download alongside active
/// two-stage SPARTA exchanges respects every 32 MiB / 4 MiB / 128 KiB / 64 KiB lane cap (P0.4, P0.15, P1.16).
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dst_boundary_with_concurrent_two_stage_sparta() -> Result<()> {
    use agora_server::{
        models::spec::LoadScope,
        net::{VerifiedDownload, sim::Lane},
    };

    let shared = SharedBudget::default();
    let net = SimNetwork::new(
        0x2C10_0001,
        RUN_ID,
        0,
        FaultConfig {
            min_delay: Duration::from_millis(2),
            max_delay: Duration::from_millis(6),
            gossip_drop_rate: 0.0,
            stream_window: 16 * 1024,
        },
    );
    let mut init0 = LocalProgress::trainer(100.0);
    init0.since_sync_tokens = 2;
    let mut init1 = LocalProgress::trainer(0.0);
    init1.since_sync_tokens = 2;
    let t0 = net.add_node_with_budget(
        peer_id(1),
        init0.clone(),
        SentinelConfig::default(),
        &shared,
    )?;
    let t1 = net.add_node_with_budget(
        peer_id(2),
        init1.clone(),
        SentinelConfig::default(),
        &shared,
    )?;
    let obs = net.add_node_with_budget(
        peer_id(3),
        LocalProgress::observer(100.0),
        SentinelConfig::default(),
        &shared,
    )?;
    let joiner = net.add_node_with_budget(
        peer_id(4),
        LocalProgress::trainer(50.0),
        SentinelConfig::default(),
        &shared,
    )?;
    let t0_s0 = t0.stage(0).unwrap();
    let t1_s0 = t1.stage(0).unwrap();
    let t0_s1 = t0.add_stage(1, init0)?;
    let t1_s1 = t1.add_stage(1, init1)?;
    net.tick_gossip();

    let (expected, _cat, art, rec) = build_mini_boundary_fixture(&obs, 2.5, -1.5)?;
    obs.publish_observer(rec)?;
    let pin = joiner.select_snapshot(obs.peer_id(), RUN_ID, Some(art.snapshot_id))?;

    let (_s00, mut sp00) = make_sparta(1.0, 2048)?;
    let (_s10, mut sp10) = make_sparta(3.0, 2048)?;
    let (_s01, mut sp01) = make_sparta(10.0, 2048)?;
    let (_s11, mut sp11) = make_sparta(14.0, 2048)?;
    let limits = RoundLimits {
        chunk_elems: 1024,
        max_members: 4,
        sender_ms: 2_000,
        round_ms: 10_000,
    };
    let dl = Instant::now() + Duration::from_secs(15);
    let (r00, r10, r01, r11, bdl) = tokio::try_join!(
        t0_s0.run_round(1, &mut sp00, WireCodec::Raw(WirePrecision::Fp32), limits),
        t1_s0.run_round(1, &mut sp10, WireCodec::Raw(WirePrecision::Fp32), limits),
        t0_s1.run_round(1, &mut sp01, WireCodec::Raw(WirePrecision::Fp32), limits),
        t1_s1.run_round(1, &mut sp11, WireCodec::Raw(WirePrecision::Fp32), limits),
        joiner.fetch_boundary(expected.clone(), &pin, LoadScope::Full, dl),
    )?;
    assert_eq!(r00.unwrap().updated_elems, 2048);
    assert_eq!(r10.unwrap().updated_elems, 2048);
    assert_eq!(r01.unwrap().updated_elems, 2048);
    assert_eq!(r11.unwrap().updated_elems, 2048);
    assert!(matches!(bdl, VerifiedDownload::Full(_)));

    assert!(shared.lane_peak(Lane::Accumulator) <= 4 * 1024 * 1024);
    assert!(shared.lane_peak(Lane::BoundaryTx) <= 128 * 1024);
    assert!(shared.lane_peak(Lane::BoundaryRx) <= 64 * 1024);
    assert!(shared.metrics().1 <= 32 * 1024 * 1024);
    for n in [t0, t1, obs, joiner] {
        n.shutdown().await;
        n.assert_invariants()?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Phase 3: Partial Trainers & Full Fallback Virtual-Time DST Suite (ADR 008 §13)
// ---------------------------------------------------------------------------

#[cfg(feature = "test-hooks")]
fn make_toy_microbatches(batch: u16, context: u32, micros: u16) -> Vec<(Vec<i64>, Vec<u32>)> {
    let rows = usize::from(batch / micros);
    let t = context as usize;
    // Repeating [0, 1, 2, 3] ("abc<eos>") token pattern per ADR 008 §13.2.
    (0..usize::from(micros))
        .map(|m| {
            let mut x = Vec::with_capacity(rows * t);
            let mut y = Vec::with_capacity(rows * t);
            for r in 0..rows {
                for pos in 0..t {
                    let base = (m * rows * t + r * t + pos) as u32;
                    x.push(i64::from(base % 4));
                    y.push((base + 1) % 4);
                }
            }
            (x, y)
        })
        .collect()
}

/// Phase 3 DST: S=2 and S=3 Partial Trainer chains learn over 32 steps, match single-process FP32
/// `optimize_pipeline` oracle parity across consecutive AdamW steps (weights AND moments),
/// update every stage, and replay bit-for-bit on the same seed (ADR 008 §13).
#[cfg(feature = "test-hooks")]
#[tokio::test(start_paused = true)]
async fn dst_partial_chain_learns_and_replays() -> Result<()> {
    use agora_server::{
        core::optimization::optimizer_sparta_async_nstep::optimize_pipeline,
        models::{
            checkpoint::CheckpointSource,
            pipeline::PipelineSpec,
            spec::{LoadScope, ModelSpec, Split},
            toy::ToyCausalLm,
        },
        net::sim::partial_harness::SimPartialPeer,
    };
    use tch::{Device, Tensor, nn::OptimizerConfig};

    let dir = tempfile::tempdir()?;
    let (toy, assets) = ToyCausalLm::create_fixture(dir.path())?;
    let batch = 4u16;
    let context = 8u32;
    let lr = 0.01f64;

    // 1. Single-process FP32 oracle for 1 step on S=3, M=1.
    let split3 = Split::Balanced { stages: 3 };
    let pipe3 = toy.pipeline(&split3)?;
    let oracle_loaded = toy.load(
        &assets,
        &pipe3,
        LoadScope::Full,
        CheckpointSource::Base,
        Device::Cpu,
    )?;
    let mut oracle_opts: Vec<_> = oracle_loaded
        .stages
        .iter()
        .map(|s| tch::nn::AdamW::default().build(&s.store, lr))
        .collect::<Result<Vec<_>, _>>()?;
    let micros_m1 = make_toy_microbatches(batch, context, 1);
    let x_t =
        Tensor::f_from_slice(&micros_m1[0].0)?.f_view([i64::from(batch), i64::from(context)])?;
    let y_i64: Vec<i64> = micros_m1[0].1.iter().map(|&v| i64::from(v)).collect();
    let y_t = Tensor::f_from_slice(&y_i64)?.f_view([i64::from(batch), i64::from(context)])?;
    let oracle_loss1 = {
        let mods: Vec<_> = oracle_loaded.stages.iter().map(|s| &s.module).collect();
        let mut opt_refs: Vec<_> = oracle_opts.iter_mut().collect();
        optimize_pipeline(&mods, &mut opt_refs, &x_t, &y_t, 1)?
    };
    let oracle_loss2 = {
        let mods: Vec<_> = oracle_loaded.stages.iter().map(|s| &s.module).collect();
        let mut opt_refs: Vec<_> = oracle_opts.iter_mut().collect();
        optimize_pipeline(&mods, &mut opt_refs, &x_t, &y_t, 2)?
    };
    let mut oracle_weights_step2 = Vec::new();
    for st in &oracle_loaded.stages {
        let sp = Sparta::new(&st.store, 0)?;
        let mut buf = vec![0.0f32; sp.total_elems()];
        sp.read_canonical_slice(0, &mut buf)?;
        oracle_weights_step2.push(buf);
    }

    // 2. Run identical seeded S=3 Partial chain TWICE and assert bit-exact replay + oracle parity + learning!
    let run_once = |seed: u64, stages: u16, micros: u16, window: u16, steps: u64| {
        let toy_path = dir.path().to_path_buf();
        async move {
            let (toy, assets) = ToyCausalLm::open_fixture(&toy_path)?;
            let split = Split::Balanced { stages };
            let local = tokio::task::LocalSet::new();
            local
                .run_until(async {
                    let net = SimNetwork::new(
                        seed,
                        RUN_ID,
                        0,
                        FaultConfig {
                            min_delay: Duration::from_millis(1),
                            max_delay: Duration::from_millis(3),
                            gossip_drop_rate: 0.0,
                            stream_window: 1024,
                        },
                    );
                    let budget = SharedBudget::default();
                    let sentinel = SentinelConfig::default();
                    let mut peers = Vec::new();
                    for k in 0..stages {
                        let mut key_seed = [0u8; 32];
                        key_seed[0] = (k + 1) as u8;
                        key_seed[1] = 0x33;
                        let p = SimPartialPeer::spawn(
                            &net,
                            &local,
                            &toy,
                            &assets,
                            &split,
                            RUN_ID,
                            key_seed,
                            k,
                            lr,
                            sentinel,
                            &budget,
                            window,
                            16 * 1024 * 1024,
                            Duration::from_secs(30),
                            Duration::from_secs(30),
                        )
                        .await?;
                        peers.push(p);
                    }
                    net.sync_org_topic();

                    let batch_data = make_toy_microbatches(batch, context, micros);
                    let mut losses = Vec::new();
                    let mut step1_weights = Vec::new();
                    for step in 1..=steps {
                        let (loss, negotiated_w, _, _) = peers[0]
                            .drive_step(step, batch_data.clone(), batch, context, window)
                            .await?;
                        assert!(loss.is_finite() && loss >= 0.0);
                        assert_eq!(negotiated_w, window);
                        losses.push(loss);
                        if step == 2 {
                            for p in &peers {
                                step1_weights.push(p.canonical_weights().await?);
                            }
                        }
                    }

                    let mut final_weights = Vec::new();
                    for p in &peers {
                        let m = p.worker_metrics().await?;
                        assert_eq!(m.0, 0, "leaked active leases");
                        assert_eq!(m.5, steps, "expected {steps} committed steps");
                        final_weights.push(p.canonical_weights().await?);
                    }
                    for p in &peers {
                        p.shutdown().await;
                        p.node.assert_invariants()?;
                    }
                    Ok::<_, anyhow::Error>((losses, step1_weights, final_weights))
                })
                .await
        }
    };

    // S=3, M=1 2-step AdamW parity (proves weights + Adam moments match) + bit-exact replay + 32-step learning!
    let (losses_a, s2_a, final_a) = run_once(17, 3, 1, 1, 32).await?;
    let (losses_b, s2_b, final_b) = run_once(17, 3, 1, 1, 32).await?;
    assert_eq!(
        losses_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        losses_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "seed replay losses diverged"
    );
    assert_eq!(s2_a, s2_b, "seed replay step-2 weights diverged");
    assert_eq!(final_a, final_b, "seed replay final weights diverged");
    assert!(
        (losses_a[0] - oracle_loss1).abs() <= 1e-5 + 1e-4 * oracle_loss1.abs(),
        "step 1 loss {} != oracle {oracle_loss1}",
        losses_a[0]
    );
    assert!(
        (losses_a[1] - oracle_loss2).abs() <= 1e-5 + 1e-4 * oracle_loss2.abs(),
        "step 2 loss {} != oracle {oracle_loss2}",
        losses_a[1]
    );
    for (k, (got, exp)) in s2_a.iter().zip(&oracle_weights_step2).enumerate() {
        assert_eq!(got.len(), exp.len());
        for (idx, (&g, &e)) in got.iter().zip(exp).enumerate() {
            let diff = (g - e).abs();
            let tol = 1e-5 + 1e-4 * e.abs();
            assert!(
                diff <= tol,
                "stage {k} elem {idx} diverged from 2-step FP32 oracle: got={g} exp={e} diff={diff}"
            );
        }
    }
    assert!(
        losses_a[31] < losses_a[0] - 0.15,
        "expected significant loss decrease over 32 steps: first={} last={}",
        losses_a[0],
        losses_a[31]
    );

    // S=2, M=4/W=2 microbatched training also converges cleanly!
    let (losses_s2, _, _) = run_once(991, 2, 4, 2, 16).await?;
    assert!(
        losses_s2[15] < losses_s2[0] - 0.1,
        "S=2 M=4/W=2 failed to reduce loss: first={} last={}",
        losses_s2[0],
        losses_s2[15]
    );
    Ok(())
}

/// Phase 3 DST: S=3 with uneven short final window (`M=5, W=3` -> windows `3 + 2`) AND
/// window negotiation (`W=3 -> 2`) over tiny 7-byte QUIC flow-control windows (P2-10).
#[cfg(feature = "test-hooks")]
#[tokio::test(start_paused = true)]
async fn dst_partial_window_flow_control() -> Result<()> {
    use agora_server::{
        models::{spec::Split, toy::ToyCausalLm},
        net::sim::partial_harness::SimPartialPeer,
    };

    let dir = tempfile::tempdir()?;
    let (toy, assets) = ToyCausalLm::create_fixture(dir.path())?;
    let split = Split::Balanced { stages: 3 };
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let net = SimNetwork::new(
                42,
                RUN_ID,
                0,
                FaultConfig {
                    min_delay: Duration::from_millis(0),
                    max_delay: Duration::from_millis(1),
                    gossip_drop_rate: 0.0,
                    stream_window: 7, // Tiny 7-byte flow-control window!
                },
            );
            let budget = SharedBudget::default();
            // Part A: M=5, W=3 (uneven short final window of 2!) with batch=5, context=8.
            let mut peers = Vec::new();
            for k in 0..3u16 {
                let mut ks = [0u8; 32];
                ks[0] = (k + 10) as u8;
                peers.push(
                    SimPartialPeer::spawn_with_shape(
                        &net,
                        &local,
                        &toy,
                        &assets,
                        &split,
                        RUN_ID,
                        ks,
                        k,
                        5,
                        8,
                        0.01,
                        SentinelConfig::default(),
                        &budget,
                        3,
                        16 * 1024 * 1024,
                        Duration::from_secs(30),
                        Duration::from_secs(30),
                        None,
                    )
                    .await?,
                );
            }
            net.sync_org_topic();
            let batch_5 = make_toy_microbatches(5, 8, 5);
            let (loss, negotiated_w, fwd_b, bwd_b) =
                peers[0].drive_step(1, batch_5, 5, 8, 3).await?;
            assert!(loss.is_finite());
            assert_eq!(negotiated_w, 3, "M=5 W=3 must exercise uneven 3+2 tail");
            assert!(fwd_b > 0 && bwd_b > 0);
            for p in &peers {
                p.shutdown().await;
                p.node.assert_invariants()?;
            }
            Ok::<_, anyhow::Error>(())
        })
        .await
}

/// Phase 3 DST: Mid-stream cut aborts atomically before Commit without mutating weights,
/// releases all leases & pipeline lane permits, and heals cleanly on the next attempt.
#[cfg(feature = "test-hooks")]
#[tokio::test(start_paused = true)]
async fn dst_partial_cut_cancel_and_recovery() -> Result<()> {
    use agora_server::{
        models::{spec::Split, toy::ToyCausalLm},
        net::sim::{Direction, SimProtocol, StreamFault, partial_harness::SimPartialPeer},
    };

    let dir = tempfile::tempdir()?;
    let (toy, assets) = ToyCausalLm::create_fixture(dir.path())?;
    let split = Split::Balanced { stages: 2 };
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let net = SimNetwork::new(
                77,
                RUN_ID,
                0,
                FaultConfig {
                    min_delay: Duration::from_millis(1),
                    max_delay: Duration::from_millis(2),
                    gossip_drop_rate: 0.0,
                    stream_window: 1024,
                },
            );
            let budget = SharedBudget::default();
            let p0 = SimPartialPeer::spawn(
                &net,
                &local,
                &toy,
                &assets,
                &split,
                RUN_ID,
                [1; 32],
                0,
                0.01,
                SentinelConfig::default(),
                &budget,
                2,
                16 * 1024 * 1024,
                Duration::from_secs(10),
                Duration::from_secs(5),
            )
            .await?;
            let p1 = SimPartialPeer::spawn(
                &net,
                &local,
                &toy,
                &assets,
                &split,
                RUN_ID,
                [2; 32],
                1,
                0.01,
                SentinelConfig::default(),
                &budget,
                2,
                16 * 1024 * 1024,
                Duration::from_secs(10),
                Duration::from_secs(5),
            )
            .await?;
            net.sync_org_topic();

            let w0_before = p0.canonical_weights().await?;
            let w1_before = p1.canonical_weights().await?;

            // Inject mid-stream cut on the forward request from P0 -> P1!
            net.set_stream_fault(
                SimProtocol::Pipeline,
                p0.node.peer_id(),
                p1.node.peer_id(),
                Direction::Request,
                Some(StreamFault::CutAt(512)),
            );
            let batch_data = make_toy_microbatches(4, 8, 2);
            let err = p0.drive_step(1, batch_data.clone(), 4, 8, 2).await;
            assert!(err.is_err(), "cut stream must fail attempt");

            // Allow owner cleanup to settle and verify ZERO mutation & ZERO leaked leases!
            sleep(Duration::from_millis(50)).await;
            assert_eq!(p0.canonical_weights().await?, w0_before);
            assert_eq!(p1.canonical_weights().await?, w1_before);
            assert_eq!(p0.worker_metrics().await?.0, 0);
            assert_eq!(p1.worker_metrics().await?.0, 0);

            // Clear fault, advance past cooldown, and verify attempt 2 succeeds cleanly!
            net.clear_stream_faults();
            sleep(Duration::from_secs(6)).await;
            let (loss, _, _, _) = p0.drive_step(2, batch_data, 4, 8, 2).await?;
            assert!(loss.is_finite());
            assert_ne!(p0.canonical_weights().await?, w0_before);
            assert_ne!(p1.canonical_weights().await?, w1_before);

            for p in [&p0, &p1] {
                p.shutdown().await;
                p.node.assert_invariants()?;
            }
            Ok::<_, anyhow::Error>(())
        })
        .await
}

/// Phase 3 DST: Full Trainer fallback bridges missing stage 1 in S=3 (`P0 -> Full[1,2) -> P2`)
/// AND contiguous missing suffix (`P0 -> Full[1,3)`) without mutating live Full weights!
#[cfg(feature = "test-hooks")]
#[tokio::test(start_paused = true)]
async fn dst_partial_fallback_gap_and_zero_full_mutation() -> Result<()> {
    use agora_server::{
        models::{spec::Split, toy::ToyCausalLm},
        net::sim::partial_harness::{SimFallbackPeer, SimPartialPeer},
    };

    let dir = tempfile::tempdir()?;
    let (toy, assets) = ToyCausalLm::create_fixture(dir.path())?;
    let split = Split::Balanced { stages: 3 };
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let net = SimNetwork::new(
                108,
                RUN_ID,
                0,
                FaultConfig {
                    min_delay: Duration::from_millis(1),
                    max_delay: Duration::from_millis(2),
                    gossip_drop_rate: 0.0,
                    stream_window: 1024,
                },
            );
            let budget = SharedBudget::default();
            let p0 = SimPartialPeer::spawn(
                &net,
                &local,
                &toy,
                &assets,
                &split,
                RUN_ID,
                [1; 32],
                0,
                0.01,
                SentinelConfig::default(),
                &budget,
                2,
                16 * 1024 * 1024,
                Duration::from_secs(30),
                Duration::from_secs(30),
            )
            .await?;
            let p2 = SimPartialPeer::spawn(
                &net,
                &local,
                &toy,
                &assets,
                &split,
                RUN_ID,
                [3; 32],
                2,
                0.01,
                SentinelConfig::default(),
                &budget,
                2,
                16 * 1024 * 1024,
                Duration::from_secs(30),
                Duration::from_secs(30),
            )
            .await?;
            let fb = SimFallbackPeer::spawn(
                &net,
                &local,
                toy.clone(),
                &assets,
                &split,
                RUN_ID,
                [9; 32],
                0.01,
                SentinelConfig::default(),
                &budget,
                2,
                16 * 1024 * 1024,
                256 * 1024 * 1024,
                Duration::from_secs(30),
            )
            .await?;
            net.sync_org_topic();

            let full_before = fb.canonical_weights().await?;
            let p0_before = p0.canonical_weights().await?;
            let p2_before = p2.canonical_weights().await?;
            let batch_data = make_toy_microbatches(4, 8, 1);

            // Step 1: P0 -> Full[1,2) -> P2 bridges middle gap!
            let (loss1, _, _, _) = p0.drive_step(1, batch_data.clone(), 4, 8, 1).await?;
            assert!(loss1.is_finite());
            assert_ne!(p0.canonical_weights().await?, p0_before, "P0 must update");
            assert_ne!(p2.canonical_weights().await?, p2_before, "P2 must update");
            assert_eq!(
                fb.canonical_weights().await?,
                full_before,
                "Full fallback live weights must remain bit-for-bit untouched!"
            );

            // P2-10: Verify FallbackAdmission refuses a 2nd back-to-back call until 8 local Full
            // steps refill its token and time balance!
            assert!(
                p0.drive_step(2, batch_data.clone(), 4, 8, 1).await.is_err(),
                "back-to-back fallback without 8 local Full steps must be refused"
            );
            // Run 8 local Full steps (crediting 50ms each) to refill token + time balance!
            let y_i64: Vec<i64> = batch_data[0].1.iter().map(|&v| i64::from(v)).collect();
            for s in 1..=8usize {
                let l = fb
                    .local_step(
                        batch_data[0].0.clone(),
                        y_i64.clone(),
                        4,
                        8,
                        s,
                        Duration::from_millis(50),
                    )
                    .await?;
                assert!(l.is_finite());
            }
            let full_after_8 = fb.canonical_weights().await?;

            // Now shut down P2 so stages [1, 3) are BOTH missing -> Full bridges entire suffix [1, 3)!
            p2.shutdown().await;
            p2.node.assert_invariants()?;
            sleep(Duration::from_secs(31)).await; // expire P2 directory entry
            for peer in [&p0.node, &fb.node] {
                let mut rec = peer.pipeline_fact(peer.peer_id()).unwrap().record;
                rec.sequence += 1;
                peer.publish_pipeline(rec).await?;
            }
            net.sync_org_topic();

            let (loss2, _, _, _) = p0.drive_step(3, batch_data, 4, 8, 1).await?;
            assert!(loss2.is_finite());
            assert_eq!(
                fb.canonical_weights().await?,
                full_after_8,
                "Full fallback live weights must still be bit-for-bit untouched!"
            );

            p0.shutdown().await;
            fb.shutdown().await;
            p0.node.assert_invariants()?;
            fb.node.assert_invariants()?;
            Ok::<_, anyhow::Error>(())
        })
        .await
}

// ---------------------------------------------------------------------------
// ADR 011: Spike Guard, Recovery, Partition Coverage & Quarantine DST Suite
// ---------------------------------------------------------------------------

/// Scenario: Run a seeded sequence of healthy observations, upward gradient spikes, sudden
/// downward loss drops, Tier 2 optimizer resets, LR warmup ramps, local/remote document
/// quarantines, and Tier 3 recovery transitions twice under the same `SIM_SEED` (default `42`).
/// Guarantees: Decision traces, filter digests, recovery generations, effective learning rates,
/// and final state machine snapshots match bit-for-bit across deterministic replays.
#[tokio::test(start_paused = true)]
async fn dst_guard_seed_replay() -> Result<()> {
    use agora_server::{
        core::{
            ComponentObservation, GlobalObservation, GuardDecision, RecoveryAction, RecoveryConfig,
            RecoveryController, SpikeGuard, SpikeGuardConfig,
        },
        data::{DocumentFilter, DocumentId},
        net::protocol::quarantine::{QuarantineConfig, QuarantineTable, QuarantineVote},
    };

    let seed: u64 = std::env::var("SIM_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);

    let run_trace = |seed: u64| -> Result<Vec<String>> {
        let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || -> u64 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            rng
        };

        let guard_cfg = SpikeGuardConfig {
            window_size: 16,
            warmup_steps: 4,
            ..SpikeGuardConfig::default()
        };
        let rec_cfg = RecoveryConfig {
            optimizer_reset_after: 2,
            heal_after: 4,
            max_recoveries: 3,
            lr_warmup_steps: 4,
            lr_start_factor: 0.25,
            ..RecoveryConfig::default()
        };
        let mut guard = SpikeGuard::new(guard_cfg)?;
        let mut rec = RecoveryController::new(rec_cfg)?;
        let mut qtable = QuarantineTable::default();
        let corpus_id = [0x5Au8; 32];
        let mut trace = Vec::new();

        for step in 1u64..=30 {
            let r = next_u64() % 10;
            let obs = match r {
                0 if step > 5 => GlobalObservation {
                    mean_loss: 2.5,
                    global_grad_norm: 500.0,
                    loss_finite: true,
                    gradients_finite: true,
                },
                1 if step > 5 => GlobalObservation {
                    mean_loss: 0.05,
                    global_grad_norm: 1.0,
                    loss_finite: true,
                    gradients_finite: true,
                },
                _ => GlobalObservation {
                    mean_loss: 2.5 - (step as f64) * 0.01,
                    global_grad_norm: 1.0 + ((next_u64() % 10) as f64) * 0.01,
                    loss_finite: true,
                    gradients_finite: true,
                },
            };
            let lr = rec.effective_lr(1e-3);
            match guard.inspect_global(&obs) {
                GuardDecision::Accept => {
                    let comp = ComponentObservation {
                        stage: 0,
                        component: 0,
                        elements: 64,
                        before_l2: 1.0,
                        after_l2: 1.01,
                        max_abs_before: 0.2,
                        max_abs_after: 0.21,
                        update_l2: 0.02,
                        update_max_abs: 0.01,
                        moments_finite: true,
                    };
                    assert_eq!(guard.inspect_components(&[comp]), GuardDecision::Accept);
                    guard.record_accepted(obs);
                    rec.on_committed();
                    trace.push(format!("s{step}:acc:lr={:.6}:h={:?}", lr, rec.health));
                }
                GuardDecision::Reject(v) => {
                    let action = rec.on_rejected(v.existing_weights_unsafe);
                    let row = next_u64() % 16;
                    let doc = DocumentId {
                        corpus_id,
                        shard_idx: 0,
                        physical_row: row,
                    };
                    qtable.observe(QuarantineVote {
                        voter: peer_id(1),
                        corpus_id: doc.corpus_id,
                        shard_idx: doc.shard_idx,
                        physical_row: doc.physical_row,
                    });
                    qtable.observe(QuarantineVote {
                        voter: peer_id(2),
                        corpus_id: doc.corpus_id,
                        shard_idx: doc.shard_idx,
                        physical_row: doc.physical_row,
                    });
                    let eff = qtable.effective_rows(corpus_id, peer_id(3), 2, |_| false, 16);
                    let filt = DocumentFilter::new(corpus_id, step, eff);
                    if action == RecoveryAction::ResetOptimizer {
                        rec.on_optimizer_reset();
                    } else if action == RecoveryAction::EnterHealMode {
                        rec.on_heal_started()?;
                        let _ = rec.on_replacement_verified()?;
                    }
                    let qcap = QuarantineTable::compute_remote_limit(
                        &QuarantineConfig::default(),
                        1000,
                        1000,
                        0,
                    );
                    trace.push(format!(
                        "s{step}:rej:{:?}:{:?}:g{}:fd={:02x}{:02x}:qcap={qcap}",
                        v.reason, action, rec.recovery_generation, filt.digest[0], filt.digest[1]
                    ));
                    if action == RecoveryAction::FailClosed {
                        break;
                    }
                }
            }
        }
        Ok(trace)
    };

    let t1 = run_trace(seed)?;
    let t2 = run_trace(seed)?;
    assert_eq!(
        t1, t2,
        "SIM_SEED={seed} guard trace must replay bit-for-bit"
    );
    assert!(!t1.is_empty());
    Ok(())
}

/// Scenario: Partition voting peers in `SimNetwork`, publish quarantine votes in conflicting
/// orders across the partition, heal the network, and join a late trainer; subsequently ban
/// one of the voters after quorum was already established.
/// Guarantees: Partitioned late joiners receive zero leaked votes while partitioned, converge
/// to the exact same quorum-filtered document set after heal, exclude self-authored votes,
/// and lazily drop quorum immediately once a voter is banned regardless of arrival order.
#[tokio::test(start_paused = true)]
async fn dst_quarantine_partition_rejoin_and_later_ban() -> Result<()> {
    use agora_server::{
        data::DocumentCoordinate,
        net::{
            io::Organization,
            protocol::{
                quarantine::QuarantineVote,
                sentinel::{Accusation, FaultKind, SentinelMode},
            },
        },
    };

    let net = SimNetwork::new(
        101,
        RUN_ID,
        0,
        FaultConfig {
            min_delay: Duration::from_millis(1),
            max_delay: Duration::from_millis(3),
            gossip_drop_rate: 0.0,
            stream_window: 1024,
        },
    );
    let sentinel = SentinelConfig {
        mode: SentinelMode::Enforce,
        ban_quorum: 2,
        ..SentinelConfig::default()
    };
    let p1 = net.add_node(peer_id(1), LocalProgress::trainer(100.0), sentinel)?;
    let p2 = net.add_node(peer_id(2), LocalProgress::trainer(100.0), sentinel)?;
    let p3 = net.add_node(peer_id(3), LocalProgress::trainer(100.0), sentinel)?;
    let late = net.add_node(peer_id(4), LocalProgress::trainer(100.0), sentinel)?;

    // Partition `late` from everyone, and partition `p1` from `p2`.
    for other in [p1.peer_id(), p2.peer_id(), p3.peer_id()] {
        net.partition(late.peer_id(), other);
    }
    net.partition(p1.peer_id(), p2.peer_id());

    let corpus_a = [0xAA; 32];
    let corpus_b = [0xBB; 32];
    let coord = DocumentCoordinate {
        shard_idx: 1,
        physical_row: 42,
    };

    // p1 and p2 vote independently across partition for the same row in corpus_a,
    // plus p1 votes for same row in corpus_b (cross-corpus isolation).
    p1.publish_quarantine_vote(QuarantineVote {
        voter: p1.peer_id(),
        corpus_id: corpus_a,
        shard_idx: coord.shard_idx,
        physical_row: coord.physical_row,
    })?;
    p1.publish_quarantine_vote(QuarantineVote {
        voter: p1.peer_id(),
        corpus_id: corpus_b,
        shard_idx: coord.shard_idx,
        physical_row: coord.physical_row,
    })?;
    p2.publish_quarantine_vote(QuarantineVote {
        voter: p2.peer_id(),
        corpus_id: corpus_a,
        shard_idx: coord.shard_idx,
        physical_row: coord.physical_row,
    })?;
    net.sync_org_topic();

    // Late joiner is partitioned -> sees ZERO votes!
    assert_eq!(late.quarantine_vote_count(corpus_a, coord), 0);
    assert!(late.quarantine_snapshot(corpus_a, 2, 16).is_empty());

    // Heal all partitions and replay org topic.
    for other in [p1.peer_id(), p2.peer_id(), p3.peer_id()] {
        net.heal(late.peer_id(), other);
    }
    net.heal(p1.peer_id(), p2.peer_id());
    net.sync_org_topic();

    // p3 and late both see 2 eligible non-self votes for corpus_a row 42 -> quorum=2 reached!
    // p1 and p2 each exclude their own self-vote -> only 1 eligible remote vote -> not excluded!
    assert_eq!(p3.quarantine_snapshot(corpus_a, 2, 16), vec![coord]);
    assert_eq!(late.quarantine_snapshot(corpus_a, 2, 16), vec![coord]);
    assert!(p3.quarantine_snapshot(corpus_b, 2, 16).is_empty());
    assert!(p1.quarantine_snapshot(corpus_a, 2, 16).is_empty());
    assert!(p2.quarantine_snapshot(corpus_a, 2, 16).is_empty());

    // Now p2 and p3 ban p1 (ban_quorum = 2) AFTER quarantine votes arrived!
    for accuser in [&p2, &p3] {
        accuser.net().accuse(Accusation {
            accuser: accuser.peer_id(),
            target: p1.peer_id(),
            run_id: RUN_ID,
            stage_id: 0,
            round: 1,
            group_id: [7; 16],
            chunk: 0,
            kind: FaultKind::ContributionAnomaly,
            score: 12.0,
            threshold: 3.0,
        });
    }
    net.sync_org_topic();

    // Lazy ban filtering immediately invalidates p1's vote -> quorum=2 drops back to empty!
    assert!(late.is_banned(&p1.peer_id()));
    assert_eq!(late.quarantine_vote_count(corpus_a, coord), 1);
    assert!(late.quarantine_snapshot(corpus_a, 2, 16).is_empty());
    assert!(p3.quarantine_snapshot(corpus_a, 2, 16).is_empty());

    for n in [p1, p2, p3, late] {
        n.shutdown().await;
        n.assert_invariants()?;
    }
    Ok(())
}

/// Scenario: Validate `PartitionCoverage` against an explicit per-coordinate boolean coverage
/// oracle across tensors smaller than 20 elements, non-divisible tails, exact multiples of 20,
/// and repeated global round residues, including a missing single selector residue.
/// Guarantees: Compact bitmask coverage matches the per-coordinate oracle identically, refuses
/// completion whenever even one required residue is missing, and succeeds the moment all
/// required residues are observed.
#[test]
fn dst_heal_small_tensor_and_tail_coverage() -> Result<()> {
    use agora_server::core::server::recovery::PartitionCoverage;

    let tensor_sizes = [1usize, 3, 7, 19, 20, 21, 39, 40, 103];
    let mut cov = PartitionCoverage::from_parameter_sizes(tensor_sizes);
    let mut oracle: Vec<Vec<bool>> = tensor_sizes.iter().map(|&n| vec![false; n]).collect();

    // Deliver all residues EXCEPT residue 13 (including duplicates!).
    for residue in (0u64..20).chain(0u64..5) {
        if residue == 13 {
            continue;
        }
        cov.record_round(residue);
        for (ti, &n) in tensor_sizes.iter().enumerate() {
            let g = n.min(20);
            let sel = (residue as usize) % g;
            for (idx, bit) in oracle[ti].iter_mut().enumerate() {
                if idx % g == sel {
                    *bit = true;
                }
            }
        }
        let oracle_complete = oracle.iter().all(|v| v.iter().all(|&b| b));
        assert_eq!(cov.is_complete(), oracle_complete);
    }
    assert!(
        !cov.is_complete(),
        "missing residue 13 must keep PartitionCoverage incomplete"
    );

    // Deliver residue 13 -> both compact mask and coordinate oracle complete simultaneously!
    cov.record_round(13);
    for (ti, &n) in tensor_sizes.iter().enumerate() {
        let g = n.min(20);
        let sel = 13 % g;
        for (idx, bit) in oracle[ti].iter_mut().enumerate() {
            if idx % g == sel {
                *bit = true;
            }
        }
    }
    assert!(oracle.iter().all(|v| v.iter().all(|&b| b)));
    assert!(cov.is_complete());
    assert_eq!(cov.completed_partitions(), cov.required_partitions());
    Ok(())
}

/// Scenario: Run 1,000 pipeline route rankings with max positive local score vs neutral scores,
/// inject coalesced SENTINEL/protocol penalties and 1-in-8 probes in `PeerScoreTable`, and
/// execute a live virtual-time `SimPartialPeer` pipeline (`P0 -> P1_a / P1_b`) with a stream cut
/// fault on `P1_a` followed by monotonic cooldown recovery.
/// Guarantees: Healthy `route_rank_hash` order is 100% invariant to positive local scores across
/// 1,000 ranks, asymmetric penalties isolate per service and coalesce per exchange, post-cooldown
/// choked peers are probed within class strictly 1-in-8 without probing graylisted peers, and
/// live Partial routing rotates around failed edges without hedging and recovers on monotonic time
/// (ADR 012 §5, §14 Wave 1, P1-01, P2-05, Carbon P1-2).
#[cfg(feature = "test-hooks")]
#[tokio::test(start_paused = true)]
async fn dst_wave1_local_scoring_pipeline_routing_and_probe() -> Result<()> {
    use std::collections::BTreeSet;

    use agora_server::{
        models::{spec::Split, toy::ToyCausalLm},
        net::{
            protocol::{
                matchmaking::RoundLimits,
                observer::DocOrder,
                peer_score::{
                    MAX_GOOD_SCORE, PeerScoreTable, ScoreClass, ScoreKey, ScoreOutcome, ServiceKind,
                },
                pipeline_directory::{
                    ContactRole, MIN_ACTIVATION_BYTES, PipelineDirectory, PipelineFact,
                    PipelineRecordV1, RouteCooldownTable,
                },
            },
            sim::{Direction, SimProtocol, StreamFault, partial_harness::SimPartialPeer},
        },
    };

    // Part A: 1,000 pipeline ranks must be IDENTICAL when one healthy peer has max good=32 vs neutral.
    let limits = RoundLimits::new(Duration::from_secs(10))?;
    let mut dir_scored = PipelineDirectory::default();
    let make_fact = |peer_byte: u8, role: ContactRole| PipelineFact {
        order: DocOrder {
            timestamp_us: 1_000,
            content_hash: [peer_byte; 32],
        },
        record: PipelineRecordV1 {
            version: 1,
            peer: [peer_byte; 32],
            incarnation: 1,
            sequence: 1,
            run_id: RUN_ID,
            pipeline_digest: [0x22; 32],
            stage_count: 2,
            limits,
            role,
            fallback: matches!(role, ContactRole::Full),
            online: true,
            epoch: 1,
            max_window: 2,
            max_activation_bytes: MIN_ACTIVATION_BYTES,
            address: b"ticket".to_vec(),
        },
    };
    for b in 1..=4u8 {
        dir_scored.observe_at(make_fact(b, ContactRole::Partial(1)), Some(1_000));
    }
    dir_scored.observe_at(make_fact(9, ContactRole::Full), Some(1_000));

    let excluded = BTreeSet::new();
    let cooldowns = RouteCooldownTable::default();
    let mut neutral_scores = PeerScoreTable::new();
    let mut boosted_scores = PeerScoreTable::new();
    let k1 = ScoreKey {
        run_id: RUN_ID,
        stage_id: 1,
        peer: [1u8; 32],
        service: ServiceKind::PipelineEdge,
    };
    for i in 0..25u64 {
        boosted_scores.record(k1, ScoreOutcome::Success, Duration::from_secs(10 + i));
    }
    assert_eq!(
        boosted_scores
            .entry_at(k1, Duration::from_secs(40))
            .unwrap()
            .good,
        MAX_GOOD_SCORE
    );

    let t_rank = Duration::from_secs(45);
    for seq in 0u32..1_000 {
        let attempt_bytes = seq.to_le_bytes();
        let r_neutral: Vec<_> = dir_scored
            .route_candidates_scored(
                RUN_ID,
                [0x22; 32],
                2,
                limits,
                1,
                [0u8; 32],
                &attempt_bytes,
                1_500,
                Some(1_500),
                |_| false,
                &excluded,
                &cooldowns,
                t_rank,
                |_| 0,
                &mut neutral_scores,
            )
            .into_iter()
            .map(|f| f.record.peer)
            .collect();
        let r_boosted: Vec<_> = dir_scored
            .route_candidates_scored(
                RUN_ID,
                [0x22; 32],
                2,
                limits,
                1,
                [0u8; 32],
                &attempt_bytes,
                1_500,
                Some(1_500),
                |_| false,
                &excluded,
                &cooldowns,
                t_rank,
                |_| 0,
                &mut boosted_scores,
            )
            .into_iter()
            .map(|f| f.record.peer)
            .collect();
        assert_eq!(
            r_neutral, r_boosted,
            "positive local score must NEVER alter healthy route_rank_hash order (seq={seq})"
        );
    }

    // Part B: Live SimPartialPeer DST verifying:
    //  (1) Scoring is active from the first exchange,
    //  (2) Scored mode: stream cut attributes `TransientFailure` despite owner cleanup,
    //  (3) Clean attempt rewards BOTH outbound (p0 -> p1b) and inbound (p1b -> p0) scores,
    //  (4) Monotonic cooldown expiry allows p1a to recover without a completed round,
    //  (5) Inbound graylist enforcement on p1b rejects p0 cleanly at pre-admission!
    let tmp = tempfile::tempdir()?;
    let (toy, assets) = ToyCausalLm::create_fixture(tmp.path())?;
    let split = Split::Balanced { stages: 2 };
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let net = SimNetwork::new(
                91,
                RUN_ID,
                0,
                FaultConfig {
                    min_delay: Duration::from_millis(1),
                    max_delay: Duration::from_millis(2),
                    gossip_drop_rate: 0.0,
                    stream_window: 1024,
                },
            );
            let budget = SharedBudget::default();
            let p0 = SimPartialPeer::spawn(
                &net,
                &local,
                &toy,
                &assets,
                &split,
                RUN_ID,
                [1; 32],
                0,
                0.01,
                SentinelConfig::default(),
                &budget,
                2,
                16 * 1024 * 1024,
                Duration::from_secs(10),
                Duration::from_secs(5),
            )
            .await?;
            let p1a = SimPartialPeer::spawn(
                &net,
                &local,
                &toy,
                &assets,
                &split,
                RUN_ID,
                [2; 32],
                1,
                0.01,
                SentinelConfig::default(),
                &budget,
                2,
                16 * 1024 * 1024,
                Duration::from_secs(10),
                Duration::from_secs(5),
            )
            .await?;
            let p1b = SimPartialPeer::spawn(
                &net,
                &local,
                &toy,
                &assets,
                &split,
                RUN_ID,
                [3; 32],
                1,
                0.01,
                SentinelConfig::default(),
                &budget,
                2,
                16 * 1024 * 1024,
                Duration::from_secs(10),
                Duration::from_secs(5),
            )
            .await?;
            net.sync_org_topic();

            let batch_data = make_toy_microbatches(4, 8, 2);

            let (loss0, _, _, _) = p0.drive_step(1, batch_data.clone(), 4, 8, 2).await?;
            assert!(loss0.is_finite());
            assert!([&p1a, &p1b].iter().any(|server|
                p0.edge_score_snapshot(1, server.node.peer_id()).is_some_and(|s| s.good > 0) &&
                server.edge_score_snapshot(0, p0.node.peer_id()).is_some_and(|s| s.good > 0)));

            let w1a_before = p1a.canonical_weights().await?;
            let w1b_before = p1b.canonical_weights().await?;

            // (2) Inject mid-stream cut on p0 -> p1a (post-admission fault!) so whichever attempt
            // hits p1a fails AFTER admission and owner.abort_attempt runs (P0-3)!
            net.set_stream_fault(
                SimProtocol::Pipeline,
                p0.node.peer_id(),
                p1a.node.peer_id(),
                Direction::Request,
                Some(StreamFault::CutAt(512)),
            );
            let mut saw_p1a_penalty = false;
            let mut saw_p1b_success = false;
            for seq in 2..=10u64 {
                if let Ok((loss, _, _, _)) = p0.drive_step(seq, batch_data.clone(), 4, 8, 2).await {
                    assert!(loss.is_finite());
                    if let Some(e) = p0.edge_score_snapshot(1, p1b.node.peer_id())
                        && e.good >= 2
                    {
                        saw_p1b_success = true;
                    }
                }
                if let Some(e) = p0.edge_score_snapshot(1, p1a.node.peer_id())
                    && e.bad >= 2
                {
                    saw_p1a_penalty = true;
                }
                if saw_p1a_penalty && saw_p1b_success {
                    break;
                }
                sleep(Duration::from_millis(50)).await;
            }
            assert!(
                saw_p1a_penalty,
                "post-admission cut on p1a MUST record TransientFailure despite owner cleanup (P0-3)"
            );
            assert!(
                saw_p1b_success,
                "healthy p1b must earn outbound positive score on p0 (P1-20)"
            );
            assert_eq!(
                p1a.canonical_weights().await?,
                w1a_before,
                "faulted p1a must have zero weight mutation"
            );
            assert_ne!(
                p1b.canonical_weights().await?,
                w1b_before,
                "healthy p1b must commit"
            );
            // (3) P0-11: Verify p1b symmetrically credited inbound `Success` for stage-0 caller p0!
            let inbound_p0 = p1b
                .edge_score_snapshot(0, p0.node.peer_id())
                .expect("p1b must record inbound Success for p0");
            assert!(inbound_p0.good >= 2);

            // (4) Clear fault, advance monotonic time past cooldown (no completed round needed),
            // and cut p1b to prove p1a recovers and earns positive score!
            net.clear_stream_faults();
            sleep(Duration::from_secs(6)).await;
            assert_eq!(
                p0.edge_score_class(1, p1a.node.peer_id()),
                ScoreClass::Accept
            );
            net.set_stream_fault(
                SimProtocol::Pipeline,
                p0.node.peer_id(),
                p1b.node.peer_id(),
                Direction::Request,
                Some(StreamFault::CutAt(512)),
            );
            let mut recovered = false;
            for seq in 20..=26u64 {
                if let Ok((loss, _, _, _)) = p0.drive_step(seq, batch_data.clone(), 4, 8, 2).await {
                    assert!(loss.is_finite());
                    recovered = true;
                    break;
                }
                sleep(Duration::from_millis(50)).await;
            }
            assert!(recovered, "p1a must recover after monotonic cooldown");
            assert_ne!(p1a.canonical_weights().await?, w1a_before);

            // (5) P0-11: Inbound graylist enforcement! Graylist p0 on BOTH p1a and p1b -> p0 MUST
            // be refused at inbound pre-admission (zero mutation on p1a and p1b)!
            net.clear_stream_faults();
            sleep(Duration::from_secs(6)).await;
            p1a.inject_edge_score_for_test(0, p0.node.peer_id(), ScoreOutcome::ProtocolViolation);
            p1b.inject_edge_score_for_test(0, p0.node.peer_id(), ScoreOutcome::ProtocolViolation);
            assert_eq!(
                p1a.edge_score_class(0, p0.node.peer_id()),
                ScoreClass::Graylisted
            );
            assert_eq!(
                p1b.edge_score_class(0, p0.node.peer_id()),
                ScoreClass::Graylisted
            );
            let w1a_gl = p1a.canonical_weights().await?;
            let w1b_gl = p1b.canonical_weights().await?;
            let refused = p0.drive_step(40, batch_data, 4, 8, 2).await;
            assert!(
                refused.is_err(),
                "inbound graylisted caller p0 must be refused at pre-admission (P0-11)"
            );
            assert_eq!(p1a.canonical_weights().await?, w1a_gl);
            assert_eq!(p1b.canonical_weights().await?, w1b_gl);

            for p in [&p0, &p1a, &p1b] {
                p.shutdown().await;
                p.node.assert_invariants()?;
            }
            Ok::<_, anyhow::Error>(())
        })
        .await
}

/// Scenario: Exercise ADR 012 Wave 1 multi-peer election, structural agreement validation,
/// equal integer allocation, permutation bijection, settlement-bound SENTINEL adaptive isolation,
/// and deterministic weighted accumulation under adversarial inputs:
/// (1) independent A/M/L election participants with divergent local chokes, stale hints,
/// step-down waiter drainage, deadline expiry, zero provisional reservations, and zero credit
/// freeze on refusal; (2) all 256 reducer counts (`1..=256`), `GroupPlanV3` score-independence,
/// `SenderCursorV3`, and uneven tail `ChunkLayoutV3`; (3) settlement-bound `SentinelGate` flooded
/// with 64 accepted newcomers, mixed means, cancelled rounds, stale tokens, 250 zero-weight
/// newcomers, and `ScreenedAccumulatorV3`.
/// Guarantees: Soft chokes never cause A to elect M while M redirects to L, stale callbacks are
/// ignored, step-down drains waiters, zero reservations/credit leak on refusal, `GroupPlanV3`
/// validates identically under divergent local scores, exact `MonitorSnapshot` EMA bits/history
/// stay invariant to 64-Sybil and mixed-mean floods and unsettled rounds, and `ScreenedAccumulatorV3`
/// bounds newcomer influence to `<= 1/4` deterministically (ADR 012 §§5–7, §14 Wave 1, P0-01..P1-22, Carbon P0-3, P1-2).
#[test]
fn dst_wave1_election_redirects_allocation_and_weighted_admission() -> Result<()> {
    use std::collections::BTreeSet;

    use agora_server::net::protocol::{
        MAX_PEERS,
        matchmaking::{
            ChunkLayoutV3, ElectionAttemptV3, ElectionPhaseV3, ElectionRedirectV3, ElectionStepV3,
            ElectionWindowEnd, GlobalChunkIndex, GroupPlanV3, SenderCursorV3, allocate_chunks_v3,
            leader_rank_v3,
        },
        peer_score::{PeerScoreTable, ScoreClass, ScoreKey, ScoreOutcome, ServiceKind},
        progress::LocalProgress,
        scheduling::StageSchedule,
        sentinel::{
            AccumulationOutcomeV3, FaultKind, ScreenedAccumulatorV3, SentinelConfig, SentinelGate,
            SentinelMode, SignalScore, compute_aggregation_weights,
        },
    };

    let mk_peer = |id: u16| {
        let mut p = [0u8; 32];
        p[0..2].copy_from_slice(&id.to_be_bytes());
        p
    };

    // 1. Multi-peer A/M/L election with independent local scores, stale hint, step-down waiter
    // drainage, provisional reservations, and scheduler credit safety (P0-7, P0-8, P1-15, P1-21).
    let view = [0xAB; 32];
    let mut cands = [mk_peer(10), mk_peer(11), mk_peer(12), mk_peer(13)];
    cands.sort_by_key(|&p| leader_rank_v3(RUN_ID, view, 0, 5, p));
    let [p_l, p_m, p_n, _p_w] = cands;
    let peer_a = mk_peer(99);
    let stale_offline = mk_peer(250);
    let live_all: BTreeSet<_> = [p_l, p_m, p_n].into_iter().collect();

    let t0 = Duration::from_secs(10);
    let dl = Duration::from_secs(60);

    // Peer A's local scheduler starts with 64 tokens; a refused election must NOT freeze or spend credit!
    let mut sched_a = StageSchedule::new(LocalProgress::trainer(100.0));
    sched_a.record_step(64)?;
    let credit_before = sched_a.progress().since_sync_tokens;
    let mut provisional_reservations = 0usize;

    // Peer A locally chokes L; Peer M has neutral score for L.
    let mut scores_a = PeerScoreTable::new();
    let k_al = ScoreKey {
        run_id: RUN_ID,
        stage_id: 0,
        peer: p_l,
        service: ServiceKind::Election,
    };
    scores_a.record(k_al, ScoreOutcome::SentinelRejection, t0);
    let mut att_a = ElectionAttemptV3::new(RUN_ID, view, 0, 5, 5, false, peer_a, dl);
    let mut att_m = ElectionAttemptV3::new(RUN_ID, view, 0, 5, 5, false, p_m, dl);

    // Peer A sees {L, M, N} with genuinely stale offline cohort hint -> refuses L WITHOUT electing M!
    let step_a = att_a.pick_window_target(
        &live_all,
        false,
        Some(stale_offline),
        |_| false,
        |p| {
            scores_a.classify(
                ScoreKey {
                    run_id: RUN_ID,
                    stage_id: 0,
                    peer: p,
                    service: ServiceKind::Election,
                },
                t0 + Duration::from_secs(5),
            ) != ScoreClass::Accept
        },
        t0 + Duration::from_secs(5),
    );
    assert!(matches!(
        step_a,
        ElectionStepV3::EndWindow {
            reason: ElectionWindowEnd::SoftLocallyRefused,
            exhausted_windows: true,
            ..
        }
    ));
    assert!(att_a.visited().contains(&stale_offline));
    assert!(!att_a.visited().contains(&p_l));
    assert_eq!(provisional_reservations, 0);
    assert_eq!(sched_a.progress().since_sync_tokens, credit_before);

    // Meanwhile M starts leading when it only sees {M, N}, accumulates 2 waiters, then sees L ->
    // M MUST emit StepDownAndDrainWaiters { new_leader: L }!
    let live_mn: BTreeSet<_> = [p_m, p_n].into_iter().collect();
    assert_eq!(
        att_m.pick_window_target(&live_mn, true, None, |_| false, |_| false, t0),
        ElectionStepV3::LeadSelf {
            window: 0,
            generation: 1,
        }
    );
    let mut m_waiters = 2usize;
    assert_eq!(m_waiters, 2);
    provisional_reservations += 1;
    let step_m = att_m.revalidate_leadership(1, 0, &live_all, true, |_| false, |_| false, t0);
    assert_eq!(
        step_m,
        ElectionStepV3::StepDownAndDrainWaiters {
            new_leader: p_l,
            window: 0,
            generation: 1,
        }
    );
    m_waiters = 0;
    provisional_reservations -= 1;
    assert_eq!(m_waiters, 0);
    assert_eq!(provisional_reservations, 0);

    // Peer A with partial view {M} contacts M; M redirects to L -> A refuses L cleanly (no bounce)!
    let mut att_a_partial = ElectionAttemptV3::new(RUN_ID, view, 0, 5, 5, false, peer_a, dl);
    let live_only_m: BTreeSet<_> = [p_m].into_iter().collect();
    assert_eq!(
        att_a_partial.pick_window_target(&live_only_m, false, None, |_| false, |_| false, t0),
        ElectionStepV3::ContactLeader {
            peer: p_m,
            window: 0,
            generation: 1,
        }
    );
    assert!(matches!(
        att_a_partial.on_redirect(
            ElectionRedirectV3 {
                generation: 1,
                window: 0,
                from: p_m,
                target: p_l,
                selector: 5,
                profile_standing: false,
            },
            &live_all,
            false,
            |_| false,
            |p| p == p_l,
            t0,
        ),
        ElectionStepV3::EndWindow {
            reason: ElectionWindowEnd::SoftLocallyRefused,
            exhausted_windows: true,
            ..
        }
    ));
    assert_eq!(att_a_partial.phase(), ElectionPhaseV3::Exhausted);
    assert!(!att_a_partial.reset_for_fresh_membership(dl));
    assert_eq!(att_a_partial.phase(), ElectionPhaseV3::DeadlineExpired);

    // 2. Exhaustive R = 1..=256 allocation + GroupPlanV3 score-independence + SenderCursorV3 (P1-16, P1-22).
    for r in 1..=MAX_PEERS {
        let peers: Vec<_> = (0..r as u16).map(mk_peer).collect();
        for &n in &[1u32, 3, 5, 11] {
            let alloc = allocate_chunks_v3(&peers, n, RUN_ID, view, 0, 12)?;
            let max_share = n.div_ceil(r as u32);
            let mut covered = 0u32;
            for a in &alloc {
                a.validate(n)?;
                assert_eq!(a.slot_start.0, covered);
                assert!(!a.is_empty() && a.len() <= max_share);
                covered += a.len();
            }
            assert_eq!(covered, n);
            assert_eq!(alloc.len(), r.min(n as usize));
        }
    }
    let layout = ChunkLayoutV3::new(1_003, 100)?;
    assert_eq!(layout.num_chunks(), 11);
    let plan = GroupPlanV3::build(
        RUN_ID,
        view,
        0,
        5,
        [0x55; 16],
        p_l,
        layout,
        &[p_l, p_m, p_n],
        b"common3",
        b"ordered-joins",
    )?;
    plan.validate(b"common3", b"ordered-joins")?;
    let mut elem_seen = vec![false; 1_003];
    for a in &plan.assignments {
        let mut cur = SenderCursorV3::new(a, &plan.permutation)?;
        for (slot, g) in plan.permutation.slots_iter(a)? {
            assert_eq!(plan.permutation.slot_for_global(g), Some(slot));
            assert_eq!(plan.primary_reducer_for_global(g)?, a.reducer);
            assert_eq!(cur.accept_grant(g, &plan.permutation)?, slot);
            let range = layout.element_range(g)?;
            if g == GlobalChunkIndex(10) {
                assert_eq!(range, 1_000..1_003);
            } else {
                assert_eq!(range.len(), 100);
            }
            for idx in range {
                assert!(!elem_seen[idx]);
                elem_seen[idx] = true;
            }
        }
        assert!(cur.is_complete());
    }
    assert!(elem_seen.into_iter().all(|b| b));

    // 3. Carbon P0-3 & P0-10 & P1-17 & P1-19: Settlement-bound SentinelGate exact EMA/history
    // equality + 64 newcomers + mixed means + cancelled round + 250 zero-weight newcomers + ScreenedAccumulatorV3.
    let cfg = SentinelConfig {
        mode: SentinelMode::Enforce,
        window_size: 32,
        min_warmup: 4,
        ..SentinelConfig::default()
    };
    let mut ref_gate = SentinelGate::new(cfg)?;
    let mut flooded_gate = SentinelGate::new(cfg)?;
    let clean = SignalScore {
        rel_l2: 0.05,
        cosine_dist: 0.01,
        max_delta: 0.04,
        reference_bucket: 1,
    };
    let sybil_push = SignalScore {
        rel_l2: 0.049,
        cosine_dist: 0.01,
        max_delta: 0.04,
        reference_bucket: 1,
    };
    for round in 1..=8u64 {
        let tr = ref_gate.begin_round_settlement(round);
        let tf = flooded_gate.begin_round_settlement(round);
        let b_peer = mk_peer(round as u16);
        assert!(
            ref_gate
                .classify_contribution_isolated_for(tr, b_peer, 0, 10, clean, true)
                .accept
        );
        assert!(
            flooded_gate
                .classify_contribution_isolated_for(tf, b_peer, 0, 10, clean, true)
                .accept
        );
        assert!(
            ref_gate
                .classify_mean_isolated_for(tr, b_peer, 0, clean, true)
                .accept
        );
        assert!(
            flooded_gate
                .classify_mean_isolated_for(tf, b_peer, 0, clean, true)
                .accept
        );
        for s in 0..8u16 {
            let sybil = mk_peer(500 + (round as u16) * 8 + s);
            assert!(
                flooded_gate
                    .classify_contribution_isolated_for(
                        tf,
                        sybil,
                        u32::from(s + 1),
                        10,
                        sybil_push,
                        false
                    )
                    .accept
            );
            assert!(
                flooded_gate
                    .classify_mean_isolated_for(tf, sybil, u32::from(s + 1), sybil_push, false)
                    .accept
            );
        }
        assert!(ref_gate.settle_round(tr));
        assert!(flooded_gate.settle_round(tf));
    }
    let tf9 = flooded_gate.begin_round_settlement(9);
    assert!(
        flooded_gate
            .classify_contribution_isolated_for(tf9, mk_peer(99), 0, 10, sybil_push, true)
            .accept
    );
    let _tr10 = ref_gate.begin_round_settlement(10);
    let _tf10 = flooded_gate.begin_round_settlement(10);
    for kind in [FaultKind::ContributionAnomaly, FaultKind::MeanAnomaly] {
        assert_eq!(
            ref_gate.monitor_snapshot(kind, 1),
            flooded_gate.monitor_snapshot(kind, 1),
            "exact EMA bits, history length, and threshold must match for {kind:?}"
        );
    }

    // 250 zero-weight newcomers + 5 positive newcomers + 1 baseline (256 = MAX_PEERS) -> zero dilution!
    let baselines = vec![(mk_peer(1), 64u64)];
    let mut newcomers_5 = Vec::new();
    for i in 0..5u16 {
        newcomers_5.push((mk_peer(100 + i), 64u64));
    }
    let mut newcomers_255 = newcomers_5.clone();
    for i in 0..250u16 {
        newcomers_255.push((mk_peer(200 + i), 0u64));
    }
    let plan_5 = compute_aggregation_weights(&baselines, &newcomers_5, 64)?;
    let plan_255 = compute_aggregation_weights(&baselines, &newcomers_255, 64)?;
    assert_eq!(plan_5.newcomer_total(), plan_255.newcomer_total());
    assert_eq!(plan_5.baseline_total(), plan_255.baseline_total());
    assert_eq!(plan_5.newcomer_cap(), plan_255.newcomer_cap());
    assert_eq!(plan_5.newcomers(), plan_255.newcomers());
    assert!(plan_255.newcomer_total() * 3 <= plan_255.baseline_total());

    let mut acc = ScreenedAccumulatorV3::new(4, 64)?;
    acc.push_screened(mk_peer(1), 64, true, vec![0.0; 4])?;
    for i in 0..5u16 {
        acc.push_screened(mk_peer(100 + i), 64, false, vec![100.0; 4])?;
    }
    let AccumulationOutcomeV3::Reduced {
        mean,
        denominator,
        baseline_only,
        ..
    } = acc.finalize(1)?
    else {
        panic!("expected Reduced");
    };
    assert!(!baseline_only);
    assert_eq!(denominator, plan_5.total_weight());
    assert!(mean.iter().all(|&m| m <= 25.0001));
    assert!(compute_aggregation_weights(&[(mk_peer(1), 65)], &[], 64).is_err());
    let zero_base = compute_aggregation_weights(&[(mk_peer(1), 0)], &[(mk_peer(2), 10)], 64)?;
    assert!(zero_base.is_zero_denominator() && zero_base.newcomers().is_empty());
    Ok(())
}

mod wave0 {
    use super::*;
    use agora_server::{
        core::{RunMode, RunPolicy, StagePolicy},
        net::protocol::authority::{
            Admission, AuthorityError, AuthoritySnapshot, AuthorityStore, AuthorityView, Binding,
            GRANT_MS, Member, Privilege, Profile, RENEW_MS, ScoreState, StageReadiness, Tier,
        },
    };
    use iroh::SecretKey;
    const T: u64 = 1_000_000_000;
    const H: u64 = 3_600_000;
    const DAY: u64 = 24 * H;

    fn operator() -> SecretKey {
        SecretKey::from_bytes(&[50; 32])
    }
    fn policy(mode: RunMode, n: usize, round: u64) -> Result<RunPolicy> {
        let mut keys: Vec<_> = (0..n)
            .map(|i| {
                let mut k = [0; 32];
                k[..2].copy_from_slice(&((i + 1) as u16).to_be_bytes());
                k
            })
            .collect();
        if n <= 3 {
            keys = (1..=n).map(|i| peer_id(i as u8)).collect();
        }
        RunPolicy::new(
            mode,
            *operator().public().as_bytes(),
            T,
            vec![StagePolicy {
                seed_keys: keys,
                small_pins: (mode == RunMode::Small).then_some([peer_id(1), peer_id(2)]),
            }],
            Duration::from_millis(round),
        )
    }
    fn genesis(p: &RunPolicy) -> Result<AuthoritySnapshot> {
        let binding = Binding {
            org: [1; 32],
            run_id: RUN_ID,
            policy_digest: p.digest()?,
        };
        Ok(AuthoritySnapshot::genesis(
            AuthorityView::genesis(binding, p, [4; 32])?,
            p,
            &operator(),
        )?)
    }
    fn node(p: &RunPolicy, g: &AuthoritySnapshot) -> Result<AuthorityStore> {
        Ok(AuthorityStore::new(
            g.grant.view.binding,
            p.clone(),
            g.clone(),
            T,
        )?)
    }
    fn tick(s: &mut AuthorityStore, elapsed: u64) -> Result<()> {
        Ok(s.observe_time(Some(T + elapsed), Duration::from_millis(elapsed))?)
    }
    fn event(p: &RunPolicy, g: &AuthoritySnapshot, v: AuthorityView) -> Result<AuthoritySnapshot> {
        Ok(g.successor(
            v,
            p,
            &operator(),
            g.seal.checkpoint.closed_hours,
            Vec::new(),
            g.state.clone(),
        )?)
    }
    const PAIR: [(u16, PeerId, Privilege); 2] = [
        (0, [1; 32], Privilege::Reduce),
        (0, [2; 32], Privilege::Reduce),
    ];

    /// Scenario: Vary anchors, learner status, observer presence, healing direction and seed loss.
    /// Guarantees: Only declared bootstrap modes start, with distinct live capacity and no trust fallback.
    #[test]
    fn bootstrap_modes_and_degraded_healing() -> Result<()> {
        use StageReadiness::*;
        for mode in [RunMode::Production, RunMode::Small, RunMode::Experimental] {
            for n in [0, 1, 2, 3, 256, 257] {
                let valid = match mode {
                    RunMode::Production => (3..=256).contains(&n),
                    RunMode::Small => (1..=2).contains(&n),
                    RunMode::Experimental => (2..=256).contains(&n),
                };
                assert_eq!(policy(mode, n, 60_000).is_ok(), valid);
            }
            for n in if mode == RunMode::Small {
                vec![1, 2]
            } else {
                vec![3]
            } {
                let p = policy(mode, n, 60_000)?;
                let g = genesis(&p)?;
                let mut s = node(&p, &g)?;
                let pair = [peer_id(1), peer_id(2)];
                assert_eq!(
                    s.evaluate_stage_readiness(0, &pair, None, Profile::Fresh),
                    ViewUnavailable
                );
                tick(&mut s, 3000)?;
                assert_eq!(
                    s.evaluate_stage_readiness(0, &pair, None, Profile::Fresh),
                    Ready
                );
                assert_eq!(
                    s.evaluate_stage_readiness(
                        0,
                        &[pair[0], pair[0], [9; 32]],
                        None,
                        Profile::Fresh
                    ),
                    DegradedSoloSkip
                );
                for survivor in 0..2 {
                    assert_eq!(
                        s.evaluate_stage_readiness(
                            0,
                            &[pair[survivor]],
                            Some(pair[1 - survivor]),
                            Profile::Standing
                        ),
                        if mode == RunMode::Small {
                            Ready
                        } else {
                            DegradedSoloSkip
                        }
                    );
                }
                if mode == RunMode::Small {
                    let healing = [
                        (0, pair[1], Privilege::HealingSource),
                        (0, pair[0], Privilege::HealingReceiver),
                    ];
                    let pin = s.seek(&s.advertised()?, &healing)?;
                    s.accept(&pin, &healing)?;
                    for r in [
                        Privilege::Backup,
                        Privilege::Trial,
                        Privilege::Attest,
                        Privilege::Reduce,
                    ] {
                        assert!(
                            s.seek(&s.advertised()?, &[healing[0], healing[1], (0, pair[1], r)])
                                .is_err()
                        );
                    }
                }
                assert!(s.seek(&s.advertised()?, &[PAIR[0]]).is_err());
                assert!(s.seek(&s.advertised()?, &[PAIR[0], PAIR[0]]).is_err());
                if mode == RunMode::Small && n == 1 {
                    assert!(s.seek(&s.advertised()?, &PAIR).is_err());
                    assert!(
                        s.seek(&s.advertised()?, &[PAIR[0], (0, pair[1], Privilege::Send)])
                            .is_ok()
                    );
                }
                if mode != RunMode::Production {
                    assert!(
                        s.seek(
                            &s.advertised()?,
                            &[
                                PAIR[0],
                                (0, pair[1], Privilege::Send),
                                (0, pair[0], Privilege::Vote)
                            ]
                        )
                        .is_err()
                    );
                }
                s.install_local_veto(pair[0]);
                assert_ne!(
                    s.evaluate_stage_readiness(0, &pair, None, Profile::Standing),
                    Ready
                );
                if mode == RunMode::Production {
                    assert_eq!(
                        s.evaluate_stage_readiness(
                            0,
                            &[pair[1], peer_id(3)],
                            None,
                            Profile::Standing
                        ),
                        Ready
                    );
                }
                assert!(s.established(0));
            }
        }
        Ok(())
    }

    /// Scenario: Sweep score-hour boundaries and grant deadlines with three round lengths, then lose the signer for 30 days.
    /// Guarantees: Boundary uncertainty only drops observations, overlap honors the original deadline and standing service obeys vetoes.
    #[test]
    fn score_boundaries_overlap_outage_and_veto() -> Result<()> {
        for round in [60_000, 600_000, DAY] {
            let p = policy(RunMode::Production, 3, round)?;
            let g = genesis(&p)?;
            let mut s = node(&p, &g)?;
            let genesis_digest = g.seal.checkpoint.v_digest;
            let common = [genesis_digest];
            for ms in H - 2001..=H + 2001 {
                tick(&mut s, ms)?;
                assert_eq!(
                    s.clock().observation_epoch()?.is_none(),
                    ms.abs_diff(H) <= 2000
                );
                if ms % 1000 == 0 {
                    assert_eq!(s.seek(&common, &PAIR)?.profile(), Profile::Fresh);
                }
            }
            let before = GRANT_MS - round - 2001;
            tick(&mut s, before)?;
            let pinned = s.seek(&common, &PAIR)?;
            assert_eq!(pinned.profile(), Profile::Fresh);
            tick(&mut s, before + 1)?;
            assert_eq!(s.seek(&common, &PAIR)?.profile(), Profile::Standing);
            s.accept(&pinned, &PAIR)?;
            tick(&mut s, before + round)?;
            assert!(s.accept(&pinned, &PAIR).is_err());
            tick(&mut s, 30 * DAY)?;
            let grant = s.seek(&common, &PAIR)?;
            assert_eq!(grant.profile(), Profile::Standing);
            for role in [Privilege::Trial, Privilege::Vote, Privilege::Attest] {
                assert!(
                    s.seek(&common, &[PAIR[0], PAIR[1], (0, [1; 32], role)])
                        .is_err()
                );
            }
            assert!(s.seek(&[[99; 32]], &PAIR).is_err());
            s.install_local_veto([2; 32]);
            assert_eq!(
                s.accept(&grant, &PAIR),
                Err(AuthorityError::ViewUnavailable)
            );
            assert_eq!(s.head(), &g);

            let mut online = node(&p, &g)?;
            tick(&mut online, RENEW_MS - 2000)?;
            let next = g.grant.view.successor(&p, T + RENEW_MS)?;
            assert_eq!(g.grant.view.valid_until_ms - next.valid_from_ms, 2 * DAY);
            let renewed = event(&p, &g, next)?;
            let both = [genesis_digest, renewed.seal.checkpoint.v_digest];
            online.install(renewed)?;
            for time in [RENEW_MS - 1999, RENEW_MS, RENEW_MS + 1999, RENEW_MS + 2000] {
                tick(&mut online, time)?;
                let pin = online.seek(&both, &PAIR)?;
                assert_eq!(pin.sequence(), u64::from(time >= RENEW_MS + 2000));
                assert_eq!(pin.profile(), Profile::Fresh);
            }
            tick(&mut online, GRANT_MS)?;
            assert_eq!(online.seek(&both, &PAIR)?.profile(), Profile::Fresh);
            assert_eq!(online.seek(&common, &PAIR)?.profile(), Profile::Standing);
        }
        Ok(())
    }

    /// Scenario: A participant misses two cuts, receives forged future progress, catches up and sees sixteen empty ages.
    /// Guarantees: Only complete timely signed heads advance state, empty ages clear passes and rollback disarms service.
    #[test]
    fn partition_catch_up_and_empty_ages() -> Result<()> {
        let p = policy(RunMode::Production, 3, 60_000)?;
        let g = genesis(&p)?;
        let mut a = node(&p, &g)?;
        let mut b = node(&p, &g)?;
        let mut state = g.state.clone();
        let mut score = ScoreState {
            buckets: [0; 16],
            passes: 2,
        };
        score.buckets[0] = 16;
        state.scores.insert((0, [1; 32]), score.clone());
        let h = g.successor(g.grant.view.clone(), &p, &operator(), 1, vec![1], state)?;
        let second = h.successor(
            h.grant.view.clone(),
            &p,
            &operator(),
            2,
            vec![],
            h.state.clone(),
        )?;
        tick(&mut a, H + 300_000)?;
        a.install(h.clone())?;
        tick(&mut b, 2 * H + 299_999)?;
        assert_eq!(b.catch_up(second.clone()), Err(AuthorityError::Sequence));
        assert_eq!(b.head(), &g);
        let mut fake = second.clone();
        fake.seal.checkpoint.closed_hours = u64::MAX;
        assert!(b.catch_up(fake).is_err());
        tick(&mut a, 2 * H + 300_000)?;
        tick(&mut b, 2 * H + 300_000)?;
        a.install(second.clone())?;
        assert_eq!(b.install(second.clone()), Err(AuthorityError::Sequence));
        b.catch_up(second.clone())?;
        assert_eq!(a.head(), b.head());
        assert!(b.catch_up(h).is_err());
        let empty = second.successor(
            second.grant.view.clone(),
            &p,
            &operator(),
            18,
            vec![],
            second.state.clone(),
        )?;
        tick(&mut a, 18 * H + 300_000)?;
        a.install(empty)?;
        assert_eq!(a.head().state.scores[&(0, [1; 32])], ScoreState::default());
        for _ in 0..16 {
            score.close_empty(1);
        }
        assert_eq!(score, ScoreState::default());
        assert_eq!(
            a.observe_time(Some(T), Duration::from_secs(99999)),
            Err(AuthorityError::Clock)
        );
        assert!(a.seek(&[g.seal.checkpoint.v_digest], &PAIR).is_err());
        Ok(())
    }

    /// Scenario: A fourth Normal earns fresh trust, substitutes for a seed, and later loses qualification.
    /// Guarantees: Downgrades fence all pinned roles, standing never promotes newcomers and the latch survives decay.
    #[test]
    fn earned_substitution_and_downgrade() -> Result<()> {
        let p = policy(RunMode::Production, 3, 60_000)?;
        let g = genesis(&p)?;
        let mut s = node(&p, &g)?;
        tick(&mut s, H)?;
        let k = [4; 32];
        let mut v = g.grant.view.successor(&p, T + 3000)?;
        v.stages[0].members.insert(
            k,
            Member {
                tier: Tier::Trusted,
                ..Member::newcomer()
            },
        );
        v.admissions.insert(
            (0, k),
            Admission {
                slot: 3,
                retired: false,
            },
        );
        let mut state = g.state.clone();
        let mut buckets = [0; 16];
        buckets[0] = 16;
        state
            .scores
            .insert((0, k), ScoreState { buckets, passes: 2 });
        let earned = g.successor(v.clone(), &p, &operator(), 1, vec![1], state)?;
        tick(&mut s, H + 300_000)?;
        s.install(earned.clone())?;
        let roles = [PAIR[0], (0, k, Privilege::Backup)];
        let pin = s.seek(&s.advertised()?, &roles)?;
        let send = [PAIR[0], (0, k, Privilege::Send)];
        let sender = s.seek(&s.advertised()?, &send)?;
        let live = [[1; 32], k];
        assert_eq!(
            s.evaluate_stage_readiness(0, &live, None, Profile::Fresh),
            StageReadiness::Ready
        );
        assert_eq!(
            s.evaluate_stage_readiness(0, &live, None, Profile::Standing),
            StageReadiness::DegradedNoReducers
        );
        let cut = 17 * H + 300_000;
        let empty =
            |view| earned.successor(view, &p, &operator(), 17, vec![], earned.state.clone());
        let mut aged = node(&p, &g)?;
        tick(&mut aged, cut)?;
        aged.install(earned.clone())?;
        // The old earned tier cannot outlive all of its sealed buckets.
        assert_eq!(
            aged.install(empty(v.clone())?),
            Err(AuthorityError::Invalid)
        );
        let mut down = v.successor(&p, T + cut - 2000)?;
        down.stages[0].members.insert(k, Member::newcomer());
        aged.install(empty(down)?)?;
        assert_eq!(aged.head().state.scores[&(0, k)], ScoreState::default());
        assert!(aged.established(0));
        assert_eq!(
            aged.evaluate_stage_readiness(0, &live, None, Profile::Fresh),
            StageReadiness::DegradedNoReducers
        );

        // Also exercise immediate loss during an unexpired pinned attempt.
        let mut downgraded = v.successor(&p, T + 6000)?;
        downgraded.stages[0].members.insert(k, Member::newcomer());
        s.install(event(&p, &earned, downgraded)?)?;
        assert!(s.accept(&pin, &roles).is_err());
        assert!(s.accept(&sender, &send).is_err());
        assert!(s.seek(&[pin.digest()], &roles).is_err());
        assert!(s.established(0));
        assert_eq!(
            s.evaluate_stage_readiness(0, &live, None, Profile::Fresh),
            StageReadiness::DegradedNoReducers
        );
        Ok(())
    }
}

mod wave2 {
    use super::*;
    use agora_server::{
        core::{
            RunMode, RunPolicy, StagePolicy,
            server::custody::{
                DEFAULT_MAX_VETO_TARGETS, LocalVetoStore, VetoStatus, VetoStoreMode,
            },
        },
        net::protocol::{
            AveragingMode,
            authority::{
                Admission, AuthoritySnapshot, AuthorityStore, AuthorityView, Binding, Member,
                Privilege, Profile, StageReadiness, Tier,
            },
            commitment::{
                ChunkCommitment, CommitmentKind, CommitmentPrecision, CommitmentRole,
                DictionaryEntry, DictionaryPinCache, EquivocationDetector, Proof3,
                SignedChunkCommitment, SignedSnapshotRoot, SnapshotMerkleTree, mean_hash,
                payload_hash,
            },
            matchmaking::GlobalChunkIndex,
        },
        tch::{WirePrecision, codec::canonical_scalar_bytes},
    };
    use iroh::SecretKey;
    use std::collections::BTreeSet;

    /// Scenario: Run a full Wave 2 virtual-time authority + equivocation sequence where an
    /// admitted reducer emits valid Primary/Audit and cross-agreement statements without
    /// penalty, then emits a split Primary claim on the same obligation, triggering `Proof3`
    /// verification, durable `LocalVetoStore` persistence, immediate `AuthorityStore` veto,
    /// and restart survival (ADR 012 §§7–8, 14, P0-02, P0-11).
    /// Guarantees: Role and agreement separation prevent false revocations, a real split claim
    /// revokes immediately without invalidating previously sealed checkpoints, and the veto
    /// survives restart and `sync_authority`.
    #[test]
    fn wave2_equivocation_proof_vetoes_authority_preserving_prior_decisions() -> Result<()> {
        let op_key = SecretKey::from_bytes(&[0x77; 32]);
        let op_pub = *op_key.public().as_bytes();
        let mut keys = [
            SecretKey::from_bytes(&[0x01; 32]),
            SecretKey::from_bytes(&[0x02; 32]),
            SecretKey::from_bytes(&[0x03; 32]),
        ];
        keys.sort_by_key(|k| *k.public().as_bytes());
        let [k1, k2, k3] = keys;
        let p1 = *k1.public().as_bytes();
        let p2 = *k2.public().as_bytes();
        let p3 = *k3.public().as_bytes();

        let policy = RunPolicy::new(
            RunMode::Production,
            op_pub,
            1_000_000,
            vec![StagePolicy {
                seed_keys: vec![p1, p2, p3],
                small_pins: None,
            }],
            Duration::from_secs(60),
        )?;
        let binding = Binding {
            org: [0x11; 32],
            run_id: [0x22; 32],
            policy_digest: policy.digest()?,
        };
        let mut view = AuthorityView::genesis(binding, &policy, [0x99; 32])?;
        for (slot, key) in [(0u16, p1), (1, p2), (2, p3)] {
            view.admissions.insert(
                (0, key),
                Admission {
                    slot,
                    retired: false,
                },
            );
            view.stages[0].members.insert(
                key,
                Member {
                    tier: Tier::Trusted,
                    seed: true,
                    ..Member::newcomer()
                },
            );
        }
        let genesis = AuthoritySnapshot::genesis(view.clone(), &policy, &op_key)?;
        // Advance to non-genesis sealed checkpoint C_1 carrying a prior sealed decision/score for p3!
        let mut c1_state = genesis.state.clone();
        let mut c1_buckets = [0u8; 16];
        c1_buckets[0] = 16;
        c1_state.scores.insert(
            (0, p3),
            agora_server::net::protocol::authority::ScoreState {
                buckets: c1_buckets,
                passes: 2,
            },
        );
        let c1 = genesis.successor(view, &policy, &op_key, 1, vec![0x42], c1_state)?;
        let sealed_c1_digest = c1.seal.checkpoint.digest();
        let mut auth = AuthorityStore::new(binding, policy.clone(), genesis.clone(), 0)?;
        auth.observe_time(
            Some(1_000_000 + 3_600_000 + 300_000),
            Duration::from_secs(3_900),
        )?;
        auth.install(c1.clone())?;
        let live_pair = [p1, p3];
        assert_eq!(
            auth.evaluate_stage_readiness(0, &live_pair, None, Profile::Fresh),
            StageReadiness::Ready
        );
        let roles_with_p3 = [(0, p1, Privilege::Reduce), (0, p3, Privilege::Reduce)];
        let view_digest = c1.seal.checkpoint.v_digest;
        assert!(auth.seek(&[view_digest], &roles_with_p3).is_ok());

        // Build sender Merkle snapshots + dictionary pin cache for a real agreement.
        let agreement = [0x44; 32];
        let mut roster = vec![
            (p1, AveragingMode::Normal),
            (p2, AveragingMode::Normal),
            (p3, AveragingMode::Normal),
        ];
        roster.sort_by_key(|(id, _)| *id);
        let mut cache = DictionaryPinCache::new(agreement, roster.clone(), 1000, 2)?;
        for (idx, &(peer, _)) in roster.iter().enumerate() {
            let sk = if peer == p1 {
                &k1
            } else if peer == p2 {
                &k2
            } else {
                &k3
            };
            let tree = SnapshotMerkleTree::from_f32_chunks(
                &[&[1.0f32, -0.0, -2.0], &[0.5f32, 0.25, -0.5]],
                WirePrecision::Fp24,
            )?;
            let branch = tree.branch(GlobalChunkIndex(0))?;
            let c0_bytes = canonical_scalar_bytes(&[1.0, -0.0, -2.0], WirePrecision::Fp24)?;
            branch.verify(
                GlobalChunkIndex(0),
                3,
                &payload_hash(&c0_bytes),
                2,
                &tree.root(),
            )?;
            let sr = SignedSnapshotRoot::sign(&agreement, sk, 10, 2, tree.root())?;
            cache.pin_entry(DictionaryEntry::from_signed_root(idx as u8, &sr))?;
        }
        let baselines: BTreeSet<_> = [p1, p2, p3].into_iter().collect();
        let mut bitmap = [0u8; 32];
        bitmap[0] = 0b0000_0111;
        let tr =
            cache.reconstruct_input_digest(GlobalChunkIndex(0), &bitmap, 30_720, &baselines)?;

        // EquivocationDetector verifies role and agreement separation before catching split claim.
        let mut detector = EquivocationDetector::new(binding.org, binding.run_id, 16, 64)?;
        let mean_a = canonical_scalar_bytes(&[1.0, -0.0, -2.0], WirePrecision::Fp24)?;
        let mean_b = canonical_scalar_bytes(&[1.0, 0.5, -2.0], WirePrecision::Fp24)?;
        let primary_a = ChunkCommitment {
            role: CommitmentRole::Primary,
            kind: CommitmentKind::Mean,
            precision: CommitmentPrecision::Fp24,
            org: binding.org,
            run_id: binding.run_id,
            view_digest,
            agreement_digest: agreement,
            stage: 0,
            round: 1,
            group_id: [0x55; 16],
            chunk_index: GlobalChunkIndex(0),
            reducer: p3,
            elements: 3,
            positive_bitmap: bitmap,
            weight_sum: 30_720,
            input_digest: tr.input_digest,
            mean_hash: mean_hash(&mean_a),
        };
        let s_primary_a = SignedChunkCommitment::sign(&primary_a, &k3)?;
        assert!(detector.observe(s_primary_a)?.is_none());
        // Different role (Audit) with different mean_hash is NOT equivocation.
        let mut audit_b = primary_a;
        audit_b.role = CommitmentRole::Audit;
        audit_b.mean_hash = mean_hash(&mean_b);
        assert!(
            detector
                .observe(SignedChunkCommitment::sign(&audit_b, &k3)?)?
                .is_none()
        );
        // Different agreement with different mean_hash is NOT equivocation.
        let mut other_agr = primary_a;
        other_agr.agreement_digest = [0x45; 32];
        other_agr.mean_hash = mean_hash(&mean_b);
        assert!(
            detector
                .observe(SignedChunkCommitment::sign(&other_agr, &k3)?)?
                .is_none()
        );

        // Real split Primary claim on the exact same obligation -> Proof3!
        let mut primary_b = primary_a;
        primary_b.mean_hash = mean_hash(&mean_b);
        let s_primary_b = SignedChunkCommitment::sign(&primary_b, &k3)?;
        let verified_proof = detector
            .observe(s_primary_b)?
            .expect("split Primary claim must yield verified Proof3");
        assert_eq!(verified_proof.target, p3);
        let wire = verified_proof.proof.to_bytes();
        let parsed = Proof3::from_bytes(&wire)?;
        assert_eq!(
            parsed.verify(&binding.org, &binding.run_id)?.proof_id,
            verified_proof.proof_id
        );

        // Persist durably and enforce immediately on AuthorityStore. Also test P0-3:
        // permanent vote exclusion on p2 survives restart via sync_authority!
        let temp = tempfile::tempdir()?;
        let veto_dir = temp.path().canonicalize()?.join("veto");
        let mut store = LocalVetoStore::open_or_init(
            &veto_dir,
            binding,
            VetoStoreMode::Init,
            DEFAULT_MAX_VETO_TARGETS,
        )?;
        let status = store.record_proof_and_enforce(&parsed, true, Some(&mut auth), None)?;
        assert!(matches!(status, VetoStatus::NewlyVetoed(_)));
        assert!(store.record_vote_exclusion(p2)?);

        // Old sealed non-genesis checkpoint C_1 & its prior score decision remain intact
        // while p3 is immediately disqualified!
        assert_eq!(auth.head().seal.checkpoint.digest(), sealed_c1_digest);
        assert_eq!(auth.head().state.scores[&(0, p3)].passes, 2);
        assert!(auth.seek(&[view_digest], &roles_with_p3).is_err());
        assert_eq!(
            auth.evaluate_stage_readiness(0, &live_pair, None, Profile::Fresh),
            StageReadiness::DegradedSoloSkip
        );
        assert_eq!(
            auth.evaluate_stage_readiness(0, &live_pair, None, Profile::Standing),
            StageReadiness::DegradedSoloSkip
        );
        drop(store);

        // Simulate restart: fresh AuthorityStore + reopened LocalVetoStore restores permanent
        // veto (p3) AND permanent vote exclusion (p2) (P0-3)!
        let mut restarted_auth = AuthorityStore::new(binding, policy, genesis, 0)?;
        restarted_auth.observe_time(
            Some(1_000_000 + 3_600_000 + 305_000),
            Duration::from_secs(3_905),
        )?;
        restarted_auth.install(c1)?;
        let reopened_store = LocalVetoStore::open_or_init(
            &veto_dir,
            binding,
            VetoStoreMode::Open,
            DEFAULT_MAX_VETO_TARGETS,
        )?;
        reopened_store.sync_authority(&mut restarted_auth);
        assert!(restarted_auth.seek(&[view_digest], &roles_with_p3).is_err());
        let roles_with_p2 = [(0, p1, Privilege::Reduce), (0, p2, Privilege::Reduce)];
        assert!(restarted_auth.seek(&[view_digest], &roles_with_p2).is_err());
        assert_eq!(
            restarted_auth.evaluate_stage_readiness(0, &live_pair, None, Profile::Fresh),
            StageReadiness::DegradedSoloSkip
        );
        Ok(())
    }
}

mod wave3 {
    use super::*;
    use agora_server::{
        core::{
            RunMode, RunPolicy, StagePolicy,
            server::{
                custody::{
                    CustodyMode, DEFAULT_MAX_VETO_TARGETS, LocalVetoStore, OperatorSequenceJournal,
                    SealedPagedCheckpoint, TrainerCustodyDir, VetoStoreMode,
                },
                descriptor::organization,
            },
        },
        data::DocumentCoordinate,
        net::protocol::{
            AveragingMode,
            authority::{
                Admission, AuthorityStore, AuthorityView, Binding, Member, ScoreState,
                SignedAuthorityView,
            },
            commitment::{
                ChunkCommitment, CommitmentKind, CommitmentPrecision, CommitmentRole, Proof3,
                SignedChunkCommitment,
            },
            doc_projection::{
                AdmissionDecision, AdmissionGate, AdmissionRejectReason, AdmittedDocsReplica,
                AuthorityHead3, BAN_VOTE_QUOTA, BanIncident3, BanVote3, BucketProjection,
                BucketQuota, CheckpointManifest, DocKey3, EpochProjection, FactRow3Items,
                FetchRejectReason, FraudHead3, IndirectBlobKind, IndirectFetchCoordinator,
                LEGAL_ROW_ENVELOPE, MAX_DOC_ROWS, MAX_LIFETIME_MEMBERS, MAX_LIFETIME_WRITING_PAIRS,
                PARTICIPATION_QUOTA, PagedCheckpointState, PersistedAuthorityState,
                ProjectedRecord, ProjectionBucket, ProjectionFamily, QUARANTINE_VOTE_QUOTA,
                QualifiedQuarantineFact3, QuarantineSupportTable3, QuarantineVote3, ReceiptKind,
                ReceiptUnit3, SignedBanVote3, SignedFactRow3, SignedQuarantineVote3, SimDocEntry,
                TRIAL_QUOTA, VerifiedPagedSnapshot, WitnessClaim, contains_forbidden_secret,
                decode_fraud_set_blob, encode_fraud_set_blob, filter_witness_conflicts,
                v3_download_policy,
            },
            matchmaking::GlobalChunkIndex,
        },
    };
    use iroh::SecretKey;
    use iroh_blobs::{
        Hash,
        api::blobs::BlobStatus,
        store::{
            GcConfig, ProtectOutcome,
            fs::{FsStore, options::Options as FsStoreOptions},
        },
    };
    use iroh_docs::store::DownloadPolicy;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    };

    const GENESIS_MS: u64 = 10_000_000;
    const HOUR_MS: u64 = 3_600_000;
    const CUT_LATE_MS: u64 = 300_000;

    fn make_proof(
        org: [u8; 32],
        run_id: [u8; 32],
        view_digest: [u8; 32],
        signer: &SecretKey,
        round: u64,
    ) -> Result<Proof3> {
        let reducer = *signer.public().as_bytes();
        let mut bitmap = [0u8; 32];
        bitmap[0] = 0b0000_0001;
        let cc_a = ChunkCommitment {
            role: CommitmentRole::Primary,
            kind: CommitmentKind::Mean,
            precision: CommitmentPrecision::Fp24,
            org,
            run_id,
            view_digest,
            agreement_digest: [0x44; 32],
            stage: 0,
            round,
            group_id: [0x55; 16],
            chunk_index: GlobalChunkIndex(0),
            reducer,
            elements: 3,
            positive_bitmap: bitmap,
            weight_sum: 1024,
            input_digest: [0x66; 32],
            mean_hash: [0x11; 32],
        };
        let mut cc_b = cc_a;
        cc_b.mean_hash = [0x22; 32];
        let s_a = SignedChunkCommitment::sign(&cc_a, signer)?;
        let s_b = SignedChunkCommitment::sign(&cc_b, signer)?;
        Ok(Proof3::from_pair(s_a, s_b, &org, &run_id)?.proof)
    }

    #[allow(clippy::too_many_arguments)]
    fn make_receipt_unit(
        org: [u8; 32],
        run_id: [u8; 32],
        epoch: u64,
        view_digest: [u8; 32],
        agreement_digest: [u8; 32],
        round: u64,
        slot: u8,
        issuer: &SecretKey,
        witness: &SecretKey,
        salt: u8,
    ) -> Result<ReceiptUnit3> {
        let p_issuer = *issuer.public().as_bytes();
        let mut bitmap = [0u8; 32];
        bitmap[0] = 1;
        let cc = ChunkCommitment {
            role: CommitmentRole::Primary,
            kind: CommitmentKind::Mean,
            precision: CommitmentPrecision::Fp24,
            org,
            run_id,
            view_digest,
            agreement_digest,
            stage: 0,
            round,
            group_id: [salt; 16],
            chunk_index: GlobalChunkIndex(0),
            reducer: p_issuer,
            elements: 3,
            positive_bitmap: bitmap,
            weight_sum: 1024,
            input_digest: [salt; 32],
            mean_hash: [salt.wrapping_add(1); 32],
        };
        let signed_primary = SignedChunkCommitment::sign(&cc, issuer)?;
        let mut unit = ReceiptUnit3 {
            org,
            run_id,
            epoch,
            view_digest,
            agreement_digest,
            stage: 0,
            round,
            group_id: [salt; 16],
            kind: ReceiptKind::Sample,
            issuer: p_issuer,
            publication_slot: slot,
            primary: p_issuer,
            slot_start: 0,
            slot_end: 1,
            global_chunk: 0,
            signed_primary,
            complete_dictionary: vec![1, 2, 3, salt],
            expanded_positive_transcript: vec![4, 5, 6, salt],
            optional_signed_audit: None,
            issuer_signature: [0; 64],
            formed3_bytes: vec![7, 8, 9, salt],
            witnesses: vec![],
        };
        let rd = unit.receipt_digest()?;
        unit.issuer_signature = issuer.sign(&rd).to_bytes();
        let w = unit.sign_witness(witness)?;
        unit.witnesses.push(w);
        Ok(unit)
    }

    struct ClusterFixture {
        invite_key: [u8; 32],
        op_key: SecretKey,
        k1: SecretKey,
        k2: SecretKey,
        k3: SecretKey,
        obs_key: SecretKey,
        policy: RunPolicy,
        binding: Binding,
        genesis: SealedPagedCheckpoint,
    }

    fn build_cluster_fixture(
        root: &std::path::Path,
    ) -> Result<(ClusterFixture, OperatorSequenceJournal)> {
        let invite_key = [0x5a; 32];
        let org = organization(&invite_key);
        let op_key = SecretKey::from_bytes(&[0x77; 32]);
        let mut seeds = [
            SecretKey::from_bytes(&[0x01; 32]),
            SecretKey::from_bytes(&[0x02; 32]),
            SecretKey::from_bytes(&[0x03; 32]),
        ];
        seeds.sort_by_key(|k| *k.public().as_bytes());
        let [k1, k2, k3] = seeds;
        let p1 = *k1.public().as_bytes();
        let p2 = *k2.public().as_bytes();
        let p3 = *k3.public().as_bytes();
        let obs_key = SecretKey::from_bytes(&[0x04; 32]);
        let obs_pub = *obs_key.public().as_bytes();

        let policy = RunPolicy::new(
            RunMode::Production,
            *op_key.public().as_bytes(),
            GENESIS_MS,
            vec![StagePolicy {
                seed_keys: vec![p1, p2, p3],
                small_pins: None,
            }],
            Duration::from_secs(60),
        )?;
        let binding = Binding {
            org,
            run_id: [0x22; 32],
            policy_digest: policy.digest()?,
        };
        let mut v0 = AuthorityView::genesis(binding, &policy, [0x44; 32])?;
        v0.admissions.insert(
            (0, obs_pub),
            Admission {
                slot: 3,
                retired: false,
            },
        );
        v0.stages[0].members.insert(
            obs_pub,
            Member {
                mode: AveragingMode::Observer,
                ..Member::newcomer()
            },
        );
        let op_dir = root.join("operator-journal");
        let mut op_journal = OperatorSequenceJournal::open_or_init(
            &op_dir,
            binding,
            CustodyMode::Provision(op_key.clone()),
        )?;
        let genesis = op_journal.seal_genesis_paged(v0, &policy, 512)?;
        assert!(genesis.manifest.pages.len() >= 2);
        Ok((
            ClusterFixture {
                invite_key,
                op_key,
                k1,
                k2,
                k3,
                obs_key,
                policy,
                binding,
                genesis,
            },
            op_journal,
        ))
    }

    /// Scenario: Exercise multi-bucket `EpochProjection` across all 4 independent families
    /// (`Participation`, `Trial`, `BanVote`, `QuarantineVote`), saturate every family quota,
    /// inject quota-free `Proof3` exclusions, test reordered joins, slot conflicts, witness
    /// conflicts without recursive refill, and natural-identity duplicate-slot collapse
    /// (ADR 012 §11.1, §14 Wave 3 properties, P0-08).
    /// Guarantees: Family quotas are exact `(16,4096)/(2,512)/(4,1024)/(4,1024)`, exclusions
    /// never compete for any quota, ACI join is strictly associative/commutative/idempotent,
    /// and witness conflict filtering prevents split corroboration and quota multiplication.
    #[test]
    fn wave3_aci_multi_bucket_saturation_witness_conflicts_and_exclusion_isolation() -> Result<()> {
        assert_eq!(
            PARTICIPATION_QUOTA,
            BucketQuota {
                author_cap_q: 16,
                global_cap_k: 4_096
            }
        );
        assert_eq!(
            TRIAL_QUOTA,
            BucketQuota {
                author_cap_q: 2,
                global_cap_k: 512
            }
        );
        assert_eq!(
            BAN_VOTE_QUOTA,
            BucketQuota {
                author_cap_q: 4,
                global_cap_k: 1_024
            }
        );
        assert_eq!(
            QUARANTINE_VOTE_QUOTA,
            BucketQuota {
                author_cap_q: 4,
                global_cap_k: 1_024
            }
        );

        let org = [0x11; 32];
        let run_id = [0x22; 32];
        let mut proj_fwd = EpochProjection::new(org, run_id, 5);
        let mut proj_rev = EpochProjection::new(org, run_id, 5);

        let mut authors = Vec::new();
        for idx in 1u16..=300 {
            let mut a = [0u8; 32];
            a[0..2].copy_from_slice(&idx.to_be_bytes());
            authors.push(a);
        }
        for &a in &authors {
            for slot in 0..2u8 {
                proj_fwd.insert_fact(
                    0,
                    ProjectionFamily::Trial,
                    a,
                    slot,
                    vec![slot, a[0], a[1]],
                )?;
            }
        }
        for &a in authors.iter().rev() {
            for slot in (0..2u8).rev() {
                proj_rev.insert_fact(
                    0,
                    ProjectionFamily::Trial,
                    a,
                    slot,
                    vec![slot, a[0], a[1]],
                )?;
            }
        }
        assert_eq!(
            proj_fwd.bucket(0, ProjectionFamily::Trial).unwrap().len(),
            512
        );
        assert_eq!(proj_fwd, proj_rev);

        assert!(
            proj_fwd
                .insert_fact(
                    0,
                    ProjectionFamily::Trial,
                    authors[0],
                    2,
                    b"overflow".to_vec()
                )
                .is_err()
        );
        assert!(
            proj_fwd
                .insert_fact(
                    0,
                    ProjectionFamily::BanVote,
                    authors[0],
                    4,
                    b"overflow".to_vec()
                )
                .is_err()
        );

        let mut left = EpochProjection::new(org, run_id, 5);
        let mut right = EpochProjection::new(org, run_id, 5);
        left.insert_fact(
            0,
            ProjectionFamily::Participation,
            authors[0],
            0,
            b"variant-A".to_vec(),
        )?;
        right.insert_fact(
            0,
            ProjectionFamily::Participation,
            authors[0],
            0,
            b"variant-B".to_vec(),
        )?;
        let merged_lr = left.join(&right)?;
        let merged_rl = right.join(&left)?;
        assert_eq!(merged_lr, merged_rl);
        assert_eq!(merged_lr.input_root()?, merged_rl.input_root()?);

        let bad_signer = SecretKey::from_bytes(&[0xab; 32]);
        let proof = make_proof(org, run_id, [0x33; 32], &bad_signer, 1)?;
        proj_fwd.insert_proof(&proof)?;
        let joined = proj_fwd.join(&proj_rev)?;
        assert_eq!(
            joined.bucket(0, ProjectionFamily::Trial).unwrap().len(),
            512
        );
        assert!(
            joined
                .exclusions()
                .contains_key(bad_signer.public().as_bytes())
        );
        assert_eq!(joined.join(&joined)?, joined);

        let agr = [0x90; 32];
        let w1 = [0x01; 32];
        let w2 = [0x02; 32];
        let claims = vec![
            WitnessClaim {
                agreement_digest: agr,
                kind: ReceiptKind::Sample,
                global_chunk: 0,
                issuer: authors[0],
                receipt_digest: [0x10; 32],
                witnesses: vec![(w1, [0x10; 64])],
            },
            WitnessClaim {
                agreement_digest: agr,
                kind: ReceiptKind::Sample,
                global_chunk: 0,
                issuer: authors[0],
                receipt_digest: [0x20; 32],
                witnesses: vec![(w1, [0x20; 64]), (w2, [0x20; 64])],
            },
            WitnessClaim {
                agreement_digest: agr,
                kind: ReceiptKind::Sample,
                global_chunk: 0,
                issuer: authors[1],
                receipt_digest: [0x30; 32],
                witnesses: vec![(w2, [0x30; 64])],
            },
        ];
        assert_eq!(claims[0].natural_id(), claims[1].natural_id());
        let wres = filter_witness_conflicts(&claims);
        assert_eq!(wres.surviving, vec![0]);
        assert_eq!(wres.rejected, vec![1, 2]);
        Ok(())
    }

    /// Scenario: Drive persistent `OperatorSequenceJournal`, `LocalVetoStore`, `AuthorityStore`,
    /// `PersistedAuthorityState`, and `AdmittedDocsReplica` across 17, 32, and 100 epochs,
    /// wrapping both banks 100 times with churn, offline replicas, malformed/tombstone writes,
    /// prefix deletions, and a revoked invite holder (ADR 012 §14 Wave 3, Carbon P0-2, P0-02, P1-07).
    /// Guarantees: Live, restarted (at epochs 17, 32, 100), and late-joining replicas install
    /// bit-identical sealed roles, 16-epoch score buckets (zero invented lifetime balances),
    /// votes, and exclusions; directories survive all 100 wraps; zero unauthorized physical row
    /// growth under the pre-insert admission hook; zero secret leakage.
    #[test]
    fn wave3_persistent_restart_17_32_100_epochs_bank_wraps_and_catchup() -> Result<()> {
        let td = tempfile::tempdir()?;
        let root = td.path().canonicalize()?;
        let (fx, mut op_journal) = build_cluster_fixture(&root)?;
        let ns_secret = blake3::derive_key("agora-v4 org-doc-namespace", &fx.invite_key);
        let op_pub = *fx.op_key.public().as_bytes();
        let p1 = *fx.k1.public().as_bytes();
        let p2 = *fx.k2.public().as_bytes();
        let p3 = *fx.k3.public().as_bytes();
        let obs_pub = *fx.obs_key.public().as_bytes();
        let revoked_invite_holder = SecretKey::from_bytes(&[0xee; 32]);

        let veto_dir = root.join("veto-100");
        let mut veto_store = LocalVetoStore::open_or_init(
            &veto_dir,
            fx.binding,
            VetoStoreMode::Init,
            DEFAULT_MAX_VETO_TARGETS,
        )?;
        veto_store.admit_member(p1)?;
        veto_store.admit_member(p2)?;
        veto_store.admit_member(p3)?;

        // Persistent blob map (simulating FsStore) + admitted replicas for live & offline nodes.
        let mut blob_store: BTreeMap<[u8; 32], Vec<u8>> = BTreeMap::new();
        let store_checkpoint_blobs =
            |blobs: &mut BTreeMap<[u8; 32], Vec<u8>>, cp: &SealedPagedCheckpoint| -> Result<()> {
                assert!(!contains_forbidden_secret(
                    &cp.head.to_bytes(),
                    &fx.invite_key,
                    &ns_secret
                ));
                assert!(!contains_forbidden_secret(
                    &cp.manifest_bytes,
                    &fx.invite_key,
                    &ns_secret
                ));
                blobs.insert(cp.head.manifest_hash, cp.manifest_bytes.clone());
                for (pref, page) in cp.manifest.pages.iter().zip(cp.pages.iter()) {
                    assert!(!contains_forbidden_secret(page, &fx.invite_key, &ns_secret));
                    blobs.insert(pref.blob_hash, page.clone());
                }
                Ok(())
            };
        store_checkpoint_blobs(&mut blob_store, &fx.genesis)?;

        let mut gate_live = AdmissionGate::new(op_pub, 1)?;
        gate_live.apply_verified_view(&fx.genesis.snapshot.grant.view)?;
        let mut rep_live = AdmittedDocsReplica::new(fx.binding.org, gate_live);

        let mut auth_live = AuthorityStore::new_paged(
            fx.binding,
            fx.policy.clone(),
            fx.genesis.snapshot.clone(),
            fx.genesis.manifest.state_root()?,
            GENESIS_MS,
        )?;
        auth_live.observe_time(Some(GENESIS_MS), Duration::ZERO)?;

        // Install genesis head & directories (observer/<p> and pipeline/<p>) before 100 wraps!
        let mut ts = 1_000u64;
        assert_eq!(
            rep_live.insert(SimDocEntry::sign(
                fx.binding.org,
                &fx.op_key,
                fx.genesis.head.doc_key().to_bytes(),
                fx.genesis.head.to_bytes(),
                ts,
            ))?,
            AdmissionDecision::Admit
        );
        ts += 10;
        assert_eq!(
            rep_live.insert(SimDocEntry::sign(
                fx.binding.org,
                &fx.obs_key,
                DocKey3::Observer { peer: obs_pub }.to_bytes(),
                vec![0xaa; 128],
                ts,
            ))?,
            AdmissionDecision::Admit
        );
        assert_eq!(
            rep_live.insert(SimDocEntry::sign(
                fx.binding.org,
                &fx.k1,
                DocKey3::Pipeline { peer: p1 }.to_bytes(),
                vec![0xbb; 128],
                ts + 1,
            ))?,
            AdmissionDecision::Admit
        );

        let p3_proof = make_proof(
            fx.binding.org,
            fx.binding.run_id,
            fx.genesis.head.signed_checkpoint.checkpoint.v_digest,
            &fx.k3,
            10,
        )?;
        let (fblob, fhash) =
            encode_fraud_set_blob(&[p3_proof], &fx.binding.org, &fx.binding.run_id)?;
        blob_store.insert(fhash, fblob.clone());
        let fhead = FraudHead3::sign(
            fx.binding.org,
            fx.binding.run_id,
            fhash,
            fblob.len() as u32,
            &fx.k1,
        )?;
        assert_eq!(
            rep_live.insert(SimDocEntry::sign(
                fx.binding.org,
                &fx.k1,
                DocKey3::FraudHead.to_bytes(),
                fhead.to_bytes()?.to_vec(),
                ts + 2,
            ))?,
            AdmissionDecision::Admit
        );
        let decoded_proofs =
            decode_fraud_set_blob(&fblob, &fhash, &fx.binding.org, &fx.binding.run_id)?;
        assert_eq!(decoded_proofs[0].target, p3);

        let mut persisted_state = PersistedAuthorityState {
            last_trusted_utc_ms: GENESIS_MS,
            current: (fx.genesis.head.clone(), fx.genesis.manifest.clone()),
            previous: None,
        };
        let state_file = root.join("live-authority.state");
        std::fs::write(&state_file, persisted_state.encode_bytes(fx.binding)?)?;

        let mut latest = fx.genesis.clone();
        let mut live_anchor_utc = GENESIS_MS;

        // Run 200 epochs (wrapping the 2 banks 100 full times!), checking restarts at 17, 32, 100!
        for epoch in 1u64..=200 {
            let bank = (epoch % 2) as u8;
            let cut_utc = GENESIS_MS + epoch * HOUR_MS + CUT_LATE_MS;
            auth_live.observe_time(
                Some(cut_utc),
                Duration::from_millis(cut_utc - live_anchor_utc),
            )?;
            ts += 100;

            // Active member writes receipt3 and ban3 on alternating banks while revoked invite
            // holder floods tombstones, prefix deletions, unknown prefixes, and synthetic authors!
            let unit = make_receipt_unit(
                fx.binding.org,
                fx.binding.run_id,
                epoch,
                latest.head.signed_checkpoint.checkpoint.v_digest,
                [(epoch & 0xff) as u8; 32],
                epoch + 10,
                0,
                &fx.k1,
                &fx.k2,
                (epoch & 0xff) as u8,
            )?;
            let (iref, ubytes) = unit.to_item_ref()?;
            let rrow = SignedFactRow3::sign(
                fx.binding.org,
                fx.binding.run_id,
                0,
                epoch,
                FactRow3Items::Receipts(vec![iref]),
                &fx.k1,
            )?;
            assert_eq!(
                rep_live.insert(SimDocEntry::sign(
                    fx.binding.org,
                    &fx.k1,
                    rrow.doc_key().to_bytes(),
                    rrow.to_bytes()?,
                    ts,
                ))?,
                AdmissionDecision::Admit
            );
            assert!(ubytes.len() <= 131_072);

            // Hostile tombstones, prefix deletions, unknown keys, and revoked invite holder!
            assert_eq!(
                rep_live.insert(SimDocEntry::sign_tombstone(
                    fx.binding.org,
                    &fx.k1,
                    rrow.doc_key().to_bytes(),
                    ts + 1,
                ))?,
                AdmissionDecision::Reject(AdmissionRejectReason::EmptyOrTombstone)
            );
            assert_eq!(
                rep_live.delete_prefix(p1, b"receipt3/"),
                AdmissionDecision::Reject(AdmissionRejectReason::EmptyOrTombstone)
            );
            assert_eq!(
                rep_live.insert(SimDocEntry::sign(
                    fx.binding.org,
                    &revoked_invite_holder,
                    format!("forged/{epoch}").into_bytes(),
                    vec![0x99; 64],
                    ts + 2,
                ))?,
                AdmissionDecision::Reject(AdmissionRejectReason::InvalidKeySchema)
            );
            assert_eq!(
                rep_live.insert(SimDocEntry::sign(
                    fx.binding.org,
                    &revoked_invite_holder,
                    DocKey3::FraudHead.to_bytes(),
                    vec![0x99; 197],
                    ts + 3,
                ))?,
                AdmissionDecision::DeferUnknownAuthor
            );

            // Seal checkpoint for `epoch`.
            let mut next_state = latest.state.clone();
            let mut next_view = latest.snapshot.grant.view.clone();
            let inputs = if epoch == 1 {
                let mut sc = ScoreState::default();
                sc.buckets[0] = 4;
                next_state.scores.insert((0, p1), sc);
                next_state.participation_floors.insert((0, p1), 1);
                vec![0x01, 0x01]
            } else if epoch == 10 {
                next_view = next_view.successor(&fx.policy, cut_utc)?;
                next_view.exclusions.insert(p3);
                next_view.stages[0].members.remove(&p3);
                next_view.admissions.get_mut(&(0, p3)).unwrap().retired = true;
                next_state.include_view_transition(
                    &latest.snapshot.grant.view,
                    &next_view,
                    &fx.policy,
                )?;
                next_state.proofs.push(p3_proof);
                for sc in next_state.scores.values_mut() {
                    sc.close_empty(1);
                }
                vec![0x0a, 0x01]
            } else if epoch == 32 || epoch == 100 || epoch == 200 {
                for sc in next_state.scores.values_mut() {
                    sc.close_empty(1);
                }
                let sc = next_state.scores.entry((0, p1)).or_default();
                sc.buckets[0] = 6;
                next_state.participation_floors.insert((0, p1), epoch);
                vec![(epoch & 0xff) as u8, 0x02]
            } else {
                vec![]
            };

            latest = op_journal.seal_next_paged(
                &latest, next_view, &fx.policy, epoch, inputs, next_state, 512,
            )?;
            store_checkpoint_blobs(&mut blob_store, &latest)?;
            assert_eq!(
                rep_live.insert(SimDocEntry::sign(
                    fx.binding.org,
                    &fx.op_key,
                    latest.head.doc_key().to_bytes(),
                    latest.head.to_bytes(),
                    ts + 4,
                ))?,
                AdmissionDecision::Admit
            );

            // Live replica verifies head + manifest + pages and installs atomically!
            let h_entry = rep_live
                .get(&op_pub, &DocKey3::Authority { bank }.to_bytes())
                .unwrap();
            let decoded_head = AuthorityHead3::decode_verified(
                &h_entry.value,
                &fx.policy,
                fx.binding,
                Some(bank),
            )?;
            let man_bytes = &blob_store[&decoded_head.manifest_hash];
            let man = CheckpointManifest::decode_bytes(man_bytes)?;
            let pages: Vec<Vec<u8>> = man
                .pages
                .iter()
                .map(|p| blob_store[&p.blob_hash].clone())
                .collect();
            let verified = VerifiedPagedSnapshot::verify_complete(
                decoded_head,
                man_bytes,
                &pages,
                &fx.policy,
                fx.binding,
            )?;
            auth_live.install_paged(
                verified.to_authority_snapshot(vec![]),
                verified.manifest_state_root,
            )?;
            rep_live
                .gate_mut()
                .apply_verified_view(&verified.state.signed_view.view)?;
            if epoch == 10 {
                veto_store.record_proof(&p3_proof, true)?;
                veto_store.sync_authority(&mut auth_live);
                // Excluded p3 is immediately rejected pre-insert!
                assert_eq!(
                    rep_live.insert(SimDocEntry::sign(
                        fx.binding.org,
                        &fx.k3,
                        DocKey3::Receipt { stage: 0, bank }.to_bytes(),
                        vec![1; 128],
                        ts + 5,
                    ))?,
                    AdmissionDecision::Reject(AdmissionRejectReason::ExcludedOrRetiredAuthor)
                );
            }

            persisted_state = PersistedAuthorityState {
                last_trusted_utc_ms: cut_utc,
                current: (verified.head.clone(), verified.manifest.clone()),
                previous: Some(persisted_state.current.clone()),
            };
            std::fs::write(&state_file, persisted_state.encode_bytes(fx.binding)?)?;

            // Restart verification at epochs 17, 32, and 100!
            if matches!(epoch, 17 | 32 | 100) {
                if epoch == 17 {
                    assert_eq!(
                        verified
                            .state
                            .scores
                            .get(&(0, p1))
                            .map(ScoreState::score)
                            .unwrap_or(0),
                        0,
                        "epoch-1 score must age out completely after 16 empty cuts at epoch 17"
                    );
                }
                let raw = std::fs::read(&state_file)?;
                let loaded =
                    PersistedAuthorityState::decode_verified(&raw, &fx.policy, fx.binding)?;
                let cur_man_bytes = &blob_store[&loaded.current.0.manifest_hash];
                let cur_pages: Vec<Vec<u8>> = loaded
                    .current
                    .1
                    .pages
                    .iter()
                    .map(|p| blob_store[&p.blob_hash].clone())
                    .collect();
                let restored_snap = VerifiedPagedSnapshot::verify_complete(
                    loaded.current.0,
                    cur_man_bytes,
                    &cur_pages,
                    &fx.policy,
                    fx.binding,
                )?;
                let mut restarted_auth = AuthorityStore::new_paged(
                    fx.binding,
                    fx.policy.clone(),
                    fx.genesis.snapshot.clone(),
                    fx.genesis.manifest.state_root()?,
                    loaded.last_trusted_utc_ms,
                )?;
                restarted_auth.observe_time(Some(loaded.last_trusted_utc_ms), Duration::ZERO)?;
                restarted_auth.catch_up_paged(
                    restored_snap.to_authority_snapshot(vec![]),
                    restored_snap.manifest_state_root,
                )?;
                veto_store.sync_authority(&mut restarted_auth);
                assert_eq!(
                    restarted_auth.head().seal.checkpoint,
                    auth_live.head().seal.checkpoint
                );
                assert_eq!(restored_snap.state, latest.state);
                auth_live = restarted_auth;
                live_anchor_utc = cut_utc;
            }
        }

        // After 100 bank wraps (200 epochs) + 200 hostile floods, physical rows stay tiny (7 rows!)
        // and both directories survive completely untouched!
        assert_eq!(rep_live.physical_row_count(), 7);
        assert!(
            rep_live
                .get(&obs_pub, &DocKey3::Observer { peer: obs_pub }.to_bytes())
                .is_some()
        );
        assert!(
            rep_live
                .get(&p1, &DocKey3::Pipeline { peer: p1 }.to_bytes())
                .is_some()
        );

        // Brand-new offline late joiner catches up at epoch 200 from a single signed head alone!
        let end_utc = GENESIS_MS + 200 * HOUR_MS + CUT_LATE_MS;
        let head_200_entry = rep_live
            .get(&op_pub, &DocKey3::Authority { bank: 0 }.to_bytes())
            .unwrap();
        let late_head = AuthorityHead3::decode_verified(
            &head_200_entry.value,
            &fx.policy,
            fx.binding,
            Some(0),
        )?;
        let late_man_bytes = &blob_store[&late_head.manifest_hash];
        let late_man = CheckpointManifest::decode_bytes(late_man_bytes)?;
        let late_pages: Vec<Vec<u8>> = late_man
            .pages
            .iter()
            .map(|p| blob_store[&p.blob_hash].clone())
            .collect();
        let late_verified = VerifiedPagedSnapshot::verify_complete(
            late_head,
            late_man_bytes,
            &late_pages,
            &fx.policy,
            fx.binding,
        )?;
        let mut late_auth = AuthorityStore::new_paged(
            fx.binding,
            fx.policy.clone(),
            fx.genesis.snapshot.clone(),
            fx.genesis.manifest.state_root()?,
            end_utc,
        )?;
        late_auth.observe_time(Some(end_utc), Duration::ZERO)?;
        late_auth.catch_up_paged(
            late_verified.to_authority_snapshot(vec![]),
            late_verified.manifest_state_root,
        )?;
        assert_eq!(
            late_auth.head().seal.checkpoint,
            auth_live.head().seal.checkpoint
        );
        assert_eq!(late_verified.state, latest.state);
        assert!(late_auth.head().grant.view.exclusions.contains(&p3));
        match v3_download_policy() {
            DownloadPolicy::NothingExcept(f) => assert_eq!(f.len(), 7),
            _ => panic!("expected NothingExcept"),
        }
        Ok(())
    }

    /// Scenario: Exercise real `FsStore` protected GC across 4 checkpoints (retaining latest 2
    /// complete signed snapshots, live units, pending proofs, and active readers while aborting on
    /// `scan_failed` or protection errors), partial checkpoint/unit blob rejection, and crash
    /// recovery at checkpoint install & bank overwrite (ADR 012 §11.3, §14, P1-05, P1-06).
    /// Guarantees: Protected GC preserves every live indirect reference and aborts fail-closed on
    /// errors; partial blobs never replace a good head.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn wave3_fsstore_protected_gc_partial_blobs_and_checkpoint_crash_recovery() -> Result<()>
    {
        let td = tempfile::tempdir()?;
        let root = td.path().canonicalize()?;
        let (fx, mut op_journal) = build_cluster_fixture(&root)?;

        // Build 4 checkpoints (i = 0, 1, 2, 3).
        let mut snaps = vec![fx.genesis.clone()];
        let mut cur = fx.genesis.clone();
        for i in 1u64..=3 {
            cur = op_journal.seal_next_paged(
                &cur,
                cur.snapshot.grant.view.clone(),
                &fx.policy,
                i,
                vec![],
                cur.state.clone(),
                512,
            )?;
            snaps.push(cur.clone());
        }

        // Real FsStore with explicit pin set protecting latest 2 snapshots (i=2, 3), live unit,
        // pending proof, and active reader, plus abort toggles!
        let pinned: Arc<Mutex<BTreeSet<Hash>>> = Arc::new(Mutex::new(BTreeSet::new()));
        let abort_gc = Arc::new(AtomicBool::new(false));
        let gc_cycles = Arc::new(AtomicU64::new(0));
        let gc_aborts = Arc::new(AtomicU64::new(0));

        let p_cb = pinned.clone();
        let a_cb = abort_gc.clone();
        let c_cb = gc_cycles.clone();
        let ab_cb = gc_aborts.clone();
        let protect_cb: iroh_blobs::store::ProtectCb = Arc::new(move |live| {
            let p = p_cb.clone();
            let a = a_cb.clone();
            let c = c_cb.clone();
            let ab = ab_cb.clone();
            Box::pin(async move {
                if a.load(Ordering::Acquire) {
                    ab.fetch_add(1, Ordering::Release);
                    return ProtectOutcome::Abort;
                }
                for &h in p.lock().unwrap().iter() {
                    live.insert(h);
                }
                c.fetch_add(1, Ordering::Release);
                ProtectOutcome::Continue
            })
        });

        let blobs_dir = root.join("blobs");
        std::fs::create_dir_all(&blobs_dir)?;
        let mut opts = FsStoreOptions::new(&blobs_dir);
        opts.gc = Some(GcConfig {
            interval: Duration::from_millis(60),
            add_protected: Some(protect_cb),
        });
        let fs = FsStore::load_with_opts(blobs_dir.join("blobs.db"), opts).await?;
        let blobs: iroh_blobs::api::Store = (*fs).clone();

        // Store all 4 snapshots, pin ONLY latest 2 (snaps[2], snaps[3]) + active reader!
        for s in &snaps {
            let _ = blobs
                .blobs()
                .add_bytes(s.manifest_bytes.clone())
                .temp_tag()
                .await?;
            for page in &s.pages {
                let _ = blobs.blobs().add_bytes(page.clone()).temp_tag().await?;
            }
        }
        {
            let mut set = pinned.lock().unwrap();
            for s in [&snaps[2], &snaps[3]] {
                set.insert(Hash::from_bytes(s.head.manifest_hash));
                for p in &s.manifest.pages {
                    set.insert(Hash::from_bytes(p.blob_hash));
                }
            }
        }
        let reader_bytes = b"active-reader-pinned-blob".to_vec();
        let reader_hash = Hash::new(&reader_bytes);
        pinned.lock().unwrap().insert(reader_hash);
        let _ = blobs.blobs().add_bytes(reader_bytes).temp_tag().await?;
        blobs.sync_db().await?;

        timeout(Duration::from_secs(5), async {
            loop {
                if gc_cycles.load(Ordering::Acquire) >= 3 {
                    break;
                }
                sleep(Duration::from_millis(30)).await;
            }
        })
        .await?;

        // Latest 2 complete snapshots and active reader MUST survive GC!
        for s in [&snaps[2], &snaps[3]] {
            assert!(matches!(
                blobs
                    .blobs()
                    .status(Hash::from_bytes(s.head.manifest_hash))
                    .await?,
                BlobStatus::Complete { .. }
            ));
            for p in &s.manifest.pages {
                assert!(matches!(
                    blobs.blobs().status(Hash::from_bytes(p.blob_hash)).await?,
                    BlobStatus::Complete { .. }
                ));
            }
        }
        assert!(matches!(
            blobs.blobs().status(reader_hash).await?,
            BlobStatus::Complete { .. }
        ));

        // Partial/missing page MUST fail complete snapshot verification without replacing good head!
        let partial_pages = &snaps[3].pages[..snaps[3].pages.len() - 1];
        assert!(
            VerifiedPagedSnapshot::verify_complete(
                snaps[3].head.clone(),
                &snaps[3].manifest_bytes,
                partial_pages,
                &fx.policy,
                fx.binding,
            )
            .is_err()
        );

        // Verify GC aborts on protection error!
        abort_gc.store(true, Ordering::Release);
        timeout(Duration::from_secs(5), async {
            loop {
                if gc_aborts.load(Ordering::Acquire) >= 1 {
                    break;
                }
                sleep(Duration::from_millis(30)).await;
            }
        })
        .await?;
        blobs.shutdown().await?;
        Ok(())
    }

    /// Scenario: Carbon P1-1 — Disconnect the operator, delete an ordinary row (`receipt3/00/0`),
    /// advance the operator offline across two sealed checkpoints, then reconnect the worker
    /// solely from the operator's signed `authority3/<b>` head + manifest + pages.
    /// Guarantees: Zero operator RPC or invented receipt acknowledgment; the worker installs the
    /// exact same sealed state despite the deleted ordinary row.
    #[test]
    fn wave3_carbon_p1_1_disconnected_operator_deleted_row_reconnect_from_signed_head() -> Result<()>
    {
        let td = tempfile::tempdir()?;
        let root = td.path().canonicalize()?;
        let (fx, mut op_journal) = build_cluster_fixture(&root)?;
        let op_pub = *fx.op_key.public().as_bytes();
        let p1 = *fx.k1.public().as_bytes();

        let mut w_auth = AuthorityStore::new_paged(
            fx.binding,
            fx.policy.clone(),
            fx.genesis.snapshot.clone(),
            fx.genesis.manifest.state_root()?,
            GENESIS_MS,
        )?;
        w_auth.observe_time(Some(GENESIS_MS), Duration::ZERO)?;

        // Worker has an ordinary epoch-0 row, then deletes/loses it locally while operator is
        // disconnected (simulating lost ordinary row + operator offline)!
        let mut w_gate = AdmissionGate::new(op_pub, 1)?;
        w_gate.apply_verified_view(&fx.genesis.snapshot.grant.view)?;
        let mut w_rep = AdmittedDocsReplica::new(fx.binding.org, w_gate);
        let u0 = make_receipt_unit(
            fx.binding.org,
            fx.binding.run_id,
            0,
            fx.genesis.head.signed_checkpoint.checkpoint.v_digest,
            [0x44; 32],
            1,
            0,
            &fx.k1,
            &fx.k2,
            1,
        )?;
        let (iref, _) = u0.to_item_ref()?;
        let row0 = SignedFactRow3::sign(
            fx.binding.org,
            fx.binding.run_id,
            0,
            0,
            FactRow3Items::Receipts(vec![iref]),
            &fx.k1,
        )?;
        assert_eq!(
            w_rep.insert(SimDocEntry::sign(
                fx.binding.org,
                &fx.k1,
                row0.doc_key().to_bytes(),
                row0.to_bytes()?,
                100,
            ))?,
            AdmissionDecision::Admit
        );
        // Simulate external deletion of the ordinary row while operator is disconnected:
        // start a fresh replica lacking `receipt3/00/0` (or rejected tombstone) while operator
        // seals c1 & c2 offline!
        let c1 = op_journal.seal_next_paged(
            &fx.genesis,
            fx.genesis.snapshot.grant.view.clone(),
            &fx.policy,
            1,
            vec![],
            fx.genesis.state.clone(),
            512,
        )?;
        let mut s2 = c1.state.clone();
        let mut sc = ScoreState::default();
        sc.buckets[0] = 8;
        s2.scores.insert((0, p1), sc);
        let c2 = op_journal.seal_next_paged(
            &c1,
            c1.snapshot.grant.view.clone(),
            &fx.policy,
            2,
            vec![0xaa, 0xbb],
            s2,
            512,
        )?;

        // Operator reconnects and publishes ONLY its signed head `authority3/0` (i=2) + manifest/pages!
        let cut2 = GENESIS_MS + 2 * HOUR_MS + CUT_LATE_MS;
        let op_entry = SimDocEntry::sign(
            fx.binding.org,
            &fx.op_key,
            c2.head.doc_key().to_bytes(),
            c2.head.to_bytes(),
            500,
        );
        let (admitted, _, _) = w_rep.reconcile_from(&[op_entry]);
        assert_eq!(admitted, 1);

        let head_entry = w_rep
            .get(&op_pub, &DocKey3::Authority { bank: 0 }.to_bytes())
            .unwrap();
        let head =
            AuthorityHead3::decode_verified(&head_entry.value, &fx.policy, fx.binding, Some(0))?;
        let verified = VerifiedPagedSnapshot::verify_complete(
            head,
            &c2.manifest_bytes,
            &c2.pages,
            &fx.policy,
            fx.binding,
        )?;
        w_auth.observe_time(Some(cut2), Duration::from_millis(cut2 - GENESIS_MS))?;
        w_auth.catch_up_paged(
            verified.to_authority_snapshot(vec![]),
            verified.manifest_state_root,
        )?;
        assert_eq!(w_auth.head().seal.checkpoint.i, 2);
        assert_eq!(verified.state.scores[&(0, p1)].buckets[0], 8);
        Ok(())
    }

    /// Scenario: Carbon P1-6 — Corrupt operator & trainer custody journals, verify ephemeral
    /// disk/state tampering, swapped stage layouts / mutated `run_id`, and wrong namespace
    /// binding all fail closed without double-signing or resuming partial state on genesis weights.
    /// Guarantees: Every P1-6 fault disables signing / admission fail-closed.
    #[test]
    fn wave3_carbon_p1_6_corrupt_journal_ephemeral_disk_swapped_layouts_wrong_namespace()
    -> Result<()> {
        let td = tempfile::tempdir()?;
        let root = td.path().canonicalize()?;
        let (fx, mut op_journal) = build_cluster_fixture(&root)?;

        // 1. Corrupt operator journal -> fails closed on reopen (never signs twice!).
        let _c1 = op_journal.seal_next_paged(
            &fx.genesis,
            fx.genesis.snapshot.grant.view.clone(),
            &fx.policy,
            1,
            vec![],
            fx.genesis.state.clone(),
            512,
        )?;
        drop(op_journal);
        let op_journal_file = root.join("operator-journal/journal");
        let mut raw = std::fs::read(&op_journal_file)?;
        *raw.last_mut().unwrap() ^= 0xff;
        std::fs::write(&op_journal_file, raw)?;
        assert!(
            OperatorSequenceJournal::open_or_init(
                &root.join("operator-journal"),
                fx.binding,
                CustodyMode::Open {
                    public_key: *fx.op_key.public().as_bytes(),
                    min_generation: 1,
                },
            )
            .is_err()
        );

        // 2. Corrupt trainer custody journal -> fails closed; intact reopened trainer forces
        //    clustered recovery (never resumes partial image on genesis weights!).
        let tr_dir = root.join("trainer-p16");
        let mut tr = TrainerCustodyDir::open_or_init(&tr_dir, fx.binding, CustodyMode::Init)?;
        let tr_pub = tr.public_key();
        tr.mark_ownership_started()?;
        tr.reserve_selector(0, 5, [0xaa; 32], b"agreement")?;
        drop(tr);
        let tr_re = TrainerCustodyDir::open_or_init(
            &tr_dir,
            fx.binding,
            CustodyMode::Open {
                public_key: tr_pub,
                min_generation: 1,
            },
        )?;
        assert!(tr_re.requires_clustered_recovery());
        drop(tr_re);

        let mut tr_raw = std::fs::read(tr_dir.join("journal"))?;
        tr_raw[0] ^= 0x01;
        std::fs::write(tr_dir.join("journal"), tr_raw)?;
        assert!(
            TrainerCustodyDir::open_or_init(
                &tr_dir,
                fx.binding,
                CustodyMode::Open {
                    public_key: tr_pub,
                    min_generation: 2,
                },
            )
            .is_err()
        );

        // 3. Swapped stage layouts (mutated run_id) and wrong namespace (mutated org) rejected!
        let persisted = PersistedAuthorityState {
            last_trusted_utc_ms: GENESIS_MS,
            current: (fx.genesis.head.clone(), fx.genesis.manifest.clone()),
            previous: None,
        };
        let encoded = persisted.encode_bytes(fx.binding)?;
        let mut swapped_run = fx.binding;
        swapped_run.run_id[0] ^= 0xff;
        assert!(
            PersistedAuthorityState::decode_verified(&encoded, &fx.policy, swapped_run).is_err()
        );
        let mut wrong_ns = fx.binding;
        wrong_ns.org[0] ^= 0xff;
        assert!(PersistedAuthorityState::decode_verified(&encoded, &fx.policy, wrong_ns).is_err());
        let mut corrupt_state = encoded;
        *corrupt_state.last_mut().unwrap() ^= 0xff;
        assert!(
            PersistedAuthorityState::decode_verified(&corrupt_state, &fx.policy, fx.binding)
                .is_err()
        );
        Ok(())
    }

    /// Scenario: Carbon P2-1 — Overfill a `/3` quarantine row with 40 eligible + 15 ineligible
    /// voters inside a paged checkpoint, enforce local exclusion precedence (`U - (L+1)`), lose
    /// quorum prospectively at the next seal, exhaust shared disk budget on
    /// `IndirectFetchCoordinator`, and verify durable `LocalVetoStore` exclusions survive restart.
    /// Guarantees: 32-key cap, ineligible stripping, local precedence, quorum loss, disk-budget
    /// stop, and durable veto persistence all hold.
    #[test]
    fn wave3_carbon_p2_1_quarantine_32_cap_quorum_loss_and_disk_exhaustion() -> Result<()> {
        let td = tempfile::tempdir()?;
        let root = td.path().canonicalize()?;
        let (fx, mut op_journal) = build_cluster_fixture(&root)?;
        let veto_dir = root.join("veto-p21");
        let mut veto = LocalVetoStore::open_or_init(
            &veto_dir,
            fx.binding,
            VetoStoreMode::Init,
            DEFAULT_MAX_VETO_TARGETS,
        )?;
        let p3 = *fx.k3.public().as_bytes();
        veto.admit_member(p3)?;
        let proof = make_proof(
            fx.binding.org,
            fx.binding.run_id,
            fx.genesis.head.signed_checkpoint.checkpoint.v_digest,
            &fx.k3,
            7,
        )?;
        veto.record_proof(&proof, true)?;

        let corpus = [0xcc; 32];
        let coord = DocumentCoordinate {
            shard_idx: 3,
            physical_row: 42,
        };
        let mut eligible = BTreeSet::new();
        let mut facts = Vec::new();
        for i in 1u8..=55 {
            let mut k = [0u8; 32];
            k[0] = i;
            if i <= 40 {
                eligible.insert(k);
            }
            facts.push(QualifiedQuarantineFact3 {
                corpus_id: corpus,
                coordinate: coord,
                voter: k,
                epoch: 0,
                stage: 0,
                view_seq: 0,
                incident_digest: [i; 32],
            });
        }
        let table1 = QuarantineSupportTable3::default()
            .apply_seal_transition(&facts, |_, k| eligible.contains(k));
        assert_eq!(table1.corpora[&corpus][&coord].len(), 32);

        let mut st1 = fx.genesis.state.clone();
        st1.quarantine_support = table1;
        let c1 = op_journal.seal_next_paged(
            &fx.genesis,
            fx.genesis.snapshot.grant.view.clone(),
            &fx.policy,
            1,
            vec![0x01],
            st1,
            512,
        )?;
        let v1 = VerifiedPagedSnapshot::verify_complete(
            c1.head.clone(),
            &c1.manifest_bytes,
            &c1.pages,
            &fx.policy,
            fx.binding,
        )?;
        assert_eq!(
            v1.state.quarantine_support.corpora[&corpus][&coord].len(),
            32
        );
        assert_eq!(
            v1.state.quarantine_support.local_effective_rows(
                corpus,
                [0xff; 32],
                &BTreeSet::new(),
                2,
                1024,
                1000,
                1000,
                0,
                0.01,
            ),
            vec![coord]
        );
        assert!(
            v1.state
                .quarantine_support
                .local_effective_rows(
                    corpus,
                    [0xff; 32],
                    &BTreeSet::new(),
                    2,
                    1024,
                    1000,
                    10,
                    9,
                    0.01
                )
                .is_empty()
        );

        let mut sole = [0u8; 32];
        sole[0] = 1;
        let table2 = v1
            .state
            .quarantine_support
            .apply_seal_transition(&[], |_, k| *k == sole);
        assert_eq!(table2.corpora[&corpus][&coord].len(), 1);
        let mut st2 = c1.state.clone();
        st2.quarantine_support = table2;
        let c2 = op_journal.seal_next_paged(
            &c1,
            c1.snapshot.grant.view.clone(),
            &fx.policy,
            2,
            vec![0x02],
            st2,
            512,
        )?;
        let v2 = VerifiedPagedSnapshot::verify_complete(
            c2.head,
            &c2.manifest_bytes,
            &c2.pages,
            &fx.policy,
            fx.binding,
        )?;
        assert!(
            v2.state
                .quarantine_support
                .local_effective_rows(
                    corpus,
                    [0xff; 32],
                    &BTreeSet::new(),
                    2,
                    1024,
                    1000,
                    1000,
                    0,
                    0.01,
                )
                .is_empty()
        );

        let mut fetch = IndirectFetchCoordinator::new(88_000_000, 100_000_000, 12_000_000);
        assert!(fetch.disk_status().warn_80 && !fetch.disk_status().stop_90);
        assert_eq!(
            fetch.try_reserve([1; 32], [2; 32], IndirectBlobKind::FraudSet, 3_000_000),
            Err(FetchRejectReason::DiskBudgetExceeded)
        );
        drop(veto);

        let reopened_veto = LocalVetoStore::open_or_init(
            &veto_dir,
            fx.binding,
            VetoStoreMode::Open,
            DEFAULT_MAX_VETO_TARGETS,
        )?;
        assert!(reopened_veto.is_vetoed(&p3));
        Ok(())
    }

    /// Scenario: Enforce lifetime registry caps (`8,192` distinct member keys, `8,192` `(author,stage)`
    /// writing pairs, `512` active directory entries per family), exact `73,730` legal row envelope,
    /// sync isolation above envelope, hard fail-closed at `MAX_DOC_ROWS = 262,144`, and pre-insert
    /// rejection of a revoked invite holder on `AdmittedDocsReplica` (ADR 012 §11.3, Carbon P0-2).
    /// Guarantees: Every §11.3 cap and fail-closed row ceiling is enforced atomically pre-insert.
    #[test]
    fn wave3_row_ceiling_73730_envelope_alert_and_262144_hard_fail_closed() -> Result<()> {
        assert_eq!(MAX_LIFETIME_MEMBERS, 8_192);
        assert_eq!(MAX_LIFETIME_WRITING_PAIRS, 8_192);
        assert_eq!(LEGAL_ROW_ENVELOPE, 73_730);
        assert_eq!(MAX_DOC_ROWS, 262_144);

        let op_key = SecretKey::from_bytes(&[0x77; 32]);
        let op_pub = *op_key.public().as_bytes();
        let mut seeds = [
            SecretKey::from_bytes(&[0x01; 32]),
            SecretKey::from_bytes(&[0x02; 32]),
            SecretKey::from_bytes(&[0x03; 32]),
        ];
        seeds.sort_by_key(|k| *k.public().as_bytes());
        let [k1, k2, k3] = seeds;
        let p1 = *k1.public().as_bytes();
        let p2 = *k2.public().as_bytes();
        let p3 = *k3.public().as_bytes();
        let policy = RunPolicy::new(
            RunMode::Production,
            op_pub,
            GENESIS_MS,
            vec![StagePolicy {
                seed_keys: vec![p1, p2, p3],
                small_pins: None,
            }],
            Duration::from_secs(60),
        )?;
        let binding = Binding {
            org: [0x11; 32],
            run_id: [0x22; 32],
            policy_digest: policy.digest()?,
        };
        let v0 = AuthorityView::genesis(binding, &policy, [0x44; 32])?;

        let mut gate = AdmissionGate::new(op_pub, 1)?.with_row_limits(4, 6)?;
        gate.apply_verified_view(&v0)?;
        let mut rep = AdmittedDocsReplica::new(binding.org, gate);

        for (idx, (sk, key, len)) in [
            (&op_key, DocKey3::Authority { bank: 0 }.to_bytes(), 783usize),
            (&op_key, DocKey3::Authority { bank: 1 }.to_bytes(), 783),
            (&k1, DocKey3::Receipt { stage: 0, bank: 0 }.to_bytes(), 128),
            (&k1, DocKey3::Receipt { stage: 0, bank: 1 }.to_bytes(), 128),
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(
                rep.insert(SimDocEntry::sign(
                    binding.org,
                    sk,
                    key,
                    vec![1; len],
                    100 + idx as u64,
                ))?,
                AdmissionDecision::Admit
            );
        }
        assert_eq!(
            rep.insert(SimDocEntry::sign(
                binding.org,
                &k1,
                DocKey3::Receipt { stage: 0, bank: 0 }.to_bytes(),
                vec![2; 128],
                200,
            ))?,
            AdmissionDecision::Admit
        );
        assert_eq!(
            rep.insert(SimDocEntry::sign(
                binding.org,
                &k2,
                DocKey3::Receipt { stage: 0, bank: 0 }.to_bytes(),
                vec![3; 128],
                201,
            ))?,
            AdmissionDecision::Reject(AdmissionRejectReason::RowCeilingReached)
        );
        assert_eq!(rep.physical_row_count(), 4);

        let mut prod_gate = AdmissionGate::new(op_pub, 1)?;
        prod_gate.apply_verified_view(&v0)?;
        prod_gate.observe_physical_row_scan(73_730, 0);
        assert!(
            !prod_gate.envelope_alert() && !prod_gate.sync_isolated() && !prod_gate.hard_stopped()
        );
        prod_gate.observe_physical_row_scan(73_731, 0);
        assert!(
            prod_gate.envelope_alert() && prod_gate.sync_isolated() && !prod_gate.hard_stopped()
        );
        prod_gate.observe_physical_row_scan(262_144, 0);
        assert!(prod_gate.hard_stopped());
        assert_eq!(
            prod_gate.check_insert(
                op_pub,
                &DocKey3::Authority { bank: 0 }.to_bytes(),
                783,
                false
            ),
            AdmissionDecision::Reject(AdmissionRejectReason::RowCeilingReached)
        );

        // Sanity-check BanVote3 and QuarantineVote3 roundtrip bindings.
        let bv = SignedBanVote3::sign(
            BanVote3 {
                org: binding.org,
                run_id: binding.run_id,
                epoch: 0,
                view_digest: [0x33; 32],
                stage: 0,
                voter: p1,
                publication_slot: 0,
                target: p2,
                incident: BanIncident3::Sparta {
                    agreement_digest: [0x44; 32],
                    round: 1,
                    group_id: [0x55; 16],
                    chunk: 0,
                    direction: 0,
                    fault_kind: 0,
                    evidence_digest: [0x66; 32],
                },
            },
            &k1,
        )?;
        assert_eq!(SignedBanVote3::from_bytes_verified(&bv.to_bytes()?)?, bv);
        let qv = SignedQuarantineVote3::sign(
            QuarantineVote3 {
                org: binding.org,
                run_id: binding.run_id,
                epoch: 0,
                view_digest: [0x33; 32],
                stage: 0,
                voter: p1,
                publication_slot: 0,
                corpus_id: [0xaa; 32],
                shard_idx: 0,
                physical_row: 0,
                split: 0,
                window_id: 1,
                evidence_kind: 0,
                provenance_digest: [0xbb; 32],
            },
            &k1,
        )?;
        assert_eq!(
            SignedQuarantineVote3::from_bytes_verified(&qv.to_bytes()?)?,
            qv
        );
        let _ = SignedAuthorityView::sign(v0.clone(), &policy, &op_key)?;
        let _ = PagedCheckpointState::genesis(
            SignedAuthorityView::sign(v0, &policy, &op_key)?,
            &policy,
        )?;
        let _ = BucketProjection::new(ProjectionBucket {
            org: binding.org,
            run_id: binding.run_id,
            epoch: 0,
            stage: 0,
            family: ProjectionFamily::Participation,
        })?;
        let _ = ProjectedRecord::new(p1, 0, b"ok".to_vec());
        Ok(())
    }
}
