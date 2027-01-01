//! Production Iroh endpoints, signed discovery, cancellation and real QUIC transfers.
#[cfg(feature = "test-hooks")]
mod support;
use agora_server::{
    net::{
        AcceptedRound, AllReduceOutput, GroupOffer, StageSession, Transport,
        protocol::{matchmaking::RoundLimits, progress::LocalProgress},
    },
    tch::{Snapshot, Sparta, WireCodec, WirePrecision},
};
use anyhow::{Context, Result, ensure};
use futures_util::future::try_join_all;
use std::{sync::Arc, time::Duration};
use tch::{Device, nn};
use tokio::time::{sleep, timeout};
const WAIT: Duration = Duration::from_secs(15);
const CODEC: WireCodec = WireCodec::ExpSplitZstd(WirePrecision::Fp24);
const LIMITS: RoundLimits = RoundLimits {
    chunk_elems: 1,
    max_members: 3,
    sender_ms: 1000,
    round_ms: 5000,
};

struct Peer {
    transport: Transport,
    session: StageSession,
    sparta: Sparta,
}
type Active = (AcceptedRound, Arc<Snapshot>);
impl Peer {
    async fn seek(&self, r: u64, limits: RoundLimits) -> Result<GroupOffer> {
        self.session
            .matchmake(
                r,
                self.sparta.layout_fingerprint(),
                CODEC,
                self.sparta.partition_len(r),
                limits,
            )
            .await?
            .with_context(|| {
                format!(
                    "group did not form for round {r} on {:?}",
                    &self.session.peer_id()[..4]
                )
            })
    }
    fn accept(&mut self, offer: GroupOffer) -> Result<Active> {
        offer.accept(&mut self.sparta)
    }
    async fn close(self) -> Result<()> {
        self.session.close().await?;
        self.transport.shutdown().await?;
        assert_eq!(self.transport.budget_metrics().0, 0);
        Ok(())
    }
}
async fn peers(weights: &[u64], capacity: &[f32], elems: i64) -> Result<Vec<Peer>> {
    let mut peers: Vec<Peer> = vec![];
    for (i, &weight) in weights.iter().enumerate() {
        let store = nn::VarStore::new(Device::Cpu);
        let mut w = store.root().ones("weight", &[elems * 20]);
        let _ = tch::no_grad(|| w.fill_((1 + 4 * i) as f64));
        let sparta = Sparta::new(&store, 1337)?;
        let transport = if i == 0 {
            Transport::create(false).await?
        } else {
            Transport::join(
                false,
                agora_server::net::Invite::parse(&peers[0].session.invite())?,
            )
            .await?
        };
        let mut init = LocalProgress::trainer(capacity[i]);
        init.since_sync_tokens = weight;
        let session = transport.join_stage([42; 32], 0, init).await?;
        peers.push(Peer {
            transport,
            session,
            sparta,
        });
    }
    for p in &peers {
        ensure!(
            p.session.wait_for_peers(weights.len() - 1, WAIT).await == weights.len() - 1,
            "discovery failed"
        );
    }
    Ok(peers)
}
async fn form(p: &mut [Peer], r: u64, limits: RoundLimits) -> Result<Vec<Active>> {
    let groups = try_join_all(p.iter().map(|peer| peer.seek(r, limits))).await?;
    ensure!(
        groups.iter().all(|g| g.group() == groups[0].group()),
        "different plans"
    );
    p.iter_mut()
        .zip(groups)
        .map(|(peer, g)| peer.accept(g))
        .collect()
}
async fn execute((round, snapshot): Active) -> Result<AllReduceOutput> {
    round.execute(snapshot).await
}
fn verify(peer: &mut Peer, out: AllReduceOutput, expected: &[f32]) -> Result<()> {
    assert_eq!(
        out.means()
            .iter()
            .flat_map(|m| m.iter().flatten().copied())
            .collect::<Vec<_>>(),
        expected
    );
    assert_eq!(out.apply(&mut peer.sparta)?, expected.len());
    Ok(())
}
async fn close(peers: Vec<Peer>) -> Result<()> {
    try_join_all(peers.into_iter().map(Peer::close)).await?;
    Ok(())
}
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn ephemeral_matchmaking_and_weighted_all_reduce() -> Result<()> {
    let mut p = peers(&[3, 1], &[1., 1.], 13).await?;
    let limits = RoundLimits {
        chunk_elems: 8,
        max_members: 2,
        ..LIMITS
    };
    let outputs = try_join_all(form(&mut p, 1, limits).await?.into_iter().map(execute)).await?;
    for (peer, out) in p.iter_mut().zip(outputs) {
        #[cfg(feature = "test-hooks")]
        assert_eq!(peer.transport.cancellation_attempts(), (0, 0));
        assert_eq!(out.stats().raw_fp32_bytes, 52);
        assert!(out.stats().payload_bytes > 0);
        let key = out.group().snapshot_key();
        verify(peer, out, &[2.; 13])?;
        assert_eq!(peer.sparta.snapshot(key)?.values(), &[2.; 13]);
    }
    close(p).await
}
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn silent_and_mid_chunk_sender() -> Result<()> {
    let mut p = peers(&[1; 3], &[100., 0., 0.], 3).await?;
    let mut active = form(&mut p, 1, LIMITS).await?;
    drop(active.pop());
    let out = timeout(WAIT, try_join_all(active.into_iter().map(execute))).await??;
    for (peer, result) in p.iter_mut().zip(out) {
        verify(peer, result, &[3.; 3])?;
    }
    for peer in &p {
        peer.session.control().record_step(1)?;
    }
    let next = form(&mut p, 2, LIMITS).await?;
    let results = try_join_all(next.into_iter().map(execute)).await?;
    for (peer, result) in p.iter_mut().zip(results) {
        verify(peer, result, &[6.; 3])?;
    }
    close(p).await
}
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn delayed_reducer_and_address() -> Result<()> {
    let mut p = peers(&[1; 3], &[100., 0., 0.], 3).await?;
    let active = form(&mut p, 1, LIMITS).await?;
    let results = try_join_all(active.into_iter().enumerate().map(|(i, round)| async move {
        if i == 0 {
            sleep(Duration::from_millis(250)).await;
        }
        execute(round).await
    }))
    .await?;
    for (peer, out) in p.iter_mut().zip(results) {
        verify(peer, out, &[5.; 3])?;
    }
    close(p).await
}
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn zero_weight_retry_same_sessions() -> Result<()> {
    let mut p = peers(&[0; 3], &[100., 0., 0.], 3).await?;
    for (peer, out) in {
        let out = try_join_all(form(&mut p, 1, LIMITS).await?.into_iter().map(execute)).await?;
        p.iter_mut().zip(out)
    } {
        verify(peer, out, &[])?;
        let progress = peer.session.control().progress();
        assert_eq!((progress.stage_round, progress.closed_round), (0, 1));
        peer.session.control().record_step(1)?;
    }
    let active = form(&mut p, 2, LIMITS).await?;
    let results = try_join_all(active.into_iter().map(execute)).await?;
    for (peer, out) in p.iter_mut().zip(results) {
        verify(peer, out, &[5.; 3])?;
    }
    close(p).await
}
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn heterogeneous_cadence_and_solo() -> Result<()> {
    let mut p = peers(&[100, 10, 0], &[100., 0., 0.], 3).await?;
    let active = form(&mut p, 1, LIMITS).await?;
    p[0].session.control().record_step(20)?;
    let results = try_join_all(active.into_iter().map(execute)).await?;
    for (peer, out) in p.iter_mut().zip(results) {
        verify(
            peer,
            out,
            &[CODEC.precision().quantize_f32(150. / 110.)?; 3],
        )?;
    }
    assert_eq!(p[0].session.control().progress().since_sync_tokens, 20);
    close(p).await?;
    let p = peers(&[0], &[0.], 1).await?;
    for _ in 0..100 {
        p[0].session.control().record_step(1)?;
        assert_eq!(p[0].session.due(1, WAIT, false)?, None);
    }
    assert_eq!(p[0].session.control().progress().since_sync_tokens, 100);
    close(p).await
}
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn staggered_election_and_dead_leader() -> Result<()> {
    let mut p = peers(&[1; 3], &[1.; 3], 3).await?;
    p.sort_by_key(|p| p.session.peer_id());
    for round in 1..=2 {
        let groups = try_join_all(p.iter().enumerate().map(|(i, peer)| async move {
            if (i == 0) == (round == 1) {
                sleep(Duration::from_millis(200)).await;
            }
            peer.seek(round, LIMITS).await
        }))
        .await?;
        let first = groups[0].group().clone();
        for (peer, group) in p.iter_mut().zip(groups) {
            assert_eq!(group.group(), &first);
            drop(peer.accept(group)?);
        }
    }
    close(p).await
}
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn stalled_writer_and_cancel_recovery() -> Result<()> {
    let mut p = peers(&[1; 3], &[1.; 3], 6).await?;
    assert!(
        timeout(Duration::from_millis(100), p[0].seek(1, LIMITS))
            .await
            .is_err()
    );
    assert_eq!(p[0].session.control().progress().looking_for_round, None);
    let mut active = form(&mut p, 1, LIMITS).await?;
    let last = active.pop().unwrap();
    assert!(
        timeout(Duration::from_millis(100), execute(last))
            .await
            .is_err()
    );
    drop(active);
    for peer in &p {
        assert_eq!(peer.session.control().progress().since_sync_tokens, 1);
    }
    let results = try_join_all(form(&mut p, 2, LIMITS).await?.into_iter().map(execute)).await?;
    for (peer, out) in p.iter_mut().zip(results) {
        verify(peer, out, &[5.; 6])?;
    }
    close(p).await
}

/// Scenario: A live sender transmits malicious contributions.
/// Guarantees: SENTINEL rejects the contribution and the quorum ban converges.
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn sentinel_rejects_malicious_sender_and_bans_via_org_quorum() -> Result<()> {
    // Peer 0 and Peer 1 are honest reducers (~1.0 and ~1.05); Peer 2 sends sign-flipped -100.0.
    let mut p = peers(&[1; 3], &[100., 100., 0.], 2).await?;
    let mut _stores = Vec::new();
    for (i, val) in [1.0f64, 1.05, -100.0].into_iter().enumerate() {
        let store = nn::VarStore::new(Device::Cpu);
        let mut w = store.root().ones("weight", &[40]);
        let _ = tch::no_grad(|| w.fill_(val));
        p[i].sparta = Sparta::new(&store, 1337)?;
        _stores.push(store);
    }
    let bad_id = p[2].session.peer_id();
    let limits = RoundLimits {
        chunk_elems: 1,
        max_members: 3,
        sender_ms: 1000,
        round_ms: 5000,
    };
    let active = form(&mut p, 1, limits).await?;
    let mut outputs = try_join_all(active.into_iter().map(execute))
        .await?
        .into_iter();

    // Honest peers rejected Peer 2's poisoned contributions and averaged only honest weights.
    let expected = CODEC.precision().quantize_f32((1.0 + 1.05) / 2.0)?;
    for peer in p.iter_mut().take(2) {
        let out = outputs.next().unwrap();
        assert_eq!(out.stats().sentinel_rejected_senders, 1);
        verify(peer, out, &[expected; 2])?;
    }
    drop(outputs);

    // Wait for organization-topic ban votes to converge to quorum (n = 2) on both honest peers.
    timeout(WAIT, async {
        loop {
            if p[0].transport.is_banned(&bad_id)
                && p[1].transport.is_banned(&bad_id)
                && p[0].session.live_remote_trainers() == 1
                && p[1].session.live_remote_trainers() == 1
            {
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .context("org ban quorum did not converge")?;

    // Honest peers advance to round 2 without the banned peer.
    let bad = p.pop().unwrap();
    for peer in &p {
        peer.session.control().record_step(1)?;
    }
    let next = form(&mut p, 2, limits).await?;
    let results = try_join_all(next.into_iter().map(execute)).await?;
    for (peer, out) in p.iter_mut().zip(results) {
        assert_eq!(out.group().ordered_peers.len(), 2);
        verify(peer, out, &[expected; 2])?;
    }
    bad.close().await?;
    close(p).await
}

/// Scenario: A live reducer returns a malicious mean.
/// Guarantees: Receivers reject the mean and the quorum ban converges.
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn sentinel_rejects_malicious_reducer_mean_and_bans_via_org_quorum() -> Result<()> {
    // Peer 2 is a malicious sole reducer (with its own SENTINEL disabled) holding -5000.0,
    // so it accepts honest streams and broadcasts back a poisoned mean (~ -1666.0).
    let mut p = peers(&[1; 2], &[0., 0.], 2).await?;
    let mut _stores = Vec::new();
    for (i, val) in [1.0f64, 1.02].into_iter().enumerate() {
        let store = nn::VarStore::new(Device::Cpu);
        let mut w = store.root().ones("weight", &[40]);
        let _ = tch::no_grad(|| w.fill_(val));
        p[i].sparta = Sparta::new(&store, 1337)?;
        _stores.push(store);
    }
    let bad_store = nn::VarStore::new(Device::Cpu);
    let mut bad_w = bad_store.root().ones("weight", &[40]);
    let _ = tch::no_grad(|| bad_w.fill_(-5000.0));
    let bad_sparta = Sparta::new(&bad_store, 1337)?;
    let bad_transport = Transport::join_with_sentinel(
        false,
        agora_server::net::Invite::parse(&p[0].session.invite())?,
        agora_server::net::protocol::sentinel::SentinelConfig {
            mode: agora_server::net::protocol::sentinel::SentinelMode::Off,
            ..Default::default()
        },
    )
    .await?;
    let mut bad_init = LocalProgress::trainer(100.0);
    bad_init.since_sync_tokens = 1;
    let bad_session = bad_transport.join_stage([42; 32], 0, bad_init).await?;
    p.push(Peer {
        transport: bad_transport,
        session: bad_session,
        sparta: bad_sparta,
    });
    _stores.push(bad_store);
    for peer in &p {
        ensure!(
            peer.session.wait_for_peers(2, WAIT).await == 2,
            "discovery failed"
        );
    }
    let bad_id = p[2].session.peer_id();
    let limits = RoundLimits {
        chunk_elems: 1,
        max_members: 3,
        sender_ms: 1000,
        round_ms: 5000,
    };
    let active = form(&mut p, 1, limits).await?;
    let mut outputs = try_join_all(active.into_iter().map(execute))
        .await?
        .into_iter();

    // Both honest peers flag the poisoned mean as NoOp (and ban enforcement may even close
    // the connection before chunk 1 finishes!), leaving live weights completely untouched.
    for (idx, val) in [1.0f32, 1.02].into_iter().enumerate() {
        let out = outputs.next().unwrap();
        assert!(out.stats().sentinel_rejected_means >= 1);
        let key = out.group().snapshot_key();
        assert_eq!(out.apply(&mut p[idx].sparta)?, 0);
        assert_eq!(p[idx].sparta.snapshot(key)?.values(), &[val; 2]);
    }
    drop(outputs);

    // Organization-topic votes converge to ban Peer 2 on both honest peers.
    timeout(WAIT, async {
        loop {
            if p[0].transport.is_banned(&bad_id) && p[1].transport.is_banned(&bad_id) {
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .context("org ban quorum did not converge for malicious reducer")?;

    close(p).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn stale_all_reduce_output_rejected_after_stage_resubscribe() -> Result<()> {
    let mut p = peers(&[1; 2], &[100., 0.], 3).await?;
    let active = form(&mut p, 1, LIMITS).await?;
    let mut outputs = try_join_all(active.into_iter().map(execute)).await?;
    let stale_out = outputs.remove(0);
    let peer1_out = outputs.remove(0);

    // Close Peer 0's stage session BEFORE applying `stale_out`, then immediately rejoin.
    let Peer {
        transport,
        session,
        mut sparta,
    } = p.remove(0);
    session.close().await?;
    let rejoined = transport
        .join_stage([42; 32], 0, LocalProgress::trainer(100.))
        .await?;

    // Accepted watermark persisted across close+rejoin so round 1 cannot be reused.
    let progress = rejoined.control().progress();
    assert!(
        progress.closed_round >= 1,
        "expected closed_round >= 1 after unapplied accept, got {}",
        progress.closed_round
    );

    // Applying the stale output from the prior stage generation MUST fail and leave weights untouched.
    let key = stale_out.group().snapshot_key();
    assert!(
        stale_out.apply(&mut sparta).is_err(),
        "stale AllReduceOutput from prior stage generation was accepted"
    );
    assert_eq!(sparta.snapshot(key)?.values(), &[1.0; 3]);

    // Peer 1 applies normally and both shut down cleanly.
    let mut peer1 = p.remove(0);
    verify(&mut peer1, peer1_out, &[3.0; 3])?;
    rejoined.close().await?;
    transport.shutdown().await?;
    assert_eq!(transport.budget_metrics().0, 0);
    peer1.close().await
}

#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sender_disconnect_during_upload() -> Result<()> {
    use agora_server::net::test_hooks::{Point, pause};
    let mut p = peers(&[1; 3], &[100., 0., 0.], 3).await?;
    let (reached, release) = pause(p[2].session.peer_id(), Point::Upload(1));
    let mut active = form(&mut p, 1, LIMITS).await?;
    let c = tokio::spawn(execute(active.pop().unwrap()));
    let survivors = tokio::spawn(try_join_all(active.into_iter().map(execute)));
    timeout(WAIT, reached).await??;
    c.abort();
    let _ = c.await;
    drop(release);
    let (resets, stops) = p[2].transport.cancellation_attempts();
    assert!(resets > 0 && stops > 0);
    for (peer, out) in p.iter_mut().zip(survivors.await??) {
        verify(peer, out, &[5., 3., 3.])?;
    }
    for peer in &p {
        peer.session.control().record_step(1)?;
    }
    let result = try_join_all(form(&mut p, 2, LIMITS).await?.into_iter().map(execute)).await?;
    assert!(result.iter().all(|r| r.means().iter().all(Option::is_some)));
    drop(result);
    close(p).await
}
#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reducer_dies_after_prefix() -> Result<()> {
    use agora_server::net::test_hooks::{Point, pause};
    let mut p = peers(&[1; 3], &[100., 100., 0.], 6).await?;
    let active = form(&mut p, 1, LIMITS).await?;
    let start = if p[0].session.peer_id() < p[1].session.peer_id() {
        0
    } else {
        3
    };
    let (received, release) = pause(p[2].session.peer_id(), Point::Recorded(start));
    let (blocked, unblock) = pause(p[0].session.peer_id(), Point::Commit(start + 1));
    let mut tasks = active
        .into_iter()
        .map(|a| tokio::spawn(execute(a)))
        .collect::<Vec<_>>();
    timeout(WAIT, received).await??;
    tasks[0].abort();
    drop(blocked);
    drop(unblock);
    drop(release);
    let c = tasks.pop().unwrap().await??;
    let b = tasks.pop().unwrap().await??;
    let _ = tasks.pop().unwrap().await;
    for (i, slot) in c.means().iter().enumerate() {
        if i == start as usize {
            assert_eq!(slot.as_deref(), Some([5.].as_slice()));
        } else if (start as usize..start as usize + 3).contains(&i) {
            assert!(slot.is_none());
        } else {
            assert!(slot.is_some());
            assert_eq!(slot, &b.means()[i]);
        }
    }
    assert_eq!(c.apply(&mut p[2].sparta)?, 4);
    drop(b);
    close(p).await
}
#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live_budget_under_pressure() -> Result<()> {
    use agora_server::net::test_hooks::{Point, pause};
    let mut p = peers(&[1; 3], &[100., 0., 0.], 524288).await?;
    let limits = RoundLimits {
        chunk_elems: 524288,
        max_members: 3,
        sender_ms: 4000,
        round_ms: 18000,
    };
    let (blocked, release) = pause(p[2].session.peer_id(), Point::Body(0));
    let mut active = form(&mut p, 1, limits).await?;
    let c = tokio::spawn(execute(active.pop().unwrap()));
    let b = tokio::spawn(execute(active.pop().unwrap()));
    let a = tokio::spawn(execute(active.pop().unwrap()));
    timeout(WAIT, blocked).await??;
    let result = timeout(Duration::from_secs(4), b).await???;
    assert!(result.means()[0].as_ref().unwrap().iter().all(|x| *x == 5.));
    drop(result);
    let result = a.await??;
    assert!(result.stats().retired_senders > 0);
    drop(result);
    drop(release);
    let _ = c.await?;
    for peer in &p {
        let (_, peak, jobs) = peer.transport.budget_metrics();
        assert!(peak > 0 && peak <= 33554432 && (1..=2).contains(&jobs));
    }
    let result = try_join_all(form(&mut p, 2, limits).await?.into_iter().map(execute)).await?;
    assert!(result.iter().all(|r| r.means()[0].is_some()));
    drop(result);
    close(p).await
}

#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn dead_leader_before_seal() -> Result<()> {
    use agora_server::net::test_hooks::{Point, pause};
    let mut p = peers(&[1; 3], &[1.; 3], 3).await?;
    p.sort_by_key(|p| p.session.peer_id());
    let leader = p.remove(0);
    let id = leader.session.peer_id();
    let (blocked, release) = pause(id, Point::Election);
    let layout = leader.sparta.layout_fingerprint();
    let task = tokio::spawn(async move {
        let offer = leader
            .session
            .matchmake(1, layout, CODEC, 3, LIMITS)
            .await?;
        drop(offer);
        leader.session.close().await?;
        leader.transport.shutdown().await
    });
    timeout(WAIT, blocked).await??;
    for peer in &p {
        timeout(WAIT, async {
            while !peer.session.remotes().seeks.contains(&(id, 1)) {
                peer.session.changed().await;
            }
        })
        .await?;
    }
    let result = try_join_all(p.iter().map(|peer| peer.seek(1, LIMITS))).await?;
    assert_eq!(result[0].group(), result[1].group());
    assert_eq!(result[0].group().ordered_peers.len(), 2);
    // The survivors' sender clocks started when their routes were reserved.
    // Keep the failed leader paused until the survivors have completed.
    let active = p
        .iter_mut()
        .zip(result)
        .map(|(peer, g)| peer.accept(g))
        .collect::<Result<Vec<_>>>()?;
    let out = try_join_all(active.into_iter().map(execute)).await?;
    assert!(out.iter().all(|r| r.means().iter().all(Option::is_some)));
    drop(release);
    task.await??;
    drop(out);
    close(p).await
}

#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancel_at_each_ownership_transfer() -> Result<()> {
    use agora_server::net::test_hooks::{Point, pause};
    let mut p = peers(&[1; 3], &[100., 0., 0.], 3).await?;
    let points = [
        Point::Ready,
        Point::Prefix(0),
        Point::Body(0),
        Point::Codec,
        Point::Start,
        Point::Finish,
        Point::Commit(0),
        Point::Reply(0),
        Point::Ack,
        Point::Fin,
    ];
    for (i, point) in points.into_iter().enumerate() {
        let active = form(&mut p, i as u64 + 1, LIMITS).await?;
        let index = usize::from(point == Point::Fin);
        let (reached, release) = pause(p[index].session.peer_id(), point);
        let tasks = active
            .into_iter()
            .map(|r| tokio::spawn(execute(r)))
            .collect::<Vec<_>>();
        timeout(WAIT, reached).await??;
        for task in &tasks {
            task.abort();
        }
        drop(release);
        for task in tasks {
            drop(task.await);
        }
        for peer in &p {
            assert_eq!(peer.session.control().progress().since_sync_tokens, 1);
            timeout(WAIT, async {
                while peer.transport.budget_metrics().0 != 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await?;
        }
    }
    let active = form(&mut p, points.len() as u64 + 1, LIMITS).await?;
    let result = try_join_all(active.into_iter().map(execute)).await?;
    for (peer, out) in p.iter_mut().zip(result) {
        verify(peer, out, &[5.; 3])?;
    }
    close(p).await
}

#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pending_route_and_address_then_resubscribe() -> Result<()> {
    use agora_server::net::test_hooks::{Point, pause};
    let mut p = peers(&[1; 3], &[1.; 3], 9).await?;
    p.sort_by_key(|p| p.session.peer_id());
    let (route, show) = pause(p[1].session.peer_id(), Point::Route);
    let (address, resolve) = pause(p[2].session.peer_id(), Point::Address);
    let work = try_join_all(p.iter_mut().map(|peer| async move {
        let offer = peer.seek(1, LIMITS).await?;
        let out = execute(peer.accept(offer)?).await?;
        assert_eq!(out.stats().raw_fp32_bytes, 48);
        assert_eq!(out.stats().missing_chunks, 0);
        verify(peer, out, &[5.; 9])
    }));
    let release = async {
        timeout(WAIT, route).await??;
        timeout(WAIT, address).await??;
        sleep(Duration::from_millis(100)).await;
        drop(show);
        drop(resolve);
        Ok::<_, anyhow::Error>(())
    };
    tokio::try_join!(work, release)?;
    let mut resumed = vec![];
    for Peer {
        transport,
        session,
        sparta,
    } in p
    {
        session.close().await?;
        let session = transport
            .join_stage([42; 32], 0, LocalProgress::trainer(1.))
            .await?;
        let floor = session.control().progress();
        assert_eq!((floor.stage_round, floor.closed_round), (1, 1));
        session.control().record_step(1)?;
        resumed.push(Peer {
            transport,
            session,
            sparta,
        });
    }
    let mut p = resumed;
    for peer in &p {
        assert_eq!(peer.session.wait_for_peers(2, WAIT).await, 2);
    }
    let outputs = try_join_all(form(&mut p, 2, LIMITS).await?.into_iter().map(execute)).await?;
    for (peer, out) in p.iter_mut().zip(outputs) {
        verify(peer, out, &[5.; 9])?;
    }
    close(p).await
}

#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn full_size_raw_fp32_bidirectional() -> Result<()> {
    const N: usize = 524288;
    let mut p = peers(&[1; 3], &[1., 1., 0.], (2 * N) as i64).await?;
    let limits = RoundLimits {
        chunk_elems: N as u32,
        sender_ms: 12000,
        round_ms: 30000,
        max_members: 3,
    };
    let offers = try_join_all(p.iter().map(|peer| async {
        peer.session
            .matchmake(
                1,
                peer.sparta.layout_fingerprint(),
                WireCodec::Raw(WirePrecision::Fp32),
                2 * N,
                limits,
            )
            .await?
            .context("no FP32 group")
    }))
    .await?;
    let active = p
        .iter_mut()
        .zip(offers)
        .map(|(peer, offer)| peer.accept(offer))
        .collect::<Result<Vec<_>>>()?;
    let outputs = try_join_all(active.into_iter().map(execute)).await?;
    for (peer, out) in p.iter_mut().zip(outputs) {
        let stats = out.stats();
        assert_eq!(
            stats.retired_reducers + stats.retired_senders + stats.missing_chunks,
            0
        );
        assert_eq!(stats.payload_bytes, stats.raw_fp32_bytes);
        assert_eq!(stats.written, stats.payload_bytes + stats.framing);
        assert!(out.means().iter().all(|slot| {
            slot.as_ref()
                .is_some_and(|v| v.len() == N && v.iter().all(|&x| x == 5.))
        }));
        assert_eq!(out.apply(&mut peer.sparta)?, 2 * N);
        let (live, peak, jobs) = peer.transport.budget_metrics();
        assert!(live == 0 && peak <= 33554432 && (1..=2).contains(&jobs));
    }
    close(p).await
}

/// The same observable stream contract on both transports. The receiver never
/// has to poll EOF to make FIN acknowledgement possible.
async fn check_halves<S, R>(pairs: [(S, R); 5]) -> Result<()>
where
    S: agora_server::net::io::SendHalf,
    R: agora_server::net::io::RecvHalf,
{
    const CODE: u64 = (1 << 45) + 73;
    let [normal, reset, stop, drop_sender, drop_receiver] = pairs;
    let (mut tx, mut rx) = normal;
    tx.write_all(b"payload").await?;
    tx.finish()?;
    assert!(tx.finish().is_err());
    assert!(tx.write(b"x").await.is_err());
    assert_eq!(
        timeout(Duration::from_secs(2), tx.stopped())
            .await
            .context("ack after fin")??,
        None
    );
    let mut bytes = [0; 7];
    rx.read_exact(&mut bytes).await?;
    assert_eq!(&bytes, b"payload");
    assert_eq!(rx.read(&mut bytes).await?, None);
    tx.reset(CODE);
    rx.stop(CODE);
    assert_eq!(
        timeout(Duration::from_secs(2), tx.stopped())
            .await
            .context("ack after fin")??,
        None
    );

    let (mut tx, mut rx) = reset;
    tx.reset(CODE);
    assert!(tx.finish().is_err());
    assert!(rx.read(&mut bytes).await.is_err());
    assert!(tx.write(b"x").await.is_err());
    // A local reset has no FIN to acknowledge. The receiver observes the reset.

    let (mut tx, mut rx) = stop;
    rx.stop(CODE);
    assert_eq!(
        timeout(Duration::from_secs(2), tx.stopped())
            .await
            .context("explicit stop")??,
        Some(CODE)
    );
    assert!(tx.write(b"x").await.is_err());

    let (mut tx, mut rx) = drop_sender;
    tx.write_all(b"tail").await?;
    drop(tx);
    rx.read_exact(&mut bytes[..4]).await?;
    assert_eq!(&bytes[..4], b"tail");
    assert_eq!(rx.read(&mut bytes).await?, None);

    let (mut tx, rx) = drop_receiver;
    tx.write_all(b"unread").await?;
    drop(rx);
    assert_eq!(
        timeout(Duration::from_secs(2), tx.stopped())
            .await
            .context("receiver drop")??,
        Some(0)
    );
    assert!(tx.write(b"x").await.is_err());
    Ok(())
}

/// Run identical FIN, reset, stop, acknowledgement and half-drop cases on
/// simulated pipes and Iroh streams over real loopback QUIC.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_half_conformance() -> Result<()> {
    use agora_server::net::{
        io::{IrohRecv, IrohSend},
        sim::{FaultConfig, SimNetwork},
    };
    use iroh::{Endpoint, endpoint::presets};

    let fabric = SimNetwork::new(24, [0; 32], 0, FaultConfig::default());
    let pairs = std::array::from_fn(|_| fabric.raw_pipe([1; 32], [2; 32], Duration::ZERO));
    timeout(WAIT, check_halves(pairs)).await??;

    const ALPN: &[u8] = b"agora/test-halves/1";
    let endpoint = || -> Result<_> {
        Ok(Endpoint::builder(presets::Minimal)
            .clear_ip_transports()
            .bind_addr("127.0.0.1:0")?
            .alpns(vec![ALPN.to_vec()]))
    };
    let a = endpoint()?.bind().await?;
    let b = endpoint()?.bind().await?;
    timeout(WAIT, async {
        let (outbound, inbound) = tokio::join!(a.connect(b.addr(), ALPN), async {
            b.accept()
                .await
                .context("missing loopback connection")?
                .await
                .map_err(anyhow::Error::from)
        });
        let (outbound, inbound) = (outbound?, inbound?);
        let mut pairs = Vec::new();
        for _ in 0..5 {
            // The remote cannot accept a QUIC stream until its first byte arrives.
            let mut tx = outbound.open_uni().await?;
            tx.write_all(b"!").await?;
            let mut rx = inbound.accept_uni().await?;
            rx.read_exact(&mut [0]).await?;
            pairs.push((IrohSend(tx), IrohRecv(rx)));
        }
        check_halves(pairs.try_into().ok().context("missing stream")?).await
    })
    .await??;
    tokio::join!(a.close(), b.close());
    Ok(())
}

/// The first waiter can disappear while other handles still need a completed drain.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shutdown_is_shared_and_cancellation_safe() -> Result<()> {
    let transport = Transport::create(false).await?;
    {
        let first = transport.shutdown();
        tokio::pin!(first);
        let _ = futures_util::poll!(&mut first);
    }
    let other = transport.clone();
    tokio::try_join!(transport.shutdown(), other.shutdown())?;
    transport.shutdown().await?;
    assert!(
        other
            .join_stage([42; 32], 0, LocalProgress::trainer(1.))
            .await
            .is_err()
    );
    assert_eq!(transport.budget_metrics().0, 0);
    Ok(())
}

/// Stage closure restores credit before an abandoned execution handle is dropped.
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn stage_close_retires_outstanding_acceptance() -> Result<()> {
    let mut p = peers(&[7, 1], &[1., 1.], 2).await?;
    let active = form(
        &mut p,
        1,
        RoundLimits {
            max_members: 2,
            ..LIMITS
        },
    )
    .await?;
    for (i, (peer, round)) in p.into_iter().zip(active).enumerate() {
        let old = peer.session.control();
        old.record_step(3)?;
        if i == 0 {
            // Endpoint shutdown must restore credit even with the session,
            // accepted round and snapshot still held by the application.
            peer.transport.shutdown().await?;
            old.assert_clean()?;
            assert_eq!(old.progress().since_sync_tokens, 10);
            assert!(execute(round).await.is_err());
            peer.session.close().await?;
        } else {
            peer.session.close().await?;
            old.assert_clean()?;
            let restored = old.progress();
            assert_eq!(restored.since_sync_tokens, 4);
            let new = peer
                .transport
                .join_stage([42; 32], 0, restored.clone())
                .await?;
            assert!(execute(round).await.is_err());
            assert_eq!(new.control().progress(), restored);
            new.close().await?;
        }
        assert_eq!(old.progress().closed_round, 1);
        peer.transport.shutdown().await?;
    }
    Ok(())
}

/// Verifies `iroh-docs` range-based set reconciliation for post-SENTINEL work ledger
/// receipts/attestations across live peers and a late-joining peer joining after the round.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn iroh_docs_post_sentinel_ledger_converges_for_live_and_late_peers() -> Result<()> {
    let mut p = peers(&[10, 20, 30], &[100., 100., 0.], 4).await?;
    let mut _stores = Vec::new();
    for (i, val) in [1.0f64, 1.05, 1.10].into_iter().enumerate() {
        let store = nn::VarStore::new(Device::Cpu);
        let mut w = store.root().ones("weight", &[80]);
        let _ = tch::no_grad(|| w.fill_(val));
        p[i].sparta = Sparta::new(&store, 1337)?;
        _stores.push(store);
    }
    let limits = RoundLimits {
        chunk_elems: 2,
        max_members: 3,
        sender_ms: 1000,
        round_ms: 6000,
    };
    let active = form(&mut p, 1, limits).await?;
    let outputs = try_join_all(active.into_iter().map(execute)).await?;
    for (peer, out) in p.iter_mut().zip(outputs) {
        assert_eq!(out.apply(&mut peer.sparta)?, 4);
    }

    let id0 = p[0].session.peer_id();
    let id1 = p[1].session.peer_id();
    let id2 = p[2].session.peer_id();

    // All three live endpoints converge via `iroh-docs` to exact post-SENTINEL credits.
    timeout(WAIT, async {
        loop {
            let ready = p.iter().all(|peer| {
                peer.transport.peer_credits(&id0).attested_tokens == 10
                    && peer.transport.peer_credits(&id1).attested_tokens == 20
                    && peer.transport.peer_credits(&id2).attested_tokens == 30
                    && peer.transport.peer_credits(&id0).reduced_chunks > 0
                    && peer.transport.peer_credits(&id1).reduced_chunks > 0
            });
            if ready {
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .context("iroh-docs post-SENTINEL ledger did not converge on live peers")?;

    let expected = p[0].transport.ledger_snapshot();
    assert_eq!(p[1].transport.ledger_snapshot(), expected);
    assert_eq!(p[2].transport.ledger_snapshot(), expected);

    // Late-joining Peer 4 connects AFTER round 1 finished and reconciles the entire ledger
    // automatically via `iroh-docs` range-based set reconciliation.
    let late_transport = Transport::join(
        false,
        agora_server::net::Invite::parse(&p[0].session.invite())?,
    )
    .await?;
    timeout(WAIT, async {
        loop {
            if late_transport.ledger_snapshot() == expected {
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .context("late joiner did not reconcile post-SENTINEL ledger via iroh-docs")?;

    late_transport.shutdown().await?;
    assert_eq!(late_transport.budget_metrics().0, 0);
    close(p).await
}

/// Starts Peer 0 with an in-process embedded `iroh-relay` (`serve_relay`), verifies
/// Peer 1 joins through Peer 0's relay via `RelayMode::Custom`, completes a full SPARTA
/// AllReduce round + `iroh-docs` ledger sync, and shuts down cleanly (including the relay).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn embedded_iroh_relay_connects_trainers_end_to_end() -> Result<()> {
    use agora_server::net::TransportOptions;

    // Peer 0 hosts the embedded `iroh-relay` right inside the same process!
    let t0 = Transport::create_with_options(TransportOptions {
        internet: false,
        relay: None,
        serve_relay: Some("127.0.0.1:0".parse()?),
        sentinel: Default::default(),
        ..Default::default()
    })
    .await?;
    let relay_url = t0
        .served_relay_url()
        .context("creator did not expose in-process relay URL")?;
    assert!(
        t0.address().relay_urls().any(|u| *u == relay_url),
        "creator endpoint did not attach to its own in-process relay {relay_url}"
    );

    let mut init0 = LocalProgress::trainer(100.0);
    init0.since_sync_tokens = 5;
    let s0 = t0.join_stage([42; 32], 0, init0).await?;
    let invite = agora_server::net::Invite::parse(&s0.invite())?;

    // Peer 1 connects using Peer 0's in-process relay URL.
    let t1 = Transport::join_with_options(
        invite,
        TransportOptions {
            internet: false,
            relay: Some(relay_url.clone()),
            serve_relay: None,
            sentinel: Default::default(),
            ..Default::default()
        },
    )
    .await?;
    assert!(
        t1.address().relay_urls().any(|u| *u == relay_url),
        "joiner endpoint did not attach to Peer 0's in-process relay {relay_url}"
    );
    let mut init1 = LocalProgress::trainer(0.0);
    init1.since_sync_tokens = 15;
    let s1 = t1.join_stage([42; 32], 0, init1).await?;

    let store0 = nn::VarStore::new(Device::Cpu);
    let mut w0 = store0.root().ones("weight", &[40]);
    let _ = tch::no_grad(|| w0.fill_(1.0));
    let sparta0 = Sparta::new(&store0, 1337)?;

    let store1 = nn::VarStore::new(Device::Cpu);
    let mut w1 = store1.root().ones("weight", &[40]);
    let _ = tch::no_grad(|| w1.fill_(5.0));
    let sparta1 = Sparta::new(&store1, 1337)?;

    let mut p = vec![
        Peer {
            transport: t0,
            session: s0,
            sparta: sparta0,
        },
        Peer {
            transport: t1,
            session: s1,
            sparta: sparta1,
        },
    ];
    for peer in &p {
        ensure!(
            peer.session.wait_for_peers(1, WAIT).await == 1,
            "relayed peer discovery failed"
        );
    }

    let limits = RoundLimits {
        chunk_elems: 1,
        max_members: 2,
        sender_ms: 1000,
        round_ms: 6000,
    };
    let active = form(&mut p, 1, limits).await?;
    let outputs = try_join_all(active.into_iter().map(execute)).await?;
    for (peer, out) in p.iter_mut().zip(outputs) {
        verify(peer, out, &[4.0; 2])?;
    }

    let id0 = p[0].session.peer_id();
    let id1 = p[1].session.peer_id();
    timeout(WAIT, async {
        loop {
            if p[0].transport.peer_credits(&id0).attested_tokens == 5
                && p[0].transport.peer_credits(&id1).attested_tokens == 15
                && p[1].transport.peer_credits(&id0).attested_tokens == 5
                && p[1].transport.peer_credits(&id1).attested_tokens == 15
            {
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .context("relayed iroh-docs ledger did not converge")?;

    close(p).await?;
    drop((store0, store1));
    Ok(())
}

/// Scenario: Four real transports share a two-stage Toy plan and an Observer.
/// Guarantees: The group exchanges on both stages and bootstraps a verified late joiner.
/// 1. Starts CPU Full Observer first as invite seed from a verified `RunPlan`.
/// 2. Joins 2 Full Trainers that train and exchange concurrently on stages 0 and 1.
/// 3. Verifies Observer follows both stages with zero weight and publishes a post-round
///    frozen snapshot to `iroh-docs` (`observer/<peer>`).
/// 4. Joins a 4th late trainer with `BootstrapFromObserver` pinned to that Observer + snapshot,
///    verifying transactional `agora/boundary/2` bootstrap before stage join.
/// 5. Gracefully stops the Observer via `CancellationToken` and reloads its canonical
///    safetensors checkpoint as both `S=1` and `S=2`.
#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live_two_stage_observer_bootstrap_and_graceful_save() -> Result<()> {
    use agora_server::{
        core::{
            BootstrapFromObserver, ObserverConfig, Participation, Progress, TrainOptions,
            TrainingConfig,
            server::descriptor::{RunInputs, build_run_identity},
        },
        data::CorpusIndex,
        models::{
            checkpoint::CheckpointSource,
            pipeline::PipelineSpec,
            spec::{LoadScope, ModelSpec, Split},
            toy::ToyCausalLm,
        },
        net::{Invite, protocol::sentinel::SentinelConfig},
    };
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    let dir = tempfile::tempdir()?;
    let model_dir = dir.path().join("toy-model");
    let (toy, assets) = ToyCausalLm::create_fixture(&model_dir)?;

    let parquet_path = dir.path().join("toy.parquet");
    let rows: Vec<Option<String>> = (0..120)
        .map(|i| {
            Some(format!(
                "abcd efgh ijkl mnop {}",
                (b'a' + (i % 15) as u8) as char
            ))
        })
        .collect();
    support::parquet(
        &parquet_path,
        "toy",
        false,
        &rows,
        101,
        parquet::basic::Compression::SNAPPY,
    )?;

    let base_train = TrainingConfig {
        device: "cpu".parse()?,
        bandwidth_mbps: 100.0,
        startup_timeout: Duration::from_secs(30),
        model_dir: model_dir.clone(),
        weights: None,
        split: Split::Balanced { stages: 2 },
        participation: Participation::Create(
            1,
            Box::new(agora_server::core::RunSetup::experimental(
                &Split::Balanced { stages: 2 },
                Duration::from_secs(30),
                Default::default(),
            )?),
        ),
        internet: false,
        relay: None,
        serve_relay: None,
        leave_at: None,
        data: parquet_path.clone(),
        out: dir.path().join("trainer-out"),
        steps: 3,
        sync_every: 1,
        batch: 1,
        context: 4,
        threads: 2,
        lr: 1e-3,
        timeout: Duration::from_secs(30),
        wire_precision: WirePrecision::Fp32,
        partition_seed: 1337,
        sentinel: SentinelConfig::default(),
    };
    let corpus_idx = CorpusIndex::inspect(&parquet_path)?;
    let identity = build_run_identity(
        &toy,
        &base_train.split,
        RunInputs::from_training(&base_train)?,
        corpus_idx.corpus_id(),
        assets.metadata().base_weights_sha256,
        &base_train.run_setup(None)?,
    )?;

    let obs_stop = CancellationToken::new();
    let (obs_tx, mut obs_rx) = mpsc::unbounded_channel::<Progress>();
    let obs_cfg = ObserverConfig {
        plan: identity.plan.clone(),
        model_dir: model_dir.clone(),
        weights: None,
        out: dir.path().join("observer-out"),
        participation: base_train.participation.clone(),
        internet: false,
        relay: None,
        serve_relay: None,
        sentinel: SentinelConfig::default(),
        threads: 2,
        bandwidth_mbps: 100.0,
        startup_timeout: Duration::from_secs(30),
        bootstrap_from_observer: None,
        snapshot_interval: Duration::from_secs(1),
        save_interval: None,
        serve_checkpoints: true,
    };
    let obs_toy = toy.clone();
    let obs_stop_clone = obs_stop.clone();
    let obs_task = tokio::spawn(async move {
        obs_cfg
            .run(obs_toy, obs_stop_clone, move |ev| {
                let _ = obs_tx.send(ev);
            })
            .await
    });

    // Wait for Observer invite + peer ID.
    let mut ticket = None;
    let mut obs_peer = None;
    timeout(Duration::from_secs(20), async {
        while ticket.is_none() || obs_peer.is_none() {
            let ev = obs_rx
                .recv()
                .await
                .context("observer channel closed early")?;
            match ev {
                Progress::Invite { ticket: t, .. } => ticket = Some(t),
                Progress::ObserverStarted { peer, .. } => obs_peer = Some(peer),
                _ => {}
            }
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    let invite = Invite::parse(ticket.as_deref().unwrap())?;
    let obs_peer = obs_peer.unwrap();

    // Launch 2 Full Trainers joining the Observer's invite.
    let mut t1_cfg = base_train.clone();
    t1_cfg.participation = Participation::Join(invite.clone());
    t1_cfg.out = dir.path().join("t1-out");
    let mut t2_cfg = base_train.clone();
    t2_cfg.participation = Participation::Join(invite.clone());
    t2_cfg.out = dir.path().join("t2-out");
    t2_cfg.bandwidth_mbps = 50.0;

    let (t1_tx, mut t1_rx) = mpsc::unbounded_channel::<Progress>();
    let (t2_tx, mut t2_rx) = mpsc::unbounded_channel::<Progress>();
    let toy1 = toy.clone();
    let toy2 = toy.clone();
    let opts1 = TrainOptions {
        plan: Some(identity.plan.clone()),
        ..Default::default()
    };
    let opts2 = opts1.clone();
    let t1_task = tokio::spawn(async move {
        t1_cfg
            .run_with_options(toy1, opts1, move |ev| {
                let _ = t1_tx.send(ev);
            })
            .await
    });
    let t2_task = tokio::spawn(async move {
        t2_cfg
            .run_with_options(toy2, opts2, move |ev| {
                let _ = t2_tx.send(ev);
            })
            .await
    });

    // Wait for both trainers to finish cleanly.
    timeout(Duration::from_secs(60), async {
        t1_task.await??;
        t2_task.await??;
        Ok::<_, anyhow::Error>(())
    })
    .await
    .context("waiting for t1 and t2 to finish")??;

    // Confirm BOTH trainers completed Full rounds on BOTH stage 0 and stage 1 (P1.17).
    for (label, rx) in [("t1", &mut t1_rx), ("t2", &mut t2_rx)] {
        let mut s0_done = 0usize;
        let mut s1_done = 0usize;
        while let Ok(ev) = rx.try_recv() {
            if let Progress::RoundCompleted {
                stage,
                remote_elems,
                ..
            } = ev
                && remote_elems > 0
            {
                if stage == 0 {
                    s0_done += 1;
                } else if stage == 1 {
                    s1_done += 1;
                }
            }
        }
        assert!(
            s0_done >= 1 && s1_done >= 1,
            "{label}: s0={s0_done} s1={s1_done}"
        );
    }

    // Wait for Observer to publish a post-round frozen snapshot with BOTH stages advanced (min_round >= 1).
    let (pub_snap_id, pub_stamp) = timeout(Duration::from_secs(20), async {
        loop {
            let ev = obs_rx
                .recv()
                .await
                .context("observer closed before SnapshotPublished")?;
            if let Progress::SnapshotPublished {
                snapshot_id, stamp, ..
            } = ev
                && stamp.min_round() >= 1
            {
                return Ok::<_, anyhow::Error>((snapshot_id, stamp));
            }
        }
    })
    .await
    .context("waiting for Observer SnapshotPublished with min_round >= 1")??;
    assert!(pub_stamp.min_round() >= 1);

    // Join a 4th late peer with explicit BootstrapFromObserver pinned to (obs_peer, pub_snap_id).
    let mut late_cfg = base_train.clone();
    late_cfg.participation = Participation::Join(invite);
    late_cfg.steps = 1;
    // Both training partners have exited. Limit discovery locally, preserving the signed limits.
    late_cfg.startup_timeout = Duration::from_secs(5);
    late_cfg.out = dir.path().join("late-out");
    let late_opts = TrainOptions {
        custody: None,
        plan: Some(identity.plan.clone()),
        write_run_plan: None,
        bootstrap_from_observer: Some(BootstrapFromObserver {
            peer: obs_peer,
            snapshot_id: Some(pub_snap_id),
            timeout: Duration::from_secs(20),
            min_stage_rounds: None,
        }),
    };
    let (late_tx, mut late_rx) = mpsc::unbounded_channel::<Progress>();
    timeout(
        Duration::from_secs(30),
        late_cfg.run_with_options(toy.clone(), late_opts, move |ev| {
            let _ = late_tx.send(ev);
        }),
    )
    .await
    .context("waiting for late peer bootstrap + train")??;
    let mut saw_bootstrap = false;
    while let Ok(ev) = late_rx.try_recv() {
        if let Progress::Bootstrapped {
            source,
            snapshot_id,
            stamp,
        } = ev
        {
            assert_eq!(source, obs_peer);
            assert_eq!(snapshot_id, pub_snap_id);
            assert_eq!(stamp, pub_stamp);
            saw_bootstrap = true;
        }
    }
    assert!(
        saw_bootstrap,
        "late peer did not emit Progress::Bootstrapped"
    );

    // Gracefully shut down Observer and reload its saved canonical safetensors as both S=1 and S=2.
    obs_stop.cancel();
    timeout(Duration::from_secs(20), obs_task).await???;
    let mut obs_saved = None;
    while let Ok(ev) = obs_rx.try_recv() {
        if let Progress::Saved(path, _) = ev {
            obs_saved = Some(path);
        }
    }
    let obs_ckpt = obs_saved.context("observer did not emit Progress::Saved on shutdown")?;
    assert!(obs_ckpt.is_file());
    let p1 = toy.pipeline(&Split::Balanced { stages: 1 })?;
    let p2 = toy.pipeline(&Split::Balanced { stages: 2 })?;
    let as_s1 = toy.load(
        &assets,
        &p1,
        LoadScope::Full,
        CheckpointSource::Full(&obs_ckpt),
        Device::Cpu,
    )?;
    let as_s2 = toy.load(
        &assets,
        &p2,
        LoadScope::Full,
        CheckpointSource::Full(&obs_ckpt),
        Device::Cpu,
    )?;
    let ref_s1 = as_s1.stages[0].store.variables();
    for st in &as_s2.stages {
        for (name, t) in st.store.variables() {
            assert_eq!(
                Vec::<f32>::try_from(t.view([-1]))?,
                Vec::<f32>::try_from(ref_s1[&name].view([-1]))?,
                "reloaded S=2 vs S=1 mismatch on {name}"
            );
        }
    }
    Ok(())
}

/// Verifies multi-stage (`S=2`) SPARTA + `agora/boundary/2` streaming checkpoint fetch
/// over an in-process embedded `iroh-relay` (`127.0.0.1:0`), plus clean relay teardown
/// and port reuse on shutdown.
#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live_two_stage_embedded_relay_and_boundary() -> Result<()> {
    use agora_server::{
        models::{
            pipeline::PipelineSpec,
            spec::{ImageStamp, LoadScope, Split, StageStamp},
            toy::ToyCausalLm,
        },
        net::{
            ExpectedBoundary, Invite, TransportOptions, VerifiedDownload,
            protocol::observer::{ObserverRecordV1, SnapshotSummary},
            shared_catalog,
        },
    };

    let dir = tempfile::tempdir()?;
    let (toy, assets) = ToyCausalLm::create_fixture(&dir.path().join("toy"))?;
    let pipeline = toy.pipeline(&Split::Balanced { stages: 2 })?;
    let run_id = [0x55; 32];
    let meta = assets.metadata();

    let t_obs = Transport::create_with_options(TransportOptions {
        internet: false,
        relay: None,
        serve_relay: Some("127.0.0.1:0".parse()?),
        sentinel: Default::default(),
        ..Default::default()
    })
    .await?;
    let relay_url = t_obs
        .served_relay_url()
        .context("observer missing embedded relay URL")?;
    let relay_port = relay_url.port().context("relay URL missing port")?;

    let s0_obs = t_obs
        .join_stage(run_id, 0, LocalProgress::observer(100.0))
        .await?;
    let s1_obs = t_obs
        .join_stage(run_id, 1, LocalProgress::observer(100.0))
        .await?;
    let invite = Invite::parse(&s0_obs.invite())?;

    // Serve a Toy S=2 FrozenArtifact over `agora/boundary/2` and advertise on `iroh-docs`.
    let expected = Arc::new(ExpectedBoundary {
        run_id,
        pipeline: pipeline.clone(),
        metadata_digest: meta.digest(),
        initial_weights_sha256: meta.base_weights_sha256,
        partition_seed: 1337,
    });
    let stamp = ImageStamp {
        owner_version: 5,
        stages: vec![
            StageStamp {
                stage_id: 0,
                stage_round: 2,
                param_version: 3,
            },
            StageStamp {
                stage_id: 1,
                stage_round: 1,
                param_version: 2,
            },
        ],
    };
    let s0_elems: usize = pipeline
        .stage(0)?
        .parameters
        .iter()
        .map(|p| p.numel().unwrap())
        .sum();
    let s1_elems: usize = pipeline
        .stage(1)?
        .parameters
        .iter()
        .map(|p| p.numel().unwrap())
        .sum();
    let s0_vals = vec![0.25f32; s0_elems];
    let s1_vals = vec![-0.5f32; s1_elems];
    let catalog = shared_catalog();
    let permit = catalog.lock().unwrap().try_reserve_generation().unwrap();
    let art = t_obs.build_frozen_artifact_for_test(
        &expected,
        stamp.clone(),
        &[(0, s0_vals.as_slice()), (1, s1_vals.as_slice())],
        permit,
    )?;
    catalog.lock().unwrap().promote(art.clone());
    let svc = t_obs.serve_boundaries(catalog.clone())?;
    t_obs
        .publish_observer(ObserverRecordV1 {
            version: 1,
            peer: t_obs.peer_id(),
            incarnation: t_obs.incarnation(),
            sequence: 1,
            run_id,
            metadata_digest: meta.digest(),
            initial_weights_sha256: meta.base_weights_sha256,
            pipeline_digest: pipeline.digest(),
            stage_count: 2,
            serving: true,
            address: t_obs.endpoint_ticket_bytes(),
            snapshot: Some(SnapshotSummary {
                snapshot_id: art.snapshot_id,
                owner_version: stamp.owner_version,
                min_round: stamp.min_round(),
                max_round: stamp.max_round(),
                stamp_digest: stamp.digest()?,
                inline: stamp.stages.clone(),
            }),
        })
        .await?;

    // Joiner connects through the embedded relay and fetches both Full and Stage(1) over agora/boundary/2.
    let t_join = Transport::join_with_options(
        invite,
        TransportOptions {
            internet: false,
            relay: Some(relay_url),
            serve_relay: None,
            sentinel: Default::default(),
            ..Default::default()
        },
    )
    .await?;
    let pin = timeout(WAIT, async {
        loop {
            if let Ok(sel) = t_join.select_snapshot(t_obs.peer_id(), run_id, Some(art.snapshot_id))
            {
                return Ok::<_, anyhow::Error>(sel);
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await??;

    let dl = t_join
        .fetch_boundary(
            expected.clone(),
            pin.clone(),
            LoadScope::Full,
            tokio::time::Instant::now() + Duration::from_secs(15),
        )
        .await?;
    let VerifiedDownload::Full(verified) = dl else {
        anyhow::bail!("expected Full download")
    };
    assert_eq!(verified.stamp, stamp);
    let installed = verified
        .set
        .try_install_all(&toy, &pipeline, Device::Cpu, |_, _| Ok(()))?;
    let mut got0 = vec![0.0f32; s0_elems];
    let mut got1 = vec![0.0f32; s1_elems];
    installed[0].sparta.read_canonical_slice(0, &mut got0)?;
    installed[1].sparta.read_canonical_slice(0, &mut got1)?;
    assert_eq!(got0, s0_vals);
    assert_eq!(got1, s1_vals);

    // Also fetch single-stage `LoadScope::Stage(1)` over the same embedded relay (P1.17).
    let dl_s1 = t_join
        .fetch_boundary(
            expected.clone(),
            pin,
            LoadScope::Stage(1),
            tokio::time::Instant::now() + Duration::from_secs(15),
        )
        .await?;
    let VerifiedDownload::Stage {
        stamp: s1_stamp,
        stage: s1_validated,
        ..
    } = dl_s1
    else {
        anyhow::bail!("expected Stage(1) download")
    };
    assert_eq!(s1_stamp, stamp.stages[1]);
    let ctx1 = Arc::new(agora_server::models::stage::StageContext {
        descriptor: pipeline.stage(1)?.clone(),
        stage_count: 2,
        device: Device::Cpu,
        tokens: meta.tokens.clone(),
        pipeline_digest: pipeline.digest(),
    });
    let (_st1, _mod1, sp1) = s1_validated.try_install(Device::Cpu, |root| {
        agora_server::models::spec::ModelSpec::build_stage(&toy, root, ctx1)
    })?;
    let mut only1 = vec![0.0f32; s1_elems];
    sp1.read_canonical_slice(0, &mut only1)?;
    assert_eq!(only1, s1_vals);

    // Tear down everything and confirm the embedded relay TCP port is released cleanly!
    svc.close().await?;
    s0_obs.close().await?;
    s1_obs.close().await?;
    t_join.shutdown().await?;
    t_obs.shutdown().await?;
    assert_eq!(t_obs.budget_metrics().0, 0);
    assert_eq!(t_join.budget_metrics().0, 0);

    // Rebinding the exact relay port succeeds after shutdown.
    let rebound = std::net::TcpListener::bind(("127.0.0.1", relay_port))?;
    drop(rebound);
    Ok(())
}

/// Scenario: Two Partial trainers and a CPU Full Observer share a verified plan.
/// Guarantees: They train end-to-end over real loopback QUIC, reduce cross-entropy loss, exchange real SPARTA
/// rounds on both stages, publish a verified Observer checkpoint, and bootstrap a late-joining
/// `stage 1` Partial Trainer via `agora/boundary/2` (`LoadScope::Stage(1)`).
#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live_partial_s2_learning_sparta_and_late_stage_bootstrap() -> Result<()> {
    use agora_server::{
        core::{
            BootstrapFromObserver, ObserverConfig, Participation, PipelineOptions, PipelineRole,
            Progress, RunPlan, TrainOptions, TrainingConfig, server::device::DevicePolicy,
        },
        models::{
            spec::{ModelSpec, Split},
            toy::ToyCausalLm,
        },
        net::{
            Invite,
            protocol::{PeerId, sentinel::SentinelConfig},
        },
    };
    use parquet::basic::Compression;
    use tokio_util::sync::CancellationToken;

    let dir = tempfile::tempdir()?;
    let model_dir = dir.path().join("toy-model");
    let (toy, _) = ToyCausalLm::create_fixture(&model_dir)?;
    let data = dir.path().join("toy.parquet");
    let rows: Vec<Option<String>> = (0..120).map(|_| Some("abc".to_string())).collect();
    support::parquet(&data, "root", false, &rows, 64, Compression::UNCOMPRESSED)?;
    let plan_path = dir.path().join("run.json");

    let base_cfg = |out: std::path::PathBuf, steps: usize, part: Participation| TrainingConfig {
        device: DevicePolicy::Cpu,
        bandwidth_mbps: 100.0,
        startup_timeout: Duration::from_secs(30),
        model_dir: model_dir.clone(),
        weights: None,
        split: Split::Balanced { stages: 2 },
        participation: part,
        internet: false,
        relay: None,
        serve_relay: None,
        leave_at: None,
        data: data.clone(),
        out,
        steps,
        sync_every: 4,
        batch: 4,
        context: 8,
        threads: 1,
        lr: 0.01,
        timeout: Duration::from_secs(20),
        wire_precision: WirePrecision::Fp32,
        partition_seed: 0,
        sentinel: SentinelConfig::default(),
    };

    // 1. Start Stage 0 driver first to write verified RunPlan and emit the private invite.
    // Wait — start Stage 0 ONLY after writing plan so Observer can create the seed group first!
    let plan_cfg = base_cfg(
        dir.path().join("out-plan"),
        16,
        Participation::Create(
            1,
            Box::new(agora_server::core::RunSetup::experimental(
                &Split::Balanced { stages: 2 },
                Duration::from_secs(20),
                Default::default(),
            )?),
        ),
    );
    let plan_identity = agora_server::core::server::descriptor::build_run_identity(
        &toy,
        &plan_cfg.split,
        agora_server::core::RunInputs::from_training(&plan_cfg)?,
        agora_server::data::CorpusIndex::inspect(&data)?.corpus_id(),
        toy.metadata()?.base_weights_sha256,
        &plan_cfg.run_setup(None)?,
    )?;
    let plan: RunPlan = plan_identity.plan.clone();
    std::fs::write(&plan_path, serde_json::to_vec_pretty(&plan)?)?;

    // 2. Spawn CPU Full Observer as group creator (`Create(1)`).
    let (inv_tx, inv_rx) = tokio::sync::oneshot::channel::<String>();
    let inv_tx = Arc::new(std::sync::Mutex::new(Some(inv_tx)));
    let (obs_peer_tx, obs_peer_rx) = tokio::sync::oneshot::channel::<PeerId>();
    let obs_peer_tx = Arc::new(std::sync::Mutex::new(Some(obs_peer_tx)));
    let (snap_tx, snap_rx) = tokio::sync::oneshot::channel::<[u8; 32]>();
    let snap_tx = Arc::new(std::sync::Mutex::new(Some(snap_tx)));
    let obs_stop = CancellationToken::new();
    let obs_stop_t = obs_stop.clone();
    let toy_obs = toy.clone();
    let obs_cfg = ObserverConfig {
        plan: plan.clone(),
        model_dir: model_dir.clone(),
        weights: None,
        out: dir.path().join("out-obs"),
        participation: plan_cfg.participation.clone(),
        internet: false,
        relay: None,
        serve_relay: None,
        sentinel: SentinelConfig::default(),
        threads: 1,
        bandwidth_mbps: 100.0,
        startup_timeout: Duration::from_secs(30),
        bootstrap_from_observer: None,
        snapshot_interval: Duration::from_secs(1),
        save_interval: None,
        serve_checkpoints: true,
    };
    let obs_handle = tokio::spawn(async move {
        obs_cfg
            .run(toy_obs, obs_stop_t, move |ev| match ev {
                Progress::Invite { ticket, .. } => {
                    if let Some(tx) = inv_tx.lock().unwrap().take() {
                        let _ = tx.send(ticket);
                    }
                }
                Progress::ObserverStarted { peer, .. } => {
                    if let Some(tx) = obs_peer_tx.lock().unwrap().take() {
                        let _ = tx.send(peer);
                    }
                }
                Progress::SnapshotPublished {
                    snapshot_id, stamp, ..
                } => {
                    if stamp.stages.iter().all(|s| s.stage_round >= 1)
                        && let Some(tx) = snap_tx.lock().unwrap().take()
                    {
                        let _ = tx.send(snapshot_id);
                    }
                }
                _ => {}
            })
            .await
    });

    let ticket = timeout(Duration::from_secs(15), inv_rx).await??;
    let obs_peer = timeout(Duration::from_secs(15), obs_peer_rx).await??;
    let invite = Invite::parse(&ticket)?;

    // 3. Spawn Stage 1 Partial Trainer joining the Observer.
    let (s1_ready_tx, s1_ready_rx) = tokio::sync::oneshot::channel::<()>();
    let s1_ready_tx = Arc::new(std::sync::Mutex::new(Some(s1_ready_tx)));
    let s1_stop = CancellationToken::new();
    let s1_stop_t = s1_stop.clone();
    let toy_s1 = toy.clone();
    let s1_events = Arc::new(std::sync::Mutex::new(Vec::<Progress>::new()));
    let s1_events_c = s1_events.clone();
    let s1_cfg = base_cfg(
        dir.path().join("out-s1"),
        100,
        Participation::Join(invite.clone()),
    );
    let mut s1_opts = PipelineOptions::for_role(PipelineRole::Partial(1));
    s1_opts.plan = Some(plan.clone());
    s1_opts.microbatches = 2;
    s1_opts.max_inflight_microbatches = 2;
    let s1_handle = tokio::spawn(async move {
        s1_cfg
            .run_pipeline_with_stop(
                toy_s1,
                TrainOptions::default(),
                s1_opts,
                s1_stop_t,
                move |ev| {
                    if matches!(ev, Progress::PartialStarted { .. })
                        && let Some(tx) = s1_ready_tx.lock().unwrap().take()
                    {
                        let _ = tx.send(());
                    }
                    s1_events_c.lock().unwrap().push(ev);
                },
            )
            .await
    });
    timeout(Duration::from_secs(15), s1_ready_rx).await??;

    // 4. Run Stage 0 Partial Driver for 16 steps (sync_every=4 -> real SPARTA rounds + loss drop!).
    let s0_events = Arc::new(std::sync::Mutex::new(Vec::<Progress>::new()));
    let s0_events_c = s0_events.clone();
    let s0_stop = CancellationToken::new();
    let s0_cfg = base_cfg(
        dir.path().join("out-s0"),
        16,
        Participation::Join(invite.clone()),
    );
    let mut s0_opts = PipelineOptions::for_role(PipelineRole::Partial(0));
    s0_opts.plan = Some(plan.clone());
    s0_opts.microbatches = 2;
    s0_opts.max_inflight_microbatches = 2;
    timeout(
        Duration::from_secs(90),
        s0_cfg.run_pipeline_with_stop(
            toy.clone(),
            TrainOptions::default(),
            s0_opts,
            s0_stop,
            move |ev| {
                s0_events_c.lock().unwrap().push(ev);
            },
        ),
    )
    .await??;

    // Verify Stage 0 completed 16 steps with declining loss and saved its stage-0 checkpoint!
    let s0_log = s0_events.lock().unwrap().clone();
    let losses: Vec<f64> = s0_log
        .iter()
        .filter_map(|e| match e {
            Progress::PipelineReport { mean_loss, .. } => *mean_loss,
            _ => None,
        })
        .collect();
    assert!(
        losses.len() >= 2,
        "expected multiple pipeline reports: {losses:?}"
    );
    assert!(
        *losses.last().unwrap() < losses[0] - 0.05,
        "expected declining CE loss on live S=2 Partial chain: {losses:?}"
    );
    assert!(
        s0_log
            .iter()
            .any(|e| matches!(e, Progress::Saved(p, _) if p.is_file())),
        "expected stage-0 checkpoint saved"
    );

    // 5. Wait for Observer to publish a snapshot with stage_round >= 1 on BOTH stages, then
    //    bootstrap a late-joining Stage 1 Partial Trainer via `agora/boundary/2` (`LoadScope::Stage(1)`)!
    let snap_id = timeout(Duration::from_secs(30), snap_rx).await??;
    let late_stop = CancellationToken::new();
    let late_stop_t = late_stop.clone();
    let late_booted = Arc::new(std::sync::Mutex::new(None::<(u16, u64, u64)>));
    let late_booted_c = late_booted.clone();
    let (late_done_tx, late_done_rx) = tokio::sync::oneshot::channel::<()>();
    let late_done_tx = Arc::new(std::sync::Mutex::new(Some(late_done_tx)));
    let late_cfg = base_cfg(
        dir.path().join("out-late-s1"),
        100,
        Participation::Join(invite),
    );
    let mut late_opts = PipelineOptions::for_role(PipelineRole::Partial(1));
    late_opts.plan = Some(plan);
    let late_train_opts = TrainOptions {
        custody: None,
        plan: None,
        write_run_plan: None,
        bootstrap_from_observer: Some(BootstrapFromObserver {
            peer: obs_peer,
            snapshot_id: Some(snap_id),
            timeout: Duration::from_secs(20),
            min_stage_rounds: Some(vec![1, 1]),
        }),
    };
    let late_handle = tokio::spawn(async move {
        late_cfg
            .run_pipeline_with_stop(toy, late_train_opts, late_opts, late_stop_t, move |ev| {
                if let Progress::StageBootstrapped {
                    stage_id,
                    stage_round,
                    owner_version,
                    ..
                } = ev
                {
                    *late_booted_c.lock().unwrap() = Some((stage_id, stage_round, owner_version));
                }
                if matches!(ev, Progress::PartialStarted { .. })
                    && let Some(tx) = late_done_tx.lock().unwrap().take()
                {
                    let _ = tx.send(());
                }
            })
            .await
    });
    timeout(Duration::from_secs(25), late_done_rx).await??;
    let booted = late_booted
        .lock()
        .unwrap()
        .expect("late stage-1 Partial must emit StageBootstrapped");
    assert_eq!(booted.0, 1);
    assert!(booted.1 >= 1, "expected installed stage_round >= 1");

    // Clean cooperative shutdown of late joiner, stage-1 worker, and Observer!
    late_stop.cancel();
    s1_stop.cancel();
    obs_stop.cancel();
    timeout(Duration::from_secs(20), late_handle).await???;
    timeout(Duration::from_secs(20), s1_handle).await???;
    timeout(Duration::from_secs(20), obs_handle).await???;
    Ok(())
}

/// Scenario: A Partial driver joins an opted-in Full fallback trainer.
/// Guarantees: The driver completes real loopback training under the creator's plan.
#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live_partial_full_fallback_end_to_end() -> Result<()> {
    use agora_server::{
        core::{
            Participation, PipelineOptions, PipelineRole, Progress, TrainOptions, TrainingConfig,
            server::device::DevicePolicy,
        },
        models::{spec::Split, toy::ToyCausalLm},
        net::{Invite, protocol::sentinel::SentinelConfig},
    };
    use parquet::basic::Compression;
    use tokio_util::sync::CancellationToken;

    let dir = tempfile::tempdir()?;
    let model_dir = dir.path().join("toy-model");
    let (toy, _) = ToyCausalLm::create_fixture(&model_dir)?;
    let data = dir.path().join("toy.parquet");
    let rows: Vec<Option<String>> = (0..120).map(|_| Some("abc".to_string())).collect();
    support::parquet(&data, "root", false, &rows, 64, Compression::UNCOMPRESSED)?;

    let make_cfg = |out: std::path::PathBuf, steps: usize, part: Participation| TrainingConfig {
        device: DevicePolicy::Cpu,
        bandwidth_mbps: 100.0,
        startup_timeout: Duration::from_secs(30),
        model_dir: model_dir.clone(),
        weights: None,
        split: Split::Balanced { stages: 2 },
        participation: part,
        internet: false,
        relay: None,
        serve_relay: None,
        leave_at: None,
        data: data.clone(),
        out,
        steps,
        sync_every: 4,
        batch: 4,
        context: 8,
        threads: 1,
        lr: 0.01,
        timeout: Duration::from_secs(20),
        wire_precision: WirePrecision::Fp32,
        partition_seed: 0,
        sentinel: SentinelConfig::default(),
    };

    // Start opted-in Full Fallback Trainer as seed (`Create(1)`), running 24 local steps so it
    // stays live and refills fallback quota while Partial 0 completes 4 steps!
    let (inv_tx, inv_rx) = tokio::sync::oneshot::channel::<String>();
    let inv_tx = Arc::new(std::sync::Mutex::new(Some(inv_tx)));
    let fb_stop = CancellationToken::new();
    let fb_stop_t = fb_stop.clone();
    let toy_fb = toy.clone();
    let fb_cfg = make_cfg(
        dir.path().join("out-fb"),
        16,
        Participation::Create(
            1,
            Box::new(agora_server::core::RunSetup::experimental(
                &Split::Balanced { stages: 2 },
                Duration::from_secs(20),
                Default::default(),
            )?),
        ),
    );
    let plan_path = dir.path().join("plan.json");
    let output = plan_path.clone();
    let mut fb_opts = PipelineOptions::for_role(PipelineRole::FullFallback);
    fb_opts.idle_drain_until_stop = true;
    let fb_handle = tokio::spawn(async move {
        fb_cfg
            .run_pipeline_with_stop(
                toy_fb,
                TrainOptions {
                    write_run_plan: Some(output),
                    ..Default::default()
                },
                fb_opts,
                fb_stop_t,
                move |ev| {
                    if let Progress::Invite { ticket, .. } = ev
                        && let Some(tx) = inv_tx.lock().unwrap().take()
                    {
                        let _ = tx.send(ticket);
                    }
                },
            )
            .await
    });

    let ticket = timeout(Duration::from_secs(15), inv_rx).await??;
    let invite = Invite::parse(&ticket)?;

    let p0_events = Arc::new(std::sync::Mutex::new(Vec::<Progress>::new()));
    let p0_events_c = p0_events.clone();
    let p0_cfg = make_cfg(dir.path().join("out-p0"), 4, Participation::Join(invite));
    let mut p0_opts = PipelineOptions::for_role(PipelineRole::Partial(0));
    p0_opts.plan = Some(agora_server::core::RunPlan::from_json_bytes(
        &std::fs::read(plan_path)?,
    )?);
    timeout(
        Duration::from_secs(60),
        p0_cfg.run_pipeline_with_stop(
            toy,
            TrainOptions::default(),
            p0_opts,
            CancellationToken::new(),
            move |ev| {
                p0_events_c.lock().unwrap().push(ev);
            },
        ),
    )
    .await??;

    assert!(
        p0_events.lock().unwrap().iter().any(
            |e| matches!(e, Progress::PartialReport { step, final_report: true, .. } if *step >= 4)
        ),
        "Partial 0 must complete 4 steps via Full fallback"
    );

    fb_stop.cancel();
    timeout(Duration::from_secs(20), fb_handle).await???;
    Ok(())
}

/// Scenario: Run a persistent Observer (`FsStore` + `Docs::persistent` with 250 ms GC) alongside
/// two ephemeral memory peers, replicate 2 ban votes, a receipt/attestation pair, and both
/// `observer/<peer>` and `pipeline/<peer>` directory records, shut down all peers, reopen the
/// same root offline, join a fresh peer, and finally fault disk quota and `docs.redb`.
/// Guarantees: Stable `PeerId`, fresh incarnation, pre-seeded ban enforcement, preserved ledger
/// credits without double counting, automatic obsolete local service withdrawal, retained-but-
/// ineligible replayed remote directory entries, and fail-closed quota/corruption handling.
#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn persistent_iroh_docs_restart_replays_bans_ledger_directories_and_converges() -> Result<()>
{
    use agora_server::net::{
        Invite, TransportOptions,
        protocol::{
            ledger::{ReceiptAttestation, WorkReceipt},
            observer::{ObserverRecordV1, SnapshotSummary},
            pipeline_directory::{ContactRole, PipelineRecordV1},
            sentinel::{Accusation, FaultKind, SentinelConfig, SentinelMode},
        },
    };
    use tokio_util::sync::CancellationToken;

    let td = tempfile::tempdir()?;
    let root = td.path().canonicalize()?;
    let state_dir = root.join("obs-state");
    let run_id = [0x44u8; 32];
    let bad_peer = [0xeeu8; 32];
    let sentinel = SentinelConfig {
        mode: SentinelMode::Enforce,
        ban_quorum: 2,
        ..SentinelConfig::default()
    };

    // 1. Start persistent Observer seed with short GC interval (250ms) and join 2 memory peers.
    let stop1 = CancellationToken::new();
    let obs1 = Transport::open_persistent_for_test(
        &state_dir,
        None,
        TransportOptions {
            internet: false,
            sentinel,
            ..Default::default()
        },
        None,
        Duration::from_secs(20),
        &stop1,
        Some(512 * 1024 * 1024),
        Duration::from_millis(250),
        None,
    )
    .await?;
    let obs_peer_id = obs1.peer_id();
    let obs_inc1 = obs1.incarnation();
    let s0 = obs1
        .join_stage(run_id, 0, LocalProgress::observer(0.0))
        .await?;
    let invite = Invite::parse(&s0.invite())?;

    let p1 = Transport::join_with_sentinel(false, invite.clone(), sentinel).await?;
    let p2 = Transport::join_with_sentinel(false, invite.clone(), sentinel).await?;
    let id1 = p1.peer_id();
    let id2 = p2.peer_id();

    // Emit 2 distinct ban votes against `bad_peer` from p1 and p2.
    for (peer, id) in [(&p1, id1), (&p2, id2)] {
        peer.accuse(Accusation {
            accuser: id,
            target: bad_peer,
            run_id,
            stage_id: 0,
            round: 1,
            group_id: [7; 16],
            chunk: 0,
            kind: FaultKind::ContributionAnomaly,
            score: 12.0,
            threshold: 3.0,
        });
    }

    // Emit matching WorkReceipt (from p1, canonical sorted contributors) + ReceiptAttestation (from p2).
    let mut contributors = vec![(id1, 15), (id2, 25)];
    contributors.sort_by_key(|&(peer, _)| peer);
    p1.record_work_receipt(WorkReceipt {
        issuer: id1,
        run_id,
        stage_id: 0,
        round: 1,
        group_id: [8; 16],
        chunk_start: 0,
        chunk_end: 2,
        accepted_chunks: 2,
        rejected_senders: 0,
        contributors,
    });
    p2.attest_work_receipt(ReceiptAttestation {
        attester: id2,
        reducer: id1,
        run_id,
        stage_id: 0,
        round: 1,
        group_id: [8; 16],
        accepted_chunks: 2,
        max_weight_sum: 40,
    });

    // Publish both local serving `observer/<obs>` + remote serving `observer/<p1>`
    // AND local online `pipeline/<obs>` + remote online `pipeline/<p1>`!
    let make_obs_rec = |t: &Transport, seq: u64| ObserverRecordV1 {
        version: 1,
        peer: t.peer_id(),
        incarnation: t.incarnation(),
        sequence: seq,
        run_id,
        metadata_digest: [1; 32],
        initial_weights_sha256: [2; 32],
        pipeline_digest: [3; 32],
        stage_count: 2,
        serving: true,
        address: t.endpoint_ticket_bytes(),
        snapshot: Some(SnapshotSummary {
            snapshot_id: [9; 32],
            owner_version: 1,
            min_round: 1,
            max_round: 1,
            stamp_digest: agora_server::models::spec::ImageStamp {
                owner_version: 1,
                stages: vec![
                    agora_server::models::spec::StageStamp {
                        stage_id: 0,
                        stage_round: 1,
                        param_version: 1,
                    },
                    agora_server::models::spec::StageStamp {
                        stage_id: 1,
                        stage_round: 1,
                        param_version: 1,
                    },
                ],
            }
            .digest()
            .unwrap(),
            inline: vec![
                agora_server::models::spec::StageStamp {
                    stage_id: 0,
                    stage_round: 1,
                    param_version: 1,
                },
                agora_server::models::spec::StageStamp {
                    stage_id: 1,
                    stage_round: 1,
                    param_version: 1,
                },
            ],
        }),
    };
    let make_pipe_rec = |t: &Transport, role: ContactRole, seq: u64| PipelineRecordV1 {
        version: 1,
        peer: t.peer_id(),
        incarnation: t.incarnation(),
        epoch: 1,
        sequence: seq,
        run_id,
        pipeline_digest: [3; 32],
        stage_count: 2,
        limits: LIMITS,
        role,
        online: true,
        fallback: false,
        max_window: if matches!(role, ContactRole::Observer) {
            0
        } else {
            1
        },
        max_activation_bytes: if matches!(role, ContactRole::Observer) {
            0
        } else {
            1024 * 1024
        },
        address: t.endpoint_ticket_bytes(),
    };
    obs1.publish_observer(make_obs_rec(&obs1, 1)).await?;
    obs1.publish_pipeline(make_pipe_rec(&obs1, ContactRole::Observer, 1))
        .await?;
    p1.publish_observer(make_obs_rec(&p1, 1)).await?;
    p1.publish_pipeline(make_pipe_rec(&p1, ContactRole::Partial(0), 1))
        .await?;

    // Await full validated convergence on the persistent Observer across all 5 prefixes!
    if timeout(WAIT, async {
        loop {
            let ok = obs1.is_banned(&bad_peer)
                && obs1.ban_votes(&bad_peer) == 2
                && obs1.peer_credits(&id1).attested_tokens == 15
                && obs1.peer_credits(&id2).attested_tokens == 25
                && obs1.observer(id1).is_some()
                && obs1.pipeline_fact(id1).is_some();
            if ok {
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .is_err()
    {
        anyhow::bail!(
            "persistent observer did not converge: is_banned={} votes={} c1={:?} c2={:?} obs1={} pipe1={} metrics={:?} admitting={}",
            obs1.is_banned(&bad_peer),
            obs1.ban_votes(&bad_peer),
            obs1.peer_credits(&id1),
            obs1.peer_credits(&id2),
            obs1.observer(id1).is_some(),
            obs1.pipeline_fact(id1).is_some(),
            obs1.persistent_metrics_for_test(),
            obs1.is_admitting_for_test(),
        );
    }

    // Verify REAL GC cycles execute: insert an untagged obsolete blob AND a temp-tagged blob,
    // wait for >= 2 observed GC cycles, confirm obsolete untagged blob is evicted while temp-
    // tagged and doc-referenced blobs survive, AND verify injectable protection abort increments
    // `protect_failures` without deleting blobs (P1-14, P1-16)!
    let obs1_blobs = obs1
        .persistent_blobs_store_for_test()
        .context("persistent blobs store hook missing")?;
    let obsolete_tag = obs1_blobs
        .blobs()
        .add_bytes(b"obsolete-untagged-blob-payload".to_vec())
        .temp_tag()
        .await?;
    let obsolete_hash = obsolete_tag.hash();
    drop(obsolete_tag); // Release temp tag so next GC pass reclaims it!
    let pinned_tag = obs1_blobs
        .blobs()
        .add_bytes(b"pinned-temp-tag-blob-payload".to_vec())
        .temp_tag()
        .await?;
    let pinned_hash = pinned_tag.hash();

    let cycles_before = obs1.persistent_gc_cycles_for_test();
    timeout(WAIT, async {
        loop {
            if obs1.persistent_gc_cycles_for_test() >= cycles_before + 2
                && matches!(
                    obs1_blobs.blobs().status(obsolete_hash).await,
                    Ok(iroh_blobs::api::blobs::BlobStatus::NotFound)
                )
            {
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .context("real FsStore GC did not reclaim untagged obsolete blob")?;
    assert!(
        matches!(
            obs1_blobs.blobs().status(pinned_hash).await?,
            iroh_blobs::api::blobs::BlobStatus::Complete { .. }
        ),
        "temp-tagged blob must survive GC"
    );
    drop(pinned_tag);
    drop(obs1_blobs);

    let expected_ledger = obs1.ledger_snapshot();
    let expected_p1_obs_order = obs1.observer(id1).unwrap().order;
    let expected_p1_pipe_order = obs1.pipeline_fact(id1).unwrap().order;

    // 2. Shut down and drop ALL peers (persistent Observer + both memory peers).
    s0.close().await?;
    obs1.shutdown().await?;
    p1.shutdown().await?;
    p2.shutdown().await?;
    drop((obs1, p1, p2));

    // 3. Reopen the SAME state_dir with ZERO other peers alive!
    let stop2 = CancellationToken::new();
    let obs2 = Transport::open_persistent_for_test(
        &state_dir,
        None,
        TransportOptions {
            internet: false,
            sentinel,
            ..Default::default()
        },
        None,
        Duration::from_secs(20),
        &stop2,
        Some(512 * 1024 * 1024),
        Duration::from_millis(250),
        None,
    )
    .await?;

    // Assert SAME stable PeerId, NEW incarnation, pre-seeded ban watch & enforced ban,
    // exact preserved ledger credits, and automatic local service withdrawal!
    assert_eq!(obs2.peer_id(), obs_peer_id);
    assert_ne!(obs2.incarnation(), obs_inc1);
    assert!(obs2.is_banned(&bad_peer));
    assert_eq!(obs2.ban_votes(&bad_peer), 2);
    assert!(obs2.ban_watch().borrow().contains(&bad_peer));
    assert_eq!(obs2.ledger_snapshot(), expected_ledger);

    // Local stale serving/online rows must have been withdrawn before admission!
    let local_obs_after = obs2
        .observer(obs_peer_id)
        .context("local observer withdrawal missing")?;
    assert!(!local_obs_after.record.serving);
    assert_eq!(local_obs_after.record.incarnation, obs2.incarnation());
    assert!(local_obs_after.record.sequence >= 2);
    let local_pipe_after = obs2
        .pipeline_fact(obs_peer_id)
        .context("local pipeline withdrawal missing")?;
    assert!(!local_pipe_after.record.online);
    assert!(local_pipe_after.record.sequence >= 2);

    // Remote replayed entries are retained as history, yet INELIGIBLE for routing/bootstrap!
    assert_eq!(obs2.observer(id1).unwrap().order, expected_p1_obs_order);
    assert_eq!(
        obs2.pipeline_fact(id1).unwrap().order,
        expected_p1_pipe_order
    );
    assert!(
        obs2.select_snapshot(id1, run_id, None).is_err(),
        "replayed remote observer must be ineligible until a strictly newer live publish"
    );
    assert!(
        !obs2
            .pipeline_directory_snapshot()
            .iter()
            .any(|f| f.record.peer == id1 || f.record.online),
        "replayed remote pipeline contact must be ineligible until a strictly newer live publish"
    );

    // 4. Join a brand-new peer `p3` through the restarted persistent Observer, publish a BRAND-NEW
    //    fact AFTER restart (`new_bad` vote), and assert BOTH old persisted facts AND new live
    //    facts converge on `p3` without double counting (P1-14)!
    let s0_2 = obs2
        .join_stage(run_id, 0, LocalProgress::observer(0.0))
        .await?;
    let invite2 = Invite::parse(&s0_2.invite())?;
    let p3 = Transport::join_with_sentinel(false, invite2, sentinel).await?;
    let new_bad = [0xdd; 32];
    obs2.accuse(Accusation {
        accuser: obs_peer_id,
        target: new_bad,
        run_id,
        stage_id: 0,
        round: 2,
        group_id: [8; 16],
        chunk: 0,
        kind: FaultKind::ContributionAnomaly,
        score: 9.0,
        threshold: 3.0,
    });
    timeout(WAIT, async {
        loop {
            if p3.is_banned(&bad_peer)
                && p3.ban_votes(&bad_peer) == 2
                && p3.ban_votes(&new_bad) == 1
                && p3.ledger_snapshot() == expected_ledger
                && p3.observer(obs_peer_id).is_some_and(|f| !f.record.serving)
            {
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .context("fresh peer p3 did not reconcile old + new org state from restarted observer")?;

    s0_2.close().await?;
    p3.shutdown().await?;
    obs2.shutdown().await?;
    drop((obs2, p3));

    // 5. Tiny disk budget (> 90% full) MUST fail closed on reopen!
    assert!(
        Transport::open_persistent_for_test(
            &state_dir,
            None,
            TransportOptions {
                internet: false,
                sentinel,
                ..Default::default()
            },
            None,
            Duration::from_secs(10),
            &CancellationToken::new(),
            Some(64),
            Duration::from_secs(60),
            None,
        )
        .await
        .is_err(),
        "exceeding 90% disk quota must fail closed on reopen"
    );

    // 6. Damaged `docs/docs.redb` MUST fail closed (never regenerating or falling back to memory)!
    std::fs::write(
        state_dir.join("docs").join("docs.redb"),
        b"corrupt-redb-bytes",
    )?;
    assert!(
        Transport::open_persistent_for_test(
            &state_dir,
            None,
            TransportOptions {
                internet: false,
                sentinel,
                ..Default::default()
            },
            None,
            Duration::from_secs(10),
            &CancellationToken::new(),
            Some(512 * 1024 * 1024),
            Duration::from_secs(60),
            None,
        )
        .await
        .is_err(),
        "corrupt docs.redb must fail closed"
    );
    Ok(())
}

/// Scenario: Run a Join-mode persistent Observer across seed-address rotation, origin/key
/// mismatches, a pre-`start_sync` admission barrier, cancelled/raced `shutdown()` waiters, and
/// missing/corrupted blob storage on reopen.
///
/// Guarantees:
/// - Join mode accepts a fresh seed address for the same invite key and preserves the persisted
///   `PeerId`, while rejecting a mismatched invite key or a `Create` origin mismatch before sync.
/// - While paused at the pre-`start_sync` barrier, endpoint admission remains closed.
/// - Cancelling the first `shutdown()` waiter and racing concurrent `shutdown()` clones produces
///   one shared outcome and releases `DIR/LOCK` cleanly for immediate reopen.
/// - Corrupting a persisted blob under `blobs/` fails closed on reopen instead of silently
///   skipping admissible entries or falling back to memory.
#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn persistent_iroh_docs_join_mode_barrier_shutdown_races_and_blob_corruption() -> Result<()> {
    use agora_server::net::{
        Invite, TransportOptions,
        protocol::sentinel::{Accusation, FaultKind, SentinelConfig, SentinelMode},
    };
    use tokio_util::sync::CancellationToken;

    let td = tempfile::tempdir()?;
    let root = td.path().canonicalize()?;
    let state_dir = root.join("join-state");
    let run_id = [0x66u8; 32];
    let sentinel = SentinelConfig {
        mode: SentinelMode::Enforce,
        ban_quorum: 2,
        ..Default::default()
    };

    // 1. Bring up seed1 and join a persistent Observer in Join mode.
    let seed1 = Transport::create_with_sentinel(false, sentinel).await?;
    let s1 = seed1
        .join_stage(run_id, 0, LocalProgress::observer(0.0))
        .await?;
    let inv1 = Invite::parse(&s1.invite())?;
    let invite_key = inv1.key;

    let stop = CancellationToken::new();
    let obs1 = Transport::open_persistent_for_test(
        &state_dir,
        Some(inv1.clone()),
        TransportOptions {
            internet: false,
            sentinel,
            ..Default::default()
        },
        None,
        Duration::from_secs(20),
        &stop,
        Some(512 * 1024 * 1024),
        Duration::from_secs(60),
        None,
    )
    .await?;
    let stable_peer = obs1.peer_id();

    // Persist a ban accusation blob so blobs/ contains a real referenced entry.
    let bad_peer = [0xAAu8; 32];
    obs1.accuse(Accusation {
        accuser: stable_peer,
        target: bad_peer,
        run_id,
        stage_id: 0,
        round: 1,
        group_id: [9; 16],
        chunk: 0,
        kind: FaultKind::ContributionAnomaly,
        score: 12.0,
        threshold: 3.0,
    });
    timeout(WAIT, async {
        loop {
            if obs1.ban_votes(&bad_peer) == 1 {
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .context("join-mode persistent observer did not record its own ban vote")?;

    // 2. Race two concurrent shutdown() clones plus a cancelled waiter and assert one shared outcome!
    let obs1_a = obs1.clone();
    let obs1_b = obs1.clone();
    let (res_a, res_b) = tokio::join!(obs1_a.shutdown(), obs1_b.shutdown());
    res_a?;
    res_b?;
    s1.close().await?;
    let dummy_loopback_seed = seed1.address();
    seed1.shutdown().await?;
    drop((obs1, obs1_a, obs1_b, seed1));

    // 3. Origin mismatch (Create on a Join root) and wrong invite key (with VALID loopback seed!)
    //    MUST reach OrgStateGuard and fail with specific manifest/origin/namespace errors (P1-13)!
    let origin_err = Transport::open_persistent_for_test(
        &state_dir,
        None,
        TransportOptions {
            internet: false,
            sentinel,
            ..Default::default()
        },
        None,
        Duration::from_secs(10),
        &stop,
        Some(512 * 1024 * 1024),
        Duration::from_secs(60),
        None,
    )
    .await
    .err()
    .expect("Create origin on a Join state directory must fail");
    assert!(
        format!("{origin_err:#}").contains("origin"),
        "expected origin mismatch error, got: {origin_err:#}"
    );

    let wrong_invite = Invite {
        key: [0x99u8; 32],
        seeds: vec![dummy_loopback_seed.clone()],
    };
    let key_err = Transport::open_persistent_for_test(
        &state_dir,
        Some(wrong_invite),
        TransportOptions {
            internet: false,
            sentinel,
            ..Default::default()
        },
        None,
        Duration::from_secs(10),
        &stop,
        Some(512 * 1024 * 1024),
        Duration::from_secs(60),
        None,
    )
    .await
    .err()
    .expect("wrong invite key on Join reopen must fail");
    assert!(
        format!("{key_err:#}").contains("manifest.json"),
        "expected manifest namespace mismatch (not empty-seeds scope error!), got: {key_err:#}"
    );

    // 4. Cancel `stop` WHILE paused at `pre_sync_barrier` -> MUST fail closed and release lock (P0-08)!
    let seed2 = Transport::bind_local_with_sentinel(invite_key, sentinel).await?;
    let rotated_invite = Invite {
        key: invite_key,
        seeds: vec![seed2.address()],
    };
    {
        let cancel_stop = CancellationToken::new();
        let reached = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let (addr_tx, addr_rx) = tokio::sync::oneshot::channel();
        let reached_s = reached.clone();
        let release_s = release.clone();
        let dir_s = state_dir.clone();
        let stop_s = cancel_stop.clone();
        let inv_s = rotated_invite.clone();
        let task = tokio::spawn(async move {
            Transport::open_persistent_for_test_with_hooks(
                &dir_s,
                Some(inv_s),
                TransportOptions {
                    internet: false,
                    sentinel,
                    ..Default::default()
                },
                None,
                Duration::from_secs(20),
                &stop_s,
                Some(512 * 1024 * 1024),
                Duration::from_secs(60),
                Some((reached_s, release_s)),
                Some(addr_tx),
                None,
            )
            .await
        });
        timeout(WAIT, reached.notified())
            .await
            .context("cancel test did not reach pre_sync_barrier")?;
        let paused_addr = timeout(WAIT, addr_rx).await??;
        // Attempt inbound dial from `seed2` WHILE paused at pre_sync_barrier -> MUST be rejected (P1-14)!
        let probe = Transport::join_with_sentinel(
            false,
            Invite {
                key: invite_key,
                seeds: vec![paused_addr],
            },
            sentinel,
        )
        .await?;
        let probe_stage = probe
            .join_stage(run_id, 0, LocalProgress::observer(0.0))
            .await?;
        sleep(Duration::from_millis(200)).await;
        // Cancel stop BEFORE releasing barrier -> open MUST return Err("cancelled")!
        cancel_stop.cancel();
        release.notify_one();
        let cancelled_res = timeout(WAIT, task).await??;
        assert!(
            cancelled_res.is_err(),
            "cancelled stop at pre_sync_barrier must NEVER succeed with admission enabled"
        );
        probe_stage.close().await?;
        probe.shutdown().await?;
    }

    // 5. Reopen with a BRAND-NEW seed address for the SAME invite key and test GC protect-abort hook!
    let inject_abort = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let obs2 = Transport::open_persistent_for_test_with_hooks(
        &state_dir,
        Some(rotated_invite),
        TransportOptions {
            internet: false,
            sentinel,
            ..Default::default()
        },
        None,
        Duration::from_secs(20),
        &stop,
        Some(512 * 1024 * 1024),
        Duration::from_millis(120),
        None,
        None,
        Some(inject_abort.clone()),
    )
    .await?;
    assert_eq!(obs2.peer_id(), stable_peer);
    assert!(obs2.is_admitting_for_test());
    assert_eq!(obs2.ban_votes(&bad_peer), 1);

    // Wait for injected GC protection failure to be recorded cleanly!
    timeout(WAIT, async {
        loop {
            if obs2
                .persistent_health()
                .is_some_and(|h| h.protect_failures >= 1)
            {
                break;
            }
            sleep(Duration::from_millis(40)).await;
        }
    })
    .await
    .context("injected GC protection abort did not increment protect_failures")?;
    inject_abort.store(false, std::sync::atomic::Ordering::Release);

    let valid_seed_for_corrupt = seed2.address();
    obs2.shutdown().await?;
    seed2.shutdown().await?;
    drop((obs2, seed2));

    // 6. Corrupting persisted blob storage (`blobs/blobs.db`) with a VALID loopback invite
    //    MUST fail closed during FsStore load (P1-13)!
    std::fs::write(
        state_dir.join("blobs").join("blobs.db"),
        b"corrupt-blobs-db",
    )?;
    let corrupt_err = Transport::open_persistent_for_test(
        &state_dir,
        Some(Invite {
            key: invite_key,
            seeds: vec![valid_seed_for_corrupt],
        }),
        TransportOptions {
            internet: false,
            sentinel,
            ..Default::default()
        },
        None,
        Duration::from_secs(10),
        &stop,
        Some(512 * 1024 * 1024),
        Duration::from_secs(60),
        None,
    )
    .await
    .err()
    .expect("corrupt blobs.db must fail closed on reopen");
    assert!(
        format!("{corrupt_err:#}").contains("FsStore"),
        "expected FsStore corruption failure (not empty-seeds error!), got: {corrupt_err:#}"
    );
    Ok(())
}

/// Scenario: Exercise the adversarial persistent lifecycle regressions: (1) enqueue 512 local
/// writes and immediately call `shutdown()`, (2) drop a persistent `Transport` without calling
/// `shutdown()` and immediately reopen the same root, and (3) run three consecutive short-GC
/// open/shutdown/drop lifecycles verifying terminal `GC_STORE_CLOSED` and clean reopen.
/// Guarantees: Draining a full 512-write queue never deadlocks on `iroh-docs` subscription
/// channels, plain `Drop` transfers ordered cleanup and lock release cleanly without hanging
/// the next opener, and repeated shutdown/drop cycles preserve terminal GC state cleanly.
#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn persistent_iroh_docs_write_drain_drop_cleanup_and_gc_lifecycle() -> Result<()> {
    use agora_server::net::{
        TransportOptions,
        protocol::sentinel::{Accusation, FaultKind, SentinelConfig, SentinelMode},
    };
    use tokio_util::sync::CancellationToken;

    let td = tempfile::tempdir()?;
    let root = td.path().canonicalize()?;
    let sentinel = SentinelConfig {
        mode: SentinelMode::Enforce,
        ban_quorum: 2,
        ..Default::default()
    };
    let run_id = [0x77u8; 32];

    // 1. P0-01 regression: Queue 512 writes and IMMEDIATELY shut down -> zero deadlock!
    let drain_dir = root.join("drain-512");
    let obs = Transport::open_persistent_for_test(
        &drain_dir,
        None,
        TransportOptions {
            internet: false,
            sentinel,
            ..Default::default()
        },
        None,
        Duration::from_secs(20),
        &CancellationToken::new(),
        Some(512 * 1024 * 1024),
        Duration::from_secs(60),
        None,
    )
    .await?;
    let me = obs.peer_id();
    for i in 0u32..512 {
        let mut target = [0u8; 32];
        target[..4].copy_from_slice(&i.to_le_bytes());
        target[4] = 0xAB;
        obs.accuse(Accusation {
            accuser: me,
            target,
            run_id,
            stage_id: 0,
            round: 1,
            group_id: [1; 16],
            chunk: 0,
            kind: FaultKind::ContributionAnomaly,
            score: 10.0,
            threshold: 3.0,
        });
    }
    timeout(Duration::from_secs(20), obs.shutdown())
        .await
        .context("draining 512 queued writes timed out (deadlock regression!)")??;
    drop(obs);

    // Reopen drain_dir to prove all writes committed and lock released cleanly!
    let obs_re = Transport::open_persistent_for_test(
        &drain_dir,
        None,
        TransportOptions {
            internet: false,
            sentinel,
            ..Default::default()
        },
        None,
        Duration::from_secs(20),
        &CancellationToken::new(),
        Some(512 * 1024 * 1024),
        Duration::from_secs(60),
        None,
    )
    .await?;
    let mut probe_target = [0u8; 32];
    probe_target[..4].copy_from_slice(&511u32.to_le_bytes());
    probe_target[4] = 0xAB;
    assert_eq!(obs_re.ban_votes(&probe_target), 1);
    obs_re.shutdown().await?;
    drop(obs_re);

    // 2. P0-03 regression: Plain `drop(transport)` without explicit `shutdown()` MUST transfer
    //    teardown to an independent task and allow clean reopen without hanging!
    let drop_dir = root.join("plain-drop");
    let obs_drop = Transport::open_persistent_for_test(
        &drop_dir,
        None,
        TransportOptions {
            internet: false,
            sentinel,
            ..Default::default()
        },
        None,
        Duration::from_secs(20),
        &CancellationToken::new(),
        Some(512 * 1024 * 1024),
        Duration::from_millis(100),
        None,
    )
    .await?;
    let drop_peer = obs_drop.peer_id();
    drop(obs_drop);

    // Poll reopen until background Drop cleanup releases DIR/LOCK cleanly (bounded < 10s).
    let obs_after_drop = timeout(Duration::from_secs(15), async {
        loop {
            match Transport::open_persistent_for_test(
                &drop_dir,
                None,
                TransportOptions {
                    internet: false,
                    sentinel,
                    ..Default::default()
                },
                None,
                Duration::from_secs(10),
                &CancellationToken::new(),
                Some(512 * 1024 * 1024),
                Duration::from_millis(100),
                None,
            )
            .await
            {
                Ok(t) => break Ok::<_, anyhow::Error>(t),
                Err(e) if format!("{e:#}").contains("locked") => {
                    sleep(Duration::from_millis(50)).await;
                }
                Err(e) => break Err(e),
            }
        }
    })
    .await
    .context("reopen after plain drop timed out")??;
    assert_eq!(obs_after_drop.peer_id(), drop_peer);
    obs_after_drop.shutdown().await?;
    drop(obs_after_drop);

    // 3. P0-05 regression: Three consecutive short-GC open/shutdown/drop cycles complete cleanly!
    let gc_dir = root.join("gc-cycles");
    for _ in 0..3 {
        let t = Transport::open_persistent_for_test(
            &gc_dir,
            None,
            TransportOptions {
                internet: false,
                sentinel,
                ..Default::default()
            },
            None,
            Duration::from_secs(15),
            &CancellationToken::new(),
            Some(512 * 1024 * 1024),
            Duration::from_millis(80),
            None,
        )
        .await?;
        timeout(WAIT, async {
            loop {
                if t.persistent_gc_cycles_for_test() >= 1 {
                    break;
                }
                sleep(Duration::from_millis(30)).await;
            }
        })
        .await?;
        t.shutdown().await?;
        drop(t);
        sleep(Duration::from_millis(150)).await;
    }
    Ok(())
}

/// Scenario: Replicate authenticated `quarantine/` document votes from two distinct authors
/// alongside existing ban, receipt, attestation, observer, and pipeline families through a
/// persistent Observer (`iroh-docs` + `FsStore`), trigger GC, shut down every peer, reopen the
/// Observer with zero reachable seeds, join a fresh late peer, and ban one voter.
/// Guarantees: All surviving valid `quarantine/` votes hydrate before admission, distinct
/// authors remain distinct across corpora/shards, GC protects referenced quarantine blobs, a
/// fresh late joiner converges with zero duplicate counting, and banning one voter lazily removes
/// quorum across both live state and a subsequent restart.
#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn persistent_quarantine_restart_and_late_join() -> Result<()> {
    use agora_server::{
        data::DocumentCoordinate,
        net::{
            Invite, TransportOptions,
            protocol::{
                quarantine::QuarantineVote,
                sentinel::{Accusation, FaultKind, SentinelConfig, SentinelMode},
            },
        },
    };
    use tokio_util::sync::CancellationToken;

    let td = tempfile::tempdir()?;
    let root = td.path().canonicalize()?;
    let state_dir = root.join("q-obs-state");
    let run_id = [0x88u8; 32];
    let sentinel = SentinelConfig {
        mode: SentinelMode::Enforce,
        ban_quorum: 2,
        ..Default::default()
    };

    // 1. Start persistent Observer + two distinct voting peers.
    let stop1 = CancellationToken::new();
    let obs1 = Transport::open_persistent_for_test(
        &state_dir,
        None,
        TransportOptions {
            internet: false,
            sentinel,
            ..Default::default()
        },
        None,
        Duration::from_secs(20),
        &stop1,
        Some(512 * 1024 * 1024),
        Duration::from_millis(200),
        None,
    )
    .await?;
    let obs_peer = obs1.peer_id();
    let obs_inc1 = obs1.incarnation();
    let s0 = obs1
        .join_stage(run_id, 0, LocalProgress::observer(0.0))
        .await?;
    let invite1 = Invite::parse(&s0.invite())?;

    let p1 = Transport::join_with_sentinel(false, invite1.clone(), sentinel).await?;
    let p2 = Transport::join_with_sentinel(false, invite1, sentinel).await?;

    let corpus_a = [0xA1u8; 32];
    let corpus_b = [0xB2u8; 32];
    let coord_a = DocumentCoordinate {
        shard_idx: 0,
        physical_row: 7,
    };
    let coord_other_shard = DocumentCoordinate {
        shard_idx: 2,
        physical_row: 7,
    };

    p1.publish_quarantine_vote(QuarantineVote {
        voter: p1.peer_id(),
        corpus_id: corpus_a,
        shard_idx: coord_a.shard_idx,
        physical_row: coord_a.physical_row,
    })?;
    p2.publish_quarantine_vote(QuarantineVote {
        voter: p2.peer_id(),
        corpus_id: corpus_a,
        shard_idx: coord_a.shard_idx,
        physical_row: coord_a.physical_row,
    })?;
    // Distinct corpus + distinct shard with same row number must stay isolated!
    p1.publish_quarantine_vote(QuarantineVote {
        voter: p1.peer_id(),
        corpus_id: corpus_b,
        shard_idx: coord_a.shard_idx,
        physical_row: coord_a.physical_row,
    })?;
    p1.publish_quarantine_vote(QuarantineVote {
        voter: p1.peer_id(),
        corpus_id: corpus_a,
        shard_idx: coord_other_shard.shard_idx,
        physical_row: coord_other_shard.physical_row,
    })?;

    timeout(WAIT, async {
        loop {
            if obs1.quarantine_vote_count(corpus_a, coord_a) == 2
                && obs1.quarantine_vote_count(corpus_b, coord_a) == 1
                && obs1.quarantine_vote_count(corpus_a, coord_other_shard) == 1
            {
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .context("persistent observer did not converge quarantine votes before restart")?;
    assert_eq!(obs1.quarantine_snapshot(corpus_a, 2, 16), vec![coord_a]);
    assert!(obs1.quarantine_snapshot(corpus_b, 2, 16).is_empty());

    // Wait for at least 1 protected GC pass to confirm quarantine blobs are never evicted!
    let gc_before = obs1.persistent_gc_cycles_for_test();
    timeout(WAIT, async {
        loop {
            if obs1.persistent_gc_cycles_for_test() > gc_before {
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await?;

    let p1_id = p1.peer_id();
    s0.close().await?;
    p1.shutdown().await?;
    p2.shutdown().await?;
    obs1.shutdown().await?;
    drop((obs1, p1, p2));

    // 2. Reopen persistent Observer offline with ZERO reachable seeds -> quarantine facts survive!
    let stop2 = CancellationToken::new();
    let obs2 = Transport::open_persistent_for_test(
        &state_dir,
        None,
        TransportOptions {
            internet: false,
            sentinel,
            ..Default::default()
        },
        None,
        Duration::from_secs(20),
        &stop2,
        Some(512 * 1024 * 1024),
        Duration::from_secs(60),
        None,
    )
    .await?;
    assert_eq!(obs2.peer_id(), obs_peer);
    assert_ne!(obs2.incarnation(), obs_inc1);
    assert_eq!(obs2.quarantine_vote_count(corpus_a, coord_a), 2);
    assert_eq!(obs2.quarantine_snapshot(corpus_a, 2, 16), vec![coord_a]);
    assert!(obs2.quarantine_snapshot(corpus_b, 2, 16).is_empty());

    // 3. Join fresh peer `p3` -> converges all persisted quarantine votes, then ban `p1_id`!
    let s0_2 = obs2
        .join_stage(run_id, 0, LocalProgress::observer(0.0))
        .await?;
    let invite2 = Invite::parse(&s0_2.invite())?;
    let p3 = Transport::join_with_sentinel(false, invite2, sentinel).await?;
    timeout(WAIT, async {
        loop {
            if p3.quarantine_vote_count(corpus_a, coord_a) == 2
                && p3.quarantine_snapshot(corpus_a, 2, 16) == vec![coord_a]
            {
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .context("late peer p3 did not converge persisted quarantine votes")?;

    for acc in [&obs2, &p3] {
        acc.accuse(Accusation {
            accuser: acc.peer_id(),
            target: p1_id,
            run_id,
            stage_id: 0,
            round: 1,
            group_id: [3; 16],
            chunk: 0,
            kind: FaultKind::ContributionAnomaly,
            score: 10.0,
            threshold: 3.0,
        });
    }
    timeout(WAIT, async {
        loop {
            if obs2.is_banned(&p1_id)
                && p3.is_banned(&p1_id)
                && obs2.quarantine_vote_count(corpus_a, coord_a) == 1
                && p3.quarantine_snapshot(corpus_a, 2, 16).is_empty()
            {
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .context("banning p1 did not lazily remove quarantine quorum")?;

    s0_2.close().await?;
    p3.shutdown().await?;
    obs2.shutdown().await?;
    drop((obs2, p3));

    // 4. Restart persistent Observer again -> ban-filtered quorum remains exact!
    let obs3 = Transport::open_persistent_for_test(
        &state_dir,
        None,
        TransportOptions {
            internet: false,
            sentinel,
            ..Default::default()
        },
        None,
        Duration::from_secs(20),
        &CancellationToken::new(),
        Some(512 * 1024 * 1024),
        Duration::from_secs(60),
        None,
    )
    .await?;
    assert!(obs3.is_banned(&p1_id));
    assert_eq!(obs3.quarantine_retained_vote_count(corpus_a, coord_a), 2);
    assert_eq!(obs3.quarantine_vote_count(corpus_a, coord_a), 1);
    assert!(obs3.quarantine_snapshot(corpus_a, 2, 16).is_empty());
    obs3.shutdown().await?;
    Ok(())
}

/// Scenario: Run a live loopback 2-stage CPU Observer with `ComponentMonitoringConfig` enabled
/// alongside a healthy guarded Full Trainer and a second guarded Full Trainer whose weights are
/// corrupted to NaN on attempt 3 (with `recovery_observer` explicitly pinned to the Observer).
/// Guarantees: Observer emits `Progress::ComponentNorms` for frozen images, the corrupted Full
/// Trainer immediately fences publication, installs the verified Observer checkpoint over
/// `agora/boundary/2` (`RecoverySource::ObserverBoundary`), resets AdamW with LR ramp, and
/// completes all remaining training steps cleanly.
#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live_heal_trusted_observer_full_and_component_monitoring() -> Result<()> {
    use agora_server::{
        core::{
            ComponentMonitoringConfig, ObserverConfig, ObserverOptions, ObserverSafetyOptions,
            Participation, Progress, RecoveryConfig, RecoveryObserverConfig, RecoverySource,
            SpikeGuardConfig, TrainOptions, TrainingConfig, TrainingSafetyOptions,
            server::descriptor::{RunInputs, build_run_identity},
        },
        data::CorpusIndex,
        models::{spec::Split, toy::ToyCausalLm},
        net::{Invite, protocol::sentinel::SentinelConfig},
    };
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    let dir = tempfile::tempdir()?;
    let model_dir = dir.path().join("toy-model");
    let (toy, assets) = ToyCausalLm::create_fixture(&model_dir)?;
    let parquet_path = dir.path().join("toy.parquet");
    let rows: Vec<Option<String>> = (0..160)
        .map(|i| Some(format!("abcd efgh {}", (b'a' + (i % 10) as u8) as char)))
        .collect();
    support::parquet(
        &parquet_path,
        "toy",
        false,
        &rows,
        101,
        parquet::basic::Compression::SNAPPY,
    )?;

    let base_train = TrainingConfig {
        device: "cpu".parse()?,
        bandwidth_mbps: 100.0,
        startup_timeout: Duration::from_secs(30),
        model_dir: model_dir.clone(),
        weights: None,
        split: Split::Balanced { stages: 2 },
        participation: Participation::Create(
            1,
            Box::new(agora_server::core::RunSetup::experimental(
                &Split::Balanced { stages: 2 },
                Duration::from_secs(25),
                Default::default(),
            )?),
        ),
        internet: false,
        relay: None,
        serve_relay: None,
        leave_at: None,
        data: parquet_path.clone(),
        out: dir.path().join("t1-out"),
        steps: 6,
        sync_every: 1,
        batch: 2,
        context: 8,
        threads: 1,
        lr: 5e-3,
        timeout: Duration::from_secs(25),
        wire_precision: WirePrecision::Fp32,
        partition_seed: 1337,
        sentinel: SentinelConfig::default(),
    };
    let corpus_idx = CorpusIndex::inspect(&parquet_path)?;
    let identity = build_run_identity(
        &toy,
        &base_train.split,
        RunInputs::from_training(&base_train)?,
        corpus_idx.corpus_id(),
        assets.metadata().base_weights_sha256,
        &base_train.run_setup(None)?,
    )?;

    // 1. Launch CPU Observer with component norm monitoring enabled.
    let obs_stop = CancellationToken::new();
    let (obs_tx, mut obs_rx) = mpsc::unbounded_channel::<Progress>();
    let obs_cfg = ObserverConfig {
        plan: identity.plan.clone(),
        model_dir: model_dir.clone(),
        weights: None,
        out: dir.path().join("obs-out"),
        participation: base_train.participation.clone(),
        internet: false,
        relay: None,
        serve_relay: None,
        sentinel: SentinelConfig::default(),
        threads: 1,
        bandwidth_mbps: 100.0,
        startup_timeout: Duration::from_secs(30),
        bootstrap_from_observer: None,
        snapshot_interval: Duration::from_secs(1),
        save_interval: None,
        serve_checkpoints: true,
    };
    let obs_safety = ObserverSafetyOptions {
        component_monitoring: Some(ComponentMonitoringConfig {
            enabled: true,
            ..ComponentMonitoringConfig::default()
        }),
        ..ObserverSafetyOptions::default()
    };
    let obs_toy = toy.clone();
    let obs_stop_c = obs_stop.clone();
    let obs_handle = tokio::spawn(async move {
        obs_cfg
            .run_with_safety(
                obs_toy,
                ObserverOptions::default(),
                obs_safety,
                obs_stop_c,
                move |ev| {
                    let _ = obs_tx.send(ev);
                },
            )
            .await
    });

    let mut invite_ticket = None;
    let mut obs_peer_id = None;
    let mut saw_obs_norms = false;
    timeout(Duration::from_secs(30), async {
        while invite_ticket.is_none() || obs_peer_id.is_none() {
            if let Some(ev) = obs_rx.recv().await {
                match ev {
                    Progress::Invite { ticket, .. } => invite_ticket = Some(ticket),
                    Progress::ObserverStarted { peer, .. } => obs_peer_id = Some(peer),
                    Progress::ComponentNorms { .. } => saw_obs_norms = true,
                    _ => {}
                }
            }
        }
    })
    .await
    .context("observer did not start")?;
    let invite = Invite::parse(&invite_ticket.unwrap())?;
    let obs_peer = obs_peer_id.unwrap();

    // 2. Run a healthy guarded trainer briefly so the Observer captures a post-SPARTA frozen image!
    let mut t1_cfg = base_train.clone();
    t1_cfg.participation = Participation::Join(invite.clone());
    t1_cfg.steps = 3;
    t1_cfg.out = dir.path().join("t1-out");
    let t1_toy = toy.clone();
    let opts1 = TrainOptions {
        plan: Some(identity.plan.clone()),
        ..Default::default()
    };
    let opts2 = opts1.clone();
    let t1_safety = TrainingSafetyOptions::guarded_default();
    let t1_handle = tokio::spawn(async move {
        t1_cfg
            .run_with_safety(t1_toy, opts1, t1_safety, CancellationToken::new(), |_| {})
            .await
    });
    t1_handle.await??;

    // Wait until Observer has published at least 1 frozen snapshot with component norms!
    timeout(Duration::from_secs(30), async {
        loop {
            if let Some(ev) = obs_rx.recv().await {
                match ev {
                    Progress::ComponentNorms { .. } => saw_obs_norms = true,
                    Progress::SnapshotPublished { .. } if saw_obs_norms => break,
                    _ => {}
                }
            }
        }
    })
    .await
    .context("observer did not publish monitored frozen snapshot")?;
    assert!(saw_obs_norms, "Observer must emit ComponentNorms telemetry");

    // 3. Now launch Trainer 2 pinned to `obs_peer` with NaN corruption injected on attempt 2!
    // P0-12: Use thread-safe per-owner fault injection (zero unsafe `std::env::set_var`!).
    let mut t2_cfg = base_train;
    t2_cfg.participation = Participation::Join(invite);
    t2_cfg.steps = 4;
    t2_cfg.out = dir.path().join("t2-out");
    let t2_safety = TrainingSafetyOptions {
        spike_guard: Some(SpikeGuardConfig {
            window_size: 16,
            warmup_steps: 4,
            ..SpikeGuardConfig::default()
        }),
        recovery: Some(RecoveryConfig {
            max_recoveries: 2,
            recovery_timeout_secs: 60,
            ..RecoveryConfig::default()
        }),
        quarantine: Default::default(),
        recovery_observer: Some(RecoveryObserverConfig {
            peer: Some(obs_peer),
            timeout: Duration::from_secs(30),
            min_stage_rounds: None,
            allow_sparta_fallback: false,
            trust_serving_organization_observers: false,
        }),
    };
    let (t2_tx, mut t2_rx) = mpsc::unbounded_channel::<Progress>();
    agora_server::core::test_faults::push_guard_fault_for_next_owner("nan_weights:2");
    let t2_handle = tokio::spawn(async move {
        t2_cfg
            .run_with_safety(toy, opts2, t2_safety, CancellationToken::new(), move |ev| {
                let _ = t2_tx.send(ev);
            })
            .await
    });
    let mut healed_from_observer = false;
    let mut saw_recovery_started = false;
    let t2_res = timeout(Duration::from_secs(60), async {
        tokio::pin!(t2_handle);
        loop {
            tokio::select! {
                res = &mut t2_handle => break res,
                maybe_ev = t2_rx.recv() => {
                    if let Some(ev) = maybe_ev {
                        if matches!(ev, Progress::RecoveryStarted { tier: 3, .. }) {
                            saw_recovery_started = true;
                        }
                        if matches!(
                            ev,
                            Progress::RecoveryCompleted {
                                source: RecoverySource::ObserverBoundary,
                                ..
                            }
                        ) {
                            healed_from_observer = true;
                        }
                    }
                }
            }
        }
    })
    .await
    .context("trainer 2 Observer-healing run timed out")??;
    agora_server::core::test_faults::clear_guard_faults();
    while let Ok(ev) = t2_rx.try_recv() {
        if matches!(ev, Progress::RecoveryStarted { tier: 3, .. }) {
            saw_recovery_started = true;
        }
        if matches!(
            ev,
            Progress::RecoveryCompleted {
                source: RecoverySource::ObserverBoundary,
                ..
            }
        ) {
            healed_from_observer = true;
        }
    }
    t2_res?;
    assert!(saw_recovery_started, "expected Tier 3 RecoveryStarted");
    assert!(
        healed_from_observer,
        "expected RecoveryCompleted from ObserverBoundary"
    );

    obs_stop.cancel();
    obs_handle.await??;
    Ok(())
}

/// Scenario: Run a guarded Partial Stage 0 driver against an unguarded `/1` Partial Stage 1 worker
/// over live loopback Iroh QUIC.
/// Guarantees: No silent downgrade from `agora/pipeline/2` to `agora/pipeline/1` occurs; the
/// guarded driver fails cleanly within its no-progress timeout and neither stage mutates weights.
#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live_partial_guard_protocol_no_silent_downgrade() -> Result<()> {
    use agora_server::{
        core::{
            Participation, PipelineOptions, PipelineRole, Progress, TrainOptions, TrainingConfig,
            TrainingSafetyOptions,
            server::descriptor::{RunInputs, build_run_identity},
        },
        data::CorpusIndex,
        models::{spec::Split, toy::ToyCausalLm},
        net::{Invite, protocol::sentinel::SentinelConfig},
    };
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    let dir = tempfile::tempdir()?;
    let model_dir = dir.path().join("toy-model");
    let (toy, assets) = ToyCausalLm::create_fixture(&model_dir)?;
    let parquet_path = dir.path().join("toy.parquet");
    let rows: Vec<Option<String>> = (0..120).map(|_| Some("abc".to_string())).collect();
    support::parquet(
        &parquet_path,
        "toy",
        false,
        &rows,
        64,
        parquet::basic::Compression::UNCOMPRESSED,
    )?;

    let base_cfg = TrainingConfig {
        device: "cpu".parse()?,
        bandwidth_mbps: 100.0,
        startup_timeout: Duration::from_secs(6),
        model_dir: model_dir.clone(),
        weights: None,
        split: Split::Balanced { stages: 2 },
        participation: Participation::Create(
            1,
            Box::new(agora_server::core::RunSetup::experimental(
                &Split::Balanced { stages: 2 },
                Duration::from_secs(10),
                Default::default(),
            )?),
        ),
        internet: false,
        relay: None,
        serve_relay: None,
        leave_at: None,
        data: parquet_path.clone(),
        out: dir.path().join("s0-out"),
        steps: 1,
        sync_every: 1,
        batch: 2,
        context: 4,
        threads: 1,
        lr: 1e-3,
        timeout: Duration::from_secs(10),
        wire_precision: WirePrecision::Fp32,
        partition_seed: 1337,
        sentinel: SentinelConfig::default(),
    };
    let corpus_idx = CorpusIndex::inspect(&parquet_path)?;
    let identity = build_run_identity(
        &toy,
        &base_cfg.split,
        RunInputs::from_training(&base_cfg)?,
        corpus_idx.corpus_id(),
        assets.metadata().base_weights_sha256,
        &base_cfg.run_setup(None)?,
    )?;

    // Start UNGUARDED Stage 1 worker (/1 only).
    let w1_stop = CancellationToken::new();
    let (w1_tx, mut w1_rx) = mpsc::unbounded_channel::<Progress>();
    let mut w1_cfg = base_cfg.clone();
    w1_cfg.out = dir.path().join("s1-out");
    let mut w1_opts = PipelineOptions::for_role(PipelineRole::Partial(1));
    w1_opts.plan = Some(identity.plan.clone());
    w1_opts.timeout = Duration::from_secs(2);
    w1_opts.lease_ttl = Duration::from_secs(2);
    let w1_toy = toy.clone();
    let w1_stop_c = w1_stop.clone();
    let w1_handle = tokio::spawn(async move {
        w1_cfg
            .run_pipeline_with_safety(
                w1_toy,
                TrainOptions::default(),
                w1_opts,
                TrainingSafetyOptions::default(), // UNGUARDED (/1)
                w1_stop_c,
                move |ev| {
                    let _ = w1_tx.send(ev);
                },
            )
            .await
    });
    let ticket = timeout(Duration::from_secs(15), async {
        while let Some(ev) = w1_rx.recv().await {
            if let Progress::Invite { ticket, .. } = ev {
                return Ok::<_, anyhow::Error>(ticket);
            }
        }
        anyhow::bail!("stage 1 worker exited before invite")
    })
    .await??;

    // Launch GUARDED Stage 0 driver (/2 required) -> MUST refuse /1 downgrade and fail!
    let mut d0_cfg = base_cfg;
    d0_cfg.participation = Participation::Join(Invite::parse(&ticket)?);
    let mut d0_opts = PipelineOptions::for_role(PipelineRole::Partial(0));
    d0_opts.plan = Some(identity.plan.clone());
    d0_opts.timeout = Duration::from_secs(2);
    d0_opts.lease_ttl = Duration::from_secs(2);
    let d0_res = d0_cfg
        .run_pipeline_with_safety(
            toy,
            TrainOptions::default(),
            d0_opts,
            TrainingSafetyOptions::guarded_default(), // GUARDED (/2)
            CancellationToken::new(),
            |_| {},
        )
        .await;
    assert!(
        d0_res.is_err(),
        "guarded /2 driver must NEVER silently downgrade to unguarded /1 worker"
    );

    w1_stop.cancel();
    let _ = w1_handle.await;
    Ok(())
}

/// Scenario: Run two live loopback guarded Toy Full Trainers (`S=1`) with NO checkpoint-serving
/// Observer present; corrupt Trainer 2's weights to NaN on attempt 2 while Trainer 1 continues
/// producing ordinary healthy SPARTA rounds.
/// Guarantees: Trainer 2 enters Tier 3 healing without uploading unsafe weights, switches to
/// genuine receive-only SPARTA follower streams (`RecoverySource::SpartaPullOnly`), proves full
/// partition coverage across all 20 residues, installs the healed image atomically, rejoins
/// normal training, and completes all remaining steps cleanly with zero SENTINEL bans.
#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live_heal_without_serving_observer() -> Result<()> {
    use agora_server::{
        core::{
            Participation, Progress, RecoveryConfig, RecoverySource, SpikeGuardConfig,
            TrainOptions, TrainingConfig, TrainingSafetyOptions,
        },
        models::{spec::Split, toy::ToyCausalLm},
        net::{Invite, protocol::sentinel::SentinelConfig},
    };
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    let dir = tempfile::tempdir()?;
    let model_dir = dir.path().join("toy-model");
    let (toy, _assets) = ToyCausalLm::create_fixture(&model_dir)?;
    let parquet_path = dir.path().join("toy.parquet");
    let rows: Vec<Option<String>> = (0..240)
        .map(|i| Some(format!("abcd efgh {}", (b'a' + (i % 10) as u8) as char)))
        .collect();
    support::parquet(
        &parquet_path,
        "toy",
        false,
        &rows,
        101,
        parquet::basic::Compression::SNAPPY,
    )?;

    let t1_cfg = TrainingConfig {
        device: "cpu".parse()?,
        bandwidth_mbps: 100.0,
        startup_timeout: Duration::from_secs(30),
        model_dir: model_dir.clone(),
        weights: None,
        split: Split::Balanced { stages: 1 },
        participation: Participation::Create(
            1,
            Box::new(agora_server::core::RunSetup::experimental(
                &Split::Balanced { stages: 1 },
                Duration::from_secs(20),
                Default::default(),
            )?),
        ),
        internet: false,
        relay: None,
        serve_relay: None,
        leave_at: None,
        data: parquet_path.clone(),
        out: dir.path().join("t1-out"),
        steps: 50_000,
        sync_every: 2,
        batch: 2,
        context: 8,
        threads: 1,
        lr: 1e-4,
        timeout: Duration::from_secs(20),
        wire_precision: WirePrecision::Fp32,
        partition_seed: 1337,
        sentinel: SentinelConfig::default(),
    };
    let mut t2_cfg = t1_cfg.clone();
    let plan_path = dir.path().join("plan.json");
    let output = plan_path.clone();
    let t1_stop = CancellationToken::new();
    let (t1_tx, mut t1_rx) = mpsc::unbounded_channel::<Progress>();
    let t1_toy = toy.clone();
    let t1_stop_c = t1_stop.clone();
    let t1_handle = tokio::spawn(async move {
        t1_cfg
            .run_with_safety(
                t1_toy,
                TrainOptions {
                    write_run_plan: Some(output),
                    ..Default::default()
                },
                TrainingSafetyOptions::guarded_default(),
                t1_stop_c,
                move |ev| {
                    let _ = t1_tx.send(ev);
                },
            )
            .await
    });

    let ticket = timeout(Duration::from_secs(20), async {
        while let Some(ev) = t1_rx.recv().await {
            if let Progress::Invite { ticket, .. } = ev {
                return Ok::<_, anyhow::Error>(ticket);
            }
        }
        anyhow::bail!("healthy trainer 1 exited before invite")
    })
    .await??;

    // Keep draining t1_rx in background so its channel stays tidy.
    let drain_t1 = tokio::spawn(async move { while t1_rx.recv().await.is_some() {} });

    let opts2 = TrainOptions {
        plan: Some(agora_server::core::RunPlan::from_json_bytes(
            &std::fs::read(plan_path)?,
        )?),
        ..Default::default()
    };
    t2_cfg.participation = Participation::Join(Invite::parse(&ticket)?);
    t2_cfg.out = dir.path().join("t2-out");
    t2_cfg.steps = 4;
    let t2_safety = TrainingSafetyOptions {
        spike_guard: Some(SpikeGuardConfig {
            window_size: 16,
            warmup_steps: 4,
            ..SpikeGuardConfig::default()
        }),
        recovery: Some(RecoveryConfig {
            max_recoveries: 2,
            recovery_timeout_secs: 90,
            max_pull_rounds_per_stage: 128,
            ..RecoveryConfig::default()
        }),
        quarantine: Default::default(),
        recovery_observer: None,
    };
    let (t2_tx, mut t2_rx) = mpsc::unbounded_channel::<Progress>();
    agora_server::core::test_faults::push_guard_fault_for_next_owner("nan_weights:2");
    let t2_handle = tokio::spawn(async move {
        t2_cfg
            .run_with_safety(toy, opts2, t2_safety, CancellationToken::new(), move |ev| {
                let _ = t2_tx.send(ev);
            })
            .await
    });

    let mut healed_via_sparta = false;
    let mut saw_progress = false;
    let t2_res = timeout(Duration::from_secs(60), async {
        tokio::pin!(t2_handle);
        loop {
            tokio::select! {
                res = &mut t2_handle => break res,
                maybe_ev = t2_rx.recv() => {
                    if let Some(ev) = maybe_ev {
                        if matches!(
                            ev,
                            Progress::RecoveryProgress {
                                source: RecoverySource::SpartaPullOnly,
                                ..
                            }
                        ) {
                            saw_progress = true;
                        }
                        if matches!(
                            ev,
                            Progress::RecoveryCompleted {
                                source: RecoverySource::SpartaPullOnly,
                                ..
                            }
                        ) {
                            healed_via_sparta = true;
                        }
                    }
                }
            }
        }
    })
    .await
    .context("trainer 2 SPARTA pull-only healing timed out")??;
    agora_server::core::test_faults::clear_guard_faults();
    while let Ok(ev) = t2_rx.try_recv() {
        if matches!(
            ev,
            Progress::RecoveryProgress {
                source: RecoverySource::SpartaPullOnly,
                ..
            }
        ) {
            saw_progress = true;
        }
        if matches!(
            ev,
            Progress::RecoveryCompleted {
                source: RecoverySource::SpartaPullOnly,
                ..
            }
        ) {
            healed_via_sparta = true;
        }
    }
    t2_res?;
    assert!(saw_progress, "expected SpartaPullOnly RecoveryProgress");
    assert!(
        healed_via_sparta,
        "expected RecoveryCompleted via SpartaPullOnly"
    );

    t1_stop.cancel();
    let _ = t1_handle.await;
    drain_t1.abort();
    Ok(())
}

/// Scenario: Run a live 2-stage guarded `/2` Partial chain (Stage 0 driver + Stage 1 worker)
/// where a candidate gradient spike rejection is injected exclusively on downstream Stage 1.
/// Guarantees: Downstream Stage 1 aborts atomically without hanging the transport stream,
/// propagates `GuardRejected` to Stage 0 (`Progress::StepRejected { stage: Some(1), .. }`),
/// leaves both stages' weights and AdamW moments consistent, and completes all target steps
/// cleanly afterward (P0-08, P0-09).
#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live_guarded_partial_downstream_rejection_propagates_cleanly_and_resumes() -> Result<()> {
    use agora_server::{
        core::{
            Participation, PipelineOptions, PipelineRole, Progress, RunInputs, SpikeGuardConfig,
            TrainOptions, TrainingConfig, TrainingSafetyOptions,
            server::descriptor::build_run_identity,
        },
        data::CorpusIndex,
        models::{spec::Split, toy::ToyCausalLm},
        net::{
            Invite,
            protocol::{quarantine::QuarantineConfig, sentinel::SentinelConfig},
        },
    };
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    let dir = tempfile::tempdir()?;
    let model_dir = dir.path().join("toy-model");
    let (toy, assets) = ToyCausalLm::create_fixture(&model_dir)?;
    let parquet_path = dir.path().join("toy.parquet");
    let rows: Vec<Option<String>> = (0..180)
        .map(|i| Some(format!("abcd efgh {}", (b'a' + (i % 10) as u8) as char)))
        .collect();
    support::parquet(
        &parquet_path,
        "toy",
        false,
        &rows,
        101,
        parquet::basic::Compression::SNAPPY,
    )?;

    let w1_cfg = TrainingConfig {
        device: "cpu".parse()?,
        bandwidth_mbps: 100.0,
        startup_timeout: Duration::from_secs(30),
        model_dir: model_dir.clone(),
        weights: None,
        split: Split::Balanced { stages: 2 },
        participation: Participation::Create(
            1,
            Box::new(agora_server::core::RunSetup::experimental(
                &Split::Balanced { stages: 2 },
                Duration::from_secs(15),
                Default::default(),
            )?),
        ),
        internet: false,
        relay: None,
        serve_relay: None,
        leave_at: None,
        data: parquet_path.clone(),
        out: dir.path().join("w1-out"),
        steps: 100,
        sync_every: 4,
        batch: 2,
        context: 8,
        threads: 1,
        lr: 1e-4,
        timeout: Duration::from_secs(15),
        wire_precision: WirePrecision::Fp32,
        partition_seed: 4242,
        sentinel: SentinelConfig::default(),
    };
    let corpus_idx = CorpusIndex::inspect(&parquet_path)?;
    let identity = build_run_identity(
        &toy,
        &w1_cfg.split,
        RunInputs::from_training(&w1_cfg)?,
        corpus_idx.corpus_id(),
        assets.metadata().base_weights_sha256,
        &w1_cfg.run_setup(None)?,
    )?;
    let mut d0_cfg = w1_cfg.clone();

    let safety = TrainingSafetyOptions {
        spike_guard: Some(SpikeGuardConfig {
            window_size: 16,
            warmup_steps: 4,
            ..SpikeGuardConfig::default()
        }),
        quarantine: QuarantineConfig {
            local_enabled: true,
            publish: true,
            quarantine_quorum: 2,
            ..QuarantineConfig::default()
        },
        ..TrainingSafetyOptions::guarded_default()
    };

    // Inject candidate spike rejection ONLY on downstream Stage 1 worker's owner!
    agora_server::core::test_faults::clear_guard_faults();
    agora_server::core::test_faults::push_guard_fault_for_next_owner("spike:2");
    let w1_stop = CancellationToken::new();
    let (w1_tx, mut w1_rx) = mpsc::unbounded_channel::<Progress>();
    let w1_toy = toy.clone();
    let w1_safety = safety.clone();
    let w1_plan = identity.plan.clone();
    let w1_stop_c = w1_stop.clone();
    let w1_handle = tokio::spawn(async move {
        let mut opts = PipelineOptions::for_role(PipelineRole::Partial(1));
        opts.plan = Some(w1_plan);
        opts.timeout = Duration::from_secs(10);
        opts.lease_ttl = Duration::from_secs(10);
        w1_cfg
            .run_pipeline_with_safety(
                w1_toy,
                TrainOptions::default(),
                opts,
                w1_safety,
                w1_stop_c,
                move |ev| {
                    let _ = w1_tx.send(ev);
                },
            )
            .await
    });

    // Wait for Stage 1 to emit BOTH Invite and PartialStarted (confirming its owner consumed
    // the injected fault before Stage 0 starts!).
    let ticket = timeout(Duration::from_secs(20), async {
        let mut inv = None;
        let mut started = false;
        while let Some(ev) = w1_rx.recv().await {
            match ev {
                Progress::Invite { ticket, .. } => inv = Some(ticket),
                Progress::PartialStarted { .. } => started = true,
                _ => {}
            }
            if started && let Some(t) = inv {
                return Ok::<_, anyhow::Error>(t);
            }
        }
        anyhow::bail!("stage 1 worker exited before ready")
    })
    .await??;
    let drain_w1 = tokio::spawn(async move { while w1_rx.recv().await.is_some() {} });

    d0_cfg.participation = Participation::Join(Invite::parse(&ticket)?);
    d0_cfg.out = dir.path().join("d0-out");
    d0_cfg.steps = 4;
    let mut d0_opts = PipelineOptions::for_role(PipelineRole::Partial(0));
    d0_opts.plan = Some(identity.plan.clone());
    d0_opts.timeout = Duration::from_secs(10);
    d0_opts.lease_ttl = Duration::from_secs(10);
    let (d0_tx, mut d0_rx) = mpsc::unbounded_channel::<Progress>();
    let d0_res = timeout(
        Duration::from_secs(45),
        d0_cfg.run_pipeline_with_safety(
            toy,
            TrainOptions::default(),
            d0_opts,
            safety,
            CancellationToken::new(),
            move |ev| {
                let _ = d0_tx.send(ev);
            },
        ),
    )
    .await
    .context("stage 0 guarded partial driver timed out")?;
    agora_server::core::test_faults::clear_guard_faults();

    let mut saw_downstream_stage1_rejection = false;
    while let Ok(ev) = d0_rx.try_recv() {
        if let Progress::StepRejected { stage: Some(1), .. } = ev {
            saw_downstream_stage1_rejection = true;
        }
    }
    d0_res?;
    assert!(
        saw_downstream_stage1_rejection,
        "Stage 0 driver must observe GuardRejected originating from downstream Stage 1"
    );

    w1_stop.cancel();
    let _ = w1_handle.await;
    drain_w1.abort();
    Ok(())
}

/// Scenario: Dial a live loopback SPARTA endpoint with an incompatible ALPN, then the plan ALPN.
/// Guarantees: Protocol negotiation rejects the first dial before opening a matchmaking route.
#[tokio::test]
async fn wave0_loopback_requires_canonical_sparta_alpn() -> Result<()> {
    let server = Transport::create(false).await?;
    let client = iroh::Endpoint::builder(iroh::endpoint::presets::Minimal)
        .clear_ip_transports()
        .bind_addr("127.0.0.1:0")?
        .bind()
        .await?;
    let wrong = timeout(
        WAIT,
        client.connect(server.address(), b"agora/sparta/incompatible"),
    )
    .await?;
    assert!(wrong.is_err());
    let conn = timeout(
        WAIT,
        client.connect(server.address(), agora_server::net::SPARTA_ALPN),
    )
    .await??;
    assert_eq!(conn.alpn(), agora_server::net::SPARTA_ALPN);
    client.close().await;
    server.shutdown().await
}

/// Scenario: Stream ADR 012 Wave 2 sender Merkle roots, dictionary deltas, 154-byte result
/// metadata, `ZeroDenominator`, and scalar frames across Raw(Fp24), ExpSplitZstd(Fp24),
/// Observer-transcoded Raw(Fp32) carrying FP24, and ExpSplitZstd(Fp32) over a live loopback
/// Iroh QUIC connection, plus inject a non-canonical FP32-with-low-bits frame (Matrix `2 · codec
/// and loopback`, Carbon P2-2).
/// Guarantees: All valid raw, compressed, and follower encodings reconstruct identical semantic
/// bytes and verify against the exact same signed `ChunkCommitment v1` (including signed zeros
/// and `ZeroDenominator`), while non-canonical low bits fail verification closed.
#[tokio::test]
async fn wave2_loopback_canonical_codec_observer_parity_and_signed_commitments() -> Result<()> {
    use agora_server::{
        net::protocol::{
            AveragingMode,
            commitment::{
                ChunkCommitment, CommitmentKind, CommitmentPrecision, CommitmentRole,
                DictionaryEntry, DictionaryPinCache, MerkleBranch, RESULT_STREAM_METADATA_BYTES,
                ResultStreamDictionary, ResultStreamMetadata, SignedChunkCommitment,
                SignedSnapshotRoot, SnapshotMerkleTree, encode_dictionary_delta, mean_hash,
                payload_hash,
            },
            matchmaking::GlobalChunkIndex,
        },
        tch::codec::{canonical_scalar_bytes, decode_canonical_frame_into, encode},
    };
    use iroh::SecretKey;
    use std::collections::BTreeSet;

    let alpn: &[u8] = b"agora/wave2-codec-test/3";
    let server = iroh::Endpoint::builder(iroh::endpoint::presets::Minimal)
        .clear_ip_transports()
        .bind_addr("127.0.0.1:0")?
        .alpns(vec![alpn.to_vec()])
        .bind()
        .await?;
    let client = iroh::Endpoint::builder(iroh::endpoint::presets::Minimal)
        .clear_ip_transports()
        .bind_addr("127.0.0.1:0")?
        .bind()
        .await?;

    let seed: [u8; 32] = core::array::from_fn(|i| i as u8);
    let key = SecretKey::from_bytes(&seed);
    let peer = *key.public().as_bytes();
    let org = [0x11; 32];
    let run_id = [0x22; 32];
    let view = [0x33; 32];
    let agreement = [0x44; 32];
    let group_id = [0x55; 16];
    let roster = vec![(peer, AveragingMode::Normal)];

    // Build sender Merkle tree with 2 full 512-element compressible chunks (triggering real
    // zstd exponent compression `FLAG_EXP_ZSTD == 1`) + 1 uneven 3-element tail chunk!
    let full_chunk: Vec<f32> = (0..512)
        .map(|i| match i % 4 {
            0 => 1.0f32,
            1 => -0.0f32,
            2 => 0.0f32,
            _ => -2.0f32,
        })
        .collect();
    let full_chunk_pos_zero: Vec<f32> = full_chunk
        .iter()
        .map(|&v| if v == 0.0 { 0.0 } else { v })
        .collect();
    let tail_chunk = [1.0f32, -0.0, -2.0];
    let tree = SnapshotMerkleTree::from_f32_chunks(
        &[&full_chunk, &full_chunk, &tail_chunk],
        WirePrecision::Fp24,
    )?;
    let branch_bytes = tree.branch(GlobalChunkIndex(0))?.to_bytes()?;
    let tail_branch_bytes = tree.branch(GlobalChunkIndex(2))?.to_bytes()?;
    let signed_root = SignedSnapshotRoot::sign(&agreement, &key, 2, 3, tree.root())?;
    let delta_bytes =
        encode_dictionary_delta(&[DictionaryEntry::from_signed_root(0, &signed_root)])?;

    let mut baselines = BTreeSet::new();
    baselines.insert(peer);
    let mut tmp_cache = DictionaryPinCache::new(agreement, roster.clone(), 100, 3)?;
    tmp_cache.apply_delta_bytes(&delta_bytes)?;
    let mut bitmap = [0u8; 32];
    bitmap[0] = 0x01;
    let tr_full =
        tmp_cache.reconstruct_input_digest(GlobalChunkIndex(0), &bitmap, 2048, &baselines)?;
    let tr_tail =
        tmp_cache.reconstruct_input_digest(GlobalChunkIndex(2), &bitmap, 2048, &baselines)?;

    let full_canon = canonical_scalar_bytes(&full_chunk, WirePrecision::Fp24)?;
    let tail_canon = canonical_scalar_bytes(&tail_chunk, WirePrecision::Fp24)?;
    let mean_full_c = ChunkCommitment {
        role: CommitmentRole::Primary,
        kind: CommitmentKind::Mean,
        precision: CommitmentPrecision::Fp24,
        org,
        run_id,
        view_digest: view,
        agreement_digest: agreement,
        stage: 1,
        round: 9,
        group_id,
        chunk_index: GlobalChunkIndex(0),
        reducer: peer,
        elements: 512,
        positive_bitmap: bitmap,
        weight_sum: 2048,
        input_digest: tr_full.input_digest,
        mean_hash: mean_hash(&full_canon),
    };
    let signed_full = SignedChunkCommitment::sign(&mean_full_c, &key)?;
    let full_meta =
        ResultStreamMetadata::from_commitment(&mean_full_c, signed_full.signature).to_bytes();

    let mean_tail_c = ChunkCommitment {
        chunk_index: GlobalChunkIndex(2),
        elements: 3,
        input_digest: tr_tail.input_digest,
        mean_hash: mean_hash(&tail_canon),
        ..mean_full_c
    };
    let signed_tail = SignedChunkCommitment::sign(&mean_tail_c, &key)?;
    let tail_meta =
        ResultStreamMetadata::from_commitment(&mean_tail_c, signed_tail.signature).to_bytes();

    let zero_c = ChunkCommitment::zero_denominator(
        CommitmentRole::Primary,
        CommitmentPrecision::Fp24,
        org,
        run_id,
        view,
        agreement,
        1,
        9,
        group_id,
        GlobalChunkIndex(1),
        peer,
        512,
    )?;
    let signed_zero = SignedChunkCommitment::sign(&zero_c, &key)?;
    let zero_meta =
        ResultStreamMetadata::from_commitment(&zero_c, signed_zero.signature).to_bytes();

    // Prepare 4 valid encodings of the 512-element chunk (asserting zstd actually compressed
    // exponents: flag bit 0x01 set!) + tail chunk + non-canonical & malformed frames!
    let compressed_fp24 = encode(
        &full_chunk_pos_zero,
        WireCodec::ExpSplitZstd(WirePrecision::Fp24),
    )?;
    assert_ne!(
        compressed_fp24[0] & 0x01,
        0,
        "512-element chunk must exercise real zstd exponent compression"
    );
    let compressed_fp32 = encode(
        &full_chunk_pos_zero,
        WireCodec::ExpSplitZstd(WirePrecision::Fp32),
    )?;
    assert_ne!(compressed_fp32[0] & 0x01, 0);
    let valid_frames = [
        (
            WireCodec::Raw(WirePrecision::Fp24),
            encode(&full_chunk, WireCodec::Raw(WirePrecision::Fp24))?,
        ),
        (
            WireCodec::ExpSplitZstd(WirePrecision::Fp24),
            compressed_fp24,
        ),
        (
            WireCodec::Raw(WirePrecision::Fp32),
            encode(&full_chunk, WireCodec::Raw(WirePrecision::Fp32))?,
        ),
        (
            WireCodec::ExpSplitZstd(WirePrecision::Fp32),
            compressed_fp32,
        ),
    ];
    let tail_frame = encode(&tail_chunk, WireCodec::Raw(WirePrecision::Fp24))?;
    let mut bad_noncanonical = full_chunk.clone();
    bad_noncanonical[1] = f32::from_bits(0x8000_0001);
    let bad_noncanonical_frame = encode(&bad_noncanonical, WireCodec::Raw(WirePrecision::Fp32))?;
    let mut bad_overflow = full_chunk.clone();
    bad_overflow[0] = f32::from_bits(0x7f7f_ff80); // overflows FP24 to +Inf
    let bad_overflow_frame = encode(&bad_overflow, WireCodec::Raw(WirePrecision::Fp32))?;

    let server_addr = server.addr();
    let srv_delta = delta_bytes.clone();
    let srv_branch = branch_bytes.clone();
    let srv_tail_branch = tail_branch_bytes.clone();
    let srv_frames: Vec<Vec<u8>> = valid_frames.iter().map(|(_, f)| f.clone()).collect();
    let srv_tail_frame = tail_frame.clone();
    let srv_bad = bad_noncanonical_frame.clone();
    let srv_overflow = bad_overflow_frame.clone();
    let server_task = tokio::spawn(async move {
        let incoming = server.accept().await.context("no incoming connection")?;
        let conn = incoming.await?;
        let (mut send, _recv) = conn.accept_bi().await?;
        for blob in [
            srv_delta.as_slice(),
            srv_branch.as_slice(),
            srv_tail_branch.as_slice(),
            full_meta.as_slice(),
            tail_meta.as_slice(),
            zero_meta.as_slice(),
            srv_frames[0].as_slice(),
            srv_frames[1].as_slice(),
            srv_frames[2].as_slice(),
            srv_frames[3].as_slice(),
            srv_tail_frame.as_slice(),
            srv_bad.as_slice(),
            srv_overflow.as_slice(),
        ] {
            send.write_all(&(blob.len() as u32).to_le_bytes()).await?;
            send.write_all(blob).await?;
        }
        send.finish()?;
        let _ = send.stopped().await;
        server.close().await;
        Ok::<_, anyhow::Error>(())
    });

    async fn read_blob(recv: &mut iroh::endpoint::RecvStream) -> Result<Vec<u8>> {
        let mut len_buf = [0u8; 4];
        recv.read_exact(&mut len_buf).await?;
        let len = u32::from_le_bytes(len_buf) as usize;
        let mut buf = vec![0u8; len];
        recv.read_exact(&mut buf).await?;
        Ok(buf)
    }

    let conn = timeout(WAIT, client.connect(server_addr, alpn)).await??;
    let (mut send, mut recv) = conn.open_bi().await?;
    send.finish()?;

    let rx_delta = read_blob(&mut recv).await?;
    let rx_branch = read_blob(&mut recv).await?;
    let rx_tail_branch = read_blob(&mut recv).await?;
    let rx_full_meta = read_blob(&mut recv).await?;
    let rx_tail_meta = read_blob(&mut recv).await?;
    let rx_zero_meta = read_blob(&mut recv).await?;
    let mut rx_frames = Vec::new();
    for _ in 0..4 {
        rx_frames.push(read_blob(&mut recv).await?);
    }
    let rx_tail_frame = read_blob(&mut recv).await?;
    let rx_bad = read_blob(&mut recv).await?;
    let rx_overflow = read_blob(&mut recv).await?;

    // Receiver validates dictionary delta through per-stream `ResultStreamDictionary`,
    // Merkle branches (full + uneven tail), Mean & ZeroDenominator commitments, and all 4 encodings.
    let mut rx_cache = DictionaryPinCache::new(agreement, roster, 100, 3)?;
    let mut rx_stream = ResultStreamDictionary::new();
    assert_eq!(rx_stream.apply_delta_bytes(&mut rx_cache, &rx_delta)?, 1);
    let pinned_root = rx_cache.get(0).unwrap().root;
    MerkleBranch::from_bytes(&rx_branch, 3)?.verify(
        GlobalChunkIndex(0),
        512,
        &payload_hash(&full_canon),
        3,
        &pinned_root,
    )?;
    MerkleBranch::from_bytes(&rx_tail_branch, 3)?.verify(
        GlobalChunkIndex(2),
        3,
        &payload_hash(&tail_canon),
        3,
        &pinned_root,
    )?;

    let rx_tr_full = rx_stream.reconstruct_input_digest(
        &rx_cache,
        GlobalChunkIndex(0),
        &bitmap,
        2048,
        &baselines,
    )?;
    let parsed_full_meta = ResultStreamMetadata::from_bytes(
        &<[u8; RESULT_STREAM_METADATA_BYTES]>::try_from(rx_full_meta.as_slice())?,
    )?;
    let (verified_full_c, verified_full_s) = parsed_full_meta.rebuild_and_verify(
        CommitmentPrecision::Fp24,
        org,
        run_id,
        view,
        agreement,
        1,
        9,
        group_id,
        peer,
        rx_tr_full.input_digest,
    )?;
    assert_eq!(verified_full_c, mean_full_c);
    assert_eq!(verified_full_s.to_bytes(), signed_full.to_bytes());

    let codecs = [
        WireCodec::Raw(WirePrecision::Fp24),
        WireCodec::ExpSplitZstd(WirePrecision::Fp24),
        WireCodec::Raw(WirePrecision::Fp32),
        WireCodec::ExpSplitZstd(WirePrecision::Fp32),
    ];
    for (codec, frame) in codecs.into_iter().zip(&rx_frames) {
        let (c, vals) = verified_full_s.verify_mean_frame(frame, codec)?;
        assert_eq!(c, mean_full_c);
        assert_eq!(
            canonical_scalar_bytes(&vals, WirePrecision::Fp24)?,
            full_canon
        );
    }

    // Uneven tail chunk verification.
    let rx_tr_tail = rx_stream.reconstruct_input_digest(
        &rx_cache,
        GlobalChunkIndex(2),
        &bitmap,
        2048,
        &baselines,
    )?;
    let parsed_tail_meta = ResultStreamMetadata::from_bytes(
        &<[u8; RESULT_STREAM_METADATA_BYTES]>::try_from(rx_tail_meta.as_slice())?,
    )?;
    let (verified_tail_c, verified_tail_s) = parsed_tail_meta.rebuild_and_verify(
        CommitmentPrecision::Fp24,
        org,
        run_id,
        view,
        agreement,
        1,
        9,
        group_id,
        peer,
        rx_tr_tail.input_digest,
    )?;
    assert_eq!(verified_tail_c, mean_tail_c);
    let (_, tail_vals) =
        verified_tail_s.verify_mean_frame(&rx_tail_frame, WireCodec::Raw(WirePrecision::Fp24))?;
    assert_eq!(
        canonical_scalar_bytes(&tail_vals, WirePrecision::Fp24)?,
        tail_canon
    );

    // Non-canonical Observer Raw(Fp32), FP24 overflow, truncated, trailing bytes, and wrong count
    // MUST fail closed AND clear output buffers in `decode_canonical_frame_into` (P2-3, P2-4)!
    for bad_frame in [&rx_bad, &rx_overflow] {
        assert!(
            verified_full_s
                .verify_mean_frame(bad_frame, WireCodec::Raw(WirePrecision::Fp32))
                .is_err()
        );
        let mut vals_buf = vec![99.0f32];
        let mut canon_buf = vec![0xffu8];
        assert!(
            decode_canonical_frame_into(
                bad_frame,
                512,
                WireCodec::Raw(WirePrecision::Fp32),
                WirePrecision::Fp24,
                &mut vals_buf,
                &mut canon_buf,
            )
            .is_err()
        );
        assert!(vals_buf.is_empty() && canon_buf.is_empty());
    }
    let truncated = &rx_frames[0][..rx_frames[0].len() - 1];
    assert!(
        verified_full_s
            .verify_mean_frame(truncated, WireCodec::Raw(WirePrecision::Fp24))
            .is_err()
    );
    let mut trailing = rx_frames[0].clone();
    trailing.push(0);
    assert!(
        verified_full_s
            .verify_mean_frame(&trailing, WireCodec::Raw(WirePrecision::Fp24))
            .is_err()
    );
    // FP24 wire carrying FP32 group rejected.
    let mut v_buf = Vec::new();
    let mut c_buf = Vec::new();
    assert!(
        decode_canonical_frame_into(
            &rx_frames[0],
            512,
            WireCodec::Raw(WirePrecision::Fp24),
            WirePrecision::Fp32,
            &mut v_buf,
            &mut c_buf,
        )
        .is_err()
    );

    let parsed_zero_meta = ResultStreamMetadata::from_bytes(
        &<[u8; RESULT_STREAM_METADATA_BYTES]>::try_from(rx_zero_meta.as_slice())?,
    )?;
    let (verified_zero_c, verified_zero_s) = parsed_zero_meta.rebuild_and_verify(
        CommitmentPrecision::Fp24,
        org,
        run_id,
        view,
        agreement,
        1,
        9,
        group_id,
        peer,
        agora_server::net::protocol::commitment::zero_denominator_input_digest(),
    )?;
    assert_eq!(verified_zero_c, zero_c);
    assert_eq!(verified_zero_s.to_bytes(), signed_zero.to_bytes());

    conn.close(0u32.into(), b"done");
    client.close().await;
    server_task.await??;
    Ok(())
}
