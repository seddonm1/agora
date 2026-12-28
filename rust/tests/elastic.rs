//! Production Iroh endpoints, signed discovery, cancellation and real QUIC transfers.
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
    sender_ms: 750,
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
        sender_ms: 750,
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
        sender_ms: 750,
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
