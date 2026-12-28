//! Deterministic checks against the production schedule, agreement, Observer admission, and wire predicates.
use agora_server::{
    net::protocol::{
        AveragingMode as Mode,
        all_reduce::{BufferCost, Evidence, ReduceStreamHeader, SenderState},
        matchmaking::{
            AdmissionOutcome, ExchangeFlow, JoinGroupReq, MAX_GROUP_OBSERVERS, Matchmaker,
            MatchmakingReply, RoundLimits, allocate_chunks,
        },
        progress::{Event, LocalProgress, ProgressTable, StageProgress, TTL},
        scheduling::{Remotes, RoundKey, StageSchedule},
    },
    tch::{WireCodec, WirePrecision},
};
use anyhow::Result;
use std::{collections::BTreeSet, time::Duration};

const CODEC: WireCodec = WireCodec::ExpSplitZstd(WirePrecision::Fp24);

fn request(id: u8) -> JoinGroupReq {
    JoinGroupReq {
        run_id: [1; 32],
        stage_id: 0,
        round: 1,
        peer_id: [id; 32],
        bandwidth_mbps: 1.,
        mode: Mode::Normal,
        layout_fingerprint: [42; 32],
        codec: CODEC,
        partition_elems: 9,
        limits: RoundLimits {
            chunk_elems: 4,
            max_members: 256,
            round_ms: 5000,
            sender_ms: 750,
        },
    }
}

#[test]
fn watermarks_and_rollback() -> Result<()> {
    let mut s = StageSchedule::new(LocalProgress::trainer(0.));
    let key = RoundKey {
        run_id: [0; 32],
        stage_id: 0,
        round: 1,
        group_id: [1; 16],
    };
    let now = Duration::ZERO;
    s.record_step(100)?;
    assert_eq!(s.accept(key)?, 100);
    assert_eq!(s.progress().since_sync_tokens, 0);
    s.record_step(20)?;
    assert_eq!(s.progress().since_sync_tokens, 20);
    assert!(
        s.finish_round(RoundKey { round: 2, ..key }, true, now)
            .is_err()
    );
    s.finish_round(key, false, now)?;
    assert_eq!(s.progress().since_sync_tokens, 120);
    assert_eq!(s.progress().closed_round, 1);
    assert!(s.finish_round(key, false, now).is_err());
    let mut remote = Remotes::default();
    remote.ids.insert([2; 32]);
    assert_eq!(s.should_seek_round(now, remote, 10, TTL, false)?, Some(2));
    let key = RoundKey { round: 2, ..key };
    assert_eq!(s.accept(key)?, 120);
    s.record_step(20)?;
    s.finish_round(key, true, now)?;
    assert_eq!(s.progress().since_sync_tokens, 20);
    assert_eq!(s.progress().stage_round, 2);
    let mut remote = Remotes {
        floor: 8,
        ..Default::default()
    };
    remote.ids.insert([2; 32]);
    remote.seeks.insert(([2; 32], 3));
    assert_eq!(s.should_seek_round(now, remote, 10, TTL, false)?, Some(9));

    // Observer schedule invariants: zero tokens always, follows live Normal seek only.
    let mut obs = StageSchedule::new(LocalProgress::observer(100.));
    assert!(obs.record_step(1).is_err());
    let mut r_obs_only = Remotes::default();
    r_obs_only.observers.insert([9; 32]);
    assert_eq!(obs.should_seek_round(now, r_obs_only, 0, TTL, false)?, None);
    let mut r_seeking = Remotes::default();
    r_seeking.ids.insert([2; 32]);
    r_seeking.seeks.insert(([2; 32], 1));
    assert_eq!(
        obs.should_seek_round(now, r_seeking, 0, TTL, false)?,
        Some(1)
    );
    // 1-Normal + Observer can trigger when the Normal has positive credit above threshold.
    let mut solo_trainer = StageSchedule::new(LocalProgress::trainer(10.));
    solo_trainer.record_step(10)?;
    let mut r_with_obs = Remotes::default();
    r_with_obs.observers.insert([9; 32]);
    assert_eq!(
        solo_trainer.should_seek_round(now, r_with_obs, 10, TTL, false)?,
        Some(1)
    );
    Ok(())
}

#[test]
fn membership_effects_and_idle_backoff() -> Result<()> {
    let initial = LocalProgress::trainer(0.);
    let mut s = StageSchedule::new(initial.clone());
    s.record_step(25)?;
    let mut table = ProgressTable::new([0; 32], 1, [1; 32], 0, initial);
    let now = Duration::ZERO;
    let mut p = StageProgress {
        author: [2; 32],
        incarnation: 99,
        sequence: 5,
        address: 1,
        run_id: [1; 32],
        stage_id: 0,
        stage_round: 2,
        closed_round: 3,
        since_sync_tokens: 11,
        bandwidth_mbps: 1.,
        mode: Mode::Normal,
        looking_for_round: Some(4),
        ghost: false,
    };
    assert_eq!(
        table
            .handle(now, Event::Received(p.clone()))
            .accepted_address,
        Some(1)
    );
    p.address = 2;
    assert_eq!(
        table
            .handle(now, Event::Received(p.clone()))
            .accepted_address,
        None
    );
    p.incarnation = 1;
    assert!(!table.handle(now, Event::Received(p.clone())).table_changed);
    let e = table.handle(TTL, Event::Received(p.clone()));
    assert_eq!(e.expired, vec![[2; 32]]);
    assert_eq!(e.accepted_address, Some(2));
    for (ghost, mode, tokens) in [
        (true, Mode::Normal, 11),
        (false, Mode::Client, 11),
        (false, Mode::Observer, 0),
    ] {
        p.sequence += 1;
        p.mode = mode;
        p.ghost = ghost;
        p.since_sync_tokens = tokens;
        table.handle(TTL, Event::Received(p.clone()));
        assert_eq!(table.live_normal_trainers(TTL), 0);
        assert_eq!(table.stage_since_sync_tokens(TTL), 0);
        assert_eq!(table.matchmaker_for(TTL, 4, &[]), None);
    }
    // Observer with non-zero credit or ghost=true is rejected by ProgressTable.
    p.sequence += 1;
    p.mode = Mode::Observer;
    p.ghost = false;
    p.since_sync_tokens = 1;
    assert!(!table.handle(TTL, Event::Received(p.clone())).table_changed);

    for _ in 0..100 {
        s.record_step(1)?;
        assert_eq!(
            s.should_seek_round(TTL, Remotes::default(), 10, TTL, false)?,
            None
        );
    }
    let peers = || {
        let mut r = Remotes::default();
        r.ids.insert([2; 32]);
        r
    };
    assert_eq!(s.should_seek_round(now, peers(), 10, TTL, false)?, Some(1));
    s.note_skipped(now);
    assert_eq!(s.should_seek_round(now, peers(), 10, TTL, false)?, None);
    assert_eq!(s.progress().stage_round, 0);
    assert_eq!(s.progress().since_sync_tokens, 125);
    assert_eq!(
        s.should_seek_round(Duration::from_millis(250), peers(), 10, TTL, false)?,
        Some(1)
    );
    Ok(())
}

#[test]
fn validate_every_binding() -> Result<()> {
    let req = request(1);
    let mut mm = Matchmaker::new(req.clone())?;
    let mut bad = request(2);
    bad.codec = WireCodec::Raw(WirePrecision::Fp24);
    assert!(mm.add_request(bad, [2; 32]).is_err());
    assert!(mm.add_request(request(2), [3; 32]).is_err());

    // Observer cannot lead a Matchmaker.
    let mut obs_leader = request(1);
    obs_leader.mode = Mode::Observer;
    assert!(Matchmaker::new(obs_leader).is_err());

    // Observer rejected on legacy add_request (capable=false), admitted on capable=true up to 4.
    let mut observer = request(3);
    observer.mode = Mode::Observer;
    observer.bandwidth_mbps = 1000.0;
    assert!(
        mm.add_request_with_caps(observer.clone(), [3; 32], false)
            .is_err()
    );

    mm.add_request_with_caps(request(2), [2; 32], true)?;
    assert!(mm.add_request(request(2), [2; 32]).is_err());
    for obs_id in 3..(3 + MAX_GROUP_OBSERVERS as u8) {
        let mut o = request(obs_id);
        o.mode = Mode::Observer;
        o.bandwidth_mbps = 1000.0;
        let adm = mm.add_request_with_caps(o, [obs_id; 32], true)?;
        assert_eq!(adm, AdmissionOutcome::Admitted);
    }
    // 5th Observer overflows cleanly without rejecting or displacing ordinary peers.
    let mut obs5 = request(20);
    obs5.mode = Mode::Observer;
    let adm5 = mm.add_request_with_caps(obs5, [20; 32], true)?;
    assert_eq!(adm5, AdmissionOutcome::ObserverCapacityFull);

    let live_observers: BTreeSet<[u8; 32]> = (3..(3 + MAX_GROUP_OBSERVERS as u8))
        .map(|id| [id; 32])
        .collect();
    let sealed = mm.seal_with_live([4; 16], &live_observers)?;
    let MatchmakingReply::Formed2C(g) = sealed.reply else {
        panic!("expected Formed2C for capable peers + observers")
    };
    assert!(g.has_observers());
    assert_eq!(g.ordinary_peer_count(), 2);
    // Observers never receive reducer chunk assignments regardless of high bandwidth.
    assert!(g.chunk_ranges.iter().all(|c| {
        g.ordered_peers
            .iter()
            .find(|(p, _)| *p == c.reducer)
            .is_some_and(|(_, m)| *m == Mode::Normal)
    }));

    // Validate under Paced flow succeeds; Legacy flow rejects Observers!
    g.validate_for_flow(&req, [1; 32], [1; 32], req.limits, ExchangeFlow::Paced)?;
    assert!(
        g.validate_for_flow(&req, [1; 32], [1; 32], req.limits, ExchangeFlow::Legacy)
            .is_err()
    );

    // Build a legacy-only 2-Normal group and challenge every single binding field.
    let mut mm_leg = Matchmaker::new(req.clone())?;
    mm_leg.add_request_with_caps(request(2), [2; 32], false)?;
    let MatchmakingReply::Formed(g_leg) = mm_leg.seal([4; 16])? else {
        panic!("expected Formed for legacy peer")
    };
    let validate = |g: &agora_server::net::protocol::matchmaking::GroupInfo| {
        g.validate_for(&req, [1; 32], [1; 32], req.limits)
    };
    validate(&g_leg)?;
    assert_eq!(g_leg.elem_range(2), 8..9);
    for i in 0..14 {
        let mut b = g_leg.clone();
        match i {
            0 => b.run_id = [0; 32],
            1 => b.stage_id = 1,
            2 => b.round = 0,
            3 => b.leader = [2; 32],
            4 => b.layout_fingerprint = [1; 32],
            5 => b.codec = WireCodec::Raw(WirePrecision::Fp24),
            6 => b.partition_elems = 8,
            7 => b.limits.sender_ms = 0,
            8 => b.limits.chunk_elems = 0,
            9 => b.ordered_peers.reverse(),
            10 => b.ordered_peers[0].1 = Mode::Observer,
            11 => b.chunk_ranges[1].reducer = [1; 32],
            12 => b.chunk_ranges[1].chunk_start = 0,
            _ => b.chunk_ranges[1].chunk_end = u32::MAX,
        }
        assert!(validate(&b).is_err(), "failed to reject mutation {i}");
    }

    // Legacy ordinary header vs Paced follow header validation.
    let mut header = ReduceStreamHeader {
        key: g_leg.key(),
        digest: g_leg.digest()?,
        sender: [2; 32],
        reducer: [1; 32],
        weight: 1,
    };
    header.validate(&g_leg, [2; 32], [1; 32])?;
    header.digest[0] ^= 1;
    assert!(header.validate(&g_leg, [2; 32], [1; 32]).is_err());

    // Observer cannot open an ordinary reduce stream, and follow requires Paced digest + weight 0.
    let reducer_id = g.chunk_ranges[0].reducer;
    let obs_reduce = ReduceStreamHeader {
        key: g.key(),
        digest: g.digest_for(ExchangeFlow::Paced)?,
        sender: [3; 32],
        reducer: reducer_id,
        weight: 0,
    };
    assert!(
        obs_reduce
            .validate_for(&g, ExchangeFlow::Paced, [3; 32], reducer_id)
            .is_err()
    );
    obs_reduce.validate_follow(&g, [3; 32], reducer_id)?;
    let mut bad_follow_weight = obs_reduce.clone();
    bad_follow_weight.weight = 1;
    assert!(
        bad_follow_weight
            .validate_follow(&g, [3; 32], reducer_id)
            .is_err()
    );

    assert!(BufferCost::new(16 * 1024 * 1024, CODEC).is_err());

    // Evidence must reject forged positive bits for Observers.
    let mut ev = Evidence::default();
    ev.add(0, 2)?;
    ev.add(1, 3)?;
    ev.validate_with_roster(&g.ordered_peers, 1, 3)?;
    // Index 2 is Observer [3; 32]: setting its positive bit must fail validation!
    let mut forged = ev;
    forged.add(2, 1)?;
    assert!(forged.validate_with_roster(&g.ordered_peers, 1, 3).is_err());

    ev.positive[31] = 1;
    assert!(ev.validate(2, 1, 3).is_err());
    Ok(())
}

#[test]
fn integer_allocation_rotates() -> Result<()> {
    for n in [64, 256] {
        let mut counts = vec![0; n];
        let peers = (0..n).map(|i| ([i as u8; 32], 0.)).collect::<Vec<_>>();
        for r in 1..=n {
            for a in allocate_chunks(&peers, 27, r as u64)? {
                counts[a.reducer[0] as usize] += a.chunk_end - a.chunk_start;
            }
        }
        assert!(counts.iter().all(|&c| c == 27));
    }
    let shares = allocate_chunks(&[([1; 32], 0.), ([2; 32], 1.), ([3; 32], 2.)], 9, 1)?;
    assert_eq!(shares.len(), 2);
    assert_eq!(shares[0].chunk_end, 3);
    Ok(())
}

#[test]
fn sender_deadlines_follow_replies() -> Result<()> {
    let mut state = SenderState::AwaitOpen(Duration::from_millis(750));
    let mut silent = state;
    assert!(silent.poll_timeouts(Duration::from_millis(750)));
    assert!(!silent.fail_sender());
    state.on_open(7)?;
    state.begin_read(7)?;
    state.validating(7)?;
    assert!(!state.poll_timeouts(TTL));
    state.accept_chunk(7)?;
    assert!(state.begin_read(7).is_err());
    assert!(!state.poll_timeouts(TTL));
    state = SenderState::Replying(7, TTL);
    state.on_write_done(7, 10, TTL + TTL)?;
    assert!(!state.poll_timeouts(TTL));
    assert!(state.begin_read(7).is_err());
    state.begin_read(8)?;
    assert!(state.poll_timeouts(TTL + TTL));

    // Paced grant flow: AwaitOpen -> AwaitGrant (does not time out sender) -> Reading on grant.
    let mut paced = SenderState::AwaitOpen(Duration::from_millis(750));
    paced.on_open_paced(0)?;
    assert!(!paced.poll_timeouts(Duration::from_secs(60)));
    paced.on_grant_sent(0, Duration::from_secs(2))?;
    assert!(!paced.poll_timeouts(Duration::from_secs(1)));
    assert!(paced.poll_timeouts(Duration::from_secs(2)));
    Ok(())
}
