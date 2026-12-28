//! Deterministic checks against the production schedule, agreement and wire predicates.
use agora_server::{
    net::protocol::{
        AveragingMode as Mode,
        all_reduce::{BufferCost, Evidence, ReduceStreamHeader, SenderState},
        matchmaking::{JoinGroupReq, Matchmaker, MatchmakingReply, RoundLimits, allocate_chunks},
        progress::{Event, LocalProgress, ProgressTable, StageProgress, TTL},
        scheduling::{Remotes, RoundKey, StageSchedule},
    },
    tch::{WireCodec, WirePrecision},
};
use anyhow::Result;
use std::time::Duration;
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
    for (ghost, mode) in [
        (true, Mode::Normal),
        (false, Mode::Client),
        (false, Mode::Observer),
    ] {
        p.sequence += 1;
        p.mode = mode;
        p.ghost = ghost;
        table.handle(TTL, Event::Received(p.clone()));
        assert_eq!(table.live_normal_trainers(TTL), 0);
        assert_eq!(table.stage_since_sync_tokens(TTL), 0);
        assert_eq!(table.matchmaker_for(TTL, 4, &[]), None);
    }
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
    let mut observer = request(3);
    observer.mode = Mode::Observer;
    assert!(mm.add_request(observer, [3; 32]).is_err());
    mm.add_request(request(2), [2; 32])?;
    assert!(mm.add_request(request(2), [2; 32]).is_err());
    let MatchmakingReply::Formed(g) = mm.seal([4; 16])? else {
        panic!()
    };
    let validate = |g: &agora_server::net::protocol::matchmaking::GroupInfo| {
        g.validate_for(&req, [1; 32], [1; 32], req.limits)
    };
    validate(&g)?;
    assert_eq!(g.elem_range(2), 8..9);
    for i in 0..14 {
        let mut b = g.clone();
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
        assert!(validate(&b).is_err());
    }
    let mut header = ReduceStreamHeader {
        key: g.key(),
        digest: g.digest()?,
        sender: [2; 32],
        reducer: [1; 32],
        weight: 1,
    };
    header.validate(&g, [2; 32], [1; 32])?;
    header.digest[0] ^= 1;
    assert!(header.validate(&g, [2; 32], [1; 32]).is_err());
    assert!(BufferCost::new(16 * 1024 * 1024, CODEC).is_err());
    let mut ev = Evidence::default();
    ev.add(0, 2)?;
    ev.add(1, 3)?;
    ev.validate(2, 1, 3)?;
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
    Ok(())
}
