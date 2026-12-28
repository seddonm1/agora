//! Translate between signed Iroh gossip announcements and [`ProgressTable`] events.
//!
//! Uses `agora4` shared-secret invites (no fixed cluster size required).
//! Announcements carry compact [`StageProgress`] payloads well below
//! `iroh-gossip`'s 4,096-byte message limit and dynamically refresh Iroh's
//! [`MemoryLookup`](iroh::address_lookup::memory::MemoryLookup) and topic neighbor mesh as new peers appear.

use std::{
    collections::{BTreeMap, BTreeSet},
    str,
    sync::Weak,
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use futures_util::StreamExt;
use iroh::{EndpointAddr, SecretKey, Signature};
use iroh_gossip::{Event as GossipEvent, GossipTopic, TopicId};
use iroh_tickets::endpoint::EndpointTicket;
use serde::{Deserialize, Serialize};
use tokio::{
    sync::watch,
    time::{self, Instant},
};

use crate::net::protocol::{
    AveragingMode, RunId,
    progress::{Broadcast, Event, LocalProgress, ProgressTable, StageProgress},
    sentinel::Accusation,
};

const PREFIX: &str = "agora4";

/// Reusable private group secret and bootstrap addresses.
#[derive(Clone, Serialize, Deserialize)]
pub struct Invite {
    /// Bootstrap gossip contacts (empty only for the creator).
    pub seeds: Vec<EndpointAddr>,
    /// Shared 32-byte group secret.
    pub key: [u8; 32],
}

impl Invite {
    /// Generates a fresh private group secret.
    pub fn create() -> Self {
        Self {
            seeds: Vec::new(),
            key: SecretKey::generate().to_bytes(),
        }
    }

    /// Parses a versioned `agora4` invite ticket.
    ///
    /// # Errors
    ///
    /// Returns an error for an oversized, malformed, or wrong-version ticket.
    pub fn parse(text: &str) -> Result<Self> {
        ensure!(text.len() <= 16_384, "oversized invite");
        let mut fields = text.trim().split('.');
        ensure!(fields.next() == Some(PREFIX), "expected an agora4 invite");
        let key = blake3::Hash::from_hex(fields.next().context("missing group key")?)
            .map_err(|_| anyhow::anyhow!("invalid group key"))?;
        let seeds = fields
            .take(5)
            .map(|s| {
                Ok(s.parse::<EndpointTicket>()
                    .map_err(|_| anyhow::anyhow!("invalid bootstrap address"))?
                    .into())
            })
            .collect::<Result<Vec<_>>>()?;
        let invite = Self {
            seeds,
            key: *key.as_bytes(),
        };
        invite.validate_scope(true)?;
        Ok(invite)
    }

    /// Checks seed count and prevents loopback-only processes from using remote addresses.
    pub fn validate_scope(&self, internet: bool) -> Result<()> {
        ensure!(
            (1..=4).contains(&self.seeds.len()),
            "expected 1 to 4 bootstrap addresses"
        );
        for seed in &self.seeds {
            let relay = seed.relay_urls().next().is_some();
            ensure!(
                relay || seed.ip_addrs().next().is_some(),
                "empty bootstrap address"
            );
            ensure!(
                seed.ip_addrs()
                    .all(|a| a.port() != 0 && !a.ip().is_unspecified()),
                "invalid bootstrap address"
            );
            ensure!(
                internet || (!relay && seed.ip_addrs().all(|a| a.ip().is_loopback())),
                "remote invite requires --internet"
            );
        }
        Ok(())
    }

    /// Encodes the local endpoint and up to three live peers as bootstrap contacts.
    pub fn ticket(
        &self,
        me: EndpointAddr,
        table: &ProgressTable<EndpointAddr>,
        now: Duration,
    ) -> String {
        let mut out = format!(
            "{PREFIX}.{}.{}",
            blake3::Hash::from_bytes(self.key),
            EndpointTicket::new(me)
        );
        for peer in table.live_peers(now).take(3) {
            out.push('.');
            out.push_str(&EndpointTicket::new(peer.address.clone()).to_string());
        }
        out
    }

    /// Derives the deterministic gossip topic for pipeline stage `stage_id`.
    pub fn stage_topic(&self, stage_id: u16) -> TopicId {
        let context = format!("agora-v4 stage {stage_id}");
        TopicId::from_bytes(blake3::derive_key(&context, &self.key))
    }

    /// Derives the deterministic cluster-wide organization topic (ban votes, directory).
    pub fn org_topic(&self) -> TopicId {
        TopicId::from_bytes(blake3::derive_key("agora-v4 org", &self.key))
    }
}

#[derive(Serialize, Deserialize)]
enum TopicKind {
    Stage,
    Org,
}

#[derive(Serialize, Deserialize)]
struct WireOrg {
    version: u8,
    topic: TopicKind,
    accusation: Accusation,
}

pub(super) fn encode_accusation(
    secret: &SecretKey,
    key: &[u8; 32],
    accusation: &Accusation,
) -> Result<Vec<u8>> {
    let body = WireOrg {
        version: 2,
        topic: TopicKind::Org,
        accusation: accusation.clone(),
    };
    let mut bytes = postcard::to_allocvec(&body)?;
    let proof = blake3::keyed_hash(key, &bytes);
    bytes.extend_from_slice(&secret.sign(proof.as_bytes()).to_bytes());
    ensure!(bytes.len() <= 4096, "oversize org announcement");
    Ok(bytes)
}

pub(super) fn decode_accusation(bytes: &[u8], key: &[u8; 32]) -> Option<Accusation> {
    if !(68..=4096).contains(&bytes.len()) {
        return None;
    }
    let (msg, sig) = bytes.split_at(bytes.len() - 64);
    let (body, rest) = postcard::take_from_bytes::<WireOrg>(msg).ok()?;
    if body.version != 2 || !matches!(body.topic, TopicKind::Org) || !rest.is_empty() {
        return None;
    }
    if !body.accusation.is_valid() {
        return None;
    }
    let author = iroh::EndpointId::from_bytes(&body.accusation.accuser).ok()?;
    let proof = blake3::keyed_hash(key, msg);
    author
        .verify(
            proof.as_bytes(),
            &Signature::from_bytes(sig.try_into().ok()?),
        )
        .ok()?;
    Some(body.accusation)
}

/// Drives the organization gossip topic for eventually consistent ban voting.
///
/// Reads from the authoritative bounded envelope store on [`TransportInner`](super::TransportInner)
/// so signed accusations survive gossip subscription restarts and replay cleanly
/// to new neighbors (`NeighborUp`) and periodic anti-entropy ticks.
pub(super) async fn run_org(
    weak: Weak<super::TransportInner>,
    topic: GossipTopic,
    wake_rx: &mut watch::Receiver<u64>,
) -> Result<()> {
    let (tx, mut rx) = topic.split();
    let mut confirmed = BTreeSet::new();
    let mut pending: BTreeMap<iroh::EndpointId, Instant> = BTreeMap::new();
    let mut retry = Duration::from_millis(250);
    let mut reconcile = Instant::now();
    let mut replay_at = Instant::now() + Duration::from_secs(5);

    // Never retain the endpoint across an actor send or a backpressured join.
    let mut queued = BTreeSet::new();
    let mut replay = |full: bool| {
        if full {
            queued.clear();
        }
        weak.upgrade()
            .map(|inner| inner.org_envelopes(&mut queued))
            .unwrap_or_default()
    };
    loop {
        let wake = reconcile.min(replay_at);
        tokio::select! {
            biased;
            Ok(()) = wake_rx.changed() => {
                wake_rx.borrow_and_update();
                for bytes in replay(false) {
                    tx.broadcast(bytes.into()).await?;
                }
            }
            _ = time::sleep_until(wake) => {
                if replay_at <= Instant::now() {
                    for bytes in replay(true) {
                        tx.broadcast(bytes.into()).await?;
                    }
                    replay_at = Instant::now() + Duration::from_secs(10);
                }
            }
            event = rx.next() => match event.context("org gossip closed")?? {
                GossipEvent::NeighborUp(id) => {
                    confirmed.insert(id);
                    pending.remove(&id);
                    reconcile = Instant::now();
                    for bytes in replay(true) {
                        tx.broadcast(bytes.into()).await?;
                    }
                }
                GossipEvent::NeighborDown(id) => {
                    confirmed.remove(&id);
                    pending.remove(&id);
                    reconcile = Instant::now();
                }
                GossipEvent::Lagged => {
                    confirmed.clear();
                    pending.clear();
                    reconcile = Instant::now();
                }
                GossipEvent::Received(msg) => {
                    let Some(inner) = weak.upgrade() else { return Ok(()); };
                    let Some(acc) = decode_accusation(&msg.content, &inner.invite.key) else {
                        continue;
                    };
                    inner.observe_envelope(&acc, msg.content.to_vec());
                }
                _ => {}
            }
        }
        let Some(inner) = weak.upgrade() else {
            return Ok(());
        };
        if reconcile <= Instant::now() {
            let now = Instant::now();
            let mut wanted = inner.org_candidates();
            wanted.retain(|id| !inner.is_banned(id.as_bytes()));
            drop(inner);
            confirmed.retain(|id| wanted.contains(id));
            pending.retain(|id, _| wanted.contains(id) && !confirmed.contains(id));
            let to_join: Vec<_> = wanted
                .iter()
                .copied()
                .filter(|id| {
                    !confirmed.contains(id) && pending.get(id).is_none_or(|&next| next <= now)
                })
                .collect();
            if !to_join.is_empty() {
                if tx.join_peers(to_join.clone()).await.is_err() {
                    reconcile = now + retry;
                    retry = (retry * 2).min(Duration::from_secs(5));
                } else {
                    for id in to_join {
                        pending.insert(id, now + Duration::from_secs(3));
                    }
                    reconcile = now + Duration::from_millis(500);
                    retry = Duration::from_millis(250);
                }
            } else {
                let interval = if confirmed.is_empty() {
                    Duration::from_millis(250)
                } else {
                    Duration::from_secs(2)
                };
                reconcile = now + interval;
                retry = Duration::from_millis(250);
            }
        }
    }
}
/// Wire body serialized with postcard inside a signed gossip announcement.
#[derive(Serialize, Deserialize)]
struct WireProgress {
    version: u8,
    topic: TopicKind,
    closed_round: u64,
    run_id: RunId,
    stage_id: u16,
    incarnation: u64,
    sequence: u64,
    stage_round: u64,
    since_sync_tokens: u64,
    bandwidth_mbps: f32,
    mode: AveragingMode,
    looking_for_round: Option<u64>,
    ghost: bool,
}

fn encode(
    secret: &SecretKey,
    address: EndpointAddr,
    key: &[u8; 32],
    run_id: RunId,
    stage_id: u16,
    update: Broadcast,
) -> Vec<u8> {
    let body = WireProgress {
        version: 2,
        topic: TopicKind::Stage,
        closed_round: update.progress.closed_round,
        run_id,
        stage_id,
        incarnation: update.incarnation,
        sequence: update.sequence,
        stage_round: update.progress.stage_round,
        since_sync_tokens: update.progress.since_sync_tokens,
        bandwidth_mbps: update.progress.bandwidth_mbps,
        mode: update.progress.mode,
        looking_for_round: update.progress.looking_for_round,
        ghost: update.progress.ghost,
    };
    let mut bytes = postcard::to_allocvec(&body).expect("bounded wire progress");
    bytes.extend_from_slice(EndpointTicket::new(address).to_string().as_bytes());
    let proof = blake3::keyed_hash(key, &bytes);
    bytes.extend_from_slice(&secret.sign(proof.as_bytes()).to_bytes());
    bytes
}

fn decode(bytes: &[u8], key: &[u8; 32], internet: bool) -> Option<StageProgress<EndpointAddr>> {
    if !(80..=4096).contains(&bytes.len()) {
        return None;
    }
    let (msg, sig) = bytes.split_at(bytes.len() - 64);
    let (body, ticket) = postcard::take_from_bytes::<WireProgress>(msg).ok()?;
    if body.version != 2 || !matches!(body.topic, TopicKind::Stage) {
        return None;
    }
    let ticket = str::from_utf8(ticket)
        .ok()?
        .parse::<EndpointTicket>()
        .ok()?;
    let addr: EndpointAddr = ticket.into();
    if !internet
        && (addr.ip_addrs().next().is_none()
            || addr.relay_urls().next().is_some()
            || !addr.ip_addrs().all(|a| a.ip().is_loopback()))
    {
        return None;
    }
    let proof = blake3::keyed_hash(key, msg);
    addr.id
        .verify(
            proof.as_bytes(),
            &Signature::from_bytes(sig.try_into().ok()?),
        )
        .ok()?;
    Some(StageProgress {
        author: *addr.id.as_bytes(),
        incarnation: body.incarnation,
        sequence: body.sequence,
        address: addr,
        run_id: body.run_id,
        stage_id: body.stage_id,
        stage_round: body.stage_round,
        closed_round: body.closed_round,
        since_sync_tokens: body.since_sync_tokens,
        bandwidth_mbps: body.bandwidth_mbps,
        mode: body.mode,
        looking_for_round: body.looking_for_round,
        ghost: body.ghost,
    })
}

/// Drives periodic heartbeats, expiry wakeups, `MemoryLookup` updates, and
/// `join_peers` gossip mesh reconciliation for one stage topic.
pub(super) async fn announce(
    inner: &super::TransportInner,
    topic: GossipTopic,
    stage: super::StageKey,
    generation: u64,
    local_rx: &mut watch::Receiver<LocalProgress>,
    table_tx: &watch::Sender<ProgressTable<EndpointAddr>>,
    rev_tx: &watch::Sender<u64>,
) -> Result<()> {
    let (tx, mut rx) = topic.split();
    let mut confirmed = BTreeSet::new();
    let mut pending: BTreeMap<iroh::EndpointId, Instant> = BTreeMap::new();
    let origin = inner.origin;
    let mut retry = Duration::from_millis(250);
    let mut reconcile = Instant::now();
    // A seek can be shorter than the ordinary heartbeat. Re-announce it
    // while active so a lost gossip message cannot strand a leader.
    let mut repeat_seek = None;
    let mut bans_rx = inner.bans_tx.subscribe();
    loop {
        let wake = {
            let table = table_tx.borrow();
            let next = table
                .next_expiry(origin.elapsed())
                .unwrap_or(Duration::MAX)
                .min(table.next_heartbeat());
            (origin + next).min(reconcile)
        };
        let event = tokio::select! {
            biased;
            Ok(()) = bans_rx.changed() => {
                let banned = bans_rx.borrow_and_update().clone();
                let mut removed = false;
                table_tx.send_if_modified(|t| {
                    for id in &banned {
                        if t.remove_peer(id) {
                            removed = true;
                        }
                    }
                    removed
                });
                for id in &banned {
                    if let Ok(eid) = iroh::EndpointId::from_bytes(id) {
                        confirmed.remove(&eid);
                        pending.remove(&eid);
                    }
                }
                if removed {
                    rev_tx.send_modify(|v| *v = v.wrapping_add(1));
                }
                continue;
            }
            changed = local_rx.changed() => { changed?; Event::Update(local_rx.borrow_and_update().clone()) }
            _ = time::sleep_until(wake) => Event::Timer,
            _ = time::sleep_until(repeat_seek.unwrap_or(wake)), if repeat_seek.is_some() => Event::Refresh,
            event = rx.next() => match event.context("gossip closed")?? {
                GossipEvent::NeighborUp(id) => {
                    confirmed.insert(id);
                    pending.remove(&id);
                    reconcile = Instant::now();
                    Event::Refresh
                }
                GossipEvent::NeighborDown(id) => {
                    confirmed.remove(&id);
                    pending.remove(&id);
                    reconcile = Instant::now();
                    Event::Refresh
                }
                GossipEvent::Lagged => {
                    confirmed.clear();
                    pending.clear();
                    reconcile = Instant::now();
                    Event::Refresh
                }
                GossipEvent::Received(msg) => {
                    let Some(p) = decode(&msg.content, &inner.invite.key, inner.internet) else { continue; };
                    if inner.is_banned(&p.author) {
                        continue;
                    }
                    Event::Received(p)
                }
                _ => continue,
            }
        };
        let now = origin.elapsed();
        let mut effects = None;
        table_tx.send_if_modified(|t| {
            let e = t.handle(now, event);
            let changed = e.table_changed;
            effects = Some(e);
            changed
        });
        let effects = effects.unwrap();
        if effects.table_changed {
            rev_tx.send_modify(|v| *v = v.wrapping_add(1));
        }
        {
            let active = inner.active_generations.lock().unwrap();
            if active.get(&stage).map(|s| s.generation) != Some(generation) {
                return Ok(());
            }
            for id in effects.expired {
                let id = iroh::EndpointId::from_bytes(&id)?;
                confirmed.remove(&id);
                pending.remove(&id);
                inner.address(stage, id, None);
            }
            if let Some(addr) = effects.accepted_address {
                if !confirmed.contains(&addr.id) {
                    reconcile = Instant::now();
                }
                inner.address(stage, addr.id, Some(addr));
            }
            if let Some(update) = &effects.broadcast {
                inner.history.lock().unwrap().entry(stage).or_default().0 = update.sequence;
            }
        }
        if let Some(update) = effects.broadcast {
            let interval = if table_tx.borrow().live_normal_trainers(now) > 8 {
                Duration::from_secs(1)
            } else {
                Duration::from_millis(200)
            };
            repeat_seek = update
                .progress
                .looking_for_round
                .map(|_| Instant::now() + interval);
            let ep = inner.router.endpoint();
            let bytes = encode(
                ep.secret_key(),
                ep.addr(),
                &inner.invite.key,
                stage.0,
                stage.1,
                update,
            );
            ensure!(bytes.len() <= 4096, "oversize announcement");
            tx.broadcast(bytes.into()).await?;
        }
        if reconcile <= Instant::now() {
            let now_inst = Instant::now();
            let mut wanted: BTreeSet<_> = inner.seeds.lock().unwrap().keys().copied().collect();
            wanted.extend(table_tx.borrow().live_peers(now).map(|p| p.address.id));
            wanted.retain(|id| !inner.is_banned(id.as_bytes()));
            confirmed.retain(|id| wanted.contains(id));
            pending.retain(|id, _| wanted.contains(id) && !confirmed.contains(id));
            let to_join: Vec<_> = wanted
                .iter()
                .copied()
                .filter(|id| {
                    !confirmed.contains(id) && pending.get(id).is_none_or(|&next| next <= now_inst)
                })
                .collect();
            if !to_join.is_empty() {
                if tx.join_peers(to_join.clone()).await.is_err() {
                    reconcile = now_inst + retry;
                    retry = (retry * 2).min(Duration::from_secs(5));
                } else {
                    for id in to_join {
                        pending.insert(id, now_inst + Duration::from_secs(3));
                    }
                    reconcile = now_inst + Duration::from_millis(500);
                    retry = Duration::from_millis(250);
                }
            } else {
                reconcile = now_inst + Duration::from_secs(5);
                retry = Duration::from_millis(250);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scenario: Encode a signed `StageProgress` announcement and decode with
    /// the original key, a wrong key, and a bit flip.
    ///
    /// Guarantees: Valid announcements preserve all progress fields; wrong keys
    /// and tampered messages are rejected.
    #[test]
    fn origin_and_group_key_bind_stage_progress() {
        let secret = SecretKey::generate();
        let addr = EndpointAddr::new(secret.public());
        let mut bytes = encode(
            &secret,
            addr.clone(),
            &[7; 32],
            [5; 32],
            0,
            Broadcast {
                incarnation: 99,
                sequence: 12,
                progress: LocalProgress {
                    stage_round: 3,
                    closed_round: 3,
                    since_sync_tokens: 1024,
                    bandwidth_mbps: 250.0,
                    mode: AveragingMode::Normal,
                    looking_for_round: Some(4),
                    ghost: false,
                },
            },
        );
        let parsed = decode(&bytes, &[7; 32], true).unwrap();
        assert_eq!(parsed.author, *addr.id.as_bytes());
        assert_eq!(parsed.incarnation, 99);
        assert_eq!(parsed.sequence, 12);
        assert_eq!(parsed.stage_round, 3);
        assert_eq!(parsed.since_sync_tokens, 1024);
        assert_eq!(parsed.looking_for_round, Some(4));
        assert!(decode(&bytes, &[6; 32], true).is_none());
        bytes[10] ^= 1;
        assert!(decode(&bytes, &[7; 32], true).is_none());
    }

    #[test]
    fn org_accusation_signature_and_tamper_rejection() -> Result<()> {
        let secret = SecretKey::generate();
        let acc = Accusation {
            accuser: *secret.public().as_bytes(),
            target: [9; 32],
            run_id: [5; 32],
            stage_id: 0,
            round: 2,
            group_id: [3; 16],
            chunk: 1,
            kind: crate::net::protocol::sentinel::FaultKind::MeanAnomaly,
            score: 42.5,
            threshold: 1.0,
        };
        let mut bytes = encode_accusation(&secret, &[7; 32], &acc)?;
        assert_eq!(decode_accusation(&bytes, &[7; 32]), Some(acc));
        assert!(decode_accusation(&bytes, &[6; 32]).is_none());
        bytes[4] ^= 1;
        assert!(decode_accusation(&bytes, &[7; 32]).is_none());
        Ok(())
    }
}
