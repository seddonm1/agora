//! Pure Sans-I/O `pipeline/<peer>` directory CRDT and deterministic route selection.
//!
//! Each upgraded node in an `S >= 2` run publishes one latest-value record under
//! `pipeline/<64-hex-peer-id>` on the invite-derived `iroh-docs` organization
//! namespace. Merging facts by maximum authenticated [`DocOrder`] and projecting
//! to the lowest [`MAX_PIPELINE_DIRECTORY_ENTRIES`] peer IDs is strictly
//! commutative, associative, and idempotent.
//!
//! Two distinct consumers read this directory without mixing authority:
//! 1. **Same-stage gossip discovery** filters fresh contacts covering stage `k`.
//! 2. **Next-stage pipeline routing** ranks fresh eligible peers covering stage `j`
//!    (preferring `Partial(j)` over `Full` fallback) with bounded per-edge cooldowns.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Deserializer, Serialize, de};

use super::matchmaking::RoundLimits;
use super::observer::{
    DIRECTORY_FRESHNESS_US, DIRECTORY_FUTURE_SKEW_US, DocOrder, MAX_DIRECTORY_ENTRIES,
    MAX_OBSERVER_TICKET_BYTES,
};
use super::{PeerId, RunId};
use crate::models::spec::{Digest, StageId};

/// Exact byte length of `pipeline/<64-lowercase-hex-peer-id>` keys.
pub const PIPELINE_KEY_LEN: usize = 9 + 64;
/// Maximum canonical postcard size of a `pipeline/<peer>` entry (4 KiB).
pub const MAX_PIPELINE_ENTRY_BYTES: usize = 4_096;
/// Maximum retained peer entries in [`PipelineDirectory`] (matches Observer directory bound).
pub const MAX_PIPELINE_DIRECTORY_ENTRIES: usize = MAX_DIRECTORY_ENTRIES;
/// Maximum legal negotiated window size (`1..=8`).
pub const MAX_PIPELINE_WINDOW: u16 = 8;
/// Minimum legal activation byte ceiling (64 KiB).
pub const MIN_ACTIVATION_BYTES: u64 = 65_536;
/// Maximum legal activation byte ceiling (8 GiB).
pub const MAX_ACTIVATION_BYTES: u64 = 8_589_934_592;
/// Maximum number of retained per-edge cooldown records.
pub const MAX_COOLDOWN_ENTRIES: usize = 512;
/// Local route quarantine duration after direct SENTINEL rejection.
pub const SENTINEL_QUARANTINE: Duration = Duration::from_secs(5);
/// Maximum route cooldown duration.
pub const MAX_ROUTE_COOLDOWN: Duration = Duration::from_secs(5);

/// Advertised role of a peer in `pipeline/<peer>`.
///
/// Enum ordinals are normative for canonical postcard encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ContactRole {
    /// Partial Trainer hosting exactly one stage `k`.
    Partial(StageId),
    /// Full Trainer hosting all stages `0..S` (optionally serving fallback RPCs).
    Full,
    /// CPU-only Full Observer tracking all stages `0..S` (never serves pipeline RPCs).
    Observer,
}

impl ContactRole {
    /// Returns `true` if this role participates in stage `stage_id`'s gossip mesh.
    pub const fn covers_stage(self, stage_id: StageId, stage_count: u16) -> bool {
        if stage_id >= stage_count {
            return false;
        }
        match self {
            Self::Partial(k) => k == stage_id,
            Self::Full | Self::Observer => true,
        }
    }
}

/// Authenticated payload stored at `pipeline/<64-hex-peer-id>`.
///
/// Field order is normative for canonical postcard encoding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineRecordV1 {
    /// Wire schema version (must equal `1`).
    pub version: u8,
    /// Publisher's authenticated peer ID (must equal key suffix and doc author).
    pub peer: PeerId,
    /// Transport process incarnation.
    pub incarnation: u64,
    /// Positive monotonically increasing local service registration epoch.
    pub epoch: u64,
    /// Positive monotonically increasing publication sequence within `(incarnation, epoch)`.
    pub sequence: u64,
    /// Compatible run digest.
    pub run_id: RunId,
    /// Canonical [`Pipeline::digest()`](crate::models::pipeline::Pipeline::digest).
    pub pipeline_digest: Digest,
    /// Total pipeline stage count `S` (must be `>= 2`).
    pub stage_count: u16,
    /// Run round limits (must match local run limits).
    pub limits: RoundLimits,
    /// Declared node role.
    pub role: ContactRole,
    /// `true` while live and reachable; `false` for explicit offline tombstone.
    pub online: bool,
    /// `true` only on an online `Full` trainer explicitly opted into fallback RPCs.
    pub fallback: bool,
    /// Maximum advertised microbatch window (`1..=8` when serving/driver, `0` otherwise).
    pub max_window: u16,
    /// Maximum advertised activation byte ceiling (`MIN..=MAX` when serving/driver, `0` otherwise).
    pub max_activation_bytes: u64,
    /// Canonical ASCII `EndpointTicket` bytes (`1..=2048` when `online`, empty when offline).
    #[serde(deserialize_with = "deserialize_bounded_address")]
    pub address: Vec<u8>,
}

fn deserialize_bounded_address<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
    struct Visitor;
    impl<'de> de::Visitor<'de> for Visitor {
        type Value = Vec<u8>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded endpoint ticket bytes")
        }
        fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
            if v.len() > MAX_OBSERVER_TICKET_BYTES {
                return Err(E::custom("oversize pipeline address"));
            }
            Ok(v.to_vec())
        }
        fn visit_seq<A: de::SeqAccess<'de>>(self, mut a: A) -> Result<Self::Value, A::Error> {
            let cap = a.size_hint().unwrap_or(0).min(MAX_OBSERVER_TICKET_BYTES);
            let mut out = Vec::with_capacity(cap);
            while let Some(b) = a.next_element::<u8>()? {
                if out.len() >= MAX_OBSERVER_TICKET_BYTES {
                    return Err(de::Error::custom("oversize pipeline address"));
                }
                out.push(b);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Visitor)
}

impl PipelineRecordV1 {
    /// Validates all structural, role, and capacity invariants of this record.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.version == 1,
            "unsupported pipeline record version {}",
            self.version
        );
        ensure!(self.epoch > 0, "pipeline record epoch must be positive");
        ensure!(
            self.sequence > 0,
            "pipeline record sequence must be positive"
        );
        ensure!(
            self.stage_count >= 2,
            "pipeline record requires stage_count >= 2"
        );
        self.limits.validate()?;
        if let ContactRole::Partial(k) = self.role {
            ensure!(
                k < self.stage_count,
                "partial stage {k} out of range for {}",
                self.stage_count
            );
        }
        if self.online {
            ensure!(
                !self.address.is_empty() && self.address.len() <= MAX_OBSERVER_TICKET_BYTES,
                "online pipeline record address must be 1..={MAX_OBSERVER_TICKET_BYTES} bytes"
            );
            ensure!(
                self.address
                    .iter()
                    .all(|b| b.is_ascii() && !b.is_ascii_control()),
                "pipeline record address must be printable ASCII"
            );
            match self.role {
                ContactRole::Partial(_) => {
                    ensure!(!self.fallback, "partial trainer cannot set fallback=true");
                    ensure!(
                        (1..=MAX_PIPELINE_WINDOW).contains(&self.max_window),
                        "online partial max_window must be 1..={MAX_PIPELINE_WINDOW}"
                    );
                    ensure!(
                        (MIN_ACTIVATION_BYTES..=MAX_ACTIVATION_BYTES)
                            .contains(&self.max_activation_bytes),
                        "online partial max_activation_bytes out of bounds"
                    );
                }
                ContactRole::Full => {
                    if self.fallback {
                        ensure!(
                            (1..=MAX_PIPELINE_WINDOW).contains(&self.max_window),
                            "fallback full max_window must be 1..={MAX_PIPELINE_WINDOW}"
                        );
                        ensure!(
                            (MIN_ACTIVATION_BYTES..=MAX_ACTIVATION_BYTES)
                                .contains(&self.max_activation_bytes),
                            "fallback full max_activation_bytes out of bounds"
                        );
                    } else {
                        ensure!(
                            self.max_window == 0 && self.max_activation_bytes == 0,
                            "non-fallback full must advertise zero pipeline capacity"
                        );
                    }
                }
                ContactRole::Observer => {
                    ensure!(!self.fallback, "observer cannot set fallback=true");
                    ensure!(
                        self.max_window == 0 && self.max_activation_bytes == 0,
                        "observer must advertise zero pipeline capacity"
                    );
                }
            }
        } else {
            ensure!(!self.fallback, "offline tombstone must have fallback=false");
            ensure!(
                self.address.is_empty(),
                "offline tombstone must have empty address"
            );
            ensure!(
                self.max_window == 0 && self.max_activation_bytes == 0,
                "offline tombstone must advertise zero pipeline capacity"
            );
        }
        Ok(())
    }

    /// Returns `true` if this online record can serve pipeline RPCs for stage `stage_id > 0`.
    pub fn can_serve_stage(&self, stage_id: StageId) -> bool {
        if !self.online || stage_id == 0 || stage_id >= self.stage_count {
            return false;
        }
        match self.role {
            ContactRole::Partial(k) => k == stage_id,
            ContactRole::Full => self.fallback,
            ContactRole::Observer => false,
        }
    }

    /// Returns `true` if this online record can legally act as a pipeline driver (stage 0).
    pub fn can_drive(&self) -> bool {
        if !self.online {
            return false;
        }
        match self.role {
            ContactRole::Partial(0) => true,
            ContactRole::Full => self.fallback,
            _ => false,
        }
    }

    /// Returns `true` if this online record can legally send an `Open` from `from_stage` to `from_stage + 1`.
    pub fn can_call_from(&self, from_stage: StageId) -> bool {
        if !self.online || from_stage + 1 >= self.stage_count {
            return false;
        }
        match self.role {
            ContactRole::Partial(k) => k == from_stage,
            ContactRole::Full => self.fallback,
            ContactRole::Observer => false,
        }
    }

    /// Returns `true` if this record matches the caller's run identity and round limits.
    pub fn matches_run(
        &self,
        run_id: RunId,
        pipeline_digest: Digest,
        stage_count: u16,
        limits: RoundLimits,
    ) -> bool {
        self.run_id == run_id
            && self.pipeline_digest == pipeline_digest
            && self.stage_count == stage_count
            && self.limits == limits
    }
}

/// Verified directory fact combining authenticated `iroh-docs` order with its payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineFact {
    /// Authenticated `iroh-docs` order key.
    pub order: DocOrder,
    /// Validated pipeline directory payload.
    pub record: PipelineRecordV1,
}

impl PipelineFact {
    /// Returns `true` if this record is within the wall-clock freshness window at `now_unix_us`.
    pub fn is_fresh(&self, now_unix_us: u64) -> bool {
        let ts = self.order.timestamp_us;
        if ts > now_unix_us.saturating_add(DIRECTORY_FUTURE_SKEW_US) {
            return false;
        }
        now_unix_us.saturating_sub(ts) <= DIRECTORY_FRESHNESS_US
    }
}

/// Pinned route identity attached to an admitted pipeline call or outbound dial.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RoutePin {
    /// Pinned remote peer ID.
    pub peer: PeerId,
    /// Pinned transport incarnation.
    pub incarnation: u64,
    /// Pinned local service registration epoch.
    pub epoch: u64,
    /// Pinned declared role.
    pub role: ContactRole,
    /// Pinned compatible run ID.
    pub run_id: RunId,
    /// Pinned pipeline digest.
    pub pipeline_digest: Digest,
    /// Directory revocation generation captured when this pin was acquired (ADR 008 §3, P0-5).
    pub revocation_gen: u64,
}

impl RoutePin {
    /// Constructs a route pin from a verified [`PipelineRecordV1`] with `revocation_gen = 0`.
    pub const fn from_record(record: &PipelineRecordV1) -> Self {
        Self::from_record_with_gen(record, 0)
    }

    /// Constructs a route pin capturing `revocation_gen` under the directory lock.
    pub const fn from_record_with_gen(record: &PipelineRecordV1, revocation_gen: u64) -> Self {
        Self {
            peer: record.peer,
            incarnation: record.incarnation,
            epoch: record.epoch,
            role: record.role,
            run_id: record.run_id,
            pipeline_digest: record.pipeline_digest,
            revocation_gen,
        }
    }

    /// Returns `true` if `record` remains compatible with this pinned route.
    ///
    /// A heartbeat or ticket rotation within the same `(incarnation, epoch, role, run, pipeline)`
    /// stays valid; offline withdrawal or any identity/epoch change invalidates the pin.
    pub fn matches_record(&self, record: &PipelineRecordV1) -> bool {
        record.online
            && record.peer == self.peer
            && record.incarnation == self.incarnation
            && record.epoch == self.epoch
            && record.role == self.role
            && record.run_id == self.run_id
            && record.pipeline_digest == self.pipeline_digest
    }
}

/// Builds the canonical `iroh-docs` key `pipeline/<64-lowercase-hex-peer-id>`.
pub fn pipeline_key(peer: &PeerId) -> Vec<u8> {
    let mut key = Vec::with_capacity(PIPELINE_KEY_LEN);
    key.extend_from_slice(b"pipeline/");
    for b in peer {
        key.push(HEX[(b >> 4) as usize]);
        key.push(HEX[(b & 0x0f) as usize]);
    }
    key
}

/// Parses and validates a `pipeline/<64-lowercase-hex-peer-id>` key.
pub fn parse_pipeline_key(key: &[u8]) -> Result<PeerId> {
    ensure!(
        key.len() == PIPELINE_KEY_LEN && key.starts_with(b"pipeline/"),
        "invalid pipeline key length or prefix"
    );
    let hex = std::str::from_utf8(&key[9..])?;
    ensure!(
        hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
        "pipeline key suffix must be lowercase hex"
    );
    let mut peer = [0u8; 32];
    for (i, pair) in hex.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        peer[i] = (hex_val(pair[0]) << 4) | hex_val(pair[1]);
    }
    Ok(peer)
}

const HEX: &[u8; 16] = b"0123456789abcdef";

fn hex_val(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        _ => unreachable!(),
    }
}

/// Serializes `record` to canonical postcard bytes after full validation.
pub fn encode_pipeline_record(record: &PipelineRecordV1) -> Result<Vec<u8>> {
    record.validate()?;
    let bytes = postcard::to_allocvec(record)?;
    ensure!(
        bytes.len() <= MAX_PIPELINE_ENTRY_BYTES,
        "pipeline record exceeds {MAX_PIPELINE_ENTRY_BYTES} bytes"
    );
    Ok(bytes)
}

/// Strictly decodes `bytes`, rejecting trailing data, noncanonical varints, and invalid fields.
pub fn decode_pipeline_record(bytes: &[u8]) -> Result<PipelineRecordV1> {
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_PIPELINE_ENTRY_BYTES,
        "pipeline entry length out of bounds"
    );
    let (record, trailing): (PipelineRecordV1, &[u8]) = postcard::take_from_bytes(bytes)?;
    ensure!(trailing.is_empty(), "trailing bytes in pipeline entry");
    record.validate()?;
    let canonical = postcard::to_allocvec(&record)?;
    if canonical != bytes {
        bail!("noncanonical postcard encoding in pipeline entry");
    }
    Ok(record)
}

/// Pure Sans-I/O LWW-per-peer `pipeline/<peer>` directory CRDT.
///
/// Retains the lowest [`MAX_PIPELINE_DIRECTORY_ENTRIES`] peer IDs after per-key
/// `DocOrder` maximization, making fact merge strictly commutative, associative,
/// and idempotent. Local monotonic first-seen timestamps and revocation generations
/// are tracked outside replicated CRDT equality.
#[derive(Clone, Debug, Default)]
pub struct PipelineDirectory {
    entries: BTreeMap<PeerId, PipelineFact>,
    /// Local monotonic first-observation timestamp (microseconds) for each peer's current order.
    first_seen_mono_us: BTreeMap<PeerId, u64>,
    /// Bounded monotonic local invalidation counter incremented on withdrawal, epoch/role/run
    /// change, ban, or eviction. Retained only for peers in `entries` or with active pins.
    revocations: BTreeMap<PeerId, u64>,
    /// Active pin reference counts per peer so evicted/withdrawn peers retain their bumped
    /// revocation generation until every pinned call releases its guard.
    active_pins: BTreeMap<PeerId, u32>,
}

impl PartialEq for PipelineDirectory {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}

impl Eq for PipelineDirectory {}

/// Result of ADR 012 §5 scored pipeline route selection separating the ranked candidate list
/// from an optional same-class discretionary probe candidate (not yet stamped as tried until
/// post-pin validation and actual dial begin — P1-12, P1-13).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScoredRoutePlan {
    /// Ordered candidate routes (at most 2 `Partial`, plus at most 1 `Full` when `allow_full`).
    pub candidates: Vec<PipelineFact>,
    /// Peer substituted as a 1-in-8 discretionary probe (if any).
    pub probe_peer: Option<PeerId>,
}

impl PipelineDirectory {
    /// Merges one verified directory fact without monotonic observation time (test helper).
    pub fn observe(&mut self, fact: PipelineFact) -> bool {
        self.observe_at(fact, None)
    }

    /// Merges one verified directory fact, recording monotonic first-seen time only when
    /// the peer's winning `DocOrder` strictly advances.
    ///
    /// Rejects peers that would be immediately projected out above the lowest-512 bound
    /// without mutating auxiliary state or reporting a change (P2-1).
    ///
    /// Returns `true` if the retained directory changed.
    pub fn observe_at(&mut self, fact: PipelineFact, now_mono_us: Option<u64>) -> bool {
        self.observe_at_with_invalidated(fact, now_mono_us).0
    }

    /// Merges one verified directory fact, returning `(changed, revoked_peers)` so the transport
    /// can immediately cancel and wake active attempts pinned to any invalidated peer (P0-5).
    pub fn observe_at_with_invalidated(
        &mut self,
        fact: PipelineFact,
        now_mono_us: Option<u64>,
    ) -> (bool, Vec<PeerId>) {
        let peer = fact.record.peer;
        // Fast reject for peers strictly above the retained lowest-512 ceiling (P2-1).
        if !self.entries.contains_key(&peer)
            && self.entries.len() >= MAX_PIPELINE_DIRECTORY_ENTRIES
            && self
                .entries
                .keys()
                .next_back()
                .is_some_and(|last| peer > *last)
        {
            return (false, Vec::new());
        }
        let mut invalidated_peers = Vec::new();
        let changed = match self.entries.get(&peer) {
            Some(existing) if existing.order >= fact.order => false,
            Some(existing) => {
                let pin = RoutePin::from_record(&existing.record);
                if !pin.matches_record(&fact.record) {
                    invalidated_peers.push(peer);
                }
                self.entries.insert(peer, fact);
                if let Some(mono) = now_mono_us {
                    self.first_seen_mono_us.insert(peer, mono);
                }
                true
            }
            None => {
                self.entries.insert(peer, fact);
                if let Some(mono) = now_mono_us {
                    self.first_seen_mono_us.insert(peer, mono);
                }
                true
            }
        };
        if !changed {
            return (false, Vec::new());
        }
        while self.entries.len() > MAX_PIPELINE_DIRECTORY_ENTRIES {
            if let Some((&evicted, _)) = self.entries.iter().next_back() {
                self.entries.remove(&evicted);
                self.first_seen_mono_us.remove(&evicted);
                invalidated_peers.push(evicted);
            }
        }
        for &p in &invalidated_peers {
            self.bump_revocation(p);
        }
        self.prune_revocations();
        (true, invalidated_peers)
    }

    /// Atomically verifies ban, freshness, `online`, and full `matches_run(...)` compatibility
    /// before acquiring a [`RoutePin`] and returning the exact pinned [`PipelineFact`] (P0-5).
    #[allow(clippy::too_many_arguments)]
    pub fn acquire_pin_eligible(
        &mut self,
        peer: PeerId,
        run_id: RunId,
        pipeline_digest: Digest,
        stage_count: u16,
        limits: RoundLimits,
        now_unix_us: u64,
        now_mono_us: Option<u64>,
        is_banned: impl Fn(&PeerId) -> bool,
    ) -> Option<(RoutePin, PipelineFact)> {
        if is_banned(&peer) {
            return None;
        }
        if !self.is_fresh_at(&peer, now_unix_us, now_mono_us) {
            return None;
        }
        let fact = self.entries.get(&peer)?.clone();
        if !fact.record.online
            || !fact
                .record
                .matches_run(run_id, pipeline_digest, stage_count, limits)
        {
            return None;
        }
        let rev_gen = self.revocation_gen(&peer);
        let cnt = self.active_pins.entry(peer).or_insert(0);
        *cnt = cnt.saturating_add(1);
        let pin = RoutePin::from_record_with_gen(&fact.record, rev_gen);
        Some((pin, fact))
    }

    /// Records a ban or explicit revocation event for `peer`, bumping its revocation generation
    /// when `peer` is retained or actively pinned.
    pub fn bump_revocation(&mut self, peer: PeerId) {
        if self.entries.contains_key(&peer) || self.active_pins.contains_key(&peer) {
            let entry = self.revocations.entry(peer).or_insert(0);
            *entry = entry.saturating_add(1);
        }
    }

    /// Acquires a pin reference on `peer`, returning a [`RoutePin`] stamped with `peer`'s
    /// current `revocation_gen` (if present and online).
    pub fn acquire_pin(&mut self, peer: PeerId) -> Option<RoutePin> {
        let fact = self.entries.get(&peer)?;
        if !fact.record.online {
            return None;
        }
        let rev_gen = self.revocation_gen(&peer);
        let cnt = self.active_pins.entry(peer).or_insert(0);
        *cnt = cnt.saturating_add(1);
        Some(RoutePin::from_record_with_gen(&fact.record, rev_gen))
    }

    /// Releases a previously acquired pin reference on `peer`, pruning auxiliary state if no
    /// longer retained or pinned.
    pub fn release_pin(&mut self, peer: PeerId) {
        if let Some(cnt) = self.active_pins.get_mut(&peer) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                self.active_pins.remove(&peer);
                if !self.entries.contains_key(&peer) {
                    self.revocations.remove(&peer);
                }
            }
        }
    }

    fn prune_revocations(&mut self) {
        self.revocations
            .retain(|p, _| self.entries.contains_key(p) || self.active_pins.contains_key(p));
    }

    /// Returns the monotonic revocation generation for `peer`.
    pub fn revocation_gen(&self, peer: &PeerId) -> u64 {
        self.revocations.get(peer).copied().unwrap_or(0)
    }

    /// Unified incoming/outgoing directory eligibility check (online + both wall-clock and
    /// monotonic first-seen freshness, P2-2).
    pub fn is_eligible_at(
        &self,
        peer: &PeerId,
        now_unix_us: u64,
        now_mono_us: Option<u64>,
    ) -> bool {
        self.entries
            .get(peer)
            .is_some_and(|f| f.record.online && self.is_fresh_at(peer, now_unix_us, now_mono_us))
    }

    /// Returns the latest retained fact for `peer`, if any.
    pub fn get(&self, peer: &PeerId) -> Option<&PipelineFact> {
        self.entries.get(peer)
    }

    /// Iterates over all retained verified pipeline facts in ascending peer ID order.
    pub fn all(&self) -> impl Iterator<Item = &PipelineFact> {
        self.entries.values()
    }

    /// Returns the number of retained peer entries (including tombstones).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no entries are retained.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns `true` if `peer`'s retained fact is fresh under both wall-clock and monotonic
    /// first-seen age limits.
    pub fn is_fresh_at(&self, peer: &PeerId, now_unix_us: u64, now_mono_us: Option<u64>) -> bool {
        let Some(fact) = self.entries.get(peer) else {
            return false;
        };
        if !fact.is_fresh(now_unix_us) {
            return false;
        }
        if let (Some(now_mono), Some(&first_seen)) =
            (now_mono_us, self.first_seen_mono_us.get(peer))
            && now_mono.saturating_sub(first_seen) > DIRECTORY_FRESHNESS_US
        {
            return false;
        }
        true
    }

    /// Checks whether a pinned route `pin` is still authorized (present, matching, online,
    /// not evicted, and unchanged revocation generation since pin acquisition — P0-5).
    ///
    /// Note: per ADR 008 §3, freshness expiry suppresses *new* calls, whereas explicit withdrawal,
    /// epoch/incarnation/run/role change, ban, or eviction permanently invalidates already-admitted pins.
    pub fn pin_authorized(&self, pin: &RoutePin, is_banned: impl Fn(&PeerId) -> bool) -> bool {
        if is_banned(&pin.peer) {
            return false;
        }
        if self.revocation_gen(&pin.peer) != pin.revocation_gen {
            return false;
        }
        let Some(fact) = self.entries.get(&pin.peer) else {
            return false;
        };
        pin.matches_record(&fact.record)
    }

    /// Computes the earliest monotonic duration offset until any currently fresh online entry
    /// expires, enabling event-driven freshness wakes without polling.
    pub fn next_expiry_delay_us(&self, now_unix_us: u64, now_mono_us: Option<u64>) -> Option<u64> {
        let mut earliest: Option<u64> = None;
        for (peer, fact) in &self.entries {
            if !fact.record.online || !self.is_fresh_at(peer, now_unix_us, now_mono_us) {
                continue;
            }
            let wall_rem = fact
                .order
                .timestamp_us
                .saturating_add(DIRECTORY_FRESHNESS_US)
                .saturating_sub(now_unix_us);
            let rem = match (now_mono_us, self.first_seen_mono_us.get(peer)) {
                (Some(now_mono), Some(&first)) => {
                    let mono_rem = first
                        .saturating_add(DIRECTORY_FRESHNESS_US)
                        .saturating_sub(now_mono);
                    wall_rem.min(mono_rem)
                }
                _ => wall_rem,
            };
            let rem = rem.max(1);
            earliest = Some(earliest.map_or(rem, |e| e.min(rem)));
        }
        earliest
    }

    /// Returns fresh, online, non-banned same-stage gossip contacts for `(run_id, stage_id)`.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_contacts(
        &self,
        run_id: RunId,
        pipeline_digest: Digest,
        stage_count: u16,
        limits: RoundLimits,
        stage_id: StageId,
        self_peer: PeerId,
        now_unix_us: u64,
        now_mono_us: Option<u64>,
        is_banned: impl Fn(&PeerId) -> bool,
    ) -> Vec<PipelineFact> {
        self.entries
            .values()
            .filter(|f| {
                f.record.peer != self_peer
                    && f.record.online
                    && !is_banned(&f.record.peer)
                    && self.is_fresh_at(&f.record.peer, now_unix_us, now_mono_us)
                    && f.record
                        .matches_run(run_id, pipeline_digest, stage_count, limits)
                    && f.record.role.covers_stage(stage_id, stage_count)
            })
            .cloned()
            .collect()
    }

    /// Returns all fresh, online, non-banned pipeline route candidates able to serve `target_stage`
    /// (`target_stage > 0`), sorted in deterministic preference order:
    /// 1. `Partial(target_stage)` strictly before `Full` fallback.
    /// 2. Lower local active call count.
    /// 3. Descending BLAKE3 of `"agora-pipeline-route-v1" || attempt_bytes || le16(target_stage) || peer`.
    /// 4. Ascending `peer` bytes as tie-breaker.
    #[allow(clippy::too_many_arguments)]
    pub fn route_candidates(
        &self,
        run_id: RunId,
        pipeline_digest: Digest,
        stage_count: u16,
        limits: RoundLimits,
        target_stage: StageId,
        self_peer: PeerId,
        attempt_bytes: &[u8],
        now_unix_us: u64,
        now_mono_us: Option<u64>,
        is_banned: impl Fn(&PeerId) -> bool,
        excluded: &BTreeSet<PeerId>,
        cooldowns: &RouteCooldownTable,
        now_mono: Duration,
        active_calls: impl Fn(&PeerId) -> usize,
    ) -> Vec<PipelineFact> {
        let mut candidates: Vec<PipelineFact> = self
            .entries
            .values()
            .filter(|f| {
                let p = f.record.peer;
                p != self_peer
                    && !excluded.contains(&p)
                    && !is_banned(&p)
                    && self.is_fresh_at(&p, now_unix_us, now_mono_us)
                    && f.record
                        .matches_run(run_id, pipeline_digest, stage_count, limits)
                    && f.record.can_serve_stage(target_stage)
                    && !cooldowns.is_cooling(run_id, target_stage, p, f.record.epoch, now_mono)
            })
            .cloned()
            .collect();

        candidates.sort_by(|a, b| {
            let class_a = match a.record.role {
                ContactRole::Partial(_) => 0u8,
                ContactRole::Full => 1u8,
                ContactRole::Observer => 2u8,
            };
            let class_b = match b.record.role {
                ContactRole::Partial(_) => 0u8,
                ContactRole::Full => 1u8,
                ContactRole::Observer => 2u8,
            };
            class_a
                .cmp(&class_b)
                .then_with(|| active_calls(&a.record.peer).cmp(&active_calls(&b.record.peer)))
                .then_with(|| {
                    let ha = route_rank_hash(attempt_bytes, target_stage, &a.record.peer);
                    let hb = route_rank_hash(attempt_bytes, target_stage, &b.record.peer);
                    hb.cmp(&ha)
                })
                .then_with(|| a.record.peer.cmp(&b.record.peer))
        });
        candidates
    }

    /// Computes ADR 012 §5 scored route candidates with class-preserving 1-in-8 discretionary
    /// probing, failed-route rotation, and original class budgets (at most 2 `Partial`, at most
    /// 1 `Full` when `allow_full`) WITHOUT stamping `last_probed` until the caller actually
    /// validates the pin and dials (P1-12, P1-13, P1-14).
    ///
    /// - Healthy ordering (`Partial` before `Full`, fewer `active_calls`, descending
    ///   `route_rank_hash`, ascending `peer`) is strictly preserved regardless of positive score.
    /// - A probe ONLY substitutes an existing discretionary choice within its OWN class (never
    ///   creating a `Partial` choice when no healthy `Partial` exists, and never adding a `Full`
    ///   choice when `allow_full == false` or no healthy `Full` exists).
    /// - Failed-route rotation is applied BEFORE truncation and probe substitution so a probe
    ///   cannot be silently rotated off the truncated list.
    #[allow(clippy::too_many_arguments)]
    pub fn route_candidates_scored_plan(
        &self,
        run_id: RunId,
        pipeline_digest: Digest,
        stage_count: u16,
        limits: RoundLimits,
        target_stage: StageId,
        self_peer: PeerId,
        attempt_bytes: &[u8],
        now_unix_us: u64,
        now_mono_us: Option<u64>,
        is_banned: impl Fn(&PeerId) -> bool,
        excluded: &BTreeSet<PeerId>,
        cooldowns: &RouteCooldownTable,
        now_mono: Duration,
        active_calls: impl Fn(&PeerId) -> usize,
        allow_full: bool,
        last_failed_route: Option<PeerId>,
        scores: &mut super::peer_score::PeerScoreTable,
    ) -> ScoredRoutePlan {
        use super::peer_score::{ScoreClass, ScoreKey, ServiceKind};

        let base = self.route_candidates(
            run_id,
            pipeline_digest,
            stage_count,
            limits,
            target_stage,
            self_peer,
            attempt_bytes,
            now_unix_us,
            now_mono_us,
            is_banned,
            excluded,
            cooldowns,
            now_mono,
            active_calls,
        );

        let mut accepted_partial: Vec<PipelineFact> = Vec::new();
        let mut accepted_full: Vec<PipelineFact> = Vec::new();
        let mut choked_partial: Vec<PipelineFact> = Vec::new();
        let mut choked_full: Vec<PipelineFact> = Vec::new();

        for fact in base {
            let key = ScoreKey {
                run_id,
                stage_id: target_stage,
                peer: fact.record.peer,
                service: ServiceKind::PipelineEdge,
            };
            match (fact.record.role, scores.classify(key, now_mono)) {
                (ContactRole::Partial(_), ScoreClass::Accept) => accepted_partial.push(fact),
                (ContactRole::Full, ScoreClass::Accept) if allow_full => accepted_full.push(fact),
                (ContactRole::Partial(_), ScoreClass::Choked) => choked_partial.push(fact),
                (ContactRole::Full, ScoreClass::Choked) if allow_full => choked_full.push(fact),
                _ => {}
            }
        }

        // Rotate last failed peer to the back of its own role class BEFORE truncation (P1-24, P1-13).
        let rotate_last_failed = |list: &mut Vec<PipelineFact>| {
            if let Some(prev_bad) = last_failed_route
                && list.len() > 1
                && let Some(pos) = list.iter().position(|f| f.record.peer == prev_bad)
            {
                let item = list.remove(pos);
                list.push(item);
            }
        };
        rotate_last_failed(&mut accepted_partial);
        rotate_last_failed(&mut accepted_full);

        // Enforce original ADR 008 class budgets BEFORE probe substitution.
        accepted_partial.truncate(2);
        accepted_full.truncate(1);

        // Substitute at most ONE probe inside an active discretionary class ONLY when that class
        // already has an eligible choice to replace (P1-12).
        let mut probe_peer = None;
        if !accepted_partial.is_empty() {
            if scores.advance_discretionary_choice(run_id, target_stage, ServiceKind::PipelineEdge)
            {
                let probe_ids: Vec<PeerId> = choked_partial.iter().map(|f| f.record.peer).collect();
                if let Some(chosen) = scores.pick_probe_candidate(
                    run_id,
                    target_stage,
                    ServiceKind::PipelineEdge,
                    &probe_ids,
                    now_mono,
                ) && let Some(probe_fact) = choked_partial
                    .iter()
                    .find(|f| f.record.peer == chosen)
                    .cloned()
                {
                    // Replace the trailing Partial slot and try the probe first within Partial class
                    // while preserving the exact class count (`accepted_partial.len()` unchanged!).
                    accepted_partial.pop();
                    accepted_partial.insert(0, probe_fact);
                    probe_peer = Some(chosen);
                }
            }
        } else if allow_full
            && !accepted_full.is_empty()
            && scores.advance_discretionary_choice(run_id, target_stage, ServiceKind::PipelineEdge)
        {
            let probe_ids: Vec<PeerId> = choked_full.iter().map(|f| f.record.peer).collect();
            if let Some(chosen) = scores.pick_probe_candidate(
                run_id,
                target_stage,
                ServiceKind::PipelineEdge,
                &probe_ids,
                now_mono,
            ) && let Some(probe_fact) = choked_full
                .iter()
                .find(|f| f.record.peer == chosen)
                .cloned()
            {
                accepted_full[0] = probe_fact;
                probe_peer = Some(chosen);
            }
        }

        let mut candidates = Vec::with_capacity(accepted_partial.len() + accepted_full.len());
        candidates.extend(accepted_partial);
        candidates.extend(accepted_full);
        ScoredRoutePlan {
            candidates,
            probe_peer,
        }
    }

    /// Convenience wrapper around [`Self::route_candidates_scored_plan`] with `allow_full = true`
    /// and immediate `mark_tried` on any selected probe (useful for standalone protocol callers).
    #[allow(clippy::too_many_arguments)]
    pub fn route_candidates_scored(
        &self,
        run_id: RunId,
        pipeline_digest: Digest,
        stage_count: u16,
        limits: RoundLimits,
        target_stage: StageId,
        self_peer: PeerId,
        attempt_bytes: &[u8],
        now_unix_us: u64,
        now_mono_us: Option<u64>,
        is_banned: impl Fn(&PeerId) -> bool,
        excluded: &BTreeSet<PeerId>,
        cooldowns: &RouteCooldownTable,
        now_mono: Duration,
        active_calls: impl Fn(&PeerId) -> usize,
        scores: &mut super::peer_score::PeerScoreTable,
    ) -> Vec<PipelineFact> {
        use super::peer_score::{ScoreKey, ServiceKind};

        let plan = self.route_candidates_scored_plan(
            run_id,
            pipeline_digest,
            stage_count,
            limits,
            target_stage,
            self_peer,
            attempt_bytes,
            now_unix_us,
            now_mono_us,
            is_banned,
            excluded,
            cooldowns,
            now_mono,
            active_calls,
            true,
            None,
            scores,
        );
        if let Some(peer) = plan.probe_peer {
            scores.mark_tried(
                ScoreKey {
                    run_id,
                    stage_id: target_stage,
                    peer,
                    service: ServiceKind::PipelineEdge,
                },
                now_mono,
            );
        }
        plan.candidates
    }

    /// Returns `true` if any healthy `Partial(0)` peer is currently fresh and online for the run.
    #[allow(clippy::too_many_arguments)]
    pub fn has_healthy_partial_driver(
        &self,
        run_id: RunId,
        pipeline_digest: Digest,
        stage_count: u16,
        limits: RoundLimits,
        now_unix_us: u64,
        now_mono_us: Option<u64>,
        is_banned: impl Fn(&PeerId) -> bool,
    ) -> bool {
        self.entries.values().any(|f| {
            f.record.online
                && matches!(f.record.role, ContactRole::Partial(0))
                && !is_banned(&f.record.peer)
                && self.is_fresh_at(&f.record.peer, now_unix_us, now_mono_us)
                && f.record
                    .matches_run(run_id, pipeline_digest, stage_count, limits)
        })
    }

    /// Returns `true` if at least one healthy downstream `Partial(k)` (`k > 0`) is visible.
    #[allow(clippy::too_many_arguments)]
    pub fn has_healthy_downstream_partial(
        &self,
        run_id: RunId,
        pipeline_digest: Digest,
        stage_count: u16,
        limits: RoundLimits,
        now_unix_us: u64,
        now_mono_us: Option<u64>,
        is_banned: impl Fn(&PeerId) -> bool,
    ) -> bool {
        self.entries.values().any(|f| {
            f.record.online
                && matches!(f.record.role, ContactRole::Partial(k) if k > 0 && k < stage_count)
                && !is_banned(&f.record.peer)
                && self.is_fresh_at(&f.record.peer, now_unix_us, now_mono_us)
                && f.record
                    .matches_run(run_id, pipeline_digest, stage_count, limits)
        })
    }

    /// Returns the lowest-ID fresh online fallback Full trainer for the run, if any.
    #[allow(clippy::too_many_arguments)]
    pub fn lowest_fallback_full(
        &self,
        run_id: RunId,
        pipeline_digest: Digest,
        stage_count: u16,
        limits: RoundLimits,
        now_unix_us: u64,
        now_mono_us: Option<u64>,
        is_banned: impl Fn(&PeerId) -> bool,
    ) -> Option<PeerId> {
        self.entries
            .values()
            .filter(|f| {
                f.record.online
                    && matches!(f.record.role, ContactRole::Full)
                    && f.record.fallback
                    && !is_banned(&f.record.peer)
                    && self.is_fresh_at(&f.record.peer, now_unix_us, now_mono_us)
                    && f.record
                        .matches_run(run_id, pipeline_digest, stage_count, limits)
            })
            .map(|f| f.record.peer)
            .min()
    }
}

fn route_rank_hash(attempt_bytes: &[u8], stage: StageId, peer: &PeerId) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"agora-pipeline-route-v1");
    h.update(attempt_bytes);
    h.update(&stage.to_le_bytes());
    h.update(peer);
    *h.finalize().as_bytes()
}

/// Key for bounded per-edge failure cooldowns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CooldownKey {
    /// Run digest.
    pub run_id: RunId,
    /// Target stage `j`.
    pub stage: StageId,
    /// Target peer ID.
    pub peer: PeerId,
    /// Target peer's service epoch.
    pub epoch: u64,
}

#[derive(Clone, Copy, Debug)]
struct CooldownEntry {
    failures: u32,
    until: Duration,
    last_touched: Duration,
}

/// Bounded per-edge route failure cooldown table (max [`MAX_COOLDOWN_ENTRIES`] = 512).
#[derive(Clone, Debug, Default)]
pub struct RouteCooldownTable {
    entries: BTreeMap<CooldownKey, CooldownEntry>,
}

impl RouteCooldownTable {
    /// Returns `true` if `(run_id, stage, peer, epoch)` is currently in cooldown at `now`.
    pub fn is_cooling(
        &self,
        run_id: RunId,
        stage: StageId,
        peer: PeerId,
        epoch: u64,
        now: Duration,
    ) -> bool {
        let key = CooldownKey {
            run_id,
            stage,
            peer,
            epoch,
        };
        self.entries.get(&key).is_some_and(|e| now < e.until)
    }

    /// Records a transient route failure (`Busy`, refused dial, timeout, reset, failed suffix)
    /// using exponential backoff `min(5s, 100ms * 2^min(failures-1, 6))` + deterministic jitter
    /// in `[0, 25]` ms, capped at 5s total.
    pub fn record_failure(
        &mut self,
        run_id: RunId,
        stage: StageId,
        peer: PeerId,
        epoch: u64,
        now: Duration,
    ) -> Duration {
        let key = CooldownKey {
            run_id,
            stage,
            peer,
            epoch,
        };
        let failures = self
            .entries
            .get(&key)
            .map_or(1, |e| e.failures.saturating_add(1));
        let shift = failures.saturating_sub(1).min(6);
        let base_ms = 100u64.saturating_mul(1u64 << shift).min(5_000);
        let jitter_ms = cooldown_jitter_ms(&key, failures);
        let total_ms = base_ms.saturating_add(jitter_ms).min(5_000);
        let until = now.saturating_add(Duration::from_millis(total_ms));
        self.entries.insert(
            key,
            CooldownEntry {
                failures,
                until,
                last_touched: now,
            },
        );
        self.enforce_bound();
        until
    }

    /// Quarantines a direct source locally for [`SENTINEL_QUARANTINE`] (5s) after SENTINEL rejection.
    pub fn record_sentinel_quarantine(
        &mut self,
        run_id: RunId,
        stage: StageId,
        peer: PeerId,
        epoch: u64,
        now: Duration,
    ) -> Duration {
        let key = CooldownKey {
            run_id,
            stage,
            peer,
            epoch,
        };
        let failures = self
            .entries
            .get(&key)
            .map_or(1, |e| e.failures.saturating_add(1));
        let until = now.saturating_add(SENTINEL_QUARANTINE);
        self.entries.insert(
            key,
            CooldownEntry {
                failures,
                until,
                last_touched: now,
            },
        );
        self.enforce_bound();
        until
    }

    /// Resets cooldown on successful completion.
    pub fn record_success(&mut self, run_id: RunId, stage: StageId, peer: PeerId, epoch: u64) {
        self.entries.remove(&CooldownKey {
            run_id,
            stage,
            peer,
            epoch,
        });
    }

    /// Removes all cooldown entries for `peer` (e.g., on ban or epoch change).
    pub fn clear_peer(&mut self, peer: PeerId) {
        self.entries.retain(|k, _| k.peer != peer);
    }

    /// Returns the earliest cooldown expiry strictly after `now`, if any.
    pub fn next_expiry(&self, now: Duration) -> Option<Duration> {
        self.entries
            .values()
            .filter(|e| e.until > now)
            .map(|e| e.until)
            .min()
    }

    fn enforce_bound(&mut self) {
        while self.entries.len() > MAX_COOLDOWN_ENTRIES {
            let victim = self
                .entries
                .iter()
                .min_by(|(ka, ea), (kb, eb)| ea.last_touched.cmp(&eb.last_touched).then(ka.cmp(kb)))
                .map(|(k, _)| *k);
            if let Some(k) = victim {
                self.entries.remove(&k);
            } else {
                break;
            }
        }
    }
}

fn cooldown_jitter_ms(key: &CooldownKey, failures: u32) -> u64 {
    let mut h = blake3::Hasher::new();
    h.update(b"agora-pipeline-cooldown-v1");
    h.update(&key.run_id);
    h.update(&key.stage.to_le_bytes());
    h.update(&key.peer);
    h.update(&key.epoch.to_le_bytes());
    h.update(&failures.to_le_bytes());
    let digest = h.finalize();
    let sample = u64::from_le_bytes(digest.as_bytes()[0..8].try_into().unwrap());
    sample % 26
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_record(
        peer_byte: u8,
        role: ContactRole,
        online: bool,
        fallback: bool,
    ) -> PipelineRecordV1 {
        let serves = online
            && matches!(
                (role, fallback),
                (ContactRole::Partial(_), false) | (ContactRole::Full, true)
            );
        PipelineRecordV1 {
            version: 1,
            peer: [peer_byte; 32],
            incarnation: 7,
            epoch: 1,
            sequence: 1,
            run_id: [1; 32],
            pipeline_digest: [2; 32],
            stage_count: 3,
            limits: RoundLimits::new(Duration::from_secs(30)).unwrap(),
            role,
            online,
            fallback,
            max_window: if serves { 2 } else { 0 },
            max_activation_bytes: if serves { 1 << 20 } else { 0 },
            address: if online {
                b"endpoint-ticket-ascii".to_vec()
            } else {
                Vec::new()
            },
        }
    }

    #[test]
    fn key_and_canonical_codec_roundtrip_and_rejections() -> Result<()> {
        let peer = [0x5a; 32];
        let key = pipeline_key(&peer);
        assert_eq!(key.len(), PIPELINE_KEY_LEN);
        assert_eq!(parse_pipeline_key(&key)?, peer);
        assert!(parse_pipeline_key(b"observer/short").is_err());

        let rec = sample_record(0x5a, ContactRole::Partial(1), true, false);
        let bytes = encode_pipeline_record(&rec)?;
        assert_eq!(decode_pipeline_record(&bytes)?, rec);

        // Trailing bytes rejected.
        let mut bad = bytes.clone();
        bad.push(0);
        assert!(decode_pipeline_record(&bad).is_err());

        // Offline tombstone roundtrips.
        let off = sample_record(0x5a, ContactRole::Partial(1), false, false);
        let off_bytes = encode_pipeline_record(&off)?;
        assert_eq!(decode_pipeline_record(&off_bytes)?, off);

        // Invalid role/capacity combinations rejected.
        let mut bad_obs = sample_record(1, ContactRole::Observer, true, false);
        bad_obs.max_window = 1;
        assert!(encode_pipeline_record(&bad_obs).is_err());

        let mut bad_partial = sample_record(1, ContactRole::Partial(0), true, false);
        bad_partial.fallback = true;
        assert!(encode_pipeline_record(&bad_partial).is_err());

        let mut bad_stage = sample_record(1, ContactRole::Partial(3), true, false);
        bad_stage.stage_count = 3;
        assert!(encode_pipeline_record(&bad_stage).is_err());
        Ok(())
    }

    #[test]
    fn directory_commutes_ranks_partial_before_full_and_tracks_cooldowns() -> Result<()> {
        let f_p1 = PipelineFact {
            order: DocOrder {
                timestamp_us: 100_000_000,
                content_hash: [1; 32],
            },
            record: sample_record(0x10, ContactRole::Partial(1), true, false),
        };
        let f_full = PipelineFact {
            order: DocOrder {
                timestamp_us: 100_000_000,
                content_hash: [2; 32],
            },
            record: sample_record(0x01, ContactRole::Full, true, true),
        };
        let f_obs = PipelineFact {
            order: DocOrder {
                timestamp_us: 100_000_000,
                content_hash: [3; 32],
            },
            record: sample_record(0x20, ContactRole::Observer, true, false),
        };

        let mut d1 = PipelineDirectory::default();
        for f in [&f_p1, &f_full, &f_obs] {
            d1.observe_at(f.clone(), Some(10));
        }
        let mut d2 = PipelineDirectory::default();
        for f in [&f_obs, &f_full, &f_p1] {
            d2.observe_at(f.clone(), Some(10));
        }
        assert_eq!(d1, d2);

        let mut cooldowns = RouteCooldownTable::default();
        let excluded = BTreeSet::new();
        let ranked = d1.route_candidates(
            [1; 32],
            [2; 32],
            3,
            RoundLimits::new(Duration::from_secs(30)).unwrap(),
            1,
            [0xff; 32],
            b"attempt-1",
            110_000_000,
            Some(10_000_010),
            |_| false,
            &excluded,
            &cooldowns,
            Duration::from_secs(1),
            |_| 0,
        );
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].record.peer, [0x10; 32]); // Partial(1) strictly before Full fallback
        assert_eq!(ranked[1].record.peer, [0x01; 32]);

        // Cooldown removes Partial(1) so Full fallback becomes first choice.
        let until = cooldowns.record_failure([1; 32], 1, [0x10; 32], 1, Duration::from_secs(1));
        assert!(until > Duration::from_secs(1));
        assert!(until <= Duration::from_secs(6));
        let ranked_after = d1.route_candidates(
            [1; 32],
            [2; 32],
            3,
            RoundLimits::new(Duration::from_secs(30)).unwrap(),
            1,
            [0xff; 32],
            b"attempt-1",
            110_000_000,
            Some(10_000_010),
            |_| false,
            &excluded,
            &cooldowns,
            Duration::from_secs(1),
            |_| 0,
        );
        assert_eq!(ranked_after.len(), 1);
        assert_eq!(ranked_after[0].record.peer, [0x01; 32]);

        // P0-5: Withdrawal + matching republication permanently invalidates an acquired RoutePin!
        let mut dir_pin = PipelineDirectory::default();
        let rec_on = sample_record(0x42, ContactRole::Partial(1), true, false);
        dir_pin.observe_at(
            PipelineFact {
                order: DocOrder {
                    timestamp_us: 100,
                    content_hash: [1; 32],
                },
                record: rec_on.clone(),
            },
            Some(100),
        );
        let pin = dir_pin.acquire_pin([0x42; 32]).expect("must acquire pin");
        assert!(dir_pin.pin_authorized(&pin, |_| false));
        let mut rec_off = sample_record(0x42, ContactRole::Partial(1), false, false);
        rec_off.sequence = 2;
        dir_pin.observe_at(
            PipelineFact {
                order: DocOrder {
                    timestamp_us: 200,
                    content_hash: [2; 32],
                },
                record: rec_off,
            },
            Some(200),
        );
        assert!(!dir_pin.pin_authorized(&pin, |_| false));
        let mut rec_repub = rec_on;
        rec_repub.sequence = 3;
        dir_pin.observe_at(
            PipelineFact {
                order: DocOrder {
                    timestamp_us: 300,
                    content_hash: [3; 32],
                },
                record: rec_repub,
            },
            Some(300),
        );
        assert!(
            !dir_pin.pin_authorized(&pin, |_| false),
            "pin must stay permanently revoked after intermediate withdrawal"
        );
        dir_pin.release_pin([0x42; 32]);

        // P2-1: Projected-out peer above lowest-512 returns false without mutating directory!
        let mut dir_full = PipelineDirectory::default();
        for idx in 0..MAX_PIPELINE_DIRECTORY_ENTRIES {
            let mut rec = sample_record(0, ContactRole::Partial(1), true, false);
            rec.peer[0] = (idx >> 8) as u8;
            rec.peer[1] = (idx & 0xff) as u8;
            assert!(dir_full.observe_at(
                PipelineFact {
                    order: DocOrder {
                        timestamp_us: 100,
                        content_hash: [idx as u8; 32],
                    },
                    record: rec,
                },
                Some(100),
            ));
        }
        let high_rec = sample_record(0xff, ContactRole::Partial(1), true, false);
        assert!(!dir_full.observe_at(
            PipelineFact {
                order: DocOrder {
                    timestamp_us: 200,
                    content_hash: [99; 32],
                },
                record: high_rec,
            },
            Some(200),
        ));
        assert_eq!(dir_full.len(), MAX_PIPELINE_DIRECTORY_ENTRIES);

        // P0-5: observe_at_with_invalidated returns revoked peer & acquire_pin_eligible enforces matches_run!
        let mut dir_inv = PipelineDirectory::default();
        let r1 = sample_record(0x22, ContactRole::Partial(1), true, false);
        let (chg, inv) = dir_inv.observe_at_with_invalidated(
            PipelineFact {
                order: DocOrder {
                    timestamp_us: 100,
                    content_hash: [1; 32],
                },
                record: r1.clone(),
            },
            Some(100),
        );
        assert!(chg && inv.is_empty());
        // Mismatched run_id must be rejected atomically!
        assert!(
            dir_inv
                .acquire_pin_eligible(
                    r1.peer,
                    [0x99; 32],
                    r1.pipeline_digest,
                    r1.stage_count,
                    r1.limits,
                    150,
                    Some(150),
                    |_| false,
                )
                .is_none()
        );
        let (p_ok, _) = dir_inv
            .acquire_pin_eligible(
                r1.peer,
                r1.run_id,
                r1.pipeline_digest,
                r1.stage_count,
                r1.limits,
                150,
                Some(150),
                |_| false,
            )
            .unwrap();
        let mut r1_off = r1.clone();
        r1_off.sequence = 2;
        r1_off.online = false;
        r1_off.max_window = 0;
        r1_off.max_activation_bytes = 0;
        r1_off.address.clear();
        let (chg2, inv2) = dir_inv.observe_at_with_invalidated(
            PipelineFact {
                order: DocOrder {
                    timestamp_us: 200,
                    content_hash: [2; 32],
                },
                record: r1_off,
            },
            Some(200),
        );
        assert!(chg2 && inv2 == vec![r1.peer]);
        assert!(!dir_inv.pin_authorized(&p_ok, |_| false));
        dir_inv.release_pin(r1.peer);
        Ok(())
    }

    /// Scenario: Rank healthy, choked, and graylisted `Partial(1)` and `Full` pipeline routes
    /// through `PipelineDirectory::route_candidates_scored`, boosting one healthy peer's positive
    /// score to `good = 32` while choking another via SENTINEL rejection and graylisting a third.
    /// Guarantees: Positive local score NEVER alters healthy `route_rank_hash` load-spreading
    /// order (preventing herd stampeding), graylisted peers are excluded, and a post-cooldown
    /// choked peer is probed within its class strictly on the 8th discretionary choice (ADR 012 §5, P1-2).
    #[test]
    fn scored_route_candidates_preserve_healthy_rank_hash_and_probe_within_class() -> Result<()> {
        use super::super::peer_score::{PeerScoreTable, ScoreKey, ScoreOutcome, ServiceKind};

        let limits = RoundLimits::new(Duration::from_secs(10))?;
        let mut dir = PipelineDirectory::default();
        let make_rec = |peer_byte: u8, role: ContactRole| {
            let rec = PipelineRecordV1 {
                version: 1,
                peer: [peer_byte; 32],
                incarnation: 1,
                sequence: 1,
                run_id: [0x11; 32],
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
            };
            PipelineFact {
                order: DocOrder {
                    timestamp_us: 100,
                    content_hash: [peer_byte; 32],
                },
                record: rec,
            }
        };

        dir.observe_at(make_rec(1, ContactRole::Partial(1)), Some(100));
        dir.observe_at(make_rec(2, ContactRole::Partial(1)), Some(100));
        dir.observe_at(make_rec(3, ContactRole::Partial(1)), Some(100));
        dir.observe_at(make_rec(4, ContactRole::Partial(1)), Some(100));
        dir.observe_at(make_rec(9, ContactRole::Full), Some(100));

        let mut scores = PeerScoreTable::new();
        let t0 = Duration::from_secs(10);
        // Boost peer 1 to max positive score; peer 2 stays neutral (0); peer 3 choked; peer 4 graylisted.
        for i in 0..20 {
            scores.record(
                ScoreKey {
                    run_id: [0x11; 32],
                    stage_id: 1,
                    peer: [1; 32],
                    service: ServiceKind::PipelineEdge,
                },
                ScoreOutcome::Success,
                t0 + Duration::from_secs(i),
            );
        }
        scores.record(
            ScoreKey {
                run_id: [0x11; 32],
                stage_id: 1,
                peer: [3; 32],
                service: ServiceKind::PipelineEdge,
            },
            ScoreOutcome::SentinelRejection,
            t0,
        );
        scores.record(
            ScoreKey {
                run_id: [0x11; 32],
                stage_id: 1,
                peer: [4; 32],
                service: ServiceKind::PipelineEdge,
            },
            ScoreOutcome::ProtocolViolation,
            t0,
        );

        let now = t0 + Duration::from_secs(30); // past 2s strike cooldown on peer 3
        let cooldowns = RouteCooldownTable::default();
        let excluded = BTreeSet::new();

        // Across 1..=7 discretionary calls: peer 3 (choked) and peer 4 (graylisted) are excluded,
        // and the relative order of peer 1 vs peer 2 MUST match unscored `route_rank_hash`!
        let mut saw_p2_first = false;
        for att in 1..=7u64 {
            let att_bytes = att.to_le_bytes();
            let unscored = dir.route_candidates(
                [0x11; 32],
                [0x22; 32],
                2,
                limits,
                1,
                [0xFF; 32],
                &att_bytes,
                150,
                Some(150),
                |_| false,
                &excluded,
                &cooldowns,
                now,
                |_| 0,
            );
            let scored = dir.route_candidates_scored(
                [0x11; 32],
                [0x22; 32],
                2,
                limits,
                1,
                [0xFF; 32],
                &att_bytes,
                150,
                Some(150),
                |_| false,
                &excluded,
                &cooldowns,
                now,
                |_| 0,
                &mut scores,
            );
            let ids: Vec<u8> = scored.iter().map(|f| f.record.peer[0]).collect();
            assert!(!ids.contains(&3) && !ids.contains(&4));
            assert_eq!(ids.last(), Some(&9)); // Full fallback strictly after Partials
            let unscored_healthy: Vec<u8> = unscored
                .iter()
                .map(|f| f.record.peer[0])
                .filter(|&p| p == 1 || p == 2)
                .collect();
            assert_eq!(&ids[..2], &unscored_healthy[..]);
            if ids[0] == 2 {
                saw_p2_first = true;
            }
        }
        assert!(
            saw_p2_first,
            "neutral peer 2 must still outrank high-good peer 1 when route_rank_hash selects it"
        );

        // 8th discretionary call substitutes choked peer 3 IN-PLACE within Partial class
        // (preserving exact 2-Partial + 1-Full class budgets, never graylisted peer 4)!
        let probe_res = dir.route_candidates_scored(
            [0x11; 32],
            [0x22; 32],
            2,
            limits,
            1,
            [0xFF; 32],
            &8u64.to_le_bytes(),
            150,
            Some(150),
            |_| false,
            &excluded,
            &cooldowns,
            now,
            |_| 0,
            &mut scores,
        );
        assert_eq!(
            probe_res.len(),
            3,
            "class budgets (2 Partial + 1 Full) preserved"
        );
        assert_eq!(probe_res[0].record.peer[0], 3);
        assert_eq!(probe_res[2].record.peer[0], 9);
        assert!(!probe_res.iter().any(|f| f.record.peer[0] == 4));

        // P1-12 edge case A: Healthy Full + choked Partial ONLY -> must NOT create a Partial
        // choice where no healthy Partial exists!
        let mut dir_full_only = PipelineDirectory::default();
        dir_full_only.observe_at(make_rec(3, ContactRole::Partial(1)), Some(100));
        dir_full_only.observe_at(make_rec(9, ContactRole::Full), Some(100));
        let mut s2 = PeerScoreTable::new();
        s2.record(
            ScoreKey {
                run_id: [0x11; 32],
                stage_id: 1,
                peer: [3; 32],
                service: ServiceKind::PipelineEdge,
            },
            ScoreOutcome::SentinelRejection,
            t0,
        );
        for c in 1..=8u64 {
            let plan = dir_full_only.route_candidates_scored_plan(
                [0x11; 32],
                [0x22; 32],
                2,
                limits,
                1,
                [0xFF; 32],
                &c.to_le_bytes(),
                150,
                Some(150),
                |_| false,
                &excluded,
                &cooldowns,
                now,
                |_| 0,
                true,
                None,
                &mut s2,
            );
            assert_eq!(plan.candidates.len(), 1);
            assert_eq!(plan.candidates[0].record.peer[0], 9);
            assert_eq!(plan.probe_peer, None);
        }

        // P1-12 edge case B: Healthy Partial + choked Full ONLY -> must NOT add a Full probe!
        let mut dir_part_only = PipelineDirectory::default();
        dir_part_only.observe_at(make_rec(1, ContactRole::Partial(1)), Some(100));
        dir_part_only.observe_at(make_rec(9, ContactRole::Full), Some(100));
        let mut s3 = PeerScoreTable::new();
        s3.record(
            ScoreKey {
                run_id: [0x11; 32],
                stage_id: 1,
                peer: [9; 32],
                service: ServiceKind::PipelineEdge,
            },
            ScoreOutcome::SentinelRejection,
            t0,
        );
        for c in 1..=8u64 {
            let plan = dir_part_only.route_candidates_scored_plan(
                [0x11; 32],
                [0x22; 32],
                2,
                limits,
                1,
                [0xFF; 32],
                &c.to_le_bytes(),
                150,
                Some(150),
                |_| false,
                &excluded,
                &cooldowns,
                now,
                |_| 0,
                true,
                None,
                &mut s3,
            );
            assert_eq!(plan.candidates.len(), 1);
            assert_eq!(plan.candidates[0].record.peer[0], 1);
            assert_eq!(plan.probe_peer, None);
        }

        // P1-13: `route_candidates_scored_plan` defers `last_probed` until caller calls `mark_tried`!
        let mut dir_probe = PipelineDirectory::default();
        dir_probe.observe_at(make_rec(1, ContactRole::Partial(1)), Some(100));
        dir_probe.observe_at(make_rec(3, ContactRole::Partial(1)), Some(100));
        let mut s4 = PeerScoreTable::new();
        let k3 = ScoreKey {
            run_id: [0x11; 32],
            stage_id: 1,
            peer: [3; 32],
            service: ServiceKind::PipelineEdge,
        };
        s4.record(k3, ScoreOutcome::SentinelRejection, t0);
        for c in 1..=8u64 {
            let plan = dir_probe.route_candidates_scored_plan(
                [0x11; 32],
                [0x22; 32],
                2,
                limits,
                1,
                [0xFF; 32],
                &c.to_le_bytes(),
                150,
                Some(150),
                |_| false,
                &excluded,
                &cooldowns,
                now,
                |_| 0,
                false,
                Some([3; 32]),
                &mut s4,
            );
            if c == 8 {
                assert_eq!(plan.probe_peer, Some([3; 32]));
                assert_eq!(plan.candidates.len(), 1);
                assert_eq!(plan.candidates[0].record.peer[0], 3);
                assert_eq!(
                    s4.entry_at(k3, now).unwrap().last_probed,
                    None,
                    "last_probed must stay None until transport actually dials"
                );
            }
        }
        Ok(())
    }
}
