//! Pure Sans-I/O `observer/<peer>` directory CRDT replicated over `iroh-docs`.
//!
//! Each Observer (or checkpoint-serving peer) publishes at most one entry under
//! `observer/<64-hex-peer-id>`. Ordering uses authenticated `iroh-docs` metadata
//! (`DocOrder = (timestamp_us, content_hash)` matching `Record::cmp`), and
//! retention uses a deterministic lowest-512 peer-ID projection so merges are
//! strictly commutative, associative, and idempotent.

use std::collections::BTreeMap;

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Deserializer, Serialize, de};

use super::{PeerId, RunId};
use crate::models::spec::{Digest, ImageStamp, StageStamp};

/// Maximum serialized postcard byte length for an `observer/<peer>` entry.
pub const MAX_OBSERVER_ENTRY_BYTES: usize = 16_384;
/// Maximum canonical ASCII `EndpointTicket` byte length embedded in an Observer record.
pub const MAX_OBSERVER_TICKET_BYTES: usize = 2_048;
/// Maximum stage count for which per-stage stamps are inlined in [`SnapshotSummary`].
pub const MAX_INLINE_STAMPS: usize = 256;
/// Maximum retained peers in [`ObserverDirectory`] (deterministic lowest-ID projection).
pub const MAX_DIRECTORY_ENTRIES: usize = 512;
/// Discovery freshness window from authenticated docs timestamp (30 seconds).
pub const DIRECTORY_FRESHNESS_US: u64 = 30_000_000;
/// Maximum tolerated future clock skew on docs timestamps (5 seconds).
pub const DIRECTORY_FUTURE_SKEW_US: u64 = 5_000_000;
/// Exact ASCII length of `observer/<64-hex-peer-id>`.
pub const OBSERVER_KEY_LEN: usize = 9 + 64;

fn deserialize_bounded_bytes<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
    struct Visitor;
    impl<'de> de::Visitor<'de> for Visitor {
        type Value = Vec<u8>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded endpoint ticket bytes")
        }
        fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
            if v.len() > MAX_OBSERVER_TICKET_BYTES {
                return Err(E::custom("oversize observer ticket"));
            }
            Ok(v.to_vec())
        }
        fn visit_seq<A: de::SeqAccess<'de>>(self, mut a: A) -> Result<Self::Value, A::Error> {
            if a.size_hint().unwrap_or(0) > MAX_OBSERVER_TICKET_BYTES {
                return Err(de::Error::custom("oversize observer ticket"));
            }
            let mut out = Vec::new();
            while let Some(b) = a.next_element()? {
                if out.len() >= MAX_OBSERVER_TICKET_BYTES {
                    return Err(de::Error::custom("oversize observer ticket"));
                }
                out.push(b);
            }
            Ok(out)
        }
    }
    d.deserialize_bytes(Visitor)
}

fn deserialize_bounded_stamps<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<Vec<StageStamp>, D::Error> {
    struct Visitor;
    impl<'de> de::Visitor<'de> for Visitor {
        type Value = Vec<StageStamp>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded inline stage stamps")
        }
        fn visit_seq<A: de::SeqAccess<'de>>(self, mut a: A) -> Result<Self::Value, A::Error> {
            if a.size_hint().unwrap_or(0) > MAX_INLINE_STAMPS {
                return Err(de::Error::custom("oversize inline stamp list"));
            }
            let mut out = Vec::new();
            while let Some(s) = a.next_element()? {
                if out.len() >= MAX_INLINE_STAMPS {
                    return Err(de::Error::custom("oversize inline stamp list"));
                }
                out.push(s);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Visitor)
}

/// Summary of the currently serveable immutable checkpoint artifact on an Observer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotSummary {
    /// Content-addressed root pin (`BLAKE3("agora-boundary-snapshot-v2" || ...)`).
    pub snapshot_id: Digest,
    /// Owner-wide monotonic version (`>= 1`).
    pub owner_version: u64,
    /// Minimum applied stage round across all `S` stages.
    pub min_round: u64,
    /// Maximum applied stage round across all `S` stages.
    pub max_round: u64,
    /// Canonical [`ImageStamp::digest()`] over all `S` stages.
    pub stamp_digest: Digest,
    /// Complete per-stage stamps when `S <= 256`; empty when `S > 256`.
    #[serde(deserialize_with = "deserialize_bounded_stamps")]
    pub inline: Vec<StageStamp>,
}

/// Authenticated `observer/<peer>` payload stored in the cluster `iroh-docs` namespace.
///
/// Field declaration order is normative for canonical postcard encoding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObserverRecordV1 {
    /// Schema version (must equal `1`).
    pub version: u8,
    /// Originating endpoint identity (must equal docs author and key suffix).
    pub peer: PeerId,
    /// Process incarnation ID (shared with signed stage progress).
    pub incarnation: u64,
    /// Monotonic publication counter starting at `1`.
    pub sequence: u64,
    /// Compatible run digest.
    pub run_id: RunId,
    /// Canonical [`ModelMetadata::digest()`](crate::models::spec::ModelMetadata::digest).
    pub metadata_digest: Digest,
    /// Whole-file SHA-256 of the run's initial full checkpoint.
    pub initial_weights_sha256: Digest,
    /// Canonical [`Pipeline::digest()`](crate::models::pipeline::Pipeline::digest).
    pub pipeline_digest: Digest,
    /// Number of pipeline stages (`>= 1`).
    pub stage_count: u16,
    /// Whether this peer is currently serving a frozen checkpoint artifact.
    pub serving: bool,
    /// Canonical ASCII `EndpointTicket` bytes (`<= 2048`, non-empty iff `serving`).
    #[serde(with = "serde_bytes_bounded")]
    pub address: Vec<u8>,
    /// Currently serveable snapshot summary (`Some` iff `serving`).
    pub snapshot: Option<SnapshotSummary>,
}

mod serde_bytes_bounded {
    use super::deserialize_bounded_bytes;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(val: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(val)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        deserialize_bounded_bytes(d)
    }
}

impl ObserverRecordV1 {
    /// Validates every structural and semantic invariant on this directory record.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.version == 1,
            "unsupported observer record version {}",
            self.version
        );
        ensure!(self.sequence >= 1, "observer sequence must be >= 1");
        ensure!(self.stage_count >= 1, "observer stage_count must be >= 1");
        ensure!(
            self.address.len() <= MAX_OBSERVER_TICKET_BYTES,
            "observer address ticket exceeds limit"
        );
        if self.serving {
            ensure!(!self.address.is_empty(), "serving observer missing address");
            ensure!(
                self.address.is_ascii() && std::str::from_utf8(&self.address).is_ok(),
                "observer address is not valid ASCII"
            );
            let snap = self
                .snapshot
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("serving observer missing snapshot summary"))?;
            ensure!(
                snap.owner_version >= 1 && snap.owner_version < u64::MAX,
                "invalid snapshot owner_version"
            );
            ensure!(
                snap.min_round <= snap.max_round && snap.max_round < u64::MAX,
                "invalid snapshot round range"
            );
            if usize::from(self.stage_count) <= MAX_INLINE_STAMPS {
                ensure!(
                    snap.inline.len() == usize::from(self.stage_count),
                    "inline stamp length {} != stage_count {}",
                    snap.inline.len(),
                    self.stage_count
                );
                let img = ImageStamp {
                    owner_version: snap.owner_version,
                    stages: snap.inline.clone(),
                };
                img.validate(self.stage_count)?;
                ensure!(
                    img.min_round() == snap.min_round && img.max_round() == snap.max_round,
                    "inline stamps disagree with min_round/max_round"
                );
                ensure!(
                    img.digest()? == snap.stamp_digest,
                    "inline stamps disagree with stamp_digest"
                );
            } else {
                ensure!(
                    snap.inline.is_empty(),
                    "inline stamps must be empty when stage_count > {MAX_INLINE_STAMPS}"
                );
            }
        } else {
            ensure!(
                self.address.is_empty() && self.snapshot.is_none(),
                "non-serving observer must have empty address and no snapshot"
            );
        }
        Ok(())
    }
}

/// Builds the canonical 73-byte `iroh-docs` key `observer/<64-hex-peer-id>`.
pub fn observer_key(peer: &PeerId) -> Vec<u8> {
    let mut key = Vec::with_capacity(OBSERVER_KEY_LEN);
    key.extend_from_slice(b"observer/");
    for b in peer {
        key.push(HEX[(b >> 4) as usize]);
        key.push(HEX[(b & 0x0f) as usize]);
    }
    key
}

/// Parses and validates an `observer/<64-hex-peer-id>` key.
pub fn parse_observer_key(key: &[u8]) -> Result<PeerId> {
    ensure!(
        key.len() == OBSERVER_KEY_LEN && key.starts_with(b"observer/"),
        "invalid observer key length or prefix"
    );
    let hex = std::str::from_utf8(&key[9..])?;
    ensure!(
        hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
        "observer key suffix must be lowercase hex"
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
pub fn encode_observer(record: &ObserverRecordV1) -> Result<Vec<u8>> {
    record.validate()?;
    let bytes = postcard::to_allocvec(record)?;
    ensure!(
        bytes.len() <= MAX_OBSERVER_ENTRY_BYTES,
        "observer record exceeds {MAX_OBSERVER_ENTRY_BYTES} bytes"
    );
    Ok(bytes)
}

/// Strictly decodes `bytes`, rejecting trailing data, noncanonical varints, and invalid fields.
pub fn decode_observer(bytes: &[u8]) -> Result<ObserverRecordV1> {
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_OBSERVER_ENTRY_BYTES,
        "observer entry length out of bounds"
    );
    let (record, trailing): (ObserverRecordV1, &[u8]) = postcard::take_from_bytes(bytes)?;
    ensure!(trailing.is_empty(), "trailing bytes in observer entry");
    record.validate()?;
    let canonical = postcard::to_allocvec(&record)?;
    if canonical != bytes {
        bail!("noncanonical postcard encoding in observer entry");
    }
    Ok(record)
}

/// Authenticated `iroh-docs` entry order matching `Record::cmp` (lexicographic max).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DocOrder {
    /// Authenticated `iroh-docs` timestamp in Unix microseconds.
    pub timestamp_us: u64,
    /// Authenticated content hash bytes (tie-breaker for identical timestamps).
    pub content_hash: Digest,
}

/// Verified directory fact combining authenticated document order with its record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObserverFact {
    /// Authenticated `iroh-docs` order key.
    pub order: DocOrder,
    /// Validated observer directory payload.
    pub record: ObserverRecordV1,
}

impl ObserverFact {
    /// Returns `true` if this record is within the discovery freshness window at `now_unix_us`.
    pub fn is_fresh(&self, now_unix_us: u64) -> bool {
        let ts = self.order.timestamp_us;
        if ts > now_unix_us.saturating_add(DIRECTORY_FUTURE_SKEW_US) {
            return false;
        }
        now_unix_us.saturating_sub(ts) <= DIRECTORY_FRESHNESS_US
    }
}

/// Pure Sans-I/O LWW-per-peer directory CRDT with deterministic bounded projection,
/// pinned-author retention, per-peer revocation tracking, and monotonic freshness checks.
///
/// Retains the lowest [`MAX_DIRECTORY_ENTRIES`] peer IDs (plus any explicitly pinned
/// operator peer) after per-key `DocOrder` maximization, ensuring merge is strictly
/// commutative, associative, and idempotent.
#[derive(Clone, Debug, Default)]
pub struct ObserverDirectory {
    entries: BTreeMap<PeerId, ObserverFact>,
    pinned_peer: Option<PeerId>,
    /// Monotonic counter incremented whenever a peer withdraws, changes incarnation/run, or is banned.
    revocations: BTreeMap<PeerId, u64>,
    /// Monotonic local observation time (microseconds since process origin) for each peer's current order.
    first_seen_mono_us: BTreeMap<PeerId, u64>,
}

impl PartialEq for ObserverDirectory {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}

impl Eq for ObserverDirectory {}

impl ObserverDirectory {
    /// Pins one operator-configured trusted Observer peer so it is never evicted by
    /// the [`MAX_DIRECTORY_ENTRIES`] lowest-ID bound (P1.3).
    pub fn set_pinned_peer(&mut self, peer: Option<PeerId>) {
        self.pinned_peer = peer;
    }

    /// Records a ban or explicit revocation event for `peer`, bumping its revocation generation (P0.2).
    pub fn bump_revocation(&mut self, peer: PeerId) {
        let entry = self.revocations.entry(peer).or_insert(0);
        *entry = entry.saturating_add(1);
    }

    /// Returns the current revocation generation for `peer`.
    pub fn revocation_gen(&self, peer: &PeerId) -> u64 {
        self.revocations.get(peer).copied().unwrap_or(0)
    }

    /// Observes one already-verified [`ObserverFact`], returning `true` if state changed.
    pub fn observe(&mut self, verified: ObserverFact) -> bool {
        self.observe_at(verified, None)
    }

    /// Observes one already-verified [`ObserverFact`] with an optional local monotonic timestamp
    /// (microseconds since process origin) for clock-jump-resistant freshness checks (P1.3).
    pub fn observe_at(&mut self, verified: ObserverFact, now_mono_us: Option<u64>) -> bool {
        let peer = verified.record.peer;
        let mut bumped = false;
        let updated = match self.entries.get(&peer) {
            Some(existing) if existing.order >= verified.order => false,
            Some(existing) => {
                // Latch any withdrawal, incarnation restart, or run switch via revocation_gen (P0.2).
                if (existing.record.serving && !verified.record.serving)
                    || existing.record.incarnation != verified.record.incarnation
                    || existing.record.run_id != verified.record.run_id
                {
                    bumped = true;
                }
                self.entries.insert(peer, verified);
                true
            }
            None => {
                self.entries.insert(peer, verified);
                true
            }
        };
        if !updated {
            return false;
        }
        if bumped {
            self.bump_revocation(peer);
        }
        if let Some(mono) = now_mono_us {
            self.first_seen_mono_us.insert(peer, mono);
        }
        let mut evicted_self = false;
        let max_len = MAX_DIRECTORY_ENTRIES
            + usize::from(
                self.pinned_peer
                    .is_some_and(|p| self.entries.contains_key(&p)),
            );
        while self.entries.len() > max_len {
            // Evict highest non-pinned peer ID so pinned peer is always retained.
            let victim = self
                .entries
                .keys()
                .rev()
                .find(|&&k| Some(k) != self.pinned_peer)
                .copied();
            let Some(highest) = victim else { break };
            self.entries.remove(&highest);
            self.first_seen_mono_us.remove(&highest);
            if highest == peer {
                evicted_self = true;
            }
        }
        !evicted_self
    }

    /// Checks whether `peer`'s retained fact is fresh under BOTH wall-clock bounds
    /// (`now_unix_us`) AND monotonic first-observation age (`now_mono_us`, if recorded).
    pub fn is_fresh_at(&self, peer: &PeerId, now_unix_us: u64, now_mono_us: Option<u64>) -> bool {
        let Some(fact) = self.entries.get(peer) else {
            return false;
        };
        if !fact.is_fresh(now_unix_us) {
            return false;
        }
        if let (Some(now_m), Some(&seen_m)) = (now_mono_us, self.first_seen_mono_us.get(peer))
            && now_m.saturating_sub(seen_m) > DIRECTORY_FRESHNESS_US
        {
            return false;
        }
        true
    }

    /// Merges another directory replica into `self`, returning `true` if state changed.
    pub fn merge(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for fact in other.entries.values() {
            if self.observe(fact.clone()) {
                changed = true;
            }
        }
        changed
    }

    /// Looks up the latest retained fact for `peer`.
    pub fn get(&self, peer: &PeerId) -> Option<&ObserverFact> {
        self.entries.get(peer)
    }

    /// Iterates over all retained facts in ascending [`PeerId`] order.
    pub fn all(&self) -> impl Iterator<Item = &ObserverFact> {
        self.entries.values()
    }

    /// Returns all currently serving, fresh, non-banned Observers matching `run`.
    pub fn candidates(
        &self,
        run: RunId,
        now_unix_us: u64,
        banned: impl Fn(&PeerId) -> bool,
    ) -> Vec<&ObserverFact> {
        self.entries
            .values()
            .filter(|f| {
                f.record.run_id == run
                    && f.record.serving
                    && f.is_fresh(now_unix_us)
                    && !banned(&f.record.peer)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_record(peer_byte: u8, seq: u64, serving: bool) -> Result<ObserverRecordV1> {
        let img = ImageStamp {
            owner_version: 5,
            stages: vec![
                StageStamp {
                    stage_id: 0,
                    stage_round: 3,
                    param_version: 4,
                },
                StageStamp {
                    stage_id: 1,
                    stage_round: 2,
                    param_version: 5,
                },
            ],
        };
        Ok(ObserverRecordV1 {
            version: 1,
            peer: [peer_byte; 32],
            incarnation: 99,
            sequence: seq,
            run_id: [1; 32],
            metadata_digest: [2; 32],
            initial_weights_sha256: [3; 32],
            pipeline_digest: [4; 32],
            stage_count: 2,
            serving,
            address: if serving {
                b"endpoint-ticket-ascii".to_vec()
            } else {
                Vec::new()
            },
            snapshot: serving.then_some(SnapshotSummary {
                snapshot_id: [5; 32],
                owner_version: img.owner_version,
                min_round: img.min_round(),
                max_round: img.max_round(),
                stamp_digest: img.digest()?,
                inline: img.stages,
            }),
        })
    }

    #[test]
    fn key_and_canonical_codec_validation() -> Result<()> {
        let peer = [0xab; 32];
        let key = observer_key(&peer);
        assert_eq!(key.len(), OBSERVER_KEY_LEN);
        assert_eq!(parse_observer_key(&key)?, peer);
        assert!(parse_observer_key(b"observer/short").is_err());
        assert!(
            parse_observer_key(
                b"ban/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            )
            .is_err()
        );

        let rec = sample_record(0xab, 1, true)?;
        let encoded = encode_observer(&rec)?;
        assert_eq!(decode_observer(&encoded)?, rec);

        // Trailing byte rejected.
        let mut with_trail = encoded.clone();
        with_trail.push(0);
        assert!(decode_observer(&with_trail).is_err());

        // Offline tombstone roundtrip.
        let off = sample_record(0xab, 2, false)?;
        let off_bytes = encode_observer(&off)?;
        assert_eq!(decode_observer(&off_bytes)?, off);

        // Serving without snapshot or non-serving with snapshot rejected.
        let mut bad = rec.clone();
        bad.snapshot = None;
        assert!(encode_observer(&bad).is_err());
        let mut bad_off = off;
        bad_off.address = b"extra".to_vec();
        assert!(encode_observer(&bad_off).is_err());
        Ok(())
    }

    #[test]
    fn directory_crdt_commutes_and_respects_freshness_and_bound() -> Result<()> {
        let f1 = ObserverFact {
            order: DocOrder {
                timestamp_us: 100_000_000,
                content_hash: [1; 32],
            },
            record: sample_record(1, 1, true)?,
        };
        let f1_tie_win = ObserverFact {
            order: DocOrder {
                timestamp_us: 100_000_000,
                content_hash: [9; 32],
            },
            record: sample_record(1, 2, false)?,
        };
        let f2 = ObserverFact {
            order: DocOrder {
                timestamp_us: 110_000_000,
                content_hash: [2; 32],
            },
            record: sample_record(2, 1, true)?,
        };

        // Permutations produce identical directory state.
        let perms = [
            vec![&f1, &f1_tie_win, &f2],
            vec![&f2, &f1_tie_win, &f1],
            vec![&f1_tie_win, &f2, &f1],
        ];
        let mut results = Vec::new();
        for p in perms {
            let mut d = ObserverDirectory::default();
            for fact in p {
                d.observe((*fact).clone());
            }
            results.push(d);
        }
        assert_eq!(results[0], results[1]);
        assert_eq!(results[1], results[2]);
        // Tie-breaker chose tombstone for peer 1; peer 2 is fresh at 120s, expired at 150s, rejected if >5s future.
        assert!(!results[0].get(&[1; 32]).unwrap().record.serving);
        assert_eq!(
            results[0].candidates([1; 32], 120_000_000, |_| false).len(),
            1
        );
        assert_eq!(
            results[0].candidates([1; 32], 140_000_001, |_| false).len(),
            0
        );
        assert_eq!(
            results[0].candidates([1; 32], 100_000_000, |_| false).len(),
            0
        );
        assert_eq!(
            results[0]
                .candidates([1; 32], 120_000_000, |p| *p == [2; 32])
                .len(),
            0
        );
        Ok(())
    }

    #[test]
    fn pinned_peer_retention_revocation_latch_and_monotonic_freshness() -> Result<()> {
        let mut dir = ObserverDirectory::default();
        let pinned = [0xff; 32];
        dir.set_pinned_peer(Some(pinned));

        let now_unix = 2_000_000_000u64;
        let rec_pinned = sample_record(0xff, 1, true)?;
        assert!(dir.observe_at(
            ObserverFact {
                order: DocOrder {
                    timestamp_us: now_unix,
                    content_hash: [1; 32],
                },
                record: rec_pinned,
            },
            Some(100),
        ));

        // Insert 600 lower-ID peers: pinned [0xff; 32] MUST NOT be evicted (P1.3).
        for i in 0..600u16 {
            let mut id = [0u8; 32];
            id[0..2].copy_from_slice(&i.to_be_bytes());
            let mut r = sample_record(1, 1, true)?;
            r.peer = id;
            dir.observe_at(
                ObserverFact {
                    order: DocOrder {
                        timestamp_us: now_unix,
                        content_hash: [2; 32],
                    },
                    record: r,
                },
                Some(100),
            );
        }
        assert!(
            dir.get(&pinned).is_some(),
            "pinned peer was evicted under bound pressure"
        );

        // Monotonic first-observation age expires unchanged record even if wall clock freezes (P1.3).
        assert!(dir.is_fresh_at(&pinned, now_unix, Some(100 + DIRECTORY_FRESHNESS_US)));
        assert!(!dir.is_fresh_at(&pinned, now_unix, Some(100 + DIRECTORY_FRESHNESS_US + 1)));

        // Withdrawal followed by republication latches revocation_gen monotonically (P0.2).
        let gen0 = dir.revocation_gen(&pinned);
        let withdrawn = sample_record(0xff, 2, false)?;
        assert!(dir.observe_at(
            ObserverFact {
                order: DocOrder {
                    timestamp_us: now_unix + 10,
                    content_hash: [3; 32],
                },
                record: withdrawn,
            },
            Some(200),
        ));
        let gen1 = dir.revocation_gen(&pinned);
        assert!(gen1 > gen0, "withdrawal must bump revocation_gen");
        let republished = sample_record(0xff, 3, true)?;
        assert!(dir.observe_at(
            ObserverFact {
                order: DocOrder {
                    timestamp_us: now_unix + 20,
                    content_hash: [4; 32],
                },
                record: republished,
            },
            Some(300),
        ));
        assert_eq!(dir.revocation_gen(&pinned), gen1);
        Ok(())
    }
}
