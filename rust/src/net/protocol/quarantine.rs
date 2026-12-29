//! Pure Sans-I/O bounded G-Set CRDT for quorum-based training document quarantine
//! replicated over `iroh-docs` (`quarantine/<corpus>/<shard>/<row>`, ADR 011 §10.3–§11.2).
//!
//! Uses deterministic canonical bounded projection (`project_bounded(union(facts))`):
//! - Retain the lowest [`MAX_QUARANTINE_CORPORA`] (8) corpus IDs by canonical byte order,
//! - Retain the lowest [`MAX_QUARANTINE_ROWS_PER_CORPUS`] (1,024) coordinates per corpus,
//! - Retain the lowest [`MAX_QUARANTINE_VOTERS_PER_ROW`] (16) voter `PeerId`s per coordinate,
//!
//! so `observe` and `merge` are strictly associative, commutative, and idempotent regardless
//! of message delivery order, partitions, or replays.
//!
//! Banned and self-authored votes are filtered lazily at query time (`effective_rows`) so
//! bans arriving before or after document votes converge to identical exclusion sets.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, ensure};

use super::PeerId;
use crate::data::{CorpusId, DocumentCoordinate};

/// Maximum distinct corpus identities retained in one materialized [`QuarantineTable`].
pub const MAX_QUARANTINE_CORPORA: usize = 8;
/// Maximum candidate document coordinates retained per corpus.
pub const MAX_QUARANTINE_ROWS_PER_CORPUS: usize = 1_024;
/// Maximum distinct voter `PeerId`s retained per document coordinate.
pub const MAX_QUARANTINE_VOTERS_PER_ROW: usize = 16;
/// Maximum active remote document exclusions applied to a local training stream.
pub const MAX_ACTIVE_REMOTE_EXCLUSIONS: usize = 1_024;
/// Exact canonical byte length of a `QuarantineVoteV1` postcard payload (`1 + 32 + 32 + 8 + 8`).
pub const QUARANTINE_ENTRY_BYTES: usize = 81;
/// Maximum canonical byte length of `quarantine/<64-hex>/<u64>/<u64>`.
pub const MAX_QUARANTINE_KEY_BYTES: usize = 117;

/// Validated configuration for local and organization-wide document quarantine (ADR 011 §10, §13.2).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct QuarantineConfig {
    /// Enable immediate local exclusion of suspect documents on guarded rejections.
    pub local_enabled: bool,
    /// Opt-in publication of authenticated `quarantine/` votes to `iroh-docs` for attributable rows.
    pub publish: bool,
    /// Distinct non-self, non-banned remote voters required (`0` disables remote application, else `2..=16`).
    pub quarantine_quorum: usize,
    /// Maximum locally excluded rows per corpus (`1..=65_536`, default `4_096`).
    pub max_local_rows: usize,
    /// Maximum applied remote exclusions (`1..=1_024`, default `1_024`).
    pub max_remote_rows: usize,
    /// Maximum fraction of observed usable training rows remote exclusions may cover (`(0, 0.05]`, default `0.01`).
    pub max_fraction: f64,
}

impl Default for QuarantineConfig {
    fn default() -> Self {
        Self {
            local_enabled: true,
            publish: false,
            quarantine_quorum: 0,
            max_local_rows: 4_096,
            max_remote_rows: MAX_ACTIVE_REMOTE_EXCLUSIONS,
            max_fraction: 0.01,
        }
    }
}

impl QuarantineConfig {
    /// Validates quarantine bounds before startup.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.quarantine_quorum == 0 || (2..=16).contains(&self.quarantine_quorum),
            "quarantine.quarantine_quorum {} must be 0 (disabled) or 2..=16",
            self.quarantine_quorum
        );
        ensure!(
            (1..=65_536).contains(&self.max_local_rows),
            "quarantine.max_local_rows {} must be in 1..=65_536",
            self.max_local_rows
        );
        ensure!(
            (1..=MAX_ACTIVE_REMOTE_EXCLUSIONS).contains(&self.max_remote_rows),
            "quarantine.max_remote_rows {} must be in 1..={MAX_ACTIVE_REMOTE_EXCLUSIONS}",
            self.max_remote_rows
        );
        ensure!(
            self.max_fraction.is_finite() && self.max_fraction > 0.0 && self.max_fraction <= 0.05,
            "quarantine.max_fraction {} must be in (0, 0.05]",
            self.max_fraction
        );
        Ok(())
    }
}

/// Authenticated grow-only vote accusing one physical document coordinate in a corpus.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QuarantineVote {
    /// Authenticated author `PeerId` that signed this `iroh-docs` entry.
    pub voter: PeerId,
    /// Content-addressed corpus digest (`agora-corpus-v2`).
    pub corpus_id: CorpusId,
    /// Zero-based shard index in sorted file order.
    pub shard_idx: u64,
    /// Zero-based physical row within `shard_idx`.
    pub physical_row: u64,
}

impl QuarantineVote {
    /// Returns the shard-local coordinate `(shard_idx, physical_row)`.
    pub const fn coordinate(self) -> DocumentCoordinate {
        DocumentCoordinate {
            shard_idx: self.shard_idx,
            physical_row: self.physical_row,
        }
    }
}

/// Result of folding one [`QuarantineVote`] into [`QuarantineTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuarantineUpdate {
    /// `true` iff the materialized projection changed.
    pub changed: bool,
    /// `true` iff any corpus, row, or voter ceiling evicted or dropped an entry.
    pub saturated: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct CorpusVotes {
    rows: BTreeMap<DocumentCoordinate, BTreeSet<PeerId>>,
}

/// Pure Sans-I/O bounded deterministic G-Set projection of authenticated document quarantine votes.
#[derive(Clone, Debug, Default)]
pub struct QuarantineTable {
    corpora: BTreeMap<CorpusId, CorpusVotes>,
    dropped_or_evicted: u64,
}

impl PartialEq for QuarantineTable {
    /// Logical CRDT equality compares ONLY the canonical bounded vote projection, never
    /// local operational eviction counters (ADR 011 P2-02).
    fn eq(&self, other: &Self) -> bool {
        self.corpora == other.corpora
    }
}

impl Eq for QuarantineTable {}

impl QuarantineTable {
    /// Constructs an empty projection.
    pub fn new() -> Self {
        Self::default()
    }

    /// Folds one verified [`QuarantineVote`] into the canonical bounded projection.
    ///
    /// Deterministic retention (lowest keys win) guarantees `observe` and `merge` are
    /// associative, commutative, and idempotent even at capacity!
    pub fn observe(&mut self, vote: QuarantineVote) -> QuarantineUpdate {
        let mut saturated = false;

        // 1. Bounded corpus selection (lowest 8 canonical CorpusIds).
        if !self.corpora.contains_key(&vote.corpus_id) {
            if self.corpora.len() >= MAX_QUARANTINE_CORPORA {
                let max_corpus = *self.corpora.keys().next_back().unwrap();
                if vote.corpus_id >= max_corpus {
                    self.dropped_or_evicted = self.dropped_or_evicted.saturating_add(1);
                    return QuarantineUpdate {
                        changed: false,
                        saturated: true,
                    };
                }
                self.corpora.remove(&max_corpus);
                self.dropped_or_evicted = self.dropped_or_evicted.saturating_add(1);
                saturated = true;
            }
            self.corpora.insert(vote.corpus_id, CorpusVotes::default());
        }

        let corpus = self.corpora.get_mut(&vote.corpus_id).unwrap();
        let coord = vote.coordinate();

        // 2. Bounded row selection (lowest 1,024 canonical coordinates per corpus).
        if !corpus.rows.contains_key(&coord) {
            if corpus.rows.len() >= MAX_QUARANTINE_ROWS_PER_CORPUS {
                let max_coord = *corpus.rows.keys().next_back().unwrap();
                if coord >= max_coord {
                    self.dropped_or_evicted = self.dropped_or_evicted.saturating_add(1);
                    return QuarantineUpdate {
                        changed: false,
                        saturated: true,
                    };
                }
                corpus.rows.remove(&max_coord);
                self.dropped_or_evicted = self.dropped_or_evicted.saturating_add(1);
                saturated = true;
            }
            corpus.rows.insert(coord, BTreeSet::new());
        }

        let voters = corpus.rows.get_mut(&coord).unwrap();
        if voters.contains(&vote.voter) {
            return QuarantineUpdate {
                changed: false,
                saturated,
            };
        }

        // 3. Bounded voter selection (lowest 16 canonical PeerIds per row).
        if voters.len() >= MAX_QUARANTINE_VOTERS_PER_ROW {
            let max_voter = *voters.iter().next_back().unwrap();
            if vote.voter >= max_voter {
                self.dropped_or_evicted = self.dropped_or_evicted.saturating_add(1);
                return QuarantineUpdate {
                    changed: false,
                    saturated: true,
                };
            }
            voters.remove(&max_voter);
            self.dropped_or_evicted = self.dropped_or_evicted.saturating_add(1);
            saturated = true;
        }
        voters.insert(vote.voter);

        QuarantineUpdate {
            changed: true,
            saturated,
        }
    }

    /// Merges every projected vote from `other` into `self` (associative, commutative, idempotent).
    pub fn merge(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (&corpus_id, cv) in &other.corpora {
            for (&coord, voters) in &cv.rows {
                for &voter in voters {
                    let u = self.observe(QuarantineVote {
                        voter,
                        corpus_id,
                        shard_idx: coord.shard_idx,
                        physical_row: coord.physical_row,
                    });
                    changed |= u.changed;
                }
            }
        }
        changed
    }

    /// Returns the total number of retained distinct votes (including self) for `(corpus, coord)`.
    pub fn retained_vote_count(&self, corpus: CorpusId, coord: DocumentCoordinate) -> usize {
        self.corpora
            .get(&corpus)
            .and_then(|c| c.rows.get(&coord))
            .map_or(0, BTreeSet::len)
    }

    /// Returns the count of eligible (non-self, non-banned) retained votes for `(corpus, coord)`.
    pub fn eligible_vote_count(
        &self,
        corpus: CorpusId,
        coord: DocumentCoordinate,
        local: PeerId,
        is_banned: impl Fn(&PeerId) -> bool,
    ) -> usize {
        self.corpora
            .get(&corpus)
            .and_then(|c| c.rows.get(&coord))
            .map_or(0, |voters| {
                voters
                    .iter()
                    .filter(|&&v| v != local && !is_banned(&v))
                    .count()
            })
    }

    /// Computes the deterministic sorted list of remote-quarantined coordinates for `corpus`,
    /// excluding self-authored and banned voters lazily and bounding output to `limit` (ADR 011 §10.4).
    pub fn effective_rows(
        &self,
        corpus: CorpusId,
        local: PeerId,
        quorum: usize,
        is_banned: impl Fn(&PeerId) -> bool,
        limit: usize,
    ) -> Vec<DocumentCoordinate> {
        if quorum == 0 || limit == 0 {
            return Vec::new();
        }
        let Some(cv) = self.corpora.get(&corpus) else {
            return Vec::new();
        };
        let cap = limit.min(MAX_ACTIVE_REMOTE_EXCLUSIONS);
        let mut out = Vec::new();
        for (&coord, voters) in &cv.rows {
            let eligible = voters
                .iter()
                .filter(|&&v| v != local && !is_banned(&v))
                .count();
            if eligible >= quorum {
                out.push(coord);
                if out.len() >= cap {
                    break;
                }
            }
        }
        out
    }

    /// Computes the anti-starvation remote exclusion cap `remote_limit` (ADR 011 §10.6).
    ///
    /// Guarantees remote votes can never consume more than `max_fraction` of observed usable
    /// documents `U` or leave fewer than 1 usable document after local exclusions `L`.
    pub fn compute_remote_limit(
        cfg: &QuarantineConfig,
        physical_training_rows: u64,
        observed_nonempty_docs: u64,
        local_excluded: usize,
    ) -> usize {
        if cfg.quarantine_quorum == 0 {
            return 0;
        }
        let frac_p = ((physical_training_rows as f64) * cfg.max_fraction).floor() as u64;
        let frac_u = ((observed_nonempty_docs as f64) * cfg.max_fraction).floor() as u64;
        let headroom =
            observed_nonempty_docs.saturating_sub((local_excluded as u64).saturating_add(1));
        let min_u64 = (cfg.max_remote_rows as u64)
            .min(MAX_ACTIVE_REMOTE_EXCLUSIONS as u64)
            .min(frac_p)
            .min(frac_u)
            .min(headroom);
        usize::try_from(min_u64).unwrap_or(MAX_ACTIVE_REMOTE_EXCLUSIONS)
    }

    /// Total retained votes across all corpora.
    pub fn total_votes(&self) -> usize {
        self.corpora
            .values()
            .map(|c| c.rows.values().map(BTreeSet::len).sum::<usize>())
            .sum()
    }

    /// Count of votes dropped or displaced due to projection capacity ceilings.
    pub fn dropped_or_evicted(&self) -> u64 {
        self.dropped_or_evicted
    }

    /// Returns `true` if any ceiling has caused drops or evictions.
    pub fn is_saturated(&self) -> bool {
        self.dropped_or_evicted > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scenario: Deliver verified quarantine votes across reversed/permuted orders, duplicates,
    /// partitions, saturation beyond corpus/row/voter limits, and late voter bans.
    /// Guarantees: Bounded projection merge is associative, commutative, and idempotent matching
    /// a canonical oracle; self and banned votes are excluded lazily; sparse-corpus protection
    /// prevents remote votes from consuming every usable training document.
    #[test]
    fn quarantine_crdt_laws_lazy_ban_saturation_and_sparse_cap() {
        let c1 = [0x11u8; 32];
        let c2 = [0x22u8; 32];
        let me = [0x01u8; 32];
        let p2 = [0x02u8; 32];
        let p3 = [0x03u8; 32];
        let p4 = [0x04u8; 32];

        let votes = vec![
            QuarantineVote {
                voter: me,
                corpus_id: c1,
                shard_idx: 0,
                physical_row: 10,
            },
            QuarantineVote {
                voter: p2,
                corpus_id: c1,
                shard_idx: 0,
                physical_row: 10,
            },
            QuarantineVote {
                voter: p3,
                corpus_id: c1,
                shard_idx: 0,
                physical_row: 10,
            },
            QuarantineVote {
                voter: p2,
                corpus_id: c1,
                shard_idx: 1,
                physical_row: 10,
            },
            QuarantineVote {
                voter: p3,
                corpus_id: c2,
                shard_idx: 0,
                physical_row: 10,
            },
            QuarantineVote {
                voter: p4,
                corpus_id: c1,
                shard_idx: 0,
                physical_row: 10,
            },
        ];

        let mut a = QuarantineTable::new();
        for &v in &votes {
            a.observe(v);
        }
        let mut b = QuarantineTable::new();
        for &v in votes.iter().rev() {
            b.observe(v);
            b.observe(v); // duplicate idempotence
        }
        assert_eq!(a, b);
        assert!(!a.merge(&b));

        // Self vote (`me`) excluded; p2, p3, p4 count -> 3 eligible votes on (c1, shard 0, row 10).
        let coord = DocumentCoordinate {
            shard_idx: 0,
            physical_row: 10,
        };
        assert_eq!(a.eligible_vote_count(c1, coord, me, |_| false), 3);
        assert_eq!(a.effective_rows(c1, me, 2, |_| false, 100), vec![coord]);
        // Shard 1 row 10 only has 1 vote -> not quarantined; c2 isolated from c1!
        assert!(a.effective_rows(c2, me, 2, |_| false, 100).is_empty());

        // Banning p2 and p3 drops eligible count from 3 -> 1 (< quorum 2) lazily!
        let banned = |p: &PeerId| *p == p2 || *p == p3;
        assert_eq!(a.eligible_vote_count(c1, coord, me, banned), 1);
        assert!(a.effective_rows(c1, me, 2, banned, 100).is_empty());

        // Saturation determinism: feed 12 corpora & 24 voters in forward vs reverse order -> IDENTICAL!
        let mut fwd = QuarantineTable::new();
        let mut rev = QuarantineTable::new();
        let mut flood = Vec::new();
        for ci in 0u8..12 {
            let cid = [ci; 32];
            for vi in 0u8..24 {
                flood.push(QuarantineVote {
                    voter: [vi; 32],
                    corpus_id: cid,
                    shard_idx: 0,
                    physical_row: 1,
                });
            }
        }
        for &v in &flood {
            fwd.observe(v);
        }
        for &v in flood.iter().rev() {
            rev.observe(v);
        }
        assert_eq!(fwd.corpora, rev.corpora);
        assert_eq!(fwd.corpora.len(), MAX_QUARANTINE_CORPORA);
        assert!(fwd.is_saturated());

        // Sparse-corpus anti-starvation cap: 10,000 physical rows but only 50 usable docs -> max 0 (floor(0.5))!
        let cfg = QuarantineConfig {
            quarantine_quorum: 2,
            max_fraction: 0.01,
            ..Default::default()
        };
        assert_eq!(
            QuarantineTable::compute_remote_limit(&cfg, 10_000, 50, 0),
            0
        );
        // 500 usable docs, 0.01 fraction -> 5 remote exclusions allowed.
        assert_eq!(
            QuarantineTable::compute_remote_limit(&cfg, 10_000, 500, 0),
            5
        );
        // 100 usable docs, 99 local exclusions -> headroom = 0 (never eliminates last usable doc!).
        assert_eq!(
            QuarantineTable::compute_remote_limit(&cfg, 10_000, 100, 99),
            0
        );
    }

    /// Scenario: Saturate two `QuarantineTable` replicas with identical accepted votes while
    /// delivering different counts of redundant overflow votes that get rejected/evicted.
    /// Guarantees: CRDT state equality (`PartialEq`/`Eq`) compares only retained `corpora` and
    /// ignores diagnostic `dropped_or_evicted` counters so replicas stay equal after merge (P2-02).
    #[test]
    fn crdt_equality_ignores_dropped_or_evicted_saturation_counters() {
        let corpus = [0x44u8; 32];
        let mut a = QuarantineTable::default();
        let mut b = QuarantineTable::default();

        // Fill table up to MAX_QUARANTINE_ROWS_PER_CORPUS with identical retained docs.
        for row in 0..(MAX_QUARANTINE_ROWS_PER_CORPUS as u64) {
            let v = QuarantineVote {
                voter: [1u8; 32],
                corpus_id: corpus,
                shard_idx: 0,
                physical_row: row,
            };
            a.observe(v);
            b.observe(v);
        }
        // Deliver 10 overflow votes to `a`, and 30 different overflow votes to `b`.
        for extra in 0..10u64 {
            a.observe(QuarantineVote {
                voter: [2u8; 32],
                corpus_id: corpus,
                shard_idx: 0,
                physical_row: 100_000 + extra,
            });
        }
        for extra in 0..30u64 {
            b.observe(QuarantineVote {
                voter: [3u8; 32],
                corpus_id: corpus,
                shard_idx: 0,
                physical_row: 200_000 + extra,
            });
        }
        assert_ne!(a.dropped_or_evicted(), b.dropped_or_evicted());
        assert_eq!(a, b);
        assert_eq!(
            a.effective_rows(corpus, [0xFF; 32], 1, |_| false, 64),
            b.effective_rows(corpus, [0xFF; 32], 1, |_| false, 64)
        );
    }
}
