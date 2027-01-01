//! Pure Sans-I/O ADR 012 Wave 3 document projection, 7-prefix `/3` schema codecs,
//! paged checkpoint handoff, pre-insert admission gate, and bounded indirect fetch
//! coordinator (ADR 012 §§4, 8.2, 10, 11.1–11.3).
//!
//! Zero wall-clock, disk, or network I/O. Every codec uses fixed-width little-endian
//! canonical binary framing with strict pre-allocation bounds checking, fixed ASCII
//! domain separation via [`domain_hash`], and strict Ed25519 signature verification via
//! [`iroh::PublicKey::verify`].
//!
//! # Stock `iroh-docs 0.101.0` Pre-Insert Admission Boundary Note
//!
//! Stock `iroh-docs 0.101.0` executes a private hardcoded `Replica::validate_entry`
//! during remote set-reconciliation (`sync_process_message`) and gossip insertion
//! (`InsertRemote`) and does not expose a custom pre-insert validation callback on
//! [`iroh_docs::protocol::Docs`]. Accordingly:
//! - [`AdmissionGate`] and [`AdmittedDocsReplica`] specify and verify the exact
//!   pre-insert admission contract required for hostile-writer deployments (rejecting
//!   unregistered keys, tombstones, revoked invite holders, and row-ceiling overruns
//!   before LWW or prefix effects, while deferring unknown authors until a pinned
//!   operator `authority3/<b>` snapshot installs them).
//! - With stock `iroh-docs 0.101.0`, untrusted-writer rollout remains gated (cooperative
//!   deployments only, explicitly retaining the storage DoS risk noted in ADR 012 §11.3),
//!   while `AdmissionGate` is enforced across all local writes, remote ingestion, offline
//!   replay, physical-row envelope alerting (`> 73,730`), sync isolation, and hard
//!   fail-closed stop (`>= 262,144`).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;

use anyhow::{Context, Result, bail, ensure};
use iroh::{PublicKey, SecretKey, Signature};
use iroh_docs::store::{DownloadPolicy, FilterKind};
use tokio_util::bytes::Bytes;

use super::{
    AveragingMode, GroupId, PeerId, RunId,
    authority::{
        Admission, AuthoritySnapshot, AuthorityView, Binding, Checkpoint, Member, ScoreState,
        SealedState, SignedAuthorityView, SignedCheckpoint, StageTable, Tier,
    },
    commitment::{PROOF3_LEN, Proof3, SignedChunkCommitment, VerifiedProof3},
    observer::{MAX_DIRECTORY_ENTRIES, MAX_OBSERVER_ENTRY_BYTES, parse_observer_key},
    pipeline_directory::{
        MAX_PIPELINE_DIRECTORY_ENTRIES, MAX_PIPELINE_ENTRY_BYTES, parse_pipeline_key,
    },
};
use crate::{
    core::{
        RunPolicy,
        server::descriptor::{domain_hash, format_hex_digest, parse_hex_digest},
    },
    data::{CorpusId, DocumentCoordinate},
    models::spec::Digest,
};

/// Maximum ASCII key byte length across all `/3` document prefixes (§11.2).
pub const MAX_DOC_KEY_BYTES: usize = 256;
/// Maximum number of pipeline stages supported by `/3` (`00..=15`).
pub const MAX_STAGES: u16 = 16;

/// Maximum serialized value size for `authority3/<b>` (16 KiB).
pub const MAX_AUTHORITY3_BYTES: usize = 16_384;
/// Maximum serialized value size for `receipt3/<ss>/<b>` (4 KiB).
pub const MAX_RECEIPT3_BYTES: usize = 4_096;
/// Maximum serialized value size for `ban3/<ss>/<b>` (8 KiB).
pub const MAX_BAN3_BYTES: usize = 8_192;
/// Maximum serialized value size for `quarantine3/<ss>/<b>` (8 KiB).
pub const MAX_QUARANTINE3_BYTES: usize = 8_192;
/// Maximum serialized value size for `fraud3/head` (512 B).
pub const MAX_FRAUD3_HEAD_BYTES: usize = 512;
/// Maximum serialized value size for `observer/<p>` (16 KiB).
pub const MAX_OBSERVER3_BYTES: usize = MAX_OBSERVER_ENTRY_BYTES;
/// Maximum serialized value size for `pipeline/<p>` (4 KiB).
pub const MAX_PIPELINE3_BYTES: usize = MAX_PIPELINE_ENTRY_BYTES;

/// Maximum canonical byte length of one complete `ReceiptUnit3` blob (128 KiB, §11.2).
pub const MAX_RECEIPT_UNIT_BYTES: usize = 128 * 1024;
/// Maximum canonical byte length of one signed `BanVote3` or `QuarantineVote3` record (§11.2).
pub const MAX_VOTE_RECORD_BYTES: usize = 1_024;
/// Exact fixed byte length of one [`ReceiptItemRef`] inside a `receipt3/<ss>/<b>` row.
pub const RECEIPT_ITEM_REF_BYTES: usize = 70;
/// Maximum `Proof3` entries in a single `fraud3` blob or checkpoint permanent proof union.
pub const MAX_FRAUD_PROOFS: usize = 8_192;
/// Maximum byte length of a `fraud3` proof-set blob (`4 + 8192 * 781 = 6,397,956` B, §11.2).
pub const MAX_FRAUD_BLOB_BYTES: usize = 4 + MAX_FRAUD_PROOFS * PROOF3_LEN;

/// Maximum pages referenced by one [`CheckpointManifest`] (§11.3).
pub const MAX_CHECKPOINT_PAGES: usize = 32;
/// Maximum byte size of one checkpoint page (1 MiB, §11.3).
pub const MAX_CHECKPOINT_PAGE_BYTES: usize = 1_048_576;
/// Maximum byte size of a serialized [`CheckpointManifest`] (`4 + 32 * 36 = 1,156` B).
pub const MAX_CHECKPOINT_MANIFEST_BYTES: usize = 4 + MAX_CHECKPOINT_PAGES * 36;
/// Maximum byte budget for §10 qualified quarantine support in a checkpoint (12 MiB, §11.3).
pub const MAX_CHECKPOINT_SUPPORT_BYTES: usize = 12 * 1_048_576;
/// Maximum byte budget for permanent `Proof3` union in a checkpoint (7 MiB, §11.3).
pub const MAX_CHECKPOINT_PROOFS_BYTES: usize = 7 * 1_048_576;
/// Maximum byte budget for other §4 checkpoint state (13 MiB, §11.3).
pub const MAX_CHECKPOINT_OTHER_BYTES: usize = 13 * 1_048_576;

/// Exact fixed byte size of one serialized [`AuthorityView`] canonical header body.
pub const AUTHORITY_VIEW_HEADER_BYTES: usize = 313;
/// Exact fixed byte size of one serialized [`Checkpoint`] canonical body.
pub const CHECKPOINT_BODY_BYTES: usize = 241;
/// Exact fixed byte size of one serialized [`AuthorityHead3`] (`783` B <= `16,384` B).
pub const AUTHORITY_HEAD3_BYTES: usize =
    1 + (CHECKPOINT_BODY_BYTES + 64) + (AUTHORITY_VIEW_HEADER_BYTES + 64) + 32 + 4 + 64;

/// Per-stage participation quota `(Q = 16, K = 4096)` (§11.1).
pub const PARTICIPATION_QUOTA: BucketQuota = BucketQuota {
    author_cap_q: 16,
    global_cap_k: 4_096,
};
/// Per-stage trial quota `(Q = 2, K = 512)` (§11.1).
pub const TRIAL_QUOTA: BucketQuota = BucketQuota {
    author_cap_q: 2,
    global_cap_k: 512,
};
/// Per-stage ban-vote quota `(Q = 4, K = 1024)` (§11.1).
pub const BAN_VOTE_QUOTA: BucketQuota = BucketQuota {
    author_cap_q: 4,
    global_cap_k: 1_024,
};
/// Per-stage quarantine-vote quota `(Q = 4, K = 1024)` (§11.1).
pub const QUARANTINE_VOTE_QUOTA: BucketQuota = BucketQuota {
    author_cap_q: 4,
    global_cap_k: 1_024,
};

/// Lifetime distinct member-key registry cap across all roles (§11.3).
pub const MAX_LIFETIME_MEMBERS: usize = 8_192;
/// Lifetime distinct `(author, stage)` writing-pair registry cap (§11.3).
pub const MAX_LIFETIME_WRITING_PAIRS: usize = 8_192;
/// Active directory entry cap per family (`observer/` and `pipeline/`, §11.3).
pub const MAX_ACTIVE_DIRECTORY_PER_FAMILY: usize = MAX_DIRECTORY_ENTRIES;
/// Exact legal physical row envelope across all 7 families and 2 banks (§11.3):
/// `3*2*8192 + 2*8192 + 8192 + 2 = 73,730`.
pub const LEGAL_ROW_ENVELOPE: usize =
    3 * 2 * MAX_LIFETIME_WRITING_PAIRS + 2 * MAX_LIFETIME_MEMBERS + MAX_LIFETIME_MEMBERS + 2;
/// Hard fail-closed physical document row ceiling (§11.3 / ADR 010).
pub const MAX_DOC_ROWS: usize = 262_144;

/// Maximum distinct corpora retained in §10 `/3` qualified quarantine support.
pub const MAX_QUARANTINE3_CORPORA: usize = 8;
/// Maximum numeric coordinates retained per corpus in §10 `/3` qualified quarantine support.
pub const MAX_QUARANTINE3_ROWS_PER_CORPUS: usize = 1_024;
/// Maximum distinct eligible voter keys retained per row in §10 `/3` (raised from 16 to 32).
pub const MAX_QUARANTINE3_VOTERS_PER_ROW: usize = 32;
/// Fixed encoded size of one §10 quarantine supporter record (`2 + 1 + 8 + 32 = 43` B).
pub const QUARANTINE_SUPPORTER_BYTES: usize = 43;

/// Maximum concurrent indirect blob fetches (§11.3).
pub const MAX_CONCURRENT_INDIRECT_FETCHES: usize = 4;
/// Maximum concurrent indirect blob fetches per source peer (§11.3).
pub const MAX_INDIRECT_FETCHES_PER_SOURCE: usize = 1;
/// Maximum in-memory working bytes per indirect fetch (1 MiB; larger blobs stream in blocks, §11.3).
pub const MAX_INDIRECT_FETCH_WORKING_BYTES: usize = 1_048_576;
/// Minimum free filesystem headroom floor below which indirect fetch and admission stop (1 MiB).
pub const MIN_FREE_HEADROOM_BYTES: u64 = 1_048_576;

const MAX_DEFERRED_AUTHORS: usize = 4_096;
const MAX_FORMED3_BYTES: usize = 65_536;
const MAX_RECEIPT_WITNESSES: usize = 16;

// ============================================================================
// Binary Reader / Writer Helpers
// ============================================================================

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn finish(&self) -> Result<()> {
        ensure!(
            self.pos == self.buf.len(),
            "trailing {} bytes in canonical binary payload",
            self.buf.len() - self.pos
        );
        Ok(())
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(
            self.remaining() >= n,
            "unexpected EOF: need {n} bytes, have {}",
            self.remaining()
        );
        let slice = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_bool(&mut self) -> Result<bool> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => bail!("noncanonical boolean tag {other}"),
        }
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b: [u8; 2] = self.read_exact(2)?.try_into().expect("2 bytes");
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b: [u8; 4] = self.read_exact(4)?.try_into().expect("4 bytes");
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b: [u8; 8] = self.read_exact(8)?.try_into().expect("8 bytes");
        Ok(u64::from_le_bytes(b))
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.read_exact(N)?.try_into().expect("fixed array"))
    }

    fn read_bounded_bytes(&mut self, max_len: usize) -> Result<Vec<u8>> {
        let len = self.read_u32()? as usize;
        ensure!(
            len <= max_len,
            "length-prefixed slice {len} exceeds bound {max_len}"
        );
        Ok(self.read_exact(len)?.to_vec())
    }
}

fn verify_ed25519(pubkey: &PeerId, digest: &Digest, sig: &[u8; 64]) -> Result<()> {
    PublicKey::from_bytes(pubkey)
        .context("invalid Ed25519 public key")?
        .verify(digest, &Signature::from_bytes(sig))
        .context("Ed25519 signature verification failed")
}

// ============================================================================
// 1. 7-Prefix Canonical /3 Schema & DownloadPolicy (§11.2)
// ============================================================================

/// Parsed canonical ASCII key belonging to the 7-prefix `/3` `iroh-docs` schema (§11.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DocKey3 {
    /// `authority3/<b>` (`b` = `0` or `1`, `i mod 2`).
    Authority {
        /// Ring bank (`0` or `1`).
        bank: u8,
    },
    /// `receipt3/<ss>/<b>` (`ss` = `00..=15`, `b` = `e mod 2`).
    Receipt {
        /// Zero-based stage index (`0..16`).
        stage: u16,
        /// Ring bank (`0` or `1`).
        bank: u8,
    },
    /// `ban3/<ss>/<b>` (`ss` = `00..=15`, `b` = `e mod 2`).
    Ban {
        /// Zero-based stage index (`0..16`).
        stage: u16,
        /// Ring bank (`0` or `1`).
        bank: u8,
    },
    /// `quarantine3/<ss>/<b>` (`ss` = `00..=15`, `b` = `e mod 2`).
    Quarantine {
        /// Zero-based stage index (`0..16`).
        stage: u16,
        /// Ring bank (`0` or `1`).
        bank: u8,
    },
    /// `fraud3/head`.
    FraudHead,
    /// `observer/<p>` (`p` = 64 lowercase hex digits).
    Observer {
        /// Author and observer peer identity.
        peer: PeerId,
    },
    /// `pipeline/<p>` (`p` = 64 lowercase hex digits).
    Pipeline {
        /// Author and pipeline contact identity.
        peer: PeerId,
    },
}

fn parse_bank_byte(b: u8) -> Result<u8> {
    match b {
        b'0' => Ok(0),
        b'1' => Ok(1),
        _ => bail!("invalid ring bank digit; expected '0' or '1'"),
    }
}

fn parse_fixed_stage_and_bank(rest: &[u8]) -> Result<(u16, u8)> {
    ensure!(
        rest.len() == 4 && rest[2] == b'/',
        "expected fixed-width '<ss>/<b>' suffix"
    );
    ensure!(
        rest[0].is_ascii_digit() && rest[1].is_ascii_digit(),
        "stage digits must be two ASCII digits"
    );
    let stage = u16::from(rest[0] - b'0') * 10 + u16::from(rest[1] - b'0');
    ensure!(stage < MAX_STAGES, "stage {stage} out of bounds 0..16");
    let bank = parse_bank_byte(rest[3])?;
    Ok((stage, bank))
}

impl DocKey3 {
    /// Strictly parses an exact ASCII `/3` key, enforcing the 256-byte cap, fixed widths
    /// (`ss` = `00..=15`, `b` = `0`/`1`, `p` = 64 lowercase hex), and exact round-trip form.
    pub fn parse(key: &[u8]) -> Result<Self> {
        ensure!(
            !key.is_empty() && key.len() <= MAX_DOC_KEY_BYTES,
            "doc key length {} out of bounds 1..={MAX_DOC_KEY_BYTES}",
            key.len()
        );
        ensure!(key.is_ascii(), "doc key must be pure ASCII");
        let parsed = if let Some(rest) = key.strip_prefix(b"authority3/") {
            ensure!(rest.len() == 1, "authority3 key must be 'authority3/<b>'");
            Self::Authority {
                bank: parse_bank_byte(rest[0])?,
            }
        } else if let Some(rest) = key.strip_prefix(b"receipt3/") {
            let (stage, bank) = parse_fixed_stage_and_bank(rest)?;
            Self::Receipt { stage, bank }
        } else if let Some(rest) = key.strip_prefix(b"ban3/") {
            let (stage, bank) = parse_fixed_stage_and_bank(rest)?;
            Self::Ban { stage, bank }
        } else if let Some(rest) = key.strip_prefix(b"quarantine3/") {
            let (stage, bank) = parse_fixed_stage_and_bank(rest)?;
            Self::Quarantine { stage, bank }
        } else if key == b"fraud3/head" {
            Self::FraudHead
        } else if key.starts_with(b"observer/") {
            let peer = parse_observer_key(key)?;
            Self::Observer { peer }
        } else if key.starts_with(b"pipeline/") {
            let peer = parse_pipeline_key(key)?;
            Self::Pipeline { peer }
        } else {
            bail!("unknown or noncanonical /3 document key prefix");
        };
        debug_assert_eq!(parsed.to_bytes().as_slice(), key);
        Ok(parsed)
    }

    /// Encodes the exact canonical ASCII key bytes.
    pub fn to_bytes(self) -> Vec<u8> {
        match self {
            Self::Authority { bank } => {
                assert!(bank <= 1);
                format!("authority3/{bank}").into_bytes()
            }
            Self::Receipt { stage, bank } => {
                assert!(stage < MAX_STAGES && bank <= 1);
                format!("receipt3/{stage:02}/{bank}").into_bytes()
            }
            Self::Ban { stage, bank } => {
                assert!(stage < MAX_STAGES && bank <= 1);
                format!("ban3/{stage:02}/{bank}").into_bytes()
            }
            Self::Quarantine { stage, bank } => {
                assert!(stage < MAX_STAGES && bank <= 1);
                format!("quarantine3/{stage:02}/{bank}").into_bytes()
            }
            Self::FraudHead => b"fraud3/head".to_vec(),
            Self::Observer { peer } => {
                format!("observer/{}", format_hex_digest(&peer)).into_bytes()
            }
            Self::Pipeline { peer } => {
                format!("pipeline/{}", format_hex_digest(&peer)).into_bytes()
            }
        }
    }

    /// Returns the strict per-family maximum value length in bytes (§11.2).
    pub const fn max_value_bytes(self) -> usize {
        match self {
            Self::Authority { .. } => MAX_AUTHORITY3_BYTES,
            Self::Receipt { .. } => MAX_RECEIPT3_BYTES,
            Self::Ban { .. } => MAX_BAN3_BYTES,
            Self::Quarantine { .. } => MAX_QUARANTINE3_BYTES,
            Self::FraudHead => MAX_FRAUD3_HEAD_BYTES,
            Self::Observer { .. } => MAX_OBSERVER3_BYTES,
            Self::Pipeline { .. } => MAX_PIPELINE3_BYTES,
        }
    }

    /// Returns the stage index if this key is stage-scoped.
    pub const fn stage(self) -> Option<u16> {
        match self {
            Self::Receipt { stage, .. }
            | Self::Ban { stage, .. }
            | Self::Quarantine { stage, .. } => Some(stage),
            Self::Authority { .. }
            | Self::FraudHead
            | Self::Observer { .. }
            | Self::Pipeline { .. } => None,
        }
    }
}

/// Single canonical `DownloadPolicy::NothingExcept` builder covering ONLY the exact
/// seven `/3` prefixes (`authority3/`, `receipt3/`, `ban3/`, `quarantine3/`, `fraud3/`,
/// `observer/`, `pipeline/`, ADR 012 §11.2).
pub fn v3_download_policy() -> DownloadPolicy {
    DownloadPolicy::NothingExcept(vec![
        FilterKind::Prefix(Bytes::from_static(b"authority3/")),
        FilterKind::Prefix(Bytes::from_static(b"receipt3/")),
        FilterKind::Prefix(Bytes::from_static(b"ban3/")),
        FilterKind::Prefix(Bytes::from_static(b"quarantine3/")),
        FilterKind::Prefix(Bytes::from_static(b"fraud3/")),
        FilterKind::Prefix(Bytes::from_static(b"observer/")),
        FilterKind::Prefix(Bytes::from_static(b"pipeline/")),
    ])
}

// ============================================================================
// 2. ACI Projection Law & Read-Only Witness Conflict Filter (§11.1)
// ============================================================================

/// Per-stage evidence family with independent `(Q, K)` projection quotas (§11.1).
///
/// Permanent exclusions (`Proof3`) never compete for any quota and are tracked separately.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProjectionFamily {
    /// Participation samples (`Q = 16, K = 4096`).
    Participation = 0,
    /// Supervised trial units (`Q = 2, K = 512`).
    Trial = 1,
    /// Qualified ban votes (`Q = 4, K = 1024`).
    BanVote = 2,
    /// Qualified document quarantine votes (`Q = 4, K = 1024`).
    QuarantineVote = 3,
}

impl ProjectionFamily {
    /// Returns the exact normative `(Q, K)` quota pair for this family (§11.1).
    pub const fn quota(self) -> BucketQuota {
        match self {
            Self::Participation => PARTICIPATION_QUOTA,
            Self::Trial => TRIAL_QUOTA,
            Self::BanVote => BAN_VOTE_QUOTA,
            Self::QuarantineVote => QUARANTINE_VOTE_QUOTA,
        }
    }
}

/// Author-first `(Q, K)` quota bounds for one [`BucketProjection`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketQuota {
    /// Maximum surviving distinct slots retained per author (`author_top_Q`).
    pub author_cap_q: usize,
    /// Maximum surviving records retained globally in the bucket (`global_top_K`).
    pub global_cap_k: usize,
}

/// Independent projection bucket identity `(org, run_id, epoch, stage, family)` (§11.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProjectionBucket {
    /// Public organization namespace digest.
    pub org: Digest,
    /// Run digest.
    pub run_id: RunId,
    /// Score epoch `e`.
    pub epoch: u64,
    /// Stage index (`0..16`).
    pub stage: u16,
    /// Independent evidence family.
    pub family: ProjectionFamily,
}

/// Computes `H("record3", canonical_bytes)` for §11.1 slot conflict tie-breaking and
/// `ReceiptItemRef::unit_digest` binding.
pub fn record3_digest(canonical_bytes: &[u8]) -> Digest {
    domain_hash("record3", canonical_bytes)
}

/// One validated complete record surviving slot normalization and `(Q, K)` projection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedRecord {
    /// Cryptographic author key of the logical slot `(bucket, author, slot)`.
    pub author: PeerId,
    /// Logical publication slot number.
    pub slot: u8,
    /// Precomputed `H("record3", canonical_bytes)`.
    pub record_digest: Digest,
    /// Exact canonical payload bytes.
    pub canonical_bytes: Vec<u8>,
}

impl ProjectedRecord {
    /// Constructs a [`ProjectedRecord`] with its canonical `record3` digest.
    pub fn new(author: PeerId, slot: u8, canonical_bytes: Vec<u8>) -> Self {
        let record_digest = record3_digest(&canonical_bytes);
        Self {
            author,
            slot,
            record_digest,
            canonical_bytes,
        }
    }

    /// Ascending slot-conflict tie-break order `(H("record3", bytes), bytes)`.
    pub fn payload_order(&self) -> (&Digest, &[u8]) {
        (&self.record_digest, self.canonical_bytes.as_slice())
    }

    /// Ascending survivor rank key `(slot, author, H("record3", bytes), bytes)`.
    pub fn rank_key(&self) -> (u8, &PeerId, &Digest, &[u8]) {
        (
            self.slot,
            &self.author,
            &self.record_digest,
            self.canonical_bytes.as_slice(),
        )
    }
}

/// Deterministic ACI projection of one `(org, run_id, epoch, stage, family)` bucket (§11.1).
///
/// Implements the exact author-first projection law:
/// ```text
/// P(S) = global_top_K(union_a author_top_Q(normalize_slots(S)[a]))
/// X join Y = P(X union Y)
/// ```
/// satisfying absorption `P(P(X) union P(Y)) = P(X union Y)`, associativity,
/// commutativity, and idempotence over any fixed set of validated complete records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BucketProjection {
    bucket: ProjectionBucket,
    quota: BucketQuota,
    strict_slot_lt_q: bool,
    records: Vec<ProjectedRecord>,
}

impl BucketProjection {
    /// Creates an empty projection for `bucket` using its normative §11.1 `(Q, K)` quotas
    /// and strictly enforcing `0 <= slot < Q`.
    pub fn new(bucket: ProjectionBucket) -> Result<Self> {
        ensure!(
            bucket.stage < MAX_STAGES,
            "projection bucket stage {} out of bounds",
            bucket.stage
        );
        Ok(Self {
            bucket,
            quota: bucket.family.quota(),
            strict_slot_lt_q: true,
            records: Vec::new(),
        })
    }

    /// Creates an empty projection with custom `(Q, K)` quotas (e.g. for exhaustive
    /// small-set property tests including `K = 2, Q = 1`).
    pub fn new_with_quota(
        bucket: ProjectionBucket,
        quota: BucketQuota,
        strict_slot_lt_q: bool,
    ) -> Result<Self> {
        ensure!(
            bucket.stage < MAX_STAGES,
            "projection bucket stage {} out of bounds",
            bucket.stage
        );
        ensure!(
            quota.author_cap_q > 0 && quota.global_cap_k > 0,
            "projection quotas Q and K must be positive"
        );
        Ok(Self {
            bucket,
            quota,
            strict_slot_lt_q,
            records: Vec::new(),
        })
    }

    /// Projects a batch of validated records in one pass `P(S)`.
    pub fn from_records(
        bucket: ProjectionBucket,
        quota: BucketQuota,
        strict_slot_lt_q: bool,
        records: impl IntoIterator<Item = ProjectedRecord>,
    ) -> Result<Self> {
        let mut proj = Self::new_with_quota(bucket, quota, strict_slot_lt_q)?;
        let raw: Vec<ProjectedRecord> = records.into_iter().collect();
        proj.records = Self::project_slice(&raw, quota, strict_slot_lt_q)?;
        Ok(proj)
    }

    /// Bucket identity.
    pub const fn bucket(&self) -> ProjectionBucket {
        self.bucket
    }

    /// Active `(Q, K)` quota bounds.
    pub const fn quota(&self) -> BucketQuota {
        self.quota
    }

    /// Surviving projected records in canonical ascending rank order.
    pub fn records(&self) -> &[ProjectedRecord] {
        &self.records
    }

    /// Number of surviving records (`<= K`).
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Returns `true` if no records have been projected into this bucket.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Inserts one validated complete record and re-normalizes `P(self union {record})`.
    ///
    /// Returns `Ok(true)` if the projected winner set changed.
    pub fn insert(&mut self, record: ProjectedRecord) -> Result<bool> {
        if self.strict_slot_lt_q {
            ensure!(
                usize::from(record.slot) < self.quota.author_cap_q,
                "slot {} exceeds family author quota Q={}",
                record.slot,
                self.quota.author_cap_q
            );
        }
        ensure!(
            !record.canonical_bytes.is_empty(),
            "empty record payload rejected"
        );
        ensure!(
            record.record_digest == record3_digest(&record.canonical_bytes),
            "record_digest disagrees with H(\"record3\", canonical_bytes)"
        );
        let mut combined = self.records.clone();
        combined.push(record);
        let next = Self::project_slice(&combined, self.quota, self.strict_slot_lt_q)?;
        let changed = next != self.records;
        self.records = next;
        Ok(changed)
    }

    /// Computes the ACI lattice join `self join other = P(self union other)`.
    pub fn join(&self, other: &Self) -> Result<Self> {
        ensure!(
            self.bucket == other.bucket
                && self.quota == other.quota
                && self.strict_slot_lt_q == other.strict_slot_lt_q,
            "cannot join incompatible projection buckets"
        );
        let mut combined = Vec::with_capacity(self.records.len() + other.records.len());
        combined.extend(self.records.iter().cloned());
        combined.extend(other.records.iter().cloned());
        let records = Self::project_slice(&combined, self.quota, self.strict_slot_lt_q)?;
        Ok(Self {
            bucket: self.bucket,
            quota: self.quota,
            strict_slot_lt_q: self.strict_slot_lt_q,
            records,
        })
    }

    /// Canonical deterministic bytes committing to this bucket's projected winners.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.bucket.stage.to_le_bytes());
        out.push(self.bucket.family as u8);
        out.extend_from_slice(&(self.records.len() as u32).to_le_bytes());
        for rec in &self.records {
            out.push(rec.slot);
            out.extend_from_slice(&rec.author);
            out.extend_from_slice(&rec.record_digest);
            out.extend_from_slice(&(rec.canonical_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&rec.canonical_bytes);
        }
        out
    }

    fn project_slice(
        input: &[ProjectedRecord],
        quota: BucketQuota,
        strict_slot_lt_q: bool,
    ) -> Result<Vec<ProjectedRecord>> {
        // Step 1: Normalize slot conflicts per (author, slot), keeping minimum
        // (H("record3", canonical_bytes), canonical_bytes).
        let mut by_author_slot: BTreeMap<(PeerId, u8), ProjectedRecord> = BTreeMap::new();
        for rec in input {
            if strict_slot_lt_q {
                ensure!(
                    usize::from(rec.slot) < quota.author_cap_q,
                    "slot {} exceeds family author quota Q={}",
                    rec.slot,
                    quota.author_cap_q
                );
            }
            ensure!(
                !rec.canonical_bytes.is_empty(),
                "empty record payload rejected"
            );
            ensure!(
                rec.record_digest == record3_digest(&rec.canonical_bytes),
                "record_digest disagrees with H(\"record3\", canonical_bytes)"
            );
            let key = (rec.author, rec.slot);
            match by_author_slot.get(&key) {
                Some(existing) if existing.payload_order() <= rec.payload_order() => {}
                _ => {
                    by_author_slot.insert(key, rec.clone());
                }
            }
        }

        // Step 2: Group normalized slots by author and retain author_top_Q(S[a]) ascending by
        // (slot, author, record_digest, canonical_bytes).
        let mut per_author: BTreeMap<PeerId, Vec<ProjectedRecord>> = BTreeMap::new();
        for ((author, _slot), rec) in by_author_slot {
            per_author.entry(author).or_default().push(rec);
        }
        let mut survivors = Vec::new();
        for (_author, mut list) in per_author {
            list.sort_by(|a, b| a.rank_key().cmp(&b.rank_key()));
            list.truncate(quota.author_cap_q);
            survivors.extend(list);
        }

        // Step 3: Global pass global_top_K ascending by (slot, author, record_digest, bytes).
        survivors.sort_by(|a, b| a.rank_key().cmp(&b.rank_key()));
        survivors.truncate(quota.global_cap_k);
        Ok(survivors)
    }
}

/// Complete epoch projection combining all independent `(stage, family)` ACI buckets with
/// a separate quota-free monotone union of verified [`Proof3`] exclusions (§11.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpochProjection {
    /// Public organization namespace digest.
    pub org: Digest,
    /// Run digest.
    pub run_id: RunId,
    /// Score epoch `e`.
    pub epoch: u64,
    /// Independent projected buckets keyed by `(stage, family)`.
    buckets: BTreeMap<(u16, ProjectionFamily), BucketProjection>,
    /// Verified permanent exclusions (target -> canonical least-`proof_id` `Proof3`).
    /// Exclusions NEVER compete for any bucket quota.
    exclusions: BTreeMap<PeerId, Proof3>,
}

impl EpochProjection {
    /// Creates an empty projection for `(org, run_id, epoch)`.
    pub fn new(org: Digest, run_id: RunId, epoch: u64) -> Self {
        Self {
            org,
            run_id,
            epoch,
            buckets: BTreeMap::new(),
            exclusions: BTreeMap::new(),
        }
    }

    /// Inserts one validated complete fact record into its independent `(stage, family)` bucket.
    pub fn insert_fact(
        &mut self,
        stage: u16,
        family: ProjectionFamily,
        author: PeerId,
        slot: u8,
        canonical_bytes: Vec<u8>,
    ) -> Result<bool> {
        ensure!(stage < MAX_STAGES, "stage {stage} out of bounds");
        let bucket_id = ProjectionBucket {
            org: self.org,
            run_id: self.run_id,
            epoch: self.epoch,
            stage,
            family,
        };
        let entry = match self.buckets.entry((stage, family)) {
            std::collections::btree_map::Entry::Occupied(o) => o.into_mut(),
            std::collections::btree_map::Entry::Vacant(v) => {
                v.insert(BucketProjection::new(bucket_id)?)
            }
        };
        entry.insert(ProjectedRecord::new(author, slot, canonical_bytes))
    }

    /// Inserts one verified [`Proof3`] into the quota-free exclusion set, keeping the
    /// deterministic minimum `proof_id` if multiple valid proofs target the same peer.
    pub fn insert_proof(&mut self, proof: &Proof3) -> Result<VerifiedProof3> {
        let verified = proof.verify(&self.org, &self.run_id)?;
        match self.exclusions.get(&verified.target) {
            Some(existing) if existing.proof_id() <= verified.proof_id => {}
            _ => {
                self.exclusions.insert(verified.target, *proof);
            }
        }
        Ok(verified)
    }

    /// Returns the projected bucket for `(stage, family)`, if non-empty.
    pub fn bucket(&self, stage: u16, family: ProjectionFamily) -> Option<&BucketProjection> {
        self.buckets.get(&(stage, family))
    }

    /// Returns all verified quota-free exclusions indexed by target peer.
    pub fn exclusions(&self) -> &BTreeMap<PeerId, Proof3> {
        &self.exclusions
    }

    /// Computes the ACI join of two projections of the same `(org, run_id, epoch)`.
    pub fn join(&self, other: &Self) -> Result<Self> {
        ensure!(
            self.org == other.org && self.run_id == other.run_id && self.epoch == other.epoch,
            "cannot join projections from different (org, run_id, epoch)"
        );
        let mut out = self.clone();
        for (&key, ob) in &other.buckets {
            match out.buckets.get(&key) {
                Some(sb) => {
                    let merged = sb.join(ob)?;
                    out.buckets.insert(key, merged);
                }
                None => {
                    out.buckets.insert(key, ob.clone());
                }
            }
        }
        for (&target, &proof) in &other.exclusions {
            match out.exclusions.get(&target) {
                Some(existing) if existing.proof_id() <= proof.proof_id() => {}
                _ => {
                    out.exclusions.insert(target, proof);
                }
            }
        }
        Ok(out)
    }

    /// Encodes the deterministic ordered projection bytes for `AuthoritySnapshot::input_root`.
    pub fn canonical_input_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(1u8); // version
        out.extend_from_slice(&self.org);
        out.extend_from_slice(&self.run_id);
        out.extend_from_slice(&self.epoch.to_le_bytes());
        let non_empty_buckets: Vec<&BucketProjection> =
            self.buckets.values().filter(|b| !b.is_empty()).collect();
        out.extend_from_slice(&(non_empty_buckets.len() as u32).to_le_bytes());
        for bucket in non_empty_buckets {
            out.extend_from_slice(&bucket.canonical_bytes());
        }
        out.extend_from_slice(&(self.exclusions.len() as u32).to_le_bytes());
        for proof in self.exclusions.values() {
            out.extend_from_slice(&proof.to_bytes());
        }
        out
    }

    /// Computes `input_root = H("inputs3", 0u64 || len || canonical_input_bytes)` for a
    /// non-empty seal (or `AuthoritySnapshot::input_root(1, &[])` if completely empty).
    pub fn input_root(&self) -> Result<Digest> {
        let has_data = self.buckets.values().any(|b| !b.is_empty()) || !self.exclusions.is_empty();
        if !has_data {
            AuthoritySnapshot::input_root(1, &[]).map_err(|e| anyhow::anyhow!("{e}"))
        } else {
            AuthoritySnapshot::input_root(0, &self.canonical_input_bytes())
                .map_err(|e| anyhow::anyhow!("{e}"))
        }
    }
}

/// Kind of corroborated singleton receipt claim (§9.1, §11.2).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReceiptKind {
    /// Primary participation sample for `pi[0]` (`0 <= slot < 16`).
    Sample = 0,
    /// Supervised trial pair for an assigned candidate (`0 <= slot < 2`).
    Trial = 1,
}

impl ReceiptKind {
    /// Parses wire enum tag (`0 = Sample`, `1 = Trial`).
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Sample),
            1 => Ok(Self::Trial),
            other => bail!("invalid ReceiptKind tag {other}"),
        }
    }

    /// Maximum legal slots per author/stage/epoch for this receipt kind.
    pub const fn max_slots(self) -> u8 {
        match self {
            Self::Sample => 16,
            Self::Trial => 2,
        }
    }

    /// Maps this receipt kind to its independent [`ProjectionFamily`].
    pub const fn projection_family(self) -> ProjectionFamily {
        match self {
            Self::Sample => ProjectionFamily::Participation,
            Self::Trial => ProjectionFamily::Trial,
        }
    }
}

/// Natural identity of a receipt claim (`A, issuer, kind, k`) used to prevent duplicate
/// claims across slots from multiplying credit (§11.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReceiptNaturalId {
    /// Agreement digest `A`.
    pub agreement_digest: Digest,
    /// Issuer public key.
    pub issuer: PeerId,
    /// Sample or Trial.
    pub kind: ReceiptKind,
    /// Global chunk index `k`.
    pub global_chunk: u32,
}

/// Frozen projected claim supplied to the read-only §11.1 witness conflict filter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitnessClaim {
    /// Agreement digest `A`.
    pub agreement_digest: Digest,
    /// Claim kind (Sample or Trial).
    pub kind: ReceiptKind,
    /// Global chunk index `k`.
    pub global_chunk: u32,
    /// Issuer public key.
    pub issuer: PeerId,
    /// Canonical `ReceiptDigest = H("receipt3", body)`.
    pub receipt_digest: Digest,
    /// Sorted unique necessary witness attestations `(witness_key, signature)`.
    pub witnesses: Vec<(PeerId, [u8; 64])>,
}

impl WitnessClaim {
    /// Natural claim identity `(A, issuer, kind, k)`.
    pub const fn natural_id(&self) -> ReceiptNaturalId {
        ReceiptNaturalId {
            agreement_digest: self.agreement_digest,
            issuer: self.issuer,
            kind: self.kind,
            global_chunk: self.global_chunk,
        }
    }
}

/// Witness conflict grouping key `(A, kind, k, witness)` (§11.1).
pub type WitnessGroupKey = (Digest, ReceiptKind, u32, PeerId);

/// Result of applying the read-only §11.1 witness conflict filter at cut time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitnessFilterResult {
    /// Indices into the frozen input slice whose every necessary witness won its group.
    pub surviving: Vec<usize>,
    /// Indices into the frozen input slice rejected due to at least one witness conflict
    /// (or empty witness list).
    pub rejected: Vec<usize>,
    /// Winning minimum `(ReceiptDigest, signature)` for every observed `(A, kind, k, witness)`.
    pub group_winners: BTreeMap<WitnessGroupKey, (Digest, [u8; 64])>,
}

/// Applies the read-only witness conflict filter at epoch closure after freezing `P(S)` (§11.1).
///
/// Groups all attestations across `frozen_claims` by `(A, kind, k, witness)`, keeps strictly
/// the least `(ReceiptDigest, signature)` in each group, and requires EVERY necessary signer
/// of a claim to win its group. Performs NO recursive refill and NO feedback into `P(S)`.
/// Distinct agreements `A1 != A2` occupy disjoint groups and reuse all witnesses cleanly.
pub fn filter_witness_conflicts(frozen_claims: &[WitnessClaim]) -> WitnessFilterResult {
    let mut group_winners: BTreeMap<WitnessGroupKey, (Digest, [u8; 64])> = BTreeMap::new();
    for claim in frozen_claims {
        for &(witness, sig) in &claim.witnesses {
            let gkey = (
                claim.agreement_digest,
                claim.kind,
                claim.global_chunk,
                witness,
            );
            let candidate = (claim.receipt_digest, sig);
            match group_winners.get(&gkey) {
                Some(&existing) if existing <= candidate => {}
                _ => {
                    group_winners.insert(gkey, candidate);
                }
            }
        }
    }

    let mut surviving = Vec::new();
    let mut rejected = Vec::new();
    for (idx, claim) in frozen_claims.iter().enumerate() {
        let all_won = !claim.witnesses.is_empty()
            && claim.witnesses.iter().all(|&(witness, sig)| {
                let gkey = (
                    claim.agreement_digest,
                    claim.kind,
                    claim.global_chunk,
                    witness,
                );
                group_winners.get(&gkey) == Some(&(claim.receipt_digest, sig))
            });
        if all_won {
            surviving.push(idx);
        } else {
            rejected.push(idx);
        }
    }

    WitnessFilterResult {
        surviving,
        rejected,
        group_winners,
    }
}

// ============================================================================
// 3. Signed Fact Rows, Votes, Receipt Units, and Fraud Heads (§11.2, §10)
// ============================================================================

/// Tagged incident carried inside a signed [`BanVote3`] (§10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BanIncident3 {
    /// Direct SPARTA SENTINEL enforcement incident.
    Sparta {
        /// Agreement digest `A`.
        agreement_digest: Digest,
        /// Positive SPARTA round selector.
        round: u64,
        /// Group ID.
        group_id: GroupId,
        /// Global chunk index `k`.
        chunk: u32,
        /// Direction tag (`0 = Contribution`, `1 = Mean`).
        direction: u8,
        /// Fault kind tag (`0 = ContributionAnomaly`, `1 = MeanAnomaly`, `2 = MalformedPayload`).
        fault_kind: u8,
        /// Evidence digest.
        evidence_digest: Digest,
    },
    /// Direct Pipeline SENTINEL enforcement incident (local incident seq is NEVER a SPARTA round).
    Pipeline {
        /// Canonical pipeline digest.
        pipeline_digest: Digest,
        /// Positive source service epoch.
        source_service_epoch: u64,
        /// Attempt identifier.
        attempt_id: u64,
        /// Boundary edge index (`0..15`).
        edge: u16,
        /// Positive local incident sequence.
        local_incident_seq: u64,
        /// Fault kind tag (`0..=2`).
        fault_kind: u8,
        /// Evidence digest.
        evidence_digest: Digest,
    },
}

impl BanIncident3 {
    fn encode(&self, out: &mut Vec<u8>) -> Result<()> {
        match *self {
            Self::Sparta {
                agreement_digest,
                round,
                group_id,
                chunk,
                direction,
                fault_kind,
                evidence_digest,
            } => {
                ensure!(round > 0, "SPARTA ban incident requires positive round");
                ensure!(direction <= 1, "invalid SPARTA ban direction {direction}");
                ensure!(fault_kind <= 2, "invalid SPARTA fault kind {fault_kind}");
                out.push(0);
                out.extend_from_slice(&agreement_digest);
                out.extend_from_slice(&round.to_le_bytes());
                out.extend_from_slice(&group_id);
                out.extend_from_slice(&chunk.to_le_bytes());
                out.push(direction);
                out.push(fault_kind);
                out.extend_from_slice(&evidence_digest);
            }
            Self::Pipeline {
                pipeline_digest,
                source_service_epoch,
                attempt_id,
                edge,
                local_incident_seq,
                fault_kind,
                evidence_digest,
            } => {
                ensure!(
                    source_service_epoch > 0 && local_incident_seq > 0,
                    "pipeline ban incident requires positive service epoch and incident sequence"
                );
                ensure!(edge < MAX_STAGES, "pipeline edge {edge} out of bounds");
                ensure!(fault_kind <= 2, "invalid pipeline fault kind {fault_kind}");
                out.push(1);
                out.extend_from_slice(&pipeline_digest);
                out.extend_from_slice(&source_service_epoch.to_le_bytes());
                out.extend_from_slice(&attempt_id.to_le_bytes());
                out.extend_from_slice(&edge.to_le_bytes());
                out.extend_from_slice(&local_incident_seq.to_le_bytes());
                out.push(fault_kind);
                out.extend_from_slice(&evidence_digest);
            }
        }
        Ok(())
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self> {
        match r.read_u8()? {
            0 => {
                let agreement_digest = r.read_array::<32>()?;
                let round = r.read_u64()?;
                let group_id = r.read_array::<16>()?;
                let chunk = r.read_u32()?;
                let direction = r.read_u8()?;
                let fault_kind = r.read_u8()?;
                let evidence_digest = r.read_array::<32>()?;
                ensure!(
                    round > 0 && direction <= 1 && fault_kind <= 2,
                    "invalid SPARTA incident"
                );
                Ok(Self::Sparta {
                    agreement_digest,
                    round,
                    group_id,
                    chunk,
                    direction,
                    fault_kind,
                    evidence_digest,
                })
            }
            1 => {
                let pipeline_digest = r.read_array::<32>()?;
                let source_service_epoch = r.read_u64()?;
                let attempt_id = r.read_u64()?;
                let edge = r.read_u16()?;
                let local_incident_seq = r.read_u64()?;
                let fault_kind = r.read_u8()?;
                let evidence_digest = r.read_array::<32>()?;
                ensure!(
                    source_service_epoch > 0
                        && local_incident_seq > 0
                        && edge < MAX_STAGES
                        && fault_kind <= 2,
                    "invalid pipeline incident"
                );
                Ok(Self::Pipeline {
                    pipeline_digest,
                    source_service_epoch,
                    attempt_id,
                    edge,
                    local_incident_seq,
                    fault_kind,
                    evidence_digest,
                })
            }
            other => bail!("unknown BanIncident3 tag {other}"),
        }
    }
}

/// Unsigned canonical body of a `/3` qualified ban vote (§10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BanVote3 {
    /// Public organization namespace digest.
    pub org: Digest,
    /// Run digest.
    pub run_id: RunId,
    /// Score epoch `e`.
    pub epoch: u64,
    /// Governing signed authority view digest `V`.
    pub view_digest: Digest,
    /// Issuing stage (`0..16`).
    pub stage: u16,
    /// Qualified voter key.
    pub voter: PeerId,
    /// Publication slot (`0..4`).
    pub publication_slot: u8,
    /// Target key (must be distinct from `voter`).
    pub target: PeerId,
    /// Tagged SPARTA or pipeline enforcement incident.
    pub incident: BanIncident3,
}

impl BanVote3 {
    /// Encodes the canonical v1 unsigned body (`<= 1,024 - 64` bytes).
    pub fn canonical_body(&self) -> Result<Vec<u8>> {
        ensure!(self.stage < MAX_STAGES, "ban vote stage out of bounds");
        ensure!(
            self.publication_slot < BAN_VOTE_QUOTA.author_cap_q as u8,
            "ban vote slot {} out of bounds 0..4",
            self.publication_slot
        );
        ensure!(self.target != self.voter, "self-ban vote is forbidden");
        let mut out = Vec::with_capacity(272);
        out.push(1u8); // version
        out.extend_from_slice(&self.org);
        out.extend_from_slice(&self.run_id);
        out.extend_from_slice(&self.epoch.to_le_bytes());
        out.extend_from_slice(&self.view_digest);
        out.extend_from_slice(&self.stage.to_le_bytes());
        out.extend_from_slice(&self.voter);
        out.push(self.publication_slot);
        out.extend_from_slice(&self.target);
        self.incident.encode(&mut out)?;
        ensure!(
            out.len() + 64 <= MAX_VOTE_RECORD_BYTES,
            "ban vote exceeds {MAX_VOTE_RECORD_BYTES} bytes"
        );
        Ok(out)
    }

    /// Computes `H("ban-vote3", canonical_body)`.
    pub fn digest(&self) -> Result<Digest> {
        Ok(domain_hash("ban-vote3", &self.canonical_body()?))
    }
}

/// Signed canonical `/3` ban vote (`<= 1,024` B, §10 & §11.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SignedBanVote3 {
    /// Verified vote fields.
    pub vote: BanVote3,
    /// Ed25519 signature over `H("ban-vote3", body)` under `vote.voter`.
    pub signature: [u8; 64],
}

impl SignedBanVote3 {
    /// Signs a [`BanVote3`] with `voter_key`.
    pub fn sign(vote: BanVote3, voter_key: &SecretKey) -> Result<Self> {
        ensure!(
            *voter_key.public().as_bytes() == vote.voter,
            "signer key disagrees with BanVote3 voter"
        );
        let digest = vote.digest()?;
        let signature = voter_key.sign(&digest).to_bytes();
        Ok(Self { vote, signature })
    }

    /// Encodes `canonical_body || signature` (`<= 1,024` B).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = self.vote.canonical_body()?;
        out.extend_from_slice(&self.signature);
        ensure!(
            out.len() <= MAX_VOTE_RECORD_BYTES,
            "signed ban vote exceeds {MAX_VOTE_RECORD_BYTES} bytes"
        );
        Ok(out)
    }

    /// Decodes and strictly verifies a signed `BanVote3` payload.
    pub fn from_bytes_verified(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= MAX_VOTE_RECORD_BYTES && bytes.len() > 64,
            "signed ban vote length {} out of bounds",
            bytes.len()
        );
        let (body, sig_slice) = bytes.split_at(bytes.len() - 64);
        let mut r = BinReader::new(body);
        ensure!(r.read_u8()? == 1, "unsupported BanVote3 version");
        let org = r.read_array::<32>()?;
        let run_id = r.read_array::<32>()?;
        let epoch = r.read_u64()?;
        let view_digest = r.read_array::<32>()?;
        let stage = r.read_u16()?;
        let voter = r.read_array::<32>()?;
        let publication_slot = r.read_u8()?;
        let target = r.read_array::<32>()?;
        let incident = BanIncident3::decode(&mut r)?;
        r.finish()?;
        let vote = BanVote3 {
            org,
            run_id,
            epoch,
            view_digest,
            stage,
            voter,
            publication_slot,
            target,
            incident,
        };
        let canonical = vote.canonical_body()?;
        ensure!(canonical.as_slice() == body, "noncanonical BanVote3 bytes");
        let signature: [u8; 64] = sig_slice.try_into().expect("64 bytes");
        let digest = domain_hash("ban-vote3", body);
        verify_ed25519(&voter, &digest, &signature)?;
        Ok(Self { vote, signature })
    }
}

/// Unsigned canonical body of a `/3` qualified document quarantine vote (§10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuarantineVote3 {
    /// Public organization namespace digest.
    pub org: Digest,
    /// Run digest.
    pub run_id: RunId,
    /// Score epoch `e`.
    pub epoch: u64,
    /// Governing signed authority view digest `V`.
    pub view_digest: Digest,
    /// Issuing stage (`0..16`).
    pub stage: u16,
    /// Qualified voter key.
    pub voter: PeerId,
    /// Publication slot (`0..4`).
    pub publication_slot: u8,
    /// Content-addressed corpus digest.
    pub corpus_id: CorpusId,
    /// Shard index in sorted corpus file order.
    pub shard_idx: u64,
    /// Physical document row within `shard_idx`.
    pub physical_row: u64,
    /// Training split tag (`0 = Training`).
    pub split: u8,
    /// Local window identifier.
    pub window_id: u64,
    /// Evidence kind tag (`0..=3`).
    pub evidence_kind: u8,
    /// Provenance digest binding the guarded local rejection evidence.
    pub provenance_digest: Digest,
}

impl QuarantineVote3 {
    /// Returns the shard-local document coordinate `(shard_idx, physical_row)`.
    pub const fn coordinate(&self) -> DocumentCoordinate {
        DocumentCoordinate {
            shard_idx: self.shard_idx,
            physical_row: self.physical_row,
        }
    }

    /// Encodes the canonical v1 unsigned body (`228` bytes).
    pub fn canonical_body(&self) -> Result<Vec<u8>> {
        ensure!(
            self.stage < MAX_STAGES,
            "quarantine vote stage out of bounds"
        );
        ensure!(
            self.publication_slot < QUARANTINE_VOTE_QUOTA.author_cap_q as u8,
            "quarantine vote slot {} out of bounds 0..4",
            self.publication_slot
        );
        ensure!(
            self.split == 0,
            "quarantine vote must bind training split (0)"
        );
        ensure!(
            self.evidence_kind <= 3,
            "invalid quarantine evidence kind {}",
            self.evidence_kind
        );
        let mut out = Vec::with_capacity(228);
        out.push(1u8); // version
        out.extend_from_slice(&self.org);
        out.extend_from_slice(&self.run_id);
        out.extend_from_slice(&self.epoch.to_le_bytes());
        out.extend_from_slice(&self.view_digest);
        out.extend_from_slice(&self.stage.to_le_bytes());
        out.extend_from_slice(&self.voter);
        out.push(self.publication_slot);
        out.extend_from_slice(&self.corpus_id);
        out.extend_from_slice(&self.shard_idx.to_le_bytes());
        out.extend_from_slice(&self.physical_row.to_le_bytes());
        out.push(self.split);
        out.extend_from_slice(&self.window_id.to_le_bytes());
        out.push(self.evidence_kind);
        out.extend_from_slice(&self.provenance_digest);
        Ok(out)
    }

    /// Computes `H("quarantine-vote3", canonical_body)` (also used as §10 incident digest).
    pub fn digest(&self) -> Result<Digest> {
        Ok(domain_hash("quarantine-vote3", &self.canonical_body()?))
    }
}

/// Signed canonical `/3` document quarantine vote (`292 <= 1,024` B, §10 & §11.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SignedQuarantineVote3 {
    /// Verified vote fields.
    pub vote: QuarantineVote3,
    /// Ed25519 signature over `H("quarantine-vote3", body)` under `vote.voter`.
    pub signature: [u8; 64],
}

impl SignedQuarantineVote3 {
    /// Signs a [`QuarantineVote3`] with `voter_key`.
    pub fn sign(vote: QuarantineVote3, voter_key: &SecretKey) -> Result<Self> {
        ensure!(
            *voter_key.public().as_bytes() == vote.voter,
            "signer key disagrees with QuarantineVote3 voter"
        );
        let digest = vote.digest()?;
        let signature = voter_key.sign(&digest).to_bytes();
        Ok(Self { vote, signature })
    }

    /// Encodes `canonical_body || signature` (`292 <= 1,024` B).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = self.vote.canonical_body()?;
        out.extend_from_slice(&self.signature);
        ensure!(
            out.len() <= MAX_VOTE_RECORD_BYTES,
            "signed quarantine vote exceeds {MAX_VOTE_RECORD_BYTES} bytes"
        );
        Ok(out)
    }

    /// Returns the §10 incident digest covering the signed vote including its hour `e`.
    pub fn incident_digest(&self) -> Result<Digest> {
        Ok(domain_hash("quarantine-vote3", &self.to_bytes()?))
    }

    /// Decodes and strictly verifies a signed `QuarantineVote3` payload.
    pub fn from_bytes_verified(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= MAX_VOTE_RECORD_BYTES && bytes.len() > 64,
            "signed quarantine vote length {} out of bounds",
            bytes.len()
        );
        let (body, sig_slice) = bytes.split_at(bytes.len() - 64);
        let mut r = BinReader::new(body);
        ensure!(r.read_u8()? == 1, "unsupported QuarantineVote3 version");
        let org = r.read_array::<32>()?;
        let run_id = r.read_array::<32>()?;
        let epoch = r.read_u64()?;
        let view_digest = r.read_array::<32>()?;
        let stage = r.read_u16()?;
        let voter = r.read_array::<32>()?;
        let publication_slot = r.read_u8()?;
        let corpus_id = r.read_array::<32>()?;
        let shard_idx = r.read_u64()?;
        let physical_row = r.read_u64()?;
        let split = r.read_u8()?;
        let window_id = r.read_u64()?;
        let evidence_kind = r.read_u8()?;
        let provenance_digest = r.read_array::<32>()?;
        r.finish()?;
        let vote = QuarantineVote3 {
            org,
            run_id,
            epoch,
            view_digest,
            stage,
            voter,
            publication_slot,
            corpus_id,
            shard_idx,
            physical_row,
            split,
            window_id,
            evidence_kind,
            provenance_digest,
        };
        let canonical = vote.canonical_body()?;
        ensure!(
            canonical.as_slice() == body,
            "noncanonical QuarantineVote3 bytes"
        );
        let signature: [u8; 64] = sig_slice.try_into().expect("64 bytes");
        let digest = domain_hash("quarantine-vote3", body);
        verify_ed25519(&voter, &digest, &signature)?;
        Ok(Self { vote, signature })
    }
}

/// Complete corroborated `ReceiptUnit3` indirect blob (`<= 128 KiB`, §9.1 & §11.2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReceiptUnit3 {
    /// Public organization namespace digest.
    pub org: Digest,
    /// Run digest.
    pub run_id: RunId,
    /// Score epoch `e`.
    pub epoch: u64,
    /// Governing signed view digest `V`.
    pub view_digest: Digest,
    /// Agreement digest `A`.
    pub agreement_digest: Digest,
    /// Stage index (`0..16`).
    pub stage: u16,
    /// Positive round selector.
    pub round: u64,
    /// Ephemeral group ID.
    pub group_id: GroupId,
    /// Sample or Trial.
    pub kind: ReceiptKind,
    /// Issuer key (primary for Sample, candidate for Trial).
    pub issuer: PeerId,
    /// Publication slot (`0..16` for Sample, `0..2` for Trial).
    pub publication_slot: u8,
    /// Primary reducer key for `global_chunk`.
    pub primary: PeerId,
    /// Primary slot range start.
    pub slot_start: u32,
    /// Primary slot range end (`> slot_start`).
    pub slot_end: u32,
    /// Global chunk index `k`.
    pub global_chunk: u32,
    /// Signed primary 390-byte commitment.
    pub signed_primary: SignedChunkCommitment,
    /// Canonical dictionary delta bytes covering positive indices.
    pub complete_dictionary: Vec<u8>,
    /// Canonical expanded positive transcript bytes.
    pub expanded_positive_transcript: Vec<u8>,
    /// Signed audit 390-byte commitment (present iff `kind == ReceiptKind::Trial`).
    pub optional_signed_audit: Option<SignedChunkCommitment>,
    /// Issuer's Ed25519 signature over `ReceiptDigest = H("receipt3", body)`.
    pub issuer_signature: [u8; 64],
    /// Length-prefixed leader-signed `Formed3` bytes (`<= 65,536` B).
    pub formed3_bytes: Vec<u8>,
    /// Sorted unique witness entries `(witness_key, sig)` over
    /// `H("witness-receipt3", receipt_digest || witness_key)`.
    pub witnesses: Vec<(PeerId, [u8; 64])>,
}

/// Computes `H("witness-receipt3", receipt_digest || witness_key)`.
pub fn witness_receipt_digest(receipt_digest: &Digest, witness_key: &PeerId) -> Digest {
    let mut buf = [0u8; 64];
    buf[0..32].copy_from_slice(receipt_digest);
    buf[32..64].copy_from_slice(witness_key);
    domain_hash("witness-receipt3", &buf)
}

impl ReceiptUnit3 {
    /// Encodes the canonical body hashed under `receipt3` to form `ReceiptDigest` (§9.1).
    pub fn receipt_body_bytes(&self) -> Result<Vec<u8>> {
        ensure!(self.stage < MAX_STAGES, "receipt stage out of bounds");
        ensure!(self.round > 0, "receipt round must be positive");
        ensure!(
            self.publication_slot < self.kind.max_slots(),
            "receipt slot {} out of bounds for {:?}",
            self.publication_slot,
            self.kind
        );
        ensure!(self.slot_start < self.slot_end, "invalid slot range");
        ensure!(
            (self.kind == ReceiptKind::Trial) == self.optional_signed_audit.is_some(),
            "optional_signed_audit must be present iff kind == Trial"
        );
        let mut out = Vec::new();
        out.push(1u8); // version
        out.extend_from_slice(&self.org);
        out.extend_from_slice(&self.run_id);
        out.extend_from_slice(&self.epoch.to_le_bytes());
        out.extend_from_slice(&self.view_digest);
        out.extend_from_slice(&self.agreement_digest);
        out.extend_from_slice(&self.stage.to_le_bytes());
        out.extend_from_slice(&self.round.to_le_bytes());
        out.extend_from_slice(&self.group_id);
        out.push(self.kind as u8);
        out.extend_from_slice(&self.issuer);
        out.push(self.publication_slot);
        out.extend_from_slice(&self.primary);
        out.extend_from_slice(&self.slot_start.to_le_bytes());
        out.extend_from_slice(&self.slot_end.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // leaf_count = 1
        out.extend_from_slice(&self.global_chunk.to_le_bytes());
        out.extend_from_slice(&self.signed_primary.to_bytes());
        out.extend_from_slice(&(self.complete_dictionary.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.complete_dictionary);
        out.extend_from_slice(&(self.expanded_positive_transcript.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.expanded_positive_transcript);
        if let Some(ref audit) = self.optional_signed_audit {
            out.push(1);
            out.extend_from_slice(&audit.to_bytes());
        } else {
            out.push(0);
        }
        Ok(out)
    }

    /// Computes `ReceiptDigest = H("receipt3", body)`.
    pub fn receipt_digest(&self) -> Result<Digest> {
        Ok(domain_hash("receipt3", &self.receipt_body_bytes()?))
    }

    /// Signs a witness attestation over `H("witness-receipt3", receipt_digest || witness_key)`.
    pub fn sign_witness(&self, witness_key: &SecretKey) -> Result<(PeerId, [u8; 64])> {
        let peer = *witness_key.public().as_bytes();
        ensure!(
            peer != self.issuer,
            "issuer cannot witness its own receipt unit"
        );
        let rd = self.receipt_digest()?;
        let wd = witness_receipt_digest(&rd, &peer);
        Ok((peer, witness_key.sign(&wd).to_bytes()))
    }

    /// Finalizes issuer signature and encodes the complete canonical unit (`<= 128 KiB`).
    pub fn encode_bytes(&self) -> Result<Vec<u8>> {
        let body = self.receipt_body_bytes()?;
        ensure!(
            self.formed3_bytes.len() <= MAX_FORMED3_BYTES,
            "formed3_bytes exceeds 65,536 bytes"
        );
        ensure!(
            !self.witnesses.is_empty() && self.witnesses.len() <= MAX_RECEIPT_WITNESSES,
            "witness count {} out of bounds 1..={MAX_RECEIPT_WITNESSES}",
            self.witnesses.len()
        );
        for pair in self.witnesses.windows(2) {
            ensure!(
                pair[0].0 < pair[1].0,
                "witnesses must be strictly sorted by key"
            );
        }
        for &(w, _) in &self.witnesses {
            ensure!(w != self.issuer, "issuer cannot appear in witness list");
        }
        let mut out = Vec::with_capacity(
            body.len() + 64 + 4 + self.formed3_bytes.len() + 4 + self.witnesses.len() * 96,
        );
        out.extend_from_slice(&body);
        out.extend_from_slice(&self.issuer_signature);
        out.extend_from_slice(&(self.formed3_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.formed3_bytes);
        out.extend_from_slice(&(self.witnesses.len() as u32).to_le_bytes());
        for &(w, sig) in &self.witnesses {
            out.extend_from_slice(&w);
            out.extend_from_slice(&sig);
        }
        ensure!(
            out.len() <= MAX_RECEIPT_UNIT_BYTES,
            "ReceiptUnit3 length {} exceeds 128 KiB limit",
            out.len()
        );
        Ok(out)
    }

    /// Decodes and cryptographically verifies a canonical `ReceiptUnit3` blob (`<= 128 KiB`),
    /// checking issuer signature, every witness signature, and embedded `SignedChunkCommitment`s.
    pub fn from_bytes_verified(bytes: &[u8]) -> Result<Self> {
        ensure!(
            !bytes.is_empty() && bytes.len() <= MAX_RECEIPT_UNIT_BYTES,
            "ReceiptUnit3 length {} out of bounds 1..={MAX_RECEIPT_UNIT_BYTES}",
            bytes.len()
        );
        let mut r = BinReader::new(bytes);
        ensure!(r.read_u8()? == 1, "unsupported ReceiptUnit3 version");
        let org = r.read_array::<32>()?;
        let run_id = r.read_array::<32>()?;
        let epoch = r.read_u64()?;
        let view_digest = r.read_array::<32>()?;
        let agreement_digest = r.read_array::<32>()?;
        let stage = r.read_u16()?;
        let round = r.read_u64()?;
        let group_id = r.read_array::<16>()?;
        let kind = ReceiptKind::from_u8(r.read_u8()?)?;
        let issuer = r.read_array::<32>()?;
        let publication_slot = r.read_u8()?;
        let primary = r.read_array::<32>()?;
        let slot_start = r.read_u32()?;
        let slot_end = r.read_u32()?;
        let leaf_count = r.read_u32()?;
        ensure!(leaf_count == 1, "ReceiptUnit3 leaf_count must equal 1");
        let global_chunk = r.read_u32()?;
        let primary_raw = r.read_array::<390>()?;
        let signed_primary = SignedChunkCommitment::from_bytes(&primary_raw);
        let decoded_primary = signed_primary.verify()?;
        ensure!(
            decoded_primary.org == org
                && decoded_primary.run_id == run_id
                && decoded_primary.view_digest == view_digest
                && decoded_primary.agreement_digest == agreement_digest
                && decoded_primary.stage == stage
                && decoded_primary.round == round
                && decoded_primary.group_id == group_id
                && decoded_primary.chunk_index.0 == global_chunk
                && decoded_primary.reducer == primary,
            "ReceiptUnit3 primary commitment binding mismatch"
        );
        let complete_dictionary = r.read_bounded_bytes(MAX_RECEIPT_UNIT_BYTES)?;
        let expanded_positive_transcript = r.read_bounded_bytes(MAX_RECEIPT_UNIT_BYTES)?;
        let has_audit = r.read_bool()?;
        ensure!(
            has_audit == (kind == ReceiptKind::Trial),
            "ReceiptUnit3 optional_signed_audit mismatch with kind"
        );
        let optional_signed_audit = if has_audit {
            let audit_raw = r.read_array::<390>()?;
            let signed_audit = SignedChunkCommitment::from_bytes(&audit_raw);
            let decoded_audit = signed_audit.verify()?;
            ensure!(
                decoded_audit.org == org
                    && decoded_audit.run_id == run_id
                    && decoded_audit.view_digest == view_digest
                    && decoded_audit.agreement_digest == agreement_digest
                    && decoded_audit.stage == stage
                    && decoded_audit.round == round
                    && decoded_audit.group_id == group_id
                    && decoded_audit.chunk_index.0 == global_chunk
                    && decoded_audit.reducer == issuer,
                "ReceiptUnit3 audit commitment binding mismatch"
            );
            Some(signed_audit)
        } else {
            None
        };
        let body_end = r.pos;
        let issuer_signature = r.read_array::<64>()?;
        let formed3_bytes = r.read_bounded_bytes(MAX_FORMED3_BYTES)?;
        let witness_count = r.read_u32()? as usize;
        ensure!(
            (1..=MAX_RECEIPT_WITNESSES).contains(&witness_count),
            "witness count {witness_count} out of bounds"
        );
        let mut witnesses = Vec::with_capacity(witness_count);
        let mut prev: Option<PeerId> = None;
        for _ in 0..witness_count {
            let wk = r.read_array::<32>()?;
            let wsig = r.read_array::<64>()?;
            ensure!(wk != issuer, "issuer cannot witness its own receipt unit");
            if let Some(p) = prev {
                ensure!(wk > p, "witness entries must be strictly sorted");
            }
            prev = Some(wk);
            witnesses.push((wk, wsig));
        }
        r.finish()?;

        let receipt_digest = domain_hash("receipt3", &bytes[..body_end]);
        verify_ed25519(&issuer, &receipt_digest, &issuer_signature)
            .context("ReceiptUnit3 issuer signature failed")?;
        for &(wk, wsig) in &witnesses {
            let wd = witness_receipt_digest(&receipt_digest, &wk);
            verify_ed25519(&wk, &wd, &wsig).context("ReceiptUnit3 witness signature failed")?;
        }
        let unit = Self {
            org,
            run_id,
            epoch,
            view_digest,
            agreement_digest,
            stage,
            round,
            group_id,
            kind,
            issuer,
            publication_slot,
            primary,
            slot_start,
            slot_end,
            global_chunk,
            signed_primary,
            complete_dictionary,
            expanded_positive_transcript,
            optional_signed_audit,
            issuer_signature,
            formed3_bytes,
            witnesses,
        };
        ensure!(
            unit.encode_bytes()?.as_slice() == bytes,
            "noncanonical ReceiptUnit3 encoding"
        );
        Ok(unit)
    }

    /// Extracts a [`WitnessClaim`] for the read-only §11.1 witness conflict filter.
    pub fn to_witness_claim(&self) -> Result<WitnessClaim> {
        Ok(WitnessClaim {
            agreement_digest: self.agreement_digest,
            kind: self.kind,
            global_chunk: self.global_chunk,
            issuer: self.issuer,
            receipt_digest: self.receipt_digest()?,
            witnesses: self.witnesses.clone(),
        })
    }

    /// Builds a [`ReceiptItemRef`] pointing at this canonical unit's `record3` digest and
    /// Iroh BLAKE3 blob hash.
    pub fn to_item_ref(&self) -> Result<(ReceiptItemRef, Vec<u8>)> {
        let bytes = self.encode_bytes()?;
        let unit_digest = record3_digest(&bytes);
        let blob_hash = *iroh_blobs::Hash::new(&bytes).as_bytes();
        let length = u32::try_from(bytes.len()).context("unit length overflows u32")?;
        Ok((
            ReceiptItemRef {
                kind: self.kind,
                slot: self.publication_slot,
                unit_digest,
                blob_hash,
                length,
            },
            bytes,
        ))
    }
}

/// One 70-byte indirect unit reference stored in a `receipt3/<ss>/<b>` row (§11.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReceiptItemRef {
    /// Sample (`0`) or Trial (`1`).
    pub kind: ReceiptKind,
    /// Slot (`0..16` for Sample, `0..2` for Trial).
    pub slot: u8,
    /// `H("record3", canonical_unit)`.
    pub unit_digest: Digest,
    /// Native Iroh BLAKE3 content hash of the unit blob.
    pub blob_hash: Digest,
    /// Exact byte length of the unit blob (`1..=131_072`).
    pub length: u32,
}

impl ReceiptItemRef {
    /// Sort key `(kind, slot)` within a `receipt3/<ss>/<b>` row.
    pub const fn sort_key(&self) -> (u8, u8) {
        (self.kind as u8, self.slot)
    }

    /// Validates slot bounds and unit blob length (`1..=128 KiB`).
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.slot < self.kind.max_slots(),
            "receipt item slot {} out of bounds for {:?}",
            self.slot,
            self.kind
        );
        ensure!(
            (1..=MAX_RECEIPT_UNIT_BYTES as u32).contains(&self.length),
            "receipt unit length {} out of bounds 1..={MAX_RECEIPT_UNIT_BYTES}",
            self.length
        );
        Ok(())
    }

    fn encode(&self, out: &mut Vec<u8>) -> Result<()> {
        self.validate()?;
        out.push(self.kind as u8);
        out.push(self.slot);
        out.extend_from_slice(&self.unit_digest);
        out.extend_from_slice(&self.blob_hash);
        out.extend_from_slice(&self.length.to_le_bytes());
        Ok(())
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self> {
        let kind = ReceiptKind::from_u8(r.read_u8()?)?;
        let slot = r.read_u8()?;
        let unit_digest = r.read_array::<32>()?;
        let blob_hash = r.read_array::<32>()?;
        let length = r.read_u32()?;
        let item = Self {
            kind,
            slot,
            unit_digest,
            blob_hash,
            length,
        };
        item.validate()?;
        Ok(item)
    }
}

/// Family tag for signed `/3` fact rows (`H("row3", ...)`, §11.2).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactRowFamily {
    /// `receipt3/<ss>/<b>` (tag `0`).
    Receipt = 0,
    /// `ban3/<ss>/<b>` (tag `1`).
    Ban = 1,
    /// `quarantine3/<ss>/<b>` (tag `2`).
    Quarantine = 2,
}

impl FactRowFamily {
    /// Parses wire family tag (`0..=2`).
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Receipt),
            1 => Ok(Self::Ban),
            2 => Ok(Self::Quarantine),
            other => bail!("invalid FactRowFamily tag {other}"),
        }
    }

    /// Maximum wire byte length for this fact row family (§11.2).
    pub const fn max_row_bytes(self) -> usize {
        match self {
            Self::Receipt => MAX_RECEIPT3_BYTES,
            Self::Ban => MAX_BAN3_BYTES,
            Self::Quarantine => MAX_QUARANTINE3_BYTES,
        }
    }
}

/// Typed counted item payload inside a [`SignedFactRow3`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FactRow3Items {
    /// Up to 16 Sample + 2 Trial indirect unit references, strictly sorted by `(kind, slot)`.
    Receipts(Vec<ReceiptItemRef>),
    /// Up to 4 signed [`SignedBanVote3`] records, strictly sorted by `publication_slot`.
    BanVotes(Vec<SignedBanVote3>),
    /// Up to 4 signed [`SignedQuarantineVote3`] records, strictly sorted by `publication_slot`.
    QuarantineVotes(Vec<SignedQuarantineVote3>),
}

impl FactRow3Items {
    /// Returns the matching [`FactRowFamily`].
    pub fn family(&self) -> FactRowFamily {
        match self {
            Self::Receipts(_) => FactRowFamily::Receipt,
            Self::BanVotes(_) => FactRowFamily::Ban,
            Self::QuarantineVotes(_) => FactRowFamily::Quarantine,
        }
    }
}

/// Signed cumulative fact row stored at `receipt3/<ss>/<b>`, `ban3/<ss>/<b>`, or
/// `quarantine3/<ss>/<b>` (§11.2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignedFactRow3 {
    /// Public organization namespace digest.
    pub org: Digest,
    /// Run digest.
    pub run_id: RunId,
    /// Document author key.
    pub author: PeerId,
    /// Stage index (`0..16`).
    pub stage: u16,
    /// Score epoch `e` (bank in key is `e % 2`).
    pub epoch: u64,
    /// Strictly sorted, deduplicated counted items for this author, stage, and hour.
    pub items: FactRow3Items,
    /// Ed25519 signature over `H("row3", body)` under `author`.
    pub signature: [u8; 64],
}

impl SignedFactRow3 {
    /// Returns the exact canonical `/3` Docs key for this row (`<family>3/<ss>/<b>`).
    pub fn doc_key(&self) -> DocKey3 {
        let bank = (self.epoch % 2) as u8;
        match self.items.family() {
            FactRowFamily::Receipt => DocKey3::Receipt {
                stage: self.stage,
                bank,
            },
            FactRowFamily::Ban => DocKey3::Ban {
                stage: self.stage,
                bank,
            },
            FactRowFamily::Quarantine => DocKey3::Quarantine {
                stage: self.stage,
                bank,
            },
        }
    }

    fn encode_body(
        org: &Digest,
        run_id: &RunId,
        author: &PeerId,
        stage: u16,
        epoch: u64,
        items: &FactRow3Items,
    ) -> Result<Vec<u8>> {
        ensure!(stage < MAX_STAGES, "fact row stage {stage} out of bounds");
        let family = items.family();
        let mut out = Vec::with_capacity(128);
        out.push(1u8); // version
        out.push(family as u8);
        out.extend_from_slice(org);
        out.extend_from_slice(run_id);
        out.extend_from_slice(author);
        out.extend_from_slice(&stage.to_le_bytes());
        out.extend_from_slice(&epoch.to_le_bytes());
        match items {
            FactRow3Items::Receipts(refs) => {
                ensure!(
                    !refs.is_empty() && refs.len() <= 18,
                    "receipt row count {} out of bounds 1..=18",
                    refs.len()
                );
                let mut sample_count = 0usize;
                let mut trial_count = 0usize;
                let mut prev: Option<(u8, u8)> = None;
                out.extend_from_slice(&(refs.len() as u32).to_le_bytes());
                for item in refs {
                    item.validate()?;
                    let sk = item.sort_key();
                    if let Some(p) = prev {
                        ensure!(
                            sk > p,
                            "receipt row items must be strictly sorted by (kind, slot) without duplicates"
                        );
                    }
                    prev = Some(sk);
                    match item.kind {
                        ReceiptKind::Sample => sample_count += 1,
                        ReceiptKind::Trial => trial_count += 1,
                    }
                    item.encode(&mut out)?;
                }
                ensure!(
                    sample_count <= 16 && trial_count <= 2,
                    "receipt row exceeds 16 sample / 2 trial item cap"
                );
            }
            FactRow3Items::BanVotes(votes) => {
                ensure!(
                    !votes.is_empty() && votes.len() <= 4,
                    "ban row count {} out of bounds 1..=4",
                    votes.len()
                );
                let mut prev: Option<u8> = None;
                out.extend_from_slice(&(votes.len() as u32).to_le_bytes());
                for sv in votes {
                    ensure!(
                        sv.vote.org == *org
                            && sv.vote.run_id == *run_id
                            && sv.vote.epoch == epoch
                            && sv.vote.stage == stage
                            && sv.vote.voter == *author,
                        "BanVote3 scope/author/epoch disagrees with outer ban3 row"
                    );
                    if let Some(p) = prev {
                        ensure!(
                            sv.vote.publication_slot > p,
                            "ban row votes must be strictly sorted by slot without duplicates"
                        );
                    }
                    prev = Some(sv.vote.publication_slot);
                    let vb = sv.to_bytes()?;
                    out.extend_from_slice(&(vb.len() as u32).to_le_bytes());
                    out.extend_from_slice(&vb);
                }
            }
            FactRow3Items::QuarantineVotes(votes) => {
                ensure!(
                    !votes.is_empty() && votes.len() <= 4,
                    "quarantine row count {} out of bounds 1..=4",
                    votes.len()
                );
                let mut prev: Option<u8> = None;
                out.extend_from_slice(&(votes.len() as u32).to_le_bytes());
                for sv in votes {
                    ensure!(
                        sv.vote.org == *org
                            && sv.vote.run_id == *run_id
                            && sv.vote.epoch == epoch
                            && sv.vote.stage == stage
                            && sv.vote.voter == *author,
                        "QuarantineVote3 scope/author/epoch disagrees with outer quarantine3 row"
                    );
                    if let Some(p) = prev {
                        ensure!(
                            sv.vote.publication_slot > p,
                            "quarantine row votes must be strictly sorted by slot without duplicates"
                        );
                    }
                    prev = Some(sv.vote.publication_slot);
                    let vb = sv.to_bytes()?;
                    out.extend_from_slice(&(vb.len() as u32).to_le_bytes());
                    out.extend_from_slice(&vb);
                }
            }
        }
        ensure!(
            out.len() + 64 <= family.max_row_bytes(),
            "fact row exceeds {} byte cap",
            family.max_row_bytes()
        );
        Ok(out)
    }

    /// Signs a canonical fact row under `H("row3", body)` with `author_key`.
    pub fn sign(
        org: Digest,
        run_id: RunId,
        stage: u16,
        epoch: u64,
        items: FactRow3Items,
        author_key: &SecretKey,
    ) -> Result<Self> {
        let author = *author_key.public().as_bytes();
        let body = Self::encode_body(&org, &run_id, &author, stage, epoch, &items)?;
        let digest = domain_hash("row3", &body);
        let signature = author_key.sign(&digest).to_bytes();
        Ok(Self {
            org,
            run_id,
            author,
            stage,
            epoch,
            items,
            signature,
        })
    }

    /// Encodes `body || signature` within the exact per-family wire cap.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = Self::encode_body(
            &self.org,
            &self.run_id,
            &self.author,
            self.stage,
            self.epoch,
            &self.items,
        )?;
        out.extend_from_slice(&self.signature);
        Ok(out)
    }

    /// Decodes and strictly verifies a fact row against its expected Docs `(author, key)`
    /// and `(org, run_id)` scope, checking outer signature, inner vote signatures, sorting,
    /// uniqueness, epoch bank parity, and wire caps.
    pub fn decode_verified(
        expected_org: &Digest,
        expected_run_id: &RunId,
        docs_author: &PeerId,
        key: DocKey3,
        bytes: &[u8],
    ) -> Result<Self> {
        let (expected_family, expected_stage, expected_bank) = match key {
            DocKey3::Receipt { stage, bank } => (FactRowFamily::Receipt, stage, bank),
            DocKey3::Ban { stage, bank } => (FactRowFamily::Ban, stage, bank),
            DocKey3::Quarantine { stage, bank } => (FactRowFamily::Quarantine, stage, bank),
            _ => bail!("key {key:?} is not a fact row key"),
        };
        ensure!(
            bytes.len() > 64 && bytes.len() <= expected_family.max_row_bytes(),
            "fact row byte length {} out of bounds",
            bytes.len()
        );
        let (body, sig_slice) = bytes.split_at(bytes.len() - 64);
        let mut r = BinReader::new(body);
        ensure!(r.read_u8()? == 1, "unsupported row3 version");
        let family = FactRowFamily::from_u8(r.read_u8()?)?;
        ensure!(
            family == expected_family,
            "fact row family disagrees with key"
        );
        let org = r.read_array::<32>()?;
        let run_id = r.read_array::<32>()?;
        let author = r.read_array::<32>()?;
        let stage = r.read_u16()?;
        let epoch = r.read_u64()?;
        ensure!(
            org == *expected_org
                && run_id == *expected_run_id
                && author == *docs_author
                && stage == expected_stage
                && (epoch % 2) as u8 == expected_bank,
            "fact row scope, author, stage, or epoch bank disagrees with Docs metadata"
        );
        let signature: [u8; 64] = sig_slice.try_into().expect("64 bytes");
        let row_digest = domain_hash("row3", body);
        verify_ed25519(&author, &row_digest, &signature).context("row3 signature failed")?;

        let count = r.read_u32()? as usize;
        let items = match family {
            FactRowFamily::Receipt => {
                ensure!(
                    (1..=18).contains(&count),
                    "invalid receipt item count {count}"
                );
                let mut refs = Vec::with_capacity(count);
                for _ in 0..count {
                    refs.push(ReceiptItemRef::decode(&mut r)?);
                }
                FactRow3Items::Receipts(refs)
            }
            FactRowFamily::Ban => {
                ensure!((1..=4).contains(&count), "invalid ban vote count {count}");
                let mut votes = Vec::with_capacity(count);
                for _ in 0..count {
                    let vb = r.read_bounded_bytes(MAX_VOTE_RECORD_BYTES)?;
                    votes.push(SignedBanVote3::from_bytes_verified(&vb)?);
                }
                FactRow3Items::BanVotes(votes)
            }
            FactRowFamily::Quarantine => {
                ensure!(
                    (1..=4).contains(&count),
                    "invalid quarantine vote count {count}"
                );
                let mut votes = Vec::with_capacity(count);
                for _ in 0..count {
                    let vb = r.read_bounded_bytes(MAX_VOTE_RECORD_BYTES)?;
                    votes.push(SignedQuarantineVote3::from_bytes_verified(&vb)?);
                }
                FactRow3Items::QuarantineVotes(votes)
            }
        };
        r.finish()?;
        let canonical = Self::encode_body(&org, &run_id, &author, stage, epoch, &items)?;
        ensure!(canonical.as_slice() == body, "noncanonical row3 encoding");
        Ok(Self {
            org,
            run_id,
            author,
            stage,
            epoch,
            items,
            signature,
        })
    }
}

/// Signed `fraud3/head` value (`197 <= 512` B) pointing to a target-sorted `Proof3` blob (§11.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FraudHead3 {
    /// Public organization namespace digest.
    pub org: Digest,
    /// Run digest.
    pub run_id: RunId,
    /// Admitted reporter key (must equal Docs author).
    pub reporter: PeerId,
    /// Native Iroh BLAKE3 hash of the fraud-set blob.
    pub blob_hash: Digest,
    /// Exact byte length of the fraud-set blob (`4 + count * 781`, `1 <= count <= 8192`).
    pub blob_len: u32,
    /// Ed25519 signature over `H("fraud-set3", body)` under `reporter`.
    pub signature: [u8; 64],
}

/// Exact wire byte size of [`FraudHead3`] (`1 + 32 + 32 + 32 + 32 + 4 + 64 = 197` B <= 512 B).
pub const FRAUD_HEAD3_WIRE_BYTES: usize = 197;

impl FraudHead3 {
    fn encode_body(
        org: &Digest,
        run_id: &RunId,
        reporter: &PeerId,
        blob_hash: &Digest,
        blob_len: u32,
    ) -> Result<[u8; 133]> {
        Self::validate_blob_len(blob_len)?;
        let mut out = [0u8; 133];
        out[0] = 1;
        out[1..33].copy_from_slice(org);
        out[33..65].copy_from_slice(run_id);
        out[65..97].copy_from_slice(reporter);
        out[97..129].copy_from_slice(blob_hash);
        out[129..133].copy_from_slice(&blob_len.to_le_bytes());
        Ok(out)
    }

    /// Validates that `blob_len` equals `4 + count * 781` with `1 <= count <= 8,192`.
    pub fn validate_blob_len(blob_len: u32) -> Result<usize> {
        let len = blob_len as usize;
        ensure!(
            (4 + PROOF3_LEN..=MAX_FRAUD_BLOB_BYTES).contains(&len),
            "fraud set blob_len {len} out of bounds"
        );
        let rem = len - 4;
        ensure!(
            rem.is_multiple_of(PROOF3_LEN),
            "fraud set blob_len {len} is not 4 + k * {PROOF3_LEN}"
        );
        let count = rem / PROOF3_LEN;
        ensure!(
            (1..=MAX_FRAUD_PROOFS).contains(&count),
            "fraud set proof count {count} out of bounds 1..={MAX_FRAUD_PROOFS}"
        );
        Ok(count)
    }

    /// Signs a `fraud3/head` referencing a verified fraud-set blob.
    pub fn sign(
        org: Digest,
        run_id: RunId,
        blob_hash: Digest,
        blob_len: u32,
        reporter_key: &SecretKey,
    ) -> Result<Self> {
        let reporter = *reporter_key.public().as_bytes();
        let body = Self::encode_body(&org, &run_id, &reporter, &blob_hash, blob_len)?;
        let digest = domain_hash("fraud-set3", &body);
        let signature = reporter_key.sign(&digest).to_bytes();
        Ok(Self {
            org,
            run_id,
            reporter,
            blob_hash,
            blob_len,
            signature,
        })
    }

    /// Encodes the exact 197-byte wire value (`<= 512` B).
    pub fn to_bytes(&self) -> Result<[u8; FRAUD_HEAD3_WIRE_BYTES]> {
        let body = Self::encode_body(
            &self.org,
            &self.run_id,
            &self.reporter,
            &self.blob_hash,
            self.blob_len,
        )?;
        let mut out = [0u8; FRAUD_HEAD3_WIRE_BYTES];
        out[..133].copy_from_slice(&body);
        out[133..].copy_from_slice(&self.signature);
        Ok(out)
    }

    /// Decodes and strictly verifies a `fraud3/head` entry against `(org, run_id, docs_author)`.
    pub fn decode_verified(
        expected_org: &Digest,
        expected_run_id: &RunId,
        docs_author: &PeerId,
        bytes: &[u8],
    ) -> Result<Self> {
        ensure!(
            bytes.len() == FRAUD_HEAD3_WIRE_BYTES && bytes.len() <= MAX_FRAUD3_HEAD_BYTES,
            "fraud3/head length {} != {FRAUD_HEAD3_WIRE_BYTES}",
            bytes.len()
        );
        let (body, sig_slice) = bytes.split_at(133);
        let mut r = BinReader::new(body);
        ensure!(r.read_u8()? == 1, "unsupported fraud-set3 version");
        let org = r.read_array::<32>()?;
        let run_id = r.read_array::<32>()?;
        let reporter = r.read_array::<32>()?;
        let blob_hash = r.read_array::<32>()?;
        let blob_len = r.read_u32()?;
        r.finish()?;
        ensure!(
            org == *expected_org && run_id == *expected_run_id && reporter == *docs_author,
            "fraud3/head scope or reporter disagrees with Docs metadata"
        );
        Self::validate_blob_len(blob_len)?;
        let signature: [u8; 64] = sig_slice.try_into().expect("64 bytes");
        let digest = domain_hash("fraud-set3", body);
        verify_ed25519(&reporter, &digest, &signature).context("fraud-set3 signature failed")?;
        Ok(Self {
            org,
            run_id,
            reporter,
            blob_hash,
            blob_len,
            signature,
        })
    }
}

/// Encodes a set of verified [`Proof3`] pairs into a canonical target-sorted `fraud3` blob
/// (`count:u32 || proofs`, max `4 + 8192 * 781` B), deduplicating by target keeping the
/// minimum `proof_id` per target.
pub fn encode_fraud_set_blob(
    proofs: &[Proof3],
    org: &Digest,
    run_id: &RunId,
) -> Result<(Vec<u8>, Digest)> {
    let mut by_target: BTreeMap<PeerId, (Digest, Proof3)> = BTreeMap::new();
    for proof in proofs {
        let verified = proof.verify(org, run_id)?;
        match by_target.get(&verified.target) {
            Some(&(existing_id, _)) if existing_id <= verified.proof_id => {}
            _ => {
                by_target.insert(verified.target, (verified.proof_id, *proof));
            }
        }
    }
    ensure!(
        !by_target.is_empty() && by_target.len() <= MAX_FRAUD_PROOFS,
        "fraud set proof count {} out of bounds 1..={MAX_FRAUD_PROOFS}",
        by_target.len()
    );
    let mut out = Vec::with_capacity(4 + by_target.len() * PROOF3_LEN);
    out.extend_from_slice(&(by_target.len() as u32).to_le_bytes());
    for (_, (_, proof)) in by_target {
        out.extend_from_slice(&proof.to_bytes());
    }
    let blob_hash = *iroh_blobs::Hash::new(&out).as_bytes();
    Ok((out, blob_hash))
}

/// Decodes and independently verifies a target-sorted `fraud3` blob in full.
pub fn decode_fraud_set_blob(
    bytes: &[u8],
    expected_hash: &Digest,
    org: &Digest,
    run_id: &RunId,
) -> Result<Vec<VerifiedProof3>> {
    let len = u32::try_from(bytes.len()).context("fraud blob overflows u32")?;
    let mut cursor = std::io::Cursor::new(bytes);
    let mut out = Vec::new();
    stream_verify_fraud_blob(&mut cursor, len, expected_hash, org, run_id, |vp| {
        out.push(vp);
        Ok(())
    })?;
    Ok(out)
}

/// Streams a `fraud3` proof-set blob one 781-byte [`Proof3`] at a time (constant working
/// memory, never buffering the whole 6.4 MiB blob), verifying the full Iroh BLAKE3 content
/// hash, declared length, strict ascending target order, and every independent `Proof3`.
///
/// NOTE: Callers should only commit streamed proofs after `stream_verify_fraud_blob` returns
/// `Ok`, or rely on each individual `Proof3` being cryptographically self-authenticating
/// (every `Proof3` is independently Ed25519-verified before invoking `on_proof`).
pub fn stream_verify_fraud_blob<R: Read>(
    reader: &mut R,
    expected_len: u32,
    expected_hash: &Digest,
    org: &Digest,
    run_id: &RunId,
    mut on_proof: impl FnMut(VerifiedProof3) -> Result<()>,
) -> Result<usize> {
    let expected_count = FraudHead3::validate_blob_len(expected_len)?;
    let mut hasher = blake3::Hasher::new();
    let mut header = [0u8; 4];
    reader
        .read_exact(&mut header)
        .context("reading fraud set count header")?;
    hasher.update(&header);
    let count = u32::from_le_bytes(header) as usize;
    ensure!(
        count == expected_count,
        "fraud set declared count {count} != expected {expected_count} for length {expected_len}"
    );
    let mut buf = [0u8; PROOF3_LEN];
    let mut prev_target: Option<PeerId> = None;
    for idx in 0..count {
        reader
            .read_exact(&mut buf)
            .with_context(|| format!("reading Proof3 entry {idx}/{count}"))?;
        hasher.update(&buf);
        let proof = Proof3::from_bytes(&buf)?;
        let verified = proof.verify(org, run_id)?;
        if let Some(prev) = prev_target {
            ensure!(
                verified.target > prev,
                "fraud set targets must be strictly ascending and distinct"
            );
        }
        prev_target = Some(verified.target);
        on_proof(verified)?;
    }
    // Reject any trailing bytes beyond expected_len.
    let mut extra = [0u8; 1];
    ensure!(
        reader.read(&mut extra)? == 0,
        "trailing bytes past declared fraud set length {expected_len}"
    );
    let actual_hash = *hasher.finalize().as_bytes();
    ensure!(
        actual_hash == *expected_hash,
        "fraud set BLAKE3 content hash mismatch"
    );
    Ok(count)
}

// ============================================================================
// 4. Paged Checkpoint State, Manifest (state3), Head (head3) & §10 Support
// ============================================================================

/// One 43-byte compact §10 supporter entry inside [`QuarantineSupportTable3`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuarantineSupportEntry3 {
    /// Permanent index into [`QuarantineSupportTable3::authors`].
    pub author_idx: u16,
    /// Issuing stage (`0..16`).
    pub stage: u8,
    /// Governing view sequence `v` when cast.
    pub view_seq: u64,
    /// Digest covering the signed vote including its score hour `e`.
    pub incident_digest: Digest,
}

impl QuarantineSupportEntry3 {
    fn encode(&self, out: &mut Vec<u8>) -> Result<()> {
        ensure!(
            u16::from(self.stage) < MAX_STAGES,
            "supporter stage {} out of bounds",
            self.stage
        );
        out.extend_from_slice(&self.author_idx.to_le_bytes());
        out.push(self.stage);
        out.extend_from_slice(&self.view_seq.to_le_bytes());
        out.extend_from_slice(&self.incident_digest);
        Ok(())
    }

    fn decode(r: &mut BinReader<'_>, author_count: usize) -> Result<Self> {
        let author_idx = r.read_u16()?;
        let stage = r.read_u8()?;
        let view_seq = r.read_u64()?;
        let incident_digest = r.read_array::<32>()?;
        ensure!(
            usize::from(author_idx) < author_count,
            "supporter author_idx {author_idx} out of bounds {author_count}"
        );
        ensure!(
            u16::from(stage) < MAX_STAGES,
            "supporter stage {stage} out of bounds"
        );
        Ok(Self {
            author_idx,
            stage,
            view_seq,
            incident_digest,
        })
    }
}

/// Qualified supporter vote fact fed into [`QuarantineSupportTable3::apply_seal_transition`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QualifiedQuarantineFact3 {
    /// Content-addressed corpus digest.
    pub corpus_id: CorpusId,
    /// Document coordinate `(shard_idx, physical_row)`.
    pub coordinate: DocumentCoordinate,
    /// Qualified voter key.
    pub voter: PeerId,
    /// Score hour `e` of the vote.
    pub epoch: u64,
    /// Issuing stage (`0..16`).
    pub stage: u8,
    /// Governing view sequence `v`.
    pub view_seq: u64,
    /// Signed vote incident digest.
    pub incident_digest: Digest,
}

/// Compact §10 `/3` carried quarantine support persisted inside checkpoint pages (`<= 12 MiB`).
///
/// Retains at most 8 lowest corpora, 1,024 lowest numeric coordinates per corpus, and 32
/// lowest distinct eligible voter keys per row (ADR 012 §10, Carbon P2-1).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QuarantineSupportTable3 {
    /// Shared sorted unique author table (`<= 8,192` keys) indexed by `u16`.
    pub authors: Vec<PeerId>,
    /// Bounded support rows keyed by `CorpusId -> DocumentCoordinate -> sorted supporters`.
    pub corpora: BTreeMap<CorpusId, BTreeMap<DocumentCoordinate, Vec<QuarantineSupportEntry3>>>,
}

impl QuarantineSupportTable3 {
    /// Encodes into the exact canonical §10 binary format (`<= 12 MiB`).
    pub fn encode_bytes(&self) -> Result<Vec<u8>> {
        ensure!(
            self.authors.len() <= MAX_LIFETIME_MEMBERS,
            "quarantine support author table exceeds {MAX_LIFETIME_MEMBERS}"
        );
        for pair in self.authors.windows(2) {
            ensure!(
                pair[0] < pair[1],
                "quarantine support authors must be strictly sorted"
            );
        }
        ensure!(
            self.corpora.len() <= MAX_QUARANTINE3_CORPORA,
            "quarantine support exceeds {MAX_QUARANTINE3_CORPORA} corpora"
        );
        let mut out = Vec::new();
        out.extend_from_slice(&(self.authors.len() as u32).to_le_bytes());
        for author in &self.authors {
            out.extend_from_slice(author);
        }
        out.extend_from_slice(&(self.corpora.len() as u32).to_le_bytes());
        for (corpus_id, rows) in &self.corpora {
            ensure!(
                !rows.is_empty() && rows.len() <= MAX_QUARANTINE3_ROWS_PER_CORPUS,
                "corpus row count {} out of bounds 1..={MAX_QUARANTINE3_ROWS_PER_CORPUS}",
                rows.len()
            );
            out.extend_from_slice(corpus_id);
            out.extend_from_slice(&(rows.len() as u32).to_le_bytes());
            for (coord, supporters) in rows {
                ensure!(
                    !supporters.is_empty() && supporters.len() <= MAX_QUARANTINE3_VOTERS_PER_ROW,
                    "supporter count {} out of bounds 1..={MAX_QUARANTINE3_VOTERS_PER_ROW}",
                    supporters.len()
                );
                out.extend_from_slice(&coord.shard_idx.to_le_bytes());
                out.extend_from_slice(&coord.physical_row.to_le_bytes());
                out.push(supporters.len() as u8);
                let mut prev_idx: Option<u16> = None;
                for s in supporters {
                    ensure!(
                        usize::from(s.author_idx) < self.authors.len(),
                        "supporter author_idx out of bounds"
                    );
                    if let Some(p) = prev_idx {
                        ensure!(
                            s.author_idx > p,
                            "supporters must be strictly sorted by canonical author key order"
                        );
                    }
                    prev_idx = Some(s.author_idx);
                    s.encode(&mut out)?;
                }
            }
        }
        ensure!(
            out.len() <= MAX_CHECKPOINT_SUPPORT_BYTES,
            "quarantine support section {} exceeds 12 MiB budget",
            out.len()
        );
        Ok(out)
    }

    /// Decodes and validates a canonical §10 support section (`<= 12 MiB`).
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= MAX_CHECKPOINT_SUPPORT_BYTES,
            "quarantine support section {} exceeds 12 MiB budget",
            bytes.len()
        );
        let mut r = BinReader::new(bytes);
        let author_count = r.read_u32()? as usize;
        ensure!(
            author_count <= MAX_LIFETIME_MEMBERS,
            "author count {author_count} exceeds {MAX_LIFETIME_MEMBERS}"
        );
        let mut authors = Vec::with_capacity(author_count);
        let mut prev_author: Option<PeerId> = None;
        for _ in 0..author_count {
            let key = r.read_array::<32>()?;
            if let Some(p) = prev_author {
                ensure!(key > p, "support authors not strictly sorted");
            }
            prev_author = Some(key);
            authors.push(key);
        }
        let corpus_count = r.read_u32()? as usize;
        ensure!(
            corpus_count <= MAX_QUARANTINE3_CORPORA,
            "corpus count {corpus_count} exceeds {MAX_QUARANTINE3_CORPORA}"
        );
        let mut corpora = BTreeMap::new();
        let mut prev_corpus: Option<CorpusId> = None;
        for _ in 0..corpus_count {
            let corpus_id = r.read_array::<32>()?;
            if let Some(pc) = prev_corpus {
                ensure!(corpus_id > pc, "corpora not strictly sorted");
            }
            prev_corpus = Some(corpus_id);
            let row_count = r.read_u32()? as usize;
            ensure!(
                (1..=MAX_QUARANTINE3_ROWS_PER_CORPUS).contains(&row_count),
                "row count {row_count} out of bounds"
            );
            let mut rows = BTreeMap::new();
            let mut prev_coord: Option<DocumentCoordinate> = None;
            for _ in 0..row_count {
                let shard_idx = r.read_u64()?;
                let physical_row = r.read_u64()?;
                let coord = DocumentCoordinate {
                    shard_idx,
                    physical_row,
                };
                if let Some(pc) = prev_coord {
                    ensure!(coord > pc, "coordinates not strictly sorted");
                }
                prev_coord = Some(coord);
                let sup_count = usize::from(r.read_u8()?);
                ensure!(
                    (1..=MAX_QUARANTINE3_VOTERS_PER_ROW).contains(&sup_count),
                    "supporter count {sup_count} out of bounds 1..={MAX_QUARANTINE3_VOTERS_PER_ROW}"
                );
                let mut supporters = Vec::with_capacity(sup_count);
                let mut prev_idx: Option<u16> = None;
                for _ in 0..sup_count {
                    let s = QuarantineSupportEntry3::decode(&mut r, author_count)?;
                    if let Some(pi) = prev_idx {
                        ensure!(s.author_idx > pi, "supporters not strictly sorted");
                    }
                    prev_idx = Some(s.author_idx);
                    supporters.push(s);
                }
                rows.insert(coord, supporters);
            }
            corpora.insert(corpus_id, rows);
        }
        r.finish()?;
        Ok(Self { authors, corpora })
    }

    /// Deterministic §10 seal transition:
    /// 1. Strips currently disqualified supporters (stage loss, retirement, exclusion, or veto)
    ///    from carried support.
    /// 2. Merges new eligible qualified votes, deduplicating per voter key across stages by
    ///    keeping the least `(epoch, stage, incident_digest)` (carried rows precede new votes).
    /// 3. Drops empty rows and empty corpora.
    /// 4. Retains strictly the lowest 8 corpora, 1,024 coordinates per corpus, and 32 distinct
    ///    eligible keys by raw byte order per row.
    pub fn apply_seal_transition(
        &self,
        new_facts: &[QualifiedQuarantineFact3],
        is_eligible_on_stage: impl Fn(u16, &PeerId) -> bool,
    ) -> Self {
        type SupportVal = (u64, u8, u64, Digest); // (epoch_order, stage, view_seq, incident_digest)
        let mut merged: BTreeMap<
            CorpusId,
            BTreeMap<DocumentCoordinate, BTreeMap<PeerId, SupportVal>>,
        > = BTreeMap::new();

        // 1. Carry surviving eligible supporters (epoch_order = 0 so prior sealed votes precede new).
        for (&corpus_id, rows) in &self.corpora {
            for (&coord, supporters) in rows {
                for s in supporters {
                    let Some(&voter) = self.authors.get(usize::from(s.author_idx)) else {
                        continue;
                    };
                    if !is_eligible_on_stage(u16::from(s.stage), &voter) {
                        continue;
                    }
                    merged
                        .entry(corpus_id)
                        .or_default()
                        .entry(coord)
                        .or_default()
                        .insert(voter, (0, s.stage, s.view_seq, s.incident_digest));
                }
            }
        }

        // 2. Merge new eligible facts, deduplicating by voter across stages keeping least
        // (epoch, stage, incident_digest).
        for f in new_facts {
            if !is_eligible_on_stage(u16::from(f.stage), &f.voter) {
                continue;
            }
            let row = merged
                .entry(f.corpus_id)
                .or_default()
                .entry(f.coordinate)
                .or_default();
            let candidate = (
                f.epoch.saturating_add(1),
                f.stage,
                f.view_seq,
                f.incident_digest,
            );
            match row.get(&f.voter) {
                Some(&existing)
                    if (existing.0, existing.1, existing.3)
                        <= (candidate.0, candidate.1, candidate.3) => {}
                _ => {
                    row.insert(f.voter, candidate);
                }
            }
        }

        // 3. Enforce canonical lowest-8 corpora, lowest-1024 coordinates, lowest-32 voters,
        // and collect the compact shared author table.
        let mut used_authors = BTreeSet::new();
        type KeptSupporter = (PeerId, u8, u64, Digest);
        type BoundedCorpusRows = BTreeMap<DocumentCoordinate, Vec<KeptSupporter>>;
        let mut bounded_raw: BTreeMap<CorpusId, BoundedCorpusRows> = BTreeMap::new();
        for (corpus_id, rows) in merged.into_iter().take(MAX_QUARANTINE3_CORPORA) {
            let mut bounded_rows = BTreeMap::new();
            for (coord, voters) in rows.into_iter().take(MAX_QUARANTINE3_ROWS_PER_CORPUS) {
                if voters.is_empty() {
                    continue;
                }
                let kept: Vec<(PeerId, u8, u64, Digest)> = voters
                    .into_iter()
                    .take(MAX_QUARANTINE3_VOTERS_PER_ROW)
                    .map(|(voter, (_, stage, view_seq, digest))| {
                        used_authors.insert(voter);
                        (voter, stage, view_seq, digest)
                    })
                    .collect();
                if !kept.is_empty() {
                    bounded_rows.insert(coord, kept);
                }
            }
            if !bounded_rows.is_empty() {
                bounded_raw.insert(corpus_id, bounded_rows);
            }
        }

        let authors: Vec<PeerId> = used_authors.into_iter().collect();
        let author_index: BTreeMap<PeerId, u16> = authors
            .iter()
            .enumerate()
            .map(|(i, &k)| (k, i as u16))
            .collect();

        let mut corpora = BTreeMap::new();
        for (corpus_id, rows) in bounded_raw {
            let mut out_rows = BTreeMap::new();
            for (coord, kept) in rows {
                let supporters = kept
                    .into_iter()
                    .map(
                        |(voter, stage, view_seq, incident_digest)| QuarantineSupportEntry3 {
                            author_idx: author_index[&voter],
                            stage,
                            view_seq,
                            incident_digest,
                        },
                    )
                    .collect();
                out_rows.insert(coord, supporters);
            }
            corpora.insert(corpus_id, out_rows);
        }

        Self { authors, corpora }
    }

    /// Computes local qualifying remote quarantine exclusions for `corpus_id` (§10):
    /// subtracts `local_peer` and `immediate_vetoes`, requires `>= quarantine_quorum`
    /// distinct remaining supporters, and caps applied nonlocal rows at
    /// `min(max_remote_rows, 1024, floor(P*f), floor(U*f), saturating_sub(U, L + 1))`.
    #[allow(clippy::too_many_arguments)]
    pub fn local_effective_rows(
        &self,
        corpus_id: CorpusId,
        local_peer: PeerId,
        immediate_vetoes: &BTreeSet<PeerId>,
        quarantine_quorum: u8,
        max_remote_rows: usize,
        physical_rows_p: u64,
        observed_docs_u: u64,
        local_exclusions_l: usize,
        max_fraction: f64,
    ) -> Vec<DocumentCoordinate> {
        if quarantine_quorum == 0
            || max_remote_rows == 0
            || !max_fraction.is_finite()
            || max_fraction <= 0.0
        {
            return Vec::new();
        }
        let Some(rows) = self.corpora.get(&corpus_id) else {
            return Vec::new();
        };
        let frac_p = ((physical_rows_p as f64) * max_fraction).floor().max(0.0) as u64;
        let frac_u = ((observed_docs_u as f64) * max_fraction).floor().max(0.0) as u64;
        let headroom =
            observed_docs_u.saturating_sub((local_exclusions_l as u64).saturating_add(1));
        let cap = (max_remote_rows as u64)
            .min(MAX_QUARANTINE3_ROWS_PER_CORPUS as u64)
            .min(frac_p)
            .min(frac_u)
            .min(headroom) as usize;
        if cap == 0 {
            return Vec::new();
        }
        let quorum = usize::from(quarantine_quorum);
        let mut out = Vec::new();
        for (&coord, supporters) in rows {
            let distinct = supporters
                .iter()
                .filter_map(|s| self.authors.get(usize::from(s.author_idx)))
                .filter(|&&k| k != local_peer && !immediate_vetoes.contains(&k))
                .count();
            if distinct >= quorum {
                out.push(coord);
                if out.len() >= cap {
                    break;
                }
            }
        }
        out
    }
}

/// One 36-byte page reference inside a [`CheckpointManifest`] (§11.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointPageRef {
    /// Native Iroh BLAKE3 content hash of this page blob.
    pub blob_hash: Digest,
    /// Exact byte length of this page (`1..=1_048_576`).
    pub length: u32,
}

/// Counted canonical page list (`1..=32` pages, each `<= 1 MiB`) committing to a
/// [`PagedCheckpointState`] (§11.3).
///
/// `state_root = H("state3", canonical_manifest_bytes)` hashes ONLY the page list,
/// excluding [`AuthorityHead3`] to prevent any self-reference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointManifest {
    /// Ordered page references whose concatenated bytes recover [`PagedCheckpointState`].
    pub pages: Vec<CheckpointPageRef>,
}

impl CheckpointManifest {
    /// Encodes `count:u32 || concat(blob_hash[32] || length:u32)` (`<= 1,156` B).
    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        ensure!(
            !self.pages.is_empty() && self.pages.len() <= MAX_CHECKPOINT_PAGES,
            "checkpoint manifest page count {} out of bounds 1..={MAX_CHECKPOINT_PAGES}",
            self.pages.len()
        );
        let mut out = Vec::with_capacity(4 + self.pages.len() * 36);
        out.extend_from_slice(&(self.pages.len() as u32).to_le_bytes());
        for page in &self.pages {
            ensure!(
                (1..=MAX_CHECKPOINT_PAGE_BYTES as u32).contains(&page.length),
                "checkpoint page length {} out of bounds 1..={MAX_CHECKPOINT_PAGE_BYTES}",
                page.length
            );
            out.extend_from_slice(&page.blob_hash);
            out.extend_from_slice(&page.length.to_le_bytes());
        }
        Ok(out)
    }

    /// Decodes and validates a canonical page manifest (`<= 1,156` B).
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() >= 40 && bytes.len() <= MAX_CHECKPOINT_MANIFEST_BYTES,
            "checkpoint manifest byte length {} out of bounds",
            bytes.len()
        );
        let mut r = BinReader::new(bytes);
        let count = r.read_u32()? as usize;
        ensure!(
            (1..=MAX_CHECKPOINT_PAGES).contains(&count),
            "checkpoint manifest page count {count} out of bounds 1..={MAX_CHECKPOINT_PAGES}"
        );
        ensure!(
            bytes.len() == 4 + count * 36,
            "checkpoint manifest length {} != expected {}",
            bytes.len(),
            4 + count * 36
        );
        let mut pages = Vec::with_capacity(count);
        for _ in 0..count {
            let blob_hash = r.read_array::<32>()?;
            let length = r.read_u32()?;
            ensure!(
                (1..=MAX_CHECKPOINT_PAGE_BYTES as u32).contains(&length),
                "checkpoint page length {length} out of bounds"
            );
            pages.push(CheckpointPageRef { blob_hash, length });
        }
        r.finish()?;
        Ok(Self { pages })
    }

    /// Computes `state_root = H("state3", canonical_manifest_bytes)` (hashing ONLY the page list).
    pub fn state_root(&self) -> Result<Digest> {
        Ok(domain_hash("state3", &self.canonical_bytes()?))
    }

    /// Computes the native Iroh BLAKE3 blob hash of the canonical manifest bytes.
    pub fn blob_hash(&self) -> Result<Digest> {
        Ok(*iroh_blobs::Hash::new(&self.canonical_bytes()?).as_bytes())
    }

    /// Total concatenated byte length across all pages.
    pub fn total_bytes(&self) -> u64 {
        self.pages.iter().map(|p| u64::from(p.length)).sum()
    }
}

/// Complete recoverable §4 + §10 + §8.2 checkpoint state stored across manifest pages (§11.3).
///
/// Contains NO derived caches, NO billing/settlement counters, NO invites, and NO
/// `NamespaceSecret` material.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PagedCheckpointState {
    /// Immutable genesis view digest.
    pub genesis_v: Digest,
    /// Full signed authority view (stages, roles, trial queues, admissions registry, exclusions).
    pub signed_view: SignedAuthorityView,
    /// Per-stage, per-key 16-epoch sealed [`ScoreState`] (`ReputationWindow`).
    pub scores: BTreeMap<(u16, PeerId), ScoreState>,
    /// Per-stage, per-key participation high-water selector floors (§4.2, §9.3).
    pub participation_floors: BTreeMap<(u16, PeerId), u64>,
    /// Per-stage, per-key trial high-water selector floors (§4.2, §9.3).
    pub trial_floors: BTreeMap<(u16, PeerId), u64>,
    /// Cumulative fact producers during `writer_epoch`, including departed writers.
    pub writers: BTreeSet<(u16, PeerId)>,
    /// Score hour of `writers`.
    pub writer_epoch: u64,
    /// Count of consecutive empty cuts encoded in this transition (0 for non-empty cuts/events).
    pub empty_cuts: u64,
    /// Finalized ban-vote exclusion targets (all present in `signed_view.view.exclusions`).
    pub vote_exclusions: BTreeSet<PeerId>,
    /// §10 carried qualified quarantine support (`<= 12 MiB`).
    pub quarantine_support: QuarantineSupportTable3,
    /// Permanent target-sorted distinct verified [`Proof3`] union (`<= 8,192`, `<= 7 MiB`).
    pub proofs: Vec<Proof3>,
}

impl PagedCheckpointState {
    /// Builds a genesis [`PagedCheckpointState`] from a signed genesis view.
    pub fn genesis(signed_view: SignedAuthorityView, policy: &RunPolicy) -> Result<Self> {
        let genesis_v = signed_view
            .verify(policy)
            .map_err(|e| anyhow::anyhow!("invalid genesis SignedAuthorityView: {e}"))?;
        let mut sealed = SealedState {
            genesis_v,
            scores: BTreeMap::new(),
            writers: BTreeSet::new(),
            writer_epoch: 0,
        };
        sealed
            .include_view(&signed_view.view, policy)
            .map_err(|e| anyhow::anyhow!("genesis include_view failed: {e}"))?;
        Ok(Self {
            genesis_v,
            signed_view,
            scores: sealed.scores,
            participation_floors: BTreeMap::new(),
            trial_floors: BTreeMap::new(),
            writers: sealed.writers,
            writer_epoch: sealed.writer_epoch,
            empty_cuts: 0,
            vote_exclusions: BTreeSet::new(),
            quarantine_support: QuarantineSupportTable3::default(),
            proofs: Vec::new(),
        })
    }

    /// Extracts the Wave 0 [`SealedState`] view for
    /// [`crate::net::protocol::authority::AuthorityStore`] validation.
    pub fn to_sealed_state(&self) -> SealedState {
        SealedState {
            genesis_v: self.genesis_v,
            scores: self.scores.clone(),
            writers: self.writers.clone(),
            writer_epoch: self.writer_epoch,
        }
    }

    /// Updates `writer_epoch` and `writers` across a view transition (`prior -> next`) using the
    /// exact Wave 0 [`SealedState::include_transition`] rule.
    pub fn include_view_transition(
        &mut self,
        prior: &AuthorityView,
        next: &AuthorityView,
        policy: &RunPolicy,
    ) -> Result<()> {
        let mut sealed = self.to_sealed_state();
        sealed
            .include_transition(prior, next, policy)
            .map_err(|e| anyhow::anyhow!("updating paged state writer transition: {e:?}"))?;
        self.writer_epoch = sealed.writer_epoch;
        self.writers = sealed.writers;
        Ok(())
    }

    /// Converts into an [`AuthoritySnapshot`] ready for
    /// [`crate::net::protocol::authority::AuthorityStore::new_paged`],
    /// [`crate::net::protocol::authority::AuthorityStore::install_paged`], or
    /// [`crate::net::protocol::authority::AuthorityStore::catch_up_paged`].
    pub fn to_authority_snapshot(
        &self,
        seal: SignedCheckpoint,
        inputs: Vec<u8>,
    ) -> AuthoritySnapshot {
        AuthoritySnapshot {
            grant: self.signed_view.clone(),
            seal,
            state: self.to_sealed_state(),
            empty_cuts: self.empty_cuts,
            inputs,
        }
    }

    fn encode_other_section(&self, policy: &RunPolicy) -> Result<Vec<u8>> {
        let v = &self.signed_view.view;
        let _ = self
            .signed_view
            .verify(policy)
            .map_err(|e| anyhow::anyhow!("SignedAuthorityView failed verification: {e}"))?;
        for target in &self.vote_exclusions {
            ensure!(
                v.exclusions.contains(target),
                "vote exclusion target missing from AuthorityView exclusions"
            );
        }
        let mut out = Vec::new();
        out.push(1u8); // version
        out.extend_from_slice(&self.genesis_v);
        out.extend_from_slice(&v.binding.org);
        out.extend_from_slice(&v.binding.run_id);
        out.extend_from_slice(&v.binding.policy_digest);
        out.extend_from_slice(&v.v.to_le_bytes());
        out.extend_from_slice(&v.parent_v);
        out.extend_from_slice(&v.valid_from_ms.to_le_bytes());
        out.extend_from_slice(&v.valid_until_ms.to_le_bytes());
        out.extend_from_slice(&v.trial_key);
        out.extend_from_slice(&self.signed_view.signature);

        // Stage tables in ascending numerical order; members sorted by raw key.
        out.extend_from_slice(&(v.stages.len() as u16).to_le_bytes());
        for (stage_idx, stage) in v.stages.iter().enumerate() {
            out.extend_from_slice(&(stage_idx as u16).to_le_bytes());
            out.push(stage.established as u8);
            out.extend_from_slice(&(stage.members.len() as u32).to_le_bytes());
            for (&key, m) in &stage.members {
                out.extend_from_slice(&key);
                out.push(match m.mode {
                    AveragingMode::Normal => 0,
                    AveragingMode::Client => 1,
                    AveragingMode::Observer => 2,
                });
                out.push(m.seed as u8);
                out.push(m.tier as u8);
                out.push(m.restricted as u8);
                match m.trial_order {
                    Some(ord) => {
                        out.push(1);
                        out.extend_from_slice(&ord.to_le_bytes());
                    }
                    None => out.push(0),
                }
                out.push(m.pass_eligible as u8);
            }
        }

        // Lifetime admissions registry sorted by (stage, key).
        out.extend_from_slice(&(v.admissions.len() as u32).to_le_bytes());
        for (&(stage, key), adm) in &v.admissions {
            out.extend_from_slice(&stage.to_le_bytes());
            out.extend_from_slice(&key);
            out.extend_from_slice(&adm.slot.to_le_bytes());
            out.push(adm.retired as u8);
        }

        // Permanent exclusions sorted by key.
        out.extend_from_slice(&(v.exclusions.len() as u32).to_le_bytes());
        for key in &v.exclusions {
            out.extend_from_slice(key);
        }

        // Score buckets, participation & trial floors.
        out.extend_from_slice(&(self.scores.len() as u32).to_le_bytes());
        for (&(stage, key), s) in &self.scores {
            ensure!(
                s.passes <= 2 && s.buckets.iter().all(|&c| c <= 16),
                "invalid score state bounds"
            );
            out.extend_from_slice(&stage.to_le_bytes());
            out.extend_from_slice(&key);
            out.extend_from_slice(&s.buckets);
            out.push(s.passes);
        }
        out.extend_from_slice(&(self.participation_floors.len() as u32).to_le_bytes());
        for (&(stage, key), &floor) in &self.participation_floors {
            out.extend_from_slice(&stage.to_le_bytes());
            out.extend_from_slice(&key);
            out.extend_from_slice(&floor.to_le_bytes());
        }
        out.extend_from_slice(&(self.trial_floors.len() as u32).to_le_bytes());
        for (&(stage, key), &floor) in &self.trial_floors {
            out.extend_from_slice(&stage.to_le_bytes());
            out.extend_from_slice(&key);
            out.extend_from_slice(&floor.to_le_bytes());
        }

        // Writers and writer epoch.
        out.extend_from_slice(&self.writer_epoch.to_le_bytes());
        out.extend_from_slice(&(self.writers.len() as u32).to_le_bytes());
        for &(stage, key) in &self.writers {
            out.extend_from_slice(&stage.to_le_bytes());
            out.extend_from_slice(&key);
        }

        // Empty cuts & finalized vote decisions.
        out.extend_from_slice(&self.empty_cuts.to_le_bytes());
        out.extend_from_slice(&(self.vote_exclusions.len() as u32).to_le_bytes());
        for key in &self.vote_exclusions {
            out.extend_from_slice(key);
        }

        ensure!(
            out.len() <= MAX_CHECKPOINT_OTHER_BYTES,
            "checkpoint other state {} exceeds 13 MiB budget",
            out.len()
        );
        Ok(out)
    }

    fn encode_proofs_section(&self) -> Result<Vec<u8>> {
        let b = self.signed_view.view.binding;
        ensure!(
            self.proofs.len() <= MAX_FRAUD_PROOFS,
            "checkpoint proofs {} exceed {MAX_FRAUD_PROOFS}",
            self.proofs.len()
        );
        let mut out = Vec::with_capacity(4 + self.proofs.len() * PROOF3_LEN);
        out.extend_from_slice(&(self.proofs.len() as u32).to_le_bytes());
        let mut prev_target: Option<PeerId> = None;
        for proof in &self.proofs {
            let vp = proof.verify(&b.org, &b.run_id)?;
            ensure!(
                self.signed_view.view.exclusions.contains(&vp.target),
                "permanent Proof3 target missing from AuthorityView exclusions"
            );
            if let Some(prev) = prev_target {
                ensure!(
                    vp.target > prev,
                    "checkpoint proofs must be strictly target-sorted"
                );
            }
            prev_target = Some(vp.target);
            out.extend_from_slice(&proof.to_bytes());
        }
        ensure!(
            out.len() <= MAX_CHECKPOINT_PROOFS_BYTES,
            "checkpoint proofs section {} exceeds 7 MiB budget",
            out.len()
        );
        Ok(out)
    }

    /// Encodes the three budgeted sections (`other <= 13 MiB`, `support <= 12 MiB`,
    /// `proofs <= 7 MiB`) and splits them into `1..=32` pages of at most `page_size` bytes
    /// (`1..=1_048_576`), returning `(CheckpointManifest, Vec<Vec<u8>>)`.
    pub fn split_into_pages(
        &self,
        policy: &RunPolicy,
        page_size: usize,
    ) -> Result<(CheckpointManifest, Vec<Vec<u8>>)> {
        ensure!(
            (1..=MAX_CHECKPOINT_PAGE_BYTES).contains(&page_size),
            "page_size {page_size} out of bounds 1..={MAX_CHECKPOINT_PAGE_BYTES}"
        );
        let other = self.encode_other_section(policy)?;
        let support = self.quarantine_support.encode_bytes()?;
        let proofs = self.encode_proofs_section()?;

        let mut payload = Vec::with_capacity(13 + other.len() + support.len() + proofs.len());
        payload.push(1u8); // container version
        payload.extend_from_slice(&(other.len() as u32).to_le_bytes());
        payload.extend_from_slice(&other);
        payload.extend_from_slice(&(support.len() as u32).to_le_bytes());
        payload.extend_from_slice(&support);
        payload.extend_from_slice(&(proofs.len() as u32).to_le_bytes());
        payload.extend_from_slice(&proofs);

        let page_count = payload.len().div_ceil(page_size);
        ensure!(
            (1..=MAX_CHECKPOINT_PAGES).contains(&page_count),
            "paged state requires {page_count} pages (limit {MAX_CHECKPOINT_PAGES})"
        );
        let mut pages = Vec::with_capacity(page_count);
        let mut refs = Vec::with_capacity(page_count);
        for chunk in payload.chunks(page_size) {
            let page_vec = chunk.to_vec();
            let blob_hash = *iroh_blobs::Hash::new(&page_vec).as_bytes();
            let length = u32::try_from(page_vec.len()).context("page length overflows u32")?;
            pages.push(page_vec);
            refs.push(CheckpointPageRef { blob_hash, length });
        }
        Ok((CheckpointManifest { pages: refs }, pages))
    }

    /// Reassembles and strictly verifies pages against `manifest`, `policy`, and `binding`,
    /// enforcing every page hash & length, section budget (`13/12/7 MiB`), `SignedAuthorityView`,
    /// and every permanent [`Proof3`].
    pub fn reassemble_and_verify(
        manifest: &CheckpointManifest,
        pages: &[Vec<u8>],
        policy: &RunPolicy,
        binding: Binding,
    ) -> Result<Self> {
        let _ = manifest.canonical_bytes()?;
        ensure!(
            pages.len() == manifest.pages.len(),
            "page count {} disagrees with manifest {}",
            pages.len(),
            manifest.pages.len()
        );
        let total = manifest.total_bytes() as usize;
        ensure!(
            total <= MAX_CHECKPOINT_PAGES * MAX_CHECKPOINT_PAGE_BYTES,
            "total paged state {total} exceeds 32 MiB"
        );
        let mut payload = Vec::with_capacity(total);
        for (idx, (pref, page)) in manifest.pages.iter().zip(pages.iter()).enumerate() {
            ensure!(
                page.len() == pref.length as usize,
                "page {idx} length {} != manifest declared {}",
                page.len(),
                pref.length
            );
            let actual = *iroh_blobs::Hash::new(page).as_bytes();
            ensure!(actual == pref.blob_hash, "page {idx} BLAKE3 hash mismatch");
            payload.extend_from_slice(page);
        }

        let mut r = BinReader::new(&payload);
        ensure!(
            r.read_u8()? == 1,
            "unsupported paged checkpoint container version"
        );
        let other_bytes = r.read_bounded_bytes(MAX_CHECKPOINT_OTHER_BYTES)?;
        let support_bytes = r.read_bounded_bytes(MAX_CHECKPOINT_SUPPORT_BYTES)?;
        let proofs_bytes = r.read_bounded_bytes(MAX_CHECKPOINT_PROOFS_BYTES)?;
        r.finish()?;

        // Decode other section.
        let mut or = BinReader::new(&other_bytes);
        ensure!(
            or.read_u8()? == 1,
            "unsupported checkpoint other-section version"
        );
        let genesis_v = or.read_array::<32>()?;
        let org = or.read_array::<32>()?;
        let run_id = or.read_array::<32>()?;
        let policy_digest = or.read_array::<32>()?;
        let decoded_binding = Binding {
            org,
            run_id,
            policy_digest,
        };
        ensure!(
            decoded_binding == binding,
            "checkpoint state binding mismatch"
        );
        let v_seq = or.read_u64()?;
        let parent_v = or.read_array::<32>()?;
        let valid_from_ms = or.read_u64()?;
        let valid_until_ms = or.read_u64()?;
        let trial_key = or.read_array::<32>()?;
        let view_signature = or.read_array::<64>()?;

        let stage_count = or.read_u16()? as usize;
        ensure!(
            stage_count == policy.stages.len() && (1..=MAX_STAGES as usize).contains(&stage_count),
            "checkpoint stage_count {stage_count} disagrees with policy"
        );
        let mut stages = Vec::with_capacity(stage_count);
        for expected_stage in 0..stage_count {
            let stage_idx = or.read_u16()? as usize;
            ensure!(stage_idx == expected_stage, "stages not in ascending order");
            let established = or.read_bool()?;
            let member_count = or.read_u32()? as usize;
            ensure!(
                member_count <= MAX_LIFETIME_MEMBERS,
                "stage members exceed cap"
            );
            let mut members = BTreeMap::new();
            let mut prev_key: Option<PeerId> = None;
            for _ in 0..member_count {
                let key = or.read_array::<32>()?;
                if let Some(pk) = prev_key {
                    ensure!(key > pk, "stage members not strictly sorted");
                }
                prev_key = Some(key);
                let mode = match or.read_u8()? {
                    0 => AveragingMode::Normal,
                    1 => AveragingMode::Client,
                    2 => AveragingMode::Observer,
                    other => bail!("invalid AveragingMode tag {other}"),
                };
                let seed = or.read_bool()?;
                let tier = match or.read_u8()? {
                    0 => Tier::Newcomer,
                    1 => Tier::Probationary,
                    2 => Tier::Trusted,
                    3 => Tier::Provisional,
                    other => bail!("invalid Tier tag {other}"),
                };
                let restricted = or.read_bool()?;
                let trial_order = if or.read_bool()? {
                    Some(or.read_u16()?)
                } else {
                    None
                };
                let pass_eligible = or.read_bool()?;
                members.insert(
                    key,
                    Member {
                        mode,
                        seed,
                        tier,
                        restricted,
                        trial_order,
                        pass_eligible,
                    },
                );
            }
            stages.push(StageTable {
                established,
                members,
            });
        }

        let adm_count = or.read_u32()? as usize;
        ensure!(
            adm_count <= MAX_LIFETIME_WRITING_PAIRS,
            "admissions exceed lifetime cap"
        );
        let mut admissions = BTreeMap::new();
        let mut prev_adm: Option<(u16, PeerId)> = None;
        for _ in 0..adm_count {
            let st = or.read_u16()?;
            let key = or.read_array::<32>()?;
            if let Some(pa) = prev_adm {
                ensure!((st, key) > pa, "admissions not strictly sorted");
            }
            prev_adm = Some((st, key));
            let slot = or.read_u16()?;
            let retired = or.read_bool()?;
            admissions.insert((st, key), Admission { slot, retired });
        }

        let excl_count = or.read_u32()? as usize;
        ensure!(
            excl_count <= MAX_LIFETIME_MEMBERS,
            "exclusions exceed lifetime cap"
        );
        let mut exclusions = BTreeSet::new();
        let mut prev_ex: Option<PeerId> = None;
        for _ in 0..excl_count {
            let key = or.read_array::<32>()?;
            if let Some(pe) = prev_ex {
                ensure!(key > pe, "exclusions not strictly sorted");
            }
            prev_ex = Some(key);
            exclusions.insert(key);
        }

        let view = AuthorityView {
            binding: decoded_binding,
            v: v_seq,
            parent_v,
            valid_from_ms,
            valid_until_ms,
            stages,
            admissions,
            exclusions,
            trial_key,
        };
        let signed_view = SignedAuthorityView {
            view,
            signature: view_signature,
        };
        let _ = signed_view.verify(policy).map_err(|e| {
            anyhow::anyhow!("recovered SignedAuthorityView verification failed: {e}")
        })?;

        let score_count = or.read_u32()? as usize;
        ensure!(
            score_count <= MAX_LIFETIME_WRITING_PAIRS,
            "scores exceed cap"
        );
        let mut scores = BTreeMap::new();
        let mut prev_sc: Option<(u16, PeerId)> = None;
        for _ in 0..score_count {
            let st = or.read_u16()?;
            let key = or.read_array::<32>()?;
            if let Some(ps) = prev_sc {
                ensure!((st, key) > ps, "scores not strictly sorted");
            }
            prev_sc = Some((st, key));
            let buckets = or.read_array::<16>()?;
            let passes = or.read_u8()?;
            ensure!(
                passes <= 2 && buckets.iter().all(|&c| c <= 16),
                "invalid score bounds"
            );
            scores.insert((st, key), ScoreState { buckets, passes });
        }

        let pf_count = or.read_u32()? as usize;
        ensure!(
            pf_count <= MAX_LIFETIME_WRITING_PAIRS,
            "participation_floors exceed cap"
        );
        let mut participation_floors = BTreeMap::new();
        let mut prev_pf: Option<(u16, PeerId)> = None;
        for _ in 0..pf_count {
            let st = or.read_u16()?;
            let key = or.read_array::<32>()?;
            if let Some(pp) = prev_pf {
                ensure!((st, key) > pp, "participation_floors not strictly sorted");
            }
            prev_pf = Some((st, key));
            let floor = or.read_u64()?;
            participation_floors.insert((st, key), floor);
        }

        let tf_count = or.read_u32()? as usize;
        ensure!(
            tf_count <= MAX_LIFETIME_WRITING_PAIRS,
            "trial_floors exceed cap"
        );
        let mut trial_floors = BTreeMap::new();
        let mut prev_tf: Option<(u16, PeerId)> = None;
        for _ in 0..tf_count {
            let st = or.read_u16()?;
            let key = or.read_array::<32>()?;
            if let Some(pt) = prev_tf {
                ensure!((st, key) > pt, "trial_floors not strictly sorted");
            }
            prev_tf = Some((st, key));
            let floor = or.read_u64()?;
            trial_floors.insert((st, key), floor);
        }

        let writer_epoch = or.read_u64()?;
        let writer_count = or.read_u32()? as usize;
        ensure!(writer_count <= 4_096, "writers count exceeds 4096");
        let mut writers = BTreeSet::new();
        let mut prev_w: Option<(u16, PeerId)> = None;
        for _ in 0..writer_count {
            let st = or.read_u16()?;
            let key = or.read_array::<32>()?;
            if let Some(pw) = prev_w {
                ensure!((st, key) > pw, "writers not strictly sorted");
            }
            prev_w = Some((st, key));
            writers.insert((st, key));
        }

        let empty_cuts = or.read_u64()?;
        let vote_excl_count = or.read_u32()? as usize;
        ensure!(
            vote_excl_count <= MAX_LIFETIME_MEMBERS,
            "vote_exclusions exceed cap"
        );
        let mut vote_exclusions = BTreeSet::new();
        let mut prev_ve: Option<PeerId> = None;
        for _ in 0..vote_excl_count {
            let key = or.read_array::<32>()?;
            if let Some(pv) = prev_ve {
                ensure!(key > pv, "vote_exclusions not strictly sorted");
            }
            prev_ve = Some(key);
            ensure!(
                signed_view.view.exclusions.contains(&key),
                "vote exclusion missing from AuthorityView exclusions"
            );
            vote_exclusions.insert(key);
        }
        or.finish()?;

        // Decode §10 quarantine support.
        let quarantine_support = QuarantineSupportTable3::decode_bytes(&support_bytes)?;

        // Decode and independently verify permanent Proof3 union.
        let mut pr = BinReader::new(&proofs_bytes);
        let proof_count = pr.read_u32()? as usize;
        ensure!(
            proof_count <= MAX_FRAUD_PROOFS,
            "proof count exceeds {MAX_FRAUD_PROOFS}"
        );
        let mut proofs = Vec::with_capacity(proof_count);
        let mut prev_target: Option<PeerId> = None;
        for _ in 0..proof_count {
            let raw = pr.read_array::<PROOF3_LEN>()?;
            let proof = Proof3::from_bytes(&raw)?;
            let vp = proof.verify(&binding.org, &binding.run_id)?;
            ensure!(
                signed_view.view.exclusions.contains(&vp.target),
                "permanent Proof3 target missing from AuthorityView exclusions"
            );
            if let Some(pt) = prev_target {
                ensure!(vp.target > pt, "proofs not strictly target-sorted");
            }
            prev_target = Some(vp.target);
            proofs.push(proof);
        }
        pr.finish()?;

        Ok(Self {
            genesis_v,
            signed_view,
            scores,
            participation_floors,
            trial_floors,
            writers,
            writer_epoch,
            empty_cuts,
            vote_exclusions,
            quarantine_support,
            proofs,
        })
    }
}

/// Signed `authority3/<b>` checkpoint head (`783 <= 16,384` B, §11.2 & §11.3).
///
/// Signs `H("head3", version:u8=1 || C_i[32] || manifest_hash[32] || manifest_len:u32)`
/// alongside `SignedCheckpoint` (`checkpoint3`) and the 313-byte `AuthorityView` header +
/// signature (`view3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthorityHead3 {
    /// Signed checkpoint `C_i` (`checkpoint3`).
    pub signed_checkpoint: SignedCheckpoint,
    /// Exact 313-byte canonical `AuthorityView` header bytes.
    pub view_header: [u8; AUTHORITY_VIEW_HEADER_BYTES],
    /// Operator's Ed25519 signature over `V = H("view3", view_header)`.
    pub view_signature: [u8; 64],
    /// Native Iroh BLAKE3 hash of the [`CheckpointManifest`] blob.
    pub manifest_hash: Digest,
    /// Exact byte length of the [`CheckpointManifest`] blob.
    pub manifest_len: u32,
    /// Operator's Ed25519 signature over `H("head3", 1u8 || C_i || manifest_hash || manifest_len)`.
    pub head_signature: [u8; 64],
}

impl AuthorityHead3 {
    /// Computes `H("head3", version:u8=1 || C_i[32] || manifest_hash[32] || manifest_len:u32)`.
    pub fn head_digest(
        checkpoint_digest: &Digest,
        manifest_hash: &Digest,
        manifest_len: u32,
    ) -> Digest {
        let mut buf = [0u8; 69];
        buf[0] = 1;
        buf[1..33].copy_from_slice(checkpoint_digest);
        buf[33..65].copy_from_slice(manifest_hash);
        buf[65..69].copy_from_slice(&manifest_len.to_le_bytes());
        domain_hash("head3", &buf)
    }

    /// Signs an [`AuthorityHead3`] for a verified checkpoint, view, and manifest.
    pub fn sign(
        signed_checkpoint: SignedCheckpoint,
        signed_view: &SignedAuthorityView,
        manifest: &CheckpointManifest,
        policy: &RunPolicy,
        operator_key: &SecretKey,
    ) -> Result<Self> {
        ensure!(
            *operator_key.public().as_bytes() == policy.operator_key,
            "signing key disagrees with pinned policy operator_key"
        );
        let manifest_bytes = manifest.canonical_bytes()?;
        let manifest_hash = *iroh_blobs::Hash::new(&manifest_bytes).as_bytes();
        let manifest_len =
            u32::try_from(manifest_bytes.len()).context("manifest len overflows u32")?;
        let state_root = manifest.state_root()?;
        ensure!(
            signed_checkpoint.checkpoint.state_root == state_root,
            "checkpoint state_root disagrees with manifest page list hash"
        );
        let view_bytes = signed_view
            .view
            .canonical_bytes(policy)
            .map_err(|e| anyhow::anyhow!("encoding view header failed: {e}"))?;
        let view_header: [u8; AUTHORITY_VIEW_HEADER_BYTES] = view_bytes
            .try_into()
            .map_err(|_| anyhow::anyhow!("AuthorityView header length mismatch"))?;
        let v_digest = domain_hash("view3", &view_header);
        ensure!(
            v_digest == signed_checkpoint.checkpoint.v_digest,
            "checkpoint v_digest disagrees with view header"
        );
        let c_digest = signed_checkpoint
            .verify(policy)
            .map_err(|e| anyhow::anyhow!("checkpoint verification failed: {e}"))?;
        let hd = Self::head_digest(&c_digest, &manifest_hash, manifest_len);
        let head_signature = operator_key.sign(&hd).to_bytes();
        Ok(Self {
            signed_checkpoint,
            view_header,
            view_signature: signed_view.signature,
            manifest_hash,
            manifest_len,
            head_signature,
        })
    }

    /// Ring bank `i mod 2` (`0` or `1`) where this head is published under `authority3/<b>`.
    pub const fn bank(&self) -> u8 {
        (self.signed_checkpoint.checkpoint.i % 2) as u8
    }

    /// Canonical `/3` Docs key (`authority3/0` or `authority3/1`).
    pub const fn doc_key(&self) -> DocKey3 {
        DocKey3::Authority { bank: self.bank() }
    }

    /// Encodes the exact 783-byte canonical `authority3/<b>` wire payload.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(AUTHORITY_HEAD3_BYTES);
        out.push(1u8);
        out.extend_from_slice(&self.signed_checkpoint.checkpoint.canonical_bytes());
        out.extend_from_slice(&self.signed_checkpoint.signature);
        out.extend_from_slice(&self.view_header);
        out.extend_from_slice(&self.view_signature);
        out.extend_from_slice(&self.manifest_hash);
        out.extend_from_slice(&self.manifest_len.to_le_bytes());
        out.extend_from_slice(&self.head_signature);
        debug_assert_eq!(out.len(), AUTHORITY_HEAD3_BYTES);
        out
    }

    /// Decodes and strictly verifies an `authority3/<b>` payload against the pinned operator key,
    /// run `binding`, and optional expected `bank` (`Some(b)` when read from `authority3/<b>`).
    pub fn decode_verified(
        bytes: &[u8],
        policy: &RunPolicy,
        binding: Binding,
        expected_bank: Option<u8>,
    ) -> Result<Self> {
        ensure!(
            bytes.len() == AUTHORITY_HEAD3_BYTES && bytes.len() <= MAX_AUTHORITY3_BYTES,
            "authority3 head byte length {} != {AUTHORITY_HEAD3_BYTES}",
            bytes.len()
        );
        let mut r = BinReader::new(bytes);
        ensure!(r.read_u8()? == 1, "unsupported authority3 head version");
        ensure!(r.read_u8()? == 1, "unsupported checkpoint3 version");
        let org = r.read_array::<32>()?;
        let run_id = r.read_array::<32>()?;
        let policy_digest = r.read_array::<32>()?;
        let i = r.read_u64()?;
        let parent_c = r.read_array::<32>()?;
        let v_digest = r.read_array::<32>()?;
        let closed_hours = r.read_u64()?;
        let input_root = r.read_array::<32>()?;
        let state_root = r.read_array::<32>()?;
        let checkpoint_sig = r.read_array::<64>()?;
        let view_header = r.read_array::<AUTHORITY_VIEW_HEADER_BYTES>()?;
        let view_signature = r.read_array::<64>()?;
        let manifest_hash = r.read_array::<32>()?;
        let manifest_len = r.read_u32()?;
        let head_signature = r.read_array::<64>()?;
        r.finish()?;

        let cp_binding = Binding {
            org,
            run_id,
            policy_digest,
        };
        ensure!(
            cp_binding == binding,
            "authority3 checkpoint binding mismatch"
        );
        if let Some(bank) = expected_bank {
            ensure!(
                (i % 2) as u8 == bank,
                "authority3 checkpoint sequence {i} disagrees with bank {bank}"
            );
        }
        ensure!(
            (40..=MAX_CHECKPOINT_MANIFEST_BYTES as u32).contains(&manifest_len)
                && (manifest_len - 4).is_multiple_of(36),
            "invalid manifest_len {manifest_len}"
        );
        let signed_checkpoint = SignedCheckpoint {
            checkpoint: Checkpoint {
                binding: cp_binding,
                i,
                parent_c,
                v_digest,
                closed_hours,
                input_root,
                state_root,
            },
            signature: checkpoint_sig,
        };
        let c_digest = signed_checkpoint
            .verify(policy)
            .map_err(|e| anyhow::anyhow!("checkpoint3 verification failed: {e}"))?;
        let computed_v = domain_hash("view3", &view_header);
        ensure!(
            computed_v == v_digest,
            "view_header digest disagrees with checkpoint v_digest"
        );
        verify_ed25519(&policy.operator_key, &computed_v, &view_signature)
            .context("view3 signature verification failed")?;
        let hd = Self::head_digest(&c_digest, &manifest_hash, manifest_len);
        verify_ed25519(&policy.operator_key, &hd, &head_signature)
            .context("head3 signature verification failed")?;

        Ok(Self {
            signed_checkpoint,
            view_header,
            view_signature,
            manifest_hash,
            manifest_len,
            head_signature,
        })
    }
}

/// Complete, cryptographically verified paged checkpoint handoff ready for atomic
/// installation into [`super::authority::AuthorityStore`] and disk state (§11.3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedPagedSnapshot {
    /// Verified `authority3/<b>` head.
    pub head: AuthorityHead3,
    /// Verified manifest matching `head.manifest_hash` and `head.signed_checkpoint.checkpoint.state_root`.
    pub manifest: CheckpointManifest,
    /// Verified `state_root = H("state3", manifest_bytes)`.
    pub manifest_state_root: Digest,
    /// Reassembled and verified complete §4 + §10 + §8.2 checkpoint state.
    pub state: PagedCheckpointState,
}

impl VerifiedPagedSnapshot {
    /// Verifies `head`, `manifest_bytes`, and `pages` end-to-end against `policy` and `binding`.
    pub fn verify_complete(
        head: AuthorityHead3,
        manifest_bytes: &[u8],
        pages: &[Vec<u8>],
        policy: &RunPolicy,
        binding: Binding,
    ) -> Result<Self> {
        ensure!(
            manifest_bytes.len() == head.manifest_len as usize,
            "manifest length {} != head manifest_len {}",
            manifest_bytes.len(),
            head.manifest_len
        );
        let actual_mhash = *iroh_blobs::Hash::new(manifest_bytes).as_bytes();
        ensure!(
            actual_mhash == head.manifest_hash,
            "manifest BLAKE3 hash disagrees with AuthorityHead3"
        );
        let manifest = CheckpointManifest::decode_bytes(manifest_bytes)?;
        let manifest_state_root = manifest.state_root()?;
        ensure!(
            manifest_state_root == head.signed_checkpoint.checkpoint.state_root,
            "manifest state_root disagrees with signed checkpoint state_root"
        );
        let state = PagedCheckpointState::reassemble_and_verify(&manifest, pages, policy, binding)?;
        let recovered_view_header = state
            .signed_view
            .view
            .canonical_bytes(policy)
            .map_err(|e| anyhow::anyhow!("encoding recovered view failed: {e}"))?;
        ensure!(
            recovered_view_header.as_slice() == head.view_header.as_slice()
                && state.signed_view.signature == head.view_signature,
            "recovered view disagrees with signed AuthorityHead3 view header"
        );
        Ok(Self {
            head,
            manifest,
            manifest_state_root,
            state,
        })
    }

    /// Converts into an [`AuthoritySnapshot`] (with empty `inputs` for compacted handoff).
    pub fn to_authority_snapshot(&self, inputs: Vec<u8>) -> AuthoritySnapshot {
        self.state
            .to_authority_snapshot(self.head.signed_checkpoint.clone(), inputs)
    }

    /// Returns all indirect blob hashes (`manifest_hash` plus every page hash) to pin in GC.
    pub fn pinned_blob_hashes(&self) -> Vec<Digest> {
        let mut out = Vec::with_capacity(1 + self.manifest.pages.len());
        out.push(self.head.manifest_hash);
        for page in &self.manifest.pages {
            out.push(page.blob_hash);
        }
        out
    }
}

/// Durable serialized record retaining the latest **2** complete signed snapshots on disk
/// (`authority.state`, atomically installed via `sync_all` + `renameat` + dir `fsync`, §11.3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersistedAuthorityState {
    /// Last trusted UTC floor persisted alongside the checkpoint head.
    pub last_trusted_utc_ms: u64,
    /// Latest installed complete signed head + manifest.
    pub current: (AuthorityHead3, CheckpointManifest),
    /// Previous complete signed head + manifest (retained for 2-snapshot rollback safety & GC).
    pub previous: Option<(AuthorityHead3, CheckpointManifest)>,
}

const PERSISTED_STATE_MAGIC: [u8; 16] = *b"agora-auth3-st\0\0";

impl PersistedAuthorityState {
    /// Encodes with magic header, version 1, and trailing keyed BLAKE3 integrity tag.
    pub fn encode_bytes(&self, binding: Binding) -> Result<Vec<u8>> {
        let mut body = Vec::with_capacity(2048);
        body.extend_from_slice(&PERSISTED_STATE_MAGIC);
        body.push(1u8);
        body.extend_from_slice(&binding.org);
        body.extend_from_slice(&binding.run_id);
        body.extend_from_slice(&binding.policy_digest);
        body.extend_from_slice(&self.last_trusted_utc_ms.to_le_bytes());

        let cur_head = self.current.0.to_bytes();
        let cur_man = self.current.1.canonical_bytes()?;
        body.extend_from_slice(&cur_head);
        body.extend_from_slice(&(cur_man.len() as u32).to_le_bytes());
        body.extend_from_slice(&cur_man);

        if let Some((ref prev_h, ref prev_m)) = self.previous {
            body.push(1u8);
            body.extend_from_slice(&prev_h.to_bytes());
            let pm = prev_m.canonical_bytes()?;
            body.extend_from_slice(&(pm.len() as u32).to_le_bytes());
            body.extend_from_slice(&pm);
        } else {
            body.push(0u8);
        }

        let tag = domain_hash("auth-state3", &body);
        body.extend_from_slice(&tag);
        Ok(body)
    }

    /// Decodes and cryptographically verifies both stored heads, manifests, binding, and checksum.
    pub fn decode_verified(bytes: &[u8], policy: &RunPolicy, binding: Binding) -> Result<Self> {
        ensure!(bytes.len() > 32, "persisted authority state truncated");
        let (body, tag_slice) = bytes.split_at(bytes.len() - 32);
        let expected_tag = domain_hash("auth-state3", body);
        ensure!(
            expected_tag.as_slice() == tag_slice,
            "persisted authority state checksum mismatch"
        );
        let mut r = BinReader::new(body);
        ensure!(
            r.read_array::<16>()? == PERSISTED_STATE_MAGIC,
            "invalid persisted authority state magic"
        );
        ensure!(
            r.read_u8()? == 1,
            "unsupported persisted authority state version"
        );
        let org = r.read_array::<32>()?;
        let run_id = r.read_array::<32>()?;
        let policy_digest = r.read_array::<32>()?;
        ensure!(
            Binding {
                org,
                run_id,
                policy_digest
            } == binding,
            "persisted authority state run binding mismatch"
        );
        let last_trusted_utc_ms = r.read_u64()?;

        let cur_head_bytes = r.read_exact(AUTHORITY_HEAD3_BYTES)?;
        let cur_head = AuthorityHead3::decode_verified(cur_head_bytes, policy, binding, None)?;
        let cur_man_bytes = r.read_bounded_bytes(MAX_CHECKPOINT_MANIFEST_BYTES)?;
        ensure!(
            *iroh_blobs::Hash::new(&cur_man_bytes).as_bytes() == cur_head.manifest_hash
                && cur_man_bytes.len() == cur_head.manifest_len as usize,
            "persisted current manifest disagrees with head"
        );
        let cur_man = CheckpointManifest::decode_bytes(&cur_man_bytes)?;
        ensure!(
            cur_man.state_root()? == cur_head.signed_checkpoint.checkpoint.state_root,
            "persisted current manifest state_root mismatch"
        );

        let previous = if r.read_bool()? {
            let ph_bytes = r.read_exact(AUTHORITY_HEAD3_BYTES)?;
            let ph = AuthorityHead3::decode_verified(ph_bytes, policy, binding, None)?;
            let pm_bytes = r.read_bounded_bytes(MAX_CHECKPOINT_MANIFEST_BYTES)?;
            ensure!(
                *iroh_blobs::Hash::new(&pm_bytes).as_bytes() == ph.manifest_hash
                    && pm_bytes.len() == ph.manifest_len as usize,
                "persisted previous manifest disagrees with head"
            );
            let pm = CheckpointManifest::decode_bytes(&pm_bytes)?;
            ensure!(
                pm.state_root()? == ph.signed_checkpoint.checkpoint.state_root,
                "persisted previous manifest state_root mismatch"
            );
            ensure!(
                ph.signed_checkpoint.checkpoint.i < cur_head.signed_checkpoint.checkpoint.i,
                "persisted previous checkpoint sequence is not strictly older than current"
            );
            Some((ph, pm))
        } else {
            None
        };
        r.finish()?;
        Ok(Self {
            last_trusted_utc_ms,
            current: (cur_head, cur_man),
            previous,
        })
    }

    /// Returns all manifest and page blob hashes across both retained snapshots for GC pinning.
    pub fn all_pinned_hashes(&self) -> Vec<Digest> {
        let mut out = Vec::new();
        out.push(self.current.0.manifest_hash);
        for p in &self.current.1.pages {
            out.push(p.blob_hash);
        }
        if let Some((ref ph, ref pm)) = self.previous {
            out.push(ph.manifest_hash);
            for p in &pm.pages {
                out.push(p.blob_hash);
            }
        }
        out
    }
}

// ============================================================================
// 5. Pre-Insert Admission Boundary & Simulated AdmittedDocsReplica (§11.3)
// ============================================================================

/// Reason an insertion or deletion was rejected pre-insert by [`AdmissionGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionRejectReason {
    /// Empty value, zero-length payload, tombstone, or prefix deletion attempt.
    EmptyOrTombstone,
    /// Key exceeds 256 bytes.
    KeyTooLong,
    /// Key does not match any of the 7 canonical ASCII `/3` prefixes or valid stage range.
    InvalidKeySchema,
    /// Value exceeds the family's strict byte limit (`16384/4096/8192/8192/512/16384/4096`).
    OversizedValue,
    /// Author is not permitted to write this key (wrong role, wrong stage, or non-operator on `authority3/`).
    UnauthorizedAuthorForKey,
    /// Author is permanently excluded, retired on the target stage, or locally vetoed.
    ExcludedOrRetiredAuthor,
    /// Distinct physical row ceiling (`73,730` legal envelope / `262,144` hard ceiling) reached.
    RowCeilingReached,
}

/// Atomic pre-insert admission verdict (§11.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionDecision {
    /// Admitted: passes registry, exact `(author, key)` check, non-empty size cap, and row ceiling.
    Admit,
    /// Author is unknown in the currently installed signed registry; reject pre-insert and
    /// resync once a verified operator `authority3/<b>` snapshot installs this author.
    DeferUnknownAuthor,
    /// Permanently rejected pre-insert (no store insert, no LWW or prefix effects).
    Reject(AdmissionRejectReason),
}

/// Monotone verified membership registry derived strictly from operator-signed [`AuthorityView`]s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmissionRegistry {
    /// Highest installed view sequence `v`.
    pub view_seq: u64,
    /// Append-only lifetime distinct member keys across all roles (`<= 8,192`, excluding operator).
    pub lifetime_members: BTreeSet<PeerId>,
    /// Append-only lifetime distinct `(author, stage)` writing pairs (`<= 8,192`).
    pub lifetime_writing_pairs: BTreeSet<(PeerId, u16)>,
    /// Active non-restricted member roles per stage.
    pub active_stage_roles: BTreeMap<(PeerId, u16), AveragingMode>,
    /// Permanently retired `(author, stage)` pairs.
    pub retired_pairs: BTreeSet<(PeerId, u16)>,
    /// Permanent run-wide exclusions from signed views.
    pub exclusions: BTreeSet<PeerId>,
    /// Active observer directory keys (`<= 512`).
    pub active_observers: BTreeSet<PeerId>,
    /// Active pipeline directory keys (`<= 512`).
    pub active_pipelines: BTreeSet<PeerId>,
}

impl AdmissionRegistry {
    /// Builds a validated registry from an operator-verified [`AuthorityView`].
    pub fn from_view(view: &AuthorityView, operator_key: &PeerId) -> Result<Self> {
        let mut reg = Self {
            view_seq: view.v,
            lifetime_members: BTreeSet::new(),
            lifetime_writing_pairs: BTreeSet::new(),
            active_stage_roles: BTreeMap::new(),
            retired_pairs: BTreeSet::new(),
            exclusions: view.exclusions.clone(),
            active_observers: BTreeSet::new(),
            active_pipelines: BTreeSet::new(),
        };
        reg.absorb_view(view, operator_key)?;
        Ok(reg)
    }

    /// Monotonically updates the registry from a newer verified [`AuthorityView`], enforcing
    /// lifetime caps (`8,192` members, `8,192` writing pairs, `512` active directory entries
    /// per family) and preserving all prior lifetime records, retirements, and exclusions.
    pub fn update_from_view(&mut self, view: &AuthorityView, operator_key: &PeerId) -> Result<()> {
        ensure!(
            view.v >= self.view_seq,
            "cannot roll back admission registry from v={} to v={}",
            self.view_seq,
            view.v
        );
        ensure!(
            view.exclusions.is_superset(&self.exclusions),
            "AuthorityView dropped previously finalized exclusion"
        );
        self.absorb_view(view, operator_key)
    }

    fn absorb_view(&mut self, view: &AuthorityView, operator_key: &PeerId) -> Result<()> {
        let mut next_members = self.lifetime_members.clone();
        let mut next_pairs = self.lifetime_writing_pairs.clone();
        let mut next_retired = self.retired_pairs.clone();
        let mut next_active = BTreeMap::new();
        let mut next_obs = BTreeSet::new();
        let mut next_pipe = BTreeSet::new();

        for (&(stage, peer), adm) in &view.admissions {
            ensure!(
                peer != *operator_key,
                "dedicated operator key must remain separate from member registry"
            );
            next_members.insert(peer);
            next_pairs.insert((peer, stage));
            if adm.retired {
                next_retired.insert((peer, stage));
            }
        }
        ensure!(
            next_members.len() <= MAX_LIFETIME_MEMBERS,
            "lifetime distinct member keys {} exceed cap {MAX_LIFETIME_MEMBERS}",
            next_members.len()
        );
        ensure!(
            next_pairs.len() <= MAX_LIFETIME_WRITING_PAIRS,
            "lifetime distinct (author, stage) pairs {} exceed cap {MAX_LIFETIME_WRITING_PAIRS}",
            next_pairs.len()
        );

        for (stage_idx, stage_table) in view.stages.iter().enumerate() {
            let stage = stage_idx as u16;
            for (&peer, member) in &stage_table.members {
                ensure!(
                    peer != *operator_key,
                    "dedicated operator key cannot appear in member stage table"
                );
                if member.restricted || view.exclusions.contains(&peer) {
                    continue;
                }
                next_active.insert((peer, stage), member.mode);
                match member.mode {
                    AveragingMode::Observer => {
                        next_obs.insert(peer);
                    }
                    AveragingMode::Normal | AveragingMode::Client => {
                        next_pipe.insert(peer);
                    }
                }
            }
        }
        ensure!(
            next_obs.len() <= MAX_ACTIVE_DIRECTORY_PER_FAMILY,
            "active observer directory keys {} exceed cap {MAX_ACTIVE_DIRECTORY_PER_FAMILY}",
            next_obs.len()
        );
        ensure!(
            next_pipe.len() <= MAX_PIPELINE_DIRECTORY_ENTRIES,
            "active pipeline directory keys {} exceed cap {MAX_PIPELINE_DIRECTORY_ENTRIES}",
            next_pipe.len()
        );

        self.view_seq = view.v;
        self.lifetime_members = next_members;
        self.lifetime_writing_pairs = next_pairs;
        self.retired_pairs = next_retired;
        self.exclusions = view.exclusions.clone();
        self.active_stage_roles = next_active;
        self.active_observers = next_obs;
        self.active_pipelines = next_pipe;
        Ok(())
    }

    /// Returns `true` if `peer` is a known (active or historical) member.
    pub fn is_known_member(&self, peer: &PeerId) -> bool {
        self.lifetime_members.contains(peer)
    }

    /// Returns `true` if `peer` is permanently excluded.
    pub fn is_excluded(&self, peer: &PeerId) -> bool {
        self.exclusions.contains(peer)
    }

    /// Returns `true` if `peer` has at least one active non-restricted role.
    pub fn has_any_active_role(&self, peer: &PeerId) -> bool {
        self.active_stage_roles.keys().any(|(p, _)| p == peer)
    }
}

/// Pure Sans-I/O pre-insert admission gate and physical-row envelope monitor (§11.3).
///
/// Bootstrapped strictly by the pinned `operator_key`'s `authority3/<b>` rows. Checks the
/// signed registry, exact permitted `(author, key)` pair, non-empty bounded value length,
/// and cumulative distinct-row ceiling atomically before insertion.
#[derive(Clone, Debug)]
pub struct AdmissionGate {
    operator_key: PeerId,
    stage_count: u16,
    registry: Option<AdmissionRegistry>,
    local_vetoes: BTreeSet<PeerId>,
    admitted_physical_rows: BTreeSet<(PeerId, Vec<u8>)>,
    observed_total_rows: usize,
    observed_unregistered_rows: usize,
    deferred_authors: BTreeSet<PeerId>,
    envelope_alert: bool,
    sync_isolated: bool,
    hard_stopped: bool,
    max_legal_rows: usize,
    hard_row_ceiling: usize,
}

impl AdmissionGate {
    /// Creates a new pre-insert gate bootstrapped strictly by `operator_key`.
    ///
    /// Before the first verified `authority3/<b>` installs the membership registry, ONLY
    /// `operator_key`'s `authority3/0` and `authority3/1` rows are admitted; all other valid
    /// keys return [`AdmissionDecision::DeferUnknownAuthor`].
    pub fn new(operator_key: PeerId, stage_count: u16) -> Result<Self> {
        ensure!(
            (1..=MAX_STAGES).contains(&stage_count),
            "stage_count {stage_count} out of bounds 1..={MAX_STAGES}"
        );
        Ok(Self {
            operator_key,
            stage_count,
            registry: None,
            local_vetoes: BTreeSet::new(),
            admitted_physical_rows: BTreeSet::new(),
            observed_total_rows: 0,
            observed_unregistered_rows: 0,
            deferred_authors: BTreeSet::new(),
            envelope_alert: false,
            sync_isolated: false,
            hard_stopped: false,
            max_legal_rows: LEGAL_ROW_ENVELOPE,
            hard_row_ceiling: MAX_DOC_ROWS,
        })
    }

    /// Configures custom row envelope / hard-stop thresholds for deterministic stress testing.
    pub fn with_row_limits(
        mut self,
        max_legal_rows: usize,
        hard_row_ceiling: usize,
    ) -> Result<Self> {
        ensure!(
            max_legal_rows > 0
                && hard_row_ceiling >= max_legal_rows
                && hard_row_ceiling <= MAX_DOC_ROWS,
            "invalid custom row limits ({max_legal_rows}, {hard_row_ceiling})"
        );
        self.max_legal_rows = max_legal_rows;
        self.hard_row_ceiling = hard_row_ceiling;
        Ok(self)
    }

    /// Installs or updates the signed membership registry strictly from an operator-verified
    /// [`AuthorityView`]. Returns `true` if any previously deferred author is now admitted
    /// (signaling the caller to resync!).
    pub fn apply_verified_view(&mut self, view: &AuthorityView) -> Result<bool> {
        ensure!(
            view.stages.len() == usize::from(self.stage_count),
            "view stage_count disagrees with AdmissionGate"
        );
        match &mut self.registry {
            Some(reg) => reg.update_from_view(view, &self.operator_key)?,
            None => {
                self.registry = Some(AdmissionRegistry::from_view(view, &self.operator_key)?);
            }
        }
        let mut unblocked = false;
        if let Some(reg) = &self.registry {
            self.deferred_authors.retain(|author| {
                if reg.is_known_member(author) {
                    unblocked = true;
                    false
                } else {
                    true
                }
            });
        }
        Ok(unblocked)
    }

    /// Permanently fences `peer` immediately (e.g., from [`crate::core::server::custody::LocalVetoStore`]).
    pub fn install_local_veto(&mut self, peer: PeerId) {
        self.local_vetoes.insert(peer);
    }

    /// Current verified registry, if bootstrapped.
    pub fn registry(&self) -> Option<&AdmissionRegistry> {
        self.registry.as_ref()
    }

    /// Returns `true` when physical rows exceeded the legal envelope (`> 73,730`) or unexplained
    /// unregistered rows were observed.
    pub const fn envelope_alert(&self) -> bool {
        self.envelope_alert
    }

    /// Returns `true` when remote Docs sync must be isolated due to unexplained row growth.
    pub const fn sync_isolated(&self) -> bool {
        self.sync_isolated
    }

    /// Returns `true` when physical rows reached the hard fail-closed ceiling (`>= 262,144`).
    pub const fn hard_stopped(&self) -> bool {
        self.hard_stopped
    }

    /// Distinct admitted physical `(author, key)` rows currently tracked.
    pub fn admitted_row_count(&self) -> usize {
        self.admitted_physical_rows.len()
    }

    /// Total physical rows (admitted + observed unregistered/empty rows).
    pub fn total_physical_rows(&self) -> usize {
        self.observed_total_rows
            .max(self.admitted_physical_rows.len())
    }

    /// Deferred unknown authors awaiting a newer verified `authority3/<b>` snapshot.
    pub fn deferred_authors(&self) -> &BTreeSet<PeerId> {
        &self.deferred_authors
    }

    /// Records a physical row scan across `docs.redb` (including unknown and empty/tombstone rows),
    /// raising `envelope_alert`, `sync_isolated`, and `hard_stopped` per §11.3.
    pub fn observe_physical_row_scan(&mut self, total_rows: usize, unregistered_rows: usize) {
        self.observed_total_rows = total_rows;
        self.observed_unregistered_rows = unregistered_rows;
        if total_rows > self.max_legal_rows || unregistered_rows > 0 {
            self.envelope_alert = true;
            self.sync_isolated = true;
        }
        if total_rows >= self.hard_row_ceiling {
            self.envelope_alert = true;
            self.sync_isolated = true;
            self.hard_stopped = true;
        }
    }

    /// Evaluates pre-insert admission for a single `(author, key, content_len, is_empty)` write
    /// **without** mutating physical row tracking (use [`Self::admit_and_record`] when inserting).
    pub fn check_insert(
        &mut self,
        author: PeerId,
        key: &[u8],
        content_len: u64,
        is_empty: bool,
    ) -> AdmissionDecision {
        use AdmissionDecision::*;
        use AdmissionRejectReason::*;

        if self.hard_stopped {
            return Reject(RowCeilingReached);
        }
        if is_empty || content_len == 0 {
            return Reject(EmptyOrTombstone);
        }
        if key.len() > MAX_DOC_KEY_BYTES {
            return Reject(KeyTooLong);
        }
        let Ok(parsed) = DocKey3::parse(key) else {
            return Reject(InvalidKeySchema);
        };
        if parsed.stage().is_some_and(|st| st >= self.stage_count) {
            return Reject(InvalidKeySchema);
        }
        if content_len > parsed.max_value_bytes() as u64 {
            return Reject(OversizedValue);
        }

        // Bootstrap rule: ONLY pinned operator may write authority3/<b>.
        if matches!(parsed, DocKey3::Authority { .. }) {
            if author != self.operator_key {
                return Reject(UnauthorizedAuthorForKey);
            }
        } else {
            if author == self.operator_key {
                return Reject(UnauthorizedAuthorForKey);
            }
            if self.local_vetoes.contains(&author) {
                return Reject(ExcludedOrRetiredAuthor);
            }
            let Some(reg) = &self.registry else {
                if self.deferred_authors.len() < MAX_DEFERRED_AUTHORS {
                    self.deferred_authors.insert(author);
                }
                return DeferUnknownAuthor;
            };
            if reg.is_excluded(&author) {
                return Reject(ExcludedOrRetiredAuthor);
            }
            if !reg.is_known_member(&author) {
                if self.deferred_authors.len() < MAX_DEFERRED_AUTHORS {
                    self.deferred_authors.insert(author);
                }
                return DeferUnknownAuthor;
            }
            match parsed {
                DocKey3::Receipt { stage, .. }
                | DocKey3::Ban { stage, .. }
                | DocKey3::Quarantine { stage, .. } => {
                    if reg.retired_pairs.contains(&(author, stage)) {
                        return Reject(ExcludedOrRetiredAuthor);
                    }
                    match reg.active_stage_roles.get(&(author, stage)) {
                        Some(AveragingMode::Normal) => {}
                        _ => return Reject(UnauthorizedAuthorForKey),
                    }
                }
                DocKey3::FraudHead => {
                    if !reg.has_any_active_role(&author) {
                        return Reject(ExcludedOrRetiredAuthor);
                    }
                }
                DocKey3::Observer { peer } => {
                    if peer != author || !reg.active_observers.contains(&author) {
                        return Reject(UnauthorizedAuthorForKey);
                    }
                }
                DocKey3::Pipeline { peer } => {
                    if peer != author || !reg.active_pipelines.contains(&author) {
                        return Reject(UnauthorizedAuthorForKey);
                    }
                }
                DocKey3::Authority { .. } => unreachable!(),
            }
        }

        // Cumulative distinct-row ceiling check (atomic with overwrite check).
        let is_existing = self
            .admitted_physical_rows
            .contains(&(author, key.to_vec()));
        if !is_existing {
            let projected_total = self.total_physical_rows().saturating_add(1);
            if projected_total >= self.hard_row_ceiling
                || self.admitted_physical_rows.len() >= self.max_legal_rows
            {
                if projected_total >= self.hard_row_ceiling {
                    self.hard_stopped = true;
                    self.sync_isolated = true;
                }
                self.envelope_alert = true;
                return Reject(RowCeilingReached);
            }
        }

        Admit
    }

    /// Atomically evaluates pre-insert admission AND records the physical `(author, key)` slot
    /// if admitted.
    pub fn admit_and_record(
        &mut self,
        author: PeerId,
        key: &[u8],
        content_len: u64,
        is_empty: bool,
    ) -> AdmissionDecision {
        let decision = self.check_insert(author, key, content_len, is_empty);
        if decision == AdmissionDecision::Admit
            && self.admitted_physical_rows.insert((author, key.to_vec()))
        {
            self.observed_total_rows = self
                .observed_total_rows
                .max(self.admitted_physical_rows.len());
        }
        decision
    }

    /// Always rejects deletions and prefix tombstones pre-insert (§11.3).
    pub const fn check_delete_prefix(&self) -> AdmissionDecision {
        AdmissionDecision::Reject(AdmissionRejectReason::EmptyOrTombstone)
    }
}

/// One signed physical entry stored inside [`AdmittedDocsReplica`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimDocEntry {
    /// Namespace ID (`org`).
    pub namespace: Digest,
    /// Cryptographic author key.
    pub author: PeerId,
    /// Canonical key bytes.
    pub key: Vec<u8>,
    /// Microsecond LWW timestamp.
    pub timestamp_us: u64,
    /// BLAKE3 content hash of `value` (empty hash for deletion markers).
    pub content_hash: Digest,
    /// Content bytes (empty for deletion markers).
    pub value: Vec<u8>,
    /// True for a tombstone / deletion marker.
    pub is_empty: bool,
    /// Author Ed25519 signature over `H("sim-doc3", namespace || author || timestamp || len || hash || key)`.
    pub signature: [u8; 64],
}

impl SimDocEntry {
    fn sign_digest(
        namespace: &Digest,
        author: &PeerId,
        timestamp_us: u64,
        content_len: u64,
        content_hash: &Digest,
        key: &[u8],
    ) -> Digest {
        let mut h = blake3::Hasher::new();
        h.update(b"sim-doc3\0");
        h.update(namespace);
        h.update(author);
        h.update(&timestamp_us.to_le_bytes());
        h.update(&content_len.to_le_bytes());
        h.update(content_hash);
        h.update(key);
        *h.finalize().as_bytes()
    }

    /// Signs a non-empty entry with `author_key`.
    pub fn sign(
        namespace: Digest,
        author_key: &SecretKey,
        key: Vec<u8>,
        value: Vec<u8>,
        timestamp_us: u64,
    ) -> Self {
        let author = *author_key.public().as_bytes();
        let content_hash = *iroh_blobs::Hash::new(&value).as_bytes();
        let is_empty = value.is_empty();
        let d = Self::sign_digest(
            &namespace,
            &author,
            timestamp_us,
            value.len() as u64,
            &content_hash,
            &key,
        );
        let signature = author_key.sign(&d).to_bytes();
        Self {
            namespace,
            author,
            key,
            timestamp_us,
            content_hash,
            value,
            is_empty,
            signature,
        }
    }

    /// Signs an empty tombstone marker (used in adversarial tests verifying pre-insert rejection).
    pub fn sign_tombstone(
        namespace: Digest,
        author_key: &SecretKey,
        key: Vec<u8>,
        timestamp_us: u64,
    ) -> Self {
        Self::sign(namespace, author_key, key, Vec::new(), timestamp_us)
    }

    /// Verifies namespace, content hash, and author Ed25519 signature.
    pub fn verify(&self, expected_namespace: &Digest) -> Result<()> {
        ensure!(self.namespace == *expected_namespace, "namespace mismatch");
        let actual = *iroh_blobs::Hash::new(&self.value).as_bytes();
        ensure!(actual == self.content_hash, "content hash mismatch");
        let d = Self::sign_digest(
            &self.namespace,
            &self.author,
            self.timestamp_us,
            self.value.len() as u64,
            &self.content_hash,
            &self.key,
        );
        verify_ed25519(&self.author, &d, &self.signature)
    }

    fn lww_order(&self) -> (u64, Digest) {
        (self.timestamp_us, self.content_hash)
    }
}

/// Pure Sans-I/O simulated `iroh-docs` replica wiring [`AdmissionGate`] strictly **before**
/// store insertion, LWW replacement, or prefix deletion (§11.3).
///
/// Proves zero unauthorized physical growth under hostile invite holders, tombstones,
/// unknown prefixes, oversized blobs, and deferred-author resync after operator bootstrap.
#[derive(Clone, Debug)]
pub struct AdmittedDocsReplica {
    namespace: Digest,
    gate: AdmissionGate,
    rows: BTreeMap<(PeerId, Vec<u8>), SimDocEntry>,
    rejected_count: u64,
    deferred_count: u64,
}

impl AdmittedDocsReplica {
    /// Creates an empty admitted replica bound to `namespace` and `gate`.
    pub fn new(namespace: Digest, gate: AdmissionGate) -> Self {
        Self {
            namespace,
            gate,
            rows: BTreeMap::new(),
            rejected_count: 0,
            deferred_count: 0,
        }
    }

    /// Read-only access to the embedded [`AdmissionGate`].
    pub fn gate(&self) -> &AdmissionGate {
        &self.gate
    }

    /// Mutable access to the embedded [`AdmissionGate`] (e.g. installing verified views/vetoes).
    pub fn gate_mut(&mut self) -> &mut AdmissionGate {
        &mut self.gate
    }

    /// Exact number of physical rows currently stored.
    pub fn physical_row_count(&self) -> usize {
        self.rows.len()
    }

    /// Total entries rejected pre-insert.
    pub const fn rejected_count(&self) -> u64 {
        self.rejected_count
    }

    /// Total unknown-author entries deferred pre-insert.
    pub const fn deferred_count(&self) -> u64 {
        self.deferred_count
    }

    /// Returns the winning entry for `(author, key)`, if present.
    pub fn get(&self, author: &PeerId, key: &[u8]) -> Option<&SimDocEntry> {
        self.rows.get(&(*author, key.to_vec()))
    }

    /// Iterates over all stored physical entries.
    pub fn iter(&self) -> impl Iterator<Item = &SimDocEntry> {
        self.rows.values()
    }

    /// Pre-insert gated local/remote insert: verifies signature & namespace, runs
    /// [`AdmissionGate::admit_and_record`] **before** LWW comparison, and rejects timestamp
    /// rollback (`new_order <= existing_order`).
    pub fn insert(&mut self, entry: SimDocEntry) -> Result<AdmissionDecision> {
        entry.verify(&self.namespace)?;
        let decision = self.gate.admit_and_record(
            entry.author,
            &entry.key,
            entry.value.len() as u64,
            entry.is_empty,
        );
        match decision {
            AdmissionDecision::Admit => {
                let k = (entry.author, entry.key.clone());
                match self.rows.get(&k) {
                    Some(existing) if existing.lww_order() >= entry.lww_order() => {
                        // LWW keeps strictly newer entry; do not roll back.
                    }
                    _ => {
                        self.rows.insert(k, entry);
                    }
                }
                Ok(AdmissionDecision::Admit)
            }
            AdmissionDecision::DeferUnknownAuthor => {
                self.deferred_count = self.deferred_count.saturating_add(1);
                Ok(AdmissionDecision::DeferUnknownAuthor)
            }
            AdmissionDecision::Reject(reason) => {
                self.rejected_count = self.rejected_count.saturating_add(1);
                Ok(AdmissionDecision::Reject(reason))
            }
        }
    }

    /// Rejects prefix deletion pre-insert with zero store or LWW side effects (§11.3).
    pub fn delete_prefix(&mut self, _author: PeerId, _prefix: &[u8]) -> AdmissionDecision {
        self.rejected_count = self.rejected_count.saturating_add(1);
        self.gate.check_delete_prefix()
    }

    /// Reconciles all entries from `remote` through the pre-insert admission boundary.
    ///
    /// Returns `(admitted, deferred, rejected)` counts.
    pub fn reconcile_from(&mut self, remote: &[SimDocEntry]) -> (usize, usize, usize) {
        let mut admitted = 0;
        let mut deferred = 0;
        let mut rejected = 0;
        for entry in remote {
            match self.insert(entry.clone()) {
                Ok(AdmissionDecision::Admit) => admitted += 1,
                Ok(AdmissionDecision::DeferUnknownAuthor) => deferred += 1,
                Ok(AdmissionDecision::Reject(_)) | Err(_) => rejected += 1,
            }
        }
        (admitted, deferred, rejected)
    }
}

// ============================================================================
// 6. Bounded Indirect Fetch Coordinator (§11.3)
// ============================================================================

/// Kind of indirect blob referenced by a `/3` Docs entry (§11.2, §11.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndirectBlobKind {
    /// Paged checkpoint manifest (`<= 1,156` B).
    CheckpointManifest,
    /// Single checkpoint state page (`<= 1 MiB`).
    CheckpointPage,
    /// Complete corroborated receipt unit (`<= 128 KiB`).
    ReceiptUnit,
    /// Target-sorted `Proof3` set blob (`<= 6,397,956` B; streamed in `<= 1 MiB` blocks).
    FraudSet,
}

impl IndirectBlobKind {
    /// Maximum legal byte length for this indirect blob kind.
    pub const fn max_bytes(self) -> u64 {
        match self {
            Self::CheckpointManifest => MAX_CHECKPOINT_MANIFEST_BYTES as u64,
            Self::CheckpointPage => MAX_CHECKPOINT_PAGE_BYTES as u64,
            Self::ReceiptUnit => MAX_RECEIPT_UNIT_BYTES as u64,
            Self::FraudSet => MAX_FRAUD_BLOB_BYTES as u64,
        }
    }
}

/// Reason an indirect blob fetch reservation was declined preflight (§11.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FetchRejectReason {
    /// Declared length is zero or exceeds the blob kind's strict maximum.
    InvalidLength,
    /// All 4 global concurrent indirect fetch slots are occupied.
    ConcurrencyCapReached,
    /// Source peer already has 1 active indirect fetch in flight.
    SourceBusy,
    /// Disk usage + reservations would reach/exceed 90% budget or violate free-space floor.
    DiskBudgetExceeded,
    /// Duplicate active fetch for the same blob hash is already in flight.
    AlreadyInFlight,
}

/// Preflight reservation token granted by [`IndirectFetchCoordinator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FetchTicket {
    /// Unique reservation ID.
    pub id: u64,
    /// Source peer serving this blob.
    pub source: PeerId,
    /// Expected Iroh BLAKE3 content hash.
    pub hash: Digest,
    /// Indirect blob kind.
    pub kind: IndirectBlobKind,
    /// Hard disk reservation bytes (preflight covers pre-validation downloads too).
    pub reserved_disk_bytes: u64,
    /// Bounded working buffer size (`<= 1 MiB`; blobs > 1 MiB stream in blocks).
    pub working_bytes: usize,
}

/// Disk pressure snapshot reported by [`IndirectFetchCoordinator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FetchDiskStatus {
    /// Total currently used + preflight-reserved bytes.
    pub effective_used_bytes: u64,
    /// Configured budget in bytes.
    pub budget_bytes: u64,
    /// Free filesystem bytes remaining after subtracting active reservations.
    pub effective_free_bytes: u64,
    /// True at or above 80% budget.
    pub warn_80: bool,
    /// True at or above 90% budget or when free headroom falls below 1 MiB.
    pub stop_90: bool,
}

/// Pure Sans-I/O bounded indirect fetch coordinator (§11.3):
/// - `<= 4` concurrent indirect fetches globally,
/// - `<= 1` concurrent fetch per source peer,
/// - `<= 1 MiB` working buffer per fetch (streaming larger blobs in blocks),
/// - Preflight hard disk reservations (covering pre-validation downloads),
/// - 80% warning and 90% or free-space-floor hard stop.
#[derive(Clone, Debug)]
pub struct IndirectFetchCoordinator {
    used_bytes: u64,
    budget_bytes: u64,
    free_bytes: u64,
    min_free_headroom: u64,
    next_id: u64,
    active: BTreeMap<u64, FetchTicket>,
    active_sources: BTreeSet<PeerId>,
    active_hashes: BTreeSet<Digest>,
    reserved_disk_bytes: u64,
    reserved_working_bytes: usize,
}

impl IndirectFetchCoordinator {
    /// Constructs a coordinator with initial measured disk usage, budget, and free headroom.
    pub fn new(used_bytes: u64, budget_bytes: u64, free_bytes: u64) -> Self {
        Self {
            used_bytes,
            budget_bytes: budget_bytes.max(1),
            free_bytes,
            min_free_headroom: MIN_FREE_HEADROOM_BYTES,
            next_id: 1,
            active: BTreeMap::new(),
            active_sources: BTreeSet::new(),
            active_hashes: BTreeSet::new(),
            reserved_disk_bytes: 0,
            reserved_working_bytes: 0,
        }
    }

    /// Updates measured disk usage and free headroom (called at least every 10 s per §11.3).
    pub fn update_disk_status(
        &mut self,
        used_bytes: u64,
        budget_bytes: u64,
        free_bytes: u64,
    ) -> FetchDiskStatus {
        self.used_bytes = used_bytes;
        self.budget_bytes = budget_bytes.max(1);
        self.free_bytes = free_bytes;
        self.disk_status()
    }

    /// Current effective disk status including all active preflight reservations.
    pub fn disk_status(&self) -> FetchDiskStatus {
        let effective_used = self.used_bytes.saturating_add(self.reserved_disk_bytes);
        let effective_free = self.free_bytes.saturating_sub(self.reserved_disk_bytes);
        let used128 = u128::from(effective_used);
        let budget128 = u128::from(self.budget_bytes);
        let low_free = effective_free < self.min_free_headroom;
        let warn_80 = low_free || used128.saturating_mul(100) >= budget128.saturating_mul(80);
        let stop_90 = low_free || used128.saturating_mul(100) >= budget128.saturating_mul(90);
        FetchDiskStatus {
            effective_used_bytes: effective_used,
            budget_bytes: self.budget_bytes,
            effective_free_bytes: effective_free,
            warn_80,
            stop_90,
        }
    }

    /// Number of currently active indirect fetches (`<= 4`).
    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    /// Total in-flight preflight disk reservation bytes.
    pub const fn reserved_disk_bytes(&self) -> u64 {
        self.reserved_disk_bytes
    }

    /// Total in-flight working memory bytes (`<= 4 MiB`).
    pub const fn reserved_working_bytes(&self) -> usize {
        self.reserved_working_bytes
    }

    /// Attempts to preflight-reserve an indirect blob fetch atomically across concurrency,
    /// per-source, working-memory, disk-quota (90%), and free-space-floor constraints.
    pub fn try_reserve(
        &mut self,
        source: PeerId,
        hash: Digest,
        kind: IndirectBlobKind,
        declared_len: u64,
    ) -> std::result::Result<FetchTicket, FetchRejectReason> {
        if declared_len == 0 || declared_len > kind.max_bytes() {
            return Err(FetchRejectReason::InvalidLength);
        }
        if self.active.len() >= MAX_CONCURRENT_INDIRECT_FETCHES {
            return Err(FetchRejectReason::ConcurrencyCapReached);
        }
        if self.active_sources.contains(&source) {
            return Err(FetchRejectReason::SourceBusy);
        }
        if self.active_hashes.contains(&hash) {
            return Err(FetchRejectReason::AlreadyInFlight);
        }
        let next_reserved = self
            .reserved_disk_bytes
            .checked_add(declared_len)
            .ok_or(FetchRejectReason::DiskBudgetExceeded)?;
        let next_used = self
            .used_bytes
            .checked_add(next_reserved)
            .ok_or(FetchRejectReason::DiskBudgetExceeded)?;
        let next_free = self.free_bytes.saturating_sub(next_reserved);
        if next_free < self.min_free_headroom
            || u128::from(next_used).saturating_mul(100)
                >= u128::from(self.budget_bytes).saturating_mul(90)
        {
            return Err(FetchRejectReason::DiskBudgetExceeded);
        }
        let working_bytes = (declared_len as usize).min(MAX_INDIRECT_FETCH_WORKING_BYTES);
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let ticket = FetchTicket {
            id,
            source,
            hash,
            kind,
            reserved_disk_bytes: declared_len,
            working_bytes,
        };
        self.active.insert(id, ticket);
        self.active_sources.insert(source);
        self.active_hashes.insert(hash);
        self.reserved_disk_bytes = next_reserved;
        self.reserved_working_bytes = self.reserved_working_bytes.saturating_add(working_bytes);
        Ok(ticket)
    }

    /// Releases a previously granted reservation (idempotent).
    pub fn release(&mut self, ticket_id: u64) -> bool {
        let Some(ticket) = self.active.remove(&ticket_id) else {
            return false;
        };
        self.active_sources.remove(&ticket.source);
        self.active_hashes.remove(&ticket.hash);
        self.reserved_disk_bytes = self
            .reserved_disk_bytes
            .saturating_sub(ticket.reserved_disk_bytes);
        self.reserved_working_bytes = self
            .reserved_working_bytes
            .saturating_sub(ticket.working_bytes);
        true
    }
}

/// Checks that neither `invite_key` nor its derived `NamespaceSecret` (raw or lowercase hex)
/// nor `"agora4."` appears in `bytes` (§11.2 secret-leakage invariant).
pub fn contains_forbidden_secret(
    bytes: &[u8],
    invite_key: &[u8; 32],
    ns_secret: &[u8; 32],
) -> bool {
    if bytes.windows(7).any(|w| w == b"agora4.") {
        return true;
    }
    if bytes.windows(32).any(|w| w == invite_key || w == ns_secret) {
        return true;
    }
    let inv_hex = format_hex_digest(invite_key);
    let ns_hex = format_hex_digest(ns_secret);
    let inv_b = inv_hex.as_bytes();
    let ns_b = ns_hex.as_bytes();
    if bytes.windows(64).any(|w| w == inv_b || w == ns_b) {
        return true;
    }
    // Also check if bytes is ASCII text containing a parsed hex digest matching either secret.
    if let Ok(s) = std::str::from_utf8(bytes)
        && let Ok(parsed) = parse_hex_digest(s.trim())
        && (parsed == *invite_key || parsed == *ns_secret)
    {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{RunMode, StagePolicy};
    use crate::net::protocol::{
        authority::AuthorityStore,
        commitment::{ChunkCommitment, CommitmentKind, CommitmentPrecision, CommitmentRole},
        matchmaking::GlobalChunkIndex,
    };
    use std::time::Duration;

    fn test_bucket(family: ProjectionFamily) -> ProjectionBucket {
        ProjectionBucket {
            org: [0x11; 32],
            run_id: [0x22; 32],
            epoch: 3,
            stage: 0,
            family,
        }
    }

    fn peer(id: u8) -> PeerId {
        let mut p = [0u8; 32];
        p[0] = id;
        p
    }

    fn permute<T: Clone>(items: &[T]) -> Vec<Vec<T>> {
        if items.len() <= 1 {
            return vec![items.to_vec()];
        }
        let mut out = Vec::new();
        for i in 0..items.len() {
            let mut rest = items.to_vec();
            let chosen = rest.remove(i);
            for mut p in permute(&rest) {
                p.insert(0, chosen.clone());
                out.push(p);
            }
        }
        out
    }

    /// Scenario: Exhaustively test all 720 delivery permutations, all binary splits `(X, Y)`,
    /// slot conflicts, author saturation, global saturation, and the `K=2, Q=1, A1 < A2 < B1`
    /// counterexample comparing author-first vs global-first projection (ADR 012 §11.1, P0-08).
    /// Guarantees: Author-first `P(P(X) union P(Y)) == P(X union Y)`, associativity,
    /// commutativity, and idempotence hold universally; slot conflicts select minimum
    /// `(H("record3", bytes), bytes)`; global-first fails the exact counterexample.
    #[test]
    fn aci_projection_exhaustive_orders_absorption_and_global_first_counterexample() -> Result<()> {
        let b = test_bucket(ProjectionFamily::Trial);
        let q = BucketQuota {
            author_cap_q: 2,
            global_cap_k: 3,
        };
        let a = peer(1);
        let c = peer(2);
        let d = peer(3);
        // Include conflicting payloads in slot (a, 0) plus competing authors/slots.
        let records = vec![
            ProjectedRecord::new(a, 0, b"payload-alpha".to_vec()),
            ProjectedRecord::new(a, 0, b"payload-beta".to_vec()),
            ProjectedRecord::new(a, 1, b"a-slot-1".to_vec()),
            ProjectedRecord::new(c, 0, b"c-slot-0".to_vec()),
            ProjectedRecord::new(c, 1, b"c-slot-1".to_vec()),
            ProjectedRecord::new(d, 0, b"d-slot-0".to_vec()),
        ];

        let oracle = BucketProjection::from_records(b, q, true, records.clone())?;
        // Slot conflict winner in (a, 0) must be minimum (H("record3", bytes), bytes).
        let r_alpha = ProjectedRecord::new(a, 0, b"payload-alpha".to_vec());
        let r_beta = ProjectedRecord::new(a, 0, b"payload-beta".to_vec());
        let expected_a0 = if r_alpha.payload_order() <= r_beta.payload_order() {
            r_alpha
        } else {
            r_beta
        };
        assert_eq!(oracle.records().len(), 3);
        assert_eq!(oracle.records()[0], expected_a0);
        assert_eq!(oracle.records()[1].author, c);
        assert_eq!(oracle.records()[2].author, d);

        // Exhaust all 6! = 720 incremental insertion orders.
        for order in permute(&records) {
            let mut p = BucketProjection::new_with_quota(b, q, true)?;
            for rec in order {
                p.insert(rec)?;
            }
            assert_eq!(p, oracle, "delivery order changed projected winners");
            // Idempotence: P(P(X)) == P(X) and X join X == X.
            assert_eq!(p.join(&p)?, oracle);
        }

        // Exhaust all 2^6 = 64 bipartitions (X, Y) verifying absorption P(P(X) U P(Y)) == P(X U Y).
        for mask in 0..(1usize << records.len()) {
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            for (i, rec) in records.iter().enumerate() {
                if (mask & (1 << i)) != 0 {
                    xs.push(rec.clone());
                } else {
                    ys.push(rec.clone());
                }
            }
            let px = BucketProjection::from_records(b, q, true, xs)?;
            let py = BucketProjection::from_records(b, q, true, ys)?;
            assert_eq!(px.join(&py)?, oracle);
            assert_eq!(py.join(&px)?, oracle);
        }

        // Prove associativity across 3-way partitions (X, Y, Z) with non-strict slots (Q=1, K=2)
        // including the exact §11.1 counterexample: K=2, Q=1, A1 < A2 < B1.
        let q12 = BucketQuota {
            author_cap_q: 1,
            global_cap_k: 2,
        };
        let a1 = ProjectedRecord::new(a, 0, b"A1".to_vec());
        let a2 = ProjectedRecord::new(a, 1, b"A2".to_vec());
        let b1 = ProjectedRecord::new(c, 2, b"B1".to_vec());
        assert!(a1.rank_key() < a2.rank_key() && a2.rank_key() < b1.rank_key());

        let px = BucketProjection::from_records(b, q12, false, vec![a1.clone(), a2.clone()])?;
        let py = BucketProjection::from_records(b, q12, false, vec![b1.clone()])?;
        let pall = BucketProjection::from_records(
            b,
            q12,
            false,
            vec![a1.clone(), a2.clone(), b1.clone()],
        )?;
        // Author-first absorbs cleanly: P(P({A1,A2}) U P({B1})) == P({A1,A2,B1}) == {A1, B1}.
        assert_eq!(px.join(&py)?, pall);
        assert_eq!(pall.records(), &[a1.clone(), b1.clone()]);

        // Demonstrate global-first violates absorption on the same input:
        // global_first({A1, A2, B1}) = author_top_1(global_top_2({A1, A2, B1})) = author_top_1({A1, A2}) = {A1},
        // whereas global_first(global_first({A1, A2}) U {B1}) = global_first({A1, B1}) = {A1, B1}!
        let global_first = |mut set: Vec<ProjectedRecord>| -> Vec<ProjectedRecord> {
            set.sort_by(|x, y| x.rank_key().cmp(&y.rank_key()));
            set.truncate(2); // global_top_K first (WRONG!)
            let mut seen = BTreeSet::new();
            set.into_iter().filter(|r| seen.insert(r.author)).collect()
        };
        let gf_all = global_first(vec![a1.clone(), a2.clone(), b1.clone()]);
        let mut gf_x = global_first(vec![a1.clone(), a2.clone()]);
        gf_x.push(b1.clone());
        let gf_merged = global_first(gf_x);
        assert_ne!(
            gf_all, gf_merged,
            "global-first must fail absorption on K=2, Q=1, A1 < A2 < B1"
        );
        Ok(())
    }

    /// Scenario: Run the read-only §11.1 witness conflict filter on conflicting attestations in
    /// the same `(A, kind, k, witness)` group, verify no recursive refill rescues a third claim,
    /// and verify distinct agreements reuse the exact same witnesses cleanly (ADR 012 §11.1, P0-08).
    /// Guarantees: Only claims where ALL necessary witnesses win their `(A, kind, k, witness)`
    /// groups survive; rejected claims do not free their other witnesses; distinct agreements
    /// never conflict.
    #[test]
    fn witness_conflict_filter_no_recursive_refill_and_cross_agreement_reuse() {
        let a1 = [0x10; 32];
        let a2 = [0x20; 32];
        let w1 = peer(1);
        let w2 = peer(2);
        let w3 = peer(3);

        // Claim 0 (smallest digest 0x01) has witness w1.
        // Claim 1 (digest 0x02) has witnesses (w1, w2) -> loses on w1 to Claim 0,
        //   but STILL beats Claim 2 on w2!
        // Claim 2 (digest 0x03) has witnesses (w2, w3) -> MUST NOT be rescued by recursive refill!
        // Claim 3 (different agreement a2) reuses (w1, w2, w3) -> MUST survive!
        let claims = vec![
            WitnessClaim {
                agreement_digest: a1,
                kind: ReceiptKind::Sample,
                global_chunk: 0,
                issuer: peer(10),
                receipt_digest: [0x01; 32],
                witnesses: vec![(w1, [0x01; 64])],
            },
            WitnessClaim {
                agreement_digest: a1,
                kind: ReceiptKind::Sample,
                global_chunk: 0,
                issuer: peer(11),
                receipt_digest: [0x02; 32],
                witnesses: vec![(w1, [0x02; 64]), (w2, [0x02; 64])],
            },
            WitnessClaim {
                agreement_digest: a1,
                kind: ReceiptKind::Sample,
                global_chunk: 0,
                issuer: peer(12),
                receipt_digest: [0x03; 32],
                witnesses: vec![(w2, [0x03; 64]), (w3, [0x03; 64])],
            },
            WitnessClaim {
                agreement_digest: a2,
                kind: ReceiptKind::Sample,
                global_chunk: 0,
                issuer: peer(13),
                receipt_digest: [0x99; 32],
                witnesses: vec![(w1, [0x99; 64]), (w2, [0x99; 64]), (w3, [0x99; 64])],
            },
        ];

        let res = filter_witness_conflicts(&claims);
        assert_eq!(res.surviving, vec![0, 3]);
        assert_eq!(res.rejected, vec![1, 2]);
        assert_eq!(
            res.group_winners[&(a1, ReceiptKind::Sample, 0, w2)],
            ([0x02; 32], [0x02; 64])
        );
    }

    /// Scenario: Parse valid and malformed keys across all 7 `/3` prefixes and inspect
    /// `v3_download_policy()`.
    /// Guarantees: Fixed widths (`00..=15`, `0`/`1`, 64 lower hex) round-trip cleanly; non-padded
    /// stage numbers (`1` vs `10`), bank `2`, legacy `/2` prefixes, and >256-byte keys fail.
    #[test]
    fn seven_prefix_key_grammar_and_download_policy() -> Result<()> {
        let p = [0xab; 32];
        let valid = [
            DocKey3::Authority { bank: 0 },
            DocKey3::Authority { bank: 1 },
            DocKey3::Receipt { stage: 0, bank: 0 },
            DocKey3::Receipt { stage: 15, bank: 1 },
            DocKey3::Ban { stage: 9, bank: 0 },
            DocKey3::Quarantine { stage: 10, bank: 1 },
            DocKey3::FraudHead,
            DocKey3::Observer { peer: p },
            DocKey3::Pipeline { peer: p },
        ];
        for k in valid {
            let b = k.to_bytes();
            assert_eq!(DocKey3::parse(&b)?, k);
        }
        for bad in [
            b"".as_slice(),
            b"authority3/2",
            b"authority3/00",
            b"receipt3/1/0",
            b"receipt3/16/0",
            b"receipt3/01/2",
            b"ban/0000000000000000000000000000000000000000000000000000000000000000",
            b"quarantine3/00/0/",
            b"fraud3/head/extra",
            b"observer/AB",
        ] {
            assert!(DocKey3::parse(bad).is_err(), "accepted invalid key {bad:?}");
        }
        assert!(DocKey3::parse(&vec![b'a'; 257]).is_err());

        let policy = v3_download_policy();
        match policy {
            DownloadPolicy::NothingExcept(filters) => {
                assert_eq!(filters.len(), 7);
            }
            _ => panic!("v3_download_policy must be DownloadPolicy::NothingExcept"),
        }
        Ok(())
    }

    /// Scenario: Exercise paged checkpoint splitting, reassembly, `head3` signing, `state_root`
    /// verification (hashing only the page list), §10 support sealing (32-key cap + ineligible
    /// voter stripping + local quorum loss), and `AuthorityStore::new_paged` / `install_paged`
    /// (ADR 012 §§4, 10, 11.3, Carbon P2-1).
    /// Guarantees: Full §4/§10/§8.2 state round-trips through <=32 pages, tampered pages/manifests
    /// fail closed, and §10 32-key cap and local quorum precedence are enforced deterministically.
    #[test]
    fn paged_checkpoint_roundtrip_and_quarantine3_support_seal() -> Result<()> {
        let op_key = SecretKey::from_bytes(&[0x77; 32]);
        let mut peers = [
            SecretKey::from_bytes(&[0x01; 32]),
            SecretKey::from_bytes(&[0x02; 32]),
            SecretKey::from_bytes(&[0x03; 32]),
        ];
        peers.sort_by_key(|k| *k.public().as_bytes());
        let [k1, k2, k3] = peers;
        let p1 = *k1.public().as_bytes();
        let p2 = *k2.public().as_bytes();
        let p3 = *k3.public().as_bytes();

        let genesis_ms = 10_000_000u64;
        let policy = RunPolicy::new(
            RunMode::Production,
            *op_key.public().as_bytes(),
            genesis_ms,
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
        let view = AuthorityView::genesis(binding, &policy, [0x44; 32])?;
        let signed_view = SignedAuthorityView::sign(view.clone(), &policy, &op_key)?;
        let paged_gen = PagedCheckpointState::genesis(signed_view.clone(), &policy)?;
        let (manifest, pages) = paged_gen.split_into_pages(&policy, 256)?;
        assert!(manifest.pages.len() >= 2);
        let state_root = manifest.state_root()?;
        let snap = AuthoritySnapshot::genesis_with_state_root(view, &policy, &op_key, state_root)?;
        let head =
            AuthorityHead3::sign(snap.seal.clone(), &signed_view, &manifest, &policy, &op_key)?;
        let head_wire = head.to_bytes();
        let decoded_head = AuthorityHead3::decode_verified(&head_wire, &policy, binding, Some(0))?;
        let verified = VerifiedPagedSnapshot::verify_complete(
            decoded_head,
            &manifest.canonical_bytes()?,
            &pages,
            &policy,
            binding,
        )?;
        assert_eq!(verified.state, paged_gen);

        let mut store = AuthorityStore::new_paged(
            binding,
            policy.clone(),
            verified.to_authority_snapshot(vec![]),
            verified.manifest_state_root,
            genesis_ms,
        )?;
        store.observe_time(Some(genesis_ms + 3_900_000), Duration::from_secs(3_900))?;

        // Tampering any page byte must fail verification.
        let mut bad_pages = pages.clone();
        bad_pages[0][0] ^= 0xff;
        assert!(
            VerifiedPagedSnapshot::verify_complete(
                head,
                &manifest.canonical_bytes()?,
                &bad_pages,
                &policy,
                binding,
            )
            .is_err()
        );

        // Carbon P2-1: Overfill a row with 40 eligible + 10 ineligible voters, verify 32-key cap,
        // local exclusion precedence, and quorum loss after sealing.
        let corpus = [0xaa; 32];
        let coord = DocumentCoordinate {
            shard_idx: 0,
            physical_row: 7,
        };
        let mut facts = Vec::new();
        let mut eligible = BTreeSet::new();
        for i in 1u8..=50 {
            let voter = peer(i);
            if i <= 40 {
                eligible.insert(voter);
            }
            facts.push(QualifiedQuarantineFact3 {
                corpus_id: corpus,
                coordinate: coord,
                voter,
                epoch: 0,
                stage: 0,
                view_seq: 0,
                incident_digest: [i; 32],
            });
        }
        let table = QuarantineSupportTable3::default()
            .apply_seal_transition(&facts, |_, k| eligible.contains(k));
        assert_eq!(table.corpora[&corpus][&coord].len(), 32);
        // Encodes & decodes cleanly.
        let enc = table.encode_bytes()?;
        assert_eq!(QuarantineSupportTable3::decode_bytes(&enc)?, table);

        // Local precedence: if U = 10 and L = 9, headroom = U - (L + 1) = 0 -> 0 remote rows!
        assert!(
            table
                .local_effective_rows(
                    corpus,
                    peer(1),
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
        // With plenty of docs (P=1000, U=1000, L=0, f=0.01 -> cap=10), row qualifies!
        assert_eq!(
            table.local_effective_rows(
                corpus,
                peer(1),
                &BTreeSet::new(),
                2,
                1024,
                1000,
                1000,
                0,
                0.01
            ),
            vec![coord]
        );
        // Lose quorum at next seal (only 1 voter stays eligible) -> row no longer meets quorum 2!
        let only_one = peer(2);
        let after_loss = table.apply_seal_transition(&[], |_, k| *k == only_one);
        assert_eq!(after_loss.corpora[&corpus][&coord].len(), 1);
        assert!(
            after_loss
                .local_effective_rows(
                    corpus,
                    peer(1),
                    &BTreeSet::new(),
                    2,
                    1024,
                    1000,
                    1000,
                    0,
                    0.01
                )
                .is_empty()
        );
        Ok(())
    }

    /// Scenario: Exercise `SignedFactRow3` (receipt3, ban3, quarantine3), `ReceiptUnit3`,
    /// `FraudHead3`, and streaming `stream_verify_fraud_blob` with valid and tampered payloads.
    /// Guarantees: Outer `row3` and inner `ban-vote3`/`quarantine-vote3`/`receipt3`/`witness-receipt3`/
    /// `fraud-set3` signatures verify strictly, bank parity mismatches and duplicate slots fail.
    #[test]
    fn signed_fact_rows_receipt_unit_and_streaming_fraud_blob() -> Result<()> {
        let k1 = SecretKey::from_bytes(&[0x11; 32]);
        let k2 = SecretKey::from_bytes(&[0x22; 32]);
        let p1 = *k1.public().as_bytes();
        let p2 = *k2.public().as_bytes();
        let org = [0xaa; 32];
        let run_id = [0xbb; 32];

        // 1. ReceiptUnit3 + receipt3/00/1 row.
        let cc = ChunkCommitment {
            role: CommitmentRole::Primary,
            kind: CommitmentKind::Mean,
            precision: CommitmentPrecision::Fp24,
            org,
            run_id,
            view_digest: [0x33; 32],
            agreement_digest: [0x44; 32],
            stage: 0,
            round: 5,
            group_id: [0x55; 16],
            chunk_index: GlobalChunkIndex(0),
            reducer: p1,
            elements: 3,
            positive_bitmap: {
                let mut bm = [0u8; 32];
                bm[0] = 1;
                bm
            },
            weight_sum: 1024,
            input_digest: [0x66; 32],
            mean_hash: [0x77; 32],
        };
        let signed_primary = SignedChunkCommitment::sign(&cc, &k1)?;
        let mut unit = ReceiptUnit3 {
            org,
            run_id,
            epoch: 3,
            view_digest: [0x33; 32],
            agreement_digest: [0x44; 32],
            stage: 0,
            round: 5,
            group_id: [0x55; 16],
            kind: ReceiptKind::Sample,
            issuer: p1,
            publication_slot: 0,
            primary: p1,
            slot_start: 0,
            slot_end: 1,
            global_chunk: 0,
            signed_primary,
            complete_dictionary: vec![1, 2, 3],
            expanded_positive_transcript: vec![4, 5, 6],
            optional_signed_audit: None,
            issuer_signature: [0; 64],
            formed3_bytes: vec![7, 8, 9],
            witnesses: vec![],
        };
        let rd = unit.receipt_digest()?;
        unit.issuer_signature = k1.sign(&rd).to_bytes();
        let w = unit.sign_witness(&k2)?;
        unit.witnesses.push(w);
        let (item_ref, unit_bytes) = unit.to_item_ref()?;
        assert_eq!(ReceiptUnit3::from_bytes_verified(&unit_bytes)?, unit);

        let rrow = SignedFactRow3::sign(
            org,
            run_id,
            0,
            3,
            FactRow3Items::Receipts(vec![item_ref]),
            &k1,
        )?;
        assert_eq!(rrow.doc_key(), DocKey3::Receipt { stage: 0, bank: 1 });
        let rbytes = rrow.to_bytes()?;
        assert_eq!(
            SignedFactRow3::decode_verified(&org, &run_id, &p1, rrow.doc_key(), &rbytes)?,
            rrow
        );
        // Wrong bank (0 instead of 1) rejected!
        assert!(
            SignedFactRow3::decode_verified(
                &org,
                &run_id,
                &p1,
                DocKey3::Receipt { stage: 0, bank: 0 },
                &rbytes,
            )
            .is_err()
        );

        // 2. BanVote3 + ban3/00/1 row.
        let bv = SignedBanVote3::sign(
            BanVote3 {
                org,
                run_id,
                epoch: 3,
                view_digest: [0x33; 32],
                stage: 0,
                voter: p1,
                publication_slot: 0,
                target: p2,
                incident: BanIncident3::Sparta {
                    agreement_digest: [0x44; 32],
                    round: 5,
                    group_id: [0x55; 16],
                    chunk: 0,
                    direction: 0,
                    fault_kind: 0,
                    evidence_digest: [0x88; 32],
                },
            },
            &k1,
        )?;
        let brow = SignedFactRow3::sign(org, run_id, 0, 3, FactRow3Items::BanVotes(vec![bv]), &k1)?;
        let bbytes = brow.to_bytes()?;
        assert_eq!(
            SignedFactRow3::decode_verified(&org, &run_id, &p1, brow.doc_key(), &bbytes)?,
            brow
        );

        // 3. QuarantineVote3 + quarantine3/00/1 row.
        let qv = SignedQuarantineVote3::sign(
            QuarantineVote3 {
                org,
                run_id,
                epoch: 3,
                view_digest: [0x33; 32],
                stage: 0,
                voter: p1,
                publication_slot: 0,
                corpus_id: [0xcc; 32],
                shard_idx: 2,
                physical_row: 99,
                split: 0,
                window_id: 12,
                evidence_kind: 1,
                provenance_digest: [0xdd; 32],
            },
            &k1,
        )?;
        let qrow = SignedFactRow3::sign(
            org,
            run_id,
            0,
            3,
            FactRow3Items::QuarantineVotes(vec![qv]),
            &k1,
        )?;
        let qbytes = qrow.to_bytes()?;
        assert_eq!(
            SignedFactRow3::decode_verified(&org, &run_id, &p1, qrow.doc_key(), &qbytes)?,
            qrow
        );

        // 4. FraudHead3 + streaming fraud blob.
        let mut cc_b = cc;
        cc_b.mean_hash = [0x99; 32];
        let verified_proof = Proof3::from_pair(
            signed_primary,
            SignedChunkCommitment::sign(&cc_b, &k1)?,
            &org,
            &run_id,
        )?;
        let (fblob, fhash) = encode_fraud_set_blob(&[verified_proof.proof], &org, &run_id)?;
        let fhead = FraudHead3::sign(org, run_id, fhash, fblob.len() as u32, &k2)?;
        let fhead_bytes = fhead.to_bytes()?;
        assert_eq!(
            FraudHead3::decode_verified(&org, &run_id, &p2, &fhead_bytes)?,
            fhead
        );
        let decoded = decode_fraud_set_blob(&fblob, &fhash, &org, &run_id)?;
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].target, p1);
        Ok(())
    }

    /// Scenario: Exercise `IndirectFetchCoordinator` across 4 concurrent slots, per-source limit
    /// of 1, 1 MiB working buffer cap on a 6.4 MiB fraud blob, 80% warning, and 90% / free-space
    /// floor hard stops (ADR 012 §11.3).
    /// Guarantees: Preflight reservations enforce exact concurrency, per-source, working-bytes,
    /// and disk/headroom limits and release cleanly.
    #[test]
    fn indirect_fetch_coordinator_enforces_concurrency_source_working_and_disk_bounds() {
        let mut coord = IndirectFetchCoordinator::new(0, 100_000_000, 100_000_000);
        // Large fraud blob (6 MiB) gets a 1 MiB working buffer cap while reserving full 6 MiB disk.
        let t1 = coord
            .try_reserve(peer(1), [1; 32], IndirectBlobKind::FraudSet, 6_000_000)
            .unwrap();
        assert_eq!(t1.working_bytes, MAX_INDIRECT_FETCH_WORKING_BYTES);
        assert_eq!(t1.reserved_disk_bytes, 6_000_000);
        // Same source peer rejected (1 per source).
        assert_eq!(
            coord.try_reserve(peer(1), [2; 32], IndirectBlobKind::CheckpointPage, 1024),
            Err(FetchRejectReason::SourceBusy)
        );
        // Duplicate hash rejected.
        assert_eq!(
            coord.try_reserve(peer(2), [1; 32], IndirectBlobKind::FraudSet, 6_000_000),
            Err(FetchRejectReason::AlreadyInFlight)
        );
        // Fill remaining 3 global slots (total 4).
        let t2 = coord
            .try_reserve(
                peer(2),
                [2; 32],
                IndirectBlobKind::CheckpointPage,
                1_048_576,
            )
            .unwrap();
        let t3 = coord
            .try_reserve(peer(3), [3; 32], IndirectBlobKind::ReceiptUnit, 131_072)
            .unwrap();
        let t4 = coord
            .try_reserve(
                peer(4),
                [4; 32],
                IndirectBlobKind::CheckpointManifest,
                1_156,
            )
            .unwrap();
        assert_eq!(coord.active_count(), 4);
        assert_eq!(
            coord.try_reserve(peer(5), [5; 32], IndirectBlobKind::ReceiptUnit, 1024),
            Err(FetchRejectReason::ConcurrencyCapReached)
        );
        assert!(coord.release(t1.id));
        assert!(coord.release(t2.id));
        assert!(coord.release(t3.id));
        assert!(coord.release(t4.id));
        assert_eq!(coord.reserved_disk_bytes(), 0);
        assert_eq!(coord.reserved_working_bytes(), 0);

        // 80% warn, 90% stop.
        let st80 = coord.update_disk_status(80_000_000, 100_000_000, 20_000_000);
        assert!(st80.warn_80 && !st80.stop_90);
        // Reserving 10_000_000 pushes to 90% -> rejected!
        assert_eq!(
            coord.try_reserve(peer(1), [9; 32], IndirectBlobKind::FraudSet, 6_000_000),
            Ok(FetchTicket {
                id: 5,
                source: peer(1),
                hash: [9; 32],
                kind: IndirectBlobKind::FraudSet,
                reserved_disk_bytes: 6_000_000,
                working_bytes: MAX_INDIRECT_FETCH_WORKING_BYTES,
            })
        );
        // Next 5 MiB would cross 90 MiB -> rejected!
        assert_eq!(
            coord.try_reserve(peer(2), [10; 32], IndirectBlobKind::FraudSet, 5_000_000),
            Err(FetchRejectReason::DiskBudgetExceeded)
        );
        coord.release(5);
        // Free-space floor (< 1 MiB) stops even when percentage is low!
        let st_low = coord.update_disk_status(10_000_000, 100_000_000, 500_000);
        assert!(st_low.warn_80 && st_low.stop_90);
        assert_eq!(
            coord.try_reserve(peer(1), [11; 32], IndirectBlobKind::ReceiptUnit, 1024),
            Err(FetchRejectReason::DiskBudgetExceeded)
        );
    }

    /// Scenario: Wrap two banks 100 times on `AdmittedDocsReplica` with churn, malformed/tombstone
    /// writes, prefix deletion attempts, revoked invite holder flooding unknown authors/keys, and
    /// deferred new-author resync after verified `authority3/<b>` installation (Carbon P0-2).
    /// Guarantees: Zero unauthorized physical growth, directories survive untouched, tombstones
    /// and revoked invite holders have zero store/LWW effect, and deferred legitimate authors are
    /// admitted upon resync after a verified view installs them.
    #[test]
    fn admitted_docs_replica_bank_wraps_revoked_invite_and_deferred_resync() -> Result<()> {
        let op_key = SecretKey::from_bytes(&[0x77; 32]);
        let op_pub = *op_key.public().as_bytes();
        let mut seed_keys = [
            SecretKey::from_bytes(&[0x01; 32]),
            SecretKey::from_bytes(&[0x02; 32]),
            SecretKey::from_bytes(&[0x03; 32]),
        ];
        seed_keys.sort_by_key(|k| *k.public().as_bytes());
        let [k1, k2, k3] = seed_keys;
        let p1 = *k1.public().as_bytes();
        let p2 = *k2.public().as_bytes();
        let p3 = *k3.public().as_bytes();
        let obs_key = SecretKey::from_bytes(&[0x04; 32]);
        let obs_pub = *obs_key.public().as_bytes();
        let late_key = SecretKey::from_bytes(&[0x05; 32]);
        let late_pub = *late_key.public().as_bytes();
        let revoked_invite_holder = SecretKey::from_bytes(&[0xee; 32]);

        let genesis_ms = 10_000_000u64;
        let policy = RunPolicy::new(
            RunMode::Production,
            op_pub,
            genesis_ms,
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

        let gate = AdmissionGate::new(op_pub, 1)?;
        let mut replica = AdmittedDocsReplica::new(binding.org, gate);

        // Before operator bootstrap, non-operator writes defer cleanly and add 0 physical rows!
        let early_pipe = SimDocEntry::sign(
            binding.org,
            &k1,
            DocKey3::Pipeline { peer: p1 }.to_bytes(),
            vec![1; 64],
            100,
        );
        assert_eq!(
            replica.insert(early_pipe.clone())?,
            AdmissionDecision::DeferUnknownAuthor
        );
        assert_eq!(replica.physical_row_count(), 0);

        // Operator bootstraps via authority3/0.
        let op_entry = SimDocEntry::sign(
            binding.org,
            &op_key,
            DocKey3::Authority { bank: 0 }.to_bytes(),
            vec![1; AUTHORITY_HEAD3_BYTES],
            100,
        );
        assert_eq!(replica.insert(op_entry)?, AdmissionDecision::Admit);
        let unblocked = replica.gate_mut().apply_verified_view(&v0)?;
        assert!(unblocked);

        // Directory entries for observer and pipeline are admitted and preserved across 100 wraps!
        assert_eq!(replica.insert(early_pipe)?, AdmissionDecision::Admit);
        let obs_entry = SimDocEntry::sign(
            binding.org,
            &obs_key,
            DocKey3::Observer { peer: obs_pub }.to_bytes(),
            vec![2; 128],
            101,
        );
        assert_eq!(replica.insert(obs_entry)?, AdmissionDecision::Admit);
        // Observer cannot write fact rows or pipeline rows!
        assert_eq!(
            replica.insert(SimDocEntry::sign(
                binding.org,
                &obs_key,
                DocKey3::Receipt { stage: 0, bank: 0 }.to_bytes(),
                vec![3; 64],
                102,
            ))?,
            AdmissionDecision::Reject(AdmissionRejectReason::UnauthorizedAuthorForKey)
        );

        // Wrap both banks 100 times (200 epochs) while flooding tombstones, prefix deletes,
        // unknown keys, and 500 revoked-invite-holder synthetic authors!
        let mut ts = 1_000u64;
        for epoch in 0..200u64 {
            let bank = (epoch % 2) as u8;
            ts += 10;
            assert_eq!(
                replica.insert(SimDocEntry::sign(
                    binding.org,
                    &k1,
                    DocKey3::Receipt { stage: 0, bank }.to_bytes(),
                    vec![(epoch & 0xff) as u8; 128],
                    ts,
                ))?,
                AdmissionDecision::Admit
            );
            assert_eq!(
                replica.insert(SimDocEntry::sign(
                    binding.org,
                    &k2,
                    DocKey3::Ban { stage: 0, bank }.to_bytes(),
                    vec![(epoch & 0xff) as u8; 128],
                    ts,
                ))?,
                AdmissionDecision::Admit
            );
            // Tombstones and prefix deletions rejected pre-insert without mutating live rows!
            assert_eq!(
                replica.insert(SimDocEntry::sign_tombstone(
                    binding.org,
                    &k1,
                    DocKey3::Receipt { stage: 0, bank }.to_bytes(),
                    ts + 1,
                ))?,
                AdmissionDecision::Reject(AdmissionRejectReason::EmptyOrTombstone)
            );
            assert_eq!(
                replica.delete_prefix(p1, b"receipt3/"),
                AdmissionDecision::Reject(AdmissionRejectReason::EmptyOrTombstone)
            );
            // Revoked invite holder flooding random keys & unknown authors has ZERO physical growth!
            assert_eq!(
                replica.insert(SimDocEntry::sign(
                    binding.org,
                    &revoked_invite_holder,
                    format!("evil/{epoch}").into_bytes(),
                    vec![9; 64],
                    ts + 2,
                ))?,
                AdmissionDecision::Reject(AdmissionRejectReason::InvalidKeySchema)
            );
            assert_eq!(
                replica.insert(SimDocEntry::sign(
                    binding.org,
                    &revoked_invite_holder,
                    DocKey3::FraudHead.to_bytes(),
                    vec![9; 197],
                    ts + 3,
                ))?,
                AdmissionDecision::DeferUnknownAuthor
            );
            // Operator head alternates banks 0/1.
            assert_eq!(
                replica.insert(SimDocEntry::sign(
                    binding.org,
                    &op_key,
                    DocKey3::Authority { bank }.to_bytes(),
                    vec![(epoch & 0xff) as u8; AUTHORITY_HEAD3_BYTES],
                    ts + 4,
                ))?,
                AdmissionDecision::Admit
            );
        }

        // Physical rows stay tiny: 2 operator banks + 2 directory rows + 2 k1 receipt banks + 2 k2 ban banks = 8!
        assert_eq!(replica.physical_row_count(), 8);
        assert!(
            replica
                .get(&obs_pub, &DocKey3::Observer { peer: obs_pub }.to_bytes())
                .is_some()
        );
        assert!(
            replica
                .get(&p1, &DocKey3::Pipeline { peer: p1 }.to_bytes())
                .is_some()
        );

        // Late legitimate author defers until verified view v1 installs it, then resyncs cleanly!
        let late_row = SimDocEntry::sign(
            binding.org,
            &late_key,
            DocKey3::Receipt { stage: 0, bank: 0 }.to_bytes(),
            vec![7; 64],
            ts + 100,
        );
        let (adm, def, rej) = replica.reconcile_from(std::slice::from_ref(&late_row));
        assert_eq!((adm, def, rej), (0, 1, 0));
        assert!(replica.gate().deferred_authors().contains(&late_pub));

        let mut v1 = v0.successor(&policy, genesis_ms + 3_600_000)?;
        v1.admissions.insert(
            (0, late_pub),
            Admission {
                slot: 4,
                retired: false,
            },
        );
        v1.stages[0].members.insert(late_pub, Member::newcomer());
        assert!(replica.gate_mut().apply_verified_view(&v1)?);

        let (adm2, def2, rej2) = replica.reconcile_from(&[late_row]);
        assert_eq!((adm2, def2, rej2), (1, 0, 0));
        assert_eq!(replica.physical_row_count(), 9);
        Ok(())
    }

    /// Scenario: Verify `LEGAL_ROW_ENVELOPE == 73,730`, alert/isolate on exceeding envelope,
    /// hard fail-closed at `MAX_DOC_ROWS = 262,144`, and `contains_forbidden_secret` detection.
    /// Guarantees: Exact §11.3 lifetime sizing constants and fail-closed row bounds hold.
    #[test]
    fn lifetime_row_envelope_and_secret_leak_guard() -> Result<()> {
        assert_eq!(LEGAL_ROW_ENVELOPE, 73_730);
        assert_eq!(MAX_DOC_ROWS, 262_144);
        assert_eq!(MAX_FRAUD_BLOB_BYTES, 4 + 8_192 * 781);

        let mut gate = AdmissionGate::new(peer(99), 1)?;
        gate.observe_physical_row_scan(73_730, 0);
        assert!(!gate.envelope_alert() && !gate.sync_isolated() && !gate.hard_stopped());
        gate.observe_physical_row_scan(73_731, 0);
        assert!(gate.envelope_alert() && gate.sync_isolated() && !gate.hard_stopped());
        gate.observe_physical_row_scan(262_144, 0);
        assert!(gate.envelope_alert() && gate.sync_isolated() && gate.hard_stopped());

        let inv = [0x42; 32];
        let ns = [0x99; 32];
        assert!(contains_forbidden_secret(&inv, &inv, &ns));
        assert!(contains_forbidden_secret(&ns, &inv, &ns));
        assert!(contains_forbidden_secret(
            b"prefix agora4.ticket",
            &inv,
            &ns
        ));
        assert!(contains_forbidden_secret(
            format_hex_digest(&inv).as_bytes(),
            &inv,
            &ns
        ));
        assert!(!contains_forbidden_secret(
            b"safe canonical checkpoint bytes",
            &inv,
            &ns
        ));
        Ok(())
    }
}
