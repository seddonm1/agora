//! Canonical contributions, Merkle snapshot roots, `ChunkCommitment v1`,
//! compact reconstructible transcripts, and independent `Proof3` equivocation
//! verification (ADR 012 §§7.1, 7.3, 8.1, 8.2).
//!
//! Pure Sans-I/O protocol primitives with zero wall-clock, disk, or network I/O.
//! Every digest uses fixed ASCII domain separation via [`domain_hash`] and strict
//! Ed25519 signature verification via [`iroh::PublicKey::verify`].

use super::{
    AveragingMode, GroupId, MAX_PEERS, PeerId, RunId,
    matchmaking::{GlobalChunkIndex, MAX_V3_CHUNK_ELEMS},
    sentinel::{
        AGGREGATION_SCALE_B, MAX_DECLARED_WEIGHT_W, MAX_TOTAL_AGGREGATION_WEIGHT,
        compute_aggregation_weights,
    },
};
use crate::{
    core::server::descriptor::domain_hash,
    models::spec::Digest,
    tch::{
        WireCodec, WirePrecision,
        codec::{canonical_scalar_bytes, decode_canonical_frame, quantize_canonical_scalar_bytes},
    },
};
use anyhow::{Context, Result, bail, ensure};
use iroh::{PublicKey, SecretKey, Signature};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Maximum chunks supported in a single [`SnapshotMerkleTree`] (`2^16`, ADR 012 §7.1).
pub const MAX_MERKLE_CHUNKS: usize = 65_536;
/// Maximum Merkle tree height (`ceil(log2(65_536)) == 16`).
pub const MAX_MERKLE_HEIGHT: usize = 16;
/// Maximum Merkle branch byte length (`16 * 32 = 512` bytes).
pub const MAX_MERKLE_BRANCH_BYTES: usize = MAX_MERKLE_HEIGHT * 32;
/// Fixed wire size of one [`DictionaryEntry`] (`1 + 8 + 32 + 64 = 105` bytes).
pub const DICTIONARY_ENTRY_BYTES: usize = 105;
/// Maximum byte size of a result-stream dictionary delta (`4 + 256 * 105 = 26_884` bytes).
pub const MAX_DICTIONARY_DELTA_BYTES: usize = 4 + MAX_PEERS * DICTIONARY_ENTRY_BYTES;
/// Fixed wire metadata length per result chunk (`4+1+1+4+32+16+32+64 = 154` bytes).
pub const RESULT_STREAM_METADATA_BYTES: usize = 154;

/// 16-byte magic header prefixing every [`ChunkCommitment`] v1 payload.
pub const CHUNK_COMMITMENT_MAGIC: [u8; 16] = *b"agora-chunk-v3\0\0";
/// Canonical [`ChunkCommitment`] format version byte.
pub const CHUNK_COMMITMENT_VERSION: u8 = 1;
/// Exact unsigned byte length of [`ChunkCommitment`] v1 (ADR 012 §8.1).
pub const CHUNK_COMMITMENT_LEN: usize = 326;
/// Exact signed byte length of [`SignedChunkCommitment`] (`326 + 64`).
pub const SIGNED_CHUNK_COMMITMENT_LEN: usize = 390;
/// Canonical [`Proof3`] format version byte.
pub const PROOF3_VERSION: u8 = 1;
/// Exact byte length of [`Proof3`] (`1 + 2 * 390 = 781` bytes, ADR 012 §8.2).
pub const PROOF3_LEN: usize = 781;

const MAX_STAGES: u16 = 16;

/// Returns `H("values3", scalar_bytes)` over ADR 012 §8.1 canonical scalar bytes.
pub fn payload_hash(canonical_scalar_bytes: &[u8]) -> Digest {
    domain_hash("values3", canonical_scalar_bytes)
}

/// Returns `H("mean3", scalar_bytes)` over ADR 012 §8.1 canonical scalar bytes.
pub fn mean_hash(canonical_scalar_bytes: &[u8]) -> Digest {
    domain_hash("mean3", canonical_scalar_bytes)
}

/// Returns `H("leaf3", k:u32 || elements:u32 || payload_hash[32])`.
pub fn leaf_hash(k: u32, elements: u32, payload: &Digest) -> Digest {
    let mut buf = [0u8; 40];
    buf[0..4].copy_from_slice(&k.to_le_bytes());
    buf[4..8].copy_from_slice(&elements.to_le_bytes());
    buf[8..40].copy_from_slice(payload);
    domain_hash("leaf3", &buf)
}

/// Returns `H("pad3", k:u32)` for power-of-two Merkle padding leaves (`n <= k < N`).
pub fn pad_hash(k: u32) -> Digest {
    domain_hash("pad3", &k.to_le_bytes())
}

/// Returns `H("node3", left[32] || right[32])`.
pub fn node_hash(left: &Digest, right: &Digest) -> Digest {
    let mut buf = [0u8; 64];
    buf[0..32].copy_from_slice(left);
    buf[32..64].copy_from_slice(right);
    domain_hash("node3", &buf)
}

/// Returns `H("snapshot3", A[32] || peer[32] || d:u64 || n:u32 || root[32])`.
pub fn snapshot_signed_digest(
    agreement_digest: &Digest,
    peer: &PeerId,
    declared_weight: u64,
    chunk_count: u32,
    root: &Digest,
) -> Digest {
    let mut buf = [0u8; 108];
    buf[0..32].copy_from_slice(agreement_digest);
    buf[32..64].copy_from_slice(peer);
    buf[64..72].copy_from_slice(&declared_weight.to_le_bytes());
    buf[72..76].copy_from_slice(&chunk_count.to_le_bytes());
    buf[76..108].copy_from_slice(root);
    domain_hash("snapshot3", &buf)
}

/// Returns the canonical `ZeroDenominator` input digest `H("input3", le32(0))`.
pub fn zero_denominator_input_digest() -> Digest {
    domain_hash("input3", &0u32.to_le_bytes())
}

/// Computes `h = ceil(log2(n))` (`0` for `n == 1`) after checking `1 <= n <= 65_536`.
pub fn merkle_height(chunk_count: u32) -> Result<usize> {
    let n = chunk_count as usize;
    ensure!(
        (1..=MAX_MERKLE_CHUNKS).contains(&n),
        "chunk_count {n} out of Merkle bounds 1..={MAX_MERKLE_CHUNKS}"
    );
    Ok(if n == 1 {
        0
    } else {
        n.next_power_of_two().trailing_zeros() as usize
    })
}

/// Merkle inclusion branch from leaf `k` up to `SnapshotMerkleRoot` (`<= 16` sibling hashes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleBranch {
    /// Sibling digests ordered from height `0` (leaf sibling) up to height `h - 1`.
    pub siblings: Vec<Digest>,
}

impl MerkleBranch {
    /// Verifies that `(k, elements, payload)` is a valid non-padding leaf under `expected_root`
    /// for a snapshot of `chunk_count` chunks (ADR 012 §7.1).
    ///
    /// Rejects padding indices (`k >= chunk_count`), extra or missing sibling levels,
    /// zero counts, and mismatched roots.
    pub fn verify(
        &self,
        k: GlobalChunkIndex,
        elements: u32,
        payload: &Digest,
        chunk_count: u32,
        expected_root: &Digest,
    ) -> Result<()> {
        let height = merkle_height(chunk_count)?;
        ensure!(
            k.0 < chunk_count,
            "chunk index {} is a padding or out-of-range leaf for n={chunk_count}",
            k.0
        );
        ensure!(
            (1..=MAX_V3_CHUNK_ELEMS as u32).contains(&elements),
            "invalid element count {elements}"
        );
        ensure!(
            self.siblings.len() == height,
            "invalid Merkle branch depth {}: expected {height} for n={chunk_count}",
            self.siblings.len()
        );
        let mut node = leaf_hash(k.0, elements, payload);
        for (j, sibling) in self.siblings.iter().enumerate() {
            if ((k.0 >> j) & 1) == 1 {
                node = node_hash(sibling, &node);
            } else {
                node = node_hash(&node, sibling);
            }
        }
        ensure!(
            node == *expected_root,
            "Merkle branch for chunk {} does not match SnapshotMerkleRoot",
            k.0
        );
        Ok(())
    }

    /// Serializes the branch as tightly packed `32 * siblings.len()` bytes (max 512 bytes).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        ensure!(
            self.siblings.len() <= MAX_MERKLE_HEIGHT,
            "Merkle branch exceeds {MAX_MERKLE_HEIGHT} levels"
        );
        let mut out = Vec::with_capacity(self.siblings.len() * 32);
        for s in &self.siblings {
            out.extend_from_slice(s);
        }
        Ok(out)
    }

    /// Decodes a tightly packed Merkle branch for a snapshot of `chunk_count` chunks.
    pub fn from_bytes(bytes: &[u8], chunk_count: u32) -> Result<Self> {
        let height = merkle_height(chunk_count)?;
        ensure!(
            bytes.len() == height * 32,
            "Merkle branch byte length {} != expected {}",
            bytes.len(),
            height * 32
        );
        let mut siblings = Vec::with_capacity(height);
        for chunk in bytes.as_chunks::<32>().0 {
            siblings.push(*chunk);
        }
        Ok(Self { siblings })
    }
}

/// Complete binary Merkle tree committing a sender's frozen quantized snapshot
/// in **global** chunk order `0..n` (ADR 012 §7.1).
#[derive(Clone, Debug)]
pub struct SnapshotMerkleTree {
    chunk_count: u32,
    height: usize,
    /// `levels[0]` holds all `N = 2^h` leaves; `levels[height]` holds `[root]`.
    levels: Vec<Vec<Digest>>,
}

impl SnapshotMerkleTree {
    /// Builds a [`SnapshotMerkleTree`] from pre-computed `(elements, payload_hash)` leaves
    /// in global chunk order `0..n`.
    pub fn from_leaf_payloads(leaves: &[(u32, Digest)]) -> Result<Self> {
        let n = u32::try_from(leaves.len()).context("chunk count overflows u32")?;
        let height = merkle_height(n)?;
        let padded = 1usize << height;
        let mut level0 = Vec::with_capacity(padded);
        for (idx, &(elements, ref digest)) in leaves.iter().enumerate() {
            ensure!(
                (1..=MAX_V3_CHUNK_ELEMS as u32).contains(&elements),
                "chunk {idx} invalid element count {elements}"
            );
            level0.push(leaf_hash(idx as u32, elements, digest));
        }
        for pad_idx in leaves.len()..padded {
            level0.push(pad_hash(pad_idx as u32));
        }
        let mut levels = Vec::with_capacity(height + 1);
        levels.push(level0);
        for _ in 0..height {
            let prev = levels.last().expect("at least one level");
            let mut next = Vec::with_capacity(prev.len() / 2);
            for [left, right] in prev.as_chunks::<2>().0 {
                next.push(node_hash(left, right));
            }
            levels.push(next);
        }
        Ok(Self {
            chunk_count: n,
            height,
            levels,
        })
    }

    /// Builds a [`SnapshotMerkleTree`] directly from canonical scalar byte slices
    /// (`canonical_scalar_bytes.len() == 4 * elements`) in global chunk order `0..n`,
    /// validating every 4-byte LE IEEE binary32 scalar against `group_precision` (finite,
    /// no `-0.0` bits, and quantized bitwise for `group_precision`).
    pub fn from_canonical_chunks(chunks: &[&[u8]], group_precision: WirePrecision) -> Result<Self> {
        let mut leaves = Vec::with_capacity(chunks.len());
        for (idx, bytes) in chunks.iter().enumerate() {
            ensure!(
                !bytes.is_empty() && bytes.len() % 4 == 0,
                "chunk {idx} canonical scalar bytes length {} must be positive multiple of 4",
                bytes.len()
            );
            let elements = u32::try_from(bytes.len() / 4).context("chunk elements overflow u32")?;
            ensure!(
                (1..=MAX_V3_CHUNK_ELEMS as u32).contains(&elements),
                "chunk {idx} invalid element count {elements}"
            );
            for raw in bytes.as_chunks::<4>().0 {
                let bits = u32::from_le_bytes(*raw);
                ensure!(
                    bits != 0x8000_0000,
                    "chunk {idx} contains non-normalized -0.0 bits"
                );
                let val = f32::from_bits(bits);
                let q = group_precision.quantize_f32(val)?;
                ensure!(
                    bits == q.to_bits(),
                    "chunk {idx} contains non-canonical scalar 0x{bits:08x} for {group_precision:?}"
                );
            }
            leaves.push((elements, payload_hash(bytes)));
        }
        Self::from_leaf_payloads(&leaves)
    }

    /// Quantizes raw finite `f32` chunks to `group_precision` and builds their
    /// [`SnapshotMerkleTree`] in global chunk order `0..n`.
    pub fn from_f32_chunks(chunks: &[&[f32]], group_precision: WirePrecision) -> Result<Self> {
        let mut leaves = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let canon = quantize_canonical_scalar_bytes(chunk, group_precision)?;
            let elements = u32::try_from(chunk.len()).context("chunk elements overflow u32")?;
            leaves.push((elements, payload_hash(&canon)));
        }
        Self::from_leaf_payloads(&leaves)
    }

    /// Returns the 32-byte `SnapshotMerkleRoot`.
    pub fn root(&self) -> Digest {
        self.levels[self.height][0]
    }

    /// Returns the real (unpadded) chunk count `n`.
    pub const fn chunk_count(&self) -> u32 {
        self.chunk_count
    }

    /// Returns `h = ceil(log2(n))` (`0` for `n == 1`).
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Extracts the [`MerkleBranch`] for real chunk `k < n`.
    pub fn branch(&self, k: GlobalChunkIndex) -> Result<MerkleBranch> {
        ensure!(
            k.0 < self.chunk_count,
            "chunk index {} out of bounds for n={}",
            k.0,
            self.chunk_count
        );
        let mut siblings = Vec::with_capacity(self.height);
        let mut pos = k.0 as usize;
        for level in self.levels.iter().take(self.height) {
            siblings.push(level[pos ^ 1]);
            pos >>= 1;
        }
        Ok(MerkleBranch { siblings })
    }
}

/// Sender's once-per-round signed `SnapshotMerkleRoot` declaration (ADR 012 §7.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SignedSnapshotRoot {
    /// Declared positive weight `1 <= d <= W`.
    pub declared_weight: u64,
    /// Real chunk count `1 <= n <= 65_536`.
    pub chunk_count: u32,
    /// 32-byte `SnapshotMerkleRoot`.
    pub root: Digest,
    /// Ed25519 signature over `H("snapshot3", A || peer || d || n || root)`.
    pub signature: [u8; 64],
}

impl SignedSnapshotRoot {
    /// Signs `H("snapshot3", A || peer || d || n || root)` once for a positive Normal sender.
    pub fn sign(
        agreement_digest: &Digest,
        signer: &SecretKey,
        declared_weight: u64,
        chunk_count: u32,
        root: Digest,
    ) -> Result<Self> {
        ensure!(
            (1..=MAX_DECLARED_WEIGHT_W).contains(&declared_weight),
            "positive snapshot declaration {declared_weight} out of bounds 1..={MAX_DECLARED_WEIGHT_W}"
        );
        merkle_height(chunk_count)?;
        let peer = *signer.public().as_bytes();
        let digest =
            snapshot_signed_digest(agreement_digest, &peer, declared_weight, chunk_count, &root);
        let signature = signer.sign(&digest).to_bytes();
        Ok(Self {
            declared_weight,
            chunk_count,
            root,
            signature,
        })
    }

    /// Strictly verifies bounds and the Ed25519 signature under `peer`.
    pub fn verify(
        &self,
        agreement_digest: &Digest,
        peer: &PeerId,
        max_declaration_w: u64,
        expected_chunks: u32,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_DECLARED_WEIGHT_W).contains(&max_declaration_w),
            "invalid max_declaration_w {max_declaration_w}"
        );
        ensure!(
            (1..=max_declaration_w).contains(&self.declared_weight),
            "snapshot declaration {} exceeds bounds 1..={max_declaration_w}",
            self.declared_weight
        );
        merkle_height(expected_chunks)?;
        ensure!(
            self.chunk_count == expected_chunks,
            "snapshot chunk count {} != expected {expected_chunks}",
            self.chunk_count
        );
        let digest = snapshot_signed_digest(
            agreement_digest,
            peer,
            self.declared_weight,
            self.chunk_count,
            &self.root,
        );
        let key = PublicKey::from_bytes(peer).context("invalid sender public key")?;
        key.verify(&digest, &Signature::from_bytes(&self.signature))
            .context("invalid SnapshotMerkleRoot signature")?;
        Ok(())
    }
}

/// One 105-byte entry in a result-stream sender dictionary delta (ADR 012 §7.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DictionaryEntry {
    /// Roster index `i` (`0..roster.len()`).
    pub index: u8,
    /// Declared positive weight `d`.
    pub declared_weight: u64,
    /// Sender's signed `SnapshotMerkleRoot`.
    pub root: Digest,
    /// Sender's original Ed25519 signature over `snapshot3`.
    pub signature: [u8; 64],
}

impl DictionaryEntry {
    /// Encodes the exact 105-byte wire entry (`i:u8 || d:u64 || root[32] || signature[64]`).
    pub fn to_bytes(&self) -> [u8; DICTIONARY_ENTRY_BYTES] {
        let mut out = [0u8; DICTIONARY_ENTRY_BYTES];
        out[0] = self.index;
        out[1..9].copy_from_slice(&self.declared_weight.to_le_bytes());
        out[9..41].copy_from_slice(&self.root);
        out[41..105].copy_from_slice(&self.signature);
        out
    }

    /// Decodes a 105-byte wire entry.
    pub fn from_bytes(bytes: &[u8; DICTIONARY_ENTRY_BYTES]) -> Self {
        let index = bytes[0];
        let declared_weight = u64::from_le_bytes(bytes[1..9].try_into().expect("8 bytes"));
        let mut root = [0u8; 32];
        root.copy_from_slice(&bytes[9..41]);
        let mut signature = [0u8; 64];
        signature.copy_from_slice(&bytes[41..105]);
        Self {
            index,
            declared_weight,
            root,
            signature,
        }
    }

    /// Converts a verified [`SignedSnapshotRoot`] for roster index `index` into a dictionary entry.
    pub const fn from_signed_root(index: u8, signed: &SignedSnapshotRoot) -> Self {
        Self {
            index,
            declared_weight: signed.declared_weight,
            root: signed.root,
            signature: signed.signature,
        }
    }
}

/// Encodes a strictly sorted dictionary delta (`count:u32 || entries`, max 26,884 bytes).
pub fn encode_dictionary_delta(entries: &[DictionaryEntry]) -> Result<Vec<u8>> {
    ensure!(
        entries.len() <= MAX_PEERS,
        "dictionary delta exceeds {MAX_PEERS} entries"
    );
    for pair in entries.windows(2) {
        ensure!(
            pair[0].index < pair[1].index,
            "dictionary delta entries must be strictly sorted with unique indices"
        );
    }
    let mut out = Vec::with_capacity(4 + entries.len() * DICTIONARY_ENTRY_BYTES);
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        out.extend_from_slice(&e.to_bytes());
    }
    Ok(out)
}

/// Decodes a strictly sorted dictionary delta (`count:u32 || entries`, max 26,884 bytes).
pub fn decode_dictionary_delta(bytes: &[u8]) -> Result<Vec<DictionaryEntry>> {
    ensure!(
        bytes.len() >= 4 && bytes.len() <= MAX_DICTIONARY_DELTA_BYTES,
        "dictionary delta byte length {} out of bounds",
        bytes.len()
    );
    let count = u32::from_le_bytes(bytes[0..4].try_into().expect("4 bytes")) as usize;
    ensure!(
        count <= MAX_PEERS,
        "dictionary delta count {count} exceeds {MAX_PEERS}"
    );
    let expected = 4 + count * DICTIONARY_ENTRY_BYTES;
    ensure!(
        bytes.len() == expected,
        "dictionary delta length {} != expected {expected}",
        bytes.len()
    );
    let mut entries = Vec::with_capacity(count);
    let mut prev: Option<u8> = None;
    for arr in bytes[4..].as_chunks::<DICTIONARY_ENTRY_BYTES>().0 {
        let entry = DictionaryEntry::from_bytes(arr);
        if let Some(p) = prev {
            ensure!(
                entry.index > p,
                "dictionary delta index {} is not strictly increasing after {p}",
                entry.index
            );
        }
        prev = Some(entry.index);
        entries.push(entry);
    }
    Ok(entries)
}

/// One positive contributor row inside a reconstructed ADR 012 §7.3 transcript.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TranscriptEntry {
    /// Sorted roster index `i`.
    pub index: u8,
    /// Declared token weight `d`.
    pub declared_weight: u64,
    /// Pinned sender `SnapshotMerkleRoot`.
    pub root: Digest,
    /// Derived §7.2 scaled & capped aggregation weight `w`.
    pub derived_weight: u64,
}

/// Reconstructed §7.3 input transcript and exact `input_digest` for a `Mean` chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReconstructedTranscript {
    /// `H("input3", A || k:u32 || count:u32 || concat(i || d || root || w))`.
    pub input_digest: Digest,
    /// Positive contributors in strictly increasing roster index order.
    pub entries: Vec<TranscriptEntry>,
    /// Exact baseline sum `F`.
    pub baseline_total: u128,
    /// Exact capped newcomer sum `U <= floor(F / 3)`.
    pub newcomer_total: u128,
    /// `true` iff every positive contributor is a baseline peer.
    pub baseline_only: bool,
}

impl ReconstructedTranscript {
    /// Verifies local Normal participation consistency (ADR 012 §7.3):
    /// positive local Normal must appear with its original `(d, root)` and derived `w > 0`;
    /// zero-weight local peer must be absent.
    pub fn verify_local_participation(
        &self,
        local_index: u8,
        local_declared_weight: u64,
        local_root: Option<&Digest>,
    ) -> Result<Option<u64>> {
        let found = self.entries.iter().find(|e| e.index == local_index);
        if local_declared_weight == 0 {
            ensure!(
                found.is_none(),
                "zero-weight local peer {local_index} must be absent from positive transcript"
            );
            Ok(None)
        } else {
            let root =
                local_root.context("positive local Normal requires its SnapshotMerkleRoot")?;
            let entry = found.context(
                "positive local Normal missing from mean transcript; range must be treated as missing",
            )?;
            ensure!(
                entry.declared_weight == local_declared_weight
                    && entry.root == *root
                    && entry.derived_weight > 0,
                "local Normal transcript entry disagrees with original root or weight"
            );
            Ok(Some(entry.derived_weight))
        }
    }
}

/// Agreement-scoped pin cache for sender `SnapshotMerkleRoot` dictionary entries (ADR 012 §7.3).
///
/// Pins the first validated entry per `(agreement, roster_index)`, enforces exact byte
/// equality on cache hits (rejecting substitutions across streams and roles), and never
/// crosses an agreement boundary.
#[derive(Clone, Debug)]
pub struct DictionaryPinCache {
    agreement_digest: Digest,
    roster: Vec<(PeerId, AveragingMode)>,
    max_declaration_w: u64,
    chunk_count: u32,
    pinned: BTreeMap<u8, DictionaryEntry>,
}

impl DictionaryPinCache {
    /// Creates an empty pin cache bound to one accepted agreement, sorted roster,
    /// declared weight cap `W`, and real chunk count `n`.
    pub fn new(
        agreement_digest: Digest,
        roster: Vec<(PeerId, AveragingMode)>,
        max_declaration_w: u64,
        chunk_count: u32,
    ) -> Result<Self> {
        ensure!(
            !roster.is_empty() && roster.len() <= MAX_PEERS,
            "roster size {} out of bounds 1..={MAX_PEERS}",
            roster.len()
        );
        ensure!(
            (1..=MAX_DECLARED_WEIGHT_W).contains(&max_declaration_w),
            "max_declaration_w {max_declaration_w} out of bounds"
        );
        merkle_height(chunk_count)?;
        for pair in roster.windows(2) {
            ensure!(
                pair[0].0 < pair[1].0,
                "roster must be strictly sorted by ascending PeerId"
            );
        }
        Ok(Self {
            agreement_digest,
            roster,
            max_declaration_w,
            chunk_count,
            pinned: BTreeMap::new(),
        })
    }

    /// Returns the agreement digest this pin cache is scoped to.
    pub const fn agreement_digest(&self) -> Digest {
        self.agreement_digest
    }

    /// Returns the pinned [`DictionaryEntry`] for roster index `index`, if present.
    pub fn get(&self, index: u8) -> Option<&DictionaryEntry> {
        self.pinned.get(&index)
    }

    /// Returns the number of distinct pinned sender roots (`<= 256`).
    pub fn len(&self) -> usize {
        self.pinned.len()
    }

    /// Returns `true` if no sender roots have been pinned yet.
    pub fn is_empty(&self) -> bool {
        self.pinned.is_empty()
    }

    /// Validates and pins one entry (atomic; requires exact byte equality on cache hits).
    pub fn pin_entry(&mut self, entry: DictionaryEntry) -> Result<()> {
        self.validate_entry(&entry)?;
        self.pinned.entry(entry.index).or_insert(entry);
        Ok(())
    }

    /// Atomically validates and applies a wire-encoded dictionary delta.
    ///
    /// Rejects duplicate indices within the delta, unknown indices, non-`Normal` roles,
    /// invalid signatures, and any substitution of an already-pinned index.
    pub fn apply_delta_bytes(&mut self, bytes: &[u8]) -> Result<usize> {
        let entries = decode_dictionary_delta(bytes)?;
        self.apply_entries(&entries)
    }

    /// Atomically validates and applies a slice of strictly ascending [`DictionaryEntry`] values.
    pub fn apply_entries(&mut self, entries: &[DictionaryEntry]) -> Result<usize> {
        ensure!(
            entries.len() <= MAX_PEERS,
            "dictionary delta exceeds {MAX_PEERS} entries"
        );
        for pair in entries.windows(2) {
            ensure!(
                pair[0].index < pair[1].index,
                "dictionary delta entries must be strictly ascending without duplicates"
            );
        }
        // Validate every entry before mutating state so failed deltas leave no partial pins.
        for entry in entries {
            self.validate_entry(entry)?;
        }
        let mut newly_pinned = 0usize;
        for &entry in entries {
            if self.pinned.insert(entry.index, entry).is_none() {
                newly_pinned += 1;
            }
        }
        Ok(newly_pinned)
    }

    fn validate_entry(&self, entry: &DictionaryEntry) -> Result<()> {
        let idx = entry.index as usize;
        let (peer, mode) = self
            .roster
            .get(idx)
            .with_context(|| format!("dictionary index {idx} out of roster bounds"))?;
        ensure!(
            *mode == AveragingMode::Normal,
            "non-Normal roster member {idx} ({mode:?}) cannot carry a positive SnapshotMerkleRoot"
        );
        if let Some(existing) = self.pinned.get(&entry.index) {
            ensure!(
                existing.to_bytes() == entry.to_bytes(),
                "conflicting SnapshotMerkleRoot substitution for roster index {idx}"
            );
            return Ok(());
        }
        let signed = SignedSnapshotRoot {
            declared_weight: entry.declared_weight,
            chunk_count: self.chunk_count,
            root: entry.root,
            signature: entry.signature,
        };
        signed.verify(
            &self.agreement_digest,
            peer,
            self.max_declaration_w,
            self.chunk_count,
        )
    }

    /// Reconstructs the ADR 012 §7.3 transcript and `input_digest` for a `Mean` chunk from
    /// `bitmap`, `weight_sum`, pinned dictionary entries, and the stage baseline peer set.
    ///
    /// Streams the expanded transcript directly into BLAKE3 without storing more than the
    /// active contributor rows, enforcing roster tail bits, role checks, §7.2 cap math,
    /// and exact `weight_sum == F + U` equality.
    pub fn reconstruct_input_digest(
        &self,
        k: GlobalChunkIndex,
        bitmap: &[u8; 32],
        weight_sum: u128,
        baselines: &BTreeSet<PeerId>,
    ) -> Result<ReconstructedTranscript> {
        ensure!(
            k.0 < self.chunk_count,
            "chunk index {} out of bounds for n={}",
            k.0,
            self.chunk_count
        );
        // Reject any positive bit set beyond roster length.
        for bit in self.roster.len()..MAX_PEERS {
            if (bitmap[bit / 8] & (1 << (bit % 8))) != 0 {
                bail!("positive bitmap sets out-of-roster tail bit {bit}");
            }
        }
        let mut selected: Vec<(u8, PeerId, DictionaryEntry)> = Vec::new();
        let mut base_decls: Vec<(PeerId, u64)> = Vec::new();
        let mut new_decls: Vec<(PeerId, u64)> = Vec::new();
        for (i, &(peer, mode)) in self.roster.iter().enumerate() {
            if (bitmap[i / 8] & (1 << (i % 8))) == 0 {
                continue;
            }
            ensure!(
                mode == AveragingMode::Normal,
                "positive bitmap sets non-Normal roster member {i} ({mode:?})"
            );
            let idx = i as u8;
            let entry = *self
                .pinned
                .get(&idx)
                .with_context(|| format!("missing pinned dictionary entry for roster index {i}"))?;
            if baselines.contains(&peer) {
                base_decls.push((peer, entry.declared_weight));
            } else {
                new_decls.push((peer, entry.declared_weight));
            }
            selected.push((idx, peer, entry));
        }
        ensure!(
            !selected.is_empty(),
            "Mean transcript cannot have an empty positive bitmap"
        );
        let plan = compute_aggregation_weights(&base_decls, &new_decls, self.max_declaration_w)?;
        ensure!(
            !plan.is_zero_denominator(),
            "Mean transcript has zero baseline weight (F == 0)"
        );
        ensure!(
            plan.total_weight() == weight_sum,
            "Mean weight_sum {weight_sum} != reconstructed F+U {}",
            plan.total_weight()
        );

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"input3\0");
        hasher.update(&self.agreement_digest);
        hasher.update(&k.0.to_le_bytes());
        hasher.update(&(selected.len() as u32).to_le_bytes());

        let mut entries = Vec::with_capacity(selected.len());
        for (idx, peer, entry) in selected {
            let derived = plan
                .weight_for(&peer)
                .context("positive contributor missing from checked aggregation plan")?;
            ensure!(derived > 0, "positive contributor derived zero weight");
            hasher.update(&[idx]);
            hasher.update(&entry.declared_weight.to_le_bytes());
            hasher.update(&entry.root);
            hasher.update(&derived.to_le_bytes());
            entries.push(TranscriptEntry {
                index: idx,
                declared_weight: entry.declared_weight,
                root: entry.root,
                derived_weight: derived,
            });
        }
        let input_digest = *hasher.finalize().as_bytes();
        Ok(ReconstructedTranscript {
            input_digest,
            entries,
            baseline_total: plan.baseline_total(),
            newcomer_total: plan.newcomer_total(),
            baseline_only: plan.newcomers().is_empty(),
        })
    }
}

/// Per-stream dictionary delta tracker enforcing ADR 012 §7.3's stream-local rules
/// atop the shared agreement-scoped [`DictionaryPinCache`]:
/// 1. Rejects duplicate dictionary entries within the same result stream.
/// 2. Requires every positive bitmap index used on this stream to have been supplied
///    by a delta on **this** stream before first use (eliminating cross-stream arrival
///    order splits).
#[derive(Clone, Debug, Default)]
pub struct ResultStreamDictionary {
    stream_seen: [u8; 32],
}

impl ResultStreamDictionary {
    /// Creates an empty per-stream tracker for a newly opened result stream.
    pub const fn new() -> Self {
        Self {
            stream_seen: [0u8; 32],
        }
    }

    /// Returns `true` if roster index `index` has already been supplied on this stream.
    pub const fn has_seen(&self, index: u8) -> bool {
        (self.stream_seen[(index / 8) as usize] & (1 << (index % 8))) != 0
    }

    /// Atomically validates a wire-encoded dictionary delta for this stream against
    /// `cache`, rejecting duplicates on this stream and cross-stream substitutions.
    pub fn apply_delta_bytes(
        &mut self,
        cache: &mut DictionaryPinCache,
        bytes: &[u8],
    ) -> Result<usize> {
        let entries = decode_dictionary_delta(bytes)?;
        self.apply_entries(cache, &entries)
    }

    /// Atomically validates a slice of strictly ascending [`DictionaryEntry`] items for
    /// this stream against `cache`, rejecting duplicates on this stream before mutating state.
    pub fn apply_entries(
        &mut self,
        cache: &mut DictionaryPinCache,
        entries: &[DictionaryEntry],
    ) -> Result<usize> {
        for entry in entries {
            ensure!(
                !self.has_seen(entry.index),
                "duplicate dictionary entry for roster index {} on result stream",
                entry.index
            );
        }
        let newly_pinned = cache.apply_entries(entries)?;
        for entry in entries {
            self.stream_seen[(entry.index / 8) as usize] |= 1 << (entry.index % 8);
        }
        Ok(newly_pinned)
    }

    /// Reconstructs the ADR 012 §7.3 transcript after requiring that EVERY positive bit
    /// in `bitmap` was supplied on **this** result stream before use.
    pub fn reconstruct_input_digest(
        &self,
        cache: &DictionaryPinCache,
        k: GlobalChunkIndex,
        bitmap: &[u8; 32],
        weight_sum: u128,
        baselines: &BTreeSet<PeerId>,
    ) -> Result<ReconstructedTranscript> {
        for (byte_idx, (&bm, &seen)) in bitmap.iter().zip(&self.stream_seen).enumerate() {
            let missing = bm & !seen;
            if missing != 0 {
                let bit = byte_idx * 8 + missing.trailing_zeros() as usize;
                bail!(
                    "positive bitmap references roster index {bit} not supplied in this result stream's dictionary deltas"
                );
            }
        }
        cache.reconstruct_input_digest(k, bitmap, weight_sum, baselines)
    }
}

/// Role of the reducer signing a [`ChunkCommitment`] (ADR 012 §8.1).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CommitmentRole {
    /// Scheduled Primary reducer (`0`).
    Primary = 0,
    /// Diagnostic Audit verifier (`1`).
    Audit = 1,
    /// Endgame Backup reducer (`2`).
    Backup = 2,
}

impl CommitmentRole {
    /// Parses the wire byte (`0`, `1`, `2`).
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Primary),
            1 => Ok(Self::Audit),
            2 => Ok(Self::Backup),
            _ => bail!("invalid CommitmentRole byte {v}"),
        }
    }
}

/// Result kind inside a [`ChunkCommitment`] (ADR 012 §8.1).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CommitmentKind {
    /// Positive weighted mean with canonical scalar payload (`0`).
    Mean = 0,
    /// Complete valid zero-denominator reduction with no scalar payload (`1`).
    ZeroDenominator = 1,
}

impl CommitmentKind {
    /// Parses the wire byte (`0`, `1`).
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Mean),
            1 => Ok(Self::ZeroDenominator),
            _ => bail!("invalid CommitmentKind byte {v}"),
        }
    }
}

/// Negotiated group precision byte in [`ChunkCommitment`] (ADR 012 §8.1).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CommitmentPrecision {
    /// FP24 (`0`).
    Fp24 = 0,
    /// FP32 (`1`).
    Fp32 = 1,
}

impl CommitmentPrecision {
    /// Parses the wire byte (`0`, `1`).
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Fp24),
            1 => Ok(Self::Fp32),
            _ => bail!("invalid CommitmentPrecision byte {v}"),
        }
    }

    /// Converts to [`WirePrecision`].
    pub const fn to_wire(self) -> WirePrecision {
        match self {
            Self::Fp24 => WirePrecision::Fp24,
            Self::Fp32 => WirePrecision::Fp32,
        }
    }

    /// Converts from [`WirePrecision`].
    pub const fn from_wire(p: WirePrecision) -> Self {
        match p {
            WirePrecision::Fp24 => Self::Fp24,
            WirePrecision::Fp32 => Self::Fp32,
        }
    }
}

/// Obligation identity for one reducer chunk statement (bytes `[0..18]` and `[19..214]`).
///
/// Two distinct valid [`SignedChunkCommitment`]s sharing an [`ObligationKey`] with different
/// kind or result fields form an objective [`Proof3`] equivocation proof (ADR 012 §8.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObligationKey {
    /// Reducer role (`Primary`, `Audit`, or `Backup`).
    pub role: CommitmentRole,
    /// Negotiated group precision.
    pub precision: CommitmentPrecision,
    /// Public organization namespace ID.
    pub org: Digest,
    /// Run descriptor digest including incarnation binding.
    pub run_id: RunId,
    /// Active authority view digest `V`.
    pub view_digest: Digest,
    /// Accepted agreement digest `A`.
    pub agreement_digest: Digest,
    /// Pipeline stage index.
    pub stage: u16,
    /// Positive round selector.
    pub round: u64,
    /// 16-byte ephemeral group identifier.
    pub group_id: GroupId,
    /// Canonical global chunk index `k`.
    pub chunk_index: GlobalChunkIndex,
    /// Reducer public key.
    pub reducer: PeerId,
    /// Scheduled element count `hi - lo`.
    pub elements: u32,
}

/// Exact 326-byte canonical `ChunkCommitment v1` statement (ADR 012 §8.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkCommitment {
    /// Reducer role (`Primary`, `Audit`, or `Backup`).
    pub role: CommitmentRole,
    /// `Mean` or `ZeroDenominator`.
    pub kind: CommitmentKind,
    /// Negotiated group precision (`Fp24` or `Fp32`).
    pub precision: CommitmentPrecision,
    /// Public organization namespace ID (`20..52`).
    pub org: Digest,
    /// Run descriptor digest including incarnation binding (`52..84`).
    pub run_id: RunId,
    /// Authority view digest `V` (`84..116`).
    pub view_digest: Digest,
    /// Agreement digest `A` (`116..148`).
    pub agreement_digest: Digest,
    /// Stage index (`148..150`).
    pub stage: u16,
    /// Positive round selector (`150..158`).
    pub round: u64,
    /// 16-byte group ID (`158..174`).
    pub group_id: GroupId,
    /// Global chunk index (`174..178`).
    pub chunk_index: GlobalChunkIndex,
    /// Reducer public key (`178..210`).
    pub reducer: PeerId,
    /// Scheduled element count (`210..214`).
    pub elements: u32,
    /// Positive contributor bitmap in sorted roster order (`214..246`).
    pub positive_bitmap: [u8; 32],
    /// Accepted weight sum (`246..262`).
    pub weight_sum: u128,
    /// Input transcript digest (`262..294`).
    pub input_digest: Digest,
    /// Semantic mean hash (`294..326`).
    pub mean_hash: Digest,
}

impl ChunkCommitment {
    /// Constructs a canonical `ZeroDenominator` commitment with ADR 012 §8.1's fixed empty fields.
    #[allow(clippy::too_many_arguments)]
    pub fn zero_denominator(
        role: CommitmentRole,
        precision: CommitmentPrecision,
        org: Digest,
        run_id: RunId,
        view_digest: Digest,
        agreement_digest: Digest,
        stage: u16,
        round: u64,
        group_id: GroupId,
        chunk_index: GlobalChunkIndex,
        reducer: PeerId,
        elements: u32,
    ) -> Result<Self> {
        let c = Self {
            role,
            kind: CommitmentKind::ZeroDenominator,
            precision,
            org,
            run_id,
            view_digest,
            agreement_digest,
            stage,
            round,
            group_id,
            chunk_index,
            reducer,
            elements,
            positive_bitmap: [0u8; 32],
            weight_sum: 0,
            input_digest: zero_denominator_input_digest(),
            mean_hash: [0u8; 32],
        };
        c.validate()?;
        Ok(c)
    }

    /// Returns the obligation key (`[0..18]` and `[19..214]`) for this commitment.
    pub const fn obligation_key(&self) -> ObligationKey {
        ObligationKey {
            role: self.role,
            precision: self.precision,
            org: self.org,
            run_id: self.run_id,
            view_digest: self.view_digest,
            agreement_digest: self.agreement_digest,
            stage: self.stage,
            round: self.round,
            group_id: self.group_id,
            chunk_index: self.chunk_index,
            reducer: self.reducer,
            elements: self.elements,
        }
    }

    /// Checks all structural, count, bitmap/sum, and canonical zero-field invariants (ADR 012 §§8.1–8.2).
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.stage < MAX_STAGES,
            "stage {} >= {MAX_STAGES}",
            self.stage
        );
        ensure!(self.round > 0, "round must be positive");
        ensure!(
            (self.chunk_index.0 as usize) < MAX_MERKLE_CHUNKS,
            "chunk index {} >= {MAX_MERKLE_CHUNKS}",
            self.chunk_index.0
        );
        ensure!(
            (1..=MAX_V3_CHUNK_ELEMS as u32).contains(&self.elements),
            "scheduled element count {} out of bounds",
            self.elements
        );
        PublicKey::from_bytes(&self.reducer).context("invalid reducer public key")?;
        match self.kind {
            CommitmentKind::Mean => {
                let pos_count: u128 = self
                    .positive_bitmap
                    .iter()
                    .map(|b| u128::from(b.count_ones()))
                    .sum();
                let min_base = if self.role == CommitmentRole::Backup {
                    2u128
                } else {
                    1u128
                };
                ensure!(
                    pos_count >= min_base,
                    "{:?} Mean commitment requires at least {min_base} positive bit(s)",
                    self.role
                );
                let scale = u128::from(AGGREGATION_SCALE_B);
                let min_sum = min_base * scale + (pos_count - min_base);
                let max_for_count = pos_count
                    .saturating_mul(scale)
                    .saturating_mul(u128::from(MAX_DECLARED_WEIGHT_W));
                ensure!(
                    self.weight_sum >= min_sum
                        && self.weight_sum < MAX_TOTAL_AGGREGATION_WEIGHT
                        && self.weight_sum <= max_for_count
                        && (pos_count != min_base || self.weight_sum.is_multiple_of(scale)),
                    "Mean weight_sum {} inconsistent with {:?} and {pos_count} positive bits",
                    self.weight_sum,
                    self.role
                );
            }
            CommitmentKind::ZeroDenominator => {
                ensure!(
                    self.role != CommitmentRole::Backup,
                    "Backup role cannot sign ZeroDenominator (ADR 012 §§7.2, 8.1, 12.3)"
                );
                ensure!(
                    self.positive_bitmap == [0u8; 32],
                    "ZeroDenominator must have all-zero positive_bitmap"
                );
                ensure!(
                    self.weight_sum == 0,
                    "ZeroDenominator must have zero weight_sum"
                );
                ensure!(
                    self.input_digest == zero_denominator_input_digest(),
                    "ZeroDenominator input_digest must equal H(\"input3\", le32(0))"
                );
                ensure!(
                    self.mean_hash == [0u8; 32],
                    "ZeroDenominator must have all-zero mean_hash"
                );
            }
        }
        Ok(())
    }

    /// Encodes the exact 326-byte payload to be signed directly with Ed25519.
    pub fn encode_bytes(&self) -> Result<[u8; CHUNK_COMMITMENT_LEN]> {
        self.validate()?;
        let mut out = [0u8; CHUNK_COMMITMENT_LEN];
        out[0..16].copy_from_slice(&CHUNK_COMMITMENT_MAGIC);
        out[16] = CHUNK_COMMITMENT_VERSION;
        out[17] = self.role as u8;
        out[18] = self.kind as u8;
        out[19] = self.precision as u8;
        out[20..52].copy_from_slice(&self.org);
        out[52..84].copy_from_slice(&self.run_id);
        out[84..116].copy_from_slice(&self.view_digest);
        out[116..148].copy_from_slice(&self.agreement_digest);
        out[148..150].copy_from_slice(&self.stage.to_le_bytes());
        out[150..158].copy_from_slice(&self.round.to_le_bytes());
        out[158..174].copy_from_slice(&self.group_id);
        out[174..178].copy_from_slice(&self.chunk_index.0.to_le_bytes());
        out[178..210].copy_from_slice(&self.reducer);
        out[210..214].copy_from_slice(&self.elements.to_le_bytes());
        out[214..246].copy_from_slice(&self.positive_bitmap);
        out[246..262].copy_from_slice(&self.weight_sum.to_le_bytes());
        out[262..294].copy_from_slice(&self.input_digest);
        out[294..326].copy_from_slice(&self.mean_hash);
        Ok(out)
    }

    /// Parses and validates a 326-byte canonical `ChunkCommitment v1` payload.
    pub fn decode_bytes(bytes: &[u8; CHUNK_COMMITMENT_LEN]) -> Result<Self> {
        ensure!(
            bytes[0..16] == CHUNK_COMMITMENT_MAGIC,
            "invalid ChunkCommitment magic"
        );
        ensure!(
            bytes[16] == CHUNK_COMMITMENT_VERSION,
            "unsupported ChunkCommitment version {}",
            bytes[16]
        );
        let role = CommitmentRole::from_u8(bytes[17])?;
        let kind = CommitmentKind::from_u8(bytes[18])?;
        let precision = CommitmentPrecision::from_u8(bytes[19])?;

        let mut org = [0u8; 32];
        org.copy_from_slice(&bytes[20..52]);
        let mut run_id = [0u8; 32];
        run_id.copy_from_slice(&bytes[52..84]);
        let mut view_digest = [0u8; 32];
        view_digest.copy_from_slice(&bytes[84..116]);
        let mut agreement_digest = [0u8; 32];
        agreement_digest.copy_from_slice(&bytes[116..148]);
        let stage = u16::from_le_bytes(bytes[148..150].try_into().expect("2 bytes"));
        let round = u64::from_le_bytes(bytes[150..158].try_into().expect("8 bytes"));
        let mut group_id = [0u8; 16];
        group_id.copy_from_slice(&bytes[158..174]);
        let chunk_index = GlobalChunkIndex(u32::from_le_bytes(
            bytes[174..178].try_into().expect("4 bytes"),
        ));
        let mut reducer = [0u8; 32];
        reducer.copy_from_slice(&bytes[178..210]);
        let elements = u32::from_le_bytes(bytes[210..214].try_into().expect("4 bytes"));
        let mut positive_bitmap = [0u8; 32];
        positive_bitmap.copy_from_slice(&bytes[214..246]);
        let weight_sum = u128::from_le_bytes(bytes[246..262].try_into().expect("16 bytes"));
        let mut input_digest = [0u8; 32];
        input_digest.copy_from_slice(&bytes[262..294]);
        let mut mean_hash = [0u8; 32];
        mean_hash.copy_from_slice(&bytes[294..326]);

        let c = Self {
            role,
            kind,
            precision,
            org,
            run_id,
            view_digest,
            agreement_digest,
            stage,
            round,
            group_id,
            chunk_index,
            reducer,
            elements,
            positive_bitmap,
            weight_sum,
            input_digest,
            mean_hash,
        };
        c.validate()?;
        Ok(c)
    }
}

/// Exact 390-byte signed `ChunkCommitment v1` (`payload[326] || signature[64]`, ADR 012 §8.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SignedChunkCommitment {
    /// Canonical 326-byte unsigned commitment bytes.
    pub payload: [u8; CHUNK_COMMITMENT_LEN],
    /// Ed25519 signature directly over `payload`.
    pub signature: [u8; 64],
}

impl SignedChunkCommitment {
    /// Validates `commitment`, checks `signer` matches `commitment.reducer`, and signs the 326 bytes directly.
    pub fn sign(commitment: &ChunkCommitment, signer: &SecretKey) -> Result<Self> {
        ensure!(
            signer.public().as_bytes() == &commitment.reducer,
            "signer public key does not match commitment.reducer"
        );
        let payload = commitment.encode_bytes()?;
        let signature = signer.sign(&payload).to_bytes();
        Ok(Self { payload, signature })
    }

    /// Encodes the exact 390-byte signed statement.
    pub fn to_bytes(&self) -> [u8; SIGNED_CHUNK_COMMITMENT_LEN] {
        let mut out = [0u8; SIGNED_CHUNK_COMMITMENT_LEN];
        out[0..CHUNK_COMMITMENT_LEN].copy_from_slice(&self.payload);
        out[CHUNK_COMMITMENT_LEN..SIGNED_CHUNK_COMMITMENT_LEN].copy_from_slice(&self.signature);
        out
    }

    /// Decodes a 390-byte signed statement without yet verifying the signature.
    pub fn from_bytes(bytes: &[u8; SIGNED_CHUNK_COMMITMENT_LEN]) -> Self {
        let mut payload = [0u8; CHUNK_COMMITMENT_LEN];
        payload.copy_from_slice(&bytes[0..CHUNK_COMMITMENT_LEN]);
        let mut signature = [0u8; 64];
        signature.copy_from_slice(&bytes[CHUNK_COMMITMENT_LEN..SIGNED_CHUNK_COMMITMENT_LEN]);
        Self { payload, signature }
    }

    /// Decodes a slice of length 390.
    pub fn from_slice(slice: &[u8]) -> Result<Self> {
        let arr: &[u8; SIGNED_CHUNK_COMMITMENT_LEN] = slice.try_into().map_err(|_| {
            anyhow::anyhow!(
                "invalid SignedChunkCommitment length {}, expected {SIGNED_CHUNK_COMMITMENT_LEN}",
                slice.len()
            )
        })?;
        Ok(Self::from_bytes(arr))
    }

    /// Validates all structural fields AND strictly verifies the Ed25519 signature over the 326 bytes.
    pub fn verify(&self) -> Result<ChunkCommitment> {
        let commitment = ChunkCommitment::decode_bytes(&self.payload)?;
        let key =
            PublicKey::from_bytes(&commitment.reducer).context("invalid reducer public key")?;
        key.verify(&self.payload, &Signature::from_bytes(&self.signature))
            .context("invalid ChunkCommitment Ed25519 signature")?;
        Ok(commitment)
    }

    /// Verifies the signed `Mean` commitment and validates a bounded wire frame (Raw,
    /// ExpSplitZstd, or Observer-transcoded `Raw(Fp32)` carrying FP24) against `mean_hash`.
    pub fn verify_mean_frame(
        &self,
        frame: &[u8],
        wire_codec: WireCodec,
    ) -> Result<(ChunkCommitment, Vec<f32>)> {
        let commitment = self.verify()?;
        ensure!(
            commitment.kind == CommitmentKind::Mean,
            "cannot verify scalar frame against ZeroDenominator commitment"
        );
        let (values, canonical) = decode_canonical_frame(
            frame,
            commitment.elements as usize,
            wire_codec,
            commitment.precision.to_wire(),
        )?;
        let actual_hash = mean_hash(&canonical);
        ensure!(
            actual_hash == commitment.mean_hash,
            "decoded frame mean_hash does not match signed ChunkCommitment"
        );
        Ok((commitment, values))
    }

    /// Verifies already-quantized `f32` scalars against a signed `Mean` commitment.
    pub fn verify_mean_scalars(&self, values: &[f32]) -> Result<ChunkCommitment> {
        let commitment = self.verify()?;
        ensure!(
            commitment.kind == CommitmentKind::Mean,
            "cannot verify scalars against ZeroDenominator commitment"
        );
        ensure!(
            values.len() == commitment.elements as usize,
            "scalar count {} != committed elements {}",
            values.len(),
            commitment.elements
        );
        let canonical = canonical_scalar_bytes(values, commitment.precision.to_wire())?;
        ensure!(
            mean_hash(&canonical) == commitment.mean_hash,
            "scalar mean_hash does not match signed ChunkCommitment"
        );
        Ok(commitment)
    }
}

/// Fixed 154-byte result-stream chunk metadata carried on the wire (ADR 012 §8.1):
/// `k:u32, role:u8, kind:u8, elements:u32, bitmap[32], sum:u128, mean_hash[32], signature[64]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResultStreamMetadata {
    /// Canonical global chunk index `k`.
    pub chunk_index: GlobalChunkIndex,
    /// Reducer role.
    pub role: CommitmentRole,
    /// `Mean` or `ZeroDenominator`.
    pub kind: CommitmentKind,
    /// Scheduled element count `hi - lo`.
    pub elements: u32,
    /// Positive contributor bitmap.
    pub positive_bitmap: [u8; 32],
    /// Accepted weight sum.
    pub weight_sum: u128,
    /// Semantic mean hash (all zeros for `ZeroDenominator`).
    pub mean_hash: Digest,
    /// Ed25519 signature over the reconstructed 326-byte [`ChunkCommitment`].
    pub signature: [u8; 64],
}

impl ResultStreamMetadata {
    /// Extracts the 154-byte wire metadata from a [`ChunkCommitment`] + signature.
    pub const fn from_commitment(c: &ChunkCommitment, signature: [u8; 64]) -> Self {
        Self {
            chunk_index: c.chunk_index,
            role: c.role,
            kind: c.kind,
            elements: c.elements,
            positive_bitmap: c.positive_bitmap,
            weight_sum: c.weight_sum,
            mean_hash: c.mean_hash,
            signature,
        }
    }

    /// Encodes the exact 154-byte wire record.
    pub fn to_bytes(&self) -> [u8; RESULT_STREAM_METADATA_BYTES] {
        let mut out = [0u8; RESULT_STREAM_METADATA_BYTES];
        out[0..4].copy_from_slice(&self.chunk_index.0.to_le_bytes());
        out[4] = self.role as u8;
        out[5] = self.kind as u8;
        out[6..10].copy_from_slice(&self.elements.to_le_bytes());
        out[10..42].copy_from_slice(&self.positive_bitmap);
        out[42..58].copy_from_slice(&self.weight_sum.to_le_bytes());
        out[58..90].copy_from_slice(&self.mean_hash);
        out[90..154].copy_from_slice(&self.signature);
        out
    }

    /// Decodes a 154-byte wire record.
    pub fn from_bytes(bytes: &[u8; RESULT_STREAM_METADATA_BYTES]) -> Result<Self> {
        let chunk_index =
            GlobalChunkIndex(u32::from_le_bytes(bytes[0..4].try_into().expect("4 bytes")));
        let role = CommitmentRole::from_u8(bytes[4])?;
        let kind = CommitmentKind::from_u8(bytes[5])?;
        let elements = u32::from_le_bytes(bytes[6..10].try_into().expect("4 bytes"));
        let mut positive_bitmap = [0u8; 32];
        positive_bitmap.copy_from_slice(&bytes[10..42]);
        let weight_sum = u128::from_le_bytes(bytes[42..58].try_into().expect("16 bytes"));
        let mut mean_hash = [0u8; 32];
        mean_hash.copy_from_slice(&bytes[58..90]);
        let mut signature = [0u8; 64];
        signature.copy_from_slice(&bytes[90..154]);
        Ok(Self {
            chunk_index,
            role,
            kind,
            elements,
            positive_bitmap,
            weight_sum,
            mean_hash,
            signature,
        })
    }

    /// Rebuilds the full 390-byte [`SignedChunkCommitment`] from stream-constant context and
    /// the reconstructed `input_digest`, verifying the Ed25519 signature immediately.
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild_and_verify(
        &self,
        precision: CommitmentPrecision,
        org: Digest,
        run_id: RunId,
        view_digest: Digest,
        agreement_digest: Digest,
        stage: u16,
        round: u64,
        group_id: GroupId,
        reducer: PeerId,
        input_digest: Digest,
    ) -> Result<(ChunkCommitment, SignedChunkCommitment)> {
        let commitment = ChunkCommitment {
            role: self.role,
            kind: self.kind,
            precision,
            org,
            run_id,
            view_digest,
            agreement_digest,
            stage,
            round,
            group_id,
            chunk_index: self.chunk_index,
            reducer,
            elements: self.elements,
            positive_bitmap: self.positive_bitmap,
            weight_sum: self.weight_sum,
            input_digest,
            mean_hash: self.mean_hash,
        };
        let payload = commitment.encode_bytes()?;
        let signed = SignedChunkCommitment {
            payload,
            signature: self.signature,
        };
        let verified = signed.verify()?;
        Ok((verified, signed))
    }
}

/// Exact 781-byte objective equivocation proof (`version=1 || first[390] || second[390]`,
/// ADR 012 §8.2) proving that one reducer signed two incompatible final results for the
/// exact same obligation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Proof3 {
    /// Lexicographically smaller signed statement (by 326-byte payload).
    pub first: SignedChunkCommitment,
    /// Lexicographically larger signed statement (by 326-byte payload).
    pub second: SignedChunkCommitment,
}

/// Verified summary extracted from a validated [`Proof3`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifiedProof3 {
    /// `H("proof3", Proof3[781])`.
    pub proof_id: Digest,
    /// Public organization namespace ID.
    pub org: Digest,
    /// Run descriptor digest.
    pub run_id: RunId,
    /// Equivocating reducer public key (permanent revocation target).
    pub target: PeerId,
    /// Pipeline stage index.
    pub stage: u16,
    /// Round selector.
    pub round: u64,
    /// Conflicting role (`Primary`, `Audit`, or `Backup`).
    pub role: CommitmentRole,
    /// Conflicting global chunk index.
    pub chunk_index: GlobalChunkIndex,
    /// Canonical 781-byte proof.
    pub proof: Proof3,
}

impl Proof3 {
    /// Constructs a canonical sorted [`Proof3`] from two conflicting [`SignedChunkCommitment`]s
    /// and verifies it immediately against `(expected_org, expected_run_id)`.
    pub fn from_pair(
        a: SignedChunkCommitment,
        b: SignedChunkCommitment,
        expected_org: &Digest,
        expected_run_id: &RunId,
    ) -> Result<VerifiedProof3> {
        let (first, second) = match a.payload.cmp(&b.payload) {
            std::cmp::Ordering::Less => (a, b),
            std::cmp::Ordering::Greater => (b, a),
            std::cmp::Ordering::Equal => {
                bail!("identical ChunkCommitment payloads cannot form a Proof3")
            }
        };
        let proof = Self { first, second };
        proof.verify(expected_org, expected_run_id)
    }

    /// Encodes the exact 781-byte canonical `Proof3`.
    pub fn to_bytes(&self) -> [u8; PROOF3_LEN] {
        let mut out = [0u8; PROOF3_LEN];
        out[0] = PROOF3_VERSION;
        out[1..1 + SIGNED_CHUNK_COMMITMENT_LEN].copy_from_slice(&self.first.to_bytes());
        out[1 + SIGNED_CHUNK_COMMITMENT_LEN..PROOF3_LEN].copy_from_slice(&self.second.to_bytes());
        out
    }

    /// Parses a 781-byte slice into a [`Proof3`] (call [`Self::verify`] before trusting).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() == PROOF3_LEN,
            "invalid Proof3 length {}, expected {PROOF3_LEN}",
            bytes.len()
        );
        ensure!(
            bytes[0] == PROOF3_VERSION,
            "unsupported Proof3 version {}",
            bytes[0]
        );
        let first = SignedChunkCommitment::from_slice(&bytes[1..1 + SIGNED_CHUNK_COMMITMENT_LEN])?;
        let second =
            SignedChunkCommitment::from_slice(&bytes[1 + SIGNED_CHUNK_COMMITMENT_LEN..PROOF3_LEN])?;
        Ok(Self { first, second })
    }

    /// Computes `proof_id = H("proof3", Proof3[781])`.
    pub fn proof_id(&self) -> Digest {
        domain_hash("proof3", &self.to_bytes())
    }

    /// Independently verifies every ADR 012 §8.2 requirement without needing the agreement
    /// or roster:
    /// - Canonical sorting (`first.payload < second.payload`)
    /// - Exact byte equality of `[0..18]` and `[19..214]` (same magic, version, role,
    ///   precision, org, run_id, V, A, stage, round, GroupId, GlobalChunkIndex, reducer, elements)
    /// - Difference in byte `18` or `[214..326]` (rejects identical payloads even with different sigs)
    /// - Scope matches `(expected_org, expected_run_id)`
    /// - Valid tags, positive round, possible counts, bitmap/sum consistency, canonical zero fields
    /// - Both strict Ed25519 signatures valid under that same reducer key
    pub fn verify(&self, expected_org: &Digest, expected_run_id: &RunId) -> Result<VerifiedProof3> {
        ensure!(
            self.first.payload < self.second.payload,
            "Proof3 statements must be strictly ordered by unsigned payload"
        );
        ensure!(
            self.first.payload[0..18] == self.second.payload[0..18]
                && self.first.payload[19..214] == self.second.payload[19..214],
            "Proof3 statements do not cover the same obligation ([0..18] and [19..214] must match)"
        );
        ensure!(
            self.first.payload[18] != self.second.payload[18]
                || self.first.payload[214..326] != self.second.payload[214..326],
            "Proof3 statements do not differ in kind or semantic result fields"
        );
        let c1 = self
            .first
            .verify()
            .context("invalid first Proof3 statement")?;
        let c2 = self
            .second
            .verify()
            .context("invalid second Proof3 statement")?;
        ensure!(
            c1.org == *expected_org && c1.run_id == *expected_run_id,
            "Proof3 scope does not match expected (org, run_id)"
        );
        debug_assert_eq!(c1.obligation_key(), c2.obligation_key());
        Ok(VerifiedProof3 {
            proof_id: self.proof_id(),
            org: c1.org,
            run_id: c1.run_id,
            target: c1.reducer,
            stage: c1.stage,
            round: c1.round,
            role: c1.role,
            chunk_index: c1.chunk_index,
            proof: *self,
        })
    }
}

/// Bounded per-reducer equivocation detector that pairs conflicting verified
/// [`SignedChunkCommitment`]s for the exact same [`ObligationKey`] into a [`VerifiedProof3`].
///
/// Isolates FIFO eviction per reducer public key so a noisy or malicious peer can never
/// evict another reducer's active obligations (P1-6), and optionally restricts tracking
/// to admitted members or active agreements.
#[derive(Debug)]
pub struct EquivocationDetector {
    org: Digest,
    run_id: RunId,
    max_reducers: usize,
    max_entries_per_reducer: usize,
    require_admitted: bool,
    admitted: BTreeSet<PeerId>,
    seen: BTreeMap<ObligationKey, SignedChunkCommitment>,
    per_reducer: BTreeMap<PeerId, VecDeque<ObligationKey>>,
    reducer_order: VecDeque<PeerId>,
}

impl EquivocationDetector {
    /// Creates a bounded per-reducer detector scoped to `(org, run_id)`.
    pub fn new(
        org: Digest,
        run_id: RunId,
        max_reducers: usize,
        max_entries_per_reducer: usize,
    ) -> Result<Self> {
        ensure!(max_reducers > 0, "max_reducers must be > 0");
        ensure!(
            max_entries_per_reducer > 0,
            "max_entries_per_reducer must be > 0"
        );
        Ok(Self {
            org,
            run_id,
            max_reducers,
            max_entries_per_reducer,
            require_admitted: false,
            admitted: BTreeSet::new(),
            seen: BTreeMap::new(),
            per_reducer: BTreeMap::new(),
            reducer_order: VecDeque::new(),
        })
    }

    /// Enables or disables strict admitted-member filtering for tracked obligations.
    pub fn set_require_admitted(&mut self, require: bool) {
        self.require_admitted = require;
    }

    /// Registers an admitted member key eligible to hold detector slots.
    pub fn admit_member(&mut self, peer: PeerId) {
        self.admitted.insert(peer);
    }

    /// Evicts all cached obligations belonging to a retired `agreement_digest`.
    pub fn evict_agreement(&mut self, agreement_digest: &Digest) {
        self.seen
            .retain(|k, _| k.agreement_digest != *agreement_digest);
        for queue in self.per_reducer.values_mut() {
            queue.retain(|k| k.agreement_digest != *agreement_digest);
        }
        self.per_reducer.retain(|_, q| !q.is_empty());
        self.reducer_order
            .retain(|p| self.per_reducer.contains_key(p));
    }

    /// Observes a [`SignedChunkCommitment`], verifying its signature and scope first.
    ///
    /// Returns `Ok(Some(proof))` if a conflicting valid statement for the exact same
    /// [`ObligationKey`] was already seen; `Ok(None)` for first-seen or identical replays.
    pub fn observe(&mut self, signed: SignedChunkCommitment) -> Result<Option<VerifiedProof3>> {
        let commitment = signed.verify()?;
        ensure!(
            commitment.org == self.org && commitment.run_id == self.run_id,
            "statement scope disagrees with detector"
        );
        if self.require_admitted && !self.admitted.contains(&commitment.reducer) {
            bail!("unadmitted reducer cannot allocate EquivocationDetector slots");
        }
        let key = commitment.obligation_key();
        if let Some(&prior) = self.seen.get(&key) {
            if prior.payload == signed.payload {
                return Ok(None);
            }
            let proof = Proof3::from_pair(prior, signed, &self.org, &self.run_id)?;
            return Ok(Some(proof));
        }
        let reducer = commitment.reducer;
        if !self.per_reducer.contains_key(&reducer) {
            if self.per_reducer.len() >= self.max_reducers
                && let Some(evicted_reducer) = self.reducer_order.pop_front()
                && let Some(evicted_keys) = self.per_reducer.remove(&evicted_reducer)
            {
                for k in evicted_keys {
                    self.seen.remove(&k);
                }
            }
            self.per_reducer.insert(reducer, VecDeque::new());
            self.reducer_order.push_back(reducer);
        }
        let queue = self.per_reducer.get_mut(&reducer).expect("inserted above");
        if queue.len() >= self.max_entries_per_reducer
            && let Some(oldest) = queue.pop_front()
        {
            self.seen.remove(&oldest);
        }
        self.seen.insert(key, signed);
        queue.push_back(key);
        Ok(None)
    }

    /// Returns the total number of tracked obligation entries currently cached.
    pub fn len(&self) -> usize {
        self.seen.len()
    }

    /// Returns `true` when no obligations are cached.
    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tch::codec::encode;

    fn hex_decode(s: &str) -> Vec<u8> {
        let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        assert_eq!(clean.len() % 2, 0);
        (0..clean.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&clean[i..i + 2], 16).unwrap())
            .collect()
    }

    fn hex_encode(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            use std::fmt::Write;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    fn golden_key() -> SecretKey {
        let seed: [u8; 32] = core::array::from_fn(|i| i as u8);
        SecretKey::from_bytes(&seed)
    }

    /// Scenario: Run every ADR 012 §8.1 golden fixture (sender Merkle tree/branch/root signature,
    /// Mean ChunkCommitment v1 + signature, and ZeroDenominator ChunkCommitment v1 + signature).
    /// Guarantees: Every digest, scalar byte vector, Merkle sibling, root, 326-byte BLAKE3 hash,
    /// and Ed25519 signature matches the ADR 012 §8.1 golden vectors bit-for-bit.
    #[test]
    fn adr012_section_8_1_golden_vectors() -> Result<()> {
        let key = golden_key();
        let peer = *key.public().as_bytes();
        assert_eq!(
            hex_encode(&peer),
            "03a107bff3ce10be1d70dd18e74bc09967e4d6309ba50d5f1ddc8664125531b8"
        );

        let org = [0x11; 32];
        let run_id = [0x22; 32];
        let view_digest = [0x33; 32];
        let agreement = [0x44; 32];
        let group_id = [0x55; 16];

        // 1. Sender SnapshotMerkleRoot fixture: d=2, n=3, chunks [1,2,3], [4,5,6], [1,-0,-2], k=2.
        let c0 = [1.0f32, 2.0, 3.0];
        let c1 = [4.0f32, 5.0, 6.0];
        let c2 = [1.0f32, -0.0, -2.0];
        let c2_bytes = canonical_scalar_bytes(&c2, WirePrecision::Fp24)?;
        assert_eq!(hex_encode(&c2_bytes), "0000803f00000000000000c0");
        assert_eq!(
            hex_encode(&payload_hash(&c2_bytes)),
            "67efd84ed373658f5ad0fecf224616dabb771704f12c74683361956a096a8d27"
        );

        let tree = SnapshotMerkleTree::from_f32_chunks(&[&c0, &c1, &c2], WirePrecision::Fp24)?;
        assert_eq!(tree.height(), 2);
        let branch = tree.branch(GlobalChunkIndex(2))?;
        assert_eq!(branch.siblings.len(), 2);
        assert_eq!(
            hex_encode(&branch.siblings[0]),
            "1e6233c922dbd26667e827f9d943361c5d0c6199496a6642c0de058da110e266"
        );
        assert_eq!(
            hex_encode(&branch.siblings[1]),
            "7dd0553e802fc75d6f6decb0729bd02b8b307d1e2c8471cdb76158e206eb5744"
        );
        assert_eq!(
            hex_encode(&tree.root()),
            "bda68036296b9fd985cc2341b633661af941f7d1ca49e0d38cd55a1b1f40ab6e"
        );
        branch.verify(
            GlobalChunkIndex(2),
            3,
            &payload_hash(&c2_bytes),
            3,
            &tree.root(),
        )?;

        let snap_digest = snapshot_signed_digest(&agreement, &peer, 2, 3, &tree.root());
        assert_eq!(
            hex_encode(&snap_digest),
            "16e7a6a1084d4d0fef0874867678467ab4360e800721e962ec00148092afdffb"
        );
        let signed_root = SignedSnapshotRoot::sign(&agreement, &key, 2, 3, tree.root())?;
        assert_eq!(
            hex_encode(&signed_root.signature),
            "a6fbbc0157429f1dd598bbdc3dc420be69d615c487acbd57faac7037105b6630\
             3f751637837325b23ba9fd2e745171472b727b7ee9d87e05bef360639675b202"
        );
        signed_root.verify(&agreement, &peer, 100, 3)?;

        // 2. Mean ChunkCommitment v1 golden fixture.
        let m_hash = mean_hash(&c2_bytes);
        assert_eq!(
            hex_encode(&m_hash),
            "25e87fa8d5bc9a92300aea9126ec7b95f17f96f98d5a017508447977e6b0b1d3"
        );
        let mut bitmap = [0u8; 32];
        bitmap[0] = 0x03;
        let mean_commitment = ChunkCommitment {
            role: CommitmentRole::Primary,
            kind: CommitmentKind::Mean,
            precision: CommitmentPrecision::Fp24,
            org,
            run_id,
            view_digest,
            agreement_digest: agreement,
            stage: 1,
            round: 9,
            group_id,
            chunk_index: GlobalChunkIndex(2),
            reducer: peer,
            elements: 3,
            positive_bitmap: bitmap,
            weight_sum: 2048,
            input_digest: [0x66; 32],
            mean_hash: m_hash,
        };
        let signed_mean = SignedChunkCommitment::sign(&mean_commitment, &key)?;
        assert_eq!(
            hex_encode(blake3::hash(&signed_mean.payload).as_bytes()),
            "378d01f9d97b2750e530a6a6a9c69eb5a0e10508c28d5500394365e56698c409"
        );
        assert_eq!(
            hex_encode(&signed_mean.signature),
            "52b3aa3a34b194cba4564c9c7628f838501765eac3ee8483fcc7485dab206dd3\
             fffd14dddb2ab06b99b5b7293faae85333e108a56c9bf68aa57555df4b003502"
        );
        assert_eq!(signed_mean.verify()?, mean_commitment);

        // Encoding parity across Raw(Fp24), ExpSplitZstd(Fp24), Raw(Fp32), and ExpSplitZstd(Fp32)
        // plus signed-zero equivalence ([1.0, +0.0, -2.0] vs [1.0, -0.0, -2.0]).
        for wire in [
            WireCodec::Raw(WirePrecision::Fp24),
            WireCodec::ExpSplitZstd(WirePrecision::Fp24),
            WireCodec::Raw(WirePrecision::Fp32),
            WireCodec::ExpSplitZstd(WirePrecision::Fp32),
        ] {
            for vals in [[1.0f32, -0.0, -2.0], [1.0f32, 0.0, -2.0]] {
                let frame = encode(&vals, wire)?;
                let (verified, decoded) = signed_mean.verify_mean_frame(&frame, wire)?;
                assert_eq!(verified, mean_commitment);
                assert_eq!(decoded.len(), 3);
            }
        }

        // 3. ZeroDenominator golden fixture.
        assert_eq!(
            hex_encode(&zero_denominator_input_digest()),
            "a1862076285f353f82426a5fb96bcd3fac573dee04881c4e545982b9a182e02e"
        );
        let zero_commitment = ChunkCommitment::zero_denominator(
            CommitmentRole::Primary,
            CommitmentPrecision::Fp24,
            org,
            run_id,
            view_digest,
            agreement,
            1,
            9,
            group_id,
            GlobalChunkIndex(2),
            peer,
            3,
        )?;
        let signed_zero = SignedChunkCommitment::sign(&zero_commitment, &key)?;
        assert_eq!(
            hex_encode(blake3::hash(&signed_zero.payload).as_bytes()),
            "ef120fcc3d9c931a698d4572f4ba56720bcb8614d5f3b80a5c2953e44fef7a38"
        );
        assert_eq!(
            hex_encode(&signed_zero.signature),
            "dc8ed23e902e4deb459010096b040f0a018dd72c636d8bca6646624122c112d4\
             bcf3433e9cbd69784d9c1c8416506a0b3daddd9fb52b53cb5e34be1bea8fb004"
        );
        assert_eq!(signed_zero.verify()?, zero_commitment);

        // Verify round-trip through 154-byte ResultStreamMetadata.
        let meta = ResultStreamMetadata::from_commitment(&mean_commitment, signed_mean.signature);
        let decoded_meta = ResultStreamMetadata::from_bytes(&meta.to_bytes())?;
        let (rebuilt_c, rebuilt_s) = decoded_meta.rebuild_and_verify(
            CommitmentPrecision::Fp24,
            org,
            run_id,
            view_digest,
            agreement,
            1,
            9,
            group_id,
            peer,
            [0x66; 32],
        )?;
        assert_eq!(rebuilt_c, mean_commitment);
        assert_eq!(rebuilt_s.to_bytes(), signed_mean.to_bytes());
        assert_eq!(hex_decode("0000803f00000000000000c0"), c2_bytes.as_slice());
        Ok(())
    }

    /// Scenario: Exercise Merkle trees at sizes 1, 3, and 65,536 leaves (Carbon P1-4),
    /// plus bad padding indices, extra/missing branch levels, and corrupted siblings.
    /// Guarantees: Valid leaves verify at heights 0, 2, and 16 (512-byte max branch), while
    /// padding leaves, wrong heights, wrong counts, and tampered hashes are all rejected.
    #[test]
    fn merkle_boundaries_1_3_65536_and_branch_rejections() -> Result<()> {
        // n = 1 -> height 0, 0 sibling bytes.
        let t1 = SnapshotMerkleTree::from_f32_chunks(&[&[1.0f32, -2.0]], WirePrecision::Fp24)?;
        assert_eq!(t1.height(), 0);
        let b1 = t1.branch(GlobalChunkIndex(0))?;
        assert!(b1.siblings.is_empty());
        assert!(b1.to_bytes()?.is_empty());
        let p1 = payload_hash(&canonical_scalar_bytes(&[1.0, -2.0], WirePrecision::Fp24)?);
        b1.verify(GlobalChunkIndex(0), 2, &p1, 1, &t1.root())?;
        // Extra level rejected.
        let mut extra = b1.clone();
        extra.siblings.push([0u8; 32]);
        assert!(
            extra
                .verify(GlobalChunkIndex(0), 2, &p1, 1, &t1.root())
                .is_err()
        );

        // n = 3 -> height 2, padding index 3 must be rejected.
        let t3 = SnapshotMerkleTree::from_f32_chunks(
            &[&[1.0f32], &[2.0f32], &[3.0f32]],
            WirePrecision::Fp32,
        )?;
        assert!(t3.branch(GlobalChunkIndex(3)).is_err());
        let b3 = t3.branch(GlobalChunkIndex(2))?;
        let pad_payload = pad_hash(3);
        assert!(
            b3.verify(GlobalChunkIndex(3), 1, &pad_payload, 3, &t3.root())
                .is_err()
        );
        // Truncated branch rejected.
        let short = MerkleBranch {
            siblings: vec![b3.siblings[0]],
        };
        let p2 = payload_hash(&canonical_scalar_bytes(&[3.0], WirePrecision::Fp32)?);
        assert!(
            short
                .verify(GlobalChunkIndex(2), 1, &p2, 3, &t3.root())
                .is_err()
        );

        // n = 65,536 -> height 16, max 512-byte branch.
        let leaves: Vec<(u32, Digest)> = (0..MAX_MERKLE_CHUNKS as u32)
            .map(|k| (4u32, domain_hash("values3", &k.to_le_bytes())))
            .collect();
        let t_max = SnapshotMerkleTree::from_leaf_payloads(&leaves)?;
        assert_eq!(t_max.height(), MAX_MERKLE_HEIGHT);
        for &idx in &[0u32, 1, 32_767, 32_768, 65_535] {
            let b = t_max.branch(GlobalChunkIndex(idx))?;
            let raw = b.to_bytes()?;
            assert_eq!(raw.len(), MAX_MERKLE_BRANCH_BYTES);
            let round = MerkleBranch::from_bytes(&raw, MAX_MERKLE_CHUNKS as u32)?;
            round.verify(
                GlobalChunkIndex(idx),
                4,
                &leaves[idx as usize].1,
                MAX_MERKLE_CHUNKS as u32,
                &t_max.root(),
            )?;
            // Flipping one bit in any sibling fails verification.
            let mut tampered = round;
            tampered.siblings[15][0] ^= 1;
            assert!(
                tampered
                    .verify(
                        GlobalChunkIndex(idx),
                        4,
                        &leaves[idx as usize].1,
                        MAX_MERKLE_CHUNKS as u32,
                        &t_max.root(),
                    )
                    .is_err()
            );
        }
        // n = 65,537 rejected.
        assert!(merkle_height(MAX_MERKLE_CHUNKS as u32 + 1).is_err());
        assert!(merkle_height(0).is_err());
        Ok(())
    }

    /// Scenario: Pin 256 sender roots via dictionary deltas, test substitution attacks,
    /// non-Normal rejections, duplicate indices, out-of-roster tail bits, and §7.3 transcript
    /// reconstruction with 25% newcomer cap and local participation verification (Carbon P1-4).
    /// Guarantees: Full 256-entry delta fits within 26,884 bytes, substitutions and role
    /// violations fail atomically, and reconstructed `input_digest` matches checked weights.
    #[test]
    fn dictionary_pinning_256_roots_substitution_and_transcript_reconstruction() -> Result<()> {
        let agreement = [0xaa; 32];
        let mut keys: Vec<SecretKey> = (0..MAX_PEERS)
            .map(|i| {
                let mut seed = [0u8; 32];
                seed[0..4].copy_from_slice(&(i as u32 + 1).to_le_bytes());
                SecretKey::from_bytes(&seed)
            })
            .collect();
        keys.sort_by_key(|k| *k.public().as_bytes());
        let roster: Vec<(PeerId, AveragingMode)> = keys
            .iter()
            .enumerate()
            .map(|(i, k)| {
                let mode = if i == 255 {
                    AveragingMode::Observer
                } else {
                    AveragingMode::Normal
                };
                (*k.public().as_bytes(), mode)
            })
            .collect();

        let mut cache = DictionaryPinCache::new(agreement, roster.clone(), 10_000, 4)?;
        let mut entries = Vec::with_capacity(255);
        for (i, key) in keys.iter().enumerate().take(255) {
            let root = domain_hash("test-root", &(i as u32).to_le_bytes());
            let signed = SignedSnapshotRoot::sign(&agreement, key, (i as u64) + 1, 4, root)?;
            entries.push(DictionaryEntry::from_signed_root(i as u8, &signed));
        }
        let wire = encode_dictionary_delta(&entries)?;
        assert!(wire.len() <= MAX_DICTIONARY_DELTA_BYTES);
        assert_eq!(cache.apply_delta_bytes(&wire)?, 255);
        // Exact replay of pinned entries succeeds with 0 new pins.
        assert_eq!(cache.apply_delta_bytes(&wire)?, 0);

        // Substitution attack: same index 0, different valid signed root MUST fail.
        let alt_root = domain_hash("test-root", b"evil");
        let alt_signed = SignedSnapshotRoot::sign(&agreement, &keys[0], 1, 4, alt_root)?;
        let alt_entry = DictionaryEntry::from_signed_root(0, &alt_signed);
        assert!(cache.pin_entry(alt_entry).is_err());

        // Observer (index 255) cannot carry a positive root.
        let obs_signed = SignedSnapshotRoot::sign(&agreement, &keys[255], 1, 4, [9; 32])?;
        assert!(
            cache
                .pin_entry(DictionaryEntry::from_signed_root(255, &obs_signed))
                .is_err()
        );

        // Reconstruct transcript with 1 baseline (index 0, d=1 -> F=1024) and 2 newcomers
        // (indices 1 & 2, d=2 & d=3 -> c = floor(1024/(3*2)) = 170 each, U = 340, F+U = 1364).
        let mut baselines = BTreeSet::new();
        baselines.insert(roster[0].0);
        let mut bitmap = [0u8; 32];
        bitmap[0] = 0b0000_0111; // indices 0, 1, 2
        let tr = cache.reconstruct_input_digest(GlobalChunkIndex(1), &bitmap, 1364, &baselines)?;
        assert_eq!(tr.baseline_total, 1024);
        assert_eq!(tr.newcomer_total, 340);
        assert!(!tr.baseline_only);
        assert_eq!(tr.entries.len(), 3);
        assert_eq!(tr.entries[0].derived_weight, 1024);
        assert_eq!(tr.entries[1].derived_weight, 170);
        assert_eq!(tr.entries[2].derived_weight, 170);

        // Local participation checks: positive present with matching root, zero absent.
        assert_eq!(
            tr.verify_local_participation(1, 2, Some(&entries[1].root))?,
            Some(170)
        );
        assert!(
            tr.verify_local_participation(1, 2, Some(&[0xff; 32]))
                .is_err()
        );
        assert!(
            tr.verify_local_participation(3, 4, Some(&entries[3].root))
                .is_err()
        );
        assert_eq!(tr.verify_local_participation(3, 0, None)?, None);
        assert!(tr.verify_local_participation(1, 0, None).is_err());

        // Wrong sum or Observer bit set in bitmap rejected.
        assert!(
            cache
                .reconstruct_input_digest(GlobalChunkIndex(1), &bitmap, 1365, &baselines)
                .is_err()
        );
        let mut bad_bitmap = bitmap;
        bad_bitmap[31] |= 0x80; // index 255 = Observer
        assert!(
            cache
                .reconstruct_input_digest(GlobalChunkIndex(1), &bad_bitmap, 1364, &baselines)
                .is_err()
        );
        Ok(())
    }

    /// Scenario: Test `Proof3` equivocation verification across same-obligation split claims
    /// (Mean vs Mean, Mean vs ZeroDenominator), identical replays, different roles (Primary vs
    /// Audit/Backup), different agreements, different groups, different reducers, and wrong scope.
    /// Guarantees: Only two distinct valid statements for the exact same obligation form a valid
    /// 781-byte `Proof3`; different roles/agreements/groups/keys and identical payloads are rejected.
    #[test]
    fn proof3_role_agreement_separation_and_split_claim_verification() -> Result<()> {
        let key = golden_key();
        let peer = *key.public().as_bytes();
        let other_key = SecretKey::from_bytes(&[0x99; 32]);
        let other_peer = *other_key.public().as_bytes();
        let org = [0x11; 32];
        let run_id = [0x22; 32];
        let view = [0x33; 32];
        let agreement = [0x44; 32];
        let group = [0x55; 16];

        let mut bitmap = [0u8; 32];
        bitmap[0] = 0x03;
        let base_mean = ChunkCommitment {
            role: CommitmentRole::Primary,
            kind: CommitmentKind::Mean,
            precision: CommitmentPrecision::Fp24,
            org,
            run_id,
            view_digest: view,
            agreement_digest: agreement,
            stage: 0,
            round: 4,
            group_id: group,
            chunk_index: GlobalChunkIndex(1),
            reducer: peer,
            elements: 3,
            positive_bitmap: bitmap,
            weight_sum: 2048,
            input_digest: [0x66; 32],
            mean_hash: [0x77; 32],
        };
        let s_primary = SignedChunkCommitment::sign(&base_mean, &key)?;

        // 1. Identical replay cannot form Proof3.
        assert!(Proof3::from_pair(s_primary, s_primary, &org, &run_id).is_err());

        // 2. Different role (Audit / Backup) for same chunk cannot form Proof3.
        for alt_role in [CommitmentRole::Audit, CommitmentRole::Backup] {
            let mut c = base_mean;
            c.role = alt_role;
            c.mean_hash = [0x88; 32];
            let s_alt = SignedChunkCommitment::sign(&c, &key)?;
            assert!(Proof3::from_pair(s_primary, s_alt, &org, &run_id).is_err());
        }

        // 3. Different agreement, different group, different view, or different reducer cannot form Proof3.
        let mut diff_agreement = base_mean;
        diff_agreement.agreement_digest = [0x45; 32];
        diff_agreement.mean_hash = [0x88; 32];
        assert!(
            Proof3::from_pair(
                s_primary,
                SignedChunkCommitment::sign(&diff_agreement, &key)?,
                &org,
                &run_id
            )
            .is_err()
        );

        let mut diff_group = base_mean;
        diff_group.group_id = [0x56; 16];
        diff_group.mean_hash = [0x88; 32];
        assert!(
            Proof3::from_pair(
                s_primary,
                SignedChunkCommitment::sign(&diff_group, &key)?,
                &org,
                &run_id
            )
            .is_err()
        );

        let mut diff_reducer = base_mean;
        diff_reducer.reducer = other_peer;
        diff_reducer.mean_hash = [0x88; 32];
        assert!(
            Proof3::from_pair(
                s_primary,
                SignedChunkCommitment::sign(&diff_reducer, &other_key)?,
                &org,
                &run_id
            )
            .is_err()
        );

        // 4. Real split claim: same obligation, different mean_hash -> valid 781-byte Proof3!
        let mut split_mean = base_mean;
        split_mean.mean_hash = [0x88; 32];
        let s_split = SignedChunkCommitment::sign(&split_mean, &key)?;
        let verified = Proof3::from_pair(s_split, s_primary, &org, &run_id)?;
        assert_eq!(verified.target, peer);
        assert_eq!(verified.stage, 0);
        assert_eq!(verified.round, 4);
        assert_eq!(verified.role, CommitmentRole::Primary);
        assert_eq!(verified.chunk_index, GlobalChunkIndex(1));
        let wire = verified.proof.to_bytes();
        assert_eq!(wire.len(), PROOF3_LEN);
        let parsed = Proof3::from_bytes(&wire)?;
        assert_eq!(parsed.verify(&org, &run_id)?.proof_id, verified.proof_id);
        // Wrong scope fails verification.
        assert!(parsed.verify(&[0x12; 32], &run_id).is_err());
        assert!(parsed.verify(&org, &[0x23; 32]).is_err());
        // Unsorted pair fails verification.
        let unsorted = Proof3 {
            first: verified.proof.second,
            second: verified.proof.first,
        };
        assert!(unsorted.verify(&org, &run_id).is_err());

        // 5. Real split claim: Mean vs ZeroDenominator on same obligation -> valid Proof3!
        let zero = ChunkCommitment::zero_denominator(
            CommitmentRole::Primary,
            CommitmentPrecision::Fp24,
            org,
            run_id,
            view,
            agreement,
            0,
            4,
            group,
            GlobalChunkIndex(1),
            peer,
            3,
        )?;
        let s_zero = SignedChunkCommitment::sign(&zero, &key)?;
        let verified_mz = Proof3::from_pair(s_primary, s_zero, &org, &run_id)?;
        assert_eq!(verified_mz.target, peer);

        // 6. EquivocationDetector ignores replays & different roles, catches split claims.
        let mut detector = EquivocationDetector::new(org, run_id, 16, 16)?;
        assert!(detector.observe(s_primary)?.is_none());
        assert!(detector.observe(s_primary)?.is_none());
        let mut audit = base_mean;
        audit.role = CommitmentRole::Audit;
        audit.mean_hash = [0x99; 32];
        assert!(
            detector
                .observe(SignedChunkCommitment::sign(&audit, &key)?)?
                .is_none()
        );
        let caught = detector
            .observe(s_split)?
            .expect("split claim must trigger Proof3");
        assert_eq!(caught.proof_id, verified.proof_id);
        Ok(())
    }

    /// Scenario: Exercise all Wave 2 review regressions (P1-1, P1-2, P1-6, P2-1, P2-4):
    /// out-of-profile `elements > 524_288`, impossible `Mean` weight sums, `Backup + ZeroDenominator`,
    /// under-quorum `Backup + Mean`, identical-payload distinct-sig `Proof3`, non-strict malleable
    /// Ed25519 signature, `pad_hash` leaf substitution, swapped Merkle siblings, unnormalized
    /// canonical bytes, full 256-Normal 26,884-byte delta, per-stream `ResultStreamDictionary`
    /// duplicate & omitted-delta rejection, and per-reducer `EquivocationDetector` isolation.
    /// Guarantees: Every malformed or adversarial input fails closed, 256 Normals fit in exact
    /// 26,884 bytes, and a noisy peer cannot evict another reducer's active obligations.
    #[test]
    fn wave2_review_regressions_bounds_streams_malleability_and_isolation() -> Result<()> {
        let key = golden_key();
        let peer = *key.public().as_bytes();
        let other_key = SecretKey::from_bytes(&[0x55; 32]);
        let other_peer = *other_key.public().as_bytes();
        let org = [0x11; 32];
        let run_id = [0x22; 32];
        let view = [0x33; 32];
        let agreement = [0x44; 32];
        let group = [0x55; 16];

        // P1-1: elements > 524_288 and 0 rejected across ChunkCommitment, MerkleBranch, and Tree.
        assert!(
            SnapshotMerkleTree::from_leaf_payloads(&[(MAX_V3_CHUNK_ELEMS as u32 + 1, [0; 32])])
                .is_err()
        );
        let mut bitmap = [0u8; 32];
        bitmap[0] = 0x01;
        let mut c = ChunkCommitment {
            role: CommitmentRole::Primary,
            kind: CommitmentKind::Mean,
            precision: CommitmentPrecision::Fp24,
            org,
            run_id,
            view_digest: view,
            agreement_digest: agreement,
            stage: 0,
            round: 1,
            group_id: group,
            chunk_index: GlobalChunkIndex(0),
            reducer: peer,
            elements: MAX_V3_CHUNK_ELEMS as u32 + 1,
            positive_bitmap: bitmap,
            weight_sum: 1024,
            input_digest: [0x66; 32],
            mean_hash: [0x77; 32],
        };
        assert!(c.validate().is_err());
        c.elements = 0;
        assert!(c.validate().is_err());
        c.elements = 3;
        c.stage = 16;
        assert!(c.validate().is_err());
        c.stage = 0;
        c.round = 0;
        assert!(c.validate().is_err());
        c.round = 1;

        // P1-1: Impossible Mean weight_sum (< 1024 for 1 bit, or non-multiple of 1024 for 1 bit).
        c.weight_sum = 1;
        assert!(c.validate().is_err());
        c.weight_sum = 1025;
        assert!(c.validate().is_err());
        c.weight_sum = 1024;
        c.validate()?;

        // P1-1: Backup + ZeroDenominator rejected, Backup + Mean requires >= 2 bits and valid sum.
        assert!(
            ChunkCommitment::zero_denominator(
                CommitmentRole::Backup,
                CommitmentPrecision::Fp24,
                org,
                run_id,
                view,
                agreement,
                0,
                1,
                group,
                GlobalChunkIndex(0),
                peer,
                3,
            )
            .is_err()
        );
        let mut b_mean = c;
        b_mean.role = CommitmentRole::Backup;
        assert!(b_mean.validate().is_err()); // only 1 bit
        b_mean.positive_bitmap[0] = 0x03; // 2 bits
        b_mean.weight_sum = 2049; // 2 bits => both baselines => must be multiple of 1024
        assert!(b_mean.validate().is_err());
        b_mean.weight_sum = 2048;
        b_mean.validate()?;
        b_mean.positive_bitmap[0] = 0x07; // 3 bits (2 baselines + 1 newcomer)
        b_mean.weight_sum = 2048; // < 2048 + 1
        assert!(b_mean.validate().is_err());
        b_mean.weight_sum = 2049;
        b_mean.validate()?;

        // Corrupted ZeroDenominator fields rejected.
        let mut z = ChunkCommitment::zero_denominator(
            CommitmentRole::Primary,
            CommitmentPrecision::Fp24,
            org,
            run_id,
            view,
            agreement,
            0,
            1,
            group,
            GlobalChunkIndex(0),
            peer,
            3,
        )?;
        z.mean_hash[0] = 1;
        assert!(z.validate().is_err());
        z.mean_hash[0] = 0;
        z.input_digest[0] ^= 1;
        assert!(z.validate().is_err());

        // P2-4: Identical 326-byte payload + distinct signature bytes rejected in Proof3.
        let s1 = SignedChunkCommitment::sign(&c, &key)?;
        let mut s1_diff_sig = s1;
        s1_diff_sig.signature[0] ^= 1;
        assert!(Proof3::from_pair(s1, s1_diff_sig, &org, &run_id).is_err());
        let forced = Proof3 {
            first: s1,
            second: s1_diff_sig,
        };
        assert!(forced.verify(&org, &run_id).is_err());

        // P2-4: Malleable / non-canonical Ed25519 signature (S >= L: high bits set in scalar) rejected.
        let mut bad_sig = s1;
        // Adding curve order L (or setting top nibble 0xf0 of S) produces S >= L.
        bad_sig.signature[63] |= 0xf0;
        assert!(bad_sig.verify().is_err());

        // P2-1 + P2-4: from_canonical_chunks rejects -0.0 bits & unquantized FP24; swapped branch fails.
        let neg_zero_raw = (-0.0f32).to_le_bytes();
        assert!(
            SnapshotMerkleTree::from_canonical_chunks(&[&neg_zero_raw], WirePrecision::Fp24)
                .is_err()
        );
        let non_fp24_raw = f32::from_bits(0x3f80_0001).to_le_bytes();
        assert!(
            SnapshotMerkleTree::from_canonical_chunks(&[&non_fp24_raw], WirePrecision::Fp24)
                .is_err()
        );
        let valid_canon = canonical_scalar_bytes(&[1.0, -0.0, -2.0], WirePrecision::Fp24)?;
        let t_canon =
            SnapshotMerkleTree::from_canonical_chunks(&[&valid_canon], WirePrecision::Fp24)?;
        assert_eq!(t_canon.height(), 0);

        let t3 = SnapshotMerkleTree::from_f32_chunks(
            &[&[1.0f32], &[2.0f32], &[3.0f32]],
            WirePrecision::Fp24,
        )?;
        let mut swapped = t3.branch(GlobalChunkIndex(2))?;
        swapped.siblings.swap(0, 1);
        let p2 = payload_hash(&canonical_scalar_bytes(&[3.0], WirePrecision::Fp24)?);
        assert!(
            swapped
                .verify(GlobalChunkIndex(2), 1, &p2, 3, &t3.root())
                .is_err()
        );
        // Substituting pad_hash(3) as payload for real leaf 2 fails.
        let b2 = t3.branch(GlobalChunkIndex(2))?;
        assert!(
            b2.verify(GlobalChunkIndex(2), 1, &pad_hash(3), 3, &t3.root())
                .is_err()
        );

        // P1-2 + P2-4: Full 256 Normals exact 26,884-byte delta + ResultStreamDictionary rules.
        let mut all_keys: Vec<SecretKey> = (0..MAX_PEERS)
            .map(|i| {
                let mut seed = [0u8; 32];
                seed[0..4].copy_from_slice(&(i as u32 + 1000).to_le_bytes());
                SecretKey::from_bytes(&seed)
            })
            .collect();
        all_keys.sort_by_key(|k| *k.public().as_bytes());
        let all_roster: Vec<(PeerId, AveragingMode)> = all_keys
            .iter()
            .map(|k| (*k.public().as_bytes(), AveragingMode::Normal))
            .collect();
        let all_entries: Vec<DictionaryEntry> = all_keys
            .iter()
            .enumerate()
            .map(|(i, k)| {
                let root = domain_hash("r256", &(i as u32).to_le_bytes());
                let sr = SignedSnapshotRoot::sign(&agreement, k, 1, 2, root).unwrap();
                DictionaryEntry::from_signed_root(i as u8, &sr)
            })
            .collect();
        let full_delta = encode_dictionary_delta(&all_entries)?;
        assert_eq!(full_delta.len(), MAX_DICTIONARY_DELTA_BYTES);

        let mut shared_cache = DictionaryPinCache::new(agreement, all_roster.clone(), 100, 2)?;
        let mut stream_a = ResultStreamDictionary::new();
        let mut stream_b = ResultStreamDictionary::new();
        // Stream A supplies all 256 entries.
        assert_eq!(
            stream_a.apply_delta_bytes(&mut shared_cache, &full_delta)?,
            256
        );
        // Intra-stream duplicate on Stream A MUST be rejected!
        let dup_one = encode_dictionary_delta(&[all_entries[0]])?;
        assert!(
            stream_a
                .apply_delta_bytes(&mut shared_cache, &dup_one)
                .is_err()
        );

        // Stream B has NOT supplied index 0 yet — even though Stream A pinned index 0 in
        // `shared_cache`, Stream B MUST reject bitmap bit 0 until Stream B supplies it!
        let mut baselines = BTreeSet::new();
        baselines.insert(all_roster[0].0);
        let mut bm0 = [0u8; 32];
        bm0[0] = 0x01;
        assert!(
            stream_b
                .reconstruct_input_digest(
                    &shared_cache,
                    GlobalChunkIndex(0),
                    &bm0,
                    1024,
                    &baselines
                )
                .is_err()
        );
        // Once Stream B supplies index 0 itself (0 newly pinned globally, valid cache hit), it succeeds!
        assert_eq!(stream_b.apply_delta_bytes(&mut shared_cache, &dup_one)?, 0);
        stream_b.reconstruct_input_digest(
            &shared_cache,
            GlobalChunkIndex(0),
            &bm0,
            1024,
            &baselines,
        )?;

        // P1-6: EquivocationDetector per-reducer quota prevents cross-peer eviction blinding.
        let mut det = EquivocationDetector::new(org, run_id, 4, 2)?;
        det.set_require_admitted(true);
        det.admit_member(peer);
        det.admit_member(other_peer);

        // Unadmitted key rejected.
        let unadm_key = SecretKey::from_bytes(&[0xaa; 32]);
        let mut unadm_c = c;
        unadm_c.reducer = *unadm_key.public().as_bytes();
        assert!(
            det.observe(SignedChunkCommitment::sign(&unadm_c, &unadm_key)?)
                .is_err()
        );

        // Observe target peer's first statement.
        assert!(det.observe(s1)?.is_none());
        // Noisy `other_peer` floods 10 distinct chunks — its own queue caps at 2, NEVER evicting `peer`!
        for k in 0..10u32 {
            let mut flood = c;
            flood.reducer = other_peer;
            flood.chunk_index = GlobalChunkIndex(k);
            assert!(
                det.observe(SignedChunkCommitment::sign(&flood, &other_key)?)?
                    .is_none()
            );
        }
        // Target peer's conflicting statement is STILL caught!
        let mut s2_c = c;
        s2_c.mean_hash = [0x99; 32];
        let s2 = SignedChunkCommitment::sign(&s2_c, &key)?;
        assert!(det.observe(s2)?.is_some());
        det.evict_agreement(&agreement);
        assert!(det.is_empty());
        Ok(())
    }
}
