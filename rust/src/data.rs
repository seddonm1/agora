//! Immutable Parquet shards, physical holdout rows, exact document provenance,
//! deterministic quarantine filtering, and bounded CPU tokenization.
//! Inspection hashes every byte. Nulls and empty strings keep their physical
//! positions but emit no tokens. Each nonempty document ends in one EOS.
use crate::models::spec::{TokenSpec, VerifiedTokenizer};
use anyhow::{Context, Result, bail, ensure};
use parquet::{
    basic::{ConvertedType, LogicalType, Repetition, Type as Physical},
    column::reader::ColumnReader,
    file::reader::{FileReader, SerializedFileReader},
    schema::types::SchemaDescriptor,
};
use std::{
    borrow::Cow,
    collections::{BTreeMap, VecDeque},
    fmt,
    fs::{self, File},
    ops::Range,
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex, MutexGuard},
    thread::{self, JoinHandle},
    time::SystemTime,
};
use tch::{Device, Tensor};
use tokenizers::{EncodeOptions, Token};

/// Content-addressed 32-byte digest identifying an immutable Parquet corpus (`agora-corpus-v2`).
pub type CorpusId = [u8; 32];

/// Shard-local zero-based physical row coordinate within a corpus.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DocumentCoordinate {
    /// Zero-based shard index in sorted file order from [`CorpusIndex::inspect`].
    pub shard_idx: u64,
    /// Zero-based physical row within that shard (including nulls, empties, and holdouts).
    pub physical_row: u64,
}

/// Canonical globally unique identifier of a physical document within a corpus.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DocumentId {
    /// Content-addressed corpus digest.
    pub corpus_id: CorpusId,
    /// Zero-based shard index in sorted file order.
    pub shard_idx: u64,
    /// Zero-based physical row within that shard.
    pub physical_row: u64,
}

impl DocumentId {
    /// Returns the shard-local coordinate `(shard_idx, physical_row)`.
    pub const fn coordinate(self) -> DocumentCoordinate {
        DocumentCoordinate {
            shard_idx: self.shard_idx,
            physical_row: self.physical_row,
        }
    }
}

/// Specific training or validation traversal occurrence of a physical document.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DocumentOccurrence {
    /// Physical document identity.
    pub document: DocumentId,
    /// Zero-based epoch (or validation wraparound traversal index).
    pub epoch: u64,
}

/// Logical split from which a [`BatchProvenance`] window was constructed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CorpusSplit {
    /// Training rows (`global_row % 100 != 99`).
    Training,
    /// Validation holdout rows (`global_row % 100 == 99`).
    Validation,
}

/// Compact 16-byte run covering half-open token interval `[prev_end, end)` from one
/// physical document occurrence inside a [`HostBatch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ProvenanceRun {
    /// Global physical row offset across sorted shards.
    pub global_row: u64,
    /// Exclusive end token index in the `(N + 1)`-token window.
    pub end: u32,
    /// Non-negative offset from `BatchProvenance::first_epoch`.
    pub epoch_delta: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShardBounds {
    first_global_row: u64,
    physical_rows: u64,
}

fn resolve_global_row(
    corpus_id: CorpusId,
    shard_bounds: &[ShardBounds],
    global_row: u64,
) -> Result<DocumentId> {
    let idx = shard_bounds.partition_point(|b| b.first_global_row <= global_row);
    ensure!(idx > 0, "global row {global_row} precedes first shard");
    let shard_idx = idx - 1;
    let b = shard_bounds[shard_idx];
    let physical_row = global_row
        .checked_sub(b.first_global_row)
        .context("physical row subtraction underflow")?;
    ensure!(
        physical_row < b.physical_rows,
        "global row {global_row} outside shard {shard_idx} (physical_rows={})",
        b.physical_rows
    );
    Ok(DocumentId {
        corpus_id,
        shard_idx: shard_idx as u64,
        physical_row,
    })
}

/// Bounded run-length provenance metadata for every token in a [`HostBatch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchProvenance {
    corpus_id: CorpusId,
    split: CorpusSplit,
    first_epoch: u64,
    runs: Box<[ProvenanceRun]>,
    shard_bounds: Arc<[ShardBounds]>,
}

impl BatchProvenance {
    /// Corpus identity from which this window was constructed.
    pub const fn corpus_id(&self) -> CorpusId {
        self.corpus_id
    }

    /// Logical split (`Training` or `Validation`).
    pub const fn split(&self) -> CorpusSplit {
        self.split
    }

    /// Epoch of the first run in this window.
    pub const fn first_epoch(&self) -> u64 {
        self.first_epoch
    }

    /// Raw compact provenance runs covering `0..ids.len()`.
    pub fn runs(&self) -> &[ProvenanceRun] {
        &self.runs
    }

    /// Resolves a single [`ProvenanceRun`] to its [`DocumentOccurrence`].
    pub fn resolve_run(&self, run: &ProvenanceRun) -> Result<DocumentOccurrence> {
        let document = resolve_global_row(self.corpus_id, &self.shard_bounds, run.global_row)?;
        let epoch = self
            .first_epoch
            .checked_add(u64::from(run.epoch_delta))
            .context("provenance epoch overflow")?;
        Ok(DocumentOccurrence { document, epoch })
    }

    /// Iterates over every ordered run's [`DocumentOccurrence`] in this window.
    pub fn occurrences(&self) -> impl Iterator<Item = DocumentOccurrence> + '_ {
        self.runs.iter().map(|r| {
            self.resolve_run(r)
                .expect("validated BatchProvenance run always resolves")
        })
    }

    /// Iterates over ordered [`DocumentOccurrence`] runs intersecting `token_range`.
    pub fn occurrences_in(
        &self,
        token_range: Range<usize>,
    ) -> Result<impl Iterator<Item = DocumentOccurrence> + '_> {
        let total = self.runs.last().map_or(0usize, |r| r.end as usize);
        ensure!(
            token_range.start <= token_range.end && token_range.end <= total,
            "token range {:?} out of bounds 0..{total}",
            token_range
        );
        let start_u32 = u32::try_from(token_range.start).context("token range start overflow")?;
        let end_u32 = u32::try_from(token_range.end).context("token range end overflow")?;
        let first_idx = if token_range.is_empty() {
            self.runs.len()
        } else {
            // First run whose exclusive `end` is strictly greater than `start_u32`.
            self.runs.partition_point(|r| r.end <= start_u32)
        };
        let mut last_idx = first_idx;
        if !token_range.is_empty() {
            while last_idx < self.runs.len() {
                let run_start = if last_idx == 0 {
                    0
                } else {
                    self.runs[last_idx - 1].end
                };
                if run_start >= end_u32 {
                    break;
                }
                last_idx += 1;
            }
        }
        Ok(self.runs[first_idx..last_idx].iter().map(|r| {
            self.resolve_run(r)
                .expect("validated BatchProvenance run always resolves")
        }))
    }

    /// Returns distinct [`DocumentId`]s in first-token order across this window.
    pub fn distinct_documents(&self) -> Vec<DocumentId> {
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for occ in self.occurrences() {
            if seen.insert(occ.document) {
                out.push(occ.document);
            }
        }
        out
    }

    /// Returns distinct [`DocumentOccurrence`]s in first-token order across this window.
    pub fn distinct_occurrences(&self) -> Vec<DocumentOccurrence> {
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for occ in self.occurrences() {
            if seen.insert(occ) {
                out.push(occ);
            }
        }
        out
    }

    /// Canonical BLAKE3 digest of this window's complete provenance run sequence.
    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"agora-batch-provenance-v1\0");
        h.update(&self.corpus_id);
        h.update(&[match self.split {
            CorpusSplit::Training => 0,
            CorpusSplit::Validation => 1,
        }]);
        h.update(&self.first_epoch.to_le_bytes());
        h.update(&(self.runs.len() as u64).to_le_bytes());
        for r in &self.runs {
            h.update(&r.global_row.to_le_bytes());
            h.update(&r.end.to_le_bytes());
            h.update(&r.epoch_delta.to_le_bytes());
        }
        *h.finalize().as_bytes()
    }
}

/// Pure, immutable document exclusion snapshot applied deterministically at logical batch
/// boundaries without mutating corpus identity or shuffle windows (ADR 011 §4.7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocumentFilter {
    /// Corpus to which this exclusion filter applies.
    pub corpus_id: CorpusId,
    /// Monotonic revision number chosen by the caller.
    pub revision: u64,
    /// Canonical BLAKE3 digest over `corpus_id` and sorted excluded coordinates.
    pub digest: [u8; 32],
    excluded: Box<[DocumentCoordinate]>,
}

impl DocumentFilter {
    /// Creates an empty filter (no documents excluded) at revision 0.
    pub fn empty(corpus_id: CorpusId) -> Self {
        Self::new(corpus_id, 0, Vec::new())
    }

    /// Creates a canonical sorted, deduplicated exclusion filter.
    pub fn new(
        corpus_id: CorpusId,
        revision: u64,
        mut coordinates: Vec<DocumentCoordinate>,
    ) -> Self {
        coordinates.sort();
        coordinates.dedup();
        let mut h = blake3::Hasher::new();
        h.update(b"agora-doc-filter-v1\0");
        h.update(&corpus_id);
        h.update(&(coordinates.len() as u64).to_le_bytes());
        for c in &coordinates {
            h.update(&c.shard_idx.to_le_bytes());
            h.update(&c.physical_row.to_le_bytes());
        }
        Self {
            corpus_id,
            revision,
            digest: *h.finalize().as_bytes(),
            excluded: coordinates.into_boxed_slice(),
        }
    }

    /// Returns `true` if `coord` is excluded by this filter.
    pub fn is_excluded(&self, coord: DocumentCoordinate) -> bool {
        self.excluded.binary_search(&coord).is_ok()
    }

    /// Number of excluded document coordinates.
    pub fn len(&self) -> usize {
        self.excluded.len()
    }

    /// Returns `true` if no documents are excluded.
    pub fn is_empty(&self) -> bool {
        self.excluded.is_empty()
    }

    /// Canonical sorted slice of excluded coordinates.
    pub fn coordinates(&self) -> &[DocumentCoordinate] {
        &self.excluded
    }
}

/// Typed fail-closed error returned when a complete training epoch produces zero eligible tokens
/// after applying the active [`DocumentFilter`] (ADR 011 §4.8).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoUsableTrainingDocuments {
    /// Content-addressed corpus identity.
    pub corpus_id: CorpusId,
    /// Active filter digest when the empty epoch completed.
    pub filter_digest: [u8; 32],
    /// Epoch index that yielded zero tokens.
    pub epoch: u64,
    /// Total physical training rows visited in that epoch.
    pub visited_rows: u64,
    /// Nonempty training documents seen before filtering in that epoch.
    pub nonempty_docs: u64,
}

impl fmt::Display for NoUsableTrainingDocuments {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "no usable training documents in epoch {} (visited_rows={}, nonempty_docs={}, filter={:02x}{:02x}{:02x}{:02x}...)",
            self.epoch,
            self.visited_rows,
            self.nonempty_docs,
            self.filter_digest[0],
            self.filter_digest[1],
            self.filter_digest[2],
            self.filter_digest[3],
        )
    }
}

impl std::error::Error for NoUsableTrainingDocuments {}

struct StreamLimits;
impl StreamLimits {
    const SHUFFLE_BYTES: usize = 2 * 1024 * 1024;
    const DOC: usize = 65536;
    const DOCS: usize = 64;
    const BYTES: usize = 256 * 1024;
    const IDS: usize = Self::BYTES + Self::DOCS;
    // Account for raw text (BYTES), encoded u32 IDs (4 * IDS), chunk headers + run metadata,
    // keeping per-job lease bounded well within the 16 MiB pool budget (ADR 011 §4.4).
    const LEASE: usize = Self::BYTES + 4 * Self::IDS + 32 * Self::DOCS + 8192;
}
fn window(batch: usize, context: usize) -> Result<usize> {
    ensure!(batch > 0 && context > 0, "invalid batch shape");
    let n = batch.checked_mul(context).context("batch overflow")?;
    ensure!(n <= 128 * 65536, "batch window exceeds training limit");
    Ok(n)
}

/// One contiguous host window including the shifted target at the end and exact
/// physical document provenance for every token.
pub struct HostBatch {
    ids: Vec<i64>,
    batch: usize,
    context: usize,
    provenance: BatchProvenance,
}
impl HostBatch {
    /// Batch row count `B`.
    pub const fn batch(&self) -> usize {
        self.batch
    }

    /// Sequence context length `T`.
    pub const fn context(&self) -> usize {
        self.context
    }

    /// Returns the compact run-length provenance covering every token in `0..ids.len()`.
    pub fn provenance(&self) -> &BatchProvenance {
        &self.provenance
    }

    /// Iterates over every ordered document occurrence contributing to this window.
    pub fn occurrences(&self) -> impl Iterator<Item = DocumentOccurrence> + '_ {
        self.provenance.occurrences()
    }

    /// Iterates over ordered document occurrences intersecting `token_range` (within `0..=B*T`).
    pub fn occurrences_in(
        &self,
        token_range: Range<usize>,
    ) -> Result<impl Iterator<Item = DocumentOccurrence> + '_> {
        self.provenance.occurrences_in(token_range)
    }

    /// Returns the combined `(input + shifted target)` token range `[r, r + b*T + 1)` for
    /// microbatch `index` of `micros`.
    pub fn microbatch_token_range(&self, index: u16, micros: u16) -> Result<Range<usize>> {
        let m = usize::from(micros);
        let i = usize::from(index);
        ensure!(
            m >= 1 && m <= self.batch && self.batch.is_multiple_of(m),
            "microbatches {m} must divide batch {}",
            self.batch
        );
        ensure!(i < m, "microbatch index {i} out of range 0..{m}");
        let b = self.batch / m;
        let elems = b
            .checked_mul(self.context)
            .context("microbatch elements overflow")?;
        let start = i.checked_mul(elems).context("microbatch offset overflow")?;
        let end = start
            .checked_add(elems)
            .and_then(|v| v.checked_add(1))
            .context("microbatch end overflow")?;
        ensure!(end <= self.ids.len(), "microbatch slice out of bounds");
        Ok(start..end)
    }

    /// Extracts microbatch `index` out of `micros` (which must divide `self.batch`) as
    /// `(input_i64_tokens, shifted_target_u32_tokens)`, validating every ID is in `0..vocab_size`.
    pub fn microbatch(
        &self,
        index: u16,
        micros: u16,
        vocab_size: u32,
    ) -> Result<(Vec<i64>, Vec<u32>)> {
        let range = self.microbatch_token_range(index, micros)?;
        let elems = range.len() - 1;
        let x_slice = &self.ids[range.start..range.start + elems];
        let y_slice = &self.ids[range.start + 1..range.end];
        let mut x = Vec::with_capacity(elems);
        let mut y = Vec::with_capacity(elems);
        for (&xi, &yi) in x_slice.iter().zip(y_slice) {
            ensure!(
                xi >= 0 && u32::try_from(xi).is_ok_and(|v| v < vocab_size),
                "input token {xi} out of range 0..{vocab_size}"
            );
            let yu = u32::try_from(yi)
                .ok()
                .filter(|&v| v < vocab_size)
                .with_context(|| format!("target token {yi} out of range 0..{vocab_size}"))?;
            x.push(xi);
            y.push(yu);
        }
        Ok((x, y))
    }

    /// Computes the BLAKE3 label digest `H("labels", le16(index), targets_u32_le...)` directly
    /// from the borrowed batch buffer without allocating full-batch microbatch vectors (P1-5/9).
    pub fn target_labels_digest(
        &self,
        index: u16,
        micros: u16,
        vocab_size: u32,
    ) -> Result<[u8; 32]> {
        let range = self.microbatch_token_range(index, micros)?;
        let elems = range.len() - 1;
        let x_slice = &self.ids[range.start..range.start + elems];
        let y_slice = &self.ids[range.start + 1..range.end];
        let mut h = blake3::Hasher::new();
        h.update(b"agora-pipeline-v1/labels\0");
        h.update(&index.to_le_bytes());
        for (&xi, &yi) in x_slice.iter().zip(y_slice) {
            ensure!(
                xi >= 0 && u32::try_from(xi).is_ok_and(|v| v < vocab_size),
                "input token {xi} out of range 0..{vocab_size}"
            );
            let yu = u32::try_from(yi)
                .ok()
                .filter(|&v| v < vocab_size)
                .with_context(|| format!("target token {yi} out of range 0..{vocab_size}"))?;
            h.update(&yu.to_le_bytes());
        }
        Ok(*h.finalize().as_bytes())
    }

    /// Copies the window once and returns overlapping input and target views.
    pub fn to_device(&self, device: Device) -> Result<(Tensor, Tensor)> {
        let tokens = Tensor::f_from_slice(&self.ids)?.f_to_device(device)?;
        let slice = |i| {
            tokens
                .narrow(0, i, (self.ids.len() - 1) as i64)
                .view([self.batch as i64, self.context as i64])
        };
        Ok((slice(0), slice(1)))
    }
}
#[derive(PartialEq, Clone)]
struct Stamp(u64, SystemTime, #[cfg(unix)] u64);
fn stamp(m: fs::Metadata) -> Result<Stamp> {
    Ok(Stamp(
        m.len(),
        m.modified()?,
        #[cfg(unix)]
        std::os::unix::fs::MetadataExt::ino(&m),
    ))
}
#[derive(Clone)]
struct Shard {
    path: PathBuf,
    stamp: Stamp,
    text_column: usize,
    groups: Vec<(usize, usize)>,
    first_global_row: usize,
    physical_rows: usize,
}
/// Validated physical row offsets and whole-shard content identity.
#[derive(Clone)]
pub struct CorpusIndex {
    files: Vec<Shard>,
    shard_bounds: Arc<[ShardBounds]>,
    rows: usize,
    id: blake3::Hash,
}
fn text_projection(schema: &SchemaDescriptor) -> Result<usize> {
    let root = schema.root_schema();
    let mut fields = root.get_fields().iter().filter(|f| f.name() == "text");
    let field = fields.next().context("missing text column")?;
    let info = field.get_basic_info();
    ensure!(
        fields.next().is_none()
            && field.is_primitive()
            && field.get_physical_type() == Physical::BYTE_ARRAY
            && matches!(
                info.repetition(),
                Repetition::REQUIRED | Repetition::OPTIONAL
            )
            && (info.converted_type() == ConvertedType::UTF8
                || matches!(info.logical_type_ref(), Some(LogicalType::String))),
        "expected one top-level required or optional UTF8 text column"
    );
    schema
        .columns()
        .iter()
        .position(|c| c.path().parts() == ["text"])
        .context("invalid text projection")
}
fn inspect_shard(path: PathBuf) -> Result<(Shard, usize, blake3::Hash)> {
    let mut f = File::open(&path)?;
    let before = stamp(f.metadata()?)?;
    let mut digest = blake3::Hasher::new();
    ensure!(
        std::io::copy(&mut f, &mut digest)? == before.0,
        "shard length changed"
    );
    let reader = SerializedFileReader::new(f)?;
    let meta = reader.metadata();
    let text_column = text_projection(meta.file_metadata().schema_descr())
        .with_context(|| path.display().to_string())?;
    let mut rows = 0usize;
    let mut groups = Vec::new();
    for group in meta.row_groups() {
        let n = usize::try_from(group.num_rows())?;
        groups.push((rows, n));
        rows = rows.checked_add(n).context("row offset overflow")?;
    }
    ensure!(
        rows == usize::try_from(meta.file_metadata().num_rows())?,
        "inconsistent physical row counts"
    );
    ensure!(
        before == stamp(fs::metadata(&path)?)?,
        "shard changed during inspection"
    );
    let shard = Shard {
        path,
        stamp: before,
        text_column,
        groups,
        first_global_row: 0,
        physical_rows: rows,
    };
    Ok((shard, rows, digest.finalize()))
}
impl CorpusIndex {
    /// Returns the content-addressed 32-byte corpus digest.
    pub fn corpus_id(&self) -> CorpusId {
        *self.id.as_bytes()
    }

    /// Total physical rows across all shards (including nulls, empties, and holdouts).
    pub fn total_rows(&self) -> usize {
        self.rows
    }

    /// Total physical rows eligible for the training split (`global_row % 100 != 99`).
    pub fn training_physical_rows(&self) -> u64 {
        let total = self.rows as u64;
        let holdouts = total / 100;
        total - holdouts
    }

    /// Resolves a global physical row index into its shard-local [`DocumentId`].
    pub fn resolve_document(&self, global_row: u64) -> Result<DocumentId> {
        resolve_global_row(self.corpus_id(), &self.shard_bounds, global_row)
    }

    /// Validates that `document` belongs to this corpus, lies within shard bounds, and
    /// is in the training split (`global_row % 100 != 99`) without opening any shard file.
    pub fn contains_training_document(&self, document: DocumentId) -> bool {
        if document.corpus_id != self.corpus_id() {
            return false;
        }
        let Ok(shard_idx) = usize::try_from(document.shard_idx) else {
            return false;
        };
        let Some(bounds) = self.shard_bounds.get(shard_idx) else {
            return false;
        };
        if document.physical_row >= bounds.physical_rows {
            return false;
        }
        let Some(global) = bounds.first_global_row.checked_add(document.physical_row) else {
            return false;
        };
        global % 100 != 99
    }

    /// Validates schema and row counts before any model access.
    pub fn inspect(path: &Path) -> Result<Self> {
        let paths = discover_parquet_files(path)?;
        let workers = thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(4)
            .min(paths.len());
        // Each worker takes a path and its sorted output slot under the lock.
        // Only the caller runs when there is just one shard.
        let mut results = Vec::with_capacity(paths.len());
        results.resize_with(paths.len(), || None);
        let pending = Mutex::new(paths.into_iter().zip(&mut results));
        let inspect = || {
            for (path, slot) in std::iter::from_fn(|| pending.lock().unwrap().next()) {
                *slot = Some(inspect_shard(path));
            }
        };
        thread::scope(|scope| -> Result<()> {
            for _ in 1..workers {
                thread::Builder::new().spawn_scoped(scope, inspect)?;
            }
            inspect();
            Ok(())
        })?;

        let mut hash = blake3::Hasher::new();
        hash.update(b"agora-corpus-v2")
            .update(&(results.len() as u64).to_le_bytes());
        let mut rows = 0usize;
        let mut files = Vec::with_capacity(results.len());
        let mut bounds = Vec::with_capacity(results.len());
        for result in results {
            let (mut shard, count, digest) = result.context("missing shard inspection")??;
            let next = rows.checked_add(count).context("row offset overflow")?;
            shard.first_global_row = rows;
            shard.physical_rows = count;
            for (start, _) in &mut shard.groups {
                *start += rows;
            }
            bounds.push(ShardBounds {
                first_global_row: rows as u64,
                physical_rows: count as u64,
            });
            rows = next;
            hash.update(&shard.stamp.0.to_le_bytes())
                .update(&(count as u64).to_le_bytes())
                .update(digest.as_bytes());
            files.push(shard);
        }
        ensure!(
            rows >= 100,
            "need at least 100 documents for a validation split"
        );
        Ok(Self {
            files,
            shard_bounds: Arc::from(bounds.into_boxed_slice()),
            rows,
            id: hash.finalize(),
        })
    }
}
#[derive(Default)]
struct Readers(VecDeque<(usize, SerializedFileReader<File>)>);
impl Readers {
    fn visit_text_rows(
        &mut self,
        index: &CorpusIndex,
        file: usize,
        group: usize,
        mut visit: impl FnMut(usize, Option<&str>) -> Result<bool>,
    ) -> Result<bool> {
        let shard = &index.files[file];
        ensure!(
            shard.stamp == stamp(fs::metadata(&shard.path)?)?,
            "shard changed: {}",
            shard.path.display()
        );
        if let Some(i) = self.0.iter().position(|(id, _)| *id == file) {
            let entry = self.0.remove(i).unwrap();
            self.0.push_front(entry);
        } else {
            if self.0.len() == 8 {
                self.0.pop_back();
            }
            self.0
                .push_front((file, SerializedFileReader::new(File::open(&shard.path)?)?));
        }
        let rg = self.0[0].1.get_row_group(group)?;
        let (start, n) = shard.groups[group];
        // Borrow one value from the decoded page. The row iterator would buffer
        // a batch of values and copy each entire document into a String.
        let ColumnReader::ByteArrayColumnReader(mut column) =
            rg.get_column_reader(shard.text_column)?
        else {
            bail!("invalid projected field type");
        };
        let mut levels = Vec::with_capacity(1);
        let mut values = Vec::with_capacity(1);
        for i in 0..n {
            let global = start + i;
            let physical_row = global
                .checked_sub(shard.first_global_row)
                .context("physical row precedes shard")?;
            ensure!(
                physical_row < shard.physical_rows,
                "physical row {physical_row} outside shard {file}"
            );
            let keep = (|| -> Result<bool> {
                levels.clear();
                values.clear();
                let (rows, _, _) = column.read_records(1, Some(&mut levels), None, &mut values)?;
                ensure!(rows == 1, "short row group");
                let text = values
                    .first()
                    .map(|v| v.as_utf8())
                    .transpose()?
                    .filter(|s| !s.is_empty());
                visit(global, text)
            })()
            .with_context(|| {
                format!(
                    "{} group {group} physical row {physical_row} global {global}",
                    shard.path.display()
                )
            })?;
            if !keep {
                return Ok(false);
            }
        }
        ensure!(column.skip_records(1)? == 0, "extra physical rows");
        Ok(true)
    }
}

// Split before nearby whitespace so a leading space can stay with the next
// word. Only the final slice of a physical document receives EOS.
fn document_chunks(mut text: &str) -> impl Iterator<Item = (&str, bool)> {
    std::iter::from_fn(move || {
        if text.is_empty() {
            return None;
        }
        let mut end = text.floor_char_boundary(StreamLimits::DOC);
        if end < text.len() {
            let start = text.ceil_char_boundary(end - 1024);
            if let Some(i) = text[start..end].rfind(char::is_whitespace) {
                end = start + i;
            }
        }
        let (chunk, rest) = text.split_at(end);
        text = rest;
        Some((chunk, rest.is_empty()))
    })
}
enum EncoderBackend {
    Pinned(Arc<VerifiedTokenizer>),
    #[cfg(test)]
    Test(fn(&str) -> Result<u32>),
    #[cfg(test)]
    FailFirst {
        panic: bool,
    },
}

struct Encoder {
    backend: EncoderBackend,
    tokens: TokenSpec,
}

impl Encoder {
    fn pinned(tokenizer: Arc<VerifiedTokenizer>) -> Self {
        let tokens = tokenizer.tokens().clone();
        Self {
            backend: EncoderBackend::Pinned(tokenizer),
            tokens,
        }
    }

    fn encode(
        &self,
        text: &str,
        last: bool,
        scratch: &mut Vec<Token>,
        ids: &mut Vec<u32>,
    ) -> Result<()> {
        let before = ids.len();
        match &self.backend {
            EncoderBackend::Pinned(tok) => {
                scratch.clear();
                tok.tokenizer()
                    .encode_into(text, &EncodeOptions::no_specials(), scratch)
                    .map_err(anyhow::Error::from_boxed)?;
                ensure!(
                    scratch.len() <= text.len(),
                    "token expansion exceeds byte bound"
                );
                ids.extend(scratch.iter().copied().map(Token::id));
            }
            #[cfg(test)]
            EncoderBackend::Test(f) => ids.push(f(text)?),
            #[cfg(test)]
            EncoderBackend::FailFirst { .. } => ids.push(7),
        }
        ensure!(
            ids[before..].iter().all(|&id| id < self.tokens.vocab_size),
            "token outside vocabulary"
        );
        if last {
            ids.push(self.tokens.eos_id);
        }
        ensure!(ids.len() <= StreamLimits::IDS, "job exceeds token limit");
        Ok(())
    }
}

fn append_provenance_run(
    runs: &mut Vec<ProvenanceRun>,
    first_epoch: &mut Option<u64>,
    global_row: u64,
    epoch: u64,
    end: usize,
) -> Result<()> {
    let end_u32 = u32::try_from(end).context("provenance token offset overflow")?;
    let base = *first_epoch.get_or_insert(epoch);
    let delta = epoch
        .checked_sub(base)
        .context("non-monotonic epoch in batch provenance")?;
    let delta_u32 = u32::try_from(delta).context("provenance epoch delta overflow")?;
    if let Some(last) = runs.last_mut()
        && last.global_row == global_row
        && last.epoch_delta == delta_u32
    {
        ensure!(end_u32 > last.end, "non-increasing provenance run end");
        last.end = end_u32;
        return Ok(());
    }
    if let Some(last) = runs.last() {
        ensure!(end_u32 > last.end, "non-increasing provenance run end");
    } else {
        ensure!(end_u32 > 0, "empty provenance run");
    }
    runs.push(ProvenanceRun {
        global_row,
        end: end_u32,
        epoch_delta: delta_u32,
    });
    Ok(())
}

/// Streaming corpus with an immutable index and verified tokenizer.
pub struct Corpus {
    index: Arc<CorpusIndex>,
    encoder: Arc<Encoder>,
    /// CorpusIdV2 digest in sorted shard order.
    pub id: blake3::Hash,
}
impl Corpus {
    /// Inspects shards and pairs them with a model-verified tokenizer.
    pub fn open(path: &Path, tokenizer: Arc<VerifiedTokenizer>) -> Result<Self> {
        Ok(Self::with_index(CorpusIndex::inspect(path)?, tokenizer))
    }
    pub(crate) fn with_index(index: CorpusIndex, tokenizer: Arc<VerifiedTokenizer>) -> Self {
        Self::from_parts(index, Encoder::pinned(tokenizer))
    }
    fn from_parts(index: CorpusIndex, encoder: Encoder) -> Self {
        Self {
            id: index.id,
            index: Arc::new(index),
            encoder: Arc::new(encoder),
        }
    }
    /// Total physical rows, including unused ones.
    pub fn documents(&self) -> usize {
        self.index.rows
    }
    /// Returns the immutable corpus index for metadata-only coordinate checks.
    pub fn index(&self) -> &CorpusIndex {
        &self.index
    }
    /// Builds shifted validation windows from physical rows 99, 199, ... with wraparound
    /// and exact per-token [`BatchProvenance`] (`CorpusSplit::Validation`).
    pub fn validation_batches(
        &self,
        batch: usize,
        context: usize,
        count: usize,
    ) -> Result<Vec<HostBatch>> {
        let n = window(batch, context)?;
        let needed = n
            .checked_mul(count)
            .and_then(|x| x.checked_add(1))
            .context("validation size overflow")?;
        ensure!(
            count > 0 && needed <= 4 * 128 * 65536 + 1,
            "invalid validation size"
        );
        let mut ids = Vec::new();
        let mut token_rows: Vec<u64> = Vec::new();
        let mut scratch = Vec::with_capacity(StreamLimits::DOC);
        let mut tmp = Vec::with_capacity(StreamLimits::DOC + 1);
        let mut readers = Readers::default();
        'files: for (file, s) in self.index.files.iter().enumerate() {
            for (group, &(start, len)) in s.groups.iter().enumerate() {
                if len <= 99 - start % 100 {
                    continue;
                }
                if !readers.visit_text_rows(&self.index, file, group, |i, text| {
                    if i % 100 == 99
                        && let Some(text) = text
                    {
                        for (chunk, last) in document_chunks(text) {
                            tmp.clear();
                            self.encoder.encode(chunk, last, &mut scratch, &mut tmp)?;
                            let take = tmp.len().min(needed - ids.len());
                            ids.extend(tmp.iter().copied().take(take));
                            token_rows.extend(std::iter::repeat_n(i as u64, take));
                            if ids.len() == needed {
                                return Ok(false);
                            }
                        }
                    }
                    Ok(true)
                })? {
                    break 'files;
                }
            }
        }
        ensure!(ids.len() >= 2, "need at least two usable validation tokens");
        let seq_len = ids.len();
        let corpus_id = self.index.corpus_id();
        let shard_bounds = self.index.shard_bounds.clone();
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let mut batch_ids = Vec::with_capacity(n + 1);
            let mut runs = Vec::new();
            let mut first_epoch = None;
            for (pos, j) in (i * n..=i * n + n).enumerate() {
                let idx = j % seq_len;
                let wrap_epoch = (j / seq_len) as u64;
                batch_ids.push(i64::from(ids[idx]));
                append_provenance_run(
                    &mut runs,
                    &mut first_epoch,
                    token_rows[idx],
                    wrap_epoch,
                    pos + 1,
                )?;
            }
            out.push(HostBatch {
                ids: batch_ids,
                batch,
                context,
                provenance: BatchProvenance {
                    corpus_id,
                    split: CorpusSplit::Validation,
                    first_epoch: first_epoch.unwrap_or(0),
                    runs: runs.into_boxed_slice(),
                    shard_bounds: shard_bounds.clone(),
                },
            });
        }
        Ok(out)
    }

    /// Starts a reader and one to four supervised tokenizer threads with an empty filter.
    pub fn stream(
        &self,
        seed: u64,
        batch: usize,
        context: usize,
        workers: usize,
    ) -> Result<TokenStream> {
        let empty = Arc::new(DocumentFilter::empty(self.index.corpus_id()));
        self.stream_filtered(seed, batch, context, workers, empty)
    }

    /// Starts a reader and one to four supervised tokenizer threads with an initial
    /// [`DocumentFilter`] (which may be updated deterministically at any subsequent window boundary).
    pub fn stream_filtered(
        &self,
        seed: u64,
        batch: usize,
        context: usize,
        workers: usize,
        initial_filter: Arc<DocumentFilter>,
    ) -> Result<TokenStream> {
        window(batch, context)?;
        ensure!(
            (1..=4).contains(&workers),
            "expected 1..=4 tokenizer workers"
        );
        ensure!(
            initial_filter.corpus_id == self.index.corpus_id(),
            "document filter corpus_id disagrees with corpus"
        );
        let limit = (3 * workers).min(16 * 1024 * 1024 / StreamLimits::LEASE);
        let shared = Arc::new(Shared::new(initial_filter.clone()));
        let mut pool = PoolGuard::with_shared(shared);
        let index = self.index.clone();
        pool.spawn("parquet".into(), move |shared| {
            reader_loop(&index, seed, limit, shared)
        })?;
        for i in 0..workers {
            let encoder = self.encoder.clone();
            let idx = self.index.clone();
            pool.spawn(format!("tokenizer-{i}"), move |shared| {
                tokenizer_worker(&idx, &encoder, shared)
            })?;
        }
        Ok(TokenStream {
            pool,
            index: self.index.clone(),
            encoder: self.encoder.clone(),
            batch,
            context,
            seq: 0,
            current: None,
            overlap: None,
            active_filter: initial_filter,
            epoch_tokens_emitted: 0,
            observed_nonempty_docs: 0,
            epoch0_complete: false,
            consumer_scratch: Vec::with_capacity(StreamLimits::DOC),
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct EpochSummary {
    epoch: u64,
    visited_rows: u64,
    nonempty_docs: u64,
}

// A single condition variable covers job, result, credit and terminal waits.
// The first failure is latched under the same lock as all queue transitions.
struct State {
    stop: bool,
    error: Option<String>,
    leased: usize,
    jobs: VecDeque<Job>,
    ready: BTreeMap<u64, Encoded>,
    next: u64,
    speculative_filter: Arc<DocumentFilter>,
}
struct Shared {
    state: Mutex<State>,
    wake: Condvar,
}
impl Shared {
    fn new(filter: Arc<DocumentFilter>) -> Self {
        Self {
            state: Mutex::new(State {
                stop: false,
                error: None,
                leased: 0,
                jobs: VecDeque::new(),
                ready: BTreeMap::new(),
                next: 0,
                speculative_filter: filter,
            }),
            wake: Condvar::new(),
        }
    }
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }
    fn wait(&self, until: impl Fn(&State) -> bool) -> Result<MutexGuard<'_, State>> {
        let s = self
            .wake
            .wait_while(self.lock(), |s| !s.stop && !until(s))
            .unwrap_or_else(|p| p.into_inner());
        if let Some(err) = &s.error {
            bail!("{err}");
        }
        ensure!(!s.stop, "token stream closed");
        Ok(s)
    }
    fn stop(&self, error: Option<String>) {
        let mut s = self.lock();
        if !s.stop {
            s.stop = true;
            s.error = error;
        }
        self.wake.notify_all();
    }
}
struct Lease(std::sync::Weak<Shared>);
impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(pool) = self.0.upgrade() {
            pool.lock().leased -= 1;
            pool.wake.notify_all();
        }
    }
}
struct PendingDocument<'a> {
    global_row: u64,
    text: Cow<'a, str>,
}
struct JobChunk {
    global_row: u64,
    first_chunk_of_doc: bool,
    text: String,
    last: bool,
}
struct Job {
    seq: u64,
    epoch: u64,
    chunks: Vec<JobChunk>,
    end_of_epoch: Option<EpochSummary>,
    lease: Lease,
}
struct EncodedChunk {
    global_row: u64,
    first_chunk_of_doc: bool,
    ids: Vec<u32>,
    pos: usize,
    /// Preserved only when a worker speculatively skipped encoding under a filter that might
    /// later shrink (e.g. a voter is banned before this chunk reaches the consumer, ADR 011 §4.7).
    retained_text: Option<(String, bool)>,
}
struct Encoded {
    epoch: u64,
    chunks: VecDeque<EncodedChunk>,
    end_of_epoch: Option<EpochSummary>,
    _lease: Lease,
}
struct PoolGuard {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}
impl PoolGuard {
    fn with_shared(shared: Arc<Shared>) -> Self {
        Self {
            shared,
            handles: Vec::new(),
        }
    }
    fn spawn(
        &mut self,
        name: String,
        f: impl FnOnce(&Arc<Shared>) -> Result<()> + Send + 'static,
    ) -> Result<()> {
        let shared = self.shared.clone();
        self.handles
            .push(thread::Builder::new().name(name.clone()).spawn(move || {
                let err =
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&shared))) {
                        Ok(Err(err)) => format!("{err:#}"),
                        Ok(Ok(())) => "unexpected exit".into(),
                        Err(_) => "worker panicked".into(),
                    };
                shared.stop(Some(format!("{name}: {err}")));
            })?);
        Ok(())
    }
    fn shutdown(&mut self) {
        self.shared.stop(None);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        let mut s = self.shared.lock();
        let queues = (std::mem::take(&mut s.jobs), std::mem::take(&mut s.ready));
        drop(s);
        drop(queues);
    }
}
impl Drop for PoolGuard {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Clone, Copy)]
struct Overlap {
    id: i64,
    global_row: u64,
    epoch: u64,
}

/// Ordered stream. A failed reader or tokenizer permanently terminates the stream.
pub struct TokenStream {
    pool: PoolGuard,
    index: Arc<CorpusIndex>,
    encoder: Arc<Encoder>,
    batch: usize,
    context: usize,
    seq: u64,
    current: Option<Encoded>,
    overlap: Option<Overlap>,
    active_filter: Arc<DocumentFilter>,
    epoch_tokens_emitted: u64,
    observed_nonempty_docs: u64,
    epoch0_complete: bool,
    consumer_scratch: Vec<Token>,
}
impl TokenStream {
    /// Returns the monotonically non-decreasing lower bound `U` on distinct observed nonempty
    /// training documents (frozen after epoch 0 completes, ADR 011 §10.6).
    pub fn observed_nonempty_docs(&self) -> u64 {
        self.observed_nonempty_docs
    }

    /// Returns a CPU window using the stream's current active filter, preserving the last
    /// target token and its provenance as the next first input.
    pub fn next_host_batch(&mut self) -> Result<HostBatch> {
        let filter = self.active_filter.clone();
        self.next_host_batch_with_filter(filter)
    }

    /// Pins `filter` for the entire next logical training window, discarding any excluded
    /// overlap or buffered tokens and re-encoding any speculatively skipped chunks whose
    /// exclusion was revoked before consumption (ADR 011 §4.7).
    pub fn next_host_batch_with_filter(
        &mut self,
        filter: Arc<DocumentFilter>,
    ) -> Result<HostBatch> {
        let result = self.read(filter);
        if result.is_err() {
            self.current.take();
            self.overlap.take();
            self.pool.shutdown();
        }
        result
    }

    fn read(&mut self, filter: Arc<DocumentFilter>) -> Result<HostBatch> {
        ensure!(
            filter.corpus_id == self.index.corpus_id(),
            "document filter corpus_id disagrees with stream corpus"
        );
        self.active_filter = filter.clone();
        {
            let mut s = self.pool.shared.lock();
            s.speculative_filter = filter.clone();
        }
        let shared = &self.pool.shared;
        drop(shared.wait(|_| true)?);

        let n = self.batch * self.context + 1;
        let mut ids = Vec::with_capacity(n);
        let mut runs = Vec::new();
        let mut first_epoch = None;
        let mut last_token_occ: Option<(u64, u64)> = None;

        // Recheck overlap against the pinned filter; drop it if its document is now excluded!
        if let Some(ov) = self.overlap.take() {
            let doc = self.index.resolve_document(ov.global_row)?;
            if !filter.is_excluded(doc.coordinate()) {
                ids.push(ov.id);
                append_provenance_run(&mut runs, &mut first_epoch, ov.global_row, ov.epoch, 1)?;
                last_token_occ = Some((ov.global_row, ov.epoch));
            }
        }

        while ids.len() < n {
            if self.current.is_none() {
                let mut s = shared.wait(|s| s.ready.contains_key(&self.seq))?;
                self.current = s.ready.remove(&self.seq);
                self.seq += 1;
                s.next = self.seq;
            }
            let encoded = self.current.as_mut().unwrap();
            let job_epoch = encoded.epoch;

            let mut finish_job = false;
            while ids.len() < n {
                let Some(chunk) = encoded.chunks.front_mut() else {
                    finish_job = true;
                    break;
                };
                if chunk.first_chunk_of_doc && chunk.pos == 0 {
                    chunk.first_chunk_of_doc = false;
                    if !self.epoch0_complete && job_epoch == 0 {
                        self.observed_nonempty_docs = self.observed_nonempty_docs.saturating_add(1);
                    }
                }
                let doc = self.index.resolve_document(chunk.global_row)?;
                if filter.is_excluded(doc.coordinate()) {
                    // Excluded under pinned filter: discard all remaining tokens including EOS.
                    encoded.chunks.pop_front();
                    continue;
                }
                // Re-encode on demand if a tokenizer speculatively skipped this chunk under an
                // older filter that later shrank (e.g. voter banned before consumption).
                if let Some((text, last)) = chunk.retained_text.take() {
                    chunk.ids.clear();
                    chunk.pos = 0;
                    self.encoder
                        .encode(&text, last, &mut self.consumer_scratch, &mut chunk.ids)?;
                }
                let remaining = chunk.ids.len().saturating_sub(chunk.pos);
                if remaining == 0 {
                    encoded.chunks.pop_front();
                    continue;
                }
                let take = remaining.min(n - ids.len());
                let slice = &chunk.ids[chunk.pos..chunk.pos + take];
                ids.extend(slice.iter().copied().map(i64::from));
                chunk.pos += take;
                self.epoch_tokens_emitted = self.epoch_tokens_emitted.saturating_add(take as u64);
                append_provenance_run(
                    &mut runs,
                    &mut first_epoch,
                    chunk.global_row,
                    job_epoch,
                    ids.len(),
                )?;
                last_token_occ = Some((chunk.global_row, job_epoch));
                if chunk.pos >= chunk.ids.len() {
                    encoded.chunks.pop_front();
                }
            }

            if finish_job {
                let done = self.current.take().unwrap();
                if let Some(summary) = done.end_of_epoch {
                    if summary.epoch == 0 {
                        self.epoch0_complete = true;
                        self.observed_nonempty_docs = summary.nonempty_docs;
                    }
                    if self.epoch_tokens_emitted == 0 {
                        return Err(anyhow::Error::new(NoUsableTrainingDocuments {
                            corpus_id: self.index.corpus_id(),
                            filter_digest: filter.digest,
                            epoch: summary.epoch,
                            visited_rows: summary.visited_rows,
                            nonempty_docs: summary.nonempty_docs,
                        }));
                    }
                    self.epoch_tokens_emitted = 0;
                }
            }
        }

        if let (Some(&last_id), Some((global_row, epoch))) = (ids.last(), last_token_occ) {
            self.overlap = Some(Overlap {
                id: last_id,
                global_row,
                epoch,
            });
        }
        drop(shared.wait(|_| true)?);
        Ok(HostBatch {
            ids,
            batch: self.batch,
            context: self.context,
            provenance: BatchProvenance {
                corpus_id: self.index.corpus_id(),
                split: CorpusSplit::Training,
                first_epoch: first_epoch.unwrap_or(0),
                runs: runs.into_boxed_slice(),
                shard_bounds: self.index.shard_bounds.clone(),
            },
        })
    }

    /// Feeds at most two host batches ahead without blocking Tokio workers (legacy unguarded path).
    pub(crate) fn feed(mut self) -> Result<Feeder> {
        let shared = self.pool.shared.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(2);
        let handle = thread::Builder::new()
            .name("batch-feeder".into())
            .spawn(move || {
                loop {
                    let batch = self.next_host_batch();
                    let failed = batch.is_err();
                    if tx.blocking_send(batch).is_err() || failed {
                        break;
                    }
                }
            })?;
        Ok(Feeder {
            rx,
            shared,
            handle: Some(handle),
        })
    }

    /// Demand-driven feeder for guarded training: pins the caller's latest [`DocumentFilter`]
    /// per requested logical window without prefetching batches under an obsolete filter (ADR 011 §4.7).
    pub(crate) fn feed_guarded(mut self) -> Result<GuardedFeeder> {
        let shared = self.pool.shared.clone();
        let (req_tx, mut req_rx) = tokio::sync::mpsc::channel::<(
            Arc<DocumentFilter>,
            tokio::sync::oneshot::Sender<Result<(HostBatch, u64)>>,
        )>(1);
        let handle = thread::Builder::new()
            .name("guarded-batch-feeder".into())
            .spawn(move || {
                while let Some((filter, reply)) = req_rx.blocking_recv() {
                    let res = self
                        .next_host_batch_with_filter(filter)
                        .map(|b| (b, self.observed_nonempty_docs()));
                    let failed = res.is_err();
                    let _ = reply.send(res);
                    if failed {
                        break;
                    }
                }
            })?;
        Ok(GuardedFeeder {
            req_tx: Some(req_tx),
            pending: None,
            shared,
            handle: Some(handle),
        })
    }
}
pub(crate) struct Feeder {
    rx: tokio::sync::mpsc::Receiver<Result<HostBatch>>,
    shared: Arc<Shared>,
    handle: Option<JoinHandle<()>>,
}
impl Feeder {
    pub async fn next(&mut self) -> Result<HostBatch> {
        let batch = self.rx.recv().await.context("batch feeder terminated")??;
        drop(self.shared.wait(|_| true)?);
        Ok(batch)
    }
}
impl Drop for Feeder {
    fn drop(&mut self) {
        self.rx.close();
        self.shared.stop(None);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

type GuardedBatchReq = (
    Arc<DocumentFilter>,
    tokio::sync::oneshot::Sender<Result<(HostBatch, u64)>>,
);

type PendingGuardedBatch = (
    Arc<DocumentFilter>,
    tokio::sync::oneshot::Receiver<Result<(HostBatch, u64)>>,
);

/// Demand-driven, cancellation-safe guarded batch feeder accepting an immutable
/// [`DocumentFilter`] per logical window (ADR 011 §4.7, P1-01).
pub(crate) struct GuardedFeeder {
    req_tx: Option<tokio::sync::mpsc::Sender<GuardedBatchReq>>,
    /// Retained in-flight reply receiver + pinned filter so cancelling `next()` inside
    /// `tokio::select!` never discards an already-requested window or terminal error!
    pending: Option<PendingGuardedBatch>,
    shared: Arc<Shared>,
    handle: Option<JoinHandle<()>>,
}
impl GuardedFeeder {
    /// Requests the next logical training window under `filter`, returning
    /// `(batch, observed_nonempty_docs, admitted_filter)`.
    ///
    /// Cancellation-safe: if a previous `next()` future was dropped while waiting for the
    /// background feeder thread, the next call resumes awaiting that exact in-flight reply
    /// and returns its originally admitted `DocumentFilter` (P1-01, P1-02).
    pub async fn next(
        &mut self,
        filter: Arc<DocumentFilter>,
    ) -> Result<(HostBatch, u64, Arc<DocumentFilter>)> {
        if self.pending.is_none() {
            let (tx, rx) = tokio::sync::oneshot::channel();
            let req_tx = self
                .req_tx
                .as_ref()
                .context("guarded batch feeder already closed")?;
            req_tx
                .send((filter.clone(), tx))
                .await
                .map_err(|_| anyhow::anyhow!("guarded batch feeder terminated"))?;
            self.pending = Some((filter, rx));
        }
        let (_, rx) = self.pending.as_mut().unwrap();
        let pair_res = rx.await.context("guarded batch feeder dropped reply");
        let (admitted_filter, _) = self.pending.take().unwrap();
        let (batch, observed_nonempty) = pair_res??;
        drop(self.shared.wait(|_| true)?);
        Ok((batch, observed_nonempty, admitted_filter))
    }
}
impl Drop for GuardedFeeder {
    fn drop(&mut self) {
        drop(self.req_tx.take());
        self.shared.stop(None);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn tokenizer_worker(index: &CorpusIndex, encoder: &Encoder, shared: &Arc<Shared>) -> Result<()> {
    let mut scratch = Vec::with_capacity(StreamLimits::DOC);
    loop {
        let (job, spec_filter) = {
            let mut s = shared.wait(|s| !s.jobs.is_empty())?;
            let job = s.jobs.pop_front().unwrap();
            let filter = s.speculative_filter.clone();
            (job, filter)
        };
        let Job {
            seq,
            epoch,
            chunks,
            end_of_epoch,
            lease,
        } = job;
        #[cfg(test)]
        if let EncoderBackend::FailFirst { panic } = encoder.backend
            && seq == 0
        {
            // Hold the head until later jobs fill the reorder window.
            drop(shared.wait(|s| s.ready.len() == 11)?);
            assert!(!panic, "injected tokenizer panic");
            bail!("injected encode failure");
        }
        let mut encoded_chunks = VecDeque::with_capacity(chunks.len());
        for chunk in chunks {
            drop(shared.wait(|_| true)?);
            let doc = index.resolve_document(chunk.global_row)?;
            if spec_filter.is_excluded(doc.coordinate()) {
                // Speculatively skip CPU tokenization while retaining bounded text in case
                // a remote exclusion is revoked before this chunk reaches the consumer (ADR 011 §4.7).
                encoded_chunks.push_back(EncodedChunk {
                    global_row: chunk.global_row,
                    first_chunk_of_doc: chunk.first_chunk_of_doc,
                    ids: Vec::new(),
                    pos: 0,
                    retained_text: Some((chunk.text, chunk.last)),
                });
            } else {
                let mut ids = Vec::with_capacity(chunk.text.len() + usize::from(chunk.last));
                encoder
                    .encode(&chunk.text, chunk.last, &mut scratch, &mut ids)
                    .with_context(|| format!("job {seq}"))?;
                encoded_chunks.push_back(EncodedChunk {
                    global_row: chunk.global_row,
                    first_chunk_of_doc: chunk.first_chunk_of_doc,
                    ids,
                    pos: 0,
                    retained_text: None,
                });
            }
        }
        let encoded = Encoded {
            epoch,
            chunks: encoded_chunks,
            end_of_epoch,
            _lease: lease,
        };
        let mut s = shared.wait(|_| true)?;
        ensure!(
            seq >= s.next && !s.ready.contains_key(&seq),
            "duplicate or stale job {seq}"
        );
        s.ready.insert(seq, encoded);
        shared.wake.notify_all();
    }
}
fn shuffle<T>(items: &mut [T], parts: &[u64]) {
    let mut hash = blake3::Hasher::new();
    hash.update(b"agora-shuffle-v2");
    for x in parts {
        hash.update(&x.to_le_bytes());
    }
    let mut random = hash.finalize_xof();
    for i in (1..items.len()).rev() {
        let n = (i + 1) as u64;
        loop {
            let mut bytes = [0; 8];
            random.fill(&mut bytes);
            let x = u64::from_le_bytes(bytes);
            if x >= n.wrapping_neg() % n {
                items.swap(i, (x % n) as usize);
                break;
            }
        }
    }
}
fn reader_loop(index: &CorpusIndex, seed: u64, limit: usize, shared: &Arc<Shared>) -> Result<()> {
    let mut readers = Readers::default();
    let mut seq = 0u64;
    for epoch in 0..u64::MAX {
        let start = seq;
        let mut visited_rows = 0u64;
        let mut nonempty_docs = 0u64;
        let mut files: Vec<_> = (0..index.files.len()).collect();
        shuffle(&mut files, &[seed, epoch]);
        for f in files {
            let mut groups: Vec<_> = (0..index.files[f].groups.len()).collect();
            shuffle(&mut groups, &[seed, epoch, f as u64]);
            for g in groups {
                let mut number = 0;
                let mut flush = |docs: &mut [PendingDocument<'_>]| -> Result<()> {
                    shuffle(docs, &[seed, epoch, f as u64, g as u64, number]);
                    number += 1;
                    let mut pending = docs
                        .iter()
                        .flat_map(|doc| {
                            let row = doc.global_row;
                            document_chunks(&doc.text)
                                .enumerate()
                                .map(move |(ci, (s, last))| (row, ci == 0, s, last))
                        })
                        .peekable();
                    while pending.peek().is_some() {
                        shared.wait(|s| s.leased < limit)?.leased += 1;
                        let mut job = Job {
                            seq,
                            epoch,
                            chunks: Vec::with_capacity(StreamLimits::DOCS),
                            end_of_epoch: None,
                            lease: Lease(Arc::downgrade(shared)),
                        };
                        let mut bytes = 0;
                        while job.chunks.len() < StreamLimits::DOCS
                            && let Some((global_row, first_chunk_of_doc, chunk, last)) = pending
                                .next_if(|(_, _, s, _)| bytes + s.len() <= StreamLimits::BYTES)
                        {
                            bytes += chunk.len();
                            job.chunks.push(JobChunk {
                                global_row,
                                first_chunk_of_doc,
                                text: chunk.to_owned(),
                                last,
                            });
                        }
                        shared.wait(|_| true)?.jobs.push_back(job);
                        shared.wake.notify_all();
                        seq = seq.checked_add(1).context("sequence overflow")?;
                    }
                    Ok(())
                };
                let mut docs: Vec<PendingDocument<'_>> = Vec::with_capacity(256);
                let mut bytes = 0;
                readers.visit_text_rows(index, f, g, |i, text| {
                    drop(shared.wait(|_| true)?);
                    if i % 100 != 99 {
                        visited_rows = visited_rows.saturating_add(1);
                        if let Some(text) = text {
                            nonempty_docs = nonempty_docs.saturating_add(1);
                            if docs.len() == 256 || bytes + text.len() > StreamLimits::SHUFFLE_BYTES
                            {
                                flush(&mut docs)?;
                                docs.clear();
                                bytes = 0;
                            }
                            if text.len() > StreamLimits::SHUFFLE_BYTES {
                                // Stream a singleton window directly from the Parquet page.
                                flush(&mut [PendingDocument {
                                    global_row: i as u64,
                                    text: Cow::Borrowed(text),
                                }])?;
                            } else {
                                bytes += text.len();
                                docs.push(PendingDocument {
                                    global_row: i as u64,
                                    text: Cow::Owned(text.to_owned()),
                                });
                            }
                        }
                    }
                    Ok(true)
                })?;
                flush(&mut docs)?;
            }
        }
        // P1-03: Always emit an ordered end-of-epoch marker (even when seq == start because
        // every training row was null/empty) so the consumer returns typed `NoUsableTrainingDocuments`!
        let _ = start;
        shared.wait(|s| s.leased < limit)?.leased += 1;
        let marker = Job {
            seq,
            epoch,
            chunks: Vec::new(),
            end_of_epoch: Some(EpochSummary {
                epoch,
                visited_rows,
                nonempty_docs,
            }),
            lease: Lease(Arc::downgrade(shared)),
        };
        shared.wait(|_| true)?.jobs.push_back(marker);
        shared.wake.notify_all();
        seq = seq.checked_add(1).context("sequence overflow")?;
    }
    bail!("epoch overflow")
}
fn discover_parquet_files(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    ensure!(
        path.is_dir(),
        "dataset path {} does not exist (pass a .parquet file or directory of .parquet files)",
        path.display()
    );
    let mut files = Vec::new();
    for entry in fs::read_dir(path).with_context(|| format!("reading {}", path.display()))? {
        let entry = entry?;
        let p = entry.path();
        if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("parquet"))
        {
            files.push(p);
        }
    }
    files.sort();
    ensure!(
        !files.is_empty(),
        "no .parquet files found in {}",
        path.display()
    );
    Ok(files)
}

#[cfg(test)]
#[path = "../tests/support/mod.rs"]
mod fixtures;
#[cfg(test)]
mod tests {
    use super::*;
    use fixtures::parquet;
    use parquet::basic::Compression;
    const TEST_EOS: u32 = 100_257;
    fn test_tokens() -> TokenSpec {
        TokenSpec {
            eos_id: TEST_EOS,
            eos_token: "<|endoftext|>",
            vocab_size: 100_352,
            max_context: 8_192,
        }
    }
    fn documents(n: usize) -> Vec<Option<String>> {
        (0..n).map(|i| Some(i.to_string())).collect()
    }
    fn corpus(path: &Path) -> Result<Corpus> {
        Ok(Corpus::from_parts(
            CorpusIndex::inspect(path)?,
            Encoder {
                backend: EncoderBackend::Test(|s| Ok(70000 + s.parse::<u32>()?)),
                tokens: test_tokens(),
            },
        ))
    }
    #[test]
    fn project_real_parquet_both_splits() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for (i, compression) in [
            Compression::UNCOMPRESSED,
            Compression::SNAPPY,
            Compression::ZSTD(Default::default()),
            Compression::GZIP(Default::default()),
        ]
        .into_iter()
        .enumerate()
        {
            parquet(
                &dir.path().join(format!("{i}.parquet")),
                if i % 2 == 0 { "corpus" } else { "schema" },
                i % 2 == 0,
                &documents(100),
                33,
                compression,
            )?;
        }
        let c = corpus(dir.path())?;
        let batches = c.validation_batches(1, 3, 4)?;
        let (x, y) = batches[0].to_device(Device::Cpu)?;
        assert_eq!(Vec::<i64>::try_from(x.view([-1]))?, [70099, 100257, 70099]);
        assert_eq!(Vec::<i64>::try_from(y.view([-1]))?, [100257, 70099, 100257]);
        let mut stream = c.stream(2, 1, 4, 4)?;
        let first = stream.next_host_batch()?;
        assert_eq!(first.ids[1], i64::from(TEST_EOS));
        assert_eq!(first.ids[4], stream.next_host_batch()?.ids[0]);
        Ok(())
    }
    #[test]
    fn nulls_and_read_errors_preserve_physical_split() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let f = dir.path().join("data.parquet");
        let mut docs = documents(200);
        docs[98] = None;
        docs[99] = Some(String::new());
        docs[100] = None;
        parquet(&f, "corpus", true, &docs, 80, Compression::UNCOMPRESSED)?;
        assert_eq!(
            corpus(&f)?.validation_batches(1, 2, 1)?[0].ids,
            [70199, 100257, 70199]
        );
        docs[199] = None;
        parquet(&f, "corpus", true, &docs, 80, Compression::UNCOMPRESSED)?;
        assert!(corpus(&f)?.validation_batches(1, 2, 1).is_err());
        let mut docs = vec![None; 100];
        docs[99] = Some("9".into());
        parquet(&f, "schema", true, &docs, 100, Compression::UNCOMPRESSED)?;
        assert!(corpus(&f)?.stream(0, 1, 1, 1)?.next_host_batch().is_err());
        for field in [
            "REQUIRED INT32 text;",
            "REPEATED BYTE_ARRAY text (UTF8);",
            "REQUIRED BYTE_ARRAY text;",
            "REQUIRED BYTE_ARRAY x (UTF8);",
            "REQUIRED group text { REQUIRED INT32 x; }",
        ] {
            let root = parquet::schema::parser::parse_message_type(&format!(
                "message example {{ {field} }}"
            ))?;
            assert!(text_projection(&SchemaDescriptor::new(Arc::new(root))).is_err());
        }
        Ok(())
    }
    #[test]
    fn one_group_every_epoch() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let f = dir.path().join("x.parquet");
        parquet(
            &f,
            "corpus",
            false,
            &documents(1001),
            1001,
            Compression::SNAPPY,
        )?;
        let c = corpus(&f)?;
        let replay = |seed, workers| -> Result<Vec<Vec<i64>>> {
            let mut stream = c.stream(seed, 1, 991 * 2, workers)?;
            let mut epochs = vec![];
            for _ in 0..3 {
                let ids = stream.next_host_batch()?.ids;
                let epoch = ids[..1982].iter().step_by(2).copied().collect::<Vec<_>>();
                let mut sorted = epoch.clone();
                sorted.sort();
                assert_eq!(
                    sorted,
                    (0..1001)
                        .filter(|i| i % 100 != 99)
                        .map(|i| i + 70000)
                        .collect::<Vec<_>>()
                );
                epochs.push(epoch);
            }
            assert_ne!(epochs[0], epochs[1]);
            Ok(epochs)
        };
        let a = replay(1, 1)?;
        assert_eq!(a, replay(1, 4)?);
        assert_ne!(a, replay(2, 4)?);
        Ok(())
    }
    #[test]
    fn stream_limits_and_cache() -> Result<()> {
        assert!(window(usize::MAX, 2).is_err());
        let dir = tempfile::tempdir()?;
        let f = dir.path().join("x.parquet");
        let mut docs = vec![None; 100];
        docs[0] = Some("x".repeat(StreamLimits::SHUFFLE_BYTES + 1));
        docs[99] = Some("y".repeat(StreamLimits::DOC + 1));
        parquet(&f, "corpus", true, &docs, 5, Compression::UNCOMPRESSED)?;
        let c = Corpus::from_parts(
            CorpusIndex::inspect(&f)?,
            Encoder {
                backend: EncoderBackend::Test(|s| Ok(u32::try_from(s.len())?)),
                tokens: test_tokens(),
            },
        );
        assert_eq!(c.validation_batches(1, 2, 1)?[0].ids, [65536, 1, 100257]);
        let mut expected = vec![65536; StreamLimits::SHUFFLE_BYTES / StreamLimits::DOC];
        expected.extend([1, 100257]);
        let mut stream = c.stream(1, 1, expected.len() - 1, 1)?;
        assert_eq!(stream.next_host_batch()?.ids, expected);
        assert!(stream.seq > 1);
        assert!(c.stream(1, 1, 1, 5).is_err());
        let mut readers = Readers::default();
        for g in 0..19 {
            readers.visit_text_rows(&c.index, 0, g, |_, _| Ok(true))?;
        }
        assert_eq!(readers.0.len(), 1);
        Ok(())
    }
    #[test]
    fn long_utf8_documents_keep_order_and_one_eos_in_both_splits() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let f = dir.path().join("long.parquet");
        let x = StreamLimits::DOC - 1;
        let y = StreamLimits::DOC - 6;
        let z = StreamLimits::BYTES;
        let body = format!("{}🌱{} ab{}", "x".repeat(x), "y".repeat(y), "z".repeat(z));
        let mut docs = vec![None; 100];
        docs[98] = Some(format!("{body}a"));
        docs[99] = Some(format!("{body}b"));
        parquet(&f, "corpus", true, &docs, 100, Compression::SNAPPY)?;
        let tokenizer = tokenizers::from_json(
            r#"{"version":"2.0","added_tokens":[],"normalizer":null,"piece_normalizer":null,
                "pre_tokenizer":null,"post_processor":null,"decoder":null,"padding":null,
                "model":{"type":"BPE","byte_level":false,"merges":[["a","b"]],
                "vocab":{"x":0,"y":1,"z":2,"🌱":3," ":4,"a":5,"b":6,"ab":7,"<|endoftext|>":100257}}}"#,
        )
        .map_err(anyhow::Error::from_boxed)?;
        let verified = Arc::new(VerifiedTokenizer::new(tokenizer, test_tokens())?);
        let c = Corpus::from_parts(
            CorpusIndex::inspect(&f)?,
            Encoder {
                backend: EncoderBackend::Pinned(verified),
                tokens: test_tokens(),
            },
        );
        let mut expected = vec![0; x];
        expected.push(3);
        expected.extend(std::iter::repeat_n(1, y));
        expected.extend([4, 7]);
        expected.extend(std::iter::repeat_n(2, z));
        let suffix = expected.len();
        expected.extend([6, 100257]);
        let n = expected.len() - 1;
        assert!(c.validation_batches(1, n, 1)?[0].ids == expected);
        expected[suffix] = 5;
        for workers in [1, 4] {
            let mut stream = c.stream(123, 1, n, workers)?;
            let batch = stream.next_host_batch()?;
            assert!(batch.ids == expected, "{workers} workers");
            assert!(stream.seq > 1);
            // All tokens of this single long UTF-8 document resolve to ONE physical row (98)!
            let occs: Vec<_> = batch.occurrences().collect();
            assert_eq!(occs.len(), 1);
            assert_eq!(occs[0].document.shard_idx, 0);
            assert_eq!(occs[0].document.physical_row, 98);
            assert_eq!(occs[0].epoch, 0);
        }
        Ok(())
    }
    #[test]
    fn parallel_inspection_matches_serial_corpus_id_and_offsets() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let shards = [("1", 31), ("10", 17), ("2", 53), ("3", 11), ("4", 27)];
        for (name, n) in shards.into_iter().rev() {
            let path = dir.path().join(format!("{name}.parquet"));
            parquet(
                &path,
                "corpus",
                false,
                &documents(n),
                10,
                Compression::SNAPPY,
            )?;
        }
        let index = CorpusIndex::inspect(dir.path())?;
        let mut serial = blake3::Hasher::new();
        serial
            .update(b"agora-corpus-v2")
            .update(&(shards.len() as u64).to_le_bytes());
        let mut rows = 0;
        for ((name, n), shard) in shards.into_iter().zip(&index.files) {
            let path = dir.path().join(format!("{name}.parquet"));
            let bytes = fs::read(&path)?;
            serial
                .update(&(bytes.len() as u64).to_le_bytes())
                .update(&(n as u64).to_le_bytes())
                .update(blake3::hash(&bytes).as_bytes());
            assert_eq!(shard.path, path);
            let groups: Vec<_> = (0..n)
                .step_by(10)
                .map(|i| (rows + i, (n - i).min(10)))
                .collect();
            assert_eq!(shard.groups, groups);
            rows += n;
        }
        assert_eq!(index.rows, rows);
        assert_eq!(index.id, serial.finalize());
        Ok(())
    }
    #[test]
    fn interior_change_changes_id() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let f = dir.path().join("x.parquet");
        let docs = vec![Some("123456789".repeat(2000)); 100];
        parquet(&f, "schema", false, &docs, 100, Compression::UNCOMPRESSED)?;
        let id = CorpusIndex::inspect(&f)?.id;
        let mut data = fs::read(&f)?;
        let i = data.len() / 2;
        data[i] ^= 1;
        fs::write(&f, data)?;
        assert_ne!(id, CorpusIndex::inspect(&f)?.id);
        Ok(())
    }
    #[test]
    fn missing_sequence_is_terminal() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let f = dir.path().join("x.parquet");
        parquet(
            &f,
            "corpus",
            false,
            &documents(1001),
            1001,
            Compression::SNAPPY,
        )?;
        for panic in [false, true] {
            let c = Corpus::from_parts(
                CorpusIndex::inspect(&f)?,
                Encoder {
                    backend: EncoderBackend::FailFirst { panic },
                    tokens: test_tokens(),
                },
            );
            let mut s = c.stream(0, 1, 4, 4)?;
            let err = s.next_host_batch().err().unwrap().to_string();
            assert_eq!(s.next_host_batch().err().unwrap().to_string(), err);
            assert_eq!(s.pool.shared.lock().leased, 0);
            assert!(s.pool.handles.is_empty());
        }
        Ok(())
    }
    #[test]
    fn partial_startup_and_full_queues_join() -> Result<()> {
        let empty_filter = Arc::new(DocumentFilter::empty([0; 32]));
        let shared = Arc::new(Shared::new(empty_filter.clone()));
        let mut pool = PoolGuard::with_shared(shared);
        pool.spawn("injected".into(), |s| {
            drop(s.wait(|_| false)?);
            Ok(())
        })?;
        // The same guard owns partial startup when a later spawn fails.
        let weak = Arc::downgrade(&pool.shared);
        drop(pool);
        assert!(weak.upgrade().is_none());

        let dir = tempfile::tempdir()?;
        let f = dir.path().join("x.parquet");
        parquet(
            &f,
            "corpus",
            false,
            &documents(1001),
            1001,
            Compression::SNAPPY,
        )?;
        let c = corpus(&f)?;
        let filter = Arc::new(DocumentFilter::empty(c.index.corpus_id()));
        let mut pool = PoolGuard::with_shared(Arc::new(Shared::new(filter.clone())));
        pool.spawn("parquet".into(), |_| panic!("injected reader panic"))?;
        let mut failed = TokenStream {
            pool,
            index: c.index.clone(),
            encoder: c.encoder.clone(),
            batch: 1,
            context: 2,
            seq: 0,
            current: None,
            overlap: None,
            active_filter: filter,
            epoch_tokens_emitted: 0,
            observed_nonempty_docs: 0,
            epoch0_complete: false,
            consumer_scratch: Vec::new(),
        };
        for _ in 0..2 {
            let err = failed.next_host_batch().err().unwrap();
            assert!(err.to_string().contains("parquet: worker panicked"));
            assert!(failed.pool.handles.is_empty());
        }
        let stream = corpus(&f)?.stream(1, 1, 4, 1)?;
        let shared = stream.pool.shared.clone();
        drop(shared.wait(|s| s.ready.len() == 3)?);
        drop(stream);
        assert_eq!(shared.lock().leased, 0);
        Ok(())
    }

    #[test]
    fn toy_tokenizer_policy() -> Result<()> {
        use crate::models::{
            spec::ModelSpec,
            toy::{TOY_EOS, TOY_VOCAB, ToyCausalLm},
        };

        let dir = tempfile::tempdir()?;
        let model_dir = dir.path().join("toy-model");
        let (model, assets) = ToyCausalLm::create_fixture(&model_dir)?;
        let meta = model.metadata()?;
        assert_eq!(meta.tokens.eos_id, TOY_EOS);
        assert_eq!(meta.tokens.vocab_size, TOY_VOCAB);

        let f = dir.path().join("toy.parquet");
        let docs: Vec<Option<String>> = (0..100)
            .map(|i| Some(if i % 2 == 0 { "ab".into() } else { "cd".into() }))
            .collect();
        parquet(&f, "corpus", false, &docs, 100, Compression::UNCOMPRESSED)?;

        let corpus = Corpus::open(&f, assets.tokenizer())?;
        let val = corpus.validation_batches(1, 3, 1)?;
        assert_eq!(val[0].ids, vec![2, 4, i64::from(TOY_EOS), 2]);
        assert!(
            val[0]
                .ids
                .iter()
                .all(|&id| (0..i64::from(TOY_VOCAB)).contains(&id))
        );

        let mut stream = corpus.stream(7, 1, 5, 2)?;
        let batch = stream.next_host_batch()?;
        assert!(batch.ids.contains(&i64::from(TOY_EOS)));
        assert!(
            batch
                .ids
                .iter()
                .all(|&id| (0..i64::from(TOY_VOCAB)).contains(&id))
        );
        Ok(())
    }

    /// Scenario: Stream multi-shard Parquet data containing nulls, empty strings, and global
    /// holdout rows (`% 100 == 99`) across 1 and 4 tokenizer workers, checking physical coordinate
    /// resolution, packed windows, overlap preservation, microbatch ranges, validation wraparound,
    /// and 16-byte `ProvenanceRun` layout bounds.
    /// Guarantees: Every training and validation token resolves to its exact `(shard_idx,
    /// physical_row, epoch)` without renumbering, provenance is identical across 1..=4 workers,
    /// `size_of::<ProvenanceRun>() == 16`, and microbatch ranges include shifted targets.
    #[test]
    fn provenance_physical_rows_parallel_determinism_overlap_and_microbatches() -> Result<()> {
        assert_eq!(std::mem::size_of::<ProvenanceRun>(), 16);

        let dir = tempfile::tempdir()?;
        // Two shards: 60 rows in shard 0 (0..60), 70 rows in shard 1 (60..130; holdout is global 99 = shard 1 row 39).
        let mut s0 = documents(60);
        s0[5] = None;
        s0[6] = Some(String::new());
        let mut s1: Vec<Option<String>> = (60..130).map(|i| Some(i.to_string())).collect();
        s1[10] = None;
        parquet(
            &dir.path().join("0.parquet"),
            "corpus",
            true,
            &s0,
            25,
            Compression::UNCOMPRESSED,
        )?;
        parquet(
            &dir.path().join("1.parquet"),
            "corpus",
            true,
            &s1,
            25,
            Compression::SNAPPY,
        )?;

        let c = corpus(dir.path())?;
        let cid = c.index().corpus_id();
        // Global row 99 is shard 1, physical row 39 (validation holdout, not training!).
        let holdout = c.index().resolve_document(99)?;
        assert_eq!(holdout.shard_idx, 1);
        assert_eq!(holdout.physical_row, 39);
        assert!(!c.index().contains_training_document(holdout));
        let train_doc = c.index().resolve_document(61)?;
        assert_eq!(train_doc.shard_idx, 1);
        assert_eq!(train_doc.physical_row, 1);
        assert!(c.index().contains_training_document(train_doc));

        // Validation wraparound preserves CorpusSplit::Validation and increments wrap epoch.
        let val = c.validation_batches(1, 3, 2)?;
        assert_eq!(val[0].provenance().split(), CorpusSplit::Validation);
        let v_occs: Vec<_> = val[0].occurrences().collect();
        assert_eq!(v_occs[0].document, holdout);
        assert_eq!(v_occs[0].epoch, 0);
        assert!(v_occs.iter().any(|o| o.epoch == 1));

        // Parallel determinism across 1 and 4 workers + exact overlap & microbatch ranges.
        let collect = |workers| -> Result<Vec<(Vec<i64>, BatchProvenance)>> {
            let mut s = c.stream(42, 2, 4, workers)?;
            let mut out = Vec::new();
            for _ in 0..4 {
                let b = s.next_host_batch()?;
                out.push((b.ids.clone(), b.provenance().clone()));
            }
            Ok(out)
        };
        let w1 = collect(1)?;
        let w4 = collect(4)?;
        assert_eq!(w1, w4);

        // Verify token-level alignment: each doc `g` emits `[70000 + g, TEST_EOS]`!
        let mut s = c.stream(42, 2, 4, 2)?;
        let b0 = s.next_host_batch()?;
        let b1 = s.next_host_batch()?;
        assert_eq!(b0.provenance().corpus_id(), cid);
        assert_eq!(b0.provenance().split(), CorpusSplit::Training);
        assert!(b0.provenance().runs().len() <= b0.ids.len());
        assert_eq!(
            b0.provenance().runs().last().unwrap().end as usize,
            b0.ids.len()
        );
        // Overlap: last token of b0 and its provenance MUST equal first token of b1!
        assert_eq!(b0.ids.last(), b1.ids.first());
        let last_b0 = b0.occurrences().last().unwrap();
        let first_b1 = b1.occurrences().next().unwrap();
        assert_eq!(last_b0, first_b1);

        // Microbatch token range `[r, r + b*T + 1)` covers shifted target!
        let r0 = b0.microbatch_token_range(0, 2)?;
        assert_eq!(r0, 0..5);
        let r1 = b0.microbatch_token_range(1, 2)?;
        assert_eq!(r1, 4..9);
        assert!(b0.occurrences_in(r0)?.count() >= 1);
        assert!(b0.occurrences_in(r1)?.count() >= 1);
        Ok(())
    }

    /// Scenario: Apply immutable `DocumentFilter` snapshots across packed training windows to
    /// exclude selected documents, invalidate an overlapping document, revoke a speculative
    /// exclusion before consumption, skip empty filtered jobs, and exclude every usable document.
    /// Guarantees: Shuffle order of retained documents is preserved, excluded rows emit zero
    /// tokens (including EOS and overlap), revoked speculative exclusions re-encode cleanly,
    /// empty jobs never stall, and an empty filtered epoch fails closed with
    /// `NoUsableTrainingDocuments`.
    #[test]
    fn filter_preserves_order_invalidates_overlap_reenables_and_fails_empty_epoch() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let f = dir.path().join("filter.parquet");
        parquet(
            &f,
            "corpus",
            false,
            &documents(120),
            60,
            Compression::UNCOMPRESSED,
        )?;
        let c = corpus(&f)?;
        let cid = c.index().corpus_id();

        // 1. Capture baseline unfiltered sequence for epoch 0.
        let mut base_s = c.stream(9, 1, 20, 1)?;
        let b0 = base_s.next_host_batch()?;
        let b1 = base_s.next_host_batch()?;
        let ov_doc = b0.occurrences().last().unwrap().document;
        let first_b0_docs: Vec<DocumentId> = b0.provenance().distinct_documents();
        let excluded_coord = first_b0_docs[1].coordinate();

        // 2. Filtering `excluded_coord` from the start preserves relative order of all other docs!
        let filt1 = Arc::new(DocumentFilter::new(cid, 1, vec![excluded_coord]));
        let mut f_s = c.stream_filtered(9, 1, 20, 2, filt1)?;
        let fb0 = f_s.next_host_batch()?;
        let fb0_docs = fb0.provenance().distinct_documents();
        assert!(!fb0_docs.contains(&first_b0_docs[1]));
        assert_eq!(fb0_docs[0], first_b0_docs[0]);
        assert_eq!(fb0_docs[1], first_b0_docs[2]);

        // 3. Invalidating the overlapping document between b0 and b1 strips its overlap token!
        let mut s_ov = c.stream(9, 1, 20, 2)?;
        let sb0 = s_ov.next_host_batch()?;
        assert_eq!(sb0.ids, b0.ids);
        let filt_ov = Arc::new(DocumentFilter::new(cid, 1, vec![ov_doc.coordinate()]));
        let sb1 = s_ov.next_host_batch_with_filter(filt_ov)?;
        assert!(
            !sb1.provenance().distinct_documents().contains(&ov_doc),
            "newly quarantined overlap document must not leak into next batch"
        );
        // Meanwhile unfiltered b1 started with ov_doc.
        assert_eq!(b1.occurrences().next().unwrap().document, ov_doc);

        // 4. Shrinking a filter before consumption re-encodes speculatively skipped chunks cleanly!
        let all_train_coords: Vec<DocumentCoordinate> = (0..120u64)
            .filter(|r| r % 100 != 99)
            .map(|r| DocumentCoordinate {
                shard_idx: 0,
                physical_row: r,
            })
            .collect();
        let half_filter = Arc::new(DocumentFilter::new(cid, 1, all_train_coords[..60].to_vec()));
        let mut s_shrink = c.stream_filtered(9, 1, 10, 2, half_filter)?;
        // Wait briefly so tokenizer workers speculatively skip buffered jobs under `half_filter`.
        std::thread::sleep(std::time::Duration::from_millis(50));
        let empty = Arc::new(DocumentFilter::empty(cid));
        let recovered = s_shrink.next_host_batch_with_filter(empty)?;
        assert_eq!(
            recovered.ids,
            b0.ids[..11],
            "revoking filter before consumption must reproduce exact unfiltered stream"
        );

        // 5. Excluding EVERY usable training document fails closed on empty epoch without spinning!
        let exclude_all = Arc::new(DocumentFilter::new(cid, 2, all_train_coords));
        let mut s_empty = c.stream_filtered(9, 1, 4, 2, exclude_all)?;
        let err = s_empty
            .next_host_batch()
            .err()
            .expect("all-excluded epoch must fail closed");
        assert!(
            err.downcast_ref::<NoUsableTrainingDocuments>().is_some(),
            "expected NoUsableTrainingDocuments, got: {err:#}"
        );
        Ok(())
    }

    /// Scenario: Poll `GuardedFeeder::next` with a filter, drop the future before completion
    /// (simulating a `tokio::select!` cancellation), then call `GuardedFeeder::next` again
    /// with a newer filter revision.
    /// Guarantees: The in-flight batch is neither lost nor duplicated, and the returned
    /// `admitted_filter` matches the original filter pinned when the window was requested (P1-01/P1-02).
    #[test]
    fn guarded_feeder_is_cancellation_safe_and_preserves_admitted_filter() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let f = dir.path().join("cancel.parquet");
        parquet(
            &f,
            "corpus",
            false,
            &documents(120),
            60,
            Compression::UNCOMPRESSED,
        )?;
        let c = corpus(&f)?;
        let cid = c.index().corpus_id();
        let mut base = c.stream(17, 1, 16, 1)?;
        let expected_b0 = base.next_host_batch()?;
        let expected_b1 = base.next_host_batch()?;

        let f0 = Arc::new(DocumentFilter::new(cid, 1, Vec::new()));
        let f1 = Arc::new(DocumentFilter::new(cid, 2, Vec::new()));
        let mut gf = c
            .stream_filtered(17, 1, 16, 2, f0.clone())?
            .feed_guarded()?;

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        rt.block_on(async {
            // Force a single poll of `gf.next(f0)` that submits the request and then gets cancelled.
            {
                let mut fut = std::pin::pin!(gf.next(f0.clone()));
                let waker = std::task::Waker::noop();
                let mut cx = std::task::Context::from_waker(waker);
                let _ = fut.as_mut().poll(&mut cx);
            }
            if gf.pending.is_some() {
                // Resuming with a different filter `f1` must still return the originally
                // requested batch `expected_b0` tagged with `f0` (revision 1)!
                let (b0, _, admitted) = gf.next(f1.clone()).await?;
                assert_eq!(b0.ids, expected_b0.ids);
                assert_eq!(admitted.revision, f0.revision);
                let (b1, _, admitted1) = gf.next(f1.clone()).await?;
                assert_eq!(b1.ids, expected_b1.ids);
                assert_eq!(admitted1.revision, f1.revision);
            }
            Ok::<_, anyhow::Error>(())
        })?;
        Ok(())
    }

    /// Scenario: Open a corpus whose validation rows are populated (`row % 100 == 99`) while
    /// every training row is `NULL` or empty, then pull a batch through `GuardedFeeder`.
    /// Guarantees: The reader completes the epoch cleanly and fails closed with the typed
    /// `NoUsableTrainingDocuments` error rather than a generic I/O failure (P1-03).
    #[test]
    fn all_null_training_split_returns_typed_no_usable_documents() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let f = dir.path().join("all_null_train.parquet");
        let rows: Vec<Option<String>> = (0..120)
            .map(|i| {
                if i % 100 == 99 {
                    Some(format!("validation row {i} with plenty of text"))
                } else {
                    None
                }
            })
            .collect();
        parquet(&f, "corpus", true, &rows, 60, Compression::UNCOMPRESSED)?;
        let c = corpus(&f)?;
        let cid = c.index().corpus_id();
        let mut s = c.stream_filtered(3, 1, 4, 2, Arc::new(DocumentFilter::empty(cid)))?;
        let err = s
            .next_host_batch()
            .err()
            .expect("all-null training split must fail closed");
        assert!(
            err.downcast_ref::<NoUsableTrainingDocuments>().is_some(),
            "expected typed NoUsableTrainingDocuments, got: {err:#}"
        );
        Ok(())
    }
}
