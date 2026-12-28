//! Immutable Parquet shards, physical holdout rows and bounded CPU tokenization.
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
    fs::{self, File},
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex, MutexGuard},
    thread::{self, JoinHandle},
    time::SystemTime,
};
use tch::{Device, Tensor};
use tokenizers::{EncodeOptions, Token};

struct StreamLimits;
impl StreamLimits {
    const SHUFFLE_BYTES: usize = 2 * 1024 * 1024;
    const DOC: usize = 65536;
    const DOCS: usize = 64;
    const BYTES: usize = 256 * 1024;
    const IDS: usize = Self::BYTES + Self::DOCS;
    const LEASE: usize = Self::BYTES + 4 * Self::IDS + 4096;
}
fn window(batch: usize, context: usize) -> Result<usize> {
    ensure!(batch > 0 && context > 0, "invalid batch shape");
    let n = batch.checked_mul(context).context("batch overflow")?;
    ensure!(n <= 128 * 65536, "batch window exceeds training limit");
    Ok(n)
}

/// One contiguous host window including the shifted target at the end.
pub struct HostBatch {
    ids: Vec<i64>,
    batch: usize,
    context: usize,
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

    /// Extracts microbatch `index` out of `micros` (which must divide `self.batch`) as
    /// `(input_i64_tokens, shifted_target_u32_tokens)`, validating every ID is in `0..vocab_size`.
    pub fn microbatch(
        &self,
        index: u16,
        micros: u16,
        vocab_size: u32,
    ) -> Result<(Vec<i64>, Vec<u32>)> {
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
        let x_slice = &self.ids[start..start + elems];
        let y_slice = &self.ids[start + 1..start + 1 + elems];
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
        let x_slice = &self.ids[start..start + elems];
        let y_slice = &self.ids[start + 1..start + 1 + elems];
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
#[derive(PartialEq)]
struct Stamp(u64, SystemTime, #[cfg(unix)] u64);
fn stamp(m: fs::Metadata) -> Result<Stamp> {
    Ok(Stamp(
        m.len(),
        m.modified()?,
        #[cfg(unix)]
        std::os::unix::fs::MetadataExt::ino(&m),
    ))
}
struct Shard {
    path: PathBuf,
    stamp: Stamp,
    text_column: usize,
    groups: Vec<(usize, usize)>,
}
/// Validated physical row offsets and whole-shard content identity.
pub struct CorpusIndex {
    files: Vec<Shard>,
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
    };
    Ok((shard, rows, digest.finalize()))
}
impl CorpusIndex {
    /// Returns the content-addressed 32-byte corpus digest.
    pub fn corpus_id(&self) -> [u8; 32] {
        *self.id.as_bytes()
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
        for result in results {
            let (mut shard, count, digest) = result.context("missing shard inspection")??;
            let next = rows.checked_add(count).context("row offset overflow")?;
            for (start, _) in &mut shard.groups {
                *start += rows;
            }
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
                    "{} group {group} physical row {i} global {global}",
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
    /// Builds shifted validation windows from physical rows 99, 199, ... with wraparound.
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
                            ids.extend(tmp.iter().copied().take(needed - ids.len()));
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
        Ok((0..count)
            .map(|i| HostBatch {
                batch,
                context,
                ids: (i * n..=i * n + n)
                    .map(|j| i64::from(ids[j % ids.len()]))
                    .collect(),
            })
            .collect())
    }

    /// Starts a reader and one to four supervised tokenizer threads.
    pub fn stream(
        &self,
        seed: u64,
        batch: usize,
        context: usize,
        workers: usize,
    ) -> Result<TokenStream> {
        window(batch, context)?;
        ensure!(
            (1..=4).contains(&workers),
            "expected 1..=4 tokenizer workers"
        );
        let limit = (3 * workers).min(16 * 1024 * 1024 / StreamLimits::LEASE);
        let mut pool = PoolGuard::default();
        let index = self.index.clone();
        pool.spawn("parquet".into(), move |shared| {
            reader_loop(&index, seed, limit, shared)
        })?;
        for i in 0..workers {
            let encoder = self.encoder.clone();
            pool.spawn(format!("tokenizer-{i}"), move |shared| {
                tokenizer_worker(&encoder, shared)
            })?;
        }
        Ok(TokenStream {
            pool,
            batch,
            context,
            seq: 0,
            current: None,
            overlap: None,
        })
    }
}

// A single condition variable covers job, result, credit and terminal waits.
// The first failure is latched under the same lock as all queue transitions.
#[derive(Default)]
struct State {
    stop: bool,
    error: Option<String>,
    leased: usize,
    jobs: VecDeque<Job>,
    ready: BTreeMap<u64, Encoded>,
    next: u64,
}
#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    wake: Condvar,
}
impl Shared {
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
struct Job {
    seq: u64,
    chunks: Vec<(String, bool)>,
    lease: Lease,
}
struct Encoded {
    ids: std::vec::IntoIter<u32>,
    _lease: Lease,
}
#[derive(Default)]
struct PoolGuard {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}
impl PoolGuard {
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

/// Ordered stream. A failed reader or tokenizer permanently terminates the stream.
pub struct TokenStream {
    pool: PoolGuard,
    batch: usize,
    context: usize,
    seq: u64,
    current: Option<Encoded>,
    overlap: Option<i64>,
}
impl TokenStream {
    /// Returns a CPU window, preserving the last target as the next first input.
    pub fn next_host_batch(&mut self) -> Result<HostBatch> {
        let result = self.read();
        if result.is_err() {
            self.current.take();
            self.pool.shutdown();
        }
        result
    }
    fn read(&mut self) -> Result<HostBatch> {
        let shared = &self.pool.shared;
        drop(shared.wait(|_| true)?);
        let n = self.batch * self.context + 1;
        let mut ids = Vec::with_capacity(n);
        ids.extend(self.overlap.take());
        while ids.len() < n {
            if self.current.is_none() {
                let mut s = shared.wait(|s| s.ready.contains_key(&self.seq))?;
                self.current = s.ready.remove(&self.seq);
                self.seq += 1;
                s.next = self.seq;
            }
            let chunk = self.current.as_mut().unwrap();
            ids.extend(chunk.ids.by_ref().take(n - ids.len()).map(i64::from));
            if chunk.ids.len() == 0 {
                self.current.take();
            }
        }
        self.overlap = ids.last().copied();
        drop(shared.wait(|_| true)?);
        Ok(HostBatch {
            ids,
            batch: self.batch,
            context: self.context,
        })
    }

    /// Feeds at most two host batches ahead without blocking Tokio workers.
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

fn tokenizer_worker(encoder: &Encoder, shared: &Arc<Shared>) -> Result<()> {
    let mut scratch = Vec::with_capacity(StreamLimits::DOC);
    loop {
        let Job { seq, chunks, lease } = shared
            .wait(|s| !s.jobs.is_empty())?
            .jobs
            .pop_front()
            .unwrap();
        #[cfg(test)]
        if let EncoderBackend::FailFirst { panic } = encoder.backend
            && seq == 0
        {
            // Hold the head until later jobs fill the reorder window.
            drop(shared.wait(|s| s.ready.len() == 11)?);
            assert!(!panic, "injected tokenizer panic");
            bail!("injected encode failure");
        }
        let mut ids = Vec::with_capacity(
            chunks
                .iter()
                .map(|(s, last)| s.len() + usize::from(*last))
                .sum(),
        );
        for (chunk, last) in chunks {
            drop(shared.wait(|_| true)?);
            encoder
                .encode(&chunk, last, &mut scratch, &mut ids)
                .with_context(|| format!("job {seq}"))?;
        }
        let encoded = Encoded {
            ids: ids.into_iter(),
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
        let mut files: Vec<_> = (0..index.files.len()).collect();
        shuffle(&mut files, &[seed, epoch]);
        for f in files {
            let mut groups: Vec<_> = (0..index.files[f].groups.len()).collect();
            shuffle(&mut groups, &[seed, epoch, f as u64]);
            for g in groups {
                let mut number = 0;
                let mut flush = |docs: &mut [Cow<'_, str>]| -> Result<()> {
                    shuffle(docs, &[seed, epoch, f as u64, g as u64, number]);
                    number += 1;
                    let mut pending = docs.iter().flat_map(|s| document_chunks(s)).peekable();
                    while pending.peek().is_some() {
                        shared.wait(|s| s.leased < limit)?.leased += 1;
                        let mut job = Job {
                            seq,
                            chunks: Vec::with_capacity(StreamLimits::DOCS),
                            lease: Lease(Arc::downgrade(shared)),
                        };
                        let mut bytes = 0;
                        while job.chunks.len() < StreamLimits::DOCS
                            && let Some((chunk, last)) =
                                pending.next_if(|(s, _)| bytes + s.len() <= StreamLimits::BYTES)
                        {
                            bytes += chunk.len();
                            job.chunks.push((chunk.to_owned(), last));
                        }
                        shared.wait(|_| true)?.jobs.push_back(job);
                        shared.wake.notify_all();
                        seq = seq.checked_add(1).context("sequence overflow")?;
                    }
                    Ok(())
                };
                let mut docs = Vec::with_capacity(256);
                let mut bytes = 0;
                readers.visit_text_rows(index, f, g, |i, text| {
                    drop(shared.wait(|_| true)?);
                    if i % 100 != 99
                        && let Some(text) = text
                    {
                        if docs.len() == 256 || bytes + text.len() > StreamLimits::SHUFFLE_BYTES {
                            flush(&mut docs)?;
                            docs.clear();
                            bytes = 0;
                        }
                        if text.len() > StreamLimits::SHUFFLE_BYTES {
                            // Stream a singleton window directly from the Parquet page.
                            flush(&mut [Cow::Borrowed(text)])?;
                        } else {
                            bytes += text.len();
                            docs.push(Cow::Owned(text.to_owned()));
                        }
                    }
                    Ok(true)
                })?;
                flush(&mut docs)?;
            }
        }
        ensure!(seq > start, "no usable training documents");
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
        // The first cut falls inside a scalar. The second would split the BPE
        // pair "ab" without the nearby space. The suffix spans another job.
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
            assert!(
                stream.next_host_batch()?.ids == expected,
                "{workers} workers"
            );
            assert!(stream.seq > 1);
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
        let mut pool = PoolGuard::default();
        pool.spawn("injected".into(), |s| {
            drop(s.wait(|_| false)?);
            Ok(())
        })?;
        // The same guard owns partial startup when a later spawn fails.
        let weak = Arc::downgrade(&pool.shared);
        drop(pool);
        assert!(weak.upgrade().is_none());
        let mut pool = PoolGuard::default();
        pool.spawn("parquet".into(), |_| panic!("injected reader panic"))?;
        let mut failed = TokenStream {
            pool,
            batch: 1,
            context: 2,
            seq: 0,
            current: None,
            overlap: None,
        };
        for _ in 0..2 {
            let err = failed.next_host_batch().err().unwrap();
            assert!(err.to_string().contains("parquet: worker panicked"));
            assert!(failed.pool.handles.is_empty());
        }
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
        // Row 99 ("cd") -> [2, 4, TOY_EOS(3)] -> wrapped with 2 again for shifted target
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
}
