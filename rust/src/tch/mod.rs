//! Version 2 deterministic balanced SPARTA partitions on the master device.
//! Only the selected indices are materialized. A private generation binds
//! delayed corrections to the original immutable snapshot.
//!
//! ```
//! use agora_server::tch::{Sparta,SnapshotKey,WireCodec,WirePrecision};
//! use tch::{Device,nn};
//! let store=nn::VarStore::new(Device::Cpu);
//! let mut x=store.root().ones("weight",&[1]);
//! let mut sparta=Sparta::new(&store,1337)?;
//! let key=SnapshotKey{run:[0;32],stage:0,round:1,group:[1;16],
//!     layout:sparta.layout_fingerprint(),codec:WireCodec::Raw(WirePrecision::Fp32),
//!     partition_elems:1,chunk_elems:1};
//! let saved=sparta.snapshot(key)?;
//! let _=tch::no_grad(||x.fill_(5.));
//! sparta.apply_chunks(&saved,key,&[Some(vec![2.])])?;
//! assert_eq!(x.double_value(&[0]),6.);
//! # Ok::<(),anyhow::Error>(())
//! ```
pub mod boundary;
pub mod codec;
use crate::core::all_reduce::partition::DEFAULT_CHUNK_ELEMS;
use ::tch::{Device, Kind, Tensor, nn};
use anyhow::{Context, Result, ensure};
pub use boundary::{
    Boundary, BoundaryManifestV2, BoundaryReader, BoundaryWriter, ValidatedBoundary,
};
pub use codec::{WireCodec, WirePrecision};
use std::{ops::Range, sync::Arc};

/// Maximum per-tensor cycle length.
pub const PARTITIONS: usize = 20;
/// Default independent selector seed.
pub const DEFAULT_PARTITION_SEED: u64 = 1337;
/// Incompatible with the original full-label masks.
pub const PARTITION_VERSION: u32 = 2;

struct PartitionSpec {
    name: String,
    shape: Vec<i64>,
    n: usize,
    g: usize,
    blocks: usize,
    tail: usize,
    mask_seed: [u8; 32],
}
impl PartitionSpec {
    fn new(name: String, shape: Vec<i64>, seed: u64) -> Result<Self> {
        let mut h = blake3::Hasher::new();
        h.update(b"agora-sparta-mask-v2")
            .update(&PARTITION_VERSION.to_le_bytes())
            .update(&seed.to_le_bytes())
            .update(&u32::try_from(name.len())?.to_le_bytes())
            .update(name.as_bytes())
            .update(&u32::try_from(shape.len())?.to_le_bytes());
        let mut n = 1usize;
        for &d in &shape {
            ensure!(d > 0, "empty parameter");
            n = n
                .checked_mul(usize::try_from(d)?)
                .context("layout overflow")?;
            h.update(&(d as u64).to_le_bytes());
        }
        i64::try_from(n)?;
        let g = n.min(PARTITIONS);
        Ok(Self {
            name,
            shape,
            n,
            g,
            blocks: n / g,
            tail: n % g,
            mask_seed: *h.finalize().as_bytes(),
        })
    }
    fn len(&self, round: u64) -> usize {
        self.blocks + usize::from((round % self.g as u64) < self.tail as u64)
    }
}
struct Parameter {
    flat: Tensor,
    spec: PartitionSpec,
    phases: Option<Tensor>,
}
impl Parameter {
    fn indices(&mut self, round: u64) -> Result<Tensor> {
        let s = &self.spec;
        let d = self.flat.device();
        if self.phases.is_none() {
            let mut bytes = vec![0u8; s.blocks + usize::from(s.tail > 0)];
            blake3::Hasher::new_keyed(&s.mask_seed)
                .finalize_xof()
                .fill(&mut bytes);
            self.phases = Some(Tensor::f_from_slice(&bytes)?.f_to_device(d)?);
        }
        let r = (round % s.g as u64) as i64;
        let phases = self.phases.as_ref().unwrap().f_to_kind(Kind::Int64)? + r;
        let b = s.blocks as i64;
        let g = s.g as i64;
        let full = Tensor::f_arange(b, (Kind::Int64, d))? * g + phases.narrow(0, 0, b).remainder(g);
        Ok(if r < s.tail as i64 {
            Tensor::cat(
                &[
                    full,
                    phases.narrow(0, b, 1).remainder(s.tail as i64) + b * g,
                ],
                0,
            )
        } else {
            full
        })
    }
}
struct RoundIndices {
    round: u64,
    per_param: Vec<Tensor>,
    offsets: Vec<usize>,
}
/// Exact immutable plan identity, including the canonical tail length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotKey {
    /// Compatibility digest.
    pub run: [u8; 32],
    /// Stage identifier.
    pub stage: u16,
    /// Accepted selector round.
    pub round: u64,
    /// Ephemeral group.
    pub group: [u8; 16],
    /// Sorted partition descriptor hash.
    pub layout: [u8; 32],
    /// Agreed codec in both directions.
    pub codec: WireCodec,
    /// Selection length.
    pub partition_elems: usize,
    /// Maximum elements per chunk.
    pub chunk_elems: usize,
}
/// How validated AllReduce chunk means are committed to live FP32 parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApplyKind {
    /// Trainers add `Q(mean) - Q(saved)` to live weights, preserving post-snapshot steps.
    DelayedCorrection,
    /// Read-only Observers replace covered selected positions directly with `Q(mean)`.
    ReplaceSelected,
}

/// One contiguous immutable CPU copy, with no live tensor views.
pub struct Snapshot {
    key: SnapshotKey,
    values: Vec<f32>,
    generation: Arc<()>,
    receive_only: bool,
}
impl Snapshot {
    /// Agreed plan binding.
    pub fn key(&self) -> SnapshotKey {
        self.key
    }
    /// Selected values in canonical order.
    pub fn values(&self) -> &[f32] {
        &self.values
    }
    /// Returns `true` if captured for an Observer receive-only apply (cannot be uploaded).
    pub fn is_receive_only(&self) -> bool {
        self.receive_only
    }
}
/// Computes the canonical Partition v2 layout fingerprint from metadata alone
/// without allocating tensors or a `VarStore`.
///
/// Uses the exact same sorted `PartitionSpec` and `agora-layout-v2` hash as
/// [`Sparta::new`].
pub fn layout_fingerprint_for<'a>(
    parameters: impl IntoIterator<Item = (&'a str, &'a [i64])>,
    seed: u64,
) -> Result<[u8; 32]> {
    let mut items: Vec<(&str, &[i64])> = parameters.into_iter().collect();
    items.sort_by(|a, b| a.0.cmp(b.0));
    ensure!(!items.is_empty(), "empty layout");
    let mut hash = blake3::Hasher::new();
    hash.update(b"agora-layout-v2")
        .update(&PARTITION_VERSION.to_le_bytes())
        .update(&seed.to_le_bytes())
        .update(&(PARTITIONS as u32).to_le_bytes());
    let mut total = 0usize;
    let mut prev: Option<&str> = None;
    for (name, shape) in items {
        ensure!(
            prev.is_none_or(|p| p != name),
            "duplicate parameter {name} in layout"
        );
        prev = Some(name);
        let spec = PartitionSpec::new(name.to_owned(), shape.to_vec(), seed)?;
        total = total.checked_add(spec.n).context("layout size overflow")?;
        hash.update(&spec.mask_seed);
    }
    i64::try_from(total)?;
    Ok(*hash.finalize().as_bytes())
}

/// Device views and compact deterministic phases for one model owner.
pub struct Sparta {
    params: Vec<Parameter>,
    device: Device,
    layout: [u8; 32],
    seed: u64,
    total: usize,
    prepared: Option<RoundIndices>,
    active: Option<(Arc<()>, RoundIndices)>,
    poisoned: bool,
}
impl Sparta {
    /// Validates sorted contiguous FP32 masters without scanning their contents.
    pub fn new(store: &nn::VarStore, seed: u64) -> Result<Self> {
        let mut vars: Vec<_> = store.variables().into_iter().collect();
        vars.sort_by(|a, b| a.0.cmp(&b.0));
        ensure!(!vars.is_empty(), "empty store");
        let mut hash = blake3::Hasher::new();
        hash.update(b"agora-layout-v2")
            .update(&PARTITION_VERSION.to_le_bytes())
            .update(&seed.to_le_bytes())
            .update(&(PARTITIONS as u32).to_le_bytes());
        let mut params = Vec::new();
        let mut total = 0usize;
        for (name, t) in vars {
            ensure!(
                t.kind() == Kind::Float && t.is_contiguous() && t.device() == store.device(),
                "invalid master {name}"
            );
            let spec = PartitionSpec::new(name, t.size(), seed)?;
            total = total.checked_add(spec.n).context("layout size overflow")?;
            hash.update(&spec.mask_seed);
            params.push(Parameter {
                flat: t.f_view([-1])?,
                spec,
                phases: None,
            });
        }
        i64::try_from(total)?;
        Ok(Self {
            params,
            device: store.device(),
            layout: *hash.finalize().as_bytes(),
            seed,
            total,
            prepared: None,
            active: None,
            poisoned: false,
        })
    }
    /// Stable across devices, weights and process identities.
    pub fn layout_fingerprint(&self) -> [u8; 32] {
        self.layout
    }
    /// Counts selected elements using metadata only.
    pub fn partition_len(&self, round: u64) -> usize {
        self.params.iter().map(|p| p.spec.len(round)).sum()
    }
    /// Generates or reuses one selected slice without reading weights.
    pub fn prepare_indices(&mut self, round: u64) -> Result<()> {
        ensure!(!self.poisoned, "poisoned model");
        if self.prepared.as_ref().is_some_and(|i| i.round == round) {
            return Ok(());
        }
        let mut offsets = vec![0usize];
        let mut per_param = Vec::new();
        for p in &mut self.params {
            let idx = p.indices(round)?;
            offsets.push(
                offsets
                    .last()
                    .unwrap()
                    .checked_add(idx.numel())
                    .context("index overflow")?,
            );
            per_param.push(idx);
        }
        self.prepared = Some(RoundIndices {
            round,
            per_param,
            offsets,
        });
        Ok(())
    }
    /// Total number of scalar FP32 parameters owned by this stage `Sparta`.
    pub fn total_elems(&self) -> usize {
        self.total
    }

    /// Canonical sorted parameter `(name, shape)` pairs matching this stage's flat buffer.
    pub fn param_layout(&self) -> Vec<(String, Vec<i64>)> {
        self.params
            .iter()
            .map(|p| (p.spec.name.clone(), p.spec.shape.clone()))
            .collect()
    }

    /// Reads `dst.len()` contiguous canonical FP32 scalars starting at flat parameter offset `offset`.
    pub fn read_canonical_slice(&self, offset: usize, dst: &mut [f32]) -> Result<()> {
        ensure!(
            !self.poisoned
                && offset
                    .checked_add(dst.len())
                    .is_some_and(|e| e <= self.total),
            "canonical slice out of bounds or poisoned store"
        );
        let _ng = tch::no_grad_guard();
        let mut rem = dst.len();
        let mut out_at = 0usize;
        let mut cursor = 0usize;
        for p in &self.params {
            let end = cursor + p.spec.n;
            if offset + out_at < end {
                let local_start = (offset + out_at) - cursor;
                let take = rem.min(p.spec.n - local_start);
                let slice = p.flat.f_narrow(0, local_start as i64, take as i64)?;
                let host = if slice.device() == Device::Cpu {
                    slice
                } else {
                    slice.f_to_device(Device::Cpu)?
                };
                host.f_copy_data(&mut dst[out_at..out_at + take], take)?;
                out_at += take;
                rem -= take;
                if rem == 0 {
                    break;
                }
            }
            cursor = end;
        }
        ensure!(
            dst.iter().all(|v| v.is_finite()),
            "non-finite FP32 value encountered during canonical read"
        );
        Ok(())
    }

    /// Preserves first-preimage values for any active snapshot positions at or beyond
    /// `copied_cursor` before an in-place SPARTA apply mutates live CPU weights.
    ///
    /// Used by the CPU Full Observer's incremental freeze so concurrent SPARTA applies
    /// never mix versions inside an in-progress frozen snapshot.
    pub(crate) fn preserve_preimages_for_freeze(
        &self,
        snapshot: &Snapshot,
        dst: &mut [f32],
        copied_cursor: usize,
        preserved_bits: &mut [u64],
    ) -> Result<()> {
        ensure!(
            !self.poisoned
                && dst.len() == self.total
                && copied_cursor <= self.total
                && preserved_bits.len() >= self.total.div_ceil(64),
            "invalid freeze destination or bitmap"
        );
        let (generation, idx) = self.active.as_ref().context("no active snapshot")?;
        ensure!(
            Arc::ptr_eq(generation, &snapshot.generation),
            "foreign or stale snapshot for preimage preservation"
        );
        let _ng = tch::no_grad_guard();
        let mut param_base = 0usize;
        for (p_idx, p) in self.params.iter().enumerate() {
            let param_end = param_base + p.spec.n;
            if param_end > copied_cursor {
                let cpu_idx = if idx.per_param[p_idx].device() == Device::Cpu {
                    idx.per_param[p_idx].shallow_clone()
                } else {
                    idx.per_param[p_idx].f_to_device(Device::Cpu)?
                };
                let indices = Vec::<i64>::try_from(cpu_idx)?;
                let snap_start = idx.offsets[p_idx];
                for (k, &local) in indices.iter().enumerate() {
                    let global = param_base + usize::try_from(local)?;
                    if global >= copied_cursor {
                        let word = global / 64;
                        let bit = 1u64 << (global % 64);
                        if preserved_bits[word] & bit == 0 {
                            dst[global] = snapshot.values[snap_start + k];
                            preserved_bits[word] |= bit;
                        }
                    }
                }
            }
            param_base = param_end;
        }
        Ok(())
    }

    /// Captures the agreed partition, invalidating any earlier uncommitted snapshot.
    pub fn snapshot(&mut self, key: SnapshotKey) -> Result<Arc<Snapshot>> {
        self.snapshot_inner(key, false)
    }

    /// Returns `true` if a prior in-place apply failed mid-write and poisoned this store.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Captures a bound receive-only snapshot for an Observer without requiring
    /// unused local weights to fit in FP24 before replacement.
    pub fn snapshot_receive_only(&mut self, key: SnapshotKey) -> Result<Arc<Snapshot>> {
        self.snapshot_inner(key, true)
    }

    fn snapshot_inner(&mut self, key: SnapshotKey, receive_only: bool) -> Result<Arc<Snapshot>> {
        ensure!(
            key.layout == self.layout
                && key.round > 0
                && key.partition_elems == self.partition_len(key.round)
                && (1..=DEFAULT_CHUNK_ELEMS).contains(&key.chunk_elems),
            "snapshot plan mismatch"
        );
        let _ng = tch::no_grad_guard();
        self.prepare_indices(key.round)?;
        let idx = self.prepared.take().unwrap();
        let parts = self
            .params
            .iter()
            .zip(&idx.per_param)
            .map(|(p, i)| p.flat.f_index_select(0, i))
            .collect::<Result<Vec<_>, _>>()?;
        let values = Vec::<f32>::try_from(Tensor::f_cat(&parts, 0)?.f_to_device(Device::Cpu)?)?;
        // FP24 can overflow even for a finite FP32 master. Reject that for senders,
        // while allowing receive-only Observers any finite FP32 baseline.
        ensure!(
            values.iter().all(|x| x.is_finite()
                && (receive_only
                    || key.codec.precision() == WirePrecision::Fp32
                    || x.abs().to_bits() < 0x7f7f_ff80)),
            "invalid snapshot"
        );
        let generation = Arc::new(());
        self.active = Some((generation.clone(), idx));
        Ok(Arc::new(Snapshot {
            key,
            values,
            generation,
            receive_only,
        }))
    }
    /// Atomically applies present canonical chunks using delayed correction (`live += Q(mean) - Q(saved)`).
    pub fn apply_chunks(
        &mut self,
        snapshot: &Snapshot,
        key: SnapshotKey,
        means: &[Option<Vec<f32>>],
    ) -> Result<usize> {
        self.apply_chunks_with(snapshot, key, means, ApplyKind::DelayedCorrection)
    }
    /// Atomically applies present canonical chunks using the specified [`ApplyKind`].
    pub fn apply_chunks_with(
        &mut self,
        snapshot: &Snapshot,
        key: SnapshotKey,
        means: &[Option<Vec<f32>>],
        kind: ApplyKind,
    ) -> Result<usize> {
        ensure!(
            key == snapshot.key && means.len() == key.partition_elems.div_ceil(key.chunk_elems),
            "wrong chunk plan"
        );
        if kind == ApplyKind::DelayedCorrection {
            ensure!(
                !snapshot.receive_only,
                "cannot use receive-only snapshot for delayed correction"
            );
        }
        let chunks = means.iter().enumerate().map(|(i, m)| {
            let start = i * key.chunk_elems;
            (
                start..(start + key.chunk_elems).min(key.partition_elems),
                m.as_deref(),
            )
        });
        self.apply_chunk_slices(snapshot, chunks, kind)
    }
    fn apply_chunk_slices<'a>(
        &mut self,
        snapshot: &Snapshot,
        chunks: impl IntoIterator<Item = (Range<usize>, Option<&'a [f32]>)>,
        kind: ApplyKind,
    ) -> Result<usize> {
        let _ng = tch::no_grad_guard();
        let (generation, idx) = self.active.as_ref().context("no active snapshot")?;
        ensure!(
            !self.poisoned && Arc::ptr_eq(generation, &snapshot.generation),
            "foreign or stale snapshot"
        );
        let key = snapshot.key;
        let q = |x| key.codec.precision().quantize_f32(x);
        let mut payload = Vec::new();
        let mut spans: Vec<Range<usize>> = vec![];
        let mut cursor = 0;
        for (range, mean) in chunks {
            ensure!(
                range.start == cursor
                    && range.start < range.end
                    && range.end
                        == cursor
                            .checked_add(key.chunk_elems)
                            .context("range overflow")?
                            .min(key.partition_elems),
                "invalid chunk range"
            );
            cursor = range.end;
            if let Some(m) = mean {
                ensure!(range.len() == m.len(), "bad mean length");
                match kind {
                    ApplyKind::DelayedCorrection => {
                        for (&a, &b) in m.iter().zip(&snapshot.values[range.clone()]) {
                            let delta = q(a)? - q(b)?;
                            ensure!(delta.is_finite(), "delta overflow");
                            payload.push(delta);
                        }
                    }
                    ApplyKind::ReplaceSelected => {
                        for &a in m {
                            let qa = q(a)?;
                            ensure!(qa.is_finite(), "replacement overflow");
                            payload.push(qa);
                        }
                    }
                }
                if let Some(last) = spans.last_mut()
                    && last.end == range.start
                {
                    last.end = range.end;
                } else {
                    spans.push(range);
                }
            }
        }
        ensure!(cursor == key.partition_elems, "incomplete plan");
        if payload.is_empty() {
            self.active = None;
            return Ok(0);
        }
        let data = Tensor::f_from_slice(&payload)?.f_to_device(self.device)?;
        let mut at = 0;
        let mut writes = Vec::new();
        for span in spans {
            let mut p = idx.offsets.partition_point(|&n| n <= span.start) - 1;
            while idx.offsets[p] < span.end {
                let start = span.start.max(idx.offsets[p]);
                let len = (span.end.min(idx.offsets[p + 1]) - start) as i64;
                let indices = idx.per_param[p].narrow(0, (start - idx.offsets[p]) as i64, len);
                let before = self.params[p].flat.f_index_select(0, &indices)?;
                let after = match kind {
                    ApplyKind::DelayedCorrection => before.f_add(&data.narrow(0, at, len))?,
                    ApplyKind::ReplaceSelected => data.narrow(0, at, len),
                };
                writes.push((p, indices, before, after));
                at += len;
                p += 1;
            }
        }
        let checks = writes
            .iter()
            .map(|w| w.3.isfinite().all())
            .collect::<Vec<_>>();
        ensure!(
            Tensor::stack(&checks, 0).all().f_int64_value(&[])? == 1,
            "invalid candidate"
        );
        for (i, (p, indices, _, after)) in writes.iter().enumerate() {
            if let Err(err) = self.params[*p].flat.f_index_copy_(0, indices, after) {
                for (p, indices, before, _) in writes[..=i].iter().rev() {
                    if self.params[*p]
                        .flat
                        .f_index_copy_(0, indices, before)
                        .is_err()
                    {
                        self.poisoned = true;
                    }
                }
                if self.device != Device::Cpu && self.params[*p].flat.f_double_value(&[0]).is_err()
                {
                    self.poisoned = true;
                }
                self.active = None;
                return Err(err.into());
            }
        }
        // A scalar read fences asynchronous device writes while the preimages
        // are still alive. An unconfirmed commit must never be published.
        if self.device != Device::Cpu
            && let Err(err) = self.params[writes.last().unwrap().0]
                .flat
                .f_double_value(&[0])
        {
            self.poisoned = true;
            self.active = None;
            return Err(err.into());
        }
        self.active = None;
        Ok(payload.len())
    }
}

#[cfg(test)]
pub(crate) fn stage_round_mask_digest(
    params: &[(String, Vec<i64>)],
    seed: u64,
    round: u64,
) -> Result<[u8; 32]> {
    let mut specs = Vec::with_capacity(params.len());
    for (name, shape) in params {
        specs.push(PartitionSpec::new(name.clone(), shape.clone(), seed)?);
    }
    specs.sort_by(|a, b| a.name.cmp(&b.name));
    let mut h = blake3::Hasher::new();
    for s in &specs {
        let mut bytes = vec![0u8; s.blocks + usize::from(s.tail > 0)];
        blake3::Hasher::new_keyed(&s.mask_seed)
            .finalize_xof()
            .fill(&mut bytes);
        let r = round % s.g as u64;
        for (b, &p) in bytes[..s.blocks].iter().enumerate() {
            let idx = (b as u64) * (s.g as u64) + ((u64::from(p) + r) % s.g as u64);
            h.update(&idx.to_le_bytes());
        }
        if r < s.tail as u64 {
            let p = bytes[s.blocks];
            let idx = (s.blocks as u64) * (s.g as u64) + ((u64::from(p) + r) % s.tail as u64);
            h.update(&idx.to_le_bytes());
        }
    }
    Ok(*h.finalize().as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key(s: &Sparta) -> SnapshotKey {
        SnapshotKey {
            run: [3; 32],
            stage: 0,
            round: 1,
            group: [2; 16],
            layout: s.layout,
            codec: WireCodec::Raw(WirePrecision::Fp32),
            partition_elems: s.partition_len(1),
            chunk_elems: 4,
        }
    }
    #[test]
    fn v2_partition_golden_and_stage_subset() -> Result<()> {
        for n in [1i64, 8, 19, 20, 21, 1024] {
            let store = nn::VarStore::new(Device::Cpu);
            let _ = store.root().ones("x", &[n]);
            let mut full = Sparta::new(&store, 1337)?;
            let _ = store.root().zeros("neighbor", &[7]);
            let mut other = Sparta::new(&store, 1337)?;
            let spec = &full.params[0].spec;
            let (g, blocks, tail) = (spec.g, spec.blocks, spec.tail);
            assert_ne!(
                spec.mask_seed,
                PartitionSpec::new("x".into(), vec![n], 1338)?.mask_seed
            );
            let mut phases = vec![0u8; blocks + 1];
            blake3::Hasher::new_keyed(&spec.mask_seed)
                .finalize_xof()
                .fill(&mut phases);
            let mut seen = vec![];
            for r in 0..g {
                let mut reference = (0..blocks)
                    .map(|b| (b * g + (phases[b] as usize + r) % g) as i64)
                    .collect::<Vec<_>>();
                if r < tail {
                    reference.push((blocks * g + (phases[blocks] as usize + r) % tail) as i64);
                }
                let idx = Vec::<i64>::try_from(full.params[0].indices(r as u64)?)?;
                if r == 1 || g == 1 {
                    let golden: &[i64] = match n {
                        1 | 20 => &[0],
                        8 | 21 => &[5],
                        19 => &[11],
                        1024 => &[
                            12, 34, 44, 63, 86, 107, 128, 143, 179, 195, 214, 221, 252, 266, 288,
                            303, 330, 349, 372, 382, 402, 436, 444, 477, 485, 519, 523, 551, 577,
                            587, 605, 639, 658, 661, 694, 714, 737, 746, 773, 781, 803, 829, 841,
                            871, 882, 915, 926, 943, 979, 981, 1014, 1020,
                        ],
                        _ => unreachable!(),
                    };
                    assert_eq!(idx, golden);
                }
                assert_eq!(idx, reference);
                assert_eq!(
                    idx,
                    Vec::<i64>::try_from(other.params[1].indices(r as u64)?)?
                );
                seen.extend(idx);
            }
            seen.sort();
            assert_eq!(seen, (0..n).collect::<Vec<_>>());
        }
        Ok(())
    }
    #[test]
    fn apply_plan_is_atomic() -> Result<()> {
        let store = nn::VarStore::new(Device::Cpu);
        let mut x = store.root().ones("x", &[180]);
        let mut s = Sparta::new(&store, 1)?;
        let k = key(&s);
        let snapshot = s.snapshot(k)?;
        let mut foreign = Sparta::new(&store, 1)?;
        let other = foreign.snapshot(k)?;
        let means = [None, Some(vec![3.; 4]), None];
        assert!(s.apply_chunks(&other, k, &means).is_err());
        for ranges in [
            [0..5, Range { start: 5, end: 3 }, 3..9],
            [0..4, 3..8, 8..9],
            [0..4, 5..8, 8..9],
            [0..4, 4..8, 8..10],
        ] {
            assert!(
                s.apply_chunk_slices(
                    &snapshot,
                    ranges.into_iter().map(|range| (range, None)),
                    ApplyKind::DelayedCorrection,
                )
                .is_err()
            );
        }
        assert!(
            s.apply_chunks(&snapshot, k, &[None, None, Some(vec![1., 2.])])
                .is_err()
        );
        assert!(
            s.apply_chunks(
                &snapshot,
                k,
                &[Some(vec![0.; 4]), None, Some(vec![f32::NAN])]
            )
            .is_err()
        );
        assert_eq!(x.sum(Kind::Float).double_value(&[]), 180.);
        let _ = tch::no_grad(|| x.fill_(5.));
        assert_eq!(s.apply_chunks(&snapshot, k, &means)?, 4);
        assert!(s.apply_chunks(&snapshot, k, &means).is_err());
        let updated = s.snapshot(k)?;
        assert_eq!(updated.values(), [5., 5., 5., 5., 7., 7., 7., 7., 5.]);
        assert_eq!(s.apply_chunks(&updated, k, &[None, None, None])?, 0);
        let _ = tch::no_grad(|| x.fill_(f32::MAX as f64));
        let snapshot = s.snapshot(k)?;
        assert!(
            s.apply_chunks(
                &snapshot,
                k,
                &[Some(vec![0.; 4]), None, Some(vec![-f32::MAX])]
            )
            .is_err()
        );
        assert_eq!(x.min().double_value(&[]), f32::MAX as f64);
        Ok(())
    }
}
