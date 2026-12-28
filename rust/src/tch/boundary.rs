//! Frozen weight transfer. This is independent of differentiable activation boundaries.
//! A reader compares canonical manifest bytes before decoding any records. No
//! untrusted tensor count, name or rank is ever used for allocation.
use super::*;
use crate::models::{
    pipeline::{Pipeline, StageDescriptor},
    spec::{Digest, ModelSpec, StageId},
    stage::StageContext,
};
use serde::Serialize;
use std::{
    fs::File,
    io::{Read, Seek, Write},
    sync::Arc,
};
const MAX_MANIFEST: usize = 1 << 20;

/// Trusted metadata identifying an expected stage boundary stream without
/// needing a live `VarStore` or `Sparta` instance on the receiving side.
#[derive(Clone, Copy, Debug)]
pub struct BoundaryIdentity {
    /// Common run descriptor digest.
    pub run_id: Digest,
    /// Full initial checkpoint lineage SHA-256.
    pub model_digest: Digest,
    /// Stage's applied round watermark.
    pub stage_round: u64,
    /// Stage's frozen parameter version.
    pub param_version: u64,
    /// Common run SPARTA partition seed.
    pub partition_seed: u64,
}

/// Ordered collection of stage boundary manifests captured at one owner safe point.
#[derive(Serialize)]
pub struct FullBoundaryManifest {
    /// Common run descriptor digest.
    pub run_id: Digest,
    /// Canonical pipeline digest `P`.
    pub pipeline_digest: Digest,
    /// Complete model owner version at capture time.
    pub owner_version: u64,
    /// One [`BoundaryManifestV2`] per stage in ascending stage order.
    pub stages: Vec<BoundaryManifestV2>,
}

impl FullBoundaryManifest {
    /// Constructs canonical receiving expectations for every stage `0..S` of `pipeline`
    /// purely from metadata without allocating destination stores first.
    pub fn expected(
        pipeline: &Pipeline,
        identity: &BoundaryIdentity,
        owner_version: u64,
        codec: WireCodec,
        chunk_elems: usize,
    ) -> Result<Self> {
        let mut stages = Vec::with_capacity(usize::from(pipeline.stage_count()));
        for desc in pipeline.stages() {
            stages.push(BoundaryManifestV2::expected(
                desc,
                identity,
                codec,
                chunk_elems,
            )?);
        }
        Ok(Self {
            run_id: identity.run_id,
            pipeline_digest: pipeline.digest(),
            owner_version,
            stages,
        })
    }
}

/// Complete, validated multi-stage set of private staging spools ready for
/// all-or-nothing installation. Dropping removes every private spool.
pub struct ValidatedBoundarySet {
    pipeline_digest: Digest,
    owner_version: u64,
    stages: Vec<(StageId, ValidatedBoundary)>,
}

/// One privately installed replacement stage ready for atomic bundle swap.
pub struct InstalledStage<T, O> {
    /// Stage identifier (`0..S`).
    pub stage_id: StageId,
    /// Fresh FP32 `VarStore` populated from the validated boundary stream.
    pub store: nn::VarStore,
    /// Freshly constructed stage module bound to `store`.
    pub module: T,
    /// Fresh `Sparta` state matching `store` and the validated layout fingerprint.
    pub sparta: Sparta,
    /// Fresh optimizer (or `()` for Observers) bound to `store`.
    pub optimizer: O,
}

impl ValidatedBoundarySet {
    /// Owner version carried by the validated multi-stage boundary set.
    pub fn owner_version(&self) -> u64 {
        self.owner_version
    }

    /// Privately builds, populates, and validates every stage `0..S` (including fresh
    /// optimizers via `build_optimizer`) before returning the complete replacement set.
    ///
    /// If any stage fails during construction, weight copy, layout check, or optimizer
    /// initialization, all previously built private stages are dropped and the caller's
    /// live stages are never touched.
    pub fn try_install_all<M: ModelSpec, O>(
        self,
        model: &M,
        pipeline: &Pipeline,
        device: Device,
        mut build_optimizer: impl FnMut(StageId, &nn::VarStore) -> Result<O>,
    ) -> Result<Vec<InstalledStage<M::Stage, O>>> {
        ensure!(
            pipeline.digest() == self.pipeline_digest,
            "boundary set pipeline digest mismatch"
        );
        ensure!(
            self.stages.len() == usize::from(pipeline.stage_count()),
            "boundary set stage count {} != pipeline {}",
            self.stages.len(),
            pipeline.stage_count()
        );
        let meta = model.metadata()?;
        let mut installed = Vec::with_capacity(self.stages.len());
        for (expected_idx, (stage_id, vb)) in self.stages.into_iter().enumerate() {
            ensure!(
                usize::from(stage_id) == expected_idx,
                "out-of-order boundary stage {stage_id} at index {expected_idx}"
            );
            let descriptor = pipeline.stage(stage_id)?.clone();
            let ctx = Arc::new(StageContext {
                descriptor: descriptor.clone(),
                stage_count: pipeline.stage_count(),
                device,
                tokens: meta.tokens.clone(),
                pipeline_digest: pipeline.digest(),
            });
            let (store, module, sparta) =
                vb.try_install(device, |root| model.build_stage(root, ctx))?;
            descriptor.validate_store(&store, device)?;
            let optimizer = build_optimizer(stage_id, &store)?;
            installed.push(InstalledStage {
                stage_id,
                store,
                module,
                sparta,
                optimizer,
            });
        }
        Ok(installed)
    }
}

#[derive(Serialize)]
struct Descriptor {
    name: String,
    shape: Vec<i64>,
    offset: u64,
    len: u64,
}
/// Exact version, lineage, layout and coverage of an immutable weight stream.
#[derive(Serialize)]
pub struct BoundaryManifestV2 {
    magic: [u8; 8],
    version: u32,
    run_id: [u8; 32],
    stage_id: u16,
    model_digest: [u8; 32],
    layout_digest: [u8; 32],
    stage_round: u64,
    param_version: u64,
    partition_version: u32,
    partition_seed: u64,
    codec: WireCodec,
    total_elems: u64,
    chunk_elems: u32,
    frame_count: u32,
    tensors: Vec<Descriptor>,
}
/// A model borrowed exclusively at an owner safe point for the whole write.
pub struct Boundary<'a> {
    source: &'a mut Sparta,
    manifest: BoundaryManifestV2,
}
impl<'a> Boundary<'a> {
    /// Binds a frozen model to an exact compatibility and freshness requirement.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        source: &'a mut Sparta,
        run_id: [u8; 32],
        stage_id: u16,
        model_digest: [u8; 32],
        stage_round: u64,
        param_version: u64,
        codec: WireCodec,
        chunk_elems: usize,
    ) -> Result<Self> {
        ensure!(
            !source.poisoned && (1..=DEFAULT_CHUNK_ELEMS).contains(&chunk_elems),
            "invalid boundary source or chunk size"
        );
        let mut offset = 0;
        let tensors = source
            .params
            .iter()
            .map(|p| {
                let len = p.spec.n as u64;
                let desc = Descriptor {
                    name: p.spec.name.clone(),
                    shape: p.spec.shape.clone(),
                    offset,
                    len,
                };
                offset += len;
                desc
            })
            .collect();
        let manifest = BoundaryManifestV2 {
            magic: *b"AGORAB02",
            version: 2,
            run_id,
            stage_id,
            model_digest,
            stage_round,
            param_version,
            layout_digest: source.layout,
            partition_version: PARTITION_VERSION,
            partition_seed: source.seed,
            codec,
            total_elems: source.total as u64,
            chunk_elems: chunk_elems as u32,
            frame_count: u32::try_from(source.total.div_ceil(chunk_elems))?,
            tensors,
        };
        Ok(Self { source, manifest })
    }
    /// Canonical expectations for the receiving end.
    pub fn manifest(&self) -> &BoundaryManifestV2 {
        &self.manifest
    }
}
impl BoundaryManifestV2 {
    /// Constructs canonical receiving expectations purely from [`StageDescriptor`]
    /// metadata without allocating a destination store first.
    pub fn expected(
        descriptor: &StageDescriptor,
        identity: &BoundaryIdentity,
        codec: WireCodec,
        chunk_elems: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=DEFAULT_CHUNK_ELEMS).contains(&chunk_elems),
            "invalid boundary chunk size"
        );
        let layout_digest = descriptor.layout_fingerprint(identity.partition_seed)?;
        let mut offset = 0u64;
        let mut tensors = Vec::with_capacity(descriptor.parameters.len());
        for p in &descriptor.parameters {
            let len = u64::try_from(p.numel()?)?;
            tensors.push(Descriptor {
                name: p.name.clone(),
                shape: p.shape.clone(),
                offset,
                len,
            });
            offset = offset.checked_add(len).context("boundary size overflow")?;
        }
        Ok(Self {
            magic: *b"AGORAB02",
            version: 2,
            run_id: identity.run_id,
            stage_id: descriptor.id,
            model_digest: identity.model_digest,
            layout_digest,
            stage_round: identity.stage_round,
            param_version: identity.param_version,
            partition_version: PARTITION_VERSION,
            partition_seed: identity.partition_seed,
            codec,
            total_elems: offset,
            chunk_elems: chunk_elems as u32,
            frame_count: u32::try_from(offset.div_ceil(chunk_elems as u64))?,
            tensors,
        })
    }

    /// Number of ordered records required before the trailer.
    pub fn frame_count(&self) -> u32 {
        self.frame_count
    }
    fn bytes(&self) -> Result<Vec<u8>> {
        let bytes = postcard::to_allocvec(self)?;
        ensure!(bytes.len() <= MAX_MANIFEST, "oversize manifest");
        Ok(bytes)
    }
    fn record(&self, i: u32, size: u32) -> ([u8; 20], usize) {
        let start = u64::from(i) * u64::from(self.chunk_elems);
        let count = (self.total_elems - start).min(u64::from(self.chunk_elems)) as u32;
        let mut header = [0; 20];
        header[..4].copy_from_slice(&i.to_le_bytes());
        header[4..12].copy_from_slice(&start.to_le_bytes());
        header[12..16].copy_from_slice(&count.to_le_bytes());
        header[16..].copy_from_slice(&size.to_le_bytes());
        (header, count as usize)
    }
}
fn digest(head: &[u8], body: &[u8]) -> blake3::Hash {
    blake3::Hasher::new().update(head).update(body).finalize()
}
/// Streaming encoder with scratch proportional to the negotiated chunk length.
pub struct BoundaryWriter;
impl BoundaryWriter {
    /// Writes canonical sorted values, frame digests and a whole-stream trailer.
    pub fn write_to(boundary: &Boundary<'_>, mut out: impl Write) -> Result<()> {
        let _ng = tch::no_grad_guard();
        let m = &boundary.manifest;
        let bytes = m.bytes()?;
        out.write_all(&(bytes.len() as u32).to_le_bytes())?;
        out.write_all(&bytes)?;
        let mut hash = blake3::Hasher::new();
        hash.update(&bytes);
        let mut buf = vec![0f32; m.chunk_elems as usize];
        let mut frame = vec![];
        let (mut p, mut at) = (0, 0);
        for i in 0..m.frame_count {
            let (_, count) = m.record(i, 0);
            let mut n = 0;
            while n < count {
                let param = &boundary.source.params[p];
                let len = (count - n).min(param.spec.n - at);
                let slice = param.flat.f_narrow(0, at as i64, len as i64)?;
                let host = if slice.device() == Device::Cpu {
                    slice
                } else {
                    slice.f_to_device(Device::Cpu)?
                };
                host.f_copy_data(&mut buf[n..n + len], len)?;
                n += len;
                at += len;
                if at == param.spec.n {
                    p += 1;
                    at = 0;
                }
            }
            codec::encode_into(&buf[..count], m.codec, &mut frame)?;
            let (head, _) = m.record(i, u32::try_from(frame.len())?);
            let tag = digest(&head, &frame);
            for part in [&head[..], &frame, tag.as_bytes()] {
                out.write_all(part)?;
                hash.update(part);
            }
        }
        out.write_all(hash.finalize().as_bytes())?;
        out.flush()?;
        Ok(())
    }
}
/// Streaming validator using a private auto-deleted FP32 spool.
pub struct BoundaryReader;
impl BoundaryReader {
    /// Reads and validates every stage stream in `manifest` into private spools before
    /// returning a transactional [`ValidatedBoundarySet`].
    pub fn read_all<R: Read>(
        manifest: &FullBoundaryManifest,
        readers: impl IntoIterator<Item = R>,
    ) -> Result<ValidatedBoundarySet> {
        let mut iter = readers.into_iter();
        let mut stages = Vec::with_capacity(manifest.stages.len());
        for (idx, stage_manifest) in manifest.stages.iter().enumerate() {
            ensure!(
                usize::from(stage_manifest.stage_id) == idx,
                "full boundary manifest stage_id {} != index {idx}",
                stage_manifest.stage_id
            );
            let reader = iter
                .next()
                .with_context(|| format!("missing boundary stream for stage {idx}"))?;
            let validated = Self::read_from(stage_manifest, reader)?;
            stages.push((stage_manifest.stage_id, validated));
        }
        ensure!(
            iter.next().is_none(),
            "extra boundary streams beyond manifest stage count"
        );
        Ok(ValidatedBoundarySet {
            pipeline_digest: manifest.pipeline_digest,
            owner_version: manifest.owner_version,
            stages,
        })
    }

    /// Requires exact version and coverage, including the trailer and EOF.
    pub fn read_from(m: &BoundaryManifestV2, mut input: impl Read) -> Result<ValidatedBoundary> {
        let mut prefix = [0; 4];
        input.read_exact(&mut prefix)?;
        let expected = m.bytes()?;
        ensure!(
            u32::from_le_bytes(prefix) as usize == expected.len(),
            "manifest size mismatch"
        );
        let mut manifest = vec![0; expected.len()];
        input.read_exact(&mut manifest)?;
        ensure!(manifest == expected, "incompatible boundary");
        let mut hash = blake3::Hasher::new();
        hash.update(&manifest);
        let mut spool = tempfile::tempfile()?;
        let mut frame = Vec::new();
        let mut values = Vec::new();
        for i in 0..m.frame_count {
            let mut head = [0; 20];
            input.read_exact(&mut head)?;
            let size = u32::from_le_bytes(head[16..].try_into()?);
            let (expected, n) = m.record(i, size);
            ensure!(
                head == expected
                    && (9..=codec::encoded_bound(n, m.codec)?).contains(&(size as usize)),
                "invalid boundary record"
            );
            frame.resize(size as usize, 0);
            input.read_exact(&mut frame)?;
            let mut tag = [0; 32];
            input.read_exact(&mut tag)?;
            ensure!(&tag == digest(&head, &frame).as_bytes(), "bad frame digest");
            hash.update(&head).update(&frame).update(&tag);
            codec::decode_into(&frame, n, m.codec, &mut values)?;
            spool.write_all(bytemuck::cast_slice(&values))?;
        }
        let mut tag = [0; 32];
        input.read_exact(&mut tag)?;
        ensure!(
            &tag == hash.finalize().as_bytes() && input.read(&mut [0])? == 0,
            "bad trailer or trailing bytes"
        );
        spool.rewind()?;
        Ok(ValidatedBoundary {
            spool,
            seed: m.partition_seed,
            layout: m.layout_digest,
            chunk: m.chunk_elems as usize,
        })
    }
}
/// Complete, validated private staging file. Dropping it removes the spool.
pub struct ValidatedBoundary {
    spool: File,
    seed: u64,
    layout: [u8; 32],
    chunk: usize,
}
impl ValidatedBoundary {
    /// Builds a fresh store and views via a fallible constructor. Swap the returned
    /// bundle at a safe point and construct a fresh optimizer for training. No live
    /// destination is modified on error.
    pub fn try_install<T>(
        mut self,
        device: Device,
        build: impl FnOnce(&nn::Path<'_>) -> Result<T>,
    ) -> Result<(nn::VarStore, T, Sparta)> {
        let store = nn::VarStore::new(device);
        let model = build(&store.root())?;
        let sparta = Sparta::new(&store, self.seed)?;
        ensure!(sparta.layout == self.layout, "wrong replacement layout");
        let _ng = tch::no_grad_guard();
        let mut buf = vec![0u8; self.chunk * 4];
        for p in &sparta.params {
            for at in (0..p.spec.n).step_by(self.chunk) {
                let n = self.chunk.min(p.spec.n - at);
                self.spool.read_exact(&mut buf[..4 * n])?;
                let values = Tensor::f_from_data_size(&buf[..4 * n], &[n as i64], Kind::Float)?
                    .f_to_device(device)?;
                p.flat.f_narrow(0, at as i64, n as i64)?.f_copy_(&values)?;
            }
        }
        Ok((store, model, sparta))
    }

    /// Builds a fresh store and views. Swap the returned bundle at a safe point
    /// and construct a fresh optimizer for training. No live destination is modified.
    pub fn install<T>(
        self,
        device: Device,
        build: impl FnOnce(&nn::Path<'_>) -> T,
    ) -> Result<(nn::VarStore, T, Sparta)> {
        self.try_install(device, |p| Ok(build(p)))
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_round_trip_on_available_devices() -> Result<()> {
        let mut devices = vec![Device::Cpu];
        if tch::utils::has_mps() {
            devices.push(Device::Mps);
        }
        if tch::Cuda::is_available() {
            devices.push(Device::Cuda(0));
        }
        for device in devices {
            eprintln!("Boundary round trip on {device:?}");
            let store = nn::VarStore::new(device);
            let values = [1.5f32, -2., 3., 4., -5., 6., 7., 8., 9.25];
            let _ = store
                .root()
                .f_var_copy("a", &Tensor::f_from_slice(&values[..3])?)?;
            let _ = store
                .root()
                .f_var_copy("b", &Tensor::f_from_slice(&values[3..])?)?;
            let mut source = Sparta::new(&store, 7)?;
            let boundary = Boundary::new(
                &mut source,
                [1; 32],
                0,
                [2; 32],
                3,
                7,
                WireCodec::Raw(WirePrecision::Fp32),
                4,
            )?;
            let mut wire = Vec::new();
            BoundaryWriter::write_to(&boundary, &mut wire)?;
            let staged = BoundaryReader::read_from(boundary.manifest(), wire.as_slice())?;
            let (restored, (a, b), _) =
                staged.install(device, |p| (p.zeros("a", &[3]), p.zeros("b", &[6])))?;
            assert_eq!(restored.device(), device);
            assert_eq!(a.device(), device);
            assert_eq!(b.device(), device);
            let host = Tensor::f_cat(&[a, b], 0)?.f_to_device(Device::Cpu)?;
            assert_eq!(Vec::<f32>::try_from(host)?, values);
        }
        Ok(())
    }

    #[test]
    fn boundary_stream_is_transactional() -> Result<()> {
        let store = nn::VarStore::new(Device::Cpu);
        let _ = store.root().ones("a", &[3]);
        let _ = store.root().ones("b", &[6]);
        let mut s = Sparta::new(&store, 7)?;
        let b = Boundary::new(
            &mut s,
            [1; 32],
            0,
            [2; 32],
            3,
            7,
            WireCodec::ExpSplitZstd(WirePrecision::Fp24),
            4,
        )?;
        let mut bytes = vec![];
        BoundaryWriter::write_to(&b, &mut bytes)?;
        let m = b.manifest();
        let (_, x, _) =
            BoundaryReader::read_from(m, bytes.as_slice())?.install(Device::Cpu, |p| {
                let _ = p.zeros("a", &[3]);
                p.zeros("b", &[6])
            })?;
        assert_eq!(Vec::<f32>::try_from(x)?, vec![1.; 6]);
        for i in 0..bytes.len() {
            bytes[i] ^= 1;
            assert!(BoundaryReader::read_from(m, bytes.as_slice()).is_err());
            bytes[i] ^= 1;
        }
        bytes.push(1);
        assert!(BoundaryReader::read_from(m, bytes.as_slice()).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "published model and several GiB of scratch disk"]
    fn olmicro_526_frame_restore() -> Result<()> {
        use crate::models::{
            checkpoint::CheckpointSource,
            olmicro::Olmicro,
            pipeline::PipelineSpec,
            spec::{LoadScope, ModelSpec, Split},
            stage::StageContext,
        };
        tch::set_num_threads(3);
        let dir = std::path::Path::new("models/olmicro-275m-base");
        let assets = Olmicro.verify_assets(dir)?;
        let p1 = Olmicro.pipeline(&Split::Balanced { stages: 1 })?;
        let base = Olmicro.load(
            &assets,
            &p1,
            LoadScope::Full,
            CheckpointSource::Base,
            Device::Cpu,
        )?;
        let digest = base.source.artifact_sha256;
        let mut source = Sparta::new(&base.stages[0].store, 1337)?;
        let meta = assets.metadata().clone();
        for precision in [WirePrecision::Fp32, WirePrecision::Fp24] {
            let boundary = Boundary::new(
                &mut source,
                [1; 32],
                0,
                digest,
                1,
                2,
                WireCodec::ExpSplitZstd(precision),
                DEFAULT_CHUNK_ELEMS,
            )?;
            let expected = BoundaryManifestV2::expected(
                p1.stage(0)?,
                &BoundaryIdentity {
                    run_id: [1; 32],
                    model_digest: digest,
                    stage_round: 1,
                    param_version: 2,
                    partition_seed: 1337,
                },
                WireCodec::ExpSplitZstd(precision),
                DEFAULT_CHUNK_ELEMS,
            )?;
            assert_eq!(boundary.manifest().bytes()?, expected.bytes()?);
            assert_eq!(boundary.manifest().frame_count(), 526);
            assert_eq!(boundary.manifest().record(525, 0).1, 242560);
            let mut wire = tempfile::tempfile()?;
            BoundaryWriter::write_to(&boundary, &mut wire)?;
            wire.rewind()?;
            let staged = BoundaryReader::read_from(&expected, &mut wire)?;
            let ctx = Arc::new(StageContext {
                descriptor: p1.stage(0)?.clone(),
                stage_count: 1,
                device: Device::Cpu,
                tokens: meta.tokens.clone(),
                pipeline_digest: p1.digest(),
            });
            let (_, _, restored) =
                staged.try_install(Device::Cpu, |root| Olmicro.build_stage(root, ctx))?;
            assert_eq!(restored.params.len(), 192);
            for (a, b) in source.params.iter().zip(&restored.params) {
                for i in (0..a.spec.n).step_by(DEFAULT_CHUNK_ELEMS) {
                    let n = DEFAULT_CHUNK_ELEMS.min(a.spec.n - i);
                    let read =
                        |p: &Parameter| Vec::<f32>::try_from(p.flat.narrow(0, i as i64, n as i64));
                    for (x, y) in read(a)?.into_iter().zip(read(b)?) {
                        assert_eq!(precision.quantize_f32(x)?.to_bits(), y.to_bits());
                    }
                }
            }
        }
        Ok(())
    }
}
