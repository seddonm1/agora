//! Header-driven selective safetensors loading and crash-safe atomic FP32 publication.
//!
//! Loading a single pipeline stage (`LoadScope::Stage(k)`) from a full checkpoint
//! allocates FP32 master storage *only* for stage `k`'s parameters while streaming
//! the file once in bounded chunks to compute the canonical whole-file SHA-256 and
//! verify skipped tensor representations.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context, Result, bail, ensure};
use safetensors::Dtype;
use serde::de::{self, Deserializer, MapAccess, Visitor};
use sha2::{Digest as _, Sha256};
use tch::{Device, Kind, Tensor, nn};

use super::{
    pipeline::{ParamSpec, Pipeline, StageDescriptor},
    spec::{Digest, LoadScope, ModelSpec, StageId, VerifiedAssets},
    stage::StageContext,
};

const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;
const STREAM_CHUNK_ELEMS: usize = 524_288;

/// Which checkpoint artifact to load weights from.
#[derive(Debug, Clone, Copy)]
pub enum CheckpointSource<'a> {
    /// Pinned base `model.safetensors` inside [`VerifiedAssets::directory`].
    Base,
    /// Full-model checkpoint safetensors file at the given path.
    Full(&'a Path),
    /// Scoped single-stage checkpoint safetensors file at the given path.
    Stage {
        /// Path to the stage checkpoint file.
        path: &'a Path,
        /// Expected stage ID stored in the file's `__metadata__`.
        stage_id: StageId,
    },
}

/// Cryptographic identities observed while loading a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointIdentity {
    /// Exact SHA-256 of the consumed safetensors artifact.
    pub artifact_sha256: Digest,
    /// Whole-file SHA-256 when loaded from a full checkpoint (`None` for a standalone stage file).
    pub full_source_sha256: Option<Digest>,
}

/// One loaded pipeline stage owning its independent FP32 `VarStore` and runnable module.
pub struct LoadedStage<T> {
    /// Zero-based stage identifier.
    pub id: StageId,
    /// Independent FP32 master parameter store for this stage only.
    pub store: nn::VarStore,
    /// Runnable stage module referencing `store`'s tensors.
    pub module: T,
}

/// Complete result of loading `LoadScope::Full` or `LoadScope::Stage(k)`.
pub struct LoadedModel<T> {
    /// Loaded stage bundles in ascending stage ID order.
    pub stages: Vec<LoadedStage<T>>,
    /// Verified artifact / lineage digests.
    pub source: CheckpointIdentity,
}

/// Borrowed reference to one hosted stage's `VarStore` for atomic checkpoint saving.
pub struct StageStoreRef<'a> {
    /// Stage identifier.
    pub id: StageId,
    /// Stage's FP32 master store.
    pub store: &'a nn::VarStore,
}

#[derive(Debug, Clone)]
struct TensorEntry {
    name: String,
    dtype: Dtype,
    shape: Vec<i64>,
    numel: usize,
    start: u64,
    end: u64,
}

struct ParsedHeader {
    metadata: BTreeMap<String, String>,
    entries: Vec<TensorEntry>,
    data_start: u64,
    payload_len: u64,
}

#[derive(serde::Deserialize)]
struct RawTensorInfo {
    dtype: Dtype,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

struct StrictMetadata(BTreeMap<String, String>);

impl<'de> serde::Deserialize<'de> for StrictMetadata {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct MetaVisitor;
        impl<'de> Visitor<'de> for MetaVisitor {
            type Value = StrictMetadata;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a safetensors __metadata__ map with unique string keys")
            }

            fn visit_map<M: MapAccess<'de>>(
                self,
                mut access: M,
            ) -> std::result::Result<Self::Value, M::Error> {
                let mut map = BTreeMap::new();
                while let Some((key, val)) = access.next_entry::<String, String>()? {
                    if map.insert(key.clone(), val).is_some() {
                        return Err(de::Error::custom(format!(
                            "duplicate __metadata__ key: {key}"
                        )));
                    }
                }
                Ok(StrictMetadata(map))
            }
        }
        deserializer.deserialize_map(MetaVisitor)
    }
}

struct StrictHeader(BTreeMap<String, String>, Vec<(String, RawTensorInfo)>);

impl<'de> serde::Deserialize<'de> for StrictHeader {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct HeaderVisitor;
        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = StrictHeader;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a safetensors JSON header object with unique keys")
            }

            fn visit_map<M: MapAccess<'de>>(
                self,
                mut access: M,
            ) -> std::result::Result<Self::Value, M::Error> {
                let mut metadata = BTreeMap::new();
                let mut seen_meta = false;
                let mut seen = HashSet::new();
                let mut tensors = Vec::new();
                while let Some(key) = access.next_key::<String>()? {
                    if key == "__metadata__" {
                        if seen_meta {
                            return Err(de::Error::custom("duplicate __metadata__ key"));
                        }
                        seen_meta = true;
                        let val = access.next_value::<Option<StrictMetadata>>()?;
                        if let Some(StrictMetadata(map)) = val {
                            metadata = map;
                        }
                    } else {
                        if !seen.insert(key.clone()) {
                            return Err(de::Error::custom(format!(
                                "duplicate tensor name in header: {key}"
                            )));
                        }
                        let info = access.next_value::<RawTensorInfo>()?;
                        tensors.push((key, info));
                    }
                }
                Ok(StrictHeader(metadata, tensors))
            }
        }
        deserializer.deserialize_map(HeaderVisitor)
    }
}

fn dtype_elem_bytes(dtype: Dtype) -> Result<(usize, Kind)> {
    match dtype {
        Dtype::F32 => Ok((4, Kind::Float)),
        Dtype::BF16 => Ok((2, Kind::BFloat16)),
        other => bail!("unsupported checkpoint dtype {other:?}; expected F32 or BF16"),
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn parse_header(file: &mut File, hasher: &mut Sha256) -> Result<ParsedHeader> {
    let file_len = file.metadata()?.len();
    ensure!(file_len >= 8, "truncated safetensors header length");
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    hasher.update(len_buf);
    let header_len_u64 = u64::from_le_bytes(len_buf);
    ensure!(
        header_len_u64 > 0 && header_len_u64 <= MAX_HEADER_BYTES as u64,
        "invalid safetensors header size {header_len_u64}"
    );
    let header_len = header_len_u64 as usize;
    let data_start = 8u64
        .checked_add(header_len_u64)
        .context("safetensors header offset overflow")?;
    ensure!(data_start <= file_len, "truncated safetensors header");

    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)?;
    hasher.update(&header_bytes);

    let StrictHeader(metadata, raw_tensors) =
        serde_json::from_slice(&header_bytes).context("invalid safetensors JSON header")?;

    let payload_len = file_len - data_start;
    let mut entries = Vec::with_capacity(raw_tensors.len());
    for (name, info) in raw_tensors {
        let (elem_bytes, _) = dtype_elem_bytes(info.dtype)?;
        let mut numel = 1usize;
        let mut shape = Vec::with_capacity(info.shape.len());
        ensure!(!info.shape.is_empty(), "scalar tensor {name}");
        for d in info.shape {
            ensure!(d > 0, "zero dimension in tensor {name}");
            numel = numel
                .checked_mul(d)
                .with_context(|| format!("shape overflow in {name}"))?;
            shape.push(i64::try_from(d)?);
        }
        let expected_bytes = u64::try_from(numel)?
            .checked_mul(elem_bytes as u64)
            .with_context(|| format!("byte size overflow in {name}"))?;
        let start = u64::try_from(info.data_offsets[0])?;
        let end = u64::try_from(info.data_offsets[1])?;
        ensure!(
            start <= end && end - start == expected_bytes && end <= payload_len,
            "invalid data offsets [{start}, {end}] for {name} (expected {expected_bytes} bytes, payload {payload_len})"
        );
        entries.push(TensorEntry {
            name,
            dtype: info.dtype,
            shape,
            numel,
            start,
            end,
        });
    }

    entries.sort_by_key(|e| e.start);
    let mut cursor = 0u64;
    for entry in &entries {
        ensure!(
            entry.start == cursor,
            "gap or overlap before {} (expected offset {cursor}, got {})",
            entry.name,
            entry.start
        );
        cursor = entry.end;
    }
    ensure!(
        cursor == payload_len,
        "trailing payload bytes in safetensors: covered {cursor} of {payload_len}"
    );

    Ok(ParsedHeader {
        metadata,
        entries,
        data_start,
        payload_len,
    })
}

fn validate_raw_finite(dtype: Dtype, bytes: &[u8], name: &str) -> Result<()> {
    match dtype {
        Dtype::F32 => {
            ensure!(bytes.len().is_multiple_of(4), "unaligned FP32 chunk");
            for chunk in bytes.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(*chunk);
                ensure!(v.is_finite(), "non-finite FP32 weight in {name}");
            }
        }
        Dtype::BF16 => {
            ensure!(bytes.len().is_multiple_of(2), "unaligned BF16 chunk");
            for chunk in bytes.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(*chunk);
                // IEEE-754 BF16 exponent all-1s (0x7f80) => Inf or NaN.
                ensure!(
                    (bits & 0x7f80) != 0x7f80,
                    "non-finite BF16 weight in {name}"
                );
            }
        }
        other => bail!("unsupported dtype {other:?}"),
    }
    Ok(())
}

/// Validates `header` metadata and tensor schema against either the full `pipeline` or
/// `scope` when loading a standalone single-stage file.
fn validate_header_schema(
    header: &ParsedHeader,
    pipeline: &Pipeline,
    stage_check: Option<(StageId, &str, &str)>,
) -> Result<()> {
    if let Some((expected_id, model_digest_hex, pipeline_digest_hex)) = stage_check {
        ensure!(
            header.metadata.get("agora.scope").map(String::as_str) == Some("stage"),
            "checkpoint is missing agora.scope=stage metadata"
        );
        ensure!(
            header.metadata.get("agora.stage_id").map(String::as_str)
                == Some(expected_id.to_string().as_str()),
            "stage checkpoint agora.stage_id mismatch"
        );
        ensure!(
            header.metadata.get("agora.stage_count").map(String::as_str)
                == Some(pipeline.stage_count().to_string().as_str()),
            "stage checkpoint agora.stage_count mismatch"
        );
        ensure!(
            header
                .metadata
                .get("agora.model_digest")
                .map(String::as_str)
                == Some(model_digest_hex),
            "stage checkpoint agora.model_digest mismatch"
        );
        ensure!(
            header
                .metadata
                .get("agora.pipeline_digest")
                .map(String::as_str)
                == Some(pipeline_digest_hex),
            "stage checkpoint agora.pipeline_digest mismatch"
        );
    } else {
        match header.metadata.get("agora.scope").map(String::as_str) {
            None | Some("full") => {}
            Some(other) => bail!("unsupported checkpoint agora.scope={other:?} for full load"),
        }
    }

    let expected_file_params: HashMap<&str, &ParamSpec> =
        if let Some((stage_id, _, _)) = stage_check {
            pipeline
                .scoped_stages(LoadScope::Stage(stage_id))?
                .iter()
                .flat_map(|s| s.parameters.iter())
                .map(|p| (p.name.as_str(), p))
                .collect()
        } else {
            pipeline
                .stages()
                .iter()
                .flat_map(|s| s.parameters.iter())
                .map(|p| (p.name.as_str(), p))
                .collect()
        };

    ensure!(
        header.entries.len() == expected_file_params.len(),
        "checkpoint tensor count {} != expected {}",
        header.entries.len(),
        expected_file_params.len()
    );
    for entry in &header.entries {
        let expected = expected_file_params
            .get(entry.name.as_str())
            .with_context(|| format!("unexpected tensor {}", entry.name))?;
        ensure!(
            entry.shape == expected.shape,
            "tensor {} shape {:?} != expected {:?}",
            entry.name,
            entry.shape,
            expected.shape
        );
    }
    Ok(())
}

/// Streams the entire safetensors payload once in bounded chunks (at most `STREAM_CHUNK_ELEMS`
/// elements per chunk), hashing every byte, validating raw finiteness for every tensor,
/// copying selected tensors into `destinations` when provided, and verifying exact EOF.
fn stream_and_verify_payload(
    file: &mut File,
    header: &ParsedHeader,
    hasher: &mut Sha256,
    destinations: Option<&HashMap<String, Tensor>>,
    device: Device,
) -> Result<Digest> {
    let _ng = tch::no_grad_guard();
    // Fixed 2 MiB scratch buffer allocated once (STREAM_CHUNK_ELEMS * 4 bytes, ADR 009).
    let mut scratch = vec![0u8; STREAM_CHUNK_ELEMS * 4];
    for entry in &header.entries {
        let (elem_bytes, src_kind) = dtype_elem_bytes(entry.dtype)?;
        let dest_flat = match destinations.and_then(|map| map.get(&entry.name)) {
            Some(t) => Some(t.f_view([-1])?),
            None => None,
        };
        let mut elem_offset = 0usize;
        while elem_offset < entry.numel {
            let count = STREAM_CHUNK_ELEMS.min(entry.numel - elem_offset);
            let byte_len = count * elem_bytes;
            let buf = &mut scratch[..byte_len];
            file.read_exact(buf)?;
            hasher.update(&*buf);
            validate_raw_finite(entry.dtype, buf, &entry.name)?;
            if let Some(flat) = &dest_flat {
                let cpu = Tensor::f_from_data_size(buf, &[count as i64], src_kind)?;
                let fp32 = if src_kind == Kind::Float {
                    cpu
                } else {
                    cpu.f_to_kind(Kind::Float)?
                };
                let dev = if device == Device::Cpu {
                    fp32
                } else {
                    fp32.f_to_device(device)?
                };
                flat.f_narrow(0, elem_offset as i64, count as i64)?
                    .f_copy_(&dev)?;
            }
            elem_offset += count;
        }
    }

    let mut extra = [0u8; 1];
    ensure!(
        file.read(&mut extra)? == 0,
        "unexpected trailing bytes after safetensors payload"
    );
    let _ = (header.data_start, header.payload_len);
    Ok(hasher.finalize_reset().into())
}

/// Validates a full-model safetensors checkpoint against `pipeline` and returns its
/// canonical whole-file SHA-256 digest without allocating any stages, tensors,
/// optimizers, or `VarStore`s (ADR 009).
///
/// Seeks `file` to offset 0, parses and validates the safetensors header, checks that
/// `agora.scope` is absent or `"full"`, checks exact parameter names/shapes across all
/// `pipeline.stages()`, and streams every BF16/F32 chunk in bounded scratch memory to
/// verify finiteness and exact EOF.
pub fn verify_full(mut file: File, pipeline: &Pipeline) -> Result<Digest> {
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = Sha256::new();
    let header = parse_header(&mut file, &mut hasher)?;
    validate_header_schema(&header, pipeline, None)?;
    stream_and_verify_payload(&mut file, &header, &mut hasher, None, Device::Cpu)
}

/// Validates and loads `scope` (`Full` or `Stage(k)`) from `source` using bounded
/// staging memory and constructing `VarStore`s only for the requested stage(s).
pub fn load<M: ModelSpec>(
    spec: &M,
    assets: &VerifiedAssets,
    pipeline: &Pipeline,
    scope: LoadScope,
    source: CheckpointSource<'_>,
    device: Device,
) -> Result<LoadedModel<M::Stage>> {
    pipeline.validate_scope(scope)?;
    let meta = assets.metadata();
    let expected_meta = spec.metadata()?;
    ensure!(
        meta == &expected_meta,
        "verified assets metadata mismatch for family {}",
        expected_meta.family
    );

    let (path, is_base, is_stage_file) = match (scope, source) {
        (_, CheckpointSource::Base) => (assets.base_weights_path(), true, false),
        (_, CheckpointSource::Full(p)) => (p.to_path_buf(), false, false),
        (LoadScope::Full, CheckpointSource::Stage { .. }) => {
            bail!("cannot load LoadScope::Full from a single-stage checkpoint")
        }
        (LoadScope::Stage(req), CheckpointSource::Stage { path, stage_id }) => {
            ensure!(
                req == stage_id,
                "requested stage {req} does not match stage checkpoint source {stage_id}"
            );
            (path.to_path_buf(), false, true)
        }
    };

    let mut file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
    let mut hasher = Sha256::new();
    let header = parse_header(&mut file, &mut hasher)?;

    let model_digest_hex = hex_encode(&meta.digest());
    let pipeline_digest_hex = hex_encode(&pipeline.digest());
    let stage_check = if is_stage_file {
        let LoadScope::Stage(expected_id) = scope else {
            unreachable!();
        };
        Some((
            expected_id,
            model_digest_hex.as_str(),
            pipeline_digest_hex.as_str(),
        ))
    } else {
        None
    };
    validate_header_schema(&header, pipeline, stage_check)?;

    // Allocate ONLY the requested stage VarStores and stage modules.
    let selected_descriptors = pipeline.scoped_stages(scope)?;
    let mut loaded_stages = Vec::with_capacity(selected_descriptors.len());
    let mut destinations: HashMap<String, Tensor> = HashMap::new();
    for desc in selected_descriptors {
        let store = nn::VarStore::new(device);
        let ctx = Arc::new(StageContext {
            descriptor: desc.clone(),
            stage_count: pipeline.stage_count(),
            device,
            tokens: meta.tokens.clone(),
            pipeline_digest: pipeline.digest(),
        });
        let module = {
            let root = store.root();
            spec.build_stage(&root, ctx)?
        };
        desc.validate_store(&store, device)?;
        for (name, tensor) in store.variables() {
            ensure!(
                destinations.insert(name.clone(), tensor).is_none(),
                "duplicate destination tensor {name}"
            );
        }
        loaded_stages.push(LoadedStage {
            id: desc.id,
            store,
            module,
        });
    }

    let artifact_sha256 =
        stream_and_verify_payload(&mut file, &header, &mut hasher, Some(&destinations), device)?;
    if is_base || (!is_stage_file && path == assets.base_weights_path()) {
        ensure!(
            artifact_sha256 == meta.base_weights_sha256,
            "base checkpoint digest mismatch"
        );
    }

    Ok(LoadedModel {
        stages: loaded_stages,
        source: CheckpointIdentity {
            artifact_sha256,
            full_source_sha256: (!is_stage_file).then_some(artifact_sha256),
        },
    })
}

/// Atomically writes `scope` (`Full` or `Stage(k)`) as canonical FP32 safetensors,
/// flushing, `sync_all`ing, reopening to verify bit-exact FP32 equality, and publishing
/// via `persist_noclobber`.
pub fn save_atomic<M: ModelSpec>(
    spec: &M,
    pipeline: &Pipeline,
    scope: LoadScope,
    stores: &[StageStoreRef<'_>],
    dir: &Path,
    prefix: &str,
) -> Result<PathBuf> {
    let meta = spec.metadata()?;
    publish_scoped(&meta.digest(), pipeline, scope, stores, dir, prefix, |_| {
        Ok(())
    })
}

fn collect_scoped_tensors(
    pipeline: &Pipeline,
    scope: LoadScope,
    stores: &[StageStoreRef<'_>],
) -> Result<BTreeMap<String, Tensor>> {
    let expected_stages = pipeline.scoped_stages(scope)?;
    ensure!(
        stores.len() == expected_stages.len(),
        "save_atomic received {} stores for scope {scope:?}, expected {}",
        stores.len(),
        expected_stages.len()
    );
    let mut by_id: HashMap<StageId, &nn::VarStore> = HashMap::with_capacity(stores.len());
    for s in stores {
        ensure!(
            by_id.insert(s.id, s.store).is_none(),
            "duplicate stage {} in save_atomic",
            s.id
        );
    }
    let mut merged = BTreeMap::new();
    for desc in expected_stages {
        let store = by_id
            .get(&desc.id)
            .with_context(|| format!("missing stage {} for save_atomic", desc.id))?;
        desc.validate_store(store, store.device())?;
        for (name, tensor) in store.variables() {
            ensure!(
                tensor.kind() == Kind::Float && tensor.is_contiguous(),
                "invalid FP32 master {name}"
            );
            ensure!(
                merged.insert(name.clone(), tensor).is_none(),
                "duplicate parameter {name}"
            );
        }
    }
    ensure!(!merged.is_empty(), "empty checkpoint");
    Ok(merged)
}

fn write_canonical_safetensors(
    file: &mut File,
    tensors: &BTreeMap<String, Tensor>,
    metadata: &BTreeMap<String, String>,
) -> Result<()> {
    let mut header_map = serde_json::Map::new();
    if !metadata.is_empty() {
        let mut meta_obj = serde_json::Map::new();
        for (k, v) in metadata {
            meta_obj.insert(k.clone(), serde_json::Value::String(v.clone()));
        }
        header_map.insert(
            "__metadata__".to_string(),
            serde_json::Value::Object(meta_obj),
        );
    }

    let mut offset = 0u64;
    for (name, tensor) in tensors {
        let shape: Vec<usize> = tensor
            .size()
            .into_iter()
            .map(usize::try_from)
            .collect::<std::result::Result<_, _>>()?;
        let numel = tensor.numel();
        let byte_len = u64::try_from(numel)?
            .checked_mul(4)
            .context("safetensors byte length overflow")?;
        let end = offset
            .checked_add(byte_len)
            .context("safetensors offset overflow")?;
        let mut info = serde_json::Map::new();
        info.insert("dtype".into(), serde_json::Value::String("F32".into()));
        info.insert(
            "shape".into(),
            serde_json::Value::Array(shape.into_iter().map(|d| d.into()).collect()),
        );
        info.insert(
            "data_offsets".into(),
            serde_json::Value::Array(vec![offset.into(), end.into()]),
        );
        header_map.insert(name.clone(), serde_json::Value::Object(info));
        offset = end;
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
    // Pad header with ASCII spaces to 8-byte alignment (standard safetensors convention).
    let rem = header_bytes.len() % 8;
    if rem != 0 {
        header_bytes.resize(header_bytes.len() + (8 - rem), b' ');
    }
    let header_len = u64::try_from(header_bytes.len())?;
    file.write_all(&header_len.to_le_bytes())?;
    file.write_all(&header_bytes)?;

    let mut host_buf = vec![0f32; STREAM_CHUNK_ELEMS];
    for (name, tensor) in tensors {
        let flat = tensor.f_view([-1])?;
        let numel = tensor.numel();
        let mut at = 0usize;
        while at < numel {
            let count = STREAM_CHUNK_ELEMS.min(numel - at);
            let slice = flat.f_narrow(0, at as i64, count as i64)?;
            let cpu = if slice.device() == Device::Cpu {
                slice
            } else {
                slice.f_to_device(Device::Cpu)?
            };
            cpu.f_copy_data(&mut host_buf[..count], count)?;
            ensure!(
                host_buf[..count].iter().all(|v| v.is_finite()),
                "non-finite FP32 weight while writing {name}"
            );
            file.write_all(bytemuck::cast_slice(&host_buf[..count]))?;
            at += count;
        }
    }
    Ok(())
}

fn verify_written_file(
    path: &Path,
    expected: &BTreeMap<String, Tensor>,
    expected_meta: &BTreeMap<String, String>,
) -> Result<()> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let header = parse_header(&mut file, &mut hasher)?;
    ensure!(
        &header.metadata == expected_meta,
        "reopened checkpoint metadata mismatch"
    );
    ensure!(
        header.entries.len() == expected.len(),
        "reopened checkpoint tensor count mismatch"
    );
    let mut raw = Vec::new();
    let mut host_buf = vec![0f32; STREAM_CHUNK_ELEMS];
    file.seek(SeekFrom::Start(header.data_start))?;
    for entry in &header.entries {
        ensure!(
            entry.dtype == Dtype::F32,
            "reopened checkpoint tensor {} is not F32",
            entry.name
        );
        let tensor = expected
            .get(&entry.name)
            .with_context(|| format!("unexpected reopened tensor {}", entry.name))?;
        ensure!(
            tensor.size() == entry.shape,
            "reopened tensor {} shape mismatch",
            entry.name
        );
        let flat = tensor.f_view([-1])?;
        let mut at = 0usize;
        while at < entry.numel {
            let count = STREAM_CHUNK_ELEMS.min(entry.numel - at);
            raw.resize(count * 4, 0);
            file.read_exact(&mut raw)?;
            let slice = flat.f_narrow(0, at as i64, count as i64)?;
            let cpu = if slice.device() == Device::Cpu {
                slice
            } else {
                slice.f_to_device(Device::Cpu)?
            };
            cpu.f_copy_data(&mut host_buf[..count], count)?;
            ensure!(
                raw.as_slice() == bytemuck::cast_slice::<f32, u8>(&host_buf[..count]),
                "reopened FP32 bits differ for {}",
                entry.name
            );
            at += count;
        }
    }
    Ok(())
}

fn publish_tensors_atomic(
    merged: &BTreeMap<String, Tensor>,
    metadata: &BTreeMap<String, String>,
    dir: &Path,
    prefix: &str,
    mut check: impl FnMut(&str) -> Result<()>,
) -> Result<PathBuf> {
    ensure!(
        !prefix.is_empty()
            && prefix
                .bytes()
                .all(|x| x.is_ascii_alphanumeric() || x == b'-'),
        "invalid checkpoint prefix"
    );
    ensure!(!merged.is_empty(), "empty checkpoint");
    fs::create_dir_all(dir)?;
    let mut temp = tempfile::Builder::new()
        .suffix(".safetensors")
        .tempfile_in(dir)?;
    let path = dir.join(format!(
        "{prefix}-{}.safetensors",
        temp.path()
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .trim_start_matches('.')
    ));
    check("write")?;
    write_canonical_safetensors(temp.as_file_mut(), merged, metadata)?;
    check("flush")?;
    temp.flush()?;
    check("sync")?;
    temp.as_file().sync_all()?;
    check("reopen")?;
    verify_written_file(temp.path(), merged, metadata)?;
    check("publish")?;
    temp.persist_noclobber(&path)?;
    #[cfg(unix)]
    File::open(dir)
        .and_then(|f| f.sync_all())
        .with_context(|| format!("published {}, directory durability unknown", path.display()))?;
    Ok(path)
}

fn publish_scoped(
    model_digest: &Digest,
    pipeline: &Pipeline,
    scope: LoadScope,
    stores: &[StageStoreRef<'_>],
    dir: &Path,
    prefix: &str,
    check: impl FnMut(&str) -> Result<()>,
) -> Result<PathBuf> {
    let _guard = tch::no_grad_guard();
    let merged = collect_scoped_tensors(pipeline, scope, stores)?;
    let mut metadata = BTreeMap::new();
    if let LoadScope::Stage(stage_id) = scope {
        metadata.insert("agora.scope".into(), "stage".into());
        metadata.insert("agora.stage_id".into(), stage_id.to_string());
        metadata.insert(
            "agora.stage_count".into(),
            pipeline.stage_count().to_string(),
        );
        metadata.insert("agora.model_digest".into(), hex_encode(model_digest));
        metadata.insert(
            "agora.pipeline_digest".into(),
            hex_encode(&pipeline.digest()),
        );
    }
    publish_tensors_atomic(&merged, &metadata, dir, prefix, check)
}

/// Publishes a standalone single-`VarStore` safetensors file (used by tests and utilities).
pub fn save_store_atomic(store: &nn::VarStore, dir: &Path, prefix: &str) -> Result<PathBuf> {
    publish_raw_store(store, dir, prefix, |_| Ok(()))
}

/// Publishes a canonical full FP32 safetensors file directly from owned sorted
/// per-stage CPU FP32 slices (used by the Full Observer's background exporter
/// without borrowing any live `VarStore`).
pub fn save_frozen_slices_atomic(
    pipeline: &Pipeline,
    stage_slices: &[(StageId, &[f32])],
    dir: &Path,
    prefix: &str,
) -> Result<PathBuf> {
    ensure!(
        !prefix.is_empty()
            && prefix
                .bytes()
                .all(|x| x.is_ascii_alphanumeric() || x == b'-'),
        "invalid checkpoint prefix"
    );
    ensure!(
        stage_slices.len() == usize::from(pipeline.stage_count()),
        "frozen stage count {} != pipeline {}",
        stage_slices.len(),
        pipeline.stage_count()
    );
    let mut named: BTreeMap<String, (&[i64], &[f32])> = BTreeMap::new();
    for (idx, ((stage_id, flat), desc)) in stage_slices.iter().zip(pipeline.stages()).enumerate() {
        ensure!(
            usize::from(*stage_id) == idx && desc.id == *stage_id,
            "out-of-order frozen stage"
        );
        let mut sorted_params: Vec<_> = desc.parameters.iter().collect();
        sorted_params.sort_by(|a, b| a.name.cmp(&b.name));
        let mut cursor = 0usize;
        for p in sorted_params {
            let n = p.numel()?;
            ensure!(
                cursor + n <= flat.len(),
                "frozen slice truncated for {}",
                p.name
            );
            ensure!(
                named
                    .insert(
                        p.name.clone(),
                        (p.shape.as_slice(), &flat[cursor..cursor + n])
                    )
                    .is_none(),
                "duplicate frozen parameter {}",
                p.name
            );
            cursor += n;
        }
        ensure!(cursor == flat.len(), "extra elements in frozen stage {idx}");
    }
    ensure!(!named.is_empty(), "empty frozen checkpoint");
    fs::create_dir_all(dir)?;
    let mut temp = tempfile::Builder::new()
        .suffix(".safetensors")
        .tempfile_in(dir)?;
    let path = dir.join(format!(
        "{prefix}-{}.safetensors",
        temp.path()
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .trim_start_matches('.')
    ));

    let mut header_map = serde_json::Map::new();
    let mut offset = 0u64;
    for (name, (shape, vals)) in &named {
        let shape_u: Vec<usize> = shape
            .iter()
            .copied()
            .map(usize::try_from)
            .collect::<std::result::Result<_, _>>()?;
        let byte_len = u64::try_from(vals.len())?
            .checked_mul(4)
            .context("safetensors byte length overflow")?;
        let end = offset
            .checked_add(byte_len)
            .context("safetensors offset overflow")?;
        let mut info = serde_json::Map::new();
        info.insert("dtype".into(), serde_json::Value::String("F32".into()));
        info.insert(
            "shape".into(),
            serde_json::Value::Array(shape_u.into_iter().map(|d| d.into()).collect()),
        );
        info.insert(
            "data_offsets".into(),
            serde_json::Value::Array(vec![offset.into(), end.into()]),
        );
        header_map.insert(name.clone(), serde_json::Value::Object(info));
        offset = end;
    }
    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
    let rem = header_bytes.len() % 8;
    if rem != 0 {
        header_bytes.resize(header_bytes.len() + (8 - rem), b' ');
    }
    let f = temp.as_file_mut();
    f.write_all(&u64::try_from(header_bytes.len())?.to_le_bytes())?;
    f.write_all(&header_bytes)?;
    for (name, (_, vals)) in &named {
        for chunk in vals.chunks(STREAM_CHUNK_ELEMS) {
            ensure!(
                chunk.iter().all(|v| v.is_finite()),
                "non-finite FP32 weight while writing frozen {name}"
            );
            f.write_all(bytemuck::cast_slice(chunk))?;
        }
    }
    temp.flush()?;
    temp.as_file().sync_all()?;

    // Reopen and verify header + every FP32 byte before atomic no-clobber publication.
    let mut reopen = File::open(temp.path())?;
    let mut hasher = Sha256::new();
    let header = parse_header(&mut reopen, &mut hasher)?;
    ensure!(
        header.metadata.is_empty() && header.entries.len() == named.len(),
        "reopened frozen checkpoint schema mismatch"
    );
    reopen.seek(SeekFrom::Start(header.data_start))?;
    let mut raw = Vec::new();
    for entry in &header.entries {
        ensure!(entry.dtype == Dtype::F32, "reopened frozen tensor not F32");
        let (exp_shape, exp_vals) = named
            .get(&entry.name)
            .with_context(|| format!("unexpected reopened tensor {}", entry.name))?;
        ensure!(
            entry.shape.as_slice() == *exp_shape && entry.numel == exp_vals.len(),
            "reopened frozen tensor {} shape mismatch",
            entry.name
        );
        let mut at = 0usize;
        while at < entry.numel {
            let count = STREAM_CHUNK_ELEMS.min(entry.numel - at);
            raw.resize(count * 4, 0);
            reopen.read_exact(&mut raw)?;
            ensure!(
                raw.as_slice() == bytemuck::cast_slice::<f32, u8>(&exp_vals[at..at + count]),
                "reopened frozen FP32 bits differ for {}",
                entry.name
            );
            at += count;
        }
    }
    temp.persist_noclobber(&path)?;
    #[cfg(unix)]
    File::open(dir)
        .and_then(|d| d.sync_all())
        .with_context(|| format!("published {}, directory durability unknown", path.display()))?;
    Ok(path)
}

fn publish_raw_store(
    store: &nn::VarStore,
    dir: &Path,
    prefix: &str,
    check: impl FnMut(&str) -> Result<()>,
) -> Result<PathBuf> {
    let _guard = tch::no_grad_guard();
    let mut merged = BTreeMap::new();
    for (name, tensor) in store.variables() {
        ensure!(
            tensor.kind() == Kind::Float && tensor.is_contiguous(),
            "invalid FP32 masters"
        );
        merged.insert(name, tensor);
    }
    publish_tensors_atomic(&merged, &BTreeMap::new(), dir, prefix, check)
}

/// Validates that `descriptor`'s parameter list can be constructed cleanly on `store`.
pub(crate) fn _validate_descriptor(desc: &StageDescriptor, store: &nn::VarStore) -> Result<()> {
    desc.validate_store(store, store.device())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publish_failure_preserves_previous() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let store = nn::VarStore::new(Device::Cpu);
        let mut x = store.root().ones("x", &[2]);
        let good = save_store_atomic(&store, dir.path(), "solo")?;
        let original = fs::read(&good)?;
        for stage in ["write", "flush", "sync", "reopen", "publish"] {
            assert!(
                publish_raw_store(&store, dir.path(), "solo", |p| {
                    ensure!(p != stage, "injected");
                    Ok(())
                })
                .is_err()
            );
            assert_eq!(fs::read(&good)?, original);
            assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        }
        assert_ne!(save_store_atomic(&store, dir.path(), "solo")?, good);
        let _ = tch::no_grad(|| x.fill_(f64::NAN));
        assert!(save_store_atomic(&store, dir.path(), "solo").is_err());
        Ok(())
    }

    #[test]
    fn header_parser_rejects_duplicates_gaps_overlaps_and_truncation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let check_bad = |name: &str, bytes: &[u8]| -> Result<()> {
            let p = dir.path().join(name);
            fs::write(&p, bytes)?;
            let mut f = File::open(&p)?;
            let mut h = Sha256::new();
            assert!(parse_header(&mut f, &mut h).is_err(), "{name} should fail");
            Ok(())
        };

        // Truncated length
        check_bad("short.st", &[1, 2, 3])?;

        // Duplicate keys inside __metadata__ (e.g. conflicting agora.stage_id) must fail.
        let dup_meta_hdr = br#"{"__metadata__":{"agora.stage_id":"0","agora.stage_id":"1"},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut dup_meta = (dup_meta_hdr.len() as u64).to_le_bytes().to_vec();
        dup_meta.extend_from_slice(dup_meta_hdr);
        dup_meta.extend_from_slice(&[0u8; 4]);
        check_bad("dup_meta.st", &dup_meta)?;

        // Duplicate JSON keys
        let dup_hdr = br#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"x":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#;
        let mut dup = (dup_hdr.len() as u64).to_le_bytes().to_vec();
        dup.extend_from_slice(dup_hdr);
        dup.extend_from_slice(&[0u8; 8]);
        check_bad("dup.st", &dup)?;

        // Overlapping offsets
        let ov_hdr = br#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"y":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}"#;
        let mut ov = (ov_hdr.len() as u64).to_le_bytes().to_vec();
        ov.extend_from_slice(ov_hdr);
        ov.extend_from_slice(&[0u8; 6]);
        check_bad("overlap.st", &ov)?;

        // Unsupported dtype
        let bad_dt = br#"{"x":{"dtype":"I64","shape":[1],"data_offsets":[0,8]}}"#;
        let mut dt = (bad_dt.len() as u64).to_le_bytes().to_vec();
        dt.extend_from_slice(bad_dt);
        dt.extend_from_slice(&[0u8; 8]);
        check_bad("dtype.st", &dt)?;

        // Non-finite BF16 and FP32 raw validation
        assert!(validate_raw_finite(Dtype::F32, &f32::NAN.to_le_bytes(), "x").is_err());
        assert!(validate_raw_finite(Dtype::F32, &f32::INFINITY.to_le_bytes(), "x").is_err());
        assert!(validate_raw_finite(Dtype::BF16, &0x7f80u16.to_le_bytes(), "x").is_err());
        assert!(validate_raw_finite(Dtype::BF16, &0x7fc0u16.to_le_bytes(), "x").is_err());
        assert!(validate_raw_finite(Dtype::BF16, &0x3f80u16.to_le_bytes(), "x").is_ok());
        Ok(())
    }

    fn write_raw_safetensors_fixture(
        path: &Path,
        metadata: &[(&str, &str)],
        tensors: &[(&str, &str, &[usize], &[u8])],
        pad_spaces: usize,
    ) -> Result<Digest> {
        let mut hdr = serde_json::Map::new();
        if !metadata.is_empty() {
            let mut m = serde_json::Map::new();
            for &(k, v) in metadata {
                m.insert(k.to_string(), serde_json::Value::String(v.to_string()));
            }
            hdr.insert("__metadata__".to_string(), serde_json::Value::Object(m));
        }
        let mut offset = 0usize;
        let mut payload = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let end = offset + bytes.len();
            let mut info = serde_json::Map::new();
            info.insert("dtype".into(), serde_json::Value::String(dtype.into()));
            info.insert(
                "shape".into(),
                serde_json::Value::Array(shape.iter().map(|&d| d.into()).collect()),
            );
            info.insert("data_offsets".into(), serde_json::json!([offset, end]));
            hdr.insert(name.to_string(), serde_json::Value::Object(info));
            payload.extend_from_slice(bytes);
            offset = end;
        }
        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
        header_bytes.resize(header_bytes.len() + pad_spaces, b' ');
        let mut out = (header_bytes.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        fs::write(path, &out)?;
        Ok(Sha256::digest(&out).into())
    }

    /// Scenario: Scan mixed BF16/F32 safetensors fixtures with padded headers, chunk boundaries
    /// above `STREAM_CHUNK_ELEMS`, skipped-stage NaN/±Inf in both dtypes, bad scope/shape/EOF,
    /// zero-stage-build counting, and a 192-parameter OLMicro sparse-file header.
    /// Guarantees: `verify_full` matches full/selective load SHA-256 digests with zero stage
    /// builds and rejects every schema, EOF, and non-finite violation including skipped stages.
    #[test]
    fn verify_full_mixed_bf16_f32_chunk_boundary_and_rejections() -> Result<()> {
        use crate::models::{pipeline::PipelineSpec, spec::Split, toy::ToyCausalLm};

        let dir = tempfile::tempdir()?;
        let model_dir = dir.path().join("toy");
        let (toy, assets) = ToyCausalLm::create_fixture(&model_dir)?;
        let p2 = toy.pipeline(&Split::Balanced { stages: 2 })?;

        // Build a mixed BF16 + F32 full checkpoint matching ToyCausalLm's exact schema,
        // with extra space-padded header and normal HF metadata (`format=pt`).
        let mut tensor_specs: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        for (idx, param) in p2
            .stages()
            .iter()
            .flat_map(|s| s.parameters.iter())
            .enumerate()
        {
            let shape: Vec<usize> = param.shape.iter().map(|&d| d as usize).collect();
            let numel: usize = shape.iter().product();
            if idx % 2 == 0 {
                // BF16 value 1.0 = 0x3f80
                let mut bytes = Vec::with_capacity(numel * 2);
                for _ in 0..numel {
                    bytes.extend_from_slice(&0x3f80u16.to_le_bytes());
                }
                tensor_specs.push((param.name.clone(), "BF16", shape, bytes));
            } else {
                // F32 value 0.5
                let mut bytes = Vec::with_capacity(numel * 4);
                for _ in 0..numel {
                    bytes.extend_from_slice(&0.5f32.to_le_bytes());
                }
                tensor_specs.push((param.name.clone(), "F32", shape, bytes));
            }
        }
        let borrowed: Vec<(&str, &str, &[usize], &[u8])> = tensor_specs
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice()))
            .collect();
        let good_path = dir.path().join("mixed.safetensors");
        let expected_sha =
            write_raw_safetensors_fixture(&good_path, &[("format", "pt")], &borrowed, 13)?;

        // Seek from non-zero offset to prove verify_full rewinds to 0.
        let mut f = File::open(&good_path)?;
        f.seek(SeekFrom::Start(4))?;
        let scanned_sha = verify_full(f, &p2)?;
        assert_eq!(scanned_sha, expected_sha);

        // Must match full and selective single-stage loads identically.
        let loaded_full = load(
            &toy,
            &assets,
            &p2,
            LoadScope::Full,
            CheckpointSource::Full(&good_path),
            Device::Cpu,
        )?;
        assert_eq!(loaded_full.source.artifact_sha256, expected_sha);
        assert_eq!(loaded_full.source.full_source_sha256, Some(expected_sha));

        let loaded_s1 = load(
            &toy,
            &assets,
            &p2,
            LoadScope::Stage(1),
            CheckpointSource::Full(&good_path),
            Device::Cpu,
        )?;
        assert_eq!(loaded_s1.source.artifact_sha256, expected_sha);
        assert_eq!(loaded_s1.source.full_source_sha256, Some(expected_sha));

        // Reject agora.scope = stage
        let stage_scope_path = dir.path().join("stage_scope.safetensors");
        write_raw_safetensors_fixture(
            &stage_scope_path,
            &[("agora.scope", "stage")],
            &borrowed,
            0,
        )?;
        assert!(verify_full(File::open(&stage_scope_path)?, &p2).is_err());

        // Reject missing tensor
        let missing_path = dir.path().join("missing.safetensors");
        write_raw_safetensors_fixture(&missing_path, &[], &borrowed[1..], 0)?;
        assert!(verify_full(File::open(&missing_path)?, &p2).is_err());

        // Reject extra tensor
        let mut extra_specs = tensor_specs.clone();
        extra_specs.push((
            "extra.weight".into(),
            "F32",
            vec![1],
            1.0f32.to_le_bytes().to_vec(),
        ));
        let extra_b: Vec<(&str, &str, &[usize], &[u8])> = extra_specs
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice()))
            .collect();
        let extra_path = dir.path().join("extra.safetensors");
        write_raw_safetensors_fixture(&extra_path, &[], &extra_b, 0)?;
        assert!(verify_full(File::open(&extra_path)?, &p2).is_err());

        // Reject wrong shape
        let mut bad_shape_specs = tensor_specs.clone();
        let orig_numel: usize = bad_shape_specs[0].2.iter().product();
        bad_shape_specs[0].2 = vec![1, orig_numel];
        if bad_shape_specs[0].2 == tensor_specs[0].2 {
            bad_shape_specs[0].2 = vec![orig_numel];
        }
        let bad_shape_b: Vec<(&str, &str, &[usize], &[u8])> = bad_shape_specs
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice()))
            .collect();
        let bad_shape_path = dir.path().join("bad_shape.safetensors");
        write_raw_safetensors_fixture(&bad_shape_path, &[], &bad_shape_b, 0)?;
        assert!(verify_full(File::open(&bad_shape_path)?, &p2).is_err());

        // Reject trailing bytes
        let mut trailing_bytes = fs::read(&good_path)?;
        trailing_bytes.push(0);
        let trailing_path = dir.path().join("trailing.safetensors");
        fs::write(&trailing_path, trailing_bytes)?;
        assert!(verify_full(File::open(&trailing_path)?, &p2).is_err());

        // Reject complete skipped-stage non-finite matrix: NaN, +Inf, and -Inf in BOTH BF16
        // and F32 inside stage 1 (skipped during selective LoadScope::Stage(0) load)!
        let s1_first_name = p2.stage(1)?.parameters[0].name.clone();
        let s1_idx = tensor_specs
            .iter()
            .position(|(n, _, _, _)| n == &s1_first_name)
            .expect("stage 1 parameter present");
        let s1_numel: usize = tensor_specs[s1_idx].2.iter().product();
        for (label, dt, bad_word) in [
            ("bf16_nan", "BF16", 0x7fc0u16.to_le_bytes().to_vec()),
            ("bf16_pos_inf", "BF16", 0x7f80u16.to_le_bytes().to_vec()),
            ("bf16_neg_inf", "BF16", 0xff80u16.to_le_bytes().to_vec()),
            ("f32_nan", "F32", f32::NAN.to_le_bytes().to_vec()),
            ("f32_pos_inf", "F32", f32::INFINITY.to_le_bytes().to_vec()),
            (
                "f32_neg_inf",
                "F32",
                f32::NEG_INFINITY.to_le_bytes().to_vec(),
            ),
        ] {
            let mut mutated = tensor_specs.clone();
            let elem_bytes = bad_word.len();
            let mut raw = vec![0u8; s1_numel * elem_bytes];
            raw[..elem_bytes].copy_from_slice(&bad_word);
            mutated[s1_idx].1 = dt;
            mutated[s1_idx].3 = raw;
            let mut_b: Vec<(&str, &str, &[usize], &[u8])> = mutated
                .iter()
                .map(|(n, d, sh, b)| (n.as_str(), *d, sh.as_slice(), b.as_slice()))
                .collect();
            let p = dir.path().join(format!("bad_s1_{label}.safetensors"));
            write_raw_safetensors_fixture(&p, &[], &mut_b, 0)?;
            assert!(
                verify_full(File::open(&p)?, &p2).is_err(),
                "verify_full must reject {label} in stage 1"
            );
            assert!(
                load(
                    &toy,
                    &assets,
                    &p2,
                    LoadScope::Stage(0),
                    CheckpointSource::Full(&p),
                    Device::Cpu,
                )
                .is_err(),
                "selective stage-0 load must reject {label} in skipped stage 1"
            );
        }

        // Verify zero stage builds during verify_full via a counting ModelSpec wrapper.
        {
            use std::sync::atomic::{AtomicUsize, Ordering};
            struct CountingSpec {
                inner: ToyCausalLm,
                builds: AtomicUsize,
            }
            impl PipelineSpec for CountingSpec {
                fn block_schema(&self) -> Result<Vec<crate::models::pipeline::BlockSchema>> {
                    self.inner.block_schema()
                }
            }
            impl ModelSpec for CountingSpec {
                type Stage = <ToyCausalLm as ModelSpec>::Stage;
                fn metadata(&self) -> Result<crate::models::spec::ModelMetadata> {
                    self.inner.metadata()
                }
                fn verify_assets(&self, dir: &Path) -> Result<crate::models::spec::VerifiedAssets> {
                    self.inner.verify_assets(dir)
                }
                fn probe_device(&self, device: Device) -> Result<()> {
                    self.inner.probe_device(device)
                }
                fn build_stage(
                    &self,
                    root: &nn::Path<'_>,
                    context: std::sync::Arc<crate::models::stage::StageContext>,
                ) -> Result<Self::Stage> {
                    self.builds.fetch_add(1, Ordering::SeqCst);
                    self.inner.build_stage(root, context)
                }
                fn legacy_v2_tag(&self, pipeline: &Pipeline) -> Option<&'static [u8]> {
                    self.inner.legacy_v2_tag(pipeline)
                }
            }
            let counting = CountingSpec {
                inner: toy,
                builds: AtomicUsize::new(0),
            };
            let cp = counting.pipeline(&Split::Balanced { stages: 2 })?;
            let scanned = verify_full(File::open(&good_path)?, &cp)?;
            assert_eq!(scanned, expected_sha);
            assert_eq!(
                counting.builds.load(Ordering::SeqCst),
                0,
                "verify_full must perform zero stage builds"
            );
        }

        // Chunk-boundary coverage: verify a tensor larger than STREAM_CHUNK_ELEMS (524_288)
        // succeeds when finite and fails when the final element past the chunk boundary is Inf.
        let big_elems = STREAM_CHUNK_ELEMS + 17;
        let big_block = crate::models::pipeline::BlockSchema {
            parameters: vec![ParamSpec {
                name: "big.weight".into(),
                shape: vec![big_elems as i64],
            }],
            output_width: 1,
        };
        struct BigSpec(crate::models::pipeline::BlockSchema);
        impl PipelineSpec for BigSpec {
            fn block_schema(&self) -> Result<Vec<crate::models::pipeline::BlockSchema>> {
                Ok(vec![self.0.clone()])
            }
        }
        let big_pipe = BigSpec(big_block).pipeline(&Split::Balanced { stages: 1 })?;
        let mut big_raw = vec![0u8; big_elems * 2];
        for chunk in big_raw.as_chunks_mut::<2>().0 {
            *chunk = 0x3f80u16.to_le_bytes();
        }
        let big_path = dir.path().join("big_ok.safetensors");
        let big_sha = write_raw_safetensors_fixture(
            &big_path,
            &[],
            &[("big.weight", "BF16", &[big_elems], &big_raw)],
            0,
        )?;
        assert_eq!(verify_full(File::open(&big_path)?, &big_pipe)?, big_sha);

        let last_off = (big_elems - 1) * 2;
        big_raw[last_off..last_off + 2].copy_from_slice(&0x7f80u16.to_le_bytes());
        let big_bad_path = dir.path().join("big_bad.safetensors");
        write_raw_safetensors_fixture(
            &big_bad_path,
            &[],
            &[("big.weight", "BF16", &[big_elems], &big_raw)],
            0,
        )?;
        assert!(verify_full(File::open(&big_bad_path)?, &big_pipe).is_err());

        // Check all 192 OLMicro names and shapes via generated header + sparse file against
        // shared `parse_header` + `validate_header_schema` (no 550 MiB allocation!).
        let olmicro_pipe = crate::models::olmicro::Olmicro.pipeline(&Split::default())?;
        let mut ol_hdr = serde_json::Map::new();
        let mut off = 0u64;
        for p in olmicro_pipe
            .stages()
            .iter()
            .flat_map(|s| s.parameters.iter())
        {
            let shape: Vec<usize> = p.shape.iter().map(|&d| d as usize).collect();
            let numel: u64 = shape.iter().map(|&d| d as u64).product();
            let end = off + numel * 2;
            ol_hdr.insert(
                p.name.clone(),
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [off, end],
                }),
            );
            off = end;
        }
        let ol_hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(ol_hdr))?;
        let sparse_path = dir.path().join("olmicro_sparse.safetensors");
        {
            let mut sf = File::create(&sparse_path)?;
            sf.write_all(&(ol_hdr_bytes.len() as u64).to_le_bytes())?;
            sf.write_all(&ol_hdr_bytes)?;
            sf.set_len(8 + (ol_hdr_bytes.len() as u64) + off)?;
        }
        let mut sf = File::open(&sparse_path)?;
        let mut sh = Sha256::new();
        let parsed = parse_header(&mut sf, &mut sh)?;
        assert_eq!(parsed.entries.len(), 192);
        validate_header_schema(&parsed, &olmicro_pipe, None)?;
        Ok(())
    }
}
