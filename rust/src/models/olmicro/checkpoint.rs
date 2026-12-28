//! Private FP32 model construction and crash-safe immutable disk publications.
use super::{Olmicro, arguments};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};
use tch::{Device, Kind, Tensor, nn};

/// All state constructed from one verified byte image.
pub struct LoadedOlmicro {
    /// FP32 master variables.
    pub store: nn::VarStore,
    /// Decoder using exactly these variables.
    pub model: Olmicro,
    /// SHA-256 of the consumed weight file.
    pub source_digest: [u8; 32],
}
impl Olmicro {
    /// Loads a verified base or custom BF16/FP32 image into a new private store.
    pub fn load(dir: &Path, device: Device, weights: Option<&Path>) -> Result<LoadedOlmicro> {
        arguments::verify_config(dir)?;
        arguments::verify("tokenizer.json", File::open(dir.join("tokenizer.json"))?)?;
        let base = dir.join("model.safetensors");
        let path = weights.unwrap_or(&base);
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let source_digest = Sha256::digest(&bytes).into();
        if weights.is_none() || path == base {
            ensure!(
                source_digest == arguments::pinned_digest("model.safetensors")?,
                "base checkpoint digest mismatch"
            );
        }
        let image = safetensors::SafeTensors::deserialize(&bytes)?;
        let tensors = image
            .tensors()
            .into_iter()
            .map(|(name, view)| Ok((name, Tensor::try_from(view)?)))
            .collect::<Result<Vec<_>>>()?;
        drop(bytes);
        let store = nn::VarStore::new(device);
        let model = Self::new(&store.root());
        install_weights(&store, tensors)?;
        Ok(LoadedOlmicro {
            store,
            model,
            source_digest,
        })
    }
}
fn validate(store: &nn::VarStore, tensors: &[(String, Tensor)], exact: bool) -> Result<()> {
    let vars = store.variables();
    let mut seen = HashSet::new();
    ensure!(
        !vars.is_empty() && vars.len() == tensors.len(),
        "checkpoint tensor count mismatch"
    );
    for (name, value) in tensors {
        ensure!(seen.insert(name), "duplicate tensor {name}");
        let dest = vars
            .get(name)
            .with_context(|| format!("unexpected tensor {name}"))?;
        ensure!(
            value.size() == dest.size()
                && (value.kind() == Kind::Float || (!exact && value.kind() == Kind::BFloat16)),
            "invalid shape or dtype for {name}"
        );
        ensure!(
            value.isfinite().all().int64_value(&[]) == 1,
            "non-finite weight for {name}"
        );
        if exact {
            ensure!(
                value.f_equal(&dest.f_to_device(Device::Cpu)?)?,
                "saved content differs for {name}"
            );
        }
    }
    Ok(())
}
fn install_weights(store: &nn::VarStore, tensors: Vec<(String, Tensor)>) -> Result<()> {
    let _guard = tch::no_grad_guard();
    validate(store, &tensors, false)?;
    let mut vars = store.variables();
    for (name, value) in tensors {
        vars.get_mut(&name)
            .unwrap()
            .f_copy_(&value.f_to_kind(Kind::Float)?)?;
    }
    Ok(())
}

/// Publishes an immutable, rechecked safetensors file under a unique same-directory name.
pub fn save_atomic(store: &nn::VarStore, dir: &Path, prefix: &str) -> Result<PathBuf> {
    publish(store, dir, prefix, |_| Ok(()))
}
fn publish(
    store: &nn::VarStore,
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
    let _guard = tch::no_grad_guard();
    let vars = store.variables();
    ensure!(
        !vars.is_empty()
            && vars
                .values()
                .all(|t| t.kind() == Kind::Float && t.isfinite().all().int64_value(&[]) == 1),
        "invalid FP32 masters"
    );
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
    store.save(temp.path())?;
    check("flush")?;
    temp.flush()?;
    check("sync")?;
    temp.as_file().sync_all()?;
    check("reopen")?;
    validate(store, &Tensor::read_safetensors(temp.path())?, true)?;
    check("publish")?;
    temp.persist_noclobber(&path)?;
    #[cfg(unix)]
    File::open(dir)
        .and_then(|f| f.sync_all())
        .with_context(|| format!("published {}, directory durability unknown", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Device;

    /// Scenario: Load two weights into an FP32 store with a wrong name, wrong shape,
    /// unsupported dtype, non-finite value, missing entry, and finally valid BF16
    /// and FP32 checkpoints.
    ///
    /// Guarantees: Any malformed or non-finite second tensor leaves the first weight
    /// untouched. Both BF16 and FP32 checkpoints upcast cleanly into FP32 masters.
    #[test]
    fn load_retry_and_duplicate_names() -> Result<()> {
        let mut store = nn::VarStore::new(Device::Cpu);
        store.set_kind(Kind::Float);
        let x = store.root().ones("x", &[4]);
        let y = store.root().ones("y", &[2]);
        let first = || ("x".to_string(), x.zeros_like().to_kind(Kind::BFloat16));
        for bad in [
            first(),
            ("z".to_string(), y.zeros_like()),
            ("y".to_string(), x.zeros_like()),
            ("y".to_string(), y.to_kind(Kind::Int64)),
            ("y".to_string(), Tensor::from_slice(&[1.0f32, f32::NAN])),
        ] {
            assert!(install_weights(&store, vec![first(), bad]).is_err());
            assert_eq!(x.double_value(&[0]), 1.);
        }
        assert!(install_weights(&store, vec![first()]).is_err());
        install_weights(
            &store,
            vec![
                first(),
                ("y".to_string(), y.zeros_like().to_kind(Kind::BFloat16)),
            ],
        )?;
        assert_eq!(x.double_value(&[0]), 0.);
        assert_eq!(y.double_value(&[0]), 0.);
        Ok(())
    }
    #[test]
    fn publish_failure_preserves_previous() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let store = nn::VarStore::new(Device::Cpu);
        let mut x = store.root().ones("x", &[2]);
        let good = save_atomic(&store, dir.path(), "solo")?;
        let original = fs::read(&good)?;
        for stage in ["write", "flush", "sync", "reopen", "publish"] {
            assert!(
                publish(&store, dir.path(), "solo", |p| {
                    ensure!(p != stage, "injected");
                    Ok(())
                })
                .is_err()
            );
            assert_eq!(fs::read(&good)?, original);
            assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        }
        assert_ne!(save_atomic(&store, dir.path(), "solo")?, good);
        let _ = tch::no_grad(|| x.fill_(f64::NAN));
        assert!(save_atomic(&store, dir.path(), "solo").is_err());
        Ok(())
    }
}
