//! Fixed dimensions of the `olmicro-275m-base` checkpoint.
//!
//! Check the exact published configuration. A new revision with different
//! semantics can have the same tensor sizes.
use crate::models::spec::{ModelMetadata, TokenSpec};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

/// Model family identifier for OLMicro.
pub const FAMILY: &str = "olmicro";
/// Mathematical ABI version for OLMicro.
pub const MATH_ABI: u32 = 1;
/// Phase 1 legacy `RunDescriptorV2` training tag preserved for single-stage OLMicro runs.
pub const LEGACY_V2_TAG: &[u8] = b"OLMicro-v1/fp32/AdamW-default/clip1";
/// Vocabulary size including padding to a multiple of 128.
pub const VOCAB: i64 = 100_352;
/// End-of-document token in the published tokenizer.
pub const EOS: u32 = 100_257;
/// Canonical string for [`EOS`] in the published tokenizer.
pub const EOS_TOKEN: &str = "<|endoftext|>";
/// Maximum positions specified by the Stage 1 pretraining checkpoint (`stage1-step0081000`).
pub const CONTEXT: usize = 8_192;
pub(super) const PAD: i64 = 100_277;
pub(super) const DIM: i64 = 640;
pub(super) const FFN: i64 = 5120;
pub(super) const HEADS: i64 = 8;
pub(super) const KEY: i64 = 128;
pub(super) const VALUE: i64 = 256;
pub(super) const KERNEL: i64 = 4;
pub(super) const LAYERS: usize = 10;
pub(super) const EPS: f64 = 1e-6;

/// Revision used for both downloads and local file verification
/// (`allenai/olmicro-275m-base` branch `stage1-step0081000`, midpoint of Stage 1 pretraining).
pub const REVISION: &str = "bba704d4cb1889a68ca89cc97054313df4c48edc";

const MANIFEST: &str = include_str!("SHA256SUMS");

/// Returns the model filenames covered by the pinned checksum manifest.
pub fn files() -> impl Iterator<Item = &'static str> {
    MANIFEST
        .lines()
        .filter_map(|line| line.split_once("  ").map(|(_, name)| name))
}

/// Checks a model file against the pinned SHA-256 manifest in bounded memory.
///
/// # Errors
///
/// Returns an error for a read failure, unknown name or mismatched digest.
pub fn verify(name: &str, mut input: impl Read) -> Result<()> {
    let mut hasher = Sha256::new();
    let mut buffer = [0; 65536];
    loop {
        let n = input.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    ensure!(
        <[u8; 32]>::from(hasher.finalize()) == pinned_digest(name)?,
        "{name} does not match allenai/olmicro-275m-base at {REVISION}"
    );
    Ok(())
}

/// Validates the architecture before constructing the decoder.
///
/// # Errors
///
/// Returns an error if the pinned configuration is missing or changed.
pub fn verify_config(dir: &Path) -> Result<()> {
    let config = File::open(dir.join("config.json")).context("missing OLMicro config.json")?;
    verify("config.json", config)
}

/// Checks the exact tokenizer bytes used to encode a corpus.
///
/// # Errors
///
/// Returns an error when the token mapping differs from the base model.
pub fn verify_tokenizer(bytes: &[u8]) -> Result<()> {
    verify("tokenizer.json", bytes)
}

/// Returns the complete [`ModelMetadata`] for the pinned Stage 1 OLMicro checkpoint.
pub fn metadata() -> Result<ModelMetadata> {
    Ok(ModelMetadata {
        family: FAMILY,
        revision: REVISION,
        math_abi: MATH_ABI,
        tokens: TokenSpec {
            eos_id: EOS,
            eos_token: EOS_TOKEN,
            vocab_size: VOCAB as u32,
            max_context: CONTEXT as u32,
        },
        config_sha256: pinned_digest("config.json")?,
        tokenizer_sha256: pinned_digest("tokenizer.json")?,
        base_weights_sha256: pinned_digest("model.safetensors")?,
    })
}

/// SHA-256 of a pinned asset, as included in the run descriptor.
pub fn pinned_digest(name: &str) -> Result<[u8; 32]> {
    let value = MANIFEST
        .lines()
        .filter_map(|l| l.split_once("  "))
        .find(|(_, n)| *n == name)
        .context("unknown model asset")?
        .0;
    let mut bytes = [0; 32];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = u8::from_str_radix(&value[2 * i..2 * i + 2], 16)?;
    }
    Ok(bytes)
}
