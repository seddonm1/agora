//! Canonical run-compatibility descriptors (`RunDescriptorV2` for legacy Phase 1
//! single-stage runs and `RunDescriptorV3` for multi-stage plans and new model
//! families) plus operator-supplied [`RunPlanV1`] verification for CPU Observers.

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::time::Duration;

use super::runtime::TrainingConfig;
use crate::{
    models::{
        pipeline::Pipeline,
        spec::{Digest, ModelMetadata, ModelSpec, Split},
    },
    net::protocol::{RunId, matchmaking::RoundLimits},
    tch::{PARTITION_VERSION, PARTITIONS, WirePrecision},
};

/// Canonical data-shuffling policy string bound into run descriptors.
pub const DATA_POLICY: &str = "physical100:99/skip-null-empty/shuffle-v2/256/2097152";
/// Canonical training/optimizer policy string bound into `RunDescriptorV3`.
pub const TRAINING_POLICY: &str = "fp32/adamw-tch028/global-clip1-v1/ce-mean256-v1";
/// Maximum serialized JSON byte length of an operator-supplied [`RunPlanV1`].
pub const MAX_RUN_PLAN_BYTES: usize = 1 << 20;

/// Hyperparameters and wire settings shared by all participants of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunInputs {
    /// Common deterministic SPARTA partition seed.
    pub partition_seed: u64,
    /// Sequences per optimizer step (`1..=128`).
    pub batch: u64,
    /// Tokens per sequence (`1..=max_context`).
    pub context: u64,
    /// IEEE-754 bit pattern of the positive finite FP64 learning rate.
    pub lr_bits: u64,
    /// Optimizer steps between target SPARTA synchronizations.
    pub sync_every: u64,
    /// Wire precision for SPARTA exchanges (`Fp24` or `Fp32`).
    pub wire_precision: WirePrecision,
}

impl RunInputs {
    /// Projects [`TrainingConfig`] fields into canonical [`RunInputs`].
    pub fn from_training(config: &TrainingConfig) -> Result<Self> {
        Ok(Self {
            partition_seed: config.partition_seed,
            batch: u64::try_from(config.batch).context("batch overflows u64")?,
            context: u64::try_from(config.context).context("context overflows u64")?,
            lr_bits: config.lr.to_bits(),
            sync_every: u64::try_from(config.sync_every).context("sync_every overflows u64")?,
            wire_precision: config.wire_precision,
        })
    }

    /// Validates dimensions, learning rate bits, and checked arithmetic bounds
    /// against `meta.tokens`.
    pub fn validate(&self, meta: &ModelMetadata) -> Result<()> {
        meta.tokens.validate()?;
        let max_ctx = u64::from(meta.tokens.max_context);
        ensure!(
            (1..=max_ctx).contains(&self.context),
            "context must be 1..={max_ctx}"
        );
        ensure!((1..=128).contains(&self.batch), "batch must be 1..=128");
        ensure!(
            (1..=1_000_000_000).contains(&self.sync_every),
            "invalid sync_every"
        );
        let lr = f64::from_bits(self.lr_bits);
        ensure!(lr.is_finite() && lr > 0.0, "invalid learning rate");
        let n = self
            .batch
            .checked_mul(self.context)
            .context("batch overflow")?;
        n.checked_mul(4)
            .and_then(|x| x.checked_add(1))
            .context("window overflow")?;
        n.checked_mul(self.sync_every)
            .context("sync threshold overflow")?;
        Ok(())
    }
}

mod hex32 {
    use anyhow::bail;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(val: &[u8; 32], s: S) -> Result<S::Ok, S::Error> {
        let mut out = String::with_capacity(64);
        for b in val {
            use std::fmt::Write;
            let _ = write!(&mut out, "{b:02x}");
        }
        s.serialize_str(&out)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 32], D::Error> {
        let s = String::deserialize(d)?;
        decode_hex32(&s).map_err(serde::de::Error::custom)
    }

    pub fn decode_hex32(s: &str) -> anyhow::Result<[u8; 32]> {
        if s.len() != 64 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            bail!("expected 64 lowercase hex characters");
        }
        let mut out = [0u8; 32];
        for (i, chunk) in s.as_bytes().as_chunks::<2>().0.iter().enumerate() {
            let hi = hex_nibble(chunk[0]);
            let lo = hex_nibble(chunk[1]);
            out[i] = (hi << 4) | lo;
        }
        Ok(out)
    }

    fn hex_nibble(b: u8) -> u8 {
        match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            _ => unreachable!(),
        }
    }
}

/// Decodes a 64-character lowercase hexadecimal digest string into 32 bytes.
pub fn parse_hex_digest(s: &str) -> Result<Digest> {
    hex32::decode_hex32(s)
}

/// Encodes a 32-byte digest into 64 lowercase hexadecimal characters.
pub fn format_hex_digest(d: &Digest) -> String {
    let mut out = String::with_capacity(64);
    for b in d {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Operator-exported run compatibility plan shared with CPU Full Observers.
///
/// Omits all local filesystem paths and secret invite tokens.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunPlanV1 {
    /// Plan schema version (must equal `1`).
    pub version: u8,
    /// Canonical run compatibility digest (`RunDescriptorV2` or `RunDescriptorV3`).
    #[serde(with = "hex32")]
    pub run_id: RunId,
    /// Logical pipeline split (`Balanced` or `Cuts`).
    pub split: Split,
    /// Canonical [`ModelMetadata::digest()`].
    #[serde(with = "hex32")]
    pub metadata_digest: Digest,
    /// Canonical [`Pipeline::digest()`].
    #[serde(with = "hex32")]
    pub pipeline_digest: Digest,
    /// Whole-corpus BLAKE3 digest from the trainer's Parquet inspection.
    #[serde(with = "hex32")]
    pub corpus_id: Digest,
    /// Whole-file SHA-256 of the initial full safetensors checkpoint.
    #[serde(with = "hex32")]
    pub initial_weights_sha256: Digest,
    /// Training hyperparameters bound into `run_id`.
    pub inputs: RunInputs,
    /// Negotiated per-round transport limits.
    pub limits: RoundLimits,
}

impl RunPlanV1 {
    /// Serializes this plan to canonical pretty-printed JSON.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        let bytes = serde_json::to_vec_pretty(self)?;
        ensure!(bytes.len() <= MAX_RUN_PLAN_BYTES, "run plan exceeds 1 MiB");
        Ok(bytes)
    }

    /// Parses a bounded JSON run plan strictly rejecting unknown fields.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            !bytes.is_empty() && bytes.len() <= MAX_RUN_PLAN_BYTES,
            "run plan JSON size out of bounds"
        );
        serde_json::from_slice(bytes).context("parsing RunPlanV1 JSON")
    }
}

/// Locally verified run identity compiled from a trusted [`RunPlanV1`] and [`ModelSpec`].
#[derive(Clone, Debug)]
pub struct RunIdentity {
    /// Verified run plan.
    pub plan: RunPlanV1,
    /// Compiled canonical pipeline for `plan.split`.
    pub pipeline: Pipeline,
    /// Per-stage SPARTA Partition v2 layout fingerprints (`0..stage_count`).
    pub layouts: Vec<Digest>,
}

fn update_lp(h: &mut blake3::Hasher, bytes: &[u8]) -> Result<()> {
    h.update(&u32::try_from(bytes.len())?.to_le_bytes());
    h.update(bytes);
    Ok(())
}

/// Computes the canonical run compatibility digest from [`RunInputs`], `corpus`,
/// and `initial` weights SHA-256.
pub fn digest_from_inputs<M: ModelSpec>(
    model: &M,
    pipeline: &Pipeline,
    inputs: &RunInputs,
    corpus: Digest,
    initial: Digest,
) -> Result<RunId> {
    let meta = model.metadata()?;
    inputs.validate(&meta)?;
    let stage_layouts = pipeline.stage_layouts(inputs.partition_seed)?;
    if let Some(tag) = model.legacy_v2_tag(pipeline) {
        ensure!(
            stage_layouts.len() == 1,
            "legacy v2 descriptor requires single-stage pipeline"
        );
        return run_descriptor_v2(&meta, tag, inputs, corpus, initial, stage_layouts[0]);
    }
    run_descriptor_v3(&meta, pipeline, &stage_layouts, inputs, corpus, initial)
}

/// Constructs and verifies a [`RunIdentity`] directly from verified local trainer inputs.
pub fn build_run_identity<M: ModelSpec>(
    model: &M,
    split: &Split,
    inputs: RunInputs,
    corpus_id: Digest,
    initial_weights_sha256: Digest,
    timeout: Duration,
) -> Result<RunIdentity> {
    let meta = model.metadata()?;
    inputs.validate(&meta)?;
    let pipeline = model.pipeline(split)?;
    let layouts = pipeline.stage_layouts(inputs.partition_seed)?;
    let limits = RoundLimits::new(timeout)?;
    let run_id = digest_from_inputs(model, &pipeline, &inputs, corpus_id, initial_weights_sha256)?;
    let plan = RunPlanV1 {
        version: 1,
        run_id,
        split: split.clone(),
        metadata_digest: meta.digest(),
        pipeline_digest: pipeline.digest(),
        corpus_id,
        initial_weights_sha256,
        inputs,
        limits,
    };
    Ok(RunIdentity {
        plan,
        pipeline,
        layouts,
    })
}

/// Recomputes and verifies every digest, split, hyperparameter, and standard
/// timeout limit in `plan` against `model`.
pub fn verify_plan<M: ModelSpec>(model: &M, plan: RunPlanV1) -> Result<RunIdentity> {
    ensure!(
        plan.version == 1,
        "unsupported RunPlan version {}",
        plan.version
    );
    let meta = model.metadata()?;
    plan.inputs.validate(&meta)?;
    ensure!(
        plan.metadata_digest == meta.digest(),
        "run plan metadata_digest mismatch against local model"
    );
    let pipeline = model.pipeline(&plan.split)?;
    ensure!(
        plan.pipeline_digest == pipeline.digest(),
        "run plan pipeline_digest mismatch against compiled split"
    );
    plan.limits.validate()?;
    ensure!(
        (1_000..=86_400_000).contains(&plan.limits.round_ms),
        "run plan round_ms must be 1000..=86400000 ms"
    );
    let expected_limits = RoundLimits::new(Duration::from_millis(plan.limits.round_ms))?;
    ensure!(
        plan.limits == expected_limits,
        "run plan limits differ from standard derivation for round_ms={}",
        plan.limits.round_ms
    );
    let layouts = pipeline.stage_layouts(plan.inputs.partition_seed)?;
    let expected_run = digest_from_inputs(
        model,
        &pipeline,
        &plan.inputs,
        plan.corpus_id,
        plan.initial_weights_sha256,
    )?;
    ensure!(
        plan.run_id == expected_run,
        "run plan run_id mismatch against recomputed compatibility digest"
    );
    Ok(RunIdentity {
        plan,
        pipeline,
        layouts,
    })
}

/// Computes the canonical run compatibility digest for `model`, `pipeline`,
/// `config`, `corpus`, and `full_weights`.
///
/// Preserves exact `RunDescriptorV2` digests when `model.legacy_v2_tag(pipeline)`
/// returns `Some(tag)`; otherwise emits `RunDescriptorV3` binding the model
/// digest, pipeline digest, and all stage SPARTA layout fingerprints.
pub fn compute_run_digest<M: ModelSpec>(
    model: &M,
    pipeline: &Pipeline,
    config: &TrainingConfig,
    corpus: Digest,
    full_weights: Digest,
) -> Result<Digest> {
    let inputs = RunInputs::from_training(config)?;
    digest_from_inputs(model, pipeline, &inputs, corpus, full_weights)
}

fn run_descriptor_v2(
    meta: &ModelMetadata,
    legacy_tag: &[u8],
    inputs: &RunInputs,
    corpus: Digest,
    weights: Digest,
    layout: Digest,
) -> Result<Digest> {
    let mut h = blake3::Hasher::new();
    for bytes in [
        b"agora-run-v2".as_slice(),
        crate::net::SPARTA_ALPN,
        meta.revision.as_bytes(),
        legacy_tag,
        DATA_POLICY.as_bytes(),
    ] {
        update_lp(&mut h, bytes)?;
    }
    for digest in [
        meta.config_sha256,
        meta.tokenizer_sha256,
        corpus,
        weights,
        layout,
    ] {
        h.update(&digest);
    }
    h.update(&meta.tokens.eos_id.to_le_bytes())
        .update(&PARTITION_VERSION.to_le_bytes());
    for n in [
        PARTITIONS as u64,
        inputs.partition_seed,
        inputs.batch,
        inputs.context,
        inputs.lr_bits,
        inputs.sync_every,
    ] {
        h.update(&n.to_le_bytes());
    }
    h.update(&[
        1,
        match inputs.wire_precision {
            WirePrecision::Fp24 => 0,
            WirePrecision::Fp32 => 1,
        },
    ]);
    Ok(*h.finalize().as_bytes())
}

fn run_descriptor_v3(
    meta: &ModelMetadata,
    pipeline: &Pipeline,
    stage_layouts: &[Digest],
    inputs: &RunInputs,
    corpus: Digest,
    full_weights: Digest,
) -> Result<Digest> {
    ensure!(
        stage_layouts.len() == usize::from(pipeline.stage_count()),
        "stage layout count mismatch"
    );
    let mut h = blake3::Hasher::new();
    update_lp(&mut h, b"agora-run-v3")?;
    update_lp(&mut h, crate::net::SPARTA_ALPN)?;
    h.update(&meta.digest());
    h.update(&pipeline.digest());
    update_lp(&mut h, DATA_POLICY.as_bytes())?;
    update_lp(&mut h, TRAINING_POLICY.as_bytes())?;
    h.update(&corpus);
    h.update(&full_weights);
    h.update(&pipeline.stage_count().to_le_bytes());
    for (idx, layout) in stage_layouts.iter().enumerate() {
        h.update(&u16::try_from(idx)?.to_le_bytes());
        h.update(layout);
    }
    h.update(&PARTITION_VERSION.to_le_bytes());
    for n in [
        PARTITIONS as u64,
        inputs.partition_seed,
        inputs.batch,
        inputs.context,
        inputs.lr_bits,
        inputs.sync_every,
    ] {
        h.update(&n.to_le_bytes());
    }
    h.update(&[
        1,
        match inputs.wire_precision {
            WirePrecision::Fp24 => 0,
            WirePrecision::Fp32 => 1,
        },
    ]);
    Ok(*h.finalize().as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        core::server::{device::DevicePolicy, runtime::Participation},
        models::{olmicro::Olmicro, pipeline::PipelineSpec, spec::Split},
        net::protocol::sentinel::SentinelConfig,
    };

    fn base_cfg(split: Split) -> TrainingConfig {
        TrainingConfig {
            model_dir: "model".into(),
            weights: None,
            participation: Participation::Solo,
            internet: false,
            relay: None,
            serve_relay: None,
            leave_at: None,
            data: "data".into(),
            out: "out".into(),
            steps: 1,
            sync_every: 20,
            batch: 1,
            context: 64,
            threads: 2,
            lr: 0.0001,
            timeout: Duration::from_secs(600),
            wire_precision: WirePrecision::Fp24,
            partition_seed: 1337,
            device: DevicePolicy::Cpu,
            bandwidth_mbps: 0.,
            startup_timeout: Duration::from_secs(180),
            sentinel: SentinelConfig::default(),
            split,
        }
    }

    #[test]
    fn v2_legacy_and_v3_pipeline_goldens_match() -> Result<()> {
        let meta = Olmicro.metadata()?;
        // Legacy Phase 1 single-stage OLMicro descriptor (must remain byte-identical).
        let cfg1 = base_cfg(Split::Balanced { stages: 1 });
        let p1 = Olmicro.pipeline(&cfg1.split)?;
        let d_v2 = run_descriptor_v2(
            &meta,
            Olmicro.legacy_v2_tag(&p1).unwrap(),
            &RunInputs::from_training(&cfg1)?,
            [1; 32],
            [3; 32],
            [2; 32],
        )?;
        assert_eq!(
            format_hex_digest(&d_v2),
            "1761144ab3d813d76a57febd2405077856eae37c31d45855396459439af5f16b"
        );

        // New V3 multi-stage OLMicro descriptor golden.
        let cfg2 = base_cfg(Split::Balanced { stages: 2 });
        let p2 = Olmicro.pipeline(&cfg2.split)?;
        let d_v3 = compute_run_digest(&Olmicro, &p2, &cfg2, [1; 32], meta.base_weights_sha256)?;
        assert_eq!(
            format_hex_digest(&d_v3),
            "aa2d919b0bc7b4d9815ccae6f0c0fba743985891ce7883a7cd4a6caf949cb82e"
        );

        // RunPlanV1 JSON roundtrip & verification for both S=1 (V2) and S=2 (V3).
        for split in [
            Split::Balanced { stages: 1 },
            Split::Balanced { stages: 2 },
            Split::Cuts(vec![5]),
        ] {
            let cfg = base_cfg(split.clone());
            let id = build_run_identity(
                &Olmicro,
                &split,
                RunInputs::from_training(&cfg)?,
                [1; 32],
                meta.base_weights_sha256,
                cfg.timeout,
            )?;
            let json = id.plan.to_json_bytes()?;
            let parsed = RunPlanV1::from_json_bytes(&json)?;
            let verified = verify_plan(&Olmicro, parsed.clone())?;
            assert_eq!(verified.plan.run_id, id.plan.run_id);
            assert_eq!(verified.layouts, id.layouts);

            // Mutating any bound field breaks verify_plan.
            let mut bad_corpus = parsed.clone();
            bad_corpus.corpus_id[0] ^= 1;
            assert!(verify_plan(&Olmicro, bad_corpus).is_err());

            let mut bad_weights = parsed.clone();
            bad_weights.initial_weights_sha256[0] ^= 1;
            assert!(verify_plan(&Olmicro, bad_weights).is_err());

            let mut bad_meta = parsed.clone();
            bad_meta.metadata_digest[0] ^= 1;
            assert!(verify_plan(&Olmicro, bad_meta).is_err());

            let mut bad_limits = parsed;
            bad_limits.limits.sender_ms = 1;
            assert!(verify_plan(&Olmicro, bad_limits).is_err());
        }

        // Equivalent custom cut [5] yields identical V3 digest.
        let cfg2_cut = base_cfg(Split::Cuts(vec![5]));
        let p2_cut = Olmicro.pipeline(&cfg2_cut.split)?;
        assert_eq!(
            compute_run_digest(
                &Olmicro,
                &p2_cut,
                &cfg2_cut,
                [1; 32],
                meta.base_weights_sha256
            )?,
            d_v3
        );

        // ADR 009: Same initial weights SHA produces identical run_id; different initial weights
        // SHA changes run_id while leaving metadata_digest, pipeline_digest, and layouts intact
        // for both S=1 (V2) and S=2 (V3).
        let alt_sha = [0x99u8; 32];
        for split in [Split::Balanced { stages: 1 }, Split::Balanced { stages: 2 }] {
            let cfg = base_cfg(split.clone());
            let base_id = build_run_identity(
                &Olmicro,
                &split,
                RunInputs::from_training(&cfg)?,
                [1; 32],
                meta.base_weights_sha256,
                cfg.timeout,
            )?;
            let same_id = build_run_identity(
                &Olmicro,
                &split,
                RunInputs::from_training(&cfg)?,
                [1; 32],
                meta.base_weights_sha256,
                cfg.timeout,
            )?;
            let alt_id = build_run_identity(
                &Olmicro,
                &split,
                RunInputs::from_training(&cfg)?,
                [1; 32],
                alt_sha,
                cfg.timeout,
            )?;
            assert_eq!(base_id.plan.run_id, same_id.plan.run_id);
            assert_ne!(base_id.plan.run_id, alt_id.plan.run_id);
            assert_eq!(base_id.plan.metadata_digest, alt_id.plan.metadata_digest);
            assert_eq!(base_id.plan.pipeline_digest, alt_id.plan.pipeline_digest);
            assert_eq!(base_id.layouts, alt_id.layouts);
        }
        Ok(())
    }
}
