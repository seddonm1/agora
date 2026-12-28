//! Canonical run-compatibility descriptors (`RunDescriptorV2` for legacy Phase 1
//! single-stage OLMicro runs and `RunDescriptorV3` for multi-stage plans and all
//! new model families).

use anyhow::{Result, ensure};

use super::runtime::TrainingConfig;
use crate::{
    models::{
        pipeline::Pipeline,
        spec::{Digest, ModelMetadata, ModelSpec},
    },
    tch::{PARTITION_VERSION, PARTITIONS, WirePrecision},
};

/// Canonical data-shuffling policy string bound into `RunDescriptorV3`.
pub const DATA_POLICY: &str = "physical100:99/skip-null-empty/shuffle-v2/256/2097152";
/// Canonical training/optimizer policy string bound into `RunDescriptorV3`.
pub const TRAINING_POLICY: &str = "fp32/adamw-tch028/global-clip1-v1/ce-mean256-v1";

fn update_lp(h: &mut blake3::Hasher, bytes: &[u8]) -> Result<()> {
    h.update(&u32::try_from(bytes.len())?.to_le_bytes());
    h.update(bytes);
    Ok(())
}

/// Computes the canonical run compatibility digest for `model`, `pipeline`,
/// `config`, `corpus`, and `full_weights`.
///
/// Preserves exact `RunDescriptorV2` digests when `model.legacy_v2_tag(pipeline)`
/// returns `Some(tag)` (Phase 1 single-stage OLMicro compatibility); otherwise
/// emits `RunDescriptorV3` binding the model digest, pipeline digest, and all
/// stage SPARTA layout fingerprints.
pub fn compute_run_digest<M: ModelSpec>(
    model: &M,
    pipeline: &Pipeline,
    config: &TrainingConfig,
    corpus: Digest,
    full_weights: Digest,
) -> Result<Digest> {
    let meta = model.metadata()?;
    let stage_layouts = pipeline.stage_layouts(config.partition_seed)?;
    if let Some(tag) = model.legacy_v2_tag(pipeline) {
        ensure!(
            stage_layouts.len() == 1,
            "legacy v2 descriptor requires single-stage pipeline"
        );
        return run_descriptor_v2(&meta, tag, config, corpus, full_weights, stage_layouts[0]);
    }
    run_descriptor_v3(
        &meta,
        pipeline,
        &stage_layouts,
        config,
        corpus,
        full_weights,
    )
}

fn run_descriptor_v2(
    meta: &ModelMetadata,
    legacy_tag: &[u8],
    c: &TrainingConfig,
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
        c.partition_seed,
        c.batch as u64,
        c.context as u64,
        c.lr.to_bits(),
        c.sync_every as u64,
    ] {
        h.update(&n.to_le_bytes());
    }
    h.update(&[
        1,
        match c.wire_precision {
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
    c: &TrainingConfig,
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
        c.partition_seed,
        c.batch as u64,
        c.context as u64,
        c.lr.to_bits(),
        c.sync_every as u64,
    ] {
        h.update(&n.to_le_bytes());
    }
    h.update(&[
        1,
        match c.wire_precision {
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
    use std::time::Duration;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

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
            &cfg1,
            [1; 32],
            [3; 32],
            [2; 32],
        )?;
        assert_eq!(
            hex(&d_v2),
            "1761144ab3d813d76a57febd2405077856eae37c31d45855396459439af5f16b"
        );

        // New V3 multi-stage OLMicro descriptor golden.
        let cfg2 = base_cfg(Split::Balanced { stages: 2 });
        let p2 = Olmicro.pipeline(&cfg2.split)?;
        let d_v3 = compute_run_digest(&Olmicro, &p2, &cfg2, [1; 32], meta.base_weights_sha256)?;
        assert_eq!(
            hex(&d_v3),
            "aa2d919b0bc7b4d9815ccae6f0c0fba743985891ce7883a7cd4a6caf949cb82e"
        );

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

        // Changing cut changes digest; changing local device/steps/bandwidth does not.
        let cfg2_other = base_cfg(Split::Cuts(vec![4]));
        let p2_other = Olmicro.pipeline(&cfg2_other.split)?;
        assert_ne!(
            compute_run_digest(
                &Olmicro,
                &p2_other,
                &cfg2_other,
                [1; 32],
                meta.base_weights_sha256
            )?,
            d_v3
        );
        let mut local_only = cfg2.clone();
        local_only.steps = 999;
        local_only.bandwidth_mbps = 500.0;
        local_only.device = DevicePolicy::Auto;
        assert_eq!(
            compute_run_digest(
                &Olmicro,
                &p2,
                &local_only,
                [1; 32],
                meta.base_weights_sha256
            )?,
            d_v3
        );
        Ok(())
    }
}
