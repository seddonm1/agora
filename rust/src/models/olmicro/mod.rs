//! OLMicro 275M concrete implementation of [`ModelSpec`] and [`PipelineSpec`].
//!
//! Four gated delta layers precede each full-attention layer (10 blocks total).
//! The model uses no positional embeddings. The input embedding and output
//! projection are separate trainable matrices.
//!
//! See the [reference implementation](https://huggingface.co/allenai/olmicro-275m-base/blob/bba704d4cb1889a68ca89cc97054313df4c48edc/modeling_olmicro.py).
//! The Rust path consumes only the configuration, tokenizer and BF16/FP32 tensors.
//! Each training window starts with empty recurrent state.

pub mod arguments;
pub(crate) mod components;
pub mod experts;
mod probe;
mod schema;

use std::{fs, path::Path, sync::Arc};

use anyhow::{Context, Result};
use tch::{Device, nn};

use super::{
    pipeline::{BlockSchema, Pipeline, PipelineSpec, StageDescriptor},
    spec::{ComponentGroup, ModelMetadata, ModelSpec, VerifiedAssets, validate_component_groups},
    stage::StageContext,
};

pub use experts::OlmicroStage;

/// Concrete [`ModelSpec`] for AI2's 275M hybrid OLMicro base checkpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct Olmicro;

impl PipelineSpec for Olmicro {
    fn block_schema(&self) -> Result<Vec<BlockSchema>> {
        Ok(schema::block_schema())
    }
}

impl ModelSpec for Olmicro {
    type Stage = OlmicroStage;

    fn metadata(&self) -> Result<ModelMetadata> {
        arguments::metadata()
    }

    fn verify_assets(&self, dir: &Path) -> Result<VerifiedAssets> {
        arguments::verify_config(dir)?;
        let tok_path = dir.join("tokenizer.json");
        let tok_bytes =
            fs::read(&tok_path).with_context(|| format!("reading {}", tok_path.display()))?;
        arguments::verify_tokenizer(&tok_bytes)?;
        let meta = self.metadata()?;
        let tokenizer = self.load_verified_tokenizer(&tok_bytes, meta.tokens.clone())?;
        VerifiedAssets::new(meta, dir.to_path_buf(), tokenizer)
    }

    fn probe_device(&self, device: Device) -> Result<()> {
        probe::probe_device(device)
    }

    fn build_stage(&self, root: &nn::Path<'_>, context: Arc<StageContext>) -> Result<Self::Stage> {
        OlmicroStage::new(root, context)
    }

    fn legacy_v2_tag(&self, pipeline: &Pipeline) -> Option<&'static [u8]> {
        (pipeline.stage_count() == 1).then_some(arguments::LEGACY_V2_TAG)
    }

    fn component_groups(&self, descriptor: &StageDescriptor) -> Result<Vec<ComponentGroup>> {
        let mut by_name: std::collections::BTreeMap<String, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (idx, param) in descriptor.parameters.iter().enumerate() {
            let group_name = classify_olmicro_param(&param.name)?;
            by_name.entry(group_name).or_default().push(idx);
        }
        let groups: Vec<ComponentGroup> = by_name
            .into_iter()
            .map(|(name, parameter_indices)| ComponentGroup {
                name,
                parameter_indices,
            })
            .collect();
        validate_component_groups(descriptor, &groups)?;
        Ok(groups)
    }
}

fn classify_olmicro_param(name: &str) -> Result<String> {
    if name == "model.embed_tokens.weight" {
        return Ok("embeddings".to_owned());
    }
    if name == "model.embed_norm.weight" {
        return Ok("embed_norm".to_owned());
    }
    if name == "model.norm.weight" {
        return Ok("final_norm".to_owned());
    }
    if name == "lm_head.weight" {
        return Ok("lm_head".to_owned());
    }
    if let Some(rest) = name.strip_prefix("model.layers.")
        && let Some((layer_str, suffix)) = rest.split_once('.')
        && layer_str.parse::<usize>().is_ok()
    {
        if suffix.starts_with("linear_attn.") {
            return Ok(format!("block.{layer_str}.deltanet"));
        }
        if suffix.starts_with("self_attn.") {
            return Ok(format!("block.{layer_str}.attention"));
        }
        if suffix.starts_with("mlp.") {
            return Ok(format!("block.{layer_str}.mlp"));
        }
        if matches!(
            suffix,
            "input_layernorm.weight"
                | "post_attention_layernorm.weight"
                | "ffn_layernorm.weight"
                | "post_feedforward_layernorm.weight"
        ) {
            return Ok(format!("block.{layer_str}.norms"));
        }
    }
    anyhow::bail!("unclassified OLMicro parameter '{name}' in component_groups");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        models::{
            checkpoint::CheckpointSource,
            pipeline::{backward_pipeline, evaluate_pipeline},
            spec::{LoadScope, Split},
            stage::LossOptions,
        },
        tch::{DEFAULT_PARTITION_SEED, Sparta},
    };
    use std::num::{NonZeroU32, NonZeroU64};
    use tch::{Kind, Tensor};

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn olmicro_metadata_pipeline_and_stage_layout_goldens() -> Result<()> {
        let meta = Olmicro.metadata()?;
        assert_eq!(
            hex(&meta.digest()),
            "c5c3498b02816dc42608d50c55a8b4ab975ff63b495bd4e2e868927ab05cc6e7"
        );

        let p1 = Olmicro.pipeline(&Split::Balanced { stages: 1 })?;
        assert_eq!(p1.stage_count(), 1);
        assert_eq!(p1.stage(0)?.parameters.len(), 192);
        assert_eq!(p1.parameter_count(), 275_493_760);
        assert_eq!(
            hex(&p1.digest()),
            "450e72026cc06478c3aa7c64db7e7f8c68adf2fbdadc17d0eb83dcf1d6ea798c"
        );
        assert_eq!(
            hex(&p1.stage(0)?.layout_fingerprint(DEFAULT_PARTITION_SEED)?),
            "c980807d2faf6a85d92babbec810154c5c5775d9924536897c8a12102c035d87"
        );

        let p2 = Olmicro.pipeline(&Split::Balanced { stages: 2 })?;
        let p2_cut = Olmicro.pipeline(&Split::Cuts(vec![5]))?;
        assert_eq!(p2, p2_cut);
        assert_eq!(p2.stage(0)?.parameters.len(), 96);
        assert_eq!(p2.stage(1)?.parameters.len(), 96);
        assert_eq!(p2.stage(0)?.parameter_count(), 137_746_880);
        assert_eq!(p2.stage(1)?.parameter_count(), 137_746_880);
        assert_eq!(
            hex(&p2.digest()),
            "f2fbd0e798588d822d9665797666d2fc94de5745e1f79f71be6b9a61db16403c"
        );
        assert_eq!(
            hex(&p2.stage(0)?.layout_fingerprint(DEFAULT_PARTITION_SEED)?),
            "2d48513f9477d5ed34ff81c29eb49445091688bfca27a52c3e15e5047ae6f466"
        );
        assert_eq!(
            hex(&p2.stage(1)?.layout_fingerprint(DEFAULT_PARTITION_SEED)?),
            "962219fe71f829eb7baeb9f7612bc49ea1ca461e7284a4b686e36860067a29de"
        );
        Ok(())
    }

    /// Scenario: Load the pinned Stage 1 (`stage1-step0081000`) checkpoint into S=1
    /// and S=2, checking exact parameter count, golden logits, multi-stage eval/grad
    /// parity, and selective single-stage SPARTA parity.
    #[test]
    #[ignore = "requires the published OLMicro weights from agora-server fetch"]
    fn published_checkpoint() -> Result<()> {
        tch::set_num_threads(2);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/olmicro-275m-base");
        let assets = Olmicro.verify_assets(&dir)?;

        // S=1 golden logits check + zero-allocation verify_full digest parity
        let p1 = Olmicro.pipeline(&Split::Balanced { stages: 1 })?;
        let scanned_sha = crate::models::checkpoint::verify_full(
            std::fs::File::open(assets.base_weights_path())?,
            &p1,
        )?;
        assert_eq!(scanned_sha, Olmicro.metadata()?.base_weights_sha256);
        let full = Olmicro.load(
            &assets,
            &p1,
            LoadScope::Full,
            CheckpointSource::Base,
            Device::Cpu,
        )?;
        assert_eq!(full.stages.len(), 1);
        assert_eq!(full.stages[0].store.len(), 192);
        assert_eq!(
            full.stages[0]
                .store
                .trainable_variables()
                .iter()
                .map(Tensor::numel)
                .sum::<usize>(),
            275_493_760
        );
        let ids =
            Tensor::from_slice(&[100257i64, 9906, 11, 1917, 0, 1234, 42, 100257]).view([1, 8]);
        let logits = tch::no_grad(|| full.stages[0].module.logits(&ids))?;
        assert_eq!(
            Vec::<i64>::try_from(logits.argmax(-1, false).view([-1]))?,
            [2, 11, 358, 2268, 358, 279, 374, 791]
        );
        let scores = Tensor::from_slice(&[
            5.226102f32,
            1.1697282,
            -2.5450513,
            -2.4814684,
            0.24915561,
            -2.7763588,
            1.0970376,
            6.641609,
        ]);
        assert!(
            logits
                .get(0)
                .select(1, 42)
                .to_kind(Kind::Float)
                .allclose(&scores, 0.02, 0.08, false)
        );

        // S=2 parity check: eval loss + backward gradients + selective stage-1 SPARTA fingerprint
        let p2 = Olmicro.pipeline(&Split::Balanced { stages: 2 })?;
        let split = Olmicro.load(
            &assets,
            &p2,
            LoadScope::Full,
            CheckpointSource::Base,
            Device::Cpu,
        )?;
        let targets = Tensor::from_slice(&[9906i64, 11, 1917, 0, 1234, 42, 100257, 2]).view([1, 8]);
        let full_refs = [&full.stages[0].module];
        let split_refs = [&split.stages[0].module, &split.stages[1].module];
        let loss1 = evaluate_pipeline(&full_refs, &ids, &targets, NonZeroU32::new(4).unwrap())?;
        let loss2 = evaluate_pipeline(&split_refs, &ids, &targets, NonZeroU32::new(4).unwrap())?;
        assert!(loss1.f_allclose(&loss2, 1e-4, 1e-5, false)?);

        let opts = LossOptions {
            chunk_tokens: NonZeroU32::new(4).unwrap(),
            normalization_tokens: NonZeroU64::new(8).unwrap(),
        };
        let b1 = backward_pipeline(&full_refs, &ids, &targets, opts)?;
        let b2 = backward_pipeline(&split_refs, &ids, &targets, opts)?;
        assert!(b1.f_allclose(&b2, 1e-4, 1e-5, false)?);
        let full_vars = full.stages[0].store.variables();
        let mut checked_grads = 0usize;
        for stage in &split.stages {
            for (name, param) in stage.store.variables() {
                let g1 = full_vars[&name].grad();
                let g2 = param.grad();
                assert!(g1.defined() && g2.defined(), "missing grad for {name}");
                assert!(
                    g2.f_allclose(&g1, 1e-4, 1e-5, false)?,
                    "S=1 vs S=2 gradient mismatch for {name}"
                );
                checked_grads += 1;
            }
        }
        assert_eq!(checked_grads, 192);

        // Selective single-stage load of Stage 1 only -> exact SPARTA layout parity!
        let partial1 = Olmicro.load(
            &assets,
            &p2,
            LoadScope::Stage(1),
            CheckpointSource::Base,
            Device::Cpu,
        )?;
        assert_eq!(partial1.stages.len(), 1);
        assert_eq!(partial1.stages[0].id, 1);
        assert_eq!(partial1.stages[0].store.len(), 96);
        assert_eq!(
            partial1.source.full_source_sha256,
            split.source.full_source_sha256
        );
        let sparta_full_s1 = Sparta::new(&split.stages[1].store, DEFAULT_PARTITION_SEED)?;
        let sparta_part_s1 = Sparta::new(&partial1.stages[0].store, DEFAULT_PARTITION_SEED)?;
        assert_eq!(
            sparta_full_s1.layout_fingerprint(),
            sparta_part_s1.layout_fingerprint()
        );
        assert_eq!(sparta_full_s1.partition_len(1), 6_887_354);
        assert_eq!(sparta_part_s1.partition_len(1), 6_887_354);
        Ok(())
    }
}
