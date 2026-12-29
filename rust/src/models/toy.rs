//! Independent test-only causal language model proving the training, owner,
//! SPARTA, checkpoint, boundary, and data pipelines have zero OLMicro coupling.

use std::{
    fs,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use anyhow::{Result, bail};
use sha2::{Digest as _, Sha256};
use tch::{Device, Kind, Tensor, nn};

use super::{
    checkpoint::{CheckpointSource, StageStoreRef, save_atomic},
    pipeline::{BlockSchema, ParamSpec, PipelineSpec},
    spec::{
        Digest, LoadScope, ModelMetadata, ModelSpec, Split, StageId, TokenSpec, VerifiedAssets,
    },
    stage::{ForwardMode, StageContext, StageInput, StageModule},
};

/// Toy model vocabulary size (intentionally distinct from OLMicro's 100,352).
pub const TOY_VOCAB: u32 = 17;
/// Toy model EOS token ID (intentionally distinct from OLMicro's 100,257).
pub const TOY_EOS: u32 = 3;
/// Toy model EOS string.
pub const TOY_EOS_TOKEN: &str = "<eos>";
/// Toy model hidden dimension.
pub const TOY_WIDTH: i64 = 8;
/// Toy model block count.
pub const TOY_BLOCKS: usize = 3;
/// Toy model maximum sequence length.
pub const TOY_CONTEXT: u32 = 32;

/// Concrete [`ModelSpec`] for a tiny 3-block residual tanh language model.
#[derive(Clone, Debug)]
pub struct ToyCausalLm {
    config_sha256: Digest,
    tokenizer_sha256: Digest,
    base_weights_sha256: Digest,
    built_stages: Arc<AtomicUsize>,
}

impl ToyCausalLm {
    /// Creates a temporary model directory with verified config, tokenizer, and
    /// deterministic asymmetric FP32 base weights, returning `(spec, assets)`.
    pub fn create_fixture(dir: &Path) -> Result<(Self, VerifiedAssets)> {
        fs::create_dir_all(dir)?;

        let config_bytes = br#"{"family":"toy-lm","vocab":17,"width":8,"blocks":3}"#;
        fs::write(dir.join("config.json"), config_bytes)?;
        let config_sha256: Digest = Sha256::digest(config_bytes).into();

        // Build a tiny BPE tokenizer with distinct EOS=3 ("<eos>") and vocab=17.
        let tok_json = r#"{"version":"2.0","added_tokens":[],"normalizer":null,"piece_normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"padding":null,"model":{"type":"BPE","byte_level":false,"merges":[],"vocab":{"a":0,"b":1,"c":2,"<eos>":3,"d":4,"e":5,"f":6,"g":7,"h":8,"i":9,"j":10,"k":11,"l":12,"m":13,"n":14,"o":15," ":16}}}"#;
        let _parsed = tokenizers::from_json(tok_json).map_err(anyhow::Error::from_boxed)?;
        fs::write(dir.join("tokenizer.json"), tok_json.as_bytes())?;
        let tokenizer_sha256: Digest = Sha256::digest(tok_json.as_bytes()).into();

        // Construct deterministic asymmetric weights and save canonical model.safetensors.
        let mut spec = Self {
            config_sha256,
            tokenizer_sha256,
            base_weights_sha256: [0; 32],
            built_stages: Arc::new(AtomicUsize::new(0)),
        };
        let pipeline = spec.pipeline(&Split::Balanced { stages: 1 })?;
        let store = nn::VarStore::new(Device::Cpu);
        let ctx = Arc::new(StageContext {
            descriptor: pipeline.stage(0)?.clone(),
            stage_count: 1,
            device: Device::Cpu,
            tokens: spec.token_spec(),
            pipeline_digest: pipeline.digest(),
        });
        let _stage = spec.build_stage(&store.root(), ctx)?;
        {
            let _ng = tch::no_grad_guard();
            let mut vars: Vec<_> = store.variables().into_iter().collect();
            vars.sort_by(|a, b| a.0.cmp(&b.0));
            for (idx, (_, mut t)) in vars.into_iter().enumerate() {
                let n = t.numel();
                let vals: Vec<f32> = (0..n)
                    .map(|j| {
                        let raw = ((idx * 31 + j * 17) % 97) as f32 - 48.0;
                        raw * 0.015
                    })
                    .collect();
                let src = Tensor::from_slice(&vals).view_as(&t);
                t.copy_(&src);
            }
        }
        let saved = save_atomic(
            &spec,
            &pipeline,
            LoadScope::Full,
            &[StageStoreRef {
                id: 0,
                store: &store,
            }],
            dir,
            "base",
        )?;
        let base_path = dir.join("model.safetensors");
        fs::rename(&saved, &base_path)?;
        spec.base_weights_sha256 = Sha256::digest(fs::read(&base_path)?).into();
        spec.built_stages.store(0, Ordering::SeqCst);

        let assets = spec.verify_assets(dir)?;
        Ok((spec, assets))
    }

    /// Reopens an existing Toy fixture directory without rewriting any files.
    pub fn open_fixture(dir: &Path) -> Result<(Self, VerifiedAssets)> {
        let config_bytes = fs::read(dir.join("config.json"))?;
        let tok_bytes = fs::read(dir.join("tokenizer.json"))?;
        let base_bytes = fs::read(dir.join("model.safetensors"))?;
        let spec = Self {
            config_sha256: Sha256::digest(&config_bytes).into(),
            tokenizer_sha256: Sha256::digest(&tok_bytes).into(),
            base_weights_sha256: Sha256::digest(&base_bytes).into(),
            built_stages: Arc::new(AtomicUsize::new(0)),
        };
        let assets = spec.verify_assets(dir)?;
        Ok((spec, assets))
    }

    /// Number of stages built through [`ModelSpec::build_stage`] since creation/reset.
    pub fn built_stage_count(&self) -> usize {
        self.built_stages.load(Ordering::SeqCst)
    }

    /// Resets the build counter for selective-load assertions.
    pub fn reset_build_count(&self) {
        self.built_stages.store(0, Ordering::SeqCst);
    }

    fn token_spec(&self) -> TokenSpec {
        TokenSpec {
            eos_id: TOY_EOS,
            eos_token: TOY_EOS_TOKEN,
            vocab_size: TOY_VOCAB,
            max_context: TOY_CONTEXT,
        }
    }
}

struct ToyBlock {
    w: Tensor,
    b: Tensor,
}

/// Concrete [`StageModule`] for [`ToyCausalLm`].
pub struct ToyStage {
    context: Arc<StageContext>,
    embed: Option<Tensor>,
    blocks: Vec<ToyBlock>,
    head: Option<Tensor>,
}

impl PipelineSpec for ToyCausalLm {
    fn block_schema(&self) -> Result<Vec<BlockSchema>> {
        let mut out = Vec::with_capacity(TOY_BLOCKS);
        for i in 0..TOY_BLOCKS {
            let mut params = Vec::new();
            if i == 0 {
                params.push(ParamSpec::new(
                    "toy.embed.weight",
                    [i64::from(TOY_VOCAB), TOY_WIDTH],
                ));
            }
            params.push(ParamSpec::new(
                format!("toy.blocks.{i}.weight"),
                [TOY_WIDTH, TOY_WIDTH],
            ));
            params.push(ParamSpec::new(format!("toy.blocks.{i}.bias"), [TOY_WIDTH]));
            if i + 1 == TOY_BLOCKS {
                params.push(ParamSpec::new(
                    "toy.head.weight",
                    [i64::from(TOY_VOCAB), TOY_WIDTH],
                ));
            }
            out.push(BlockSchema {
                parameters: params,
                output_width: TOY_WIDTH as u32,
            });
        }
        Ok(out)
    }
}

impl ModelSpec for ToyCausalLm {
    type Stage = ToyStage;

    fn metadata(&self) -> Result<ModelMetadata> {
        Ok(ModelMetadata {
            family: "toy-lm",
            revision: "toy-v1",
            math_abi: 1,
            tokens: self.token_spec(),
            config_sha256: self.config_sha256,
            tokenizer_sha256: self.tokenizer_sha256,
            base_weights_sha256: self.base_weights_sha256,
        })
    }

    fn verify_assets(&self, dir: &Path) -> Result<VerifiedAssets> {
        let cfg = fs::read(dir.join("config.json"))?;
        let tok_bytes = fs::read(dir.join("tokenizer.json"))?;
        VerifiedAssets::verify_from_bytes(self.metadata()?, dir.to_path_buf(), &cfg, &tok_bytes)
    }

    fn probe_device(&self, device: Device) -> Result<()> {
        let x = Tensor::f_ones([1, 2, TOY_WIDTH], (Kind::Float, device))?;
        let y = x.tanh();
        anyhow::ensure!(y.device() == device, "toy probe device mismatch");
        Ok(())
    }

    fn build_stage(&self, root: &nn::Path<'_>, context: Arc<StageContext>) -> Result<Self::Stage> {
        self.built_stages.fetch_add(1, Ordering::SeqCst);
        let p = root / "toy";
        let is_first = context.descriptor.id == 0;
        let is_last = context.descriptor.id + 1 == context.stage_count;
        let embed =
            is_first.then(|| (&p / "embed").zeros("weight", &[i64::from(TOY_VOCAB), TOY_WIDTH]));
        let blocks = context
            .descriptor
            .blocks
            .clone()
            .map(|i| {
                let bp = &p / "blocks" / i as usize;
                ToyBlock {
                    w: bp.zeros("weight", &[TOY_WIDTH, TOY_WIDTH]),
                    b: bp.zeros("bias", &[TOY_WIDTH]),
                }
            })
            .collect();
        let head =
            is_last.then(|| (&p / "head").zeros("weight", &[i64::from(TOY_VOCAB), TOY_WIDTH]));
        Ok(ToyStage {
            context,
            embed,
            blocks,
            head,
        })
    }

    fn component_groups(
        &self,
        descriptor: &crate::models::pipeline::StageDescriptor,
    ) -> Result<Vec<crate::models::spec::ComponentGroup>> {
        let mut by_name: std::collections::BTreeMap<String, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (idx, param) in descriptor.parameters.iter().enumerate() {
            let group_name = if param.name == "toy.embed.weight" {
                "embeddings".to_owned()
            } else if param.name == "toy.head.weight" {
                "lm_head".to_owned()
            } else if let Some(rest) = param.name.strip_prefix("toy.blocks.")
                && let Some((blk, _)) = rest.split_once('.')
                && blk.parse::<usize>().is_ok()
            {
                format!("block.{blk}.residual")
            } else {
                bail!("unclassified Toy parameter '{}'", param.name);
            };
            by_name.entry(group_name).or_default().push(idx);
        }
        let groups: Vec<crate::models::spec::ComponentGroup> = by_name
            .into_iter()
            .map(
                |(name, parameter_indices)| crate::models::spec::ComponentGroup {
                    name,
                    parameter_indices,
                },
            )
            .collect();
        crate::models::spec::validate_component_groups(descriptor, &groups)?;
        Ok(groups)
    }
}

impl StageModule for ToyStage {
    fn context(&self) -> &Arc<StageContext> {
        &self.context
    }

    fn forward_hidden(&self, input: StageInput, _mode: ForwardMode) -> Result<Tensor> {
        let mut x = match (self.embed.as_ref(), input) {
            (Some(emb), StageInput::Tokens(ids)) => Tensor::embedding(emb, &ids, -1, false, false),
            (None, StageInput::Hidden(h)) => h,
            _ => bail!("ToyStage {} input mismatch", self.stage_id()),
        };
        for b in &self.blocks {
            x = &x + x.linear(&b.w, Some(&b.b)).tanh();
        }
        Ok(x)
    }

    fn project_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let Some(head) = &self.head else {
            bail!("project_logits on non-final ToyStage {}", self.stage_id());
        };
        Ok(hidden.linear(head, None::<&Tensor>))
    }
}

/// Helper to load one stage of [`ToyCausalLm`] for tests.
pub fn load_toy_stage(
    spec: &ToyCausalLm,
    assets: &VerifiedAssets,
    split: &Split,
    stage: StageId,
) -> Result<super::checkpoint::LoadedModel<ToyStage>> {
    let pipeline = spec.pipeline(split)?;
    spec.load(
        assets,
        &pipeline,
        LoadScope::Stage(stage),
        CheckpointSource::Base,
        Device::Cpu,
    )
}

#[cfg(test)]
mod tests {
    use anyhow::Context;
    use std::num::{NonZeroU32, NonZeroU64};

    use super::*;
    use crate::{
        core::{
            Participation, Progress, TrainingConfig,
            optimization::optimizer_sparta_async_nstep::optimize_pipeline,
            server::device::DevicePolicy,
        },
        models::{
            checkpoint::StageStoreRef,
            olmicro::Olmicro,
            pipeline::{Pipeline, evaluate_pipeline},
            stage::LossOptions,
        },
        net::protocol::sentinel::SentinelConfig,
        tch::{
            SnapshotKey, Sparta, WireCodec, WirePrecision,
            boundary::{BoundaryIdentity, FullBoundaryManifest},
        },
    };
    use tch::nn::OptimizerConfig;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn balanced_splits_cover_every_block() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (toy, _) = ToyCausalLm::create_fixture(dir.path())?;
        for stages in 1..=3u16 {
            let p = toy.pipeline(&Split::Balanced { stages })?;
            assert_eq!(p.stage_count(), stages);
            let mut next_block = 0u32;
            for s in p.stages() {
                assert_eq!(s.blocks.start, next_block);
                assert!(!s.blocks.is_empty());
                next_block = s.blocks.end;
            }
            assert_eq!(next_block, TOY_BLOCKS as u32);
        }
        for stages in 1..=10u16 {
            let p = Olmicro.pipeline(&Split::Balanced { stages })?;
            assert_eq!(p.stage_count(), stages);
            let mut next_block = 0u32;
            for s in p.stages() {
                assert_eq!(s.blocks.start, next_block);
                assert!(!s.blocks.is_empty());
                next_block = s.blocks.end;
            }
            assert_eq!(next_block, 10);
        }
        Ok(())
    }

    #[test]
    fn custom_splits_are_canonical() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (toy, _) = ToyCausalLm::create_fixture(dir.path())?;
        let p_bal = toy.pipeline(&Split::Balanced { stages: 3 })?;
        let p_cut = toy.pipeline(&Split::Cuts(vec![1, 2]))?;
        assert_eq!(p_bal.digest(), p_cut.digest());
        assert_eq!(p_bal.stage_layouts(1337)?, p_cut.stage_layouts(1337)?);

        let o_bal = Olmicro.pipeline(&Split::Balanced { stages: 2 })?;
        let o_cut = Olmicro.pipeline(&Split::Cuts(vec![5]))?;
        assert_eq!(o_bal.digest(), o_cut.digest());
        assert_eq!(o_bal.stage_layouts(1337)?, o_cut.stage_layouts(1337)?);
        Ok(())
    }

    #[test]
    fn reject_invalid_pipeline_and_duplicate_params() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (toy, _) = ToyCausalLm::create_fixture(dir.path())?;
        assert!(toy.pipeline(&Split::Balanced { stages: 0 }).is_err());
        assert!(toy.pipeline(&Split::Balanced { stages: 4 }).is_err());
        assert!(toy.pipeline(&Split::Cuts(vec![0])).is_err());
        assert!(toy.pipeline(&Split::Cuts(vec![3])).is_err());
        assert!(toy.pipeline(&Split::Cuts(vec![2, 2])).is_err());
        assert!(toy.pipeline(&Split::Cuts(vec![2, 1])).is_err());

        // Duplicate parameter names across blocks must fail pipeline validation.
        struct DupParamModel;
        impl PipelineSpec for DupParamModel {
            fn block_schema(&self) -> Result<Vec<BlockSchema>> {
                Ok(vec![
                    BlockSchema {
                        parameters: vec![ParamSpec {
                            name: "dup.weight".into(),
                            shape: vec![2, 2],
                        }],
                        output_width: 2,
                    },
                    BlockSchema {
                        parameters: vec![ParamSpec {
                            name: "dup.weight".into(),
                            shape: vec![2, 2],
                        }],
                        output_width: 2,
                    },
                ])
            }
        }
        assert!(
            DupParamModel
                .pipeline(&Split::Balanced { stages: 1 })
                .is_err()
        );
        assert!(
            DupParamModel
                .pipeline(&Split::Balanced { stages: 2 })
                .is_err()
        );
        assert!(
            Pipeline::from_blocks(
                DupParamModel.block_schema()?,
                &Split::Balanced { stages: 2 }
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn toy_forward_backward_cut_grad_and_chunked_loss_parity() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (toy, assets) = ToyCausalLm::create_fixture(dir.path())?;
        let x = Tensor::from_slice(&[1i64, 2, 4, 5, 6, 7, 8, 9, 10, 11]).view([2, 5]);
        let y = Tensor::from_slice(&[2i64, 4, 5, 6, 3, 8, 9, 10, 11, 3]).view([2, 5]);

        let p1 = toy.pipeline(&Split::Balanced { stages: 1 })?;
        let p2 = toy.pipeline(&Split::Balanced { stages: 2 })?;
        let p3 = toy.pipeline(&Split::Balanced { stages: 3 })?;

        let m1 = toy.load(
            &assets,
            &p1,
            LoadScope::Full,
            CheckpointSource::Base,
            Device::Cpu,
        )?;
        let m2 = toy.load(
            &assets,
            &p2,
            LoadScope::Full,
            CheckpointSource::Base,
            Device::Cpu,
        )?;
        let m3 = toy.load(
            &assets,
            &p3,
            LoadScope::Full,
            CheckpointSource::Base,
            Device::Cpu,
        )?;

        // 1. Forward logits parity across S=1, S=2, S=3.
        let logits_1 = tch::no_grad(|| -> Result<Tensor> {
            let out = m1.stages[0]
                .module
                .forward_eval(StageInput::Tokens(x.shallow_clone()))?;
            m1.stages[0].module.project_logits(out.hidden_ref())
        })?;
        for m in [&m2, &m3] {
            let logits = tch::no_grad(|| -> Result<Tensor> {
                let mut out = m.stages[0]
                    .module
                    .forward_eval(StageInput::Tokens(x.shallow_clone()))?;
                for s in &m.stages[1..] {
                    out = s.module.forward_eval(out.next_input()?)?;
                }
                m.stages
                    .last()
                    .unwrap()
                    .module
                    .project_logits(out.hidden_ref())
            })?;
            assert!(logits.allclose(&logits_1, 1e-6, 1e-6, false));
        }

        // 2. Chunked loss parity against dense cross_entropy_for_logits for chunk sizes 1, 3, 256.
        let dense_loss = logits_1
            .view([-1, i64::from(TOY_VOCAB)])
            .cross_entropy_for_logits(&y.view([-1]));
        let dense_val = dense_loss.double_value(&[]);
        for chunk in [1u32, 3, 256] {
            let eval_val = tch::no_grad(|| {
                evaluate_pipeline(
                    &[&m1.stages[0].module],
                    &x,
                    &y,
                    NonZeroU32::new(chunk).unwrap(),
                )
            })?
            .double_value(&[]);
            assert!(
                (eval_val - dense_val).abs() < 1e-6,
                "chunk={chunk} eval={eval_val} dense={dense_val}"
            );
        }

        // 3. Cut gradient parity: compare S=2 stage-1 input grad against unsplit autograd cut.
        let out_cut = m2.stages[0]
            .module
            .forward_stage(StageInput::Tokens(x.shallow_clone()))?;
        let out_tail = m2.stages[1].module.forward_stage(out_cut.next_input()?)?;
        let lb = m2.stages[1].module.backward_chunked_loss(
            out_tail,
            &y,
            LossOptions {
                chunk_tokens: NonZeroU32::new(3).unwrap(),
                normalization_tokens: NonZeroU64::new(y.numel() as u64).unwrap(),
            },
        )?;
        let cut_grad = lb.input_grad.context("stage 1 must return cut gradient")?;
        // Dense reference on m2 stage 1 using the same cut activation.
        let h_ref_in = out_cut.hidden_ref().detach().set_requires_grad(true);
        let h_ref_tail = m2.stages[1].module.forward_hidden(
            StageInput::Hidden(h_ref_in.shallow_clone()),
            ForwardMode::Train,
        )?;
        let ref_logits = m2.stages[1].module.project_logits(&h_ref_tail)?;
        let ref_loss = ref_logits
            .view([-1, i64::from(TOY_VOCAB)])
            .cross_entropy_for_logits(&y.view([-1]));
        ref_loss.backward();
        let ref_cut_grad = h_ref_in.grad();
        assert!(cut_grad.allclose(&ref_cut_grad, 1e-5, 1e-5, false));

        // 4. Full backward + AdamW step parity across S=1, S=2, S=3 (reload fresh stores).
        let mut fresh = Vec::new();
        for p in [&p1, &p2, &p3] {
            let m = toy.load(
                &assets,
                p,
                LoadScope::Full,
                CheckpointSource::Base,
                Device::Cpu,
            )?;
            let opts: Vec<_> = m
                .stages
                .iter()
                .map(|s| nn::AdamW::default().build(&s.store, 1e-3))
                .collect::<std::result::Result<_, _>>()?;
            fresh.push((m, opts));
        }
        let mut losses = Vec::new();
        for (m, opts) in &mut fresh {
            let mods: Vec<_> = m.stages.iter().map(|s| &s.module).collect();
            let mut opt_refs: Vec<_> = opts.iter_mut().collect();
            let l = optimize_pipeline(&mods, &mut opt_refs, &x, &y, 1)?;
            losses.push(l);
        }
        assert!((losses[0] - losses[1]).abs() < 1e-6);
        assert!((losses[0] - losses[2]).abs() < 1e-6);

        let ref_vars = fresh[0].0.stages[0].store.variables();
        for (m, _) in &fresh[1..] {
            let mut count = 0usize;
            for s in &m.stages {
                for (name, tensor) in s.store.variables() {
                    assert!(
                        tensor.allclose(&ref_vars[&name], 1e-5, 1e-5, false),
                        "post-step parameter mismatch for {name}"
                    );
                    count += 1;
                }
            }
            assert_eq!(count, ref_vars.len());
        }

        // 5. Reject invalid stage operations.
        assert!(
            m2.stages[1]
                .module
                .forward_eval(StageInput::Tokens(x.shallow_clone()))
                .is_err()
        );
        assert!(
            m2.stages[0]
                .module
                .forward_eval(StageInput::Hidden(Tensor::zeros(
                    [2, 5, TOY_WIDTH],
                    (Kind::Float, Device::Cpu)
                )))
                .is_err()
        );
        assert!(
            m2.stages[0]
                .module
                .project_logits(&Tensor::zeros(
                    [2, 5, TOY_WIDTH],
                    (Kind::Float, Device::Cpu)
                ))
                .is_err()
        );
        let out0_for_loss = m2.stages[0]
            .module
            .forward_stage(StageInput::Tokens(x.shallow_clone()))?;
        assert!(
            m2.stages[0]
                .module
                .backward_chunked_loss(
                    out0_for_loss,
                    &y,
                    LossOptions {
                        chunk_tokens: NonZeroU32::new(256).unwrap(),
                        normalization_tokens: NonZeroU64::new(y.numel() as u64).unwrap(),
                    },
                )
                .is_err()
        );
        let out0 = m2.stages[0]
            .module
            .forward_stage(StageInput::Tokens(x.shallow_clone()))?;
        assert!(
            m2.stages[0]
                .module
                .backward_from_grad(
                    out0,
                    Tensor::zeros([2, 5, TOY_WIDTH + 1], (Kind::Float, Device::Cpu)),
                )
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn selective_stage_load_and_checkpoint_roundtrips() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (toy, assets) = ToyCausalLm::create_fixture(dir.path())?;
        let p3 = toy.pipeline(&Split::Balanced { stages: 3 })?;
        let p2 = toy.pipeline(&Split::Balanced { stages: 2 })?;
        let p1 = toy.pipeline(&Split::Balanced { stages: 1 })?;

        let full3 = toy.load(
            &assets,
            &p3,
            LoadScope::Full,
            CheckpointSource::Base,
            Device::Cpu,
        )?;

        // Selective stage-only load constructs exactly ONE stage module.
        let before = toy.built_stage_count();
        let only1 = load_toy_stage(&toy, &assets, &Split::Balanced { stages: 3 }, 1)?;
        assert_eq!(toy.built_stage_count() - before, 1);
        assert_eq!(only1.stages.len(), 1);
        assert_eq!(only1.stages[0].id, 1);
        for (name, t) in only1.stages[0].store.variables() {
            assert_eq!(
                Vec::<f32>::try_from(t.view([-1]))?,
                Vec::<f32>::try_from(full3.stages[1].store.variables()[&name].view([-1]))?
            );
        }

        // Cross-split full checkpoint roundtrip: save from S=3 -> reload as S=1, S=2, Stage(0..3).
        let out_dir = dir.path().join("ckpt");
        let stores: Vec<_> = full3
            .stages
            .iter()
            .map(|s| StageStoreRef {
                id: s.id,
                store: &s.store,
            })
            .collect();
        let full_path = toy.save_atomic(&p3, LoadScope::Full, &stores, &out_dir, "full3")?;

        let as_s1 = toy.load(
            &assets,
            &p1,
            LoadScope::Full,
            CheckpointSource::Full(&full_path),
            Device::Cpu,
        )?;
        let as_s2 = toy.load(
            &assets,
            &p2,
            LoadScope::Full,
            CheckpointSource::Full(&full_path),
            Device::Cpu,
        )?;
        let ref_s1 = as_s1.stages[0].store.variables();
        for s in &as_s2.stages {
            for (name, t) in s.store.variables() {
                assert_eq!(
                    Vec::<f32>::try_from(t.view([-1]))?,
                    Vec::<f32>::try_from(ref_s1[&name].view([-1]))?
                );
            }
        }
        for id in 0..3u16 {
            let st = toy.load(
                &assets,
                &p3,
                LoadScope::Stage(id),
                CheckpointSource::Full(&full_path),
                Device::Cpu,
            )?;
            assert_eq!(st.stages.len(), 1);
            for (name, t) in st.stages[0].store.variables() {
                assert_eq!(
                    Vec::<f32>::try_from(t.view([-1]))?,
                    Vec::<f32>::try_from(ref_s1[&name].view([-1]))?
                );
            }
        }

        // Stage-scoped checkpoint roundtrip & wrong-stage/wrong-split rejection.
        let stage1_ref = [StageStoreRef {
            id: 1,
            store: &only1.stages[0].store,
        }];
        let stage1_path =
            toy.save_atomic(&p3, LoadScope::Stage(1), &stage1_ref, &out_dir, "stage1")?;
        let reloaded_s1 = toy.load(
            &assets,
            &p3,
            LoadScope::Stage(1),
            CheckpointSource::Stage {
                stage_id: 1,
                path: &stage1_path,
            },
            Device::Cpu,
        )?;
        assert_eq!(reloaded_s1.stages[0].id, 1);

        // Wrong stage, full scope, or different pipeline must fail.
        assert!(
            toy.load(
                &assets,
                &p3,
                LoadScope::Stage(0),
                CheckpointSource::Stage {
                    stage_id: 1,
                    path: &stage1_path,
                },
                Device::Cpu,
            )
            .is_err()
        );
        assert!(
            toy.load(
                &assets,
                &p3,
                LoadScope::Full,
                CheckpointSource::Full(&stage1_path),
                Device::Cpu,
            )
            .is_err()
        );
        assert!(
            toy.load(
                &assets,
                &p2,
                LoadScope::Stage(1),
                CheckpointSource::Stage {
                    stage_id: 1,
                    path: &stage1_path,
                },
                Device::Cpu,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn stage_sparta_parity_isolation_and_olmicro_round1_mask_goldens() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (toy, assets) = ToyCausalLm::create_fixture(dir.path())?;
        let p2 = toy.pipeline(&Split::Balanced { stages: 2 })?;
        let full = toy.load(
            &assets,
            &p2,
            LoadScope::Full,
            CheckpointSource::Base,
            Device::Cpu,
        )?;
        let partial1 = toy.load(
            &assets,
            &p2,
            LoadScope::Stage(1),
            CheckpointSource::Base,
            Device::Cpu,
        )?;

        // Full stage-1 SPARTA vs Partial stage-1 SPARTA across rounds 1..=41 and two seeds.
        for seed in [1337u64, 9001] {
            let mut s_full = Sparta::new(&full.stages[1].store, seed)?;
            let mut s_part = Sparta::new(&partial1.stages[0].store, seed)?;
            assert_eq!(s_full.layout_fingerprint(), s_part.layout_fingerprint());
            assert_eq!(
                s_full.layout_fingerprint(),
                p2.stage(1)?.layout_fingerprint(seed)?
            );
            for round in 1..=41u64 {
                assert_eq!(s_full.partition_len(round), s_part.partition_len(round));
                let key = SnapshotKey {
                    run: [7; 32],
                    stage: 1,
                    round,
                    group: [8; 16],
                    layout: s_full.layout_fingerprint(),
                    codec: WireCodec::ExpSplitZstd(WirePrecision::Fp24),
                    partition_elems: s_full.partition_len(round),
                    chunk_elems: 524_288,
                };
                assert_eq!(
                    s_full.snapshot(key)?.values(),
                    s_part.snapshot(key)?.values()
                );
            }
        }

        // Independent stage snapshots: mutating stage 1 via SPARTA leaves stage 0 bit-exact.
        let mut sp0 = Sparta::new(&full.stages[0].store, 1337)?;
        let mut sp1 = Sparta::new(&full.stages[1].store, 1337)?;
        let s0_before: Vec<(String, Vec<f32>)> = full.stages[0]
            .store
            .variables()
            .into_iter()
            .map(|(k, v)| (k, Vec::<f32>::try_from(v.view([-1])).unwrap()))
            .collect();
        let k0 = SnapshotKey {
            run: [1; 32],
            stage: 0,
            round: 1,
            group: [2; 16],
            layout: sp0.layout_fingerprint(),
            codec: WireCodec::ExpSplitZstd(WirePrecision::Fp24),
            partition_elems: sp0.partition_len(1),
            chunk_elems: 524_288,
        };
        let k1 = SnapshotKey {
            run: [1; 32],
            stage: 1,
            round: 1,
            group: [3; 16],
            layout: sp1.layout_fingerprint(),
            codec: WireCodec::ExpSplitZstd(WirePrecision::Fp24),
            partition_elems: sp1.partition_len(1),
            chunk_elems: 524_288,
        };
        let _snap0 = sp0.snapshot(k0)?;
        let snap1 = sp1.snapshot(k1)?;
        let shifted = vec![Some(
            snap1.values().iter().map(|v| v + 0.5).collect::<Vec<_>>(),
        )];
        assert_eq!(sp1.apply_chunks(&snap1, k1, &shifted)?, k1.partition_elems);
        for (name, before_vals) in s0_before {
            let after_vals =
                Vec::<f32>::try_from(full.stages[0].store.variables()[&name].view([-1]))?;
            assert_eq!(after_vals, before_vals, "stage 0 parameter {name} mutated");
        }

        // OLMicro S=2 round-1 SPARTA mask golden digests (zero weight file needed: pure PartitionSpec).
        let olmicro_p2 = Olmicro.pipeline(&Split::Balanced { stages: 2 })?;
        let expected_goldens = [
            "6718ec71a5481101d0e37a55d459afcc3c4457f914744317b6a90d8fe7a8575d",
            "14cff1cfb0548f9f4db2130c2b05c1b1ad260e5c1efcf9697b72056db3698849",
        ];
        for (stage_id, expected_hex) in expected_goldens.iter().enumerate() {
            let desc = olmicro_p2.stage(stage_id as StageId)?;
            let entries: Vec<(String, Vec<i64>)> = desc
                .parameters
                .iter()
                .map(|p| (p.name.clone(), p.shape.clone()))
                .collect();
            let digest = crate::tch::stage_round_mask_digest(&entries, 1337, 1)?;
            assert_eq!(hex(&digest), *expected_hex);
        }
        Ok(())
    }

    #[test]
    fn boundary_set_is_transactional() -> Result<()> {
        use crate::tch::boundary::{Boundary, BoundaryReader, BoundaryWriter};

        let dir = tempfile::tempdir()?;
        let (toy, assets) = ToyCausalLm::create_fixture(dir.path())?;
        let p2 = toy.pipeline(&Split::Balanced { stages: 2 })?;
        let mut src = toy.load(
            &assets,
            &p2,
            LoadScope::Full,
            CheckpointSource::Base,
            Device::Cpu,
        )?;
        // Shift source stage 0 weights by +10 so an install is clearly observable.
        {
            let _ng = tch::no_grad_guard();
            for mut t in src.stages[0].store.variables().into_values() {
                let _ = t.f_add_scalar_(10.0)?;
            }
        }
        let identity = BoundaryIdentity {
            run_id: [9; 32],
            model_digest: assets.metadata().base_weights_sha256,
            stage_round: 4,
            param_version: 7,
            partition_seed: 1337,
        };
        let codec = WireCodec::ExpSplitZstd(WirePrecision::Fp32);
        let chunk_elems = 16;
        let full_manifest = FullBoundaryManifest::expected(&p2, &identity, 7, codec, chunk_elems)?;

        // Serialize both stages with BoundaryWriter.
        let mut streams: Vec<Vec<u8>> = Vec::new();
        for s in &mut src.stages {
            let mut sp = Sparta::new(&s.store, identity.partition_seed)?;
            let b = Boundary::new(
                &mut sp,
                identity.run_id,
                s.id,
                identity.model_digest,
                identity.stage_round,
                identity.param_version,
                codec,
                chunk_elems,
            )?;
            let mut buf = Vec::new();
            BoundaryWriter::write_to(&b, &mut buf)?;
            streams.push(buf);
        }

        // Maintain one live destination bundle to verify atomicity on all failure paths.
        let mut live = toy
            .load(
                &assets,
                &p2,
                LoadScope::Full,
                CheckpointSource::Base,
                Device::Cpu,
            )?
            .stages
            .into_iter()
            .map(|s| -> Result<_> {
                let sp = Sparta::new(&s.store, identity.partition_seed)?;
                let opt = nn::AdamW::default().build(&s.store, 1e-3)?;
                Ok(crate::tch::boundary::InstalledStage {
                    stage_id: s.id,
                    store: s.store,
                    module: s.module,
                    sparta: sp,
                    optimizer: opt,
                    stage_round: 0,
                    param_version: 1,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let live_s0_before: Vec<(String, Vec<f32>)> = live[0]
            .store
            .variables()
            .into_iter()
            .map(|(k, v)| (k, Vec::<f32>::try_from(v.view([-1])).unwrap()))
            .collect();

        // 1. Corrupt payload byte on stage 1: read_all aborts before any swap.
        let mut corrupted = streams.clone();
        let last = corrupted[1].len() - 40;
        corrupted[1][last] ^= 0xff;
        assert!(
            BoundaryReader::read_all(&full_manifest, corrupted.iter().map(Vec::as_slice),).is_err()
        );

        // 2. Late installation failure on stage 1 (after stage 0 already installed privately):
        // try_install_all drops stage 0's private replacement and leaves live untouched.
        let set_for_late_fail =
            BoundaryReader::read_all(&full_manifest, streams.iter().map(Vec::as_slice))?;
        let late_err =
            set_for_late_fail.try_install_all(&toy, &p2, Device::Cpu, |stage_id, store| {
                anyhow::ensure!(stage_id != 1, "injected stage-1 optimizer failure");
                Ok(nn::AdamW::default().build(store, 1e-3)?)
            });
        assert!(late_err.is_err());
        for (name, before_vals) in &live_s0_before {
            let after_vals = Vec::<f32>::try_from(live[0].store.variables()[name].view([-1]))?;
            assert_eq!(&after_vals, before_vals);
        }

        // 3. Valid full-set install succeeds and atomically replaces the live bundle.
        let valid_set =
            BoundaryReader::read_all(&full_manifest, streams.iter().map(Vec::as_slice))?;
        assert_eq!(valid_set.owner_version(), 7);
        let replacement = valid_set.try_install_all(&toy, &p2, Device::Cpu, |_, store| {
            Ok(nn::AdamW::default().build(store, 1e-3)?)
        })?;
        live = replacement;
        for (stage_idx, installed) in live.iter().enumerate() {
            for (name, t) in installed.store.variables() {
                assert_eq!(
                    Vec::<f32>::try_from(t.view([-1]))?,
                    Vec::<f32>::try_from(
                        src.stages[stage_idx].store.variables()[&name].view([-1])
                    )?
                );
            }
        }
        Ok(())
    }

    #[test]
    fn review_regressions_p0_p1_p2() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (toy, assets) = ToyCausalLm::create_fixture(dir.path())?;
        let p_cut1 = toy.pipeline(&Split::Cuts(vec![1]))?;
        let p_cut2 = toy.pipeline(&Split::Cuts(vec![2]))?;
        let m_cut1 = toy.load(
            &assets,
            &p_cut1,
            LoadScope::Full,
            CheckpointSource::Base,
            Device::Cpu,
        )?;
        let m_cut2 = toy.load(
            &assets,
            &p_cut2,
            LoadScope::Full,
            CheckpointSource::Base,
            Device::Cpu,
        )?;
        let x = Tensor::from_slice(&[1i64, 2, 4, 5]).view([1, 4]);
        let y = Tensor::from_slice(&[2i64, 4, 5, 3]).view([1, 4]);

        // P0.2: Mismatched pipeline_digest across stages must fail in BOTH executors.
        let mismatched = [&m_cut1.stages[0].module, &m_cut2.stages[1].module];
        assert!(
            crate::models::pipeline::backward_pipeline(
                &mismatched,
                &x,
                &y,
                LossOptions {
                    chunk_tokens: NonZeroU32::new(2).unwrap(),
                    normalization_tokens: NonZeroU64::new(4).unwrap(),
                },
            )
            .is_err()
        );
        assert!(evaluate_pipeline(&mismatched, &x, &y, NonZeroU32::new(2).unwrap()).is_err());

        // P0.1: Incomplete or duplicate optimizer sets must fail without mutating any weights.
        let mut opt0 = nn::AdamW::default().build(&m_cut1.stages[0].store, 1e-2)?;
        let mut opt0_dup = nn::AdamW::default().build(&m_cut1.stages[0].store, 1e-2)?;
        let s0_before: Vec<(String, Vec<f32>)> = m_cut1.stages[0]
            .store
            .variables()
            .into_iter()
            .map(|(k, v)| (k, Vec::<f32>::try_from(v.view([-1])).unwrap()))
            .collect();
        let mods = [&m_cut1.stages[0].module, &m_cut1.stages[1].module];
        assert!(optimize_pipeline(&mods, &mut [&mut opt0], &x, &y, 1).is_err());
        assert!(optimize_pipeline(&mods, &mut [&mut opt0, &mut opt0_dup], &x, &y, 1).is_err());
        for (name, vals) in &s0_before {
            assert_eq!(
                &Vec::<f32>::try_from(m_cut1.stages[0].store.variables()[name].view([-1]))?,
                vals
            );
        }

        // P1.1: Out-of-range targets (-100 and >= vocab) must fail without panicking or stepping!
        let mut opt1 = nn::AdamW::default().build(&m_cut1.stages[1].store, 1e-2)?;
        for bad_y in [
            Tensor::from_slice(&[-100i64, -100, -100, -100]).view([1, 4]),
            Tensor::from_slice(&[1i64, 2, i64::from(TOY_VOCAB), 3]).view([1, 4]),
            Tensor::from_slice(&[-1i64, 2, 4, 3]).view([1, 4]),
        ] {
            assert!(evaluate_pipeline(&mods, &x, &bad_y, NonZeroU32::new(2).unwrap()).is_err());
            assert!(
                crate::models::pipeline::backward_pipeline(
                    &mods,
                    &x,
                    &bad_y,
                    LossOptions {
                        chunk_tokens: NonZeroU32::new(2).unwrap(),
                        normalization_tokens: NonZeroU64::new(4).unwrap(),
                    },
                )
                .is_err()
            );
            assert!(optimize_pipeline(&mods, &mut [&mut opt0, &mut opt1], &x, &bad_y, 1).is_err());
        }
        for (name, vals) in &s0_before {
            assert_eq!(
                &Vec::<f32>::try_from(m_cut1.stages[0].store.variables()[name].view([-1]))?,
                vals
            );
        }

        // P1.5: validate_store rejects requires_grad=true tensor NOT registered as trainable.
        let bogus_store = nn::VarStore::new(Device::Cpu);
        for p in &p_cut1.stage(0)?.parameters {
            let parts: Vec<&str> = p.name.split('.').collect();
            let mut path = bogus_store.root();
            for seg in &parts[..parts.len() - 1] {
                path = &path / *seg;
            }
            let t = path.zeros_no_train(parts.last().unwrap(), &p.shape);
            let _ = t.set_requires_grad(true);
        }
        assert!(
            p_cut1
                .stage(0)?
                .validate_store(&bogus_store, Device::Cpu)
                .is_err()
        );

        // P2.1: Hidden input exceeding max_context and undefined gradient return Err (no panic).
        let over_ctx = Tensor::zeros(
            [1, i64::from(TOY_CONTEXT) + 1, TOY_WIDTH],
            (Kind::Float, Device::Cpu),
        );
        assert!(
            m_cut1.stages[1]
                .module
                .forward_eval(StageInput::Hidden(over_ctx))
                .is_err()
        );
        let out0 = m_cut1.stages[0]
            .module
            .forward_stage(StageInput::Tokens(x.shallow_clone()))?;
        assert!(
            m_cut1.stages[0]
                .module
                .backward_from_grad(out0, Tensor::new())
                .is_err()
        );
        Ok(())
    }

    #[tokio::test]
    async fn toy_owner_end_to_end() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let model_dir = dir.path().join("toy-model");
        let (toy, assets) = ToyCausalLm::create_fixture(&model_dir)?;

        // Write a tiny 100-row Parquet corpus using the toy alphabet ('a'..'o', space).
        let parquet_path = dir.path().join("corpus.parquet");
        {
            use parquet::{
                basic::{Compression, LogicalType, Repetition, Type as Physical},
                data_type::ByteArray,
                file::{properties::WriterProperties, writer::SerializedFileWriter},
                schema::types::Type,
            };
            let schema = Arc::new(
                Type::group_type_builder("corpus")
                    .with_fields(vec![Arc::new(
                        Type::primitive_type_builder("text", Physical::BYTE_ARRAY)
                            .with_repetition(Repetition::REQUIRED)
                            .with_logical_type(Some(LogicalType::String))
                            .build()?,
                    )])
                    .build()?,
            );
            let props = Arc::new(
                WriterProperties::builder()
                    .set_compression(Compression::UNCOMPRESSED)
                    .build(),
            );
            let mut writer =
                SerializedFileWriter::new(fs::File::create(&parquet_path)?, schema, props)?;
            let mut rg = writer.next_row_group()?;
            if let Some(mut col) = rg.next_column()? {
                let rows: Vec<ByteArray> = (0..100)
                    .map(|i| {
                        let s = if i % 2 == 0 {
                            "abcdefg hijklmno"
                        } else {
                            "fedcba onmlkjih"
                        };
                        ByteArray::from(s)
                    })
                    .collect();
                col.typed::<parquet::data_type::ByteArrayType>()
                    .write_batch(&rows, None, None)?;
                col.close()?;
            }
            rg.close()?;
            writer.close()?;
        }

        let out_dir = dir.path().join("out");
        let cfg = TrainingConfig {
            device: DevicePolicy::Cpu,
            bandwidth_mbps: 0.0,
            startup_timeout: std::time::Duration::from_secs(30),
            model_dir: model_dir.clone(),
            weights: None,
            split: Split::Balanced { stages: 2 },
            participation: Participation::Solo,
            internet: false,
            relay: None,
            serve_relay: None,
            leave_at: None,
            data: parquet_path.clone(),
            out: out_dir.clone(),
            steps: 2,
            sync_every: 1,
            batch: 2,
            context: 4,
            threads: 2,
            lr: 1e-3,
            timeout: std::time::Duration::from_secs(30),
            wire_precision: WirePrecision::Fp24,
            partition_seed: 1337,
            sentinel: SentinelConfig::default(),
        };

        let events = std::sync::Mutex::new(Vec::new());
        cfg.run(toy.clone(), |ev| events.lock().unwrap().push(ev))
            .await?;
        let events = events.into_inner().unwrap();

        let started_stages = events.iter().find_map(|e| match e {
            Progress::Started { stages, .. } => Some(*stages),
            _ => None,
        });
        assert_eq!(started_stages, Some(2));

        let final_val = events
            .iter()
            .find_map(|e| match e {
                Progress::Report {
                    final_report: true,
                    validation_loss,
                    step,
                    ..
                } => {
                    assert_eq!(*step, 2);
                    Some(*validation_loss)
                }
                _ => None,
            })
            .expect("final report missing");

        let saved_path = events
            .iter()
            .find_map(|e| match e {
                Progress::Saved(path, _) => Some(path.clone()),
                _ => None,
            })
            .expect("saved checkpoint missing");
        assert!(saved_path.is_file());

        // Reload the saved S=2 checkpoint as S=1 and verify validation loss matches.
        let p1 = toy.pipeline(&Split::Balanced { stages: 1 })?;
        let reloaded = toy.load(
            &assets,
            &p1,
            LoadScope::Full,
            CheckpointSource::Full(&saved_path),
            Device::Cpu,
        )?;
        let corpus = crate::data::Corpus::open(&parquet_path, assets.tokenizer())?;
        let windows = corpus.validation_batches(2, 4, 4)?;
        let chunk = NonZeroU32::new(256).unwrap();
        let reloaded_val = tch::no_grad(|| -> Result<f64> {
            let losses: Vec<_> = windows
                .iter()
                .map(|w| {
                    let (x, y) = w.to_device(Device::Cpu)?;
                    evaluate_pipeline(&[&reloaded.stages[0].module], &x, &y, chunk)
                })
                .collect::<Result<_>>()?;
            Ok(Tensor::stack(&losses, 0)
                .mean(Kind::Float)
                .double_value(&[]))
        })?;
        assert!((reloaded_val - final_val).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn incremental_freeze_first_preimage_matches_oracle_across_repeated_applies() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (toy, assets) = ToyCausalLm::create_fixture(dir.path())?;
        let p2 = toy.pipeline(&Split::Balanced { stages: 2 })?;
        let loaded = toy.load(
            &assets,
            &p2,
            LoadScope::Full,
            CheckpointSource::Base,
            Device::Cpu,
        )?;
        let mut sparta = Sparta::new(&loaded.stages[0].store, 1337)?;
        let total = sparta.total_elems();

        // Synchronous ground-truth oracle before any concurrent mutations.
        let mut oracle = vec![0.0f32; total];
        sparta.read_canonical_slice(0, &mut oracle)?;

        // Simulate an in-progress incremental freeze at cursor = total / 3.
        let cursor = total / 3;
        let mut frozen = vec![0.0f32; total];
        let mut bits = vec![0u64; total.div_ceil(64)];
        sparta.read_canonical_slice(0, &mut frozen[..cursor])?;

        // Mutate the SAME round-1 selector TWICE with different replacement values while
        // preserving first preimages before each apply (P1.10, P1.18).
        for (attempt, fill_val) in [(1u8, 42.0f32), (2u8, -99.0f32)] {
            let key = SnapshotKey {
                run: [1; 32],
                stage: 0,
                round: 1,
                group: [attempt; 16],
                layout: sparta.layout_fingerprint(),
                codec: WireCodec::Raw(WirePrecision::Fp32),
                partition_elems: sparta.partition_len(1),
                chunk_elems: 524_288,
            };
            let snap = sparta.snapshot_receive_only(key)?;
            sparta.preserve_preimages_for_freeze(&snap, &mut frozen, cursor, &mut bits)?;
            let means = vec![Some(vec![fill_val; sparta.partition_len(1)])];
            sparta.apply_chunks_with(&snap, key, &means, crate::tch::ApplyKind::ReplaceSelected)?;
        }

        // Complete the remaining prefix copy skipping already-preserved first-preimage bits.
        let mut tail = vec![0.0f32; total - cursor];
        sparta.read_canonical_slice(cursor, &mut tail)?;
        for (offset, &v) in tail.iter().enumerate() {
            let global = cursor + offset;
            if bits[global / 64] & (1u64 << (global % 64)) == 0 {
                frozen[global] = v;
            }
        }
        // Frozen image must be BIT-EXACT identical to the pre-mutation oracle!
        assert_eq!(
            frozen.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            oracle.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "first-preimage freeze diverged from synchronous oracle after repeated applies"
        );
        // Meanwhile live weights genuinely reflect the second replacement (-99.0).
        let mut live = vec![0.0f32; total];
        sparta.read_canonical_slice(0, &mut live)?;
        assert!(live.contains(&-99.0));
        Ok(())
    }

    /// Scenario: Resolve `ModelSpec::component_groups` on both `ToyCausalLm` and `Olmicro`
    /// across S=1, balanced multi-stage, and explicit-cut stage layouts.
    /// Guarantees: Every canonical parameter is covered exactly once with deterministic names
    /// (`embeddings`, `block.*.deltanet`/`attention`/`mlp`/`norms`/`residual`, `lm_head`), and
    /// pipeline/layout digests are unchanged.
    #[test]
    fn component_groups_cover_all_parameters_for_toy_and_olmicro() -> Result<()> {
        use crate::models::olmicro::Olmicro;

        let td = tempfile::tempdir()?;
        let (toy, _) = ToyCausalLm::create_fixture(td.path())?;
        for split in [
            Split::Balanced { stages: 1 },
            Split::Balanced { stages: 2 },
            Split::Cuts(vec![1, 2]),
        ] {
            let pipe = toy.pipeline(&split)?;
            for s in 0..pipe.stage_count() {
                let desc = pipe.stage(s)?;
                let groups = toy.component_groups(desc)?;
                crate::models::spec::validate_component_groups(desc, &groups)?;
            }
        }
        for split in [
            Split::Balanced { stages: 1 },
            Split::Balanced { stages: 2 },
            Split::Cuts(vec![3, 7]),
        ] {
            let pipe = Olmicro.pipeline(&split)?;
            for s in 0..pipe.stage_count() {
                let desc = pipe.stage(s)?;
                let groups = Olmicro.component_groups(desc)?;
                crate::models::spec::validate_component_groups(desc, &groups)?;
                if s == 0 {
                    assert!(groups.iter().any(|g| g.name == "embeddings"));
                    assert!(groups.iter().any(|g| g.name == "block.0.deltanet"));
                }
                if s + 1 == pipe.stage_count() {
                    assert!(groups.iter().any(|g| g.name == "lm_head"));
                    assert!(groups.iter().any(|g| g.name == "block.9.attention"));
                }
            }
        }
        Ok(())
    }
}
