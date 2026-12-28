//! Pipeline stage module for OLMicro registering canonical Hugging Face tensor names.

use std::sync::Arc;

use anyhow::{Result, bail, ensure};
use tch::{Tensor, nn};

use super::{
    arguments::{DIM, PAD, VOCAB},
    components::{Block, norm, scale},
};
use crate::models::{
    loss::DEFAULT_LOSS_CHUNK_TOKENS,
    stage::{ForwardMode, StageContext, StageInput, StageModule},
};

/// Default token chunk size for memory-bounded cross-entropy over the 100,352-token vocabulary.
pub const LOSS_CHUNK_TOKENS: i64 = DEFAULT_LOSS_CHUNK_TOKENS as i64;

struct InputEmbedding {
    embedding: Tensor,
    norm: Tensor,
}

struct OutputHead {
    norm: Tensor,
    projection: Tensor,
}

/// One contiguous pipeline stage of OLMicro 275M (`S = 1..=10`).
///
/// Stage `0` owns `model.embed_tokens.weight` and `model.embed_norm.weight`;
/// each local block registers under its global `model.layers.{i}.*` path; and
/// the final stage `S - 1` owns `model.norm.weight` and `lm_head.weight`.
pub struct OlmicroStage {
    context: Arc<StageContext>,
    input: Option<InputEmbedding>,
    layers: Vec<Block>,
    output: Option<OutputHead>,
}

impl OlmicroStage {
    /// Registers only this stage's canonical parameters on `root`.
    pub(crate) fn new(root: &nn::Path<'_>, context: Arc<StageContext>) -> Result<Self> {
        let p = root / "model";
        let is_first = context.descriptor.id == 0;
        let is_last = context.descriptor.id + 1 == context.stage_count;

        let input = if is_first {
            Some(InputEmbedding {
                embedding: (&p / "embed_tokens").zeros("weight", &[VOCAB, DIM]),
                norm: scale(&p, "embed_norm", DIM),
            })
        } else {
            None
        };

        let layers = context
            .descriptor
            .blocks
            .clone()
            .map(|i| Block::new(&p / "layers" / i as usize, i as usize))
            .collect();

        let output = if is_last {
            Some(OutputHead {
                norm: scale(&p, "norm", DIM),
                projection: (root / "lm_head").zeros("weight", &[VOCAB, DIM]),
            })
        } else {
            None
        };

        Ok(Self {
            context,
            input,
            layers,
            output,
        })
    }

    /// Computes full causal logits `[B, T, 100352]` for a single-stage (`S = 1`) model.
    ///
    /// Intended for small evaluation/golden-logit fixtures; training uses chunked loss.
    pub fn logits(&self, ids: &Tensor) -> Result<Tensor> {
        ensure!(
            self.is_first() && self.is_last(),
            "logits() requires a full single-stage OlmicroStage"
        );
        let h = self.forward_hidden(StageInput::Tokens(ids.shallow_clone()), ForwardMode::Eval)?;
        self.project_logits(&h)
    }
}

impl StageModule for OlmicroStage {
    fn context(&self) -> &Arc<StageContext> {
        &self.context
    }

    fn forward_hidden(&self, input: StageInput, _mode: ForwardMode) -> Result<Tensor> {
        let mut x = match (self.input.as_ref(), input) {
            (Some(emb), StageInput::Tokens(ids)) => {
                let embeddings = Tensor::embedding(&emb.embedding, &ids, PAD, false, false)
                    * (DIM as f64).sqrt();
                norm(&embeddings, &emb.norm)
            }
            (None, StageInput::Hidden(hidden)) => hidden,
            _ => bail!(
                "OlmicroStage {} received mismatched input variant",
                self.stage_id()
            ),
        };
        for layer in &self.layers {
            x = layer.forward(&x);
        }
        if let Some(out) = &self.output {
            x = norm(&x, &out.norm);
        }
        Ok(x)
    }

    fn project_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let Some(out) = &self.output else {
            bail!(
                "project_logits called on non-final OlmicroStage {}",
                self.stage_id()
            );
        };
        Ok(hidden.linear(&out.projection, None::<&Tensor>))
    }
}
