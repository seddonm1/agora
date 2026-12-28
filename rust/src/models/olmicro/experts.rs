//! Register the input, decoder stack and language model head under the
//! original Hugging Face tensor names.
use super::{
    arguments::*,
    components::{Block, norm, scale},
};
use anyhow::{Result, ensure};
use tch::{Kind, Reduction, Tensor, nn};

/// Default token chunk size for memory-bounded cross-entropy over the 100,352-token vocabulary.
pub const LOSS_CHUNK_TOKENS: i64 = 256;

/// The complete 275,493,760-parameter causal language model.
///
/// Use [`Olmicro::load`] to load weights into an FP32 master `VarStore`
/// before evaluation or training.
pub struct Olmicro {
    embedding: Tensor,
    embed_norm: Tensor,
    layers: Vec<Block>,
    final_norm: Tensor,
    head: Tensor,
}

impl Olmicro {
    /// Allocates the checkpoint layout. The initial zeros are placeholders
    /// and must be replaced before this model is used.
    pub(crate) fn new(root: &nn::Path<'_>) -> Self {
        let p = root / "model";
        Self {
            embedding: (&p / "embed_tokens").zeros("weight", &[VOCAB, DIM]),
            embed_norm: scale(&p, "embed_norm", DIM),
            layers: (0..LAYERS)
                .map(|i| Block::new(&p / "layers" / i, i))
                .collect(),
            final_norm: scale(&p, "norm", DIM),
            head: (root / "lm_head").zeros("weight", &[VOCAB, DIM]),
        }
    }

    /// Computes final normalized hidden states of shape `[batch, time, 640]`.
    pub fn hidden(&self, ids: &Tensor) -> Tensor {
        let embeddings =
            Tensor::embedding(&self.embedding, ids, PAD, false, false) * (DIM as f64).sqrt();
        let mut x = norm(&embeddings, &self.embed_norm);
        for layer in &self.layers {
            x = layer.forward(&x);
        }
        norm(&x, &self.final_norm)
    }

    /// Compares a detached boundary after global layer four against the
    /// derivative of the uncut network, keeping the parameter values frozen.
    #[cfg(feature = "test-hooks")]
    pub fn verify_layer_four_cut(&self, ids: &Tensor, targets: &Tensor) -> Result<()> {
        let embeddings = tch::no_grad(|| {
            Tensor::embedding(&self.embedding, ids, PAD, false, false) * (DIM as f64).sqrt()
        })
        .set_requires_grad(true);
        let (first, last) = self.layers.split_at(5);
        let mut cut = norm(&embeddings, &self.embed_norm);
        for block in first {
            cut = block.forward(&cut);
        }
        let tail = |boundary: &Tensor| {
            let mut x = boundary.shallow_clone();
            for block in last {
                x = block.forward(&x);
            }
            norm(&x, &self.final_norm).reshape([-1, DIM])
        };
        let summed = |h: &Tensor| {
            chunked_head_backward(h, &self.head.detach(), targets, LOSS_CHUNK_TOKENS, 1.)
        };
        let h = tail(&cut);
        let dense = summed(&h)?;
        let uncut = Tensor::f_run_backward(
            &[(&h * dense.grad_h).sum(Kind::Float)],
            &[&embeddings, &cut],
            true,
            false,
        )?;
        let leaf = cut.detach().set_requires_grad(true);
        let split_h = tail(&leaf);
        let split = summed(&split_h)?;
        let dz = Tensor::f_run_backward(
            &[(&split_h * split.grad_h).sum(Kind::Float)],
            &[&leaf],
            false,
            false,
        )?;
        let dx = Tensor::f_run_backward(
            &[(&cut * &dz[0]).sum(Kind::Float)],
            &[&embeddings],
            false,
            false,
        )?;
        for (a, b) in [
            (&dense.loss_sum, &split.loss_sum),
            (&h, &split_h),
            (&uncut[0], &dx[0]),
            (&uncut[1], &dz[0]),
        ] {
            ensure!(
                a.f_allclose(b, 1e-3, 1e-4, false)?,
                "split derivative mismatch"
            );
        }
        Ok(())
    }

    /// Returns causal scores of shape `[batch, time, 100352]`.
    ///
    /// # Panics
    ///
    /// Expects a nonempty two-dimensional integer tensor of valid token
    /// IDs. Padding masks and cached past states are unsupported.
    pub fn logits(&self, ids: &Tensor) -> Tensor {
        self.hidden(ids).linear(&self.head, None::<&Tensor>)
    }

    /// Computes the mean FP32 cross-entropy loss in bounded token chunks.
    ///
    /// Intended for `no_grad` evaluation or small batches; for training steps
    /// that must free per-chunk logits graphs during backpropagation, use
    /// [`backward_chunked_loss`](Self::backward_chunked_loss).
    pub fn loss(&self, ids: &Tensor, targets: &Tensor) -> Tensor {
        let h = self.hidden(ids).reshape([-1, DIM]);
        let flat_targets = targets.reshape([-1]);
        let total = h.size()[0];
        let mut sum = Tensor::zeros([], (Kind::Float, h.device()));
        for start in (0..total).step_by(LOSS_CHUNK_TOKENS as usize) {
            let len = (total - start).min(LOSS_CHUNK_TOKENS);
            let logits = h
                .narrow(0, start, len)
                .linear(&self.head, None::<&Tensor>)
                .to_kind(Kind::Float);
            let t = flat_targets.narrow(0, start, len);
            sum += logits.cross_entropy_loss::<Tensor>(&t, None, Reduction::Sum, -100, 0.0);
        }
        sum / (total as f64)
    }

    /// Runs forward and backward using chunked FP32 cross-entropy, releasing
    /// each chunk's `[chunk_tokens, 100352]` logits autograd buffer immediately.
    ///
    /// Accumulates gradients into all trainable parameters (including `lm_head`
    /// and the transformer backbone) and returns the scalar mean FP32 loss.
    ///
    /// The optimizer validates loss and gradients together before stepping.
    pub fn backward_chunked_loss(
        &self,
        ids: &Tensor,
        targets: &Tensor,
        chunk_tokens: i64,
    ) -> Result<Tensor> {
        let h = self.hidden(ids).reshape([-1, DIM]);
        let total = h.size()[0] as f64;
        let result = chunked_head_backward(&h, &self.head, targets, chunk_tokens, 1. / total)?;
        (h * result.grad_h).sum(Kind::Float).f_backward()?;
        Ok(result.loss_sum / total)
    }
}

/// Device-resident loss sum and derivative at a flattened hidden boundary.
pub struct HeadBackward {
    /// Unscaled sum of cross entropies.
    pub loss_sum: Tensor,
    /// Number of unpadded targets.
    pub valid_tokens: i64,
    /// Derivative including the requested scaling.
    pub grad_h: Tensor,
}
/// Backpropagates one independent logits graph at a time, accumulating head gradients.
/// Use scale one for summed derivatives or reciprocal token count for a mean.
pub fn chunked_head_backward(
    h: &Tensor,
    head: &Tensor,
    targets: &Tensor,
    chunk_tokens: i64,
    scale: f64,
) -> Result<HeadBackward> {
    let total = h.size2()?.0;
    let targets = targets.reshape([-1]);
    ensure!(
        chunk_tokens > 0 && scale.is_finite() && total > 0 && targets.size()[0] == total,
        "invalid head inputs"
    );
    let grad_h = h.detach().empty_like();
    let mut loss_sum = Tensor::zeros([], (Kind::Float, h.device()));
    for start in (0..total).step_by(chunk_tokens as usize) {
        let len = chunk_tokens.min(total - start);
        let leaf = h.narrow(0, start, len).detach().set_requires_grad(true);
        let logits = leaf.f_linear(head, None::<&Tensor>)?.to_kind(Kind::Float);
        let sum = logits.f_cross_entropy_loss::<Tensor>(
            &targets.narrow(0, start, len),
            None,
            Reduction::Sum,
            -100,
            0.,
        )?;
        loss_sum += sum.detach();
        (sum * scale).f_backward()?;
        tch::no_grad(|| grad_h.narrow(0, start, len).f_copy_(&leaf.grad()))?;
    }
    Ok(HeadBackward {
        loss_sum,
        valid_tokens: total,
        grad_h,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Device;
    #[test]
    fn chunked_loss_backward_matches_full_cross_entropy() -> Result<()> {
        tch::set_num_threads(1);
        for scale in [0.2, 1.] {
            let opts = (Kind::Float, Device::Cpu);
            let x = Tensor::randn([5, 8], opts);
            let body = Tensor::randn([8, 8], opts).set_requires_grad(true);
            let head = Tensor::randn([17, 8], opts).set_requires_grad(true);
            let t = Tensor::from_slice(&[0i64, 3, 16, 7, 2]);
            let h = x.matmul(&body);
            let loss = h
                .linear(&head, None::<&Tensor>)
                .cross_entropy_loss::<Tensor>(&t, None, Reduction::Sum, -100, 0.);
            let grads = Tensor::run_backward(&[&loss * scale], &[&body, &head, &h], false, false);
            let h = x.matmul(&body);
            let r = chunked_head_backward(&h, &head, &t, 2, scale)?;
            assert_eq!(r.valid_tokens, 5);
            assert!(loss.allclose(&r.loss_sum, 1e-5, 1e-6, false));
            (&h * &r.grad_h).sum(Kind::Float).backward();
            for (a, b) in grads.iter().zip([body.grad(), head.grad(), r.grad_h]) {
                assert!(a.allclose(&b, 1e-5, 1e-6, false));
            }
        }
        Ok(())
    }

    /// Scenario: Run eight tokens through the pinned `OLMicro` weights loaded into
    /// FP32 masters and compare against AI2’s `PyTorch` reference.
    ///
    /// Guarantees: The model loads 192 tensors with 275,493,760 trainable parameters. All
    /// eight top predictions match, and the logits for token 42 agree within tolerance.
    #[test]
    #[ignore = "requires the published OLMicro weights from agora-server fetch"]
    fn published_checkpoint() -> Result<()> {
        tch::set_num_threads(2);

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models/olmicro-275m-base");
        let crate::models::olmicro::LoadedOlmicro { model, store, .. } =
            Olmicro::load(&dir, Device::Cpu, None)?;
        assert_eq!(store.len(), 192);
        assert_eq!(
            store
                .trainable_variables()
                .iter()
                .map(Tensor::numel)
                .sum::<usize>(),
            275_493_760
        );
        let ids =
            Tensor::from_slice(&[100257i64, 9906, 11, 1917, 0, 1234, 42, 100257]).view([1, 8]);
        let logits = tch::no_grad(|| model.logits(&ids));
        assert_eq!(
            Vec::<i64>::try_from(logits.argmax(-1, false).view([-1]))?,
            [2, 11, 358, 2268, 358, 279, 374, 791]
        );
        // Golden token-42 logits for `allenai/olmicro-275m-base` (`stage1-step0081000`).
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
        Ok(())
    }
}
