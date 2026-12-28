//! Peri-normalized decoder blocks for the AI2 hybrid architecture.
//!
//! Based on the Hugging Face team's Apache-2.0 reference implementation
//! (copyright 2026). This implementation uses differentiable triangular
//! solves for the chunked gated delta rule and accepts unpadded windows.

use super::arguments::*;
use tch::{Kind, Tensor, nn};

/// Registers a bias-free layer with the checkpoint's output-major layout.
fn matrix(p: &nn::Path<'_>, name: &str, input: i64, output: i64) -> Tensor {
    (p / name).zeros("weight", &[output, input])
}

/// Registers an RMS scale vector. All weights are replaced by the checkpoint.
pub(super) fn scale(p: &nn::Path<'_>, name: &str, width: i64) -> Tensor {
    (p / name).ones("weight", &[width])
}

/// Accumulates the mean square in FP32, as in the published model.
fn normalize(x: &Tensor, eps: f64) -> Tensor {
    let x = x.to_kind(Kind::Float);
    let inv = (x.square().mean_dim(-1, true, Kind::Float) + eps).rsqrt();
    x * inv
}

pub(super) fn norm(x: &Tensor, weight: &Tensor) -> Tensor {
    (normalize(x, EPS) * weight).to_kind(x.kind())
}

fn linear(x: &Tensor, w: &Tensor) -> Tensor {
    x.linear(w, None::<&Tensor>)
}

/// Standard causal attention with per-head query and key normalization.
struct Attention {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    gate: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
}

impl Attention {
    fn new(p: &nn::Path<'_>) -> Self {
        let proj = |name| matrix(p, name, DIM, HEADS * KEY);
        Self {
            q: proj("q_proj"),
            k: proj("k_proj"),
            v: proj("v_proj"),
            o: matrix(p, "o_proj", HEADS * KEY, DIM),
            gate: proj("attn_gate"),
            q_norm: scale(p, "q_norm", KEY),
            k_norm: scale(p, "k_norm", KEY),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let (batch, time, _) = x.size3().unwrap();
        let heads = |w| linear(x, w).view([batch, time, HEADS, KEY]).transpose(1, 2);
        let q = norm(&heads(&self.q), &self.q_norm);
        let k = norm(&heads(&self.k), &self.k_norm);
        let out = Tensor::scaled_dot_product_attention(
            &q,
            &k,
            &heads(&self.v),
            None::<&Tensor>,
            0.,
            true,
            None,
            false,
        );
        let gate = linear(x, &self.gate)
            .to_kind(Kind::Float)
            .sigmoid()
            .to_kind(x.kind());
        let gated = out.transpose(1, 2).reshape([batch, time, HEADS * KEY]) * gate;
        linear(&gated, &self.o)
    }
}

/// One projection and its causal depthwise convolution.
struct Convolved {
    projection: Tensor,
    kernel: Tensor,
    width: i64,
}

impl Convolved {
    fn new(p: &nn::Path<'_>, name: &str, width: i64) -> Self {
        let channels = HEADS * width;
        Self {
            projection: matrix(p, &format!("{name}_proj"), DIM, channels),
            kernel: (p / format!("{name}_conv1d")).zeros("weight", &[channels, 1, KERNEL]),
            width,
        }
    }

    /// Left padding prevents future tokens entering a convolution window.
    fn forward(&self, x: &Tensor) -> Tensor {
        let (batch, time, _) = x.size3().unwrap();
        let windows = linear(x, &self.projection)
            .transpose(1, 2)
            .constant_pad_nd([KERNEL - 1, 0]);
        // Vectorize the four taps instead of launching thousands of tiny
        // grouped convolutions on CPU.
        let filtered = if x.device() == tch::Device::Cpu {
            (windows.unfold(2, KERNEL, 1).to_kind(Kind::Float) * &self.kernel)
                .sum_dim_intlist(-1, false, Kind::Float)
                .to_kind(x.kind())
        } else {
            windows.conv1d(&self.kernel, None::<&Tensor>, 1, 0, 1, HEADS * self.width)
        };
        filtered
            .silu()
            .transpose(1, 2)
            .reshape([batch, time, HEADS, self.width])
    }
}

fn unit(x: Tensor) -> Tensor {
    let inv = (x.square().sum_dim_intlist(-1, true, x.kind()) + EPS).rsqrt();
    x * inv
}

/// Evaluates the gated delta recurrence in chunks of at most 64 tokens.
///
/// All inputs have shape `[batch, heads, time, channels]`. Decay and
/// update rates have one channel. Given the prefix log-decay `g` and
/// the previous state `S`, a token writes a residual value `u`. Within a
/// chunk, earlier writes affect later residuals through a strictly lower
/// triangular matrix `L`. Solving `(I + L) u = beta * (v - exp(g) k S)`
/// avoids storing a full recurrent state for every token during backward.
/// The final state stays attached to the graph across chunk boundaries.
fn delta_rule(q: &Tensor, k: &Tensor, v: &Tensor, decay: &Tensor, beta: &Tensor) -> Tensor {
    recurrence(q, k, v, decay, beta, q.device() == tch::Device::Mps)
}
pub(crate) fn recurrence(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    decay: &Tensor,
    beta: &Tensor,
    fallback: bool,
) -> Tensor {
    let (batch, heads, time, key_dim) = k.size4().unwrap();
    let value_dim = v.size()[3];
    let mut state = Tensor::zeros(
        [batch, heads, key_dim, value_dim],
        (Kind::Float, k.device()),
    );
    let mut outputs = Vec::new();
    // Limit growth of intermediate powers in the FP32 Neumann solve.
    // Shorter chunks keep the inter-chunk recurrence attached to autograd.
    let chunk = if fallback { 16 } else { 64 };
    for start in (0..time).step_by(chunk as usize) {
        let n = (time - start).min(chunk);
        let slice = |t: &Tensor| t.narrow(2, start, n).to_kind(Kind::Float);
        let q = slice(q) / (key_dim as f64).sqrt();
        let k = slice(k);
        let g = slice(decay).cumsum(2, Kind::Float);
        let beta = slice(beta);
        // Mask before exponentiation too, so a large negative decay cannot
        // overflow the unused upper triangle.
        let relative = (&g - g.transpose(-2, -1)).tril(0).exp().tril(0);
        let kt = k.transpose(-2, -1);
        let lower = ((&k * &beta).matmul(&kt) * &relative).tril(-1);
        let from_start = g.exp();
        let rhs = (slice(v) - (&k * &from_start).matmul(&state)) * beta;
        let updates = if fallback {
            let mut p = -lower;
            let mut x = rhs;
            let mut power = 1;
            while power < n {
                x = &x + p.matmul(&x);
                power *= 2;
                if power < n {
                    p = p.matmul(&p);
                }
            }
            x
        } else {
            lower.linalg_solve_triangular(&rhs, false, true, true)
        };
        let local = (q.matmul(&kt) * relative).matmul(&updates);
        outputs.push((q * from_start).matmul(&state) + local);
        if start + n < time {
            let end = g.narrow(2, n - 1, 1);
            state = &state * end.exp() + (k * (end - g).exp()).transpose(-2, -1).matmul(&updates);
        }
    }
    Tensor::cat(&outputs, 2).to_kind(v.kind())
}

/// Gated delta layer with independent query, key and value convolutions.
struct DeltaNet {
    q: Convolved,
    k: Convolved,
    v: Convolved,
    a: Tensor,
    b: Tensor,
    gate: Tensor,
    out: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    out_norm: Tensor,
}

impl DeltaNet {
    fn new(p: &nn::Path<'_>) -> Self {
        Self {
            q: Convolved::new(p, "q", KEY),
            k: Convolved::new(p, "k", KEY),
            v: Convolved::new(p, "v", VALUE),
            a: matrix(p, "a_proj", DIM, HEADS),
            b: matrix(p, "b_proj", DIM, HEADS),
            gate: matrix(p, "g_proj", DIM, HEADS * VALUE),
            out: matrix(p, "o_proj", HEADS * VALUE, DIM),
            a_log: p.zeros("A_log", &[HEADS]),
            dt_bias: p.zeros("dt_bias", &[HEADS]),
            out_norm: scale(p, "o_norm", VALUE),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let (batch, time, _) = x.size3().unwrap();
        let q = unit(self.q.forward(x)).transpose(1, 2);
        let k = unit(self.k.forward(x)).transpose(1, 2);
        let v = self.v.forward(x).transpose(1, 2);
        let beta = linear(x, &self.b).sigmoid() * 2.;
        let decay = -self.a_log.to_kind(Kind::Float).exp()
            * (linear(x, &self.a).to_kind(Kind::Float) + &self.dt_bias).softplus();
        let rates = |t: Tensor| t.transpose(1, 2).unsqueeze(-1);
        let y = delta_rule(&q, &k, &v, &rates(decay), &rates(beta)).transpose(1, 2);
        let normalized = normalize(&y, 1e-5).to_kind(x.kind()) * &self.out_norm;
        let gate = linear(x, &self.gate)
            .view([batch, time, HEADS, VALUE])
            .to_kind(Kind::Float)
            .silu();
        let output = (normalized * gate)
            .to_kind(x.kind())
            .reshape([batch, time, HEADS * VALUE]);
        linear(&output, &self.out)
    }
}

enum Mixer {
    Delta(DeltaNet),
    Full(Attention),
}

/// A token mixer and a gated feed-forward network with pre- and post-norms.
pub(super) struct Block {
    mixer: Mixer,
    input_norm: Tensor,
    post_attention: Tensor,
    ffn_norm: Tensor,
    post_ffn: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

impl Block {
    pub(super) fn new(p: nn::Path<'_>, index: usize) -> Self {
        let mixer = if (index + 1).is_multiple_of(5) {
            Mixer::Full(Attention::new(&(&p / "self_attn")))
        } else {
            Mixer::Delta(DeltaNet::new(&(&p / "linear_attn")))
        };
        let mlp = &p / "mlp";
        Self {
            mixer,
            input_norm: scale(&p, "input_layernorm", DIM),
            post_attention: scale(&p, "post_attention_layernorm", DIM),
            ffn_norm: scale(&p, "ffn_layernorm", DIM),
            post_ffn: scale(&p, "post_feedforward_layernorm", DIM),
            gate: matrix(&mlp, "gate_proj", DIM, FFN),
            up: matrix(&mlp, "up_proj", DIM, FFN),
            down: matrix(&mlp, "down_proj", FFN, DIM),
        }
    }

    pub(super) fn forward(&self, input: &Tensor) -> Tensor {
        let normed = norm(input, &self.input_norm);
        let mixed = match &self.mixer {
            Mixer::Delta(layer) => layer.forward(&normed),
            Mixer::Full(layer) => layer.forward(&normed),
        };
        let x = input + norm(&mixed, &self.post_attention);
        let y = norm(&x, &self.ffn_norm);
        let hidden = linear(&y, &self.gate).silu() * linear(&y, &self.up);
        x + norm(&linear(&hidden, &self.down), &self.post_ffn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Device;

    /// Scenario: Run the chunked delta rule and a token-by-token recurrence over the same
    /// 67 tokens, including a partial final chunk.
    ///
    /// Guarantees: Outputs and gradients for all five inputs agree within relative
    /// tolerance `1e-4` and absolute tolerance `1e-5`.
    #[test]
    fn chunked_outputs_and_gradients_match_token_recurrence() {
        tch::set_num_threads(1);
        let opts = (Kind::Float, Device::Cpu);
        let q = unit(Tensor::randn([2, 2, 67, 4], opts)).set_requires_grad(true);
        let k = unit(Tensor::randn([2, 2, 67, 4], opts)).set_requires_grad(true);
        let v = Tensor::randn([2, 2, 67, 6], opts).set_requires_grad(true);
        let g = (-Tensor::rand([2, 2, 67, 1], opts) * 0.3).set_requires_grad(true);
        let b = (Tensor::rand([2, 2, 67, 1], opts) * 2.).set_requires_grad(true);
        let actual = delta_rule(&q, &k, &v, &g, &b);
        let fallback = recurrence(&q, &k, &v, &g, &b, true);
        let mut memory = Tensor::zeros([2, 2, 4, 6], opts);
        let mut ys = Vec::new();
        for i in 0..67 {
            let token = |x: &Tensor| x.narrow(2, i, 1);
            let decayed = &memory * token(&g).exp();
            let key = token(&k);
            let write = (token(&v) - key.matmul(&decayed)) * token(&b);
            memory = decayed + key.transpose(-1, -2).matmul(&write);
            ys.push((token(&q) / 2.).matmul(&memory));
        }
        let expected = Tensor::cat(&ys, 2);
        assert!(expected.allclose(&actual, 1e-4, 1e-5, false));
        let grads = |t: Tensor| {
            Tensor::run_backward(
                &[t.square().mean(Kind::Float)],
                &[&q, &k, &v, &g, &b],
                false,
                false,
            )
        };
        assert!(expected.allclose(&fallback, 1e-4, 1e-5, false));
        let expected = grads(expected);
        for (a, b) in expected.iter().zip(grads(fallback)) {
            assert!(a.allclose(&b, 1e-4, 1e-5, false));
        }
        for (a, b) in expected.iter().zip(grads(actual)) {
            assert!(a.allclose(&b, 1e-4, 1e-5, false));
        }
    }
}
