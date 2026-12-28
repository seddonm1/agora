//! Pure metadata schema for OLMicro 275M (zero tensor allocation).

use super::arguments::{DIM, FFN, HEADS, KERNEL, KEY, LAYERS, VALUE, VOCAB};
use crate::models::pipeline::{BlockSchema, ParamSpec};

/// Returns the canonical 10-block parameter schema for `allenai/olmicro-275m-base`.
///
/// Block `0` owns input embeddings (`model.embed_tokens.weight`, `model.embed_norm.weight`)
/// and block `9` owns final output layers (`model.norm.weight`, `lm_head.weight`), so
/// every contiguous split assigns every parameter to exactly one stage with canonical
/// Hugging Face tensor names.
pub(super) fn block_schema() -> Vec<BlockSchema> {
    let mut blocks = Vec::with_capacity(LAYERS);
    for i in 0..LAYERS {
        let mut params = Vec::new();
        if i == 0 {
            params.push(ParamSpec::new("model.embed_tokens.weight", [VOCAB, DIM]));
            params.push(ParamSpec::new("model.embed_norm.weight", [DIM]));
        }

        let p = format!("model.layers.{i}");
        params.push(ParamSpec::new(format!("{p}.input_layernorm.weight"), [DIM]));
        params.push(ParamSpec::new(
            format!("{p}.post_attention_layernorm.weight"),
            [DIM],
        ));
        params.push(ParamSpec::new(format!("{p}.ffn_layernorm.weight"), [DIM]));
        params.push(ParamSpec::new(
            format!("{p}.post_feedforward_layernorm.weight"),
            [DIM],
        ));
        params.push(ParamSpec::new(
            format!("{p}.mlp.gate_proj.weight"),
            [FFN, DIM],
        ));
        params.push(ParamSpec::new(
            format!("{p}.mlp.up_proj.weight"),
            [FFN, DIM],
        ));
        params.push(ParamSpec::new(
            format!("{p}.mlp.down_proj.weight"),
            [DIM, FFN],
        ));

        if (i + 1).is_multiple_of(5) {
            let attn = format!("{p}.self_attn");
            let qkv = HEADS * KEY;
            params.push(ParamSpec::new(format!("{attn}.q_proj.weight"), [qkv, DIM]));
            params.push(ParamSpec::new(format!("{attn}.k_proj.weight"), [qkv, DIM]));
            params.push(ParamSpec::new(format!("{attn}.v_proj.weight"), [qkv, DIM]));
            params.push(ParamSpec::new(
                format!("{attn}.attn_gate.weight"),
                [qkv, DIM],
            ));
            params.push(ParamSpec::new(format!("{attn}.o_proj.weight"), [DIM, qkv]));
            params.push(ParamSpec::new(format!("{attn}.q_norm.weight"), [KEY]));
            params.push(ParamSpec::new(format!("{attn}.k_norm.weight"), [KEY]));
        } else {
            let lin = format!("{p}.linear_attn");
            let kdim = HEADS * KEY;
            let vdim = HEADS * VALUE;
            params.push(ParamSpec::new(format!("{lin}.q_proj.weight"), [kdim, DIM]));
            params.push(ParamSpec::new(format!("{lin}.k_proj.weight"), [kdim, DIM]));
            params.push(ParamSpec::new(format!("{lin}.v_proj.weight"), [vdim, DIM]));
            params.push(ParamSpec::new(format!("{lin}.g_proj.weight"), [vdim, DIM]));
            params.push(ParamSpec::new(
                format!("{lin}.q_conv1d.weight"),
                [kdim, 1, KERNEL],
            ));
            params.push(ParamSpec::new(
                format!("{lin}.k_conv1d.weight"),
                [kdim, 1, KERNEL],
            ));
            params.push(ParamSpec::new(
                format!("{lin}.v_conv1d.weight"),
                [vdim, 1, KERNEL],
            ));
            params.push(ParamSpec::new(format!("{lin}.a_proj.weight"), [HEADS, DIM]));
            params.push(ParamSpec::new(format!("{lin}.b_proj.weight"), [HEADS, DIM]));
            params.push(ParamSpec::new(format!("{lin}.o_proj.weight"), [DIM, vdim]));
            params.push(ParamSpec::new(format!("{lin}.A_log"), [HEADS]));
            params.push(ParamSpec::new(format!("{lin}.dt_bias"), [HEADS]));
            params.push(ParamSpec::new(format!("{lin}.o_norm.weight"), [VALUE]));
        }

        if i + 1 == LAYERS {
            params.push(ParamSpec::new("model.norm.weight", [DIM]));
            params.push(ParamSpec::new("lm_head.weight", [VOCAB, DIM]));
        }

        blocks.push(BlockSchema {
            parameters: params,
            output_width: DIM as u32,
        });
    }
    blocks
}
