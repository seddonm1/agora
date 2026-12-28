//! Continued pretraining from [AI2's 275M base checkpoint](https://huggingface.co/allenai/olmicro-275m-base).
//!
//! Four gated delta layers precede each full-attention layer. There are
//! two such groups. The model uses no positional embeddings. The input
//! embedding and output projection are separate trainable matrices.
//!
//! See the [reference implementation](https://huggingface.co/allenai/olmicro-275m-base/blob/bba704d4cb1889a68ca89cc97054313df4c48edc/modeling_olmicro.py).
//! The Rust path consumes only the configuration, tokenizer and BF16 tensors.
//! Each training window starts with empty recurrent state.

pub mod arguments;
mod checkpoint;
pub(crate) mod components;
pub mod experts;

pub use experts::Olmicro;

pub use checkpoint::{LoadedOlmicro, save_atomic};
