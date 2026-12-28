//! Continue pretraining causal language models with FP32 master weights,
//! multi-stage consensus-free SPARTA, and CPU Full Observers over Iroh.
//!
//! Each Full Trainer owns all `S` pipeline stages in independent FP32
//! `VarStore`s, an FP32 `AdamW` optimizer per stage, and an independent seeded
//! token stream. Each CPU-only Full Observer follows all `S` stages via
//! zero-weight SPARTA `FollowOpen` pull streams, publishes `observer/<peer>`
//! watermarks to `iroh-docs`, serves streaming `agora/boundary/2` checkpoints,
//! and writes canonical FP32 safetensors checkpoints.
//!
//! # Entry points
//!
//! - Pass a `.parquet` file or directory of `.parquet` files to
//!   [`data::Corpus::open`] to stream and tokenize documents across background
//!   worker threads with zero disk cache.
//! - Choose [`core::Participation`] and run [`core::TrainingConfig::run`]
//!   (or [`core::TrainingConfig::run_with_options`]) to train one peer, or run
//!   [`core::ObserverConfig::run`] for a CPU-only Full Observer.
//! - Use [`models::spec::ModelSpec`] (for example [`models::olmicro::Olmicro`])
//!   to verify assets, partition a model into stages, and load checkpoints into
//!   independent FP32 `VarStore`s.
#![deny(missing_docs, rustdoc::broken_intra_doc_links)]

pub mod core;
pub mod data;
pub mod models;
pub mod net;
pub mod tch;
