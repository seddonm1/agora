//! Continue pretraining `OLMicro` with FP32 master weights and consensus-free SPARTA over Iroh.
//!
//! Each process owns its model, FP32 `AdamW` optimizer, and an independent
//! seeded token stream. The [networking module](net) discovers peers over
//! `iroh-gossip` and runs ephemeral 1-round matchmaking plus fault-tolerant
//! partitioned AllReduce over `agora/sparta/2` using ZipNN-style
//! [`tch::WireCodec::ExpSplitZstd`] compression (`Fp24` or `Fp32`).
//!
//! # Entry points
//!
//! - Pass a `.parquet` file or directory of `.parquet` files to
//!   [`data::Corpus::open`] to stream and tokenize documents across background
//!   worker threads with zero disk cache.
//! - Choose [`core::Participation`] and run [`core::TrainingConfig::run`]
//!   to train one peer.
//! - Use [`models::spec::ModelSpec`] (for example [`models::olmicro::Olmicro`])
//!   to verify assets, partition a model into stages, and load checkpoints into
//!   independent FP32 `VarStore`s.
#![deny(missing_docs, rustdoc::broken_intra_doc_links)]

pub mod core;
pub mod data;
pub mod models;
pub mod net;
pub mod tch;
