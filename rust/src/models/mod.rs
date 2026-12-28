//! Trainable models, pipeline stage abstractions, and canonical safetensors checkpoints.

pub mod checkpoint;
pub mod loss;
pub mod olmicro;
pub mod pipeline;
pub mod spec;
pub mod stage;
#[cfg(any(test, feature = "test-hooks"))]
pub mod toy;

pub use checkpoint::{
    CheckpointIdentity, CheckpointSource, LoadedModel, LoadedStage, StageStoreRef,
};
pub use loss::DEFAULT_LOSS_CHUNK_TOKENS;
pub use pipeline::{
    ActivationSpec, BlockSchema, ParamSpec, Pipeline, PipelineSpec, StageDescriptor,
    backward_pipeline, evaluate_pipeline,
};
pub use spec::{
    Digest, LoadScope, ModelMetadata, ModelSpec, Split, StageId, TokenSpec, VerifiedAssets,
    VerifiedTokenizer,
};
pub use stage::{
    ForwardMode, LossBackward, LossOptions, StageContext, StageInput, StageModule, StageOutput,
};
