//! Immutable owned CPU model images (`FrozenImage`) bridging the serialized
//! `model-owner` thread to background `agora/boundary/2` artifact export and
//! periodic canonical safetensors publication.

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Result, ensure};

use super::descriptor::RunIdentity;
use crate::{
    models::{
        checkpoint::save_frozen_slices_atomic,
        spec::{ImageStamp, StageId},
    },
    net::{ExpectedBoundary, FrozenArtifact, transport_boundary_build},
};

/// Single-slot endpoint permit capping in-flight background [`FrozenImage`] memory to one copy.
#[derive(Clone, Default)]
pub(crate) struct ImagePermitPool {
    busy: Arc<AtomicBool>,
}

impl ImagePermitPool {
    /// Tries to reserve the single background image slot without blocking.
    pub(crate) fn try_acquire(&self) -> Option<ImagePermit> {
        self.busy
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .ok()
            .map(|_| ImagePermit {
                busy: self.busy.clone(),
            })
    }
}

/// RAII permit releasing the single background image slot on drop.
pub(crate) struct ImagePermit {
    busy: Arc<AtomicBool>,
}

impl Drop for ImagePermit {
    fn drop(&mut self) {
        self.busy.store(false, Ordering::SeqCst);
    }
}

/// Owned canonical-order FP32 parameter values for one frozen pipeline stage.
pub(crate) struct FrozenStage {
    pub(crate) id: StageId,
    pub(crate) values: Box<[f32]>,
}

/// Complete, version-coherent immutable CPU copy of all `S` hosted stages.
pub(crate) struct FrozenImage {
    pub(crate) identity: Arc<RunIdentity>,
    pub(crate) stamp: ImageStamp,
    pub(crate) stages: Vec<FrozenStage>,
    _permit: ImagePermit,
}

impl FrozenImage {
    /// Constructs a validated frozen image from completed stage buffers.
    pub(crate) fn new(
        identity: Arc<RunIdentity>,
        stamp: ImageStamp,
        stages: Vec<FrozenStage>,
        permit: ImagePermit,
    ) -> Result<Self> {
        let count = identity.pipeline.stage_count();
        stamp.validate(count)?;
        ensure!(
            stages.len() == usize::from(count),
            "frozen stage count {} != pipeline {count}",
            stages.len()
        );
        Ok(Self {
            identity,
            stamp,
            stages,
            _permit: permit,
        })
    }

    /// Projects `self.identity` into trusted [`ExpectedBoundary`] metadata.
    pub(crate) fn expected_boundary(&self) -> ExpectedBoundary {
        ExpectedBoundary {
            run_id: self.identity.plan.run_id,
            pipeline: self.identity.pipeline.clone(),
            metadata_digest: self.identity.plan.metadata_digest,
            initial_weights_sha256: self.identity.plan.initial_weights_sha256,
            partition_seed: self.identity.plan.inputs.partition_seed,
        }
    }

    /// Exports this immutable CPU image into a serveable [`FrozenArtifact`] tempfile.
    pub(crate) fn export_artifact(
        &self,
        permit: crate::net::ArtifactPermit,
    ) -> Result<Arc<FrozenArtifact>> {
        let expected = self.expected_boundary();
        let slices: Vec<(StageId, &[f32])> = self
            .stages
            .iter()
            .map(|s| (s.id, s.values.as_ref()))
            .collect();
        transport_boundary_build(&expected, self.stamp.clone(), &slices, permit)
    }

    /// Writes a canonical full FP32 safetensors checkpoint directly from this frozen image.
    pub(crate) fn save_safetensors(&self, dir: &Path, prefix: &str) -> Result<PathBuf> {
        let slices: Vec<(StageId, &[f32])> = self
            .stages
            .iter()
            .map(|s| (s.id, s.values.as_ref()))
            .collect();
        save_frozen_slices_atomic(&self.identity.pipeline, &slices, dir, prefix)
    }
}
