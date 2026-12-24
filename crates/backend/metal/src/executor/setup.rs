//! Setup responsibilities.
use super::block_draft::MetalBlockDraft;
use super::speculation::MetalMtpDraft;
use super::{MetalBackend, loading};
use infer_core::{Error, ErrorCode, Result};

impl MetalBackend {
    /// # Errors
    /// Returns a capacity or backend error if fresh execution state cannot be allocated.
    pub fn fresh(&self) -> Result<Self> {
        if self.executor.flight.is_busy() {
            return Err(Error::new(
                ErrorCode::Conflict,
                "fork Metal executor after completion",
            ));
        }
        let mtp = self
            .executor
            .backend
            .mtp
            .as_deref()
            .map(MetalMtpDraft::fresh)
            .transpose()?
            .map(Box::new);
        let block_draft = self
            .executor
            .backend
            .block_draft
            .as_deref()
            .map(|draft| MetalBlockDraft::fresh(draft, &self.executor.device))
            .transpose()?
            .map(Box::new);
        Self::assemble(
            self.executor.model.clone(),
            self.executor.graph.clone(),
            self.executor.device.clone(),
            loading::ResidentWeights {
                buffers: self.executor.backend.weights.clone(),
                formats: self.executor.backend.weight_formats.clone(),
                expert_scales: self.executor.backend.expert_scales.clone(),
                plan: self.executor.backend.load_plan.clone(),
                identity: self.executor.identity.clone(),
            },
            self.executor.backend.config.clone(),
            loading::BackendAttachments {
                ple_table: self.executor.backend.ple_table.clone(),
                mtp,
                block_draft,
                vision: self.executor.backend.vision.clone(),
                imported: self.executor.backend.imported.clone(),
                mrope_axes: self.executor.backend.mrope_axes.clone(),
            },
        )
    }
}
