//! The draft weights a load attaches, opaque to everything but the draft engine.
use crate::device::CudaDevice;
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::resident::{
    ProgramWeights, block_draft::DraftWeights, planning::draft_quote::DraftQuote,
    self_draft::SelfDraftWeights,
};
use infer_core::Result;
use infer_models::QuantizedPackage;
use std::sync::Arc;

/// Resident block-draft weights kept opaque outside the draft entry point.
pub struct LoadedBlockDraft(Arc<DraftWeights>);

impl LoadedBlockDraft {
    /// Upload and bind the attached block draft against `weights`, returning `None` if absent.
    ///
    /// # Errors
    /// Propagates weight upload or draft validation errors.
    pub fn load(
        device: &CudaDevice,
        package: &mut QuantizedPackage,
        weights: &ProgramWeights,
    ) -> Result<Option<Self>> {
        if package.block_draft_width().is_none() {
            return Ok(None);
        }
        let draft = DraftWeights::load(device, package, weights)?;
        Ok(Some(Self(Arc::new(draft))))
    }

    #[must_use]
    pub fn quote(&self) -> Arc<dyn DraftQuote> {
        Arc::clone(&self.0) as Arc<dyn DraftQuote>
    }

    #[must_use]
    pub fn depth(&self) -> usize {
        self.0.geometry.block - 1
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.0.bytes()
    }

    /// The same draft reading the target's token embedding from `embedding`.
    #[must_use]
    pub fn with_embedding(&self, embedding: Allocation<bf16>) -> Self {
        let mut weights = DraftWeights::clone(&self.0);
        weights.embedding = embedding;
        Self(Arc::new(weights))
    }

    pub(crate) const fn weights(&self) -> &Arc<DraftWeights> {
        &self.0
    }
}

/// Resident two-pass self-draft weights (adapter overlay + learned tree scorer).
pub struct LoadedSelfDraft(Arc<SelfDraftWeights>);

impl LoadedSelfDraft {
    /// Upload and bind the attached self-draft package, returning `None` if absent.
    ///
    /// # Errors
    /// Propagates adapter, tree scorer, or CUDA upload errors.
    pub fn load(device: &CudaDevice, package: &mut QuantizedPackage) -> Result<Option<Self>> {
        let Some(weights) = SelfDraftWeights::load(device, package)? else {
            return Ok(None);
        };
        Ok(Some(Self(Arc::new(weights))))
    }

    #[must_use]
    pub fn quote(&self) -> Arc<dyn DraftQuote> {
        Arc::clone(&self.0) as Arc<dyn DraftQuote>
    }

    #[must_use]
    pub fn tree_budget(&self) -> usize {
        self.0.tree_budget
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.0.bytes()
    }

    pub(crate) const fn weights(&self) -> &Arc<SelfDraftWeights> {
        &self.0
    }
}
