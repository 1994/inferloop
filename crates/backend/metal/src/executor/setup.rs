//! Setup responsibilities.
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
        Self::assemble(
            self.executor.model.clone(),
            self.executor.graph.clone(),
            self.executor.device.clone(),
            loading::ResidentWeights {
                buffers: self.weights.clone(),
                formats: self.weight_formats.clone(),
                expert_scales: self.expert_scales.clone(),
                plan: self.load_plan.clone(),
                identity: self.executor.identity.clone(),
            },
            self.ple_table.clone(),
            self.config.clone(),
        )
    }
}
