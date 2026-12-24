//! The loaded model's token embedding, and moving it to host RAM.
use super::LoadedModel;
use crate::kernel_source::runtime::{Allocation, bf16};
use infer_core::{Error, Result};
use infer_ir::{TensorId, TensorOp};
use std::mem::size_of;
use std::sync::Arc;

impl LoadedModel {
    /// The target's token embedding, unless a projection reads the same memory: a tied output head
    /// streams the whole table every step and must stay on the device.
    fn movable_embedding(&self) -> Option<(TensorId, &Allocation<bf16>)> {
        let node = self
            .graph
            .nodes
            .iter()
            .find(|node| node.op == TensorOp::Embedding)?;
        let id = *node.inputs.first()?;
        let table = self.weights.embeddings.get(&id)?;
        let tied = self
            .weights
            .projections
            .values()
            .filter_map(|projection| projection.dense())
            .any(|dense| dense.allocation().identity() == table.identity());
        (!tied).then_some((id, table))
    }

    /// Device bytes [`Self::move_embedding_to_host`] would free.
    pub(crate) fn movable_embedding_bytes(&self) -> u64 {
        self.movable_embedding().map_or(0, |(_, table)| {
            u64::try_from(table.len().saturating_mul(size_of::<bf16>())).unwrap_or(0)
        })
    }

    /// Bytes the attached block draft's engine reserves for `rings` resident sequences.
    /// # Errors
    /// Rejects a size that overflows.
    pub(crate) fn draft_ring_bytes(&self, rings: usize) -> Result<u64> {
        self.draft_quote
            .as_ref()
            .map_or(Ok(0), |draft| draft.fixed_bytes(rings))
    }

    /// Move the token embedding, which the drafts share, to host RAM and return the device bytes
    /// that freed. Call before any graph captures its address.
    /// # Errors
    /// Fails without a movable table, when the host cannot page-lock it, or on device failures;
    /// the model then still reads the device copy.
    pub(crate) fn move_embedding_to_host(&mut self) -> Result<u64> {
        let (_, table) = self
            .movable_embedding()
            .ok_or_else(|| Error::invalid("the model has no movable token embedding"))?;
        let before = self.device.allocatable_memory_bytes()?;
        let hosted = self.device.runtime().to_host(table)?;
        let shared = table.identity();
        let draft = self.draft.as_mut().map(|draft| &mut draft.weights);
        for weights in [Some(&mut self.weights), draft].into_iter().flatten() {
            for table in weights.embeddings.values_mut() {
                if table.identity() == shared {
                    *table = hosted.clone();
                }
            }
        }
        // The quote shares the draft's weights, so it has to let go of the old table too.
        self.draft_quote = None;
        self.block_draft = self
            .block_draft
            .take()
            .map(|draft| draft.with_embedding(hosted));
        self.draft_quote = self.block_draft.as_ref().map(|draft| draft.quote());
        Ok(self
            .device
            .allocatable_memory_bytes()?
            .saturating_sub(before))
    }
}
