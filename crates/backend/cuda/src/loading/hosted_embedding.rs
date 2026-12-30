//! The loaded model's token embedding, and moving it to host RAM.
use super::budget::PooledQuotes;
use super::{LoadedBlockDraft, LoadedModel, LoadedSelfDraft};
use crate::kernel_source::runtime::{Allocation, bf16};
use infer_core::{Error, Result};
use infer_gpu_api::Device;
use infer_ir::TensorOp;
use std::mem::size_of;

impl LoadedModel {
    /// The target's token embedding, unless a projection reads the same memory: a tied output head
    /// streams the whole table every step and must stay on the device.
    fn movable_embedding(&self) -> Option<&Allocation<bf16>> {
        let node = self
            .graph
            .nodes
            .iter()
            .find(|node| node.op == TensorOp::Embedding)?;
        let table = self.weights.embeddings.get(node.inputs.first()?)?;
        let tied = self
            .weights
            .projections
            .values()
            .filter_map(|projection| projection.dense())
            .any(|dense| dense.allocation().identity() == table.identity());
        (!tied).then_some(table)
    }

    /// Device bytes [`Self::move_embedding_to_host`] would free: none where the device has no
    /// memory of its own.
    pub(crate) fn movable_embedding_bytes(&self) -> u64 {
        if self.device.properties().unified_memory {
            return 0;
        }
        self.movable_embedding().map_or(0, table_bytes)
    }

    /// Bytes the attached block draft's engine reserves for `rings` resident sequences.
    /// # Errors
    /// Rejects a size that overflows.
    pub(crate) fn draft_ring_bytes(&self, rings: usize) -> Result<u64> {
        self.draft_quote
            .as_ref()
            .map_or(Ok(0), |draft| draft.fixed_bytes(rings))
    }

    /// Move the token embedding, which the drafts share, to host RAM and return the device bytes that
    /// freed: none while a program built earlier still holds the device copy.
    /// # Errors
    /// Fails without a movable table, when the host cannot page-lock it, or on device failures;
    /// the model then still reads the device copy.
    pub(crate) fn move_embedding_to_host(&mut self) -> Result<u64> {
        let table = self
            .movable_embedding()
            .ok_or_else(|| Error::invalid("the model has no movable token embedding"))?;
        let (bytes, device_copy) = (table_bytes(table), table.watch());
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
        self.pooled_quotes = PooledQuotes::default();
        // The quote shares the draft's weights, so it has to let go of the old table too.
        self.draft_quote = None;
        self.block_draft = self
            .block_draft
            .take()
            .map(|draft| draft.with_embedding(hosted));
        self.draft_quote = self
            .block_draft
            .as_ref()
            .map(LoadedBlockDraft::quote)
            .or_else(|| self.self_draft.as_ref().map(LoadedSelfDraft::quote));
        Ok(if device_copy.is_live() { 0 } else { bytes })
    }
}

fn table_bytes(table: &Allocation<bf16>) -> u64 {
    u64::try_from(table.len().saturating_mul(size_of::<bf16>())).unwrap_or(0)
}
