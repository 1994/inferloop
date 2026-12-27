//! Validation responsibilities.
use super::MetalBackend;
use infer_core::{Result, StateId};
use infer_executor::check_ownership;

impl MetalBackend {
    pub(in crate::executor) fn provider_validate_state_ownership(
        &self,
        states: &[(StateId, usize, usize)],
    ) -> Result<()> {
        self.executor.arena.check_kv_owners()?;
        check_ownership(states, self.executor.arena.sequences().len(), |id| {
            let sequence = self.executor.arena.sequence(id)?;
            let cursor = sequence.record.tokens.len();
            let pages = cursor.div_ceil(self.executor.backend.config.block_size);
            (sequence.blocks.len() == pages).then_some((sequence.record.capacity, cursor))
        })
    }
}
