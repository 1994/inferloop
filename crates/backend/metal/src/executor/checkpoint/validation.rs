//! Validation responsibilities.
use super::MetalBackend;
use infer_core::{Error, Result, StateId};

impl MetalBackend {
    pub(in crate::executor) fn provider_validate_state_ownership(
        &self,
        states: &[(StateId, usize, usize)],
    ) -> Result<()> {
        self.executor.arena.check_kv_owners()?;
        if states.len() != self.executor.arena.sequences().len()
            || states.iter().any(|(id, cap, pos)| {
                !self.executor.arena.sequence(*id).is_some_and(|sequence| {
                    sequence.capacity == *cap
                        && sequence.tokens.len() == *pos
                        && sequence.blocks.len()
                            == pos.div_ceil(self.executor.backend.config.block_size)
                })
            })
        {
            return Err(Error::invalid(
                "Metal physical state ownership/cursor mismatch",
            ));
        }
        Ok(())
    }
}
