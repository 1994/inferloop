//! Capture responsibilities.
use super::{Checkpoint, MetalBackend};
use infer_core::{Error, ErrorCode, Result};
use infer_executor::capture_sequence;

impl MetalBackend {
    pub(in crate::executor) fn provider_capture_execution_state(&self) -> Result<Option<Vec<u8>>> {
        if self.executor.flight.is_busy()
            || self
                .executor
                .arena
                .transfers_pending(&self.executor.device)?
        {
            return Err(Error::new(
                ErrorCode::Conflict,
                "quiesce Metal before checkpoint",
            ));
        }
        let checkpoint = Checkpoint {
            identity: self.executor.identity.clone(),
            sequences: self
                .executor
                .arena
                .sequences()
                .iter()
                .map(|(id, sequence)| {
                    Ok((
                        *id,
                        capture_sequence(
                            &self.executor.device,
                            &self.executor.arena,
                            &self.executor.specs,
                            &self.executor.model,
                            self.executor.kv_element(),
                            sequence,
                        )?,
                    ))
                })
                .collect::<Result<_>>()?,
            tokens_executed: self.executor.flight.tokens_executed(),
            prefix_hits: self.executor.arena.prefix_hits(),
            block_size: self.executor.backend.config.block_size,
            pool_blocks: self.executor.arena.kv_capacity(),
        };
        Ok(Some(
            serde_json::to_vec(&checkpoint).map_err(|e| Error::invalid(e.to_string()))?,
        ))
    }
}
