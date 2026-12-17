//! Capture responsibilities.
use super::{Checkpoint, MetalBackend};
use infer_core::{Error, ErrorCode, Result};
use infer_executor::capture_sequence;

impl MetalBackend {
    pub(in crate::executor) fn provider_capture_execution_state(&self) -> Result<Option<Vec<u8>>> {
        if self.flight.is_busy() || self.arena.transfers_pending(&self.gpu)? {
            return Err(Error::new(
                ErrorCode::Conflict,
                "quiesce Metal before checkpoint",
            ));
        }
        let checkpoint = Checkpoint {
            identity: self.identity.clone(),
            sequences: self
                .arena
                .sequences()
                .iter()
                .map(|(id, sequence)| {
                    Ok((
                        *id,
                        capture_sequence(
                            &self.gpu,
                            &self.arena,
                            &self.specs,
                            &self.model,
                            self.kv_element,
                            sequence,
                        )?,
                    ))
                })
                .collect::<Result<_>>()?,
            tokens_executed: self.flight.tokens_executed(),
            prefix_hits: self.arena.prefix_hits(),
            block_size: self.config.block_size,
            pool_blocks: self.arena.kv_capacity(),
        };
        Ok(Some(
            serde_json::to_vec(&checkpoint).map_err(|e| Error::invalid(e.to_string()))?,
        ))
    }
}
