//! Restore responsibilities.
use super::{Checkpoint, MetalBackend};
use infer_core::{Error, ErrorCode, Result};
use infer_executor::Executor;
use std::collections::BTreeMap;
use std::mem::swap;

/// Serialized checkpoint bytes tolerated per byte of resident device memory.
const CHECKPOINT_SIZE_LIMIT_FACTOR: u64 = 16;

impl MetalBackend {
    pub(in crate::executor) fn provider_restore_execution_state(
        &mut self,
        data: Option<&[u8]>,
    ) -> Result<()> {
        if self.executor.flight.is_busy()
            || self
                .executor
                .arena
                .transfers_pending(&self.executor.device)?
        {
            return Err(Error::new(
                ErrorCode::Conflict,
                "Metal command still in flight",
            ));
        }
        let data = data.ok_or_else(|| Error::invalid("Metal checkpoint required"))?;
        if data.len() as u64
            > self
                .executor
                .backend
                .config
                .memory_bytes
                .saturating_mul(CHECKPOINT_SIZE_LIMIT_FACTOR)
        {
            return Err(Error::new(
                ErrorCode::Capacity,
                "Metal checkpoint size exceeds budget",
            ));
        }
        let saved: Checkpoint =
            serde_json::from_slice(data).map_err(|e| Error::invalid(e.to_string()))?;
        if saved.identity != self.executor.identity
            || saved.block_size != self.executor.backend.config.block_size
            || saved.pool_blocks >= u32::MAX as usize
            || saved
                .sequences
                .values()
                .flat_map(|s| s.blocks.iter())
                .any(|l| l.index as usize >= saved.pool_blocks)
        {
            return Err(Error::invalid("Metal checkpoint weight mismatch"));
        }
        let mut generations = BTreeMap::new();
        for lease in saved.sequences.values().flat_map(|s| &s.blocks) {
            if generations
                .insert(lease.index, (lease.owner, lease.generation))
                .is_some_and(|identity| identity != (lease.owner, lease.generation))
            {
                return Err(Error::invalid(
                    "checkpoint mixes owners or generations of one physical page",
                ));
            }
        }
        let required = saved.sequences.values().try_fold(
            self.base_bytes()?
                .checked_add(self.executor.backend.config.probe_bytes)
                .ok_or_else(|| Error::invalid("Metal budget overflow"))?,
            |n, s| {
                n.checked_add(self.state_bytes(s.capacity, s.readout)?)
                    .ok_or_else(|| Error::invalid("Metal budget overflow"))
            },
        )?;
        if required > self.executor.backend.config.memory_bytes {
            return Err(Error::new(
                ErrorCode::Capacity,
                "Metal checkpoint state exceeds budget",
            ));
        }
        // Validate and rebuild into a fresh pool; a failed load cannot corrupt
        // pages still owned by the current executor.
        let mut staged = self.fresh()?;
        let mut shared = BTreeMap::new();
        {
            let Self { executor, .. } = &mut staged;
            let element = executor.kv_element();
            let Executor {
                arena,
                model,
                specs,
                device: gpu,
                ..
            } = executor;
            for (id, saved_sequence) in &saved.sequences {
                let sequence = infer_executor::restore_sequence(
                    gpu,
                    arena,
                    specs,
                    model,
                    element,
                    saved_sequence,
                    saved_sequence.capacity,
                    &mut shared,
                )?;
                arena.insert_sequence(*id, sequence)?;
            }
        }
        swap(&mut self.executor.arena, &mut staged.executor.arena);
        self.executor
            .flight
            .set_tokens_executed(saved.tokens_executed);
        self.executor.arena.set_prefix_hits(saved.prefix_hits);
        Ok(())
    }
}
