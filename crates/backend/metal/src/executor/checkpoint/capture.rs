//! Capture responsibilities.
use super::{Checkpoint, MetalBackend, MetalDevice, SavedSequence, Sequence};
use crate::constants::F32_BYTES_U64;
use infer_core::{Error, ErrorCode, Result};
use infer_gpu_api::DeviceBuffer;
use infer_ir::{StateKind, TensorStorage};
use std::collections::BTreeMap;

impl MetalBackend {
    pub(in crate::executor) fn save_hidden(
        &self,
        s: &Sequence,
        buffer: &metal::BufferRef,
    ) -> Result<Vec<f32>> {
        let count = self.hidden_elements(s.tokens.len(), s.readout)?;
        let data = MetalDevice::read_idle(
            buffer,
            usize::try_from(buffer.length() / F32_BYTES_U64)
                .map_err(|_| Error::invalid("hidden buffer exceeds address space"))?,
        )?;
        if s.pending_prefix
            .as_ref()
            .is_some_and(|c| c.readout == infer_ir::OutputReadout::Full)
            && s.readout != infer_ir::OutputReadout::Full
        {
            Ok(data[data.len().saturating_sub(count)..].to_vec())
        } else {
            Ok(data[..count].to_vec())
        }
    }
    pub(in crate::executor) fn save(&self, s: &Sequence) -> Result<SavedSequence> {
        let source_tensors = s.pending_prefix.as_ref().map_or(&s.tensors, |c| &c.tensors);
        let mut tensors = source_tensors
            .iter()
            .map(|(id, b)| {
                Ok((
                    *id,
                    MetalDevice::read_idle(
                        b.raw(),
                        usize::try_from(b.byte_len() / F32_BYTES_U64)
                            .map_err(|_| Error::invalid("Metal buffer exceeds address space"))?,
                    )?,
                ))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        for spec in self.specs.values().filter(|s| {
            matches!(
                s.storage,
                TensorStorage::State {
                    kind: StateKind::AttentionKv,
                    ..
                }
            )
        }) {
            let width = spec.shape[1];
            let mut data = vec![0.0; s.capacity * width * 2];
            if !s.tokens.is_empty() {
                let buffer = self
                    .arena
                    .kv_buffer(spec.id)
                    .ok_or_else(|| Error::invariant("KV pool missing"))?;
                let plane = self.arena.kv_capacity() * self.config.block_size * width;
                for row in 0..s.tokens.len() {
                    let physical = s.blocks[row / self.config.block_size].index as usize
                        * self.config.block_size
                        + row % self.config.block_size;
                    for (destination, source) in [
                        (row * width, physical * width),
                        ((s.capacity + row) * width, plane + physical * width),
                    ] {
                        MetalDevice::read_kv_into_idle(
                            buffer.raw(),
                            self.kv_element,
                            source,
                            &mut data[destination..destination + width],
                        )?;
                    }
                }
            }
            tensors.insert(spec.id, data);
        }
        let hidden = s.pending_prefix.as_ref().map_or(&s.hidden, |c| &c.hidden);
        let logits = s.pending_prefix.as_ref().map_or(&s.logits, |c| &c.logits);
        Ok(SavedSequence {
            readout: s.readout,
            capacity: s.capacity,
            tokens: s.tokens.clone(),
            tensors,
            hidden: self.save_hidden(s, hidden.raw())?,
            logits: if s.tokens.is_empty() {
                vec![]
            } else {
                MetalDevice::read_idle(logits.raw(), self.model.vocab_size)?
            },
            blocks: s.blocks.clone(),
        })
    }
}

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
                .map(|(id, s)| Ok((*id, self.save(s)?)))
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
