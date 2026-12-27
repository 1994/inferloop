//! State responsibilities.
use super::block_draft::MetalBlockDraft;
use super::speculation::MetalMtpDraft;
use super::vision::MetalVisionTower;
use super::{MetalBackend, MetalDevice, MetalKernels, Sequence};
use crate::constants::F32_BYTES_U64;
use infer_core::{Error, ErrorCode, Result, StateId};
use infer_ir::{BackendKind, ExecutionProgram, ModelIr, OutputReadout, PrecisionPlan};
use infer_spi::{BackendProvider, KernelProvider};
use metal::Buffer;

impl MetalBackend {
    pub(super) fn sequence(&self, state: StateId) -> Result<&Sequence> {
        self.executor
            .arena
            .sequence(state)
            .ok_or_else(|| Error::invariant("step task sequence missing"))
    }
    pub(super) fn page_table_buffer(&self, state: StateId) -> Result<Buffer> {
        Ok(self.sequence(state)?.page_table.raw().clone())
    }
    pub(super) fn probe_buffer(&self, state: StateId) -> Option<Buffer> {
        self.executor
            .arena
            .sequence(state)
            .and_then(|sequence| sequence.probes.as_ref())
            .map(|buffer| buffer.raw().clone())
    }
    /// Fork a completed sequence. Full pages stay shared and private buffers are copied.
    ///
    /// # Errors
    /// Returns a not-found, conflict, invalid-input, or capacity error if sequence state cannot be shared within the target capacity.
    pub fn fork_sequence(
        &mut self,
        source: StateId,
        target: StateId,
        capacity: usize,
    ) -> Result<()> {
        if self.executor.flight.is_busy() {
            return Err(Error::new(
                ErrorCode::Conflict,
                "fork requires completed source and unused target",
            ));
        }
        let original = self
            .executor
            .arena
            .sequence(source)
            .ok_or_else(|| Error::invalid("fork source missing"))?;
        if original.record.tokens.len() > capacity {
            return Err(Error::invalid("fork capacity shorter than source"));
        }
        let readout = original.record.readout;
        let required = self.executor.arena.state_bytes(capacity, readout)?;
        if self.free_state_bytes()?.is_some_and(|free| required > free) {
            return Err(Error::new(
                ErrorCode::Capacity,
                "fork metadata budget exhausted",
            ));
        }
        self.executor
            .arena
            .fork_sequence(&self.executor.device, source, target, capacity)?;
        if let Some(mtp) = self.executor.backend.mtp.as_mut() {
            mtp.fork_state(source, target, capacity)?;
        }
        if let Some(draft) = self.executor.backend.block_draft.as_mut() {
            draft.fork_state(&self.executor.device, source, target)?;
        }
        Ok(())
    }
    pub(super) fn base_bytes(&self) -> Result<u64> {
        fixed_device_bytes(
            self.executor.backend.weights.values(),
            self.executor.backend.scratch_bytes,
            self.executor.greedy.raw().length(),
            self.executor.backend.config.prefix_cache_bytes,
        )?
        .checked_add(
            self.executor.arena.kv_block_bytes() * self.executor.arena.kv_capacity() as u64,
        )
        .and_then(|total| {
            total.checked_add(
                self.executor
                    .backend
                    .mtp
                    .as_deref()
                    .map_or(0, MetalMtpDraft::resident_bytes),
            )
        })
        .and_then(|total| {
            total.checked_add(
                self.executor
                    .backend
                    .block_draft
                    .as_deref()
                    .map_or(0, MetalBlockDraft::resident_bytes),
            )
        })
        .and_then(|total| {
            total.checked_add(
                self.executor
                    .backend
                    .vision
                    .as_deref()
                    .map_or(0, MetalVisionTower::resident_bytes),
            )
        })
        .ok_or_else(|| Error::invalid("Metal base budget overflow"))
    }
    pub(super) fn state_bytes(&self, capacity: usize, readout: OutputReadout) -> Result<u64> {
        self.executor.arena.state_bytes(capacity, readout)
    }
    pub(super) fn empty(&self, capacity: usize, readout: OutputReadout) -> Result<Sequence> {
        self.executor
            .arena
            .empty(&self.executor.device, capacity, readout)
    }
    pub(super) fn grow_pages(
        &mut self,
        id: StateId,
        end: usize,
        command: &metal::CommandBufferRef,
    ) -> Result<()> {
        self.executor.arena.grow_pages(
            &self.executor.device,
            id,
            end,
            |source, destination, run| {
                MetalDevice::copy_bytes(
                    command,
                    source.raw(),
                    run.source_offset,
                    destination.raw(),
                    run.destination_offset,
                    run.bytes,
                )
            },
        )
    }
}
impl MetalBackend {
    pub(super) fn provider_validate_program(
        &self,
        model: &ModelIr,
        p: &ExecutionProgram,
    ) -> Result<()> {
        let kernels = MetalKernels.kernels();
        let catalog = MetalKernels.catalog()?;
        let target = self.cell_target();
        if model != &self.executor.model
            || p.backend != BackendKind::Metal
            || p.model != model.id
            || p.precision != PrecisionPlan::f32()
            || *p.dataflow != self.executor.graph
            || p.operations.len() != self.executor.graph.nodes.len()
            || p.operations
                .iter()
                .zip(&self.executor.graph.nodes)
                .any(|(o, n)| {
                    o.op.id != n.id
                        || o.op.operation
                            != n.op.operation(
                                self.executor
                                    .graph
                                    .logits
                                    .is_some_and(|id| n.outputs.contains(&id)),
                            )
                        || !kernels
                            .iter()
                            .any(|k| k.id == o.kernel && k.operation == o.op.operation)
                })
        {
            return Err(Error::invalid("Metal program/model/kernel target mismatch"));
        }
        if let Some(catalog) = catalog.as_ref() {
            for op in p.operations.iter() {
                if let Some(group) = op.selection.as_ref() {
                    catalog.prove(group, &target)?;
                }
            }
        }
        Ok(())
    }
    pub(super) fn provider_reserve_state_for(
        &mut self,
        id: StateId,
        capacity: usize,
        readout: OutputReadout,
    ) -> Result<()> {
        if self.executor.arena.sequence(id).is_some() {
            return Err(Error::new(ErrorCode::Conflict, "Metal state exists"));
        }
        let required = self.state_bytes(capacity, readout)?;
        if self
            .base_bytes()?
            .checked_add(self.executor.backend.config.probe_bytes)
            .and_then(|n| n.checked_add(self.inspect().reserved_bytes))
            .and_then(|n| n.checked_add(required))
            .is_none_or(|n| n > self.executor.backend.config.memory_bytes)
        {
            return Err(Error::new(
                ErrorCode::Capacity,
                "Metal physical state budget exhausted",
            ));
        }
        let sequence = self.empty(capacity, readout)?;
        self.executor.arena.insert_sequence(id, sequence)?;
        Ok(())
    }
}

/// Device bytes the backend holds for its lifetime apart from the KV pool and per-sequence state:
/// resident weight buffers, activation scratch, the greedy readback and the prefix cache's copy
/// budget. Loading sizes the KV pool against the same sum that admission later checks.
pub(super) fn fixed_device_bytes<'a>(
    weights: impl IntoIterator<Item = &'a Buffer>,
    scratch_bytes: u64,
    greedy_bytes: u64,
    prefix_cache_bytes: u64,
) -> Result<u64> {
    weights.into_iter().try_fold(
        scratch_bytes
            .checked_add(F32_BYTES_U64)
            .and_then(|n| n.checked_add(greedy_bytes))
            .and_then(|n| n.checked_add(prefix_cache_bytes.saturating_mul(2)))
            .ok_or_else(|| Error::invalid("Metal base budget overflow"))?,
        |n, b| {
            n.checked_add(b.length())
                .ok_or_else(|| Error::invalid("Metal base budget overflow"))
        },
    )
}
