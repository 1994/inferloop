//! Inspection responsibilities.
use super::MetalBackend;
use crate::catalog::METAL_SIMD_WIDTH;
use crate::constants::NANOS_PER_MICROSECOND_F64;
use infer_core::{Error, ErrorCode, Result};
use infer_ir::kernel_catalog::CellTarget;
use infer_ir::{ExecutionStats, LayerProbe, ModelIr, OpTrace};
use std::collections::VecDeque;

impl MetalBackend {
    #[must_use]
    pub fn available() -> bool {
        metal::Device::system_default().is_some_and(|d| d.has_unified_memory())
    }
    /// Catalog target for the system Metal device without compiling shaders.
    #[must_use]
    pub fn system_cell_target() -> Option<CellTarget> {
        Self::available().then_some(CellTarget::metal(METAL_SIMD_WIDTH, true))
    }
    /// Catalog target for this loaded Metal device.
    #[must_use]
    pub fn cell_target(&self) -> CellTarget {
        CellTarget::metal(self.executor.device.simd_width(), true)
    }
    /// Device-recommended working-set budget for automatic service sizing.
    #[must_use]
    pub fn recommended_memory_bytes() -> Option<u64> {
        metal::Device::system_default().map(|device| device.recommended_max_working_set_size())
    }
    #[must_use]
    pub const fn model(&self) -> &ModelIr {
        &self.executor.model
    }
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.executor.device.device.name()
    }
    #[must_use]
    pub fn inspect(&self) -> ExecutionStats {
        let reserved = self.executor.arena.reserved_bytes();
        let cache = self.executor.arena.kv_inspection();
        let allocated =
            reserved + cache.active_blocks as u64 * self.executor.arena.kv_block_bytes();
        ExecutionStats {
            sequences: self.executor.arena.sequences().len(),
            reserved_bytes: reserved,
            allocated_bytes: allocated,
            tokens_executed: self.executor.flight.tokens_executed(),
            trace_dropped: self.executor.backend.trace_dropped,
            prefix_hits: self.executor.arena.prefix_hits(),
            prefix_entries: self.executor.arena.kv_prefix_count(),
            prefix_bytes: self.executor.arena.kv_prefix_bytes(),
            probe_samples: self.executor.probes.samples().len(),
            probe_dropped: self.executor.probes.dropped(),
            kv_cache: Some(cache),
        }
    }
    /// Recent op encodings, oldest first, joined with their graph nodes' tensors.
    #[must_use]
    pub fn traces(&self) -> Vec<OpTrace> {
        self.executor
            .backend
            .traces
            .iter()
            .filter_map(|op| {
                let node = self.executor.graph.nodes.get(op.node)?;
                Some(OpTrace {
                    request: op.request,
                    step: op.step,
                    state: op.state,
                    op: node.id,
                    kernel: op.kernel,
                    position: op.position,
                    token_count: op.token_count,
                    elapsed_ns: op.elapsed_ns,
                    timestamp_ns: op.timestamp_ns,
                    inputs: node.inputs.clone(),
                    outputs: node.outputs.clone(),
                    states: node.states.clone(),
                })
            })
            .collect()
    }
    #[must_use]
    pub const fn layer_probes(&self) -> &VecDeque<LayerProbe> {
        self.executor.probes.samples()
    }
    pub fn drain_layer_probes(&mut self) -> Vec<LayerProbe> {
        self.executor.probes.drain()
    }
    /// # Errors
    /// Returns a conflict error while work is in flight, or a capacity error if the probe budget is insufficient.
    pub fn enable_layer_probes(&mut self, bytes: u64) -> Result<()> {
        if self.executor.flight.is_busy() || !self.executor.arena.sequences().is_empty() {
            return Err(Error::new(
                ErrorCode::Conflict,
                "configure Metal probes before admission",
            ));
        }
        if self
            .base_bytes()?
            .checked_add(bytes)
            .is_none_or(|n| n > self.executor.backend.config.memory_bytes)
        {
            return Err(Error::new(
                ErrorCode::Capacity,
                "Metal probe budget exhausted",
            ));
        }
        self.executor.backend.config.probe_bytes = bytes;
        self.executor.arena.set_probe_bytes(bytes);
        self.executor.probes.reset_budget(bytes);
        Ok(())
    }
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "Floating-point statistics, normalization, and deterministic sampling intentionally convert bounded counts to floating-point values"
    )]
    pub fn profile(&self) -> serde_json::Value {
        let first = self
            .executor
            .backend
            .commands
            .front()
            .map_or(0, |t| t.gpu_start_ns);
        serde_json::json!({"scope":"Metal GPU command-buffer timing; op trace separately measures CPU encoding",
            "traceEvents":self.executor.backend.commands.iter().map(|t|serde_json::json!({"name":format!("step:{}",t.step),
                "ph":"X","cat":"metal_gpu_command","pid":1,"tid":1,
                "ts":t.gpu_start_ns.saturating_sub(first) as f64/NANOS_PER_MICROSECOND_F64,"dur":t.gpu_duration_ns as f64/NANOS_PER_MICROSECOND_F64,"args":t})).collect::<Vec<_>>(),
            "op_encoding":self.traces(),"inspection":self.inspect(),"device":self.device_name(),
            "weight_load":self.executor.backend.load_plan,"execution_layout":{"prefill_chunk_tokens":self.executor.backend.config.prefill_chunk_tokens,
                "scratch_bytes":self.executor.backend.scratch_bytes,"compute_dtype":"F32","device_depth":1}})
    }
}
