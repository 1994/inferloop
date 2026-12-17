//! Inspection responsibilities.
use super::MetalBackend;
use crate::constants::NANOS_PER_MICROSECOND_F64;
use infer_core::{Error, ErrorCode, Result};
use infer_ir::{ExecutionStats, LayerProbe, ModelIr, OpTrace};
use std::collections::VecDeque;

impl MetalBackend {
    #[must_use]
    pub fn available() -> bool {
        metal::Device::system_default().is_some_and(|d| d.has_unified_memory())
    }
    /// Device-recommended working-set budget for automatic service sizing.
    #[must_use]
    pub fn recommended_memory_bytes() -> Option<u64> {
        metal::Device::system_default().map(|device| device.recommended_max_working_set_size())
    }
    #[must_use]
    pub const fn model(&self) -> &ModelIr {
        &self.model
    }
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.gpu.device.name()
    }
    #[must_use]
    pub fn inspect(&self) -> ExecutionStats {
        let reserved = self.arena.reserved_bytes();
        let cache = self.kv_inspection();
        let allocated = reserved + cache.active_blocks as u64 * self.arena.kv_block_bytes();
        ExecutionStats {
            sequences: self.arena.sequences().len(),
            reserved_bytes: reserved,
            allocated_bytes: allocated,
            tokens_executed: self.flight.tokens_executed(),
            trace_dropped: self.trace_dropped,
            prefix_hits: self.arena.prefix_hits(),
            prefix_entries: self.arena.kv_prefix_count(),
            prefix_bytes: self.arena.kv_prefix_bytes(),
            probe_samples: self.probes.samples().len(),
            probe_dropped: self.probes.dropped(),
            kv_cache: Some(cache),
        }
    }
    /// Recent op encodings, oldest first, joined with their graph nodes' tensors.
    #[must_use]
    pub fn traces(&self) -> Vec<OpTrace> {
        self.traces
            .iter()
            .filter_map(|op| {
                let node = self.graph.nodes.get(op.node)?;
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
        self.probes.samples()
    }
    pub fn drain_layer_probes(&mut self) -> Vec<LayerProbe> {
        self.probes.drain()
    }
    /// # Errors
    /// Returns a conflict error while work is in flight, or a capacity error if the probe budget is insufficient.
    pub fn enable_layer_probes(&mut self, bytes: u64) -> Result<()> {
        if self.flight.is_busy() || !self.arena.sequences().is_empty() {
            return Err(Error::new(
                ErrorCode::Conflict,
                "configure Metal probes before admission",
            ));
        }
        if self
            .base_bytes()?
            .checked_add(bytes)
            .is_none_or(|n| n > self.config.memory_bytes)
        {
            return Err(Error::new(
                ErrorCode::Capacity,
                "Metal probe budget exhausted",
            ));
        }
        self.config.probe_bytes = bytes;
        self.arena.set_probe_bytes(bytes);
        self.probes.reset_budget(bytes);
        Ok(())
    }
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "Floating-point statistics, normalization, and deterministic sampling intentionally convert bounded counts to floating-point values"
    )]
    pub fn profile(&self) -> serde_json::Value {
        let first = self.commands.front().map_or(0, |t| t.gpu_start_ns);
        serde_json::json!({"scope":"Metal GPU command-buffer timing; op trace separately measures CPU encoding",
            "traceEvents":self.commands.iter().map(|t|serde_json::json!({"name":format!("step:{}",t.step),
                "ph":"X","cat":"metal_gpu_command","pid":1,"tid":1,
                "ts":t.gpu_start_ns.saturating_sub(first) as f64/NANOS_PER_MICROSECOND_F64,"dur":t.gpu_duration_ns as f64/NANOS_PER_MICROSECOND_F64,"args":t})).collect::<Vec<_>>(),
            "op_encoding":self.traces(),"inspection":self.inspect(),"device":self.device_name(),
            "weight_load":self.load_plan,"execution_layout":{"prefill_chunk_tokens":self.config.prefill_chunk_tokens,
                "scratch_bytes":self.scratch_bytes,"compute_dtype":"F32","device_depth":1}})
    }
}
