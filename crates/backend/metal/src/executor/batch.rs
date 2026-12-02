//! Decode batching: single-token tasks of one step share one layer-major pass.
//!
//! Row-independent nodes (projections, norms, elementwise, split) launch once over every row,
//! so the batch reads each weight once. Nodes that read per-sequence tokens, positions, page
//! tables or recurrent state launch once per sequence, binding that sequence's activation row
//! by buffer offset.
use super::{EncodedOp, MetalBackend};
use infer_core::{Error, Result};
use infer_ir::{ExecutionProgram, ExecutionTask, OutputReadout, StepPlan};
use infer_kernel_api::abi::RowSpan;
use std::time::Instant;

impl MetalBackend {
    /// Encodes `tasks`, each one new token, as one pass; returns the dispatch count.
    /// Token buffers must already hold the new tokens and pages must already cover them.
    pub(super) fn encode_decode_batch(
        &mut self,
        command: &metal::CommandBufferRef,
        program: &ExecutionProgram,
        step: &StepPlan,
        tasks: &[&ExecutionTask],
    ) -> Result<usize> {
        let rows = super::u32_size(tasks.len())?;
        let logits = tasks.iter().any(|task| {
            task.tokens.readout() != OutputReadout::None
                || self.config.prefix_cache_bytes > 0
                    && task.tokens.len().is_multiple_of(self.config.block_size)
        });
        let positions = tasks
            .iter()
            .map(|task| {
                self.sequences
                    .get(&task.state)
                    .map(|s| s.tokens.len())
                    .ok_or_else(|| Error::invariant("decode batch sequence missing"))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut dispatches = 0;
        let compute = command.new_compute_command_encoder();
        for (index, (prepared, compiled)) in self
            .forward_nodes
            .iter()
            .zip(&program.operations)
            .enumerate()
        {
            if prepared.head && !logits {
                continue;
            }
            let timestamp_ns = u64::try_from(self.origin.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let start = Instant::now();
            if prepared.batched {
                let first = &self.sequences[&tasks[0].state];
                let span = RowSpan {
                    rows,
                    first_row: 0,
                    position: 0,
                };
                dispatches += self.encode_node(compute, prepared, first, span, 0)?;
            } else {
                for (row, (task, position)) in tasks.iter().zip(&positions).enumerate() {
                    let span = RowSpan {
                        rows: 1,
                        first_row: 0,
                        position: super::u32_size(*position)?,
                    };
                    let s = &self.sequences[&task.state];
                    dispatches += self.encode_node(compute, prepared, s, span, row as u64)?;
                }
            }
            let elapsed_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            for (task, position) in tasks.iter().zip(&positions) {
                if self.traces.len() == self.config.trace_capacity {
                    self.traces.pop_front();
                    self.trace_dropped += 1;
                }
                self.traces.push_back(EncodedOp {
                    request: task.request,
                    step: step.id,
                    state: task.state,
                    node: index,
                    kernel: compiled.kernel,
                    position: *position,
                    token_count: 1,
                    elapsed_ns,
                    timestamp_ns,
                });
            }
        }
        compute.end_encoding();
        for (row, (task, position)) in tasks.iter().zip(&positions).enumerate() {
            let s = &self.sequences[&task.state];
            self.encode_readout(command, s, *position..*position + 1, logits, row)?;
        }
        Ok(dispatches)
    }
}
