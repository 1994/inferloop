//! Shared specialized node recording for width-32+ prompt and ragged bucket captures.
//!
//! Both captures run the same seven specialized steps in order:
//! 1. Fused `Norm -> RoPE`
//! 2. Quantizer-fused `Norm`
//! 3. Paired same-input dense projections
//! 4. Narrow dense projection
//! 5. Specialized logits handling (prompt last-row projection or ragged readout gather)
//! 6. Multi-linear FP8/FP4 sibling projections
//! 7. Fused MLP / `SwiGLU` projections
//!
//! Only rotary metadata, active-row bounds, and logits handling differ between the two paths.
use super::arena::ActivationArena;
#[cfg(test)]
use super::lowered::parity::{CaptureTracker, classify_mlp_launch};
#[cfg(test)]
use super::lowered::{FusedLaunch, NodePlan, ProjectionPlan};
use super::norm_rope;
use super::nvfp4_gemm;
use super::prefill_projection::{self, DensePlan};
use super::readout::prompt_logits;
#[cfg(test)]
use super::tests::prefill_demand;
use super::walk::{GraphWalk, writes_logits};
use super::weights::ProgramWeights;
use crate::buffers::buffer;
use crate::device::cublaslt::Support;
use crate::device::{CudaDevice, device_error as error};
use crate::kernel_source::runtime::Allocation;
use infer_core::Result;
use infer_cuda_kernels::contract::{Buffer, LastRowsKind, LastRowsPlan, Recording};
use infer_ir::{DataflowGraph, TensorNode};

/// Rotary metadata passed to the fused `Norm -> RoPE` step.
#[derive(Clone, Copy)]
enum RotaryMetadata<'a> {
    /// Width-32+ prompt capture using `prefill_info` and an optional three-axis rotary table.
    Prompt {
        info: &'a Allocation<i32>,
        rotary: Option<&'a Allocation<i32>>,
        #[cfg(test)]
        demand: Option<&'a prefill_demand::StateDemand>,
    },
    /// Ragged bucket capture using the position slice of `row_meta`.
    Ragged { rope_meta: Buffer<'a, i32> },
}

/// Ragged readout gather target for nodes writing the graph's logits tensor.
#[derive(Clone, Copy)]
pub(super) struct RaggedReadout<'a> {
    pub bucket: usize,
    pub readouts: usize,
    pub readout_rows: Buffer<'a, i32>,
    pub readout_hidden: &'a Allocation<f32>,
}

/// How the specialized pass handles a node that writes the graph's logits tensor.
#[derive(Clone, Copy)]
enum LogitsAction<'a> {
    /// Prompt capture projects only the final active row into the one-row logits slot.
    PromptRow {
        row: &'a Allocation<f32>,
        info: &'a Allocation<i32>,
    },
    /// Prompt capture without a one-row logits slot leaves logits to ordinary dispatch.
    Fallthrough,
    /// Ragged capture gathers active readout hidden rows into `readout_hidden` for the tail rung.
    RaggedGather(RaggedReadout<'a>),
}

impl LogitsAction<'_> {
    const fn handles_logits(self) -> bool {
        !matches!(self, Self::Fallthrough)
    }
}

/// Per-path parameters encapsulating the differences between prompt and ragged specialized capture.
#[derive(Clone, Copy)]
pub(super) struct PromptNodeParams<'a> {
    rotary: RotaryMetadata<'a>,
    active_rows: Buffer<'a, i32>,
    logits: LogitsAction<'a>,
}

impl<'a> PromptNodeParams<'a> {
    /// Build specialized-node parameters for width-32+ prompt capture.
    pub(super) fn prompt(
        info: &'a Allocation<i32>,
        rotary: Option<&'a Allocation<i32>>,
        row: Option<&'a Allocation<f32>>,
        #[cfg(test)] demand: Option<&'a prefill_demand::StateDemand>,
    ) -> Result<Self> {
        let logits = row.map_or(LogitsAction::Fallthrough, |row| LogitsAction::PromptRow {
            row,
            info,
        });
        Ok(Self {
            rotary: RotaryMetadata::Prompt {
                info,
                rotary,
                #[cfg(test)]
                demand,
            },
            active_rows: buffer(info)?,
            logits,
        })
    }

    /// Build specialized-node parameters for ragged bucket capture.
    pub(super) const fn ragged(
        rope_meta: Buffer<'a, i32>,
        active_rows: Buffer<'a, i32>,
        readout: RaggedReadout<'a>,
    ) -> Self {
        Self {
            rotary: RotaryMetadata::Ragged { rope_meta },
            active_rows,
            logits: LogitsAction::RaggedGather(readout),
        }
    }
}

/// Borrowed capture state shared by the specialized prompt and ragged node pass.
pub(super) struct PromptNodes<'a> {
    pub device: &'a CudaDevice,
    pub graph: &'a DataflowGraph,
    pub weights: &'a ProgramWeights,
    pub arena: &'a ActivationArena,
    pub dense: &'a DensePlan,
    pub nvfp4: &'a mut nvfp4_gemm::Workspace,
    pub delegated: Option<&'a mut Support>,
    pub params: PromptNodeParams<'a>,
    #[cfg(test)]
    pub tracker: Option<&'a mut CaptureTracker>,
}

impl PromptNodes<'_> {
    #[cfg(test)]
    fn track(&mut self, index: usize, plan: NodePlan) {
        if let Some(tracker) = self.tracker.as_deref_mut() {
            tracker.set(index, plan);
        }
    }

    #[cfg(test)]
    fn track_fused(&mut self, start: usize, last: usize, launch: FusedLaunch) {
        if let Some(tracker) = self.tracker.as_deref_mut() {
            tracker.set_fused(start, last, launch);
        }
    }

    /// Try all seven specialized recording steps for `(index, node)` in fixed order.
    ///
    /// Returns `Ok(true)` when a specialized launch covered the node (and any trailing covered
    /// nodes were advanced on `walk`), or `Ok(false)` when ordinary dispatch should record it.
    pub(super) fn record(
        &mut self,
        scope: &Recording<'_>,
        walk: &mut GraphWalk<'_>,
        index: usize,
        node: &TensorNode,
    ) -> Result<bool> {
        if let Some(consumed) = self.record_norm_rope(scope, index)? {
            #[cfg(test)]
            self.track_fused(
                index,
                index + consumed - 1,
                FusedLaunch::NormRope { nodes: consumed },
            );
            self.clear_narrow_cache();
            walk.cover_through(scope, index + consumed - 1)?;
            return Ok(true);
        }
        if self.record_quantized_norm(scope, walk, index)? {
            self.clear_narrow_cache();
            return Ok(true);
        }
        if let Some(second) = self.record_pair(scope, walk, index, node)? {
            #[cfg(test)]
            self.track_fused(index, second, FusedLaunch::DensePair { second });
            self.clear_narrow_cache();
            walk.cover_through(scope, second)?;
            return Ok(true);
        }
        if self.record_narrow(scope, index, node)? {
            #[cfg(test)]
            self.track(index, NodePlan::Projection(ProjectionPlan::PromptNarrow));
            self.clear_narrow_cache();
            return Ok(true);
        }
        if self.record_logits(scope, node)? {
            #[cfg(test)]
            {
                let plan = match self.params.logits {
                    LogitsAction::PromptRow { .. } => ProjectionPlan::PromptLogits,
                    LogitsAction::RaggedGather(_) => ProjectionPlan::RaggedLogitsGather,
                    LogitsAction::Fallthrough => ProjectionPlan::Prompt { bf16_input: false },
                };
                self.track(index, NodePlan::Projection(plan));
            }
            return Ok(true);
        }
        self.record_mlp_steps(scope, walk, index, node)
    }

    fn record_quantized_norm(
        &mut self,
        scope: &Recording<'_>,
        walk: &mut GraphWalk<'_>,
        index: usize,
    ) -> Result<bool> {
        #[cfg(test)]
        {
            if let Some((nodes, kind)) =
                walk.fused_norm_tracked(scope, index, self.arena, self.weights, self.nvfp4)?
            {
                self.track_fused(
                    index,
                    index + nodes - 1,
                    FusedLaunch::QuantizedNorm { nodes, kind },
                );
                return Ok(true);
            }
            Ok(false)
        }
        #[cfg(not(test))]
        walk.fused_norm(scope, index, self.arena, self.weights, self.nvfp4)
    }

    fn record_mlp_steps(
        &mut self,
        scope: &Recording<'_>,
        walk: &mut GraphWalk<'_>,
        index: usize,
        node: &TensorNode,
    ) -> Result<bool> {
        let _ = node;
        let active_rows = Some(self.params.active_rows);
        if let Some(until) = walk.mlp.record_multi_linear(
            scope,
            index,
            self.arena,
            self.weights,
            self.nvfp4,
            active_rows,
        )? {
            #[cfg(test)]
            self.track_fused(
                index,
                until,
                FusedLaunch::MultiLinear {
                    nodes: until - index + 1,
                },
            );
            self.clear_narrow_cache();
            walk.cover_through(scope, until)?;
            return Ok(true);
        }
        if walk.mlp.record(
            scope,
            (index, &self.graph.nodes),
            self.arena,
            self.weights,
            self.nvfp4,
            active_rows,
        )? {
            #[cfg(test)]
            self.track(
                index,
                NodePlan::Fused(classify_mlp_launch(&walk.mlp, index, node, self.arena)),
            );
            self.clear_narrow_cache();
            return Ok(true);
        }
        Ok(false)
    }

    fn clear_narrow_cache(&mut self) {
        if let Some(delegated) = self.delegated.as_deref_mut() {
            delegated.clear_narrow_cache();
        }
    }

    fn record_norm_rope(&self, scope: &Recording<'_>, index: usize) -> Result<Option<usize>> {
        match self.params.rotary {
            RotaryMetadata::Prompt {
                info,
                rotary,
                #[cfg(test)]
                demand,
            } => norm_rope::record_prompt(
                scope,
                (index, self.graph),
                self.arena,
                self.weights,
                (info, rotary),
                #[cfg(test)]
                demand,
            ),
            RotaryMetadata::Ragged { rope_meta } => norm_rope::record_ragged(
                scope,
                (index, self.graph),
                self.arena,
                self.weights,
                rope_meta,
            ),
        }
    }

    fn record_pair(
        &self,
        scope: &Recording<'_>,
        walk: &GraphWalk<'_>,
        index: usize,
        node: &TensorNode,
    ) -> Result<Option<usize>> {
        let Some(second) = self.dense.pair(index) else {
            return Ok(None);
        };
        let paired = &self.graph.nodes[second];
        if walk.omits(second)
            || (self.params.logits.handles_logits() && writes_logits(self.graph, paired))
        {
            return Ok(None);
        }
        let profile = self.device.profile().map_err(error)?;
        Ok(prefill_projection::record_pair(
            scope,
            &self.graph.tensors,
            node,
            paired,
            self.arena,
            (self.weights, profile),
        )?
        .then_some(second))
    }

    fn record_narrow(
        &self,
        scope: &Recording<'_>,
        index: usize,
        node: &TensorNode,
    ) -> Result<bool> {
        if !self.dense.narrow(index) {
            return Ok(false);
        }
        let profile = self.device.profile().map_err(error)?;
        prefill_projection::record_narrow(
            scope,
            &self.graph.tensors,
            node,
            self.arena,
            (self.weights, profile),
        )
    }

    fn record_logits(&mut self, scope: &Recording<'_>, node: &TensorNode) -> Result<bool> {
        if !writes_logits(self.graph, node) {
            return Ok(false);
        }
        match self.params.logits {
            LogitsAction::PromptRow { row, info } => {
                self.clear_narrow_cache();
                prompt_logits::record(
                    scope,
                    node,
                    self.arena,
                    self.weights,
                    self.nvfp4,
                    (row, info),
                )?;
                Ok(true)
            }
            LogitsAction::Fallthrough => Ok(false),
            LogitsAction::RaggedGather(readout) => {
                self.clear_narrow_cache();
                record_ragged_logits(scope, node, self.arena, self.weights, readout)?;
                Ok(true)
            }
        }
    }
}

fn record_ragged_logits(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    weights: &ProgramWeights,
    readout: RaggedReadout<'_>,
) -> Result<()> {
    let columns = arena.get(node.inputs[0]).map_err(error)?.len() / readout.bucket;
    let plan = LastRowsPlan {
        kind: LastRowsKind::Indices,
        lanes: readout.bucket,
        hidden: columns,
    };
    let gathered = readout
        .readout_hidden
        .operand()
        .slice(0..readout.readouts * columns)
        .map_err(error)?;
    if let Ok(input) = arena.activation_bf16(node.inputs[0]) {
        weights
            .kernels
            .projection
            .last_rows_bf16(scope, &plan, gathered, input, readout.readout_rows)
            .map_err(error)
    } else {
        let input = arena.get(node.inputs[0]).map_err(error)?;
        weights
            .kernels
            .projection
            .last_rows(
                scope,
                &plan,
                gathered,
                buffer(&input)?,
                readout.readout_rows,
            )
            .map_err(error)
    }
}
