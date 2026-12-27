//! Shared specialized node emission for width-32+ prompt and ragged bucket captures.
//!
//! Each specialized [`FusedLaunch`] or [`ProjectionPlan`] decided by [`super::lowered::LoweredGraph`]
//! is emitted directly without trial-and-error matching. Only rotary metadata, active-row bounds,
//! and logits handling differ between the two paths.
use super::arena::ActivationArena;
use super::lowered::{FusedLaunch, ProjectionPlan};
use super::norm_rope;
use super::nvfp4_gemm;
use super::prefill_projection;
use super::readout::prompt_logits;
use super::walk::GraphWalk;
use super::weights::ProgramWeights;
use crate::buffers::buffer;
use crate::device::cublaslt::Support;
use crate::device::{CudaDevice, device_error as error};
use crate::kernel_source::runtime::Allocation;
use infer_core::Result;
use infer_cuda_kernels::contract::{Buffer, LastRowsKind, LastRowsPlan, Recording};
use infer_ir::{DataflowGraph, TensorNode};

/// Rotary metadata passed to the fused `Norm -> RoPE` launch.
#[derive(Clone, Copy)]
enum RotaryMetadata<'a> {
    /// Width-32+ prompt capture using `prefill_info` and an optional three-axis rotary table.
    Prompt {
        info: &'a Allocation<i32>,
        rotary: Option<&'a Allocation<i32>>,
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

/// How the specialized emitter handles a lowered logits projection node.
#[derive(Clone, Copy)]
enum LogitsAction<'a> {
    /// Prompt capture projects only the final active row into the one-row logits slot.
    PromptRow {
        row: &'a Allocation<f32>,
        info: &'a Allocation<i32>,
    },
    /// Prompt capture without a one-row logits slot leaves logits to ordinary prompt projection.
    Fallthrough,
    /// Ragged capture gathers active readout hidden rows into `readout_hidden` for the tail rung.
    RaggedGather(RaggedReadout<'a>),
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
    ) -> Result<Self> {
        let logits = row.map_or(LogitsAction::Fallthrough, |row| LogitsAction::PromptRow {
            row,
            info,
        });
        Ok(Self {
            rotary: RotaryMetadata::Prompt { info, rotary },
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

/// Borrowed capture state shared by the specialized prompt and ragged node emitters.
pub(super) struct PromptNodes<'a> {
    pub device: &'a CudaDevice,
    pub graph: &'a DataflowGraph,
    pub weights: &'a ProgramWeights,
    pub arena: &'a ActivationArena,
    pub nvfp4: &'a mut nvfp4_gemm::Workspace,
    pub delegated: Option<&'a mut Support>,
    pub params: PromptNodeParams<'a>,
}

impl PromptNodes<'_> {
    /// Emit a specialized [`FusedLaunch`] decided by `LoweredGraph` for `(index, node)`.
    pub(super) fn emit_fused(
        &mut self,
        scope: &Recording<'_>,
        walk: &mut GraphWalk<'_>,
        index: usize,
        node: &TensorNode,
        launch: FusedLaunch,
    ) -> Result<()> {
        match launch {
            FusedLaunch::NormRope { nodes } => {
                let consumed = self
                    .record_norm_rope(scope, index)?
                    .ok_or_else(|| error("lowered norm-rope declined"))?;
                if consumed != nodes {
                    return Err(error("lowered norm-rope span mismatch"));
                }
                self.clear_narrow_cache();
                walk.cover_through(scope, index + consumed - 1)
            }
            FusedLaunch::QuantizedNorm { nodes, .. } => {
                walk.record_fused_norm(scope, index, self.arena, self.weights, self.nvfp4, nodes)?;
                self.clear_narrow_cache();
                Ok(())
            }
            FusedLaunch::DensePair { second } => {
                let paired = &self.graph.nodes[second];
                let profile = self.device.profile().map_err(error)?;
                if !prefill_projection::record_pair(
                    scope,
                    &self.graph.tensors,
                    node,
                    paired,
                    self.arena,
                    (self.weights, profile),
                )? {
                    return Err(error("lowered dense pair declined"));
                }
                self.clear_narrow_cache();
                walk.cover_through(scope, second)
            }
            FusedLaunch::MultiLinear { nodes } => {
                let active_rows = Some(self.params.active_rows);
                let until = walk
                    .mlp
                    .record_multi_linear(
                        scope,
                        index,
                        self.arena,
                        self.weights,
                        self.nvfp4,
                        active_rows,
                    )?
                    .ok_or_else(|| error("lowered multi-linear declined"))?;
                if until != index + nodes - 1 {
                    return Err(error("lowered multi-linear span mismatch"));
                }
                self.clear_narrow_cache();
                walk.cover_through(scope, until)
            }
            FusedLaunch::MlpGateUp { .. } | FusedLaunch::MlpDown { .. } => {
                let active_rows = Some(self.params.active_rows);
                if !walk.mlp.record(
                    scope,
                    (index, &self.graph.nodes),
                    self.arena,
                    self.weights,
                    self.nvfp4,
                    active_rows,
                )? {
                    return Err(error("lowered MLP launch declined"));
                }
                self.clear_narrow_cache();
                Ok(())
            }
            _ => Err(error("unexpected specialized prompt fused launch")),
        }
    }

    /// Emit a specialized prompt/ragged [`ProjectionPlan`] (`PromptNarrow`, `PromptLogits`, or
    /// `RaggedLogitsGather`), returning `Ok(false)` for `ProjectionPlan::Prompt` so the caller
    /// dispatches `prefill_projection::record_active`.
    pub(super) fn emit_projection(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        plan: ProjectionPlan,
    ) -> Result<bool> {
        match plan {
            ProjectionPlan::PromptNarrow => {
                let profile = self.device.profile().map_err(error)?;
                if !prefill_projection::record_narrow(
                    scope,
                    &self.graph.tensors,
                    node,
                    self.arena,
                    (self.weights, profile),
                )? {
                    return Err(error("lowered prompt narrow projection declined"));
                }
                self.clear_narrow_cache();
                Ok(true)
            }
            ProjectionPlan::PromptLogits => {
                let LogitsAction::PromptRow { row, info } = self.params.logits else {
                    return Err(error("missing prompt logits row for lowered plan"));
                };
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
            ProjectionPlan::RaggedLogitsGather => {
                let LogitsAction::RaggedGather(readout) = self.params.logits else {
                    return Err(error("missing ragged readout for lowered plan"));
                };
                self.clear_narrow_cache();
                record_ragged_logits(scope, node, self.arena, self.weights, readout)?;
                Ok(true)
            }
            ProjectionPlan::Prompt { .. } => Ok(false),
            _ => Err(error("unexpected prompt projection plan")),
        }
    }

    fn clear_narrow_cache(&mut self) {
        if let Some(delegated) = self.delegated.as_deref_mut() {
            delegated.clear_narrow_cache();
        }
    }

    fn record_norm_rope(&self, scope: &Recording<'_>, index: usize) -> Result<Option<usize>> {
        match self.params.rotary {
            RotaryMetadata::Prompt { info, rotary } => norm_rope::record_prompt(
                scope,
                (index, self.graph),
                self.arena,
                self.weights,
                (info, rotary),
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
