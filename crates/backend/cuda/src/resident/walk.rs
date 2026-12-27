//! One pass over a model graph in capture order, driven by a pure [`LoweredGraph`].
//!
//! Every lowering visits the same nodes and differs only in how it emits each [`NodePlan`]. The
//! walk holds what does not differ: skipping omitted or covered nodes from [`LoweredGraph`],
//! tracking quantized-activation CSE roles, and marking profile boundaries.
use super::arena::ActivationArena;
use super::capture::{Capture, CaptureMode, RunState};
use super::lowered::facts::{ModelFacts, PreparedFacts};
use super::lowered::{LoweredGraph, LoweringMode, NodePlan};
use super::nvfp4_gemm::mlp_plan::MlpPlan;
use super::nvfp4_gemm::{self, QuantPairPlan, QuantPairRole};
use super::prefill_projection::record_fused_norm;
use super::profile::{GraphProfile, SlotProfile};
use super::recurrent_lowering::Lowering as RecurrentLowering;
use super::weights::ProgramWeights;
use crate::device::{CudaDevice, device_error as error};
use infer_core::Result;
use infer_cuda_kernels::contract::Recording;
use infer_ir::{DataflowGraph, TensorNode};
use infer_kernel_api::abi::NodeArgs;
use std::collections::{BTreeMap, BTreeSet};

/// How a capture prepares fused gated-MLP bindings before lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MlpMerging {
    /// Plan fused gated MLPs and prepare library-backed NVFP4 MLPs when eligible.
    Library,
    /// Plan fused gated MLPs without preparing library-backed NVFP4 MLPs.
    Resident,
}

const fn empty_mlp(graph: &DataflowGraph) -> MlpPlan {
    MlpPlan {
        swiglu: BTreeMap::new(),
        fused: BTreeMap::new(),
        fused_downs: BTreeSet::new(),
        native_swiglu: BTreeMap::new(),
        native_swiglu_downs: BTreeSet::new(),
        library: BTreeMap::new(),
        library_downs: BTreeSet::new(),
        multi_linear: BTreeMap::new(),
        results: [graph.hidden, graph.logits],
    }
}

/// Whether a [`GraphWalk`] plans capture-local quantized-activation reuse across adjacent
/// projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QuantReuse {
    Enabled,
    Disabled,
}

/// The nodes of one captured graph, in order, driven by a precomputed [`LoweredGraph`].
pub(super) struct GraphWalk<'a> {
    graph: &'a DataflowGraph,
    lowered: LoweredGraph,
    pub mlp: MlpPlan,
    quant: Option<QuantPairPlan>,
    profile: Option<&'a mut GraphProfile>,
    next: usize,
}

impl<'a> GraphWalk<'a> {
    /// Prepare fused gated-MLP bindings (and library NVFP4 workspace plans when `merging` is
    /// [`MlpMerging::Library`]) before capturing workspace facts into [`LoweredGraph`].
    pub(super) fn prepare_mlp(
        (device, graph): (&CudaDevice, &DataflowGraph),
        weights: &ProgramWeights,
        arena: &ActivationArena,
        nvfp4: &mut nvfp4_gemm::Workspace,
        merging: MlpMerging,
    ) -> Result<MlpPlan> {
        let mut mlp = MlpPlan::new(graph, weights, (arena.lanes(), &*nvfp4));
        if merging == MlpMerging::Library {
            mlp.prepare_library(device, graph, weights, arena, nvfp4)
                .map_err(error)?;
        }
        Ok(mlp)
    }

    /// Walk `graph` following `lowered` with prepared MLP bindings `mlp`.
    pub(super) fn from_lowered(
        graph: &'a DataflowGraph,
        weights: &ProgramWeights,
        lowered: LoweredGraph,
        mlp: MlpPlan,
        quant_reuse: QuantReuse,
        profile: Option<&'a mut GraphProfile>,
    ) -> Self {
        Self {
            graph,
            lowered,
            mlp,
            quant: (quant_reuse == QuantReuse::Enabled).then(|| QuantPairPlan::new(graph, weights)),
            profile,
            next: 0,
        }
    }

    /// Walk `graph` following `lowered` without MLP bindings.
    pub(super) fn unmerged(
        graph: &'a DataflowGraph,
        weights: &ProgramWeights,
        lowered: LoweredGraph,
        quant_reuse: QuantReuse,
        profile: Option<&'a mut GraphProfile>,
    ) -> Self {
        Self::from_lowered(
            graph,
            weights,
            lowered,
            empty_mlp(graph),
            quant_reuse,
            profile,
        )
    }

    /// The next node to emit and its [`NodePlan`], with its quantized-activation role entered and
    /// its profile boundary marked. `None` ends the walk and closes the profile.
    pub(super) fn next(
        &mut self,
        scope: &Recording<'_>,
        nvfp4: &mut nvfp4_gemm::Workspace,
    ) -> Result<Option<(usize, &'a TensorNode, NodePlan)>> {
        while let Some(node) = self.graph.nodes.get(self.next) {
            let index = self.next;
            self.next += 1;
            let plan = self
                .lowered
                .node(index)
                .ok_or_else(|| error("lowered graph length mismatch"))?;
            match plan {
                NodePlan::Covered { .. } => continue,
                NodePlan::Omitted => {
                    nvfp4.clear_quant_reuse();
                    continue;
                }
                _ => {}
            }
            nvfp4.enter_quant_node(index, self.quant_role(index));
            self.mark(scope, index)?;
            return Ok(Some((index, node, plan)));
        }
        if let Some(profile) = self.profile.as_mut() {
            profile.finish(scope)?;
        }
        Ok(None)
    }

    /// Quantized-activation CSE role of node `index`, when this walk plans quantization reuse.
    fn quant_role(&self, index: usize) -> Option<QuantPairRole> {
        self.quant.as_ref().and_then(|plan| plan.role(index))
    }

    /// Pre-lowered kernel ABI arguments for node `index`.
    pub(super) fn args(&self, index: usize) -> Result<&NodeArgs> {
        self.lowered
            .args(index)
            .ok_or_else(|| error("missing lowered node args"))
    }

    /// Pre-lowered kernel ABI arguments for every node in graph order.
    pub(super) fn all_args(&self) -> &[Option<NodeArgs>] {
        self.lowered.all_args()
    }

    /// Resume after node `last`, which the launch just recorded covered.
    pub(super) fn cover_through(&mut self, scope: &Recording<'_>, last: usize) -> Result<()> {
        while self.next <= last {
            self.mark(scope, self.next)?;
            self.next += 1;
        }
        Ok(())
    }

    /// Record the lowered quantizer-fused norm at `index`, covering `expected_nodes` graph nodes.
    pub(super) fn record_fused_norm(
        &mut self,
        scope: &Recording<'_>,
        index: usize,
        arena: &ActivationArena,
        weights: &ProgramWeights,
        nvfp4: &mut nvfp4_gemm::Workspace,
        expected_nodes: usize,
    ) -> Result<()> {
        let fused = self
            .mlp
            .fused_norm((index, self.graph), arena, weights, nvfp4)?
            .ok_or_else(|| error("lowered quantized norm declined"))?;
        let covered = if fused.absorbed_node().is_some() {
            2
        } else {
            1
        };
        if covered != expected_nodes {
            return Err(error("lowered quantized norm span mismatch"));
        }
        record_fused_norm(scope, fused, weights, nvfp4)?;
        if let Some(last) = fused.absorbed_node() {
            self.cover_through(scope, last)?;
        }
        Ok(())
    }

    fn mark(&mut self, scope: &Recording<'_>, index: usize) -> Result<()> {
        match (self.profile.as_mut(), self.graph.nodes.get(index)) {
            (Some(profile), Some(node)) => profile.boundary(scope, index, node),
            _ => Ok(()),
        }
    }
}

/// Whether `node` writes the graph's logits.
pub(in crate::resident) fn writes_logits(graph: &DataflowGraph, node: &TensorNode) -> bool {
    node.outputs.iter().any(|id| Some(*id) == graph.logits)
}

impl Capture<'_> {
    fn lower_program(&self, graph: &DataflowGraph, skip_logits: bool) -> Result<LoweredGraph> {
        let lanes = self.arena.lanes();
        let profile = self.device.profile().map_err(error)?;
        let mut model = ModelFacts::from_weights(self.weights, profile);
        model.activation_dtype = self.arena.dtype();
        let mut prepared =
            PreparedFacts::from_workspaces(graph, &model, self.nvfp4, self.attention, lanes);
        prepared.populate_program_states(
            graph,
            &model,
            self.states,
            self.fp8_states,
            &BTreeSet::new(),
        );
        let mode = if self.mode == CaptureMode::Prefill {
            prepared.populate_prefill_attention(
                graph,
                &model,
                self.attention,
                self.states,
                self.fp8_states,
                (lanes, self.capacity),
            );
            LoweringMode::Prompt {
                lanes,
                include_logits: !skip_logits,
                profiled: false,
                single_row_logits: false,
                has_external_rows: false,
                external_rows_len: 0,
                has_media_features: false,
                retained: None,
            }
        } else {
            LoweringMode::Flat { skip_logits }
        };
        LoweredGraph::lower(graph, &model, &prepared, &mode)
    }

    /// Record every node of a program graph through [`GraphWalk`] driven by [`LoweredGraph`],
    /// optionally skipping the logits-producing node.
    pub(super) fn record_program(
        &mut self,
        graph: &DataflowGraph,
        skip_logits: bool,
        profile: Option<&mut SlotProfile>,
    ) -> Result<()> {
        let lowered = self.lower_program(graph, skip_logits)?;
        let quant_reuse = if self.mode == CaptureMode::Flat {
            QuantReuse::Enabled
        } else {
            QuantReuse::Disabled
        };
        let mut walk = GraphWalk::unmerged(
            graph,
            self.weights,
            lowered,
            quant_reuse,
            profile.map(SlotProfile::graph),
        );
        self.nvfp4.begin_quant_capture();
        self.attention.begin_prefill_capture();
        let result = (|| {
            while let Some((index, node, plan)) = walk.next(self.scope, self.nvfp4)? {
                match plan {
                    NodePlan::Fused(launch) => {
                        let (kind, expected) = launch
                            .fused_run()
                            .ok_or_else(|| error("unexpected flat fused launch"))?;
                        let covered = self.record_fused_run(
                            graph,
                            index,
                            walk.all_args(),
                            kind,
                            RunState::Owned,
                        )?;
                        if covered != expected {
                            return Err(error("lowered flat fused run span mismatch"));
                        }
                        self.nvfp4.clear_quant_reuse();
                        walk.cover_through(self.scope, index + covered - 1)?;
                    }
                    NodePlan::Attention(attn_plan) => {
                        let lowering = attn_plan
                            .capture_lowering()
                            .ok_or_else(|| error("unexpected flat attention plan"))?;
                        self.record_attention_lowering(node, lowering)?;
                    }
                    NodePlan::Recurrent(_) => {
                        let args = walk.args(index)?;
                        self.record_recurrent_lowering(node, args, RecurrentLowering::Step)?;
                    }
                    NodePlan::Projection(_) | NodePlan::Batched | NodePlan::PerLane => {
                        let args = walk.args(index)?;
                        self.record(node, args)?;
                    }
                    NodePlan::Omitted | NodePlan::Covered { .. } => {}
                }
            }
            Ok(())
        })();
        self.attention.end_prefill_capture();
        self.nvfp4.end_quant_capture();
        result
    }
}
