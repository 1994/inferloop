//! One pass over a model graph in capture order.
//!
//! Every lowering visits the same nodes and differs only in how it records one. The walk holds
//! what does not differ: which nodes a graph leaves out, which an earlier launch already
//! covered, which activations no launch has written, and where a profile marks its boundaries.
use super::arena::ActivationArena;
use super::nvfp4_gemm::mlp_plan::MlpPlan;
use super::nvfp4_gemm::{self, QuantPairPlan};
use super::prefill_projection::record_fused_norm;
use super::profile::GraphProfile;
use super::weights::ProgramWeights;
use crate::device::{CudaDevice, device_error as error};
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::Recording;
use infer_ir::{DataflowGraph, FusedRun, TensorNode};
use std::collections::{BTreeMap, BTreeSet};

/// How a [`GraphWalk`] prepares fused gated-MLP launches.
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
        absorbed: BTreeSet::new(),
        results: [graph.hidden, graph.logits],
    }
}

/// Drop `mlp` and `unwritten` when `reject` matches any node absorbed by `mlp`.
pub(super) fn clear_mlp_if(
    graph: &DataflowGraph,
    mlp: &mut MlpPlan,
    unwritten: &mut BTreeSet<TensorId>,
    reject: impl Fn(usize, &TensorNode) -> bool,
) {
    if graph
        .nodes
        .iter()
        .enumerate()
        .any(|(index, node)| mlp.absorbs(index) && reject(index, node))
    {
        *mlp = empty_mlp(graph);
        unwritten.clear();
    }
}

/// The nodes of one captured graph, in order, with the launches that cover several of them.
pub(super) struct GraphWalk<'a> {
    graph: &'a DataflowGraph,
    pub mlp: MlpPlan,
    quant: QuantPairPlan,
    omitted: BTreeSet<usize>,
    /// Outputs of covered nodes whose kernel leaves only their codes, or nothing.
    unwritten: BTreeSet<TensorId>,
    profile: Option<&'a mut GraphProfile>,
    next: usize,
}

impl<'a> GraphWalk<'a> {
    /// Plan the fused launches of `graph` over `arena`'s rows, leaving out the nodes `omit` names.
    pub(super) fn new(
        (device, graph): (&CudaDevice, &'a DataflowGraph),
        weights: &ProgramWeights,
        arena: &ActivationArena,
        nvfp4: &mut nvfp4_gemm::Workspace,
        profile: Option<&'a mut GraphProfile>,
        omit: impl Fn(usize, &TensorNode) -> bool,
    ) -> Result<Self> {
        Self::with_mlp(
            (device, graph),
            weights,
            arena,
            nvfp4,
            MlpMerging::Library,
            profile,
            omit,
        )
    }

    /// Plan the fused launches of `graph` over `arena`'s rows with `merging`, leaving out the
    /// nodes `omit` names.
    pub(super) fn with_mlp(
        (device, graph): (&CudaDevice, &'a DataflowGraph),
        weights: &ProgramWeights,
        arena: &ActivationArena,
        nvfp4: &mut nvfp4_gemm::Workspace,
        merging: MlpMerging,
        profile: Option<&'a mut GraphProfile>,
        omit: impl Fn(usize, &TensorNode) -> bool,
    ) -> Result<Self> {
        let mut mlp = MlpPlan::new(graph, weights, (arena.lanes(), &*nvfp4));
        if merging == MlpMerging::Library {
            mlp.prepare_library(device, graph, weights, arena, nvfp4)
                .map_err(error)?;
        }
        let nodes = graph.nodes.iter().enumerate();
        Ok(Self {
            graph,
            quant: QuantPairPlan::new(graph, weights),
            omitted: nodes
                .filter(|&(index, node)| omit(index, node))
                .map(|(index, _)| index)
                .collect(),
            unwritten: mlp.unwritten(&graph.nodes),
            mlp,
            profile,
            next: 0,
        })
    }

    /// Drop the planned MLP fusions before walking when `reject` matches any absorbed node,
    /// leaving every MLP node on its own launch.
    pub(super) fn without_mlp_merging_if(
        mut self,
        reject: impl Fn(usize, &TensorNode) -> bool,
    ) -> Self {
        clear_mlp_if(self.graph, &mut self.mlp, &mut self.unwritten, reject);
        self
    }

    /// The next node to record, with its quantized-activation role entered and its profile
    /// boundary marked. `None` ends the walk and closes the profile.
    pub(super) fn next(
        &mut self,
        scope: &Recording<'_>,
        nvfp4: &mut nvfp4_gemm::Workspace,
    ) -> Result<Option<(usize, &'a TensorNode)>> {
        while let Some(node) = self.graph.nodes.get(self.next) {
            let index = self.next;
            self.next += 1;
            if self.mlp.absorbs(index) {
                continue;
            }
            if self.omits(index) {
                nvfp4.clear_quant_reuse();
                continue;
            }
            nvfp4.enter_quant_node(index, self.quant.role(index));
            self.mark(scope, index)?;
            return Ok(Some((index, node)));
        }
        if let Some(profile) = self.profile.as_mut() {
            profile.finish(scope)?;
        }
        Ok(None)
    }

    /// Whether this graph leaves node `index` out.
    pub(super) fn omits(&self, index: usize) -> bool {
        self.omitted.contains(&index)
    }

    /// Whether node `index` produces or consumes a shared quantized activation.
    pub(super) fn quantizes(&self, index: usize) -> bool {
        self.quant.role(index).is_some()
    }

    /// Whether every input of the fused run that opens at `index` has been written.
    pub(super) fn readable(&self, index: usize) -> bool {
        self.unwritten.is_empty()
            || FusedRun::at(self.graph, index)
                .is_none_or(|run| run.inputs().iter().all(|id| !self.unwritten.contains(id)))
    }

    /// Resume after node `last`, which the launch just recorded covered.
    pub(super) fn cover_through(&mut self, scope: &Recording<'_>, last: usize) -> Result<()> {
        while self.next <= last {
            self.mark(scope, self.next)?;
            self.next += 1;
        }
        Ok(())
    }

    /// Record the norm at `index` inside the quantizer of the projection it feeds; false when it
    /// keeps its own launch.
    pub(super) fn fused_norm(
        &mut self,
        scope: &Recording<'_>,
        index: usize,
        arena: &ActivationArena,
        weights: &ProgramWeights,
        nvfp4: &mut nvfp4_gemm::Workspace,
    ) -> Result<bool> {
        let nodes = &self.graph.nodes;
        let Some(fused) = self.mlp.fused_norm((index, nodes), arena, weights, nvfp4)? else {
            return Ok(false);
        };
        record_fused_norm(scope, fused, weights, nvfp4)?;
        self.unwritten.extend(fused.unwritten(nodes));
        if let Some(last) = fused.absorbed_node() {
            self.cover_through(scope, last)?;
        }
        Ok(true)
    }

    fn mark(&mut self, scope: &Recording<'_>, index: usize) -> Result<()> {
        match (self.profile.as_mut(), self.graph.nodes.get(index)) {
            (Some(profile), Some(node)) => profile.boundary(scope, index, node),
            _ => Ok(()),
        }
    }
}

/// Whether `node` writes the graph's logits.
pub(super) fn writes_logits(graph: &DataflowGraph, node: &TensorNode) -> bool {
    node.outputs.iter().any(|id| Some(*id) == graph.logits)
}
