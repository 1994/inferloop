//! Pure load-time graph lowering (`LoweredGraph`) across every CUDA capture mode.
//!
//! Computes a complete [`NodePlan`] table from immutable load/prep inputs ([`DataflowGraph`],
//! [`ModelFacts`], [`PreparedFacts`], and [`LoweringMode`]) without touching live device buffers,
//! mutable workspaces, or CUDA stream recordings.
mod cells;
pub(in crate::resident) mod facts;
mod fused;
mod mlp;
mod nodes;
#[cfg(test)]
mod tests;

use crate::constants::KV_BLOCK_TOKENS;
use crate::resident::arena::ArenaLayout;
use crate::resident::attention_lowering::{LanesBacking, Lowering as AttentionLowering};
use crate::resident::capture::{CaptureMode, FusedRunKind, RunState, quant_blocks_fused_run};
use crate::resident::nvfp4_gemm::mlp_plan::linear_input;
use crate::resident::nvfp4_gemm::{QuantPairPlan, QuantPairRole};
use crate::resident::prefill_projection::DensePlan;
use crate::resident::projection_lowering::Mode as ProjectionMode;
use crate::resident::recurrent_lowering::Block as RecurrentBlock;
use cells::{cuda_catalog, resolve_graph_cells};
use facts::{ModelFacts, PreparedFacts, is_ple_embedding};
use fused::{
    check_dense_narrow, check_dense_pair, check_draft_fusion, check_norm_rope, lower_fused_run,
};
use infer_core::{Result, TensorId};
use infer_ir::kernel_catalog::{CellProvenance, CellTarget, KernelCatalog};
use infer_ir::{DataflowGraph, FusedRun, TensorNode, TensorOp};
use infer_kernel_api::abi::{NodeArgs, PageGeometry};
use mlp::{PureMlpMerging, PureMlpPlan};
use nodes::{
    lower_flat_node, lower_linear_kind, lower_prompt_node, lower_ragged_node,
    lower_self_draft_node, lower_slot_node, lower_slot_verify_node, lower_verify_pair_node,
};
use std::collections::{BTreeMap, BTreeSet};

/// Leading nodes checked for quantized-activation roles on a prompt routed-expert run.
const ROUTED_RUN_ROLES: usize = 2;

/// Complete, pure lowering plan for every node in a [`DataflowGraph`] under one capture mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::resident) struct LoweredGraph {
    nodes: Box<[NodePlan]>,
    cells: Box<[Option<CellProvenance>]>,
    args: Box<[Option<NodeArgs>]>,
    lanes: usize,
    is_prompt: bool,
}

impl LoweredGraph {
    /// Lower `graph` for `mode` using only pure load/prep inputs and the process CUDA catalog.
    ///
    /// # Errors
    /// Fails when arena layout planning or an operator's geometry validation fails.
    pub(in crate::resident) fn lower(
        graph: &DataflowGraph,
        model: &ModelFacts,
        prepared: &PreparedFacts,
        mode: &LoweringMode,
    ) -> Result<Self> {
        Self::lower_with_catalog(
            graph,
            model,
            prepared,
            mode,
            cuda_catalog(),
            model.cell_target.as_ref(),
        )
    }

    /// Lower `graph` for `mode`, resolving catalog cell provenance against an explicit `catalog`
    /// and `target` (or skipping cell resolution when either is `None`).
    ///
    /// # Errors
    /// Fails when arena layout planning or an operator's geometry validation fails.
    pub(in crate::resident) fn lower_with_catalog(
        graph: &DataflowGraph,
        model: &ModelFacts,
        prepared: &PreparedFacts,
        mode: &LoweringMode,
        catalog: Option<&KernelCatalog>,
        target: Option<&CellTarget>,
    ) -> Result<Self> {
        let (nodes, lanes, is_prompt) = lower_mode(graph, model, prepared, mode)?;
        let nodes = nodes.into_boxed_slice();
        let cells = resolve_graph_cells(graph, &nodes, model, prepared, mode, catalog, target);
        let args = lower_node_args(graph);
        Ok(Self {
            nodes,
            cells,
            args,
            lanes,
            is_prompt,
        })
    }

    /// Lowered plan for every node in graph order.
    #[cfg(test)]
    #[must_use]
    pub(in crate::resident) fn nodes(&self) -> &[NodePlan] {
        &self.nodes
    }

    /// Lowered plan for node `index`, if in bounds.
    #[must_use]
    pub(in crate::resident) fn node(&self, index: usize) -> Option<NodePlan> {
        self.nodes.get(index).copied()
    }

    /// Resolved catalog cell and provenance for node `index`, if it belongs to a catalog family.
    #[must_use]
    pub(in crate::resident) fn cell(&self, index: usize) -> Option<CellProvenance> {
        self.cells.get(index).copied().flatten()
    }

    /// Resolved catalog cells for every node in graph order.
    #[cfg(test)]
    #[must_use]
    pub(in crate::resident) fn cells(&self) -> &[Option<CellProvenance>] {
        &self.cells
    }

    /// Pre-lowered kernel ABI scalar/shape arguments for node `index`, if available.
    #[must_use]
    pub(in crate::resident) fn args(&self, index: usize) -> Option<&NodeArgs> {
        self.args.get(index).and_then(Option::as_ref)
    }

    /// Pre-lowered kernel ABI scalar/shape arguments for every node in graph order.
    #[must_use]
    pub(in crate::resident) fn all_args(&self) -> &[Option<NodeArgs>] {
        &self.args
    }

    /// Pure projection lowering for a linear node at `index`, derived from this lowered graph's
    /// plan and capture width. Returns `None` when `index` is not a loaded linear projection.
    #[must_use]
    pub(in crate::resident) fn linear_lowering(
        &self,
        index: usize,
        graph: &DataflowGraph,
        model: &ModelFacts,
    ) -> Option<LinearLowering> {
        let plan = self.node(index)?;
        let node = graph.nodes.get(index)?;
        if !node.states.is_empty() || node.outputs.len() != 1 {
            return None;
        }
        let _ = linear_input(node)?;
        let &fact = node
            .inputs
            .get(1)
            .and_then(|id| model.projections.get(id))?;
        let [outputs, _] = fact.shape;
        let columns = fact.logical_columns();
        let (mode, rows) = if matches!(plan, NodePlan::Projection(ProjectionPlan::PromptLogits)) {
            (ProjectionMode::Logits, 1)
        } else if self.is_prompt {
            (ProjectionMode::Prompt, self.lanes)
        } else {
            (ProjectionMode::Single, 1)
        };
        Some(lower_linear_kind(fact, mode, [rows, outputs, columns]))
    }

    /// Number of lowered graph nodes.
    #[cfg(test)]
    #[must_use]
    pub(in crate::resident) const fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the lowered graph has zero nodes.
    #[cfg(test)]
    #[must_use]
    pub(in crate::resident) const fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

/// Per-node lowering decision produced by [`LoweredGraph::lower`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum NodePlan {
    /// This graph does not record this node.
    Omitted,
    /// Covered by another node's fused launch starting at `by`.
    Covered { by: usize },
    /// A fused kernel starting at this node.
    Fused(FusedLaunch),
    /// A standalone linear projection launch.
    Projection(ProjectionPlan),
    /// An attention launch.
    Attention(AttentionPlan),
    /// A recurrent or convolution launch.
    Recurrent(RecurrentPlan),
    /// One whole-batch launch over every row in the arena.
    Batched,
    /// One launch per lane / row.
    PerLane,
}

/// Fused kernel variant recorded at a [`NodePlan::Fused`] node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum FusedLaunch {
    StreamGateProjection { nodes: usize },
    DenseGroup { nodes: usize },
    NormedMix { nodes: usize },
    NormedGroup { nodes: usize },
    MoeFusedRun { nodes: usize },
    StreamResidualFusedRun { nodes: usize },
    ResidualNorm { nodes: usize },
    ResidualProjection { nodes: usize },
    NormRope { nodes: usize },
    ProductRun { nodes: usize },
    AttentionInputBatch { nodes: usize },
    QuantizedNorm { nodes: usize, kind: NormFusionKind },
    DensePair { second: usize },
    MultiLinear { nodes: usize },
    MlpGateUp { kind: MlpGateUpKind },
    MlpDown { kind: MlpDownKind },
    DraftFusion { wide: bool },
}

impl FusedLaunch {
    /// Underlying [`FusedRunKind`] and covered node count when this launch is a `FusedRun` entry.
    #[must_use]
    pub(in crate::resident) const fn fused_run(self) -> Option<(FusedRunKind, usize)> {
        match self {
            Self::StreamGateProjection { nodes } => {
                Some((FusedRunKind::StreamGateProjection, nodes))
            }
            Self::DenseGroup { nodes } => Some((FusedRunKind::DenseGroup, nodes)),
            Self::NormedMix { nodes } => Some((FusedRunKind::NormedMix, nodes)),
            Self::NormedGroup { nodes } => Some((FusedRunKind::NormedGroup, nodes)),
            Self::MoeFusedRun { nodes } => Some((FusedRunKind::MoeFusedRun, nodes)),
            Self::ResidualNorm { nodes } => Some((FusedRunKind::ResidualNorm, nodes)),
            Self::ResidualProjection { nodes } => Some((FusedRunKind::ResidualProjection, nodes)),
            Self::StreamResidualFusedRun { nodes } => {
                Some((FusedRunKind::StreamResidualFusedRun, nodes))
            }
            Self::NormRope { nodes } => Some((FusedRunKind::NormRopeFlat, nodes)),
            Self::ProductRun { nodes } => Some((FusedRunKind::ProductRun, nodes)),
            Self::AttentionInputBatch { nodes } => Some((FusedRunKind::AttentionInputBatch, nodes)),
            Self::QuantizedNorm { .. }
            | Self::DensePair { .. }
            | Self::MultiLinear { .. }
            | Self::MlpGateUp { .. }
            | Self::MlpDown { .. }
            | Self::DraftFusion { .. } => None,
        }
    }
}

/// Quantizer-fused norm variant (mirroring `norm_lowering::Fusion` without float payload).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum NormFusionKind {
    Fp4,
    Maximum,
    Fp8Block,
}

/// Gate + up fused MLP variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum MlpGateUpKind {
    LegacySwiglu,
    NativeNvfp4,
    LibraryNvfp4,
}

/// Down-projection fused MLP variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum MlpDownKind {
    FusedPrequantized,
    LibraryPrequantized,
    NativePrequantized,
    Swiglu,
    SwigluFp8Bf16,
}

/// Pure projection kernel family produced by `projection_lowering::lower` for one linear node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum LinearLowering {
    Matvec,
    PoolDense,
    Rows,
    PromptDense { delegated: bool },
    Fp8Token { logits_row: bool },
    Fp4,
    PromptFp8,
    PromptFp4,
    PromptGrouped,
    Fallback,
}

/// Standalone linear projection lowering plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum ProjectionPlan {
    /// Single-row flat decode (`Capture::linear` / `linear_bf16`).
    Single { bf16_input: bool },
    /// In-place slot/batched projection (`batch_projection::record_slots`).
    Slots {
        bf16_input: bool,
        vendor: bool,
        arithmetic_rows: Option<usize>,
        lora_overlay: bool,
    },
    /// Gathered verification rows (`batch_projection::record`).
    GatheredRows,
    /// Narrow prompt dense rung (`prefill_projection::record_narrow`).
    PromptNarrow,
    /// Final-row prompt vocabulary projection (`prompt_logits::record`).
    PromptLogits,
    /// Ragged readout hidden-row gather for logits (`prompt_nodes::record_ragged_logits`).
    RaggedLogitsGather,
    /// Prompt or ragged active-row projection (`prefill_projection::record_active`).
    Prompt { bf16_input: bool },
}

/// Per-lane attention variant emitted when a batched mode falls back to per-lane attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum PerLaneAttentionKind {
    Decode,
    Split,
    Biased,
    Sparse,
}

impl PerLaneAttentionKind {
    /// Capture-side attention lowering for one per-lane attention invocation.
    #[must_use]
    pub(in crate::resident) const fn capture_lowering(self) -> AttentionLowering {
        match self {
            Self::Decode => AttentionLowering::Decode,
            Self::Split => AttentionLowering::Split,
            Self::Biased => AttentionLowering::PerLane,
            Self::Sparse => AttentionLowering::Sparse,
        }
    }
}

/// Attention lowering plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum AttentionPlan {
    Split,
    Decode,
    Lanes {
        backing: LanesBacking,
        stacked: bool,
    },
    Grouped,
    Sparse {
        shared_index: bool,
    },
    Biased,
    Prefill(PrefillAttentionKind),
    PerLane(PerLaneAttentionKind),
    Ragged,
    Tree,
}

impl AttentionPlan {
    /// Capture-side attention lowering for single-lane decode or prompt prefill attention.
    #[must_use]
    pub(in crate::resident) const fn capture_lowering(self) -> Option<AttentionLowering> {
        match self {
            Self::Split => Some(AttentionLowering::Split),
            Self::Decode => Some(AttentionLowering::Decode),
            Self::Biased => Some(AttentionLowering::PerLane),
            Self::Sparse { .. } => Some(AttentionLowering::Sparse),
            Self::Prefill(kind) => Some(kind.capture_lowering()),
            Self::PerLane(kind) => Some(kind.capture_lowering()),
            Self::Lanes { .. } | Self::Grouped | Self::Ragged | Self::Tree => None,
        }
    }
}

/// Prompt prefill dense attention kernel family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum PrefillAttentionKind {
    Mma,
    Simt,
    Tiled(usize),
    Prefill,
    Bf16Mma,
    Bf16Prefill,
}

impl PrefillAttentionKind {
    /// Capture-side prefill attention lowering for `Capture::record_attention_lowering`.
    #[must_use]
    pub(in crate::resident) const fn capture_lowering(self) -> AttentionLowering {
        match self {
            Self::Mma | Self::Bf16Mma => AttentionLowering::Mma,
            Self::Simt => AttentionLowering::Simt,
            Self::Tiled(tile) => AttentionLowering::Tiled(tile),
            Self::Prefill | Self::Bf16Prefill => AttentionLowering::Prefill,
        }
    }
}

/// Recurrent and convolution lowering plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum RecurrentPlan {
    ConvStep,
    ConvLanes,
    DeltaStep,
    DeltaLanes,
    ShortConv,
    DilatedConv,
    ConvPrefill,
    DeltaChunked { block: RecurrentBlock, wy: bool },
    SlotVerify(SlotVerifyRecurrentKind),
    RaggedConv,
    RaggedDelta,
    TreeConv { stage: bool },
    TreeDelta { stage: bool },
}

/// Slot-verify pooled recurrent dispatch order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum SlotVerifyRecurrentKind {
    Replay,
    ConvStaged,
    DeltaStaged,
    ConvBatch,
    DeltaBatch,
    FusedPerSlot,
}

/// Slice of nodes held by one slot-verify section (mirroring `slot_batch::verify::Section`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) struct VerifySection {
    pub start: usize,
    pub end: usize,
    pub embeds: bool,
}

impl VerifySection {
    /// Section covering the entire graph.
    #[cfg(test)]
    #[must_use]
    pub(in crate::resident) const fn all(node_count: usize) -> Self {
        Self {
            start: 0,
            end: node_count,
            embeds: true,
        }
    }

    /// Whether this section records node `index` with PLE-embedding flag `embedding`.
    #[must_use]
    pub(in crate::resident) const fn holds(self, index: usize, embedding: bool) -> bool {
        if embedding {
            self.embeds
        } else {
            index >= self.start && index < self.end
        }
    }
}

/// Capture mode parameters for [`LoweredGraph::lower`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::resident) enum LoweringMode {
    /// Single-lane program capture (`walk.rs::record_program`).
    Flat { skip_logits: bool },
    /// Slot-pool decode capture (`batch/slots.rs::capture_slots`).
    Slots {
        lanes: usize,
        read_logits: bool,
        profiled: bool,
        has_external_rows: bool,
    },
    /// Pooled slot-verification capture (`slot_batch/verify.rs::capture_slot_verify`).
    SlotVerify {
        slots: usize,
        verify: usize,
        full_pool_slots: usize,
        include_logits: bool,
        section: VerifySection,
        fused_recurrent: bool,
    },
    /// Verification / small-batch pair capture (`batch/verify_pair.rs::capture`).
    VerifyPair {
        lanes: usize,
        prefill: Option<bool>,
        shared_arena: bool,
    },
    /// Width-32+ prompt capture (`batch/prompt.rs::capture32`).
    Prompt {
        lanes: usize,
        include_logits: bool,
        profiled: bool,
        single_row_logits: bool,
        has_external_rows: bool,
        external_rows_len: usize,
        has_media_features: bool,
        retained: Option<BTreeSet<usize>>,
    },
    /// Ragged bucket capture (`ragged_program.rs::capture_bucket`).
    Ragged { bucket: usize },
    /// Self-draft tree pass capture (`self_draft/graph.rs::capture_pass`).
    SelfDraft {
        slots: usize,
        budget: usize,
        is_draft: bool,
        include_logits: bool,
        lora_targets: BTreeSet<TensorId>,
    },
}

pub(in crate::resident) fn lower_node_args(graph: &DataflowGraph) -> Box<[Option<NodeArgs>]> {
    let specs: BTreeMap<_, _> = graph
        .tensors
        .iter()
        .map(|spec| (spec.id, spec.clone()))
        .collect();
    let pages = PageGeometry {
        page_tokens: KV_BLOCK_TOKENS,
        pool_pages: 0,
    };
    graph
        .nodes
        .iter()
        .map(|node| NodeArgs::lower_unencoded(node, &specs, pages).ok())
        .collect()
}

fn lower_mode(
    graph: &DataflowGraph,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    mode: &LoweringMode,
) -> Result<(Vec<NodePlan>, usize, bool)> {
    match mode {
        LoweringMode::Flat { skip_logits } => {
            Ok((lower_flat(graph, model, prepared, *skip_logits)?, 1, false))
        }
        LoweringMode::Slots {
            lanes,
            read_logits,
            profiled,
            has_external_rows,
        } => Ok((
            lower_slots(
                graph,
                model,
                prepared,
                (*lanes, *read_logits, *profiled, *has_external_rows),
            )?,
            *lanes,
            false,
        )),
        LoweringMode::SlotVerify {
            slots,
            verify,
            full_pool_slots,
            include_logits,
            section,
            fused_recurrent,
        } => Ok((
            lower_slot_verify(
                graph,
                model,
                prepared,
                (*slots, *verify, *full_pool_slots),
                (*include_logits, *section, *fused_recurrent),
            )?,
            slots * verify,
            false,
        )),
        LoweringMode::VerifyPair {
            lanes,
            prefill,
            shared_arena,
        } => Ok((
            lower_verify_pair(graph, model, prepared, (*lanes, *prefill, *shared_arena))?,
            *lanes,
            false,
        )),
        LoweringMode::Prompt {
            lanes,
            include_logits,
            profiled,
            single_row_logits,
            has_external_rows,
            external_rows_len,
            has_media_features,
            retained,
        } => Ok((
            lower_prompt(
                graph,
                model,
                prepared,
                (*lanes, *include_logits, *profiled, *single_row_logits),
                (*has_external_rows, *external_rows_len, *has_media_features),
                retained.as_ref(),
            )?,
            *lanes,
            true,
        )),
        LoweringMode::Ragged { bucket } => Ok((
            lower_ragged(graph, model, prepared, *bucket)?,
            *bucket,
            true,
        )),
        LoweringMode::SelfDraft {
            slots,
            budget,
            is_draft,
            include_logits,
            lora_targets,
        } => Ok((
            lower_self_draft(
                graph,
                model,
                prepared,
                (*slots, *budget, *is_draft, *include_logits),
                lora_targets,
            )?,
            slots * budget,
            false,
        )),
    }
}

fn writes_logits(graph: &DataflowGraph, node: &TensorNode) -> bool {
    node.outputs.iter().any(|id| Some(*id) == graph.logits)
}

fn readable_run(graph: &DataflowGraph, index: usize, unwritten: &BTreeSet<TensorId>) -> bool {
    unwritten.is_empty()
        || FusedRun::at(graph, index)
            .is_none_or(|run| run.inputs().iter().all(|id| !unwritten.contains(id)))
}

fn mark_covered(plans: &mut [NodePlan], start: usize, last: usize) {
    for plan in &mut plans[start + 1..=last] {
        *plan = NodePlan::Covered { by: start };
    }
}

fn lower_flat(
    graph: &DataflowGraph,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    skip_logits: bool,
) -> Result<Vec<NodePlan>> {
    let layout = ArenaLayout::plan(graph, 1, None, model.activation_dtype)?;
    let quant = QuantPairPlan::from_contracts(
        graph,
        |id| model.is_constant(id),
        |id| model.projections.get(&id).and_then(|f| f.quant_kind()),
    );
    let mut plans = vec![NodePlan::Omitted; graph.nodes.len()];
    let mut index = 0;
    while index < graph.nodes.len() {
        let node = &graph.nodes[index];
        if skip_logits && writes_logits(graph, node) {
            plans[index] = NodePlan::Omitted;
            index += 1;
            continue;
        }
        let blocks_run = |member| {
            quant_blocks_fused_run(
                CaptureMode::Flat,
                1,
                quant.role(member).map(QuantPairRole::kind),
            )
        };
        if !blocks_run(index)
            && !blocks_run(index + 1)
            && let Some((launch, covered)) = lower_fused_run(
                graph,
                index,
                CaptureMode::Flat,
                RunState::Owned,
                &layout,
                model,
                prepared,
            )
        {
            plans[index] = NodePlan::Fused(launch);
            let last = index + covered - 1;
            mark_covered(&mut plans, index, last);
            index = last + 1;
            continue;
        }
        plans[index] = lower_flat_node(node, &layout, model, prepared)?;
        index += 1;
    }
    Ok(plans)
}

fn lower_slots(
    graph: &DataflowGraph,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    (lanes, read_logits, profiled, has_external_rows): (usize, bool, bool, bool),
) -> Result<Vec<NodePlan>> {
    let layout = ArenaLayout::plan(graph, lanes, None, model.activation_dtype)?;
    let mlp = PureMlpPlan::plan(graph, &layout, model, prepared, PureMlpMerging::Library);
    let quant = QuantPairPlan::from_contracts(
        graph,
        |id| model.is_constant(id),
        |id| model.projections.get(&id).and_then(|f| f.quant_kind()),
    );
    let mut unwritten = mlp.unwritten.clone();
    let mode = if lanes == 1 {
        CaptureMode::Flat
    } else {
        CaptureMode::Pooled
    };
    let mut plans = vec![NodePlan::Omitted; graph.nodes.len()];
    let mut index = 0;
    while index < graph.nodes.len() {
        let node = &graph.nodes[index];
        if let Some(owner) = mlp.absorbed_by(index) {
            plans[index] = NodePlan::Covered { by: owner };
            index += 1;
            continue;
        }
        if !read_logits && writes_logits(graph, node) {
            plans[index] = NodePlan::Omitted;
            index += 1;
            continue;
        }
        if let Some((nodes, kind, maybe_unwritten)) =
            mlp.check_fused_norm(index, graph, &layout, model, prepared)
        {
            if let Some(id) = maybe_unwritten {
                unwritten.insert(id);
            }
            plans[index] = NodePlan::Fused(FusedLaunch::QuantizedNorm { nodes, kind });
            let last = index + nodes - 1;
            mark_covered(&mut plans, index, last);
            index = last + 1;
            continue;
        }
        if !profiled
            && quant.role(index).is_none()
            && quant.role(index + 1).is_none()
            && readable_run(graph, index, &unwritten)
            && let Some((launch, covered)) = lower_fused_run(
                graph,
                index,
                mode,
                RunState::External,
                &layout,
                model,
                prepared,
            )
        {
            plans[index] = NodePlan::Fused(launch);
            let last = index + covered - 1;
            mark_covered(&mut plans, index, last);
            index = last + 1;
            continue;
        }
        if let Some(wide) = check_draft_fusion(
            graph,
            node,
            &layout,
            model,
            prepared,
            (has_external_rows, prepared.draft_fusion_vendor_enabled),
        ) {
            plans[index] = NodePlan::Fused(FusedLaunch::DraftFusion { wide });
            index += 1;
            continue;
        }
        if linear_input(node).is_some()
            && let Some(launch) = mlp.check_mlp_node(index, node, &layout, model)
        {
            plans[index] = NodePlan::Fused(launch);
            index += 1;
            continue;
        }
        plans[index] = lower_slot_node(graph, node, &layout, model, prepared);
        index += 1;
    }
    Ok(plans)
}

fn lower_slot_verify(
    graph: &DataflowGraph,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    (slots, verify, full_pool_slots): (usize, usize, usize),
    (include_logits, section, fused_recurrent): (bool, VerifySection, bool),
) -> Result<Vec<NodePlan>> {
    let lanes = slots * verify;
    let layout = ArenaLayout::plan(graph, lanes, None, model.activation_dtype)?;
    let mlp = PureMlpPlan::plan(graph, &layout, model, prepared, PureMlpMerging::Library);
    let mut unwritten = mlp.unwritten.clone();
    let mode = graph
        .features
        .map_or(CaptureMode::Batched, |_| CaptureMode::Verification {
            slots: full_pool_slots,
        });
    let mut plans = vec![NodePlan::Omitted; graph.nodes.len()];
    let mut index = 0;
    while index < graph.nodes.len() {
        let node = &graph.nodes[index];
        if let Some(owner) = mlp.absorbed_by(index) {
            plans[index] = NodePlan::Covered { by: owner };
            index += 1;
            continue;
        }
        if !section.holds(index, is_ple_embedding(&node.op))
            || (!include_logits && writes_logits(graph, node))
        {
            plans[index] = NodePlan::Omitted;
            index += 1;
            continue;
        }
        if let Some((nodes, kind, maybe_unwritten)) =
            mlp.check_fused_norm(index, graph, &layout, model, prepared)
        {
            if let Some(id) = maybe_unwritten {
                unwritten.insert(id);
            }
            plans[index] = NodePlan::Fused(FusedLaunch::QuantizedNorm { nodes, kind });
            let last = index + nodes - 1;
            mark_covered(&mut plans, index, last);
            index = last + 1;
            continue;
        }
        if readable_run(graph, index, &unwritten)
            && let Some((launch, covered)) = lower_fused_run(
                graph,
                index,
                mode,
                RunState::External,
                &layout,
                model,
                prepared,
            )
        {
            plans[index] = NodePlan::Fused(launch);
            let last = index + covered - 1;
            mark_covered(&mut plans, index, last);
            index = last + 1;
            continue;
        }
        if linear_input(node).is_some()
            && let Some(launch) = mlp.check_mlp_node(index, node, &layout, model)
        {
            plans[index] = NodePlan::Fused(launch);
            index += 1;
            continue;
        }
        plans[index] = lower_slot_verify_node(
            graph,
            index,
            node,
            &layout,
            model,
            prepared,
            (slots, verify, full_pool_slots, fused_recurrent),
        )?;
        index += 1;
    }
    Ok(plans)
}

fn lower_verify_pair(
    graph: &DataflowGraph,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    (lanes, prefill, shared_arena): (usize, Option<bool>, bool),
) -> Result<Vec<NodePlan>> {
    let layout = ArenaLayout::plan(graph, lanes, None, model.activation_dtype)?;
    let mut plans = vec![NodePlan::Omitted; graph.nodes.len()];
    for (index, node) in graph.nodes.iter().enumerate() {
        if prefill == Some(false) && writes_logits(graph, node) {
            plans[index] = NodePlan::Omitted;
            continue;
        }
        plans[index] = lower_verify_pair_node(
            graph,
            node,
            &layout,
            model,
            prepared,
            (lanes, prefill, shared_arena),
        );
    }
    Ok(plans)
}

/// Plan the row-independent fused run that opens at `index` of a prompt or ragged graph; returns
/// its last node.
fn lower_prompt_fused_run(
    graph: &DataflowGraph,
    index: usize,
    layout: &ArenaLayout,
    (model, prepared): (&ModelFacts, &PreparedFacts),
    (mlp, quant, unwritten): (&PureMlpPlan, &QuantPairPlan, &BTreeSet<TensorId>),
    plans: &mut [NodePlan],
) -> Option<usize> {
    if !prompt_fused_run_eligible(graph, index, model, mlp, quant, unwritten) {
        return None;
    }
    let (launch, covered) = lower_fused_run(
        graph,
        index,
        CaptureMode::Batched,
        RunState::External,
        layout,
        model,
        prepared,
    )?;
    plans[index] = NodePlan::Fused(launch);
    let last = index + covered - 1;
    mark_covered(plans, index, last);
    Some(last)
}

fn prompt_fused_run_eligible(
    graph: &DataflowGraph,
    index: usize,
    model: &ModelFacts,
    mlp: &PureMlpPlan,
    quant: &QuantPairPlan,
    unwritten: &BTreeSet<TensorId>,
) -> bool {
    let experts = matches!(
        graph.nodes[index].op,
        TensorOp::MoeRoute { .. } | TensorOp::ExpertLinear { .. }
    );
    let count = if experts {
        ROUTED_RUN_ROLES
    } else {
        FusedRun::at(graph, index).map_or(0, |run| run.nodes())
    };
    let single_row = |member: usize| {
        let Some(node) = graph.nodes.get(member) else {
            return true;
        };
        writes_logits(graph, node) || node.inputs.first().is_some_and(|id| model.is_constant(*id))
    };
    count > 0
        && readable_run(graph, index, unwritten)
        && !(index..index + count).any(|member| {
            quant.role(member).is_some() || mlp.absorbed_by(member).is_some() || single_row(member)
        })
}

/// Shared 7-step specialized prompt/ragged lowering (matching `PromptNodes::record`).
#[expect(
    clippy::too_many_arguments,
    reason = "Matches PromptNodes::record 7-step specialization over pure graph, layout, and plans"
)]
fn lower_specialized_prompt_node(
    graph: &DataflowGraph,
    index: usize,
    node: &TensorNode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    (mlp, dense, unwritten): (&PureMlpPlan, &DensePlan, &mut BTreeSet<TensorId>),
    (omits_index, logits_action): (impl Fn(usize) -> bool, PromptLogitsKind),
    retained: Option<&BTreeSet<usize>>,
) -> Option<(NodePlan, usize)> {
    if let Some(consumed) = check_norm_rope(graph, index, model) {
        let retained_ok =
            retained.is_none_or(|set| (index..index + consumed).all(|i| set.contains(&i)));
        if retained_ok {
            return Some((
                NodePlan::Fused(FusedLaunch::NormRope { nodes: consumed }),
                index + consumed - 1,
            ));
        }
    }
    if let Some((nodes, kind, maybe_unwritten)) =
        mlp.check_fused_norm(index, graph, layout, model, prepared)
    {
        if let Some(id) = maybe_unwritten {
            unwritten.insert(id);
        }
        return Some((
            NodePlan::Fused(FusedLaunch::QuantizedNorm { nodes, kind }),
            index + nodes - 1,
        ));
    }
    if let Some(second) = dense.pair(index)
        && let Some(paired) = graph.nodes.get(second)
        && !omits_index(second)
        && !(logits_action.handles_logits() && writes_logits(graph, paired))
        && check_dense_pair(graph, node, paired, layout, model)
    {
        return Some((NodePlan::Fused(FusedLaunch::DensePair { second }), second));
    }
    if dense.narrow(index) && check_dense_narrow(graph, node, layout, model, prepared) {
        return Some((NodePlan::Projection(ProjectionPlan::PromptNarrow), index));
    }
    if writes_logits(graph, node) {
        match logits_action {
            PromptLogitsKind::PromptRow => {
                return Some((NodePlan::Projection(ProjectionPlan::PromptLogits), index));
            }
            PromptLogitsKind::RaggedGather => {
                return Some((
                    NodePlan::Projection(ProjectionPlan::RaggedLogitsGather),
                    index,
                ));
            }
            PromptLogitsKind::Fallthrough => {}
        }
    }
    if let Some((until, nodes)) = mlp.check_multi_linear(index, graph, layout, model, prepared) {
        return Some((NodePlan::Fused(FusedLaunch::MultiLinear { nodes }), until));
    }
    if let Some(launch) = mlp.check_mlp_node(index, node, layout, model) {
        return Some((NodePlan::Fused(launch), index));
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PromptLogitsKind {
    PromptRow,
    Fallthrough,
    RaggedGather,
}

impl PromptLogitsKind {
    const fn handles_logits(self) -> bool {
        !matches!(self, Self::Fallthrough)
    }
}

fn lower_prompt(
    graph: &DataflowGraph,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    (lanes, include_logits, profiled, single_row_logits): (usize, bool, bool, bool),
    (has_external_rows, external_rows_len, has_media_features): (bool, usize, bool),
    retained: Option<&BTreeSet<usize>>,
) -> Result<Vec<NodePlan>> {
    let single = single_row_logits.then_some(graph.logits).flatten();
    let layout = ArenaLayout::plan(graph, lanes, single, model.activation_dtype)?;
    let mlp = PureMlpPlan::plan(graph, &layout, model, prepared, PureMlpMerging::Library);
    let dense = DensePlan::new(graph, single);
    let quant = QuantPairPlan::from_contracts(
        graph,
        |id| model.is_constant(id),
        |id| model.projections.get(&id).and_then(|f| f.quant_kind()),
    );
    let mut unwritten = mlp.unwritten.clone();
    let omits_index = |idx: usize| {
        if retained.is_some_and(|set| !set.contains(&idx)) {
            return true;
        }
        !include_logits && writes_logits(graph, &graph.nodes[idx])
    };
    let logits_action = if single_row_logits {
        PromptLogitsKind::PromptRow
    } else {
        PromptLogitsKind::Fallthrough
    };
    let mut plans = vec![NodePlan::Omitted; graph.nodes.len()];
    let mut index = 0;
    while index < graph.nodes.len() {
        let node = &graph.nodes[index];
        if let Some(owner) = mlp.absorbed_by(index) {
            plans[index] = NodePlan::Covered { by: owner };
            index += 1;
            continue;
        }
        if omits_index(index) {
            plans[index] = NodePlan::Omitted;
            index += 1;
            continue;
        }
        if !profiled
            && let Some(last) = lower_prompt_fused_run(
                graph,
                index,
                &layout,
                (model, prepared),
                (&mlp, &quant, &unwritten),
                &mut plans,
            )
        {
            index = last + 1;
            continue;
        }
        if let Some((plan, last)) = lower_specialized_prompt_node(
            graph,
            index,
            node,
            &layout,
            model,
            prepared,
            (&mlp, &dense, &mut unwritten),
            (omits_index, logits_action),
            retained,
        ) {
            plans[index] = plan;
            mark_covered(&mut plans, index, last);
            index = last + 1;
            continue;
        }
        if let Some(wide) = check_draft_fusion(
            graph,
            node,
            &layout,
            model,
            prepared,
            (has_external_rows, prepared.draft_fusion_vendor_enabled),
        ) {
            plans[index] = NodePlan::Fused(FusedLaunch::DraftFusion { wide });
            index += 1;
            continue;
        }
        plans[index] = lower_prompt_node(
            graph,
            node,
            &layout,
            model,
            prepared,
            (has_external_rows, external_rows_len, has_media_features),
        )?;
        index += 1;
    }
    Ok(plans)
}

fn lower_ragged(
    graph: &DataflowGraph,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    bucket: usize,
) -> Result<Vec<NodePlan>> {
    let layout = ArenaLayout::plan(graph, bucket, graph.logits, model.activation_dtype)?;
    let mlp = PureMlpPlan::plan(graph, &layout, model, prepared, PureMlpMerging::Library);
    let dense = DensePlan::new(graph, graph.logits);
    let quant = QuantPairPlan::from_contracts(
        graph,
        |id| model.is_constant(id),
        |id| model.projections.get(&id).and_then(|f| f.quant_kind()),
    );
    let mut unwritten = mlp.unwritten.clone();
    let mut plans = vec![NodePlan::Omitted; graph.nodes.len()];
    let mut index = 0;
    while index < graph.nodes.len() {
        let node = &graph.nodes[index];
        if let Some(owner) = mlp.absorbed_by(index) {
            plans[index] = NodePlan::Covered { by: owner };
            index += 1;
            continue;
        }
        if let Some(last) = lower_prompt_fused_run(
            graph,
            index,
            &layout,
            (model, prepared),
            (&mlp, &quant, &unwritten),
            &mut plans,
        ) {
            index = last + 1;
            continue;
        }
        if let Some((plan, last)) = lower_specialized_prompt_node(
            graph,
            index,
            node,
            &layout,
            model,
            prepared,
            (&mlp, &dense, &mut unwritten),
            (|_| false, PromptLogitsKind::RaggedGather),
            None,
        ) {
            plans[index] = plan;
            mark_covered(&mut plans, index, last);
            index = last + 1;
            continue;
        }
        plans[index] = lower_ragged_node(node, &layout, model)?;
        index += 1;
    }
    Ok(plans)
}

fn lower_self_draft(
    graph: &DataflowGraph,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    (slots, budget, is_draft, include_logits): (usize, usize, bool, bool),
    lora_targets: &BTreeSet<TensorId>,
) -> Result<Vec<NodePlan>> {
    let lanes = slots * budget;
    let layout = ArenaLayout::plan(graph, lanes, None, model.activation_dtype)?;
    let mut mlp = PureMlpPlan::plan(graph, &layout, model, prepared, PureMlpMerging::Resident);
    mlp.clear_if(graph, |_, node| {
        is_draft
            && linear_input(node).is_some()
            && node
                .inputs
                .get(1)
                .is_some_and(|weight| lora_targets.contains(weight))
    });
    let skip_logits = !is_draft && !include_logits;
    let mut plans = vec![NodePlan::Omitted; graph.nodes.len()];
    for (index, node) in graph.nodes.iter().enumerate() {
        if let Some(owner) = mlp.absorbed_by(index) {
            plans[index] = NodePlan::Covered { by: owner };
            continue;
        }
        if skip_logits && writes_logits(graph, node) {
            plans[index] = NodePlan::Omitted;
            continue;
        }
        if linear_input(node).is_some()
            && let Some(launch) = mlp.check_mlp_node(index, node, &layout, model)
        {
            plans[index] = NodePlan::Fused(launch);
            continue;
        }
        plans[index] = lower_self_draft_node(
            graph,
            node,
            &layout,
            model,
            prepared,
            (is_draft, lora_targets),
        )?;
    }
    Ok(plans)
}
