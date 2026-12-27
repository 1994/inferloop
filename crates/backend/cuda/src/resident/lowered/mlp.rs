//! Pure load-time MLP fusion, multi-linear sibling, and quantizer-fused norm planning.
//!
//! Mirrors [`crate::resident::nvfp4_gemm::mlp_plan::MlpPlan`] and
//! [`crate::resident::prefill_projection::norm`] using only [`DataflowGraph`], [`ArenaLayout`],
//! [`ModelFacts`], and [`PreparedFacts`] — zero live device buffers or mutable workspaces.
use super::facts::{ModelFacts, PreparedFacts, ProjectionFact};
use super::{FusedLaunch, MlpDownKind, MlpGateUpKind, NormFusionKind};
use crate::constants::{FP4_MMA_MIN_ROWS, FP8_BLOCK_COLUMNS, FP8_MMA_MIN_ROWS};
use crate::resident::arena::{ArenaLayout, operand_elements, tensor_elements};
use crate::resident::norm_lowering::{Consumer, Fusion, Norm, fusion};
use crate::resident::nvfp4_gemm::MlpExtents;
use crate::resident::nvfp4_gemm::mlp_plan::{
    FusedMlp, MultiLinear, MultiLinearOperands, Swiglu, fused2_geometry_eligible,
    fused3_geometry_eligible, linear_input,
};
use crate::resident::weights::ActivationQuantization;
use crate::resident::weights::activation::ActivationDtype;
use crate::resident::weights::format::Format;
use crate::tuning::projection_budget::ProjectionShape;
use crate::tuning::resident_gemm::QUANTIZATION_ROWS;
use crate::tuning::resident_gemm::swiglu;
use infer_core::TensorId;
use infer_cuda_kernels::contract::{FUSED_THREE_OUTPUTS, FUSED_TWO_OUTPUTS};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};
use std::collections::{BTreeMap, BTreeSet};

const MMA_FP8_FUSED3_MIN_ROWS: usize = 128;
const MMA_FP8_FUSED3_TILE_ROWS: usize = 64;
const MMA_FP4_FUSED_MIN_ROWS: usize = 32;
const MMA_FP4_FUSED_TILE_ROWS: usize = 32;
const MMA_FP4_FUSED_TILE_OUTPUTS: usize = 64;
const MMA_FP4_FUSED_K_ALIGN: usize = 128;
/// Minimum rows for `fp8_block_fused_ready` (`FP8_FUSED3_TILE_ROWS`).
const FP8_FUSED3_TILE_ROWS: usize = 64;
/// Number of graph result tensors `[hidden, logits]`.
const RESULT_TENSORS: usize = 2;

/// How [`PureMlpPlan`] prepares library-backed NVFP4 MLPs (matching `walk::MlpMerging`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PureMlpMerging {
    None,
    Resident,
    Library,
}

/// Pure load-time gated-MLP and sibling projection fusion plan.
pub(super) struct PureMlpPlan {
    pub swiglu: BTreeMap<usize, Swiglu>,
    pub fused: BTreeMap<usize, FusedMlp>,
    pub fused_downs: BTreeSet<usize>,
    pub native_swiglu: BTreeMap<usize, FusedMlp>,
    pub native_swiglu_downs: BTreeSet<usize>,
    pub library: BTreeMap<usize, usize>,
    pub library_downs: BTreeSet<usize>,
    pub multi_linear: BTreeMap<usize, MultiLinear>,
    pub absorbed: BTreeMap<usize, usize>,
    pub unwritten: BTreeSet<TensorId>,
    pub results: [Option<TensorId>; RESULT_TENSORS],
}

impl PureMlpPlan {
    /// Empty plan (used by `Flat` and `VerifyPair` unmerged walks).
    pub(super) const fn empty(graph: &DataflowGraph) -> Self {
        Self {
            swiglu: BTreeMap::new(),
            fused: BTreeMap::new(),
            fused_downs: BTreeSet::new(),
            native_swiglu: BTreeMap::new(),
            native_swiglu_downs: BTreeSet::new(),
            library: BTreeMap::new(),
            library_downs: BTreeSet::new(),
            multi_linear: BTreeMap::new(),
            absorbed: BTreeMap::new(),
            unwritten: BTreeSet::new(),
            results: [graph.hidden, graph.logits],
        }
    }

    /// Build the pure MLP plan for `graph` at `layout.lanes()` rows.
    pub(super) fn plan(
        graph: &DataflowGraph,
        layout: &ArenaLayout,
        model: &ModelFacts,
        prepared: &PreparedFacts,
        merging: PureMlpMerging,
    ) -> Self {
        if merging == PureMlpMerging::None {
            return Self::empty(graph);
        }
        let rows = layout.lanes();
        let swiglu = plan_swiglu(graph, model);
        let fused = plan_fused_mlp(graph, model, prepared, &swiglu, rows);
        let fused_downs: BTreeSet<usize> = fused.values().map(|&(.., down)| down).collect();
        let native_swiglu = plan_native_swiglu(graph, model, prepared, &swiglu, &fused_downs, rows);
        let native_swiglu_downs: BTreeSet<usize> =
            native_swiglu.values().map(|&(.., down)| down).collect();
        let excluded_downs: BTreeSet<usize> = fused_downs
            .iter()
            .chain(native_swiglu_downs.iter())
            .copied()
            .collect();
        let multi_linear = plan_multi_linear(
            graph,
            model,
            (&fused, &native_swiglu),
            &excluded_downs,
            rows,
        );
        let (library, library_downs) = if merging == PureMlpMerging::Library {
            plan_library_mlps(graph, layout, model, prepared, &swiglu, &native_swiglu)
        } else {
            (BTreeMap::new(), BTreeSet::new())
        };
        let absorbed = build_absorbed_map(&swiglu, &fused, &native_swiglu);
        let unwritten = absorbed
            .keys()
            .filter_map(|&index| graph.nodes.get(index))
            .flat_map(|node| node.outputs.iter().copied())
            .collect();
        Self {
            swiglu,
            fused,
            fused_downs,
            native_swiglu,
            native_swiglu_downs,
            library,
            library_downs,
            multi_linear,
            absorbed,
            unwritten,
            results: [graph.hidden, graph.logits],
        }
    }

    /// Drop the entire MLP plan if `reject` matches any absorbed node (matching `clear_mlp_if`).
    pub(super) fn clear_if(
        &mut self,
        graph: &DataflowGraph,
        reject: impl Fn(usize, &TensorNode) -> bool,
    ) {
        if graph
            .nodes
            .iter()
            .enumerate()
            .any(|(index, node)| self.absorbed.contains_key(&index) && reject(index, node))
        {
            *self = Self::empty(graph);
        }
    }

    /// Owner node index when `index` is absorbed by an MLP fusion.
    pub(super) fn absorbed_by(&self, index: usize) -> Option<usize> {
        self.absorbed.get(&index).copied()
    }

    /// Plan a multi-linear FP8/FP4 sibling launch starting at `index`, returning `(last_index, count)`.
    pub(super) fn check_multi_linear(
        &self,
        index: usize,
        graph: &DataflowGraph,
        layout: &ArenaLayout,
        model: &ModelFacts,
        prepared: &PreparedFacts,
    ) -> Option<(usize, usize)> {
        let plan = *self.multi_linear.get(&index)?;
        if layout.is_bf16(plan.input()) {
            return None;
        }
        match plan {
            MultiLinear::Fp8Two(ops) => {
                check_multi_linear_k(ops, graph, layout, model, prepared, true)
                    .map(|last| (last, FUSED_TWO_OUTPUTS))
            }
            MultiLinear::Fp8Three(ops) => {
                check_multi_linear_k(ops, graph, layout, model, prepared, true)
                    .map(|last| (last, FUSED_THREE_OUTPUTS))
            }
            MultiLinear::Fp4Two(ops, _) => {
                check_multi_linear_k(ops, graph, layout, model, prepared, false)
                    .map(|last| (last, FUSED_TWO_OUTPUTS))
            }
            MultiLinear::Fp4Three(ops, _) => {
                check_multi_linear_k(ops, graph, layout, model, prepared, false)
                    .map(|last| (last, FUSED_THREE_OUTPUTS))
            }
        }
    }

    /// Plan an MLP gate/up or down launch owned by this plan at `index`.
    pub(super) fn check_mlp_node(
        &self,
        index: usize,
        node: &TensorNode,
        layout: &ArenaLayout,
        model: &ModelFacts,
    ) -> Option<FusedLaunch> {
        let &input = node.inputs.first()?;
        if layout.is_bf16(input) {
            let _ = self.swiglu.get(&index)?;
            let fact = model.projections.get(node.inputs.get(1)?)?;
            let ok = fact.format == Format::Fp8Block
                && fact.activation == Some(ActivationQuantization::Fp8Token)
                && layout.is_bf16(node.outputs[0]);
            return ok.then_some(FusedLaunch::MlpDown {
                kind: MlpDownKind::SwigluFp8Bf16,
            });
        }
        if self.fused.contains_key(&index) {
            return Some(FusedLaunch::MlpGateUp {
                kind: MlpGateUpKind::LegacySwiglu,
            });
        }
        if self.native_swiglu.contains_key(&index) {
            let kind = if self.library.contains_key(&index) {
                MlpGateUpKind::LibraryNvfp4
            } else {
                MlpGateUpKind::NativeNvfp4
            };
            return Some(FusedLaunch::MlpGateUp { kind });
        }
        if self.fused_downs.contains(&index) {
            return Some(FusedLaunch::MlpDown {
                kind: MlpDownKind::FusedPrequantized,
            });
        }
        if self.library_downs.contains(&index) {
            return Some(FusedLaunch::MlpDown {
                kind: MlpDownKind::LibraryPrequantized,
            });
        }
        if self.native_swiglu_downs.contains(&index) {
            return Some(FusedLaunch::MlpDown {
                kind: MlpDownKind::NativePrequantized,
            });
        }
        if self.swiglu.contains_key(&index) {
            return Some(FusedLaunch::MlpDown {
                kind: MlpDownKind::Swiglu,
            });
        }
        None
    }

    /// Pure load-time equivalent of `MlpPlan::fused_norm`, returning `(nodes_covered, kind,
    /// unwritten_tensor)` when a norm (or preceding residual add + norm) fuses into the consumer's
    /// quantizer.
    pub(super) fn check_fused_norm(
        &self,
        index: usize,
        graph: &DataflowGraph,
        layout: &ArenaLayout,
        model: &ModelFacts,
        prepared: &PreparedFacts,
    ) -> Option<(usize, NormFusionKind, Option<TensorId>)> {
        let (norm_idx, node, linear, add_node) = find_norm_consumer(&graph.nodes, index, model)?;
        if layout.is_bf16(node.inputs[0]) {
            return None;
        }
        let TensorOp::Norm {
            head_dim,
            epsilon,
            offset,
        } = node.op
        else {
            return None;
        };
        let proj = model.projections.get(&linear.inputs[1])?;
        let next = norm_idx + 1;
        let consumer = Consumer {
            fuses: model.bf16_attention_profile && !model.has_fusion,
            format: proj.format,
            activation: proj.activation,
            fp8_input: proj.fp8_input,
            planned_fp4: self.fused.contains_key(&next)
                || self.multi_linear.contains_key(&next)
                || (proj.format == Format::Fp4
                    && matches!(proj.activation, Some(ActivationQuantization::Fp4(_)))),
        };
        let kind = fusion(
            Norm {
                dimension: head_dim,
                epsilon,
                offset,
            },
            consumer,
        )?;
        if !norm_fusion_allowed(kind, add_node.is_some(), model, prepared)
            || model.is_constant(node.inputs[0])
            || !model.is_constant(node.inputs[1])
        {
            return None;
        }
        let rows = layout.lanes();
        let expected_len = rows.checked_mul(head_dim)?;
        if rows == 0
            || !norm_buffers_ready(kind, prepared, rows, head_dim)
            || operand_elements(
                &graph.tensors,
                false,
                layout.single_row(),
                node.outputs[0],
                rows,
            ) != Some(expected_len)
            || tensor_elements(&graph.tensors, node.inputs[1]) != Some(head_dim)
            || !norm_operands_fit(graph, layout, node, add_node, expected_len)
        {
            return None;
        }
        let write_dense = resolve_write_dense(
            kind,
            self.results,
            graph,
            (next, node.outputs[0]),
            linear,
            (rows, head_dim),
            layout,
            model,
            prepared,
        )?;
        let nodes = if add_node.is_some() { 2 } else { 1 };
        let unwritten = (!write_dense).then(|| node.outputs[0]);
        Some((nodes, norm_kind_tag(kind), unwritten))
    }
}

const fn norm_kind_tag(kind: Fusion) -> NormFusionKind {
    match kind {
        Fusion::Fp4(_) => NormFusionKind::Fp4,
        Fusion::Maximum => NormFusionKind::Maximum,
        Fusion::Fp8Block => NormFusionKind::Fp8Block,
    }
}

const fn norm_fusion_allowed(
    kind: Fusion,
    has_add: bool,
    model: &ModelFacts,
    prepared: &PreparedFacts,
) -> bool {
    let allow_add = matches!(kind, Fusion::Fp8Block | Fusion::Fp4(_))
        || (matches!(kind, Fusion::Maximum) && model.kernels.fp8_row_norm);
    if has_add && !allow_add {
        return false;
    }
    #[cfg(test)]
    {
        match kind {
            Fusion::Fp4(_) if prepared.test_overrides.separate_norm_fp4 => return false,
            Fusion::Maximum | Fusion::Fp8Block if prepared.test_overrides.separate_norm_maximum => {
                return false;
            }
            _ => {}
        }
    }
    let _ = prepared;
    true
}

fn norm_buffers_ready(kind: Fusion, prepared: &PreparedFacts, rows: usize, dim: usize) -> bool {
    match kind {
        Fusion::Fp4(_) => prepared.fp4_buffers.contains(&(rows, dim)),
        Fusion::Maximum => prepared.fp8_buffers.contains(&(rows, dim, 1)),
        Fusion::Fp8Block => {
            dim.is_multiple_of(FP8_BLOCK_COLUMNS)
                && prepared
                    .fp8_buffers
                    .contains(&(rows, dim, dim / FP8_BLOCK_COLUMNS))
        }
    }
}

fn norm_operands_fit(
    graph: &DataflowGraph,
    layout: &ArenaLayout,
    node: &TensorNode,
    add_node: Option<&TensorNode>,
    expected_len: usize,
) -> bool {
    let rows = layout.lanes();
    let single = layout.single_row();
    let len_eq =
        |id| operand_elements(&graph.tensors, false, single, id, rows) == Some(expected_len);
    let Some(out_slot) = layout.slot(node.outputs[0]) else {
        return false;
    };
    let Some(add) = add_node else {
        return len_eq(node.inputs[0]) && layout.slot(node.inputs[0]) != Some(out_slot);
    };
    len_eq(add.inputs[0])
        && len_eq(add.inputs[1])
        && len_eq(add.outputs[0])
        && layout.slot(add.outputs[0]) != Some(out_slot)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Resolves write_dense layout policy from pure graph, arena, model, and prep facts"
)]
fn resolve_write_dense(
    kind: Fusion,
    results: [Option<TensorId>; RESULT_TENSORS],
    graph: &DataflowGraph,
    (next, norm_out_id): (usize, TensorId),
    linear: &TensorNode,
    (rows, head_dim): (usize, usize),
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
) -> Option<bool> {
    let nodes = &graph.nodes;
    let out_slot = layout.slot(norm_out_id)?;
    match kind {
        Fusion::Fp8Block => {
            let transposed =
                fp8_block_transposed_pure(graph, linear, (rows, head_dim), model, prepared)?;
            Some(pure_should_write_dense(
                results,
                nodes,
                (next, norm_out_id),
                |consumer| {
                    fp8_block_transposed_pure(graph, consumer, (rows, head_dim), model, prepared)
                        == Some(transposed)
                },
            ))
        }
        Fusion::Fp4(scale) => Some(pure_should_write_dense(
            results,
            nodes,
            (next, norm_out_id),
            |consumer| {
                model
                    .projections
                    .get(&consumer.inputs[1])
                    .is_some_and(|fact| {
                        fact.is_nvfp4()
                            && matches!(
                                fact.activation,
                                Some(ActivationQuantization::Fp4(other))
                                    if other.to_bits() == scale.to_bits()
                            )
                    })
            },
        )),
        Fusion::Maximum if model.kernels.fp8_row_norm => Some(pure_should_write_dense(
            results,
            nodes,
            (next, norm_out_id),
            |consumer| {
                let output = consumer.outputs[0];
                !results.contains(&Some(output))
                    && model
                        .projections
                        .get(&consumer.inputs[1])
                        .is_some_and(|fact| {
                            fact.format == Format::Fp8
                                && fact.activation == Some(ActivationQuantization::Fp8Token)
                        })
                    && layout.tensor_dtype(output) == Some(ActivationDtype::F32)
                    && layout.slot(output).is_some_and(|slot| slot != out_slot)
            },
        )),
        Fusion::Maximum => Some(true),
    }
}

fn fp8_block_transposed_pure(
    graph: &DataflowGraph,
    linear: &TensorNode,
    (rows, dimension): (usize, usize),
    model: &ModelFacts,
    prepared: &PreparedFacts,
) -> Option<bool> {
    let &[_, weight_id] = linear.inputs.as_array()?;
    let &[output_id] = linear.outputs.as_array()?;
    let fact = model.projections.get(&weight_id)?;
    if fact.format != Format::Fp8Block || fact.activation != Some(ActivationQuantization::Fp8Token)
    {
        return None;
    }
    let outputs = tensor_elements(&graph.tensors, output_id)?;
    Some(fact.has_compact_fp8_scale && prepared.uses_vendor_fp8_block([rows, outputs, dimension]))
}

fn pure_should_write_dense(
    results: [Option<TensorId>; RESULT_TENSORS],
    nodes: &[TensorNode],
    (next, norm_out_id): (usize, TensorId),
    mut takes: impl FnMut(&TensorNode) -> bool,
) -> bool {
    if results.contains(&Some(norm_out_id)) {
        return true;
    }
    let mut run_end = next;
    while let Some(consumer) = nodes.get(run_end) {
        if linear_input(consumer) != Some(norm_out_id) || !takes(consumer) {
            break;
        }
        run_end += 1;
    }
    run_end == next
        || nodes[..next]
            .iter()
            .chain(&nodes[run_end..])
            .any(|node| node.inputs.contains(&norm_out_id))
}

fn find_norm_consumer<'a>(
    nodes: &'a [TensorNode],
    index: usize,
    model: &ModelFacts,
) -> Option<(
    usize,
    &'a TensorNode,
    &'a TensorNode,
    Option<&'a TensorNode>,
)> {
    let tail = nodes.get(index..)?;
    let first = tail.first()?;
    let (norm_idx, norm_node, linear, add_node) = match first.op {
        TensorOp::Norm { .. } => {
            let [norm, linear] = tail.first_chunk()?;
            (index, norm, linear, None)
        }
        TensorOp::Add
            if first.states.is_empty()
                && let Some(&[lhs, rhs]) = first.inputs.as_array()
                && let Some(&[_]) = first.outputs.as_array()
                && !model.is_constant(lhs)
                && !model.is_constant(rhs) =>
        {
            let [add, norm, linear] = tail.first_chunk()?;
            (index + 1, norm, linear, Some(add))
        }
        _ => return None,
    };
    let TensorOp::Norm { .. } = norm_node.op else {
        return None;
    };
    let &[norm_in, _] = norm_node.inputs.as_array()?;
    let &[norm_out] = norm_node.outputs.as_array()?;
    if add_node.is_some_and(|add| add.outputs != [norm_in]) {
        return None;
    }
    let linear_in = linear_input(linear)?;
    let &[_] = linear.outputs.as_array()?;
    let feeds = norm_node.states.is_empty() && linear.states.is_empty() && linear_in == norm_out;
    feeds.then_some((norm_idx, norm_node, linear, add_node))
}

fn check_multi_linear_k<const K: usize>(
    operands: MultiLinearOperands<K>,
    graph: &DataflowGraph,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    is_fp8: bool,
) -> Option<usize> {
    let width = layout.lanes();
    let input_len = layout.slot_len(operands.input)?;
    let columns = input_len / width;
    let input_slot = layout.slot(operands.input)?;
    let mut out_slots = [0usize; K];
    for slot_idx in 0..K {
        let fact = model.projections.get(&operands.weights[slot_idx])?;
        let out_id = operands.outputs[slot_idx];
        let out_slot = layout.slot(out_id)?;
        if out_slot == input_slot || out_slots[..slot_idx].contains(&out_slot) {
            return None;
        }
        out_slots[slot_idx] = out_slot;
        if layout.tensor_dtype(out_id) != Some(ActivationDtype::F32) {
            return None;
        }
        let outputs = tensor_elements(&graph.tensors, out_id)?;
        let ready = if is_fp8 {
            fp8_block_fused_ready(fact, [width, outputs, columns], prepared)
        } else {
            fp4_fused_ready(fact, [width, outputs, columns], prepared)
        };
        if !ready {
            return None;
        }
    }
    Some(operands.last_index)
}

fn fp4_fused_ready(
    fact: &ProjectionFact,
    [rows, outputs, columns]: ProjectionShape,
    prepared: &PreparedFacts,
) -> bool {
    fact.is_nvfp4()
        && rows >= MMA_FP4_FUSED_TILE_ROWS
        && rows.is_multiple_of(MMA_FP4_FUSED_TILE_ROWS)
        && columns >= MMA_FP4_FUSED_K_ALIGN
        && columns.is_multiple_of(MMA_FP4_FUSED_K_ALIGN)
        && outputs > 0
        && outputs.is_multiple_of(MMA_FP4_FUSED_TILE_OUTPUTS)
        && prepared.fp4_buffers.contains(&(rows, columns))
}

fn fp8_block_fused_ready(
    fact: &ProjectionFact,
    [rows, outputs, columns]: ProjectionShape,
    prepared: &PreparedFacts,
) -> bool {
    fact.format == Format::Fp8Block
        && fact.has_compact_fp8_scale
        && rows >= FP8_MMA_MIN_ROWS
        && rows.is_multiple_of(FP8_FUSED3_TILE_ROWS)
        && columns >= FP8_BLOCK_COLUMNS
        && columns.is_multiple_of(FP8_BLOCK_COLUMNS)
        && outputs > 0
        && outputs.is_multiple_of(FP8_BLOCK_COLUMNS)
        && !prepared.uses_vendor_fp8_block([rows, outputs, columns])
        && prepared
            .fp8_buffers
            .contains(&(rows, columns, columns / FP8_BLOCK_COLUMNS))
}

fn build_absorbed_map(
    swiglu: &BTreeMap<usize, Swiglu>,
    fused: &BTreeMap<usize, FusedMlp>,
    native_swiglu: &BTreeMap<usize, FusedMlp>,
) -> BTreeMap<usize, usize> {
    let mut down_owner = BTreeMap::new();
    for (&first, &(.., down)) in fused.iter().chain(native_swiglu.iter()) {
        down_owner.insert(down, first);
    }
    let mut absorbed = BTreeMap::new();
    for (&down, &(silu, multiply, ..)) in swiglu {
        let owner = down_owner.get(&down).copied().unwrap_or(down);
        absorbed.insert(silu, owner);
        absorbed.insert(multiply, owner);
    }
    for (&first, &(gate, up, _)) in fused.iter().chain(native_swiglu.iter()) {
        let second = if first == gate { up } else { gate };
        absorbed.insert(second, first);
    }
    absorbed
}

type Dataflow = (BTreeMap<TensorId, usize>, BTreeMap<TensorId, Vec<usize>>);

fn graph_dataflow(graph: &DataflowGraph) -> Dataflow {
    let mut producer = BTreeMap::new();
    let mut readers: BTreeMap<_, Vec<usize>> = BTreeMap::new();
    for (index, node) in graph.nodes.iter().enumerate() {
        for id in &node.outputs {
            producer.insert(*id, index);
        }
        for id in &node.inputs {
            readers.entry(*id).or_default().push(index);
        }
    }
    (producer, readers)
}

const fn supports_swiglu_fact(fact: ProjectionFact) -> bool {
    match (fact.format, fact.activation) {
        (Format::Fp4, Some(ActivationQuantization::Fp4(_))) => true,
        (Format::Fp8Block, Some(ActivationQuantization::Fp8Token)) => {
            fact.shape[1].is_multiple_of(FP8_BLOCK_COLUMNS)
        }
        _ => false,
    }
}

fn plan_swiglu(graph: &DataflowGraph, model: &ModelFacts) -> BTreeMap<usize, Swiglu> {
    let mut plan = BTreeMap::new();
    if model.has_fusion {
        return plan;
    }
    let bf16 = model.activation_dtype == ActivationDtype::Bf16;
    let (producer, readers) = graph_dataflow(graph);
    let results = [graph.hidden, graph.logits];
    let sole = |id, reader: usize| {
        !results.contains(&Some(id)) && readers.get(&id).is_some_and(|r| r[..] == [reader])
    };
    for (index, node) in graph.nodes.iter().enumerate() {
        let Some(product) = linear_input(node) else {
            continue;
        };
        let Some(&fact) = node.inputs.get(1).and_then(|id| model.projections.get(id)) else {
            continue;
        };
        if (bf16 && fact.format != Format::Fp8Block) || !supports_swiglu_fact(fact) {
            continue;
        }
        let Some(&multiply) = producer.get(&product) else {
            continue;
        };
        let multiply_node = &graph.nodes[multiply];
        if multiply_node.op != TensorOp::Multiply || !sole(product, index) {
            continue;
        }
        let [left, right] = [multiply_node.inputs[0], multiply_node.inputs[1]];
        for (activated, up) in [(left, right), (right, left)] {
            if let Some(&silu) = producer.get(&activated)
                && graph.nodes[silu].op == TensorOp::Silu
                && sole(activated, multiply)
                && producer.get(&up).is_none_or(|&up_idx| up_idx < silu)
            {
                plan.insert(index, (silu, multiply, graph.nodes[silu].inputs[0], up));
                break;
            }
        }
    }
    plan
}

fn fp4_scale_bits(node: &TensorNode, model: &ModelFacts) -> Option<u32> {
    let fact = model.projections.get(node.inputs.get(1)?)?;
    match (fact.format, fact.activation) {
        (Format::Fp4, Some(ActivationQuantization::Fp4(scale))) => Some(scale.to_bits()),
        _ => None,
    }
}

fn tensor_sizes(graph: &DataflowGraph) -> BTreeMap<TensorId, usize> {
    graph
        .tensors
        .iter()
        .filter_map(|tensor| Some((tensor.id, tensor.elements().ok()?)))
        .collect()
}

fn plan_fused_mlp(
    graph: &DataflowGraph,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    swiglu_map: &BTreeMap<usize, Swiglu>,
    rows: usize,
) -> BTreeMap<usize, FusedMlp> {
    let mut plan = BTreeMap::new();
    if rows >= FP4_MMA_MIN_ROWS {
        return plan;
    }
    let (producer, readers) = graph_dataflow(graph);
    let sizes = tensor_sizes(graph);
    let sole = |id, reader: usize| readers.get(&id).is_some_and(|r| r[..] == [reader]);
    for (&down, &(silu, multiply, gate_output, up_output)) in swiglu_map {
        let (Some(&gate), Some(&up)) = (producer.get(&gate_output), producer.get(&up_output))
        else {
            continue;
        };
        let [gate_node, up_node] = [&graph.nodes[gate], &graph.nodes[up]];
        let (Some(gate_input), Some(up_input)) = (linear_input(gate_node), linear_input(up_node))
        else {
            continue;
        };
        let (Some(&columns), Some(&hidden)) = (sizes.get(&gate_input), sizes.get(&gate_output))
        else {
            continue;
        };
        let gate_scale = fp4_scale_bits(gate_node, model);
        let ready = swiglu::compatible(swiglu::baseline(), [rows, hidden, columns])
            && rows.is_multiple_of(QUANTIZATION_ROWS)
            && prepared.fp4_buffers.contains(&(rows, columns))
            && prepared.fp4_buffers.contains(&(rows, hidden));
        if gate_input == up_input
            && gate_scale.is_some()
            && gate_scale == fp4_scale_bits(up_node, model)
            && sole(gate_output, silu)
            && sole(up_output, multiply)
            && sizes.get(&up_output) == Some(&hidden)
            && ready
        {
            plan.insert(gate.min(up), (gate, up, down));
        }
    }
    plan
}

fn plan_native_swiglu(
    graph: &DataflowGraph,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    swiglu_map: &BTreeMap<usize, Swiglu>,
    legacy_downs: &BTreeSet<usize>,
    rows: usize,
) -> BTreeMap<usize, FusedMlp> {
    let mut plan = BTreeMap::new();
    if rows == 0 {
        return plan;
    }
    let (producer, readers) = graph_dataflow(graph);
    let sizes = tensor_sizes(graph);
    let sole = |id, reader: usize| readers.get(&id).is_some_and(|r| r[..] == [reader]);
    for (&down, &(silu, multiply, gate_output, up_output)) in swiglu_map {
        if legacy_downs.contains(&down) {
            continue;
        }
        let (Some(&gate), Some(&up)) = (producer.get(&gate_output), producer.get(&up_output))
        else {
            continue;
        };
        let (first, second) = (gate.min(up), gate.max(up));
        let [gate_node, up_node] = [&graph.nodes[gate], &graph.nodes[up]];
        let (Some(gate_input), Some(up_input)) = (linear_input(gate_node), linear_input(up_node))
        else {
            continue;
        };
        let (Some(&columns), Some(&hidden)) = (sizes.get(&gate_input), sizes.get(&gate_output))
        else {
            continue;
        };
        let clean_span = (first + 1..down).all(|idx| {
            idx == second
                || idx == silu
                || idx == multiply
                || (linear_input(&graph.nodes[idx]).is_none()
                    && !matches!(graph.nodes[idx].op, TensorOp::Norm { .. }))
        });
        let ready = rows >= FP4_MMA_MIN_ROWS
            && columns != hidden
            && prepared.native_fp4_mma
            && hidden > 0
            && hidden.is_multiple_of(MMA_FP4_FUSED_TILE_OUTPUTS)
            && columns >= MMA_FP4_FUSED_K_ALIGN
            && columns.is_multiple_of(MMA_FP4_FUSED_K_ALIGN)
            && prepared.fp4_buffers.contains(&(rows, columns))
            && prepared.fp4_buffers.contains(&(rows, hidden));
        let gate_scale = fp4_scale_bits(gate_node, model);
        if gate_input == up_input
            && gate_scale.is_some()
            && gate_scale == fp4_scale_bits(up_node, model)
            && sole(gate_output, silu)
            && sole(up_output, multiply)
            && sizes.get(&up_output) == Some(&hidden)
            && clean_span
            && ready
        {
            plan.insert(first, (gate, up, down));
        }
    }
    plan
}

fn plan_library_mlps(
    graph: &DataflowGraph,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    swiglu_map: &BTreeMap<usize, Swiglu>,
    native_swiglu: &BTreeMap<usize, FusedMlp>,
) -> (BTreeMap<usize, usize>, BTreeSet<usize>) {
    let mut library = BTreeMap::new();
    let mut downs = BTreeSet::new();
    if !model.bf16_attention_profile {
        return (library, downs);
    }
    let rows = layout.lanes();
    for (&first, &(gate, up, down)) in native_swiglu {
        let Some(&(silu, multiply, ..)) = swiglu_map.get(&down) else {
            continue;
        };
        let node = &graph.nodes[first];
        let Some(slot) = layout.slot(node.outputs[0]) else {
            continue;
        };
        let exclusive = (first..down).all(|index| [gate, up, silu, multiply].contains(&index))
            && Some(slot) != layout.slot(node.inputs[0])
            && layout.tensor_dtype(node.outputs[0]) == Some(ActivationDtype::F32);
        if !exclusive {
            continue;
        }
        let (Some(columns), Some(hidden), Some(outputs)) = (
            layout.row_elements(graph.nodes[gate].inputs[0]),
            layout.row_elements(graph.nodes[gate].outputs[0]),
            layout.row_elements(graph.nodes[down].outputs[0]),
        ) else {
            continue;
        };
        let extents = MlpExtents {
            rows,
            columns,
            hidden,
            outputs,
        };
        if prepared.library_mlp_prepared(extents) {
            library.insert(first, slot);
            downs.insert(down);
        }
    }
    (library, downs)
}

fn unfused_sibling_fact<'a>(
    graph: &DataflowGraph,
    model: &'a ModelFacts,
    fused_covered: &BTreeSet<usize>,
    idx: usize,
    shared_input: TensorId,
) -> Option<&'a ProjectionFact> {
    if fused_covered.contains(&idx) {
        return None;
    }
    let node = graph.nodes.get(idx)?;
    let input = linear_input(node)?;
    if input != shared_input
        || model.is_constant(input)
        || node.outputs.iter().any(|id| Some(*id) == graph.logits)
    {
        return None;
    }
    model.projections.get(node.inputs.get(1)?)
}

const fn fp8_sibling_shape(fact: &ProjectionFact) -> Option<[usize; 2]> {
    if !matches!(fact.format, Format::Fp8Block)
        || !fact.has_compact_fp8_scale
        || !matches!(fact.activation, Some(ActivationQuantization::Fp8Token))
    {
        return None;
    }
    let [outputs, columns] = fact.shape;
    if outputs == 0
        || !outputs.is_multiple_of(FP8_BLOCK_COLUMNS)
        || !columns.is_multiple_of(FP8_BLOCK_COLUMNS)
    {
        return None;
    }
    Some([outputs, columns])
}

const fn fp4_sibling_shape(fact: &ProjectionFact) -> Option<(usize, usize, f32)> {
    let (Format::Fp4, Some(ActivationQuantization::Fp4(scale))) = (fact.format, fact.activation)
    else {
        return None;
    };
    let [outputs, columns] = fact.shape;
    if outputs == 0
        || !outputs.is_multiple_of(MMA_FP4_FUSED_TILE_OUTPUTS)
        || columns < MMA_FP4_FUSED_K_ALIGN
        || !columns.is_multiple_of(MMA_FP4_FUSED_K_ALIGN)
    {
        return None;
    }
    Some((outputs, columns, scale))
}

fn plan_multi_linear(
    graph: &DataflowGraph,
    model: &ModelFacts,
    (fused, native_swiglu): (&BTreeMap<usize, FusedMlp>, &BTreeMap<usize, FusedMlp>),
    fused_downs: &BTreeSet<usize>,
    rows: usize,
) -> BTreeMap<usize, MultiLinear> {
    let mut plan = BTreeMap::new();
    let fp8_ok = rows >= MMA_FP8_FUSED3_MIN_ROWS && rows.is_multiple_of(MMA_FP8_FUSED3_TILE_ROWS);
    let fp4_ok = rows >= MMA_FP4_FUSED_MIN_ROWS && rows.is_multiple_of(MMA_FP4_FUSED_TILE_ROWS);
    if model.has_fusion || (!fp8_ok && !fp4_ok) {
        return plan;
    }
    let fused_covered: BTreeSet<usize> = fused
        .values()
        .chain(native_swiglu.values())
        .flat_map(|&(gate, up, _)| [gate, up])
        .chain(fused_downs.iter().copied())
        .collect();
    let mut idx = 0usize;
    while idx + 1 < graph.nodes.len() {
        let Some(input_id) = linear_input(&graph.nodes[idx]) else {
            idx += 1;
            continue;
        };
        let sibling =
            |offset| unfused_sibling_fact(graph, model, &fused_covered, idx + offset, input_id);
        let fp8 = |offset| fp8_sibling_shape(sibling(offset)?);
        let fp4 = |offset| fp4_sibling_shape(sibling(offset)?);
        if fp8_ok && let (Some([n0, k0]), Some([n1, k1])) = (fp8(0), fp8(1)) {
            if idx + 2 < graph.nodes.len()
                && let Some([n2, k2]) = fp8(2)
                && fused3_geometry_eligible(rows, [n0, n1, n2], [k0, k1, k2])
            {
                plan.insert(
                    idx,
                    MultiLinear::Fp8Three(MultiLinearOperands::from_nodes(
                        &graph.nodes,
                        [idx, idx + 1, idx + 2],
                    )),
                );
                idx += FUSED_THREE_OUTPUTS;
                continue;
            }
            if fused2_geometry_eligible(rows, [n0, n1], [k0, k1]) {
                plan.insert(
                    idx,
                    MultiLinear::Fp8Two(MultiLinearOperands::from_nodes(
                        &graph.nodes,
                        [idx, idx + 1],
                    )),
                );
                idx += FUSED_TWO_OUTPUTS;
                continue;
            }
        }
        if fp4_ok
            && let (Some((_, k0, s0)), Some((_, k1, s1))) = (fp4(0), fp4(1))
            && k0 == k1
            && s0.to_bits() == s1.to_bits()
        {
            if idx + 2 < graph.nodes.len()
                && let Some((_, k2, s2)) = fp4(2)
                && k2 == k0
                && s2.to_bits() == s0.to_bits()
            {
                plan.insert(
                    idx,
                    MultiLinear::Fp4Three(
                        MultiLinearOperands::from_nodes(&graph.nodes, [idx, idx + 1, idx + 2]),
                        s0,
                    ),
                );
                idx += FUSED_THREE_OUTPUTS;
                continue;
            }
            plan.insert(
                idx,
                MultiLinear::Fp4Two(
                    MultiLinearOperands::from_nodes(&graph.nodes, [idx, idx + 1]),
                    s0,
                ),
            );
            idx += FUSED_TWO_OUTPUTS;
            continue;
        }
        idx += 1;
    }
    plan
}
