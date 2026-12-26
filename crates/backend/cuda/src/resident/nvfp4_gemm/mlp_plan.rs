//! Which gated-MLP and sibling projections of a prompt graph run fused at one width.
use crate::constants::{FP4_MMA_MIN_ROWS, FP8_BLOCK_COLUMNS};
use crate::mlp::ProjectionWeight;
use crate::resident::ProgramWeights;
use crate::resident::nvfp4_gemm;
use crate::resident::weights::ActivationQuantization;
use crate::resident::weights::activation::ActivationDtype;
use infer_core::TensorId;
use infer_cuda_kernels::contract::{FUSED_THREE_OUTPUTS, FUSED_TWO_OUTPUTS};
use infer_ir::TensorNode;
use std::collections::{BTreeMap, BTreeSet};

const MMA_FP8_FUSED3_MIN_ROWS: usize = 128;
const MMA_FP8_FUSED3_TILE_ROWS: usize = 64;
const MMA_FP8_FUSED3_SATURATION_CTAS: usize = 128;
const MMA_FP8_FUSED3_MAX_WEIGHT_BYTES: usize = 48 * 1024 * 1024;
const MMA_FP4_FUSED_MIN_ROWS: usize = 32;
const MMA_FP4_FUSED_TILE_ROWS: usize = 32;
const MMA_FP4_FUSED_TILE_OUTPUTS: usize = 64;
const MMA_FP4_FUSED_K_ALIGN: usize = 128;

/// Pre-extracted operands for `K` consecutive sibling linear projections sharing one input.
#[derive(Clone, Copy)]
pub(in crate::resident) struct MultiLinearOperands<const K: usize> {
    pub(in crate::resident) input: TensorId,
    pub(in crate::resident) weights: [TensorId; K],
    pub(in crate::resident) outputs: [TensorId; K],
    pub(in crate::resident) last_index: usize,
}

impl<const K: usize> MultiLinearOperands<K> {
    pub(in crate::resident) fn from_nodes(nodes: &[TensorNode], indices: [usize; K]) -> Self {
        Self {
            input: nodes[indices[0]].inputs[0],
            weights: indices.map(|idx| nodes[idx].inputs[1]),
            outputs: indices.map(|idx| nodes[idx].outputs[0]),
            last_index: indices[K - 1],
        }
    }
}

/// Two or three consecutive projections of one input fused into one block-scaled MMA kernel.
#[derive(Clone, Copy)]
pub(in crate::resident) enum MultiLinear {
    Fp8Two(MultiLinearOperands<FUSED_TWO_OUTPUTS>),
    Fp8Three(MultiLinearOperands<FUSED_THREE_OUTPUTS>),
    Fp4Two(MultiLinearOperands<FUSED_TWO_OUTPUTS>, f32),
    Fp4Three(MultiLinearOperands<FUSED_THREE_OUTPUTS>, f32),
}

impl MultiLinear {
    pub(in crate::resident) const fn input(&self) -> TensorId {
        match self {
            Self::Fp8Two(ops) | Self::Fp4Two(ops, _) => ops.input,
            Self::Fp8Three(ops) | Self::Fp4Three(ops, _) => ops.input,
        }
    }
}

/// Down projection absorbing `silu(gate) * up`: node indices of the `SiLU` and multiply it
/// replaces, then the gate and up tensors it reads.
pub(in crate::resident) type Swiglu = (usize, usize, TensorId, TensorId);

/// Target-graph NVFP4 and block-scaled FP8 down projections whose input is `silu(gate) * up` with
/// no other reader of the `SiLU` or product rows. Their prompt capture quantizes straight from
/// gate and up.
const fn supports_swiglu(
    weight: Option<&ProjectionWeight>,
    activation: Option<ActivationQuantization>,
) -> bool {
    match (weight, activation) {
        (Some(weight), Some(ActivationQuantization::Fp4(_))) => weight.is_nvfp4(),
        (Some(ProjectionWeight::Fp8Block(w, ..)), Some(ActivationQuantization::Fp8Token)) => {
            w.columns().is_multiple_of(FP8_BLOCK_COLUMNS)
        }
        _ => false,
    }
}

fn swiglu_plan(
    graph: &infer_ir::DataflowGraph,
    weights: &ProgramWeights,
) -> BTreeMap<usize, Swiglu> {
    use infer_ir::TensorOp;
    let mut plan = BTreeMap::new();
    // The fused quantizers read F32 gate and up rows.
    if weights.fusion.is_some() || weights.activation_dtype == ActivationDtype::Bf16 {
        return plan;
    }
    let (producer, readers) = dataflow(graph);
    let results = [graph.hidden, graph.logits];
    let sole = |id, reader: usize| {
        !results.contains(&Some(id)) && readers.get(&id).is_some_and(|r| r[..] == [reader])
    };
    for (index, node) in graph.nodes.iter().enumerate() {
        if node.op != TensorOp::Linear
            || !supports_swiglu(
                weights.projections.get(&node.inputs[1]),
                weights.activation_quantization(node.inputs[1]),
            )
        {
            continue;
        }
        let product = node.inputs[0];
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

/// Gated-MLP capture plan of one prompt graph: the `SiLU` and multiply nodes absorbed into
/// their down projection, and the gate/up pairs that run as one fused pass at this width.
pub(in crate::resident) struct MlpPlan {
    pub(in crate::resident) swiglu: BTreeMap<usize, Swiglu>,
    pub(in crate::resident) fused: BTreeMap<usize, FusedMlp>,
    pub(in crate::resident) fused_downs: BTreeSet<usize>,
    pub(in crate::resident) native_swiglu: BTreeMap<usize, FusedMlp>,
    pub(in crate::resident) native_swiglu_downs: BTreeSet<usize>,
    /// Arena slot both BF16 products of a `native_swiglu` entry use when the library runs it.
    pub(in crate::resident) library: BTreeMap<usize, usize>,
    pub(in crate::resident) library_downs: BTreeSet<usize>,
    pub(in crate::resident) multi_linear: BTreeMap<usize, MultiLinear>,
    pub(in crate::resident) absorbed: BTreeSet<usize>,
    pub(in crate::resident) results: [Option<TensorId>; 2],
}

impl MlpPlan {
    pub(in crate::resident) fn new(
        graph: &infer_ir::DataflowGraph,
        weights: &ProgramWeights,
        geometry: (usize, &nvfp4_gemm::Workspace),
    ) -> Self {
        let swiglu = swiglu_plan(graph, weights);
        let fused = fused_mlp_plan(graph, weights, &swiglu, geometry);
        let fused_downs: BTreeSet<usize> = fused.values().map(|&(.., down)| down).collect();
        let native_swiglu = native_swiglu_plan(graph, weights, &swiglu, &fused_downs, geometry);
        let native_swiglu_downs: BTreeSet<usize> =
            native_swiglu.values().map(|&(.., down)| down).collect();
        let excluded_downs: BTreeSet<usize> = fused_downs
            .iter()
            .chain(native_swiglu_downs.iter())
            .copied()
            .collect();
        let multi_linear = multi_linear_plan(
            graph,
            weights,
            (&fused, &native_swiglu),
            &excluded_downs,
            geometry.0,
        );
        let absorbed = swiglu
            .values()
            .flat_map(|&(silu, multiply, ..)| [silu, multiply])
            .chain(
                fused
                    .iter()
                    .chain(native_swiglu.iter())
                    .map(|(&first, &(gate, up, _))| if first == gate { up } else { gate }),
            )
            .collect();
        Self {
            swiglu,
            fused,
            fused_downs,
            native_swiglu,
            native_swiglu_downs,
            library: BTreeMap::new(),
            library_downs: BTreeSet::new(),
            multi_linear,
            absorbed,
            results: [graph.hidden, graph.logits],
        }
    }

    /// Actual gate/up/down projection nodes retained by this prompt fusion plan.
    pub(in crate::resident) fn fused_projections(
        &self,
    ) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.fused.values().copied()
    }

    /// These linear nodes are recorded by the fused gate/up kernel, never by standalone GEMM.
    pub(in crate::resident) fn fuses_projection(&self, index: usize) -> bool {
        self.fused
            .values()
            .chain(self.native_swiglu.values())
            .any(|&(gate, up, _)| index == gate || index == up)
    }

    /// Nodes another node of the plan records; the capture skips them.
    pub(in crate::resident) fn absorbs(&self, index: usize) -> bool {
        self.absorbed.contains(&index)
    }
}

/// Producing node and reading nodes of every tensor.
type Dataflow = (BTreeMap<TensorId, usize>, BTreeMap<TensorId, Vec<usize>>);

fn dataflow(graph: &infer_ir::DataflowGraph) -> Dataflow {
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

fn fused_k_geometry_eligible<const K: usize>(
    rows: usize,
    outputs: [usize; K],
    columns: [usize; K],
) -> bool {
    if rows < MMA_FP8_FUSED3_MIN_ROWS || !rows.is_multiple_of(MMA_FP8_FUSED3_TILE_ROWS) {
        return false;
    }
    let k0 = columns[0];
    if k0 == 0 || columns.iter().any(|&k| k != k0) || !k0.is_multiple_of(FP8_BLOCK_COLUMNS) {
        return false;
    }
    if outputs
        .iter()
        .any(|&n| n == 0 || !n.is_multiple_of(FP8_BLOCK_COLUMNS))
    {
        return false;
    }
    let Some(n_sum) = outputs
        .iter()
        .try_fold(0usize, |acc, &n| acc.checked_add(n))
    else {
        return false;
    };
    let Some(weight_bytes) = n_sum.checked_mul(k0) else {
        return false;
    };
    let ctas = (n_sum / FP8_BLOCK_COLUMNS).saturating_mul(rows / MMA_FP8_FUSED3_TILE_ROWS);
    weight_bytes <= MMA_FP8_FUSED3_MAX_WEIGHT_BYTES && ctas >= MMA_FP8_FUSED3_SATURATION_CTAS
}

pub(in crate::resident) fn fused2_geometry_eligible(
    rows: usize,
    outputs: [usize; FUSED_TWO_OUTPUTS],
    columns: [usize; FUSED_TWO_OUTPUTS],
) -> bool {
    fused_k_geometry_eligible(rows, outputs, columns)
}

pub(in crate::resident) fn fused3_geometry_eligible(
    rows: usize,
    outputs: [usize; FUSED_THREE_OUTPUTS],
    columns: [usize; FUSED_THREE_OUTPUTS],
) -> bool {
    fused_k_geometry_eligible(rows, outputs, columns)
}

fn fp4_fused_candidate(
    graph: &infer_ir::DataflowGraph,
    weights: &ProgramWeights,
    fused_covered: &BTreeSet<usize>,
    idx: usize,
    shared_input: TensorId,
) -> Option<(usize, usize, f32)> {
    use infer_ir::TensorOp;
    if fused_covered.contains(&idx) {
        return None;
    }
    let node = graph.nodes.get(idx)?;
    if node.op != TensorOp::Linear
        || !node.states.is_empty()
        || node.inputs.len() != 2
        || node.outputs.len() != 1
        || node.inputs[0] != shared_input
        || graph.logits == Some(node.outputs[0])
        || weights.constants.contains_key(&node.inputs[0])
    {
        return None;
    }
    let Some(ActivationQuantization::Fp4(scale)) = weights.activation_quantization(node.inputs[1])
    else {
        return None;
    };
    let Some(ProjectionWeight::Fp4(w, _, _)) = weights.projections.get(&node.inputs[1]) else {
        return None;
    };
    let outputs = w.rows();
    let columns = w.columns();
    if outputs == 0
        || !outputs.is_multiple_of(MMA_FP4_FUSED_TILE_OUTPUTS)
        || columns < MMA_FP4_FUSED_K_ALIGN
        || !columns.is_multiple_of(MMA_FP4_FUSED_K_ALIGN)
    {
        return None;
    }
    Some((outputs, columns, scale))
}

fn fp8_fused_candidate(
    graph: &infer_ir::DataflowGraph,
    weights: &ProgramWeights,
    fused_covered: &BTreeSet<usize>,
    idx: usize,
    shared_input: TensorId,
) -> Option<(usize, usize)> {
    use infer_ir::TensorOp;
    if fused_covered.contains(&idx) {
        return None;
    }
    let node = graph.nodes.get(idx)?;
    if node.op != TensorOp::Linear
        || !node.states.is_empty()
        || node.inputs.len() != 2
        || node.outputs.len() != 1
        || node.inputs[0] != shared_input
        || graph.logits == Some(node.outputs[0])
        || weights.constants.contains_key(&node.inputs[0])
    {
        return None;
    }
    if weights.activation_quantization(node.inputs[1]) != Some(ActivationQuantization::Fp8Token) {
        return None;
    }
    let Some(ProjectionWeight::Fp8Block(w, _, Some(_))) = weights.projections.get(&node.inputs[1])
    else {
        return None;
    };
    let [outputs, columns] = w.shape();
    if outputs == 0
        || !outputs.is_multiple_of(FP8_BLOCK_COLUMNS)
        || !columns.is_multiple_of(FP8_BLOCK_COLUMNS)
    {
        return None;
    }
    Some((outputs, columns))
}

/// The activation input of a two-operand linear node, or `None` for any other node, including
/// nodes with no inputs at all.
pub(in crate::resident) fn linear_input(node: &TensorNode) -> Option<TensorId> {
    use infer_ir::TensorOp;
    match node.inputs.as_slice() {
        &[input, _] if node.op == TensorOp::Linear => Some(input),
        _ => None,
    }
}

fn multi_linear_plan(
    graph: &infer_ir::DataflowGraph,
    weights: &ProgramWeights,
    (fused, native_swiglu): (&BTreeMap<usize, FusedMlp>, &BTreeMap<usize, FusedMlp>),
    fused_downs: &BTreeSet<usize>,
    rows: usize,
) -> BTreeMap<usize, MultiLinear> {
    let mut plan = BTreeMap::new();
    let fp8_ok = rows >= MMA_FP8_FUSED3_MIN_ROWS && rows.is_multiple_of(MMA_FP8_FUSED3_TILE_ROWS);
    let fp4_ok = rows >= MMA_FP4_FUSED_MIN_ROWS && rows.is_multiple_of(MMA_FP4_FUSED_TILE_ROWS);
    if weights.fusion.is_some() || (!fp8_ok && !fp4_ok) {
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
        let node0 = &graph.nodes[idx];
        let Some(input_id) = linear_input(node0) else {
            idx += 1;
            continue;
        };
        if fp8_ok
            && let (Some((n0, k0)), Some((n1, k1))) = (
                fp8_fused_candidate(graph, weights, &fused_covered, idx, input_id),
                fp8_fused_candidate(graph, weights, &fused_covered, idx + 1, input_id),
            )
        {
            if idx + 2 < graph.nodes.len()
                && let Some((n2, k2)) =
                    fp8_fused_candidate(graph, weights, &fused_covered, idx + 2, input_id)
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
            && let (Some((_, k0, s0)), Some((_, k1, s1))) = (
                fp4_fused_candidate(graph, weights, &fused_covered, idx, input_id),
                fp4_fused_candidate(graph, weights, &fused_covered, idx + 1, input_id),
            )
            && k0 == k1
            && s0.to_bits() == s1.to_bits()
        {
            if idx + 2 < graph.nodes.len()
                && let Some((_, k2, s2)) =
                    fp4_fused_candidate(graph, weights, &fused_covered, idx + 2, input_id)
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

/// Gate, up and down node indices of a gated MLP recorded as one fused gate/up pass.
pub(in crate::resident) type FusedMlp = (usize, usize, usize);

/// [`swiglu_plan`] entries whose gate and up projections can also run as one pass at `rows`
/// prompt lanes, keyed by whichever projection comes first. Both projections must read the same
/// input with the same FP4 activation scale and feed only the absorbed `SiLU` and multiply.
fn fused_mlp_plan(
    graph: &infer_ir::DataflowGraph,
    weights: &ProgramWeights,
    swiglu: &BTreeMap<usize, Swiglu>,
    (rows, nvfp4): (usize, &nvfp4_gemm::Workspace),
) -> BTreeMap<usize, FusedMlp> {
    let (producer, readers) = dataflow(graph);
    let fp4_scale = |node: &TensorNode| match (
        weights.projections.get(&node.inputs[1]),
        weights.activation_quantization(node.inputs[1]),
    ) {
        (Some(weight), Some(ActivationQuantization::Fp4(scale))) if weight.is_nvfp4() => {
            Some(scale.to_bits())
        }
        _ => None,
    };
    let sizes: BTreeMap<_, _> = graph
        .tensors
        .iter()
        .filter_map(|tensor| Some((tensor.id, tensor.elements().ok()?)))
        .collect();
    let mut plan = BTreeMap::new();
    // A prompt pass lets the gate and up projections run as tensor-core GEMMs instead of the
    // fused scalar kernel; the down projection keeps its fused quantizer below.
    if rows >= FP4_MMA_MIN_ROWS {
        return plan;
    }
    for (&down, &(silu, multiply, gate_output, up_output)) in swiglu {
        let (Some(&gate), Some(&up)) = (producer.get(&gate_output), producer.get(&up_output))
        else {
            continue;
        };
        let [gate_node, up_node] = [&graph.nodes[gate], &graph.nodes[up]];
        let (Some(gate_input), Some(up_input)) = (linear_input(gate_node), linear_input(up_node))
        else {
            continue;
        };
        let sole = |id, reader: usize| readers.get(&id).is_some_and(|r| r[..] == [reader]);
        let (Some(&columns), Some(&hidden)) = (sizes.get(&gate_input), sizes.get(&gate_output))
        else {
            continue;
        };
        if gate_input != up_input
            || fp4_scale(gate_node).is_none()
            || fp4_scale(gate_node) != fp4_scale(up_node)
            || !sole(gate_output, silu)
            || !sole(up_output, multiply)
            || sizes.get(&up_output) != Some(&hidden)
            || !nvfp4.gate_up_swiglu_ready(rows, columns, hidden)
        {
            continue;
        }
        plan.insert(gate.min(up), (gate, up, down));
    }
    plan
}

/// [`swiglu_plan`] entries eligible for the native fused NVFP4 gate/up `SwiGLU` kernel.
fn native_swiglu_plan(
    graph: &infer_ir::DataflowGraph,
    weights: &ProgramWeights,
    swiglu: &BTreeMap<usize, Swiglu>,
    legacy_downs: &BTreeSet<usize>,
    (rows, nvfp4): (usize, &nvfp4_gemm::Workspace),
) -> BTreeMap<usize, FusedMlp> {
    use infer_ir::TensorOp;
    let (producer, readers) = dataflow(graph);
    let fp4_scale = |node: &TensorNode| match (
        weights.projections.get(&node.inputs[1]),
        weights.activation_quantization(node.inputs[1]),
    ) {
        (Some(weight), Some(ActivationQuantization::Fp4(scale))) if weight.is_nvfp4() => {
            Some(scale.to_bits())
        }
        _ => None,
    };
    let sizes: BTreeMap<_, _> = graph
        .tensors
        .iter()
        .filter_map(|tensor| Some((tensor.id, tensor.elements().ok()?)))
        .collect();
    let mut plan = BTreeMap::new();
    if rows == 0 {
        return plan;
    }
    for (&down, &(silu, multiply, gate_output, up_output)) in swiglu {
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
        let sole = |id, reader: usize| readers.get(&id).is_some_and(|r| r[..] == [reader]);
        let (Some(&columns), Some(&hidden)) = (sizes.get(&gate_input), sizes.get(&gate_output))
        else {
            continue;
        };
        let (Some(gw), Some(uw)) = (
            weights.projections.get(&gate_node.inputs[1]),
            weights.projections.get(&up_node.inputs[1]),
        ) else {
            continue;
        };
        let clean_span = (first + 1..down).all(|idx| {
            idx == second
                || idx == silu
                || idx == multiply
                || !matches!(
                    graph.nodes[idx].op,
                    TensorOp::Linear | TensorOp::Norm { .. }
                )
        });
        if gate_input != up_input
            || fp4_scale(gate_node).is_none()
            || fp4_scale(gate_node) != fp4_scale(up_node)
            || !sole(gate_output, silu)
            || !sole(up_output, multiply)
            || sizes.get(&up_output) != Some(&hidden)
            || !clean_span
            || !nvfp4.fp4_swiglu_ready(gw, uw, rows, columns, hidden)
        {
            continue;
        }
        plan.insert(first, (gate, up, down));
    }
    plan
}
