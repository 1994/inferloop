mod dense;
mod norm;
use super::planning::prompt_scratch::Partials;
use super::projection_lowering::{Format, Lowering, Mode, lower};
use super::{ProgramWeights, capture::error};
use crate::buffers::{RowMajor, buffer};
use crate::constants::FP4_MMA_MIN_ROWS;
use crate::constants::FP8_BLOCK_COLUMNS;
use crate::constants::PREFILL_GEMM_TILE_K;
use crate::constants::PREFILL_GEMM_TILE_N;
use crate::constants::PREFILL_LANES;
use crate::constants::PREFILL_NVFP4_TILE_N;
use crate::constants::PREFILL_SPLIT_K;
use crate::constants::{DEFAULT_TILE_COLUMNS, DEFAULT_TILE_ROWS};
use crate::device::CudaDevice;
use crate::kernel_source::runtime::bf16;
use crate::launch::cublaslt::Support;
use crate::mlp::Matrix;
use crate::strategy::LinearTiling;
use crate::tuning::pool_dense::Choice as PromptChoice;
use crate::{device::DeviceProfile, mlp::ProjectionWeight};
pub(super) use dense::DensePlan;
use infer_cuda_kernels::contract::{
    Bf16, Buffer, DenseKernel, DenseRowsPlan, FUSED_THREE_OUTPUTS, FUSED_TWO_OUTPUTS, Kernels,
    PromptPlan, Recording, RowsKernel, RowsPlan, SplitGemmPlan,
};
use infer_ir::TensorNode;
pub(super) use norm::record as record_fused_norm;
#[cfg(test)]
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};

use super::ActivationDtype;
use super::arena::SlotMemory;
use super::nvfp4_gemm;
use super::nvfp4_gemm::{MlpExtents, MlpScales};
use super::program;
use crate::launch::projection_policy::{narrow_dense_layout, vendor_dense};
use infer_core::{Result, TensorId};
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
struct MultiLinearOperands<const K: usize> {
    input: TensorId,
    weights: [TensorId; K],
    outputs: [TensorId; K],
    last_index: usize,
}

impl<const K: usize> MultiLinearOperands<K> {
    fn from_nodes(nodes: &[TensorNode], indices: [usize; K]) -> Self {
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
enum MultiLinear {
    Fp8Two(MultiLinearOperands<FUSED_TWO_OUTPUTS>),
    Fp8Three(MultiLinearOperands<FUSED_THREE_OUTPUTS>),
    Fp4Two(MultiLinearOperands<FUSED_TWO_OUTPUTS>, f32),
    Fp4Three(MultiLinearOperands<FUSED_THREE_OUTPUTS>, f32),
}

impl MultiLinear {
    const fn input(&self) -> TensorId {
        match self {
            Self::Fp8Two(ops) | Self::Fp4Two(ops, _) => ops.input,
            Self::Fp8Three(ops) | Self::Fp4Three(ops, _) => ops.input,
        }
    }
}

const NARROW_DENSE_TILE: [usize; 2] = [PREFILL_LANES, 16];

/// Down projection absorbing `silu(gate) * up`: node indices of the `SiLU` and multiply it
/// replaces, then the gate and up tensors it reads.
type Swiglu = (usize, usize, TensorId, TensorId);

/// Target-graph NVFP4 and block-scaled FP8 down projections whose input is `silu(gate) * up` with
/// no other reader of the `SiLU` or product rows. Their prompt capture quantizes straight from
/// gate and up.
const fn supports_swiglu(
    weight: Option<&ProjectionWeight>,
    activation: Option<program::ActivationQuantization>,
) -> bool {
    match (weight, activation) {
        (Some(weight), Some(program::ActivationQuantization::Fp4(_))) => weight.is_nvfp4(),
        (
            Some(ProjectionWeight::Fp8Block(w, ..)),
            Some(program::ActivationQuantization::Fp8Token),
        ) => w.columns().is_multiple_of(FP8_BLOCK_COLUMNS),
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
pub(super) struct MlpPlan {
    swiglu: BTreeMap<usize, Swiglu>,
    fused: BTreeMap<usize, FusedMlp>,
    fused_downs: BTreeSet<usize>,
    native_swiglu: BTreeMap<usize, FusedMlp>,
    native_swiglu_downs: BTreeSet<usize>,
    /// Arena slot both BF16 products of a `native_swiglu` entry use when the library runs it.
    library: BTreeMap<usize, usize>,
    library_downs: BTreeSet<usize>,
    multi_linear: BTreeMap<usize, MultiLinear>,
    absorbed: BTreeSet<usize>,
    results: [Option<TensorId>; 2],
}

impl MlpPlan {
    /// Move the fused MLPs the library runs onto it. Asks the library for algorithms, so it must
    /// run before capture.
    pub(super) fn prepare_library(
        &mut self,
        device: &CudaDevice,
        graph: &infer_ir::DataflowGraph,
        weights: &ProgramWeights,
        arena: &super::ActivationArena,
        nvfp4: &mut nvfp4_gemm::Workspace,
    ) -> Result<()> {
        if !weights.attention_profile.is_bf16() {
            return Ok(());
        }
        for (&first, &nodes) in &self.native_swiglu {
            let (gate, _, down) = nodes;
            let Some(products) = exclusive_products(graph, arena, &self.swiglu, first, nodes)?
            else {
                continue;
            };
            let extents = mlp_extents(arena, &graph.nodes, gate, down)?;
            if nvfp4.prepare_library_mlp(extents) {
                nvfp4.reserve_scale_tiles(device, graph, weights, extents.rows)?;
                self.library.insert(first, products);
                self.library_downs.insert(down);
            }
        }
        Ok(())
    }

    /// Actual gate/up/down projection nodes retained by this prompt fusion plan.
    pub(super) fn fused_projections(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.fused.values().copied()
    }

    pub(super) fn new(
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

    /// These linear nodes are recorded by the fused gate/up kernel, never by standalone GEMM.
    pub(super) fn fuses_projection(&self, index: usize) -> bool {
        self.fused
            .values()
            .chain(self.native_swiglu.values())
            .any(|&(gate, up, _)| index == gate || index == up)
    }

    /// Nodes another node of the plan records; the capture skips them.
    pub(super) fn absorbs(&self, index: usize) -> bool {
        self.absorbed.contains(&index)
    }

    /// Record a two- (`Gate+Up`) or three-way (`Q+K+V`) block-128 FP8 sibling projection starting at `index`.
    /// When recorded, returns `Some(last_index)` so callers skip the fused trailing nodes.
    pub(super) fn record_multi_linear(
        &self,
        scope: &Recording<'_>,
        index: usize,
        arena: &super::ActivationArena,
        weights: &ProgramWeights,
        nvfp4: &mut nvfp4_gemm::Workspace,
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<Option<usize>> {
        let Some(plan) = self.multi_linear.get(&index).copied() else {
            return Ok(None);
        };
        if arena.activation_bf16(plan.input()).is_ok() {
            return Ok(None);
        }
        match plan {
            MultiLinear::Fp8Two(operands) => record_multi_linear_k(
                operands,
                arena,
                weights,
                nvfp4,
                nvfp4_gemm::Workspace::fp8_block_fused_ready,
                |nv, w, input, out, columns| {
                    nv.record_fp8_block_fused2(
                        (&weights.kernels, scope),
                        w,
                        input,
                        out,
                        columns,
                        active_rows,
                    )
                },
            ),
            MultiLinear::Fp8Three(operands) => record_multi_linear_k(
                operands,
                arena,
                weights,
                nvfp4,
                nvfp4_gemm::Workspace::fp8_block_fused_ready,
                |nv, w, input, out, columns| {
                    nv.record_fp8_block_fused3(
                        (&weights.kernels, scope),
                        w,
                        input,
                        out,
                        columns,
                        active_rows,
                    )
                },
            ),
            MultiLinear::Fp4Two(operands, scale) => record_multi_linear_k(
                operands,
                arena,
                weights,
                nvfp4,
                nvfp4_gemm::Workspace::fp4_fused_ready,
                |nv, w, input, out, columns| {
                    nv.record_fp4_fused2(
                        (&weights.kernels, scope),
                        w,
                        scale,
                        input,
                        out,
                        columns,
                        active_rows,
                    )
                },
            ),
            MultiLinear::Fp4Three(operands, scale) => record_multi_linear_k(
                operands,
                arena,
                weights,
                nvfp4,
                nvfp4_gemm::Workspace::fp4_fused_ready,
                |nv, w, input, out, columns| {
                    nv.record_fp4_fused3(
                        (&weights.kernels, scope),
                        w,
                        scale,
                        input,
                        out,
                        columns,
                        active_rows,
                    )
                },
            ),
        }
    }

    /// Record node `index` when the plan owns it. False leaves it to the ordinary dispatch.
    pub(super) fn record(
        &self,
        scope: &Recording<'_>,
        (index, nodes): (usize, &[TensorNode]),
        arena: &super::ActivationArena,
        weights: &ProgramWeights,
        nvfp4: &mut nvfp4_gemm::Workspace,
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<bool> {
        // Input-free nodes such as per-layer embeddings are never projections.
        let Some(&input) = nodes[index].inputs.first() else {
            return Ok(false);
        };
        if arena.activation_bf16(input).is_ok() {
            return Ok(false);
        }
        if let Some(&(gate, up, down)) = self.fused.get(&index) {
            let projections = (&nodes[gate], &nodes[up], &nodes[down]);
            record_fused_mlp(scope, projections, arena, weights, nvfp4)?;
            return Ok(true);
        }
        if let Some(&(gate, up, down)) = self.native_swiglu.get(&index) {
            let projections = (&nodes[gate], &nodes[up], &nodes[down]);
            if let Some(&products) = self.library.get(&index) {
                record_library_mlp(
                    scope,
                    projections,
                    (arena, products),
                    weights,
                    nvfp4,
                    mlp_extents(arena, nodes, gate, down)?,
                )?;
                return Ok(true);
            }
            record_native_swiglu_mlp(scope, projections, arena, weights, nvfp4, active_rows)?;
            return Ok(true);
        }
        let node = &nodes[index];
        if self.fused_downs.contains(&index) {
            record_fused_down(scope, node, arena, weights, nvfp4)?;
            return Ok(true);
        }
        if self.library_downs.contains(&index) {
            record_library_down(scope, node, arena, weights, nvfp4)?;
            return Ok(true);
        }
        if self.native_swiglu_downs.contains(&index) {
            record_native_swiglu_down(scope, node, arena, weights, nvfp4, active_rows)?;
            return Ok(true);
        }
        let Some(&(.., gate, up)) = self.swiglu.get(&index) else {
            return Ok(false);
        };
        if !record_swiglu(scope, node, (gate, up), arena, weights, nvfp4, active_rows)? {
            return Err(error("fused SwiGLU projection"));
        }
        Ok(true)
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

fn record_multi_linear_k<'a, const K: usize>(
    operands: MultiLinearOperands<K>,
    arena: &super::ActivationArena,
    weights: &'a ProgramWeights,
    nvfp4: &mut nvfp4_gemm::Workspace,
    ready: impl Fn(&nvfp4_gemm::Workspace, &ProjectionWeight, RowMajor<'_, f32>, usize) -> bool,
    launch: impl FnOnce(
        &mut nvfp4_gemm::Workspace,
        [&'a ProjectionWeight; K],
        Buffer<'_, f32>,
        [RowMajor<'_, f32>; K],
        usize,
    ) -> Result<()>,
) -> Result<Option<usize>> {
    let width = arena.lanes();
    let input = arena.activation(operands.input).map_err(error)?;
    let columns = input.len() / width;
    let mut out_rows = Vec::with_capacity(K);
    let mut proj_weights = Vec::with_capacity(K);
    let mut out_slots = [0usize; K];
    let input_slot = arena.slot(operands.input).map_err(error)?;
    for slot_idx in 0..K {
        let weight = weights
            .projections
            .get(&operands.weights[slot_idx])
            .ok_or_else(|| error("fused projection weight"))?;
        let out_slot = arena.slot(operands.outputs[slot_idx]).map_err(error)?;
        if out_slot == input_slot || out_slots[..slot_idx].contains(&out_slot) {
            return Ok(None);
        }
        out_slots[slot_idx] = out_slot;
        let buf = arena
            .activation(operands.outputs[slot_idx])
            .map_err(error)?;
        let row = RowMajor::new(buf, width, buf.len() / width)?;
        if !ready(nvfp4, weight, row, columns) {
            return Ok(None);
        }
        out_rows.push(row);
        proj_weights.push(weight);
    }
    let w_arr: [&'a ProjectionWeight; K] = proj_weights
        .try_into()
        .map_err(|_| error("fused weight count mismatch"))?;
    let out_arr: [RowMajor<'_, f32>; K] = out_rows
        .try_into()
        .map_err(|_| error("fused output count mismatch"))?;
    launch(nvfp4, w_arr, input, out_arr, columns)?;
    Ok(Some(operands.last_index))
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

fn fused2_geometry_eligible(
    rows: usize,
    outputs: [usize; FUSED_TWO_OUTPUTS],
    columns: [usize; FUSED_TWO_OUTPUTS],
) -> bool {
    fused_k_geometry_eligible(rows, outputs, columns)
}

fn fused3_geometry_eligible(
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
    let Some(program::ActivationQuantization::Fp4(scale)) =
        weights.activation_quantization(node.inputs[1])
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
    if weights.activation_quantization(node.inputs[1])
        != Some(program::ActivationQuantization::Fp8Token)
    {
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
fn linear_input(node: &TensorNode) -> Option<TensorId> {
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
type FusedMlp = (usize, usize, usize);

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
        (Some(weight), Some(program::ActivationQuantization::Fp4(scale))) if weight.is_nvfp4() => {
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
        (Some(weight), Some(program::ActivationQuantization::Fp4(scale))) if weight.is_nvfp4() => {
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

/// Extents of the gated MLP whose gate and down projections are these nodes.
fn mlp_extents(
    arena: &super::ActivationArena,
    nodes: &[TensorNode],
    gate: usize,
    down: usize,
) -> Result<MlpExtents> {
    let rows = arena.lanes();
    let width = |id| Ok(arena.get(id).map_err(error)?.len() / rows);
    Ok(MlpExtents {
        rows,
        columns: width(nodes[gate].inputs[0])?,
        hidden: width(nodes[gate].outputs[0])?,
        outputs: width(nodes[down].outputs[0])?,
    })
}

/// The arena slot of the MLP's first projection when only this MLP can hold it from there to its
/// down projection. No node of a fused MLP writes its F32 value, so the slot is free scratch.
fn exclusive_products(
    graph: &infer_ir::DataflowGraph,
    arena: &super::ActivationArena,
    swiglu: &BTreeMap<usize, Swiglu>,
    first: usize,
    (gate, up, down): FusedMlp,
) -> Result<Option<usize>> {
    let Some(&(silu, multiply, ..)) = swiglu.get(&down) else {
        return Ok(None);
    };
    let node = &graph.nodes[first];
    let slot = arena.slot(node.outputs[0]).map_err(error)?;
    // A node outside the MLP could own the slot after the first product's last reader.
    let exclusive = (first..down).all(|index| [gate, up, silu, multiply].contains(&index))
        && slot != arena.slot(node.inputs[0]).map_err(error)?
        && arena.memory(slot).map_err(error)?.dtype() == ActivationDtype::F32;
    Ok(exclusive.then_some(slot))
}

fn fp4_projection<'a>(
    weights: &'a ProgramWeights,
    node: &TensorNode,
) -> Result<(&'a ProjectionWeight, f32)> {
    match (
        weights.projections.get(&node.inputs[1]),
        weights.activation_quantization(node.inputs[1]),
    ) {
        (Some(weight), Some(program::ActivationQuantization::Fp4(scale))) => Ok((weight, scale)),
        _ => Err(error("library MLP projection")),
    }
}

/// Record the gate and up projections of a library MLP and the down projection's codes.
fn record_library_mlp(
    scope: &Recording<'_>,
    (gate, up, down): (&TensorNode, &TensorNode, &TensorNode),
    (arena, products): (&super::ActivationArena, usize),
    weights: &ProgramWeights,
    nvfp4: &mut nvfp4_gemm::Workspace,
    extents: MlpExtents,
) -> Result<()> {
    let (gate_weight, input_scale) = fp4_projection(weights, gate)?;
    let (up_weight, _) = fp4_projection(weights, up)?;
    let (_, down_scale) = fp4_projection(weights, down)?;
    nvfp4.record_library_swiglu(
        (&weights.kernels, scope),
        [gate_weight, up_weight],
        MlpScales {
            input: input_scale,
            down: down_scale,
        },
        arena.activation(gate.inputs[0]).map_err(error)?,
        &arena.memory(products).map_err(error)?,
        extents,
    )
}

/// Record the down projection of a library MLP from its prepared codes.
fn record_library_down(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &super::ActivationArena,
    weights: &ProgramWeights,
    nvfp4: &nvfp4_gemm::Workspace,
) -> Result<()> {
    let (weight, scale) = fp4_projection(weights, node)?;
    let width = arena.lanes();
    let hidden = arena.get(node.inputs[0]).map_err(error)?.len() / width;
    let output = arena.activation(node.outputs[0]).map_err(error)?;
    nvfp4.record_library_down(
        scope,
        weight,
        scale,
        RowMajor::new(output, width, output.len() / width)?,
        hidden,
    )
}

/// Record a [`native_swiglu_plan`] gate/up pass into the down projection's FP4 buffers.
fn record_native_swiglu_mlp(
    scope: &Recording<'_>,
    (gate, up, down): (&TensorNode, &TensorNode, &TensorNode),
    arena: &super::ActivationArena,
    weights: &ProgramWeights,
    nvfp4: &mut nvfp4_gemm::Workspace,
    active_rows: Option<Buffer<'_, i32>>,
) -> Result<()> {
    let scale = |node: &TensorNode| match weights.activation_quantization(node.inputs[1]) {
        Some(program::ActivationQuantization::Fp4(scale)) => Ok(scale),
        _ => Err(error("native fused SwiGLU activation scale")),
    };
    let weight = |node: &TensorNode| {
        weights
            .projections
            .get(&node.inputs[1])
            .ok_or_else(|| error("native fused SwiGLU projection"))
    };
    let width = arena.lanes();
    let input = arena.activation(gate.inputs[0]).map_err(error)?;
    let columns = input.len() / width;
    let hidden = arena.get(gate.outputs[0]).map_err(error)?.len() / width;
    nvfp4.record_fp4_swiglu_active(
        (&weights.kernels, scope),
        (weight(gate)?, weight(up)?),
        (scale(gate)?, scale(down)?),
        input,
        (width, columns, hidden),
        active_rows,
    )
}

/// Record the down projection of a [`native_swiglu_plan`] entry from its prepared FP4 buffers.
fn record_native_swiglu_down(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &super::ActivationArena,
    weights: &ProgramWeights,
    nvfp4: &nvfp4_gemm::Workspace,
    active_rows: Option<Buffer<'_, i32>>,
) -> Result<()> {
    let Some(program::ActivationQuantization::Fp4(scale)) =
        weights.activation_quantization(node.inputs[1])
    else {
        return Err(error("native fused SwiGLU down scale"));
    };
    let weight = weights
        .projections
        .get(&node.inputs[1])
        .ok_or_else(|| error("prefill projection"))?;
    let width = arena.lanes();
    let columns = arena.get(node.inputs[0]).map_err(error)?.len() / width;
    let output = arena.activation(node.outputs[0]).map_err(error)?;
    nvfp4.record_prequantized_active(
        (&weights.kernels, scope),
        weight,
        scale,
        RowMajor::new(output, width, output.len() / width)?,
        columns,
        active_rows,
    )
}

/// Record a [`fused_mlp_plan`] gate/up pass into the down projection's activation codes.
fn record_fused_mlp(
    scope: &Recording<'_>,
    (gate, up, down): (&TensorNode, &TensorNode, &TensorNode),
    arena: &super::ActivationArena,
    weights: &ProgramWeights,
    nvfp4: &mut nvfp4_gemm::Workspace,
) -> Result<()> {
    let scale = |node: &TensorNode| match weights.activation_quantization(node.inputs[1]) {
        Some(program::ActivationQuantization::Fp4(scale)) => Ok(scale),
        _ => Err(error("fused SwiGLU activation scale")),
    };
    let weight = |node: &TensorNode| {
        weights
            .projections
            .get(&node.inputs[1])
            .ok_or_else(|| error("fused SwiGLU projection"))
    };
    let width = arena.lanes();
    let input = arena.activation(gate.inputs[0]).map_err(error)?;
    let columns = input.len() / width;
    let hidden = arena.get(gate.outputs[0]).map_err(error)?.len() / width;
    nvfp4.record_gate_up_swiglu(
        (&weights.kernels, scope),
        (weight(gate)?, weight(up)?),
        (scale(gate)?, scale(down)?),
        input,
        (width, columns, hidden),
    )
}

/// Record the down projection of a [`fused_mlp_plan`] entry from its prepared codes.
fn record_fused_down(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &super::ActivationArena,
    weights: &ProgramWeights,
    nvfp4: &nvfp4_gemm::Workspace,
) -> Result<()> {
    let Some(program::ActivationQuantization::Fp4(scale)) =
        weights.activation_quantization(node.inputs[1])
    else {
        return Err(error("fused SwiGLU down scale"));
    };
    let weight = weights
        .projections
        .get(&node.inputs[1])
        .ok_or_else(|| error("prefill projection"))?;
    let width = arena.lanes();
    let columns = arena.get(node.inputs[0]).map_err(error)?.len() / width;
    let output = arena.activation(node.outputs[0]).map_err(error)?;
    nvfp4.record_prequantized(
        (&weights.kernels, scope),
        weight,
        scale,
        RowMajor::new(output, width, output.len() / width)?,
        columns,
    )?;
    Ok(())
}

/// Record a [`swiglu_plan`] down projection. False leaves nothing recorded.
fn record_swiglu(
    scope: &Recording<'_>,
    node: &TensorNode,
    (gate, up): (TensorId, TensorId),
    arena: &super::ActivationArena,
    weights: &ProgramWeights,
    nvfp4: &mut nvfp4_gemm::Workspace,
    active_rows: Option<Buffer<'_, i32>>,
) -> Result<bool> {
    let weight = weights
        .projections
        .get(&node.inputs[1])
        .ok_or_else(|| error("prefill projection"))?;
    let width = arena.lanes();
    let output = arena.activation(node.outputs[0]).map_err(error)?;
    let output = RowMajor::new(output, width, output.len() / width)?;
    let gate = arena.activation(gate).map_err(error)?;
    let columns = gate.len() / width;
    let up = arena.activation(up).map_err(error)?;
    match weights.activation_quantization(node.inputs[1]) {
        Some(program::ActivationQuantization::Fp4(scale)) => {
            nvfp4.record_swiglu_input_active(
                (&weights.kernels, scope),
                weight,
                scale,
                gate,
                up,
                output,
                columns,
                active_rows,
            )?;
            Ok(true)
        }
        Some(program::ActivationQuantization::Fp8Token)
            if matches!(weight, ProjectionWeight::Fp8Block(..)) =>
        {
            nvfp4.record_swiglu_fp8_input_active(
                (&weights.kernels, scope),
                weight,
                (gate, up),
                output,
                columns,
                active_rows,
            )?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn record_prompt_dense_bf16_weight(
    scope: &Recording<'_>,
    weights: &ProgramWeights,
    input: Buffer<'_, Bf16>,
    dense: &Matrix<bf16>,
    output_memory: &SlotMemory,
    delegated: Option<&mut Support>,
    (width, outputs, columns): (usize, usize, usize),
) -> Result<()> {
    let plan = DenseRowsPlan {
        kernel: DenseKernel::Native,
        rows: width,
        outputs,
        columns,
    };
    if output_memory.dtype() == ActivationDtype::Bf16 {
        let out = output_memory.buffer_bf16().map_err(error)?;
        if let Some(support) = delegated
            && support.record_dense_bf16(scope, input, dense, out, (width, outputs, columns))?
        {
            return Ok(());
        }
        return weights
            .kernels
            .projection
            .dense_bf16(scope, &plan, out, input, buffer(dense)?)
            .map_err(error);
    }
    let out = buffer(output_memory)?;
    if let Some(support) = delegated
        && support.record_dense_bf16_f32(scope, input, dense, out, (width, outputs, columns))?
    {
        return Ok(());
    }
    weights
        .kernels
        .projection
        .dense_bf16_f32(scope, &plan, out, input, buffer(dense)?)
        .map_err(error)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Prompt BF16 projection forwards arena, workspaces and quantized partials"
)]
fn record_prompt_dense_bf16(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &super::ActivationArena,
    weights: &ProgramWeights,
    input: Buffer<'_, Bf16>,
    mut delegated: Option<&mut Support>,
    nvfp4: &mut nvfp4_gemm::Workspace,
    partials: &Partials,
    active_rows: Option<Buffer<'_, i32>>,
) -> Result<()> {
    let width = arena.lanes();
    let output_slot = arena.slot(node.outputs[0]).map_err(error)?;
    let output_memory = arena.memory(output_slot).map_err(error)?;
    if width == 0
        || !input.len().is_multiple_of(width)
        || !output_memory.len().is_multiple_of(width)
    {
        return Err(error("BF16 prompt projection geometry"));
    }
    let columns = input.len() / width;
    let outputs = output_memory.len() / width;
    let weight = weights
        .projections
        .get(&node.inputs[1])
        .ok_or_else(|| error("BF16 prompt projection weight"))?;
    if let Some(support) = delegated.as_deref_mut() {
        support.clear_narrow_cache();
    }
    if let Some(dense) = weight.dense() {
        nvfp4.clear_quant_reuse();
        return record_prompt_dense_bf16_weight(
            scope,
            weights,
            input,
            dense,
            &output_memory,
            delegated,
            (width, outputs, columns),
        );
    }
    let out_len = if output_memory.dtype() == ActivationDtype::Bf16 {
        output_memory.len()
    } else {
        0
    };
    // The output leads the bridge: a library GEMM accepts only an aligned one.
    let [out_f32, widened] = arena.bridge_slices([out_len, input.len()])?;
    if out_len > 0
        && nvfp4.record_library_bf16(
            (&weights.kernels, scope),
            (weight, weights.activation_quantization(node.inputs[1])),
            (input, columns),
            (output_memory.buffer_bf16().map_err(error)?, out_f32),
            width,
        )?
    {
        return Ok(());
    }
    nvfp4.clear_quant_reuse();
    let flat = if out_len > 0 {
        out_f32
    } else {
        buffer(&output_memory)?
    };
    let output = RowMajor::new(flat, width, outputs)?;
    weights
        .kernels
        .state
        .widen_bf16(scope, widened, input)
        .map_err(error)?;
    let activation = weights.activation_quantization(node.inputs[1]);
    let shape = [width, outputs, columns];
    let lowering = lower(Format::of(weight), activation, Mode::Prompt, shape)?;
    match lowering {
        Lowering::Quantized(quantized) => {
            nvfp4_gemm::record_certified_active(
                (&weights.kernels, scope),
                nvfp4,
                weight,
                quantized,
                (widened, output, columns),
                active_rows,
            )?;
        }
        Lowering::PromptDense => {
            return Err(error("prompt quantized lowering resolved to dense"));
        }
        other => record_non_dense_prompt(
            scope,
            weights,
            partials,
            other,
            weight,
            output,
            widened,
            (width, outputs, columns),
        )?,
    }
    if out_len > 0 {
        weights
            .kernels
            .projection
            .narrow_bf16(scope, output_memory.buffer_bf16().map_err(error)?, out_f32)
            .map_err(error)?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Prompt Linear dispatch forwards arena, strategy workspaces, and optional active_rows metadata"
)]
pub(super) fn record_active(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &super::ActivationArena,
    weights: &ProgramWeights,
    partials: &Partials,
    nvfp4: &mut nvfp4_gemm::Workspace,
    mut delegated: Option<&mut Support>,
    active_rows: Option<Buffer<'_, i32>>,
) -> Result<()> {
    if weights.constants.contains_key(&node.inputs[0]) {
        return Err(error("prefill32 constant linear input"));
    }
    if let Ok(input) = arena.activation_bf16(node.inputs[0]) {
        return record_prompt_dense_bf16(
            scope,
            node,
            arena,
            weights,
            input,
            delegated,
            nvfp4,
            partials,
            active_rows,
        );
    }
    let width = arena.lanes();
    let output = arena.activation(node.outputs[0]).map_err(error)?;
    let flat = output.len();
    let output = RowMajor::new(output, width, flat / width)?;
    let flat_input = arena.activation(node.inputs[0]).map_err(error)?;
    let columns = flat_input.len() / width;
    let weight = weights
        .projections
        .get(&node.inputs[1])
        .ok_or_else(|| error("prefill projection"))?;
    let activation = weights.activation_quantization(node.inputs[1]);
    let shape = [width, flat / width, columns];
    let lowering = lower(Format::of(weight), activation, Mode::Prompt, shape)?;
    if let Lowering::Quantized(quantized) = lowering {
        if let Some(support) = delegated {
            support.clear_narrow_cache();
        }
        return nvfp4_gemm::record_certified_active(
            (&weights.kernels, scope),
            nvfp4,
            weight,
            quantized,
            (flat_input, output, columns),
            active_rows,
        );
    }
    nvfp4.clear_quant_reuse();
    if lowering != Lowering::PromptDense
        && let Some(support) = delegated.as_deref_mut()
    {
        support.clear_narrow_cache();
    }
    match lowering {
        Lowering::PromptDense => {
            let dense = weight
                .dense()
                .ok_or_else(|| error(format!("prompt projection lowered to {lowering:?}")))?;
            record_prompt_dense(
                scope,
                weights,
                (flat_input, dense),
                output,
                (width, flat / width, columns),
                (nvfp4, delegated),
            )
        }
        other => record_non_dense_prompt(
            scope,
            weights,
            partials,
            other,
            weight,
            output,
            flat_input,
            (width, flat / width, columns),
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Forwards lowered non-dense prompt projection operands cleanly outside record"
)]
fn record_non_dense_prompt(
    scope: &Recording<'_>,
    weights: &ProgramWeights,
    partials: &Partials,
    lowering: Lowering,
    weight: &ProjectionWeight,
    output: RowMajor<'_, f32>,
    flat_input: Buffer<'_, f32>,
    (width, rows, columns): (usize, usize, usize),
) -> Result<()> {
    match lowering {
        Lowering::PromptFp8 => {
            weights
                .kernels
                .projection
                .prompt_fp8(
                    scope,
                    &PromptPlan {
                        rows: width,
                        outputs: rows,
                        columns,
                        tile: [PREFILL_LANES, PREFILL_GEMM_TILE_N],
                    },
                    output.buffer,
                    flat_input,
                    weight.weight_ref()?,
                )
                .map_err(error)?;
        }
        Lowering::PromptGrouped => {
            weights
                .kernels
                .projection
                .rows(
                    scope,
                    &RowsPlan {
                        kernel: RowsKernel::GroupedInt,
                        rows: width,
                        outputs: rows,
                        columns,
                    },
                    output.buffer,
                    flat_input,
                    weight.weight_ref()?,
                )
                .map_err(error)?;
        }
        Lowering::PromptFp4 => {
            record_legacy_fp4(
                (&weights.kernels, scope),
                weight,
                flat_input,
                output.buffer,
                partials,
                (width, columns),
            )?;
        }
        other => return Err(error(format!("prompt projection lowered to {other:?}"))),
    }
    Ok(())
}

/// Two projections of one input, each with one output.
fn pairable(first: &TensorNode, second: &TensorNode) -> bool {
    first.inputs.len() == 2
        && second.inputs.len() == 2
        && first.inputs[0] == second.inputs[0]
        && first.outputs.len() == 1
        && second.outputs.len() == 1
}

/// The input and output slots of a pair whose extents match, all distinct.
fn pair_slots(
    first: &TensorNode,
    second: &TensorNode,
    arena: &super::ActivationArena,
    width: usize,
    (rows, columns): (usize, usize),
) -> Result<Option<(usize, usize, usize)>> {
    let expected = rows
        .checked_mul(width)
        .ok_or_else(|| error("paired projection extent overflow"))?;
    let input_slot = arena.slot(first.inputs[0]).map_err(error)?;
    let input_elements = arena.buffer(input_slot).map_err(error)?.len();
    if input_elements.checked_div(width) != Some(columns)
        || !input_elements.is_multiple_of(width)
        || arena.get(first.outputs[0]).map_err(error)?.len() != expected
        || arena.get(second.outputs[0]).map_err(error)?.len() != expected
    {
        return Ok(None);
    }
    let slot_b = arena.slot(first.outputs[0]).map_err(error)?;
    let slot_a = arena.slot(second.outputs[0]).map_err(error)?;
    if slot_b == slot_a || slot_b == input_slot || slot_a == input_slot {
        return Ok(None);
    }
    Ok(Some((input_slot, slot_b, slot_a)))
}

/// One dense prompt projection: the sparse router path, a vendor GEMM, or the measured tile.
fn record_prompt_dense(
    scope: &Recording<'_>,
    weights: &ProgramWeights,
    (input, w): (Buffer<'_, f32>, &Matrix<bf16>),
    output: RowMajor<'_, f32>,
    (width, rows, columns): (usize, usize, usize),
    (nvfp4, mut delegated): (&nvfp4_gemm::Workspace, Option<&mut Support>),
) -> Result<()> {
    // Projections the vendor policy takes run through cuBLAS over the BF16-narrowed input.
    if records_vendor_gemm(
        (&weights.kernels, scope),
        delegated.as_deref_mut(),
        input,
        w,
        output.buffer,
        (width, rows, columns),
    )? {
        return Ok(());
    }
    if let Some(support) = delegated {
        support.clear_narrow_cache();
    }
    if records_precise_sparse(
        (&weights.kernels, scope),
        weights,
        (output.buffer, input, buffer(w)?),
        columns,
    )? {
        return Ok(());
    }
    let choice = nvfp4.prompt_dense_choice(w, [width, rows, columns]);
    if choice != PromptChoice::PromptBase {
        return choice.record(
            (&weights.kernels, scope),
            w,
            input,
            output,
            columns,
            LinearTiling::new(DEFAULT_TILE_ROWS, DEFAULT_TILE_COLUMNS).map_err(error)?,
        );
    }
    weights
        .kernels
        .projection
        .dense(
            scope,
            &DenseRowsPlan {
                kernel: DenseKernel::Prompt {
                    tile: [PREFILL_LANES, PREFILL_GEMM_TILE_N],
                },
                rows: width,
                outputs: rows,
                columns,
            },
            output.buffer,
            input,
            buffer(w)?,
        )
        .map_err(error)
}

/// Record two graph-identified sibling projections in one launch, retaining each K accumulation chain.
/// Dense weight/layout checks keep sparse, vendor and narrow-layout projections on their own paths.
pub(super) fn record_pair(
    scope: &Recording<'_>,
    first: &TensorNode,
    second: &TensorNode,
    arena: &super::ActivationArena,
    (weights, profile): (&ProgramWeights, &DeviceProfile),
) -> Result<bool> {
    if !pairable(first, second) || !weights.expert_banks.is_empty() {
        return Ok(false);
    }
    if arena.activation_bf16(first.inputs[0]).is_ok() {
        return Ok(false);
    }
    let (Some(weight_b), Some(weight_a)) = (
        weights.projections.get(&first.inputs[1]),
        weights.projections.get(&second.inputs[1]),
    ) else {
        return Ok(false);
    };
    let (Some(weight_b), Some(weight_a)) = (weight_b.dense(), weight_a.dense()) else {
        return Ok(false);
    };
    let [rows, columns] = weight_b.shape();
    if rows == 0 || columns == 0 || weight_a.shape() != weight_b.shape() {
        return Ok(false);
    }
    let width = arena.lanes();
    if width == 0
        || vendor_dense(width, rows, columns)
        || narrow_dense_layout(&profile.architecture, (width, rows, columns))
    {
        return Ok(false);
    }
    let Some((input_slot, slot_b, slot_a)) =
        pair_slots(first, second, arena, width, (rows, columns))?
    else {
        return Ok(false);
    };
    // `pair_slots` checked both outputs hold `width` rows of `rows` and the input `columns`.
    let output_b = arena.buffer(slot_b).map_err(error)?;
    let output_a = arena.buffer(slot_a).map_err(error)?;
    let flat_input = arena.buffer(input_slot).map_err(error)?;
    weights
        .kernels
        .projection
        .dense_pair(
            scope,
            &PromptPlan {
                rows: width,
                outputs: rows,
                columns,
                tile: [PREFILL_LANES, PREFILL_GEMM_TILE_N],
            },
            (output_b, output_a),
            flat_input,
            (buffer(weight_b)?, buffer(weight_a)?),
        )
        .map_err(error)?;
    Ok(true)
}

/// Record the established split-K projection with its existing operands and reduction.
fn record_legacy_fp4(
    (contract, scope): (&Kernels, &Recording<'_>),
    weight: &ProjectionWeight,
    input: Buffer<'_, f32>,
    output: Buffer<'_, f32>,
    partials: &Partials,
    (width, columns): (usize, usize),
) -> Result<()> {
    if width != PREFILL_LANES {
        return Err(error("legacy FP4 split prefill requires width 32"));
    }
    let rows = output.len() / width;
    let partial = partials.buffer(rows).map_err(error)?;
    let windows = columns.div_ceil(PREFILL_GEMM_TILE_K);
    let k_tiles = i32::try_from(windows.div_ceil(PREFILL_SPLIT_K))
        .map_err(|_| error("prefill split window"))?;
    contract
        .projection
        .prompt_fp4_split(
            scope,
            &SplitGemmPlan {
                prompt: PromptPlan {
                    rows: width,
                    outputs: rows,
                    columns,
                    tile: [width, PREFILL_NVFP4_TILE_N],
                },
                k_tiles,
                splits: i32::try_from(PREFILL_SPLIT_K).map_err(|_| error("prefill split count"))?,
            },
            output,
            partial,
            input,
            weight.weight_ref()?,
        )
        .map_err(error)
}

/// Whether the vendor GEMM recorded this projection instead of the tile kernel.
fn records_vendor_gemm(
    target: (&Kernels, &Recording<'_>),
    delegated: Option<&mut Support>,
    input: Buffer<'_, f32>,
    weight: &Matrix<bf16>,
    output: Buffer<'_, f32>,
    (width, rows, columns): (usize, usize, usize),
) -> Result<bool> {
    let Some(delegated) = delegated else {
        return Ok(false);
    };
    delegated.record_dense(target, input, weight, output, (width, rows, columns))
}

// A projection of an `MoE` program the vendor GEMM declines takes the native dense kernel.
fn records_precise_sparse(
    (contract, scope): (&Kernels, &Recording<'_>),
    weights: &ProgramWeights,
    (out, input, weight): (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, Bf16>),
    columns: usize,
) -> Result<bool> {
    if weights.expert_banks.is_empty() {
        return Ok(false);
    }
    let rows = input.len() / columns;
    contract
        .projection
        .dense(
            scope,
            &DenseRowsPlan {
                kernel: DenseKernel::Native,
                rows,
                outputs: out.len() / rows,
                columns,
            },
            out,
            input,
            weight,
        )
        .map_err(error)?;
    Ok(true)
}

/// Record a graph-identified small dense projection on the qualified narrow prompt rung.
pub(super) fn record_narrow(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &super::ActivationArena,
    (weights, profile): (&ProgramWeights, &DeviceProfile),
) -> Result<bool> {
    let Some(weight) = weights
        .projections
        .get(&node.inputs[1])
        .and_then(ProjectionWeight::dense)
    else {
        return Ok(false);
    };
    let [rows, columns] = weight.shape();
    if rows == 0 || columns == 0 || !weights.expert_banks.is_empty() {
        return Ok(false);
    }
    if arena.activation_bf16(node.inputs[0]).is_ok() {
        return Ok(false);
    }
    let width = arena.lanes();
    if !narrow_dense_layout(&profile.architecture, (width, rows, columns))
        || vendor_dense(width, rows, columns)
    {
        return Ok(false);
    }
    let input_slot = arena.slot(node.inputs[0]).map_err(error)?;
    let output_slot = arena.slot(node.outputs[0]).map_err(error)?;
    if input_slot == output_slot {
        return Ok(false);
    }
    let Some(expected) = width.checked_mul(rows) else {
        return Err(error("control projection extent overflow"));
    };
    if arena.get(node.inputs[0]).map_err(error)?.len()
        != width
            .checked_mul(columns)
            .ok_or_else(|| error("control input extent overflow"))?
        || arena.get(node.outputs[0]).map_err(error)?.len() != expected
    {
        return Ok(false);
    }
    records_narrow_dense(
        (&weights.kernels, scope),
        profile,
        (
            arena.buffer(output_slot).map_err(error)?,
            arena.buffer(input_slot).map_err(error)?,
            buffer(weight)?,
        ),
        (width, rows, columns),
    )
}

fn records_narrow_dense(
    (contract, scope): (&Kernels, &Recording<'_>),
    profile: &DeviceProfile,
    (out, input, weight): (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, Bf16>),
    shape: (usize, usize, usize),
) -> Result<bool> {
    #[cfg(test)]
    if DENSE_REFERENCE.get() {
        return Ok(false);
    }
    if !narrow_dense_layout(&profile.architecture, shape) {
        return Ok(false);
    }
    contract
        .projection
        .dense(
            scope,
            &DenseRowsPlan {
                kernel: DenseKernel::PromptNarrow {
                    tile: NARROW_DENSE_TILE,
                },
                rows: shape.0,
                outputs: shape.1,
                columns: shape.2,
            },
            out,
            input,
            weight,
        )
        .map_err(error)?;
    #[cfg(test)]
    NARROW_DENSE_CAPTURES.set(NARROW_DENSE_CAPTURES.get() + 1);
    Ok(true)
}

#[cfg(test)]
thread_local! {
    static DENSE_REFERENCE: Cell<bool> = const { Cell::new(false) };
    static NARROW_DENSE_CAPTURES: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub fn narrow_dense_captures() -> usize {
    NARROW_DENSE_CAPTURES.get()
}

/// Captures the original dense kernel for a numerical comparison on this test thread.
#[cfg(test)]
pub fn with_dense_reference<T>(run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DENSE_REFERENCE.set(self.0);
        }
    }
    let restore = Restore(DENSE_REFERENCE.replace(true));
    let value = run();
    drop(restore);
    value
}

#[cfg(test)]
mod tests;
