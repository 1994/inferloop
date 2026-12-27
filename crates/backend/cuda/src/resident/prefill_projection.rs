mod dense;
mod norm;
use super::ProgramWeights;
use super::projection_lowering::Lowering;
use super::projection_lowering::Mode;
use super::projection_lowering::lower;
use super::prompt_scratch::Partials;
use crate::buffers::{RowMajor, buffer};
use crate::constants::PREFILL_GEMM_TILE_K;
use crate::constants::PREFILL_GEMM_TILE_N;
use crate::constants::PREFILL_LANES;
use crate::constants::PREFILL_NVFP4_TILE_N;
use crate::constants::PREFILL_SPLIT_K;
use crate::constants::{DEFAULT_TILE_COLUMNS, DEFAULT_TILE_ROWS};
use crate::device::CudaDevice;
use crate::device::cublaslt::Support;
use crate::device::device_error as error;
use crate::kernel_source::runtime::bf16;
use crate::mlp::Matrix;
use crate::resident::nvfp4_gemm::mlp_plan::FusedMlp;
use crate::resident::nvfp4_gemm::mlp_plan::MlpPlan;
use crate::resident::nvfp4_gemm::mlp_plan::MultiLinear;
use crate::resident::nvfp4_gemm::mlp_plan::MultiLinearOperands;
use crate::resident::nvfp4_gemm::mlp_plan::Swiglu;
use crate::resident::weights::ActivationQuantization;
use crate::resident::weights::format::Format;
use crate::strategy::LinearTiling;
use crate::tuning::pool_dense::Choice as PromptChoice;
use crate::{device::DeviceProfile, mlp::ProjectionWeight};
pub(in crate::resident) use dense::DensePlan;
use infer_cuda_kernels::contract::{
    Bf16, Buffer, DenseKernel, DenseRowsPlan, Kernels, PromptPlan, Recording, RowsKernel, RowsPlan,
    SplitGemmPlan,
};
use infer_ir::{TensorNode, TensorSpec};
pub(super) use norm::record as record_fused_norm;
#[cfg(test)]
use std::cell::Cell;
use std::collections::BTreeMap;
#[cfg(test)]
use std::mem::DropGuard;

use super::ActivationDtype;
use super::arena::{SlotMemory, operand_elements};
use super::nvfp4_gemm;
use super::nvfp4_gemm::{MlpExtents, MlpScales};
use crate::strategy::projection::{narrow_dense_layout, vendor_dense};
use infer_core::{Result, TensorId};
const NARROW_DENSE_TILE: [usize; 2] = [PREFILL_LANES, 16];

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
        if arena.tensor_dtype(plan.input()) == Some(ActivationDtype::Bf16) {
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
            let Some(&(.., gate, up)) = self.swiglu.get(&index) else {
                return Ok(false);
            };
            let node = &nodes[index];
            return record_swiglu_bf16(scope, node, (gate, up), arena, weights, nvfp4, active_rows);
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
        (Some(weight), Some(ActivationQuantization::Fp4(scale))) => Ok((weight, scale)),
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
        Some(ActivationQuantization::Fp4(scale)) => Ok(scale),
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
    let Some(ActivationQuantization::Fp4(scale)) = weights.activation_quantization(node.inputs[1])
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
        Some(ActivationQuantization::Fp4(scale)) => Ok(scale),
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
    let Some(ActivationQuantization::Fp4(scale)) = weights.activation_quantization(node.inputs[1])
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
        Some(ActivationQuantization::Fp4(scale)) => {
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
        Some(ActivationQuantization::Fp8Token)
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

fn record_swiglu_bf16(
    scope: &Recording<'_>,
    node: &TensorNode,
    (gate, up): (TensorId, TensorId),
    arena: &super::ActivationArena,
    weights: &ProgramWeights,
    nvfp4: &mut nvfp4_gemm::Workspace,
    active_rows: Option<Buffer<'_, i32>>,
) -> Result<bool> {
    let Some(weight) = weights.projections.get(&node.inputs[1]) else {
        return Ok(false);
    };
    if !matches!(weight, ProjectionWeight::Fp8Block(..))
        || weights.activation_quantization(node.inputs[1]) != Some(ActivationQuantization::Fp8Token)
    {
        return Ok(false);
    }
    let width = arena.lanes();
    let gate = arena.activation_bf16(gate).map_err(error)?;
    let up = arena.activation_bf16(up).map_err(error)?;
    let out_slot = arena.slot(node.outputs[0]).map_err(error)?;
    let out_mem = arena.memory(out_slot).map_err(error)?;
    if out_mem.dtype() != ActivationDtype::Bf16 {
        return Ok(false);
    }
    let output = out_mem.buffer_bf16().map_err(error)?;
    let [raw] = arena.bridge_slices([output.len()])?;
    let columns = gate.len() / width;
    nvfp4.record_swiglu_fp8_bf16_input_active(
        (&weights.kernels, scope),
        weight,
        (gate, up),
        (output, raw),
        (width, columns),
        active_rows,
    )?;
    Ok(true)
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
        other => {
            return Err(error(format!("prompt projection lowered to {other:?}")));
        }
    }
    Ok(())
}

/// Two projections of one input, each with one output.
fn pairable(first: &TensorNode, second: &TensorNode) -> bool {
    matches!(
        (
            first.inputs.as_array(),
            second.inputs.as_array(),
            first.outputs.as_array(),
            second.outputs.as_array(),
        ),
        (Some(&[a, _]), Some(&[b, _]), Some(&[_]), Some(&[_])) if a == b
    )
}

/// The input and output slots of a pair whose extents match, all distinct.
fn pair_slots(
    tensors: &[TensorSpec],
    first: &TensorNode,
    second: &TensorNode,
    arena: &super::ActivationArena,
    width: usize,
    (rows, columns): (usize, usize),
) -> Result<Option<(usize, usize, usize)>> {
    let expected = rows
        .checked_mul(width)
        .ok_or_else(|| error("paired projection extent overflow"))?;
    let single = arena.single_row();
    let Some(input_elements) = operand_elements(tensors, false, single, first.inputs[0], width)
    else {
        return Ok(None);
    };
    if input_elements.checked_div(width) != Some(columns)
        || !input_elements.is_multiple_of(width)
        || operand_elements(tensors, false, single, first.outputs[0], width) != Some(expected)
        || operand_elements(tensors, false, single, second.outputs[0], width) != Some(expected)
    {
        return Ok(None);
    }
    let input_slot = arena.slot(first.inputs[0]).map_err(error)?;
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
    tensors: &[TensorSpec],
    first: &TensorNode,
    second: &TensorNode,
    arena: &super::ActivationArena,
    (weights, profile): (&ProgramWeights, &DeviceProfile),
) -> Result<bool> {
    if !pairable(first, second) || !weights.expert_banks.is_empty() {
        return Ok(false);
    }
    if arena.tensor_dtype(first.inputs[0]) == Some(ActivationDtype::Bf16) {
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
        pair_slots(tensors, first, second, arena, width, (rows, columns))?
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
    tensors: &[TensorSpec],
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
    if arena.tensor_dtype(node.inputs[0]) == Some(ActivationDtype::Bf16) {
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
    let expected = width
        .checked_mul(rows)
        .ok_or_else(|| error("control projection extent overflow"))?;
    let expected_input = width
        .checked_mul(columns)
        .ok_or_else(|| error("control input extent overflow"))?;
    let single = arena.single_row();
    if operand_elements(tensors, false, single, node.inputs[0], width) != Some(expected_input)
        || operand_elements(tensors, false, single, node.outputs[0], width) != Some(expected)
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
    NARROW_DENSE_CAPTURES.update(|n| n + 1);
    Ok(true)
}

#[cfg(test)]
thread_local! {
    static DENSE_REFERENCE: Cell<bool> = const { Cell::new(false) };
    static NARROW_DENSE_CAPTURES: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub(in crate::resident) fn dense_reference_enabled() -> bool {
    DENSE_REFERENCE.get()
}

#[cfg(test)]
pub fn narrow_dense_captures() -> usize {
    NARROW_DENSE_CAPTURES.get()
}

/// Captures the original dense kernel for a numerical comparison on this test thread.
#[cfg(test)]
pub fn with_dense_reference<T>(run: impl FnOnce() -> T) -> T {
    let _restore = DropGuard::new(DENSE_REFERENCE.replace(true), |prev| {
        DENSE_REFERENCE.set(prev);
    });
    run()
}

#[cfg(test)]
mod tests;
