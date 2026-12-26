use super::ActivationDtype;
use super::ProgramWeights;
use super::arena::SlotMemory;
use super::extent::{bytes_of, elements};
use super::nvfp4_gemm;
use super::pool_gemv;
use super::projection_lowering::Lowering;
use super::projection_lowering::Mode;
use super::projection_lowering::lower;
#[cfg(test)]
use super::small_gemm;
use crate::buffers::RowMajor;
use crate::buffers::buffer;
#[cfg(test)]
use crate::constants::CB_DECODE_SLOTS;
use crate::constants::DEFAULT_TILE_COLUMNS;
use crate::constants::DEFAULT_TILE_ROWS;
use crate::constants::F32_BYTES;
use crate::constants::FP8_MMA_MIN_ROWS;
use crate::constants::FUSED_VERIFY_LANES;
#[cfg(test)]
use crate::constants::GEMV_WIDE_OUTPUT_RATIO;
use crate::constants::PREFILL_LANES;
use crate::device::cublaslt::Support;
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::resident::ActivationArena;
use crate::resident::states::States;
use crate::resident::weights::ActivationQuantization;
use crate::resident::weights::format::Format;
use crate::strategy::LinearTiling;
use crate::{
    device::{CudaDevice, device_error as error},
    mlp::{Matrix, ProjectionWeight},
};
use infer_core::{Error, OpId, Result};
#[cfg(test)]
use infer_cuda_kernels::contract::LinearRowsPlan;
use infer_cuda_kernels::contract::{
    Bf16, Buffer, DenseBf16Out, DenseBf16Segment, DenseKernel, DenseRowsPlan, Kernels,
    MAX_DENSE_MMA_ROWS, MAX_DENSE_SEGMENT_ROWS, Recording, RowsKernel, RowsPlan,
};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};
use std::collections::BTreeMap;
use std::result::Result as StdResult;

const DENSE_GEMV_VECTOR_COLUMNS: usize = 8;

pub(super) struct Workspace {
    nodes: BTreeMap<OpId, (usize, usize)>,
    buffers: BTreeMap<(usize, usize), (Allocation<f32>, Allocation<f32>)>,
}

/// Elements of one packed input and output pair per projection geometry, by the nodes sharing it.
struct Extents {
    nodes: BTreeMap<OpId, (usize, usize)>,
    pairs: BTreeMap<(usize, usize), [usize; 2]>,
}

fn extents(graph: &DataflowGraph, width: usize) -> Result<Extents> {
    let mut extents = Extents {
        nodes: BTreeMap::new(),
        pairs: BTreeMap::new(),
    };
    if width < 2 {
        return Ok(extents);
    }
    let sizes: BTreeMap<_, _> = graph
        .tensors
        .iter()
        .map(|t| Ok((t.id, t.elements()?)))
        .collect::<Result<_>>()?;
    let size = |id| {
        sizes
            .get(id)
            .copied()
            .ok_or_else(|| Error::invariant("batched projection tensor"))
    };
    for node in graph
        .nodes
        .iter()
        .filter(|node| node.op == TensorOp::Linear)
    {
        let (rows, columns) = (size(&node.outputs[0])?, size(&node.inputs[0])?);
        extents.nodes.insert(node.id, (rows, columns));
        extents.pairs.insert(
            (rows, columns),
            [elements(&[width, columns])?, elements(&[width, rows])?],
        );
    }
    Ok(extents)
}

/// Device bytes of [`allocate`].
/// # Errors
/// Rejects invalid graphs and sizes past the byte range.
pub fn required_bytes(graph: &DataflowGraph, width: usize) -> Result<u64> {
    bytes_of::<f32>(extents(graph, width)?.pairs.into_values().flatten())
}

pub(super) fn allocate(
    device: &CudaDevice,
    graph: &DataflowGraph,
    width: usize,
) -> Result<Workspace> {
    if required_bytes(graph, width)? > device.profile()?.arena_budget_bytes() {
        return Err(Error::invalid("batched projection workspace budget"));
    }
    let Extents { nodes, pairs } = extents(graph, width)?;
    let runtime = device.runtime();
    let buffers = pairs
        .into_iter()
        .map(|(key, [input, output])| Ok((key, (runtime.zeros(input)?, runtime.zeros(output)?))))
        .collect::<Result<_>>()?;
    Ok(Workspace { nodes, buffers })
}

pub(super) fn record(
    scope: &Recording<'_>,
    node: &TensorNode,
    lanes: &[Lane],
    weights: &ProgramWeights,
    buffers: &Workspace,
    nvfp4: &mut nvfp4_gemm::Workspace,
) -> Result<()> {
    let key = buffers
        .nodes
        .get(&node.id)
        .ok_or_else(|| error("batch workspace key"))?;
    let (input, output) = buffers
        .buffers
        .get(key)
        .ok_or_else(|| error("batch projection workspace"))?;
    let width = lanes.len();
    let columns = input.len() / width;
    let kernels = &weights.kernels.projection;
    let recording = scope;
    if width == FUSED_VERIFY_LANES {
        kernels
            .pack_three(
                recording,
                columns,
                input.operand(),
                [
                    lane_input(weights, node, &lanes[0])?,
                    lane_input(weights, node, &lanes[1])?,
                    lane_input(weights, node, &lanes[2])?,
                ],
            )
            .map_err(error)?;
    } else {
        for (row, lane) in lanes.iter().enumerate() {
            kernels
                .pack_row(
                    recording,
                    (width, columns),
                    input.operand(),
                    lane_input(weights, node, lane)?,
                    row,
                )
                .map_err(error)?;
        }
    }
    let weight = weights
        .projections
        .get(&node.inputs[1])
        .ok_or_else(|| error("batch projection weight"))?;
    record_rows(
        (&weights.kernels, scope),
        nvfp4,
        weight,
        weights.activation_quantization(node.inputs[1]),
        RowMajor::new(input.operand(), width, columns)?,
        RowMajor::new(output.operand(), width, output.len() / width)?,
        width,
    )?;
    let outputs = lanes
        .iter()
        .map(|lane| {
            let slot = lane.arena.slot(node.outputs[0]).map_err(error)?;
            lane.arena.buffer(slot).map_err(error)
        })
        .collect::<StdResult<Vec<_>, _>>()?;
    let packed_columns = output.len() / width;
    if let &[first, second, third] = outputs.as_slice() {
        kernels
            .unpack_three(
                recording,
                packed_columns,
                [first, second, third],
                output.operand(),
            )
            .map_err(error)?;
    } else {
        for (row, &target) in outputs.iter().enumerate() {
            kernels
                .unpack_row(
                    recording,
                    (width, packed_columns),
                    target,
                    output.operand(),
                    row,
                )
                .map_err(error)?;
        }
    }
    Ok(())
}

fn record_slot_dense_bf16(
    scope: &Recording<'_>,
    weights: &ProgramWeights,
    (nvfp4, vendor): (&nvfp4_gemm::Workspace, Option<&Support>),
    input: Buffer<'_, Bf16>,
    dense: &Matrix<bf16>,
    output_memory: &SlotMemory,
    (lanes, outputs, columns): (usize, usize, usize),
) -> Result<()> {
    #[cfg(test)]
    let use_precise = small_gemm::precise_dense_enabled();
    #[cfg(not(test))]
    let use_precise = false;
    // Past the multi-row kernels' rows a vendor GEMM stages tiles through shared memory, where
    // the row kernels reload every activation row per weight tile.
    if !use_precise
        && lanes > MAX_DENSE_SEGMENT_ROWS
        && let Some(vendor) = vendor
    {
        let extents = (lanes, outputs, columns);
        let recorded = if output_memory.dtype() == ActivationDtype::Bf16 {
            let out = output_memory.buffer_bf16().map_err(error)?;
            vendor.record_dense_bf16(scope, input, dense, out, extents)?
        } else {
            let out = buffer(output_memory)?;
            vendor.record_dense_bf16_f32(scope, input, dense, out, extents)?
        };
        if recorded {
            return Ok(());
        }
    }
    if !use_precise
        && (2..=MAX_DENSE_MMA_ROWS).contains(&lanes)
        && columns.is_multiple_of(DENSE_GEMV_VECTOR_COLUMNS)
    {
        let out = if output_memory.dtype() == ActivationDtype::Bf16 {
            DenseBf16Out::Bf16(output_memory.buffer_bf16().map_err(error)?)
        } else {
            DenseBf16Out::F32(buffer(output_memory)?)
        };
        let segment = [DenseBf16Segment {
            weight: buffer(dense)?,
            out,
        }];
        let scratch = nvfp4.dense_split_scratch()?;
        if weights
            .kernels
            .projection
            .dense_segments_rows_bf16(scope, lanes, input, &segment, scratch)
            .map_err(error)?
        {
            return Ok(());
        }
    }
    let plan = DenseRowsPlan {
        kernel: DenseKernel::Native,
        rows: lanes,
        outputs,
        columns,
    };
    if output_memory.dtype() == ActivationDtype::Bf16 {
        return weights
            .kernels
            .projection
            .dense_bf16(
                scope,
                &plan,
                output_memory.buffer_bf16().map_err(error)?,
                input,
                buffer(dense)?,
            )
            .map_err(error);
    }
    weights
        .kernels
        .projection
        .dense_bf16_f32(scope, &plan, buffer(output_memory)?, input, buffer(dense)?)
        .map_err(error)
}

fn record_slot_projection_bf16(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    weights: &ProgramWeights,
    (nvfp4, vendor): (&mut nvfp4_gemm::Workspace, Option<&Support>),
    input: Buffer<'_, Bf16>,
    arithmetic_rows: Option<usize>,
) -> Result<()> {
    let lanes = arena.lanes();
    if lanes == 0 || !input.len().is_multiple_of(lanes) {
        return Err(error("BF16 slot projection geometry"));
    }
    let weight = weights
        .projections
        .get(&node.inputs[1])
        .ok_or_else(|| error("BF16 slot projection weight"))?;
    let slot = arena.slot(node.outputs[0]).map_err(error)?;
    let output_memory = arena.memory(slot).map_err(error)?;
    if !output_memory.len().is_multiple_of(lanes) {
        return Err(error("BF16 slot output geometry"));
    }
    let outputs = output_memory.len() / lanes;
    let columns = input.len() / lanes;
    if let Some(dense) = weight.dense() {
        nvfp4.clear_quant_reuse();
        return record_slot_dense_bf16(
            scope,
            weights,
            (nvfp4, vendor),
            input,
            dense,
            &output_memory,
            (lanes, outputs, columns),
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
            lanes,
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
    let input_row = RowMajor::new(widened, lanes, columns)?;
    let output_row = RowMajor::new(flat, lanes, outputs)?;
    weights
        .kernels
        .state
        .widen_bf16(scope, widened, input)
        .map_err(error)?;
    record_slots_f32_lowering(
        scope,
        node,
        weights,
        nvfp4,
        weight,
        input_row,
        output_row,
        arithmetic_rows,
    )?;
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
    reason = "Shared slot lowering forwards scope, node, weights, workspace, matrices and row pricing"
)]
fn record_slots_f32_lowering(
    scope: &Recording<'_>,
    node: &TensorNode,
    weights: &ProgramWeights,
    nvfp4: &mut nvfp4_gemm::Workspace,
    weight: &ProjectionWeight,
    input: RowMajor<'_, f32>,
    output: RowMajor<'_, f32>,
    arithmetic_rows: Option<usize>,
) -> Result<()> {
    let lanes = input.rows;
    let columns = input.columns;
    let shape = [lanes, output.columns, columns];
    let tile = weights
        .tiling
        .get(&node.inputs[1])
        .copied()
        .unwrap_or(LinearTiling::new(DEFAULT_TILE_ROWS, DEFAULT_TILE_COLUMNS).map_err(error)?);
    let activation = weights.activation_quantization(node.inputs[1]);
    let priced_rows = arithmetic_rows.unwrap_or(lanes);
    let mode = Mode::Slots {
        arithmetic_rows: priced_rows,
        priced: arithmetic_rows.is_some(),
        pool: nvfp4.pool_dense_choice(weight, shape, tile),
    };
    match lower(Format::of(weight), activation, mode, shape)? {
        Lowering::PoolDense(choice) => {
            pool_gemv::record(
                (&weights.kernels, scope),
                weight,
                input.buffer,
                output,
                columns,
                tile,
                choice,
            )?;
            nvfp4.clear_quant_reuse();
        }
        Lowering::Matvec => {
            weight.record(
                &weights.kernels,
                scope,
                output.buffer,
                input.buffer,
                columns,
                tile,
            )?;
            nvfp4.clear_quant_reuse();
        }
        Lowering::Quantized(quantized) => nvfp4_gemm::record_certified(
            (&weights.kernels, scope),
            nvfp4,
            weight,
            quantized,
            input.buffer,
            output,
            columns,
        )?,
        _ => record_rows(
            (&weights.kernels, scope),
            nvfp4,
            weight,
            activation,
            input,
            output,
            priced_rows,
        )?,
    }
    Ok(())
}

/// Slot-decode twin of the verify [`record`]: the batched arena slot already holds every
/// lane, so the fused GEMV reads the `[lanes, K]` slot in place and stores straight into
/// the reshaped `[lanes, N]` output slot — the pack and unpack copies disappear.
pub(super) fn record_slots(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    weights: &ProgramWeights,
    (nvfp4, vendor): (&mut nvfp4_gemm::Workspace, Option<&mut Support>),
    arithmetic_rows: Option<usize>,
) -> Result<()> {
    if weights.constants.contains_key(&node.inputs[0]) {
        return Err(error("slot decode constant linear input"));
    }
    if let Ok(input) = arena.activation_bf16(node.inputs[0]) {
        return record_slot_projection_bf16(
            scope,
            node,
            arena,
            weights,
            (nvfp4, vendor.as_deref()),
            input,
            arithmetic_rows,
        );
    }
    let lanes = arena.lanes();
    let output = arena.activation(node.outputs[0]).map_err(error)?;
    let flat = output.len();
    let output = RowMajor::new(output, lanes, flat / lanes)?;
    let input = arena.activation(node.inputs[0]).map_err(error)?;
    let columns = input.len() / lanes;
    let input = RowMajor::new(input, lanes, columns)?;
    let weight = weights
        .projections
        .get(&node.inputs[1])
        .ok_or_else(|| error("slot projection weight"))?;
    #[cfg(test)]
    if record_pool_small_f32(
        scope,
        node,
        weights,
        weight,
        input.buffer,
        output.buffer,
        columns,
    )? {
        return Ok(());
    }
    // A caller passes the vendor only for a projection `pool_vendor_extents` admits.
    if let (Some(vendor), Some(dense)) = (vendor, weight.dense()) {
        // Pooled graphs keep no narrowed-input reuse across nodes, so every projection narrows
        // its own input.
        vendor.clear_narrow_cache();
        let extents = (lanes, output.columns, columns);
        if vendor.record_dense(
            (&weights.kernels, scope),
            input.buffer,
            dense,
            output.buffer,
            extents,
        )? {
            vendor.clear_narrow_cache();
            nvfp4.clear_quant_reuse();
            return Ok(());
        }
    }
    record_slots_f32_lowering(
        scope,
        node,
        weights,
        nvfp4,
        weight,
        input,
        output,
        arithmetic_rows,
    )
}

/// Largest output the cuBLASLt warmup of a channel-FP8 projection briefly allocates at `lanes`
/// rows. Heads of prompt-width graphs are never warmed.
pub(super) fn fp8_warmup_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    lanes: usize,
) -> u64 {
    if lanes < FP8_MMA_MIN_ROWS {
        return 0;
    }
    graph
        .nodes
        .iter()
        .filter(|node| node.op == TensorOp::Linear)
        .filter(|node| lanes < PREFILL_LANES || node.outputs.first() != graph.logits.as_ref())
        .filter_map(|node| weights.projections.get(node.inputs.get(1)?)?.fp8())
        .map(|(codes, _)| {
            lanes
                .saturating_mul(codes.shape()[0])
                .saturating_mul(F32_BYTES) as u64
        })
        .max()
        .unwrap_or(0)
}

/// Project an already gathered `[rows, columns]` matrix into `output`; `arithmetic_rows` is
/// the row count the kernel choice prices.
pub(super) fn record_rows(
    (kernels, scope): (&Kernels, &Recording<'_>),
    nvfp4: &mut nvfp4_gemm::Workspace,
    weight: &ProjectionWeight,
    input_scale: Option<ActivationQuantization>,
    input: RowMajor<'_, f32>,
    output: RowMajor<'_, f32>,
    arithmetic_rows: usize,
) -> Result<()> {
    let (rows, columns) = (input.rows, input.columns);
    let outputs = output.columns;
    let lowering = lower(
        Format::of(weight),
        input_scale,
        Mode::Rows { arithmetic_rows },
        [rows, outputs, columns],
    )?;
    let kernel = match lowering {
        Lowering::Quantized(quantized) => {
            return nvfp4_gemm::record(
                (kernels, scope),
                nvfp4,
                weight,
                quantized,
                input.buffer,
                output,
                columns,
            );
        }
        Lowering::Rows(kernel) => kernel,
        Lowering::PromptGrouped => RowsKernel::GroupedInt,
        #[cfg(test)]
        Lowering::Compensated => {
            nvfp4.clear_quant_reuse();
            let Some(w) = weight.dense() else {
                return Err(error("precise dense weight"));
            };
            return kernels
                .projection
                .dense(
                    scope,
                    &DenseRowsPlan {
                        kernel: DenseKernel::Compensated,
                        rows,
                        outputs,
                        columns,
                    },
                    output.buffer,
                    input.buffer,
                    buffer(w)?,
                )
                .map_err(error);
        }
        other => return Err(error(format!("gathered rows lowered to {other:?}"))),
    };
    nvfp4.clear_quant_reuse();
    kernels
        .projection
        .rows(
            scope,
            &RowsPlan {
                kernel,
                rows,
                outputs,
                columns,
            },
            output.buffer,
            input.buffer,
            weight.weight_ref()?,
        )
        .map_err(error)
}

fn lane_input<'a>(
    weights: &'a ProgramWeights,
    node: &TensorNode,
    lane: &'a Lane,
) -> Result<Buffer<'a, f32>> {
    weights.constants.get(&node.inputs[0]).map_or_else(
        || lane.arena.activation(node.inputs[0]).map_err(error),
        |value| Ok(value.buffer()),
    )
}

/// The four-row kernel consumes the existing slot matrix without additional copies.
/// Reuse the private GEMV tile to keep its F32 accumulation and reduction order.
#[cfg(test)]
fn record_pool_small_f32(
    scope: &Recording<'_>,
    node: &TensorNode,
    weights: &ProgramWeights,
    weight: &ProjectionWeight,
    input: Buffer<'_, f32>,
    output: Buffer<'_, f32>,
    columns: usize,
) -> Result<bool> {
    let rows = input.len() / columns.max(1);
    if rows != CB_DECODE_SLOTS
        || !small_gemm::pool_f32_enabled()
        || weights.activation_quantization(node.inputs[1]).is_some()
        || columns == 0
        || output.len() / rows > columns.saturating_mul(GEMV_WIDE_OUTPUT_RATIO)
    {
        return Ok(false);
    }
    let Some(weight) = weight.dense() else {
        return Ok(false);
    };
    let tile = weights
        .tiling
        .get(&node.inputs[1])
        .copied()
        .unwrap_or(LinearTiling::new(DEFAULT_TILE_ROWS, DEFAULT_TILE_COLUMNS).map_err(error)?);
    weights
        .kernels
        .projection
        .linear_rows(
            scope,
            &LinearRowsPlan {
                rows,
                row_tile: CB_DECODE_SLOTS,
                output_tile: tile.rows(),
                depth: tile.columns(),
                columns,
            },
            output,
            input,
            buffer(weight)?,
        )
        .map_err(error)?;
    #[cfg(test)]
    small_gemm::note_pool_record();
    Ok(true)
}

/// One lane of a batch: its activations and what a rollback restores.
pub(super) struct Lane {
    pub arena: ActivationArena,
    pub(super) metadata: Allocation<i32>,
    pub(super) checkpoints: States,
}
