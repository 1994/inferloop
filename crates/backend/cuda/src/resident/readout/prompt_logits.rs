//! Prompt graphs project only the last active lane onto the vocabulary.
//!
//! A prompt chunk reads back one row of logits, so its arena keeps one row (see
//! [`crate::resident::ActivationArena::new_prompt`]) instead of `lanes x vocabulary`, which is most of a
//! wide prompt arena (2 GB at 2048 lanes for a 248K vocabulary).
use crate::buffers::{RowMajor, buffer};
use crate::constants::{DEFAULT_TILE_COLUMNS, DEFAULT_TILE_ROWS};
use crate::device::device_error as error;
use crate::kernel_source::runtime::Allocation;
use crate::resident::nvfp4_gemm;
use crate::resident::projection_lowering::Lowering;
use crate::resident::projection_lowering::Mode;
use crate::resident::projection_lowering::lower;
use crate::resident::weights::format::Format;
use crate::resident::{ActivationArena, ProgramWeights};
use crate::strategy::LinearTiling;
use infer_core::Result;
use infer_cuda_kernels::contract::{LastRowsKind, LastRowsPlan, Recording};
use infer_ir::TensorNode;

/// Columns one `last_row` block copies.
const ROW_TILE: usize = 256;

/// Whether a prompt graph of these weights can keep a one-row logits slot: the vocabulary
/// projection must lower in [`Mode::Logits`], and its input row must tile evenly.
pub fn supported(graph: &infer_ir::DataflowGraph, weights: &ProgramWeights) -> bool {
    let Some(logits) = graph.logits else {
        return false;
    };
    graph
        .nodes
        .iter()
        .find(|node| node.outputs.first() == Some(&logits))
        .is_some_and(|node| {
            let Some(weight) = node
                .inputs
                .get(1)
                .and_then(|id| weights.projections.get(id))
            else {
                return false;
            };
            let Some(hidden) = graph
                .tensors
                .iter()
                .find(|tensor| tensor.id == node.inputs[0])
                .and_then(|tensor| tensor.elements().ok())
            else {
                return false;
            };
            let outputs = weight.shape()[0];
            node.op == infer_ir::TensorOp::Linear
                && hidden.is_multiple_of(ROW_TILE)
                && lower(
                    Format::of(weight),
                    weights.activation_quantization(node.inputs[1]),
                    Mode::Logits,
                    [1, outputs, hidden],
                )
                .is_ok_and(|lowering| matches!(lowering, Lowering::Quantized(_) | Lowering::Matvec))
        })
}

/// Prompt arena bytes at `lanes` rows: one logits row when [`supported`], every row otherwise.
/// # Errors
/// Rejects invalid graphs or overflowing sizes.
pub fn required_bytes(
    graph: &infer_ir::DataflowGraph,
    weights: &ProgramWeights,
    lanes: usize,
) -> Result<usize> {
    let dtype = weights.activation_dtype;
    let slots = if supported(graph, weights) {
        ActivationArena::required_prompt_bytes_for(graph, lanes, dtype)?
    } else {
        ActivationArena::required_bytes_for(graph, lanes, dtype)?
    };
    let bridge = ActivationArena::required_bridge_bytes(graph, weights, dtype, lanes)?;
    slots
        .checked_add(bridge)
        .ok_or_else(|| infer_core::Error::invalid("prompt arena size overflow"))
}

/// Record the final-lane vocabulary projection of a prompt graph into the one-row logits slot.
pub(in crate::resident) fn record(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    weights: &ProgramWeights,
    nvfp4: &mut nvfp4_gemm::Workspace,
    (row, metadata): (&Allocation<f32>, &Allocation<i32>),
) -> Result<()> {
    let weight = weights
        .projections
        .get(&node.inputs[1])
        .ok_or_else(|| error("prompt logits projection"))?;
    let activation = weights.activation_quantization(node.inputs[1]);
    let width = arena.lanes();
    let hidden = row.len();
    {
        let plan = LastRowsPlan {
            kind: LastRowsKind::One,
            lanes: width,
            hidden,
        };
        if let Ok(input) = arena.activation_bf16(node.inputs[0]) {
            weights
                .kernels
                .projection
                .last_rows_bf16(scope, &plan, row.operand(), input, buffer(metadata)?)
                .map_err(error)?;
        } else {
            let input = arena.get(node.inputs[0]).map_err(error)?;
            weights
                .kernels
                .projection
                .last_rows(
                    scope,
                    &plan,
                    row.operand(),
                    buffer(&input)?,
                    buffer(metadata)?,
                )
                .map_err(error)?;
        }
    }
    let slot = arena.slot(node.outputs[0]).map_err(error)?;
    let output = arena.buffer(slot).map_err(error)?;
    let shape = [1, output.len(), hidden];
    match lower(Format::of(weight), activation, Mode::Logits, shape)? {
        Lowering::Quantized(quantized) => nvfp4_gemm::record_certified(
            (&weights.kernels, scope),
            nvfp4,
            weight,
            quantized,
            row.operand(),
            RowMajor::new(output, 1, output.len())?,
            hidden,
        ),
        Lowering::Matvec => {
            let tile = weights.tiling.get(&node.inputs[1]).copied().unwrap_or(
                LinearTiling::new(DEFAULT_TILE_ROWS, DEFAULT_TILE_COLUMNS).map_err(error)?,
            );
            weight.record(&weights.kernels, scope, output, row.operand(), hidden, tile)
        }
        _ => Err(error("unsupported prompt logits lowering")),
    }
}
