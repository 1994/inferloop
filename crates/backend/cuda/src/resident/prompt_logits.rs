//! Prompt graphs project only the last active lane onto the vocabulary.
//!
//! A prompt chunk reads back one row of logits, so its arena keeps one row (see
//! [`super::ActivationArena::new_prompt`]) instead of `lanes x vocabulary`, which is most of a
//! wide prompt arena (2 GB at 2048 lanes for a 248K vocabulary).
use super::buffers::{RowMajor, buffer};
use super::nvfp4_gemm;
use super::projection_lowering::{Format, Lowering, Mode, lower};
use super::{ActivationArena, ProgramWeights, capture::error};
use crate::kernel_source::runtime::Allocation;
use infer_core::Result;
use infer_cuda_kernels::contract::{LastRowsKind, LastRowsPlan, Recording};
use infer_ir::TensorNode;

/// Columns one `last_row` block copies.
const ROW_TILE: usize = 256;

/// Whether a prompt graph of these weights can keep a one-row logits slot: the vocabulary
/// projection must take the quantized single-row GEMM, and its input row must tile evenly.
pub fn supported(graph: &infer_ir::DataflowGraph, weights: &ProgramWeights) -> bool {
    let Some(logits) = graph.logits else {
        return false;
    };
    graph
        .nodes
        .iter()
        .find(|node| node.outputs.first() == Some(&logits))
        .is_some_and(|node| {
            node.op == infer_ir::TensorOp::Linear
                && weights.activation_quantization(node.inputs[1]).is_some()
                && graph
                    .tensors
                    .iter()
                    .find(|tensor| tensor.id == node.inputs[0])
                    .and_then(|tensor| tensor.elements().ok())
                    .is_some_and(|hidden| hidden.is_multiple_of(ROW_TILE))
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
    if supported(graph, weights) {
        ActivationArena::required_prompt_bytes(graph, lanes)
    } else {
        ActivationArena::required_bytes(graph, lanes)
    }
}

/// Record the final-lane vocabulary projection of a prompt graph into the one-row logits slot.
pub(super) fn record(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    weights: &ProgramWeights,
    nvfp4: &mut nvfp4_gemm::Workspace,
    (row, metadata): (&Allocation<f32>, &Allocation<i32>),
) -> Result<()> {
    let quantization = weights
        .activation_quantization(node.inputs[1])
        .ok_or_else(|| error("prompt logits quantization"))?;
    let weight = weights
        .projections
        .get(&node.inputs[1])
        .ok_or_else(|| error("prompt logits projection"))?;
    let width = arena.lanes();
    let hidden = row.len();
    {
        let input = arena.get(node.inputs[0]).map_err(error)?;
        weights
            .kernels
            .projection
            .last_rows(
                scope,
                &LastRowsPlan {
                    kind: LastRowsKind::One,
                    lanes: width,
                    hidden,
                },
                row.operand(),
                buffer(&input)?,
                buffer(metadata)?,
            )
            .map_err(error)?;
    }
    let slot = arena.slot(node.outputs[0]).map_err(error)?;
    let output = arena.buffer(slot).map_err(error)?;
    let shape = [1, output.len(), hidden];
    let Lowering::Quantized(quantized) =
        lower(Format::of(weight), Some(quantization), Mode::Logits, shape)?
    else {
        return Err(error("prompt logits quantized projection"));
    };
    nvfp4_gemm::record_certified(
        (&weights.kernels, scope),
        nvfp4,
        weight,
        quantized,
        row.operand(),
        RowMajor::new(output, 1, output.len())?,
        hidden,
    )
}
