//! Model-declared W4A4 projection with block-16 E4M3 activation scales.
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub use crate::kernel_source::tile::projection::nvfp4_gemm as kernels;
pub(super) mod mlp_plan;
mod quant_reuse;
mod workspace;
use super::projection_lowering::Quantized;
use crate::buffers::RowMajor;
use crate::mlp::ProjectionWeight as MlpProjectionWeight;
use infer_core::Result;
use infer_cuda_kernels::contract::Recording;
use infer_cuda_kernels::contract::{Buffer, Kernels};
pub use quant_reuse::QuantPairPlan;
#[cfg(test)]
pub use quant_reuse::with_quant_reuse_disabled;
pub(super) use quant_reuse::{QuantKind, QuantPairRole};
pub use workspace::{MlpExtents, MlpScales, Workspace, required_bytes, scale_tile_bytes};

/// Quantize the activations and record the matching low-precision GEMM. A sibling projection
/// cannot reuse the activations.
pub(super) fn record(
    target: (&Kernels, &Recording<'_>),
    workspace: &mut Workspace,
    weight: &MlpProjectionWeight,
    quantized: Quantized,
    input: Buffer<'_, f32>,
    output: RowMajor<'_, f32>,
    columns: usize,
) -> Result<()> {
    workspace.clear_quant_reuse();
    record_input(
        target,
        workspace,
        weight,
        quantized,
        (input, output, columns),
        false,
        None,
    )
}

/// [`record`] for a whole matrix, whose quantized activations a sibling projection may reuse.
pub(super) fn record_certified(
    target: (&Kernels, &Recording<'_>),
    workspace: &mut Workspace,
    weight: &MlpProjectionWeight,
    quantized: Quantized,
    input: Buffer<'_, f32>,
    output: RowMajor<'_, f32>,
    columns: usize,
) -> Result<()> {
    record_input(
        target,
        workspace,
        weight,
        quantized,
        (input, output, columns),
        true,
        None,
    )
}

/// [`record_certified`] that skips padded M-tiles past GPU-resident `active_rows[1]` when supported.
pub(super) fn record_certified_active(
    target: (&Kernels, &Recording<'_>),
    workspace: &mut Workspace,
    weight: &MlpProjectionWeight,
    quantized: Quantized,
    (input, output, columns): (Buffer<'_, f32>, RowMajor<'_, f32>, usize),
    active_rows: Option<Buffer<'_, i32>>,
) -> Result<()> {
    record_input(
        target,
        workspace,
        weight,
        quantized,
        (input, output, columns),
        true,
        active_rows,
    )
}

fn record_input(
    target: (&Kernels, &Recording<'_>),
    workspace: &mut Workspace,
    weight: &MlpProjectionWeight,
    quantized: Quantized,
    (input, output, columns): (Buffer<'_, f32>, RowMajor<'_, f32>, usize),
    certified: bool,
    active_rows: Option<Buffer<'_, i32>>,
) -> Result<()> {
    match quantized {
        Quantized::Fp4(scale) => workspace.record_input_active(
            target,
            weight,
            scale,
            input,
            output,
            columns,
            (certified, active_rows),
        ),
        Quantized::Fp8Token => workspace.record_fp8_input_active(
            target,
            weight,
            input,
            output,
            columns,
            (certified, active_rows),
        ),
    }
}

#[cfg(test)]
mod tests;
