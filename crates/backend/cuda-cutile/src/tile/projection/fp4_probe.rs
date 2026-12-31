//! Fill a vendor FP4 probe's activation and its packed codes with real values before measuring.
use super::nvfp4_gemm;
use crate::tile::runtime::{Device, Graph};
use crate::tile::{backend_error, borrowed};
use cuda_core::{f4e2m1fnx2, f8e4m3fn};
use cutile::prelude::*;
use entries::probe_input;
use infer_core::{Error, Result};
pub use infer_cuda_kernels::contract::ProbeGeometry;
use infer_cuda_kernels::contract::buffer::Buffer;

/// Packed FP4 values per stored element.
const FP4_PER_ELEMENT: usize = 2;

/// Fill `input`, `[rows, columns]` floats, then quantize it into the `q` codes and `qs` scales,
/// and wait for both. Every buffer must stay alive until this returns.
/// # Errors
/// Rejects buffers that do not divide into the geometry's rows, and a rejected capture or launch.
pub fn initialize(
    device: &Device,
    input: Buffer<'_, f32>,
    (q, qs): (Buffer<'_, f4e2m1fnx2>, Buffer<'_, f8e4m3fn>),
    scale: f32,
    geometry: ProbeGeometry,
) -> Result<()> {
    let ProbeGeometry {
        rows,
        columns,
        code_tile,
        scale_tile,
    } = geometry;
    let half = columns / FP4_PER_ELEMENT;
    let matrix = |len: usize, width: usize| {
        if width == 0 || !len.is_multiple_of(width) {
            return Err(Error::invalid("FP4 probe operand rows"));
        }
        Ok([len / width, width])
    };
    let ordinal = device.ordinal();
    let mut input = borrowed(input, ordinal, &matrix(input.len(), columns)?)?;
    let [code_rows, _] = matrix(q.len(), half)?;
    let mut q = borrowed(q, ordinal, &[code_rows, half])?;
    if code_rows == 0 || !qs.len().is_multiple_of(code_rows) {
        return Err(Error::invalid("FP4 probe scale rows"));
    }
    let mut qs = borrowed(qs, ordinal, &[code_rows, qs.len() / code_rows])?;
    let stream = device.stream();
    let graph = Graph::cutile(stream, |scope| {
        scope.record(
            probe_input((&mut input).partition([rows, code_tile * FP4_PER_ELEMENT]))
                .generics(vec![columns.to_string()]),
        )?;
        scope.record(
            nvfp4_gemm::quantize_rows(
                (&mut q).partition([rows, code_tile]),
                (&mut qs).partition([rows, scale_tile]),
                &input,
                scale,
            )
            .generics(vec![columns.to_string()]),
        )?;
        Ok(())
    })
    .map_err(backend_error)?;
    graph.launch().sync_on(stream).map_err(backend_error)?;
    Ok(())
}

#[cutile::module]
mod entries {
    use cutile::core::{
        BroadcastScalar, Reshape, Shape_1, Shape_2, StoreTileAtCurrentBlock, Tensor_2, Tile_1,
        Tile_2, convert_tile, get_tile_block_id, iota,
    };
    /// Deterministic signed probe.
    #[cutile::entry()]
    pub fn probe_input<const K: i32>(out: &mut Tensor<f32, { [16, 512] }>) {
        let pid = get_tile_block_id();
        let column: Tile<i32, { [512] }> = iota(shape![512]);
        let row: Tile<i32, { [16] }> = iota(shape![16]);
        let r = (row + (pid.0 * 16i32).broadcast(shape![16]))
            .reshape(shape![16, 1])
            .broadcast(shape![16, 512]);
        let c = (column + (pid.1 * 512i32).broadcast(shape![512]))
            .reshape(shape![1, 512])
            .broadcast(shape![16, 512]);
        let index = (r * K.broadcast(shape![16, 512]) + c) * 17i32.broadcast(shape![16, 512])
            % 131i32.broadcast(shape![16, 512]);
        let values: Tile<f32, { [16, 512] }> = convert_tile(index);
        out.store(
            (values - 65.0f32.broadcast(shape![16, 512])) / 37.0f32.broadcast(shape![16, 512]),
        );
    }
}
