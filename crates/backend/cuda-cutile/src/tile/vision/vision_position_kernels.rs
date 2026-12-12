//! Device-side interpolation of the learned vision position table.
#![expect(
    unsafe_code,
    reason = "The position gather validates every table index and owns all device buffers through graph completion"
)]
use crate::tile::projection::retyped_bf16;
use crate::tile::{backend_error, borrowed, capture_scope};
use cutile::prelude::*;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::buffer::Buffer;
use infer_cuda_kernels::contract::recording::Recording;
use infer_cuda_kernels::contract::vision::PositionTaps;

/// Interpolation taps per output row.
const TAPS: usize = 4;
/// Rows in one gather tile.
const TOKEN_TILE: usize = 32;
/// Channels in one gather tile.
const COLUMN_TILE: usize = 64;

/// Record `out = embedded + positions` for `[rows, hidden]` activations.
///
/// # Errors
/// The operands do not tile as the kernel addresses them, or the launch is rejected.
pub(super) fn add_positions(
    recording: &Recording<'_>,
    ordinal: usize,
    out: Buffer<'_, f32>,
    embedded: Buffer<'_, f32>,
    taps: PositionTaps<'_>,
) -> Result<()> {
    let scope = capture_scope(recording)?;
    let hidden = taps.hidden();
    let rows = out.len().checked_div(hidden).unwrap_or(0);
    if rows == 0
        || !hidden.is_multiple_of(COLUMN_TILE)
        || !rows.is_multiple_of(TOKEN_TILE)
        || out.len() != rows * hidden
        || embedded.len() != out.len()
        || taps.indices().len() != TAPS * rows
        || taps.weights().len() != TAPS * rows
        || taps.table().is_empty()
        || !taps.table().len().is_multiple_of(hidden)
        || i32::try_from(taps.table().len()).is_err()
    {
        return Err(Error::invalid("vision position gather shape"));
    }
    recording.retain(out);
    recording.retain(embedded);
    recording.retain(taps.table());
    recording.retain(taps.indices());
    recording.retain(taps.weights());
    let mut out = borrowed(out, ordinal, &[rows, hidden])?;
    let embedded = borrowed(embedded, ordinal, &[rows, hidden])?;
    let table = borrowed(
        retyped_bf16(taps.table()),
        ordinal,
        &[taps.table().len() / hidden, hidden],
    )?;
    let indices = borrowed(taps.indices(), ordinal, &[TAPS, rows])?;
    let weights = borrowed(taps.weights(), ordinal, &[TAPS, rows])?;
    // SAFETY: `PositionTaps::new` bounds every index by the table's rows, and the full table span
    // fits i32. The shapes checked above tile by 32x64, and the caller owns every buffer until
    // the recorded work completes.
    let launch = unsafe {
        kernels::add_positions(
            (&mut out).partition([TOKEN_TILE, COLUMN_TILE]),
            &embedded,
            &table,
            &indices,
            &weights,
        )
    };
    scope
        .record(launch.generics(vec![hidden.to_string()]))
        .map_err(backend_error)?;
    Ok(())
}

#[cutile::module]
pub mod kernels {
    use cutile::core::{
        BroadcastScalar, Latency, PointerTile_0, PointerTile_2, Reshape, ReshapePtr, Shape_1,
        Shape_2, StoreTileAtCurrentBlock, Tensor_2, Tile_1, Tile_2, Token, addptr_tile, bf16,
        convert_tile, fma, ftz, get_tile_block_id, iota, load_ptr_tko, ordering, pointer_to_tile,
        rounding, scope,
    };

    /// Add a four-tap interpolation to a patch projection without a host round trip.
    ///
    /// # Safety
    /// Table indices and all tensor shapes must be validated and their owners retained until the
    /// recorded device work completes.
    #[cutile::entry()]
    unsafe fn add_positions<const H: i32>(
        out: &mut Tensor<f32, { [32, 64] }>,
        embedded: &Tensor<f32, { [-1, H] }>,
        table: &Tensor<bf16, { [-1, H] }>,
        indices: &Tensor<i32, { [4, -1] }>,
        weights: &Tensor<f32, { [4, -1] }>,
    ) {
        let pid = get_tile_block_id();
        let base: PointerTile<*const bf16, { [] }> = pointer_to_tile(table.as_ptr());
        let base: PointerTile<*const bf16, { [1, 1] }> = base.reshape(shape![1, 1]);
        let base: PointerTile<*const bf16, { [32, 64] }> = base.broadcast(shape![32, 64]);
        let columns: Tile<i32, { [64] }> = iota(shape![64]) + (pid.1 * 64).broadcast(shape![64]);
        let columns: Tile<i32, { [1, 64] }> = columns.reshape(shape![1, 64]);
        let columns: Tile<i32, { [32, 64] }> = columns.broadcast(shape![32, 64]);
        let mut sum: Tile<f32, { [32, 64] }> = 0.0f32.broadcast(shape![32, 64]);
        for tap in 0i32..4i32 {
            let rows: Tile<i32, { [1, 32] }> = indices.partition(shape![1, 32]).load([tap, pid.0]);
            let rows: Tile<i32, { [32, 1] }> = rows.reshape(shape![32, 1]);
            let rows: Tile<i32, { [32, 64] }> = rows.broadcast(shape![32, 64]);
            let offsets: Tile<i32, { [32, 64] }> = rows * H.broadcast(shape![32, 64]) + columns;
            let addresses: PointerTile<*const bf16, { [32, 64] }> = addptr_tile(base, offsets);
            // SAFETY: the host validates every row and column address; all padded rows target
            // table row zero, and the source tensor remains live through graph completion.
            let (values, _): (Tile<bf16, { [32, 64] }>, Token) = unsafe {
                load_ptr_tko(
                    addresses,
                    ordering::Relaxed,
                    Some(scope::Device),
                    None,
                    None,
                    None,
                    Latency::<0>,
                )
            };
            let weights: Tile<f32, { [1, 32] }> =
                weights.partition(shape![1, 32]).load([tap, pid.0]);
            let weights: Tile<f32, { [32, 1] }> = weights.reshape(shape![32, 1]);
            let weights: Tile<f32, { [32, 64] }> = weights.broadcast(shape![32, 64]);
            let values: Tile<f32, { [32, 64] }> = convert_tile(values);
            sum = fma(weights, values, sum, rounding::NearestEven, ftz::Disabled);
        }
        let embedded: Tile<f32, { [32, 64] }> =
            embedded.partition(shape![32, 64]).load([pid.0, pid.1]);
        out.store(embedded + sum);
    }
}
