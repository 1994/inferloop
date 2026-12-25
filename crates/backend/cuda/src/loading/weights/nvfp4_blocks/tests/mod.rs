use super::{Blocks, encode};
use crate::constants::NVFP4_GROUP_SIZE;
use crate::kernel_source::runtime::bf16;
use crate::nvfp4::to_bf16;
use infer_core::Result;

fn decode(blocks: &Blocks, columns: usize) -> Result<Vec<f32>> {
    let rows = blocks.scales.len() * NVFP4_GROUP_SIZE / columns;
    let bits = to_bf16(
        &blocks.codes,
        &blocks.scales,
        blocks.global,
        rows,
        columns,
        usize::MAX,
    )?;
    Ok(bits
        .into_iter()
        .map(|v| bf16::from_bits(v).to_f32())
        .collect())
}

#[test]
fn values_on_the_block_grid_survive() -> Result<()> {
    let grid = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0,
    ];
    // A second block sixteen times smaller keeps its own scale.
    let values: Vec<f32> = grid.into_iter().chain(grid.map(|v| v / 16.0)).collect();
    assert_eq!(decode(&encode(&values), values.len())?, values);
    Ok(())
}

#[test]
fn errors_stay_within_half_a_step_of_the_block_maximum() -> Result<()> {
    let values: Vec<f32> = (0..4096_u16)
        .map(|i| (f32::from(i) * 0.37).sin() * f32::from(i / 16 + 100) * 2.0e-4)
        .collect();
    let decoded = decode(&encode(&values), 64)?;
    for (block, read) in values
        .chunks(NVFP4_GROUP_SIZE)
        .zip(decoded.chunks(NVFP4_GROUP_SIZE))
    {
        let largest = block.iter().fold(0.0_f32, |acc, v| acc.max(v.abs()));
        // The widest gap is 4 to 6, half of it a sixth of the maximum; scales round by a sixteenth.
        let bound = largest * (1.0 / 6.0 + 1.0 / 16.0);
        for (value, read) in block.iter().zip(read) {
            assert!((value - read).abs() <= bound, "{value} read back as {read}");
        }
    }
    Ok(())
}

#[test]
fn zero_and_negligible_matrices_decode_to_zero() -> Result<()> {
    // Too small for a finite global scale: stored as zeros rather than NaN scales.
    for largest in [0.0, 1.0e-37] {
        let mut values = [0.0_f32; 32];
        values[3] = largest;
        assert_eq!(decode(&encode(&values), 32)?, [0.0; 32]);
    }
    Ok(())
}
