use super::super::tiles::*;

#[test]
fn feasible_tiles_prune_dominated_overpadded_candidates() {
    assert_eq!(feasible_row_tiles(1), &[16]);
    assert_eq!(feasible_row_tiles(16), &[16]);
    assert_eq!(feasible_row_tiles(17), &[16, 64]);
    assert_eq!(feasible_row_tiles(64), &[16, 64]);
    assert_eq!(feasible_row_tiles(65), &[16, 64, 128]);
    assert_eq!(feasible_row_tiles(2048), &[16, 64, 128]);

    assert_eq!(feasible_column_tiles(16), &[64]);
    assert_eq!(feasible_column_tiles(48), &[64]);
    assert_eq!(feasible_column_tiles(64), &[64]);
    assert_eq!(feasible_column_tiles(65), &[64, 128]);
    assert_eq!(feasible_column_tiles(4096), &[64, 128]);
}

#[test]
fn derived_tile_balances_reuse_and_sm_occupancy_across_gpus() {
    // Decode always stays on narrow 16x64 regardless of SM count.
    assert_eq!(derived_tile(1, 4096, 132), [16, 64]);
    assert_eq!(derived_tile(16, 4096, 170), [16, 64]);

    // Large wide prompts keep 128x128 when CTAs saturate the GPU's SMs (H200=132, 5090=170).
    assert_eq!(derived_tile(2048, 4096, 132), [128, 128]);
    assert_eq!(derived_tile(2048, 4096, 170), [128, 128]);

    // Narrow outputs on wide prompts never pad to 128 columns, and step M down when CTAs < SMs.
    assert_eq!(derived_tile(512, 48, 132), [64, 64]);
    assert_eq!(derived_tile(512, 512, 170), [64, 64]);
    // On a smaller 32-SM GPU, 512x512 with 128x64 already launches 32 CTAs and keeps 128x64.
    assert_eq!(derived_tile(512, 512, 32), [128, 64]);
}
