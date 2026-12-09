//! The GGML codebooks keep the structure the decoders rely on.
use infer_ir::ggml_codebooks::{
    FP4_DOUBLED, IQ1_S_GRID, IQ2_S_GRID, IQ2_XS_GRID, IQ2_XXS_GRID, IQ3_XXS_GRID, sign_mask,
};
use std::collections::HashSet;

fn assert_grid(name: &str, entries: impl Iterator<Item = Vec<u8>>, allowed: &[u8], len: usize) {
    let entries: Vec<_> = entries.collect();
    assert_eq!(entries.len(), len, "{name} size");
    let distinct: HashSet<_> = entries.iter().collect();
    assert_eq!(distinct.len(), len, "{name} entries are distinct");
    for entry in &entries {
        assert!(
            entry.iter().all(|b| allowed.contains(b)),
            "{name} entry {entry:?}"
        );
    }
}

#[test]
fn magnitude_grids_hold_only_their_formats_levels() {
    let iq2 = [0x08, 0x19, 0x2b];
    let bytes = |entry: &u64| entry.to_le_bytes().to_vec();
    assert_grid("iq2_xxs", IQ2_XXS_GRID.iter().map(bytes), &iq2, 256);
    assert_grid("iq2_xs", IQ2_XS_GRID.iter().map(bytes), &iq2, 512);
    assert_grid("iq2_s", IQ2_S_GRID.iter().map(bytes), &iq2, 1024);
    let iq3 = [4, 12, 20, 28, 36, 44, 52, 62];
    let quartet = |entry: &u32| entry.to_le_bytes().to_vec();
    assert_grid("iq3_xxs", IQ3_XXS_GRID.iter().map(quartet), &iq3, 256);
}

#[test]
fn the_iq1_grid_is_ternary() {
    let ternary = [0xFF, 0x00, 0x01];
    assert_grid(
        "iq1_s",
        IQ1_S_GRID.iter().map(|entry| entry.to_le_bytes().to_vec()),
        &ternary,
        2048,
    );
}

#[test]
fn sign_masks_keep_the_stored_bits_and_restore_even_parity() {
    for index in 0..128u8 {
        let mask = sign_mask(index);
        assert_eq!(mask & 0x7F, index);
        assert_eq!(mask.count_ones() % 2, 0, "index {index}");
    }
    // Spot values of ggml `ksigns_iq2xs`.
    assert_eq!(sign_mask(1), 129);
    assert_eq!(sign_mask(3), 3);
    assert_eq!(sign_mask(127), 255);
}

#[test]
fn fp4_values_are_sign_symmetric() {
    for code in 0..8 {
        assert_eq!(FP4_DOUBLED[code + 8], -FP4_DOUBLED[code]);
    }
}
