//! Low-bit GGML formats decode like the ggml reference (`dequantize_row_*`).
//!
//! Each block is built by hand and every expected value is written out from the reference
//! formula, with the grid entries it reads quoted from ggml's tables.
use infer_core::Result;
use infer_format::{GgufType, dequantize};

const ONE: [u8; 2] = [0x00, 0x3c];
const HALF: [u8; 2] = [0x00, 0x38];

fn decode(ty: GgufType, block: &[u8], values: usize) -> Result<Vec<f32>> {
    let mut out = vec![f32::NAN; values];
    dequantize(ty, block, &mut out)?;
    Ok(out)
}

#[test]
fn every_low_bit_type_has_its_ggml_id_and_block_size() -> Result<()> {
    for (id, ty, values, bytes) in [
        (16, GgufType::Iq2Xxs, 256, 66),
        (17, GgufType::Iq2Xs, 256, 74),
        (18, GgufType::Iq3Xxs, 256, 98),
        (19, GgufType::Iq1S, 256, 50),
        (22, GgufType::Iq2S, 256, 82),
        (39, GgufType::Mxfp4, 32, 17),
        (40, GgufType::Nvfp4, 64, 36),
        (42, GgufType::Q2_0, 64, 18),
    ] {
        assert_eq!(GgufType::from_id(id), ty);
        assert_eq!(ty.byte_len(values)?, bytes);
        assert!(ty.grouped_int().is_some(), "{} decodes", ty.name());
    }
    Ok(())
}

#[test]
fn iq2_xxs_reads_grid_indices_signs_with_parity_and_the_top_scale() -> Result<()> {
    let mut block = vec![0u8; 66];
    block[..2].copy_from_slice(&ONE);
    // Sub-block 0: octet 0 reads grid entry 1 (bytes 0x2b, then seven 0x08); the sign word holds
    // scale 3 (db = (0.5 + 3) * 0.25 = 0.875) and sign index 1, whose parity bit also negates
    // value 7.
    block[2] = 1;
    block[6..10].copy_from_slice(&0x3000_0001u32.to_le_bytes());
    let out = decode(GgufType::Iq2Xxs, &block, 256)?;
    assert_eq!(out[0], -0.875 * 43.0);
    assert_eq!(out[1], 0.875 * 8.0);
    assert_eq!(out[7], -0.875 * 8.0);
    assert_eq!(out[8], 0.875 * 8.0);
    // Sub-block 1 is zero: scale 0 gives db = 0.125 over grid entry 0 (all 0x08).
    assert_eq!(out[32], 1.0);
    Ok(())
}

#[test]
fn iq2_xs_splits_nine_bit_indices_from_sign_indices_and_scales_per_sixteen() -> Result<()> {
    let mut block = vec![0u8; 74];
    block[..2].copy_from_slice(&ONE);
    // Code word 0: grid entry 511 (all 0x2b) with sign index 3 (even parity: values 0 and 1).
    block[2..4].copy_from_slice(&(511u16 | 3 << 9).to_le_bytes());
    // Scales: low nibble 1 for values 0..16 (0.375), high nibble 2 for 16..32 (0.625).
    block[66] = 0x21;
    let out = decode(GgufType::Iq2Xs, &block, 256)?;
    assert_eq!(out[0], -0.375 * 43.0);
    assert_eq!(out[1], -0.375 * 43.0);
    assert_eq!(out[2], 0.375 * 43.0);
    assert_eq!(out[16], 0.625 * 8.0);
    Ok(())
}

#[test]
fn iq2_s_takes_two_high_index_bits_per_octet_and_raw_sign_bytes() -> Result<()> {
    let mut block = vec![0u8; 82];
    block[..2].copy_from_slice(&ONE);
    // High bits of sub-block 0: octet 0 gets 0b11 (index 768), octet 3 gets 0b01 (index 256).
    block[66] = 0b0100_0011;
    // Sign byte of octet 0 negates value 0 only: IQ2_S stores all eight sign bits.
    block[34] = 0x01;
    let out = decode(GgufType::Iq2S, &block, 256)?;
    // Scale 0 gives 0.125. Entry 768 is 0x192b_0808_1908_2b08: 8, 43, 8, 25, 8, 8, 43, 25.
    assert_eq!(out[0], -0.125 * 8.0);
    assert_eq!(out[1], 0.125 * 43.0);
    assert_eq!(out[3], 0.125 * 25.0);
    assert_eq!(out[7], 0.125 * 25.0);
    // Entry 256 is 0x0819_0819_1919_1919: 25, 25, 25, 25, 25, 8, 25, 8.
    assert_eq!(out[24], 0.125 * 25.0);
    assert_eq!(out[29], 0.125 * 8.0);
    Ok(())
}

#[test]
fn iq3_xxs_joins_two_four_value_grid_entries_per_octet() -> Result<()> {
    let mut block = vec![0u8; 98];
    block[..2].copy_from_slice(&ONE);
    // Octet 0 reads entries 1 (0x0404_0414: 20, 4, 4, 4) and 0 (all 4).
    block[2] = 1;
    // Scale 1 (db = (0.5 + 1) * 0.5 = 0.75), sign index 2 (odd parity: values 1 and 7).
    block[66..70].copy_from_slice(&(1u32 << 28 | 2).to_le_bytes());
    let out = decode(GgufType::Iq3Xxs, &block, 256)?;
    assert_eq!(out[0], 0.75 * 20.0);
    assert_eq!(out[1], -0.75 * 4.0);
    assert_eq!(out[2], 0.75 * 4.0);
    assert_eq!(out[4], 0.75 * 4.0);
    assert_eq!(out[7], -0.75 * 4.0);
    Ok(())
}

#[test]
fn iq1_s_shifts_ternary_grid_values_by_a_signed_eighth() -> Result<()> {
    let mut block = vec![0u8; 50];
    block[..2].copy_from_slice(&ONE);
    // Sub-block 0: octet 0 reads entry 0x7FF (all +1); octet 1 reads entry 0 (all -1).
    block[2] = 0xFF;
    // High word: negative shift, scale 2 (dl = 2 * 2 + 1 = 5), octet 0 high field 7.
    block[34..36].copy_from_slice(&0xA007u16.to_le_bytes());
    let out = decode(GgufType::Iq1S, &block, 256)?;
    assert_eq!(out[0], 5.0 * (1.0 - 0.125));
    assert_eq!(out[8], 5.0 * (-1.0 - 0.125));
    // Sub-block 1 is zero: dl = 1 with a positive shift over entry 0.
    assert_eq!(out[32], -1.0 + 0.125);
    Ok(())
}

#[test]
fn mxfp4_halves_its_power_of_two_scale_including_subnormals() -> Result<()> {
    let mut blocks = vec![0u8; 17 * 8];
    // Exponent 128 halves to 1.0; nibbles 7 (12) and 15 (-12).
    blocks[0] = 128;
    blocks[1] = 0xF7;
    // Exponent 0 halves to 2^-128 and exponent 1 to 2^-127, both subnormal.
    blocks[17] = 0;
    blocks[18] = 0x01;
    blocks[34] = 1;
    blocks[35] = 0x02;
    let out = decode(GgufType::Mxfp4, &blocks, 256)?;
    assert_eq!(out[0], 12.0);
    assert_eq!(out[16], -12.0);
    assert_eq!(out[32].to_bits(), 0x0020_0000);
    assert_eq!(out[64], f32::MIN_POSITIVE);
    Ok(())
}

#[test]
fn nvfp4_halves_each_unsigned_e4m3_scale_and_ignores_its_sign_bit() -> Result<()> {
    let mut blocks = vec![0u8; 36 * 4];
    // Scales: 1.0 halved, zero, the NaN pattern (zero), and 0x85 = subnormal 5 * 2^-9 halved
    // once the ignored sign bit is dropped.
    blocks[..4].copy_from_slice(&[0x38, 0x00, 0x7F, 0x85]);
    // First byte of sub-block 0: nibble 6 (8) and nibble 14 (-8), eight values apart.
    blocks[4] = 0xE6;
    blocks[4 + 8] = 0x77;
    blocks[4 + 16] = 0x77;
    blocks[4 + 24] = 0x07;
    let out = decode(GgufType::Nvfp4, &blocks, 256)?;
    assert_eq!(out[0], 0.5 * 8.0);
    assert_eq!(out[8], 0.5 * -8.0);
    assert_eq!(out[16], 0.0);
    assert_eq!(out[32], 0.0);
    assert_eq!(out[48], 5.0 / 1024.0 * 12.0);
    Ok(())
}

#[test]
fn q2_0_maps_two_bit_codes_to_minus_one_through_two() -> Result<()> {
    let mut blocks = vec![0u8; 18 * 4];
    blocks[..2].copy_from_slice(&HALF);
    blocks[2] = 0b11_10_01_00;
    let out = decode(GgufType::Q2_0, &blocks, 256)?;
    assert_eq!(&out[..5], &[-0.5, 0.0, 0.5, 1.0, -0.5]);
    Ok(())
}
