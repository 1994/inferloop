//! Codebook (`IQ*`), FP4 and 2-bit GGML layouts decoded to signed byte codes.
//!
//! Each decoder follows the ggml reference (`dequantize_row_*`) and rounds the same way: a value
//! is one F32 product of its group factor and a small integer, so `factor * (code - zero)`
//! reproduces it bit for bit. Spans are validated by the caller to hold exactly one
//! [`infer_ir::GROUPED_INT_SPAN`] of blocks.
use super::{GroupedSpan, HALF_BYTES, SIGN_BIT, half};
use infer_ir::ggml_codebooks::{
    FP4_DOUBLED, IQ1_S_GRID, IQ2_S_GRID, IQ2_XS_GRID, IQ2_XXS_GRID, IQ3_XXS_GRID, sign_mask,
};

/// Values in one 32-value sub-block of a codebook super-block.
const SUB_VALUES: usize = 32;
/// Sub-blocks in one 256-value super-block.
const SUBBLOCKS: usize = 8;
/// Values one eight-value grid entry decodes.
const OCTET: usize = 8;
/// Values one four-value `IQ3_XXS` grid entry decodes.
const QUARTET: usize = 4;
/// Grid entries per 32-value sub-block.
const OCTETS: usize = SUB_VALUES / OCTET;
/// Low nibble of a byte.
const NIBBLE_MASK: u8 = 0xF;
/// Width of one nibble.
const NIBBLE_BITS: u32 = 4;
/// Shift of the 4-bit scale in the top of an `IQ2_XXS`/`IQ3_XXS` sign word.
const TOP_SCALE_SHIFT: u32 = 28;
/// Mask of one stored seven-bit sign index.
const SIGN_INDEX_MASK: u32 = 0x7F;
/// Shifts of the four seven-bit sign indices packed in one sign word.
const SIGN_SHIFTS: [u32; OCTETS] = [0, 7, 14, 21];
/// Offset added to a 4-bit scale before it multiplies `d`.
const SCALE_HALF: f32 = 0.5;
/// Final factor of the `IQ2` scales.
const IQ2_SCALE: f32 = 0.25;
/// Final factor of the `IQ3_XXS` scale.
const IQ3_SCALE: f32 = 0.5;
/// Bytes of one `IQ2_XXS` sub-block: four grid indices, then the sign/scale word.
const IQ2_XXS_SUB_BYTES: usize = 8;
/// Bytes of a 32-bit little-endian word.
const WORD_BYTES: usize = 4;
/// Grid index bits of an `IQ2_XS` code word; the high bits hold its sign index.
const IQ2_XS_INDEX_MASK: u16 = 0x1FF;
/// Shift of the sign index in an `IQ2_XS` code word.
const IQ2_XS_SIGN_SHIFT: u32 = 9;
/// Bytes of the `IQ2_XS` code words.
const IQ2_XS_QS_BYTES: usize = 64;
/// Grid low bytes in an `IQ2_S` super-block; the sign bytes follow them.
const IQ2_S_LOW_BYTES: usize = 32;
/// Offset of the `IQ2_S` high grid bits.
const IQ2_S_QH_OFFSET: usize = HALF_BYTES + 2 * IQ2_S_LOW_BYTES;
/// Offset of the `IQ2_S` scales.
const IQ2_S_SCALES_OFFSET: usize = IQ2_S_QH_OFFSET + SUBBLOCKS;
/// Bits of the `IQ2_S` high grid index field.
const IQ2_S_HIGH_MASK: u16 = 0x300;
/// Shifts moving each grid entry's two `IQ2_S` high bits to bits 8 and 9.
const IQ2_S_HIGH_SHIFTS: [u32; OCTETS] = [8, 6, 4, 2];
/// Grid index bytes of an `IQ3_XXS` super-block; the scale/sign words follow them.
const IQ3_XXS_INDEX_BYTES: usize = 64;
/// Grid low bytes of an `IQ1_S` super-block; the high words follow them.
const IQ1_S_LOW_BYTES: usize = 32;
/// Shifts of the four three-bit `IQ1_S` high grid fields.
const IQ1_S_HIGH_SHIFTS: [u32; OCTETS] = [0, 3, 6, 9];
/// Shift of an `IQ1_S` high grid field above the stored low byte.
const IQ1_S_FIELD_SHIFT: u32 = 8;
/// Mask of one three-bit `IQ1_S` field.
const IQ1_S_FIELD_MASK: u16 = 7;
/// Shift of the `IQ1_S` scale field.
const IQ1_S_SCALE_SHIFT: u32 = 12;
/// Bit of an `IQ1_S` high word that makes the sub-block's shift negative.
const IQ1_S_NEGATIVE: u16 = 0x8000;
/// The `IQ1_S` shift (`IQ1S_DELTA`) as a power of two: values are `dl * (grid ± 1/8)`.
const IQ1_S_DELTA: f32 = 0.125;
/// `1 / IQ1_S_DELTA`: grid values scaled to integers with the ±1 shift.
const IQ1_S_STEPS: i8 = 8;
/// Values in one `MXFP4` block.
const MXFP4_VALUES: usize = 32;
/// Bytes of one `MXFP4` block.
const MXFP4_BYTES: usize = 1 + MXFP4_VALUES / 2;
/// E8M0 exponents below this decode to subnormal halves.
const E8M0_NORMAL: u8 = 2;
/// Bit pattern of 2^-128, the half of the smallest E8M0 scale.
const E8M0_HALF_SUBNORMAL: u32 = 0x0020_0000;
/// Shift of an F32 exponent field.
const F32_EXPONENT_SHIFT: u32 = 23;
/// Values in one `NVFP4` block.
const NVFP4_VALUES: usize = 64;
/// Values sharing one `NVFP4` scale.
const NVFP4_SUB: usize = 16;
/// Scales in one `NVFP4` block.
const NVFP4_SCALES: usize = NVFP4_VALUES / NVFP4_SUB;
/// Bytes of one `NVFP4` block.
const NVFP4_BYTES: usize = NVFP4_SCALES + NVFP4_VALUES / 2;
/// UE4M3 code ggml decodes as zero besides zero itself (the E4M3 NaN pattern).
const UE4M3_NAN: u8 = 0x7F;
/// Mantissa bits of UE4M3.
const UE4M3_MANTISSA_BITS: u32 = 3;
/// Mantissa mask of UE4M3.
const UE4M3_MANTISSA_MASK: u8 = 7;
/// Exponent mask of UE4M3 (four bits above the mantissa; the sign bit is ignored).
const UE4M3_EXPONENT_MASK: u8 = 0xF;
/// Exponent bias of UE4M3.
const UE4M3_BIAS: i32 = 7;
/// Scale of a subnormal UE4M3 mantissa, 2^-9.
const UE4M3_SUBNORMAL_EXPONENT: i32 = -9;
/// Mantissa steps of one UE4M3 binade.
const UE4M3_STEPS: f32 = 8.0;
/// FP4 values are doubled, so their scales are halved.
const FP4_HALF: f32 = 0.5;
/// Values in one `Q2_0` block.
const Q2_0_VALUES: usize = 64;
/// Bytes of one `Q2_0` block.
const Q2_0_BYTES: usize = HALF_BYTES + Q2_0_VALUES / 4;
/// Codes packed in one `Q2_0` byte.
const Q2_0_PER_BYTE: usize = 4;
/// Width of one `Q2_0` code.
const Q2_0_BITS: usize = 2;
/// Mask of one `Q2_0` code.
const Q2_0_MASK: u8 = 3;

fn word(bytes: &[u8], offset: usize) -> u32 {
    let mut word = [0; WORD_BYTES];
    word.copy_from_slice(&bytes[offset..offset + WORD_BYTES]);
    u32::from_le_bytes(word)
}

const fn short(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

/// `d * (0.5 + scale) * multiplier`, rounded in ggml's order.
fn scaled(d: f32, scale: u8, multiplier: f32) -> f32 {
    d * (SCALE_HALF + f32::from(scale)) * multiplier
}

const fn nibble(byte: u8, high: bool) -> u8 {
    if high {
        byte >> NIBBLE_BITS
    } else {
        byte & NIBBLE_MASK
    }
}

/// The low byte of a word whose meaningful bits fit in it.
const fn low_byte(word: u32) -> u8 {
    word.to_le_bytes()[0]
}

/// Codes of one magnitude grid entry: byte `j` of `entry`, negated where bit `j` of `signs` is set.
fn signed_octet(codes: &mut [u8], entry: [u8; OCTET], signs: u8) {
    for (j, (code, magnitude)) in codes.iter_mut().zip(entry).enumerate() {
        *code = if signs >> j & 1 == 1 {
            SIGN_BIT - magnitude
        } else {
            SIGN_BIT + magnitude
        };
    }
}

const fn top_scale(word: u32) -> u8 {
    low_byte(word >> TOP_SCALE_SHIFT)
}

const fn stored_signs(word: u32, octet: usize) -> u8 {
    sign_mask(low_byte((word >> SIGN_SHIFTS[octet]) & SIGN_INDEX_MASK))
}

pub(super) fn iq2_xxs(block: &[u8], span: &mut GroupedSpan) {
    let d = half(block, 0);
    for sub in 0..SUBBLOCKS {
        let at = HALF_BYTES + sub * IQ2_XXS_SUB_BYTES;
        let signs = word(block, at + WORD_BYTES);
        span.factors[sub] = scaled(d, top_scale(signs), IQ2_SCALE);
        for octet in 0..OCTETS {
            let entry = IQ2_XXS_GRID[usize::from(block[at + octet])].to_le_bytes();
            let codes = &mut span.codes[sub * SUB_VALUES + octet * OCTET..][..OCTET];
            signed_octet(codes, entry, stored_signs(signs, octet));
        }
    }
}

pub(super) fn iq2_xs(block: &[u8], span: &mut GroupedSpan) {
    let d = half(block, 0);
    let scales = &block[HALF_BYTES + IQ2_XS_QS_BYTES..];
    for (sub, &scale) in scales.iter().enumerate() {
        span.factors[2 * sub] = scaled(d, nibble(scale, false), IQ2_SCALE);
        span.factors[2 * sub + 1] = scaled(d, nibble(scale, true), IQ2_SCALE);
        for octet in 0..OCTETS {
            let code = short(block, HALF_BYTES + 2 * (sub * OCTETS + octet));
            let entry = IQ2_XS_GRID[usize::from(code & IQ2_XS_INDEX_MASK)].to_le_bytes();
            let signs = sign_mask((code >> IQ2_XS_SIGN_SHIFT).to_le_bytes()[0]);
            let codes = &mut span.codes[sub * SUB_VALUES + octet * OCTET..][..OCTET];
            signed_octet(codes, entry, signs);
        }
    }
}

pub(super) fn iq2_s(block: &[u8], span: &mut GroupedSpan) {
    let d = half(block, 0);
    let low = &block[HALF_BYTES..HALF_BYTES + IQ2_S_LOW_BYTES];
    let signs = &block[HALF_BYTES + IQ2_S_LOW_BYTES..IQ2_S_QH_OFFSET];
    let high = &block[IQ2_S_QH_OFFSET..IQ2_S_SCALES_OFFSET];
    let scales = &block[IQ2_S_SCALES_OFFSET..];
    for (sub, (&scale, &bits)) in scales.iter().zip(high).enumerate() {
        span.factors[2 * sub] = scaled(d, nibble(scale, false), IQ2_SCALE);
        span.factors[2 * sub + 1] = scaled(d, nibble(scale, true), IQ2_SCALE);
        for (octet, shift) in IQ2_S_HIGH_SHIFTS.into_iter().enumerate() {
            let at = sub * OCTETS + octet;
            let upper = (u16::from(bits) << shift) & IQ2_S_HIGH_MASK;
            let entry = IQ2_S_GRID[usize::from(u16::from(low[at]) | upper)].to_le_bytes();
            let codes = &mut span.codes[sub * SUB_VALUES + octet * OCTET..][..OCTET];
            signed_octet(codes, entry, signs[at]);
        }
    }
}

pub(super) fn iq3_xxs(block: &[u8], span: &mut GroupedSpan) {
    let d = half(block, 0);
    let indices = &block[HALF_BYTES..HALF_BYTES + IQ3_XXS_INDEX_BYTES];
    for sub in 0..SUBBLOCKS {
        let signs = word(block, HALF_BYTES + IQ3_XXS_INDEX_BYTES + sub * WORD_BYTES);
        span.factors[sub] = scaled(d, top_scale(signs), IQ3_SCALE);
        for octet in 0..OCTETS {
            let at = sub * 2 * OCTETS + 2 * octet;
            let mut entry = [0; OCTET];
            entry[..QUARTET].copy_from_slice(&IQ3_XXS_GRID[usize::from(indices[at])].to_le_bytes());
            entry[QUARTET..]
                .copy_from_slice(&IQ3_XXS_GRID[usize::from(indices[at + 1])].to_le_bytes());
            let codes = &mut span.codes[sub * SUB_VALUES + octet * OCTET..][..OCTET];
            signed_octet(codes, entry, stored_signs(signs, octet));
        }
    }
}

pub(super) fn iq1_s(block: &[u8], span: &mut GroupedSpan) {
    let d = half(block, 0);
    let low = &block[HALF_BYTES..HALF_BYTES + IQ1_S_LOW_BYTES];
    for sub in 0..SUBBLOCKS {
        let high = short(block, HALF_BYTES + IQ1_S_LOW_BYTES + 2 * sub);
        let scale = ((high >> IQ1_S_SCALE_SHIFT) & IQ1_S_FIELD_MASK).to_le_bytes()[0];
        // `dl * (grid ± 1/8)` is one rounding of the same product as `dl/8 * (8 * grid ± 1)`;
        // dividing by eight is exact.
        span.factors[sub] = d * f32::from(2 * scale + 1) * IQ1_S_DELTA;
        let shift: i8 = if high & IQ1_S_NEGATIVE != 0 { -1 } else { 1 };
        for octet in 0..OCTETS {
            let field = (high >> IQ1_S_HIGH_SHIFTS[octet]) & IQ1_S_FIELD_MASK;
            let index = u16::from(low[sub * OCTETS + octet]) | field << IQ1_S_FIELD_SHIFT;
            let entry = IQ1_S_GRID[usize::from(index)].to_le_bytes();
            let codes = &mut span.codes[sub * SUB_VALUES + octet * OCTET..][..OCTET];
            for (code, value) in codes.iter_mut().zip(entry) {
                // Grid values are -1, 0 or 1, so the scaled value stays within ±9.
                *code = SIGN_BIT.wrapping_add_signed(value.cast_signed() * IQ1_S_STEPS + shift);
            }
        }
    }
}

/// Codes of one FP4 run: byte `j` holds value `j` low and value `j + run` high.
fn fp4_run(codes: &mut [u8], packed: &[u8]) {
    let run = packed.len();
    for (j, byte) in packed.iter().enumerate() {
        codes[j] = SIGN_BIT.wrapping_add_signed(FP4_DOUBLED[usize::from(byte & NIBBLE_MASK)]);
        codes[j + run] =
            SIGN_BIT.wrapping_add_signed(FP4_DOUBLED[usize::from(byte >> NIBBLE_BITS)]);
    }
}

/// Half of an E8M0 power-of-two scale (ggml `ggml_e8m0_to_fp32_half`).
fn e8m0_half(exponent: u8) -> f32 {
    let bits = if exponent < E8M0_NORMAL {
        E8M0_HALF_SUBNORMAL << exponent
    } else {
        u32::from(exponent - 1) << F32_EXPONENT_SHIFT
    };
    f32::from_bits(bits)
}

/// Half of a UE4M3 scale (ggml `ggml_ue4m3_to_fp32`); zero and the NaN pattern decode as zero.
fn ue4m3_half(code: u8) -> f32 {
    if code == 0 || code == UE4M3_NAN {
        return 0.0;
    }
    let exponent = i32::from((code >> UE4M3_MANTISSA_BITS) & UE4M3_EXPONENT_MASK);
    let mantissa = f32::from(code & UE4M3_MANTISSA_MASK);
    let raw = if exponent == 0 {
        mantissa * pow2(UE4M3_SUBNORMAL_EXPONENT)
    } else {
        (1.0 + mantissa / UE4M3_STEPS) * pow2(exponent - UE4M3_BIAS)
    };
    raw * FP4_HALF
}

/// `2^exponent` for the small exponents UE4M3 uses; every step is exact.
fn pow2(exponent: i32) -> f32 {
    POWER_BASE.powi(exponent)
}

/// Base of the UE4M3 binades.
const POWER_BASE: f32 = 2.0;

pub(super) fn mxfp4(bytes: &[u8], span: &mut GroupedSpan) {
    for (index, block) in bytes.as_chunks::<MXFP4_BYTES>().0.iter().enumerate() {
        span.factors[index] = e8m0_half(block[0]);
        fp4_run(
            &mut span.codes[index * MXFP4_VALUES..][..MXFP4_VALUES],
            &block[1..],
        );
    }
}

pub(super) fn nvfp4(bytes: &[u8], span: &mut GroupedSpan) {
    for (index, block) in bytes.as_chunks::<NVFP4_BYTES>().0.iter().enumerate() {
        let packed = &block[NVFP4_SCALES..];
        for sub in 0..NVFP4_SCALES {
            let group = index * NVFP4_SCALES + sub;
            span.factors[group] = ue4m3_half(block[sub]);
            fp4_run(
                &mut span.codes[group * NVFP4_SUB..][..NVFP4_SUB],
                &packed[sub * NVFP4_SUB / 2..][..NVFP4_SUB / 2],
            );
        }
    }
}

pub(super) fn q2_0(bytes: &[u8], span: &mut GroupedSpan) {
    for (index, block) in bytes.as_chunks::<Q2_0_BYTES>().0.iter().enumerate() {
        span.factors[index] = half(block, 0);
        let codes = &mut span.codes[index * Q2_0_VALUES..][..Q2_0_VALUES];
        for (j, code) in codes.iter_mut().enumerate() {
            let byte = block[HALF_BYTES + j / Q2_0_PER_BYTE];
            *code = (byte >> (Q2_0_BITS * (j % Q2_0_PER_BYTE))) & Q2_0_MASK;
        }
    }
}
