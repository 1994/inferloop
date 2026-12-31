use super::super::grouped_int_tiled::{GroupedIntTiled, TiledTerms};
use crate::mlp::code_shape;
use infer_cuda_kernels::contract::{CodePacking, GROUPED_INT_TILE_ROWS, TermForm};
use infer_format::{half_to_f32, span_bytes};
use infer_ir::{GROUPED_INT_SPAN, GroupedIntFormat};

const ROWS: usize = 32;
const COLUMNS: usize = 2 * GROUPED_INT_SPAN;

/// Deterministic bytes whose F16 fields stay finite: the top exponent bits are never all set.
fn payload(format: GroupedIntFormat) -> Vec<u8> {
    let len = ROWS * (COLUMNS / GROUPED_INT_SPAN) * span_bytes(format).unwrap();
    let mut state = 0x9e37_79b9_u32;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8 & 0xbf
        })
        .collect()
}

/// Read value `(row, column)` back out of the tile-major layout.
fn packed_value(tiled: &GroupedIntTiled, row: usize, column: usize) -> f32 {
    let format = tiled.format();
    let spans = COLUMNS / GROUPED_INT_SPAN;
    let tile_span = (row / GROUPED_INT_TILE_ROWS) * spans + column / GROUPED_INT_SPAN;
    let lane_row = row % GROUPED_INT_TILE_ROWS;
    let within = column % GROUPED_INT_SPAN;
    let code = match CodePacking::of(format) {
        CodePacking::Byte => tiled.codes()
            [(tile_span * GROUPED_INT_SPAN + within) * GROUPED_INT_TILE_ROWS + lane_row],
        CodePacking::Nibble => nibble(tiled.codes(), tile_span, lane_row, within),
        CodePacking::NibbleHigh { high_bits } => {
            let high_bits = high_bits as usize;
            let plane = ROWS * COLUMNS / 2;
            let wide = 32 * high_bits;
            let word = (tile_span * wide + within % wide) * 4 + lane_row / 4;
            let bytes = &tiled.codes()[plane + word * 4..plane + word * 4 + 4];
            let bits = u32::from_le_bytes(bytes.try_into().unwrap());
            let shift = within / wide * 4 * high_bits + lane_row % 4 * high_bits;
            let top = (bits >> shift) & ((1 << high_bits) - 1);
            nibble(tiled.codes(), tile_span, lane_row, within) | (u8::try_from(top).unwrap() << 4)
        }
    };
    let term = (tile_span * format.span_groups() + within / format.group_values())
        * GROUPED_INT_TILE_ROWS
        + lane_row;
    let (factor, bias) = match tiled.terms() {
        TiledTerms::Values { factors, biases } => (
            factors[term],
            biases.as_ref().map_or(0.0, |biases| biases[term]),
        ),
        TiledTerms::Scaled(terms) => {
            let group = within / format.group_values();
            scaled_terms(format, terms, tile_span, group, lane_row)
        }
    };
    format.value(code, factor, bias)
}

/// The factor and bias of `group` in row `lane_row`, by the documented layout of
/// `TermForm::Scaled`: a span's 16 bases, then its multipliers group by group.
fn scaled_terms(
    format: GroupedIntFormat,
    terms: &[u8],
    tile_span: usize,
    group: usize,
    lane_row: usize,
) -> (f32, f32) {
    let biased = format.has_biases();
    let width = if biased { 2 } else { 1 };
    let groups = format.span_groups();
    let span = &terms[tile_span * 16 * width * (2 + groups)..];
    let base = |term: usize| {
        let at = (lane_row * width + term) * 2;
        half_to_f32(u16::from_le_bytes([span[at], span[at + 1]]))
    };
    let multiplier = |term: usize| span[32 * width + (group * 16 + lane_row) * width + term];
    if biased {
        (
            base(0) * f32::from(multiplier(0)),
            base(1) * f32::from(multiplier(1)),
        )
    } else {
        (base(0) * f32::from(multiplier(0).cast_signed()), 0.0)
    }
}

/// The nibble of `within` in its span, from the nibble plane at the head of `codes`.
fn nibble(codes: &[u8], tile_span: usize, lane_row: usize, within: usize) -> u8 {
    let (group, offset) = (within / 64, within % 64);
    let byte =
        codes[((tile_span * 4 + group) * 32 + offset % 32) * GROUPED_INT_TILE_ROWS + lane_row];
    if offset < 32 { byte & 0xf } else { byte >> 4 }
}

#[test]
fn every_format_round_trips_through_the_tiled_layout() {
    for format in GroupedIntFormat::ALL {
        let blocks = payload(format);
        let mut expected = vec![0.0f32; ROWS * COLUMNS];
        let ty = infer_format::stored_type(format);
        infer_format::dequantize(ty, &blocks, &mut expected).unwrap();
        for form in [TermForm::Values, TermForm::smallest(format)] {
            let tiled = GroupedIntTiled::from_blocks(format, form, ROWS, COLUMNS, &blocks).unwrap();
            assert_eq!(tiled.code_shape(), code_shape(format, ROWS, COLUMNS));
            if let TiledTerms::Values { biases, .. } = tiled.terms() {
                assert_eq!(biases.is_some(), format.has_biases());
            }
            for row in 0..ROWS {
                for column in 0..COLUMNS {
                    let actual = packed_value(&tiled, row, column);
                    assert_eq!(
                        actual.to_bits(),
                        expected[row * COLUMNS + column].to_bits(),
                        "{} {form:?} at ({row}, {column})",
                        format.label()
                    );
                }
            }
        }
    }
}

#[test]
fn rejects_partial_tiles_short_payloads_and_foreign_forms() {
    let format = GroupedIntFormat::Q8_0;
    let blocks = payload(format);
    let pack = |form, rows, blocks: &[u8]| {
        GroupedIntTiled::from_blocks(format, form, rows, COLUMNS, blocks)
    };
    assert!(pack(TermForm::Values, ROWS, &blocks).is_ok());
    assert!(pack(TermForm::Values, ROWS - 1, &blocks).is_err());
    assert!(pack(TermForm::Values, ROWS, &blocks[1..]).is_err());
    assert!(pack(TermForm::Scaled, ROWS, &blocks).is_err());
}

mod rows;
