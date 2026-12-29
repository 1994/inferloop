use crate::contract::fa3::{Swizzle, TensorMapElement};
use crate::contract::fp8_block_tile::{Fp8BlockOperands, Fp8BlockTile, SM90_SHARED_LIMIT, TILES};

/// `[rows, outputs, columns]` of the wide prompt products of a dense 27B model.
const PROMPT: [[u32; 3]; 4] = [
    [4_096, 17_408, 5_120],
    [4_096, 5_120, 17_408],
    [4_096, 10_240, 5_120],
    [3_072, 5_120, 6_144],
];

const OPERANDS: Fp8BlockOperands = Fp8BlockOperands {
    input: 0x1000,
    input_scales: 0x2000,
    weight: 0x3000,
    weight_scales: 0x4000,
    output: 0x5000,
    rows: 4_096,
    outputs: 17_408,
    columns: 5_120,
};

/// Names `cu++filt` resolves to the instantiations of `kernels/deepgemm-sm90a/block_fp8.cu`.
#[test]
fn symbols_name_the_built_instantiations() {
    let symbols = TILES.map(Fp8BlockTile::symbol);
    assert_eq!(
        symbols[0],
        "_ZN9deep_gemm23sm90_fp8_gemm_1d2d_implILN4cute4UMMA5MajorE0ELj0ELj0ELj0ELj1ELj256ELj128\
         ELj128ELj128ELj128ELj128ELj3ELj128ELj256ELj2ELb1ELj132ELNS_8GemmTypeE0EN7cutlass\
         10bfloat16_tEEEvPfPijjj14CUtensorMap_stS9_S9_S9_"
    );
    assert!(symbols[1].contains("ELj256ELj112ELj128ELj128ELj128ELj32ELj3E"));
    assert!(symbols[2].contains("ELj4ELj128ELj256ELj2ELb0ELj132E"));
    assert!(symbols[4].contains("ELj5ELj128ELj256ELj1ELb0ELj132E"));
}

#[test]
fn every_tile_fits_the_widest_prompt_products_in_shared_memory() {
    for tile in TILES {
        for shape in PROMPT {
            let bytes = tile.serves(shape);
            assert!(
                bytes.is_some_and(|bytes| bytes <= SM90_SHARED_LIMIT),
                "{tile:?} {shape:?}"
            );
        }
    }
    // 64 KiB of output, 256 barrier bytes, 40 scales and three stages of codes and input scales.
    assert_eq!(
        TILES[0].serves(PROMPT[0]),
        Some(65_536 + 256 + 160 + 3 * 50_176)
    );
}

#[test]
fn shapes_the_kernel_cannot_read_are_refused() {
    let tile = TILES[0];
    // Rows of weight scales would be padded, copies misaligned, or a product left partial.
    for shape in [
        [4_096, 5_120, 5_120 + 128],
        [4_096, 5_124, 5_120],
        [4_098, 5_120, 5_120],
        [0, 5_120, 5_120],
    ] {
        assert_eq!(tile.serves(shape), None, "{shape:?}");
    }
}

#[test]
fn copies_describe_the_operands_in_parameter_order() {
    let [input, weight, output, scales] = TILES[1].copies(&OPERANDS);
    assert_eq!(
        [
            input.address,
            weight.address,
            output.address,
            scales.address
        ],
        [0x1000, 0x3000, 0x5000, 0x2000]
    );
    assert_eq!(input.extents, [5_120, 4_096]);
    assert_eq!(input.tile, [128, 256]);
    assert_eq!(weight.extents, [5_120, 17_408]);
    assert_eq!(weight.tile, [128, 112]);
    assert_eq!(output.strides, [2, 34_816]);
    assert_eq!(output.tile, [16, 256]);
    assert_eq!(output.swizzle, Swizzle::Bytes32);
    assert_eq!(scales.element, TensorMapElement::Float);
    assert_eq!(scales.extents, [4_096, 40]);
    assert_eq!(scales.strides, [4, 16_384]);
    assert_eq!(scales.tile, [256, 1]);
    assert_eq!(scales.swizzle, Swizzle::None);
}
