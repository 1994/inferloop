//! Launch geometry of the vendored `DeepGEMM` product: block-scaled FP8 operands, BF16 output, `sm_90a`.
//!
//! `kernels/deepgemm-sm90a` instantiates upstream's kernel template for the tiles of [`TILES`]. A
//! launch passes the shape and four hardware-copy descriptors; this module derives them, the kernel
//! names and the shared memory the way upstream's host code does.
use super::catalog::FP8_BLOCK_GEMV_ALIGN;
use super::fa3::{L2Promotion, Swizzle, TensorMap, TensorMapElement};

/// Blocks of every grid: upstream compiles its schedule for this many, one per multiprocessor of a
/// full card. A card with fewer multiprocessors still computes the same product.
pub const FP8_BLOCK_TILE_GRID: u32 = 132;
/// Most dynamic shared memory one `sm_90` block may ask for.
pub const SM90_SHARED_LIMIT: u32 = 232_448;
/// Dimensions of the copied tensors.
const MATRIX_RANK: usize = 2;
/// Rows, outputs and columns of a product.
const PRODUCT_RANK: usize = 3;
/// Tensors a kernel copies: input, weight, output and input scales.
const COPIES: usize = 4;
/// Columns one weight or input scale covers, and columns of one tile.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the scale block is far below the 32-bit fields upstream stores it in"
)]
const BLOCK: u32 = FP8_BLOCK_GEMV_ALIGN as u32;
/// One warpgroup loads tiles, two multiply them.
const LOAD_THREADS: u32 = 128;
const MATH_THREADS: u32 = 256;
/// Output columns come in steps of the tensor core's narrowest product.
const OUTPUT_STEP: u32 = 8;
/// Column blocks a row of the weight scales is padded to; upstream reads them unpadded.
const SCALE_ROW_BLOCKS: u32 = 4;
/// Alignments of the shared output tile, of one stage's input scales and of its barriers.
const OUTPUT_TILE_ALIGN: u32 = 1024;
const SCALE_TILE_ALIGN: u32 = 128;
const BARRIER_BYTES: u32 = 8;
/// Bytes upstream reserves for the barriers of its deepest pipeline.
const BARRIERS: u32 = 16 * 2 * BARRIER_BYTES;
const SCALE_BYTES: u32 = 4;
const OUTPUT_BYTES: u32 = 2;

/// What the two blocks of a cluster load once for both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shared {
    /// Blocks run alone.
    Nothing,
    Input,
    Weight,
}

/// One instantiated kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8BlockTile {
    rows: u32,
    outputs: u32,
    stages: u32,
    output_swizzle: Swizzle,
    shared: Shared,
}

/// Every instantiated tile, in the order of the kernel source. Upstream's cost model picks one of
/// them for each prompt-width product of a dense 27B model.
pub const TILES: [Fp8BlockTile; 5] = [
    Fp8BlockTile::new(256, 128, 3, Swizzle::Bytes128, Shared::Input),
    Fp8BlockTile::new(256, 112, 3, Swizzle::Bytes32, Shared::Input),
    Fp8BlockTile::new(128, 192, 4, Swizzle::Bytes128, Shared::Weight),
    Fp8BlockTile::new(128, 160, 5, Swizzle::Bytes64, Shared::Weight),
    Fp8BlockTile::new(128, 128, 5, Swizzle::Bytes128, Shared::Nothing),
];

/// Device operands of one product `output[rows, outputs] = input[rows, columns] * weight^T`.
#[derive(Clone, Copy, Debug)]
pub struct Fp8BlockOperands {
    /// FP8 `[rows, columns]`.
    pub input: u64,
    /// F32 `[columns / 128, rows]`.
    pub input_scales: u64,
    /// FP8 `[outputs, columns]`.
    pub weight: u64,
    /// F32 `[ceil(outputs / 128), columns / 128]`.
    pub weight_scales: u64,
    /// BF16 `[rows, outputs]`.
    pub output: u64,
    pub rows: u32,
    pub outputs: u32,
    pub columns: u32,
}

impl Fp8BlockTile {
    const fn new(
        rows: u32,
        outputs: u32,
        stages: u32,
        output_swizzle: Swizzle,
        shared: Shared,
    ) -> Self {
        Self {
            rows,
            outputs,
            stages,
            output_swizzle,
            shared,
        }
    }

    /// Input rows and output columns of the tile.
    #[must_use]
    pub const fn extents(self) -> [u32; MATRIX_RANK] {
        [self.rows, self.outputs]
    }

    /// The mangled name of the instantiated upstream template.
    #[must_use]
    pub fn symbol(self) -> String {
        let Self {
            rows,
            outputs,
            stages,
            ..
        } = self;
        let swizzle = self.output_swizzle.bytes();
        let cluster = if self.shared == Shared::Nothing { 1 } else { 2 };
        let shares_input = u8::from(self.shared == Shared::Input);
        format!(
            "_ZN9deep_gemm23sm90_fp8_gemm_1d2d_implILN4cute4UMMA5MajorE0ELj0ELj0ELj0ELj1E\
             Lj{rows}ELj{outputs}ELj{BLOCK}ELj{BLOCK}ELj{BLOCK}ELj{swizzle}ELj{stages}E\
             Lj{LOAD_THREADS}ELj{MATH_THREADS}ELj{cluster}ELb{shares_input}E\
             Lj{FP8_BLOCK_TILE_GRID}ELNS_8GemmTypeE0EN7cutlass10bfloat16_tEEE\
             vPfPijjj14CUtensorMap_stS9_S9_S9_"
        )
    }

    /// Threads of one block.
    #[must_use]
    pub const fn threads(self) -> u32 {
        LOAD_THREADS + MATH_THREADS
    }

    /// Dynamic shared memory of one block for a product over `columns`.
    const fn shared_memory(self, columns: u32) -> u32 {
        let output = (self.rows * self.outputs * OUTPUT_BYTES).next_multiple_of(OUTPUT_TILE_ALIGN);
        // A tile narrower than a scale block can straddle two of them.
        let scale_rows = if BLOCK.is_multiple_of(self.outputs) {
            1
        } else {
            2
        };
        let weight_scales =
            (columns.div_ceil(BLOCK) * SCALE_BYTES * scale_rows).next_multiple_of(BARRIER_BYTES);
        let stage = (self.rows + self.outputs) * BLOCK
            + (self.rows * SCALE_BYTES).next_multiple_of(SCALE_TILE_ALIGN);
        output + BARRIERS + weight_scales + self.stages * stage
    }

    /// Dynamic shared memory of one block for a product of `[rows, outputs, columns]`, or `None` for
    /// a shape the kernel does not compute.
    #[must_use]
    pub fn serves(self, [rows, outputs, columns]: [u32; PRODUCT_RANK]) -> Option<u32> {
        let shaped = rows > 0
            && outputs > 0
            && columns > 0
            && rows.is_multiple_of(SCALE_ROW_BLOCKS)
            && outputs.is_multiple_of(OUTPUT_STEP)
            && columns.is_multiple_of(BLOCK * SCALE_ROW_BLOCKS);
        // The scales of one row of weight blocks must leave room for the pipeline.
        let bytes = shaped.then(|| self.shared_memory(columns))?;
        (bytes <= SM90_SHARED_LIMIT).then_some(bytes)
    }

    /// The copies whose descriptors a launch takes, in the kernel's parameter order.
    #[must_use]
    pub fn copies(self, operands: &Fp8BlockOperands) -> [TensorMap<MATRIX_RANK>; COPIES] {
        let Fp8BlockOperands {
            rows,
            outputs,
            columns,
            ..
        } = *operands;
        let codes = |address, count, tile_rows| TensorMap {
            element: TensorMapElement::Byte,
            address,
            extents: [u64::from(columns), u64::from(count)],
            strides: [1, u64::from(columns)],
            tile: [BLOCK, tile_rows],
            swizzle: Swizzle::Bytes128,
            promotion: L2Promotion::Bytes256,
        };
        let output_bytes = u64::from(OUTPUT_BYTES);
        let scale_bytes = u64::from(SCALE_BYTES);
        [
            codes(operands.input, rows, self.rows),
            codes(operands.weight, outputs, self.outputs),
            TensorMap {
                element: TensorMapElement::Bf16,
                address: operands.output,
                extents: [u64::from(outputs), u64::from(rows)],
                strides: [output_bytes, output_bytes * u64::from(outputs)],
                tile: [self.output_swizzle.bytes() / OUTPUT_BYTES, self.rows],
                swizzle: self.output_swizzle,
                promotion: L2Promotion::Bytes256,
            },
            TensorMap {
                element: TensorMapElement::Float,
                address: operands.input_scales,
                extents: [u64::from(rows), u64::from(columns / BLOCK)],
                strides: [scale_bytes, scale_bytes * u64::from(rows)],
                tile: [self.rows, 1],
                swizzle: Swizzle::None,
                promotion: L2Promotion::Bytes256,
            },
        ]
    }
}
