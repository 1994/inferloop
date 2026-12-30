//! Launch geometry and by-value parameters of the wide-tile FlashAttention-3 paged prefill.
//!
//! `kernels/flash-attention-3` instantiates the vendored kernel templates for 256-column BF16 heads.
//! A launch passes the single parameter struct upstream's host code would build; this module writes
//! those bytes without a C++ host, at the offsets `params.cuh` checks when the kernels compile.
//!
//! The paged kernels load the cache through its page table with one consumer-visible copy per
//! 16 bytes. The gathered ones load whole KV tiles with hardware tensor copies, which need the rows
//! to be contiguous: [`GatherOperands`] describes the launch that puts them so.
use super::catalog::KV_PAGE_TOKENS;
use super::fa3::{
    Fa3Operands, L2Promotion, SWIZZLE_ROW_BYTES, Swizzle, TENSOR_MAP_WORDS, TensorMap,
    TensorMapElement,
};
use std::f32::consts::LOG2_E;

/// `sizeof(Params)`, and where its mainloop, epilogue and schedule members start.
const PARAMS_BYTES: usize = 2560;
const EPILOGUE: usize = 2048;
const SCHEDULE: usize = 2488;
/// Head dimension the kernels are instantiated for.
pub const FA3_WIDE_HEAD_DIM: usize = 256;
/// Packed query rows of one tile.
const TILE_ROWS: u32 = 128;
/// A producer warpgroup and two consumers.
const THREADS: u32 = 384;
/// `sizeof(SharedStorage)` with the 80-column causal tile and the 64-column windowed one.
const CAUSAL_SHARED: u32 = 232_448;
const WINDOWED_SHARED: u32 = 199_680;
/// KV columns of the causal tile and of the windowed one, which one tensor copy loads.
const CAUSAL_TILE_KEYS: u32 = 80;
const WINDOWED_TILE_KEYS: u32 = 64;
/// Dimensions of upstream's `(column, row, head, batch)` cache tensors.
const CACHE_RANK: usize = 4;
/// Threads of one gathering block.
const GATHER_THREADS: u32 = 256;
/// Gathering blocks resident on one multiprocessor.
const GATHER_BLOCKS_PER_SM: u32 = 8;
/// Bits below the reciprocal upstream's `FastDivmod` keeps, and the word its product drops.
const RECIPROCAL_BITS: u32 = 31;
const WORD_BITS: u32 = 32;

/// Offsets of the mainloop fields a launch fills.
mod load {
    pub const QUERY: usize = 0;
    pub const QUERY_STRIDES: usize = 24;
    pub const PACKED_QUERY_SHAPE: usize = 48;
    pub const PACKED_QUERY_STRIDES: usize = 72;
    pub const KEYS: usize = 104;
    pub const KEY_STRIDES: usize = 128;
    pub const VALUES: usize = 152;
    pub const VALUE_STRIDES: usize = 168;
    pub const APPENDED_KEY_SHAPE: usize = 200;
    pub const PACKED_VALUE_QUERY_SHAPE: usize = 304;
    pub const PAGES: usize = 408;
    pub const DIVISORS: usize = 432;
    pub const KEY_COPY: usize = 768;
    pub const VALUE_COPY: usize = 1024;
    pub const SCORE_SCALE: usize = 1800;
    pub const WINDOW: usize = 1884;
    pub const SPLITS: usize = 1904;
    pub const USED_ROWS: usize = 1944;
}

/// Offsets of the epilogue fields a launch fills, from [`EPILOGUE`].
mod store {
    pub const OUTPUT: usize = 0;
    pub const OUTPUT_STRIDES: usize = 32;
    pub const PACKED_OUTPUT_SHAPE: usize = 64;
    pub const PACKED_OUTPUT_STRIDES: usize = 88;
    pub const LSE: usize = 208;
    pub const PACKED_LSE_SHAPE: usize = 240;
    pub const PACKED_LSE_STRIDES: usize = 264;
    pub const GROUP_DIVISOR: usize = 360;
    pub const USED_ROWS: usize = 392;
}

/// How a kernel reads the cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheRows {
    /// In place, each row through the page table.
    Paged,
    /// From contiguous rows, `[kv_heads][capacity][dim]` in logical order.
    Gathered,
}

/// One of the instantiated kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fa3WideKernel {
    windowed: bool,
    rows: CacheRows,
}

/// Device operands of the launch that gathers the rows an attention launch reads.
#[derive(Clone, Copy, Debug)]
pub struct GatherOperands {
    /// Rows each KV head stores in the paged cache.
    pub source_capacity: u32,
    /// Rows each KV head holds in the gathered one.
    pub capacity: u32,
    pub kv_heads: u32,
}

impl GatherOperands {
    pub const SYMBOL: &'static str = "infer_fa3_gather_kv_bf16_256";
    pub const THREADS: u32 = GATHER_THREADS;

    /// Blocks of a persistent grid over `multiprocessors`: each walks its share of the pages.
    #[must_use]
    pub fn grid(self, multiprocessors: u32) -> u32 {
        self.capacity
            .div_ceil(PAGE)
            .saturating_mul(self.kv_heads)
            .min(multiprocessors.saturating_mul(GATHER_BLOCKS_PER_SM))
            .max(1)
    }
}

impl Fa3WideKernel {
    /// The causal kernel, or the one that also bounds how far left a query attends.
    #[must_use]
    pub const fn new(windowed: bool, rows: CacheRows) -> Self {
        Self { windowed, rows }
    }

    #[must_use]
    pub const fn symbol(self) -> &'static str {
        match (self.rows, self.windowed) {
            (CacheRows::Paged, false) => "infer_fa3_wide_bf16_256_causal",
            (CacheRows::Paged, true) => "infer_fa3_wide_bf16_256_window",
            (CacheRows::Gathered, false) => "infer_fa3_gathered_bf16_256_causal",
            (CacheRows::Gathered, true) => "infer_fa3_gathered_bf16_256_window",
        }
    }

    /// Dynamic shared memory of one block.
    #[must_use]
    pub const fn shared_memory(self) -> u32 {
        if self.windowed {
            WINDOWED_SHARED
        } else {
            CAUSAL_SHARED
        }
    }

    /// Threads of one block.
    #[must_use]
    pub const fn threads(self) -> u32 {
        THREADS
    }

    /// Blocks of a persistent grid over `multiprocessors`: each walks its share of the tiles, which
    /// hold the rows of every query head one KV head serves.
    #[must_use]
    pub fn grid(self, multiprocessors: u32, operands: &Fa3Operands) -> u32 {
        operands
            .lanes
            .saturating_mul(group(operands))
            .div_ceil(TILE_ROWS)
            .saturating_mul(operands.kv_heads)
            .min(multiprocessors)
            .max(1)
    }

    /// The key and value copies whose descriptors [`Self::parameters`] takes, or `None` for a
    /// kernel that reads pages.
    #[must_use]
    pub fn cache_maps(self, operands: &Fa3Operands) -> Option<[TensorMap<CACHE_RANK>; 2]> {
        if self.rows == CacheRows::Paged {
            return None;
        }
        let element = size_of::<u16>() as u64;
        let row_bytes = u64::from(DIM) * element;
        let head_bytes = row_bytes * u64::from(operands.capacity);
        let tile_keys = if self.windowed {
            WINDOWED_TILE_KEYS
        } else {
            CAUSAL_TILE_KEYS
        };
        Some([operands.keys, operands.values].map(|address| TensorMap {
            element: TensorMapElement::Bf16,
            address,
            extents: [
                u64::from(DIM),
                u64::from(operands.capacity),
                u64::from(operands.kv_heads),
                1,
            ],
            strides: [
                element,
                row_bytes,
                head_bytes,
                head_bytes * u64::from(operands.kv_heads),
            ],
            tile: [SWIZZLE_COLUMNS, tile_keys, 1, 1],
            swizzle: Swizzle::Bytes128,
            promotion: L2Promotion::Bytes128,
        }))
    }

    /// The parameter struct. `operands.lse` must address `lanes * heads` F32 values: these kernels
    /// always store the base-e log-sum-exp, one query head after another. `copies` holds the
    /// encoded [`Self::cache_maps`]; without them a gathered kernel must not be launched, and
    /// `operands.pages` is not read when they are given.
    #[must_use]
    pub fn parameters(
        self,
        operands: &Fa3Operands,
        copies: Option<&[[u64; TENSOR_MAP_WORDS]; 2]>,
    ) -> Vec<u8> {
        let group = group(operands);
        let mut params = Params(vec![0; PARAMS_BYTES]);
        if let Some([keys, values]) = copies {
            params.at(load::KEY_COPY).u64s(keys);
            params.at(load::VALUE_COPY).u64s(values);
        }
        self.mainloop(&mut params, operands, group);
        epilogue(&mut params, operands, group);
        params
            .at(SCHEDULE)
            .u64(operands.used)
            .u32(operands.kv_heads)
            .u32(group);
        params.0
    }

    fn mainloop(self, params: &mut Params, operands: &Fa3Operands, group: u32) {
        let dim = u64::from(DIM);
        let (lanes, heads, kv_heads) = (operands.lanes, operands.heads, operands.kv_heads);
        let head_stride = dim * u64::from(operands.capacity);
        // Upstream's cache tensors are batches of rows: pages of one cache, or one whole cache.
        let (rows, batches, batch_stride) = match self.rows {
            CacheRows::Paged => (PAGE, operands.capacity / PAGE, dim * u64::from(PAGE)),
            CacheRows::Gathered => (operands.capacity, 1, 0),
        };
        let packed = [group, lanes, DIM, kv_heads, 1];

        // Queries `[lanes][heads][dim]`, then the same rows with the heads of a group packed.
        params
            .at(load::QUERY)
            .u64(operands.query)
            .u32s(&[lanes, DIM, heads, 1]);
        params
            .at(load::QUERY_STRIDES)
            .u64s(&[dim * u64::from(heads), dim]);
        params.at(load::PACKED_QUERY_SHAPE).u32s(&packed);
        params.at(load::PACKED_QUERY_STRIDES).u64s(&[
            dim,
            dim * u64::from(heads),
            dim * u64::from(group),
        ]);
        // Keys and values: row, head and batch strides.
        params
            .at(load::KEYS)
            .u64(operands.keys)
            .u32s(&[rows, DIM, kv_heads, batches]);
        params
            .at(load::KEY_STRIDES)
            .u64s(&[dim, head_stride, batch_stride]);
        params.at(load::VALUES).u64(operands.values).u32(DIM);
        params
            .at(load::VALUE_STRIDES)
            .u64s(&[dim, head_stride, batch_stride]);
        // Extents of the appended keys and of the separate value queries, which upstream fills even
        // for kernels that take neither.
        params
            .at(load::APPENDED_KEY_SHAPE)
            .u32s(&[0, DIM, kv_heads, 1]);
        params.at(load::PACKED_VALUE_QUERY_SHAPE).u32s(&packed);
        // One page table, and the rows of a page or one where there is no table.
        let page_rows = match self.rows {
            CacheRows::Paged => {
                params
                    .at(load::PAGES)
                    .u64(operands.pages)
                    .u32s(&[1, batches]);
                PAGE
            }
            CacheRows::Gathered => 1,
        };
        params
            .at(load::DIVISORS)
            .divisor(page_rows)
            .divisor(1)
            .divisor(group);
        params.at(load::SCORE_SCALE).f32(operands.sm_scale * LOG2_E);
        let (left, right) = if self.windowed {
            (operands.window_left, 0)
        } else {
            (-1, -1)
        };
        params.at(load::WINDOW).i32(left).i32(right);
        params.at(load::SPLITS).u32(1);
        let kv_rows = operands.used + size_of::<i32>() as u64;
        params.at(load::USED_ROWS).u64s(&[operands.used, kv_rows]);
    }
}

fn epilogue(params: &mut Params, operands: &Fa3Operands, group: u32) {
    let dim = u64::from(DIM);
    let (lanes, heads, kv_heads) = (operands.lanes, operands.heads, operands.kv_heads);
    let row_stride = dim * u64::from(heads);
    params
        .at(EPILOGUE + store::OUTPUT)
        .u64(operands.output)
        .u32s(&[lanes, DIM, heads, 1, 1]);
    params
        .at(EPILOGUE + store::OUTPUT_STRIDES)
        .u64s(&[row_stride, dim]);
    params
        .at(EPILOGUE + store::PACKED_OUTPUT_SHAPE)
        .u32s(&[group, lanes, DIM, kv_heads, 1, 1]);
    params.at(EPILOGUE + store::PACKED_OUTPUT_STRIDES).u64s(&[
        dim,
        row_stride,
        dim * u64::from(group),
    ]);
    params
        .at(EPILOGUE + store::LSE)
        .u64s(&[operands.lse, u64::from(lanes)]);
    params
        .at(EPILOGUE + store::PACKED_LSE_SHAPE)
        .u32s(&[group, lanes, kv_heads, 1, 1]);
    params
        .at(EPILOGUE + store::PACKED_LSE_STRIDES)
        .u64s(&[u64::from(lanes), u64::from(lanes) * u64::from(group)]);
    params.at(EPILOGUE + store::GROUP_DIVISOR).divisor(group);
    params.at(EPILOGUE + store::USED_ROWS).u64(operands.used);
}

/// Query heads one KV head serves.
fn group(operands: &Fa3Operands) -> u32 {
    operands.heads / operands.kv_heads.max(1)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "both constants are far below the 32-bit fields upstream stores them in"
)]
const DIM: u32 = FA3_WIDE_HEAD_DIM as u32;
#[expect(
    clippy::cast_possible_truncation,
    reason = "both constants are far below the 32-bit fields upstream stores them in"
)]
const PAGE: u32 = KV_PAGE_TOKENS as u32;

#[expect(
    clippy::cast_possible_truncation,
    reason = "a swizzled row holds 64 elements"
)]
const SWIZZLE_COLUMNS: u32 = (SWIZZLE_ROW_BYTES / size_of::<u16>()) as u32;

/// The zeroed parameter struct, written at upstream's member offsets.
struct Params(Vec<u8>);

impl Params {
    fn at(&mut self, offset: usize) -> Cursor<'_> {
        Cursor {
            bytes: &mut self.0,
            offset,
        }
    }
}

/// Writes consecutive packed fields.
struct Cursor<'a> {
    bytes: &'a mut [u8],
    offset: usize,
}

impl Cursor<'_> {
    fn field<const N: usize>(mut self, bytes: [u8; N]) -> Self {
        self.bytes[self.offset..self.offset + N].copy_from_slice(&bytes);
        self.offset += N;
        self
    }

    fn u64(self, value: u64) -> Self {
        self.field(value.to_ne_bytes())
    }

    fn u32(self, value: u32) -> Self {
        self.field(value.to_ne_bytes())
    }

    fn i32(self, value: i32) -> Self {
        self.field(value.to_ne_bytes())
    }

    fn f32(self, value: f32) -> Self {
        self.field(value.to_ne_bytes())
    }

    fn u64s(self, values: &[u64]) -> Self {
        values.iter().fold(self, |cursor, value| cursor.u64(*value))
    }

    fn u32s(self, values: &[u32]) -> Self {
        values.iter().fold(self, |cursor, value| cursor.u32(*value))
    }

    /// `cutlass::FastDivmod`: the divisor, its rounded-up reciprocal and the shift after the high
    /// product. One is stored without either.
    fn divisor(self, divisor: u32) -> Self {
        let cursor = self.u32(divisor);
        if divisor <= 1 {
            return cursor.u32(0).u32(0);
        }
        let power = RECIPROCAL_BITS + divisor.next_power_of_two().trailing_zeros();
        let reciprocal = (1_u64 << power).div_ceil(u64::from(divisor));
        cursor
            .u32(u32::try_from(reciprocal).unwrap_or(u32::MAX))
            .u32(power - WORD_BITS)
    }
}
