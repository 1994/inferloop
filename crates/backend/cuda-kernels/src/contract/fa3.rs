//! Launch geometry and by-value parameters of the vendored FlashAttention-3 paged prefill.
//!
//! `kernels/flashinfer-fa3` instantiates upstream's kernel templates unmodified, so a launch
//! passes the three parameter structs upstream's host code would build. This module writes those
//! bytes without a C++ host: field order and padding follow the upstream structs, whose sizes and
//! offsets `params.cuh` checks when the kernels compile.
use super::catalog::KV_PAGE_TOKENS;

/// 64-bit words of the driver's opaque tensor-map descriptor.
pub const TENSOR_MAP_WORDS: usize = 16;
/// Dimensions of a head-interleaved `[head][row][column]` tensor.
const QUERY_RANK: usize = 3;
/// Alignment of upstream's load parameters, which start their descriptor on a fresh boundary.
const DESCRIPTOR_ALIGN: usize = 128;
/// Bytes of upstream's `TMA_Q`: the descriptor plus its stateless coordinate strides, aligned.
const TILED_COPY_BYTES: usize = 2 * DESCRIPTOR_ALIGN;
/// Bytes of a swizzled shared-memory row, and so of one tensor-map copy.
pub const SWIZZLE_ROW_BYTES: usize = 128;
/// Bytes of the load, store and schedule structs.
const LOAD_BYTES: usize = 512;
const STORE_BYTES: usize = 64;
const SCHEDULE_BYTES: usize = 16;
/// Head dimensions with instantiated kernels.
const DIM_64: usize = 64;
const DIM_128: usize = 128;
const DIM_256: usize = 256;
/// Query rows of one tile, from upstream's paged dispatch: three consumer warpgroups at 64
/// columns, two above.
const NARROW_TILE_ROWS: u32 = 3 * WARPGROUP_ROWS;
const WIDE_TILE_ROWS: u32 = 2 * WARPGROUP_ROWS;
/// `sizeof(SharedStorage)` of each kernel, which `params.cuh` checks.
const BF16_64_SHARED: u32 = 73_808;
const BF16_128_SHARED: u32 = 131_152;
const BF16_256_SHARED: u32 = 163_920;
const FP8_128_SHARED: u32 = 114_800;
const FP8_256_SHARED: u32 = 163_952;
/// By-value structs a launch takes: load, store and schedule.
const LAUNCH_STRUCTS: usize = 3;
/// Threads of one warpgroup, and query rows each consumer warpgroup attends.
const WARPGROUP_THREADS: u32 = 128;
const WARPGROUP_ROWS: u32 = 64;
const SYMBOL_TAIL: &str = "EEvNT_6ParamsENT0_6ParamsENT4_6ParamsE";

/// Element a tensor map copies, by what the driver calls it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorMapElement {
    /// `CU_TENSOR_MAP_DATA_TYPE_UINT8`.
    Byte,
    /// `CU_TENSOR_MAP_DATA_TYPE_BFLOAT16`.
    Bf16,
    /// `CU_TENSOR_MAP_DATA_TYPE_FLOAT32`.
    Float,
}

/// Bytes of the rows each swizzle pattern permutes.
const SWIZZLE_32: u32 = 32;
const SWIZZLE_64: u32 = 64;
const SWIZZLE_128: u32 = 128;

/// How a hardware copy spreads each row of its box over the banks of shared memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Swizzle {
    /// Rows as they are.
    None,
    Bytes32,
    Bytes64,
    Bytes128,
}

impl Swizzle {
    /// Bytes of the rows the pattern permutes, zero for none.
    #[must_use]
    pub const fn bytes(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Bytes32 => SWIZZLE_32,
            Self::Bytes64 => SWIZZLE_64,
            Self::Bytes128 => SWIZZLE_128,
        }
    }
}

/// Granularity at which the second-level cache fetches what a hardware copy reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L2Promotion {
    Bytes128,
    Bytes256,
}

/// A device tensor and the box one hardware copy moves between it and shared memory.
///
/// Dimensions run from the contiguous one outwards, and a kernel copies by coordinates of the rank
/// it was compiled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorMap<const RANK: usize> {
    pub element: TensorMapElement,
    pub address: u64,
    pub extents: [u64; RANK],
    /// Bytes between neighbours in each dimension; the first is one element.
    pub strides: [u64; RANK],
    pub tile: [u32; RANK],
    pub swizzle: Swizzle,
    pub promotion: L2Promotion,
}

/// Arithmetic one FA3 kernel attends in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fa3Precision {
    /// BF16 queries, cache and output.
    Bf16,
    /// FP8 E4M3 queries and cache, BF16 output still divided by the value scale.
    Fp8,
}

/// One instantiated FA3 kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fa3Kernel {
    precision: Fa3Precision,
    head_dim: usize,
    windowed: bool,
    tile_rows: u32,
    shared_memory: u32,
}

/// Device operands of one FA3 launch.
#[derive(Clone, Copy, Debug)]
pub struct Fa3Operands {
    /// `[lanes][heads][head_dim]` queries.
    pub query: u64,
    /// Key and value caches: `[kv_heads][capacity][head_dim]` in pages of [`KV_PAGE_TOKENS`] rows.
    pub keys: u64,
    pub values: u64,
    /// `i32` physical page of each logical page.
    pub pages: u64,
    /// `[lanes][heads][head_dim]` BF16 output.
    pub output: u64,
    /// `[lanes][heads]` F32 log-sum-exp, or 0 to skip it.
    pub lse: u64,
    /// `[query rows, KV rows]` in use, two `i32` the kernel reads at replay.
    pub used: u64,
    pub lanes: u32,
    pub heads: u32,
    pub kv_heads: u32,
    /// Rows each KV head stores, a whole number of pages.
    pub capacity: u32,
    /// Rows left of its own a query attends in a windowed kernel.
    pub window_left: i32,
    pub sm_scale: f32,
}

impl Fa3Kernel {
    /// The kernel for `head_dim`, or `None` where none is instantiated.
    #[must_use]
    pub const fn new(precision: Fa3Precision, head_dim: usize, windowed: bool) -> Option<Self> {
        let (tile_rows, shared_memory) = match (precision, head_dim) {
            (Fa3Precision::Bf16, DIM_64) => (NARROW_TILE_ROWS, BF16_64_SHARED),
            (Fa3Precision::Bf16, DIM_128) => (WIDE_TILE_ROWS, BF16_128_SHARED),
            (Fa3Precision::Bf16, DIM_256) => (WIDE_TILE_ROWS, BF16_256_SHARED),
            (Fa3Precision::Fp8, DIM_128) => (WIDE_TILE_ROWS, FP8_128_SHARED),
            (Fa3Precision::Fp8, DIM_256) => (WIDE_TILE_ROWS, FP8_256_SHARED),
            _ => return None,
        };
        Some(Self {
            precision,
            head_dim,
            windowed,
            tile_rows,
            shared_memory,
        })
    }

    /// Dynamic shared memory of one block.
    #[must_use]
    pub const fn shared_memory(self) -> u32 {
        self.shared_memory
    }

    /// Threads of one block: a producer warpgroup and one consumer per 64 query rows.
    #[must_use]
    pub const fn threads(self) -> u32 {
        (self.tile_rows / WARPGROUP_ROWS + 1) * WARPGROUP_THREADS
    }

    /// Blocks of a persistent grid over `multiprocessors`: each walks its share of the tiles.
    #[must_use]
    pub fn grid(self, multiprocessors: u32, lanes: u32, heads: u32) -> u32 {
        lanes
            .div_ceil(self.tile_rows)
            .saturating_mul(heads)
            .min(multiprocessors)
            .max(1)
    }

    /// The mangled name of the instantiated upstream template.
    #[must_use]
    pub fn symbol(self) -> String {
        let (kernel, set, scoring) = match self.precision {
            Fa3Precision::Bf16 => ("24PrefillWithKVCacheKernel", String::new(), "Lb0E"),
            Fa3Precision::Fp8 => ("27FP8PrefillWithKVCacheKernel", "8".to_owned(), ""),
        };
        let name = |role: &str| {
            let name = format!("{role}{set}{}", self.head_dim);
            format!("{}{name}", name.len())
        };
        format!(
            "_ZN10flashinfer{kernel}IN9infer_fa3{}ENS1_{}ENS1_{}ELb{}ELb1ENS1_{}E{scoring}{SYMBOL_TAIL}",
            name("Load"),
            name("Store"),
            name("Traits"),
            u8::from(self.windowed),
            name("Tiles"),
        )
    }

    const fn element(self) -> (TensorMapElement, usize) {
        match self.precision {
            Fa3Precision::Bf16 => (TensorMapElement::Bf16, size_of::<u16>()),
            Fa3Precision::Fp8 => (TensorMapElement::Byte, size_of::<u8>()),
        }
    }

    /// The query copy whose descriptor [`Self::parameters`] takes.
    #[must_use]
    pub fn query_map(self, operands: &Fa3Operands) -> TensorMap<QUERY_RANK> {
        let (element, bytes) = self.element();
        let head_bytes = widen(self.head_dim * bytes);
        TensorMap {
            element,
            address: operands.query,
            extents: [
                widen(self.head_dim),
                u64::from(operands.lanes),
                u64::from(operands.heads),
            ],
            strides: [
                widen(bytes),
                head_bytes * u64::from(operands.heads),
                head_bytes,
            ],
            tile: [narrow(SWIZZLE_ROW_BYTES / bytes), self.tile_rows, 1],
            swizzle: Swizzle::Bytes128,
            promotion: L2Promotion::Bytes128,
        }
    }

    /// The load, store and schedule structs, in the kernel's parameter order.
    #[must_use]
    pub fn parameters(
        self,
        operands: &Fa3Operands,
        descriptor: &[u64; TENSOR_MAP_WORDS],
    ) -> [Vec<u8>; LAUNCH_STRUCTS] {
        let dim = widen(self.head_dim);
        let head_stride = dim * u64::from(operands.capacity);
        let page_stride = dim * widen(KV_PAGE_TOKENS);
        let query = Rows::interleaved(operands.lanes, self.head_dim, operands.heads);
        let mut load = Struct::with_capacity(LOAD_BYTES);
        load.rows(&query);
        if self.precision == Fa3Precision::Bf16 {
            let cache = Rows::per_head(operands.capacity, self.head_dim, operands.kv_heads);
            load.rows(&cache).rows(&cache);
        }
        load.align(DESCRIPTOR_ALIGN);
        for word in descriptor {
            load.u64(*word);
        }
        load.zeros(TILED_COPY_BYTES - size_of_val(descriptor));
        match self.precision {
            Fa3Precision::Bf16 => load
                .u64(operands.keys)
                .u64(operands.values)
                .u64(operands.pages)
                .i32(operands.window_left)
                .u64(page_stride)
                .u64(page_stride)
                .page_division(),
            Fa3Precision::Fp8 => load
                .u64(operands.keys)
                .u64(dim)
                .u64(head_stride)
                .u64(page_stride)
                .u64(operands.values)
                .u64(dim)
                .u64(head_stride)
                .u64(page_stride)
                .u64(operands.pages)
                .page_division()
                .i32(operands.window_left),
        }
        .f32(operands.sm_scale)
        .align(DESCRIPTOR_ALIGN);

        let mut store = Struct::with_capacity(STORE_BYTES);
        store
            .u64(operands.output)
            .rows(&query)
            .u64(operands.lse)
            .u32(operands.heads)
            .u32(operands.lanes)
            .u64(u64::from(operands.heads));

        let mut schedule = Struct::with_capacity(SCHEDULE_BYTES);
        schedule
            .u64(operands.used)
            .u32(operands.heads)
            .u32(operands.heads / operands.kv_heads.max(1));
        [load.0, store.0, schedule.0]
    }
}

fn widen(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn narrow(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// Upstream's `(row, column, head)` layout: extents, then the row and head strides.
struct Rows {
    count: u32,
    head_dim: u32,
    heads: u32,
    row_stride: u64,
    head_stride: u64,
}

impl Rows {
    /// `[rows][heads][head_dim]`.
    fn interleaved(rows: u32, head_dim: usize, heads: u32) -> Self {
        Self {
            count: rows,
            head_dim: narrow(head_dim),
            heads,
            row_stride: widen(head_dim) * u64::from(heads),
            head_stride: widen(head_dim),
        }
    }

    /// `[heads][rows][head_dim]`.
    fn per_head(rows: u32, head_dim: usize, heads: u32) -> Self {
        Self {
            count: rows,
            head_dim: narrow(head_dim),
            heads,
            row_stride: widen(head_dim),
            head_stride: widen(head_dim) * u64::from(rows),
        }
    }
}

/// A C struct written field by field, each at its natural alignment.
struct Struct(Vec<u8>);

impl Struct {
    fn with_capacity(bytes: usize) -> Self {
        Self(Vec::with_capacity(bytes))
    }

    fn align(&mut self, alignment: usize) -> &mut Self {
        self.0.resize(self.0.len().next_multiple_of(alignment), 0);
        self
    }

    fn zeros(&mut self, bytes: usize) -> &mut Self {
        self.0.resize(self.0.len() + bytes, 0);
        self
    }

    fn field<const N: usize>(&mut self, bytes: [u8; N]) -> &mut Self {
        self.align(N).0.extend_from_slice(&bytes);
        self
    }

    fn u64(&mut self, value: u64) -> &mut Self {
        self.field(value.to_ne_bytes())
    }

    fn u32(&mut self, value: u32) -> &mut Self {
        self.field(value.to_ne_bytes())
    }

    fn i32(&mut self, value: i32) -> &mut Self {
        self.field(value.to_ne_bytes())
    }

    fn f32(&mut self, value: f32) -> &mut Self {
        self.field(value.to_ne_bytes())
    }

    fn rows(&mut self, layout: &Rows) -> &mut Self {
        self.u32(layout.count)
            .u32(layout.head_dim)
            .u32(layout.heads)
            .u64(layout.row_stride)
            .u64(layout.head_stride)
    }

    /// `flashinfer::uint_fastdiv` of the page size: divisor, shift, and its power-of-two flag.
    fn page_division(&mut self) -> &mut Self {
        self.u32(narrow(KV_PAGE_TOKENS))
            .u32(KV_PAGE_TOKENS.trailing_zeros())
            .u32(u32::from(KV_PAGE_TOKENS.is_power_of_two()))
    }
}
