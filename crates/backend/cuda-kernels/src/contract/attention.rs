//! The attention family: KV append and decode, whatever the cache's element type.
//!
//! A family method takes one launch's buffers and a plan, so a kernel's rank, grid and generics
//! stay beside its source. Launches that only make sense together, a split decode's partial and
//! merge, are one method.
use super::buffer::{Bf16, Buffer, F16, Fp8, NvFp4Kv, Owner};
use super::recording::Recording;
use infer_core::Result;
use infer_ir::KvCacheEncoding;

/// Padded query rows of one lane's split partials.
pub const GROUPED_ROWS: usize = 16;
/// Query rows of the stacked three-lane tile: three lanes plus one padding lane.
pub const STACKED_ROWS: usize = 32;
/// Rows each verification lane owns in the stacked query tile.
pub const STACKED_LANE_ROWS: usize = 8;
/// Most partitions a single-sequence split decode divides the context into.
pub const SPLIT_MAX_PARTS: usize = 16;
/// Most partitions a grouped decode or verification divides the context into, independent of
/// the device so scratch never depends on the multiprocessor count.
pub const MAX_GROUPED_PARTS: usize = 64;
/// Most partitions a stacked tensor-core launch divides a sequence's context into: the merge
/// kernel's shared weight table (`MERGE_PARTS_SMEM`) holds this many partials per row.
pub const MAX_STACKED_PARTS: usize = 128;
/// Reduction values per partial row beside its numerator: the running maximum and sum.
pub const PARTIAL_SCALARS: usize = 2;
/// Lanes of one verification step sharing a grouped launch.
pub const VERIFY_LANES: usize = 3;
/// Fields of a dense attention tile choice: query rows, key rows, pipelining.
pub const DENSE_TILES: usize = 3;
/// Page tables one pooled control block packs.
pub const POOLED_TABLES: usize = 4;

/// Keys and values of one attention state.
#[derive(Clone, Copy, Debug)]
pub enum KvBuffers<'a> {
    /// Unquantized cache.
    F32 {
        keys: Buffer<'a, f32>,
        values: Buffer<'a, f32>,
    },
    /// FP8 cache, whose reads rescale through the cache's scales.
    Fp8 {
        keys: Buffer<'a, Fp8>,
        values: Buffer<'a, Fp8>,
    },
    /// Half-precision cache, written directly and read through unit scales.
    F16 {
        keys: Buffer<'a, F16>,
        values: Buffer<'a, F16>,
    },
    /// Brain-floating-point cache, written directly and read through unit scales.
    Bf16 {
        keys: Buffer<'a, Bf16>,
        values: Buffer<'a, Bf16>,
    },
    /// NVFP4 cache of packed rows (see [`NvFp4Kv`]); the scales are the per-tensor global
    /// scales its block scales multiply.
    NvFp4 {
        keys: Buffer<'a, NvFp4Kv>,
        values: Buffer<'a, NvFp4Kv>,
    },
}

impl<'a> KvBuffers<'a> {
    /// Elements of the key and the value buffer.
    #[must_use]
    pub const fn lens(&self) -> [usize; 2] {
        match self {
            Self::F32 { keys, values } => [keys.len(), values.len()],
            Self::Fp8 { keys, values } => [keys.len(), values.len()],
            Self::F16 { keys, values } => [keys.len(), values.len()],
            Self::Bf16 { keys, values } => [keys.len(), values.len()],
            Self::NvFp4 { keys, values } => [keys.len(), values.len()],
        }
    }

    /// Device addresses of the key and the value buffer.
    #[must_use]
    pub const fn addresses(&self) -> [u64; 2] {
        match self {
            Self::F32 { keys, values } => [keys.address(), values.address()],
            Self::Fp8 { keys, values } => [keys.address(), values.address()],
            Self::F16 { keys, values } => [keys.address(), values.address()],
            Self::Bf16 { keys, values } => [keys.address(), values.address()],
            Self::NvFp4 { keys, values } => [keys.address(), values.address()],
        }
    }

    /// What keeps the key and the value memory alive, when the buffers know.
    #[must_use]
    pub const fn owners(&self) -> [Option<&'a Owner>; 2] {
        match self {
            Self::F32 { keys, values } => [keys.owner(), values.owner()],
            Self::Fp8 { keys, values } => [keys.owner(), values.owner()],
            Self::F16 { keys, values } => [keys.owner(), values.owner()],
            Self::Bf16 { keys, values } => [keys.owner(), values.owner()],
            Self::NvFp4 { keys, values } => [keys.owner(), values.owner()],
        }
    }

    /// The storage encoding these buffers hold.
    #[must_use]
    pub const fn encoding(&self) -> KvCacheEncoding {
        match self {
            Self::F32 { .. } => KvCacheEncoding::F32,
            Self::Fp8 { .. } => KvCacheEncoding::Fp8E4m3,
            Self::F16 { .. } => KvCacheEncoding::F16,
            Self::Bf16 { .. } => KvCacheEncoding::Bf16,
            Self::NvFp4 { .. } => KvCacheEncoding::NvFp4,
        }
    }
}

/// Element types an attention cache can hold.
pub trait KvElement: Sized {
    /// The storage encoding a cache of this element holds.
    const ENCODING: KvCacheEncoding;

    /// Name a typed key and value pair.
    fn kv<'a>(keys: Buffer<'a, Self>, values: Buffer<'a, Self>) -> KvBuffers<'a>;
}

impl KvElement for f32 {
    const ENCODING: KvCacheEncoding = KvCacheEncoding::F32;

    fn kv<'a>(keys: Buffer<'a, Self>, values: Buffer<'a, Self>) -> KvBuffers<'a> {
        KvBuffers::F32 { keys, values }
    }
}

impl KvElement for Fp8 {
    const ENCODING: KvCacheEncoding = KvCacheEncoding::Fp8E4m3;

    fn kv<'a>(keys: Buffer<'a, Self>, values: Buffer<'a, Self>) -> KvBuffers<'a> {
        KvBuffers::Fp8 { keys, values }
    }
}

impl KvElement for F16 {
    const ENCODING: KvCacheEncoding = KvCacheEncoding::F16;

    fn kv<'a>(keys: Buffer<'a, Self>, values: Buffer<'a, Self>) -> KvBuffers<'a> {
        KvBuffers::F16 { keys, values }
    }
}

impl KvElement for Bf16 {
    const ENCODING: KvCacheEncoding = KvCacheEncoding::Bf16;

    fn kv<'a>(keys: Buffer<'a, Self>, values: Buffer<'a, Self>) -> KvBuffers<'a> {
        KvBuffers::Bf16 { keys, values }
    }
}

impl KvElement for NvFp4Kv {
    const ENCODING: KvCacheEncoding = KvCacheEncoding::NvFp4;

    fn kv<'a>(keys: Buffer<'a, Self>, values: Buffer<'a, Self>) -> KvBuffers<'a> {
        KvBuffers::NvFp4 { keys, values }
    }
}

/// Buffer elements that store one row of `dim` values in `encoding`, when the row holds a
/// whole number of its storage units.
#[must_use]
pub const fn kv_row_len(encoding: KvCacheEncoding, dim: usize) -> Option<usize> {
    let unit = encoding.storage_unit();
    // Scalar encodings count elements; a packed encoding's buffer counts bytes.
    if unit.elements() == 1 {
        Some(dim)
    } else {
        unit.bytes_of(dim)
    }
}

/// One KV pair and how a launch addresses it: `[groups, rows, dim]`, rows following from its size.
#[derive(Clone, Copy, Debug)]
pub struct KvCache<'a> {
    pub buffers: KvBuffers<'a>,
    pub groups: usize,
    pub dim: usize,
    pub scales: [f32; 2],
}

impl KvCache<'_> {
    /// Rows of the `[groups, rows, dim]` layout, when keys and values both hold whole rows of it.
    #[must_use]
    pub fn rows(&self) -> Option<usize> {
        let row = kv_row_len(self.buffers.encoding(), self.dim)
            .and_then(|row| self.groups.checked_mul(row))
            .filter(|&row| row > 0)?;
        let [keys, values] = self.buffers.lens();
        (keys == values && keys.is_multiple_of(row)).then_some(keys / row)
    }
}

/// One launch's cache writes.
#[derive(Clone, Copy, Debug)]
pub struct AppendBuffers<'a> {
    pub cache: KvCache<'a>,
    pub keys: Buffer<'a, f32>,
    pub values: Buffer<'a, f32>,
    pub metadata: Buffer<'a, i32>,
    pub table: Buffer<'a, i32>,
}

/// BF16 activation keys/values to append into a cache.
#[derive(Clone, Copy, Debug)]
pub struct AppendBf16Buffers<'a> {
    pub cache: KvCache<'a>,
    pub keys: Buffer<'a, Bf16>,
    pub values: Buffer<'a, Bf16>,
    pub metadata: Buffer<'a, i32>,
    pub table: Buffer<'a, i32>,
}

/// One launch's cache read.
#[derive(Clone, Copy, Debug)]
pub struct DecodeBuffers<'a> {
    pub output: Buffer<'a, f32>,
    pub query: Buffer<'a, f32>,
    pub cache: KvCache<'a>,
    pub metadata: Buffer<'a, i32>,
    pub table: Buffer<'a, i32>,
}

/// One launch's cache read with BF16 query/output.
#[derive(Clone, Copy, Debug)]
pub struct DecodeBf16Buffers<'a> {
    pub output: Buffer<'a, Bf16>,
    pub query: Buffer<'a, Bf16>,
    pub cache: KvCache<'a>,
    pub metadata: Buffer<'a, i32>,
    pub table: Buffer<'a, i32>,
}

/// Scratch a split decode's partial writes and its merge reads.
#[derive(Clone, Copy, Debug)]
pub struct Partials<'a> {
    pub numerator: Buffer<'a, f32>,
    pub maxima: Buffer<'a, f32>,
    pub sums: Buffer<'a, f32>,
}

/// The three candidates of one verification step over one cache.
#[derive(Clone, Copy, Debug)]
pub struct VerifyDecodeBuffers<'a> {
    pub outputs: [Buffer<'a, f32>; VERIFY_LANES],
    pub queries: [Buffer<'a, f32>; VERIFY_LANES],
    pub metadata: [Buffer<'a, i32>; VERIFY_LANES],
    pub cache: KvCache<'a>,
    pub table: Buffer<'a, i32>,
}

/// One grouped verification step's BF16 query/output arrows.
#[derive(Clone, Copy, Debug)]
pub struct VerifyDecodeBf16Buffers<'a> {
    pub outputs: [Buffer<'a, Bf16>; VERIFY_LANES],
    pub queries: [Buffer<'a, Bf16>; VERIFY_LANES],
    pub metadata: [Buffer<'a, i32>; VERIFY_LANES],
    pub cache: KvCache<'a>,
    pub table: Buffer<'a, i32>,
}

/// One group's control block and page writes across pooled slots.
#[derive(Clone, Copy, Debug)]
pub struct PooledAppendBuffers<'a> {
    pub control: Buffer<'a, i32>,
    pub tables: [Buffer<'a, i32>; POOLED_TABLES],
    pub header: Buffer<'a, i32>,
    /// The whole pool's metadata; the plan's group selects its fragment.
    pub metadata: Buffer<'a, i32>,
    /// The pool's FP8 or NVFP4 pages.
    pub kv: KvBuffers<'a>,
    /// The whole pool's key rows.
    pub key_rows: Buffer<'a, f32>,
    /// The whole pool's value rows.
    pub value_rows: Buffer<'a, f32>,
}

/// One group's cache read across pooled slots.
#[derive(Clone, Copy, Debug)]
pub struct PooledDecodeBuffers<'a> {
    pub output: Buffer<'a, f32>,
    pub partials: Partials<'a>,
    /// The whole pool's queries.
    pub queries: Buffer<'a, f32>,
    /// The pool's FP8 or NVFP4 pages.
    pub kv: KvBuffers<'a>,
    pub control: Buffer<'a, i32>,
}

/// Dense attention operands, `[rows, columns]` each.
#[derive(Clone, Copy, Debug)]
pub struct DenseBuffers<'a> {
    pub out: Buffer<'a, f32>,
    pub query: Buffer<'a, f32>,
    pub key: Buffer<'a, f32>,
    pub value: Buffer<'a, f32>,
}

/// Compensated-F32 dense attention over one sequence.
#[derive(Clone, Copy, Debug)]
pub struct DensePlan {
    pub head_width: usize,
    /// Streaming accumulation rather than global-maximum-first.
    pub online: bool,
    /// Rows of the query and key tiles; pipelining the third field is reserved.
    pub tiles: [usize; DENSE_TILES],
    pub group: usize,
    pub value_width: usize,
    pub mask: i32,
    /// Rows of the query and output operands.
    pub query_rows: usize,
    /// Rows of the key and value operands.
    pub key_rows: usize,
    pub tokens: i32,
    pub scale: f32,
    pub frame_tokens: i32,
    pub queries: i32,
    pub query_start: i32,
    pub left: i32,
    pub right: i32,
}

/// What every decode launch agrees on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodePlan {
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    /// Sliding window in tokens; zero reads the whole cache.
    pub window: i32,
    /// Tokens of one KV page.
    pub block: usize,
}

/// Decode of a prompt chunk's lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillDecodePlan {
    pub decode: DecodePlan,
    pub lanes: usize,
}

/// Prompt append across lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillAppendPlan {
    pub lanes: usize,
    /// Rows one launch block owns: a page, or the whole head.
    pub rows: usize,
    pub block: usize,
}

/// Append of heterogeneous ragged rows indexed by per-row `(slot_id, position)` metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RaggedAppendPlan {
    /// Number of KV heads in the cache and input buffers.
    pub kv_heads: usize,
    /// Total rows in the ragged activation buffer (active rows plus inactive tail).
    pub rows: usize,
    /// Tokens per physical KV page.
    pub block: usize,
    /// Total slot rows in the two-axis page table.
    pub table_rows: usize,
}

/// One ragged KV append launch over F32 activation keys and values.
#[derive(Clone, Copy, Debug)]
pub struct RaggedAppendBuffers<'a> {
    pub cache: KvCache<'a>,
    pub keys: Buffer<'a, f32>,
    pub values: Buffer<'a, f32>,
    /// Per-row metadata (`rows * 4`): `[token_id, slot_id, position, role]`.
    pub row_meta: Buffer<'a, i32>,
    /// Two-axis page table `[table_rows, table_cols]`.
    pub table: Buffer<'a, i32>,
}

/// One ragged KV append launch over BF16 activation keys and values.
#[derive(Clone, Copy, Debug)]
pub struct RaggedAppendBf16Buffers<'a> {
    pub cache: KvCache<'a>,
    pub keys: Buffer<'a, Bf16>,
    pub values: Buffer<'a, Bf16>,
    /// Per-row metadata (`rows * 4`): `[token_id, slot_id, position, role]`.
    pub row_meta: Buffer<'a, i32>,
    /// Two-axis page table `[table_rows, table_cols]`.
    pub table: Buffer<'a, i32>,
}

/// Append of one launch across a pool's lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LanesAppendPlan {
    pub kv_heads: usize,
    pub lanes: usize,
    /// One row per lane of a pooled root, rather than pages shared by every lane.
    pub per_lane: bool,
    /// Rows of the two-axis page table.
    pub table_rows: usize,
    /// Consecutive lanes that address one table row: one for independent sequences, the
    /// verification width for the candidate lanes of one sequence.
    pub table_group: usize,
}

/// Decode split across a window's parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitDecodePlan {
    pub decode: DecodePlan,
    pub parts: usize,
    /// KV heads of the grouped partial layout, or `None` for one partial per query head.
    pub groups: Option<usize>,
}

/// Grouped decode of one launch across a pool's lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LanesDecodePlan {
    pub decode: DecodePlan,
    pub parts: usize,
    pub lanes: usize,
    pub per_lane: bool,
    pub table_rows: usize,
    /// Consecutive lanes that address one table row; see [`LanesAppendPlan::table_group`].
    pub table_group: usize,
    /// Record one stacked tensor-core launch, which [`stacks_lanes`] must allow. It rounds the
    /// queries to BF16, and `parts` and the partials follow its layout.
    pub stacked: bool,
}

/// Most query rows one stacked tensor-core split-KV CTA holds: six `m16` tiles.
pub const STACKED_MMA_ROWS: usize = 96;
/// Head dimensions the stacked tensor-core split-KV kernels instantiate.
pub const STACKED_MMA_HEAD_DIMS: [usize; 2] = [128, 256];

/// Head width from which the stacked kernels stage 16 keys per tile instead of 32.
pub const STACKED_MMA_WIDE_DIM: usize = 256;
/// Keys per K/V tile below [`STACKED_MMA_WIDE_DIM`].
const STACKED_MMA_NARROW_KEYS: usize = 32;
/// Keys per K/V tile from [`STACKED_MMA_WIDE_DIM`] on.
const STACKED_MMA_WIDE_KEYS: usize = 16;

/// Keys the stacked tensor-core kernels stage per K/V tile at head width `dim`.
#[must_use]
pub const fn stacked_mma_tile_keys(dim: usize) -> usize {
    if dim >= STACKED_MMA_WIDE_DIM {
        STACKED_MMA_WIDE_KEYS
    } else {
        STACKED_MMA_NARROW_KEYS
    }
}

/// KV encodings the stacked tensor-core kernels read: BF16 pages directly, FP8 and NVFP4 pages
/// decoded to BF16 (exactly) as each tile stages.
pub const STACKED_MMA_KV: [KvCacheEncoding; 3] = [
    KvCacheEncoding::Bf16,
    KvCacheEncoding::Fp8E4m3,
    KvCacheEncoding::NvFp4,
];

/// Whether a stacked tensor-core CTA holds `rows` query rows of width `dim`: an instantiated head
/// width and at most [`STACKED_MMA_ROWS`] rows, whatever the cache encoding.
#[must_use]
pub fn stacked_mma_shape(rows: usize, dim: usize) -> bool {
    (1..=STACKED_MMA_ROWS).contains(&rows) && STACKED_MMA_HEAD_DIMS.contains(&dim)
}

/// Whether one stacked tensor-core CTA serves `rows` query rows of width `dim` over a cache of
/// `encoding`; see [`stacked_mma_shape`] and [`STACKED_MMA_KV`].
#[must_use]
pub fn stacked_mma_serves(rows: usize, dim: usize, encoding: KvCacheEncoding) -> bool {
    STACKED_MMA_KV.contains(&encoding) && stacked_mma_shape(rows, dim)
}

/// Whether a lane-batched decode can stack each sequence's lanes into one tensor-core CTA per KV
/// head.
///
/// The kernel looks up one page per staged tile, so a page must hold whole tiles
/// ([`stacked_mma_tile_keys`]). The CTA holds the `table_group` lanes times the query group. It reads each sequence's pages
/// once for all its lanes, so its context split is chosen per sequence rather than per lane.
#[must_use]
pub fn stacks_lanes(
    decode: &DecodePlan,
    table_group: usize,
    per_lane: bool,
    encoding: KvCacheEncoding,
) -> bool {
    !per_lane
        && table_group > 0
        && decode.kv_heads > 0
        && decode.heads.is_multiple_of(decode.kv_heads)
        && decode.block > 0
        && decode
            .block
            .is_multiple_of(stacked_mma_tile_keys(decode.dim))
        && stacked_mma_serves(
            table_group.saturating_mul(decode.heads / decode.kv_heads),
            decode.dim,
            encoding,
        )
}

/// One group of a pooled launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PooledPlan {
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub parts: usize,
    /// Columns of the control block.
    pub columns: usize,
    /// Metadata fields per lane.
    pub fields: usize,
    /// Slots of a full group, which sizes the partials.
    pub full_batch: usize,
    /// First slot of this group.
    pub first: usize,
    /// Slots of this group.
    pub batch: usize,
}

/// Geometry of a tree-structured or bidirectional-block paged attention launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeDecodePlan {
    pub decode: DecodePlan,
    pub slots: usize,
    pub nodes: usize,
    pub table_cols: usize,
}

/// F32 buffers of a tree/bidirectional paged attention launch.
#[derive(Clone, Copy, Debug)]
pub struct TreeDecodeBuffers<'a> {
    pub output: Buffer<'a, f32>,
    pub query: Buffer<'a, f32>,
    pub cache: KvCache<'a>,
    pub table: Buffer<'a, i32>,
    pub prefix_lens: Buffer<'a, i32>,
    pub depths: Buffer<'a, i32>,
    pub ancestor_masks: Buffer<'a, i32>,
}

/// BF16 buffers of a tree/bidirectional paged attention launch.
#[derive(Clone, Copy, Debug)]
pub struct TreeDecodeBf16Buffers<'a> {
    pub output: Buffer<'a, Bf16>,
    pub query: Buffer<'a, Bf16>,
    pub cache: KvCache<'a>,
    pub table: Buffer<'a, i32>,
    pub prefix_lens: Buffer<'a, i32>,
    pub depths: Buffer<'a, i32>,
    pub ancestor_masks: Buffer<'a, i32>,
}

/// Geometry of an in-place tree KV compaction launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeKvCompactPlan {
    pub slots: usize,
    pub nodes: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub block: usize,
    pub table_cols: usize,
}

/// Buffers of an in-place tree KV compaction launch.
#[derive(Clone, Copy, Debug)]
pub struct TreeKvCompactBuffers<'a> {
    pub cache: KvCache<'a>,
    pub table: Buffer<'a, i32>,
    pub prefix_lens: Buffer<'a, i32>,
    pub accepted_path: Buffer<'a, i32>,
    pub accepted_len: Buffer<'a, i32>,
}

/// KV append and decode.
///
/// Every method records and never waits. # Errors below: a buffer disagrees with the plan, or the
/// launch is rejected.
pub trait Attention: Send + Sync {
    /// Append one lane's row.
    /// # Errors
    /// See the trait.
    fn append(&self, recording: &Recording<'_>, buffers: AppendBuffers<'_>) -> Result<()> {
        let _ = (recording, buffers);
        Err(unsupported("Attention::append"))
    }

    /// Append BF16 activation keys/values for one lane.
    /// # Errors
    /// See the trait.
    fn append_bf16(&self, recording: &Recording<'_>, buffers: AppendBf16Buffers<'_>) -> Result<()> {
        let _ = (recording, buffers);
        Err(unsupported("Attention::append_bf16"))
    }

    /// Append a prompt chunk's rows.
    /// # Errors
    /// See the trait.
    fn append_prefill(
        &self,
        recording: &Recording<'_>,
        plan: PrefillAppendPlan,
        buffers: AppendBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::append_prefill"))
    }

    /// Append BF16 activation keys/values for a prefill chunk.
    /// # Errors
    /// Fails when the plan or buffers are invalid, or the launch is rejected.
    fn append_prefill_bf16(
        &self,
        recording: &Recording<'_>,
        plan: PrefillAppendPlan,
        buffers: AppendBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::append_prefill_bf16"))
    }

    /// Append every lane of a pool in one launch.
    /// # Errors
    /// See the trait.
    fn append_lanes(
        &self,
        recording: &Recording<'_>,
        plan: LanesAppendPlan,
        buffers: AppendBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::append_lanes"))
    }

    /// Append BF16 activation keys/values for every lane of a pool.
    /// # Errors
    /// See the trait.
    fn append_lanes_bf16(
        &self,
        recording: &Recording<'_>,
        plan: LanesAppendPlan,
        buffers: AppendBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::append_lanes_bf16"))
    }

    /// Append heterogeneous ragged F32 activation rows indexed by per-row `(slot_id, position)`.
    /// # Errors
    /// Fails when the plan or buffers disagree, or the launch is rejected.
    fn append_ragged(
        &self,
        recording: &Recording<'_>,
        plan: RaggedAppendPlan,
        buffers: RaggedAppendBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::append_ragged"))
    }

    /// Append heterogeneous ragged BF16 activation rows indexed by per-row `(slot_id, position)`.
    /// # Errors
    /// Fails when the plan or buffers disagree, or the launch is rejected.
    fn append_ragged_bf16(
        &self,
        recording: &Recording<'_>,
        plan: RaggedAppendPlan,
        buffers: RaggedAppendBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::append_ragged_bf16"))
    }

    /// Dense attention over every query.
    /// # Errors
    /// See the trait.
    fn dense(
        &self,
        recording: &Recording<'_>,
        plan: DensePlan,
        buffers: DenseBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::dense"))
    }

    /// Dense attention of one query row.
    /// # Errors
    /// See the trait.
    fn dense_decode(
        &self,
        recording: &Recording<'_>,
        plan: DensePlan,
        buffers: DenseBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::dense_decode"))
    }

    /// Decode one lane with BF16 query/output.
    /// # Errors
    /// See the trait.
    fn decode_bf16(
        &self,
        recording: &Recording<'_>,
        plan: DecodePlan,
        buffers: DecodeBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::decode_bf16"))
    }

    /// Decode a prompt fallback in BF16 query/output.
    /// # Errors
    /// See the trait.
    fn decode_prefill_bf16(
        &self,
        recording: &Recording<'_>,
        plan: PrefillDecodePlan,
        buffers: DecodeBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::decode_prefill_bf16"))
    }

    /// Decode one lane with one launch.
    /// # Errors
    /// See the trait.
    fn decode(
        &self,
        recording: &Recording<'_>,
        plan: DecodePlan,
        buffers: DecodeBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::decode"))
    }

    /// Decode a prompt chunk's lanes block by block.
    /// # Errors
    /// See the trait.
    fn decode_prefill(
        &self,
        recording: &Recording<'_>,
        plan: PrefillDecodePlan,
        buffers: DecodeBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::decode_prefill"))
    }

    /// Decode a prompt chunk's lanes in query tiles of `query_tile` rows.
    /// # Errors
    /// See the trait.
    fn decode_prefill_tiled(
        &self,
        recording: &Recording<'_>,
        plan: PrefillDecodePlan,
        query_tile: usize,
        buffers: DecodeBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, query_tile, buffers);
        Err(unsupported("Attention::decode_prefill_tiled"))
    }

    /// Decode a grouped verification step with BF16 query/output.
    /// # Errors
    /// See the trait.
    fn decode_verify_bf16(
        &self,
        recording: &Recording<'_>,
        plan: SplitDecodePlan,
        partials: Partials<'_>,
        buffers: VerifyDecodeBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, partials, buffers);
        Err(unsupported("Attention::decode_verify_bf16"))
    }

    /// Decode through a split's partials, then merge them.
    /// # Errors
    /// See the trait.
    fn decode_split(
        &self,
        recording: &Recording<'_>,
        plan: SplitDecodePlan,
        partials: Partials<'_>,
        buffers: DecodeBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, partials, buffers);
        Err(unsupported("Attention::decode_split"))
    }

    /// One grouped launch for three candidates, then a merge for each.
    /// # Errors
    /// See the trait.
    fn decode_verify(
        &self,
        recording: &Recording<'_>,
        plan: SplitDecodePlan,
        partials: Partials<'_>,
        buffers: VerifyDecodeBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, partials, buffers);
        Err(unsupported("Attention::decode_verify"))
    }

    /// One grouped launch and merge across a pool's lanes.
    /// # Errors
    /// See the trait.
    fn decode_lanes(
        &self,
        recording: &Recording<'_>,
        plan: LanesDecodePlan,
        partials: Partials<'_>,
        buffers: DecodeBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, partials, buffers);
        Err(unsupported("Attention::decode_lanes"))
    }

    /// Pack one group's control block and write its pages.
    /// # Errors
    /// See the trait.
    fn append_pooled(
        &self,
        recording: &Recording<'_>,
        plan: PooledPlan,
        buffers: PooledAppendBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::append_pooled"))
    }

    /// Decode one group's slots and merge into their rows.
    /// # Errors
    /// See the trait.
    fn decode_pooled(
        &self,
        recording: &Recording<'_>,
        plan: PooledPlan,
        buffers: PooledDecodeBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::decode_pooled"))
    }
    /// BF16 split decode of one lane.
    /// # Errors
    /// See the trait.
    fn decode_split_bf16(
        &self,
        recording: &Recording<'_>,
        plan: SplitDecodePlan,
        partials: Partials<'_>,
        buffers: DecodeBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, partials, buffers);
        Err(unsupported("Attention::decode_split_bf16"))
    }

    /// Whether this source can record a lane batch of `decode` as one stacked launch per sequence
    /// (see the free [`stacks_lanes`]), whose partials keep one row per query head and whose
    /// split is per sequence. A source without the stacked kernel always splits per lane.
    fn stacks_lanes(
        &self,
        decode: &DecodePlan,
        table_group: usize,
        per_lane: bool,
        encoding: KvCacheEncoding,
    ) -> bool {
        let _ = (decode, table_group, per_lane, encoding);
        false
    }

    /// BF16 split decode across a pool's lanes.
    /// # Errors
    /// See the trait.
    fn decode_lanes_bf16(
        &self,
        recording: &Recording<'_>,
        plan: LanesDecodePlan,
        partials: Partials<'_>,
        buffers: DecodeBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, partials, buffers);
        Err(unsupported("Attention::decode_lanes_bf16"))
    }

    /// Tree-structured or bidirectional-block paged attention (F32 activations).
    /// # Errors
    /// See the trait.
    fn decode_tree(
        &self,
        recording: &Recording<'_>,
        plan: TreeDecodePlan,
        buffers: TreeDecodeBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::decode_tree"))
    }

    /// Tree-structured or bidirectional-block paged attention (BF16 activations).
    /// # Errors
    /// See the trait.
    fn decode_tree_bf16(
        &self,
        recording: &Recording<'_>,
        plan: TreeDecodePlan,
        buffers: TreeDecodeBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::decode_tree_bf16"))
    }

    /// Compact accepted tree branch KV rows in place across any supported cache encoding.
    /// # Errors
    /// See the trait.
    fn compact_tree_kv(
        &self,
        recording: &Recording<'_>,
        plan: TreeKvCompactPlan,
        buffers: TreeKvCompactBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Attention::compact_tree_kv"))
    }
}

/// What a family method a kernel source does not provide returns.
fn unsupported(method: &str) -> infer_core::Error {
    infer_core::Error::unsupported(format!("{method} is not provided by this kernel source"))
}
