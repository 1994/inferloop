//! Geometry passed to a kernel launch; owns no device handles.

/// Maximum head dimension supported by the fused warp RMS norm + `RoPE` kernel.
pub const NORM_ROPE_MAX_HEAD_DIM: usize = 256;

/// Which positions a rotary launch reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeMode {
    /// One sequence at one position.
    Single,
    /// One sequence with per-axis positions.
    SingleAxes,
    /// A prompt: each lane of `heads` rows at its own position.
    Prompt,
    /// A prompt with per-axis positions.
    PromptAxes,
    /// Pooled rows, each lane's position `fields` apart in the metadata.
    Pooled { fields: usize },
}

/// Rotary update of `rows` rows of `head_dim`, over the first `2 * half` elements of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopePlan {
    pub mode: RopeMode,
    pub rows: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub half: usize,
}

/// Fused per-head RMS normalization followed immediately by rotary position update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormRopePlan {
    pub rope: RopePlan,
    pub epsilon: f32,
    pub offset: f32,
}

/// Row-independent projection: `output[row, n] = sum_k weight[n, k] * input[row, k]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolGemvPlan {
    /// Independent activation rows.
    pub rows: usize,
    /// Output elements per row and weight rows.
    pub outputs: usize,
    /// Reduction length and weight columns.
    pub columns: usize,
    /// Output elements covered by one tile; only cuTile uses it.
    pub tile_rows: usize,
    /// Reduction tile the kernel loads per step; only cuTile uses it.
    pub tile_columns: usize,
}

/// How a normalization launch partitions its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormLayout {
    /// One row per block, over the next power of two of the dimension.
    Block,
    /// `tile` rows per block; the kernel masks a final partial tile.
    Rows { tile: usize },
}

/// RMS normalization of `rows` rows of `dimension`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormPlan {
    pub layout: NormLayout,
    pub rows: usize,
    pub dimension: usize,
    /// Multiply by the gate activation as well; [`NormLayout`] is unchanged by it.
    pub gated: bool,
    pub epsilon: f32,
    pub offset: f32,
    /// Measured compiler occupancy; `None` leaves the compiler's choice.
    pub occupancy: Option<i32>,
}

/// Which rows a draft fusion normalizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusionShape {
    /// One embedding row and one hidden row, both flat.
    Single,
    /// `lanes` embedding rows and as many hidden rows, each `dimension` wide.
    Lanes { lanes: usize },
}

/// Normalization of a draft's embedding and hidden rows into `[2 * lanes, dimension]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FusionNormPlan {
    pub shape: FusionShape,
    pub dimension: usize,
    pub epsilon: f32,
    pub offset: f32,
}

/// Normalization that also produces what the next projection quantizes from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantNormPlan {
    pub rows: usize,
    pub dimension: usize,
    pub epsilon: f32,
    pub offset: f32,
}

/// Tiles of a down projection that waits on its producer's activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DownPlan {
    pub tile_rows: usize,
    pub tile_columns: usize,
    /// Reduction length and weight columns.
    pub columns: usize,
}

/// Norm of one flat activation row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowNormPlan {
    pub dimension: usize,
    pub epsilon: f32,
    pub offset: f32,
}

/// Element-wise activation of one operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Silu,
    Sigmoid,
}

/// Element-wise combination of two operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Multiply,
}

/// One part of `[rows, stride]` rows into `[rows, width]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitPlan {
    pub rows: usize,
    pub stride: usize,
    pub width: usize,
    /// Which `width`-wide part of each row.
    pub part: usize,
}

/// Top-scoring expert selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutePlan {
    pub experts: usize,
    pub active: usize,
    pub normalize: bool,
}

/// Projection of `active` routed experts, each `[rows, input]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertPlan {
    pub experts: usize,
    pub active: usize,
    pub rows: usize,
    pub input: usize,
    /// Each active expert reads its own input row rather than one shared row.
    pub routed_input: bool,
}

/// Bytes of one scratch element.
const ELEMENT_BYTES: usize = 4;
/// Byte alignment of each part of an NVFP4 input encoding: whole 16-byte `cp.async` copies.
const FP4_PART_ALIGN: usize = 16;
/// Columns sharing one E4M3 scale in an NVFP4 encoding.
const NVFP4_GROUP_COLUMNS: usize = 16;
/// Pairs one narrow sorted-route tile holds (`PROMPT_NARROW_PAIRS`): one `m16n8k16` column tile.
const NARROW_ROUTE_PAIRS: usize = 8;
/// Pairs one wide sorted-route tile holds (`PROMPT_TILE_PAIRS`): two warps of two column tiles.
const WIDE_ROUTE_PAIRS: usize = 32;

/// Routed `(token, rank)` pairs one tile of a sorted route table holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteTile {
    /// Eight pairs, for batches whose experts see few pairs each.
    Narrow,
    /// Thirty-two pairs, for prompt chunks whose experts see many.
    Wide,
}

impl RouteTile {
    /// Pairs one tile holds.
    #[must_use]
    pub const fn pairs(self) -> usize {
        match self {
            Self::Narrow => NARROW_ROUTE_PAIRS,
            Self::Wide => WIDE_ROUTE_PAIRS,
        }
    }
}

impl ExpertPlan {
    /// Upper bound on the tiles of a sorted route table for `pairs` routed pairs: every expert's
    /// pairs padded to whole `tile`s. `None` on overflow.
    #[must_use]
    pub const fn sorted_route_tiles(&self, pairs: usize, tile: RouteTile) -> Option<usize> {
        pairs.div_ceil(tile.pairs()).checked_add(self.experts)
    }

    /// Elements (4 bytes each) of the sorted route table of `tokens` routed tokens in `tile`s:
    /// the tile count, each expert's first sorted pair plus the total, the expert and first pair
    /// of every tile, and the sorted pairs. `None` on overflow.
    #[must_use]
    pub fn sorted_routes_elements_in(&self, tokens: usize, tile: RouteTile) -> Option<usize> {
        let pairs = tokens.checked_mul(self.active)?;
        2usize
            .checked_add(self.experts)?
            .checked_add(self.sorted_route_tiles(pairs, tile)?.checked_mul(2)?)?
            .checked_add(pairs)
    }

    /// Elements (4 bytes each) a prompt-width fused expert run of `tokens` routed tokens needs in
    /// its scratch, whichever tile it sorts into: the narrow table, which has the most tiles, or
    /// the wide table followed by the NVFP4 encoding of the input
    /// ([`Self::wide_fp4_elements`]). `None` on overflow.
    #[must_use]
    pub fn sorted_routes_elements(&self, tokens: usize) -> Option<usize> {
        Some(
            self.sorted_routes_elements_in(tokens, RouteTile::Narrow)?
                .max(self.wide_fp4_elements(tokens)?),
        )
    }

    /// Elements (4 bytes each) of a wide sorted table of `tokens` routed tokens followed by the
    /// NVFP4 encoding of its input rows (one per pair when `routed_input`, else one per token):
    /// E2M1 codes, an E4M3 scale per 16 columns and an F32 scale per row, each part starting on
    /// a 16-byte boundary. `None` on overflow.
    #[must_use]
    pub fn wide_fp4_elements(&self, tokens: usize) -> Option<usize> {
        Some(self.wide_fp4_layout(tokens)?.end)
    }

    /// Element offsets of the NVFP4 input encoding after a wide table of `tokens` routed tokens.
    /// `None` on overflow.
    #[must_use]
    pub fn wide_fp4_layout(&self, tokens: usize) -> Option<Fp4InputLayout> {
        let rows = if self.routed_input {
            tokens.checked_mul(self.active)?
        } else {
            tokens
        };
        let elements = rows.checked_mul(self.input)?;
        let part =
            |bytes: usize| Some(bytes.checked_next_multiple_of(FP4_PART_ALIGN)? / ELEMENT_BYTES);
        let codes = self
            .sorted_routes_elements_in(tokens, RouteTile::Wide)?
            .checked_next_multiple_of(FP4_PART_ALIGN / ELEMENT_BYTES)?;
        let scales = codes.checked_add(part(elements / 2)?)?;
        let row_scales = scales.checked_add(part(elements / NVFP4_GROUP_COLUMNS)?)?;
        let end = row_scales.checked_add(part(rows.checked_mul(ELEMENT_BYTES)?)?)?;
        Some(Fp4InputLayout {
            codes,
            scales,
            row_scales,
            end,
        })
    }
}

/// Where a wide table's NVFP4 input encoding sits in prompt expert scratch.
///
/// Offsets count 4-byte elements: the starts of the E2M1 codes, the E4M3 group scales and the
/// F32 row scales, and the end of the encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp4InputLayout {
    pub codes: usize,
    pub scales: usize,
    pub row_scales: usize,
    pub end: usize,
}

/// Greedy selection over `rows` rows of `vocabulary` logits, split into `blocks` of `tile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GreedyPlan {
    pub rows: usize,
    pub vocabulary: usize,
    pub tile: usize,
    pub blocks: usize,
}

/// Device sampling of `rows` rows of `vocabulary` logits, each decided by its parameter row.
///
/// Parameter and output rows start at row `offset`, so per-lane logits allocations can share
/// one parameter and one output buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplePlan {
    pub rows: usize,
    pub vocabulary: usize,
    pub offset: usize,
}

/// Which kernel projects a row matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowsKernel {
    /// Scalar row reductions, for few rows against a wide output.
    Small,
    /// The grouped-integer GEMV for one row, else 32 activation rows per decoded weight tile.
    GroupedInt,
    /// Tensor-core products over tiles of the output and reduction.
    Tiled {
        output_tile: [usize; 2],
        tile_output: usize,
        tile_columns: usize,
        /// FP4 code and scale depths; read only for FP4 weights.
        fp4_depths: [usize; 2],
    },
}

/// Projection of `[rows, columns]` into `[rows, outputs]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowsPlan {
    pub kernel: RowsKernel,
    pub rows: usize,
    pub outputs: usize,
    pub columns: usize,
}

/// Which lanes' last active rows a prompt reads back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LastRowsKind {
    /// The one final row of a prompt chunk.
    One,
    /// One row per burst segment, `segment_rows` lanes each.
    Segments { segment_rows: usize },
    /// Gather explicit row indices from `metadata[0..picked]`; negative or out-of-range indices
    /// write zeros.
    Indices,
}

/// Copy of `[lanes, hidden]` rows' last active rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LastRowsPlan {
    pub kind: LastRowsKind,
    pub lanes: usize,
    pub hidden: usize,
}

/// Rows of the fixed three-lane pack and unpack, one per verified MTP lane.
pub const THREE_ROWS: usize = 3;

/// Number of output projections fused into a single dual-output GEMM launch.
pub const FUSED_TWO_OUTPUTS: usize = 2;

/// Number of output projections fused into a single triple-output GEMM launch.
pub const FUSED_THREE_OUTPUTS: usize = 3;

/// Elements one narrowing tile converts; a [`Projection::narrow_bf16`] length is a multiple.
///
/// Chosen from prompt measurements: 5.2 us at 1024 elements versus 8.1 us at 8192.
///
/// [`Projection::narrow_bf16`]: crate::contract::Projection::narrow_bf16
pub const NARROW_GRANULE: usize = 1024;

/// How activations reach FP4 codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp4QuantKind {
    /// One scale search per row.
    Whole,
    /// Row groups in one launch.
    RowGroups { rows: usize },
}

/// FP4 block scales `[rows, groups]`, one per sixteen values of a matrix row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp4ScalePlan {
    pub rows: usize,
    pub groups: usize,
}

impl Fp4ScalePlan {
    /// Matrix rows of one library tile.
    pub const TILE_ROWS: usize = 128;
    /// Scales per row of one library tile.
    pub const TILE_GROUPS: usize = 4;

    /// Bytes the tiled scales occupy, partial tiles included. `None` when the groups do not fill
    /// whole tiles or the extent overflows.
    #[must_use]
    pub fn tiled_bytes(&self) -> Option<usize> {
        if self.rows == 0 || self.groups == 0 || !self.groups.is_multiple_of(Self::TILE_GROUPS) {
            return None;
        }
        self.rows
            .checked_next_multiple_of(Self::TILE_ROWS)?
            .checked_mul(self.groups)
    }
}

/// FP4 activation quantization of `[rows, columns]` into codes and block scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp4QuantPlan {
    pub kind: Fp4QuantKind,
    pub rows: usize,
    pub columns: usize,
    pub codes_tile: [usize; 2],
    pub scales_tile: [usize; 2],
}

/// How activations reach FP8 codes and their scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8QuantKind {
    /// Row maximum and conversion in one kernel.
    Whole,
    /// Row maximum, then conversion over `conversion_columns` tiles.
    Parallel {
        conversion_columns: usize,
        /// The preceding norm already wrote the maximum.
        maximum_ready: bool,
    },
    /// One scale per `block` columns, stored row-major `[rows, columns / block]`.
    Block { block: usize },
    /// One scale per `block` columns, stored transposed `[columns / block, rows]` (`M`-major)
    /// for block-scaled `cuBLASLt` kernels.
    BlockTransposed { block: usize },
}

/// FP8 activation quantization of `[rows, columns]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8QuantPlan {
    pub kind: Fp8QuantKind,
    pub rows: usize,
    pub columns: usize,
}

/// Main loop of a quantized GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmLoop {
    Plain,
    Prefetch,
}

/// Quantized `[rows, outputs]` GEMM over `columns` by the output tile `tile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmPlan {
    pub main_loop: GemmLoop,
    pub rows: usize,
    pub outputs: usize,
    pub columns: usize,
    pub tile: [usize; 2],
}

/// Which dense row kernel a BF16 projection records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseKernel {
    /// One tile per row, by the linear tiling.
    Gemv {
        tile_rows: usize,
        tile_columns: usize,
    },
    /// Row groups of `group`, by the linear tiling.
    Shared {
        group: usize,
        tile_rows: usize,
        tile_columns: usize,
    },
    /// The small-matrix tile.
    Native,
    /// The small-matrix kernel with `width` outputs in a tile of `rows`.
    NativeWide { rows: usize, width: usize },
    /// The prompt GEMM by an explicit tile.
    PromptTile { rows: usize, outputs: usize },
    /// The prompt GEMM over `tile`, for its measured default shape.
    Prompt { tile: [usize; 2] },
    /// The prompt GEMM over a tile of sixteen outputs.
    PromptNarrow { tile: [usize; 2] },
    /// The small-matrix tile over a three-term BF16 split of the input with compensated
    /// accumulation: an arithmetic diagnostic, not a production choice.
    Compensated,
}

/// Media feature rows over `rows` lanes of `dimension` channels, each lane's media flag read
/// from a metadata batch of `fields` per row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaFeatureRowsPlan {
    pub rows: usize,
    pub dimension: usize,
    pub fields: usize,
}

/// Token embedding lookup, or the external input when `external` and the metadata asks for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbeddingPlan {
    pub dimension: usize,
    pub external: bool,
}

/// Embedding of `dimension` channels over a metadata batch of `fields` per row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbeddingBatchPlan {
    pub dimension: usize,
    pub fields: usize,
    /// Output tile columns.
    pub tile: usize,
}

/// BF16 projection of `[rows, columns]` over `[row_tile, output_tile]` tiles of depth `depth`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearRowsPlan {
    pub rows: usize,
    pub row_tile: usize,
    pub output_tile: usize,
    pub depth: usize,
    pub columns: usize,
}

/// BF16 projection of `[rows, columns]` into `[rows, outputs]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseRowsPlan {
    pub kernel: DenseKernel,
    pub rows: usize,
    pub outputs: usize,
    pub columns: usize,
}

/// Prompt GEMM of `[rows, columns]` over the output tile `tile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptPlan {
    pub rows: usize,
    pub outputs: usize,
    pub columns: usize,
    pub tile: [usize; 2],
}

/// Split-K FP4 prompt GEMM: partial windows, then their reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitGemmPlan {
    pub prompt: PromptPlan,
    pub k_tiles: i32,
    pub splits: i32,
}

/// Heads, dimension and lanes of a recurrent prompt lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrentShape {
    pub key_heads: usize,
    pub value_heads: usize,
    /// Adjacent value heads that share one key head: value head `v` reads key head
    /// `v / key_run % key_heads`, so grouped heads pass `value_heads / key_heads` and tiled
    /// heads pass 1.
    pub key_run: usize,
    pub dim: usize,
    pub lanes: usize,
}

/// Per-token recurrence that derives its own gates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeltaKernel {
    /// One state update per token.
    Scan,
    /// The WY factorization of a chunk.
    Wy,
}

/// Single-step recurrence, per one sequence or across a pool's lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaStepPlan {
    pub key_heads: usize,
    pub value_heads: usize,
    /// Adjacent value heads that share one key head: value head `v` reads key head
    /// `v / key_run % key_heads`, so grouped heads pass `value_heads / key_heads` and tiled
    /// heads pass 1.
    pub key_run: usize,
    pub dim: usize,
    pub block: usize,
    /// `Some` for one launch across this many lanes.
    pub lanes: Option<usize>,
}

/// How a convolution lowers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvKernel {
    /// One sequence, one token.
    Step,
    /// One launch across a pool's lanes.
    Lanes { lanes: usize },
    /// A prompt chunk: forward all rows, then commit the history.
    Prefill { lanes: usize },
    /// Read-only candidates of every slot; `fields` metadata fields per lane.
    Verify {
        slots: usize,
        lanes: usize,
        fields: usize,
        /// The kernel specialized for the fused candidate count.
        fused: bool,
    },
}

/// Verification or commit of a whole pool across its slot axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolDeltaPlan {
    pub key_heads: usize,
    pub value_heads: usize,
    /// Adjacent value heads that share one key head: value head `v` reads key head
    /// `v / key_run % key_heads`, so grouped heads pass `value_heads / key_heads` and tiled
    /// heads pass 1.
    pub key_run: usize,
    pub dim: usize,
    pub block: usize,
    pub slots: usize,
    pub lanes: usize,
    /// Metadata fields per lane.
    pub fields: usize,
    /// The kernel specialized for the fused candidate count.
    pub fused: bool,
}

/// Convolution commit of a whole pool across its slot axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolConvPlan {
    pub channels: usize,
    pub lanes: usize,
    /// Metadata fields per lane.
    pub fields: usize,
    /// The kernel specialized for the fused candidate count.
    pub fused: bool,
}

/// Ragged causal 4-tap convolution over heterogeneous prefill, decode, and verify segments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RaggedConvPlan {
    /// Channel width of the input, output, and history rings.
    pub channels: usize,
    /// Total rows in the ragged activation buffer (active tokens plus inactive tail).
    pub rows: usize,
    /// Total slot rows in the per-slot history rings.
    pub slots: usize,
    /// Upper bound on active segments dispatched in one static CUDA graph launch.
    pub max_segments: usize,
}

/// Ragged gated delta recurrence over heterogeneous prefill, decode, and verify segments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RaggedDeltaPlan {
    /// Number of key/query heads per row.
    pub key_heads: usize,
    /// Number of value heads per row.
    pub value_heads: usize,
    /// Adjacent value heads sharing one key head (`v / key_run % key_heads`).
    pub key_run: usize,
    /// Head dimension (`dim <= 512`).
    pub dim: usize,
    /// Total rows in the ragged activation buffer (active tokens plus inactive tail).
    pub rows: usize,
    /// Total slot rows in the recurrent state buffer.
    pub slots: usize,
    /// Upper bound on active segments dispatched in one static CUDA graph launch.
    pub max_segments: usize,
}
