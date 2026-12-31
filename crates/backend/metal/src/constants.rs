//! Metal launch geometry and byte-budget constants.
//!
//! Binding slots and parameter layouts come from the generated kernel ABI header; the tile
//! geometry here matches the `linear_prefill` threadgroup arrays in `kernels/linear.metal`.

/// Bytes per F32 element on device and in host readbacks.
pub const F32_BYTES: usize = size_of::<f32>();
/// [`F32_BYTES`] widened for byte-budget arithmetic performed in `u64`.
pub const F32_BYTES_U64: u64 = F32_BYTES as u64;
/// Bytes per F16 element of a half-precision KV pool.
/// One MiB in bytes, for readable device-budget expressions.
pub const MIB: usize = 1024 * 1024;
/// One MiB in bytes widened for budgets stored as `u64`.
pub const MIB_U64: u64 = MIB as u64;
/// SIMD execution width the tiled prefill kernel is compiled for.
pub const TILED_PREFILL_SIMD_WIDTH: u64 = 32;
/// Threads per threadgroup of the tiled prefill GEMM dispatch.
pub const TILED_PREFILL_THREADGROUP: u64 = 128;
/// Token rows one tiled prefill threadgroup computes.
pub const TILED_PREFILL_TILE_ROWS: u64 = 4;
/// Output columns one tiled prefill threadgroup computes.
pub const TILED_PREFILL_TILE_COLUMNS: u64 = 4;
/// Largest threadgroup requested for an untiled decode dispatch.
pub const MAX_DECODE_THREADGROUP: u64 = 64;
/// Nanoseconds per second, for Metal command-buffer timestamp conversion.
pub const NANOS_PER_SECOND: f64 = 1e9;
/// Nanoseconds per microsecond as `f64`, for trace timestamp scaling.
pub const NANOS_PER_MICROSECOND_F64: f64 = 1000.0;
/// Prefix entries the KV prefix cache retains at once.
pub const MAX_PREFIX_ENTRIES: usize = 4096;
/// Lanes per Apple GPU SIMD group; group kernels index head and state lanes by it.
pub const SIMD_LANES: u64 = 32;
/// SIMD groups per attention threadgroup; each scans every sixteenth visible position.
pub const ATTENTION_SIMDGROUPS: u64 = 16;
/// Head dimensions one attention lane holds, bounding `head_dim` at `SIMD_LANES` times this.
pub const ATTENTION_LANE_DIMS: u64 = 8;
/// Maximum query heads per GQA threadgroup reusing one KV head's reads.
pub const ATTENTION_GQA_MAX: u64 = 4;
/// Largest head dimension handled by the single-chunk register-vectorized GQA decode kernel.
pub const ATTENTION_GQA_MAX_HEAD_DIM: u64 = 128;
/// Largest head dimension handled by the wide two-chunk register-vectorized GQA decode kernel.
pub const ATTENTION_GQA_WIDE_MAX_HEAD_DIM: u64 = 256;
/// Vector element width for aligned Metal GQA KV cache reads.
pub const ATTENTION_VECTOR_WIDTH: u32 = 4;
/// Consecutive rows of one run a blocked (prompt) attention threadgroup attends. Narrower passes
/// use only the per-row kernel.
pub const ATTENTION_BLOCK_ROWS: u64 = 32;
/// Query heads of one row that one launch of the shared-heads attention computes together.
pub const ATTENTION_HEAD_LINES: u32 = 8;
/// Blocked attention loads this many positions of a KV page as one matrix, so it needs pages of a
/// multiple of it.
pub const ATTENTION_BLOCK_PAGE_STEP: u32 = 8;
/// Head widths the blocked attention kernel is compiled for; other widths use the per-row kernel.
/// Its threadgroup has one thread per head dimension (a SIMD group per 32).
pub const ATTENTION_BLOCK_DIMS: [u32; 3] = [64, 128, 256];
/// Granularity of the head-width mask that tells kernels which widths the blocked attention
/// covers: bit `head_dim / ATTENTION_BLOCK_DIM_STEP` per compiled width.
pub const ATTENTION_BLOCK_DIM_STEP: u32 = 32;
const _: () = {
    let mut i = 0;
    while i < ATTENTION_BLOCK_DIMS.len() {
        assert!(ATTENTION_BLOCK_DIMS[i].is_multiple_of(ATTENTION_BLOCK_DIM_STEP));
        assert!(ATTENTION_BLOCK_DIMS[i] / ATTENTION_BLOCK_DIM_STEP < u64::BITS);
        i += 1;
    }
};
/// SIMD groups per bidirectional-attention threadgroup (8 groups keep threadgroup memory <= 16 KiB
/// at `head_dim = 512`).
pub const BIDIR_ATTENTION_SIMDGROUPS: u64 = 8;
/// Head dimensions one bidirectional-attention lane holds, bounding `head_dim` at 512.
pub const BIDIR_ATTENTION_LANE_DIMS: u64 = 16;
/// Largest delta-rule key dimension the threadgroup q/k rows hold.
pub const DELTA_MAX_KEY_DIM: u64 = 256;
/// SRAM state tile capacity (elements) per delta-rule threadgroup (16 KiB F32).
pub const DELTA_TILE_ELEMS: u64 = 4096;
/// Value columns per tile when `key_dim <= 128` (`128 * 32 = 4096`).
pub const DELTA_TILE_V_WIDE: u64 = 32;
/// Value columns per tile when `128 < key_dim <= 256` (`256 * 16 = 4096`).
pub const DELTA_TILE_V_NARROW: u64 = 16;
/// Prompt rows one step of the blocked delta rule covers.
pub const DELTA_BLOCK_ROWS: u64 = 16;
/// Value columns per threadgroup of the blocked delta rule: 32 for each of its four SIMD groups.
pub const DELTA_BLOCK_COLUMNS: u64 = 128;
/// Threads per threadgroup of the blocked delta rule.
pub const DELTA_BLOCK_THREADS: u64 = DELTA_BLOCK_COLUMNS;
/// F32 values of each of its three staging tiles: `DELTA_BLOCK_ROWS` rows of keys or of value
/// columns. A key row longer than `DELTA_BLOCK_COLUMNS` halves the rows of a step.
pub const DELTA_BLOCK_ELEMS: u64 = DELTA_BLOCK_ROWS * DELTA_BLOCK_COLUMNS;
/// Key and value extents the blocked delta rule loads as whole tiles.
pub const DELTA_BLOCK_KEY_STEP: u32 = 8;
/// See [`DELTA_BLOCK_KEY_STEP`].
pub const DELTA_BLOCK_VALUE_STEP: u32 = 32;
/// Fewest rows per run the blocked delta rule takes; fewer advance the state row by row.
pub const DELTA_BLOCK_MIN_ROWS: u32 = 4;
const _: () = assert!(DELTA_BLOCK_ELEMS / DELTA_MAX_KEY_DIM >= 8);
/// Maximum `float4` chunks cached in registers per thread for fast two-pass norms.
pub const NORM_CACHE_VEC4: u64 = 8;
/// Adjacent outputs one GEMV SIMD group computes.
pub const GEMV_OUTPUTS: u64 = 4;
/// SIMD groups per GEMV threadgroup.
pub const GEMV_SIMDGROUPS: u64 = 4;
/// Largest threadgroup a norm group launches; wider groups stride.
pub const NORM_MAX_THREADS: u64 = 256;
/// Largest SIMD-group count of any group kernel threadgroup (1024 threads).
pub const MAX_SIMDGROUPS: u64 = 32;
/// Sources one depth mix scores; the kernel keeps their scales and scores in threadgroup memory.
pub const MAX_DEPTH_SOURCES: u64 = 64;
/// Input alignment, in elements, the vectorized GEMV reads at once.
pub const GEMV_VECTOR: u32 = 4;
/// Token rows one multi-row vectorized projection threadgroup computes.
pub const GEMV_ROWS: u64 = 4;
/// Outputs a block-quantized multi-row SIMD group accumulates per pass over its weights; its
/// [`GEMV_OUTPUTS`] outputs take `GEMV_OUTPUTS / BLOCK_PASS` passes. Two per pass measured faster
/// than four (register pressure) and one (no activation reuse) at 2 to 12 rows.
pub const BLOCK_PASS: u64 = 2;
/// Values in one legacy GGML block (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`).
pub const LEGACY_BLOCK_VALUES: u32 = 32;
/// Values in one 64-value GGML block (`NVFP4`, `Q2_0`).
pub const WIDE_BLOCK_VALUES: u32 = 64;
/// Values in one GGML super-block (k-quants and `IQ*`); equals `GROUPED_INT_SPAN`.
pub const K_BLOCK_VALUES: u32 = 256;
const _: () = assert!(K_BLOCK_VALUES as usize == infer_ir::GROUPED_INT_SPAN);
/// Outputs one matrix-unit projection threadgroup computes.
pub const MMA_OUTPUTS: u64 = 64;
/// Token rows one matrix-unit projection threadgroup computes.
pub const MMA_TOKENS: u64 = 32;
/// Token rows of the taller tile that serves passes of more than [`MMA_TOKENS`] rows: each decoded
/// weight multiplies twice as many tokens.
pub const MMA_TALL_TOKENS: u64 = 2 * MMA_TOKENS;
/// K values one matrix-unit projection step stages.
pub const MMA_DEPTH: u64 = 32;
/// Threads of a matrix-unit projection threadgroup (four SIMD groups).
pub const MMA_THREADS: u64 = 128;
/// Fewest token rows a projection dispatch runs on the matrix units; fewer rows stay on the
/// vector kernels, which read each weight once without tile padding.
pub const MMA_MIN_ROWS: u32 = 16;
/// Most token rows a matrix-unit expert projection gathers per expert (an expert takes at most
/// one task per row); wider passes keep the per-task vector kernel.
pub const EXPERT_MATRIX_MAX_ROWS: u32 = 1024;
/// Outputs one matrix-unit expert threadgroup computes: twice [`MMA_OUTPUTS`], so each of its
/// threads decodes one weight row per step.
pub const EXPERT_MMA_OUTPUTS: u64 = 2 * MMA_OUTPUTS;
/// Token rows one matrix-unit expert tile covers: a prompt chunk gives each expert few tasks.
pub const EXPERT_MMA_TOKENS: u64 = MMA_TOKENS / 2;
/// Decode rows one batched layer-major pass covers; the LM-head logits slot holds this many
/// vocabulary rows (32 x 248K F32 is 32 MiB), and larger decode sets split into several passes.
pub const MAX_DECODE_BATCH: usize = 32;
/// Maximum speculative draft candidates verified per decode step (`1 + MAX_MTP_DEPTH <= MAX_DECODE_BATCH`).
pub const MAX_MTP_DEPTH: usize = MAX_DECODE_BATCH - 1;
/// Target positions the draft KV cache lags behind the token it consumes.
pub const MTP_KV_OFFSET: usize = 1;

const _: () = {
    use crate::catalog;
    assert!(SIMD_LANES == catalog::METAL_SIMD_WIDTH as u64);
    assert!(ATTENTION_LANE_DIMS * SIMD_LANES == catalog::ATTENTION_MAX_HEAD_DIM as u64);
    assert!(ATTENTION_GQA_MAX_HEAD_DIM == catalog::ATTENTION_GQA_MAX_HEAD_DIM as u64);
    assert!(BIDIR_ATTENTION_LANE_DIMS * SIMD_LANES == catalog::BIDIR_ATTENTION_MAX_HEAD_DIM as u64);
    assert!(ATTENTION_BLOCK_DIMS.len() == catalog::ATTENTION_BLOCK_DIMS.len());
    let mut i = 0;
    while i < ATTENTION_BLOCK_DIMS.len() {
        assert!(ATTENTION_BLOCK_DIMS[i] as usize == catalog::ATTENTION_BLOCK_DIMS[i]);
        i += 1;
    }
};
