//! Kernel contract for multi-stream residual decoder operators.
use crate::contract::attention::{KvBuffers, KvCache};
use crate::contract::buffer::{Bf16, Buffer, FloatBuffer};
use crate::contract::catalog::{QSA_HEAD_DIM, QSA_MAX_QUERY_GROUP};
use crate::contract::plan::PoolDeltaPlan;
use crate::contract::recording::Recording;
use infer_core::{Error, Result};

/// Fixed ring-buffer slots retained for raw sparse-indexer keys (covers incomplete tail + max
/// speculative verify width without aliasing during rollback).
pub const QSA_RAW_RING_SLOTS: usize = 32;
/// Maximum indexer head width supported by the `qsa_*` CUDA kernels.
pub const QSA_MAX_IDX_DIM: usize = 256;
/// Maximum top-k complete blocks supported by `qsa_score_topk` shared-memory bitonic merge.
pub const QSA_MAX_TOP_BLOCKS: usize = 512;
/// Maximum attention head width supported by `qsa_attend_*` warp-per-head registers.
pub const QSA_MAX_HEAD_DIM: usize = 256;
/// Maximum KV splits used by `FlashInfer` QSA sparse paged attention (`>= 2` skips output gate).
pub const QSA_MAX_SPLITS: usize = 16;
/// Fewest KV splits of a `FlashInfer` QSA launch.
const QSA_MIN_SPLITS: usize = 2;
/// Lists one split of a block selection leaves: its blocks and their scores.
pub const SELECTION_LISTS: usize = 2;
/// Blocks a QSA launch aims to give each multiprocessor.
const QSA_BLOCKS_PER_SM: usize = 2;

/// KV splits of a Tensor-Core QSA launch over `rows`: narrow launches split the KV so that they
/// still fill the device.
#[must_use]
pub fn qsa_splits(multiprocessors: usize, rows: usize, kv_heads: usize) -> usize {
    multiprocessors
        .saturating_mul(QSA_BLOCKS_PER_SM)
        .div_ceil(rows.saturating_mul(kv_heads).max(1))
        .clamp(QSA_MIN_SPLITS, QSA_MAX_SPLITS)
}

/// Row partials that hold every launch of at most `rows` rows, `rows * qsa_splits` of the
/// largest one.
#[must_use]
pub fn qsa_partial_rows(multiprocessors: usize, rows: usize, kv_heads: usize) -> usize {
    let filling = multiprocessors
        .saturating_mul(QSA_BLOCKS_PER_SM)
        .div_ceil(kv_heads.max(1))
        .saturating_add(rows);
    filling
        .max(rows.saturating_mul(QSA_MIN_SPLITS))
        .min(rows.saturating_mul(QSA_MAX_SPLITS))
}

/// Ranges of a row's index blocks that a selection over `rows` scores apart, `1` once the rows fill
/// the device on their own.
#[must_use]
pub fn qsa_selection_splits(multiprocessors: usize, rows: usize) -> usize {
    (multiprocessors.saturating_mul(QSA_BLOCKS_PER_SM) / rows.max(1)).clamp(1, QSA_MAX_SPLITS)
}

/// Lists of `top_blocks` words behind the selections of launches of at most `rows` rows: the blocks
/// and the scores of every split of the largest split launch.
#[must_use]
pub fn qsa_selection_partials(multiprocessors: usize, rows: usize) -> usize {
    multiprocessors
        .saturating_mul(QSA_BLOCKS_PER_SM)
        .min(rows.saturating_mul(QSA_MAX_SPLITS))
        .saturating_mul(SELECTION_LISTS)
}

/// `i32` fields of one sparse attention metadata record: a row's own record under rule 0 (its
/// position in field 2), the single contiguous-run record under rule 1.
pub const QSA_METADATA_FIELDS: usize = 4;

/// Geometry and numeric contract for one block-pooled sparse attention step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseAttentionPlan {
    /// Row-position metadata rule: `0` for per-lane decode/verify, `1` for contiguous prefill.
    pub rule: usize,
    /// Query lanes in this capture.
    pub rows: usize,
    /// Sequences the rows belong to, `rows / groups` consecutive ones each. A sequence has its own
    /// row of the page table and its own raw key ring; all share the KV cache and the key pool.
    /// Contiguous prefill serves one.
    pub groups: usize,
    /// Main attention query heads.
    pub query_heads: usize,
    /// Main attention KV heads.
    pub kv_heads: usize,
    /// Main attention head dimension (`<= QSA_MAX_HEAD_DIM`).
    pub head_dim: usize,
    /// Optional sliding window (`0` = full causal).
    pub window: usize,
    /// Attention score scale (`1 / sqrt(head_dim)` or explicit).
    pub attn_scale: f32,
    /// KV page token count (must be divisible by `compress_ratio`).
    pub kv_block: usize,
    /// Indexer query heads.
    pub idx_heads: usize,
    /// Indexer head dimension (`<= QSA_MAX_IDX_DIM`).
    pub idx_dim: usize,
    /// Consecutive tokens pooled into one index block.
    pub compress_ratio: usize,
    /// Top-scoring complete blocks selected (`budget / compress_ratio`, `<= QSA_MAX_TOP_BLOCKS`).
    pub top_blocks: usize,
    /// Rotary prefix dimension applied to pooled indexer keys.
    pub rotary_dim: usize,
    /// Rotary frequency base applied to pooled indexer keys.
    pub rope_theta: f32,
    /// `RMSNorm` epsilon applied to pooled indexer keys.
    pub norm_eps: f32,
    /// Additive `RMSNorm` weight offset (`1.0` zero-centered, `0.0` pre-folded).
    pub norm_offset: f32,
}

/// Scratch buffers for `FlashInfer` Tensor-Core QSA (`head_dim == 256`, `NvFp4`/`Fp8`/`Bf16` KV).
#[derive(Clone, Copy)]
pub struct SparseQsaScratch<'a> {
    pub q_bf16: Buffer<'a, Bf16>,
    pub indices: Buffer<'a, i32>,
    pub token_to_req: Buffer<'a, i32>,
    /// Lengths of the causal launch that serves a chunk whose rows select their whole prefix,
    /// `FLASHINFER_HEADER_WORDS` long.
    pub causal_header: Buffer<'a, i32>,
    pub partial_out: Buffer<'a, f32>,
    pub partial_lse: Buffer<'a, f32>,
    pub topk_tokens: usize,
}

impl SparseQsaScratch<'_> {
    /// Whether the partials hold `splits` splits of a launch of `plan`.
    #[must_use]
    pub const fn holds(&self, plan: &SparseAttentionPlan, splits: usize) -> bool {
        let heads = splits
            .saturating_mul(plan.rows)
            .saturating_mul(plan.query_heads);
        self.partial_lse.len() >= heads
            && self.partial_out.len() >= heads.saturating_mul(plan.head_dim)
    }
}

/// Device buffers bound to one block-pooled sparse attention step.
pub struct SparseAttentionBuffers<'a> {
    pub out: Buffer<'a, f32>,
    pub query: Buffer<'a, f32>,
    pub cache: KvCache<'a>,
    pub q_idx: Buffer<'a, f32>,
    pub k_idx_raw: Buffer<'a, f32>,
    pub k_norm_weight: Buffer<'a, f32>,
    pub k_raw_ring: Buffer<'a, f32>,
    pub k_pool: Buffer<'a, Bf16>,
    /// The selection, `[rows, top_blocks]`, and room for split partials
    /// ([`qsa_selection_partials`]). A launch without that room selects each row whole.
    pub selected_blocks: Buffer<'a, i32>,
    pub selected_counts: Buffer<'a, i32>,
    pub metadata: Buffer<'a, i32>,
    pub table: Buffer<'a, i32>,
    pub flashinfer_qsa: Option<SparseQsaScratch<'a>>,
}

impl SparseAttentionPlan {
    /// Consecutive rows of one sequence.
    #[must_use]
    pub const fn group_rows(&self) -> usize {
        self.rows / self.groups
    }

    /// Whether the rows split evenly into sequences the row rule can address.
    #[must_use]
    pub const fn groups_rows(&self) -> bool {
        self.groups > 0
            && self.rows.is_multiple_of(self.groups)
            && (self.rule == 0 || self.groups == 1)
    }
}

impl SparseAttentionBuffers<'_> {
    /// Pages one sequence's row of the table holds.
    #[must_use]
    pub const fn table_width(&self, plan: &SparseAttentionPlan) -> usize {
        self.table.len() / plan.groups
    }

    /// Whether `plan` attends through Tensor-Core QSA: scratch is bound, the head geometry and
    /// KV format are the ones the kernel serves, and the cache holds whole KV blocks, since the
    /// kernel addresses complete pages only. Any other step attends through the SIMT kernels.
    #[must_use]
    pub fn tensor_core_qsa(&self, plan: &SparseAttentionPlan) -> bool {
        self.flashinfer_qsa.is_some()
            && plan.head_dim == QSA_HEAD_DIM
            && plan.kv_heads > 0
            && plan.query_heads / plan.kv_heads <= QSA_MAX_QUERY_GROUP
            && matches!(
                self.cache.buffers,
                KvBuffers::NvFp4 { .. } | KvBuffers::Fp8 { .. } | KvBuffers::Bf16 { .. }
            )
            && self.cache.rows().is_some_and(|rows| {
                plan.kv_block > 0 && rows >= plan.kv_block && rows.is_multiple_of(plan.kv_block)
            })
    }

    /// `i32` metadata a step of `plan` reads: one record per row under rule 0, one otherwise.
    #[must_use]
    pub const fn metadata_len(plan: &SparseAttentionPlan) -> usize {
        if plan.rule == 0 {
            plan.rows.saturating_mul(QSA_METADATA_FIELDS)
        } else {
            QSA_METADATA_FIELDS
        }
    }
}

/// Vector lane width for `float4` elementwise stream-residual kernels.
pub const STREAM_VEC4: usize = 4;
/// Four-element groups each scatter-norm row thread holds (`HC_NORM_QUADS` in `hc.cuh`).
const SCATTER_NORM_QUADS: usize = 2;
/// Warp width used to round scatter-norm block sizes.
const SCATTER_NORM_WARP: usize = 32;
/// Maximum threads per block for `hc_scatter_norm`.
const SCATTER_NORM_MAX_THREADS: usize = 1024;
/// Head dimension supported by the fused GDN lane-verify kernels.
const GDN_VERIFY_DIM: usize = 128;

/// Whether `hc_scatter_norm` supports a per-stream hidden width `hidden`.
#[must_use]
pub const fn scatter_norm_width_supported(hidden: usize) -> bool {
    let threads = hidden
        .div_ceil(STREAM_VEC4 * SCATTER_NORM_QUADS)
        .next_multiple_of(SCATTER_NORM_WARP);
    hidden > 0 && hidden.is_multiple_of(STREAM_VEC4) && threads <= SCATTER_NORM_MAX_THREADS
}

/// Whether the inline-staged causal convolution verify kernel accepts `(slots, lanes, channels)`.
#[must_use]
pub const fn conv_verify_staged_supported(slots: usize, lanes: usize, channels: usize) -> bool {
    slots > 0 && lanes > 0 && channels > 0 && channels.is_multiple_of(STREAM_VEC4)
}

/// Whether the inline-staged GDN delta verify kernel accepts `plan`.
#[must_use]
pub const fn delta_verify_staged_supported(plan: &PoolDeltaPlan) -> bool {
    plan.dim == GDN_VERIFY_DIM
        && plan.slots != 0
        && plan.lanes != 0
        && plan.key_heads != 0
        && plan.value_heads != 0
        && plan.key_run != 0
}

/// Common `[rows, streams, width]` geometry for multi-stream residual launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamShape {
    pub rows: usize,
    pub streams: usize,
    pub width: usize,
}

/// What a fused scatter and norm reads and writes.
#[derive(Clone, Copy, Debug)]
pub struct ScatterNormBuffers<'a> {
    /// The residual after the scatter, `[rows, streams, width]`.
    pub updated: FloatBuffer<'a>,
    /// `updated`, normalized per stream.
    pub normalized: FloatBuffer<'a>,
    /// The residual before the scatter.
    pub residual: FloatBuffer<'a>,
    /// The block output `[rows, width]` added to every stream.
    pub block: FloatBuffer<'a>,
    /// A shared output `[rows, width]` and its gate logit `[rows]`, added to `block`.
    pub shared: Option<(FloatBuffer<'a>, FloatBuffer<'a>)>,
    /// Injection logits `[rows, streams]`; `None` adds the block with weight one.
    pub inject: Option<FloatBuffer<'a>>,
    /// Norm weights `[streams, width]` and the offset added to each.
    pub weight: (Buffer<'a, f32>, f32),
}

/// Stream-residual operator family.
pub trait StreamResidualOps: Send + Sync {
    /// Elementwise scalar multiplication `out[i] = x[i] * scale`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn scale_const(
        &self,
        recording: &Recording<'_>,
        out: FloatBuffer<'_>,
        x: FloatBuffer<'_>,
        scale: f32,
    ) -> Result<()> {
        let _ = (recording, out, x, scale);
        Err(unsupported("StreamResidualOps::scale_const"))
    }

    /// Replicate `[rows, width]` across `streams` into `[rows, streams, width]`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn stream_broadcast(
        &self,
        recording: &Recording<'_>,
        out: FloatBuffer<'_>,
        x: FloatBuffer<'_>,
        shape: StreamShape,
    ) -> Result<()> {
        let _ = (recording, out, x, shape);
        Err(unsupported("StreamResidualOps::stream_broadcast"))
    }

    /// Per-stream `RMSNorm` over `[rows, streams, width]` with `[streams, width]` weight.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn grouped_rms_norm(
        &self,
        recording: &Recording<'_>,
        out: FloatBuffer<'_>,
        x: FloatBuffer<'_>,
        weight: Buffer<'_, f32>,
        shape: StreamShape,
        epsilon: f32,
    ) -> Result<()> {
        let _ = (recording, out, x, weight, shape, epsilon);
        Err(unsupported("StreamResidualOps::grouped_rms_norm"))
    }

    /// Collapse `streams` via `(1 / streams) * sum_s xn[s] * sigmoid(gate[s])`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn stream_gate_mean(
        &self,
        recording: &Recording<'_>,
        out: FloatBuffer<'_>,
        xn: FloatBuffer<'_>,
        gate: FloatBuffer<'_>,
        shape: StreamShape,
    ) -> Result<()> {
        let _ = (recording, out, xn, gate, shape);
        Err(unsupported("StreamResidualOps::stream_gate_mean"))
    }

    /// Scatter-add `res[s] + 2 * sigmoid(inject[s]) * block_out` across `streams`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn stream_scatter_add(
        &self,
        recording: &Recording<'_>,
        out: FloatBuffer<'_>,
        residual: FloatBuffer<'_>,
        block_out: FloatBuffer<'_>,
        inject: FloatBuffer<'_>,
        shape: StreamShape,
    ) -> Result<()> {
        let _ = (recording, out, residual, block_out, inject, shape);
        Err(unsupported("StreamResidualOps::stream_scatter_add"))
    }

    /// Fused `scale_const` + optional `split` + `silu` on the leading `split_a` columns.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused kernel binds two outputs, input, scalar, and split geometry"
    )]
    fn scale_split_silu(
        &self,
        recording: &Recording<'_>,
        out_a: FloatBuffer<'_>,
        out_b: Option<FloatBuffer<'_>>,
        x: FloatBuffer<'_>,
        scale: f32,
        rows: usize,
        total_width: usize,
        split_a: usize,
    ) -> Result<()> {
        let _ = (
            recording,
            out_a,
            out_b,
            x,
            scale,
            rows,
            total_width,
            split_a,
        );
        Err(unsupported("StreamResidualOps::scale_split_silu"))
    }

    /// Fused `out_a = silu(x_a * scale)` and `out_b = x_b * scale` in one launch.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused kernel binds two outputs, two inputs, scalar and geometry"
    )]
    fn scale_pair_silu(
        &self,
        recording: &Recording<'_>,
        out_a: FloatBuffer<'_>,
        out_b: FloatBuffer<'_>,
        x_a: FloatBuffer<'_>,
        x_b: FloatBuffer<'_>,
        scale: f32,
        rows: usize,
        width_a: usize,
        width_b: usize,
    ) -> Result<()> {
        let _ = (
            recording, out_a, out_b, x_a, x_b, scale, rows, width_a, width_b,
        );
        Err(unsupported("StreamResidualOps::scale_pair_silu"))
    }

    /// Fused per-head `RMSNorm(x, weight, eps) * sigmoid(z)`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused gated norm binds output, input, weight, gate, shape and epsilon"
    )]
    fn gated_rms_norm_sigmoid(
        &self,
        recording: &Recording<'_>,
        out: FloatBuffer<'_>,
        x: FloatBuffer<'_>,
        weight: Buffer<'_, f32>,
        gate: FloatBuffer<'_>,
        shape: StreamShape,
        epsilon: f32,
    ) -> Result<()> {
        let _ = (recording, out, x, weight, gate, shape, epsilon);
        Err(unsupported("StreamResidualOps::gated_rms_norm_sigmoid"))
    }

    /// Fused elementwise `out[i] = x[i] * sigmoid(gate[i])`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn sigmoid_mul(
        &self,
        recording: &Recording<'_>,
        out: FloatBuffer<'_>,
        x: FloatBuffer<'_>,
        gate: FloatBuffer<'_>,
    ) -> Result<()> {
        let _ = (recording, out, x, gate);
        Err(unsupported("StreamResidualOps::sigmoid_mul"))
    }

    /// Fused `res + 2 * sigmoid(inject) * (moe_out + sigmoid(shexp_gate) * shexp_out)`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused residual scatter binds output, residual, MoE, shared expert, gates and shape"
    )]
    fn gated_add_scatter(
        &self,
        recording: &Recording<'_>,
        out: FloatBuffer<'_>,
        residual: FloatBuffer<'_>,
        moe_out: FloatBuffer<'_>,
        shexp_out: FloatBuffer<'_>,
        shexp_gate: FloatBuffer<'_>,
        inject: FloatBuffer<'_>,
        shape: StreamShape,
    ) -> Result<()> {
        let _ = (
            recording, out, residual, moe_out, shexp_out, shexp_gate, inject, shape,
        );
        Err(unsupported("StreamResidualOps::gated_add_scatter"))
    }

    /// Whether the backend provides the fused `scatter_norm` kernel on this device.
    fn supports_scatter_norm(&self) -> bool {
        false
    }

    /// Fused stream scatter add and grouped RMS norm of its result: writes the updated residual
    /// and its normalized form while reading the residual once. The updated residual may share
    /// storage with the old one. Returns whether the backend covers the shape.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn scatter_norm(
        &self,
        recording: &Recording<'_>,
        buffers: ScatterNormBuffers<'_>,
        shape: StreamShape,
        epsilon: f32,
    ) -> Result<bool> {
        let _ = (recording, buffers, shape, epsilon);
        Ok(false)
    }

    /// Block-pooled sparse causal attention: update indexer K-pool, score & select top blocks,
    /// and attend over selected blocks plus the incomplete trailing tokens.
    /// # Errors
    /// Fails when buffer extents or geometry invariants are invalid or the launch is rejected.
    fn sparse_attention(
        &self,
        recording: &Recording<'_>,
        plan: SparseAttentionPlan,
        buffers: SparseAttentionBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("StreamResidualOps::sparse_attention"))
    }
}

fn unsupported(method: &str) -> Error {
    Error::unsupported(format!("{method} is not provided by this kernel source"))
}
