//! Kernel contract for multi-stream hyper-connection decoder operators.
use crate::contract::attention::KvCache;
use crate::contract::buffer::{Bf16, Buffer};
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

/// Geometry and numeric contract for one block-pooled sparse attention step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseAttentionPlan {
    /// Row-position metadata rule: `0` for per-lane decode/verify, `1` for contiguous prefill.
    pub rule: usize,
    /// Query lanes in this capture.
    pub rows: usize,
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

/// Scratch buffers for `FlashInfer` Tensor-Core QSA (`head_dim == 256`, `Fp8`/`Bf16` KV).
pub struct SparseQsaScratch<'a> {
    pub q_bf16: Buffer<'a, Bf16>,
    pub indices: Buffer<'a, i32>,
    pub token_to_req: Buffer<'a, i32>,
    pub partial_out: Buffer<'a, f32>,
    pub partial_lse: Buffer<'a, f32>,
    pub topk_tokens: usize,
    pub max_splits: usize,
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
    pub selected_blocks: Buffer<'a, i32>,
    pub selected_counts: Buffer<'a, i32>,
    pub metadata: Buffer<'a, i32>,
    pub table: Buffer<'a, i32>,
    pub flashinfer_qsa: Option<SparseQsaScratch<'a>>,
}

/// Common `[rows, streams, width]` geometry for multi-stream residual launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamShape {
    pub rows: usize,
    pub streams: usize,
    pub width: usize,
}

/// Hyper-connection operator family.
pub trait HyperConnectionOps: Send + Sync {
    /// Elementwise scalar multiplication `out[i] = x[i] * scale`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn scale_const(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        scale: f32,
    ) -> Result<()> {
        let _ = (recording, out, x, scale);
        Err(unsupported("HyperConnectionOps::scale_const"))
    }

    /// Replicate `[rows, width]` across `streams` into `[rows, streams, width]`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn stream_broadcast(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        shape: StreamShape,
    ) -> Result<()> {
        let _ = (recording, out, x, shape);
        Err(unsupported("HyperConnectionOps::stream_broadcast"))
    }

    /// Per-stream `RMSNorm` over `[rows, streams, width]` with `[streams, width]` weight.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn grouped_rms_norm(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, f32>,
        shape: StreamShape,
        epsilon: f32,
    ) -> Result<()> {
        let _ = (recording, out, x, weight, shape, epsilon);
        Err(unsupported("HyperConnectionOps::grouped_rms_norm"))
    }

    /// Collapse `streams` via `(1 / streams) * sum_s xn[s] * sigmoid(gate[s])`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn stream_gate_mean(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        xn: Buffer<'_, f32>,
        gate: Buffer<'_, f32>,
        shape: StreamShape,
    ) -> Result<()> {
        let _ = (recording, out, xn, gate, shape);
        Err(unsupported("HyperConnectionOps::stream_gate_mean"))
    }

    /// Scatter-add `res[s] + 2 * sigmoid(inject[s]) * block_out` across `streams`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn stream_scatter_add(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        residual: Buffer<'_, f32>,
        block_out: Buffer<'_, f32>,
        inject: Buffer<'_, f32>,
        shape: StreamShape,
    ) -> Result<()> {
        let _ = (recording, out, residual, block_out, inject, shape);
        Err(unsupported("HyperConnectionOps::stream_scatter_add"))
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
        out_a: Buffer<'_, f32>,
        out_b: Option<Buffer<'_, f32>>,
        x: Buffer<'_, f32>,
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
        Err(unsupported("HyperConnectionOps::scale_split_silu"))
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
        out_a: Buffer<'_, f32>,
        out_b: Buffer<'_, f32>,
        x_a: Buffer<'_, f32>,
        x_b: Buffer<'_, f32>,
        scale: f32,
        rows: usize,
        width_a: usize,
        width_b: usize,
    ) -> Result<()> {
        let _ = (
            recording, out_a, out_b, x_a, x_b, scale, rows, width_a, width_b,
        );
        Err(unsupported("HyperConnectionOps::scale_pair_silu"))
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
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, f32>,
        gate: Buffer<'_, f32>,
        shape: StreamShape,
        epsilon: f32,
    ) -> Result<()> {
        let _ = (recording, out, x, weight, gate, shape, epsilon);
        Err(unsupported("HyperConnectionOps::gated_rms_norm_sigmoid"))
    }

    /// Fused elementwise `out[i] = x[i] * sigmoid(gate[i])`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn sigmoid_mul(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        gate: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, out, x, gate);
        Err(unsupported("HyperConnectionOps::sigmoid_mul"))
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
        out: Buffer<'_, f32>,
        residual: Buffer<'_, f32>,
        moe_out: Buffer<'_, f32>,
        shexp_out: Buffer<'_, f32>,
        shexp_gate: Buffer<'_, f32>,
        inject: Buffer<'_, f32>,
        shape: StreamShape,
    ) -> Result<()> {
        let _ = (
            recording, out, residual, moe_out, shexp_out, shexp_gate, inject, shape,
        );
        Err(unsupported("HyperConnectionOps::gated_add_scatter"))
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
        Err(unsupported("HyperConnectionOps::sparse_attention"))
    }
}

fn unsupported(method: &str) -> Error {
    Error::unsupported(format!("{method} is not provided by this kernel source"))
}
