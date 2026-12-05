//! Kernel contract for packed bidirectional encoder execution in BF16 storage with F32
//! accumulation.
use crate::contract::buffer::{Bf16, Buffer};
use infer_core::{Error, Result};

/// Maximum head dimension supported by the fused QKV norm + `RoPE` and bidirectional attention
/// kernels.
pub const ENCODER_MAX_HEAD_DIM: usize = 512;
/// Query row tile size of the bidirectional `FlashAttention` worklist (`Br = 64`).
pub const ENCODER_ATTN_BR: usize = 64;

/// Dimensions and rotary parameters for fused QKV split, `RMSNorm`, and half-split `RoPE`.
#[derive(Clone, Copy, Debug)]
pub struct EncoderQkvNormRope {
    pub rows: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub theta: f32,
    pub eps: f32,
}

/// Output and weight buffers for [`Encoder::qkv_norm_rope`].
pub struct EncoderQkvBuffers<'a> {
    pub q_out: Buffer<'a, Bf16>,
    pub k_out: Buffer<'a, Bf16>,
    pub v_out: Buffer<'a, Bf16>,
    pub qkv: Buffer<'a, Bf16>,
    pub q_norm: Buffer<'a, Bf16>,
    pub k_norm: Buffer<'a, Bf16>,
    pub pos_ids: Buffer<'a, u32>,
}

/// Dimensions and masking parameters for packed bidirectional `FlashAttention`.
#[derive(Clone, Copy, Debug)]
pub struct EncoderAttentionSpec {
    pub rows: usize,
    pub num_tiles: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub window: usize,
    pub scale: f32,
}

/// Device buffers for [`Encoder::bidirectional_attention`].
pub struct EncoderAttentionBuffers<'a> {
    pub out: Buffer<'a, Bf16>,
    pub q: Buffer<'a, Bf16>,
    pub k: Buffer<'a, Bf16>,
    pub v: Buffer<'a, Bf16>,
    pub cu_seqlens: Buffer<'a, u32>,
    pub work_seq: Buffer<'a, u32>,
    pub work_qtile: Buffer<'a, u32>,
}

/// Sequence pooling mode for [`Encoder::pool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderPoolMode {
    Mean,
    Last,
}

/// Packed bidirectional encoder kernels launched directly on a device stream.
pub trait Encoder: Send + Sync {
    /// Gather BF16 token embeddings and multiply by `scale`.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn embed_scale(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        table: Buffer<'_, Bf16>,
        tokens: Buffer<'_, u32>,
        (rows, hidden, vocab_size): (usize, usize, usize),
        scale: f32,
    ) -> Result<()> {
        let _ = (stream, out, table, tokens, rows, hidden, vocab_size, scale);
        Err(unsupported("Encoder::embed_scale"))
    }

    /// `RMSNorm` on BF16 rows with optional `pre_scale` and learned weight (no +1 offset).
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn rmsnorm(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        weight: Buffer<'_, Bf16>,
        (rows, dim): (usize, usize),
        (pre_scale, eps): (f32, f32),
    ) -> Result<()> {
        let _ = (stream, out, x, weight, rows, dim, pre_scale, eps);
        Err(unsupported("Encoder::rmsnorm"))
    }

    /// Fused `residual = (residual + rmsnorm(x, weight, eps)) * scalar`.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn post_norm_residual(
        &self,
        stream: usize,
        (residual, x, weight): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        layer_scalar: Option<Buffer<'_, Bf16>>,
        (rows, dim): (usize, usize),
        eps: f32,
    ) -> Result<()> {
        let _ = (stream, residual, x, weight, layer_scalar, rows, dim, eps);
        Err(unsupported("Encoder::post_norm_residual"))
    }

    /// Fused `residual = (residual + rmsnorm(x, post_weight, eps)) * scalar` followed by
    /// `next_normed = rmsnorm(residual, next_weight, eps)` without re-reading `residual` from HBM.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn post_norm_res_rmsnorm(
        &self,
        stream: usize,
        (residual, next_normed, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (post_weight, next_weight): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        layer_scalar: Option<Buffer<'_, Bf16>>,
        (rows, dim): (usize, usize),
        eps: f32,
    ) -> Result<()> {
        let _ = (
            stream,
            residual,
            next_normed,
            x,
            post_weight,
            next_weight,
            layer_scalar,
            rows,
            dim,
            eps,
        );
        Err(unsupported("Encoder::post_norm_res_rmsnorm"))
    }

    /// Fused QKV split + per-head norm (Q/K scaled, V unit) + half-split `RoPE` on Q/K.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn qkv_norm_rope(
        &self,
        stream: usize,
        buffers: EncoderQkvBuffers<'_>,
        spec: EncoderQkvNormRope,
    ) -> Result<()> {
        let _ = (stream, buffers, spec);
        Err(unsupported("Encoder::qkv_norm_rope"))
    }

    /// Fused `gelu_pytorch_tanh(gate) * up` on `[rows, 2 * inter]`.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn gelu_tanh_mul(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        gate_up: Buffer<'_, Bf16>,
        (rows, inter): (usize, usize),
    ) -> Result<()> {
        let _ = (stream, out, gate_up, rows, inter);
        Err(unsupported("Encoder::gelu_tanh_mul"))
    }

    /// Fused `gelu_pytorch_tanh(gate) * ple_all[:, layer_idx, :]`.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn ple_gate_mul(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        gate: Buffer<'_, Bf16>,
        ple_all: Buffer<'_, Bf16>,
        (rows, num_layers, layer_idx, hidden): (usize, usize, usize, usize),
    ) -> Result<()> {
        let _ = (
            stream, out, gate, ple_all, rows, num_layers, layer_idx, hidden,
        );
        Err(unsupported("Encoder::ple_gate_mul"))
    }

    /// Packed bidirectional `FlashAttention` (`head_dim` 256 sliding or 512 full).
    /// # Errors
    /// Fails on buffer extent mismatches, unsupported head dimensions, or launch failures.
    fn bidirectional_attention(
        &self,
        stream: usize,
        buffers: EncoderAttentionBuffers<'_>,
        spec: EncoderAttentionSpec,
    ) -> Result<()> {
        let _ = (stream, buffers, spec);
        Err(unsupported("Encoder::bidirectional_attention"))
    }

    /// Sequence pooling over packed `[total_tokens, hidden]` -> `[batch_size, hidden]`.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn pool(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        cu_seqlens: Buffer<'_, u32>,
        (total_rows, batch_size, hidden): (usize, usize, usize),
        mode: EncoderPoolMode,
    ) -> Result<()> {
        let _ = (
            stream, out, x, cu_seqlens, total_rows, batch_size, hidden, mode,
        );
        Err(unsupported("Encoder::pool"))
    }

    /// Add 2D patch position embeddings `pos_table[0, x] + pos_table[1, y]` into `h` in place.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn vision_add_pos(
        &self,
        stream: usize,
        h: Buffer<'_, Bf16>,
        pos_table: Buffer<'_, Bf16>,
        pos_xy: Buffer<'_, u32>,
        (num_patches, hidden, pos_embed_size): (usize, usize, usize),
    ) -> Result<()> {
        let _ = (
            stream,
            h,
            pos_table,
            pos_xy,
            num_patches,
            hidden,
            pos_embed_size,
        );
        Err(unsupported("Encoder::vision_add_pos"))
    }

    /// Fused vision QKV split + per-head norm + 2D axial `RoPE` (`head_dim = 64`).
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn vision_qkv_rope2d(
        &self,
        stream: usize,
        buffers: EncoderQkvBuffers<'_>,
        spec: EncoderQkvNormRope,
    ) -> Result<()> {
        let _ = (stream, buffers, spec);
        Err(unsupported("Encoder::vision_qkv_rope2d"))
    }

    /// Fused 2D spatial `k_pool x k_pool` average pool + `sqrt(hidden)` scale + unit `RMSNorm`.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn vision_pool_unit_norm(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        h: Buffer<'_, Bf16>,
        (ph, pw, k_pool, hidden): (usize, usize, usize, usize),
        (scale, eps): (f32, f32),
    ) -> Result<()> {
        let _ = (stream, out, h, ph, pw, k_pool, hidden, scale, eps);
        Err(unsupported("Encoder::vision_pool_unit_norm"))
    }

    /// Scatter `[count, hidden]` BF16 rows into `dst` starting at `start_row`.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn scatter_rows(
        &self,
        stream: usize,
        dst: Buffer<'_, Bf16>,
        src: Buffer<'_, Bf16>,
        (start_row, count, hidden): (usize, usize, usize),
    ) -> Result<()> {
        let _ = (stream, dst, src, start_row, count, hidden);
        Err(unsupported("Encoder::scatter_rows"))
    }
}

fn unsupported(name: &str) -> Error {
    Error::unsupported(format!("CUDA kernel {name} is not provided by this source"))
}
