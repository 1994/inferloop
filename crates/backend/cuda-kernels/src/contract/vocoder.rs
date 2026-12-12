//! Kernel contract for streaming causal neural vocoders in BF16 storage with F32 accumulation.
use crate::contract::buffer::{Bf16, Buffer};
use infer_core::{Error, Result};

/// Maximum head dimension supported by the sliding-window vocoder attention kernel.
pub const VOCODER_MAX_HEAD_DIM: usize = 256;

/// Dimensions and rotary parameters for vocoder pre-transformer KV append and sliding attention.
#[derive(Clone, Copy, Debug)]
pub struct VocoderAttnSpec {
    pub frames: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub window: usize,
    pub pos_offset: usize,
    pub rope_theta: f64,
}

/// Device buffers for [`Vocoder::qkv_rope_kv_append`].
pub struct VocoderQkvBuffers<'a> {
    pub q_out: Buffer<'a, Bf16>,
    pub k_ring: Buffer<'a, Bf16>,
    pub v_ring: Buffer<'a, Bf16>,
    pub qkv: Buffer<'a, Bf16>,
}

/// Streaming causal vocoder kernels launched directly on a device stream.
pub trait Vocoder: Send + Sync {
    /// Gather `num_quantizers` embeddings per frame from `table` and average them into `out`.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn embed_mean(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        table: Buffer<'_, Bf16>,
        codes: Buffer<'_, u32>,
        (frames, num_quantizers, codebook_size, hidden): (usize, usize, usize, usize),
    ) -> Result<()> {
        let _ = (
            stream,
            out,
            table,
            codes,
            frames,
            num_quantizers,
            codebook_size,
            hidden,
        );
        Err(unsupported("Vocoder::embed_mean"))
    }

    /// `RMSNorm` over BF16 rows without weight offset.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn rmsnorm(
        &self,
        stream: usize,
        (out, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        weight: Buffer<'_, Bf16>,
        (rows, dim): (usize, usize),
        eps: f32,
    ) -> Result<()> {
        let _ = (stream, out, x, weight, rows, dim, eps);
        Err(unsupported("Vocoder::rmsnorm"))
    }

    /// Split fused QKV, apply half-split 1D `RoPE` starting at `pos_offset`, and write `K`/`V`
    /// into the sliding-window ring buffers.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn qkv_rope_kv_append(
        &self,
        stream: usize,
        buffers: VocoderQkvBuffers<'_>,
        spec: VocoderAttnSpec,
    ) -> Result<()> {
        let _ = (stream, buffers, spec);
        Err(unsupported("Vocoder::qkv_rope_kv_append"))
    }

    /// Causal sliding-window attention reading from ring buffers `[window, kv_heads, head_dim]`.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn sliding_attention(
        &self,
        stream: usize,
        (out, q, k_ring, v_ring): (
            Buffer<'_, Bf16>,
            Buffer<'_, Bf16>,
            Buffer<'_, Bf16>,
            Buffer<'_, Bf16>,
        ),
        spec: VocoderAttnSpec,
        scale: f32,
    ) -> Result<()> {
        let _ = (stream, out, q, k_ring, v_ring, spec, scale);
        Err(unsupported("Vocoder::sliding_attention"))
    }

    /// Update `residual += scale * (x + bias)` in place (`bias` optional).
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn layer_scale_add(
        &self,
        stream: usize,
        (residual, x, scale): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        bias: Option<Buffer<'_, Bf16>>,
        (rows, dim): (usize, usize),
    ) -> Result<()> {
        let _ = (stream, residual, x, scale, bias, rows, dim);
        Err(unsupported("Vocoder::layer_scale_add"))
    }

    /// Fused `silu(gate) * up` over `[rows, 2 * inter]` rows.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn swiglu(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        gate_up: Buffer<'_, Bf16>,
        (rows, inter): (usize, usize),
    ) -> Result<()> {
        let _ = (stream, out, gate_up, rows, inter);
        Err(unsupported("Vocoder::swiglu"))
    }

    /// Depthwise causal 1-D convolution over carried `tail` concatenated with `x`.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn causal_dwconv1d(
        &self,
        stream: usize,
        (out, tail, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (weight, bias): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (len, channels, kernel, dilation): (usize, usize, usize, usize),
    ) -> Result<()> {
        let _ = (
            stream, out, tail, x, weight, bias, len, channels, kernel, dilation,
        );
        Err(unsupported("Vocoder::causal_dwconv1d"))
    }

    /// Unfold `[tail | x]` into `[len, kernel * in_channels]` rows for causal 1-D convolution.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn im2col_causal_1d(
        &self,
        stream: usize,
        (col, tail, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (len, in_channels, kernel, dilation): (usize, usize, usize, usize),
    ) -> Result<()> {
        let _ = (stream, col, tail, x, len, in_channels, kernel, dilation);
        Err(unsupported("Vocoder::im2col_causal_1d"))
    }

    /// Compute the next `[tail_len, channels]` left tail into `dst_tail` from `[src_tail | x]`.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn update_tail(
        &self,
        stream: usize,
        (dst_tail, src_tail, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (tail_len, len, channels): (usize, usize, usize),
    ) -> Result<()> {
        let _ = (stream, dst_tail, src_tail, x, tail_len, len, channels);
        Err(unsupported("Vocoder::update_tail"))
    }

    /// Pack consecutive `(left, right)` input frame pairs `[L_pairs, 2 * in_channels]` for overlap
    /// causal transposed convolution (`kernel == 2 * stride`).
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn transconv_pair_pack(
        &self,
        stream: usize,
        (pairs, prev_x, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (len, in_channels): (usize, usize),
        has_prev: bool,
    ) -> Result<()> {
        let _ = (stream, pairs, prev_x, x, len, in_channels, has_prev);
        Err(unsupported("Vocoder::transconv_pair_pack"))
    }

    /// Channel-wise `SnakeBeta` activation with optional pre-added bias.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn snake_beta(
        &self,
        stream: usize,
        (out, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        bias: Option<Buffer<'_, Bf16>>,
        (alpha, beta): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (rows, channels): (usize, usize),
    ) -> Result<()> {
        let _ = (stream, out, x, bias, alpha, beta, rows, channels);
        Err(unsupported("Vocoder::snake_beta"))
    }

    /// Update `residual += x + bias` in place over `[rows, channels]`.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn bias_add_residual(
        &self,
        stream: usize,
        (residual, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        bias: Buffer<'_, Bf16>,
        (rows, channels): (usize, usize),
    ) -> Result<()> {
        let _ = (stream, residual, x, bias, rows, channels);
        Err(unsupported("Vocoder::bias_add_residual"))
    }

    /// Compute the final `out_channels == 1` causal 1-D convolution, add bias, clamp, and write
    /// F32 PCM samples `[len]`.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn final_causal_conv1d_pcm(
        &self,
        stream: usize,
        (pcm_out, tail, x): (Buffer<'_, f32>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (weight, bias): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (len, in_channels, kernel): (usize, usize, usize),
        clamp_abs: f32,
    ) -> Result<()> {
        let _ = (
            stream,
            pcm_out,
            tail,
            x,
            weight,
            bias,
            len,
            in_channels,
            kernel,
            clamp_abs,
        );
        Err(unsupported("Vocoder::final_causal_conv1d_pcm"))
    }
}

fn unsupported(name: &str) -> Error {
    Error::unsupported(format!("CUDA kernel {name} is not provided by this source"))
}
