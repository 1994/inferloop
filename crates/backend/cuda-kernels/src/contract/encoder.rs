//! Kernel contract for packed bidirectional encoder execution in BF16 storage with F32
//! accumulation.
use crate::contract::buffer::{Bf16, Buffer};
use infer_core::{Error, Result};

/// Maximum head dimension supported by the fused QKV norm + `RoPE` and bidirectional attention
/// kernels.
pub const ENCODER_MAX_HEAD_DIM: usize = 512;
/// Query row tile size of the bidirectional `FlashAttention` worklist (`Br = 64`).
pub const ENCODER_ATTN_BR: usize = 64;
/// Warp counts per CTA for vision 2D `RoPE` packing.
const VISION_ROPE_WARPS_4: usize = 4;
const VISION_ROPE_WARPS_8: usize = 8;
/// Threads per CUDA warp.
const CUDA_WARP_THREADS: u32 = 32;
/// Supported 1D encoder block widths in threads.
const BLOCK_THREADS_128: u32 = 128;
const BLOCK_THREADS_256: u32 = 256;
const BLOCK_THREADS_512: u32 = 512;

/// Query-tile layout for packed bidirectional `FlashAttention`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum EncoderAttentionTile {
    /// Larger query rows per CTA (`Br = 64` for `head_dim` 64/256, `Br = 32` for 512): higher K/V
    /// reuse per CTA.
    #[default]
    Wide,
    /// Compact query rows per CTA (`Br = 32` for `head_dim` 64/256, `Br = 16` for 512): 2x CTAs
    /// and smaller shared-memory footprint for higher SM occupancy.
    Compact,
}

/// The implementation that runs packed bidirectional attention.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum EncoderAttentionKernel {
    /// The project's `FlashAttention-2` tiles in `encoder-ops`, every head dimension and window.
    #[default]
    Native,
    /// CUTLASS fused multi-head attention (`cutlass-fmha`): `head_dim` 64, full attention only.
    CutlassFmha,
}

/// One packed bidirectional attention selection: the implementation and its query tile. Both
/// implementations read the same query-tile work list, so the tile fixes its row height.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct EncoderAttentionChoice {
    pub kernel: EncoderAttentionKernel,
    pub tile: EncoderAttentionTile,
}

/// Thread-block cooperation and vector load width for fused `RMSNorm` and post-norm-residual ops.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum EncoderNormVariant {
    /// One row per 256-thread CTA (8 warps, 32-bit paired BF16 loads).
    #[default]
    Block256,
    /// One row per 128-thread CTA (4 warps, 64-bit `uint2` 4-BF16 loads up to `dim = 1024`).
    Block128Vec,
    /// Two rows per 256-thread CTA (two independent 128-thread sub-blocks, 64-bit `uint2` loads).
    Paired256Vec,
}

/// Parallelism granularity for fused text QKV split + per-head `RMSNorm` + half-split `RoPE`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum EncoderQkvVariant {
    /// One 256-thread CTA per token row, reusing `RoPE` trig and norm weights across all heads.
    #[default]
    RowBlock,
    /// One CTA per `(row, head)` (`128` threads for `head_dim = 256`, `256` otherwise), increasing
    /// grid parallelism for short batches and wide-SM GPUs.
    HeadBlock,
}

/// Warps packed into one CTA for fused vision QKV + 2D axial `RoPE` (`head_dim = 64`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum EncoderVisionRopeWarps {
    /// One warp (`32` threads) per CTA.
    #[default]
    Warps1,
    /// Four warps (`128` threads) per CTA.
    Warps4,
    /// Eight warps (`256` threads) per CTA.
    Warps8,
}

impl EncoderVisionRopeWarps {
    /// Number of warps launched per CTA.
    #[must_use]
    pub const fn warps(self) -> usize {
        match self {
            Self::Warps1 => 1,
            Self::Warps4 => VISION_ROPE_WARPS_4,
            Self::Warps8 => VISION_ROPE_WARPS_8,
        }
    }

    /// Number of threads launched per CTA.
    #[must_use]
    pub const fn threads(self) -> u32 {
        match self {
            Self::Warps1 => CUDA_WARP_THREADS,
            Self::Warps4 => BLOCK_THREADS_128,
            Self::Warps8 => BLOCK_THREADS_256,
        }
    }
}

/// Thread-block width for 1D elementwise and pooling encoder kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum EncoderBlockThreads {
    /// 128 threads per CTA.
    Threads128,
    /// 256 threads per CTA.
    #[default]
    Threads256,
    /// 512 threads per CTA.
    Threads512,
}

impl EncoderBlockThreads {
    /// Number of threads per CTA.
    #[must_use]
    pub const fn threads(self) -> u32 {
        match self {
            Self::Threads128 => BLOCK_THREADS_128,
            Self::Threads256 => BLOCK_THREADS_256,
            Self::Threads512 => BLOCK_THREADS_512,
        }
    }
}

/// Dimensions and rotary parameters for fused QKV split, `RMSNorm`, and half-split `RoPE`.
#[derive(Clone, Copy, Debug)]
pub struct EncoderQkvNormRope {
    pub rows: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub theta: f32,
    pub eps: f32,
    pub variant: EncoderQkvVariant,
    pub vision_warps: EncoderVisionRopeWarps,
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

/// A 2-D convolution over `maps` channel-last feature maps `[height, width, channels]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv2dGeometry {
    pub maps: usize,
    pub height: usize,
    pub width: usize,
    pub channels: usize,
    /// `[height, width]` of the kernel, the stride and the zero padding on each side.
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
}

impl Conv2dGeometry {
    /// Output `[height, width]`: `(input + 2 * padding - kernel) / stride + 1` on each axis.
    ///
    /// # Errors
    /// Rejects a zero stride or a kernel larger than the padded input.
    pub fn output(&self) -> Result<[usize; 2]> {
        let axis = |input: usize, axis: usize| {
            let padded = input
                .checked_add(2 * self.padding[axis])
                .ok_or_else(|| Error::invalid("convolution extent overflow"))?;
            if self.stride[axis] == 0 || self.kernel[axis] == 0 || padded < self.kernel[axis] {
                return Err(Error::invalid("convolution geometry"));
            }
            Ok((padded - self.kernel[axis]) / self.stride[axis] + 1)
        };
        Ok([axis(self.height, 0)?, axis(self.width, 1)?])
    }

    /// Columns of one im2col row: `channels * kernel_height * kernel_width`.
    ///
    /// # Errors
    /// Rejects an overflowing column count.
    pub fn columns(&self) -> Result<usize> {
        self.channels
            .checked_mul(self.kernel[0])
            .and_then(|c| c.checked_mul(self.kernel[1]))
            .ok_or_else(|| Error::invalid("convolution column overflow"))
    }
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
    pub choice: EncoderAttentionChoice,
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
    /// Content digest of the loaded encoder PTX module, used to key machine-local tuning records.
    /// # Errors
    /// Fails when this kernel source does not provide encoder kernels.
    fn ptx_fingerprint(&self) -> Result<String> {
        Err(unsupported("Encoder::ptx_fingerprint"))
    }

    /// Preload the encoder PTX module on this device outside CUDA stream capture.
    /// # Errors
    /// Fails when the device cannot load the encoder PTX module.
    fn preload(&self) -> Result<()> {
        Err(unsupported("Encoder::preload"))
    }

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
        (scale, block_threads): (f32, EncoderBlockThreads),
    ) -> Result<()> {
        let _ = (
            stream,
            out,
            table,
            tokens,
            rows,
            hidden,
            vocab_size,
            scale,
            block_threads,
        );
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
        (pre_scale, eps, variant): (f32, f32, EncoderNormVariant),
    ) -> Result<()> {
        let _ = (stream, out, x, weight, rows, dim, pre_scale, eps, variant);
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
        (eps, variant): (f32, EncoderNormVariant),
    ) -> Result<()> {
        let _ = (
            stream,
            residual,
            x,
            weight,
            layer_scalar,
            rows,
            dim,
            eps,
            variant,
        );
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
        (eps, variant): (f32, EncoderNormVariant),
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
            variant,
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
        block_threads: EncoderBlockThreads,
    ) -> Result<()> {
        let _ = (stream, out, gate_up, rows, inter, block_threads);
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
        block_threads: EncoderBlockThreads,
    ) -> Result<()> {
        let _ = (
            stream,
            out,
            gate,
            ple_all,
            rows,
            num_layers,
            layer_idx,
            hidden,
            block_threads,
        );
        Err(unsupported("Encoder::ple_gate_mul"))
    }

    /// Packed bidirectional `FlashAttention` (`head_dim` 64 vision, 256 sliding, or 512 full).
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
        (mode, block_threads): (EncoderPoolMode, EncoderBlockThreads),
    ) -> Result<()> {
        let _ = (
            stream,
            out,
            x,
            cu_seqlens,
            total_rows,
            batch_size,
            hidden,
            mode,
            block_threads,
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
        block_threads: EncoderBlockThreads,
    ) -> Result<()> {
        let _ = (
            stream,
            h,
            pos_table,
            pos_xy,
            num_patches,
            hidden,
            pos_embed_size,
            block_threads,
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
        block_threads: EncoderBlockThreads,
    ) -> Result<()> {
        let _ = (stream, dst, src, start_row, count, hidden, block_threads);
        Err(unsupported("Encoder::scatter_rows"))
    }

    /// Layer normalization of BF16 rows with a learned weight and bias (biased variance).
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn layernorm_bias(
        &self,
        stream: usize,
        (out, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (weight, bias): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (rows, dim): (usize, usize),
        eps: f32,
    ) -> Result<()> {
        let _ = (stream, out, x, weight, bias, rows, dim, eps);
        Err(unsupported("Encoder::layernorm_bias"))
    }

    /// Exact (erf) GELU of `count` BF16 values.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn gelu_erf(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        count: usize,
    ) -> Result<()> {
        let _ = (stream, out, x, count);
        Err(unsupported("Encoder::gelu_erf"))
    }

    /// Add a learned `[dim]` vector to every one of `rows` BF16 rows.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn bias_add(
        &self,
        stream: usize,
        (out, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        bias: Buffer<'_, Bf16>,
        (rows, dim): (usize, usize),
    ) -> Result<()> {
        let _ = (stream, out, x, bias, rows, dim);
        Err(unsupported("Encoder::bias_add"))
    }

    /// Elementwise sum of `count` BF16 values.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn add(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        (a, b): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        count: usize,
    ) -> Result<()> {
        let _ = (stream, out, a, b, count);
        Err(unsupported("Encoder::add"))
    }

    /// im2col of channel-last maps: one row per output position, columns in the
    /// `(channel, kernel row, kernel column)` order of a convolution weight.
    /// # Errors
    /// Fails on invalid geometry, buffer extent mismatches or kernel launch failures.
    fn im2col(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        geometry: Conv2dGeometry,
    ) -> Result<()> {
        let _ = (stream, out, x, geometry);
        Err(unsupported("Encoder::im2col"))
    }

    /// Token rows from channel-last maps `[maps, height, width, channels]`: row `n * width + w`
    /// holds that time step's values in `(channel, height)` order.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn map_tokens(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        (maps, height, width, channels): (usize, usize, usize, usize),
    ) -> Result<()> {
        let _ = (stream, out, x, maps, height, width, channels);
        Err(unsupported("Encoder::map_tokens"))
    }

    /// Tanh-approximated GELU of `count` BF16 values.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn gelu_tanh(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        count: usize,
    ) -> Result<()> {
        let _ = (stream, out, x, count);
        Err(unsupported("Encoder::gelu_tanh"))
    }

    /// `SiLU` activation of `count` BF16 values.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn silu(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        count: usize,
    ) -> Result<()> {
        let _ = (stream, out, x, count);
        Err(unsupported("Encoder::silu"))
    }

    /// Convert `count` F32 values to BF16 on device.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn f32_to_bf16(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, f32>,
        count: usize,
    ) -> Result<()> {
        let _ = (stream, out, x, count);
        Err(unsupported("Encoder::f32_to_bf16"))
    }

    /// Add 4-tap bilinearly interpolated learned position embeddings into BF16 patch rows.
    /// # Errors
    /// Fails on buffer extent mismatches or kernel launch failures.
    fn add_pos_taps(
        &self,
        stream: usize,
        h: Buffer<'_, Bf16>,
        pos_table: Buffer<'_, Bf16>,
        tap_indices: Buffer<'_, u32>,
        tap_weights: Buffer<'_, f32>,
        (patches, hidden, table_rows): (usize, usize, usize),
    ) -> Result<()> {
        let _ = (
            stream,
            h,
            pos_table,
            tap_indices,
            tap_weights,
            patches,
            hidden,
            table_rows,
        );
        Err(unsupported("Encoder::add_pos_taps"))
    }

    /// Split packed `[rows, 3 * heads * head_dim]` QKV into Q, K, V and optionally apply axial `RoPE`.
    /// # Errors
    /// Fails on invalid dimensions, buffer extent mismatches or kernel launch failures.
    fn split_qkv_rope(
        &self,
        stream: usize,
        (q_out, k_out, v_out): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        qkv: Buffer<'_, Bf16>,
        rope: Option<(Buffer<'_, f32>, Buffer<'_, f32>)>,
        (rows, heads, head_dim): (usize, usize, usize),
    ) -> Result<()> {
        let _ = (
            stream, q_out, k_out, v_out, qkv, rope, rows, heads, head_dim,
        );
        Err(unsupported("Encoder::split_qkv_rope"))
    }

    /// Zero-pad per-head width from `src_dim` to `dst_dim`.
    /// # Errors
    /// Fails on invalid dimensions, buffer extent mismatches or kernel launch failures.
    fn pad_heads(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        src: Buffer<'_, Bf16>,
        (rows, heads, src_dim, dst_dim): (usize, usize, usize, usize),
    ) -> Result<()> {
        let _ = (stream, out, src, rows, heads, src_dim, dst_dim);
        Err(unsupported("Encoder::pad_heads"))
    }

    /// Strip per-head zero padding from `dst_dim` back to `src_dim`.
    /// # Errors
    /// Fails on invalid dimensions, buffer extent mismatches or kernel launch failures.
    fn unpad_heads(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        src: Buffer<'_, Bf16>,
        (rows, heads, src_dim, dst_dim): (usize, usize, usize, usize),
    ) -> Result<()> {
        let _ = (stream, out, src, rows, heads, src_dim, dst_dim);
        Err(unsupported("Encoder::unpad_heads"))
    }
}

fn unsupported(name: &str) -> Error {
    Error::unsupported(format!("CUDA kernel {name} is not provided by this source"))
}
