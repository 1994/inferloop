//! Safe driver-only PTX launchers for the `vocoder-ops` CUDA fatbin (`SM_80+`).
//!
//! Every launcher validates buffer lengths and dispatches through
//! [`LaunchSpec::enqueue_on_stream_id`] with zero `unsafe` blocks in this module.
#[cfg(all(feature = "fatbin", target_os = "linux"))]
use super::fatbin::{LoadedFatbin, MIN_SM80, embedded};
use super::runtime::{Argument, Function, LaunchSpec};
use crate::contract::buffer::{Bf16, Buffer};
use infer_core::{Error, Result};
#[cfg(all(feature = "fatbin", target_os = "linux"))]
use std::collections::BTreeMap;
use std::sync::Arc;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
use std::sync::{Mutex, OnceLock};

/// Multi-architecture CUDA fatbin (`SM_80+` SASS cubins + `SM_90` PTX) for streaming vocoder ops.
#[cfg(all(feature = "fatbin", target_os = "linux"))]
const FATBIN: &[u8] = embedded::VOCODER_OPS;
/// Threads per block for elementwise and channel-parallel kernels.
const BLOCK_THREADS: u32 = 256;
/// Threads per block for warp-cooperative sliding-window attention (4 warps).
const ATTN_THREADS: u32 = 128;
/// Warps per attention threadblock.
const ATTN_WARPS: u32 = 4;

/// Entry points expected inside `vocoder-ops.fatbin`.
#[cfg(all(feature = "fatbin", target_os = "linux"))]
const ENTRIES: [&str; 19] = [
    "vocoder_codebook_embed_mean_bf16",
    "vocoder_layer_scale_add_bf16",
    "vocoder_snake_beta_f32",
    "vocoder_causal_conv1d_dw_bf16",
    "vocoder_causal_conv1d_dense_bf16",
    "vocoder_im2col_bf16",
    "vocoder_concat_prev_bf16",
    "vocoder_update_history_f32",
    "vocoder_save_prev_f32",
    "vocoder_f32_to_bf16",
    "vocoder_bias_add_bf16",
    "vocoder_rmsnorm_bf16",
    "vocoder_layernorm_bf16",
    "vocoder_gelu_erf_f32",
    "vocoder_swiglu_f32",
    "vocoder_rope_store_kv_f32",
    "vocoder_sw_attn_f32",
    "vocoder_clamp_audio_f32",
    "vocoder_add_in_place_f32",
];

#[cfg(all(feature = "fatbin", target_os = "linux"))]
struct Entries(BTreeMap<&'static str, Arc<Function>>);

#[cfg(all(feature = "fatbin", target_os = "linux"))]
fn entries(ordinal: usize) -> Result<Arc<Entries>> {
    static LOADED: OnceLock<Mutex<BTreeMap<usize, Arc<Entries>>>> = OnceLock::new();
    let cache = LOADED.get_or_init(Mutex::default);
    let poisoned = || Error::invariant("vocoder kernel module cache poisoned");
    let cached = cache.lock().map_err(|_| poisoned())?.get(&ordinal).cloned();
    if let Some(cached) = cached {
        return Ok(cached);
    }
    let module = LoadedFatbin::load(ordinal, "vocoder-ops", MIN_SM80, FATBIN)?
        .ok_or_else(|| Error::unsupported("CUDA vocoder kernels require sm_80+"))?;
    let mut map = BTreeMap::new();
    for name in ENTRIES {
        map.insert(name, module.function(name)?);
    }
    let loaded = Arc::new(Entries(map));
    let stored = cache
        .lock()
        .map_err(|_| poisoned())?
        .entry(ordinal)
        .or_insert(loaded)
        .clone();
    Ok(stored)
}

#[cfg(all(feature = "fatbin", target_os = "linux"))]
fn func(ordinal: usize, name: &'static str) -> Result<Arc<Function>> {
    entries(ordinal)?
        .0
        .get(name)
        .cloned()
        .ok_or_else(|| Error::invariant(format!("missing vocoder kernel {name}")))
}

#[cfg(not(all(feature = "fatbin", target_os = "linux")))]
fn func(_ordinal: usize, _name: &'static str) -> Result<Arc<Function>> {
    Err(Error::unsupported(
        "CUDA vocoder kernels require a Linux fatbin build",
    ))
}

fn to_u32(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::invalid("vocoder extent exceeds u32"))
}

fn grid(work: usize, per_block: u32) -> Result<u32> {
    u32::try_from(work.div_ceil(per_block as usize).max(1))
        .map_err(|_| Error::invalid("vocoder grid exceeds u32"))
}

fn check_len<T>(buf: Buffer<'_, T>, min: usize, label: &str) -> Result<()> {
    if buf.len() < min {
        return Err(Error::invalid(format!(
            "vocoder {label} buffer too small: {} < {min}",
            buf.len()
        )));
    }
    Ok(())
}

/// Safe driver-only launcher facade over `vocoder-ops.fatbin`.
#[derive(Clone, Copy)]
pub struct VocoderLaunchers {
    ordinal: usize,
}

impl VocoderLaunchers {
    /// Bind launchers to device `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    /// Multi-codebook embedding mean across `quantizers` groups of width `hidden`.
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn codebook_embed_mean(
        &self,
        stream: usize,
        codes: Buffer<'_, u32>,
        table: Buffer<'_, Bf16>,
        out: Buffer<'_, f32>,
        frames: usize,
        quantizers: usize,
        codebook_size: usize,
        hidden: usize,
    ) -> Result<()> {
        check_len(codes, frames * quantizers, "codes")?;
        check_len(table, quantizers * codebook_size * hidden, "code_embedding")?;
        check_len(out, frames * hidden, "embed_out")?;
        let f = func(self.ordinal, "vocoder_codebook_embed_mean_bf16")?;
        LaunchSpec::grid_1d(
            f,
            grid(frames * hidden, BLOCK_THREADS)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(codes),
                Argument::buffer(table),
                Argument::buffer(out),
                Argument::U32(to_u32(frames)?),
                Argument::U32(to_u32(quantizers)?),
                Argument::U32(to_u32(codebook_size)?),
                Argument::U32(to_u32(hidden)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// `out = x + y * bf16(scale[c])`.
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn layer_scale_add(
        &self,
        stream: usize,
        x: Buffer<'_, f32>,
        y: Buffer<'_, f32>,
        scale: Buffer<'_, Bf16>,
        out: Buffer<'_, f32>,
        frames: usize,
        channels: usize,
    ) -> Result<()> {
        let total = frames * channels;
        check_len(x, total, "ls_x")?;
        check_len(y, total, "ls_y")?;
        check_len(scale, channels, "ls_scale")?;
        check_len(out, total, "ls_out")?;
        let f = func(self.ordinal, "vocoder_layer_scale_add_bf16")?;
        LaunchSpec::grid_1d(
            f,
            grid(total, BLOCK_THREADS)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(x),
                Argument::buffer(y),
                Argument::buffer(scale),
                Argument::buffer(out),
                Argument::U32(to_u32(frames)?),
                Argument::U32(to_u32(channels)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// `out = x + sin(x * a_pre)^2 * inv_b_pre`.
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn snake_beta(
        &self,
        stream: usize,
        x: Buffer<'_, f32>,
        a_pre: Buffer<'_, f32>,
        inv_b_pre: Buffer<'_, f32>,
        out: Buffer<'_, f32>,
        frames: usize,
        channels: usize,
    ) -> Result<()> {
        let total = frames * channels;
        check_len(x, total, "snake_x")?;
        check_len(a_pre, channels, "snake_a")?;
        check_len(inv_b_pre, channels, "snake_inv_b")?;
        check_len(out, total, "snake_out")?;
        let f = func(self.ordinal, "vocoder_snake_beta_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(total, BLOCK_THREADS)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(x),
                Argument::buffer(a_pre),
                Argument::buffer(inv_b_pre),
                Argument::buffer(out),
                Argument::U32(to_u32(frames)?),
                Argument::U32(to_u32(channels)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Depthwise causal Conv1d with BF16 weights/bias and F32 activations/history.
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn causal_conv1d_dw(
        &self,
        stream: usize,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, Bf16>,
        bias: Buffer<'_, Bf16>,
        history: Buffer<'_, f32>,
        out: Buffer<'_, f32>,
        frames: usize,
        channels: usize,
        taps: usize,
        dilation: usize,
        has_bias: bool,
    ) -> Result<()> {
        let total = frames * channels;
        let hist_len = taps.saturating_sub(1) * dilation;
        check_len(x, total, "dw_x")?;
        check_len(weight, channels * taps, "dw_w")?;
        check_len(history, hist_len * channels, "dw_hist")?;
        check_len(out, total, "dw_out")?;
        let f = func(self.ordinal, "vocoder_causal_conv1d_dw_bf16")?;
        LaunchSpec::grid_1d(
            f,
            grid(total, BLOCK_THREADS)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(x),
                Argument::buffer(weight),
                Argument::buffer(bias),
                Argument::buffer(history),
                Argument::buffer(out),
                Argument::U32(to_u32(frames)?),
                Argument::U32(to_u32(channels)?),
                Argument::U32(to_u32(taps)?),
                Argument::U32(to_u32(dilation)?),
                Argument::U32(u32::from(has_bias)),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Direct dense causal Conv1d for small output channel counts (e.g. final waveform `out_ch == 1`).
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn causal_conv1d_dense(
        &self,
        stream: usize,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, Bf16>,
        bias: Buffer<'_, Bf16>,
        history: Buffer<'_, f32>,
        out: Buffer<'_, f32>,
        frames: usize,
        in_channels: usize,
        out_channels: usize,
        taps: usize,
        dilation: usize,
        has_bias: bool,
    ) -> Result<()> {
        let hist_len = taps.saturating_sub(1) * dilation;
        check_len(x, frames * in_channels, "conv_x")?;
        check_len(weight, out_channels * taps * in_channels, "conv_w")?;
        check_len(history, hist_len * in_channels, "conv_hist")?;
        check_len(out, frames * out_channels, "conv_out")?;
        let f = func(self.ordinal, "vocoder_causal_conv1d_dense_bf16")?;
        LaunchSpec::grid_1d(
            f,
            to_u32(frames * out_channels)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(x),
                Argument::buffer(weight),
                Argument::buffer(bias),
                Argument::buffer(history),
                Argument::buffer(out),
                Argument::U32(to_u32(frames)?),
                Argument::U32(to_u32(in_channels)?),
                Argument::U32(to_u32(out_channels)?),
                Argument::U32(to_u32(taps)?),
                Argument::U32(to_u32(dilation)?),
                Argument::U32(u32::from(has_bias)),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Build `[frames, taps * in_channels]` BF16 im2col matrix from F32 history + input.
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn im2col_bf16(
        &self,
        stream: usize,
        x: Buffer<'_, f32>,
        history: Buffer<'_, f32>,
        out: Buffer<'_, Bf16>,
        frames: usize,
        in_channels: usize,
        taps: usize,
        dilation: usize,
    ) -> Result<()> {
        let hist_len = taps.saturating_sub(1) * dilation;
        let total = frames * taps * in_channels;
        check_len(x, frames * in_channels, "im2col_x")?;
        check_len(history, hist_len * in_channels, "im2col_hist")?;
        check_len(out, total, "im2col_out")?;
        let f = func(self.ordinal, "vocoder_im2col_bf16")?;
        LaunchSpec::grid_1d(
            f,
            grid(total, BLOCK_THREADS)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(x),
                Argument::buffer(history),
                Argument::buffer(out),
                Argument::U32(to_u32(frames)?),
                Argument::U32(to_u32(in_channels)?),
                Argument::U32(to_u32(taps)?),
                Argument::U32(to_u32(dilation)?),
                Argument::U32(to_u32(hist_len)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Pair `[cur, prev]` into `[out_frames, 2 * in_channels]` BF16 for causal TransConv(K=2*S).
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn concat_prev_bf16(
        &self,
        stream: usize,
        x: Buffer<'_, f32>,
        prev: Buffer<'_, f32>,
        out: Buffer<'_, Bf16>,
        frames: usize,
        in_channels: usize,
        has_prev: bool,
    ) -> Result<()> {
        let out_frames = if has_prev {
            frames
        } else {
            frames.saturating_sub(1)
        };
        let total = out_frames * 2 * in_channels;
        check_len(x, frames * in_channels, "cat_x")?;
        check_len(prev, in_channels, "cat_prev")?;
        check_len(out, total, "cat_out")?;
        let f = func(self.ordinal, "vocoder_concat_prev_bf16")?;
        LaunchSpec::grid_1d(
            f,
            grid(total, BLOCK_THREADS)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(x),
                Argument::buffer(prev),
                Argument::buffer(out),
                Argument::U32(to_u32(frames)?),
                Argument::U32(to_u32(in_channels)?),
                Argument::U32(u32::from(has_prev)),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Shift causal conv1d ring history `[hist_len, channels]` in place (race-free per channel).
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    pub fn update_history(
        &self,
        stream: usize,
        x: Buffer<'_, f32>,
        history: Buffer<'_, f32>,
        frames: usize,
        channels: usize,
        hist_len: usize,
    ) -> Result<()> {
        if hist_len == 0 {
            return Ok(());
        }
        check_len(x, frames * channels, "upd_x")?;
        check_len(history, hist_len * channels, "upd_hist")?;
        let f = func(self.ordinal, "vocoder_update_history_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(channels, BLOCK_THREADS)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(x),
                Argument::buffer(history),
                Argument::U32(to_u32(frames)?),
                Argument::U32(to_u32(channels)?),
                Argument::U32(to_u32(hist_len)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Copy the last input frame of `x` into `prev`.
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    pub fn save_prev(
        &self,
        stream: usize,
        x: Buffer<'_, f32>,
        prev: Buffer<'_, f32>,
        frames: usize,
        channels: usize,
    ) -> Result<()> {
        check_len(x, frames * channels, "save_x")?;
        check_len(prev, channels, "save_prev")?;
        let f = func(self.ordinal, "vocoder_save_prev_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(channels, BLOCK_THREADS)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(x),
                Argument::buffer(prev),
                Argument::U32(to_u32(frames)?),
                Argument::U32(to_u32(channels)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Convert F32 activations to BF16 for Tensor Core cuBLAS GEMMs.
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    pub fn f32_to_bf16(
        &self,
        stream: usize,
        x: Buffer<'_, f32>,
        out: Buffer<'_, Bf16>,
        count: usize,
    ) -> Result<()> {
        check_len(x, count, "cast_x")?;
        check_len(out, count, "cast_out")?;
        let f = func(self.ordinal, "vocoder_f32_to_bf16")?;
        LaunchSpec::grid_1d(
            f,
            grid(count, BLOCK_THREADS)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(x),
                Argument::buffer(out),
                Argument::U32(to_u32(count)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// In-place periodic BF16 bias add on F32 `[rows, cols]`.
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    pub fn bias_add_bf16(
        &self,
        stream: usize,
        out: Buffer<'_, f32>,
        bias: Buffer<'_, Bf16>,
        rows: usize,
        cols: usize,
        bias_period: usize,
    ) -> Result<()> {
        let total = rows * cols;
        check_len(out, total, "bias_out")?;
        check_len(
            bias,
            if bias_period > 0 { bias_period } else { cols },
            "bias",
        )?;
        let f = func(self.ordinal, "vocoder_bias_add_bf16")?;
        LaunchSpec::grid_1d(
            f,
            grid(total, BLOCK_THREADS)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(out),
                Argument::buffer(bias),
                Argument::U32(to_u32(rows)?),
                Argument::U32(to_u32(cols)?),
                Argument::U32(to_u32(bias_period)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// `RMSNorm` over `[frames, width]` rows with BF16 scale.
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn rmsnorm_bf16(
        &self,
        stream: usize,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, Bf16>,
        out: Buffer<'_, f32>,
        frames: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        check_len(x, frames * width, "rms_x")?;
        check_len(weight, width, "rms_w")?;
        check_len(out, frames * width, "rms_out")?;
        let f = func(self.ordinal, "vocoder_rmsnorm_bf16")?;
        LaunchSpec::grid_1d(
            f,
            to_u32(frames)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(x),
                Argument::buffer(weight),
                Argument::buffer(out),
                Argument::U32(to_u32(frames)?),
                Argument::U32(to_u32(width)?),
                Argument::F32(eps),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// `LayerNorm` over `[frames, width]` rows with BF16 affine scale and bias.
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn layernorm_bf16(
        &self,
        stream: usize,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, Bf16>,
        bias: Buffer<'_, Bf16>,
        out: Buffer<'_, f32>,
        frames: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        check_len(x, frames * width, "ln_x")?;
        check_len(weight, width, "ln_w")?;
        check_len(bias, width, "ln_b")?;
        check_len(out, frames * width, "ln_out")?;
        let f = func(self.ordinal, "vocoder_layernorm_bf16")?;
        LaunchSpec::grid_1d(
            f,
            to_u32(frames)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(x),
                Argument::buffer(weight),
                Argument::buffer(bias),
                Argument::buffer(out),
                Argument::U32(to_u32(frames)?),
                Argument::U32(to_u32(width)?),
                Argument::F32(eps),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Exact GELU(erf) elementwise on F32.
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    pub fn gelu_erf(
        &self,
        stream: usize,
        x: Buffer<'_, f32>,
        out: Buffer<'_, f32>,
        count: usize,
    ) -> Result<()> {
        check_len(x, count, "gelu_x")?;
        check_len(out, count, "gelu_out")?;
        let f = func(self.ordinal, "vocoder_gelu_erf_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(count, BLOCK_THREADS)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(x),
                Argument::buffer(out),
                Argument::U32(to_u32(count)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// `SwiGLU` elementwise: `out = silu(gate) * up`.
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    pub fn swiglu(
        &self,
        stream: usize,
        gate: Buffer<'_, f32>,
        up: Buffer<'_, f32>,
        out: Buffer<'_, f32>,
        count: usize,
    ) -> Result<()> {
        check_len(gate, count, "swiglu_gate")?;
        check_len(up, count, "swiglu_up")?;
        check_len(out, count, "swiglu_out")?;
        let f = func(self.ordinal, "vocoder_swiglu_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(count, BLOCK_THREADS)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(gate),
                Argument::buffer(up),
                Argument::buffer(out),
                Argument::U32(to_u32(count)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Apply `RoPE` to `q` in place and write rotated `k` + `v` into sliding-window ring buffers.
    ///
    /// # Errors
    /// Returns an error when dimensions overflow or the kernel cannot be launched.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn rope_store_kv(
        &self,
        stream: usize,
        q: Buffer<'_, f32>,
        k: Buffer<'_, f32>,
        v: Buffer<'_, f32>,
        k_ring: Buffer<'_, f32>,
        v_ring: Buffer<'_, f32>,
        frames: usize,
        past_pos: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        window: usize,
        rope_theta: f32,
    ) -> Result<()> {
        let total = frames * q_heads.max(kv_heads) * (head_dim / 2);
        let f = func(self.ordinal, "vocoder_rope_store_kv_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(total, BLOCK_THREADS)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(q),
                Argument::buffer(k),
                Argument::buffer(v),
                Argument::buffer(k_ring),
                Argument::buffer(v_ring),
                Argument::U32(to_u32(frames)?),
                Argument::U32(to_u32(past_pos)?),
                Argument::U32(to_u32(q_heads)?),
                Argument::U32(to_u32(kv_heads)?),
                Argument::U32(to_u32(head_dim)?),
                Argument::U32(to_u32(window)?),
                Argument::F32(rope_theta),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Causal sliding-window GQA over flat ring buffers `[window, kv_heads, head_dim]`.
    ///
    /// # Errors
    /// Returns an error when dimensions overflow or the kernel cannot be launched.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn sw_attn(
        &self,
        stream: usize,
        q: Buffer<'_, f32>,
        k_ring: Buffer<'_, f32>,
        v_ring: Buffer<'_, f32>,
        out: Buffer<'_, f32>,
        frames: usize,
        past_pos: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        window: usize,
        scale: f32,
    ) -> Result<()> {
        let f = func(self.ordinal, "vocoder_sw_attn_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(frames * q_heads, ATTN_WARPS)?,
            ATTN_THREADS,
            vec![
                Argument::buffer(q),
                Argument::buffer(k_ring),
                Argument::buffer(v_ring),
                Argument::buffer(out),
                Argument::U32(to_u32(frames)?),
                Argument::U32(to_u32(past_pos)?),
                Argument::U32(to_u32(q_heads)?),
                Argument::U32(to_u32(kv_heads)?),
                Argument::U32(to_u32(head_dim)?),
                Argument::U32(to_u32(window)?),
                Argument::F32(scale),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Clamp waveform samples into `[min_val, max_val]`.
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    pub fn clamp_audio(
        &self,
        stream: usize,
        x: Buffer<'_, f32>,
        out: Buffer<'_, f32>,
        count: usize,
        min_val: f32,
        max_val: f32,
    ) -> Result<()> {
        check_len(x, count, "clamp_x")?;
        check_len(out, count, "clamp_out")?;
        let f = func(self.ordinal, "vocoder_clamp_audio_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(count, BLOCK_THREADS)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(x),
                Argument::buffer(out),
                Argument::U32(to_u32(count)?),
                Argument::F32(min_val),
                Argument::F32(max_val),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// In-place residual add: `dst[i] += rhs[i]`.
    ///
    /// # Errors
    /// Returns an error when buffer lengths are insufficient or the kernel cannot be launched.
    pub fn add_in_place(
        &self,
        stream: usize,
        dst: Buffer<'_, f32>,
        rhs: Buffer<'_, f32>,
        count: usize,
    ) -> Result<()> {
        check_len(dst, count, "add_dst")?;
        check_len(rhs, count, "add_rhs")?;
        let f = func(self.ordinal, "vocoder_add_in_place_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(count, BLOCK_THREADS)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(dst),
                Argument::buffer(rhs),
                Argument::U32(to_u32(count)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }
}
