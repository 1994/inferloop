//! Streaming causal vocoder fatbin launchers (`kernels/vocoder-ops`).
#![expect(
    unsafe_code,
    reason = "Launches loaded vocoder CUDA kernels over buffers whose extents are checked here"
)]
use crate::contract::buffer::{Bf16, Buffer};
use crate::contract::vocoder::{VOCODER_MAX_HEAD_DIM, Vocoder, VocoderAttnSpec, VocoderQkvBuffers};
use crate::tile::fatbin::{LoadedFatbin, MIN_SM80};
use crate::tile::runtime::{Argument, Function, KernelLaunch};
use infer_core::{Error, Result};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

const FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vocoder-ops.fatbin"));
const BLOCK_THREADS_256: u32 = 256;
const FINAL_CONV_THREADS: u32 = 128;
const ROPE_THREADS: u32 = 64;
const WARP_THREADS: u32 = 32;
const PAIR_FACTORS: usize = 2;

const ENTRIES: [&str; 13] = [
    "vocoder_codebook_embed_mean_bf16",
    "vocoder_rmsnorm_bf16",
    "vocoder_qkv_rope_kv_append_bf16",
    "vocoder_sliding_attn_bf16",
    "vocoder_layer_scale_add_bf16",
    "vocoder_swiglu_bf16",
    "vocoder_causal_dwconv1d_bf16",
    "vocoder_im2col_causal_1d_bf16",
    "vocoder_update_tail_bf16",
    "vocoder_transconv_pair_pack_bf16",
    "vocoder_snake_beta_bf16",
    "vocoder_bias_add_residual_bf16",
    "vocoder_final_causal_conv1d_pcm_bf16",
];

struct Entries(BTreeMap<&'static str, Arc<Function>>);

fn entries(ordinal: usize) -> Result<Option<Arc<Entries>>> {
    static LOADED: OnceLock<Mutex<BTreeMap<usize, Option<Arc<Entries>>>>> = OnceLock::new();
    let cache = LOADED.get_or_init(Mutex::default);
    let poisoned = || Error::invariant("vocoder kernel module cache poisoned");
    let cached = cache.lock().map_err(|_| poisoned())?.get(&ordinal).cloned();
    if let Some(cached) = cached {
        return Ok(cached);
    }
    let loaded = match LoadedFatbin::load(ordinal, "vocoder-ops", MIN_SM80, FATBIN)? {
        Some(module) => {
            let mut functions = BTreeMap::new();
            for name in ENTRIES {
                functions.insert(name, module.function(name)?);
            }
            Some(Arc::new(Entries(functions)))
        }
        None => None,
    };
    Ok(cache
        .lock()
        .map_err(|_| poisoned())?
        .entry(ordinal)
        .or_insert(loaded)
        .clone())
}

fn to_i32(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::invalid("vocoder kernel extent exceeds i32"))
}

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::invalid("vocoder kernel extent overflow"))
}

fn grid(work: usize, threads: u32) -> Result<u32> {
    u32::try_from(work.div_ceil(threads as usize).max(1))
        .map_err(|_| Error::invalid("vocoder kernel grid exceeds u32"))
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "RoPE base converts to single precision before kernel dispatch"
)]
const fn to_f32(value: f64) -> f32 {
    value as f32
}

fn check_len<T>(buffer: Buffer<'_, T>, expected: usize, label: &str) -> Result<()> {
    if buffer.len() < expected {
        return Err(Error::invalid(format!(
            "vocoder {label} buffer too small: {} < {expected}",
            buffer.len()
        )));
    }
    Ok(())
}

/// Streaming vocoder kernel source backed by `vocoder-ops.fatbin`.
pub(super) struct TileVocoder {
    ordinal: usize,
}

impl TileVocoder {
    pub(super) const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    fn launch(
        &self,
        stream: usize,
        name: &str,
        (grid_dim, threads): (u32, u32),
        arguments: Vec<Argument>,
    ) -> Result<()> {
        let entries = entries(self.ordinal)?
            .ok_or_else(|| Error::unsupported("vocoder kernels unavailable on this device"))?;
        let function = entries
            .0
            .get(name)
            .ok_or_else(|| Error::invariant("vocoder entry missing from fatbin module"))?;
        // SAFETY: callers validate all operand buffer extents against the entry's parameters,
        // and the device stream and owning allocations outlive the asynchronous launch.
        let launch = unsafe {
            KernelLaunch::new(Arc::clone(function), stream, grid_dim, threads, arguments)
        };
        launch.enqueue_on(stream as *mut c_void)
    }
}

fn check_attn_spec(spec: VocoderAttnSpec) -> Result<(usize, usize)> {
    if spec.frames == 0
        || spec.q_heads == 0
        || spec.kv_heads == 0
        || spec.head_dim == 0
        || !spec.head_dim.is_multiple_of(2)
        || spec.head_dim > VOCODER_MAX_HEAD_DIM
        || spec.q_heads < spec.kv_heads
        || !spec.q_heads.is_multiple_of(spec.kv_heads)
        || spec.window == 0
    {
        return Err(Error::invalid("invalid vocoder attention geometry"));
    }
    let ring = mul(mul(spec.window, spec.kv_heads)?, spec.head_dim)?;
    let work = mul(spec.frames, spec.q_heads)?;
    Ok((ring, work))
}

impl Vocoder for TileVocoder {
    fn embed_mean(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        table: Buffer<'_, Bf16>,
        codes: Buffer<'_, u32>,
        (frames, num_quantizers, codebook_size, hidden): (usize, usize, usize, usize),
    ) -> Result<()> {
        if frames == 0 || hidden == 0 {
            return Ok(());
        }
        let total = mul(frames, hidden)?;
        check_len(out, total, "embed out")?;
        check_len(
            table,
            mul(mul(num_quantizers, codebook_size)?, hidden)?,
            "embed table",
        )?;
        check_len(codes, mul(frames, num_quantizers)?, "embed codes")?;
        self.launch(
            stream,
            "vocoder_codebook_embed_mean_bf16",
            (grid(total, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(out),
                Argument::buffer(table),
                Argument::buffer(codes),
                Argument::I32(to_i32(frames)?),
                Argument::I32(to_i32(num_quantizers)?),
                Argument::I32(to_i32(codebook_size)?),
                Argument::I32(to_i32(hidden)?),
            ],
        )
    }

    fn rmsnorm(
        &self,
        stream: usize,
        (out, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        weight: Buffer<'_, Bf16>,
        (rows, dim): (usize, usize),
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let total = mul(rows, dim)?;
        check_len(out, total, "rmsnorm out")?;
        check_len(x, total, "rmsnorm x")?;
        check_len(weight, dim, "rmsnorm weight")?;
        self.launch(
            stream,
            "vocoder_rmsnorm_bf16",
            (grid(rows, 1)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(weight),
                Argument::I32(to_i32(rows)?),
                Argument::I32(to_i32(dim)?),
                Argument::F32(eps),
            ],
        )
    }

    fn qkv_rope_kv_append(
        &self,
        stream: usize,
        buffers: VocoderQkvBuffers<'_>,
        spec: VocoderAttnSpec,
    ) -> Result<()> {
        let (ring_len, work) = check_attn_spec(spec)?;
        let q_len = mul(work, spec.head_dim)?;
        let qkv_cols = mul(spec.q_heads + PAIR_FACTORS * spec.kv_heads, spec.head_dim)?;
        check_len(buffers.q_out, q_len, "q_out")?;
        check_len(buffers.k_ring, ring_len, "k_ring")?;
        check_len(buffers.v_ring, ring_len, "v_ring")?;
        check_len(buffers.qkv, mul(spec.frames, qkv_cols)?, "qkv")?;
        self.launch(
            stream,
            "vocoder_qkv_rope_kv_append_bf16",
            (grid(work, 1)?, ROPE_THREADS),
            vec![
                Argument::buffer(buffers.q_out),
                Argument::buffer(buffers.k_ring),
                Argument::buffer(buffers.v_ring),
                Argument::buffer(buffers.qkv),
                Argument::I32(to_i32(spec.frames)?),
                Argument::I32(to_i32(spec.q_heads)?),
                Argument::I32(to_i32(spec.kv_heads)?),
                Argument::I32(to_i32(spec.head_dim)?),
                Argument::I32(to_i32(spec.window)?),
                Argument::I32(to_i32(spec.pos_offset)?),
                Argument::F32(to_f32(spec.rope_theta)),
            ],
        )
    }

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
        let (ring_len, work) = check_attn_spec(spec)?;
        let q_len = mul(work, spec.head_dim)?;
        check_len(out, q_len, "attn out")?;
        check_len(q, q_len, "attn q")?;
        check_len(k_ring, ring_len, "attn k_ring")?;
        check_len(v_ring, ring_len, "attn v_ring")?;
        self.launch(
            stream,
            "vocoder_sliding_attn_bf16",
            (grid(work, 1)?, WARP_THREADS),
            vec![
                Argument::buffer(out),
                Argument::buffer(q),
                Argument::buffer(k_ring),
                Argument::buffer(v_ring),
                Argument::I32(to_i32(spec.frames)?),
                Argument::I32(to_i32(spec.q_heads)?),
                Argument::I32(to_i32(spec.kv_heads)?),
                Argument::I32(to_i32(spec.head_dim)?),
                Argument::I32(to_i32(spec.window)?),
                Argument::I32(to_i32(spec.pos_offset)?),
                Argument::F32(scale),
            ],
        )
    }

    fn layer_scale_add(
        &self,
        stream: usize,
        (residual, x, scale): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        bias: Option<Buffer<'_, Bf16>>,
        (rows, dim): (usize, usize),
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let total = mul(rows, dim)?;
        check_len(residual, total, "layer_scale residual")?;
        check_len(x, total, "layer_scale x")?;
        check_len(scale, dim, "layer_scale scale")?;
        if let Some(b) = bias {
            check_len(b, dim, "layer_scale bias")?;
        }
        let has_bias = i32::from(bias.is_some());
        self.launch(
            stream,
            "vocoder_layer_scale_add_bf16",
            (grid(total, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(residual),
                Argument::buffer(x),
                Argument::buffer(scale),
                Argument::buffer(bias.unwrap_or(scale)),
                Argument::I32(to_i32(rows)?),
                Argument::I32(to_i32(dim)?),
                Argument::I32(has_bias),
            ],
        )
    }

    fn swiglu(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        gate_up: Buffer<'_, Bf16>,
        (rows, inter): (usize, usize),
    ) -> Result<()> {
        if rows == 0 || inter == 0 {
            return Ok(());
        }
        let total = mul(rows, inter)?;
        check_len(out, total, "swiglu out")?;
        check_len(gate_up, mul(total, PAIR_FACTORS)?, "swiglu gate_up")?;
        self.launch(
            stream,
            "vocoder_swiglu_bf16",
            (grid(total, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(out),
                Argument::buffer(gate_up),
                Argument::I32(to_i32(rows)?),
                Argument::I32(to_i32(inter)?),
            ],
        )
    }

    fn causal_dwconv1d(
        &self,
        stream: usize,
        (out, tail, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (weight, bias): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (len, channels, kernel, dilation): (usize, usize, usize, usize),
    ) -> Result<()> {
        if len == 0 || channels == 0 {
            return Ok(());
        }
        let total = mul(len, channels)?;
        let tail_len = mul(kernel.saturating_sub(1), dilation)?;
        check_len(out, total, "dwconv out")?;
        check_len(tail, mul(tail_len, channels)?, "dwconv tail")?;
        check_len(x, total, "dwconv x")?;
        check_len(weight, mul(channels, kernel)?, "dwconv weight")?;
        check_len(bias, channels, "dwconv bias")?;
        self.launch(
            stream,
            "vocoder_causal_dwconv1d_bf16",
            (grid(total, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(out),
                Argument::buffer(tail),
                Argument::buffer(x),
                Argument::buffer(weight),
                Argument::buffer(bias),
                Argument::I32(to_i32(len)?),
                Argument::I32(to_i32(channels)?),
                Argument::I32(to_i32(kernel)?),
                Argument::I32(to_i32(dilation)?),
            ],
        )
    }

    fn im2col_causal_1d(
        &self,
        stream: usize,
        (col, tail, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (len, in_channels, kernel, dilation): (usize, usize, usize, usize),
    ) -> Result<()> {
        if len == 0 || in_channels == 0 {
            return Ok(());
        }
        let total = mul(mul(len, kernel)?, in_channels)?;
        let tail_len = mul(kernel.saturating_sub(1), dilation)?;
        check_len(col, total, "im2col out")?;
        check_len(tail, mul(tail_len, in_channels)?, "im2col tail")?;
        check_len(x, mul(len, in_channels)?, "im2col x")?;
        self.launch(
            stream,
            "vocoder_im2col_causal_1d_bf16",
            (grid(total, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(col),
                Argument::buffer(tail),
                Argument::buffer(x),
                Argument::I32(to_i32(len)?),
                Argument::I32(to_i32(in_channels)?),
                Argument::I32(to_i32(kernel)?),
                Argument::I32(to_i32(dilation)?),
            ],
        )
    }

    fn update_tail(
        &self,
        stream: usize,
        (dst_tail, src_tail, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (tail_len, len, channels): (usize, usize, usize),
    ) -> Result<()> {
        if tail_len == 0 || len == 0 || channels == 0 {
            return Ok(());
        }
        let tail_elems = mul(tail_len, channels)?;
        check_len(dst_tail, tail_elems, "update_tail dst")?;
        check_len(src_tail, tail_elems, "update_tail src")?;
        check_len(x, mul(len, channels)?, "update_tail x")?;
        self.launch(
            stream,
            "vocoder_update_tail_bf16",
            (grid(tail_elems, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(dst_tail),
                Argument::buffer(src_tail),
                Argument::buffer(x),
                Argument::I32(to_i32(tail_len)?),
                Argument::I32(to_i32(len)?),
                Argument::I32(to_i32(channels)?),
            ],
        )
    }

    fn transconv_pair_pack(
        &self,
        stream: usize,
        (pairs, prev_x, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (len, in_channels): (usize, usize),
        has_prev: bool,
    ) -> Result<()> {
        let num_pairs = if has_prev { len } else { len.saturating_sub(1) };
        if num_pairs == 0 || in_channels == 0 {
            return Ok(());
        }
        let work = mul(num_pairs, in_channels)?;
        check_len(pairs, mul(work, PAIR_FACTORS)?, "transconv pairs")?;
        check_len(prev_x, in_channels, "transconv prev_x")?;
        check_len(x, mul(len, in_channels)?, "transconv x")?;
        self.launch(
            stream,
            "vocoder_transconv_pair_pack_bf16",
            (grid(work, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(pairs),
                Argument::buffer(prev_x),
                Argument::buffer(x),
                Argument::I32(to_i32(len)?),
                Argument::I32(to_i32(in_channels)?),
                Argument::I32(i32::from(has_prev)),
            ],
        )
    }

    fn snake_beta(
        &self,
        stream: usize,
        (out, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        bias: Option<Buffer<'_, Bf16>>,
        (alpha, beta): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (rows, channels): (usize, usize),
    ) -> Result<()> {
        if rows == 0 || channels == 0 {
            return Ok(());
        }
        let total = mul(rows, channels)?;
        check_len(out, total, "snake_beta out")?;
        check_len(x, total, "snake_beta x")?;
        check_len(alpha, channels, "snake_beta alpha")?;
        check_len(beta, channels, "snake_beta beta")?;
        if let Some(b) = bias {
            check_len(b, channels, "snake_beta bias")?;
        }
        let has_bias = i32::from(bias.is_some());
        self.launch(
            stream,
            "vocoder_snake_beta_bf16",
            (grid(total, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(bias.unwrap_or(alpha)),
                Argument::buffer(alpha),
                Argument::buffer(beta),
                Argument::I32(to_i32(rows)?),
                Argument::I32(to_i32(channels)?),
                Argument::I32(has_bias),
            ],
        )
    }

    fn bias_add_residual(
        &self,
        stream: usize,
        (residual, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        bias: Buffer<'_, Bf16>,
        (rows, channels): (usize, usize),
    ) -> Result<()> {
        if rows == 0 || channels == 0 {
            return Ok(());
        }
        let total = mul(rows, channels)?;
        check_len(residual, total, "residual out")?;
        check_len(x, total, "residual x")?;
        check_len(bias, channels, "residual bias")?;
        self.launch(
            stream,
            "vocoder_bias_add_residual_bf16",
            (grid(total, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(residual),
                Argument::buffer(x),
                Argument::buffer(bias),
                Argument::I32(to_i32(rows)?),
                Argument::I32(to_i32(channels)?),
            ],
        )
    }

    fn final_causal_conv1d_pcm(
        &self,
        stream: usize,
        (pcm_out, tail, x): (Buffer<'_, f32>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (weight, bias): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (len, in_channels, kernel): (usize, usize, usize),
        clamp_abs: f32,
    ) -> Result<()> {
        if len == 0 || in_channels == 0 || kernel == 0 {
            return Ok(());
        }
        let tail_len = kernel - 1;
        check_len(pcm_out, len, "final conv pcm_out")?;
        check_len(tail, mul(tail_len, in_channels)?, "final conv tail")?;
        check_len(x, mul(len, in_channels)?, "final conv x")?;
        check_len(weight, mul(kernel, in_channels)?, "final conv weight")?;
        check_len(bias, 1, "final conv bias")?;
        self.launch(
            stream,
            "vocoder_final_causal_conv1d_pcm_bf16",
            (grid(len, 1)?, FINAL_CONV_THREADS),
            vec![
                Argument::buffer(pcm_out),
                Argument::buffer(tail),
                Argument::buffer(x),
                Argument::buffer(weight),
                Argument::buffer(bias),
                Argument::I32(to_i32(len)?),
                Argument::I32(to_i32(in_channels)?),
                Argument::I32(to_i32(kernel)?),
                Argument::F32(clamp_abs),
            ],
        )
    }
}
