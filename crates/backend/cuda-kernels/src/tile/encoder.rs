//! Packed bidirectional encoder PTX launchers (`kernels/encoder-ops` of the CUDA backend).
//!
//! Each launcher validates all buffer extents against the kernel's indexing before enqueueing on
//! the device's stream.
#![expect(
    unsafe_code,
    reason = "Launches loaded encoder PTX kernels over buffers whose extents are checked here"
)]
use crate::contract::buffer::{Bf16, Buffer};
use crate::contract::encoder::{
    ENCODER_MAX_HEAD_DIM, Encoder, EncoderAttentionBuffers, EncoderAttentionSpec, EncoderPoolMode,
    EncoderQkvBuffers, EncoderQkvNormRope,
};
use crate::tile::backend_error;
use crate::tile::runtime::{Argument, KernelLaunch};
use cuda_core::{Device, Function};
use infer_core::{Error, Result};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

/// Compiled portable `SM_80+` PTX built by `tools/cuda/kernels.py` from `encoder_ops.cu`.
const PTX: &str = include_str!("../../../cuda/kernels/encoder-ops/encoder-ops-sm80.ptx");
/// Threads per block for elementwise, `RMSNorm`, and QKV norm/`RoPE` kernels.
const BLOCK_THREADS: u32 = 256;
/// Threads per block for `head_dim = 256` bidirectional `FlashAttention` (4 warps).
const ATTN_THREADS_256: u32 = 128;
/// Threads per block for `head_dim = 512` bidirectional `FlashAttention` (8 warps).
const ATTN_THREADS_512: u32 = 256;
/// BF16 elements packed into one 128-bit `uint4` vector load/store.
const VEC_BF16_WIDTH: usize = 8;
/// Sub-tiles per 64-row worklist tile for the 32-row `head_dim = 512` attention kernel.
const D512_SUB_TILES: usize = 2;
/// Warp width used by per-head vision QKV norm + 2D `RoPE` (`head_dim = 64`).
const WARP_THREADS: u32 = 32;
/// Packed Q, K, and V projections in fused vision attention.
const QKV_PROJECTIONS: usize = 3;
/// Supported vision-attention head dimension.
const HEAD_DIM_64: usize = 64;
/// Supported sliding-attention head dimension.
const HEAD_DIM_256: usize = 256;
/// Supported full-attention head dimension.
const HEAD_DIM_512: usize = 512;
/// Every entry point in the encoder PTX module.
const ENTRIES: [&str; 15] = [
    "encoder_embed_scale_bf16",
    "encoder_rmsnorm_bf16",
    "encoder_post_norm_residual_bf16",
    "encoder_post_norm_res_rmsnorm_bf16",
    "encoder_qkv_norm_rope_bf16",
    "encoder_gelu_tanh_mul_bf16",
    "encoder_ple_gate_mul_bf16",
    "encoder_bidir_attn_bf16_d64",
    "encoder_bidir_attn_bf16_d256",
    "encoder_bidir_attn_bf16_d512",
    "encoder_pool_bf16",
    "encoder_vision_add_pos_bf16",
    "encoder_vision_qkv_rope2d_bf16",
    "encoder_vision_pool_unit_norm_bf16",
    "encoder_scatter_rows_bf16",
];

struct Entries(BTreeMap<&'static str, Arc<Function>>);

fn entries(ordinal: usize) -> Result<Option<Arc<Entries>>> {
    static LOADED: OnceLock<Mutex<BTreeMap<usize, Option<Arc<Entries>>>>> = OnceLock::new();
    let cache = LOADED.get_or_init(Mutex::default);
    let poisoned = || Error::invariant("encoder kernel module cache poisoned");
    let cached = cache.lock().map_err(|_| poisoned())?.get(&ordinal).cloned();
    if let Some(entries) = cached {
        return Ok(entries);
    }
    let device = Device::new(ordinal).map_err(backend_error)?;
    let loaded = match device.load_module_from_ptx_src(PTX) {
        Ok(module) => {
            let mut functions = BTreeMap::new();
            for name in ENTRIES {
                let function = module.load_function(name).map_err(backend_error)?;
                functions.insert(name, Arc::new(function));
            }
            Some(Arc::new(Entries(functions)))
        }
        Err(_) => None,
    };
    Ok(cache
        .lock()
        .map_err(|_| poisoned())?
        .entry(ordinal)
        .or_insert(loaded)
        .clone())
}

fn index(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::invalid("encoder kernel extent exceeds i32"))
}

fn grid(work: usize, per_block: u32) -> Result<u32> {
    u32::try_from(work.div_ceil(per_block as usize).max(1))
        .map_err(|_| Error::invalid("encoder kernel grid exceeds u32"))
}

fn check_len<T>(buffer: Buffer<'_, T>, expected: usize, label: &str) -> Result<()> {
    if buffer.len() < expected {
        return Err(Error::invalid(format!(
            "encoder {label} buffer too small: {} < {expected}",
            buffer.len()
        )));
    }
    Ok(())
}

/// Packed bidirectional encoder kernels of one device.
pub struct TileEncoder {
    ordinal: usize,
}

impl TileEncoder {
    /// Construct the encoder kernel handle for device `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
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
            .ok_or_else(|| Error::unsupported("encoder kernels unavailable on this device"))?;
        let function = entries
            .0
            .get(name)
            .ok_or_else(|| Error::invariant("encoder entry missing from PTX module"))?;
        // SAFETY: callers validate all operand buffer extents against the entry's parameters,
        // and the device stream and owning allocations outlive the asynchronous launch.
        let launch = unsafe {
            KernelLaunch::new(Arc::clone(function), stream, grid_dim, threads, arguments)
        };
        launch.enqueue_on(stream as *mut c_void)
    }
}

impl Encoder for TileEncoder {
    fn embed_scale(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        table: Buffer<'_, Bf16>,
        tokens: Buffer<'_, u32>,
        (rows, hidden, vocab_size): (usize, usize, usize),
        scale: f32,
    ) -> Result<()> {
        let total = rows
            .checked_mul(hidden)
            .ok_or_else(|| Error::invalid("encoder embed extent overflow"))?;
        let table_len = vocab_size
            .checked_mul(hidden)
            .ok_or_else(|| Error::invalid("encoder table extent overflow"))?;
        check_len(out, total, "embed out")?;
        check_len(table, table_len, "embed table")?;
        check_len(tokens, rows, "embed tokens")?;
        if total == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_embed_scale_bf16",
            (grid(total, BLOCK_THREADS)?, BLOCK_THREADS),
            vec![
                Argument::buffer(out),
                Argument::buffer(table),
                Argument::buffer(tokens),
                Argument::I32(index(rows)?),
                Argument::I32(index(hidden)?),
                Argument::I32(index(vocab_size)?),
                Argument::F32(scale),
            ],
        )
    }

    fn rmsnorm(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        weight: Buffer<'_, Bf16>,
        (rows, dim): (usize, usize),
        (pre_scale, eps): (f32, f32),
    ) -> Result<()> {
        let total = rows
            .checked_mul(dim)
            .ok_or_else(|| Error::invalid("encoder rmsnorm extent overflow"))?;
        check_len(out, total, "rmsnorm out")?;
        check_len(x, total, "rmsnorm x")?;
        check_len(weight, dim, "rmsnorm weight")?;
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_rmsnorm_bf16",
            (
                u32::try_from(rows).map_err(|_| Error::invalid("rmsnorm rows overflow"))?,
                BLOCK_THREADS,
            ),
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(weight),
                Argument::I32(index(rows)?),
                Argument::I32(index(dim)?),
                Argument::F32(pre_scale),
                Argument::F32(eps),
            ],
        )
    }

    fn post_norm_residual(
        &self,
        stream: usize,
        (residual, x, weight): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        layer_scalar: Option<Buffer<'_, Bf16>>,
        (rows, dim): (usize, usize),
        eps: f32,
    ) -> Result<()> {
        let total = rows
            .checked_mul(dim)
            .ok_or_else(|| Error::invalid("encoder post_norm extent overflow"))?;
        check_len(residual, total, "post_norm residual")?;
        check_len(x, total, "post_norm x")?;
        check_len(weight, dim, "post_norm weight")?;
        let scalar_addr = if let Some(scalar) = layer_scalar {
            check_len(scalar, 1, "post_norm layer_scalar")?;
            scalar.address()
        } else {
            0
        };
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_post_norm_residual_bf16",
            (
                u32::try_from(rows).map_err(|_| Error::invalid("post_norm rows overflow"))?,
                BLOCK_THREADS,
            ),
            vec![
                Argument::buffer(residual),
                Argument::buffer(x),
                Argument::buffer(weight),
                Argument::Address(scalar_addr),
                Argument::I32(index(rows)?),
                Argument::I32(index(dim)?),
                Argument::F32(eps),
            ],
        )
    }

    fn post_norm_res_rmsnorm(
        &self,
        stream: usize,
        (residual, next_normed, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (post_weight, next_weight): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        layer_scalar: Option<Buffer<'_, Bf16>>,
        (rows, dim): (usize, usize),
        eps: f32,
    ) -> Result<()> {
        let total = rows
            .checked_mul(dim)
            .ok_or_else(|| Error::invalid("encoder fused post_norm extent overflow"))?;
        check_len(residual, total, "post_norm_res_rmsnorm residual")?;
        check_len(next_normed, total, "post_norm_res_rmsnorm next_normed")?;
        check_len(x, total, "post_norm_res_rmsnorm x")?;
        check_len(post_weight, dim, "post_norm_res_rmsnorm post_weight")?;
        check_len(next_weight, dim, "post_norm_res_rmsnorm next_weight")?;
        let scalar_addr = if let Some(scalar) = layer_scalar {
            check_len(scalar, 1, "post_norm_res_rmsnorm layer_scalar")?;
            scalar.address()
        } else {
            0
        };
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_post_norm_res_rmsnorm_bf16",
            (
                u32::try_from(rows)
                    .map_err(|_| Error::invalid("post_norm_res_rmsnorm rows overflow"))?,
                BLOCK_THREADS,
            ),
            vec![
                Argument::buffer(residual),
                Argument::buffer(next_normed),
                Argument::buffer(x),
                Argument::buffer(post_weight),
                Argument::buffer(next_weight),
                Argument::Address(scalar_addr),
                Argument::I32(index(rows)?),
                Argument::I32(index(dim)?),
                Argument::F32(eps),
            ],
        )
    }

    fn qkv_norm_rope(
        &self,
        stream: usize,
        buffers: EncoderQkvBuffers<'_>,
        spec: EncoderQkvNormRope,
    ) -> Result<()> {
        if spec.head_dim == 0
            || spec.head_dim > ENCODER_MAX_HEAD_DIM
            || !spec.head_dim.is_multiple_of(2)
        {
            return Err(Error::invalid("encoder qkv head_dim out of range"));
        }
        let total_heads = spec
            .q_heads
            .checked_add(spec.kv_heads.saturating_mul(2))
            .ok_or_else(|| Error::invalid("encoder qkv heads overflow"))?;
        let q_len = spec
            .rows
            .saturating_mul(spec.q_heads)
            .saturating_mul(spec.head_dim);
        let kv_len = spec
            .rows
            .saturating_mul(spec.kv_heads)
            .saturating_mul(spec.head_dim);
        let qkv_len = spec
            .rows
            .saturating_mul(total_heads)
            .saturating_mul(spec.head_dim);
        check_len(buffers.q_out, q_len, "qkv q_out")?;
        check_len(buffers.k_out, kv_len, "qkv k_out")?;
        check_len(buffers.v_out, kv_len, "qkv v_out")?;
        check_len(buffers.qkv, qkv_len, "qkv input")?;
        check_len(buffers.q_norm, spec.head_dim, "qkv q_norm")?;
        check_len(buffers.k_norm, spec.head_dim, "qkv k_norm")?;
        check_len(buffers.pos_ids, spec.rows, "qkv pos_ids")?;
        if spec.rows == 0 {
            return Ok(());
        }
        let blocks =
            u32::try_from(spec.rows).map_err(|_| Error::invalid("encoder qkv grid overflow"))?;
        self.launch(
            stream,
            "encoder_qkv_norm_rope_bf16",
            (blocks, BLOCK_THREADS),
            vec![
                Argument::buffer(buffers.q_out),
                Argument::buffer(buffers.k_out),
                Argument::buffer(buffers.v_out),
                Argument::buffer(buffers.qkv),
                Argument::buffer(buffers.q_norm),
                Argument::buffer(buffers.k_norm),
                Argument::buffer(buffers.pos_ids),
                Argument::I32(index(spec.rows)?),
                Argument::I32(index(spec.q_heads)?),
                Argument::I32(index(spec.kv_heads)?),
                Argument::I32(index(spec.head_dim)?),
                Argument::F32(spec.theta),
                Argument::F32(spec.eps),
            ],
        )
    }

    fn gelu_tanh_mul(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        gate_up: Buffer<'_, Bf16>,
        (rows, inter): (usize, usize),
    ) -> Result<()> {
        let total = rows
            .checked_mul(inter)
            .ok_or_else(|| Error::invalid("encoder gelu_mul extent overflow"))?;
        check_len(out, total, "gelu_mul out")?;
        check_len(gate_up, total.saturating_mul(2), "gelu_mul gate_up")?;
        if total == 0 {
            return Ok(());
        }
        let work = if inter.is_multiple_of(VEC_BF16_WIDTH) {
            rows * (inter / VEC_BF16_WIDTH)
        } else {
            total
        };
        self.launch(
            stream,
            "encoder_gelu_tanh_mul_bf16",
            (grid(work, BLOCK_THREADS)?, BLOCK_THREADS),
            vec![
                Argument::buffer(out),
                Argument::buffer(gate_up),
                Argument::I32(index(rows)?),
                Argument::I32(index(inter)?),
            ],
        )
    }

    fn ple_gate_mul(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        gate: Buffer<'_, Bf16>,
        ple_all: Buffer<'_, Bf16>,
        (rows, num_layers, layer_idx, hidden): (usize, usize, usize, usize),
    ) -> Result<()> {
        if layer_idx >= num_layers {
            return Err(Error::invalid("encoder ple layer_idx out of bounds"));
        }
        let total = rows
            .checked_mul(hidden)
            .ok_or_else(|| Error::invalid("encoder ple extent overflow"))?;
        let ple_total = total
            .checked_mul(num_layers)
            .ok_or_else(|| Error::invalid("encoder ple_all extent overflow"))?;
        check_len(out, total, "ple out")?;
        check_len(gate, total, "ple gate")?;
        check_len(ple_all, ple_total, "ple_all")?;
        if total == 0 {
            return Ok(());
        }
        let work = if hidden.is_multiple_of(VEC_BF16_WIDTH) {
            rows * (hidden / VEC_BF16_WIDTH)
        } else {
            total
        };
        self.launch(
            stream,
            "encoder_ple_gate_mul_bf16",
            (grid(work, BLOCK_THREADS)?, BLOCK_THREADS),
            vec![
                Argument::buffer(out),
                Argument::buffer(gate),
                Argument::buffer(ple_all),
                Argument::I32(index(rows)?),
                Argument::I32(index(num_layers)?),
                Argument::I32(index(layer_idx)?),
                Argument::I32(index(hidden)?),
            ],
        )
    }

    fn bidirectional_attention(
        &self,
        stream: usize,
        buffers: EncoderAttentionBuffers<'_>,
        spec: EncoderAttentionSpec,
    ) -> Result<()> {
        let (entry, sub_tiles, threads) = match spec.head_dim {
            HEAD_DIM_64 => ("encoder_bidir_attn_bf16_d64", 1usize, ATTN_THREADS_256),
            HEAD_DIM_256 => ("encoder_bidir_attn_bf16_d256", 1usize, ATTN_THREADS_256),
            HEAD_DIM_512 => (
                "encoder_bidir_attn_bf16_d512",
                D512_SUB_TILES,
                ATTN_THREADS_512,
            ),
            other => {
                return Err(Error::unsupported(format!(
                    "CUDA bidirectional attention head_dim {other} is not supported"
                )));
            }
        };
        if spec.kv_heads == 0 || !spec.q_heads.is_multiple_of(spec.kv_heads) {
            return Err(Error::invalid("encoder attention head ratio"));
        }
        let q_len = spec
            .rows
            .saturating_mul(spec.q_heads)
            .saturating_mul(spec.head_dim);
        let kv_len = spec
            .rows
            .saturating_mul(spec.kv_heads)
            .saturating_mul(spec.head_dim);
        check_len(buffers.out, q_len, "attn out")?;
        check_len(buffers.q, q_len, "attn q")?;
        check_len(buffers.k, kv_len, "attn k")?;
        check_len(buffers.v, kv_len, "attn v")?;
        check_len(buffers.work_seq, spec.num_tiles, "attn work_seq")?;
        check_len(buffers.work_qtile, spec.num_tiles, "attn work_qtile")?;
        if spec.num_tiles == 0 || spec.rows == 0 {
            return Ok(());
        }
        let blocks = spec
            .num_tiles
            .checked_mul(sub_tiles)
            .and_then(|n| n.checked_mul(spec.q_heads))
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| Error::invalid("encoder attention grid overflow"))?;
        self.launch(
            stream,
            entry,
            (blocks, threads),
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.q),
                Argument::buffer(buffers.k),
                Argument::buffer(buffers.v),
                Argument::buffer(buffers.cu_seqlens),
                Argument::buffer(buffers.work_seq),
                Argument::buffer(buffers.work_qtile),
                Argument::I32(index(spec.num_tiles)?),
                Argument::I32(index(spec.q_heads)?),
                Argument::I32(index(spec.kv_heads)?),
                Argument::I32(index(spec.window)?),
                Argument::F32(spec.scale),
            ],
        )
    }

    fn pool(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        cu_seqlens: Buffer<'_, u32>,
        (total_rows, batch_size, hidden): (usize, usize, usize),
        mode: EncoderPoolMode,
    ) -> Result<()> {
        let out_total = batch_size
            .checked_mul(hidden)
            .ok_or_else(|| Error::invalid("encoder pool out extent overflow"))?;
        let x_total = total_rows
            .checked_mul(hidden)
            .ok_or_else(|| Error::invalid("encoder pool x extent overflow"))?;
        check_len(out, out_total, "pool out")?;
        check_len(x, x_total, "pool x")?;
        check_len(cu_seqlens, batch_size.saturating_add(1), "pool cu_seqlens")?;
        if out_total == 0 {
            return Ok(());
        }
        let mode_code = match mode {
            EncoderPoolMode::Mean => 0,
            EncoderPoolMode::Last => 1,
        };
        self.launch(
            stream,
            "encoder_pool_bf16",
            (grid(out_total, BLOCK_THREADS)?, BLOCK_THREADS),
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(cu_seqlens),
                Argument::I32(index(batch_size)?),
                Argument::I32(index(hidden)?),
                Argument::I32(mode_code),
            ],
        )
    }

    fn vision_add_pos(
        &self,
        stream: usize,
        h: Buffer<'_, Bf16>,
        pos_table: Buffer<'_, Bf16>,
        pos_xy: Buffer<'_, u32>,
        (num_patches, hidden, pos_embed_size): (usize, usize, usize),
    ) -> Result<()> {
        let total = num_patches
            .checked_mul(hidden)
            .ok_or_else(|| Error::invalid("vision add_pos extent overflow"))?;
        let table_len = pos_embed_size.saturating_mul(2).saturating_mul(hidden);
        check_len(h, total, "vision h")?;
        check_len(pos_table, table_len, "vision pos_table")?;
        check_len(pos_xy, num_patches.saturating_mul(2), "vision pos_xy")?;
        if total == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_vision_add_pos_bf16",
            (grid(total, BLOCK_THREADS)?, BLOCK_THREADS),
            vec![
                Argument::buffer(h),
                Argument::buffer(pos_table),
                Argument::buffer(pos_xy),
                Argument::I32(index(num_patches)?),
                Argument::I32(index(hidden)?),
                Argument::I32(index(pos_embed_size)?),
            ],
        )
    }

    fn vision_qkv_rope2d(
        &self,
        stream: usize,
        buffers: EncoderQkvBuffers<'_>,
        spec: EncoderQkvNormRope,
    ) -> Result<()> {
        if spec.head_dim != HEAD_DIM_64 || spec.q_heads != spec.kv_heads {
            return Err(Error::invalid(
                "vision QKV 2D RoPE requires head_dim = 64 and q_heads == kv_heads",
            ));
        }
        let width = spec.q_heads.saturating_mul(spec.head_dim);
        let qkv_len = spec
            .rows
            .saturating_mul(width)
            .saturating_mul(QKV_PROJECTIONS);
        let part_len = spec.rows.saturating_mul(width);
        check_len(buffers.q_out, part_len, "vision q_out")?;
        check_len(buffers.k_out, part_len, "vision k_out")?;
        check_len(buffers.v_out, part_len, "vision v_out")?;
        check_len(buffers.qkv, qkv_len, "vision qkv")?;
        check_len(buffers.q_norm, spec.head_dim, "vision q_norm")?;
        check_len(buffers.k_norm, spec.head_dim, "vision k_norm")?;
        check_len(
            buffers.pos_ids,
            spec.rows.saturating_mul(2),
            "vision pos_xy",
        )?;
        if spec.rows == 0 {
            return Ok(());
        }
        let blocks = spec
            .rows
            .checked_mul(spec.q_heads.saturating_mul(QKV_PROJECTIONS))
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| Error::invalid("vision qkv grid overflow"))?;
        self.launch(
            stream,
            "encoder_vision_qkv_rope2d_bf16",
            (blocks, WARP_THREADS),
            vec![
                Argument::buffer(buffers.q_out),
                Argument::buffer(buffers.k_out),
                Argument::buffer(buffers.v_out),
                Argument::buffer(buffers.qkv),
                Argument::buffer(buffers.q_norm),
                Argument::buffer(buffers.k_norm),
                Argument::buffer(buffers.pos_ids),
                Argument::I32(index(spec.rows)?),
                Argument::I32(index(spec.q_heads)?),
                Argument::I32(index(spec.head_dim)?),
                Argument::F32(spec.theta),
                Argument::F32(spec.eps),
            ],
        )
    }

    fn vision_pool_unit_norm(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        h: Buffer<'_, Bf16>,
        (ph, pw, k_pool, hidden): (usize, usize, usize, usize),
        (scale, eps): (f32, f32),
    ) -> Result<()> {
        if k_pool == 0 || !ph.is_multiple_of(k_pool) || !pw.is_multiple_of(k_pool) {
            return Err(Error::invalid(
                "vision grid not divisible by pooling kernel",
            ));
        }
        let out_rows = (ph / k_pool).saturating_mul(pw / k_pool);
        check_len(out, out_rows.saturating_mul(hidden), "vision pool out")?;
        check_len(
            h,
            ph.saturating_mul(pw).saturating_mul(hidden),
            "vision pool h",
        )?;
        if out_rows == 0 || hidden == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_vision_pool_unit_norm_bf16",
            (
                u32::try_from(out_rows).map_err(|_| Error::invalid("vision pool rows overflow"))?,
                BLOCK_THREADS,
            ),
            vec![
                Argument::buffer(out),
                Argument::buffer(h),
                Argument::I32(index(ph)?),
                Argument::I32(index(pw)?),
                Argument::I32(index(k_pool)?),
                Argument::I32(index(hidden)?),
                Argument::F32(scale),
                Argument::F32(eps),
            ],
        )
    }

    fn scatter_rows(
        &self,
        stream: usize,
        dst: Buffer<'_, Bf16>,
        src: Buffer<'_, Bf16>,
        (start_row, count, hidden): (usize, usize, usize),
    ) -> Result<()> {
        let total = count
            .checked_mul(hidden)
            .ok_or_else(|| Error::invalid("scatter_rows extent overflow"))?;
        let end = start_row
            .checked_add(count)
            .and_then(|rows| rows.checked_mul(hidden))
            .ok_or_else(|| Error::invalid("scatter_rows dst extent overflow"))?;
        check_len(dst, end, "scatter dst")?;
        check_len(src, total, "scatter src")?;
        if total == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_scatter_rows_bf16",
            (grid(total, BLOCK_THREADS)?, BLOCK_THREADS),
            vec![
                Argument::buffer(dst),
                Argument::buffer(src),
                Argument::I32(index(start_row)?),
                Argument::I32(index(count)?),
                Argument::I32(index(hidden)?),
            ],
        )
    }
}
