//! Packed bidirectional encoder PTX launchers (`kernels/encoder-ops` of the CUDA backend).
//!
//! Each launcher validates all buffer extents against the kernel's indexing before enqueueing on
//! the device's stream, and dispatches the hardware-selected variant for every operator family.
use super::cutlass_fmha;
use super::fatbin::{LoadedFatbin, MIN_SM80, embedded};
use super::runtime::{Argument, Function, LaunchSpec};
use crate::contract::buffer::{Bf16, Buffer};
use crate::contract::encoder::{
    Conv2dGeometry, ENCODER_MAX_HEAD_DIM, Encoder, EncoderAttentionBuffers, EncoderAttentionKernel,
    EncoderAttentionSpec, EncoderAttentionTile, EncoderBlockThreads, EncoderNormVariant,
    EncoderPoolMode, EncoderQkvBuffers, EncoderQkvNormRope, EncoderQkvVariant,
};
use infer_core::{Error, Result};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex, OnceLock};

/// Multi-architecture CUDA fatbin (`SM_80+` native SASS cubins + PTX fallback) built from
/// `encoder_ops.cu` during CUDA `tile` builds.
const FATBIN: &[u8] = embedded::ENCODER_OPS;
/// Threads per block for 256-thread row kernels.
const BLOCK_THREADS_256: u32 = 256;
/// Threads per block for 128-thread row/head kernels.
const BLOCK_THREADS_128: u32 = 128;
/// Threads per block for `Compact` `d64`/`d256` bidirectional `FlashAttention` (2 warps).
const ATTN_THREADS_COMPACT: u32 = 64;
/// Threads per block for `Wide` `d64`/`d256` and `Compact` `d512` attention (4 warps).
const ATTN_THREADS_WIDE: u32 = 128;
/// Threads per block for `Wide` `d512` bidirectional `FlashAttention` (8 warps).
const ATTN_THREADS_512: u32 = 256;
/// BF16 elements packed into one 128-bit `uint4` vector load/store.
const VEC_BF16_WIDTH: usize = 8;
/// Sub-tiles per 64-row worklist tile for 32-row attention kernels.
const SUB_TILES_2: usize = 2;
/// Sub-tiles per 64-row worklist tile for 16-row attention kernels.
const SUB_TILES_4: usize = 4;
/// Rows processed per CTA by paired 256-thread norm kernels.
const PAIRED_NORM_ROWS: usize = 2;
/// Packed Q, K, and V projections in fused vision attention.
const QKV_PROJECTIONS: usize = 3;
/// Supported vision-attention head dimension.
const HEAD_DIM_64: usize = 64;
/// Supported padded vision-attention head dimension.
const HEAD_DIM_128: usize = 128;
/// Supported sliding-attention head dimension.
const HEAD_DIM_256: usize = 256;
/// Supported full-attention head dimension.
const HEAD_DIM_512: usize = 512;
/// Bilinear interpolation taps per patch for vision position embeddings.
const TAPS_PER_PATCH: usize = 4;
/// Every entry point in the encoder PTX module.
const ENTRIES: [&str; 40] = [
    "encoder_embed_scale_bf16",
    "encoder_rmsnorm_bf16",
    "encoder_rmsnorm_bf16_v128",
    "encoder_rmsnorm_bf16_p256",
    "encoder_post_norm_residual_bf16",
    "encoder_post_norm_residual_bf16_v128",
    "encoder_post_norm_residual_bf16_p256",
    "encoder_post_norm_res_rmsnorm_bf16",
    "encoder_post_norm_res_rmsnorm_bf16_v128",
    "encoder_post_norm_res_rmsnorm_bf16_p256",
    "encoder_qkv_norm_rope_bf16",
    "encoder_qkv_norm_rope_head_bf16",
    "encoder_gelu_tanh_mul_bf16",
    "encoder_ple_gate_mul_bf16",
    "encoder_bidir_attn_bf16_d64",
    "encoder_bidir_attn_bf16_d64_br32",
    "encoder_bidir_attn_bf16_d128",
    "encoder_bidir_attn_bf16_d128_br32",
    "encoder_bidir_attn_bf16_d256",
    "encoder_bidir_attn_bf16_d256_br32",
    "encoder_bidir_attn_bf16_d512",
    "encoder_bidir_attn_bf16_d512_br16",
    "encoder_pool_bf16",
    "encoder_vision_add_pos_bf16",
    "encoder_vision_qkv_rope2d_bf16",
    "encoder_vision_pool_unit_norm_bf16",
    "encoder_scatter_rows_bf16",
    "encoder_layernorm_bias_bf16",
    "encoder_gelu_erf_bf16",
    "encoder_gelu_tanh_bf16",
    "encoder_silu_bf16",
    "encoder_f32_to_bf16",
    "encoder_add_pos_taps_bf16",
    "encoder_split_qkv_rope_bf16",
    "encoder_pad_heads_bf16",
    "encoder_unpad_heads_bf16",
    "encoder_bias_add_bf16",
    "encoder_add_bf16",
    "encoder_im2col_bf16",
    "encoder_map_tokens_bf16",
];

struct Entries(BTreeMap<&'static str, Arc<Function>>);

fn ptx_sha256_hex() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let bytes = Sha256::digest(FATBIN);
        let mut hex = String::with_capacity(bytes.len() * 2);
        for byte in bytes {
            let _ = write!(&mut hex, "{byte:02x}");
        }
        hex
    })
}

fn entries(ordinal: usize) -> Result<Option<Arc<Entries>>> {
    static LOADED: OnceLock<Mutex<BTreeMap<usize, Option<Arc<Entries>>>>> = OnceLock::new();
    let cache = LOADED.get_or_init(Mutex::default);
    let poisoned = || Error::invariant("encoder kernel module cache poisoned");
    let cached = cache.lock().map_err(|_| poisoned())?.get(&ordinal).cloned();
    if let Some(entries) = cached {
        return Ok(entries);
    }
    let loaded = match LoadedFatbin::load(ordinal, "encoder-ops", MIN_SM80, FATBIN)? {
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

fn norm_launch_shape(
    rows: usize,
    variant: EncoderNormVariant,
    names: (&'static str, &'static str, &'static str),
) -> Result<(&'static str, u32, u32)> {
    let (entry, blocks, threads) = match variant {
        EncoderNormVariant::Block256 => (names.0, rows, BLOCK_THREADS_256),
        EncoderNormVariant::Block128Vec => (names.1, rows, BLOCK_THREADS_128),
        EncoderNormVariant::Paired256Vec => {
            (names.2, rows.div_ceil(PAIRED_NORM_ROWS), BLOCK_THREADS_256)
        }
    };
    let blocks = u32::try_from(blocks).map_err(|_| Error::invalid("encoder norm rows overflow"))?;
    Ok((entry, blocks, threads))
}

fn attention_launch_shape(
    head_dim: usize,
    tile: EncoderAttentionTile,
) -> Result<(&'static str, usize, u32)> {
    match (head_dim, tile) {
        (HEAD_DIM_64, EncoderAttentionTile::Wide) => {
            Ok(("encoder_bidir_attn_bf16_d64", 1, ATTN_THREADS_WIDE))
        }
        (HEAD_DIM_64, EncoderAttentionTile::Compact) => Ok((
            "encoder_bidir_attn_bf16_d64_br32",
            SUB_TILES_2,
            ATTN_THREADS_COMPACT,
        )),
        (HEAD_DIM_128, EncoderAttentionTile::Wide) => {
            Ok(("encoder_bidir_attn_bf16_d128", 1, ATTN_THREADS_WIDE))
        }
        (HEAD_DIM_128, EncoderAttentionTile::Compact) => Ok((
            "encoder_bidir_attn_bf16_d128_br32",
            SUB_TILES_2,
            ATTN_THREADS_COMPACT,
        )),
        (HEAD_DIM_256, EncoderAttentionTile::Wide) => {
            Ok(("encoder_bidir_attn_bf16_d256", 1, ATTN_THREADS_WIDE))
        }
        (HEAD_DIM_256, EncoderAttentionTile::Compact) => Ok((
            "encoder_bidir_attn_bf16_d256_br32",
            SUB_TILES_2,
            ATTN_THREADS_COMPACT,
        )),
        (HEAD_DIM_512, EncoderAttentionTile::Wide) => Ok((
            "encoder_bidir_attn_bf16_d512",
            SUB_TILES_2,
            ATTN_THREADS_512,
        )),
        (HEAD_DIM_512, EncoderAttentionTile::Compact) => Ok((
            "encoder_bidir_attn_bf16_d512_br16",
            SUB_TILES_4,
            ATTN_THREADS_WIDE,
        )),
        (other, _) => Err(Error::unsupported(format!(
            "CUDA bidirectional attention head_dim {other} is not supported"
        ))),
    }
}

/// Packed bidirectional encoder kernels of one device.
pub struct FatbinEncoder {
    ordinal: usize,
}

impl FatbinEncoder {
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
        LaunchSpec::grid_1d(Arc::clone(function), grid_dim, threads, arguments)
            .enqueue_on_stream_id(stream)
    }
}

impl Encoder for FatbinEncoder {
    fn ptx_fingerprint(&self) -> Result<String> {
        Ok(ptx_sha256_hex().to_owned())
    }

    fn preload(&self) -> Result<()> {
        entries(self.ordinal)?
            .ok_or_else(|| Error::unsupported("encoder kernels unavailable on this device"))?;
        // The CUTLASS module probes its launch facts with a synchronizing launch, which must
        // happen here, before any capture; a device below SM80 simply has no CUTLASS cell.
        cutlass_fmha::preload(self.ordinal)?;
        Ok(())
    }

    fn embed_scale(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        table: Buffer<'_, Bf16>,
        tokens: Buffer<'_, u32>,
        (rows, hidden, vocab_size): (usize, usize, usize),
        (scale, block_threads): (f32, EncoderBlockThreads),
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
        let threads = block_threads.threads();
        self.launch(
            stream,
            "encoder_embed_scale_bf16",
            (grid(total, threads)?, threads),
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
        (pre_scale, eps, variant): (f32, f32, EncoderNormVariant),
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
        let (entry, blocks, threads) = norm_launch_shape(
            rows,
            variant,
            (
                "encoder_rmsnorm_bf16",
                "encoder_rmsnorm_bf16_v128",
                "encoder_rmsnorm_bf16_p256",
            ),
        )?;
        self.launch(
            stream,
            entry,
            (blocks, threads),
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
        (eps, variant): (f32, EncoderNormVariant),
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
        let (entry, blocks, threads) = norm_launch_shape(
            rows,
            variant,
            (
                "encoder_post_norm_residual_bf16",
                "encoder_post_norm_residual_bf16_v128",
                "encoder_post_norm_residual_bf16_p256",
            ),
        )?;
        self.launch(
            stream,
            entry,
            (blocks, threads),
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
        (eps, variant): (f32, EncoderNormVariant),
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
        let (entry, blocks, threads) = norm_launch_shape(
            rows,
            variant,
            (
                "encoder_post_norm_res_rmsnorm_bf16",
                "encoder_post_norm_res_rmsnorm_bf16_v128",
                "encoder_post_norm_res_rmsnorm_bf16_p256",
            ),
        )?;
        self.launch(
            stream,
            entry,
            (blocks, threads),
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
        let (entry, blocks, threads) = match spec.variant {
            EncoderQkvVariant::RowBlock => (
                "encoder_qkv_norm_rope_bf16",
                u32::try_from(spec.rows)
                    .map_err(|_| Error::invalid("encoder qkv grid overflow"))?,
                BLOCK_THREADS_256,
            ),
            EncoderQkvVariant::HeadBlock => {
                let grid_x = spec
                    .rows
                    .checked_mul(total_heads)
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| Error::invalid("encoder qkv head grid overflow"))?;
                let threads = if spec.head_dim == HEAD_DIM_256 {
                    BLOCK_THREADS_128
                } else {
                    BLOCK_THREADS_256
                };
                ("encoder_qkv_norm_rope_head_bf16", grid_x, threads)
            }
        };
        self.launch(
            stream,
            entry,
            (blocks, threads),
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
        block_threads: EncoderBlockThreads,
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
        let threads = block_threads.threads();
        self.launch(
            stream,
            "encoder_gelu_tanh_mul_bf16",
            (grid(work, threads)?, threads),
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
        block_threads: EncoderBlockThreads,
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
        let threads = block_threads.threads();
        self.launch(
            stream,
            "encoder_ple_gate_mul_bf16",
            (grid(work, threads)?, threads),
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
        if spec.q_heads == 0 || spec.kv_heads == 0 || !spec.q_heads.is_multiple_of(spec.kv_heads) {
            return Err(Error::invalid("encoder attention head ratio"));
        }
        let extent = |heads: usize| {
            spec.rows
                .checked_mul(heads)
                .and_then(|n| n.checked_mul(spec.head_dim))
                .ok_or_else(|| Error::invalid("encoder attention extent overflow"))
        };
        let (q_len, kv_len) = (extent(spec.q_heads)?, extent(spec.kv_heads)?);
        check_len(buffers.out, q_len, "attn out")?;
        check_len(buffers.q, q_len, "attn q")?;
        check_len(buffers.k, kv_len, "attn k")?;
        check_len(buffers.v, kv_len, "attn v")?;
        check_len(buffers.work_seq, spec.num_tiles, "attn work_seq")?;
        check_len(buffers.work_qtile, spec.num_tiles, "attn work_qtile")?;
        if spec.choice.kernel == EncoderAttentionKernel::CutlassFmha {
            return cutlass_fmha::launch(self.ordinal, stream, &buffers, &spec);
        }
        let (entry, sub_tiles, threads) = attention_launch_shape(spec.head_dim, spec.choice.tile)?;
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
        (mode, block_threads): (EncoderPoolMode, EncoderBlockThreads),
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
        let threads = block_threads.threads();
        self.launch(
            stream,
            "encoder_pool_bf16",
            (grid(out_total, threads)?, threads),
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
        block_threads: EncoderBlockThreads,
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
        let threads = block_threads.threads();
        self.launch(
            stream,
            "encoder_vision_add_pos_bf16",
            (grid(total, threads)?, threads),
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
        let total_warps = spec
            .rows
            .checked_mul(spec.q_heads.saturating_mul(QKV_PROJECTIONS))
            .ok_or_else(|| Error::invalid("vision qkv grid overflow"))?;
        let blocks = u32::try_from(total_warps.div_ceil(spec.vision_warps.warps()))
            .map_err(|_| Error::invalid("vision qkv grid overflow"))?;
        self.launch(
            stream,
            "encoder_vision_qkv_rope2d_bf16",
            (blocks, spec.vision_warps.threads()),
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
                BLOCK_THREADS_256,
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
        block_threads: EncoderBlockThreads,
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
        let threads = block_threads.threads();
        self.launch(
            stream,
            "encoder_scatter_rows_bf16",
            (grid(total, threads)?, threads),
            vec![
                Argument::buffer(dst),
                Argument::buffer(src),
                Argument::I32(index(start_row)?),
                Argument::I32(index(count)?),
                Argument::I32(index(hidden)?),
            ],
        )
    }

    fn layernorm_bias(
        &self,
        stream: usize,
        (out, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (weight, bias): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (rows, dim): (usize, usize),
        eps: f32,
    ) -> Result<()> {
        let total = rows
            .checked_mul(dim)
            .ok_or_else(|| Error::invalid("encoder layer norm extent overflow"))?;
        check_len(out, total, "layer norm out")?;
        check_len(x, total, "layer norm input")?;
        check_len(weight, dim, "layer norm weight")?;
        check_len(bias, dim, "layer norm bias")?;
        if total == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_layernorm_bias_bf16",
            (
                u32::try_from(rows).map_err(|_| Error::invalid("encoder rows exceed u32"))?,
                BLOCK_THREADS_256,
            ),
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(weight),
                Argument::buffer(bias),
                Argument::I32(index(rows)?),
                Argument::I32(index(dim)?),
                Argument::F32(eps),
            ],
        )
    }

    fn gelu_erf(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        count: usize,
    ) -> Result<()> {
        check_len(out, count, "gelu out")?;
        check_len(x, count, "gelu input")?;
        if count == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_gelu_erf_bf16",
            (grid(count, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::I32(index(count)?),
            ],
        )
    }

    fn bias_add(
        &self,
        stream: usize,
        (out, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        bias: Buffer<'_, Bf16>,
        (rows, dim): (usize, usize),
    ) -> Result<()> {
        let total = rows
            .checked_mul(dim)
            .ok_or_else(|| Error::invalid("encoder bias extent overflow"))?;
        check_len(out, total, "bias out")?;
        check_len(x, total, "bias input")?;
        check_len(bias, dim, "bias vector")?;
        if total == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_bias_add_bf16",
            (grid(total, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(bias),
                Argument::I32(index(rows)?),
                Argument::I32(index(dim)?),
            ],
        )
    }

    fn add(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        (a, b): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        count: usize,
    ) -> Result<()> {
        check_len(out, count, "add out")?;
        check_len(a, count, "add left")?;
        check_len(b, count, "add right")?;
        if count == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_add_bf16",
            (grid(count, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(out),
                Argument::buffer(a),
                Argument::buffer(b),
                Argument::I32(index(count)?),
            ],
        )
    }

    fn im2col(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        geometry: Conv2dGeometry,
    ) -> Result<()> {
        let [out_h, out_w] = geometry.output()?;
        let input = [
            geometry.maps,
            geometry.height,
            geometry.width,
            geometry.channels,
        ]
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .ok_or_else(|| Error::invalid("encoder im2col input overflow"))?;
        let total = [geometry.maps, out_h, out_w, geometry.columns()?]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| Error::invalid("encoder im2col output overflow"))?;
        check_len(out, total, "im2col out")?;
        check_len(x, input, "im2col input")?;
        if total == 0 {
            return Ok(());
        }
        let [kernel_h, kernel_w] = geometry.kernel;
        let [stride_h, stride_w] = geometry.stride;
        let [pad_h, pad_w] = geometry.padding;
        self.launch(
            stream,
            "encoder_im2col_bf16",
            (grid(total, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::I32(index(geometry.maps)?),
                Argument::I32(index(geometry.height)?),
                Argument::I32(index(geometry.width)?),
                Argument::I32(index(geometry.channels)?),
                Argument::I32(index(kernel_h)?),
                Argument::I32(index(kernel_w)?),
                Argument::I32(index(stride_h)?),
                Argument::I32(index(stride_w)?),
                Argument::I32(index(pad_h)?),
                Argument::I32(index(pad_w)?),
                Argument::I32(index(out_h)?),
                Argument::I32(index(out_w)?),
            ],
        )
    }

    fn map_tokens(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        (maps, height, width, channels): (usize, usize, usize, usize),
    ) -> Result<()> {
        let total = [maps, height, width, channels]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| Error::invalid("encoder token map overflow"))?;
        check_len(out, total, "token map out")?;
        check_len(x, total, "token map input")?;
        if total == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_map_tokens_bf16",
            (grid(total, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::I32(index(maps)?),
                Argument::I32(index(height)?),
                Argument::I32(index(width)?),
                Argument::I32(index(channels)?),
            ],
        )
    }

    fn gelu_tanh(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        count: usize,
    ) -> Result<()> {
        check_len(out, count, "gelu_tanh out")?;
        check_len(x, count, "gelu_tanh input")?;
        if count == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_gelu_tanh_bf16",
            (grid(count, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::I32(index(count)?),
            ],
        )
    }

    fn silu(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        count: usize,
    ) -> Result<()> {
        check_len(out, count, "silu out")?;
        check_len(x, count, "silu input")?;
        if count == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_silu_bf16",
            (grid(count, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::I32(index(count)?),
            ],
        )
    }

    fn f32_to_bf16(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, f32>,
        count: usize,
    ) -> Result<()> {
        check_len(out, count, "f32_to_bf16 out")?;
        check_len(x, count, "f32_to_bf16 input")?;
        if count == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_f32_to_bf16",
            (grid(count, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::I32(index(count)?),
            ],
        )
    }

    fn add_pos_taps(
        &self,
        stream: usize,
        h: Buffer<'_, Bf16>,
        pos_table: Buffer<'_, Bf16>,
        tap_indices: Buffer<'_, u32>,
        tap_weights: Buffer<'_, f32>,
        (patches, hidden, table_rows): (usize, usize, usize),
    ) -> Result<()> {
        let total = patches
            .checked_mul(hidden)
            .ok_or_else(|| Error::invalid("add_pos_taps overflow"))?;
        check_len(h, total, "add_pos_taps h")?;
        check_len(pos_table, table_rows * hidden, "add_pos_taps table")?;
        check_len(
            tap_indices,
            patches * TAPS_PER_PATCH,
            "add_pos_taps indices",
        )?;
        check_len(
            tap_weights,
            patches * TAPS_PER_PATCH,
            "add_pos_taps weights",
        )?;
        if total == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_add_pos_taps_bf16",
            (grid(total, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(h),
                Argument::buffer(pos_table),
                Argument::buffer(tap_indices),
                Argument::buffer(tap_weights),
                Argument::I32(index(patches)?),
                Argument::I32(index(hidden)?),
                Argument::I32(index(table_rows)?),
            ],
        )
    }

    fn split_qkv_rope(
        &self,
        stream: usize,
        (q_out, k_out, v_out): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        qkv: Buffer<'_, Bf16>,
        rope: Option<(Buffer<'_, f32>, Buffer<'_, f32>)>,
        (rows, heads, head_dim): (usize, usize, usize),
    ) -> Result<()> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(Error::invalid("split_qkv_rope head_dim must be even"));
        }
        let hidden = heads
            .checked_mul(head_dim)
            .ok_or_else(|| Error::invalid("split_qkv_rope hidden overflow"))?;
        let half = head_dim / 2;
        let total_pairs = rows
            .checked_mul(heads * half)
            .ok_or_else(|| Error::invalid("split_qkv_rope pairs overflow"))?;
        check_len(q_out, rows * hidden, "split_qkv_rope q_out")?;
        check_len(k_out, rows * hidden, "split_qkv_rope k_out")?;
        check_len(v_out, rows * hidden, "split_qkv_rope v_out")?;
        check_len(qkv, rows * QKV_PROJECTIONS * hidden, "split_qkv_rope qkv")?;
        let (cos_arg, sin_arg) = match rope {
            Some((cos, sin)) => {
                check_len(cos, rows * half, "split_qkv_rope cos")?;
                check_len(sin, rows * half, "split_qkv_rope sin")?;
                (Argument::buffer(cos), Argument::buffer(sin))
            }
            None => (Argument::Address(0), Argument::Address(0)),
        };
        if total_pairs == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_split_qkv_rope_bf16",
            (grid(total_pairs, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(q_out),
                Argument::buffer(k_out),
                Argument::buffer(v_out),
                Argument::buffer(qkv),
                cos_arg,
                sin_arg,
                Argument::I32(index(rows)?),
                Argument::I32(index(heads)?),
                Argument::I32(index(head_dim)?),
            ],
        )
    }

    fn pad_heads(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        src: Buffer<'_, Bf16>,
        (rows, heads, src_dim, dst_dim): (usize, usize, usize, usize),
    ) -> Result<()> {
        if src_dim > dst_dim {
            return Err(Error::invalid("pad_heads src_dim exceeds dst_dim"));
        }
        let total = rows
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(dst_dim))
            .ok_or_else(|| Error::invalid("pad_heads overflow"))?;
        check_len(out, total, "pad_heads out")?;
        check_len(src, rows * heads * src_dim, "pad_heads src")?;
        if total == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_pad_heads_bf16",
            (grid(total, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(out),
                Argument::buffer(src),
                Argument::I32(index(rows)?),
                Argument::I32(index(heads)?),
                Argument::I32(index(src_dim)?),
                Argument::I32(index(dst_dim)?),
            ],
        )
    }

    fn unpad_heads(
        &self,
        stream: usize,
        out: Buffer<'_, Bf16>,
        src: Buffer<'_, Bf16>,
        (rows, heads, src_dim, dst_dim): (usize, usize, usize, usize),
    ) -> Result<()> {
        if src_dim > dst_dim {
            return Err(Error::invalid("unpad_heads src_dim exceeds dst_dim"));
        }
        let total = rows
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(src_dim))
            .ok_or_else(|| Error::invalid("unpad_heads overflow"))?;
        check_len(out, total, "unpad_heads out")?;
        check_len(src, rows * heads * dst_dim, "unpad_heads src")?;
        if total == 0 {
            return Ok(());
        }
        self.launch(
            stream,
            "encoder_unpad_heads_bf16",
            (grid(total, BLOCK_THREADS_256)?, BLOCK_THREADS_256),
            vec![
                Argument::buffer(out),
                Argument::buffer(src),
                Argument::I32(index(rows)?),
                Argument::I32(index(heads)?),
                Argument::I32(index(src_dim)?),
                Argument::I32(index(dst_dim)?),
            ],
        )
    }
}
