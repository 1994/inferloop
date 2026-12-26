//! Device weights for two-pass self-drafting: low-rank adapter overlay and learned tree scorer.
use super::scorer::TreeScorerScratch;
use crate::buffers::buffer;
use crate::constants::METADATA_FIELDS;
use crate::device::CudaDevice;
use crate::device::cublaslt;
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::resident::ActivationArena;
use crate::resident::planning::draft_quote::DraftQuote;
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    Buffer, DraftNorm, DraftProjection, DraftTreeLayerNorm, DraftWeight, Kernels, NARROW_GRANULE,
    Recording,
};
use infer_ir::{DataflowGraph, TensorOp, TensorStorage};
use infer_models::{
    DeviceWeight, LiteTreeConfig, QuantizedPackage, SoloSpecPackage, TensorDtype, WeightSource,
};
use std::collections::BTreeMap;
use std::iter::{once, successors};

/// Maximum bytes accepted when reading one adapter or head tensor from safetensors.
const MAX_TENSOR_READ_BYTES: u64 = 1 << 30;
/// Maximum bytes accepted when reading the target input embedding table.
const MAX_EMBED_READ_BYTES: u64 = 1 << 33;
/// Rows processed per host chunk when preprojecting vocabulary tables.
const VOCAB_CHUNK_ROWS: usize = 4096;
/// Normalization epsilon matching `RMSNorm` and `LayerNorm` inside the learned tree head.
const NORM_EPS: f32 = 1e-5;
/// Number of `i32` tree metadata arrays per slot (`parents`, `depths`, `ancestor_masks`, `path`).
const SLOT_TREE_META_ARRAYS: usize = 4;
/// Number of `i32` packed drafted tree output arrays (`tokens`, `parents`, `depths`).
const TREE_OUT_ARRAYS: usize = 3;
/// Byte width of one `(i32 id, f32 log_prob)` top-`K` candidate pair.
const TOP_K_PAIR_BYTES: u64 = (size_of::<i32>() + size_of::<f32>()) as u64;
/// Number of non-aliasing F32 `out_dim` scratch buffers in `LoraScratch` (`base`, `output`, `delta`).
const LORA_OUT_SCRATCH_COUNT: u64 = 3;
/// Byte width of one little-endian IEEE-754 `f32` value.
const F32_BYTES: usize = size_of::<f32>();
/// Default verification tree budget when an adapter is loaded without a learned head.
const DEFAULT_TREE_BUDGET: usize = 32;

/// Distinct non-aliasing F32 buffers for one `LoRA` overlay launch (`out = base_out + x A^T B_s^T`).
#[derive(Clone, Copy)]
pub struct OverlayBuffers<'a> {
    pub input: Buffer<'a, f32>,
    pub base_out: Buffer<'a, f32>,
    pub out: Buffer<'a, f32>,
    pub mid_scratch: Buffer<'a, f32>,
    pub delta_scratch: Buffer<'a, f32>,
}

/// One target projection's uploaded BF16 `LoRA` pair `(A: [rank, in_dim], B_scaled: [out_dim, rank])`.
pub struct AdapterLayerPair {
    pub a: Allocation<bf16>,
    pub b: Allocation<bf16>,
    pub in_dim: usize,
    pub out_dim: usize,
}

/// All uploaded `LoRA` pairs for a two-pass self-draft adapter, keyed by target weight slot name.
#[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
pub struct AdapterOverlay {
    pub rank: usize,
    pub scale: f32,
    layers: BTreeMap<String, AdapterLayerPair>,
    total_bytes: u64,
}

fn checked_mul_u64(a: usize, b: usize) -> Result<u64> {
    (a as u64)
        .checked_mul(b as u64)
        .ok_or_else(|| Error::invalid("self-draft byte size overflow"))
}

fn read_as_f32(package: &mut QuantizedPackage, source: &WeightSource) -> Result<Vec<f32>> {
    let raw = package.read(source, MAX_TENSOR_READ_BYTES)?;
    decode_floats(&raw, source.dtype)
}

fn decode_floats(raw: &[u8], dtype: TensorDtype) -> Result<Vec<f32>> {
    match dtype {
        TensorDtype::F32 => {
            if !raw.len().is_multiple_of(size_of::<f32>()) {
                return Err(Error::invalid("F32 tensor byte length not multiple of 4"));
            }
            Ok(raw
                .as_chunks::<F32_BYTES>()
                .0
                .iter()
                .map(|&chunk| f32::from_le_bytes(chunk))
                .collect())
        }
        TensorDtype::BF16 => {
            if !raw.len().is_multiple_of(size_of::<u16>()) {
                return Err(Error::invalid("BF16 tensor byte length not multiple of 2"));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&chunk| bf16::from_bits(u16::from_le_bytes(chunk)).to_f32())
                .collect())
        }
        other => Err(Error::unsupported(format!(
            "unsupported self-draft tensor dtype {other:?}"
        ))),
    }
}

pub(super) fn scale_and_pack_bf16(raw: &[u8], dtype: TensorDtype, scale: f32) -> Result<Vec<bf16>> {
    match dtype {
        TensorDtype::BF16 => {
            if !raw.len().is_multiple_of(size_of::<u16>()) {
                return Err(Error::invalid("BF16 tensor byte length not multiple of 2"));
            }
            if (scale - 1.0).abs() == 0.0 {
                return Ok(raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&chunk| bf16::from_bits(u16::from_le_bytes(chunk)))
                    .collect());
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&chunk| {
                    bf16::from_f32(bf16::from_bits(u16::from_le_bytes(chunk)).to_f32() * scale)
                })
                .collect())
        }
        TensorDtype::F32 => Ok(decode_floats(raw, TensorDtype::F32)?
            .into_iter()
            .map(|v| bf16::from_f32(v * scale))
            .collect()),
        other => Err(Error::unsupported(format!(
            "unsupported self-draft tensor dtype {other:?}"
        ))),
    }
}

fn upload_bf16(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    source: &WeightSource,
) -> Result<(Allocation<bf16>, u64)> {
    upload_bf16_scaled(device, package, source, 1.0)
}

fn upload_bf16_scaled(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    source: &WeightSource,
    scale: f32,
) -> Result<(Allocation<bf16>, u64)> {
    let raw = package.read(source, MAX_TENSOR_READ_BYTES)?;
    let halves = scale_and_pack_bf16(&raw, source.dtype, scale)?;
    let bytes = checked_mul_u64(halves.len(), size_of::<bf16>())?;
    Ok((device.runtime().upload(halves)?, bytes))
}

fn upload_f32(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    source: &WeightSource,
) -> Result<(Allocation<f32>, u64)> {
    let vals = read_as_f32(package, source)?;
    let bytes = checked_mul_u64(vals.len(), size_of::<f32>())?;
    Ok((device.runtime().upload(vals)?, bytes))
}

fn require_head<'a>(spec: &'a SoloSpecPackage, name: &str) -> Result<&'a WeightSource> {
    spec.head_weights
        .get(name)
        .ok_or_else(|| Error::invalid(format!("tree scorer head missing tensor '{name}'")))
}

impl AdapterOverlay {
    /// Load and upload every `LoRA` `(A, B_scaled)` pair from `spec` onto `device`.
    ///
    /// `B` is pre-multiplied by `spec.adapter.lora_scale` before BF16 narrowing so the hot path
    /// needs no separate scaling kernel.
    ///
    /// # Errors
    /// Fails on unsupported dtypes, read errors, or CUDA allocation failures.
    pub fn load(
        device: &CudaDevice,
        package: &mut QuantizedPackage,
        spec: &SoloSpecPackage,
    ) -> Result<Self> {
        let scale = spec.adapter.lora_scale;
        let mut layers = BTreeMap::new();
        let mut total_bytes = 0_u64;
        for pair in spec.lora.values() {
            let (a, a_bytes) = upload_bf16(device, package, &pair.a)?;
            let (b, b_bytes) = upload_bf16_scaled(device, package, &pair.b, scale)?;
            total_bytes = total_bytes
                .checked_add(a_bytes)
                .and_then(|n| n.checked_add(b_bytes))
                .ok_or_else(|| Error::invalid("adapter overlay byte total overflow"))?;
            layers.insert(
                pair.target_key.clone(),
                AdapterLayerPair {
                    a,
                    b,
                    in_dim: pair.a.shape[1],
                    out_dim: pair.b.shape[0],
                },
            );
        }
        Ok(Self {
            rank: spec.adapter.rank,
            scale,
            layers,
            total_bytes,
        })
    }

    /// Record `out = base_out + (input @ A^T) @ B_scaled^T` if `target_key` has an attached
    /// adapter pair, returning `false` otherwise.
    ///
    /// All buffers must be distinct to satisfy `core_mlp_residual`'s `__restrict__` contract.
    ///
    /// # Errors
    /// Fails if a buffer length disagrees with `(rows, in_dim, rank, out_dim)` or recording fails.
    pub fn record_overlay_f32(
        &self,
        device: &CudaDevice,
        recording: &Recording<'_>,
        target_key: &str,
        rows: usize,
        bufs: OverlayBuffers<'_>,
    ) -> Result<bool> {
        let Some(pair) = self.get(target_key) else {
            return Ok(false);
        };
        let kernels = device.kernels();
        kernels.draft.project(
            recording,
            DraftWeight::Dense(pair.a.bf16_buffer()),
            DraftProjection {
                out: bufs.mid_scratch,
                input: bufs.input,
                rows,
                columns: pair.in_dim,
            },
        )?;
        kernels.draft.project(
            recording,
            DraftWeight::Dense(pair.b.bf16_buffer()),
            DraftProjection {
                out: bufs.delta_scratch,
                input: bufs.mid_scratch,
                rows,
                columns: self.rank,
            },
        )?;
        kernels
            .mlp
            .residual(recording, bufs.out, bufs.delta_scratch, bufs.base_out)?;
        Ok(true)
    }

    /// Lookup the uploaded `LoRA` pair attached to a target projection key.
    #[must_use]
    pub fn get(&self, target_key: &str) -> Option<&AdapterLayerPair> {
        self.layers.get(target_key)
    }

    /// Iterate over all uploaded `(target_key, pair)` entries.
    pub fn iter_pairs(&self) -> impl Iterator<Item = (&str, &AdapterLayerPair)> {
        self.layers.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Total device bytes held by uploaded adapter weights.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Number of target projections carrying a `LoRA` pair.
    #[must_use]
    #[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
    pub const fn len(&self) -> usize {
        self.layers.len()
    }

    /// Whether the overlay carries no projections.
    #[must_use]
    #[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
    pub const fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

/// Uploaded weights and preprojected vocabulary tables for the learned tree-scoring head.
#[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
pub struct TreeScorerWeights {
    pub config: LiteTreeConfig,
    pub vocab: usize,
    pub w_hidden: Allocation<bf16>,
    pub m_weight: Allocation<bf16>,
    pub w_mix: Allocation<bf16>,
    pub mlp0_w: Allocation<f32>,
    pub mlp0_b: Allocation<f32>,
    pub mlp2_w: Allocation<f32>,
    pub mlp2_b: Allocation<f32>,
    pub q_rank: Allocation<f32>,
    pub log_a: Allocation<f32>,
    pub t_bias: Allocation<f32>,
    pub eq_w: Allocation<f32>,
    pub bn_w: Allocation<f32>,
    pub g_w: Allocation<f32>,
    pub gh_w: Allocation<f32>,
    pub unary: Allocation<f32>,
    pub child: Allocation<f32>,
    pub parent: Allocation<f32>,
    total_bytes: u64,
}

fn find_embed_source(package: &QuantizedPackage) -> Result<(WeightSource, usize, usize)> {
    let found = package
        .weights
        .iter()
        .find(|(key, _)| key.ends_with("embed_tokens.weight"))
        .ok_or_else(|| Error::invalid("target package missing embed_tokens.weight"))?;
    let data = match found.1 {
        DeviceWeight::Float { data } => data.clone(),
        other => {
            return Err(Error::unsupported(format!(
                "tree scorer requires floating embed_tokens.weight, got {other:?}"
            )));
        }
    };
    if data.shape.len() != 2 {
        return Err(Error::invalid("embed_tokens.weight must be rank 2"));
    }
    let (rows, cols) = (data.shape[0], data.shape[1]);
    Ok((data, rows, cols))
}

fn decode_bf16_slice(raw: &[u8]) -> Result<Vec<bf16>> {
    if !raw.len().is_multiple_of(size_of::<u16>()) {
        return Err(Error::invalid("BF16 tensor byte length not multiple of 2"));
    }
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&chunk| bf16::from_bits(u16::from_le_bytes(chunk)))
        .collect())
}

fn pack_f32_to_bf16(values: &[f32]) -> Vec<bf16> {
    values.iter().map(|&v| bf16::from_f32(v)).collect()
}

struct VocabScratch {
    widened: Allocation<f32>,
    norm: Allocation<f32>,
    narrowed: Allocation<bf16>,
    parent_raw: Allocation<f32>,
}

struct VocabTables {
    unary: Allocation<f32>,
    child: Allocation<f32>,
    parent: Allocation<f32>,
}

struct VocabWeights {
    ones: Allocation<f32>,
    w_bf16: Allocation<bf16>,
    wv_bf16: Allocation<bf16>,
    wu_bf16: Allocation<bf16>,
}

fn record_vocab_pre(
    kernels: &Kernels,
    recording: &Recording<'_>,
    (weights, scratch, out): (&VocabWeights, &VocabScratch, &VocabTables),
    (input_bf16, input_f32): (Option<&Allocation<bf16>>, Option<&Allocation<f32>>),
    (start, rows, dim, rank): (usize, usize, usize, usize),
    use_cublas: bool,
) -> Result<()> {
    let elems = rows * dim;
    let rank_elems = rows * rank;
    let stop = start + rows;
    let in_buf = match (input_bf16, input_f32) {
        (Some(src), None) => {
            let widened = buffer(&scratch.widened)?.slice(0..elems)?;
            kernels.state.widen_bf16(recording, widened, buffer(src)?)?;
            widened
        }
        (None, Some(src)) => buffer(src)?,
        _ => return Err(Error::invalid("vocab chunk requires one input buffer")),
    };
    let norm_buf = buffer(&scratch.norm)?.slice(0..elems)?;
    kernels.draft.norm(
        recording,
        DraftNorm {
            out: norm_buf,
            input: in_buf,
            weight: buffer(&weights.ones)?,
            dim,
            tile: 0,
            epsilon: NORM_EPS,
        },
    )?;
    if use_cublas {
        let narrowed = buffer(&scratch.narrowed)?.slice(0..elems)?;
        return kernels
            .projection
            .narrow_bf16(recording, narrowed, norm_buf);
    }
    let proj_in = |out_buf| DraftProjection {
        out: out_buf,
        input: norm_buf,
        rows,
        columns: dim,
    };
    kernels.draft.project(
        recording,
        DraftWeight::Dense(weights.w_bf16.bf16_buffer()),
        proj_in(buffer(&out.unary)?.slice(start..stop)?),
    )?;
    kernels.draft.project(
        recording,
        DraftWeight::Dense(weights.wv_bf16.bf16_buffer()),
        proj_in(buffer(&out.child)?.slice(start * rank..stop * rank)?),
    )?;
    let parent_raw = buffer(&scratch.parent_raw)?.slice(0..rank_elems)?;
    kernels.draft.project(
        recording,
        DraftWeight::Dense(weights.wu_bf16.bf16_buffer()),
        proj_in(parent_raw),
    )?;
    kernels.draft.tree_layer_norm(
        recording,
        DraftTreeLayerNorm {
            out: buffer(&out.parent)?.slice(start * rank..stop * rank)?,
            input: parent_raw,
            depth: rows,
            dim: rank,
        },
    )
}

fn run_vocab_chunk(
    device: &CudaDevice,
    kernels: &Kernels,
    embed_raw: &[u8],
    embed_dtype: TensorDtype,
    (weights, scratch, out): (&VocabWeights, &VocabScratch, &VocabTables),
    (start, rows, dim, rank): (usize, usize, usize, usize),
    use_cublas: bool,
) -> Result<()> {
    let elem_bytes = match embed_dtype {
        TensorDtype::BF16 => size_of::<u16>(),
        TensorDtype::F32 => size_of::<f32>(),
        other => {
            return Err(Error::unsupported(format!(
                "unsupported embedding dtype {other:?} for tree scorer"
            )));
        }
    };
    let row_bytes = dim
        .checked_mul(elem_bytes)
        .ok_or_else(|| Error::invalid("embedding row bytes overflow"))?;
    let stop = start + rows;
    let slice = &embed_raw[start * row_bytes..stop * row_bytes];
    let tile = device.tile();
    let use_cublas = use_cublas && (rows * dim).is_multiple_of(NARROW_GRANULE);
    let (in_bf16, in_f32) = match embed_dtype {
        TensorDtype::BF16 => (Some(tile.upload(decode_bf16_slice(slice)?)?), None),
        TensorDtype::F32 => (None, Some(tile.upload(decode_floats(slice, embed_dtype)?)?)),
        _ => return Err(Error::unsupported("unsupported embedding dtype")),
    };
    let pre = tile.capture(|rec| {
        record_vocab_pre(
            kernels,
            rec,
            (weights, scratch, out),
            (in_bf16.as_ref(), in_f32.as_ref()),
            (start, rows, dim, rank),
            use_cublas,
        )
    })?;
    if !use_cublas {
        return tile.sync(pre.launch());
    }
    tile.submit(&pre)?;
    let elems = rows * dim;
    let rank_elems = rows * rank;
    let narrowed = buffer(&scratch.narrowed)?.slice(0..elems)?;
    let parent_raw = buffer(&scratch.parent_raw)?.slice(0..rank_elems)?;
    cublaslt::gemm_bf16(
        device,
        [rows, 1, dim],
        narrowed,
        buffer(&weights.w_bf16)?,
        buffer(&out.unary)?.slice(start..stop)?,
    )?;
    cublaslt::gemm_bf16(
        device,
        [rows, rank, dim],
        narrowed,
        buffer(&weights.wv_bf16)?,
        buffer(&out.child)?.slice(start * rank..stop * rank)?,
    )?;
    cublaslt::gemm_bf16(
        device,
        [rows, rank, dim],
        narrowed,
        buffer(&weights.wu_bf16)?,
        parent_raw,
    )?;
    let post = tile.capture(|rec| {
        kernels.draft.tree_layer_norm(
            rec,
            DraftTreeLayerNorm {
                out: buffer(&out.parent)?.slice(start * rank..stop * rank)?,
                input: parent_raw,
                depth: rows,
                dim: rank,
            },
        )
    })?;
    // Synchronize before `in_bf16` / `in_f32` drop at the end of the chunk.
    tile.sync(post.launch())
}

pub(super) fn project_vocab_tables_gpu(
    device: &CudaDevice,
    embed_raw: &[u8],
    embed_dtype: TensorDtype,
    (vocab, dim, rank): (usize, usize, usize),
    (w_vec, wv, wu): (&[f32], &[f32], &[f32]),
) -> Result<(Allocation<f32>, Allocation<f32>, Allocation<f32>)> {
    let tile = device.tile();
    let vocab_rank = vocab
        .checked_mul(rank)
        .ok_or_else(|| Error::invalid("vocab projection element count overflow"))?;
    let tables = VocabTables {
        unary: tile.zeros::<f32>(vocab)?,
        child: tile.zeros::<f32>(vocab_rank)?,
        parent: tile.zeros::<f32>(vocab_rank)?,
    };
    if vocab == 0 {
        return Ok((tables.unary, tables.child, tables.parent));
    }
    let weights = VocabWeights {
        ones: tile.upload(vec![1.0_f32; dim])?,
        w_bf16: tile.upload(pack_f32_to_bf16(w_vec))?,
        wv_bf16: tile.upload(pack_f32_to_bf16(wv))?,
        wu_bf16: tile.upload(pack_f32_to_bf16(wu))?,
    };
    let chunk_cap = VOCAB_CHUNK_ROWS.min(vocab);
    let chunk_elems = chunk_cap
        .checked_mul(dim)
        .ok_or_else(|| Error::invalid("vocab chunk element count overflow"))?;
    let chunk_rank = chunk_cap
        .checked_mul(rank)
        .ok_or_else(|| Error::invalid("vocab chunk rank element count overflow"))?;
    let scratch = VocabScratch {
        widened: tile.zeros::<f32>(if embed_dtype == TensorDtype::BF16 {
            chunk_elems
        } else {
            0
        })?,
        norm: tile.zeros::<f32>(chunk_elems)?,
        narrowed: tile.zeros::<bf16>(chunk_elems)?,
        parent_raw: tile.zeros::<f32>(chunk_rank)?,
    };
    let use_cublas = cublaslt::available();
    let kernels = device.kernels();
    for start in (0..vocab).step_by(VOCAB_CHUNK_ROWS) {
        let rows = (start + VOCAB_CHUNK_ROWS).min(vocab) - start;
        run_vocab_chunk(
            device,
            &kernels,
            embed_raw,
            embed_dtype,
            (&weights, &scratch, &tables),
            (start, rows, dim, rank),
            use_cublas,
        )?;
    }
    Ok((tables.unary, tables.child, tables.parent))
}

impl TreeScorerWeights {
    /// Load all 17 learned head tensors and preproject target `embed_tokens` into `unary`,
    /// `child`, and `parent` tables on `device`.
    ///
    /// # Errors
    /// Fails if the head config is absent, tensors are missing, or allocation/upload fails.
    pub fn load(
        device: &CudaDevice,
        package: &mut QuantizedPackage,
        spec: &SoloSpecPackage,
    ) -> Result<Self> {
        let config = spec
            .litetree
            .ok_or_else(|| Error::invalid("self-draft package has no tree scorer head"))?;
        let (embed_src, vocab, embed_dim) = find_embed_source(package)?;
        if embed_dim != config.embed_dim {
            return Err(Error::invalid(format!(
                "embed_tokens dim {embed_dim} != tree scorer embed_dim {}",
                config.embed_dim
            )));
        }
        let embed_raw = package.read(&embed_src, MAX_EMBED_READ_BYTES)?;
        let w_vec = read_as_f32(package, require_head(spec, "w.weight")?)?;
        let wv = read_as_f32(package, require_head(spec, "Wv.weight")?)?;
        let wu = read_as_f32(package, require_head(spec, "Wu.weight")?)?;
        let (unary, child, parent) = project_vocab_tables_gpu(
            device,
            &embed_raw,
            embed_src.dtype,
            (vocab, embed_dim, config.proj_rank),
            (&w_vec, &wv, &wu),
        )?;
        let mut total_bytes = 0_u64;
        let add = |total: &mut u64, n: u64| -> Result<()> {
            *total = total
                .checked_add(n)
                .ok_or_else(|| Error::invalid("tree scorer byte total overflow"))?;
            Ok(())
        };
        let (w_hidden, n) = upload_bf16(device, package, require_head(spec, "Wh.weight")?)?;
        add(&mut total_bytes, n)?;
        let (m_weight, n) = upload_bf16(device, package, require_head(spec, "M.weight")?)?;
        add(&mut total_bytes, n)?;
        let (w_mix, n) = upload_bf16(device, package, require_head(spec, "Wm.weight")?)?;
        add(&mut total_bytes, n)?;
        let (mlp0_w, n) = upload_f32(device, package, require_head(spec, "mlp.0.weight")?)?;
        add(&mut total_bytes, n)?;
        let (mlp0_b, n) = upload_f32(device, package, require_head(spec, "mlp.0.bias")?)?;
        add(&mut total_bytes, n)?;
        let (mlp2_w, n) = upload_f32(device, package, require_head(spec, "mlp.2.weight")?)?;
        add(&mut total_bytes, n)?;
        let (mlp2_b, n) = upload_f32(device, package, require_head(spec, "mlp.2.bias")?)?;
        add(&mut total_bytes, n)?;
        let (q_rank, n) = upload_f32(device, package, require_head(spec, "q.weight")?)?;
        add(&mut total_bytes, n)?;
        let (log_a, n) = upload_f32(device, package, require_head(spec, "log_a")?)?;
        add(&mut total_bytes, n)?;
        let (t_bias, n) = upload_f32(device, package, require_head(spec, "T")?)?;
        add(&mut total_bytes, n)?;
        let (eq_w, n) = upload_f32(device, package, require_head(spec, "eq")?)?;
        add(&mut total_bytes, n)?;
        let (bn_w, n) = upload_f32(device, package, require_head(spec, "bn")?)?;
        add(&mut total_bytes, n)?;
        let (gain_w, n) = upload_f32(device, package, require_head(spec, "g")?)?;
        add(&mut total_bytes, n)?;
        let (gate_w, n) = upload_f32(device, package, require_head(spec, "gh")?)?;
        add(&mut total_bytes, n)?;
        add(
            &mut total_bytes,
            checked_mul_u64(unary.len(), size_of::<f32>())?,
        )?;
        add(
            &mut total_bytes,
            checked_mul_u64(child.len(), size_of::<f32>())?,
        )?;
        add(
            &mut total_bytes,
            checked_mul_u64(parent.len(), size_of::<f32>())?,
        )?;
        Ok(Self {
            config,
            vocab,
            w_hidden,
            m_weight,
            w_mix,
            mlp0_w,
            mlp0_b,
            mlp2_w,
            mlp2_b,
            q_rank,
            log_a,
            t_bias,
            eq_w,
            bn_w,
            g_w: gain_w,
            gh_w: gate_w,
            unary,
            child,
            parent,
            total_bytes,
        })
    }

    /// Total device bytes held by head weights and preprojected vocabulary tables.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.total_bytes
    }
}

/// Complete device weights for a two-pass self-draft speculative configuration.
pub struct SelfDraftWeights {
    pub adapter: AdapterOverlay,
    pub scorer: Option<TreeScorerWeights>,
    pub mask_token_id: Option<u32>,
    pub tree_budget: usize,
    per_slot_graph_bytes: u64,
}

fn checked_scale_u64(a: usize, b: usize, elem_bytes: usize) -> Result<u64> {
    (a as u64)
        .checked_mul(b as u64)
        .and_then(|n| n.checked_mul(elem_bytes as u64))
        .ok_or_else(|| Error::invalid("self-draft graph byte quote overflow"))
}

fn per_slot_recurrent_bytes(
    graph: &DataflowGraph,
    elems: &BTreeMap<TensorId, usize>,
    budget: usize,
) -> Result<u64> {
    let mut total = 0_u64;
    let get = |id: TensorId| {
        elems
            .get(&id)
            .copied()
            .ok_or_else(|| Error::invalid("self-draft quote missing tensor extent"))
    };
    for node in &graph.nodes {
        let node_elems = match node.op {
            TensorOp::Conv { .. } => get(node.inputs[0])?,
            TensorOp::Delta { .. } => {
                let (a, b, c) = (
                    get(node.inputs[0])?,
                    get(node.inputs[1])?,
                    get(node.inputs[2])?,
                );
                a.checked_add(b)
                    .and_then(|n| n.checked_add(c))
                    .ok_or_else(|| Error::invalid("self-draft delta staging overflow"))?
            }
            _ => continue,
        };
        total = total
            .checked_add(checked_scale_u64(node_elems, budget, F32_BYTES)?)
            .ok_or_else(|| Error::invalid("self-draft recurrent quote overflow"))?;
    }
    Ok(total)
}

fn per_slot_lora_bytes(
    graph: &DataflowGraph,
    adapter: &AdapterOverlay,
    budget: usize,
) -> Result<u64> {
    let mut max_in = 0_usize;
    let mut max_out = 0_usize;
    for spec in &graph.tensors {
        if let TensorStorage::Weight { slot } = &spec.storage
            && let Some(pair) = adapter.get(slot)
        {
            max_in = max_in.max(pair.in_dim);
            max_out = max_out.max(pair.out_dim);
        }
    }
    if max_in == 0 || max_out == 0 {
        return Ok(0);
    }
    let per_lane = (max_in as u64)
        .checked_add(
            (max_out as u64)
                .checked_mul(LORA_OUT_SCRATCH_COUNT)
                .ok_or_else(|| Error::invalid("self-draft lora out quote overflow"))?,
        )
        .and_then(|n| n.checked_add(adapter.rank as u64))
        .ok_or_else(|| Error::invalid("self-draft lora quote overflow"))?;
    let f32_bytes = per_lane
        .checked_mul(budget as u64)
        .and_then(|n| n.checked_mul(F32_BYTES as u64))
        .ok_or_else(|| Error::invalid("self-draft lora byte quote overflow"))?;
    let bf16_bytes = (max_in as u64)
        .checked_add(adapter.rank as u64)
        .and_then(|n| n.checked_mul(budget as u64))
        .and_then(|n| n.checked_mul(size_of::<bf16>() as u64))
        .ok_or_else(|| Error::invalid("self-draft lora bf16 quote overflow"))?;
    f32_bytes
        .checked_add(bf16_bytes)
        .ok_or_else(|| Error::invalid("self-draft lora total quote overflow"))
}

fn compute_per_slot_graph_bytes(
    graph: &DataflowGraph,
    adapter: &AdapterOverlay,
    budget: usize,
) -> Result<u64> {
    let arena = ActivationArena::required_bytes(graph, budget)? as u64;
    let mut elems = BTreeMap::new();
    for spec in &graph.tensors {
        elems.insert(spec.id, spec.elements()?);
    }
    let recurrent = per_slot_recurrent_bytes(graph, &elems, budget)?;
    let lora = per_slot_lora_bytes(graph, adapter, budget)?;
    let readout = match graph.hidden.and_then(|id| elems.get(&id).copied()) {
        Some(h) => checked_scale_u64(h, budget, F32_BYTES)?,
        None => 0,
    };
    // The vendor GEMM warms the head on a scratch output of its own.
    let head = match graph.logits.and_then(|id| elems.get(&id).copied()) {
        Some(vocabulary) => checked_scale_u64(vocabulary, budget, F32_BYTES)?,
        None => 0,
    };
    arena
        .checked_add(recurrent)
        .and_then(|n| n.checked_add(lora))
        .and_then(|n| n.checked_add(readout))
        .and_then(|n| n.checked_add(head))
        .ok_or_else(|| Error::invalid("self-draft per-slot graph quote overflow"))
}

impl SelfDraftWeights {
    /// Load and upload the attached self-draft package, returning `Ok(None)` when absent.
    ///
    /// # Errors
    /// Propagates read, dtype, or CUDA allocation failures.
    pub fn load(device: &CudaDevice, package: &mut QuantizedPackage) -> Result<Option<Self>> {
        let Some(spec) = package.solospec.take() else {
            return Ok(None);
        };
        let result = (|| {
            let adapter = AdapterOverlay::load(device, package, &spec)?;
            let scorer = if spec.litetree.is_some() {
                Some(TreeScorerWeights::load(device, package, &spec)?)
            } else {
                None
            };
            let tree_budget = spec.tree_budget().unwrap_or(DEFAULT_TREE_BUDGET);
            let per_slot_graph_bytes =
                compute_per_slot_graph_bytes(&package.graph, &adapter, tree_budget)?;
            Ok(Self {
                adapter,
                scorer,
                mask_token_id: spec.mask_token_id,
                tree_budget,
                per_slot_graph_bytes,
            })
        })();
        package.solospec = Some(spec);
        result.map(Some)
    }

    /// Total static device bytes held by adapter and optional tree scorer weights.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.adapter
            .bytes()
            .saturating_add(self.scorer.as_ref().map_or(0, TreeScorerWeights::bytes))
    }
}

/// Checked pooled-buffer bytes across every captured rung (`1, 2, 4, ... < slots` plus `slots`),
/// covering per-rung tree scorer scratch, per-slot graph arena/staging/overlay bytes, tree
/// metadata, top-`K` buffers, and readback storage.
pub(super) fn pooled_quote_bytes(
    scorer: Option<LiteTreeConfig>,
    budget: usize,
    per_slot_graph_bytes: u64,
    slots: usize,
) -> Result<u64> {
    if slots == 0 {
        return Ok(0);
    }
    let narrow_rungs: Vec<usize> = successors(Some(1_usize), |s| s.checked_mul(2))
        .take_while(|&s| s < slots)
        .collect();
    let rung_count = (narrow_rungs.len() + 1) as u64;
    let rung_slots: u64 = narrow_rungs
        .into_iter()
        .map(|s| s as u64)
        .chain(once(slots as u64))
        .try_fold(0_u64, |acc, s| {
            acc.checked_add(s)
                .ok_or_else(|| Error::invalid("self-draft rung slot sum overflow"))
        })?;
    let scratch_total = scorer
        .map_or(Ok(0_u64), TreeScorerScratch::scratch_bytes)?
        .checked_mul(rung_count)
        .ok_or_else(|| Error::invalid("self-draft scorer scratch quote overflow"))?;
    let meta_arrays = (SLOT_TREE_META_ARRAYS + 2 * METADATA_FIELDS + TREE_OUT_ARRAYS) as u64;
    let per_slot_meta = (budget as u64)
        .checked_mul(meta_arrays)
        .and_then(|n| n.checked_mul(F32_BYTES as u64))
        .ok_or_else(|| Error::invalid("self-draft tree metadata size overflow"))?;
    let per_slot_topk = scorer.map_or(Ok(0_u64), |cfg| {
        (cfg.depth as u64)
            .checked_mul(cfg.candidates as u64)
            .and_then(|n| n.checked_mul(TOP_K_PAIR_BYTES))
            .ok_or_else(|| Error::invalid("self-draft top-k quote overflow"))
    })?;
    let per_slot = per_slot_graph_bytes
        .checked_add(per_slot_meta)
        .and_then(|n| n.checked_add(per_slot_topk))
        .ok_or_else(|| Error::invalid("self-draft per-slot quote overflow"))?;
    scratch_total
        .checked_add(
            per_slot
                .checked_mul(rung_slots)
                .ok_or_else(|| Error::invalid("self-draft pooled rung quote overflow"))?,
        )
        .ok_or_else(|| Error::invalid("self-draft pooled quote overflow"))
}

impl DraftQuote for SelfDraftWeights {
    fn fixed_bytes(&self, _states: usize) -> Result<u64> {
        // Two-pass self-drafting reuses the target's KV cache and recurrent states.
        Ok(0)
    }

    fn pooled_bytes(&self, slots: usize, _multiprocessors: usize) -> Result<u64> {
        pooled_quote_bytes(
            self.scorer.as_ref().map(|s| s.config),
            self.tree_budget,
            self.per_slot_graph_bytes,
            slots,
        )
    }
}

#[cfg(test)]
pub(super) struct QuoteOnly {
    pub cfg: Option<LiteTreeConfig>,
    pub budget: usize,
    pub per_slot_graph_bytes: u64,
}

#[cfg(test)]
impl DraftQuote for QuoteOnly {
    fn fixed_bytes(&self, _states: usize) -> Result<u64> {
        Ok(0)
    }

    fn pooled_bytes(&self, slots: usize, _multiprocessors: usize) -> Result<u64> {
        pooled_quote_bytes(self.cfg, self.budget, self.per_slot_graph_bytes, slots)
    }
}
