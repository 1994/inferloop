//! Device weights for two-pass self-drafting: low-rank adapter overlay and learned tree scorer.
use super::scorer::TreeScorerScratch;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::resident::planning::draft_quote::DraftQuote;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{Buffer, DraftProjection, DraftWeight, Recording};
use infer_models::{
    DeviceWeight, LiteTreeConfig, QuantizedPackage, SoloSpecPackage, TensorDtype, WeightSource,
};
use std::collections::BTreeMap;

/// Maximum bytes accepted when reading one adapter or head tensor from safetensors.
const MAX_TENSOR_READ_BYTES: u64 = 1 << 30;
/// Maximum bytes accepted when reading the target input embedding table.
const MAX_EMBED_READ_BYTES: u64 = 1 << 33;
/// Rows processed per host chunk when preprojecting vocabulary tables.
const VOCAB_CHUNK_ROWS: usize = 4096;
/// Normalization epsilon matching `RMSNorm` and `LayerNorm` inside the learned tree head.
const NORM_EPS: f32 = 1e-5;
/// Number of per-slot `i32` tree metadata arrays (`parents`, `depths`, `ancestor_masks`, `path`).
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "wired into two-pass executor in Phase 2F")
)]
const SLOT_TREE_META_ARRAYS: usize = 4;
/// Byte width of one little-endian IEEE-754 `f32` value.
const F32_BYTES: usize = size_of::<f32>();
/// Default verification tree budget when an adapter is loaded without a learned head.
const DEFAULT_TREE_BUDGET: usize = 32;

/// Distinct non-aliasing F32 buffers for one `LoRA` overlay launch (`out = base_out + x A^T B_s^T`).
#[derive(Clone, Copy)]
#[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
pub struct OverlayBuffers<'a> {
    pub input: Buffer<'a, f32>,
    pub base_out: Buffer<'a, f32>,
    pub out: Buffer<'a, f32>,
    pub mid_scratch: Buffer<'a, f32>,
    pub delta_scratch: Buffer<'a, f32>,
}

/// One target projection's uploaded BF16 `LoRA` pair `(A: [rank, in_dim], B_scaled: [out_dim, rank])`.
#[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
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
    #[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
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
    #[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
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

    /// Total device bytes held by uploaded adapter weights.
    #[must_use]
    #[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
    pub const fn bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Number of target projections carrying a `LoRA` pair.
    #[must_use]
    #[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Whether the overlay carries no projections.
    #[must_use]
    #[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
    pub fn is_empty(&self) -> bool {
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

fn project_vocab_tables(
    embed_raw: &[u8],
    embed_dtype: TensorDtype,
    (vocab, dim, rank): (usize, usize, usize),
    (w_vec, wv, wu): (&[f32], &[f32], &[f32]),
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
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
    let mut unary = vec![0.0_f32; vocab];
    let mut child = vec![0.0_f32; vocab * rank];
    let mut parent = vec![0.0_f32; vocab * rank];
    let dim_u32 = u32::try_from(dim).map_err(|_| Error::invalid("embed dim exceeds u32"))?;
    let rank_u32 = u32::try_from(rank).map_err(|_| Error::invalid("proj rank exceeds u32"))?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "embedding and projection dimensions fit in f32 mantissa"
    )]
    let (dim_f, rank_f) = (dim_u32 as f32, rank_u32 as f32);
    let mut norm_row = vec![0.0_f32; dim];
    let mut p_row = vec![0.0_f32; rank];

    for start in (0..vocab).step_by(VOCAB_CHUNK_ROWS) {
        let stop = (start + VOCAB_CHUNK_ROWS).min(vocab);
        for tok in start..stop {
            let slice = &embed_raw[tok * row_bytes..(tok + 1) * row_bytes];
            let mut sum_sq = 0.0_f32;
            for (col, dst) in norm_row.iter_mut().enumerate() {
                let val = match embed_dtype {
                    TensorDtype::BF16 => {
                        let bits = u16::from_le_bytes([slice[col * 2], slice[col * 2 + 1]]);
                        bf16::from_bits(bits).to_f32()
                    }
                    TensorDtype::F32 => {
                        let base = col * F32_BYTES;
                        let bytes = &slice[base..base + F32_BYTES];
                        f32::from_le_bytes(
                            bytes
                                .try_into()
                                .map_err(|_| Error::invalid("truncated F32 embedding value"))?,
                        )
                    }
                    _ => 0.0,
                };
                *dst = val;
                sum_sq = val.mul_add(val, sum_sq);
            }
            let inv_rms = 1.0 / (sum_sq / dim_f + NORM_EPS).sqrt();
            for dst in &mut norm_row {
                *dst *= inv_rms;
            }
            unary[tok] = norm_row
                .iter()
                .zip(w_vec)
                .map(|(&a, &b)| a * b)
                .sum::<f32>();
            let mut mean = 0.0_f32;
            for r in 0..rank {
                let c_row = &wv[r * dim..(r + 1) * dim];
                let u_row = &wu[r * dim..(r + 1) * dim];
                child[tok * rank + r] = norm_row
                    .iter()
                    .zip(c_row)
                    .map(|(&a, &b)| a * b)
                    .sum::<f32>();
                let pv = norm_row
                    .iter()
                    .zip(u_row)
                    .map(|(&a, &b)| a * b)
                    .sum::<f32>();
                p_row[r] = pv;
                mean += pv;
            }
            mean /= rank_f;
            let var = p_row
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                / rank_f;
            let inv_std = 1.0 / (var + NORM_EPS).sqrt();
            for r in 0..rank {
                parent[tok * rank + r] = (p_row[r] - mean) * inv_std;
            }
        }
    }
    Ok((unary, child, parent))
}

impl TreeScorerWeights {
    /// Load all 17 learned head tensors and preproject target `embed_tokens` into `unary`,
    /// `child`, and `parent` tables on `device`.
    ///
    /// # Errors
    /// Fails if the head config is absent, tensors are missing, or allocation/upload fails.
    #[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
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
        let (unary_h, child_h, parent_h) = project_vocab_tables(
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
            checked_mul_u64(unary_h.len(), size_of::<f32>())?,
        )?;
        add(
            &mut total_bytes,
            checked_mul_u64(child_h.len(), size_of::<f32>())?,
        )?;
        add(
            &mut total_bytes,
            checked_mul_u64(parent_h.len(), size_of::<f32>())?,
        )?;
        let rt = device.runtime();
        let unary = rt.upload(unary_h)?;
        let child = rt.upload(child_h)?;
        let parent = rt.upload(parent_h)?;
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
    #[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
    pub const fn bytes(&self) -> u64 {
        self.total_bytes
    }
}

/// Complete device weights for a two-pass self-draft speculative configuration.
#[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
pub struct SelfDraftWeights {
    pub adapter: AdapterOverlay,
    pub scorer: Option<TreeScorerWeights>,
    pub mask_token_id: Option<u32>,
    pub tree_budget: usize,
}

impl SelfDraftWeights {
    /// Load and upload the attached self-draft package, returning `Ok(None)` when absent.
    ///
    /// # Errors
    /// Propagates read, dtype, or CUDA allocation failures.
    #[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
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
            Ok(Self {
                adapter,
                scorer,
                mask_token_id: spec.mask_token_id,
                tree_budget,
            })
        })();
        package.solospec = Some(spec);
        result.map(Some)
    }

    /// Total static device bytes held by adapter and optional tree scorer weights.
    #[must_use]
    #[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
    pub fn bytes(&self) -> u64 {
        self.adapter
            .bytes()
            .saturating_add(self.scorer.as_ref().map_or(0, TreeScorerWeights::bytes))
    }
}

/// Checked pooled-buffer bytes for `slots` sequences, `budget` nodes, `rank` `LoRA` width, and
/// optional learned tree scorer scratch.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "wired into two-pass executor in Phase 2F")
)]
pub(super) fn pooled_quote_bytes(
    scorer: Option<LiteTreeConfig>,
    budget: usize,
    rank: usize,
    slots: usize,
) -> Result<u64> {
    let scratch = scorer.map_or(Ok(0_u64), TreeScorerScratch::scratch_bytes)?;
    let tree_meta = (slots as u64)
        .checked_mul(budget as u64)
        .and_then(|n| n.checked_mul(SLOT_TREE_META_ARRAYS as u64))
        .and_then(|n| n.checked_mul(size_of::<i32>() as u64))
        .ok_or_else(|| Error::invalid("self-draft tree metadata size overflow"))?;
    let lora_mid = (slots as u64)
        .checked_mul(budget as u64)
        .and_then(|n| n.checked_mul(rank as u64))
        .and_then(|n| n.checked_mul(size_of::<u16>() as u64))
        .ok_or_else(|| Error::invalid("self-draft adapter scratch size overflow"))?;
    scratch
        .checked_add(tree_meta)
        .and_then(|n| n.checked_add(lora_mid))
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
            self.adapter.rank,
            slots,
        )
    }
}

#[cfg(test)]
pub(super) struct QuoteOnly {
    pub cfg: Option<LiteTreeConfig>,
    pub budget: usize,
    pub rank: usize,
}

#[cfg(test)]
impl DraftQuote for QuoteOnly {
    fn fixed_bytes(&self, _states: usize) -> Result<u64> {
        Ok(0)
    }

    fn pooled_bytes(&self, slots: usize, _multiprocessors: usize) -> Result<u64> {
        pooled_quote_bytes(self.cfg, self.budget, self.rank, slots)
    }
}
