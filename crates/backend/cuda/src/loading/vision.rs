//! Graph-driven CUDA vision encoder tower executing provider-lowered dataflow graphs.
//!
//! Replaces the handwritten vision block/merger path by running patch embedding, bilinear position
//! interpolation, bidirectional attention with 2D axial `RoPE`, spatial merging, and optional
//! deepstack mergers through [`EncoderGraph`].
use super::MediaEncoding;
use crate::device::cublaslt::gemm_bf16_out;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::resident::encoder::graph::{EncoderGraph, EncoderGraphWorkspace, VisionRopeBuffers};
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{Bf16, Buffer};
use infer_ir::{MediaPixels, MediaPlan, TensorSpec};
use infer_models::{QuantizedPackage, TensorDtype};
use infer_spi::ModalityEncoder;
use infer_spi::media::vision::{
    head_dim, lower_tower, merge_unit, merged_width, position_ids, position_taps, rope_frequencies,
    validate,
};
use std::time::Instant;

/// Staging bound for one vision tensor read from the package (512 MiB).
const STAGING_BYTES: u64 = 512 * 1024 * 1024;
/// Bytes per BF16 element.
const BF16_BYTES: usize = size_of::<u16>();
/// Bytes per F32 element.
const F32_BYTES: usize = size_of::<f32>();

/// Resident BF16 vision tower weights and lowered [`EncoderGraph`] stages.
pub struct GraphVisionTower {
    encoder: ModalityEncoder,
    patch_weight: Allocation<bf16>,
    patch_bias: Allocation<bf16>,
    pos_table: Allocation<bf16>,
    pos_table_rows: usize,
    patch_width: usize,
    head_dim: usize,
    merge_unit: usize,
    merged_width: usize,
    body: EncoderGraph,
    deepstack_tensors: Vec<TensorId>,
    merger_norm: EncoderGraph,
    merger_mlp: EncoderGraph,
    deepstack_mergers: Vec<EncoderGraph>,
    resident_bytes: u64,
}

impl GraphVisionTower {
    /// Load, lower, and warm a declared vision encoder tower on `device`.
    ///
    /// # Errors
    /// Rejects invalid geometry, missing/mismatched weights, unsupported graph ops, or CUDA errors.
    pub fn load(
        device: &CudaDevice,
        package: &mut QuantizedPackage,
        encoder: ModalityEncoder,
    ) -> Result<Self> {
        validate(&encoder)?;
        let graphs = lower_tower(&encoder)?;
        let patch_width = compute_patch_width(&encoder)?;
        let head = head_dim(&encoder)?;
        let unit = merge_unit(&encoder)?;
        let merged = merged_width(&encoder)?;
        let prefix = encoder.prefix.clone();

        let mut resident_bytes = 0u64;
        let patch_weight = upload_bf16(
            device,
            package,
            &format!("{prefix}patch_embed.proj.weight"),
            encoder.hidden_size * patch_width,
            &mut resident_bytes,
        )?;
        let patch_bias = upload_bf16(
            device,
            package,
            &format!("{prefix}patch_embed.proj.bias"),
            encoder.hidden_size,
            &mut resident_bytes,
        )?;
        let pos_vals = read_f32(package, &format!("{prefix}pos_embed.weight"))?;
        if pos_vals.is_empty() || !pos_vals.len().is_multiple_of(encoder.hidden_size) {
            return Err(Error::invalid("vision pos_embed.weight shape mismatch"));
        }
        let pos_table_rows = pos_vals.len() / encoder.hidden_size;
        let pos_table = device
            .runtime()
            .upload(pos_vals.into_iter().map(bf16::from_f32).collect())
            .map_err(device_error)?;
        resident_bytes = add_bytes(resident_bytes, pos_table.len() * BF16_BYTES)?;

        let mut bind = |graph| {
            EncoderGraph::new(device, graph, |_: &TensorSpec, slot| {
                let values = read_f32(package, &format!("{prefix}{slot}"))?;
                resident_bytes = add_bytes(resident_bytes, values.len() * BF16_BYTES)?;
                Ok(values)
            })
        };
        let body = bind(&graphs.body)?;
        let merger_norm = bind(&graphs.merger_norm)?;
        let merger_mlp = bind(&graphs.merger_mlp)?;
        let mut deepstack_mergers = Vec::with_capacity(graphs.deepstack_mergers.len());
        for ds_graph in &graphs.deepstack_mergers {
            deepstack_mergers.push(bind(ds_graph)?);
        }

        let tower = Self {
            encoder,
            patch_weight,
            patch_bias,
            pos_table,
            pos_table_rows,
            patch_width,
            head_dim: head,
            merge_unit: unit,
            merged_width: merged,
            body,
            deepstack_tensors: graphs.deepstack_tensors,
            merger_norm,
            merger_mlp,
            deepstack_mergers,
            resident_bytes,
        };
        tower.warmup(device)?;
        Ok(tower)
    }

    fn warmup(&self, device: &CudaDevice) -> Result<()> {
        let started = Instant::now();
        let side = self.encoder.spatial_merge_size;
        let grid = (1, side, side);
        let patches = side * side;
        let zeros = vec![0.0_f32; patches * self.patch_width];
        let _ = self.encode_pixels(device, grid, &zeros)?;
        let warmup_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        tracing::info!(target: "infer::load", patches, warmup_ms, "warmed vision tower");
        Ok(())
    }

    /// Declared encoder geometry.
    #[must_use]
    pub const fn encoder(&self) -> &ModalityEncoder {
        &self.encoder
    }

    /// Flattened elements per input patch (`channels * temporal * patch * patch`).
    #[must_use]
    pub const fn patch_width(&self) -> usize {
        self.patch_width
    }

    /// Exact device bytes held by resident BF16 vision weights.
    #[must_use]
    pub const fn inventory_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Checked transient + retained device bytes required to encode `media`.
    ///
    /// # Errors
    /// Rejects invalid grids or arithmetic overflow.
    pub fn footprint(&self, media: &MediaPlan) -> Result<u64> {
        let levels = self
            .deepstack_mergers
            .len()
            .checked_add(1)
            .ok_or_else(|| Error::invalid("vision feature level overflow"))?;
        let mut total = 0u64;
        for item in media.items() {
            let (temporal, height, width) = item.grid;
            let patches = temporal
                .checked_mul(height)
                .and_then(|n| n.checked_mul(width))
                .ok_or_else(|| Error::invalid("vision grid overflow"))?;
            if patches == 0 || !patches.is_multiple_of(self.merge_unit) {
                return Err(Error::invalid("vision grid not divisible by merge unit"));
            }
            let merged_rows = patches / self.merge_unit;
            let patch_bytes = patches
                .checked_mul(self.patch_width)
                .and_then(|n| n.checked_mul(BF16_BYTES))
                .and_then(|n| u64::try_from(n).ok())
                .ok_or_else(|| Error::invalid("vision patch bytes overflow"))?;
            let retained = merged_rows
                .checked_mul(self.encoder.out_hidden_size)
                .and_then(|n| n.checked_mul(F32_BYTES * levels))
                .and_then(|n| u64::try_from(n).ok())
                .ok_or_else(|| Error::invalid("vision retained bytes overflow"))?;
            let preproc = match &item.pixels {
                MediaPixels::Image(_) | MediaPixels::EncodedImage(_) => patches
                    .checked_mul(self.patch_width)
                    .and_then(|n| n.checked_mul(F32_BYTES))
                    .and_then(|n| u64::try_from(n).ok())
                    .ok_or_else(|| Error::invalid("vision preprocess bytes overflow"))?,
                MediaPixels::Patches(_) | MediaPixels::Segments(_) => 0,
            };
            let mut ds_workspace = 0u64;
            for ds_merger in &self.deepstack_mergers {
                ds_workspace = ds_workspace
                    .checked_add(ds_merger.workspace_bytes(merged_rows)?)
                    .ok_or_else(|| Error::invalid("vision footprint overflow"))?;
            }
            let peak = [
                patch_bytes,
                preproc,
                self.body.workspace_bytes(patches)?,
                self.merger_norm.workspace_bytes(patches)?,
                self.merger_mlp.workspace_bytes(merged_rows)?,
                ds_workspace,
                retained,
            ]
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .ok_or_else(|| Error::invalid("vision footprint overflow"))?;
            total = total
                .checked_add(peak)
                .ok_or_else(|| Error::invalid("vision footprint overflow"))?;
        }
        Ok(total)
    }

    /// Encode host-side preprocessed patch rows `[patches, patch_width]`.
    ///
    /// # Errors
    /// Rejects mismatched shapes or CUDA failures.
    pub fn encode_pixels(
        &self,
        device: &CudaDevice,
        grid: (usize, usize, usize),
        pixels: &[f32],
    ) -> Result<MediaEncoding> {
        let patches = checked_patches(grid, self.merge_unit)?;
        let expected = patches
            .checked_mul(self.patch_width)
            .ok_or_else(|| Error::invalid("vision pixels overflow"))?;
        if pixels.len() != expected {
            return Err(Error::invalid("image pixels do not match the patch grid"));
        }
        let patches_bf16 = device
            .runtime()
            .upload(pixels.iter().copied().map(bf16::from_f32).collect())
            .map_err(device_error)?;
        self.encode_bf16_patches(device, grid, patches, &patches_bf16)
    }

    /// Encode device-resident F32 preprocessed patches directly without host round-trip.
    ///
    /// # Errors
    /// Rejects mismatched shapes or CUDA failures.
    pub fn encode_device_patches(
        &self,
        device: &CudaDevice,
        grid: (usize, usize, usize),
        patches: usize,
        input: &Allocation<f32>,
    ) -> Result<MediaEncoding> {
        if patches == 0 || !patches.is_multiple_of(self.merge_unit) {
            return Err(Error::invalid("vision patch count invalid"));
        }
        let expected = patches
            .checked_mul(self.patch_width)
            .ok_or_else(|| Error::invalid("vision patch buffer overflow"))?;
        let src = input.operand().slice(0..expected)?;
        let patches_bf16 = device
            .runtime()
            .zeros::<bf16>(expected.max(1))
            .map_err(device_error)?;
        device.kernels().encoder.f32_to_bf16(
            device.tile().stream_id(),
            patches_bf16.operand(),
            src,
            expected,
        )?;
        self.encode_bf16_patches(device, grid, patches, &patches_bf16)
    }

    fn embed_patches_into_body<'w>(
        &self,
        device: &CudaDevice,
        body_ws: &'w mut Option<EncoderGraphWorkspace>,
        grid: (usize, usize, usize),
        patches: usize,
        patches_bf16: &Allocation<bf16>,
    ) -> Result<()> {
        let hidden = self.encoder.hidden_size;
        let rt = device.runtime();
        let stream = device.tile().stream_id();
        let kernels = device.kernels();
        let taps = position_taps(grid, &self.encoder)?;
        let tap_indices: Vec<u32> = taps.indices.iter().flat_map(|row| *row).collect();
        let tap_weights: Vec<f32> = taps.weights.iter().flat_map(|row| *row).collect();
        let tap_idx_dev = rt.upload(tap_indices).map_err(device_error)?;
        let tap_w_dev = rt.upload(tap_weights).map_err(device_error)?;
        let body_in = self.body.input_rows(device, body_ws, patches)?;
        let proj_tmp = rt
            .zeros::<bf16>((patches * hidden).max(1))
            .map_err(device_error)?;
        gemm_bf16_out(
            device,
            [patches, hidden, self.patch_width],
            patches_bf16.operand(),
            self.patch_weight.operand(),
            proj_tmp.operand(),
        )?;
        kernels.encoder.bias_add(
            stream,
            (body_in, proj_tmp.operand()),
            self.patch_bias.operand(),
            (patches, hidden),
        )?;
        kernels.encoder.add_pos_taps(
            stream,
            body_in,
            self.pos_table.operand(),
            tap_idx_dev.operand(),
            tap_w_dev.operand(),
            (patches, hidden, self.pos_table_rows),
        )
    }

    fn encode_bf16_patches(
        &self,
        device: &CudaDevice,
        grid: (usize, usize, usize),
        patches: usize,
        patches_bf16: &Allocation<bf16>,
    ) -> Result<MediaEncoding> {
        let (temporal, height, width) = grid;
        let frame_tokens = height
            .checked_mul(width)
            .ok_or_else(|| Error::invalid("vision frame token overflow"))?;
        let merged_rows = patches / self.merge_unit;
        let rt = device.runtime();

        let (cos_vals, sin_vals) = axial_rope_tables(&self.encoder, grid, patches, self.head_dim)?;
        let cos_dev = rt.upload(cos_vals).map_err(device_error)?;
        let sin_dev = rt.upload(sin_vals).map_err(device_error)?;

        // 1. Patch projection + bias + 4-tap learned position addition directly into body input.
        let mut body_ws: Option<EncoderGraphWorkspace> = EncoderGraph::workspace();
        self.embed_patches_into_body(device, &mut body_ws, grid, patches, patches_bf16)?;

        // 2. Transformer body with 2D axial RoPE and deepstack tap capture.
        let sequences = vec![frame_tokens; temporal];
        let rope = VisionRopeBuffers {
            cos: cos_dev.operand(),
            sin: sin_dev.operand(),
            heads: self.encoder.heads,
            head_dim: self.head_dim,
        };
        let (body_out, ds_taps) = self.body.run_with_taps(
            device,
            &mut body_ws,
            &sequences,
            Some(rope),
            &self.deepstack_tensors,
        )?;

        // 3. Main merger norm ([patches, hidden]) -> zero-copy grouped view -> merger MLP.
        let mut norm_ws: Option<EncoderGraphWorkspace> = EncoderGraph::workspace();
        let norm_in = self.merger_norm.input_rows(device, &mut norm_ws, patches)?;
        rt.enqueue(|t| t.copy(norm_in, body_out))
            .map_err(device_error)?;
        let normed_rows = self.merger_norm.run(device, &mut norm_ws, &[patches])?;

        let mut mlp_ws: Option<EncoderGraphWorkspace> = EncoderGraph::workspace();
        let mlp_in = self
            .merger_mlp
            .input_rows(device, &mut mlp_ws, merged_rows)?;
        debug_assert_eq!(
            patches * self.encoder.hidden_size,
            merged_rows * self.merged_width
        );
        rt.enqueue(|t| t.copy(mlp_in, normed_rows))
            .map_err(device_error)?;
        let emb_out = self.merger_mlp.run(device, &mut mlp_ws, &[merged_rows])?;

        // 4. Optional deepstack mergers (each run once into its own workspace).
        let mut ds_ws_list: Vec<Option<EncoderGraphWorkspace>> = (0..self.deepstack_mergers.len())
            .map(|_| EncoderGraph::workspace())
            .collect();
        let mut ds_outs = Vec::with_capacity(self.deepstack_mergers.len());
        for ((ds_ws, tap_buf), ds_merger) in ds_ws_list
            .iter_mut()
            .zip(&ds_taps)
            .zip(&self.deepstack_mergers)
        {
            let ds_in = ds_merger.input_rows(device, ds_ws, merged_rows)?;
            rt.enqueue(|t| t.copy(ds_in, tap_buf.operand()))
                .map_err(device_error)?;
            ds_outs.push(ds_merger.run(device, ds_ws, &[merged_rows])?);
        }

        // Single sync + BF16->F32 readback for embeddings and all deepstack features.
        rt.synchronize().map_err(device_error)?;
        let embeddings = read_bf16_as_f32(device, emb_out)?;
        let mut features = Vec::with_capacity(ds_outs.len());
        for out in ds_outs {
            features.push(read_bf16_as_f32(device, out)?);
        }
        Ok(MediaEncoding {
            embeddings,
            features,
        })
    }
}

fn read_bf16_as_f32(device: &CudaDevice, buf: Buffer<'_, Bf16>) -> Result<Vec<f32>> {
    Ok(device
        .runtime()
        .read_buffer(buf)
        .map_err(device_error)?
        .iter()
        .map(|v: &bf16| v.to_f32())
        .collect())
}

fn checked_patches(grid: (usize, usize, usize), unit: usize) -> Result<usize> {
    let patches = grid
        .0
        .checked_mul(grid.1)
        .and_then(|n| n.checked_mul(grid.2))
        .ok_or_else(|| Error::invalid("image patch grid overflow"))?;
    if patches == 0 || !patches.is_multiple_of(unit) {
        return Err(Error::invalid("image patch grid incompatible with merge"));
    }
    Ok(patches)
}

fn compute_patch_width(encoder: &ModalityEncoder) -> Result<usize> {
    encoder
        .in_channels
        .checked_mul(encoder.temporal_patch_size)
        .and_then(|n| n.checked_mul(encoder.patch_size))
        .and_then(|n| n.checked_mul(encoder.patch_size))
        .ok_or_else(|| Error::invalid("patch width overflow"))
}

fn add_bytes(total: u64, bytes: usize) -> Result<u64> {
    let add = u64::try_from(bytes).map_err(|_| Error::invalid("vision byte count overflow"))?;
    total
        .checked_add(add)
        .ok_or_else(|| Error::invalid("vision byte count overflow"))
}

fn upload_bf16(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    name: &str,
    expected: usize,
    resident_bytes: &mut u64,
) -> Result<Allocation<bf16>> {
    let values = read_f32(package, name)?;
    if values.len() != expected {
        return Err(Error::invalid(format!(
            "vision weight {name} shape mismatch: got {}, expected {expected}",
            values.len()
        )));
    }
    *resident_bytes = add_bytes(*resident_bytes, expected * BF16_BYTES)?;
    device
        .runtime()
        .upload(values.into_iter().map(bf16::from_f32).collect())
        .map_err(device_error)
}

fn read_f32(package: &mut QuantizedPackage, name: &str) -> Result<Vec<f32>> {
    let source = package.source(name)?;
    let bytes = package.read(&source, STAGING_BYTES)?;
    match source.dtype {
        TensorDtype::BF16 => Ok(bytes
            .as_chunks::<{ size_of::<u16>() }>()
            .0
            .iter()
            .map(|pair| bf16::from_bits(u16::from_le_bytes(*pair)).to_f32())
            .collect()),
        TensorDtype::F32 => Ok(bytes
            .as_chunks::<{ size_of::<f32>() }>()
            .0
            .iter()
            .map(|quad| f32::from_le_bytes(*quad))
            .collect()),
        other => Err(Error::unsupported(format!(
            "vision tensor {name} is {other:?}; BF16 or F32 expected"
        ))),
    }
}

fn axial_rope_tables(
    encoder: &ModalityEncoder,
    grid: (usize, usize, usize),
    tokens: usize,
    head: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let half = head / 2;
    let quarter = half / 2;
    let ids = position_ids(grid, encoder)?;
    let freqs = rope_frequencies(encoder)?;
    if ids.len() != tokens || freqs.len() < quarter {
        return Err(Error::invalid("vision RoPE table geometry mismatch"));
    }
    let mut cos_vals = vec![0.0_f32; tokens * half];
    let mut sin_vals = vec![0.0_f32; tokens * half];
    for (token, id) in ids.iter().enumerate() {
        let base = token * half;
        for lane in 0..half {
            let (axis, freq_idx) = if lane < quarter {
                (id[0], lane)
            } else {
                (id[1], lane - quarter)
            };
            let angle = f64::from(axis) * f64::from(freqs[freq_idx]);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "vision RoPE trig tables are uploaded as F32"
            )]
            {
                cos_vals[base + lane] = angle.cos() as f32;
                sin_vals[base + lane] = angle.sin() as f32;
            }
        }
    }
    Ok((cos_vals, sin_vals))
}
