//! Resident Gemma4 / `EmbeddingGemma` 2 vision tower weights and batched CUDA execution.
//!
//! Encodes all patchified RGB images across an encoder batch in a single varlen `ViT` pass into a
//! reusable [`VisionWorkspace`], then scatters each image's `[num_soft_tokens, text_hidden]` BF16
//! embeddings directly into the bidirectional text encoder's residual stream without per-image
//! allocations or mid-step host synchronization.
use crate::device::cublaslt::gemm_bf16_out;
use crate::device::{CudaDevice, PinnedUpload, device_error};
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::loading::floats;
use crate::tuning::encoder::{EncoderKernelPlan, Shape};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    Bf16, Buffer, ENCODER_ATTN_BR, EncoderAttentionBuffers, EncoderAttentionSpec,
    EncoderAttentionTile, EncoderBlockThreads, EncoderNormVariant, EncoderQkvBuffers,
    EncoderQkvNormRope, EncoderQkvVariant, EncoderVisionRopeWarps, Kernels,
};
use infer_ir::PleVision;
use infer_models::{QuantizedPackage, TensorDtype};
use std::collections::BTreeSet;

/// Bytes per BF16 element.
const BF16_BYTES: usize = size_of::<u16>();
/// Staging budget for reading a single dense vision weight tensor (512 MiB).
const MAX_VISION_WEIGHT_BYTES: u64 = 512 * 1024 * 1024;
/// Unit attention score scale matching `Gemma4VisionAttention.scaling = 1.0`.
const VISION_ATTN_SCALE: f32 = 1.0;
/// Unit pre-scale for standard `RMSNorm`.
const UNIT_PRE_SCALE: f32 = 1.0;
/// RGB channels per image pixel.
const RGB_CHANNELS: usize = 3;
/// Packed Q, K, and V projection count per vision attention layer.
const QKV_PROJECTIONS: usize = 3;
/// Coordinates stored per patch (`x`, `y`).
const COORDS_PER_PATCH: usize = 2;
/// Minimum patch capacity when first allocating a resident [`VisionWorkspace`].
const MIN_VISION_PATCHES: usize = 2560;
/// Minimum soft-token capacity when first allocating a resident [`VisionWorkspace`].
const MIN_VISION_SOFT_TOKENS: usize = 512;
/// Minimum image count capacity when first allocating a resident [`VisionWorkspace`].
const MIN_VISION_IMAGES: usize = 8;

/// One preprocessed image scheduled inside an encoder batch.
pub(super) struct VisionImage<'a> {
    pub(super) patches: &'a [f32],
    pub(super) ph: usize,
    pub(super) pw: usize,
    pub(super) dst_row: usize,
    pub(super) expected_soft: usize,
}

struct ImageLayout {
    patch_offset: usize,
    soft_offset: usize,
    ph: usize,
    pw: usize,
    soft_tokens: usize,
    dst_row: usize,
}

struct VisionLayer {
    input_ln: Allocation<bf16>,
    w_qkv: Allocation<bf16>,
    q_norm: Allocation<bf16>,
    k_norm: Allocation<bf16>,
    w_o: Allocation<bf16>,
    post_attn_ln: Allocation<bf16>,
    pre_ff_ln: Allocation<bf16>,
    w_gate_up: Allocation<bf16>,
    w_down: Allocation<bf16>,
    post_ff_ln: Allocation<bf16>,
}

/// Reusable pinned-staging and device scratch workspace for batched vision encoding.
pub(super) struct VisionWorkspace {
    patch_cap: usize,
    soft_cap: usize,
    image_cap: usize,
    tile_cap: usize,
    patches_host: Vec<bf16>,
    pos_xy_host: Vec<u32>,
    cu_host: Vec<u32>,
    work_seq_host: Vec<u32>,
    work_qtile_host: Vec<u32>,
    patches_up: PinnedUpload<bf16>,
    pos_xy_up: PinnedUpload<u32>,
    cu_up: PinnedUpload<u32>,
    work_seq_up: PinnedUpload<u32>,
    work_qtile_up: PinnedUpload<u32>,
    patches_dev: Allocation<bf16>,
    pos_xy_dev: Allocation<u32>,
    cu_dev: Allocation<u32>,
    work_seq_dev: Allocation<u32>,
    work_qtile_dev: Allocation<u32>,
    h: Allocation<bf16>,
    normed: Allocation<bf16>,
    proj: Allocation<bf16>,
    qkv: Allocation<bf16>,
    q: Allocation<bf16>,
    k: Allocation<bf16>,
    v: Allocation<bf16>,
    attn_out: Allocation<bf16>,
    gate_up: Allocation<bf16>,
    mlp_mid: Allocation<bf16>,
    pooled: Allocation<bf16>,
    projected: Allocation<bf16>,
}

impl VisionWorkspace {
    fn allocate(
        device: &CudaDevice,
        cfg: &PleVision,
        text_hidden: usize,
        patches: usize,
        soft: usize,
        images: usize,
        tiles: usize,
    ) -> Result<Self> {
        let rt = device.runtime();
        let alloc_bf16 = |len: usize| rt.zeros::<bf16>(len.max(1)).map_err(device_error);
        let alloc_u32 = |len: usize| rt.zeros::<u32>(len.max(1)).map_err(device_error);
        let patch_elems = cfg.patch_size * cfg.patch_size * RGB_CHANNELS;
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_width = cfg.num_heads * cfg.head_dim;
        Ok(Self {
            patch_cap: patches,
            soft_cap: soft,
            image_cap: images,
            tile_cap: tiles,
            patches_host: Vec::with_capacity(patches * patch_elems),
            pos_xy_host: Vec::with_capacity(patches * COORDS_PER_PATCH),
            cu_host: Vec::with_capacity(images + 1),
            work_seq_host: Vec::with_capacity(tiles),
            work_qtile_host: Vec::with_capacity(tiles),
            patches_up: PinnedUpload::single(device, patches * patch_elems)?,
            pos_xy_up: PinnedUpload::single(device, patches * COORDS_PER_PATCH)?,
            cu_up: PinnedUpload::single(device, images + 1)?,
            work_seq_up: PinnedUpload::single(device, tiles)?,
            work_qtile_up: PinnedUpload::single(device, tiles)?,
            patches_dev: alloc_bf16(patches * patch_elems)?,
            pos_xy_dev: alloc_u32(patches * COORDS_PER_PATCH)?,
            cu_dev: alloc_u32(images + 1)?,
            work_seq_dev: alloc_u32(tiles)?,
            work_qtile_dev: alloc_u32(tiles)?,
            h: alloc_bf16(patches * hidden)?,
            normed: alloc_bf16(patches * hidden)?,
            proj: alloc_bf16(patches * hidden)?,
            qkv: alloc_bf16(patches * QKV_PROJECTIONS * q_width)?,
            q: alloc_bf16(patches * q_width)?,
            k: alloc_bf16(patches * q_width)?,
            v: alloc_bf16(patches * q_width)?,
            attn_out: alloc_bf16(patches * q_width)?,
            gate_up: alloc_bf16(patches * 2 * inter)?,
            mlp_mid: alloc_bf16(patches * inter)?,
            pooled: alloc_bf16(soft * hidden)?,
            projected: alloc_bf16(soft * text_hidden)?,
        })
    }

    fn ensure<'a>(
        slot: &'a mut Option<Self>,
        device: &CudaDevice,
        cfg: &PleVision,
        text_hidden: usize,
        (patches, soft, images, tiles): (usize, usize, usize, usize),
    ) -> Result<&'a mut Self> {
        let fits = slot.as_ref().is_some_and(|ws| {
            ws.patch_cap >= patches
                && ws.soft_cap >= soft
                && ws.image_cap >= images
                && ws.tile_cap >= tiles
        });
        if !fits {
            let target_patches = patches.next_power_of_two().max(MIN_VISION_PATCHES);
            let target_soft = soft.next_power_of_two().max(MIN_VISION_SOFT_TOKENS);
            let target_images = images.next_power_of_two().max(MIN_VISION_IMAGES);
            let target_tiles = tiles
                .next_power_of_two()
                .max(target_patches.div_ceil(ENCODER_ATTN_BR) + target_images);
            *slot = Some(Self::allocate(
                device,
                cfg,
                text_hidden,
                target_patches,
                target_soft,
                target_images,
                target_tiles,
            )?);
        }
        slot.as_mut()
            .ok_or_else(|| Error::invariant("vision workspace missing after allocation"))
    }
}

/// Pre-resolved hardware-optimal kernel choices for the vision tower (zero runtime lookup).
#[derive(Clone, Copy, Default)]
struct VisionKernelChoices {
    attn_tile: EncoderAttentionTile,
    qkv_warps: EncoderVisionRopeWarps,
    rmsnorm: EncoderNormVariant,
    post_norm_residual: EncoderNormVariant,
    post_norm_res_rmsnorm: EncoderNormVariant,
    gelu_threads: EncoderBlockThreads,
    add_pos_threads: EncoderBlockThreads,
    scatter_threads: EncoderBlockThreads,
}

/// Resident BF16 vision tower weights for a multimodal encoder.
pub(super) struct EncoderVisionWeights {
    cfg: PleVision,
    text_hidden: usize,
    input_proj: Allocation<bf16>,
    pos_table: Allocation<bf16>,
    layers: Vec<VisionLayer>,
    embed_proj: Allocation<bf16>,
    tuning: VisionKernelChoices,
}

impl EncoderVisionWeights {
    /// Load resident vision weights when the checkpoint contains `vision_tower.*` tensors
    /// (from either HF safetensors or an attached GGUF `mmproj`). Returns `Ok(None)` for
    /// text-only packages.
    ///
    /// # Errors
    /// Rejects malformed or incomplete vision checkpoints and CUDA upload failures.
    pub(super) fn try_load(
        device: &CudaDevice,
        package: &mut QuantizedPackage,
        cfg: &PleVision,
        text_hidden: usize,
    ) -> Result<Option<Self>> {
        if package
            .source("vision_tower.patch_embedder.input_proj.weight")
            .is_err()
        {
            return Ok(None);
        }
        let input_proj = upload_tensor(
            device,
            package,
            "vision_tower.patch_embedder.input_proj.weight",
        )?;
        let pos_table = upload_tensor(
            device,
            package,
            "vision_tower.patch_embedder.position_embedding_table",
        )?;
        let embed_proj =
            upload_tensor(device, package, "embed_vision.embedding_projection.weight")?;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for idx in 0..cfg.num_layers {
            layers.push(load_vision_layer(device, package, idx)?);
        }
        Ok(Some(Self {
            cfg: cfg.clone(),
            text_hidden,
            input_proj,
            pos_table,
            layers,
            embed_proj,
            tuning: VisionKernelChoices::default(),
        }))
    }

    /// Collect all distinct vision kernel shapes required by this vision tower for load-time tuning.
    pub(super) fn collect_tuning_shapes(&self, shapes: &mut BTreeSet<Shape>) {
        let cfg = &self.cfg;
        shapes.insert(Shape::Attention {
            q_heads: cfg.num_heads,
            kv_heads: cfg.num_heads,
            head_dim: cfg.head_dim,
            window: 0,
        });
        shapes.insert(Shape::VisionQkvRope2d {
            heads: cfg.num_heads,
            head_dim: cfg.head_dim,
        });
        shapes.insert(Shape::RmsNorm {
            dim: cfg.hidden_size,
        });
        shapes.insert(Shape::PostNormResidual {
            dim: cfg.hidden_size,
        });
        shapes.insert(Shape::PostNormResRmsNorm {
            dim: cfg.hidden_size,
        });
        shapes.insert(Shape::GeluTanhMul {
            inter: cfg.intermediate_size,
        });
        shapes.insert(Shape::VisionAddPos {
            hidden: cfg.hidden_size,
        });
        shapes.insert(Shape::ScatterRows {
            hidden: self.text_hidden,
        });
    }

    /// Apply hardware-resolved kernel choices from `plan` onto this vision tower.
    pub(super) fn apply_kernel_plan(&mut self, plan: &EncoderKernelPlan) {
        let cfg = &self.cfg;
        self.tuning.attn_tile = plan
            .attention
            .get(&(cfg.num_heads, cfg.num_heads, cfg.head_dim, 0))
            .copied()
            .unwrap_or_default();
        self.tuning.qkv_warps = plan.vision_qkv_warps;
        self.tuning.rmsnorm = plan
            .rmsnorm
            .get(&cfg.hidden_size)
            .copied()
            .unwrap_or_default();
        self.tuning.post_norm_residual = plan
            .post_norm_residual
            .get(&cfg.hidden_size)
            .copied()
            .unwrap_or_default();
        self.tuning.post_norm_res_rmsnorm = plan
            .post_norm_res_rmsnorm
            .get(&cfg.hidden_size)
            .copied()
            .unwrap_or_default();
        self.tuning.gelu_threads = plan
            .gelu_tanh_mul
            .get(&cfg.intermediate_size)
            .copied()
            .unwrap_or_default();
        self.tuning.add_pos_threads = plan.vision_add_pos;
        self.tuning.scatter_threads = plan.scatter_rows;
    }

    /// Encode all images in a step as one varlen `ViT` batch and scatter their BF16 embeddings
    /// directly into `dst` without intermediate allocations or mid-step synchronization.
    ///
    /// # Errors
    /// Rejects shape mismatches, non-divisible spatial grids, or CUDA execution failures.
    pub(super) fn encode_images_batch(
        &self,
        device: &CudaDevice,
        kernels: &Kernels,
        stream: usize,
        workspace: &mut Option<VisionWorkspace>,
        images: &[VisionImage<'_>],
        dst: Buffer<'_, Bf16>,
    ) -> Result<()> {
        if images.is_empty() {
            return Ok(());
        }
        let cfg = &self.cfg;
        let (layouts, total_patches, total_soft, total_tiles) = plan_images(cfg, images)?;
        let ws = VisionWorkspace::ensure(
            workspace,
            device,
            cfg,
            self.text_hidden,
            (total_patches, total_soft, images.len(), total_tiles),
        )?;
        pack_and_upload(device, cfg, images, &layouts, ws)?;

        let hidden = cfg.hidden_size;
        let patch_elems = cfg.patch_size * cfg.patch_size * RGB_CHANNELS;
        gemm_bf16_out(
            device,
            [total_patches, hidden, patch_elems],
            ws.patches_dev
                .operand()
                .slice(0..total_patches * patch_elems)?,
            self.input_proj.operand(),
            ws.h.operand().slice(0..total_patches * hidden)?,
        )?;
        kernels.encoder.vision_add_pos(
            stream,
            ws.h.operand().slice(0..total_patches * hidden)?,
            self.pos_table.operand(),
            ws.pos_xy_dev
                .operand()
                .slice(0..total_patches * COORDS_PER_PATCH)?,
            (total_patches, hidden, cfg.position_embedding_size),
            self.tuning.add_pos_threads,
        )?;
        if let Some(first) = self.layers.first() {
            kernels.encoder.rmsnorm(
                stream,
                ws.normed.operand().slice(0..total_patches * hidden)?,
                ws.h.operand().slice(0..total_patches * hidden)?,
                first.input_ln.operand(),
                (total_patches, hidden),
                (UNIT_PRE_SCALE, cfg.rms_norm_eps, self.tuning.rmsnorm),
            )?;
        }
        for (idx, layer) in self.layers.iter().enumerate() {
            let next_ln = self.layers.get(idx + 1).map(|next| &next.input_ln);
            run_vision_layer(
                device,
                kernels,
                stream,
                cfg,
                layer,
                next_ln,
                self.tuning,
                ws,
                (total_patches, total_tiles, images.len()),
            )?;
        }
        self.pool_project_and_scatter(device, kernels, stream, ws, &layouts, total_soft, dst)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Vision tail pools each image, projects all soft tokens together, and scatters into the text residual stream"
    )]
    fn pool_project_and_scatter(
        &self,
        device: &CudaDevice,
        kernels: &Kernels,
        stream: usize,
        ws: &VisionWorkspace,
        layouts: &[ImageLayout],
        total_soft: usize,
        dst: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        let k_pool = cfg.pooling_kernel_size;
        #[expect(
            clippy::cast_precision_loss,
            reason = "Vision hidden_size fits exactly in f32"
        )]
        let root_hidden = (hidden as f32).sqrt();
        for layout in layouts {
            let patch_count = layout.ph * layout.pw;
            let p_start = layout.patch_offset * hidden;
            let s_start = layout.soft_offset * hidden;
            kernels.encoder.vision_pool_unit_norm(
                stream,
                ws.pooled
                    .operand()
                    .slice(s_start..s_start + layout.soft_tokens * hidden)?,
                ws.h.operand()
                    .slice(p_start..p_start + patch_count * hidden)?,
                (layout.ph, layout.pw, k_pool, hidden),
                (root_hidden, cfg.rms_norm_eps),
            )?;
        }
        gemm_bf16_out(
            device,
            [total_soft, self.text_hidden, hidden],
            ws.pooled.operand().slice(0..total_soft * hidden)?,
            self.embed_proj.operand(),
            ws.projected
                .operand()
                .slice(0..total_soft * self.text_hidden)?,
        )?;
        for layout in layouts {
            let off = layout.soft_offset * self.text_hidden;
            kernels.encoder.scatter_rows(
                stream,
                dst,
                ws.projected
                    .operand()
                    .slice(off..off + layout.soft_tokens * self.text_hidden)?,
                (layout.dst_row, layout.soft_tokens, self.text_hidden),
                self.tuning.scatter_threads,
            )?;
        }
        Ok(())
    }
}

fn plan_images(
    cfg: &PleVision,
    images: &[VisionImage<'_>],
) -> Result<(Vec<ImageLayout>, usize, usize, usize)> {
    let patch_elems = cfg.patch_size * cfg.patch_size * RGB_CHANNELS;
    let k_pool = cfg.pooling_kernel_size;
    let mut layouts = Vec::with_capacity(images.len());
    let mut total_patches = 0usize;
    let mut total_soft = 0usize;
    let mut total_tiles = 0usize;
    for image in images {
        let num_patches = image
            .ph
            .checked_mul(image.pw)
            .ok_or_else(|| Error::invalid("vision patch grid overflow"))?;
        if num_patches == 0 || image.patches.len() != num_patches.saturating_mul(patch_elems) {
            return Err(Error::invalid("vision patch payload length mismatch"));
        }
        if !image.ph.is_multiple_of(k_pool) || !image.pw.is_multiple_of(k_pool) {
            return Err(Error::invalid("vision patch grid not divisible by pooling"));
        }
        let soft_tokens = (image.ph / k_pool) * (image.pw / k_pool);
        if soft_tokens != image.expected_soft {
            return Err(Error::invalid(
                "encoded vision token count disagrees with placeholder span",
            ));
        }
        layouts.push(ImageLayout {
            patch_offset: total_patches,
            soft_offset: total_soft,
            ph: image.ph,
            pw: image.pw,
            soft_tokens,
            dst_row: image.dst_row,
        });
        total_patches = total_patches
            .checked_add(num_patches)
            .ok_or_else(|| Error::invalid("batched vision patch count overflow"))?;
        total_soft = total_soft
            .checked_add(soft_tokens)
            .ok_or_else(|| Error::invalid("batched vision soft token count overflow"))?;
        total_tiles = total_tiles
            .checked_add(num_patches.div_ceil(ENCODER_ATTN_BR))
            .ok_or_else(|| Error::invalid("batched vision tile count overflow"))?;
    }
    Ok((layouts, total_patches, total_soft, total_tiles))
}

fn pack_and_upload(
    device: &CudaDevice,
    cfg: &PleVision,
    images: &[VisionImage<'_>],
    layouts: &[ImageLayout],
    ws: &mut VisionWorkspace,
) -> Result<()> {
    let _ = cfg;
    ws.patches_host.clear();
    ws.pos_xy_host.clear();
    ws.cu_host.clear();
    ws.work_seq_host.clear();
    ws.work_qtile_host.clear();
    ws.cu_host.push(0);
    for (img_idx, (image, layout)) in images.iter().zip(layouts).enumerate() {
        let seq_u32 = u32::try_from(img_idx).map_err(|_| Error::invalid("image index overflow"))?;
        ws.patches_host
            .extend(image.patches.iter().copied().map(bf16::from_f32));
        for y in 0..layout.ph {
            let y_u32 = u32::try_from(y).map_err(|_| Error::invalid("y coord overflow"))?;
            for x in 0..layout.pw {
                ws.pos_xy_host
                    .push(u32::try_from(x).map_err(|_| Error::invalid("x coord overflow"))?);
                ws.pos_xy_host.push(y_u32);
            }
        }
        let num_patches = layout.ph * layout.pw;
        let end = layout.patch_offset + num_patches;
        ws.cu_host
            .push(u32::try_from(end).map_err(|_| Error::invalid("patch offset overflow"))?);
        let tiles = num_patches.div_ceil(ENCODER_ATTN_BR);
        for tile in 0..tiles {
            ws.work_seq_host.push(seq_u32);
            ws.work_qtile_host
                .push(u32::try_from(tile).map_err(|_| Error::invalid("qtile overflow"))?);
        }
    }
    ws.patches_up
        .copy(device, &ws.patches_dev, &ws.patches_host)?;
    ws.pos_xy_up.copy(device, &ws.pos_xy_dev, &ws.pos_xy_host)?;
    ws.cu_up.copy(device, &ws.cu_dev, &ws.cu_host)?;
    ws.work_seq_up
        .copy(device, &ws.work_seq_dev, &ws.work_seq_host)?;
    ws.work_qtile_up
        .copy(device, &ws.work_qtile_dev, &ws.work_qtile_host)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Batched vision layer dispatch takes device, kernels, stream, geometry, layer weights, next layer norm, tuned choices, workspace, and batch extents"
)]
fn run_vision_layer(
    device: &CudaDevice,
    kernels: &Kernels,
    stream: usize,
    cfg: &PleVision,
    layer: &VisionLayer,
    next_ln: Option<&Allocation<bf16>>,
    tuning: VisionKernelChoices,
    ws: &VisionWorkspace,
    (total_patches, total_tiles, num_images): (usize, usize, usize),
) -> Result<()> {
    let hidden = cfg.hidden_size;
    let q_width = cfg.num_heads * cfg.head_dim;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Vision RoPE base frequency fits comfortably in f32"
    )]
    let theta = cfg.rope_theta as f32;
    gemm_bf16_out(
        device,
        [total_patches, QKV_PROJECTIONS * q_width, hidden],
        ws.normed.operand().slice(0..total_patches * hidden)?,
        layer.w_qkv.operand(),
        ws.qkv
            .operand()
            .slice(0..total_patches * QKV_PROJECTIONS * q_width)?,
    )?;
    kernels.encoder.vision_qkv_rope2d(
        stream,
        EncoderQkvBuffers {
            q_out: ws.q.operand().slice(0..total_patches * q_width)?,
            k_out: ws.k.operand().slice(0..total_patches * q_width)?,
            v_out: ws.v.operand().slice(0..total_patches * q_width)?,
            qkv: ws
                .qkv
                .operand()
                .slice(0..total_patches * QKV_PROJECTIONS * q_width)?,
            q_norm: layer.q_norm.operand(),
            k_norm: layer.k_norm.operand(),
            pos_ids: ws
                .pos_xy_dev
                .operand()
                .slice(0..total_patches * COORDS_PER_PATCH)?,
        },
        EncoderQkvNormRope {
            rows: total_patches,
            q_heads: cfg.num_heads,
            kv_heads: cfg.num_heads,
            head_dim: cfg.head_dim,
            theta,
            eps: cfg.rms_norm_eps,
            variant: EncoderQkvVariant::default(),
            vision_warps: tuning.qkv_warps,
        },
    )?;
    kernels.encoder.bidirectional_attention(
        stream,
        EncoderAttentionBuffers {
            out: ws.attn_out.operand().slice(0..total_patches * q_width)?,
            q: ws.q.operand().slice(0..total_patches * q_width)?,
            k: ws.k.operand().slice(0..total_patches * q_width)?,
            v: ws.v.operand().slice(0..total_patches * q_width)?,
            cu_seqlens: ws.cu_dev.operand().slice(0..num_images + 1)?,
            work_seq: ws.work_seq_dev.operand().slice(0..total_tiles)?,
            work_qtile: ws.work_qtile_dev.operand().slice(0..total_tiles)?,
        },
        EncoderAttentionSpec {
            rows: total_patches,
            num_tiles: total_tiles,
            q_heads: cfg.num_heads,
            kv_heads: cfg.num_heads,
            head_dim: cfg.head_dim,
            window: 0,
            scale: VISION_ATTN_SCALE,
            tile: tuning.attn_tile,
        },
    )?;
    gemm_bf16_out(
        device,
        [total_patches, hidden, q_width],
        ws.attn_out.operand().slice(0..total_patches * q_width)?,
        layer.w_o.operand(),
        ws.proj.operand().slice(0..total_patches * hidden)?,
    )?;
    run_vision_ffn(
        device,
        kernels,
        stream,
        cfg,
        layer,
        next_ln,
        tuning,
        ws,
        total_patches,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Vision FFN dispatch takes device, kernels, stream, geometry, layer weights, optional next input norm, tuned choices, workspace, and patch count"
)]
fn run_vision_ffn(
    device: &CudaDevice,
    kernels: &Kernels,
    stream: usize,
    cfg: &PleVision,
    layer: &VisionLayer,
    next_ln: Option<&Allocation<bf16>>,
    tuning: VisionKernelChoices,
    ws: &VisionWorkspace,
    total_patches: usize,
) -> Result<()> {
    let hidden = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    kernels.encoder.post_norm_res_rmsnorm(
        stream,
        (
            ws.h.operand().slice(0..total_patches * hidden)?,
            ws.normed.operand().slice(0..total_patches * hidden)?,
            ws.proj.operand().slice(0..total_patches * hidden)?,
        ),
        (layer.post_attn_ln.operand(), layer.pre_ff_ln.operand()),
        None,
        (total_patches, hidden),
        (cfg.rms_norm_eps, tuning.post_norm_res_rmsnorm),
    )?;
    gemm_bf16_out(
        device,
        [total_patches, 2 * inter, hidden],
        ws.normed.operand().slice(0..total_patches * hidden)?,
        layer.w_gate_up.operand(),
        ws.gate_up.operand().slice(0..total_patches * 2 * inter)?,
    )?;
    kernels.encoder.gelu_tanh_mul(
        stream,
        ws.mlp_mid.operand().slice(0..total_patches * inter)?,
        ws.gate_up.operand().slice(0..total_patches * 2 * inter)?,
        (total_patches, inter),
        tuning.gelu_threads,
    )?;
    gemm_bf16_out(
        device,
        [total_patches, hidden, inter],
        ws.mlp_mid.operand().slice(0..total_patches * inter)?,
        layer.w_down.operand(),
        ws.proj.operand().slice(0..total_patches * hidden)?,
    )?;
    if let Some(next_input_ln) = next_ln {
        kernels.encoder.post_norm_res_rmsnorm(
            stream,
            (
                ws.h.operand().slice(0..total_patches * hidden)?,
                ws.normed.operand().slice(0..total_patches * hidden)?,
                ws.proj.operand().slice(0..total_patches * hidden)?,
            ),
            (layer.post_ff_ln.operand(), next_input_ln.operand()),
            None,
            (total_patches, hidden),
            (cfg.rms_norm_eps, tuning.post_norm_res_rmsnorm),
        )
    } else {
        kernels.encoder.post_norm_residual(
            stream,
            (
                ws.h.operand().slice(0..total_patches * hidden)?,
                ws.proj.operand().slice(0..total_patches * hidden)?,
                layer.post_ff_ln.operand(),
            ),
            None,
            (total_patches, hidden),
            (cfg.rms_norm_eps, tuning.post_norm_residual),
        )
    }
}

fn load_vision_layer(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    idx: usize,
) -> Result<VisionLayer> {
    let p = format!("vision_tower.encoder.layers.{idx}");
    let w_qkv = upload_concat(
        device,
        package,
        &[
            &format!("{p}.self_attn.q_proj.linear.weight"),
            &format!("{p}.self_attn.k_proj.linear.weight"),
            &format!("{p}.self_attn.v_proj.linear.weight"),
        ],
    )?;
    let w_gate_up = upload_concat(
        device,
        package,
        &[
            &format!("{p}.mlp.gate_proj.linear.weight"),
            &format!("{p}.mlp.up_proj.linear.weight"),
        ],
    )?;
    Ok(VisionLayer {
        input_ln: upload_tensor(device, package, &format!("{p}.input_layernorm.weight"))?,
        w_qkv,
        q_norm: upload_tensor(device, package, &format!("{p}.self_attn.q_norm.weight"))?,
        k_norm: upload_tensor(device, package, &format!("{p}.self_attn.k_norm.weight"))?,
        w_o: upload_tensor(
            device,
            package,
            &format!("{p}.self_attn.o_proj.linear.weight"),
        )?,
        post_attn_ln: upload_tensor(
            device,
            package,
            &format!("{p}.post_attention_layernorm.weight"),
        )?,
        pre_ff_ln: upload_tensor(
            device,
            package,
            &format!("{p}.pre_feedforward_layernorm.weight"),
        )?,
        w_gate_up,
        w_down: upload_tensor(device, package, &format!("{p}.mlp.down_proj.linear.weight"))?,
        post_ff_ln: upload_tensor(
            device,
            package,
            &format!("{p}.post_feedforward_layernorm.weight"),
        )?,
    })
}

fn read_tensor_bf16(package: &mut QuantizedPackage, name: &str) -> Result<Vec<bf16>> {
    let source = package.source(name)?;
    if source.dtype == TensorDtype::BF16 {
        let bytes = package.read(&source, MAX_VISION_WEIGHT_BYTES)?;
        Ok(bytes
            .as_chunks::<BF16_BYTES>()
            .0
            .iter()
            .map(|pair| bf16::from_bits(u16::from_le_bytes(*pair)))
            .collect())
    } else {
        let values = floats(package, &source)?;
        Ok(values.into_iter().map(bf16::from_f32).collect())
    }
}

fn upload_tensor(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    name: &str,
) -> Result<Allocation<bf16>> {
    let values = read_tensor_bf16(package, name)?;
    device.runtime().upload(values).map_err(device_error)
}

fn upload_concat(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    names: &[&str],
) -> Result<Allocation<bf16>> {
    let mut combined = Vec::new();
    for name in names {
        combined.extend(read_tensor_bf16(package, name)?);
    }
    device.runtime().upload(combined).map_err(device_error)
}
