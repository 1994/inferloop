//! Resident Gemma4 / `EmbeddingGemma` 2 vision tower weights and CUDA execution.
//!
//! Encodes patchified RGB images `[ph * pw, 768]` directly on the encoder CUDA stream into
//! `[num_soft_tokens, text_hidden]` BF16 embeddings ready for in-place scatter into the
//! bidirectional text encoder's residual stream.
use crate::device::cublaslt::gemm_bf16_out;
use crate::device::{CudaDevice, device_error};
use crate::loading::floats;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    Bf16, Buffer, ENCODER_ATTN_BR, EncoderAttentionBuffers, EncoderAttentionSpec,
    EncoderQkvBuffers, EncoderQkvNormRope, Kernels,
};
use infer_cuda_kernels::runtime::{Allocation, bf16};
use infer_ir::PleVision;
use infer_models::{QuantizedPackage, TensorDtype};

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

/// Resident BF16 vision tower weights for a multimodal `PleEncoder`.
pub(super) struct EncoderVisionWeights {
    cfg: PleVision,
    text_hidden: usize,
    input_proj: Allocation<bf16>,
    pos_table: Allocation<bf16>,
    layers: Vec<VisionLayer>,
    embed_proj: Allocation<bf16>,
}

impl EncoderVisionWeights {
    /// Load resident vision weights when the checkpoint contains `vision_tower.*` tensors.
    /// Returns `Ok(None)` for text-only packages (such as text-only GGUF files).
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
        }))
    }

    /// Encode one patchified image `[ph * pw, patch_elems]` and scatter its `[num_soft, text_hidden]`
    /// BF16 embeddings directly into `dst` at `start_row`, synchronizing before temporary device
    /// buffers are released.
    ///
    /// # Errors
    /// Rejects shape mismatches, non-divisible spatial grids, or CUDA execution failures.
    #[expect(
        clippy::too_many_arguments,
        reason = "Vision encoding takes device, kernels, stream, patches, patch grid, destination buffer, and target span"
    )]
    pub(super) fn encode_image_into(
        &self,
        device: &CudaDevice,
        kernels: &Kernels,
        stream: usize,
        patches: &[f32],
        (ph, pw): (usize, usize),
        dst: Buffer<'_, Bf16>,
        (start_row, expected_count): (usize, usize),
    ) -> Result<()> {
        let cfg = &self.cfg;
        let num_patches = ph
            .checked_mul(pw)
            .ok_or_else(|| Error::invalid("vision patch grid overflow"))?;
        let patch_elems = cfg.patch_size * cfg.patch_size * RGB_CHANNELS;
        if num_patches == 0 || patches.len() != num_patches.saturating_mul(patch_elems) {
            return Err(Error::invalid("vision patch payload length mismatch"));
        }
        let k_pool = cfg.pooling_kernel_size;
        if !ph.is_multiple_of(k_pool) || !pw.is_multiple_of(k_pool) {
            return Err(Error::invalid("vision patch grid not divisible by pooling"));
        }
        let hidden = cfg.hidden_size;
        let soft_tokens = (ph / k_pool) * (pw / k_pool);
        if soft_tokens != expected_count {
            return Err(Error::invalid(
                "encoded vision token count disagrees with placeholder span",
            ));
        }
        let rt = device.runtime();
        let patches_bf16: Vec<bf16> = patches.iter().copied().map(bf16::from_f32).collect();
        let patches_dev = rt.upload(patches_bf16).map_err(device_error)?;
        let num_tiles = num_patches.div_ceil(ENCODER_ATTN_BR);
        let indices = VisionIndices::upload(device, ph, pw, num_patches, num_tiles)?;
        let scratch = VisionScratch::allocate(device, cfg, num_patches)?;
        let pooled = rt
            .zeros::<bf16>((soft_tokens * hidden).max(1))
            .map_err(device_error)?;
        let projected = rt
            .zeros::<bf16>((soft_tokens * self.text_hidden).max(1))
            .map_err(device_error)?;

        gemm_bf16_out(
            device,
            [num_patches, hidden, patch_elems],
            patches_dev.operand(),
            self.input_proj.operand(),
            scratch.h.operand(),
        )?;
        kernels.encoder.vision_add_pos(
            stream,
            scratch.h.operand(),
            self.pos_table.operand(),
            indices.pos_xy.operand(),
            (num_patches, hidden, cfg.position_embedding_size),
        )?;
        for layer in &self.layers {
            run_vision_layer(
                device,
                kernels,
                stream,
                cfg,
                layer,
                &scratch,
                &indices,
                (num_patches, num_tiles),
            )?;
        }

        #[expect(
            clippy::cast_precision_loss,
            reason = "Vision hidden_size fits exactly in f32"
        )]
        let root_hidden = (hidden as f32).sqrt();
        kernels.encoder.vision_pool_unit_norm(
            stream,
            pooled.operand(),
            scratch.h.operand(),
            (ph, pw, k_pool, hidden),
            (root_hidden, cfg.rms_norm_eps),
        )?;
        gemm_bf16_out(
            device,
            [soft_tokens, self.text_hidden, hidden],
            pooled.operand(),
            self.embed_proj.operand(),
            projected.operand(),
        )?;
        kernels.encoder.scatter_rows(
            stream,
            dst,
            projected.operand(),
            (start_row, soft_tokens, self.text_hidden),
        )?;
        // Fence before dropping temporary vision device allocations.
        rt.synchronize().map_err(device_error)?;
        Ok(())
    }
}

struct VisionIndices {
    pos_xy: Allocation<u32>,
    cu: Allocation<u32>,
    work_seq: Allocation<u32>,
    work_qtile: Allocation<u32>,
}

impl VisionIndices {
    fn upload(
        device: &CudaDevice,
        ph: usize,
        pw: usize,
        num_patches: usize,
        num_tiles: usize,
    ) -> Result<Self> {
        let rt = device.runtime();
        let mut pos_xy = Vec::with_capacity(num_patches * 2);
        for y in 0..ph {
            for x in 0..pw {
                pos_xy.push(u32::try_from(x).map_err(|_| Error::invalid("x coord overflow"))?);
                pos_xy.push(u32::try_from(y).map_err(|_| Error::invalid("y coord overflow"))?);
            }
        }
        let work_qtile: Vec<u32> = (0..num_tiles)
            .map(|t| u32::try_from(t).map_err(|_| Error::invalid("qtile overflow")))
            .collect::<Result<_>>()?;
        Ok(Self {
            pos_xy: rt.upload(pos_xy).map_err(device_error)?,
            cu: rt
                .upload(vec![
                    0u32,
                    u32::try_from(num_patches)
                        .map_err(|_| Error::invalid("patch count overflow"))?,
                ])
                .map_err(device_error)?,
            work_seq: rt.upload(vec![0u32; num_tiles]).map_err(device_error)?,
            work_qtile: rt.upload(work_qtile).map_err(device_error)?,
        })
    }
}

struct VisionScratch {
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
}

impl VisionScratch {
    fn allocate(device: &CudaDevice, cfg: &PleVision, num_patches: usize) -> Result<Self> {
        let rt = device.runtime();
        let alloc = |len: usize| rt.zeros::<bf16>(len.max(1)).map_err(device_error);
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_width = cfg.num_heads * cfg.head_dim;
        Ok(Self {
            h: alloc(num_patches * hidden)?,
            normed: alloc(num_patches * hidden)?,
            proj: alloc(num_patches * hidden)?,
            qkv: alloc(num_patches * QKV_PROJECTIONS * q_width)?,
            q: alloc(num_patches * q_width)?,
            k: alloc(num_patches * q_width)?,
            v: alloc(num_patches * q_width)?,
            attn_out: alloc(num_patches * q_width)?,
            gate_up: alloc(num_patches * 2 * inter)?,
            mlp_mid: alloc(num_patches * inter)?,
        })
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Vision layer dispatch takes device, kernels, stream, geometry, layer weights, scratch, index buffers, and extents"
)]
fn run_vision_layer(
    device: &CudaDevice,
    kernels: &Kernels,
    stream: usize,
    cfg: &PleVision,
    layer: &VisionLayer,
    scratch: &VisionScratch,
    indices: &VisionIndices,
    (num_patches, num_tiles): (usize, usize),
) -> Result<()> {
    let hidden = cfg.hidden_size;
    let q_width = cfg.num_heads * cfg.head_dim;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Vision RoPE base frequency fits comfortably in f32"
    )]
    let theta = cfg.rope_theta as f32;
    kernels.encoder.rmsnorm(
        stream,
        scratch.normed.operand(),
        scratch.h.operand(),
        layer.input_ln.operand(),
        (num_patches, hidden),
        (UNIT_PRE_SCALE, cfg.rms_norm_eps),
    )?;
    gemm_bf16_out(
        device,
        [num_patches, QKV_PROJECTIONS * q_width, hidden],
        scratch.normed.operand(),
        layer.w_qkv.operand(),
        scratch.qkv.operand(),
    )?;
    kernels.encoder.vision_qkv_rope2d(
        stream,
        EncoderQkvBuffers {
            q_out: scratch.q.operand(),
            k_out: scratch.k.operand(),
            v_out: scratch.v.operand(),
            qkv: scratch.qkv.operand(),
            q_norm: layer.q_norm.operand(),
            k_norm: layer.k_norm.operand(),
            pos_ids: indices.pos_xy.operand(),
        },
        EncoderQkvNormRope {
            rows: num_patches,
            q_heads: cfg.num_heads,
            kv_heads: cfg.num_heads,
            head_dim: cfg.head_dim,
            theta,
            eps: cfg.rms_norm_eps,
        },
    )?;
    kernels.encoder.bidirectional_attention(
        stream,
        EncoderAttentionBuffers {
            out: scratch.attn_out.operand(),
            q: scratch.q.operand(),
            k: scratch.k.operand(),
            v: scratch.v.operand(),
            cu_seqlens: indices.cu.operand(),
            work_seq: indices.work_seq.operand(),
            work_qtile: indices.work_qtile.operand(),
        },
        EncoderAttentionSpec {
            rows: num_patches,
            num_tiles,
            q_heads: cfg.num_heads,
            kv_heads: cfg.num_heads,
            head_dim: cfg.head_dim,
            window: 0,
            scale: VISION_ATTN_SCALE,
        },
    )?;
    gemm_bf16_out(
        device,
        [num_patches, hidden, q_width],
        scratch.attn_out.operand(),
        layer.w_o.operand(),
        scratch.proj.operand(),
    )?;
    run_vision_ffn(device, kernels, stream, cfg, layer, scratch, num_patches)
}

fn run_vision_ffn(
    device: &CudaDevice,
    kernels: &Kernels,
    stream: usize,
    cfg: &PleVision,
    layer: &VisionLayer,
    scratch: &VisionScratch,
    num_patches: usize,
) -> Result<()> {
    let hidden = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    kernels.encoder.post_norm_res_rmsnorm(
        stream,
        (
            scratch.h.operand(),
            scratch.normed.operand(),
            scratch.proj.operand(),
        ),
        (layer.post_attn_ln.operand(), layer.pre_ff_ln.operand()),
        None,
        (num_patches, hidden),
        cfg.rms_norm_eps,
    )?;
    gemm_bf16_out(
        device,
        [num_patches, 2 * inter, hidden],
        scratch.normed.operand(),
        layer.w_gate_up.operand(),
        scratch.gate_up.operand(),
    )?;
    kernels.encoder.gelu_tanh_mul(
        stream,
        scratch.mlp_mid.operand(),
        scratch.gate_up.operand(),
        (num_patches, inter),
    )?;
    gemm_bf16_out(
        device,
        [num_patches, hidden, inter],
        scratch.mlp_mid.operand(),
        layer.w_down.operand(),
        scratch.proj.operand(),
    )?;
    kernels.encoder.post_norm_residual(
        stream,
        (
            scratch.h.operand(),
            scratch.proj.operand(),
            layer.post_ff_ln.operand(),
        ),
        None,
        (num_patches, hidden),
        cfg.rms_norm_eps,
    )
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
