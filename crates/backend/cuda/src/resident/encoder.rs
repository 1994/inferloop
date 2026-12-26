//! Packed bidirectional PLE encoder weights and execution on CUDA.
//!
//! All 24 layers run in BF16 storage with F32 accumulation: fused QKV and Gate+Up projections go
//! through cuBLAS Tensor Core GEMMs, fused norms/RoPE/activations/pooling and Tensor-Core
//! bidirectional `FlashAttention` run through `kernels/encoder-ops`, and pooling precedes the final
//! linear embedding projection whenever the batch requests pooled embeddings.
pub mod graph;
pub mod stem;
mod vision;

use crate::device::cublaslt::{gemm_bf16, gemm_bf16_out};
use crate::device::{CudaDevice, PinnedUpload, Readbacks, device_error};
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::stored_weights::floats;
use crate::tuning::encoder::{EncoderKernelPlan, Shape};
use infer_core::{Error, Result, StateId};
use infer_cuda_kernels::contract::{
    ENCODER_ATTN_BR, EncoderAttentionBuffers, EncoderAttentionChoice, EncoderAttentionSpec,
    EncoderBlockThreads, EncoderNormVariant, EncoderPoolMode, EncoderQkvBuffers,
    EncoderQkvNormRope, EncoderQkvVariant, EncoderVisionRopeWarps, Kernels,
};
use infer_ir::{
    BackboneKind, ExecutionTask, FeedForward, MediaPixels, Mixer, Modality, ModelIr, ModelOutput,
    OutputReadout, PleEncoder, Pooling, TaskOutput, Topology,
};
use infer_models::{DeviceWeight, QuantizedPackage, TensorDtype};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use vision::{EncoderVisionWeights, VisionImage, VisionWorkspace};

/// Bytes per BF16 element.
const BF16_BYTES: usize = size_of::<u16>();
/// Minimum workspace token allocation capacity when first grown.
const MIN_WORKSPACE_TOKENS: usize = 2048;
/// Minimum workspace batch allocation capacity when first grown.
const MIN_WORKSPACE_BATCH: usize = 64;
/// Staging budget for reading a single dense BF16 weight tensor (2 GiB).
const MAX_WEIGHT_READ_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Scaling factor for norms without a pre-scale multiplier.
const UNIT_PRE_SCALE: f32 = 1.0;
/// Hidden-width BF16 activation buffers allocated per token (`h`, `normed`, `proj`).
const HIDDEN_ACTIVATION_BUFFERS: usize = 3;
/// Intermediate-width BF16 activation buffers per token (`gate_up` 2x + `mlp_mid` 1x).
const MLP_ACTIVATION_BUFFERS: usize = 3;

/// Optional per-layer embedding (PLE) sub-block weights for one encoder layer.
struct LayerPle {
    w_ple_gate: Allocation<bf16>,
    w_ple_proj: Allocation<bf16>,
    post_ple_ln: Allocation<bf16>,
}

/// Optional shared per-layer embedding (PLE) projection weights.
struct PleProjection {
    model_proj: Allocation<bf16>,
    proj_norm: Allocation<bf16>,
}

/// Pre-resolved hardware-optimal text kernel choices stored directly on [`EncoderWeights`].
#[derive(Clone, Copy, Default)]
struct EncoderTextTuning {
    rmsnorm_hidden: EncoderNormVariant,
    rmsnorm_ple: EncoderNormVariant,
    post_norm_residual: EncoderNormVariant,
    post_norm_res_rmsnorm: EncoderNormVariant,
    gelu_threads: EncoderBlockThreads,
    ple_mul_threads: EncoderBlockThreads,
    embed_threads: EncoderBlockThreads,
    pool_threads: EncoderBlockThreads,
}

/// One encoder layer's resident BF16 weights and geometry.
struct EncoderLayer {
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: usize,
    theta: f32,
    scale: f32,
    attn_choice: EncoderAttentionChoice,
    qkv_variant: EncoderQkvVariant,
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
    ple: Option<LayerPle>,
    layer_scalar: Option<Allocation<bf16>>,
}

/// Immutable resident weights for a bidirectional encoder model.
pub struct EncoderWeights {
    hidden_size: usize,
    ple_dim: usize,
    embedding_dim: usize,
    intermediate_size: usize,
    vocab_size: usize,
    max_qkv_width: usize,
    max_q_width: usize,
    max_kv_width: usize,
    embed_scale: f32,
    ple_scale: f32,
    rms_eps: f32,
    embed_tokens: Allocation<bf16>,
    ple: Option<PleProjection>,
    layers: Vec<EncoderLayer>,
    final_norm: Allocation<bf16>,
    embedding_proj: Allocation<bf16>,
    vision: Option<EncoderVisionWeights>,
    tuning: EncoderTextTuning,
}

/// Lightweight host-side state for one encoder request slot.
pub struct EncoderState {
    pub capacity: usize,
    pub readout: OutputReadout,
    pub history: Vec<u32>,
}

impl EncoderWeights {
    /// Whether this encoder loaded resident multimodal vision tower weights.
    #[must_use]
    pub const fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Peak BF16 + index activation workspace bytes required per packed token across all encoder
    /// scratch buffers, used to derive hardware concurrency limits from device memory budgets.
    #[must_use]
    pub const fn activation_bytes_per_token(&self) -> usize {
        let bf16_elems = self.hidden_size.saturating_mul(HIDDEN_ACTIVATION_BUFFERS)
            + self.layers.len().saturating_mul(self.ple_dim)
            + self.max_qkv_width
            + self.max_q_width.saturating_mul(2)
            + self.max_kv_width.saturating_mul(2)
            + self
                .intermediate_size
                .saturating_mul(MLP_ACTIVATION_BUFFERS)
            + self.ple_dim;
        bf16_elems
            .saturating_mul(BF16_BYTES)
            .saturating_add(2 * size_of::<u32>())
    }

    /// Collect all distinct operator shapes executed by this encoder (and optional vision tower)
    /// for load-time hardware autotuning.
    pub(crate) fn tuning_shapes(&self) -> BTreeSet<Shape> {
        let mut shapes = BTreeSet::new();
        shapes.insert(Shape::EmbedScale {
            hidden: self.hidden_size,
        });
        shapes.insert(Shape::RmsNorm {
            dim: self.hidden_size,
        });
        shapes.insert(Shape::PostNormResidual {
            dim: self.hidden_size,
        });
        shapes.insert(Shape::PostNormResRmsNorm {
            dim: self.hidden_size,
        });
        shapes.insert(Shape::GeluTanhMul {
            inter: self.intermediate_size,
        });
        shapes.insert(Shape::Pool {
            hidden: self.hidden_size,
        });
        if self.ple.is_some() && self.ple_dim > 0 {
            shapes.insert(Shape::RmsNorm { dim: self.ple_dim });
            shapes.insert(Shape::PleGateMul {
                num_layers: self.layers.len(),
                hidden: self.ple_dim,
            });
        }
        for layer in &self.layers {
            shapes.insert(Shape::attention(
                layer.q_heads,
                layer.kv_heads,
                layer.head_dim,
                layer.window,
            ));
            shapes.insert(Shape::QkvNormRope {
                q_heads: layer.q_heads,
                kv_heads: layer.kv_heads,
                head_dim: layer.head_dim,
            });
        }
        if let Some(vision) = &self.vision {
            vision.collect_tuning_shapes(&mut shapes);
        }
        shapes
    }

    /// Apply hardware-resolved kernel choices from `plan` onto every text and vision operator.
    pub(crate) fn apply_kernel_plan(&mut self, plan: &EncoderKernelPlan) {
        self.tuning.rmsnorm_hidden = plan
            .rmsnorm
            .get(&self.hidden_size)
            .copied()
            .unwrap_or_default();
        self.tuning.rmsnorm_ple = plan
            .rmsnorm
            .get(&self.ple_dim)
            .copied()
            .unwrap_or(self.tuning.rmsnorm_hidden);
        self.tuning.post_norm_residual = plan
            .post_norm_residual
            .get(&self.hidden_size)
            .copied()
            .unwrap_or_default();
        self.tuning.post_norm_res_rmsnorm = plan
            .post_norm_res_rmsnorm
            .get(&self.hidden_size)
            .copied()
            .unwrap_or_default();
        self.tuning.gelu_threads = plan
            .gelu_tanh_mul
            .get(&self.intermediate_size)
            .copied()
            .unwrap_or_default();
        self.tuning.ple_mul_threads = plan
            .ple_gate_mul
            .get(&(self.layers.len(), self.ple_dim))
            .copied()
            .unwrap_or_default();
        self.tuning.embed_threads = plan.embed_scale;
        self.tuning.pool_threads = plan.pool;
        for layer in &mut self.layers {
            layer.attn_choice = plan
                .attention
                .get(&(layer.q_heads, layer.kv_heads, layer.head_dim, layer.window))
                .copied()
                .unwrap_or_default();
            layer.qkv_variant = plan
                .qkv_norm_rope
                .get(&(layer.q_heads, layer.kv_heads, layer.head_dim))
                .copied()
                .unwrap_or_default();
        }
        if let Some(vision) = &mut self.vision {
            vision.apply_kernel_plan(plan);
        }
    }

    /// Load and fuse a `Topology::PleEncoder` checkpoint into resident BF16 device tensors.
    ///
    /// # Errors
    /// Rejects non-PLE-encoder models, missing or malformed weights, and CUDA upload failures.
    pub fn load(
        device: &CudaDevice,
        package: &mut QuantizedPackage,
        load_vision: bool,
    ) -> Result<Self> {
        let model = package.imported.model.clone();
        let topology = require_ple_encoder(&model)?;
        let FeedForward::Dense { intermediate } = model.feed_forward else {
            return Err(Error::unsupported(
                "CUDA encoder requires dense feed-forward layers",
            ));
        };
        let hidden = model.hidden_size;
        let embed_tokens = upload_bf16(device, package, "embed_tokens.weight")?;
        let ple = if topology.ple_dim > 0 {
            Some(PleProjection {
                model_proj: upload_bf16(device, package, "ple.per_layer_model_projection.weight")?,
                proj_norm: upload_bf16(device, package, "ple.per_layer_projection_norm.weight")?,
            })
        } else {
            None
        };
        let final_norm = upload_bf16(device, package, "norm.weight")?;
        let embedding_proj = upload_bf16(device, package, "embedding_projection.weight")?;

        let mut layers = Vec::with_capacity(model.mixers.len());
        let mut max_qkv_width = 0usize;
        let mut max_q_width = 0usize;
        let mut peak_kv_width = 0usize;
        for (idx, mixer) in model.mixers.iter().enumerate() {
            let layer = load_layer(device, package, idx, mixer, topology)?;
            let q_w = layer.q_heads * layer.head_dim;
            let kv_w = layer.kv_heads * layer.head_dim;
            max_q_width = max_q_width.max(q_w);
            peak_kv_width = peak_kv_width.max(kv_w);
            max_qkv_width = max_qkv_width.max(q_w + 2 * kv_w);
            layers.push(layer);
        }
        let vision = match (&topology.vision, load_vision) {
            (Some(vision_cfg), true) => {
                EncoderVisionWeights::try_load(device, package, vision_cfg, hidden)?
            }
            _ => None,
        };
        Ok(Self {
            hidden_size: hidden,
            ple_dim: topology.ple_dim,
            embedding_dim: topology.embedding_dim,
            intermediate_size: intermediate,
            vocab_size: model.vocab_size,
            max_qkv_width,
            max_q_width,
            max_kv_width: peak_kv_width,
            embed_scale: topology.embed_scale,
            ple_scale: topology.ple_scale,
            rms_eps: model.norm_epsilon,
            embed_tokens,
            ple,
            layers,
            final_norm,
            embedding_proj,
            vision,
            tuning: EncoderTextTuning::default(),
        })
    }
}

fn require_ple_encoder(model: &ModelIr) -> Result<&PleEncoder> {
    if model.backbone != BackboneKind::Encoder {
        return Err(Error::unsupported(
            "CUDA encoder requires BackboneKind::Encoder",
        ));
    }
    let Some(Topology::PleEncoder(topology)) = &model.topology else {
        return Err(Error::unsupported(
            "CUDA encoder requires Topology::PleEncoder",
        ));
    };
    if topology.ple_dim != 0 && topology.ple_dim != model.hidden_size {
        return Err(Error::unsupported(
            "CUDA encoder requires ple_dim == 0 or ple_dim == hidden_size",
        ));
    }
    Ok(topology)
}

fn load_layer(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    idx: usize,
    mixer: &Mixer,
    topology: &PleEncoder,
) -> Result<EncoderLayer> {
    let Mixer::Attention {
        query_heads,
        kv_heads,
        head_dim,
        sliding_window,
        ..
    } = *mixer
    else {
        return Err(Error::unsupported(
            "CUDA encoder requires attention mixers on every layer",
        ));
    };
    let prefix = format!("layers.{idx}");
    let w_qkv = upload_concat_bf16(
        device,
        package,
        &[
            &format!("{prefix}.self_attn.q_proj.weight"),
            &format!("{prefix}.self_attn.k_proj.weight"),
            &format!("{prefix}.self_attn.v_proj.weight"),
        ],
    )?;
    let w_gate_up = upload_concat_bf16(
        device,
        package,
        &[
            &format!("{prefix}.mlp.gate_proj.weight"),
            &format!("{prefix}.mlp.up_proj.weight"),
        ],
    )?;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "RoPE base frequency fits comfortably in f32"
    )]
    let theta = topology.layer_rope_thetas[idx] as f32;
    Ok(EncoderLayer {
        q_heads: query_heads,
        kv_heads,
        head_dim,
        window: sliding_window.unwrap_or(0),
        theta,
        scale: topology.attention_scale,
        attn_choice: EncoderAttentionChoice::default(),
        qkv_variant: EncoderQkvVariant::default(),
        input_ln: upload_bf16(device, package, &format!("{prefix}.input_layernorm.weight"))?,
        w_qkv,
        q_norm: upload_bf16(
            device,
            package,
            &format!("{prefix}.self_attn.q_norm.weight"),
        )?,
        k_norm: upload_bf16(
            device,
            package,
            &format!("{prefix}.self_attn.k_norm.weight"),
        )?,
        w_o: upload_bf16(
            device,
            package,
            &format!("{prefix}.self_attn.o_proj.weight"),
        )?,
        post_attn_ln: upload_bf16(
            device,
            package,
            &format!("{prefix}.post_attention_layernorm.weight"),
        )?,
        pre_ff_ln: upload_bf16(
            device,
            package,
            &format!("{prefix}.pre_feedforward_layernorm.weight"),
        )?,
        w_gate_up,
        w_down: upload_bf16(device, package, &format!("{prefix}.mlp.down_proj.weight"))?,
        post_ff_ln: upload_bf16(
            device,
            package,
            &format!("{prefix}.post_feedforward_layernorm.weight"),
        )?,
        ple: load_layer_ple(device, package, &prefix, topology.ple_dim)?,
        layer_scalar: upload_optional_bf16(device, package, &format!("{prefix}.layer_scalar"))?,
    })
}

fn load_layer_ple(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    prefix: &str,
    ple_dim: usize,
) -> Result<Option<LayerPle>> {
    if ple_dim == 0 {
        return Ok(None);
    }
    Ok(Some(LayerPle {
        w_ple_gate: upload_bf16(
            device,
            package,
            &format!("{prefix}.ple_block.per_layer_input_gate.weight"),
        )?,
        w_ple_proj: upload_bf16(
            device,
            package,
            &format!("{prefix}.ple_block.per_layer_projection.weight"),
        )?,
        post_ple_ln: upload_bf16(
            device,
            package,
            &format!("{prefix}.ple_block.post_per_layer_input_norm.weight"),
        )?,
    }))
}

fn upload_optional_bf16(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    slot: &str,
) -> Result<Option<Allocation<bf16>>> {
    if package.weights.contains_key(slot) {
        Ok(Some(upload_bf16(device, package, slot)?))
    } else {
        Ok(None)
    }
}

fn read_weight_bf16(package: &mut QuantizedPackage, slot: &str) -> Result<Vec<bf16>> {
    let weight = package
        .weights
        .get(slot)
        .cloned()
        .ok_or_else(|| Error::invalid(format!("missing CUDA encoder weight {slot}")))?;
    match weight {
        DeviceWeight::Float { data } if data.dtype == TensorDtype::BF16 => {
            let bytes = package.read(&data, MAX_WEIGHT_READ_BYTES)?;
            Ok(bytes
                .as_chunks::<BF16_BYTES>()
                .0
                .iter()
                .map(|pair| bf16::from_bits(u16::from_le_bytes(*pair)))
                .collect())
        }
        DeviceWeight::Float { data } => {
            let values = floats(package, &data)?;
            Ok(values.into_iter().map(bf16::from_f32).collect())
        }
        DeviceWeight::GroupedInt { data, .. } => {
            let values = package
                .decoded(&data.name)?
                .ok_or_else(|| Error::invalid(format!("failed to decode GGUF slot {slot}")))?;
            Ok(values.into_iter().map(bf16::from_f32).collect())
        }
        other => Err(Error::unsupported(format!(
            "CUDA encoder does not support {:?} weight encoding ({slot})",
            other.encoding()
        ))),
    }
}

fn upload_bf16(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    slot: &str,
) -> Result<Allocation<bf16>> {
    let values = read_weight_bf16(package, slot)?;
    device.runtime().upload(values).map_err(device_error)
}

fn upload_concat_bf16(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    slots: &[&str],
) -> Result<Allocation<bf16>> {
    let mut combined = Vec::new();
    for slot in slots {
        combined.extend(read_weight_bf16(package, slot)?);
    }
    device.runtime().upload(combined).map_err(device_error)
}

/// Reusable activation buffers sized to the largest batch seen so far.
struct EncoderWorkspace {
    token_capacity: usize,
    batch_capacity: usize,
    tile_capacity: usize,
    out_row_capacity: usize,
    h: Allocation<bf16>,
    normed: Allocation<bf16>,
    proj: Allocation<bf16>,
    ple_all: Allocation<bf16>,
    qkv: Allocation<bf16>,
    q: Allocation<bf16>,
    k: Allocation<bf16>,
    v: Allocation<bf16>,
    attn_out: Allocation<bf16>,
    gate_up: Allocation<bf16>,
    mlp_mid: Allocation<bf16>,
    ple_mid: Allocation<bf16>,
    pooled: Allocation<bf16>,
    out_f32: Allocation<f32>,
    tokens_dev: Allocation<u32>,
    pos_ids_dev: Allocation<u32>,
    cu_seqlens_dev: Allocation<u32>,
    work_seq_dev: Allocation<u32>,
    work_qtile_dev: Allocation<u32>,
    tokens_up: PinnedUpload<u32>,
    pos_up: PinnedUpload<u32>,
    cu_up: PinnedUpload<u32>,
    work_seq_up: PinnedUpload<u32>,
    work_qtile_up: PinnedUpload<u32>,
    readbacks: Readbacks<f32>,
}

impl EncoderWorkspace {
    fn allocate(
        device: &CudaDevice,
        weights: &EncoderWeights,
        tokens: usize,
        batch: usize,
        tiles: usize,
        out_rows: usize,
    ) -> Result<Self> {
        let rt = device.runtime();
        let alloc_bf16 = |len: usize| rt.zeros::<bf16>(len.max(1)).map_err(device_error);
        let alloc_u32 = |len: usize| rt.zeros::<u32>(len.max(1)).map_err(device_error);
        let hidden = weights.hidden_size;
        let ple_total = weights.layers.len() * weights.ple_dim;
        let out_elements = (out_rows * weights.embedding_dim).max(1);
        Ok(Self {
            token_capacity: tokens,
            batch_capacity: batch,
            tile_capacity: tiles,
            out_row_capacity: out_rows,
            h: alloc_bf16(tokens * hidden)?,
            normed: alloc_bf16(tokens * hidden)?,
            proj: alloc_bf16(tokens * hidden)?,
            ple_all: alloc_bf16(tokens * ple_total)?,
            qkv: alloc_bf16(tokens * weights.max_qkv_width)?,
            q: alloc_bf16(tokens * weights.max_q_width)?,
            k: alloc_bf16(tokens * weights.max_kv_width)?,
            v: alloc_bf16(tokens * weights.max_kv_width)?,
            attn_out: alloc_bf16(tokens * weights.max_q_width)?,
            gate_up: alloc_bf16(tokens * 2 * weights.intermediate_size)?,
            mlp_mid: alloc_bf16(tokens * weights.intermediate_size)?,
            ple_mid: alloc_bf16(tokens * weights.ple_dim)?,
            pooled: alloc_bf16(batch * hidden)?,
            out_f32: rt.zeros::<f32>(out_elements).map_err(device_error)?,
            tokens_dev: alloc_u32(tokens)?,
            pos_ids_dev: alloc_u32(tokens)?,
            cu_seqlens_dev: alloc_u32(batch + 1)?,
            work_seq_dev: alloc_u32(tiles)?,
            work_qtile_dev: alloc_u32(tiles)?,
            tokens_up: PinnedUpload::single(device, tokens)?,
            pos_up: PinnedUpload::single(device, tokens)?,
            cu_up: PinnedUpload::single(device, batch + 1)?,
            work_seq_up: PinnedUpload::single(device, tiles)?,
            work_qtile_up: PinnedUpload::single(device, tiles)?,
            readbacks: Readbacks::allocated(device, out_elements)?,
        })
    }
}

/// Packed batch input metadata assembled on host before H2D upload.
struct PackedBatch {
    tokens: Vec<u32>,
    pos_ids: Vec<u32>,
    cu_seqlens: Vec<u32>,
    work_seq: Vec<u32>,
    work_qtile: Vec<u32>,
    uniform_pooling: Option<EncoderPoolMode>,
}

/// Reusable CUDA executor for packed bidirectional encoder batches.
pub struct EncoderRunner {
    device: CudaDevice,
    kernels: Arc<Kernels>,
    weights: Arc<EncoderWeights>,
    workspace: Option<EncoderWorkspace>,
    vision_workspace: Option<VisionWorkspace>,
}

impl EncoderRunner {
    /// Construct a runner bound to `device` and `weights`.
    #[must_use]
    pub fn new(device: CudaDevice, weights: Arc<EncoderWeights>) -> Self {
        let kernels = device.kernels();
        Self {
            device,
            kernels,
            weights,
            workspace: None,
            vision_workspace: None,
        }
    }

    /// Pre-allocate initial workspace and warm up CUDA kernels and cuBLASLt handles once at load.
    ///
    /// # Errors
    /// Returns a CUDA error if workspace allocation, kernel launch, or stream sync fails.
    pub fn warmup(&mut self) -> Result<()> {
        let packed = PackedBatch {
            tokens: vec![0],
            pos_ids: vec![0],
            cu_seqlens: vec![0, 1],
            work_seq: vec![0],
            work_qtile: vec![0],
            uniform_pooling: Some(EncoderPoolMode::Mean),
        };
        self.ensure_workspace(1, 1, 1, 1)?;
        self.enqueue_forward(&[], &packed, 1, 1, 1)?;
        self.device.runtime().synchronize().map_err(device_error)?;
        Ok(())
    }

    /// Execute one packed batch of encoder tasks and return each task's embedding output.
    ///
    /// # Errors
    /// Rejects empty or malformed token inputs, unknown state ids, or CUDA launch/readback errors.
    pub async fn run_batch(
        &mut self,
        tasks: &[ExecutionTask],
        states: &mut BTreeMap<StateId, EncoderState>,
    ) -> Result<Vec<TaskOutput>> {
        let packed = pack_tasks(tasks, states)?;
        let total_tokens = packed.tokens.len();
        let batch_size = tasks.len();
        let num_tiles = packed.work_seq.len();
        let out_rows = if packed.uniform_pooling.is_some() {
            batch_size
        } else {
            total_tokens
        };
        self.ensure_workspace(total_tokens, batch_size, num_tiles, out_rows)?;
        self.enqueue_forward(tasks, &packed, total_tokens, batch_size, num_tiles)?;
        let out_elements = out_rows * self.weights.embedding_dim;
        let ws = self
            .workspace
            .as_mut()
            .ok_or_else(|| Error::invariant("encoder workspace missing"))?;
        let out_alloc = ws.out_f32.clone();
        let all_values = self
            .device
            .read_allocation(&out_alloc, &mut ws.readbacks)
            .await?;
        let values = all_values
            .get(..out_elements)
            .ok_or_else(|| Error::invariant("encoder readback truncated"))?;
        unpack_outputs(tasks, &packed, values, self.weights.embedding_dim)
    }

    fn ensure_workspace(
        &mut self,
        tokens: usize,
        batch: usize,
        tiles: usize,
        out_rows: usize,
    ) -> Result<()> {
        let fits = self.workspace.as_ref().is_some_and(|ws| {
            ws.token_capacity >= tokens
                && ws.batch_capacity >= batch
                && ws.tile_capacity >= tiles
                && ws.out_row_capacity >= out_rows
        });
        if fits {
            return Ok(());
        }
        let target_tokens = tokens.next_power_of_two().max(MIN_WORKSPACE_TOKENS);
        let target_batch = batch.next_power_of_two().max(MIN_WORKSPACE_BATCH);
        let target_tiles = tiles
            .next_power_of_two()
            .max(target_tokens.div_ceil(ENCODER_ATTN_BR) + target_batch);
        let target_out = out_rows.next_power_of_two().max(target_batch);
        self.workspace = Some(EncoderWorkspace::allocate(
            &self.device,
            &self.weights,
            target_tokens,
            target_batch,
            target_tiles,
            target_out,
        )?);
        Ok(())
    }

    fn enqueue_forward(
        &mut self,
        tasks: &[ExecutionTask],
        packed: &PackedBatch,
        total_tokens: usize,
        batch_size: usize,
        num_tiles: usize,
    ) -> Result<()> {
        let ws = self
            .workspace
            .as_mut()
            .ok_or_else(|| Error::invariant("encoder workspace missing"))?;
        ws.tokens_up
            .copy(&self.device, &ws.tokens_dev, &packed.tokens)?;
        ws.pos_up
            .copy(&self.device, &ws.pos_ids_dev, &packed.pos_ids)?;
        ws.cu_up
            .copy(&self.device, &ws.cu_seqlens_dev, &packed.cu_seqlens)?;
        ws.work_seq_up
            .copy(&self.device, &ws.work_seq_dev, &packed.work_seq)?;
        ws.work_qtile_up
            .copy(&self.device, &ws.work_qtile_dev, &packed.work_qtile)?;

        let stream = self.device.tile().stream_id();
        let w = &self.weights;
        let hidden = w.hidden_size;
        let num_layers = w.layers.len();

        // 1. Token embeddings * embed_scale -> h[T, hidden], then scatter any multimodal image
        //    embeddings into their placeholder spans before the PLE projection.
        self.kernels.encoder.embed_scale(
            stream,
            ws.h.operand().slice(0..total_tokens * hidden)?,
            w.embed_tokens.operand(),
            ws.tokens_dev.operand().slice(0..total_tokens)?,
            (total_tokens, hidden, w.vocab_size),
            (w.embed_scale, w.tuning.embed_threads),
        )?;
        scatter_task_media(
            &self.device,
            &self.kernels,
            stream,
            w,
            ws,
            &mut self.vision_workspace,
            tasks,
            &packed.cu_seqlens,
            total_tokens,
        )?;
        // 2. Optional projection-only PLE: h @ ple_model_proj^T -> ple_all[T, L * ple_dim], scale + norm.
        if let Some(ple) = &w.ple {
            let ple_total = num_layers * w.ple_dim;
            gemm_bf16_out(
                &self.device,
                [total_tokens, ple_total, hidden],
                ws.h.operand().slice(0..total_tokens * hidden)?,
                ple.model_proj.operand(),
                ws.ple_all.operand().slice(0..total_tokens * ple_total)?,
            )?;
            self.kernels.encoder.rmsnorm(
                stream,
                ws.ple_all.operand().slice(0..total_tokens * ple_total)?,
                ws.ple_all.operand().slice(0..total_tokens * ple_total)?,
                ple.proj_norm.operand(),
                (total_tokens * num_layers, w.ple_dim),
                (w.ple_scale, w.rms_eps, w.tuning.rmsnorm_ple),
            )?;
        }
        // 3. Initial input RMSNorm for layer 0 (or final norm when 0 layers), then 24 layers
        //    with fused post-norm-residual + next-subblock RMSNorm.
        let first_norm = w
            .layers
            .first()
            .map_or(&w.final_norm, |layer| &layer.input_ln);
        self.kernels.encoder.rmsnorm(
            stream,
            ws.normed.operand().slice(0..total_tokens * hidden)?,
            ws.h.operand().slice(0..total_tokens * hidden)?,
            first_norm.operand(),
            (total_tokens, hidden),
            (UNIT_PRE_SCALE, w.rms_eps, w.tuning.rmsnorm_hidden),
        )?;
        for (layer_idx, layer) in w.layers.iter().enumerate() {
            let next_norm = w
                .layers
                .get(layer_idx + 1)
                .map_or(&w.final_norm, |next| &next.input_ln);
            run_layer(
                &self.device,
                &self.kernels,
                stream,
                w,
                layer,
                next_norm,
                layer_idx,
                ws,
                total_tokens,
                batch_size,
                num_tiles,
            )?;
        }
        // 4. Pool before embedding_projection when uniform pooling, else project all tokens.
        //    `ws.normed` already holds the final RMSNorm output fused into the last layer's PLE.
        enqueue_pool_and_project(
            &self.device,
            &self.kernels,
            stream,
            w,
            ws,
            packed.uniform_pooling,
            total_tokens,
            batch_size,
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Pooling and projection dispatch takes device, kernels, stream, weights, workspace, pooling mode, and batch extents"
)]
fn enqueue_pool_and_project(
    device: &CudaDevice,
    kernels: &Kernels,
    stream: usize,
    w: &EncoderWeights,
    ws: &EncoderWorkspace,
    uniform_pooling: Option<EncoderPoolMode>,
    total_tokens: usize,
    batch_size: usize,
) -> Result<()> {
    let hidden = w.hidden_size;
    if let Some(mode) = uniform_pooling {
        kernels.encoder.pool(
            stream,
            ws.pooled.operand().slice(0..batch_size * hidden)?,
            ws.normed.operand().slice(0..total_tokens * hidden)?,
            ws.cu_seqlens_dev.operand().slice(0..batch_size + 1)?,
            (total_tokens, batch_size, hidden),
            (mode, w.tuning.pool_threads),
        )?;
        gemm_bf16(
            device,
            [batch_size, w.embedding_dim, hidden],
            ws.pooled.operand().slice(0..batch_size * hidden)?,
            w.embedding_proj.operand(),
            ws.out_f32
                .operand()
                .slice(0..batch_size * w.embedding_dim)?,
        )?;
    } else {
        gemm_bf16(
            device,
            [total_tokens, w.embedding_dim, hidden],
            ws.normed.operand().slice(0..total_tokens * hidden)?,
            w.embedding_proj.operand(),
            ws.out_f32
                .operand()
                .slice(0..total_tokens * w.embedding_dim)?,
        )?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Media scatter takes device, kernels, stream, encoder weights, text and vision workspaces, tasks, sequence offsets, and total token count"
)]
fn scatter_task_media(
    device: &CudaDevice,
    kernels: &Kernels,
    stream: usize,
    w: &EncoderWeights,
    ws: &EncoderWorkspace,
    vision_ws: &mut Option<VisionWorkspace>,
    tasks: &[ExecutionTask],
    cu_seqlens: &[u32],
    total_tokens: usize,
) -> Result<()> {
    let mut images = Vec::new();
    for (seq_idx, task) in tasks.iter().enumerate() {
        let Some(plan) = task.media.as_ref() else {
            continue;
        };
        let seq_start = cu_seqlens[seq_idx] as usize;
        for item in plan.items() {
            if item.modality != Modality::Image {
                return Err(Error::unsupported(format!(
                    "encoder modality {:?} is not supported",
                    item.modality
                )));
            }
            let MediaPixels::Patches(patches) = &item.pixels else {
                return Err(Error::invalid(
                    "encoder vision expects preprocessed image patches",
                ));
            };
            let (_, ph, pw) = item.grid;
            images.push(VisionImage {
                patches,
                ph,
                pw,
                dst_row: seq_start + item.span.start,
                expected_soft: item.span.len(),
            });
        }
    }
    if images.is_empty() {
        return Ok(());
    }
    let vision = w.vision.as_ref().ok_or_else(|| {
        Error::unsupported("loaded encoder checkpoint has no vision tower weights")
    })?;
    vision.encode_images_batch(
        device,
        kernels,
        stream,
        vision_ws,
        &images,
        ws.h.operand().slice(0..total_tokens * w.hidden_size)?,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Layer dispatch takes device, kernels, stream, shared weights, layer weights, next norm, index, workspace, and packed batch extents"
)]
fn run_layer(
    device: &CudaDevice,
    kernels: &Kernels,
    stream: usize,
    w: &EncoderWeights,
    layer: &EncoderLayer,
    next_norm: &Allocation<bf16>,
    layer_idx: usize,
    ws: &EncoderWorkspace,
    rows: usize,
    batch_size: usize,
    num_tiles: usize,
) -> Result<()> {
    run_attention_subblock(
        device, kernels, stream, w, layer, ws, rows, batch_size, num_tiles,
    )?;
    if let Some(ple) = &layer.ple {
        run_ffn_subblock(device, kernels, stream, w, layer, None, ws, rows)?;
        run_ple_subblock(
            device, kernels, stream, w, layer, ple, next_norm, layer_idx, ws, rows,
        )
    } else {
        run_ffn_subblock(device, kernels, stream, w, layer, Some(next_norm), ws, rows)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Attention sub-block takes device, kernels, stream, weights, layer, workspace, and packed batch extents"
)]
fn run_attention_subblock(
    device: &CudaDevice,
    kernels: &Kernels,
    stream: usize,
    w: &EncoderWeights,
    layer: &EncoderLayer,
    ws: &EncoderWorkspace,
    rows: usize,
    batch_size: usize,
    num_tiles: usize,
) -> Result<()> {
    let hidden = w.hidden_size;
    let q_width = layer.q_heads * layer.head_dim;
    let kv_width = layer.kv_heads * layer.head_dim;
    let qkv_width = q_width + 2 * kv_width;
    // `ws.normed` already holds `rmsnorm(ws.h, layer.input_ln)` from the previous fused norm.
    gemm_bf16_out(
        device,
        [rows, qkv_width, hidden],
        ws.normed.operand().slice(0..rows * hidden)?,
        layer.w_qkv.operand(),
        ws.qkv.operand().slice(0..rows * qkv_width)?,
    )?;
    kernels.encoder.qkv_norm_rope(
        stream,
        EncoderQkvBuffers {
            q_out: ws.q.operand().slice(0..rows * q_width)?,
            k_out: ws.k.operand().slice(0..rows * kv_width)?,
            v_out: ws.v.operand().slice(0..rows * kv_width)?,
            qkv: ws.qkv.operand().slice(0..rows * qkv_width)?,
            q_norm: layer.q_norm.operand(),
            k_norm: layer.k_norm.operand(),
            pos_ids: ws.pos_ids_dev.operand().slice(0..rows)?,
        },
        EncoderQkvNormRope {
            rows,
            q_heads: layer.q_heads,
            kv_heads: layer.kv_heads,
            head_dim: layer.head_dim,
            theta: layer.theta,
            eps: w.rms_eps,
            variant: layer.qkv_variant,
            vision_warps: EncoderVisionRopeWarps::default(),
        },
    )?;
    kernels.encoder.bidirectional_attention(
        stream,
        EncoderAttentionBuffers {
            out: ws.attn_out.operand().slice(0..rows * q_width)?,
            q: ws.q.operand().slice(0..rows * q_width)?,
            k: ws.k.operand().slice(0..rows * kv_width)?,
            v: ws.v.operand().slice(0..rows * kv_width)?,
            cu_seqlens: ws.cu_seqlens_dev.operand().slice(0..batch_size + 1)?,
            work_seq: ws.work_seq_dev.operand().slice(0..num_tiles)?,
            work_qtile: ws.work_qtile_dev.operand().slice(0..num_tiles)?,
        },
        EncoderAttentionSpec {
            rows,
            num_tiles,
            q_heads: layer.q_heads,
            kv_heads: layer.kv_heads,
            head_dim: layer.head_dim,
            window: layer.window,
            scale: layer.scale,
            choice: layer.attn_choice,
        },
    )?;
    gemm_bf16_out(
        device,
        [rows, hidden, q_width],
        ws.attn_out.operand().slice(0..rows * q_width)?,
        layer.w_o.operand(),
        ws.proj.operand().slice(0..rows * hidden)?,
    )?;
    kernels.encoder.post_norm_res_rmsnorm(
        stream,
        (
            ws.h.operand().slice(0..rows * hidden)?,
            ws.normed.operand().slice(0..rows * hidden)?,
            ws.proj.operand().slice(0..rows * hidden)?,
        ),
        (layer.post_attn_ln.operand(), layer.pre_ff_ln.operand()),
        None,
        (rows, hidden),
        (w.rms_eps, w.tuning.post_norm_res_rmsnorm),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "FFN sub-block takes device, kernels, stream, weights, layer, optional fused next norm, workspace, and row count"
)]
fn run_ffn_subblock(
    device: &CudaDevice,
    kernels: &Kernels,
    stream: usize,
    w: &EncoderWeights,
    layer: &EncoderLayer,
    fused_next_norm: Option<&Allocation<bf16>>,
    ws: &EncoderWorkspace,
    rows: usize,
) -> Result<()> {
    let hidden = w.hidden_size;
    let inter = w.intermediate_size;
    // `ws.normed` already holds `rmsnorm(ws.h, layer.pre_ff_ln)` from the fused attention epilogue.
    gemm_bf16_out(
        device,
        [rows, 2 * inter, hidden],
        ws.normed.operand().slice(0..rows * hidden)?,
        layer.w_gate_up.operand(),
        ws.gate_up.operand().slice(0..rows * 2 * inter)?,
    )?;
    kernels.encoder.gelu_tanh_mul(
        stream,
        ws.mlp_mid.operand().slice(0..rows * inter)?,
        ws.gate_up.operand().slice(0..rows * 2 * inter)?,
        (rows, inter),
        w.tuning.gelu_threads,
    )?;
    gemm_bf16_out(
        device,
        [rows, hidden, inter],
        ws.mlp_mid.operand().slice(0..rows * inter)?,
        layer.w_down.operand(),
        ws.proj.operand().slice(0..rows * hidden)?,
    )?;
    if let Some(next_norm) = fused_next_norm {
        kernels.encoder.post_norm_res_rmsnorm(
            stream,
            (
                ws.h.operand().slice(0..rows * hidden)?,
                ws.normed.operand().slice(0..rows * hidden)?,
                ws.proj.operand().slice(0..rows * hidden)?,
            ),
            (layer.post_ff_ln.operand(), next_norm.operand()),
            layer.layer_scalar.as_ref().map(Allocation::operand),
            (rows, hidden),
            (w.rms_eps, w.tuning.post_norm_res_rmsnorm),
        )
    } else {
        kernels.encoder.post_norm_residual(
            stream,
            (
                ws.h.operand().slice(0..rows * hidden)?,
                ws.proj.operand().slice(0..rows * hidden)?,
                layer.post_ff_ln.operand(),
            ),
            None,
            (rows, hidden),
            (w.rms_eps, w.tuning.post_norm_residual),
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "PLE sub-block takes device, kernels, stream, weights, layer, PLE weights, next norm, layer index, workspace, and row count"
)]
fn run_ple_subblock(
    device: &CudaDevice,
    kernels: &Kernels,
    stream: usize,
    w: &EncoderWeights,
    layer: &EncoderLayer,
    ple: &LayerPle,
    next_norm: &Allocation<bf16>,
    layer_idx: usize,
    ws: &EncoderWorkspace,
    rows: usize,
) -> Result<()> {
    let hidden = w.hidden_size;
    gemm_bf16_out(
        device,
        [rows, w.ple_dim, hidden],
        ws.h.operand().slice(0..rows * hidden)?,
        ple.w_ple_gate.operand(),
        ws.normed.operand().slice(0..rows * w.ple_dim)?,
    )?;
    kernels.encoder.ple_gate_mul(
        stream,
        ws.ple_mid.operand().slice(0..rows * w.ple_dim)?,
        ws.normed.operand().slice(0..rows * w.ple_dim)?,
        ws.ple_all
            .operand()
            .slice(0..rows * w.layers.len() * w.ple_dim)?,
        (rows, w.layers.len(), layer_idx, w.ple_dim),
        w.tuning.ple_mul_threads,
    )?;
    gemm_bf16_out(
        device,
        [rows, hidden, w.ple_dim],
        ws.ple_mid.operand().slice(0..rows * w.ple_dim)?,
        ple.w_ple_proj.operand(),
        ws.proj.operand().slice(0..rows * hidden)?,
    )?;
    kernels.encoder.post_norm_res_rmsnorm(
        stream,
        (
            ws.h.operand().slice(0..rows * hidden)?,
            ws.normed.operand().slice(0..rows * hidden)?,
            ws.proj.operand().slice(0..rows * hidden)?,
        ),
        (ple.post_ple_ln.operand(), next_norm.operand()),
        layer.layer_scalar.as_ref().map(Allocation::operand),
        (rows, hidden),
        (w.rms_eps, w.tuning.post_norm_res_rmsnorm),
    )
}

fn pack_tasks(
    tasks: &[ExecutionTask],
    states: &mut BTreeMap<StateId, EncoderState>,
) -> Result<PackedBatch> {
    if tasks.is_empty() {
        return Err(Error::invalid("empty encoder batch"));
    }
    let mut tokens = Vec::new();
    let mut pos_ids = Vec::new();
    let mut cu_seqlens = Vec::with_capacity(tasks.len() + 1);
    let mut work_seq = Vec::new();
    let mut work_qtile = Vec::new();
    cu_seqlens.push(0);

    let first_pool = pooling_mode(tasks[0].tokens.readout());
    let mut uniform_pooling = first_pool;

    for (seq_idx, task) in tasks.iter().enumerate() {
        let state = states
            .get_mut(&task.state)
            .ok_or_else(|| Error::invalid("unknown CUDA encoder state"))?;
        if !state.history.is_empty() {
            return Err(Error::invalid(
                "bidirectional encoder sequence must run atomically in one step",
            ));
        }
        let seq_tokens = task.tokens.delta(0)?;
        if seq_tokens.is_empty() || seq_tokens.len() > state.capacity {
            return Err(Error::invalid("encoder sequence token count out of bounds"));
        }
        if pooling_mode(task.tokens.readout()) != first_pool {
            uniform_pooling = None;
        }
        state.history.extend_from_slice(seq_tokens);
        tokens.extend_from_slice(seq_tokens);
        let len_u32 =
            u32::try_from(seq_tokens.len()).map_err(|_| Error::invalid("sequence too long"))?;
        pos_ids.extend(0..len_u32);
        let next_cu =
            u32::try_from(tokens.len()).map_err(|_| Error::invalid("batch token overflow"))?;
        cu_seqlens.push(next_cu);
        let seq_u32 =
            u32::try_from(seq_idx).map_err(|_| Error::invalid("batch size exceeds u32"))?;
        let tiles = seq_tokens.len().div_ceil(ENCODER_ATTN_BR);
        for qt in 0..tiles {
            work_seq.push(seq_u32);
            work_qtile.push(u32::try_from(qt).map_err(|_| Error::invalid("qtile overflow"))?);
        }
    }
    Ok(PackedBatch {
        tokens,
        pos_ids,
        cu_seqlens,
        work_seq,
        work_qtile,
        uniform_pooling,
    })
}

const fn pooling_mode(readout: OutputReadout) -> Option<EncoderPoolMode> {
    match readout {
        OutputReadout::Pooled(Pooling::Mean) => Some(EncoderPoolMode::Mean),
        OutputReadout::Pooled(Pooling::Last) => Some(EncoderPoolMode::Last),
        OutputReadout::Full | OutputReadout::Logits | OutputReadout::None => None,
    }
}

fn unpack_outputs(
    tasks: &[ExecutionTask],
    packed: &PackedBatch,
    values: &[f32],
    width: usize,
) -> Result<Vec<TaskOutput>> {
    let mut outputs = Vec::with_capacity(tasks.len());
    if packed.uniform_pooling.is_some() {
        for (idx, task) in tasks.iter().enumerate() {
            let row = values
                .get(idx * width..(idx + 1) * width)
                .ok_or_else(|| Error::invariant("encoder pooled row out of bounds"))?
                .to_vec();
            outputs.push(TaskOutput {
                request: task.request,
                output: ModelOutput {
                    next_token: None,
                    logits: Vec::new(),
                    hidden: vec![row],
                    tokens: Vec::new(),
                    audio_pcm24k: Vec::new(),
                },
            });
        }
        return Ok(outputs);
    }
    for (idx, task) in tasks.iter().enumerate() {
        let start = packed.cu_seqlens[idx] as usize;
        let end = packed.cu_seqlens[idx + 1] as usize;
        let hidden = match task.tokens.readout() {
            OutputReadout::Full => (start..end)
                .map(|r| values[r * width..(r + 1) * width].to_vec())
                .collect(),
            OutputReadout::Pooled(Pooling::Last) => {
                vec![values[(end - 1) * width..end * width].to_vec()]
            }
            OutputReadout::Pooled(Pooling::Mean) => {
                let mut acc = vec![0.0f32; width];
                for r in start..end {
                    let row = &values[r * width..(r + 1) * width];
                    for (dst, src) in acc.iter_mut().zip(row) {
                        *dst += *src;
                    }
                }
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "sequence length fits well within f32 exact integer range"
                )]
                let denom = (end - start) as f32;
                for v in &mut acc {
                    *v /= denom;
                }
                vec![acc]
            }
            OutputReadout::Logits | OutputReadout::None => Vec::new(),
        };
        outputs.push(TaskOutput {
            request: task.request,
            output: ModelOutput {
                next_token: None,
                logits: Vec::new(),
                hidden,
                tokens: Vec::new(),
                audio_pcm24k: Vec::new(),
            },
        });
    }
    Ok(outputs)
}
