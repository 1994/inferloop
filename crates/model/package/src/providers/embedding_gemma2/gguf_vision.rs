//! The `gemma4v` mmproj projector: Gemma4 / `EmbeddingGemma` 2 vision tower and linear
//! projection into the text embedding space.
//!
//! Gemma4 mmproj containers may bundle both vision (`v.*`, `mm.input_projection.weight`) and audio
//! (`a.*`, `mm.a.*`) encoders in one GGUF file. This projector validates and binds the vision
//! tower to the canonical `vision_tower.*` / `embed_vision.*` HF inventory while leaving audio
//! tensors unbound.
use crate::storage::gguf::{
    ExpectedTensors, GgufProjector, TensorSpec, VisionTensor, count, is_float,
};
use infer_core::{Error, Result};
use infer_format::{GgufType, Metadata, MetadataValue};
use infer_spi::{HiddenActivation, ModalityEncoder};
use serde::Serialize;

/// Projector name stored under `clip.vision.projector_type`.
pub const PROJECTOR: &str = "gemma4v";
/// RGB channels per vision patch.
const IN_CHANNELS: usize = 3;
/// Still-image temporal patch extent.
const TEMPORAL_PATCH: usize = 1;
/// Spatial pooling kernel side length (`3 x 3` patches per soft token).
pub(super) const POOLING_KERNEL_SIZE: usize = 3;
/// Default learned 2D position-embedding table width per axis.
pub(super) const POSITION_EMBEDDING_SIZE: usize = 10_240;
/// Number of 2D axes (`x`, `y`) stored in `v.position_embd.weight`.
const POSITION_AXES: usize = 2;
/// Axial 2D `RoPE` base frequency for Gemma4 vision layers.
pub(super) const VISION_ROPE_THETA: f64 = 100.0;
/// Default soft-token budget per image.
pub(super) const DEFAULT_OUTPUT_LENGTH: usize = 280;
/// Canonical HF prefix for the Gemma4 vision tower.
const VISION_PREFIX: &str = "vision_tower.";
/// Reciprocal of the 8-bit pixel range.
const RESCALE: f64 = 1.0 / 255.0;

/// The `gemma4v` mmproj projector adapter.
pub struct Gemma4VisionProjector;

/// Singleton adapter registered in [`crate::providers::gguf::GgufAdapters`].
pub const GEMMA4_VISION: Gemma4VisionProjector = Gemma4VisionProjector;

#[derive(Serialize)]
struct Preprocessor {
    patch_size: usize,
    pooling_kernel_size: usize,
    default_output_length: usize,
    rescale: f64,
}

fn supported_vision_type(ty: GgufType) -> bool {
    is_float(ty) || ty == GgufType::Q8_0
}

fn is_audio_tensor(name: &str) -> bool {
    name.starts_with("a.") || name.starts_with("mm.a.")
}

fn insert_block(
    expected: &mut ExpectedTensors,
    layer: usize,
    hidden: usize,
    ffn: usize,
    head_dim: usize,
) -> Result<()> {
    let prefix = format!("v.blk.{layer}.");
    for name in [
        "ln1.weight",
        "attn_post_norm.weight",
        "ln2.weight",
        "ffn_post_norm.weight",
    ] {
        expected.insert(format!("{prefix}{name}"), vec![hidden])?;
    }
    for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
        expected.insert(format!("{prefix}{name}"), vec![head_dim])?;
    }
    for name in [
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_out.weight",
    ] {
        expected.insert(format!("{prefix}{name}"), vec![hidden, hidden])?;
    }
    expected.insert(format!("{prefix}ffn_gate.weight"), vec![ffn, hidden])?;
    expected.insert(format!("{prefix}ffn_up.weight"), vec![ffn, hidden])?;
    expected.insert(format!("{prefix}ffn_down.weight"), vec![hidden, ffn])
}

fn position_table_size(tensors: &[TensorSpec]) -> usize {
    tensors
        .iter()
        .find(|spec| spec.name == "v.position_embd.weight")
        .and_then(|spec| spec.shape.get(1).copied())
        .filter(|&size| size > 0)
        .unwrap_or(POSITION_EMBEDDING_SIZE)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Vision layer_norm_epsilon is a small positive constant representable in f32"
)]
pub(super) fn vision_eps(metadata: &Metadata) -> Result<f32> {
    let value = metadata
        .get("clip.vision.attention.layer_norm_epsilon")
        .and_then(MetadataValue::as_f64)
        .ok_or_else(|| {
            Error::invalid("gemma4v missing clip.vision.attention.layer_norm_epsilon")
        })?;
    Ok(value as f32)
}

impl GgufProjector for Gemma4VisionProjector {
    fn name(&self) -> &'static str {
        PROJECTOR
    }

    fn validate(&self, metadata: &Metadata, tensors: &[TensorSpec]) -> Result<()> {
        let depth = count(metadata, "clip.vision.block_count")?;
        let hidden = count(metadata, "clip.vision.embedding_length")?;
        let ffn = count(metadata, "clip.vision.feed_forward_length")?;
        let heads = count(metadata, "clip.vision.attention.head_count")?;
        let patch = count(metadata, "clip.vision.patch_size")?;
        let out = count(metadata, "clip.vision.projection_dim")?;
        if heads == 0 || !hidden.is_multiple_of(heads) {
            return Err(Error::invalid("gemma4v hidden_size not divisible by heads"));
        }
        let head_dim = hidden / heads;
        let pos_size = position_table_size(tensors);
        let mut expected = ExpectedTensors::new();
        expected.insert(
            "v.patch_embd.weight",
            vec![hidden, IN_CHANNELS, patch, patch],
        )?;
        expected.insert(
            "v.position_embd.weight",
            vec![POSITION_AXES, pos_size, hidden],
        )?;
        expected.insert("mm.input_projection.weight", vec![out, hidden])?;
        for layer in 0..depth {
            insert_block(&mut expected, layer, hidden, ffn, head_dim)?;
        }
        let vision_only: Vec<TensorSpec> = tensors
            .iter()
            .filter(|spec| !is_audio_tensor(&spec.name))
            .cloned()
            .collect();
        expected.check(&vision_only, supported_vision_type)
    }

    fn encoder(&self, metadata: &Metadata) -> Result<ModalityEncoder> {
        Ok(ModalityEncoder {
            prefix: VISION_PREFIX.into(),
            depth: count(metadata, "clip.vision.block_count")?,
            hidden_size: count(metadata, "clip.vision.embedding_length")?,
            intermediate_size: count(metadata, "clip.vision.feed_forward_length")?,
            heads: count(metadata, "clip.vision.attention.head_count")?,
            in_channels: IN_CHANNELS,
            patch_size: count(metadata, "clip.vision.patch_size")?,
            temporal_patch_size: TEMPORAL_PATCH,
            spatial_merge_size: POOLING_KERNEL_SIZE,
            out_hidden_size: count(metadata, "clip.vision.projection_dim")?,
            position_embeddings: POSITION_EMBEDDING_SIZE,
            rope_theta: VISION_ROPE_THETA,
            norm_epsilon: vision_eps(metadata)?,
            hidden_activation: HiddenActivation::GeluTanh,
            deepstack_layers: Vec::new(),
        })
    }

    fn tensor(&self, name: &str, _encoder: &ModalityEncoder) -> Option<VisionTensor> {
        match name {
            "v.patch_embd.weight" => {
                return Some(VisionTensor::PatchHwc(
                    "vision_tower.patch_embedder.input_proj.weight".into(),
                ));
            }
            "v.position_embd.weight" => {
                return Some(VisionTensor::Slot(
                    "vision_tower.patch_embedder.position_embedding_table".into(),
                ));
            }
            "mm.input_projection.weight" => {
                return Some(VisionTensor::Slot(
                    "embed_vision.embedding_projection.weight".into(),
                ));
            }
            _ => {}
        }
        let rest = name.strip_prefix("v.blk.")?;
        let (layer_str, field) = rest.split_once('.')?;
        let layer: usize = layer_str.parse().ok()?;
        let suffix = match field {
            "ln1.weight" => "input_layernorm.weight",
            "attn_q.weight" => "self_attn.q_proj.linear.weight",
            "attn_k.weight" => "self_attn.k_proj.linear.weight",
            "attn_v.weight" => "self_attn.v_proj.linear.weight",
            "attn_out.weight" => "self_attn.o_proj.linear.weight",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            "attn_post_norm.weight" => "post_attention_layernorm.weight",
            "ln2.weight" => "pre_feedforward_layernorm.weight",
            "ffn_gate.weight" => "mlp.gate_proj.linear.weight",
            "ffn_up.weight" => "mlp.up_proj.linear.weight",
            "ffn_down.weight" => "mlp.down_proj.linear.weight",
            "ffn_post_norm.weight" => "post_feedforward_layernorm.weight",
            _ => return None,
        };
        Some(VisionTensor::Slot(format!(
            "vision_tower.encoder.layers.{layer}.{suffix}"
        )))
    }

    fn preprocessor(&self, _metadata: &Metadata, encoder: &ModalityEncoder) -> Result<Vec<u8>> {
        let config = Preprocessor {
            patch_size: encoder.patch_size,
            pooling_kernel_size: encoder.spatial_merge_size,
            default_output_length: DEFAULT_OUTPUT_LENGTH,
            rescale: RESCALE,
        };
        serde_json::to_vec(&config).map_err(|error| Error::invalid(error.to_string()))
    }
}
