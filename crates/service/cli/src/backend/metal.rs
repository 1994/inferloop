use super::{SelectedBackend, Selection};
use crate::constants::DEFAULT_KV_PAGE_TOKENS;
use crate::constants::DEFAULT_STAGING_MIB;
use crate::constants::MIB;
use crate::support::memory::utilization_bytes;
use infer_backend_metal::{MetalBackend, MetalConfig};
use infer_core::{Error, ModelId, Result};
use infer_ir::BackboneKind;
use std::path::Path;

/// Minimum default Metal scratch token capacity for bidirectional encoder models so standard
/// long-context embeddings work out of the box without requiring `--max-num-batched-tokens`.
const DEFAULT_ENCODER_METAL_CHUNK_TOKENS: usize = 2048;

pub fn available() -> bool {
    MetalBackend::available()
}
pub fn load(path: &Path, memory_bytes: u64, selection: &Selection) -> Result<SelectedBackend> {
    // Metal presents one system device; an explicit other ordinal is an operator error, not a
    // silent fallback to device 0.
    if selection.device != 0 {
        return Err(Error::unsupported(format!(
            "Metal exposes one system device as ordinal 0; --device {} is unsupported",
            selection.device
        )));
    }
    // Metal already loads only the text graph; CUDA alone binds an optional vision tower.
    let _ = (
        selection.autotune,
        selection.text_only,
        selection.pool_capture,
    );
    let recommended = MetalBackend::recommended_memory_bytes()
        .ok_or_else(|| Error::unsupported("no Metal device available"))?;
    let share = utilization_bytes(recommended, selection.gpu_memory_utilization)?;
    let memory_bytes = if memory_bytes == 0 {
        share
    } else {
        memory_bytes.min(share)
    };
    if matches!(selection.num_speculative_tokens, Some(super::SpeculativeTokens::Depth(depth)) if depth != 0)
    {
        return Err(Error::unsupported(
            "MTP draft depth requires the CUDA resident backend",
        ));
    }
    if selection.device_timing == infer_ir::DeviceTimingMode::Node {
        return Err(Error::unsupported(
            "node-level device timing requires the CUDA resident backend",
        ));
    }
    if selection.draft_model.is_some() {
        return Err(Error::unsupported(
            "a separate draft model requires the CUDA resident backend",
        ));
    }
    let mut package = infer_models::QuantizedPackage::open(path, ModelId::new(1)?)?;
    // The explicit `--kv-cache-dtype`, else the package's declaration; the backend rejects FP8.
    let kv_cache = match selection.kv_cache_dtype {
        Some(explicit) => explicit,
        None => package.declared_kv_cache()?,
    };
    let defaults = MetalConfig::default();
    let default_chunk = if package.imported.model.backbone == BackboneKind::Encoder {
        defaults
            .prefill_chunk_tokens
            .max(DEFAULT_ENCODER_METAL_CHUNK_TOKENS)
    } else {
        defaults.prefill_chunk_tokens
    };
    Ok(SelectedBackend::Metal(Box::new(
        MetalBackend::from_quantized(
            &mut package,
            MetalConfig {
                memory_bytes,
                block_size: selection.block_size.unwrap_or(DEFAULT_KV_PAGE_TOKENS),
                kv_cache_blocks: selection.num_gpu_blocks_override,
                prefill_chunk_tokens: selection.max_num_batched_tokens.unwrap_or(default_chunk),
                upload_staging_bytes: selection
                    .upload_staging_mib
                    .unwrap_or(DEFAULT_STAGING_MIB)
                    .checked_mul(MIB)
                    .ok_or_else(|| Error::invalid("upload staging size overflow"))?,
                kv_cache,
                ..defaults
            },
        )?,
    )))
}
