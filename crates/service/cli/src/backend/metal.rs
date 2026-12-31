use super::{QuantizeProjections, SelectedBackend, Selection, SpeculativeTokens, speculation};
use crate::constants::DEFAULT_KV_PAGE_TOKENS;
use crate::constants::DEFAULT_STAGING_MIB;
use crate::constants::DEFAULT_UNIFIED_MEMORY_UTILIZATION;
use crate::constants::MIB;
use crate::support::memory::utilization_bytes;
use infer_backend_metal::{MetalBackend, MetalConfig};
use infer_core::{Error, ModelId, Result};
use infer_ir::{DeviceTimingConfig, KvCacheEncoding};
use infer_model_providers::{attach_draft, default_registry};
use infer_models::QuantizedPackage;
use std::path::Path;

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
    // Metal already loads only the text graph; CUDA alone binds optional media encoders.
    let _ = (selection.autotune, selection.pool_capture);
    let recommended = MetalBackend::recommended_memory_bytes()
        .ok_or_else(|| Error::unsupported("no Metal device available"))?;
    let share = utilization_bytes(
        recommended,
        selection
            .gpu_memory_utilization
            .unwrap_or(DEFAULT_UNIFIED_MEMORY_UTILIZATION),
    )?;
    let memory_bytes = if memory_bytes == 0 {
        share
    } else {
        memory_bytes.min(share)
    };
    if selection.quantize_projections != QuantizeProjections::Off {
        return Err(Error::unsupported(
            "--quantize-projections requires the CUDA backend",
        ));
    }
    let mut package = QuantizedPackage::open_with(default_registry()?, path, ModelId::new(1)?)?;
    let mtp_depth = if selection.draft_model.is_some() {
        attach_selected_draft(selection, &mut package)?;
        0
    } else {
        speculation::resolve(
            selection
                .num_speculative_tokens
                .unwrap_or(SpeculativeTokens::Depth(0)),
            selection.max_num_batched_tokens,
            &package,
        )
    };
    // The explicit `--kv-cache-dtype`, else the package's declaration, else F16: Metal has no
    // BF16 KV for the model-dtype default CUDA takes. The backend rejects FP8 and BF16.
    let kv_cache = match selection.kv_cache_dtype {
        Some(explicit) => explicit,
        None => package.declared_kv_cache()?.unwrap_or(KvCacheEncoding::F16),
    };
    let default_chunk = MetalBackend::default_prefill_chunk_tokens(&package.imported.model);
    Ok(SelectedBackend::Metal(Box::new(
        MetalBackend::from_quantized(
            &mut package,
            MetalConfig {
                memory_bytes,
                block_size: selection.block_size.unwrap_or(DEFAULT_KV_PAGE_TOKENS),
                kv_cache_blocks: selection.num_gpu_blocks_override,
                prefill_chunk_tokens: selection.max_num_batched_tokens.unwrap_or(default_chunk),
                explicit_prefill_chunk: selection.max_num_batched_tokens.is_some(),
                upload_staging_bytes: selection
                    .upload_staging_mib
                    .unwrap_or(DEFAULT_STAGING_MIB)
                    .checked_mul(MIB)
                    .ok_or_else(|| Error::invalid("upload staging size overflow"))?,
                kv_cache,
                mtp_depth,
                device_timing: DeviceTimingConfig {
                    mode: selection.device_timing,
                    sample_every: selection
                        .device_timing_sample_every
                        .unwrap_or_else(|| DeviceTimingConfig::default().sample_every),
                },
                ..MetalConfig::default()
            },
        )?,
    )))
}

fn attach_selected_draft(selection: &Selection, package: &mut QuantizedPackage) -> Result<()> {
    let Some(draft) = &selection.draft_model else {
        return Ok(());
    };
    attach_draft(default_registry()?, package, draft)?;
    if package.solospec.is_some() {
        return Err(Error::unsupported(
            "SoloSpec self-drafting requires the CUDA resident backend",
        ));
    }
    if let Some(SpeculativeTokens::Depth(depth)) = selection.num_speculative_tokens {
        if depth == 0 {
            return Err(Error::invalid(
                "--num-speculative-tokens 0 cannot be combined with --draft-model",
            ));
        }
        let block_size = depth
            .checked_add(1)
            .ok_or_else(|| Error::invalid("draft block size overflow"))?;
        package.set_draft_block_size(block_size)?;
    }
    Ok(())
}
