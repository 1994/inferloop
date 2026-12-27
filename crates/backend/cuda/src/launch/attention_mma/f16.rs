//! Plain-FP16 `FlashInfer` FA2 target profile (`SM80+`).
//!
//! Uses `flashinfer-prefill.fatbin` with FP16 Q/K/V/O staging and F32 accumulation.
//! The artifact identity and tuning schema are independent from BF16 so cache entries never cross.
use super::catalog;
use crate::kernel_source::runtime::flashinfer_prefill_image;
use infer_core::digest::lower_hex;
use infer_cuda_kernels::contract::Arch;
use infer_cuda_kernels::contract::catalog::{ATTENTION_PREFILL_FLASHINFER_F16, KV_PAGE_TOKENS};
use infer_ir::KvCacheEncoding;
use infer_ir::kernel_catalog::{
    AttentionGeometry, CellFamily, CellScenario, CellTarget, NumericProfile, Phase,
};
use sha2::{Digest, Sha256};
use std::num::NonZeroUsize;

pub const PROFILE: &str = "flashinfer-f16-qkv:f32-acc:f16-output:gpu-seqlen-v1";
pub const SCHEMA: &str = "flashinfer-f16:plain-f16-qkv:f32-acc:f16-output:sm80-plus:v1";
pub const VARIANT: &str = "flashinfer-f16";

/// Whether `target` and this geometry satisfy the `ATTENTION_PREFILL_FLASHINFER_F16` catalog cell.
#[must_use]
pub fn eligible_on(
    target: &CellTarget,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    lanes: usize,
    window: usize,
) -> bool {
    if !cfg!(target_os = "linux")
        || i32::try_from(lanes).is_err()
        || i32::try_from(window).is_err()
        || lanes
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(dim))
            .is_none()
    {
        return false;
    }
    let Some(catalog) = catalog::shared_catalog() else {
        return false;
    };
    let scenario = CellScenario::new(CellFamily::ATTENTION, Phase::Prefill, NumericProfile::FP16)
        .with_kv(KvCacheEncoding::Fp8E4m3)
        .with_attention(AttentionGeometry {
            query_heads: heads,
            kv_heads,
            head_dim: dim,
            lanes: Some(lanes),
            page_tokens: Some(KV_PAGE_TOKENS),
            window: NonZeroUsize::new(window),
        });
    catalog
        .eligible(&scenario, target)
        .iter()
        .any(|cell| cell.id() == ATTENTION_PREFILL_FLASHINFER_F16.id())
}

/// Whether this architecture and geometry has `FlashInfer` FP16 prefill support.
#[must_use]
pub fn supported(
    architecture: &str,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    lanes: usize,
    window: usize,
) -> bool {
    let Some(arch) = Arch::from_sm_name(architecture) else {
        return false;
    };
    eligible_on(
        &CellTarget::cuda_architecture(arch.capability()),
        heads,
        kv_heads,
        dim,
        lanes,
        window,
    )
}

/// Hash of the embedded `FlashInfer` fatbin and FP16 profile/schema identifiers.
#[must_use]
pub fn artifact_identity() -> String {
    let mut hash = Sha256::new();
    hash.update(flashinfer_prefill_image().unwrap_or(b"aot-unavailable"));
    hash.update(PROFILE);
    hash.update(SCHEMA);
    lower_hex(&hash.finalize())
}
