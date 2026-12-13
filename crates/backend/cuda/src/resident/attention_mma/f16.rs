//! Plain-FP16 `FlashInfer` FA2 target profile (`SM80+`).
//!
//! Uses `flashinfer-prefill.fatbin` with FP16 Q/K/V/O staging and F32 accumulation.
//! The artifact identity and tuning schema are independent from BF16 so cache entries never cross.
use super::catalog;
use crate::kernel_source::runtime::flashinfer_prefill_image;
use crate::{
    device::CudaDevice,
    tuning::attention::{Choice, Shape},
};
use infer_core::digest::lower_hex;
use infer_core::{Error, Result};
use sha2::{Digest, Sha256};

pub const PROFILE: &str = "flashinfer-f16-qkv:f32-acc:f16-output:gpu-seqlen-v1";
pub const SCHEMA: &str = "flashinfer-f16:plain-f16-qkv:f32-acc:f16-output:sm80-plus:v1";
pub const VARIANT: &str = "flashinfer-f16";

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
    catalog::supported(architecture, heads, kv_heads, dim, lanes, window)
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

/// Artifact, architecture and shape scoped identity for logs and tests.
pub fn fingerprint(device: &CudaDevice, shape: Shape) -> Result<String> {
    let profile = device.profile()?;
    let mut hash = Sha256::new();
    hash.update(artifact_identity());
    hash.update(&profile.architecture);
    hash.update(shape.heads.to_le_bytes());
    hash.update(shape.kv_heads.to_le_bytes());
    hash.update(shape.dim.to_le_bytes());
    hash.update(shape.lanes.to_le_bytes());
    hash.update(shape.window.to_le_bytes());
    Ok(lower_hex(&hash.finalize()))
}

/// Deterministic target selection for the validated `FlashInfer` FP16 profile.
pub fn select(device: &CudaDevice, shape: Shape) -> Result<Choice> {
    let architecture = &device.profile()?.architecture;
    if !supported(
        architecture,
        shape.heads,
        shape.kv_heads,
        shape.dim,
        shape.lanes,
        shape.window,
    ) {
        return Err(Error::invalid(
            "FP16 target attention requires FlashInfer SM80+ geometry",
        ));
    }
    let identity = fingerprint(device, shape)?;
    tracing::debug!(
        target: "infer::tuning",
        attention_profile = "fp16",
        schema = SCHEMA,
        profile = PROFILE,
        artifact_identity = %identity,
        variant = VARIANT,
        ?shape,
        "FlashInfer MMA F16 attention selected"
    );
    Ok(Choice::MmaF16)
}
