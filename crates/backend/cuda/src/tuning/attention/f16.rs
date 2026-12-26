//! Target selection of the plain-FP16 `FlashInfer` profile.
use super::{Choice, Shape};
use crate::device::CudaDevice;
use crate::launch::attention_mma::f16::{PROFILE, SCHEMA, VARIANT, artifact_identity, supported};
use infer_core::digest::lower_hex;
use infer_core::{Error, Result};
use sha2::{Digest, Sha256};

/// Artifact, architecture and shape scoped identity for logs and tests.
/// # Errors
/// Fails when the device profile cannot be read.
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
/// # Errors
/// Rejects a geometry the profile does not serve.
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
