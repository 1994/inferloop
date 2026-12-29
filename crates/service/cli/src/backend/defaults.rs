//! Resolve the two execution options a caller may omit.
use super::{CudaAttentionProfile, SpeculativeTokens};

/// Attention resolves on its own: how a model speculates says nothing about which prefill kernel it
/// should run, so an explicit depth keeps the fast profile. An explicit profile turns off automatic
/// speculation, and `fast_supported` gates both automatic choices.
pub(super) fn resolve(
    depth: Option<SpeculativeTokens>,
    profile: Option<CudaAttentionProfile>,
    fast_supported: bool,
) -> (SpeculativeTokens, CudaAttentionProfile) {
    let automatic = if profile.is_none() && fast_supported {
        (SpeculativeTokens::Auto, CudaAttentionProfile::Bf16)
    } else {
        (SpeculativeTokens::Depth(0), CudaAttentionProfile::Canonical)
    };
    (depth.unwrap_or(automatic.0), profile.unwrap_or(automatic.1))
}
