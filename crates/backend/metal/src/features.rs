//! The optional backend features Metal implements; `tools/check/features.py` reads this match.
use infer_spi::{BackendFeature, FeatureSupport};

/// Whether the Metal backend implements `feature`.
#[must_use]
pub const fn feature(feature: BackendFeature) -> FeatureSupport {
    match feature {
        BackendFeature::CompletionWaker
        | BackendFeature::CompletionTiming
        | BackendFeature::DeviceTiming
        | BackendFeature::NodeTiming
        | BackendFeature::DeviceGreedyToken
        | BackendFeature::PrefixReuse
        | BackendFeature::RecomputePreemption
        | BackendFeature::ExecutionCheckpoint
        | BackendFeature::ControlCheckpoint
        | BackendFeature::StateRecipe => FeatureSupport::Implemented,
        BackendFeature::Multimodal => FeatureSupport::Unsupported {
            reason: "no media encoder runs on Metal",
        },
        BackendFeature::DeviceSampling => FeatureSupport::Unsupported {
            reason: "sampled tokens are drawn on the host from Metal logits",
        },
        BackendFeature::Speculation => FeatureSupport::Unsupported {
            reason: "draft execution (MTP, block drafts) runs on CUDA only",
        },
    }
}
