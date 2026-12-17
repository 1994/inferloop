//! The optional backend features CUDA implements; `tools/check/features.py` reads this match.
use infer_spi::{BackendFeature, FeatureSupport};

/// Whether the CUDA backend implements `feature`.
#[must_use]
pub const fn feature(feature: BackendFeature) -> FeatureSupport {
    match feature {
        BackendFeature::CompletionWaker
        | BackendFeature::CompletionTiming
        | BackendFeature::DeviceTiming
        | BackendFeature::NodeTiming
        | BackendFeature::DeviceGreedyToken
        | BackendFeature::DeviceSampling
        | BackendFeature::PrefixReuse
        | BackendFeature::RecomputePreemption
        | BackendFeature::Multimodal
        | BackendFeature::Speculation => FeatureSupport::Implemented,
        BackendFeature::ExecutionCheckpoint | BackendFeature::ControlCheckpoint => {
            FeatureSupport::Unsupported {
                reason: "resident graph state is not serialized into engine checkpoints",
            }
        }
        BackendFeature::StateRecipe => FeatureSupport::Unsupported {
            reason: "admission prices state through state_reservation_bytes",
        },
    }
}
