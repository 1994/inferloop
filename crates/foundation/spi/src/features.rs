//! Optional backend features, declared by every production backend.
//!
//! [`BackendProvider`](crate::BackendProvider) gives optional methods default bodies that do
//! nothing, so a backend that never implements one keeps working, only slower or with less
//! insight, and nothing reports it. Each production backend therefore declares every feature
//! with an exhaustive match: adding a variant fails to compile there until it is declared, and
//! `tools/check/features.py` checks the declarations against the methods each backend overrides.

/// A capability a backend may implement beyond the required execution contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BackendFeature {
    /// Wakes the runtime owner when a step completes (`set_waker`), so it need not poll.
    CompletionWaker,
    /// Reports each completed step's measured device time (`completion_timing`).
    CompletionTiming,
    /// Reports sampled steps' device timelines (`device_timing`).
    DeviceTiming,
    /// Times every dataflow node of sampled steps (`DeviceTimingMode::Node`).
    NodeTiming,
    /// Decides plain-greedy tokens on the device and returns them as `ModelOutput::next_token`.
    DeviceGreedyToken,
    /// Draws sampled decode tokens on the device and returns them as `ModelOutput::next_token`,
    /// with the output stage's sampling rule and uniform for the task's sampling index.
    DeviceSampling,
    /// Attaches cached prefix blocks to a new sequence (`reuse_prefix`).
    PrefixReuse,
    /// Drops a preempted sequence's state so it can be recomputed later.
    RecomputePreemption,
    /// Captures and restores execution state for engine checkpoints.
    ExecutionCheckpoint,
    /// Serves control-plane checkpoint commands from captured execution state.
    ControlCheckpoint,
    /// Prefills media inputs (`BackendDescription::multimodal`).
    Multimodal,
    /// Speculative decoding with draft tokens (`DeviceCapabilities::speculation`).
    Speculation,
    /// Describes per-sequence state layout for admission planning (`BackendDescription::state_recipe`).
    StateRecipe,
}

impl BackendFeature {
    /// Every feature, in declaration order.
    pub const ALL: [Self; 13] = [
        Self::CompletionWaker,
        Self::CompletionTiming,
        Self::DeviceTiming,
        Self::NodeTiming,
        Self::DeviceGreedyToken,
        Self::DeviceSampling,
        Self::PrefixReuse,
        Self::RecomputePreemption,
        Self::ExecutionCheckpoint,
        Self::ControlCheckpoint,
        Self::Multimodal,
        Self::Speculation,
        Self::StateRecipe,
    ];

    /// Position in [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Whether a backend implements a [`BackendFeature`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureSupport {
    Implemented,
    /// Not implemented, with why; the default method body applies.
    Unsupported {
        reason: &'static str,
    },
}

/// Every [`BackendFeature`] with whether one backend implements it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendFeatures([FeatureSupport; BackendFeature::ALL.len()]);

impl BackendFeatures {
    /// Ask `declare` about every feature.
    #[must_use]
    pub fn declare(declare: impl FnMut(BackendFeature) -> FeatureSupport) -> Self {
        Self(BackendFeature::ALL.map(declare))
    }

    /// The declaration for `feature`, with the reason when it is unsupported.
    #[must_use]
    pub const fn support(&self, feature: BackendFeature) -> FeatureSupport {
        self.0[feature.index()]
    }

    /// Whether the backend implements `feature`.
    #[must_use]
    pub const fn implements(&self, feature: BackendFeature) -> bool {
        matches!(self.support(feature), FeatureSupport::Implemented)
    }
}
