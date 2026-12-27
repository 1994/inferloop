//! Planning-time extension contracts for inference execution, models, scheduling, and state.
//!
//! Execution is monomorphized over a backend. Service-layer contracts (protocol adapters,
//! Responses state, record storage, and tools) live in `infer-service-spi`.
pub const SPI_VERSION: u32 = 1;

mod backend;
mod constraint;
mod cost;
mod description;
pub mod event;
mod extensions;
mod features;
mod generation;
mod kernel;
pub mod media;
mod model;
mod observer;
mod planning;
mod provider;
mod resource;
mod scheduling;
mod state;
mod workload;

pub use backend::{BackendProvider, DeviceHostExecutor, ImagePreprocessing, StateReservation};
pub use constraint::{ConstraintHandle, GenerationConstraint};
pub use cost::{BatchCostSummary, CostModelProvider};
pub use description::BackendDescription;
pub use extensions::{
    FeatureProvider, FusionProvider, ModalityProvider, PrecisionProvider, PreparedMedia,
    SpeculationProvider,
};
pub use features::{BackendFeature, BackendFeatures, FeatureSupport};
pub use generation::{GenerationPolicy, GenerationPreset, GreedyPreset};
pub use kernel::{KernelProvider, KernelRegistration, SourceLocation};
pub use model::{
    DraftHead, EncoderTower, FusionPlan, HiddenActivation, ImportedModel, ModalityEncoder,
    ModalityPlan, ModelProvider, PrecisionPolicy,
};
pub use observer::Observer;
pub use planning::DecisionStorage;
pub use provider::ProviderMetadata;
pub use resource::{
    ResourceAbandon, ResourceCommand, ResourcePool, ResourceReply, ResourceResponder,
    ResourceTicket, execute_resource,
};
pub use scheduling::{AdmissionPolicy, PlanningContext, SchedulingPolicy};
pub use state::{
    AllocationId, LocalOnlyTransfer, SequenceStateProvider, StateStorageProvider,
    StateTransferProvider, TransferTicket,
};
pub use workload::WorkloadProvider;

#[cfg(test)]
mod tests;
