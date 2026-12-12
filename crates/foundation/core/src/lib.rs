//! Stable identities, lifecycle, bounded storage and allocation-free semantic events.
pub mod arena;
pub(crate) mod constants;
pub mod credits;
pub mod digest;
mod error;
pub mod event;
mod fault;
mod id;
mod lifecycle;
pub mod map;
pub mod placement;
pub mod set;
mod step;
pub use error::{Error, ErrorCode, Result};
pub use fault::Fault;
pub use id::{
    AllocationId, BatchHandle, DecisionId, DeviceId, ExperimentId, IdAllocator, KernelId, MediaId,
    ModelId, OpId, OwnerId, ProgramId, ProviderId, RequestHandle, RequestId, SessionId, SnapshotId,
    StableId, StageId, StateId, StatePageId, StepId, TensorId, WorkloadId, new_owner_id,
};
pub use lifecycle::{CancelSource, FinishReason, RequestStage, RequestStatus, WaitReason};
pub use step::{enter_step, step_layer};

#[cfg(test)]
mod tests;
