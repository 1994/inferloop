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
pub use error::{Error, ErrorCode, Result, ResultExt};
pub use fault::Fault;
pub use id::{
    AllocationId, BatchHandle, DecisionId, DeviceId, ExperimentId, IdAllocator, KernelId, MediaId,
    ModelId, OpId, OwnerId, ProgramId, ProviderId, RequestHandle, RequestId, SessionId, SnapshotId,
    StableId, StageId, StateId, StatePageId, StepId, TensorId, WorkloadId, new_owner_id,
};
pub use lifecycle::{CancelSource, FinishReason, RequestStage, RequestStatus, WaitReason};

#[cfg(test)]
mod tests;
