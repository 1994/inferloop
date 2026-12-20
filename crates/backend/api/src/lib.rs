//! Backend-independent sealed batches, handle transport, metadata ownership, pool protocols, and
//! the device primitives an executor shares across backends.
mod batches;
pub(crate) mod constants;
mod descriptor;
mod device;
mod pool_demand;
mod room;
mod slots;
#[cfg(test)]
mod tests;

pub const MAX_SUBMISSION_BATCH: usize = 64;
pub const SUBMISSION_ABI_VERSION: u32 = 1;

pub use batches::{BatchArena, BatchHandle, BatchLease};
pub use descriptor::{SubmissionDescriptor, WorkDescriptor};
pub use device::{
    BufferCopy, CompletionWaker, CopyRun, Device, DeviceBuffer, DeviceIdentity, DeviceProperties,
    FenceStatus, checked_range, validate_copies,
};
pub use pool_demand::{LiveStates, PoolAction, PoolDemand, PoolFacts, PoolRetry, decide_pool};
pub use room::{RoomFacts, RoomStep, next_room_step};
pub use rtrb::{Consumer, Producer, RingBuffer};
pub use slots::SubmissionSlots;
