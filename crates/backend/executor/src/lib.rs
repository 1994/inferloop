//! Device-independent physical state ownership and KV page orchestration for backends.
mod arena;
mod checkpoint;
mod completion;
mod executor;
mod flight;
mod io;
mod kv;
mod probes;
mod readout;
mod record;
mod sequence;
mod speculation;
#[cfg(test)]
mod tests;

pub use arena::{EncodingUndo, KvAllocation, StateArena, StateArenaConfig, allocate_kv};
pub use checkpoint::{
    CHECKPOINT_SIZE_LIMIT_FACTOR, Checkpoint, RestoredBlock, SavedSequence, capture_sequence,
    check_checkpoint_size, restore_sequence,
};
pub use completion::{
    CompletionFlight, CompletionNotification, CompletionTicket, FAULT_PROBE_INTERVAL,
    validate_step_batch,
};
pub use executor::{Executor, ModelBinding, RuntimeState};
pub use flight::{CompletedStep, FlightId, StepCommit, StepFlight, StepPoll, StepTicket};
pub use io::IdleBufferIo;
pub use kv::KvElement;
pub use probes::ProbeRing;
pub use readout::{
    COMPLETION_POOL_SIZE, GREEDY_WORDS, MAX_TICKET_TASKS, OutputPool, ReadoutTask, greedy_readout,
};
pub use record::{
    SavedRecord, SequenceRecord, check_ownership, check_saved_record, check_saved_tokens,
    has_media_prefix_keys,
};
pub use sequence::{CachedPrefix, PendingPrefix, SequenceState};
pub use speculation::{SpeculationSession, committed_len_after_verify, unaccepted_tail};
