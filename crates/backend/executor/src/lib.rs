//! Device-independent physical state ownership and KV page orchestration for backends.
mod arena;
mod io;
mod probes;
mod readout;
mod sequence;
#[cfg(test)]
mod tests;

pub use arena::{EncodingUndo, KvAllocation, StateArena, StateArenaConfig, allocate_kv};
pub use io::IdleBufferIo;
pub use probes::ProbeRing;
pub use readout::{
    COMPLETION_POOL_SIZE, GREEDY_WORDS, MAX_TICKET_TASKS, OutputPool, ReadoutTask, greedy_readout,
};
pub use sequence::{CachedPrefix, PendingPrefix, SequenceState};
