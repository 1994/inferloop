//! Device-independent physical state ownership and KV page orchestration for backends.
mod arena;
mod io;
mod sequence;
#[cfg(test)]
mod tests;

pub use arena::{EncodingUndo, KvAllocation, StateArena, StateArenaConfig, allocate_kv};
pub use io::IdleBufferIo;
pub use sequence::{CachedPrefix, PendingPrefix, SequenceState};
