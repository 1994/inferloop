//! Wire identifiers that a client replays inside its own conversation.
//!
//! `RequestId` is process-local and starts at 1 again after a restart, so an identifier built
//! from it alone names two different calls in one client conversation once the server has been
//! restarted. A client that keeps its history replays both, and the request is rejected for
//! duplicate ids. Every replayed identifier is therefore a version 7 UUID: unique per response,
//! ordered by creation time, and independent of any process-local counter.

use infer_core::SessionId;
use uuid::Uuid;

/// FNV-1a 64-bit offset basis for deterministic workspace/cache session derivation.
const SESSION_HASH_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime multiplier for deterministic workspace/cache session derivation.
const SESSION_HASH_PRIME: u64 = 0x0100_0000_01b3;
/// Domain separation prefix keeping `prompt_cache_key` session IDs disjoint from other hashes.
const SESSION_HASH_DOMAIN: &[u8] = b"infer-prompt-cache-key-v1:";

/// Identifier of one generated tool call.
#[must_use]
pub(super) fn tool_call() -> String {
    format!("call_{}", Uuid::now_v7().simple())
}

/// Identifier of one response.
#[must_use]
pub(super) fn response() -> String {
    format!("resp_{}", Uuid::now_v7().simple())
}

/// Deterministically map a non-empty `prompt_cache_key` to a non-zero [`SessionId`].
#[must_use]
pub(super) fn prompt_cache_session(key: Option<&str>) -> Option<SessionId> {
    let key = key.filter(|value| !value.is_empty())?;
    let mut hash = SESSION_HASH_OFFSET;
    for byte in SESSION_HASH_DOMAIN.iter().chain(key.as_bytes()) {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(SESSION_HASH_PRIME);
    }
    SessionId::new(hash.max(1)).ok()
}

#[cfg(test)]
mod tests;
