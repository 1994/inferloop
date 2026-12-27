//! What the runtime and a backend agree on about one sequence, whatever memory backs it.
use infer_core::{Error, Result, SessionId, StateId};
use infer_ir::{ExecutionTask, OutputReadout};
use std::collections::BTreeSet;
use std::mem::take;

/// The logical side of one sequence: how far it has run and what it was reserved for.
///
/// Every backend keeps one per state beside its own buffers, graphs or slots. Checks that need
/// only this record are written here once; a backend adds those about its physical state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SequenceRecord {
    /// Positions the state was reserved for.
    pub capacity: usize,
    pub readout: OutputReadout,
    /// Optional workspace/cache session anchor for multi-turn prefix supersession.
    pub session: Option<SessionId>,
    /// Committed tokens; their count is the sequence's cursor.
    pub tokens: Vec<u32>,
}

impl SequenceRecord {
    /// An empty sequence reserved for `capacity` positions.
    #[must_use]
    pub const fn new(capacity: usize, readout: OutputReadout) -> Self {
        Self {
            capacity,
            readout,
            session: None,
            tokens: Vec::new(),
        }
    }

    /// Start over as an empty sequence with no session, keeping the token storage.
    pub fn restart(&mut self, capacity: usize, readout: OutputReadout) {
        let mut tokens = take(&mut self.tokens);
        tokens.clear();
        *self = Self {
            tokens,
            ..Self::new(capacity, readout)
        };
    }

    /// Validate that `task` continues this sequence by exactly `token_count` tokens and asks for
    /// no more output than was reserved.
    /// # Errors
    /// Rejects a stale cursor, an unknown token, exceeded capacity or an unreserved readout.
    pub fn admit(&self, task: &ExecutionTask, token_count: usize, vocabulary: usize) -> Result<()> {
        let delta = task
            .tokens
            .validate(&self.tokens, self.capacity, vocabulary)?;
        if delta.len() != token_count
            || task.tokens.readout() == OutputReadout::Full && self.readout != OutputReadout::Full
        {
            return Err(Error::invalid("task/state cursor or readout mismatch"));
        }
        Ok(())
    }
}

/// Validate that the runtime and a backend track the same states: every `(state, capacity,
/// cursor)` claim is distinct and matches what `held` reports, and the backend holds no others.
/// # Errors
/// Returns an invariant error on any difference.
pub fn check_ownership(
    claims: &[(StateId, usize, usize)],
    states: usize,
    held: impl Fn(StateId) -> Option<(usize, usize)>,
) -> Result<()> {
    let distinct = claims
        .iter()
        .map(|claim| claim.0)
        .collect::<BTreeSet<_>>()
        .len();
    if claims.len() != states
        || distinct != states
        || claims
            .iter()
            .any(|&(id, capacity, cursor)| held(id) != Some((capacity, cursor)))
    {
        return Err(Error::invariant("backend state ownership mismatch"));
    }
    Ok(())
}

/// Validate the logical part of a checkpointed sequence before any device state is rebuilt.
/// # Errors
/// Rejects an empty reservation, a cursor past it or a token outside the vocabulary.
pub fn check_saved_tokens(capacity: usize, tokens: &[u32], vocabulary: usize) -> Result<()> {
    if capacity == 0
        || tokens.len() > capacity
        || tokens.iter().any(|&token| token as usize >= vocabulary)
    {
        return Err(Error::invalid("corrupt checkpoint sequence cursor"));
    }
    Ok(())
}
