//! Page-backed adapter for the common prefix publication/reuse lifecycle.
use super::{COALESCE_PIN_CAPACITY, KvPages, KvPrefix};
use crate::{
    blocks::BlockPool,
    cache::{PrefixReuse, PrefixSnapshot},
};
use infer_core::{Error, Result, SessionId};

struct PageReuse<'a, F> {
    pool: &'a mut BlockPool,
    compatible: F,
}
impl<P: KvPrefix, F: Fn(&P) -> bool> PrefixReuse<P> for PageReuse<'_, F> {
    type Output = P;
    type Error = Error;
    fn compatible(&self, _: &[u32], prefix: &P) -> bool {
        (self.compatible)(prefix)
    }
    fn reuse(&mut self, _: &[u32], prefix: &P) -> Result<P> {
        let acquired = prefix.clone();
        self.pool.retain(acquired.blocks())?;
        Ok(acquired)
    }
}
impl<P: KvPrefix> KvPages<P> {
    /// Acquire only snapshots compatible with the consumer's recurrent/readout layout.
    /// # Errors
    /// Returns stale-lease or reference overflow errors.
    pub fn attach_prefix_where(
        &mut self,
        tokens: &[u32],
        maximum: usize,
        compatible: impl Fn(&P) -> bool,
    ) -> Result<Option<P>> {
        let attached = self.prefixes.reuse(
            tokens,
            maximum,
            &mut PageReuse {
                pool: &mut self.pool,
                compatible,
            },
        )?;
        if let Some(prefix) = &attached
            && !self.coalesce_pins.is_empty()
            && let Some(pos) = self
                .coalesce_pins
                .iter()
                .position(|pinned| pinned.as_slice() == prefix.tokens())
            && let Some(released) = self.coalesce_pins.remove(pos)
        {
            self.prefixes.unpin(&released);
        }
        Ok(attached)
    }
    /// Acquire active ownership before returning a cached prefix to a sequence.
    /// # Errors
    /// Returns stale-cache or reference overflow errors; a miss returns None.
    pub fn attach_prefix(&mut self, tokens: &[u32], maximum: usize) -> Result<Option<P>> {
        self.attach_prefix_where(tokens, maximum, |_| true)
    }
    /// Publish a completed device snapshot and acquire its cache page references atomically.
    /// # Errors
    /// Returns invalid-prefix or ownership errors. A prefix exceeding the cache budget is declined.
    pub fn publish_prefix(&mut self, prefix: P) -> Result<bool> {
        self.publish_prefix_for_session(prefix, None)
    }
    /// Publish a completed device snapshot tagged with an optional workspace `session`, retiring
    /// superseded shorter turns of the same session and releasing their physical page leases.
    /// # Errors
    /// Returns invalid-prefix or ownership errors. A prefix exceeding the cache budget is declined.
    pub fn publish_prefix_for_session(
        &mut self,
        prefix: P,
        session: Option<SessionId>,
    ) -> Result<bool> {
        let tokens = prefix.tokens();
        if tokens.is_empty()
            || !tokens.len().is_multiple_of(self.config.block_size)
            || prefix.blocks().len() != tokens.len() / self.config.block_size
        {
            return Err(Error::invalid(
                "KV prefix must own exactly its complete pages",
            ));
        }
        if !self.prefixes.can_publish(tokens, prefix.bytes())? {
            return Ok(false);
        }
        if session.is_some() {
            self.release_superseded_pins(tokens);
        }
        let tokens = tokens.to_vec();
        let bytes = prefix.bytes();
        let leases = prefix.blocks().to_vec();
        self.pool.retain(&leases)?;
        let removed = match self.prefixes.publish_for_session(
            PrefixSnapshot {
                tokens,
                value: prefix,
                bytes,
            },
            session,
        ) {
            Ok(removed) => removed,
            Err(error) => {
                self.pool.release(&leases)?;
                return Err(error);
            }
        };
        for entry in removed {
            self.pool.release(entry.blocks())?;
        }
        Ok(true)
    }
    /// Publish a freshly coalesced prefix and protect it with a bounded follower-attach pin that
    /// automatically releases on first attachment or FIFO ring displacement.
    /// # Errors
    /// Returns invalid-prefix or ownership errors. A prefix exceeding the cache budget is declined.
    pub fn publish_pinned_prefix(&mut self, prefix: P) -> Result<bool> {
        self.publish_pinned_prefix_for_session(prefix, None)
    }
    /// Publish a freshly coalesced prefix tagged with an optional workspace `session` and bounded
    /// follower-attach pin protection.
    /// # Errors
    /// Returns invalid-prefix or ownership errors. A prefix exceeding the cache budget is declined.
    pub fn publish_pinned_prefix_for_session(
        &mut self,
        prefix: P,
        session: Option<SessionId>,
    ) -> Result<bool> {
        if session.is_some() {
            self.release_superseded_pins(prefix.tokens());
        }
        let already_pinned = self
            .coalesce_pins
            .iter()
            .any(|pinned| pinned.as_slice() == prefix.tokens());
        if !already_pinned
            && self.coalesce_pins.len() >= COALESCE_PIN_CAPACITY
            && let Some(oldest) = self.coalesce_pins.pop_front()
        {
            self.prefixes.unpin(&oldest);
        }
        let tokens = if already_pinned {
            None
        } else {
            Some(prefix.tokens().to_vec())
        };
        let published = self.publish_prefix_for_session(prefix, session)?;
        if published
            && let Some(tokens) = tokens
            && self.prefixes.pin(&tokens)
        {
            self.coalesce_pins.push_back(tokens);
        }
        Ok(published)
    }
    /// Retire every unpinned cached prefix belonging to `session` and release their physical page
    /// references.
    /// # Errors
    /// Returns stale-lease or reference underflow errors if page ownership is inconsistent.
    pub fn invalidate_session(&mut self, session: SessionId) -> Result<usize> {
        let removed = self.prefixes.invalidate_session(session);
        let mut count = 0_usize;
        for entry in removed {
            self.pool.release(entry.blocks())?;
            count = count.saturating_add(1);
        }
        Ok(count)
    }
    fn release_superseded_pins(&mut self, new_tokens: &[u32]) {
        let mut idx = 0;
        while idx < self.coalesce_pins.len() {
            let is_strict_prefix = self.coalesce_pins[idx].len() < new_tokens.len()
                && new_tokens.starts_with(&self.coalesce_pins[idx]);
            if is_strict_prefix && let Some(released) = self.coalesce_pins.remove(idx) {
                self.prefixes.unpin(&released);
            } else {
                idx += 1;
            }
        }
    }
    /// Forget the cached prefix of exactly `tokens` and return the pages only it held.
    /// # Errors
    /// Returns stale-lease or reference underflow errors if page ownership is inconsistent.
    pub fn drop_prefix(&mut self, tokens: &[u32]) -> Result<()> {
        self.retain_prefixes(|cached| cached != tokens)
    }
    /// Forget every cached prefix `keep` refuses and return the pages only those held.
    /// # Errors
    /// Returns stale-lease or reference underflow errors if page ownership is inconsistent.
    pub fn retain_prefixes(&mut self, keep: impl Fn(&[u32]) -> bool) -> Result<()> {
        // Prefixes of one conversation share pages, and a release names each page once.
        let mut dropped = Vec::new();
        let _ = self.prefixes.retain_entries(|cached, prefix| {
            let kept = keep(cached);
            if !kept {
                dropped.push(prefix.blocks().to_vec());
            }
            kept
        });
        self.coalesce_pins.retain(|pinned| keep(pinned));
        dropped
            .iter()
            .try_for_each(|blocks| self.pool.release(blocks))
    }
    /// Pin an exact cached prefix so cold eviction skips it.
    pub fn pin_prefix(&mut self, tokens: &[u32]) -> bool {
        self.prefixes.pin(tokens)
    }
    /// Release one explicit pin on an exact cached prefix.
    pub fn unpin_prefix(&mut self, tokens: &[u32]) -> bool {
        self.prefixes.unpin(tokens)
    }
}
