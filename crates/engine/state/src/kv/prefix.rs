//! Page-backed adapter for the common prefix publication/reuse lifecycle.
use super::{COALESCE_PIN_CAPACITY, KvPages, KvPrefix};
use crate::{
    blocks::BlockPool,
    cache::{PrefixReuse, PrefixSnapshot},
};
use infer_core::{Error, Result};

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
        let tokens = tokens.to_vec();
        let bytes = prefix.bytes();
        let leases = prefix.blocks().to_vec();
        self.pool.retain(&leases)?;
        let removed = match self.prefixes.publish(PrefixSnapshot {
            tokens,
            value: prefix,
            bytes,
        }) {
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
        let published = self.publish_prefix(prefix)?;
        if published
            && let Some(tokens) = tokens
            && self.prefixes.pin(&tokens)
        {
            self.coalesce_pins.push_back(tokens);
        }
        Ok(published)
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

#[cfg(test)]
mod tests;
