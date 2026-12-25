//! Prefix responsibilities.
use super::{PrefixKey, SequenceStates};
use infer_core::{Error, Result, StageId, StateId, StatePageId};

impl SequenceStates {
    /// Cache only fully committed pages; a mutable partial tail is never shared.
    ///
    /// # Errors
    /// Returns an invalid-input error for partial or uncommitted token blocks, or an invariant error for invalid page ownership.
    pub fn cache_prefix(&mut self, id: StateId, key: PrefixKey) -> Result<()> {
        let state = self.get(id)?;
        if key.tokens.is_empty()
            || !key.tokens.len().is_multiple_of(self.block_size)
            || key.tokens.len() > state.committed_tokens
        {
            return Err(Error::invalid("prefix must contain committed full pages"));
        }
        if self.prefixes.iter().any(|(k, _)| k == &key) {
            return Ok(());
        }
        let pages = state.pages[..key.tokens.len() / self.block_size].to_vec();
        self.validate_sealable_pages(&pages)?;
        self.seal_and_retain_pages(&pages)?;
        self.prefixes.push((key, pages));
        Ok(())
    }
    /// Atomically cache full committed prefix pages across multiple stages under one key.
    ///
    /// # Errors
    /// Rejects empty stage lists, uncommitted or partial blocks, or missing/overflowing pages
    /// without mutating existing prefix entries or page reference counts.
    pub fn cache_pipeline_prefix(
        &mut self,
        key: PrefixKey,
        entries: &[(StageId, StateId, usize)],
    ) -> Result<()> {
        if entries.is_empty()
            || key.tokens.is_empty()
            || !key.tokens.len().is_multiple_of(self.block_size)
        {
            return Err(Error::invalid(
                "pipeline prefix must contain committed full pages",
            ));
        }
        if self.prefixes.iter().any(|(k, _)| k == &key)
            || self.pipeline_prefixes.iter().any(|(k, _)| k == &key)
        {
            return Ok(());
        }
        let mut primary_pages = None;
        let mut secondary = Vec::new();
        for &(stage, state_id, tokens) in entries {
            let state = self.get(state_id)?;
            if state.stage != stage
                || tokens == 0
                || !tokens.is_multiple_of(self.block_size)
                || tokens > state.committed_tokens
                || state.carried_bytes > 0
            {
                return Err(Error::invalid(
                    "pipeline prefix stage does not match committed full pages",
                ));
            }
            let pages = state.pages[..tokens / self.block_size].to_vec();
            self.validate_sealable_pages(&pages)?;
            if stage == StageId::ONE {
                if tokens != key.tokens.len() {
                    return Err(Error::invalid(
                        "primary pipeline prefix length disagrees with key",
                    ));
                }
                primary_pages = Some(pages);
            } else {
                secondary.push((stage, pages));
            }
        }
        let primary = primary_pages
            .ok_or_else(|| Error::invalid("pipeline prefix requires stage 1 entry"))?;
        self.seal_and_retain_pages(&primary)?;
        for (_, pages) in &secondary {
            self.seal_and_retain_pages(pages)?;
        }
        self.prefixes.push((key.clone(), primary));
        if !secondary.is_empty() {
            self.pipeline_prefixes.push((key, secondary));
        }
        Ok(())
    }
    fn validate_sealable_pages(&self, pages: &[StatePageId]) -> Result<()> {
        for page in pages {
            let p = self
                .pages
                .get(page)
                .ok_or_else(|| Error::invariant("prefix page missing"))?;
            if p.references == usize::MAX {
                return Err(Error::invariant("page reference overflow"));
            }
        }
        Ok(())
    }
    fn seal_and_retain_pages(&mut self, pages: &[StatePageId]) -> Result<()> {
        for page in pages {
            let p = self
                .pages
                .get_mut(page)
                .ok_or_else(|| Error::invariant("owned page disappeared"))?;
            p.references += 1;
            p.sealed = true;
        }
        Ok(())
    }
    /// Evict a prefix entry and atomically unreference all associated stage pages.
    pub fn evict_prefix(&mut self, key: &PrefixKey) -> bool {
        let primary = self
            .prefixes
            .iter()
            .position(|(k, _)| k == key)
            .map(|index| {
                let (_, pages) = self.prefixes.remove(index);
                self.unreference(&pages);
            });
        let pipeline = self
            .pipeline_prefixes
            .iter()
            .position(|(k, _)| k == key)
            .map(|index| {
                let (_, stages) = self.pipeline_prefixes.remove(index);
                for (_, pages) in stages {
                    self.unreference(&pages);
                }
            });
        primary.is_some() || pipeline.is_some()
    }
}
