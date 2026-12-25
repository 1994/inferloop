//! How a draft shares the target's slot pool.

/// How a loaded draft runs beside the target's slot pool, which decides the pool policy that
/// differs by draft. A new draft picks one of these instead of adding executor branches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftPooling {
    /// No draft, or one whose proposals ride inside each sequence's own target timeline.
    Separate,
    /// One pooled proposal graph drafts for every slot at once.
    Pooled,
}

/// Fewest sequences a slot pool shared by several of them must hold.
const SHARED_POOL_WIDTH: usize = 2;

impl DraftPooling {
    /// The estimated useful concurrency that limits the slot pool's width. A pooled proposal
    /// sizes its pool by memory alone, so the estimate bounds nothing and is not reported.
    #[must_use]
    pub const fn pool_roofline(self, roofline: Option<usize>) -> Option<usize> {
        match self {
            Self::Separate => roofline,
            Self::Pooled => None,
        }
    }

    /// Whether this draft only runs on a slot pool, so a request it cannot fund fails instead of
    /// running privately.
    #[must_use]
    pub const fn requires_pool(self) -> bool {
        matches!(self, Self::Pooled)
    }

    /// The narrowest pool worth funding for at most `states` resident sequences. A pool of one
    /// slot would silently serialize sequences that each have a private program otherwise.
    #[must_use]
    pub const fn minimum_pool_width(self, states: usize) -> usize {
        match self {
            Self::Separate if states > 1 => SHARED_POOL_WIDTH,
            Self::Separate | Self::Pooled => 1,
        }
    }

    /// Whether a plan of at most `states` resident sequences is complete without a slot pool. A
    /// pool of one slot serves a single sequence faster than its private program, but one that
    /// memory cannot fund leaves nothing unserved.
    #[must_use]
    pub const fn completes_privately(self, states: usize, roofline: Option<usize>) -> bool {
        !self.requires_pool() && (states <= 1 || matches!(roofline, Some(1)))
    }

    /// Whether concurrent prompts may share one multi-sequence prompt graph. A pooled proposal
    /// follows each prompt through that prompt's own graph and its feature rows.
    #[must_use]
    pub const fn prompt_burst(self) -> bool {
        matches!(self, Self::Separate)
    }
}
