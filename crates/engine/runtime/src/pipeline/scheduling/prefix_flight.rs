//! In-flight prefix coalescing across concurrent requests sharing an identical prompt prefix.
//!
//! When multiple agent requests arrive simultaneously with the same system prompt, tool schemas,
//! or repository context (even when their final user prompts differ), letting one leader prefill
//! and publish their longest page-aligned shared prefix first avoids redundant parallel prefill
//! compute so every follower hits the backend's prefix cache.
use crate::requests::RequestArena;
use infer_core::{RequestId, RequestStatus};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// First domain-separation tag for the 128-bit in-flight prefix anchor fingerprint.
const FINGERPRINT_TAG_A: u64 = 0x517c_c1b7_2722_0a95;
/// Second domain-separation tag for the 128-bit in-flight prefix anchor fingerprint.
const FINGERPRINT_TAG_B: u64 = 0x9e37_79b9_7f4a_7c15;
/// Number of opening KV pages hashed into the fast-reject anchor. Two pages avoids false
/// coalescing on trivial chat headers while matching any shared system/tool prefix.
const ANCHOR_PAGES: usize = 2;

/// Fixed-width fingerprint of a prompt's opening pages for `O(1)` prefix-coalescing lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixAnchor {
    /// Number of opening prompt tokens hashed into this anchor (a whole multiple of page size).
    pub tokens: usize,
    fingerprint: [u64; 2],
}

impl PrefixAnchor {
    /// Compute the 128-bit anchor for the opening pages of `tokens`, returning `None` when
    /// the prompt is too short to share a publishable page-aligned prefix.
    #[must_use]
    pub fn from_prompt(tokens: &[u32], page: usize) -> Option<Self> {
        let anchor_len = page.checked_mul(ANCHOR_PAGES)?;
        // A prefix snapshot must fall strictly inside the prompt (at least one token remains).
        if anchor_len == 0 || tokens.len() <= anchor_len {
            return None;
        }
        let slice = tokens.get(..anchor_len)?;
        let mut a = DefaultHasher::new();
        FINGERPRINT_TAG_A.hash(&mut a);
        slice.hash(&mut a);
        let mut b = DefaultHasher::new();
        FINGERPRINT_TAG_B.hash(&mut b);
        slice.hash(&mut b);
        Some(Self {
            tokens: anchor_len,
            fingerprint: [a.finish(), b.finish()],
        })
    }
}

/// Longest common prefix of `a` and `b` rounded down to a whole page, strictly shorter than
/// both prompts so the leader can publish a snapshot before completing its own prompt.
#[must_use]
pub fn longest_common_pages(a: &[u32], b: &[u32], page: usize) -> usize {
    if page == 0 {
        return 0;
    }
    let limit = a.len().min(b.len()).saturating_sub(1);
    let common = a[..limit]
        .iter()
        .zip(&b[..limit])
        .take_while(|(lhs, rhs)| lhs == rhs)
        .count();
    (common / page) * page
}

/// Outcome of matching an unstarted runnable prefill candidate against active prefix flights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FollowDecision {
    /// Proceed normally (either claimed leadership or no active shared flight applies).
    Run,
    /// Defer behind `leader` until it publishes the shared prefix at `stop` tokens.
    Defer {
        /// Request currently prefilling the shared prefix.
        leader: RequestId,
        /// Page-aligned token boundary the leader must publish before followers resume.
        stop: usize,
    },
}

#[derive(Debug, Clone, Copy)]
struct LeaderFlight {
    anchor: PrefixAnchor,
    leader: RequestId,
    stop: usize,
}

/// Active leaders currently prefilling a publishable prompt prefix.
#[derive(Debug, Default)]
pub struct PrefixFlights {
    leaders: Vec<LeaderFlight>,
    deferred: Vec<(RequestId, usize)>,
    capacity: usize,
}

impl PrefixFlights {
    /// Reserve bounded leader and deferral tracking for at most `capacity` concurrent requests so
    /// steady-state scheduling performs zero heap reallocations.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            leaders: Vec::with_capacity(capacity),
            deferred: Vec::with_capacity(capacity),
            capacity,
        }
    }

    /// Clear per-tick coalescing deferrals before populating the next ready window.
    pub fn clear_deferred(&mut self) {
        self.deferred.clear();
    }

    /// Requests deferred during the current tick to wait for a leader's shared prefix publication.
    #[must_use]
    pub fn deferred(&self) -> &[(RequestId, usize)] {
        &self.deferred
    }

    /// Whether `id` was deferred behind a leader during the current tick.
    #[must_use]
    pub fn is_deferred(&self, id: RequestId) -> bool {
        self.deferred.iter().any(|(deferred, _)| *deferred == id)
    }

    /// Remove any leader that is no longer actively prefilling toward its publish boundary.
    fn prune(&mut self, requests: &RequestArena) {
        self.leaders.retain(|flight| {
            requests.get(flight.leader).is_some_and(|record| {
                matches!(
                    record.status,
                    RequestStatus::Runnable | RequestStatus::Running { .. }
                ) && record.prefill_done < flight.stop
            })
        });
    }

    /// Return the active leader and shared page-aligned prefix length for `id` if a different
    /// request is already prefilling a matching prefix.
    pub fn active_leader(
        &mut self,
        id: RequestId,
        anchor: PrefixAnchor,
        page: usize,
        requests: &RequestArena,
    ) -> Option<(RequestId, usize)> {
        self.prune(requests);
        let follower = requests.get(id)?;
        for flight in &self.leaders {
            if flight.anchor != anchor || flight.leader == id {
                continue;
            }
            let Some(leader) = requests.get(flight.leader) else {
                continue;
            };
            let common =
                longest_common_pages(&leader.context.prompt, &follower.context.prompt, page);
            if common >= anchor.tokens && leader.prefill_done < common {
                return Some((flight.leader, common));
            }
        }
        None
    }

    /// Claim leadership for `(anchor, id)` if no active leader shares its prefix, or defer `id`
    /// behind the existing leader at their exact page-aligned longest common prefix.
    pub fn claim_or_follow(
        &mut self,
        id: RequestId,
        anchor: PrefixAnchor,
        page: usize,
        requests: &RequestArena,
    ) -> FollowDecision {
        if let Some((leader, common)) = self.active_leader(id, anchor, page, requests) {
            if let Some(flight) = self
                .leaders
                .iter_mut()
                .find(|flight| flight.leader == leader)
            {
                flight.stop = flight.stop.min(common);
            }
            self.deferred.push((id, common));
            return FollowDecision::Defer {
                leader,
                stop: common,
            };
        }
        if self.leaders.iter().any(|flight| flight.leader == id) {
            return FollowDecision::Run;
        }
        if self.leaders.len() < self.capacity
            && let Some(record) = requests.get(id)
            && page > 0
        {
            let limit = (record.context.prompt.len().saturating_sub(1) / page) * page;
            let stop = record
                .prefix_stop
                .map_or(limit, |explicit| explicit.min(limit));
            if stop >= anchor.tokens && record.prefill_done < stop {
                self.leaders.push(LeaderFlight {
                    anchor,
                    leader: id,
                    stop,
                });
            }
        }
        FollowDecision::Run
    }

    /// Release any prefix flight owned by `id`, returning `true` if `id` was an active leader.
    pub fn release_leader(&mut self, id: RequestId) -> bool {
        let before = self.leaders.len();
        self.leaders.retain(|flight| flight.leader != id);
        self.leaders.len() < before
    }
}
