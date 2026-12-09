//! In-flight prefix coalescing across concurrent requests sharing an identical prompt prefix.
//!
//! When multiple agent requests arrive simultaneously with the same system prompt, tool schemas,
//! or repository context (even when their final user prompts differ), letting one leader prefill
//! and publish their longest page-aligned shared prefix first avoids redundant parallel prefill
//! compute so every follower hits the backend's prefix cache.
//!
//! Followers wait up to a bounded time budget behind an active leader and automatically fall back
//! to independent prefill if the leader stalls or takes too long, bounding P99 tail latency.
use crate::requests::RequestArena;
use infer_core::{RequestId, RequestStatus, SessionId, WaitReason};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// First domain-separation tag for the 128-bit in-flight prefix anchor fingerprint.
const FINGERPRINT_TAG_A: u64 = 0x517c_c1b7_2722_0a95;
/// Second domain-separation tag for the 128-bit in-flight prefix anchor fingerprint.
const FINGERPRINT_TAG_B: u64 = 0x9e37_79b9_7f4a_7c15;
/// Number of opening KV pages hashed into the fast-reject anchor. Two pages avoids false
/// coalescing on trivial chat headers while matching any shared system/tool prefix.
const ANCHOR_PAGES: usize = 2;
/// Upper bound on how long a follower will wait behind a stalled leader (making no prefill
/// progress) before falling back to independent prefill (4 seconds, in microseconds).
pub const DEFAULT_COALESCE_STALL_BUDGET_US: u64 = 4_000_000;
/// Hard ceiling on total follower wait behind an actively progressing leader before falling back
/// to independent prefill (60 seconds, in microseconds).
pub const MAX_COALESCE_WAIT_US: u64 = 60_000_000;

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

/// Microsecond time limits governing how long a follower may wait behind an active prefix leader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoalesceBudget {
    /// Current monotonic scheduler timestamp, in microseconds.
    pub now: u64,
    /// Maximum microseconds a leader may remain queued without advancing `prefill_done` before
    /// followers fall back to independent prefill.
    pub stall_budget: u64,
    /// Hard ceiling on total follower wait behind an active leader (including GPU step time), in
    /// microseconds.
    pub max_wait: u64,
}

/// Outcome of matching an unstarted runnable prefill candidate against active prefix flights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FollowDecision {
    /// Proceed normally (either claimed leadership or no active shared flight applies).
    Run,
    /// Resumed after waiting behind `leader` to publish `shared_tokens`.
    Resumed {
        /// Leader whose shared prefix publication released this follower.
        leader: RequestId,
        /// Elapsed microseconds this follower waited before resuming.
        waited_us: u64,
        /// Page-aligned shared prefix token count tracked during coalescing.
        shared_tokens: usize,
    },
    /// Defer behind `leader` until it publishes the shared prefix at `stop` tokens.
    Defer {
        /// Request currently prefilling the shared prefix.
        leader: RequestId,
        /// Page-aligned token boundary the leader must publish before followers resume.
        stop: usize,
    },
    /// Follower exceeded its coalescing wait budget behind `leader` and fell back to independent
    /// prefill.
    TimedOutFallback {
        /// Leader whose slow progress triggered fallback.
        leader: RequestId,
        /// Elapsed microseconds waited before fallback.
        waited_us: u64,
        /// Page-aligned shared prefix token count that could not be coalesced in time.
        shared_tokens: usize,
    },
}

#[derive(Debug, Clone, Copy)]
struct LeaderFlight {
    anchor: PrefixAnchor,
    session: Option<SessionId>,
    leader: RequestId,
    stop: usize,
    last_prefill_done: usize,
    last_observed_us: u64,
    queued_stall_us: u64,
}

#[derive(Debug, Clone, Copy)]
struct FollowerWait {
    follower: RequestId,
    leader: RequestId,
    started_us: u64,
    shared_tokens: usize,
}

/// Active leaders currently prefilling a publishable prompt prefix, plus bounded follower wait
/// budgets so slow leaders never starve tail latency.
#[derive(Debug, Default)]
pub struct PrefixFlights {
    leaders: Vec<LeaderFlight>,
    deferred: Vec<(RequestId, usize)>,
    wait_started: Vec<FollowerWait>,
    bypassed: Vec<(RequestId, RequestId)>,
    capacity: usize,
    /// Total per-tick deferrals behind an active leader.
    pub deferrals: u64,
    /// Followers that waited behind a leader and resumed once the flight completed.
    pub resumed_followers: u64,
    /// Followers that exceeded the wait budget and degraded to independent prefill.
    pub timed_out_fallbacks: u64,
}

impl PrefixFlights {
    /// Reserve bounded leader, deferral, and wait-budget tracking for at most `capacity`
    /// concurrent requests so steady-state scheduling performs zero heap reallocations.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            leaders: Vec::with_capacity(capacity),
            deferred: Vec::with_capacity(capacity),
            wait_started: Vec::with_capacity(capacity),
            bypassed: Vec::with_capacity(capacity),
            capacity,
            deferrals: 0,
            resumed_followers: 0,
            timed_out_fallbacks: 0,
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

    /// Remove any leader that is no longer actively prefilling toward its publish boundary,
    /// accumulate queued stall time only while a leader is not running on device, and drop stale
    /// follower wait/bypass markers for requests that have already begun GPU prefill.
    fn prune(&mut self, requests: &RequestArena, now_us: u64) {
        self.leaders.retain_mut(|flight| {
            requests.get(flight.leader).is_some_and(|record| {
                let dt = now_us.saturating_sub(flight.last_observed_us);
                flight.last_observed_us = now_us;
                if record.prefill_done > flight.last_prefill_done {
                    flight.last_prefill_done = record.prefill_done;
                    flight.queued_stall_us = 0;
                } else if matches!(
                    record.status,
                    RequestStatus::Running { .. } | RequestStatus::Waiting(WaitReason::BackendBusy)
                ) {
                    // Actively executing a GPU prefill step or its async output-stage commit is
                    // not queue starvation; hard `max_wait` still bounds total follower wait.
                    flight.queued_stall_us = 0;
                } else {
                    flight.queued_stall_us = flight.queued_stall_us.saturating_add(dt);
                }
                matches!(
                    record.status,
                    RequestStatus::Runnable
                        | RequestStatus::Running { .. }
                        | RequestStatus::Waiting(WaitReason::BackendBusy)
                ) && record.prefill_done < flight.stop
            })
        });
        self.wait_started.retain(|wait| {
            requests.get(wait.follower).is_some_and(|record| {
                !record.status.terminal()
                    && !matches!(record.status, RequestStatus::Running { .. })
                    && record.prefill_done == record.cached_tokens
            })
        });
        self.bypassed.retain(|(follower, leader)| {
            requests.get(*follower).is_some_and(|record| {
                record.status == RequestStatus::Runnable
                    && record.prefill_done == record.cached_tokens
            }) && self.leaders.iter().any(|flight| flight.leader == *leader)
        });
    }

    fn is_bypassed(&self, follower: RequestId, leader: RequestId) -> bool {
        self.bypassed
            .iter()
            .any(|(f, l)| *f == follower && *l == leader)
    }

    fn record_wait(
        &mut self,
        follower: RequestId,
        leader: RequestId,
        now_us: u64,
        shared_tokens: usize,
    ) -> u64 {
        if let Some(entry) = self
            .wait_started
            .iter_mut()
            .find(|wait| wait.follower == follower)
        {
            entry.leader = leader;
            entry.shared_tokens = shared_tokens;
            return entry.started_us;
        }
        if self.wait_started.len() < self.capacity {
            self.wait_started.push(FollowerWait {
                follower,
                leader,
                started_us: now_us,
                shared_tokens,
            });
        }
        now_us
    }

    fn take_wait(&mut self, follower: RequestId) -> Option<FollowerWait> {
        let index = self
            .wait_started
            .iter()
            .position(|wait| wait.follower == follower)?;
        Some(self.wait_started.swap_remove(index))
    }

    fn register_leader(
        &mut self,
        id: RequestId,
        anchor: PrefixAnchor,
        page: usize,
        now_us: u64,
        requests: &RequestArena,
    ) {
        if self.leaders.iter().any(|flight| flight.leader == id)
            || self.leaders.len() >= self.capacity
            || page == 0
        {
            return;
        }
        let Some(record) = requests.get(id) else {
            return;
        };
        let limit = (record.context.prompt.len().saturating_sub(1) / page) * page;
        let stop = record
            .prefix_stop
            .map_or(limit, |explicit| explicit.min(limit));
        if stop >= anchor.tokens && record.prefill_done < stop {
            self.leaders.push(LeaderFlight {
                anchor,
                session: record.request.session,
                leader: id,
                stop,
                last_prefill_done: record.prefill_done,
                last_observed_us: now_us,
                queued_stall_us: 0,
            });
        }
    }

    /// Return the active leader and shared page-aligned prefix length for `id` if a different
    /// non-bypassed request is already prefilling a strictly longer matching prefix and has not
    /// already been dispatched past `common` without requesting prefix publication.
    pub fn active_leader(
        &mut self,
        id: RequestId,
        anchor: PrefixAnchor,
        page: usize,
        now_us: u64,
        requests: &RequestArena,
    ) -> Option<(RequestId, usize)> {
        self.prune(requests, now_us);
        let follower = requests.get(id)?;
        let follower_session = follower.request.session;
        let mut best: Option<(RequestId, usize, bool)> = None;
        for flight in &self.leaders {
            if flight.anchor != anchor || flight.leader == id || self.is_bypassed(id, flight.leader)
            {
                continue;
            }
            let Some(leader) = requests.get(flight.leader) else {
                continue;
            };
            let common =
                longest_common_pages(&leader.context.prompt, &follower.context.prompt, page);
            let overshoots_without_publish =
                matches!(
                    leader.status,
                    RequestStatus::Running { .. } | RequestStatus::Waiting(WaitReason::BackendBusy)
                ) && leader.inflight_prefill_end.is_some_and(|end| end >= common)
                    && !leader.inflight_publish_prefix;
            if common >= anchor.tokens
                && common > follower.prefill_done
                && leader.prefill_done < common
                && !overshoots_without_publish
            {
                let same_session = follower_session.is_some() && flight.session == follower_session;
                let better = best.is_none_or(|(_, best_common, best_same)| {
                    (same_session, common) > (best_same, best_common)
                });
                if better {
                    best = Some((flight.leader, common, same_session));
                }
            }
        }
        best.map(|(leader, common, _)| (leader, common))
    }

    /// Claim leadership for `(anchor, id)` if no active leader shares its prefix, defer `id`
    /// behind the existing leader at their exact page-aligned longest common prefix, or degrade
    /// `id` to independent prefill if the leader stays queued without advancing for
    /// `budget.stall_budget` or total follower wait reaches `budget.max_wait`.
    pub fn claim_or_follow(
        &mut self,
        id: RequestId,
        anchor: PrefixAnchor,
        page: usize,
        budget: CoalesceBudget,
        requests: &RequestArena,
    ) -> FollowDecision {
        if let Some((leader, common)) = self.active_leader(id, anchor, page, budget.now, requests) {
            let started = self.record_wait(id, leader, budget.now, common);
            let waited_us = budget.now.saturating_sub(started);
            let queued_stall_us = self
                .leaders
                .iter()
                .find(|flight| flight.leader == leader)
                .map_or(waited_us, |flight| flight.queued_stall_us);
            let timed_out = (budget.stall_budget > 0 && queued_stall_us >= budget.stall_budget)
                || (budget.max_wait > 0 && waited_us >= budget.max_wait);
            if timed_out {
                let _ = self.take_wait(id);
                if self.bypassed.len() < self.capacity {
                    self.bypassed.push((id, leader));
                }
                self.timed_out_fallbacks = self.timed_out_fallbacks.saturating_add(1);
                return FollowDecision::TimedOutFallback {
                    leader,
                    waited_us,
                    shared_tokens: common,
                };
            }
            if let Some(flight) = self
                .leaders
                .iter_mut()
                .find(|flight| flight.leader == leader)
            {
                flight.stop = flight.stop.min(common);
            }
            if self.deferred.len() < self.capacity {
                self.deferred.push((id, common));
            }
            self.deferrals = self.deferrals.saturating_add(1);
            return FollowDecision::Defer {
                leader,
                stop: common,
            };
        }
        let resumed = self.take_wait(id);
        self.register_leader(id, anchor, page, budget.now, requests);
        if let Some(wait) = resumed {
            let waited_us = budget.now.saturating_sub(wait.started_us);
            self.resumed_followers = self.resumed_followers.saturating_add(1);
            return FollowDecision::Resumed {
                leader: wait.leader,
                waited_us,
                shared_tokens: wait.shared_tokens,
            };
        }
        FollowDecision::Run
    }

    /// Release any prefix flight or follower wait markers owned by `id`, returning `true` if `id`
    /// was an active leader.
    pub fn release_leader(&mut self, id: RequestId) -> bool {
        let before = self.leaders.len();
        self.leaders.retain(|flight| flight.leader != id);
        self.wait_started.retain(|wait| wait.follower != id);
        self.bypassed
            .retain(|(follower, leader)| *follower != id && *leader != id);
        self.leaders.len() < before
    }
}
