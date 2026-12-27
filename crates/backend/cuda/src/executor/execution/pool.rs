//! Slot-pool funding, planning, capture, and home-program construction.
use super::super::profiling::{self, CaptureDisposition, CaptureOutcome};
use super::super::{CudaExecutor, Home, Worker, prefix};
use crate::constants::{MAX_POOL_SLOTS, MIB, WIDER_PREFILL_LANES};
use crate::device::ColdPath;
use crate::loading::{LoadedModel, PooledServingQuote};
use crate::resident::slot_batch::SlotPool;
use infer_core::{Error, ErrorCode, Result};
use infer_ir::OutputReadout;
use infer_speculation::DraftPooling;

/// Bound capture/replan work while adapting tensor quotes to observed driver storage.
/// Spacing of automatic pool widths; at most this many lanes minus one go unused.
const POOL_WIDTH_STEP: usize = 4;
const POOL_CAPTURE_ATTEMPTS: usize = 5;
/// Whole contexts a pool may page however few slots it has: pages no slot holds keep the
/// prefixes of earlier requests, which one client returning to several conversations needs too.
const CACHED_CONTEXTS: usize = 8;

/// All storage needed before publishing a load-time pooled serving geometry.
pub(in crate::executor) struct PoolPlan {
    pub(in crate::executor) quote: PooledServingQuote,
    pub(in crate::executor) memory_bound: usize,
}

/// The widest pool of at most `maximum` slots of `capacity` tokens that `envelope` funds.
pub(in crate::executor) fn widest_funded(
    loaded: &LoadedModel,
    pooling: DraftPooling,
    (capacity, maximum): (usize, usize),
    envelope: u64,
    request_tokens: usize,
) -> Result<Option<PoolPlan>> {
    let configured = loaded.pooled_prompt_width();
    // Preserve wide-prompt throughput: at most one halving, and never cross the
    // established 1024-row worker floor. Deeper shrinking saves memory but adds replays.
    let minimum_prompt = (configured / 2).max(WIDER_PREFILL_LANES).min(configured);
    // Funded widths snap to a ladder: free memory differs between the tuning worker and the
    // server, and every distinct width is a distinct set of measured shapes. Below one step
    // and at the requested maximum the exact width is kept.
    let ladder = move |width: &usize| {
        *width == maximum || *width < POOL_WIDTH_STEP || width.is_multiple_of(POOL_WIDTH_STEP)
    };
    let minimum = pooling.minimum_pool_width(maximum);
    for width in (minimum..=maximum).rev().filter(ladder) {
        let mut prompt_width = configured;
        loop {
            if let Some(quote) = loaded.funded_pooled_serving(
                width,
                capacity,
                paged_tokens(width, capacity),
                request_tokens,
                prompt_width,
                envelope,
            )? {
                return Ok(Some(PoolPlan {
                    quote,
                    memory_bound: width,
                }));
            }
            if prompt_width <= minimum_prompt {
                break;
            }
            prompt_width = (prompt_width / 2).max(minimum_prompt);
        }
    }
    Ok(None)
}

/// Most KV positions a pool of `width` slots of `capacity` tokens shares, memory permitting.
fn paged_tokens(width: usize, capacity: usize) -> usize {
    width.max(CACHED_CONTEXTS).saturating_mul(capacity)
}

/// Plan only for requests that fit a slot of at most `limit` positions and request its logits
/// readout. The bucket rounds up to a power of two but never past `limit`.
pub(in crate::executor) fn candidate_pool_capacity(
    states: impl Iterator<Item = (usize, OutputReadout)>,
    limit: usize,
) -> Option<usize> {
    let (count, capacity) = states
        .filter(|&(capacity, readout)| readout == OutputReadout::Logits && capacity <= limit)
        .fold((0, 1), |(count, maximum), (capacity, _)| {
            (count + 1, maximum.max(capacity))
        });
    (count >= 2).then(|| capacity.next_power_of_two().min(limit))
}

// Private programs keep their reservation and shared prompt scratch while a lazy
// pool is constructed. Only an empty backend can spend the scratch reservation
// on the pool's worker; physically reclaimable allocator storage is capped above.
pub(in crate::executor) fn pooled_envelope(
    physical: u64,
    budget: u64,
    active: u64,
    scratch: u64,
) -> u64 {
    let credit = if active == 0 { scratch } else { 0 };
    physical.min(budget.saturating_sub(active).saturating_add(credit))
}

/// Cover observed unquoted storage and one physical KV allocation quantum.
///
/// `allocated` is always measured against the frozen pre-pool baseline, so
/// `unquoted = allocated - quoted` already includes all unquoted graph/driver storage.
/// Subtracting `unquoted` from `envelope` (rather than from `funding`) prevents
/// double-subtracting that overhead across retries, while requiring at least one
/// overshoot/quantum reduction from `funding` guarantees monotonic termination.
pub(in crate::executor) fn pool_retry_budget(
    envelope: u64,
    funding: u64,
    quoted: u64,
    allocated: u64,
    kv_block: u64,
) -> u64 {
    let unquoted = allocated.saturating_sub(quoted);
    let overshoot = allocated.saturating_sub(envelope);
    let quantum = kv_block.max(1);
    let by_envelope = envelope.saturating_sub(unquoted);
    let by_progress = funding.saturating_sub(overshoot.max(quantum));
    by_envelope.min(by_progress)
}

impl CudaExecutor {
    /// Reserve a device-derived slice of `funding` for unpaged recurrent/draft prefix snapshots
    /// when a memory budget is active, halving the reserve down to one snapshot footprint so pool
    /// `width` and `prompt_width` are preserved.
    pub(in crate::executor) fn pool_funding_with_prefix_reserve(
        &self,
        capacity: usize,
        maximum: usize,
        funding: u64,
        request_tokens: usize,
    ) -> u64 {
        if self.loaded.memory_budget().is_none() {
            return funding;
        }
        let Ok(snapshot_bytes) = self
            .loaded
            .unpaged_prefix_snapshot_bytes(prefix::PREFIX_GRANULARITY)
        else {
            return funding;
        };
        let target_reserve = self
            .loaded
            .profile()
            .unpaged_prefix_reserve_bytes(funding, snapshot_bytes);
        if target_reserve == 0 || target_reserve >= funding {
            return funding;
        }
        let Ok(Some(full_plan)) = self.pooled_plan_for(capacity, maximum, funding, request_tokens)
        else {
            return funding;
        };
        let floor = snapshot_bytes.min(target_reserve);
        let mut reserve = target_reserve;
        while reserve > 0 {
            let reduced = funding.saturating_sub(reserve);
            if let Ok(Some(reserved_plan)) =
                self.pooled_plan_for(capacity, maximum, reduced, request_tokens)
                && reserved_plan.quote.width == full_plan.quote.width
                && reserved_plan.quote.prompt_width == full_plan.quote.prompt_width
            {
                return reduced;
            }
            if reserve <= floor {
                break;
            }
            reserve = (reserve / 2).max(floor);
        }
        funding
    }

    /// Capture during admission only when two live requests can use pooled decode.
    /// Temporary funding failures remain retryable after reservation accounting changes.
    /// With a draft loaded the pool captures the pooled speculation graph instead: every
    /// sequence speculates from its first decode step, so a decode-only pool would sit
    /// unused while squeezing admission memory.
    pub(in crate::executor) fn ensure_slot_pool(&mut self) {
        if self.slots.is_some() || self.slots_disabled {
            return;
        }
        // Size shared KV storage from admitted requests, not the maximum context.
        // Long contexts outside this pool retain their private execution graph.
        let Some(capacity) = candidate_pool_capacity(
            self.states
                .values()
                .filter(|state| !state.poisoned)
                .map(|state| (state.record.capacity, state.record.readout)),
            self.slot_capacity(),
        ) else {
            return;
        };
        // Reserve the configured capture bucket, not the transient number of arrivals seen on
        // this tick. Otherwise a two-request first tick fixes the pool at two slots forever.
        let active = match self.active_budget() {
            Ok(bytes) => bytes,
            Err(error) => {
                self.pool_failure_reason = Some(error.to_string());
                return;
            }
        };
        if self.deferred_pool_plan == Some((capacity, active)) {
            return;
        }
        let request_tokens = self
            .states
            .values()
            .filter(|state| {
                !state.poisoned
                    && state.record.readout == OutputReadout::Logits
                    && state.record.capacity <= capacity
            })
            .map(|state| state.record.capacity)
            .max()
            .unwrap_or(capacity);
        self.warm_slot_pool_for(capacity, request_tokens);
        let Some(pool) = self.slots.as_ref() else {
            // A live private request can temporarily consume the worker's budget.
            // Retry after reservation accounting changes, rather than on every decode
            // or disabling batching for the rest of a continuously busy server.
            self.deferred_pool_plan = Some((capacity, active));
            tracing::warn!(
                target: "infer::executor",
                capacity,
                last_failure = %self.pool_failure_reason.as_deref().unwrap_or("unknown"),
                "CUDA slot pool deferred; retaining private execution"
            );
            return;
        };
        for state in self.states.values_mut() {
            if pool.admits(state.record.capacity)
                && state.speculation.is_some()
                && state.record.readout == OutputReadout::Logits
            {
                state.program.discard_verification();
            }
        }
        if self
            .loaded
            .device()
            .reclaim_barrier(ColdPath::legacy_step_boundary())
            .is_err()
        {
            self.slots_disabled = true;
            self.clear_unbound_pool();
            tracing::warn!(
                target: "infer::executor",
                "CUDA slot pool disabled; reclaiming cached prefixes failed"
            );
        }
    }

    /// Positions one slot can address, capped by `--max-model-len`. Capacity costs only
    /// block-table entries; KV pages are leased by actual length, so no request is too long to pool.
    pub(in crate::executor) const fn slot_capacity(&self) -> usize {
        self.loaded.slot_capacity()
    }

    /// Capture the decode slot pool at load time so the first concurrent requests batch
    /// immediately — and so admission can price pooled sequences against a pool that
    /// actually exists, instead of charging every early request for a private
    /// verification graph the pool would discard on its first step.
    /// Failure leaves the lazy first-step path in charge.
    pub(in crate::executor) fn warm_slot_pool_for(
        &mut self,
        capacity: usize,
        request_tokens: usize,
    ) {
        let maximum = self.maximum_states.min(MAX_POOL_SLOTS);
        let (envelope, baseline) = match self.pool_funding() {
            Ok(budget) => budget,
            Err(error) => {
                self.pool_failure_reason = Some(error.to_string());
                return;
            }
        };
        let mut funding =
            self.pool_funding_with_prefix_reserve(capacity, maximum, envelope, request_tokens);
        // Capture can materialize driver/graph storage absent from tensor quotes.
        // Retry against a smaller quote, never against a larger serving envelope.
        for attempt in 0..POOL_CAPTURE_ATTEMPTS {
            let selected = self.pooled_plan_for(capacity, maximum, funding, request_tokens);
            let plan = match selected {
                Ok(Some(plan)) => plan,
                Ok(None) => {
                    if attempt == 0 {
                        self.pool_envelope = self.pool_envelope.min(envelope);
                    }
                    self.reject_pool_quote(
                        capacity,
                        format!("joint pool quote exceeds {funding} bytes"),
                    );
                    return;
                }
                Err(error) => {
                    self.reject_pool_quote(capacity, error.to_string());
                    return;
                }
            };
            let quoted_bytes = plan.quote.total_bytes;
            // Keep the original baseline across retries: failed captures can leave
            // driver modules resident even after their tensor owners are reclaimed.
            let allocated = self
                .capture_pool_plan(attempt, capacity, (baseline, envelope), &plan)
                .and_then(|()| self.allocatable().map(|free| baseline.saturating_sub(free)));
            if let Ok(allocated_bytes) = allocated
                && allocated_bytes <= envelope
            {
                self.accept_pool_plan(attempt, capacity, &plan, (allocated_bytes, envelope));
                return;
            }
            let Some((allocated_bytes, next_funding)) =
                self.reject_pool_capture(attempt, allocated, quoted_bytes, envelope, funding)
            else {
                self.pool_envelope = self.pool_envelope.min(envelope);
                self.slots_disabled = true;
                return;
            };
            funding = next_funding;
            tracing::warn!(target: "infer::executor", attempt, width = plan.quote.width,
                kv_tokens = plan.quote.kv_tokens, quoted_bytes,
                unquoted_bytes = allocated_bytes.saturating_sub(quoted_bytes),
                allocated_bytes, envelope_bytes = envelope, next_quote_budget = funding,
                "pooled CUDA capture exceeded budget; replanning before publication");
        }
        self.pool_envelope = self.pool_envelope.min(envelope);
        self.slots_disabled = true;
    }

    /// Publish an accepted slot pool plan and clamp hot prefix budget to remaining headroom.
    fn accept_pool_plan(
        &mut self,
        attempt: usize,
        capacity: usize,
        plan: &PoolPlan,
        (allocated_bytes, envelope): (u64, u64),
    ) {
        let quoted_bytes = plan.quote.total_bytes;
        profiling::capture_outcome(
            self.profile_output(),
            &CaptureOutcome {
                attempt,
                outcome: CaptureDisposition::Accepted,
                quoted: quoted_bytes,
                allocated: Some(allocated_bytes),
                envelope,
                next_funding: None,
                error: None,
            },
        );
        self.memory_bound = plan.memory_bound;
        self.pool_quote = Some(plan.quote);
        self.pool_envelope = envelope;
        self.pool_retry = None;
        self.deferred_pool_plan = None;
        self.slots_disabled = false;
        self.pool_failure_reason = None;
        let _ = self.sync_ledger_cold();
        if let Err(error) = self.sync_prefix_hot_budget() {
            tracing::warn!(target: "infer::executor", %error, "prefix hot budget sync after pool capture failed");
        }
        self.log_pool_memory();
        tracing::info!(target: "infer::executor",
            width = self.slots.as_ref().map_or(0, SlotPool::width),
            capacity, quoted_bytes, allocated_bytes, envelope_bytes = envelope,
            "CUDA slot pool captured within serving envelope");
    }

    /// Record and report why no slot pool was quoted at this attempt.
    fn reject_pool_quote(&mut self, capacity: usize, reason: String) {
        tracing::warn!(target: "infer::executor", capacity, %reason,
            requires_pool = self.draft_pooling().requires_pool(), "CUDA slot pool not quoted");
        self.pool_failure_reason = Some(reason);
    }

    fn reject_pool_capture(
        &mut self,
        attempt: usize,
        allocated: Result<u64>,
        quoted_bytes: u64,
        envelope: u64,
        funding: u64,
    ) -> Option<(u64, u64)> {
        self.pool_failure_reason = Some(match &allocated {
            Ok(bytes) => format!("pooled capture used {bytes} of {envelope} bytes"),
            Err(error) => error.to_string(),
        });
        self.clear_unbound_pool();
        if let Err(error) = self
            .loaded
            .device()
            .reclaim_barrier(ColdPath::legacy_step_boundary())
        {
            let message = error.to_string();
            profiling::capture_outcome(
                self.profile_output(),
                &CaptureOutcome {
                    attempt,
                    outcome: CaptureDisposition::Rejected,
                    quoted: quoted_bytes,
                    allocated: allocated.ok(),
                    envelope,
                    next_funding: None,
                    error: Some(&message),
                },
            );
            self.pool_failure_reason = Some(message);
            return None;
        }
        let Ok(allocated_bytes) = allocated else {
            tracing::warn!(target: "infer::executor", attempt,
                reason = self.pool_failure_reason.as_deref().unwrap_or("unknown"),
                "pooled CUDA capture failed; decoding serially");
            profiling::capture_outcome(
                self.profile_output(),
                &CaptureOutcome {
                    attempt,
                    outcome: CaptureDisposition::Rejected,
                    quoted: quoted_bytes,
                    allocated: None,
                    envelope,
                    next_funding: None,
                    error: self.pool_failure_reason.as_deref(),
                },
            );
            return None;
        };
        let next = pool_retry_budget(
            envelope,
            funding,
            quoted_bytes,
            allocated_bytes,
            self.kv_block_bytes,
        )
        .min(self.physical_available().unwrap_or(0));
        profiling::capture_outcome(
            self.profile_output(),
            &CaptureOutcome {
                attempt,
                outcome: CaptureDisposition::Rejected,
                quoted: quoted_bytes,
                allocated: Some(allocated_bytes),
                envelope,
                next_funding: Some(next),
                error: None,
            },
        );
        Some((allocated_bytes, next))
    }

    /// Construct unpublished owners and measure their complete allocation.
    fn capture_pool_plan(
        &mut self,
        attempt: usize,
        capacity: usize,
        (baseline, envelope): (u64, u64),
        plan: &PoolPlan,
    ) -> Result<()> {
        let quote = plan.quote;
        let planned_width = quote.width;
        let prompt_width = quote.prompt_width;
        let kv_tokens = quote.kv_tokens;
        let quoted_bytes = quote.total_bytes;
        profiling::plan(self.profile_output(), attempt, envelope, &quote);
        tracing::info!(target: "infer::executor", planned_width, prompt_width, quoted_bytes,
            capacity, kv_tokens, "planned pooled CUDA serving storage");
        profiling::memory(
            self.profile_output(),
            attempt,
            "before_pool",
            planned_width,
            self.loaded.device(),
        );
        let pool = self.create_slot_pool(capacity, planned_width, kv_tokens)?;
        let width = pool.width();
        profiling::memory(
            self.profile_output(),
            attempt,
            "target_pool",
            width,
            self.loaded.device(),
        );
        let head = if self.drafter.wants_pool() {
            self.prepare_draft_pool(width, capacity, Some(kv_tokens))
        } else {
            None
        };
        profiling::memory(
            self.profile_output(),
            attempt,
            "draft_pool",
            width,
            self.loaded.device(),
        );
        let pool = self.slots.insert(pool);
        self.drafter.attach(self.loaded.device(), pool, head)?;
        self.build_homes(attempt, capacity, prompt_width);
        self.build_ragged(baseline, envelope);
        profiling::memory(
            self.profile_output(),
            attempt,
            "homes",
            width,
            self.loaded.device(),
        );
        if self.worker.is_none()
            || !self.drafter.attached()
            || self.homes.iter().any(Option::is_none)
        {
            let reason = self.pool_failure_reason.take();
            return Err(Error::new(
                ErrorCode::Capacity,
                format!(
                    "incomplete pooled CUDA serving capture: {}",
                    reason
                        .as_deref()
                        .unwrap_or("a slot has no resident program")
                ),
            ));
        }
        Ok(())
    }

    /// Only construction calls this: no live sequence has leased these new homes.
    fn clear_unbound_pool(&mut self) {
        self.pool_quote = None;
        self.ragged = None;
        self.worker = None;
        self.homes.clear();
        self.drafter.detach();
        drop(self.slots.take());
        if let Err(error) = self.loaded.reclaim_idle_prompt_scratch() {
            tracing::warn!(target: "infer::executor", %error, "idle prompt scratch reclaim failed");
        }
    }

    pub(in crate::executor) const fn draft_pooling(&self) -> DraftPooling {
        self.drafter.pooling()
    }

    /// Quote all resources before capturing; retain the largest prompt rung at a width.
    pub(in crate::executor) fn pooled_plan_for(
        &self,
        capacity: usize,
        maximum: usize,
        envelope: u64,
        request_tokens: usize,
    ) -> Result<Option<PoolPlan>> {
        let Some(plan) = self.memory_plan(capacity, maximum, envelope, request_tokens)? else {
            return Ok(None);
        };
        let selected = self
            .draft_pooling()
            .pool_roofline(self.roofline_bound)
            .unwrap_or(maximum)
            .min(plan.quote.width);
        if selected == plan.quote.width {
            return Ok(Some(plan));
        }
        let Some(mut narrower) = self.memory_plan(capacity, selected, envelope, request_tokens)?
        else {
            return Ok(None);
        };
        narrower.memory_bound = plan.memory_bound;
        Ok(Some(narrower))
    }

    fn memory_plan(
        &self,
        capacity: usize,
        maximum: usize,
        envelope: u64,
        request_tokens: usize,
    ) -> Result<Option<PoolPlan>> {
        widest_funded(
            &self.loaded,
            self.draft_pooling(),
            (capacity, maximum),
            envelope,
            request_tokens,
        )
    }

    /// Capture each slot's resident target and draft programs. A slot without them still
    /// serves sequences that bind a private program's state, so failures only log.
    fn build_homes(&mut self, attempt: usize, capacity: usize, prompt_width: usize) {
        self.worker = None;
        self.homes.clear();
        let Some(pool) = self.slots.as_ref() else {
            return;
        };
        let draft_pool = self.drafter.pool();
        let single_slot_alias =
            pool.width() == 1 && draft_pool.is_none_or(|draft| draft.width() == 1);
        // The worker validates and pads the capacity the pool was built for, not the pool's
        // already padded storage capacity.
        let worker = if single_slot_alias {
            self.loaded
                .prompt_worker_on_slot(capacity, pool, draft_pool, prompt_width)
        } else {
            let draft_kv = draft_pool.map(SlotPool::kv_views).transpose();
            pool.kv_views().and_then(|kv| {
                let draft_kv = draft_kv?.flatten();
                self.loaded
                    .prompt_worker(capacity, (kv, draft_kv), prompt_width)
            })
        };
        match worker {
            Ok((program, draft)) => {
                self.worker = Some(Worker { program, draft });
            }
            Err(error) => tracing::warn!(
                target: "infer::executor",
                %error,
                "wide prompt worker unavailable; slot-resident prompts use the narrow graph"
            ),
        }
        profiling::memory(
            self.profile_output(),
            attempt,
            "worker",
            pool.width(),
            self.loaded.device(),
        );
        for slot in 0..pool.width() {
            let built = self.loaded.slot_programs(pool, self.drafter.pool(), slot);
            match built {
                Ok((program, draft)) => self.homes.push(Some(Home { program, draft })),
                Err(error) => {
                    tracing::warn!(
                        target: "infer::executor",
                        slot,
                        %error,
                        "slot-resident programs unavailable; this slot binds private state"
                    );
                    self.homes.push(None);
                }
            }
        }
    }

    /// Widest pool the device can fund, trying every width down to two.
    ///
    /// Each attempt that fails is followed by a reclaim so the next one is judged against
    /// memory that is actually free; a width that cannot fit is worth more to the server than
    /// no batching at all.
    /// The widest slot pool from `maximum` down that constructs.
    /// # Errors
    /// The narrowest width's error when none does, so the cause keeps its code.
    fn create_slot_pool(
        &mut self,
        capacity: usize,
        maximum: usize,
        kv_tokens: usize,
    ) -> Result<SlotPool> {
        let mut last = Error::new(
            ErrorCode::Capacity,
            "could not construct pooled CUDA storage",
        );
        let minimum = self.draft_pooling().minimum_pool_width(maximum);
        for width in (minimum..=maximum).rev() {
            loop {
                match self.loaded.slot_pool(width, capacity, Some(kv_tokens)) {
                    Ok(pool) => return Ok(pool),
                    Err(error) => {
                        profiling::pool_failure(
                            self.profile_output(),
                            "target",
                            width,
                            capacity,
                            &error,
                        );
                        tracing::debug!(
                            target: "infer::executor",
                            width,
                            capacity,
                            reclaimable_mib = self
                                .loaded
                                .device()
                                .pool_reclaimable_bytes()
                                .unwrap_or(0)
                                / MIB as u64,
                            %error,
                            "slot pool attempt failed"
                        );
                        self.pool_failure_reason = Some(format!("width {width}: {error}"));
                        let reclaimed = self.reclaim_cached_for_pool(&error);
                        last = error;
                        if !reclaimed {
                            break;
                        }
                    }
                }
            }
        }
        Err(last)
    }

    fn prepare_draft_pool(
        &mut self,
        width: usize,
        capacity: usize,
        kv_tokens: Option<usize>,
    ) -> Option<SlotPool> {
        loop {
            match self.loaded.draft_slot_pool(width, capacity, kv_tokens) {
                Ok(pool) => return pool,
                Err(error) => {
                    profiling::pool_failure(
                        self.profile_output(),
                        "draft",
                        width,
                        capacity,
                        &error,
                    );
                    self.pool_failure_reason = Some(format!("draft width {width}: {error}"));
                    if !self.reclaim_cached_for_pool(&error) {
                        return None;
                    }
                }
            }
        }
    }

    /// Idle programs and cached prefixes must not permanently disable active batching.
    /// Drain deferred frees before retrying the constructor's physical-memory admission.
    ///
    /// A driver out-of-memory (`Backend`) reclaims as well as `Capacity`: otherwise the narrower
    /// retries would fail on numbers that never reflect anything being freed, and the pool would
    /// stay off for the life of the process while the checkpoint snapshots, the only consumer
    /// that scales with the verification width, kept their memory.
    fn reclaim_cached_for_pool(&mut self, error: &Error) -> bool {
        if !matches!(error.code, ErrorCode::Capacity | ErrorCode::Backend) {
            return false;
        }
        self.sync_ledger_dynamic();
        let available = self.ledger.available_bytes();
        let evicted = self.pool.evict()
            || self
                .prefix
                .evict_hot(self.loaded.device(), self.slots.as_mut(), available);
        if !evicted {
            return false;
        }
        if self
            .loaded
            .device()
            .reclaim_barrier(ColdPath::legacy_step_boundary())
            .is_err()
        {
            return false;
        }
        let _ = self.sync_ledger_cold();
        true
    }
}
