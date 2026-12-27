//! Select physical serving resources from real request lengths at idle boundaries.
use super::CudaExecutor;
use crate::constants::{KV_BLOCK_TOKENS, MAX_POOL_SLOTS};
use crate::device::ColdPath;
use crate::executor::execution::pooled_envelope;
use infer_core::{Error, ErrorCode, Result, StateId};
use infer_gpu_api::{LiveStates, PoolAction, PoolDemand, PoolFacts, decide_pool};
use infer_ir::OutputReadout;

/// Effective serving envelope for a pool decision.
///
/// While a pool is resident, its recorded envelope stays an upper bound so an idle replacement can
/// reclaim that pool's own memory. Without a resident pool, use live free funding directly so a
/// stale higher envelope cannot trigger repeated futile retirements and captures.
pub(super) const fn effective_pool_envelope(
    has_pool: bool,
    recorded_envelope: u64,
    current_funding: u64,
) -> u64 {
    if has_pool && recorded_envelope > current_funding {
        recorded_envelope
    } else {
        current_funding
    }
}

/// Recovery disposition when a funded request-length pool capture leaves no resident pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PoolCaptureFallback {
    Fatal,
    RejectCapacity,
    ContinuePrivate,
}

/// Map an unfunded pool-capture outcome to its recovery action without quarantining healthy state.
pub(super) const fn pool_capture_fallback(
    has_fatal: bool,
    requires_pool: bool,
) -> PoolCaptureFallback {
    if has_fatal {
        PoolCaptureFallback::Fatal
    } else if requires_pool {
        PoolCaptureFallback::RejectCapacity
    } else {
        PoolCaptureFallback::ContinuePrivate
    }
}

/// Whether an unfunded request-length pool capture should immediately rebuild the baseline
/// zero-demand pool before returning from `resolve_request_pool`.
///
/// When the request cannot run privately (`requires_pool`) or its private state quote exceeds
/// the executor budget, rebuilding immediately restores pooled serving before the caller rejects
/// the request. When the request can fall back to private admission within budget, deferring the
/// rebuild avoids capturing a pool that `prepare_reservation_for` would immediately retire.
pub(super) const fn should_restore_baseline_pool(
    demand: usize,
    requires_pool: bool,
    private_within_budget: bool,
) -> bool {
    demand > 0 && (requires_pool || !private_within_budget)
}

impl CudaExecutor {
    pub(super) fn pool_funding(&self) -> Result<(u64, u64)> {
        let scratch = self.loaded.shared_scratch_bytes()?;
        let physical = self.physical_available()?;
        // Without the device headroom taken off, so that a capture reaching into it shows.
        let allocatable = self.allocatable()?;
        Ok((
            pooled_envelope(physical, self.budget, self.active_budget()?, scratch),
            allocatable,
        ))
    }

    /// The funded pool's memory split, so capacity work can name its largest item.
    pub(super) fn log_pool_memory(&self) {
        let (Some(quote), Some(pool)) = (self.pool_quote.as_ref(), self.slots.as_ref()) else {
            return;
        };
        let kv_pages = u64::try_from(pool.kv_pages().0).unwrap_or(u64::MAX);
        let target = &quote.target_pool;
        tracing::info!(target: "infer::cuda_admission",
            kv_bytes = kv_pages.saturating_mul(self.kv_block_bytes),
            target_pool_bytes = quote.target_pool_bytes,
            target_recurrent_bytes = target.recurrent,
            target_kv_quote_bytes = target.kv,
            target_arena_bytes = target.arena,
            target_rollback_bytes = target.rollback,
            target_attention_bytes = target.attention,
            target_narrow_bytes = target.narrow,
            target_other_bytes = target.other,
            draft_pool_bytes = quote.draft_pool_bytes,
            target_worker_bytes = quote.target_worker_bytes,
            draft_worker_bytes = quote.draft_worker_bytes,
            target_homes_bytes = quote.target_homes_bytes,
            draft_homes_bytes = quote.draft_homes_bytes,
            graph_headroom_bytes = quote.graph_headroom_bytes,
            total_bytes = quote.total_bytes,
            "CUDA serving pool memory split");
    }

    /// Capture the zero-demand funded pool unless one exists (`CudaBackend::with_pool_captured`).
    pub(super) fn capture_funded_pool(&mut self) {
        if self.slots.is_none() && self.pool_quote.is_some() {
            self.warm_slot_pool_for(self.slot_capacity(), 0);
        }
    }

    /// A pure quote bounds runtime resources; capture waits for actual request demand.
    pub(super) fn defer_request_pool(&mut self) -> Result<()> {
        let capacity = self.slot_capacity();
        let (envelope, _) = self.pool_funding()?;
        let maximum = self.maximum_states.min(MAX_POOL_SLOTS);
        if let Some(plan) = self.pooled_plan_for(capacity, maximum, envelope, 0)? {
            self.memory_bound = plan.memory_bound;
            self.maximum_states = self.maximum_states.min(plan.quote.width);
            self.pool_quote = Some(plan.quote);
            self.pool_envelope = envelope;
            tracing::info!(target: "infer::cuda_admission",
                width = plan.quote.width, capacity, envelope_bytes = envelope,
                "funded CUDA concurrency pending actual request length");
        } else {
            self.pool_failure_reason = Some("no complete deferred CUDA serving quote".into());
        }
        Ok(())
    }

    /// Reservation owns the incoming request. Quotes and live requests never recapture.
    pub(super) fn resolve_request_pool(
        &mut self,
        id: StateId,
        tokens: usize,
        readout: OutputReadout,
    ) -> Result<()> {
        let capacity = self.slot_capacity();
        if !super::is_compact_readout(readout) || tokens > capacity {
            return Ok(());
        }
        self.idle()?;
        let request = self.pool_demand(id, tokens);
        let demand = match decide_pool(&request, &mut self.pool_retry) {
            PoolAction::Keep => return Ok(()),
            PoolAction::Wait => {
                return Err(Error::new(
                    ErrorCode::Capacity,
                    "concurrent request waits for the solo state before pooled capture",
                ));
            }
            PoolAction::Fund { demand } => demand,
        };
        let maximum = self.maximum_states.min(MAX_POOL_SLOTS);
        let current_funding = self.pool_funding()?.0;
        let envelope =
            effective_pool_envelope(self.slots.is_some(), self.pool_envelope, current_funding);
        let funding = self.pool_funding_with_prefix_reserve(capacity, maximum, envelope, demand);
        let Some(plan) = self.pooled_plan_for(capacity, maximum, funding, demand)? else {
            if self.draft_pooling().requires_pool() {
                return Err(Error::new(
                    ErrorCode::Capacity,
                    "block-draft proposal and verification graphs exceed the serving budget",
                ));
            }
            // A single long request may still use the current pool or private execution.
            if self.slots.is_none() {
                self.pool_quote = None;
            }
            return Ok(());
        };
        if self.slots.is_some()
            && self.pool_quote.as_ref().is_some_and(|current| {
                current.width == plan.quote.width
                    && current.capacity == plan.quote.capacity
                    && current.prompt_width == plan.quote.prompt_width
                    && current.kv_tokens >= plan.quote.kv_tokens
            })
        {
            return Ok(());
        }
        self.retire_request_pool()?;
        self.warm_slot_pool_for(capacity, demand);
        if self.slots.is_none() {
            return self.handle_unfunded_pool_capture(capacity, demand, tokens, readout);
        }
        Ok(())
    }

    fn handle_unfunded_pool_capture(
        &mut self,
        capacity: usize,
        demand: usize,
        tokens: usize,
        readout: OutputReadout,
    ) -> Result<()> {
        if let Some(fatal) = self.fatal.clone() {
            return Err(fatal);
        }
        let reason = self.pool_failure_reason.clone();
        let requires_pool = self.draft_pooling().requires_pool();
        let private_within_budget = self
            .reservation_budget(tokens, readout, true)
            .is_ok_and(|needed| needed <= self.budget);
        if demand > 0 {
            // An oversized request-length demand failing to fund does not make smaller pools
            // infeasible; clear `slots_disabled` so later shorter requests can recapture.
            self.slots_disabled = false;
            self.pool_failure_reason = None;
            if should_restore_baseline_pool(demand, requires_pool, private_within_budget) {
                self.warm_slot_pool_for(capacity, 0);
            }
        }
        match pool_capture_fallback(self.fatal.is_some(), requires_pool) {
            PoolCaptureFallback::Fatal => Err(self.fatal.clone().unwrap_or_else(|| {
                Error::new(ErrorCode::Backend, "CUDA executor entered fatal state")
            })),
            PoolCaptureFallback::RejectCapacity => Err(Error::new(
                ErrorCode::Capacity,
                format!(
                    "draft proposal and verification graphs exceed the serving budget: {}",
                    reason.as_deref().unwrap_or("no captured pool")
                ),
            )),
            PoolCaptureFallback::ContinuePrivate => {
                tracing::warn!(
                    target: "infer::cuda_admission",
                    demand,
                    capacity,
                    restored_pool = self.slots.is_some(),
                    reason = reason.as_deref().unwrap_or("no captured pool"),
                    "request-length CUDA pool could not be funded; falling back to private admission"
                );
                if self.slots.is_none() {
                    self.pool_quote = None;
                }
                Ok(())
            }
        }
    }

    /// The physical facts behind this reservation's pool decision.
    fn pool_demand(&self, state: StateId, tokens: usize) -> PoolDemand {
        let live = match (self.states.len(), self.states.values().next()) {
            (0, _) => LiveStates::Empty,
            (1, Some(solo))
                if super::is_compact_readout(solo.record.readout) && solo.media.is_none() =>
            {
                LiveStates::Solo {
                    capacity: solo.record.capacity,
                }
            }
            _ => LiveStates::Other,
        };
        PoolDemand {
            state,
            tokens,
            page_tokens: KV_BLOCK_TOKENS,
            eager: self.draft_pooling().requires_pool()
                || self.serves_privately()
                    // Media prompts retire the pool: recapturing it per text request would thrash.
                    && !self.loaded.encodes_media()
                    && self.pool_failure_reason.is_none(),
            live,
            pool: self.slots.as_ref().map(|pool| PoolFacts {
                capacity: pool.capacity(),
                width: pool.width(),
                pages: pool.kv_pages().0,
            }),
            idle: self.pool_is_idle(),
        }
    }

    fn pool_is_idle(&self) -> bool {
        self.states.is_empty()
            && self
                .slots
                .as_ref()
                .is_none_or(|pool| pool.free_slots() == pool.width())
            && self.drafter.idle()
    }

    pub(super) fn retire_request_pool(&mut self) -> Result<()> {
        tracing::info!(target: "infer::cuda_admission", "retired idle CUDA request pool");
        // Demote live hot prefixes (including page-backed KV) to host RAM before dropping the pool.
        self.sync_ledger_dynamic();
        let available = self.ledger.available_bytes();
        let device = self.loaded.device();
        while self
            .prefix
            .evict_hot(device, self.slots.as_mut(), available)
        {}
        let _ = self.sync_ledger_cold();
        self.ragged = None;
        self.worker = None;
        self.homes.clear();
        self.drafter.detach();
        drop(self.slots.take());
        self.pool_quote = None;
        while self.pool.evict() {}
        if let Err(error) = self.loaded.device().reclaim_barrier(ColdPath::shutdown()) {
            self.fatal = Some(error.clone());
            return Err(error);
        }
        self.loaded.reclaim_idle_prompt_scratch()?;
        let _ = self.sync_ledger_cold();
        if let Err(error) = self.sync_prefix_hot_budget() {
            tracing::warn!(target: "infer::cuda_admission", %error, "prefix hot budget sync after pool retirement failed");
        }
        self.slots_disabled = false;
        Ok(())
    }
}
