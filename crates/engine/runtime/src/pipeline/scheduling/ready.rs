use super::index;
use super::prefix_flight::{
    CoalesceBudget, DEFAULT_COALESCE_STALL_BUDGET_US, FollowDecision, MAX_COALESCE_WAIT_US,
};
use crate::{Engine, RequestRecord};
use infer_core::{Error, ProgramId, RequestId, Result, StateId};
use infer_ir::{ExecutionRole, PageGrowth, ReadyWork, Workload};
use infer_spi::event::{
    COALESCE_OUTCOME_FALLBACK, COALESCE_OUTCOME_RESUMED, CpuStage, EventKind, ObjectKind,
    SemanticEvent,
};
use infer_spi::{BackendProvider, SchedulingPolicy};
use std::mem::take;
use std::time::Instant;

impl<B: BackendProvider, P: SchedulingPolicy> Engine<B, P> {
    fn sync_ready_deltas(&mut self) -> Result<()> {
        let dirty = self.host.requests.take_dirty();
        let result = dirty.iter().copied().try_for_each(|slot| {
            self.host.requests.sync(slot, &self.state)?;
            self.host.ready_index.invalidate(slot)
        });
        self.host.requests.restore_dirty(dirty);
        result
    }
    fn record_coalesce_outcome(
        &mut self,
        id: RequestId,
        leader: RequestId,
        waited_us: u64,
        shared_tokens: usize,
        outcome: u32,
    ) -> Result<()> {
        let record = self
            .host
            .requests
            .get_mut(id)
            .ok_or_else(|| Error::invariant("coalesced follower lost"))?;
        record.coalesce_wait_us = record.coalesce_wait_us.saturating_add(waited_us);
        self.emit_semantic(SemanticEvent {
            timestamp_us: self.now_us,
            kind: EventKind::PrefixCoalesced,
            object_kind: ObjectKind::Request,
            reserved: outcome,
            object_id: id.get(),
            correlation_id: leader.get(),
            arg0: waited_us,
            arg1: shared_tokens as u64,
        });
        Ok(())
    }
    fn coalesce_prefix_candidates(&mut self, candidates: &[RequestId]) -> Result<()> {
        let page = self.config.block_size;
        // Bound coalescing waits to half the queue-wait limit (and half any request deadline) so
        // coalescing never pushes a follower past its own deadline.
        let half_queue_wait = (self.config.max_queue_wait_us / 2).max(1);
        for &id in candidates {
            let Some((anchor, deadline_half)) = self
                .host
                .requests
                .known(id)
                .ok()
                .filter(|record| {
                    record.prefill_done == record.cached_tokens && record.media.is_none()
                })
                .and_then(|record| {
                    let deadline_half =
                        record.request.qos.deadline_us.map_or(u64::MAX, |deadline| {
                            (deadline.saturating_sub(record.accepted_us) / 2).max(1)
                        });
                    record.prefix_anchor.map(|anchor| (anchor, deadline_half))
                })
            else {
                continue;
            };
            let max_wait_us = MAX_COALESCE_WAIT_US.min(half_queue_wait).min(deadline_half);
            let budget = CoalesceBudget {
                now: self.now_us,
                stall_budget: DEFAULT_COALESCE_STALL_BUDGET_US.min(max_wait_us),
                max_wait: max_wait_us,
            };
            match self
                .prefix_flights
                .claim_or_follow(id, anchor, page, budget, &self.host.requests)
            {
                FollowDecision::Run => {}
                FollowDecision::Resumed {
                    leader,
                    waited_us,
                    shared_tokens,
                } => {
                    self.record_coalesce_outcome(
                        id,
                        leader,
                        waited_us,
                        shared_tokens,
                        COALESCE_OUTCOME_RESUMED,
                    )?;
                }
                FollowDecision::TimedOutFallback {
                    leader,
                    waited_us,
                    shared_tokens,
                } => {
                    self.record_coalesce_outcome(
                        id,
                        leader,
                        waited_us,
                        shared_tokens,
                        COALESCE_OUTCOME_FALLBACK,
                    )?;
                    tracing::debug!(
                        target: "infer::runtime",
                        request = id.get(),
                        leader = leader.get(),
                        waited_us,
                        shared_tokens,
                        "prefix coalescing wait budget reached; falling back to independent prefill"
                    );
                }
                FollowDecision::Defer { leader, stop } => {
                    let leader_record = self
                        .host
                        .requests
                        .get_mut(leader)
                        .ok_or_else(|| Error::invariant("prefix leader lost"))?;
                    if leader_record
                        .coalesce_stop
                        .is_none_or(|existing| stop < existing)
                    {
                        leader_record.coalesce_stop = Some(stop);
                        if let Some(slot) = self.host.requests.slot(leader) {
                            self.host.ready_index.invalidate(slot)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
    pub(crate) fn ready_work_into(&mut self, ready: &mut index::ReadyWindow) -> Result<()> {
        let start = Instant::now();
        self.sync_ready_deltas()?;
        self.fill_candidate_ids()?;
        self.prefix_flights.clear_deferred();
        ready.count = 0;
        let candidates = take(&mut self.host.ready_index.candidates);
        let result = (|| -> Result<()> {
            if self.preemption_focus.is_none() {
                self.coalesce_prefix_candidates(&candidates)?;
            }
            candidates.iter().copied().try_for_each(|id| {
                if self.preemption_focus.is_some_and(|focus| focus != id)
                    || self.prefix_flights.is_deferred(id)
                {
                    return Ok(());
                }
                let slot = self
                    .host
                    .requests
                    .slot(id)
                    .ok_or_else(|| Error::invariant("candidate slot missing"))?;
                if self.host.ready_index.versions[slot] != self.host.cost_epoch {
                    let tenant = self.host.ready_index.rows[slot]
                        .as_mut()
                        .map(|r| take(&mut r.tenant))
                        .unwrap_or_default();
                    let row = self.ready_request_with_tenant(
                        id,
                        self.host.requests.known(id)?,
                        Some(tenant),
                    )?;
                    self.host.ready_index.rows[slot] = Some(row);
                    self.host.ready_index.versions[slot] = self.host.cost_epoch;
                }
                let row = self.host.ready_index.rows[slot]
                    .as_mut()
                    .ok_or_else(|| Error::invariant("candidate projection missing"))?;
                row.virtual_finish = self
                    .tenants
                    .get(row.tenant.as_str())
                    .ok_or_else(|| Error::invariant("tenant missing"))?
                    .virtual_finish;
                // Prefix/COW reference counts can change without mutating this request.
                row.cost_query.page_growth = self.backend.state_page_growth(row.state)?;
                row.cost_query.prefill_geometry = if row.role == ExecutionRole::Prefill {
                    self.backend.state_prefill_geometry(row.state)?
                } else {
                    None
                };
                let state_entry = self.state.get(row.state)?;
                row.cost_query.logical_growth = if state_entry.carried_bytes > 0 {
                    None
                } else {
                    Some(PageGrowth {
                        block_size: self.config.block_size,
                        allocated_pages: state_entry.pages.len(),
                        bytes_per_page: 0,
                        cow_tail: false,
                    })
                };
                ready.write(row)?;
                Ok(())
            })
        })();
        self.host.ready_index.candidates = candidates;
        self.cpu_stage(CpuStage::Ready, 0, start, ready.count);
        result
    }
    pub(crate) fn fill_candidate_ids(&mut self) -> Result<()> {
        self.host.queues.candidates_into(
            &mut self.host.ready_index.candidates,
            self.config.candidate_limit.min(self.config.max_requests),
            self.now_us,
            self.config.scheduler.max_wait_us,
            self.config.cpu.urgency_window_us,
        )?;
        if let Some(focus) = self.preemption_focus
            && self.host.queues.state(focus) == Some(infer_scheduler::QueueState::Ready)
            && !self.host.ready_index.candidates.contains(&focus)
        {
            self.host.ready_index.candidates.pop();
            self.host.ready_index.candidates.push(focus);
        }
        Ok(())
    }
    pub(crate) fn ready_request(&self, id: RequestId, r: &RequestRecord) -> Result<ReadyWork> {
        self.ready_request_with_tenant(id, r, Some(String::new()))
    }
    fn ready_request_with_tenant(
        &self,
        id: RequestId,
        r: &RequestRecord,
        tenant: Option<String>,
    ) -> Result<ReadyWork> {
        let tenant = tenant.map_or_else(String::new, |mut tenant| {
            tenant.clone_from(&r.request.qos.tenant);
            tenant
        });
        let generate = matches!(r.request.workload, Workload::Generate { .. });
        let prefill = generate || matches!(r.request.workload, Workload::Extend);
        let base_role = if generate && r.prefill_done == r.prefill_target {
            ExecutionRole::Decode
        } else if prefill {
            ExecutionRole::Prefill
        } else {
            ExecutionRole::Forward
        };
        let base_remaining = if base_role == ExecutionRole::Decode {
            1
        } else {
            r.prefill_end() - r.prefill_done
        };
        let (program, state, role, remaining, link_capacity_rows, playback_deadline_us) =
            select_ready_lane(r, base_role, base_remaining)?;
        let context = if role == ExecutionRole::Decode {
            r.context.len()
        } else {
            r.prefill_done + 1
        };
        let mut cost_query = self.base_query(role, 1, context);
        cost_query.program = program;
        cost_query.page_growth = self.backend.state_page_growth(state)?;
        cost_query.prefill_geometry = if role == ExecutionRole::Prefill {
            self.backend.state_prefill_geometry(state)?
        } else {
            None
        };
        let state_entry = self.state.get(state)?;
        cost_query.logical_growth = if state_entry.carried_bytes > 0 {
            None
        } else {
            Some(PageGrowth {
                block_size: self.config.block_size,
                allocated_pages: state_entry.pages.len(),
                bytes_per_page: 0,
                cow_tail: false,
            })
        };
        let cost_per_token = self.costs.estimate(&[cost_query])?;
        let mut latency_query = cost_query;
        latency_query.tokens = remaining;
        latency_query.context_tokens = r.context.len();
        let latency = self.costs.estimate(&[latency_query])?.gpu_us;
        let complete = self.remaining_completion_cost(r, latency)?;
        let latency_deadline_us = if playback_deadline_us.is_some() {
            playback_deadline_us
        } else if generate && r.first_token_us.is_none() {
            r.request
                .qos
                .ttft_slo_us
                .map(|s| r.accepted_us.saturating_add(s))
        } else if generate {
            r.request
                .qos
                .tpot_slo_us
                .and_then(|s| r.last_token_us.map(|last| last.saturating_add(s)))
        } else {
            None
        };
        Ok(ReadyWork {
            request: id,
            program,
            state,
            role,
            remaining_tokens: remaining,
            tenant,
            weight: r.request.qos.weight,
            deadline_us: r.request.qos.deadline_us,
            virtual_finish: self
                .tenants
                .get(r.request.qos.tenant.as_str())
                .ok_or_else(|| Error::invariant("tenant missing"))?
                .virtual_finish,
            cost_per_token,
            cost_query,
            latency_deadline_us,
            remaining_latency_us: latency,
            remaining_completion_us: complete,
            last_service_us: r.last_service_us,
            link_capacity_rows,
        })
    }
    pub(crate) fn remaining_completion_cost(&self, r: &RequestRecord, latency: u64) -> Result<u64> {
        let complete = if let Workload::Generate { max_new_tokens } = r.request.workload {
            let decode = self
                .costs
                .estimate(&[self.base_query(ExecutionRole::Decode, 1, r.plan.reserved_tokens)])?
                .gpu_us;
            latency.saturating_add(
                decode.saturating_mul(max_new_tokens.saturating_sub(r.generated.len() + 1) as u64),
            )
        } else {
            r.plan
                .units
                .iter()
                .skip(r.unit + 1)
                .try_fold(latency, |sum, unit| {
                    let c = self
                        .costs
                        .estimate(&[self.base_query(
                            ExecutionRole::Forward,
                            unit.len(),
                            unit.len(),
                        )])?
                        .gpu_us;
                    sum.checked_add(c)
                        .ok_or_else(|| Error::invalid("remaining latency overflow"))
                })?
        };
        Ok(complete)
    }
    fn queue_timing(&self, id: RequestId) -> Result<infer_scheduler::QueueTiming> {
        let r = self.host.requests.known(id)?;
        let generate = matches!(r.request.workload, Workload::Generate { .. });
        let prefill = generate || matches!(r.request.workload, Workload::Extend);
        let phase = if !prefill {
            ExecutionRole::Forward
        } else if generate && r.prefill_done == r.prefill_target {
            ExecutionRole::Decode
        } else {
            ExecutionRole::Prefill
        };
        let has_latency_target = r
            .pipeline_lanes
            .as_ref()
            .and_then(|lanes| lanes.select_runnable(phase, 1))
            .is_some_and(|sel| sel.playback_deadline_us.is_some())
            || (generate
                && if r.first_token_us.is_none() {
                    r.request.qos.ttft_slo_us.is_some()
                } else {
                    r.request.qos.tpot_slo_us.is_some() && r.last_token_us.is_some()
                });
        let latest_start_us = if r.request.qos.deadline_us.is_some() || has_latency_target {
            let forecast = self.ready_request_with_tenant(id, r, None)?;
            infer_scheduler::latest_start(
                forecast.deadline_us,
                forecast.remaining_completion_us,
                forecast.latency_deadline_us,
                forecast.remaining_latency_us,
            )
        } else {
            None
        };
        Ok(infer_scheduler::QueueTiming {
            phase,
            last_service_us: r.last_service_us,
            latest_start_us,
            wait_deadline_us: r
                .last_service_us
                .saturating_add(self.config.max_queue_wait_us),
        })
    }
    /// Refresh a bounded identity window after calibration changes. Newly ready requests
    /// already receive current forecasts in their lifecycle transition. New feedback
    /// does not restart an active sweep: every ready request gets refreshed even
    /// during continuous calibration. A changed epoch triggers another full sweep.
    pub(crate) fn refresh_queue_priorities(&mut self) -> Result<()> {
        if self.host.ready_index.priority_epoch == self.host.cost_epoch {
            return Ok(());
        }
        if self.host.ready_index.priority_cursor.is_none() {
            self.host.ready_index.priority_sweep_epoch = self.host.cost_epoch;
        }
        let mut ids = take(&mut self.host.wake_buffer);
        ids.clear();
        ids.extend(
            self.host
                .queues
                .ready_ids_after(self.host.ready_index.priority_cursor)
                .take(self.config.cpu.maintenance_items),
        );
        let result = ids.iter().copied().try_for_each(|id| {
            let timing = self.queue_timing(id)?;
            self.host.queues.update_priority(id, timing.latest_start_us)
        });
        if result.is_ok() {
            self.host.ready_index.priority_cursor = ids.last().copied();
            if ids.len() < self.config.cpu.maintenance_items {
                self.host.ready_index.priority_epoch = self.host.ready_index.priority_sweep_epoch;
                self.host.ready_index.priority_cursor = None;
            }
        }
        self.host.wake_buffer = ids;
        result
    }

    pub(crate) fn queue_request(&self, id: RequestId) -> Result<infer_scheduler::QueueRequest> {
        let r = self.host.requests.known(id)?;
        let timing = self.queue_timing(id)?;
        Ok(infer_scheduler::QueueRequest {
            request: id,
            phase: timing.phase,
            tenant: r.tenant.clone(),
            virtual_finish: self
                .tenants
                .get(r.request.qos.tenant.as_str())
                .ok_or_else(|| Error::invariant("tenant missing"))?
                .virtual_finish,
            last_service_us: timing.last_service_us,
            latest_start_us: timing.latest_start_us,
            hard_deadline_us: r.request.qos.deadline_us,
            wait_deadline_us: timing.wait_deadline_us,
        })
    }
    pub(crate) fn enqueue_request(&mut self, id: RequestId) -> Result<()> {
        self.host.queues.enqueue(self.queue_request(id)?)
    }
    pub(crate) fn refresh_queue(&mut self, id: RequestId) -> Result<()> {
        self.host.queues.refresh(id, self.queue_timing(id)?)
    }
}

type ReadyLane = (
    ProgramId,
    StateId,
    ExecutionRole,
    usize,
    Option<usize>,
    Option<u64>,
);

fn select_ready_lane(
    r: &RequestRecord,
    base_role: ExecutionRole,
    base_remaining: usize,
) -> Result<ReadyLane> {
    if let Some(lanes) = r.pipeline_lanes.as_ref()
        && let Some(sel) = lanes.select_runnable(base_role, base_remaining)
    {
        return Ok((
            sel.program,
            sel.state,
            sel.role,
            sel.remaining_rows,
            sel.link_capacity_rows,
            sel.playback_deadline_us,
        ));
    }
    let state = r
        .state
        .ok_or_else(|| Error::invariant("runnable request has no state"))?;
    Ok((r.plan.program, state, base_role, base_remaining, None, None))
}
