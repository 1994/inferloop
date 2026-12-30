//! The dispatch transaction separates planner output, reservation, and executor ownership.
use super::decides_sampled_tokens;
use crate::RequestStatus;
use crate::stages::decode::prepare;
use crate::stages::prefill::prepare as prefill_prepare;
use crate::stages::worker::OutputWorker;
use crate::{Engine, EngineOutput, InFlight};
use infer_core::{Error, ProgramId, Result, StageId};
use infer_ir::{CostQuery, ExecutionInput, ExecutionRole, ExecutionTask, ReadyWork, StepPlan};
use infer_observe::DiagnosticCode;
use infer_spi::event::{CpuStage, EventKind, ObjectKind};
use infer_spi::{BackendProvider, SchedulingPolicy};
use std::sync::Arc;
use std::time::Instant;

pub struct PreparedDispatch {
    tasks: Vec<ExecutionTask>,
    growth: Vec<(infer_core::StateId, usize)>,
    charges: Vec<u64>,
    cost_queries: Vec<CostQuery>,
    ids: Vec<infer_core::RequestId>,
}
impl PreparedDispatch {
    pub fn new(batch: usize) -> Result<Self> {
        fn buffer<T>(batch: usize) -> Result<Vec<T>> {
            let mut buffer = Vec::new();
            buffer
                .try_reserve_exact(batch)
                .map_err(|e| Error::new(infer_core::ErrorCode::Capacity, e.to_string()))?;
            Ok(buffer)
        }
        Ok(Self {
            tasks: buffer(batch)?,
            growth: buffer(batch)?,
            charges: buffer(batch)?,
            cost_queries: buffer(batch)?,
            ids: buffer(batch)?,
        })
    }
    fn clear(&mut self) {
        self.tasks.clear();
        self.growth.clear();
        self.charges.clear();
        self.cost_queries.clear();
        self.ids.clear();
    }
}
impl<B: BackendProvider, P: SchedulingPolicy> Engine<B, P> {
    fn prepare_dispatch(
        &self,
        step: &StepPlan,
        ready: &[ReadyWork],
        prepared: &mut PreparedDispatch,
    ) -> Result<()> {
        prepared.clear();
        infer_scheduler::step_cost_queries_into(step, ready, &mut prepared.cost_queries)?;
        for (index, work) in step.work.iter().enumerate() {
            let record = self
                .host
                .requests
                .get(work.request)
                .ok_or_else(|| Error::invariant("validated request disappeared"))?;
            if record.status != RequestStatus::Runnable {
                return Err(Error::invariant("dispatch request is not runnable"));
            }
            let pipeline_lane = record.pipeline_lanes.as_ref().and_then(|lanes| {
                lanes
                    .lanes
                    .iter()
                    .find(|lane| lane.state == work.state)
                    .map(|lane| {
                        (
                            lane.stage,
                            lane.consumed_rows,
                            lanes.incoming_eof(lane.stage),
                        )
                    })
            });
            let (stage, is_downstream) = if let Some((st, _, _)) = pipeline_lane {
                (st, st != StageId::ONE)
            } else {
                if record.state != Some(work.state) {
                    return Err(Error::invariant("dispatch request changed state"));
                }
                (StageId::ONE, false)
            };
            let tokens = if let Some((_, consumed_rows, producer_eof)) =
                pipeline_lane.filter(|_| is_downstream)
            {
                ExecutionInput::LinkRows {
                    position: consumed_rows,
                    count: work.token_count,
                    producer_eof,
                }
            } else if work.role == ExecutionRole::Decode {
                prepare(record, work.token_count)?
            } else {
                prefill_prepare(record, work.token_count, &self.model.backbone)?
            };
            let tenant = self
                .tenants
                .get(record.request.qos.tenant.as_str())
                .ok_or_else(|| Error::invariant("dispatch tenant is absent"))?;
            let cost = self.costs.estimate(&[prepared.cost_queries[index]])?;
            prepared
                .charges
                .push(infer_scheduler::service_charge(cost.gpu_us, tenant.weight));
            if !is_downstream {
                prepared.growth.push((work.state, tokens.len()));
            }
            prepared.ids.push(work.request);
            prepared.tasks.push(ExecutionTask {
                generated_tokens: record.generated.len(),
                plain_greedy: !is_downstream
                    && matches!(record.request.workload, infer_ir::Workload::Generate { .. })
                    && record.constraint.is_none()
                    && record.request.sampling.uses_plain_greedy(),
                publish_prefix: (!is_downstream && work.role != ExecutionRole::Decode)
                    .then(|| record.chunk_prefix_publish(work.token_count))
                    .flatten(),
                next_prefix: (!is_downstream && work.role != ExecutionRole::Decode)
                    .then(|| record.next_prefix_publish(work.token_count))
                    .flatten(),
                request: work.request,
                state: work.state,
                tokens,
                sampling: (!is_downstream
                    && work.role == ExecutionRole::Decode
                    && record.constraint.is_none()
                    && decides_sampled_tokens(&self.backend))
                .then(|| record.request.sampling.clone()),
                // Output replayed after a preemption is text: the media ended with the prompt.
                media: (!is_downstream
                    && matches!(work.role, ExecutionRole::Prefill | ExecutionRole::Forward)
                    && record.prefill_done < record.context.prompt.len())
                .then(|| record.media.clone())
                .flatten(),
                stage,
            });
        }
        Ok(())
    }
    fn stage_for_program(&self, id: ProgramId) -> Result<StageId> {
        if id == self.program.id {
            return Ok(StageId::ONE);
        }
        self.stage_programs
            .iter()
            .find(|(_, program)| program.id == id)
            .map(|(stage, _)| *stage)
            .ok_or_else(|| Error::invariant("unknown pipeline step program"))
    }
    pub(crate) fn dispatch(
        &mut self,
        step: &mut StepPlan,
        ready: &[ReadyWork],
    ) -> Result<Vec<EngineOutput>> {
        let start = Instant::now();
        step.stage = self.stage_for_program(step.program)?;
        let step = match self.host.steps.seal(step) {
            Ok(step) => step,
            Err(error) if error.code == infer_core::ErrorCode::Capacity => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        let mut prepared = self
            .host
            .dispatch
            .take()
            .ok_or_else(|| Error::invariant("dispatch scratch already borrowed"))?;
        let result = self
            .prepare_dispatch(&step, ready, &mut prepared)
            .and_then(|()| self.dispatch_prepared_step(&step, &prepared, start));
        prepared.clear();
        self.host.dispatch = Some(prepared);
        self.cpu_stage(CpuStage::Dispatch, step.id.get(), start, step.work.len());
        result
    }
    fn dispatch_prepared_step(
        &mut self,
        step: &Arc<StepPlan>,
        prepared: &PreparedDispatch,
        dispatch_started: Instant,
    ) -> Result<Vec<EngineOutput>> {
        let output_credit = self
            .output_worker
            .as_ref()
            .map(OutputWorker::reserve)
            .transpose()?;
        let cost_queries = match self.host.queries.seal(&prepared.cost_queries) {
            Ok(queries) => queries,
            Err(error) if error.code == infer_core::ErrorCode::Capacity => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        // Allocation is all-or-nothing. No request has transitioned to Running yet.
        self.state.ensure_batch(&prepared.growth)?;
        let program = if step.program == self.program.id {
            &self.program
        } else {
            self.stage_programs
                .values()
                .find(|program| program.id == step.program)
                .ok_or_else(|| Error::invariant("unknown pipeline step program"))?
        };
        let ticket = match self.backend.submit(program, step, &prepared.tasks) {
            Ok(ticket) => ticket,
            Err(error) if error.code == infer_core::ErrorCode::Capacity => {
                // A full owner lane has no ticket and owns no new GPU work. Keep requests
                // runnable, preserve their reservations, and retry within their queue deadline.
                return Ok(Vec::new());
            }
            Err(error) => {
                self.retain_diagnostic(
                    DiagnosticCode::SubmissionFailed,
                    &error,
                    None,
                    Some(step.id),
                );
                let outputs = self.fail_step(step, &error)?;
                if matches!(
                    error.code,
                    infer_core::ErrorCode::Backend | infer_core::ErrorCode::Invariant
                ) {
                    self.isolate(DiagnosticCode::SubmissionFailed, &error);
                }
                return Ok(outputs);
            }
        };
        // A synchronous backend has already accepted the launch; a worker-backed one accepts
        // once it has encoded the step, which a later poll observes.
        let launched_us = self.backend.launch_accepted(&ticket).map(|_| self.now_us);
        // Install the ticket before committing lifecycle changes, preserving ownership
        // even if a later invariant detects corrupted control state.
        let dispatch_prep_ns =
            u64::try_from(dispatch_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let (back_to_back, inter_step_causes_ns) =
            self.step_gap.take_for_dispatch(dispatch_prep_ns);
        self.inflight = Some(InFlight {
            step: step.clone(),
            ticket,
            submitted_us: self.now_us,
            launch_acked: false,
            launched_us,
            cost_queries,
            output_credit,
            back_to_back,
            inter_step_causes_ns,
        });
        self.host.queues.dispatch(step.id, &prepared.ids)?;
        self.mark_dispatched_records(step, prepared)?;
        for (index, work) in step.work.iter().enumerate() {
            let record = self
                .host
                .requests
                .get(work.request)
                .ok_or_else(|| Error::invariant("validated request disappeared"))?;
            let service = self
                .tenants
                .get_mut(record.request.qos.tenant.as_str())
                .ok_or_else(|| Error::invariant("validated tenant disappeared"))?;
            service.virtual_finish = service
                .virtual_finish
                .saturating_add(prepared.charges[index]);
            self.host
                .queues
                .update_tenant(&record.request.qos.tenant, service.virtual_finish);
            self.event(
                EventKind::Scheduled,
                ObjectKind::Request,
                work.request.get(),
                step.id.get(),
                work.token_count as u64,
                step.decision.get(),
            );
            self.progress(work.request)?;
        }
        self.event(
            EventKind::Submitted,
            ObjectKind::Step,
            step.id.get(),
            step.program.get(),
            step.work.len() as u64,
            0,
        );
        Ok(Vec::new())
    }
    fn mark_dispatched_records(
        &mut self,
        step: &StepPlan,
        prepared: &PreparedDispatch,
    ) -> Result<()> {
        for (index, work) in step.work.iter().enumerate() {
            let record = self
                .host
                .requests
                .get_mut(work.request)
                .ok_or_else(|| Error::invariant("dispatched request disappeared"))?;
            record.status = RequestStatus::Running { step: step.id };
            record.last_service_us = self.now_us;
            if let Some(lanes) = record.pipeline_lanes.as_mut() {
                lanes.active_stage = Some(step.stage);
            }
            if step.stage != StageId::ONE || work.role == ExecutionRole::Decode {
                record.inflight_prefill_end = None;
                record.inflight_publish_prefix = false;
            } else {
                record.inflight_prefill_end = record.prefill_done.checked_add(work.token_count);
                record.inflight_publish_prefix = prepared.tasks[index].publish_prefix.is_some();
            }
            record
                .termination
                .first_dispatch_us
                .get_or_insert(self.now_us);
        }
        Ok(())
    }
}
