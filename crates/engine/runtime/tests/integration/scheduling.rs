use infer_ir::{FinishedState, TokenBuffer};
use infer_test_support::fixtures as support;
use std::sync::Arc;

use infer_kernel_api::KernelRegistry;
use infer_spi::{AdmissionPolicy, BackendDescription, BackendProvider, SchedulingPolicy};
use std::assert_matches;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::slice::from_ref;
use support::ProtocolBackend;

use infer_core::*;
use infer_ir::*;
use infer_runtime::*;

#[cfg(test)]
mod fixtures {
    use super::*;

    pub fn registry() -> KernelRegistry {
        let mut r = KernelRegistry::default();
        r.register(&support::DeclaredKernels).unwrap();
        r
    }

    pub fn backend() -> ProtocolBackend {
        ProtocolBackend::tagged("scheduling-weights", 16, 8, &support::model(ModelId::ONE)).unwrap()
    }

    pub fn engine(config: RuntimeConfig) -> Engine<ProtocolBackend> {
        let b = backend();
        let m = support::model(ModelId::ONE);
        Engine::new(b, m, PrecisionPlan::f32(), &registry(), config).unwrap()
    }

    pub fn request(id: u64, input: usize) -> CanonicalRequest {
        CanonicalRequest {
            id: RequestId::new(id).unwrap(),
            model: ModelId::ONE,
            session: None,
            input: RequestInput::Sequence {
                tokens: vec![3; input].into(),
                media: vec![],
            },
            workload: Workload::Generate { max_new_tokens: 8 },
            qos: Qos::default(),
            sampling: Sampling::default(),
            prefix_boundary: None,
            on_finish: FinishedState::Release,
            extensions: BTreeMap::new(),
        }
    }

    pub fn finish<B: BackendProvider, P: SchedulingPolicy>(e: &mut Engine<B, P>, start: u64) {
        for tick in start..start + 1000 {
            e.tick(tick).unwrap();
            e.check_invariants().unwrap();
            if e.is_idle() {
                return;
            }
        }
        panic!("scheduler did not finish");
    }

    pub fn timed_engine(config: RuntimeConfig, elapsed: u64) -> Engine<TimedBackend> {
        let b = backend();
        let m = support::model(ModelId::ONE);
        Engine::new(
            TimedBackend {
                inner: b,
                elapsed,
                held: false,
            },
            m,
            PrecisionPlan::f32(),
            &registry(),
            config,
        )
        .unwrap()
    }

    pub struct ForgedPolicy {
        pub reject: bool,
    }

    impl SchedulingPolicy for ForgedPolicy {
        type Workspace = ();
        fn plan(
            &self,
            ready: &[ReadyWork],
            resources: &ResourceSnapshot,
            now: u64,
            decision: DecisionId,
            step: StepId,
        ) -> Result<SchedulingDecision> {
            if self.reject {
                return Ok(SchedulingDecision {
                    window: None,
                    id: decision,
                    step: None,
                    deferred: vec![DeferredWork {
                        request: ready[0].request,
                        reason: DeferReason::AtomicCostLimit,
                        required: u64::MAX,
                        available: 1,
                    }],
                    selected: vec![],
                });
            }
            let mut d =
                infer_scheduler::CostAwarePolicy.plan(ready, resources, now, decision, step)?;
            d.step.as_mut().unwrap().cost.gpu_us = 0;
            Ok(d)
        }
    }
}

use fixtures::*;

#[test]
fn admission_quota_is_transactional_and_running_cancel_holds_reservation() {
    let mut config = RuntimeConfig::default();
    config.admission.default_tenant.max_active_requests = 1;
    let mut e = engine(config);
    e.submit(request(1, 3)).unwrap();
    let pages = e.inspect().state.allocated_pages;
    assert!(
        e.submit(request(2, 3))
            .unwrap_err()
            .message
            .contains("TenantRequests")
    );
    assert!(e.request(RequestId::new(2).unwrap()).is_err());
    assert_eq!(e.inspect().state.allocated_pages, pages);
    e.cancel(RequestId::new(1).unwrap()).unwrap();
    assert_eq!(e.inspect().state.allocated_pages, 0);
    e.submit(request(2, 3)).unwrap();
    e.tick(0).unwrap();
    let running_pages = e.inspect().state.allocated_pages;
    assert!(running_pages > 0);
    e.cancel(RequestId::new(2).unwrap()).unwrap();
    assert!(e.submit(request(3, 3)).is_err());
    assert_eq!(e.inspect().state.allocated_pages, running_pages);
    e.tick(1).unwrap();
    e.submit(request(3, 3)).unwrap();
    finish(&mut e, 2);
    assert_eq!(e.inspect().state.allocated_pages, 0);
}

#[test]
fn infeasible_ttft_rejection_does_not_consume_id_or_state() {
    let mut config = RuntimeConfig::default();
    config.admission.reject_infeasible_slo = true;
    config.cost_per_token_us = 100;
    let mut e = engine(config);
    let mut r = request(1, 10);
    r.qos.ttft_slo_us = Some(50);
    assert!(
        e.submit(r.clone())
            .unwrap_err()
            .message
            .contains("SloInfeasible")
    );
    assert_eq!(e.inspect().active_requests, 0);
    assert_eq!(e.inspect().state.allocated_pages, 0);
    assert_eq!(e.journal().unwrap(), [] as [ReplayAction; 0]);
    r.qos.ttft_slo_us = Some(2000);
    e.submit(r).unwrap();
    assert!(
        !e.request(RequestId::new(1).unwrap())
            .unwrap()
            .admission
            .slo_at_risk
    );
    finish(&mut e, 0);
}
#[test]
fn strict_admission_also_checks_decode_tpot_feasibility() {
    let mut config = RuntimeConfig::default();
    config.admission.reject_infeasible_slo = true;
    config.cost_per_token_us = 100;
    let mut e = engine(config);
    let mut r = request(1, 3);
    r.qos.tpot_slo_us = Some(10);
    assert!(
        e.submit(r.clone())
            .unwrap_err()
            .message
            .contains("SloInfeasible")
    );
    assert_eq!(e.inspect().state.allocated_pages, 0);
    r.qos.tpot_slo_us = Some(200);
    e.submit(r).unwrap();
    finish(&mut e, 0);
}

struct CustomAdmission(infer_scheduler::ResourceAdmission);
impl AdmissionPolicy for CustomAdmission {
    fn identity(&self) -> &'static str {
        "test-custom-admission-v1"
    }
    fn check(&self, input: &AdmissionInput<'_>) -> Result<AdmissionDecision> {
        self.0.check(input)
    }
}
#[test]
fn admission_provider_is_installed_before_requests_and_bound_to_checkpoint() {
    let mut e = engine(RuntimeConfig::default())
        .with_admission_policy(CustomAdmission(
            infer_scheduler::ResourceAdmission::new(AdmissionConfig::default()).unwrap(),
        ))
        .unwrap();
    e.submit(request(1, 3)).unwrap();
    let snapshot = e.snapshot().unwrap();
    assert_eq!(
        snapshot.admission_provider_identity,
        "test-custom-admission-v1"
    );
    assert!(Engine::restore(backend(), &registry(), snapshot.clone()).is_err());
    let b = backend();
    let costs = infer_scheduler::CalibratedCosts::new(
        format!("{}:{}", b.description().identity, snapshot.program.id),
        snapshot.config.cost_model.clone(),
    )
    .unwrap();
    let mut restored = Engine::restore_with_planning(
        b,
        &registry(),
        snapshot,
        infer_workloads::NativeWorkloads,
        costs,
        CustomAdmission(
            infer_scheduler::ResourceAdmission::new(AdmissionConfig::default()).unwrap(),
        ),
    )
    .unwrap();
    finish(&mut restored, 0);
    assert!(
        restored
            .with_admission_policy(CustomAdmission(
                infer_scheduler::ResourceAdmission::new(AdmissionConfig::default()).unwrap()
            ))
            .is_err()
    );
}

#[test]
fn mixed_decode_prefill_executes_without_changing_generated_tokens() {
    let mut config = RuntimeConfig {
        max_num_batched_tokens: 4,
        ..Default::default()
    };
    config.scheduler.prefill_chunk_tokens = 2;
    let mut e = engine(config);
    e.submit(request(1, 3)).unwrap();
    e.tick(0).unwrap();
    e.tick(1).unwrap();
    e.submit(request(2, 25)).unwrap();
    e.tick(2).unwrap();
    let step = e.decisions().back().unwrap().step.as_ref().unwrap();
    assert_eq!(step.role, ExecutionRole::Mixed);
    assert!(
        step.work
            .iter()
            .any(|w| w.request.get() == 1 && w.role == ExecutionRole::Decode)
    );
    assert!(
        step.work.iter().any(|w| w.request.get() == 2
            && w.role == ExecutionRole::Prefill
            && w.token_count == 2)
    );
    finish(&mut e, 3);
    let mut baseline = engine(RuntimeConfig {
        max_num_seqs: 1,
        ..Default::default()
    });
    baseline.submit(request(1, 3)).unwrap();
    baseline.submit(request(2, 25)).unwrap();
    finish(&mut baseline, 0);
    for id in [1, 2] {
        let id = RequestId::new(id).unwrap();
        assert_eq!(
            e.request(id).unwrap().completed.as_ref().unwrap().output,
            baseline
                .request(id)
                .unwrap()
                .completed
                .as_ref()
                .unwrap()
                .output
        );
    }
    assert_eq!(e.inspect().state.allocated_pages, 0);
}

#[test]
fn tpot_target_tracks_last_token_instead_of_acceptance_time() {
    let mut e = engine(RuntimeConfig::default());
    let mut r = request(1, 3);
    r.qos.ttft_slo_us = Some(100);
    r.qos.tpot_slo_us = Some(5);
    e.submit(r).unwrap();
    e.tick(0).unwrap();
    let (_, snapshot) = e.quiesce(10).unwrap();
    assert!(snapshot.is_some());
    e.submit(request(2, 30)).unwrap();
    e.tick(11).unwrap();
    let evidence = e
        .decisions()
        .back()
        .unwrap()
        .selected
        .iter()
        .find(|s| s.request.get() == 1)
        .unwrap();
    assert_eq!(evidence.role, ExecutionRole::Decode);
    assert_eq!(evidence.target_us, Some(15));
    assert_eq!(evidence.slack_us, Some(3));
    assert_eq!(evidence.reason, SelectionReason::UrgentSlo);
    finish(&mut e, 12);
}

#[test]
fn singleton_larger_than_quantum_makes_progress_with_explicit_overrun() {
    let mut e = engine(RuntimeConfig {
        gpu_budget_us: 1,
        cost_per_token_us: 100,
        ..Default::default()
    });
    e.submit(request(1, 3)).unwrap();
    finish(&mut e, 0);
    assert!(
        e.decisions()
            .iter()
            .filter_map(|d| d.step.as_ref())
            .all(|s| s.quantum_overrun && s.work.len() == 1 && s.work[0].token_count == 1)
    );
    assert!(
        e.request(RequestId::new(1).unwrap())
            .unwrap()
            .completed
            .as_ref()
            .unwrap()
            .measurement
            .successful
    );
}
#[test]
fn logical_page_pressure_recomputes_and_replays_without_losing_generated_tokens() {
    let config = RuntimeConfig {
        num_gpu_blocks: 3,
        block_size: 4,
        max_num_batched_tokens: 2,
        max_num_seqs: 2,
        ..Default::default()
    };
    let mut e = engine(config.clone());
    e.submit(request(1, 3)).unwrap();
    e.submit(request(2, 3)).unwrap();
    assert_eq!(e.inspect().state.allocated_pages, 0);
    finish(&mut e, 0);
    assert!(e.inspect().preemptions > 0);
    assert_eq!(e.inspect().state.allocated_pages, 0);
    let mut baseline = engine(RuntimeConfig::default());
    baseline.submit(request(1, 3)).unwrap();
    baseline.submit(request(2, 3)).unwrap();
    finish(&mut baseline, 0);
    for id in [1, 2] {
        let id = RequestId::new(id).unwrap();
        assert_eq!(
            e.request(id).unwrap().completed.as_ref().unwrap().output,
            baseline
                .request(id)
                .unwrap()
                .completed
                .as_ref()
                .unwrap()
                .output
        );
    }
    let journal = e.journal().unwrap();
    let mut replay = engine(config);
    replay.replay(&journal).unwrap();
    assert_eq!(e.decisions(), replay.decisions());
    assert_eq!(e.inspect().preemptions, replay.inspect().preemptions);
    assert!(e.snapshot().is_ok());
}

#[test]
fn provider_cannot_underreport_cost_or_forge_permanent_rejection() {
    for reject in [false, true] {
        let b = backend();
        let m = support::model(ModelId::ONE);
        let mut e = Engine::with_policy(
            b,
            m,
            PrecisionPlan::f32(),
            &registry(),
            RuntimeConfig::default(),
            ForgedPolicy { reject },
        )
        .unwrap();
        e.submit(request(1, 3)).unwrap();
        let pages = e.inspect().state.allocated_pages;
        assert_eq!(e.tick(0).unwrap_err().code, ErrorCode::Invariant);
        assert_eq!(
            e.request(RequestId::new(1).unwrap()).unwrap().status,
            RequestStatus::Runnable
        );
        assert_eq!(e.inspect().state.allocated_pages, pages);
    }
}

// Controlled timing fixtures isolate replay from machine timing variability.
// Real Host and Metal measurements are covered by their backend integration tests.
struct TimedBackend {
    held: bool,
    inner: ProtocolBackend,
    elapsed: u64,
}
struct TimedTicket {
    inner: <ProtocolBackend as BackendProvider>::Ticket,
    done: bool,
}
impl BackendProvider for TimedBackend {
    type Ticket = TimedTicket;
    fn description(&self) -> &BackendDescription {
        self.inner.description()
    }
    fn reserve_state(
        &mut self,
        state: StateId,
        request: infer_spi::StateReservation<'_>,
    ) -> Result<()> {
        self.inner.reserve_state(state, request)
    }
    fn recycle_output(&mut self, state: StateId, output: ModelOutput) -> Result<()> {
        self.inner.recycle_output(state, output)
    }
    fn recycle_batch(&mut self, outputs: Vec<TaskOutput>) -> Result<()> {
        self.inner.recycle_batch(outputs)
    }
    fn reset_state(&mut self, state: StateId) -> Result<()> {
        self.inner.reset_state(state)
    }
    fn release_state(&mut self, state: StateId) -> Result<()> {
        self.inner.release_state(state)
    }
    fn reuse_prefix(
        &mut self,
        state: StateId,
        tokens: &TokenBuffer,
        maximum: usize,
    ) -> Result<usize> {
        self.inner.reuse_prefix(state, tokens, maximum)
    }
    fn capture_execution_state(&mut self) -> Result<Option<Vec<u8>>> {
        self.inner.capture_execution_state()
    }
    fn restore_execution_state(&mut self, state: Option<&[u8]>) -> Result<()> {
        self.inner.restore_execution_state(state)
    }
    fn validate_state_ownership(&self, states: &[(StateId, usize, usize)]) -> Result<()> {
        self.inner.validate_state_ownership(states)
    }
    fn validate_program(&self, m: &ModelIr, p: &ExecutionProgram) -> Result<()> {
        self.inner.validate_program(m, p)
    }
    fn execution_graph(&self, model: &ModelIr) -> Result<DataflowGraph> {
        self.inner.execution_graph(model)
    }
    fn submit(
        &mut self,
        p: &ExecutionProgram,
        s: &Arc<StepPlan>,
        t: &[ExecutionTask],
    ) -> Result<Self::Ticket> {
        Ok(TimedTicket {
            inner: self.inner.submit(p, s, t)?,
            done: false,
        })
    }
    fn poll(&mut self, t: &mut Self::Ticket) -> Result<Option<Vec<TaskOutput>>> {
        if self.held {
            return Ok(None);
        }
        let result = self.inner.poll(&mut t.inner)?;
        t.done = result.is_some();
        Ok(result)
    }
    fn completion_timing(&self, t: &Self::Ticket) -> Option<ExecutionTiming> {
        t.done.then_some(ExecutionTiming {
            elapsed_us: self.elapsed,
            // The source has to match the declared backend kind or the engine discards the sample.
            source: TimingSource::CudaGpu,
        })
    }
}
#[test]
fn a_measured_completion_keeps_the_batch_prepared_for_it() {
    let config = RuntimeConfig {
        max_num_batched_tokens: 4,
        ..Default::default()
    };
    let mut engine = timed_engine(config, 800);
    for id in 1..=3 {
        engine.submit(request(id, 3)).unwrap();
    }
    engine.backend_mut().held = true;
    engine.tick(0).unwrap();
    for round in 0..2 {
        let now = round * 2 + 1;
        engine.backend_mut().held = true;
        engine.tick(now).unwrap();
        assert!(engine.inspect().cpu.prepared_next, "round {round}");
        // The sample lands in the tick that dispatches; it is applied only on the next one.
        engine.backend_mut().held = false;
        engine.tick(now + 1).unwrap();
    }
    let cpu = engine.inspect().cpu;
    assert!(engine.inspect().cost_model.observations > 0);
    assert!(cpu.prepared_dispatched > 0);
    assert_eq!(cpu.prepared_discarded, 0);
}
#[test]
fn measured_cost_feedback_is_replayed_and_checkpointed_deterministically() {
    let config = RuntimeConfig {
        max_num_batched_tokens: 4,
        gpu_budget_us: 200,
        ..Default::default()
    };
    let mut original = timed_engine(config.clone(), 800);
    original.submit(request(1, 3)).unwrap();
    original.submit(request(2, 25)).unwrap();
    original.tick(0).unwrap();
    let (_, checkpoint) = original.quiesce(1).unwrap();
    let checkpoint = checkpoint.unwrap();
    assert_eq!(checkpoint.pending_cost_observations.len(), 1);
    let mut restored = Engine::restore(
        TimedBackend {
            inner: backend(),
            elapsed: 800,
            held: false,
        },
        &registry(),
        checkpoint,
    )
    .unwrap();
    finish(&mut original, 2);
    finish(&mut restored, 2);
    assert_eq!(original.decisions(), restored.decisions());
    assert_eq!(original.inspect().cost_model, restored.inspect().cost_model);
    assert_eq!(
        original.inspect().cost_model.last_source,
        Some(TimingSource::CudaGpu)
    );
    assert!(original.inspect().cost_model.observations > 0);
    let journal = original.journal().unwrap();
    assert!(
        journal
            .iter()
            .any(|a| matches!(a, ReplayAction::CostFeedback(_)))
    );
    let mut replay = timed_engine(config, 8_000_000);
    replay.replay(&journal).unwrap();
    assert_eq!(original.decisions(), replay.decisions());
    assert_eq!(original.inspect().cost_model, replay.inspect().cost_model);
    for id in [1, 2] {
        let id = RequestId::new(id).unwrap();
        assert_eq!(
            original.request(id).unwrap().completed,
            replay.request(id).unwrap().completed
        );
        assert_eq!(
            original.request(id).unwrap().completed,
            restored.request(id).unwrap().completed
        );
    }
}

#[test]
fn memory_blocked_decode_preempts_even_when_another_request_is_feasible() {
    let mut config = RuntimeConfig {
        num_gpu_blocks: 3,
        block_size: 4,
        max_num_seqs: 1,
        max_num_batched_tokens: 6,
        ..Default::default()
    };
    config.scheduler.prefill_chunk_tokens = 6;
    config.scheduler.max_wait_us = 4;
    let mut e = engine(config);
    let mut first = request(1, 4);
    first.workload = Workload::Generate { max_new_tokens: 2 };
    first.qos.tenant = "decode".into();
    let mut second = request(2, 8);
    second.workload = Workload::Generate { max_new_tokens: 2 };
    second.qos.tenant = "prefill".into();
    second.qos.weight = 10;
    e.submit(first.clone()).unwrap();
    e.tick(0).unwrap();
    e.quiesce(1).unwrap();
    assert_eq!(e.request(first.id).unwrap().generated.len(), 1);
    e.submit(second.clone()).unwrap();
    // The higher-weight newcomer receives six prefill tokens and owns two pages.
    // Its final two tokens fit there, but the aged decode needs one more page.
    e.tick(2).unwrap();
    e.quiesce(3).unwrap();
    assert_eq!(e.inspect().state.free_pages, 0);
    assert_eq!(e.request(second.id).unwrap().prefill_done, 6);
    assert_eq!(e.inspect().preemptions, 0);
    e.tick(4).unwrap();
    assert_eq!(e.request(second.id).unwrap().preemptions, 1);
    assert!(
        e.decisions()
            .back()
            .unwrap()
            .deferred
            .iter()
            .any(|deferred| deferred.request == second.id
                && deferred.reason == DeferReason::PreemptionFocus { request: first.id })
    );
    assert_matches!(
        e.request(first.id).unwrap().status,
        RequestStatus::Running { .. }
    );
    finish(&mut e, 5);
    assert_eq!(e.inspect().state.allocated_pages, 0);
    let mut baseline = engine(RuntimeConfig::default());
    baseline.submit(first.clone()).unwrap();
    baseline.submit(second.clone()).unwrap();
    finish(&mut baseline, 0);
    for id in [first.id, second.id] {
        assert_eq!(
            e.request(id).unwrap().completed.as_ref().unwrap().output,
            baseline
                .request(id)
                .unwrap()
                .completed
                .as_ref()
                .unwrap()
                .output
        );
    }
}

/// A preempted request replays its output after its prompt, and that output is plain text.
#[test]
fn output_replayed_after_a_preemption_carries_no_media() -> Result<()> {
    let mut config = RuntimeConfig {
        num_gpu_blocks: 4,
        block_size: 4,
        ..Default::default()
    };
    config.scheduler.max_wait_us = 1;
    let backend = PressureBackend {
        inner: backend().multimodal(),
        blocked: BTreeSet::new(),
    };
    let mut engine = Engine::new(
        backend,
        support::model(ModelId::ONE),
        PrecisionPlan::f32(),
        &registry(),
        config,
    )?;
    let ids = [1, 2];
    for id in ids {
        let mut asked = request(id, 4);
        asked.workload = Workload::Generate { max_new_tokens: 8 };
        let RequestInput::Sequence { media, .. } = &mut asked.input else {
            return Err(Error::invariant("expected a token sequence"));
        };
        media.push(MediaInput {
            id: MediaId::ONE,
            modality: Modality::Image,
            content_digest: "fixture".into(),
            item: Some(MediaItem {
                modality: Modality::Image,
                pixels: Arc::<[f32]>::from([0.5]).into(),
                grid: (1, 1, 1),
                span: 0..1,
            }),
        });
        engine.submit(asked)?;
    }
    for now in 0..200 {
        if engine.is_idle() {
            break;
        }
        engine.tick(now)?;
    }
    assert!(engine.inspect().preemptions > 0);
    for id in ids {
        assert_eq!(engine.request(RequestId::new(id)?)?.generated.len(), 8);
    }
    Ok(())
}

/// Only prompt steps carry the media plan, so a preempted media request that resumes from a cached
/// prefix must run a prompt token again; a text request may resume right after its prompt.
#[test]
fn a_resumed_media_request_keeps_a_prompt_token_to_run() -> Result<()> {
    const PROMPT: usize = 4;
    for with_media in [false, true] {
        let mut engine = Engine::new(
            backend().multimodal(),
            support::model(ModelId::ONE),
            PrecisionPlan::f32(),
            &registry(),
            RuntimeConfig::default(),
        )?;
        let mut asked = request(1, PROMPT);
        asked.workload = Workload::Generate { max_new_tokens: 4 };
        if with_media && let RequestInput::Sequence { media, .. } = &mut asked.input {
            media.push(MediaInput {
                id: MediaId::ONE,
                modality: Modality::Image,
                content_digest: "fixture".into(),
                item: Some(MediaItem {
                    modality: Modality::Image,
                    pixels: Arc::<[f32]>::from([0.5]).into(),
                    grid: (1, 1, 1),
                    span: 0..1,
                }),
            });
        }
        engine.submit(asked.clone())?;
        engine.tick(0)?;
        engine.quiesce(1)?;
        let record = engine.request(asked.id)?;
        assert!(record.context.len() > PROMPT);
        let kept = usize::from(with_media);
        assert_eq!(record.reusable_prefix_limit(), PROMPT - kept);
    }
    Ok(())
}

#[test]
fn media_payload_remains_available_and_charged_when_prefill_is_replayed() -> Result<()> {
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    let mut config = RuntimeConfig {
        num_gpu_blocks: 3,
        block_size: 4,
        max_num_seqs: 1,
        max_num_batched_tokens: 6,
        ..Default::default()
    };
    config.scheduler.prefill_chunk_tokens = 6;
    config.scheduler.max_wait_us = 4;
    let model = support::model(ModelId::ONE);
    let backend = backend().multimodal();
    let media_tasks = backend.media_tasks();
    let mut engine = Engine::new(backend, model, PrecisionPlan::f32(), &registry(), config)?;
    let mut first = request(1, 4);
    first.workload = Workload::Generate { max_new_tokens: 2 };
    first.qos.tenant = "decode".into();
    let mut second = request(2, 8);
    second.workload = Workload::Generate { max_new_tokens: 2 };
    second.qos.tenant = "prefill".into();
    second.qos.weight = 10;
    let pixels: Arc<[f32]> = Arc::from(vec![0.5; 32_768]);
    let RequestInput::Sequence { media, .. } = &mut second.input else {
        return Err(Error::invariant("expected a token sequence"));
    };
    media.push(MediaInput {
        id: MediaId::ONE,
        modality: Modality::Image,
        content_digest: "fixture".into(),
        item: Some(MediaItem {
            modality: Modality::Image,
            pixels: pixels.clone().into(),
            grid: (1, 1, 1),
            span: 0..1,
        }),
    });
    engine.submit(first)?;
    engine.tick(0)?;
    engine.quiesce(1)?;
    let retained_before_media = engine.inspect().cpu.retained_host_bytes;
    engine.submit(second.clone())?;
    let retained_with_media = engine.inspect().cpu.retained_host_bytes;
    assert!(retained_with_media >= retained_before_media + pixels.len() * size_of::<f32>());
    engine.tick(2)?;
    engine.poll_completed(3)?;
    assert_eq!(engine.request(second.id)?.prefill_done, 6);
    let initial_tasks = media_tasks.load(Ordering::Relaxed);
    assert!(initial_tasks > 0);
    engine.tick(4)?;
    let replaying = engine.request(second.id)?;
    assert_eq!(replaying.preemptions, 1);
    assert_eq!(replaying.prefill_done, 0);
    assert_eq!(
        replaying.media.as_ref().unwrap().items()[0]
            .pixels
            .patches()
            .unwrap(),
        pixels.as_ref()
    );
    assert!(replaying.byte_lease.is_some());
    assert!(engine.inspect().cpu.retained_host_bytes >= retained_with_media);
    finish(&mut engine, 5);
    assert!(media_tasks.load(Ordering::Relaxed) > initial_tasks);
    assert!(
        engine
            .request(second.id)?
            .completed
            .as_ref()
            .unwrap()
            .measurement
            .successful
    );
    Ok(())
}

#[test]
fn a_media_prompt_looks_up_its_prefix_by_content_identity() -> Result<()> {
    use std::sync::Arc;

    let backend = backend().multimodal().with_cached_prefix(4);
    let lookups = backend.prefix_lookups();
    let model = support::model(ModelId::ONE);
    let mut engine = Engine::new(
        backend,
        model,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig {
            block_size: 4,
            ..Default::default()
        },
    )?;
    let tokens: Vec<u32> = (0..12_u32).map(|i| i % 5 + 1).collect();
    let item = MediaItem {
        modality: Modality::Audio,
        pixels: Arc::<[f32]>::from(vec![0.5; 8]).into(),
        grid: (1, 2, 4),
        span: 2..8,
    };
    let mut req = request(7, 4);
    req.input = RequestInput::Sequence {
        tokens: tokens.clone().into(),
        media: vec![MediaInput {
            id: MediaId::ONE,
            modality: Modality::Audio,
            content_digest: "sha256:clip".into(),
            item: Some(item.clone()),
        }],
    };
    engine.submit(req)?;
    finish(&mut engine, 1);
    let expected = MediaPlan::from_items(&tokens.clone().into(), [(item, "sha256:clip")])?;
    let seen = lookups.lock().map_err(|_| Error::invariant("lookup log"))?;
    assert_eq!(
        seen.first().map(Vec::as_slice),
        Some(&expected.identity()[..]),
        "a media prompt must look up its prefix by token and media identity"
    );
    assert_ne!(expected.identity()[2..8], tokens[2..8]);
    let cached = engine
        .request(RequestId::new(7).unwrap())?
        .completed
        .as_ref()
        .map(|done| done.measurement.cached_tokens);
    assert_eq!(cached, Some(4));
    Ok(())
}

#[test]
fn bounded_runtime_window_uses_remaining_ttft_service() -> Result<()> {
    let mut config = RuntimeConfig {
        candidate_limit: 1,
        max_num_batched_tokens: 1,
        cost_per_token_us: 250,
        ..RuntimeConfig::default()
    };
    config.scheduler.prefill_chunk_tokens = 1;
    let mut e = engine(config);
    let mut short = request(1, 2);
    short.qos.ttft_slo_us = Some(20_000);
    let mut long = request(2, 100);
    long.qos.ttft_slo_us = Some(30_000);
    e.submit(short)?;
    e.submit(long)?;
    e.tick(0)?;
    let selected = e
        .decisions()
        .back()
        .and_then(|decision| decision.selected.first())
        .ok_or_else(|| Error::invariant("missing first selection"))?;
    assert_eq!(selected.request, RequestId::new(2)?);
    e.check_invariants()
}

struct PressureBackend {
    inner: ProtocolBackend,
    blocked: BTreeSet<StateId>,
}
impl BackendProvider for PressureBackend {
    type Ticket = <ProtocolBackend as BackendProvider>::Ticket;
    fn description(&self) -> &BackendDescription {
        self.inner.description()
    }
    fn execution_graph(&self, model: &ModelIr) -> Result<DataflowGraph> {
        self.inner.execution_graph(model)
    }
    fn validate_program(&self, model: &ModelIr, program: &ExecutionProgram) -> Result<()> {
        self.inner.validate_program(model, program)
    }
    fn reserve_state(
        &mut self,
        state: StateId,
        request: infer_spi::StateReservation<'_>,
    ) -> Result<()> {
        self.inner.reserve_state(state, request)
    }
    fn reset_state(&mut self, state: StateId) -> Result<()> {
        self.inner.reset_state(state)
    }
    fn release_state(&mut self, state: StateId) -> Result<()> {
        self.inner.release_state(state)
    }
    fn reuse_prefix(
        &mut self,
        state: StateId,
        tokens: &TokenBuffer,
        maximum: usize,
    ) -> Result<usize> {
        self.inner.reuse_prefix(state, tokens, maximum)
    }
    fn submit(
        &mut self,
        program: &ExecutionProgram,
        step: &Arc<StepPlan>,
        tasks: &[ExecutionTask],
    ) -> Result<Self::Ticket> {
        // Only prompt tokens may arrive with media, as a real backend's media path requires.
        for task in tasks {
            if let Some(media) = &task.media
                && task
                    .tokens
                    .delta(media.prompt().len())
                    .is_ok_and(|output| !output.is_empty())
            {
                return Err(Error::invariant("media task past its prompt"));
            }
        }
        self.inner.submit(program, step, tasks)
    }
    fn poll(&mut self, ticket: &mut Self::Ticket) -> Result<Option<Vec<TaskOutput>>> {
        self.inner.poll(ticket)
    }
    fn free_state_bytes(&self) -> Result<Option<u64>> {
        Ok((!self.blocked.is_empty()).then_some(0))
    }
    fn state_page_growth(&self, state: StateId) -> Result<Option<PageGrowth>> {
        Ok(self.blocked.contains(&state).then_some(PageGrowth {
            block_size: 1,
            allocated_pages: usize::MAX,
            bytes_per_page: 1,
            cow_tail: true,
        }))
    }
}

#[test]
fn all_blocked_priority_candidates_do_not_hide_a_feasible_request() -> Result<()> {
    let b = PressureBackend {
        inner: backend().described(|facts| facts.features = support::features(&[])),
        blocked: BTreeSet::new(),
    };
    let mut e = Engine::new(
        b,
        support::model(ModelId::ONE),
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig {
            candidate_limit: 2,
            ..RuntimeConfig::default()
        },
    )?;
    for id in 1..=3 {
        e.submit(request(id, 3))?;
    }
    for id in 1..=2 {
        let state = e
            .request(RequestId::new(id)?)?
            .state
            .ok_or_else(|| Error::invariant("missing request state"))?;
        e.backend_mut().blocked.insert(state);
    }
    e.tick(0)?;
    assert!(
        e.decisions()
            .back()
            .is_some_and(|decision| decision.step.is_none())
    );
    e.tick(1)?;
    assert!(e.decisions().back().is_some_and(|decision| {
        decision
            .selected
            .iter()
            .any(|selected| selected.request.get() == 3)
    }));
    assert!(e.inspect().inflight_step.is_some());
    e.check_invariants()
}

#[test]
fn continuous_calibration_covers_the_queue_and_resumes_its_checkpoint_cursor() -> Result<()> {
    let mut config = RuntimeConfig::default();
    config.cpu.maintenance_items = 1;
    let mut original = engine(config);
    for id in 1..=4 {
        let mut r = request(id, 16);
        r.qos.ttft_slo_us = Some(100_000);
        original.submit(r)?;
    }
    let snapshot = original.snapshot()?;
    let query = CostQuery::from_unit(
        snapshot.program.id,
        snapshot.program.backend,
        ExecutionRole::Prefill,
        1,
        1,
        CostEstimate {
            gpu_us: snapshot.config.cost_per_token_us,
            workspace_bytes: snapshot.program.workspace_bytes,
            ..Default::default()
        },
    );
    let feedback = ReplayAction::CostFeedback(CostObservation {
        step: StepId::ONE,
        work: vec![query].into(),
        timing: ExecutionTiming {
            elapsed_us: 100,
            source: TimingSource::CudaGpu,
        },
    });
    original.replay(from_ref(&feedback))?;
    original.poll_completed(1)?;
    let checkpoint = original.snapshot()?;
    assert_eq!(checkpoint.priority_cursor, Some(RequestId::ONE));
    let mut restored = Engine::restore(backend(), &registry(), checkpoint.clone())?;
    for tick in 2..=4 {
        for e in [&mut original, &mut restored] {
            e.replay(from_ref(&feedback))?;
            e.poll_completed(tick)?;
        }
        let a = original.snapshot()?;
        let b = restored.snapshot()?;
        assert_eq!(a.priority_cursor, Some(RequestId::new(tick)?));
        assert_eq!(a.priority_cursor, b.priority_cursor);
        assert_eq!(a.priority_sweep_epoch, 1);
        assert_eq!(a.queues, b.queues);
    }
    original.poll_completed(5)?;
    let finished = original.snapshot()?;
    assert_eq!(finished.priority_cursor, None);
    assert_eq!(finished.priority_epoch, 1);
    assert_eq!(finished.cost_epoch, 4);
    original.poll_completed(6)?;
    assert_eq!(original.snapshot()?.priority_cursor, Some(RequestId::ONE));
    let mut corrupted = checkpoint;
    corrupted.priority_sweep_epoch = corrupted.cost_epoch + 1;
    assert!(Engine::restore(backend(), &registry(), corrupted).is_err());
    Ok(())
}

#[test]
fn cold_backend_concurrency_reaches_engine_before_resources_are_sized() {
    let ir = support::model(ModelId::ONE);
    let profile: ExecutionProfileInspection = serde_json::from_value(serde_json::json!({
        "prefill_width":64,"batch_width":1,"draft_depth":0,"automatic_prefill":true,
        "arena_budget_bytes":1,"concurrency":{"memory_bound":48,"roofline_bound":32,"selected":32}
    }))
    .unwrap();
    let backend = ProtocolBackend::new(64, 32, &ir)
        .unwrap()
        .with_profile(profile);
    let mut e = Engine::new(
        backend,
        ir,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig::default(),
    )
    .unwrap();
    assert_eq!(e.config().max_num_seqs, 32);
    for id in 1..=32 {
        e.submit(request(id, 1)).unwrap();
    }
    finish(&mut e, 0);
    assert_eq!(e.inspect().active_requests, 0);
    e.check_invariants().unwrap();
}

#[test]
fn a_prefix_boundary_ends_one_prompt_chunk_on_a_page_and_asks_to_keep_it() {
    let backend = backend();
    let published = backend.published_prefixes();
    let model = support::model(ModelId::ONE);
    let mut e = Engine::new(
        backend,
        model,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig::default(),
    )
    .unwrap();
    let page = e.config().block_size;
    for (boundary, valid) in [(0, false), (100, false), (2 * page + 3, true)] {
        let mut shared = request(1, 100);
        shared.prefix_boundary = Some(boundary);
        assert_eq!(e.submit(shared).is_ok(), valid, "boundary {boundary}");
    }
    finish(&mut e, 1);
    // The boundary rounds down to whole pages; the chunk ends there and nowhere else asks.
    assert_eq!(*published.lock().unwrap(), vec![2 * page]);
    e.submit(request(2, 100)).unwrap();
    finish(&mut e, 2000);
    assert_eq!(published.lock().unwrap().len(), 1);
    let output = |id| {
        e.request(RequestId::new(id).unwrap())
            .unwrap()
            .completed
            .as_ref()
            .and_then(|done| done.output.clone())
    };
    // Splitting the prompt at the boundary does not change what the request produces.
    assert!(output(1).is_some());
    assert_eq!(output(1), output(2));
}

#[test]
fn prompt_chunks_before_a_prefix_boundary_name_it() {
    let backend = backend();
    let next = backend.next_prefixes();
    let mut e = Engine::new(
        backend,
        support::model(ModelId::ONE),
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig {
            max_num_batched_tokens: 32,
            ..RuntimeConfig::default()
        },
    )
    .unwrap();
    let page = e.config().block_size;
    let stop = 90 / page * page;
    let mut shared = request(1, 100);
    shared.prefix_boundary = Some(90);
    e.submit(shared).unwrap();
    finish(&mut e, 1);
    let next = next.lock().unwrap().clone();
    // A chunk that ends before the boundary announces it, so its backend can keep the rows the
    // snapshot will copy; the chunk that reaches it and those behind it have nothing ahead.
    assert!(next.iter().filter(|(end, _)| *end < stop).count() >= 2);
    for (end, boundary) in next {
        assert_eq!(boundary, (end < stop).then_some(stop), "chunk end {end}");
    }
}

#[test]
fn a_backend_that_snapshots_inside_a_chunk_keeps_the_boundary_without_ending_the_chunk() {
    let run = |inside: bool| {
        let backend = if inside {
            backend().with_snapshots_inside_chunk()
        } else {
            backend()
        };
        let (published, chunks) = (backend.published_prefixes(), backend.chunk_ends());
        let mut e = Engine::new(
            backend,
            support::model(ModelId::ONE),
            PrecisionPlan::f32(),
            &registry(),
            RuntimeConfig::default(),
        )
        .unwrap();
        let page = e.config().block_size;
        let mut shared = request(1, 100);
        shared.prefix_boundary = Some(3 * page + 3);
        e.submit(shared).unwrap();
        finish(&mut e, 1);
        let output = e
            .request(RequestId::new(1).unwrap())
            .unwrap()
            .completed
            .as_ref()
            .and_then(|done| done.output.clone());
        let published = published.lock().unwrap().clone();
        let chunks = chunks.lock().unwrap().clone();
        (page, published, chunks, output)
    };
    let (page, split_published, split_chunks, split_output) = run(false);
    let (_, published, chunks, output) = run(true);
    let stop = 3 * page;
    assert_eq!(split_published, vec![stop]);
    // Splitting ends a chunk at the boundary; running through it does not, and never takes more
    // chunks. The boundary is off the regular chunk grid, so only the split puts a chunk end there.
    assert!(split_chunks.contains(&stop), "{split_chunks:?}");
    assert!(!chunks.contains(&stop), "{chunks:?}");
    assert!(chunks.len() <= split_chunks.len());
    assert_eq!(chunks.last(), Some(&100));
    // The same boundary is kept, from the chunk that runs through it.
    assert_eq!(published, vec![stop]);
    assert!(output.is_some());
    assert_eq!(output, split_output);
}

#[test]
fn concurrent_shared_prefix_requests_coalesce_on_leader_and_recover_if_leader_cancels() {
    let backend = backend();
    let published = backend.published_prefixes();
    let model = support::model(ModelId::ONE);
    let mut e = Engine::new(
        backend,
        model,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig::default(),
    )
    .unwrap();
    let page = e.config().block_size;
    let boundary = 2 * page + 3;
    for id in 1..=3 {
        let mut req = request(id, 100);
        req.prefix_boundary = Some(boundary);
        e.submit(req).unwrap();
    }
    finish(&mut e, 1);
    // Leader published the shared prefix first, then followers reused/completed cleanly.
    assert!(
        !published.lock().unwrap().is_empty(),
        "leader must publish shared prefix boundary"
    );
    for id in 1..=3 {
        let rec = e.request(RequestId::new(id).unwrap()).unwrap();
        assert!(rec.completed.is_some(), "request {id} must complete");
    }
    let out1 = e
        .request(RequestId::new(1).unwrap())
        .unwrap()
        .completed
        .as_ref()
        .and_then(|done| done.output.clone());
    let out2 = e
        .request(RequestId::new(2).unwrap())
        .unwrap()
        .completed
        .as_ref()
        .and_then(|done| done.output.clone());
    let out3 = e
        .request(RequestId::new(3).unwrap())
        .unwrap()
        .completed
        .as_ref()
        .and_then(|done| done.output.clone());
    assert_eq!(out1, out2);
    assert_eq!(out1, out3);
    e.check_invariants().unwrap();

    // Leader cancellation before publication must wake followers without stalling.
    let mut leader = request(10, 100);
    leader.prefix_boundary = Some(boundary);
    let mut follower = request(11, 100);
    follower.prefix_boundary = Some(boundary);
    e.submit(leader).unwrap();
    e.submit(follower).unwrap();
    let _ = e.cancel(RequestId::new(10).unwrap()).unwrap();
    finish(&mut e, 5000);
    let done = e
        .request(RequestId::new(11).unwrap())
        .unwrap()
        .completed
        .as_ref()
        .unwrap();
    assert_eq!(done.output, out1);
    e.check_invariants().unwrap();
}

#[test]
fn concurrent_divergent_suffixes_coalesce_on_longest_common_page_prefix() {
    let backend = backend();
    let published = backend.published_prefixes();
    let model = support::model(ModelId::ONE);
    let mut e = Engine::new(
        backend,
        model,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig::default(),
    )
    .unwrap();
    let page = e.config().block_size;
    // Divergent trailing user suffixes with end-of-prompt boundaries must still coalesce at
    // their exact page-aligned longest common prefix (e.g. multi-agent shared system prompt).
    let shared_len = 2 * page + 5;
    let mut prompt_a: Vec<u32> = (0..shared_len)
        .map(|i| u32::try_from(i % 7 + 1).unwrap())
        .collect();
    let mut prompt_b = prompt_a.clone();
    prompt_a.extend([9, 10, 11, 12, 13, 14]);
    prompt_b.extend([14, 13, 12, 11, 10, 9, 8]);
    let mut agent_a = request(20, 100);
    agent_a.prefix_boundary = Some(prompt_a.len() - 1);
    agent_a.input = RequestInput::Sequence {
        tokens: prompt_a.into(),
        media: Vec::new(),
    };
    let mut agent_b = request(21, 100);
    agent_b.prefix_boundary = Some(prompt_b.len() - 1);
    agent_b.input = RequestInput::Sequence {
        tokens: prompt_b.into(),
        media: Vec::new(),
    };
    e.submit(agent_a).unwrap();
    e.submit(agent_b).unwrap();
    finish(&mut e, 10_000);
    assert!(
        published.lock().unwrap().contains(&(2 * page)),
        "leader must dynamically publish the page-aligned longest common prefix ({}), saw {:?}",
        2 * page,
        *published.lock().unwrap()
    );
    assert!(
        e.request(RequestId::new(20).unwrap())
            .unwrap()
            .completed
            .is_some()
    );
    assert!(
        e.request(RequestId::new(21).unwrap())
            .unwrap()
            .completed
            .is_some()
    );
    e.check_invariants().unwrap();
}

#[test]
fn prefix_coalescing_falls_back_when_leader_stalls_but_waits_for_progressing_leader() {
    // Bounded queue wait sets stall_budget_us = max_queue_wait_us / 2 = 500us so a held leader
    // triggers fallback at t=500us without hitting queue expiry at t=1000us.
    let mut cfg = RuntimeConfig {
        max_queue_wait_us: 1_000,
        max_num_batched_tokens: 16,
        ..Default::default()
    };
    cfg.scheduler.prefill_chunk_tokens = 16;
    let mut e = timed_engine(cfg, 10);
    let page = e.config().block_size;
    let shared_len = 4 * page + 3;
    let prompt: Vec<u32> = (0..shared_len)
        .map(|i| u32::try_from(i % 7 + 1).unwrap())
        .collect();
    for id in [30_u64, 31_u64] {
        let mut req = request(id, 100);
        req.prefix_boundary = Some(prompt.len() - 1);
        req.input = RequestInput::Sequence {
            tokens: prompt.clone().into(),
            media: Vec::new(),
        };
        e.submit(req).unwrap();
    }
    // Hold the backend so leader (30) stays stuck at prefill_done=0 past stall_budget_us (500us).
    e.backend_mut().held = true;
    let _ = e.tick(0).unwrap();
    // After 500us with zero leader progress, follower (31) must fall back (no longer deferred).
    let _ = e.tick(500).unwrap();
    e.backend_mut().held = false;
    let mut t = 600_u64;
    while e.inspect().active_requests > 0 && t < 50_000 {
        let _ = e.tick(t).unwrap();
        t += 50;
    }
    assert_eq!(e.inspect().active_requests, 0);
    for id in [30_u64, 31_u64] {
        assert!(
            e.request(RequestId::new(id).unwrap())
                .unwrap()
                .completed
                .is_some(),
            "request {id} must complete after stall fallback"
        );
    }
    e.check_invariants().unwrap();
}

#[test]
fn partial_cached_header_does_not_block_longer_prefix_coalescing() {
    let backend = backend().with_published_prefix_reuse();
    let published = backend.published_prefixes();
    let model = support::model(ModelId::ONE);
    let mut cfg = RuntimeConfig::default();
    cfg.scheduler.prefill_chunk_tokens = 16;
    cfg.max_num_batched_tokens = 16;
    let mut e = Engine::new(backend, model, PrecisionPlan::f32(), &registry(), cfg).unwrap();
    let page = e.config().block_size;
    let long_shared = 5 * page;
    let base_tokens: Vec<u32> = (0..long_shared + 6)
        .map(|i| u32::try_from(i % 7 + 1).unwrap())
        .collect();
    // Warmup publishes only a short 1-page header prefix (simulating an earlier short turn).
    let mut warmup = request(40, 100);
    warmup.prefix_boundary = Some(page);
    warmup.input = RequestInput::Sequence {
        tokens: base_tokens[..page + 2].to_vec().into(),
        media: Vec::new(),
    };
    e.submit(warmup).unwrap();
    finish(&mut e, 1);
    assert!(published.lock().unwrap().contains(&page));

    // Now two concurrent long agents share the 1-page cached header PLUS 4 more shared pages.
    // Both initially hit the 1-page header, yet must still coalesce on the full 5-page prefix.
    let mut prompt_a = base_tokens[..long_shared].to_vec();
    prompt_a.extend([9, 10, 11, 12]);
    let mut prompt_b = base_tokens[..long_shared].to_vec();
    prompt_b.extend([12, 11, 10, 9, 8]);
    for (id, tokens) in [(41_u64, prompt_a), (42_u64, prompt_b)] {
        let mut req = request(id, 100);
        req.prefix_boundary = Some(tokens.len() - 1);
        req.input = RequestInput::Sequence {
            tokens: tokens.into(),
            media: Vec::new(),
        };
        e.submit(req).unwrap();
    }
    finish(&mut e, 10_000);
    assert!(
        published.lock().unwrap().contains(&long_shared),
        "leader must publish full {long_shared}-token shared prefix despite {page}-token warmup hit; saw {:?}",
        *published.lock().unwrap()
    );
    let follower_cached = e
        .request(RequestId::new(42).unwrap())
        .unwrap()
        .completed
        .as_ref()
        .unwrap()
        .measurement
        .cached_tokens;
    assert_eq!(
        follower_cached, long_shared,
        "follower must upgrade from {page}-token warmup hit to full {long_shared}-token prefix without double-counting"
    );
    e.check_invariants().unwrap();
}

#[test]
fn running_gpu_leader_exceeding_stall_budget_keeps_followers_coalesced_and_records_metrics() {
    let mut cfg = RuntimeConfig {
        max_num_batched_tokens: 16,
        ..Default::default()
    };
    cfg.scheduler.prefill_chunk_tokens = 16;
    let b = backend().with_published_prefix_reuse();
    let m = support::model(ModelId::ONE);
    let mut e = Engine::new(
        TimedBackend {
            inner: b,
            elapsed: 10,
            held: true,
        },
        m,
        PrecisionPlan::f32(),
        &registry(),
        cfg,
    )
    .unwrap();
    let page = e.config().block_size;
    let shared_len = 4 * page;
    let prompt: Vec<u32> = (0..shared_len + 4)
        .map(|i| u32::try_from(i % 7 + 1).unwrap())
        .collect();
    for id in [50_u64, 51_u64] {
        let mut req = request(id, 100);
        req.prefix_boundary = Some(prompt.len() - 1);
        req.input = RequestInput::Sequence {
            tokens: prompt.clone().into(),
            media: Vec::new(),
        };
        e.submit(req).unwrap();
    }
    // Tick 0 dispatches leader (50) on GPU (held) and defers follower (51).
    let _ = e.tick(0).unwrap();
    assert_matches!(
        e.request(RequestId::new(50).unwrap()).unwrap().status,
        RequestStatus::Running { .. }
    );
    // Advance 6 seconds (> 4s queued stall budget) while leader is actively Running on GPU:
    // follower must NOT falsely fall back because an active GPU step is not queue starvation.
    for step in 1..=6_u64 {
        let _ = e.tick(step * 1_000_000).unwrap();
    }
    assert_eq!(
        e.metrics().coalesce_fallbacks,
        0,
        "actively Running GPU leader must not trigger stall fallback"
    );
    // Release GPU and let both requests finish; follower must coalesce and hit the full prefix.
    e.backend_mut().held = false;
    let mut t = 6_000_100_u64;
    while e.inspect().active_requests > 0 && t < 6_500_000 {
        let _ = e.tick(t).unwrap();
        t += 100;
    }
    assert_eq!(e.inspect().active_requests, 0);
    let follower = e.request(RequestId::new(51).unwrap()).unwrap();
    assert_eq!(
        follower
            .completed
            .as_ref()
            .unwrap()
            .measurement
            .cached_tokens,
        shared_len
    );
    assert!(follower.coalesce_wait_us >= 6_000_000);
    assert_eq!(e.metrics().coalesce_resumes, 1);
    assert_eq!(e.metrics().coalesce_fallbacks, 0);
    assert_eq!(e.metrics().coalesce_wait.count, 1);
    e.check_invariants().unwrap();
}

#[test]
fn overshoot_running_leader_without_publish_does_not_trap_followers() {
    let mut cfg = RuntimeConfig {
        max_num_batched_tokens: 128,
        ..Default::default()
    };
    cfg.scheduler.prefill_chunk_tokens = 128;
    let mut e = timed_engine(cfg, 10);
    let page = e.config().block_size;
    let prompt: Vec<u32> = (0..4 * page + 4)
        .map(|i| u32::try_from(i % 7 + 1).unwrap())
        .collect();
    // Leader (60) has no prefix_boundary, so its single full-prompt chunk runs with publish_prefix=false.
    let mut leader = request(60, 100);
    leader.prefix_boundary = None;
    leader.input = RequestInput::Sequence {
        tokens: prompt.clone().into(),
        media: Vec::new(),
    };
    e.submit(leader).unwrap();
    e.backend_mut().held = true;
    let _ = e.tick(0).unwrap();
    assert_matches!(
        e.request(RequestId::new(60).unwrap()).unwrap().status,
        RequestStatus::Running { .. }
    );
    // Follower (61) arrives after leader is already dispatched past their shared prefix without publishing.
    let mut follower = request(61, 100);
    follower.prefix_boundary = None;
    follower.input = RequestInput::Sequence {
        tokens: prompt.into(),
        media: Vec::new(),
    };
    e.submit(follower).unwrap();
    let _ = e.tick(1_000).unwrap();
    e.backend_mut().held = false;
    let mut t = 2_000_u64;
    while e.inspect().active_requests > 0 && t < 50_000 {
        let _ = e.tick(t).unwrap();
        t += 100;
    }
    assert_eq!(e.inspect().active_requests, 0);
    assert_eq!(
        e.request(RequestId::new(61).unwrap())
            .unwrap()
            .coalesce_wait_us,
        0,
        "follower must not defer behind a running leader chunk that overshoots without publishing"
    );
    assert_eq!(e.metrics().coalesce_resumes, 0);
    assert_eq!(e.metrics().coalesce_fallbacks, 0);
    e.check_invariants().unwrap();
}

#[test]
fn follower_deadline_caps_coalesce_wait_and_records_fallback_telemetry() {
    let mut cfg = RuntimeConfig {
        max_num_batched_tokens: 16,
        ..Default::default()
    };
    cfg.scheduler.prefill_chunk_tokens = 16;
    let mut e = timed_engine(cfg, 10);
    let page = e.config().block_size;
    let prompt: Vec<u32> = (0..4 * page + 4)
        .map(|i| u32::try_from(i % 7 + 1).unwrap())
        .collect();
    let mut leader = request(70, 100);
    leader.prefix_boundary = Some(prompt.len() - 1);
    leader.input = RequestInput::Sequence {
        tokens: prompt.clone().into(),
        media: Vec::new(),
    };
    let mut follower = request(71, 100);
    follower.prefix_boundary = Some(prompt.len() - 1);
    follower.qos.deadline_us = Some(20_000);
    follower.input = RequestInput::Sequence {
        tokens: prompt.into(),
        media: Vec::new(),
    };
    e.submit(leader).unwrap();
    e.submit(follower).unwrap();
    e.backend_mut().held = true;
    let _ = e.tick(0).unwrap();
    // At half of the follower's 20ms deadline (10ms), follower must fall back even though leader is Running.
    let _ = e.tick(10_000).unwrap();
    assert_eq!(e.metrics().coalesce_fallbacks, 1);
    assert_eq!(e.metrics().coalesce_wait.count, 1);
    assert!(
        e.request(RequestId::new(71).unwrap())
            .unwrap()
            .coalesce_wait_us
            >= 10_000
    );
    e.backend_mut().held = false;
    let mut t = 10_100_u64;
    while e.inspect().active_requests > 0 && t < 19_000 {
        let _ = e.tick(t).unwrap();
        t += 100;
    }
    assert_eq!(e.inspect().active_requests, 0);
    e.check_invariants().unwrap();
}

#[test]
fn async_output_worker_multi_chunk_leader_coalesces_all_followers() {
    use std::thread::sleep;
    use std::time::Duration;
    let mut cfg = RuntimeConfig {
        max_num_batched_tokens: 16,
        ..Default::default()
    };
    cfg.scheduler.prefill_chunk_tokens = 16;
    let backend = backend().with_published_prefix_reuse();
    let model = support::model(ModelId::ONE);
    let mut e = Engine::new(backend, model, PrecisionPlan::f32(), &registry(), cfg)
        .unwrap()
        .into_threaded(32, Duration::from_secs(5))
        .unwrap();
    let page = e.config().block_size;
    let shared_len = 4 * page;
    let base: Vec<u32> = (0..shared_len)
        .map(|i| u32::try_from(i % 7 + 1).unwrap())
        .collect();
    let preparer = e.request_preparer().unwrap();
    for (idx, id) in [80_u64, 81, 82, 83].into_iter().enumerate() {
        let mut tokens = base.clone();
        tokens.extend([10 + u32::try_from(idx).unwrap(), 11, 12, 13]);
        let mut req = request(id, 100);
        req.prefix_boundary = Some(tokens.len() - 1);
        req.input = RequestInput::Sequence {
            tokens: tokens.into(),
            media: Vec::new(),
        };
        let ready_req = preparer.prepare(req).unwrap();
        let mut quote = e.admission_quote(&ready_req).unwrap();
        let bytes = loop {
            if let Some(infer_spi::ResourceReply::ReservationBytes(bytes)) = quote.poll().unwrap() {
                break bytes;
            }
            sleep(Duration::from_micros(200));
        };
        e.submit_quoted_with_trace(ready_req, bytes, None).unwrap();
    }
    let mut now = 1_u64;
    for _ in 0..40_000 {
        let _ = e.tick(now).unwrap();
        if e.is_idle() {
            break;
        }
        // Advance the logical clock past the output-stage coalescing window on every tick so
        // `schedule_next()` actively runs while the leader is parked in `Waiting(BackendBusy)`.
        now += 1_000;
    }
    assert!(
        e.is_idle(),
        "engine must complete all 4 concurrent requests"
    );
    let cached: Vec<usize> = [80_u64, 81, 82, 83]
        .into_iter()
        .map(|id| {
            e.request(RequestId::new(id).unwrap())
                .unwrap()
                .completed
                .as_ref()
                .unwrap()
                .measurement
                .cached_tokens
        })
        .collect();
    let hits = cached.iter().filter(|&&c| c == shared_len).count();
    assert_eq!(
        hits, 3,
        "exactly 3 of 4 concurrent requests must coalesce and hit full {shared_len}-token prefix under async output worker; got cached={cached:?}"
    );
    assert_eq!(e.metrics().coalesce_fallbacks, 0);
    e.check_invariants().unwrap();
}

#[test]
fn same_session_leader_is_preferred_for_workspace_prefix_coalescing() {
    let backend = backend().with_published_prefix_reuse();
    let published = backend.published_prefixes();
    let model = support::model(ModelId::ONE);
    let mut cfg = RuntimeConfig {
        max_num_batched_tokens: 16,
        ..Default::default()
    };
    cfg.scheduler.prefill_chunk_tokens = 16;
    let mut e = Engine::new(backend, model, PrecisionPlan::f32(), &registry(), cfg).unwrap();
    let page = e.config().block_size;
    // Both workspaces share the opening 2-page system header, while Workspace A shares 4 pages.
    let header: Vec<u32> = (0..2 * page)
        .map(|i| u32::try_from(i % 5 + 1).unwrap())
        .collect();
    let mut prompt_b = header.clone();
    prompt_b.extend(vec![6_u32; 2 * page + 4]);
    let mut prompt_a1 = header;
    prompt_a1.extend(vec![7_u32; 2 * page]);
    let mut prompt_a2 = prompt_a1.clone();
    prompt_a1.extend([1, 2, 3, 4]);
    prompt_a2.extend([4, 3, 2, 1]);

    let session_a = SessionId::new(10).unwrap();
    let session_b = SessionId::new(20).unwrap();
    for (id, session, tokens) in [
        (90_u64, session_b, prompt_b),
        (91_u64, session_a, prompt_a1),
        (92_u64, session_a, prompt_a2),
    ] {
        let mut req = request(id, 100);
        req.session = Some(session);
        req.prefix_boundary = Some(tokens.len() - 1);
        req.input = RequestInput::Sequence {
            tokens: tokens.into(),
            media: Vec::new(),
        };
        e.submit(req).unwrap();
    }
    finish(&mut e, 1);
    let cached_a: Vec<usize> = [91_u64, 92_u64]
        .into_iter()
        .map(|id| {
            e.request(RequestId::new(id).unwrap())
                .unwrap()
                .completed
                .as_ref()
                .unwrap()
                .measurement
                .cached_tokens
        })
        .collect();
    assert!(
        cached_a.contains(&(4 * page)),
        "Workspace A follower must coalesce behind Workspace A's 4-page leader rather than stopping at Workspace B's 2-page header; cached_a={cached_a:?} published={:?}",
        *published.lock().unwrap()
    );
    e.check_invariants().unwrap();
}
