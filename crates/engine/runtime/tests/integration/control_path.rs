use infer_ir::FinishedState;
use infer_test_support::fixtures as support;
use std::sync::Arc;

use infer_kernel_api::KernelRegistry;
use infer_spi::{BackendProvider, SchedulingPolicy};
use std::collections::BTreeMap;
use std::sync::Weak;
use std::sync::atomic::Ordering;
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
        ProtocolBackend::tagged("control-path-weights", 16, 8, &support::model(ModelId::ONE))
            .unwrap()
    }

    pub fn engine(config: RuntimeConfig) -> Engine<ProtocolBackend> {
        let b = backend();
        let m = support::model(ModelId::ONE);
        Engine::new(b, m, PrecisionPlan::f32(), &registry(), config).unwrap()
    }

    pub fn request(id: u64, workload: Workload) -> CanonicalRequest {
        CanonicalRequest {
            id: RequestId::new(id).unwrap(),
            model: ModelId::ONE,
            session: None,
            input: RequestInput::Sequence {
                tokens: vec![1, 2, 3, 4, 5].into(),
                media: vec![],
            },
            workload,
            qos: Qos::default(),
            sampling: Sampling {
                temperature: 0.7,
                top_k: Some(8),
                seed: 13,
                ..Default::default()
            },
            prefix_boundary: None,
            on_finish: FinishedState::Release,
            extensions: BTreeMap::new(),
        }
    }

    pub fn finish<B: BackendProvider, P: SchedulingPolicy>(e: &mut Engine<B, P>, start: u64) {
        for tick in start..start + 1000 {
            e.tick(tick * 100).unwrap();
            e.check_invariants().unwrap();
            if e.is_idle() {
                return;
            }
        }
        panic!("runtime did not finish");
    }
}

use fixtures::*;

fn workloads() -> Vec<CanonicalRequest> {
    let mut rerank = request(3, Workload::Rerank { top_k: 2 });
    rerank.input = RequestInput::Pairs {
        query: vec![1, 2].into(),
        documents: vec![vec![3, 4, 5, 6].into(), vec![8].into(), vec![9, 10].into()].into(),
    };
    vec![
        request(1, Workload::Generate { max_new_tokens: 6 }),
        request(
            2,
            Workload::Embed {
                pooling: Pooling::Mean,
                dimensions: Some(4),
                normalize: true,
            },
        ),
        rerank,
        request(
            4,
            Workload::Decision(DecisionSchema {
                questions: vec![
                    DecisionQuestion::Binary {
                        negative_token: 0,
                        positive_token: 1,
                    },
                    DecisionQuestion::Categorical {
                        options: vec![2, 3, 4],
                    },
                    DecisionQuestion::Ordinal {
                        options: vec![1, 2, 3],
                        values: vec![0.0, 1.0, 2.0],
                    },
                    DecisionQuestion::Continuous {
                        token: 1,
                        min: 0.0,
                        max: 10.0,
                    },
                ],
                calibration_temperature: 1.0,
                abstain_below: Some(0.9),
                readout: DecisionReadout::Projection,
            }),
        ),
    ]
}
#[test]
fn all_workloads_are_batch_and_chunk_invariant_and_release_state() {
    let mut baseline = engine(RuntimeConfig {
        max_num_seqs: 1,
        ..Default::default()
    });
    let mut candidate = engine(RuntimeConfig {
        max_num_seqs: 4,
        max_num_batched_tokens: 2,
        ..Default::default()
    });
    for r in workloads() {
        baseline.submit(r.clone()).unwrap();
        candidate.submit(r).unwrap();
    }
    finish(&mut baseline, 0);
    finish(&mut candidate, 0);
    for id in 1..=4 {
        let a = baseline
            .take_completed(RequestId::new(id).unwrap())
            .unwrap()
            .unwrap();
        let b = candidate
            .take_completed(RequestId::new(id).unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(a.output, b.output);
        assert!(
            a.measurement.successful && b.measurement.successful,
            "{a:?} {b:?}"
        );
    }
    assert_eq!(baseline.inspect().state.allocated_pages, 0);
    assert_eq!(candidate.inspect().state.allocated_pages, 0);
    assert_eq!(baseline.inspect().active_requests, 0);
}
#[test]
fn journal_replays_scheduler_decisions_and_outputs_exactly() {
    let mut original = engine(RuntimeConfig {
        max_num_batched_tokens: 2,
        ..Default::default()
    });
    for r in workloads() {
        original.submit(r).unwrap();
    }
    original.tick(0).unwrap();
    original.cancel(RequestId::new(2).unwrap()).unwrap();
    finish(&mut original, 1);
    let journal = original.journal().unwrap();
    let mut replay = engine(original.config().clone());
    replay.replay(&journal).unwrap();
    assert_eq!(original.decisions(), replay.decisions());
    for id in 1..=4 {
        assert_eq!(
            original
                .request(RequestId::new(id).unwrap())
                .unwrap()
                .completed,
            replay
                .request(RequestId::new(id).unwrap())
                .unwrap()
                .completed
        );
    }
}
#[test]
fn checkpoint_roundtrip_and_weight_mismatch_rejection() {
    let mut original = engine(RuntimeConfig {
        max_num_batched_tokens: 2,
        ..Default::default()
    });
    original
        .submit(request(1, Workload::Generate { max_new_tokens: 6 }))
        .unwrap();
    let checkpoint = original.snapshot().unwrap();
    let bytes = serde_json::to_vec(&checkpoint).unwrap();
    let decoded = serde_json::from_slice(&bytes).unwrap();
    let mut restored = Engine::restore(backend(), &registry(), decoded).unwrap();
    finish(&mut original, 0);
    finish(&mut restored, 0);
    assert_eq!(
        original
            .request(RequestId::new(1).unwrap())
            .unwrap()
            .completed,
        restored
            .request(RequestId::new(1).unwrap())
            .unwrap()
            .completed
    );
    let other = ProtocolBackend::tagged(
        "control-path-other-weights",
        16,
        8,
        &support::model(ModelId::ONE),
    )
    .unwrap();
    assert!(Engine::restore(other, &registry(), checkpoint).is_err());
}
#[test]
fn checkpoint_after_partial_generation_resumes_the_same_trajectory() {
    let mut original = engine(RuntimeConfig::default());
    original
        .submit(request(1, Workload::Generate { max_new_tokens: 6 }))
        .unwrap();
    original.tick(0).unwrap();
    let (events, snapshot) = original.quiesce(1).unwrap();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, EngineOutput::Token { .. }))
    );
    let snapshot = snapshot.unwrap();
    assert_eq!(
        snapshot.requests[&RequestId::new(1).unwrap()]
            .generated
            .len(),
        1
    );
    let snapshot = serde_json::from_slice(&serde_json::to_vec(&snapshot).unwrap()).unwrap();
    let mut restored = Engine::restore(backend(), &registry(), snapshot).unwrap();
    finish(&mut original, 2);
    finish(&mut restored, 2);
    assert_eq!(
        original
            .request(RequestId::new(1).unwrap())
            .unwrap()
            .completed,
        restored
            .request(RequestId::new(1).unwrap())
            .unwrap()
            .completed
    );
    let mut replay = engine(original.config().clone());
    replay.replay(&original.journal().unwrap()).unwrap();
    assert_eq!(original.decisions(), replay.decisions());
}
#[test]
fn consumed_request_id_cannot_alias_a_new_request() {
    let mut e = engine(RuntimeConfig {
        history_capacity: 2,
        ..Default::default()
    });
    assert_eq!(e.request_id_high_watermark(), 0);
    for id in 1..=3 {
        e.submit(request(id, Workload::Generate { max_new_tokens: 1 }))
            .unwrap();
        e.cancel(RequestId::new(id).unwrap()).unwrap();
        e.take_completed(RequestId::new(id).unwrap()).unwrap();
    }
    assert_eq!(e.request_id_high_watermark(), 3);
    let restored = Engine::restore(backend(), &registry(), e.snapshot().unwrap()).unwrap();
    assert_eq!(restored.request_id_high_watermark(), 3);
    for id in 1..=3 {
        assert_eq!(
            e.submit(request(id, Workload::Generate { max_new_tokens: 1 }))
                .unwrap_err()
                .code,
            ErrorCode::Conflict
        );
    }
    e.check_invariants().unwrap();
}
#[test]
fn weighted_service_advances_heavier_tenant_without_starvation() {
    let mut e = engine(RuntimeConfig {
        max_num_batched_tokens: 1,
        max_num_seqs: 1,
        ..Default::default()
    });
    let mut a = request(
        1,
        Workload::Generate {
            max_new_tokens: 100,
        },
    );
    let mut b = request(
        2,
        Workload::Generate {
            max_new_tokens: 100,
        },
    );
    a.qos.tenant = "a".into();
    b.qos.tenant = "b".into();
    b.qos.weight = 2;
    e.submit(a).unwrap();
    e.submit(b).unwrap();
    for tick in 0..100 {
        e.tick(tick).unwrap();
    }
    let a = e
        .request(RequestId::new(1).unwrap())
        .unwrap()
        .generated
        .len();
    let b = e
        .request(RequestId::new(2).unwrap())
        .unwrap()
        .generated
        .len();
    assert!(a > 0 && b > a && b <= a * 3 + 6, "a={a}, b={b}");
    e.cancel(RequestId::new(1).unwrap()).unwrap();
    e.cancel(RequestId::new(2).unwrap()).unwrap();
    finish(&mut e, 2);
    assert_eq!(e.inspect().state.allocated_pages, 0);
}
#[test]
fn corrupted_checkpoint_cursor_is_rejected() {
    let mut e = engine(RuntimeConfig::default());
    e.submit(request(1, Workload::Generate { max_new_tokens: 6 }))
        .unwrap();
    let mut json = serde_json::to_value(e.snapshot().unwrap()).unwrap();
    json["requests"]["1"]["prefill_done"] = serde_json::json!(usize::MAX);
    let invalid = serde_json::from_value(json).unwrap();
    assert!(Engine::restore(backend(), &registry(), invalid).is_err());
}
#[derive(Clone, Copy)]
enum Fault {
    Submit,
    Poll,
    Malformed,
    NeverComplete,
    Recover,
    InvalidTiming,
    MaintenancePending,
    MaintenanceFenced,
    /// The backend is still encoding: the launch is not acknowledged and nothing completes.
    PendingLaunch,
    /// Completes normally and reports one device timing sample per execution.
    Timed,
}
struct FaultyBackend {
    inner: ProtocolBackend,
    fault: Fault,
}
impl BackendProvider for FaultyBackend {
    type Ticket = <ProtocolBackend as BackendProvider>::Ticket;
    fn identity(&self) -> &str {
        self.inner.identity()
    }
    fn capabilities(&self) -> DeviceCapabilities {
        self.inner.capabilities()
    }
    fn formats(&self) -> BackendFormats {
        self.inner.formats()
    }
    fn supports_multimodal(&self) -> bool {
        self.inner.supports_multimodal()
    }
    fn maintenance(&mut self) -> Result<()> {
        if matches!(
            self.fault,
            Fault::MaintenancePending | Fault::MaintenanceFenced
        ) {
            return Err(Error::new(ErrorCode::Backend, "injected owner failure"));
        }
        Ok(())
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
    fn recycle_output(&mut self, state: StateId, output: ModelOutput) -> Result<()> {
        self.inner.recycle_output(state, output)
    }
    fn recycle_batch(&mut self, outputs: Vec<TaskOutput>) -> Result<()> {
        self.inner.recycle_batch(outputs)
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
        if matches!(self.fault, Fault::Submit) {
            return Err(Error::new(ErrorCode::Backend, "injected submit failure"));
        }
        self.inner.submit(p, s, t)
    }
    fn poll(&mut self, t: &mut Self::Ticket) -> Result<Option<Vec<TaskOutput>>> {
        match self.fault {
            Fault::Poll => {
                let _ = self.inner.poll(t);
                Err(Error::new(ErrorCode::Backend, "injected poll failure"))
            }
            Fault::NeverComplete | Fault::MaintenancePending | Fault::PendingLaunch => Ok(None),
            Fault::Recover | Fault::InvalidTiming | Fault::MaintenanceFenced | Fault::Timed => {
                self.inner.poll(t)
            }
            Fault::Malformed => {
                let mut outputs = self.inner.poll(t)?;
                if let Some(outputs) = &mut outputs {
                    outputs.clear();
                }
                Ok(outputs)
            }
            Fault::Submit => unreachable!(),
        }
    }
    fn device_timing(&self, _: &Self::Ticket) -> Option<DeviceTimingSample> {
        matches!(self.fault, Fault::Timed).then(|| DeviceTimingSample {
            rows: 1,
            intervals: vec![TimedInterval {
                phase: TimedPhase::Decode,
                start_ns: 0,
                duration_ns: 3_000,
            }],
            segments: vec![TimedSegment {
                phase: TimedPhase::Decode,
                graph: TimedGraph::Target,
                node: Some(0),
                op: OpClass::Projection,
                layer: Some(0),
                variant: Some(0),
                start_ns: 500,
                duration_ns: 2_000,
            }],
            host: Vec::new(),
            inter_step_gap_ns: 1_000,
            ..DeviceTimingSample::default()
        })
    }
    fn device_timing_variants(&self) -> Vec<String> {
        if matches!(self.fault, Fault::Timed) {
            vec!["test-gemm".into()]
        } else {
            Vec::new()
        }
    }
    fn launch_accepted(&self, _: &Self::Ticket) -> Option<bool> {
        (!matches!(self.fault, Fault::PendingLaunch)).then_some(true)
    }
    fn completion_timing(&self, _: &Self::Ticket) -> Option<ExecutionTiming> {
        matches!(self.fault, Fault::InvalidTiming).then_some(ExecutionTiming {
            elapsed_us: 0,
            source: TimingSource::CpuWall,
        })
    }
}
fn two_image_input() -> Result<(CanonicalRequest, Vec<Weak<[f32]>>)> {
    use std::sync::Arc;

    let mut input = request(1, Workload::Generate { max_new_tokens: 1 });
    let RequestInput::Sequence { media, .. } = &mut input.input else {
        return Err(Error::invariant("fixture requires a sequence"));
    };
    let mut pixel_readers = Vec::new();
    for (index, id) in [(0, 1), (1, 2)] {
        let pixels: Arc<[f32]> = Arc::from(vec![0.5; 16_384]);
        pixel_readers.push(Arc::downgrade(&pixels));
        media.push(MediaInput {
            id: MediaId::new(id)?,
            modality: Modality::Image,
            content_digest: format!("fixture-{id}"),
            item: Some(MediaItem {
                modality: Modality::Image,
                pixels: pixels.into(),
                grid: (1, 1, 1),
                span: index..index + 1,
            }),
        });
    }
    Ok((input, pixel_readers))
}

#[test]
fn isolated_engine_drains_media_after_persistent_maintenance_failure() -> Result<()> {
    let b = FaultyBackend {
        inner: backend().multimodal(),
        fault: Fault::Recover,
    };
    let media_tasks = b.inner.media_tasks();
    let model = support::model(ModelId::ONE);
    let mut e = Engine::new(
        b,
        model,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig::default(),
    )?;
    let (input, pixel_readers) = two_image_input()?;
    e.submit(input)?;
    e.tick(0)?;
    assert!(media_tasks.load(Ordering::Relaxed) > 0);
    let held = e.inspect();
    assert!(held.inflight_step.is_some());
    assert!(held.cpu.retained_host_bytes >= 2 * 16_384 * size_of::<f32>());
    assert!(held.cpu.retained_host_tokens > 0);

    e.backend_mut().fault = Fault::MaintenancePending;
    assert_eq!(
        e.tick(1).err().map(|error| error.code),
        Some(ErrorCode::Backend)
    );
    assert!(!e.inspect().ready);
    assert_eq!(
        e.submit(request(2, Workload::Generate { max_new_tokens: 1 }))
            .err()
            .map(|error| error.code),
        Some(ErrorCode::Backend)
    );
    assert_eq!(e.cancel(RequestId::ONE)?, [] as [EngineOutput; 0]);
    e.tick(2)?;
    let pending = e.inspect();
    assert!(pending.inflight_step.is_some());
    assert_eq!(pending.state.allocated_pages, held.state.allocated_pages);
    assert_eq!(
        pending.cpu.retained_host_bytes,
        held.cpu.retained_host_bytes
    );
    assert_eq!(
        pending.cpu.retained_host_tokens,
        held.cpu.retained_host_tokens
    );

    e.backend_mut().fault = Fault::MaintenanceFenced;
    let outputs = e.poll_completed(3)?;
    assert!(outputs.iter().any(|output| matches!(output, EngineOutput::Finished(done) if matches!(done.reason, FinishReason::Failed(_)))));
    assert!(e.is_idle());
    assert_eq!(e.inspect().state.allocated_pages, 0);
    assert!(!e.inspect().ready);
    assert!(e.snapshot().is_err());
    let completed = e.take_completed(RequestId::ONE)?;
    drop(completed);
    drop(outputs);
    // The fault snapshot is also a reader and keeps its request credits alive.
    assert_eq!(
        e.inspect().cpu.retained_host_bytes,
        held.cpu.retained_host_bytes
    );
    assert_eq!(
        e.inspect().cpu.retained_host_tokens,
        held.cpu.retained_host_tokens
    );
    e.check_invariants()?;
    let diagnostic = e
        .last_diagnostic_snapshot()
        .ok_or_else(|| Error::invariant("missing diagnostic snapshot"))?
        .clone();
    drop(e);
    assert!(
        pixel_readers
            .iter()
            .all(|reader| reader.upgrade().is_some())
    );
    drop(diagnostic);
    assert!(
        pixel_readers
            .iter()
            .all(|reader| reader.upgrade().is_none())
    );
    Ok(())
}

#[test]
fn isolated_drain_retains_a_new_maintenance_diagnostic_once() -> Result<()> {
    let b = FaultyBackend {
        inner: backend(),
        fault: Fault::NeverComplete,
    };
    let model = support::model(ModelId::ONE);
    let mut e = Engine::new(
        b,
        model,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig {
            submission_timeout_us: 10,
            ..RuntimeConfig::default()
        },
    )?;
    e.submit(request(1, Workload::Generate { max_new_tokens: 1 }))?;
    e.tick(0)?;
    assert_eq!(
        e.tick(11).err().map(|error| error.code),
        Some(ErrorCode::Invariant)
    );
    e.backend_mut().fault = Fault::MaintenancePending;
    e.tick(12)?;
    e.tick(13)?;
    let diagnostics = e.diagnostics();
    assert_eq!(
        diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.error.message == "injected owner failure")
            .count(),
        1
    );
    assert_eq!(
        e.inspect().fault.map(|fault| fault.error.code),
        Some(ErrorCode::Invariant)
    );
    assert!(e.inspect().inflight_step.is_some());
    e.backend_mut().fault = Fault::MaintenanceFenced;
    let outputs = e.tick(14)?;
    assert!(outputs.iter().any(|output| matches!(output, EngineOutput::Finished(done) if matches!(done.reason, FinishReason::Failed(_)))));
    assert!(e.is_idle());
    e.check_invariants()
}

#[test]
fn isolated_maintenance_failure_drains_queue_without_dispatching_more_work() -> Result<()> {
    let b = FaultyBackend {
        inner: backend(),
        fault: Fault::Recover,
    };
    let model = support::model(ModelId::ONE);
    let mut e = Engine::new(
        b,
        model,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig {
            max_num_seqs: 1,
            ..RuntimeConfig::default()
        },
    )?;
    e.submit(request(1, Workload::Generate { max_new_tokens: 1 }))?;
    e.submit(request(2, Workload::Generate { max_new_tokens: 1 }))?;
    e.tick(0)?;
    let original_flight = e.inspect().inflight_step;
    assert!(original_flight.is_some());
    e.backend_mut().fault = Fault::MaintenancePending;
    assert_eq!(
        e.tick(1).err().map(|error| error.code),
        Some(ErrorCode::Backend)
    );
    let queued_outputs = e.tick(2)?;
    assert_eq!(
        queued_outputs
            .iter()
            .filter(|output| matches!(output, EngineOutput::Finished(_)))
            .count(),
        1
    );
    assert_eq!(e.inspect().inflight_step, original_flight);
    let (events, checkpoint) = e.quiesce(3)?;
    assert_eq!(events, [] as [EngineOutput; 0]);
    assert!(checkpoint.is_none());
    assert_eq!(e.inspect().inflight_step, original_flight);
    e.backend_mut().fault = Fault::MaintenanceFenced;
    let final_outputs = e.poll_completed(4)?;
    assert_eq!(
        final_outputs
            .iter()
            .filter(|output| matches!(output, EngineOutput::Finished(_)))
            .count(),
        1
    );
    assert!(e.is_idle());
    assert!(!e.inspect().ready);
    e.check_invariants()
}
#[test]
fn failure_after_device_completion_does_not_leave_requests_waiting_on_a_missing_ticket() {
    let backend = FaultyBackend {
        inner: backend(),
        fault: Fault::InvalidTiming,
    };
    let model = support::model(ModelId::ONE);
    let mut e = Engine::new(
        backend,
        model,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig::default(),
    )
    .unwrap();
    e.submit(request(1, Workload::Generate { max_new_tokens: 2 }))
        .unwrap();
    e.tick(0).unwrap();
    assert_eq!(e.tick(1).unwrap_err().code, ErrorCode::InvalidInput);
    assert!(e.inspect().inflight_step.is_none());
    assert!(!e.inspect().ready && e.inspect().resource_release_pending);
    e.tick(2).unwrap();
    assert!(e.is_idle());
    assert_eq!(e.inspect().state.allocated_pages, 0);
    e.check_invariants().unwrap();
}
#[test]
fn unbounded_trace_configuration_is_rejected_before_ring_allocation() {
    for config in [
        RuntimeConfig {
            event_capacity: usize::MAX,
            ..Default::default()
        },
        RuntimeConfig {
            history_capacity: usize::MAX,
            ..Default::default()
        },
    ] {
        let backend = backend();
        let model = support::model(ModelId::ONE);
        let result = Engine::new(backend, model, PrecisionPlan::f32(), &registry(), config);
        assert_eq!(result.err().unwrap().code, ErrorCode::InvalidInput);
    }
}
#[test]
fn backend_failures_and_invalid_completions_release_all_owned_state() {
    for fault in [Fault::Submit, Fault::Poll, Fault::Malformed] {
        let b = FaultyBackend {
            inner: backend(),
            fault,
        };
        let model = support::model(ModelId::ONE);
        let mut e = Engine::new(
            b,
            model,
            PrecisionPlan::f32(),
            &registry(),
            RuntimeConfig::default(),
        )
        .unwrap();
        for r in workloads() {
            e.submit(r).unwrap();
        }
        finish(&mut e, 0);
        for id in 1..=4 {
            assert!(matches!(
                e.request(RequestId::new(id).unwrap()).unwrap().status,
                RequestStatus::Finished(FinishReason::Failed(_))
            ));
        }
        assert_eq!(e.inspect().state.allocated_pages, 0);
    }
}
/// A backend's sampled timelines are retained as reported, each with the step it measured, and
/// read back with the variant names the backend declared before execution started.
#[test]
fn backend_device_timing_is_retained_raw_with_its_step() -> Result<()> {
    let b = FaultyBackend {
        inner: backend(),
        fault: Fault::Timed,
    };
    let model = support::model(ModelId::ONE);
    let mut e = Engine::new(
        b,
        model,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig::default(),
    )?;
    e.submit(request(1, Workload::Generate { max_new_tokens: 2 }))?;
    assert!(run_to_idle(&mut e, 0));
    let timelines = e.device_timelines(0, 8)?;
    assert_eq!(timelines.variants, ["test-gemm"]);
    assert!(
        timelines.records.len() >= 2,
        "one timeline per executed step"
    );
    let steps: Vec<u64> = timelines.records.iter().map(|record| record.step).collect();
    let mut ordered = steps.clone();
    ordered.sort_unstable();
    ordered.dedup();
    assert_eq!(steps, ordered, "one record per step, in completion order");
    for record in &timelines.records {
        assert_eq!(record.sample.total_ns(), 3_000);
        assert_eq!(record.sample.segments[0].op, OpClass::Projection);
    }
    assert_eq!(timelines.records[0].sample.inter_step_gap_ns, 0);
    assert_eq!(timelines.records[0].sample.idle.total_ns, 0);
    assert_eq!(timelines.records[1].sample.inter_step_gap_ns, 1_000);
    assert_eq!(timelines.records[1].sample.idle.total_ns, 1_000);
    let rest = e.device_timelines(timelines.next, 8)?;
    assert_eq!(rest.records.len(), 0);
    Ok(())
}

/// Steps separated by an idle engine tick (no runnable work) drop the inter-step gap so client
/// think time is never reported as GPU idle.
#[test]
fn idle_gap_between_separate_requests_is_not_reported_as_gpu_idle() -> Result<()> {
    let b = FaultyBackend {
        inner: backend(),
        fault: Fault::Timed,
    };
    let model = support::model(ModelId::ONE);
    let mut e = Engine::new(
        b,
        model,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig::default(),
    )?;
    e.submit(request(1, Workload::Generate { max_new_tokens: 1 }))?;
    assert!(run_to_idle(&mut e, 0));
    e.tick(100)?;
    e.submit(request(2, Workload::Generate { max_new_tokens: 1 }))?;
    assert!(run_to_idle(&mut e, 200));
    let timelines = e.device_timelines(0, 8)?;
    assert_eq!(timelines.records.len(), 2);
    assert_eq!(timelines.records[1].sample.inter_step_gap_ns, 0);
    assert_eq!(timelines.records[1].sample.idle.total_ns, 0);
    Ok(())
}

/// Encoding a step, including first-use graph capture, can outlast the timeout on the backend's
/// own worker; the timeout bounds device execution from launch acceptance instead (#257).
#[test]
fn submission_timeout_runs_from_launch_acceptance() -> Result<()> {
    let b = FaultyBackend {
        inner: backend(),
        fault: Fault::PendingLaunch,
    };
    let model = support::model(ModelId::ONE);
    let mut e = Engine::new(
        b,
        model,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig {
            submission_timeout_us: 10,
            ..RuntimeConfig::default()
        },
    )?;
    e.submit(request(1, Workload::Generate { max_new_tokens: 1 }))?;
    e.tick(0)?;
    e.tick(100)?;
    assert!(e.inspect().fault.is_none());
    e.backend_mut().fault = Fault::NeverComplete;
    e.tick(101)?;
    e.tick(110)?;
    assert!(e.inspect().fault.is_none());
    assert_eq!(
        e.tick(111).err().map(|error| error.code),
        Some(ErrorCode::Invariant)
    );
    e.check_invariants()
}

#[test]
fn backend_timeout_is_diagnosed_without_recycling_inflight_state() {
    let b = FaultyBackend {
        inner: backend(),
        fault: Fault::NeverComplete,
    };
    let model = support::model(ModelId::ONE);
    let mut e = Engine::new(
        b,
        model,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig {
            submission_timeout_us: 10,
            ..Default::default()
        },
    )
    .unwrap();
    e.submit(request(1, Workload::Generate { max_new_tokens: 1 }))
        .unwrap();
    e.tick(0).unwrap();
    assert_eq!(e.tick(11).unwrap_err().code, ErrorCode::Invariant);
    assert_eq!(e.inspect().state.sequence_count, 1);
    assert!(e.last_diagnostic_snapshot().unwrap().inflight.is_some());
    e.check_invariants().unwrap();
    assert!(!e.inspect().ready);
    assert!(e.inspect().resource_release_pending);
    assert_eq!(
        e.submit(request(2, Workload::Generate { max_new_tokens: 1 }))
            .unwrap_err()
            .code,
        ErrorCode::Backend
    );
    let diagnostics = e.diagnostics();
    assert!(diagnostics.iter().any(
        |d| d.code == infer_observe::DiagnosticCode::SubmissionTimeout
            && d.resource_release_pending
    ));
    // Further polling is safe and does not repeatedly emit the timeout or free pages.
    e.tick(12).unwrap();
    assert_eq!(e.inspect().state.sequence_count, 1);
    e.cancel(RequestId::new(1).unwrap()).unwrap();
    e.backend_mut().fault = Fault::Recover;
    let outputs = e.tick(13).unwrap();
    assert!(outputs.iter().any(|output|matches!(output,EngineOutput::Finished(done) if matches!(done.reason,FinishReason::Failed(_)))));
    assert_eq!(e.inspect().state.allocated_pages, 0);
    assert!(!e.inspect().resource_release_pending);
    assert!(!e.inspect().ready);
    assert!(e.snapshot().is_err());
    assert!(
        Engine::restore(
            backend(),
            &registry(),
            e.last_diagnostic_snapshot().unwrap().clone()
        )
        .is_err()
    );
}
#[test]
fn admission_failure_and_queued_cancellation_leave_no_leaks() {
    let mut e = engine(RuntimeConfig {
        num_gpu_blocks: 1,
        block_size: 8,
        ..Default::default()
    });
    assert_eq!(
        e.submit(request(1, Workload::Generate { max_new_tokens: 10 }))
            .unwrap_err()
            .code,
        ErrorCode::Capacity
    );
    assert_eq!(e.inspect().state.allocated_pages, 0);
    assert_eq!(e.inspect().active_requests, 0);
    e.submit(request(1, Workload::Generate { max_new_tokens: 1 }))
        .unwrap();
    e.cancel(RequestId::new(1).unwrap()).unwrap();
    e.check_invariants().unwrap();
    assert_eq!(e.inspect().state.allocated_pages, 0);
    assert_eq!(
        e.cancel(RequestId::new(1).unwrap()).unwrap(),
        [] as [EngineOutput; 0]
    );
}
struct DelayedBackend {
    inner: ProtocolBackend,
}
struct DelayedTicket {
    inner: <ProtocolBackend as BackendProvider>::Ticket,
    wait: bool,
}
impl BackendProvider for DelayedBackend {
    type Ticket = DelayedTicket;
    fn identity(&self) -> &str {
        self.inner.identity()
    }
    fn capabilities(&self) -> DeviceCapabilities {
        self.inner.capabilities()
    }
    fn formats(&self) -> BackendFormats {
        self.inner.formats()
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
    fn recycle_output(&mut self, state: StateId, output: ModelOutput) -> Result<()> {
        self.inner.recycle_output(state, output)
    }
    fn recycle_batch(&mut self, outputs: Vec<TaskOutput>) -> Result<()> {
        self.inner.recycle_batch(outputs)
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
        Ok(DelayedTicket {
            inner: self.inner.submit(p, s, t)?,
            wait: true,
        })
    }
    fn poll(&mut self, t: &mut Self::Ticket) -> Result<Option<Vec<TaskOutput>>> {
        if t.wait {
            t.wait = false;
            Ok(None)
        } else {
            self.inner.poll(&mut t.inner)
        }
    }
}
#[test]
fn in_flight_cancel_retains_state_until_completion() {
    let b = DelayedBackend { inner: backend() };
    let model = support::model(ModelId::ONE);
    let mut e = Engine::new(
        b,
        model,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig::default(),
    )
    .unwrap();
    e.submit(request(1, Workload::Generate { max_new_tokens: 6 }))
        .unwrap();
    e.tick(0).unwrap();
    assert!(e.snapshot().is_err());
    e.cancel(RequestId::new(1).unwrap()).unwrap();
    assert_eq!(e.inspect().state.sequence_count, 1);
    e.tick(1).unwrap();
    assert_eq!(e.inspect().state.sequence_count, 1);
    let events = e.tick(2).unwrap();
    assert_eq!(e.inspect().state.allocated_pages, 0);
    assert!(matches!(
        &events[0],
        EngineOutput::Finished(CompletedRequest {
            reason: FinishReason::Cancelled,
            ..
        })
    ));
    e.check_invariants().unwrap();
}
struct EmptyPolicy;
impl SchedulingPolicy for EmptyPolicy {
    type Workspace = ();
    fn plan(
        &self,
        ready: &[ReadyWork],
        _: &ResourceSnapshot,
        _: u64,
        id: DecisionId,
        _: StepId,
    ) -> Result<SchedulingDecision> {
        Ok(SchedulingDecision {
            window: None,
            id,
            step: None,
            deferred: ready
                .iter()
                .map(|work| DeferredWork {
                    request: work.request,
                    reason: DeferReason::StateCapacity,
                    required: 1,
                    available: 0,
                })
                .collect(),
            selected: vec![],
        })
    }
}
#[test]
fn scheduler_livelock_captures_diagnostic_snapshot() {
    let b = backend();
    let model = support::model(ModelId::ONE);
    let mut e = Engine::with_policy(
        b,
        model,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig::default(),
        EmptyPolicy,
    )
    .unwrap();
    e.submit(request(1, Workload::Generate { max_new_tokens: 1 }))
        .unwrap();
    e.tick(0).unwrap();
    e.tick(1).unwrap();
    assert_eq!(e.tick(2).unwrap_err().code, ErrorCode::Invariant);
    assert!(e.last_diagnostic_snapshot().is_some());
    assert_eq!(e.inspect().active_requests, 1);
    assert!(!e.inspect().ready);
    assert!(
        e.diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == infer_observe::DiagnosticCode::ProgressStall)
    );
    e.tick(3).unwrap();
    assert_eq!(e.inspect().active_requests, 0);
    assert_eq!(e.inspect().state.allocated_pages, 0);
}
#[test]
fn deadline_expiry_finishes_with_reason_and_no_state() {
    let mut e = engine(RuntimeConfig::default());
    let mut r = request(1, Workload::Generate { max_new_tokens: 1 });
    r.qos.deadline_us = Some(1);
    e.submit(r).unwrap();
    e.tick(2).unwrap();
    assert_eq!(
        e.request(RequestId::new(1).unwrap()).unwrap().status,
        RequestStatus::Finished(FinishReason::Deadline)
    );
    assert_eq!(e.inspect().state.allocated_pages, 0);
}

#[test]
fn replay_token_budget_evicts_payload_without_releasing_live_request_ownership() -> Result<()> {
    let mut engine = engine(RuntimeConfig {
        max_history_tokens: 5,
        ..Default::default()
    });
    engine.submit(request(1, Workload::Generate { max_new_tokens: 6 }))?;
    engine.submit(request(2, Workload::Generate { max_new_tokens: 6 }))?;
    assert!(engine.journal().is_err());
    assert_eq!(engine.inspect().active_requests, 2);
    engine.check_invariants()?;
    engine.cancel(RequestId::ONE)?;
    engine.cancel(RequestId::new(2)?)?;
    assert_eq!(engine.inspect().state.sequence_count, 0);
    Ok(())
}

/// Captured `infer::request` lines, one string per event, for asserting the log contract.
mod captured {
    use std::cell::RefCell;
    use std::io::{Error as IoError, Result as IoResult, Write};
    use std::sync::{Arc, Mutex, Once};
    use tracing::Level;
    use tracing::subscriber::set_global_default;

    #[derive(Clone, Default)]
    pub struct Lines(Arc<Mutex<Vec<u8>>>);

    impl Write for Lines {
        fn write(&mut self, bytes: &[u8]) -> IoResult<usize> {
            self.0
                .lock()
                .map_err(|_| IoError::other("captured log poisoned"))?
                .extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> IoResult<()> {
            Ok(())
        }
    }

    thread_local! {
        /// The capture of the test running on this thread, if it is capturing.
        static ACTIVE: RefCell<Option<Lines>> = const { RefCell::new(None) };
    }

    /// Writes into the calling thread's active capture and drops the line otherwise.
    struct Current;

    impl Write for Current {
        fn write(&mut self, bytes: &[u8]) -> IoResult<usize> {
            ACTIVE.with(|active| {
                active
                    .borrow_mut()
                    .as_mut()
                    .map_or(Ok(bytes.len()), |lines| lines.write(bytes))
            })
        }
        fn flush(&mut self) -> IoResult<()> {
            Ok(())
        }
    }

    /// Ends this thread's capture even when the captured code panics.
    struct Capturing;

    impl Drop for Capturing {
        fn drop(&mut self) {
            ACTIVE.with(|active| active.borrow_mut().take());
        }
    }

    /// One process-wide subscriber for the whole test binary. A scoped subscriber per test
    /// races the process-wide callsite interest cache with tests logging on other threads, which
    /// left a capture empty under CI load; a global one keeps every `INFO` callsite enabled.
    fn install() {
        static INSTALL: Once = Once::new();
        INSTALL.call_once(|| {
            let subscriber = tracing_subscriber::fmt()
                .with_writer(|| Current)
                .with_ansi(false)
                .with_max_level(Level::INFO)
                .finish();
            assert!(
                set_global_default(subscriber).is_ok(),
                "the test binary installs one subscriber"
            );
        });
    }

    impl Lines {
        pub fn during<T>(&self, run: impl FnOnce() -> T) -> T {
            install();
            ACTIVE.with(|active| *active.borrow_mut() = Some(self.clone()));
            let _capturing = Capturing;
            run()
        }
        /// Terminal lines of one request; the acceptance line is not one.
        pub fn request(&self, id: u64) -> Vec<String> {
            let text = self
                .0
                .lock()
                .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
                .unwrap_or_default();
            let needle = format!(" request={id} ");
            text.lines()
                .filter(|line| {
                    line.contains("infer::request")
                        && line.contains(&needle)
                        && !line.contains("phase=\"accepted\"")
                })
                .map(str::to_owned)
                .collect()
        }
    }
}

/// Tick until idle; false if the runtime never got there.
fn run_to_idle<B: BackendProvider, P: SchedulingPolicy>(e: &mut Engine<B, P>, start: u64) -> bool {
    (start..start + 1000).any(|tick| e.tick(tick * 100).is_ok_and(|_| e.is_idle()))
}

/// Each way a requester stops wanting a request is a different incident: the record, the
/// per-cause counter and the one terminal line all have to say which one it was.
#[test]
fn cancel_sources_reach_the_terminal_line_and_the_per_cause_counters() {
    let lines = captured::Lines::default();
    let mut e = engine(RuntimeConfig::default());
    lines.during(|| {
        for id in 1..=4 {
            e.submit(request(id, Workload::Generate { max_new_tokens: 64 }))
                .unwrap();
        }
        // Cancelled before any tick: it never left its queue.
        e.cancel_from(RequestId::new(4).unwrap(), CancelSource::Shutdown)
            .unwrap();
        e.tick(0).unwrap();
        e.cancel_from(RequestId::new(1).unwrap(), CancelSource::ClientDisconnected)
            .unwrap();
        e.cancel_from(RequestId::new(2).unwrap(), CancelSource::Backpressure)
            .unwrap();
        e.cancel(RequestId::new(3).unwrap()).unwrap();
        assert!(run_to_idle(&mut e, 1));
    });
    for (id, source) in [
        (1, CancelSource::ClientDisconnected),
        (2, CancelSource::Backpressure),
        (3, CancelSource::Requested),
        (4, CancelSource::Shutdown),
    ] {
        let record = e.request(RequestId::new(id).unwrap()).unwrap();
        assert_eq!(record.termination.cancel, Some(source));
        assert!(record.termination.stage.is_some());
        let logged = lines.request(id);
        assert_eq!(logged.len(), 1, "exactly one terminal line: {logged:?}");
        assert!(logged[0].contains("phase=\"finished\""), "{}", logged[0]);
        assert!(
            logged[0].contains(&format!("cancel=\"{}\"", source.as_str())),
            "{}",
            logged[0]
        );
    }
    let queued = e.request(RequestId::new(4).unwrap()).unwrap();
    assert_eq!(queued.termination.stage, Some(RequestStage::Queued));
    assert_eq!(queued.termination.first_dispatch_us, None);
    assert!(lines.request(4)[0].contains("stage=\"queued\""));
    let counted = e.metrics().cancelled_by;
    for source in CancelSource::ALL {
        assert_eq!(counted[source.index()], 1, "{source:?}");
    }
    e.check_invariants().unwrap();
}

/// A clean finish names no cancel source and no error, and still reports its queue time.
#[test]
fn a_successful_request_has_one_terminal_line_without_a_cause() {
    let lines = captured::Lines::default();
    let mut e = engine(RuntimeConfig::default());
    lines.during(|| {
        e.submit(request(1, Workload::Generate { max_new_tokens: 2 }))
            .unwrap();
        assert!(run_to_idle(&mut e, 0));
    });
    let record = e.request(RequestId::ONE).unwrap();
    assert_eq!(record.termination.cancel, None);
    assert_eq!(record.termination.error, None);
    assert_eq!(record.termination.stage, Some(RequestStage::Decode));
    assert!(record.termination.first_dispatch_us.is_some());
    let logged = lines.request(1);
    assert_eq!(logged.len(), 1, "{logged:?}");
    for field in ["cancel=\"none\"", "error_code=\"none\"", "queue_us="] {
        assert!(logged[0].contains(field), "{field} in {}", logged[0]);
    }
}

/// A backend failure keeps its error code through the step failure to the record, the line and
/// the per-code counter, instead of being flattened into the failure text.
#[test]
fn a_failed_request_keeps_its_error_code() {
    let lines = captured::Lines::default();
    let b = FaultyBackend {
        inner: backend(),
        fault: Fault::Submit,
    };
    let model = support::model(ModelId::ONE);
    let mut e = Engine::new(
        b,
        model,
        PrecisionPlan::f32(),
        &registry(),
        RuntimeConfig::default(),
    )
    .unwrap();
    lines.during(|| {
        e.submit(request(1, Workload::Generate { max_new_tokens: 2 }))
            .unwrap();
        assert!(run_to_idle(&mut e, 0));
    });
    let record = e.request(RequestId::ONE).unwrap();
    assert!(matches!(
        record.status,
        RequestStatus::Finished(FinishReason::Failed(_))
    ));
    assert_eq!(record.termination.error, Some(ErrorCode::Backend));
    assert_eq!(record.termination.stage, Some(RequestStage::Prefill));
    let logged = lines.request(1);
    assert_eq!(logged.len(), 1, "{logged:?}");
    assert!(
        logged[0].contains("error_code=\"backend\""),
        "{}",
        logged[0]
    );
    assert_eq!(e.metrics().failed_by[ErrorCode::Backend.index()], 1);
}

/// A request the engine refuses never gets a record, so the rejection is its terminal line.
#[test]
fn an_admission_rejection_is_the_requests_terminal_line() {
    let lines = captured::Lines::default();
    let mut e = engine(RuntimeConfig::default());
    lines.during(|| {
        e.record_admission_rejection(
            RequestId::new(9).unwrap(),
            &Error::new(ErrorCode::Capacity, "full"),
        );
    });
    let logged = lines.request(9);
    assert_eq!(logged.len(), 1, "{logged:?}");
    for field in [
        "phase=\"rejected\"",
        "stage=\"admission\"",
        "error_code=\"capacity\"",
    ] {
        assert!(logged[0].contains(field), "{field} in {}", logged[0]);
    }
}
