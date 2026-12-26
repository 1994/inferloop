//! End-to-end synthetic two-stage pipeline integration tests.
use infer_core::{
    Error, ErrorCode, FinishReason, ModelId, ProgramId, RequestId, Result, StageId, StateId,
};
use infer_ir::{
    BackendFormats, CanonicalRequest, DataflowGraph, DeferReason, DeviceCapabilities,
    ExecutionInput, ExecutionProgram, ExecutionTask, FinishedState, Link, ModelIr, ModelOutput,
    Pipeline, PrecisionPlan, Qos, RequestInput, Sampling, Stage, StageKind, StepPlan, Tap,
    TaskOutput, Workload,
};
use infer_kernel_api::KernelRegistry;
use infer_runtime::{Engine, EngineOutput, RuntimeConfig};
use infer_spi::{BackendProvider, StateReservation};
use infer_test_support::fixtures as support;
use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, MutexGuard};

const STAGE_TWO: StageId = match NonZeroU64::new(2) {
    Some(id) => StageId::from_nonzero(id),
    None => unreachable!(),
};
const CARRIED_BYTES: u64 = 4096;

#[derive(Default)]
struct BackendProbe {
    reserved: BTreeMap<StateId, StageId>,
    released: Vec<StateId>,
    in_link_rows: usize,
    max_in_link_rows: usize,
    submitted_stages: Vec<(StageId, ProgramId, RequestId)>,
}

struct TwoStageTicket {
    outputs: Option<Vec<TaskOutput>>,
    fail: Option<Error>,
}

struct TwoStageBackend {
    graph: DataflowGraph,
    caps: DeviceCapabilities,
    probe: Arc<Mutex<BackendProbe>>,
    reject_stage_two_reserve: bool,
    fail_stage_two_step: bool,
    next_token: u32,
}

impl TwoStageBackend {
    fn new(model: &ModelIr, probe: Arc<Mutex<BackendProbe>>) -> Result<Self> {
        let base = support::ProtocolBackend::new(2, 2, model)?;
        let graph = base.execution_graph(model)?;
        let caps = base.capabilities();
        Ok(Self {
            graph,
            caps,
            probe,
            reject_stage_two_reserve: false,
            fail_stage_two_step: false,
            next_token: 1,
        })
    }

    fn lock_probe(&self) -> Result<MutexGuard<'_, BackendProbe>> {
        self.probe
            .lock()
            .map_err(|_| Error::invariant("test probe mutex poisoned"))
    }
}

impl BackendProvider for TwoStageBackend {
    type Ticket = TwoStageTicket;

    fn identity(&self) -> &'static str {
        "synthetic-two-stage"
    }

    fn capabilities(&self) -> DeviceCapabilities {
        self.caps.clone()
    }

    fn formats(&self) -> BackendFormats {
        BackendFormats::default()
    }

    fn validate_program(&self, _model: &ModelIr, _program: &ExecutionProgram) -> Result<()> {
        Ok(())
    }

    fn execution_graph(&self, _model: &ModelIr) -> Result<DataflowGraph> {
        Ok(self.graph.clone())
    }

    fn stage_graph(&self, _stage: &Stage) -> Result<DataflowGraph> {
        Ok(self.graph.clone())
    }

    fn bind_pipeline(&mut self, pipeline: &Pipeline, programs: &[ExecutionProgram]) -> Result<()> {
        if pipeline.stages().len() != programs.len() {
            return Err(Error::invalid("stage/program count mismatch"));
        }
        Ok(())
    }

    fn reserve_state(&mut self, state: StateId, request: StateReservation<'_>) -> Result<()> {
        if self.reject_stage_two_reserve && request.stage == STAGE_TWO {
            return Err(Error::new(
                ErrorCode::Capacity,
                "synthetic stage-two reservation rejected",
            ));
        }
        self.lock_probe()?.reserved.insert(state, request.stage);
        Ok(())
    }

    fn release_state(&mut self, state: StateId) -> Result<()> {
        let mut probe = self.lock_probe()?;
        probe.reserved.remove(&state);
        probe.released.push(state);
        drop(probe);
        Ok(())
    }

    fn submit(
        &mut self,
        program: &ExecutionProgram,
        step: &Arc<StepPlan>,
        tasks: &[ExecutionTask],
    ) -> Result<Self::Ticket> {
        let mut outputs = Vec::with_capacity(tasks.len());
        let mut fail = None;
        for task in tasks {
            let mut probe = self
                .probe
                .lock()
                .map_err(|_| Error::invariant("test probe mutex poisoned"))?;
            probe
                .submitted_stages
                .push((task.stage, program.id, task.request));
            if task.stage == StageId::ONE {
                let is_decode = matches!(task.tokens, ExecutionInput::Decode { .. });
                let token = if is_decode {
                    let t = self.next_token;
                    self.next_token += 1;
                    probe.in_link_rows += 1;
                    probe.max_in_link_rows = probe.max_in_link_rows.max(probe.in_link_rows);
                    t
                } else {
                    1
                };
                drop(probe);
                outputs.push(TaskOutput {
                    request: task.request,
                    output: ModelOutput {
                        next_token: Some(token),
                        logits: Vec::new(),
                        hidden: Vec::new(),
                        tokens: Vec::new(),
                        audio_pcm24k: Vec::new(),
                    },
                });
            } else {
                if step.stage != STAGE_TWO {
                    return Err(Error::invariant("unexpected step stage"));
                }
                let ExecutionInput::LinkRows { count, .. } = task.tokens else {
                    return Err(Error::invariant(
                        "expected LinkRows input for downstream stage",
                    ));
                };
                probe.in_link_rows = probe.in_link_rows.saturating_sub(count);
                drop(probe);
                if self.fail_stage_two_step {
                    fail = Some(Error::new(
                        ErrorCode::Backend,
                        "synthetic stage-two execution failure",
                    ));
                }
                outputs.push(TaskOutput {
                    request: task.request,
                    output: ModelOutput {
                        next_token: None,
                        logits: Vec::new(),
                        hidden: Vec::new(),
                        tokens: Vec::new(),
                        audio_pcm24k: vec![100, -100, 200, -200],
                    },
                });
            }
        }
        Ok(TwoStageTicket {
            outputs: Some(outputs),
            fail,
        })
    }

    fn poll(&mut self, ticket: &mut Self::Ticket) -> Result<Option<Vec<TaskOutput>>> {
        if let Some(err) = ticket.fail.take() {
            return Err(err);
        }
        Ok(ticket.outputs.take())
    }
}

fn two_stage_pipeline(capacity_rows: usize) -> Result<(ModelIr, Pipeline)> {
    let model = support::model(ModelId::ONE);
    let stage1 = Stage::new(
        StageId::ONE,
        StageKind::Autoregressive,
        model.clone(),
        Some(PrecisionPlan::f32()),
        "s1.".to_owned(),
        None,
    )?;
    let stage2 = Stage::new(
        STAGE_TWO,
        StageKind::Streaming {
            carried_bytes: CARRIED_BYTES,
        },
        model.clone(),
        Some(PrecisionPlan::f32()),
        "s2.".to_owned(),
        None,
    )?;
    let link = Link {
        from: (StageId::ONE, Tap::Frames { groups: 4 }),
        to: STAGE_TWO,
        capacity_rows,
    };
    let pipeline = Pipeline::new(vec![stage1, stage2], vec![link])?;
    Ok((model, pipeline))
}

fn build_engine(
    capacity_rows: usize,
) -> Result<(Engine<TwoStageBackend>, Arc<Mutex<BackendProbe>>)> {
    build_engine_with(capacity_rows, false, false)
}

fn build_engine_with(
    capacity_rows: usize,
    reject_stage_two_reserve: bool,
    fail_stage_two_step: bool,
) -> Result<(Engine<TwoStageBackend>, Arc<Mutex<BackendProbe>>)> {
    let (model, pipeline) = two_stage_pipeline(capacity_rows)?;
    let mut kernels = KernelRegistry::default();
    kernels.register(&support::DeclaredKernels)?;
    let probe = Arc::new(Mutex::new(BackendProbe::default()));
    let mut backend = TwoStageBackend::new(&model, probe.clone())?;
    backend.reject_stage_two_reserve = reject_stage_two_reserve;
    backend.fail_stage_two_step = fail_stage_two_step;
    let config = RuntimeConfig {
        num_gpu_blocks: 32,
        block_size: 4,
        ..RuntimeConfig::default()
    };
    let engine = Engine::with_pipeline(backend, pipeline, PrecisionPlan::f32(), &kernels, config)?;
    Ok((engine, probe))
}

fn gen_request(id: u64, prompt: Vec<u32>, max_new_tokens: usize) -> Result<CanonicalRequest> {
    Ok(CanonicalRequest {
        id: RequestId::new(id)?,
        model: ModelId::ONE,
        session: None,
        input: RequestInput::Sequence {
            tokens: prompt.into(),
            media: Vec::new(),
        },
        workload: Workload::Generate { max_new_tokens },
        extensions: BTreeMap::default(),
        sampling: Sampling::default(),
        qos: Qos::default(),
        on_finish: FinishedState::default(),
        prefix_boundary: None,
    })
}

fn run_until_done(
    engine: &mut Engine<TwoStageBackend>,
    now: &mut u64,
    max_ticks: usize,
) -> Result<Vec<EngineOutput>> {
    let mut all = Vec::new();
    for _ in 0..max_ticks {
        *now += 10;
        let out = engine.tick(*now)?;
        let saw_finished = out
            .iter()
            .any(|item| matches!(item, EngineOutput::Finished(_)));
        all.extend(out);
        if saw_finished {
            break;
        }
    }
    Ok(all)
}

#[test]
fn happy_path_streams_audio_and_finishes_only_after_terminal_stage() -> Result<()> {
    let (mut engine, probe) = build_engine(2)?;
    let mut now = 0;
    engine.submit(gen_request(1, vec![1, 2], 2)?)?;
    let events = run_until_done(&mut engine, &mut now, 40)?;

    let tokens = events
        .iter()
        .filter(|e| matches!(e, EngineOutput::Token { .. }))
        .count();
    let has_audio = events
        .iter()
        .any(|e| matches!(e, EngineOutput::AudioFrame { .. }));
    let finished_pos = events.iter().position(
        |e| matches!(e, EngineOutput::Finished(done) if done.reason == FinishReason::Length),
    );
    let last_audio_pos = events
        .iter()
        .rposition(|e| matches!(e, EngineOutput::AudioFrame { .. }));

    assert_eq!(tokens, 2);
    assert!(has_audio);
    assert!(last_audio_pos < finished_pos);
    assert_eq!(engine.inspect().state.allocated_pages, 0);
    assert_eq!(engine.inspect().state.carried_bytes_used, 0);
    assert_eq!(engine.inspect().state.sequence_count, 0);
    assert!(probe.lock().unwrap().reserved.is_empty());
    Ok(())
}

#[test]
fn atomic_admission_rollback_releases_stage_one_when_stage_two_fails() -> Result<()> {
    let (mut engine, probe) = build_engine(2)?;
    engine.set_carried_bytes_budget(CARRIED_BYTES - 1)?;
    assert_eq!(
        engine
            .submit(gen_request(1, vec![1, 2], 2)?)
            .unwrap_err()
            .code,
        ErrorCode::Capacity
    );
    assert_eq!(engine.inspect().state.allocated_pages, 0);
    assert_eq!(engine.inspect().state.carried_bytes_used, 0);
    assert_eq!(engine.inspect().state.sequence_count, 0);
    assert!(probe.lock().unwrap().reserved.is_empty());

    let (mut rejecting, reject_probe) = build_engine_with(2, true, false)?;
    assert_eq!(
        rejecting
            .submit(gen_request(2, vec![1, 2], 2)?)
            .unwrap_err()
            .code,
        ErrorCode::Capacity
    );
    assert_eq!(rejecting.inspect().state.allocated_pages, 0);
    assert_eq!(rejecting.inspect().state.carried_bytes_used, 0);
    assert_eq!(rejecting.inspect().state.sequence_count, 0);
    let p = reject_probe.lock().unwrap();
    assert!(p.reserved.is_empty());
    assert_eq!(p.released.len(), 1);
    drop(p);
    Ok(())
}

#[test]
fn link_capacity_backpressure_defers_producer_until_consumer_drains() -> Result<()> {
    let capacity_rows = 2;
    let (mut engine, probe) = build_engine(capacity_rows)?;
    engine.submit(gen_request(1, vec![1, 2], 4)?)?;

    let mut now = 0;
    let events = run_until_done(&mut engine, &mut now, 60)?;
    let audio_frames = events
        .iter()
        .filter(|e| matches!(e, EngineOutput::AudioFrame { .. }))
        .count();
    assert!(audio_frames >= 1);
    assert!(
        events.iter().any(
            |e| matches!(e, EngineOutput::Finished(done) if done.reason == FinishReason::Length)
        )
    );
    assert!(probe.lock().unwrap().max_in_link_rows <= capacity_rows);
    assert!(probe.lock().unwrap().reserved.is_empty());
    assert_eq!(engine.inspect().state.allocated_pages, 0);
    assert_eq!(engine.inspect().state.carried_bytes_used, 0);
    let _ = DeferReason::LinkCapacity;
    Ok(())
}

#[test]
fn cancellation_and_stage_two_failure_fan_out_release_all_lanes() -> Result<()> {
    let (mut engine, probe) = build_engine(2)?;
    engine.submit(gen_request(1, vec![1, 2], 3)?)?;
    assert_eq!(engine.inspect().state.sequence_count, 2);
    assert_eq!(engine.inspect().state.carried_bytes_used, CARRIED_BYTES);
    assert_eq!(probe.lock().unwrap().reserved.len(), 2);
    let cancelled = engine.cancel(RequestId::new(1)?)?;
    assert!(cancelled.iter().any(
        |e| matches!(e, EngineOutput::Finished(done) if done.reason == FinishReason::Cancelled)
    ));
    assert_eq!(engine.inspect().state.sequence_count, 0);
    assert_eq!(engine.inspect().state.allocated_pages, 0);
    assert_eq!(engine.inspect().state.carried_bytes_used, 0);
    assert!(probe.lock().unwrap().reserved.is_empty());
    assert_eq!(probe.lock().unwrap().released.len(), 2);

    let (mut failing, fail_probe) = build_engine_with(2, false, true)?;
    failing.submit(gen_request(2, vec![1, 2], 3)?)?;
    let mut now = 0;
    let mut saw_failed = false;
    for _ in 0..20 {
        now += 10;
        let out = failing.tick(now)?;
        if out.iter().any(|e| {
            matches!(
                e,
                EngineOutput::Finished(done) if matches!(done.reason, FinishReason::Failed(_))
            )
        }) {
            saw_failed = true;
            break;
        }
    }
    assert!(
        saw_failed,
        "expected stage-two failure to terminate request"
    );
    assert_eq!(failing.inspect().state.sequence_count, 0);
    assert_eq!(failing.inspect().state.allocated_pages, 0);
    assert_eq!(failing.inspect().state.carried_bytes_used, 0);
    assert!(fail_probe.lock().unwrap().reserved.is_empty());
    assert_eq!(fail_probe.lock().unwrap().released.len(), 2);
    Ok(())
}

#[test]
fn cross_program_edf_schedules_urgent_voice_stage_before_text_prefill() -> Result<()> {
    let (mut engine, probe) = build_engine(4)?;
    let req1 = RequestId::new(1)?;
    let req2 = RequestId::new(2)?;
    engine.submit(gen_request(1, vec![1, 2], 2)?)?;
    engine.set_stage_playback_deadline(req1, STAGE_TWO, Some(35))?;

    let _ = engine.tick(10)?;
    let mut r2 = gen_request(2, vec![1, 2], 2)?;
    r2.qos.ttft_slo_us = Some(10_000);
    engine.submit(r2)?;

    let _ = engine.tick(20)?;
    let out = engine.tick(30)?;
    assert!(
        out.iter()
            .any(|e| matches!(e, EngineOutput::AudioFrame { request, .. } if *request == req1)),
        "expected request 1 urgent stage-2 audio frame before request 2 prefill; got {out:?}"
    );
    let submitted = probe.lock().unwrap().submitted_stages.clone();
    assert_eq!(submitted[1], (STAGE_TWO, ProgramId::new(2)?, req1));
    assert_ne!(req1, req2);
    Ok(())
}
