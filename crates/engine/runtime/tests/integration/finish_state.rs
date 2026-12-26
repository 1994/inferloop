//! What a finished request asks its backend to keep of its state.
use infer_test_support::fixtures as support;

use infer_core::{Error, FinishReason, MediaId, ModelId, RequestId, Result, StateId};
use infer_ir::{
    CanonicalRequest, DeviceCapabilities, ExecutionProgram, ExecutionTask, FinishedState,
    MediaInput, MediaItem, MediaPixels, MediaSegment, Modality, ModelIr, PrecisionPlan, Qos,
    RequestInput, Sampling, StepPlan, TaskOutput, Workload,
};
use infer_kernel_api::KernelRegistry;
use infer_runtime::{Engine, RuntimeConfig};
use infer_spi::{BackendProvider, ResourceCommand, ResourceTicket, execute_resource};
use std::collections::BTreeMap;
use std::iter::repeat_n;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use support::ProtocolBackend;

/// The declared double, recording each finished state, what it was asked to keep,
/// and exact published token sequences for real prefix reuse tests.
struct Recording {
    inner: ProtocolBackend,
    finished: Vec<(StateId, FinishedState)>,
    multimodal: bool,
    prefixes: Arc<Mutex<Vec<Vec<u32>>>>,
    state_tokens: BTreeMap<StateId, Vec<u32>>,
}
impl BackendProvider for Recording {
    type Ticket = <ProtocolBackend as BackendProvider>::Ticket;
    fn identity(&self) -> &str {
        self.inner.identity()
    }
    fn capabilities(&self) -> DeviceCapabilities {
        self.inner.capabilities()
    }
    fn formats(&self) -> infer_ir::BackendFormats {
        self.inner.formats()
    }
    fn supports_multimodal(&self) -> bool {
        self.multimodal
    }
    fn validate_program(&self, m: &ModelIr, p: &ExecutionProgram) -> Result<()> {
        self.inner.validate_program(m, p)
    }
    fn execution_graph(&self, model: &ModelIr) -> Result<infer_ir::DataflowGraph> {
        self.inner.execution_graph(model)
    }
    fn reserve_state(
        &mut self,
        state: StateId,
        request: infer_spi::StateReservation<'_>,
    ) -> Result<()> {
        self.state_tokens.insert(state, Vec::new());
        self.inner.reserve_state(state, request)
    }
    fn release_state(&mut self, state: StateId) -> Result<()> {
        self.state_tokens.remove(&state);
        self.inner.release_state(state)
    }
    fn finish_state(&mut self, state: StateId, kept: FinishedState) -> Result<()> {
        self.finished.push((state, kept));
        if kept == FinishedState::PublishPrefix
            && let Some(tokens) = self.state_tokens.get(&state)
        {
            self.prefixes
                .lock()
                .map_err(|_| Error::invariant("prefix store poisoned"))?
                .push(tokens.clone());
        }
        self.release_state(state)
    }
    fn reset_state(&mut self, state: StateId) -> Result<()> {
        if let Some(tokens) = self.state_tokens.get_mut(&state) {
            tokens.clear();
        }
        self.inner.reset_state(state)
    }
    fn reuse_prefix(&mut self, state: StateId, tokens: &[u32], maximum: usize) -> Result<usize> {
        let best = {
            let store = self
                .prefixes
                .lock()
                .map_err(|_| Error::invariant("prefix store poisoned"))?;
            store
                .iter()
                .map(|cached| {
                    cached
                        .iter()
                        .zip(tokens)
                        .take_while(|(a, b)| a == b)
                        .count()
                        .min(maximum)
                })
                .max()
                .unwrap_or(0)
        };
        let attached = self.inner.reuse_prefix(state, tokens, best)?;
        if attached > 0 {
            self.state_tokens.insert(state, tokens[..attached].to_vec());
        }
        Ok(attached)
    }
    fn begin_resource(&mut self, command: ResourceCommand) -> Result<ResourceTicket> {
        let (ticket, responder) = ResourceTicket::channel();
        responder
            .send(execute_resource(self, command))
            .map_err(|_| Error::invariant("inline receiver disappeared"))?;
        Ok(ticket)
    }
    fn submit(
        &mut self,
        p: &ExecutionProgram,
        s: &Arc<StepPlan>,
        tasks: &[ExecutionTask],
    ) -> Result<Self::Ticket> {
        for task in tasks {
            let entry = self.state_tokens.entry(task.state).or_default();
            if let Some(media) = &task.media {
                let start = entry.len();
                let end = start + task.tokens.delta(start)?.len();
                entry.extend_from_slice(&media.identity()[start..end]);
            } else {
                task.tokens.commit(entry)?;
            }
        }
        self.inner.submit(p, s, tasks)
    }
    fn poll(&mut self, ticket: &mut Self::Ticket) -> Result<Option<Vec<TaskOutput>>> {
        self.inner.poll(ticket)
    }
    fn recycle_output(&mut self, state: StateId, output: infer_ir::ModelOutput) -> Result<()> {
        self.inner.recycle_output(state, output)
    }
    fn recycle_batch(&mut self, outputs: Vec<TaskOutput>) -> Result<()> {
        self.inner.recycle_batch(outputs)
    }
}

fn engine_with(multimodal: bool) -> Result<Engine<Recording>> {
    let ir = support::model(ModelId::ONE);
    let mut inner = ProtocolBackend::new(4, 4, &ir)?.with_cached_prefix(usize::MAX);
    if multimodal {
        inner = inner.multimodal();
    }
    let backend = Recording {
        inner,
        finished: Vec::new(),
        multimodal,
        prefixes: Arc::new(Mutex::new(Vec::new())),
        state_tokens: BTreeMap::new(),
    };
    let mut kernels = KernelRegistry::default();
    kernels.register(&support::DeclaredKernels)?;
    Engine::new(
        backend,
        ir,
        PrecisionPlan::f32(),
        &kernels,
        RuntimeConfig::default(),
    )
}

fn engine() -> Result<Engine<Recording>> {
    engine_with(false)
}

fn request(id: u64, on_finish: FinishedState) -> Result<CanonicalRequest> {
    let mut request: CanonicalRequest = serde_json::from_value(serde_json::json!({
        "id": id, "model": 1,
        "input": {"Sequence": {"tokens": [1, 2, 3]}},
        "workload": {"Generate": {"max_new_tokens": 2}}
    }))
    .map_err(|error| Error::invalid(error.to_string()))?;
    request.on_finish = on_finish;
    Ok(request)
}

fn drain_from(engine: &mut Engine<Recording>, clock: &mut u64) -> Result<()> {
    for _ in 0..100 {
        let now = *clock;
        *clock += 1;
        engine.tick(now)?;
        engine.check_invariants()?;
        if engine.is_idle() {
            return Ok(());
        }
    }
    Err(Error::invariant("requests did not finish"))
}

fn drain(engine: &mut Engine<Recording>) -> Result<()> {
    let mut clock = 0;
    drain_from(engine, &mut clock)
}

fn kept(engine: &Engine<Recording>) -> Vec<FinishedState> {
    engine
        .backend()
        .finished
        .iter()
        .map(|(_, kept)| *kept)
        .collect()
}

#[test]
fn a_request_that_finishes_on_its_own_passes_on_what_it_asked_to_keep() -> Result<()> {
    let mut engine = engine()?;
    engine.submit(request(1, FinishedState::PublishPrefix)?)?;
    engine.submit(request(2, FinishedState::Release)?)?;
    drain(&mut engine)?;
    let mut finished = kept(&engine);
    finished.sort_by_key(|kept| *kept == FinishedState::Release);
    assert_eq!(
        finished,
        [FinishedState::PublishPrefix, FinishedState::Release]
    );
    Ok(())
}

#[test]
fn a_cancelled_request_keeps_nothing() -> Result<()> {
    let mut engine = engine()?;
    engine.submit(request(1, FinishedState::PublishPrefix)?)?;
    engine.tick(0)?;
    engine.cancel(RequestId::ONE)?;
    drain(&mut engine)?;
    assert_eq!(kept(&engine), [FinishedState::Release]);
    Ok(())
}

fn extend_request(id: u64, tokens: Vec<u32>, media: Vec<MediaInput>) -> Result<CanonicalRequest> {
    Ok(CanonicalRequest {
        id: RequestId::new(id)?,
        model: ModelId::ONE,
        session: None,
        input: RequestInput::Sequence {
            tokens: tokens.into(),
            media,
        },
        workload: Workload::Extend,
        qos: Qos::default(),
        sampling: Sampling::default(),
        prefix_boundary: None,
        on_finish: FinishedState::Release,
        extensions: BTreeMap::default(),
    })
}

fn segmented_audio_input(segments: &[(Range<usize>, usize, &str)]) -> MediaInput {
    let start = segments.first().map_or(0, |s| s.0.start);
    let end = segments.last().map_or(0, |s| s.0.end);
    let frames: usize = segments.iter().map(|s| s.1).sum();
    let media_segments: Vec<MediaSegment> = segments
        .iter()
        .map(|(span, seg_frames, digest)| MediaSegment {
            pixels: Arc::from(vec![0.25; 4 * *seg_frames]),
            grid: (1, 4, *seg_frames),
            span: span.clone(),
            content_digest: (*digest).to_owned(),
        })
        .collect();
    MediaInput {
        id: MediaId::ONE,
        modality: Modality::Audio,
        content_digest: "segmented-clip".into(),
        item: Some(MediaItem {
            modality: Modality::Audio,
            pixels: MediaPixels::Segments(Arc::from(media_segments)),
            grid: (1, 4, frames),
            span: start..end,
        }),
    }
}

#[test]
fn extend_workload_publishes_prefix_without_output_and_subsequent_generate_reuses_it() -> Result<()>
{
    let mut engine = engine()?;
    let mut clock = 0;
    let page = engine.config().block_size;
    let prefix: Vec<u32> = (1..=u32::try_from(page + 4).unwrap()).collect();
    engine.submit(extend_request(1, prefix.clone(), Vec::new())?)?;
    drain_from(&mut engine, &mut clock)?;

    let req1 = engine.request(RequestId::ONE)?;
    let done1 = req1.completed.as_ref().expect("extend must complete");
    assert_eq!(done1.reason, FinishReason::Completed);
    assert!(done1.output.is_none());
    assert_eq!(done1.measurement.output_tokens, 0);
    assert_eq!(kept(&engine), [FinishedState::PublishPrefix]);

    let mut full = prefix;
    full.extend([5, 6, 7]);
    let mut generate = request(2, FinishedState::Release)?;
    generate.input = RequestInput::Sequence {
        tokens: full.clone().into(),
        media: Vec::new(),
    };
    engine.submit(generate)?;
    drain_from(&mut engine, &mut clock)?;
    let done2 = engine
        .request(RequestId::new(2)?)?
        .completed
        .as_ref()
        .expect("generate must complete");
    assert_eq!(done2.measurement.cached_tokens, page + 4);
    Ok(())
}

#[test]
fn cancelled_extend_releases_state_without_publishing_prefix() -> Result<()> {
    let mut engine = engine()?;
    let mut clock = 1;
    engine.submit(extend_request(1, vec![1, 2, 3, 4], Vec::new())?)?;
    engine.tick(0)?;
    engine.cancel(RequestId::ONE)?;
    drain_from(&mut engine, &mut clock)?;
    assert_eq!(kept(&engine), [FinishedState::Release]);
    assert!(engine.backend().prefixes.lock().unwrap().is_empty());
    Ok(())
}

#[test]
fn segmented_audio_extend_reuses_completed_segments_and_rejects_mismatched_content() -> Result<()> {
    let mut engine = engine_with(true)?;
    let mut clock = 0;
    // Text prefix [1, 2], segment 0 at 2..6, segment 1 at 6..10, suffix [3].
    let mut tokens_seg0 = vec![1, 2];
    tokens_seg0.extend(repeat_n(10, 4));
    engine.submit(extend_request(
        1,
        tokens_seg0,
        vec![segmented_audio_input(&[(2..6, 8, "seg0-a")])],
    )?)?;
    drain_from(&mut engine, &mut clock)?;
    assert_eq!(
        engine
            .request(RequestId::ONE)?
            .completed
            .as_ref()
            .unwrap()
            .measurement
            .cached_tokens,
        0
    );

    // Growing clip (seg0-a + seg1-a) hits seg0-a completely (positions 0..6).
    let mut tokens_seg1 = vec![1, 2];
    tokens_seg1.extend(repeat_n(10, 8));
    engine.submit(extend_request(
        2,
        tokens_seg1.clone(),
        vec![segmented_audio_input(&[
            (2..6, 8, "seg0-a"),
            (6..10, 8, "seg1-a"),
        ])],
    )?)?;
    drain_from(&mut engine, &mut clock)?;
    assert_eq!(
        engine
            .request(RequestId::new(2)?)?
            .completed
            .as_ref()
            .unwrap()
            .measurement
            .cached_tokens,
        6
    );

    // Final Generate with seg0-a + seg1-a + suffix hits all 10 prefix tokens.
    let mut tokens_final = tokens_seg1.clone();
    tokens_final.push(3);
    let mut generate = request(3, FinishedState::Release)?;
    generate.input = RequestInput::Sequence {
        tokens: tokens_final.into(),
        media: vec![segmented_audio_input(&[
            (2..6, 8, "seg0-a"),
            (6..10, 8, "seg1-a"),
        ])],
    };
    engine.submit(generate)?;
    drain_from(&mut engine, &mut clock)?;
    assert_eq!(
        engine
            .request(RequestId::new(3)?)?
            .completed
            .as_ref()
            .unwrap()
            .measurement
            .cached_tokens,
        10
    );

    // Different audio content of identical length never hits the audio spans (only text prefix 0..2).
    let mut tokens_other = tokens_seg1;
    tokens_other.push(3);
    let mut other = request(4, FinishedState::Release)?;
    other.input = RequestInput::Sequence {
        tokens: tokens_other.into(),
        media: vec![segmented_audio_input(&[
            (2..6, 8, "seg0-different"),
            (6..10, 8, "seg1-a"),
        ])],
    };
    engine.submit(other)?;
    drain_from(&mut engine, &mut clock)?;
    assert_eq!(
        engine
            .request(RequestId::new(4)?)?
            .completed
            .as_ref()
            .unwrap()
            .measurement
            .cached_tokens,
        2
    );
    Ok(())
}
