use super::super::super::execution::*;
use crate::AttentionProfile;
use crate::constants::MAX_POOL_SLOTS;
use crate::device::ColdPath;
use crate::device::{CudaDevice, asynchronous::block_on};
use crate::loading::{LoadOptions, LoadedModel};
use crate::mlp::ProjectionWeight;
use crate::resident::lanes_attention_recorded;
use crate::resident::slot_batch::LANES_DISABLED;
use infer_core::{Error, Result, StateId};
use infer_core::{ModelId, RequestId};
use infer_ir::TokenBuffer;
use infer_ir::{ExecutionInput, ExecutionTask, OutputReadout};
use infer_model_providers::default_registry;
use infer_spi::media::MediaLimits;
use std::env::var;
use std::ops::Range;
use std::slice::from_ref;

/// Most prompts a replay carries; a pool of long-context slots may hold fewer.
const PROMPTS: usize = 6;
/// Tokens a replay decodes after its prompts, which read everything the prompts wrote.
const DECODE_STEPS: usize = 4;
/// Head length added per prompt seed, so continuing segments start at distinct positions.
const HEAD_STEP: usize = 3;
/// Shortest first chunk of a two-chunk prompt; every first chunk is short.
const CONTINUATION_HEAD: usize = 19;
/// Relative logit tolerance across the two prompt graphs' F32 reduction trees. Quantized
/// activations already move logits about 5% between batch widths, so only dense models are bound.
const LOGIT_TOLERANCE: f32 = 5.0e-3;
/// Relative logit tolerance between lane-batched and per-lane decode attention, whose kernels
/// round differently: BF16 tensor cores against F32.
const LANE_TOLERANCE: f32 = 2.0e-2;

fn fixture() -> Result<CudaExecutor> {
    CudaDevice::enable_kernel_cache()?;
    let loaded = LoadedModel::open(
        default_registry()?,
        CudaDevice::new(0)?,
        var("INFER_TEST_MODEL").map_err(|error| Error::invalid(error.to_string()))?,
        ModelId::ONE,
        LoadOptions {
            prefill_width: 0,
            mtp_depth: 0,
            autotune: false,
            attention_profile: AttentionProfile::Canonical,
            media: MediaLimits::NONE,
            ..LoadOptions::with_machine_table()
        },
    )?;
    let budget = loaded
        .device()
        .allocatable_memory_bytes(ColdPath::for_test())?
        .saturating_sub(loaded.device().profile()?.device_headroom_bytes())
        .saturating_sub(loaded.shared_scratch_bytes()?);
    let mut backend = CudaExecutor::new_automatic(loaded, budget, MAX_POOL_SLOTS)?;
    backend.capture_funded_pool();
    Ok(backend)
}

fn prompt(seed: usize, length: usize) -> Vec<u32> {
    (0..length)
        .map(|index| u32::try_from(1000 + (seed * 131 + index * 17) % 5000).unwrap_or(1000))
        .collect()
}

fn state(index: usize) -> Result<StateId> {
    StateId::new(u64::try_from(index + 1).map_err(|e| Error::invalid(e.to_string()))?)
}

fn run(backend: &mut CudaExecutor, tasks: &[ExecutionTask]) -> Result<Vec<Vec<f32>>> {
    backend.prepare_execution()?;
    let result = block_on(backend.execute(tasks));
    backend.follow(tasks, result.is_ok())?;
    let fence = block_on(backend.loaded.device().fence());
    backend.busy = false;
    fence?;
    Ok(result?.into_iter().map(|task| task.output.logits).collect())
}

fn prefill_task(id: StateId, buffer: &TokenBuffer) -> Result<ExecutionTask> {
    chunk_task(id, buffer, 0..buffer.len())
}

/// A chunk that ends its prompt reads logits; an earlier one, like the engine's, reads nothing.
fn chunk_task(id: StateId, buffer: &TokenBuffer, range: Range<usize>) -> Result<ExecutionTask> {
    let readout = if range.end == buffer.len() {
        OutputReadout::Logits
    } else {
        OutputReadout::None
    };
    Ok(ExecutionTask {
        next_prefix: None,
        generated_tokens: 0,
        plain_greedy: false,
        publish_prefix: None,
        request: RequestId::ONE,
        state: id,
        tokens: ExecutionInput::Prefill {
            span: buffer.span(range)?,
            readout,
        },
        sampling: None,
        media: None,
        stage: infer_core::StageId::ONE,
    })
}

fn greedy(logits: &[f32]) -> Result<u32> {
    let best = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index)
        .ok_or_else(|| Error::invariant("empty logits"))?;
    u32::try_from(best).map_err(|e| Error::invalid(e.to_string()))
}

/// Logits of every prompt and of `DECODE_STEPS` single-sequence decodes after it.
fn trace(backend: &mut CudaExecutor, together: bool) -> Result<Vec<Vec<Vec<f32>>>> {
    // One slot stays free for the idle-sequence check.
    let prompts = shared_prompts(backend)?.saturating_sub(1).max(2);
    trace_from(backend, together, (prompts, 0))
}

/// Each task's logits, from one step of all of them or, `together == false`, one step each: a
/// single task per step never reaches the ragged graph.
fn run_round(
    backend: &mut CudaExecutor,
    tasks: &[ExecutionTask],
    together: bool,
) -> Result<Vec<Vec<f32>>> {
    if tasks.is_empty() {
        return Ok(Vec::new());
    }
    if !together {
        let mut logits = Vec::with_capacity(tasks.len());
        for task in tasks {
            logits.extend(run(backend, from_ref(task))?);
        }
        return Ok(logits);
    }
    let logits = run(backend, tasks)?;
    assert!(
        backend.ragged.is_some(),
        "fixture captured no ragged program"
    );
    Ok(logits)
}

/// Prompts one replay carries: [`PROMPTS`], bounded by the pool's slots.
fn shared_prompts(backend: &CudaExecutor) -> Result<usize> {
    let width = backend.slots.as_ref().map_or(0, SlotPool::width);
    if width < 2 {
        return Err(Error::invalid("fixture pool holds fewer than two slots"));
    }
    Ok(width.min(PROMPTS))
}

/// [`trace`] for prompts prefilled in two chunks, the first `head + seed * HEAD_STEP` tokens long:
/// the second chunks continue at nonzero positions, and the first ones end no prompt and so
/// read no logits. `together` runs each round of chunks through one graph.
fn trace_from(
    backend: &mut CudaExecutor,
    together: bool,
    (prompts, head): (usize, usize),
) -> Result<Vec<Vec<Vec<f32>>>> {
    let heads: Vec<usize> = (0..prompts)
        .map(|seed| {
            if head == 0 {
                0
            } else {
                head + seed * HEAD_STEP
            }
        })
        .collect();
    let buffers: Vec<_> = (0..prompts)
        .map(|seed| TokenBuffer::from(prompt(seed, heads[seed] + 40 + seed * 4)))
        .collect();
    let mut firsts = Vec::new();
    let mut tasks = Vec::new();
    for (index, buffer) in buffers.iter().enumerate() {
        let id = state(index)?;
        backend.reserve_state_for(id, 256, OutputReadout::Logits)?;
        assert!(backend.states[&id].home.is_some());
        if heads[index] > 0 {
            firsts.push(chunk_task(id, buffer, 0..heads[index])?);
        }
        tasks.push(chunk_task(id, buffer, heads[index]..buffer.len())?);
    }
    assert!(
        run_round(backend, &firsts, together)?
            .iter()
            .all(Vec::is_empty),
        "a chunk that ends no prompt returned logits"
    );
    let first = run_round(backend, &tasks, together)?;
    let mut traces = Vec::new();
    for (index, (buffer, logits)) in buffers.iter().zip(first).enumerate() {
        let id = state(index)?;
        let mut token = greedy(&logits)?;
        let mut steps = vec![logits];
        for position in buffer.len()..buffer.len() + DECODE_STEPS {
            let task = ExecutionTask {
                next_prefix: None,
                generated_tokens: 0,
                plain_greedy: false,
                publish_prefix: None,
                request: RequestId::ONE,
                state: id,
                tokens: ExecutionInput::Decode { token, position },
                sampling: None,
                media: None,
                stage: infer_core::StageId::ONE,
            };
            let logits = run(backend, from_ref(&task))?
                .pop()
                .ok_or_else(|| Error::invariant("decode output"))?;
            token = greedy(&logits)?;
            steps.push(logits);
        }
        traces.push(steps);
    }
    for index in 0..prompts {
        backend.release_state(state(index)?)?;
    }
    Ok(traces)
}

/// Logits of every lane through the full-width decode graph at once. The decoded tokens are
/// fixed and differ between lanes, so two traces stay comparable whatever each would have chosen.
fn trace_lanes(backend: &mut CudaExecutor, prompts: usize) -> Result<Vec<Vec<Vec<f32>>>> {
    let buffers: Vec<_> = (0..prompts)
        .map(|seed| TokenBuffer::from(prompt(seed, 40 + seed * 4)))
        .collect();
    let mut tasks = Vec::new();
    for (index, buffer) in buffers.iter().enumerate() {
        let id = state(index)?;
        backend.reserve_state_for(id, 256, OutputReadout::Logits)?;
        tasks.push(prefill_task(id, buffer)?);
    }
    let mut first = Vec::new();
    for task in &tasks {
        first.extend(run(backend, from_ref(task))?);
    }
    let mut traces: Vec<Vec<Vec<f32>>> = first.into_iter().map(|logits| vec![logits]).collect();
    for step in 0..DECODE_STEPS {
        let mut decode = Vec::new();
        for (index, buffer) in buffers.iter().enumerate() {
            decode.push(ExecutionTask {
                next_prefix: None,
                generated_tokens: 0,
                plain_greedy: false,
                publish_prefix: None,
                request: RequestId::ONE,
                state: state(index)?,
                tokens: ExecutionInput::Decode {
                    token: 1000
                        + u32::try_from(index * DECODE_STEPS + step)
                            .map_err(|e| Error::invalid(e.to_string()))?,
                    position: buffer.len() + step,
                },
                sampling: None,
                media: None,
                stage: infer_core::StageId::ONE,
            });
        }
        for (index, logits) in run(backend, &decode)?.into_iter().enumerate() {
            traces[index].push(logits);
        }
    }
    for index in 0..prompts {
        backend.release_state(state(index)?)?;
    }
    Ok(traces)
}

/// Worst relative logit difference; dense models must also keep every greedy token.
fn compare(reference: &[Vec<Vec<f32>>], actual: &[Vec<Vec<f32>>], dense: bool) -> Result<f32> {
    assert_eq!(reference.len(), actual.len(), "lanes");
    let mut worst = 0.0_f32;
    for (lane, (expected, actual)) in reference.iter().zip(actual).enumerate() {
        assert_eq!(expected.len(), actual.len(), "lane {lane} steps");
        for (step, (expected, actual)) in expected.iter().zip(actual).enumerate() {
            assert_eq!(
                expected.len(),
                actual.len(),
                "lane {lane} step {step} logits"
            );
            assert!(
                expected.iter().chain(actual).all(|v| v.is_finite()),
                "lane {lane} step {step} holds a non-finite logit"
            );
            if dense {
                assert_eq!(
                    greedy(expected)?,
                    greedy(actual)?,
                    "lane {lane} step {step} changed its greedy token"
                );
            }
            let scale = expected
                .iter()
                .fold(0.0_f32, |m, v| m.max(v.abs()))
                .max(1.0);
            let error = expected
                .iter()
                .zip(actual)
                .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
            worst = worst.max(error / scale);
        }
    }
    Ok(worst)
}

fn dense_model(backend: &CudaExecutor) -> bool {
    !backend
        .loaded
        .test_weights()
        .projections
        .values()
        .any(|weight| matches!(weight, ProjectionWeight::Fp4(..)))
}

fn bits(traces: &[Vec<Vec<f32>>]) -> Vec<u32> {
    traces
        .iter()
        .flatten()
        .flatten()
        .map(|v| v.to_bits())
        .collect()
}

/// Lane-batched decode must read each lane's own rows, as per-lane launches do.
#[test]
#[ignore = "cuda-model: real CUDA checkpoint; run under safe-run with INFER_TEST_MODEL"]
fn lane_batched_decode_matches_per_lane_launches() -> Result<()> {
    let mut batched = fixture()?;
    assert!(
        lanes_attention_recorded() > 0,
        "the pool recorded no lane-batched attention"
    );
    let prompts = shared_prompts(&batched)?;
    let lanes = trace_lanes(&mut batched, prompts)?;
    drop(batched);
    LANES_DISABLED.set(true);
    let mut plain = fixture()?;
    let per_lane = trace_lanes(&mut plain, prompts)?;
    LANES_DISABLED.set(false);
    let worst = compare(&per_lane, &lanes, false)?;
    println!("worst relative logit difference: {worst}");
    assert!(worst <= LANE_TOLERANCE, "relative logit error {worst}");
    Ok(())
}

/// Prompts through one graph must leave the same logits and the same state as one at a time,
/// and must not disturb a resident sequence that is idle during the replay.
#[test]
#[ignore = "cuda-model: real CUDA checkpoint; run under safe-run with INFER_TEST_MODEL"]
fn multi_sequence_prompts_match_one_at_a_time() -> Result<()> {
    let mut backend = fixture()?;
    let dense = dense_model(&backend);
    let reference = trace(&mut backend, false)?;
    let control = trace(&mut backend, false)?;
    assert_eq!(bits(&reference), bits(&control));
    let shared = trace(&mut backend, true)?;
    let worst = compare(&reference, &shared, dense)?;
    println!("worst relative logit difference: {worst}");
    assert!(
        !dense || worst <= LOGIT_TOLERANCE,
        "relative logit error {worst}"
    );

    // A resident sequence keeps its state while other sequences replay.
    let quiet = state(PROMPTS)?;
    let buffer = TokenBuffer::from(prompt(99, 48));
    backend.reserve_state_for(quiet, 256, OutputReadout::Logits)?;
    let task = prefill_task(quiet, &buffer)?;
    let logits = run(&mut backend, from_ref(&task))?
        .pop()
        .ok_or_else(|| Error::invariant("quiet prompt"))?;
    let token = greedy(&logits)?;
    let decode = ExecutionTask {
        next_prefix: None,
        generated_tokens: 0,
        plain_greedy: false,
        publish_prefix: None,
        request: RequestId::ONE,
        state: quiet,
        tokens: ExecutionInput::Decode {
            token,
            position: buffer.len(),
        },
        sampling: None,
        media: None,
        stage: infer_core::StageId::ONE,
    };
    let _ = trace(&mut backend, true)?;
    let after = run(&mut backend, from_ref(&decode))?
        .pop()
        .ok_or_else(|| Error::invariant("quiet decode"))?;
    backend.release_state(quiet)?;

    let control = state(PROMPTS)?;
    backend.reserve_state_for(control, 256, OutputReadout::Logits)?;
    let task = prefill_task(control, &buffer)?;
    run(&mut backend, from_ref(&task))?;
    let decode = ExecutionTask {
        state: control,
        ..decode
    };
    let expected = run(&mut backend, from_ref(&decode))?
        .pop()
        .ok_or_else(|| Error::invariant("control decode"))?;
    assert_eq!(
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        after.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "a replay changed an idle resident sequence"
    );
    Ok(())
}

/// Prompts prefilled in two chunks through one graph must match one at a time, and a chunk that
/// ends no prompt must return no logits.
#[test]
#[ignore = "cuda-model: real CUDA checkpoint; run under safe-run with INFER_TEST_MODEL"]
fn continuing_prompts_match_one_at_a_time() -> Result<()> {
    let mut backend = fixture()?;
    let dense = dense_model(&backend);
    let prompts = shared_prompts(&backend)?;
    let reference = trace_from(&mut backend, false, (prompts, CONTINUATION_HEAD))?;
    let shared = trace_from(&mut backend, true, (prompts, CONTINUATION_HEAD))?;
    let worst = compare(&reference, &shared, dense)?;
    println!("worst relative logit difference: {worst}");
    assert!(
        !dense || worst <= LOGIT_TOLERANCE,
        "relative logit error {worst}"
    );
    Ok(())
}
