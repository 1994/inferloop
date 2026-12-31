//! End-to-end GPU test for unified ragged batch execution inside `CudaExecutor`.
use super::super::super::execution::*;
use crate::AttentionProfile;
use crate::constants::{KV_BLOCK_TOKENS, MAX_POOL_SLOTS};
use crate::device::ColdPath;
use crate::device::{CudaDevice, asynchronous::block_on};
use crate::loading::{LoadOptions, LoadedModel};
use infer_core::{Error, ModelId, RequestId, Result, StateId};
use infer_ir::{ExecutionInput, ExecutionTask, OutputReadout, TokenBuffer};
use infer_model_providers::default_registry;
use infer_spi::media::MediaLimits;
use std::env::var;
use std::slice::from_ref;

const LOGIT_TOLERANCE: f32 = 2.0e-2;
const FOLLOW_UP_DECODES: usize = 3;

struct ScenarioTrace {
    l0: Vec<f32>,
    l1: Vec<f32>,
    l2: Vec<f32>,
    follow: Vec<Vec<f32>>,
}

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

fn prefill_task(id: StateId, buf: &TokenBuffer, plain_greedy: bool) -> Result<ExecutionTask> {
    Ok(ExecutionTask {
        next_prefix: None,
        generated_tokens: 0,
        plain_greedy,
        publish_prefix: None,
        request: RequestId::ONE,
        state: id,
        tokens: ExecutionInput::Prefill {
            span: buf.span(0..buf.len())?,
            readout: OutputReadout::Logits,
        },
        sampling: None,
        media: None,
        stage: infer_core::StageId::ONE,
    })
}

const fn decode_task(id: StateId, token: u32, position: usize, generated: usize) -> ExecutionTask {
    ExecutionTask {
        next_prefix: None,
        generated_tokens: generated,
        plain_greedy: false,
        publish_prefix: None,
        request: RequestId::ONE,
        state: id,
        tokens: ExecutionInput::Decode { token, position },
        sampling: None,
        media: None,
        stage: infer_core::StageId::ONE,
    }
}

fn run(
    backend: &mut CudaExecutor,
    tasks: &[ExecutionTask],
) -> Result<Vec<(Option<u32>, Vec<f32>)>> {
    backend.prepare_execution()?;
    let result = block_on(backend.execute(tasks));
    backend.follow(tasks, result.is_ok())?;
    let fence = block_on(backend.loaded.device().fence());
    backend.busy = false;
    fence?;
    Ok(result?
        .into_iter()
        .map(|task| (task.output.next_token, task.output.logits))
        .collect())
}

fn argmax(logits: &[f32]) -> Result<u32> {
    let best = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index)
        .ok_or_else(|| Error::invariant("empty logits"))?;
    u32::try_from(best).map_err(|e| Error::invalid(e.to_string()))
}

fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: len mismatch");
    let peak = expected
        .iter()
        .fold(0.0f32, |acc, v| acc.max(v.abs()))
        .max(1.0);
    let max_err = actual
        .iter()
        .zip(expected)
        .fold(0.0f32, |acc, (a, e)| acc.max((a - e).abs()));
    assert!(
        max_err <= LOGIT_TOLERANCE * peak,
        "{label}: max_err={max_err} peak={peak} ratio={}",
        max_err / peak
    );
}

fn run_scenario(
    backend: &mut CudaExecutor,
    prompts: &[TokenBuffer; 3],
    mixed: bool,
) -> Result<ScenarioTrace> {
    let [p0, p1, p2] = prompts;
    for i in 0..3 {
        backend.reserve_state_for(state(i)?, 256, OutputReadout::Logits)?;
    }
    let t0 = prefill_task(state(0)?, p0, false)?;
    let t1 = prefill_task(state(1)?, p1, false)?;
    let (l0, l1) = if mixed {
        let out = run(backend, &[t0, t1])?;
        (out[0].1.clone(), out[1].1.clone())
    } else {
        (
            run(backend, from_ref(&t0))?[0].1.clone(),
            run(backend, from_ref(&t1))?[0].1.clone(),
        )
    };
    let d0 = decode_task(state(0)?, argmax(&l0)?, p0.len(), 1);
    let d1 = decode_task(state(1)?, argmax(&l1)?, p1.len(), 1);
    let t2 = prefill_task(state(2)?, p2, false)?;
    let (d0_out, d1_out, l2) = if mixed {
        let out = run(backend, &[d0, d1, t2])?;
        (out[0].1.clone(), out[1].1.clone(), out[2].1.clone())
    } else {
        (
            run(backend, from_ref(&d0))?[0].1.clone(),
            run(backend, from_ref(&d1))?[0].1.clone(),
            run(backend, from_ref(&t2))?[0].1.clone(),
        )
    };
    let (mut tok0, mut tok1, mut tok2) = (argmax(&d0_out)?, argmax(&d1_out)?, argmax(&l2)?);
    let mut follow = Vec::new();
    for step in 0..FOLLOW_UP_DECODES {
        let tasks = [
            decode_task(state(0)?, tok0, p0.len() + 1 + step, 2 + step),
            decode_task(state(1)?, tok1, p1.len() + 1 + step, 2 + step),
            decode_task(state(2)?, tok2, p2.len() + step, 1 + step),
        ];
        let out = run(backend, &tasks)?;
        (tok0, tok1, tok2) = (argmax(&out[0].1)?, argmax(&out[1].1)?, argmax(&out[2].1)?);
        follow.push(out[2].1.clone());
    }
    for i in 0..3 {
        backend.release_state(state(i)?)?;
    }
    Ok(ScenarioTrace { l0, l1, l2, follow })
}

#[test]
#[ignore = "cuda-model: requires CUDA device and INFER_TEST_MODEL"]
fn executor_ragged_mixed_prefill_and_decode_matches_serial() -> Result<()> {
    let mut backend = fixture()?;
    assert!(
        backend.ragged.is_some(),
        "fixture pool did not capture a RaggedProgram"
    );
    let prompts = [
        TokenBuffer::from(prompt(0, 24)),
        TokenBuffer::from(prompt(1, 31)),
        TokenBuffer::from(prompt(2, 19)),
    ];
    let reference = run_scenario(&mut backend, &prompts, false)?;
    let ragged = run_scenario(&mut backend, &prompts, true)?;
    assert_close(&ragged.l0, &reference.l0, "step1 s0");
    assert_close(&ragged.l1, &reference.l1, "step1 s1");
    assert_close(&ragged.l2, &reference.l2, "step2 s2");
    for (step, (r, s)) in ragged.follow.iter().zip(&reference.follow).enumerate() {
        assert_close(r, s, &format!("follow-up decode step {step} s2"));
    }

    for i in 0..2 {
        backend.reserve_state_for(state(i)?, 256, OutputReadout::Logits)?;
    }
    let greedy_out = run(
        &mut backend,
        &[
            prefill_task(state(0)?, &prompts[0], true)?,
            prefill_task(state(1)?, &prompts[1], true)?,
        ],
    )?;
    assert_eq!(greedy_out[0].0, Some(argmax(&reference.l0)?));
    assert_eq!(greedy_out[1].0, Some(argmax(&reference.l1)?));
    assert_eq!(greedy_out[0].1, [] as [f32; 0]);
    assert_eq!(greedy_out[1].1, [] as [f32; 0]);
    for i in 0..2 {
        backend.release_state(state(i)?)?;
    }
    Ok(())
}

#[test]
#[ignore = "cuda-model: requires CUDA device and INFER_TEST_MODEL"]
fn a_finished_media_prompt_offers_prefixes_inside_and_after_its_items() -> Result<()> {
    let mut backend = fixture()?;
    let tokens = TokenBuffer::from(prompt(0, 2 * KV_BLOCK_TOKENS));
    let id = state(0)?;
    backend.reserve_state_for(id, 256, OutputReadout::Logits)?;
    let mut task = prefill_task(id, &tokens, false)?;
    run(&mut backend, from_ref(&task))?;
    let sequence = backend
        .states
        .get_mut(&id)
        .ok_or_else(|| Error::invariant("missing sequence"))?;

    task.publish_prefix = Some(KV_BLOCK_TOKENS);
    assert_eq!(
        reusable_prefix(sequence, &task, true),
        Some(KV_BLOCK_TOKENS)
    );
    assert!(!sequence.holds_media());

    // An item of 20 rows that spans 6 positions, then text.
    let (items_end, item_positions) = (20, 6);
    let next_rotary = tokens.len() - items_end + item_positions;
    sequence.anchor_rotary(items_end, tokens.len(), next_rotary)?;
    assert!(sequence.holds_media());
    assert_eq!(
        reusable_prefix(sequence, &task, true),
        Some(KV_BLOCK_TOKENS)
    );
    assert_eq!(
        sequence.rotary_at(KV_BLOCK_TOKENS),
        KV_BLOCK_TOKENS - items_end + item_positions
    );
    assert_eq!(sequence.rotary_at(tokens.len()), next_rotary);

    // The boundary falls inside the item.
    sequence.anchor_rotary(KV_BLOCK_TOKENS + 1, tokens.len(), next_rotary)?;
    assert_eq!(
        reusable_prefix(sequence, &task, true),
        Some(KV_BLOCK_TOKENS)
    );
    backend.release_state(id)?;
    Ok(())
}
