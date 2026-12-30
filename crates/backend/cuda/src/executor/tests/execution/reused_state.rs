//! A sequence on storage another sequence used must see only its own state: a reset clears the
//! recurrent states and leaves attention KV beyond the new sequence's positions as it was.
use super::super::super::execution::*;
use crate::AttentionProfile;
use crate::constants::MAX_POOL_SLOTS;
use crate::device::ColdPath;
use crate::device::{CudaDevice, asynchronous::block_on};
use crate::loading::{LoadOptions, LoadedModel};
use infer_core::{Error, Result, StateId};
use infer_core::{ModelId, RequestId};
use infer_ir::TokenBuffer;
use infer_ir::{ExecutionInput, ExecutionTask, OutputReadout};
use infer_model_providers::default_registry;
use infer_spi::media::MediaLimits;
use std::env::var;
use std::slice::from_ref;

/// Positions each test sequence reserves.
const CAPACITY: usize = 512;
/// The earlier sequence writes this many prompt positions, past every later one.
const LONG_PROMPT: usize = 300;
/// Prompt of the sequence checked against a fresh run.
const SHORT_PROMPT: usize = 40;
/// Decode steps after each prompt, which read every position the prompt wrote.
const DECODE_STEPS: usize = 4;

fn fixture() -> Result<CudaExecutor> {
    CudaDevice::enable_kernel_cache()?;
    let loaded = LoadedModel::open(
        default_registry()?,
        CudaDevice::new(0)?,
        var("INFER_TEST_MODEL").map_err(|error| Error::invalid(error.to_string()))?,
        ModelId::ONE,
        LoadOptions {
            // The automatic width, as a server selects it.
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

fn run(backend: &mut CudaExecutor, task: &ExecutionTask) -> Result<Vec<f32>> {
    backend.prepare_execution()?;
    let result = block_on(backend.execute(from_ref(task)));
    let fence = block_on(backend.loaded.device().fence());
    backend.busy = false;
    fence?;
    result?
        .pop()
        .map(|output| output.output.logits)
        .ok_or_else(|| Error::invariant("task output"))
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

fn task(state: StateId, tokens: ExecutionInput) -> ExecutionTask {
    ExecutionTask {
        next_prefix: None,
        generated_tokens: 0,
        plain_greedy: false,
        publish_prefix: None,
        request: RequestId::ONE,
        state,
        tokens,
        sampling: None,
        media: None,
        stage: infer_core::StageId::ONE,
    }
}

/// Bits of the prompt's logits and of each greedy decode step after it, on a new state `id`.
fn trace(backend: &mut CudaExecutor, id: u64, seed: usize, length: usize) -> Result<Vec<u32>> {
    let state = StateId::new(id)?;
    let prompt: Vec<u32> = (0..length)
        .map(|index| u32::try_from(1000 + (seed * 131 + index * 17) % 5000).unwrap_or(1000))
        .collect();
    let buffer = TokenBuffer::from(prompt);
    backend.reserve_state_for(state, CAPACITY, OutputReadout::Logits)?;
    assert!(
        backend.states[&state].home.is_some(),
        "fixture serves without a slot pool"
    );
    let prefill = ExecutionInput::Prefill {
        span: buffer.span(0..length)?,
        readout: OutputReadout::Logits,
    };
    let mut logits = run(backend, &task(state, prefill))?;
    let mut bits: Vec<u32> = logits.iter().map(|value| value.to_bits()).collect();
    for position in length..length + DECODE_STEPS {
        let decode = ExecutionInput::Decode {
            token: greedy(&logits)?,
            position,
        };
        logits = run(backend, &task(state, decode))?;
        bits.extend(logits.iter().map(|value| value.to_bits()));
    }
    backend.release_state(state)?;
    Ok(bits)
}

#[test]
#[ignore = "cuda-model: real CUDA checkpoint; run under safe-run with INFER_TEST_MODEL"]
fn a_sequence_on_reused_storage_matches_a_fresh_one() -> Result<()> {
    let mut backend = fixture()?;
    let fresh = trace(&mut backend, 1, 0, SHORT_PROMPT)?;
    // Leaves recurrent state and KV at every position the next sequence will touch, and beyond.
    trace(&mut backend, 2, 1, LONG_PROMPT)?;
    let reused = trace(&mut backend, 3, 0, SHORT_PROMPT)?;
    assert!(
        fresh == reused,
        "a sequence on reused storage read state its predecessor left"
    );
    Ok(())
}
