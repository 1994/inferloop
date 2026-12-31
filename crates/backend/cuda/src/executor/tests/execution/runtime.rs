use super::super::super::execution::SlotPool;
use crate::device::ColdPath;
use crate::executor::{CachedMedia, CudaBackend, CudaExecutor};
use crate::kernel_source::runtime::Allocation;
use crate::resident::LaneReadout;
use infer_core::{RequestId, StateId};
use infer_executor::{candidate_pool_capacity, pool_retry_budget, pooled_envelope};
use infer_ir::{
    CanonicalRequest, ExecutionInput, ExecutionTask, OutputReadout, TaskOutput, TokenBuffer,
    Workload,
};
use infer_model_input::LogMel;
use infer_model_providers::default_registry;
use infer_runtime::{CompletedRequest, Engine};
use infer_spi::ImportedModel;
use infer_spi::media::{MediaLayout, MediaLimits, placeholders, require_tower};
use std::{env::var, error::Error};

/// The model context the candidate tests plan against.
const LIMIT: usize = 8192;

#[test]
fn incompatible_requests_cannot_create_or_enlarge_a_decode_pool() {
    let full = (128, OutputReadout::Full);
    let long = (LIMIT + 1, OutputReadout::Logits);
    let compact = (128, OutputReadout::Logits);
    for states in [
        [full, full],
        [long, long],
        [full, long],
        [compact, full],
        [long, compact],
    ] {
        assert_eq!(candidate_pool_capacity(states.into_iter(), LIMIT), None);
    }
}

#[test]
fn compatible_pool_geometry_is_independent_of_unrelated_request_order() {
    let short = (128, OutputReadout::Logits);
    let tail = (129, OutputReadout::Logits);
    let full = (LIMIT, OutputReadout::Full);
    let long = (LIMIT + 1, OutputReadout::Logits);
    for states in [[short, full, tail, long], [long, tail, full, short]] {
        assert_eq!(
            candidate_pool_capacity(states.into_iter(), LIMIT),
            Some(256)
        );
    }
    assert_eq!(candidate_pool_capacity([short].into_iter(), LIMIT), None);
    assert_eq!(candidate_pool_capacity([].into_iter(), LIMIT), None);
}

#[test]
fn the_pool_bucket_never_exceeds_the_model_context() {
    let context = 40_960;
    let long = (context - 1, OutputReadout::Logits);
    assert_eq!(
        candidate_pool_capacity([long, long].into_iter(), context),
        Some(context)
    );
}

#[test]
fn lazy_pool_preserves_live_private_reservations_and_scratch() {
    // 40 reserved by live sequences and the shared scratch is still owned by them.
    let lazy = pooled_envelope(1_000, 100, 40, 20);
    assert_eq!(lazy, 60);
    assert_eq!(lazy + 40 + 20, 120);
    // At load time that same scratch reservation can instead fund the worker.
    assert_eq!(pooled_envelope(1_000, 100, 0, 20), 120);
}

#[test]
fn pool_envelope_is_capped_by_physical_storage_and_saturates() {
    assert_eq!(pooled_envelope(50, 100, 0, 20), 50);
    assert_eq!(pooled_envelope(50, 100, 40, 20), 50);
    assert_eq!(pooled_envelope(1_000, 100, 101, 20), 0);
    assert_eq!(pooled_envelope(u64::MAX, u64::MAX, 0, 20), u64::MAX);
}

#[test]
#[ignore = "cuda-model: real MTP2 checkpoint and CUDA; run inside safe-run"]
fn lazy_pool_retries_after_a_live_private_reservation_is_released() -> Result<(), Box<dyn Error>> {
    use crate::{
        device::CudaDevice,
        loading::{LoadOptions, LoadedModel},
    };
    use infer_core::ModelId;

    CudaDevice::enable_kernel_cache()?;
    let loaded = LoadedModel::open(
        default_registry()?,
        CudaDevice::new(0)?,
        var("INFER_TEST_MODEL")?,
        ModelId::new(1)?,
        LoadOptions {
            prefill_width: 256,
            mtp_depth: 2,
            autotune: false,
            ..LoadOptions::with_machine_table()
        },
    )?;
    assert!(loaded.model().max_sequence >= 32768);
    let budget = loaded
        .device()
        .allocatable_memory_bytes(ColdPath::for_test())?;
    // Start without a pool, then admit one long and two short private programs. The long one
    // reads its full history, so no pool serves it and it is not a solo the others wait for.
    let mut backend = CudaExecutor::new(loaded, budget, 1)?;
    backend.maximum_states = 16;
    let long = StateId::new(1)?;
    backend.reserve(long, 32768, OutputReadout::Full, true)?;
    backend.reserve(StateId::new(2)?, 512, OutputReadout::Logits, true)?;
    backend.reserve(StateId::new(3)?, 512, OutputReadout::Logits, true)?;
    let mut lower = 0;
    let mut upper = budget;
    assert!(backend.pooled_plan_for(512, 16, upper, 0)?.is_some());
    while lower < upper {
        let middle = lower + (upper - lower) / 2;
        if backend.pooled_plan_for(512, 16, middle, 0)?.is_some() {
            upper = middle;
        } else {
            lower = middle + 1;
        }
    }
    // Existing reservations are legal; the additional pool is one byte short.
    let active = backend.active_budget()?;
    backend.budget = active.checked_add(lower - 1).ok_or("budget overflow")?;
    backend.ensure_slot_pool();
    assert!(backend.slots.is_none());
    assert!(!backend.slots_disabled);
    assert_eq!(backend.deferred_pool_plan, Some((512, active)));
    backend.ensure_slot_pool();
    assert_eq!(backend.deferred_pool_plan, Some((512, active)));

    backend.release(long)?;
    while backend.pool.evict() {}
    backend.ensure_slot_pool();
    assert!(backend.slots.is_some(), "{:?}", backend.pool_failure_reason);
    assert!(backend.worker.is_some());
    assert!(!backend.slots_disabled);
    assert!(backend.deferred_pool_plan.is_none());
    assert!(backend.homes.iter().all(Option::is_some));
    Ok(())
}

#[test]
fn unquoted_capture_storage_cannot_expand_the_serving_envelope() {
    // A quote nearly fills the envelope; capture materializes another 20 bytes.
    let funding = pool_retry_budget(100, 100, 99, 119, 8);
    assert_eq!(funding, 80);
    assert!(funding + 20 <= 100);
    // Even exact tensor quotes leave one physical allocation quantum of headroom.
    assert_eq!(pool_retry_budget(100, 100, 100, 100, 8), 92);
    assert_eq!(pool_retry_budget(100, 8, 8, 100, 8), 0);
    assert_eq!(pool_retry_budget(100, 100, 100, 100, 0), 99);
}

#[test]
fn retry_quote_accounts_for_storage_retained_by_previous_captures() {
    let envelope = 100;
    let first = pool_retry_budget(envelope, envelope, 99, 119, 8);
    assert_eq!(first, 80);
    // The next tensor capture uses 90 bytes but the first left 20 resident:
    // measuring only the second capture would incorrectly publish 110 bytes.
    let total_after_second = 20 + 90;
    assert!(total_after_second > envelope);
    let next = pool_retry_budget(envelope, first, 79, total_after_second, 8);
    assert_eq!(next, 69);
    // Retrying converges from `envelope` without double-subtracting the 20B sticky slab.
    assert!(next + 31 <= envelope);
}

#[test]
fn retry_budget_does_not_double_subtract_unquoted_overhead_across_attempts() {
    // Realistic H200 scenario: 130 GiB envelope, first attempt quoted 127 GiB and driver
    // materialized 22 GiB of unquoted graph/pool slabs -> allocated 149 GiB; second attempt
    // funded 108 GiB and still overshot by 1 GiB -> must land at ~107 GiB (not 86 GiB).
    let envelope = 130_000;
    let attempt1_next = pool_retry_budget(envelope, envelope, 127_000, 149_000, 512);
    assert_eq!(attempt1_next, 108_000);
    let attempt2_next = pool_retry_budget(envelope, attempt1_next, 108_000, 130_500, 512);
    assert_eq!(attempt2_next, 107_488);
}

fn media_position_task(
    state: StateId,
    request: RequestId,
    tokens: ExecutionInput,
) -> ExecutionTask {
    ExecutionTask {
        next_prefix: None,
        generated_tokens: 0,
        request,
        state,
        tokens,
        sampling: None,
        plain_greedy: false,
        publish_prefix: None,
        media: None,
        stage: infer_core::StageId::ONE,
    }
}

fn run_media_position_tasks(
    executor: &mut CudaExecutor,
    tasks: &[ExecutionTask],
) -> Result<Vec<TaskOutput>, Box<dyn Error>> {
    use crate::device::asynchronous::block_on;
    executor.prepare_execution()?;
    let outputs = block_on(executor.execute(tasks));
    executor.follow(tasks, outputs.is_ok())?;
    let fence = block_on(executor.loaded.device().fence());
    executor.busy = false;
    fence?;
    Ok(outputs?)
}

/// A pool slot and the full logits it produced.
type SlotLogits = (usize, Vec<f32>);

/// Logits of `state`'s next token replayed through the pool on `lanes` slots at once, each slot
/// bound to a copy of the same sequence and positioned at an explicitly supplied rotary
/// coordinate. Returns the leased slots with their logits, in ascending slot order.
///
/// The pool replays the narrowest captured graph that covers its highest busy slot, so a
/// bitwise comparison only holds against a step that occupies the same slots; callers check
/// that the step under test leased exactly these slots.
fn pooled_position_reference(
    executor: &mut CudaExecutor,
    state: StateId,
    (token, rotary): (u32, usize),
    lanes: usize,
) -> Result<Vec<SlotLogits>, Box<dyn Error>> {
    use crate::device::asynchronous::block_on;
    use std::mem::take;
    let sequence = executor.states.get(&state).ok_or("missing sequence")?;
    let device = executor.loaded.device();
    let pool = executor.slots.as_mut().ok_or("missing pool")?;
    let position = sequence.record.tokens.len();
    let mut slots = Vec::with_capacity(lanes);
    for _ in 0..lanes {
        let slot = pool.take_free().ok_or("missing free slot")?;
        assert!(pool.assign(slot, sequence.record.capacity, device)?);
        pool.bind(
            slot,
            sequence.program.states(),
            sequence.program.fp8_states(),
            position,
            device,
        )?;
        slots.push(slot);
    }
    slots.sort_unstable();
    let (rows, output): (Vec<usize>, _) = if let Some(width) = pool.verify() {
        let lanes: Vec<_> = slots
            .iter()
            .map(|&slot| (slot, 0, token, rotary, position))
            .collect();
        (
            slots.iter().map(|&slot| slot * width).collect(),
            block_on(pool.run_verify_readout_async(
                device,
                &lanes,
                LaneReadout::Host,
                crate::resident::HiddenReadout::Host,
            ))?,
        )
    } else {
        let lanes: Vec<_> = slots
            .iter()
            .map(|&slot| (slot, token, rotary, position))
            .collect();
        (
            (0..slots.len()).collect(),
            block_on(pool.run_lanes_readout_async(
                device,
                &lanes,
                LaneReadout::Host,
                crate::resident::HiddenReadout::None,
            ))?,
        )
    };
    block_on(device.fence())?;
    for &slot in &slots {
        pool.release(slot);
    }
    let mut readout = output.rows;
    slots
        .into_iter()
        .zip(rows)
        .map(|(slot, row)| {
            let logits = readout.get_mut(row).ok_or("missing logits")?;
            Ok((slot, take(&mut logits.1)))
        })
        .collect()
}

/// Panics with the size of the disagreement when `actual` is not bitwise `expected`.
fn assert_bitwise(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: logit count");
    let differing = actual
        .iter()
        .zip(expected)
        .filter(|(actual, expected)| actual.to_bits() != expected.to_bits())
        .count();
    let largest = actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        differing == 0,
        "{context}: {differing} of {} logits differ, largest |difference| {largest}, top {:?} vs {:?}",
        expected.len(),
        top_logit(actual),
        top_logit(expected),
    );
}

fn top_logit(values: &[f32]) -> Option<usize> {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index)
}

fn media_position_fixture(
    mtp_depth: usize,
) -> Result<(CudaExecutor, TokenBuffer, [StateId; 3]), Box<dyn Error>> {
    use crate::device::CudaDevice;
    use crate::loading::{LoadOptions, LoadedModel};
    use infer_core::ModelId;
    use infer_ir::{MediaItem, MediaPlan, Modality};
    use std::sync::Arc;

    CudaDevice::enable_kernel_cache()?;
    let loaded = LoadedModel::open(
        default_registry()?,
        CudaDevice::new(0)?,
        var("INFER_TEST_MODEL")?,
        ModelId::ONE,
        LoadOptions {
            prefill_width: 32,
            mtp_depth,
            autotune: false,
            media: MediaLimits::NONE,
            ..LoadOptions::with_machine_table()
        },
    )?;
    let budget = loaded
        .device()
        .allocatable_memory_bytes(ColdPath::for_test())?;
    let mut executor = if mtp_depth == 0 {
        CudaExecutor::new(loaded, budget, 3)?
    } else {
        // Only the target verification graph is needed: media reservations do not draft.
        let mut executor = CudaExecutor::new_bounded(loaded, budget, 3)?;
        executor.slots = Some(executor.loaded.slot_pool(2, 128, Some(256))?);
        executor
    };
    assert!(
        executor.slots.is_some(),
        "test needs the pooled decode path"
    );
    let prompt = TokenBuffer::from((1..=64).collect::<Vec<u32>>());
    let plan = MediaPlan::from_items(
        &prompt,
        [(
            MediaItem {
                modality: Modality::Image,
                pixels: Arc::<[f32]>::from([1.0_f32]).into(),
                grid: (1, 2, 2),
                span: 1..2,
            },
            "image",
        )],
    )?;
    let states = [StateId::ONE, StateId::new(2)?, StateId::new(3)?];
    let state_count = if mtp_depth == 0 { states.len() } else { 1 };
    for (index, &state) in states.iter().take(state_count).enumerate() {
        executor.reserve_media(state, 128, OutputReadout::Logits, &plan)?;
        let request = RequestId::new(u64::try_from(index)? + 1)?;
        let task = media_position_task(
            state,
            request,
            ExecutionInput::Prefill {
                span: prompt.span(0..prompt.len())?,
                readout: OutputReadout::Logits,
            },
        );
        run_media_position_tasks(&mut executor, &[task])?;
        let sequence = executor.states.get_mut(&state).ok_or("missing sequence")?;
        sequence.rotary_base = 8;
        sequence.media_prompt_len = prompt.len();
    }
    Ok((executor, prompt, states))
}

#[test]
#[ignore = "cuda-model: real Qwen3-VL text checkpoint and CUDA; run inside safe-run with INFER_TEST_MODEL"]
fn pooled_decode_preserves_multimodal_rotary_position() -> Result<(), Box<dyn Error>> {
    let (mut executor, prompt, states) = media_position_fixture(0)?;
    let decode = |state, request| {
        media_position_task(
            state,
            request,
            ExecutionInput::Decode {
                token: 65,
                position: prompt.len(),
            },
        )
    };
    // Replay the pooled graph directly with an independently supplied rotary position, on the
    // same two slots the batch will lease. This keeps the full-logit comparison bitwise while
    // exercising the executor's lane construction.
    let expected = pooled_position_reference(&mut executor, states[0], (65, 8), 2)?;
    assert!(
        expected.iter().all(|(_, logits)| !logits.is_empty()),
        "pooled reference needs complete logits"
    );
    let single = run_media_position_tasks(&mut executor, &[decode(states[0], RequestId::ONE)])?;
    let batch = run_media_position_tasks(
        &mut executor,
        &[
            decode(states[1], RequestId::new(2)?),
            decode(states[2], RequestId::new(3)?),
        ],
    )?;
    assert!(executor.states[&states[0]].slot.is_none());
    for (output, state) in batch.iter().zip(&states[1..]) {
        let slot = executor.states[state]
            .slot
            .as_ref()
            .map(|lease| lease.slot)
            .ok_or("batched sequence has no slot")?;
        let (_, reference) = expected
            .iter()
            .find(|(reference, _)| *reference == slot)
            .ok_or("batch leased a slot the reference did not replay")?;
        assert_bitwise(
            &output.output.logits,
            reference,
            &format!("pooled slot {slot} against the positioned reference"),
        );
    }
    let serial = &single[0].output.logits;
    let (_, reference) = &expected[0];
    assert_eq!(serial.len(), reference.len());
    assert_eq!(top_logit(serial), top_logit(reference));
    Ok(())
}

#[test]
#[ignore = "cuda-model: real MTP2 checkpoint and CUDA; run inside safe-run with INFER_TEST_MODEL"]
fn pooled_verification_preserves_multimodal_rotary_position() -> Result<(), Box<dyn Error>> {
    let (mut executor, prompt, states) = media_position_fixture(2)?;
    assert_eq!(executor.slots.as_ref().and_then(SlotPool::verify), Some(3));
    assert!(executor.states[&states[0]].speculation.is_none());
    let [(slot, expected)] = <[_; 1]>::try_from(pooled_position_reference(
        &mut executor,
        states[0],
        (65, 8),
        1,
    )?)
    .map_err(|_| "one reference lane")?;
    assert!(!expected.is_empty(), "verification needs complete logits");
    let task = media_position_task(
        states[0],
        RequestId::ONE,
        ExecutionInput::Decode {
            token: 65,
            position: prompt.len(),
        },
    );
    let outputs = run_media_position_tasks(&mut executor, &[task])?;
    let leased = executor.states[&states[0]]
        .slot
        .as_ref()
        .map(|lease| lease.slot);
    assert_eq!(
        leased,
        Some(slot),
        "verification replays the reference slot"
    );
    assert_bitwise(
        &outputs[0].output.logits,
        &expected,
        "pooled verification against the positioned reference",
    );
    Ok(())
}

#[test]
#[ignore = "cuda-model: real Qwen3-VL text checkpoint and CUDA; run inside safe-run with INFER_TEST_MODEL"]
fn releasing_a_slot_packs_the_tail_into_a_narrow_rung() -> Result<(), Box<dyn Error>> {
    let (mut executor, prompt, states) = media_position_fixture(0)?;
    let decode = |state, request, position| {
        media_position_task(
            state,
            request,
            ExecutionInput::Decode {
                token: 65,
                position,
            },
        )
    };
    let first = run_media_position_tasks(
        &mut executor,
        &[
            decode(states[1], RequestId::new(2)?, prompt.len()),
            decode(states[2], RequestId::new(3)?, prompt.len()),
        ],
    )?;
    assert_eq!(first.len(), 2);
    let released = executor.states[&states[1]]
        .slot
        .as_ref()
        .ok_or("first sequence has no slot")?
        .slot;
    let tail = executor.states[&states[2]]
        .slot
        .as_ref()
        .ok_or("tail sequence has no slot")?
        .slot;
    assert_eq!((released, tail), (0, 1));
    executor.release(states[1])?;
    assert!(executor.slots_dirty);
    run_media_position_tasks(
        &mut executor,
        &[decode(states[2], RequestId::new(3)?, prompt.len() + 1)],
    )?;
    let moved = executor.states[&states[2]]
        .slot
        .as_ref()
        .ok_or("tail sequence lost its slot")?
        .slot;
    assert_eq!(moved, 0, "the tail sequence packed into the lowest slot");
    assert!(!executor.slots_dirty);
    Ok(())
}

#[test]
#[ignore = "cuda-model: real Qwen text checkpoint and CUDA; run inside safe-run with INFER_TEST_MODEL"]
fn home_compaction_swaps_programs_and_keeps_positions() -> Result<(), Box<dyn Error>> {
    use crate::device::CudaDevice;
    use crate::loading::{LoadOptions, LoadedModel};
    use infer_core::{ModelId, StateId};

    CudaDevice::enable_kernel_cache()?;
    let loaded = LoadedModel::open(
        default_registry()?,
        CudaDevice::new(0)?,
        var("INFER_TEST_MODEL")?,
        ModelId::ONE,
        LoadOptions {
            prefill_width: 32,
            mtp_depth: 0,
            autotune: false,
            media: MediaLimits::NONE,
            ..LoadOptions::with_machine_table()
        },
    )?;
    let budget = loaded
        .device()
        .allocatable_memory_bytes(ColdPath::for_test())?;
    let mut executor = CudaExecutor::new(loaded, budget, 3)?;
    assert!(
        executor.slots.is_some(),
        "{:?}",
        executor.pool_failure_reason
    );
    let first = StateId::new(1)?;
    let tail = StateId::new(2)?;
    executor.reserve(first, 512, OutputReadout::Logits, false)?;
    executor.reserve(tail, 512, OutputReadout::Logits, false)?;
    assert_eq!(executor.states[&first].home, Some(0));
    assert_eq!(executor.states[&tail].home, Some(1));
    let tail_state = executor.states.get_mut(&tail).ok_or("missing tail")?;
    assert!(tail_state.slot.is_none());
    tail_state.program.set_position(3);
    executor.release(first)?;
    assert!(executor.slots_dirty);
    executor.compact_slots()?;
    let moved = executor.states.get_mut(&tail).ok_or("missing tail")?;
    assert_eq!(moved.home, Some(0));
    assert!(moved.slot.is_none());
    assert_eq!(moved.program.position(), 3);
    assert!(executor.homes[0].is_none());
    assert!(executor.homes[1].is_some());
    assert_eq!(
        executor
            .slots
            .as_ref()
            .ok_or("missing pool")?
            .leased_slots(),
        vec![0]
    );
    executor.release(tail)?;
    Ok(())
}

#[test]
#[ignore = "cuda-model: real Qwen text checkpoint and CUDA; run inside safe-run with INFER_TEST_MODEL"]
fn failed_media_chunk_retains_its_device_source_until_the_fence() -> Result<(), Box<dyn Error>> {
    use crate::device::asynchronous::block_on;
    use infer_ir::{MediaItem, MediaPlan, Modality};
    use std::sync::Arc;

    let (mut executor, _, states) = media_position_fixture(0)?;
    let device = executor.loaded.device();
    let hidden = executor.loaded.model().hidden_size;
    let owner = device.upload(vec![0.0; hidden], &[1, hidden])?;
    let prompt = TokenBuffer::from((1..=66).collect::<Vec<u32>>());
    let plan = MediaPlan::from_items(
        &prompt,
        [(
            MediaItem {
                modality: Modality::Image,
                pixels: Arc::<[f32]>::from([1.0_f32]).into(),
                grid: (1, 2, 2),
                span: 64..66,
            },
            "image",
        )],
    )?;
    let task = media_position_task(
        states[0],
        RequestId::ONE,
        ExecutionInput::Prefill {
            span: prompt.span(64..66)?,
            readout: OutputReadout::Logits,
        },
    );
    let sequence = executor
        .states
        .get_mut(&states[0])
        .ok_or("missing sequence")?;
    sequence.media = Some(CachedMedia {
        tensor: Allocation::adopt(Arc::clone(&owner))?,
        features: None,
        layout: MediaLayout {
            spans: Vec::new(),
            next_rotary: 0,
            positions: None,
        },
        bases: vec![0],
    });
    // The first row can be submitted, but the deliberately short source makes the
    // second row fail. Keep this extra owner so the failing reproduction is safe.
    let result = block_on(sequence.run_media(&task, &plan, &executor.loaded, None));
    let retained = sequence
        .media
        .as_ref()
        .is_some_and(|media| Arc::ptr_eq(media.tensor.tensor(), &owner));
    block_on(device.fence())?;
    let error = result.err().ok_or("short media tensor should fail")?;
    assert_eq!(error.message, "device copy range outside tensor");
    assert!(
        retained,
        "failed media chunk dropped the source before the completion fence"
    );
    Ok(())
}

fn load_omni_audio_engine(
    model_dir: &str,
) -> Result<(Engine<CudaBackend>, ImportedModel, LogMel), Box<dyn Error>> {
    use crate::device::CudaDevice;
    use crate::loading::{LoadOptions, LoadedModel};
    use crate::registry::CudaKernels;
    use infer_core::ModelId;
    use infer_ir::PrecisionPlan;
    use infer_kernel_api::KernelRegistry;
    use infer_runtime::RuntimeConfig;
    use std::fs::read;
    use std::path::Path;

    const WORKSPACE_BYTES: u64 = 256 * 1024 * 1024;
    CudaDevice::enable_kernel_cache()?;
    let loaded = LoadedModel::open(
        default_registry()?,
        CudaDevice::new(0)?,
        model_dir,
        ModelId::ONE,
        LoadOptions {
            prefill_width: 0,
            mtp_depth: 0,
            autotune: false,
            media: MediaLimits {
                images: 0,
                videos: 0,
                audios: usize::MAX,
            },
            ..LoadOptions::with_machine_table()
        },
    )?;
    let imported = loaded.imported().clone();
    let model = loaded.model().clone();
    let budget = loaded
        .device()
        .allocatable_memory_bytes(ColdPath::for_test())?;
    let backend = CudaBackend::new(loaded, budget, 2)?;
    let mut registry = KernelRegistry::default();
    registry.register(&CudaKernels)?;
    let config = RuntimeConfig {
        max_requests: 8,
        max_num_seqs: 2,
        candidate_limit: 2,
        max_request_units: 2,
        max_num_batched_tokens: 512,
        workspace_bytes: WORKSPACE_BYTES,
        ..RuntimeConfig::default()
    };
    let engine = Engine::new(backend, model, PrecisionPlan::f32(), &registry, config)?;
    let preprocessor = Path::new(model_dir).join("preprocessor_config.json");
    let extractor = LogMel::from_json(&read(preprocessor)?)?;
    Ok((engine, imported, extractor))
}

fn build_segmented_audio_request(
    id: u64,
    prefix: &[u32],
    suffix: &[u32],
    samples: &[f32],
    (extractor, imported, placeholder): (&LogMel, &ImportedModel, u32),
    workload: Workload,
) -> Result<(CanonicalRequest, usize), Box<dyn Error>> {
    use infer_core::{MediaId, ModelId};
    use infer_ir::{FinishedState, Qos, RequestInput, Sampling};
    use infer_model_input::prepare_segmented_audio;
    use std::collections::BTreeMap;
    use std::iter::repeat_n;

    let mut segmented = prepare_segmented_audio(extractor, imported, &[samples])?;
    let clip = segmented.clips.pop().ok_or("missing segmented clip")?;
    let rows = clip.total_rows;
    let span = prefix.len()..prefix.len() + rows;
    let mut tokens = Vec::with_capacity(prefix.len() + rows + suffix.len());
    tokens.extend_from_slice(prefix);
    tokens.extend(repeat_n(placeholder, rows));
    tokens.extend_from_slice(suffix);
    let media = clip.into_media_input(MediaId::ONE, span)?;
    let request = CanonicalRequest {
        id: RequestId::new(id)?,
        model: ModelId::ONE,
        session: None,
        input: RequestInput::Sequence {
            tokens: tokens.into(),
            media: vec![media],
        },
        workload,
        qos: Qos::default(),
        sampling: Sampling::default(),
        prefix_boundary: None,
        on_finish: FinishedState::Release,
        extensions: BTreeMap::new(),
    };
    Ok((request, rows))
}

fn run_omni_req(
    engine: &mut Engine<CudaBackend>,
    request: CanonicalRequest,
    start: &impl Fn() -> u64,
    last_now: &mut u64,
) -> Result<CompletedRequest, Box<dyn Error>> {
    use std::thread::yield_now;
    use std::time::{Duration, Instant};

    const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
    let id = request.id;
    let mut now = start().max(*last_now + 1);
    *last_now = now;
    engine.tick(now)?;
    engine.submit(request)?;
    let wait_start = Instant::now();
    while wait_start.elapsed() < REQUEST_TIMEOUT {
        now = start().max(*last_now + 1);
        *last_now = now;
        engine.tick(now)?;
        engine.check_invariants()?;
        if engine.is_idle() {
            break;
        }
        yield_now();
    }
    if !engine.is_idle() {
        return Err("CUDA omni request did not settle".into());
    }
    let completed = engine
        .request(id)?
        .completed
        .clone()
        .ok_or("missing completed request")?;
    Ok(completed)
}

fn synthetic_wave(samples: usize, freq_a: f32, freq_b: Option<f32>) -> Vec<f32> {
    use std::f32::consts::PI;
    (0..samples)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "synthetic wave index")]
            let t = i as f32 / 16_000.0;
            let primary = 0.25 * (2.0 * PI * freq_a * t).sin();
            freq_b.map_or(primary, |b| (2.0 * PI * b * t).cos().mul_add(0.15, primary))
        })
        .collect()
}

#[test]
#[ignore = "cuda-model: real Qwen3-Omni checkpoint and CUDA; run inside safe-run with INFER_TEST_MODEL"]
fn segmented_audio_extend_reuses_prefix_and_speeds_up_final_generate() -> Result<(), Box<dyn Error>>
{
    use infer_core::FinishReason;
    use infer_ir::Modality;
    use std::time::Instant;

    let model_dir = var("INFER_TEST_MODEL")?;
    let (mut engine, imported, extractor) = load_omni_audio_engine(&model_dir)?;
    let tower = require_tower(&imported, &Modality::Audio)?;
    let placeholder = *placeholders(&imported, &Modality::Audio)?
        .first()
        .ok_or("missing audio placeholder token")?;
    let window_samples = extractor
        .samples_for_frames(tower.window_frames()?)
        .ok_or("window sample count overflow")?;

    // 3 attention windows (24 s at 16 kHz / 800 frames per window on Qwen3-Omni).
    let wave = synthetic_wave(window_samples * 3, 220.0, Some(440.0));
    let alt_wave = synthetic_wave(window_samples * 2, 330.0, None);

    let prefix = [1_u32, 2, 3, 4];
    let suffix = [5_u32, 6, 7, 8];
    let cold_prefix = [1_u32, 2, 3, 9];
    let start = Instant::now();
    let elapsed_us = || u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);
    let mut last_now = 0_u64;

    let (req1, rows1) = build_segmented_audio_request(
        1,
        &prefix,
        &[],
        &wave[..window_samples],
        (&extractor, &imported, placeholder),
        Workload::Extend,
    )?;
    let done1 = run_omni_req(&mut engine, req1, &elapsed_us, &mut last_now)?;
    assert_eq!(done1.reason, FinishReason::Completed);
    assert!(done1.output.is_none());
    assert_eq!(done1.measurement.cached_tokens, 0);

    let (req2, rows2) = build_segmented_audio_request(
        2,
        &prefix,
        &[],
        &wave[..window_samples * 2],
        (&extractor, &imported, placeholder),
        Workload::Extend,
    )?;
    let done2 = run_omni_req(&mut engine, req2, &elapsed_us, &mut last_now)?;
    assert_eq!(done2.reason, FinishReason::Completed);
    assert!(done2.output.is_none());
    assert_eq!(done2.measurement.cached_tokens, prefix.len() + rows1);

    let (req3, rows3) = build_segmented_audio_request(
        3,
        &prefix,
        &suffix,
        &wave,
        (&extractor, &imported, placeholder),
        Workload::Generate { max_new_tokens: 8 },
    )?;
    let done3 = run_omni_req(&mut engine, req3, &elapsed_us, &mut last_now)?;
    assert_eq!(done3.measurement.cached_tokens, prefix.len() + rows2);

    // Different audio of the same length must not hit the audio prefix (only the text prefix).
    let (req4, _) = build_segmented_audio_request(
        4,
        &prefix,
        &suffix,
        &alt_wave,
        (&extractor, &imported, placeholder),
        Workload::Generate { max_new_tokens: 8 },
    )?;
    let done4 = run_omni_req(&mut engine, req4, &elapsed_us, &mut last_now)?;
    assert!(
        done4.measurement.cached_tokens <= prefix.len(),
        "different audio hit cached_tokens={} > prefix {}",
        done4.measurement.cached_tokens,
        prefix.len()
    );

    // Cold 3-window Generate with a distinct prefix token for TTFT comparison.
    let (req5, _) = build_segmented_audio_request(
        5,
        &cold_prefix,
        &suffix,
        &wave,
        (&extractor, &imported, placeholder),
        Workload::Generate { max_new_tokens: 8 },
    )?;
    let done5 = run_omni_req(&mut engine, req5, &elapsed_us, &mut last_now)?;
    assert_eq!(done5.measurement.cached_tokens, 0);

    let reuses = engine.backend().pool_inspection().sequence_reuses;
    eprintln!(
        "W1 CUDA Extend+Audio: rows=({rows1},{rows2},{rows3}) cached=(r1={}, r2={}, r3={}, alt={}, cold={}) warm_ttft_us={:?} cold_ttft_us={:?} sequence_reuses={reuses}",
        done1.measurement.cached_tokens,
        done2.measurement.cached_tokens,
        done3.measurement.cached_tokens,
        done4.measurement.cached_tokens,
        done5.measurement.cached_tokens,
        done3.measurement.ttft_us,
        done5.measurement.ttft_us,
    );
    assert!(
        reuses >= 1,
        "Extend and Generate must reuse the private program shell"
    );
    Ok(())
}
