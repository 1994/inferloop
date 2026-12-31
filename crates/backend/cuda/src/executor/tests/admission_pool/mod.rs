use crate::AttentionProfile;
use crate::constants::MTP_KV_OFFSET;
use crate::constants::{KV_BLOCK_TOKENS, MAX_POOL_SLOTS};
use crate::device::ColdPath;
use crate::device::{CudaDevice, asynchronous::block_on};
use crate::executor::CudaExecutor;
use crate::executor::SlotPool;
use crate::loading::{LoadOptions, LoadedModel};
use crate::resident::narrow_kv::NarrowState;
use crate::resident::shaped::StateTensor;
use infer_core::{Error, ErrorCode, Result, StateId};
use infer_core::{ModelId, RequestId};
use infer_ir::OutputReadout;
use infer_ir::{ExecutionInput, ExecutionTask, KvCacheEncoding, TokenBuffer};
use infer_model_providers::{attach_draft, default_registry};
use infer_models::QuantizedPackage;
use infer_spi::media::MediaLimits;
use std::env::var;
use std::path::Path;

fn fixture() -> Result<CudaExecutor> {
    drafting_fixture(2)
}

/// The fixture with `mtp_depth` draft steps; none loads the model without its draft head.
fn drafting_fixture(mtp_depth: usize) -> Result<CudaExecutor> {
    cached_fixture(mtp_depth, None)
}

/// The drafting fixture that stores its KV as `kv_cache`; none follows the checkpoint.
fn cached_fixture(mtp_depth: usize, kv_cache: Option<KvCacheEncoding>) -> Result<CudaExecutor> {
    CudaDevice::enable_kernel_cache()?;
    let loaded = LoadedModel::open(
        default_registry()?,
        CudaDevice::new(0)?,
        var("INFER_TEST_MODEL").map_err(|error| Error::invalid(error.to_string()))?,
        ModelId::ONE,
        LoadOptions {
            prefill_width: 0,
            mtp_depth,
            kv_cache,
            autotune: false,
            attention_profile: AttentionProfile::Bf16,
            media: MediaLimits::NONE,
            ..LoadOptions::with_machine_table()
        },
    )?;
    let budget = loaded
        .device()
        .allocatable_memory_bytes(ColdPath::for_test())?
        .saturating_sub(loaded.device().profile()?.device_headroom_bytes())
        .saturating_sub(loaded.shared_scratch_bytes()?);
    CudaExecutor::new_automatic(loaded, budget, MAX_POOL_SLOTS)
}

fn step(backend: &mut CudaExecutor, state: StateId, tokens: ExecutionInput) -> Result<()> {
    backend.prepare_execution()?;
    let result = block_on(backend.execute(&[ExecutionTask {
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
    }]));
    let fence = block_on(backend.loaded.device().fence());
    backend.busy = false;
    fence?;
    let output = result?;
    assert_eq!(output.len(), 1);
    assert_eq!(output[0].output.logits.len(), backend.model().vocab_size);
    assert!(
        output[0]
            .output
            .logits
            .iter()
            .all(|value| value.is_finite())
    );
    Ok(())
}

fn committed_state(backend: &CudaExecutor, state: StateId) -> Result<Vec<Vec<u32>>> {
    backend.states[&state]
        .program
        .states()
        .values()
        .flatten()
        .map(|part| {
            let runtime = backend.loaded.device().runtime();
            // Gated-delta states default to BF16; compare every state by its stored bits.
            match part {
                StateTensor::F32(tensor) => runtime
                    .read(tensor.memory())
                    .map(|values| values.into_iter().map(f32::to_bits).collect()),
                StateTensor::Bf16(tensor) => runtime
                    .read(tensor.memory())
                    .map(|values| values.into_iter().map(|v| u32::from(v.to_bits())).collect()),
            }
        })
        .collect()
}

fn check_cold_quote(backend: &mut CudaExecutor) -> Result<usize> {
    assert!(backend.slots.is_none() && backend.worker.is_none());
    let initial = backend.execution_profile().concurrency.unwrap();
    assert!(initial.selected > 1);
    let cold = backend.kv_cache();
    assert_eq!(cold.pool_bytes, 0);
    let planned = backend.pool_quote.unwrap();
    assert!(cold.total_blocks >= planned.width * planned.capacity / KV_BLOCK_TOKENS);
    assert_eq!(cold.available_blocks, 0);
    assert_eq!(cold.block_size, KV_BLOCK_TOKENS);
    backend.prepare_state_reservation(384, OutputReadout::Logits)?;
    assert!(
        backend
            .state_reservation_bytes_for(384, OutputReadout::Logits)?
            .is_some()
    );
    assert!(backend.slots.is_none(), "a quote captured CUDA graphs");

    Ok(initial.selected)
}

fn bootstrap_short_pool(backend: &mut CudaExecutor) -> Result<()> {
    let solo = StateId::ONE;
    let canceled = StateId::new(2)?;
    backend.reserve_state_for(solo, 384, OutputReadout::Logits)?;
    assert!(backend.slots.is_none() && backend.states[&solo].home.is_none());
    let prompt = TokenBuffer::from(vec![1, 2]);
    step(
        backend,
        solo,
        ExecutionInput::Prefill {
            span: prompt.span(0..prompt.len())?,
            readout: OutputReadout::Logits,
        },
    )?;
    let before = committed_state(backend, solo)?;
    let error = backend
        .reserve_state_for(canceled, 384, OutputReadout::Logits)
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::Capacity);
    assert_eq!(committed_state(backend, solo)?, before);
    backend.release_state(solo)?;
    // The canceled intent never retries. An unrelated solo request must stay private.
    let unrelated = StateId::new(3)?;
    let waiting = StateId::new(4)?;
    backend.reserve_state_for(unrelated, 384, OutputReadout::Logits)?;
    assert!(backend.slots.is_none());
    backend.prepare_execution()?;
    let error = backend
        .reserve_state_for(waiting, 384, OutputReadout::Logits)
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::Capacity);
    let heterogeneous = StateId::new(5)?;
    let error = backend
        .reserve_state_for(heterogeneous, 4352, OutputReadout::Logits)
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::Capacity);
    backend.release_state(unrelated)?;
    backend.reserve_state_for(waiting, 384, OutputReadout::Logits)?;
    assert!(backend.slots.is_some() && backend.states[&waiting].home.is_some());
    let quote = backend.pool_quote.unwrap();
    assert!(quote.kv_tokens >= quote.width * 4352);
    backend.release_state(waiting)?;
    Ok(())
}

/// A request longer than every page of the captured pool, which therefore never joins it.
fn beyond_pages(backend: &CudaExecutor) -> usize {
    backend
        .slots
        .as_ref()
        .map_or(0, |pool| pool.kv_pages().0 * KV_BLOCK_TOKENS)
        + 1
}

fn restore_after_private(backend: &mut CudaExecutor) -> Result<usize> {
    let solo = StateId::ONE;
    let waiting = StateId::new(2)?;
    let long = beyond_pages(backend);
    backend.prepare_state_reservation(long, OutputReadout::Logits)?;
    assert!(backend.slots.is_none());
    backend.reserve_state_for(waiting, long, OutputReadout::Logits)?;
    assert!(backend.states[&waiting].home.is_none());
    backend.release_state(waiting)?;
    backend.prepare_state_reservation(384, OutputReadout::Logits)?;
    assert!(
        backend.slots.is_none(),
        "restore happened in the quote phase"
    );
    backend.reserve_state_for(solo, 384, OutputReadout::Logits)?;
    assert!(backend.slots.is_none());
    let error = backend
        .reserve_state_for(waiting, 384, OutputReadout::Logits)
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::Capacity);
    backend.release_state(solo)?;
    backend.reserve_state_for(waiting, 384, OutputReadout::Logits)?;
    let restored = backend.slots.as_ref().unwrap().width();
    assert!(backend.states[&waiting].home.is_some());
    backend.release_state(waiting)?;
    let (total, free) = backend.slots.as_ref().unwrap().kv_pages();
    assert_eq!(total, free);
    // The draft's pages follow the target slot's and come back with them.
    if let Some(draft) = backend.drafter.pool() {
        let (total, free) = draft.kv_pages();
        assert_eq!(total, free, "released draft slot pages");
    }
    Ok(restored)
}

/// Exercise the real owner-facing reservation path and complete live-state readbacks.
#[test]
#[ignore = "cuda-model: real CUDA/MTP2 checkpoint; run under safe-run with an explicit fixture"]
fn request_length_pool_preserves_live_state_and_restores_after_long_request() -> Result<()> {
    let mut backend = fixture()?;
    let short = StateId::ONE;
    let long = StateId::new(2)?;
    let initial = check_cold_quote(&mut backend)?;
    bootstrap_short_pool(&mut backend)?;
    backend.reserve_state_for(short, 384, OutputReadout::Logits)?;
    let short_width = backend.slots.as_ref().unwrap().width();
    // A home leases one page and grows as its prompt and decode reach more.
    let (physical, free) = backend.slots.as_ref().unwrap().kv_pages();
    assert_eq!(physical - free, 1);
    assert_eq!(backend.kv_cache().available_blocks, free);
    assert!(backend.state_page_growth(short)?.unwrap().allocated_pages <= 1);
    let prompt = TokenBuffer::from(vec![1, 2]);
    step(
        &mut backend,
        short,
        ExecutionInput::Prefill {
            span: prompt.span(0..prompt.len())?,
            readout: OutputReadout::Logits,
        },
    )?;
    assert_eq!(backend.kv_cache().active_blocks, 1);
    let before = committed_state(&backend, short)?;
    let quote = backend.pool_quote.unwrap();
    match backend.reserve_state_for(long, 4352, OutputReadout::Logits) {
        Ok(()) => backend.release_state(long)?,
        Err(error) => assert_eq!(error.code, ErrorCode::Capacity),
    }
    assert_eq!(backend.pool_quote.unwrap().width, quote.width);
    assert_eq!(committed_state(&backend, short)?, before);
    let duplicate = backend
        .reserve_state_for(short, 384, OutputReadout::Logits)
        .unwrap_err();
    assert_eq!(duplicate.code, ErrorCode::Conflict);
    assert_eq!(committed_state(&backend, short)?, before);
    step(
        &mut backend,
        short,
        ExecutionInput::Decode {
            token: 3,
            position: 2,
        },
    )?;
    backend.release_state(short)?;
    let (total, free) = backend.slots.as_ref().unwrap().kv_pages();
    assert_eq!(total, free);

    backend.reserve_state_for(long, 4352, OutputReadout::Logits)?;
    let long_width = backend.slots.as_ref().unwrap().width();
    assert!(long_width <= short_width);
    backend.release_state(long)?;
    let leases = backend.slots.as_ref().unwrap().lease_counters().0;
    backend.reserve_state_for(short, 384, OutputReadout::Logits)?;
    assert_eq!(backend.slots.as_ref().unwrap().width(), long_width);
    assert_eq!(
        backend.slots.as_ref().unwrap().lease_counters().0,
        leases + 1
    );
    backend.release_state(short)?;
    let restored = restore_after_private(&mut backend)?;
    println!(
        "request KV widths: initial={initial}, short={short_width}, long={long_width}, restored={restored}"
    );
    Ok(())
}

/// A pool captured at load serves the first short request from a slot instead of a private
/// program, and two concurrent requests bind without waiting for a capture.
#[test]
#[ignore = "cuda-model: real CUDA/MTP2 checkpoint; run under safe-run with an explicit fixture"]
fn pool_captured_at_load_binds_the_first_requests_to_slots() -> Result<()> {
    let mut backend = fixture()?;
    let quoted = backend.pool_quote.unwrap().width;
    assert!(backend.slots.is_none(), "construction must not capture");
    backend.capture_funded_pool();
    let width = backend.slots.as_ref().map(SlotPool::width).unwrap();
    assert!(
        width > 1 && width <= quoted,
        "captured {width} of a {quoted}-wide quote"
    );
    let first = StateId::ONE;
    let second = StateId::new(2)?;
    backend.reserve_state_for(first, 384, OutputReadout::Logits)?;
    backend.reserve_state_for(second, 384, OutputReadout::Logits)?;
    assert!(backend.states[&first].home.is_some());
    assert!(backend.states[&second].home.is_some());
    let prompt = TokenBuffer::from(vec![1, 2]);
    step(
        &mut backend,
        first,
        ExecutionInput::Prefill {
            span: prompt.span(0..prompt.len())?,
            readout: OutputReadout::Logits,
        },
    )?;
    backend.release_state(first)?;
    backend.release_state(second)?;
    // Capture is idempotent once a pool exists.
    backend.capture_funded_pool();
    assert_eq!(backend.slots.as_ref().map(SlotPool::width), Some(width));
    Ok(())
}

/// F32 KV has no pages, so each graph of a drafting pool, down to one row per slot, attends over
/// the pool's own state roots.
#[test]
#[ignore = "cuda-model: real CUDA/MTP2 checkpoint; run under safe-run with an explicit fixture"]
fn a_drafting_pool_captures_over_unpaged_kv() -> Result<()> {
    let mut backend = cached_fixture(2, Some(KvCacheEncoding::F32))?;
    backend.capture_funded_pool();
    assert!(backend.slots.is_some());
    Ok(())
}

/// One prompt chunk on `state`, returning its logits (empty for a chunk without a readout).
fn chunk(
    backend: &mut CudaExecutor,
    state: StateId,
    tokens: ExecutionInput,
    publish_prefix: Option<usize>,
) -> Result<Vec<f32>> {
    backend.prepare_execution()?;
    let result = block_on(backend.execute(&[ExecutionTask {
        next_prefix: None,
        generated_tokens: 0,
        plain_greedy: false,
        publish_prefix,
        request: RequestId::ONE,
        state,
        tokens,
        sampling: None,
        media: None,
        stage: infer_core::StageId::ONE,
    }]));
    let fence = block_on(backend.loaded.device().fence());
    backend.busy = false;
    fence?;
    Ok(result?.remove(0).output.logits)
}

/// A slot-resident sequence keeps its prompt prefix at a requested boundary, and another slot
/// restored from it continues to the same logits as the sequence that computed the prefix.
#[test]
#[ignore = "cuda-model: real CUDA/MTP2 checkpoint; run under safe-run with an explicit fixture"]
fn slot_prefix_snapshot_restores_into_another_slot() -> Result<()> {
    let mut backend = fixture()?;
    backend.capture_funded_pool();
    let prompt = TokenBuffer::from((0..96).map(|i| 1000 + i * 7).collect::<Vec<u32>>());
    let boundary = 2 * KV_BLOCK_TOKENS;
    let (first, second) = (StateId::ONE, StateId::new(2)?);
    backend.reserve_state_for(first, 384, OutputReadout::Logits)?;
    assert!(backend.states[&first].home.is_some());
    let head = chunk(
        &mut backend,
        first,
        ExecutionInput::Prefill {
            span: prompt.span(0..boundary)?,
            readout: OutputReadout::None,
        },
        Some(boundary),
    )?;
    assert_eq!(head, Vec::<f32>::new());
    let tail = |backend: &mut CudaExecutor, state| {
        chunk(
            backend,
            state,
            ExecutionInput::Prefill {
                span: prompt.span(boundary..prompt.len())?,
                readout: OutputReadout::Logits,
            },
            None,
        )
    };
    let computed = tail(&mut backend, first)?;
    backend.reserve_state_for(second, 384, OutputReadout::Logits)?;
    assert!(backend.states[&second].home.is_some());
    assert_eq!(
        backend.reuse_prefix(second, &prompt, prompt.len() - 1)?,
        boundary
    );
    let restored = tail(&mut backend, second)?;
    assert_eq!(restored.len(), backend.model().vocab_size);
    let worst = computed
        .iter()
        .zip(&restored)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f32, f32::max);
    assert!(worst == 0.0, "restored logits differ by {worst}");
    // The draft's paged KV restores by copy into the other slot's own pages.
    let rows = boundary - MTP_KV_OFFSET;
    let slots = [first, second].map(|state| backend.states[&state].home);
    if let [Some(computed), Some(restored)] = slots {
        assert_eq!(
            draft_rows(&backend, computed, rows)?,
            draft_rows(&backend, restored, rows)?,
            "restored draft KV rows"
        );
    }
    backend.release_state(first)?;
    backend.release_state(second)?;
    Ok(())
}

/// The bits of a draft slot's first `rows` KV positions, gathered through its pages.
fn draft_rows(backend: &CudaExecutor, slot: usize, rows: usize) -> Result<Vec<Vec<u8>>> {
    let Some(pool) = backend.drafter.pool() else {
        return Ok(Vec::new());
    };
    let device = backend.loaded.device();
    let (_, caches) = pool.export(slot, rows, None, device)?;
    device.drain(ColdPath::for_test())?;
    let mut bits = Vec::new();
    for cache in caches.values() {
        let NarrowState::Fp8(kv) = cache else {
            return Err(Error::invariant("draft KV element"));
        };
        for half in [&kv.keys, &kv.values] {
            bits.push(
                device
                    .runtime()
                    .read(half)?
                    .iter()
                    .map(|code| code.0)
                    .collect(),
            );
        }
    }
    Ok(bits)
}

/// The `INFER_TEST_MODEL` package with the `INFER_TEST_DRAFT` block draft attached.
fn target_with_draft() -> Result<QuantizedPackage> {
    let registry = default_registry()?;
    let target = var("INFER_TEST_MODEL").map_err(|error| Error::invalid(error.to_string()))?;
    let draft = var("INFER_TEST_DRAFT").map_err(|error| Error::invalid(error.to_string()))?;
    let mut package = QuantizedPackage::open_with(registry, target, ModelId::ONE)?;
    attach_draft(registry, &mut package, Path::new(&draft))?;
    Ok(package)
}

/// A single cold request must retain a usable draft timeline after its first decode.
#[test]
#[ignore = "cuda-model: requires CUDA and explicit target/draft checkpoints"]
fn cold_dflash2_keeps_its_draft_timeline() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let loaded = LoadedModel::open_package(
        CudaDevice::new(0)?,
        target_with_draft()?,
        LoadOptions {
            prefill_width: 256,
            autotune: false,
            media: MediaLimits::NONE,
            ..LoadOptions::with_machine_table()
        },
    )?;
    let budget = loaded
        .device()
        .allocatable_memory_bytes(ColdPath::for_test())?
        .saturating_sub(loaded.device().profile()?.device_headroom_bytes())
        .saturating_sub(loaded.shared_scratch_bytes()?);
    let mut backend = CudaExecutor::new_bounded(loaded, budget, 1)?;
    let state = StateId::ONE;
    backend.reserve_state_for(state, 384, OutputReadout::Logits)?;
    let prompt = TokenBuffer::from(vec![1, 2]);
    step(
        &mut backend,
        state,
        ExecutionInput::Prefill {
            span: prompt.span(0..prompt.len())?,
            readout: OutputReadout::Logits,
        },
    )?;
    let draft = backend.states[&state].draft.as_ref().unwrap();
    assert_eq!(draft.cursor.context, 2);
    assert!(!draft.stale);
    backend.prepare_execution()?;
    let result = block_on(backend.execute(&[ExecutionTask {
        next_prefix: None,
        generated_tokens: 0,
        plain_greedy: true,
        publish_prefix: None,
        request: RequestId::ONE,
        state,
        tokens: ExecutionInput::Decode {
            token: 3,
            position: 2,
        },
        sampling: Some(infer_ir::Sampling::default()),
        media: None,
        stage: infer_core::StageId::ONE,
    }]));
    let fence = block_on(backend.loaded.device().fence());
    backend.busy = false;
    fence?;
    let output = result?;
    assert!(output[0].output.next_token.is_some());
    assert!(backend.drafter.model().unwrap().attached());
    let draft = backend.states[&state].draft.as_ref().unwrap();
    assert_eq!(
        draft.cursor.context,
        backend.states[&state].record.tokens.len()
    );
    assert!(
        !draft.stale,
        "the first solo decode permanently disabled DFlash2"
    );
    Ok(())
}

mod boundary;
mod prefix_memory;
mod recurrent_drift;
mod recurrent_profile;

/// A pooled draft sizes its pool by memory alone, so the bounds it reports must hold for the
/// width it selected: H200 rejected startup with "backend concurrency bounds are inconsistent"
/// when a `DFlash2` pool was funded wider than the roofline it reported. A roofline of one forces
/// that shape on any device the pool fits two sequences on.
#[test]
#[ignore = "cuda-model: requires CUDA and explicit target/draft checkpoints"]
fn a_pooled_draft_reports_bounds_its_selected_width_satisfies() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let loaded = LoadedModel::open_package(
        CudaDevice::new(0)?,
        target_with_draft()?,
        LoadOptions {
            autotune: false,
            media: MediaLimits::NONE,
            ..LoadOptions::with_machine_table()
        },
    )?;
    let budget = loaded
        .device()
        .allocatable_memory_bytes(ColdPath::for_test())?
        .saturating_sub(loaded.device().profile()?.device_headroom_bytes())
        .saturating_sub(loaded.shared_scratch_bytes()?);
    let backend = CudaExecutor::with_roofline(loaded, budget, POOLED_DRAFT_STATES, Some(1))?;
    let limit = backend
        .execution_profile()
        .concurrency
        .ok_or_else(|| Error::invariant("a decoder reports its concurrency"))?;
    assert!(
        limit.selected > 1,
        "the pool must be wider than the roofline: {limit:?}"
    );
    assert!(limit.selected <= limit.memory_bound, "{limit:?}");
    assert!(
        limit
            .roofline_bound
            .is_none_or(|bound| limit.selected <= bound),
        "{limit:?}"
    );
    Ok(())
}

/// Resident sequences for the pooled-draft bound check: enough for a pool wider than one.
const POOLED_DRAFT_STATES: usize = 4;

/// A model context that is not a power of two still funds and captures a pool with its prompt
/// worker, and serves a prompt from a slot: storage pads the slot capacity, but each quote and
/// graph validates the model's own context against it. Run with a
/// checkpoint such as a 40960-token context to cover the padding.
#[test]
#[ignore = "cuda-model: real CUDA checkpoint; run under safe-run with an explicit fixture"]
fn a_model_context_off_a_power_of_two_funds_a_pool() -> Result<()> {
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
    assert!(
        backend.pool_quote.is_some(),
        "no pooled serving quote was funded"
    );
    backend.capture_funded_pool();
    assert!(backend.slots.is_some(), "the funded pool was not captured");
    assert!(backend.worker.is_some(), "the pool has no prompt worker");
    let state = StateId::ONE;
    backend.reserve_state_for(state, 384, OutputReadout::Logits)?;
    assert!(
        backend.states[&state].home.is_some(),
        "the request did not bind a slot"
    );
    let prompt = TokenBuffer::from(vec![1, 2, 3]);
    step(
        &mut backend,
        state,
        ExecutionInput::Prefill {
            span: prompt.span(0..prompt.len())?,
            readout: OutputReadout::Logits,
        },
    )?;
    backend.release_state(state)
}

#[test]
fn unfunded_request_pool_envelope_and_fallback_avoid_backend_quarantine() {
    use infer_executor::{PoolCaptureFallback, effective_pool_envelope, pool_capture_fallback};
    assert_eq!(effective_pool_envelope(true, 100, 80), 100);
    assert_eq!(effective_pool_envelope(true, 80, 100), 100);
    assert_eq!(effective_pool_envelope(false, 100, 80), 80);
    assert_eq!(effective_pool_envelope(false, 80, 100), 100);

    assert_eq!(
        pool_capture_fallback(true, false),
        PoolCaptureFallback::Fatal
    );
    assert_eq!(
        pool_capture_fallback(true, true),
        PoolCaptureFallback::Fatal
    );
    assert_eq!(
        pool_capture_fallback(false, true),
        PoolCaptureFallback::RejectCapacity
    );
    assert_eq!(
        pool_capture_fallback(false, false),
        PoolCaptureFallback::ContinuePrivate
    );
}

#[test]
fn should_restore_baseline_pool_defers_rebuild_only_for_fitting_private_fallback() {
    use infer_executor::should_restore_baseline_pool;

    // Zero demand never triggers a baseline rebuild.
    assert!(!should_restore_baseline_pool(0, false, false));
    assert!(!should_restore_baseline_pool(0, false, true));
    assert!(!should_restore_baseline_pool(0, true, false));
    assert!(!should_restore_baseline_pool(0, true, true));

    // When a pool is required, restore immediately regardless of private budget fit.
    assert!(should_restore_baseline_pool(1024, true, false));
    assert!(should_restore_baseline_pool(1024, true, true));

    // When private admission exceeds budget, restore pooled serving before rejecting.
    assert!(should_restore_baseline_pool(1024, false, false));

    // When private admission fits within budget, defer rebuild to avoid capture+retire churn.
    assert!(!should_restore_baseline_pool(1024, false, true));
}

/// Reproduces #623 path 1: a stale higher `pool_envelope` approves a request-length retirement,
/// but post-retirement re-measurement cannot fund the requested pool. Admission must not return
/// `ErrorCode::Backend` or set `fatal`, and a subsequent short request must keep serving.
#[test]
#[ignore = "cuda-model: real CUDA checkpoint; run under safe-run with an explicit fixture"]
fn unfunded_request_length_pool_restores_serving_without_quarantine() -> Result<()> {
    let mut backend = fixture()?;
    backend.capture_funded_pool();
    assert!(backend.slots.is_some(), "initial pool must be captured");
    let tight_budget = backend.pool_envelope;
    backend.budget = tight_budget;
    let demand = backend.slot_capacity();
    // Inflate the recorded envelope past live funding so resolve_request_pool approves retirement
    // while warm_slot_pool_for re-measures real free funding and fails with Ok(None).
    backend.pool_envelope = tight_budget.saturating_mul(2);
    let oversized = StateId::new(10)?;
    match backend.reserve_state_for(oversized, demand, OutputReadout::Logits) {
        Ok(()) => {
            backend.release_state(oversized)?;
        }
        Err(error) => {
            assert_ne!(
                error.code,
                ErrorCode::Backend,
                "unfunded pool capture must not return Backend quarantine error: {error}"
            );
            assert_eq!(error.code, ErrorCode::Capacity);
        }
    }
    assert!(backend.fatal.is_none(), "executor must not become fatal");
    assert!(
        backend.pool_envelope <= tight_budget,
        "stale pool_envelope should reconcile down to live funding"
    );
    let short = StateId::new(11)?;
    backend.reserve_state_for(short, 64, OutputReadout::Logits)?;
    let prompt = TokenBuffer::from(vec![1, 2, 3]);
    step(
        &mut backend,
        short,
        ExecutionInput::Prefill {
            span: prompt.span(0..prompt.len())?,
            readout: OutputReadout::Logits,
        },
    )?;
    step(
        &mut backend,
        short,
        ExecutionInput::Decode {
            token: 4,
            position: 3,
        },
    )?;
    backend.release_state(short)
}
