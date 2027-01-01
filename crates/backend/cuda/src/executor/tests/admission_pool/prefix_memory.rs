//! Restoring a prefix from host memory leaves the device's promised memory alone.
use super::{chunk, fixture};
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::ColdPath;
use infer_core::{Error, Result, StateId};
use infer_ir::{ExecutionInput, OutputReadout, TokenBuffer};

const PROMPT: usize = 600;
const CAPACITY: usize = 1024;
/// Device bytes left over beside the ballast: less than any snapshot takes.
const LEFT: u64 = 64 * 1024;

/// A restore that finds no spare memory reports no match, so the prompt prefills; the same
/// restore succeeds once the memory is back.
#[test]
#[ignore = "cuda-model: real CUDA/MTP2 checkpoint; run under safe-run with an explicit fixture"]
fn a_host_prefix_is_restored_only_into_spare_memory() -> Result<()> {
    let mut backend = fixture()?;
    backend.capture_funded_pool();
    let prompt = TokenBuffer::from((1000_u32..).take(PROMPT).collect::<Vec<u32>>());
    let boundary = (PROMPT / KV_BLOCK_TOKENS - 1) * KV_BLOCK_TOKENS;
    let (first, second) = (StateId::ONE, StateId::new(2)?);
    backend.reserve_state_for(first, CAPACITY, OutputReadout::Logits)?;
    let whole = ExecutionInput::Prefill {
        span: prompt.span(0..PROMPT)?,
        readout: OutputReadout::Logits,
    };
    chunk(&mut backend, first, whole, Some(boundary))?;
    backend.sync_ledger_dynamic();
    let available = backend.ledger.available_bytes();
    while backend
        .prefix
        .evict_hot(backend.loaded.device(), backend.slots.as_mut(), available)
    {}
    assert!(backend.prefix.is_empty(), "the snapshot is in host memory");
    backend.loaded.device().drain(ColdPath::for_test())?;

    backend.reserve_state_for(second, CAPACITY, OutputReadout::Logits)?;
    let spare = backend.physical_available()?.saturating_sub(LEFT);
    let ballast =
        backend.loaded.device().tile().zeros::<u8>(
            usize::try_from(spare).map_err(|error| Error::invalid(error.to_string()))?,
        )?;
    backend.sync_ledger_cold()?;
    let before = backend.allocatable()?;
    assert_eq!(backend.reuse_prefix(second, &prompt, PROMPT - 1)?, 0);
    assert!(backend.allocatable()? >= before, "the refusal took memory");
    drop(ballast);
    backend.sync_ledger_cold()?;

    assert_eq!(backend.reuse_prefix(second, &prompt, PROMPT - 1)?, boundary);
    for state in [first, second] {
        backend.release_state(state)?;
    }
    Ok(())
}

/// A page-backed prefix parked in host memory gives its pages back, and restoring it into fresh
/// pages continues to exactly the logits the device snapshot gives.
#[test]
#[ignore = "cuda-model: real CUDA/MTP2 checkpoint; run under safe-run with an explicit fixture"]
fn a_parked_prefix_continues_like_the_device_snapshot() -> Result<()> {
    let mut backend = fixture()?;
    backend.capture_funded_pool();
    let prompt = TokenBuffer::from((1000_u32..).take(PROMPT).collect::<Vec<u32>>());
    let boundary = (PROMPT / KV_BLOCK_TOKENS - 1) * KV_BLOCK_TOKENS;
    let first = StateId::ONE;
    backend.reserve_state_for(first, CAPACITY, OutputReadout::Logits)?;
    let span = |range| -> Result<ExecutionInput> {
        Ok(ExecutionInput::Prefill {
            span: prompt.span(range)?,
            readout: OutputReadout::Logits,
        })
    };
    chunk(&mut backend, first, span(0..PROMPT)?, Some(boundary))?;
    backend.release_state(first)?;

    let mut resumed = Vec::new();
    for (id, parked) in [(2, false), (3, true)] {
        if parked {
            let available = backend.ledger.available_bytes();
            while backend.prefix.evict_hot(
                backend.loaded.device(),
                backend.slots.as_mut(),
                available,
            ) {}
            assert!(backend.prefix.is_empty(), "the snapshot is in host memory");
            let pool = backend
                .slots
                .as_ref()
                .ok_or_else(|| Error::invariant("slot pool"))?;
            assert!(!pool.holds_pages(&prompt[..boundary]), "its pages are free");
        }
        let state = StateId::new(id)?;
        backend.reserve_state_for(state, CAPACITY, OutputReadout::Logits)?;
        assert_eq!(backend.reuse_prefix(state, &prompt, PROMPT - 1)?, boundary);
        resumed.push(chunk(&mut backend, state, span(boundary..PROMPT)?, None)?);
        backend.release_state(state)?;
    }
    assert!(resumed[0].iter().all(|logit| logit.is_finite()));
    assert_eq!(resumed[0], resumed[1]);
    Ok(())
}

/// Media is freed with its prompt, so its charge presses on cached prefixes only until then.
#[test]
#[ignore = "cuda-model: real CUDA/MTP2 checkpoint; run under safe-run with an explicit fixture"]
fn encoded_media_stops_pressing_on_prefixes_with_its_prompt() -> Result<()> {
    let mut backend = fixture()?;
    backend.capture_funded_pool();
    let prompt = TokenBuffer::from((1000_u32..).take(PROMPT).collect::<Vec<u32>>());
    let boundary = (PROMPT / KV_BLOCK_TOKENS - 1) * KV_BLOCK_TOKENS;
    let first = StateId::ONE;
    backend.reserve_state_for(first, CAPACITY, OutputReadout::Logits)?;
    let whole = ExecutionInput::Prefill {
        span: prompt.span(0..PROMPT)?,
        readout: OutputReadout::Logits,
    };
    chunk(&mut backend, first, whole, Some(boundary))?;
    backend.sync_ledger_dynamic();
    let available = backend.ledger.available_bytes();
    let media = available + LEFT;
    let state = backend
        .states
        .get_mut(&first)
        .ok_or_else(|| Error::invariant("reserved state"))?;
    state.budget += media;
    state.media_budget = media;
    backend.sync_ledger_dynamic();
    assert!(available > 0);
    assert_eq!(backend.ledger.available_bytes(), available);

    let state = backend
        .states
        .get_mut(&first)
        .ok_or_else(|| Error::invariant("reserved state"))?;
    state.media_pending = media;
    backend.sync_ledger_dynamic();
    assert_eq!(backend.ledger.available_bytes(), 0);
    backend.release_state(first)
}
