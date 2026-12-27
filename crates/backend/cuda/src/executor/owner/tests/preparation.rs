//! Admission and reset must preserve the storage contract chosen for MTP execution.
use super::super::*;
use super::execution::*;
use crate::device::ColdPath;
use infer_core::StateId;
use infer_ir::ExecutionTask;
use infer_ir::{ExecutionInput, OutputReadout};
use infer_spi::{BackendProvider, StateReservation};

/// Build the funded slot pool with half the serving budget and drop its resident homes so later
/// reservations take the private-fallback path beside the live pool without starving VRAM.
fn capture_homeless_pool(backend: &mut CudaBackend) -> TestResult {
    let executor = backend.ready.as_mut().unwrap();
    let full = executor.budget;
    executor.budget = full / 2;
    executor.capture_funded_pool();
    executor.homes.clear();
    executor.budget = full;
    executor
        .loaded
        .device()
        .reclaim_barrier(ColdPath::for_test())?;
    executor.sync_ledger_cold()?;
    backend.view.refresh(executor)?;
    Ok(())
}

fn logit_tasks(
    backend: &CudaBackend,
    states: &[StateId],
    round: usize,
) -> TestResult<Vec<ExecutionTask>> {
    let mut tasks = tasks(backend, states, round)?;
    for task in &mut tasks {
        if let ExecutionInput::Prefill { readout, .. } = &mut task.tokens {
            *readout = OutputReadout::Logits;
        }
    }
    Ok(tasks)
}

#[test]
#[ignore = "cuda-model: real MTP2 checkpoint/CUDA; validates private slot binding, admission and reset accounting"]
fn later_admission_keeps_bound_verification_retired_and_reset_restores_its_charge() -> TestResult {
    let (mut backend, program, mut states) = unreserved_fixture(2, 3, 32)?;
    capture_homeless_pool(&mut backend)?;
    assert!(
        backend
            .ready
            .as_ref()
            .unwrap()
            .slots
            .as_ref()
            .unwrap()
            .verify()
            .is_some()
    );
    let newcomer = states.pop().unwrap();
    for &state in &states {
        backend.reserve_state(
            state,
            StateReservation::for_readout(128, OutputReadout::Logits),
        )?;
    }
    for round in 0..2 {
        let tasks = logit_tasks(&backend, &states, round)?;
        drive(&mut backend, &program, &tasks, false, None)?;
    }
    let before = states
        .iter()
        .map(|id| {
            let state = &backend.ready.as_ref().unwrap().states[id];
            assert!(state.home.is_none() && state.slot.is_some());
            assert!(state.verification_priced);
            assert_eq!(state.program.batch_width(), 1);
            assert!(state.program.released_verification_bytes() > 0);
            (state.budget, state.program.released_verification_bytes())
        })
        .collect::<Vec<_>>();
    backend.reserve_state(
        newcomer,
        StateReservation::for_readout(128, OutputReadout::Full),
    )?;
    for (id, &(budget, credit)) in states.iter().zip(&before) {
        let state = &backend.ready.as_ref().unwrap().states[id];
        assert_eq!(state.program.batch_width(), 1);
        assert_eq!(state.budget, budget);
        assert_eq!(state.program.released_verification_bytes(), credit);
    }
    backend.release_state(newcomer)?;
    backend.reset_state(states[0])?;
    let reset = &backend.ready.as_ref().unwrap().states[&states[0]];
    assert_eq!(reset.budget, before[0].0 + before[0].1);
    assert_eq!(reset.program.batch_width(), 3);
    assert_eq!(reset.program.released_verification_bytes(), 0);
    assert!(reset.slot.is_none() && reset.record.tokens.is_empty());
    for round in 0..2 {
        let tasks = logit_tasks(&backend, &states[..1], round)?;
        drive(&mut backend, &program, &tasks, false, None)?;
    }
    for state in states {
        backend.release_state(state)?;
    }
    backend.validate_state_ownership(&[])?;
    Ok(())
}

#[test]
#[ignore = "cuda-model: real MTP2 checkpoint/CUDA; validates pooled quotes without resident home programs"]
fn private_fallback_quotes_cover_verification_when_resident_homes_are_unavailable() -> TestResult {
    check_private_fallback_preparation(32)?;
    check_private_fallback_preparation(1)
}

fn check_private_fallback_preparation(prefill_width: usize) -> TestResult {
    let (mut backend, program, mut states) = unreserved_fixture(2, 3, prefill_width)?;
    // A supported pool can lack resident home programs after a home capture failed.
    capture_homeless_pool(&mut backend)?;
    // Without a captured pool (prefill_width = 1), `decide_pool` admits one solo private state
    // before waiting for it to drain; with a homeless pool, concurrent fallbacks run together.
    let count = if backend.ready.as_ref().unwrap().slots.is_some() {
        2
    } else {
        1
    };
    states.truncate(count);
    for &state in &states {
        let quoted = backend
            .state_reservation_bytes(StateReservation::for_readout(128, OutputReadout::Logits))?;
        backend.reserve_state(
            state,
            StateReservation::for_readout(128, OutputReadout::Logits),
        )?;
        let state = &backend.ready.as_ref().unwrap().states[&state];
        assert!(state.home.is_none() && state.verification_priced);
        assert_eq!(Some(state.budget), quoted);
        assert_eq!(state.program.batch_width(), 3);
    }
    for round in 0..2 {
        let tasks = logit_tasks(&backend, &states, round)?;
        drive(&mut backend, &program, &tasks, false, None)?;
    }
    backend.reset_state(states[0])?;
    let reset = &backend.ready.as_ref().unwrap().states[&states[0]];
    assert!(reset.slot.is_none() && reset.verification_priced);
    assert_eq!(reset.program.batch_width(), 3);
    for round in 0..2 {
        let tasks = logit_tasks(&backend, &states[..1], round)?;
        drive(&mut backend, &program, &tasks, false, None)?;
    }
    for state in states {
        backend.release_state(state)?;
    }
    backend.validate_state_ownership(&[])?;
    Ok(())
}
