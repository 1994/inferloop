//! Core [`BackendProvider`] behavioral conformance checks.
use infer_core::{
    DecisionId, Error, ErrorCode, ModelId, RequestId, Result, StageId, StateId, StepId,
};
use infer_ir::{
    CostEstimate, ExecutionInput, ExecutionProgram, ExecutionRole, ExecutionTask, FinishedState,
    ModelIr, OutputReadout, PlannedWork, StepPlan, TaskOutput,
};
use infer_spi::{BackendProvider, StateReservation};
use std::sync::Arc;
use std::thread::sleep;
use std::time::{Duration, Instant};

/// Distinct synthetic model id used to verify foreign-model rejection.
const FOREIGN_MODEL_ID: u64 = 9_999;
/// Distinct synthetic state id used for reservation and execution checks.
const TEST_STATE_ID: u64 = 1;
/// Distinct synthetic state id that is never reserved.
const UNKNOWN_STATE_ID: u64 = 9_998;
/// State reserved for the in-flight cancel/drain check.
const DRAIN_STATE_ID: u64 = 2;
/// State reserved for the checkpoint round-trip check.
const CHECKPOINT_STATE_ID: u64 = 3;
/// Token capacity reserved for conformance execution checks.
const CONFORMANCE_CAPACITY: usize = 16;
/// Maximum wall-clock wait for one conformance step poll loop.
const POLL_TIMEOUT: Duration = Duration::from_secs(10);
/// Poll backoff when a backend reports an in-flight step.
const POLL_BACKOFF: Duration = Duration::from_micros(200);
/// Invalid payload used to verify checkpoint corruption/unsupported rejection.
const CORRUPT_CHECKPOINT: &[u8] = &[0xFF, 0x00, 0xFE, 0x01];

/// Run the full backend conformance suite against `backend` with its bound `model` and `program`.
///
/// # Errors
/// Returns the first violated [`BackendProvider`] contract expectation.
pub fn suite<B: BackendProvider>(
    backend: &mut B,
    model: &ModelIr,
    program: &ExecutionProgram,
) -> Result<()> {
    check_identity_and_graph(backend, model, program)?;
    check_prefix_bounds(backend)?;
    check_checkpoint_contract(backend)?;
    check_cancel_and_drain(backend, program)?;
    check_checkpoint_round_trip(backend, program)?;
    check_state_and_execution_cycle(backend, program)?;
    check_prefix_publish_and_non_speculative_cycle(backend, program)?;
    check_prefix_cow(backend, model, program)?;
    Ok(())
}

/// Run the full suite plus cross-backend ticket ownership checks against a second backend
/// bound to the same program.
///
/// # Errors
/// Returns the first violated [`BackendProvider`] contract expectation.
pub fn suite_with_peer<B: BackendProvider>(
    backend: &mut B,
    peer: &mut B,
    model: &ModelIr,
    program: &ExecutionProgram,
) -> Result<()> {
    suite(backend, model, program)?;
    check_foreign_ticket(backend, peer, program)
}

fn check_foreign_ticket<B: BackendProvider>(
    backend: &mut B,
    peer: &mut B,
    program: &ExecutionProgram,
) -> Result<()> {
    let state = StateId::new(TEST_STATE_ID)?;
    let reservation = StateReservation::new(CONFORMANCE_CAPACITY);
    backend.reserve_state(state, reservation)?;
    peer.reserve_state(state, reservation)?;
    let step = StepPlan {
        id: StepId::new(5)?,
        decision: DecisionId::ONE,
        program: program.id,
        role: ExecutionRole::Prefill,
        work: vec![PlannedWork {
            request: RequestId::ONE,
            state,
            token_count: 1,
            role: ExecutionRole::Prefill,
        }],
        cost: CostEstimate::default(),
        graph: None,
        quantum_overrun: false,
        stage: StageId::ONE,
    };
    let tasks = vec![ExecutionTask {
        generated_tokens: 0,
        request: RequestId::ONE,
        state,
        tokens: vec![1_u32].into(),
        sampling: None,
        plain_greedy: false,
        publish_prefix: None,
        media: None,
        stage: StageId::ONE,
    }];
    let mut foreign = peer.submit(program, &Arc::new(step), &tasks)?;
    if backend.poll(&mut foreign).is_ok() {
        return Err(Error::invariant(
            "a ticket from another backend must not poll as its own",
        ));
    }
    let outputs = poll_until(peer, &mut foreign)?;
    recycle_all(peer, state, outputs)?;
    peer.finish_state(state, FinishedState::Release)?;
    backend.finish_state(state, FinishedState::Release)
}

fn check_identity_and_graph<B: BackendProvider>(
    backend: &mut B,
    model: &ModelIr,
    program: &ExecutionProgram,
) -> Result<()> {
    if backend.identity().trim().is_empty() {
        return Err(Error::invariant("backend identity must not be empty"));
    }
    if !backend.control_ready() {
        return Err(Error::invariant("idle backend must report control_ready"));
    }
    backend.maintenance()?;
    let graph = backend.execution_graph(model)?;
    graph.validate()?;
    backend.validate_program(model, program)?;

    if backend.weight_backed_dataflow() {
        let mut foreign = model.clone();
        foreign.id = ModelId::new(FOREIGN_MODEL_ID)?;
        if backend.execution_graph(&foreign).is_ok() {
            return Err(Error::invariant(
                "execution_graph must reject a foreign ModelIr",
            ));
        }
        if backend.validate_program(&foreign, program).is_ok() {
            return Err(Error::invariant(
                "validate_program must reject a foreign ModelIr",
            ));
        }
    }
    Ok(())
}

fn check_prefix_bounds<B: BackendProvider>(backend: &B) -> Result<()> {
    let probe = [1_u32, 2, 3, 4];
    if backend.reusable_prefix(&[], 4) != 0 {
        return Err(Error::invariant("empty prefix query must return zero"));
    }
    if backend.reusable_prefix(&probe, 0) != 0 {
        return Err(Error::invariant(
            "zero-maximum prefix query must return zero",
        ));
    }
    let matched = backend.reusable_prefix(&probe, 2);
    if matched > 2 {
        return Err(Error::invariant(
            "reusable_prefix exceeded caller-supplied maximum",
        ));
    }
    Ok(())
}

fn check_checkpoint_contract<B: BackendProvider>(backend: &mut B) -> Result<()> {
    if backend.supports_control_checkpoint() {
        let _captured = backend.capture_execution_state()?;
        if backend
            .restore_execution_state(Some(CORRUPT_CHECKPOINT))
            .is_ok()
        {
            return Err(Error::invariant(
                "restore_execution_state must reject a corrupt checkpoint payload",
            ));
        }
    } else {
        match backend.restore_execution_state(Some(CORRUPT_CHECKPOINT)) {
            Err(error) if error.code == ErrorCode::Unsupported => {}
            other => {
                return Err(Error::invariant(format!(
                    "unsupported checkpoint backend must fail with Unsupported, got {other:?}"
                )));
            }
        }
    }
    Ok(())
}

fn check_state_and_execution_cycle<B: BackendProvider>(
    backend: &mut B,
    program: &ExecutionProgram,
) -> Result<()> {
    let state = StateId::new(TEST_STATE_ID)?;
    let full = StateReservation::new(CONFORMANCE_CAPACITY);
    let logits = StateReservation::for_readout(CONFORMANCE_CAPACITY, OutputReadout::Logits);
    backend.prepare_state_reservation(full)?;
    let _full_bytes = backend.state_reservation_bytes(full)?;
    let _logits_bytes = backend.state_reservation_bytes(logits)?;
    backend.reserve_state(state, full)?;

    if backend.reusable_prefix_for(state, &[1, 2], 1) > 1 {
        return Err(Error::invariant(
            "reusable_prefix_for exceeded caller-supplied maximum",
        ));
    }

    let prefill_out = run_step(
        backend,
        program,
        StepId::new(1)?,
        ExecutionRole::Prefill,
        state,
        vec![1_u32, 2].into(),
        2,
    )?;
    recycle_all(backend, state, prefill_out)?;

    let decode_out = run_step(
        backend,
        program,
        StepId::new(2)?,
        ExecutionRole::Decode,
        state,
        ExecutionInput::Decode {
            token: 3,
            position: 2,
        },
        1,
    )?;
    recycle_all(backend, state, decode_out)?;

    backend.reset_state(state)?;
    backend.finish_state(state, FinishedState::Release)?;
    let _ = StateId::new(UNKNOWN_STATE_ID)?;
    Ok(())
}

fn check_prefix_publish_and_non_speculative_cycle<B: BackendProvider>(
    backend: &mut B,
    program: &ExecutionProgram,
) -> Result<()> {
    let state = StateId::new(TEST_STATE_ID)?;
    let reservation = StateReservation::new(CONFORMANCE_CAPACITY);
    backend.reserve_state(state, reservation)?;

    // Explicit `publish_prefix: true` with `sampling: None` (constrained/non-speculative path)
    // must commit cleanly without panicking, leaking state, or violating prefix query bounds.
    let prefill = run_task_step(
        backend,
        program,
        StepId::new(3)?,
        ExecutionRole::Prefill,
        state,
        vec![1_u32, 2, 1, 2].into(),
        4,
        true,
    )?;
    recycle_all(backend, state, prefill)?;

    let decode = run_task_step(
        backend,
        program,
        StepId::new(4)?,
        ExecutionRole::Decode,
        state,
        ExecutionInput::Decode {
            token: 3,
            position: 4,
        },
        1,
        false,
    )?;
    recycle_all(backend, state, decode)?;

    if backend.reusable_prefix(&[1, 2, 1, 2], 3) > 3 {
        return Err(Error::invariant(
            "reusable_prefix exceeded maximum after publish_prefix step",
        ));
    }
    backend.finish_state(state, FinishedState::PublishPrefix)?;

    // A fresh state probing the published prefix must remain within requested bounds and clean up.
    let follower = StateId::new(TEST_STATE_ID + 1)?;
    backend.reserve_state(follower, reservation)?;
    let matched = backend.reuse_prefix(follower, &[1, 2, 1, 2, 3], 4)?;
    if matched > 4 {
        return Err(Error::invariant(
            "reuse_prefix exceeded caller-supplied maximum",
        ));
    }
    backend.finish_state(follower, FinishedState::Release)?;
    Ok(())
}

fn check_cancel_and_drain<B: BackendProvider>(
    backend: &mut B,
    program: &ExecutionProgram,
) -> Result<()> {
    let state = StateId::new(DRAIN_STATE_ID)?;
    backend.reserve_state(state, StateReservation::new(CONFORMANCE_CAPACITY))?;
    let mut ticket = submit_prefill(backend, program, StepId::new(5)?, state)?;
    if !matches!(
        backend.release_state(state),
        Err(error) if error.code == ErrorCode::Conflict
    ) {
        return Err(Error::invariant(
            "release_state must report Conflict while work is in flight",
        ));
    }
    if !matches!(
        backend.reset_state(state),
        Err(error) if error.code == ErrorCode::Conflict
    ) {
        return Err(Error::invariant(
            "reset_state must report Conflict while work is in flight",
        ));
    }
    if backend.supports_control_checkpoint()
        && !matches!(
            backend.capture_execution_state(),
            Err(error) if error.code == ErrorCode::Conflict
        )
    {
        return Err(Error::invariant(
            "capture_execution_state must report Conflict while work is in flight",
        ));
    }
    let outputs = poll_until(backend, &mut ticket)?;
    recycle_all(backend, state, outputs)?;
    backend.release_state(state)?;
    backend.validate_state_ownership(&[])
}

fn check_checkpoint_round_trip<B: BackendProvider>(
    backend: &mut B,
    program: &ExecutionProgram,
) -> Result<()> {
    if !backend.supports_control_checkpoint() {
        return Ok(());
    }
    let state = StateId::new(CHECKPOINT_STATE_ID)?;
    backend.reserve_state(state, StateReservation::new(CONFORMANCE_CAPACITY))?;
    let prefill = run_step(
        backend,
        program,
        StepId::new(6)?,
        ExecutionRole::Prefill,
        state,
        vec![1_u32, 2].into(),
        2,
    )?;
    recycle_all(backend, state, prefill)?;
    let snapshot = backend
        .capture_execution_state()?
        .ok_or_else(|| Error::invariant("checkpoint backend must capture state"))?;
    let first = run_step(
        backend,
        program,
        StepId::new(7)?,
        ExecutionRole::Decode,
        state,
        ExecutionInput::Decode {
            token: 3,
            position: 2,
        },
        1,
    )?;
    let expected = first[0].output.clone();
    recycle_all(backend, state, first)?;
    if backend
        .restore_execution_state(Some(CORRUPT_CHECKPOINT))
        .is_ok()
    {
        return Err(Error::invariant("corrupt checkpoint must not restore"));
    }
    backend.validate_state_ownership(&[(state, CONFORMANCE_CAPACITY, 3)])?;
    backend.restore_execution_state(Some(&snapshot))?;
    backend.validate_state_ownership(&[(state, CONFORMANCE_CAPACITY, 2)])?;
    let second = run_step(
        backend,
        program,
        StepId::new(8)?,
        ExecutionRole::Decode,
        state,
        ExecutionInput::Decode {
            token: 3,
            position: 2,
        },
        1,
    )?;
    let output = second[0].output.clone();
    recycle_all(backend, state, second)?;
    backend.release_state(state)?;
    if output != expected {
        return Err(Error::invariant(
            "restored checkpoint produced a different decode output",
        ));
    }
    Ok(())
}

fn submit_prefill<B: BackendProvider>(
    backend: &mut B,
    program: &ExecutionProgram,
    step_id: StepId,
    state: StateId,
) -> Result<B::Ticket> {
    let step = StepPlan {
        id: step_id,
        decision: DecisionId::ONE,
        program: program.id,
        role: ExecutionRole::Prefill,
        work: vec![PlannedWork {
            request: RequestId::ONE,
            state,
            token_count: 1,
            role: ExecutionRole::Prefill,
        }],
        cost: CostEstimate::default(),
        graph: None,
        quantum_overrun: false,
        stage: StageId::ONE,
    };
    let tasks = vec![ExecutionTask {
        generated_tokens: 0,
        request: RequestId::ONE,
        state,
        tokens: vec![1_u32].into(),
        sampling: None,
        plain_greedy: false,
        publish_prefix: None,
        media: None,
        stage: StageId::ONE,
    }];
    backend.submit(program, &Arc::new(step), &tasks)
}

fn check_prefix_cow<B: BackendProvider>(
    backend: &mut B,
    model: &ModelIr,
    program: &ExecutionProgram,
) -> Result<()> {
    let Some(cache) = backend.kv_cache() else {
        return Ok(());
    };
    let block = cache.block_size;
    let capacity = (block * 2).max(16);
    if block == 0 || capacity > model.max_sequence || model.vocab_size < 4 {
        return Ok(());
    }
    let prefix: Vec<u32> = (0..block)
        .map(|index| u32::try_from((index + 1) % (model.vocab_size - 1) + 1).unwrap_or(1))
        .collect();
    let reservation = StateReservation::new(capacity);
    let prefix_state = StateId::new(4)?;
    backend.reserve_state(prefix_state, reservation)?;
    let published = run_task_step(
        backend,
        program,
        StepId::new(9)?,
        ExecutionRole::Prefill,
        prefix_state,
        prefix.clone().into(),
        block,
        true,
    )?;
    recycle_all(backend, prefix_state, published)?;
    backend.finish_state(prefix_state, FinishedState::PublishPrefix)?;

    let branch_a = StateId::new(5)?;
    let branch_b = StateId::new(6)?;
    let reference_a = StateId::new(7)?;
    let reference_b = StateId::new(8)?;
    for state in [branch_a, branch_b, reference_a, reference_b] {
        backend.reserve_state(state, reservation)?;
    }
    for state in [branch_a, branch_b] {
        if backend.reuse_prefix(state, &prefix, block)? != block {
            return Err(Error::invariant(
                "published prefix must be reusable for both branches",
            ));
        }
    }
    let mut prefills = Vec::new();
    for (state, step) in [(reference_a, 10), (reference_b, 11)] {
        let prefill = run_task_step(
            backend,
            program,
            StepId::new(step)?,
            ExecutionRole::Prefill,
            state,
            prefix.clone().into(),
            block,
            false,
        )?;
        prefills.push((state, prefill));
    }
    for (state, outputs) in prefills {
        recycle_all(backend, state, outputs)?;
    }
    let decode = |backend: &mut B, state: StateId, step: StepId, token: u32, position: usize| {
        run_step(
            backend,
            program,
            step,
            ExecutionRole::Decode,
            state,
            ExecutionInput::Decode { token, position },
            1,
        )
    };
    let a = decode(backend, branch_a, StepId::new(12)?, 2, block)?;
    let b = decode(backend, branch_b, StepId::new(13)?, 3, block)?;
    let a_ref = decode(backend, reference_a, StepId::new(14)?, 2, block)?;
    let b_ref = decode(backend, reference_b, StepId::new(15)?, 3, block)?;
    if a[0].output != a_ref[0].output || b[0].output != b_ref[0].output {
        return Err(Error::invariant(
            "prefix reuse diverged from an uncached decode",
        ));
    }
    recycle_all(backend, branch_a, a)?;
    recycle_all(backend, branch_b, b)?;
    recycle_all(backend, reference_a, a_ref)?;
    recycle_all(backend, reference_b, b_ref)?;
    backend.validate_state_ownership(&[
        (branch_a, capacity, block + 1),
        (branch_b, capacity, block + 1),
        (reference_a, capacity, block + 1),
        (reference_b, capacity, block + 1),
    ])?;
    for state in [branch_a, branch_b, reference_a, reference_b] {
        backend.finish_state(state, FinishedState::Release)?;
    }
    backend.validate_state_ownership(&[])
}

fn run_step<B: BackendProvider>(
    backend: &mut B,
    program: &ExecutionProgram,
    step_id: StepId,
    role: ExecutionRole,
    state: StateId,
    tokens: ExecutionInput,
    token_count: usize,
) -> Result<Vec<TaskOutput>> {
    run_task_step(
        backend,
        program,
        step_id,
        role,
        state,
        tokens,
        token_count,
        false,
    )
}

fn poll_until<B: BackendProvider>(
    backend: &mut B,
    ticket: &mut B::Ticket,
) -> Result<Vec<TaskOutput>> {
    let deadline = Instant::now() + POLL_TIMEOUT;
    loop {
        if let Some(outputs) = backend.poll(ticket)? {
            return Ok(outputs);
        }
        if Instant::now() >= deadline {
            return Err(Error::invariant("backend conformance poll timed out"));
        }
        sleep(POLL_BACKOFF);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Internal conformance helper forwarding one ExecutionTask specification"
)]
fn run_task_step<B: BackendProvider>(
    backend: &mut B,
    program: &ExecutionProgram,
    step_id: StepId,
    role: ExecutionRole,
    state: StateId,
    tokens: ExecutionInput,
    token_count: usize,
    publish_prefix: bool,
) -> Result<Vec<TaskOutput>> {
    let end = tokens.len();
    let step = StepPlan {
        id: step_id,
        decision: DecisionId::ONE,
        program: program.id,
        role,
        work: vec![PlannedWork {
            request: RequestId::ONE,
            state,
            token_count,
            role,
        }],
        cost: CostEstimate::default(),
        graph: None,
        quantum_overrun: false,
        stage: StageId::ONE,
    };
    let tasks = vec![ExecutionTask {
        generated_tokens: 0,
        request: RequestId::ONE,
        state,
        tokens,
        sampling: None,
        plain_greedy: false,
        publish_prefix: publish_prefix.then_some(end),
        media: None,
        stage: StageId::ONE,
    }];
    let mut ticket = backend.submit(program, &Arc::new(step), &tasks)?;
    let outputs = poll_until(backend, &mut ticket)?;
    if outputs.len() != 1 || outputs[0].request != RequestId::ONE {
        return Err(Error::invariant(
            "backend completion output count or request identity mismatch",
        ));
    }
    if backend.poll(&mut ticket).is_ok() {
        return Err(Error::invariant(
            "polling a completed backend ticket must fail",
        ));
    }
    Ok(outputs)
}

fn recycle_all<B: BackendProvider>(
    backend: &mut B,
    state: StateId,
    mut outputs: Vec<TaskOutput>,
) -> Result<()> {
    while let Some(output) = outputs.pop() {
        backend.recycle_output(state, output.output)?;
    }
    backend.recycle_batch(outputs)
}
