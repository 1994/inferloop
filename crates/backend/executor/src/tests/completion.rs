use crate::{CompletionFlight, CompletionNotification, FAULT_PROBE_INTERVAL, validate_step_batch};
use infer_core::{DecisionId, Error, ErrorCode, ProgramId, RequestId, Result, StateId, StepId};
use infer_ir::{
    CostEstimate, DeviceTimingSample, ExecutionRole, ExecutionTask, PlannedWork, StepPlan,
    TimingSource,
};
use std::convert::identity;
use std::slice::from_ref;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

fn task(request: u64, state: u64) -> Result<ExecutionTask> {
    Ok(ExecutionTask {
        next_prefix: None,
        plain_greedy: false,
        publish_prefix: None,
        request: RequestId::new(request)?,
        state: StateId::new(state)?,
        tokens: vec![1].into(),
        sampling: None,
        generated_tokens: 0,
        media: None,
        stage: infer_core::StageId::ONE,
    })
}

fn work(request: u64, state: u64, role: ExecutionRole, token_count: usize) -> Result<PlannedWork> {
    Ok(PlannedWork {
        request: RequestId::new(request)?,
        state: StateId::new(state)?,
        token_count,
        role,
    })
}

fn step_plan(role: ExecutionRole, work: Vec<PlannedWork>) -> StepPlan {
    StepPlan {
        id: StepId::ONE,
        decision: DecisionId::ONE,
        program: ProgramId::ONE,
        role,
        work,
        cost: CostEstimate {
            gpu_us: 0,
            workspace_bytes: 0,
            num_gpu_blocks: 0,
            logical_pages: 0,
            state_bytes: 0,
            transfer_us: 0,
            encoder_us: 0,
        },
        graph: None,
        quantum_overrun: false,
        stage: infer_core::StageId::ONE,
    }
}

#[test]
fn pending_checks_skip_work_until_a_completion_edge_or_fault_probe() {
    let mut notification = CompletionNotification::new();
    let start = notification.last_probe();
    assert!(notification.should_poll_at(start));
    for _ in 0..100 {
        assert!(!notification.should_poll_at(start));
    }
    assert!(!notification.should_poll_at(start + FAULT_PROBE_INTERVAL / 2));
    assert!(notification.should_poll_at(start + FAULT_PROBE_INTERVAL));
    assert!(!notification.should_poll_at(start + FAULT_PROBE_INTERVAL));
    notification.arm();
    assert!(notification.should_poll());
    assert!(!notification.should_poll_at(notification.last_probe()));
}

#[test]
fn replacing_an_owner_forces_pending_work_to_register_the_new_waker() {
    let mut notification = CompletionNotification::new();
    let old = notification.waker().clone();
    assert!(notification.should_poll());
    let wakes = Arc::new(AtomicUsize::new(0));
    let target = Arc::clone(&wakes);
    notification.set_waker(Arc::new(move || {
        target.fetch_add(1, Ordering::Relaxed);
    }));
    assert_eq!(wakes.load(Ordering::Relaxed), 1);
    assert!(notification.should_poll());
    assert!(!notification.should_poll_at(notification.last_probe()));
    // An old in-flight callback remains a valid edge after owner replacement.
    old.wake_by_ref();
    assert!(notification.should_poll());
    notification.waker().wake_by_ref();
    assert_eq!(wakes.load(Ordering::Relaxed), 2);
    assert!(notification.should_poll());
}

#[test]
fn completion_published_after_an_empty_check_is_not_lost() {
    let mut notification = CompletionNotification::new();
    let waker = notification.waker().clone();
    let barrier = Arc::new(Barrier::new(2));
    let publisher = Arc::clone(&barrier);
    let worker = thread::spawn(move || {
        for _ in 0..64 {
            publisher.wait();
            waker.wake_by_ref();
            publisher.wait();
        }
    });
    let now = notification.last_probe();
    assert!(notification.should_poll_at(now));
    for _ in 0..64 {
        assert!(!notification.should_poll_at(now));
        barrier.wait();
        barrier.wait();
        assert!(notification.should_poll_at(now));
    }
    worker.join().unwrap_or_else(|_| panic!("worker panicked"));
}

#[test]
fn foreign_stale_and_consumed_tickets_are_rejected() -> Result<()> {
    let mut owner_a = CompletionFlight::new();
    let mut owner_b = CompletionFlight::new();
    let mut foreign = owner_b.begin()?;
    assert_eq!(
        owner_a.validate_ticket(&foreign).unwrap_err().code,
        ErrorCode::InvalidInput
    );
    assert_eq!(
        owner_a
            .take_completion(&mut foreign, identity)
            .unwrap_err()
            .code,
        ErrorCode::InvalidInput
    );
    let mut first = owner_a.begin()?;
    assert!(owner_a.is_busy());
    assert!(!owner_a.control_ready());
    assert_eq!(owner_a.check_idle().unwrap_err().code, ErrorCode::Conflict);
    assert_eq!(
        owner_a.begin().err().map(|e| e.code),
        Some(ErrorCode::Conflict)
    );

    // Pending poll returns None without consuming or publishing timing.
    assert!(owner_a.take_completion(&mut first, identity)?.is_none());
    assert!(!first.is_done());
    assert!(first.timing(TimingSource::CudaGpu).is_none());
    assert!(first.device_timing().is_none());

    let sample = DeviceTimingSample {
        rows: 1,
        intervals: Vec::new(),
        segments: Vec::new(),
        host: Vec::new(),
        ..DeviceTimingSample::default()
    };
    owner_a.record_device_completion(Ok(Vec::new()), true, Some(42), Some(sample), None);
    let outputs = owner_a.take_completion(&mut first, identity)?;
    assert!(outputs.is_some_and(|items| items.is_empty()));
    assert!(first.is_done());
    assert!(!owner_a.is_busy());
    assert!(owner_a.control_ready());
    assert_eq!(
        first.timing(TimingSource::CudaGpu).map(|t| t.elapsed_us),
        Some(42)
    );
    assert_eq!(first.device_timing().map(|t| t.rows), Some(1));

    // Double poll and stale generation are rejected after a new step begins.
    assert_eq!(
        owner_a
            .take_completion(&mut first, identity)
            .unwrap_err()
            .code,
        ErrorCode::InvalidInput
    );
    let _second = owner_a.begin()?;
    assert_eq!(
        owner_a.validate_ticket(&first).unwrap_err().code,
        ErrorCode::InvalidInput
    );
    Ok(())
}

#[test]
fn unfenced_and_backend_errors_latch_fatal_while_invalid_input_stays_idle() -> Result<()> {
    let mut unfenced = CompletionFlight::new();
    let mut ticket = unfenced.begin()?;
    unfenced.record_device_completion(
        Err(Error::new(ErrorCode::Backend, "fence lost")),
        false,
        Some(10),
        None,
        None,
    );
    assert_eq!(
        unfenced
            .take_completion(&mut ticket, identity)
            .unwrap_err()
            .code,
        ErrorCode::Backend
    );
    assert!(ticket.is_done());
    assert!(unfenced.is_busy());
    assert!(!unfenced.control_ready());
    assert_eq!(unfenced.check_idle().unwrap_err().code, ErrorCode::Backend);
    assert_eq!(
        unfenced
            .take_completion(&mut ticket, identity)
            .unwrap_err()
            .code,
        ErrorCode::InvalidInput
    );

    let mut flight = CompletionFlight::new();
    let mut first = flight.begin()?;
    flight.record_device_completion(Ok(Vec::new()), true, None, None, None);
    let error = flight
        .take_completion(&mut first, |_| Err(Error::invalid("bad input")))
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::InvalidInput);
    assert!(flight.control_ready());
    assert!(flight.fatal().is_none());

    let mut second = flight.begin()?;
    flight.record_device_completion(Ok(Vec::new()), true, None, None, None);
    let error = flight
        .take_completion(&mut second, |_| {
            Err(Error::new(ErrorCode::Backend, "driver"))
        })
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::Backend);
    assert!(!flight.control_ready());
    assert_eq!(flight.maintenance().unwrap_err().code, ErrorCode::Backend);
    Ok(())
}

#[test]
fn validate_step_batch_checks_shape_uniqueness_and_roles() -> Result<()> {
    let t1 = task(1, 1)?;
    let t2 = task(2, 2)?;
    let w1 = work(1, 1, ExecutionRole::Decode, 1)?;
    let w2 = work(2, 2, ExecutionRole::Prefill, 4)?;
    let step = step_plan(ExecutionRole::Mixed, vec![w1.clone(), w2.clone()]);
    validate_step_batch(ProgramId::ONE, &step, &[t1.clone(), t2.clone()], 4)?;

    // Wrong program ID.
    assert!(validate_step_batch(ProgramId::new(2)?, &step, &[t1.clone(), t2.clone()], 4).is_err());
    // Empty or oversized batch.
    assert!(validate_step_batch(ProgramId::ONE, &step, &[], 4).is_err());
    assert!(validate_step_batch(ProgramId::ONE, &step, &[t1.clone(), t2.clone()], 1).is_err());
    // Duplicate state or request.
    let dup_state = task(3, 1)?;
    let dup_step = step_plan(
        ExecutionRole::Mixed,
        vec![w1.clone(), work(3, 1, ExecutionRole::Decode, 1)?],
    );
    assert!(validate_step_batch(ProgramId::ONE, &dup_step, &[t1.clone(), dup_state], 4).is_err());
    let dup_req = task(1, 3)?;
    let dup_req_step = step_plan(
        ExecutionRole::Mixed,
        vec![w1, work(1, 3, ExecutionRole::Decode, 1)?],
    );
    assert!(validate_step_batch(ProgramId::ONE, &dup_req_step, &[t1.clone(), dup_req], 4).is_err());
    // Decode with token_count != 1.
    let bad_decode = step_plan(
        ExecutionRole::Mixed,
        vec![work(1, 1, ExecutionRole::Decode, 2)?],
    );
    assert!(validate_step_batch(ProgramId::ONE, &bad_decode, from_ref(&t1), 4).is_err());
    // Role mismatch.
    let bad_role = step_plan(ExecutionRole::Decode, vec![w2]);
    assert!(validate_step_batch(ProgramId::ONE, &bad_role, &[t2], 4).is_err());
    // Zero token count.
    let zero_tokens = step_plan(
        ExecutionRole::Prefill,
        vec![work(1, 1, ExecutionRole::Prefill, 0)?],
    );
    assert!(validate_step_batch(ProgramId::ONE, &zero_tokens, &[t1], 4).is_err());
    Ok(())
}
