//! Host-side unit tests for `Ragged -> Slot -> Serial` batch dispatch selection.
use crate::constants::KV_BLOCK_TOKENS;
use infer_core::{Error, RequestId, Result, StageId, StateId};
use infer_executor::{
    BatchDispatch, RaggedLimits, RaggedRole, RaggedSequenceState, SequenceDispatchFacts,
    SlotBinding, SlotPoolDispatch, TaskDispatch, classify_dispatch_task, select_dispatch,
};
use infer_ir::{
    ExecutionInput, ExecutionTask, MediaItem, MediaPlan, Modality, OutputReadout, TokenBuffer,
};
use std::sync::Arc;

const LIMITS: RaggedLimits = RaggedLimits {
    bucket: 128,
    segments: 8,
    readouts: 8,
    kv_pages: 64,
};

const PLAIN_POOL: SlotPoolDispatch = SlotPoolDispatch {
    free_slots: 4,
    minimum_unbound: 2,
};

const VERIFY_POOL: SlotPoolDispatch = SlotPoolDispatch {
    free_slots: 4,
    minimum_unbound: 1,
};

fn decode_task(id: u64, position: usize) -> Result<ExecutionTask> {
    Ok(ExecutionTask {
        next_prefix: None,
        generated_tokens: 1,
        request: RequestId::new(id)?,
        state: StateId::new(id)?,
        tokens: ExecutionInput::Decode {
            token: 42,
            position,
        },
        sampling: None,
        plain_greedy: false,
        publish_prefix: None,
        media: None,
        stage: StageId::ONE,
    })
}

fn prefill_task(id: u64, length: usize, readout: OutputReadout) -> Result<ExecutionTask> {
    let buffer = TokenBuffer::from(vec![7u32; length]);
    Ok(ExecutionTask {
        next_prefix: None,
        generated_tokens: 0,
        request: RequestId::new(id)?,
        state: StateId::new(id)?,
        tokens: ExecutionInput::Prefill {
            span: buffer.span(0..length)?,
            readout,
        },
        sampling: None,
        plain_greedy: false,
        publish_prefix: None,
        media: None,
        stage: StageId::ONE,
    })
}

fn media_prefill_task(id: u64, length: usize) -> Result<ExecutionTask> {
    let buffer = TokenBuffer::from(vec![9u32; length]);
    let plan = MediaPlan::from_items(
        &buffer,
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
    let mut task = prefill_task(id, length, OutputReadout::Logits)?;
    task.media = Some(Arc::new(plan));
    Ok(task)
}

const fn homed_state(slot: usize, cursor: usize, capacity: usize) -> SequenceDispatchFacts {
    SequenceDispatchFacts {
        cursor,
        capacity,
        readout: OutputReadout::Logits,
        slot_lease: None,
        home: Some(slot),
        slot_admitted: true,
        ragged_state: RaggedSequenceState::Eligible,
    }
}

const fn leased_state(slot: usize, cursor: usize, capacity: usize) -> SequenceDispatchFacts {
    SequenceDispatchFacts {
        cursor,
        capacity,
        readout: OutputReadout::Logits,
        slot_lease: Some((slot, cursor, true)),
        home: None,
        slot_admitted: true,
        ragged_state: RaggedSequenceState::Eligible,
    }
}

const fn unbound_state(cursor: usize, capacity: usize) -> SequenceDispatchFacts {
    SequenceDispatchFacts {
        cursor,
        capacity,
        readout: OutputReadout::Logits,
        slot_lease: None,
        home: None,
        slot_admitted: true,
        ragged_state: RaggedSequenceState::Eligible,
    }
}

fn classify(
    index: usize,
    task: &ExecutionTask,
    state: Option<SequenceDispatchFacts>,
    ragged_bucket: Option<usize>,
) -> (TaskDispatch, bool) {
    classify_dispatch_task(index, task, state, ragged_bucket, KV_BLOCK_TOKENS)
}

fn classify_all(
    entries: &[(ExecutionTask, Option<SequenceDispatchFacts>)],
    ragged_bucket: Option<usize>,
) -> (Vec<TaskDispatch>, Vec<bool>) {
    let mut tasks = Vec::with_capacity(entries.len());
    let mut eligible = Vec::with_capacity(entries.len());
    for (index, (task, state)) in entries.iter().enumerate() {
        let (dispatch, decode_eligible) = classify(index, task, *state, ragged_bucket);
        tasks.push(dispatch);
        eligible.push(decode_eligible);
    }
    (tasks, eligible)
}

#[test]
fn ragged_selected_for_mixed_prefill_and_decode_ahead_of_slot_and_serial() -> Result<()> {
    let entries = vec![
        (media_prefill_task(1, 16)?, Some(homed_state(0, 0, 256))),
        (decode_task(2, 32)?, Some(leased_state(1, 32, 256))),
        (
            prefill_task(3, 24, OutputReadout::Logits)?,
            Some(homed_state(2, 0, 256)),
        ),
        (decode_task(4, 16)?, Some(homed_state(3, 16, 256))),
    ];
    let (tasks, eligible) = classify_all(&entries, Some(LIMITS.bucket));
    let mut outputs = vec![None; entries.len()];

    let first = select_dispatch(&tasks, &eligible, &outputs, Some(LIMITS), Some(PLAIN_POOL));
    let Some(BatchDispatch::Ragged(items)) = first else {
        return Err(Error::invariant(format!(
            "expected mixed batch to select Ragged, got {first:?}"
        )));
    };
    let indices: Vec<usize> = items.iter().map(|item| item.task_index).collect();
    assert_eq!(indices, vec![1, 2, 3]);
    assert_eq!(items[0].role, RaggedRole::Decode);
    assert_eq!(items[1].role, RaggedRole::Prefill);
    assert_eq!(items[2].role, RaggedRole::Decode);

    for item in items {
        outputs[item.task_index] = Some(());
    }
    assert_eq!(
        select_dispatch(&tasks, &eligible, &outputs, Some(LIMITS), Some(PLAIN_POOL)),
        Some(BatchDispatch::Serial(0))
    );
    outputs[0] = Some(());
    assert_eq!(
        select_dispatch(&tasks, &eligible, &outputs, Some(LIMITS), Some(PLAIN_POOL)),
        None
    );
    Ok(())
}

#[test]
fn ragged_multi_prompt_prefill_splits_by_bucket_and_leaves_singleton_serial() -> Result<()> {
    let entries = vec![
        (
            prefill_task(1, 60, OutputReadout::Logits)?,
            Some(homed_state(0, 0, 256)),
        ),
        (
            prefill_task(2, 60, OutputReadout::None)?,
            Some(homed_state(1, 0, 256)),
        ),
        (
            prefill_task(3, 60, OutputReadout::Logits)?,
            Some(homed_state(2, 0, 256)),
        ),
    ];
    let (tasks, eligible) = classify_all(&entries, Some(LIMITS.bucket));
    let mut outputs = vec![None; entries.len()];

    let wave1 = select_dispatch(&tasks, &eligible, &outputs, Some(LIMITS), Some(PLAIN_POOL));
    let Some(BatchDispatch::Ragged(items)) = wave1 else {
        return Err(Error::invariant(format!(
            "expected multi-prompt wave to select Ragged, got {wave1:?}"
        )));
    };
    assert_eq!(
        items.iter().map(|item| item.task_index).collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(items[0].readout_count, 1);
    assert_eq!(items[1].readout_count, 0);

    for item in items {
        outputs[item.task_index] = Some(());
    }
    assert_eq!(
        select_dispatch(&tasks, &eligible, &outputs, Some(LIMITS), Some(PLAIN_POOL)),
        Some(BatchDispatch::Serial(2))
    );
    Ok(())
}

#[test]
fn pure_decode_declines_ragged_and_selects_slot() -> Result<()> {
    let entries = vec![
        (decode_task(1, 32)?, Some(leased_state(0, 32, 256))),
        (decode_task(2, 48)?, Some(homed_state(1, 48, 256))),
    ];
    let (tasks, eligible) = classify_all(&entries, Some(LIMITS.bucket));
    let outputs = vec![None::<()>; entries.len()];

    assert_eq!(
        select_dispatch(&tasks, &eligible, &outputs, Some(LIMITS), Some(PLAIN_POOL)),
        Some(BatchDispatch::Slot(0..2))
    );
    Ok(())
}

#[test]
fn ragged_segment_limit_filled_by_decodes_falls_back_to_slot_then_serial() -> Result<()> {
    let entries = vec![
        (decode_task(1, 16)?, Some(leased_state(0, 16, 256))),
        (decode_task(2, 16)?, Some(leased_state(1, 16, 256))),
        (
            prefill_task(3, 16, OutputReadout::Logits)?,
            Some(homed_state(2, 0, 256)),
        ),
    ];
    let (tasks, eligible) = classify_all(&entries, Some(LIMITS.bucket));
    let tight = RaggedLimits {
        segments: 2,
        ..LIMITS
    };
    let mut outputs = vec![None; entries.len()];

    // Both decodes fill the 2 segment slots, leaving zero room for a prefill, so ragged declines.
    assert_eq!(
        select_dispatch(&tasks, &eligible, &outputs, Some(tight), Some(PLAIN_POOL)),
        Some(BatchDispatch::Slot(0..2))
    );
    outputs[0] = Some(());
    outputs[1] = Some(());
    assert_eq!(
        select_dispatch(&tasks, &eligible, &outputs, Some(tight), Some(PLAIN_POOL)),
        Some(BatchDispatch::Serial(2))
    );
    Ok(())
}

#[test]
fn ragged_respects_readout_page_and_slot_collision_limits() -> Result<()> {
    let entries = vec![
        (
            prefill_task(1, 32, OutputReadout::Logits)?,
            Some(homed_state(0, 0, 256)),
        ),
        (
            prefill_task(2, 32, OutputReadout::None)?,
            Some(homed_state(1, 0, 256)),
        ),
    ];
    let (tasks, eligible) = classify_all(&entries, Some(LIMITS.bucket));
    let outputs = vec![None::<()>; entries.len()];

    // Readout budget of 1 still admits both tasks because task 1 has OutputReadout::None.
    let one_readout = RaggedLimits {
        readouts: 1,
        ..LIMITS
    };
    assert!(matches!(
        select_dispatch(
            &tasks,
            &eligible,
            &outputs,
            Some(one_readout),
            Some(PLAIN_POOL)
        ),
        Some(BatchDispatch::Ragged(ref items)) if items.len() == 2
    ));

    // Page budget of 1 cannot hold two 32-token prefills (1 page each = 2 pages).
    let one_page = RaggedLimits {
        kv_pages: 1,
        ..LIMITS
    };
    assert_eq!(
        select_dispatch(
            &tasks,
            &eligible,
            &outputs,
            Some(one_page),
            Some(PLAIN_POOL)
        ),
        Some(BatchDispatch::Serial(0))
    );

    // Duplicate slot IDs cannot co-schedule in one ragged wave.
    let colliding = vec![
        (
            prefill_task(1, 16, OutputReadout::Logits)?,
            Some(homed_state(0, 0, 256)),
        ),
        (
            prefill_task(2, 16, OutputReadout::Logits)?,
            Some(homed_state(0, 0, 256)),
        ),
    ];
    let (colliding_tasks, colliding_eligible) = classify_all(&colliding, Some(LIMITS.bucket));
    assert_eq!(
        select_dispatch(
            &colliding_tasks,
            &colliding_eligible,
            &outputs,
            Some(LIMITS),
            Some(PLAIN_POOL)
        ),
        Some(BatchDispatch::Serial(0))
    );
    Ok(())
}

#[test]
fn slot_vs_serial_honors_pool_presence_binding_and_unbound_minimum() -> Result<()> {
    let solo_unbound = vec![(decode_task(1, 10)?, Some(unbound_state(10, 256)))];
    let (tasks1, eligible1) = classify_all(&solo_unbound, None);
    let out1 = [None::<()>];

    // No pool -> Serial.
    assert_eq!(
        select_dispatch(&tasks1, &eligible1, &out1, None, None),
        Some(BatchDispatch::Serial(0))
    );
    // Plain decode pool needs at least 2 unbound tasks -> Serial.
    assert_eq!(
        select_dispatch(&tasks1, &eligible1, &out1, None, Some(PLAIN_POOL)),
        Some(BatchDispatch::Serial(0))
    );
    // Verify/self-draft pool accepts 1 unbound task when a free slot exists -> Slot.
    assert_eq!(
        select_dispatch(&tasks1, &eligible1, &out1, None, Some(VERIFY_POOL)),
        Some(BatchDispatch::Slot(0..1))
    );
    // Verify pool with zero free slots cannot bind an unbound task -> Serial.
    let full_verify = SlotPoolDispatch {
        free_slots: 0,
        minimum_unbound: 1,
    };
    assert_eq!(
        select_dispatch(&tasks1, &eligible1, &out1, None, Some(full_verify)),
        Some(BatchDispatch::Serial(0))
    );

    // Two unbound tasks on plain decode pool: 1 free slot -> Serial, 2 free slots -> Slot.
    let pair_unbound = vec![
        (decode_task(1, 10)?, Some(unbound_state(10, 256))),
        (decode_task(2, 10)?, Some(unbound_state(10, 256))),
    ];
    let (tasks2, eligible2) = classify_all(&pair_unbound, None);
    let out2 = [None::<()>; 2];
    let one_free = SlotPoolDispatch {
        free_slots: 1,
        minimum_unbound: 2,
    };
    assert_eq!(
        select_dispatch(&tasks2, &eligible2, &out2, None, Some(one_free)),
        Some(BatchDispatch::Serial(0))
    );
    assert_eq!(
        select_dispatch(&tasks2, &eligible2, &out2, None, Some(PLAIN_POOL)),
        Some(BatchDispatch::Slot(0..2))
    );

    // A leased or homed decode always selects Slot even when zero free slots remain.
    for state in [leased_state(0, 10, 256), homed_state(0, 10, 256)] {
        let entry = vec![(decode_task(1, 10)?, Some(state))];
        let (tasks, eligible) = classify_all(&entry, None);
        let zero_free = SlotPoolDispatch {
            free_slots: 0,
            minimum_unbound: 2,
        };
        assert_eq!(
            select_dispatch(&tasks, &eligible, &out1, None, Some(zero_free)),
            Some(BatchDispatch::Slot(0..1))
        );
    }
    Ok(())
}

#[test]
fn interleaved_slot_and_serial_stay_separate_and_declined_slot_falls_back_to_serial() -> Result<()>
{
    let entries = vec![
        (decode_task(1, 16)?, Some(leased_state(0, 16, 256))),
        (
            prefill_task(2, 12, OutputReadout::Logits)?,
            Some(unbound_state(0, 256)),
        ),
        (decode_task(3, 16)?, Some(leased_state(1, 16, 256))),
        (decode_task(4, 16)?, Some(unbound_state(16, 256))),
    ];
    let (tasks, mut eligible) = classify_all(&entries, None);
    let mut outputs = vec![None; entries.len()];

    assert_eq!(
        select_dispatch(&tasks, &eligible, &outputs, None, Some(PLAIN_POOL)),
        Some(BatchDispatch::Slot(0..1))
    );
    outputs[0] = Some(());
    assert_eq!(
        select_dispatch(&tasks, &eligible, &outputs, None, Some(PLAIN_POOL)),
        Some(BatchDispatch::Serial(1))
    );
    outputs[1] = Some(());
    assert_eq!(
        select_dispatch(&tasks, &eligible, &outputs, None, Some(PLAIN_POOL)),
        Some(BatchDispatch::Slot(2..4))
    );
    // Simulate task 2 running in Slot while unbound task 3 was declined due to page exhaustion.
    outputs[2] = Some(());
    eligible[3] = false;
    assert_eq!(
        select_dispatch(&tasks, &eligible, &outputs, None, Some(PLAIN_POOL)),
        Some(BatchDispatch::Serial(3))
    );
    outputs[3] = Some(());
    assert_eq!(
        select_dispatch(&tasks, &eligible, &outputs, None, Some(PLAIN_POOL)),
        None
    );
    Ok(())
}

#[test]
fn classify_task_filters_ineligible_states_and_computes_paged_counts() -> Result<()> {
    // Missing state -> Unbound, not decode eligible, no ragged item.
    let task = decode_task(1, 4)?;
    let (missing, eligible) = classify(0, &task, None, Some(LIMITS.bucket));
    assert_eq!(missing.binding, SlotBinding::Unbound);
    assert!(missing.ragged.is_none());
    assert!(!eligible);

    // Mismatched cursor, full readout, unbatched lease, or unadmitted capacity fail decode_eligible.
    let mut mismatched = leased_state(0, 5, 256);
    assert!(!classify(0, &task, Some(mismatched), Some(LIMITS.bucket)).1);
    mismatched.cursor = 4;
    mismatched.slot_lease = Some((0, 4, false));
    assert!(!classify(0, &task, Some(mismatched), Some(LIMITS.bucket)).1);

    let full_readout = SequenceDispatchFacts {
        readout: OutputReadout::Full,
        ..homed_state(0, 4, 256)
    };
    assert!(!classify(0, &task, Some(full_readout), Some(LIMITS.bucket)).1);

    let unadmitted = SequenceDispatchFacts {
        slot_admitted: false,
        ..unbound_state(4, 256)
    };
    assert!(!classify(0, &task, Some(unadmitted), Some(LIMITS.bucket)).1);

    // Poisoned, drafting, or media-held decode stays slot-eligible if leased/homed but skips ragged.
    for ragged_state in [
        RaggedSequenceState::Poisoned,
        RaggedSequenceState::Speculative,
        RaggedSequenceState::MediaHeld,
    ] {
        let excluded = SequenceDispatchFacts {
            ragged_state,
            ..leased_state(0, 4, 256)
        };
        let (dispatch, dec_ok) = classify(0, &task, Some(excluded), Some(LIMITS.bucket));
        assert!(dec_ok);
        assert!(dispatch.ragged.is_none());
    }

    // Prefill exceeding bucket or lacking a home slot skips ragged; valid prefill computes pages.
    let wide = prefill_task(2, LIMITS.bucket + 1, OutputReadout::Logits)?;
    assert!(
        classify(0, &wide, Some(homed_state(0, 0, 512)), Some(LIMITS.bucket))
            .0
            .ragged
            .is_none()
    );
    let exact = prefill_task(3, KV_BLOCK_TOKENS + 1, OutputReadout::None)?;
    let (ok_prefill, dec_ok) =
        classify(2, &exact, Some(homed_state(3, 0, 256)), Some(LIMITS.bucket));
    assert!(!dec_ok);
    let item = ok_prefill
        .ragged
        .ok_or_else(|| Error::invariant("expected valid ragged prefill"))?;
    assert_eq!(item.task_index, 2);
    assert_eq!(item.slot, 3);
    assert_eq!(item.readout_count, 0);
    assert_eq!(item.token_count, KV_BLOCK_TOKENS + 1);
    assert_eq!(item.pages_needed, 2);
    Ok(())
}
