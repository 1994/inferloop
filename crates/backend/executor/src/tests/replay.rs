use crate::{
    BatchDispatch, CutTasks, RaggedLimits, RaggedRole, RaggedSequenceState, SequenceDispatchFacts,
    SlotBinding, SlotPoolDispatch, classify_dispatch_task, is_compact_readout, next_prefill_chunk,
    pending_run, select_batched_decode_indices, select_dispatch, task_token_reach,
};
use infer_core::{Error, RequestId, Result, StageId, StateId};
use infer_ir::{
    ExecutionInput, ExecutionTask, ModelOutput, OutputReadout, Pooling, TaskOutput, TokenBuffer,
};
use std::ops::Range;

const BLOCK_TOKENS: usize = 32;

const LIMITS: RaggedLimits = RaggedLimits {
    bucket: 128,
    segments: 8,
    readouts: 8,
    kv_pages: 64,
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

fn prefill_task(
    id: u64,
    range: Range<usize>,
    readout: OutputReadout,
    publish_prefix: Option<usize>,
) -> Result<ExecutionTask> {
    let len = u32::try_from(range.end.max(200)).map_err(|_| Error::invalid("test length"))?;
    let buffer: TokenBuffer = (0..len).collect();
    Ok(ExecutionTask {
        next_prefix: None,
        generated_tokens: 0,
        request: RequestId::new(id)?,
        state: StateId::new(id)?,
        tokens: ExecutionInput::Prefill {
            span: buffer.span(range)?,
            readout,
        },
        sampling: None,
        plain_greedy: false,
        publish_prefix,
        media: None,
        stage: StageId::ONE,
    })
}

const fn homed(slot: usize, cursor: usize, capacity: usize) -> SequenceDispatchFacts {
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

const fn leased(slot: usize, cursor: usize, capacity: usize) -> SequenceDispatchFacts {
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

const fn unbound(cursor: usize, capacity: usize) -> SequenceDispatchFacts {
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

#[test]
fn batched_decode_selection_chunking_reach_and_compact_readout_hold() -> Result<()> {
    assert!(is_compact_readout(OutputReadout::Logits));
    assert!(is_compact_readout(OutputReadout::None));
    assert!(!is_compact_readout(OutputReadout::Full));
    assert!(!is_compact_readout(OutputReadout::Pooled(Pooling::Mean)));

    let tasks = [
        decode_task(1, 5)?,
        prefill_task(2, 0..16, OutputReadout::Logits, None)?,
        decode_task(3, 9)?,
    ];
    let starts = [5, 0, 9];
    assert_eq!(
        select_batched_decode_indices(&tasks, &starts, true),
        vec![0, 2]
    );
    assert_eq!(
        select_batched_decode_indices(&tasks, &starts, false),
        [] as [usize; 0]
    );
    assert_eq!(
        select_batched_decode_indices(&tasks[..2], &starts[..2], true),
        [] as [usize; 0]
    );

    assert_eq!(task_token_reach(&tasks[0], 4, 64), 9);
    assert_eq!(task_token_reach(&tasks[0], 4, 7), 7);
    assert_eq!(task_token_reach(&tasks[1], 4, 64), 16);
    assert_eq!(task_token_reach(&tasks[1], 4, 10), 10);

    // Without prefix caching, chunks advance by chunk_tokens.
    assert_eq!(next_prefill_chunk(0, 100, 40, None), 0..40);
    assert_eq!(next_prefill_chunk(80, 100, 40, None), 80..100);
    // With prefix caching (block=16), end=50 within chunk=64 stops at last strict boundary 48.
    assert_eq!(next_prefill_chunk(0, 50, 64, Some(16)), 0..48);
    // Once past 48, remaining tail 48..50 runs whole.
    assert_eq!(next_prefill_chunk(48, 50, 64, Some(16)), 48..50);
    // Exact multiple of block size stops at end - block_size when reaching end.
    assert_eq!(next_prefill_chunk(0, 32, 64, Some(16)), 0..16);
    // Zero block size falls back to unaligned chunk.
    assert_eq!(next_prefill_chunk(0, 50, 32, Some(0)), 0..32);
    Ok(())
}

#[test]
fn cut_tasks_splits_only_compact_inner_boundaries_and_reconstructs_outputs() -> Result<()> {
    let tasks = [
        prefill_task(1, 0..96, OutputReadout::Logits, Some(96))?,
        prefill_task(2, 0..100, OutputReadout::Logits, Some(96))?,
        prefill_task(3, 0..100, OutputReadout::Full, Some(96))?,
        prefill_task(4, 0..100, OutputReadout::Logits, Some(96))?,
    ];
    let cut = CutTasks::new(&tasks, |task| task.state.get() == 4);
    let ranges: Vec<_> = cut
        .tasks
        .iter()
        .map(|task| {
            (
                task.state.get(),
                task.tokens.computed_frontier()..task.tokens.len(),
                task.tokens.readout(),
            )
        })
        .collect();
    assert_eq!(
        ranges,
        [
            (1, 0..96, OutputReadout::Logits),
            (2, 0..96, OutputReadout::None),
            (2, 96..100, OutputReadout::Logits),
            (3, 0..100, OutputReadout::Full),
            (4, 0..100, OutputReadout::Logits),
        ]
    );
    let make_out = |token| TaskOutput {
        request: RequestId::ONE,
        output: ModelOutput {
            next_token: Some(token),
            logits: Vec::new(),
            hidden: Vec::new(),
            tokens: Vec::new(),
            audio_pcm24k: Vec::new(),
        },
    };
    let kept: Vec<_> = cut
        .outputs((0..5).map(make_out).collect())
        .into_iter()
        .map(|o| o.output.next_token)
        .collect();
    assert_eq!(kept, [Some(0), Some(2), Some(3), Some(4)]);

    // When nothing needs cutting, CutTasks borrows the input slice without cloning.
    let uncut = CutTasks::new(&tasks[..1], |_| false);
    assert_eq!(uncut.tasks.as_ptr(), tasks.as_ptr());
    Ok(())
}

#[test]
fn wave_dispatch_enforces_ragged_slot_serial_priority_and_limits() -> Result<()> {
    let entries = [
        (decode_task(1, 32)?, Some(leased(0, 32, 256))),
        (
            prefill_task(2, 0..24, OutputReadout::Logits, None)?,
            Some(homed(1, 0, 256)),
        ),
        (decode_task(3, 16)?, Some(unbound(16, 256))),
    ];
    let mut dispatch_tasks = Vec::new();
    let mut eligible = Vec::new();
    for (index, (task, state)) in entries.iter().enumerate() {
        let (entry, ok) =
            classify_dispatch_task(index, task, *state, Some(LIMITS.bucket), BLOCK_TOKENS);
        dispatch_tasks.push(entry);
        eligible.push(ok);
    }
    assert_eq!(dispatch_tasks[0].binding, SlotBinding::Leased);
    assert_eq!(dispatch_tasks[1].binding, SlotBinding::Homed);
    assert_eq!(dispatch_tasks[2].binding, SlotBinding::Unbound);

    let plain_pool = SlotPoolDispatch::for_pool(4, false);
    let verify_pool = SlotPoolDispatch::for_pool(4, true);
    let mut outputs = vec![None::<()>; entries.len()];

    // Mixed batch picks Ragged first (tasks 0 and 1), leaving unbound task 2 for later.
    let wave1 = select_dispatch(
        &dispatch_tasks,
        &eligible,
        &outputs,
        Some(LIMITS),
        Some(plain_pool),
    );
    let Some(BatchDispatch::Ragged(items)) = wave1 else {
        return Err(Error::invariant(format!("expected Ragged, got {wave1:?}")));
    };
    assert_eq!(
        items
            .iter()
            .map(|item| (item.task_index, item.role))
            .collect::<Vec<_>>(),
        vec![(0, RaggedRole::Decode), (1, RaggedRole::Prefill)]
    );
    for item in items {
        outputs[item.task_index] = Some(());
    }

    // Remaining single unbound decode runs Serial on a plain pool, or Slot on a verify pool.
    assert_eq!(
        select_dispatch(
            &dispatch_tasks,
            &eligible,
            &outputs,
            Some(LIMITS),
            Some(plain_pool),
        ),
        Some(BatchDispatch::Serial(2))
    );
    assert_eq!(
        select_dispatch(
            &dispatch_tasks,
            &eligible,
            &outputs,
            Some(LIMITS),
            Some(verify_pool),
        ),
        Some(BatchDispatch::Slot(2..3))
    );
    outputs[2] = Some(());
    assert_eq!(
        select_dispatch(
            &dispatch_tasks,
            &eligible,
            &outputs,
            Some(LIMITS),
            Some(plain_pool),
        ),
        None
    );

    // pending_run stops at completed or ineligible entries.
    assert_eq!(
        pending_run(0, &[true, true, true], &[None, Some(()), None]),
        0..1
    );
    assert_eq!(pending_run(0, &[true, false, true], &[None::<()>; 3]), 0..1);
    Ok(())
}
