use crate::{
    SavedRecord, SequenceRecord, check_ownership, check_saved_record, check_saved_tokens,
    has_media_prefix_keys,
};
use infer_core::{ErrorCode, RequestId, Result, SessionId, StageId, StateId};
use infer_ir::{
    ExecutionInput, ExecutionTask, MediaItem, MediaPlan, Modality, OutputReadout, TokenBuffer,
};

const VOCABULARY: usize = 100;

fn task(tokens: ExecutionInput) -> ExecutionTask {
    ExecutionTask {
        next_prefix: None,
        plain_greedy: false,
        publish_prefix: None,
        request: RequestId::ONE,
        state: StateId::ONE,
        tokens,
        sampling: None,
        generated_tokens: 0,
        media: None,
        stage: StageId::ONE,
    }
}

fn record(tokens: &[u32], capacity: usize, readout: OutputReadout) -> SequenceRecord {
    SequenceRecord {
        tokens: tokens.to_vec(),
        ..SequenceRecord::new(capacity, readout)
    }
}

#[test]
fn a_task_must_continue_the_record_it_names() -> Result<()> {
    let sequence = record(&[1, 2], 4, OutputReadout::Full);
    let decode = |position, token| task(ExecutionInput::Decode { position, token });
    sequence.admit(&decode(2, 9), 1, VOCABULARY)?;
    sequence.admit(&task(vec![1, 2, 3, 4].into()), 2, VOCABULARY)?;

    for (name, task, count) in [
        ("stale cursor", decode(1, 9), 1),
        ("cursor ahead", decode(3, 9), 1),
        ("unknown token", decode(2, 100), 1),
        ("other history", task(vec![1, 7, 3].into()), 1),
        ("nothing new", task(vec![1, 2].into()), 0),
        ("planned count differs", task(vec![1, 2, 3, 4].into()), 1),
        ("past capacity", task(vec![1, 2, 3, 4, 5].into()), 3),
    ] {
        assert!(sequence.admit(&task, count, VOCABULARY).is_err(), "{name}");
    }
    Ok(())
}

#[test]
fn a_restarted_record_keeps_nothing_of_the_last_sequence() -> Result<()> {
    let mut reused = record(&[1, 2], 4, OutputReadout::Full);
    reused.session = Some(SessionId::new(7)?);
    reused.restart(8, OutputReadout::Logits);
    assert_eq!(reused, SequenceRecord::new(8, OutputReadout::Logits));
    Ok(())
}

#[test]
fn a_full_readout_must_have_been_reserved() -> Result<()> {
    let full = task(vec![1].into());
    assert_eq!(full.tokens.readout(), OutputReadout::Full);
    record(&[], 4, OutputReadout::Full).admit(&full, 1, VOCABULARY)?;
    let compact = record(&[], 4, OutputReadout::Logits);
    assert!(compact.admit(&full, 1, VOCABULARY).is_err());
    Ok(())
}

#[test]
fn ownership_requires_the_same_states_with_the_same_cursors() -> Result<()> {
    let (first, second) = (StateId::ONE, StateId::new(2)?);
    let held = |id| match id {
        id if id == first => Some((8, 3)),
        id if id == second => Some((16, 0)),
        _ => None,
    };
    check_ownership(&[(second, 16, 0), (first, 8, 3)], 2, held)?;
    check_ownership(&[], 0, held)?;

    for (name, claims) in [
        ("missing state", vec![(first, 8, 3)]),
        ("repeated state", vec![(first, 8, 3), (first, 8, 3)]),
        (
            "foreign state",
            vec![(first, 8, 3), (StateId::new(3)?, 16, 0)],
        ),
        ("other capacity", vec![(first, 9, 3), (second, 16, 0)]),
        ("other cursor", vec![(first, 8, 4), (second, 16, 0)]),
    ] {
        let error = check_ownership(&claims, 2, held).expect_err(name);
        assert_eq!(error.code, ErrorCode::Invariant, "{name}");
    }
    Ok(())
}

#[test]
fn saved_tokens_must_fit_their_reservation_and_vocabulary() -> Result<()> {
    check_saved_tokens(2, &[0, 99], VOCABULARY)?;
    check_saved_tokens(1, &[], VOCABULARY)?;
    assert!(check_saved_tokens(0, &[], VOCABULARY).is_err());
    assert!(check_saved_tokens(1, &[1, 2], VOCABULARY).is_err());
    assert!(check_saved_tokens(2, &[100], VOCABULARY).is_err());
    Ok(())
}

#[test]
fn saved_record_rejects_media_prompt_len_past_history() -> Result<()> {
    check_saved_record(
        SavedRecord {
            capacity: 4,
            tokens: &[1, 2, 3],
            media_prompt_len: 0,
        },
        VOCABULARY,
    )?;
    check_saved_record(
        SavedRecord {
            capacity: 4,
            tokens: &[1, 2, 3],
            media_prompt_len: 3,
        },
        VOCABULARY,
    )?;
    let past_history = check_saved_record(
        SavedRecord {
            capacity: 4,
            tokens: &[1, 2, 3],
            media_prompt_len: 4,
        },
        VOCABULARY,
    )
    .expect_err("media_prompt_len past history must fail");
    assert_eq!(past_history.code, ErrorCode::InvalidInput);
    let empty_history = check_saved_record(
        SavedRecord {
            capacity: 4,
            tokens: &[],
            media_prompt_len: 1,
        },
        VOCABULARY,
    )
    .expect_err("nonzero media_prompt_len on empty history must fail");
    assert_eq!(empty_history.code, ErrorCode::InvalidInput);
    Ok(())
}

#[test]
fn checkpointable_record_and_saved_tokens_reject_media_tagged_prefix_keys() -> Result<()> {
    let prompt = TokenBuffer::from(vec![1, 2, 3, 4]);
    let plan = MediaPlan::from_items(
        &prompt,
        [(
            MediaItem {
                modality: Modality::Image,
                pixels: vec![1.0_f32; 4].into(),
                grid: (1, 2, 2),
                span: 1..3,
            },
            "sha256:record-media-prefix",
        )],
    )?;
    assert!(!has_media_prefix_keys(&[0, 1, 99]));
    assert!(has_media_prefix_keys(plan.identity()));

    record(&[1, 2], 4, OutputReadout::Logits).check_checkpointable(VOCABULARY)?;

    let media_error = record(plan.identity(), 8, OutputReadout::Logits)
        .check_checkpointable(VOCABULARY)
        .expect_err("media-tagged prefix keys must fail at capture time");
    assert_eq!(media_error.code, ErrorCode::Unsupported);

    let oov_error = record(&[1, 100], 4, OutputReadout::Logits)
        .check_checkpointable(VOCABULARY)
        .expect_err("out-of-vocabulary non-media token must fail as invariant");
    assert_eq!(oov_error.code, ErrorCode::Invariant);

    let zero_cap_error = record(&[], 0, OutputReadout::Logits)
        .check_checkpointable(VOCABULARY)
        .expect_err("zero capacity live record must fail as invariant");
    assert_eq!(zero_cap_error.code, ErrorCode::Invariant);

    let restore_tokens = check_saved_tokens(8, plan.identity(), VOCABULARY)
        .expect_err("restore must reject media-tagged prefix keys");
    assert_eq!(restore_tokens.code, ErrorCode::InvalidInput);

    let restore_record = check_saved_record(
        SavedRecord {
            capacity: 8,
            tokens: plan.identity(),
            media_prompt_len: 3,
        },
        VOCABULARY,
    )
    .expect_err("saved record restore must reject media-tagged prefix keys");
    assert_eq!(restore_record.code, ErrorCode::InvalidInput);
    Ok(())
}
