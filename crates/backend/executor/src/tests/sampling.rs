use crate::{
    SAMPLE_DRAFT_WORDS, decode_sample_decisions, decode_sample_decisions_into, decode_sample_rows,
    device_sample_token, draft_sample_rows, greedy_argmax, pack_draft_rows_into,
    pack_sample_rows_into, verify_sample_rows, verify_target_decisions,
};
use infer_core::{Error, RequestId, Result, StageId, StateId};
use infer_ir::{ExecutionInput, ExecutionTask, Sampling};
use infer_kernel_api::abi::{SampleMode, SampleRow, SampleStatus};
use infer_sampling::{DraftTable, sampling_uniform};
use infer_speculation::{LaneDecision, TargetDecisions, verification_uniforms};

fn decode_task(
    id: u64,
    position: usize,
    generated_tokens: usize,
    sampling: Option<Sampling>,
) -> Result<ExecutionTask> {
    let plain_greedy = sampling.as_ref().is_some_and(Sampling::uses_plain_greedy);
    Ok(ExecutionTask {
        next_prefix: None,
        plain_greedy,
        publish_prefix: None,
        request: RequestId::new(id)?,
        state: StateId::new(id)?,
        tokens: ExecutionInput::Decode {
            token: 10,
            position,
        },
        sampling,
        generated_tokens,
        media: None,
        stage: StageId::ONE,
    })
}

fn warm_sampling(seed: u64) -> Sampling {
    Sampling {
        temperature: 0.7,
        top_k: Some(16),
        top_p: 0.9,
        seed,
        ..Sampling::default()
    }
}

fn f64_words(value: f64) -> (u32, u32) {
    let bits = value.to_bits();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Test splits f64 bit pattern into its low and high u32 halves"
    )]
    (bits as u32, (bits >> u32::BITS) as u32)
}

#[test]
fn decode_sample_rows_skips_without_warm_tasks_and_encodes_mixed_slots() -> Result<()> {
    let greedy = decode_task(1, 5, 2, Some(Sampling::default()))?;
    let penalized = decode_task(
        2,
        5,
        3,
        Some(Sampling {
            temperature: 0.8,
            presence_penalty: 0.5,
            ..Sampling::default()
        }),
    )?;
    let constrained = decode_task(3, 5, 4, None)?;
    let mut non_plain_greedy = decode_task(4, 5, 5, Some(Sampling::default()))?;
    non_plain_greedy.plain_greedy = false;
    assert!(
        decode_sample_rows(
            &[
                greedy.clone(),
                penalized.clone(),
                constrained.clone(),
                non_plain_greedy.clone(),
            ],
            &[(0, 0), (1, 1), (2, 2), (3, 3)],
        )?
        .is_none()
    );

    let warm = decode_task(5, 8, 11, Some(warm_sampling(77)))?;
    let tasks = [greedy, penalized, constrained, non_plain_greedy, warm];
    let participants = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 6)];
    let rows = decode_sample_rows(&tasks, &participants)?
        .ok_or_else(|| Error::invariant("expected warm decode sample rows"))?;
    assert_eq!(rows.len(), 7);
    assert_eq!(rows[0].mode, SampleMode::Skip.code());
    assert_eq!(rows[1].mode, SampleMode::Draw.code());
    assert_eq!((rows[1].uniform_low, rows[1].uniform_high), f64_words(0.0));
    assert_eq!(rows[2].mode, SampleMode::Skip.code());
    assert_eq!(rows[3].mode, SampleMode::Skip.code());
    assert_eq!(rows[4].mode, SampleMode::Skip.code());
    assert_eq!(rows[5].mode, SampleMode::Skip.code());
    assert_eq!(rows[6].mode, SampleMode::Draw.code());
    assert_eq!(rows[6].top_k, 16);
    assert_eq!(
        (rows[6].uniform_low, rows[6].uniform_high),
        f64_words(sampling_uniform(77, 5, 11))
    );
    Ok(())
}

#[test]
fn draft_sample_rows_uses_history_step_index_and_errors_on_unknown_state() -> Result<()> {
    let tasks = [
        decode_task(1, 10, 4, Some(Sampling::default()))?,
        decode_task(2, 20, 9, Some(warm_sampling(19)))?,
    ];
    let participants = [(0, 0), (1, 3)];
    assert!(
        draft_sample_rows(&tasks, &participants, &[0], 2, |_| Ok(10))?.is_none(),
        "greedy-only active set must not enable device sampling"
    );

    let rows = draft_sample_rows(&tasks, &participants, &[0, 1], 2, |state| {
        match state.get() {
            1 => Ok(10),
            2 => Ok(20),
            _ => Err(Error::invariant("missing state")),
        }
    })?
    .ok_or_else(|| Error::invariant("expected warm draft rows"))?;
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0].mode, SampleMode::Draw.code());
    assert_eq!(rows[1].mode, SampleMode::Skip.code());
    assert_eq!(rows[2].mode, SampleMode::Skip.code());
    assert_eq!(rows[3].mode, SampleMode::Draw.code());
    assert_eq!(
        (rows[3].uniform_low, rows[3].uniform_high),
        f64_words(sampling_uniform(19, 2, 20 + 2 + 1))
    );

    assert!(
        draft_sample_rows(&tasks, &participants, &[1], 0, |_| Err(Error::invariant(
            "unknown state"
        )))
        .is_err()
    );
    Ok(())
}

#[test]
fn verify_sample_rows_encodes_verify_and_bonus_lanes_and_rejects_empty_chain() -> Result<()> {
    let tasks = [
        decode_task(1, 12, 3, Some(Sampling::default()))?,
        decode_task(2, 30, 7, Some(warm_sampling(55)))?,
        decode_task(3, 15, 2, None)?,
    ];
    let participants = [(0, 0), (1, 2), (2, 1)];
    let candidates = vec![vec![10, 20, 30], vec![11, 21, 31], vec![12, 22]];
    let width = 3;
    // Only slot 2's first candidate was drawn; the second was chosen outright.
    let mut drafts = DraftTable::new(3 * width, 2);
    drafts.set(2 * width, [(21, 0.75), (9, 0.25)].into_iter())?;
    let rows = verify_sample_rows(
        &tasks,
        &participants,
        (&candidates, &drafts),
        width,
        |state| {
            Ok(match state.get() {
                1 => 12,
                2 => 30,
                _ => 15,
            })
        },
    )?
    .ok_or_else(|| Error::invariant("expected verify sample rows"))?;
    assert_eq!(rows.len(), 3 * width);

    // Slot 0 (greedy): all 3 lanes are greedy Draw rows.
    for row in &rows[..3] {
        assert_eq!(row.mode, SampleMode::Draw.code());
        assert_eq!((row.uniform_low, row.uniform_high), (0, 0));
    }
    // Slot 1 (constrained host): all lanes remain Skip.
    for row in &rows[width..2 * width] {
        assert_eq!(row.mode, SampleMode::Skip.code());
    }
    // Slot 2 (warm): lanes 0..2 verify candidates 21, 31; lane 2 draws bonus at generated_tokens=7.
    let base = 2 * width;
    for (offset, candidate) in [21u32, 31u32].into_iter().enumerate() {
        let row = rows[base + offset];
        let (acc, corr) = verification_uniforms(55, 2, 30 + offset + 1);
        assert_eq!(row.mode, SampleMode::Verify.code());
        assert_eq!(row.candidate, candidate);
        assert_eq!(row.support, if offset == 0 { 2 } else { 0 });
        assert_eq!((row.uniform_low, row.uniform_high), f64_words(acc));
        assert_eq!((row.correction_low, row.correction_high), f64_words(corr));
    }
    let bonus = rows[base + 2];
    assert_eq!(bonus.mode, SampleMode::Draw.code());
    assert_eq!(
        (bonus.uniform_low, bonus.uniform_high),
        f64_words(sampling_uniform(55, 2, 7))
    );

    let mut blocks = Vec::new();
    pack_draft_rows_into(&rows, &drafts, &mut blocks)?;
    assert_eq!(blocks.len(), rows.len() * SAMPLE_DRAFT_WORDS);
    let (tokens, probabilities) =
        blocks[base * SAMPLE_DRAFT_WORDS..][..SAMPLE_DRAFT_WORDS].split_at(SAMPLE_DRAFT_WORDS / 2);
    assert_eq!(tokens[..2], [21, 9]);
    assert_eq!(probabilities[..2], [0.75_f32.to_bits(), 0.25_f32.to_bits()]);
    pack_draft_rows_into(&rows[..base], &drafts, &mut blocks)?;
    assert!(blocks.is_empty(), "no lane was drawn from a distribution");

    // Empty chain for a warm participant fails cleanly.
    let empty_chain = vec![vec![10], vec![]];
    assert!(
        verify_sample_rows(
            &tasks[..2],
            &[(0, 0), (1, 1)],
            (&empty_chain, &DraftTable::default()),
            2,
            |_| Ok(4)
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn pack_and_decode_sample_decisions_handle_statuses_fallbacks_and_bounds() -> Result<()> {
    let warm = warm_sampling(9);
    let rows = [
        SampleRow::draw(&warm, 0.25)?,
        SampleRow::verify(&warm, 4, (0.2, 0.4))?,
        SampleRow::verify(&warm, 5, (0.3, 0.6))?,
        SampleRow::draw(&warm, 0.75)?,
        SampleRow::draw(&warm, 0.9)?,
        SampleRow::skip(),
        SampleRow::draw(&warm, 0.1)?,
    ];

    // Packing masks inactive lane 6 and pads lane 7 with Skip while reusing caller storage.
    let mut packed = vec![999u32; 3];
    pack_sample_rows_into(&rows, 8, |lane| lane != 6, &mut packed)?;
    assert_eq!(packed.len(), 8 * SampleRow::WORDS);
    assert_eq!(packed[0], SampleMode::Draw.code());
    assert_eq!(packed[6 * SampleRow::WORDS], SampleMode::Skip.code());
    assert_eq!(packed[7 * SampleRow::WORDS], SampleMode::Skip.code());
    assert!(pack_sample_rows_into(&rows, 4, |_| true, &mut packed).is_err());

    // Decode all statuses, counting only kernel Fallback/Invalid on active non-skip lanes.
    let words = [
        12,
        SampleStatus::Drawn.code(),
        999, // ignored for Accepted
        SampleStatus::Accepted.code(),
        19,
        SampleStatus::Replaced.code(),
        0,
        SampleStatus::Fallback.code(),
        0,
        SampleStatus::Invalid.code(),
        u32::MAX, // skipped row ignores raw device words
        u32::MAX,
        u32::MAX, // inactive lane ignores raw device words
        u32::MAX,
    ];
    let (decisions, fallbacks) = decode_sample_decisions(&rows, &words, 32, |lane| lane != 6)?;
    assert_eq!(
        decisions,
        vec![
            LaneDecision::Drawn(12),
            LaneDecision::Accepted,
            LaneDecision::Replaced(19),
            LaneDecision::Fallback,
            LaneDecision::Fallback,
            LaneDecision::Fallback,
            LaneDecision::Fallback,
        ]
    );
    assert_eq!(fallbacks, 2);

    // Reusable `_into` form clears previous entries and matches.
    let mut reused = vec![LaneDecision::Accepted; 2];
    let reused_fallbacks =
        decode_sample_decisions_into(&rows, &words, 32, |lane| lane != 6, &mut reused)?;
    assert_eq!(reused, decisions);
    assert_eq!(reused_fallbacks, 2);

    // Reject short word buffer, unknown status code, and out-of-vocab token.
    assert!(decode_sample_decisions(&rows, &words[..4], 32, |_| true).is_err());
    let bad_status = [1, u32::MAX];
    assert!(decode_sample_decisions(&rows[..1], &bad_status, 32, |_| true).is_err());
    let oob_drawn = [32, SampleStatus::Drawn.code()];
    assert!(decode_sample_decisions(&rows[..1], &oob_drawn, 32, |_| true).is_err());
    let oob_replaced = [32, SampleStatus::Replaced.code()];
    assert!(decode_sample_decisions(&rows[1..2], &oob_replaced, 32, |_| true).is_err());
    Ok(())
}

#[test]
fn device_sample_token_and_verify_target_decisions_validate_precedence() -> Result<()> {
    let decisions = [
        LaneDecision::Drawn(7),
        LaneDecision::Fallback,
        LaneDecision::Accepted,
        LaneDecision::Replaced(9),
    ];
    let greedy = [Some(1), None, Some(3), Some(4)];

    assert_eq!(
        device_sample_token(Some(&decisions), Some(&greedy), 0)?,
        Some(7)
    );
    assert_eq!(
        device_sample_token(Some(&decisions), Some(&greedy), 1)?,
        None
    );
    assert!(device_sample_token(Some(&decisions), None, 2).is_err());
    assert!(device_sample_token(Some(&decisions), None, 3).is_err());
    assert!(device_sample_token(Some(&decisions), None, 9).is_err());

    assert_eq!(device_sample_token(None, Some(&greedy), 0)?, Some(1));
    assert!(device_sample_token(None, Some(&greedy), 1).is_err());
    assert_eq!(device_sample_token(None, None, 0)?, None);

    assert_eq!(
        verify_target_decisions(Some(&greedy), Some(&decisions), 1..3),
        TargetDecisions::Sampled(&decisions[1..3])
    );
    assert_eq!(
        verify_target_decisions(Some(&greedy), None, 0..2),
        TargetDecisions::Greedy(&greedy[0..2])
    );
    assert_eq!(
        verify_target_decisions(None, None, 0..0),
        TargetDecisions::Host
    );
    Ok(())
}

#[test]
fn greedy_argmax_uses_total_order_lowest_index_and_rejects_invalid_logits() -> Result<()> {
    // +0.0 strictly beats -0.0 under IEEE-754 total_cmp, and lowest index wins exact ties.
    assert_eq!(greedy_argmax(&[-0.0, 0.0, 0.0])?, 1);
    assert_eq!(greedy_argmax(&[-3.0, -1.5, -1.5, -2.0])?, 1);
    assert_eq!(greedy_argmax(&[4.0, 4.0, 1.0])?, 0);

    assert!(greedy_argmax(&[]).is_err());
    assert!(greedy_argmax(&[0.0, f32::NAN]).is_err());
    assert!(greedy_argmax(&[0.0, f32::INFINITY]).is_err());
    assert!(greedy_argmax(&[f32::NEG_INFINITY, 0.0]).is_err());
    Ok(())
}
