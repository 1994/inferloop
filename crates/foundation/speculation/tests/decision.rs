use infer_core::{ErrorCode, RequestId, Result, StateId};
use infer_ir::{ExecutionInput, ExecutionTask, Sampling};
use infer_speculation::{ProposalGate, TargetChoices, Timeline, Verdict, decide};

const VOCABULARY: usize = 16;
const EOS: u32 = 13;

fn greedy() -> Sampling {
    Sampling {
        eos_token: Some(EOS),
        ..Sampling::default()
    }
}

fn decode(token: u32, position: usize, sampling: Option<Sampling>) -> Result<ExecutionTask> {
    Ok(ExecutionTask {
        plain_greedy: true,
        publish_prefix: false,
        request: RequestId::new(7)?,
        state: StateId::ONE,
        tokens: ExecutionInput::Decode { position, token },
        sampling,
        media: None,
    })
}

/// One logits row per lane whose maximum is the listed token.
fn rows(argmax: &[u32]) -> Vec<Vec<f32>> {
    argmax
        .iter()
        .map(|&token| {
            let mut row = vec![0.0; VOCABULARY];
            row[token as usize] = 1.0;
            row
        })
        .collect()
}

const fn gate(position: usize, aligned: bool) -> ProposalGate {
    ProposalGate {
        depth: 3,
        lanes: 4,
        position,
        capacity: 32,
        aligned,
    }
}

#[test]
fn a_draft_proposes_only_when_aligned_greedy_and_after_a_committed_token() {
    let sampling = greedy();
    assert_eq!(gate(5, true).candidates(Some(&sampling)), 3);
    assert_eq!(gate(5, false).candidates(Some(&sampling)), 0);
    assert_eq!(gate(0, true).candidates(Some(&sampling)), 0);
    assert_eq!(gate(5, true).candidates(None), 0);
    let warm = Sampling {
        temperature: 0.7,
        ..greedy()
    };
    assert_eq!(gate(5, true).candidates(Some(&warm)), 0);
    // Two positions left after the submitted token at 29 of 32.
    assert_eq!(gate(29, true).candidates(Some(&sampling)), 2);
}

#[test]
fn a_fixed_width_program_speculates_only_when_its_whole_chain_fits() {
    let sampling = greedy();
    assert!(gate(28, true).fills_lanes(Some(&sampling)));
    assert!(!gate(29, true).fills_lanes(Some(&sampling)));
    assert!(!gate(0, true).fills_lanes(Some(&sampling)));
    assert!(!gate(5, false).fills_lanes(Some(&sampling)));
    let single = ProposalGate {
        lanes: 1,
        ..gate(5, true)
    };
    assert!(!single.fills_lanes(Some(&sampling)));
}

#[test]
fn device_selection_keeps_the_agreeing_prefix_and_reports_the_target_token() -> Result<()> {
    let task = decode(10, 3, Some(greedy()))?;
    let mut history = vec![1, 2, 3];
    let mut timeline = Timeline::default();
    let selected = [Some(11), Some(12), Some(9), Some(5)];
    let verdict = decide(
        &task,
        &mut history,
        Some(&mut timeline),
        TargetChoices {
            chain: &[10, 11, 12, 14],
            selected: Some(&selected),
            logits: |_| -> &[f32] { &[] },
        },
    )?;
    assert_eq!(
        verdict,
        Verdict {
            accepted: vec![11, 12],
            next_token: Some(9),
        }
    );
    assert_eq!(verdict.next_lane(), 2);
    assert_eq!(history, [1, 2, 3, 10, 11, 12]);
    Ok(())
}

#[test]
fn host_sampling_reads_each_lane_and_leaves_the_replacement_to_the_output_stage() -> Result<()> {
    let task = decode(10, 2, Some(greedy()))?;
    let mut history = vec![1, 2];
    let mut timeline = Timeline::default();
    let logits = rows(&[11, 7, 4]);
    let verdict = decide(
        &task,
        &mut history,
        Some(&mut timeline),
        TargetChoices {
            chain: &[10, 11, 12],
            selected: None,
            logits: |lane| logits[lane].as_slice(),
        },
    )?;
    assert_eq!(verdict.accepted, [11]);
    assert_eq!(verdict.next_token, None);
    assert_eq!(verdict.next_lane(), 1);
    assert_eq!(history, [1, 2, 10, 11]);
    Ok(())
}

#[test]
fn an_end_token_stops_acceptance() -> Result<()> {
    let task = decode(10, 0, Some(greedy()))?;
    let mut history = Vec::new();
    let logits = rows(&[EOS, 12, 4]);
    let verdict = decide(
        &task,
        &mut history,
        Some(&mut Timeline::default()),
        TargetChoices {
            chain: &[10, EOS, 12],
            selected: None,
            logits: |lane| logits[lane].as_slice(),
        },
    )?;
    assert_eq!(verdict.accepted, [EOS]);
    Ok(())
}

#[test]
fn a_sequence_without_a_draft_commits_only_its_submitted_token() -> Result<()> {
    let task = decode(10, 1, Some(greedy()))?;
    let mut history = vec![4];
    let logits = rows(&[11, 12]);
    let verdict = decide(
        &task,
        &mut history,
        None,
        TargetChoices {
            chain: &[10, 11],
            selected: None,
            logits: |lane| logits[lane].as_slice(),
        },
    )?;
    assert_eq!(verdict.accepted, []);
    assert_eq!(history, [4, 10]);
    Ok(())
}

#[test]
fn device_selection_is_rejected_for_sampling_it_cannot_reproduce() -> Result<()> {
    let penalized = Sampling {
        repetition_penalty: 1.3,
        ..greedy()
    };
    let task = decode(10, 0, Some(penalized))?;
    let mut history = Vec::new();
    let error = decide(
        &task,
        &mut history,
        Some(&mut Timeline::default()),
        TargetChoices {
            chain: &[10, 11],
            selected: Some(&[Some(11), Some(12)]),
            logits: |_| -> &[f32] { &[] },
        },
    )
    .err()
    .map(|error| error.code);
    assert_eq!(error, Some(ErrorCode::InvalidInput));
    assert!(history.is_empty(), "a rejected step commits nothing");
    Ok(())
}

#[test]
fn a_selection_missing_a_lane_is_an_invariant_failure() -> Result<()> {
    let task = decode(10, 0, Some(greedy()))?;
    let error = decide(
        &task,
        &mut Vec::new(),
        Some(&mut Timeline::default()),
        TargetChoices {
            chain: &[10, 11, 12],
            selected: Some(&[Some(11), None, Some(4)]),
            logits: |_| -> &[f32] { &[] },
        },
    )
    .err()
    .map(|error| error.code);
    assert_eq!(error, Some(ErrorCode::Invariant));
    Ok(())
}

#[test]
fn the_first_decode_step_anchors_the_generated_history_until_reset() -> Result<()> {
    let sampling = greedy();
    let mut timeline = Timeline::default();
    assert!(timeline.sampler(&sampling, 1, &[1, 2]).is_err());
    assert_eq!(timeline.anchor(2), 2);
    assert_eq!(timeline.anchor(5), 2, "a later step keeps the first anchor");
    assert!(timeline.sampler(&sampling, 1, &[1]).is_err());
    let mut sampler = timeline.sampler(&sampling, 1, &[1, 2, 3])?;
    assert_eq!(sampler.pick(&rows(&[6])[0], 3, &[])?, 6);
    timeline.reset();
    assert_eq!(timeline.anchor(5), 5);
    Ok(())
}
