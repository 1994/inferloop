use crate::{SpeculationSession, committed_len_after_verify, unaccepted_tail};
use infer_core::{RequestId, Result, StateId};
use infer_ir::{ExecutionInput, ExecutionTask, OutputReadout, Sampling, TokenBuffer};
use infer_speculation::TargetDecisions;

fn decode_task(token: u32, position: usize, sampling: Option<Sampling>) -> ExecutionTask {
    ExecutionTask {
        plain_greedy: sampling
            .as_ref()
            .is_some_and(|params| params.temperature == 0.0),
        publish_prefix: None,
        request: RequestId::ONE,
        state: StateId::ONE,
        tokens: ExecutionInput::Decode { token, position },
        sampling,
        generated_tokens: 0,
        media: None,
        stage: infer_core::StageId::ONE,
    }
}

fn greedy_sampling() -> Sampling {
    Sampling {
        temperature: 0.0,
        ..Sampling::default()
    }
}

fn one_hot(vocab: usize, winner: usize) -> Vec<f32> {
    let mut logits = vec![-10.0_f32; vocab];
    logits[winner] = 10.0;
    logits
}

#[test]
fn settle_greedy_full_partial_and_zero_acceptance() -> Result<()> {
    // Full acceptance: submitted=10, candidates=[20, 30] both match argmax.
    let mut session = SpeculationSession::new(2);
    let mut history = vec![1, 2, 3, 4, 5];
    let task = decode_task(10, 5, Some(greedy_sampling()));
    let chain = [10, 20, 30];
    let lanes = [one_hot(64, 20), one_hot(64, 30), one_hot(64, 40)];
    let verdict = session.settle(&task, &mut history, &chain, TargetDecisions::Host, |i| {
        &lanes[i]
    })?;
    assert_eq!(verdict.accepted, [20, 30]);
    assert_eq!(verdict.next_lane(), 2);
    assert_eq!(history, [1, 2, 3, 4, 5, 10, 20, 30]);
    assert_eq!(unaccepted_tail(chain.len(), verdict.accepted.len()), 0);
    assert_eq!(committed_len_after_verify(5, verdict.accepted.len()), 8);

    // Partial acceptance: first candidate matches, second mismatches.
    let mut session = SpeculationSession::new(2);
    let mut history = vec![1, 2, 3];
    let task = decode_task(10, 3, Some(greedy_sampling()));
    let lanes = [one_hot(64, 20), one_hot(64, 9), one_hot(64, 40)];
    let verdict = session.settle(&task, &mut history, &chain, TargetDecisions::Host, |i| {
        &lanes[i]
    })?;
    assert_eq!(verdict.accepted, [20]);
    assert_eq!(verdict.next_lane(), 1);
    assert_eq!(history, [1, 2, 3, 10, 20]);
    assert_eq!(unaccepted_tail(chain.len(), verdict.accepted.len()), 1);
    assert_eq!(committed_len_after_verify(3, verdict.accepted.len()), 5);

    // Zero acceptance: first candidate mismatches.
    let mut session = SpeculationSession::new(2);
    let mut history = vec![1, 2];
    let task = decode_task(10, 2, Some(greedy_sampling()));
    let lanes = [one_hot(64, 7), one_hot(64, 30), one_hot(64, 40)];
    let verdict = session.settle(&task, &mut history, &chain, TargetDecisions::Host, |i| {
        &lanes[i]
    })?;
    assert_eq!(verdict.accepted, [] as [u32; 0]);
    assert_eq!(verdict.next_lane(), 0);
    assert_eq!(history, [1, 2, 10]);
    assert_eq!(unaccepted_tail(chain.len(), verdict.accepted.len()), 2);
    assert_eq!(committed_len_after_verify(2, verdict.accepted.len()), 3);
    Ok(())
}

#[test]
fn stochastic_pick_draft_token_matches_settle_acceptance() -> Result<()> {
    let sampling = Sampling {
        temperature: 1.0,
        seed: 42,
        ..Sampling::default()
    };
    let history_base = vec![1, 2, 3, 4];
    let draft_logits = one_hot(32, 12);
    let mut session = SpeculationSession::new(1);
    session.set_draft_position(history_base.len());
    let task = decode_task(7, history_base.len(), Some(sampling));
    let candidate = session.pick_draft_token(&task, &history_base, &draft_logits, 0, &[])?;
    assert_eq!(candidate, 12);

    let chain = [7, candidate];
    let target_lanes = [one_hot(32, 12), one_hot(32, 19)];
    let mut history = history_base;
    let verdict = session.settle(&task, &mut history, &chain, TargetDecisions::Host, |i| {
        &target_lanes[i]
    })?;
    assert_eq!(verdict.accepted, [12]);
    assert_eq!(verdict.next_lane(), 1);
    assert_eq!(history, [1, 2, 3, 4, 7, 12]);
    Ok(())
}

#[test]
fn draft_candidates_enforces_alignment_capacity_cooldown_and_reset() -> Result<()> {
    let sampling = Some(greedy_sampling());

    // Depth 0 stays disabled.
    let mut disabled = SpeculationSession::new(0);
    assert_eq!(
        disabled.draft_candidates(&decode_task(1, 4, sampling.clone()), 4, 16, 1),
        0
    );

    let mut session = SpeculationSession::new(3);
    // Unaligned draft cursor disables proposals.
    assert_eq!(
        session.draft_candidates(&decode_task(1, 4, sampling.clone()), 4, 16, 1),
        0
    );
    session.set_draft_position(4);

    // Prefill never proposes.
    let buffer = TokenBuffer::from(vec![1, 2, 3, 4]);
    let prefill = ExecutionTask {
        plain_greedy: false,
        publish_prefix: None,
        request: RequestId::ONE,
        state: StateId::ONE,
        tokens: ExecutionInput::Prefill {
            span: buffer.span(0..buffer.len())?,
            readout: OutputReadout::Logits,
        },
        sampling: sampling.clone(),
        generated_tokens: 0,
        media: None,
        stage: infer_core::StageId::ONE,
    };
    assert_eq!(session.draft_candidates(&prefill, 4, 16, 1), 0);
    // Missing sampling disables proposals.
    assert_eq!(
        session.draft_candidates(&decode_task(1, 4, None), 4, 16, 1),
        0
    );
    // Room left in sequence caps candidates: capacity 6 - (position 4 + 1) = 1.
    assert_eq!(
        session.draft_candidates(&decode_task(1, 4, sampling.clone()), 4, 6, 1),
        1
    );
    // Full depth available when room permits.
    assert_eq!(
        session.draft_candidates(&decode_task(1, 4, sampling.clone()), 4, 16, 1),
        3
    );

    // Repeated zero-acceptance steps trigger adaptive cooldown.
    let chain = [10, 20, 30];
    let miss = [one_hot(32, 0), one_hot(32, 0), one_hot(32, 0)];
    for step in 0..8 {
        let mut history = vec![1; 4 + step];
        let task = decode_task(10, history.len(), sampling.clone());
        let _ = session.settle(&task, &mut history, &chain, TargetDecisions::Host, |i| {
            &miss[i]
        })?;
    }
    assert!(session.adaptive().in_cooldown());
    assert_eq!(
        session.draft_candidates(&decode_task(1, 4, sampling.clone()), 4, 16, 1),
        0
    );

    // Reset clears cooldown, draft cursor, and retained hidden state.
    session.set_last_hidden(vec![1.0, 2.0]);
    session.reset();
    assert!(!session.adaptive().in_cooldown());
    assert_eq!(session.draft_position(), 0);
    assert_eq!(session.last_hidden(), [] as [f32; 0]);
    session.set_draft_position(4);
    assert_eq!(
        session.draft_candidates(&decode_task(1, 4, sampling), 4, 16, 1),
        3
    );
    Ok(())
}
