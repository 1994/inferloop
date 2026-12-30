use crate::{
    SpeculationSession, TargetRollback, VerifyTransition, committed_len_after_verify,
    draft_ingest_skip, draft_window_end, settle_verify, unaccepted_tail, verified_model_output,
    window_boundary,
};
use infer_core::{RequestId, Result, StateId};
use infer_ir::{ExecutionInput, ExecutionTask, OutputReadout, Sampling, TokenBuffer};
use infer_sampling::DraftLanes;
use infer_speculation::{TargetChoices, TargetDecisions};

/// A chain whose lanes the host decides from `logits`.
fn host_lanes<'a, L: Fn(usize) -> &'a [f32]>(chain: &'a [u32], logits: L) -> TargetChoices<'a, L> {
    TargetChoices {
        chain,
        drafts: DraftLanes::default(),
        decided: TargetDecisions::Host,
        logits,
    }
}

fn decode_task(token: u32, position: usize, sampling: Option<Sampling>) -> ExecutionTask {
    ExecutionTask {
        next_prefix: None,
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
    let verdict = session.settle(&task, &mut history, host_lanes(&chain, |i| &lanes[i]))?;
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
    let verdict = session.settle(&task, &mut history, host_lanes(&chain, |i| &lanes[i]))?;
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
    let verdict = session.settle(&task, &mut history, host_lanes(&chain, |i| &lanes[i]))?;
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
    let verdict = session.settle(
        &task,
        &mut history,
        host_lanes(&chain, |i| &target_lanes[i]),
    )?;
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
        next_prefix: None,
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
        let _ = session.settle(&task, &mut history, host_lanes(&chain, |i| &miss[i]))?;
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

#[test]
fn settle_verify_rollback_plan_and_verified_output_cover_all_paths() -> Result<()> {
    let task = decode_task(10, 5, Some(greedy_sampling()));
    let chain = [10, 20, 30];

    // Full acceptance: no rollback lanes, so recurrent models still truncate KV directly.
    let mut session = SpeculationSession::new(2);
    let mut history = vec![1, 2, 3, 4, 5];
    let lanes = [one_hot(32, 20), one_hot(32, 30), one_hot(32, 4)];
    let (verdict, transition) = settle_verify(
        Some(&mut session),
        &task,
        &mut history,
        TargetChoices {
            chain: &chain,
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Host,
            logits: |i| &lanes[i],
        },
    )?;
    assert_eq!(
        transition,
        VerifyTransition {
            start_position: 5,
            proposed: 2,
            accepted: 2,
            next_lane: 2,
            committed_tokens: 3,
            committed_len: 8,
            rollback_lanes: 0,
        }
    );
    assert_eq!(
        transition.target_rollback(true),
        TargetRollback::TruncateKv { committed_len: 8 }
    );
    let out = verified_model_output(verdict, |lane| lanes[lane].clone());
    assert_eq!(out.tokens, [20, 30]);
    assert_eq!(out.next_token, None);
    assert_eq!(out.logits, lanes[2]);

    // Partial acceptance with recurrent state requires snapshot restore + accepted prefix replay.
    let mut history = vec![1, 2, 3, 4, 5];
    let partial_lanes = [one_hot(32, 20), one_hot(32, 7), one_hot(32, 4)];
    let (verdict, partial) = settle_verify(
        Some(&mut session),
        &task,
        &mut history,
        TargetChoices {
            chain: &chain,
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Host,
            logits: |i| &partial_lanes[i],
        },
    )?;
    assert_eq!(partial.rollback_lanes, 1);
    assert_eq!(
        partial.target_rollback(true),
        TargetRollback::ReplayAccepted {
            start_position: 5,
            committed_len: 7,
            committed_tokens: 2,
        }
    );
    assert_eq!(
        partial.target_rollback(false),
        TargetRollback::TruncateKv { committed_len: 7 }
    );
    let _ = verdict;

    // Device-decided greedy next_token skips reading fallback logits.
    let mut history = vec![1, 2, 3, 4, 5];
    let greedy_tokens = [Some(20), Some(7), Some(4)];
    let (verdict, _) = settle_verify(
        Some(&mut session),
        &task,
        &mut history,
        TargetChoices {
            chain: &chain,
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Greedy(&greedy_tokens),
            logits: |_| &[],
        },
    )?;
    let out = verified_model_output(verdict, |_| vec![99.0]);
    assert_eq!(out.next_token, Some(7));
    assert_eq!(out.logits, [] as [f32; 0]);

    // Without a session, settle_verify commits only the submitted token and accepts no candidates.
    let mut history = vec![1, 2, 3, 4, 5];
    let (verdict, no_session) = settle_verify(
        None,
        &task,
        &mut history,
        TargetChoices {
            chain: &chain,
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Host,
            logits: |i| &lanes[i],
        },
    )?;
    assert_eq!(verdict.accepted, [] as [u32; 0]);
    assert_eq!(no_session.committed_tokens, 1);
    assert_eq!(no_session.rollback_lanes, 2);
    assert_eq!(history, [1, 2, 3, 4, 5, 10]);
    Ok(())
}

#[test]
fn session_fixed_lanes_sampler_with_hidden_and_reset_tracking() -> Result<()> {
    let sampling = greedy_sampling();
    let task = decode_task(10, 4, Some(sampling.clone()));
    let mut session = SpeculationSession::new(3);
    session.set_draft_position(4);
    session.set_last_hidden(vec![0.5, -0.25]);

    assert_eq!(session.draft_candidates_for_lanes(&task, 4, 16, 4, true), 3);
    assert_eq!(session.draft_candidates_for_lanes(&task, 4, 6, 4, true), 1);
    assert_eq!(
        session.draft_candidates_for_lanes(&task, 4, 16, 4, false),
        0
    );

    // sampler_with_hidden borrows timeline and retained hidden state simultaneously.
    let history = [1, 2, 3, 4];
    let (mut sampler, hidden) = session.sampler_with_hidden(&sampling, 1, &history)?;
    assert_eq!(hidden, &[0.5, -0.25]);
    assert_eq!(sampler.pick(&one_hot(16, 9), 5, &[])?, 9);

    // reset_tracking clears cooldown and anchor while preserving draft_position and last_hidden.
    session.set_breakeven(1.5);
    assert_eq!(session.adaptive().breakeven_accepted(), 1.5);
    session.reset_tracking();
    assert_eq!(session.draft_position(), 4);
    assert_eq!(session.last_hidden(), &[0.5, -0.25]);
    Ok(())
}

#[test]
fn draft_ingest_skip_and_window_end_cover_ring_windows_and_boundaries() {
    assert_eq!(draft_ingest_skip(0, 512, 0), 0);
    assert_eq!(draft_ingest_skip(0, 2048, 10_000), 2048);
    assert_eq!(draft_ingest_skip(18_432, 2048, 18_888), 456);
    assert_eq!(draft_ingest_skip(20_480, 520, 18_888), 0);

    // Explicit boundary ahead of chunk_end caps target; past boundary falls back to total_end.
    assert_eq!(draft_window_end(Some(4096), 2048, 10_000, None), 4096);
    assert_eq!(draft_window_end(Some(1024), 2048, 10_000, None), 10_000);
    // Opportunistic granularity snaps to next multiple strictly below total/boundary.
    assert_eq!(draft_window_end(None, 1024, 10_000, Some(4096)), 4096);
    assert_eq!(draft_window_end(None, 5120, 10_000, Some(4096)), 8192);
    assert_eq!(draft_window_end(None, 9000, 10_000, Some(4096)), 10_000);
}

/// A prompt's last snapshot sits a few rows before its end, often one task after the chunk that
/// starts the draft window it copies.
#[test]
fn a_task_before_the_last_boundary_keeps_the_rows_its_snapshot_copies() {
    const RING: usize = 2048;
    for (total, boundary) in [(24_156, 24_128), (24_421, 24_416), (23_898, 23_872)] {
        let mut kept = vec![false; total];
        for (start, end) in [(20_480, 22_528), (22_528, total)] {
            let publish = (start + 1..=end).contains(&boundary).then_some(boundary);
            let next = (boundary > end).then_some(boundary);
            let ahead = window_boundary(publish, next, end);
            let window_end = draft_window_end(ahead, end, total, Some(4096));
            let skip = draft_ingest_skip(start, end - start, window_end - RING);
            kept[start + skip..end].fill(true);
        }
        assert!(kept[boundary - RING..boundary].iter().all(|&row| row));
        // A chunk that stops exactly at the boundary fills the whole window by itself.
        let ahead = window_boundary(Some(boundary), Some(boundary + 1), boundary);
        assert_eq!(draft_window_end(ahead, boundary, total, None), boundary);
    }
}
