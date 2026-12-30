use infer_core::{ErrorCode, RequestId, Result, StateId};
use infer_ir::{ExecutionInput, ExecutionTask, Sampling};
use infer_sampling::{DraftLanes, DraftTable, sampling_uniform};
use infer_speculation::{
    AdaptiveSpeculation, LaneDecision, ProposalGate, SharedProposal, StepTimingCalibrator,
    TargetChoices, TargetDecisions, Timeline, Verdict, decide, draft_uniform, settle_shared,
    verification_uniforms,
};
use std::cell::RefCell;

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
        next_prefix: None,
        generated_tokens: 0,
        plain_greedy: true,
        publish_prefix: None,
        request: RequestId::new(7)?,
        state: StateId::ONE,
        tokens: ExecutionInput::Decode { position, token },
        sampling,
        media: None,
        stage: infer_core::StageId::ONE,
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
fn a_draft_proposes_when_aligned_after_a_committed_token_for_valid_temperatures() {
    let sampling = greedy();
    assert_eq!(gate(5, true).candidates(Some(&sampling)), 3);
    assert_eq!(gate(5, false).candidates(Some(&sampling)), 0);
    assert_eq!(gate(0, true).candidates(Some(&sampling)), 0);
    assert_eq!(gate(5, true).candidates(None), 0);
    let warm = Sampling {
        temperature: 0.7,
        ..greedy()
    };
    assert_eq!(gate(5, true).candidates(Some(&warm)), 3);
    let negative = Sampling {
        temperature: -0.5,
        ..greedy()
    };
    assert_eq!(gate(5, true).candidates(Some(&negative)), 0);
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
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Greedy(&selected),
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
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Host,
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
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Host,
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
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Host,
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
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Greedy(&[Some(11), Some(12)]),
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
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Greedy(&[Some(11), None, Some(4)]),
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

#[test]
fn stochastic_verification_accepts_peaked_candidates_and_returns_residual_replacement() -> Result<()>
{
    let warm = Sampling {
        temperature: 0.7,
        top_p: 0.95,
        seed: 42,
        ..greedy()
    };
    let mut task = decode(10, 2, Some(warm))?;
    task.plain_greedy = false;
    let mut history = vec![1, 2];
    let mut timeline = Timeline::default();
    // Lane 0 peaks strongly at 11 (p ~= 1.0 -> accepted); lane 1 peaks strongly at 7
    // (candidate 12 has p ~= 0.0 -> rejected with exact residual replacement 7).
    let mut lane0 = vec![-100.0; VOCABULARY];
    lane0[11] = 20.0;
    let mut lane1 = vec![-100.0; VOCABULARY];
    lane1[7] = 20.0;
    let lane2 = vec![0.0; VOCABULARY];
    let logits = [lane0, lane1, lane2];
    let verdict = decide(
        &task,
        &mut history,
        Some(&mut timeline),
        TargetChoices {
            chain: &[10, 11, 12],
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Host,
            logits: |lane| logits[lane].as_slice(),
        },
    )?;
    assert_eq!(verdict.accepted, [11]);
    assert_eq!(verdict.next_token, Some(7));
    assert_eq!(verdict.next_lane(), 1);
    assert_eq!(history, [1, 2, 10, 11]);

    // When all stochastic candidates are accepted, `next_token` stays `None` so the output stage
    // samples the bonus token from the final verify lane.
    let mut full_history = vec![1, 2];
    let mut full_timeline = Timeline::default();
    let mut full_lane1 = vec![-100.0; VOCABULARY];
    full_lane1[12] = 20.0;
    let full_logits = [logits[0].clone(), full_lane1, logits[2].clone()];
    let full_verdict = decide(
        &task,
        &mut full_history,
        Some(&mut full_timeline),
        TargetChoices {
            chain: &[10, 11, 12],
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Host,
            logits: |lane| full_logits[lane].as_slice(),
        },
    )?;
    assert_eq!(full_verdict.accepted, [11, 12]);
    assert_eq!(full_verdict.next_token, None);
    assert_eq!(full_verdict.next_lane(), 2);
    Ok(())
}

#[test]
fn adaptive_speculation_cools_down_on_low_yield_and_recovers_on_good_probe() -> Result<()> {
    assert!(AdaptiveSpeculation::new(-0.1).is_err());
    assert!(AdaptiveSpeculation::new(f64::NAN).is_err());
    assert!(AdaptiveSpeculation::from_step_timings(0.0, 4.0).is_err());
    let mut ctrl = AdaptiveSpeculation::from_step_timings(6.0, 4.0)?;
    assert!((ctrl.breakeven_accepted() - 0.5).abs() < 1e-12);
    assert!(ctrl.should_propose());
    // Sustained high acceptance never enters cooldown.
    for _ in 0..8 {
        assert!(ctrl.should_propose());
        ctrl.observe(4, 2);
        assert!(!ctrl.in_cooldown());
    }
    // Consecutive zero-acceptance steps eventually drive EWMA below break-even and trigger cooldown.
    for _ in 0..12 {
        if ctrl.should_propose() {
            ctrl.observe(4, 0);
        }
        if ctrl.in_cooldown() {
            break;
        }
    }
    assert!(ctrl.in_cooldown());
    let mut skipped = 0;
    while !ctrl.should_propose() {
        skipped += 1;
    }
    assert_eq!(skipped, 4);
    // A good probe immediately clears cooldown and resets backoff span.
    ctrl.observe(4, 3);
    assert!(!ctrl.in_cooldown());
    assert!(ctrl.should_propose());
    assert_eq!(AdaptiveSpeculation::batch_depth(7, 1), 7);
    assert_eq!(AdaptiveSpeculation::batch_depth(7, 2), 7);
    assert_eq!(AdaptiveSpeculation::batch_depth(7, 4), 3);
    assert_eq!(AdaptiveSpeculation::batch_depth(7, 16), 1);
    Ok(())
}

#[test]
fn step_timing_calibrator_derives_device_breakeven_without_hardcoded_constants() {
    let mut cal = StepTimingCalibrator::default();
    assert_eq!(cal.derived_breakeven(), None);
    cal.record_speculative(10_000);
    cal.record_plain(6_000);
    // Requires at least two samples of each path before overriding default break-even.
    assert_eq!(cal.derived_breakeven(), None);
    cal.record_speculative(10_000);
    cal.record_plain(6_000);
    let breakeven = cal.derived_breakeven().expect("derived break-even");
    assert!((breakeven - (10_000.0 / 6_000.0 - 1.0)).abs() < 1e-6);

    let mut ctrl = AdaptiveSpeculation::from_breakeven_millis(150);
    ctrl.set_breakeven(breakeven);
    assert!((ctrl.breakeven_accepted() - breakeven).abs() < 1e-6);
    // Non-finite or negative updates are ignored safely.
    ctrl.set_breakeven(f64::NAN);
    ctrl.set_breakeven(-1.0);
    assert!((ctrl.breakeven_accepted() - breakeven).abs() < 1e-6);
}

fn warm() -> Sampling {
    Sampling {
        temperature: 0.7,
        eos_token: Some(EOS),
        seed: 3,
        ..Sampling::default()
    }
}

fn stochastic(token: u32, position: usize, sampling: Sampling) -> Result<ExecutionTask> {
    Ok(ExecutionTask {
        plain_greedy: false,
        ..decode(token, position, Some(sampling))?
    })
}

/// Decide `chain` for a warm task at position 2 with the device's `decided` lanes; the host
/// reads `logits` only for the lanes it decides, and records which.
fn decide_warm(
    sampling: Sampling,
    chain: &[u32],
    decided: &[LaneDecision],
    logits: &[Vec<f32>],
) -> Result<(Verdict, Vec<usize>)> {
    let task = stochastic(chain[0], 2, sampling)?;
    let mut history = vec![1, 2];
    let mut timeline = Timeline::default();
    let read = RefCell::new(Vec::new());
    let verdict = decide(
        &task,
        &mut history,
        Some(&mut timeline),
        TargetChoices {
            chain,
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Sampled(decided),
            logits: |lane| {
                read.borrow_mut().push(lane);
                logits[lane].as_slice()
            },
        },
    )?;
    Ok((verdict, read.into_inner()))
}

/// Rows where `token` carries almost all of the probability, so host verification accepts it.
fn certain(tokens: &[u32]) -> Vec<Vec<f32>> {
    rows(tokens)
        .into_iter()
        .map(|row| row.into_iter().map(|value| value * 100.0).collect())
        .collect()
}

#[test]
fn device_decisions_settle_the_chain_and_the_bonus_without_reading_logits() -> Result<()> {
    let accepted_all = [
        LaneDecision::Accepted,
        LaneDecision::Accepted,
        LaneDecision::Drawn(6),
    ];
    let (verdict, read) = decide_warm(warm(), &[10, 11, 12], &accepted_all, &[])?;
    assert_eq!(verdict.accepted, [11, 12]);
    assert_eq!(
        verdict.next_token,
        Some(6),
        "the drawn bonus is the next token"
    );
    assert_eq!(read, Vec::<usize>::new(), "no lane is read");

    let replaced = [
        LaneDecision::Accepted,
        LaneDecision::Replaced(4),
        LaneDecision::Drawn(6),
    ];
    let (verdict, read) = decide_warm(warm(), &[10, 11, 12], &replaced, &[])?;
    assert_eq!(verdict.accepted, [11]);
    assert_eq!(verdict.next_token, Some(4));
    assert_eq!(read, Vec::<usize>::new(), "no lane is read");
    Ok(())
}

#[test]
fn fallback_lanes_are_verified_on_the_host_from_their_logits() -> Result<()> {
    let decided = [
        LaneDecision::Fallback,
        LaneDecision::Replaced(4),
        LaneDecision::Drawn(6),
    ];
    let (verdict, read) = decide_warm(warm(), &[10, 11, 12], &decided, &certain(&[11, 0, 0]))?;
    assert_eq!(
        verdict.accepted,
        [11],
        "the host accepts the certain candidate"
    );
    assert_eq!(verdict.next_token, Some(4));
    assert_eq!(read, [0], "only the fallback lane is read");

    let bonus = [LaneDecision::Accepted, LaneDecision::Fallback];
    let (verdict, read) = decide_warm(warm(), &[10, 11], &bonus, &[])?;
    assert_eq!(verdict.accepted, [11]);
    assert_eq!(
        verdict.next_token, None,
        "the output stage samples a fallback bonus lane"
    );
    assert_eq!(read, Vec::<usize>::new(), "no lane is read");
    Ok(())
}

#[test]
fn a_chain_drawn_from_the_targets_own_distribution_is_kept_whole() -> Result<()> {
    let logits = vec![vec![0.0; VOCABULARY]; 4];
    let chain = [3, 4, 5, 6];
    let mut drafts = DraftTable::new(8, VOCABULARY);
    let even = 1.0 / f32::from(u8::try_from(VOCABULARY).unwrap_or(u8::MAX));
    for lane in 4..7 {
        drafts.set(lane, (0..16).map(|token| (token, even)))?;
    }
    let accepted = |drafts: DraftLanes<'_>| -> Result<usize> {
        let mut history = vec![1, 2];
        let verdict = decide(
            &stochastic(chain[0], 2, warm())?,
            &mut history,
            Some(&mut Timeline::default()),
            TargetChoices {
                chain: &chain,
                drafts,
                decided: TargetDecisions::Host,
                logits: |lane| logits[lane].as_slice(),
            },
        )?;
        Ok(verdict.accepted.len())
    };
    assert_eq!(accepted(drafts.lanes(4..8))?, 3);
    assert_eq!(
        accepted(drafts.lanes(0..4))?,
        0,
        "lanes without a distribution"
    );
    Ok(())
}

#[test]
fn an_accepted_end_token_takes_the_next_lanes_decision_as_the_next_token() -> Result<()> {
    let accepted = [
        LaneDecision::Accepted,
        LaneDecision::Accepted,
        LaneDecision::Drawn(6),
    ];
    let (verdict, _) = decide_warm(warm(), &[10, EOS, 12], &accepted, &[])?;
    assert_eq!(verdict.accepted, [EOS]);
    assert_eq!(
        verdict.next_token,
        Some(12),
        "the next lane accepted its candidate"
    );

    let replaced = [
        LaneDecision::Accepted,
        LaneDecision::Replaced(4),
        LaneDecision::Drawn(6),
    ];
    let (verdict, _) = decide_warm(warm(), &[10, EOS, 12], &replaced, &[])?;
    assert_eq!(verdict.accepted, [EOS]);
    assert_eq!(verdict.next_token, Some(4));
    Ok(())
}

#[test]
fn greedy_tasks_take_drawn_lanes_as_the_targets_own_tokens() -> Result<()> {
    let task = decode(10, 2, Some(greedy()))?;
    let mut history = vec![1, 2];
    let mut timeline = Timeline::default();
    let decided = [
        LaneDecision::Drawn(11),
        LaneDecision::Drawn(7),
        LaneDecision::Drawn(5),
    ];
    let verdict = decide(
        &task,
        &mut history,
        Some(&mut timeline),
        TargetChoices {
            chain: &[10, 11, 12],
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Sampled(&decided),
            logits: |_| -> &[f32] { &[] },
        },
    )?;
    assert_eq!(verdict.accepted, [11]);
    assert_eq!(verdict.next_token, Some(7));
    assert_eq!(history, [1, 2, 10, 11]);
    Ok(())
}

/// Decide `chain` at position 2 with device `decided` lanes and expect `code`, with the history
/// and the timeline left as they were.
fn assert_refused(
    sampling: Sampling,
    chain: &[u32],
    decided: &[LaneDecision],
    code: ErrorCode,
) -> Result<()> {
    let task = stochastic(chain[0], 2, sampling)?;
    let mut history = vec![1, 2];
    let mut timeline = Timeline::default();
    let error = decide(
        &task,
        &mut history,
        Some(&mut timeline),
        TargetChoices {
            chain,
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Sampled(decided),
            logits: |_| -> &[f32] { &[] },
        },
    )
    .err()
    .map(|error| error.code);
    assert_eq!(error, Some(code), "{decided:?}");
    assert_eq!(history, [1, 2], "{decided:?} must not touch the history");
    assert_eq!(
        timeline.anchor(9),
        9,
        "{decided:?} must not anchor the timeline"
    );
    Ok(())
}

#[test]
fn device_decisions_are_rejected_before_any_change_when_they_miss_or_contradict_lanes() -> Result<()>
{
    use LaneDecision::{Accepted, Drawn, Replaced};
    let invariant = ErrorCode::Invariant;
    assert_refused(warm(), &[10, 11, 12], &[Accepted], invariant)?;
    // A stochastic candidate lane is verified, never drawn.
    assert_refused(warm(), &[10, 11], &[Drawn(4), Drawn(6)], invariant)?;
    // The last lane follows every candidate, so it can only be drawn.
    assert_refused(warm(), &[10, 11], &[Accepted, Accepted], invariant)?;
    assert_refused(warm(), &[10, 11], &[Accepted, Replaced(4)], invariant)?;
    assert_refused(warm(), &[10], &[Replaced(4)], invariant)?;
    // A lane past an accepted end token is still checked.
    assert_refused(
        warm(),
        &[10, EOS, 12],
        &[Accepted, Drawn(9), Drawn(6)],
        invariant,
    )?;
    // A greedy lane draws the target's own token.
    let greedy = Sampling {
        temperature: 0.0,
        ..warm()
    };
    assert_refused(
        greedy.clone(),
        &[10, 11],
        &[Replaced(11), Drawn(6)],
        invariant,
    )?;
    assert_refused(greedy, &[10, 11], &[Accepted, Drawn(6)], invariant)?;
    Ok(())
}

#[test]
fn penalized_or_unparameterized_tasks_may_only_defer_to_the_host() -> Result<()> {
    use LaneDecision::{Accepted, Drawn, Fallback};
    let penalized = Sampling {
        presence_penalty: 0.5,
        ..warm()
    };
    assert_refused(
        penalized.clone(),
        &[10, 11],
        &[Accepted, Drawn(6)],
        ErrorCode::InvalidInput,
    )?;
    let deferred = [Fallback, Fallback];
    let (verdict, read) = decide_warm(penalized, &[10, 11], &deferred, &certain(&[11, 0]))?;
    assert_eq!(verdict.accepted, [11]);
    assert_eq!(verdict.next_token, None);
    assert_eq!(read, [0]);

    let task = ExecutionTask {
        sampling: None,
        ..stochastic(10, 2, warm())?
    };
    let mut history = vec![1, 2];
    let refused = decide(
        &task,
        &mut history,
        None,
        TargetChoices {
            chain: &[10],
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Sampled(&[Drawn(6)]),
            logits: |_| -> &[f32] { &[] },
        },
    )
    .err()
    .map(|error| error.code);
    assert_eq!(refused, Some(ErrorCode::InvalidInput));
    assert_eq!(history, [1, 2]);
    Ok(())
}

#[test]
fn verification_streams_are_separate_from_each_other_and_from_draws() {
    let (acceptance, correction) = verification_uniforms(3, 7, 9);
    assert_ne!(acceptance, correction);
    assert_ne!(acceptance, sampling_uniform(3, 7, 9));
    let drafted = draft_uniform(3, 7, 9);
    assert!(![acceptance, correction, sampling_uniform(3, 7, 9)].contains(&drafted));
    assert_eq!(verification_uniforms(3, 7, 9), (acceptance, correction));
}

fn low_yield_controller() -> Result<AdaptiveSpeculation> {
    let mut ctrl = AdaptiveSpeculation::from_step_timings(6.0, 4.0)?;
    for _ in 0..12 {
        if ctrl.in_cooldown() {
            break;
        }
        ctrl.observe(4, 0);
    }
    assert!(ctrl.in_cooldown());
    Ok(ctrl)
}

const fn pause_length(ctrl: &mut AdaptiveSpeculation) -> usize {
    let mut paused = 0;
    while !ctrl.should_propose() {
        paused += 1;
    }
    paused
}

#[test]
fn misses_in_shared_steps_do_not_extend_a_running_pause() -> Result<()> {
    let alone = pause_length(&mut low_yield_controller()?);
    let mut ctrl = low_yield_controller()?;
    for _ in 0..alone {
        assert!(!ctrl.should_propose());
        ctrl.observe(4, 0);
    }
    // The step after the pause probes as usual, and only its miss starts a longer pause.
    assert!(ctrl.should_propose());
    ctrl.observe(4, 0);
    assert_eq!(pause_length(&mut ctrl), 2 * alone);
    // A good shared step ends the pause at once.
    let mut ctrl = low_yield_controller()?;
    assert!(!ctrl.should_propose());
    ctrl.observe(4, 4);
    assert!(ctrl.should_propose());
    Ok(())
}

#[test]
fn paused_sequences_ride_along_without_deepening_a_shared_pass() {
    let settle = |rows: &[(usize, bool)]| {
        let mut proposals: Vec<_> = rows
            .iter()
            .map(|&(candidates, paused)| SharedProposal { candidates, paused })
            .collect();
        settle_shared(&mut proposals);
        proposals.iter().map(|p| p.candidates).collect::<Vec<_>>()
    };
    assert_eq!(settle(&[(7, false), (7, true)]), [7, 7]);
    assert_eq!(settle(&[(2, false), (7, true), (1, true)]), [2, 2, 1]);
    assert_eq!(settle(&[(7, false), (0, true)]), [7, 0]);
    assert_eq!(settle(&[(7, true), (7, true)]), [0, 0]);
    assert_eq!(settle(&[(7, true)]), [0]);
    assert_eq!(settle(&[(7, false)]), [7]);
    assert_eq!(settle(&[(0, false), (7, true)]), [0, 0]);
    assert_eq!(settle(&[]), Vec::<usize>::new());
}
