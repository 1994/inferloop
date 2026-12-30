//! Cross-backend speculation, stochastic verification, and fail-closed regression contracts.
//!
//! These tests pin the platform-layer contracts shared across CUDA, Metal, and CPU references:
//! - Lossless marginal distribution preservation under `verify_one_hot` / `decide`
//! - Deterministic stream-salt separation across requests, positions, and seeds
//! - Greedy vs stochastic equivalence and constrained-decoding (`sampling: None`) fail-closed rules
//! - Device-neutral `AdaptiveSpeculation` & `StepTimingCalibrator` cooldown/backoff/reset invariants
use infer_core::{Error, ErrorCode, RequestId, Result, StateId};
use infer_ir::{ExecutionInput, ExecutionTask, Sampling};
use infer_sampling::{
    DraftLanes, OneHotOutcome, SamplingHistory, SamplingWorkspace, probabilities, sampling_uniform,
    verify_one_hot,
};
use infer_speculation::{
    AdaptiveSpeculation, ProposalGate, StepTimingCalibrator, TargetChoices, TargetDecisions,
    Timeline, Verdict, decide,
};
use std::collections::BTreeSet;

const VOCABULARY: usize = 8;
const EOS: u32 = 7;

fn decode_task(
    request_id: u64,
    token: u32,
    position: usize,
    sampling: Option<Sampling>,
    plain_greedy: bool,
) -> Result<ExecutionTask> {
    Ok(ExecutionTask {
        next_prefix: None,
        generated_tokens: 0,
        plain_greedy,
        publish_prefix: None,
        request: RequestId::new(request_id)?,
        state: StateId::ONE,
        tokens: ExecutionInput::Decode { position, token },
        sampling,
        media: None,
        stage: infer_core::StageId::ONE,
    })
}

#[test]
fn verify_one_hot_preserves_filtered_target_distribution_across_proposals() -> Result<()> {
    let logits = [1.8_f32, 1.3, 0.9, 0.4, -0.2, -0.7, -1.5, -2.0];
    let prompt = [0_u32, 2];
    let generated = [0_u32, 1];
    let sampling = Sampling {
        temperature: 0.8,
        top_k: Some(5),
        top_p: 0.92,
        repetition_penalty: 1.15,
        seed: 77,
        eos_token: Some(EOS),
        ..Sampling::default()
    };
    let history = SamplingHistory {
        prompt: &prompt,
        generated: &generated,
        pending: &[],
    };
    let expected = probabilities(&logits, &sampling, history)?;
    let mut scratch = SamplingWorkspace::default();
    let trials = 24_000_usize;
    // Test multiple biased one-hot draft proposals (high-prob, mid-prob, and filtered-out tail)
    // under combined temperature + top_k + top_p + repetition_penalty.
    for proposal in [0_u32, 2, 6] {
        let mut counts = [0_u32; VOCABULARY];
        for step in 0..trials {
            let u_acc = sampling_uniform(sampling.seed, 0xA11C_E001, step);
            let u_cor = sampling_uniform(sampling.seed, 0xC099_EC72, step);
            let emitted = match verify_one_hot(
                &logits,
                &sampling,
                history,
                proposal,
                (u_acc, u_cor),
                &mut scratch,
            )? {
                OneHotOutcome::Accepted => proposal,
                OneHotOutcome::Replaced(tok) => tok,
            };
            counts[emitted as usize] += 1;
        }
        for (tok, &exp_p) in expected.iter().enumerate() {
            let obs_p = f64::from(counts[tok]) / f64::from(u32::try_from(trials).unwrap());
            assert!(
                (obs_p - exp_p).abs() < 0.015,
                "proposal={proposal} token={tok}: observed={obs_p:.4} expected={exp_p:.4}"
            );
        }
    }
    Ok(())
}

#[test]
fn stochastic_decide_is_deterministic_per_request_seed_and_independent_across_requests()
-> Result<()> {
    let logits = [
        [0.4_f32, 0.5, 0.6, 0.3, 0.2, 0.1, 0.0, -4.0],
        [0.2_f32, 0.6, 0.5, 0.4, 0.1, 0.0, -0.2, -4.0],
        [0.5_f32, 0.4, 0.3, 0.2, 0.1, 0.0, -0.1, -4.0],
        [0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.0, -0.1, -4.0],
    ];
    let chain = [1_u32, 2, 1, 0];

    let run = |request_id: u64, seed: u64| -> Result<(Verdict, Vec<u32>)> {
        let sampling = Sampling {
            temperature: 0.9,
            top_p: 0.95,
            seed,
            eos_token: Some(EOS),
            ..Sampling::default()
        };
        let task = decode_task(request_id, chain[0], 3, Some(sampling), false)?;
        let mut history = vec![0_u32, 3, 4];
        let mut timeline = Timeline::default();
        let verdict = decide(
            &task,
            &mut history,
            Some(&mut timeline),
            TargetChoices {
                chain: &chain,
                drafts: DraftLanes::default(),
                decided: TargetDecisions::Host,
                logits: |lane| logits[lane].as_slice(),
            },
        )?;
        Ok((verdict, history))
    };

    // Identical (request_id, seed, history) must yield bit-identical Verdict and history.
    let first = run(11, 2026)?;
    let repeat = run(11, 2026)?;
    assert_eq!(first, repeat);

    // Distinct request IDs must decorrelate their acceptance/correction streams.
    let mut distinct = BTreeSet::new();
    for req_id in 1_u64..=32 {
        let (verdict, _) = run(req_id, 2026)?;
        distinct.insert((verdict.accepted, verdict.next_token));
    }
    assert!(
        distinct.len() >= 4,
        "distinct request IDs must diversify stochastic verification streams; saw {distinct:?}"
    );
    Ok(())
}

#[test]
fn constrained_and_non_speculative_paths_fail_closed_without_accepting_drafts() -> Result<()> {
    // Constrained decoding strips `task.sampling` to `None`: ProposalGate must propose 0 drafts,
    // and even if a verify chain arrives, `decide` must accept nothing beyond the submitted token.
    let gate = ProposalGate {
        depth: 4,
        lanes: 5,
        position: 8,
        capacity: 64,
        aligned: true,
    };
    assert_eq!(gate.candidates(None), 0);
    assert!(!gate.fills_lanes(None));

    let constrained = decode_task(5, 2, 2, None, false)?;
    let mut history = vec![0_u32, 1];
    let mut timeline = Timeline::default();
    let logits = [[10.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 3];
    let verdict = decide(
        &constrained,
        &mut history,
        Some(&mut timeline),
        TargetChoices {
            chain: &[2, 0, 0],
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Host,
            logits: |lane| logits[lane].as_slice(),
        },
    )?;
    assert_eq!(verdict.accepted, [] as [u32; 0]);
    assert_eq!(verdict.next_token, None);
    assert_eq!(verdict.next_lane(), 0);
    assert_eq!(history, [0, 1, 2]);

    // Invalid inputs must fail closed and leave `history` completely untouched.
    let mut untouched = vec![0_u32, 1];
    let invalid_temp = decode_task(
        6,
        2,
        2,
        Some(Sampling {
            temperature: -1.0,
            ..Sampling::default()
        }),
        false,
    )?;
    let err = decide(
        &invalid_temp,
        &mut untouched,
        Some(&mut Timeline::default()),
        TargetChoices {
            chain: &[2, 0],
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Host,
            logits: |lane| logits[lane].as_slice(),
        },
    )
    .err()
    .map(|e| e.code);
    assert_eq!(err, Some(ErrorCode::InvalidInput));
    assert_eq!(untouched, [0, 1]);

    // Device-selected verification on stochastic sampling must be rejected without mutating history.
    let stochastic = decode_task(
        7,
        2,
        2,
        Some(Sampling {
            temperature: 0.7,
            ..Sampling::default()
        }),
        false,
    )?;
    let err = decide(
        &stochastic,
        &mut untouched,
        Some(&mut Timeline::default()),
        TargetChoices {
            chain: &[2, 0],
            drafts: DraftLanes::default(),
            decided: TargetDecisions::Greedy(&[Some(0), Some(1)]),
            logits: |_| -> &[f32] { &[] },
        },
    )
    .err()
    .map(|e| e.code);
    assert_eq!(err, Some(ErrorCode::InvalidInput));
    assert_eq!(untouched, [0, 1]);
    Ok(())
}

#[test]
fn adaptive_speculation_contract_holds_across_heterogeneous_device_timing_profiles() -> Result<()> {
    // Profile A: fast verifier (verify ~= 1.1x decode -> breakeven = 0.1)
    // Profile B: bandwidth-bound verifier (verify ~= 2.6x decode -> breakeven = 1.6)
    // Profile C: fused verify cheaper than plain (verify = 0.9x decode -> breakeven clamped to 0.0)
    for (verify_us, decode_us, expected_be) in [
        (1_100_u64, 1_000_u64, 0.1_f64),
        (2_600_u64, 1_000_u64, 1.6_f64),
        (900_u64, 1_000_u64, 0.0_f64),
    ] {
        let mut cal = StepTimingCalibrator::default();
        for _ in 0..4 {
            cal.record_speculative(verify_us);
            cal.record_plain(decode_us);
        }
        let derived = cal
            .derived_breakeven()
            .ok_or_else(|| Error::invariant("calibrator must derive breakeven"))?;
        assert!(
            (derived - expected_be).abs() < 1e-6,
            "verify={verify_us} decode={decode_us}: derived={derived} expected={expected_be}"
        );
    }

    // Exponential cooldown backoff must double cleanly and cap at 32 steps, then reset instantly
    // upon prefix restoration (`reset()`).
    let mut ctrl = AdaptiveSpeculation::from_step_timings(1_800.0, 1_000.0)?;
    let mut observed_spans = Vec::new();
    for _ in 0..6 {
        for _ in 0..16 {
            if ctrl.should_propose() {
                ctrl.observe(4, 0);
            }
            if ctrl.in_cooldown() {
                break;
            }
        }
        let mut span = 0_u32;
        while !ctrl.should_propose() {
            span += 1;
        }
        observed_spans.push(span);
    }
    assert_eq!(observed_spans, vec![4, 8, 16, 32, 32, 32]);

    // Prefix restore resets cooldown state back to optimistic initial probing.
    ctrl.reset();
    assert!(!ctrl.in_cooldown());
    assert!(ctrl.should_propose());

    // Batch depth scaling must be monotonically non-increasing and never drop below 1 when max >= 1.
    let mut prev = AdaptiveSpeculation::batch_depth(8, 1);
    for active in 2..=64 {
        let depth = AdaptiveSpeculation::batch_depth(8, active);
        assert!(depth <= prev && depth >= 1);
        prev = depth;
    }
    assert_eq!(AdaptiveSpeculation::batch_depth(0, 4), 0);
    Ok(())
}
