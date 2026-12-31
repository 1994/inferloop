use super::*;
use crate::draft::DraftTable;
use infer_core::ErrorCode;

#[test]
fn greedy_preserves_ties_signed_zero_and_rejects_nonfinite_tail() -> Result<()> {
    let sampling = Sampling::default();
    for (logits, expected) in [
        (vec![2.0, 2.0, 1.0], 0),
        (vec![-0.0, 0.0, 0.0], 1),
        (vec![f32::MIN, -5.0, -6.0], 1),
        (vec![f32::MAX, f32::MAX], 0),
    ] {
        assert_eq!(sample(&logits, &sampling, 1, 0)?, expected);
    }
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(sample(&[f32::MAX, invalid], &sampling, 1, 0).is_err());
    }
    assert!(sample(&[], &sampling, 1, 0).is_err());
    Ok(())
}
fn reference_softmax(logits: &[f32], temperature: f32) -> Result<Vec<f32>> {
    if logits.is_empty()
        || !temperature.is_finite()
        || temperature <= 0.0
        || logits.iter().any(|x| !x.is_finite())
    {
        return Err(Error::invalid("invalid reference softmax input"));
    }
    let scale = f64::from(temperature);
    let max = logits
        .iter()
        .map(|x| f64::from(*x) / scale)
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits
        .iter()
        .map(|x| ((f64::from(*x) / scale) - max).exp())
        .collect();
    let sum: f64 = exps.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(Error::invalid("non-finite reference softmax sum"));
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Reference softmax intentionally rounds F64 probabilities to F32 like workloads::softmax"
    )]
    Ok(exps.into_iter().map(|e| (e / sum) as f32).collect())
}

fn reference(logits: &[f32], sampling: &Sampling, request: u64, position: usize) -> Result<u32> {
    let mut candidates: Vec<_> = logits.iter().copied().enumerate().collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    if let Some(k) = sampling.top_k {
        candidates.truncate(k);
    }
    let probabilities = reference_softmax(
        &candidates
            .iter()
            .map(|(_, value)| *value)
            .collect::<Vec<_>>(),
        sampling.temperature,
    )?;
    let mut cumulative = 0.0;
    let uniform = random(sampling.seed, request, position);
    for ((index, _), probability) in candidates.iter().zip(probabilities) {
        cumulative += f64::from(probability);
        if uniform < cumulative {
            return token(*index);
        }
    }
    token(
        candidates
            .last()
            .ok_or_else(|| Error::invariant("empty reference"))?
            .0,
    )
}
#[test]
fn partial_top_k_matches_full_sort_distribution_and_seeded_trajectory() -> Result<()> {
    let mut scratch = SamplingWorkspace::default();
    for seed in 0..128_u64 {
        let logits: Vec<f32> = (0..257_u16)
            .map(|index| {
                f32::from(
                    (u64::from(index) * 17 + seed)
                        .rem_euclid(53)
                        .try_into()
                        .unwrap_or(0_u16),
                )
            })
            .collect();
        for top_k in [None, Some(1), Some(7), Some(256), Some(1024)] {
            let sampling = Sampling {
                seed,
                top_k,
                temperature: 0.7,
                ..Sampling::default()
            };
            for position in 0..8 {
                assert_eq!(
                    sample_reusing(&logits, &sampling, seed + 1, position, &mut scratch)?,
                    reference(&logits, &sampling, seed + 1, position)?
                );
            }
        }
    }
    Ok(())
}
#[test]
fn repeated_sampling_preserves_allocations_and_greedy_ties_use_lowest_token() -> Result<()> {
    let logits = vec![1.0; 1024];
    let mut scratch = SamplingWorkspace::default();
    let mut sampling = Sampling {
        temperature: 1.0,
        ..Sampling::default()
    };
    sample_reusing(&logits, &sampling, 1, 0, &mut scratch)?;
    let pointers = scratch.candidates.as_ptr();
    for position in 1..128 {
        sampling.top_k = Some(7);
        sample_reusing(&logits, &sampling, 1, position, &mut scratch)?;
        assert_eq!(scratch.candidates.as_ptr(), pointers);
    }
    assert_eq!(sample(&logits, &Sampling::default(), 1, 0)?, 0);
    assert!(sample(&[f32::NAN], &sampling, 1, 0).is_err());
    Ok(())
}

#[test]
fn nucleus_minimum_probability_and_penalties_change_candidates() -> Result<()> {
    let mut scratch = SamplingWorkspace::default();
    let mut parameters = Sampling {
        temperature: 1.0,
        top_p: 0.5,
        ..Sampling::default()
    };
    for seed in 0..20 {
        parameters.seed = seed;
        assert_eq!(sample(&[3.0, 1.0, 0.0], &parameters, 1, 0)?, 0);
    }
    parameters.top_p = 1.0;
    parameters.min_p = 0.9;
    assert_eq!(sample(&[3.0, 1.0, 0.0], &parameters, 1, 0)?, 0);
    parameters.temperature = 0.0;
    parameters.presence_penalty = 2.0;
    let history = SamplingHistory {
        prompt: &[1],
        generated: &[0, 0],
        pending: &[],
    };
    assert_eq!(
        sample_with_history(&[3.0, 2.0], &parameters, 1, 0, history, &mut scratch)?,
        1
    );
    parameters.presence_penalty = 0.0;
    parameters.repetition_penalty = 2.0;
    let history = SamplingHistory {
        prompt: &[0],
        generated: &[],
        pending: &[],
    };
    assert_eq!(
        sample_with_history(&[3.0, 2.0], &parameters, 1, 0, history, &mut scratch)?,
        1
    );
    Ok(())
}

#[test]
fn token_masks_validate_shape_and_ignore_padding() -> Result<()> {
    assert!(TokenMask::new(&[], 0).is_err());
    assert!(TokenMask::new(&[], 1).is_err());
    assert!(TokenMask::new(&[0, 0], 32).is_err());
    assert!(TokenMask::new(&[0], 33).is_err());
    let mask = TokenMask::new(&[1, u32::MAX], 33)?;
    assert!(mask.allows(0));
    assert!(!mask.allows(1));
    assert!(!mask.allows(31));
    assert!(mask.allows(32));
    assert!(!mask.allows(33));
    assert!(!mask.allows(usize::MAX));
    Ok(())
}

#[test]
fn constrained_greedy_excludes_forbidden_maxima_and_eos() -> Result<()> {
    let sampling = Sampling {
        eos_tokens: vec![0],
        ..Sampling::default()
    };
    let mask = Some(TokenMask::new(&[0b1110], 4)?);
    let mut scratch = SamplingWorkspace::default();
    for (logits, expected) in [
        ([100.0, 2.0, 2.0, 1.0], 1),
        ([100.0, -0.0, 0.0, 0.0], 2),
        ([100.0, f32::MIN, -6.0, -5.0], 3),
    ] {
        assert_eq!(
            sample_constrained(
                &logits,
                &sampling,
                1,
                0,
                SamplingHistory::default(),
                mask,
                &mut scratch
            )?,
            expected
        );
    }
    assert_eq!(scratch.candidates.capacity(), 0);
    Ok(())
}

#[test]
fn masks_cannot_hide_invalid_logits_or_fall_back_on_empty_sets() -> Result<()> {
    let mut scratch = SamplingWorkspace::default();
    for temperature in [0.0, 1.0] {
        let sampling = Sampling {
            temperature,
            ..Sampling::default()
        };
        for words in [0, 0b100] {
            // Padding alone is not a legal continuation.
            let storage = [words];
            let mask = Some(TokenMask::new(&storage, 2)?);
            assert!(
                sample_constrained(
                    &[100.0, 1.0],
                    &sampling,
                    1,
                    0,
                    SamplingHistory::default(),
                    mask,
                    &mut scratch
                )
                .is_err()
            );
        }
        let mask = Some(TokenMask::new(&[0b10], 2)?);
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                sample_constrained(
                    &[invalid, 1.0],
                    &sampling,
                    1,
                    0,
                    SamplingHistory::default(),
                    mask,
                    &mut scratch
                )
                .is_err()
            );
        }
        let mask = Some(TokenMask::new(&[1], 1)?);
        assert!(
            sample_constrained(
                &[0.0, 1.0],
                &sampling,
                1,
                0,
                SamplingHistory::default(),
                mask,
                &mut scratch
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn constraints_precede_top_k_nucleus_and_minimum_probability() -> Result<()> {
    let logits = [100.0, 1.0, 2.0, 99.0];
    let mask = Some(TokenMask::new(&[0b0110], 4)?);
    let mut scratch = SamplingWorkspace::default();
    for (top_k, top_p, min_p) in [(Some(1), 1.0, 0.0), (None, 0.5, 0.0), (None, 1.0, 0.9)] {
        let sampling = Sampling {
            temperature: 1.0,
            top_k,
            top_p,
            min_p,
            ..Sampling::default()
        };
        let probabilities =
            probabilities_constrained(&logits, &sampling, SamplingHistory::default(), mask)?;
        assert_eq!(probabilities, vec![0.0, 0.0, 1.0, 0.0]);
        for position in 0..64 {
            assert_eq!(
                sample_constrained(
                    &logits,
                    &sampling,
                    1,
                    position,
                    SamplingHistory::default(),
                    mask,
                    &mut scratch
                )?,
                2
            );
        }
    }
    Ok(())
}

#[test]
fn constrained_penalties_preserve_original_token_indices() -> Result<()> {
    let mut scratch = SamplingWorkspace::default();
    let sampling = Sampling {
        repetition_penalty: 2.0,
        presence_penalty: 2.0,
        ..Sampling::default()
    };
    let mask = Some(TokenMask::new(&[0b1010], 4)?);
    let history = SamplingHistory {
        prompt: &[0, 3],
        generated: &[3],
        pending: &[],
    };
    assert_eq!(
        sample_constrained(
            &[100.0, 3.0, 99.0, 8.0],
            &sampling,
            1,
            0,
            history,
            mask,
            &mut scratch
        )?,
        1
    );
    // A negative presence penalty must not revive a forbidden generated token.
    let sampling = Sampling {
        presence_penalty: -2.0,
        ..Sampling::default()
    };
    assert_eq!(
        sample_constrained(
            &[100.0, 3.0, 99.0, 2.0],
            &sampling,
            1,
            0,
            SamplingHistory {
                prompt: &[],
                generated: &[0, 2],
                pending: &[],
            },
            mask,
            &mut scratch
        )?,
        1
    );
    assert!(
        sample_constrained(
            &[100.0, 3.0, 99.0, 2.0],
            &sampling,
            1,
            0,
            SamplingHistory {
                prompt: &[4],
                generated: &[],
                pending: &[],
            },
            mask,
            &mut scratch
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn allow_all_masks_preserve_existing_distributions_and_seeded_trajectories() -> Result<()> {
    let logits = [3.0, -2.0, 1.0, 4.0];
    let history = SamplingHistory {
        prompt: &[0],
        generated: &[3],
        pending: &[],
    };
    let mut plain = SamplingWorkspace::default();
    let mut constrained = SamplingWorkspace::default();
    for temperature in [0.0, 0.7, 1.0] {
        for presence_penalty in [0.0, 2.0] {
            let sampling = Sampling {
                temperature,
                presence_penalty,
                top_k: Some(3),
                top_p: 0.9,
                min_p: 0.01,
                ..Sampling::default()
            };
            let mask = Some(TokenMask::new(&[u32::MAX], logits.len())?);
            assert_eq!(
                probabilities(&logits, &sampling, history)?,
                probabilities_constrained(&logits, &sampling, history, mask)?
            );
            for position in 0..128 {
                assert_eq!(
                    sample_with_history(&logits, &sampling, 19, position, history, &mut plain)?,
                    sample_constrained(
                        &logits,
                        &sampling,
                        19,
                        position,
                        history,
                        mask,
                        &mut constrained
                    )?
                );
            }
        }
    }
    Ok(())
}

#[test]
fn constrained_distribution_renormalizes_and_matches_sample_frequencies() -> Result<()> {
    let logits = [100.0, 0.0, 99.0, 1.0];
    let sampling = Sampling {
        temperature: 1.0,
        ..Sampling::default()
    };
    let mask = Some(TokenMask::new(&[0b1010], 4)?);
    let distribution =
        probabilities_constrained(&logits, &sampling, SamplingHistory::default(), mask)?;
    let expected = 1.0 / (1.0 + 1.0_f64.exp());
    assert!((distribution[1] - expected).abs() < 1e-12);
    assert!((distribution.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    let mut counts = [0_u32; 4];
    let mut scratch = SamplingWorkspace::with_capacity(logits.len())?;
    for position in 0..20_000 {
        let token = sample_constrained(
            &logits,
            &sampling,
            13,
            position,
            SamplingHistory::default(),
            mask,
            &mut scratch,
        )?;
        counts[token as usize] += 1;
    }
    assert_eq!(counts[0], 0);
    assert_eq!(counts[2], 0);
    assert!((f64::from(counts[1]) / 20_000.0 - expected).abs() < 0.02);
    Ok(())
}

#[test]
fn changing_prefix_masks_do_not_leak_candidates_or_grow_warmed_storage() -> Result<()> {
    let logits = vec![1.0; 64];
    let sampling = Sampling {
        temperature: 1.0,
        repetition_penalty: 1.1,
        ..Sampling::default()
    };
    let history = SamplingHistory {
        prompt: &[0],
        generated: &[1, 33],
        pending: &[],
    };
    let mut scratch = SamplingWorkspace::with_capacity(logits.len())?;
    sample_with_history(&logits, &sampling, 1, 0, history, &mut scratch)?;
    let pointers = (scratch.candidates.as_ptr(), scratch.seen.as_ptr());
    for position in 0..128 {
        let words = if position % 2 == 0 {
            [0b10, 0]
        } else {
            [0, 0b10]
        };
        let mask = Some(TokenMask::new(&words, logits.len())?);
        let expected = if position % 2 == 0 { 1 } else { 33 };
        assert_eq!(
            sample_constrained(&logits, &sampling, 1, position, history, mask, &mut scratch)?,
            expected
        );
        assert_eq!(
            (scratch.candidates.as_ptr(), scratch.seen.as_ptr()),
            pointers
        );
    }
    Ok(())
}

#[test]
fn media_keys_in_the_prompt_are_not_penalized() -> Result<()> {
    let parameters = Sampling {
        temperature: 0.0,
        repetition_penalty: 2.0,
        ..Sampling::default()
    };
    let mut scratch = SamplingWorkspace::default();
    let history = SamplingHistory {
        prompt: &[1 << 31 | 1, 0],
        generated: &[],
        pending: &[],
    };
    // Token 0 leads until its own penalty; the media key between must not reach token 1.
    let token = sample_with_history(&[2.0, 1.5], &parameters, 1, 0, history, &mut scratch)?;
    assert_eq!(token, 1);
    Ok(())
}

#[test]
fn pending_tokens_are_penalized_like_the_output_they_extend() -> Result<()> {
    // Splitting the output into committed and pending tokens must sample exactly what the
    // concatenated output does, for every seed position and every split point.
    let parameters = Sampling {
        temperature: 0.8,
        top_p: 0.9,
        repetition_penalty: 1.3,
        presence_penalty: 0.4,
        seed: 7,
        ..Sampling::default()
    };
    let logits = [0.5, 1.5, 1.0, 2.0, 0.25, 1.75];
    let output = [3, 1, 3, 5];
    let mut scratch = SamplingWorkspace::default();
    for position in 0..16 {
        let whole = SamplingHistory {
            prompt: &[2],
            generated: &output,
            pending: &[],
        };
        let expected = sample_with_history(&logits, &parameters, 9, position, whole, &mut scratch)?;
        for split in 0..=output.len() {
            let (generated, pending) = output.split_at(split);
            let history = SamplingHistory {
                prompt: &[2],
                generated,
                pending,
            };
            assert_eq!(
                sample_with_history(&logits, &parameters, 9, position, history, &mut scratch)?,
                expected,
                "position {position}, split {split}"
            );
        }
    }
    Ok(())
}

#[test]
fn verify_one_hot_preserves_exact_marginal_distribution_and_reuses_workspace() -> Result<()> {
    let logits = [0.4, 2.2, 1.3, 0.9, -0.5, 1.7];
    let sampling = Sampling {
        temperature: 0.7,
        top_k: Some(5),
        top_p: 0.92,
        min_p: 0.05,
        repetition_penalty: 1.2,
        presence_penalty: 0.3,
        ..Sampling::default()
    };
    let history = SamplingHistory {
        prompt: &[0, 2],
        generated: &[1],
        pending: &[5],
    };
    let expected = probabilities(&logits, &sampling, history)?;
    let mut scratch = SamplingWorkspace::with_capacity(logits.len())?;
    // Warm the workspace once so pointer stability verifies zero per-step reallocation.
    let _ = verify_one_hot(&logits, &sampling, history, 0, (0.5, 0.5), &mut scratch)?;
    let pointers = (scratch.candidates.as_ptr(), scratch.seen.as_ptr());

    // Integrate over a uniform 2D grid of `(acceptance, correction)` to verify that every
    // candidate (in-support, top-1, and filtered-out) yields the exact target marginal `expected`.
    let grid = 200u32;
    let total = f64::from(grid * grid);
    let vocab = u32::try_from(logits.len()).expect("test vocabulary fits in u32");
    for candidate in 0..vocab {
        let mut counts = vec![0u32; logits.len()];
        for a in 0..grid {
            let acceptance = (f64::from(a) + 0.5) / f64::from(grid);
            for c in 0..grid {
                let correction = (f64::from(c) + 0.5) / f64::from(grid);
                let emitted = match verify_one_hot(
                    &logits,
                    &sampling,
                    history,
                    candidate,
                    (acceptance, correction),
                    &mut scratch,
                )? {
                    OneHotOutcome::Accepted => candidate,
                    OneHotOutcome::Replaced(token) => {
                        assert_ne!(token, candidate, "rejection must not re-emit candidate");
                        token
                    }
                };
                counts[emitted as usize] += 1;
            }
        }
        assert_eq!(
            (scratch.candidates.as_ptr(), scratch.seen.as_ptr()),
            pointers
        );
        for (token, (&count, &prob)) in counts.iter().zip(&expected).enumerate() {
            let empirical = f64::from(count) / total;
            assert!(
                (empirical - prob).abs() < 0.015,
                "candidate {candidate}, token {token}: empirical {empirical} vs expected {prob}"
            );
        }
    }
    Ok(())
}

#[test]
fn candidates_drawn_from_a_draft_emit_the_target_distribution_and_are_kept_more_often() -> Result<()>
{
    let logits = [0.4, 2.2, 1.3, 0.9, -0.5, 1.7];
    let sampling = Sampling {
        temperature: 0.7,
        top_k: Some(5),
        top_p: 0.92,
        ..Sampling::default()
    };
    let history = SamplingHistory::default();
    let expected = probabilities(&logits, &sampling, history)?;
    // The draft over- and under-weights retained tokens and proposes one the filters drop.
    let listed = [(1u32, 0.375f32), (5, 0.125), (2, 0.375), (4, 0.125)];
    let mut table = DraftTable::new(1, listed.len());
    table.set(0, listed.into_iter())?;
    let draft = table.row(0);
    let mut scratch = SamplingWorkspace::with_capacity(logits.len())?;
    let grid = 200u32;
    let total = f64::from(grid * grid);
    let mut emitted = [0.0; 6];
    let mut kept = 0.0;
    for (candidate, proposed) in listed {
        let cell = f64::from(proposed) / total;
        for a in 0..grid {
            for c in 0..grid {
                let uniforms = [a, c].map(|step| (f64::from(step) + 0.5) / f64::from(grid));
                let outcome = verify_drafted(
                    &logits,
                    &sampling,
                    history,
                    candidate,
                    draft,
                    uniforms.into(),
                    &mut scratch,
                )?;
                let token = match outcome {
                    OneHotOutcome::Accepted => {
                        kept += cell;
                        candidate
                    }
                    OneHotOutcome::Replaced(token) => token,
                };
                emitted[token as usize] += cell;
            }
        }
    }
    for (token, (emitted, expected)) in emitted.iter().zip(&expected).enumerate() {
        assert!(
            (emitted - expected).abs() < 0.01,
            "token {token}: emitted {emitted} vs target {expected}"
        );
    }
    // Rejection sampling keeps exactly the mass both distributions share.
    let shared: f64 = listed
        .iter()
        .map(|&(token, q)| f64::from(q).min(expected[token as usize]))
        .sum();
    assert!(
        (kept - shared).abs() < 0.01,
        "kept {kept} vs shared {shared}"
    );
    Ok(())
}

#[test]
fn a_draft_equal_to_the_target_is_always_kept() -> Result<()> {
    let logits = [0.0f32; 4];
    let sampling = Sampling {
        temperature: 1.0,
        ..Sampling::default()
    };
    let mut table = DraftTable::new(2, 4);
    table.set(1, (0..4).map(|token| (token, 0.25)))?;
    assert!(table.row(0).is_none(), "an unset row has no distribution");
    let outcome = verify_drafted(
        &logits,
        &sampling,
        SamplingHistory::default(),
        2,
        table.row(1),
        (1.0 - f64::EPSILON, 1.0 - f64::EPSILON),
        &mut SamplingWorkspace::default(),
    )?;
    assert_eq!(outcome, OneHotOutcome::Accepted);
    Ok(())
}

/// Vocabulary larger than several ranking rounds, so draws cross round boundaries.
const WIDE_VOCABULARY: usize = 5_000;

/// Deterministic logits on a coarse grid, so many tokens tie and order falls to token index.
fn wide_logits(seed: u64) -> Vec<f32> {
    (0..WIDE_VOCABULARY as u64)
        .map(|index| {
            let level = (index.wrapping_mul(2_654_435_761) ^ seed).rem_euclid(97);
            f32::from(u16::try_from(level).unwrap_or(0)) / 16.0
        })
        .collect()
}

/// Full-sort reference of the filtered distribution: retained tokens in sampling order with
/// their unnormalized weights.
fn reference_filtered(logits: &[f32], sampling: &Sampling) -> Vec<(usize, f64)> {
    let mut candidates: Vec<_> = logits.iter().copied().enumerate().collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    if let Some(k) = sampling.top_k {
        candidates.truncate(k);
    }
    let maximum = f64::from(candidates[0].1);
    let mut weighted: Vec<(usize, f64)> = candidates
        .iter()
        .map(|(index, logit)| {
            let weight = ((f64::from(*logit) - maximum) / f64::from(sampling.temperature)).exp();
            (*index, weight)
        })
        .filter(|(_, weight)| *weight >= f64::from(sampling.min_p))
        .collect();
    let threshold = weighted.iter().map(|(_, w)| w).sum::<f64>() * f64::from(sampling.top_p);
    let mut cumulative = 0.0;
    let mut retained = weighted.len();
    for (position, (_, weight)) in weighted.iter().enumerate() {
        cumulative += weight;
        if sampling.top_p < 1.0 && cumulative >= threshold {
            retained = position + 1;
            break;
        }
    }
    weighted.truncate(retained);
    weighted
}

fn reference_draw(weighted: &[(usize, f64)], uniform: f64) -> Result<u32> {
    let sum: f64 = weighted.iter().map(|(_, w)| w).sum();
    let mut cumulative = 0.0;
    for (index, weight) in weighted {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the reference rounds each probability to F32 as the sampling contract does"
        )]
        let probability = (weight / sum) as f32;
        cumulative += f64::from(probability);
        if uniform < cumulative {
            return token(*index);
        }
    }
    token(
        weighted
            .last()
            .ok_or_else(|| Error::invariant("empty reference"))?
            .0,
    )
}

#[test]
fn wide_vocabularies_draw_past_the_first_ranking_round_like_a_full_sort() -> Result<()> {
    let mut scratch = SamplingWorkspace::with_capacity(WIDE_VOCABULARY)?;
    for seed in 0..8_u64 {
        let logits = wide_logits(seed);
        // High temperature flattens the distribution, so draws walk thousands of candidates.
        for (temperature, top_k, top_p, min_p) in [
            (0.7, None, 1.0, 0.0),
            (8.0, None, 1.0, 0.0),
            (8.0, None, 0.97, 0.0),
            (8.0, Some(3_000), 0.9, 0.5),
            (1.5, Some(600), 1.0, 0.01),
            // Weights span exp(-6/8)..1 here, so min-p drops the lower third without top-k.
            (8.0, None, 1.0, 0.6),
            (8.0, None, 0.8, 0.6),
        ] {
            let sampling = Sampling {
                seed,
                temperature,
                top_k,
                top_p,
                min_p,
                ..Sampling::default()
            };
            let weighted = reference_filtered(&logits, &sampling);
            let expected = probabilities(&logits, &sampling, SamplingHistory::default())?;
            let sum: f64 = weighted.iter().map(|(_, w)| w).sum();
            for (index, weight) in &weighted {
                assert!((expected[*index] - weight / sum).abs() < 1e-12);
            }
            let retained = expected.iter().filter(|p| **p > 0.0).count();
            assert_eq!(retained, weighted.len());
            for position in 0..64 {
                assert_eq!(
                    sample_reusing(&logits, &sampling, seed, position, &mut scratch)?,
                    reference_draw(&weighted, random(seed, seed, position))?,
                );
            }
        }
    }
    Ok(())
}

#[test]
fn wide_vocabulary_rejections_draw_the_residual_in_sampling_order() -> Result<()> {
    let logits = wide_logits(3);
    let mut scratch = SamplingWorkspace::with_capacity(WIDE_VOCABULARY)?;
    // Without a nucleus cut the residual walk itself ranks past the first round.
    for top_p in [1.0, 0.95] {
        let sampling = Sampling {
            temperature: 8.0,
            top_p,
            ..Sampling::default()
        };
        let weighted = reference_filtered(&logits, &sampling);
        for excluded in [0, RANK_CHUNK + 44, weighted.len() - 1] {
            let candidate =
                u32::try_from(weighted[excluded].0).map_err(|_| Error::invalid("token"))?;
            let residual: Vec<_> = weighted
                .iter()
                .enumerate()
                .filter(|(position, _)| *position != excluded)
                .map(|(_, entry)| *entry)
                .collect();
            let total: f64 = residual.iter().map(|(_, w)| w).sum();
            for correction in [0.0, 0.25, 0.5, 0.75, 0.999, 1.0 - f64::EPSILON] {
                // Acceptance above any one candidate's probability forces the residual draw.
                let outcome = verify_one_hot(
                    &logits,
                    &sampling,
                    SamplingHistory::default(),
                    candidate,
                    (0.999_999, correction),
                    &mut scratch,
                )?;
                let mut cumulative = 0.0;
                let expected = residual
                    .iter()
                    .find(|(_, weight)| {
                        cumulative += weight;
                        correction * total < cumulative
                    })
                    .map_or(residual[residual.len() - 1].0, |(index, _)| *index);
                assert_eq!(outcome, OneHotOutcome::Replaced(token(expected)?));
            }
        }
    }
    Ok(())
}

#[test]
fn a_draw_past_the_rounded_mass_falls_back_to_the_last_ranked_token() -> Result<()> {
    let logits = wide_logits(5);
    let sampling = Sampling {
        temperature: 8.0,
        ..Sampling::default()
    };
    let weighted = reference_filtered(&logits, &sampling);
    let mut scratch = SamplingWorkspace::with_capacity(WIDE_VOCABULARY)?;
    prepare(
        &logits,
        &sampling,
        SamplingHistory::default(),
        None,
        &mut scratch,
    )?;
    let filtered = filter(&sampling, &mut scratch)?;
    // Above any F32-rounded cumulative mass, the draw ranks everything and takes the last.
    let last = weighted.last().ok_or_else(|| Error::invariant("empty"))?.0;
    assert_eq!(draw(&mut scratch, filtered, 1.0)?, token(last)?);
    assert_eq!(reference_draw(&weighted, 1.0)?, token(last)?);
    Ok(())
}

#[test]
fn penalties_that_overflow_a_logit_are_rejected() {
    let sampling = Sampling {
        temperature: 1.0,
        min_p: 0.5,
        repetition_penalty: 0.5,
        ..Sampling::default()
    };
    let history = SamplingHistory {
        prompt: &[0],
        ..SamplingHistory::default()
    };
    let mut scratch = SamplingWorkspace::default();
    let result = sample_with_history(&[f32::MAX, 0.0], &sampling, 1, 0, history, &mut scratch);
    assert!(result.is_err_and(|error| error.code == ErrorCode::InvalidInput));
}
