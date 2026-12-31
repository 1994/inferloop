//! A drafting sequence's prompt replays whole through its snapshot boundary.
use super::{chunk, draft_rows, drafting_fixture};
use crate::constants::{KV_BLOCK_TOKENS, MTP_KV_OFFSET};
use crate::executor::CudaExecutor;
use infer_core::{Result, StateId};
use infer_ir::{ExecutionInput, OutputReadout, TokenBuffer};
use std::ops::Range;

const PROMPT: usize = 600;
const CAPACITY: usize = 1024;

fn worst(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f32::max)
}

fn argmax(row: &[f32]) -> Option<usize> {
    (0..row.len()).max_by(|&left, &right| row[left].total_cmp(&row[right]))
}

/// The hidden row the sequence's draft head continues from.
fn draft_hidden(backend: &CudaExecutor, state: StateId) -> Vec<f32> {
    backend.states[&state]
        .speculation
        .as_ref()
        .map_or_default(|speculation| speculation.session.last_hidden().to_vec())
}

/// The state a passed boundary leaves equals the state of a prompt that ended there, for the
/// target and for the draft head.
#[test]
#[ignore = "cuda-model: real CUDA/MTP2 checkpoint; run under safe-run with an explicit fixture"]
fn passed_boundary_snapshot_matches_a_prompt_ending_there() -> Result<()> {
    passed_boundary_matches(2)
}

/// The same without a draft head: the prompt graph alone stores what the snapshot needs.
#[test]
#[ignore = "cuda-model: real CUDA/MTP2 checkpoint; run under safe-run with an explicit fixture"]
fn passed_boundary_snapshot_matches_without_a_draft() -> Result<()> {
    passed_boundary_matches(0)
}

fn passed_boundary_matches(mtp_depth: usize) -> Result<()> {
    let mut backend = drafting_fixture(mtp_depth)?;
    backend.capture_funded_pool();
    assert!(backend.snapshots_inside_chunk());
    let prompt = TokenBuffer::from(
        (0_u32..)
            .take(PROMPT)
            .map(|index| 1000 + index * 7)
            .collect::<Vec<u32>>(),
    );
    let boundary = (PROMPT / KV_BLOCK_TOKENS - 1) * KV_BLOCK_TOKENS;
    let span = |range: Range<usize>, readout| -> Result<ExecutionInput> {
        Ok(ExecutionInput::Prefill {
            span: prompt.span(range)?,
            readout,
        })
    };
    let (cut, whole, restored) = (StateId::ONE, StateId::new(2)?, StateId::new(3)?);

    // The reference ends one replay at the boundary and publishes nothing.
    backend.reserve_state_for(cut, CAPACITY, OutputReadout::Logits)?;
    chunk(
        &mut backend,
        cut,
        span(0..boundary, OutputReadout::None)?,
        None,
    )?;
    let reference_hidden = draft_hidden(&backend, cut);
    let tail = span(boundary..PROMPT, OutputReadout::Logits)?;
    let reference = chunk(&mut backend, cut, tail.clone(), None)?;

    backend.reserve_state_for(whole, CAPACITY, OutputReadout::Logits)?;
    let passed = chunk(
        &mut backend,
        whole,
        span(0..PROMPT, OutputReadout::Logits)?,
        Some(boundary),
    )?;
    assert_eq!(argmax(&passed), argmax(&reference));

    backend.reserve_state_for(restored, CAPACITY, OutputReadout::Logits)?;
    assert_eq!(
        backend.reuse_prefix(restored, &prompt, PROMPT - 1)?,
        boundary
    );
    let hidden = worst(&draft_hidden(&backend, restored), &reference_hidden);
    let slots = [whole, restored].map(|state| backend.states[&state].home);
    if mtp_depth > 0
        && let [Some(whole), Some(restored)] = slots
    {
        let rows = boundary - MTP_KV_OFFSET;
        assert_eq!(
            draft_rows(&backend, whole, rows)?,
            draft_rows(&backend, restored, rows)?,
        );
    }
    let resumed = chunk(&mut backend, restored, tail, None)?;
    let logits = worst(&resumed, &reference);
    assert!(hidden == 0.0, "draft hidden differs by {hidden}");
    assert!(logits == 0.0, "restored logits differ by {logits}");
    assert_eq!(argmax(&resumed), argmax(&reference));
    for state in [cut, whole, restored] {
        backend.release_state(state)?;
    }
    Ok(())
}
