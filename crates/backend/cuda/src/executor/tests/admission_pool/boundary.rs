//! A drafting sequence's prompt replays whole through its snapshot boundary.
use super::{chunk, draft_rows, fixture};
use crate::constants::{KV_BLOCK_TOKENS, MTP_KV_OFFSET};
use crate::executor::CudaExecutor;
use infer_core::{Result, StateId};
use infer_ir::{ExecutionInput, OutputReadout, TokenBuffer};
use std::ops::Range;

/// Largest logit or hidden difference allowed between a prompt replayed in one graph and in two:
/// the two graphs have different widths, so their reductions may round differently.
const TOLERANCE: f32 = 0.35;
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
        .map(|speculation| speculation.last_hidden.clone())
        .unwrap_or_default()
}

/// The state a passed boundary leaves equals the state of a prompt that ended there, for the
/// target and for the draft head.
#[test]
#[ignore = "cuda-model: real CUDA/MTP2 checkpoint; run under safe-run with an explicit fixture"]
fn passed_boundary_snapshot_matches_a_prompt_ending_there() -> Result<()> {
    let mut backend = fixture()?;
    backend.capture_funded_pool();
    assert!(backend.snapshots_inside_chunk());
    let prompt = TokenBuffer::from(
        (0..PROMPT as u32)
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
        backend.reuse_prefix_shared(restored, &prompt, PROMPT - 1)?,
        boundary
    );
    let hidden = worst(&draft_hidden(&backend, restored), &reference_hidden);
    let slots = [whole, restored].map(|state| backend.states[&state].home);
    if let [Some(whole), Some(restored)] = slots {
        let rows = boundary - MTP_KV_OFFSET;
        assert_eq!(
            draft_rows(&backend, whole, rows)?,
            draft_rows(&backend, restored, rows)?,
        );
    }
    let resumed = chunk(&mut backend, restored, tail, None)?;
    let logits = worst(&resumed, &reference);
    println!("passed boundary: hidden differs by {hidden}, logits by {logits}");
    assert!(hidden < TOLERANCE, "draft hidden differs by {hidden}");
    assert!(logits < TOLERANCE, "restored logits differ by {logits}");
    assert_eq!(argmax(&resumed), argmax(&reference));
    for state in [cut, whole, restored] {
        backend.release_state(state)?;
    }
    Ok(())
}
