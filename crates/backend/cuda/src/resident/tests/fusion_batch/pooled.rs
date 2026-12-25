//! The actual draft pool against one fusion per slot.
use super::super::super::fusion_batch::{captures, with_row_reference};
use crate::kernel_source::runtime::bf16;
use crate::resident::slot_batch::narrow_widths;
use crate::{
    device::CudaDevice,
    loading::{LoadOptions, LoadedModel},
};
use infer_core::{Error, ModelId, Result};
use infer_model_providers::default_registry;
use std::env::var;

/// How much farther from the row reference the batched fusion may land than the row reference
/// itself lands when its hidden input is rounded to BF16, which is the rounding batching adds.
const TOLERANCE: f64 = 1.25;

#[test]
#[ignore = "cuda-model: requires CUDA and INFER_TEST_MODEL; run release inside safe-run"]
fn pooled_fusion_matches_the_row_reference() -> Result<()> {
    let loaded = checkpoint_fixture()?;
    for width in [2, 5, 16, 17, 32] {
        compare_pool(&loaded, width)?;
    }
    Ok(())
}

fn checkpoint_fixture() -> Result<LoadedModel> {
    CudaDevice::enable_kernel_cache()?;
    let path = var("INFER_TEST_MODEL").map_err(|error| Error::invalid(error.to_string()))?;
    LoadedModel::open(
        default_registry()?,
        CudaDevice::new(0)?,
        path,
        ModelId::ONE,
        LoadOptions {
            prefill_width: 64,
            verification_width: 3,
            mtp_depth: 2,
            autotune: false,
            chunked_recurrent: false,
            ..LoadOptions::with_machine_table()
        },
    )
}

fn compare_pool(loaded: &LoadedModel, width: usize) -> Result<()> {
    let hidden = loaded.model().hidden_size;
    let before = captures();
    let mut candidate = loaded
        .draft_slot_pool(width, 64, None)?
        .ok_or_else(|| Error::invariant("checkpoint draft pool missing"))?;
    // The pool also captures a graph per narrow decode rung, and each qualifies on its own width.
    let rungs = narrow_widths(loaded.draft_graph().unwrap(), width, 0)
        .into_iter()
        .chain([width])
        .filter(|&rung| rung > 1)
        .count();
    assert_eq!(
        captures() - before,
        2 * rungs,
        "qualified fusion or original row captures must match the actual pool geometry"
    );
    let before = captures();
    let mut reference = with_row_reference(|| loaded.draft_slot_pool(width, 64, None))?
        .ok_or_else(|| Error::invariant("checkpoint reference pool missing"))?;
    assert_eq!(
        captures(),
        before,
        "original row fallback must remain available"
    );
    let mut noisy = with_row_reference(|| loaded.draft_slot_pool(width, 64, None))?
        .ok_or_else(|| Error::invariant("checkpoint reference pool missing"))?;
    // One row's distance is as good as random, so the mean over the pool is what must agree.
    let (mut batched, mut rounded) = (0.0, 0.0);
    for round in 0..4 {
        let mut active: Vec<_> = (0..width)
            .filter(|slot| round != 1 || slot % 2 == 0)
            .collect();
        if round == 2 {
            active.reverse();
        }
        if round == 3 {
            for slot in [0, width - 1] {
                let position = candidate.cursors()[slot] - 1;
                candidate.rewind_external(slot, position)?;
                reference.rewind_external(slot, position)?;
                noisy.rewind_external(slot, position)?;
            }
        }
        let external: Vec<_> = active
            .iter()
            .map(|&slot| external_row(hidden, slot, round))
            .collect();
        let lanes: Vec<_> = active
            .iter()
            .map(|&slot| {
                let position = candidate.cursors()[slot];
                (
                    slot,
                    u32::try_from(100 + slot + round).unwrap(),
                    position + 1,
                    position,
                )
            })
            .collect();
        let external: Vec<_> = external.iter().map(Vec::as_slice).collect();
        let read_logits = round != 2;
        let actual =
            candidate.run_external_readout(loaded.device(), &lanes, &external, read_logits)?;
        let expected =
            reference.run_external_readout(loaded.device(), &lanes, &external, read_logits)?;
        let bf16_rows: Vec<Vec<f32>> = external
            .iter()
            .map(|row| row.iter().map(|v| bf16::from_f32(*v).to_f32()).collect())
            .collect();
        let bf16_rows: Vec<_> = bf16_rows.iter().map(Vec::as_slice).collect();
        let floor = noisy.run_external_readout(loaded.device(), &lanes, &bf16_rows, read_logits)?;
        assert_eq!(actual.len(), expected.len());
        for ((actual, floor), expected) in actual.iter().zip(&floor).zip(&expected) {
            for (actual, floor, expected) in [
                (&actual.0, &floor.0, &expected.0),
                (&actual.1, &floor.1, &expected.1),
            ] {
                batched += distance(actual, expected);
                rounded += distance(floor, expected);
            }
        }
        assert_eq!(candidate.cursors(), reference.cursors());
    }
    assert!(
        batched <= TOLERANCE * rounded,
        "width {width}: {batched} against {rounded}"
    );
    Ok(())
}

/// A repeatable external hidden row, different per slot and round.
fn external_row(hidden: usize, slot: usize, round: usize) -> Vec<f32> {
    (0..hidden)
        .map(|index| {
            (f32::from(u16::try_from((index + slot * 7 + round * 11) % 43).unwrap()) - 21.0) / 37.0
        })
        .collect()
}

/// Relative L2 distance of `actual` from `expected`; zero for the empty rows of a pass that read
/// no logits.
fn distance(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let norm = |values: &mut dyn Iterator<Item = f32>| {
        values
            .map(|value| f64::from(value).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    norm(&mut actual.iter().zip(expected).map(|(a, b)| a - b))
        / norm(&mut expected.iter().copied()).max(f64::MIN_POSITIVE)
}
