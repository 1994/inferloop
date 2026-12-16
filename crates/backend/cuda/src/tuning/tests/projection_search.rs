//! The legacy projection tile search on the live device, through the shared protocol.
use super::super::legacy_gemv::{candidates, tune};
use super::super::search::Protocol;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::bf16;
use crate::mlp::{Matrix, ProjectionWeight};
use crate::strategy::{LinearTiling, default_tiling};
use crate::tuning::MIN_REPS;
use infer_core::Result;

/// A decode projection large enough that tiles differ: 4096 outputs over 4096 inputs.
const ROWS: usize = 4096;
const COLUMNS: usize = 4096;
/// Distinct values per weight pattern period.
const PATTERN: usize = 61;
const PATTERN_CENTER: f32 = 30.0;
const PATTERN_SCALE: f32 = 1.0 / 64.0;

#[test]
#[ignore = "cuda-bench: requires CUDA, a release build and safe-run; paired cold/warm tile search"]
fn projection_tile_search_records_complete_shared_evidence() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let values = (0..ROWS * COLUMNS)
        .map(|i| {
            let step = u16::try_from(i % PATTERN).unwrap_or_default();
            bf16::from_f32((f32::from(step) - PATTERN_CENTER) * PATTERN_SCALE)
        })
        .collect();
    let weight = ProjectionWeight::Dense(Matrix::upload(&device, values, &[ROWS, COLUMNS])?);
    let trial = tune(&device, &weight)?;
    let baseline = default_tiling()?;
    let evidence = &trial.evidence;
    // Every other tile measured baseline-first or rejected with a reason, and the selection
    // confirmed candidate-first: the rules every search record is held to.
    assert_eq!(trial.baseline, baseline);
    assert_eq!(trial.selected, evidence.selected);
    let protocol = Protocol {
        baseline,
        candidates: candidates(baseline)?,
    };
    assert!(
        evidence.valid(&protocol, |_| true),
        "incomplete search evidence"
    );
    // Every tile of this dense shape builds and matches, so each one is measured in full.
    assert_eq!(evidence.rejected.as_deref(), Some(&[][..]));
    assert_eq!(evidence.trials.len(), protocol.candidates.len());
    assert!(evidence.sampled(MIN_REPS));
    assert!(
        evidence
            .max_error
            .is_some_and(|error| error.is_finite() && error >= 0.0)
    );
    for t in &evidence.trials {
        eprintln!(
            "{:?}: cold {:.3}x warm {:.3}x",
            t.choice, t.cold.speedup, t.warm.speedup
        );
    }
    eprintln!("selected {:?} (baseline {baseline:?})", evidence.selected);
    Ok(())
}

#[test]
fn projection_candidates_cover_the_grid_once_without_the_baseline() -> Result<()> {
    let baseline = default_tiling()?;
    let tiles = candidates(baseline)?;
    for (i, tile) in tiles.iter().enumerate() {
        assert!(!tiles[..i].contains(tile), "{tile:?} listed twice");
    }
    assert!(!tiles.contains(&baseline));
    // Every row count in {1, 4, 8, 16} with every column width in {128, 256, 512}.
    for rows in [1, 4, 8, 16] {
        for columns in [128, 256, 512] {
            let tile = LinearTiling::new(rows, columns)?;
            assert!(
                tile == baseline || tiles.contains(&tile),
                "{rows}x{columns} missing"
            );
        }
    }
    assert_eq!(tiles.len(), 11);
    Ok(())
}
