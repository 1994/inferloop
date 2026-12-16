//! The legacy projection tile search on the live device, through the shared protocol.
use super::super::legacy_gemv::{candidates, tune};
use super::super::search::Protocol;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::bf16;
use crate::mlp::{Matrix, ProjectionWeight};
use crate::strategy::default_tiling;
use infer_core::Result;

/// A decode projection large enough that tiles differ: 4096 outputs over 4096 inputs.
const ROWS: usize = 4096;
const COLUMNS: usize = 4096;
/// Distinct values per weight pattern period.
const PATTERN: usize = 61;
const PATTERN_CENTER: f32 = 30.0;
const PATTERN_SCALE: f32 = 1.0 / 64.0;

#[test]
#[ignore = "cuda-device: requires CUDA hardware"]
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
    for t in &evidence.trials {
        eprintln!(
            "{:?}: cold {:.3}x warm {:.3}x",
            t.choice, t.cold.speedup, t.warm.speedup
        );
    }
    eprintln!("selected {:?} (baseline {baseline:?})", evidence.selected);
    Ok(())
}
