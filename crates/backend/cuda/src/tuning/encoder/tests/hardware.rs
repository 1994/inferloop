//! Encoder tuning on the live device: the measured search, not recorded evidence.
use super::super::{build_key, tune_shape};
use crate::device::CudaDevice;
use crate::tuning::encoder::{AttentionChoice, Choice, Shape};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::ENCODER_ATTENTION_CUTLASS;

/// Qwen3-VL vision attention: 16 heads of 64 over packed images.
const VISION_ATTENTION: Shape = Shape::attention(16, 16, 64, 0);

#[test]
#[ignore = "cuda-device: requires CUDA hardware and a release build"]
fn vision_attention_search_measures_the_cutlass_cell() -> Result<()> {
    if cfg!(debug_assertions) {
        return Err(Error::unsupported(
            "encoder tuning measures only in release builds",
        ));
    }
    let device = CudaDevice::new(0)?;
    // The precompiled source carries the CUTLASS artifact; the cuTile source carries none, and
    // then the search must not schedule it at all.
    let runs = ENCODER_ATTENTION_CUTLASS.runs_on(&device.cell_target());
    assert!(
        runs || cfg!(feature = "cuda-tile"),
        "the CUTLASS encoder attention cell must run on this device"
    );
    let shape = VISION_ATTENTION.admit_cutlass(runs);
    let entry = tune_shape(&device, build_key(&device, shape)?)?
        .ok_or_else(|| Error::invariant("encoder attention search was interrupted"))?;
    assert!(entry.valid(), "the search must produce complete evidence");
    for cutlass in [
        AttentionChoice::CutlassWide,
        AttentionChoice::CutlassCompact,
    ] {
        let trial = entry
            .evidence
            .trials
            .iter()
            .find(|trial| trial.choice == Choice::Attention(cutlass));
        assert!(
            trial.is_some(),
            "{cutlass:?} must be measured, not rejected: {:?}",
            entry.evidence.rejected
        );
    }
    for trial in &entry.evidence.trials {
        eprintln!(
            "{:?}: cold {:.3}x warm {:.3}x",
            trial.choice, trial.cold.speedup, trial.warm.speedup
        );
    }
    eprintln!(
        "selected {:?}, max error {:?}",
        entry.evidence.selected, entry.evidence.max_error
    );
    Ok(())
}
