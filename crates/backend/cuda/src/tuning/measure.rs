//! Trials of a candidate against its baseline, and the release-policy guards around them.
use super::search::Trial;
use crate::device::CudaDevice;
pub use crate::device::paired_timing::{
    MAX_REPS, MIN_REPS, MeasurementOrder, PairedTimes, REP_MS, WARMUP_MS, measure_graphs, median,
    times_valid,
};
use crate::kernel_source::jit::JitOptions;
use crate::kernel_source::runtime::Graph;
use infer_core::{Error, Result};

/// Winners must beat the baseline by this factor on an independent trial.
pub const MIN_CONFIRM_SPEEDUP: f32 = 1.02;
/// CUDA JIT optimization level required for representative kernel timing.
pub const RELEASE_JIT_OPT_LEVEL: u8 = 3;
/// Measure both cold (L2-flushed) and warm paired timing windows for a candidate choice.
pub fn measure_cold_warm<C: Copy>(
    device: &CudaDevice,
    baseline: &Graph,
    candidate: &Graph,
    choice: C,
    order: MeasurementOrder,
) -> Result<Trial<C>> {
    let cold = measure_graphs(device, baseline, candidate, true, order)?;
    let warm = measure_graphs(device, baseline, candidate, false, order)?;
    if cold.baseline_ms.len() < MIN_REPS || warm.baseline_ms.len() < MIN_REPS {
        return Err(Error::invalid(
            "tuning trial collected fewer than MIN_REPS paired samples",
        ));
    }
    let measured = Trial {
        choice,
        order,
        cold,
        warm,
    };
    if !measured.valid() {
        return Err(Error::invalid("invalid paired timing samples"));
    }
    Ok(measured)
}

/// Require release build without device debug info and CUDA JIT O3 before benchmarking kernels.
pub fn require_release_jit(family: &str) -> Result<()> {
    let compile = JitOptions::default();
    if cfg!(debug_assertions)
        || compile.device_debug()
        || compile
            .opt_level()
            .is_some_and(|opt| opt != RELEASE_JIT_OPT_LEVEL)
    {
        return Err(Error::invalid(format!(
            "{family} tuning requires release build and CUDA JIT O3"
        )));
    }
    Ok(())
}
