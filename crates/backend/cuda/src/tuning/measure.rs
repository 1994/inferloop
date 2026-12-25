//! Shared paired graph measurement, statistical validation, and release-policy guards.
use super::search::Trial;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::jit::JitOptions;
use crate::kernel_source::runtime::{Graph, Timing};
use infer_core::{Error, Result};
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Winners must beat the baseline by this factor on an independent trial.
pub const MIN_CONFIRM_SPEEDUP: f32 = 1.02;
/// Measurement warmup wall-clock duration per arm pair.
pub const WARMUP_MS: u64 = 50;
/// Measurement repetition window wall-clock duration per arm pair.
pub const REP_MS: u64 = 100;
/// Minimum paired repetitions required for a valid trial.
pub const MIN_REPS: usize = 10;
/// Maximum paired repetitions captured in a measurement window.
pub const MAX_REPS: usize = 30;
/// Paired repetitions of one streaming measurement.
const STREAMING_REPS: usize = 5;
/// CUDA JIT optimization level required for representative kernel timing.
pub const RELEASE_JIT_OPT_LEVEL: u8 = 3;
/// Linear interpolation weight of both central samples for an even-sized median.
const MEDIAN_INTERPOLATION: f32 = 0.5;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedTimes {
    pub baseline_ms: Vec<f32>,
    pub candidate_ms: Vec<f32>,
    pub baseline_median_ms: f32,
    pub candidate_median_ms: f32,
    pub speedup: f32,
}

/// First measured arm of every pair, retained so cached evidence is auditable.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MeasurementOrder {
    /// Legacy entries lack the arm order and cannot satisfy the current protocol.
    #[default]
    Unspecified,
    BaselineFirst,
    CandidateFirst,
}

/// Median of paired timing samples, or `NaN` when empty.
///
/// The halve-then-add form keeps the midpoint of two large samples from overflowing the way
/// `(lo + hi) / 2` would.
pub fn median(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return f32::NAN;
    }
    let mut ordered = samples.to_vec();
    ordered.sort_by(f32::total_cmp);
    let lo = (ordered.len() - 1) / 2;
    let hi = ordered.len() / 2;
    if lo == hi {
        ordered[lo]
    } else {
        ordered[lo] / 2.0 + ordered[hi] / 2.0
    }
}

/// Median preserving `quantile_ms(0.5)` bit-reproducibility for strict sample validation.
pub fn sample_median(samples: &[f32]) -> Option<f32> {
    if samples.is_empty()
        || samples
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f32::total_cmp);
    let lo = sorted.len().saturating_sub(1) / 2;
    let hi = sorted.len() / 2;
    let value = if lo == hi {
        sorted[lo]
    } else {
        let lower = sorted[lo] * MEDIAN_INTERPOLATION;
        let upper = sorted[hi] * MEDIAN_INTERPOLATION;
        lower + upper
    };
    Some(value)
}

/// Validate that paired timing samples, medians, and speedup ratio agree bit-for-bit.
pub fn times_valid(times: &PairedTimes) -> bool {
    !times.baseline_ms.is_empty()
        && times.baseline_ms.len() == times.candidate_ms.len()
        && sample_median(&times.baseline_ms)
            .is_some_and(|m| m.to_bits() == times.baseline_median_ms.to_bits())
        && sample_median(&times.candidate_ms)
            .is_some_and(|m| m.to_bits() == times.candidate_median_ms.to_bits())
        && times
            .baseline_ms
            .iter()
            .chain(&times.candidate_ms)
            .all(|t| t.is_finite() && *t > 0.0)
        && times.baseline_median_ms.is_finite()
        && times.baseline_median_ms > 0.0
        && times.candidate_median_ms.is_finite()
        && times.candidate_median_ms > 0.0
        && times.speedup.is_finite()
        && times.speedup > 0.0
        && times.speedup.to_bits()
            == (times.baseline_median_ms / times.candidate_median_ms).to_bits()
}

/// Paired samples with medians and speedup; `None` unless valid under [`times_valid`].
pub fn paired_times(baseline: &[f32], candidate: &[f32]) -> Option<PairedTimes> {
    let baseline_median_ms = sample_median(baseline)?;
    let candidate_median_ms = sample_median(candidate)?;
    let times = PairedTimes {
        baseline_ms: baseline.to_vec(),
        candidate_ms: candidate.to_vec(),
        baseline_median_ms,
        candidate_median_ms,
        speedup: baseline_median_ms / candidate_median_ms,
    };
    times_valid(&times).then_some(times)
}

pub fn ordered_times(
    first: &[f32],
    second: &[f32],
    order: MeasurementOrder,
) -> Result<PairedTimes> {
    let (baseline, candidate) = match order {
        MeasurementOrder::BaselineFirst => (first, second),
        MeasurementOrder::CandidateFirst => (second, first),
        MeasurementOrder::Unspecified => {
            return Err(Error::invalid("tuning measurement arm order missing"));
        }
    };
    paired_times(baseline, candidate).ok_or_else(|| Error::invalid("tuning paired timing samples"))
}

/// Canonical [`Timing`] options shared across all paired tuning measurements.
#[must_use]
pub const fn timing_options(clear_l2: bool) -> Timing {
    Timing {
        warmup: Duration::from_millis(WARMUP_MS),
        rep: Duration::from_millis(REP_MS),
        min_reps: MIN_REPS,
        max_reps: MAX_REPS,
        clear_l2,
    }
}

/// Time two captured graphs paired across the standard warmup/rep windows in arm `order`.
pub fn measure_graphs(
    device: &CudaDevice,
    baseline: &Graph,
    candidate: &Graph,
    clear_l2: bool,
    order: MeasurementOrder,
) -> Result<PairedTimes> {
    paired(
        device,
        baseline,
        candidate,
        &timing_options(clear_l2),
        order,
    )
}

/// Time two captured graphs over an operand larger than the L2 cache, which every launch reads
/// from memory whatever ran before it: a few pairs settle such a choice, without a cache flush.
pub fn measure_streaming(
    device: &CudaDevice,
    baseline: &Graph,
    candidate: &Graph,
) -> Result<PairedTimes> {
    let options = Timing {
        warmup: Duration::ZERO,
        rep: Duration::ZERO,
        min_reps: STREAMING_REPS,
        max_reps: STREAMING_REPS,
        clear_l2: false,
    };
    paired(
        device,
        baseline,
        candidate,
        &options,
        MeasurementOrder::BaselineFirst,
    )
}

/// Time two captured graphs paired under `options` in arm `order`: the one paired frame every
/// tuner measures through, so arm order, samples and medians mean the same in every record.
fn paired(
    device: &CudaDevice,
    baseline: &Graph,
    candidate: &Graph,
    options: &Timing,
    order: MeasurementOrder,
) -> Result<PairedTimes> {
    let run = |graph: &Graph| device.tile().sync(graph.launch());
    let (first, second) = match order {
        MeasurementOrder::BaselineFirst => (baseline, candidate),
        MeasurementOrder::CandidateFirst => (candidate, baseline),
        MeasurementOrder::Unspecified => {
            return Err(Error::invalid("tuning measurement arm order missing"));
        }
    };
    let (a, b) = device
        .tile()
        .time_paired(options, || run(first), || run(second))
        .map_err(device_error)?;
    ordered_times(a.times_ms(), b.times_ms(), order)
}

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
