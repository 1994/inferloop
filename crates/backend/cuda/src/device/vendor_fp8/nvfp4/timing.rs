//! One-pair rejection, AB search and independently captured BA confirmation.
/// Fresh AB search followed by separately recaptured BA confirmation.
pub(super) const SEARCH_TRIALS: usize = 2;
use super::Shape;
#[cfg(all(test, feature = "cuda-tile"))]
use super::tests;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::Graph;
use crate::kernel_source::runtime::Timing;
use crate::tuning::nvfp4_lt::Trial;
use crate::tuning::resident_gemm::{MeasurementOrder, PairedTimes};
use crate::tuning::{MIN_CONFIRM_SPEEDUP, measure_graphs, measure_graphs_with};
use infer_core::Result;
use std::time::Duration;
/// Stop gross losers before the normal sample count.
const CANARY_MAX_RATIO: f32 = 1.10;
pub(super) fn confirm(
    device: &CudaDevice,
    a: &Graph,
    b: &Graph,
    fresh_a: &Graph,
    fresh_b: &Graph,
    shape: Shape,
) -> Result<Option<Vec<Trial>>> {
    #[cfg(test)]
    super::CONFIRMATIONS.fetch_add(1, super::Ordering::Relaxed);
    let canary = Timing {
        warmup: Duration::ZERO,
        rep: Duration::ZERO,
        min_reps: 1,
        max_reps: 1,
        clear_l2: true,
    };
    let canary = measure_graphs_with(device, a, b, &canary, MeasurementOrder::BaselineFirst)?;
    if canary.candidate_median_ms > canary.baseline_median_ms * CANARY_MAX_RATIO {
        tracing::debug!(target:"infer::tuning",?shape,"vendor FP4 canary rejected");
        return Ok(None);
    }
    let mut trials = Vec::new();
    for reverse in [false, true] {
        let (left, right) = if reverse { (fresh_a, fresh_b) } else { (a, b) };
        let cold = one(device, left, right, shape, true, reverse)?;
        if cold.speedup < MIN_CONFIRM_SPEEDUP {
            return Ok(None);
        }
        let warm = one(device, left, right, shape, false, reverse)?;
        if warm.speedup < MIN_CONFIRM_SPEEDUP {
            return Ok(None);
        }
        trials.push(Trial {
            order: if reverse {
                MeasurementOrder::CandidateFirst
            } else {
                MeasurementOrder::BaselineFirst
            },
            cold,
            warm,
        });
    }
    Ok(Some(trials))
}
fn one(
    device: &CudaDevice,
    a: &Graph,
    b: &Graph,
    shape: Shape,
    clear_l2: bool,
    reverse: bool,
) -> Result<PairedTimes> {
    let order = if reverse {
        MeasurementOrder::CandidateFirst
    } else {
        MeasurementOrder::BaselineFirst
    };
    let times = measure_graphs(device, a, b, clear_l2, order)?;
    tracing::debug!(target:"infer::tuning",?shape,clear_l2,reverse,
        baseline_ms=times.baseline_median_ms,candidate_ms=times.candidate_median_ms,
        "vendor FP4 paired confirmation");
    #[cfg(test)]
    #[cfg(feature = "cuda-tile")]
    tests::evidence(
        &serde_json::json!({"phase":"vendor_fp4_confirm","m":shape.m,
        "n":shape.n,"k":shape.k,"clear_l2":clear_l2,"reverse":reverse,
        "baseline_ms":times.baseline_median_ms,"candidate_ms":times.candidate_median_ms,
        "speedup":times.speedup}),
    );
    Ok(times)
}
