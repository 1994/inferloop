//! F32-state WY column partition search; no device name controls a kernel or tile.
mod capture;
mod reference;
use super::engine::{FamilyMemo, TunableFamily, TuningEngine};
use super::hardware::HardwareContext;
use super::measure::{MIN_REPS, measure_cold_warm, require_release_jit};
use super::resident_gemm::{MeasurementOrder, ResidentTuningSession};
use super::search::{self, Evidence, FormerTrial, Protocol, Record};
use crate::device::CudaDevice;
use capture::{Captured, fingerprint};
use infer_core::{Error, Result};
use reference::Fixture;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::cell::Cell;

// Quarter columns pass synthetic F64 but fail the predeclared full-model quality gate.
// Keep them diagnostic-only until their full-model quality is independently qualified.
const SCHEMA: &str = "wy32:recursive-unit-triangle:bf16-components3-products6:f32-state:f64-abs2e-5:regular+weak-correlated-v1:columns-full-half-v2";
const SHAPE_RANK: usize = 4;
const SUPPORTED_DIMS: [usize; 2] = [32, 128];
const CHUNK_ROWS: usize = 32;
const MAX_LANES: usize = 256;
const MAX_F64_ERROR: f64 = 2e-5;
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Key {
    pub hardware: String,
    pub driver_version: u32,
    pub driver_build: Option<String>,
    pub kernel_fingerprint: String,
    pub schema: String,
    pub shape: [usize; SHAPE_RANK],
}
/// The family's records in the shared table section.
pub const FAMILY: &str = "recurrent";
/// A value block measured against the full-width columns.
pub type Trial = search::Trial<usize>;
pub type Entry = Record<Key, usize>;
/// Half-width columns against full-width ones; quarter columns stay diagnostic-only.
fn protocol(dim: usize) -> Protocol<usize> {
    Protocol {
        baseline: dim,
        candidates: vec![dim / 2],
    }
}
impl Entry {
    fn valid(&self) -> bool {
        let dim = self.key.shape[2];
        supported(self.key.shape)
            && self.key.schema == SCHEMA
            && !self.key.kernel_fingerprint.is_empty()
            && self.key.driver_build.as_ref().is_none_or(|x| !x.is_empty())
            && !self.key.hardware.is_empty()
            && self.evidence.sampled(MIN_REPS)
            && self.evidence.within(MAX_F64_ERROR)
            && self
                .evidence
                .valid(&protocol(dim), |block| [dim, dim / 2].contains(&block))
    }
}

#[derive(Deserialize)]
struct LegacyTrial {
    value_block: usize,
    max_f64_error: f64,
    #[serde(flatten)]
    trial: FormerTrial,
}
#[derive(Deserialize)]
struct LegacyEntry {
    key: Key,
    selected: usize,
    search: Vec<LegacyTrial>,
    confirmation: LegacyTrial,
}

/// A record from the family's former table section in the shared form; one that does not
/// convert stays as stored. A failed trial ended the former search, so a stored one is
/// complete; its deviation is the largest of its trials'.
pub(super) fn legacy(stored: Value) -> Value {
    convert(&stored).unwrap_or(stored)
}

fn convert(stored: &Value) -> Option<Value> {
    let legacy = LegacyEntry::deserialize(stored).ok()?;
    let max_error = legacy
        .search
        .iter()
        .chain([&legacy.confirmation])
        .map(|trial| trial.max_f64_error)
        .reduce(f64::max);
    let trial = |legacy: LegacyTrial| legacy.trial.into_trial(legacy.value_block);
    let entry = Entry {
        key: legacy.key,
        evidence: Evidence {
            selected: legacy.selected,
            exact_candidates_verified: true,
            trials: legacy
                .search
                .into_iter()
                .map(trial)
                .collect::<Option<_>>()?,
            rejected: Some(Vec::new()),
            confirmation: trial(legacy.confirmation)?,
            max_error,
        },
    };
    serde_json::to_value(entry).ok()
}
fn supported([kh, vh, dim, lanes]: [usize; SHAPE_RANK]) -> bool {
    kh > 0
        && vh > 0
        && vh.is_multiple_of(kh)
        && SUPPORTED_DIMS.contains(&dim)
        && lanes > 0
        && lanes <= MAX_LANES
        && lanes.is_multiple_of(CHUNK_ROWS)
}
fn memo() -> &'static FamilyMemo<Key, Entry> {
    static M: FamilyMemo<Key, Entry> = FamilyMemo::new("WY tuning cache poisoned");
    &M
}

struct RecurrentFamily<'a> {
    device: &'a CudaDevice,
    baseline: usize,
    session: &'a ResidentTuningSession,
}

impl TunableFamily for RecurrentFamily<'_> {
    type Key = Key;
    type Choice = usize;

    fn family_name(&self) -> &'static str {
        FAMILY
    }

    fn is_persistable(&self, key: &Self::Key) -> bool {
        key.driver_build.is_some()
    }

    fn hardware_default(&self, _hw: &HardwareContext) -> Self::Choice {
        self.baseline
    }

    fn validate_record(&self, record: &Record<Self::Key, Self::Choice>) -> bool {
        record.valid()
    }

    fn reject_invalid_cached(&self) -> bool {
        true
    }

    fn invalid_cache_error(&self) -> &'static str {
        "invalid WY paired/numerical cache evidence"
    }

    fn permits_search(&self) -> bool {
        self.session.permits_recurrent_search()
    }

    fn measure(
        &mut self,
        _hw: &HardwareContext,
        key: Self::Key,
    ) -> Result<Option<Record<Self::Key, Self::Choice>>> {
        tune(self.device, key, self.session)
    }
}

pub(crate) fn select(
    device: &CudaDevice,
    shape: [usize; SHAPE_RANK],
    autotune: bool,
    session: &ResidentTuningSession,
) -> Option<usize> {
    if !supported(shape) {
        return None;
    }
    match resolve(device, shape, autotune, session) {
        Ok(block) => Some(block),
        Err(error) => {
            tracing::warn!(target:"infer::tuning",?shape,%error,"WY tuning failed: per-token fallback");
            None
        }
    }
}
fn resolve(
    device: &CudaDevice,
    shape: [usize; SHAPE_RANK],
    autotune: bool,
    session: &ResidentTuningSession,
) -> Result<usize> {
    let hw = HardwareContext::for_device(device)?;
    let key = Key {
        hardware: hw.hardware_json().to_owned(),
        driver_version: hw.driver_api(),
        driver_build: hw.driver_build_owned(),
        kernel_fingerprint: fingerprint(device, shape)?,
        schema: SCHEMA.into(),
        shape,
    };
    let mut family = RecurrentFamily {
        device,
        baseline: shape[2],
        session,
    };
    let outcome = TuningEngine::new(&hw, session.store().clone(), autotune).resolve(
        &mut family,
        key,
        Some(memo()),
    )?;
    Ok(outcome.choice)
}
/// Measure `block` in `order`, failing when its deviation from the F64 reference on either
/// fixture, before or after timing, reaches the family's tolerance; `error` keeps the largest
/// accepted deviation.
fn trial(
    device: &CudaDevice,
    (base, fixture, correlated): (&Captured, &Fixture, &Fixture),
    block: usize,
    order: MeasurementOrder,
    error: &Cell<f64>,
) -> Result<Trial> {
    let candidate = Captured::new(device, fixture, block)?;
    let mut max_f64_error = candidate.verify(device, fixture)?;
    let adversarial = Captured::new(device, correlated, block)?;
    max_f64_error = max_f64_error.max(adversarial.verify(device, correlated)?);
    drop(adversarial);
    let measured = measure_cold_warm(device, &base.graph, &candidate.graph, block, order)?;
    max_f64_error = max_f64_error.max(candidate.verify(device, fixture)?);
    if !(max_f64_error.is_finite() && (0.0..MAX_F64_ERROR).contains(&max_f64_error)) {
        return Err(Error::invalid(format!(
            "WY F64 deviation {max_f64_error} beyond {MAX_F64_ERROR}"
        )));
    }
    error.set(error.get().max(max_f64_error));
    Ok(measured)
}
pub(super) fn tune(
    device: &CudaDevice,
    key: Key,
    session: &ResidentTuningSession,
) -> Result<Option<Entry>> {
    require_release_jit("WY")?;
    let fixture = Fixture::new(key.shape, false)?;
    let correlated = Fixture::new(key.shape, true)?;
    let baseline = key.shape[2];
    let base = Captured::new(device, &fixture, baseline)?;
    base.verify(device, &fixture)?;
    let error = Cell::new(0.0);
    let shape = key.shape;
    let Some(mut evidence) = search::run(
        &protocol(baseline),
        || session.permits_recurrent_search(),
        |block, order| trial(device, (&base, &fixture, &correlated), block, order, &error),
        |block, error| {
            tracing::warn!(target:"infer::tuning",?shape,block,%error,"WY candidate rejected");
            Ok(())
        },
    )?
    else {
        return Ok(None);
    };
    evidence.max_error = Some(error.get());
    let entry = Entry { key, evidence };
    if !entry.valid() {
        return Err(Error::invariant("incomplete WY tuning entry"));
    }
    Ok(Some(entry))
}

#[cfg(test)]
mod tests;
