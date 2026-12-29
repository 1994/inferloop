//! Exact Rust SIMT alternatives use the same device-scoped pre-capture tuning contract.
//!
//! The canonical kernel and the Rust SIMT one accumulate in different orders and use different
//! exponentials, so their bits differ; each is held to the F64 reference over its full output.
use super::capture;
use super::{
    Choice, Key, Shape,
    capture::Captured,
    current_digest,
    reference::{self, Fixture},
};
use crate::device::CudaDevice;
#[cfg(test)]
use crate::device::device_error;
use crate::tuning::hardware::HardwareContext;
use crate::tuning::measure::require_release_jit;
use crate::tuning::qualify::{Case, Qualification};
use crate::tuning::resident_gemm::ResidentTuningSession;
use crate::tuning::resolve_table;
use crate::tuning::search;
use crate::tuning::shipped_table;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::ATTENTION_PREFILL_RUST_SIMT;
use infer_ir::KvCacheEncoding;
use infer_ir::kernel_catalog::MeasuredEvidence;
use std::{
    collections::BTreeMap,
    sync::{Mutex, OnceLock},
};

pub(super) const SCHEMA: &str = "simt-cu:fp8-e4m3-kv:f32-q-out:canonical-d256:original-append:full-f64-each:fixtures4:history-cold-warm-ab-ba-v2";
const SUPPORTED_LANES: [usize; 4] = [64, 256, 1024, 2048];
pub(super) const TIMED_FIXTURES: [usize; 2] = [0, 1];

pub(super) fn supported(s: Shape) -> bool {
    s.runs(&ATTENTION_PREFILL_RUST_SIMT) && SUPPORTED_LANES.contains(&s.lanes)
}
/// The family's records in the shared table section.
pub const FAMILY: &str = "exact_attention";
pub type Entry = Qualification<Key, Choice>;
pub(super) fn valid(entry: &Entry) -> bool {
    let cell_ok = entry.cell.as_ref().is_none_or(|ev| {
        entry
            .selected
            .cell()
            .is_some_and(|cell| ev.cell == cell.id().as_str())
    });
    supported(entry.key.shape)
        && cell_ok
        && current_digest(&entry.key, SCHEMA)
        && entry.verified_fixtures == reference::FIXTURES
        && entry.verified_elements
            == reference::FIXTURES
                * entry.key.shape.lanes
                * entry.key.shape.heads
                * entry.key.shape.dim
        && entry.within(super::MAX_ERROR)
        && entry.timed(&TIMED_FIXTURES)
        && (entry.selected == Choice::Simt
            || entry.selected == Choice::RustSimt && entry.confirmed())
}
type Memo = Mutex<BTreeMap<Key, Entry>>;
pub(super) fn memo() -> &'static Memo {
    static MEMO: OnceLock<Memo> = OnceLock::new();
    MEMO.get_or_init(|| Mutex::new(BTreeMap::new()))
}
pub(super) fn key(device: &CudaDevice, shape: Shape) -> Result<Key> {
    let hw = HardwareContext::for_device(device)?;
    Ok(Key::new(
        &hw,
        capture::native_fingerprint(device, shape)?,
        SCHEMA,
        shape,
    ))
}
pub(crate) fn select(
    device: &CudaDevice,
    shape: Shape,
    autotune: bool,
    session: &ResidentTuningSession,
) -> Choice {
    if !supported(shape) {
        return Choice::Simt;
    }
    match resolve(device, shape, autotune, session) {
        Ok(choice) => choice,
        Err(error) => {
            tracing::warn!(target:"infer::tuning",?shape,%error,"exact attention tuning failed: canonical fallback");
            Choice::Simt
        }
    }
}
fn resolve(
    device: &CudaDevice,
    shape: Shape,
    autotune: bool,
    session: &ResidentTuningSession,
) -> Result<Choice> {
    if !super::cell_eligible_on_device(
        device,
        shape,
        KvCacheEncoding::Fp8E4m3,
        &ATTENTION_PREFILL_RUST_SIMT,
    ) {
        return Ok(Choice::Simt);
    }
    let key = key(device, shape)?;
    if let Some(entry) = memo()
        .lock()
        .map_err(|_| Error::invariant("exact attention memo poisoned"))?
        .get(&key)
    {
        return Ok(entry.selected);
    }
    let path = session.store().path();
    let local = if key.is_persistable() {
        resolve_table(path)?
    } else {
        None
    };
    for table in [local.as_deref(), Some(shipped_table()?)]
        .into_iter()
        .flatten()
    {
        if let Some(entry) = key
            .is_persistable()
            .then(|| {
                search::find::<Key, Entry>(table, FAMILY, &key, |entry| {
                    super::evidence_admits_choice(
                        device,
                        shape,
                        KvCacheEncoding::Fp8E4m3,
                        entry.selected,
                        entry.cell.as_ref(),
                    )
                })
            })
            .flatten()
        {
            if !valid(&entry) {
                return Err(Error::invalid("incomplete exact attention cache evidence"));
            }
            memo()
                .lock()
                .map_err(|_| Error::invariant("exact attention memo poisoned"))?
                .insert(key, entry.clone());
            tracing::debug!(target:"infer::tuning",?shape,?entry.selected,source="table-cache","exact attention selected");
            return Ok(entry.selected);
        }
    }
    // Wide quadratic F64 proofs are prepared offline, never added to model startup.
    if shape.lanes > SUPPORTED_LANES[1] || !autotune || !session.permits_attention_search() {
        return Ok(Choice::Simt);
    }
    let Some(entry) = tune(device, key.clone(), session)? else {
        return Ok(Choice::Simt);
    };
    let cached = key.is_persistable() && search::put(path, FAMILY, &key, &entry);
    tracing::debug!(target:"infer::tuning",?shape,?entry.selected,cached,
        verified_elements=entry.verified_elements,max_f64_error=entry.max_f64_error,"exact attention hardware choice");
    let choice = entry.selected;
    memo()
        .lock()
        .map_err(|_| Error::invariant("exact attention memo poisoned"))?
        .insert(key, entry);
    Ok(choice)
}
fn cases(
    device: &CudaDevice,
    key: &Key,
    fixtures: &[Fixture],
    reverse: bool,
    session: &ResidentTuningSession,
) -> Result<Option<Vec<Case>>> {
    let mut cases = Vec::new();
    for index in TIMED_FIXTURES {
        if !session.permits_attention_search() {
            return Ok(None);
        }
        let native = Captured::new(device, &fixtures[index], Choice::Simt)?;
        let rust = Captured::new(device, &fixtures[index], Choice::RustSimt)?;
        cases.push(Case {
            case: index,
            cold: super::measure(device, &native, &rust, true, reverse)?,
            warm: super::measure(device, &native, &rust, false, reverse)?,
        });
    }
    if cases.len() != TIMED_FIXTURES.len() {
        return Err(Error::invariant(format!(
            "incomplete exact attention cases {:?}",
            key.shape
        )));
    }
    Ok(Some(cases))
}
pub(super) fn tune(
    device: &CudaDevice,
    key: Key,
    session: &ResidentTuningSession,
) -> Result<Option<Entry>> {
    require_release_jit("exact attention")?;
    let mut fixtures = Vec::new();
    let mut verified_elements = 0;
    let mut max_error = 0.0_f64;
    for index in 0..reference::FIXTURES {
        if !session.permits_attention_search() {
            return Ok(None);
        }
        let fixture = Fixture::new(key.shape, index)?;
        let native = Captured::new(device, &fixture, Choice::Simt)?;
        let rust = Captured::new(device, &fixture, Choice::RustSimt)?;
        max_error = max_error
            .max(native.verify(device, &fixture)?)
            .max(rust.verify(device, &fixture)?);
        verified_elements += fixture.expected.len();
        fixtures.push(fixture);
    }
    let Some(forward) = cases(device, &key, &fixtures, false, session)? else {
        return Ok(None);
    };
    let Some(reverse) = cases(device, &key, &fixtures, true, session)? else {
        return Ok(None);
    };
    let selected = if forward.iter().chain(&reverse).all(Case::confirmed) {
        Choice::RustSimt
    } else {
        Choice::Simt
    };
    let target = device.cell_target();
    let cell = selected
        .cell()
        .and_then(|cell| MeasuredEvidence::for_cell(cell, &target));
    let entry = Entry {
        key,
        selected,
        verified_fixtures: fixtures.len(),
        verified_elements,
        max_f64_error: max_error,
        forward,
        reverse,
        history_verified_elements: 0,
        cell,
    };
    if !valid(&entry) {
        return Err(Error::invariant("incomplete exact attention proof"));
    }
    Ok(Some(entry))
}

#[cfg(test)]
pub(crate) fn validate_and_cache(
    device: &CudaDevice,
    shape: Shape,
    session: &ResidentTuningSession,
) -> Result<Choice> {
    let key = key(device, shape)?;
    let entry = tune(device, key.clone(), session)?
        .ok_or_else(|| Error::invalid("offline exact attention proof budget expired"))?;
    if !valid(&entry) || !search::put(session.store().path(), FAMILY, &key, &entry) {
        return Err(Error::invalid(
            "offline exact attention proof could not be cached",
        ));
    }
    println!(
        "WIDE_EXACT_ATTENTION_TUNING {}",
        serde_json::to_string(&entry).map_err(device_error)?
    );
    Ok(entry.selected)
}
