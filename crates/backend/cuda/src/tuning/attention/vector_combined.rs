//! Combined vector key/consumer refinement, selected only from verified tuning entries.
//!
//! The hardware search that produces those entries is deliberately deferred: an entry reaches
//! this layer only after a GPU gate has proven the candidate bit-exact and measured it against
//! the qualified vector kernel. With no such entry the selection path returns the incoming
//! baseline unchanged, so adding this layer cannot alter existing behaviour.
use super::exact;
use super::{Choice, Key, Shape, current_digest, reference};
use crate::device::CudaDevice;
use crate::launch::attention_oxide::Support;
use crate::launch::attention_oxide::shared_identity;
use crate::launch::attention_oxide::vector_identity;
use crate::tuning::MIN_CONFIRM_SPEEDUP;
use crate::tuning::qualify::{Case, Qualification};
use crate::tuning::resident_gemm::ResidentTuningSession;
use crate::tuning::resolve_table;
use crate::tuning::search;
use crate::tuning::shipped_table;
use infer_core::digest::lower_hex;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::ATTENTION_PREFILL_VECTOR_COMBINED;
use infer_ir::KvCacheEncoding;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    sync::{Mutex, OnceLock},
};

pub(super) const SCHEMA: &str = "vector-combined-key128:shared-kv32:gqa6:q2:canonical-f32:original-append:short-no-regress5:history8k32k:cold-warm-ab-ba-v1";
pub(super) const HISTORIES: [usize; 3] = [0, 8192, 32512];
const MAX_SHORT_REGRESSION: f32 = 1.05;

pub(super) fn supported(shape: Shape) -> bool {
    shape.runs(&ATTENTION_PREFILL_VECTOR_COMBINED)
}
/// The case confirms the candidate, or regresses by at most the short-history allowance.
fn accepted(case: &Case) -> bool {
    let minimum = if case.case == 0 {
        1.0 / MAX_SHORT_REGRESSION
    } else {
        MIN_CONFIRM_SPEEDUP
    };
    case.cold.speedup() >= minimum && case.warm.speedup() >= minimum
}
/// The family's records in the shared table section.
pub const FAMILY: &str = "vector_combined_attention";
pub type Entry = Qualification<Key, Choice>;
pub(super) fn valid(entry: &Entry) -> bool {
    if !supported(entry.key.shape) {
        return false;
    }
    let cell_ok = entry.cell.as_ref().is_none_or(|ev| {
        entry
            .selected
            .cell()
            .is_some_and(|cell| ev.cell == cell.id().as_str())
    });
    let elements = entry.key.shape.lanes * entry.key.shape.heads * entry.key.shape.dim;
    current_digest(&entry.key, SCHEMA)
        && cell_ok
        && entry.verified_fixtures == reference::FIXTURES
        && entry.verified_elements == reference::FIXTURES * elements
        && entry.history_verified_elements == HISTORIES.len() * elements
        && entry.within(super::MAX_ERROR)
        && entry.timed(&HISTORIES)
        && (entry.selected == Choice::VectorSharedKv
            || entry.selected == Choice::VectorSharedKvCombined
                && entry.forward.iter().chain(&entry.reverse).all(accepted))
}
type Memo = Mutex<BTreeMap<Key, Entry>>;
fn memo() -> &'static Memo {
    static MEMO: OnceLock<Memo> = OnceLock::new();
    MEMO.get_or_init(|| Mutex::new(BTreeMap::new()))
}
/// Combined artifact identity, kept out of the vector layer's fingerprint; the method is the
/// key's schema.
pub(super) fn fingerprint(base: &str) -> String {
    lower_hex(&Sha256::digest(format!(
        "{}:{}:{}:{}",
        base,
        shared_identity(),
        vector_identity(),
        Support::combined_identity(),
    )))
}
fn key(device: &CudaDevice, shape: Shape) -> Result<Key> {
    let base = exact::key(device, shape)?;
    let kernels = fingerprint(&base.kernels);
    Ok(Key::scoped(base.device, kernels, SCHEMA, base.shape))
}
/// The selection is decided purely by validated evidence; an absent entry keeps `baseline`.
pub(super) fn decide(baseline: Choice, entry: Option<&Entry>) -> Result<Choice> {
    let Some(entry) = entry else {
        return Ok(baseline);
    };
    if !valid(entry) {
        return Err(Error::invalid("incomplete vector combined cache evidence"));
    }
    Ok(entry.selected)
}
pub(crate) fn select(
    device: &CudaDevice,
    shape: Shape,
    session: &ResidentTuningSession,
    baseline: Choice,
) -> Choice {
    if baseline != Choice::VectorSharedKv || !supported(shape) {
        return baseline;
    }
    match resolve(device, shape, session, baseline) {
        Ok(choice) => choice,
        Err(error) => {
            tracing::warn!(target:"infer::tuning",?shape,%error,"vector combined tuning failed: qualified vector fallback");
            baseline
        }
    }
}
fn resolve(
    device: &CudaDevice,
    shape: Shape,
    session: &ResidentTuningSession,
    baseline: Choice,
) -> Result<Choice> {
    if !super::cell_eligible_on_device(
        device,
        shape,
        KvCacheEncoding::Fp8E4m3,
        &ATTENTION_PREFILL_VECTOR_COMBINED,
    ) {
        return Ok(baseline);
    }
    let key = key(device, shape)?;
    if let Some(entry) = memo()
        .lock()
        .map_err(|_| Error::invariant("vector combined memo poisoned"))?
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
            let choice = decide(baseline, Some(&entry))?;
            memo()
                .lock()
                .map_err(|_| Error::invariant("vector combined memo poisoned"))?
                .insert(key, entry);
            tracing::debug!(target:"infer::tuning",?shape,?choice,source="table-cache","vector combined selected");
            return Ok(choice);
        }
    }
    Ok(baseline)
}
