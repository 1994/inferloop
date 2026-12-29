//! Prefill choice of an unquantized cache.
//!
//! A BF16 cache whose shape a faster specialized kernel covers is settled here: the kernel replaces
//! the catalog default only after both match an independent F64 reference and it wins the timing.
//! Every other cache keeps the bridge search of [`mma_f32`].
mod fixture;
use super::mma::{accepted, histories};
use super::mma_f32;
use super::{Choice, Key, Shape, cell_eligible_on_device, current_digest, evidence_admits_choice};
use crate::device::CudaDevice;
use crate::launch::attention_mma::artifact_identity;
use crate::launch::attention_mma::catalog::Variant;
use crate::tuning::engine::FamilyMemo;
use crate::tuning::hardware::HardwareContext;
use crate::tuning::qualify::{Case, Qualification};
use crate::tuning::resident_gemm::{MeasurementOrder, ResidentTuningSession};
use crate::tuning::{resolve_table, search};
use fixture::{Fixture, Span};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_PREFILL_FA3_BF16, ATTENTION_PREFILL_FA3_WIDE,
};
use infer_ir::KvCacheEncoding;
use infer_ir::kernel_catalog::MeasuredEvidence;
use std::iter::once;

const SCHEMA: &str = "prefill-bf16-kv:direct-bf16-qkv:f64-rows1e-2-l2-2e-2:all-rows-vs-default:permuted-pages:tail-history-window:cold-warm-ab-ba-v1";
/// The family's records in the shared table section.
pub const FAMILY: &str = "bf16_kv_attention";
/// The kernel that has to win its place, and the default it is measured against.
const CANDIDATE: Choice = Choice::Mma {
    variant: Variant::Fa3Wide,
};
const DEFAULT: Choice = Choice::Mma {
    variant: Variant::FlashInferFa3,
};
pub type Entry = Qualification<Key, Choice>;

fn valid(entry: &Entry) -> bool {
    let shape = entry.key.shape;
    let timed = histories(shape, fixture::capacity(shape));
    current_digest(&entry.key, SCHEMA)
        && shape.runs(&ATTENTION_PREFILL_FA3_WIDE)
        && entry.verified_fixtures == fixture::SPANS
        && entry.verified_elements == fixture::SPANS * shape.lanes * shape.heads * shape.dim
        && entry.within(fixture::MAX_ERROR)
        && entry.timed(&timed)
        && (entry.selected == DEFAULT || entry.selected == CANDIDATE && wins(entry))
}

/// No timed history regresses past the short-prompt bound, and every cached one confirms.
fn wins(entry: &Entry) -> bool {
    entry.forward.iter().chain(&entry.reverse).all(accepted)
}

fn memo() -> &'static FamilyMemo<Key, Choice> {
    static MEMO: FamilyMemo<Key, Choice> = FamilyMemo::new("BF16 KV attention memo poisoned");
    &MEMO
}

/// The choice of the next wider settled graph, for a graph between two settled ones on the same
/// heads, cache and device. Loading settles only the widest and the narrowest prompt graph; the
/// ones between them run the same tiles over fewer rows. Without a narrower settled graph, `key`
/// may be the narrowest one itself, whose own search did not finish: it keeps the default.
fn between(memo: &FamilyMemo<Key, Choice>, key: &Key) -> Result<Option<Choice>> {
    let own = key.shape.lanes;
    let lanes_beside = |settled: &Key| {
        let lanes = settled.shape.lanes;
        let same = Key {
            shape: Shape { lanes, ..key.shape },
            ..key.clone()
        };
        (*settled == same).then_some(lanes)
    };
    let narrower = memo.nearest(|settled| lanes_beside(settled).filter(|&lanes| lanes < own))?;
    if narrower.is_none() {
        return Ok(None);
    }
    memo.nearest(|settled| lanes_beside(settled).filter(|&lanes| lanes > own))
}

/// The prefill of `shape` over a cache stored as `kv`, F32 or BF16. Measures only with `autotune`,
/// at model load; later calls reuse that choice, and graphs between two measured ones the wider one's.
pub(crate) fn select(
    device: &CudaDevice,
    shape: Shape,
    kv: KvCacheEncoding,
    autotune: bool,
    session: &ResidentTuningSession,
) -> Choice {
    let contested = kv == KvCacheEncoding::Bf16
        && [&ATTENTION_PREFILL_FA3_BF16, &ATTENTION_PREFILL_FA3_WIDE]
            .into_iter()
            .all(|cell| cell_eligible_on_device(device, shape, kv, cell));
    if !contested {
        return mma_f32::select(device, shape, autotune, session);
    }
    match resolve(device, shape, autotune, session) {
        Ok(choice) => choice,
        Err(error) => {
            tracing::warn!(target:"infer::tuning",?shape,%error,"BF16 KV attention search failed: default kernel");
            DEFAULT
        }
    }
}

/// `choice` and what replaces it if its module does not load, most preferred first: the wide
/// kernel is only ever chosen after the default passed the same check.
pub(crate) fn stages(choice: Choice) -> impl Iterator<Item = Choice> {
    once(choice).chain((choice == CANDIDATE).then_some(DEFAULT))
}

fn resolve(
    device: &CudaDevice,
    shape: Shape,
    autotune: bool,
    session: &ResidentTuningSession,
) -> Result<Choice> {
    let hw = HardwareContext::for_device(device)?;
    let key = Key::new(&hw, artifact_identity(), SCHEMA, shape);
    if let Some(choice) = memo().get(&key)? {
        return Ok(choice);
    }
    let path = session.store().path();
    let table = if key.is_persistable() {
        resolve_table(path)?
    } else {
        None
    };
    let stored = table.and_then(|table| {
        search::find(&table, FAMILY, &key, |entry: &Entry| {
            valid(entry)
                && evidence_admits_choice(
                    device,
                    shape,
                    KvCacheEncoding::Bf16,
                    entry.selected,
                    entry.cell.as_ref(),
                )
        })
    });
    let (choice, source) = if let Some(entry) = stored {
        (entry.selected, "table-cache")
    } else if autotune {
        (search_kernel(device, &key, session)?, "measured")
    } else if let Some(choice) = between(memo(), &key)? {
        // Not remembered: a later load may measure this width as its widest.
        tracing::info!(target:"infer::tuning",?shape,?choice,source="wider-graph","BF16 KV attention selected");
        return Ok(choice);
    } else {
        return Ok(DEFAULT);
    };
    tracing::info!(target:"infer::tuning",?shape,?choice,source,"BF16 KV attention selected");
    memo().insert(key, choice)?;
    Ok(choice)
}

/// Settle `key` by measurement. A kernel that fails its numerics is never returned: a failing
/// candidate leaves the default, a failing default leaves the portable kernel, and that one
/// failing too leaves the canonical prefill. The default is checked whatever is left of the load's
/// search allowance.
fn search_kernel(
    device: &CudaDevice,
    key: &Key,
    session: &ResidentTuningSession,
) -> Result<Choice> {
    let shape = key.shape;
    let fixture = Fixture::new(device, shape)?;
    if let Err(error) = fixture.verify(DEFAULT) {
        let portable = Choice::Mma {
            variant: Variant::FlashInfer,
        };
        tracing::warn!(target:"infer::tuning",?shape,%error,"default BF16 KV attention failed its numerics: portable kernel");
        return Ok(match fixture.verify(portable) {
            Ok(_) => portable,
            Err(error) => {
                tracing::warn!(target:"infer::tuning",?shape,%error,"portable BF16 KV attention failed its numerics: canonical prefill");
                Choice::Simt
            }
        });
    }
    let entry = match qualify(device, key, &fixture, session) {
        Ok(Some(entry)) => entry,
        Ok(None) => return Ok(DEFAULT),
        Err(error) => {
            tracing::warn!(target:"infer::tuning",?shape,%error,"wide BF16 KV attention rejected: default kernel");
            return Ok(DEFAULT);
        }
    };
    let cached = key.is_persistable() && search::put(session.store().path(), FAMILY, key, &entry);
    for case in entry.forward.iter().chain(&entry.reverse) {
        tracing::info!(target:"infer::tuning",?shape,history=case.case,cold=case.cold.speedup(),warm=case.warm.speedup(),cached,"wide BF16 KV attention speedup");
    }
    Ok(entry.selected)
}

/// Check the candidate against the reference and the default, then time both over every history.
/// `None` once the load's search allowance is spent, and in debug builds, whose times say nothing.
fn qualify(
    device: &CudaDevice,
    key: &Key,
    fixture: &Fixture<'_>,
    session: &ResidentTuningSession,
) -> Result<Option<Entry>> {
    if cfg!(debug_assertions) || !session.permits_attention_search() {
        return Ok(None);
    }
    let shape = key.shape;
    let max_f64_error = fixture
        .verify(CANDIDATE)?
        .max(fixture.agree(DEFAULT, CANDIDATE)?);
    let timed = |order| -> Result<Option<Vec<Case>>> {
        let mut cases = Vec::new();
        for history in histories(shape, fixture::capacity(shape)) {
            if !session.permits_attention_search() {
                return Ok(None);
            }
            let span = Span::full(shape, history);
            let (base, candidate) = (
                fixture.capture(DEFAULT, span)?,
                fixture.capture(CANDIDATE, span)?,
            );
            let time = |cold| {
                super::qualification_times(device, base.graph(), candidate.graph(), cold, order)
            };
            cases.push(Case {
                case: history,
                cold: time(true)?,
                warm: time(false)?,
            });
        }
        Ok(Some(cases))
    };
    let Some(forward) = timed(MeasurementOrder::BaselineFirst)? else {
        return Ok(None);
    };
    let Some(reverse) = timed(MeasurementOrder::CandidateFirst)? else {
        return Ok(None);
    };
    let mut entry = Entry {
        key: key.clone(),
        selected: DEFAULT,
        verified_fixtures: fixture::SPANS,
        verified_elements: fixture::SPANS * shape.lanes * shape.heads * shape.dim,
        history_verified_elements: 0,
        max_f64_error,
        forward,
        reverse,
        cell: None,
    };
    if wins(&entry) {
        entry.selected = CANDIDATE;
    }
    entry.cell = entry
        .selected
        .cell()
        .and_then(|cell| MeasuredEvidence::for_cell(cell, &device.cell_target()));
    if !valid(&entry) {
        return Err(Error::invariant("incomplete BF16 KV attention evidence"));
    }
    Ok(Some(entry))
}

#[cfg(test)]
mod tests;
