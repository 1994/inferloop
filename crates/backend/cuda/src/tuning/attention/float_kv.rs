//! Prefill choice of an unquantized cache.
//!
//! A BF16 cache whose shape faster specialized kernels cover is settled here: one replaces the
//! catalog default only after both match an independent F64 reference and it wins the timing. Each
//! contender is measured against the default alone, under its own record; of several that win, the
//! one that spends the smallest share of the default's time serves.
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
use crate::tuning::{median, resolve_table, search};
use fixture::{Fixture, Span};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_PREFILL_FA3_BF16, ATTENTION_PREFILL_FA3_GATHERED, ATTENTION_PREFILL_FA3_WIDE,
};
use infer_ir::KvCacheEncoding;
use infer_ir::kernel_catalog::{KernelCell, MeasuredEvidence};
use std::iter::once;

const SCHEMA: &str = "prefill-bf16-kv:direct-bf16-qkv:f64-rows1e-2-l2-2e-2:all-rows-vs-default:permuted-pages:tail-history-window:cold-warm-ab-ba-v1";
/// A kernel that has to win its place.
#[derive(Debug)]
struct Contender {
    choice: Choice,
    cell: &'static KernelCell,
    /// Its records in the shared table section.
    family: &'static str,
}

const CONTENDERS: [Contender; 2] = [
    Contender {
        choice: Choice::Mma {
            variant: Variant::Fa3Wide,
        },
        cell: &ATTENTION_PREFILL_FA3_WIDE,
        family: "bf16_kv_attention",
    },
    Contender {
        choice: Choice::Mma {
            variant: Variant::Fa3Gathered,
        },
        cell: &ATTENTION_PREFILL_FA3_GATHERED,
        family: "bf16_kv_attention_gathered",
    },
];
/// The kernel every contender is measured against.
const DEFAULT: Choice = Choice::Mma {
    variant: Variant::FlashInferFa3,
};
pub type Entry = Qualification<Key, Choice>;

fn valid(contender: &Contender, entry: &Entry) -> bool {
    let shape = entry.key.shape;
    let timed = histories(shape, fixture::capacity(shape));
    current_digest(&entry.key, SCHEMA)
        && shape.runs(contender.cell)
        && entry.verified_fixtures == fixture::SPANS
        && entry.verified_elements == fixture::SPANS * shape.lanes * shape.heads * shape.dim
        && entry.within(fixture::MAX_ERROR)
        && entry.timed(&timed)
        && (entry.selected == DEFAULT || entry.selected == contender.choice && wins(entry))
}

/// No timed history regresses past the short-prompt bound, and every cached one confirms.
fn wins(entry: &Entry) -> bool {
    entry.forward.iter().chain(&entry.reverse).all(accepted)
}

/// Share of the default's time the measured kernel took, over every timed history: the long ones,
/// where a prompt spends its time, weigh the most.
fn time_share(entry: &Entry) -> f32 {
    let (mut baseline, mut candidate) = (0.0, 0.0);
    for case in entry.forward.iter().chain(&entry.reverse) {
        for times in [&case.cold, &case.warm] {
            baseline += median(&times.baseline_ms);
            candidate += median(&times.candidate_ms);
        }
    }
    candidate / baseline
}

/// The fastest contender that won its place, or the default.
fn fastest(entries: &[Entry]) -> Choice {
    entries
        .iter()
        .filter(|entry| entry.selected != DEFAULT)
        .min_by(|a, b| time_share(a).total_cmp(&time_share(b)))
        .map_or(DEFAULT, |entry| entry.selected)
}

/// What a search left for one graph shape.
#[derive(Clone, Copy, Debug)]
struct Outcome {
    choice: Choice,
    /// Every contender was judged. Otherwise a later load may still measure the rest.
    finished: bool,
}

fn memo() -> &'static FamilyMemo<Key, Outcome> {
    static MEMO: FamilyMemo<Key, Outcome> = FamilyMemo::new("BF16 KV attention memo poisoned");
    &MEMO
}

/// The choice of the next wider settled graph, for a graph between two settled ones on the same
/// heads, cache and device. Loading settles only the widest and the narrowest prompt graph; the
/// ones between them run the same tiles over fewer rows. Without a narrower settled graph, `key`
/// may be the narrowest one itself, whose own search did not finish: it keeps the default.
fn between(memo: &FamilyMemo<Key, Outcome>, key: &Key) -> Result<Option<Choice>> {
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
    if !narrower.is_some_and(|outcome| outcome.finished) {
        return Ok(None);
    }
    let wider = memo.nearest(|settled| lanes_beside(settled).filter(|&lanes| lanes > own))?;
    Ok(wider.map(|outcome| outcome.choice))
}

/// Whether this load may still time kernels; the times of a debug build say nothing.
fn may_measure(session: &ResidentTuningSession) -> bool {
    !cfg!(debug_assertions) && session.permits_attention_search()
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
        && once(&ATTENTION_PREFILL_FA3_BF16)
            .chain(CONTENDERS.iter().map(|contender| contender.cell))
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

/// `choice` and what replaces it if its module does not load, most preferred first: a contender is
/// only ever chosen after the default passed the same check.
pub(crate) fn stages(choice: Choice) -> impl Iterator<Item = Choice> {
    let contends = CONTENDERS
        .iter()
        .any(|contender| contender.choice == choice);
    once(choice).chain(contends.then_some(DEFAULT))
}

fn resolve(
    device: &CudaDevice,
    shape: Shape,
    autotune: bool,
    session: &ResidentTuningSession,
) -> Result<Choice> {
    let hw = HardwareContext::for_device(device)?;
    let key = Key::new(&hw, artifact_identity(), SCHEMA, shape);
    if let Some(known) = memo().get(&key)?
        && (known.finished || !autotune || !may_measure(session))
    {
        return Ok(known.choice);
    }
    let path = session.store().path();
    let table = if key.is_persistable() {
        resolve_table(path)?
    } else {
        None
    };
    let stored = CONTENDERS.each_ref().map(|contender| {
        search::find(table.as_ref()?, contender.family, &key, |entry: &Entry| {
            valid(contender, entry)
                && evidence_admits_choice(
                    device,
                    shape,
                    KvCacheEncoding::Bf16,
                    entry.selected,
                    entry.cell.as_ref(),
                )
        })
    });
    let complete = stored.iter().all(Option::is_some);
    let (outcome, source) = if autotune && !complete {
        (search_kernels(device, &key, stored, session)?, "measured")
    } else if stored.iter().any(Option::is_some) {
        let entries: Vec<_> = stored.into_iter().flatten().collect();
        let choice = fastest(&entries);
        let finished = complete;
        (Outcome { choice, finished }, "table-cache")
    } else if let Some(choice) = between(memo(), &key)? {
        // Not remembered: a later load may measure this width as its widest.
        tracing::info!(target:"infer::tuning",?shape,?choice,source="wider-graph","BF16 KV attention selected");
        return Ok(choice);
    } else {
        return Ok(DEFAULT);
    };
    let Outcome { choice, finished } = outcome;
    tracing::info!(target:"infer::tuning",?shape,?choice,source,finished,"BF16 KV attention selected");
    memo().insert(key, outcome)?;
    Ok(choice)
}

/// Settle `key`, measuring the contenders without a `stored` record. A kernel that fails its
/// numerics is never returned: a failing contender leaves the others and the default, a failing
/// default leaves the portable kernel, and that one failing too leaves the canonical prefill. The
/// default is checked whatever is left of the load's search allowance.
fn search_kernels(
    device: &CudaDevice,
    key: &Key,
    stored: [Option<Entry>; CONTENDERS.len()],
    session: &ResidentTuningSession,
) -> Result<Outcome> {
    let shape = key.shape;
    let fixture = Fixture::new(device, shape)?;
    if let Err(error) = fixture.verify(DEFAULT) {
        let portable = Choice::Mma {
            variant: Variant::FlashInfer,
        };
        tracing::warn!(target:"infer::tuning",?shape,%error,"default BF16 KV attention failed its numerics: portable kernel");
        let choice = match fixture.verify(portable) {
            Ok(_) => portable,
            Err(error) => {
                tracing::warn!(target:"infer::tuning",?shape,%error,"portable BF16 KV attention failed its numerics: canonical prefill");
                Choice::Simt
            }
        };
        let finished = true;
        return Ok(Outcome { choice, finished });
    }
    let mut entries = Vec::with_capacity(CONTENDERS.len());
    let mut finished = true;
    for (contender, stored) in CONTENDERS.iter().zip(stored) {
        if let Some(entry) = stored {
            entries.push(entry);
            continue;
        }
        match qualify(device, key, contender, &fixture, session) {
            Ok(Some(entry)) => {
                report(key, contender, &entry, session);
                entries.push(entry);
            }
            // The load's search allowance is spent.
            Ok(None) => {
                finished = false;
                break;
            }
            Err(error) => {
                tracing::warn!(target:"infer::tuning",?shape,candidate=?contender.choice,%error,"BF16 KV attention candidate rejected");
            }
        }
    }
    let choice = fastest(&entries);
    Ok(Outcome { choice, finished })
}

/// Keep a finished measurement for later loads and log what it found.
fn report(key: &Key, contender: &Contender, entry: &Entry, session: &ResidentTuningSession) {
    let cached =
        key.is_persistable() && search::put(session.store().path(), contender.family, key, entry);
    for case in entry.forward.iter().chain(&entry.reverse) {
        tracing::info!(target:"infer::tuning",shape=?key.shape,candidate=?contender.choice,history=case.case,cold=case.cold.speedup(),warm=case.warm.speedup(),cached,"BF16 KV attention speedup");
    }
}

/// Check `contender` against the reference and the default, then time both over every history.
/// `None` once the load's search allowance is spent, and in debug builds, whose times say nothing.
fn qualify(
    device: &CudaDevice,
    key: &Key,
    contender: &Contender,
    fixture: &Fixture<'_>,
    session: &ResidentTuningSession,
) -> Result<Option<Entry>> {
    if !may_measure(session) {
        return Ok(None);
    }
    let shape = key.shape;
    let max_f64_error = fixture
        .verify(contender.choice)?
        .max(fixture.agree(DEFAULT, contender.choice)?);
    let timed = |order| -> Result<Option<Vec<Case>>> {
        let mut cases = Vec::new();
        for history in histories(shape, fixture::capacity(shape)) {
            if !session.permits_attention_search() {
                return Ok(None);
            }
            let span = Span::full(shape, history);
            let (base, candidate) = (
                fixture.capture(DEFAULT, span)?,
                fixture.capture(contender.choice, span)?,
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
        entry.selected = contender.choice;
    }
    entry.cell = entry
        .selected
        .cell()
        .and_then(|cell| MeasuredEvidence::for_cell(cell, &device.cell_target()));
    if !valid(contender, &entry) {
        return Err(Error::invariant("incomplete BF16 KV attention evidence"));
    }
    Ok(Some(entry))
}

#[cfg(test)]
mod tests;
