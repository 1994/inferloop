//! Separate F32-cache input contract; reuses the same BF16 AOT architecture cores.
mod capture;
pub(super) mod reference;
use super::{
    Choice, Key, Shape, current_digest,
    mma::{self, Case, Trial},
    qualification_times,
};
use crate::tuning::hardware::HardwareContext;
use crate::tuning::measure::require_release_jit;
use crate::tuning::resident_gemm::MeasurementOrder;
use crate::tuning::resolve_table;
use crate::tuning::search;
use crate::{
    device::CudaDevice,
    launch::attention_mma::catalog::{self, Variant},
    tuning::resident_gemm::ResidentTuningSession,
};
use capture::{Captured, Proof};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::Arch;
use infer_ir::KvCacheEncoding;
use infer_ir::kernel_catalog::{CellTarget, MeasuredEvidence};
use reference::Fixture;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    sync::{Mutex, OnceLock},
};
const SCHEMA: &str = "flashinfer-bf16-from-f32-kv:full-f64-normalized1e-2-l2-2e-2:permuted-pages:long-rows:original-append:cold-warm-ab-ba-v1";
const PROFILE: &str = "f32-cache-bf16-qkv:f32-acc:bf16-output:gpu-seqlen-v1";
const HISTORY_CASES: usize = 3;
const HISTORY_ROWS: usize = 3;
const HISTORY_HEADS: usize = 2;
const ORDERINGS: usize = 2;
const VERIFY_STAGES: usize = 2;
/// The family's records in the shared table section.
pub const FAMILY: &str = "mma_f32_attention";
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub key: Key,
    pub architecture: String,
    pub profile: String,
    pub selected: Choice,
    pub trials: Vec<Trial>,
    pub max_relative_l2: f64,
    pub history_f64_rows: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell: Option<MeasuredEvidence>,
}
impl Entry {
    pub(crate) fn valid(&self) -> bool {
        let s = self.key.shape;
        let Some(arch) = Arch::from_sm_name(&self.architecture) else {
            return false;
        };
        let target = CellTarget::cuda_architecture(arch.capability());
        let variants = Variant::contenders_on(
            &target,
            Some(s.attention_geometry()),
            Some(KvCacheEncoding::F32),
        );
        let cell_ok = self.cell.as_ref().is_none_or(|ev| {
            self.selected
                .cell()
                .is_some_and(|cell| ev.cell == cell.id().as_str())
        });
        current_digest(&self.key, SCHEMA)
            && self.profile == PROFILE
            && cell_ok
            && catalog::supported(
                &self.architecture,
                s.heads,
                s.kv_heads,
                s.dim,
                s.lanes,
                s.window,
            )
            && serde_json::from_str::<serde_json::Value>(&self.key.device.hardware)
                .ok()
                .and_then(|v| {
                    v.get("architecture")
                        .and_then(|a| a.as_str())
                        .map(str::to_owned)
                })
                .is_some_and(|a| a == self.architecture)
            && self.trials.len() == variants.len()
            && self
                .trials
                .iter()
                .zip(&variants)
                .all(|(t, v)| t.variant == *v && t.valid(s, reference::MAX_ERROR))
            && self.history_f64_rows
                == variants.len()
                    * HISTORY_CASES
                    * HISTORY_ROWS
                    * HISTORY_HEADS
                    * ORDERINGS
                    * VERIFY_STAGES
            && self.max_relative_l2.is_finite()
            && (0.0..reference::MAX_RELATIVE_L2).contains(&self.max_relative_l2)
            && (self.selected == Choice::Simt
                || self
                    .trials
                    .iter()
                    .any(|t| self.selected == Choice::Mma { variant: t.variant } && t.selectable()))
    }
}
type Memo = Mutex<BTreeMap<Key, Entry>>;
fn memo() -> &'static Memo {
    static MEMO: OnceLock<Memo> = OnceLock::new();
    MEMO.get_or_init(|| Mutex::new(BTreeMap::new()))
}
pub(crate) fn select(
    device: &CudaDevice,
    shape: Shape,
    autotune: bool,
    session: &ResidentTuningSession,
) -> Choice {
    match resolve(device, shape, autotune, session) {
        Ok(choice) => choice,
        Err(error) => {
            tracing::warn!(target:"infer::tuning",?shape,%error,"F32 KV MMA unavailable: F32 SIMT fallback");
            Choice::Simt
        }
    }
}
fn key(device: &CudaDevice, shape: Shape) -> Result<Key> {
    let hw = HardwareContext::for_device(device)?;
    Ok(Key::new(
        &hw,
        capture::fingerprint(device, shape)?,
        SCHEMA,
        shape,
    ))
}
fn resolve(
    device: &CudaDevice,
    shape: Shape,
    autotune: bool,
    session: &ResidentTuningSession,
) -> Result<Choice> {
    let architecture = &device.profile()?.architecture;
    if !catalog::supported(
        architecture,
        shape.heads,
        shape.kv_heads,
        shape.dim,
        shape.lanes,
        shape.window,
    ) {
        return Ok(Choice::Simt);
    }
    let key = key(device, shape)?;
    if let Some(e) = memo()
        .lock()
        .map_err(|_| Error::invariant("F32 MMA memo poisoned"))?
        .get(&key)
    {
        return Ok(e.selected);
    }
    let path = session.store().path();
    let table = if key.is_persistable() {
        resolve_table(path)?
    } else {
        None
    };
    let target = device.cell_target();
    let geom = Some(shape.attention_geometry());
    let kv = Some(KvCacheEncoding::F32);
    let contenders = Variant::contenders_on(&target, geom, kv);
    if let Some(e) = table.and_then(|table| {
        search::find(&table, FAMILY, &key, |e: &Entry| {
            e.trials
                .iter()
                .map(|trial| trial.variant)
                .eq(contenders.iter().copied())
                && super::evidence_admits_choice(
                    device,
                    shape,
                    KvCacheEncoding::F32,
                    e.selected,
                    e.cell.as_ref(),
                )
        })
    }) {
        if !e.valid() {
            return Err(Error::invalid(
                "incomplete F32 KV numerical/cluster evidence",
            ));
        }
        let choice = e.selected;
        memo()
            .lock()
            .map_err(|_| Error::invariant("F32 MMA memo poisoned"))?
            .insert(key, e);
        tracing::debug!(target:"infer::tuning",?shape,?choice,profile=PROFILE,source="table-cache","F32 KV MMA selected");
        return Ok(choice);
    }
    // An unmeasured shape takes the catalog's baseline FA4 variant: the scalar path is several
    // times slower, and a source-fingerprint change must not silently fall back to it.
    let untuned = || {
        let choice = Variant::resolve_on(&target, geom, kv, &[])
            .map_or(Choice::Simt, |variant| Choice::Mma { variant });
        tracing::debug!(target:"infer::tuning",?shape,?choice,profile=PROFILE,source="default","F32 KV MMA selected");
        choice
    };
    if contenders.len() <= 1 {
        return Ok(untuned());
    }
    if !autotune || !session.permits_attention_search() {
        return Ok(untuned());
    }
    let Some(e) = tune(device, key.clone(), session)? else {
        return Ok(untuned());
    };
    let cached = key.is_persistable() && search::put(path, FAMILY, &key, &e);
    let choice = e.selected;
    tracing::debug!(target:"infer::tuning",?shape,?choice,cached,profile=PROFILE,max_relative_l2=e.max_relative_l2,history_f64_rows=e.history_f64_rows,"F32 KV MMA hardware choice");
    memo()
        .lock()
        .map_err(|_| Error::invariant("F32 MMA memo poisoned"))?
        .insert(key, e);
    Ok(choice)
}
const fn merge(into: &mut Proof, p: &Proof) {
    into.max_error = into.max_error.max(p.max_error);
    into.relative_l2 = into.relative_l2.max(p.relative_l2);
    into.rows += p.rows;
    into.elements += p.elements;
}
fn cases(
    device: &CudaDevice,
    shape: Shape,
    variant: Variant,
    order: MeasurementOrder,
    session: &ResidentTuningSession,
) -> Result<Option<(Vec<Case>, Proof)>> {
    let mut result = Vec::new();
    let mut proof = Proof::default();
    let capacity = mma::capacity(shape);
    for history in mma::histories(shape, capacity) {
        if !session.permits_attention_search() {
            return Ok(None);
        }
        let fixture = Fixture::history(shape, history, capacity)?;
        let base = Captured::new(device, &fixture, Choice::Simt)?;
        let candidate = Captured::new(device, &fixture, Choice::Mma { variant })?;
        merge(&mut proof, &candidate.verify(device, &fixture, false)?);
        result.push(Case {
            case: history,
            cold: qualification_times(device, &base.graph, &candidate.graph, true, order)?,
            warm: qualification_times(device, &base.graph, &candidate.graph, false, order)?,
        });
        merge(&mut proof, &candidate.verify(device, &fixture, false)?);
    }
    Ok(Some((result, proof)))
}
pub(super) fn tune(
    device: &CudaDevice,
    key: Key,
    session: &ResidentTuningSession,
) -> Result<Option<Entry>> {
    require_release_jit("F32 KV MMA")?;
    let architecture = device.profile()?.architecture.clone();
    let target = device.cell_target();
    let mut trials = Vec::new();
    let mut selected = Choice::Simt;
    let mut best = 1.0;
    let mut overall = Proof::default();
    let mut history_rows = 0;
    for variant in Variant::contenders_on(
        &target,
        Some(key.shape.attention_geometry()),
        Some(KvCacheEncoding::F32),
    ) {
        let mut proof = Proof::default();
        for i in 0..reference::FIXTURES {
            if !session.permits_attention_search() {
                return Ok(None);
            }
            let fixture = Fixture::short(key.shape, i)?;
            let candidate = Captured::new(device, &fixture, Choice::Mma { variant })?;
            merge(&mut proof, &candidate.verify(device, &fixture, true)?);
        }
        let elements = proof.elements;
        let Some((forward, fp)) = cases(
            device,
            key.shape,
            variant,
            MeasurementOrder::BaselineFirst,
            session,
        )?
        else {
            return Ok(None);
        };
        let Some((reverse, rp)) = cases(
            device,
            key.shape,
            variant,
            MeasurementOrder::CandidateFirst,
            session,
        )?
        else {
            return Ok(None);
        };
        history_rows += fp.rows + rp.rows;
        merge(&mut proof, &fp);
        merge(&mut proof, &rp);
        let trial = Trial {
            variant,
            fixtures: reference::FIXTURES,
            elements,
            max_f64_error: proof.max_error,
            forward,
            reverse,
        };
        if variant.settled() || (trial.accepted() && trial.score() > best) {
            best = trial.score();
            selected = Choice::Mma { variant };
        }
        trials.push(trial);
        merge(&mut overall, &proof);
    }
    let cell = selected
        .cell()
        .and_then(|cell| MeasuredEvidence::for_cell(cell, &target));
    let entry = Entry {
        key,
        architecture,
        profile: PROFILE.into(),
        selected,
        trials,
        max_relative_l2: overall.relative_l2,
        history_f64_rows: history_rows,
        cell,
    };
    if !entry.valid() {
        return Err(Error::invariant("incomplete F32 KV MMA evidence"));
    }
    Ok(Some(entry))
}

#[cfg(test)]
mod tests;
