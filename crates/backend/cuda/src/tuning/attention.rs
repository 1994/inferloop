//! Device-scoped query sharing search; complete attention graphs retain the FP8 KV contract.
mod capture;
pub(crate) mod decode;
pub mod exact;
pub mod f16;
pub mod float_kv;
pub mod mma;
pub mod mma_f32;
mod reference;
pub mod shared;
pub mod vector;
pub mod vector_combined;
use super::engine::{FamilyMemo, TunableFamily, TuningEngine};
use super::hardware::HardwareContext;
use super::measure::{MIN_REPS, measure_graphs, require_release_jit};
use super::qualify::Times;
use super::resident_gemm::{MeasurementOrder, PairedTimes, ResidentTuningSession};
use super::scope::ScenarioKey;
use super::search::{self, Protocol, Record};
use crate::constants::PREFILL_LANES;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::Graph;
use crate::launch::attention_mma::catalog::{Variant, shared_catalog};
use capture::Captured;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_PREFILL_CANONICAL, ATTENTION_PREFILL_CUTLASS_FMHA_SM90A, ATTENTION_PREFILL_FA3_BF16,
    ATTENTION_PREFILL_FA3_GATHERED, ATTENTION_PREFILL_FA3_WIDE, ATTENTION_PREFILL_FLASHINFER_BF16,
    ATTENTION_PREFILL_FLASHINFER_F16, ATTENTION_PREFILL_RUST_SIMT, ATTENTION_PREFILL_SHARED,
    ATTENTION_PREFILL_VECTOR, ATTENTION_PREFILL_VECTOR_COMBINED, KV_PAGE_TOKENS,
};
use infer_ir::KvCacheEncoding;
use infer_ir::kernel_catalog::{
    AttentionGeometry, CellFamily, CellScenario, KernelCell, MeasuredEvidence, NumericProfile,
    Phase,
};
use reference::Fixture;
use serde::{Deserialize, Serialize};
use std::cell::Cell;
#[cfg(test)]
use std::env::var;
use std::num::NonZeroUsize;
use std::slice::from_ref;

pub(crate) const SCHEMA: &str = "prefill-fp8-kv:precise-bf16-products6:f32-accum:original-append:gqa:query-causal-bound:qt16-32:f64-full1e-4:tail-history-window-permuted:ab-ba-v2";
const QUERY_TILES: [usize; 2] = [16, 32];
const MAX_ERROR: f64 = 1e-4;
const VALIDATED_DIM: usize = 256;
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Shape {
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub lanes: usize,
    pub window: usize,
}
impl Shape {
    /// Paged attention geometry presented by this shape.
    pub(crate) const fn attention_geometry(self) -> AttentionGeometry {
        AttentionGeometry {
            query_heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.dim,
            lanes: Some(self.lanes),
            page_tokens: Some(KV_PAGE_TOKENS),
            window: NonZeroUsize::new(self.window),
        }
    }

    /// Catalog prefill scenario for this shape under `profile` and optional `kv` encoding.
    pub(crate) const fn prefill_scenario(
        self,
        profile: NumericProfile,
        kv: Option<KvCacheEncoding>,
    ) -> CellScenario {
        let mut scenario = CellScenario::new(CellFamily::ATTENTION, Phase::Prefill, profile)
            .with_attention(self.attention_geometry());
        if let Some(encoding) = kv {
            scenario = scenario.with_kv(encoding);
        }
        scenario
    }

    /// Whether `cell` accepts this shape. A window must also fit the kernels' 32-bit field.
    pub(crate) fn runs(self, cell: &KernelCell) -> bool {
        cell.geometry().accepts(&self.attention_geometry()) && i32::try_from(self.window).is_ok()
    }
    fn supported(self) -> bool {
        self.heads > 0
            && self.kv_heads > 0
            && self.heads.is_multiple_of(self.kv_heads)
            && self.dim == VALIDATED_DIM
            && self.lanes >= PREFILL_LANES
            && self.lanes.is_multiple_of(QUERY_TILES[1])
            && i32::try_from(self.window).is_ok()
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Choice {
    Simt,
    RustSimt,
    SharedKv,
    VectorSharedKv,
    VectorSharedKvCombined,
    Mma {
        variant: Variant,
    },
    /// Validated SM120 plain-FP16 target prefill; never selected by the draft path.
    MmaF16,
    Tiled {
        query_tile: usize,
    },
}
impl Choice {
    pub(crate) const fn query_tile(self) -> Option<usize> {
        match self {
            Self::Simt
            | Self::RustSimt
            | Self::SharedKv
            | Self::VectorSharedKv
            | Self::VectorSharedKvCombined
            | Self::Mma { .. }
            | Self::MmaF16 => None,
            Self::Tiled { query_tile } => Some(query_tile),
        }
    }
    pub(crate) const fn uses_oxide(self) -> bool {
        matches!(
            self,
            Self::RustSimt | Self::SharedKv | Self::VectorSharedKv | Self::VectorSharedKvCombined
        )
    }
    /// The catalog cell this choice launches; tiled search candidates are not catalog cells.
    pub(crate) const fn cell(self) -> Option<&'static KernelCell> {
        match self {
            Self::Simt => Some(&ATTENTION_PREFILL_CANONICAL),
            Self::RustSimt => Some(&ATTENTION_PREFILL_RUST_SIMT),
            Self::SharedKv => Some(&ATTENTION_PREFILL_SHARED),
            Self::VectorSharedKv => Some(&ATTENTION_PREFILL_VECTOR),
            Self::VectorSharedKvCombined => Some(&ATTENTION_PREFILL_VECTOR_COMBINED),
            Self::Mma {
                variant: Variant::FlashInfer,
            } => Some(&ATTENTION_PREFILL_FLASHINFER_BF16),
            Self::Mma {
                variant: Variant::FlashInferFa3,
            } => Some(&ATTENTION_PREFILL_FA3_BF16),
            Self::Mma {
                variant: Variant::Fa3Wide,
            } => Some(&ATTENTION_PREFILL_FA3_WIDE),
            Self::Mma {
                variant: Variant::Fa3Gathered,
            } => Some(&ATTENTION_PREFILL_FA3_GATHERED),
            Self::Mma {
                variant: Variant::CutlassFmha,
            } => Some(&ATTENTION_PREFILL_CUTLASS_FMHA_SM90A),
            Self::MmaF16 => Some(&ATTENTION_PREFILL_FLASHINFER_F16),
            Self::Tiled { .. } => None,
        }
    }

    fn valid(self) -> bool {
        matches!(self, Self::Simt) || self.query_tile().is_some_and(|q| QUERY_TILES.contains(&q))
    }
}
/// Device, kernel identity, protocol and geometry of an attention record.
pub type Key = ScenarioKey<Shape>;
/// Hex length of a SHA-256 kernel digest.
const SHA256_HEX_LEN: usize = 64;

/// Whether `key` is current under `protocol` and names its kernels by a SHA-256 digest.
fn current_digest(key: &Key, protocol: &str) -> bool {
    key.current(protocol)
        && key.kernels.len() == SHA256_HEX_LEN
        && key.kernels.bytes().all(|byte| byte.is_ascii_hexdigit())
}
/// The family's records in the shared table section.
pub const FAMILY: &str = "attention";
/// A query tile measured against SIMT prefill.
pub type Trial = search::Trial<Choice>;
pub type Entry = Record<Key, Choice>;
/// Every query tile against SIMT prefill.
fn protocol() -> Protocol<Choice> {
    Protocol {
        baseline: Choice::Simt,
        candidates: QUERY_TILES
            .map(|query_tile| Choice::Tiled { query_tile })
            .to_vec(),
    }
}
impl Entry {
    fn valid(&self) -> bool {
        self.key.shape.supported()
            && self.key.current(SCHEMA)
            && self.evidence.sampled(MIN_REPS)
            && self.evidence.within(MAX_ERROR)
            && self.evidence.valid(&protocol(), Choice::valid)
    }
}

fn memo() -> &'static FamilyMemo<Key, Entry> {
    static MEMO: FamilyMemo<Key, Entry> = FamilyMemo::new("attention memo poisoned");
    &MEMO
}

struct AttentionFamily<'a> {
    device: &'a CudaDevice,
    session: &'a ResidentTuningSession,
}

/// Whether `cell` passes all catalog hard constraints for `(shape, kv)` on `device`.
pub(super) fn cell_eligible_on_device(
    device: &CudaDevice,
    shape: Shape,
    kv: KvCacheEncoding,
    cell: &KernelCell,
) -> bool {
    let Some(catalog) = shared_catalog() else {
        return false;
    };
    let scenario = shape.prefill_scenario(NumericProfile::BF16, Some(kv));
    catalog
        .eligible(&scenario, &device.cell_target())
        .iter()
        .any(|candidate| candidate.id() == cell.id())
}

/// Verify that `choice` is still catalog-eligible on `device` and that any recorded
/// [`MeasuredEvidence`] matches the live artifact digest and resolves to the same cell.
pub(super) fn evidence_admits_choice(
    device: &CudaDevice,
    shape: Shape,
    kv: KvCacheEncoding,
    choice: Choice,
    evidence: Option<&MeasuredEvidence>,
) -> bool {
    let Some(selected_cell) = choice.cell() else {
        return true;
    };
    let Some(catalog) = shared_catalog() else {
        return false;
    };
    let target = device.cell_target();
    let scenario = shape.prefill_scenario(NumericProfile::BF16, Some(kv));
    if !catalog
        .eligible(&scenario, &target)
        .iter()
        .any(|candidate| candidate.id() == selected_cell.id())
    {
        return false;
    }
    let Some(evidence) = evidence else {
        return true;
    };
    if !evidence.is_fresh_for(selected_cell, &target) {
        return false;
    }
    catalog
        .resolve_with_evidence(&scenario, &target, from_ref(evidence))
        .is_ok_and(|resolved| resolved.cell.id() == selected_cell.id())
}

impl TunableFamily for AttentionFamily<'_> {
    type Key = Key;
    type Choice = Choice;

    fn family_name(&self) -> &'static str {
        FAMILY
    }

    fn catalog_scenario(&self, key: &Self::Key) -> Option<CellScenario> {
        Some(
            key.shape
                .prefill_scenario(NumericProfile::BF16, Some(KvCacheEncoding::Fp8E4m3)),
        )
    }

    fn choice_cell(&self, choice: Self::Choice) -> Option<&'static KernelCell> {
        choice.cell()
    }

    fn artifact_digest(&self, key: &Self::Key, _choice: Self::Choice) -> Option<String> {
        Some(key.kernels.clone())
    }

    fn is_persistable(&self, key: &Self::Key) -> bool {
        key.is_persistable()
    }

    fn hardware_default(&self, _hw: &HardwareContext) -> Self::Choice {
        Choice::Simt
    }

    fn validate_record(&self, record: &Record<Self::Key, Self::Choice>) -> bool {
        record.valid()
    }

    fn reject_invalid_cached(&self) -> bool {
        true
    }

    fn invalid_cache_error(&self) -> &'static str {
        "invalid attention numerical/paired evidence"
    }

    fn permits_search(&self) -> bool {
        self.session.permits_attention_search()
    }

    fn measure(
        &mut self,
        _hw: &HardwareContext,
        key: Self::Key,
    ) -> Result<Option<Record<Self::Key, Self::Choice>>> {
        tune(self.device, key, self.session)
    }
}

/// The full task-quality gate rejected tiled arithmetic. Internal tests may compare it;
/// production has no user-selectable path into an unqualified candidate.
#[cfg(not(test))]
pub(crate) const fn enabled() -> bool {
    false
}
#[cfg(test)]
pub(crate) fn enabled() -> bool {
    var("INFER_CUDA_TILED_ATTENTION").is_ok_and(|v| v == "1" || v == "true")
}
pub(crate) fn select(
    device: &CudaDevice,
    shape: Shape,
    autotune: bool,
    session: &ResidentTuningSession,
) -> Choice {
    if !shape.supported() {
        return Choice::Simt;
    }
    match resolve(device, shape, autotune, session) {
        Ok(choice) => choice,
        Err(error) => {
            tracing::warn!(target:"infer::tuning",?shape,%error,"prefill attention search failed: SIMT fallback");
            Choice::Simt
        }
    }
}
fn key(device: &CudaDevice, hw: &HardwareContext, shape: Shape) -> Result<Key> {
    Ok(Key::new(
        hw,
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
    let hw = HardwareContext::for_device(device)?;
    let key = key(device, &hw, shape)?;
    let mut family = AttentionFamily { device, session };
    let outcome = TuningEngine::new(&hw, session.store().clone(), autotune).resolve(
        &mut family,
        key,
        Some(memo()),
    )?;
    Ok(outcome.choice)
}
/// Unpaired samples for the qualification families, which keep their own record shapes.
fn measure(
    device: &CudaDevice,
    base: &Captured,
    candidate: &Captured,
    cold: bool,
    reverse: bool,
) -> Result<Times> {
    let order = if reverse {
        MeasurementOrder::CandidateFirst
    } else {
        MeasurementOrder::BaselineFirst
    };
    qualification_times(device, &base.graph, &candidate.graph, cold, order)
}
/// [`measure`] over bare graphs, for qualification families with their own capture types.
fn qualification_times(
    device: &CudaDevice,
    base: &Graph,
    candidate: &Graph,
    cold: bool,
    order: MeasurementOrder,
) -> Result<Times> {
    let times = measure_graphs(device, base, candidate, cold, order)?;
    let times = Times {
        baseline_ms: times.baseline_ms,
        candidate_ms: times.candidate_ms,
    };
    if !times.valid() {
        return Err(Error::invalid("attention paired timing samples"));
    }
    Ok(times)
}
fn paired(
    device: &CudaDevice,
    base: &Captured,
    candidate: &Captured,
    cold: bool,
    order: MeasurementOrder,
) -> Result<PairedTimes> {
    measure_graphs(device, &base.graph, &candidate.graph, cold, order)
        .map_err(|error| Error::invalid(format!("attention paired timing samples: {error}")))
}
/// Measure `choice` in `order`, failing when its deviation from the F64 reference on any
/// fixture, before or after timing, reaches the family's tolerance; `error` keeps the largest
/// accepted deviation.
fn trial(
    device: &CudaDevice,
    (base, fixtures): (&Captured, &[Fixture]),
    choice: Choice,
    order: MeasurementOrder,
    error: &Cell<f64>,
) -> Result<Trial> {
    let candidate = Captured::new(device, &fixtures[0], choice)?;
    let mut max_error = candidate.verify(device, &fixtures[0])?;
    for fixture in &fixtures[1..] {
        let check = Captured::new(device, fixture, choice)?;
        max_error = max_error.max(check.verify(device, fixture)?);
    }
    let cold = paired(device, base, &candidate, true, order)?;
    let warm = paired(device, base, &candidate, false, order)?;
    max_error = max_error.max(candidate.verify(device, &fixtures[0])?);
    if !(max_error.is_finite() && (0.0..MAX_ERROR).contains(&max_error)) {
        return Err(Error::invalid(format!(
            "attention F64 deviation {max_error} beyond {MAX_ERROR}"
        )));
    }
    error.set(error.get().max(max_error));
    Ok(Trial {
        choice,
        order,
        cold,
        warm,
    })
}
pub(super) fn tune(
    device: &CudaDevice,
    key: Key,
    session: &ResidentTuningSession,
) -> Result<Option<Entry>> {
    require_release_jit("attention")?;
    let fixtures = (0..reference::FIXTURES)
        .map(|index| Fixture::new(key.shape, index))
        .collect::<Result<Vec<_>>>()?;
    let base = Captured::new(device, &fixtures[0], Choice::Simt)?;
    for fixture in &fixtures {
        Captured::new(device, fixture, Choice::Simt)?.verify(device, fixture)?;
    }
    let error = Cell::new(0.0);
    let shape = key.shape;
    let Some(mut evidence) = search::run(
        &protocol(),
        || session.permits_attention_search(),
        |choice, order| trial(device, (&base, &fixtures), choice, order, &error),
        |choice, error| {
            tracing::warn!(target:"infer::tuning",?shape,?choice,%error,"prefill attention candidate rejected");
            Ok(())
        },
    )?
    else {
        return Ok(None);
    };
    evidence.max_error = Some(error.get());
    let entry = Entry { key, evidence };
    if !entry.valid() {
        return Err(Error::invariant("incomplete attention tuning evidence"));
    }
    Ok(Some(entry))
}

#[cfg(test)]
mod tests;
