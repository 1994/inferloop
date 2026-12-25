//! Automatic architecture and cluster selection for the distinct FA4 BF16 profile.
//! Operator F64 sanity is not a substitute for the unchanged model task-quality gate.
use super::{
    Choice, Key, Shape,
    capture::Captured,
    current_digest,
    reference::{self, Fixture},
};
use crate::device::device_error;
use crate::resident::ProgramWeights;
use crate::resident::attention_oxide::shared_identity;
use crate::resident::attention_oxide::vector_identity;
use crate::tuning::MIN_CONFIRM_SPEEDUP;
use crate::tuning::resolve_table;
use crate::tuning::search;
use crate::{
    device::CudaDevice,
    resident::attention_mma::{
        self,
        catalog::{self, Variant},
    },
    tuning::resident_gemm::ResidentTuningSession,
};
use infer_core::digest::lower_hex;
use infer_core::{Error, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::{
    collections::BTreeMap,
    sync::{Mutex, OnceLock},
};
pub(super) const MAX_ERROR: f64 = 0.01;
pub(crate) const SCHEMA: &str = "flashinfer-bf16:full-f64-operator-sanity1e-2:original-append:history0-8k-32k:search:cold-warm-ab-ba-v1";
/// Operator F64 sanity bound for direct FP8 E4M3-MMA (`Q`, `K`, `V`, and softmax `P` in E4M3).
/// E4M3 has 3 mantissa bits (16x coarser than BF16's 7); on `Fixture::mma` (`max |v| = 3.5`),
/// E4M3 `P` and `Q` rounding reaches ~4.7%, while indexing, mask, or scale faults exceed 50%.
pub(super) const FP8_MAX_ERROR: f64 = 0.08;
pub(crate) const FP8_SCHEMA: &str = "flashinfer-fp8:full-f64-operator-sanity8e-2:original-append:history0-8k-32k:search:cold-warm-ab-ba-v1";

pub(crate) fn schema_for(architecture: &str, dim: usize) -> &'static str {
    if catalog::uses_fp8_mma(architecture, dim) {
        FP8_SCHEMA
    } else {
        SCHEMA
    }
}

pub(crate) fn max_error_for(architecture: &str, dim: usize) -> f64 {
    if catalog::uses_fp8_mma(architecture, dim) {
        FP8_MAX_ERROR
    } else {
        MAX_ERROR
    }
}
const HISTORY_CASES: usize = 3;
const HISTORY_DIVISOR: usize = 4;
const CAPACITY: usize = 32768;
const MAX_SHORT_REGRESSION: f32 = 1.05;
use super::exact;
use super::mma_f32;
use super::shared;
use super::vector;
use super::vector_combined;
/// A timed history length; stored records name it `history`, which the shared case reads.
pub use crate::tuning::qualify::Case;
use attention_mma::f16;
/// Each timed history beat the baseline by the confirmation margin cold and warm. The empty
/// history only has to stay within the short-prompt regression bound.
pub(super) fn accepted(case: &Case) -> bool {
    let minimum = if case.case == 0 {
        1.0 / MAX_SHORT_REGRESSION
    } else {
        MIN_CONFIRM_SPEEDUP
    };
    case.valid() && case.cold.speedup() >= minimum && case.warm.speedup() >= minimum
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Trial {
    pub variant: Variant,
    pub fixtures: usize,
    pub elements: usize,
    pub max_f64_error: f64,
    pub forward: Vec<Case>,
    pub reverse: Vec<Case>,
}
impl Trial {
    pub(super) fn score(&self) -> f32 {
        self.forward
            .iter()
            .chain(&self.reverse)
            .filter(|c| c.case > 0)
            .map(|c| c.cold.speedup().min(c.warm.speedup()))
            .fold(f32::INFINITY, f32::min)
    }
    pub(super) fn accepted(&self) -> bool {
        self.forward.iter().chain(&self.reverse).all(accepted)
    }
    /// Whether this trial may replace the baseline: a settled variant needs only its numerics,
    /// which every trial has already passed; any other must also win the timing.
    pub(super) fn selectable(&self) -> bool {
        self.variant.settled() || self.accepted()
    }
    pub(super) fn valid(&self, shape: Shape, max_error: f64) -> bool {
        let capacity = capacity(shape);
        let histories = histories(shape, capacity);
        self.fixtures == reference::FIXTURES
            && self.elements == reference::FIXTURES * shape.lanes * shape.heads * shape.dim
            && self.max_f64_error.is_finite()
            && (0.0..max_error).contains(&self.max_f64_error)
            && [&self.forward, &self.reverse].iter().all(|cases| {
                cases.len() == histories.len()
                    && cases
                        .iter()
                        .zip(histories)
                        .all(|(c, h)| c.case == h && c.valid())
            })
    }
}
/// The family's records in the shared table section.
pub const FAMILY: &str = "mma_attention";
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub key: Key,
    pub architecture: String,
    pub profile: String,
    pub baseline: Choice,
    pub selected: Choice,
    pub trials: Vec<Trial>,
}
impl Entry {
    pub(crate) fn valid(&self) -> bool {
        let shape = self.key.shape;
        let schema = schema_for(&self.architecture, shape.dim);
        let profile = catalog::profile_for(&self.architecture, shape.dim);
        let max_error = max_error_for(&self.architecture, shape.dim);
        current_digest(&self.key, schema)
            && self.profile == profile
            && serde_json::from_str::<serde_json::Value>(&self.key.device.hardware)
                .ok()
                .and_then(|v| {
                    v.get("architecture")
                        .and_then(|a| a.as_str())
                        .map(str::to_owned)
                })
                .is_some_and(|a| a == self.architecture)
            && catalog::supported(
                &self.architecture,
                shape.heads,
                shape.kv_heads,
                shape.dim,
                shape.lanes,
                shape.window,
            )
            && !matches!(self.baseline, Choice::Mma { .. } | Choice::Tiled { .. })
            && self.covers_contenders()
            && self
                .trials
                .iter()
                .all(|trial| trial.valid(shape, max_error))
            && (self.selected == self.baseline
                || self.trials.iter().any(|trial| {
                    self.selected
                        == Choice::Mma {
                            variant: trial.variant,
                        }
                        && trial.selectable()
                }))
    }
    /// Whether the trials are exactly the variants a search on this architecture measures now.
    fn covers_contenders(&self) -> bool {
        self.trials
            .iter()
            .map(|trial| trial.variant)
            .eq(Variant::contenders(&self.architecture)
                .iter()
                .copied()
                .filter(|variant| variant.supports_geometry(self.key.shape.dim)))
    }
}
pub(super) fn capacity(shape: Shape) -> usize {
    CAPACITY.max(shape.lanes.saturating_mul(2))
}
pub(super) const fn histories(shape: Shape, capacity: usize) -> [usize; HISTORY_CASES] {
    [0, capacity / HISTORY_DIVISOR, capacity - shape.lanes]
}
type Memo = Mutex<BTreeMap<Key, Entry>>;
pub(super) fn memo() -> &'static Memo {
    static MEMO: OnceLock<Memo> = OnceLock::new();
    MEMO.get_or_init(|| Mutex::new(BTreeMap::new()))
}
/// Keys whose search failed, numerically or on the device, with the choice that serves them.
/// Graph capture resolves the same key without searching and must keep that choice instead of the
/// unmeasured default.
fn refused() -> &'static Mutex<BTreeMap<Key, Choice>> {
    static REFUSED: OnceLock<Mutex<BTreeMap<Key, Choice>>> = OnceLock::new();
    REFUSED.get_or_init(|| Mutex::new(BTreeMap::new()))
}
/// The tensor-core kernel that stands in for a settled one that failed its search: the portable
/// `FlashInfer` prefill where its own numerics hold on `shape`, which is still several times
/// faster than the scalar baseline.
fn stand_in(device: &CudaDevice, shape: Shape) -> Result<Option<Choice>> {
    let architecture = &device.profile()?.architecture;
    let variant = Variant::FlashInfer;
    if Variant::contenders(architecture).contains(&variant)
        || !Variant::candidates(architecture).contains(&variant)
        || !variant.supports_geometry(shape.dim)
    {
        return Ok(None);
    }
    let choice = Choice::Mma { variant };
    verified_error(device, shape, choice)?;
    Ok(Some(choice))
}
/// Largest deviation of `choice` from the F64 reference over every fixture.
/// # Errors
/// Rejects a deviation past the shape's tolerance and returns device failures.
fn verified_error(device: &CudaDevice, shape: Shape, choice: Choice) -> Result<f64> {
    let limit = max_error_for(&device.profile()?.architecture, shape.dim);
    (0..reference::FIXTURES).try_fold(0.0_f64, |largest, index| {
        let fixture = Fixture::mma(shape, index)?;
        let candidate = Captured::new(device, &fixture, choice)?;
        Ok(largest.max(candidate.verify_mma(device, &fixture, limit)?))
    })
}
/// Cold searches run at model loading, before request resource acknowledgement deadlines.
/// Request capture may only reuse completed, artifact-scoped choices.
pub(crate) fn prepare(
    device: &CudaDevice,
    graph: &infer_ir::DataflowGraph,
    weights: &ProgramWeights,
) -> Result<()> {
    // A target FP16 program never consults the BF16 target search. The draft program and the
    // explicit BF16 profile keep the existing BF16 behavior.
    let target_f16 = weights.attention_profile.is_fp16() && weights.fusion.is_none();
    tracing::debug!(
        target: "infer::tuning",
        attention_profile = weights.attention_profile.name(),
        draft = weights.fusion.is_some(),
        schema = if target_f16 { f16::SCHEMA } else { SCHEMA },
        "attention numerical profile"
    );
    // Shape order prepares narrow graphs first, matching resident capture order.
    for (shape, fp8, mma_eligible, f16_eligible) in prepared_shapes(device, graph, weights)? {
        if !fp8 && mma_eligible {
            mma_f32::select(device, shape, weights.autotune, &weights.resident_tuning);
        }
        if !fp8 {
            continue;
        }
        let baseline = exact::select(device, shape, weights.autotune, &weights.resident_tuning);
        let baseline = shared::select(
            device,
            shape,
            weights.autotune,
            &weights.resident_tuning,
            baseline,
        );
        let baseline = vector::select(
            device,
            shape,
            weights.autotune,
            &weights.resident_tuning,
            baseline,
        );
        let baseline = vector_combined::select(device, shape, &weights.resident_tuning, baseline);
        // Exact target tuning must finish before proposal search starts the shared
        // wall-clock allowance. Only the shared eligibility decision may narrow precision.
        if f16_eligible {
            if let Err(error) = f16::select(device, shape) {
                tracing::warn!(target:"infer::tuning",?shape,%error,"FP16 target attention unavailable: canonical fallback");
            }
        } else if mma_eligible {
            select(
                device,
                shape,
                weights.autotune,
                &weights.resident_tuning,
                baseline,
            );
        }
    }
    Ok(())
}

/// Enumerate the loaded program's attention geometries before selecting kernels.
fn prepared_shapes(
    device: &CudaDevice,
    graph: &infer_ir::DataflowGraph,
    weights: &ProgramWeights,
) -> Result<BTreeSet<(Shape, bool, bool, bool)>> {
    let architecture = &device.profile()?.architecture;
    let target_f16 = weights.attention_profile.is_fp16() && weights.fusion.is_none();
    let mut shapes = BTreeSet::new();
    for lanes in weights.prompt_widths() {
        let mma_eligible = attention_mma::eligible(architecture, graph, weights, lanes);
        for node in &graph.nodes {
            let infer_ir::TensorOp::Attention {
                query_heads,
                kv_heads,
                head_dim,
                window,
                ..
            } = node.op
            else {
                continue;
            };
            if !node.states.is_empty()
                && catalog::supported(
                    architecture,
                    query_heads,
                    kv_heads,
                    head_dim,
                    lanes,
                    window.unwrap_or(0),
                )
            {
                // NVFP4 pages are staged as FP8 for the same paged kernels, so they are
                // measured with the FP8 fixtures; the FP16 profile reads FP8 pages only.
                let fp8 = node.states.first().is_some_and(|id| weights.paged_kv(id));
                let f16_eligible = target_f16
                    && node.states.first().is_some_and(|id| weights.fp8_kv(id))
                    && f16::supported(
                        architecture,
                        query_heads,
                        kv_heads,
                        head_dim,
                        lanes,
                        window.unwrap_or(0),
                    );
                shapes.insert((
                    Shape {
                        heads: query_heads,
                        kv_heads,
                        dim: head_dim,
                        lanes,
                        window: window.unwrap_or(0),
                    },
                    fp8,
                    mma_eligible && !target_f16,
                    f16_eligible,
                ));
            }
        }
    }
    Ok(shapes)
}

pub(crate) fn select(
    device: &CudaDevice,
    shape: Shape,
    autotune: bool,
    session: &ResidentTuningSession,
    baseline: Choice,
) -> Choice {
    match resolve(device, shape, autotune, session, baseline) {
        Ok(choice) => choice,
        Err(error) => {
            tracing::warn!(target:"infer::tuning",?shape,%error,"MMA attention unavailable: canonical fallback");
            baseline
        }
    }
}
fn resolve(
    device: &CudaDevice,
    shape: Shape,
    autotune: bool,
    session: &ResidentTuningSession,
    baseline: Choice,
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
        return Ok(baseline);
    }
    let base = exact::key(device, shape)?;
    let kernels = lower_hex(&Sha256::digest(format!(
        "{}:{}:{}:{}:{}",
        base.kernels,
        shared_identity(),
        vector_identity(),
        attention_mma::artifact_identity(),
        serde_json::to_string(&baseline).map_err(device_error)?
    )));
    let schema = schema_for(architecture, shape.dim);
    let profile = catalog::profile_for(architecture, shape.dim);
    let key = Key::scoped(base.device, kernels, schema, base.shape);
    if let Some(entry) = memo()
        .lock()
        .map_err(|_| Error::invariant("MMA memo poisoned"))?
        .get(&key)
    {
        return Ok(entry.selected);
    }
    if let Some(&choice) = refused()
        .lock()
        .map_err(|_| Error::invariant("MMA refusals poisoned"))?
        .get(&key)
    {
        return Ok(choice);
    }
    let path = session.store().path();
    let table = if key.is_persistable() {
        resolve_table(path)?
    } else {
        None
    };
    if let Some(entry) = table.and_then(|table| {
        search::find(&table, FAMILY, &key, |e: &Entry| {
            e.baseline == baseline && e.covers_contenders()
        })
    }) {
        if !entry.valid() {
            return Err(Error::invalid("incomplete MMA profile/cluster evidence"));
        }
        let choice = entry.selected;
        memo()
            .lock()
            .map_err(|_| Error::invariant("MMA memo poisoned"))?
            .insert(key, entry);
        tracing::debug!(target:"infer::tuning",?shape,?choice,profile,source="table-cache","MMA attention selected");
        return Ok(choice);
    }
    // Tensor-core attention is the default arithmetic for these programs; a shape without a
    // measured entry takes the architecture's first variant instead of the scalar baseline,
    // which is several times slower at every prompt width.
    let untuned = || {
        let choice = Variant::candidates(architecture)
            .first()
            .map_or(baseline, |&variant| Choice::Mma { variant });
        tracing::debug!(target:"infer::tuning",?shape,?choice,profile,source="default","MMA attention selected");
        choice
    };
    if !autotune || !session.permits_attention_search() || cfg!(debug_assertions) {
        return Ok(untuned());
    }
    let entry = match tune(device, key.clone(), session, baseline) {
        Ok(Some(entry)) => entry,
        Ok(None) => return Ok(untuned()),
        Err(error) => {
            let stand_in = stand_in(device, shape).ok().flatten();
            refused()
                .lock()
                .map_err(|_| Error::invariant("MMA refusals poisoned"))?
                .insert(key, stand_in.unwrap_or(baseline));
            let choice = stand_in.ok_or_else(|| error.clone())?;
            tracing::warn!(target:"infer::tuning",?shape,?choice,%error,
                "the settled prefill attention kernel failed its check; another tensor-core kernel serves instead");
            return Ok(choice);
        }
    };
    let cached = key.is_persistable() && search::put(path, FAMILY, &key, &entry);
    let choice = entry.selected;
    tracing::debug!(target:"infer::tuning",?shape,?choice,cached,profile,"MMA attention hardware choice");
    memo()
        .lock()
        .map_err(|_| Error::invariant("MMA memo poisoned"))?
        .insert(key, entry);
    Ok(choice)
}
fn cases(
    device: &CudaDevice,
    shape: Shape,
    baseline: Choice,
    variant: Variant,
    reverse: bool,
    session: &ResidentTuningSession,
) -> Result<Option<Vec<Case>>> {
    let mut result = Vec::new();
    let capacity = capacity(shape);
    for history in histories(shape, capacity) {
        if !session.permits_attention_search() {
            return Ok(None);
        }
        let fixture = Fixture::history(shape, history, capacity)?;
        let base = Captured::new(device, &fixture, baseline)?;
        let candidate = Captured::new(device, &fixture, Choice::Mma { variant })?;
        candidate.verify_mma_history(device, &fixture)?;
        result.push(Case {
            case: history,
            cold: super::measure(device, &base, &candidate, true, reverse)?,
            warm: super::measure(device, &base, &candidate, false, reverse)?,
        });
        candidate.verify_mma_history(device, &fixture)?;
    }
    Ok(Some(result))
}
pub(super) fn tune(
    device: &CudaDevice,
    key: Key,
    session: &ResidentTuningSession,
    baseline: Choice,
) -> Result<Option<Entry>> {
    let architecture = device.profile()?.architecture.clone();
    let limit = max_error_for(&architecture, key.shape.dim);
    let profile = catalog::profile_for(&architecture, key.shape.dim);
    let mut trials = Vec::new();
    let mut selected = baseline;
    let mut best = 1.0;
    for &variant in Variant::contenders(&architecture) {
        if !variant.supports_geometry(key.shape.dim) {
            continue;
        }
        let mut max_error = 0.0_f64;
        let mut elements = 0;
        for index in 0..reference::FIXTURES {
            if !session.permits_attention_search() {
                return Ok(None);
            }
            let fixture = Fixture::mma(key.shape, index)?;
            let candidate = Captured::new(device, &fixture, Choice::Mma { variant })?;
            max_error = max_error.max(candidate.verify_mma(device, &fixture, limit)?);
            elements += fixture.expected.len();
        }
        let Some(forward) = cases(device, key.shape, baseline, variant, false, session)? else {
            return Ok(None);
        };
        let Some(reverse) = cases(device, key.shape, baseline, variant, true, session)? else {
            return Ok(None);
        };
        let trial = Trial {
            variant,
            fixtures: reference::FIXTURES,
            elements,
            max_f64_error: max_error,
            forward,
            reverse,
        };
        if variant.settled() || (trial.accepted() && trial.score() > best) {
            best = trial.score();
            selected = Choice::Mma { variant };
        }
        trials.push(trial);
    }
    let entry = Entry {
        key,
        architecture,
        profile: profile.into(),
        baseline,
        selected,
        trials,
    };
    if !entry.valid() {
        return Err(Error::invariant("incomplete MMA tuning evidence"));
    }
    Ok(Some(entry))
}
