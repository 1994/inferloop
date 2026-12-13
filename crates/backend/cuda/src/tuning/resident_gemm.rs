//! Actual-weight W4A4 graph tuning. Every candidate preserves quantization and K order.
pub(crate) mod swiglu;
use super::projection_budget::{
    GEMM_RANK, ProjectionKind, ProjectionShape, SearchBudget, SearchScope,
};
use super::search::{self, Protocol, Record};
use super::{MAX_REPS, MIN_REPS, REP_MS, TilingTable, WARMUP_MS};
use crate::constants::NVFP4_GROUP_SIZE;
use crate::constants::NVFP4_QUANT_CODES_TILE;
use crate::constants::NVFP4_QUANT_SCALES_TILE;
use crate::constants::PREFILL_LANES;
use crate::device::vendor_fp8::nvfp4::ModelCache;
use crate::kernel_source::identity;
use crate::kernel_source::jit::JitOptions;
use crate::kernel_source::runtime::Timing;
use crate::kernel_source::runtime::{Allocation, Graph, Watch};
use crate::kernel_source::runtime::{f4e2m1fnx2, f8e4m3fn};
use crate::resident::buffers::RowMajor;
use crate::resident::tensor_buffer as buffer;
use crate::tuning::preparation::driver_build;
use crate::tuning::tiles::{
    COLUMN_TILES, PROMPT_GEMM_TILE_ROWS, QUANT_GEMM_TILE, ROW_TILES, WIDE_PROMPT_COLUMNS,
    WIDE_PROMPT_GEMM_TILE_ROWS, WIDE_PROMPT_ROWS, baseline_column_tile, derived_tile,
    feasible_column_tiles, feasible_row_tiles,
};
use crate::{
    device::{CudaDevice, DeviceProfile, device_error},
    mlp::ProjectionWeight,
};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    Buffer, Fp4Pair, Fp4QuantKind, Fp4QuantPlan, Fp8, GemmLoop, GemmPlan, Kernels, Recording,
};
use serde::{Deserialize, Serialize};
use std::env::var_os;
use std::fmt::Display;
use std::path::Path;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};
pub use swiglu::Entry as SwigluEntry;

/// Bump when quantization, arithmetic or the paired measurement protocol changes.
/// Name of this family's records in the tuning table.
pub(crate) const FAMILY: &str = "resident_gemm";
const KERNEL_SCHEMA: &str = "cutile0.4-nvfp4-v3:search-ab:confirm-ba:block16-e4m3:quant512:mma-k256:f32:full-output:alpha1/(wg*xs):tile-m128";
const ACTIVATION_MODE: &str = "nvfp4-w4a4-block16";
/// Linear interpolation weight of both central samples for an even-sized median.
const MEDIAN_INTERPOLATION: f32 = 0.5;

/// Rows processed by one prompt activation quantization block.
pub(crate) const QUANTIZATION_ROWS: usize = 16;

/// Default row tile before a hardware-scoped measurement selects another configuration.
pub(crate) const fn prompt_tile_rows(rows: usize) -> usize {
    if rows >= WIDE_PROMPT_GEMM_TILE_ROWS {
        WIDE_PROMPT_GEMM_TILE_ROWS
    } else if rows > QUANT_GEMM_TILE[0] {
        PROMPT_GEMM_TILE_ROWS
    } else {
        QUANT_GEMM_TILE[0]
    }
}

/// Native FP8/block projection baseline; W4A4 configurations use [`GemmConfig::baseline`].
pub(crate) const fn native_tile(rows: usize) -> [usize; 2] {
    [prompt_tile_rows(rows), QUANT_GEMM_TILE[1]]
}

/// Supported row-tile variants of the existing native scaled MMA kernels.
pub(crate) const TILE_M_SEARCH: [usize; 3] = ROW_TILES;
/// Supported output-column tile variants; the first is the conservative baseline.
pub(crate) const TILE_N_SEARCH: [usize; 2] = COLUMN_TILES;
/// The existing native K loop has plain and eight-stage compiler-prefetch variants.
const LOOP_SEARCH: [MainLoop; 2] = [MainLoop::Plain, MainLoop::Prefetch8];
/// Deterministic signed activation pattern used with the real loaded checkpoint weights.
const SAMPLE_PERIOD: usize = 131;
/// Coprime stride visits every sampled activation magnitude.
const SAMPLE_STRIDE: usize = 17;
/// Center of the deterministic activation sample.
const SAMPLE_CENTER: f32 = 65.0;
/// Scaling avoids saturating every activation group.
const SAMPLE_DIVISOR: f32 = 37.0;
/// CUDA JIT optimization level required for representative timing.
const JIT_OPT_LEVEL: u8 = 3;

/// Existing independent allowances for the non-projection tuning families.
const AUXILIARY_SEARCH_BUDGET: Duration = Duration::from_secs(30);
/// One reverse confirmation and an optional native-baseline confirmation after rejection.
const CONFIRMATION_TRIALS: usize = 2;

/// Native candidate trials plus the independent confirmation paths for `shape`.
pub(crate) const fn search_trials(shape: ProjectionShape) -> usize {
    let candidates = feasible_row_tiles(shape[0]).len()
        * feasible_column_tiles(shape[1]).len()
        * LOOP_SEARCH.len();
    candidates.saturating_sub(1) + CONFIRMATION_TRIALS
}
#[cfg(test)]
const HARDWARE_VALIDATION_BUDGET: Duration = Duration::from_secs(600);

/// Shared by target/draft weights and every program created from one loaded model.
///
/// The allowance starts at the first new resident search, after weight binding.
/// Cache identities and mandatory real-weight proofs remain available after it expires.
pub struct ResidentTuningSession {
    /// Immutable-weight Lt proofs shared across this model's serving states.
    pub(crate) vendor_fp4: Arc<ModelCache>,
    projection_budget: Mutex<SearchBudget>,
    greedy_started: OnceLock<Instant>,
    norm_started: OnceLock<Instant>,
    recurrent_started: OnceLock<Instant>,
    attention_started: OnceLock<Instant>,
    budget: Duration,
}

impl Default for ResidentTuningSession {
    fn default() -> Self {
        Self {
            vendor_fp4: Arc::new(ModelCache::default()),
            projection_budget: Mutex::new(SearchBudget::default()),
            greedy_started: OnceLock::new(),
            norm_started: OnceLock::new(),
            recurrent_started: OnceLock::new(),
            attention_started: OnceLock::new(),
            budget: AUXILIARY_SEARCH_BUDGET,
        }
    }
}

impl ResidentTuningSession {
    #[cfg(test)]
    pub(crate) fn for_hardware_validation() -> Self {
        Self {
            budget: HARDWARE_VALIDATION_BUDGET,
            projection_budget: Mutex::new(SearchBudget::with_limit(HARDWARE_VALIDATION_BUDGET)),
            ..Self::default()
        }
    }
    #[cfg(test)]
    pub(crate) fn without_search_budget() -> Self {
        Self {
            budget: Duration::ZERO,
            projection_budget: Mutex::new(SearchBudget::with_limit(Duration::ZERO)),
            ..Self::default()
        }
    }

    /// A separate finite allowance lets greedy tuning run after GEMM searches finish.
    pub(crate) fn permits_greedy_search(&self) -> bool {
        self.greedy_started.get_or_init(Instant::now).elapsed() < self.budget
    }

    /// Recurrent searches share one finite allowance across all programs in this model.
    pub(crate) fn permits_recurrent_search(&self) -> bool {
        self.recurrent_started.get_or_init(Instant::now).elapsed() < self.budget
    }

    /// Prefill attention has its own finite allowance across all model programs.
    pub(crate) fn permits_attention_search(&self) -> bool {
        self.attention_started.get_or_init(Instant::now).elapsed() < self.budget
    }

    /// Normalization uses its own finite allowance across this model.
    pub(crate) fn permits_norm_search(&self) -> bool {
        self.norm_started.get_or_init(Instant::now).elapsed() < self.budget
    }

    pub(crate) fn plan_projection(
        &self,
        kind: ProjectionKind,
        shape: ProjectionShape,
        trials: usize,
    ) -> Result<()> {
        let mut budget = self
            .projection_budget
            .lock()
            .map_err(|_| Error::invariant("projection search budget poisoned"))?;
        let snapshot = budget.plan(kind, shape, trials)?.then(|| budget.snapshot());
        drop(budget);
        if let Some(snapshot) = snapshot {
            tracing::debug!(target: "infer::tuning", ?kind, ?shape,
                planned_shapes=snapshot.planned, budget_ms=snapshot.allowance.as_millis(),
                "resident projection search workload planned");
        }
        Ok(())
    }

    pub(crate) fn complete_projection(
        &self,
        kind: ProjectionKind,
        shape: ProjectionShape,
    ) -> Result<()> {
        self.projection_budget
            .lock()
            .map_err(|_| Error::invariant("projection search budget poisoned"))?
            .complete(kind, shape);
        Ok(())
    }

    pub(crate) fn report_projection_work(&self) -> Result<()> {
        let snapshot = self
            .projection_budget
            .lock()
            .map_err(|_| Error::invariant("projection search budget poisoned"))?
            .snapshot();
        if snapshot.planned > 0 {
            tracing::info!(target: "infer::tuning", planned_shapes=snapshot.planned,
                budget_ms=snapshot.allowance.as_millis(), search_elapsed_ms=snapshot.elapsed.as_millis(),
                pending_shapes=?snapshot.pending, "resident projection preparation coverage");
        } else {
            tracing::debug!(target: "infer::tuning", planned_shapes=snapshot.planned,
                budget_ms=snapshot.allowance.as_millis(), search_elapsed_ms=snapshot.elapsed.as_millis(),
                pending_shapes=?snapshot.pending, "resident projection preparation coverage");
        }
        Ok(())
    }

    pub(crate) fn projection_search(&self) -> Result<SearchScope<'_>> {
        SearchScope::begin(&self.projection_budget)
    }

    pub(crate) fn permits_search(&self) -> bool {
        let Ok(mut budget) = self.projection_budget.lock() else {
            tracing::error!(target: "infer::tuning", "projection search budget poisoned; search disabled");
            return false;
        };
        let elapsed = budget.elapsed();
        let permitted = budget.permits(elapsed);
        let snapshot = budget.report_expiration(elapsed).then(|| budget.snapshot());
        drop(budget);
        if let Some(snapshot) = snapshot {
            tracing::warn!(target: "infer::tuning", elapsed_ms=elapsed.as_millis(),
                budget_ms=snapshot.allowance.as_millis(), pending_shapes=?snapshot.pending,
                "resident projection search budget exhausted: missing shapes");
        }
        permitted
    }

    fn exhausted(&self, key: &ResidentGemmKey) -> bool {
        if self.permits_search() {
            return false;
        }
        tracing::debug!(target: "infer::tuning", ?key,
            "resident GEMM model search budget exhausted: incomplete evidence discarded");
        true
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ResidentGemmKey {
    pub hardware: String,
    pub driver_version: u32,
    /// Missing driver build forbids persistent decisions; process-local reuse remains safe.
    #[serde(default)]
    pub driver_build: Option<String>,
    pub kernel_schema: String,
    /// Canonical quantizer and candidate Tile IR identities, including the assembler build.
    #[serde(default)]
    pub kernel_fingerprint: String,
    pub activation_mode: String,
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

impl ResidentGemmKey {
    pub(super) fn new(
        profile: &DeviceProfile,
        driver_version: u32,
        shape: [usize; GEMM_RANK],
        driver_build: Option<String>,
        kernel_fingerprint: String,
    ) -> Result<Self> {
        let [m, n, k] = shape;
        let compile = JitOptions::default();
        Ok(Self {
            hardware: serde_json::to_string(profile).map_err(device_error)?,
            driver_version,
            driver_build,
            kernel_fingerprint,
            kernel_schema: format!(
                "{KERNEL_SCHEMA}:jit-opt{:?}:debug{}",
                compile.opt_level(),
                compile.device_debug()
            ),
            activation_mode: ACTIVATION_MODE.into(),
            m,
            n,
            k,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum MainLoop {
    Plain,
    Prefetch8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct GemmConfig {
    pub tile_m: usize,
    pub tile_n: usize,
    pub main_loop: MainLoop,
}

impl GemmConfig {
    pub(crate) const fn baseline(rows: usize) -> Self {
        Self::baseline_for(rows, usize::MAX)
    }
    pub(crate) const fn baseline_for(rows: usize, outputs: usize) -> Self {
        let tile_n = baseline_column_tile(rows, outputs);
        let main_loop = if rows >= WIDE_PROMPT_ROWS && tile_n == WIDE_PROMPT_COLUMNS {
            MainLoop::Prefetch8
        } else {
            MainLoop::Plain
        };
        Self {
            tile_m: prompt_tile_rows(rows),
            tile_n,
            main_loop,
        }
    }
    pub(crate) const fn derived(rows: usize, outputs: usize, multiprocessors: u32) -> Self {
        let [tile_m, tile_n] = derived_tile(rows, outputs, multiprocessors);
        let main_loop = if rows >= WIDE_PROMPT_ROWS && tile_n == WIDE_PROMPT_COLUMNS {
            MainLoop::Prefetch8
        } else {
            MainLoop::Plain
        };
        Self {
            tile_m,
            tile_n,
            main_loop,
        }
    }
    fn valid(self) -> bool {
        TILE_M_SEARCH.contains(&self.tile_m) && TILE_N_SEARCH.contains(&self.tile_n)
    }
    pub(crate) const fn tile(self) -> [usize; 2] {
        [self.tile_m, self.tile_n]
    }
    /// Record over the quantized activation codes and scales `q`, into `out`.
    pub(crate) fn record(
        self,
        (contract, scope): (&Kernels, &Recording<'_>),
        (weight, scale): (&ProjectionWeight, f32),
        q: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        out: RowMajor<'_, f32>,
        columns: usize,
    ) -> Result<()> {
        let ProjectionWeight::Fp4(_, _, global) = weight else {
            return Err(device_error("resident tuning requires FP4 weights"));
        };
        let plan = GemmPlan {
            main_loop: match self.main_loop {
                MainLoop::Plain => GemmLoop::Plain,
                MainLoop::Prefetch8 => GemmLoop::Prefetch,
            },
            rows: out.rows,
            outputs: out.columns,
            columns,
            tile: self.tile(),
        };
        let inverse = 1.0 / (global * scale);
        // Prompt rows decode both operands to BF16 and reduce on tensor cores; verify lanes and
        // backends without the MMA kernel keep the scalar tiled path.
        if out.rows >= PREFILL_LANES {
            match contract.projection.gemm_fp4_mma(
                scope,
                &plan,
                out.buffer,
                q,
                weight.weight_ref()?,
                inverse,
            ) {
                Ok(()) => return Ok(()),
                Err(error) if error.code == infer_core::ErrorCode::Unsupported => {}
                Err(error) => return Err(device_launch(error)),
            }
        }
        contract
            .projection
            .gemm_fp4(scope, &plan, out.buffer, q, weight.weight_ref()?, inverse)
            .map_err(device_launch)
    }
}

fn device_launch(error: impl Display) -> Error {
    device_error(error.to_string())
}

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

pub type GemmTrial = search::Trial<GemmConfig>;
pub type ResidentGemmEntry = Record<ResidentGemmKey, GemmConfig>;

/// Every non-dominated configuration a search measures against the baseline for `(rows, outputs)`.
fn protocol(rows: usize, outputs: usize) -> Protocol<GemmConfig> {
    let baseline = GemmConfig::baseline_for(rows, outputs);
    let candidates = feasible_row_tiles(rows)
        .iter()
        .copied()
        .flat_map(|tile_m| {
            feasible_column_tiles(outputs)
                .iter()
                .copied()
                .flat_map(move |tile_n| {
                    LOOP_SEARCH.into_iter().map(move |main_loop| GemmConfig {
                        tile_m,
                        tile_n,
                        main_loop,
                    })
                })
        })
        .filter(|config| *config != baseline)
        .collect();
    Protocol {
        baseline,
        candidates,
    }
}

impl ResidentGemmEntry {
    fn valid(&self) -> bool {
        !self.key.kernel_fingerprint.is_empty()
            && self
                .key
                .driver_build
                .as_ref()
                .is_none_or(|build| !build.is_empty())
            && self
                .evidence
                .valid(&protocol(self.key.m, self.key.n), GemmConfig::valid)
    }
}

fn sample_median(samples: &[f32]) -> Option<f32> {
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
    // Preserve quantile_ms(0.5)'s separate f32 multiplies and sum.
    let median = if lo == hi {
        sorted[lo]
    } else {
        let lower = sorted[lo] * MEDIAN_INTERPOLATION;
        let upper = sorted[hi] * MEDIAN_INTERPOLATION;
        lower + upper
    };
    Some(median)
}

pub(crate) fn times_valid(times: &PairedTimes) -> bool {
    !times.baseline_ms.is_empty()
        && times.baseline_ms.len() == times.candidate_ms.len()
        && sample_median(&times.baseline_ms)
            .is_some_and(|median| median.to_bits() == times.baseline_median_ms.to_bits())
        && sample_median(&times.candidate_ms)
            .is_some_and(|median| median.to_bits() == times.candidate_median_ms.to_bits())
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

/// The stored record for `key`, valid or not.
fn cached(table: &TilingTable, key: &ResidentGemmKey) -> Option<ResidentGemmEntry> {
    search::lookup(table, FAMILY, key, |_| true)
}

#[derive(Debug, PartialEq, Eq)]
enum Decision {
    Cached(GemmConfig),
    Baseline,
    Measure,
}

fn decision(
    table: Option<&TilingTable>,
    key: &ResidentGemmKey,
    autotune: bool,
) -> Result<Decision> {
    if let Some(entry) = table.and_then(|table| cached(table, key)) {
        if !entry.valid() {
            return Err(Error::invalid("invalid resident GEMM tuning evidence"));
        }
        return Ok(Decision::Cached(entry.evidence.selected));
    }
    Ok(if autotune {
        Decision::Measure
    } else {
        Decision::Baseline
    })
}

/// Process-local identity of immutable weight codes, scales and scalar scale values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct WeightKey {
    codes: usize,
    scales: usize,
    global: u32,
    activation: u32,
}

impl WeightKey {
    pub(crate) fn new(weight: &ProjectionWeight, scale: f32) -> Result<Self> {
        let ProjectionWeight::Fp4(codes, scales, global) = weight else {
            return Err(Error::invalid("resident GEMM requires FP4 weights"));
        };
        Ok(Self {
            codes: codes.identity(),
            scales: scales.identity(),
            global: global.to_bits(),
            activation: scale.to_bits(),
        })
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct VerificationKey {
    geometry: ResidentGemmKey,
    weight: WeightKey,
    config: GemmConfig,
}

struct Verification {
    codes: Watch,
    scales: Watch,
    accepted: bool,
}

type Verifications = Mutex<BTreeMap<VerificationKey, Verification>>;
fn verifications() -> &'static Verifications {
    static VERIFIED: OnceLock<Verifications> = OnceLock::new();
    VERIFIED.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Frontend-only identities: no cubin compilation or kernel execution is requested here.
pub(super) fn kernel_environment(device: &CudaDevice) -> Result<String> {
    use crate::kernel_source::jit as compiler;
    let compile = JitOptions::default();
    Ok(format!(
        "{}:{}:{:?}:{:?}:{:?}:{:?}",
        device.profile()?.architecture,
        compiler::compiler(),
        compiler::bytecode_override(),
        compile,
        var_os("CUTILE_DISABLE_CHECK_HOISTING"),
        var_os("CUTILE_FORCE_DEVICE_CHECKS"),
    ))
}

fn kernel_fingerprint(device: &CudaDevice, shape: [usize; GEMM_RANK]) -> Result<String> {
    type Fingerprints = Mutex<BTreeMap<(String, [usize; GEMM_RANK]), String>>;
    static FINGERPRINTS: OnceLock<Fingerprints> = OnceLock::new();
    let environment = kernel_environment(device)?;
    let memo = FINGERPRINTS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let cached = memo
        .lock()
        .map_err(|_| Error::invariant("kernel identity cache poisoned"))?
        .get(&(environment.clone(), shape))
        .cloned();
    if let Some(value) = cached {
        return Ok(value);
    }
    let identities = identity::fp4_candidates(
        device.tile(),
        shape,
        identity::Fp4Search {
            group: NVFP4_GROUP_SIZE,
            codes_tile: NVFP4_QUANT_CODES_TILE,
            scales_tile: NVFP4_QUANT_SCALES_TILE,
            tile_m: &TILE_M_SEARCH,
            tile_n: &TILE_N_SEARCH,
        },
    )?;
    let fingerprint = serde_json::to_string(&identities).map_err(device_error)?;
    memo.lock()
        .map_err(|_| Error::invariant("kernel identity cache poisoned"))?
        .insert((environment, shape), fingerprint.clone());
    Ok(fingerprint)
}

/// A performance cache never substitutes for this real weight and scale's numerical gate.
fn verified_config(
    device: &CudaDevice,
    weight: &ProjectionWeight,
    scale: f32,
    key: &ResidentGemmKey,
    selected: GemmConfig,
) -> Result<GemmConfig> {
    let baseline = GemmConfig::baseline(key.m);
    if selected == baseline {
        return Ok(baseline);
    }
    let ProjectionWeight::Fp4(codes, scales, _) = weight else {
        return Err(Error::invalid("resident GEMM requires FP4 weights"));
    };
    let verification_key = VerificationKey {
        geometry: key.clone(),
        weight: WeightKey::new(weight, scale)?,
        config: selected,
    };
    let cache = verifications();
    if let Some(previous) = cache
        .lock()
        .map_err(|_| Error::invariant("weight verification cache poisoned"))?
        .get(&verification_key)
        && previous.codes.watches(codes.allocation())
        && previous.scales.watches(scales.allocation())
    {
        return Ok(if previous.accepted {
            selected
        } else {
            baseline
        });
    }
    // A prior search cannot evict an otherwise usable cached choice. Every new weight still
    // completes its numerical proof; only searches for new performance evidence are time-bounded.
    let started = Instant::now();
    let validate = || -> Result<()> {
        let shape = [key.m, key.n, key.k];
        let base = Captured::new(device, weight, scale, shape, baseline)?;
        let candidate = Captured::new(device, weight, scale, shape, selected)?;
        base.run(device)?;
        candidate.run(device)?;
        verify_bitwise(
            &device.runtime().read(&candidate.output)?,
            &device.runtime().read(&base.output)?,
        )
    };
    let result = validate();
    if let Err(error) = &result {
        tracing::warn!(target: "infer::tuning", ?key, ?selected, %error,
            "resident GEMM weight verification failed: this weight uses baseline");
    }
    let accepted = result.is_ok();
    remember_verification(weight, verification_key, accepted)?;
    tracing::debug!(target: "infer::tuning", shape=?[key.m, key.n, key.k], ?selected,
        accepted, elapsed_ms=started.elapsed().as_millis(), "resident GEMM cached choice weight proof");
    Ok(if accepted { selected } else { baseline })
}

/// Store a real-weight proof without retaining a checkpoint after its final owner is dropped.
fn remember_verification(
    weight: &ProjectionWeight,
    verification_key: VerificationKey,
    accepted: bool,
) -> Result<()> {
    let ProjectionWeight::Fp4(codes, scales, _) = weight else {
        return Err(Error::invalid("resident GEMM requires FP4 weights"));
    };
    let mut verified = verifications()
        .lock()
        .map_err(|_| Error::invariant("weight verification cache poisoned"))?;
    verified.retain(|_, entry| entry.codes.is_live() && entry.scales.is_live());
    verified.insert(
        verification_key,
        Verification {
            codes: codes.watch(),
            scales: scales.watch(),
            accepted,
        },
    );
    drop(verified);
    Ok(())
}

type Memo = Mutex<BTreeMap<ResidentGemmKey, GemmConfig>>;
fn memo() -> &'static Memo {
    static MEMO: OnceLock<Memo> = OnceLock::new();
    MEMO.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Resolve outside graph capture. No diagnostic override contributes tuning evidence.
pub(crate) fn select(
    device: &CudaDevice,
    weight: &ProjectionWeight,
    scale: f32,
    shape: [usize; GEMM_RANK],
    autotune: bool,
    session: &ResidentTuningSession,
) -> GemmConfig {
    let baseline = GemmConfig::baseline_for(shape[0], shape[1]);
    match resolve(device, weight, scale, shape, autotune, session) {
        Ok(config) => config,
        Err(error) => {
            tracing::warn!(target: "infer::tuning", ?shape, ?baseline, %error, "resident GEMM conservative fallback");
            baseline
        }
    }
}

/// Current native comparison identity, shared by optional FP4 library qualifications.
pub(crate) fn cache_key(device: &CudaDevice, shape: [usize; GEMM_RANK]) -> Result<ResidentGemmKey> {
    ResidentGemmKey::new(
        device.profile()?,
        CudaDevice::driver_version()?,
        shape,
        driver_build(),
        kernel_fingerprint(device, shape)?,
    )
}

fn resolve(
    device: &CudaDevice,
    weight: &ProjectionWeight,
    scale: f32,
    shape: [usize; GEMM_RANK],
    autotune: bool,
    session: &ResidentTuningSession,
) -> Result<GemmConfig> {
    let profile = device.profile()?;
    let derived = GemmConfig::derived(shape[0], shape[1], profile.multiprocessors);
    let fingerprint = kernel_fingerprint(device, shape)?;
    let key = ResidentGemmKey::new(
        profile,
        CudaDevice::driver_version()?,
        shape,
        driver_build(),
        fingerprint,
    )?;
    let cached = memo()
        .lock()
        .map_err(|_| Error::invariant("resident tuning cache poisoned"))?
        .get(&key)
        .copied();
    if let Some(config) = cached {
        tracing::debug!(target: "infer::tuning", ?key, ?config, source="process-cache", "resident GEMM selected");
        let config = verified_config(device, weight, scale, &key, config)?;
        session.complete_projection(ProjectionKind::Fp4, shape)?;
        return Ok(config);
    }
    let path = super::table_path();
    let table = if key.driver_build.is_some() {
        super::resolve_table(path.as_deref())?
    } else {
        tracing::warn!(target: "infer::tuning", "driver build unavailable: persistent resident GEMM decisions disabled");
        None
    };
    let Some((config, source)) = selected_config(
        device,
        weight,
        scale,
        &key,
        table.as_deref(),
        session,
        (autotune, path.as_deref()),
    )?
    else {
        return Ok(derived);
    };
    memo()
        .lock()
        .map_err(|_| Error::invariant("resident tuning cache poisoned"))?
        .insert(key.clone(), config);
    tracing::debug!(target: "infer::tuning", ?key, ?config, source, "resident GEMM selected");
    let config = verified_config(device, weight, scale, &key, config)?;
    session.complete_projection(ProjectionKind::Fp4, shape)?;
    Ok(config)
}

fn selected_config(
    device: &CudaDevice,
    weight: &ProjectionWeight,
    scale: f32,
    key: &ResidentGemmKey,
    table: Option<&TilingTable>,
    session: &ResidentTuningSession,
    (autotune, path): (bool, Option<&Path>),
) -> Result<Option<(GemmConfig, &'static str)>> {
    let selected = match decision(table, key, autotune)? {
        Decision::Cached(config) => {
            if let Some(entry) = table.and_then(|table| cached(table, key)) {
                let confirmation = &entry.evidence.confirmation;
                tracing::debug!(target: "infer::tuning", ?key, ?config, source="table-cache",
                    cold_baseline_ms=confirmation.cold.baseline_median_ms,
                    cold_candidate_ms=confirmation.cold.candidate_median_ms,
                    warm_baseline_ms=confirmation.warm.baseline_median_ms,
                    warm_candidate_ms=confirmation.warm.candidate_median_ms,
                    "resident GEMM cached timings");
            }
            (config, "table-cache")
        }
        Decision::Baseline => {
            let derived = GemmConfig::derived(key.m, key.n, device.profile()?.multiprocessors);
            tracing::debug!(target: "infer::tuning", ?key, ?derived, source="autotune-disabled", "resident GEMM selected");
            return Ok(None);
        }
        Decision::Measure => {
            let Some(config) = measured_config(device, weight, scale, key, session, path)? else {
                return Ok(None);
            };
            (config, "measured")
        }
    };
    Ok(Some(selected))
}

fn measured_config(
    device: &CudaDevice,
    weight: &ProjectionWeight,
    scale: f32,
    key: &ResidentGemmKey,
    session: &ResidentTuningSession,
    path: Option<&Path>,
) -> Result<Option<GemmConfig>> {
    let baseline = GemmConfig::baseline(key.m);
    let entry = match tune(device, weight, scale, key.clone(), session) {
        Ok(Some(entry)) => entry,
        Ok(None) => return Ok(None),
        Err(error) => {
            tracing::warn!(target: "infer::tuning", ?key, ?baseline, %error,
                source="measurement-fallback", "resident GEMM conservative fallback");
            memo()
                .lock()
                .map_err(|_| Error::invariant("resident tuning cache poisoned"))?
                .insert(key.clone(), baseline);
            return Ok(None);
        }
    };
    let config = entry.evidence.selected;
    // Search and independent confirmation already proved this exact weight and scale.
    if config != baseline {
        remember_verification(
            weight,
            VerificationKey {
                geometry: key.clone(),
                weight: WeightKey::new(weight, scale)?,
                config,
            },
            true,
        )?;
    }
    let cached = key.driver_build.is_some() && search::store(path, FAMILY, &entry);
    let confirmation = &entry.evidence.confirmation;
    tracing::debug!(target: "infer::tuning", ?key, ?config, cached,
        cold_speedup=confirmation.cold.speedup, warm_speedup=confirmation.warm.speedup,
        cold_baseline_ms=confirmation.cold.baseline_median_ms,
        cold_candidate_ms=confirmation.cold.candidate_median_ms,
        warm_baseline_ms=confirmation.warm.baseline_median_ms,
        warm_candidate_ms=confirmation.warm.candidate_median_ms,
        source="measured", "resident GEMM selected");
    tracing::debug!(target: "infer::tuning", evidence=%serde_json::to_string(&entry).map_err(device_error)?, "resident GEMM paired timings");
    Ok(Some(config))
}

pub(super) struct Captured {
    graph: Graph,
    output: Allocation<f32>,
    _input: Allocation<f32>,
    _packed: Allocation<f4e2m1fnx2>,
    _scales: Allocation<f8e4m3fn>,
}

impl Captured {
    fn new(
        device: &CudaDevice,
        weight: &ProjectionWeight,
        scale: f32,
        shape: [usize; GEMM_RANK],
        config: GemmConfig,
    ) -> Result<Self> {
        let [m, n, k] = shape;
        weight.validate(n, k)?;
        if m == 0 || !scale.is_finite() || scale <= 0.0 || !config.valid() {
            return Err(Error::invalid("resident GEMM tuning input"));
        }
        let length = m
            .checked_mul(k)
            .ok_or_else(|| Error::invalid("resident tuning input overflow"))?;
        let values = (0..length)
            .map(|i| {
                (f32::from(
                    u16::try_from((i % SAMPLE_PERIOD) * SAMPLE_STRIDE % SAMPLE_PERIOD)
                        .unwrap_or_default(),
                ) - SAMPLE_CENTER)
                    / SAMPLE_DIVISOR
            })
            .collect();
        let runtime = device.runtime();
        let input = runtime.upload(values)?;
        let packed = runtime.zeros::<f4e2m1fnx2>(m * (k / 2))?;
        let scales = runtime.zeros::<f8e4m3fn>(m * (k / NVFP4_GROUP_SIZE))?;
        let output = runtime.zeros::<f32>(m * n)?;
        let contract = device.kernels();
        let graph = device.tile().capture(|scope| {
            contract
                .projection
                .quantize_fp4(
                    scope,
                    &Fp4QuantPlan {
                        kind: Fp4QuantKind::Whole,
                        rows: m,
                        columns: k,
                        codes_tile: NVFP4_QUANT_CODES_TILE,
                        scales_tile: NVFP4_QUANT_SCALES_TILE,
                    },
                    buffer(&packed)?,
                    buffer(&scales)?,
                    buffer(&input)?,
                    scale,
                )
                .map_err(device_launch)?;
            config.record(
                (&contract, scope),
                (weight, scale),
                (buffer(&packed)?, buffer(&scales)?),
                RowMajor::new(buffer(&output)?, m, n)?,
                k,
            )
        })?;
        Ok(Self {
            graph,
            output,
            _input: input,
            _packed: packed,
            _scales: scales,
        })
    }
    fn run(&self, device: &CudaDevice) -> Result<()> {
        device.tile().sync(self.graph.launch())?;
        Ok(())
    }
}

fn verify_bitwise(actual: &[f32], expected: &[f32]) -> Result<()> {
    if actual.is_empty()
        || actual.len() != expected.len()
        || actual
            .iter()
            .zip(expected)
            .any(|(a, b)| !a.is_finite() || !b.is_finite() || a.to_bits() != b.to_bits())
    {
        return Err(Error::invariant("resident GEMM tuning changed output bits"));
    }
    Ok(())
}

fn ordered_times(first: &[f32], second: &[f32], order: MeasurementOrder) -> Result<PairedTimes> {
    let (baseline, candidate) = match order {
        MeasurementOrder::BaselineFirst => (first, second),
        MeasurementOrder::CandidateFirst => (second, first),
        MeasurementOrder::Unspecified => {
            return Err(Error::invalid(
                "resident GEMM measurement arm order missing",
            ));
        }
    };
    paired_times(baseline, candidate)
        .ok_or_else(|| Error::invalid("resident GEMM paired timing samples"))
}

/// Paired samples with their medians and speedup; `None` unless they pass [`times_valid`].
pub(crate) fn paired_times(baseline: &[f32], candidate: &[f32]) -> Option<PairedTimes> {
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

pub(super) fn measure_graphs(
    device: &CudaDevice,
    baseline: &Graph,
    candidate: &Graph,
    clear_l2: bool,
    order: MeasurementOrder,
) -> Result<PairedTimes> {
    let options = Timing {
        warmup: Duration::from_millis(WARMUP_MS),
        rep: Duration::from_millis(REP_MS),
        min_reps: MIN_REPS,
        max_reps: MAX_REPS,
        clear_l2,
    };
    let run = |graph: &Graph| device.tile().sync(graph.launch());
    let (first, second) = match order {
        MeasurementOrder::BaselineFirst => (baseline, candidate),
        MeasurementOrder::CandidateFirst => (candidate, baseline),
        MeasurementOrder::Unspecified => {
            return Err(Error::invalid(
                "resident GEMM measurement arm order missing",
            ));
        }
    };
    let (a, b) = device
        .tile()
        .time_paired(&options, || run(first), || run(second))
        .map_err(device_error)?;
    ordered_times(a.times_ms(), b.times_ms(), order)
}

fn trial(
    device: &CudaDevice,
    base: &Captured,
    candidate: &Captured,
    config: GemmConfig,
    order: MeasurementOrder,
) -> Result<GemmTrial> {
    Ok(GemmTrial {
        choice: config,
        order,
        cold: measure_graphs(device, &base.graph, &candidate.graph, true, order)?,
        warm: measure_graphs(device, &base.graph, &candidate.graph, false, order)?,
    })
}

/// One known-good baseline and immutable real-weight inputs for candidate trials.
struct CandidateSearch<'a> {
    device: &'a CudaDevice,
    weight: &'a ProjectionWeight,
    scale: f32,
    shape: [usize; GEMM_RANK],
    base: &'a Captured,
    expected: &'a [f32],
}

impl CandidateSearch<'_> {
    fn trial(&self, config: GemmConfig, order: MeasurementOrder) -> Result<GemmTrial> {
        let candidate = Captured::new(self.device, self.weight, self.scale, self.shape, config)?;
        candidate.run(self.device)?;
        verify_bitwise(
            &self.device.runtime().read(&candidate.output)?,
            self.expected,
        )?;
        let measured = trial(self.device, self.base, &candidate, config, order)?;
        verify_bitwise(
            &self.device.runtime().read(&candidate.output)?,
            self.expected,
        )?;
        Ok(measured)
    }

    fn verify_baseline(&self) -> Result<()> {
        self.base.run(self.device)?;
        verify_bitwise(
            &self.device.runtime().read(&self.base.output)?,
            self.expected,
        )
    }
}

pub(super) fn tune(
    device: &CudaDevice,
    weight: &ProjectionWeight,
    scale: f32,
    key: ResidentGemmKey,
    session: &ResidentTuningSession,
) -> Result<Option<ResidentGemmEntry>> {
    let compile = JitOptions::default();
    if cfg!(debug_assertions)
        || compile.device_debug()
        || compile.opt_level().is_some_and(|opt| opt != JIT_OPT_LEVEL)
    {
        return Err(Error::invalid(
            "resident tuning requires release and CUDA JIT O3",
        ));
    }
    let shape = [key.m, key.n, key.k];
    session.plan_projection(ProjectionKind::Fp4, shape, search_trials(shape))?;
    let _search = session.projection_search()?;
    if session.exhausted(&key) {
        return Ok(None);
    }
    let baseline = GemmConfig::baseline_for(key.m, key.n);
    let base = Captured::new(device, weight, scale, shape, baseline)?;
    base.run(device)?;
    let expected = device.runtime().read(&base.output)?;
    verify_bitwise(&expected, &expected)?;
    let search = CandidateSearch {
        device,
        weight,
        scale,
        shape,
        base: &base,
        expected: &expected,
    };
    let Some(evidence) = search::run(
        &protocol(key.m, key.n),
        || !session.exhausted(&key),
        |config, order| search.trial(config, order),
        |config, error| {
            tracing::warn!(target: "infer::tuning", ?key, ?config, %error,
                "resident GEMM candidate rejected");
            // A baseline/device failure still aborts the search; no recovery is assumed.
            search.verify_baseline()
        },
    )?
    else {
        return Ok(None);
    };
    let entry = Record { key, evidence };
    if !entry.valid() {
        return Err(Error::invalid("invalid resident GEMM confirmation timings"));
    }
    Ok(Some(entry))
}

#[cfg(test)]
mod tests;
