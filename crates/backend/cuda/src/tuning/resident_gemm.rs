//! Actual-weight W4A4 graph tuning. Every candidate preserves quantization and K order.
pub(crate) mod swiglu;
use super::TilingTable;
use super::engine::{FamilyMemo, ResolutionSource, TunableFamily, TuningEngine};
use super::hardware::HardwareContext;
pub use super::measure::{MeasurementOrder, PairedTimes};
pub(crate) use super::measure::{measure_cold_warm, require_release_jit, times_valid};
use super::projection_budget::{
    GEMM_RANK, ProjectionKind, ProjectionShape, SearchBudget, SearchScope,
};
use super::scope::ScenarioKey;
use super::search::{self, Protocol, Record};
use super::store::TuningStore;
#[cfg(test)]
use super::store::machine_table_path;
use crate::buffers::RowMajor;
use crate::buffers::buffer;
use crate::constants::FP4_MMA_MIN_ROWS;
use crate::constants::NVFP4_GROUP_SIZE;
use crate::constants::NVFP4_QUANT_CODES_TILE;
use crate::constants::NVFP4_QUANT_SCALES_TILE;
use crate::kernel_source::identity;
use crate::kernel_source::jit::JitOptions;
use crate::kernel_source::runtime::{Allocation, Graph, Watch};
use crate::kernel_source::runtime::{f4e2m1fnx2, f8e4m3fn};
use crate::launch::attention_mma::catalog::shared_catalog;
use crate::tuning::jit_identity::JitIdentity;
use crate::tuning::tiles::{
    COLUMN_TILES, PROMPT_GEMM_TILE_ROWS, QUANT_GEMM_TILE, ROW_TILES, WIDE_PROMPT_COLUMNS,
    WIDE_PROMPT_GEMM_TILE_ROWS, WIDE_PROMPT_ROWS, baseline_column_tile, derived_tile_for_hardware,
    feasible_column_tiles, feasible_row_tiles, rank_tiles_for_hardware,
};
use crate::{
    device::{CudaDevice, device_error},
    mlp::ProjectionWeight,
};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::{PROJECTION_NVFP4_GEMV, PROJECTION_NVFP4_MMA};
use infer_cuda_kernels::contract::{
    Buffer, Fp4Pair, Fp4QuantKind, Fp4QuantPlan, Fp8, GemmLoop, GemmPlan, Kernels, Recording,
};
use infer_ir::kernel_catalog::{
    CellFamily, CellScenario, KernelCell, NumericProfile, Phase, ProjectionGeometry,
};
use serde::{Deserialize, Serialize};
use std::fmt::Display;
use std::{
    collections::BTreeMap,
    sync::{Mutex, OnceLock},
    time::{Duration, Instant},
};
pub use swiglu::Entry as SwigluEntry;

/// Bump when quantization, arithmetic or the paired measurement protocol changes.
/// Name of this family's records in the tuning table.
pub(crate) const FAMILY: &str = "resident_gemm";
const KERNEL_SCHEMA: &str = "cutile0.4-nvfp4-v4:search-ab:confirm-ba:block16-e4m3:quant512:mma-m16n8k64:f32:full-output:alpha1/(wg*xs):tile-m128:gemv-m8";
const ACTIVATION_MODE: &str = "nvfp4-w4a4-block16";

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
const HARDWARE_VALIDATION_BUDGET: Duration = Duration::from_mins(10);

/// Shared by target/draft weights and every program created from one loaded model.
///
/// The allowance starts at the first new resident search, after weight binding.
/// Cache identities and mandatory real-weight proofs remain available after it expires.
pub struct ResidentTuningSession {
    projection_budget: Mutex<SearchBudget>,
    greedy_started: OnceLock<Instant>,
    norm_started: OnceLock<Instant>,
    recurrent_started: OnceLock<Instant>,
    attention_started: OnceLock<Instant>,
    budget: Duration,
    /// The machine-local table every tuner of this model reads and writes.
    store: TuningStore,
}

impl Default for ResidentTuningSession {
    fn default() -> Self {
        Self {
            projection_budget: Mutex::new(SearchBudget::default()),
            greedy_started: OnceLock::new(),
            norm_started: OnceLock::new(),
            recurrent_started: OnceLock::new(),
            attention_started: OnceLock::new(),
            budget: AUXILIARY_SEARCH_BUDGET,
            store: TuningStore::at(None),
        }
    }
}

impl ResidentTuningSession {
    /// A session whose tuners read and write `store`, the table the load was configured with.
    #[must_use]
    pub fn with_store(store: TuningStore) -> Self {
        Self {
            store,
            ..Self::default()
        }
    }

    /// The tuning table owner every family of this model resolves through.
    #[must_use]
    pub const fn store(&self) -> &TuningStore {
        &self.store
    }

    /// A session on the table the test process's environment names, as a CLI load would use.
    #[cfg(test)]
    pub(crate) fn with_machine_table() -> Self {
        Self::with_store(TuningStore::at(machine_table_path()))
    }
    #[cfg(test)]
    pub(crate) fn for_hardware_validation() -> Self {
        Self {
            budget: HARDWARE_VALIDATION_BUDGET,
            projection_budget: Mutex::new(SearchBudget::with_limit(HARDWARE_VALIDATION_BUDGET)),
            ..Self::with_machine_table()
        }
    }
    #[cfg(test)]
    pub(crate) fn without_search_budget() -> Self {
        Self {
            budget: Duration::ZERO,
            projection_budget: Mutex::new(SearchBudget::with_limit(Duration::ZERO)),
            ..Self::with_machine_table()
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
        tracing::debug!(target: "infer::tuning", planned_shapes=snapshot.planned,
            budget_ms=snapshot.allowance.as_millis(), search_elapsed_ms=snapshot.elapsed.as_millis(),
            pending_shapes=?snapshot.pending, "resident projection preparation coverage");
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

/// Rows, columns and inner dimension of a measured projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct GemmShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

impl GemmShape {
    /// The dimensions in `[m, n, k]` order.
    #[must_use]
    pub const fn dims(self) -> [usize; GEMM_RANK] {
        [self.m, self.n, self.k]
    }
}

impl From<[usize; GEMM_RANK]> for GemmShape {
    fn from([m, n, k]: [usize; GEMM_RANK]) -> Self {
        Self { m, n, k }
    }
}

/// Device, kernel identities, protocol and shape of a projection record.
pub type ResidentGemmKey = ScenarioKey<GemmShape>;

/// The protocol of a projection search: `schema` under the release compiler policy, for
/// `activation` quantization.
pub(super) fn gemm_protocol(schema: &str, activation: &str) -> String {
    let compile = JitOptions::default();
    format!(
        "{schema}:jit-opt{:?}:debug{}:{activation}",
        compile.opt_level(),
        compile.device_debug()
    )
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
    pub(crate) fn derived_for_hardware(rows: usize, outputs: usize, hw: &HardwareContext) -> Self {
        let [tile_m, tile_n] = derived_tile_for_hardware(rows, outputs, hw);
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
        self.record_active((contract, scope), (weight, scale), q, out, columns, None)
    }

    /// [`Self::record`] skipping M-tiles past GPU-resident `active_rows[1]` when supported.
    pub(crate) fn record_active(
        self,
        (contract, scope): (&Kernels, &Recording<'_>),
        (weight, scale): (&ProjectionWeight, f32),
        q: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        out: RowMajor<'_, f32>,
        columns: usize,
        active_rows: Option<Buffer<'_, i32>>,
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
        // Narrow batches (`M <= 8`) use vectorized multi-row GEMV; wider batches use native
        // block-scaled FP4 MMA (or BF16-decoded WMMA when unaligned).
        if out.rows >= FP4_MMA_MIN_ROWS {
            match contract.projection.gemm_fp4_mma_active(
                scope,
                &plan,
                out.buffer,
                q,
                weight.weight_ref()?,
                (inverse, active_rows),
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

/// Hardware-first ranked protocol ordering wide saturating tiles first on NVFP4 hardware.
fn protocol_for_hardware(
    rows: usize,
    outputs: usize,
    hw: &HardwareContext,
) -> Protocol<GemmConfig> {
    let baseline = GemmConfig::baseline_for(rows, outputs);
    let mut tile_pairs: Vec<[usize; 2]> = feasible_row_tiles(rows)
        .iter()
        .copied()
        .flat_map(|tile_m| {
            feasible_column_tiles(outputs)
                .iter()
                .copied()
                .map(move |tile_n| [tile_m, tile_n])
        })
        .collect();
    rank_tiles_for_hardware(&mut tile_pairs, rows, outputs, hw);
    let prefer_prefetch = rows >= WIDE_PROMPT_ROWS || hw.prefers_nvfp4_fast_path();
    let loops = if prefer_prefetch {
        [MainLoop::Prefetch8, MainLoop::Plain]
    } else {
        LOOP_SEARCH
    };
    let candidates = tile_pairs
        .into_iter()
        .flat_map(|[tile_m, tile_n]| {
            loops.into_iter().map(move |main_loop| GemmConfig {
                tile_m,
                tile_n,
                main_loop,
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
        self.key.current(&native_protocol())
            && self.evidence.valid(
                &protocol(self.key.shape.m, self.key.shape.n),
                GemmConfig::valid,
            )
    }
}

/// The stored record for `key`, valid or not.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by resident_gemm table validation tests")
)]
fn cached(table: &TilingTable, key: &ResidentGemmKey) -> Option<ResidentGemmEntry> {
    search::lookup(table, FAMILY, key, |_| true)
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by resident_gemm table validation tests")
)]
#[derive(Debug, PartialEq, Eq)]
enum Decision {
    Cached(GemmConfig),
    Baseline,
    Measure,
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by resident_gemm table validation tests")
)]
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
    Ok(JitIdentity::of(device)?.colon_key())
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
    let baseline = GemmConfig::baseline(key.shape.m);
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
        let shape = key.shape.dims();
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
    tracing::debug!(target: "infer::tuning", shape=?key.shape.dims(), ?selected,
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

fn memo() -> &'static FamilyMemo<ResidentGemmKey, GemmConfig> {
    static MEMO: FamilyMemo<ResidentGemmKey, GemmConfig> =
        FamilyMemo::new("resident tuning cache poisoned");
    &MEMO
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

/// The protocol of the native NVFP4 projection search.
pub(crate) fn native_protocol() -> String {
    gemm_protocol(KERNEL_SCHEMA, ACTIVATION_MODE)
}

fn key_with_hardware(
    hw: &HardwareContext,
    kernel_fingerprint: String,
    shape: [usize; GEMM_RANK],
) -> ResidentGemmKey {
    ResidentGemmKey::new(hw, kernel_fingerprint, &native_protocol(), shape.into())
}

pub(super) const fn nvfp4_scenario(shape: ProjectionShape) -> CellScenario {
    let phase = if shape[0] < FP4_MMA_MIN_ROWS {
        Phase::Decode
    } else {
        Phase::Prefill
    };
    CellScenario::new(CellFamily::PROJECTION, phase, NumericProfile::NVFP4).with_projection(
        ProjectionGeometry {
            rows: shape[0],
            outputs: shape[1],
            columns: shape[2],
        },
    )
}

pub(super) const fn nvfp4_cell(rows: usize) -> &'static KernelCell {
    if rows < FP4_MMA_MIN_ROWS {
        &PROJECTION_NVFP4_GEMV
    } else {
        &PROJECTION_NVFP4_MMA
    }
}

struct ResidentGemmFamily<'a> {
    device: &'a CudaDevice,
    weight: &'a ProjectionWeight,
    scale: f32,
    shape: [usize; GEMM_RANK],
    session: &'a ResidentTuningSession,
}

impl TunableFamily for ResidentGemmFamily<'_> {
    type Key = ResidentGemmKey;
    type Choice = GemmConfig;

    fn family_name(&self) -> &'static str {
        FAMILY
    }

    fn catalog_scenario(&self, key: &Self::Key) -> Option<CellScenario> {
        Some(nvfp4_scenario(key.shape.dims()))
    }

    fn choice_cell(&self, _choice: Self::Choice) -> Option<&'static KernelCell> {
        Some(nvfp4_cell(self.shape[0]))
    }

    fn artifact_digest(&self, key: &Self::Key, _choice: Self::Choice) -> Option<String> {
        Some(key.kernels.clone())
    }

    fn is_persistable(&self, key: &Self::Key) -> bool {
        key.is_persistable()
    }

    fn hardware_default(&self, hw: &HardwareContext) -> Self::Choice {
        GemmConfig::derived_for_hardware(self.shape[0], self.shape[1], hw)
    }

    fn validate_record(&self, record: &Record<Self::Key, Self::Choice>) -> bool {
        record.valid()
    }

    fn reject_invalid_cached(&self) -> bool {
        true
    }

    fn invalid_cache_error(&self) -> &'static str {
        "invalid resident GEMM tuning evidence"
    }

    fn permits_search(&self) -> bool {
        true
    }

    fn measure(
        &mut self,
        hw: &HardwareContext,
        key: Self::Key,
    ) -> Result<Option<Record<Self::Key, Self::Choice>>> {
        let baseline = GemmConfig::baseline(key.shape.m);
        match tune_with_hw(
            self.device,
            self.weight,
            self.scale,
            key.clone(),
            self.session,
            hw,
        ) {
            Ok(Some(entry)) => {
                let config = entry.evidence.selected;
                if config != baseline {
                    remember_verification(
                        self.weight,
                        VerificationKey {
                            geometry: key,
                            weight: WeightKey::new(self.weight, self.scale)?,
                            config,
                        },
                        true,
                    )?;
                }
                Ok(Some(entry))
            }
            Ok(None) => Ok(None),
            Err(error) => {
                tracing::warn!(target: "infer::tuning", ?key, ?baseline, %error,
                    source="measurement-fallback", "resident GEMM conservative fallback");
                memo().insert(key, baseline)?;
                Ok(None)
            }
        }
    }
}

fn resolve(
    device: &CudaDevice,
    weight: &ProjectionWeight,
    scale: f32,
    shape: [usize; GEMM_RANK],
    autotune: bool,
    session: &ResidentTuningSession,
) -> Result<GemmConfig> {
    let hw = HardwareContext::for_device(device)?;
    if !hw.has_persistent_driver() {
        tracing::warn!(target: "infer::tuning", "driver build unavailable: persistent resident GEMM decisions disabled");
    }
    let key = key_with_hardware(&hw, kernel_fingerprint(device, shape)?, shape);
    let mut family = ResidentGemmFamily {
        device,
        weight,
        scale,
        shape,
        session,
    };
    let outcome = TuningEngine::new(&hw, session.store().clone(), autotune).resolve(
        &mut family,
        key.clone(),
        Some(memo()),
    )?;
    if matches!(outcome.source, ResolutionSource::HardwareDefault) {
        return Ok(outcome.choice);
    }
    let config = verified_config(device, weight, scale, &key, outcome.choice)?;
    session.complete_projection(ProjectionKind::Fp4, shape)?;
    Ok(config)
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
        let values = Vec::from_fn(length, |i| {
            (f32::from(
                u16::try_from((i % SAMPLE_PERIOD) * SAMPLE_STRIDE % SAMPLE_PERIOD)
                    .unwrap_or_default(),
            ) - SAMPLE_CENTER)
                / SAMPLE_DIVISOR
        });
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
        let measured = measure_cold_warm(
            self.device,
            &self.base.graph,
            &candidate.graph,
            config,
            order,
        )?;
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

fn tune_with_hw(
    device: &CudaDevice,
    weight: &ProjectionWeight,
    scale: f32,
    key: ResidentGemmKey,
    session: &ResidentTuningSession,
    hw: &HardwareContext,
) -> Result<Option<ResidentGemmEntry>> {
    let shape = key.shape.dims();
    let scenario = nvfp4_scenario(shape);
    let cell = nvfp4_cell(shape[0]);
    if !shared_catalog().is_some_and(|catalog| {
        catalog
            .eligible(&scenario, &hw.cell_target())
            .iter()
            .any(|candidate| candidate.id() == cell.id())
    }) {
        return Ok(None);
    }
    session.plan_projection(ProjectionKind::Fp4, shape, search_trials(shape))?;
    let _search = session.projection_search()?;
    if session.exhausted(&key) {
        return Ok(None);
    }
    require_release_jit("resident")?;
    let baseline = GemmConfig::baseline_for(key.shape.m, key.shape.n);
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
        &protocol_for_hardware(key.shape.m, key.shape.n, hw),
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
