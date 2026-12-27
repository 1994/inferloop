//! Measure the actual pooled row geometry before capture; new paths retain private F32 bits.
mod capture;
mod evidence;
use crate::buffers::RowMajor;
use crate::buffers::buffer;
use crate::constants::{
    CB_DECODE_SLOTS, GEMV_WIDE_OUTPUT_RATIO, PREFILL_GEMM_TILE_N, PREFILL_LANES,
    SMALL_GEMV_MAX_ROWS,
};
use crate::device::CudaDevice;
use crate::device::device_error;
use crate::kernel_source::runtime::Watch;
use crate::kernel_source::runtime::bf16;
use crate::launch::attention_mma::catalog::shared_catalog;
use crate::mlp::Matrix;
use crate::strategy::LinearTiling;
use crate::tuning::engine::{FamilyMemo, ResolutionSource, TunableFamily, TuningEngine};
use crate::tuning::hardware::HardwareContext;
use crate::tuning::projection_budget::{ProjectionKind, ProjectionShape};
use crate::tuning::resident_gemm::{
    MeasurementOrder, ResidentGemmKey, ResidentTuningSession, measure_cold_warm,
    require_release_jit,
};
use crate::tuning::search::{self, Record};
use crate::tuning::tiles::SMALL_GEMM_TILE;
use capture::{Captured, key, verify};
use evidence::protocol;
pub use evidence::{Entry, Trial};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::{
    DENSE_GEMV_COLUMNS, PROJECTION_BF16_GEMV, PROJECTION_BF16_MMA,
};
use infer_cuda_kernels::contract::{Buffer, DenseKernel, DenseRowsPlan, Kernels, Recording};
use infer_ir::kernel_catalog::{
    CellFamily, CellScenario, KernelCell, NumericProfile, Phase, ProjectionGeometry,
};
use serde::{Deserialize, Serialize};
#[cfg(test)]
use std::cell::Cell;
use std::collections::BTreeMap;
#[cfg(test)]
use std::mem::DropGuard;
use std::sync::{Mutex, OnceLock};

/// Name of this family's records in the tuning table.
pub(crate) const FAMILY: &str = "pool_dense";
/// ABI of the existing row-tiled private-reduction kernel.
pub(crate) const SHARED_ROWS: usize = 4;
/// Existing qualified small-output family, independent of the row crossover.
const MAX_SMALL_OUTPUTS: usize = 128;
/// Existing qualified reduction-width family.
const MIN_SMALL_COLUMNS: usize = 4096;
/// Threshold rows dividing small GEMV from batched tensor-core prefill.
const CONFIRMATIONS: usize = 2;
/// Output tile rows of the tensor-core family.
const NATIVE_TILE_ROWS: usize = SMALL_GEMM_TILE[0];
/// Output tile columns of the wider tensor-core candidates.
const NATIVE_WIDE_64: usize = 64;
/// Widest tensor-core candidate; wider accumulators cost more than they save in measured shapes.
const NATIVE_WIDE_128: usize = 128;
/// Rows of the balanced prompt tile candidate.
const PROMPT_M64: usize = 64;
/// Rows of the tall prompt tile candidate.
const PROMPT_M128: usize = 128;
/// Outputs of the balanced prompt tile candidate.
const PROMPT_N128: usize = 128;
/// Outputs of the wide prompt tile candidate.
const PROMPT_N256: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Choice {
    Gemv,
    Shared,
    Native,
    /// Same arithmetic as `Native` over a wider output tile.
    NativeN64,
    /// Same arithmetic as `Native` over the widest output tile.
    NativeN128,
    /// The prompt graph's BF16 projection over its established output tile.
    PromptBase,
    /// Same arithmetic as `PromptBase` over a measured `[rows, outputs]` tile.
    PromptM64N128,
    /// Same arithmetic as `PromptBase`, reading each weight tile for more outputs.
    PromptM32N256,
    /// Same arithmetic as `PromptBase`, reading each weight tile for more rows.
    PromptM128N64,
}
impl Choice {
    /// Tensor-core choices share one arithmetic; only their output tile differs.
    pub(crate) const fn native_family(self) -> bool {
        matches!(self, Self::Native | Self::NativeN64 | Self::NativeN128)
    }
    pub(crate) const fn prompt_family(self) -> bool {
        matches!(
            self,
            Self::PromptBase | Self::PromptM64N128 | Self::PromptM32N256 | Self::PromptM128N64
        )
    }
    /// Output tile of a prompt choice.
    const fn prompt_tile(self) -> [usize; 2] {
        match self {
            Self::PromptM64N128 => [PROMPT_M64, PROMPT_N128],
            Self::PromptM32N256 => [PREFILL_LANES, PROMPT_N256],
            Self::PromptM128N64 => [PROMPT_M128, PREFILL_GEMM_TILE_N],
            _ => [PREFILL_LANES, PREFILL_GEMM_TILE_N],
        }
    }
    pub(crate) fn record(
        self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weight: &Matrix<bf16>,
        input: Buffer<'_, f32>,
        output: RowMajor<'_, f32>,
        columns: usize,
        tile: LinearTiling,
    ) -> Result<()> {
        let (tile_rows, tile_columns) = (tile.rows(), tile.columns());
        let kernel = match self {
            Self::Gemv => DenseKernel::Gemv {
                tile_rows,
                tile_columns,
            },
            Self::Shared => DenseKernel::Shared {
                group: SHARED_ROWS,
                tile_rows,
                tile_columns,
            },
            Self::Native => DenseKernel::Native,
            Self::PromptBase | Self::PromptM64N128 | Self::PromptM32N256 | Self::PromptM128N64 => {
                let [rows, outputs] = self.prompt_tile();
                DenseKernel::PromptTile { rows, outputs }
            }
            Self::NativeN64 => DenseKernel::NativeWide {
                rows: NATIVE_TILE_ROWS,
                width: NATIVE_WIDE_64,
            },
            Self::NativeN128 => DenseKernel::NativeWide {
                rows: NATIVE_TILE_ROWS,
                width: NATIVE_WIDE_128,
            },
        };
        contract
            .projection
            .dense(
                scope,
                &DenseRowsPlan {
                    kernel,
                    rows: output.rows,
                    outputs: output.columns,
                    columns,
                },
                output.buffer,
                input,
                buffer(weight)?,
            )
            .map_err(|error| device_error(error.to_string()))
    }
}
/// Only the unmeasured/disabled path retains the previously admitted selection.
/// Automatic choices come from the measured geometry, not this compatibility fallback.
pub(crate) const fn legacy(rows: usize) -> Choice {
    if rows <= CB_DECODE_SLOTS {
        Choice::Gemv
    } else {
        Choice::Native
    }
}
pub(crate) const fn supported(shape: ProjectionShape) -> bool {
    let [m, n, k] = shape;
    m > 0 && n > 0 && n <= MAX_SMALL_OUTPUTS && k >= MIN_SMALL_COLUMNS
}
/// Any geometry the unmeasured path would send to tensor cores is measured the same way, keyed
/// by shape alone. A very wide output at few rows keeps its dedicated vocabulary-head GEMV.
pub(crate) const fn searchable(shape: ProjectionShape) -> bool {
    let [m, n, k] = shape;
    supported(shape)
        || (m > 0 && n > 0 && k > 0 && (m > SMALL_GEMV_MAX_ROWS || n <= k * GEMV_WIDE_OUTPUT_RATIO))
}
/// What runs when nothing was measured. Only the qualified family has a row crossover; every
/// other geometry stays on the tensor-core arithmetic it had before being measured.
pub(crate) const fn baseline(shape: ProjectionShape) -> Choice {
    if supported(shape) {
        legacy(shape[0])
    } else {
        Choice::Native
    }
}
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Key {
    pub native: ResidentGemmKey,
    pub tile: [usize; 2],
    pub baseline: Choice,
}
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Binding {
    weight: usize,
    shape: ProjectionShape,
    tile: [usize; 2],
}
impl Binding {
    pub(crate) fn new(weight: &Matrix<bf16>, shape: ProjectionShape, tile: LinearTiling) -> Self {
        Self {
            weight: weight.identity(),
            shape,
            tile: [tile.rows(), tile.columns()],
        }
    }
}
pub(crate) const fn kind(tile: LinearTiling) -> ProjectionKind {
    ProjectionKind::PoolDense {
        output_tile: tile.rows(),
        reduction_tile: tile.columns(),
    }
}
fn candidates(shape: ProjectionShape) -> impl Iterator<Item = Choice> {
    let qualified = supported(shape);
    [
        Choice::Gemv,
        Choice::Shared,
        Choice::NativeN64,
        Choice::NativeN128,
    ]
    .into_iter()
    .filter(move |choice| *choice != baseline(shape) && (!qualified || !choice.native_family()))
}
/// What a search with this baseline measures.
fn candidates_for(base: Choice, shape: ProjectionShape) -> Vec<Choice> {
    if base.prompt_family() {
        vec![
            Choice::PromptM64N128,
            Choice::PromptM32N256,
            Choice::PromptM128N64,
        ]
    } else {
        candidates(shape).collect()
    }
}
/// A prompt projection is worth a search only where its rows fill the established tile.
pub(crate) const fn prompt_searchable(shape: ProjectionShape) -> bool {
    let [m, n, k] = shape;
    m >= PREFILL_LANES && n > 0 && k > 0
}
/// Measured output tile of a prompt graph's BF16 projection, with the search budget of
/// [`select`].
pub(crate) fn select_prompt(
    device: &CudaDevice,
    weight: &Matrix<bf16>,
    shape: ProjectionShape,
    tile: LinearTiling,
    autotune: bool,
    session: &ResidentTuningSession,
) -> Choice {
    match resolve(
        device,
        weight,
        shape,
        tile,
        autotune,
        session,
        Choice::PromptBase,
    ) {
        Ok(choice) => choice,
        Err(error) => {
            tracing::warn!(target:"infer::tuning",?shape,%error,"prompt dense base fallback");
            Choice::PromptBase
        }
    }
}
pub(crate) fn search_trials(shape: ProjectionShape) -> usize {
    candidates(shape).count() + CONFIRMATIONS
}
pub(crate) fn search_trials_for(base: Choice, shape: ProjectionShape) -> usize {
    candidates_for(base, shape).len() + CONFIRMATIONS
}
fn memo() -> &'static FamilyMemo<Key, Choice> {
    static MEMO: FamilyMemo<Key, Choice> = FamilyMemo::new("pooled dense cache poisoned");
    &MEMO
}
struct Proof {
    weight: Watch,
    accepted: bool,
}
type Proofs = Mutex<BTreeMap<(Key, usize), Proof>>;
fn proofs() -> &'static Proofs {
    static PROOFS: OnceLock<Proofs> = OnceLock::new();
    PROOFS.get_or_init(|| Mutex::new(BTreeMap::new()))
}
fn verified(
    device: &CudaDevice,
    weight: &Matrix<bf16>,
    key: &Key,
    choice: Choice,
) -> Result<Choice> {
    // The row GEMV is the canonical private arithmetic; Native is only the admitted legacy path.
    if choice != Choice::Shared {
        return Ok(choice);
    }
    let binding = (key.clone(), weight.identity());
    let accepted = proofs()
        .lock()
        .map_err(|_| Error::invariant("pooled dense proof cache poisoned"))?
        .get(&binding)
        .filter(|p| p.weight.watches(weight.allocation()))
        .map(|p| p.accepted);
    if let Some(accepted) = accepted {
        return Ok(if accepted { choice } else { key.baseline });
    }
    let shape = key.native.shape.dims();
    let tile = capture::tile(key)?;
    let reference = Captured::new(device, weight, shape, tile, Choice::Gemv)?;
    let candidate = Captured::new(device, weight, shape, tile, choice)?;
    reference.run(device)?;
    candidate.run(device)?;
    let accepted = verify(&candidate.output(device)?, &reference.output(device)?).is_ok();
    if !accepted {
        tracing::warn!(target:"infer::tuning",?shape,?choice,
            "pooled dense cached choice rejected by complete real-weight proof");
    }
    let mut proofs = proofs()
        .lock()
        .map_err(|_| Error::invariant("pooled dense proof cache poisoned"))?;
    proofs.retain(|_, proof| proof.weight.is_live());
    proofs.insert(
        binding,
        Proof {
            weight: weight.watch(),
            accepted,
        },
    );
    drop(proofs);
    Ok(if accepted { choice } else { key.baseline })
}
pub(crate) fn select(
    device: &CudaDevice,
    weight: &Matrix<bf16>,
    shape: ProjectionShape,
    tile: LinearTiling,
    autotune: bool,
    session: &ResidentTuningSession,
) -> Choice {
    match resolve(
        device,
        weight,
        shape,
        tile,
        autotune,
        session,
        baseline(shape),
    ) {
        Ok(choice) => choice,
        Err(error) => {
            tracing::warn!(target:"infer::tuning",?shape,%error,"pooled dense legacy fallback");
            baseline(shape)
        }
    }
}
const fn pool_dense_scenario(shape: ProjectionShape, prompt: bool) -> CellScenario {
    let phase = if prompt {
        Phase::Prefill
    } else {
        Phase::Decode
    };
    CellScenario::new(CellFamily::PROJECTION, phase, NumericProfile::BF16).with_projection(
        ProjectionGeometry {
            rows: shape[0],
            outputs: shape[1],
            columns: shape[2],
        },
    )
}

const fn choice_cell_for(choice: Choice, shape: ProjectionShape) -> &'static KernelCell {
    if matches!(choice, Choice::Gemv)
        && shape[0] == 1
        && shape[2].is_multiple_of(DENSE_GEMV_COLUMNS)
    {
        &PROJECTION_BF16_GEMV
    } else {
        &PROJECTION_BF16_MMA
    }
}

struct PoolDenseFamily<'a> {
    device: &'a CudaDevice,
    weight: &'a Matrix<bf16>,
    shape: ProjectionShape,
    baseline: Choice,
    session: &'a ResidentTuningSession,
}

impl TunableFamily for PoolDenseFamily<'_> {
    type Key = Key;
    type Choice = Choice;

    fn family_name(&self) -> &'static str {
        FAMILY
    }

    fn catalog_scenario(&self, key: &Self::Key) -> Option<CellScenario> {
        Some(pool_dense_scenario(
            key.native.shape.dims(),
            key.baseline.prompt_family(),
        ))
    }

    fn choice_cell(&self, choice: Self::Choice) -> Option<&'static KernelCell> {
        Some(choice_cell_for(choice, self.shape))
    }

    fn artifact_digest(&self, key: &Self::Key, _choice: Self::Choice) -> Option<String> {
        Some(key.native.kernels.clone())
    }

    fn is_persistable(&self, key: &Self::Key) -> bool {
        key.native.is_persistable()
    }

    fn hardware_default(&self, _hw: &HardwareContext) -> Self::Choice {
        self.baseline
    }

    fn validate_record(&self, record: &Record<Self::Key, Self::Choice>) -> bool {
        record.valid()
    }

    fn permits_search(&self) -> bool {
        true
    }

    fn measure(
        &mut self,
        hw: &HardwareContext,
        key: Self::Key,
    ) -> Result<Option<Record<Self::Key, Self::Choice>>> {
        let scenario = pool_dense_scenario(key.native.shape.dims(), key.baseline.prompt_family());
        let eligible = shared_catalog()
            .map_or_default(|catalog| catalog.eligible(&scenario, &hw.cell_target()));
        if eligible.is_empty() {
            return Ok(None);
        }
        tune(self.device, self.weight, key, self.session)
    }
}

fn resolve(
    device: &CudaDevice,
    weight: &Matrix<bf16>,
    shape: ProjectionShape,
    tile: LinearTiling,
    autotune: bool,
    session: &ResidentTuningSession,
    base: Choice,
) -> Result<Choice> {
    let covered = if base.prompt_family() {
        prompt_searchable(shape)
    } else {
        searchable(shape)
    };
    if !covered {
        return Err(Error::invalid("unsupported pooled dense geometry"));
    }
    let hw = HardwareContext::for_device(device)?;
    let key = key(device, shape, tile, base)?;
    let mut family = PoolDenseFamily {
        device,
        weight,
        shape,
        baseline: key.baseline,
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
    let choice = verified(device, weight, &key, outcome.choice)?;
    session.complete_projection(kind(tile), shape)?;
    tracing::debug!(target:"infer::tuning",?shape,?choice,source=?outcome.source,"pooled dense choice");
    Ok(choice)
}
struct Search<'a> {
    device: &'a CudaDevice,
    weight: &'a Matrix<bf16>,
    key: &'a Key,
    tile: LinearTiling,
    baseline: &'a Captured,
    legacy_expected: &'a [f32],
    private_expected: &'a [f32],
}
impl Search<'_> {
    fn trial(&self, choice: Choice, order: MeasurementOrder) -> Result<Trial> {
        let shape = self.key.native.shape.dims();
        let candidate = Captured::new(self.device, self.weight, shape, self.tile, choice)?;
        candidate.run(self.device)?;
        let expected = if choice.native_family() || choice.prompt_family() {
            self.legacy_expected
        } else {
            self.private_expected
        };
        verify(&candidate.output(self.device)?, expected)?;
        let trial = measure_cold_warm(
            self.device,
            &self.baseline.graph,
            &candidate.graph,
            choice,
            order,
        )?;
        verify(&candidate.output(self.device)?, expected)?;
        self.check_baseline()?;
        Ok(trial)
    }
    fn check_baseline(&self) -> Result<()> {
        self.baseline.run(self.device)?;
        verify(&self.baseline.output(self.device)?, self.legacy_expected)
    }
}
pub(super) fn tune(
    device: &CudaDevice,
    weight: &Matrix<bf16>,
    key: Key,
    session: &ResidentTuningSession,
) -> Result<Option<Entry>> {
    let shape = key.native.shape.dims();
    let tile = capture::tile(&key)?;
    session.plan_projection(kind(tile), shape, search_trials_for(key.baseline, shape))?;
    let _search = session.projection_search()?;
    if !session.permits_search() {
        return Ok(None);
    }
    require_release_jit("pooled dense")?;
    let baseline = Captured::new(device, weight, shape, tile, key.baseline)?;
    baseline.run(device)?;
    let legacy_expected = baseline.output(device)?;
    // Every prompt candidate must reproduce its base; only pool geometries compare to private.
    let private_expected = if key.baseline.prompt_family() {
        Vec::new()
    } else {
        let reference = Captured::new(device, weight, shape, tile, Choice::Gemv)?;
        reference.run(device)?;
        reference.output(device)?
    };
    let search = Search {
        device,
        weight,
        key: &key,
        tile,
        baseline: &baseline,
        legacy_expected: &legacy_expected,
        private_expected: &private_expected,
    };
    let Some(evidence) = search::run(
        &protocol(&key),
        || session.permits_search(),
        |choice, order| search.trial(choice, order),
        |choice, error| {
            tracing::warn!(target:"infer::tuning",?shape,?choice,%error,
                "pooled dense candidate rejected; baseline rechecked");
            search.check_baseline()
        },
    )?
    else {
        return Ok(None);
    };
    let entry = Record { key, evidence };
    if !entry.valid() {
        return Err(Error::invariant("invalid pooled dense confirmation"));
    }
    Ok(Some(entry))
}

#[cfg(test)]
std::thread_local! {
    static PRIVATE_REFERENCE: Cell<bool> = const { Cell::new(false) };
}
#[cfg(test)]
pub(crate) fn recorded_choice(choice: Choice) -> Choice {
    if PRIVATE_REFERENCE.get() {
        Choice::Gemv
    } else {
        choice
    }
}
#[cfg(test)]
pub(crate) fn with_private_reference<T>(run: impl FnOnce() -> T) -> T {
    let _restore = DropGuard::new(PRIVATE_REFERENCE.replace(true), |prev| {
        PRIVATE_REFERENCE.set(prev);
    });
    run()
}

#[cfg(test)]
mod tests;
