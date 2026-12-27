//! Hardware-scoped FP8 channel GEMM tuning on immutable loaded weights.
//! Every candidate uses the original quantizer and passes full-output finite/relative-L2 gates.

use super::engine::{FamilyMemo, ResolutionSource, TunableFamily, TuningEngine};
use super::hardware::HardwareContext;
use super::measure::{measure_cold_warm, require_release_jit};
use super::projection_budget::{GEMM_RANK, ProjectionKind};
use super::resident_gemm::{MeasurementOrder, ResidentGemmKey, ResidentTuningSession};
use super::search::{self, Protocol, Record};
use crate::buffers::buffer;
use crate::constants::{AUX_KERNEL_TILE, FP8_MMA_MIN_ROWS};
use crate::device::vendor_fp8::ShapeDefault;
pub use crate::device::vendor_fp8::{AlgorithmConfig, LibraryIdentity};
use crate::kernel_source::identity;
use crate::kernel_source::runtime::f8e4m3fn;
use crate::kernel_source::runtime::{Allocation, Graph, Watch};
use crate::launch::attention_mma::catalog::shared_catalog;
use crate::tuning::jit_identity::JitIdentity;
use crate::tuning::resident_gemm::prompt_tile_rows;
use crate::tuning::tiles::{
    COLUMN_TILES, QUANT_GEMM_TILE, ROW_TILES, derived_tile_for_hardware, feasible_column_tiles,
    feasible_row_tiles, rank_tiles_for_hardware,
};
use crate::{
    device::vendor_fp8::{self, Gemm},
    device::{CudaDevice, device_error},
    mlp::{Matrix, ProjectionWeight},
};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::{
    PROJECTION_FP8_CHANNEL_CUBLASLT, PROJECTION_FP8_CHANNEL_MMA,
};
use infer_cuda_kernels::contract::{
    Bf16, Buffer, Fp8, Fp8QuantKind, Fp8QuantPlan, GemmLoop, GemmPlan, Kernels, Recording,
    WeightRef,
};
use infer_ir::kernel_catalog::{
    CellFamily, CellScenario, KernelCell, NumericProfile, Phase, ProjectionGeometry,
};
use serde::{Deserialize, Serialize};
#[cfg(test)]
use std::env::var;
use std::fmt::Display;
use std::{
    collections::BTreeMap,
    sync::{Mutex, OnceLock},
    time::Instant,
};

pub(crate) mod probe_inputs;

pub(super) const CONTRACT: &str = "fp8-channel-relative-l2-v3:row-pad-pow2:maxabs/448:floor1e-12:clip448:e4m3-rne:mma-k128-f32:lt-scalar32f-scales1:fastaccum0:col-tn:raw*xs*ws:rn-ftz0:align256:workspace32m:four-fixtures:native-or-verified-lt-relative-l2-1e-3:search-ab-confirm-ba:tile-m128";
/// Each non-dominated native tile can need AB and BA trials; native has one BA fallback.
pub(crate) const fn search_trials(shape: [usize; GEMM_RANK]) -> usize {
    let native = feasible_row_tiles(shape[0]).len() * feasible_column_tiles(shape[1]).len();
    let trials = (native * 2).saturating_sub(1);
    if trials == 0 { 1 } else { trials }
}
const PERIOD: usize = 131;
const STRIDE: usize = 17;
const CENTER: f32 = 65.0;
const DIVISOR: f32 = 37.0;
pub(super) const FIXTURES: usize = 4;
pub(super) const FIXTURE_RANDOM: usize = 3;
const RANDOM_MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;
const RANDOM_SEED: u64 = 0xd1b5_4a32_d192_ed03;
const RANDOM_SHIFT: u32 = 29;
const EXPONENT_PERIOD: usize = 17;
const EXPONENT_OFFSET: i32 = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct NativeConfig {
    pub tile_m: usize,
    pub tile_n: usize,
}
impl NativeConfig {
    pub(crate) const fn baseline(rows: usize) -> Self {
        Self {
            tile_m: prompt_tile_rows(rows),
            tile_n: QUANT_GEMM_TILE[1],
        }
    }
    pub(crate) fn derived_for_hardware(rows: usize, outputs: usize, hw: &HardwareContext) -> Self {
        let [tile_m, tile_n] = derived_tile_for_hardware(rows, outputs, hw);
        Self { tile_m, tile_n }
    }
    fn valid(self) -> bool {
        ROW_TILES.contains(&self.tile_m) && COLUMN_TILES.contains(&self.tile_n)
    }
    const fn tile(self) -> [usize; 2] {
        [self.tile_m, self.tile_n]
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Choice {
    Native(NativeConfig),
    Lt(AlgorithmConfig),
}
impl Choice {
    pub(crate) const fn baseline(m: usize) -> Self {
        Self::Native(NativeConfig::baseline(m))
    }

    /// Catalog cell backing this FP8 channel projection choice.
    pub(crate) const fn cell(self) -> &'static KernelCell {
        match self {
            Self::Lt(_) => &PROJECTION_FP8_CHANNEL_CUBLASLT,
            Self::Native(_) => &PROJECTION_FP8_CHANNEL_MMA,
        }
    }

    fn valid(self) -> bool {
        match self {
            Self::Native(config) => config.valid(),
            Self::Lt(config) => config.id >= 0 && config.split_k >= 0,
        }
    }
    /// Whether [`Self::record_bf16`] would record `gemm`.
    pub(crate) fn can_record_bf16(
        self,
        support: &vendor_fp8::Support,
        gemm: Gemm<'_>,
    ) -> Result<bool> {
        match self {
            Self::Native(_) => Ok(false),
            Self::Lt(config) => support.can_record_config(config, gemm),
        }
    }
    /// Record a library GEMM whose product goes to BF16 `narrowed`, with `gemm.output` as scratch.
    /// False means that this choice is not a library algorithm the shape was prepared for.
    pub(crate) fn record_bf16(
        self,
        recording: &Recording<'_>,
        support: &vendor_fp8::Support,
        gemm: Gemm<'_>,
        scales: [Buffer<'_, f32>; 2],
        narrowed: Buffer<'_, Bf16>,
    ) -> Result<bool> {
        match self {
            Self::Native(_) => Ok(false),
            Self::Lt(config) => {
                support.record_config_bf16(recording, config, gemm, scales, narrowed)
            }
        }
    }
    /// Capture only consumes a verified choice and pre-warmed Lt descriptors. `scales` are the
    /// per-token and per-channel factors.
    pub(crate) fn record(
        self,
        (contract, recording): (&Kernels, &Recording<'_>),
        support: &vendor_fp8::Support,
        gemm: Gemm<'_>,
        scales: [Buffer<'_, f32>; 2],
    ) -> Result<()> {
        let [rows, outputs, columns] = gemm.extents;
        let native = match self {
            Self::Native(config) => config,
            Self::Lt(config) => {
                if support.record_config(recording, config, gemm, scales)? {
                    return Ok(());
                }
                // An arena alias with a different alignment must fall back before any Lt node.
                NativeConfig::baseline(rows)
            }
        };
        let [xs, ws] = scales;
        let plan = GemmPlan {
            main_loop: GemmLoop::Plain,
            rows,
            outputs,
            columns,
            tile: native.tile(),
        };
        let weight = WeightRef::Fp8 {
            weight: gemm.weight,
            scales: ws,
        };
        // Vectorized GEMV covers up to 5 rows; Tensor Core MMA takes over from 6 rows up
        // (block-draft verify `M = 8`, batched decode, and prefill).
        if rows < FP8_MMA_MIN_ROWS {
            return contract
                .projection
                .gemm_fp8(
                    recording,
                    &plan,
                    gemm.output,
                    (gemm.input, xs),
                    weight,
                    None,
                )
                .map_err(fp8_launch);
        }
        match contract.projection.gemm_fp8_mma(
            recording,
            &plan,
            gemm.output,
            (gemm.input, xs),
            weight,
            None,
        ) {
            Ok(()) => Ok(()),
            Err(error) if error.code == infer_core::ErrorCode::Unsupported => contract
                .projection
                .gemm_fp8(
                    recording,
                    &plan,
                    gemm.output,
                    (gemm.input, xs),
                    weight,
                    None,
                )
                .map_err(fp8_launch),
            Err(error) => Err(fp8_launch(error)),
        }
    }
}
fn fp8_launch(error: impl Display) -> Error {
    device_error(error.to_string())
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Key {
    /// The native kernels' scenario, measured under the family's numerical contract.
    pub native: ResidentGemmKey,
    pub library: Option<LibraryIdentity>,
    /// Explicit numerical-profile opt-in; Lt does not promise the native K accumulation order.
    #[serde(default)]
    pub vendor_candidates: bool,
}
impl Key {
    fn persistent(&self) -> bool {
        self.native.is_persistable()
            && !self.native.kernels.is_empty()
            && (!self.vendor_candidates || self.library.is_some())
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct WeightKey {
    codes: usize,
    scales: usize,
}
impl WeightKey {
    pub(crate) fn new(weight: &ProjectionWeight) -> Result<Self> {
        let ProjectionWeight::Fp8(codes, scales) = weight else {
            return Err(Error::invalid("FP8 channel tuning weight"));
        };
        Ok(Self {
            codes: codes.identity(),
            scales: scales.identity(),
        })
    }
}
/// The family's records in the shared table section.
pub const FAMILY: &str = "fp8_gemm";
pub type Trial = search::Trial<Choice>;
pub type Entry = Record<Key, Choice>;

/// The non-dominated native tiles searched for `(rows, outputs)`, in search order, without the baseline.
fn native_candidates(rows: usize, outputs: usize) -> impl Iterator<Item = Choice> {
    let baseline = Choice::baseline(rows);
    feasible_row_tiles(rows)
        .iter()
        .copied()
        .flat_map(move |tile_m| {
            feasible_column_tiles(outputs)
                .iter()
                .copied()
                .map(move |tile_n| Choice::Native(NativeConfig { tile_m, tile_n }))
        })
        .filter(move |choice| *choice != baseline)
}

impl Entry {
    /// Complete evidence under this contract. Library candidates come from the installed
    /// library at search time, so the record's own list of them is what coverage checks.
    fn valid(&self) -> bool {
        let key = &self.key;
        let evidence = &self.evidence;
        let library = evidence
            .trials
            .iter()
            .map(|trial| trial.choice)
            .chain(
                evidence
                    .rejected
                    .iter()
                    .flatten()
                    .map(|(choice, _)| *choice),
            )
            .filter(|choice| matches!(choice, Choice::Lt(_)));
        let protocol = Protocol {
            baseline: Choice::baseline(key.native.shape.m),
            candidates: native_candidates(key.native.shape.m, key.native.shape.n)
                .chain(library)
                .collect(),
        };
        key.native.current(CONTRACT)
            && evidence.valid(&protocol, |choice| {
                choice.valid() && (!matches!(choice, Choice::Lt(_)) || key.vendor_candidates)
            })
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ProofKey {
    geometry: Key,
    weight: WeightKey,
    choice: Choice,
}
struct Proof {
    codes: Watch,
    scales: Watch,
    accepted: bool,
}
type Proofs = Mutex<BTreeMap<ProofKey, Proof>>;
fn proofs() -> &'static Proofs {
    static PROOFS: OnceLock<Proofs> = OnceLock::new();
    PROOFS.get_or_init(|| Mutex::new(BTreeMap::new()))
}
pub(super) fn remembered(
    weight: &ProjectionWeight,
    key: &Key,
    choice: Choice,
) -> Result<Option<bool>> {
    let ProjectionWeight::Fp8(codes, scales) = weight else {
        return Err(Error::invalid("FP8 channel proof weight"));
    };
    let proof_key = ProofKey {
        geometry: key.clone(),
        weight: WeightKey::new(weight)?,
        choice,
    };
    let cache = proofs()
        .lock()
        .map_err(|_| Error::invariant("FP8 proof cache poisoned"))?;
    Ok(cache
        .get(&proof_key)
        .filter(|proof| proof.codes.watches(codes.allocation()) && proof.scales.watches(scales))
        .map(|proof| proof.accepted))
}
fn remember(weight: &ProjectionWeight, key: &Key, choice: Choice, accepted: bool) -> Result<()> {
    let ProjectionWeight::Fp8(codes, scales) = weight else {
        return Err(Error::invalid("FP8 channel proof weight"));
    };
    let mut cache = proofs()
        .lock()
        .map_err(|_| Error::invariant("FP8 proof cache poisoned"))?;
    cache.retain(|_, proof| proof.codes.is_live() && proof.scales.is_live());
    cache.insert(
        ProofKey {
            geometry: key.clone(),
            weight: WeightKey::new(weight)?,
            choice,
        },
        Proof {
            codes: codes.watch(),
            scales: scales.watch(),
            accepted,
        },
    );
    drop(cache);
    Ok(())
}
fn permits(session: &ResidentTuningSession, shape: [usize; GEMM_RANK]) -> bool {
    if session.permits_search() {
        true
    } else {
        tracing::warn!(target:"infer::tuning", ?shape, "FP8 model tuning budget exhausted: unmeasured choice stays native");
        false
    }
}
type Identities = Mutex<BTreeMap<(String, [usize; GEMM_RANK]), String>>;
fn fingerprint(device: &CudaDevice, shape: [usize; GEMM_RANK]) -> Result<String> {
    static IDENTITIES: OnceLock<Identities> = OnceLock::new();
    let environment = JitIdentity::of(device)?.colon_key();
    let cache = IDENTITIES.get_or_init(|| Mutex::new(BTreeMap::new()));
    let remembered = cache
        .lock()
        .map_err(|_| Error::invariant("FP8 identity cache poisoned"))?
        .get(&(environment.clone(), shape))
        .cloned();
    if let Some(value) = remembered {
        return Ok(value);
    }
    let ids = identity::fp8_candidates(
        device.tile(),
        shape,
        &ROW_TILES,
        &COLUMN_TILES,
        AUX_KERNEL_TILE,
    )?;
    let value = serde_json::to_string(&ids).map_err(device_error)?;
    cache
        .lock()
        .map_err(|_| Error::invariant("FP8 identity cache poisoned"))?
        .insert((environment, shape), value.clone());
    Ok(value)
}
fn memo() -> &'static FamilyMemo<Key, Choice> {
    static MEMO: FamilyMemo<Key, Choice> = FamilyMemo::new("FP8 tuning cache poisoned");
    &MEMO
}

pub(super) struct Captured {
    graph: Graph,
    output: Allocation<f32>,
    _vendor: Option<vendor_fp8::CaptureOwner>,
    _input: Allocation<f32>,
    codes: Allocation<f8e4m3fn>,
    _xs: Allocation<f32>,
    _weight: ProjectionWeight,
}
pub(super) fn inputs(m: usize, k: usize, fixture: usize) -> Result<Vec<f32>> {
    let length = m
        .checked_mul(k)
        .ok_or_else(|| Error::invalid("FP8 tuning input overflow"))?;
    if fixture >= FIXTURES {
        return Err(Error::invalid("FP8 tuning fixture index"));
    }
    Ok(Vec::from_fn(length, |i| {
        if m > 1 && i < k {
            return 0.0;
        }
        let base = (f32::from(u16::try_from((i % PERIOD) * STRIDE % PERIOD).unwrap_or_default())
            - CENTER)
            / DIVISOR;
        let exponent = i32::try_from(i % EXPONENT_PERIOD).unwrap_or_default() - EXPONENT_OFFSET;
        match fixture {
            0 => base,
            1 => {
                if i.is_multiple_of(STRIDE) {
                    base
                } else {
                    0.0
                }
            }
            2 => {
                if i.is_multiple_of(2) {
                    base.abs() * 2.0_f32.powi(exponent)
                } else {
                    -base.abs() * 2.0_f32.powi(exponent)
                }
            }
            FIXTURE_RANDOM => {
                let random = u64::try_from(i)
                    .unwrap_or_default()
                    .wrapping_mul(RANDOM_MULTIPLIER)
                    .wrapping_add(RANDOM_SEED);
                let random = random ^ (random >> RANDOM_SHIFT);
                let magnitude = (f32::from(
                    u16::try_from(random % u64::try_from(PERIOD).unwrap_or_default())
                        .unwrap_or_default(),
                ) - CENTER)
                    / DIVISOR;
                let exponent =
                    i32::try_from(random % u64::try_from(EXPONENT_PERIOD).unwrap_or_default())
                        .unwrap_or_default()
                        - EXPONENT_OFFSET;
                magnitude * 2.0_f32.powi(exponent)
            }
            _ => 0.0,
        }
    }))
}

impl Captured {
    fn new(
        device: &CudaDevice,
        support: &mut vendor_fp8::Support,
        weight: &ProjectionWeight,
        shape: [usize; GEMM_RANK],
        choice: Choice,
        fixture: usize,
    ) -> Result<Self> {
        let [rows, outputs, columns] = shape;
        weight.validate(outputs, columns)?;
        if rows == 0 || !choice.valid() {
            return Err(Error::invalid("FP8 tuning shape/choice"));
        }
        let ProjectionWeight::Fp8(weight_codes, ws) = weight else {
            return Err(Error::invalid("FP8 tuning channel weight"));
        };
        let input = probe_inputs::upload(device, [rows, columns], fixture, || {
            inputs(rows, columns, fixture)
        })?;
        let runtime = device.runtime();
        let codes = runtime.zeros::<f8e4m3fn>(rows * columns)?;
        let xs = runtime.zeros::<f32>(rows)?;
        let output = runtime.zeros::<f32>(rows * outputs)?;
        let gemm = Gemm {
            input: buffer(&codes).map_err(device_error)?,
            weight: buffer(weight_codes).map_err(device_error)?,
            output: buffer(&output).map_err(device_error)?,
            extents: shape,
        };
        let owner = if let Choice::Lt(config) = choice {
            if !support.prepare_config(gemm, config).map_err(device_error)? {
                return Err(Error::invalid("FP8 Lt algorithm unavailable"));
            }
            Some(
                support
                    .capture_owner(shape, config)
                    .ok_or_else(|| Error::invariant("FP8 Lt capture owner missing"))?,
            )
        } else {
            None
        };
        let contract = device.kernels();
        let graph = device.tile().capture(|scope| {
            contract
                .projection
                .quantize_fp8(
                    scope,
                    &Fp8QuantPlan {
                        kind: Fp8QuantKind::Whole,
                        rows,
                        columns,
                    },
                    buffer(&codes)?,
                    buffer(&xs)?,
                    buffer(&input)?,
                )
                .map_err(fp8_launch)?;
            let recording = scope;
            let scales = [buffer(&xs)?, buffer(ws)?];
            if let Choice::Lt(config) = choice {
                if !support.record_config(recording, config, gemm, scales)? {
                    return Err(device_error(
                        "FP8 Lt candidate did not record its algorithm",
                    ));
                }
                Ok(())
            } else {
                choice.record((&contract, recording), support, gemm, scales)
            }
        })?;
        Ok(Self {
            graph,
            output,
            _vendor: owner,
            _input: input,
            codes,
            _xs: xs,
            _weight: weight.clone(),
        })
    }
    fn run(&self, device: &CudaDevice) -> Result<()> {
        device.tile().sync(self.graph.launch())?;
        Ok(())
    }
}
/// Largest relative L2 one verified Lt candidate may deviate from the scalar prompt GEMM.
///
/// Both arms quantize identically; only the F32 reduction order differs, which is around 1e-6 for
/// a few-thousand-wide row. A layout or scale error is orders of magnitude larger, so this still
/// rejects a wrong kernel while letting an unmeasured vendor algorithm through.
const TOLERANCE: f64 = 1e-3;

pub(super) fn close(actual: &[f32], expected: &[f32]) -> Result<()> {
    if actual.is_empty() || actual.len() != expected.len() {
        return Err(Error::invariant("FP8 candidate output length mismatch"));
    }
    let mut error = 0.0_f64;
    let mut energy = 0.0_f64;
    for (a, b) in actual.iter().zip(expected) {
        if !a.is_finite() || !b.is_finite() {
            return Err(Error::invariant("FP8 candidate output is not finite"));
        }
        error += f64::from(a - b).powi(2);
        energy += f64::from(*b).powi(2);
    }
    let relative = (error / energy.max(f64::MIN_POSITIVE)).sqrt();
    if !relative.is_finite() || relative > TOLERANCE {
        return Err(Error::invariant(format!(
            "FP8 candidate relative L2 {relative} exceeds {TOLERANCE}"
        )));
    }
    Ok(())
}

pub(super) fn bitwise(actual: &[f32], expected: &[f32]) -> Result<()> {
    if actual.is_empty()
        || actual.len() != expected.len()
        || actual
            .iter()
            .zip(expected)
            .any(|(a, b)| !a.is_finite() || !b.is_finite() || a.to_bits() != b.to_bits())
    {
        return Err(Error::invariant(
            "FP8 candidate changed full-output bits or finiteness",
        ));
    }
    Ok(())
}
pub(super) fn verify(
    device: &CudaDevice,
    support: &mut vendor_fp8::Support,
    weight: &ProjectionWeight,
    shape: [usize; GEMM_RANK],
    choice: Choice,
    search: Option<&ResidentTuningSession>,
) -> Result<Option<bool>> {
    for fixture in 0..FIXTURES {
        // Cached choices always finish their current-weight proof. New candidates retain the
        // search allowance, including the numerical checks before their first measurement.
        if search.is_some_and(|session| !permits(session, shape)) {
            return Ok(None);
        }
        let base = Captured::new(
            device,
            support,
            weight,
            shape,
            Choice::baseline(shape[0]),
            fixture,
        )?;
        let candidate = Captured::new(device, support, weight, shape, choice, fixture)?;
        base.run(device)?;
        candidate.run(device)?;
        if let Err(error) = close(
            &device.runtime().read(&candidate.output)?,
            &device.runtime().read(&base.output)?,
        ) {
            tracing::debug!(target:"infer::tuning", ?shape, ?choice, fixture, %error, "FP8 candidate rejected by the relative-L2 gate");
            return Ok(Some(false));
        }
    }
    Ok(Some(true))
}
pub(super) fn cached_gate(
    device: &CudaDevice,
    support: &mut vendor_fp8::Support,
    weight: &ProjectionWeight,
    key: &Key,
    choice: Choice,
) -> Result<Choice> {
    let baseline = Choice::baseline(key.native.shape.m);
    if choice == baseline {
        return Ok(baseline);
    }
    let shape = key.native.shape.dims();
    if let Some(accepted) = remembered(weight, key, choice)? {
        if !accepted {
            return Ok(baseline);
        }
        if let Choice::Lt(config) = choice {
            let ProjectionWeight::Fp8(w, _) = weight else {
                return Err(Error::invalid("FP8 cached channel weight"));
            };
            let runtime = device.runtime();
            let q = runtime.zeros::<f8e4m3fn>(key.native.shape.m * key.native.shape.k)?;
            let out = runtime.zeros::<f32>(key.native.shape.m * key.native.shape.n)?;
            let gemm = Gemm {
                input: buffer(&q).map_err(device_error)?,
                weight: buffer(w).map_err(device_error)?,
                output: buffer(&out).map_err(device_error)?,
                extents: shape,
            };
            if !support.prepare_config(gemm, config).map_err(device_error)? {
                return Ok(baseline);
            }
        }
        return Ok(choice);
    }
    let started = Instant::now();
    let accepted = match verify(device, support, weight, shape, choice, None) {
        Ok(Some(accepted)) => accepted,
        Ok(None) => return Ok(baseline),
        Err(error) => {
            tracing::warn!(target:"infer::tuning",?key,?choice,%error,"FP8 new weight proof failed: native fallback");
            false
        }
    };
    remember(weight, key, choice, accepted)?;
    tracing::debug!(target:"infer::tuning", ?shape, ?choice, accepted,
        elapsed_ms=started.elapsed().as_millis(), "FP8 cached choice weight proof");
    Ok(if accepted { choice } else { baseline })
}
fn finite_baseline_fixtures(
    device: &CudaDevice,
    support: &mut vendor_fp8::Support,
    weight: &ProjectionWeight,
    shape: [usize; GEMM_RANK],
    session: &ResidentTuningSession,
) -> Result<bool> {
    for fixture in 1..FIXTURES {
        if !permits(session, shape) {
            return Ok(false);
        }
        let finite = Captured::new(
            device,
            support,
            weight,
            shape,
            Choice::baseline(shape[0]),
            fixture,
        )?;
        finite.run(device)?;
        let values = device.runtime().read(&finite.output)?;
        bitwise(&values, &values)?;
    }
    Ok(true)
}
fn ranked_native_choices(rows: usize, outputs: usize, hw: &HardwareContext) -> Vec<Choice> {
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
    tile_pairs
        .into_iter()
        .map(|[tile_m, tile_n]| Choice::Native(NativeConfig { tile_m, tile_n }))
        .collect()
}

const fn fp8_channel_scenario(shape: [usize; GEMM_RANK]) -> CellScenario {
    CellScenario::new(
        CellFamily::PROJECTION,
        Phase::Prefill,
        NumericProfile::FP8_CHANNEL,
    )
    .with_projection(ProjectionGeometry {
        rows: shape[0],
        outputs: shape[1],
        columns: shape[2],
    })
}

fn eligible_cells(hw: &HardwareContext, shape: [usize; GEMM_RANK]) -> Vec<&'static KernelCell> {
    let scenario = fp8_channel_scenario(shape);
    shared_catalog().map_or_default(|catalog| catalog.eligible(&scenario, &hw.cell_target()))
}

fn candidates(
    device_hw: &HardwareContext,
    support: &mut vendor_fp8::Support,
    weight: &ProjectionWeight,
    shape: [usize; GEMM_RANK],
    base: &Captured,
    session: &ResidentTuningSession,
    vendor_candidates: bool,
) -> Option<Vec<Choice>> {
    let eligible = eligible_cells(device_hw, shape);
    let lt_eligible = eligible
        .iter()
        .any(|cell| cell.id() == PROJECTION_FP8_CHANNEL_CUBLASLT.id());
    let native_eligible = eligible
        .iter()
        .any(|cell| cell.id() == PROJECTION_FP8_CHANNEL_MMA.id());
    let mut choices = Vec::new();
    let probe_lt = vendor_candidates && lt_eligible;
    if probe_lt && let ProjectionWeight::Fp8(w, _) = weight {
        if permits(session, shape) {
            let gemm = buffer(&base.codes)
                .and_then(|input| {
                    Ok(Gemm {
                        input,
                        weight: buffer(w)?,
                        output: buffer(&base.output)?,
                        extents: shape,
                    })
                })
                .and_then(|gemm| support.prepare_candidates(gemm));
            match gemm {
                Ok(configs) => choices.extend(configs.into_iter().map(Choice::Lt)),
                Err(error) => {
                    tracing::warn!(target:"infer::tuning",?shape,%error,"FP8 Lt candidates unavailable: native candidates remain");
                }
            }
        } else {
            return None;
        }
    }
    if native_eligible {
        choices.extend(ranked_native_choices(shape[0], shape[1], device_hw));
    }
    Some(choices)
}

/// Measure `choice` against the baseline in `order`, failing when it does not reproduce the
/// baseline's bits before and after timing. A search trial first proves every fixture; a
/// confirmation recaptures an already proven choice. A choice that fails is no longer trusted
/// for this weight.
fn paired_trial(
    device: &CudaDevice,
    support: &mut vendor_fp8::Support,
    (weight, key, session): (&ProjectionWeight, &Key, &ResidentTuningSession),
    (base, expected): (&Captured, &[f32]),
    choice: Choice,
    order: MeasurementOrder,
) -> Result<Trial> {
    let shape = key.native.shape.dims();
    if order == MeasurementOrder::BaselineFirst {
        match verify(device, support, weight, shape, choice, Some(session))? {
            Some(true) => remember(weight, key, choice, true)?,
            Some(false) => return Err(Error::invalid("FP8 candidate failed the exact gate")),
            None => return Err(Error::invalid("FP8 search budget exhausted")),
        }
    }
    let measured = (|| {
        let candidate = Captured::new(device, support, weight, shape, choice, 0)?;
        candidate.run(device)?;
        bitwise(&device.runtime().read(&candidate.output)?, expected)?;
        let measured = measure_cold_warm(device, &base.graph, &candidate.graph, choice, order)?;
        bitwise(&device.runtime().read(&candidate.output)?, expected)?;
        Ok(measured)
    })();
    if measured.is_err() {
        remember(weight, key, choice, false)?;
    }
    measured
}

struct Fp8GemmFamily<'a> {
    device: &'a CudaDevice,
    support: &'a mut vendor_fp8::Support,
    weight: &'a ProjectionWeight,
    shape: [usize; GEMM_RANK],
    session: &'a ResidentTuningSession,
}

impl TunableFamily for Fp8GemmFamily<'_> {
    type Key = Key;
    type Choice = Choice;

    fn family_name(&self) -> &'static str {
        FAMILY
    }

    fn catalog_scenario(&self, key: &Self::Key) -> Option<CellScenario> {
        Some(fp8_channel_scenario(key.native.shape.dims()))
    }

    fn choice_cell(&self, choice: Self::Choice) -> Option<&'static KernelCell> {
        Some(choice.cell())
    }

    fn artifact_digest(&self, key: &Self::Key, choice: Self::Choice) -> Option<String> {
        match choice {
            Choice::Native(_) => Some(key.native.kernels.clone()),
            Choice::Lt(_) => Some(format!("{}:{:?}", key.native.kernels, key.library)),
        }
    }

    fn is_persistable(&self, key: &Self::Key) -> bool {
        key.persistent()
    }

    fn hardware_default(&self, hw: &HardwareContext) -> Self::Choice {
        Choice::Native(NativeConfig::derived_for_hardware(
            self.shape[0],
            self.shape[1],
            hw,
        ))
    }

    fn validate_record(&self, record: &Record<Self::Key, Self::Choice>) -> bool {
        record.valid()
    }

    fn reject_invalid_cached(&self) -> bool {
        true
    }

    fn invalid_cache_error(&self) -> &'static str {
        "FP8 invalid persistent evidence"
    }

    fn permits_search(&self) -> bool {
        true
    }

    fn measure(
        &mut self,
        hw: &HardwareContext,
        key: Self::Key,
    ) -> Result<Option<Record<Self::Key, Self::Choice>>> {
        tune_with_hw(
            self.device,
            self.support,
            self.weight,
            key,
            self.session,
            hw,
        )
    }
}

#[cfg(test)]
pub(super) fn tune(
    device: &CudaDevice,
    support: &mut vendor_fp8::Support,
    weight: &ProjectionWeight,
    key: Key,
    session: &ResidentTuningSession,
) -> Result<Option<Entry>> {
    let hw = HardwareContext::for_device(device)?;
    tune_with_hw(device, support, weight, key, session, &hw)
}

fn tune_with_hw(
    device: &CudaDevice,
    support: &mut vendor_fp8::Support,
    weight: &ProjectionWeight,
    key: Key,
    session: &ResidentTuningSession,
    hw: &HardwareContext,
) -> Result<Option<Entry>> {
    let shape = key.native.shape.dims();
    session.plan_projection(ProjectionKind::Fp8, shape, search_trials(shape))?;
    let _search = session.projection_search()?;
    if !permits(session, shape) {
        return Ok(None);
    }
    require_release_jit("FP8")?;
    let baseline = Choice::baseline(key.native.shape.m);
    let base = Captured::new(device, support, weight, shape, baseline, 0)?;
    base.run(device)?;
    let expected = device.runtime().read(&base.output)?;
    bitwise(&expected, &expected)?;
    if !finite_baseline_fixtures(device, support, weight, shape, session)? {
        return Ok(None);
    }
    let Some(choices) = candidates(
        hw,
        support,
        weight,
        shape,
        &base,
        session,
        key.vendor_candidates,
    ) else {
        return Ok(None);
    };
    let candidate_list: Vec<Choice> = choices
        .iter()
        .copied()
        .filter(|choice| *choice != baseline)
        .collect();
    if candidate_list.is_empty() {
        return Ok(None);
    }
    session.plan_projection(ProjectionKind::Fp8, shape, (choices.len() * 2 - 1).max(1))?;
    let protocol = Protocol {
        baseline,
        candidates: candidate_list,
    };
    let Some(evidence) = search::run(
        &protocol,
        || permits(session, shape),
        |choice, order| {
            paired_trial(
                device,
                support,
                (weight, &key, session),
                (&base, &expected),
                choice,
                order,
            )
        },
        |choice, error| {
            tracing::warn!(target:"infer::tuning",?shape,?choice,%error,
                "FP8 candidate rejected; remaining candidates continue");
            Ok(())
        },
    )?
    else {
        return Ok(None);
    };
    let entry = Entry { key, evidence };
    if !entry.valid() {
        return Err(Error::invalid("FP8 invalid confirmation evidence"));
    }
    remember(weight, &entry.key, entry.evidence.selected, true)?;
    Ok(Some(entry))
}

fn resolve(
    device: &CudaDevice,
    support: &mut vendor_fp8::Support,
    weight: &ProjectionWeight,
    shape: [usize; GEMM_RANK],
    autotune: bool,
    session: &ResidentTuningSession,
) -> Result<Choice> {
    let hw = HardwareContext::for_device(device)?;
    let kernel_fingerprint = fingerprint(device, shape)?;
    let key = Key {
        native: ResidentGemmKey::new(&hw, kernel_fingerprint, CONTRACT, shape.into()),
        library: support.library_identity(),
        vendor_candidates: vendor_autotune_enabled(),
    };
    let mut family = Fp8GemmFamily {
        device,
        support,
        weight,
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
    let choice = cached_gate(device, support, weight, &key, outcome.choice)?;
    session.complete_projection(ProjectionKind::Fp8, shape)?;
    Ok(choice)
}
/// Whether the timed search also ranks cuBLASLt algorithms. Production takes the library's own
/// first choice through [`library_choice`] and searches only the native geometries it falls back to.
#[cfg(not(test))]
pub(crate) const fn vendor_autotune_enabled() -> bool {
    false
}
#[cfg(test)]
pub(crate) fn vendor_autotune_enabled() -> bool {
    var("INFER_CUDA_FP8_LT_AUTOTUNE").is_ok_and(|value| value == "1" || value == "true")
}

/// Default algorithm for a tensor-core projection, queried from the installed library for this
/// device. It serves prompt chunks and verification batches alike; narrower batches run the native
/// GEMV. Each shape is warmed once, before graph capture. `None` keeps the native kernels, also
/// when the warmup itself cannot run.
pub(crate) fn library_choice(
    device: &CudaDevice,
    support: &mut vendor_fp8::Support,
    input: Buffer<'_, Fp8>,
    weight: &Matrix<f8e4m3fn>,
    shape: [usize; GEMM_RANK],
) -> Result<Option<Choice>> {
    let hw = HardwareContext::for_device(device)?;
    let lt_eligible = eligible_cells(&hw, shape)
        .iter()
        .any(|cell| cell.id() == PROJECTION_FP8_CHANNEL_CUBLASLT.id());
    if shape[0] < FP8_MMA_MIN_ROWS || !lt_eligible {
        return Ok(None);
    }
    if let Some(known) = support.known_default(shape) {
        return Ok(library_algorithm(known));
    }
    let settled = warm_default(device, support, input, weight, shape).unwrap_or_else(|error| {
        tracing::warn!(target: "infer::tuning", ?shape, %error, "FP8 cuBLASLt warmup failed: native kernels remain");
        ShapeDefault::Native
    });
    support.settle_default(shape, settled);
    tracing::debug!(target: "infer::tuning", ?shape, ?settled, "FP8 cuBLASLt default");
    Ok(library_algorithm(settled))
}

const fn library_algorithm(settled: ShapeDefault) -> Option<Choice> {
    match settled {
        ShapeDefault::Library(config) => Some(Choice::Lt(config)),
        ShapeDefault::Native => None,
    }
}

fn warm_default(
    device: &CudaDevice,
    support: &mut vendor_fp8::Support,
    input: Buffer<'_, Fp8>,
    weight: &Matrix<f8e4m3fn>,
    shape: [usize; GEMM_RANK],
) -> Result<ShapeDefault> {
    let out = device.runtime().zeros::<f32>(shape[0] * shape[1])?;
    let gemm = Gemm {
        input,
        weight: buffer(weight).map_err(device_error)?,
        output: buffer(&out).map_err(device_error)?,
        extents: shape,
    };
    let config = support.prepare_default(gemm).map_err(device_error)?;
    Ok(config.map_or(ShapeDefault::Native, ShapeDefault::Library))
}

/// Resolve every loaded channel weight before its graph capture; failures affect only this weight.
pub(crate) fn select(
    device: &CudaDevice,
    support: &mut vendor_fp8::Support,
    weight: &ProjectionWeight,
    shape: [usize; GEMM_RANK],
    autotune: bool,
    session: &ResidentTuningSession,
) -> Choice {
    match resolve(device, support, weight, shape, autotune, session) {
        Ok(choice) => choice,
        Err(error) => {
            tracing::warn!(target:"infer::tuning",?shape,%error,"FP8 conservative baseline fallback");
            Choice::baseline(shape[0])
        }
    }
}

#[cfg(test)]
mod tests;
