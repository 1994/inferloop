//! Hardware-scoped FP8 channel GEMM tuning on immutable loaded weights.
//! Every candidate uses the original quantizer and passes full-output finite/relative-L2 gates.

use super::projection_budget::{GEMM_RANK, ProjectionKind};
use super::resident_gemm::{MeasurementOrder, PairedTimes, ResidentTuningSession};
use super::search::{self, Protocol, Record};
use super::{MAX_REPS, MIN_REPS, REP_MS, WARMUP_MS};
use crate::constants::AUX_KERNEL_TILE;
use crate::constants::{PREFILL_LANES, WIDE_PREFILL_LANES};
pub use crate::device::vendor_fp8::{AlgorithmConfig, LibraryIdentity};
use crate::kernel_source::identity;
use crate::kernel_source::jit::JitOptions;
use crate::kernel_source::runtime::Timing;
use crate::kernel_source::runtime::f8e4m3fn;
use crate::kernel_source::runtime::{Allocation, Graph, Watch};
use crate::resident::tensor_buffer as buffer;
use crate::tuning::preparation::driver_build;
use crate::tuning::resident_gemm::prompt_tile_rows;
use crate::tuning::tiles::{
    COLUMN_TILES, QUANT_GEMM_TILE, ROW_TILES, derived_tile, feasible_column_tiles,
    feasible_row_tiles,
};
use crate::{
    device::vendor_fp8::Gemm,
    device::{CudaDevice, device_error, vendor_fp8},
    mlp::{Matrix, ProjectionWeight},
};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    Buffer, Fp8, Fp8QuantKind, Fp8QuantPlan, GemmLoop, GemmPlan, Kernels, Recording, WeightRef,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
#[cfg(test)]
use std::env::var;
use std::env::var_os;
use std::fmt::Display;
use std::{
    collections::BTreeMap,
    sync::{Mutex, OnceLock},
    time::{Duration, Instant},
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
const JIT_OPT_LEVEL: u8 = 3;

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
    pub(crate) const fn derived(rows: usize, outputs: usize, multiprocessors: u32) -> Self {
        let [tile_m, tile_n] = derived_tile(rows, outputs, multiprocessors);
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
    fn valid(self) -> bool {
        match self {
            Self::Native(config) => config.valid(),
            Self::Lt(config) => config.id >= 0 && config.split_k >= 0,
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
        // Prompt-width rows decode both operands to BF16 and reduce on tensor cores; verify
        // lanes and backends without the MMA kernel keep the scalar tiled kernel.
        if rows < PREFILL_LANES {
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
    pub hardware: String,
    pub driver_api: u32,
    pub driver_build: Option<String>,
    pub kernel_fingerprint: String,
    pub library: Option<LibraryIdentity>,
    pub contract: String,
    /// Explicit numerical-profile opt-in; Lt does not promise the native K accumulation order.
    #[serde(default)]
    pub vendor_candidates: bool,
    pub m: usize,
    pub n: usize,
    pub k: usize,
}
impl Key {
    fn persistent(&self) -> bool {
        self.driver_build
            .as_ref()
            .is_some_and(|build| !build.is_empty())
            && !self.kernel_fingerprint.is_empty()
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
            baseline: Choice::baseline(key.m),
            candidates: native_candidates(key.m, key.n).chain(library).collect(),
        };
        !key.kernel_fingerprint.is_empty()
            && key.contract == CONTRACT
            && evidence.valid(&protocol, |choice| {
                choice.valid() && (!matches!(choice, Choice::Lt(_)) || key.vendor_candidates)
            })
    }
}

/// A record from the family's own former table section, in the shared form: arm orders were a
/// `reverse` flag, and complete verification was a finite flag plus a fixture count.
pub(super) fn legacy(mut stored: Value) -> Value {
    let Some(record) = stored.as_object_mut() else {
        return stored;
    };
    let fixtures = record
        .remove("fixtures")
        .and_then(|fixtures| fixtures.as_u64());
    if let Some(finite) = record.remove("finite_bitwise") {
        let complete = finite.as_bool() == Some(true)
            && fixtures.and_then(|fixtures| usize::try_from(fixtures).ok()) == Some(FIXTURES);
        record.insert("exact_candidates_verified".into(), Value::Bool(complete));
    }
    let trials = record
        .get_mut("trials")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten();
    for trial in trials {
        legacy_order(trial);
    }
    if let Some(confirmation) = record.get_mut("confirmation") {
        legacy_order(confirmation);
    }
    stored
}

fn legacy_order(trial: &mut Value) {
    let Some(trial) = trial.as_object_mut() else {
        return;
    };
    if let Some(reverse) = trial.remove("reverse") {
        let order = if reverse.as_bool() == Some(true) {
            MeasurementOrder::CandidateFirst
        } else {
            MeasurementOrder::BaselineFirst
        };
        if let Ok(order) = serde_json::to_value(order) {
            trial.insert("order".into(), order);
        }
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
    use crate::kernel_source::jit as compiler;
    static IDENTITIES: OnceLock<Identities> = OnceLock::new();
    let environment = format!(
        "{}:{}:{:?}:{:?}:{:?}:{:?}",
        device.profile()?.architecture,
        compiler::compiler(),
        compiler::bytecode_override(),
        JitOptions::default(),
        var_os("CUTILE_DISABLE_CHECK_HOISTING"),
        var_os("CUTILE_FORCE_DEVICE_CHECKS")
    );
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
type Memo = Mutex<BTreeMap<Key, Choice>>;
fn memo() -> &'static Memo {
    static MEMO: OnceLock<Memo> = OnceLock::new();
    MEMO.get_or_init(|| Mutex::new(BTreeMap::new()))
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
    Ok((0..length)
        .map(|i| {
            if m > 1 && i < k {
                return 0.0;
            }
            let base =
                (f32::from(u16::try_from((i % PERIOD) * STRIDE % PERIOD).unwrap_or_default())
                    - CENTER)
                    / DIVISOR;
            let exponent = i32::try_from(i % EXPONENT_PERIOD).unwrap_or_default() - EXPONENT_OFFSET;
            match fixture {
                0 => base,
                1 => {
                    if i % STRIDE == 0 {
                        base
                    } else {
                        0.0
                    }
                }
                2 => {
                    if i % 2 == 0 {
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
        })
        .collect())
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
fn measure(
    device: &CudaDevice,
    baseline: &Captured,
    candidate: &Captured,
    clear_l2: bool,
    reverse: bool,
) -> Result<PairedTimes> {
    let options = Timing {
        warmup: Duration::from_millis(WARMUP_MS),
        rep: Duration::from_millis(REP_MS),
        min_reps: MIN_REPS,
        max_reps: MAX_REPS,
        clear_l2,
    };
    let run = |capture: &Captured| device.tile().sync(capture.graph.launch());
    // Confirmation flips both warm and cold execution order, then maps samples back to their roles.
    let (first, second) = if reverse {
        (candidate, baseline)
    } else {
        (baseline, candidate)
    };
    let (first, second) = device
        .tile()
        .time_paired(&options, || run(first), || run(second))
        .map_err(device_error)?;
    let (a, b) = if reverse {
        (second, first)
    } else {
        (first, second)
    };

    Ok(PairedTimes {
        baseline_ms: a.times_ms().to_vec(),
        candidate_ms: b.times_ms().to_vec(),
        baseline_median_ms: a.median_ms(),
        candidate_median_ms: b.median_ms(),
        speedup: a.median_ms() / b.median_ms(),
    })
}
fn trial(
    device: &CudaDevice,
    baseline: &Captured,
    candidate: &Captured,
    choice: Choice,
    order: MeasurementOrder,
) -> Result<Trial> {
    let reverse = order == MeasurementOrder::CandidateFirst;
    let measured = Trial {
        choice,
        order,
        cold: measure(device, baseline, candidate, true, reverse)?,
        warm: measure(device, baseline, candidate, false, reverse)?,
    };
    if !measured.valid() {
        return Err(Error::invalid("FP8 paired timing samples"));
    }
    Ok(measured)
}
pub(super) fn cached_gate(
    device: &CudaDevice,
    support: &mut vendor_fp8::Support,
    weight: &ProjectionWeight,
    key: &Key,
    choice: Choice,
) -> Result<Choice> {
    let baseline = Choice::baseline(key.m);
    if choice == baseline {
        return Ok(baseline);
    }
    // A new Support still has to restore descriptors before any capture, even with a live proof.
    let shape = [key.m, key.n, key.k];
    if let Some(accepted) = remembered(weight, key, choice)? {
        if !accepted {
            return Ok(baseline);
        }
        if let Choice::Lt(config) = choice {
            let ProjectionWeight::Fp8(w, _) = weight else {
                return Err(Error::invalid("FP8 cached channel weight"));
            };
            let runtime = device.runtime();
            let q = runtime.zeros::<f8e4m3fn>(key.m * key.k)?;
            let out = runtime.zeros::<f32>(key.m * key.n)?;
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
    // Both numerical fixtures must be finite even when every non-baseline candidate is rejected.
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
fn candidates(
    support: &mut vendor_fp8::Support,
    weight: &ProjectionWeight,
    shape: [usize; GEMM_RANK],
    base: &Captured,
    session: &ResidentTuningSession,
    vendor_candidates: bool,
) -> Option<Vec<Choice>> {
    let mut choices = Vec::new();
    for &tile_m in feasible_row_tiles(shape[0]) {
        for &tile_n in feasible_column_tiles(shape[1]) {
            choices.push(Choice::Native(NativeConfig { tile_m, tile_n }));
        }
    }
    if vendor_candidates && let ProjectionWeight::Fp8(w, _) = weight {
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
    let shape = [key.m, key.n, key.k];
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
        let measured = trial(device, base, &candidate, choice, order)?;
        bitwise(&device.runtime().read(&candidate.output)?, expected)?;
        Ok(measured)
    })();
    if measured.is_err() {
        remember(weight, key, choice, false)?;
    }
    measured
}

pub(super) fn tune(
    device: &CudaDevice,
    support: &mut vendor_fp8::Support,
    weight: &ProjectionWeight,
    key: Key,
    session: &ResidentTuningSession,
) -> Result<Option<Entry>> {
    let shape = [key.m, key.n, key.k];
    session.plan_projection(ProjectionKind::Fp8, shape, search_trials(shape))?;
    let _search = session.projection_search()?;
    if !permits(session, shape) {
        return Ok(None);
    }
    let compile = JitOptions::default();
    if cfg!(debug_assertions)
        || compile.device_debug()
        || compile
            .opt_level()
            .is_some_and(|level| level != JIT_OPT_LEVEL)
    {
        return Err(Error::invalid("FP8 tuning requires release/CUDA JIT O3"));
    }
    let baseline = Choice::baseline(key.m);
    let base = Captured::new(device, support, weight, shape, baseline, 0)?;
    base.run(device)?;
    let expected = device.runtime().read(&base.output)?;
    bitwise(&expected, &expected)?;
    if !finite_baseline_fixtures(device, support, weight, shape, session)? {
        return Ok(None);
    }
    let Some(choices) = candidates(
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
    let baseline = Choice::baseline(shape[0]);
    let kernel_fingerprint = fingerprint(device, shape)?;
    let key = Key {
        hardware: serde_json::to_string(device.profile()?).map_err(device_error)?,
        driver_api: CudaDevice::driver_version()?,
        driver_build: driver_build(),
        kernel_fingerprint,
        library: support.library_identity(),
        contract: CONTRACT.into(),
        vendor_candidates: vendor_autotune_enabled(),
        m: shape[0],
        n: shape[1],
        k: shape[2],
    };
    let remembered = memo()
        .lock()
        .map_err(|_| Error::invariant("FP8 tuning cache poisoned"))?
        .get(&key)
        .copied();
    if let Some(choice) = remembered {
        let choice = cached_gate(device, support, weight, &key, choice)?;
        session.complete_projection(ProjectionKind::Fp8, shape)?;
        return Ok(choice);
    }
    let path = super::table_path();
    let table = if key.persistent() {
        super::resolve_table(path.as_deref())?
    } else {
        None
    };
    let cached = table
        .as_ref()
        .and_then(|table| search::lookup::<Key, Choice>(table, FAMILY, &key, |_| true));
    let choice = if let Some(entry) = cached {
        if !entry.valid() {
            return Err(Error::invalid("FP8 invalid persistent evidence"));
        }
        let selected = entry.evidence.selected;
        tracing::debug!(target:"infer::tuning",?key,?selected,source="table-cache","FP8 GEMM choice");
        selected
    } else {
        if !autotune {
            let derived = Choice::Native(NativeConfig::derived(
                shape[0],
                shape[1],
                device.profile()?.multiprocessors,
            ));
            return Ok(derived);
        }
        let Some(entry) = tune(device, support, weight, key.clone(), session)? else {
            return Ok(baseline);
        };
        let cached = key.persistent() && search::store(path.as_deref(), FAMILY, &entry);
        let evidence = &entry.evidence;
        tracing::debug!(target:"infer::tuning",?key,selected=?evidence.selected,cached,
            cold_speedup=evidence.confirmation.cold.speedup,warm_speedup=evidence.confirmation.warm.speedup,
            source="measured","FP8 quantization-inclusive paired A/B GEMM choice");
        tracing::debug!(target:"infer::tuning",evidence=%serde_json::to_string(&entry).map_err(device_error)?,"FP8 GEMM tuning evidence");
        evidence.selected
    };
    memo()
        .lock()
        .map_err(|_| Error::invariant("FP8 tuning cache poisoned"))?
        .insert(key.clone(), choice);
    let choice = cached_gate(device, support, weight, &key, choice)?;
    session.complete_projection(ProjectionKind::Fp8, shape)?;
    Ok(choice)
}
/// Lt's reduction order lacks a full model qualification. Only internal tests may search it;
/// production automatically tunes the qualified native geometry candidates.
#[cfg(not(test))]
pub(crate) const fn vendor_autotune_enabled() -> bool {
    false
}
#[cfg(test)]
pub(crate) fn vendor_autotune_enabled() -> bool {
    var("INFER_CUDA_FP8_LT_AUTOTUNE").is_ok_and(|value| value == "1" || value == "true")
}

/// Default prompt projection algorithm queried from the installed library for this device.
/// The vendor heuristic warms zero-workspace candidates before graph capture.
pub(crate) fn prefill_choice(
    device: &CudaDevice,
    support: &mut vendor_fp8::Support,
    input: Buffer<'_, Fp8>,
    weight: &Matrix<f8e4m3fn>,
    shape: [usize; GEMM_RANK],
) -> Result<Option<Choice>> {
    let [rows, outputs, _] = shape;
    if rows < WIDE_PREFILL_LANES {
        return Ok(None);
    }
    let out = device.runtime().zeros::<f32>(rows * outputs)?;
    let gemm = Gemm {
        input,
        weight: buffer(weight).map_err(device_error)?,
        output: buffer(&out).map_err(device_error)?,
        extents: shape,
    };
    let configs = support.prepare_candidates(gemm).map_err(device_error)?;
    let choice = configs.first().copied().map(Choice::Lt);
    tracing::debug!(target: "infer::tuning", ?shape, ?choice, "FP8 prefill cuBLASLt default");
    Ok(choice)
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
