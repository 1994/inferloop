//! Paired graph measurements on legacy scalar/GEMV loaded weights, isolated from model adapters.
use super::measure::{MAX_REPS, MIN_CONFIRM_SPEEDUP, MIN_REPS, REP_MS, WARMUP_MS};
use super::store::{TilingSource, persist};
use crate::benchmark::Trial;
use crate::device::{CudaDevice, DeviceProfile, device_error};
use crate::kernel_source::runtime::{Allocation, Graph, Timing};
use crate::mlp::ProjectionWeight;
use crate::resident::tensor_buffer as buffer;
use crate::strategy::{LinearTiling, default_tiling};
use infer_core::{Error, Result};
use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

/// Search space of graph GEMV tile dimensions.
const TILE_ROW_SEARCH: [usize; 4] = [1, 4, 8, 16];
/// Search space of graph GEMV tile dimensions.
const TILE_COLUMN_SEARCH: [usize; 3] = [128, 256, 512];
/// Relative plus absolute slack between candidate and baseline outputs.
const MATCH_TOLERANCE: f32 = 5e-4;
/// Deterministic sample value bounds: modulo, center and scale.
const SAMPLE_MODULUS: usize = 31;
/// Deterministic sample value bounds: modulo, center and scale.
const SAMPLE_CENTER: i16 = 15;
/// Deterministic sample value bounds: modulo, center and scale.
const SAMPLE_SCALE: f32 = 16.0;

#[derive(Serialize)]
pub struct ProjectionTrial {
    pub key: String,
    pub rows: usize,
    pub columns: usize,
    pub gpu: String,
    pub target: String,
    pub baseline: LinearTiling,
    pub selected: LinearTiling,
    pub trials: Vec<Trial>,
    pub confirmation: Trial,
    pub clear_l2: bool,
}

/// One projection measured during a load, with the confirmed winner.
#[derive(Debug, Clone, Serialize)]
pub struct MeasuredTiling {
    /// `dtype:rowsxcolumns` key of the measured projection.
    pub key: String,
    /// Confirmed winning tile.
    pub tiling: LinearTiling,
    /// Confirmed speedup over the conservative baseline; without a win the baseline is kept.
    pub speedup: f32,
}

/// Automatic tiling decisions from one model load, for reporting rather than control.
#[derive(Debug, Clone, Default, Serialize)]
pub struct TuningReport {
    /// Geometries measured and confirmed on this load.
    pub measured: Vec<MeasuredTiling>,
    /// Geometries whose measurement failed, with the reason; the conservative tile was kept.
    pub fallback: Vec<String>,
    /// Whether at least one measurement reached the machine-local cache for the next load.
    pub cached: bool,
}

/// Stable dtype and geometry key, without model-specific weight names.
///
/// # Errors
/// Rejects invalid projection rank/dimensions.
pub fn projection_key(weight: &ProjectionWeight) -> Result<(String, usize, usize)> {
    let (encoding, packing) = weight.tuning_format();
    let [rows, stored] = weight.shape();
    let columns = stored
        .checked_mul(packing)
        .ok_or_else(|| Error::invalid("projection columns"))?;
    Ok((format!("{encoding}:{rows}x{columns}"), rows, columns))
}

fn key_dtype(key: &str) -> &str {
    key.split(':').next().unwrap_or_default()
}

/// Tune once per dtype/shape, then confirm the winner in a fresh paired trial.
///
/// # Errors
/// Rejects numerical divergence, invalid storage or failed CUDA measurements.
pub fn tune(device: &CudaDevice, weight: &ProjectionWeight) -> Result<ProjectionTrial> {
    let (key, rows, columns) = projection_key(weight)?;
    let baseline = default_tiling()?;
    let base = capture(device, weight, rows, columns, baseline)?;
    device.tile().sync(base.graph.launch())?;
    let expected = device.runtime().read(&base.output)?;
    let options = Timing {
        warmup: Duration::from_millis(WARMUP_MS),
        rep: Duration::from_millis(REP_MS),
        min_reps: MIN_REPS,
        max_reps: MAX_REPS,
        clear_l2: true,
    };
    let mut trials = Vec::new();
    let mut selected = baseline;
    let mut best = 1.0f32;
    for tile_rows in TILE_ROW_SEARCH {
        for tile_columns in TILE_COLUMN_SEARCH {
            let tiling = LinearTiling::new(tile_rows, tile_columns)?;
            let candidate = capture(device, weight, rows, columns, tiling)?;
            device.tile().sync(candidate.graph.launch())?;
            verify(&device.runtime().read(&candidate.output)?, &expected)?;
            let trial = measure(device, &options, &base.graph, &candidate.graph, tiling)?;
            if trial.speedup > best {
                best = trial.speedup;
                selected = tiling;
            }
            trials.push(trial);
        }
    }
    let candidate = capture(device, weight, rows, columns, selected)?;
    let confirmation = measure(device, &options, &base.graph, &candidate.graph, selected)?;
    if confirmation.speedup < MIN_CONFIRM_SPEEDUP {
        selected = baseline;
    }
    Ok(ProjectionTrial {
        key,
        rows,
        columns,
        gpu: device.tile().name()?,
        target: device.target().name(),
        baseline,
        selected,
        trials,
        confirmation,
        clear_l2: true,
    })
}

struct Probe {
    graph: Graph,
    output: Allocation<f32>,
    _input: Allocation<f32>,
}

fn capture(
    device: &CudaDevice,
    weight: &ProjectionWeight,
    rows: usize,
    columns: usize,
    tile: LinearTiling,
) -> Result<Probe> {
    weight.validate(rows, columns)?;
    let values = (0..columns)
        .map(|i| {
            f32::from(i16::try_from(i % SAMPLE_MODULUS).unwrap_or_default() - SAMPLE_CENTER)
                / SAMPLE_SCALE
        })
        .collect();
    let runtime = device.runtime();
    let input = runtime.upload(values)?;
    let output = runtime.zeros(rows)?;
    let kernels = device.kernels();
    let graph = device.tile().capture(|scope| {
        weight.record(
            &kernels,
            scope,
            buffer(&output)?,
            buffer(&input)?,
            columns,
            tile,
        )
    })?;
    Ok(Probe {
        graph,
        output,
        _input: input,
    })
}

fn measure(
    device: &CudaDevice,
    options: &Timing,
    base: &Graph,
    candidate: &Graph,
    tiling: LinearTiling,
) -> Result<Trial> {
    let run = |graph: &Graph| device.tile().sync(graph.launch());
    let (a, b) = device
        .tile()
        .time_paired(options, || run(base), || run(candidate))
        .map_err(device_error)?;
    Ok(Trial {
        tiling,
        baseline_ms: a.times_ms().to_vec(),
        candidate_ms: b.times_ms().to_vec(),
        baseline_median_ms: a.median_ms(),
        candidate_median_ms: b.median_ms(),
        speedup: a.median_ms() / b.median_ms(),
    })
}

fn verify(actual: &[f32], expected: &[f32]) -> Result<()> {
    if actual.iter().zip(expected).any(|(a, b)| {
        !a.is_finite()
            || !b.is_finite()
            || (a - b).abs() > b.abs().mul_add(MATCH_TOLERANCE, MATCH_TOLERANCE)
    }) {
        return Err(Error::invariant(
            "projection tuning changed output beyond F32 tolerance",
        ));
    }
    Ok(())
}

/// Device identity plus geometry of one measured projection tiling.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct TilingKey {
    device: String,
    projection: String,
    rows: usize,
    columns: usize,
}

impl TilingKey {
    pub(super) fn new(device: &str, projection: &str, rows: usize, columns: usize) -> Self {
        Self {
            device: device.to_owned(),
            projection: projection.to_owned(),
            rows,
            columns,
        }
    }
}

pub(super) type MeasuredTilings = Mutex<BTreeMap<TilingKey, LinearTiling>>;

fn measured() -> &'static MeasuredTilings {
    static MEASURED: OnceLock<MeasuredTilings> = OnceLock::new();
    MEASURED.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Tile for one projection: local measurements, the shipped baseline, then measuring it here.
///
/// A measurement is an optional optimization, so a failed one keeps the conservative tile and is
/// recorded in `report`; only malformed tables or invalid dimensions fail the load.
///
/// # Errors
/// Rejects malformed tables and invalid tile dimensions.
pub fn select_tiling(
    device: &CudaDevice,
    weight: &ProjectionWeight,
    profile: &DeviceProfile,
    source: &TilingSource<'_>,
    report: &mut TuningReport,
) -> Result<LinearTiling> {
    if matches!(weight, ProjectionWeight::Fp8Block(..)) {
        return default_tiling();
    }
    let (key, rows, columns) = projection_key(weight)?;
    let identity = profile.identity();
    let memo_key = TilingKey::new(&identity, &key, rows, columns);
    for table in [source.local, source.shipped].into_iter().flatten() {
        if let Some(tiling) = table.tiling_for(&identity, key_dtype(&key), rows, columns)? {
            return Ok(tiling);
        }
    }
    let baseline = default_tiling()?;
    if !source.autotune {
        return Ok(baseline);
    }
    let cached = measured()
        .lock()
        .map_err(|_| Error::invariant("CUDA tuning cache poisoned"))?
        .get(&memo_key)
        .copied();
    if let Some(tiling) = cached {
        return Ok(tiling);
    }
    tracing::info!(target: "infer::load", phase = "tuning", tile = %key, "autotuning projection tile");
    let trial = match tune(device, weight) {
        Ok(trial) => trial,
        Err(error) => {
            report.fallback.push(format!("{key}: {error}"));
            return Ok(baseline);
        }
    };
    measured()
        .lock()
        .map_err(|_| Error::invariant("CUDA tuning cache poisoned"))?
        .insert(memo_key, trial.selected);
    report.cached |= persist(source.path.as_deref(), &identity, &trial);
    report.measured.push(MeasuredTiling {
        key,
        tiling: trial.selected,
        speedup: trial.confirmation.speedup,
    });
    Ok(trial.selected)
}
