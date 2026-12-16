//! Paired graph measurements on legacy scalar/GEMV loaded weights, isolated from model adapters.
use super::measure::{measure_cold_warm, require_release_jit};
use super::search::{self, Evidence, Protocol};
use super::store::{TilingSource, persist};
use crate::device::{CudaDevice, DeviceProfile};
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::mlp::ProjectionWeight;
use crate::resident::tensor_buffer as buffer;
use crate::strategy::{LinearTiling, default_tiling};
use infer_core::{Error, Result};
use serde::Serialize;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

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
    /// The shared search over every other tile: cold and warm pairs, baseline-first, then a
    /// candidate-first confirmation of the winner.
    pub evidence: Evidence<LinearTiling>,
}

/// One projection measured during a load, with the confirmed winner.
#[derive(Debug, Clone, Serialize)]
pub struct MeasuredTiling {
    /// `dtype:rowsxcolumns` key of the measured projection.
    pub key: String,
    /// Confirmed winning tile.
    pub tiling: LinearTiling,
    /// Confirmed speedup over the conservative baseline, the worse of the cold and warm
    /// confirmation; without a win the baseline is kept.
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

/// Tune one projection's tile once per dtype and shape through the shared search protocol.
///
/// Every tile is verified against the baseline output before and after timing, measured cold and
/// warm, and the winner confirmed candidate-first.
///
/// # Errors
/// Rejects a debug build or non-O3 JIT, invalid storage, a baseline that fails to capture,
/// produces non-finite output or stops reproducing itself, a search in which no tile could be
/// measured, and incomplete evidence. A candidate that fails to build, diverges or cannot be
/// timed is recorded as rejected and the search continues.
pub fn tune(device: &CudaDevice, weight: &ProjectionWeight) -> Result<ProjectionTrial> {
    require_release_jit("projection")?;
    let (key, rows, columns) = projection_key(weight)?;
    let baseline = default_tiling()?;
    let base = capture(device, weight, rows, columns, baseline)?;
    let expected = run(device, &base)?;
    deviation(&expected, &expected)?;
    let protocol = Protocol {
        baseline,
        candidates: candidates(baseline)?,
    };
    let worst = Cell::new(0.0_f64);
    let mut evidence = search::run(
        &protocol,
        || true,
        |tiling, order| {
            let candidate = capture(device, weight, rows, columns, tiling)?;
            let before = deviation(&run(device, &candidate)?, &expected)?;
            let trial = measure_cold_warm(device, &base.graph, &candidate.graph, tiling, order)?;
            let after = deviation(&run(device, &candidate)?, &expected)?;
            worst.set(worst.get().max(before).max(after));
            Ok(trial)
        },
        |tiling, error| {
            tracing::warn!(target: "infer::tuning", %key, ?tiling, %error, "projection tile rejected");
            // A failing baseline would reject every candidate for the wrong reason.
            deviation(&run(device, &base)?, &expected).map(drop)
        },
    )?
    .ok_or_else(|| Error::invariant("projection search stopped without a budget"))?;
    if evidence.trials.is_empty() {
        return Err(Error::invalid(format!(
            "no projection tile for {key} could be measured"
        )));
    }
    evidence.max_error = Some(worst.get());
    if !evidence.valid(&protocol, |_| true) {
        return Err(Error::invariant("incomplete projection search evidence"));
    }
    Ok(ProjectionTrial {
        key,
        rows,
        columns,
        gpu: device.tile().name()?,
        target: device.target().name(),
        baseline,
        selected: evidence.selected,
        evidence,
    })
}

/// Launch one captured projection and read its output.
fn run(device: &CudaDevice, probe: &Probe) -> Result<Vec<f32>> {
    device.tile().sync(probe.graph.launch())?;
    device.runtime().read(&probe.output)
}

/// Every searched tile other than `baseline`, in search order.
pub(super) fn candidates(baseline: LinearTiling) -> Result<Vec<LinearTiling>> {
    let mut tiles = Vec::with_capacity(TILE_ROW_SEARCH.len() * TILE_COLUMN_SEARCH.len());
    for rows in TILE_ROW_SEARCH {
        for columns in TILE_COLUMN_SEARCH {
            let tiling = LinearTiling::new(rows, columns)?;
            if tiling != baseline {
                tiles.push(tiling);
            }
        }
    }
    Ok(tiles)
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

/// The largest relative deviation of `actual` from `expected`, scaled so `MATCH_TOLERANCE`
/// bounds it; fails on a length mismatch, a non-finite value or a deviation beyond tolerance.
fn deviation(actual: &[f32], expected: &[f32]) -> Result<f64> {
    if actual.len() != expected.len() {
        return Err(Error::invariant("projection tuning output length changed"));
    }
    let mut worst = 0.0_f64;
    for (&a, &b) in actual.iter().zip(expected) {
        if !a.is_finite() || !b.is_finite() {
            return Err(Error::invariant(
                "projection tuning produced a non-finite output",
            ));
        }
        let error = f64::from((a - b).abs()) / f64::from(b.abs() + 1.0);
        if (a - b).abs() > b.abs().mul_add(MATCH_TOLERANCE, MATCH_TOLERANCE) {
            return Err(Error::invariant(
                "projection tuning changed output beyond F32 tolerance",
            ));
        }
        worst = worst.max(error);
    }
    Ok(worst)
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
        speedup: trial
            .evidence
            .confirmation
            .cold
            .speedup
            .min(trial.evidence.confirmation.warm.speedup),
    });
    Ok(trial.selected)
}
