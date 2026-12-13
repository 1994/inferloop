//! Paired graph measurements on loaded model weights, isolated from model adapters.
pub mod attention;
pub mod encoder;
pub mod fp8_gemm;
pub mod gated_norm;
pub mod greedy;
pub(crate) mod memory;
pub mod nvfp4_lt;
pub mod pool_dense;
pub(crate) mod prefill;
pub mod preparation;
pub(crate) mod projection_budget;
pub mod qualify;
pub mod recurrent;
pub mod resident_gemm;
pub mod search;
pub(crate) mod tiles;

use crate::device::DeviceProfile;
use crate::kernel_source::runtime::Timing;
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::resident::tensor_buffer as buffer;
use crate::strategy::default_tiling;
use crate::{
    benchmark::Trial,
    device::{CudaDevice, device_error},
    mlp::ProjectionWeight,
    strategy::LinearTiling,
};
use attention::exact;
use attention::mma;
use attention::mma_f32;
use attention::shared;
use attention::vector;
use attention::vector_combined;
use infer_core::{Error, Result};
use resident_gemm::swiglu;
use serde::{Deserialize, Serialize};
use std::env::var_os;
use std::fs::OpenOptions;
use std::fs::create_dir_all;
use std::fs::read_to_string;
use std::fs::remove_file;
use std::fs::rename;
use std::io::Error as IoError;
use std::io::Result as IoResult;
use std::process::id;
use std::{
    collections::BTreeMap,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

/// Winners must beat the baseline by this factor on an independent trial.
pub(crate) const MIN_CONFIRM_SPEEDUP: f32 = 1.02;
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
/// Measurement wall clocks and repetition bounds.
pub(crate) const WARMUP_MS: u64 = 50;
/// Measurement wall clocks and repetition bounds.
pub(crate) const REP_MS: u64 = 100;
/// Measurement wall clocks and repetition bounds.
pub(crate) const MIN_REPS: usize = 10;
/// Measurement wall clocks and repetition bounds.
pub(crate) const MAX_REPS: usize = 30;

/// Median of paired timing samples, or NaN when there are none.
///
/// Every tuning search reports a median through this one implementation so a speedup cannot depend
/// on which module computed it. The halve-then-add form keeps the midpoint of two large samples
/// from overflowing the way `(lo + hi) / 2` would.
pub(crate) fn median(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return f32::NAN;
    }
    let mut ordered = samples.to_vec();
    ordered.sort_by(f32::total_cmp);
    let lo = (ordered.len() - 1) / 2;
    let hi = ordered.len() / 2;
    if lo == hi {
        ordered[lo]
    } else {
        ordered[lo] / 2.0 + ordered[hi] / 2.0
    }
}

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

/// Dtype part of a `dtype:rowsxcolumns` key, matching what [`TuningEntry::dtype`] records.
fn key_dtype(key: &str) -> &str {
    key.split(':').next().unwrap_or_default()
}

/// Tune once per dtype/shape, then confirm the winner in a fresh paired trial.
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
    // Require a measurable win on the independent trial; noise keeps the baseline.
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

/// One captured candidate. Graphs address their buffers without holding them, so this keeps
/// the input and output alive through every replay; the caller keeps the weight alive.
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

/// Environment override for the machine-local tuning table path.
const TUNING_TABLE_ENV: &str = "INFER_CUDA_TUNING_TABLE";

/// One measured tile decision, keyed by projection dtype and geometry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuningEntry {
    /// Projection dtype key: `bf16`, `fp8-channel` or `nvfp4`.
    pub dtype: String,
    /// Output rows of the projection.
    pub rows: usize,
    /// Input columns of the projection.
    pub columns: usize,
    /// Winning tile rows.
    pub tile_rows: usize,
    /// Winning tile columns.
    pub tile_columns: usize,
}

/// Machine-local GEMV tiling decisions, scoped to each measured device identity.
///
/// Old single-device tables are migrated on read. Entries without a device identity are discarded:
/// there is no evidence that their measurements apply to the running hardware.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(from = "StoredTilingTable")]
pub struct TilingTable {
    /// Measured entries per `DeviceProfile::identity`; one cache can retain several GPUs.
    pub devices: BTreeMap<String, Vec<TuningEntry>>,
    /// Records of every family on the shared search protocol, by family name; see
    /// [`search`]. Records stay as stored, so ones this build cannot decode survive a rewrite.
    #[serde(default)]
    pub records: BTreeMap<String, Vec<serde_json::Value>>,
}

/// Read both the current per-device table and the former top-level `device`/`entries` format.
#[derive(Deserialize)]
struct StoredTilingTable {
    #[serde(default, alias = "gpu")]
    device: String,
    #[serde(default)]
    entries: Vec<TuningEntry>,
    #[serde(default)]
    devices: BTreeMap<String, Vec<TuningEntry>>,
    /// Multirow W4A4 records from before the shared protocol; they load without rejections.
    #[serde(default)]
    resident_gemm: Vec<serde_json::Value>,
    /// Fused `SwiGLU` records from before the shared protocol; their fields are unchanged.
    #[serde(default)]
    resident_swiglu: Vec<serde_json::Value>,
    #[serde(default)]
    records: BTreeMap<String, Vec<serde_json::Value>>,
    /// Pooled dense records from before the shared protocol; their fields are unchanged.
    #[serde(default)]
    resident_pool_dense: Vec<serde_json::Value>,
    /// FP8 channel records from before the shared protocol, converted to its form on read.
    #[serde(default)]
    resident_fp8_gemm: Vec<serde_json::Value>,
    #[serde(default)]
    resident_fp4_lt: Vec<serde_json::Value>,
    /// Greedy reduction records from before the shared protocol, converted to its form on read.
    #[serde(default)]
    greedy: Vec<serde_json::Value>,
    /// Gated norm records from before the shared protocol, converted to its form on read.
    #[serde(default)]
    resident_gated_norm: Vec<serde_json::Value>,
    /// Recurrent column records from before the shared protocol, converted to its form on read.
    #[serde(default)]
    resident_recurrent: Vec<serde_json::Value>,
    /// Prefill query-tile records from before the shared protocol, converted to its form on read.
    #[serde(default)]
    resident_attention: Vec<serde_json::Value>,
    #[serde(default)]
    resident_exact_attention: Vec<serde_json::Value>,
    #[serde(default)]
    resident_shared_attention: Vec<serde_json::Value>,
    #[serde(default)]
    resident_vector_shared_attention: Vec<serde_json::Value>,
    #[serde(default)]
    resident_vector_combined_attention: Vec<serde_json::Value>,
    #[serde(default)]
    resident_mma_attention: Vec<serde_json::Value>,
    #[serde(default)]
    resident_mma_f32_attention: Vec<serde_json::Value>,
}

impl From<StoredTilingTable> for TilingTable {
    fn from(stored: StoredTilingTable) -> Self {
        let mut devices = stored.devices;
        devices.remove("");
        if !stored.device.is_empty() {
            let entries = devices.entry(stored.device).or_default();
            for legacy in stored.entries {
                // Explicit per-device entries win over a duplicate from the single-device format.
                if !entries.iter().any(|entry| {
                    entry.dtype == legacy.dtype
                        && entry.rows == legacy.rows
                        && entry.columns == legacy.columns
                }) {
                    entries.push(legacy);
                }
            }
        }
        let mut records = stored.records;
        for (family, legacy) in [
            (pool_dense::FAMILY, stored.resident_pool_dense),
            (nvfp4_lt::FAMILY, stored.resident_fp4_lt),
            (mma_f32::FAMILY, stored.resident_mma_f32_attention),
            (mma::FAMILY, stored.resident_mma_attention),
            (exact::FAMILY, stored.resident_exact_attention),
            (shared::FAMILY, stored.resident_shared_attention),
            (vector::FAMILY, stored.resident_vector_shared_attention),
            (
                vector_combined::FAMILY,
                stored.resident_vector_combined_attention,
            ),
            (resident_gemm::FAMILY, stored.resident_gemm),
            (swiglu::FAMILY, stored.resident_swiglu),
            (
                fp8_gemm::FAMILY,
                stored
                    .resident_fp8_gemm
                    .into_iter()
                    .map(fp8_gemm::legacy)
                    .collect(),
            ),
            (
                gated_norm::NORM_FAMILY,
                stored
                    .resident_gated_norm
                    .into_iter()
                    .map(gated_norm::legacy)
                    .collect(),
            ),
            (
                greedy::FAMILY,
                stored.greedy.into_iter().map(greedy::legacy).collect(),
            ),
            (
                recurrent::FAMILY,
                stored
                    .resident_recurrent
                    .into_iter()
                    .map(recurrent::legacy)
                    .collect(),
            ),
            (
                attention::FAMILY,
                stored
                    .resident_attention
                    .into_iter()
                    .map(attention::legacy)
                    .collect(),
            ),
        ] {
            if !legacy.is_empty() {
                records.entry(family.to_owned()).or_default().extend(legacy);
            }
        }
        Self { devices, records }
    }
}

impl TilingTable {
    /// # Errors
    /// Rejects unreadable or malformed table files instead of silently ignoring them.
    pub fn load(path: &Path) -> Result<Self> {
        let text = read_to_string(path)
            .map_err(|error| Error::invalid(format!("CUDA tuning table: {error}")))?;
        serde_json::from_str(&text)
            .map_err(|error| Error::invalid(format!("CUDA tuning table: {error}")))
    }
    /// Record one trial for `device`, replacing any previous entry for the same geometry.
    pub fn record(&mut self, device: &str, trial: &ProjectionTrial) {
        if device.is_empty() {
            return;
        }
        let dtype = key_dtype(&trial.key).to_owned();
        let entries = self.devices.entry(device.to_owned()).or_default();
        entries.retain(|entry| {
            entry.dtype != dtype || entry.rows != trial.rows || entry.columns != trial.columns
        });
        entries.push(TuningEntry {
            dtype,
            rows: trial.rows,
            columns: trial.columns,
            tile_rows: trial.selected.rows(),
            tile_columns: trial.selected.columns(),
        });
    }
    /// Measured tile for one device, dtype and geometry; `None` when nothing measured it.
    ///
    /// Entries measured on another device never apply: tiles are a property of the machine. The
    /// dtype is the bare encoding (`nvfp4`), not the composite key, because that is what
    /// [`TuningEntry::dtype`] records.
    /// # Errors
    /// Rejects entries whose tile dimensions are not a legal tiling.
    pub fn tiling_for(
        &self,
        device: &str,
        dtype: &str,
        rows: usize,
        columns: usize,
    ) -> Result<Option<LinearTiling>> {
        if device.is_empty() {
            return Ok(None);
        }
        if let Some(entries) = self.devices.get(device) {
            for entry in entries {
                if entry.dtype == dtype && entry.rows == rows && entry.columns == columns {
                    return LinearTiling::new(entry.tile_rows, entry.tile_columns).map(Some);
                }
            }
        }
        Ok(None)
    }
}

/// Derive the machine-local tuning table path.
///
/// The path comes from the user cache directory and entries are keyed by device identity, so
/// one file serves every GPU and model on this host.
#[must_use]
pub fn table_path() -> Option<PathBuf> {
    if let Some(explicit) = var_os(TUNING_TABLE_ENV).filter(|value| !value.is_empty()) {
        return Some(PathBuf::from(explicit));
    }
    let root = var_os("XDG_CACHE_HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))?;
    Some(root.join("infer-cuda").join("tuning.json"))
}

/// Load the configured tuning table; an absent file simply means "nothing measured yet".
/// # Errors
/// Rejects unreadable or malformed tables instead of silently ignoring them.
/// The machine-local tuning table at `path` (the configured table when `None`).
///
/// The file is read once, when model loading first asks for it, and every later lookup shares
/// that copy: tuning families resolve the table per shape, and one 27B private program asks for
/// hundreds of shapes the table does not hold, so re-reading the file each time turned building
/// a long-context program into 40 s of JSON parsing. Writes from this process refresh the copy
/// ([`update_table`]); edits by another process are seen on the next start.
pub(crate) fn resolve_table(path: Option<&Path>) -> Result<Option<Arc<TilingTable>>> {
    let Some(path) = path.map(Path::to_path_buf).or_else(table_path) else {
        return Ok(None);
    };
    let cached = LOADED_TABLE
        .lock()
        .map_err(|_| Error::invariant("CUDA tuning table cache poisoned"))?
        .as_ref()
        .filter(|(loaded, _)| *loaded == path)
        .map(|(_, table)| table.clone());
    if let Some(table) = cached {
        return Ok(table);
    }
    let table = if path.is_file() {
        Some(Arc::new(TilingTable::load(&path)?))
    } else {
        None
    };
    *LOADED_TABLE
        .lock()
        .map_err(|_| Error::invariant("CUDA tuning table cache poisoned"))? =
        Some((path, table.clone()));
    Ok(table)
}

/// The table [`resolve_table`] loaded, keyed by its path; `None` records an absent file.
static LOADED_TABLE: Mutex<Option<(PathBuf, Option<Arc<TilingTable>>)>> = Mutex::new(None);

/// Share `table` as the loaded copy of `path` after this process wrote it.
fn remember_table(path: &Path, table: TilingTable) {
    if let Ok(mut loaded) = LOADED_TABLE.lock() {
        *loaded = Some((path.to_path_buf(), Some(Arc::new(table))));
    }
}

/// Baseline measured on known devices and shipped with the backend.
///
/// This is data, not a policy branch: an entry applies only when the running device's identity
/// matches the one it was measured on, and any other device or geometry is measured on first use
/// through [`TilingSource::autotune`]. A new card therefore needs no code change, only its first
/// load; a card with a shipped entry starts at its measured best tile immediately.
const SHIPPED_BASELINE: &str = include_str!("../baselines/tuning.json");

/// Parse the shipped baseline once per process.
/// # Errors
/// Rejects a malformed embedded baseline, which would be a packaging mistake.
pub fn shipped_table() -> Result<&'static TilingTable> {
    static SHIPPED: OnceLock<TilingTable> = OnceLock::new();
    if let Some(table) = SHIPPED.get() {
        return Ok(table);
    }
    let table: TilingTable = serde_json::from_str(SHIPPED_BASELINE)
        .map_err(|error| Error::invalid(format!("shipped CUDA tuning baseline: {error}")))?;
    Ok(SHIPPED.get_or_init(|| table))
}

/// Where tile decisions come from for one model load.
pub(crate) struct TilingSource<'a> {
    /// Machine-local measurements for this device, when the cache exists.
    pub local: Option<&'a TilingTable>,
    /// Shipped baseline for known devices; read-only and never written back.
    pub shipped: Option<&'a TilingTable>,
    /// Path new measurements are appended to.
    pub path: Option<PathBuf>,
    /// Whether tables leave a geometry uncovered, so it may be measured now.
    pub autotune: bool,
}

/// Device identity plus geometry of one measured projection tiling.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct TilingKey {
    device: String,
    projection: String,
    rows: usize,
    columns: usize,
}

impl TilingKey {
    fn new(device: &str, projection: &str, rows: usize, columns: usize) -> Self {
        Self {
            device: device.to_owned(),
            projection: projection.to_owned(),
            rows,
            columns,
        }
    }
}
/// In-process memo of autotuned tilings.
type MeasuredTilings = Mutex<BTreeMap<TilingKey, LinearTiling>>;

/// In-process memo so one autotuned geometry is never measured twice.
fn measured() -> &'static MeasuredTilings {
    static MEASURED: OnceLock<MeasuredTilings> = OnceLock::new();
    MEASURED.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Merge one trial into the derived table file so the measurement is reused next start.
///
/// Best effort by design: a missing, unreadable or read-only cache only costs re-measurement on the
/// next start. Returns whether the trial was written, so the caller can report it truthfully.
fn persist(path: Option<&Path>, device: &str, trial: &ProjectionTrial) -> bool {
    if device.is_empty() {
        return false;
    }
    update_table(path, |table| table.record(device, trial))
}

/// Shared read/merge/write lock for scalar and resident measurements in the same table.
fn update_table(path: Option<&Path>, update: impl FnOnce(&mut TilingTable)) -> bool {
    static WRITER: Mutex<()> = Mutex::new(());
    let Some(path) = path else {
        return false;
    };
    let Ok(_writer) = WRITER.lock() else {
        return false;
    };
    let mut table = if path.is_file() {
        let Ok(table) = TilingTable::load(path) else {
            return false;
        };
        table
    } else {
        TilingTable::default()
    };
    update(&mut table);
    let Ok(text) = serde_json::to_string_pretty(&table) else {
        return false;
    };
    if write_atomic(path, &text).is_err() {
        return false;
    }
    remember_table(path, table);
    true
}

/// Replace a cache only after its full contents reach a file in the same directory.
fn write_atomic(path: &Path, text: &str) -> IoResult<()> {
    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    create_dir_all(parent)?;
    let filename = path
        .file_name()
        .ok_or_else(|| IoError::other("CUDA tuning cache has no filename"))?;
    let temporary = parent.join(format!(
        ".{}.{}.{}.tmp",
        filename.to_string_lossy(),
        id(),
        NEXT_FILE.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let written = file
        .write_all(text.as_bytes())
        .and_then(|()| file.sync_all());
    drop(file);
    let result = written.and_then(|()| rename(&temporary, path));
    if result.is_err() {
        // Only remove files created by this call, including failed writes or renames.
        let cleanup = remove_file(&temporary);
        drop(cleanup);
    }
    result
}

/// Tile for one projection: local measurements, the shipped baseline, then measuring it here.
///
/// A measurement is an optional optimization, so a failed one keeps the conservative tile and is
/// recorded in `report`; only malformed tables or invalid dimensions fail the load.
/// # Errors
/// Rejects malformed tables and invalid tile dimensions.
pub(crate) fn select_tiling(
    device: &CudaDevice,
    weight: &ProjectionWeight,
    profile: &DeviceProfile,
    source: &TilingSource<'_>,
    report: &mut TuningReport,
) -> Result<LinearTiling> {
    // Block-FP8 projections execute via resident FP8 MMA/GEMV kernels rather than legacy `LinearTiling`.
    if matches!(weight, ProjectionWeight::Fp8Block(..)) {
        return default_tiling();
    }
    let (key, rows, columns) = projection_key(weight)?;
    let identity = profile.identity();
    let memo_key = TilingKey::new(&identity, &key, rows, columns);
    // Local measurements win over the shipped baseline; both are scoped to this device identity.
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
            // The conservative tile is already numerically verified, so an optional measurement
            // that fails must not fail the load; the caller reports why it was skipped.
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

#[cfg(test)]
mod tests;
