//! Machine-local and shipped tuning table storage, migration, and atomic persistence.
use super::attention::{exact, mma, mma_f32, shared, vector, vector_combined};
use super::legacy_gemv::ProjectionTrial;
use super::resident_gemm::{self, swiglu};
use super::{attention, fp8_gemm, gated_norm, greedy, nvfp4_lt, pool_dense, recurrent, search};
use crate::strategy::LinearTiling;
use infer_core::{Error, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
#[cfg(test)]
use std::env::var_os;
use std::ffi::OsString;
use std::fs::{OpenOptions, create_dir_all, read_to_string, remove_file, rename};
use std::io::{Error as IoError, Result as IoResult, Write};
use std::path::{Path, PathBuf};
use std::process::id;
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicU64, Ordering},
};

/// Current version of the persisted `TilingTable` wire layout.
pub const SCHEMA_VERSION: u32 = 2;

/// Environment override for the machine-local tuning table path.
const TUNING_TABLE_ENV: &str = "INFER_CUDA_TUNING_TABLE";

/// Dtype part of a `dtype:rowsxcolumns` key, matching what [`TuningEntry::dtype`] records.
fn key_dtype(key: &str) -> &str {
    key.split(':').next().unwrap_or_default()
}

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

/// Machine-local GEMV and kernel family tuning decisions, scoped to measured hardware/driver keys.
///
/// Old single-device and pre-protocol tables are migrated on read. Entries without a device
/// identity are discarded: there is no evidence that their measurements apply to running hardware.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "StoredTilingTable")]
pub struct TilingTable {
    /// Wire schema version written alongside persisted records.
    pub schema_version: u32,
    /// Measured entries per `DeviceProfile::identity`; one cache can retain several GPUs.
    pub devices: BTreeMap<String, Vec<TuningEntry>>,
    /// Records of every family on the shared search protocol, by family name; see
    /// [`search`]. Records stay as stored, so ones this build cannot decode survive a rewrite.
    #[serde(default)]
    pub records: BTreeMap<String, Vec<Value>>,
}

impl Default for TilingTable {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            devices: BTreeMap::new(),
            records: BTreeMap::new(),
        }
    }
}

/// Read both the current per-device table and the former top-level `device`/`entries` format.
#[derive(Deserialize)]
struct StoredTilingTable {
    #[serde(default)]
    schema_version: Option<u32>,
    #[serde(default, alias = "gpu")]
    device: String,
    #[serde(default)]
    entries: Vec<TuningEntry>,
    #[serde(default)]
    devices: BTreeMap<String, Vec<TuningEntry>>,
    #[serde(default)]
    resident_gemm: Vec<Value>,
    #[serde(default)]
    resident_swiglu: Vec<Value>,
    #[serde(default)]
    records: BTreeMap<String, Vec<Value>>,
    #[serde(default)]
    resident_pool_dense: Vec<Value>,
    #[serde(default)]
    resident_fp8_gemm: Vec<Value>,
    #[serde(default)]
    resident_fp4_lt: Vec<Value>,
    #[serde(default)]
    greedy: Vec<Value>,
    #[serde(default)]
    resident_gated_norm: Vec<Value>,
    #[serde(default)]
    resident_recurrent: Vec<Value>,
    #[serde(default)]
    resident_attention: Vec<Value>,
    #[serde(default)]
    resident_exact_attention: Vec<Value>,
    #[serde(default)]
    resident_shared_attention: Vec<Value>,
    #[serde(default)]
    resident_vector_shared_attention: Vec<Value>,
    #[serde(default)]
    resident_vector_combined_attention: Vec<Value>,
    #[serde(default)]
    resident_mma_attention: Vec<Value>,
    #[serde(default)]
    resident_mma_f32_attention: Vec<Value>,
}

impl From<StoredTilingTable> for TilingTable {
    fn from(stored: StoredTilingTable) -> Self {
        let mut devices = stored.devices;
        devices.remove("");
        if !stored.device.is_empty() {
            let entries = devices.entry(stored.device).or_default();
            for legacy in stored.entries {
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
        Self {
            schema_version: stored.schema_version.unwrap_or(SCHEMA_VERSION),
            devices,
            records,
        }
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

/// Variable naming the user cache root under which the default table lives.
const CACHE_HOME_VAR: &str = "XDG_CACHE_HOME";
/// Variable naming the home directory whose `.cache` is the fallback cache root.
const HOME_VAR: &str = "HOME";
/// This backend's directory under the user cache root.
const CACHE_DIR: &str = "infer-cuda";
/// The machine-local tuning table's file name.
const TABLE_FILE: &str = "tuning.json";
/// The kernel-identity store's directory name.
const KERNEL_IDENTITY_DIR: &str = "kernel-identities";

/// Derive the machine-local tuning table path from the caller's variables.
///
/// The library reads no process environment: a command-line tool passes `std::env::var_os`, and
/// the result reaches the backend as `LoadOptions::tuning_table`. An explicit
/// `INFER_CUDA_TUNING_TABLE` wins; otherwise the table lives under the user cache root. Empty
/// values count as unset.
#[must_use]
pub fn table_path_from(lookup: impl Fn(&'static str) -> Option<OsString>) -> Option<PathBuf> {
    if let Some(explicit) = lookup(TUNING_TABLE_ENV).filter(|value| !value.is_empty()) {
        return Some(PathBuf::from(explicit));
    }
    Some(cache_root_from(lookup)?.join(TABLE_FILE))
}

/// Derive the directory that remembers kernel identities across processes, under the same cache
/// root as the tuning table; `None` when the variables name no cache root.
#[must_use]
pub fn kernel_identity_dir_from(
    lookup: impl Fn(&'static str) -> Option<OsString>,
) -> Option<PathBuf> {
    Some(cache_root_from(lookup)?.join(KERNEL_IDENTITY_DIR))
}

/// `infer-cuda` under the user cache root. Empty values count as unset.
fn cache_root_from(lookup: impl Fn(&'static str) -> Option<OsString>) -> Option<PathBuf> {
    let set = |name| lookup(name).filter(|value| !value.is_empty());
    let root = set(CACHE_HOME_VAR)
        .map(PathBuf::from)
        .or_else(|| set(HOME_VAR).map(|home| PathBuf::from(home).join(".cache")))?;
    Some(root.join(CACHE_DIR))
}

static LOADED_TABLE: Mutex<Option<(PathBuf, Option<Arc<TilingTable>>)>> = Mutex::new(None);

/// The table a test process's environment names, as the CLI would derive it.
#[cfg(test)]
#[must_use]
pub fn machine_table_path() -> Option<PathBuf> {
    table_path_from(var_os)
}

/// Load the tuning table at `path` once per process path; no path or an absent file yields
/// `None`.
///
/// # Errors
/// Rejects unreadable or malformed tables instead of silently ignoring them.
pub fn resolve_table(path: Option<&Path>) -> Result<Option<Arc<TilingTable>>> {
    let Some(path) = path.map(Path::to_path_buf) else {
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

fn remember_table(path: &Path, table: TilingTable) {
    if let Ok(mut loaded) = LOADED_TABLE.lock() {
        *loaded = Some((path.to_path_buf(), Some(Arc::new(table))));
    }
}

/// Baseline measured on known devices and shipped with the backend.
const SHIPPED_BASELINE: &str = include_str!("../../baselines/tuning.json");

/// Parse the shipped baseline once per process.
///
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
pub struct TilingSource<'a> {
    pub local: Option<&'a TilingTable>,
    pub shipped: Option<&'a TilingTable>,
    pub path: Option<PathBuf>,
    pub autotune: bool,
}

/// Merge one legacy scalar trial into the derived table file so it is reused next start.
pub fn persist(path: Option<&Path>, device: &str, trial: &ProjectionTrial) -> bool {
    if device.is_empty() {
        return false;
    }
    update_table(path, |table| table.record(device, trial))
}

/// Shared serialized read/merge/write transaction on the tuning table file.
pub fn update_table(path: Option<&Path>, update: impl FnOnce(&mut TilingTable)) -> bool {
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
        let cleanup = remove_file(&temporary);
        drop(cleanup);
    }
    result
}

/// Typed storage handle abstracting machine-local or explicit-path tuning table access.
#[derive(Debug, Clone)]
pub struct TuningStore {
    path: Option<PathBuf>,
}

impl TuningStore {
    /// Store backed by `path`, the table the load was configured with; `None` disables the
    /// machine-local table.
    #[must_use]
    pub const fn at(path: Option<PathBuf>) -> Self {
        Self { path }
    }

    /// The table this store reads and writes, if any.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Resolve a matching record when `persistable` is true and the record satisfies `valid`.
    ///
    /// # Errors
    /// Returns an error when the table file is unreadable or malformed.
    pub fn lookup<K, C>(
        &self,
        family: &str,
        key: &K,
        persistable: bool,
        valid: impl Fn(&search::Record<K, C>) -> bool,
    ) -> Result<Option<search::Record<K, C>>>
    where
        K: DeserializeOwned + PartialEq,
        C: DeserializeOwned,
    {
        if !persistable {
            return Ok(None);
        }
        let Some(table) = resolve_table(self.path.as_deref())? else {
            return Ok(None);
        };
        Ok(search::lookup(&table, family, key, valid))
    }

    /// Resolve a matching record strictly: returns an error if a matching key holds invalid evidence.
    ///
    /// # Errors
    /// Returns an error when the table is unreadable or malformed, or a matching key holds
    /// invalid evidence.
    pub fn lookup_strict<K, C>(
        &self,
        family: &str,
        key: &K,
        persistable: bool,
        valid: impl Fn(&search::Record<K, C>) -> bool,
        invalid_error: &str,
    ) -> Result<Option<search::Record<K, C>>>
    where
        K: DeserializeOwned + PartialEq,
        C: DeserializeOwned,
    {
        if !persistable {
            return Ok(None);
        }
        let Some(table) = resolve_table(self.path.as_deref())? else {
            return Ok(None);
        };
        let Some(entry) = search::lookup::<K, C>(&table, family, key, |_| true) else {
            return Ok(None);
        };
        if !valid(&entry) {
            return Err(Error::invalid(invalid_error));
        }
        Ok(Some(entry))
    }

    /// Persist a validated record atomically when `persistable` is true.
    pub fn save<K, C>(&self, family: &str, record: &search::Record<K, C>, persistable: bool) -> bool
    where
        K: Serialize + DeserializeOwned + PartialEq,
        C: Serialize,
    {
        if !persistable {
            return false;
        }
        search::store(self.path.as_deref(), family, record)
    }
}
