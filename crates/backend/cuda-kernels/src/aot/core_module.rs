//! Shared `core-ops.fatbin` module cache and driver launch wrapper for core fatbin families.
#![expect(
    unsafe_code,
    reason = "Launches precompiled fatbin kernels whose argument layouts are validated by each caller"
)]
use super::driver::Function;
use super::fatbin::{LoadedFatbin, MIN_SM80};
use super::runtime::{Argument, KernelLaunch};
use crate::contract::buffer::Owner;
use crate::contract::recording::{Foreign, Recording};
use infer_core::{Error, Result};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

/// Multi-architecture CUDA fatbin (`SM_80+` native SASS cubins + `SM_90` PTX) built from
/// `core_ops.cu`.
const CORE_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/core-ops.fatbin"));

/// Entry names required in `core-ops.fatbin`.
const ENTRIES: [&str; 13] = [
    "core_rope",
    "core_greedy_partials",
    "core_greedy_finish",
    "core_rms_norm",
    "core_fusion_norm",
    "core_norm_maximum",
    "core_norm_fp4",
    "core_mlp_silu_mul",
    "core_mlp_silu_mul_pdl",
    "core_mlp_residual",
    "core_mlp_down_bf16",
    "core_mlp_down_fp8",
    "core_mlp_down_nvfp4",
];

/// Cached kernel entry points for `core-ops.fatbin` on one device.
pub(super) struct CoreEntries {
    functions: BTreeMap<&'static str, Arc<Function>>,
    pub(super) pdl: bool,
}

impl CoreEntries {
    pub(super) fn function(&self, name: &'static str) -> Result<&Arc<Function>> {
        self.functions
            .get(name)
            .ok_or_else(|| Error::unsupported(format!("missing core-ops kernel `{name}`")))
    }
}

fn load_module(ordinal: usize) -> Result<Option<Arc<CoreEntries>>> {
    let Some(module) = LoadedFatbin::load(ordinal, "core-ops", MIN_SM80, CORE_FATBIN)? else {
        return Ok(None);
    };
    let pdl = module.has_pdl();
    let mut functions = BTreeMap::new();
    for name in ENTRIES {
        functions.insert(name, module.function(name)?);
    }
    Ok(Some(Arc::new(CoreEntries { functions, pdl })))
}

/// Resolve cached `core-ops` entry points for `ordinal`, loading once on first use.
///
/// # Errors
/// Fails if driver initialization, device query, or module loading fails.
pub(super) fn core_entries(ordinal: usize) -> Result<Arc<CoreEntries>> {
    static LOADED: OnceLock<Mutex<BTreeMap<usize, Option<Arc<CoreEntries>>>>> = OnceLock::new();
    let cache = LOADED.get_or_init(Mutex::default);
    let poisoned = || Error::invariant("core-ops kernel module cache poisoned");
    let cached = {
        let guard = cache.lock().map_err(|_| poisoned())?;
        guard.get(&ordinal).cloned()
    };
    if let Some(entry) = cached {
        return entry.ok_or_else(|| Error::unsupported("core-ops requires SM80+ CUDA hardware"));
    }
    let loaded = load_module(ordinal)?;
    let stored = cache
        .lock()
        .map_err(|_| poisoned())?
        .entry(ordinal)
        .or_insert(loaded)
        .clone();
    stored.ok_or_else(|| Error::unsupported("core-ops requires SM80+ CUDA hardware"))
}

struct CoreLaunch {
    function: Arc<Function>,
    grid: (u32, u32, u32),
    threads: (u32, u32, u32),
    arguments: Vec<Argument>,
    dependent: bool,
}

impl Foreign for CoreLaunch {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        // SAFETY: each caller validates all operand buffers and parameter orders before recording.
        let launch =
            unsafe { KernelLaunch::new(self.function, stream as usize, 1, 1, self.arguments) }
                .with_grid_3d(self.grid)
                .with_threads_3d(self.threads);
        let launch = if self.dependent {
            // SAFETY: caller enables `dependent` only when preceded by a signalling kernel on SM90+.
            unsafe { launch.dependent() }
        } else {
            launch
        };
        launch.enqueue_on(stream)
    }
}

pub(super) fn record_3d(
    recording: &Recording<'_>,
    function: &Arc<Function>,
    grid: (u32, u32, u32),
    threads: u32,
    dependent: bool,
    arguments: Vec<Argument>,
) -> Result<()> {
    recording.foreign(
        CoreLaunch {
            function: Arc::clone(function),
            grid,
            threads: (threads, 1, 1),
            arguments,
            dependent,
        },
        vec![Arc::clone(function) as Owner],
    )
}

pub(super) fn idx(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::invalid("core-ops extent exceeds i32"))
}

pub(super) fn u32_of(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::invalid("core-ops grid extent exceeds u32"))
}
