//! Shared `core-{norm-rope,elementwise,sampling}.fatbin` module cache and driver launch wrapper
//! for core fatbin families.
use super::driver::Function;
use super::fatbin::{LoadedFatbin, MIN_SM80};
use super::runtime::{Argument, LaunchSpec};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

/// Multi-architecture CUDA fatbins (`SM_80+` native SASS cubins + `SM_90` PTX) built from the
/// focused `core-ops/` translation units.
const CORE_NORM_ROPE_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/core-norm-rope.fatbin"));
const CORE_ELEMENTWISE_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/core-elementwise.fatbin"));
const CORE_SAMPLING_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/core-sampling.fatbin"));

/// Entry names required in `core-norm-rope.fatbin`.
const NORM_ROPE_ENTRIES: [&str; 15] = [
    "core_rope",
    "core_rope_warp",
    "core_rope_bf16",
    "core_rope_warp_bf16",
    "core_rms_norm_rope",
    "core_rms_norm_rope_bf16",
    "core_rms_norm",
    "core_rms_norm_warp",
    "core_rms_norm_bf16",
    "core_rms_norm_warp_bf16",
    "core_fusion_norm",
    "core_norm_maximum",
    "core_norm_fp8_row",
    "core_norm_fp4",
    "core_norm_fp8_block",
];

/// Entry names required in `core-elementwise.fatbin`.
const ELEMENTWISE_ENTRIES: [&str; 24] = [
    "core_mlp_silu_mul",
    "core_mlp_silu_mul_bf16",
    "core_mlp_silu_mul_pdl",
    "core_mlp_residual",
    "core_mlp_down_bf16",
    "core_mlp_down_fp8",
    "core_mlp_down_nvfp4",
    "core_unary",
    "core_unary_bf16",
    "core_binary",
    "core_binary_bf16",
    "core_copy_bf16",
    "core_widen_bf16",
    "core_scale_bf16",
    "core_split_bf16",
    "core_copy",
    "core_media_feature_rows",
    "core_media_feature_rows_bf16",
    "core_scale",
    "core_split",
    "core_zero",
    "core_moe_route",
    "core_moe_combine",
    "core_moe_expert_fp8",
];

/// Entry names required in `core-sampling.fatbin`.
const SAMPLING_ENTRIES: [&str; 3] = [
    "core_greedy_partials",
    "core_greedy_finish",
    "core_sample_rows",
];

/// One domain `.fatbin` artifact and the kernel entry points resolved from it.
pub(super) struct FatbinPart {
    pub(super) label: &'static str,
    pub(super) image: &'static [u8],
    pub(super) entries: &'static [&'static str],
}

/// Cached kernel entry points for one fatbin module (or bundle of domain fatbins) on one device.
pub(super) struct CoreEntries {
    functions: BTreeMap<&'static str, Arc<Function>>,
    pub(super) pdl: bool,
    pub(super) native_fp4_mma: bool,
    multiprocessors: usize,
}

impl CoreEntries {
    pub(super) fn function(&self, name: &'static str) -> Result<&Arc<Function>> {
        self.functions
            .get(name)
            .ok_or_else(|| Error::unsupported(format!("missing fatbin kernel `{name}`")))
    }

    pub(super) const fn multiprocessors(&self) -> usize {
        self.multiprocessors
    }
}

fn load_module_bundle(ordinal: usize, parts: &[FatbinPart]) -> Result<Option<Arc<CoreEntries>>> {
    if parts.is_empty() {
        return Err(Error::invalid("fatbin bundle cannot be empty"));
    }
    let mut functions = BTreeMap::new();
    let mut pdl = false;
    let mut native_fp4_mma = false;
    let mut multiprocessors = 0;
    for (index, part) in parts.iter().enumerate() {
        let Some(module) = LoadedFatbin::load(ordinal, part.label, MIN_SM80, part.image)? else {
            return Ok(None);
        };
        if index == 0 {
            pdl = module.has_pdl();
            native_fp4_mma = module.has_native_fp4_mma();
            multiprocessors = module.multiprocessors();
        }
        for &name in part.entries {
            functions.insert(name, module.function(name)?);
        }
    }
    Ok(Some(Arc::new(CoreEntries {
        functions,
        pdl,
        native_fp4_mma,
        multiprocessors,
    })))
}

/// Shared thread-safe per-device fatbin module cache.
pub(super) type ModuleCache = OnceLock<Mutex<BTreeMap<usize, Option<Arc<CoreEntries>>>>>;

/// Resolve cached entry points across `parts` from `cache` for `ordinal`, loading on first use.
///
/// # Errors
/// Fails if driver initialization, device query, or module loading fails.
pub(super) fn load_cached_bundle(
    cache: &ModuleCache,
    ordinal: usize,
    label: &'static str,
    parts: &[FatbinPart],
) -> Result<Arc<CoreEntries>> {
    let map = cache.get_or_init(Mutex::default);
    let poisoned = || Error::invariant(format!("{label} kernel module cache poisoned"));
    let cached = {
        let guard = map.lock().map_err(|_| poisoned())?;
        guard.get(&ordinal).cloned()
    };
    if let Some(entry) = cached {
        return entry
            .ok_or_else(|| Error::unsupported(format!("{label} requires SM80+ CUDA hardware")));
    }
    let loaded = load_module_bundle(ordinal, parts)?;
    let stored = map
        .lock()
        .map_err(|_| poisoned())?
        .entry(ordinal)
        .or_insert(loaded)
        .clone();
    stored.ok_or_else(|| Error::unsupported(format!("{label} requires SM80+ CUDA hardware")))
}

/// Resolve cached entry points from `cache` for `ordinal`, loading `fatbin` on first use.
///
/// # Errors
/// Fails if driver initialization, device query, or module loading fails.
pub(super) fn load_cached(
    cache: &ModuleCache,
    ordinal: usize,
    label: &'static str,
    fatbin: &'static [u8],
    entries: &'static [&'static str],
) -> Result<Arc<CoreEntries>> {
    let parts = [FatbinPart {
        label,
        image: fatbin,
        entries,
    }];
    load_cached_bundle(cache, ordinal, label, &parts)
}

/// Resolve cached `core-ops` entry points for `ordinal`, loading once on first use.
///
/// # Errors
/// Fails if driver initialization, device query, or module loading fails.
pub(super) fn core_entries(ordinal: usize) -> Result<Arc<CoreEntries>> {
    static LOADED: OnceLock<Mutex<BTreeMap<usize, Option<Arc<CoreEntries>>>>> = OnceLock::new();
    const PARTS: [FatbinPart; 3] = [
        FatbinPart {
            label: "core-norm-rope",
            image: CORE_NORM_ROPE_FATBIN,
            entries: &NORM_ROPE_ENTRIES,
        },
        FatbinPart {
            label: "core-elementwise",
            image: CORE_ELEMENTWISE_FATBIN,
            entries: &ELEMENTWISE_ENTRIES,
        },
        FatbinPart {
            label: "core-sampling",
            image: CORE_SAMPLING_FATBIN,
            entries: &SAMPLING_ENTRIES,
        },
    ];
    load_cached_bundle(&LOADED, ordinal, "core-ops", &PARTS)
}

pub(super) fn record_kernel(
    recording: &Recording<'_>,
    function: &Arc<Function>,
    grid: (u32, u32, u32),
    threads: (u32, u32, u32),
    dependent: bool,
    arguments: Vec<Argument>,
) -> Result<()> {
    LaunchSpec::new(Arc::clone(function), grid, threads, arguments)
        .with_dependent(dependent)
        .record(recording, Vec::new())
}

pub(super) fn record_3d(
    recording: &Recording<'_>,
    function: &Arc<Function>,
    grid: (u32, u32, u32),
    threads: u32,
    dependent: bool,
    arguments: Vec<Argument>,
) -> Result<()> {
    record_kernel(
        recording,
        function,
        grid,
        (threads, 1, 1),
        dependent,
        arguments,
    )
}

pub(super) fn launch_direct_on_stream(
    stream: *mut c_void,
    function: &Arc<Function>,
    grid: (u32, u32, u32),
    threads: u32,
    dependent: bool,
    arguments: Vec<Argument>,
) -> Result<()> {
    LaunchSpec::new(Arc::clone(function), grid, (threads, 1, 1), arguments)
        .with_dependent(dependent)
        .enqueue_on_stream(stream)
}

pub(super) fn idx(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::invalid("core-ops extent exceeds i32"))
}

pub(super) fn u32_of(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::invalid("core-ops grid extent exceeds u32"))
}
