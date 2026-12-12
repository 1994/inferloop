//! Embedded multi-architecture CUDA fatbin loader backed purely by the CUDA driver (`libcuda`).
use super::driver::{Device, Function, Module};
use infer_core::{Error, ErrorCode, Result};
use std::collections::HashMap;
use std::ffi::CString;
use std::sync::{Arc, Mutex, OnceLock};

/// Minimum compute capability for Turing+ kernels (`SM_75`).
pub(super) const MIN_SM75: (i32, i32) = (7, 5);
/// Minimum compute capability for Ampere+ kernels (`SM_80`).
pub(super) const MIN_SM80: (i32, i32) = (8, 0);
/// Compute capability major version that enables Hopper features (PDL and thread-block clusters).
const SM90_MAJOR: i32 = 9;
/// Minimum byte alignment required for fatbin header fields read by the CUDA driver.
const FATBIN_ALIGNMENT: usize = 8;

/// Loaded multi-architecture fatbin together with active device capability flags.
pub(super) struct LoadedFatbin {
    module: Module,
    pdl: bool,
    clustered: bool,
    multiprocessors: usize,
}

impl LoadedFatbin {
    /// Load `image` on device `ordinal` when the device meets `min_sm`.
    ///
    /// Returns `Ok(None)` when the device's compute capability is below `min_sm`.
    ///
    /// # Errors
    /// Returns a backend error if the CUDA context cannot be opened or `image` fails to load on a
    /// supported device.
    pub(super) fn load(
        ordinal: usize,
        name: &str,
        min_sm: (i32, i32),
        image: &[u8],
    ) -> Result<Option<Self>> {
        let device = cached_device(ordinal)?;
        let (major, minor) = device.compute_capability()?;
        if (major, minor) < min_sm {
            return Ok(None);
        }
        let multiprocessors = device.multiprocessor_count()?;
        let pdl = major >= SM90_MAJOR;
        let clustered = pdl && device.supports_cluster_launch()?;
        let module = load_aligned_image(&device, image).map_err(|error| {
            Error::new(
                ErrorCode::Backend,
                format!(
                    "failed to load {name} CUDA fatbin on sm_{major}{minor}: {error}; ensure the NVIDIA driver supports CUDA 13.2+"
                ),
            )
        })?;
        Ok(Some(Self {
            module,
            pdl,
            clustered,
            multiprocessors,
        }))
    }

    /// Resolve kernel entry `name` from the loaded fatbin.
    ///
    /// # Errors
    /// Fails if `name` holds a NUL or the driver cannot resolve the symbol.
    pub(super) fn function(&self, name: &str) -> Result<Arc<Function>> {
        let c_name = CString::new(name).map_err(|_| Error::invalid("kernel name holds a NUL"))?;
        self.module.function(&c_name).map(Arc::new)
    }

    /// Resolve `name` and opt it into `max_bytes` of dynamic shared memory per block.
    ///
    /// # Errors
    /// Fails if `name` is invalid, missing, or exceeds hardware shared memory limits.
    pub(super) fn function_with_shared_memory(
        &self,
        name: &str,
        max_bytes: u32,
    ) -> Result<Arc<Function>> {
        let function = self.module.function(
            &CString::new(name).map_err(|_| Error::invalid("kernel name holds a NUL"))?,
        )?;
        if max_bytes > 0 {
            function.set_max_dynamic_shared_memory(max_bytes)?;
        }
        Ok(Arc::new(function))
    }

    /// Whether the active device supports programmatic dependent launch (`SM_90+`).
    pub(super) const fn has_pdl(&self) -> bool {
        self.pdl
    }

    /// Whether the active device supports `SM_90+` thread-block cluster launches.
    pub(super) const fn has_clusters(&self) -> bool {
        self.clustered
    }

    /// Streaming multiprocessor count of the active device.
    pub(super) const fn multiprocessors(&self) -> usize {
        self.multiprocessors
    }
}

/// Whether `ordinal` supports programmatic dependent launch (`SM_90+` and `cuLaunchKernelEx`).
///
/// # Errors
/// Fails if opening the device or querying its compute capability fails.
pub(super) fn supports_dependent_launch(ordinal: usize) -> Result<bool> {
    cached_device(ordinal)?.supports_dependent_launch()
}

fn cached_device(ordinal: usize) -> Result<Arc<Device>> {
    static DEVICES: OnceLock<Mutex<HashMap<usize, Arc<Device>>>> = OnceLock::new();
    let cache = DEVICES.get_or_init(Mutex::default);
    let poisoned = || Error::invariant("fatbin device cache poisoned");
    let cached = {
        let guard = cache.lock().map_err(|_| poisoned())?;
        guard.get(&ordinal).cloned()
    };
    if let Some(device) = cached {
        return Ok(device);
    }
    let opened = Arc::new(Device::open(ordinal)?);
    let mut guard = cache.lock().map_err(|_| poisoned())?;
    Ok(Arc::clone(guard.entry(ordinal).or_insert(opened)))
}

fn load_aligned_image(device: &Device, image: &[u8]) -> Result<Module> {
    if (image.as_ptr() as usize).is_multiple_of(FATBIN_ALIGNMENT) {
        device.load_module(image)
    } else {
        // Heap allocations of non-trivial fatbins are 8+/16-byte aligned on Linux x86_64/aarch64.
        let aligned = image.to_vec();
        device.load_module(&aligned)
    }
}
