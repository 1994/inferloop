//! Embedded multi-architecture CUDA fatbin loading and device capability queries.
use crate::tile::backend_error;
use crate::tile::runtime::set_max_dynamic_shared_memory;
use cuda_core::{CudaContext, CudaFunction, CudaModule, DriverError};
use infer_core::{Error, ErrorCode, Result};
use std::result::Result as StdResult;
use std::sync::Arc;

/// Minimum compute capability for Turing+ kernels (`SM_75`).
pub(super) const MIN_SM75: (i32, i32) = (7, 5);
/// Minimum compute capability for Ampere+ kernels (`SM_80`).
pub(super) const MIN_SM80: (i32, i32) = (8, 0);
/// Compute capability major version that enables Hopper features (PDL and thread-block clusters).
const SM90_MAJOR: i32 = 9;
/// Minimum byte alignment required for fatbin header fields read by the CUDA driver.
const FATBIN_ALIGNMENT: usize = 8;

/// A loaded multi-architecture CUDA fatbin together with the active device's capabilities.
pub(super) struct LoadedFatbin {
    module: Arc<CudaModule>,
    pdl: bool,
    clustered: bool,
    multiprocessors: usize,
}

impl LoadedFatbin {
    /// Load `image` on `ordinal` when the device meets `min_sm`.
    ///
    /// Returns `Ok(None)` when the device's compute capability is below `min_sm`.
    ///
    /// # Errors
    /// Returns a backend error if the CUDA context cannot be queried or if loading `image` fails
    /// on a device that meets `min_sm`.
    pub(super) fn load(
        ordinal: usize,
        name: &str,
        min_sm: (i32, i32),
        image: &[u8],
    ) -> Result<Option<Self>> {
        let context = CudaContext::new(ordinal).map_err(backend_error)?;
        let (major, minor) = context.compute_capability().map_err(backend_error)?;
        if (major, minor) < min_sm {
            return Ok(None);
        }
        let multiprocessors =
            usize::try_from(context.multiprocessor_count().map_err(backend_error)?)
                .map_err(|_| Error::invalid("device multiprocessor count exceeds usize"))?;
        let pdl = major >= SM90_MAJOR;
        let clustered = pdl && context.supports_cluster_launch().map_err(backend_error)?;
        let module = load_aligned_image(&context, image).map_err(|error| {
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
    /// Returns a backend error if the symbol is missing or the driver rejects lookup.
    pub(super) fn function(&self, name: &str) -> Result<Arc<CudaFunction>> {
        self.module
            .load_function(name)
            .map(Arc::new)
            .map_err(backend_error)
    }

    /// Resolve `name` and opt it into `max_bytes` of dynamic shared memory per block.
    pub(super) fn function_with_shared_memory(
        &self,
        name: &str,
        max_bytes: u32,
    ) -> Result<Arc<CudaFunction>> {
        let function = self.module.load_function(name).map_err(backend_error)?;
        set_max_dynamic_shared_memory(&function, max_bytes)?;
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

fn load_aligned_image(
    context: &Arc<CudaContext>,
    image: &[u8],
) -> StdResult<Arc<CudaModule>, DriverError> {
    if (image.as_ptr() as usize).is_multiple_of(FATBIN_ALIGNMENT) {
        context.load_module_from_image(image)
    } else {
        // Heap allocations of non-trivial fatbins are 16-byte aligned on Linux x86_64/aarch64.
        let aligned = image.to_vec();
        context.load_module_from_image(&aligned)
    }
}
