//! The device objects the host still makes directly: CUDA modules, pinned host memory, timing
//! events and the raw stream vendor libraries take.
use super::Device;
use crate::tile::backend_error;
use cuda_core::{CudaContext, CudaFunction, CudaModule, DeviceCopy, PinnedHostBuffer};
use infer_core::Result;
use std::ffi::c_void;
use std::sync::Arc;

/// A loaded CUDA module (fatbin, cubin, or PTX); its functions keep it loaded.
pub struct Module(Arc<CudaModule>);

impl Module {
    /// The kernel `name` in this module.
    /// # Errors
    /// Returns the driver's failure to find it.
    pub fn function(&self, name: &str) -> Result<CudaFunction> {
        self.0.load_function(name).map_err(backend_error)
    }
}

/// A stream event for device timing; recording it only enqueues.
pub struct Event(cuda_core::Event);

impl Event {
    /// Record this event at the current end of `device`'s stream.
    /// # Errors
    /// Returns the driver's refusal.
    pub fn record(&self, device: &Device) -> Result<()> {
        self.0.record(device.stream()).map_err(backend_error)
    }

    /// Milliseconds of device time from this event to `end`, both recorded and complete.
    /// # Errors
    /// Returns the driver's failure, for example while either event is pending.
    pub fn elapsed_ms(&self, end: &Self) -> Result<f32> {
        self.0.elapsed_time(&end.0).map_err(backend_error)
    }
}

/// Minimum byte alignment required for fatbin header fields read by the CUDA driver.
const FATBIN_ALIGNMENT: usize = 8;

/// Multi-architecture CUDA fatbin (`SM_75+` native SASS cubins + PTX fallback) built from
/// `preprocess_batch.cu` during Linux `tile` builds.
const IMAGE_PREPROCESS_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/image-preprocess.fatbin"));
/// Multi-architecture CUDA fatbin (`SM_80+` native SASS cubins + PTX fallback) built from
/// `simt_attention.cu` during Linux `tile` builds.
const SIMT_ATTENTION_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/simt-attention.fatbin"));
/// Multi-architecture CUDA fatbin (`SM_80+` native SASS cubins + PTX fallback) built from
/// `shared_attention.cu` during Linux `tile` builds.
const SHARED_ATTENTION_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shared-attention.fatbin"));
/// Multi-architecture CUDA fatbin (`SM_80+` native SASS cubins + PTX fallback) built from
/// `vector_attention.cu` during Linux `tile` builds.
const VECTOR_ATTENTION_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vector-attention.fatbin"));
/// Multi-architecture CUDA fatbin (`SM_80+` native SASS cubins + PTX fallback) built from
/// `v-combined.cu` during Linux `tile` builds.
const COMBINED_ATTENTION_FATBIN: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vector-attention-combined.fatbin"
));

/// Embedded multi-architecture fatbin for CUDA image preprocessing when built with `tile`.
#[must_use]
pub const fn image_preprocess_image() -> Option<&'static [u8]> {
    Some(IMAGE_PREPROCESS_FATBIN)
}

/// Embedded multi-architecture fatbin for canonical FP8 SIMT attention when built with `tile`.
#[must_use]
pub const fn simt_attention_image() -> Option<&'static [u8]> {
    Some(SIMT_ATTENTION_FATBIN)
}

/// Embedded multi-architecture fatbin for shared-KV FP8 SIMT attention when built with `tile`.
#[must_use]
pub const fn shared_attention_image() -> Option<&'static [u8]> {
    Some(SHARED_ATTENTION_FATBIN)
}

/// Embedded multi-architecture fatbin for vector-key FP8 SIMT attention when built with `tile`.
#[must_use]
pub const fn vector_attention_image() -> Option<&'static [u8]> {
    Some(VECTOR_ATTENTION_FATBIN)
}

/// Embedded multi-architecture fatbin for combined vector FP8 SIMT attention when built with `tile`.
#[must_use]
pub const fn combined_attention_image() -> Option<&'static [u8]> {
    Some(COMBINED_ATTENTION_FATBIN)
}

impl Device {
    /// Load an in-memory CUDA module image (fatbin, cubin, or PTX) for this device.
    /// # Errors
    /// Returns the driver's failure to load it.
    pub fn load_image(&self, image: &[u8]) -> Result<Module> {
        let context = CudaContext::new(self.ordinal()).map_err(backend_error)?;
        let loaded = if (image.as_ptr() as usize).is_multiple_of(FATBIN_ALIGNMENT) {
            context.load_module_from_image(image)
        } else {
            let aligned = image.to_vec();
            context.load_module_from_image(&aligned)
        };
        loaded.map(Module).map_err(backend_error)
    }

    /// Load `ptx`, which the driver compiles for this device.
    /// # Errors
    /// Returns the driver's failure to load it.
    pub fn load_ptx(&self, ptx: &str) -> Result<Module> {
        let context = CudaContext::new(self.ordinal()).map_err(backend_error)?;
        context
            .load_module_from_ptx_src(ptx)
            .map(Module)
            .map_err(backend_error)
    }

    /// `len` zeroed values of page-locked host memory on this device's context.
    /// # Errors
    /// Returns the driver's failure to create the context or allocate.
    pub fn pinned<T: DeviceCopy>(&self, len: usize) -> Result<PinnedHostBuffer<T>> {
        let context = CudaContext::new(self.ordinal()).map_err(backend_error)?;
        PinnedHostBuffer::zeroed(&context, len).map_err(backend_error)
    }

    /// A timing event on this device.
    /// # Errors
    /// Returns the driver's failure to create it.
    pub fn event(&self) -> Result<Event> {
        self.stream()
            .device()
            .new_event()
            .map(Event)
            .map_err(backend_error)
    }

    /// Device bytes the allocation pool holds but no allocation uses, which a later allocation
    /// can take without asking the driver. The driver counts them as used until it trims the pool.
    /// # Errors
    /// Returns the driver's failure to bind the context or read the pool.
    pub fn pool_reclaimable_bytes(&self) -> Result<u64> {
        self.bind_to_thread()?;
        let pool = self
            .stream()
            .device()
            .default_mem_pool()
            .map_err(backend_error)?;
        let stats = pool.mem_stats().map_err(backend_error)?;
        Ok(stats.reserved_current.saturating_sub(stats.used_current))
    }

    /// Wait until this device's stream has finished everything queued on it.
    /// # Errors
    /// Returns the driver's failure to bind the context or synchronize.
    #[expect(unsafe_code, reason = "Waiting on this device's own live stream")]
    pub fn drain_stream(&self) -> Result<()> {
        self.bind_to_thread()?;
        // SAFETY: the stream is live and its context is current; this only waits for its work.
        unsafe { self.stream().synchronize() }.map_err(backend_error)
    }

    /// The stream's identity, which a [`KernelLaunch`](super::KernelLaunch) is pinned to.
    #[must_use]
    pub fn stream_id(&self) -> usize {
        self.stream().cu_stream() as usize
    }

    /// The stream handle a vendor library enqueues on.
    #[must_use]
    pub fn raw_stream(&self) -> *mut c_void {
        self.stream().cu_stream().cast()
    }
}
