//! Safe CUDA memory and kernel launch boundary.
use crate::buffers::{Operand, buffer};
use crate::constants::MATVEC_TILE_COLUMNS;
use crate::constants::MATVEC_TILE_ROWS;
use crate::kernel_source::jit;
use crate::kernel_source::kernels;
use crate::kernel_source::ops::dense_matvec;
use crate::kernel_source::runtime::DeviceCopy;
#[cfg(test)]
use crate::kernel_source::runtime::Element;
use crate::kernel_source::runtime::{Allocation, DType, Device as Runtime, Transfers};
use crate::kernel_source::runtime::{
    Attribute, combined_attention_image, cutlass_fmha_image, cutlass_fmha_sm90a_image,
    driver_version, flashinfer_fa3_sm90a_image, flashinfer_prefill_image, flashinfer_qsa_image,
    shared_attention_image, simt_attention_image, vector_attention_image,
};
use crate::mlp::Matrix;
use crate::strategy::LinearTiling;
use crate::tuning::preparation::driver_identity;
#[cfg(all(test, feature = "cuda-tile"))]
use cutile::prelude::Tensor;
use infer_core::{Error as InferError, ErrorCode, Result};
use infer_cuda_kernels::contract::MatvecGeometry;
use infer_cuda_kernels::contract::catalog::{
    COMBINED_ATTENTION_ARTIFACT, CUTLASS_FMHA_ARTIFACT, CUTLASS_FMHA_SM90A_ARTIFACT,
    FLASHINFER_FA3_ARTIFACT, FLASHINFER_PREFILL_ARTIFACT, FLASHINFER_QSA_ARTIFACT,
    SHARED_ATTENTION_ARTIFACT, SIMT_ATTENTION_ARTIFACT, VECTOR_ATTENTION_ARTIFACT, catalog,
};
use infer_cuda_kernels::contract::target::{Arch, cuda_compatibility_matrix as contract_matrix};
use infer_cuda_kernels::contract::{Buffer, Kernels, Width};
use infer_gpu_api::{DeviceIdentity, DeviceProperties};
use infer_ir::kernel_catalog::{
    ArtifactSet, CellTarget, CudaTarget, KernelSelectionStatus, TargetDevice,
};
use infer_ir::{
    HardwareCompatibilityRow, HardwareKernelMatrix, KernelCompatibilityEntry, VendorLib,
    VendorLibAvailability, format_cuda_driver,
};
use serde::Serialize;
use std::any::Any;
use std::collections::BTreeSet;
use std::fmt::Display;
use std::iter;
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// One MiB in bytes, for human-readable identities.
const MIB: u64 = 1024 * 1024;
/// Device memory reserved for driver and module bookkeeping, as a fraction of total memory.
const HEADROOM_DIVISOR: u64 = 32;
/// Lower bound of that reservation, for small devices.
const MIN_DEVICE_HEADROOM: u64 = 256 * MIB;
/// Upper bound of that reservation, so huge devices keep state space usable.
const MAX_DEVICE_HEADROOM: u64 = 1024 * MIB;
/// Scales activation arena budget with VRAM (`<= 2 GiB -> 128 MiB`, `32 GiB -> 2 GiB`,
/// `64+ GiB` / H100 / H200 -> `4 GiB`), unlocking wider prefill batches on large GPUs.
const ARENA_DIVISOR: u64 = 16;
const MIN_ARENA_BUDGET: u64 = 128 * MIB;
const MAX_ARENA_BUDGET: u64 = 4096 * MIB;
/// Hertz per kilohertz, for the driver's kHz clock attributes.
const HERTZ_PER_KILOHERTZ: u64 = 1000;
/// Bits per byte, for the driver's bit-width attributes.
const BITS_PER_BYTE: u32 = 8;
/// Double data rate: two transfers per memory clock.
const TRANSFERS_PER_CLOCK: u64 = 2;

/// Hardware facts queried from the driver at open time, plus the policy values derived from them.
///
/// Nothing here is maintained per GPU model: every field is read from the device, so a new card
/// needs no code or table change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceProfile {
    /// Driver-reported device name.
    pub name: String,
    /// Compute capability as `sm_<major><minor>`.
    pub architecture: String,
    /// Streaming multiprocessors.
    pub multiprocessors: u32,
    /// Total device memory.
    pub total_memory_bytes: u64,
    /// Memory clock in kHz.
    pub memory_clock_khz: u32,
    /// Global memory bus width in bits.
    pub memory_bus_width_bits: u32,
    /// L2 cache size in bytes.
    pub l2_cache_bytes: u32,
}
impl DeviceProfile {
    /// Stable identity for machine-local artifacts such as the kernel tuning table. Two
    /// different devices cannot share name, architecture and memory size at once.
    #[must_use]
    pub fn identity(&self) -> String {
        format!(
            "{}|{}|{}MiB",
            self.name,
            self.architecture,
            self.total_memory_bytes / MIB
        )
    }
    /// Theoretical DRAM bandwidth, the roofline denominator for bandwidth-bound decode steps.
    #[must_use]
    pub fn memory_bandwidth_bytes_per_second(&self) -> u64 {
        memory_bandwidth(self.memory_clock_khz, self.memory_bus_width_bits)
    }
    /// Driver and module slack kept out of the request-state budget.
    #[must_use]
    pub fn device_headroom_bytes(&self) -> u64 {
        device_headroom(self.total_memory_bytes)
    }
    /// Graph capture and allocator slack counted inside a sequence budget.
    #[must_use]
    pub fn graph_headroom_bytes(&self) -> u64 {
        graph_headroom(self.total_memory_bytes)
    }
    /// Per-request activation arena and projection workspace budget.
    #[must_use]
    pub fn arena_budget_bytes(&self) -> u64 {
        (self.total_memory_bytes / ARENA_DIVISOR).clamp(MIN_ARENA_BUDGET, MAX_ARENA_BUDGET)
    }
    /// Verification checkpoint budget retained across speculation lanes.
    #[must_use]
    pub fn checkpoint_budget_bytes(&self) -> u64 {
        checkpoint_budget(self.total_memory_bytes)
    }
    /// Resident sequences this device is expected to admit before the byte budget rejects more.
    #[must_use]
    pub fn resident_states(&self) -> usize {
        resident_states(self.total_memory_bytes)
    }
}

/// Double-data-rate bandwidth from the memory clock and bus width.
fn memory_bandwidth(clock_khz: u32, bus_width_bits: u32) -> u64 {
    u64::from(clock_khz)
        * HERTZ_PER_KILOHERTZ
        * u64::from(bus_width_bits / BITS_PER_BYTE)
        * TRANSFERS_PER_CLOCK
}

/// Fractional headroom clamped so small devices keep a floor and large ones stay bounded.
fn device_headroom(total_memory_bytes: u64) -> u64 {
    (total_memory_bytes / HEADROOM_DIVISOR).clamp(MIN_DEVICE_HEADROOM, MAX_DEVICE_HEADROOM)
}

/// Graph and allocator slack reserved inside every sequence budget.
const GRAPH_HEADROOM_DIVISOR: u64 = 128;
/// Lower bound of that reservation.
const MIN_GRAPH_HEADROOM: u64 = 64 * MIB;
/// Upper bound of that reservation.
const MAX_GRAPH_HEADROOM: u64 = 512 * MIB;
/// Retained verification checkpoints across all speculation lanes.
const CHECKPOINT_DIVISOR: u64 = 16;
/// Lower bound of the checkpoint budget.
const MIN_CHECKPOINT_BUDGET: u64 = 512 * MIB;
/// Upper bound of the checkpoint budget.
const MAX_CHECKPOINT_BUDGET: u64 = 4 * 1024 * MIB;
/// Device memory charged per reserved sequence when bounding concurrency.
const STATE_BYTES_PER_SLOT: u64 = 512 * MIB;
/// Concurrency bounds applied after dividing device memory by the per-slot charge.
const MIN_RESIDENT_STATES: usize = 4;
/// Upper bound on resident sequences regardless of device size.
const MAX_RESIDENT_STATES: usize = 64;

/// Fraction of device memory reserved for graph capture and allocator bookkeeping.
fn graph_headroom(total_memory_bytes: u64) -> u64 {
    (total_memory_bytes / GRAPH_HEADROOM_DIVISOR).clamp(MIN_GRAPH_HEADROOM, MAX_GRAPH_HEADROOM)
}

/// Retained verification checkpoint budget.
fn checkpoint_budget(total_memory_bytes: u64) -> u64 {
    (total_memory_bytes / CHECKPOINT_DIVISOR).clamp(MIN_CHECKPOINT_BUDGET, MAX_CHECKPOINT_BUDGET)
}

/// Resident state slots a device of this size can be expected to admit.
fn resident_states(total_memory_bytes: u64) -> usize {
    usize::try_from(total_memory_bytes / STATE_BYTES_PER_SLOT)
        .unwrap_or(MAX_RESIDENT_STATES)
        .clamp(MIN_RESIDENT_STATES, MAX_RESIDENT_STATES)
}
pub(crate) mod asynchronous;
mod cold_path;
pub use cold_path::ColdPath;
pub(crate) mod image_preprocess;
pub use image_preprocess::{ImageBatch, Processor as CudaImageProcessor};
pub(crate) mod device_timer;
pub(crate) mod host_memory;
mod primitives;
use primitives::device_properties;
pub use primitives::{CudaBuffer, CudaFence};
mod readback;
pub(crate) mod step_clock;
mod upload;
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub(crate) use readback::queue_test_gate;
pub(crate) use upload::PinnedUpload;
// Exercised by its own device test today; the projection path adopts it in a following change.
#[cfg_attr(
    not(all(test, feature = "cuda-tile")),
    expect(
        dead_code,
        reason = "adopted by the projection path in a following change"
    )
)]
pub(crate) mod cublaslt;
mod toolkit_paths;
pub use toolkit_paths::LibraryProbeStatus;
pub(crate) mod vendor_fp8;
pub(crate) use readback::{ReadbackSource, Readbacks};

/// Probe status for all runtime-loaded CUDA vendor shared libraries (`cublas`, `cublasLt`, `nvjpeg`).
#[must_use]
pub fn vendor_library_probes() -> Vec<LibraryProbeStatus> {
    vec![
        cublaslt::probe_status(),
        vendor_fp8::probe_status(),
        image_preprocess::nvjpeg_probe_status(),
    ]
}

/// Which vendor libraries load in this process.
#[must_use]
pub fn vendor_availability() -> VendorLibAvailability {
    let probes = vendor_library_probes();
    let loads = |lib: VendorLib| {
        probes
            .iter()
            .any(|probe| probe.name == lib.name() && probe.available)
    };
    VendorLibAvailability {
        cublas: loads(VendorLib::Cublas),
        cublas_lt: loads(VendorLib::CublasLt),
    }
}

/// Named kernel artifacts this build carries.
fn built_artifacts() -> BTreeSet<&'static str> {
    [
        (FLASHINFER_PREFILL_ARTIFACT, flashinfer_prefill_image()),
        (FLASHINFER_FA3_ARTIFACT, flashinfer_fa3_sm90a_image()),
        (CUTLASS_FMHA_SM90A_ARTIFACT, cutlass_fmha_sm90a_image()),
        (FLASHINFER_QSA_ARTIFACT, flashinfer_qsa_image()),
        (CUTLASS_FMHA_ARTIFACT, cutlass_fmha_image()),
        (SIMT_ATTENTION_ARTIFACT, simt_attention_image()),
        (SHARED_ATTENTION_ARTIFACT, shared_attention_image()),
        (VECTOR_ATTENTION_ARTIFACT, vector_attention_image()),
        (COMBINED_ATTENTION_ARTIFACT, combined_attention_image()),
    ]
    .into_iter()
    .filter_map(|(name, image)| image.map(|_| name))
    .collect()
}

/// Evaluate the full GPU architecture x CUDA driver kernel compatibility matrix.
#[must_use]
pub fn cuda_compatibility_matrix(cublas: bool, cublas_lt: bool) -> Vec<HardwareCompatibilityRow> {
    contract_matrix(VendorLibAvailability { cublas, cublas_lt })
}

/// Format a CUDA driver API version integer (`major * 1000 + minor * 10`) for diagnostics.
#[must_use]
pub fn format_driver_version(driver_api: u32) -> String {
    format_cuda_driver(driver_api)
}

#[derive(Clone)]
pub struct CudaDevice {
    /// The contract's view of `stream`, made once so every clone shares its pending transfers.
    runtime: Runtime,
    target: Arch,
    profile: Arc<OnceLock<DeviceProfile>>,
    ordinal: usize,
    /// Names this stream's handle, so buffers and fences of another one are rejected.
    identity: DeviceIdentity,
    properties: DeviceProperties,
}

/// Convert a failure into the engine error; an engine error passes through with its fault and
/// steps instead of being flattened into a backend message.
pub(crate) fn device_error<E: Display + 'static>(error: E) -> InferError {
    let any: &dyn Any = &error;
    any.downcast_ref::<InferError>().map_or_else(
        || InferError::new(ErrorCode::Backend, error.to_string()),
        Clone::clone,
    )
}

impl CudaDevice {
    /// Verify external CUDA runtime prerequisites (`tileiras` for cuTile JIT) before loading.
    /// # Errors
    /// Returns `ErrorCode::Backend` with installation or PATH guidance if missing.
    pub fn check_runtime_prerequisites() -> Result<()> {
        jit::check_compiler()
    }

    /// Enable cuTile's persistent compiled-kernel cache for subsequent captures.
    /// # Errors
    /// Returns cache initialization errors.
    pub fn enable_kernel_cache() -> Result<()> {
        jit::enable_cache()
    }

    /// Remember the kernel identities tuning records are keyed by in `directory`, scoped to this
    /// driver, so warm starts of this executable skip lowering; each identity names its device,
    /// so any ordinal reuses its own. Without a usable directory (or with `None`) identities are
    /// derived each time.
    pub fn enable_identity_cache(directory: Option<&Path>) {
        if let (Some(directory), Some(scope)) = (directory, driver_identity()) {
            jit::enable_identity_cache(&scope, directory);
        }
    }
    /// # Errors
    /// Fails when the requested CUDA device or stream is unavailable.
    pub fn new(ordinal: usize) -> Result<Self> {
        let (runtime, target) = Runtime::open(ordinal)?;
        let properties = device_properties(&runtime)?;
        Ok(Self {
            runtime,
            target,
            profile: Arc::new(OnceLock::new()),
            ordinal,
            identity: DeviceIdentity::new(),
            properties,
        })
    }

    /// Ordinal this instance was created for, which identifies the device a handle belongs to.
    #[must_use]
    pub const fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// # Errors
    /// Returns a CUDA error when the device name cannot be queried.
    pub fn name(&self) -> Result<String> {
        self.runtime.name()
    }

    /// This device's stream as the kernel contract sees it, borrowed for the hot path.
    #[must_use]
    pub const fn tile(&self) -> &Runtime {
        &self.runtime
    }

    /// This device's stream as the kernel contract sees it.
    #[must_use]
    pub fn runtime(&self) -> Runtime {
        self.runtime.clone()
    }

    /// A sibling device handle backed by an independent CUDA stream on the same GPU.
    /// # Errors
    /// Returns a CUDA error when the driver cannot open another stream.
    pub(crate) fn with_new_stream(&self) -> Result<Self> {
        Ok(Self {
            runtime: self.runtime.with_new_stream()?,
            target: self.target,
            profile: Arc::clone(&self.profile),
            ordinal: self.ordinal,
            identity: DeviceIdentity::new(),
            properties: self.properties,
        })
    }

    /// This device's kernels; the single place a kernel source is chosen.
    #[must_use]
    pub fn kernels(&self) -> Arc<Kernels> {
        Arc::new(kernels(self.ordinal))
    }

    #[must_use]
    pub const fn target(&self) -> Arch {
        self.target
    }

    /// Platform kernel-tier readiness matrix derived from this device's architecture support table.
    #[must_use]
    pub fn kernel_matrix(&self) -> HardwareKernelMatrix {
        self.target.kernel_matrix()
    }

    /// Detailed kernel-family compatibility resolved for this GPU, active CUDA driver, and vendor libs.
    #[must_use]
    pub fn compatibility_entries(
        &self,
        cublas: bool,
        cublas_lt: bool,
    ) -> Vec<KernelCompatibilityEntry> {
        let driver = driver_version().unwrap_or(0);
        self.target
            .resolve_compatibility(driver, VendorLibAvailability { cublas, cublas_lt })
    }

    /// What this process can run: this GPU, the running driver (absent when it cannot be
    /// read), the vendor libraries that load, and the kernel artifacts this build carries.
    /// Runtime admission of a cell asks `cell.runs_on(&device.cell_target())`.
    #[must_use]
    pub fn cell_target(&self) -> CellTarget {
        CellTarget {
            device: TargetDevice::Cuda(CudaTarget {
                capability: self.target.capability(),
                driver_api: driver_version().ok(),
                libraries: vendor_availability(),
            }),
            artifacts: ArtifactSet::Present(built_artifacts()),
        }
    }

    /// Baseline resolution of every kernel-catalog point on this process's [`Self::cell_target`].
    /// # Errors
    /// Fails only if the catalog declarations are malformed.
    pub fn kernel_selections(&self) -> Result<Vec<KernelSelectionStatus>> {
        Ok(catalog()?.selections(&self.cell_target()))
    }

    /// # Errors
    /// Returns a shape or device error for an invalid matrix-vector product.
    pub fn matvec<T: DType>(&self, x: &Allocation<f32>, w: &Matrix<T>) -> Result<Allocation<f32>> {
        self.matvec_tiled(
            x,
            w,
            LinearTiling::new(MATVEC_TILE_ROWS, MATVEC_TILE_COLUMNS)?,
        )
    }

    /// # Errors
    /// Returns a shape or device error for an invalid projection.
    pub fn matvec_tiled<T: DType>(
        &self,
        x: &Allocation<f32>,
        w: &Matrix<T>,
        tiling: LinearTiling,
    ) -> Result<Allocation<f32>> {
        let (rows, columns) = (w.rows(), w.columns());
        if rows == 0 || columns == 0 {
            return Err(InferError::invalid("empty CUDA matrix"));
        }
        if x.len() != columns {
            return Err(InferError::invalid("CUDA matrix-vector dimensions"));
        }
        dense_matvec(
            &self.runtime,
            x.buffer(),
            w.allocation().buffer(),
            MatvecGeometry {
                rows,
                columns,
                tile_rows: tiling.rows(),
                tile_columns: tiling.columns(),
            },
        )
    }

    /// Read all of `source` back through `readbacks`, after the work already on this stream.
    /// # Errors
    /// Returns a busy or poisoned owner, or a failed transfer.
    pub(crate) async fn read_allocation<T: DType + DeviceCopy>(
        &self,
        source: &Allocation<T>,
        readbacks: &mut Readbacks<T>,
    ) -> Result<Vec<T>> {
        readbacks.read_async(self, source.clone()).await
    }

    /// Copy the memory of `buffer` back once all queued work has finished.
    ///
    /// # Errors
    /// Returns a backend error when the device is unbound or the copy fails.
    #[cfg(test)]
    pub(crate) fn read_buffer<T: DType + Element>(
        &self,
        buffer: Buffer<'_, T::Marker>,
    ) -> Result<Vec<T>> {
        self.reclaim_barrier(ColdPath::for_test())?;
        self.runtime.read_buffer(buffer)
    }
}

/// Merge each `(dst, src, elements)` run into the previous one when it continues it on both
/// sides, so a paged prefix whose pages happen to be consecutive moves in one copy per head
/// instead of one per page. Merged copies move the same elements to the same places.
pub(crate) fn coalesce_runs(
    runs: impl IntoIterator<Item = (usize, usize, usize)>,
) -> impl Iterator<Item = (usize, usize, usize)> {
    let mut runs = runs.into_iter().filter(|&(_, _, elements)| elements > 0);
    let mut pending = runs.next();
    iter::from_fn(move || {
        let (dst, src, mut elements) = pending?;
        pending = None;
        for next in runs.by_ref() {
            let continues = dst.checked_add(elements) == Some(next.0)
                && src.checked_add(elements) == Some(next.1);
            // A sum past the address space stays two runs, which `copy_runs` then rejects.
            if let (true, Some(total)) = (continues, elements.checked_add(next.2)) {
                elements = total;
            } else {
                pending = Some(next);
                break;
            }
        }
        Some((dst, src, elements))
    })
}

/// Copy every `(dst_offset, src_offset, elements)` run of `src` into `dst` within one transfer
/// batch, which retains both owners once and records one completion event.
/// # Errors
/// Rejects a run outside either buffer or a copy the driver does not enqueue.
pub(crate) fn copy_runs<M: Width>(
    transfers: &Transfers<'_>,
    dst: Buffer<'_, M>,
    src: Buffer<'_, M>,
    runs: impl IntoIterator<Item = (usize, usize, usize)>,
) -> Result<()> {
    let outside = || InferError::invalid("device copy range outside tensor");
    let range = |offset: usize, elements: usize| {
        offset
            .checked_add(elements)
            .map(|end| offset..end)
            .ok_or_else(outside)
    };
    for (dst_offset, src_offset, elements) in coalesce_runs(runs) {
        transfers.copy(
            dst.slice(range(dst_offset, elements)?)
                .map_err(|_| outside())?,
            src.slice(range(src_offset, elements)?)
                .map_err(|_| outside())?,
        )?;
    }
    Ok(())
}

impl CudaDevice {
    pub(crate) fn attribute(&self, attribute: Attribute) -> Result<u32> {
        self.runtime.attribute(attribute)
    }

    /// CUDA driver API version, used to invalidate measured kernel decisions.
    /// # Errors
    /// Returns a driver error when the installed driver cannot report its version.
    pub fn driver_version() -> Result<u32> {
        driver_version()
    }

    /// Cached hardware facts and derived policy for this device.
    /// # Errors
    /// Returns a driver error if any device attribute or memory size cannot be queried.
    pub fn profile(&self) -> Result<&DeviceProfile> {
        if let Some(profile) = self.profile.get() {
            return Ok(profile);
        }
        let queried = self.query_profile()?;
        let _ = self.profile.set(queried);
        self.profile
            .get()
            .ok_or_else(|| device_error("device profile cache"))
    }

    /// Query the driver for hardware facts and derived policy.
    /// # Errors
    /// Returns a driver error if any device attribute or memory size cannot be queried.
    fn query_profile(&self) -> Result<DeviceProfile> {
        Ok(DeviceProfile {
            name: self.name()?,
            architecture: Arch::from_sm(
                self.attribute(Attribute::ComputeMajor)?,
                self.attribute(Attribute::ComputeMinor)?,
            )
            .name(),
            multiprocessors: self.attribute(Attribute::Multiprocessors)?,
            total_memory_bytes: self.memory_info(ColdPath::loading())?.1,
            memory_clock_khz: self.attribute(Attribute::MemoryClockKhz)?,
            memory_bus_width_bits: self.attribute(Attribute::MemoryBusWidthBits)?,
            l2_cache_bytes: self.attribute(Attribute::L2CacheBytes)?,
        })
    }

    /// Copy `elements` values from `src_offset` of `src` to `dst_offset` of `dst` on this
    /// device's stream, with no host round trip; prefix caching snapshots KV state this way.
    /// Owners retain both operands through the next stream fence.
    /// # Errors
    /// Rejects a range outside either operand or a copy the driver does not enqueue.
    pub fn copy_d2d_at<
        M: Width,
        D: Operand<Marker = M> + ?Sized,
        S: Operand<Marker = M> + ?Sized,
    >(
        &self,
        dst: &D,
        src: &S,
        dst_offset: usize,
        src_offset: usize,
        elements: usize,
    ) -> Result<()> {
        self.copy_d2d_runs(dst, src, [(dst_offset, src_offset, elements)])
    }

    /// Copy every `(dst_offset, src_offset, elements)` run of `src` into `dst` as one batch on
    /// this device's stream: owners are retained once for the batch, so a block-by-block KV
    /// copy costs one completion event rather than one per block.
    /// # Errors
    /// Rejects a run outside either operand or a copy the driver does not enqueue.
    pub fn copy_d2d_runs<
        M: Width,
        D: Operand<Marker = M> + ?Sized,
        S: Operand<Marker = M> + ?Sized,
    >(
        &self,
        dst: &D,
        src: &S,
        runs: impl IntoIterator<Item = (usize, usize, usize)>,
    ) -> Result<()> {
        let (dst, src) = (
            buffer(dst).map_err(device_error)?,
            buffer(src).map_err(device_error)?,
        );
        self.runtime
            .enqueue(|transfers| copy_runs(transfers, dst, src, runs))
    }

    /// Enqueue `work` on this device's stream; see [`Runtime::enqueue`].
    /// # Errors
    /// Returns what `work` returns, or a failure to track the batch.
    pub(crate) fn enqueue<R>(&self, work: impl FnOnce(&Transfers<'_>) -> Result<R>) -> Result<R> {
        self.runtime.enqueue(work)
    }

    /// # Errors
    /// Returns a driver error if available device memory cannot be queried.
    pub fn memory_info(&self, _cold: ColdPath) -> Result<(u64, u64)> {
        self.runtime.memory_info()
    }

    /// Bytes available to this backend, including unused blocks in its CUDA allocation pool.
    /// Driver free memory alone excludes pool reservations even after their tensors are freed.
    /// Live allocations remain charged; other CUDA contexts' pools are never counted.
    /// # Errors
    /// Returns a driver error if memory or allocation-pool accounting cannot be queried.
    pub fn allocatable_memory_bytes(&self, cold: ColdPath) -> Result<u64> {
        let (free, total) = self.memory_info(cold)?;
        Ok(free
            .saturating_add(self.pool_reclaimable_bytes()?)
            .min(total))
    }

    /// Device bytes the allocator can hand out again without asking the driver.
    ///
    /// Tensors are allocated with `cuMemAllocAsync` from the device's memory pool, and a freed
    /// block stays reserved in that pool. `cuMemGetInfo` counts reserved-but-unused blocks as
    /// used, so a pre-flight admission check against it under-reports what a retry can actually
    /// obtain; this is the difference.
    pub(crate) fn pool_reclaimable_bytes(&self) -> Result<u64> {
        self.runtime.pool_reclaimable_bytes()
    }

    /// Wait for the device and hand memory no allocation uses back to the driver, so that free
    /// memory can be queried and used by allocations the runtime does not make itself: graph
    /// instantiation, module loading and vendor libraries.
    ///
    /// # Errors
    /// Returns a driver error when the device context cannot be bound or synchronized.
    pub(crate) fn reclaim_barrier(&self, _cold: ColdPath) -> Result<()> {
        self.runtime.bind_to_thread()?;
        self.runtime.release_unused()
    }

    /// Leave the driver at least half of `headroom` that no pool holds, returning unused pool
    /// memory once less is free. [`Self::allocatable_memory_bytes`] counts that memory as
    /// available, but the driver cannot take it for what it allocates itself, such as a graph's
    /// first launch. Waits for the device only when it returns memory.
    /// # Errors
    /// Returns a failed memory query or synchronization.
    pub(crate) fn keep_driver_memory(&self, headroom: u64, cold: ColdPath) -> Result<()> {
        if self.memory_info(cold)?.0 >= headroom / 2 {
            return Ok(());
        }
        // Sources of copies still in flight only count as unused once those are retired.
        self.drain(cold)?;
        if self.pool_reclaimable_bytes()? == 0 {
            return Ok(());
        }
        self.reclaim_barrier(cold)
    }

    /// Waits until all work queued on the device has completed.
    ///
    /// Diagnostics that sample driver memory need a quiescent device; this is the
    /// audited barrier already used before admission queries.
    ///
    /// # Errors
    /// Returns a driver error when the device context cannot be bound or synchronized.
    pub fn synchronize(&self, cold: ColdPath) -> Result<()> {
        self.reclaim_barrier(cold)
    }

    /// Wait for this device's stream to finish without releasing unused pool blocks.
    ///
    /// # Errors
    /// Returns a driver error when stream synchronization fails.
    pub(crate) fn sync_stream(&self, _cold: ColdPath) -> Result<()> {
        self.runtime.synchronize().map_err(device_error)
    }

    pub(crate) fn drain(&self, _cold: ColdPath) -> Result<()> {
        self.runtime.drain_stream()?;
        self.runtime.reap()
    }
}

#[cfg(all(test, feature = "cuda-tile"))]
#[expect(
    unsafe_code,
    reason = "For tests that launch over cuTile tensors; the caller owns the tensor across graph replay"
)]
impl<T: DType + Element> Operand for Tensor<T> {
    type Marker = T::Marker;

    fn operand(&self) -> Result<Buffer<'_, T::Marker>> {
        if !self.is_contiguous() {
            return Err(device_error("kernel operand must be contiguous"));
        }
        // SAFETY: the caller owns the contiguous cuTile tensor while any recorded graph replays.
        Ok(unsafe { Buffer::new(self.device_pointer().cu_deviceptr(), self.size()) })
    }
}

#[cfg(test)]
mod tests;
