//! Minimal cuBLAS binding for the projection GEMMs.
//!
//! The library is opened on first use rather than linked, so a host without the toolkit still
//! builds and every other backend path is unaffected. Launches go through `cublasGemmEx` with the
//! handle in device pointer mode, which is what lets `alpha` and `beta` live in device memory: a
//! host scalar cannot be captured into a CUDA graph, and a captured step is how this engine runs.
//!
//! Layouts follow the row-major to column-major mapping a projection needs:
//! `out[m, n] = activations[m, k] * weights[n, k]^T`, so `A` is the activation with `OP_T`
//! (`lda = k`), `B` is the weight with `OP_N` (`ldb = k`), and `C` is the output with `ldc = m`.
use super::vendor_fp8;
use super::vendor_fp8::dense_bf16::Choices;
use crate::buffers::Matrix;
use crate::buffers::buffer as tensor_buffer;
use crate::device::device_error;
use crate::device::toolkit_paths::{LibraryProbeStatus, open_toolkit_library};
use crate::device::{ColdPath, CudaDevice};
use crate::kernel_source::runtime::Allocation;
use crate::kernel_source::runtime::bf16;
use crate::kernel_source::runtime::{DType, Element};
use crate::strategy::projection::vendor_dense;
use infer_core::Result;
use infer_core::{Error, ErrorCode, Fault};
use infer_cuda_kernels::contract::{
    Bf16, Buffer, Foreign, ForeignTrace, Kernels, NARROW_GRANULE, Owner, Recording,
};
use infer_cuda_kernels::runtime::capture_trace;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt::Display;
use std::ptr::null_mut;
use std::sync::{Arc, Mutex, OnceLock};

/// The driver's opaque stream handle, as the library ABI takes it.
type CUstream = *mut c_void;

type Handle = *mut c_void;
type CudaStream = CUstream;

const OP_N: i32 = 0;
const OP_T: i32 = 1;
const COMPUTE_32F: i32 = 68;
const DATATYPE_BF16: i32 = 14;
const DATATYPE_F32: i32 = 0;
const POINTER_MODE_DEVICE: i32 = 1;
const GEMM_DEFAULT: i32 = -1;
/// Extents of one GEMM, `[m, n, k]`, and its three device operands.
const GEMM_OPERANDS: usize = 3;

type CreateHandle = unsafe extern "C" fn(*mut Handle) -> i32;
type DestroyHandle = unsafe extern "C" fn(Handle) -> i32;
type SetPointerMode = unsafe extern "C" fn(Handle, i32) -> i32;
type SetStream = unsafe extern "C" fn(Handle, CudaStream) -> i32;
type GemmEx = unsafe extern "C" fn(
    Handle,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const c_void,
    *const c_void,
    i32,
    i32,
    *const c_void,
    i32,
    i32,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
) -> i32;

struct Api {
    _library: libloading::Library,
    create: CreateHandle,
    destroy: DestroyHandle,
    set_pointer_mode: SetPointerMode,
    set_stream: SetStream,
    gemm: GemmEx,
}

static PROBE: OnceLock<LibraryProbeStatus> = OnceLock::new();

/// Open the toolkit library, if this host has one.
#[expect(
    unsafe_code,
    reason = "Audited loader: opening the toolkit library the build already targets by its soname"
)]
fn open_library() -> Option<libloading::Library> {
    // cuBLAS depends on cuBLASLt. Loaded first, it is found even when the system's own search
    // covers neither directory.
    let _ = vendor_fp8::available();
    let (library, status) = open_toolkit_library(
        "cublas",
        cfg_select! {
            target_os = "windows" => &["cublas64_13.dll", "cublas64_12.dll"],
            _ => &["libcublas.so.13", "libcublas.so.12", "libcublas.so"],
        },
        |path| {
            // SAFETY: dlopen of a toolkit soname or discovered library path; stays alive in `Api`.
            unsafe { libloading::Library::new(path) }
        },
    );
    let _ = PROBE.set(status);
    library
}

/// Resolve one symbol with its own type.
///
/// `Library::get::<T>` returns the symbol's address only when `T` is the function's own type:
/// asking for a `*const c_void` would read the first bytes of the function body instead.
#[expect(
    unsafe_code,
    reason = "Audited loader: resolving one documented cuBLAS entry point from a library that outlives every call"
)]
fn resolve<T: Copy>(library: &libloading::Library, name: &[u8]) -> Option<T> {
    // SAFETY: the caller passes the exact signature transcribed from cublas_api.h.
    unsafe { library.get::<T>(name).ok().map(|symbol| *symbol) }
}

/// Load every entry point, returning `None` if the toolkit is absent or older than expected.
fn load() -> Option<Api> {
    let library = open_library()?;
    macro_rules! take {
        ($name:literal, $ty:ty) => {
            resolve::<$ty>(&library, $name)?
        };
    }
    Some(Api {
        create: take!(b"cublasCreate_v2", CreateHandle),
        destroy: take!(b"cublasDestroy_v2", DestroyHandle),
        set_pointer_mode: take!(b"cublasSetPointerMode_v2", SetPointerMode),
        set_stream: take!(b"cublasSetStream_v2", SetStream),
        gemm: take!(b"cublasGemmEx", GemmEx),
        _library: library,
    })
}

fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(load).as_ref()
}

/// Whether cuBLAS can be used at all on this host.
pub fn available() -> bool {
    api().is_some()
}

/// Resolution details from probing `libcublas.so` on this host.
pub fn probe_status() -> LibraryProbeStatus {
    let _ = api();
    PROBE.get().cloned().unwrap_or_else(|| LibraryProbeStatus {
        name: "cublas",
        available: false,
        resolved_path: None,
        searched_dirs: Vec::new(),
        error: Some("cublas probe did not initialize".to_owned()),
    })
}

/// One cuBLAS handle with the `1.0`/`0.0` device scalars every launch needs.
pub struct Context {
    ordinal: usize,
    stream: CudaStream,
    handle: Handle,
    alpha: Allocation<f32>,
    beta: Allocation<f32>,
    choices: Choices,
}

#[expect(
    unsafe_code,
    reason = "a cuBLAS handle is device-scoped, not thread-scoped, and is only used through a launched GEMM"
)]
// SAFETY: a cuBLAS handle is not thread-affine; every use is a GEMM on the owning device's stream
// and the two scalars are plain device allocations owned by this value.
unsafe impl Send for Context {}
#[expect(
    unsafe_code,
    reason = "a cuBLAS handle is device-scoped, not thread-scoped, and is only used through a launched GEMM"
)]
// SAFETY: nothing in the context mutates through a shared reference; the handle is only passed to
// cuBLAS, which serializes its own internal state.
unsafe impl Sync for Context {}

/// Borrow the context for this device and stream, creating it on first use.
///
/// A cuBLAS handle belongs to the CUDA device it was created on and launches on the stream it was
/// bound to, so one handle cannot serve a second device instance. The cache is keyed by both, and
/// every launch validates that the stream it is handed is the one the handle was built for.
pub fn context_for(device: &CudaDevice) -> Option<Arc<Context>> {
    type Cache = Mutex<HashMap<(usize, usize), Arc<Context>>>;
    static CONTEXTS: OnceLock<Cache> = OnceLock::new();
    let key = (device.ordinal(), device.tile().stream_id());
    let cache = CONTEXTS.get_or_init(|| Mutex::new(HashMap::new()));
    let existing = cache.lock().ok()?.get(&key).cloned();
    if let Some(existing) = existing {
        return Some(existing);
    }
    let built = Arc::new(build(device)?);
    cache.lock().ok()?.insert(key, Arc::clone(&built));
    Some(built)
}

/// The context of products that have no native kernel: BF16 encoder towers, text encoders and
/// speech output.
fn required_context(device: &CudaDevice) -> Result<Arc<Context>> {
    context_for(device).ok_or_else(|| {
        probe_status().error.map_or_else(
            || {
                Error::new(
                    ErrorCode::Backend,
                    "cuBLAS was found but could not be used on this device; its CUDA version may \
                     not match the driver",
                )
            },
            |reason| {
                Error::from_fault(Fault::LibraryMissing {
                    library: "cuBLAS".to_owned(),
                    reason,
                })
            },
        )
    })
}

/// Destroy a handle, reporting nothing: every caller is already on an error path.
#[expect(
    unsafe_code,
    reason = "Audited teardown: the handle was created by this module and is destroyed exactly once"
)]
fn destroy(api: &Api, handle: Handle) {
    // SAFETY: the handle is owned by the context this module builds.
    unsafe {
        (api.destroy)(handle);
    }
}

#[expect(
    unsafe_code,
    reason = "Audited handle creation: one cuBLAS handle per process, packed with the device scalars every launch reads"
)]
fn build(device: &CudaDevice) -> Option<Context> {
    let api = api()?;
    // cuBLAS creates its handle on the device current for this thread, so bind before creating it.
    device.tile().bind_to_thread().ok()?;
    let mut handle: Handle = null_mut();
    // SAFETY: the handle is created here and owned by the returned context.
    let created = unsafe { (api.create)(&raw mut handle) };
    if created != 0 {
        return None;
    }
    // SAFETY: the handle is live; device pointer mode is what makes the scalars below legal.
    let mode = unsafe { (api.set_pointer_mode)(handle, POINTER_MODE_DEVICE) };
    if mode != 0 {
        destroy(api, handle);
        return None;
    }
    // SAFETY: the handle is live and the stream belongs to this device.
    let bound = unsafe { (api.set_stream)(handle, device.tile().raw_stream()) };
    if bound != 0 {
        destroy(api, handle);
        return None;
    }
    let runtime = device.runtime();
    let scalar = |value: f32| runtime.upload(vec![value]).ok();
    let (Some(alpha), Some(beta)) = (scalar(1.0), scalar(0.0)) else {
        destroy(api, handle);
        return None;
    };
    Some(Context {
        ordinal: device.ordinal(),
        stream: device.tile().raw_stream(),
        handle,
        alpha,
        beta,
        choices: Choices::new(device),
    })
}

/// Launch `product`, through the algorithm measured fastest for its shape where one was settled.
fn launch(context: &Context, product: &Product, out_type: i32, accumulate: bool) -> Result<()> {
    if !accumulate
        && let Some(algorithm) = context
            .choices
            .get((product.extents, out_type), product.pointers)
    {
        return algorithm.launch(product.pointers);
    }
    launch_default(context, product, out_type, accumulate)
}

#[expect(
    unsafe_code,
    reason = "Audited launch: the operands are live device tensors whose extents the caller checked against each other"
)]
fn launch_default(
    context: &Context,
    product: &Product,
    out_type: i32,
    accumulate: bool,
) -> Result<()> {
    let api = api().ok_or_else(|| Error::invariant("cuBLAS library closed"))?;
    let Product {
        m,
        n,
        k,
        pointers: [activations, weights, out],
        ..
    } = *product;
    let (activations, weights) = (activations as *const c_void, weights as *const c_void);
    let out = out as *mut c_void;
    // SAFETY: `alpha` and `beta` are device scalars owned by the context, the operands are the
    // caller's live buffers, and the handle's stream belongs to the same device.
    unsafe {
        let alpha = context.alpha.buffer().address() as *const c_void;
        let beta = if accumulate {
            context.alpha.buffer().address()
        } else {
            context.beta.buffer().address()
        } as *const c_void;
        // `out` is row-major `[m, n]`, which is column-major `[n, m]` with `ld = n`, so cuBLAS
        // computes the transposed product: `op(A) = weights`, `op(B) = activations`.
        let status = (api.gemm)(
            context.handle,
            OP_T,
            OP_N,
            n,
            m,
            k,
            alpha,
            weights,
            DATATYPE_BF16,
            k,
            activations,
            DATATYPE_BF16,
            k,
            beta,
            out,
            out_type,
            n,
            COMPUTE_32F,
            GEMM_DEFAULT,
        );
        (status == 0)
            .ok_or_else(|| Error::new(ErrorCode::Backend, format!("cublasGemmEx status {status}")))
    }
}

/// `out[m, n] = activations[m, k] * weights[n, k]^T`, with extents checked against the buffers.
///
/// The extents are explicit rather than read from ranks so a flat activation buffer works: the
/// cast that produces it writes flat tiles.
#[derive(Clone, Copy)]
struct Product {
    extents: [usize; GEMM_OPERANDS],
    m: i32,
    n: i32,
    k: i32,
    pointers: [u64; GEMM_OPERANDS],
}

impl Product {
    fn checked<O>(
        [m, n, k]: [usize; GEMM_OPERANDS],
        activations: Buffer<'_, Bf16>,
        weights: Buffer<'_, Bf16>,
        out: Buffer<'_, O>,
    ) -> Result<Self> {
        let extent =
            |value: usize| i32::try_from(value).map_err(|_| Error::invalid("cuBLAS extent"));
        let elements = |rows: usize, columns: usize| rows.checked_mul(columns);
        if Some(activations.len()) != elements(m, k)
            || Some(weights.len()) != elements(n, k)
            || Some(out.len()) != elements(m, n)
        {
            return Err(Error::invalid("cuBLAS operand shape"));
        }
        Ok(Self {
            extents: [m, n, k],
            m: extent(m)?,
            n: extent(n)?,
            k: extent(k)?,
            pointers: [activations.address(), weights.address(), out.address()],
        })
    }

    fn new(
        extents: [usize; GEMM_OPERANDS],
        activations: Buffer<'_, Bf16>,
        weights: Buffer<'_, Bf16>,
        out: Buffer<'_, f32>,
    ) -> Result<Self> {
        Self::checked(extents, activations, weights, out)
    }
}

/// Run `out[m, n] = activations[m, k] * weights[n, k]^T` in bf16 with f32 accumulation, with
/// `extents` `[m, n, k]`.
///
/// # Errors
/// Rejects operands whose extents disagree, or reports the driver's status.
pub fn gemm_bf16(
    device: &CudaDevice,
    extents: [usize; GEMM_OPERANDS],
    activations: Buffer<'_, Bf16>,
    weights: Buffer<'_, Bf16>,
    out: Buffer<'_, f32>,
) -> Result<()> {
    let context = required_context(device)?;
    let product = Product::new(extents, activations, weights, out)?;
    launch(&context, &product, DATATYPE_F32, false)
}

/// Run `out[m, n] = activations[m, k] * weights[n, k]^T` in bf16 with f32 accumulation and bf16
/// output, with `extents` `[m, n, k]`.
///
/// # Errors
/// Rejects operands whose extents disagree, or reports the driver's status.
pub fn gemm_bf16_out(
    device: &CudaDevice,
    extents: [usize; GEMM_OPERANDS],
    activations: Buffer<'_, Bf16>,
    weights: Buffer<'_, Bf16>,
    out: Buffer<'_, Bf16>,
) -> Result<()> {
    let context = required_context(device)?;
    let product = Product::checked(extents, activations, weights, out)?;
    launch(&context, &product, DATATYPE_BF16, false)
}

/// Vendor GEMM support for one program: the handle and the BF16 activation scratches.
///
/// The scratch is keyed by element count and allocated the first time a shape needs it, which
/// happens while a graph is being built and never while one is being captured.
pub struct Support {
    device: CudaDevice,
    context: Option<Arc<Context>>,
    activations: HashMap<usize, Allocation<bf16>>,
    cached_narrow: Option<(u64, usize)>,
    /// Whether a warmup may time the library's algorithms for a product.
    measures: bool,
}

impl Support {
    /// Have warmups time the library's algorithms for products over large weights, which adds a
    /// fraction of a second to the load.
    #[must_use]
    pub const fn measuring(mut self) -> Self {
        self.measures = true;
        self
    }

    /// Large BF16 projections use the tuning policy and the available vendor library.
    pub fn new(device: &CudaDevice) -> Self {
        Self::new_with(device, true)
    }

    /// Build the support with delegation decided by the caller, for benchmarks and tests that
    /// must not depend on the environment.
    pub fn new_with(device: &CudaDevice, enabled: bool) -> Self {
        Self {
            device: device.clone(),
            context: enabled.then(|| context_for(device)).flatten(),
            activations: HashMap::new(),
            cached_narrow: None,
            measures: false,
        }
    }

    /// Release the activation scratches; returns the bytes released.
    ///
    /// Graphs that recorded a scratch keep it alive, so this frees only what no live graph reads.
    /// A later warmup allocates afresh.
    pub fn release_scratch(&mut self) -> usize {
        let bytes = self
            .activations
            .values()
            .map(|scratch| scratch.len() * size_of::<bf16>())
            .sum();
        self.activations.clear();
        self.cached_narrow = None;
        bytes
    }

    /// Invalidate any memoized `narrow_bf16` activation buffer before non-linear writes or graph edges.
    pub const fn clear_narrow_cache(&mut self) {
        self.cached_narrow = None;
    }

    /// Whether this program delegates at all.
    pub const fn is_enabled(&self) -> bool {
        self.context.is_some()
    }

    /// Run one GEMM per delegated shape on the device stream before any graph captures it, and
    /// allocate its BF16 activation scratch.
    ///
    /// cuBLAS chooses workspace and algorithm the first time it sees a configuration, and that
    /// host-side work is rejected while a stream is capturing, so every shape a graph will record
    /// has to be exercised here first.
    ///
    /// # Errors
    /// Propagates allocation, driver or cuBLAS warmup failures.
    pub fn warm(&mut self, m: usize, weight: &Matrix<bf16>, n: usize, k: usize) -> Result<()> {
        let Some(context) = self.context.clone() else {
            return Ok(());
        };
        // Only shapes `record_dense` accepts are worth a scratch and a warmup launch.
        if !vendor_dense(m, n, k) || !m.saturating_mul(k).is_multiple_of(NARROW_GRANULE) {
            return Ok(());
        }
        let scratch = self.scratch(m.saturating_mul(k))?;
        let out = self
            .device
            .runtime()
            .zeros::<f32>(m.saturating_mul(n))
            .map_err(internal)?;
        self.warm_launch(
            &context,
            [m, n, k],
            scratch.operand(),
            tensor_buffer(weight)?,
            out.operand(),
            (DATATYPE_F32, &[false]),
        )
    }

    /// Exercise a BF16-output delegated projection shape before a graph records it.
    ///
    /// # Errors
    /// Propagates driver or cuBLAS warmup failures.
    pub fn warm_bf16(&self, m: usize, weight: &Matrix<bf16>, n: usize, k: usize) -> Result<()> {
        self.warm_bf16_typed::<bf16>([m, n, k], weight, DATATYPE_BF16)
    }

    /// Exercise a BF16-input, F32-output delegated projection shape before a graph records it.
    ///
    /// # Errors
    /// Propagates driver or cuBLAS warmup failures.
    pub fn warm_bf16_f32(&self, m: usize, weight: &Matrix<bf16>, n: usize, k: usize) -> Result<()> {
        self.warm_bf16_typed::<f32>([m, n, k], weight, DATATYPE_F32)
    }

    fn warm_bf16_typed<O: DType + Element>(
        &self,
        [m, n, k]: [usize; GEMM_OPERANDS],
        weight: &Matrix<bf16>,
        out_datatype: i32,
    ) -> Result<()> {
        let Some(context) = self.context.clone() else {
            return Ok(());
        };
        if !vendor_dense(m, n, k) {
            return Ok(());
        }
        let runtime = self.device.runtime();
        let activations = runtime
            .zeros::<bf16>(m.saturating_mul(k))
            .map_err(internal)?;
        let out = runtime.zeros::<O>(m.saturating_mul(n)).map_err(internal)?;
        self.warm_launch(
            &context,
            [m, n, k],
            activations.operand(),
            tensor_buffer(weight)?,
            out.operand(),
            (out_datatype, &[false]),
        )
    }

    fn warm_launch<O>(
        &self,
        context: &Arc<Context>,
        [m, n, k]: [usize; GEMM_OPERANDS],
        activations: Buffer<'_, Bf16>,
        weight: Buffer<'_, Bf16>,
        out: Buffer<'_, O>,
        (out_datatype, accumulates): (i32, &[bool]),
    ) -> Result<()> {
        let Ok(product) = Product::checked([m, n, k], activations, weight, out) else {
            return Ok(());
        };
        for &accumulate in accumulates {
            launch_default(context, &product, out_datatype, accumulate)?;
        }
        self.device
            .reclaim_barrier(ColdPath::tuning())
            .map_err(|error| device_error(error.to_string()))?;
        // Weights the cache holds gain a few microseconds at most, not worth the load time.
        let weight_bytes = n.saturating_mul(k).saturating_mul(size_of::<bf16>());
        let key = ([m, n, k], out_datatype);
        if self.measures
            && weight_bytes > self.device.profile()?.l2_cache_bytes as usize
            && context.choices.unsettled(key, product.pointers)
        {
            capture_trace::suspend(|| -> Result<()> {
                let keep: Vec<Owner> = [activations.owner(), weight.owner(), out.owner()]
                    .into_iter()
                    .flatten()
                    .cloned()
                    .collect();
                let op = GemmBf16 {
                    context: Arc::clone(context),
                    product,
                    out_datatype,
                    accumulate: false,
                };
                let default = self
                    .device
                    .tile()
                    .capture(|scope| scope.foreign(op, keep.clone()))?;
                context
                    .choices
                    .settle(&self.device, key, (product.pointers, &keep), &default)?;
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Warm cuBLAS for an arbitrary raw BF16 weight buffer (both `beta = 0` and `beta = 1`)
    /// without gating on `vendor_dense`, e.g., for low-rank adapter projections.
    ///
    /// # Errors
    /// Propagates driver or cuBLAS warmup failures.
    pub fn warm_bf16_buffer(
        &self,
        m: usize,
        weight: Buffer<'_, Bf16>,
        n: usize,
        k: usize,
        out_f32: bool,
    ) -> Result<()> {
        let Some(context) = self.context.clone() else {
            return Ok(());
        };
        let runtime = self.device.runtime();
        let activations = runtime
            .zeros::<bf16>(m.saturating_mul(k))
            .map_err(internal)?;
        if out_f32 {
            let out = runtime
                .zeros::<f32>(m.saturating_mul(n))
                .map_err(internal)?;
            self.warm_launch(
                &context,
                [m, n, k],
                activations.operand(),
                weight,
                out.operand(),
                (DATATYPE_F32, &[false, true]),
            )
        } else {
            let out = runtime
                .zeros::<bf16>(m.saturating_mul(n))
                .map_err(internal)?;
            self.warm_launch(
                &context,
                [m, n, k],
                activations.operand(),
                weight,
                out.operand(),
                (DATATYPE_BF16, &[false, true]),
            )
        }
    }

    /// Record `out[m, n] = input[m, k] * weight[n, k]^T` through cuBLAS when the shape is one the
    /// measurement favours, returning whether it did.
    ///
    /// # Errors
    /// Propagates launch failures; a shape that is not worth delegating is not an error.
    pub fn record_dense(
        &mut self,
        (kernels, scope): (&Kernels, &Recording<'_>),
        input: Buffer<'_, f32>,
        weight: &Matrix<bf16>,
        out: Buffer<'_, f32>,
        (m, n, k): (usize, usize, usize),
    ) -> Result<bool> {
        let Some(context) = self.context.clone() else {
            return Ok(false);
        };
        let activation_elements = m.saturating_mul(k);
        if !vendor_dense(m, n, k)
            || !activation_elements.is_multiple_of(NARROW_GRANULE)
            || input.len() != activation_elements
        {
            return Ok(false);
        }
        let scratch = self.scratch(activation_elements)?;
        let recording = scope;
        let reuse = self.cached_narrow == Some((input.address(), activation_elements));
        if !reuse {
            kernels
                .projection
                .narrow_bf16(recording, scratch.operand(), input)
                .map_err(|error| device_error(error.to_string()))?;
            self.cached_narrow = Some((input.address(), activation_elements));
        }
        if out.address() == input.address()
            || self
                .cached_narrow
                .is_some_and(|(addr, _)| out.address() == addr)
        {
            self.cached_narrow = None;
        }
        let weight = tensor_buffer(weight)?;
        let op =
            GemmBf16::new(context, [m, n, k], scratch.operand(), weight, out).map_err(internal)?;
        // The cuBLAS node is consumed during capture, so the graph holds what it reads instead.
        let keep = [Some(scratch.operand()), Some(weight)]
            .into_iter()
            .flatten()
            .filter_map(Buffer::owner)
            .chain(out.owner())
            .cloned()
            .collect::<Vec<Owner>>();
        recording
            .foreign(op, keep)
            .map_err(|error| device_error(error.to_string()))?;
        Ok(true)
    }

    /// Record `out[m, n] = input[m, k] * weight[n, k]^T` directly from BF16 activations to BF16
    /// output without intermediate narrowing scratch or copy.
    ///
    /// # Errors
    /// Propagates launch failures; a shape that is not worth delegating is not an error.
    pub fn record_dense_bf16(
        &self,
        scope: &Recording<'_>,
        input: Buffer<'_, Bf16>,
        weight: &Matrix<bf16>,
        out: Buffer<'_, Bf16>,
        extents: (usize, usize, usize),
    ) -> Result<bool> {
        self.record_dense_bf16_typed(scope, input, weight, out, extents, DATATYPE_BF16)
    }

    /// Record `out[m, n] = input[m, k] * weight[n, k]^T` directly from BF16 activations to F32
    /// output without intermediate narrowing scratch or copy.
    ///
    /// # Errors
    /// Propagates launch failures; a shape that is not worth delegating is not an error.
    pub fn record_dense_bf16_f32(
        &self,
        scope: &Recording<'_>,
        input: Buffer<'_, Bf16>,
        weight: &Matrix<bf16>,
        out: Buffer<'_, f32>,
        extents: (usize, usize, usize),
    ) -> Result<bool> {
        self.record_dense_bf16_typed(scope, input, weight, out, extents, DATATYPE_F32)
    }

    /// Record `out[m, n] = input[m, k] * weight[n, k]^T` (or accumulate when `accumulate`) for
    /// raw BF16 operands without gating on `vendor_dense`.
    ///
    /// # Errors
    /// Propagates extent or recording failures.
    pub fn record_bf16_gemm(
        &self,
        scope: &Recording<'_>,
        input: Buffer<'_, Bf16>,
        weight: Buffer<'_, Bf16>,
        out: Buffer<'_, Bf16>,
        extents: (usize, usize, usize),
        accumulate: bool,
    ) -> Result<bool> {
        self.record_raw_bf16_typed(
            scope,
            input,
            weight,
            out,
            extents,
            DATATYPE_BF16,
            accumulate,
        )
    }

    /// Record `out[m, n] = input[m, k] * weight[n, k]^T` (or accumulate when `accumulate`) for
    /// BF16 inputs and F32 output without gating on `vendor_dense`.
    ///
    /// # Errors
    /// Propagates extent or recording failures.
    pub fn record_bf16_f32_gemm(
        &self,
        scope: &Recording<'_>,
        input: Buffer<'_, Bf16>,
        weight: Buffer<'_, Bf16>,
        out: Buffer<'_, f32>,
        extents: (usize, usize, usize),
        accumulate: bool,
    ) -> Result<bool> {
        self.record_raw_bf16_typed(scope, input, weight, out, extents, DATATYPE_F32, accumulate)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Forwards recording, operands, extents, dtype, and accumulate flag"
    )]
    fn record_raw_bf16_typed<O>(
        &self,
        scope: &Recording<'_>,
        input: Buffer<'_, Bf16>,
        weight: Buffer<'_, Bf16>,
        out: Buffer<'_, O>,
        (m, n, k): (usize, usize, usize),
        out_datatype: i32,
        accumulate: bool,
    ) -> Result<bool> {
        let Some(context) = self.context.clone() else {
            return Ok(false);
        };
        if Some(input.len()) != m.checked_mul(k) || Some(out.len()) != m.checked_mul(n) {
            return Ok(false);
        }
        let product = Product::checked([m, n, k], input, weight, out).map_err(internal)?;
        let op = GemmBf16 {
            context,
            product,
            out_datatype,
            accumulate,
        };
        let keep = [input.owner(), weight.owner(), out.owner()]
            .into_iter()
            .flatten()
            .cloned()
            .collect::<Vec<Owner>>();
        scope
            .foreign(op, keep)
            .map_err(|error| device_error(error.to_string()))?;
        Ok(true)
    }

    fn record_dense_bf16_typed<O>(
        &self,
        scope: &Recording<'_>,
        input: Buffer<'_, Bf16>,
        weight: &Matrix<bf16>,
        out: Buffer<'_, O>,
        (m, n, k): (usize, usize, usize),
        out_datatype: i32,
    ) -> Result<bool> {
        let Some(context) = self.context.clone() else {
            return Ok(false);
        };
        if !vendor_dense(m, n, k)
            || Some(input.len()) != m.checked_mul(k)
            || Some(out.len()) != m.checked_mul(n)
        {
            return Ok(false);
        }
        let weight = tensor_buffer(weight)?;
        let product = Product::checked([m, n, k], input, weight, out).map_err(internal)?;
        let op = GemmBf16 {
            context,
            product,
            out_datatype,
            accumulate: false,
        };
        let keep = [input.owner(), weight.owner(), out.owner()]
            .into_iter()
            .flatten()
            .cloned()
            .collect::<Vec<Owner>>();
        scope
            .foreign(op, keep)
            .map_err(|error| device_error(error.to_string()))?;
        Ok(true)
    }

    /// The BF16 activation scratch of `elements`, allocated the first time a shape needs it.
    fn scratch(&mut self, elements: usize) -> Result<Allocation<bf16>> {
        if let Some(scratch) = self.activations.get(&elements) {
            return Ok(scratch.clone());
        }
        let scratch = self
            .device
            .runtime()
            .zeros::<bf16>(elements)
            .map_err(internal)?;
        self.activations.insert(elements, scratch.clone());
        Ok(scratch)
    }
}

fn internal(error: impl Display) -> Error {
    device_error(error.to_string())
}

/// A bf16 projection that can be recorded into a captured graph.
///
/// The launch takes `alpha` and `beta` from device memory: anything read from the host while the
/// stream captures would be frozen into the graph.
pub struct GemmBf16 {
    context: Arc<Context>,
    product: Product,
    out_datatype: i32,
    accumulate: bool,
}

impl GemmBf16 {
    /// Describe `out[m, n] = activations[m, k] * weights[n, k]^T` for `extents` `[m, n, k]`.
    ///
    /// # Errors
    /// Rejects operands whose element counts disagree with the extents.
    pub fn new(
        context: Arc<Context>,
        extents: [usize; GEMM_OPERANDS],
        activations: Buffer<'_, Bf16>,
        weights: Buffer<'_, Bf16>,
        out: Buffer<'_, f32>,
    ) -> Result<Self> {
        Ok(Self {
            context,
            product: Product::new(extents, activations, weights, out)?,
            out_datatype: DATATYPE_F32,
            accumulate: false,
        })
    }
}

impl Foreign for GemmBf16 {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        // A handle belongs to the device it was created on and launches on the stream it was bound
        // to. Recording it into a graph on another stream would place the GEMM outside that graph's
        // dependencies, so refuse rather than launch into the wrong stream.
        if stream != self.context.stream.cast() {
            return Err(Error::invalid(format!(
                "cuBLAS projection for device {} was built for a different stream than this context",
                self.context.ordinal
            )));
        }
        launch(
            &self.context,
            &self.product,
            self.out_datatype,
            self.accumulate,
        )
    }

    fn trace(&self) -> Option<ForeignTrace> {
        let [m, n, k] = self.product.extents;
        Some(ForeignTrace {
            name: "cublas::gemm_bf16",
            scalars: vec![
                u64::try_from(m).unwrap_or(u64::MAX),
                u64::try_from(n).unwrap_or(u64::MAX),
                u64::try_from(k).unwrap_or(u64::MAX),
                u64::from(self.out_datatype.cast_unsigned()),
                u64::from(self.accumulate),
            ],
        })
    }
}
