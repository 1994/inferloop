//! FP8 channel projections through cuBLASLt with the existing quantization.
//! Scalar matrix scales stay one; the exact per-token/per-channel factors are applied afterwards.
//! Descriptors and workspace-bounded algorithms are warmed before graph capture. Native kernels
//! remain the fallback for an absent library, unsupported shape or failed exact tuning gate.
use crate::device::device_error;
use crate::device::toolkit_paths::{LibraryProbeStatus, open_toolkit_library};
use crate::device::{ColdPath, CudaDevice};
use crate::kernel_source::runtime::Allocation;
use infer_core::Error;
use infer_core::ErrorCode;
use infer_core::Result;
use infer_cuda_kernels::contract::{
    Bf16, Buffer, Foreign, ForeignTrace, Fp8, Kernels, Owner, Recording,
};
use serde::{Deserialize, Serialize};
use std::ops::Deref;
use std::ptr::null_mut;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::c_void,
    sync::{Arc, Mutex, OnceLock},
};

type Handle = *mut c_void;
/// The driver's opaque stream handle, as the Lt ABI takes it.
type Stream = *mut c_void;
const SUCCESS: i32 = 0;
const OP_N: i32 = 0;
const OP_T: i32 = 1;
const COMPUTE_F32: i32 = 68;
const TYPE_F32: i32 = 0;
const TYPE_BF16: i32 = 14;
const TYPE_E4M3: i32 = 28;
const TRANSA: i32 = 3;
const TRANSB: i32 = 4;
const FAST_ACCUM: i32 = 25;
const A_SCALE_POINTER: i32 = 17;
const B_SCALE_POINTER: i32 = 18;
const VEC128_32F: i32 = 4;
const BLK128X128_32F: i32 = 5;
const A_SCALE_MODE: i32 = 31;
const B_SCALE_MODE: i32 = 32;
const SCALAR_F32: i32 = 0;
const ALGO_ID: i32 = 0;
const ALGO_TILE: i32 = 1;
const ALGO_SPLIT_K: i32 = 2;
const ALGO_REDUCTION: i32 = 3;
const ALGO_SWIZZLE: i32 = 4;
const ALGO_CUSTOM: i32 = 5;
const ALGO_STAGES: i32 = 6;
const ALGO_INNER: i32 = 7;
const ALGO_CLUSTER: i32 = 8;
const MAX_WORKSPACE: i32 = 1;
// cublasLtMatmulPreferenceAttributes_t: uint32 minimum A/B/C/D pointer alignments.
const MIN_ALIGNMENTS: [i32; 4] = [5, 6, 7, 8];
const ALIGNMENT: u32 = 256;
/// Largest Lt workspace one captured FP8 GEMM may own; bigger candidates keep the native kernel.
const MAX_WORKSPACE_BYTES: usize = 32 << 20;
const HEURISTIC_COUNT: usize = 8;
const ALGO_WORDS: usize = 8;
const HEURISTIC_RESERVED: usize = 4;
const MATRIX_LAYOUTS: usize = 4;
pub const GEMM_RANK: usize = 3;
/// Device pointers of one GEMM: input, weight and output.
const GEMM_OPERANDS: usize = 3;

/// Transcribed from CUDA 13.4 cublasLt.h: `cublasLtMatmulAlgo_t` has eight uint64 words.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Algo {
    data: [u64; ALGO_WORDS],
}
/// Transcribed from `cublasLtMatmulHeuristicResult_t`, including the four reserved ints.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Heuristic {
    algo: Algo,
    workspace: usize,
    state: i32,
    waves: f32,
    reserved: [i32; HEURISTIC_RESERVED],
}
const _: [(); 64] = [(); size_of::<Algo>()];
const _: [(); 96] = [(); size_of::<Heuristic>()];

type Create = unsafe extern "C" fn(*mut Handle) -> i32;
type Destroy = unsafe extern "C" fn(Handle) -> i32;
type DescCreate = unsafe extern "C" fn(*mut Handle, i32, i32) -> i32;
type SetAttribute = unsafe extern "C" fn(Handle, i32, *const c_void, usize) -> i32;
type LayoutCreate = unsafe extern "C" fn(*mut Handle, i32, u64, u64, i64) -> i32;
type Query = unsafe extern "C" fn(
    Handle,
    Handle,
    Handle,
    Handle,
    Handle,
    Handle,
    Handle,
    i32,
    *mut Heuristic,
    *mut i32,
) -> i32;
type Matmul = unsafe extern "C" fn(
    Handle,
    Handle,
    *const c_void,
    *const c_void,
    Handle,
    *const c_void,
    Handle,
    *const c_void,
    *const c_void,
    Handle,
    *mut c_void,
    Handle,
    *const Algo,
    *mut c_void,
    usize,
    Stream,
) -> i32;

// Official cublasLt.h signatures. Opaque Algo bytes remain process-local only.
type Version = unsafe extern "C" fn() -> usize;
type AlgoGet = unsafe extern "C" fn(*const Algo, i32, *mut c_void, usize, *mut usize) -> i32;
type AlgoSet = unsafe extern "C" fn(*mut Algo, i32, *const c_void, usize) -> i32;
type AlgoInit = unsafe extern "C" fn(Handle, i32, i32, i32, i32, i32, i32, i32, *mut Algo) -> i32;
type AlgoCheck = unsafe extern "C" fn(
    Handle,
    Handle,
    Handle,
    Handle,
    Handle,
    Handle,
    *const Algo,
    *mut Heuristic,
) -> i32;
/// SDK algorithm attributes use i32 for ID/split-K, u32 for tile/reduction/swizzle/
/// custom/stages and u16 for inner/cluster shape. Never serialize the opaque Algo ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AlgorithmConfig {
    pub id: i32,
    pub tile: u32,
    pub split_k: i32,
    pub reduction: u32,
    pub swizzle: u32,
    pub custom: u32,
    pub stages: u32,
    pub inner: u16,
    pub cluster: u16,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LibraryIdentity {
    pub lt_version: usize,
    pub cudart_version: usize,
}
struct Api {
    _library: libloading::Library,
    create: Create,
    destroy: Destroy,
    desc_create: DescCreate,
    desc_destroy: Destroy,
    desc_set: SetAttribute,
    layout_create: LayoutCreate,
    layout_destroy: Destroy,
    pref_create: Create,
    pref_destroy: Destroy,
    pref_set: SetAttribute,
    query: Query,
    matmul: Matmul,
    version: Version,
    cudart_version: Version,
    algo_get: AlgoGet,
    algo_set: AlgoSet,
    algo_init: AlgoInit,
    algo_check: AlgoCheck,
}
static PROBE: OnceLock<LibraryProbeStatus> = OnceLock::new();

#[expect(
    unsafe_code,
    reason = "Audited loader opens cuBLASLt using discovered toolkit paths and keeps the library alive"
)]
fn open_library() -> Option<libloading::Library> {
    let (library, status) = open_toolkit_library(
        "cublasLt",
        cfg_select! {
            target_os = "windows" => &["cublasLt64_13.dll", "cublasLt64_12.dll"],
            _ => &["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"],
        },
        |path| {
            // SAFETY: The SDK call uses a discovered or linker-resolved cuBLASLt shared library.
            unsafe { libloading::Library::new(path) }
        },
    );
    let _ = PROBE.set(status);
    library
}

#[expect(
    unsafe_code,
    reason = "Audited loader resolves documented CUDA 13 Lt signatures and keeps the library alive"
)]
fn load() -> Option<Api> {
    let library = open_library()?;
    macro_rules! take {
        ($name:literal, $ty:ty) => {
            // SAFETY: The SDK call uses live lifetime-owned handles and pointers with the declared header ABI.
            unsafe { *library.get::<$ty>($name).ok()? }
        };
    }
    Some(Api {
        create: take!(b"cublasLtCreate", Create),
        destroy: take!(b"cublasLtDestroy", Destroy),
        desc_create: take!(b"cublasLtMatmulDescCreate", DescCreate),
        desc_destroy: take!(b"cublasLtMatmulDescDestroy", Destroy),
        desc_set: take!(b"cublasLtMatmulDescSetAttribute", SetAttribute),
        layout_create: take!(b"cublasLtMatrixLayoutCreate", LayoutCreate),
        layout_destroy: take!(b"cublasLtMatrixLayoutDestroy", Destroy),
        pref_create: take!(b"cublasLtMatmulPreferenceCreate", Create),
        pref_destroy: take!(b"cublasLtMatmulPreferenceDestroy", Destroy),
        pref_set: take!(b"cublasLtMatmulPreferenceSetAttribute", SetAttribute),
        query: take!(b"cublasLtMatmulAlgoGetHeuristic", Query),
        matmul: take!(b"cublasLtMatmul", Matmul),
        version: take!(b"cublasLtGetVersion", Version),
        cudart_version: take!(b"cublasLtGetCudartVersion", Version),
        algo_get: take!(b"cublasLtMatmulAlgoConfigGetAttribute", AlgoGet),
        algo_set: take!(b"cublasLtMatmulAlgoConfigSetAttribute", AlgoSet),
        algo_init: take!(b"cublasLtMatmulAlgoInit", AlgoInit),
        algo_check: take!(b"cublasLtMatmulAlgoCheck", AlgoCheck),
        _library: library,
    })
}
fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(load).as_ref()
}

/// Whether cuBLASLt can be used on this host.
pub fn available() -> bool {
    api().is_some()
}

/// Resolution details from probing `libcublasLt.so` on this host.
pub fn probe_status() -> LibraryProbeStatus {
    let _ = api();
    PROBE.get().cloned().unwrap_or_else(|| LibraryProbeStatus {
        name: "cublasLt",
        available: false,
        resolved_path: None,
        searched_dirs: Vec::new(),
        error: Some("cublasLt probe did not initialize".to_owned()),
    })
}
fn error(message: impl Into<String>) -> Error {
    device_error(message.into())
}
fn status(code: i32, operation: &str) -> Result<()> {
    (code == SUCCESS).ok_or_else(|| error(format!("cuBLASLt {operation} status {code}")))
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Shape {
    m: usize,
    n: usize,
    k: usize,
}

/// One row-major product `output[m, n] = input[m, k] · weight[n, k]ᵀ`, the only form the Lt
/// layouts below describe.
#[derive(Clone, Copy)]
pub struct Gemm<'a> {
    pub input: Buffer<'a, Fp8>,
    pub weight: Buffer<'a, Fp8>,
    pub output: Buffer<'a, f32>,
    /// `[m, n, k]`.
    pub extents: [usize; GEMM_RANK],
}
impl Gemm<'_> {
    fn shape(&self) -> Result<Shape> {
        let [m, n, k] = self.extents;
        if m == 0 || n == 0 || k == 0 {
            return Err(error("vendor FP8 zero extent"));
        }
        let elements = |rows: usize, columns: usize| {
            rows.checked_mul(columns)
                .ok_or_else(|| error("vendor FP8 extent overflow"))
        };
        if self.input.len() != elements(m, k)?
            || self.weight.len() != elements(n, k)?
            || self.output.len() != elements(m, n)?
        {
            return Err(error("vendor FP8 operand extents"));
        }
        Ok(Shape { m, n, k })
    }

    const fn pointers(&self) -> [u64; GEMM_OPERANDS] {
        [
            self.input.address(),
            self.weight.address(),
            self.output.address(),
        ]
    }

    /// Pin a single alignment class in the preference and guard every pointer at record time,
    /// so a shape warmed on a 256-byte allocation cannot be reused accidentally on a
    /// less-aligned arena row alias.
    fn aligned(&self) -> bool {
        self.pointers()
            .into_iter()
            .all(|pointer| pointer.is_multiple_of(u64::from(ALIGNMENT)))
    }
}

/// What a graph replaying a recorded call must keep alive.
fn owners<const N: usize>(buffers: [Option<&Owner>; N]) -> Vec<Owner> {
    buffers.into_iter().flatten().cloned().collect()
}
struct Context {
    api: &'static Api,
    device: CudaDevice,
    handle: Handle,
    ordinal: usize,
    stream: Stream,
    calls: Mutex<()>,
    #[cfg(test)]
    heuristic_queries: AtomicUsize,
}
#[expect(
    unsafe_code,
    reason = "An Lt handle and its CUDA stream are device-scoped; calls are mutex serialized and stream validated"
)]
// SAFETY: The device is lifetime-owned; handle calls are serialized, and every launch binds and checks its context/stream.
unsafe impl Send for Context {}
#[expect(
    unsafe_code,
    reason = "Immutable device context metadata; only Lt entry points touch the handle under the calls mutex"
)]
// SAFETY: The device is lifetime-owned; handle calls are serialized, and every launch binds and checks its context/stream.
unsafe impl Sync for Context {}
impl Drop for Context {
    #[expect(
        unsafe_code,
        reason = "Audited teardown destroys the uniquely owned Lt handle after captured program use ends"
    )]
    fn drop(&mut self) {
        if let Err(error) = self.device.tile().bind_to_thread() {
            tracing::warn!(target: "infer::cuda", %error, "cuBLASLt teardown could not bind its context");
        }
        // SAFETY: The SDK call uses live lifetime-owned handles and pointers with the declared header ABI.
        unsafe {
            (self.api.destroy)(self.handle);
        }
    }
}
#[expect(
    unsafe_code,
    reason = "Audited creation binds the owning device and queries the existing stream context without launching kernels"
)]
fn context(device: &CudaDevice) -> Option<Arc<Context>> {
    if !device.target().supports_compute(infer_ir::DType::Fp8E4M3) {
        return None;
    }
    let api = api()?;
    device.tile().bind_to_thread().ok()?;
    let stream = device.tile().raw_stream();
    let mut handle = null_mut();
    // SAFETY: The SDK call uses live lifetime-owned handles and pointers with the declared header ABI.
    if unsafe { (api.create)(&raw mut handle) } != SUCCESS {
        return None;
    }
    Some(Arc::new(Context {
        api,
        device: device.clone(),
        handle,
        ordinal: device.ordinal(),
        stream,
        calls: Mutex::new(()),
        #[cfg(test)]
        heuristic_queries: AtomicUsize::new(0),
    }))
}
/// Reject operands allocated outside this device's context before the Lt launch.
fn same_context(context: &Context, pointer: u64) -> Result<()> {
    context
        .device
        .tile()
        .check_operand(pointer)
        .map_err(|report| {
            error(format!(
                "vendor FP8 operand is outside device {} context: {report}",
                context.ordinal
            ))
        })
}
struct Descriptors {
    api: &'static Api,
    desc: Handle,
    layouts: [Handle; MATRIX_LAYOUTS],
}
#[expect(
    unsafe_code,
    reason = "Descriptors are immutable except serialized scale pointers updated immediately before matmul"
)]
// SAFETY: Handle calls and descriptor scale-pointer updates are mutex serialized while Arc owners keep handles live.
unsafe impl Send for Descriptors {}
#[expect(
    unsafe_code,
    reason = "Descriptors are shared only through Arc with serialized scale-pointer updates under Context::calls"
)]
// SAFETY: Handle calls and descriptor scale-pointer updates are mutex serialized while Arc owners keep handles live.
unsafe impl Sync for Descriptors {}
impl Drop for Descriptors {
    #[expect(
        unsafe_code,
        reason = "Audited teardown destroys each created descriptor exactly once"
    )]
    fn drop(&mut self) {
        // SAFETY: The SDK call uses live lifetime-owned handles and pointers with the declared header ABI.
        for layout in self.layouts {
            if !layout.is_null() {
                // SAFETY: Each nonnull layout was created by this API and is destroyed exactly once.
                unsafe {
                    (self.api.layout_destroy)(layout);
                }
            }
        }
        if !self.desc.is_null() {
            // SAFETY: The descriptor was created by this API and no graph retains this final owner.
            unsafe {
                (self.api.desc_destroy)(self.desc);
            }
        }
    }
}
/// Diagnostic/tuning graph owners: captures are destroyed before this owner field.
pub struct CaptureOwner {
    _context: Arc<Context>,
    _prepared: Arc<Prepared>,
}
struct Prepared {
    descriptors: Arc<Descriptors>,
    algo: Algo,
    /// Bytes the algorithm requires from the shared Lt workspace.
    workspace: usize,
}
impl Deref for Prepared {
    type Target = Descriptors;
    fn deref(&self) -> &Descriptors {
        &self.descriptors
    }
}
#[expect(
    unsafe_code,
    reason = "SDK typed algorithm getters copy scalar attributes into ABI-matching live stack slots"
)]
fn algorithm_config(api: &Api, algo: &Algo) -> Result<AlgorithmConfig> {
    fn get<T: Default>(api: &Api, algo: &Algo, attribute: i32) -> Result<T> {
        let mut value = T::default();
        let mut written = 0;
        // SAFETY: Attribute callers provide the exact cublasLt.h scalar type and length.
        status(
            // SAFETY: This single SDK call uses live lifetime-owned handles and pointers with the declared CUDA header ABI.
            unsafe {
                (api.algo_get)(
                    algo,
                    attribute,
                    (&raw mut value).cast(),
                    size_of::<T>(),
                    &raw mut written,
                )
            },
            "algorithm get",
        )?;
        if written != size_of::<T>() {
            return Err(error("Lt algorithm attribute size"));
        }
        Ok(value)
    }
    Ok(AlgorithmConfig {
        id: get(api, algo, ALGO_ID)?,
        tile: get(api, algo, ALGO_TILE)?,
        split_k: get(api, algo, ALGO_SPLIT_K)?,
        reduction: get(api, algo, ALGO_REDUCTION)?,
        swizzle: get(api, algo, ALGO_SWIZZLE)?,
        custom: get(api, algo, ALGO_CUSTOM)?,
        stages: get(api, algo, ALGO_STAGES)?,
        inner: get(api, algo, ALGO_INNER)?,
        cluster: get(api, algo, ALGO_CLUSTER)?,
    })
}
#[expect(
    unsafe_code,
    reason = "SDK typed algorithm init/set reconstructs a config only for the current device and library"
)]
fn restore_algorithm(context: &Context, config: AlgorithmConfig) -> Result<Algo> {
    fn set<T: Copy>(api: &Api, algo: &mut Algo, attribute: i32, value: T) -> Result<()> {
        // SAFETY: Values use the SDK scalar type and are copied synchronously.
        status(
            // SAFETY: This single SDK call uses live lifetime-owned handles and pointers with the declared CUDA header ABI.
            unsafe { (api.algo_set)(algo, attribute, (&raw const value).cast(), size_of::<T>()) },
            "algorithm set",
        )
    }
    let api = context.api;
    let mut algo = Algo::default();
    // SAFETY: Descriptor compute, scale and all matrix types match the initialized FP8 layouts.
    status(
        // SAFETY: This single SDK call uses live lifetime-owned handles and pointers with the declared CUDA header ABI.
        unsafe {
            (api.algo_init)(
                context.handle,
                COMPUTE_F32,
                TYPE_F32,
                TYPE_E4M3,
                TYPE_E4M3,
                TYPE_F32,
                TYPE_F32,
                config.id,
                &raw mut algo,
            )
        },
        "algorithm init",
    )?;
    set(api, &mut algo, ALGO_TILE, config.tile)?;
    set(api, &mut algo, ALGO_SPLIT_K, config.split_k)?;
    set(api, &mut algo, ALGO_REDUCTION, config.reduction)?;
    set(api, &mut algo, ALGO_SWIZZLE, config.swizzle)?;
    set(api, &mut algo, ALGO_CUSTOM, config.custom)?;
    set(api, &mut algo, ALGO_STAGES, config.stages)?;
    set(api, &mut algo, ALGO_INNER, config.inner)?;
    set(api, &mut algo, ALGO_CLUSTER, config.cluster)?;
    Ok(algo)
}
#[expect(
    unsafe_code,
    reason = "Audited scalar attribute values match cublasLt.h and are copied synchronously by the API"
)]
fn set<T: Copy>(api: &Api, desc: Handle, attr: i32, value: T) -> Result<()> {
    status(
        // SAFETY: The SDK call uses live lifetime-owned handles and pointers with the declared header ABI.
        unsafe { (api.desc_set)(desc, attr, (&raw const value).cast(), size_of::<T>()) },
        "attribute",
    )
}
#[expect(
    unsafe_code,
    reason = "Audited raw launch uses shape-validated live buffers and serialized scale-pointer updates"
)]
fn launch(
    context: &Context,
    prepared: &Prepared,
    [input, weight, output]: [u64; GEMM_OPERANDS],
    scale_ptrs: Option<[u64; 2]>,
    (workspace, workspace_bytes): (u64, usize),
) -> Result<()> {
    let _guard = context
        .calls
        .lock()
        .map_err(|_| error("vendor FP8 handle mutex"))?;
    if let Some([a_scale, b_scale]) = scale_ptrs {
        set(
            context.api,
            prepared.desc,
            A_SCALE_POINTER,
            a_scale as *const c_void,
        )?;
        set(
            context.api,
            prepared.desc,
            B_SCALE_POINTER,
            b_scale as *const c_void,
        )?;
    }
    // HOST scalar mode copies these constants into the captured launch parameters. The
    // standalone 32-case pilot verified this mode in CUDA graphs; no host pointer is retained.
    let alpha = 1.0_f32;
    let beta = 0.0_f32;
    status(
        // SAFETY: The SDK call uses live lifetime-owned handles and pointers with the declared header ABI.
        unsafe {
            (context.api.matmul)(
                context.handle,
                prepared.desc,
                (&raw const alpha).cast(),
                weight as *const c_void,
                prepared.layouts[0],
                input as *const c_void,
                prepared.layouts[1],
                (&raw const beta).cast(),
                output as *const c_void,
                prepared.layouts[2],
                output as *mut c_void,
                prepared.layouts[3],
                &raw const prepared.algo,
                workspace as *mut c_void,
                workspace_bytes,
                context.stream,
            )
        },
        "matmul",
    )
}

fn make_descriptors_with_scales(
    context: &Context,
    shape: Shape,
    (a_scale_mode, b_scale_mode): (i32, i32),
    scale_ptrs: Option<[u64; 2]>,
    output_dtype: i32,
    fast_accum: bool,
) -> Result<Arc<Descriptors>> {
    let api = context.api;
    let result =
        typed_descriptors_with_accum(context, shape, (TYPE_E4M3, output_dtype), fast_accum)?;
    set(api, result.desc, A_SCALE_MODE, a_scale_mode)?;
    set(api, result.desc, B_SCALE_MODE, b_scale_mode)?;
    if let Some([a_scale, b_scale]) = scale_ptrs {
        set(api, result.desc, A_SCALE_POINTER, a_scale as *const c_void)?;
        set(api, result.desc, B_SCALE_POINTER, b_scale as *const c_void)?;
    }
    Ok(Arc::new(result))
}

fn make_descriptors(context: &Context, shape: Shape) -> Result<Arc<Descriptors>> {
    make_descriptors_with_scales(
        context,
        shape,
        (SCALAR_F32, SCALAR_F32),
        None,
        TYPE_F32,
        false,
    )
}

/// Descriptors of the row-major product over `operand` weights and activations into `output`,
/// accumulating in F32.
fn typed_descriptors(context: &Context, shape: Shape, dtypes: (i32, i32)) -> Result<Descriptors> {
    typed_descriptors_with_accum(context, shape, dtypes, false)
}

/// Descriptors of the row-major product over `operand` weights and activations into `output`,
/// accumulating in F32 with explicit `FAST_ACCUM` control.
#[expect(
    unsafe_code,
    reason = "Audited SDK descriptors match the documented T/N layouts and exact F32 accumulation contract"
)]
fn typed_descriptors_with_accum(
    context: &Context,
    shape: Shape,
    (operand, output): (i32, i32),
    fast_accum: bool,
) -> Result<Descriptors> {
    let api = context.api;
    let mut result = Descriptors {
        api,
        desc: null_mut(),
        layouts: [null_mut(); MATRIX_LAYOUTS],
    };
    status(
        // SAFETY: The SDK call uses live lifetime-owned handles and pointers with the declared header ABI.
        unsafe { (api.desc_create)(&raw mut result.desc, COMPUTE_F32, TYPE_F32) },
        "desc create",
    )?;
    set(api, result.desc, TRANSA, OP_T)?;
    set(api, result.desc, TRANSB, OP_N)?;
    set(api, result.desc, FAST_ACCUM, i8::from(fast_accum))?;
    for (index, (dtype, rows, columns, stride)) in [
        (operand, shape.k, shape.n, shape.k),
        (operand, shape.k, shape.m, shape.k),
        (output, shape.n, shape.m, shape.n),
        (output, shape.n, shape.m, shape.n),
    ]
    .into_iter()
    .enumerate()
    {
        status(
            // SAFETY: The SDK call uses live lifetime-owned handles and pointers with the declared header ABI.
            unsafe {
                (api.layout_create)(
                    &raw mut result.layouts[index],
                    dtype,
                    u64::try_from(rows).map_err(|e| error(e.to_string()))?,
                    u64::try_from(columns).map_err(|e| error(e.to_string()))?,
                    i64::try_from(stride).map_err(|e| error(e.to_string()))?,
                )
            },
            "layout create",
        )?;
    }
    Ok(result)
}
fn heuristic_candidates(context: &Context, descriptors: &Descriptors) -> Result<Vec<Heuristic>> {
    heuristic_candidates_with_workspace(context, descriptors, 0_u64)
}

#[expect(
    unsafe_code,
    reason = "Audited SDK preference and heuristic query use typed alignment and workspace attributes"
)]
fn heuristic_candidates_with_workspace(
    context: &Context,
    descriptors: &Descriptors,
    max_workspace: u64,
) -> Result<Vec<Heuristic>> {
    let api = context.api;
    let mut preference = null_mut();
    status(
        // SAFETY: The SDK call uses live lifetime-owned handles and pointers with the declared header ABI.
        unsafe { (api.pref_create)(&raw mut preference) },
        "preference create",
    )?;
    // SAFETY: The SDK call uses live lifetime-owned handles and pointers with the declared header ABI.
    let mut pref_status = unsafe {
        (api.pref_set)(
            preference,
            MAX_WORKSPACE,
            (&raw const max_workspace).cast(),
            size_of::<u64>(),
        )
    };
    let minimum_alignment = ALIGNMENT;
    for attr in MIN_ALIGNMENTS {
        if pref_status != SUCCESS {
            break;
        }
        // SAFETY: The SDK call uses live lifetime-owned handles and pointers with the declared header ABI.
        pref_status = unsafe {
            (api.pref_set)(
                preference,
                attr,
                (&raw const minimum_alignment).cast(),
                size_of::<u32>(),
            )
        };
    }
    let mut candidates = [Heuristic::default(); HEURISTIC_COUNT];
    let mut count = 0_i32;
    let requested = i32::try_from(HEURISTIC_COUNT).map_err(|e| error(e.to_string()))?;
    let query = if pref_status == SUCCESS {
        // Count actual SDK query attempts on this specific handle, including SDK rejections.
        #[cfg(test)]
        context.heuristic_queries.fetch_add(1, Ordering::Relaxed);
        // SAFETY: The SDK call uses live lifetime-owned handles and pointers with the declared header ABI.
        unsafe {
            (api.query)(
                context.handle,
                descriptors.desc,
                descriptors.layouts[0],
                descriptors.layouts[1],
                descriptors.layouts[2],
                descriptors.layouts[3],
                preference,
                requested,
                candidates.as_mut_ptr(),
                &raw mut count,
            )
        }
    } else {
        pref_status
    };
    // SAFETY: The SDK call uses live lifetime-owned handles and pointers with the declared header ABI.
    unsafe {
        (api.pref_destroy)(preference);
    }
    if query == SUCCESS {
        Ok(candidates
            .into_iter()
            .take(usize::try_from(count).unwrap_or_default())
            .collect())
    } else {
        Ok(Vec::new())
    }
}

/// Kernel a shape uses by default once the library has been asked.
#[derive(Clone, Copy, Debug)]
pub enum ShapeDefault {
    /// The library's first usable algorithm.
    Library(AlgorithmConfig),
    /// The library offers nothing usable, so the native kernels remain.
    Native,
}

/// Descriptor owners must be retained beside all graphs that captured this support.
pub struct Support {
    device: CudaDevice,
    context: Option<Arc<Context>>,
    prepared: BTreeMap<Shape, Arc<Prepared>>,
    algorithms: BTreeMap<(Shape, AlgorithmConfig), Arc<Prepared>>,
    available: BTreeMap<Shape, Vec<AlgorithmConfig>>,
    /// What each `[M, N, K]` settled on.
    defaults: BTreeMap<[usize; GEMM_RANK], ShapeDefault>,
    /// The epilogue that applies the channel factors the Lt GEMM leaves at one.
    kernels: Arc<Kernels>,
    /// Lt workspace shared by every captured algorithm, grown to the largest requirement.
    scratch: Option<(Allocation<u8>, usize)>,
    rejected: BTreeSet<Shape>,
    block_fp8: block_fp8::State,
}
impl Support {
    pub(crate) fn new_with(device: &CudaDevice, enabled: bool) -> Self {
        Self {
            device: device.clone(),
            context: enabled.then(|| context(device)).flatten(),
            prepared: BTreeMap::new(),
            algorithms: BTreeMap::new(),
            available: BTreeMap::new(),
            defaults: BTreeMap::new(),
            kernels: device.kernels(),
            scratch: None,
            rejected: BTreeSet::new(),
            block_fp8: block_fp8::State::new(device.ordinal()),
        }
    }

    pub(crate) fn verify_block_support(&mut self) -> bool {
        self.block_fp8
            .verify_support(
                self.context.as_ref(),
                &self.device,
                &self.kernels,
                &mut self.scratch,
            )
            .supports_any()
    }

    pub(crate) fn verify_block_f32_support(&mut self) -> bool {
        self.block_fp8
            .verify_support(
                self.context.as_ref(),
                &self.device,
                &self.kernels,
                &mut self.scratch,
            )
            .supports_f32()
    }

    pub(crate) fn verify_block_bf16_support(&mut self) -> bool {
        self.block_fp8
            .verify_support(
                self.context.as_ref(),
                &self.device,
                &self.kernels,
                &mut self.scratch,
            )
            .supports_bf16()
    }

    pub(crate) fn prepare_block(&mut self, gemm: BlockGemm<'_>) -> Result<bool> {
        self.block_fp8.prepare(
            self.context.as_ref(),
            &self.device,
            &self.kernels,
            &mut self.scratch,
            gemm,
        )
    }

    pub(crate) fn can_record_block_shape(
        &self,
        extents: [usize; GEMM_RANK],
        bf16_output: bool,
    ) -> bool {
        self.block_fp8
            .can_record_shape(self.scratch.as_ref(), extents, bf16_output)
    }

    /// Time the Hopper tile kernels against `cublasLt` on a synthetic product of `extents`.
    pub(crate) fn compare_block(&mut self, extents: [usize; GEMM_RANK]) -> Result<BlockComparison> {
        self.block_fp8.compare(
            self.context.as_ref(),
            &self.device,
            &self.kernels,
            &mut self.scratch,
            extents,
        )
    }

    /// Whether a Hopper tile kernel, not `cublasLt`, computes the BF16 block product of this shape.
    pub(crate) fn uses_block_tile(&self, extents: [usize; GEMM_RANK]) -> bool {
        self.block_fp8.uses_tile(extents)
    }

    pub(crate) fn can_record_block(&self, gemm: BlockGemm<'_>) -> bool {
        self.block_fp8.can_record(self.scratch.as_ref(), gemm)
    }

    pub(crate) fn record_block(
        &self,
        recording: &Recording<'_>,
        gemm: BlockGemm<'_>,
    ) -> Result<bool> {
        self.block_fp8.record(
            self.context.as_ref(),
            self.scratch.as_ref(),
            recording,
            gemm,
        )
    }

    pub(crate) const fn is_enabled(&self) -> bool {
        self.context.is_some()
    }

    /// Select and execute a zero-workspace algorithm before any Scope starts capture.
    /// Metadata is cached by full M/N/K, independently of checkpoint weight identity.
    pub(crate) fn prepare(&mut self, gemm: Gemm<'_>) -> Result<bool> {
        let shape = gemm.shape()?;
        if self.prepared.contains_key(&shape) {
            return Ok(true);
        }
        let Some(config) = self.prepare_default(gemm)? else {
            return Ok(false);
        };
        if let Some(prepared) = self.algorithms.get(&(shape, config)).cloned() {
            self.prepared.insert(shape, prepared);
            return Ok(true);
        }
        Ok(false)
    }
    #[expect(
        unsafe_code,
        reason = "SDK version functions are pure scalar queries on the lifetime-owned library"
    )]
    pub(crate) fn library_identity(&self) -> Option<LibraryIdentity> {
        if !self.is_enabled() {
            return None;
        }
        let api = self.context.as_ref()?.api;
        let identity = LibraryIdentity {
            // SAFETY: The SDK call uses live lifetime-owned handles and pointers with the declared header ABI.
            lt_version: unsafe { (api.version)() },
            // SAFETY: This pure SDK version query borrows the lifetime-owned loaded library.
            cudart_version: unsafe { (api.cudart_version)() },
        };
        (identity.lt_version > 0 && identity.cudart_version > 0).then_some(identity)
    }
    pub(crate) fn capture_owner(
        &self,
        shape: [usize; GEMM_RANK],
        config: AlgorithmConfig,
    ) -> Option<CaptureOwner> {
        let [m, n, k] = shape;
        Some(CaptureOwner {
            _context: Arc::clone(self.context.as_ref()?),
            _prepared: Arc::clone(self.algorithms.get(&(Shape { m, n, k }, config))?),
        })
    }
    /// Workspace pointer and byte count for one launch, growing the shared bounded buffer.
    fn ensure_workspace(&mut self, bytes: usize) -> Result<(u64, usize)> {
        ensure_workspace_slot(&self.device, &mut self.scratch, bytes)
    }

    /// Recreate a persisted typed algorithm and perform a real warmup before capture.
    #[expect(
        unsafe_code,
        reason = "SDK AlgoCheck validates current descriptors; live guarded buffers validate the actual launch"
    )]
    pub(crate) fn prepare_config(
        &mut self,
        gemm: Gemm<'_>,
        config: AlgorithmConfig,
    ) -> Result<bool> {
        if !gemm.aligned() || self.context.is_none() {
            return Ok(false);
        }
        let shape = gemm.shape()?;
        let Some(context) = self.context.clone() else {
            return Ok(false);
        };
        self.device
            .reclaim_barrier(ColdPath::tuning())
            .map_err(|e| error(e.to_string()))?;
        for pointer in gemm.pointers() {
            same_context(&context, pointer)?;
        }
        if self.algorithms.contains_key(&(shape, config)) {
            return Ok(true);
        }
        // An SDK-valid cached configuration need not appear in the current heuristic shortlist.
        let descriptors = make_descriptors(&context, shape)?;
        let algo = restore_algorithm(&context, config)?;
        let mut checked = Heuristic::default();
        // SAFETY: The SDK call uses live lifetime-owned handles and pointers with the declared header ABI.
        let code = unsafe {
            (context.api.algo_check)(
                context.handle,
                descriptors.desc,
                descriptors.layouts[0],
                descriptors.layouts[1],
                descriptors.layouts[2],
                descriptors.layouts[3],
                &raw const algo,
                &raw mut checked,
            )
        };
        if code != SUCCESS || checked.state != SUCCESS || checked.workspace > MAX_WORKSPACE_BYTES {
            return Ok(false);
        }
        let prepared = Prepared {
            descriptors,
            algo,
            workspace: checked.workspace,
        };
        let workspace = self.ensure_workspace(prepared.workspace)?;
        launch(&context, &prepared, gemm.pointers(), None, workspace)?;
        self.device
            .reclaim_barrier(ColdPath::tuning())
            .map_err(|e| error(e.to_string()))?;
        self.algorithms.insert((shape, config), Arc::new(prepared));
        Ok(true)
    }

    /// The default already settled for `extents`, without touching the device.
    pub(crate) fn known_default(&self, extents: [usize; GEMM_RANK]) -> Option<ShapeDefault> {
        self.defaults.get(&extents).copied()
    }

    /// Settle `extents` on `choice` for the lifetime of this workspace.
    pub(crate) fn settle_default(&mut self, extents: [usize; GEMM_RANK], choice: ShapeDefault) {
        self.defaults.insert(extents, choice);
    }

    /// Warm the library's first usable algorithm for this shape.
    pub(crate) fn prepare_default(&mut self, gemm: Gemm<'_>) -> Result<Option<AlgorithmConfig>> {
        Ok(self.warm_candidates(gemm, 1)?.first().copied())
    }

    pub(crate) fn prepare_candidates(&mut self, gemm: Gemm<'_>) -> Result<Vec<AlgorithmConfig>> {
        if let Some(configs) = self.available.get(&gemm.shape()?) {
            return Ok(configs.clone());
        }
        let accepted = self.warm_candidates(gemm, HEURISTIC_COUNT)?;
        if !accepted.is_empty() {
            self.available.insert(gemm.shape()?, accepted.clone());
        }
        Ok(accepted)
    }

    /// Launch the heuristic's candidates in its order until `limit` of them have run.
    fn warm_candidates(&mut self, gemm: Gemm<'_>, limit: usize) -> Result<Vec<AlgorithmConfig>> {
        let Some(context) = self.context.clone() else {
            return Ok(Vec::new());
        };
        if !gemm.aligned() {
            return Ok(Vec::new());
        }
        let shape = gemm.shape()?;
        // cuda.h cuMemAllocAsync: the pointer is returned immediately, but allocation must
        // complete before host metadata queries. This occurs only in pre-capture preparation.
        self.device
            .reclaim_barrier(ColdPath::tuning())
            .map_err(|e| error(e.to_string()))?;
        for pointer in gemm.pointers() {
            same_context(&context, pointer)?;
        }
        if self.rejected.contains(&shape) {
            return Ok(Vec::new());
        }
        let descriptors = make_descriptors(&context, shape)?;
        let candidates = heuristic_candidates(&context, &descriptors)?;
        let api = context.api;
        let mut accepted = Vec::new();
        for candidate in &candidates {
            if accepted.len() == limit {
                break;
            }
            if candidate.state != SUCCESS || candidate.workspace > MAX_WORKSPACE_BYTES {
                continue;
            }
            let Ok(config) = algorithm_config(api, &candidate.algo) else {
                continue;
            };
            if accepted.contains(&config) {
                continue;
            }
            let prepared = Prepared {
                descriptors: Arc::clone(&descriptors),
                algo: candidate.algo,
                workspace: candidate.workspace,
            };
            let workspace = self.ensure_workspace(prepared.workspace)?;
            if launch(&context, &prepared, gemm.pointers(), None, workspace).is_ok() {
                self.device
                    .reclaim_barrier(ColdPath::tuning())
                    .map_err(|e| error(e.to_string()))?;
                self.algorithms.insert((shape, config), Arc::new(prepared));
                accepted.push(config);
            }
        }
        if accepted.is_empty() {
            self.rejected.insert(shape);
        }
        Ok(accepted)
    }

    /// Record only a previously warmed shape. No allocation or heuristic occurs in capture.
    /// False is returned before recording any node. An error aborts the entire capture; callers
    /// must not append native kernels after an error from a partially recorded vendor path.
    /// `scales` are the per-token and per-channel factors the epilogue applies.
    pub(crate) fn record(
        &self,
        recording: &Recording<'_>,
        gemm: Gemm<'_>,
        scales: [Buffer<'_, f32>; 2],
    ) -> Result<bool> {
        let Some(prepared) = self.prepared.get(&gemm.shape()?) else {
            return Ok(false);
        };
        self.record_prepared(recording, prepared, gemm, scales, None)
    }

    /// As [`Self::record`], with the algorithm `config` selects instead of the prepared default.
    pub(crate) fn record_config(
        &self,
        recording: &Recording<'_>,
        config: AlgorithmConfig,
        gemm: Gemm<'_>,
        scales: [Buffer<'_, f32>; 2],
    ) -> Result<bool> {
        let Some(prepared) = self.algorithms.get(&(gemm.shape()?, config)) else {
            return Ok(false);
        };
        self.record_prepared(recording, prepared, gemm, scales, None)
    }

    /// Whether [`Self::record_config_bf16`] would record `gemm`, asked before its input is
    /// quantized.
    /// # Errors
    /// Rejects extents that do not fit the library's shape type.
    pub(crate) fn can_record_config(
        &self,
        config: AlgorithmConfig,
        gemm: Gemm<'_>,
    ) -> Result<bool> {
        let Some(prepared) = self.algorithms.get(&(gemm.shape()?, config)) else {
            return Ok(false);
        };
        let scratch = self.scratch.as_ref().map_or(0, |(_, len)| *len);
        Ok(self.context.is_some() && gemm.aligned() && prepared.workspace <= scratch)
    }

    /// As [`Self::record_config`], leaving the product in BF16 `narrowed`; `gemm.output` only holds
    /// the values the factors have yet to scale.
    pub(crate) fn record_config_bf16(
        &self,
        recording: &Recording<'_>,
        config: AlgorithmConfig,
        gemm: Gemm<'_>,
        scales: [Buffer<'_, f32>; 2],
        narrowed: Buffer<'_, Bf16>,
    ) -> Result<bool> {
        let Some(prepared) = self.algorithms.get(&(gemm.shape()?, config)) else {
            return Ok(false);
        };
        self.record_prepared(recording, prepared, gemm, scales, Some(narrowed))
    }

    fn record_prepared(
        &self,
        recording: &Recording<'_>,
        prepared: &Arc<Prepared>,
        gemm: Gemm<'_>,
        [xs, ws]: [Buffer<'_, f32>; 2],
        narrowed: Option<Buffer<'_, Bf16>>,
    ) -> Result<bool> {
        let Some(context) = self.context.as_ref() else {
            return Ok(false);
        };
        if !gemm.aligned() {
            return Ok(false);
        }
        let shape = gemm.shape()?;
        if xs.len() != shape.m || ws.len() != shape.n {
            return Err(error("vendor FP8 channel scale extents"));
        }
        for pointer in gemm
            .pointers()
            .into_iter()
            .chain([xs.address(), ws.address()])
        {
            same_context(context, pointer)?;
        }
        // A candidate whose workspace no longer fits the shared buffer keeps the native kernel.
        let workspace = match (prepared.workspace, self.scratch.as_ref()) {
            (0, _) => (0, 0),
            (bytes, Some((allocation, len))) if *len >= bytes => {
                (allocation.buffer().address(), bytes)
            }
            _ => return Ok(false),
        };
        // The Lt node is consumed during capture, so the graph holds what it reads instead.
        let keep = owners([
            gemm.input.owner(),
            gemm.weight.owner(),
            gemm.output.owner(),
            xs.owner(),
            ws.owner(),
            self.scratch
                .as_ref()
                .and_then(|(allocation, _)| allocation.buffer().owner()),
        ]);
        recording
            .foreign(
                GemmFp8 {
                    context: context.clone(),
                    prepared: prepared.clone(),
                    shape,
                    pointers: gemm.pointers(),
                    workspace,
                },
                keep,
            )
            .map_err(|error| device_error(error.to_string()))?;
        let projection = &self.kernels.projection;
        narrowed
            .map_or_else(
                || projection.channel_scale(recording, shape.n, gemm.output, xs, ws),
                |out| projection.channel_scale_bf16(recording, out, gemm.output, xs, ws),
            )
            .map_err(|error| device_error(error.to_string()))?;
        Ok(true)
    }
}
struct GemmFp8 {
    context: Arc<Context>,
    prepared: Arc<Prepared>,
    shape: Shape,
    pointers: [u64; GEMM_OPERANDS],
    workspace: (u64, usize),
}
impl Foreign for GemmFp8 {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        if stream != self.context.stream.cast() {
            return Err(Error::invalid(format!(
                "vendor FP8 device {} stream mismatch",
                self.context.ordinal
            )));
        }
        launch(
            &self.context,
            &self.prepared,
            self.pointers,
            None,
            self.workspace,
        )
        .map_err(|error| Error::new(ErrorCode::Backend, error.to_string()))
    }

    fn trace(&self) -> Option<ForeignTrace> {
        Some(ForeignTrace {
            name: "cublaslt::gemm_fp8",
            scalars: vec![
                u64::try_from(self.shape.m).unwrap_or(u64::MAX),
                u64::try_from(self.shape.n).unwrap_or(u64::MAX),
                u64::try_from(self.shape.k).unwrap_or(u64::MAX),
                u64::try_from(self.workspace.1).unwrap_or(u64::MAX),
            ],
        })
    }
}

fn ensure_workspace_slot(
    device: &CudaDevice,
    scratch: &mut Option<(Allocation<u8>, usize)>,
    bytes: usize,
) -> Result<(u64, usize)> {
    if bytes == 0 {
        return Ok((0, 0));
    }
    if bytes > MAX_WORKSPACE_BYTES {
        return Err(error("vendor FP8 workspace exceeds the bound"));
    }
    let align = ALIGNMENT as usize;
    let needed = bytes.div_ceil(align).saturating_mul(align);
    if scratch.as_ref().is_none_or(|(_, len)| *len < needed) {
        let allocation = device.runtime().zeros::<u8>(needed)?;
        *scratch = Some((allocation, needed));
        tracing::debug!(
            target: "infer::tuning",
            bytes = needed,
            "FP8 Lt workspace allocated"
        );
    }
    let (allocation, _) = scratch
        .as_ref()
        .ok_or_else(|| error("vendor FP8 workspace"))?;
    Ok((allocation.buffer().address(), bytes))
}

mod block_fp8;
pub mod dense_bf16;
pub mod nvfp4;
pub use block_fp8::{BlockComparison, BlockGemm, BlockOutput, TileTime};

/// Probe and cache once per device whether `cublasLt` block-scaled FP8 passes self-verification.
pub fn probe_block_fp8(device: &CudaDevice) -> bool {
    if let Some(verified) = block_fp8::probe_cache(device.ordinal()) {
        return verified.supports_any();
    }
    let mut support = Support::new_with(device, true);
    support.verify_block_support()
}

/// Probe and cache once per device whether `cublasLt` block-scaled FP8 supports direct BF16 output.
pub fn probe_block_fp8_bf16(device: &CudaDevice) -> bool {
    if let Some(verified) = block_fp8::probe_cache(device.ordinal()) {
        return verified.supports_bf16();
    }
    let mut support = Support::new_with(device, true);
    support.verify_block_bf16_support()
}

#[cfg(test)]
mod tests;
