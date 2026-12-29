//! Self-verified cuBLASLt `BLK128x128_32F x VEC128_32F` block-scaled FP8 GEMM support.
//! Validates F32/BF16 output and `FAST_ACCUM` modes against the native MMA kernel once per device,
//! then benchmarks working heuristic candidates per shape before graph capture. On Hopper the tile
//! kernels of [`tile`] compete with them for every BF16 product.

use super::{
    ALIGNMENT, BLK128X128_32F, Context, GEMM_OPERANDS, MAX_WORKSPACE_BYTES, Prepared, SUCCESS,
    Shape, TYPE_BF16, TYPE_F32, VEC128_32F, ensure_workspace_slot, error,
    heuristic_candidates_with_workspace, launch, make_descriptors_with_scales, owners,
    same_context,
};
use crate::device::paired_timing::measure_streaming;
use crate::device::{ColdPath, CudaDevice, device_error};
use crate::kernel_source::runtime::{Allocation, Graph, bf16, f8e4m3fn};
use infer_core::{Error, ErrorCode, Result};
use infer_cuda_kernels::contract::fp8_block_tile::TILES;
use infer_cuda_kernels::contract::{
    Bf16, Buffer, Foreign, ForeignTrace, Fp8, GemmLoop, GemmPlan, Kernels, Owner, Recording,
    WeightRef,
};
use infer_cuda_kernels::runtime::capture_trace;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};
use tile::TileKernel;

mod tile;

const BLOCK_K: usize = 128;
const SCALE_K_ALIGN: usize = 4;
const MN_ALIGN: usize = 4;
const SCALE_ALIGNMENT: u64 = 16;
const TILE_PLACEHOLDER: [usize; 2] = [32, 64];

/// `[m, n, k]` of the product every `cublasLt` mode is checked on.
const VERIFY_EXTENTS: [usize; GEMM_OPERANDS] = [128, 256, 256];
/// Relative tolerance for F32-output block FP8 against native MMA (`~14`-bit Hopper accumulation).
const VERIFY_RELATIVE_TOLERANCE_F32: f32 = 1.0 / 256.0;
/// Relative tolerance for BF16-output block FP8 (adds BF16 output rounding).
const VERIFY_RELATIVE_TOLERANCE_BF16: f32 = 1.0 / 128.0;
const VERIFY_MIN_SIGNAL: f32 = 0.1;
/// Minimum speedup required before replacing the first working heuristic candidate.
const MIN_BLOCK_FP8_SPEEDUP: f32 = 1.05;

const FP8_SIGN_MASK: u8 = 0x80;
const FP8_BASE_CODE: u8 = 0x30;
const FP8_CODE_SPAN: usize = 15;
const X_CODE_MUL: usize = 5;
const W_CODE_MUL: usize = 3;
const SCALE_BASE: f32 = 0.25;
const SCALE_STEP_X: f32 = 0.125;
const SCALE_STEP_W: f32 = 0.15;
const SCALE_MOD_X: usize = 7;
const SCALE_MOD_W: usize = 5;

/// Accumulation modes verified for one block-FP8 output dtype on one device ordinal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct BlockAccumModes {
    pub standard: bool,
    pub fast_accum: bool,
}

impl BlockAccumModes {
    pub(super) const fn any(self) -> bool {
        self.standard || self.fast_accum
    }
}

/// Self-verified cuBLASLt block-FP8 output and accumulation combinations for one device ordinal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct VerifiedBlockModes {
    pub f32: BlockAccumModes,
    pub bf16: BlockAccumModes,
}

impl VerifiedBlockModes {
    pub(super) const fn supports_any(self) -> bool {
        self.f32.any() || self.bf16.any()
    }

    pub(super) const fn supports_f32(self) -> bool {
        self.f32.any()
    }

    pub(super) const fn supports_bf16(self) -> bool {
        self.bf16.any()
    }

    pub(super) const fn fast_accum_modes(self, is_bf16: bool) -> [Option<bool>; 2] {
        let mode = if is_bf16 { self.bf16 } else { self.f32 };
        [
            if mode.standard { Some(false) } else { None },
            if mode.fast_accum { Some(true) } else { None },
        ]
    }
}

/// Outcome of probing one `(output_dtype, fast_accum)` block-scaled FP8 cuBLASLt mode.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum ProbeOutcome {
    Supported,
    DescriptorError(String),
    HeuristicError(String),
    NoCandidates,
    LaunchFailed {
        tried: usize,
        last_error: String,
    },
    ReadbackError(String),
    NonFinite,
    SignalTooLow {
        max_abs_ref: f32,
    },
    ToleranceExceeded {
        max_abs_err: f32,
        max_abs_ref: f32,
        rel_tol: f32,
    },
}

impl ProbeOutcome {
    pub(super) const fn is_supported(&self) -> bool {
        matches!(self, Self::Supported)
    }

    pub(super) fn summary(&self) -> String {
        match self {
            Self::Supported => "ok".to_owned(),
            Self::DescriptorError(err) => format!("descriptor_error({err})"),
            Self::HeuristicError(err) => format!("heuristic_error({err})"),
            Self::NoCandidates => "no_candidates".to_owned(),
            Self::LaunchFailed { tried, last_error } => {
                format!("launch_failed(tried={tried}, last={last_error})")
            }
            Self::ReadbackError(err) => format!("readback_error({err})"),
            Self::NonFinite => "non_finite".to_owned(),
            Self::SignalTooLow { max_abs_ref } => format!("low_signal(ref={max_abs_ref:.3e})"),
            Self::ToleranceExceeded {
                max_abs_err,
                max_abs_ref,
                rel_tol,
            } => format!(
                "tolerance_exceeded(err={max_abs_err:.3e}, ref={max_abs_ref:.3e}, tol={rel_tol:.3e})"
            ),
        }
    }
}

fn verified_cache() -> &'static Mutex<BTreeMap<usize, VerifiedBlockModes>> {
    static VERIFIED: OnceLock<Mutex<BTreeMap<usize, VerifiedBlockModes>>> = OnceLock::new();
    VERIFIED.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Cached block-scaled FP8 verification result for CUDA device `ordinal`, if already probed.
pub(super) fn probe_cache(ordinal: usize) -> Option<VerifiedBlockModes> {
    verified_cache()
        .lock()
        .ok()
        .and_then(|guard| guard.get(&ordinal).copied())
}

/// Destination buffer of a block-scaled FP8 cuBLASLt product.
#[derive(Clone, Copy)]
pub enum BlockOutput<'a> {
    F32(Buffer<'a, f32>),
    Bf16(Buffer<'a, Bf16>),
}

impl<'a> BlockOutput<'a> {
    #[must_use]
    pub const fn len(self) -> usize {
        match self {
            Self::F32(buffer) => buffer.len(),
            Self::Bf16(buffer) => buffer.len(),
        }
    }

    #[must_use]
    pub const fn address(self) -> u64 {
        match self {
            Self::F32(buffer) => buffer.address(),
            Self::Bf16(buffer) => buffer.address(),
        }
    }

    #[must_use]
    pub const fn owner(self) -> Option<&'a Owner> {
        match self {
            Self::F32(buffer) => buffer.owner(),
            Self::Bf16(buffer) => buffer.owner(),
        }
    }

    #[must_use]
    pub const fn cu_dtype(self) -> i32 {
        match self {
            Self::F32(_) => TYPE_F32,
            Self::Bf16(_) => TYPE_BF16,
        }
    }

    #[must_use]
    pub const fn is_bf16(self) -> bool {
        matches!(self, Self::Bf16(_))
    }
}

/// Operands for one row-major block-scaled FP8 product `output[m, n] = input[m, k] * weight[n, k]^T`.
#[derive(Clone, Copy)]
pub struct BlockGemm<'a> {
    pub input: Buffer<'a, Fp8>,
    /// M-major (`[k / 128, m]` row-major) F32 activation scales matching `VEC128_32F`.
    pub input_scales: Buffer<'a, f32>,
    pub weight: Buffer<'a, Fp8>,
    /// K-major (`[ceil(n / 128), round_up(k / 128, 4)]` row-major) F32 weight scales matching `BLK128x128_32F`.
    pub weight_scales: Buffer<'a, f32>,
    pub output: BlockOutput<'a>,
    /// `[m, n, k]`.
    pub extents: [usize; GEMM_OPERANDS],
}

impl BlockGemm<'_> {
    pub(super) fn shape(&self) -> Result<Shape> {
        let [m, n, k] = self.extents;
        if m == 0
            || n == 0
            || k == 0
            || !m.is_multiple_of(MN_ALIGN)
            || !n.is_multiple_of(MN_ALIGN)
            || !k.is_multiple_of(BLOCK_K)
        {
            return Err(error("vendor block FP8 extent alignment"));
        }
        let elements = |rows: usize, cols: usize| {
            rows.checked_mul(cols)
                .ok_or_else(|| error("vendor block FP8 extent overflow"))
        };
        let blocks = k / BLOCK_K;
        let blocks_padded = blocks.next_multiple_of(SCALE_K_ALIGN);
        let row_blocks = n.div_ceil(BLOCK_K);
        if self.input.len() != elements(m, k)?
            || self.weight.len() != elements(n, k)?
            || self.output.len() != elements(m, n)?
            || self.input_scales.len() != elements(blocks, m)?
            || self.weight_scales.len() != elements(row_blocks, blocks_padded)?
        {
            return Err(error("vendor block FP8 operand extents"));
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

    const fn scale_pointers(&self) -> [u64; 2] {
        [self.weight_scales.address(), self.input_scales.address()]
    }

    pub(super) fn aligned(&self) -> bool {
        self.pointers()
            .into_iter()
            .all(|ptr| ptr.is_multiple_of(u64::from(ALIGNMENT)))
            && self
                .scale_pointers()
                .into_iter()
                .all(|ptr| ptr.is_multiple_of(SCALE_ALIGNMENT))
    }
}

type PreparedKey = (Shape, i32);

/// One synthetic BF16 block-FP8 product timed on `cublasLt` and on each tile kernel.
#[derive(Clone, Debug, Serialize)]
pub struct BlockComparison {
    /// `[m, n, k]`.
    pub extents: [usize; GEMM_OPERANDS],
    /// Median time of the fastest `cublasLt` algorithm.
    pub library_ms: f32,
    pub tiles: Vec<TileTime>,
}

/// The median time of one tile kernel, paired with the `cublasLt` product.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct TileTime {
    /// Input rows and output columns of the tile.
    pub tile: [u32; 2],
    pub ms: f32,
    pub speedup: f32,
}

/// What computes one prepared product.
#[derive(Clone)]
enum Engine {
    Library(Arc<Prepared>),
    Tile(Arc<TileKernel>),
}

pub(super) struct State {
    ordinal: usize,
    verified: Option<VerifiedBlockModes>,
    /// Checked tile kernels, loaded with the first shape one could compute.
    tiles: Option<Vec<Arc<TileKernel>>>,
    prepared: BTreeMap<PreparedKey, Engine>,
    rejected: BTreeSet<PreparedKey>,
}

impl State {
    pub(super) const fn new(ordinal: usize) -> Self {
        Self {
            ordinal,
            verified: None,
            tiles: None,
            prepared: BTreeMap::new(),
            rejected: BTreeSet::new(),
        }
    }

    pub(super) fn verify_support(
        &mut self,
        context: Option<&Arc<Context>>,
        device: &CudaDevice,
        kernels: &Arc<Kernels>,
        scratch: &mut Option<(Allocation<u8>, usize)>,
    ) -> VerifiedBlockModes {
        if let Some(verified) = self.verified {
            return verified;
        }
        if let Ok(guard) = verified_cache().lock()
            && let Some(&cached) = guard.get(&self.ordinal)
        {
            self.verified = Some(cached);
            return cached;
        }
        let Some(context) = context else {
            tracing::info!(
                target: "infer::cuda",
                ordinal = self.ordinal,
                reason = "cublaslt_unavailable_or_arch_unsupported",
                "cuBLASLt BLK128x128_32F x VEC128_32F unavailable; using native MMA"
            );
            let none = VerifiedBlockModes::default();
            self.record_verified(none);
            return none;
        };
        let verified = match verify_block_fp8_on_device(context, device, kernels, scratch) {
            Ok(modes) => modes,
            Err(reason) => {
                tracing::warn!(
                    target: "infer::cuda",
                    ordinal = self.ordinal,
                    %reason,
                    "cuBLASLt BLK128x128_32F x VEC128_32F probe failed before mode checks; using native MMA"
                );
                VerifiedBlockModes::default()
            }
        };
        self.record_verified(verified);
        verified
    }

    fn record_verified(&mut self, modes: VerifiedBlockModes) {
        self.verified = Some(modes);
        if let Ok(mut guard) = verified_cache().lock() {
            guard.insert(self.ordinal, modes);
        }
    }

    pub(super) fn prepare(
        &mut self,
        context: Option<&Arc<Context>>,
        device: &CudaDevice,
        kernels: &Arc<Kernels>,
        scratch: &mut Option<(Allocation<u8>, usize)>,
        gemm: BlockGemm<'_>,
    ) -> Result<bool> {
        let modes = self.verify_support(context, device, kernels, scratch);
        if !modes.supports_any() {
            return Ok(false);
        }
        let Some(context) = context else {
            return Ok(false);
        };
        if !gemm.aligned() {
            return Ok(false);
        }
        let Ok(shape) = gemm.shape() else {
            return Ok(false);
        };
        let key = (shape, gemm.output.cu_dtype());
        if self.prepared.contains_key(&key) {
            return Ok(true);
        }
        if self.rejected.contains(&key) {
            return Ok(false);
        }
        let tiles = if gemm.output.is_bf16() {
            self.tiles(device, kernels)
        } else {
            &[]
        };
        let chosen = select_best_candidate(context, device, scratch, gemm, shape, modes, tiles)?;
        if let Some(engine) = chosen {
            self.prepared.insert(key, engine);
            Ok(true)
        } else {
            self.rejected.insert(key);
            Ok(false)
        }
    }

    /// The checked tile kernels; a device where they do not load runs `cublasLt` alone.
    fn tiles(&mut self, device: &CudaDevice, kernels: &Kernels) -> &[Arc<TileKernel>] {
        self.tiles.get_or_insert_with(|| {
            tile::load(device, kernels).unwrap_or_else(|reason| {
                tracing::warn!(
                    target: "infer::cuda",
                    %reason,
                    "block FP8 tile kernels are unavailable; using cuBLASLt"
                );
                Vec::new()
            })
        })
    }

    /// Time every tile kernel against the best `cublasLt` algorithm on one synthetic BF16 product,
    /// and check that both compute the same values.
    ///
    /// # Errors
    /// Fails without a working `cublasLt` product, or when a tile kernel is missing or disagrees.
    pub(super) fn compare(
        &mut self,
        context: Option<&Arc<Context>>,
        device: &CudaDevice,
        kernels: &Arc<Kernels>,
        scratch: &mut Option<(Allocation<u8>, usize)>,
        extents: [usize; GEMM_OPERANDS],
    ) -> Result<BlockComparison> {
        let modes = self.verify_support(context, device, kernels, scratch);
        let context = context.ok_or_else(|| Error::unsupported("cuBLASLt is unavailable"))?;
        let [m, n, k] = extents;
        let fixture = VerifyFixture::upload(device, extents)?;
        let output = device.runtime().zeros::<bf16>(m * n)?;
        let gemm = fixture.gemm(BlockOutput::Bf16(output.operand()));
        let shape = gemm.shape()?;
        let Some(Engine::Library(prepared)) =
            select_best_candidate(context, device, scratch, gemm, shape, modes, &[])?
        else {
            return Err(Error::unsupported(format!(
                "cuBLASLt has no BF16 block FP8 product of {m}x{n}x{k}"
            )));
        };
        let library = capture_block_candidate_graph(context, device, scratch, gemm, &prepared)?
            .ok_or_else(|| error("cuBLASLt declined its own algorithm"))?;
        let read = |graph: &Graph, product: &Allocation<bf16>| -> Result<Vec<f32>> {
            device.tile().sync(graph.launch())?;
            let values = device.runtime().read(product)?;
            Ok(values.into_iter().map(bf16::to_f32).collect())
        };
        let expected = read(&library, &output)?;
        let mut comparison = BlockComparison {
            extents,
            library_ms: f32::NAN,
            tiles: Vec::with_capacity(TILES.len()),
        };
        let tiles = self.tiles(device, kernels);
        if tiles.len() != TILES.len() {
            return Err(Error::invariant(format!(
                "{} of {} block FP8 tile kernels passed their check",
                tiles.len(),
                TILES.len()
            )));
        }
        for kernel in tiles {
            // Its own buffer, without a value any product has: rows a tile skips must not pass.
            let product = device.runtime().upload(vec![bf16::NAN; m * n])?;
            let gemm = fixture.gemm(BlockOutput::Bf16(product.operand()));
            let Some(graph) = kernel.capture(device, gemm)? else {
                continue;
            };
            let outcome = check_probe_numerics(
                &read(&graph, &product)?,
                &expected,
                VERIFY_RELATIVE_TOLERANCE_BF16,
            );
            if !outcome.is_supported() {
                return Err(Error::invariant(format!(
                    "block FP8 tile {:?} on {m}x{n}x{k}: {}",
                    kernel.extents(),
                    outcome.summary()
                )));
            }
            let paired = measure_streaming(device, &library, &graph)?;
            comparison.library_ms = paired.baseline_median_ms;
            comparison.tiles.push(TileTime {
                tile: kernel.extents(),
                ms: paired.candidate_median_ms,
                speedup: paired.speedup,
            });
        }
        if comparison.tiles.is_empty() {
            return Err(Error::unsupported(format!(
                "no tile kernel computes a {m}x{n}x{k} product"
            )));
        }
        Ok(comparison)
    }

    /// Whether a tile kernel computes the BF16 product of this shape.
    pub(super) fn uses_tile(&self, [m, n, k]: [usize; GEMM_OPERANDS]) -> bool {
        matches!(
            self.prepared.get(&(Shape { m, n, k }, TYPE_BF16)),
            Some(Engine::Tile(_))
        )
    }

    pub(super) fn can_record_shape(
        &self,
        scratch: Option<&(Allocation<u8>, usize)>,
        [m, n, k]: [usize; GEMM_OPERANDS],
        bf16_output: bool,
    ) -> bool {
        if !self.verified.is_some_and(VerifiedBlockModes::supports_any)
            || m == 0
            || n == 0
            || k == 0
            || !m.is_multiple_of(MN_ALIGN)
            || !n.is_multiple_of(MN_ALIGN)
            || !k.is_multiple_of(BLOCK_K)
        {
            return false;
        }
        let dtype = if bf16_output { TYPE_BF16 } else { TYPE_F32 };
        let Some(engine) = self.prepared.get(&(Shape { m, n, k }, dtype)) else {
            return false;
        };
        let Engine::Library(prepared) = engine else {
            return true;
        };
        match (prepared.workspace, scratch) {
            (0, _) => true,
            (bytes, Some((_, len))) => *len >= bytes,
            _ => false,
        }
    }

    pub(super) fn can_record(
        &self,
        scratch: Option<&(Allocation<u8>, usize)>,
        gemm: BlockGemm<'_>,
    ) -> bool {
        if !gemm.aligned() {
            return false;
        }
        let Ok(shape) = gemm.shape() else {
            return false;
        };
        self.can_record_shape(
            scratch,
            [shape.m, shape.n, shape.k],
            gemm.output.cu_dtype() == TYPE_BF16,
        )
    }

    pub(super) fn record(
        &self,
        context: Option<&Arc<Context>>,
        scratch: Option<&(Allocation<u8>, usize)>,
        recording: &Recording<'_>,
        gemm: BlockGemm<'_>,
    ) -> Result<bool> {
        let Some(context) = context else {
            return Ok(false);
        };
        if !self.verified.is_some_and(VerifiedBlockModes::supports_any) || !gemm.aligned() {
            return Ok(false);
        }
        let shape = gemm.shape()?;
        let Some(engine) = self.prepared.get(&(shape, gemm.output.cu_dtype())) else {
            return Ok(false);
        };
        for pointer in gemm.pointers().into_iter().chain(gemm.scale_pointers()) {
            same_context(context, pointer)?;
        }
        let prepared = match engine {
            Engine::Library(prepared) => prepared,
            Engine::Tile(kernel) => return kernel.record(recording, gemm),
        };
        let workspace = match (prepared.workspace, scratch) {
            (0, _) => (0, 0),
            (bytes, Some((allocation, len))) if *len >= bytes => {
                (allocation.buffer().address(), bytes)
            }
            _ => return Ok(false),
        };
        let keep = owners([
            gemm.input.owner(),
            gemm.input_scales.owner(),
            gemm.weight.owner(),
            gemm.weight_scales.owner(),
            gemm.output.owner(),
            scratch.and_then(|(allocation, _)| allocation.buffer().owner()),
        ]);
        recording
            .foreign(
                GemmFp8Block {
                    context: Arc::clone(context),
                    prepared: Arc::clone(prepared),
                    shape,
                    out_dtype: gemm.output.cu_dtype(),
                    pointers: gemm.pointers(),
                    scale_pointers: gemm.scale_pointers(),
                    workspace,
                },
                keep,
            )
            .map_err(|e| device_error(e.to_string()))?;
        Ok(true)
    }
}

fn capture_block_candidate_graph(
    context: &Arc<Context>,
    device: &CudaDevice,
    scratch: &mut Option<(Allocation<u8>, usize)>,
    gemm: BlockGemm<'_>,
    prepared: &Arc<Prepared>,
) -> Result<Option<Graph>> {
    let workspace = ensure_workspace_slot(device, scratch, prepared.workspace)?;
    if launch(
        context,
        prepared,
        gemm.pointers(),
        Some(gemm.scale_pointers()),
        workspace,
    )
    .is_err()
    {
        return Ok(None);
    }
    device
        .reclaim_barrier(ColdPath::tuning())
        .map_err(|e| error(e.to_string()))?;
    let keep = owners([
        gemm.input.owner(),
        gemm.input_scales.owner(),
        gemm.weight.owner(),
        gemm.weight_scales.owner(),
        gemm.output.owner(),
        scratch
            .as_ref()
            .and_then(|(alloc, _)| alloc.buffer().owner()),
    ]);
    let shape = gemm.shape()?;
    let out_dtype = gemm.output.cu_dtype();
    let graph = capture_trace::suspend(|| {
        device.tile().capture(|scope| {
            scope.foreign(
                GemmFp8Block {
                    context: Arc::clone(context),
                    prepared: Arc::clone(prepared),
                    shape,
                    out_dtype,
                    pointers: gemm.pointers(),
                    scale_pointers: gemm.scale_pointers(),
                    workspace,
                },
                keep,
            )
        })
    })?;
    Ok(Some(graph))
}

#[expect(
    clippy::too_many_arguments,
    reason = "Evaluates heuristic candidates for one accumulation mode against the current best"
)]
fn benchmark_mode_candidates(
    context: &Arc<Context>,
    device: &CudaDevice,
    scratch: &mut Option<(Allocation<u8>, usize)>,
    gemm: BlockGemm<'_>,
    shape: Shape,
    (fast_accum, max_ws): (bool, u64),
    baseline_graph: &mut Option<Graph>,
    best: &mut Option<(Arc<Prepared>, f32, bool)>,
) -> Result<()> {
    let descriptors = match make_descriptors_with_scales(
        context,
        shape,
        (BLK128X128_32F, VEC128_32F),
        Some(gemm.scale_pointers()),
        gemm.output.cu_dtype(),
        fast_accum,
    ) {
        Ok(descriptors) => descriptors,
        Err(reason) => {
            tracing::debug!(
                target: "infer::tuning",
                m = shape.m,
                n = shape.n,
                k = shape.k,
                bf16 = gemm.output.is_bf16(),
                fast_accum,
                %reason,
                "block FP8 cuBLASLt descriptor declined for shape"
            );
            return Ok(());
        }
    };
    let Ok(candidates) = heuristic_candidates_with_workspace(context, &descriptors, max_ws) else {
        return Ok(());
    };
    for candidate in &candidates {
        if candidate.state != SUCCESS || candidate.workspace > MAX_WORKSPACE_BYTES {
            continue;
        }
        let prepared = Arc::new(Prepared {
            descriptors: Arc::clone(&descriptors),
            algo: candidate.algo,
            workspace: candidate.workspace,
        });
        let Some(graph) = capture_block_candidate_graph(context, device, scratch, gemm, &prepared)?
        else {
            continue;
        };
        match baseline_graph.as_ref() {
            None => {
                *baseline_graph = Some(graph);
                *best = Some((prepared, 1.0, fast_accum));
            }
            Some(base) => {
                if let Ok(times) = measure_streaming(device, base, &graph) {
                    let prev = best.as_ref().map_or(1.0, |(_, speedup, _)| *speedup);
                    if times.speedup >= MIN_BLOCK_FP8_SPEEDUP && times.speedup > prev {
                        *best = Some((prepared, times.speedup, fast_accum));
                    }
                }
            }
        }
    }
    Ok(())
}

fn select_best_candidate(
    context: &Arc<Context>,
    device: &CudaDevice,
    scratch: &mut Option<(Allocation<u8>, usize)>,
    gemm: BlockGemm<'_>,
    shape: Shape,
    modes: VerifiedBlockModes,
    tiles: &[Arc<TileKernel>],
) -> Result<Option<Engine>> {
    device
        .reclaim_barrier(ColdPath::tuning())
        .map_err(|e| error(e.to_string()))?;
    for pointer in gemm.pointers().into_iter().chain(gemm.scale_pointers()) {
        same_context(context, pointer)?;
    }
    let max_ws = u64::try_from(MAX_WORKSPACE_BYTES).map_err(|e| error(e.to_string()))?;
    let mut best: Option<(Arc<Prepared>, f32, bool)> = None;
    let mut baseline_graph = None;
    for fast_accum in modes
        .fast_accum_modes(gemm.output.is_bf16())
        .into_iter()
        .flatten()
    {
        benchmark_mode_candidates(
            context,
            device,
            scratch,
            gemm,
            shape,
            (fast_accum, max_ws),
            &mut baseline_graph,
            &mut best,
        )?;
    }
    if let Some((_, speedup, fast_accum)) = &best
        && *speedup > 1.0
    {
        tracing::debug!(
            target: "infer::tuning",
            m = shape.m,
            n = shape.n,
            k = shape.k,
            bf16 = gemm.output.is_bf16(),
            fast_accum = *fast_accum,
            speedup,
            "block FP8 cuBLASLt candidate replaced heuristic default"
        );
    }
    let Some((prepared, speedup, _)) = best else {
        return Ok(None);
    };
    let tile =
        baseline_graph.and_then(|baseline| fastest_tile(device, gemm, tiles, &baseline, speedup));
    Ok(Some(tile.map_or(Engine::Library(prepared), Engine::Tile)))
}

/// The tile kernel that beats the chosen `cublasLt` algorithm by the margin a replacement needs;
/// `library_speedup` is that algorithm's speed against `baseline`.
fn fastest_tile(
    device: &CudaDevice,
    gemm: BlockGemm<'_>,
    tiles: &[Arc<TileKernel>],
    baseline: &Graph,
    library_speedup: f32,
) -> Option<Arc<TileKernel>> {
    let mut best: Option<(&Arc<TileKernel>, f32)> = None;
    for kernel in tiles {
        let timed = kernel.capture(device, gemm).and_then(|graph| {
            graph
                .map(|graph| measure_streaming(device, baseline, &graph))
                .transpose()
        });
        let speedup = match timed {
            Ok(Some(paired)) => paired.speedup,
            Ok(None) => continue,
            Err(cause) => {
                let [rows, outputs] = kernel.extents();
                tracing::warn!(
                    target: "infer::tuning",
                    rows,
                    outputs,
                    error = %cause,
                    "could not time a block FP8 tile kernel; cuBLASLt stays a candidate"
                );
                continue;
            }
        };
        let bar = best.map_or(library_speedup * MIN_BLOCK_FP8_SPEEDUP, |(_, best)| best);
        if speedup > bar {
            best = Some((kernel, speedup));
        }
    }
    let [m, n, k] = gemm.extents;
    tracing::info!(
        target: "infer::tuning",
        m,
        n,
        k,
        tile = ?best.map(|(kernel, _)| kernel.extents()),
        tile_speedup = best.map(|(_, speedup)| speedup),
        library_speedup,
        "chose the block FP8 product kernel"
    );
    best.map(|(kernel, _)| Arc::clone(kernel))
}

struct GemmFp8Block {
    context: Arc<Context>,
    prepared: Arc<Prepared>,
    shape: Shape,
    out_dtype: i32,
    pointers: [u64; GEMM_OPERANDS],
    scale_pointers: [u64; 2],
    workspace: (u64, usize),
}

impl Foreign for GemmFp8Block {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        if stream != self.context.stream.cast() {
            return Err(Error::invalid(format!(
                "vendor block FP8 device {} stream mismatch",
                self.context.ordinal
            )));
        }
        launch(
            &self.context,
            &self.prepared,
            self.pointers,
            Some(self.scale_pointers),
            self.workspace,
        )
        .map_err(|e| Error::new(ErrorCode::Backend, e.to_string()))
    }

    fn trace(&self) -> Option<ForeignTrace> {
        Some(ForeignTrace {
            name: "cublaslt::gemm_fp8_block",
            scalars: vec![
                u64::try_from(self.shape.m).unwrap_or(u64::MAX),
                u64::try_from(self.shape.n).unwrap_or(u64::MAX),
                u64::try_from(self.shape.k).unwrap_or(u64::MAX),
                u64::from(self.out_dtype.cast_unsigned()),
                u64::try_from(self.workspace.1).unwrap_or(u64::MAX),
            ],
        })
    }
}

/// Operands of one deterministic product whose exact result the native kernel supplies.
struct VerifyFixture {
    extents: [usize; GEMM_OPERANDS],
    input: Allocation<f8e4m3fn>,
    /// Row-major activation scales, as the native kernel reads them.
    input_scales_by_row: Allocation<f32>,
    /// The same scales one column block after another, as [`BlockGemm`] takes them.
    input_scales: Allocation<f32>,
    weight: Allocation<f8e4m3fn>,
    weight_scales: Allocation<f32>,
}

impl VerifyFixture {
    fn upload(device: &CudaDevice, extents: [usize; GEMM_OPERANDS]) -> Result<Self> {
        let host = build_verify_fixtures(extents)?;
        let runtime = device.runtime();
        Ok(Self {
            extents,
            input: runtime.upload(host.input)?,
            input_scales_by_row: runtime.upload(host.input_scales_by_row)?,
            input_scales: runtime.upload(host.input_scales)?,
            weight: runtime.upload(host.weight)?,
            weight_scales: runtime.upload(host.weight_scales)?,
        })
    }

    fn gemm<'a>(&'a self, output: BlockOutput<'a>) -> BlockGemm<'a> {
        BlockGemm {
            input: self.input.operand(),
            input_scales: self.input_scales.buffer(),
            weight: self.weight.operand(),
            weight_scales: self.weight_scales.buffer(),
            output,
            extents: self.extents,
        }
    }

    fn native_product(&self, device: &CudaDevice, kernels: &Kernels) -> Result<Vec<f32>> {
        let [rows, outputs, columns] = self.extents;
        let product = device.runtime().zeros::<f32>(rows * outputs)?;
        let graph = capture_trace::suspend(|| {
            device.tile().capture(|scope| {
                let plan = GemmPlan {
                    main_loop: GemmLoop::Plain,
                    rows,
                    outputs,
                    columns,
                    tile: TILE_PLACEHOLDER,
                };
                kernels.projection.gemm_fp8_mma(
                    scope,
                    &plan,
                    product.buffer(),
                    (self.input.operand(), self.input_scales_by_row.buffer()),
                    WeightRef::Fp8Block128 {
                        weight: self.weight.operand(),
                        scales: self.weight_scales.buffer(),
                        scale_stride: (columns / BLOCK_K).next_multiple_of(SCALE_K_ALIGN),
                    },
                    Some(BLOCK_K),
                )
            })
        })?;
        device.tile().sync(graph.launch())?;
        device.runtime().read(&product)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Probes standard and FAST_ACCUM modes for one output dtype"
)]
fn probe_output_modes(
    context: &Arc<Context>,
    device: &CudaDevice,
    scratch: &mut Option<(Allocation<u8>, usize)>,
    shape: Shape,
    ptrs: ([u64; GEMM_OPERANDS], [u64; 2]),
    expected: &[f32],
    (output_dtype, rel_tol): (i32, f32),
    read_output: &dyn Fn() -> Result<Vec<f32>>,
) -> (BlockAccumModes, ProbeOutcome, ProbeOutcome) {
    let standard = probe_block_mode(
        context,
        device,
        scratch,
        shape,
        ptrs,
        expected,
        (output_dtype, false, rel_tol),
        read_output,
    );
    let fast_accum = probe_block_mode(
        context,
        device,
        scratch,
        shape,
        ptrs,
        expected,
        (output_dtype, true, rel_tol),
        read_output,
    );
    let modes = BlockAccumModes {
        standard: standard.is_supported(),
        fast_accum: fast_accum.is_supported(),
    };
    (modes, standard, fast_accum)
}

fn verify_block_fp8_on_device(
    context: &Arc<Context>,
    device: &CudaDevice,
    kernels: &Arc<Kernels>,
    scratch: &mut Option<(Allocation<u8>, usize)>,
) -> Result<VerifiedBlockModes> {
    let [m, n, k] = VERIFY_EXTENTS;
    let shape = Shape { m, n, k };
    let fixture = VerifyFixture::upload(device, VERIFY_EXTENTS)?;
    let d_out_f32 = device.runtime().zeros::<f32>(m * n)?;
    let d_out_bf16 = device.runtime().zeros::<bf16>(m * n)?;
    let got_ref = fixture.native_product(device, kernels)?;
    let f32_gemm = fixture.gemm(BlockOutput::F32(d_out_f32.buffer()));
    let bf16_gemm = fixture.gemm(BlockOutput::Bf16(d_out_bf16.operand()));
    let scale_ptrs = f32_gemm.scale_pointers();
    let (f32_ptrs, bf16_ptrs) = (f32_gemm.pointers(), bf16_gemm.pointers());
    let read_f32 = || device.runtime().read(&d_out_f32);
    let read_bf16 = || {
        device
            .runtime()
            .read(&d_out_bf16)
            .map(|vals| vals.into_iter().map(bf16::to_f32).collect())
    };
    let (f32, f32_std, f32_fast) = probe_output_modes(
        context,
        device,
        scratch,
        shape,
        (f32_ptrs, scale_ptrs),
        &got_ref,
        (TYPE_F32, VERIFY_RELATIVE_TOLERANCE_F32),
        &read_f32,
    );
    let (bf16, bf16_std, bf16_fast) = probe_output_modes(
        context,
        device,
        scratch,
        shape,
        (bf16_ptrs, scale_ptrs),
        &got_ref,
        (TYPE_BF16, VERIFY_RELATIVE_TOLERANCE_BF16),
        &read_bf16,
    );
    let modes = VerifiedBlockModes { f32, bf16 };
    tracing::info!(
        target: "infer::cuda",
        ordinal = device.ordinal(),
        f32 = modes.f32.standard,
        f32_fast_accum = modes.f32.fast_accum,
        bf16 = modes.bf16.standard,
        bf16_fast_accum = modes.bf16.fast_accum,
        f32_status = %f32_std.summary(),
        f32_fast_accum_status = %f32_fast.summary(),
        bf16_status = %bf16_std.summary(),
        bf16_fast_accum_status = %bf16_fast.summary(),
        "probed cuBLASLt BLK128x128_32F x VEC128_32F modes"
    );
    Ok(modes)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Mode probe binds device context, fixture reference, descriptor flags, and output reader"
)]
fn probe_block_mode(
    context: &Arc<Context>,
    device: &CudaDevice,
    scratch: &mut Option<(Allocation<u8>, usize)>,
    shape: Shape,
    (pointers, scale_ptrs): ([u64; GEMM_OPERANDS], [u64; 2]),
    expected: &[f32],
    (output_dtype, fast_accum, rel_tol): (i32, bool, f32),
    read_output: &dyn Fn() -> Result<Vec<f32>>,
) -> ProbeOutcome {
    if let Err(err) = device.reclaim_barrier(ColdPath::tuning()) {
        return ProbeOutcome::LaunchFailed {
            tried: 0,
            last_error: err.to_string(),
        };
    }
    let descriptors = match make_descriptors_with_scales(
        context,
        shape,
        (BLK128X128_32F, VEC128_32F),
        Some(scale_ptrs),
        output_dtype,
        fast_accum,
    ) {
        Ok(descriptors) => descriptors,
        Err(err) => return ProbeOutcome::DescriptorError(err.to_string()),
    };
    let Ok(max_ws) = u64::try_from(MAX_WORKSPACE_BYTES) else {
        return ProbeOutcome::HeuristicError("workspace bound overflow".to_owned());
    };
    let candidates = match heuristic_candidates_with_workspace(context, &descriptors, max_ws) {
        Ok(candidates) => candidates,
        Err(err) => return ProbeOutcome::HeuristicError(err.to_string()),
    };
    let mut tried = 0_usize;
    let mut last_error = String::new();
    let mut ran = false;
    for candidate in &candidates {
        if candidate.state != SUCCESS || candidate.workspace > MAX_WORKSPACE_BYTES {
            continue;
        }
        tried += 1;
        let prepared = Prepared {
            descriptors: Arc::clone(&descriptors),
            algo: candidate.algo,
            workspace: candidate.workspace,
        };
        let workspace = match ensure_workspace_slot(device, scratch, prepared.workspace) {
            Ok(ws) => ws,
            Err(err) => {
                last_error = err.to_string();
                continue;
            }
        };
        match launch(context, &prepared, pointers, Some(scale_ptrs), workspace) {
            Ok(()) => match device.reclaim_barrier(ColdPath::tuning()) {
                Ok(()) => {
                    ran = true;
                    break;
                }
                Err(err) => last_error = err.to_string(),
            },
            Err(err) => last_error = err.to_string(),
        }
    }
    if tried == 0 {
        return ProbeOutcome::NoCandidates;
    }
    if !ran {
        return ProbeOutcome::LaunchFailed { tried, last_error };
    }
    let got = match read_output() {
        Ok(got) => got,
        Err(err) => return ProbeOutcome::ReadbackError(err.to_string()),
    };
    check_probe_numerics(&got, expected, rel_tol)
}

pub(super) fn check_probe_numerics(got: &[f32], expected: &[f32], rel_tol: f32) -> ProbeOutcome {
    let mut max_abs_err = 0.0_f32;
    let mut max_abs_ref = 0.0_f32;
    for (&actual, &ref_val) in got.iter().zip(expected) {
        if !actual.is_finite() || !ref_val.is_finite() {
            return ProbeOutcome::NonFinite;
        }
        max_abs_err = max_abs_err.max((actual - ref_val).abs());
        max_abs_ref = max_abs_ref.max(ref_val.abs());
    }
    if max_abs_ref < VERIFY_MIN_SIGNAL {
        return ProbeOutcome::SignalTooLow { max_abs_ref };
    }
    if max_abs_err > rel_tol * max_abs_ref {
        return ProbeOutcome::ToleranceExceeded {
            max_abs_err,
            max_abs_ref,
            rel_tol,
        };
    }
    ProbeOutcome::Supported
}

/// Host values of a [`VerifyFixture`].
struct HostFixture {
    input: Vec<f8e4m3fn>,
    input_scales_by_row: Vec<f32>,
    input_scales: Vec<f32>,
    weight: Vec<f8e4m3fn>,
    weight_scales: Vec<f32>,
}

fn build_verify_fixtures([rows, outputs, columns]: [usize; GEMM_OPERANDS]) -> Result<HostFixture> {
    let blocks = columns / BLOCK_K;
    let blocks_padded = blocks.next_multiple_of(SCALE_K_ALIGN);
    let row_blocks = outputs.div_ceil(BLOCK_K);
    let code_for = |idx: usize| -> Result<f8e4m3fn> {
        let sign = if idx.is_multiple_of(2) {
            0
        } else {
            FP8_SIGN_MASK
        };
        let mantissa = u8::try_from(idx % FP8_CODE_SPAN).map_err(|e| error(e.to_string()))?;
        Ok(f8e4m3fn(FP8_BASE_CODE.wrapping_add(mantissa) | sign))
    };
    let scale = |index: usize, modulus: usize, step: f32| -> Result<f32> {
        let steps = u16::try_from(index % modulus).map_err(|e| error(e.to_string()))?;
        Ok(step.mul_add(f32::from(steps), SCALE_BASE))
    };
    let input = (0..rows * columns)
        .map(|i| code_for(i.wrapping_mul(X_CODE_MUL)))
        .collect::<Result<_>>()?;
    let weight = (0..outputs * columns)
        .map(|i| code_for(i.wrapping_mul(W_CODE_MUL)))
        .collect::<Result<_>>()?;
    let mut input_scales_by_row = vec![0.0_f32; rows * blocks];
    let mut input_scales = vec![0.0_f32; blocks * rows];
    for m in 0..rows {
        for b in 0..blocks {
            let value = scale(m * blocks + b, SCALE_MOD_X, SCALE_STEP_X)?;
            input_scales_by_row[m * blocks + b] = value;
            input_scales[b * rows + m] = value;
        }
    }
    let mut weight_scales = vec![0.0_f32; row_blocks * blocks_padded];
    for rb in 0..row_blocks {
        for b in 0..blocks {
            weight_scales[rb * blocks_padded + b] =
                scale(rb * blocks + b, SCALE_MOD_W, SCALE_STEP_W)?;
        }
    }
    Ok(HostFixture {
        input,
        input_scales_by_row,
        input_scales,
        weight,
        weight_scales,
    })
}
