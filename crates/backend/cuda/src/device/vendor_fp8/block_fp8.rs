//! Self-verified cuBLASLt `BLK128x128_32F x VEC128_32F` block-scaled FP8 GEMM support.
//! Validates layout and numerical agreement against the native MMA kernel once per device
//! before enabling hardware block-scaled tensor-core dispatch.

use super::{
    ALIGNMENT, BLK128X128_32F, Context, GEMM_OPERANDS, MAX_WORKSPACE_BYTES, Prepared, SUCCESS,
    Shape, VEC128_32F, ensure_workspace_slot, error, heuristic_candidates_with_workspace, launch,
    make_descriptors_with_scales, owners, same_context,
};
use crate::device::{ColdPath, CudaDevice, device_error};
use crate::kernel_source::runtime::{Allocation, f8e4m3fn};
use infer_core::{Error, ErrorCode, Result};
use infer_cuda_kernels::contract::{
    Buffer, Foreign, Fp8, GemmLoop, GemmPlan, Kernels, Recording, WeightRef,
};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

const BLOCK_K: usize = 128;
const SCALE_K_ALIGN: usize = 4;
const MN_ALIGN: usize = 4;
const SCALE_ALIGNMENT: u64 = 16;
const TILE_PLACEHOLDER: [usize; 2] = [32, 64];

const VERIFY_M: usize = 128;
const VERIFY_N: usize = 256;
const VERIFY_K: usize = 256;
/// Largest difference between the two products, as a share of the largest output. Hopper's FP8
/// tensor cores accumulate with about 14 bits, so two correct products differ by the order of
/// their sums; a wrong layout or scale differs by a large part of the output.
const VERIFY_RELATIVE_TOLERANCE: f32 = 1.0 / 256.0;
const VERIFY_MIN_SIGNAL: f32 = 0.1;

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

fn verified_cache() -> &'static Mutex<BTreeMap<usize, bool>> {
    static VERIFIED: OnceLock<Mutex<BTreeMap<usize, bool>>> = OnceLock::new();
    VERIFIED.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Cached block-scaled FP8 verification result for CUDA device `ordinal`, if already probed.
pub(super) fn probe_cache(ordinal: usize) -> Option<bool> {
    verified_cache()
        .lock()
        .ok()
        .and_then(|guard| guard.get(&ordinal).copied())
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
    pub output: Buffer<'a, f32>,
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

pub(super) struct State {
    ordinal: usize,
    verified: Option<bool>,
    prepared: BTreeMap<Shape, Arc<Prepared>>,
    rejected: BTreeSet<Shape>,
}

impl State {
    pub(super) const fn new(ordinal: usize) -> Self {
        Self {
            ordinal,
            verified: None,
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
    ) -> bool {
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
            self.record_verified(false);
            return false;
        };
        let verified = match verify_block_fp8_on_device(context, device, kernels, scratch) {
            Ok(ok) => ok,
            Err(reason) => {
                tracing::debug!(
                    target: "infer::tuning",
                    ordinal = self.ordinal,
                    %reason,
                    "cuBLASLt block-scaled FP8 probe declined; using native MMA"
                );
                false
            }
        };
        self.record_verified(verified);
        verified
    }

    fn record_verified(&mut self, ok: bool) {
        self.verified = Some(ok);
        if let Ok(mut guard) = verified_cache().lock() {
            guard.insert(self.ordinal, ok);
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
        if !self.verify_support(context, device, kernels, scratch) {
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
        if self.prepared.contains_key(&shape) {
            return Ok(true);
        }
        if self.rejected.contains(&shape) {
            return Ok(false);
        }
        device
            .reclaim_barrier(ColdPath::tuning())
            .map_err(|e| error(e.to_string()))?;
        for pointer in gemm.pointers().into_iter().chain(gemm.scale_pointers()) {
            same_context(context, pointer)?;
        }
        let descriptors = make_descriptors_with_scales(
            context,
            shape,
            (BLK128X128_32F, VEC128_32F),
            Some(gemm.scale_pointers()),
        )?;
        let max_ws = u64::try_from(MAX_WORKSPACE_BYTES).map_err(|e| error(e.to_string()))?;
        let candidates = heuristic_candidates_with_workspace(context, &descriptors, max_ws)?;
        for candidate in &candidates {
            if candidate.state != SUCCESS || candidate.workspace > MAX_WORKSPACE_BYTES {
                continue;
            }
            let prepared = Prepared {
                descriptors: Arc::clone(&descriptors),
                algo: candidate.algo,
                workspace: candidate.workspace,
            };
            let workspace = ensure_workspace_slot(device, scratch, prepared.workspace)?;
            if launch(
                context,
                &prepared,
                gemm.pointers(),
                Some(gemm.scale_pointers()),
                workspace,
            )
            .is_ok()
            {
                device
                    .reclaim_barrier(ColdPath::tuning())
                    .map_err(|e| error(e.to_string()))?;
                self.prepared.insert(shape, Arc::new(prepared));
                return Ok(true);
            }
        }
        self.rejected.insert(shape);
        Ok(false)
    }

    pub(super) fn can_record(
        &self,
        scratch: Option<&(Allocation<u8>, usize)>,
        gemm: BlockGemm<'_>,
    ) -> bool {
        if self.verified != Some(true) || !gemm.aligned() {
            return false;
        }
        let Ok(shape) = gemm.shape() else {
            return false;
        };
        let Some(prepared) = self.prepared.get(&shape) else {
            return false;
        };
        match (prepared.workspace, scratch) {
            (0, _) => true,
            (bytes, Some((_, len))) => *len >= bytes,
            _ => false,
        }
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
        if self.verified != Some(true) || !gemm.aligned() {
            return Ok(false);
        }
        let shape = gemm.shape()?;
        let Some(prepared) = self.prepared.get(&shape) else {
            return Ok(false);
        };
        for pointer in gemm.pointers().into_iter().chain(gemm.scale_pointers()) {
            same_context(context, pointer)?;
        }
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

struct GemmFp8Block {
    context: Arc<Context>,
    prepared: Arc<Prepared>,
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
}

fn verify_block_fp8_on_device(
    context: &Arc<Context>,
    device: &CudaDevice,
    kernels: &Arc<Kernels>,
    scratch: &mut Option<(Allocation<u8>, usize)>,
) -> Result<bool> {
    let blocks = VERIFY_K / BLOCK_K;
    let blocks_padded = blocks.next_multiple_of(SCALE_K_ALIGN);
    let row_blocks = VERIFY_N.div_ceil(BLOCK_K);
    let shape = Shape {
        m: VERIFY_M,
        n: VERIFY_N,
        k: VERIFY_K,
    };

    let (x_codes, w_codes, x_scales_rm, x_scales_t, w_scales_compact) =
        build_verify_fixtures(blocks, blocks_padded, row_blocks)?;
    let runtime = device.runtime();
    let d_x = runtime.upload(x_codes)?;
    let d_w = runtime.upload(w_codes)?;
    let d_xs_rm = runtime.upload(x_scales_rm)?;
    let d_xs_t = runtime.upload(x_scales_t)?;
    let d_ws = runtime.upload(w_scales_compact)?;
    let d_out_lt = runtime.zeros::<f32>(VERIFY_M * VERIFY_N)?;
    let d_out_ref = runtime.zeros::<f32>(VERIFY_M * VERIFY_N)?;

    device
        .reclaim_barrier(ColdPath::tuning())
        .map_err(|e| error(e.to_string()))?;
    let scale_ptrs = [d_ws.buffer().address(), d_xs_t.buffer().address()];
    let descriptors = make_descriptors_with_scales(
        context,
        shape,
        (BLK128X128_32F, VEC128_32F),
        Some(scale_ptrs),
    )?;
    let max_ws = u64::try_from(MAX_WORKSPACE_BYTES).map_err(|e| error(e.to_string()))?;
    let candidates = heuristic_candidates_with_workspace(context, &descriptors, max_ws)?;
    if candidates.is_empty() {
        return Ok(false);
    }

    let pointers = [
        d_x.operand().address(),
        d_w.operand().address(),
        d_out_lt.buffer().address(),
    ];
    let Some((max_abs_err, max_abs_ref)) = run_verify_comparison(
        context,
        device,
        kernels,
        scratch,
        &descriptors,
        &candidates,
        pointers,
        scale_ptrs,
        VerifyBuffers {
            x: &d_x,
            w: &d_w,
            xs_rm: &d_xs_rm,
            ws: &d_ws,
            out_lt: &d_out_lt,
            out_ref: &d_out_ref,
        },
        blocks_padded,
    )?
    else {
        return Ok(false);
    };

    let tolerance = VERIFY_RELATIVE_TOLERANCE * max_abs_ref;
    let ok = max_abs_err <= tolerance;
    if ok {
        tracing::info!(
            target: "infer::cuda",
            ordinal = device.ordinal(),
            max_abs_err,
            tolerance,
            "verified cuBLASLt BLK128x128_32F x VEC128_32F block FP8 GEMM"
        );
    } else {
        tracing::warn!(
            target: "infer::cuda",
            ordinal = device.ordinal(),
            max_abs_err,
            tolerance,
            "cuBLASLt block FP8 GEMM failed self-verification; falling back to native MMA"
        );
    }
    Ok(ok)
}

#[expect(
    clippy::type_complexity,
    reason = "Deterministic self-verification builds five distinct host fixture buffers in one pass"
)]
fn build_verify_fixtures(
    blocks: usize,
    blocks_padded: usize,
    row_blocks: usize,
) -> Result<(Vec<f8e4m3fn>, Vec<f8e4m3fn>, Vec<f32>, Vec<f32>, Vec<f32>)> {
    let code_for = |idx: usize| -> Result<f8e4m3fn> {
        let sign = if idx.is_multiple_of(2) {
            0
        } else {
            FP8_SIGN_MASK
        };
        let mantissa = u8::try_from(idx % FP8_CODE_SPAN).map_err(|e| error(e.to_string()))?;
        Ok(f8e4m3fn(FP8_BASE_CODE.wrapping_add(mantissa) | sign))
    };
    let x_codes: Vec<f8e4m3fn> = (0..VERIFY_M * VERIFY_K)
        .map(|i| code_for(i.wrapping_mul(X_CODE_MUL)))
        .collect::<Result<_>>()?;
    let w_codes: Vec<f8e4m3fn> = (0..VERIFY_N * VERIFY_K)
        .map(|i| code_for(i.wrapping_mul(W_CODE_MUL)))
        .collect::<Result<_>>()?;

    let mut x_scales_rm = vec![0.0_f32; VERIFY_M * blocks];
    let mut x_scales_t = vec![0.0_f32; blocks * VERIFY_M];
    for m in 0..VERIFY_M {
        for b in 0..blocks {
            let step = f32::from(
                u16::try_from((m * blocks + b) % SCALE_MOD_X).map_err(|e| error(e.to_string()))?,
            );
            let val = SCALE_STEP_X.mul_add(step, SCALE_BASE);
            x_scales_rm[m * blocks + b] = val;
            x_scales_t[b * VERIFY_M + m] = val;
        }
    }

    let mut w_scales_compact = vec![0.0_f32; row_blocks * blocks_padded];
    for rb in 0..row_blocks {
        for b in 0..blocks {
            let step = f32::from(
                u16::try_from((rb * blocks + b) % SCALE_MOD_W).map_err(|e| error(e.to_string()))?,
            );
            w_scales_compact[rb * blocks_padded + b] = SCALE_STEP_W.mul_add(step, SCALE_BASE);
        }
    }

    Ok((x_codes, w_codes, x_scales_rm, x_scales_t, w_scales_compact))
}

#[derive(Clone, Copy)]
struct VerifyBuffers<'a> {
    x: &'a Allocation<f8e4m3fn>,
    w: &'a Allocation<f8e4m3fn>,
    xs_rm: &'a Allocation<f32>,
    ws: &'a Allocation<f32>,
    out_lt: &'a Allocation<f32>,
    out_ref: &'a Allocation<f32>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Verification helper compares one cublasLt launch against the native MMA graph on preallocated buffers"
)]
fn run_verify_comparison(
    context: &Arc<Context>,
    device: &CudaDevice,
    kernels: &Arc<Kernels>,
    scratch: &mut Option<(Allocation<u8>, usize)>,
    descriptors: &Arc<super::Descriptors>,
    candidates: &[super::Heuristic],
    pointers: [u64; GEMM_OPERANDS],
    scale_ptrs: [u64; 2],
    buffers: VerifyBuffers<'_>,
    w_scale_stride: usize,
) -> Result<Option<(f32, f32)>> {
    let VerifyBuffers {
        x: d_x,
        w: d_w,
        xs_rm: d_xs_rm,
        ws: d_ws,
        out_lt: d_out_lt,
        out_ref: d_out_ref,
    } = buffers;
    let mut lt_ran = false;
    for candidate in candidates {
        if candidate.state != SUCCESS || candidate.workspace > MAX_WORKSPACE_BYTES {
            continue;
        }
        let prepared = Prepared {
            descriptors: Arc::clone(descriptors),
            algo: candidate.algo,
            workspace: candidate.workspace,
        };
        let workspace = ensure_workspace_slot(device, scratch, prepared.workspace)?;
        if launch(context, &prepared, pointers, Some(scale_ptrs), workspace).is_ok() {
            device
                .reclaim_barrier(ColdPath::tuning())
                .map_err(|e| error(e.to_string()))?;
            lt_ran = true;
            break;
        }
    }
    if !lt_ran {
        return Ok(None);
    }

    let ref_graph = device.tile().capture(|scope| {
        let plan = GemmPlan {
            main_loop: GemmLoop::Plain,
            rows: VERIFY_M,
            outputs: VERIFY_N,
            columns: VERIFY_K,
            tile: TILE_PLACEHOLDER,
        };
        kernels.projection.gemm_fp8_mma(
            scope,
            &plan,
            d_out_ref.buffer(),
            (d_x.operand(), d_xs_rm.buffer()),
            WeightRef::Fp8Block128 {
                weight: d_w.operand(),
                scales: d_ws.buffer(),
                scale_stride: w_scale_stride,
            },
            Some(BLOCK_K),
        )
    })?;
    device.tile().sync(ref_graph.launch())?;

    let got_lt = device.runtime().read(d_out_lt)?;
    let got_ref = device.runtime().read(d_out_ref)?;
    let mut max_abs_err = 0.0_f32;
    let mut max_abs_ref = 0.0_f32;
    for (&actual, &expected) in got_lt.iter().zip(&got_ref) {
        if !actual.is_finite() || !expected.is_finite() {
            return Ok(Some((f32::INFINITY, max_abs_ref)));
        }
        max_abs_err = max_abs_err.max((actual - expected).abs());
        max_abs_ref = max_abs_ref.max(expected.abs());
    }
    if max_abs_ref < VERIFY_MIN_SIGNAL {
        return Ok(None);
    }
    Ok(Some((max_abs_err, max_abs_ref)))
}
