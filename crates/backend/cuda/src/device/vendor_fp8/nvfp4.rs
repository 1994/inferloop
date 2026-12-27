//! cuBLASLt NVFP4 projections, the default wherever the library offers an algorithm.
//!
//! [`Support::prepare`] asks the library for one before capture; [`Support::record`] launches only
//! shapes that have been prepared, so a capture never queries the library.
use super::{A_SCALE_MODE, A_SCALE_POINTER, B_SCALE_MODE, B_SCALE_POINTER};
use super::{
    ALIGNMENT, COMPUTE_F32, Context, Descriptors, GEMM_RANK, MATRIX_LAYOUTS, OP_N, OP_T, Prepared,
    Shape, TRANSA, TRANSB, TYPE_F32, error, heuristic_candidates, owners, same_context, set,
    status,
};
use crate::constants::NVFP4_GROUP_SIZE;
use infer_core::{Error, ErrorCode, Result};
use infer_cuda_kernels::contract::{
    Bf16, Buffer, Foreign, ForeignTrace, Fp4Pair, Fp4ScalePlan, Fp8, Kernels, Owner, Recording,
};
use infer_ir::DType;
use std::{collections::BTreeMap, ffi::c_void, ptr::null_mut, sync::Arc};

/// CUDA 13 `library_types.h`: BF16.
const TYPE_BF16: i32 = 14;
/// CUDA 13 `library_types.h`: packed E2M1 pairs.
const TYPE_FP4: i32 = 33;
/// CUDA 13 cublasLt.h: one UE4M3 scale per sixteen elements.
const VEC16_UE4M3: i32 = 1;
/// Packed E2M1 values per stored byte.
const CODES_PER_BYTE: usize = 2;
/// Scale address the algorithm query sees. The query refuses a null one but never reads it; a
/// launch sets the real addresses.
const QUERY_SCALES: u64 = ALIGNMENT as u64;
/// Byte alignment the library's plans assume of every operand, including the product.
pub const PRODUCT_ALIGNMENT: usize = ALIGNMENT as usize;

/// Element type a projection writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProductType {
    F32,
    Bf16,
}

/// Row-major `[m, n]` destination of a projection.
#[derive(Clone, Copy)]
pub enum Product<'a> {
    F32(Buffer<'a, f32>),
    Bf16(Buffer<'a, Bf16>),
}

impl<'a> Product<'a> {
    const fn kind(self) -> ProductType {
        match self {
            Self::F32(_) => ProductType::F32,
            Self::Bf16(_) => ProductType::Bf16,
        }
    }

    const fn address(self) -> u64 {
        match self {
            Self::F32(buffer) => buffer.address(),
            Self::Bf16(buffer) => buffer.address(),
        }
    }

    const fn len(self) -> usize {
        match self {
            Self::F32(buffer) => buffer.len(),
            Self::Bf16(buffer) => buffer.len(),
        }
    }

    const fn owner(self) -> Option<&'a Owner> {
        match self {
            Self::F32(buffer) => buffer.owner(),
            Self::Bf16(buffer) => buffer.owner(),
        }
    }
}

/// An NVFP4 weight as its checkpoint stores it.
#[derive(Clone, Copy)]
pub struct Weight<'a> {
    pub codes: Buffer<'a, Fp4Pair>,
    pub scales: Buffer<'a, Fp8>,
    /// Global scale the codes were quantized with.
    pub global: f32,
}

/// `product[m, n] = input[m, k] x weight[n, k]^T` over FP4 codes and block scales.
pub struct Gemm<'a> {
    pub weight: Weight<'a>,
    /// Global scale the activation codes were quantized with.
    pub scale: f32,
    pub codes: Buffer<'a, Fp4Pair>,
    pub scales: Buffer<'a, Fp8>,
    /// Holds both operands' tiled scales during the launch: [`tiled_bytes`].
    pub tiles: Buffer<'a, Fp8>,
    pub product: Product<'a>,
    /// `[m, n, k]`, with `k` counting FP4 codes.
    pub extents: [usize; GEMM_RANK],
}

/// Bytes of tiled weight and input scales the library reads for `[m, n, k]`; `None` when the
/// extents do not fill whole tiles along `k`.
#[must_use]
pub fn tiled_bytes([m, n, k]: [usize; GEMM_RANK]) -> Option<usize> {
    let [weight, input] = scale_plans([m, n, k])?;
    tiled(&weight)?.checked_add(tiled(&input)?)
}

/// Scale plans of the weight and the input.
fn scale_plans([m, n, k]: [usize; GEMM_RANK]) -> Option<[Fp4ScalePlan; 2]> {
    k.is_multiple_of(NVFP4_GROUP_SIZE).then(|| {
        let groups = k / NVFP4_GROUP_SIZE;
        [n, m].map(|rows| Fp4ScalePlan { rows, groups })
    })
}

/// Tiled extent rounded so that what follows it stays aligned.
fn tiled(plan: &Fp4ScalePlan) -> Option<usize> {
    plan.tiled_bytes()?
        .checked_next_multiple_of(usize::try_from(ALIGNMENT).ok()?)
}

type PlanKey = (Shape, ProductType);

/// Algorithms the library offered, by shape. `None` records a shape it does not support.
pub struct Support {
    context: Option<Arc<Context>>,
    plans: BTreeMap<PlanKey, Option<Arc<Prepared>>>,
    kernels: Arc<Kernels>,
}

impl Support {
    pub(crate) fn new(shared: &super::Support) -> Self {
        Self {
            context: shared.context.clone().filter(|context| {
                let target = context.device.target();
                target.supports_compute(DType::Fp4E2M1)
                    && shared.kernels.projection.feeds_library_fp4()
            }),
            plans: BTreeMap::new(),
            kernels: Arc::clone(&shared.kernels),
        }
    }

    /// Whether the library runs `[m, n, k]` with this product type, asking it on first use. A
    /// library too old for FP4 descriptors rejects them, which counts as no.
    pub(crate) fn prepare(&mut self, extents: [usize; GEMM_RANK], product: ProductType) -> bool {
        let Some(context) = &self.context else {
            return false;
        };
        let [m, n, k] = extents;
        if m == 0 || n == 0 || k == 0 || tiled_bytes(extents).is_none() {
            return false;
        }
        let key = (Shape { m, n, k }, product);
        if let Some(plan) = self.plans.get(&key) {
            return plan.is_some();
        }
        let plan = algorithm(context, key).unwrap_or_else(|error| {
            tracing::warn!(target: "infer::cuda", %error, "cuBLASLt rejected an FP4 projection");
            None
        });
        let offered = plan.is_some();
        self.plans.insert(key, plan);
        offered
    }

    /// Pure shape and prepared-table check matching [`Self::can_record`] without inspecting live
    /// output buffers (still requires `tiles_len` to hold the tiled block scales).
    pub(crate) fn can_record_shape(
        &self,
        extents: [usize; GEMM_RANK],
        product: ProductType,
        tiles_len: usize,
    ) -> bool {
        let [m, n, k] = extents;
        let key = (Shape { m, n, k }, product);
        matches!(self.plans.get(&key), Some(Some(_)))
            && tiled_bytes(extents).is_some_and(|bytes| bytes <= tiles_len)
    }

    /// Whether `(extents, product)` was prepared in this support's algorithm table.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Consumed by LoweredGraph (T9 Step 1 parity, Step 2 production)"
        )
    )]
    pub(crate) fn is_prepared(&self, extents: [usize; GEMM_RANK], product: ProductType) -> bool {
        let [m, n, k] = extents;
        matches!(self.plans.get(&(Shape { m, n, k }, product)), Some(Some(_)))
    }

    /// Whether [`Self::record`] accepts `gemm`: its shape was prepared and its product and tiles
    /// fit what the library asks of them.
    pub(crate) fn can_record(&self, gemm: &Gemm<'_>) -> bool {
        self.can_record_shape(gemm.extents, gemm.product.kind(), gemm.tiles.len())
            && gemm.product.address().is_multiple_of(u64::from(ALIGNMENT))
    }

    /// Record a prepared shape; `false` records nothing.
    /// # Errors
    /// Fails when a buffer disagrees with the extents or recording a node fails, which aborts
    /// the containing capture.
    pub(crate) fn record(&self, scope: &Recording<'_>, gemm: &Gemm<'_>) -> Result<bool> {
        let [m, n, k] = gemm.extents;
        let key = (Shape { m, n, k }, gemm.product.kind());
        let (Some(context), Some(Some(prepared))) = (&self.context, self.plans.get(&key)) else {
            return Ok(false);
        };
        let Weight {
            codes: weight,
            scales: weight_scales,
            global,
        } = gemm.weight;
        let half = k / CODES_PER_BYTE;
        let _ = gemm.codes.require("FP4 activation codes", m * half)?;
        let _ = weight.require("FP4 weight codes", n * half)?;
        if gemm.product.len() != m * n {
            return Err(error("FP4 product extent"));
        }
        let plans = scale_plans(gemm.extents).ok_or_else(|| error("FP4 scale extents"))?;
        let split = tiled(&plans[0]).ok_or_else(|| error("FP4 weight scale tiles"))?;
        // The tiles are shared by projections of several shapes, so each launch takes its own part.
        let bytes = |plan: &Fp4ScalePlan| {
            plan.tiled_bytes()
                .ok_or_else(|| error("FP4 scale tile extents"))
        };
        let weight_tiles = gemm.tiles.slice(0..bytes(&plans[0])?)?;
        let input_tiles = gemm.tiles.slice(split..split + bytes(&plans[1])?)?;
        for (plan, out, scales) in [
            (&plans[0], weight_tiles, weight_scales),
            (&plans[1], input_tiles, gemm.scales),
        ] {
            self.kernels
                .projection
                .tile_fp4_scales(scope, plan, out, scales)?;
        }
        let node = Node {
            context: Arc::clone(context),
            prepared: Arc::clone(prepared),
            extents: gemm.extents,
            product_kind: gemm.product.kind(),
            weight: weight.address(),
            input: gemm.codes.address(),
            product: gemm.product.address(),
            scales: [weight_tiles.address(), input_tiles.address()],
            alpha: 1.0 / (global * gemm.scale),
        };
        if !node.usable()? {
            return Err(error("FP4 projection operand alignment or scale"));
        }
        // The library's node keeps no owner, so the graph holds everything it reads.
        let mut keep = owners([
            gemm.codes.owner(),
            weight.owner(),
            gemm.tiles.owner(),
            gemm.product.owner(),
        ]);
        let handles: [Owner; 2] = [context.clone(), prepared.clone()];
        keep.extend(handles);
        scope.foreign(node, keep)?;
        Ok(true)
    }
}

#[expect(
    unsafe_code,
    reason = "Owned descriptors use the documented CUDA 13 FP4 layout and scale-mode ABI"
)]
fn algorithm(context: &Context, (shape, product): PlanKey) -> Result<Option<Arc<Prepared>>> {
    let api = context.api;
    let _guard = context
        .calls
        .lock()
        .map_err(|_| error("vendor FP4 heuristic mutex"))?;
    let mut owned = Descriptors {
        api,
        desc: null_mut(),
        layouts: [null_mut(); MATRIX_LAYOUTS],
    };
    status(
        // SAFETY: `owned` uniquely holds the output handle slot and its Drop cleans up partial
        // construction.
        unsafe { (api.desc_create)(&raw mut owned.desc, COMPUTE_F32, TYPE_F32) },
        "FP4 descriptor",
    )?;
    set(api, owned.desc, TRANSA, OP_T)?;
    set(api, owned.desc, TRANSB, OP_N)?;
    set(api, owned.desc, A_SCALE_MODE, VEC16_UE4M3)?;
    set(api, owned.desc, B_SCALE_MODE, VEC16_UE4M3)?;
    for attribute in [A_SCALE_POINTER, B_SCALE_POINTER] {
        set(api, owned.desc, attribute, QUERY_SCALES as *const c_void)?;
    }
    let product = match product {
        ProductType::F32 => TYPE_F32,
        ProductType::Bf16 => TYPE_BF16,
    };
    let Shape { m, n, k } = shape;
    for (layout, (dtype, rows, columns)) in owned.layouts.iter_mut().zip([
        (TYPE_FP4, k, n),
        (TYPE_FP4, k, m),
        (product, n, m),
        (product, n, m),
    ]) {
        let [rows, columns] = [rows, columns]
            .map(|extent| u64::try_from(extent).map_err(|_| error("FP4 layout extent")));
        let rows = rows?;
        status(
            // SAFETY: Each slot is uniquely held by `owned` and written once by a creation call.
            unsafe {
                (api.layout_create)(&raw mut *layout, dtype, rows, columns?, rows.cast_signed())
            },
            "FP4 layout",
        )?;
    }
    let owned = Arc::new(owned);
    let offered = heuristic_candidates(context, &owned)?
        .into_iter()
        .find(|candidate| candidate.state == 0 && candidate.workspace == 0);
    if offered.is_none() {
        tracing::debug!(target: "infer::tuning", ?shape, "cuBLASLt offers no FP4 algorithm");
    }
    Ok(offered.map(|candidate| {
        Arc::new(Prepared {
            descriptors: owned,
            algo: candidate.algo,
            workspace: 0,
        })
    }))
}

/// One captured library launch.
struct Node {
    context: Arc<Context>,
    prepared: Arc<Prepared>,
    extents: [usize; GEMM_RANK],
    product_kind: ProductType,
    weight: u64,
    input: u64,
    product: u64,
    scales: [u64; 2],
    alpha: f32,
}

impl Node {
    fn usable(&self) -> Result<bool> {
        let [weight_scales, input_scales] = self.scales;
        for pointer in [
            self.weight,
            self.input,
            self.product,
            weight_scales,
            input_scales,
        ] {
            same_context(&self.context, pointer)?;
            if !pointer.is_multiple_of(u64::from(ALIGNMENT)) {
                return Ok(false);
            }
        }
        Ok(self.alpha.is_finite() && self.alpha > 0.0)
    }
}

impl Foreign for Node {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        self.matmul(stream)
            .map_err(|error| Error::new(ErrorCode::Backend, error.to_string()))
    }

    fn trace(&self) -> Option<ForeignTrace> {
        let [m, n, k] = self.extents;
        Some(ForeignTrace {
            name: "cublaslt::gemm_nvfp4",
            scalars: vec![
                u64::try_from(m).unwrap_or(u64::MAX),
                u64::try_from(n).unwrap_or(u64::MAX),
                u64::try_from(k).unwrap_or(u64::MAX),
                u64::from(matches!(self.product_kind, ProductType::Bf16)),
                u64::from(self.alpha.to_bits()),
            ],
        })
    }
}

#[expect(
    unsafe_code,
    reason = "Validated live FP4 operands, owned descriptors and serialized zero-workspace Lt capture"
)]
impl Node {
    fn matmul(&self, stream: *mut c_void) -> Result<()> {
        if stream != self.context.stream.cast() {
            return Err(error("vendor FP4 stream mismatch"));
        }
        let _guard = self
            .context
            .calls
            .lock()
            .map_err(|_| error("vendor FP4 handle mutex"))?;
        for (attribute, pointer) in [A_SCALE_POINTER, B_SCALE_POINTER]
            .into_iter()
            .zip(self.scales)
        {
            set(
                self.context.api,
                self.prepared.desc,
                attribute,
                pointer as *const c_void,
            )?;
        }
        let beta = 0.0_f32;
        status(
            // SAFETY: `Support::record` checked every extent, the context and the alignment. The
            // graph's owners keep operands and descriptors alive through every replay, and the
            // library copies the host scalars and scale pointers while capturing.
            unsafe {
                (self.context.api.matmul)(
                    self.context.handle,
                    self.prepared.desc,
                    (&raw const self.alpha).cast(),
                    self.weight as *const c_void,
                    self.prepared.layouts[0],
                    self.input as *const c_void,
                    self.prepared.layouts[1],
                    (&raw const beta).cast(),
                    self.product as *const c_void,
                    self.prepared.layouts[2],
                    self.product as *mut c_void,
                    self.prepared.layouts[3],
                    &raw const self.prepared.algo,
                    null_mut(),
                    0,
                    self.context.stream,
                )
            },
            "FP4 matmul",
        )
    }
}

#[cfg(test)]
mod tests;
