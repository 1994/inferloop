//! The Hopper tile kernels of a block-FP8 product, checked once and timed beside `cublasLt`.
use super::{BlockGemm, BlockOutput, ProbeOutcome, VERIFY_RELATIVE_TOLERANCE_BF16, VerifyFixture};
use super::{check_probe_numerics, error, owners};
use crate::device::vendor_fp8::{GEMM_OPERANDS, Shape};
use crate::device::{ColdPath, CudaDevice, device_error};
use crate::kernel_source::runtime::{
    Argument, Function, Graph, LaunchSpec, bf16, deepgemm_sm90a_image, encode_tensor_map,
};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::PROJECTION_FP8_BLOCK_DEEPGEMM;
use infer_cuda_kernels::contract::fp8_block_tile::{
    FP8_BLOCK_TILE_GRID, Fp8BlockOperands, Fp8BlockTile, SM90_SHARED_LIMIT, TILES,
};
use infer_cuda_kernels::contract::{Foreign, ForeignTrace, Kernels, Owner, Recording};
use infer_cuda_kernels::runtime::capture_trace;
use std::ffi::c_void;
use std::sync::Arc;

/// `[m, n, k]` of the numerical check: more tiles than the grid has blocks, partial tiles on both
/// sides, and output tiles that straddle two weight-scale blocks.
const VERIFY_EXTENTS: [usize; GEMM_OPERANDS] = [1_092, 4_360, 512];

/// One loaded kernel that passed its numerical check on this device.
pub(super) struct TileKernel {
    tile: Fp8BlockTile,
    function: Arc<Function>,
}

/// One product a tile kernel computes.
#[derive(Clone, Copy)]
struct TileGemm {
    operands: Fp8BlockOperands,
    shared_memory: u32,
}

impl TileKernel {
    /// Whether this kernel computes `shape`, and is not wider than the whole product.
    fn serves(&self, shape: Shape) -> Option<u32> {
        let [m, n, k] = narrow([shape.m, shape.n, shape.k])?;
        let [rows, _] = self.tile.extents();
        self.tile.serves([m, n, k]).filter(|_| m >= rows)
    }

    /// The launch of `gemm`, or `None` when the kernel cannot compute it.
    fn bind(&self, gemm: BlockGemm<'_>) -> Result<Option<TileGemm>> {
        let shape = gemm.shape()?;
        let (Some(shared_memory), Some([rows, outputs, columns]), BlockOutput::Bf16(output)) = (
            self.serves(shape),
            narrow([shape.m, shape.n, shape.k]),
            gemm.output,
        ) else {
            return Ok(None);
        };
        Ok(Some(TileGemm {
            operands: Fp8BlockOperands {
                input: gemm.input.address(),
                input_scales: gemm.input_scales.address(),
                weight: gemm.weight.address(),
                weight_scales: gemm.weight_scales.address(),
                output: output.address(),
                rows,
                outputs,
                columns,
            },
            shared_memory,
        }))
    }

    pub(super) const fn extents(&self) -> [u32; 2] {
        self.tile.extents()
    }

    /// Record `gemm`; `false` when the kernel cannot compute it.
    pub(super) fn record(
        self: &Arc<Self>,
        recording: &Recording<'_>,
        gemm: BlockGemm<'_>,
    ) -> Result<bool> {
        let Some(bound) = self.bind(gemm)? else {
            return Ok(false);
        };
        let mut keep = owners([
            gemm.input.owner(),
            gemm.input_scales.owner(),
            gemm.weight.owner(),
            gemm.weight_scales.owner(),
            gemm.output.owner(),
        ]);
        keep.push(Arc::clone(&self.function) as Owner);
        recording
            .foreign(
                RecordedTile {
                    kernel: Arc::clone(self),
                    gemm: bound,
                },
                keep,
            )
            .map_err(|e| device_error(e.to_string()))?;
        Ok(true)
    }

    /// A graph of `gemm` alone, for timing.
    pub(super) fn capture(
        self: &Arc<Self>,
        device: &CudaDevice,
        gemm: BlockGemm<'_>,
    ) -> Result<Option<Graph>> {
        let mut recorded = false;
        let graph = capture_trace::suspend(|| {
            device.tile().capture(|scope| {
                recorded = self
                    .record(scope, gemm)
                    .map_err(|e| Error::invariant(e.to_string()))?;
                Ok(())
            })
        })?;
        Ok(recorded.then_some(graph))
    }
}

struct RecordedTile {
    kernel: Arc<TileKernel>,
    gemm: TileGemm,
}

impl Foreign for RecordedTile {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        let TileGemm {
            operands,
            shared_memory,
        } = self.gemm;
        let tile = self.kernel.tile;
        let launch = LaunchSpec::grid_1d(
            Arc::clone(&self.kernel.function),
            FP8_BLOCK_TILE_GRID,
            tile.threads(),
            vec![
                Argument::Address(operands.weight_scales),
                // The grouped layout of upstream's batched kinds; this kind reads none.
                Argument::Address(0),
                Argument::U32(operands.rows),
                Argument::U32(operands.outputs),
                Argument::U32(operands.columns),
            ],
        )
        .with_shared_mem(shared_memory);
        tile.copies(&operands)
            .iter()
            .try_fold(launch, |launch, copy| {
                let words = encode_tensor_map(copy)?;
                let bytes = words.into_iter().flat_map(u64::to_ne_bytes).collect();
                Ok::<_, Error>(launch.with_struct_argument(bytes))
            })?
            .enqueue_on_stream(stream)
    }

    fn trace(&self) -> Option<ForeignTrace> {
        let Fp8BlockOperands {
            rows,
            outputs,
            columns,
            ..
        } = self.gemm.operands;
        let [tile_rows, tile_outputs] = self.kernel.extents();
        Some(ForeignTrace {
            name: "deepgemm::gemm_fp8_block",
            scalars: [rows, outputs, columns, tile_rows, tile_outputs]
                .map(u64::from)
                .to_vec(),
        })
    }
}

fn narrow(extents: [usize; GEMM_OPERANDS]) -> Option<[u32; GEMM_OPERANDS]> {
    let [m, n, k] = extents.map(|extent| u32::try_from(extent).ok());
    Some([m?, n?, k?])
}

/// Load every tile kernel this device admits and keep those that match the native kernel.
///
/// # Errors
/// Returns an error if the fatbin does not load or the check cannot run.
pub(super) fn load(device: &CudaDevice, kernels: &Kernels) -> Result<Vec<Arc<TileKernel>>> {
    if !device.target().admits(&PROJECTION_FP8_BLOCK_DEEPGEMM) {
        return Ok(Vec::new());
    }
    let Some(image) = deepgemm_sm90a_image() else {
        return Ok(Vec::new());
    };
    let module = device.tile().load_image(image).map_err(device_error)?;
    let fixture = VerifyFixture::upload(device, VERIFY_EXTENTS)?;
    let expected = fixture.native_product(device, kernels)?;
    let mut verified = Vec::with_capacity(TILES.len());
    for tile in TILES {
        let function = module
            .function_with_shared_memory(&tile.symbol(), SM90_SHARED_LIMIT)
            .map(Arc::new)
            .map_err(device_error)?;
        let kernel = Arc::new(TileKernel { tile, function });
        let outcome = verify(device, &kernel, &fixture, &expected)?;
        let [rows, outputs] = tile.extents();
        if outcome.is_supported() {
            tracing::debug!(target: "infer::cuda", rows, outputs, "verified block FP8 tile kernel");
            verified.push(kernel);
        } else {
            tracing::warn!(
                target: "infer::cuda",
                rows,
                outputs,
                status = %outcome.summary(),
                "block FP8 tile kernel failed its check and is not used"
            );
        }
    }
    tracing::info!(
        target: "infer::cuda",
        verified = verified.len(),
        built = TILES.len(),
        "checked block FP8 tile kernels"
    );
    Ok(verified)
}

fn verify(
    device: &CudaDevice,
    kernel: &Arc<TileKernel>,
    fixture: &VerifyFixture,
    expected: &[f32],
) -> Result<ProbeOutcome> {
    let [m, n, _] = VERIFY_EXTENTS;
    // Start from values no product has, so rows a launch skips cannot pass.
    let output = device.runtime().upload(vec![bf16::NAN; m * n])?;
    let Some(graph) = kernel.capture(device, fixture.gemm(BlockOutput::Bf16(output.operand())))?
    else {
        return Err(error("the block FP8 check does not fit a tile kernel"));
    };
    device.tile().sync(graph.launch())?;
    device
        .reclaim_barrier(ColdPath::tuning())
        .map_err(|e| error(e.to_string()))?;
    let got: Vec<f32> = device
        .runtime()
        .read(&output)?
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    Ok(check_probe_numerics(
        &got,
        expected,
        VERIFY_RELATIVE_TOLERANCE_BF16,
    ))
}
