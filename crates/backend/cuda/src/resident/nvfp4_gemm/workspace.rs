//! Per-program activation quantization buffers, retained as long as captured graphs.
mod preparation;
mod vendor_fp4;
use crate::device::device_error;
pub use preparation::required_bytes;
pub use vendor_fp4::{MlpExtents, MlpScales, scale_tile_bytes};

use super::quant_reuse::{CaptureQuantReuse, QuantKey, QuantKind, QuantPairRole};
use crate::buffers::{RowMajor, buffer};
use crate::constants::NVFP4_QUANT_CODES_TILE;
use crate::constants::NVFP4_QUANT_SCALES_TILE;
use crate::constants::{FP4_MMA_MIN_ROWS, FP8_BLOCK_COLUMNS, FP8_MMA_MIN_ROWS};
use crate::resident::norm_fp4;
use infer_cuda_kernels::contract::{
    Bf16, Buffer, FUSED_THREE_OUTPUTS, FUSED_TWO_OUTPUTS, Fp4Pair, Fp4QuantKind, Fp4QuantPlan, Fp8,
    Fp8QuantKind, Fp8QuantPlan, GemmLoop, GemmPlan, Kernels, NormFp4Buffers, NormFp8BlockBuffers,
    NormFp8RowBuffers, NormMaximumBuffers, QuantNormPlan, Recording, WeightRef,
};

use crate::device::vendor_fp8::{BlockGemm, BlockOutput, Gemm};
use crate::mlp::Matrix;
use crate::resident::geometry::ProgramGeometry;
use crate::resident::weights::ActivationQuantization;
use crate::tuning::fp8_gemm::Choice;
use crate::tuning::fp8_gemm::WeightKey;
use crate::tuning::resident_gemm::native_tile;

use crate::constants::{DEFAULT_TILE_COLUMNS, DEFAULT_TILE_ROWS};
use crate::kernel_source::runtime::bf16;
use crate::strategy::LinearTiling;
use crate::tuning::pool_dense::{self, Binding as PoolDenseBinding, Choice as PoolDenseChoice};
use crate::tuning::projection_budget::ProjectionShape;
use crate::tuning::resident_gemm::GemmConfig;
use crate::tuning::resident_gemm::swiglu::{self, Binding as SwigluBinding};

const FP8_FUSED3_TILE_ROWS: usize = 64;
const FP8_FUSED3_ALIGN_BYTES: u64 = 16;
const FP4_FUSED_TILE_ROWS: usize = 32;
const FP4_FUSED_TILE_OUTPUTS: usize = 64;
const FP4_FUSED_K_ALIGN: usize = 128;
const FP4_FUSED_CODE_ALIGN_BYTES: u64 = 16;
const FP4_FUSED_SCALE_ALIGN_BYTES: u64 = 8;
const FP4_SWIGLU_OUT_ALIGN_BYTES: u64 = 8;

use super::super::fp8_quant_reduction;
use super::super::norm_maximum;
use crate::kernel_source::runtime::Allocation;
use crate::kernel_source::runtime::{f4e2m1fnx2, f8e4m3fn};
use crate::tuning::resident_gemm::QUANTIZATION_ROWS;
use crate::tuning::resident_gemm::WeightKey as ResidentGemmWeightKey;
use crate::{
    device::{CudaDevice, vendor_fp8},
    mlp::ProjectionWeight,
    resident::ProgramWeights,
};
use infer_core::Result;
use infer_ir::DataflowGraph;
use std::collections::BTreeMap;
#[cfg(test)]
use std::env::var;
use vendor_fp8::nvfp4;

/// FP4 activation codes and their per-group scales.
type Quantized = (Allocation<f4e2m1fnx2>, Allocation<f8e4m3fn>);
/// Keyed by `(rows, columns, activation-scale columns)`.
type Fp8Key = (usize, usize, usize);
type StrategyKey = (ResidentGemmWeightKey, usize, usize, usize);
/// Quantized activation and its per-token scales.
type Fp8Buffers = (Allocation<f8e4m3fn>, Allocation<f32>);

#[derive(Clone, Copy)]
struct NormFp8BlockPending {
    next: usize,
    pointer: u64,
    rows: usize,
    columns: usize,
    codes: u64,
    scales: u64,
    scales_transposed: bool,
}

impl NormFp8BlockPending {
    const fn matches(
        self,
        pointer: Option<u64>,
        rows: usize,
        columns: usize,
        codes: u64,
        scales: u64,
        scales_transposed: bool,
    ) -> bool {
        matches!(pointer, Some(ptr) if ptr == self.pointer)
            && rows == self.rows
            && columns == self.columns
            && codes == self.codes
            && scales == self.scales
            && scales_transposed == self.scales_transposed
    }
}

pub struct Workspace {
    quant_reuse: CaptureQuantReuse,
    norm_maximum: Option<norm_maximum::Pending>,
    norm_fp4: Option<norm_fp4::Pending>,
    norm_fp8_block: Option<NormFp8BlockPending>,
    strategies: BTreeMap<StrategyKey, GemmConfig>,
    swiglu_strategies: BTreeMap<SwigluBinding, GemmConfig>,
    pool_dense_strategies: BTreeMap<PoolDenseBinding, PoolDenseChoice>,
    prompt_dense_strategies: BTreeMap<PoolDenseBinding, PoolDenseChoice>,
    buffers: BTreeMap<(usize, usize), Quantized>,
    fp8_strategies: BTreeMap<(WeightKey, usize, usize, usize), Choice>,
    /// Lt handle, descriptors and original weight allocations outlive every program capture.
    vendor_fp8: vendor_fp8::Support,
    vendor_fp4: nvfp4::Support,
    /// Tiled block scales of one library FP4 projection, rewritten by every one of them.
    fp4_scale_tiles: Option<Allocation<f8e4m3fn>>,
    /// Rows of the widest graph that runs library FP4 projections; sizes the scale tiles.
    library_rows: usize,
    /// Explicit diagnostic override; production automatic choices still require exact gates.
    vendor_diagnostic: bool,
    /// Keyed by `(rows, columns, scale_columns)`: per-channel and block-scaled FP8 share an
    /// operand geometry but need different activation-scale extents, so geometry alone would let
    /// whichever projection is visited first decide the layout for the other.
    fp8: BTreeMap<Fp8Key, Fp8Buffers>,
    /// Shared scratch for deterministic multi-row BF16 MMA Split-K partials (`[8, 16, 4096]`).
    dense_split_scratch: Option<Allocation<f32>>,
    /// Sorted route table of prompt-width fused expert runs, when `dense_split_scratch` is
    /// absent or too small for the widest batch.
    expert_routes: Option<Allocation<f32>>,
    /// Whether the target device supports native SM120+ `mma.sync.m16n8k64` NVFP4 kernels.
    native_fp4_mma: bool,
}

impl Workspace {
    /// Start a fresh graph-local permission epoch; no device memory is changed.
    pub(crate) const fn begin_quant_capture(&mut self) {
        self.norm_maximum = None;
        self.norm_fp4 = None;
        self.norm_fp8_block = None;
        self.quant_reuse.begin();
    }
    pub(crate) fn enter_quant_node(&mut self, index: usize, role: Option<QuantPairRole>) {
        if self
            .norm_maximum
            .is_some_and(|pending| pending.next != index)
        {
            self.norm_maximum = None;
        }
        if self.norm_fp4.is_some_and(|pending| pending.next != index) {
            self.norm_fp4 = None;
        }
        if self
            .norm_fp8_block
            .is_some_and(|pending| pending.next != index)
        {
            self.norm_fp8_block = None;
        }
        self.quant_reuse.enter(index, role);
    }
    pub(crate) const fn end_quant_capture(&mut self) {
        self.norm_maximum = None;
        self.norm_fp4 = None;
        self.norm_fp8_block = None;
        self.quant_reuse.end();
    }
    pub(crate) const fn clear_quant_reuse(&mut self) {
        self.norm_maximum = None;
        self.norm_fp4 = None;
        self.norm_fp8_block = None;
        self.quant_reuse.clear();
    }
    #[cfg(test)]
    pub(crate) const fn quant_reuse_totals(&self) -> (usize, usize) {
        let stats = self.quant_reuse.total();
        (stats.recorded, stats.reused)
    }
    #[cfg(test)]
    pub(crate) fn quantized_fp4(
        &self,
        rows: usize,
        columns: usize,
    ) -> Option<(&Allocation<f4e2m1fnx2>, &Allocation<f8e4m3fn>)> {
        self.buffers
            .get(&(rows, columns))
            .map(|(codes, scales)| (codes, scales))
    }

    /// Test evidence for prepared strategies, grouped by shape/config; this is not a replay trace.
    #[cfg(test)]
    pub(crate) fn prepared_configs(&self) -> serde_json::Value {
        let mut groups = BTreeMap::<(&str, usize, usize, usize, String), usize>::new();
        for ((_, rows, outputs, columns), config) in &self.strategies {
            *groups
                .entry(("nvfp4", *rows, *outputs, *columns, format!("{config:?}")))
                .or_default() += 1;
        }
        for ((_, rows, outputs, columns), config) in &self.fp8_strategies {
            *groups
                .entry((
                    "fp8-channel",
                    *rows,
                    *outputs,
                    *columns,
                    format!("{config:?}"),
                ))
                .or_default() += 1;
        }
        for (binding, config) in &self.swiglu_strategies {
            let [rows, outputs, columns] = binding.shape();
            *groups
                .entry((
                    "nvfp4-swiglu",
                    rows,
                    outputs,
                    columns,
                    format!("{config:?}"),
                ))
                .or_default() += 1;
        }
        serde_json::json!(
            groups
                .into_iter()
                .map(|((mode, rows, outputs, columns, config), count)| {
                    serde_json::json!({"mode":mode, "m":rows, "n":outputs, "k":columns,
                "prepared_config":config, "weight_count":count})
                })
                .collect::<Vec<_>>()
        )
    }

    pub(crate) fn program(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        geometry: ProgramGeometry,
        delegated_dense: bool,
    ) -> Result<Self> {
        let widths = geometry.widths();
        let mut workspace =
            Self::new_inner(device, graph, weights, &widths, true, delegated_dense)?;
        workspace.prepare_pool_dense(device, graph, weights, geometry.verification)?;
        Ok(workspace)
    }

    pub(crate) fn pool_dense_choice(
        &self,
        weight: &ProjectionWeight,
        shape: ProjectionShape,
        tile: LinearTiling,
    ) -> PoolDenseChoice {
        let ProjectionWeight::Dense(weight) = weight else {
            return pool_dense::baseline(shape);
        };
        self.pool_dense_strategies
            .get(&PoolDenseBinding::new(weight, shape, tile))
            .copied()
            .unwrap_or_else(|| pool_dense::baseline(shape))
    }

    pub(crate) fn ensure_width(
        &mut self,
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        width: usize,
    ) -> Result<()> {
        self.library_rows = self.library_rows.max(width);
        self.extend(device, graph, weights, &[width])
    }

    /// Scratch buffer for deterministic multi-row BF16 MMA Split-K partials, when allocated.
    pub(crate) fn dense_split_scratch(&self) -> Result<Option<Buffer<'_, f32>>> {
        self.dense_split_scratch.as_ref().map(buffer).transpose()
    }

    /// Length in F32 elements of the widest scratch available to fused expert runs (zero when absent).
    pub(crate) fn expert_scratch_elements(&self) -> usize {
        let routes = self.expert_routes.as_ref().map_or(0, Allocation::len);
        let split = self.dense_split_scratch.as_ref().map_or(0, Allocation::len);
        routes.max(split)
    }

    /// Whether native SM120+ `mma.sync.m16n8k64` NVFP4 kernels are supported on this device.
    pub(crate) const fn native_fp4_mma(&self) -> bool {
        self.native_fp4_mma
    }

    /// Prepared `(rows, columns)` FP4 activation buffer shapes.
    pub(crate) fn fp4_buffer_keys(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.buffers.keys().copied()
    }

    /// Prepared `(rows, columns, scale_columns)` FP8 activation buffer shapes.
    pub(crate) fn fp8_buffer_keys(&self) -> impl Iterator<Item = Fp8Key> + '_ {
        self.fp8.keys().copied()
    }

    /// Scratch for fused expert runs, route metadata at the front: the larger of the sorted route
    /// table sized for this workspace's expert widths and the split-K scratch.
    pub(crate) fn expert_scratch(&self) -> Result<Option<Buffer<'_, f32>>> {
        let routes = self.expert_routes.as_ref().map(buffer).transpose()?;
        let split = self.dense_split_scratch.as_ref().map(buffer).transpose()?;
        Ok(match (routes, split) {
            (Some(routes), Some(split)) if split.len() > routes.len() => Some(split),
            (routes, split) => routes.or(split),
        })
    }

    /// Workspace of a pool whose graphs run `widths` rows. Graphs wider than `library_rows` run no
    /// library FP4 projection, so they get no scale tiles.
    pub(crate) fn pool(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        widths: &[usize],
        library_rows: usize,
    ) -> Result<Self> {
        let mut workspace = Self::new_inner(device, graph, weights, &[], false, false)?;
        workspace.library_rows = library_rows;
        workspace.extend(device, graph, weights, widths)?;
        Ok(workspace)
    }

    pub(crate) fn new(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        widths: &[usize],
    ) -> Result<Self> {
        Self::new_inner(device, graph, weights, widths, true, false)
    }

    fn new_inner(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        widths: &[usize],
        prepare_prompts: bool,
        delegated_dense: bool,
    ) -> Result<Self> {
        let vendor_fp8 = vendor_fp8::Support::new_with(device, true);
        let vendor_fp4 = nvfp4::Support::new(&vendor_fp8);
        let mut workspace = Self {
            quant_reuse: CaptureQuantReuse::default(),
            norm_maximum: None,
            norm_fp4: None,
            norm_fp8_block: None,
            strategies: BTreeMap::new(),
            swiglu_strategies: BTreeMap::new(),
            pool_dense_strategies: BTreeMap::new(),
            prompt_dense_strategies: BTreeMap::new(),
            buffers: BTreeMap::new(),
            fp8: BTreeMap::new(),
            fp8_strategies: BTreeMap::new(),
            vendor_fp8,
            vendor_fp4,
            fp4_scale_tiles: None,
            library_rows: widths.iter().copied().max().unwrap_or_default(),
            vendor_diagnostic: vendor_diagnostic_enabled(),
            dense_split_scratch: None,
            expert_routes: None,
            native_fp4_mma: device.target().supports_native_fp4_mma(),
        };
        workspace.extend(device, graph, weights, widths)?;
        if prepare_prompts {
            for &rows in widths {
                workspace.prepare_prompt_rows(device, graph, weights, rows, delegated_dense)?;
            }
        }
        Ok(workspace)
    }

    /// Measured output tile of one prompt projection; the established tile when unmeasured.
    pub(crate) fn prompt_dense_choice(
        &self,
        weight: &Matrix<bf16>,
        shape: ProjectionShape,
    ) -> PoolDenseChoice {
        LinearTiling::new(DEFAULT_TILE_ROWS, DEFAULT_TILE_COLUMNS)
            .ok()
            .and_then(|tile| {
                self.prompt_dense_strategies
                    .get(&PoolDenseBinding::new(weight, shape, tile))
                    .copied()
            })
            .unwrap_or(PoolDenseChoice::PromptBase)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Quantization records the exact view pointer alongside its original projection contract"
    )]
    pub(super) fn record_input_active(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weight: &ProjectionWeight,
        scale: f32,
        input: Buffer<'_, f32>,
        output: RowMajor<'_, f32>,
        columns: usize,
        (certified, active_rows): (bool, Option<Buffer<'_, i32>>),
    ) -> Result<()> {
        let ProjectionWeight::Fp4(..) = weight else {
            return Err(device_error("FP4 workspace weight"));
        };
        let rows = output.rows;
        let (q, qs) = self
            .buffers
            .get(&(rows, columns))
            .ok_or_else(|| device_error("FP4 quantization workspace missing"))?;
        let (q, qs) = (q.operand(), qs.operand());
        let norm_ready = self.norm_fp4.take().is_some_and(|pending| {
            pending.binding
                == norm_fp4::Binding {
                    pointer: input.address(),
                    rows,
                    columns,
                    scale_bits: scale.to_bits(),
                    codes: q.address(),
                    scales: qs.address(),
                }
        });
        #[cfg(test)]
        norm_fp4::record_consumption(norm_ready);
        let key = quant_key(
            certified,
            input,
            output,
            rows,
            columns,
            QuantKind::Fp4(scale.to_bits()),
            (q, qs),
            false,
        );
        let (reuse, ticket) = self.quant_reuse.prepare(key);
        let record = || {
            if !(reuse || norm_ready) {
                contract
                    .projection
                    .quantize_fp4(scope, &fp4_quant_plan(rows, columns), q, qs, input, scale)
                    .map_err(device_error)?;
            }
            Self::record_quantized_gemm_active(
                &self.strategies,
                (contract, scope),
                weight,
                scale,
                (q, qs),
                output,
                (rows, columns),
                active_rows,
            )
        };
        let result = record();
        self.quant_reuse.finish(ticket, result.is_ok());
        result
    }

    /// Down projection of a gated MLP: quantize `silu(gate) * up` straight into the activation
    /// codes, then run the same row-tiled W4A4 GEMM as [`Self::record_input_active`].
    #[expect(
        clippy::too_many_arguments,
        reason = "The fused quantizer names both MLP halves next to the projection contract"
    )]
    pub(crate) fn record_swiglu_input_active(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weight: &ProjectionWeight,
        scale: f32,
        gate: Buffer<'_, f32>,
        up: Buffer<'_, f32>,
        output: RowMajor<'_, f32>,
        columns: usize,
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        let ProjectionWeight::Fp4(..) = weight else {
            return Err(device_error("FP4 workspace weight"));
        };
        let rows = output.rows;
        // The fused codes overwrite the shared quantization buffers; no reuse permit may span it.
        self.quant_reuse.clear();
        let (q, qs) = self
            .buffers
            .get(&(rows, columns))
            .ok_or_else(|| device_error("FP4 quantization workspace missing"))?;
        let (q, qs) = (q.operand(), qs.operand());
        contract
            .projection
            .quantize_swiglu(
                scope,
                &fp4_quant_plan(rows, columns),
                q,
                qs,
                (gate, up),
                scale,
            )
            .map_err(device_error)?;
        Self::record_quantized_gemm_active(
            &self.strategies,
            (contract, scope),
            weight,
            scale,
            (q, qs),
            output,
            (rows, columns),
            active_rows,
        )
    }

    /// Whether [`Self::record_gate_up_swiglu`] can run for this prompt width and MLP geometry.
    pub(crate) fn gate_up_swiglu_ready(&self, rows: usize, columns: usize, hidden: usize) -> bool {
        swiglu::compatible(swiglu::baseline(), [rows, hidden, columns])
            && rows.is_multiple_of(QUANTIZATION_ROWS)
            && self.buffers.contains_key(&(rows, columns))
            && self.buffers.contains_key(&(rows, hidden))
    }

    /// Gate and up projections of a gated MLP fused with the down projection's quantizer:
    /// quantize the shared input, then write the `silu(gate) * up` codes straight into the down
    /// projection's buffer for [`Self::record_prequantized`]. Neither F32 projection is written.
    pub(crate) fn record_gate_up_swiglu(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        (gate, up): (&ProjectionWeight, &ProjectionWeight),
        (input_scale, down_scale): (f32, f32),
        input: Buffer<'_, f32>,
        (rows, columns, hidden): (usize, usize, usize),
    ) -> Result<()> {
        let pending = self.norm_fp4.take();
        let (ProjectionWeight::Fp4(..), ProjectionWeight::Fp4(..)) = (gate, up) else {
            return Err(device_error("fused SwiGLU weights"));
        };
        let binding = SwigluBinding::new(
            (gate, up),
            (input_scale, down_scale),
            [rows, hidden, columns],
        )
        .map_err(device_error)?;
        let config = self
            .swiglu_strategies
            .get(&binding)
            .copied()
            .unwrap_or(swiglu::baseline());
        #[cfg(test)]
        let config = swiglu::recorded_config(config);
        if !self.gate_up_swiglu_ready(rows, columns, hidden) {
            return Err(device_error("fused SwiGLU geometry"));
        }
        self.quantize_swiglu_input(
            (contract, scope),
            input,
            input_scale,
            (rows, columns),
            pending,
        )?;
        let missing = || device_error("FP4 quantization workspace missing");
        let (q, qs) = self.buffers.get(&(rows, columns)).ok_or_else(missing)?;
        let (codes, code_scales) = self.buffers.get(&(rows, hidden)).ok_or_else(missing)?;
        let (q, qs) = (q.operand(), qs.operand());
        swiglu::record(
            (contract, scope),
            config,
            (gate, up),
            (input_scale, down_scale),
            (q, qs),
            (codes.operand(), code_scales.operand()),
            [rows, hidden, columns],
        )
    }

    /// Pure shape and load-time preparation check matching [`Self::fp4_swiglu_ready`] without
    /// inspecting device pointer alignment.
    pub(crate) fn fp4_swiglu_shape_ready(
        &self,
        rows: usize,
        columns: usize,
        hidden: usize,
    ) -> bool {
        rows >= FP4_MMA_MIN_ROWS
            && columns != hidden
            && self.native_fp4_mma
            && hidden > 0
            && hidden.is_multiple_of(FP4_FUSED_TILE_OUTPUTS)
            && columns >= FP4_FUSED_K_ALIGN
            && columns.is_multiple_of(FP4_FUSED_K_ALIGN)
            && self.buffers.contains_key(&(rows, columns))
            && self.buffers.contains_key(&(rows, hidden))
    }

    /// Whether the native fused NVFP4 gate/up `SwiGLU` kernel can run for this geometry.
    pub(crate) fn fp4_swiglu_ready(
        &self,
        gate: &ProjectionWeight,
        up: &ProjectionWeight,
        rows: usize,
        columns: usize,
        hidden: usize,
    ) -> bool {
        let (ProjectionWeight::Fp4(gw, gs, _), ProjectionWeight::Fp4(uw, us, _)) = (gate, up)
        else {
            return false;
        };
        if !self.fp4_swiglu_shape_ready(rows, columns, hidden) {
            return false;
        }
        let Some((out_codes, _)) = self.buffers.get(&(rows, hidden)) else {
            return false;
        };
        out_codes
            .operand()
            .address()
            .is_multiple_of(FP4_SWIGLU_OUT_ALIGN_BYTES)
            && buffer(gw).is_ok_and(|b| b.address().is_multiple_of(FP4_FUSED_CODE_ALIGN_BYTES))
            && buffer(uw).is_ok_and(|b| b.address().is_multiple_of(FP4_FUSED_CODE_ALIGN_BYTES))
            && buffer(gs).is_ok_and(|b| b.address().is_multiple_of(FP4_FUSED_SCALE_ALIGN_BYTES))
            && buffer(us).is_ok_and(|b| b.address().is_multiple_of(FP4_FUSED_SCALE_ALIGN_BYTES))
    }

    /// Record the native fused NVFP4 gate/up `SwiGLU` kernel directly into the down projection's
    /// activation code/scale buffers.
    pub(crate) fn record_fp4_swiglu_active(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        (gate, up): (&ProjectionWeight, &ProjectionWeight),
        (input_scale, down_scale): (f32, f32),
        input: Buffer<'_, f32>,
        (rows, columns, hidden): (usize, usize, usize),
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        let pending = self.norm_fp4.take();
        let (ProjectionWeight::Fp4(_, _, gate_global), ProjectionWeight::Fp4(_, _, up_global)) =
            (gate, up)
        else {
            return Err(device_error("native fused SwiGLU weights"));
        };
        if !self.fp4_swiglu_ready(gate, up, rows, columns, hidden) {
            return Err(device_error("native fused SwiGLU geometry"));
        }
        self.quantize_swiglu_input(
            (contract, scope),
            input,
            input_scale,
            (rows, columns),
            pending,
        )?;
        let missing = || device_error("FP4 quantization workspace missing");
        let (q, qs) = self.buffers.get(&(rows, columns)).ok_or_else(missing)?;
        let (codes, code_scales) = self.buffers.get(&(rows, hidden)).ok_or_else(missing)?;
        let (q, qs) = (q.operand(), qs.operand());
        contract
            .projection
            .gemm_fp4_mma_swiglu(
                scope,
                &GemmPlan {
                    main_loop: GemmLoop::Plain,
                    rows,
                    outputs: hidden,
                    columns,
                    tile: native_tile(rows),
                },
                (codes.operand(), code_scales.operand()),
                (q, qs),
                (gate.weight_ref()?, up.weight_ref()?),
                (
                    1.0 / (gate_global * input_scale),
                    1.0 / (up_global * input_scale),
                    down_scale,
                ),
                active_rows,
            )
            .map_err(device_error)
    }

    /// Down projection whose activation codes [`Self::record_gate_up_swiglu`] already wrote.
    pub(crate) fn record_prequantized(
        &self,
        target: (&Kernels, &Recording<'_>),
        weight: &ProjectionWeight,
        scale: f32,
        output: RowMajor<'_, f32>,
        columns: usize,
    ) -> Result<()> {
        self.record_prequantized_active(target, weight, scale, output, columns, None)
    }

    /// Down projection whose activation codes were already quantized by a fused gate/up kernel.
    pub(crate) fn record_prequantized_active(
        &self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weight: &ProjectionWeight,
        scale: f32,
        output: RowMajor<'_, f32>,
        columns: usize,
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        let rows = output.rows;
        let (q, qs) = self
            .buffers
            .get(&(rows, columns))
            .ok_or_else(|| device_error("FP4 quantization workspace missing"))?;
        Self::record_quantized_gemm_active(
            &self.strategies,
            (contract, scope),
            weight,
            scale,
            (q.operand(), qs.operand()),
            output,
            (rows, columns),
            active_rows,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Quantized NVFP4 GEMM forwards strategies, kernels, weight, scale, codes, output, shape, and active_rows"
    )]
    fn record_quantized_gemm_active(
        strategies: &BTreeMap<StrategyKey, GemmConfig>,
        (contract, scope): (&Kernels, &Recording<'_>),
        weight: &ProjectionWeight,
        scale: f32,
        quantized: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        output: RowMajor<'_, f32>,
        (rows, columns): (usize, usize),
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        let outputs = output.columns;
        let config = strategies
            .get(&(
                ResidentGemmWeightKey::new(weight, scale).map_err(device_error)?,
                rows,
                outputs,
                columns,
            ))
            .copied()
            .unwrap_or_else(|| GemmConfig::baseline(rows));
        config.record_active(
            (contract, scope),
            (weight, scale),
            quantized,
            output,
            columns,
            active_rows,
        )
    }
    /// Whether the FP4 quantizer buffers for `rows × columns` exist for a fused norm to fill.
    pub(crate) fn norm_fp4_ready(&self, rows: usize, columns: usize) -> bool {
        self.buffers.contains_key(&(rows, columns))
    }

    /// Whether the token-FP8 row maxima for `rows × columns` exist for a fused norm to fill.
    pub(crate) fn norm_maximum_ready(&self, rows: usize, columns: usize) -> bool {
        self.fp8.contains_key(&(rows, columns, 1))
    }

    /// Whether block-128 FP8 quantizer buffers exist for `rows × columns`.
    pub(crate) fn norm_fp8_block_ready(&self, rows: usize, columns: usize) -> bool {
        columns.is_multiple_of(FP8_BLOCK_COLUMNS)
            && self
                .fp8
                .contains_key(&(rows, columns, columns / FP8_BLOCK_COLUMNS))
    }

    /// Pure shape and prepared-table check matching [`Self::uses_vendor_fp8_block`] without
    /// inspecting device buffers.
    pub(crate) fn uses_vendor_fp8_block_shape(
        &self,
        has_compact_scale: bool,
        shape: ProjectionShape,
    ) -> bool {
        self.uses_vendor_fp8_block_for_output(has_compact_scale, shape, false)
    }

    /// Pure shape and prepared-table check for direct BF16-output cuBLASLt block-FP8 projections.
    pub(crate) fn uses_vendor_fp8_block_bf16_shape(
        &self,
        has_compact_scale: bool,
        shape: ProjectionShape,
    ) -> bool {
        self.uses_vendor_fp8_block_for_output(has_compact_scale, shape, true)
    }

    /// Whether a prepared BF16 block-FP8 projection runs on a Hopper tile kernel.
    pub(crate) fn uses_fp8_block_tile(&self, shape: ProjectionShape) -> bool {
        self.uses_vendor_fp8_block_bf16_shape(true, shape) && self.vendor_fp8.uses_block_tile(shape)
    }

    fn uses_vendor_fp8_block_for_output(
        &self,
        has_compact_scale: bool,
        [rows, outputs, columns]: ProjectionShape,
        bf16_output: bool,
    ) -> bool {
        has_compact_scale
            && rows >= BLOCK_FP8_LT_MIN_ROWS
            && columns.is_multiple_of(FP8_BLOCK_COLUMNS)
            && self
                .fp8
                .contains_key(&(rows, columns, columns / FP8_BLOCK_COLUMNS))
            && self
                .vendor_fp8
                .can_record_block_shape([rows, outputs, columns], bf16_output)
    }

    /// Whether `weight` / `output` dispatches through cuBLASLt transposed block scales.
    pub(crate) fn uses_vendor_fp8_block(
        &self,
        weight: &ProjectionWeight,
        output: RowMajor<'_, f32>,
        columns: usize,
    ) -> bool {
        let rows = output.rows;
        let scale_columns = fp8_scale_columns(weight, columns);
        let Some((q, qs)) = self.fp8.get(&(rows, columns, scale_columns)) else {
            return false;
        };
        build_block_gemm(weight, (q.operand(), qs.operand()), output, columns)
            .is_some_and(|gemm| self.vendor_fp8.can_record_block(gemm))
    }

    /// Quantize normalized activations (and optional preceding residual add) straight into
    /// block-128 FP8 buffers for node `next` and any consecutive `QuantPairPlan` siblings.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused residual-add + norm + block-FP8 launch binds norm geometry, residual pair, and quant state"
    )]
    pub(crate) fn record_norm_fp8_block(
        &mut self,
        (kernels, scope): (&Kernels, &Recording<'_>),
        next: usize,
        input: Buffer<'_, f32>,
        residual: Option<(Buffer<'_, f32>, Buffer<'_, f32>)>,
        weight: Buffer<'_, f32>,
        output: RowMajor<'_, f32>,
        (epsilon, offset, transposed, write_dense): (f32, f32, bool, bool),
    ) -> Result<()> {
        let rows = output.rows;
        let columns = output.columns;
        let scale_columns = columns / FP8_BLOCK_COLUMNS;
        // Overwriting shared FP8 buffers invalidates any prior reuse/pending permit.
        self.clear_quant_reuse();
        let (codes, scales) = self
            .fp8
            .get(&(rows, columns, scale_columns))
            .ok_or_else(|| device_error("fused norm FP8 block buffers"))?;
        let (q, qs) = (codes.operand(), buffer(scales)?);
        let pointer = output.buffer.address();
        let (codes_ptr, scales_ptr) = (q.address(), qs.address());
        kernels
            .norm
            .fp8_block(
                scope,
                &QuantNormPlan {
                    rows,
                    dimension: columns,
                    epsilon,
                    offset,
                },
                (transposed, write_dense),
                NormFp8BlockBuffers {
                    out: output.buffer,
                    codes: q,
                    scales: qs,
                    x: input,
                    weight,
                    residual,
                },
            )
            .map_err(device_error)?;
        self.norm_fp8_block = Some(NormFp8BlockPending {
            next,
            pointer,
            rows,
            columns,
            codes: codes_ptr,
            scales: scales_ptr,
            scales_transposed: transposed,
        });
        Ok(())
    }

    /// Write existing dense (when `write_dense` is true) and FP4 buffers in one RMS pass,
    /// optionally folding a preceding residual add; permission is capture-local.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused residual-add + norm + FP4 launch binds norm geometry, residual pair, and quant state"
    )]
    pub(crate) fn record_norm_fp4(
        &mut self,
        (kernels, scope): (&Kernels, &Recording<'_>),
        next: usize,
        input: Buffer<'_, f32>,
        residual: Option<(Buffer<'_, f32>, Buffer<'_, f32>)>,
        weight: Buffer<'_, f32>,
        output: RowMajor<'_, f32>,
        (epsilon, offset, scale, write_dense): (f32, f32, f32, bool),
    ) -> Result<()> {
        self.norm_fp4 = None;
        let rows = output.rows;
        let columns = output.columns;
        let (codes, scales) = self
            .buffers
            .get(&(rows, columns))
            .ok_or_else(|| device_error("fused norm FP4 buffers"))?;
        let binding = norm_fp4::Binding {
            pointer: output.buffer.address(),
            rows,
            columns,
            scale_bits: scale.to_bits(),
            codes: codes.operand().address(),
            scales: scales.operand().address(),
        };
        kernels
            .norm
            .fp4(
                scope,
                &QuantNormPlan {
                    rows,
                    dimension: columns,
                    epsilon,
                    offset,
                },
                (scale, write_dense),
                NormFp4Buffers {
                    out: output.buffer,
                    codes: buffer(codes)?,
                    scales: buffer(scales)?,
                    x: input,
                    weight,
                    residual,
                },
            )
            .map_err(device_error)?;
        self.norm_fp4 = Some(norm_fp4::Pending { next, binding });
        Ok(())
    }

    /// Keep the existing scale allocation; its permission lasts exactly one graph node.
    pub(crate) fn record_norm_maximum(
        &mut self,
        (kernels, scope): (&Kernels, &Recording<'_>),
        next: usize,
        input: Buffer<'_, f32>,
        weight: Buffer<'_, f32>,
        output: RowMajor<'_, f32>,
        (epsilon, offset): (f32, f32),
    ) -> Result<()> {
        let rows = output.rows;
        let columns = output.columns;
        let (_, scales) = self
            .fp8
            .get(&(rows, columns, 1))
            .ok_or_else(|| device_error("fused norm FP8 scales"))?;
        let pointer = output.buffer.address();
        kernels
            .norm
            .maximum(
                scope,
                &QuantNormPlan {
                    rows,
                    dimension: columns,
                    epsilon,
                    offset,
                },
                NormMaximumBuffers {
                    out: output.buffer,
                    maximum: buffer(scales)?,
                    x: input,
                    weight,
                },
            )
            .map_err(device_error)?;
        self.norm_maximum = Some(norm_maximum::Pending {
            next,
            pointer,
            rows,
            columns,
            fp8_row: None,
        });
        Ok(())
    }

    /// Normalize `input` (optionally folding a preceding residual add) and quantize directly into
    /// the per-row FP8 codes and scales buffers for node `next` and consecutive siblings.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused residual-add + norm + FP8-row launch binds norm geometry, residual pair, and quant state"
    )]
    pub(crate) fn record_norm_fp8_row(
        &mut self,
        (kernels, scope): (&Kernels, &Recording<'_>),
        next: usize,
        input: Buffer<'_, f32>,
        residual: Option<(Buffer<'_, f32>, Buffer<'_, f32>)>,
        weight: Buffer<'_, f32>,
        output: RowMajor<'_, f32>,
        (epsilon, offset, write_dense): (f32, f32, bool),
    ) -> Result<()> {
        let rows = output.rows;
        let columns = output.columns;
        // Overwriting shared FP8 buffers invalidates any prior reuse/pending permit.
        self.clear_quant_reuse();
        let (codes, scales) = self
            .fp8
            .get(&(rows, columns, 1))
            .ok_or_else(|| device_error("fused norm FP8 row buffers"))?;
        let (q, qs) = (codes.operand(), buffer(scales)?);
        let pointer = output.buffer.address();
        let (codes_ptr, scales_ptr) = (q.address(), qs.address());
        kernels
            .norm
            .fp8_row(
                scope,
                &QuantNormPlan {
                    rows,
                    dimension: columns,
                    epsilon,
                    offset,
                },
                write_dense,
                NormFp8RowBuffers {
                    out: output.buffer,
                    codes: q,
                    scales: qs,
                    x: input,
                    weight,
                    residual,
                },
            )
            .map_err(device_error)?;
        self.norm_maximum = Some(norm_maximum::Pending {
            next,
            pointer,
            rows,
            columns,
            fp8_row: Some((codes_ptr, scales_ptr)),
        });
        Ok(())
    }

    /// Down projection of a gated MLP: quantize `silu(gate) * up` straight into block-scaled
    /// FP8 codes and scales, then dispatch through cuBLASLt (Hopper/B200) or native FP8 MMA.
    pub(crate) fn record_swiglu_fp8_input_active(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weight: &ProjectionWeight,
        (gate, up): (Buffer<'_, f32>, Buffer<'_, f32>),
        output: RowMajor<'_, f32>,
        columns: usize,
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        let ProjectionWeight::Fp8Block(w, block_scale, compact_scale) = weight else {
            return Err(device_error("FP8 block workspace weight"));
        };
        let rows = output.rows;
        // The fused codes overwrite the shared FP8 buffers; no reuse permit may span them.
        self.quant_reuse.clear();
        let scale_columns = fp8_scale_columns(weight, columns);
        let (q, qs) = self
            .fp8
            .get(&(rows, columns, scale_columns))
            .ok_or_else(|| device_error("FP8 quantization workspace missing"))?;
        let (q, qs) = (q.operand(), qs.operand());
        let use_block_lt = build_block_gemm(weight, (q, qs), output, columns)
            .is_some_and(|gemm| self.vendor_fp8.can_record_block(gemm));
        let kind = if use_block_lt {
            Fp8QuantKind::BlockTransposed {
                block: FP8_BLOCK_COLUMNS,
            }
        } else {
            Fp8QuantKind::Block {
                block: FP8_BLOCK_COLUMNS,
            }
        };
        contract
            .projection
            .quantize_swiglu_fp8(
                scope,
                &Fp8QuantPlan {
                    kind,
                    rows,
                    columns,
                },
                q,
                qs,
                (gate, up),
            )
            .map_err(device_error)?;
        let scratch = self.dense_split_scratch()?;
        record_fp8_block_gemm(
            (contract, scope),
            &self.vendor_fp8,
            (w, block_scale, compact_scale.as_ref()),
            (q, qs),
            output,
            (rows, columns),
            (use_block_lt, active_rows, scratch),
        )
    }

    /// Down projection of a gated MLP over BF16 gate/up rows: quantizes `silu(gate) * up`
    /// straight into block-scaled FP8 codes and scales, then dispatches direct BF16 cuBLASLt
    /// (zero widen/narrow) or falls back to F32 cuBLASLt / native MMA followed by `narrow_bf16`.
    pub(crate) fn record_swiglu_fp8_bf16_input_active(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weight: &ProjectionWeight,
        (gate, up): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        (output, raw): (Buffer<'_, Bf16>, Buffer<'_, f32>),
        (rows, columns): (usize, usize),
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        let ProjectionWeight::Fp8Block(w, block_scale, compact_scale) = weight else {
            return Err(device_error("FP8 block workspace weight"));
        };
        let outputs = output.len() / rows.max(1);
        self.quant_reuse.clear();
        let scale_columns = fp8_scale_columns(weight, columns);
        let (q, qs) = self
            .fp8
            .get(&(rows, columns, scale_columns))
            .ok_or_else(|| device_error("FP8 quantization workspace missing"))?;
        let (q, qs) = (q.operand(), qs.operand());
        let use_lt_bf16 = build_block_gemm_typed(
            weight,
            (q, qs),
            BlockOutput::Bf16(output),
            (rows, outputs, columns),
        )
        .is_some_and(|gemm| self.vendor_fp8.can_record_block(gemm));
        let use_lt_f32 = !use_lt_bf16
            && build_block_gemm_typed(
                weight,
                (q, qs),
                BlockOutput::F32(raw),
                (rows, outputs, columns),
            )
            .is_some_and(|gemm| self.vendor_fp8.can_record_block(gemm));
        let kind = if use_lt_bf16 || use_lt_f32 {
            Fp8QuantKind::BlockTransposed {
                block: FP8_BLOCK_COLUMNS,
            }
        } else {
            Fp8QuantKind::Block {
                block: FP8_BLOCK_COLUMNS,
            }
        };
        contract
            .projection
            .quantize_swiglu_fp8_bf16(
                scope,
                &Fp8QuantPlan {
                    kind,
                    rows,
                    columns,
                },
                q,
                qs,
                (gate, up),
            )
            .map_err(device_error)?;
        if use_lt_bf16 && let Some(compact) = compact_scale {
            let gemm = BlockGemm {
                input: q,
                input_scales: qs,
                weight: buffer(w)?,
                weight_scales: buffer(compact)?,
                output: BlockOutput::Bf16(output),
                extents: [rows, outputs, columns],
            };
            if !self.vendor_fp8.record_block(scope, gemm)? {
                return Err(device_error("vendor block FP8 BF16 record"));
            }
            return Ok(());
        }
        let scratch = self.dense_split_scratch()?;
        record_fp8_block_gemm(
            (contract, scope),
            &self.vendor_fp8,
            (w, block_scale, compact_scale.as_ref()),
            (q, qs),
            RowMajor::new(raw, rows, outputs)?,
            (rows, columns),
            (use_lt_f32, active_rows, scratch),
        )?;
        contract
            .projection
            .narrow_bf16(scope, output, raw)
            .map_err(device_error)
    }

    /// Pure shape and prepared-buffer check matching [`Self::fp4_fused_ready`] without inspecting
    /// device pointer alignment.
    pub(crate) fn fp4_fused_shape_ready(&self, [rows, outputs, columns]: ProjectionShape) -> bool {
        rows >= FP4_FUSED_TILE_ROWS
            && rows.is_multiple_of(FP4_FUSED_TILE_ROWS)
            && columns >= FP4_FUSED_K_ALIGN
            && columns.is_multiple_of(FP4_FUSED_K_ALIGN)
            && outputs > 0
            && outputs.is_multiple_of(FP4_FUSED_TILE_OUTPUTS)
            && self.buffers.contains_key(&(rows, columns))
    }

    pub(crate) fn fp4_fused_ready(
        &self,
        weight: &ProjectionWeight,
        output: RowMajor<'_, f32>,
        columns: usize,
    ) -> bool {
        let ProjectionWeight::Fp4(w, ws, _) = weight else {
            return false;
        };
        self.fp4_fused_shape_ready([output.rows, output.columns, columns])
            && buffer(w).is_ok_and(|buf| buf.address().is_multiple_of(FP4_FUSED_CODE_ALIGN_BYTES))
            && buffer(ws).is_ok_and(|buf| buf.address().is_multiple_of(FP4_FUSED_SCALE_ALIGN_BYTES))
            && output
                .buffer
                .address()
                .is_multiple_of(FP4_FUSED_CODE_ALIGN_BYTES)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Fused two-output NVFP4 launcher forwards kernels, weights, scale, input, outputs, columns, and active_rows"
    )]
    pub(crate) fn record_fp4_fused2(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weights: [&ProjectionWeight; FUSED_TWO_OUTPUTS],
        scale: f32,
        input: Buffer<'_, f32>,
        outputs: [RowMajor<'_, f32>; FUSED_TWO_OUTPUTS],
        columns: usize,
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        self.record_fp4_fused(
            (contract, scope),
            weights,
            scale,
            input,
            outputs,
            columns,
            active_rows,
            |plan, out_bufs, codes, weight_refs, alphas| {
                contract.projection.gemm_fp4_mma_fused2(
                    scope,
                    plan,
                    out_bufs,
                    codes,
                    weight_refs,
                    alphas,
                    active_rows,
                )
            },
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Fused three-output NVFP4 launcher forwards kernels, weights, scale, input, outputs, columns, and active_rows"
    )]
    pub(crate) fn record_fp4_fused3(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weights: [&ProjectionWeight; FUSED_THREE_OUTPUTS],
        scale: f32,
        input: Buffer<'_, f32>,
        outputs: [RowMajor<'_, f32>; FUSED_THREE_OUTPUTS],
        columns: usize,
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        self.record_fp4_fused(
            (contract, scope),
            weights,
            scale,
            input,
            outputs,
            columns,
            active_rows,
            |plan, out_bufs, codes, weight_refs, alphas| {
                contract.projection.gemm_fp4_mma_fused3(
                    scope,
                    plan,
                    out_bufs,
                    codes,
                    weight_refs,
                    alphas,
                    active_rows,
                )
            },
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Shared fused NVFP4 launcher owns quant reuse, scale preparation, and SM120 fallback"
    )]
    fn record_fp4_fused<const K: usize>(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weights: [&ProjectionWeight; K],
        scale: f32,
        input: Buffer<'_, f32>,
        outputs: [RowMajor<'_, f32>; K],
        columns: usize,
        active_rows: Option<Buffer<'_, i32>>,
        launch: impl FnOnce(
            &GemmPlan,
            [Buffer<'_, f32>; K],
            (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
            [WeightRef<'_>; K],
            [f32; K],
        ) -> Result<()>,
    ) -> Result<()> {
        let rows = outputs[0].rows;
        let (q, qs) = self
            .buffers
            .get(&(rows, columns))
            .ok_or_else(|| device_error("FP4 fused quantization workspace missing"))?;
        let (q, qs) = (q.operand(), qs.operand());
        let norm_ready = self.norm_fp4.take().is_some_and(|pending| {
            pending.binding
                == norm_fp4::Binding {
                    pointer: input.address(),
                    rows,
                    columns,
                    scale_bits: scale.to_bits(),
                    codes: q.address(),
                    scales: qs.address(),
                }
        });
        let key = quant_key(
            true,
            input,
            outputs[0],
            rows,
            columns,
            QuantKind::Fp4(scale.to_bits()),
            (q, qs),
            false,
        );
        let (reuse, ticket) = self.quant_reuse.prepare(key);
        let result = (|| -> Result<()> {
            if !(reuse || norm_ready) {
                contract
                    .projection
                    .quantize_fp4(scope, &fp4_quant_plan(rows, columns), q, qs, input, scale)
                    .map_err(device_error)?;
            }
            let mut weight_refs = Vec::with_capacity(K);
            let mut out_bufs = Vec::with_capacity(K);
            let mut alphas = [0.0f32; K];
            let mut total_outputs = 0usize;
            for (i, (&weight, out)) in weights.iter().zip(outputs.iter()).enumerate() {
                let ProjectionWeight::Fp4(_, _, global) = weight else {
                    return Err(device_error("FP4 fused weight"));
                };
                weight_refs.push(weight.weight_ref()?);
                out_bufs.push(out.buffer);
                alphas[i] = 1.0 / (global * scale);
                total_outputs += out.columns;
            }
            let out_arr: [Buffer<'_, f32>; K] = out_bufs
                .try_into()
                .map_err(|_| device_error("FP4 fused output count mismatch"))?;
            let weight_arr: [WeightRef<'_>; K] = weight_refs
                .try_into()
                .map_err(|_| device_error("FP4 fused weight count mismatch"))?;
            let plan = GemmPlan {
                main_loop: GemmLoop::Plain,
                rows,
                outputs: total_outputs,
                columns,
                tile: native_tile(rows),
            };
            match launch(&plan, out_arr, (q, qs), weight_arr, alphas) {
                Ok(()) => Ok(()),
                Err(error) if error.code == infer_core::ErrorCode::Unsupported => {
                    for (&weight, &out) in weights.iter().zip(outputs.iter()) {
                        Self::record_quantized_gemm_active(
                            &self.strategies,
                            (contract, scope),
                            weight,
                            scale,
                            (q, qs),
                            out,
                            (rows, columns),
                            active_rows,
                        )?;
                    }
                    Ok(())
                }
                Err(error) => Err(device_error(error)),
            }
        })();
        self.quant_reuse.finish(ticket, result.is_ok());
        result
    }

    fn fp8_block_fused_geometry_ready(
        &self,
        has_compact_scale: bool,
        [rows, outputs, columns]: ProjectionShape,
    ) -> bool {
        has_compact_scale
            && rows >= FP8_MMA_MIN_ROWS
            && rows.is_multiple_of(FP8_FUSED3_TILE_ROWS)
            && columns >= FP8_BLOCK_COLUMNS
            && columns.is_multiple_of(FP8_BLOCK_COLUMNS)
            && outputs > 0
            && outputs.is_multiple_of(FP8_BLOCK_COLUMNS)
            && self
                .fp8
                .contains_key(&(rows, columns, columns / FP8_BLOCK_COLUMNS))
    }

    /// Whether `weight` / `output` can dispatch through the fused FP8 block GEMM kernel.
    pub(crate) fn fp8_block_fused_ready(
        &self,
        weight: &ProjectionWeight,
        output: RowMajor<'_, f32>,
        columns: usize,
    ) -> bool {
        let ProjectionWeight::Fp8Block(w, _, Some(_)) = weight else {
            return false;
        };
        self.fp8_block_fused_geometry_ready(true, [output.rows, output.columns, columns])
            && buffer(w).is_ok_and(|buf| buf.address().is_multiple_of(FP8_FUSED3_ALIGN_BYTES))
            && output
                .buffer
                .address()
                .is_multiple_of(FP8_FUSED3_ALIGN_BYTES)
            && !self.uses_vendor_fp8_block(weight, output, columns)
    }

    pub(crate) fn record_fp8_block_fused2(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weights: [&ProjectionWeight; FUSED_TWO_OUTPUTS],
        input: Buffer<'_, f32>,
        outputs: [RowMajor<'_, f32>; FUSED_TWO_OUTPUTS],
        columns: usize,
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        self.record_fp8_block_fused(
            (contract, scope),
            weights,
            input,
            outputs,
            columns,
            |plan, out_bufs, codes, weight_refs| {
                contract.projection.gemm_fp8_mma_fused2(
                    scope,
                    plan,
                    out_bufs,
                    codes,
                    weight_refs,
                    active_rows,
                )
            },
        )
    }

    pub(crate) fn record_fp8_block_fused3(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weights: [&ProjectionWeight; FUSED_THREE_OUTPUTS],
        input: Buffer<'_, f32>,
        outputs: [RowMajor<'_, f32>; FUSED_THREE_OUTPUTS],
        columns: usize,
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        self.record_fp8_block_fused(
            (contract, scope),
            weights,
            input,
            outputs,
            columns,
            |plan, out_bufs, codes, weight_refs| {
                contract.projection.gemm_fp8_mma_fused3(
                    scope,
                    plan,
                    out_bufs,
                    codes,
                    weight_refs,
                    active_rows,
                )
            },
        )
    }

    fn record_fp8_block_fused<const K: usize>(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weights: [&ProjectionWeight; K],
        input: Buffer<'_, f32>,
        outputs: [RowMajor<'_, f32>; K],
        columns: usize,
        launch: impl FnOnce(
            &GemmPlan,
            [Buffer<'_, f32>; K],
            (Buffer<'_, Fp8>, Buffer<'_, f32>),
            [WeightRef<'_>; K],
        ) -> Result<()>,
    ) -> Result<()> {
        let rows = outputs[0].rows;
        let groups = columns / FP8_BLOCK_COLUMNS;
        let (q, qs) = self
            .fp8
            .get(&(rows, columns, groups))
            .ok_or_else(|| device_error("FP8 fused quantization workspace missing"))?;
        let (q, qs) = (q.operand(), qs.operand());
        let block_ready = self.norm_fp8_block.take().is_some_and(|pending| {
            pending.matches(
                Some(input.address()),
                rows,
                columns,
                q.address(),
                qs.address(),
                false,
            )
        });
        let key = quant_key(
            true,
            input,
            outputs[0],
            rows,
            columns,
            QuantKind::Fp8Block,
            (q, qs),
            false,
        );
        let (reuse, ticket) = self.quant_reuse.prepare(key);
        let result = (|| -> Result<()> {
            if !(reuse || block_ready) {
                contract
                    .projection
                    .quantize_fp8(
                        scope,
                        &Fp8QuantPlan {
                            kind: Fp8QuantKind::Block {
                                block: FP8_BLOCK_COLUMNS,
                            },
                            rows,
                            columns,
                        },
                        q,
                        qs,
                        input,
                    )
                    .map_err(device_error)?;
            }
            let mut weight_refs = Vec::with_capacity(K);
            let mut out_bufs = Vec::with_capacity(K);
            let mut total_outputs = 0usize;
            for (&weight, out) in weights.iter().zip(outputs.iter()) {
                let ProjectionWeight::Fp8Block(w, _, Some(compact)) = weight else {
                    return Err(device_error("FP8 fused compact scale weight"));
                };
                weight_refs.push(WeightRef::Fp8Block128 {
                    weight: buffer(w)?,
                    scales: buffer(compact)?,
                    scale_stride: compact.columns(),
                });
                out_bufs.push(out.buffer);
                total_outputs += out.columns;
            }
            let out_arr: [Buffer<'_, f32>; K] = out_bufs
                .try_into()
                .map_err(|_| device_error("FP8 fused output count mismatch"))?;
            let weight_arr: [WeightRef<'_>; K] = weight_refs
                .try_into()
                .map_err(|_| device_error("FP8 fused weight count mismatch"))?;
            let plan = GemmPlan {
                main_loop: GemmLoop::Plain,
                rows,
                outputs: total_outputs,
                columns,
                tile: native_tile(rows),
            };
            launch(&plan, out_arr, (q, qs), weight_arr).map_err(device_error)
        })();
        self.quant_reuse.finish(ticket, result.is_ok());
        result
    }

    /// Record a quantized projection between BF16 rows on a library GEMM, without the F32 copies
    /// the other paths need. `raw` is scratch as large as `output`.
    ///
    /// False means that no library GEMM runs this weight and shape, and nothing was recorded.
    /// # Errors
    /// Fails when the workspace was not prepared for the shape, or a launch is rejected.
    pub(in crate::resident) fn record_library_bf16(
        &mut self,
        kernels: (&Kernels, &Recording<'_>),
        (weight, activation): (&ProjectionWeight, Option<ActivationQuantization>),
        input: (Buffer<'_, Bf16>, usize),
        (output, raw): (Buffer<'_, Bf16>, Buffer<'_, f32>),
        rows: usize,
    ) -> Result<bool> {
        match (weight, activation) {
            (ProjectionWeight::Fp4(..), Some(ActivationQuantization::Fp4(scale))) => {
                self.record_fp4_bf16(kernels, (weight, scale), input, output, rows)
            }
            (ProjectionWeight::Fp8(..), Some(ActivationQuantization::Fp8Token)) => {
                self.record_fp8_bf16(kernels, weight, input, (output, raw), rows)
            }
            (ProjectionWeight::Fp8Block(..), Some(ActivationQuantization::Fp8Token)) => {
                self.record_fp8_block_bf16(kernels, weight, input, (output, raw), rows)
            }
            _ => Ok(false),
        }
    }

    /// Record a channel-scaled FP8 projection that reads and writes BF16 rows, without the F32
    /// copies [`Self::record_fp8_input_active`] needs. `raw` is scratch as large as `output`.
    /// Sibling projections of one input share its codes.
    ///
    /// False means that this shape does not run on a library GEMM, and nothing was recorded.
    /// # Errors
    /// Fails when the workspace was not prepared for the shape, or a launch is rejected.
    fn record_fp8_bf16(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weight: &ProjectionWeight,
        (input, columns): (Buffer<'_, Bf16>, usize),
        (output, raw): (Buffer<'_, Bf16>, Buffer<'_, f32>),
        rows: usize,
    ) -> Result<bool> {
        let ProjectionWeight::Fp8(w, channel_scale) = weight else {
            return Ok(false);
        };
        let outputs = output.len() / rows.max(1);
        let key = (
            WeightKey::new(weight).map_err(device_error)?,
            rows,
            outputs,
            columns,
        );
        let Some(choice @ Choice::Lt(_)) = self.fp8_strategies.get(&key).copied() else {
            return Ok(false);
        };
        let scale_columns = fp8_scale_columns(weight, columns);
        let (q, qs) = self
            .fp8
            .get(&(rows, columns, scale_columns))
            .ok_or_else(|| device_error("FP8 quantization workspace missing"))?;
        let gemm = Gemm {
            input: q.operand(),
            weight: buffer(w)?,
            output: raw,
            extents: [rows, outputs, columns],
        };
        if !choice.can_record_bf16(&self.vendor_fp8, gemm)? {
            return Ok(false);
        }
        let extents = Extent::narrow(input).zip(Extent::narrow(output));
        let key = extents.and_then(|extents| {
            let codes = (q.operand(), qs.operand());
            operand_key(extents, [rows, columns], QuantKind::Fp8Token, codes, false)
        });
        let (reuse, ticket) = self.quant_reuse.prepare(key);
        let result = (|| {
            if !reuse {
                contract
                    .projection
                    .quantize_fp8_rows_bf16(scope, columns, q.operand(), qs.operand(), input)
                    .map_err(device_error)?;
            }
            let scales = [qs.operand(), buffer(channel_scale)?];
            choice.record_bf16(scope, &self.vendor_fp8, gemm, scales, output)
        })();
        self.quant_reuse.finish(ticket, matches!(result, Ok(true)));
        result
    }

    /// Record a block-128 FP8 projection over BF16 rows, sharing quantized FP8 codes across
    /// sibling projections. Uses direct BF16 cuBLASLt when prepared (zero widen/narrow), else
    /// F32 cuBLASLt or native FP8-block MMA followed by `narrow_bf16`.
    fn record_fp8_block_bf16(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weight: &ProjectionWeight,
        (input, columns): (Buffer<'_, Bf16>, usize),
        (output, raw): (Buffer<'_, Bf16>, Buffer<'_, f32>),
        rows: usize,
    ) -> Result<bool> {
        let ProjectionWeight::Fp8Block(..) = weight else {
            return Ok(false);
        };
        let outputs = output.len() / rows.max(1);
        let scale_columns = fp8_scale_columns(weight, columns);
        let (q, qs) = self
            .fp8
            .get(&(rows, columns, scale_columns))
            .ok_or_else(|| device_error("FP8 quantization workspace missing"))?;
        let (q, qs) = (q.operand(), qs.operand());
        let use_lt_bf16 = build_block_gemm_typed(
            weight,
            (q, qs),
            BlockOutput::Bf16(output),
            (rows, outputs, columns),
        )
        .is_some_and(|gemm| self.vendor_fp8.can_record_block(gemm));
        let use_lt_f32 = !use_lt_bf16
            && build_block_gemm_typed(
                weight,
                (q, qs),
                BlockOutput::F32(raw),
                (rows, outputs, columns),
            )
            .is_some_and(|gemm| self.vendor_fp8.can_record_block(gemm));
        let transposed = use_lt_bf16 || use_lt_f32;
        let key = Extent::narrow(input)
            .zip(Extent::narrow(output))
            .and_then(|extents| {
                operand_key(
                    extents,
                    [rows, columns],
                    QuantKind::Fp8Block,
                    (q, qs),
                    transposed,
                )
            });
        let (reuse, ticket) = self.quant_reuse.prepare(key);
        let scratch = self.dense_split_scratch()?;
        let result = (|| -> Result<bool> {
            if !reuse {
                let kind = if transposed {
                    Fp8QuantKind::BlockTransposed {
                        block: FP8_BLOCK_COLUMNS,
                    }
                } else {
                    Fp8QuantKind::Block {
                        block: FP8_BLOCK_COLUMNS,
                    }
                };
                contract
                    .projection
                    .quantize_fp8_block_bf16(
                        scope,
                        &Fp8QuantPlan {
                            kind,
                            rows,
                            columns,
                        },
                        q,
                        qs,
                        input,
                    )
                    .map_err(device_error)?;
            }
            finish_fp8_block_bf16_gemm(
                (contract, scope),
                &self.vendor_fp8,
                weight,
                (q, qs),
                (output, raw),
                (rows, outputs, columns),
                (use_lt_bf16, use_lt_f32, scratch),
            )
        })();
        self.quant_reuse.finish(ticket, matches!(result, Ok(true)));
        result
    }

    pub(super) fn record_fp8_input_active(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weight: &ProjectionWeight,
        input: Buffer<'_, f32>,
        output: RowMajor<'_, f32>,
        columns: usize,
        (certified, active_rows): (bool, Option<Buffer<'_, i32>>),
    ) -> Result<()> {
        if !matches!(
            weight,
            ProjectionWeight::Fp8(..) | ProjectionWeight::Fp8Block(..)
        ) {
            return Err(device_error("FP8 workspace weight"));
        }
        let rows = output.rows;
        // The scales layout follows the weight's quantization mode, and the key has to say which.
        let scale_columns = fp8_scale_columns(weight, columns);
        let pending_max = self.norm_maximum.take();
        let (q, qs) = self
            .fp8
            .get(&(rows, columns, scale_columns))
            .ok_or_else(|| device_error("FP8 quantization workspace missing"))?;
        let (q, qs) = (q.operand(), qs.operand());
        let row_quantized = pending_max.is_some_and(|pending| {
            matches!(weight, ProjectionWeight::Fp8(..))
                && pending.matches_fp8_row(
                    certified.then_some(input.address()),
                    rows,
                    columns,
                    q.address(),
                    qs.address(),
                )
        });
        let maximum_ready = !row_quantized
            && pending_max.is_some_and(|pending| {
                matches!(weight, ProjectionWeight::Fp8(..))
                    && pending.matches(certified.then_some(input.address()), rows, columns)
            });
        let use_block_lt = build_block_gemm(weight, (q, qs), output, columns)
            .is_some_and(|gemm| self.vendor_fp8.can_record_block(gemm));
        let block_ready = self.norm_fp8_block.take().is_some_and(|pending| {
            matches!(weight, ProjectionWeight::Fp8Block(..))
                && pending.matches(
                    certified.then_some(input.address()),
                    rows,
                    columns,
                    q.address(),
                    qs.address(),
                    use_block_lt,
                )
        });
        let kind = match weight {
            ProjectionWeight::Fp8(..) => Some(QuantKind::Fp8Token),
            ProjectionWeight::Fp8Block(..) => Some(QuantKind::Fp8Block),
            _ => None,
        };
        let key = kind.and_then(|kind| {
            quant_key(
                certified,
                input,
                output,
                rows,
                columns,
                kind,
                (q, qs),
                use_block_lt,
            )
        });
        let (reuse, ticket) = self.quant_reuse.prepare(key);
        let scratch = self.dense_split_scratch()?;
        let record = || match weight {
            ProjectionWeight::Fp8Block(w, block_scale, compact_scale) => record_fp8_block_dispatch(
                (contract, scope),
                &self.vendor_fp8,
                (w, block_scale, compact_scale.as_ref()),
                input,
                (q, qs),
                output,
                (rows, columns),
                (use_block_lt, reuse || block_ready, active_rows, scratch),
            ),
            ProjectionWeight::Fp8(w, channel_scale) => self.record_fp8_channel_dispatch(
                (contract, scope),
                weight,
                (w, channel_scale),
                input,
                (q, qs),
                output,
                (rows, columns),
                (maximum_ready, reuse, row_quantized),
            ),
            _ => Err(device_error("FP8 workspace weight")),
        };
        let result = record();
        self.quant_reuse.finish(ticket, result.is_ok());
        result
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Channel-scaled FP8 dispatch binds strategies, weights, quantizer, and reuse state"
    )]
    fn record_fp8_channel_dispatch(
        &self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weight: &ProjectionWeight,
        (w, channel_scale): (&Matrix<f8e4m3fn>, &Allocation<f32>),
        input: Buffer<'_, f32>,
        (q, qs): (Buffer<'_, Fp8>, Buffer<'_, f32>),
        output: RowMajor<'_, f32>,
        (rows, columns): (usize, usize),
        (maximum_ready, reuse, row_quantized): (bool, bool, bool),
    ) -> Result<()> {
        if !(reuse || row_quantized) {
            contract
                .projection
                .quantize_fp8(
                    scope,
                    &Fp8QuantPlan {
                        kind: fp8_quant_reduction::kind(columns, maximum_ready),
                        rows,
                        columns,
                    },
                    q,
                    qs,
                    input,
                )
                .map_err(device_error)?;
        }
        #[cfg(test)]
        if !reuse {
            norm_maximum::record_consumption(maximum_ready || row_quantized);
        }
        let gemm = Gemm {
            input: q,
            weight: buffer(w)?,
            output: output.buffer,
            extents: [rows, output.columns, columns],
        };
        let scales = [qs, buffer(channel_scale)?];
        if self.vendor_diagnostic && self.vendor_fp8.record(scope, gemm, scales)? {
            return Ok(());
        }
        let choice = self
            .fp8_strategies
            .get(&(
                WeightKey::new(weight).map_err(device_error)?,
                rows,
                output.columns,
                columns,
            ))
            .copied()
            .unwrap_or_else(|| Choice::baseline(rows));
        choice.record((contract, scope), &self.vendor_fp8, gemm, scales)
    }
}

/// Small-batch (`M <= 16`) block-128 FP8 projections run the register-direct MMA rows kernel
/// with deterministic Split-K rather than Hopper cuBLASLt WGMMA tiles tuned for wide prompts.
pub(super) const BLOCK_FP8_LT_MIN_ROWS: usize = 17;

fn build_block_gemm_typed<'a>(
    weight: &'a ProjectionWeight,
    (q, qs): (Buffer<'a, Fp8>, Buffer<'a, f32>),
    output: BlockOutput<'a>,
    (rows, outputs, columns): (usize, usize, usize),
) -> Option<BlockGemm<'a>> {
    let ProjectionWeight::Fp8Block(w, _, Some(compact)) = weight else {
        return None;
    };
    if rows < BLOCK_FP8_LT_MIN_ROWS {
        return None;
    }
    Some(BlockGemm {
        input: q,
        input_scales: qs,
        weight: buffer(w).ok()?,
        weight_scales: buffer(compact).ok()?,
        output,
        extents: [rows, outputs, columns],
    })
}

fn build_block_gemm<'a>(
    weight: &'a ProjectionWeight,
    codes: (Buffer<'a, Fp8>, Buffer<'a, f32>),
    output: RowMajor<'a, f32>,
    columns: usize,
) -> Option<BlockGemm<'a>> {
    build_block_gemm_typed(
        weight,
        codes,
        BlockOutput::F32(output.buffer),
        (output.rows, output.columns, columns),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Block-scaled dispatch binds vendor/native operands, weights, and reuse state"
)]
fn record_fp8_block_dispatch(
    (contract, recording): (&Kernels, &Recording<'_>),
    vendor_fp8: &vendor_fp8::Support,
    weights: (&Matrix<f8e4m3fn>, &Matrix<f32>, Option<&Matrix<f32>>),
    input: Buffer<'_, f32>,
    (q, qs): (Buffer<'_, Fp8>, Buffer<'_, f32>),
    output: RowMajor<'_, f32>,
    (rows, columns): (usize, usize),
    (use_block_lt, reuse, active_rows, scratch): (
        bool,
        bool,
        Option<Buffer<'_, i32>>,
        Option<Buffer<'_, f32>>,
    ),
) -> Result<()> {
    let use_vendor = use_block_lt && weights.2.is_some();
    if !reuse {
        let kind = if use_vendor {
            Fp8QuantKind::BlockTransposed {
                block: FP8_BLOCK_COLUMNS,
            }
        } else {
            Fp8QuantKind::Block {
                block: FP8_BLOCK_COLUMNS,
            }
        };
        contract
            .projection
            .quantize_fp8(
                recording,
                &Fp8QuantPlan {
                    kind,
                    rows,
                    columns,
                },
                q,
                qs,
                input,
            )
            .map_err(device_error)?;
    }
    record_fp8_block_gemm(
        (contract, recording),
        vendor_fp8,
        weights,
        (q, qs),
        output,
        (rows, columns),
        (use_vendor, active_rows, scratch),
    )
}

/// Dispatch an already-quantized block-scaled FP8 BF16 activation through direct BF16 cuBLASLt,
/// or fall back to F32 cuBLASLt / native MMA followed by `narrow_bf16`.
fn finish_fp8_block_bf16_gemm(
    (contract, scope): (&Kernels, &Recording<'_>),
    vendor_fp8: &vendor_fp8::Support,
    weight: &ProjectionWeight,
    (q, qs): (Buffer<'_, Fp8>, Buffer<'_, f32>),
    (output, raw): (Buffer<'_, Bf16>, Buffer<'_, f32>),
    (rows, outputs, columns): (usize, usize, usize),
    (use_lt_bf16, use_lt_f32, scratch): (bool, bool, Option<Buffer<'_, f32>>),
) -> Result<bool> {
    let ProjectionWeight::Fp8Block(w, block_scale, compact_scale) = weight else {
        return Ok(false);
    };
    if use_lt_bf16 && let Some(compact) = compact_scale {
        let gemm = BlockGemm {
            input: q,
            input_scales: qs,
            weight: buffer(w)?,
            weight_scales: buffer(compact)?,
            output: BlockOutput::Bf16(output),
            extents: [rows, outputs, columns],
        };
        if !vendor_fp8.record_block(scope, gemm)? {
            return Err(device_error("vendor block FP8 BF16 record"));
        }
        return Ok(true);
    }
    record_fp8_block_gemm(
        (contract, scope),
        vendor_fp8,
        (w, block_scale, compact_scale.as_ref()),
        (q, qs),
        RowMajor::new(raw, rows, outputs)?,
        (rows, columns),
        (use_lt_f32, None, scratch),
    )?;
    contract
        .projection
        .narrow_bf16(scope, output, raw)
        .map_err(device_error)?;
    Ok(true)
}

/// Dispatch an already-quantized block-scaled FP8 activation through cuBLASLt or native FP8 MMA.
fn record_fp8_block_gemm(
    (contract, recording): (&Kernels, &Recording<'_>),
    vendor_fp8: &vendor_fp8::Support,
    (w, block_scale, compact_scale): (&Matrix<f8e4m3fn>, &Matrix<f32>, Option<&Matrix<f32>>),
    (q, qs): (Buffer<'_, Fp8>, Buffer<'_, f32>),
    output: RowMajor<'_, f32>,
    (rows, columns): (usize, usize),
    (use_block_lt, active_rows, scratch): (bool, Option<Buffer<'_, i32>>, Option<Buffer<'_, f32>>),
) -> Result<()> {
    if use_block_lt && let Some(compact) = compact_scale {
        let gemm = BlockGemm {
            input: q,
            input_scales: qs,
            weight: buffer(w)?,
            weight_scales: buffer(compact)?,
            output: BlockOutput::F32(output.buffer),
            extents: [rows, output.columns, columns],
        };
        if !vendor_fp8.record_block(recording, gemm)? {
            return Err(device_error("vendor block FP8 record"));
        }
        return Ok(());
    }
    let plan = GemmPlan {
        main_loop: GemmLoop::Plain,
        rows,
        outputs: output.columns,
        columns,
        tile: native_tile(rows),
    };
    if let Some(compact) = compact_scale
        && (2..BLOCK_FP8_LT_MIN_ROWS).contains(&rows)
    {
        let compact_ref = WeightRef::Fp8Block128 {
            weight: buffer(w)?,
            scales: buffer(compact)?,
            scale_stride: compact.columns(),
        };
        if contract
            .projection
            .gemm_fp8_blk128_rows(
                recording,
                &plan,
                output.buffer,
                (q, qs),
                compact_ref,
                scratch,
            )
            .map_err(device_error)?
        {
            return Ok(());
        }
    }
    let mma_weight = match compact_scale {
        Some(compact) if rows >= FP8_MMA_MIN_ROWS => WeightRef::Fp8Block128 {
            weight: buffer(w)?,
            scales: buffer(compact)?,
            scale_stride: compact.columns(),
        },
        _ => WeightRef::Fp8 {
            weight: buffer(w)?,
            scales: buffer(block_scale)?,
        },
    };
    let fallback_weight = WeightRef::Fp8 {
        weight: buffer(w)?,
        scales: buffer(block_scale)?,
    };
    if rows < FP8_MMA_MIN_ROWS {
        return contract
            .projection
            .gemm_fp8(
                recording,
                &plan,
                output.buffer,
                (q, qs),
                fallback_weight,
                Some(FP8_BLOCK_COLUMNS),
            )
            .map_err(device_error);
    }
    let mma = contract.projection.gemm_fp8_mma_active(
        recording,
        &plan,
        output.buffer,
        (q, qs),
        mma_weight,
        (Some(FP8_BLOCK_COLUMNS), active_rows),
    );
    match mma {
        Err(error) if error.code == infer_core::ErrorCode::Unsupported => contract
            .projection
            .gemm_fp8(
                recording,
                &plan,
                output.buffer,
                (q, qs),
                fallback_weight,
                Some(FP8_BLOCK_COLUMNS),
            )
            .map_err(device_error),
        other => other.map_err(device_error),
    }
}

/// Rows that fill whole quantization groups run them in one launch.
const fn fp4_quant_plan(rows: usize, columns: usize) -> Fp4QuantPlan {
    let (kind, codes_tile, scales_tile) = if rows.is_multiple_of(QUANTIZATION_ROWS) {
        (
            Fp4QuantKind::RowGroups {
                rows: QUANTIZATION_ROWS,
            },
            [QUANTIZATION_ROWS, NVFP4_QUANT_CODES_TILE[1]],
            [QUANTIZATION_ROWS, NVFP4_QUANT_SCALES_TILE[1]],
        )
    } else {
        (
            Fp4QuantKind::Whole,
            NVFP4_QUANT_CODES_TILE,
            NVFP4_QUANT_SCALES_TILE,
        )
    };
    Fp4QuantPlan {
        kind,
        rows,
        columns,
        codes_tile,
        scales_tile,
    }
}

const fn fp8_scale_columns(weight: &ProjectionWeight, columns: usize) -> usize {
    match weight {
        ProjectionWeight::Fp8Block(..) => columns / FP8_BLOCK_COLUMNS,
        _ => 1,
    }
}
/// Start and length in bytes of an operand.
#[derive(Clone, Copy)]
struct Extent(u64, usize);

impl Extent {
    fn wide(buffer: Buffer<'_, f32>) -> Option<Self> {
        Some(Self(
            buffer.address(),
            buffer.len().checked_mul(size_of::<f32>())?,
        ))
    }

    fn narrow(buffer: Buffer<'_, Bf16>) -> Option<Self> {
        Some(Self(
            buffer.address(),
            buffer.len().checked_mul(size_of::<bf16>())?,
        ))
    }

    fn end(self) -> Option<u64> {
        self.0.checked_add(u64::try_from(self.1).ok()?)
    }
}

/// The identity of `[rows, columns]` codes, or `None` when a projection writes over its input, so
/// that the next one would read something else.
fn operand_key<Q, S>(
    (input, output): (Extent, Extent),
    [rows, columns]: [usize; 2],
    kind: QuantKind,
    (codes, scales): (Buffer<'_, Q>, Buffer<'_, S>),
    scales_transposed: bool,
) -> Option<QuantKey> {
    if input.0 == 0 || (input.0 < output.end()? && output.0 < input.end()?) {
        return None;
    }
    let shape = [i32::try_from(rows).ok()?, i32::try_from(columns).ok()?];
    Some(QuantKey {
        input_pointer: input.0,
        rows,
        columns,
        shape,
        strides: [shape[1], 1],
        kind,
        codes_pointer: codes.address(),
        scales_pointer: scales.address(),
        scales_transposed,
    })
}

/// [`operand_key`] of F32 rows. Only the certified whole-matrix paths may reuse quantized
/// activations.
#[expect(
    clippy::too_many_arguments,
    reason = "Quantization cache key binds operand pointers, dimensions, strides, and transposed scale contract"
)]
fn quant_key<Q, S>(
    certified: bool,
    input: Buffer<'_, f32>,
    output: RowMajor<'_, f32>,
    rows: usize,
    columns: usize,
    kind: QuantKind,
    codes: (Buffer<'_, Q>, Buffer<'_, S>),
    scales_transposed: bool,
) -> Option<QuantKey> {
    if !certified || input.len() != rows.checked_mul(columns)? {
        return None;
    }
    let extents = (Extent::wide(input)?, Extent::wide(output.buffer)?);
    operand_key(extents, [rows, columns], kind, codes, scales_transposed)
}

/// Independent Lt diagnostics are confined to test executables, never production serving.
#[cfg(not(test))]
const fn vendor_diagnostic_enabled() -> bool {
    false
}
#[cfg(test)]
fn vendor_diagnostic_enabled() -> bool {
    var("INFER_CUDA_VENDOR_FP8").is_ok_and(|value| value == "1" || value == "true")
}

#[cfg(test)]
mod tests;
