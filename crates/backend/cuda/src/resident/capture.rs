mod attention;
mod block_residual;
pub(in crate::resident) mod checkpoint;
pub mod ple;
mod rope;
pub(in crate::resident) mod sparse_attention;
pub(in crate::resident) mod state;
mod stream_residual;

use super::arena::SlotMemory;
use super::attention_decode;
use super::narrow_kv;
use super::norm_lowering::layout;
use super::norm_rope;
use super::nvfp4_gemm;
use super::profile;
use super::projection_lowering::Lowering;
use super::projection_lowering::Mode;
use super::projection_lowering::lower;
#[cfg(test)]
use super::small_gemm;
#[cfg(all(test, feature = "cuda-tile"))]
use super::tests::gated_norm_discovery;
use super::{ActivationArena, ProgramWeights};
use crate::buffers::{RowMajor, buffer};
use crate::constants::CB_DECODE_SLOTS;
use crate::constants::DEFAULT_TILE_COLUMNS;
use crate::constants::DEFAULT_TILE_ROWS;
#[cfg(test)]
use crate::constants::GEMV_WIDE_OUTPUT_RATIO;
use crate::device::CudaDevice;
use crate::device::device_error as error;
use crate::kernel_source::jit::JitOptions;
use crate::kernel_source::runtime::Allocation;
use crate::resident::states::States;
use crate::resident::weights::FusionWeights;
use crate::resident::weights::activation::ActivationDtype;
use crate::resident::weights::format::Format;
use crate::strategy::LinearTiling;
use crate::tuning::gated_norm::options as gated_norm_options;
use infer_core::Error;
use infer_core::Result;
use infer_core::TensorId;
use infer_cuda_kernels::contract::{
    Bf16, BinaryOp, Buffer, DenseKernel, DenseRowsPlan, EmbeddingPlan, FloatBuffer,
    FusionNormBuffers, FusionNormPlan, FusionShape, Kernels, NormBf16Buffers, NormBuffers,
    NormPlan, ProductBf16Buffers, ProductBuffers, Recording, SplitPlan, UnaryOp,
};
use infer_ir::{DataflowGraph, FusedRun, GateActivation, GatedProduct, TensorNode, TensorOp};

/// How activation slots are bound for one captured node.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CaptureMode {
    /// Width 1 and verification widths: every slot is one flat `[size]` tensor.
    Flat,
    /// Prefill width 32: every slot is one `[32, size]` tensor used as a whole.
    Batched,
    /// Serving slots retain one normalization policy when physical funding narrows the pool.
    Pooled,
    /// Candidate rows retain the ordinary pool's normalization policy.
    Verification { slots: usize },
    /// Contiguous prompt rows with [position, active rows, state offset, unused] metadata.
    Prefill,
    /// Prefill width 32 with a per-lane `(t, h, w)` rotary table instead of one base position.
    PrefillRotary,
    /// Prefill width 32, one lane at a time: slots stay `[32, size]`, kernels
    /// with per-lane metadata or ordered state read and write single rows.
    Row(usize),
}

/// Whether a fused-run capture owns the sequential states its nodes advance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RunState {
    /// This capture owns the sequence's states (single-lane program capture).
    Owned,
    /// States are managed outside this whole-batch capture (slot, verify, or prompt capture).
    External,
}

/// Capture mode categories declared on each [`FUSED_RUN_ORDER`] entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FusedRunMode {
    Flat,
    Pooled,
    Batched,
    Verification,
}

impl FusedRunMode {
    const fn of(mode: CaptureMode) -> Option<Self> {
        match mode {
            CaptureMode::Flat => Some(Self::Flat),
            CaptureMode::Pooled => Some(Self::Pooled),
            CaptureMode::Batched => Some(Self::Batched),
            CaptureMode::Verification { .. } => Some(Self::Verification),
            CaptureMode::Prefill | CaptureMode::PrefillRotary | CaptureMode::Row(_) => None,
        }
    }
}

/// One fused-run kernel family in [`FUSED_RUN_ORDER`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FusedRunKind {
    StreamGateProjection,
    DenseGroup,
    NormedMix,
    NormedGroup,
    MoeFusedRun,
    StreamResidualFusedRun,
    NormRopeFlat,
    ProductRun,
    AttentionInputBatch,
}

/// One entry of [`FUSED_RUN_ORDER`], pairing a fused-run family with the modes that try it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FusedRunEntry {
    pub(super) kind: FusedRunKind,
    pub(super) modes: &'static [FusedRunMode],
}

impl FusedRunEntry {
    /// Whether this fused run may record under `mode`.
    pub(super) fn supports(self, mode: CaptureMode) -> bool {
        FusedRunMode::of(mode).is_some_and(|tag| self.modes.contains(&tag))
    }
}

/// Modes that accept the row-independent stateless and routed-expert fused runs.
const ROW_INDEPENDENT_RUN_MODES: &[FusedRunMode] = &[
    FusedRunMode::Flat,
    FusedRunMode::Pooled,
    FusedRunMode::Batched,
    FusedRunMode::Verification,
];

/// Modes that accept shared-input dense projection groups and stream-gate projections.
const DENSE_GROUP_RUN_MODES: &[FusedRunMode] = &[
    FusedRunMode::Flat,
    FusedRunMode::Pooled,
    FusedRunMode::Verification,
];

/// Single ordered fused-run table shared by flat, pooled, verification, and prompt captures.
///
/// Order is significant:
/// - `StreamGateProjection` precedes `DenseGroup` so a stream-gate projection claims its
///   leading `Linear` before a standalone dense group does.
/// - `NormedMix` precedes `NormedGroup` so a depth mix keeps its norm before projections
///   after it.
pub(super) const FUSED_RUN_ORDER: &[FusedRunEntry] = &[
    FusedRunEntry {
        kind: FusedRunKind::StreamGateProjection,
        modes: DENSE_GROUP_RUN_MODES,
    },
    FusedRunEntry {
        kind: FusedRunKind::DenseGroup,
        modes: DENSE_GROUP_RUN_MODES,
    },
    FusedRunEntry {
        kind: FusedRunKind::NormedMix,
        modes: &[FusedRunMode::Flat, FusedRunMode::Pooled],
    },
    FusedRunEntry {
        kind: FusedRunKind::NormedGroup,
        modes: &[FusedRunMode::Flat],
    },
    FusedRunEntry {
        kind: FusedRunKind::MoeFusedRun,
        modes: ROW_INDEPENDENT_RUN_MODES,
    },
    FusedRunEntry {
        kind: FusedRunKind::StreamResidualFusedRun,
        modes: ROW_INDEPENDENT_RUN_MODES,
    },
    FusedRunEntry {
        kind: FusedRunKind::NormRopeFlat,
        modes: &[FusedRunMode::Flat],
    },
    FusedRunEntry {
        kind: FusedRunKind::ProductRun,
        modes: ROW_INDEPENDENT_RUN_MODES,
    },
    FusedRunEntry {
        kind: FusedRunKind::AttentionInputBatch,
        modes: &[FusedRunMode::Flat],
    },
];

pub(super) struct Capture<'a> {
    pub scope: &'a Recording<'a>,
    #[expect(dead_code, reason = "Retained for capture test harnesses")]
    pub device: &'a CudaDevice,
    pub arena: &'a mut ActivationArena,
    pub weights: &'a ProgramWeights,
    pub nvfp4: &'a mut nvfp4_gemm::Workspace,
    pub attention: &'a mut attention_decode::Workspace,
    pub fp8_states: &'a mut narrow_kv::NarrowCaches,
    pub states: &'a mut States,
    pub metadata: Buffer<'a, i32>,
    /// Logical-to-physical KV block ids for the sequence this capture belongs to; kernels
    /// resolve every KV position through it. A program that owns its cache maps it as the
    /// identity, and a paged slot pool fills it with the shared blocks the slot holds.
    pub table: Buffer<'a, i32>,
    pub external: Buffer<'a, f32>,
    pub capacity: usize,
    pub fusion: &'a mut Option<FusionWorkspace>,
    pub mode: CaptureMode,
}

/// Narrowest split part the tiled split kernel takes.
const TILED_SPLIT_WIDTH: usize = 32;

/// A draft's embedding and hidden rows through their fusion norm; the reduction width follows
/// the dimension alone.
fn record_embedding(
    scope: &Recording<'_>,
    kernels: &Kernels,
    plan: &EmbeddingPlan,
    (output, weight): (Buffer<'_, f32>, Buffer<'_, Bf16>),
    (external, metadata): (Buffer<'_, f32>, Buffer<'_, i32>),
) -> Result<()> {
    kernels
        .projection
        .embedding(scope, plan, output, weight, external, metadata)
        .map_err(error)
}

fn record_fusion_norm(
    scope: &Recording<'_>,
    kernels: &Kernels,
    fusion: &FusionWeights,
    dimension: usize,
    (embedding, hidden, out): (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
) -> Result<()> {
    kernels
        .norm
        .fusion(
            scope,
            &FusionNormPlan {
                shape: FusionShape::Single,
                dimension,
                epsilon: fusion.epsilon,
                offset: fusion.offset,
            },
            FusionNormBuffers {
                out,
                embedding,
                hidden,
                norms: buffer(&fusion.norms)?,
            },
        )
        .map_err(error)
}

/// One part of a split, which must sit on a multiple of its power-of-two width.
fn split_plan(widths: &[usize], part: usize, elements: usize) -> Result<SplitPlan> {
    let width = widths[part];
    let offset: usize = widths[..part].iter().sum();
    if !width.is_power_of_two() || !offset.is_multiple_of(width) {
        return Err(error("unsupported device split alignment"));
    }
    Ok(SplitPlan {
        rows: elements / width,
        stride: widths.iter().sum(),
        width,
        part: offset / width,
    })
}

impl Capture<'_> {
    /// An activation or weight constant as a kernel operand: a lane's row sits inside its batched
    /// slot. Split out from `&self` so callers borrowing `&mut self.attention` can resolve inputs.
    pub(super) fn resolve_input<'a>(
        weights: &'a ProgramWeights,
        arena: &'a ActivationArena,
        mode: CaptureMode,
        id: TensorId,
    ) -> Result<Buffer<'a, f32>> {
        if let Some(value) = weights.constants.get(&id) {
            return Ok(value.buffer());
        }
        let slot = arena.activation(id).map_err(error)?;
        let CaptureMode::Row(lane) = mode else {
            return Ok(slot);
        };
        let row = slot.len() / arena.lanes();
        let start = lane
            .checked_mul(row)
            .ok_or_else(|| error("activation row offset overflow"))?;
        let end = start
            .checked_add(row)
            .ok_or_else(|| error("activation row end overflow"))?;
        slot.slice(start..end).map_err(error)
    }

    /// An activation or weight constant as a kernel operand: a lane's row sits inside its batched
    /// slot.
    pub(super) fn input_buffer(&self, id: TensorId) -> Result<Buffer<'_, f32>> {
        Self::resolve_input(self.weights, self.arena, self.mode, id)
    }

    /// Resolve a BF16 arena activation, applying the same lane slice as `resolve_input`.
    pub(super) fn resolve_input_bf16(
        arena: &ActivationArena,
        mode: CaptureMode,
        id: TensorId,
    ) -> Result<Buffer<'_, Bf16>> {
        let slot = arena.activation_bf16(id).map_err(error)?;
        let CaptureMode::Row(lane) = mode else {
            return Ok(slot);
        };
        let row = slot.len() / arena.lanes();
        let start = lane
            .checked_mul(row)
            .ok_or_else(|| error("activation row offset overflow"))?;
        let end = start
            .checked_add(row)
            .ok_or_else(|| error("activation row end overflow"))?;
        slot.slice(start..end).map_err(error)
    }

    pub(super) fn input_buffer_bf16(&self, id: TensorId) -> Result<Buffer<'_, Bf16>> {
        Self::resolve_input_bf16(self.arena, self.mode, id)
    }

    /// An activation or weight constant as a kernel operand in the element type it is kept in.
    pub(super) fn input_float(&self, id: TensorId) -> Result<FloatBuffer<'_>> {
        if !self.weights.constants.contains_key(&id)
            && self.arena.get(id).map_err(error)?.dtype() == ActivationDtype::Bf16
        {
            return self.input_buffer_bf16(id).map(FloatBuffer::from);
        }
        self.input_buffer(id).map(FloatBuffer::from)
    }

    /// The F32 view of `id` for a kernel that has no BF16 form of the operand. A BF16 activation
    /// widens into the arena's bridge, which stays valid until the next bridged operator records.
    pub(super) fn widened_input(&self, id: TensorId) -> Result<Buffer<'_, f32>> {
        match self.input_float(id)? {
            FloatBuffer::F32(input) => Ok(input),
            FloatBuffer::Bf16(input) => {
                let [widened] = self.arena.bridge_slices([input.len()])?;
                self.weights
                    .kernels
                    .state
                    .widen_bf16(self.scope, widened, input)
                    .map_err(error)?;
                Ok(widened)
            }
        }
    }

    pub fn record(&mut self, node: &TensorNode) -> Result<()> {
        for (part, id) in node.outputs.iter().enumerate() {
            let index = self.arena.slot(*id).map_err(error)?;
            let output = self.arena.memory(index).map_err(error)?;
            #[cfg(test)]
            if self.mode == CaptureMode::Prefill
                && matches!(node.op, TensorOp::Attention { .. })
                && !self.attention.taps.buffers.is_empty()
            {
                let input = |id| {
                    self.weights.constants.get(&id).map_or_else(
                        || self.arena.activation(id).map_err(error),
                        |constant| Ok(constant.buffer()),
                    )
                };
                self.attention.taps.inputs(
                    self.scope,
                    (*id, self.arena.lanes()),
                    [
                        input(node.inputs[0])?,
                        input(node.inputs[1])?,
                        input(node.inputs[2])?,
                    ],
                    (self.metadata, self.table),
                )?;
            }
            self.operation(node, &output, part)?;
            #[cfg(test)]
            if self.mode == CaptureMode::Prefill
                && matches!(node.op, TensorOp::Attention { .. })
                && !self.attention.taps.buffers.is_empty()
            {
                self.attention.taps.output(
                    self.scope,
                    (*id, self.arena.lanes()),
                    output.buffer().map_err(error)?,
                )?;
            }
        }
        Ok(())
    }

    /// Record every node of a program graph, optionally skipping the logits-producing
    /// node (a prefill graph leaves the logits readout to its `_last` twin).
    pub(super) fn record_program(
        &mut self,
        graph: &DataflowGraph,
        skip_logits: bool,
        mut profile: Option<&mut profile::SlotProfile>,
    ) -> Result<()> {
        let quant_plan = (self.mode == CaptureMode::Flat)
            .then(|| nvfp4_gemm::QuantPairPlan::new(graph, self.weights));
        self.nvfp4.begin_quant_capture();
        let flat = self.mode == CaptureMode::Flat;
        let role = |index| {
            flat.then(|| quant_plan.as_ref().and_then(|plan| plan.role(index)))
                .flatten()
        };
        let mut record = || {
            let mut index = 0;
            while let Some(node) = graph.nodes.get(index) {
                if skip_logits && node.outputs.iter().any(|id| Some(*id) == graph.logits) {
                    self.nvfp4.enter_quant_node(index, None);
                    index += 1;
                    continue;
                }
                self.nvfp4.enter_quant_node(index, role(index));
                if let Some(active_profile) = profile.as_deref_mut() {
                    active_profile.graph().boundary(self.scope, index, node)?;
                }
                // Fused runs (dense BF16 or FP8 projections, or a normed depth mix) only defer to
                // activation-quantized CSE pairs for FP4 on single-row flat decode, or for all
                // quantized pairs at multi-row widths where shared activation quantization applies.
                let single_flat = self.mode == CaptureMode::Flat && self.arena.lanes() == 1;
                let blocks_run = |entry: Option<nvfp4_gemm::QuantPairRole>| match entry {
                    None => false,
                    Some(entry) if single_flat => {
                        matches!(entry.kind(), nvfp4_gemm::QuantKind::Fp4(_))
                    }
                    Some(_) => true,
                };
                let grouped = if !blocks_run(role(index)) && !blocks_run(role(index + 1)) {
                    self.record_fused_run(graph, index, RunState::Owned)?
                } else {
                    0
                };
                if grouped == 0 {
                    self.record(node)?;
                    index += 1;
                } else {
                    self.nvfp4.clear_quant_reuse();
                    for member in index + 1..index + grouped {
                        self.nvfp4.enter_quant_node(member, None);
                    }
                    index += grouped;
                }
            }
            if let Some(active_profile) = profile.as_deref_mut() {
                active_profile.graph().finish(self.scope)?;
            }
            Ok(())
        };
        let result = record();
        self.nvfp4.end_quant_capture();
        result
    }

    /// Record the first fused run in [`FUSED_RUN_ORDER`] eligible for `self.mode` that opens at
    /// `index`, returning how many nodes it covered (zero when none matches).
    pub(super) fn record_fused_run(
        &self,
        graph: &DataflowGraph,
        index: usize,
        state: RunState,
    ) -> Result<usize> {
        for &entry in FUSED_RUN_ORDER {
            if !entry.supports(self.mode) {
                continue;
            }
            let covered = match entry.kind {
                FusedRunKind::StreamGateProjection => self.record_hc_up_gate(graph, index)?,
                FusedRunKind::DenseGroup => self.record_dense_group(graph, index)?,
                FusedRunKind::NormedMix => self.record_normed_mix(graph, index)?,
                FusedRunKind::NormedGroup => self.record_normed_group(graph, index)?,
                FusedRunKind::MoeFusedRun => self.record_moe_fused_run(graph, index)?,
                FusedRunKind::StreamResidualFusedRun => self.record_hc_fused_run(graph, index)?,
                FusedRunKind::NormRopeFlat if self.arena.lanes() == 1 => norm_rope::record_flat(
                    self.scope,
                    (index, graph),
                    self.arena,
                    self.weights,
                    self.metadata,
                )?,
                FusedRunKind::NormRopeFlat => 0,
                FusedRunKind::ProductRun => self.record_product_run(graph, index)?,
                FusedRunKind::AttentionInputBatch => {
                    self.record_attention_input_batch(graph, index, state == RunState::Owned)?
                }
            };
            if covered > 0 {
                return Ok(covered);
            }
        }
        Ok(0)
    }

    /// Record a `SwiGLU` [`GatedProduct`] run as one `mlp.product` launch.
    fn record_product_run(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {
        let Some(FusedRun::GatedProduct(GatedProduct {
            activation: GateActivation::Silu,
            gate,
            value,
            output,
        })) = FusedRun::at(graph, index)
        else {
            return Ok(0);
        };
        if self.arena.activation_bf16(output).is_ok() {
            // Constants are kept in F32, so a product with one stays on its own kernel.
            let constant = |id| self.weights.constants.contains_key(id);
            if constant(&gate) || constant(&value) {
                return Ok(0);
            }
            let out = self.arena.activation_bf16(output).map_err(error)?;
            let gate = self.input_buffer_bf16(gate)?;
            let up = self.input_buffer_bf16(value)?;
            if out.len() != gate.len() || out.len() != up.len() {
                return Ok(0);
            }
            self.weights
                .kernels
                .mlp
                .product_bf16(self.scope, ProductBf16Buffers { out, gate, up })
                .map_err(error)?;
            return Ok(2);
        }
        let out = self.arena.activation(output).map_err(error)?;
        let gate = self.input_buffer(gate)?;
        let up = self.input_buffer(value)?;
        if out.len() != gate.len() || out.len() != up.len() {
            return Ok(0);
        }
        self.weights
            .kernels
            .mlp
            .product(self.scope, ProductBuffers { out, gate, up })
            .map_err(error)?;
        Ok(2)
    }

    /// Row-mode twin of [`Self::record`]: kernels write one lane of each batched slot
    /// through a view of that row.
    pub fn record_row(&mut self, node: &TensorNode, lane: usize) -> Result<()> {
        if self.mode != CaptureMode::Row(lane) {
            return Err(error("row capture mode mismatch"));
        }
        for (part, id) in node.outputs.iter().enumerate() {
            let index = self.arena.slot(*id).map_err(error)?;
            let row = self.arena.row_memory(index, lane).map_err(error)?;
            self.operation(node, &row, part)?;
        }
        Ok(())
    }

    /// Record `node`'s part `part` into the slot `output`.
    fn operation(&mut self, node: &TensorNode, output: &SlotMemory, part: usize) -> Result<()> {
        match &node.op {
            TensorOp::MoeRoute { .. }
            | TensorOp::ExpertLinear { .. }
            | TensorOp::MoeCombine { .. } => {
                self.record_moe(node, output)?;
            }
            TensorOp::Scale => self.record_scale(node, output)?,
            TensorOp::Embedding => {
                self.embedding(node, output)?;
            }
            // Outside a media prompt no lane carries media; the prompt graph records the feature
            // rows itself.
            TensorOp::MediaFeature { .. } => self.record_copy(node, output)?,
            TensorOp::Linear => {
                self.linear(node, output)?;
            }
            TensorOp::Silu | TensorOp::Sigmoid => self.record_unary(node, output)?,
            TensorOp::Add | TensorOp::Multiply => self.record_binary(node, output)?,
            TensorOp::Norm {
                head_dim,
                epsilon,
                offset,
            } => {
                self.norm(node, output, *head_dim, *epsilon, *offset, false)?;
            }
            TensorOp::GatedNorm { head_dim, epsilon } => {
                self.norm(node, output, *head_dim, *epsilon, 0.0, true)?;
            }
            TensorOp::Split { widths, .. } => match split_plan(widths, part, output.len()) {
                Ok(plan)
                    if output.dtype() == ActivationDtype::Bf16
                        || plan.width >= TILED_SPLIT_WIDTH =>
                {
                    self.record_split(node, output, &plan)?;
                }
                // Parts off a power-of-two grid, or too narrow for a tile, copy their columns
                // directly: a one-column tile per row left interleaved gate/up splits launch-bound.
                _ => self.record_split_columns(node, output, widths, part)?,
            },
            TensorOp::Rope { .. } => self.record_rope(node, output)?,
            TensorOp::Conv { .. }
            | TensorOp::Delta { .. }
            | TensorOp::Attention { .. }
            | TensorOp::ShortConv { .. }
            | TensorOp::DilatedConv { .. } => self.record_state(node, output)?,
            TensorOp::DepthMix { .. }
            | TensorOp::HeadClip { .. }
            | TensorOp::UnitNorm { .. }
            | TensorOp::Softcap { .. }
            | TensorOp::Concat
            | TensorOp::Subtract
            | TensorOp::GatedUpdate
            | TensorOp::SoftcapGlu { .. } => self.record_block_residual(node, output, part)?,
            TensorOp::ScaleConst { .. }
            | TensorOp::StreamBroadcast { .. }
            | TensorOp::GroupedRmsNorm { .. }
            | TensorOp::StreamGateMean { .. }
            | TensorOp::StreamScatterAdd { .. } => self.record_stream_residual(node, output)?,
            TensorOp::PleEmbed { .. } | TensorOp::PleGate { .. } => {
                self.record_ple(node, output)?;
            }
            TensorOp::GeluTanh
            | TensorOp::GeluErf
            | TensorOp::LayerNorm { .. }
            | TensorOp::Bias => return Err(encoder_only()),
            TensorOp::CausalConv1d { .. }
            | TensorOp::CausalConvTranspose1d { .. }
            | TensorOp::SnakeBeta { .. } => {
                return Err(error("vocoder operators run through CudaVocoder"));
            }
        }
        Ok(())
    }

    fn record_unary(&self, node: &TensorNode, output: &SlotMemory) -> Result<()> {
        let op = if node.op == TensorOp::Sigmoid {
            UnaryOp::Sigmoid
        } else {
            UnaryOp::Silu
        };
        if output.dtype() == ActivationDtype::Bf16 {
            return self
                .weights
                .kernels
                .state
                .unary_bf16(
                    self.scope,
                    op,
                    output.buffer_bf16().map_err(error)?,
                    self.input_buffer_bf16(node.inputs[0])?,
                )
                .map_err(error);
        }
        self.weights
            .kernels
            .state
            .unary(
                self.scope,
                op,
                buffer(output)?,
                self.input_buffer(node.inputs[0])?,
            )
            .map_err(error)
    }

    fn record_binary(&self, node: &TensorNode, output: &SlotMemory) -> Result<()> {
        let op = if node.op == TensorOp::Multiply {
            BinaryOp::Multiply
        } else {
            BinaryOp::Add
        };
        if output.dtype() == ActivationDtype::Bf16 {
            return self
                .weights
                .kernels
                .state
                .binary_bf16(
                    self.scope,
                    op,
                    output.buffer_bf16().map_err(error)?,
                    self.input_buffer_bf16(node.inputs[0])?,
                    self.input_buffer_bf16(node.inputs[1])?,
                )
                .map_err(error);
        }
        self.weights
            .kernels
            .state
            .binary(
                self.scope,
                op,
                buffer(output)?,
                self.input_buffer(node.inputs[0])?,
                self.input_buffer(node.inputs[1])?,
            )
            .map_err(error)
    }

    fn record_scale(&self, node: &TensorNode, output: &SlotMemory) -> Result<()> {
        if output.dtype() == ActivationDtype::Bf16 {
            return self
                .weights
                .kernels
                .state
                .scale_bf16(
                    self.scope,
                    output.buffer_bf16().map_err(error)?,
                    self.input_buffer_bf16(node.inputs[0])?,
                    self.widened_input(node.inputs[1])?,
                )
                .map_err(error);
        }
        self.weights
            .kernels
            .state
            .scale(
                self.scope,
                buffer(output)?,
                self.input_buffer(node.inputs[0])?,
                self.input_buffer(node.inputs[1])?,
            )
            .map_err(error)
    }

    fn record_copy(&self, node: &TensorNode, output: &SlotMemory) -> Result<()> {
        if output.dtype() == ActivationDtype::Bf16 {
            return self
                .weights
                .kernels
                .state
                .copy_bf16(
                    self.scope,
                    output.buffer_bf16().map_err(error)?,
                    self.input_buffer_bf16(node.inputs[0])?,
                )
                .map_err(error);
        }
        self.weights
            .kernels
            .state
            .copy(
                self.scope,
                buffer(output)?,
                self.input_buffer(node.inputs[0])?,
            )
            .map_err(error)
    }

    fn record_split_columns(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        widths: &[usize],
        part: usize,
    ) -> Result<()> {
        let stride: usize = widths.iter().sum();
        let offset: usize = widths[..part].iter().sum();
        if output.dtype() == ActivationDtype::Bf16 {
            return self
                .weights
                .kernels
                .block_residual
                .split_columns_bf16(
                    self.scope,
                    output.buffer_bf16().map_err(error)?,
                    self.input_buffer_bf16(node.inputs[0])?,
                    stride,
                    offset,
                )
                .map_err(error);
        }
        self.weights
            .kernels
            .block_residual
            .split_columns(
                self.scope,
                buffer(output)?,
                self.input_buffer(node.inputs[0])?,
                stride,
                offset,
            )
            .map_err(error)
    }

    fn record_split(&self, node: &TensorNode, output: &SlotMemory, plan: &SplitPlan) -> Result<()> {
        if output.dtype() == ActivationDtype::Bf16 {
            return self
                .weights
                .kernels
                .state
                .split_bf16(
                    self.scope,
                    plan,
                    output.buffer_bf16().map_err(error)?,
                    self.input_buffer_bf16(node.inputs[0])?,
                )
                .map_err(error);
        }
        self.weights
            .kernels
            .state
            .split(
                self.scope,
                plan,
                buffer(output)?,
                self.input_buffer(node.inputs[0])?,
            )
            .map_err(error)
    }

    /// Width-1 and verification-width projection: per-lane input tensor.
    /// Prefill width 32 linear nodes never reach here; see `prefill_projection`.
    fn linear(&mut self, node: &TensorNode, output: &SlotMemory) -> Result<()> {
        if !self.weights.constants.contains_key(&node.inputs[0])
            && self.input_buffer_bf16(node.inputs[0]).is_ok()
        {
            return self.linear_bf16(node, output);
        }
        let input = self.weights.constants.get(&node.inputs[0]).map_or_else(
            || self.arena.activation(node.inputs[0]).map_err(error),
            |value| Ok(value.buffer()),
        )?;
        let weights = self
            .weights
            .projections
            .get(&node.inputs[1])
            .ok_or_else(|| error("missing projection"))?;
        let activation = self.weights.activation_quantization(node.inputs[1]);
        let shape = [1, output.len(), input.len()];
        if let Lowering::Quantized(quantized) =
            lower(Format::of(weights), activation, Mode::Single, shape)?
        {
            return nvfp4_gemm::record_certified(
                (&self.weights.kernels, self.scope),
                self.nvfp4,
                weights,
                quantized,
                input,
                RowMajor::new(buffer(output)?, 1, output.len())?,
                input.len(),
            );
        }
        #[cfg(test)]
        if self.mode == CaptureMode::Flat
            && small_gemm::precise_dense_enabled()
            && output.len() <= input.len().saturating_mul(GEMV_WIDE_OUTPUT_RATIO)
            && let Some(weight) = weights.dense()
        {
            return self
                .weights
                .kernels
                .projection
                .dense(
                    self.scope,
                    &DenseRowsPlan {
                        kernel: DenseKernel::Compensated,
                        rows: 1,
                        outputs: output.len(),
                        columns: input.len(),
                    },
                    buffer(output)?,
                    input,
                    buffer(weight)?,
                )
                .map_err(error);
        }
        weights.record(
            &self.weights.kernels,
            self.scope,
            buffer(output)?,
            input,
            input.len(),
            self.weights.tiling.get(&node.inputs[1]).copied().unwrap_or(
                LinearTiling::new(DEFAULT_TILE_ROWS, DEFAULT_TILE_COLUMNS).map_err(error)?,
            ),
        )?;
        Ok(())
    }

    fn linear_bf16(&mut self, node: &TensorNode, output: &SlotMemory) -> Result<()> {
        let input = self.input_buffer_bf16(node.inputs[0])?;
        let weights = self
            .weights
            .projections
            .get(&node.inputs[1])
            .ok_or_else(|| error("missing projection"))?;
        if let Some(w) = weights.dense() {
            #[cfg(test)]
            let kernel = if small_gemm::precise_dense_enabled() {
                DenseKernel::Compensated
            } else {
                DenseKernel::Native
            };
            #[cfg(not(test))]
            let kernel = DenseKernel::Native;
            let plan = DenseRowsPlan {
                kernel,
                rows: 1,
                outputs: output.len(),
                columns: input.len(),
            };
            if output.dtype() == ActivationDtype::Bf16 {
                return self
                    .weights
                    .kernels
                    .projection
                    .dense_bf16(
                        self.scope,
                        &plan,
                        output.buffer_bf16().map_err(error)?,
                        input,
                        buffer(w)?,
                    )
                    .map_err(error);
            }
            return self
                .weights
                .kernels
                .projection
                .dense_bf16_f32(self.scope, &plan, buffer(output)?, input, buffer(w)?)
                .map_err(error);
        }
        let input_len = input.len();
        let out_len = if output.dtype() == ActivationDtype::Bf16 {
            output.len()
        } else {
            0
        };
        let [widened, out_f32] = self.arena.bridge_slices([input_len, out_len])?;
        let flat = if out_len > 0 {
            out_f32
        } else {
            buffer(output)?
        };
        let input = self.input_buffer_bf16(node.inputs[0])?;
        self.weights
            .kernels
            .state
            .widen_bf16(self.scope, widened, input)
            .map_err(error)?;
        self.nvfp4.clear_quant_reuse();
        let activation = self.weights.activation_quantization(node.inputs[1]);
        if let Lowering::Quantized(quantized) = lower(
            Format::of(weights),
            activation,
            Mode::Single,
            [1, output.len(), input_len],
        )? {
            nvfp4_gemm::record_certified(
                (&self.weights.kernels, self.scope),
                self.nvfp4,
                weights,
                quantized,
                widened,
                RowMajor::new(flat, 1, output.len())?,
                input_len,
            )?;
        } else {
            weights.record(
                &self.weights.kernels,
                self.scope,
                flat,
                widened,
                input_len,
                self.weights.tiling.get(&node.inputs[1]).copied().unwrap_or(
                    LinearTiling::new(DEFAULT_TILE_ROWS, DEFAULT_TILE_COLUMNS).map_err(error)?,
                ),
            )?;
        }
        if out_len > 0 {
            self.weights
                .kernels
                .projection
                .narrow_bf16(self.scope, output.buffer_bf16().map_err(error)?, out_f32)
                .map_err(error)?;
        }
        Ok(())
    }

    fn embedding(&self, node: &TensorNode, output: &SlotMemory) -> Result<()> {
        let dimension = output.len();
        if self.weights.fusion.is_some() {
            self.fusion_input(node, dimension)?;
            let fusion = self
                .weights
                .fusion
                .as_ref()
                .ok_or_else(|| error("missing fusion weights"))?;
            let work = self
                .fusion
                .as_ref()
                .ok_or_else(|| error("missing fusion workspace"))?;
            fusion.projection.record(
                &self.weights.kernels,
                self.scope,
                buffer(output)?,
                work.normalized.operand(),
                2 * dimension,
                fusion.tiling,
            )?;
        } else {
            let weight = self
                .weights
                .embeddings
                .get(&node.inputs[0])
                .ok_or_else(|| error("missing device embedding"))?;
            let plan = EmbeddingPlan {
                dimension,
                external: true,
            };
            if output.dtype() == ActivationDtype::Bf16 {
                self.weights
                    .kernels
                    .projection
                    .embedding_bf16(
                        self.scope,
                        &plan,
                        output.buffer_bf16().map_err(error)?,
                        buffer(weight)?,
                        self.external,
                        self.metadata,
                    )
                    .map_err(error)?;
            } else {
                record_embedding(
                    self.scope,
                    &self.weights.kernels,
                    &plan,
                    (buffer(output)?, buffer(weight)?),
                    (self.external, self.metadata),
                )?;
            }
        }
        Ok(())
    }

    /// Original row embedding and fusion normalization into the fusion workspace, before its
    /// projection.
    pub(super) fn fusion_input(&self, node: &TensorNode, dimension: usize) -> Result<()> {
        let weight = self
            .weights
            .embeddings
            .get(&node.inputs[0])
            .ok_or_else(|| error("missing device embedding"))?;
        let fusion = self
            .weights
            .fusion
            .as_ref()
            .ok_or_else(|| error("missing fusion weights"))?;
        let work = self
            .fusion
            .as_ref()
            .ok_or_else(|| error("missing fusion workspace"))?;
        record_embedding(
            self.scope,
            &self.weights.kernels,
            &EmbeddingPlan {
                dimension,
                external: false,
            },
            (work.embedding.operand(), buffer(weight)?),
            (self.external, self.metadata),
        )?;
        record_fusion_norm(
            self.scope,
            &self.weights.kernels,
            fusion,
            dimension,
            (
                work.embedding.operand(),
                self.external,
                work.normalized.operand(),
            ),
        )
    }

    /// Fusion normalization alone into the fusion workspace, reading an already gathered
    /// embedding row. The arithmetic and reduction width are identical to `fusion_input`.
    pub(super) fn fusion_norm(&self, dimension: usize, embedding: Buffer<'_, f32>) -> Result<()> {
        let fusion = self
            .weights
            .fusion
            .as_ref()
            .ok_or_else(|| error("missing fusion weights"))?;
        let work = self
            .fusion
            .as_ref()
            .ok_or_else(|| error("missing fusion workspace"))?;
        record_fusion_norm(
            self.scope,
            &self.weights.kernels,
            fusion,
            dimension,
            (embedding, self.external, work.normalized.operand()),
        )
    }

    fn norm(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        dimension: usize,
        epsilon: f32,
        offset: f32,
        gated: bool,
    ) -> Result<()> {
        if dimension == 0 || !output.len().is_multiple_of(dimension) {
            return Err(error("norm dimensions"));
        }
        let heads = output.len() / dimension;
        let options = if gated {
            gated_norm_options(output.device(), dimension, heads, epsilon)
        } else {
            JitOptions::default()
        };
        #[cfg(test)]
        #[cfg(feature = "cuda-tile")]
        let options = gated_norm_discovery::model_options(dimension, gated, heads, options);
        // Physical funding must not change the automatic target's arithmetic.
        // Match the established full serving pool even when fewer slots fit.
        let normalization_heads = self.normalization_heads(heads)?;
        let layout = layout(dimension, normalization_heads);
        let plan = NormPlan {
            layout,
            rows: heads,
            dimension,
            gated,
            epsilon,
            offset,
            occupancy: options.occupancy_hint(),
        };
        if output.dtype() == ActivationDtype::Bf16 {
            let gate = if gated {
                self.input_buffer_bf16(node.inputs[1])?
            } else {
                self.input_buffer_bf16(node.inputs[0])?
            };
            self.weights
                .kernels
                .norm
                .norm_bf16(
                    self.scope,
                    &plan,
                    NormBf16Buffers {
                        out: output.buffer_bf16().map_err(error)?,
                        x: self.input_buffer_bf16(node.inputs[0])?,
                        weight: self.input_buffer(node.inputs[if gated { 2 } else { 1 }])?,
                        gate,
                    },
                )
                .map_err(error)?;
            return Ok(());
        }
        self.weights
            .kernels
            .norm
            .norm(
                self.scope,
                &plan,
                NormBuffers {
                    out: buffer(output)?,
                    x: self.input_buffer(node.inputs[0])?,
                    weight: self.input_buffer(node.inputs[if gated { 2 } else { 1 }])?,
                    gate: self.input_buffer(node.inputs[usize::from(gated)])?,
                },
            )
            .map_err(error)?;
        Ok(())
    }

    /// Kernel selection follows logical serving rows, independently of candidate padding.
    fn normalization_heads(&self, heads: usize) -> Result<usize> {
        let bf16_pool = self.weights.fusion.is_none() && self.weights.attention_profile.is_bf16();
        let reference_slots = match self.mode {
            CaptureMode::Verification { slots } => {
                if bf16_pool {
                    CB_DECODE_SLOTS
                } else {
                    slots
                }
            }
            CaptureMode::Pooled if bf16_pool => CB_DECODE_SLOTS,
            _ => return Ok(heads),
        };
        let rows = self.arena.lanes();
        if rows == 0 || !heads.is_multiple_of(rows) {
            return Err(error("pooled normalization geometry"));
        }
        Ok((heads / rows) * reference_slots)
    }
}

/// Resident capture records decoder programs; encoder operators run on an encoder path.
fn encoder_only() -> Error {
    Error::unsupported("encoder-only operator runs on a CUDA encoder path, not in resident capture")
}

/// Rows one lane's fusion writes: the gathered embedding and the normalized projection input.
pub(super) struct FusionWorkspace {
    pub embedding: Allocation<f32>,
    pub normalized: Allocation<f32>,
}

impl FusionWorkspace {
    /// Rows of `hidden` elements the normalized projection input takes.
    const NORMALIZED_ROWS: usize = 2;
    /// Rows of `hidden` elements one lane holds.
    pub(super) const ROWS: usize = 1 + Self::NORMALIZED_ROWS;

    pub(super) fn allocate(
        device: &CudaDevice,
        hidden: usize,
        enabled: bool,
    ) -> Result<Option<Self>> {
        let fusion = if enabled {
            Some(Self {
                embedding: device.runtime().zeros(hidden)?,
                normalized: device.runtime().zeros(Self::NORMALIZED_ROWS * hidden)?,
            })
        } else {
            None
        };
        Ok(fusion)
    }
}
