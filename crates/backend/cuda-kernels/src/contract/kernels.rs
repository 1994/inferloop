//! Operator-family traits implemented by each kernel source.

use super::attention::Attention;
use super::block_residual::BlockResidual;
use super::draft::Draft;
use super::encoder::Encoder;
use super::ple::PleOps;
use super::stream_residual::StreamResidualOps;
use super::vision::Vision;
use crate::contract::buffer::{Bf16, Buffer, FloatBuffer, Fp4Pair, Fp8, Width};
use crate::contract::grouped_int::{
    GROUPED_INT_TILE_ROWS, GroupedIntKind, GroupedIntPlan, GroupedIntWeight, TermForm,
};
use crate::contract::plan::{
    BinaryOp, DeltaKernel, DenseRowsPlan, DownPlan, EmbeddingBatchPlan, EmbeddingPlan, ExpertPlan,
    FUSED_THREE_OUTPUTS, FUSED_TWO_OUTPUTS, Fp4QuantPlan, Fp4ScalePlan, Fp8QuantPlan,
    FusionNormPlan, GemmPlan, GreedyPlan, LastRowsPlan, LinearRowsPlan, MediaFeatureRowsPlan,
    NormPlan, NormRopePlan, PoolGemvPlan, PromptPlan, QuantNormPlan, RopePlan, RoutePlan,
    RowNormPlan, RowsPlan, SamplePlan, SplitGemmPlan, SplitPlan, THREE_ROWS, UnaryOp,
};
use crate::contract::plan::{
    ConvKernel, DeltaStepPlan, PoolConvPlan, PoolDeltaPlan, RaggedConvPlan, RaggedDeltaPlan,
    RecurrentShape,
};
use crate::contract::recording::Recording;
use infer_core::Result;
use infer_ir::{GROUPED_INT_SPAN, GroupedIntFormat};

pub trait Projection: Send + Sync {
    /// Project `[rows, columns]` rows into `[rows, outputs]`, by the kernel the plan names.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, the plan's kernel does not take this weight's
    /// storage, or the launch is rejected.
    fn rows(
        &self,
        recording: &Recording<'_>,
        plan: &RowsPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: WeightRef<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, out, x, weight);
        Err(unsupported("Projection::rows"))
    }

    /// Project one flat row by the tiles of `plan`.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn row(
        &self,
        recording: &Recording<'_>,
        plan: &DownPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: WeightRef<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, out, x, weight);
        Err(unsupported("Projection::row"))
    }

    /// Project one flat row with grouped integer weights of any [`infer_ir::GroupedIntFormat`].
    /// # Errors
    /// Fails when a buffer disagrees with the plan or the format's layout, or the launch is
    /// rejected.
    fn grouped_int(
        &self,
        recording: &Recording<'_>,
        plan: &GroupedIntPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: GroupedIntWeight<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, out, x, weight);
        Err(unsupported("Projection::grouped_int"))
    }

    /// Whether this backend provides the SM80+ `dense-gemv` shared-input projection kernels.
    fn supports_dense_segments(&self) -> bool {
        false
    }

    /// Project one row `x` by every weight of `segments` in one launch; each segment's
    /// `[outputs, columns]` weight writes its own `[outputs]` output. With `x.norm`, every CTA
    /// first normalizes the row itself, so the norm needs no launch of its own.
    ///
    /// Returns `false` and records nothing when this device cannot load the kernel, an operand
    /// is not 16-byte aligned, or the coded segments disagree on their zero point; the caller then
    /// projects each segment alone.
    /// # Errors
    /// Fails when there are no segments or more than [`MAX_DENSE_SEGMENTS`], a coded weight that
    /// [`SegmentWeight::takes`] refuses, an extent that disagrees with `x`, or a rejected launch.
    fn dense_segments(
        &self,
        recording: &Recording<'_>,
        x: SegmentInput<'_>,
        segments: &[DenseSegment<'_>],
    ) -> Result<bool> {
        let _ = (recording, x, segments);
        Ok(false)
    }

    /// Project a `[rows, columns]` batch (`2 <= rows <= MAX_DENSE_SEGMENT_ROWS`) by up to
    /// [`MAX_DENSE_SEGMENTS`] weights, all BF16 or all [`SegmentWeight::Coded`], in one launch (or
    /// two when deterministic Split-K uses `scratch` on narrow output widths), reading each weight
    /// once across all rows.
    ///
    /// Returns `false` and records nothing when this device cannot load the kernel or an operand
    /// is not 16-byte aligned.
    /// # Errors
    /// Fails when `rows` is outside `2..=MAX_DENSE_SEGMENT_ROWS`, there are no segments or more
    /// than [`MAX_DENSE_SEGMENTS`], the weights are of another or a mixed storage, extents disagree, or the launch fails.
    fn dense_segments_rows(
        &self,
        recording: &Recording<'_>,
        rows: usize,
        x: Buffer<'_, f32>,
        segments: &[DenseSegment<'_>],
        scratch: Option<Buffer<'_, f32>>,
    ) -> Result<bool> {
        let _ = (recording, rows, x, segments, scratch);
        Ok(false)
    }

    /// The form this backend reads the terms of a `format` matrix in.
    fn term_form(&self, format: GroupedIntFormat) -> TermForm {
        let _ = format;
        TermForm::Values
    }

    /// Whether this backend provides [`Self::residual_projection`].
    fn supports_residual_projection(&self) -> bool {
        false
    }

    /// Project one row and update the residual in one launch, with the steps around the
    /// projection that `run` names.
    ///
    /// Returns `false` and records nothing when the device lacks the kernel, no kernel reads the
    /// weight's storage, or an operand is not 16-byte aligned.
    /// # Errors
    /// Fails when extents or element types disagree, or the launch fails.
    fn residual_projection(
        &self,
        recording: &Recording<'_>,
        run: &ResidualProjectionBuffers<'_>,
    ) -> Result<bool> {
        let _ = (recording, run);
        Ok(false)
    }

    /// Project a single BF16 input row across up to [`MAX_DENSE_SEGMENTS`] BF16 weights in one
    /// launch, writing each segment directly as BF16 or F32.
    ///
    /// Returns `false` and records nothing when the device lacks the kernel or an operand is not
    /// 16-byte aligned.
    /// # Errors
    /// Fails when there are no segments or more than [`MAX_DENSE_SEGMENTS`], an extent disagrees
    /// with `x`, or the launch fails.
    fn dense_segments_bf16(
        &self,
        recording: &Recording<'_>,
        x: SegmentBf16Input<'_>,
        segments: &[DenseBf16Segment<'_>],
    ) -> Result<bool> {
        let _ = (recording, x, segments);
        Ok(false)
    }

    /// Project a `[rows, columns]` BF16 batch (`2 <= rows <= MAX_DENSE_MMA_ROWS`) across up to
    /// [`MAX_DENSE_SEGMENTS`] BF16 weights in one launch (or two when Split-K uses `scratch`),
    /// writing each segment directly as BF16 or F32.
    ///
    /// Returns `false` and records nothing when the device lacks the kernel, an operand is not
    /// 16-byte aligned, or more than [`MAX_DENSE_SEGMENT_ROWS`] rows need a column count the
    /// tensor-core kernels cannot step through.
    /// # Errors
    /// Fails when `rows` is outside `2..=MAX_DENSE_MMA_ROWS`, there are no segments or more
    /// than [`MAX_DENSE_SEGMENTS`], extents disagree, or the launch fails.
    fn dense_segments_rows_bf16(
        &self,
        recording: &Recording<'_>,
        rows: usize,
        x: Buffer<'_, Bf16>,
        segments: &[DenseBf16Segment<'_>],
        scratch: Option<Buffer<'_, f32>>,
    ) -> Result<bool> {
        let _ = (recording, rows, x, segments, scratch);
        Ok(false)
    }

    /// Fused stream-residual `up` BF16 projection (`[streams * hidden, columns]`) followed by
    /// `stream_gate_mean` (`(1 / streams) * sum_s xn[s] * sigmoid(gate[s])`) over `1..=16` rows.
    ///
    /// Returns `false` when the device lacks the kernel or operands are not aligned / divisible.
    /// # Errors
    /// Fails when buffer extents disagree or the launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused projection + stream gate binds output, low-rank input, weight, streams and geometry"
    )]
    fn dense_hc_up_gate(
        &self,
        recording: &Recording<'_>,
        rows: usize,
        out: FloatBuffer<'_>,
        lo: FloatBuffer<'_>,
        weight: Buffer<'_, Bf16>,
        xn: FloatBuffer<'_>,
        streams: usize,
    ) -> Result<bool> {
        let _ = (recording, rows, out, lo, weight, xn, streams);
        Ok(false)
    }

    /// Copy flat `input` into row `row` of `out`, whose shape is `[rows, columns]`.
    /// # Errors
    /// Fails when the launch is rejected.
    fn pack_row(
        &self,
        recording: &Recording<'_>,
        shape: (usize, usize),
        out: Buffer<'_, f32>,
        input: Buffer<'_, f32>,
        row: usize,
    ) -> Result<()> {
        let _ = (recording, shape, out, input, row);
        Err(unsupported("Projection::pack_row"))
    }

    /// Copy row `row` of `input`, whose shape is `[rows, columns]`, into flat `out`.
    /// # Errors
    /// Fails when the launch is rejected.
    fn unpack_row(
        &self,
        recording: &Recording<'_>,
        shape: (usize, usize),
        out: Buffer<'_, f32>,
        input: Buffer<'_, f32>,
        row: usize,
    ) -> Result<()> {
        let _ = (recording, shape, out, input, row);
        Err(unsupported("Projection::unpack_row"))
    }

    /// [`Self::pack_row`] of exactly three rows in one launch.
    /// # Errors
    /// Fails when the launch is rejected.
    fn pack_three(
        &self,
        recording: &Recording<'_>,
        columns: usize,
        out: Buffer<'_, f32>,
        inputs: [Buffer<'_, f32>; THREE_ROWS],
    ) -> Result<()> {
        let _ = (recording, columns, out, inputs);
        Err(unsupported("Projection::pack_three"))
    }

    /// [`Self::unpack_row`] of exactly three rows in one launch.
    /// # Errors
    /// Fails when the launch is rejected.
    fn unpack_three(
        &self,
        recording: &Recording<'_>,
        columns: usize,
        outs: [Buffer<'_, f32>; THREE_ROWS],
        input: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, columns, outs, input);
        Err(unsupported("Projection::unpack_three"))
    }

    /// Narrow F32 `input` to the BF16 a vendor GEMM consumes, element for element.
    /// # Errors
    /// Fails when the lengths differ or are not a multiple of [`NARROW_GRANULE`](crate::contract::NARROW_GRANULE), or the launch
    /// is rejected.
    fn narrow_bf16(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, Bf16>,
        input: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, out, input);
        Err(unsupported("Projection::narrow_bf16"))
    }

    /// Scale `[rows, columns]` `out` in place by `row[r] * column[c]`, the per-token and
    /// per-channel factors a vendor FP8 GEMM leaves unapplied. Any `columns` is accepted;
    /// the ragged last column tile is masked.
    /// # Errors
    /// Fails when the factors do not match `out` or the launch is rejected.
    fn channel_scale(
        &self,
        recording: &Recording<'_>,
        columns: usize,
        out: Buffer<'_, f32>,
        row: Buffer<'_, f32>,
        column: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, columns, out, row, column);
        Err(unsupported("Projection::channel_scale"))
    }

    /// [`Self::channel_scale`] of `raw` into BF16 `out`, rounded once.
    /// # Errors
    /// Fails when the factors or `raw` do not match `out` or the launch is rejected.
    fn channel_scale_bf16(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, Bf16>,
        raw: Buffer<'_, f32>,
        row: Buffer<'_, f32>,
        column: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, out, raw, row, column);
        Err(unsupported("Projection::channel_scale_bf16"))
    }

    /// Whether this source records the launches a library FP4 projection needs beside it:
    /// [`Self::tile_fp4_scales`] and the BF16 `SwiGLU` quantizer.
    fn feeds_library_fp4(&self) -> bool {
        false
    }

    /// Copy FP4 block `scales` into `out` in cuBLASLt's tiled layout, zero past the last row.
    /// `out` holds [`Fp4ScalePlan::tiled_bytes`].
    /// # Errors
    /// Fails when the groups do not fill whole tiles, a buffer disagrees with the plan, or the
    /// launch is rejected.
    fn tile_fp4_scales(
        &self,
        recording: &Recording<'_>,
        plan: &Fp4ScalePlan,
        out: Buffer<'_, Fp8>,
        scales: Buffer<'_, Fp8>,
    ) -> Result<()> {
        let _ = (recording, plan, out, scales);
        Err(unsupported("Projection::tile_fp4_scales"))
    }

    /// BF16 projection by the kernel the plan names.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn dense(
        &self,
        recording: &Recording<'_>,
        plan: &DenseRowsPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        w: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, plan, out, x, w);
        Err(unsupported("Projection::dense"))
    }

    /// One token's embedding row, or the external input the plan allows.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn embedding(
        &self,
        recording: &Recording<'_>,
        plan: &EmbeddingPlan,
        out: Buffer<'_, f32>,
        weight: Buffer<'_, Bf16>,
        external: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
    ) -> Result<()> {
        let _ = (recording, plan, out, weight, external, metadata);
        Err(unsupported("Projection::embedding"))
    }

    /// BF16 embedding row with BF16 output; an external override is narrowed from F32.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn embedding_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &EmbeddingPlan,
        out: Buffer<'_, Bf16>,
        weight: Buffer<'_, Bf16>,
        external: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
    ) -> Result<()> {
        let _ = (recording, plan, out, weight, external, metadata);
        Err(unsupported("Projection::embedding_bf16"))
    }

    /// BF16 embedding batch rows with BF16 output; external overrides are narrowed from F32.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn embedding_batch_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &EmbeddingBatchPlan,
        out: Buffer<'_, Bf16>,
        weight: Buffer<'_, Bf16>,
        external: Option<Buffer<'_, f32>>,
        metadata: Buffer<'_, i32>,
    ) -> Result<()> {
        let _ = (recording, plan, out, weight, external, metadata);
        Err(unsupported("Projection::embedding_batch_bf16"))
    }

    /// Embedding rows of a whole metadata batch, taken from `external` where a row allows it.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn embedding_batch(
        &self,
        recording: &Recording<'_>,
        plan: &EmbeddingBatchPlan,
        out: Buffer<'_, f32>,
        weight: Buffer<'_, Bf16>,
        external: Option<Buffer<'_, f32>>,
        metadata: Buffer<'_, i32>,
    ) -> Result<()> {
        let _ = (recording, plan, out, weight, external, metadata);
        Err(unsupported("Projection::embedding_batch"))
    }

    /// Gather ragged embedding rows into F32 output using `[token_id, slot_id, position, role]`.
    ///
    /// Rows with a negative state position write zeros.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn embedding_ragged(
        &self,
        recording: &Recording<'_>,
        plan: &EmbeddingBatchPlan,
        out: Buffer<'_, f32>,
        weight: Buffer<'_, Bf16>,
        row_meta: Buffer<'_, i32>,
    ) -> Result<()> {
        let _ = (recording, plan, out, weight, row_meta);
        Err(unsupported("Projection::embedding_ragged"))
    }

    /// Gather ragged embedding rows into BF16 output using `[token_id, slot_id, position, role]`.
    ///
    /// Rows with a negative state position write zeros.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn embedding_ragged_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &EmbeddingBatchPlan,
        out: Buffer<'_, Bf16>,
        weight: Buffer<'_, Bf16>,
        row_meta: Buffer<'_, i32>,
    ) -> Result<()> {
        let _ = (recording, plan, out, weight, row_meta);
        Err(unsupported("Projection::embedding_ragged_bf16"))
    }

    /// Dense BF16×BF16 projection with BF16 output.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn dense_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &DenseRowsPlan,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        w: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, plan, out, x, w);
        Err(unsupported("Projection::dense_bf16"))
    }

    /// Dense BF16×BF16 projection with F32 output.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn dense_bf16_f32(
        &self,
        recording: &Recording<'_>,
        plan: &DenseRowsPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, Bf16>,
        w: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, plan, out, x, w);
        Err(unsupported("Projection::dense_bf16_f32"))
    }

    /// BF16 projection of a pool's rows over an explicit output and depth tile.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn linear_rows(
        &self,
        recording: &Recording<'_>,
        plan: &LinearRowsPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        w: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, plan, out, x, w);
        Err(unsupported("Projection::linear_rows"))
    }

    /// Two prompt BF16 projections of one input in one launch.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn dense_pair(
        &self,
        recording: &Recording<'_>,
        plan: &PromptPlan,
        outs: (Buffer<'_, f32>, Buffer<'_, f32>),
        x: Buffer<'_, f32>,
        weights: (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
    ) -> Result<()> {
        let _ = (recording, plan, outs, x, weights);
        Err(unsupported("Projection::dense_pair"))
    }

    /// Prompt FP8 projection of unquantized activations.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, the weight is not FP8, or the launch is
    /// rejected.
    fn prompt_fp8(
        &self,
        recording: &Recording<'_>,
        plan: &PromptPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: WeightRef<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, out, x, weight);
        Err(unsupported("Projection::prompt_fp8"))
    }

    /// Split-K FP4 prompt projection accumulating into `partial`, then reducing into `out`.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, the weight is not FP4, or the launch is
    /// rejected.
    fn prompt_fp4_split(
        &self,
        recording: &Recording<'_>,
        plan: &SplitGemmPlan,
        out: Buffer<'_, f32>,
        partial: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: WeightRef<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, out, partial, x, weight);
        Err(unsupported("Projection::prompt_fp4_split"))
    }

    /// Quantize `[rows, columns]` activations into FP4 codes and block scales.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn quantize_fp4(
        &self,
        recording: &Recording<'_>,
        plan: &Fp4QuantPlan,
        codes: Buffer<'_, Fp4Pair>,
        scales: Buffer<'_, Fp8>,
        input: Buffer<'_, f32>,
        scale: f32,
    ) -> Result<()> {
        let _ = (recording, plan, codes, scales, input, scale);
        Err(unsupported("Projection::quantize_fp4"))
    }

    /// [`Self::quantize_fp4`] of BF16 activations.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn quantize_fp4_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &Fp4QuantPlan,
        codes: Buffer<'_, Fp4Pair>,
        scales: Buffer<'_, Fp8>,
        input: Buffer<'_, Bf16>,
        scale: f32,
    ) -> Result<()> {
        let _ = (recording, plan, codes, scales, input, scale);
        Err(unsupported("Projection::quantize_fp4_bf16"))
    }

    /// [`Self::quantize_fp4`] of `silu(gate) * up`, row groups only.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn quantize_swiglu(
        &self,
        recording: &Recording<'_>,
        plan: &Fp4QuantPlan,
        codes: Buffer<'_, Fp4Pair>,
        scales: Buffer<'_, Fp8>,
        inputs: (Buffer<'_, f32>, Buffer<'_, f32>),
        scale: f32,
    ) -> Result<()> {
        let _ = (recording, plan, codes, scales, inputs, scale);
        Err(unsupported("Projection::quantize_swiglu"))
    }

    /// [`Self::quantize_swiglu`] of BF16 gate and up factors.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn quantize_swiglu_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &Fp4QuantPlan,
        codes: Buffer<'_, Fp4Pair>,
        scales: Buffer<'_, Fp8>,
        inputs: (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        scale: f32,
    ) -> Result<()> {
        let _ = (recording, plan, codes, scales, inputs, scale);
        Err(unsupported("Projection::quantize_swiglu_bf16"))
    }

    /// W4A4 GEMM over prepared activation codes.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, the weight is not FP4, or the launch is
    /// rejected.
    fn gemm_fp4(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        weight: WeightRef<'_>,
        inverse_scale: f32,
    ) -> Result<()> {
        let _ = (recording, plan, out, codes, weight, inverse_scale);
        Err(unsupported("Projection::gemm_fp4"))
    }

    /// Gate and up GEMMs of a gated MLP, writing `silu(gate) * up` straight into FP4 codes.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, a weight is not FP4, or the launch is
    /// rejected.
    fn gemm_swiglu(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        weights: (WeightRef<'_>, WeightRef<'_>),
        scales: (f32, f32, f32),
    ) -> Result<()> {
        let _ = (recording, plan, out, codes, weights, scales);
        Err(unsupported("Projection::gemm_swiglu"))
    }

    /// Quantize `[rows, columns]` activations into FP8 codes and scales.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn quantize_fp8(
        &self,
        recording: &Recording<'_>,
        plan: &Fp8QuantPlan,
        codes: Buffer<'_, Fp8>,
        scales: Buffer<'_, f32>,
        input: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, plan, codes, scales, input);
        Err(unsupported("Projection::quantize_fp8"))
    }

    /// Quantize BF16 activations into FP8 codes with one scale per row, which `scales` holds.
    /// # Errors
    /// Fails when a buffer disagrees with `[scales.len(), columns]`, or the launch is rejected.
    fn quantize_fp8_rows_bf16(
        &self,
        recording: &Recording<'_>,
        columns: usize,
        codes: Buffer<'_, Fp8>,
        scales: Buffer<'_, f32>,
        input: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, columns, codes, scales, input);
        Err(unsupported("Projection::quantize_fp8_rows_bf16"))
    }

    /// [`Self::quantize_fp8`] of `silu(gate) * up`, block-scaled only.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn quantize_swiglu_fp8(
        &self,
        recording: &Recording<'_>,
        plan: &Fp8QuantPlan,
        codes: Buffer<'_, Fp8>,
        scales: Buffer<'_, f32>,
        inputs: (Buffer<'_, f32>, Buffer<'_, f32>),
    ) -> Result<()> {
        let _ = (recording, plan, codes, scales, inputs);
        Err(unsupported("Projection::quantize_swiglu_fp8"))
    }

    /// Block-scaled [`Self::quantize_fp8`] reading BF16 activations directly.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn quantize_fp8_block_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &Fp8QuantPlan,
        codes: Buffer<'_, Fp8>,
        scales: Buffer<'_, f32>,
        input: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, plan, codes, scales, input);
        Err(unsupported("Projection::quantize_fp8_block_bf16"))
    }

    /// Block-scaled [`Self::quantize_swiglu_fp8`] reading BF16 gate/up activations directly.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn quantize_swiglu_fp8_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &Fp8QuantPlan,
        codes: Buffer<'_, Fp8>,
        scales: Buffer<'_, f32>,
        inputs: (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
    ) -> Result<()> {
        let _ = (recording, plan, codes, scales, inputs);
        Err(unsupported("Projection::quantize_swiglu_fp8_bf16"))
    }

    /// FP8 GEMM over prepared activation codes. Without `block`, `codes.1` holds one scale per row
    /// and the weight's scales one per output; with it, both hold one per `block` columns.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, the weight is not FP8, or the launch is
    /// rejected.
    fn gemm_fp8(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        codes: (Buffer<'_, Fp8>, Buffer<'_, f32>),
        weight: WeightRef<'_>,
        block: Option<usize>,
    ) -> Result<()> {
        let _ = (recording, plan, out, codes, weight, block);
        Err(unsupported("Projection::gemm_fp8"))
    }

    /// Tensor-core prompt GEMM over prepared FP8 codes. Same operand and scale layout as
    /// [`Self::gemm_fp8`], but both operands are decoded to BF16 and reduced with tensor cores;
    /// a block-scaled weight keeps one accumulator per scale block.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, the weight is not FP8, or the backend has no
    /// MMA prompt kernel.
    fn gemm_fp8_mma(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        codes: (Buffer<'_, Fp8>, Buffer<'_, f32>),
        weight: WeightRef<'_>,
        block: Option<usize>,
    ) -> Result<()> {
        let _ = (recording, plan, out, codes, weight, block);
        Err(unsupported("Projection::gemm_fp8_mma"))
    }

    /// Variant of [`Self::gemm_fp8_mma`] that skips M-tiles at or past GPU-resident
    /// `active_rows[1]` when supported.
    ///
    /// # Errors
    /// Fails when a buffer disagrees with the plan, the weight is not FP8, or the backend has no
    /// Variant of [`Self::gemm_fp8_mma`] that skips M-tiles at or past GPU-resident
    /// `active_rows[1]` when supported.
    ///
    /// # Errors
    /// Fails when a buffer disagrees with the plan, the weight is not FP8, or the backend has no
    /// MMA prompt kernel.
    fn gemm_fp8_mma_active(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        codes: (Buffer<'_, Fp8>, Buffer<'_, f32>),
        weight: WeightRef<'_>,
        (block, active_rows): (Option<usize>, Option<Buffer<'_, i32>>),
    ) -> Result<()> {
        let _ = active_rows;
        self.gemm_fp8_mma(recording, plan, out, codes, weight, block)
    }

    /// Register-direct small-batch (`2 <= rows <= 16`) block-128 FP8 MMA projection with optional
    /// deterministic last-block Split-K using `scratch` (trailing 2048 elements as counters).
    /// Returns `false` and records nothing when geometry or alignment does not qualify.
    ///
    /// # Errors
    /// Fails on mismatched buffer extents or rejected CUDA launches.
    fn gemm_fp8_blk128_rows(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        codes: (Buffer<'_, Fp8>, Buffer<'_, f32>),
        weight: WeightRef<'_>,
        scratch: Option<Buffer<'_, f32>>,
    ) -> Result<bool> {
        let _ = (recording, plan, out, codes, weight, scratch);
        Ok(false)
    }

    /// Two aligned block-128 FP8 MMA projections sharing `(codes, scales)` in one launch.
    ///
    /// # Errors
    /// Fails when any buffer disagrees with the plan, a weight is not `Fp8Block128`, or the
    /// backend does not implement fused-2 FP8 MMA dispatch.
    fn gemm_fp8_mma_fused2(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        outputs: [Buffer<'_, f32>; FUSED_TWO_OUTPUTS],
        codes: (Buffer<'_, Fp8>, Buffer<'_, f32>),
        weights: [WeightRef<'_>; FUSED_TWO_OUTPUTS],
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        let _ = (recording, plan, outputs, codes, weights, active_rows);
        Err(unsupported("Projection::gemm_fp8_mma_fused2"))
    }

    /// Three aligned block-128 FP8 MMA projections sharing `(codes, scales)` in one launch.
    ///
    /// # Errors
    /// Fails when any buffer disagrees with the plan, a weight is not `Fp8Block128`, or the
    /// backend does not implement fused-3 FP8 MMA dispatch.
    fn gemm_fp8_mma_fused3(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        outputs: [Buffer<'_, f32>; FUSED_THREE_OUTPUTS],
        codes: (Buffer<'_, Fp8>, Buffer<'_, f32>),
        weights: [WeightRef<'_>; FUSED_THREE_OUTPUTS],
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        let _ = (recording, plan, outputs, codes, weights, active_rows);
        Err(unsupported("Projection::gemm_fp8_mma_fused3"))
    }

    /// Tensor-core prompt GEMM over prepared FP4 codes. Same operands as
    /// [`Self::gemm_fp4`], with both operands decoded to BF16 and reduced on tensor cores.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, the weight is not FP4, or the backend has no
    /// MMA prompt kernel.
    fn gemm_fp4_mma(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        weight: WeightRef<'_>,
        inverse_scale: f32,
    ) -> Result<()> {
        let _ = (recording, plan, out, codes, weight, inverse_scale);
        Err(unsupported("Projection::gemm_fp4_mma"))
    }

    /// [`Self::gemm_fp4_mma`] skipping M-tiles past GPU-resident `active_rows[1]` when supported.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, the weight is not FP4, or the backend has no
    /// MMA prompt kernel.
    fn gemm_fp4_mma_active(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        weight: WeightRef<'_>,
        (inverse_scale, _active_rows): (f32, Option<Buffer<'_, i32>>),
    ) -> Result<()> {
        self.gemm_fp4_mma(recording, plan, out, codes, weight, inverse_scale)
    }

    /// Fused two-output NVFP4 MMA GEMM sharing one quantized activation buffer.
    /// # Errors
    /// Returns `Unsupported` off SM120+ or `Invalid` when geometry/alignment does not match.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused two-output NVFP4 MMA binds recording, plan, outputs, activations, weights, scales, and active_rows"
    )]
    fn gemm_fp4_mma_fused2(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        outputs: [Buffer<'_, f32>; FUSED_TWO_OUTPUTS],
        codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        weights: [WeightRef<'_>; FUSED_TWO_OUTPUTS],
        inverse_scales: [f32; FUSED_TWO_OUTPUTS],
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        let _ = (
            recording,
            plan,
            outputs,
            codes,
            weights,
            inverse_scales,
            active_rows,
        );
        Err(unsupported("Projection::gemm_fp4_mma_fused2"))
    }

    /// Fused three-output NVFP4 MMA GEMM sharing one quantized activation buffer.
    /// # Errors
    /// Returns `Unsupported` off SM120+ or `Invalid` when geometry/alignment does not match.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused three-output NVFP4 MMA binds recording, plan, outputs, activations, weights, scales, and active_rows"
    )]
    fn gemm_fp4_mma_fused3(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        outputs: [Buffer<'_, f32>; FUSED_THREE_OUTPUTS],
        codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        weights: [WeightRef<'_>; FUSED_THREE_OUTPUTS],
        inverse_scales: [f32; FUSED_THREE_OUTPUTS],
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        let _ = (
            recording,
            plan,
            outputs,
            codes,
            weights,
            inverse_scales,
            active_rows,
        );
        Err(unsupported("Projection::gemm_fp4_mma_fused3"))
    }

    /// Fused NVFP4 gate/up MMA projection with `SwiGLU` activation and NVFP4 output quantization.
    /// # Errors
    /// Returns `Unsupported` off SM120+ or `Invalid` when geometry or alignment does not match.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused NVFP4 MMA SwiGLU binds recording, plan, output codes/scales, input codes/scales, weights, scales, and active_rows"
    )]
    fn gemm_fp4_mma_swiglu(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        weights: (WeightRef<'_>, WeightRef<'_>),
        scales: (f32, f32, f32),
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        let _ = (recording, plan, out, codes, weights, scales, active_rows);
        Err(unsupported("Projection::gemm_fp4_mma_swiglu"))
    }

    /// Copy each lane's last active row into `out`.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn last_rows(
        &self,
        recording: &Recording<'_>,
        plan: &LastRowsPlan,
        out: Buffer<'_, f32>,
        rows: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
    ) -> Result<()> {
        let _ = (recording, plan, out, rows, metadata);
        Err(unsupported("Projection::last_rows"))
    }

    /// Select prompt last rows, widening BF16 rows into F32 outputs.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn last_rows_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &LastRowsPlan,
        out: Buffer<'_, f32>,
        rows: Buffer<'_, Bf16>,
        metadata: Buffer<'_, i32>,
    ) -> Result<()> {
        let _ = (recording, plan, out, rows, metadata);
        Err(unsupported("Projection::last_rows_bf16"))
    }

    /// Record one BF16 row-independent projection; no work completes before the graph runs.
    ///
    /// `out`, `x` and `w` are row-major with shapes `[rows, outputs]`, `[rows, columns]` and
    /// `[outputs, columns]`.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, the recording form does not belong to this
    /// implementation, or the launch is rejected.
    fn pool_gemv_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &PoolGemvPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        w: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, plan, out, x, w);
        Err(unsupported("Projection::pool_gemv_bf16"))
    }

    /// Quantize a BF16 `[vocab, columns]` output head into per-row offset-INT8 codes, scales,
    /// and exact Cauchy-Schwarz residual norms; returns `false` when unsupported.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn quantize_lm_head_int8(
        &self,
        recording: &Recording<'_>,
        index: LmHeadIndexBuffers<'_>,
    ) -> Result<bool> {
        let _ = (recording, index);
        Ok(false)
    }

    /// Exact BF16 greedy token selection over an INT8-indexed output head (`1..=8` rows),
    /// writing `[rows, 2]` `(token_id, invalid)` pairs directly without materializing logits.
    /// # Errors
    /// Fails when buffer extents disagree or a launch is rejected.
    fn exact_greedy_lm_head(
        &self,
        recording: &Recording<'_>,
        out_tokens: Buffer<'_, i32>,
        x: Buffer<'_, f32>,
        rows: usize,
        index: LmHeadIndexBuffers<'_>,
        scratch: LmHeadExactScratch<'_>,
    ) -> Result<bool> {
        let _ = (recording, out_tokens, x, rows, index, scratch);
        Ok(false)
    }

    /// Fused block-draft INT8 output-head projection and top-k candidate selection (`1..=8` rows,
    /// `1..=16` candidates) without materializing `[rows, vocab]` logits in device memory.
    /// # Errors
    /// Fails when buffer extents disagree or a launch is rejected.
    fn draft_lm_head_topk(
        &self,
        recording: &Recording<'_>,
        index: LmHeadIndexBuffers<'_>,
        buffers: LmHeadTopKBuffers<'_>,
    ) -> Result<bool> {
        let _ = (recording, index, buffers);
        Ok(false)
    }
}

/// Maximum Cauchy-Schwarz survivors buffered per batch row before exact BF16 verification falls
/// back to scanning the full vocabulary.
pub const LMHEAD_MAX_SURVIVORS: usize = 8192;
/// Maximum batch rows handled by the INT8-indexed exact `lm_head` and block-draft top-k kernels.
pub const LMHEAD_MAX_BATCH_ROWS: usize = 8;
/// Maximum candidate count `k` supported by fused block-draft INT8 `lm_head` top-k.
pub const LMHEAD_MAX_TOPK: usize = 16;
/// Block count of fused block-draft INT8 `lm_head` top-k partial reductions.
pub const LMHEAD_TOP_BLOCKS: usize = 512;

/// Device buffers of an INT8-indexed BF16 output head (`[vocab, columns]`).
#[derive(Clone, Copy, Debug)]
pub struct LmHeadIndexBuffers<'a> {
    pub codes: Buffer<'a, u8>,
    pub scales: Buffer<'a, f32>,
    pub res_norm: Buffer<'a, f32>,
    pub weight: Buffer<'a, Bf16>,
    pub vocab: usize,
    pub columns: usize,
}

/// Per-graph pruning scratch for exact BF16 greedy decoding via Cauchy-Schwarz bounds.
#[derive(Clone, Copy, Debug)]
pub struct LmHeadExactScratch<'a> {
    pub x_stats: Buffer<'a, f32>,
    pub max_lb_bits: Buffer<'a, u32>,
    pub surv_count: Buffer<'a, i32>,
    pub surv_ids: Buffer<'a, i32>,
    pub surv_ubs: Buffer<'a, f32>,
}

/// Operands of fused block-draft INT8 `lm_head` top-k candidate selection.
#[derive(Clone, Copy, Debug)]
pub struct LmHeadTopKBuffers<'a> {
    pub unary: Buffer<'a, f32>,
    pub candidates: Buffer<'a, i32>,
    pub x: Buffer<'a, f32>,
    pub x_stats: Buffer<'a, f32>,
    pub partial_values: Buffer<'a, f32>,
    pub partial_ids: Buffer<'a, i32>,
    pub rows: usize,
    pub top_k: usize,
}

/// Operands of one rotary launch.
#[derive(Clone, Copy, Debug)]
pub struct RopeBuffers<'a> {
    /// `[rows, head_dim]`.
    pub out: Buffer<'a, f32>,
    /// `[rows, head_dim]`, distinct from `out`.
    pub x: Buffer<'a, f32>,
    /// `[half]`.
    pub frequencies: Buffer<'a, f32>,
    /// `[half]`; present exactly when the plan's mode reads per-axis positions.
    pub axes: Option<Buffer<'a, i32>>,
    /// Position fields, one row per lane.
    pub metadata: Buffer<'a, i32>,
}

/// BF16 rotary operands; F32 frequencies and metadata.
#[derive(Clone, Copy, Debug)]
pub struct RopeBf16Buffers<'a> {
    /// `[rows, head_dim]`.
    pub out: Buffer<'a, Bf16>,
    /// `[rows, head_dim]`, distinct from `out`.
    pub x: Buffer<'a, Bf16>,
    /// `[half]`.
    pub frequencies: Buffer<'a, f32>,
    /// `[half]`; present exactly when the plan's mode reads per-axis positions.
    pub axes: Option<Buffer<'a, i32>>,
    /// Position fields, one row per lane.
    pub metadata: Buffer<'a, i32>,
}

/// Operands of one fused RMS normalization + rotary launch.
#[derive(Clone, Copy, Debug)]
pub struct NormRopeBuffers<'a> {
    /// `[rows, head_dim]`.
    pub out: Buffer<'a, f32>,
    /// `[rows, head_dim]`.
    pub x: Buffer<'a, f32>,
    /// `[head_dim]`.
    pub weight: Buffer<'a, f32>,
    /// `[half]`.
    pub frequencies: Buffer<'a, f32>,
    /// `[half]`; present exactly when the plan's mode reads per-axis positions.
    pub axes: Option<Buffer<'a, i32>>,
    /// Position fields, one row per lane.
    pub metadata: Buffer<'a, i32>,
}

/// BF16 norm-rope operands; F32 weights, frequencies, and metadata.
#[derive(Clone, Copy, Debug)]
pub struct NormRopeBf16Buffers<'a> {
    /// `[rows, head_dim]`.
    pub out: Buffer<'a, Bf16>,
    /// `[rows, head_dim]`.
    pub x: Buffer<'a, Bf16>,
    /// `[head_dim]`.
    pub weight: Buffer<'a, f32>,
    /// `[half]`.
    pub frequencies: Buffer<'a, f32>,
    /// `[half]`; present exactly when the plan's mode reads per-axis positions.
    pub axes: Option<Buffer<'a, i32>>,
    /// Position fields, one row per lane.
    pub metadata: Buffer<'a, i32>,
}

/// Rotary position kernels.
pub trait Rope: Send + Sync {
    /// BF16 fused norm and rotary, with F32 weights/frequencies and internal arithmetic.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn norm_rope_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &NormRopePlan,
        buffers: NormRopeBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Rope::norm_rope_bf16"))
    }

    /// Record one rotary launch; no work completes before the graph runs.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, the recording form does not belong to this
    /// implementation, or the launch is rejected.
    fn rope(
        &self,
        recording: &Recording<'_>,
        plan: &RopePlan,
        buffers: RopeBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Rope::rope"))
    }

    /// BF16 rotary with F32 frequencies and internal sine/cosine math.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn rope_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &RopePlan,
        buffers: RopeBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Rope::rope_bf16"))
    }

    /// Record one fused per-head RMS normalization + rotary launch; no work completes before the
    /// graph runs.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, the recording form does not belong to this
    /// implementation, or the launch is rejected.
    fn norm_rope(
        &self,
        recording: &Recording<'_>,
        plan: &NormRopePlan,
        buffers: NormRopeBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Rope::norm_rope"))
    }
}

/// Operands of one normalization launch.
#[derive(Clone, Copy, Debug)]
pub struct NormBuffers<'a> {
    /// `[rows, dimension]`.
    pub out: Buffer<'a, f32>,
    /// `[rows, dimension]`, distinct from `out`.
    pub x: Buffer<'a, f32>,
    /// `[dimension]`.
    pub weight: Buffer<'a, f32>,
    /// `[rows, dimension]`; read only when the plan is gated.
    pub gate: Buffer<'a, f32>,
}

/// Operands of one BF16 normalization; the affine weight stays F32.
#[derive(Clone, Copy, Debug)]
pub struct NormBf16Buffers<'a> {
    /// `[rows, dimension]`.
    pub out: Buffer<'a, Bf16>,
    /// `[rows, dimension]`, distinct from `out`.
    pub x: Buffer<'a, Bf16>,
    /// `[dimension]`.
    pub weight: Buffer<'a, f32>,
    /// `[rows, dimension]`; read only when the plan is gated.
    pub gate: Buffer<'a, Bf16>,
}

/// Operands of one draft fusion normalization.
#[derive(Clone, Copy, Debug)]
pub struct FusionNormBuffers<'a> {
    /// `[2 * lanes, dimension]`.
    pub out: Buffer<'a, f32>,
    pub embedding: Buffer<'a, f32>,
    pub hidden: Buffer<'a, f32>,
    /// `[2, dimension]`.
    pub norms: Buffer<'a, f32>,
}

/// Operands of a normalization that records each row's largest magnitude.
#[derive(Clone, Copy, Debug)]
pub struct NormMaximumBuffers<'a> {
    /// `[rows, dimension]`.
    pub out: Buffer<'a, f32>,
    /// `[rows, 1]`.
    pub maximum: Buffer<'a, f32>,
    /// `[rows, dimension]`.
    pub x: Buffer<'a, f32>,
    /// `[dimension]`.
    pub weight: Buffer<'a, f32>,
}

/// Operands of a normalization (optionally fused with residual add) that quantizes to per-row FP8.
#[derive(Clone, Copy, Debug)]
pub struct NormFp8RowBuffers<'a> {
    /// `[rows, dimension]` normalized output (only written when `write_dense` is true).
    pub out: Buffer<'a, f32>,
    /// `[rows, dimension]` quantized E4M3 codes.
    pub codes: Buffer<'a, Fp8>,
    /// `[rows]` per-row FP8 scales.
    pub scales: Buffer<'a, f32>,
    /// `[rows, dimension]` primary input (left operand of residual add when fused).
    pub x: Buffer<'a, f32>,
    /// `[dimension]` normalization weight.
    pub weight: Buffer<'a, f32>,
    /// Optional `(residual_rhs, residual_out)` pair when folding a residual add before normalization.
    pub residual: Option<(Buffer<'a, f32>, Buffer<'a, f32>)>,
}

/// Operands of a normalization (optionally fused with residual add) that also quantizes to FP4.
#[derive(Clone, Copy, Debug)]
pub struct NormFp4Buffers<'a> {
    /// `[rows, dimension]` normalized output (only written when `write_dense` is true).
    pub out: Buffer<'a, f32>,
    /// `[rows, dimension / 2]` code pairs.
    pub codes: Buffer<'a, Fp4Pair>,
    /// `[rows, dimension / group]`.
    pub scales: Buffer<'a, Fp8>,
    /// `[rows, dimension]` primary input (left operand of residual add when fused).
    pub x: Buffer<'a, f32>,
    /// `[dimension]`.
    pub weight: Buffer<'a, f32>,
    /// Optional `(residual_rhs, residual_out)` pair when folding a residual add before normalization.
    pub residual: Option<(Buffer<'a, f32>, Buffer<'a, f32>)>,
}

/// Operands of a normalization (optionally fused with residual add) that quantizes to block-128 FP8.
#[derive(Clone, Copy, Debug)]
pub struct NormFp8BlockBuffers<'a> {
    /// `[rows, dimension]` optional normalized F32 output when downstream consumers still read it.
    pub out: Buffer<'a, f32>,
    /// `[rows, dimension]` quantized E4M3 codes.
    pub codes: Buffer<'a, Fp8>,
    /// `[rows, dimension / 128]` (or transposed `[dimension / 128, rows]`) block scales.
    pub scales: Buffer<'a, f32>,
    /// `[rows, dimension]` primary input (left operand of residual add when fused).
    pub x: Buffer<'a, f32>,
    /// `[dimension]` normalization weight.
    pub weight: Buffer<'a, f32>,
    /// Optional `(residual_rhs, residual_out)` pair when folding a residual add before normalization.
    pub residual: Option<(Buffer<'a, f32>, Buffer<'a, f32>)>,
}

/// Normalization kernels. Every method records and never waits.
pub trait Norm: Send + Sync {
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn norm(
        &self,
        recording: &Recording<'_>,
        plan: &NormPlan,
        buffers: NormBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Norm::norm"))
    }

    /// BF16 norm with F32 affine weight and accumulation, returning BF16.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn norm_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &NormPlan,
        buffers: NormBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Norm::norm_bf16"))
    }

    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn fusion(
        &self,
        recording: &Recording<'_>,
        plan: &FusionNormPlan,
        buffers: FusionNormBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Norm::fusion"))
    }

    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn maximum(
        &self,
        recording: &Recording<'_>,
        plan: &QuantNormPlan,
        buffers: NormMaximumBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Norm::maximum"))
    }

    /// Whether this norm provider implements fused per-row FP8 quantization (`Self::fp8_row`).
    fn supports_fp8_row(&self) -> bool {
        false
    }

    /// Normalize `x` (optionally updating `residual_out = x + residual` first) and quantize
    /// to per-row FP8 codes and scales; when `write_dense` is false, `buffers.out` is not written.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn fp8_row(
        &self,
        recording: &Recording<'_>,
        plan: &QuantNormPlan,
        write_dense: bool,
        buffers: NormFp8RowBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, write_dense, buffers);
        Err(unsupported("Norm::fp8_row"))
    }

    /// Normalize `x` (optionally updating `residual_out = x + residual` first) and quantize
    /// to NVFP4 codes and scales. `input_global` is the activation's global FP4 scale; when
    /// `write_dense` is false, `buffers.out` is not written.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn fp4(
        &self,
        recording: &Recording<'_>,
        plan: &QuantNormPlan,
        (input_global, write_dense): (f32, bool),
        buffers: NormFp4Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, input_global, write_dense, buffers);
        Err(unsupported("Norm::fp4"))
    }

    /// Normalize `x` (optionally updating `residual_out = x + residual` first) and quantize
    /// to 128-element block FP8 codes and scales (`transposed` selects `[blocks, rows]` scales).
    /// # Errors
    /// Fails when a buffer disagrees with the plan, `dimension` is not a multiple of 128, or the
    /// launch is rejected.
    fn fp8_block(
        &self,
        recording: &Recording<'_>,
        plan: &QuantNormPlan,
        (transposed, write_dense): (bool, bool),
        buffers: NormFp8BlockBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, transposed, write_dense, buffers);
        Err(unsupported("Norm::fp8_block"))
    }
}

/// Most weights one [`Projection::dense_segments`] launch reads.
pub const MAX_DENSE_SEGMENTS: usize = 8;
/// Most input rows one [`Projection::dense_segments_rows`] launch projects together.
pub const MAX_DENSE_SEGMENT_ROWS: usize = 16;
/// Most rows a BF16-input dense projection records on the multi-row tensor-core path: pooled
/// verification stacks every slot's candidate lanes, and the weights stream once for all rows.
pub const MAX_DENSE_MMA_ROWS: usize = 64;

/// Output buffer for one segment of a native BF16-input shared projection.
#[derive(Clone, Copy, Debug)]
pub enum DenseBf16Out<'a> {
    /// BF16 output rows.
    Bf16(Buffer<'a, Bf16>),
    /// F32 output rows (for example logits).
    F32(Buffer<'a, f32>),
}

impl DenseBf16Out<'_> {
    /// Element count of this output buffer.
    #[must_use]
    pub const fn len(&self) -> usize {
        match *self {
            Self::Bf16(buf) => buf.len(),
            Self::F32(buf) => buf.len(),
        }
    }

    /// Whether this output buffer has zero elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Device address of this output buffer.
    #[must_use]
    pub const fn address(&self) -> u64 {
        match *self {
            Self::Bf16(buf) => buf.address(),
            Self::F32(buf) => buf.address(),
        }
    }

    /// Whether this output buffer stores F32 elements.
    #[must_use]
    pub const fn is_f32(&self) -> bool {
        matches!(self, Self::F32(_))
    }

    /// Retain this output buffer in `recording`.
    pub fn retain(&self, recording: &Recording<'_>) {
        match *self {
            Self::Bf16(buf) => recording.retain(buf),
            Self::F32(buf) => recording.retain(buf),
        }
    }
}

/// One BF16 weight of a native BF16-input shared projection and the output it writes.
#[derive(Clone, Copy, Debug)]
pub struct DenseBf16Segment<'a> {
    /// `[outputs, columns]` BF16 weight.
    pub weight: Buffer<'a, Bf16>,
    /// `[outputs]` (single-row) or `[rows, outputs]` (multi-row) output.
    pub out: DenseBf16Out<'a>,
}

/// The BF16 input row of a shared-input projection.
#[derive(Clone, Copy, Debug)]
pub struct SegmentBf16Input<'a> {
    /// The BF16 input row.
    pub first: Buffer<'a, Bf16>,
    /// How the kernel normalizes the row before projecting it, when it does.
    pub norm: Option<InputNorm<'a>>,
}

impl<'a> SegmentBf16Input<'a> {
    /// The BF16 row `x` as it is.
    #[must_use]
    pub const fn raw(x: Buffer<'a, Bf16>) -> Self {
        Self {
            first: x,
            norm: None,
        }
    }
}

/// One weight of a shared-input projection and the output it writes.
#[derive(Clone, Copy, Debug)]
pub struct DenseSegment<'a> {
    /// `[outputs, columns]` weight.
    pub weight: SegmentWeight<'a>,
    /// `[outputs]` output.
    pub out: Buffer<'a, f32>,
}

/// The input row of a shared-input projection.
#[derive(Clone, Copy, Debug)]
pub struct SegmentInput<'a> {
    /// The row.
    pub first: Buffer<'a, f32>,
    /// How the kernel normalizes the row before projecting it, when it does.
    pub norm: Option<InputNorm<'a>>,
}

impl<'a> SegmentInput<'a> {
    /// The row `x` as it is.
    #[must_use]
    pub const fn raw(x: Buffer<'a, f32>) -> Self {
        Self {
            first: x,
            norm: None,
        }
    }
}

/// Operands of one row's `out = residual + block + sigmoid(scale) * W * (silu(gate) * value)`,
/// where a missing `gate` projects `value` and a missing `shared` adds `W * ..` alone.
///
/// Every block of the launch reads `value`, `gate` and `scale`, so `out` must not share storage
/// with them; it may with `residual` and `block`.
#[derive(Clone, Copy, Debug)]
pub struct ResidualProjectionBuffers<'a> {
    pub value: FloatBuffer<'a>,
    pub gate: Option<FloatBuffer<'a>>,
    pub weight: SegmentWeight<'a>,
    /// `(block, scale)`.
    pub shared: Option<(FloatBuffer<'a>, FloatBuffer<'a>)>,
    pub residual: FloatBuffer<'a>,
    pub out: FloatBuffer<'a>,
}

/// The RMS norm a shared-input projection applies to its input row:
/// `x / sqrt(mean(x^2) + epsilon) * (weight + offset)`.
#[derive(Clone, Copy, Debug)]
pub struct InputNorm<'a> {
    pub epsilon: f32,
    /// `weight` (one value per column) and `offset`.
    pub scale: (Buffer<'a, f32>, f32),
}

/// The storage of one [`DenseSegment`] weight.
#[derive(Clone, Copy, Debug)]
pub enum SegmentWeight<'a> {
    /// BF16 values.
    Bf16(Buffer<'a, Bf16>),
    /// Grouped integer codes that [`Self::takes`] accepts.
    Coded(GroupedIntWeight<'a>),
    /// Block-scaled FP8 E4M3 weights (`block == 128` columns per scale).
    Fp8Block {
        weight: Buffer<'a, Fp8>,
        scales: Buffer<'a, f32>,
        block: usize,
    },
    /// Per-channel-scaled FP8 E4M3 weights.
    Fp8Channel {
        weight: Buffer<'a, Fp8>,
        scales: Buffer<'a, f32>,
    },
}

impl SegmentWeight<'_> {
    /// Whether a shared-input launch reads a grouped-int `[outputs, columns]` matrix of `format`:
    /// a compiled kind in whole tiles and spans.
    #[must_use]
    pub const fn takes(format: GroupedIntFormat, outputs: usize, columns: usize) -> bool {
        GroupedIntKind::of(format, TermForm::Values).is_some()
            && outputs.is_multiple_of(GROUPED_INT_TILE_ROWS)
            && columns.is_multiple_of(GROUPED_INT_SPAN)
    }
}

/// A projection's weight, in the storage its checkpoint uses.
#[derive(Clone, Copy, Debug)]
pub enum WeightRef<'a> {
    /// `[outputs, columns]`.
    Dense(Buffer<'a, Bf16>),
    /// `[outputs, columns]` and per-channel or row-expanded block scales.
    Fp8 {
        weight: Buffer<'a, Fp8>,
        scales: Buffer<'a, f32>,
    },
    /// `[outputs, columns]` and compact K-major `[ceil(outputs/128), scale_stride]` block scales
    /// (with `128×128` uniform tiles and `scale_stride >= columns / 128`).
    Fp8Block128 {
        weight: Buffer<'a, Fp8>,
        scales: Buffer<'a, f32>,
        scale_stride: usize,
    },
    /// `[outputs, columns / 2]` code pairs, block scales and the inverse global scale.
    Fp4 {
        weight: Buffer<'a, Fp4Pair>,
        scales: Buffer<'a, Fp8>,
        inverse_global: f32,
    },
    /// Grouped integer codes with precomputed per-group factors (and biases).
    GroupedInt(GroupedIntWeight<'a>),
}

/// Operands of an activation product: `out = silu(gate) * up`.
#[derive(Clone, Copy, Debug)]
pub struct ProductBuffers<'a> {
    pub out: Buffer<'a, f32>,
    pub gate: Buffer<'a, f32>,
    pub up: Buffer<'a, f32>,
}

/// BF16 MLP product operands.
#[derive(Clone, Copy, Debug)]
pub struct ProductBf16Buffers<'a> {
    pub out: Buffer<'a, Bf16>,
    pub gate: Buffer<'a, Bf16>,
    pub up: Buffer<'a, Bf16>,
}

/// Fused MLP kernels. Every method records and never waits.
pub trait Mlp: Send + Sync {
    /// Normalize one flat row.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn row_norm(
        &self,
        recording: &Recording<'_>,
        plan: &RowNormPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, plan, out, x, weight);
        Err(unsupported("Mlp::row_norm"))
    }

    /// # Errors
    /// Fails when the launch is rejected.
    fn product(&self, recording: &Recording<'_>, buffers: ProductBuffers<'_>) -> Result<()> {
        let _ = (recording, buffers);
        Err(unsupported("Mlp::product"))
    }

    /// BF16 SiLU(gate) * up, computed in F32 and rounded to BF16.
    /// # Errors
    /// Fails when buffers disagree or the launch is rejected.
    fn product_bf16(
        &self,
        recording: &Recording<'_>,
        buffers: ProductBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, buffers);
        Err(unsupported("Mlp::product_bf16"))
    }

    /// `out = down + x`.
    /// # Errors
    /// Fails when the launch is rejected.
    fn residual(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        down: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, out, down, x);
        Err(unsupported("Mlp::residual"))
    }

    /// [`Self::product`] that signals [`Self::down_after_product`] as rows become ready.
    /// # Errors
    /// Fails when the launch is rejected.
    fn signalling_product(
        &self,
        recording: &Recording<'_>,
        buffers: ProductBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, buffers);
        Err(unsupported("Mlp::signalling_product"))
    }

    /// A down projection that starts before its input is complete, waiting on the producer.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn down_after_product(
        &self,
        recording: &Recording<'_>,
        plan: &DownPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: WeightRef<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, out, x, weight);
        Err(unsupported("Mlp::down_after_product"))
    }
}

/// Element-wise and slicing kernels on activations. Every method records and never waits.
pub trait State: Send + Sync {
    /// # Errors
    /// Fails when the launch is rejected.
    fn unary(
        &self,
        recording: &Recording<'_>,
        op: UnaryOp,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, op, out, x);
        Err(unsupported("State::unary"))
    }

    /// # Errors
    /// Fails when the launch is rejected.
    fn binary(
        &self,
        recording: &Recording<'_>,
        op: BinaryOp,
        out: Buffer<'_, f32>,
        a: Buffer<'_, f32>,
        b: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, op, out, a, b);
        Err(unsupported("State::binary"))
    }

    /// BF16 unary activation, computed in F32 and rounded back to BF16.
    /// # Errors
    /// Fails when the launch is rejected.
    fn unary_bf16(
        &self,
        recording: &Recording<'_>,
        op: UnaryOp,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, op, out, x);
        Err(unsupported("State::unary_bf16"))
    }

    /// BF16 binary elementwise op, computed in F32 and rounded back to BF16.
    /// # Errors
    /// Fails when the launch is rejected.
    fn binary_bf16(
        &self,
        recording: &Recording<'_>,
        op: BinaryOp,
        out: Buffer<'_, Bf16>,
        a: Buffer<'_, Bf16>,
        b: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, op, out, a, b);
        Err(unsupported("State::binary_bf16"))
    }

    /// Widen a BF16 buffer into F32 element for element for readout.
    /// # Errors
    /// Fails when the buffers differ in length, or the launch is rejected.
    fn widen_bf16(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, out, x);
        Err(unsupported("State::widen_bf16"))
    }

    /// BF16 copy.
    /// # Errors
    /// Fails when the buffers differ in length, or the launch is rejected.
    fn copy_bf16(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, out, x);
        Err(unsupported("State::copy_bf16"))
    }

    /// BF16 scale by F32 scalars, each covering `out.len() / scalar.len()` contiguous elements:
    /// one scalar scales the whole buffer, one per row scales a pooled activation row by row.
    /// # Errors
    /// Fails when the buffers differ in length, the scalars are empty or do not divide the
    /// buffer, or the launch is rejected.
    fn scale_bf16(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        scalar: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, out, x, scalar);
        Err(unsupported("State::scale_bf16"))
    }

    /// BF16 tiled split.
    /// # Errors
    /// Fails when the split plan is invalid, the buffers disagree with it, or the launch is
    /// rejected.
    fn split_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &SplitPlan,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, plan, out, x);
        Err(unsupported("State::split_bf16"))
    }

    /// `out = x`.
    /// # Errors
    /// Fails when the buffers differ in length, or the launch is rejected.
    fn copy(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, out, x);
        Err(unsupported("State::copy"))
    }

    /// Per row, `out = a + feature` where the row's metadata marks media and `out = a`
    /// elsewhere; all three are `[rows, dimension]`.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn media_feature_rows(
        &self,
        recording: &Recording<'_>,
        plan: &MediaFeatureRowsPlan,
        out: Buffer<'_, f32>,
        a: Buffer<'_, f32>,
        (feature, metadata): (Buffer<'_, f32>, Buffer<'_, i32>),
    ) -> Result<()> {
        let _ = (recording, plan, out, a, feature, metadata);
        Err(unsupported("State::media_feature_rows"))
    }

    /// BF16 variant of [`Self::media_feature_rows`]; reads F32 `feature`, writes BF16 `out`.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn media_feature_rows_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &MediaFeatureRowsPlan,
        out: Buffer<'_, Bf16>,
        a: Buffer<'_, Bf16>,
        (feature, metadata): (Buffer<'_, f32>, Buffer<'_, i32>),
    ) -> Result<()> {
        let _ = (recording, plan, out, a, feature, metadata);
        Err(unsupported("State::media_feature_rows_bf16"))
    }

    /// `out = x * scalar`, each scalar covering `out.len() / scalar.len()` contiguous elements
    /// as for [`Self::scale_bf16`].
    /// # Errors
    /// Fails when the buffers differ in length, the scalars are empty or do not divide the
    /// buffer, or the launch is rejected.
    fn scale(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        scalar: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, out, x, scalar);
        Err(unsupported("State::scale"))
    }

    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn split(
        &self,
        recording: &Recording<'_>,
        plan: &SplitPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, plan, out, x);
        Err(unsupported("State::split"))
    }

    /// Zero every byte of `out`, a partial tile included.
    /// # Errors
    /// Fails when the clear is rejected.
    fn clear(&self, recording: &Recording<'_>, out: Buffer<'_, f32>) -> Result<()> {
        let _ = (recording, out);
        Err(unsupported("State::clear"))
    }
}

/// An expert bank's weight, in the storage its checkpoint uses.
#[derive(Clone, Copy, Debug)]
pub enum ExpertWeight<'a> {
    /// `[experts, rows, input]`.
    Dense(Buffer<'a, Bf16>),
    /// `[experts, rows, input]` with one scale per row.
    Fp8Channel {
        weight: Buffer<'a, Fp8>,
        scales: Buffer<'a, f32>,
        quantized_inputs: bool,
    },
    /// `[experts, rows, input]` with one scale per `block_columns` of a row.
    Fp8Block {
        weight: Buffer<'a, Fp8>,
        scales: Buffer<'a, f32>,
        block_columns: usize,
        quantized_inputs: bool,
    },
    /// NVFP4: `[experts, rows, input / 2]` E2M1 code pairs (even column in the low nibble),
    /// `[experts, rows, input / 16]` E4M3 scale bytes and one F32 factor per expert. `inputs`
    /// says whether kernels may quantize activations to NVFP4.
    Nvfp4 {
        codes: Buffer<'a, u8>,
        scales: Buffer<'a, u8>,
        factors: Buffer<'a, f32>,
        inputs: Nvfp4Inputs,
    },
    /// Weight-only MXFP8: `[experts, rows, input]` E4M3 bytes and `[experts, rows, input / 32]`
    /// UE8M0 exponents.
    Mxfp8 {
        weight: Buffer<'a, u8>,
        scales: Buffer<'a, u8>,
    },
    /// GGML `Q8_0` rows: per 32 columns an F16 scale then 32 int8 values, `[experts, rows]` rows.
    Q8_0 { blocks: Buffer<'a, u8> },
    /// GGML grouped-int rows stored in their raw container block layout (`Q4_K`, `Q5_K`, `Q6_K`,
    /// `IQ4_NL`, `IQ4_XS`, `Q8_0`).
    GroupedInt {
        blocks: Buffer<'a, u8>,
        format: GroupedIntFormat,
    },
}

/// The activations an NVFP4 expert bank's checkpoint was calibrated against.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Nvfp4Inputs {
    /// Float activations (weight-only NVFP4): kernels multiply BF16 inputs.
    Float,
    /// NVFP4 activations (W4A4): kernels may quantize inputs to NVFP4 with a dynamic per-row
    /// scale and multiply on FP4 tensor cores.
    Nvfp4,
}

/// Outcome of recording a fused expert `SwiGLU` launch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExpertSwigluRecorded {
    /// The kernel source does not support fusing these weights or batch size.
    Unsupported,
    /// Recorded without writing compacted routes into `scratch`.
    Standard,
    /// Recorded using the grouped path after compacting routes into the front of `scratch`.
    GroupedCompacted,
}

/// Whether a grouped `MoE` down-combine launch compacts `routes` into `scratch` or reuses
/// compacted metadata written there by the immediately preceding `SwiGLU` launch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RouteCompaction {
    /// Compact `routes` into the front of `scratch` before launching the grouped kernel.
    Compact,
    /// Reuse the compacted route table already stored at the front of `scratch`.
    ReuseScratch,
}

/// Device memory a fused routed down-projection plus combine may stage through.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertStaging<'a> {
    /// Route metadata at the front and, for narrow batches, staged per-pair outputs after it.
    pub scratch: Option<Buffer<'a, f32>>,
    /// `[tokens * active, rows]` per-pair outputs for batches too wide to stage in `scratch`.
    pub pairs: Option<Buffer<'a, f32>>,
}

/// Mixture-of-experts kernels. Every method records and never waits.
pub trait Moe: Send + Sync {
    /// # Errors
    /// Fails when the launch is rejected.
    fn route(
        &self,
        recording: &Recording<'_>,
        plan: &RoutePlan,
        out: Buffer<'_, f32>,
        scores: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, plan, out, scores);
        Err(unsupported("Moe::route"))
    }

    /// Whether the fused expert launches also take raw GGML banks at batches that sort their
    /// routes.
    fn supports_raw_expert_tiles(&self) -> bool {
        false
    }

    /// Whether this backend provides the SM80+ packed-expert `MoE` kernels (`route_and_compact`,
    /// `experts_swiglu`, `experts_down_combine`).
    fn supports_packed_moe(&self) -> bool {
        false
    }

    /// Fused softmax + top-k expert routing and unique-expert compaction into the front of
    /// `scratch`; returns `false` when the kernel source or batch geometry does not support it.
    /// # Errors
    /// Fails when buffer extents disagree with the plan, or the launch is rejected.
    fn route_and_compact(
        &self,
        recording: &Recording<'_>,
        plan: &RoutePlan,
        out: Buffer<'_, f32>,
        scores: Buffer<'_, f32>,
        scratch: Buffer<'_, f32>,
    ) -> Result<bool> {
        let _ = (recording, plan, out, scores, scratch);
        Ok(false)
    }

    /// `x` is `[active, hidden]`, the two values of `geometry`.
    /// # Errors
    /// Fails when a buffer disagrees with the geometry, or the launch is rejected.
    fn combine(
        &self,
        recording: &Recording<'_>,
        geometry: (usize, usize),
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        routes: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, geometry, out, x, routes);
        Err(unsupported("Moe::combine"))
    }

    /// `out` is `[active, rows]`.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn experts(
        &self,
        recording: &Recording<'_>,
        plan: &ExpertPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        routes: Buffer<'_, f32>,
        weight: ExpertWeight<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, out, x, routes, weight);
        Err(unsupported("Moe::experts"))
    }

    /// Fused `silu(gate(x)) * up(x)` over two matched packed expert banks; returns
    /// [`ExpertSwigluRecorded::Unsupported`] when the kernel source does not support fusing these
    /// weights or batch size.
    ///
    /// When `scratch` is supplied with at least 512 elements, multi-token NVFP4 batches compact
    /// active routes into unique-expert buckets before running tensor-core kernels and return
    /// [`ExpertSwigluRecorded::GroupedCompacted`].
    /// # Errors
    /// Fails when buffer extents disagree with the plan, or the launch is rejected.
    fn experts_swiglu(
        &self,
        recording: &Recording<'_>,
        plan: &ExpertPlan,
        operands: (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
        weights: (ExpertWeight<'_>, ExpertWeight<'_>),
        scratch: Option<Buffer<'_, f32>>,
    ) -> Result<ExpertSwigluRecorded> {
        let _ = (recording, plan, operands, weights, scratch);
        Ok(ExpertSwigluRecorded::Unsupported)
    }

    /// As [`Self::experts_swiglu`], reusing compacted route metadata already staged at the front
    /// of `scratch` when `compaction` is [`RouteCompaction::ReuseScratch`].
    /// # Errors
    /// Fails when buffer extents disagree with the plan, or the launch is rejected.
    fn experts_swiglu_compacted(
        &self,
        recording: &Recording<'_>,
        plan: &ExpertPlan,
        operands: (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
        weights: (ExpertWeight<'_>, ExpertWeight<'_>),
        scratch: Option<Buffer<'_, f32>>,
        compaction: RouteCompaction,
    ) -> Result<ExpertSwigluRecorded> {
        let _ = compaction;
        self.experts_swiglu(recording, plan, operands, weights, scratch)
    }

    /// Fused routed down-projection plus weighted expert combine into `[tokens, rows]`; returns
    /// `false` when the kernel source does not support fusing this weight or batch size.
    ///
    /// When `staging.scratch` is supplied with at least `512 + tokens * active * rows` elements,
    /// multi-token NVFP4 batches stage expert-grouped tensor-core outputs before deterministic
    /// combination; prompt-width batches stage them in `staging.pairs` instead and keep only the
    /// sorted route table in `staging.scratch`. Pass [`RouteCompaction::ReuseScratch`] only when
    /// the immediately preceding launch compacted the same `routes` buffer into `scratch`.
    /// # Errors
    /// Fails when buffer extents disagree with the plan, or the launch is rejected.
    fn experts_down_combine(
        &self,
        recording: &Recording<'_>,
        plan: &ExpertPlan,
        operands: (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
        weight: ExpertWeight<'_>,
        staging: ExpertStaging<'_>,
        compaction: RouteCompaction,
    ) -> Result<bool> {
        let _ = (recording, plan, operands, weight, staging, compaction);
        Ok(false)
    }
}

/// Reduction state between the two greedy kernels, each `[rows, blocks]`.
#[derive(Clone, Copy, Debug)]
pub struct GreedyPartials<'a> {
    pub keys: Buffer<'a, u32>,
    pub indices: Buffer<'a, i32>,
    pub invalid: Buffer<'a, i32>,
}

/// Device-side token selection. Every method records and never waits.
pub trait Sampling: Send + Sync {
    /// Reduce each logits block; `logits` is `[rows, vocabulary]`.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn greedy_partials(
        &self,
        recording: &Recording<'_>,
        plan: &GreedyPlan,
        partials: GreedyPartials<'_>,
        logits: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, plan, partials, logits);
        Err(unsupported("Sampling::greedy_partials"))
    }

    /// Finish into `output` rows of two elements, starting at row `offset`.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn greedy_finish(
        &self,
        recording: &Recording<'_>,
        plan: &GreedyPlan,
        offset: usize,
        output: Buffer<'_, i32>,
        partials: GreedyPartials<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, offset, output, partials);
        Err(unsupported("Sampling::greedy_finish"))
    }

    /// Decide each `[rows, vocabulary]` logits row by its parameter row: draw a token, or verify
    /// a speculative candidate. `params` holds one kernel-ABI `SampleRow` block per row, `drafts`
    /// the block of token ids and probabilities of a row with `support`, and
    /// `output` one `(token, status)` word pair per row, both from row `plan.offset`. Rows whose
    /// mode is skip leave their output untouched.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn sample_rows(
        &self,
        recording: &Recording<'_>,
        plan: &SamplePlan,
        (params, drafts): (Buffer<'_, u32>, Buffer<'_, u32>),
        logits: Buffer<'_, f32>,
        output: Buffer<'_, u32>,
    ) -> Result<()> {
        let _ = (recording, plan, params, drafts, logits, output);
        Err(unsupported("Sampling::sample_rows"))
    }
}

/// Recurrent inputs staged per delta node for accepted-prefix commit (`qkv`, `beta`, `alpha`).
pub const DELTA_STAGED_INPUTS: usize = 3;

/// History rows a convolution keeps.
pub const CONV_HISTORY: usize = 3;

/// Operands of the chunked prompt rule with BF16 activation input.
#[derive(Clone, Copy)]
pub struct ChunkBf16Buffers<'a> {
    pub queries: Buffer<'a, Bf16>,
    pub keys: Buffer<'a, Bf16>,
    pub u: Buffer<'a, Bf16>,
    pub w: Buffer<'a, Bf16>,
    pub p: Buffer<'a, Bf16>,
    pub cumulative: Buffer<'a, f32>,
    pub qkv: Buffer<'a, Bf16>,
    pub betas: Buffer<'a, f32>,
    pub decays: Buffer<'a, f32>,
    pub state: FloatBuffer<'a>,
    /// Where the state after the first `metadata[3]` tokens is stored as well, when present.
    pub boundary: Option<FloatBuffer<'a>>,
    pub output: Buffer<'a, f32>,
    pub metadata: Buffer<'a, i32>,
}

/// Operands of a recurrence that derives its gates per token, BF16 activations.
#[derive(Clone, Copy)]
pub struct DeltaBf16Buffers<'a> {
    pub state: FloatBuffer<'a>,
    pub output: Buffer<'a, Bf16>,
    pub qkv: Buffer<'a, Bf16>,
    pub beta: Buffer<'a, Bf16>,
    pub alpha: Buffer<'a, Bf16>,
    pub decay: Buffer<'a, f32>,
    pub bias: Buffer<'a, f32>,
    pub metadata: Buffer<'a, i32>,
}

/// Operands of a recurrence over precomputed normalization and gates, BF16 QKV input and F32 scratch output.
#[derive(Clone, Copy)]
pub struct PreparedDeltaBf16Buffers<'a> {
    pub state: FloatBuffer<'a>,
    pub output: Buffer<'a, f32>,
    pub qkv: Buffer<'a, Bf16>,
    pub normalized: Buffer<'a, f32>,
    pub betas: Buffer<'a, f32>,
    pub decays: Buffer<'a, f32>,
    pub metadata: Buffer<'a, i32>,
}

/// Operands of a prefill delta scan with BF16 activation inputs and F32 head-major scratch output.
#[derive(Clone, Copy)]
pub struct DeltaScanBf16Buffers<'a> {
    pub state: FloatBuffer<'a>,
    pub output: Buffer<'a, f32>,
    pub qkv: Buffer<'a, Bf16>,
    pub beta: Buffer<'a, Bf16>,
    pub alpha: Buffer<'a, Bf16>,
    pub decay: Buffer<'a, f32>,
    pub bias: Buffer<'a, f32>,
    pub metadata: Buffer<'a, i32>,
}

/// Operands of the shared gate evaluation with BF16 gate inputs.
#[derive(Clone, Copy)]
pub struct GateBf16Buffers<'a> {
    pub betas: Buffer<'a, f32>,
    pub decays: Buffer<'a, f32>,
    pub beta: Buffer<'a, Bf16>,
    pub alpha: Buffer<'a, Bf16>,
    pub decay: Buffer<'a, f32>,
    pub bias: Buffer<'a, f32>,
}

/// Operands of a convolution with BF16 input and output activations; history and weight stay F32.
#[derive(Clone, Copy)]
pub struct ConvBf16Buffers<'a> {
    pub output: Buffer<'a, Bf16>,
    pub history: [Buffer<'a, f32>; CONV_HISTORY],
    pub input: Buffer<'a, Bf16>,
    pub weight: Buffer<'a, f32>,
    pub metadata: Buffer<'a, i32>,
}

/// Operands of a ragged 4-tap convolution with F32 activations over per-slot history rings.
#[derive(Clone, Copy)]
pub struct RaggedConvBuffers<'a> {
    pub output: Buffer<'a, f32>,
    pub history: [Buffer<'a, f32>; CONV_HISTORY],
    pub input: Buffer<'a, f32>,
    pub weight: Buffer<'a, f32>,
    pub header: Buffer<'a, i32>,
    pub row_meta: Buffer<'a, i32>,
    pub batch_info: Buffer<'a, i32>,
}

/// Operands of a ragged 4-tap convolution with BF16 activations over F32 per-slot history rings.
#[derive(Clone, Copy)]
pub struct RaggedConvBf16Buffers<'a> {
    pub output: Buffer<'a, Bf16>,
    pub history: [Buffer<'a, f32>; CONV_HISTORY],
    pub input: Buffer<'a, Bf16>,
    pub weight: Buffer<'a, f32>,
    pub header: Buffer<'a, i32>,
    pub row_meta: Buffer<'a, i32>,
    pub batch_info: Buffer<'a, i32>,
}

/// Scratch for the chunked segments of a ragged batch, sized by [`RaggedDeltaPlan::chunk_scratch`].
#[derive(Clone, Copy)]
pub struct RaggedChunkScratch<'a> {
    pub halves: Buffer<'a, Bf16>,
    pub floats: Buffer<'a, f32>,
}

/// Operands of a ragged gated delta recurrence with F32 activations over per-slot state matrices.
#[derive(Clone, Copy)]
pub struct RaggedDeltaBuffers<'a> {
    pub out: Buffer<'a, f32>,
    pub state: FloatBuffer<'a>,
    pub qkv: Buffer<'a, f32>,
    pub beta: Buffer<'a, f32>,
    pub alpha: Buffer<'a, f32>,
    pub decay: Buffer<'a, f32>,
    pub bias: Buffer<'a, f32>,
    pub header: Buffer<'a, i32>,
    pub row_meta: Buffer<'a, i32>,
    pub batch_info: Buffer<'a, i32>,
    /// Scratch of the segments that run as chunks; without it, every row is walked.
    pub chunks: Option<RaggedChunkScratch<'a>>,
}

/// Operands of a ragged gated delta recurrence with BF16 activations over per-slot state matrices.
#[derive(Clone, Copy)]
pub struct RaggedDeltaBf16Buffers<'a> {
    pub out: Buffer<'a, Bf16>,
    pub state: FloatBuffer<'a>,
    pub qkv: Buffer<'a, Bf16>,
    pub beta: Buffer<'a, Bf16>,
    pub alpha: Buffer<'a, Bf16>,
    pub decay: Buffer<'a, f32>,
    pub bias: Buffer<'a, f32>,
    pub header: Buffer<'a, i32>,
    pub row_meta: Buffer<'a, i32>,
    pub batch_info: Buffer<'a, i32>,
    /// Scratch of the segments that run as chunks; without it, every row is walked.
    pub chunks: Option<RaggedChunkScratch<'a>>,
}

/// Operands of the fused single-slot convolution verification with BF16 activations.
#[derive(Clone, Copy)]
pub struct FusedConvBf16Buffers<'a> {
    pub history: [Buffer<'a, f32>; CONV_HISTORY],
    pub inputs: LaneBuffers<'a, Bf16>,
    pub weight: Buffer<'a, f32>,
    pub metadata: LaneBuffers<'a, i32>,
}

/// Operands of the fused single-slot delta verification with BF16 activations.
#[derive(Clone, Copy)]
pub struct FusedDeltaBf16Buffers<'a> {
    pub state: FloatBuffer<'a>,
    pub qkv: LaneBuffers<'a, Bf16>,
    pub beta: LaneBuffers<'a, Bf16>,
    pub alpha: LaneBuffers<'a, Bf16>,
    pub decay: Buffer<'a, f32>,
    pub bias: Buffer<'a, f32>,
    pub metadata: LaneBuffers<'a, i32>,
}

/// Operands of pool-wide delta verification with BF16 activations.
#[derive(Clone, Copy)]
pub struct PoolDeltaBf16Buffers<'a> {
    pub state: FloatBuffer<'a>,
    pub qkv: Buffer<'a, Bf16>,
    pub beta: Buffer<'a, Bf16>,
    pub alpha: Buffer<'a, Bf16>,
    pub parameters: Buffer<'a, f32>,
    pub metadata: Buffer<'a, i32>,
}

/// Operands of the chunked prompt rule. The scratch is the caller's, and outlives the graph.
#[derive(Clone, Copy)]
pub struct ChunkBuffers<'a> {
    pub queries: Buffer<'a, Bf16>,
    pub keys: Buffer<'a, Bf16>,
    pub u: Buffer<'a, Bf16>,
    pub w: Buffer<'a, Bf16>,
    pub p: Buffer<'a, Bf16>,
    pub cumulative: Buffer<'a, f32>,
    pub qkv: Buffer<'a, f32>,
    pub betas: Buffer<'a, f32>,
    pub decays: Buffer<'a, f32>,
    pub state: FloatBuffer<'a>,
    /// Where the state after the first `metadata[3]` tokens is stored as well, when present.
    pub boundary: Option<FloatBuffer<'a>>,
    pub output: Buffer<'a, f32>,
    pub metadata: Buffer<'a, i32>,
}

/// Operands of a recurrence that derives its gates per token.
#[derive(Clone, Copy)]
pub struct DeltaBuffers<'a> {
    pub state: FloatBuffer<'a>,
    pub output: Buffer<'a, f32>,
    pub qkv: Buffer<'a, f32>,
    pub beta: Buffer<'a, f32>,
    pub alpha: Buffer<'a, f32>,
    pub decay: Buffer<'a, f32>,
    pub bias: Buffer<'a, f32>,
    pub metadata: Buffer<'a, i32>,
}

/// Operands of the recurrence over precomputed normalization and gates.
#[derive(Clone, Copy)]
pub struct PreparedDeltaBuffers<'a> {
    pub state: FloatBuffer<'a>,
    pub output: Buffer<'a, f32>,
    pub qkv: Buffer<'a, f32>,
    pub normalized: Buffer<'a, f32>,
    pub betas: Buffer<'a, f32>,
    pub decays: Buffer<'a, f32>,
    pub metadata: Buffer<'a, i32>,
}

/// Operands of the shared gate evaluation.
#[derive(Clone, Copy)]
pub struct GateBuffers<'a> {
    pub betas: Buffer<'a, f32>,
    pub decays: Buffer<'a, f32>,
    pub beta: Buffer<'a, f32>,
    pub alpha: Buffer<'a, f32>,
    pub decay: Buffer<'a, f32>,
    pub bias: Buffer<'a, f32>,
}

/// Operands of a convolution: the three history rows are the state.
#[derive(Clone, Copy)]
pub struct ConvBuffers<'a> {
    pub output: Buffer<'a, f32>,
    pub history: [Buffer<'a, f32>; CONV_HISTORY],
    pub input: Buffer<'a, f32>,
    pub weight: Buffer<'a, f32>,
    pub metadata: Buffer<'a, i32>,
}

/// Candidate lanes the fused single-slot lowering covers.
pub const FUSED_LANES: usize = 3;

/// One buffer per fused candidate lane.
pub type LaneBuffers<'a, T> = [Buffer<'a, T>; FUSED_LANES];

/// Operands of the fused single-slot convolution verification.
#[derive(Clone, Copy)]
pub struct FusedConvBuffers<'a> {
    pub history: [Buffer<'a, f32>; CONV_HISTORY],
    pub inputs: LaneBuffers<'a, f32>,
    pub weight: Buffer<'a, f32>,
    pub metadata: LaneBuffers<'a, i32>,
}

/// Operands of the fused single-slot delta verification and commit.
#[derive(Clone, Copy)]
pub struct FusedDeltaBuffers<'a> {
    pub state: FloatBuffer<'a>,
    pub qkv: LaneBuffers<'a, f32>,
    pub beta: LaneBuffers<'a, f32>,
    pub alpha: LaneBuffers<'a, f32>,
    pub decay: Buffer<'a, f32>,
    pub bias: Buffer<'a, f32>,
    pub metadata: LaneBuffers<'a, i32>,
}

/// Operands of pool-wide delta verification or commit.
#[derive(Clone, Copy)]
pub struct PoolDeltaBuffers<'a> {
    pub state: FloatBuffer<'a>,
    pub qkv: Buffer<'a, f32>,
    pub beta: Buffer<'a, f32>,
    pub alpha: Buffer<'a, f32>,
    pub parameters: Buffer<'a, f32>,
    pub metadata: Buffer<'a, i32>,
}

/// Per-slot fields of a `ReplaySSM` cursor: ring start, committed records and flush flag.
pub const REPLAY_CURSOR_FIELDS: usize = 3;

/// `ReplaySSM` record ring of one delta node across the slot axis.
///
/// Each slot keeps `capacity` record positions after its checkpoint: the corrected write
/// `u` (`[slots, capacity, value_heads, dim]`), the normalized key `k`
/// (`[slots, capacity, key_heads, dim]`) and the decay `g` (`[slots, capacity, value_heads]`).
/// `cursors` (`[slots, REPLAY_CURSOR_FIELDS]`) gives each slot's ring start, its committed
/// record count, and whether the launch folds those records into the checkpoint.
#[derive(Clone, Copy)]
pub struct ReplayBuffers<'a> {
    pub u: Buffer<'a, f32>,
    pub k: Buffer<'a, f32>,
    pub g: Buffer<'a, f32>,
    pub cursors: Buffer<'a, i32>,
    pub capacity: usize,
}

/// Geometry for tree-structured causal 4-tap convolution verify and commit.
#[derive(Clone, Copy, Debug)]
pub struct TreeConvPlan {
    pub slots: usize,
    pub nodes: usize,
    pub channels: usize,
}

/// Geometry for tree-structured gated-delta verify and commit.
#[derive(Clone, Copy, Debug)]
pub struct TreeDeltaPlan {
    pub slots: usize,
    pub nodes: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_run: usize,
    pub dim: usize,
}

/// Buffers for read-only tree convolution verification.
#[derive(Clone, Copy, Debug)]
pub struct TreeConvVerify<'a, T: Width> {
    pub out: Buffer<'a, T>,
    pub history: [Buffer<'a, f32>; CONV_HISTORY],
    pub input: Buffer<'a, T>,
    pub weight: Buffer<'a, f32>,
    pub parents: Buffer<'a, i32>,
    pub active: Buffer<'a, i32>,
}

/// Buffers for committing an accepted tree branch into convolution history.
#[derive(Clone, Copy, Debug)]
pub struct TreeConvCommit<'a, T: Width> {
    pub history: [Buffer<'a, f32>; CONV_HISTORY],
    pub input: Buffer<'a, T>,
    pub accepted_path: Buffer<'a, i32>,
    pub accepted_len: Buffer<'a, i32>,
}

/// Buffers for read-only tree gated-delta verification.
#[derive(Clone, Copy, Debug)]
pub struct TreeDeltaVerify<'a, T: Width> {
    pub out: Buffer<'a, T>,
    pub state: FloatBuffer<'a>,
    pub qkv: Buffer<'a, T>,
    pub beta: Buffer<'a, T>,
    pub alpha: Buffer<'a, T>,
    pub parameters: Buffer<'a, f32>,
    pub parents: Buffer<'a, i32>,
    pub active: Buffer<'a, i32>,
}

/// Buffers for committing an accepted tree branch into gated-delta state.
#[derive(Clone, Copy, Debug)]
pub struct TreeDeltaCommit<'a, T: Width> {
    pub state: FloatBuffer<'a>,
    pub qkv: Buffer<'a, T>,
    pub beta: Buffer<'a, T>,
    pub alpha: Buffer<'a, T>,
    pub parameters: Buffer<'a, f32>,
    pub accepted_path: Buffer<'a, i32>,
    pub accepted_len: Buffer<'a, i32>,
}

/// Fused and pool-wide speculative verification of the recurrence.
pub trait RecurrentPool: Send + Sync {
    /// Whether this backend provides inline-staged pooled delta verification (`delta_verify_pool_staged*`).
    fn supports_delta_verify_staged(&self) -> bool {
        false
    }

    /// Read-only three-candidate convolution of one slot.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn conv_verify_fused(
        &self,
        recording: &Recording<'_>,
        channels: usize,
        outputs: LaneBuffers<'_, f32>,
        buffers: FusedConvBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, channels, outputs, buffers);
        Err(unsupported("RecurrentPool::conv_verify_fused"))
    }

    /// Commit the first `count` fused candidates into one slot's convolution history.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn conv_commit_fused(
        &self,
        recording: &Recording<'_>,
        count: i32,
        history: [Buffer<'_, f32>; CONV_HISTORY],
        inputs: LaneBuffers<'_, f32>,
        metadata: LaneBuffers<'_, i32>,
    ) -> Result<()> {
        let _ = (recording, count, history, inputs, metadata);
        Err(unsupported("RecurrentPool::conv_commit_fused"))
    }

    /// Read-only three-candidate recurrence of one slot.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_verify_fused(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        outputs: LaneBuffers<'_, f32>,
        buffers: FusedDeltaBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, outputs, buffers);
        Err(unsupported("RecurrentPool::delta_verify_fused"))
    }

    /// Commit the first `count` fused candidates into one slot's recurrence state.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_commit_fused(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        count: i32,
        buffers: FusedDeltaBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, count, buffers);
        Err(unsupported("RecurrentPool::delta_commit_fused"))
    }

    /// Read-only verification across the slot axis.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_verify_pool(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        output: Buffer<'_, f32>,
        buffers: PoolDeltaBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, output, buffers);
        Err(unsupported("RecurrentPool::delta_verify_pool"))
    }

    /// Read-only pooled delta verification that also stages `(qkv, beta, alpha)` inline for commit,
    /// returning `false` when the kernel source or geometry cannot fuse the staging writes.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_verify_pool_staged(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        output: Buffer<'_, f32>,
        buffers: PoolDeltaBuffers<'_>,
        staged: [Buffer<'_, f32>; DELTA_STAGED_INPUTS],
    ) -> Result<bool> {
        let _ = (recording, plan, output, buffers, staged);
        Ok(false)
    }

    /// Pooled delta verification over a `ReplaySSM` ring: each slot's live state is its
    /// checkpoint plus its committed records, flagged slots store that state back, and every
    /// active lane appends its record after the committed ones. Returns `false` when the kernel
    /// source or geometry has no replay kernel.
    /// # Errors
    /// Fails when the ring disagrees with the plan, or the launch is rejected.
    fn delta_verify_pool_replay(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        output: Buffer<'_, f32>,
        buffers: PoolDeltaBuffers<'_>,
        replay: ReplayBuffers<'_>,
    ) -> Result<bool> {
        let _ = (recording, plan, output, buffers, replay);
        Ok(false)
    }

    /// Fold every flagged slot's committed `ReplaySSM` records into its checkpoint. Returns
    /// `false` when the kernel source or geometry has no replay kernel.
    /// # Errors
    /// Fails when the ring disagrees with the plan, or the launch is rejected.
    fn delta_replay_flush(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        state: FloatBuffer<'_>,
        replay: ReplayBuffers<'_>,
    ) -> Result<bool> {
        let _ = (recording, plan, state, replay);
        Ok(false)
    }

    /// Commit each slot's accepted prefix across the slot axis.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_commit_pool(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        counts: Buffer<'_, i32>,
        buffers: PoolDeltaBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, counts, buffers);
        Err(unsupported("RecurrentPool::delta_commit_pool"))
    }

    /// Shift each slot's convolution window by its accepted prefix.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn conv_commit_pool(
        &self,
        recording: &Recording<'_>,
        plan: &PoolConvPlan,
        history: [Buffer<'_, f32>; CONV_HISTORY],
        rows: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
        counts: Buffer<'_, i32>,
    ) -> Result<()> {
        let _ = (recording, plan, history, rows, metadata, counts);
        Err(unsupported("RecurrentPool::conv_commit_pool"))
    }

    /// Read-only three-candidate convolution of one slot with BF16 activations.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn conv_verify_fused_bf16(
        &self,
        recording: &Recording<'_>,
        channels: usize,
        outputs: LaneBuffers<'_, Bf16>,
        buffers: FusedConvBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, channels, outputs, buffers);
        Err(unsupported("RecurrentPool::conv_verify_fused_bf16"))
    }

    /// Read-only three-candidate recurrence of one slot with BF16 activations.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_verify_fused_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        outputs: LaneBuffers<'_, Bf16>,
        buffers: FusedDeltaBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, outputs, buffers);
        Err(unsupported("RecurrentPool::delta_verify_fused_bf16"))
    }

    /// Read-only verification across the slot axis with BF16 activations.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_verify_pool_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        output: Buffer<'_, Bf16>,
        buffers: PoolDeltaBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, output, buffers);
        Err(unsupported("RecurrentPool::delta_verify_pool_bf16"))
    }

    /// Read-only pooled delta verification over BF16 activations that stages F32 `(qkv, beta, alpha)` inline.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_verify_pool_staged_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        output: Buffer<'_, Bf16>,
        buffers: PoolDeltaBf16Buffers<'_>,
        staged: [Buffer<'_, f32>; DELTA_STAGED_INPUTS],
    ) -> Result<bool> {
        let _ = (recording, plan, output, buffers, staged);
        Ok(false)
    }

    /// Pooled delta verification over a `ReplaySSM` ring reading and writing BF16 activations.
    /// # Errors
    /// Fails when the ring disagrees with the plan, or the launch is rejected.
    fn delta_verify_pool_replay_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        output: Buffer<'_, Bf16>,
        buffers: PoolDeltaBf16Buffers<'_>,
        replay: ReplayBuffers<'_>,
    ) -> Result<bool> {
        let _ = (recording, plan, output, buffers, replay);
        Ok(false)
    }

    /// Read-only tree-structured causal 4-tap convolution verification (F32 activations).
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn conv_tree_verify(
        &self,
        recording: &Recording<'_>,
        plan: TreeConvPlan,
        buffers: TreeConvVerify<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("RecurrentPool::conv_tree_verify"))
    }

    /// Read-only tree-structured causal 4-tap convolution verification (BF16 activations).
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn conv_tree_verify_bf16(
        &self,
        recording: &Recording<'_>,
        plan: TreeConvPlan,
        buffers: TreeConvVerify<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("RecurrentPool::conv_tree_verify_bf16"))
    }

    /// Commit each slot's accepted tree branch into convolution history (F32 activations).
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn conv_tree_commit(
        &self,
        recording: &Recording<'_>,
        plan: TreeConvPlan,
        buffers: TreeConvCommit<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("RecurrentPool::conv_tree_commit"))
    }

    /// Commit each slot's accepted tree branch into convolution history (BF16 activations).
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn conv_tree_commit_bf16(
        &self,
        recording: &Recording<'_>,
        plan: TreeConvPlan,
        buffers: TreeConvCommit<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("RecurrentPool::conv_tree_commit_bf16"))
    }

    /// Read-only tree-structured gated-delta verification (F32 activations).
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_tree_verify(
        &self,
        recording: &Recording<'_>,
        plan: TreeDeltaPlan,
        buffers: TreeDeltaVerify<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("RecurrentPool::delta_tree_verify"))
    }

    /// Read-only tree-structured gated-delta verification (BF16 activations).
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_tree_verify_bf16(
        &self,
        recording: &Recording<'_>,
        plan: TreeDeltaPlan,
        buffers: TreeDeltaVerify<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("RecurrentPool::delta_tree_verify_bf16"))
    }

    /// Commit each slot's accepted tree branch into gated-delta state (F32 activations).
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_tree_commit(
        &self,
        recording: &Recording<'_>,
        plan: TreeDeltaPlan,
        buffers: TreeDeltaCommit<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("RecurrentPool::delta_tree_commit"))
    }

    /// Commit each slot's accepted tree branch into gated-delta state (BF16 activations).
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_tree_commit_bf16(
        &self,
        recording: &Recording<'_>,
        plan: TreeDeltaPlan,
        buffers: TreeDeltaCommit<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("RecurrentPool::delta_tree_commit_bf16"))
    }
}

/// Gated delta recurrence and its convolution.
pub trait Recurrent: Send + Sync {
    /// Whether [`Self::chunk`], its BF16 form and [`Self::conv_boundary`] store the state at a
    /// boundary inside the chunk. Without it, `boundary` buffers must stay `None`.
    fn stores_boundary(&self) -> bool {
        false
    }

    /// One token's recurrence.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_step(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        buffers: DeltaBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Recurrent::delta_step"))
    }

    /// One token's recurrence, keeping the prior state in `snapshot`.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_checkpoint(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        snapshot: FloatBuffer<'_>,
        buffers: DeltaBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, snapshot, buffers);
        Err(unsupported("Recurrent::delta_checkpoint"))
    }

    /// One token's convolution, keeping the prior history in `snapshot`.
    /// # Errors
    /// Fails when a buffer disagrees with the kernel, or the launch is rejected.
    fn conv_checkpoint(
        &self,
        recording: &Recording<'_>,
        channels: usize,
        snapshot: [Buffer<'_, f32>; CONV_HISTORY],
        buffers: ConvBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, channels, snapshot, buffers);
        Err(unsupported("Recurrent::conv_checkpoint"))
    }

    /// A convolution of `channels`.
    /// # Errors
    /// Fails when a buffer disagrees with the kernel, or the launch is rejected.
    fn conv(
        &self,
        recording: &Recording<'_>,
        kernel: ConvKernel,
        channels: usize,
        buffers: ConvBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, kernel, channels, buffers);
        Err(unsupported("Recurrent::conv"))
    }

    /// Whether this backend provides inline-staged pooled convolution verification (`conv_verify_staged*`).
    fn supports_conv_verify_staged(&self) -> bool {
        false
    }

    /// Read-only pooled convolution verification that stages `buffers.input` inline into
    /// `staged_input` for commit, returning `false` when unsupported.
    /// # Errors
    /// Fails when a buffer disagrees with the geometry, or the launch is rejected.
    fn conv_verify_staged(
        &self,
        recording: &Recording<'_>,
        kernel: ConvKernel,
        channels: usize,
        buffers: ConvBuffers<'_>,
        staged_input: Buffer<'_, f32>,
    ) -> Result<bool> {
        let _ = (recording, kernel, channels, buffers, staged_input);
        Ok(false)
    }

    /// Store the history after the first `metadata[3]` rows of a prompt chunk in `boundary`,
    /// reading the history before the chunk: record it ahead of [`ConvKernel::Prefill`].
    /// # Errors
    /// Fails when a buffer disagrees with the channels, or the launch is rejected.
    fn conv_boundary(
        &self,
        recording: &Recording<'_>,
        channels: usize,
        [boundary, history]: [[Buffer<'_, f32>; CONV_HISTORY]; 2],
        input: FloatBuffer<'_>,
        metadata: Buffer<'_, i32>,
    ) -> Result<()> {
        let _ = (recording, channels, boundary, history, input, metadata);
        Err(unsupported("Recurrent::conv_boundary"))
    }

    /// The chunked BF16 prompt rule.
    /// # Errors
    /// Fails when a buffer disagrees with the shape, or the launch is rejected.
    fn chunk(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        chunk: usize,
        buffers: ChunkBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, shape, chunk, buffers);
        Err(unsupported("Recurrent::chunk"))
    }

    /// Normalize every query and key per head and token.
    /// # Errors
    /// Fails when a buffer disagrees with the shape, or the launch is rejected.
    fn normalize(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        normalized: Buffer<'_, f32>,
        qkv: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, shape, normalized, qkv);
        Err(unsupported("Recurrent::normalize"))
    }

    /// Evaluate beta and decay once per head and token.
    /// # Errors
    /// Fails when a buffer disagrees with the shape, or the launch is rejected.
    fn gates(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        buffers: GateBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, shape, buffers);
        Err(unsupported("Recurrent::gates"))
    }

    /// The ordered recurrence over [`Recurrent::normalize`] and [`Recurrent::gates`].
    /// # Errors
    /// Fails when a buffer disagrees with the shape, or the launch is rejected.
    fn delta_prepared(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        block: usize,
        buffers: PreparedDeltaBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, shape, block, buffers);
        Err(unsupported("Recurrent::delta_prepared"))
    }

    /// A recurrence that derives its gates per token.
    /// # Errors
    /// Fails when a buffer disagrees with the shape, or the launch is rejected.
    fn delta(
        &self,
        recording: &Recording<'_>,
        kernel: DeltaKernel,
        shape: RecurrentShape,
        block: usize,
        buffers: DeltaBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, kernel, shape, block, buffers);
        Err(unsupported("Recurrent::delta"))
    }

    /// Reorder head-major scratch into lane-major output.
    /// # Errors
    /// Fails when a buffer disagrees with the shape, or the launch is rejected.
    fn transpose(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        output: Buffer<'_, f32>,
        scratch: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, shape, output, scratch);
        Err(unsupported("Recurrent::transpose"))
    }

    /// One token's recurrence with BF16 activations.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_step_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        buffers: DeltaBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Recurrent::delta_step_bf16"))
    }

    /// One token's recurrence with BF16 activations, keeping the prior state in `snapshot`.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_checkpoint_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        snapshot: FloatBuffer<'_>,
        buffers: DeltaBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, snapshot, buffers);
        Err(unsupported("Recurrent::delta_checkpoint_bf16"))
    }

    /// One token's convolution with BF16 activations, keeping the prior history in `snapshot`.
    /// # Errors
    /// Fails when a buffer disagrees with the kernel, or the launch is rejected.
    fn conv_checkpoint_bf16(
        &self,
        recording: &Recording<'_>,
        channels: usize,
        snapshot: [Buffer<'_, f32>; CONV_HISTORY],
        buffers: ConvBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, channels, snapshot, buffers);
        Err(unsupported("Recurrent::conv_checkpoint_bf16"))
    }

    /// A convolution of `channels` with BF16 activations.
    /// # Errors
    /// Fails when a buffer disagrees with the kernel, or the launch is rejected.
    fn conv_bf16(
        &self,
        recording: &Recording<'_>,
        kernel: ConvKernel,
        channels: usize,
        buffers: ConvBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, kernel, channels, buffers);
        Err(unsupported("Recurrent::conv_bf16"))
    }

    /// Read-only pooled convolution verification with BF16 activations that stages F32 `staged_input` inline.
    /// # Errors
    /// Fails when a buffer disagrees with the geometry, or the launch is rejected.
    fn conv_verify_staged_bf16(
        &self,
        recording: &Recording<'_>,
        kernel: ConvKernel,
        channels: usize,
        buffers: ConvBf16Buffers<'_>,
        staged_input: Buffer<'_, f32>,
    ) -> Result<bool> {
        let _ = (recording, kernel, channels, buffers, staged_input);
        Ok(false)
    }

    /// The chunked BF16 prompt rule over BF16 QKV input.
    /// # Errors
    /// Fails when a buffer disagrees with the shape, or the launch is rejected.
    fn chunk_bf16(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        chunk: usize,
        buffers: ChunkBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, shape, chunk, buffers);
        Err(unsupported("Recurrent::chunk_bf16"))
    }

    /// Normalize every query and key per head and token from BF16 QKV input.
    /// # Errors
    /// Fails when a buffer disagrees with the shape, or the launch is rejected.
    fn normalize_bf16(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        normalized: Buffer<'_, f32>,
        qkv: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let _ = (recording, shape, normalized, qkv);
        Err(unsupported("Recurrent::normalize_bf16"))
    }

    /// Evaluate beta and decay once per head and token from BF16 inputs.
    /// # Errors
    /// Fails when a buffer disagrees with the shape, or the launch is rejected.
    fn gates_bf16(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        buffers: GateBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, shape, buffers);
        Err(unsupported("Recurrent::gates_bf16"))
    }

    /// The ordered recurrence over precomputed normalization and gates with BF16 activations.
    /// # Errors
    /// Fails when a buffer disagrees with the shape, or the launch is rejected.
    fn delta_prepared_bf16(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        block: usize,
        buffers: PreparedDeltaBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, shape, block, buffers);
        Err(unsupported("Recurrent::delta_prepared_bf16"))
    }

    /// A recurrence that derives its gates per token with BF16 inputs and F32 head-major scratch output.
    /// # Errors
    /// Fails when a buffer disagrees with the shape, or the launch is rejected.
    fn delta_bf16(
        &self,
        recording: &Recording<'_>,
        kernel: DeltaKernel,
        shape: RecurrentShape,
        block: usize,
        buffers: DeltaScanBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, kernel, shape, block, buffers);
        Err(unsupported("Recurrent::delta_bf16"))
    }

    /// Reorder head-major F32 scratch into lane-major BF16 output.
    /// # Errors
    /// Fails when a buffer disagrees with the shape, or the launch is rejected.
    fn transpose_bf16(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        output: Buffer<'_, Bf16>,
        scratch: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, shape, output, scratch);
        Err(unsupported("Recurrent::transpose_bf16"))
    }

    /// Execute a ragged 4-tap convolution over F32 activations, updating non-verify slot history.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn conv_ragged(
        &self,
        recording: &Recording<'_>,
        plan: &RaggedConvPlan,
        buffers: &RaggedConvBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Recurrent::conv_ragged"))
    }

    /// Execute a ragged 4-tap convolution over BF16 activations, updating non-verify slot history.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn conv_ragged_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &RaggedConvPlan,
        buffers: &RaggedConvBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Recurrent::conv_ragged_bf16"))
    }

    /// Execute a ragged gated delta recurrence over F32 activations, updating non-verify states.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_ragged(
        &self,
        recording: &Recording<'_>,
        plan: &RaggedDeltaPlan,
        buffers: &RaggedDeltaBuffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Recurrent::delta_ragged"))
    }

    /// Execute a ragged gated delta recurrence over BF16 activations, updating non-verify states.
    /// # Errors
    /// Fails when a buffer disagrees with the plan, or the launch is rejected.
    fn delta_ragged_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &RaggedDeltaPlan,
        buffers: &RaggedDeltaBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = (recording, plan, buffers);
        Err(unsupported("Recurrent::delta_ragged_bf16"))
    }
}

/// One device's kernels, selected once when a model loads; no call path chooses a source.
pub struct Kernels {
    pub vision: Box<dyn Vision>,
    pub draft: Box<dyn Draft>,
    pub attention: Box<dyn Attention>,
    pub projection: Box<dyn Projection>,
    pub rope: Box<dyn Rope>,
    pub norm: Box<dyn Norm>,
    pub mlp: Box<dyn Mlp>,
    pub state: Box<dyn State>,
    pub moe: Box<dyn Moe>,
    pub sampling: Box<dyn Sampling>,
    pub recurrent: Box<dyn Recurrent>,
    pub recurrent_pool: Box<dyn RecurrentPool>,
    pub block_residual: Box<dyn BlockResidual>,
    pub encoder: Box<dyn Encoder>,
    pub stream_residual: Box<dyn StreamResidualOps>,
    pub ple: Box<dyn PleOps>,
}

/// What a family method a kernel source does not provide returns.
fn unsupported(method: &str) -> infer_core::Error {
    infer_core::Error::unsupported(format!("{method} is not provided by this kernel source"))
}
