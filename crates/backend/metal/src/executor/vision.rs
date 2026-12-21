//! Graph-driven vision encoder tower execution on Metal.
//!
//! Lowers a declared [`ModalityEncoder`] into canonical dataflow graphs via
//! `infer_model_recipes::vision` and runs patch embedding, bidirectional attention blocks with 2D
//! axial rotary embeddings, spatial merging, and optional deepstack mergers using existing MSL
//! kernels.
use super::forward::{linear, norm_groups};
use super::loading::upload_bytes;
use super::u32_size;
use crate::constants::{BIDIR_ATTENTION_SIMDGROUPS, F32_BYTES, MIB, SIMD_LANES};
use crate::device::{Bindings, Bound, Dispatch, MetalDevice, Pipeline, RowTables};
use infer_core::{Error, ErrorCode, Result, TensorId};
use infer_ir::{
    DataflowGraph, MediaItem, MediaPixels, MediaPlan, Modality, TensorNode, TensorOp, TensorSpec,
    TensorStorage,
};
use infer_kernel_api::abi::{
    BiasArgs, BidirectionalAttentionArgs, BinaryArgs, BinaryFunction, LayerNormArgs, LinearArgs,
    RowInfo, RowSpan, RunInfo, SplitArgs, StorageEncoding, UnaryArgs, UnaryFunction,
    VisionRopeArgs,
};
use infer_models::{QuantizedPackage, convert_float_bytes};
use infer_spi::media::vision::{
    VisionTowerGraphs, gather_positions, head_dim, lower_tower, merge_unit, merged_width,
    position_ids, position_taps, rope_frequencies, slots, validate,
};
use infer_spi::media::{media_plan_layout, mrope};
use infer_spi::{ImportedModel, ModalityEncoder};
use metal::{Buffer, CommandBufferRef, MTLCommandBufferStatus};
use objc::rc::autoreleasepool;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::ops::Range;

/// Largest chunk streamed when uploading vision encoder weights to Metal buffers.
const VISION_UPLOAD_CHUNK_BYTES: usize = 4 * MIB;
/// Input slots passed to every Metal compute dispatch.
const INPUT_SLOTS: usize = 6;
/// Number of tensors produced by a packed QKV split.
const QKV_SPLITS: usize = 3;

/// GPU-resident vision encoder outputs for one media item.
pub(super) struct MetalMediaEncoding {
    pub embeddings: Buffer,
    pub features: Vec<Buffer>,
    pub rows: usize,
}

/// Device-resident vision tower weights and lowered dataflow graphs.
pub(super) struct MetalVisionTower {
    encoder: ModalityEncoder,
    graphs: VisionTowerGraphs,
    weights: BTreeMap<String, Buffer>,
    pos_table: Vec<f32>,
    resident_bytes: u64,
}

/// Per-sequence media state retained across chunked prefill steps.
pub(super) struct SequenceMedia {
    pub embeddings: Buffer,
    pub features: Vec<Buffer>,
    pub spans: Vec<Range<usize>>,
    pub bases: Vec<usize>,
    pub mrope_positions: Option<Buffer>,
    pub next_rotary: usize,
    pub prompt_len: usize,
    pub hidden: usize,
}

impl MetalVisionTower {
    /// Load and lower the declared image encoder tower from `package`, or return `None` for
    /// text-only checkpoints.
    ///
    /// # Errors
    /// Rejects invalid encoder geometry, missing/mismatched weights, or device allocation errors.
    pub(super) fn load(
        gpu: &MetalDevice,
        package: &mut QuantizedPackage,
        chunk_bytes: usize,
    ) -> Result<Option<Self>> {
        let Some(encoder) = package
            .imported
            .modalities
            .iter()
            .find(|plan| plan.modality == Modality::Image)
            .and_then(|plan| plan.encoder.clone())
        else {
            return Ok(None);
        };
        validate(&encoder)?;
        let graphs = lower_tower(&encoder)?;
        let chunk = chunk_bytes.min(VISION_UPLOAD_CHUNK_BYTES);
        let mut weights = BTreeMap::new();
        let mut resident_bytes = 0u64;
        let mut pos_table = Vec::new();
        let mut digest = Sha256::new();

        for slot in slots(&encoder)? {
            let raw = read_f32_tensor(package, &slot.tensor, &slot.shape)?;
            if slot.slot == "pos_embed.weight" {
                pos_table = raw
                    .as_chunks::<{ F32_BYTES }>()
                    .0
                    .iter()
                    .map(|bytes| f32::from_le_bytes(*bytes))
                    .collect();
            }
            let buffer = upload_bytes(gpu, &raw, chunk, &mut digest)?;
            resident_bytes = resident_bytes
                .checked_add(buffer.length())
                .ok_or_else(|| Error::invalid("vision weight size overflow"))?;
            weights.insert(slot.slot, buffer);
        }

        let merged = merged_width(&encoder)?;
        let out_hidden = encoder.out_hidden_size;
        for ordinal in 0..encoder.deepstack_layers.len() {
            let base = format!("deepstack_merger_list.{ordinal}.");
            for (suffix, shape) in [
                ("norm.weight", vec![merged]),
                ("norm.bias", vec![merged]),
                ("linear_fc1.weight", vec![merged, merged]),
                ("linear_fc1.bias", vec![merged]),
                ("linear_fc2.weight", vec![out_hidden, merged]),
                ("linear_fc2.bias", vec![out_hidden]),
            ] {
                let rel = format!("{base}{suffix}");
                let full = format!("{}{rel}", encoder.prefix);
                let raw = read_f32_tensor(package, &full, &shape)?;
                let buffer = upload_bytes(gpu, &raw, chunk, &mut digest)?;
                resident_bytes = resident_bytes
                    .checked_add(buffer.length())
                    .ok_or_else(|| Error::invalid("vision deepstack weight size overflow"))?;
                weights.insert(rel, buffer);
            }
        }

        Ok(Some(Self {
            encoder,
            graphs,
            weights,
            pos_table,
            resident_bytes,
        }))
    }

    pub(super) const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Checked device bytes required to retain encoded media rows and deepstack features for
    /// `media`.
    ///
    /// # Errors
    /// Rejects invalid grids or arithmetic overflow.
    pub(super) fn footprint(&self, media: &MediaPlan) -> Result<u64> {
        let unit = merge_unit(&self.encoder)?;
        let levels = self
            .encoder
            .deepstack_layers
            .len()
            .checked_add(1)
            .ok_or_else(|| Error::invalid("vision feature level overflow"))?;
        let mut total = 0u64;
        for item in media.items() {
            let (t, h, w) = item.grid;
            let tokens = t
                .checked_mul(h)
                .and_then(|n| n.checked_mul(w))
                .ok_or_else(|| Error::invalid("vision grid overflow"))?;
            if tokens == 0 || !tokens.is_multiple_of(unit) {
                return Err(Error::invalid("vision grid not divisible by merge unit"));
            }
            let rows = tokens / unit;
            let bytes = rows
                .checked_mul(self.encoder.out_hidden_size)
                .and_then(|n| n.checked_mul(F32_BYTES))
                .and_then(|n| n.checked_mul(levels))
                .ok_or_else(|| Error::invalid("vision media footprint overflow"))?;
            total = total
                .checked_add(bytes as u64)
                .ok_or_else(|| Error::invalid("vision media footprint overflow"))?;
        }
        Ok(total)
    }

    /// Encode one preprocessed patch buffer on Metal into merged visual embeddings and any
    /// declared deepstack feature tensors.
    ///
    /// # Errors
    /// Rejects mismatched patch counts/grids or Metal command execution failures.
    pub(super) fn encode_pixels(
        &self,
        gpu: &MetalDevice,
        grid: (usize, usize, usize),
        pixels: &[f32],
    ) -> Result<MetalMediaEncoding> {
        let (temporal, height, width) = grid;
        let tokens = temporal
            .checked_mul(height)
            .and_then(|n| n.checked_mul(width))
            .ok_or_else(|| Error::invalid("vision patch grid overflow"))?;
        let patch_dim = self
            .encoder
            .in_channels
            .checked_mul(self.encoder.temporal_patch_size)
            .and_then(|n| n.checked_mul(self.encoder.patch_size))
            .and_then(|n| n.checked_mul(self.encoder.patch_size))
            .ok_or_else(|| Error::invalid("vision patch width overflow"))?;
        let expected = tokens
            .checked_mul(patch_dim)
            .ok_or_else(|| Error::invalid("vision pixel count overflow"))?;
        if tokens == 0 || pixels.len() != expected {
            return Err(Error::invalid("vision patch input shape mismatch"));
        }
        let unit = merge_unit(&self.encoder)?;
        if !tokens.is_multiple_of(unit) {
            return Err(Error::invalid(
                "vision token count must divide by spatial merge unit",
            ));
        }
        let merged_rows = tokens / unit;
        let frame_tokens = height
            .checked_mul(width)
            .ok_or_else(|| Error::invalid("vision frame token overflow"))?;
        let hidden = self.encoder.hidden_size;
        let head = head_dim(&self.encoder)?;
        let taps = position_taps(grid, &self.encoder)?;
        let pos_values = gather_positions(&self.pos_table, &self.encoder, &taps)?;
        let (cos_vals, sin_vals) = axial_rope_tables(&self.encoder, grid, tokens, head)?;

        autoreleasepool(|| {
            let patch_buf = gpu.upload(pixels)?;
            let pos_buf = gpu.upload(&pos_values)?;
            let cos_buf = gpu.upload(&cos_vals)?;
            let sin_buf = gpu.upload(&sin_vals)?;
            let dummy = gpu.zeros(1)?;
            let tables = build_frame_tables(gpu, temporal, frame_tokens)?;

            let command = gpu.queue.new_command_buffer().to_owned();
            let projected = gpu.zeros(tokens * hidden)?;
            let biased = gpu.zeros(tokens * hidden)?;
            let embedded = gpu.zeros(tokens * hidden)?;

            self.encode_patch_stem(
                gpu, &command, &patch_buf, &pos_buf, &projected, &biased, &embedded, &dummy,
                &tables, tokens, patch_dim, hidden,
            )?;

            let body_ctx = GraphExecCtx {
                gpu,
                command: &command,
                dummy: &dummy,
                tables: &tables,
                rows: tokens,
                runs: temporal,
                rope: Some((&cos_buf, &sin_buf)),
            };
            let (body_out, taps_out) = self.run_graph(
                &body_ctx,
                &self.graphs.body,
                &embedded,
                &self.graphs.deepstack_tensors,
            )?;

            let (normed_rows, _) =
                self.run_graph(&body_ctx, &self.graphs.merger_norm, &body_out, &[])?;

            let merge_ctx = GraphExecCtx {
                gpu,
                command: &command,
                dummy: &dummy,
                tables: &tables,
                rows: merged_rows,
                runs: 1,
                rope: None,
            };
            // Spatial-merge-block ordering means reshaping [tokens, hidden] -> [merged_rows, merged]
            // is a zero-copy view of the same buffer.
            let (embeddings, _) =
                self.run_graph(&merge_ctx, &self.graphs.merger_mlp, &normed_rows, &[])?;

            let mut features = Vec::with_capacity(self.graphs.deepstack_mergers.len());
            for (tap_buf, merger_graph) in taps_out.iter().zip(&self.graphs.deepstack_mergers) {
                let (feat, _) = self.run_graph(&merge_ctx, merger_graph, tap_buf, &[])?;
                features.push(feat);
            }

            command.commit();
            command.wait_until_completed();
            if command.status() == MTLCommandBufferStatus::Error {
                return Err(Error::new(
                    ErrorCode::Backend,
                    "Metal vision encoder command buffer failed",
                ));
            }
            Ok(MetalMediaEncoding {
                embeddings,
                features,
                rows: merged_rows,
            })
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Encodes linear patch projection, bias add, and learned position sum on one command buffer"
    )]
    fn encode_patch_stem(
        &self,
        gpu: &MetalDevice,
        command: &CommandBufferRef,
        patches: &Buffer,
        positions: &Buffer,
        projected: &Buffer,
        biased: &Buffer,
        embedded: &Buffer,
        dummy: &Buffer,
        tables: &FrameTables,
        tokens: usize,
        patch_dim: usize,
        hidden: usize,
    ) -> Result<()> {
        let proj_w = self.weight("patch_embed.proj.weight")?;
        let proj_b = self.weight("patch_embed.proj.bias")?;
        let span = RowSpan {
            rows: u32_size(tokens)?,
            first_row: 0,
            runs: 1,
        };
        let row_tables = tables.as_row_tables();
        let proj_args = LinearArgs {
            inputs: u32_size(patch_dim)?,
            outputs: u32_size(hidden)?,
            encodings: StorageEncoding::pack(&[StorageEncoding::F32, StorageEncoding::F32])?,
        };
        let (pipeline, words, groups, threads) = linear(proj_args)?;
        let dispatch = if threads > 0 {
            Dispatch::grouped(pipeline, &words, groups as usize, threads)?
        } else {
            Dispatch::new(pipeline, &words, groups as usize)?
        };
        encode_single(
            gpu,
            command,
            &dispatch,
            &[patches, proj_w],
            dummy,
            projected,
            row_tables,
            span,
        )?;
        let bias_args = BiasArgs {
            width: u32_size(hidden)?,
            encodings: StorageEncoding::pack(&[StorageEncoding::F32, StorageEncoding::F32])?,
        };
        let bias_dispatch = Dispatch::new(Pipeline::Bias, &bias_args.words(), hidden)?;
        encode_single(
            gpu,
            command,
            &bias_dispatch,
            &[projected, proj_b],
            dummy,
            biased,
            row_tables,
            span,
        )?;
        let add_args = BinaryArgs {
            width: u32_size(hidden)?,
            function: BinaryFunction::Add.code(),
        };
        let add_dispatch = Dispatch::new(Pipeline::Binary, &add_args.words(), hidden)?;
        encode_single(
            gpu,
            command,
            &add_dispatch,
            &[biased, positions],
            dummy,
            embedded,
            row_tables,
            span,
        )
    }

    fn run_graph(
        &self,
        ctx: &GraphExecCtx<'_>,
        graph: &DataflowGraph,
        input: &Buffer,
        taps: &[TensorId],
    ) -> Result<(Buffer, Vec<Buffer>)> {
        let specs: BTreeMap<TensorId, &TensorSpec> =
            graph.tensors.iter().map(|spec| (spec.id, spec)).collect();
        let mut buffers: BTreeMap<TensorId, Buffer> = BTreeMap::new();
        for spec in &graph.tensors {
            match &spec.storage {
                TensorStorage::Weight { slot } => {
                    buffers.insert(spec.id, self.weight(slot)?.clone());
                }
                TensorStorage::Activation if buffers.is_empty() || Some(spec.id) == graph.input => {
                    buffers.insert(spec.id, input.clone());
                }
                _ => {}
            }
        }
        if let Some(input_id) = graph.input {
            buffers.insert(input_id, input.clone());
        }
        let span = RowSpan {
            rows: u32_size(ctx.rows)?,
            first_row: 0,
            runs: u32_size(ctx.runs)?,
        };
        for node in &graph.nodes {
            encode_graph_node(ctx, node, &specs, &mut buffers, span)?;
        }
        let out_id = graph
            .hidden
            .ok_or_else(|| Error::invariant("vision graph missing hidden output"))?;
        let out = buffers
            .get(&out_id)
            .cloned()
            .ok_or_else(|| Error::invariant("vision graph output buffer missing"))?;
        let mut tapped = Vec::with_capacity(taps.len());
        for tap_id in taps {
            tapped.push(
                buffers
                    .get(tap_id)
                    .cloned()
                    .ok_or_else(|| Error::invariant("vision deepstack tap buffer missing"))?,
            );
        }
        Ok((out, tapped))
    }

    fn weight(&self, slot: &str) -> Result<&Buffer> {
        self.weights
            .get(slot)
            .ok_or_else(|| Error::invalid(format!("missing vision weight slot {slot}")))
    }

    /// Encode all items of `plan` into one contiguous GPU embedding buffer (and optional
    /// deepstack feature buffers) for chunked multimodal prefill.
    ///
    /// # Errors
    /// Rejects non-patch media inputs, malformed spans, or Metal execution failures.
    pub(super) fn encode_plan(
        &self,
        gpu: &MetalDevice,
        plan: &MediaPlan,
        imported: &ImportedModel,
        want_mrope: bool,
    ) -> Result<SequenceMedia> {
        let layout = media_plan_layout(plan, imported)?;
        if layout.spans.len() != plan.items().len() {
            return Err(Error::invalid("media layout does not cover every item"));
        }
        let hidden = self.encoder.out_hidden_size;
        let levels = self.encoder.deepstack_layers.len();
        let mut spans = Vec::with_capacity(plan.items().len());
        let mut bases = Vec::with_capacity(plan.items().len());
        let mut encoded_items = Vec::with_capacity(plan.items().len());
        let mut total_rows = 0usize;
        for item in plan.items() {
            let encoded = self.encode_item(gpu, item)?;
            bases.push(total_rows);
            spans.push(item.span.clone());
            total_rows = total_rows
                .checked_add(encoded.rows)
                .ok_or_else(|| Error::invalid("media token count overflow"))?;
            if encoded.features.len() != levels {
                return Err(Error::invalid("vision deepstack feature count mismatch"));
            }
            encoded_items.push(encoded);
        }
        let embeddings = gpu.zeros(total_rows * hidden)?;
        let mut features = Vec::with_capacity(levels);
        for _ in 0..levels {
            features.push(gpu.zeros(total_rows * hidden)?);
        }
        let command = gpu.queue.new_command_buffer().to_owned();
        for (base, item) in bases.iter().zip(&encoded_items) {
            MetalDevice::copy_range(
                &command,
                &item.embeddings,
                0,
                &embeddings,
                base * hidden,
                item.rows * hidden,
            )?;
            for (dst, src) in features.iter().zip(&item.features) {
                MetalDevice::copy_range(&command, src, 0, dst, base * hidden, item.rows * hidden)?;
            }
        }
        command.commit();
        command.wait_until_completed();
        if command.status() == MTLCommandBufferStatus::Error {
            return Err(Error::new(
                ErrorCode::Backend,
                "Metal media packing command buffer failed",
            ));
        }
        let mrope_positions = if want_mrope && let Some(positions) = &layout.positions {
            let mut words = Vec::with_capacity(positions.len() * mrope::ROTARY_AXES);
            for &[t, h, w] in positions {
                words.push(u32_size(t)?);
                words.push(u32_size(h)?);
                words.push(u32_size(w)?);
            }
            Some(gpu.upload_indices(&words)?)
        } else {
            None
        };
        Ok(SequenceMedia {
            embeddings,
            features,
            spans,
            bases,
            mrope_positions,
            next_rotary: layout.next_rotary,
            prompt_len: plan.prompt().len(),
            hidden,
        })
    }

    fn encode_item(&self, gpu: &MetalDevice, item: &MediaItem) -> Result<MetalMediaEncoding> {
        match &item.pixels {
            MediaPixels::Patches(pixels) => self.encode_pixels(gpu, item.grid, pixels),
            MediaPixels::Image(_) | MediaPixels::EncodedImage(_) | MediaPixels::Segments(_) => {
                Err(Error::unsupported(
                    "Metal vision encoder currently accepts preprocessed patch tensors",
                ))
            }
        }
    }
}

impl SequenceMedia {
    /// Copy any visual embedding rows overlapping `chunk` into `embed_out`.
    pub(super) fn inject_embeddings(
        &self,
        command: &CommandBufferRef,
        chunk: Range<usize>,
        embed_out: &Buffer,
    ) -> Result<()> {
        for (span, &base) in self.spans.iter().zip(&self.bases) {
            let start = span.start.max(chunk.start);
            let end = span.end.min(chunk.end);
            if start >= end {
                continue;
            }
            let count = end - start;
            let src_row = base + (start - span.start);
            let dst_row = start - chunk.start;
            MetalDevice::copy_range(
                command,
                &self.embeddings,
                src_row * self.hidden,
                embed_out,
                dst_row * self.hidden,
                count * self.hidden,
            )?;
        }
        Ok(())
    }

    /// Stage any deepstack feature rows for `level` overlapping `chunk` into a fresh chunk-sized
    /// buffer, returning `Some(buffer)` when at least one row overlaps.
    pub(super) fn stage_feature(
        &self,
        gpu: &MetalDevice,
        command: &CommandBufferRef,
        level: usize,
        chunk: Range<usize>,
    ) -> Result<Option<Buffer>> {
        let Some(src) = self.features.get(level) else {
            return Ok(None);
        };
        let mut any = false;
        let out = gpu.zeros(chunk.len() * self.hidden)?;
        for (span, &base) in self.spans.iter().zip(&self.bases) {
            let start = span.start.max(chunk.start);
            let end = span.end.min(chunk.end);
            if start >= end {
                continue;
            }
            any = true;
            let count = end - start;
            let src_row = base + (start - span.start);
            let dst_row = start - chunk.start;
            MetalDevice::copy_range(
                command,
                src,
                src_row * self.hidden,
                &out,
                dst_row * self.hidden,
                count * self.hidden,
            )?;
        }
        Ok(any.then_some(out))
    }
}

fn encode_graph_node(
    ctx: &GraphExecCtx<'_>,
    node: &TensorNode,
    specs: &BTreeMap<TensorId, &TensorSpec>,
    buffers: &mut BTreeMap<TensorId, Buffer>,
    span: RowSpan,
) -> Result<()> {
    let out_width = tensor_width(specs, node.outputs.first())?;
    match &node.op {
        TensorOp::LayerNorm { epsilon } => {
            encode_layernorm_node(ctx, node, buffers, out_width, *epsilon, span)
        }
        TensorOp::Linear => {
            let in_width = tensor_width(specs, node.inputs.first())?;
            encode_linear_node(ctx, node, buffers, in_width, out_width, span)
        }
        TensorOp::Bias => encode_bias_node(ctx, node, buffers, out_width, span),
        TensorOp::Split { widths, .. } => encode_split_node(ctx, node, buffers, widths, span),
        TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            scale,
            bidirectional: true,
            ..
        } => encode_attention_node(
            ctx,
            node,
            buffers,
            (*query_heads, *kv_heads, *head_dim, *scale, out_width),
            span,
        ),
        TensorOp::Add => encode_add_node(ctx, node, buffers, out_width, span),
        TensorOp::GeluTanh | TensorOp::GeluErf | TensorOp::Silu => {
            encode_unary_node(ctx, node, buffers, out_width, span)
        }
        other => Err(Error::unsupported(format!(
            "unsupported vision graph op: {other:?}"
        ))),
    }
}

fn encode_layernorm_node(
    ctx: &GraphExecCtx<'_>,
    node: &TensorNode,
    buffers: &mut BTreeMap<TensorId, Buffer>,
    out_width: usize,
    epsilon: f32,
    span: RowSpan,
) -> Result<()> {
    let x = lookup_buf(buffers, node.inputs.first())?;
    let w = lookup_buf(buffers, node.inputs.get(1))?;
    let b = lookup_buf(buffers, node.inputs.get(2))?;
    let out = ctx.gpu.zeros(ctx.rows * out_width)?;
    let (groups, threads) = norm_groups(u32_size(out_width)?, u32_size(out_width)?);
    let args = LayerNormArgs {
        width: u32_size(out_width)?,
        epsilon,
        encodings: StorageEncoding::pack(&[
            StorageEncoding::F32,
            StorageEncoding::F32,
            StorageEncoding::F32,
        ])?,
    };
    let dispatch = Dispatch::grouped(Pipeline::LayerNorm, &args.words(), groups as usize, threads)?;
    encode_single(
        ctx.gpu,
        ctx.command,
        &dispatch,
        &[x, w, b],
        ctx.dummy,
        &out,
        ctx.tables.as_row_tables(),
        span,
    )?;
    buffers.insert(node.outputs[0], out);
    Ok(())
}

fn encode_linear_node(
    ctx: &GraphExecCtx<'_>,
    node: &TensorNode,
    buffers: &mut BTreeMap<TensorId, Buffer>,
    in_width: usize,
    out_width: usize,
    span: RowSpan,
) -> Result<()> {
    let x = lookup_buf(buffers, node.inputs.first())?;
    let w = lookup_buf(buffers, node.inputs.get(1))?;
    let out = ctx.gpu.zeros(ctx.rows * out_width)?;
    let args = LinearArgs {
        inputs: u32_size(in_width)?,
        outputs: u32_size(out_width)?,
        encodings: StorageEncoding::pack(&[StorageEncoding::F32, StorageEncoding::F32])?,
    };
    let (pipeline, words, groups, threads) = linear(args)?;
    let dispatch = if threads > 0 {
        Dispatch::grouped(pipeline, &words, groups as usize, threads)?
    } else {
        Dispatch::new(pipeline, &words, groups as usize)?
    };
    encode_single(
        ctx.gpu,
        ctx.command,
        &dispatch,
        &[x, w],
        ctx.dummy,
        &out,
        ctx.tables.as_row_tables(),
        span,
    )?;
    buffers.insert(node.outputs[0], out);
    Ok(())
}

fn encode_bias_node(
    ctx: &GraphExecCtx<'_>,
    node: &TensorNode,
    buffers: &mut BTreeMap<TensorId, Buffer>,
    out_width: usize,
    span: RowSpan,
) -> Result<()> {
    let x = lookup_buf(buffers, node.inputs.first())?;
    let b = lookup_buf(buffers, node.inputs.get(1))?;
    let out = ctx.gpu.zeros(ctx.rows * out_width)?;
    let args = BiasArgs {
        width: u32_size(out_width)?,
        encodings: StorageEncoding::pack(&[StorageEncoding::F32, StorageEncoding::F32])?,
    };
    let dispatch = Dispatch::new(Pipeline::Bias, &args.words(), out_width)?;
    encode_single(
        ctx.gpu,
        ctx.command,
        &dispatch,
        &[x, b],
        ctx.dummy,
        &out,
        ctx.tables.as_row_tables(),
        span,
    )?;
    buffers.insert(node.outputs[0], out);
    Ok(())
}

fn encode_add_node(
    ctx: &GraphExecCtx<'_>,
    node: &TensorNode,
    buffers: &mut BTreeMap<TensorId, Buffer>,
    out_width: usize,
    span: RowSpan,
) -> Result<()> {
    let a = lookup_buf(buffers, node.inputs.first())?;
    let b = lookup_buf(buffers, node.inputs.get(1))?;
    let out = ctx.gpu.zeros(ctx.rows * out_width)?;
    let args = BinaryArgs {
        width: u32_size(out_width)?,
        function: BinaryFunction::Add.code(),
    };
    let dispatch = Dispatch::new(Pipeline::Binary, &args.words(), out_width)?;
    encode_single(
        ctx.gpu,
        ctx.command,
        &dispatch,
        &[a, b],
        ctx.dummy,
        &out,
        ctx.tables.as_row_tables(),
        span,
    )?;
    buffers.insert(node.outputs[0], out);
    Ok(())
}

fn encode_unary_node(
    ctx: &GraphExecCtx<'_>,
    node: &TensorNode,
    buffers: &mut BTreeMap<TensorId, Buffer>,
    out_width: usize,
    span: RowSpan,
) -> Result<()> {
    let x = lookup_buf(buffers, node.inputs.first())?;
    let out = ctx.gpu.zeros(ctx.rows * out_width)?;
    let function = match node.op {
        TensorOp::GeluTanh => UnaryFunction::GeluTanh,
        TensorOp::GeluErf => UnaryFunction::GeluErf,
        _ => UnaryFunction::Silu,
    };
    let args = UnaryArgs {
        width: u32_size(out_width)?,
        function: function.code(),
    };
    let dispatch = Dispatch::new(Pipeline::Unary, &args.words(), out_width)?;
    encode_single(
        ctx.gpu,
        ctx.command,
        &dispatch,
        &[x],
        ctx.dummy,
        &out,
        ctx.tables.as_row_tables(),
        span,
    )?;
    buffers.insert(node.outputs[0], out);
    Ok(())
}

fn encode_split_node(
    ctx: &GraphExecCtx<'_>,
    node: &TensorNode,
    buffers: &mut BTreeMap<TensorId, Buffer>,
    widths: &[usize],
    span: RowSpan,
) -> Result<()> {
    if widths.len() != QKV_SPLITS || node.outputs.len() != QKV_SPLITS {
        return Err(Error::invalid("vision split must produce Q, K, and V"));
    }
    let source_width: usize = widths.iter().sum();
    let x = lookup_buf(buffers, node.inputs.first())?.clone();
    let mut offset = 0usize;
    for (&out_id, &part) in node.outputs.iter().zip(widths) {
        let out = ctx.gpu.zeros(ctx.rows * part)?;
        let args = SplitArgs {
            width: u32_size(part)?,
            source_width: u32_size(source_width)?,
            offset: u32_size(offset)?,
            part_width: u32_size(part)?,
        };
        let dispatch = Dispatch::new(Pipeline::Split, &args.words(), part)?;
        encode_single(
            ctx.gpu,
            ctx.command,
            &dispatch,
            &[&x],
            ctx.dummy,
            &out,
            ctx.tables.as_row_tables(),
            span,
        )?;
        buffers.insert(out_id, out);
        offset += part;
    }
    Ok(())
}

fn encode_attention_node(
    ctx: &GraphExecCtx<'_>,
    node: &TensorNode,
    buffers: &mut BTreeMap<TensorId, Buffer>,
    params: (usize, usize, usize, Option<f32>, usize),
    span: RowSpan,
) -> Result<()> {
    let (query_heads, kv_heads, head, scale, out_width) = params;
    let q = lookup_buf(buffers, node.inputs.first())?;
    let k = lookup_buf(buffers, node.inputs.get(1))?;
    let v = lookup_buf(buffers, node.inputs.get(2))?;
    let (q_in, k_in) = if let Some((cos_buf, sin_buf)) = ctx.rope {
        let q_rot = ctx.gpu.zeros(ctx.rows * out_width)?;
        let k_rot = ctx.gpu.zeros(ctx.rows * out_width)?;
        let pairs = query_heads * (head / 2);
        let rope_args = VisionRopeArgs {
            width: u32_size(out_width)?,
            head_dim: u32_size(head)?,
        };
        let dispatch = Dispatch::new(Pipeline::VisionRope, &rope_args.words(), pairs)?;
        encode_single(
            ctx.gpu,
            ctx.command,
            &dispatch,
            &[q, cos_buf, sin_buf],
            ctx.dummy,
            &q_rot,
            ctx.tables.as_row_tables(),
            span,
        )?;
        encode_single(
            ctx.gpu,
            ctx.command,
            &dispatch,
            &[k, cos_buf, sin_buf],
            ctx.dummy,
            &k_rot,
            ctx.tables.as_row_tables(),
            span,
        )?;
        (q_rot, k_rot)
    } else {
        (q.clone(), k.clone())
    };
    let out = ctx.gpu.zeros(ctx.rows * out_width)?;
    let attn_args = BidirectionalAttentionArgs {
        width: u32_size(out_width)?,
        query_heads: u32_size(query_heads)?,
        kv_heads: u32_size(kv_heads)?,
        head_dim: u32_size(head)?,
        window: 0,
        scale: scale.unwrap_or_else(|| default_scale(head)),
    };
    let dispatch = Dispatch::grouped(
        Pipeline::BidirectionalAttention,
        &attn_args.words(),
        query_heads,
        BIDIR_ATTENTION_SIMDGROUPS * SIMD_LANES,
    )?;
    encode_single(
        ctx.gpu,
        ctx.command,
        &dispatch,
        &[&q_in, &k_in, v],
        ctx.dummy,
        &out,
        ctx.tables.as_row_tables(),
        span,
    )?;
    buffers.insert(node.outputs[0], out);
    Ok(())
}

struct FrameTables {
    pages: Buffer,
    rows: Buffer,
    runs: Buffer,
}

impl FrameTables {
    fn as_row_tables(&self) -> RowTables<'_> {
        RowTables {
            pages: Bound::whole(&self.pages),
            rows: Bound::whole(&self.rows),
            runs: Bound::whole(&self.runs),
        }
    }
}

struct GraphExecCtx<'a> {
    gpu: &'a MetalDevice,
    command: &'a CommandBufferRef,
    dummy: &'a Buffer,
    tables: &'a FrameTables,
    rows: usize,
    runs: usize,
    rope: Option<(&'a Buffer, &'a Buffer)>,
}

fn read_f32_tensor(
    package: &mut QuantizedPackage,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<u8>> {
    let source = package.source(name)?;
    if source.shape != expected_shape {
        return Err(Error::invalid(format!(
            "vision tensor {name} shape {:?} != expected {expected_shape:?}",
            source.shape
        )));
    }
    let raw = package.read(&source, u64::MAX)?;
    convert_float_bytes(&raw, source.dtype)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Head dimensions are small exact integers"
)]
fn default_scale(head_dim: usize) -> f32 {
    (head_dim as f32).sqrt().recip()
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "RoPE angles are evaluated in f64 and stored as f32"
)]
fn axial_rope_tables(
    encoder: &ModalityEncoder,
    grid: (usize, usize, usize),
    tokens: usize,
    head: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let ids = position_ids(grid, encoder)?;
    let freqs = rope_frequencies(encoder)?;
    let half = head / 2;
    if !half.is_multiple_of(2) || half / 2 > freqs.len() {
        return Err(Error::invalid("vision RoPE axis geometry mismatch"));
    }
    let mut cos_vals = vec![1.0_f32; tokens * head];
    let mut sin_vals = vec![0.0_f32; tokens * head];
    for (token, id) in ids.iter().enumerate() {
        for lane in 0..half {
            let (axis, freq_idx) = if lane < half / 2 {
                (id[0], lane)
            } else {
                (id[1], lane - half / 2)
            };
            let angle = f64::from(axis) * f64::from(freqs[freq_idx]);
            let c = angle.cos() as f32;
            let s = angle.sin() as f32;
            let base = token * head;
            cos_vals[base + lane] = c;
            sin_vals[base + lane] = s;
            cos_vals[base + half + lane] = c;
            sin_vals[base + half + lane] = s;
        }
    }
    Ok((cos_vals, sin_vals))
}

fn build_frame_tables(
    gpu: &MetalDevice,
    temporal: usize,
    frame_tokens: usize,
) -> Result<FrameTables> {
    let total = temporal
        .checked_mul(frame_tokens)
        .ok_or_else(|| Error::invalid("vision frame table overflow"))?;
    let mut row_words = Vec::with_capacity(total * RowInfo::WORDS);
    let mut run_words = Vec::with_capacity(temporal * RunInfo::WORDS);
    for frame in 0..temporal {
        let first = frame * frame_tokens;
        run_words.extend_from_slice(
            &RunInfo {
                first_row: u32_size(first)?,
                rows: u32_size(frame_tokens)?,
            }
            .words(),
        );
        for offset in 0..frame_tokens {
            row_words.extend_from_slice(
                &RowInfo {
                    position: u32_size(offset)?,
                    token: 0,
                    pages: 0,
                    run: u32_size(frame)?,
                }
                .words(),
            );
        }
    }
    Ok(FrameTables {
        pages: gpu.upload_indices(&[0])?,
        rows: gpu.upload_indices(&row_words)?,
        runs: gpu.upload_indices(&run_words)?,
    })
}

fn tensor_width(specs: &BTreeMap<TensorId, &TensorSpec>, id: Option<&TensorId>) -> Result<usize> {
    let spec = id
        .and_then(|tid| specs.get(tid))
        .ok_or_else(|| Error::invariant("vision tensor spec missing"))?;
    spec.elements()
}

fn lookup_buf<'a>(
    buffers: &'a BTreeMap<TensorId, Buffer>,
    id: Option<&TensorId>,
) -> Result<&'a Buffer> {
    id.and_then(|tid| buffers.get(tid))
        .ok_or_else(|| Error::invariant("vision tensor buffer missing"))
}

#[expect(
    clippy::too_many_arguments,
    reason = "Encodes one standalone Metal compute dispatch into an existing command buffer"
)]
fn encode_single(
    gpu: &MetalDevice,
    command: &CommandBufferRef,
    dispatch: &Dispatch,
    inputs: &[&Buffer],
    dummy: &Buffer,
    output: &Buffer,
    tables: RowTables<'_>,
    span: RowSpan,
) -> Result<()> {
    let mut padded: [&metal::BufferRef; INPUT_SLOTS] = [dummy; INPUT_SLOTS];
    for (slot, buf) in inputs.iter().enumerate() {
        padded[slot] = buf;
    }
    let encoder = command.new_compute_command_encoder();
    let result = gpu.encode(
        encoder,
        dispatch,
        &Bindings {
            inputs: &padded,
            state: Bound::whole(dummy),
            output,
            dummy,
            tables,
        },
        span,
    );
    encoder.end_encoding();
    result
}
