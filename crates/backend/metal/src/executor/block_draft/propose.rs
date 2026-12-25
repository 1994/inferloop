//! Command-buffer encoding for block-draft target-feature ingestion and block proposal.
use super::super::forward::{linear, norm_groups};
use super::weights::{CONV_PLANES, DraftGeometry, DraftLayer, EncodedMatrix};
use super::{MetalBlockDraft, SequenceRing, TOP_BLOCK, TOP_THREADS, u32_size};
use crate::constants::{MMA_DEPTH, SIMD_LANES};
use crate::device::{Bindings, Bound, Dispatch, MetalDevice, Pipeline, RowTables};
use infer_core::{Error, ErrorCode, Result, StateId};
use infer_kernel_api::abi::{
    DraftAddNormArgs, DraftBlockAttnArgs, DraftConvArgs, DraftRingStoreArgs, DraftSelectWalkArgs,
    DraftTopFinishArgs, DraftTopPartialArgs, EmbeddingArgs, GatedProductArgs, LinearArgs, NormArgs,
    RopeArgs, RowInfo, RowSpan, StorageEncoding, UnaryFunction,
};
use metal::{
    Buffer, BufferRef, CommandBufferRef, ComputeCommandEncoderRef, MTLCommandBufferStatus,
};

struct PassCtx<'a> {
    gpu: &'a MetalDevice,
    encoder: &'a ComputeCommandEncoderRef,
    dummy: &'a Buffer,
    row_info: &'a Buffer,
    span: RowSpan,
}

impl PassCtx<'_> {
    fn encode(
        &self,
        dispatch: &Dispatch,
        inputs: &[&Buffer],
        state: &Buffer,
        output: &Buffer,
    ) -> Result<()> {
        let dummy_bound = Bound::whole(self.dummy);
        let input_refs: Vec<&BufferRef> = inputs.iter().map(|b| &***b).collect();
        self.gpu.encode(
            self.encoder,
            dispatch,
            &Bindings {
                inputs: &input_refs,
                state: Bound::whole(state),
                output,
                dummy: self.dummy,
                tables: RowTables {
                    pages: dummy_bound,
                    rows: Bound::whole(self.row_info),
                    runs: dummy_bound,
                },
            },
            self.span,
        )
    }
}

fn linear_dispatch(inputs: usize, outputs: usize, encoding: StorageEncoding) -> Result<Dispatch> {
    let inputs_u32 = u32_size(inputs)?;
    let outputs_u32 = u32_size(outputs)?;
    let args = LinearArgs {
        inputs: inputs_u32,
        outputs: outputs_u32,
        encodings: StorageEncoding::pack(&[StorageEncoding::F32, encoding])?,
    };
    let (pipeline, words, groups, threads) = linear(args)?;
    let dispatch = if threads > 0 {
        Dispatch::grouped(pipeline, &words, groups as usize, threads)?
    } else {
        Dispatch::new(pipeline, &words, groups as usize)?
    }
    .with_columns(outputs);
    let aligned_mma = u64::from(inputs_u32).is_multiple_of(MMA_DEPTH);
    if !aligned_mma {
        return Ok(dispatch);
    }
    let matrix = match pipeline {
        Pipeline::LinearBlocks(enc) => Some(Pipeline::LinearMatrix(enc)),
        Pipeline::LinearVectorF32 => Some(Pipeline::LinearMatrix(StorageEncoding::F32)),
        Pipeline::LinearVectorBf16 => Some(Pipeline::LinearMatrix(StorageEncoding::Bf16)),
        Pipeline::LinearVectorF16 => Some(Pipeline::LinearMatrix(StorageEncoding::F16)),
        _ => None,
    };
    matrix.map_or(Ok(dispatch), |m| dispatch.with_matrix(m))
}

fn rms_norm_dispatch(width: usize, group: usize, epsilon: f32) -> Result<Dispatch> {
    let width_u32 = u32_size(width)?;
    let group_u32 = u32_size(group)?;
    let (groups, threads) = norm_groups(width_u32, group_u32);
    let args = NormArgs {
        width: width_u32,
        head_dim: group_u32,
        epsilon,
        offset: 0.0,
        encodings: StorageEncoding::pack(&[StorageEncoding::F32, StorageEncoding::F32])?,
    };
    Dispatch::grouped(Pipeline::Norm, &args.words(), groups as usize, threads)
}

fn rope_dispatch(heads: usize, head_dim: usize, theta: f32) -> Result<Dispatch> {
    let width = u32_size(heads * head_dim)?;
    let dim = u32_size(head_dim)?;
    let args = RopeArgs {
        width,
        head_dim: dim,
        rotary_dim: dim,
        theta,
    };
    Dispatch::new(Pipeline::Rope, &args.words(), heads * head_dim.div_ceil(2))
}

fn ring_store_dispatch(heads: usize, head_dim: usize, ring_rows: usize) -> Result<Dispatch> {
    let args = DraftRingStoreArgs {
        heads: u32_size(heads)?,
        head_dim: u32_size(head_dim)?,
        ring_rows: u32_size(ring_rows)?,
    };
    Dispatch::new(Pipeline::DraftRingStore, &args.words(), heads * head_dim)
}

fn conv_dispatch(g: DraftGeometry, side: u32) -> Result<Dispatch> {
    let args = DraftConvArgs {
        hidden: u32_size(g.hidden)?,
        group_size: u32_size(g.group_size)?,
        groups: u32_size(g.groups)?,
        block: u32_size(g.block)?,
        side,
        coeff_stride: u32_size(CONV_PLANES * g.groups)?,
    };
    Dispatch::new(Pipeline::DraftConv, &args.words(), g.hidden)
}

fn add_norm_dispatch(g: DraftGeometry) -> Result<Dispatch> {
    let width = u32_size(g.hidden)?;
    let (_, threads) = norm_groups(width, width);
    let args = DraftAddNormArgs {
        width,
        epsilon: g.epsilon,
    };
    Dispatch::grouped(Pipeline::DraftAddNorm, &args.words(), 1, threads)
}

fn project(
    ctx: &PassCtx<'_>,
    input: &Buffer,
    weight: &EncodedMatrix,
    out: &Buffer,
    dims: (usize, usize),
) -> Result<()> {
    let dispatch = linear_dispatch(dims.0, dims.1, weight.encoding)?;
    ctx.encode(&dispatch, &[input, &weight.buffer], ctx.dummy, out)
}

fn write_row_info(buffer: &Buffer, tokens: &[u32], start_pos: usize) -> Result<()> {
    let mut words = Vec::with_capacity(tokens.len() * RowInfo::WORDS);
    for (idx, &token) in tokens.iter().enumerate() {
        let info = RowInfo {
            position: u32_size(start_pos + idx)?,
            token,
            pages: 0,
            run: 0,
        };
        words.extend_from_slice(&info.words());
    }
    MetalDevice::write_indices_range_idle(buffer, 0, &words)
}

impl MetalBlockDraft {
    /// Encode ingestion of `rows` target feature rows into `state`'s draft rings.
    ///
    /// Expects `features` to hold `[rows, hidden]` F32 rows starting at position `start_pos`.
    pub(in super::super) fn encode_ingest(
        &mut self,
        gpu: &MetalDevice,
        command: &CommandBufferRef,
        dummy: &Buffer,
        state: StateId,
        features: &Buffer,
        range: (usize, usize),
    ) -> Result<()> {
        let (start_pos, rows) = range;
        if rows == 0 {
            return Ok(());
        }
        let g = self.weights.geometry;
        let max_rows = self.scratch.ingest_capacity;
        if rows > max_rows {
            return Err(Error::invalid("block-draft ingest rows exceed scratch"));
        }
        let zeros = vec![0u32; rows];
        write_row_info(&self.scratch.ingest_row_info, &zeros, start_pos)?;
        let ring = self
            .rings
            .get_mut(&state)
            .ok_or_else(|| Error::invariant("block-draft ring missing for state"))?;
        let encoder = command.new_compute_command_encoder();
        let ctx = PassCtx {
            gpu,
            encoder,
            dummy,
            row_info: &self.scratch.ingest_row_info,
            span: RowSpan {
                rows: u32_size(rows)?,
                first_row: 0,
                runs: 1,
            },
        };
        let norm_hidden = rms_norm_dispatch(g.hidden, g.hidden, g.epsilon)?;
        let norm_k = rms_norm_dispatch(g.kv_heads * g.head_dim, g.head_dim, g.epsilon)?;
        let rope_k = rope_dispatch(g.kv_heads, g.head_dim, g.rope_theta)?;
        let store_kv = ring_store_dispatch(g.kv_heads, g.head_dim, g.ring_rows)?;
        let kv_width = g.kv_heads * g.head_dim;
        let result = (|| {
            ctx.encode(
                &norm_hidden,
                &[features, &self.weights.hidden_norm],
                dummy,
                &self.scratch.ingest_normed,
            )?;
            for (idx, layer) in self.weights.layers.iter().enumerate() {
                project(
                    &ctx,
                    &self.scratch.ingest_normed,
                    &layer.k,
                    &self.scratch.ingest_k,
                    (g.hidden, kv_width),
                )?;
                project(
                    &ctx,
                    &self.scratch.ingest_normed,
                    &layer.v,
                    &self.scratch.ingest_v,
                    (g.hidden, kv_width),
                )?;
                ctx.encode(
                    &norm_k,
                    &[&self.scratch.ingest_k, &layer.k_norm],
                    dummy,
                    &self.scratch.ingest_k_normed,
                )?;
                ctx.encode(
                    &rope_k,
                    &[&self.scratch.ingest_k_normed],
                    dummy,
                    &self.scratch.ingest_k_rot,
                )?;
                ctx.encode(
                    &store_kv,
                    &[&self.scratch.ingest_k_rot],
                    dummy,
                    &ring.keys[idx],
                )?;
                ctx.encode(
                    &store_kv,
                    &[&self.scratch.ingest_v],
                    dummy,
                    &ring.values[idx],
                )?;
            }
            Ok(())
        })();
        encoder.end_encoding();
        result?;
        ring.context_len = start_pos + rows;
        Ok(())
    }

    /// Propose one full draft block `[anchor, cand_1, ..., cand_{block-1}]` on Metal.
    pub(in super::super) fn propose(
        &self,
        gpu: &MetalDevice,
        dummy: &Buffer,
        state: StateId,
        anchor: u32,
        base_pos: usize,
    ) -> Result<Vec<u32>> {
        let g = self.weights.geometry;
        let mut tokens = vec![g.mask_token; g.block];
        tokens[0] = anchor;
        write_row_info(&self.scratch.propose_row_info, &tokens, base_pos)?;
        let command = gpu.queue.new_command_buffer().to_owned();
        let encoder = command.new_compute_command_encoder();
        let result = self.encode_propose(gpu, encoder, dummy, state, anchor, base_pos);
        encoder.end_encoding();
        result?;
        command.commit();
        command.wait_until_completed();
        if command.status() == MTLCommandBufferStatus::Error {
            return Err(Error::new(
                ErrorCode::Backend,
                "Metal block-draft propose command buffer failed",
            ));
        }
        let mut raw_words = vec![0.0f32; g.block];
        MetalDevice::read_into_idle(&self.scratch.tokens, 0, &mut raw_words)?;
        let out: Vec<u32> = raw_words.into_iter().map(f32::to_bits).collect();
        if out.iter().any(|&tok| (tok as usize) >= g.vocab) {
            return Err(Error::invariant("block-draft proposed token out of range"));
        }
        Ok(out)
    }

    fn encode_propose(
        &self,
        gpu: &MetalDevice,
        encoder: &ComputeCommandEncoderRef,
        dummy: &Buffer,
        state: StateId,
        anchor: u32,
        base_pos: usize,
    ) -> Result<()> {
        let g = self.weights.geometry;
        let ring = self
            .rings
            .get(&state)
            .ok_or_else(|| Error::invariant("block-draft ring missing for propose"))?;
        let ctx = PassCtx {
            gpu,
            encoder,
            dummy,
            row_info: &self.scratch.propose_row_info,
            span: RowSpan {
                rows: u32_size(g.block)?,
                first_row: 0,
                runs: 1,
            },
        };
        let embed_args = EmbeddingArgs {
            width: u32_size(g.hidden)?,
            encodings: StorageEncoding::pack(&[self.weights.embedding.encoding])?,
        };
        let embed = Dispatch::new(Pipeline::Embedding, &embed_args.words(), g.hidden)?;
        ctx.encode(
            &embed,
            &[&self.weights.embedding.buffer],
            dummy,
            &self.scratch.stream[0],
        )?;
        let init_norm = rms_norm_dispatch(g.hidden, g.hidden, g.epsilon)?;
        ctx.encode(
            &init_norm,
            &[&self.scratch.stream[0], &self.weights.layers[0].input_norm],
            dummy,
            &self.scratch.normed,
        )?;
        for (idx, layer) in self.weights.layers.iter().enumerate() {
            let next_norm = self
                .weights
                .layers
                .get(idx + 1)
                .map_or(&self.weights.norm, |next| &next.input_norm);
            self.encode_layer(&ctx, ring, layer, idx, 0, next_norm, base_pos)?;
        }
        self.encode_candidates(&ctx, anchor)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Coordinates one block-draft decoder layer across attention, conv, and MLP scratch"
    )]
    fn encode_layer(
        &self,
        ctx: &PassCtx<'_>,
        ring: &SequenceRing,
        layer: &DraftLayer,
        idx: usize,
        current: usize,
        next_norm: &Buffer,
        base_pos: usize,
    ) -> Result<()> {
        let g = self.weights.geometry;
        let (res, next) = (
            &self.scratch.stream[current],
            &self.scratch.stream[1 - current],
        );
        let add_norm = add_norm_dispatch(g)?;
        self.encode_attention(ctx, ring, layer, idx, res, next, base_pos, &add_norm)?;
        self.encode_mlp(ctx, layer, next, res, next_norm, &add_norm)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Coordinates one block-draft attention sub-block with pre/post grouped convolutions"
    )]
    fn encode_attention(
        &self,
        ctx: &PassCtx<'_>,
        ring: &SequenceRing,
        layer: &DraftLayer,
        idx: usize,
        res: &Buffer,
        next: &Buffer,
        base_pos: usize,
        add_norm: &Dispatch,
    ) -> Result<()> {
        let g = self.weights.geometry;
        let q_width = g.heads * g.head_dim;
        let coeff_width = CONV_PLANES * g.groups;
        project(
            ctx,
            &self.scratch.normed,
            &layer.attention_conv.projection,
            &self.scratch.coefficients,
            (g.hidden, coeff_width),
        )?;
        ctx.encode(
            &conv_dispatch(g, 0)?,
            &[
                &self.scratch.normed,
                &self.scratch.coefficients,
                &layer.attention_conv.base,
            ],
            ctx.dummy,
            &self.scratch.conv,
        )?;
        self.encode_qkv_store(ctx, ring, layer, idx)?;
        let attn_args = DraftBlockAttnArgs {
            kv_heads: u32_size(g.kv_heads)?,
            group: u32_size(g.heads / g.kv_heads)?,
            head_dim: u32_size(g.head_dim)?,
            block: u32_size(g.block)?,
            ring_rows: u32_size(g.ring_rows)?,
            window: u32_size(g.window)?,
            causal: u32::from(g.causal),
            base: u32_size(base_pos)?,
        };
        let attn = Dispatch::grouped(
            Pipeline::DraftBlockAttn,
            &attn_args.words(),
            g.heads,
            SIMD_LANES,
        )?;
        ctx.encode(
            &attn,
            &[&self.scratch.q_rot, &ring.keys[idx], &ring.values[idx]],
            ctx.dummy,
            &self.scratch.attn,
        )?;
        project(
            ctx,
            &self.scratch.attn,
            &layer.o,
            &self.scratch.proj,
            (q_width, g.hidden),
        )?;
        ctx.encode(
            &conv_dispatch(g, 1)?,
            &[
                &self.scratch.proj,
                &self.scratch.coefficients,
                &layer.attention_conv.base,
            ],
            ctx.dummy,
            &self.scratch.conv,
        )?;
        ctx.encode(
            add_norm,
            &[res, &self.scratch.conv, &layer.post_norm],
            next,
            &self.scratch.normed,
        )
    }

    fn encode_qkv_store(
        &self,
        ctx: &PassCtx<'_>,
        ring: &SequenceRing,
        layer: &DraftLayer,
        idx: usize,
    ) -> Result<()> {
        let g = self.weights.geometry;
        let q_width = g.heads * g.head_dim;
        let kv_width = g.kv_heads * g.head_dim;
        project(
            ctx,
            &self.scratch.conv,
            &layer.q,
            &self.scratch.q,
            (g.hidden, q_width),
        )?;
        project(
            ctx,
            &self.scratch.conv,
            &layer.k,
            &self.scratch.k,
            (g.hidden, kv_width),
        )?;
        project(
            ctx,
            &self.scratch.conv,
            &layer.v,
            &self.scratch.v,
            (g.hidden, kv_width),
        )?;
        ctx.encode(
            &rms_norm_dispatch(q_width, g.head_dim, g.epsilon)?,
            &[&self.scratch.q, &layer.q_norm],
            ctx.dummy,
            &self.scratch.q_normed,
        )?;
        ctx.encode(
            &rms_norm_dispatch(kv_width, g.head_dim, g.epsilon)?,
            &[&self.scratch.k, &layer.k_norm],
            ctx.dummy,
            &self.scratch.k_normed,
        )?;
        ctx.encode(
            &rope_dispatch(g.heads, g.head_dim, g.rope_theta)?,
            &[&self.scratch.q_normed],
            ctx.dummy,
            &self.scratch.q_rot,
        )?;
        ctx.encode(
            &rope_dispatch(g.kv_heads, g.head_dim, g.rope_theta)?,
            &[&self.scratch.k_normed],
            ctx.dummy,
            &self.scratch.k_rot,
        )?;
        let store_kv = ring_store_dispatch(g.kv_heads, g.head_dim, g.ring_rows)?;
        ctx.encode(
            &store_kv,
            &[&self.scratch.k_rot],
            ctx.dummy,
            &ring.keys[idx],
        )?;
        ctx.encode(&store_kv, &[&self.scratch.v], ctx.dummy, &ring.values[idx])
    }

    fn encode_mlp(
        &self,
        ctx: &PassCtx<'_>,
        layer: &DraftLayer,
        residual: &Buffer,
        next: &Buffer,
        next_norm: &Buffer,
        add_norm: &Dispatch,
    ) -> Result<()> {
        let g = self.weights.geometry;
        let coeff_width = CONV_PLANES * g.groups;
        project(
            ctx,
            &self.scratch.normed,
            &layer.mlp_conv.projection,
            &self.scratch.coefficients,
            (g.hidden, coeff_width),
        )?;
        ctx.encode(
            &conv_dispatch(g, 0)?,
            &[
                &self.scratch.normed,
                &self.scratch.coefficients,
                &layer.mlp_conv.base,
            ],
            ctx.dummy,
            &self.scratch.conv,
        )?;
        project(
            ctx,
            &self.scratch.conv,
            &layer.gate,
            &self.scratch.gate,
            (g.hidden, g.intermediate),
        )?;
        project(
            ctx,
            &self.scratch.conv,
            &layer.up,
            &self.scratch.up,
            (g.hidden, g.intermediate),
        )?;
        let gated_args = GatedProductArgs {
            width: u32_size(g.intermediate)?,
            activation: UnaryFunction::Silu.code(),
        };
        let gated = Dispatch::new(Pipeline::GatedProduct, &gated_args.words(), g.intermediate)?;
        ctx.encode(
            &gated,
            &[&self.scratch.gate, &self.scratch.up],
            ctx.dummy,
            &self.scratch.activated,
        )?;
        project(
            ctx,
            &self.scratch.activated,
            &layer.down,
            &self.scratch.proj,
            (g.intermediate, g.hidden),
        )?;
        ctx.encode(
            &conv_dispatch(g, 1)?,
            &[
                &self.scratch.proj,
                &self.scratch.coefficients,
                &layer.mlp_conv.base,
            ],
            ctx.dummy,
            &self.scratch.conv,
        )?;
        ctx.encode(
            add_norm,
            &[residual, &self.scratch.conv, next_norm],
            next,
            &self.scratch.normed,
        )
    }

    fn encode_candidates(&self, ctx: &PassCtx<'_>, anchor: u32) -> Result<()> {
        let g = self.weights.geometry;
        let blocks = g.vocab.div_ceil(TOP_BLOCK);
        project(
            ctx,
            &self.scratch.normed,
            &self.weights.head,
            &self.scratch.logits,
            (g.hidden, g.vocab),
        )?;
        project(
            ctx,
            &self.scratch.normed,
            &self.weights.selector,
            &self.scratch.selector,
            (g.hidden, g.rank),
        )?;
        let partial_args = DraftTopPartialArgs {
            vocab: u32_size(g.vocab)?,
            top_block: u32_size(TOP_BLOCK)?,
            top_k: u32_size(g.top_k)?,
            blocks: u32_size(blocks)?,
        };
        let partial = Dispatch::grouped(
            Pipeline::DraftTopPartial,
            &partial_args.words(),
            blocks,
            TOP_THREADS,
        )?;
        ctx.encode(
            &partial,
            &[&self.scratch.logits],
            &self.scratch.partial_ids,
            &self.scratch.partial_values,
        )?;
        let finish_args = DraftTopFinishArgs {
            merged: u32_size(blocks * g.top_k)?,
            top_k: u32_size(g.top_k)?,
        };
        let finish = Dispatch::grouped(
            Pipeline::DraftTopFinish,
            &finish_args.words(),
            1,
            TOP_THREADS,
        )?;
        ctx.encode(
            &finish,
            &[&self.scratch.partial_values, &self.scratch.partial_ids],
            &self.scratch.candidates,
            &self.scratch.unary,
        )?;
        let walk_args = DraftSelectWalkArgs {
            rank: u32_size(g.rank)?,
            top_k: u32_size(g.top_k)?,
            block: u32_size(g.block)?,
            anchor,
            pred_encoding: StorageEncoding::pack(&[self.weights.predecessor.encoding])?,
            succ_encoding: StorageEncoding::pack(&[self.weights.successor.encoding])?,
        };
        let walk = Dispatch::new(Pipeline::DraftSelectWalk, &walk_args.words(), 1)?;
        ctx.encode(
            &walk,
            &[
                &self.scratch.unary,
                &self.scratch.candidates,
                &self.scratch.selector,
                &self.weights.predecessor.buffer,
                &self.weights.successor.buffer,
            ],
            ctx.dummy,
            &self.scratch.tokens,
        )
    }
}
