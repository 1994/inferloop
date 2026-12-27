//! Block-pooled sparse indexed attention (`AttentionKind::Sparse`).
use super::{Capture, CaptureMode};
use crate::buffers::buffer;
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::device_error as error;
use crate::resident::arena::SlotMemory;
use crate::resident::dense_attention::SparseNode;
use crate::resident::weights::activation::ActivationDtype;
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    AppendBf16Buffers, AppendBuffers, Attention, Bf16, Buffer, KvCache, PrefillAppendPlan, Rows,
    SparseAttentionBuffers, SparseAttentionPlan,
};
use infer_ir::TensorNode;

type WidenedSparse<'a> = (
    Buffer<'a, f32>,
    Buffer<'a, f32>,
    Buffer<'a, f32>,
    Buffer<'a, f32>,
    Buffer<'a, f32>,
    Option<Buffer<'a, Bf16>>,
);

/// Build a [`SparseAttentionPlan`] over `rows` rows split evenly between `groups` sequences.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Head dim (<=256) and rope theta are bounded kernel parameters passed as f32"
)]
pub(in crate::resident) fn sparse_plan(
    sparse: SparseNode,
    scale: Option<f32>,
    rule: usize,
    (rows, groups): (usize, usize),
) -> SparseAttentionPlan {
    let spec = sparse.spec;
    let top_blocks = spec.budget / spec.compress_ratio.max(1);
    SparseAttentionPlan {
        rule,
        rows,
        groups,
        query_heads: sparse.query_heads,
        kv_heads: sparse.kv_heads,
        head_dim: sparse.head_dim,
        window: sparse.window.unwrap_or(0),
        attn_scale: scale.unwrap_or_else(|| 1.0 / (sparse.head_dim as f32).sqrt()),
        kv_block: KV_BLOCK_TOKENS,
        idx_heads: spec.query_heads,
        idx_dim: spec.head_dim,
        compress_ratio: spec.compress_ratio,
        top_blocks,
        rotary_dim: spec.rotary_dim,
        rope_theta: spec.rope_theta as f32,
        norm_eps: spec.norm_epsilon,
        norm_offset: spec.norm_offset,
    }
}

impl Capture<'_> {
    fn sparse_rows(&self) -> Result<(Rows, usize)> {
        match self.mode {
            CaptureMode::Flat | CaptureMode::Row(_) => Ok((Rows::Lanes, 1)),
            CaptureMode::Prefill => Ok((Rows::Prefill, self.arena.lanes())),
            _ => Err(Error::unsupported(
                "sparse attention records in flat, per-lane and prefill captures only",
            )),
        }
    }

    /// Append K/V to the main KV cache, update the sparse indexer's pooled key state,
    /// select top-k complete blocks and attend over selected blocks + incomplete tail.
    pub(super) fn record_sparse_attention(
        &mut self,
        node: &TensorNode,
        output: &SlotMemory,
        sparse: SparseNode,
        scale: Option<f32>,
        kv_id: TensorId,
    ) -> Result<()> {
        let (rows, row_count) = self.sparse_rows()?;
        self.with_attention_cache(
            kv_id,
            (sparse.kv_heads, sparse.head_dim),
            |capture, cache| {
                capture.sparse_over(node, output, (sparse, scale), cache, (rows, row_count))
            },
        )
    }

    fn sparse_over(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        (sparse, scale): (SparseNode, Option<f32>),
        cache: KvCache<'_>,
        (rows, row_count): (Rows, usize),
    ) -> Result<()> {
        let plan = sparse_plan(
            sparse,
            scale,
            usize::from(matches!(rows, Rows::Prefill)),
            (row_count, 1),
        );
        let sparse_id = sparse
            .index_state
            .ok_or_else(|| error("missing sparse-index state binding"))?;
        let sparse_state = self
            .states
            .get(&sparse_id)
            .ok_or_else(|| error("missing sparse-index state allocation"))?;
        let [k_raw_ring, k_pool] = sparse_state.as_slice() else {
            return Err(error("sparse-index state layout"));
        };
        let attention = &self.weights.kernels.attention;
        let bf16 = output.dtype() == ActivationDtype::Bf16;
        self.append_sparse_kv(attention.as_ref(), node, cache, (rows, row_count), bf16)?;
        let (selected_blocks, selected_counts, flashinfer_qsa) =
            self.attention.sparse_scratch(row_count, plan.top_blocks)?;
        let (out_buf, query_buf, q_idx_buf, k_idx_buf, k_norm_weight, out_bf16) = if bf16 {
            self.widen_sparse_inputs(node, output)?
        } else {
            (
                buffer(output)?,
                self.input_buffer(node.inputs[0])?,
                self.input_buffer(node.inputs[3])?,
                self.input_buffer(node.inputs[4])?,
                self.input_buffer(node.inputs[5])?,
                None,
            )
        };
        let buffers = SparseAttentionBuffers {
            out: out_buf,
            query: query_buf,
            cache,
            q_idx: q_idx_buf,
            k_idx_raw: k_idx_buf,
            k_norm_weight,
            k_raw_ring: buffer(k_raw_ring.f32()?)?,
            k_pool: buffer(k_pool.bf16()?)?,
            selected_blocks: buffer(selected_blocks)?,
            selected_counts: buffer(selected_counts)?,
            metadata: self.metadata,
            table: self.table,
            flashinfer_qsa,
        };
        self.weights
            .kernels
            .stream_residual
            .sparse_attention(self.scope, plan, buffers)
            .map_err(error)?;
        if let Some(target) = out_bf16 {
            return self
                .weights
                .kernels
                .projection
                .narrow_bf16(self.scope, target, out_buf)
                .map_err(error);
        }
        Ok(())
    }

    fn append_sparse_kv(
        &self,
        attention: &dyn Attention,
        node: &TensorNode,
        cache: KvCache<'_>,
        (rows, row_count): (Rows, usize),
        bf16: bool,
    ) -> Result<()> {
        if bf16 {
            let append = AppendBf16Buffers {
                cache,
                keys: self.input_buffer_bf16(node.inputs[1])?,
                values: self.input_buffer_bf16(node.inputs[2])?,
                metadata: self.metadata,
                table: self.table,
            };
            match rows {
                Rows::Lanes => attention.append_bf16(self.scope, append),
                Rows::Prefill => {
                    let cache_rows = cache
                        .rows()
                        .ok_or_else(|| error("attention cache layout"))?;
                    attention.append_prefill_bf16(
                        self.scope,
                        PrefillAppendPlan {
                            lanes: row_count,
                            rows: cache_rows,
                            block: KV_BLOCK_TOKENS,
                        },
                        append,
                    )
                }
            }
            .map_err(error)
        } else {
            let append = AppendBuffers {
                cache,
                keys: self.input_buffer(node.inputs[1])?,
                values: self.input_buffer(node.inputs[2])?,
                metadata: self.metadata,
                table: self.table,
            };
            match rows {
                Rows::Lanes => attention.append(self.scope, append),
                Rows::Prefill => {
                    let cache_rows = cache
                        .rows()
                        .ok_or_else(|| error("attention cache layout"))?;
                    attention.append_prefill(
                        self.scope,
                        PrefillAppendPlan {
                            lanes: row_count,
                            rows: cache_rows,
                            block: KV_BLOCK_TOKENS,
                        },
                        append,
                    )
                }
            }
            .map_err(error)
        }
    }

    fn widen_sparse_inputs<'a>(
        &'a self,
        node: &TensorNode,
        output: &'a SlotMemory,
    ) -> Result<WidenedSparse<'a>> {
        let out_bf16 = output.buffer_bf16().map_err(error)?;
        let query_bf16 = self.input_buffer_bf16(node.inputs[0])?;
        let q_idx_bf16 = self.input_buffer_bf16(node.inputs[3])?;
        let k_idx_bf16 = self.input_buffer_bf16(node.inputs[4])?;
        let norm_bf16 = if self.weights.constants.contains_key(&node.inputs[5]) {
            None
        } else {
            Some(self.input_buffer_bf16(node.inputs[5])?)
        };
        let [out_f32, query_f32, q_idx_f32, k_idx_f32, norm_f32] = self.arena.bridge_slices([
            out_bf16.len(),
            query_bf16.len(),
            q_idx_bf16.len(),
            k_idx_bf16.len(),
            norm_bf16.map_or(0, Buffer::len),
        ])?;
        let state_kernels = &self.weights.kernels.state;
        state_kernels
            .widen_bf16(self.scope, query_f32, query_bf16)
            .map_err(error)?;
        state_kernels
            .widen_bf16(self.scope, q_idx_f32, q_idx_bf16)
            .map_err(error)?;
        state_kernels
            .widen_bf16(self.scope, k_idx_f32, k_idx_bf16)
            .map_err(error)?;
        let k_norm_weight = if let Some(buf) = norm_bf16 {
            state_kernels
                .widen_bf16(self.scope, norm_f32, buf)
                .map_err(error)?;
            norm_f32
        } else {
            self.input_buffer(node.inputs[5])?
        };
        Ok((
            out_f32,
            query_f32,
            q_idx_f32,
            k_idx_f32,
            k_norm_weight,
            Some(out_bf16),
        ))
    }
}
