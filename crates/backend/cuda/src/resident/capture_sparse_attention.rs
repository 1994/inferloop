//! Block-pooled sparse indexed attention (`TensorOp::Attention { sparse: Some(..), .. }`).
use super::{
    arena::SlotMemory,
    buffers::{buffer, kv_cache},
    capture::{Capture, CaptureMode, error},
};
use crate::constants::KV_BLOCK_TOKENS;
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    AppendBuffers, KvCache, PrefillAppendPlan, Rows, SparseAttentionBuffers, SparseAttentionPlan,
};
use infer_ir::{TensorNode, TensorOp};

/// Build a [`SparseAttentionPlan`] from a sparse attention op, row rule, and row count.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Head dim (<=256) and rope theta are bounded kernel parameters passed as f32"
)]
pub(super) fn sparse_plan(op: &TensorOp, rule: usize, rows: usize) -> Result<SparseAttentionPlan> {
    let TensorOp::Attention {
        query_heads,
        kv_heads,
        head_dim,
        window,
        scale,
        sparse: Some(sparse),
        ..
    } = *op
    else {
        return Err(error("expected sparse attention"));
    };
    let top_blocks = sparse.budget / sparse.compress_ratio.max(1);
    Ok(SparseAttentionPlan {
        rule,
        rows,
        query_heads,
        kv_heads,
        head_dim,
        window: window.unwrap_or(0),
        attn_scale: scale.unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt()),
        kv_block: KV_BLOCK_TOKENS,
        idx_heads: sparse.query_heads,
        idx_dim: sparse.head_dim,
        compress_ratio: sparse.compress_ratio,
        top_blocks,
        rotary_dim: sparse.rotary_dim,
        rope_theta: sparse.rope_theta as f32,
        norm_eps: sparse.norm_epsilon,
        norm_offset: sparse.norm_offset,
    })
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
        kv_id: TensorId,
    ) -> Result<()> {
        let TensorOp::Attention {
            kv_heads,
            head_dim,
            sparse: Some(_),
            ..
        } = node.op
        else {
            return Err(error("expected sparse attention"));
        };
        let (rows, row_count) = self.sparse_rows()?;
        if let Some(state) = self.fp8_states.get(&kv_id).cloned() {
            let cache = state.cache(self.weights.kv_scales[&kv_id]);
            return self.sparse_over(node, output, cache, (rows, row_count));
        }
        let mut state = self
            .states
            .remove(&kv_id)
            .ok_or_else(|| error("missing attention state"))?;
        if state.len() != 2 {
            self.states.insert(kv_id, state);
            return Err(error("attention state layout"));
        }
        let cache_rows = state[0].len() / (kv_heads * head_dim).max(1);
        let keys = state
            .remove(0)
            .reshaped(vec![kv_heads, cache_rows, head_dim])
            .map_err(error)?;
        let values = state
            .remove(0)
            .reshaped(vec![kv_heads, cache_rows, head_dim])
            .map_err(error)?;
        let recorded = kv_cache((&keys, &values), kv_heads, head_dim, [1.0, 1.0])
            .and_then(|cache| self.sparse_over(node, output, cache, (rows, row_count)));
        state.push(keys);
        state.push(values);
        self.states.insert(kv_id, state);
        recorded
    }

    fn sparse_over(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        cache: KvCache<'_>,
        (rows, row_count): (Rows, usize),
    ) -> Result<()> {
        let plan = sparse_plan(
            &node.op,
            usize::from(matches!(rows, Rows::Prefill)),
            row_count,
        )?;
        let sparse_id = *node
            .states
            .get(1)
            .ok_or_else(|| error("missing sparse-index state binding"))?;
        let sparse_state = self
            .states
            .get(&sparse_id)
            .ok_or_else(|| error("missing sparse-index state allocation"))?;
        let [k_raw_ring, k_pool] = sparse_state.as_slice() else {
            return Err(error("sparse-index state layout"));
        };
        let append = AppendBuffers {
            cache,
            keys: self.input_buffer(node.inputs[1])?,
            values: self.input_buffer(node.inputs[2])?,
            metadata: self.metadata,
            table: self.table,
        };
        let attention = &self.weights.kernels.attention;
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
        .map_err(error)?;
        let (selected_blocks, selected_counts) =
            self.attention.sparse_scratch(row_count, plan.top_blocks)?;
        let buffers = SparseAttentionBuffers {
            out: buffer(output)?,
            query: self.input_buffer(node.inputs[0])?,
            cache,
            q_idx: self.input_buffer(node.inputs[3])?,
            k_idx_raw: self.input_buffer(node.inputs[4])?,
            k_norm_weight: self.input_buffer(node.inputs[5])?,
            k_raw_ring: buffer(k_raw_ring.f32()?)?,
            k_pool: buffer(k_pool.bf16()?)?,
            selected_blocks: buffer(selected_blocks)?,
            selected_counts: buffer(selected_counts)?,
            metadata: self.metadata,
            table: self.table,
        };
        self.weights
            .kernels
            .hyper_connection
            .sparse_attention(self.scope, plan, buffers)
            .map_err(error)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests;
