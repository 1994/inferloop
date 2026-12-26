//! Exact BF16 output-head greedy selection via INT8 Cauchy-Schwarz pruning, plus fused
//! block-draft INT8 top-k candidate extraction.
//!
//! At model load time, large BF16 `lm_head` matrices are quantized once on the GPU to per-row
//! symmetric offset-INT8 (`u8 = q + 128`) together with each row's exact F64 residual L2 norm
//! `||w_i - q_i * s_i||_2`. During plain-greedy decode (`1..=8` rows), Pass 1 scans the INT8
//! matrix at half the BF16 bandwidth, tracks the running maximum lower bound, and records rows
//! whose Cauchy-Schwarz upper bound meets that bound. Pass 2 evaluates only the surviving rows
//! in exact BF16 -> F32 arithmetic (falling back to a full exact BF16 scan on overflow), so the
//! selected token matches full BF16 greedy selection bit-for-bit including lowest-ID tie-breaking
//! and non-finite rejection.
use crate::buffers::buffer;
use crate::device::asynchronous::block_on;
use crate::device::{ColdPath, CudaDevice, device_error as error};
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::resident::ProgramWeights;
use crate::resident::extent::{bytes_of, elements};

use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    Buffer, LMHEAD_MAX_BATCH_ROWS, LMHEAD_MAX_SURVIVORS, LmHeadExactScratch, LmHeadIndexBuffers,
    Recording,
};
use infer_ir::{DataflowGraph, TensorOp};
use std::sync::Arc;
use std::time::Instant;

/// Minimum vocabulary size before building the INT8 `lm_head` pruning index pays off.
const MIN_INDEX_VOCAB: usize = 65_536;
/// Required column multiple for the vectorized INT8 `lm_head` kernels.
const INDEX_COLUMN_MULTIPLE: usize = 128;
/// Bytes per `f32` metadata element (`scales` and `res_norm`).
const F32_BYTES: u64 = 4;

/// Resident INT8 index over a model's BF16 `lm_head` weight, shared by target greedy readouts
/// and an attached block draft.
pub struct ExactLmHeadIndex {
    pub weight_id: TensorId,
    pub vocab: usize,
    pub columns: usize,
    pub weight: Allocation<bf16>,
    pub codes: Allocation<u8>,
    pub scales: Allocation<f32>,
    pub res_norm: Allocation<f32>,
}

impl ExactLmHeadIndex {
    /// Device bytes occupied by the auxiliary INT8 codes, scales, and residual norms (excluding
    /// the shared BF16 `lm_head` weight).
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        let codes = (self.vocab as u64).saturating_mul(self.columns as u64);
        let vectors = (self.vocab as u64)
            .saturating_mul(2)
            .saturating_mul(F32_BYTES);
        codes.saturating_add(vectors)
    }

    /// Borrow all device buffers of this index for kernel recording.
    /// # Errors
    /// Fails if any underlying device buffer cannot be borrowed.
    pub fn buffers(&self) -> Result<LmHeadIndexBuffers<'_>> {
        Ok(LmHeadIndexBuffers {
            codes: buffer(&self.codes)?,
            scales: buffer(&self.scales)?,
            res_norm: buffer(&self.res_norm)?,
            weight: buffer(&self.weight)?,
            vocab: self.vocab,
            columns: self.columns,
        })
    }

    /// Build the index for `graph`'s BF16 `lm_head` when the shape qualifies and device memory
    /// leaves sufficient headroom for KV caches.
    /// # Errors
    /// Propagates CUDA allocation or quantization kernel errors.
    pub fn try_build(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        memory_budget: Option<u64>,
    ) -> Result<Option<Arc<Self>>> {
        let Some((weight_id, weight, vocab, columns)) = find_dense_lm_head(graph, weights) else {
            return Ok(None);
        };
        if vocab < MIN_INDEX_VOCAB || !columns.is_multiple_of(INDEX_COLUMN_MULTIPLE) {
            return Ok(None);
        }
        let needed = (vocab as u64)
            .saturating_mul(columns as u64)
            .saturating_add((vocab as u64).saturating_mul(2 * F32_BYTES));
        let (_, total) = device.memory_info(ColdPath::loading())?;
        let allocatable = device.allocatable_memory_bytes(ColdPath::loading())?;
        let used = total.saturating_sub(allocatable);
        let remaining =
            memory_budget.map_or(allocatable, |limit| limit.min(total).saturating_sub(used));
        let headroom = device.profile()?.lm_head_index_headroom_bytes();
        if remaining < needed.saturating_add(headroom) {
            tracing::info!(
                target: "infer::load",
                vocab,
                columns,
                index_bytes = needed,
                remaining_vram_bytes = remaining,
                headroom_bytes = headroom,
                "skipping INT8 exact lm_head index to preserve VRAM headroom"
            );
            return Ok(None);
        }
        let started = Instant::now();
        let Some(index) = Self::from_weight(device, weight_id, weight, vocab, columns)? else {
            return Ok(None);
        };
        tracing::info!(
            target: "infer::load",
            vocab,
            columns,
            index_bytes = index.bytes(),
            elapsed_ms = started.elapsed().as_millis(),
            "exact BF16 lm_head INT8 index built"
        );
        Ok(Some(Arc::new(index)))
    }

    /// Build an index directly from a resident BF16 weight allocation.
    /// # Errors
    /// Rejects mismatched extents and propagates CUDA failures.
    pub(crate) fn from_weight(
        device: &CudaDevice,
        weight_id: TensorId,
        weight: Allocation<bf16>,
        vocab: usize,
        columns: usize,
    ) -> Result<Option<Self>> {
        let elements = vocab
            .checked_mul(columns)
            .ok_or_else(|| Error::invalid("lm_head index element count overflow"))?;
        if weight.len() != elements || !columns.is_multiple_of(INDEX_COLUMN_MULTIPLE) {
            return Ok(None);
        }
        let runtime = device.runtime();
        let codes = runtime.zeros::<u8>(elements)?;
        let scales = runtime.zeros::<f32>(vocab)?;
        let res_norm = runtime.zeros::<f32>(vocab)?;
        let index = Self {
            weight_id,
            vocab,
            columns,
            weight,
            codes,
            scales,
            res_norm,
        };
        let kernels = device.kernels();
        let mut recorded = false;
        let graph = device.tile().capture(|scope| {
            recorded = kernels
                .projection
                .quantize_lm_head_int8(scope, index.buffers()?)
                .map_err(error)?;
            Ok(())
        })?;
        if !recorded {
            return Ok(None);
        }
        block_on(device.tile().run(graph.launch()))?;
        Ok(Some(index))
    }
}

/// Buffers of the pruning scratch.
const EXACT_BUFFERS: usize = 5;
/// Statistics kept of each hidden row.
const HIDDEN_STATISTICS: usize = 2;

/// Per-graph pruning scratch owned by a `TokenReadout` using [`ExactLmHeadIndex`].
pub(in crate::resident) struct ExactLmHeadScratch {
    rows: usize,
    x_stats: Allocation<f32>,
    max_lb_bits: Allocation<u32>,
    surv_count: Allocation<i32>,
    surv_ids: Allocation<i32>,
    surv_ubs: Allocation<f32>,
    index: Arc<ExactLmHeadIndex>,
}

impl ExactLmHeadScratch {
    /// Elements of each four-byte buffer: hidden statistics, lower bounds, survivor counts,
    /// survivor rows and their upper bounds.
    fn extents(rows: usize) -> Result<[usize; EXACT_BUFFERS]> {
        let survivors = elements(&[rows, LMHEAD_MAX_SURVIVORS])?;
        let stats = elements(&[rows, HIDDEN_STATISTICS])?;
        Ok([stats, rows, rows, survivors, survivors])
    }

    /// Device bytes of the scratch a `rows`-lane graph with these weights may hold, zero when
    /// its readout cannot take the pruned head.
    /// # Errors
    /// Rejects a size past the byte range.
    pub(in crate::resident) fn required_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        rows: usize,
    ) -> Result<u64> {
        let prunes = rows <= LMHEAD_MAX_BATCH_ROWS
            && weights
                .exact_lm_head
                .as_ref()
                .is_some_and(|index| matches_hidden_lm_head(graph, index));
        if prunes {
            bytes_of::<u32>(Self::extents(rows)?)
        } else {
            Ok(0)
        }
    }

    /// Allocate pruning scratch for `rows` (`1..=8`) batch rows.
    /// # Errors
    /// Rejects unsupported row counts and propagates CUDA allocation failures.
    pub(in crate::resident) fn new(
        device: &CudaDevice,
        rows: usize,
        index: Arc<ExactLmHeadIndex>,
    ) -> Result<Self> {
        if !(1..=LMHEAD_MAX_BATCH_ROWS).contains(&rows) {
            return Err(Error::invalid("exact lm_head readout row count"));
        }
        let runtime = device.runtime();
        let [stats, bounds, counts, ids, uppers] = Self::extents(rows)?;
        Ok(Self {
            rows,
            x_stats: runtime.zeros(stats)?,
            max_lb_bits: runtime.zeros(bounds)?,
            surv_count: runtime.zeros(counts)?,
            surv_ids: runtime.zeros(ids)?,
            surv_ubs: runtime.zeros(uppers)?,
            index,
        })
    }

    /// Record exact greedy selection from `hidden` (`[rows, columns]`) into `tokens` (`[rows, 2]`).
    /// # Errors
    /// Propagates kernel recording failures or returns `Ok(false)` when unsupported.
    pub(in crate::resident) fn record(
        &self,
        device: &CudaDevice,
        scope: &Recording<'_>,
        hidden: Buffer<'_, f32>,
        tokens: Buffer<'_, i32>,
    ) -> Result<bool> {
        let scratch = LmHeadExactScratch {
            x_stats: buffer(&self.x_stats)?,
            max_lb_bits: buffer(&self.max_lb_bits)?,
            surv_count: buffer(&self.surv_count)?,
            surv_ids: buffer(&self.surv_ids)?,
            surv_ubs: buffer(&self.surv_ubs)?,
        };
        device
            .kernels()
            .projection
            .exact_greedy_lm_head(
                scope,
                tokens,
                hidden,
                self.rows,
                self.index.buffers()?,
                scratch,
            )
            .map_err(error)
    }
}

/// Returns `(weight_id, allocation, vocab, columns)` when `graph.logits` is produced by a single
/// BF16 `TensorOp::Linear` projection.
fn find_dense_lm_head(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
) -> Option<(TensorId, Allocation<bf16>, usize, usize)> {
    let logits_id = graph.logits?;
    let node = graph.nodes.iter().find(|n| n.outputs == [logits_id])?;
    if node.op != TensorOp::Linear || node.inputs.len() != 2 {
        return None;
    }
    let weight_id = node.inputs[1];
    let projection = weights.projections.get(&weight_id)?;
    let dense = projection.dense()?;
    let [vocab, columns] = projection.shape();
    Some((weight_id, dense.allocation().clone(), vocab, columns))
}

/// Returns `true` when `graph.logits` is produced by a single `TensorOp::Linear` whose activation
/// input is `graph.hidden` and whose weight matches `index.weight_id`.
pub fn matches_hidden_lm_head(graph: &DataflowGraph, index: &ExactLmHeadIndex) -> bool {
    let (Some(logits_id), Some(hidden_id)) = (graph.logits, graph.hidden) else {
        return false;
    };
    graph.nodes.iter().any(|node| {
        node.op == TensorOp::Linear
            && node.outputs == [logits_id]
            && node.inputs == [hidden_id, index.weight_id]
    })
}
