//! Device tensors retained by the draft engine, before any graph is captured.
use super::head;
use super::weights::{DraftWeights, Geometry};
use super::{
    DRAFT_MMA_SPLIT_SCRATCH_WIDTH, KEY_TILE, PROMPT_ROWS, ROW_FIELDS, ROW_TILE, SLOT_FIELDS,
    TOP_BLOCK, context_parts, context_rows, drawn_len, exact_topk_id_elements, split_plan,
};
use crate::resident::planning::draft_quote::DraftQuote;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{MAX_DENSE_SEGMENT_ROWS, PARTIAL_SCALARS};
use std::collections::BTreeSet;

/// K, V, normalized K and rotated K retained by ingestion and proposal.
const KV_BUFFERS: usize = 4;
/// Two residual streams, normalized input, and projected output.
const COMMON_HIDDEN_BUFFERS: usize = 4;
/// Query, normalized query, rotated query and attention output.
const QUERY_BUFFERS: usize = 4;
/// Two convolution sides, each with two tap coefficient vectors.
const COEFFICIENT_BUFFERS: usize = 4;
/// Gate, up and activated MLP outputs.
const MLP_BUFFERS: usize = 3;
/// Pair of full-block buffers (`final_pre`, `pre_rms` or `pred_feat`, `pred_norm` or `partial_values`/`unary`).
const BUFFER_PAIR: usize = 2;
/// `pred_gate`, `msg`, and `gated` scratch tensors for exact transition scoring.
const SPINE_MSG_BUFFERS: usize = 3;
/// Anchor position skipped in `steps = block - 1`.
const ANCHOR_TOKENS: usize = 1;

/// Checked byte total of F32/I32 buffers, expressed as element-count factors.
fn buffers(shapes: impl IntoIterator<Item = Vec<usize>>) -> Result<u64> {
    shapes.into_iter().try_fold(0u64, |total, shape| {
        let bytes = shape
            .into_iter()
            .try_fold(size_of::<f32>() as u64, |n, dim| {
                n.checked_mul(dim as u64)
                    .ok_or_else(|| Error::invalid("block-draft buffer size overflow"))
            })?;
        total
            .checked_add(bytes)
            .ok_or_else(|| Error::invalid("block-draft buffer total overflow"))
    })
}

/// Vendor GEMM memory for projections reading `reductions` and writing `outputs`, each a
/// `(rows, width)` pair: one BF16 narrowing scratch per distinct input element count (the
/// engine's graphs share scratch of equal extent), plus the largest F32 output a warmup
/// briefly allocates.
fn vendor_bytes(reductions: &[(usize, usize)], outputs: &[(usize, usize)]) -> Result<u64> {
    let overflow = || Error::invalid("block-draft vendor size overflow");
    let elements = |&(rows, width): &(usize, usize)| rows.checked_mul(width).ok_or_else(overflow);
    let inputs = reductions
        .iter()
        .map(elements)
        .collect::<Result<BTreeSet<usize>>>()?;
    let scratch = inputs.into_iter().try_fold(0u64, |total, count| {
        count
            .checked_mul(size_of::<u16>())
            .and_then(|bytes| total.checked_add(bytes as u64))
            .ok_or_else(overflow)
    })?;
    let widest = outputs
        .iter()
        .map(elements)
        .try_fold(0usize, |widest, count| Ok::<_, Error>(widest.max(count?)))?;
    scratch
        .checked_add(buffers([vec![widest]])?)
        .ok_or_else(overflow)
}

/// Vendor GEMM memory of one proposal and verified ingestion of `slots` slots: every dense
/// projection the draft records, at each row count it records it.
fn pooled_vendor_bytes(g: &Geometry, slots: usize) -> Result<u64> {
    let overflow = || Error::invalid("block-draft vendor shape overflow");
    let rows = slots.checked_mul(g.block).ok_or_else(overflow)?;
    let query = g.heads.checked_mul(g.head_dim).ok_or_else(overflow)?;
    let conv = g
        .groups
        .checked_mul(COEFFICIENT_BUFFERS)
        .ok_or_else(overflow)?;
    let mut reductions = vec![(rows, g.hidden), (rows, query), (rows, g.intermediate)];
    let mut outputs = vec![
        (rows, query),
        (rows, kv_width(g)?),
        (rows, g.hidden),
        (rows, g.intermediate),
        (rows, conv),
        (rows, g.rank),
        // The target's head: a dense one runs through the vendor too.
        (rows, g.vocabulary),
    ];
    if let Some(ds) = g.spine {
        let steps = g.block.checked_sub(ANCHOR_TOKENS).ok_or_else(overflow)?;
        let step_rows = slots.checked_mul(steps).ok_or_else(overflow)?;
        let exact_rows = step_rows.checked_mul(g.top_k).ok_or_else(overflow)?;
        reductions.push((exact_rows, g.hidden));
        for spine_rows in [rows, step_rows, exact_rows] {
            for width in [ds.transfer_dim, ds.message_dim] {
                reductions.push((spine_rows, width));
            }
            for width in [ds.message_dim, g.hidden] {
                outputs.push((spine_rows, width));
            }
        }
    }
    vendor_bytes(&reductions, &outputs)?
        .checked_add(head::bytes(rows, g.hidden).ok_or_else(overflow)?)
        .ok_or_else(overflow)
}

/// K/V projection width of the draft's attention.
fn kv_width(g: &Geometry) -> Result<usize> {
    g.kv_heads
        .checked_mul(g.head_dim)
        .ok_or_else(|| Error::invalid("block-draft KV width overflow"))
}

/// Prompt/verified ingestion: metadata, normalized features, four KV projection buffers, and
/// optional BF16 MMA Split-K scratch for narrow batches (`2..=MAX_DENSE_SEGMENT_ROWS`).
pub(super) fn ingest_bytes(g: &Geometry, rows: usize) -> Result<u64> {
    let kv = g
        .kv_heads
        .checked_mul(g.head_dim)
        .ok_or_else(|| Error::invalid("block-draft KV width overflow"))?;
    let mut total = buffers([
        vec![2, rows],
        vec![rows, g.hidden],
        vec![KV_BUFFERS, rows, kv],
    ])?;
    if (2..=MAX_DENSE_SEGMENT_ROWS).contains(&rows) {
        total = total
            .checked_add(buffers([vec![rows, DRAFT_MMA_SPLIT_SCRATCH_WIDTH]])?)
            .ok_or_else(|| Error::invalid("block-draft MMA scratch overflow"))?;
    }
    Ok(total)
}

/// Key-tile-rounded row length of one sliding-window context ring.
fn ring_len(g: &Geometry) -> Result<usize> {
    g.window
        .checked_add(g.block)
        .and_then(|n| n.checked_add(KEY_TILE - 1))
        .map(|n| n / KEY_TILE * KEY_TILE)
        .ok_or_else(|| Error::invalid("block-draft ring length overflow"))
}

/// Device bytes occupied by one exported sliding-window ring snapshot (`K` and `V` in BF16).
pub(super) fn ring_snapshot_bytes(g: &Geometry, layers: usize) -> Result<u64> {
    let ring = ring_len(g)?;
    // K and V are BF16: together they occupy one F32 word per element.
    buffers([vec![layers, ring, g.kv_heads, g.head_dim]])
}

/// Rings plus prompt ingestion and its vendor GEMM memory, charged once before request admission.
pub(super) fn fixed_bytes(g: &Geometry, layers: usize, rings: usize) -> Result<u64> {
    let ring = ring_len(g)?;
    // K and V are BF16: together they occupy one F32 word per element.
    let bytes = buffers([
        vec![layers, rings, ring, g.kv_heads, g.head_dim],
        vec![PROMPT_ROWS, g.hidden],
    ])?;
    let vendor = vendor_bytes(&[(PROMPT_ROWS, g.hidden)], &[(PROMPT_ROWS, kv_width(g)?)])?;
    bytes
        .checked_add(ingest_bytes(g, PROMPT_ROWS)?)
        .and_then(|bytes| bytes.checked_add(vendor))
        .ok_or_else(|| Error::invalid("block-draft engine size overflow"))
}

/// Every proposal tensor, including narrow split-K partials. F32 and I32 are both four bytes.
pub(super) fn propose_bytes(g: &Geometry, slots: usize, multiprocessors: usize) -> Result<u64> {
    let rows = slots
        .checked_mul(g.block)
        .ok_or_else(|| Error::invalid("block-draft proposal rows overflow"))?;
    let query = g
        .heads
        .checked_mul(g.head_dim)
        .ok_or_else(|| Error::invalid("block-draft query width overflow"))?;
    let kv = g
        .kv_heads
        .checked_mul(g.head_dim)
        .ok_or_else(|| Error::invalid("block-draft KV width overflow"))?;
    let candidates = g
        .vocabulary
        .div_ceil(TOP_BLOCK)
        .checked_mul(g.top_k)
        .ok_or_else(|| Error::invalid("block-draft candidate size overflow"))?;
    let mut bytes = buffers([
        vec![ROW_FIELDS, rows],
        vec![SLOT_FIELDS, slots],
        vec![COMMON_HIDDEN_BUFFERS, rows, g.hidden],
        vec![QUERY_BUFFERS, rows, query],
        vec![KV_BUFFERS, rows, kv],
        vec![MLP_BUFFERS, rows, g.intermediate],
        vec![rows, g.vocabulary],
        vec![BUFFER_PAIR, rows, candidates],
        vec![BUFFER_PAIR, rows, g.top_k],
        vec![drawn_len(rows, g.top_k)],
    ])?;
    let variant_bytes = if let Some(ds) = g.spine {
        let steps = g
            .block
            .checked_sub(ANCHOR_TOKENS)
            .ok_or_else(|| Error::invalid("spine-draft block underflow"))?;
        let step_rows = slots
            .checked_mul(steps)
            .ok_or_else(|| Error::invalid("spine-draft step rows overflow"))?;
        let exact_rows = step_rows
            .checked_mul(g.top_k)
            .ok_or_else(|| Error::invalid("spine-draft exact rows overflow"))?;
        buffers([
            vec![BUFFER_PAIR, rows, g.hidden],
            vec![BUFFER_PAIR, rows, ds.transfer_dim],
            vec![step_rows, ds.transfer_dim],
            vec![BUFFER_PAIR, rows, ds.message_dim],
            vec![exact_rows, ds.transfer_dim],
            vec![SPINE_MSG_BUFFERS, exact_rows, ds.message_dim],
            vec![BUFFER_PAIR, exact_rows, ds.message_dim],
            vec![exact_rows, g.hidden],
            vec![BUFFER_PAIR, step_rows],
            vec![step_rows, g.top_k],
            vec![exact_rows, g.top_k],
        ])?
    } else {
        buffers([
            vec![rows, g.hidden],
            vec![COEFFICIENT_BUFFERS, rows, g.groups],
            vec![rows, g.rank],
        ])?
    };
    bytes = bytes
        .checked_add(variant_bytes)
        .ok_or_else(|| Error::invalid("block-draft proposal total overflow"))?;
    let shapes: BTreeSet<_> = [
        (query, g.hidden),
        (kv, g.hidden),
        (g.hidden, query),
        (g.hidden, g.intermediate),
    ]
    .into_iter()
    .collect();
    for (n, k) in shapes {
        if let Some((splits, _)) = split_plan(rows, n, k, multiprocessors) {
            bytes = bytes
                .checked_add(buffers([vec![splits, ROW_TILE, n]])?)
                .ok_or_else(|| Error::invalid("block-draft partial size overflow"))?;
        }
    }
    if (2..=MAX_DENSE_SEGMENT_ROWS).contains(&rows) {
        bytes = bytes
            .checked_add(buffers([vec![rows, DRAFT_MMA_SPLIT_SCRATCH_WIDTH]])?)
            .ok_or_else(|| Error::invalid("block-draft MMA scratch overflow"))?;
    }
    if let Some(len) = exact_topk_id_elements(rows, g.vocabulary, g.top_k) {
        bytes = bytes
            .checked_add(buffers([vec![len]])?)
            .ok_or_else(|| Error::invalid("block-draft exact top-k scratch overflow"))?;
    }
    if let Some(parts) = context_parts(g, slots, multiprocessors) {
        let rows = context_rows(g, slots, parts)
            .ok_or_else(|| Error::invalid("block-draft attention partials overflow"))?;
        bytes = bytes
            .checked_add(buffers([vec![rows, g.head_dim + PARTIAL_SCALARS]])?)
            .ok_or_else(|| Error::invalid("block-draft attention partials overflow"))?;
    }
    Ok(bytes)
}

/// One proposal and verified ingestion pair at a captured slot width, with the vendor GEMM memory
/// of their projections.
pub(super) fn pooled_bytes(g: &Geometry, slots: usize, multiprocessors: usize) -> Result<u64> {
    let vendor = pooled_vendor_bytes(g, slots)?;
    pooled_tensor_bytes(g, slots, multiprocessors)?
        .checked_add(vendor)
        .ok_or_else(|| Error::invalid("block-draft pool size overflow"))
}

/// The tensors [`pooled_bytes`] quotes, without the vendor GEMM memory.
pub(super) fn pooled_tensor_bytes(
    g: &Geometry,
    slots: usize,
    multiprocessors: usize,
) -> Result<u64> {
    let rows = slots
        .checked_mul(g.block)
        .ok_or_else(|| Error::invalid("block-draft ingestion rows overflow"))?;
    propose_bytes(g, slots, multiprocessors)?
        .checked_add(ingest_bytes(g, rows)?)
        .ok_or_else(|| Error::invalid("block-draft pool size overflow"))
}

impl DraftQuote for DraftWeights {
    fn fixed_bytes(&self, states: usize) -> Result<u64> {
        fixed_bytes(&self.geometry, self.layers.len(), states)
    }

    fn pooled_bytes(&self, slots: usize, multiprocessors: usize) -> Result<u64> {
        pooled_bytes(&self.geometry, slots, multiprocessors)
    }
}

/// Host-side test adapter quoting a block-draft [`Geometry`] through the production formulas.
#[cfg(test)]
pub struct GeometryQuote {
    pub geometry: Geometry,
    pub layers: usize,
}

#[cfg(test)]
impl DraftQuote for GeometryQuote {
    fn fixed_bytes(&self, states: usize) -> Result<u64> {
        fixed_bytes(&self.geometry, self.layers, states)
    }

    fn pooled_bytes(&self, slots: usize, multiprocessors: usize) -> Result<u64> {
        pooled_bytes(&self.geometry, slots, multiprocessors)
    }
}
