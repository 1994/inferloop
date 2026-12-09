//! Independent F64 scalar reference for block-pooled sparse causal attention.
//!
//! Used as the numerical oracle for CUDA sparse-attention kernels: validates both exact dense
//! equivalence within `budget` tokens and top-block + incomplete-tail selection beyond `budget`.
#![expect(
    clippy::cast_possible_truncation,
    reason = "The model stores F32 tensors; intermediate F64 accumulation is intentionally rounded back to F32 at this boundary"
)]
#![expect(
    clippy::cast_precision_loss,
    reason = "Head dimensions, block sizes, and token positions are small counts converted to floating-point factors"
)]
#![expect(
    clippy::suboptimal_flops,
    reason = "Separate multiply/add rounding matches the scalar rotary reference contract"
)]
use infer_core::{Error, Result};
use infer_ir::{SparseAttention, TensorOp};
use infer_state::physical::PhysicalTensor;

/// Per-layer scalar reference state for one sparse-attention indexer.
#[derive(Debug, Clone, Default)]
pub struct SparseIndexReference {
    /// Raw indexer keys appended at each token position `0..position`.
    pub raw_keys: Vec<Vec<f32>>,
    /// Pooled, RMS-normalized, and rotated block keys for complete blocks `0..n_complete`.
    pub pooled_keys: Vec<Vec<f32>>,
}

/// Execute one causal sparse-attention step against independent F64 scalar references.
///
/// `inputs` are `[q, k, v, q_idx, k_idx_raw, k_idx_norm_weight]`.
///
/// # Errors
/// Rejects malformed shapes, mismatched positions, or non-sparse attention ops.
pub fn reference_sparse_attention(
    op: &TensorOp,
    inputs: &[&[f32]],
    kv_state: &mut PhysicalTensor,
    index_state: &mut SparseIndexReference,
    position: usize,
) -> Result<Vec<Vec<f32>>> {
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
        return Err(Error::invalid("expected sparse attention operation"));
    };
    let PhysicalTensor::Kv { keys, values } = kv_state else {
        return Err(Error::invalid("sparse attention requires Kv state"));
    };
    let [q_all, k_row, v_row, q_idx, k_idx_raw, k_norm_weight] = inputs else {
        return Err(Error::invalid("sparse attention expects 6 inputs"));
    };
    validate_inputs(
        (query_heads, kv_heads, head_dim),
        sparse,
        (q_all, q_idx, k_idx_raw, k_norm_weight),
        (keys.rows, values.rows, index_state.raw_keys.len(), position),
    )?;

    keys.push(k_row)?;
    values.push(v_row)?;
    update_index_state(index_state, k_idx_raw, k_norm_weight, sparse, position);

    let selected = select_positions(q_idx, index_state, sparse, position, window);
    let attn_scale = scale.map_or_else(|| 1.0 / (head_dim as f64).sqrt(), f64::from);
    let mut out = vec![0.0_f32; query_heads * head_dim];
    for head in 0..query_heads {
        let key_head = head / (query_heads / kv_heads);
        let q = &q_all[head * head_dim..(head + 1) * head_dim];
        let scores = selected
            .iter()
            .map(|&p| {
                let k = keys.row(p)?;
                let dot = q
                    .iter()
                    .zip(&k[key_head * head_dim..(key_head + 1) * head_dim])
                    .map(|(qv, kv)| f64::from(*qv) * f64::from(*kv))
                    .sum::<f64>();
                Ok(dot * attn_scale)
            })
            .collect::<Result<Vec<_>>>()?;
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let probs: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum: f64 = probs.iter().sum();
        for (&p, &prob) in selected.iter().zip(&probs) {
            let v = values.row(p)?;
            let weight = prob / sum;
            for d in 0..head_dim {
                out[head * head_dim + d] += (weight * f64::from(v[key_head * head_dim + d])) as f32;
            }
        }
    }
    Ok(vec![out])
}

fn validate_inputs(
    (query_heads, kv_heads, head_dim): (usize, usize, usize),
    sparse: SparseAttention,
    (q_all, q_idx, k_idx_raw, k_norm_weight): (&[f32], &[f32], &[f32], &[f32]),
    (k_rows, v_rows, raw_rows, position): (usize, usize, usize, usize),
) -> Result<()> {
    if k_rows != position
        || v_rows != position
        || raw_rows != position
        || kv_heads == 0
        || !query_heads.is_multiple_of(kv_heads)
        || q_all.len() != query_heads * head_dim
        || sparse.query_heads == 0
        || sparse.kv_heads != 1
        || sparse.head_dim == 0
        || sparse.compress_ratio <= 1
        || !sparse.budget.is_multiple_of(sparse.compress_ratio)
        || sparse.rotary_dim > sparse.head_dim
        || q_idx.len() != sparse.query_heads * sparse.head_dim
        || k_idx_raw.len() != sparse.head_dim
        || k_norm_weight.len() != sparse.head_dim
    {
        return Err(Error::invalid("sparse attention position/shape"));
    }
    Ok(())
}

fn update_index_state(
    index_state: &mut SparseIndexReference,
    k_idx_raw: &[f32],
    k_norm_weight: &[f32],
    sparse: SparseAttention,
    position: usize,
) {
    index_state.raw_keys.push(k_idx_raw.to_vec());
    let compress = sparse.compress_ratio;
    if !(position + 1).is_multiple_of(compress) {
        return;
    }
    let block = position / compress;
    let start = block * compress;
    let dim = sparse.head_dim;
    let mut pooled = vec![0.0_f32; dim];
    for (d, slot) in pooled.iter_mut().enumerate() {
        let sum: f64 = (0..compress)
            .map(|c| f64::from(index_state.raw_keys[start + c][d]))
            .sum();
        *slot = (sum / compress as f64) as f32;
    }
    let scale = (pooled.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / dim as f64
        + f64::from(sparse.norm_epsilon))
    .sqrt();
    for (v, &w) in pooled.iter_mut().zip(k_norm_weight) {
        *v = (f64::from(*v) / scale) as f32 * (w + sparse.norm_offset);
    }
    let half = sparse.rotary_dim / 2;
    for i in 0..half {
        let angle = start as f64
            / sparse
                .rope_theta
                .powf((2 * i) as f64 / sparse.rotary_dim as f64);
        let (sin, cos) = angle.sin_cos();
        let a = f64::from(pooled[i]);
        let b = f64::from(pooled[i + half]);
        pooled[i] = (a * cos - b * sin) as f32;
        pooled[i + half] = (a * sin + b * cos) as f32;
    }
    index_state.pooled_keys.push(pooled);
}

/// Return the causal key positions attended for `position`: every causal position when within
/// `sparse.budget`, or the top `budget / compress_ratio` blocks plus any incomplete tail.
#[must_use]
pub fn select_positions(
    q_idx: &[f32],
    index_state: &SparseIndexReference,
    sparse: SparseAttention,
    position: usize,
    window: Option<usize>,
) -> Vec<usize> {
    let start = window.map_or(0, |w| (position + 1).saturating_sub(w));
    let compress = sparse.compress_ratio;
    let n_complete = (position + 1) / compress;
    let top_blocks = sparse.budget / compress;
    if n_complete <= top_blocks {
        return (start..=position).collect();
    }
    let dim = sparse.head_dim;
    let inv_sqrt_dim = 1.0 / (dim as f64).sqrt();
    let mut scored: Vec<(usize, f64)> = (0..n_complete)
        .map(|block| {
            let k = &index_state.pooled_keys[block];
            let mut sum = 0.0_f64;
            for h in 0..sparse.query_heads {
                let qh = &q_idx[h * dim..(h + 1) * dim];
                let dot: f64 = qh
                    .iter()
                    .zip(k)
                    .map(|(qv, kv)| f64::from(*qv) * f64::from(*kv))
                    .sum();
                if dot > 0.0 {
                    sum += dot;
                }
            }
            (block, sum * inv_sqrt_dim)
        })
        .collect();
    scored.sort_by(|(ia, sa), (ib, sb)| sb.total_cmp(sa).then_with(|| ia.cmp(ib)));
    let mut positions = Vec::with_capacity(sparse.budget + compress);
    for &(block, _) in scored.iter().take(top_blocks) {
        let base = block * compress;
        for c in 0..compress {
            let p = base + c;
            if p >= start {
                positions.push(p);
            }
        }
    }
    for p in (n_complete * compress)..=position {
        if p >= start {
            positions.push(p);
        }
    }
    positions
}
