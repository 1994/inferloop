//! Device-neutral draft tree representation, best-first lattice construction, and scalar
//! `LiteTree` reference scoring.
use infer_core::{Error, Result};
use std::cmp::Reverse;
use std::collections::HashMap;

/// Maximum nodes supported by the 32-bit ancestor mask representation.
pub const MAX_TREE_NODES: usize = 32;
/// Floor applied to the residual `none` probability mass (`1e-6`).
const NONE_MASS_FLOOR: f32 = 1e-6;
/// Normalization epsilon matching `RMSNorm` and `LayerNorm` inside the learned tree head.
const NORM_EPS: f32 = 1e-5;
/// Tie-break lane stride matching the device descending sort key.
const SORT_TIE_STRIDE: u64 = 64;
/// Maximum candidate index bias for descending tie-breaking.
const SORT_TIE_MAX: u64 = 63;
/// Mask that reverses magnitude bits of negative IEEE-754 floats for signed-integer ordering.
const FLOAT_SIGN_MAGNITUDE_MASK: i32 = 0x7FFF_FFFF;

/// Validated speculative verification tree rooted at node `0`.
///
/// Nodes are stored in topological order: `parents[0] == -1`, `depths[0] == 0`, and every
/// non-root node satisfies `0 <= parents[i] < i` and `depths[i] == depths[parents[i]] + 1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub depths: Vec<u32>,
}

impl DraftTree {
    /// Validate and construct a [`DraftTree`].
    ///
    /// # Errors
    /// Rejects empty trees, trees exceeding [`MAX_TREE_NODES`], mismatched vector lengths, invalid
    /// root metadata, out-of-order parent indices, or inconsistent depths.
    pub fn new(tokens: Vec<u32>, parents: Vec<i32>, depths: Vec<u32>) -> Result<Self> {
        let len = tokens.len();
        if len == 0 || len > MAX_TREE_NODES {
            return Err(Error::invalid(format!(
                "draft tree node count {len} must be in 1..={MAX_TREE_NODES}"
            )));
        }
        if parents.len() != len || depths.len() != len {
            return Err(Error::invalid(
                "draft tree tokens, parents, and depths lengths must match",
            ));
        }
        if parents[0] != -1 || depths[0] != 0 {
            return Err(Error::invalid(
                "draft tree root must have parent -1 and depth 0",
            ));
        }
        for i in 1..len {
            let parent = usize::try_from(parents[i])
                .map_err(|_| Error::invalid("draft tree non-root parent must be non-negative"))?;
            if parent >= i {
                return Err(Error::invalid(format!(
                    "draft tree node {i} parent {parent} violates topological order"
                )));
            }
            if depths[i] != depths[parent] + 1 {
                return Err(Error::invalid(format!(
                    "draft tree node {i} depth {} != parent depth + 1 ({})",
                    depths[i],
                    depths[parent] + 1
                )));
            }
        }
        Ok(Self {
            tokens,
            parents,
            depths,
        })
    }

    /// Number of nodes in the tree (including root node `0`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether the tree has zero nodes (always `false` for validated trees).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Bitmask of all ancestors of `node`, including `node` itself.
    ///
    /// # Errors
    /// Rejects out-of-range node indices.
    pub fn ancestor_mask(&self, node: usize) -> Result<u32> {
        if node >= self.len() {
            return Err(Error::invalid(format!(
                "draft tree node index {node} out of range {}",
                self.len()
            )));
        }
        let mut mask = 0_u32;
        let mut cur = node;
        loop {
            mask |= 1_u32 << cur;
            let parent = self.parents[cur];
            if parent < 0 {
                break;
            }
            cur = usize::try_from(parent)
                .map_err(|_| Error::invariant("validated draft tree parent became negative"))?;
        }
        Ok(mask)
    }

    /// Walk the greedy-accepted path starting from root `0`, returning `(accepted_nodes, bonus)`.
    ///
    /// Matches the verifier rule: child `c` with `parents[c] == u` is accepted when
    /// `predictions[u] == tokens[c]`.
    ///
    /// # Errors
    /// Rejects a `predictions` slice whose length does not match `self.len()`.
    pub fn walk_greedy(&self, predictions: &[u32]) -> Result<(Vec<usize>, u32)> {
        if predictions.len() != self.len() {
            return Err(Error::invalid(format!(
                "predictions length {} does not match tree size {}",
                predictions.len(),
                self.len()
            )));
        }
        let mut children: HashMap<(usize, u32), usize> = HashMap::with_capacity(self.len());
        for node in 1..self.len() {
            let parent = usize::try_from(self.parents[node])
                .map_err(|_| Error::invariant("validated draft tree parent became negative"))?;
            children.entry((parent, self.tokens[node])).or_insert(node);
        }
        let mut path = vec![0];
        while let Some(&current) = path.last() {
            let next_token = predictions[current];
            if let Some(&child) = children.get(&(current, next_token)) {
                path.push(child);
            } else {
                return Ok((path, next_token));
            }
        }
        Err(Error::invariant("draft tree walk lost root node"))
    }
}

/// Convert an IEEE-754 `f32` into a monotone sortable `i32` (matches CUDA/Triton bitcast key).
const fn float_sort_key(value: f32) -> i32 {
    let bits = value.to_bits().cast_signed();
    if bits >= 0 {
        bits
    } else {
        bits ^ FLOAT_SIGN_MAGNITUDE_MASK
    }
}

/// Sort each `(row, slot)` slice of length `k` descending, breaking ties by smaller rank `c`.
fn sort_lattice_scores(scores: &[f32], rows: usize, k: usize) -> (Vec<usize>, Vec<f32>) {
    let slots = k + 1;
    let total = rows * slots * k;
    let mut srank = vec![0_usize; total];
    let mut sscore = vec![f32::NEG_INFINITY; total];
    let mut keyed = Vec::with_capacity(k);
    for row in 0..rows {
        for slot in 0..slots {
            let base = (row * slots + slot) * k;
            keyed.clear();
            for cand in 0..k {
                let x = scores[base + cand];
                let o = i64::from(float_sort_key(x));
                let tie = SORT_TIE_MAX.saturating_sub(cand as u64).cast_signed();
                let key = o.wrapping_mul(SORT_TIE_STRIDE.cast_signed()) + tie;
                keyed.push((key, cand, x));
            }
            keyed.sort_unstable_by_key(|item| Reverse(item.0));
            for (pos, &(_, cand, x)) in keyed.iter().enumerate() {
                srank[base + pos] = cand;
                sscore[base + pos] = x;
            }
        }
    }
    (srank, sscore)
}

/// Frontier entry used during best-first lazy tree expansion.
#[derive(Clone, Copy)]
struct Frontier {
    score: f64,
    cum: f64,
    row: usize,
    slot: usize,
    ptr: usize,
    rank: usize,
}

/// Construct the optimal `budget`-node verification tree from a `[rows, k + 1, k]` score lattice
/// using FP64 cumulative log-scores and deterministic tie-breaking.
///
/// # Errors
/// Rejects invalid dimensions, mismatched slice lengths, `k > 64`, or `budget` outside
/// `1..=MAX_TREE_NODES`.
pub fn build_best_first_tree(
    scores: &[f32],
    ids: &[u32],
    seed: u32,
    rows: usize,
    k: usize,
    budget: usize,
) -> Result<DraftTree> {
    if k == 0 || (k as u64) > SORT_TIE_STRIDE {
        return Err(Error::invalid(
            "lattice candidate count k must be in 1..=64",
        ));
    }
    if rows == 0 {
        return Err(Error::invalid("lattice rows must be positive"));
    }
    if budget == 0 || budget > MAX_TREE_NODES {
        return Err(Error::invalid(format!(
            "tree budget {budget} must be in 1..={MAX_TREE_NODES}"
        )));
    }
    let slots = k + 1;
    let expected_scores = rows
        .checked_mul(slots)
        .and_then(|n| n.checked_mul(k))
        .ok_or_else(|| Error::invalid("lattice score size overflow"))?;
    let expected_ids = rows
        .checked_mul(k)
        .ok_or_else(|| Error::invalid("lattice id size overflow"))?;
    if scores.len() != expected_scores || ids.len() != expected_ids {
        return Err(Error::invalid("lattice slice length mismatch"));
    }
    let (srank, sscore) = sort_lattice_scores(scores, rows, k);
    let mut tokens = Vec::with_capacity(budget);
    let mut parents = Vec::with_capacity(budget);
    let mut depths = Vec::with_capacity(budget);
    tokens.push(seed);
    parents.push(-1);
    depths.push(0);

    let root_slot = slots - 1;
    let mut frontier = vec![
        Frontier {
            score: f64::NEG_INFINITY,
            cum: 0.0,
            row: 0,
            slot: 0,
            ptr: 0,
            rank: 0,
        };
        budget
    ];
    frontier[0] = Frontier {
        score: f64::from(sscore[root_slot * k]),
        cum: 0.0,
        row: 0,
        slot: root_slot,
        ptr: 0,
        rank: srank[root_slot * k],
    };

    for node in 1..budget {
        let mut best_score = f64::NEG_INFINITY;
        for f in &frontier {
            if f.score > best_score {
                best_score = f.score;
            }
        }
        let mut best_entry = 0_usize;
        let mut best_off = usize::MAX;
        for (e, f) in frontier.iter().enumerate() {
            if f.score.to_bits() == best_score.to_bits() {
                let off = e * k + f.rank;
                if off < best_off {
                    best_off = off;
                    best_entry = e;
                }
            }
        }
        let picked = frontier[best_entry];
        let rank = picked.rank;
        let depth = picked.row + 1;
        tokens.push(ids[picked.row * k + rank]);
        parents.push(
            i32::try_from(best_entry)
                .map_err(|_| Error::invariant("tree node index exceeds i32"))?,
        );
        depths.push(u32::try_from(depth).map_err(|_| Error::invariant("tree depth exceeds u32"))?);

        let next_ptr = picked.ptr + 1;
        if next_ptr < k {
            let base = (picked.row * slots + picked.slot) * k + next_ptr;
            frontier[best_entry].score = picked.cum + f64::from(sscore[base]);
            frontier[best_entry].rank = srank[base];
            frontier[best_entry].ptr = next_ptr;
        } else {
            frontier[best_entry].score = f64::NEG_INFINITY;
        }
        if depth < rows {
            let cbase = (depth * slots + rank) * k;
            frontier[node] = Frontier {
                score: best_score + f64::from(sscore[cbase]),
                cum: best_score,
                row: depth,
                slot: rank,
                ptr: 0,
                rank: srank[cbase],
            };
        }
    }
    DraftTree::new(tokens, parents, depths)
}

/// Geometry of a learned 2-gram lattice scoring head (scalar CPU reference).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LatticeShape {
    pub depth: usize,
    pub candidates: usize,
    pub hidden_input_dim: usize,
    pub proj_rank: usize,
    pub mlp_hidden: usize,
    pub hidden_features: usize,
}

impl LatticeShape {
    #[must_use]
    pub const fn slots(self) -> usize {
        self.candidates + 1
    }

    #[must_use]
    pub const fn mlp_input_dim(self) -> usize {
        2 * self.candidates
            + 1
            + self.depth
            + self.slots()
            + 1
            + self.slots()
            + self.hidden_features
    }

    #[must_use]
    pub const fn mlp_output_dim(self) -> usize {
        self.candidates + 2
    }
}

/// Borrowed F32 weight slices for the scalar `LiteTree` reference scorer.
pub struct LatticeWeights<'a> {
    pub shape: LatticeShape,
    /// `[vocab]` pre-projected unary embedding score (`rms_norm(E) @ w^T`).
    pub unary: &'a [f32],
    /// `[vocab, proj_rank]` pre-projected child embedding (`rms_norm(E) @ Wv^T`).
    pub child: &'a [f32],
    /// `[vocab, proj_rank]` pre-projected parent embedding (`layer_norm(rms_norm(E) @ Wu^T)`).
    pub parent: &'a [f32],
    /// `[proj_rank, hidden_input_dim]`
    pub w_hidden: &'a [f32],
    /// `[proj_rank, proj_rank]`
    pub m_weight: &'a [f32],
    /// `[hidden_features, proj_rank]`
    pub w_mix: &'a [f32],
    /// `[mlp_hidden, mlp_input_dim]`
    pub mlp0_weight: &'a [f32],
    /// `[mlp_hidden]`
    pub mlp0_bias: &'a [f32],
    /// `[candidates + 2, mlp_hidden]`
    pub mlp2_weight: &'a [f32],
    /// `[candidates + 2]`
    pub mlp2_bias: &'a [f32],
    /// `[2 * slots]` (`q_next`, then `q_prev`).
    pub q_rank: &'a [f32],
    /// `[depth]`
    pub log_a: &'a [f32],
    /// `[depth, slots, candidates]`
    pub t_bias: &'a [f32],
    /// `[depth]`
    pub eq: &'a [f32],
    /// `[depth]`
    pub bn: &'a [f32],
    /// `[depth, proj_rank]`
    pub g: &'a [f32],
    /// `[depth, proj_rank]`
    pub gh: &'a [f32],
}

fn len_f32(len: usize) -> Result<f32> {
    let exact = u32::try_from(len)
        .map_err(|_| Error::invalid("dimension exceeds u32 for f32 reference"))?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "reference hidden and lattice dimensions fit within f32 mantissa precision"
    )]
    Ok(exact as f32)
}

fn rms_norm_row(input: &[f32], out: &mut [f32]) -> Result<()> {
    let count = len_f32(input.len())?;
    let mean_sq = input.iter().map(|&v| v * v).sum::<f32>() / count;
    let scale = 1.0 / (mean_sq + NORM_EPS).sqrt();
    for (dst, &src) in out.iter_mut().zip(input) {
        *dst = src * scale;
    }
    Ok(())
}

fn layer_norm_row(input: &[f32], out: &mut [f32]) -> Result<()> {
    let count = len_f32(input.len())?;
    let mean = input.iter().sum::<f32>() / count;
    let var = input
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / count;
    let scale = 1.0 / (var + NORM_EPS).sqrt();
    for (dst, &src) in out.iter_mut().zip(input) {
        *dst = (src - mean) * scale;
    }
    Ok(())
}

fn matvec(weight: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    for (r, dst) in out.iter_mut().enumerate().take(rows) {
        let row = &weight[r * cols..(r + 1) * cols];
        *dst = row.iter().zip(x).map(|(&a, &b)| a * b).sum();
    }
}

fn none_log_mass(lp_row: &[f32]) -> f32 {
    let mut max_lp = f32::NEG_INFINITY;
    for &v in lp_row {
        if v > max_lp {
            max_lp = v;
        }
    }
    let m = if max_lp.is_infinite() { 0.0 } else { max_lp };
    let sum_exp: f32 = lp_row.iter().map(|&v| (v - m).exp()).sum();
    let mass = (sum_exp.ln() + m).min(0.0);
    (-mass.exp_m1()).max(NONE_MASS_FLOOR).ln()
}

fn first_match(haystack: &[u32], needle: u32) -> usize {
    haystack
        .iter()
        .position(|&t| t == needle)
        .unwrap_or(haystack.len())
}

struct SlotContext<'a> {
    ids: &'a [u32],
    log_probs: &'a [f32],
    root: u32,
    hp: &'a [f32],
    mixed: &'a [f32],
    hidden_feats: &'a [f32],
    none_log_prob: f32,
}

fn score_slot(
    weights: &LatticeWeights<'_>,
    ctx: &SlotContext<'_>,
    (row_idx, slot_idx): (usize, usize),
    out_slot: &mut [f32],
) -> Result<()> {
    let shape = weights.shape;
    let k = shape.candidates;
    let num_slots = shape.slots();
    let rank = shape.proj_rank;
    let hidden_dim = shape.mlp_hidden;
    let mlp_in = shape.mlp_input_dim();
    let mlp_out = shape.mlp_output_dim();
    let ids_row = &ctx.ids[row_idx * k..(row_idx + 1) * k];
    let lp_row = &ctx.log_probs[row_idx * k..(row_idx + 1) * k];
    let has_par = row_idx >= 1 && slot_idx < k;
    let ptok = if has_par {
        ctx.ids[(row_idx - 1) * k + slot_idx]
    } else {
        ctx.root
    };
    let plp = if has_par {
        ctx.log_probs[(row_idx - 1) * k + slot_idx]
    } else {
        0.0
    };
    let pin = first_match(ids_row, ptok);

    let mut mlp_x = vec![0.0_f32; mlp_in];
    mlp_x[..k].copy_from_slice(lp_row);
    if row_idx >= 1 {
        mlp_x[k..2 * k].copy_from_slice(&ctx.log_probs[(row_idx - 1) * k..row_idx * k]);
    }
    mlp_x[2 * k] = ctx.none_log_prob;
    mlp_x[2 * k + 1 + row_idx] = 1.0;
    let slot_off = 2 * k + 1 + shape.depth;
    mlp_x[slot_off + slot_idx] = 1.0;
    let plp_off = slot_off + num_slots;
    mlp_x[plp_off] = plp;
    let pin_off = plp_off + 1;
    mlp_x[pin_off + pin] = 1.0;
    mlp_x[pin_off + num_slots..].copy_from_slice(ctx.hidden_feats);

    let mut pre = vec![0.0_f32; hidden_dim];
    matvec(weights.mlp0_weight, hidden_dim, mlp_in, &mlp_x, &mut pre);
    for (act, &bias) in pre.iter_mut().zip(weights.mlp0_bias) {
        let sum = *act + bias;
        *act = sum / (1.0 + (-sum).exp());
    }
    let mut head_out = vec![0.0_f32; mlp_out];
    matvec(
        weights.mlp2_weight,
        mlp_out,
        hidden_dim,
        &pre,
        &mut head_out,
    );
    for (dst, &bias) in head_out.iter_mut().zip(weights.mlp2_bias) {
        *dst += bias;
    }
    let onone = head_out[k];
    let temp = (weights.log_a[row_idx] + head_out[k + 1]).exp();

    let pu = &weights.parent[ptok as usize * rank..(ptok as usize + 1) * rank];
    let gain_row = &weights.g[row_idx * rank..(row_idx + 1) * rank];
    let gate_row = &weights.gh[row_idx * rank..(row_idx + 1) * rank];
    let q_vec: Vec<f32> = (0..rank)
        .map(|i| gate_row[i].mul_add(ctx.hp[i], pu[i] * (gain_row[i] + ctx.mixed[i])))
        .collect();
    let inv_sqrt_r = 1.0 / len_f32(rank)?.sqrt();
    let q_nxt = &weights.q_rank[..num_slots];
    let q_prv = &weights.q_rank[num_slots..];

    let mut logits = vec![0.0_f32; k];
    let zn = ctx.none_log_prob + weights.bn[row_idx] + onone;
    let mut max_z = zn;
    let t_base = (row_idx * num_slots + slot_idx) * k;
    for cand in 0..k {
        let tok = ids_row[cand];
        let tv = &weights.child[tok as usize * rank..(tok as usize + 1) * rank];
        let qv: f32 = q_vec.iter().zip(tv).map(|(&a, &b)| a * b).sum::<f32>() * inv_sqrt_r;
        let rn = if row_idx + 1 < shape.depth {
            first_match(&ctx.ids[(row_idx + 1) * k..(row_idx + 2) * k], tok)
        } else {
            k
        };
        let rp = if row_idx >= 1 {
            first_match(&ctx.ids[(row_idx - 1) * k..row_idx * k], tok)
        } else {
            k
        };
        let eqm = if ptok == tok { 1.0 } else { 0.0 };
        let base = temp.mul_add(lp_row[cand], head_out[cand])
            + weights.t_bias[t_base + cand]
            + weights.unary[tok as usize]
            + q_nxt[rn]
            + q_prv[rp]
            + qv;
        let val = weights.eq[row_idx].mul_add(eqm, base);
        logits[cand] = val;
        if val > max_z {
            max_z = val;
        }
    }
    let sum_exp: f32 = logits.iter().map(|&v| (v - max_z).exp()).sum::<f32>() + (zn - max_z).exp();
    let lse = max_z + sum_exp.ln();
    for cand in 0..k {
        out_slot[cand] = logits[cand] - lse;
    }
    Ok(())
}

/// Compute the `[depth, candidates + 1, candidates]` log-score lattice on CPU.
///
/// # Errors
/// Rejects mismatched input slice lengths or out-of-range token IDs.
pub fn score_lattice_reference(
    weights: &LatticeWeights<'_>,
    ids: &[u32],
    lp: &[f32],
    root: u32,
    hidden: &[f32],
) -> Result<Vec<f32>> {
    let sh = weights.shape;
    let k = sh.candidates;
    let ns = sh.slots();
    let r = sh.proj_rank;
    if ids.len() != sh.depth * k || lp.len() != sh.depth * k {
        return Err(Error::invalid("lattice ids/lp length mismatch"));
    }
    if hidden.len() != sh.depth * sh.hidden_input_dim {
        return Err(Error::invalid("lattice hidden length mismatch"));
    }
    let vocab = weights.unary.len();
    if root as usize >= vocab || ids.iter().any(|&id| id as usize >= vocab) {
        return Err(Error::invalid("lattice token ID exceeds vocab table"));
    }
    let mut out = vec![0.0_f32; sh.depth * ns * k];
    let mut norm = vec![0.0_f32; sh.hidden_input_dim];
    let mut raw = vec![0.0_f32; r];
    let mut hp = vec![0.0_f32; r];
    let mut m_vec = vec![0.0_f32; r];
    let mut hm = vec![0.0_f32; sh.hidden_features];

    for j in 0..sh.depth {
        let h_row = &hidden[j * sh.hidden_input_dim..(j + 1) * sh.hidden_input_dim];
        rms_norm_row(h_row, &mut norm)?;
        matvec(weights.w_hidden, r, sh.hidden_input_dim, &norm, &mut raw);
        layer_norm_row(&raw, &mut hp)?;
        matvec(weights.m_weight, r, r, &hp, &mut m_vec);
        matvec(weights.w_mix, sh.hidden_features, r, &hp, &mut hm);
        let none0 = none_log_mass(&lp[j * k..(j + 1) * k]);
        let ctx = SlotContext {
            ids,
            log_probs: lp,
            root,
            hp: &hp,
            mixed: &m_vec,
            hidden_feats: &hm,
            none_log_prob: none0,
        };
        for s in 0..ns {
            let base = (j * ns + s) * k;
            score_slot(weights, &ctx, (j, s), &mut out[base..base + k])?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
