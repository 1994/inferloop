//! The block-draft family: the launches of one block-draft proposal and its ring ingestion.
use super::attention::Partials;
use super::buffer::{Bf16, Buffer, Fp8};
use super::recording::Recording;
use infer_core::Result;

/// Row tile of a draft projection.
pub const DRAFT_ROW_TILE: usize = 32;
/// Output-channel tile of a draft projection.
pub const DRAFT_KEY_TILE: usize = 64;

/// A draft projection's weight, in the storage its checkpoint uses.
#[derive(Clone, Copy, Debug)]
pub enum DraftWeight<'a> {
    /// `[outputs, columns]`.
    Dense(Buffer<'a, Bf16>),
    /// `[outputs, columns]` and per-channel scales.
    Fp8 {
        weight: Buffer<'a, Fp8>,
        scales: Buffer<'a, f32>,
    },
    /// `[outputs, columns]` and `[outputs, scale_columns]` block scales.
    Fp8Block {
        weight: Buffer<'a, Fp8>,
        scales: Buffer<'a, f32>,
        scale_columns: usize,
    },
}

/// `out[rows, n] = input[rows, columns] · weightᵀ`.
#[derive(Clone, Copy, Debug)]
pub struct DraftProjection<'a> {
    pub out: Buffer<'a, f32>,
    pub input: Buffer<'a, f32>,
    pub rows: usize,
    pub columns: usize,
}

/// One projection split across its K tiles, then reduced through the scales.
#[derive(Clone, Copy, Debug)]
pub struct DraftSplit<'a> {
    pub projection: DraftProjection<'a>,
    pub weight: Buffer<'a, Fp8>,
    pub scales: Buffer<'a, f32>,
    pub partials: Buffer<'a, f32>,
    pub splits: usize,
    pub k_tiles: usize,
}

/// Normalization of rows of `dim` written in tiles of `tile` channels.
#[derive(Clone, Copy, Debug)]
pub struct DraftNorm<'a> {
    pub out: Buffer<'a, f32>,
    pub input: Buffer<'a, f32>,
    pub weight: Buffer<'a, f32>,
    pub dim: usize,
    pub tile: usize,
    pub epsilon: f32,
}

/// Residual update into `stream`, normalized into `out`.
#[derive(Clone, Copy, Debug)]
pub struct DraftAddNorm<'a> {
    pub norm: DraftNorm<'a>,
    pub stream: Buffer<'a, f32>,
    pub delta: Buffer<'a, f32>,
}

/// One side of a block's dynamic convolution.
#[derive(Clone, Copy, Debug)]
pub struct DraftConv<'a> {
    pub out: Buffer<'a, f32>,
    pub input: Buffer<'a, f32>,
    pub coefficients: Buffer<'a, f32>,
    pub base: Buffer<'a, f32>,
    pub rows: usize,
    pub hidden: usize,
    pub tile: usize,
    pub group_size: usize,
    pub groups: usize,
    pub block: usize,
    pub side: i32,
}

/// Rotary rows of `heads` heads per row.
#[derive(Clone, Copy, Debug)]
pub struct DraftRope<'a> {
    pub out: Buffer<'a, f32>,
    pub input: Buffer<'a, f32>,
    pub frequencies: Buffer<'a, f32>,
    pub positions: Buffer<'a, i32>,
    pub dim: usize,
    pub heads: usize,
}

/// `[rows, heads, dim]` stored into a `[heads, capacity, dim]` ring set.
#[derive(Clone, Copy, Debug)]
pub struct DraftRingStore<'a> {
    pub ring: Buffer<'a, Bf16>,
    pub input: Buffer<'a, f32>,
    pub rings: Buffer<'a, i32>,
    pub positions: Buffer<'a, i32>,
    pub rows: usize,
    pub heads: usize,
    pub dim: usize,
    pub capacity: usize,
    pub ring_rows: usize,
}

/// Attention of one block's rows over its ring (non-causal or causal inside the block).
#[derive(Clone, Copy, Debug)]
pub struct DraftAttention<'a> {
    pub out: Buffer<'a, f32>,
    pub queries: Buffer<'a, f32>,
    pub keys: Buffer<'a, Bf16>,
    pub values: Buffer<'a, Bf16>,
    pub bases: Buffer<'a, i32>,
    pub rings: Buffer<'a, i32>,
    pub rows: usize,
    pub kv_heads: usize,
    pub group: usize,
    pub dim: usize,
    pub capacity: usize,
    pub block: usize,
    pub ring_rows: usize,
    pub window: usize,
    pub causal: bool,
    /// Scratch that lets each slot's context split across CTAs; the kernel library uses it
    /// when it has a stacked kernel for the geometry and otherwise attends unsplit.
    pub split: Option<DraftContextSplit<'a>>,
}

/// Split-KV scratch of a draft attention: F32 partials of `rows * kv_heads * group` query rows
/// per part, merged into the output after the split launch.
#[derive(Clone, Copy, Debug)]
pub struct DraftContextSplit<'a> {
    pub partials: Partials<'a>,
    pub parts: usize,
}

/// Top candidates of every row.
#[derive(Clone, Copy, Debug)]
pub struct DraftTop<'a> {
    pub partial_values: Buffer<'a, f32>,
    pub partial_ids: Buffer<'a, i32>,
    pub unary: Buffer<'a, f32>,
    pub candidates: Buffer<'a, i32>,
    pub logits: Buffer<'a, f32>,
    pub rows: usize,
    pub vocabulary: usize,
    /// Logits one partial launch ranks.
    pub top_block: usize,
    pub top_k: usize,
}

/// How a [`DraftWalk`] draws its tokens and where it leaves the distributions it drew from.
#[derive(Clone, Copy, Debug)]
pub struct DraftDraws<'a> {
    /// F32 bits per slot; zero takes the best candidate.
    pub temperatures: Buffer<'a, i32>,
    /// F32 bits per slot: the mass of the best candidates a draw keeps.
    pub top_ps: Buffer<'a, i32>,
    /// F32 bits per row, uniform in `[0, 1]`.
    pub uniforms: Buffer<'a, i32>,
    /// `[rows, 2, top_k]`: candidate ids, then the bits of their F32 probabilities.
    pub support: Buffer<'a, i32>,
}

/// The selector's walk over the candidates, one block per slot.
///
/// A row whose token was not drawn from a distribution has no positive probability in
/// [`DraftDraws::support`]. A launcher that only takes the best candidate leaves the support
/// untouched, which the caller keeps zeroed for it.
#[derive(Clone, Copy, Debug)]
pub struct DraftWalk<'a> {
    pub tokens: Buffer<'a, i32>,
    pub candidates: Buffer<'a, i32>,
    pub unary: Buffer<'a, f32>,
    pub selector: Buffer<'a, f32>,
    pub predecessor: Buffer<'a, Bf16>,
    pub successor: Buffer<'a, Bf16>,
    pub anchors: Buffer<'a, i32>,
    pub draws: DraftDraws<'a>,
    pub rows: usize,
    pub slots: usize,
    pub rank: usize,
    pub top_k: usize,
    pub block: usize,
}

/// Scaled L2 normalization across each row (`x / max(||x||_2, eps) * scale_num`).
#[derive(Clone, Copy, Debug)]
pub struct DraftL2ScaleNorm<'a> {
    pub out: Buffer<'a, f32>,
    pub input: Buffer<'a, f32>,
    pub rows: usize,
    pub dim: usize,
    pub scale_num: f32,
    pub eps: f32,
}

/// Unweighted RMS normalization (`x / (sqrt(max(mean(x^2), FLT_MIN)) + eps)`).
#[derive(Clone, Copy, Debug)]
pub struct DraftPlainRmsNorm<'a> {
    pub out: Buffer<'a, f32>,
    pub input: Buffer<'a, f32>,
    pub rows: usize,
    pub dim: usize,
    pub eps: f32,
}

/// Assemble step-shifted prediction inputs using anchor codebook embeddings at step 0.
#[derive(Clone, Copy, Debug)]
pub struct DraftPreparePred<'a> {
    pub out: Buffer<'a, f32>,
    pub features: Buffer<'a, f32>,
    pub codebook: Buffer<'a, Bf16>,
    pub anchors: Buffer<'a, i32>,
    pub slots: usize,
    pub block: usize,
    pub transfer_dim: usize,
    pub scale_num: f32,
}

/// Combine receiver gate, predictor gate, and bias via sigmoid to modulate `msg`.
#[derive(Clone, Copy, Debug)]
pub struct DraftGatedMsg<'a> {
    pub out: Buffer<'a, f32>,
    pub recv_gate: Buffer<'a, f32>,
    pub pred_gate: Buffer<'a, f32>,
    pub msg: Buffer<'a, f32>,
    pub bias: Buffer<'a, f32>,
    pub slots: usize,
    pub steps: usize,
    pub recv_block: usize,
    pub recv_offset: usize,
    pub recv_repeat: usize,
    pub msg_dim: usize,
}

/// Add `rms(pre[pos]) * write_out[pos - 1]` into positions `1..block`.
#[derive(Clone, Copy, Debug)]
pub struct DraftRmsResidual<'a> {
    pub out: Buffer<'a, f32>,
    pub pre: Buffer<'a, f32>,
    pub write_out: Buffer<'a, f32>,
    pub slots: usize,
    pub block: usize,
    pub hidden: usize,
}

/// Gather scaled codebook vectors for anchors (step 0) and top-k predecessor candidates.
#[derive(Clone, Copy, Debug)]
pub struct DraftGatherExactPred<'a> {
    pub out: Buffer<'a, f32>,
    pub codebook: Buffer<'a, Bf16>,
    pub anchors: Buffer<'a, i32>,
    pub candidates: Buffer<'a, i32>,
    pub slots: usize,
    pub block: usize,
    pub top_k: usize,
    pub transfer_dim: usize,
    pub scale_num: f32,
}

/// Refine hidden states with candidate transition deltas, normalize, and score candidate logits.
#[derive(Clone, Copy, Debug)]
pub struct DraftRefineScores<'a> {
    pub scores: Buffer<'a, f32>,
    pub pre_final: Buffer<'a, f32>,
    pub delta: Buffer<'a, f32>,
    pub norm_w: Buffer<'a, f32>,
    pub lm_head: Buffer<'a, Bf16>,
    pub candidates: Buffer<'a, i32>,
    pub slots: usize,
    pub block: usize,
    pub top_k: usize,
    pub hidden: usize,
    pub rms_eps: f32,
}

/// Fuse residual addition (`raw = residual + delta`) and unweighted RMS normalization.
#[derive(Clone, Copy, Debug)]
pub struct DraftPrepareRead<'a> {
    pub raw: Buffer<'a, f32>,
    pub normed: Buffer<'a, f32>,
    pub residual: Buffer<'a, f32>,
    pub delta: Buffer<'a, f32>,
    pub rows: usize,
    pub dim: usize,
    pub eps: f32,
}

/// Gather normalized candidate head rows once per `(slot, step, ck)` and compute base dot scores
/// plus raw squared norms and RMS values for non-anchor rows.
#[derive(Clone, Copy, Debug)]
pub struct DraftCandBase<'a> {
    pub head_cand_norm: Buffer<'a, f32>,
    pub base_scores: Buffer<'a, f32>,
    pub raw_sq: Buffer<'a, f32>,
    pub raw_rms: Buffer<'a, f32>,
    pub pre_final: Buffer<'a, f32>,
    pub norm_w: Buffer<'a, f32>,
    pub lm_head: DraftWeight<'a>,
    pub candidates: Buffer<'a, i32>,
    pub slots: usize,
    pub block: usize,
    pub top_k: usize,
    pub hidden: usize,
}

/// Combine factorized transition dot products into normalized pairwise candidate scores.
#[derive(Clone, Copy, Debug)]
pub struct DraftFactorScores<'a> {
    pub scores: Buffer<'a, f32>,
    pub base_scores: Buffer<'a, f32>,
    pub raw_sq: Buffer<'a, f32>,
    pub raw_rms: Buffer<'a, f32>,
    pub xw: Buffer<'a, f32>,
    pub tg: Buffer<'a, f32>,
    pub mg: Buffer<'a, f32>,
    pub gated: Buffer<'a, f32>,
    pub slots: usize,
    pub block: usize,
    pub top_k: usize,
    pub hidden: usize,
    pub msg_dim: usize,
    pub rms_eps: f32,
}

/// Greedily walk transition scores left-to-right across positions `1..block`.
#[derive(Clone, Copy, Debug)]
pub struct DraftCausalWalk<'a> {
    pub tokens: Buffer<'a, i32>,
    pub anchors: Buffer<'a, i32>,
    pub candidates: Buffer<'a, i32>,
    pub scores: Buffer<'a, f32>,
    pub slots: usize,
    pub block: usize,
    pub top_k: usize,
}

/// RMS-normalize hidden rows and compute residual `none` log-mass from top-`K` log-probs.
#[derive(Clone, Copy, Debug)]
pub struct DraftTreeRmsTail<'a> {
    pub norm_out: Buffer<'a, f32>,
    pub none_out: Buffer<'a, f32>,
    pub hidden: Buffer<'a, f32>,
    pub log_probs: Buffer<'a, f32>,
    pub depth: usize,
    pub hidden_dim: usize,
    pub candidates: usize,
}

/// Row-wise `LayerNorm` without affine weights for the learned tree head.
#[derive(Clone, Copy, Debug)]
pub struct DraftTreeLayerNorm<'a> {
    pub out: Buffer<'a, f32>,
    pub input: Buffer<'a, f32>,
    pub depth: usize,
    pub dim: usize,
}

/// Score the `[depth, candidates + 1, candidates]` lattice on device.
#[derive(Clone, Copy, Debug)]
pub struct DraftTreeScoreLattice<'a> {
    pub out: Buffer<'a, f32>,
    pub ids: Buffer<'a, i32>,
    pub log_probs: Buffer<'a, f32>,
    pub root: Buffer<'a, i32>,
    pub none_log: Buffer<'a, f32>,
    pub hp: Buffer<'a, f32>,
    pub mixed: Buffer<'a, f32>,
    pub hidden_feats: Buffer<'a, f32>,
    pub unary: Buffer<'a, f32>,
    pub child_emb: Buffer<'a, f32>,
    pub parent_emb: Buffer<'a, f32>,
    pub mlp0_w: Buffer<'a, f32>,
    pub mlp0_b: Buffer<'a, f32>,
    pub mlp2_w: Buffer<'a, f32>,
    pub mlp2_b: Buffer<'a, f32>,
    pub q_rank: Buffer<'a, f32>,
    pub log_a: Buffer<'a, f32>,
    pub t_bias: Buffer<'a, f32>,
    pub eq_w: Buffer<'a, f32>,
    pub bn_w: Buffer<'a, f32>,
    pub g_w: Buffer<'a, f32>,
    pub gh_w: Buffer<'a, f32>,
    pub depth: usize,
    pub candidates: usize,
    pub proj_rank: usize,
    pub mlp_hidden: usize,
    pub hidden_feats_dim: usize,
}

/// Sort each `(row, slot)` lattice slice descending with deterministic candidate tie-break.
#[derive(Clone, Copy, Debug)]
pub struct DraftTreeSortLattice<'a> {
    pub out_ranks: Buffer<'a, i32>,
    pub out_scores: Buffer<'a, f32>,
    pub scores: Buffer<'a, f32>,
    pub depth: usize,
    pub candidates: usize,
}

/// Build the best-first verification tree from a sorted score lattice.
#[derive(Clone, Copy, Debug)]
pub struct DraftTreeBuildBestFirst<'a> {
    pub out_tokens: Buffer<'a, i32>,
    pub out_parents: Buffer<'a, i32>,
    pub out_depths: Buffer<'a, i32>,
    pub srank: Buffer<'a, i32>,
    pub sscore: Buffer<'a, f32>,
    pub ids: Buffer<'a, i32>,
    pub seed: Buffer<'a, i32>,
    pub rows: usize,
    pub candidates: usize,
    pub budget: usize,
}

/// Mask `mask_token_id`, compute row-wise `log_softmax`, and extract top-`K` `(id, log_prob)`
/// pairs for each draft position `1..budget` of every active slot.
#[derive(Clone, Copy, Debug)]
pub struct DraftTreeLogSoftmaxTopK<'a> {
    pub out_ids: Buffer<'a, i32>,
    pub out_log_probs: Buffer<'a, f32>,
    pub logits: Buffer<'a, f32>,
    pub prefix_lens: Buffer<'a, i32>,
    pub slots: usize,
    pub depth: usize,
    pub budget: usize,
    pub vocab: usize,
    pub candidates: usize,
    pub mask_token_id: i32,
}

/// Build 32-bit ancestor masks and Pass-2 verification metadata from a drafted tree.
#[derive(Clone, Copy, Debug)]
pub struct DraftTreePrepareVerify<'a> {
    pub out_ancestor_masks: Buffer<'a, i32>,
    pub out_verify_metadata: Buffer<'a, i32>,
    pub tree_tokens: Buffer<'a, i32>,
    pub tree_parents: Buffer<'a, i32>,
    pub tree_depths: Buffer<'a, i32>,
    pub prefix_lens: Buffer<'a, i32>,
    pub rotary_bases: Buffer<'a, i32>,
    pub slots: usize,
    pub budget: usize,
}

/// Block-draft kernels. Every method records and never waits.
///
/// # Errors of every method
/// A buffer disagrees with its plan, or the launch is rejected.
pub trait Draft: Send + Sync {
    /// Project rows through a dense or block-scaled weight.
    /// # Errors
    /// See the trait.
    fn project(
        &self,
        recording: &Recording<'_>,
        weight: DraftWeight<'_>,
        projection: DraftProjection<'_>,
    ) -> Result<()> {
        let _ = (recording, weight, projection);
        Err(unsupported("Draft::project"))
    }

    /// Project narrow outputs across idle multiprocessors.
    /// # Errors
    /// See the trait.
    fn project_split(&self, recording: &Recording<'_>, split: DraftSplit<'_>) -> Result<()> {
        let _ = (recording, split);
        Err(unsupported("Draft::project_split"))
    }

    /// Normalize rows.
    /// # Errors
    /// See the trait.
    fn norm(&self, recording: &Recording<'_>, norm: DraftNorm<'_>) -> Result<()> {
        let _ = (recording, norm);
        Err(unsupported("Draft::norm"))
    }

    /// Add a residual and normalize the sum.
    /// # Errors
    /// See the trait.
    fn add_norm(&self, recording: &Recording<'_>, add: DraftAddNorm<'_>) -> Result<()> {
        let _ = (recording, add);
        Err(unsupported("Draft::add_norm"))
    }

    /// Embed tokens from a table of `shape[0]` columns, in tiles of `shape[1]` channels.
    /// # Errors
    /// See the trait.
    fn embed(
        &self,
        recording: &Recording<'_>,
        shape: [usize; 2],
        out: Buffer<'_, f32>,
        table: Buffer<'_, Bf16>,
        tokens: Buffer<'_, i32>,
    ) -> Result<()> {
        let _ = (recording, shape, out, table, tokens);
        Err(unsupported("Draft::embed"))
    }

    /// One side of a dynamic convolution.
    /// # Errors
    /// See the trait.
    fn conv(&self, recording: &Recording<'_>, conv: DraftConv<'_>) -> Result<()> {
        let _ = (recording, conv);
        Err(unsupported("Draft::conv"))
    }

    /// Rotate head rows by their positions.
    /// # Errors
    /// See the trait.
    fn rope(&self, recording: &Recording<'_>, rope: DraftRope<'_>) -> Result<()> {
        let _ = (recording, rope);
        Err(unsupported("Draft::rope"))
    }

    /// Store rows into a ring set.
    /// # Errors
    /// See the trait.
    fn ring_store(&self, recording: &Recording<'_>, store: DraftRingStore<'_>) -> Result<()> {
        let _ = (recording, store);
        Err(unsupported("Draft::ring_store"))
    }

    /// Attend each block over its ring.
    /// # Errors
    /// See the trait.
    fn attend(&self, recording: &Recording<'_>, attention: DraftAttention<'_>) -> Result<()> {
        let _ = (recording, attention);
        Err(unsupported("Draft::attend"))
    }

    /// `out = silu(gate) * up` over flat rows.
    /// # Errors
    /// See the trait.
    fn gated_product(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        gate: Buffer<'_, f32>,
        up: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, out, gate, up);
        Err(unsupported("Draft::gated_product"))
    }

    /// Rank each row's logits in blocks, then merge to its top candidates.
    /// # Errors
    /// See the trait.
    fn top_candidates(&self, recording: &Recording<'_>, top: DraftTop<'_>) -> Result<()> {
        let _ = (recording, top);
        Err(unsupported("Draft::top_candidates"))
    }

    /// Choose each block's tokens among the candidates.
    /// # Errors
    /// See the trait.
    fn walk(&self, recording: &Recording<'_>, walk: DraftWalk<'_>) -> Result<()> {
        let _ = (recording, walk);
        Err(unsupported("Draft::walk"))
    }

    /// Scaled L2 normalization across rows.
    /// # Errors
    /// See the trait.
    fn l2_scale_norm(&self, recording: &Recording<'_>, op: DraftL2ScaleNorm<'_>) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::l2_scale_norm"))
    }

    /// Unweighted RMS normalization across rows.
    /// # Errors
    /// See the trait.
    fn plain_rms_norm(&self, recording: &Recording<'_>, op: DraftPlainRmsNorm<'_>) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::plain_rms_norm"))
    }

    /// Prepare block-causal prediction inputs using anchor codebook vectors at step 0.
    /// # Errors
    /// See the trait.
    fn prepare_pred(&self, recording: &Recording<'_>, op: DraftPreparePred<'_>) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::prepare_pred"))
    }

    /// Gate injection messages with broadcast receiver gates and additive bias.
    /// # Errors
    /// See the trait.
    fn gated_msg(&self, recording: &Recording<'_>, op: DraftGatedMsg<'_>) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::gated_msg"))
    }

    /// Apply RMS-scaled residual writes into block positions `1..block`.
    /// # Errors
    /// See the trait.
    fn rms_residual(&self, recording: &Recording<'_>, op: DraftRmsResidual<'_>) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::rms_residual"))
    }

    /// Gather exact scaled codebook predictions for anchors and predecessor candidates.
    /// # Errors
    /// See the trait.
    fn gather_exact_pred(
        &self,
        recording: &Recording<'_>,
        op: DraftGatherExactPred<'_>,
    ) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::gather_exact_pred"))
    }

    /// Score candidate next tokens after applying each candidate predecessor's injection delta.
    /// # Errors
    /// See the trait.
    fn refine_scores(&self, recording: &Recording<'_>, op: DraftRefineScores<'_>) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::refine_scores"))
    }

    /// Fuse residual addition and unweighted RMS normalization.
    /// # Errors
    /// See the trait.
    fn prepare_read(&self, recording: &Recording<'_>, op: DraftPrepareRead<'_>) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::prepare_read"))
    }

    /// Gather normalized candidate head rows once per candidate and compute base scores.
    /// # Errors
    /// See the trait.
    fn cand_base(&self, recording: &Recording<'_>, op: DraftCandBase<'_>) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::cand_base"))
    }

    /// Compute normalized pairwise transition scores from factorized projections.
    /// # Errors
    /// See the trait.
    fn factor_scores(&self, recording: &Recording<'_>, op: DraftFactorScores<'_>) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::factor_scores"))
    }

    /// Greedily decode causal block tokens from pairwise transition scores.
    /// # Errors
    /// See the trait.
    fn causal_walk(&self, recording: &Recording<'_>, op: DraftCausalWalk<'_>) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::causal_walk"))
    }

    /// RMS-normalize hidden rows and compute residual `none` log-mass.
    /// # Errors
    /// See the trait.
    fn tree_rms_tail(&self, recording: &Recording<'_>, op: DraftTreeRmsTail<'_>) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::tree_rms_tail"))
    }

    /// Apply unweighted row-wise `LayerNorm`.
    /// # Errors
    /// See the trait.
    fn tree_layer_norm(&self, recording: &Recording<'_>, op: DraftTreeLayerNorm<'_>) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::tree_layer_norm"))
    }

    /// Score the `[depth, candidates + 1, candidates]` draft-tree lattice.
    /// # Errors
    /// See the trait.
    fn tree_score_lattice(
        &self,
        recording: &Recording<'_>,
        op: DraftTreeScoreLattice<'_>,
    ) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::tree_score_lattice"))
    }

    /// Sort each `(row, slot)` lattice row descending with deterministic tie-breaking.
    /// # Errors
    /// See the trait.
    fn tree_sort_lattice(
        &self,
        recording: &Recording<'_>,
        op: DraftTreeSortLattice<'_>,
    ) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::tree_sort_lattice"))
    }

    /// Construct the best-first verification tree from a sorted score lattice.
    /// # Errors
    /// See the trait.
    fn tree_build_best_first(
        &self,
        recording: &Recording<'_>,
        op: DraftTreeBuildBestFirst<'_>,
    ) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::tree_build_best_first"))
    }

    /// Extract masked `log_softmax` top-`K` `(id, log_prob)` rows for each draft step.
    /// # Errors
    /// See the trait.
    fn tree_log_softmax_topk(
        &self,
        recording: &Recording<'_>,
        op: DraftTreeLogSoftmaxTopK<'_>,
    ) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::tree_log_softmax_topk"))
    }

    /// Build 32-bit ancestor masks and Pass-2 metadata for each active slot's draft tree.
    /// # Errors
    /// See the trait.
    fn tree_prepare_verify(
        &self,
        recording: &Recording<'_>,
        op: DraftTreePrepareVerify<'_>,
    ) -> Result<()> {
        let _ = (recording, op);
        Err(unsupported("Draft::tree_prepare_verify"))
    }
}

/// What a family method a kernel source does not provide returns.
fn unsupported(method: &str) -> infer_core::Error {
    infer_core::Error::unsupported(format!("{method} is not provided by this kernel source"))
}
