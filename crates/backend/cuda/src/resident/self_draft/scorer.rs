//! Preallocated scratch buffers and graph recorder for the learned tree-scoring head.
use super::weights::TreeScorerWeights;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::Allocation;
use crate::resident::buffers::buffer;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    Buffer, DraftProjection, DraftTreeBuildBestFirst, DraftTreeLayerNorm, DraftTreeRmsTail,
    DraftTreeScoreLattice, DraftTreeSortLattice, DraftWeight, Recording,
};
use infer_models::LiteTreeConfig;

/// Output `i32` arrays produced by best-first tree build (`tokens`, `parents`, `depths`).
const TREE_OUTPUT_ARRAYS: usize = 3;

/// Checked byte size of one `elements`-long typed buffer.
fn bytes_of<T>(elements: usize) -> Result<u64> {
    (elements as u64)
        .checked_mul(size_of::<T>() as u64)
        .ok_or_else(|| Error::invalid("self-draft scratch size overflow"))
}

fn checked_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::invalid("self-draft scratch element count overflow"))
}

/// Preallocated device buffers reused across every tree-scoring round.
#[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
pub struct TreeScorerScratch {
    pub config: LiteTreeConfig,
    pub norm: Allocation<f32>,
    pub none_log: Allocation<f32>,
    pub raw: Allocation<f32>,
    pub hp: Allocation<f32>,
    pub mixed: Allocation<f32>,
    pub hidden_feats: Allocation<f32>,
    pub lattice_scores: Allocation<f32>,
    pub sorted_ranks: Allocation<i32>,
    pub sorted_scores: Allocation<f32>,
    pub out_tokens: Allocation<i32>,
    pub out_parents: Allocation<i32>,
    pub out_depths: Allocation<i32>,
}

impl TreeScorerScratch {
    /// Exact device bytes retained by [`Self`] for `cfg` (shared with `DraftQuote`).
    ///
    /// # Errors
    /// Rejects dimensions whose byte product overflows `u64`.
    pub fn scratch_bytes(cfg: LiteTreeConfig) -> Result<u64> {
        let slots = cfg
            .candidates
            .checked_add(1)
            .ok_or_else(|| Error::invalid("self-draft slot count overflow"))?;
        let budget = cfg
            .depth
            .checked_add(1)
            .ok_or_else(|| Error::invalid("self-draft tree budget overflow"))?;
        let lattice = checked_mul(checked_mul(cfg.depth, slots)?, cfg.candidates)?;
        let f32_elems = checked_mul(cfg.depth, cfg.hidden_input_dim)?
            .checked_add(cfg.depth)
            .and_then(|n| n.checked_add(checked_mul(cfg.depth, cfg.proj_rank).ok()?))
            .and_then(|n| n.checked_add(checked_mul(cfg.depth, cfg.proj_rank).ok()?))
            .and_then(|n| n.checked_add(checked_mul(cfg.depth, cfg.proj_rank).ok()?))
            .and_then(|n| n.checked_add(checked_mul(cfg.depth, cfg.hidden_features).ok()?))
            .and_then(|n| n.checked_add(lattice))
            .and_then(|n| n.checked_add(lattice))
            .ok_or_else(|| Error::invalid("self-draft scratch element total overflow"))?;
        let i32_elems = lattice
            .checked_add(checked_mul(budget, TREE_OUTPUT_ARRAYS)?)
            .ok_or_else(|| Error::invalid("self-draft index element total overflow"))?;
        bytes_of::<f32>(f32_elems)?
            .checked_add(bytes_of::<i32>(i32_elems)?)
            .ok_or_else(|| Error::invalid("self-draft scratch byte total overflow"))
    }

    /// Allocate all scratch buffers on `device`.
    ///
    /// # Errors
    /// Fails on dimension overflow or device allocation failure.
    #[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
    pub fn allocate(device: &CudaDevice, cfg: LiteTreeConfig) -> Result<Self> {
        let d = cfg.depth;
        let lattice = checked_mul(checked_mul(d, cfg.slots())?, cfg.candidates)?;
        let budget = cfg.tree_budget();
        let rt = device.runtime();
        Ok(Self {
            config: cfg,
            norm: rt.zeros::<f32>(checked_mul(d, cfg.hidden_input_dim)?)?,
            none_log: rt.zeros::<f32>(d)?,
            raw: rt.zeros::<f32>(checked_mul(d, cfg.proj_rank)?)?,
            hp: rt.zeros::<f32>(checked_mul(d, cfg.proj_rank)?)?,
            mixed: rt.zeros::<f32>(checked_mul(d, cfg.proj_rank)?)?,
            hidden_feats: rt.zeros::<f32>(checked_mul(d, cfg.hidden_features)?)?,
            lattice_scores: rt.zeros::<f32>(lattice)?,
            sorted_ranks: rt.zeros::<i32>(lattice)?,
            sorted_scores: rt.zeros::<f32>(lattice)?,
            out_tokens: rt.zeros::<i32>(budget)?,
            out_parents: rt.zeros::<i32>(budget)?,
            out_depths: rt.zeros::<i32>(budget)?,
        })
    }

    /// Total allocated device bytes across all scratch tensors.
    #[must_use]
    #[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
    pub fn bytes(&self) -> u64 {
        Self::scratch_bytes(self.config).unwrap_or(0)
    }
}

/// Input buffers for one learned tree-scoring and best-first selection pass.
#[derive(Clone, Copy)]
#[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
pub struct TreeScorerInputs<'a> {
    pub hidden: Buffer<'a, f32>,
    pub log_probs: Buffer<'a, f32>,
    pub ids: Buffer<'a, i32>,
    pub root: Buffer<'a, i32>,
}

/// Records one learned tree-scoring and best-first selection pass into a CUDA graph.
#[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
pub struct TreeScorer;

impl TreeScorer {
    /// Record `RMSNorm + tail`, `Wh` projection, `LayerNorm`, `M`/`Wm` projections, lattice
    /// scoring, descending sort, and best-first tree construction.
    ///
    /// # Errors
    /// Fails if geometry mismatches or any kernel recording rejects a buffer.
    #[expect(dead_code, reason = "wired into two-pass executor in Phase 2F")]
    pub fn record_score_and_build(
        device: &CudaDevice,
        recording: &Recording<'_>,
        weights: &TreeScorerWeights,
        scratch: &TreeScorerScratch,
        inputs: TreeScorerInputs<'_>,
    ) -> Result<()> {
        let cfg = weights.config;
        if cfg != scratch.config {
            return Err(Error::invalid(
                "tree scorer weights and scratch geometry differ",
            ));
        }
        let draft = &device.kernels().draft;
        let depth = cfg.depth;
        let proj_rank = cfg.proj_rank;
        draft.tree_rms_tail(
            recording,
            DraftTreeRmsTail {
                norm_out: buffer(&scratch.norm)?,
                none_out: buffer(&scratch.none_log)?,
                hidden: inputs.hidden,
                log_probs: inputs.log_probs,
                depth,
                hidden_dim: cfg.hidden_input_dim,
                candidates: cfg.candidates,
            },
        )?;
        draft.project(
            recording,
            DraftWeight::Dense(weights.w_hidden.bf16_buffer()),
            DraftProjection {
                out: buffer(&scratch.raw)?,
                input: buffer(&scratch.norm)?,
                rows: depth,
                columns: cfg.hidden_input_dim,
            },
        )?;
        draft.tree_layer_norm(
            recording,
            DraftTreeLayerNorm {
                out: buffer(&scratch.hp)?,
                input: buffer(&scratch.raw)?,
                depth,
                dim: proj_rank,
            },
        )?;
        draft.project(
            recording,
            DraftWeight::Dense(weights.m_weight.bf16_buffer()),
            DraftProjection {
                out: buffer(&scratch.mixed)?,
                input: buffer(&scratch.hp)?,
                rows: depth,
                columns: proj_rank,
            },
        )?;
        draft.project(
            recording,
            DraftWeight::Dense(weights.w_mix.bf16_buffer()),
            DraftProjection {
                out: buffer(&scratch.hidden_feats)?,
                input: buffer(&scratch.hp)?,
                rows: depth,
                columns: proj_rank,
            },
        )?;
        Self::record_lattice_and_build(device, recording, weights, scratch, inputs)
    }

    fn record_lattice_and_build(
        device: &CudaDevice,
        recording: &Recording<'_>,
        weights: &TreeScorerWeights,
        scratch: &TreeScorerScratch,
        inputs: TreeScorerInputs<'_>,
    ) -> Result<()> {
        let cfg = weights.config;
        let draft = &device.kernels().draft;
        let depth = cfg.depth;
        draft.tree_score_lattice(
            recording,
            DraftTreeScoreLattice {
                out: buffer(&scratch.lattice_scores)?,
                ids: inputs.ids,
                log_probs: inputs.log_probs,
                root: inputs.root,
                none_log: buffer(&scratch.none_log)?,
                hp: buffer(&scratch.hp)?,
                mixed: buffer(&scratch.mixed)?,
                hidden_feats: buffer(&scratch.hidden_feats)?,
                unary: buffer(&weights.unary)?,
                child_emb: buffer(&weights.child)?,
                parent_emb: buffer(&weights.parent)?,
                mlp0_w: buffer(&weights.mlp0_w)?,
                mlp0_b: buffer(&weights.mlp0_b)?,
                mlp2_w: buffer(&weights.mlp2_w)?,
                mlp2_b: buffer(&weights.mlp2_b)?,
                q_rank: buffer(&weights.q_rank)?,
                log_a: buffer(&weights.log_a)?,
                t_bias: buffer(&weights.t_bias)?,
                eq_w: buffer(&weights.eq_w)?,
                bn_w: buffer(&weights.bn_w)?,
                g_w: buffer(&weights.g_w)?,
                gh_w: buffer(&weights.gh_w)?,
                depth,
                candidates: cfg.candidates,
                proj_rank: cfg.proj_rank,
                mlp_hidden: cfg.mlp_hidden,
                hidden_feats_dim: cfg.hidden_features,
            },
        )?;
        draft.tree_sort_lattice(
            recording,
            DraftTreeSortLattice {
                out_ranks: buffer(&scratch.sorted_ranks)?,
                out_scores: buffer(&scratch.sorted_scores)?,
                scores: buffer(&scratch.lattice_scores)?,
                depth,
                candidates: cfg.candidates,
            },
        )?;
        draft.tree_build_best_first(
            recording,
            DraftTreeBuildBestFirst {
                out_tokens: buffer(&scratch.out_tokens)?,
                out_parents: buffer(&scratch.out_parents)?,
                out_depths: buffer(&scratch.out_depths)?,
                srank: buffer(&scratch.sorted_ranks)?,
                sscore: buffer(&scratch.sorted_scores)?,
                ids: inputs.ids,
                seed: inputs.root,
                rows: depth,
                candidates: cfg.candidates,
                budget: cfg.tree_budget(),
            },
        )
    }
}
