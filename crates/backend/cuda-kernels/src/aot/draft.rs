//! Driver-only fatbin implementation of speculative block drafting (`draft-ops.fatbin`,
//! `core-ops.fatbin`, and `hyper-ops.fatbin`).
use super::attention::record_stacked_draft;
use super::core_module::{
    CoreEntries, ModuleCache, core_entries, idx, load_cached, record_3d, record_kernel, u32_of,
};
use super::driver::Function;
use super::runtime::{Argument, LaunchSpec};
use super::stream_residual::draft_select_walk;
use crate::contract::attention::stacked_mma_serves;
use crate::contract::buffer::{Bf16, Buffer, Fp8};
use crate::contract::draft::{
    DRAFT_ROW_TILE, Draft, DraftAddNorm, DraftAttention, DraftCandBase, DraftCausalWalk, DraftConv,
    DraftFactorScores, DraftGatedMsg, DraftGatherExactPred, DraftL2ScaleNorm, DraftNorm,
    DraftPlainRmsNorm, DraftPreparePred, DraftPrepareRead, DraftProjection, DraftRefineScores,
    DraftRingStore, DraftRmsResidual, DraftRope, DraftSplit, DraftTop, DraftTreeBuildBestFirst,
    DraftTreeLayerNorm, DraftTreeLogSoftmaxTopK, DraftTreePrepareVerify, DraftTreeRmsTail,
    DraftTreeScoreLattice, DraftTreeSortLattice, DraftWalk, DraftWeight,
};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};
use infer_ir::KvCacheEncoding;
use std::sync::{Arc, OnceLock};

const DRAFT_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/draft-ops.fatbin"));
const THREADS: u32 = 256;
const WARP_THREADS: u32 = 32;
/// Vocabulary columns one candidate launch block holds in registers (`TOP_THREAD_COLUMNS` in
/// `attention.cuh` times its threads).
const TOP_SEGMENT_COLUMNS: usize = 2048;
const MMA_SMALL_M: usize = 32;
const MMA_SMALL_N: usize = 64;
const MMA_SMALL_THREADS: u32 = 128;
const MMA_WIDE_M: usize = 64;
const MMA_WIDE_N: usize = 128;
const MMA_WIDE_THREADS: u32 = 256;
/// Largest `gridDim.y` a launch accepts.
const MAX_GRID_Y: usize = 65_535;
const MAX_ATTN_DIM: usize = 512;
const COEFF_STRIDE_FACTOR: usize = 4;
const TREE_SCORE_THREADS: u32 = 128;
const TREE_SORT_THREADS: u32 = 64;
const TREE_META_FIELDS: usize = 4;
const TREE_MAX_CANDIDATES: usize = 64;
const TREE_MAX_BUDGET: usize = 32;
const TREE_MAX_STATIC_SMEM_BYTES: usize = 48 * 1024;

const ENTRIES: [&str; 15] = [
    "draft_gemm_bf16",
    "draft_gemm_bf16_m64",
    "draft_gemm_fp8",
    "draft_gemm_fp8_m64",
    "draft_gemm_fp8_block",
    "draft_gemm_fp8_block_m64",
    "draft_fp8_split",
    "draft_reduce_scaled",
    "draft_add_norm",
    "draft_embed",
    "draft_grouped_conv",
    "draft_rope_rows",
    "draft_ring_store",
    "draft_block_attention",
    "draft_top_partial",
];

const EXTRA_ENTRIES: [&str; 21] = [
    "draft_top_finish",
    "draft_select_walk",
    "draft_l2_scale_norm",
    "draft_rms_norm_plain",
    "draft_spine_prepare_pred",
    "draft_spine_gated_msg",
    "draft_spine_rms_residual",
    "draft_spine_gather_exact_pred",
    "draft_spine_refine_scores",
    "draft_spine_walk",
    "draft_spine_prepare_read",
    "draft_spine_cand_base",
    "draft_spine_cand_base_fp8",
    "draft_spine_factor_scores",
    "draft_tree_rms_tail",
    "draft_tree_layer_norm",
    "draft_tree_score_lattice",
    "draft_tree_sort_lattice",
    "draft_tree_build_best_first",
    "draft_tree_log_softmax_topk",
    "draft_tree_prepare_verify",
];

fn draft_entries(ordinal: usize) -> Result<Arc<CoreEntries>> {
    static ALL_ENTRIES: [&str; 36] = [
        ENTRIES[0],
        ENTRIES[1],
        ENTRIES[2],
        ENTRIES[3],
        ENTRIES[4],
        ENTRIES[5],
        ENTRIES[6],
        ENTRIES[7],
        ENTRIES[8],
        ENTRIES[9],
        ENTRIES[10],
        ENTRIES[11],
        ENTRIES[12],
        ENTRIES[13],
        ENTRIES[14],
        EXTRA_ENTRIES[0],
        EXTRA_ENTRIES[1],
        EXTRA_ENTRIES[2],
        EXTRA_ENTRIES[3],
        EXTRA_ENTRIES[4],
        EXTRA_ENTRIES[5],
        EXTRA_ENTRIES[6],
        EXTRA_ENTRIES[7],
        EXTRA_ENTRIES[8],
        EXTRA_ENTRIES[9],
        EXTRA_ENTRIES[10],
        EXTRA_ENTRIES[11],
        EXTRA_ENTRIES[12],
        EXTRA_ENTRIES[13],
        EXTRA_ENTRIES[14],
        EXTRA_ENTRIES[15],
        EXTRA_ENTRIES[16],
        EXTRA_ENTRIES[17],
        EXTRA_ENTRIES[18],
        EXTRA_ENTRIES[19],
        EXTRA_ENTRIES[20],
    ];
    static LOADED: ModuleCache = OnceLock::new();
    load_cached(&LOADED, ordinal, "draft-ops", DRAFT_FATBIN, &ALL_ENTRIES)
}

/// Preload `draft-ops` fatbin entries on `ordinal` outside stream capture.
pub(super) fn preload(ordinal: usize) {
    let _ = draft_entries(ordinal);
}

fn cand_base_head<'a>(
    recording: &Recording<'_>,
    entries: &'a CoreEntries,
    lm_head: DraftWeight<'_>,
    hidden: usize,
    args: &mut Vec<Argument>,
) -> Result<&'a Arc<Function>> {
    match lm_head {
        DraftWeight::Dense(weight) => {
            if weight.is_empty() || !weight.len().is_multiple_of(hidden) {
                return Err(Error::invalid("draft cand_base lm_head geometry invalid"));
            }
            recording.retain(weight);
            args.push(Argument::buffer(weight));
            entries.function("draft_spine_cand_base")
        }
        DraftWeight::Fp8 { weight, scales } => {
            if weight.is_empty() || !weight.len().is_multiple_of(hidden) {
                return Err(Error::invalid("draft cand_base lm_head geometry invalid"));
            }
            let vocab = weight.len() / hidden;
            let _ = scales.require("draft cand_base lm_head scales", vocab)?;
            recording.retain(weight);
            recording.retain(scales);
            args.push(Argument::buffer(weight));
            args.push(Argument::buffer(scales));
            entries.function("draft_spine_cand_base_fp8")
        }
        DraftWeight::Fp8Block {
            weight,
            scales,
            scale_columns,
        } => {
            if scale_columns == 0
                || !hidden.is_multiple_of(scale_columns)
                || weight.is_empty()
                || !weight.len().is_multiple_of(hidden)
            {
                return Err(Error::invalid(
                    "draft cand_base FP8 block lm_head geometry invalid",
                ));
            }
            let vocab = weight.len() / hidden;
            let _ = scales.require(
                "draft cand_base lm_head block scales",
                vocab * scale_columns,
            )?;
            recording.retain(weight);
            recording.retain(scales);
            args.push(Argument::buffer(weight));
            args.push(Argument::buffer(scales));
            entries.function("draft_spine_cand_base_fp8")
        }
    }
}

/// Block-draft kernels backed by `draft-ops.fatbin`, `core-ops.fatbin`, and `hyper-ops.fatbin`.
pub struct FatbinDraft {
    ordinal: usize,
}

fn retain_lattice_buffers(
    recording: &Recording<'_>,
    op: &DraftTreeScoreLattice<'_>,
    (slots, mlp_in, mlp_out, lattice): (usize, usize, usize, usize),
) -> Result<()> {
    let _ = op.out.require("tree_score_lattice out", lattice)?;
    let _ = op
        .ids
        .require("tree_score_lattice ids", op.depth * op.candidates)?;
    let _ = op
        .log_probs
        .require("tree_score_lattice log_probs", op.depth * op.candidates)?;
    let _ = op.root.require("tree_score_lattice root", 1)?;
    let _ = op
        .none_log
        .require("tree_score_lattice none_log", op.depth)?;
    let _ = op
        .hp
        .require("tree_score_lattice hp", op.depth * op.proj_rank)?;
    let _ = op
        .mixed
        .require("tree_score_lattice mixed", op.depth * op.proj_rank)?;
    let _ = op.hidden_feats.require(
        "tree_score_lattice hidden_feats",
        op.depth * op.hidden_feats_dim,
    )?;
    let _ = op
        .mlp0_w
        .require("tree_score_lattice mlp0_w", op.mlp_hidden * mlp_in)?;
    let _ = op
        .mlp0_b
        .require("tree_score_lattice mlp0_b", op.mlp_hidden)?;
    let _ = op
        .mlp2_w
        .require("tree_score_lattice mlp2_w", mlp_out * op.mlp_hidden)?;
    let _ = op.mlp2_b.require("tree_score_lattice mlp2_b", mlp_out)?;
    let _ = op.q_rank.require("tree_score_lattice q_rank", 2 * slots)?;
    let _ = op.log_a.require("tree_score_lattice log_a", op.depth)?;
    let _ = op.t_bias.require("tree_score_lattice t_bias", lattice)?;
    let _ = op.eq_w.require("tree_score_lattice eq_w", op.depth)?;
    let _ = op.bn_w.require("tree_score_lattice bn_w", op.depth)?;
    let _ = op
        .g_w
        .require("tree_score_lattice g_w", op.depth * op.proj_rank)?;
    let _ = op
        .gh_w
        .require("tree_score_lattice gh_w", op.depth * op.proj_rank)?;
    for buf in [
        op.out,
        op.log_probs,
        op.none_log,
        op.hp,
        op.mixed,
        op.hidden_feats,
        op.unary,
        op.child_emb,
        op.parent_emb,
        op.mlp0_w,
        op.mlp0_b,
        op.mlp2_w,
        op.mlp2_b,
        op.q_rank,
        op.log_a,
        op.t_bias,
        op.eq_w,
        op.bn_w,
        op.g_w,
        op.gh_w,
    ] {
        recording.retain(buf);
    }
    recording.retain(op.ids);
    recording.retain(op.root);
    Ok(())
}

impl FatbinDraft {
    /// Build the block-draft launcher for `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Forwards validated FP8 block projection parameters to the fatbin kernel"
    )]
    fn record_fp8_block_project(
        recording: &Recording<'_>,
        entries: &CoreEntries,
        grid: (u32, u32, u32),
        threads: (u32, u32, u32),
        entry: &'static str,
        projection: DraftProjection<'_>,
        outputs: usize,
        weights: Buffer<'_, Fp8>,
        scales: Buffer<'_, f32>,
        scale_columns: usize,
    ) -> Result<()> {
        if scale_columns == 0 || !projection.columns.is_multiple_of(scale_columns) {
            return Err(Error::invalid("draft fp8 block scale_columns invalid"));
        }
        let block_cols = projection.columns / scale_columns;
        let _ = weights.require("draft fp8 weight", outputs * projection.columns)?;
        let _ = scales.require("draft fp8 block scales", outputs * scale_columns)?;
        recording.retain(weights);
        recording.retain(scales);
        let function = entries.function(entry)?;
        record_kernel(
            recording,
            function,
            grid,
            threads,
            false,
            vec![
                Argument::buffer(projection.out),
                Argument::buffer(projection.input),
                Argument::buffer(weights),
                Argument::buffer(scales),
                Argument::I32(idx(projection.rows)?),
                Argument::I32(idx(outputs)?),
                Argument::I32(idx(projection.columns)?),
                Argument::I32(idx(scale_columns)?),
                Argument::I32(idx(block_cols)?),
            ],
        )
    }

    fn mma_launch(rows: usize, outputs: usize) -> Result<MmaLaunch> {
        let wide = rows > MMA_SMALL_M;
        let (tile_m, tile_n, threads) = if wide {
            (MMA_WIDE_M, MMA_WIDE_N, MMA_WIDE_THREADS)
        } else {
            (MMA_SMALL_M, MMA_SMALL_N, MMA_SMALL_THREADS)
        };
        Ok(MmaLaunch {
            row_tiles: u32_of(rows.div_ceil(tile_m))?,
            output_tiles: outputs.div_ceil(tile_n),
            threads: (threads, 1, 1),
            wide,
        })
    }
}

/// Launch configuration for a draft Tensor Core GEMM.
struct MmaLaunch {
    row_tiles: u32,
    output_tiles: usize,
    threads: (u32, u32, u32),
    wide: bool,
}

impl MmaLaunch {
    /// Grid of the BF16 entries: row tiles on x, so the row tiles sharing one weight tile run
    /// together and read it from DRAM once (a draft head streams its whole weight per row tile
    /// otherwise); output tiles on y.
    ///
    /// # Errors
    /// Fails when the output tiles exceed `gridDim.y`.
    fn rows_first(&self) -> Result<(u32, u32, u32)> {
        if self.output_tiles > MAX_GRID_Y {
            return Err(Error::invalid(
                "draft projection outputs exceed the MMA grid",
            ));
        }
        Ok((self.row_tiles, u32_of(self.output_tiles)?, 1))
    }

    /// Grid of the FP8 entries: output tiles on x, row tiles on y.
    fn outputs_first(&self) -> Result<(u32, u32, u32)> {
        Ok((u32_of(self.output_tiles)?, self.row_tiles, 1))
    }
}

impl Draft for FatbinDraft {
    fn project(
        &self,
        recording: &Recording<'_>,
        weight: DraftWeight<'_>,
        projection: DraftProjection<'_>,
    ) -> Result<()> {
        let DraftProjection {
            out,
            input,
            rows,
            columns,
        } = projection;
        if rows == 0 || columns == 0 || !out.len().is_multiple_of(rows) || out.is_empty() {
            return Err(Error::invalid("draft projection geometry invalid"));
        }
        let outputs = out.len() / rows;
        let _ = input.require("draft projection input", rows * columns)?;
        recording.retain(out);
        recording.retain(input);

        let entries = draft_entries(self.ordinal)?;
        let launch = Self::mma_launch(rows, outputs)?;
        let (threads, wide) = (launch.threads, launch.wide);

        match weight {
            DraftWeight::Dense(weights) => {
                let _ = weights.require("draft bf16 weight", outputs * columns)?;
                recording.retain(weights);
                let entry = if wide {
                    "draft_gemm_bf16_m64"
                } else {
                    "draft_gemm_bf16"
                };
                let function = entries.function(entry)?;
                record_kernel(
                    recording,
                    function,
                    launch.rows_first()?,
                    threads,
                    false,
                    vec![
                        Argument::buffer(out),
                        Argument::buffer(input),
                        Argument::buffer(weights),
                        Argument::I32(idx(rows)?),
                        Argument::I32(idx(outputs)?),
                        Argument::I32(idx(columns)?),
                    ],
                )
            }
            DraftWeight::Fp8 {
                weight: weights,
                scales,
            } => {
                let _ = weights.require("draft fp8 weight", outputs * columns)?;
                let _ = scales.require("draft fp8 scales", outputs)?;
                recording.retain(weights);
                recording.retain(scales);
                let entry = if wide {
                    "draft_gemm_fp8_m64"
                } else {
                    "draft_gemm_fp8"
                };
                let function = entries.function(entry)?;
                record_kernel(
                    recording,
                    function,
                    launch.outputs_first()?,
                    threads,
                    false,
                    vec![
                        Argument::buffer(out),
                        Argument::buffer(input),
                        Argument::buffer(weights),
                        Argument::buffer(scales),
                        Argument::I32(idx(rows)?),
                        Argument::I32(idx(outputs)?),
                        Argument::I32(idx(columns)?),
                    ],
                )
            }
            DraftWeight::Fp8Block {
                weight: weights,
                scales,
                scale_columns,
            } => Self::record_fp8_block_project(
                recording,
                &entries,
                launch.outputs_first()?,
                threads,
                if wide {
                    "draft_gemm_fp8_block_m64"
                } else {
                    "draft_gemm_fp8_block"
                },
                projection,
                outputs,
                weights,
                scales,
                scale_columns,
            ),
        }
    }

    fn project_split(&self, recording: &Recording<'_>, split: DraftSplit<'_>) -> Result<()> {
        let DraftProjection {
            out,
            input,
            rows,
            columns,
        } = split.projection;
        if rows == 0
            || rows > DRAFT_ROW_TILE
            || columns == 0
            || split.splits == 0
            || split.k_tiles == 0
            || !out.len().is_multiple_of(rows)
            || out.is_empty()
        {
            return Err(Error::invalid("draft split projection geometry invalid"));
        }
        let outputs = out.len() / rows;
        let _ = input.require("draft split input", rows * columns)?;
        let _ = split
            .weight
            .require("draft split weight", outputs * columns)?;
        let _ = split.scales.require("draft split scales", outputs)?;
        let _ = split.partials.require(
            "draft split partials",
            split.splits * DRAFT_ROW_TILE * outputs,
        )?;
        recording.retain(out);
        recording.retain(input);
        recording.retain(split.weight);
        recording.retain(split.scales);
        recording.retain(split.partials);

        let entries = draft_entries(self.ordinal)?;
        let split_fn = entries.function("draft_fp8_split")?;
        record_kernel(
            recording,
            split_fn,
            (
                u32_of(outputs.div_ceil(MMA_SMALL_N))?,
                u32_of(rows.div_ceil(MMA_SMALL_M))?,
                u32_of(split.splits)?,
            ),
            (MMA_SMALL_THREADS, 1, 1),
            false,
            vec![
                Argument::buffer(split.partials),
                Argument::buffer(input),
                Argument::buffer(split.weight),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(outputs)?),
                Argument::I32(idx(columns)?),
                Argument::I32(idx(split.k_tiles)?),
            ],
        )?;

        let reduce_fn = entries.function("draft_reduce_scaled")?;
        let blocks = u32_of(out.len().div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            reduce_fn,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(split.partials),
                Argument::buffer(split.scales),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(outputs)?),
                Argument::I32(idx(split.splits)?),
            ],
        )
    }

    fn norm(&self, recording: &Recording<'_>, norm: DraftNorm<'_>) -> Result<()> {
        if norm.dim == 0 || !norm.out.len().is_multiple_of(norm.dim) || norm.out.is_empty() {
            return Err(Error::invalid("draft norm geometry invalid"));
        }
        let rows = norm.out.len() / norm.dim;
        let _ = norm.input.require("draft norm input", norm.out.len())?;
        let _ = norm.weight.require("draft norm weight", norm.dim)?;
        recording.retain(norm.out);
        recording.retain(norm.input);
        recording.retain(norm.weight);

        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_rms_norm")?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(norm.out),
                Argument::buffer(norm.input),
                Argument::buffer(norm.weight),
                Argument::Address(0),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(norm.dim)?),
                Argument::I32(0),
                Argument::F32(norm.epsilon),
                Argument::F32(0.0),
            ],
        )
    }

    fn add_norm(&self, recording: &Recording<'_>, add: DraftAddNorm<'_>) -> Result<()> {
        let norm = add.norm;
        if norm.dim == 0 || !norm.out.len().is_multiple_of(norm.dim) || norm.out.is_empty() {
            return Err(Error::invalid("draft add_norm geometry invalid"));
        }
        let rows = norm.out.len() / norm.dim;
        let _ = add
            .stream
            .require("draft add_norm stream", norm.out.len())?;
        let _ = norm
            .input
            .require("draft add_norm residual", norm.out.len())?;
        let _ = add.delta.require("draft add_norm delta", norm.out.len())?;
        let _ = norm.weight.require("draft add_norm weight", norm.dim)?;
        for buf in [norm.out, add.stream, norm.input, add.delta, norm.weight] {
            recording.retain(buf);
        }

        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_add_norm")?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(norm.out),
                Argument::buffer(add.stream),
                Argument::buffer(norm.input),
                Argument::buffer(add.delta),
                Argument::buffer(norm.weight),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(norm.dim)?),
                Argument::F32(norm.epsilon),
            ],
        )
    }

    fn embed(
        &self,
        recording: &Recording<'_>,
        shape: [usize; 2],
        out: Buffer<'_, f32>,
        table: Buffer<'_, Bf16>,
        tokens: Buffer<'_, i32>,
    ) -> Result<()> {
        let [columns, _tile] = shape;
        let rows = tokens.len();
        if rows == 0 || columns == 0 || !table.len().is_multiple_of(columns) || table.is_empty() {
            return Err(Error::invalid("draft embed geometry invalid"));
        }
        let _ = out.require("draft embed output", rows * columns)?;
        recording.retain(out);
        recording.retain(table);
        recording.retain(tokens);

        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_embed")?;
        let blocks = u32_of(out.len().div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(table),
                Argument::buffer(tokens),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(columns)?),
            ],
        )
    }

    fn conv(&self, recording: &Recording<'_>, conv: DraftConv<'_>) -> Result<()> {
        if conv.rows == 0
            || conv.hidden == 0
            || conv.group_size == 0
            || conv.groups == 0
            || conv.block == 0
        {
            return Err(Error::invalid("draft conv extents must be positive"));
        }
        let elems = conv.rows * conv.hidden;
        let _ = conv.out.require("draft conv out", elems)?;
        let _ = conv.input.require("draft conv input", elems)?;
        if !conv.coefficients.len().is_multiple_of(conv.rows) || conv.coefficients.is_empty() {
            return Err(Error::invalid("draft conv coefficients extent invalid"));
        }
        let coeff_stride = conv.coefficients.len() / conv.rows;
        let _ = conv
            .base
            .require("draft conv base", COEFF_STRIDE_FACTOR * conv.hidden)?;
        recording.retain(conv.out);
        recording.retain(conv.input);
        recording.retain(conv.coefficients);
        recording.retain(conv.base);

        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_grouped_conv")?;
        let blocks = u32_of(elems.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(conv.out),
                Argument::buffer(conv.input),
                Argument::buffer(conv.coefficients),
                Argument::buffer(conv.base),
                Argument::I32(idx(conv.rows)?),
                Argument::I32(idx(conv.hidden)?),
                Argument::I32(idx(conv.group_size)?),
                Argument::I32(idx(conv.groups)?),
                Argument::I32(idx(conv.block)?),
                Argument::I32(conv.side),
                Argument::I32(idx(coeff_stride)?),
            ],
        )
    }

    fn rope(&self, recording: &Recording<'_>, rope: DraftRope<'_>) -> Result<()> {
        if rope.dim == 0
            || rope.heads == 0
            || !rope.dim.is_multiple_of(2)
            || !rope.out.len().is_multiple_of(rope.dim)
            || rope.out.is_empty()
        {
            return Err(Error::invalid("draft rope geometry invalid"));
        }
        let rows = rope.out.len() / rope.dim;
        if !rows.is_multiple_of(rope.heads) {
            return Err(Error::invalid("draft rope rows must divide by heads"));
        }
        let half = rope.dim / 2;
        let _ = rope.input.require("draft rope input", rope.out.len())?;
        let _ = rope.frequencies.require("draft rope frequencies", half)?;
        let _ = rope
            .positions
            .require("draft rope positions", rows / rope.heads)?;
        recording.retain(rope.out);
        recording.retain(rope.input);
        recording.retain(rope.frequencies);
        recording.retain(rope.positions);

        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_rope_rows")?;
        let blocks = u32_of(rope.out.len().div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(rope.out),
                Argument::buffer(rope.input),
                Argument::buffer(rope.frequencies),
                Argument::buffer(rope.positions),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(rope.heads)?),
                Argument::I32(idx(rope.dim)?),
            ],
        )
    }

    fn ring_store(&self, recording: &Recording<'_>, store: DraftRingStore<'_>) -> Result<()> {
        if store.rows == 0 || store.heads == 0 || store.dim == 0 || store.ring_rows == 0 {
            return Err(Error::invalid("draft ring_store extents must be positive"));
        }
        let _ = store
            .ring
            .require("draft ring", store.heads * store.capacity * store.dim)?;
        let _ = store
            .input
            .require("draft ring input", store.rows * store.heads * store.dim)?;
        let _ = store.rings.require("draft rings", store.rows)?;
        let _ = store
            .positions
            .require("draft ring positions", store.rows)?;
        recording.retain(store.ring);
        recording.retain(store.input);
        recording.retain(store.rings);
        recording.retain(store.positions);

        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_ring_store")?;
        let blocks = u32_of(store.input.len().div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(store.ring),
                Argument::buffer(store.input),
                Argument::buffer(store.rings),
                Argument::buffer(store.positions),
                Argument::I32(idx(store.rows)?),
                Argument::I32(idx(store.heads)?),
                Argument::I32(idx(store.dim)?),
                Argument::I32(idx(store.capacity)?),
                Argument::I32(idx(store.ring_rows)?),
            ],
        )
    }

    fn attend(&self, recording: &Recording<'_>, attention: DraftAttention<'_>) -> Result<()> {
        let DraftAttention {
            out,
            queries,
            keys,
            values,
            bases,
            rings,
            rows,
            kv_heads,
            group,
            dim,
            capacity,
            block,
            ring_rows,
            window,
            causal,
            split,
        } = attention;
        if rows == 0
            || kv_heads == 0
            || group == 0
            || dim == 0
            || dim > MAX_ATTN_DIM
            || block == 0
            || ring_rows == 0
            || window == 0
            || !rows.is_multiple_of(block)
        {
            return Err(Error::invalid("draft attention geometry invalid"));
        }
        let width = group * dim;
        let slots = rows / block;
        let _ = out.require("draft attention out", rows * kv_heads * width)?;
        let _ = queries.require("draft attention q", rows * kv_heads * width)?;
        let _ = keys.require("draft attention k", kv_heads * capacity * dim)?;
        let _ = values.require("draft attention v", kv_heads * capacity * dim)?;
        let _ = bases.require("draft attention bases", slots)?;
        let _ = rings.require("draft attention rings", slots)?;
        let stacked_rows = block
            .checked_mul(group)
            .ok_or_else(|| Error::invalid("draft attention rows overflow"))?;
        if let Some(split) = split
            && stacked_mma_serves(stacked_rows, dim, KvCacheEncoding::Bf16)
        {
            return record_stacked_draft(self.ordinal, recording, &attention, split);
        }
        for buf in [out, queries] {
            recording.retain(buf);
        }
        for buf in [keys, values] {
            recording.retain(buf);
        }
        recording.retain(bases);
        recording.retain(rings);

        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_block_attention")?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, u32_of(kv_heads * group)?, 1),
            WARP_THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(queries),
                Argument::buffer(keys),
                Argument::buffer(values),
                Argument::buffer(bases),
                Argument::buffer(rings),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(kv_heads)?),
                Argument::I32(idx(group)?),
                Argument::I32(idx(dim)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(idx(block)?),
                Argument::I32(idx(ring_rows)?),
                Argument::I32(idx(window)?),
                Argument::I32(i32::from(causal)),
            ],
        )
    }

    fn gated_product(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        gate: Buffer<'_, f32>,
        up: Buffer<'_, f32>,
    ) -> Result<()> {
        let len = out.len();
        let _ = gate.require("draft gate", len)?;
        let _ = up.require("draft up", len)?;
        if len == 0 {
            return Ok(());
        }
        recording.retain(out);
        recording.retain(gate);
        recording.retain(up);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_mlp_silu_mul")?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(gate),
                Argument::buffer(up),
                Argument::I32(idx(len)?),
            ],
        )
    }

    fn top_candidates(&self, recording: &Recording<'_>, top: DraftTop<'_>) -> Result<()> {
        if top.rows == 0 || top.vocabulary == 0 || top.top_block == 0 || top.top_k == 0 {
            return Err(Error::invalid("draft top extents must be positive"));
        }
        if top.top_block > TOP_SEGMENT_COLUMNS {
            return Err(Error::unsupported(
                "draft top segment wider than its kernel holds",
            ));
        }
        let blocks = top.vocabulary.div_ceil(top.top_block);
        let merged = blocks * top.top_k;
        let _ = top
            .partial_values
            .require("draft partial values", top.rows * merged)?;
        let _ = top
            .partial_ids
            .require("draft partial ids", top.rows * merged)?;
        let _ = top.unary.require("draft unary", top.rows * top.top_k)?;
        let _ = top
            .candidates
            .require("draft candidates", top.rows * top.top_k)?;
        let _ = top
            .logits
            .require("draft logits", top.rows * top.vocabulary)?;
        recording.retain(top.partial_values);
        recording.retain(top.partial_ids);
        recording.retain(top.unary);
        recording.retain(top.candidates);
        recording.retain(top.logits);

        let entries = draft_entries(self.ordinal)?;
        let partial_fn = entries.function("draft_top_partial")?;
        record_3d(
            recording,
            partial_fn,
            (u32_of(top.rows)?, u32_of(blocks)?, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(top.partial_values),
                Argument::buffer(top.partial_ids),
                Argument::buffer(top.logits),
                Argument::I32(idx(top.rows)?),
                Argument::I32(idx(top.vocabulary)?),
                Argument::I32(idx(top.top_block)?),
                Argument::I32(idx(top.top_k)?),
                Argument::I32(idx(blocks)?),
            ],
        )?;

        let finish_fn = entries.function("draft_top_finish")?;
        record_3d(
            recording,
            finish_fn,
            (u32_of(top.rows)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(top.unary),
                Argument::buffer(top.candidates),
                Argument::buffer(top.partial_values),
                Argument::buffer(top.partial_ids),
                Argument::I32(idx(top.rows)?),
                Argument::I32(idx(merged)?),
                Argument::I32(idx(top.top_k)?),
            ],
        )
    }

    fn walk(&self, recording: &Recording<'_>, walk: DraftWalk<'_>) -> Result<()> {
        if draft_select_walk(self.ordinal, recording, &walk)? {
            return Ok(());
        }
        if walk.slots == 0 || walk.block == 0 || walk.top_k == 0 || walk.rank == 0 {
            return Err(Error::invalid("draft walk extents must be positive"));
        }
        let _ = walk
            .tokens
            .require("draft walk tokens", walk.slots * walk.block)?;
        let _ = walk
            .candidates
            .require("draft walk candidates", walk.rows * walk.top_k)?;
        let _ = walk
            .unary
            .require("draft walk unary", walk.rows * walk.top_k)?;
        let _ = walk
            .selector
            .require("draft walk selector", walk.rows * walk.rank)?;
        let _ = walk.anchors.require("draft walk anchors", walk.slots)?;
        recording.retain(walk.tokens);
        recording.retain(walk.candidates);
        recording.retain(walk.unary);
        recording.retain(walk.selector);
        recording.retain(walk.predecessor);
        recording.retain(walk.successor);
        recording.retain(walk.anchors);

        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_select_walk")?;
        record_3d(
            recording,
            function,
            (u32_of(walk.slots)?, 1, 1),
            1,
            false,
            vec![
                Argument::buffer(walk.tokens),
                Argument::buffer(walk.candidates),
                Argument::buffer(walk.unary),
                Argument::buffer(walk.selector),
                Argument::buffer(walk.predecessor),
                Argument::buffer(walk.successor),
                Argument::buffer(walk.anchors),
                Argument::I32(idx(walk.slots)?),
                Argument::I32(idx(walk.rank)?),
                Argument::I32(idx(walk.top_k)?),
                Argument::I32(idx(walk.block)?),
            ],
        )
    }

    fn l2_scale_norm(&self, recording: &Recording<'_>, op: DraftL2ScaleNorm<'_>) -> Result<()> {
        if op.rows == 0 || op.dim == 0 {
            return Err(Error::invalid(
                "draft l2_scale_norm extents must be positive",
            ));
        }
        let len = op.rows * op.dim;
        let _ = op.out.require("draft l2_scale_norm out", len)?;
        let _ = op.input.require("draft l2_scale_norm input", len)?;
        recording.retain(op.out);
        recording.retain(op.input);
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_l2_scale_norm")?;
        record_3d(
            recording,
            function,
            (u32_of(op.rows)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(op.out),
                Argument::buffer(op.input),
                Argument::I32(idx(op.rows)?),
                Argument::I32(idx(op.dim)?),
                Argument::F32(op.scale_num),
                Argument::F32(op.eps),
            ],
        )
    }

    fn plain_rms_norm(&self, recording: &Recording<'_>, op: DraftPlainRmsNorm<'_>) -> Result<()> {
        if op.rows == 0 || op.dim == 0 {
            return Err(Error::invalid(
                "draft plain_rms_norm extents must be positive",
            ));
        }
        let len = op.rows * op.dim;
        let _ = op.out.require("draft plain_rms_norm out", len)?;
        let _ = op.input.require("draft plain_rms_norm input", len)?;
        recording.retain(op.out);
        recording.retain(op.input);
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_rms_norm_plain")?;
        record_3d(
            recording,
            function,
            (u32_of(op.rows)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(op.out),
                Argument::buffer(op.input),
                Argument::I32(idx(op.rows)?),
                Argument::I32(idx(op.dim)?),
                Argument::F32(op.eps),
            ],
        )
    }

    fn prepare_pred(&self, recording: &Recording<'_>, op: DraftPreparePred<'_>) -> Result<()> {
        if op.slots == 0 || op.block < 2 || op.transfer_dim == 0 || op.codebook.is_empty() {
            return Err(Error::invalid("draft prepare_pred geometry invalid"));
        }
        let steps = op.block - 1;
        let _ = op
            .out
            .require("draft prepare_pred out", op.slots * steps * op.transfer_dim)?;
        let _ = op.features.require(
            "draft prepare_pred features",
            op.slots * op.block * op.transfer_dim,
        )?;
        let _ = op.anchors.require("draft prepare_pred anchors", op.slots)?;
        recording.retain(op.out);
        recording.retain(op.features);
        recording.retain(op.codebook);
        recording.retain(op.anchors);
        let blocks = u32_of((op.slots * steps * op.transfer_dim).div_ceil(THREADS as usize))?;
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_spine_prepare_pred")?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(op.out),
                Argument::buffer(op.features),
                Argument::buffer(op.codebook),
                Argument::buffer(op.anchors),
                Argument::I32(idx(op.slots)?),
                Argument::I32(idx(op.block)?),
                Argument::I32(idx(op.transfer_dim)?),
                Argument::F32(op.scale_num),
            ],
        )
    }

    fn gated_msg(&self, recording: &Recording<'_>, op: DraftGatedMsg<'_>) -> Result<()> {
        if op.slots == 0
            || op.steps == 0
            || op.recv_repeat == 0
            || op.msg_dim == 0
            || op.recv_block < op.steps + op.recv_offset
        {
            return Err(Error::invalid("draft gated_msg geometry invalid"));
        }
        let rows = op.slots * op.steps * op.recv_repeat;
        let total = rows * op.msg_dim;
        let _ = op.out.require("draft gated_msg out", total)?;
        let _ = op.recv_gate.require(
            "draft gated_msg recv_gate",
            op.slots * op.recv_block * op.msg_dim,
        )?;
        let _ = op.pred_gate.require("draft gated_msg pred_gate", total)?;
        let _ = op.msg.require("draft gated_msg msg", total)?;
        let _ = op.bias.require("draft gated_msg bias", op.msg_dim)?;
        recording.retain(op.out);
        recording.retain(op.recv_gate);
        recording.retain(op.pred_gate);
        recording.retain(op.msg);
        recording.retain(op.bias);
        let blocks = u32_of(total.div_ceil(THREADS as usize))?;
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_spine_gated_msg")?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(op.out),
                Argument::buffer(op.recv_gate),
                Argument::buffer(op.pred_gate),
                Argument::buffer(op.msg),
                Argument::buffer(op.bias),
                Argument::I32(idx(op.slots)?),
                Argument::I32(idx(op.steps)?),
                Argument::I32(idx(op.recv_block)?),
                Argument::I32(idx(op.recv_offset)?),
                Argument::I32(idx(op.recv_repeat)?),
                Argument::I32(idx(op.msg_dim)?),
            ],
        )
    }

    fn rms_residual(&self, recording: &Recording<'_>, op: DraftRmsResidual<'_>) -> Result<()> {
        if op.slots == 0 || op.block < 2 || op.hidden == 0 {
            return Err(Error::invalid("draft rms_residual geometry invalid"));
        }
        let rows = op.slots * op.block;
        let _ = op.out.require("draft rms_residual out", rows * op.hidden)?;
        let _ = op.pre.require("draft rms_residual pre", rows * op.hidden)?;
        let _ = op.write_out.require(
            "draft rms_residual write_out",
            op.slots * (op.block - 1) * op.hidden,
        )?;
        recording.retain(op.out);
        recording.retain(op.pre);
        recording.retain(op.write_out);
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_spine_rms_residual")?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(op.out),
                Argument::buffer(op.pre),
                Argument::buffer(op.write_out),
                Argument::I32(idx(op.slots)?),
                Argument::I32(idx(op.block)?),
                Argument::I32(idx(op.hidden)?),
            ],
        )
    }

    fn gather_exact_pred(
        &self,
        recording: &Recording<'_>,
        op: DraftGatherExactPred<'_>,
    ) -> Result<()> {
        if op.slots == 0
            || op.block < 2
            || op.top_k == 0
            || op.transfer_dim == 0
            || op.codebook.is_empty()
        {
            return Err(Error::invalid("draft gather_exact_pred geometry invalid"));
        }
        let steps = op.block - 1;
        let total = op.slots * steps * op.top_k * op.transfer_dim;
        let _ = op.out.require("draft gather_exact_pred out", total)?;
        let _ = op
            .anchors
            .require("draft gather_exact_pred anchors", op.slots)?;
        let _ = op.candidates.require(
            "draft gather_exact_pred candidates",
            op.slots * op.block * op.top_k,
        )?;
        recording.retain(op.out);
        recording.retain(op.codebook);
        recording.retain(op.anchors);
        recording.retain(op.candidates);
        let blocks = u32_of(total.div_ceil(THREADS as usize))?;
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_spine_gather_exact_pred")?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(op.out),
                Argument::buffer(op.codebook),
                Argument::buffer(op.anchors),
                Argument::buffer(op.candidates),
                Argument::I32(idx(op.slots)?),
                Argument::I32(idx(op.block)?),
                Argument::I32(idx(op.top_k)?),
                Argument::I32(idx(op.transfer_dim)?),
                Argument::F32(op.scale_num),
            ],
        )
    }

    fn refine_scores(&self, recording: &Recording<'_>, op: DraftRefineScores<'_>) -> Result<()> {
        if op.slots == 0
            || op.block < 2
            || op.top_k == 0
            || op.hidden == 0
            || op.lm_head.is_empty()
            || !op.lm_head.len().is_multiple_of(op.hidden)
        {
            return Err(Error::invalid("draft refine_scores geometry invalid"));
        }
        let steps = op.block - 1;
        let rows = op.slots * steps * op.top_k;
        let _ = op
            .scores
            .require("draft refine_scores scores", rows * op.top_k)?;
        let _ = op.pre_final.require(
            "draft refine_scores pre_final",
            op.slots * op.block * op.hidden,
        )?;
        let _ = op
            .delta
            .require("draft refine_scores delta", rows * op.hidden)?;
        let _ = op.norm_w.require("draft refine_scores norm_w", op.hidden)?;
        let _ = op.candidates.require(
            "draft refine_scores candidates",
            op.slots * op.block * op.top_k,
        )?;
        recording.retain(op.scores);
        recording.retain(op.pre_final);
        recording.retain(op.delta);
        recording.retain(op.norm_w);
        recording.retain(op.lm_head);
        recording.retain(op.candidates);
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_spine_refine_scores")?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(op.scores),
                Argument::buffer(op.pre_final),
                Argument::buffer(op.delta),
                Argument::buffer(op.norm_w),
                Argument::buffer(op.lm_head),
                Argument::buffer(op.candidates),
                Argument::I32(idx(op.slots)?),
                Argument::I32(idx(op.block)?),
                Argument::I32(idx(op.top_k)?),
                Argument::I32(idx(op.hidden)?),
                Argument::F32(op.rms_eps),
            ],
        )
    }

    fn prepare_read(&self, recording: &Recording<'_>, op: DraftPrepareRead<'_>) -> Result<()> {
        if op.rows == 0 || op.dim == 0 {
            return Err(Error::invalid(
                "draft prepare_read extents must be positive",
            ));
        }
        let len = op.rows * op.dim;
        let _ = op.raw.require("draft prepare_read raw", len)?;
        let _ = op.normed.require("draft prepare_read normed", len)?;
        let _ = op.residual.require("draft prepare_read residual", len)?;
        let _ = op.delta.require("draft prepare_read delta", len)?;
        recording.retain(op.raw);
        recording.retain(op.normed);
        recording.retain(op.residual);
        recording.retain(op.delta);
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_spine_prepare_read")?;
        record_3d(
            recording,
            function,
            (u32_of(op.rows)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(op.raw),
                Argument::buffer(op.normed),
                Argument::buffer(op.residual),
                Argument::buffer(op.delta),
                Argument::I32(idx(op.rows)?),
                Argument::I32(idx(op.dim)?),
                Argument::F32(op.eps),
            ],
        )
    }

    fn cand_base(&self, recording: &Recording<'_>, op: DraftCandBase<'_>) -> Result<()> {
        if op.slots == 0 || op.block < 2 || op.top_k == 0 || op.hidden == 0 {
            return Err(Error::invalid("draft cand_base geometry invalid"));
        }
        let step_rows = op.slots * (op.block - 1);
        let rows = step_rows * op.top_k;
        let _ = op
            .head_cand_norm
            .require("draft cand_base head_cand_norm", rows * op.hidden)?;
        let _ = op
            .base_scores
            .require("draft cand_base base_scores", rows)?;
        let _ = op.raw_sq.require("draft cand_base raw_sq", step_rows)?;
        let _ = op.raw_rms.require("draft cand_base raw_rms", step_rows)?;
        let _ = op
            .pre_final
            .require("draft cand_base pre_final", op.slots * op.block * op.hidden)?;
        let _ = op.norm_w.require("draft cand_base norm_w", op.hidden)?;
        let _ = op
            .candidates
            .require("draft cand_base candidates", op.slots * op.block * op.top_k)?;
        recording.retain(op.head_cand_norm);
        recording.retain(op.base_scores);
        recording.retain(op.raw_sq);
        recording.retain(op.raw_rms);
        recording.retain(op.pre_final);
        recording.retain(op.norm_w);
        recording.retain(op.candidates);
        let entries = draft_entries(self.ordinal)?;
        let mut args = vec![
            Argument::buffer(op.head_cand_norm),
            Argument::buffer(op.base_scores),
            Argument::buffer(op.raw_sq),
            Argument::buffer(op.raw_rms),
            Argument::buffer(op.pre_final),
            Argument::buffer(op.norm_w),
        ];
        let function = cand_base_head(recording, &entries, op.lm_head, op.hidden, &mut args)?;
        let scale_columns = match op.lm_head {
            DraftWeight::Dense(_) => None,
            DraftWeight::Fp8 { .. } => Some(0),
            DraftWeight::Fp8Block { scale_columns, .. } => Some(idx(scale_columns)?),
        };
        args.extend([
            Argument::buffer(op.candidates),
            Argument::I32(idx(op.slots)?),
            Argument::I32(idx(op.block)?),
            Argument::I32(idx(op.top_k)?),
            Argument::I32(idx(op.hidden)?),
        ]);
        if let Some(cols) = scale_columns {
            args.push(Argument::I32(cols));
        }
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            THREADS,
            false,
            args,
        )
    }

    fn factor_scores(&self, recording: &Recording<'_>, op: DraftFactorScores<'_>) -> Result<()> {
        if op.slots == 0 || op.block < 2 || op.top_k == 0 || op.hidden == 0 || op.msg_dim == 0 {
            return Err(Error::invalid("draft factor_scores geometry invalid"));
        }
        let step_rows = op.slots * (op.block - 1);
        let rows = step_rows * op.top_k;
        let _ = op
            .scores
            .require("draft factor_scores scores", rows * op.top_k)?;
        let _ = op
            .base_scores
            .require("draft factor_scores base_scores", rows)?;
        let _ = op.raw_sq.require("draft factor_scores raw_sq", step_rows)?;
        let _ = op
            .raw_rms
            .require("draft factor_scores raw_rms", step_rows)?;
        let _ = op
            .xw
            .require("draft factor_scores xw", op.slots * op.block * op.msg_dim)?;
        let _ = op.tg.require("draft factor_scores tg", rows * op.msg_dim)?;
        let _ = op.mg.require("draft factor_scores mg", rows * op.msg_dim)?;
        let _ = op
            .gated
            .require("draft factor_scores gated", rows * op.msg_dim)?;
        recording.retain(op.scores);
        recording.retain(op.base_scores);
        recording.retain(op.raw_sq);
        recording.retain(op.raw_rms);
        recording.retain(op.xw);
        recording.retain(op.tg);
        recording.retain(op.mg);
        recording.retain(op.gated);
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_spine_factor_scores")?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(op.scores),
                Argument::buffer(op.base_scores),
                Argument::buffer(op.raw_sq),
                Argument::buffer(op.raw_rms),
                Argument::buffer(op.xw),
                Argument::buffer(op.tg),
                Argument::buffer(op.mg),
                Argument::buffer(op.gated),
                Argument::I32(idx(op.slots)?),
                Argument::I32(idx(op.block)?),
                Argument::I32(idx(op.top_k)?),
                Argument::I32(idx(op.hidden)?),
                Argument::I32(idx(op.msg_dim)?),
                Argument::F32(op.rms_eps),
            ],
        )
    }

    fn causal_walk(&self, recording: &Recording<'_>, op: DraftCausalWalk<'_>) -> Result<()> {
        if op.slots == 0 || op.block < 2 || op.top_k == 0 {
            return Err(Error::invalid("draft causal_walk geometry invalid"));
        }
        let steps = op.block - 1;
        let _ = op
            .tokens
            .require("draft causal_walk tokens", op.slots * op.block)?;
        let _ = op.anchors.require("draft causal_walk anchors", op.slots)?;
        let _ = op.candidates.require(
            "draft causal_walk candidates",
            op.slots * op.block * op.top_k,
        )?;
        let _ = op.scores.require(
            "draft causal_walk scores",
            op.slots * steps * op.top_k * op.top_k,
        )?;
        recording.retain(op.tokens);
        recording.retain(op.anchors);
        recording.retain(op.candidates);
        recording.retain(op.scores);
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_spine_walk")?;
        record_3d(
            recording,
            function,
            (u32_of(op.slots)?, 1, 1),
            1,
            false,
            vec![
                Argument::buffer(op.tokens),
                Argument::buffer(op.anchors),
                Argument::buffer(op.candidates),
                Argument::buffer(op.scores),
                Argument::I32(idx(op.slots)?),
                Argument::I32(idx(op.block)?),
                Argument::I32(idx(op.top_k)?),
            ],
        )
    }

    fn tree_rms_tail(&self, recording: &Recording<'_>, op: DraftTreeRmsTail<'_>) -> Result<()> {
        if op.depth == 0 || op.hidden_dim == 0 || op.candidates == 0 {
            return Err(Error::invalid("draft tree_rms_tail geometry invalid"));
        }
        let hidden_elems = op.depth * op.hidden_dim;
        let _ = op
            .norm_out
            .require("tree_rms_tail norm_out", hidden_elems)?;
        let _ = op.hidden.require("tree_rms_tail hidden", hidden_elems)?;
        let _ = op.none_out.require("tree_rms_tail none_out", op.depth)?;
        let _ = op
            .log_probs
            .require("tree_rms_tail log_probs", op.depth * op.candidates)?;
        recording.retain(op.norm_out);
        recording.retain(op.none_out);
        recording.retain(op.hidden);
        recording.retain(op.log_probs);
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_tree_rms_tail")?;
        record_3d(
            recording,
            function,
            (u32_of(op.depth)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(op.norm_out),
                Argument::buffer(op.none_out),
                Argument::buffer(op.hidden),
                Argument::buffer(op.log_probs),
                Argument::I32(idx(op.depth)?),
                Argument::I32(idx(op.hidden_dim)?),
                Argument::I32(idx(op.candidates)?),
            ],
        )
    }

    fn tree_layer_norm(&self, recording: &Recording<'_>, op: DraftTreeLayerNorm<'_>) -> Result<()> {
        if op.depth == 0 || op.dim == 0 {
            return Err(Error::invalid("draft tree_layer_norm geometry invalid"));
        }
        let elems = op.depth * op.dim;
        let _ = op.out.require("tree_layer_norm out", elems)?;
        let _ = op.input.require("tree_layer_norm input", elems)?;
        recording.retain(op.out);
        recording.retain(op.input);
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_tree_layer_norm")?;
        record_3d(
            recording,
            function,
            (u32_of(op.depth)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(op.out),
                Argument::buffer(op.input),
                Argument::I32(idx(op.depth)?),
                Argument::I32(idx(op.dim)?),
            ],
        )
    }

    fn tree_score_lattice(
        &self,
        recording: &Recording<'_>,
        op: DraftTreeScoreLattice<'_>,
    ) -> Result<()> {
        let slots = op.candidates + 1;
        if op.depth == 0
            || op.candidates == 0
            || op.candidates > TREE_MAX_CANDIDATES
            || op.proj_rank == 0
            || op.mlp_hidden == 0
        {
            return Err(Error::invalid("draft tree_score_lattice geometry invalid"));
        }
        let mlp_in = 2 * op.candidates + 1 + op.depth + slots + 1 + slots + op.hidden_feats_dim;
        let mlp_out = op.candidates + 2;
        let smem_floats = mlp_in + op.mlp_hidden + mlp_out + op.proj_rank + op.candidates;
        let smem_bytes = smem_floats
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| Error::invalid("draft tree_score_lattice shared memory overflow"))?;
        if smem_bytes > TREE_MAX_STATIC_SMEM_BYTES {
            return Err(Error::unsupported(
                "draft tree_score_lattice shared memory exceeds 48 KiB",
            ));
        }
        let lattice = op.depth * slots * op.candidates;
        retain_lattice_buffers(recording, &op, (slots, mlp_in, mlp_out, lattice))?;
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_tree_score_lattice")?;
        LaunchSpec::new(
            Arc::clone(function),
            (u32_of(op.depth)?, u32_of(slots)?, 1),
            (TREE_SCORE_THREADS, 1, 1),
            vec![
                Argument::buffer(op.out),
                Argument::buffer(op.ids),
                Argument::buffer(op.log_probs),
                Argument::buffer(op.root),
                Argument::buffer(op.none_log),
                Argument::buffer(op.hp),
                Argument::buffer(op.mixed),
                Argument::buffer(op.hidden_feats),
                Argument::buffer(op.unary),
                Argument::buffer(op.child_emb),
                Argument::buffer(op.parent_emb),
                Argument::buffer(op.mlp0_w),
                Argument::buffer(op.mlp0_b),
                Argument::buffer(op.mlp2_w),
                Argument::buffer(op.mlp2_b),
                Argument::buffer(op.q_rank),
                Argument::buffer(op.log_a),
                Argument::buffer(op.t_bias),
                Argument::buffer(op.eq_w),
                Argument::buffer(op.bn_w),
                Argument::buffer(op.g_w),
                Argument::buffer(op.gh_w),
                Argument::I32(idx(op.depth)?),
                Argument::I32(idx(op.candidates)?),
                Argument::I32(idx(op.proj_rank)?),
                Argument::I32(idx(op.mlp_hidden)?),
                Argument::I32(idx(op.hidden_feats_dim)?),
            ],
        )
        .with_shared_mem(u32_of(smem_bytes)?)
        .record(recording, Vec::new())
    }

    fn tree_sort_lattice(
        &self,
        recording: &Recording<'_>,
        op: DraftTreeSortLattice<'_>,
    ) -> Result<()> {
        if op.depth == 0 || op.candidates == 0 || op.candidates > TREE_MAX_CANDIDATES {
            return Err(Error::invalid("draft tree_sort_lattice geometry invalid"));
        }
        let slots = op.candidates + 1;
        let total = op.depth * slots * op.candidates;
        let _ = op.out_ranks.require("tree_sort_lattice out_ranks", total)?;
        let _ = op
            .out_scores
            .require("tree_sort_lattice out_scores", total)?;
        let _ = op.scores.require("tree_sort_lattice scores", total)?;
        recording.retain(op.out_ranks);
        recording.retain(op.out_scores);
        recording.retain(op.scores);
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_tree_sort_lattice")?;
        record_3d(
            recording,
            function,
            (u32_of(op.depth)?, u32_of(slots)?, 1),
            TREE_SORT_THREADS,
            false,
            vec![
                Argument::buffer(op.out_ranks),
                Argument::buffer(op.out_scores),
                Argument::buffer(op.scores),
                Argument::I32(idx(op.depth)?),
                Argument::I32(idx(op.candidates)?),
            ],
        )
    }

    fn tree_build_best_first(
        &self,
        recording: &Recording<'_>,
        op: DraftTreeBuildBestFirst<'_>,
    ) -> Result<()> {
        if op.rows == 0
            || op.candidates == 0
            || op.candidates > TREE_MAX_CANDIDATES
            || op.budget == 0
            || op.budget > TREE_MAX_BUDGET
        {
            return Err(Error::invalid(
                "draft tree_build_best_first geometry invalid",
            ));
        }
        let total = op.rows * (op.candidates + 1) * op.candidates;
        let _ = op
            .out_tokens
            .require("tree_build_best_first out_tokens", op.budget)?;
        let _ = op
            .out_parents
            .require("tree_build_best_first out_parents", op.budget)?;
        let _ = op
            .out_depths
            .require("tree_build_best_first out_depths", op.budget)?;
        let _ = op.srank.require("tree_build_best_first srank", total)?;
        let _ = op.sscore.require("tree_build_best_first sscore", total)?;
        let _ = op
            .ids
            .require("tree_build_best_first ids", op.rows * op.candidates)?;
        let _ = op.seed.require("tree_build_best_first seed", 1)?;
        for buf in [
            op.out_tokens,
            op.out_parents,
            op.out_depths,
            op.srank,
            op.ids,
            op.seed,
        ] {
            recording.retain(buf);
        }
        recording.retain(op.sscore);
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_tree_build_best_first")?;
        record_3d(
            recording,
            function,
            (1, 1, 1),
            WARP_THREADS,
            false,
            vec![
                Argument::buffer(op.out_tokens),
                Argument::buffer(op.out_parents),
                Argument::buffer(op.out_depths),
                Argument::buffer(op.srank),
                Argument::buffer(op.sscore),
                Argument::buffer(op.ids),
                Argument::buffer(op.seed),
                Argument::I32(idx(op.rows)?),
                Argument::I32(idx(op.candidates)?),
                Argument::I32(idx(op.budget)?),
            ],
        )
    }

    fn tree_log_softmax_topk(
        &self,
        recording: &Recording<'_>,
        op: DraftTreeLogSoftmaxTopK<'_>,
    ) -> Result<()> {
        if op.slots == 0
            || op.depth == 0
            || op.budget <= op.depth
            || op.budget > TREE_MAX_BUDGET
            || op.vocab == 0
            || op.candidates == 0
            || op.candidates > TREE_MAX_CANDIDATES
            || op.candidates > op.vocab
        {
            return Err(Error::invalid(
                "draft tree_log_softmax_topk geometry invalid",
            ));
        }
        let rows = op.slots * op.depth;
        let out_elems = rows * op.candidates;
        let _ = op.out_ids.require("tree_topk out_ids", out_elems)?;
        let _ = op
            .out_log_probs
            .require("tree_topk out_log_probs", out_elems)?;
        let _ = op
            .logits
            .require("tree_topk logits", op.slots * op.budget * op.vocab)?;
        let _ = op.prefix_lens.require("tree_topk prefix_lens", op.slots)?;
        recording.retain(op.out_ids);
        recording.retain(op.out_log_probs);
        recording.retain(op.logits);
        recording.retain(op.prefix_lens);
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_tree_log_softmax_topk")?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(op.out_ids),
                Argument::buffer(op.out_log_probs),
                Argument::buffer(op.logits),
                Argument::buffer(op.prefix_lens),
                Argument::I32(idx(op.slots)?),
                Argument::I32(idx(op.depth)?),
                Argument::I32(idx(op.budget)?),
                Argument::I32(idx(op.vocab)?),
                Argument::I32(idx(op.candidates)?),
                Argument::I32(op.mask_token_id),
            ],
        )
    }

    fn tree_prepare_verify(
        &self,
        recording: &Recording<'_>,
        op: DraftTreePrepareVerify<'_>,
    ) -> Result<()> {
        if op.slots == 0 || op.budget == 0 || op.budget > TREE_MAX_BUDGET {
            return Err(Error::invalid("draft tree_prepare_verify geometry invalid"));
        }
        let nodes = op.slots * op.budget;
        let _ = op
            .out_ancestor_masks
            .require("tree_prepare ancestor_masks", nodes)?;
        let _ = op
            .out_verify_metadata
            .require("tree_prepare verify_metadata", nodes * TREE_META_FIELDS)?;
        let _ = op.tree_tokens.require("tree_prepare tree_tokens", nodes)?;
        let _ = op
            .tree_parents
            .require("tree_prepare tree_parents", nodes)?;
        let _ = op.tree_depths.require("tree_prepare tree_depths", nodes)?;
        let _ = op
            .prefix_lens
            .require("tree_prepare prefix_lens", op.slots)?;
        let _ = op
            .rotary_bases
            .require("tree_prepare rotary_bases", op.slots)?;
        for buf in [
            op.out_ancestor_masks,
            op.out_verify_metadata,
            op.tree_tokens,
            op.tree_parents,
            op.tree_depths,
            op.prefix_lens,
            op.rotary_bases,
        ] {
            recording.retain(buf);
        }
        let entries = draft_entries(self.ordinal)?;
        let function = entries.function("draft_tree_prepare_verify")?;
        record_3d(
            recording,
            function,
            (u32_of(op.slots)?, 1, 1),
            WARP_THREADS,
            false,
            vec![
                Argument::buffer(op.out_ancestor_masks),
                Argument::buffer(op.out_verify_metadata),
                Argument::buffer(op.tree_tokens),
                Argument::buffer(op.tree_parents),
                Argument::buffer(op.tree_depths),
                Argument::buffer(op.prefix_lens),
                Argument::buffer(op.rotary_bases),
                Argument::I32(idx(op.slots)?),
                Argument::I32(idx(op.budget)?),
            ],
        )
    }
}
