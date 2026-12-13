//! Driver-only fatbin implementation of `DFlash2` speculative block drafting (`draft-ops.fatbin`,
//! `core-ops.fatbin`, and `hyper-ops.fatbin`).
use super::core_module::{
    CoreEntries, ModuleCache, core_entries, idx, load_cached, record_3d, record_kernel, u32_of,
};
use super::hyper_connection::dflash_select_walk;
use super::runtime::Argument;
use crate::contract::buffer::{Bf16, Buffer, Fp8};
use crate::contract::draft::{
    DRAFT_ROW_TILE, Draft, DraftAddNorm, DraftAttention, DraftConv, DraftNorm, DraftProjection,
    DraftRingStore, DraftRope, DraftSplit, DraftTop, DraftWalk, DraftWeight,
};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};
use std::sync::{Arc, OnceLock};

const DRAFT_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/draft-ops.fatbin"));
const THREADS: u32 = 256;
const WARP_THREADS: u32 = 32;
const MMA_SMALL_M: usize = 32;
const MMA_SMALL_N: usize = 64;
const MMA_SMALL_THREADS: u32 = 128;
const MMA_WIDE_M: usize = 64;
const MMA_WIDE_N: usize = 128;
const MMA_WIDE_THREADS: u32 = 256;
const MAX_ATTN_DIM: usize = 512;
const COEFF_STRIDE_FACTOR: usize = 4;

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

const EXTRA_ENTRIES: [&str; 2] = ["draft_top_finish", "draft_select_walk"];

fn draft_entries(ordinal: usize) -> Result<Arc<CoreEntries>> {
    static ALL_ENTRIES: [&str; 17] = [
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
    ];
    static LOADED: ModuleCache = OnceLock::new();
    load_cached(&LOADED, ordinal, "draft-ops", DRAFT_FATBIN, &ALL_ENTRIES)
}

/// Preload `draft-ops` fatbin entries on `ordinal` outside stream capture.
pub(super) fn preload(ordinal: usize) {
    let _ = draft_entries(ordinal);
}

/// Block-draft kernels backed by `draft-ops.fatbin`, `core-ops.fatbin`, and `hyper-ops.fatbin`.
pub struct FatbinDraft {
    ordinal: usize,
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
        let grid = (
            u32_of(outputs.div_ceil(tile_n))?,
            u32_of(rows.div_ceil(tile_m))?,
            1,
        );
        Ok(MmaLaunch {
            grid,
            threads: (threads, 1, 1),
            wide,
        })
    }
}

/// Launch configuration for a draft Tensor Core GEMM.
struct MmaLaunch {
    grid: (u32, u32, u32),
    threads: (u32, u32, u32),
    wide: bool,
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
        let MmaLaunch {
            grid,
            threads,
            wide,
        } = Self::mma_launch(rows, outputs)?;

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
                    grid,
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
                    grid,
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
                grid,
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
        if dflash_select_walk(self.ordinal, recording, &walk)? {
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
}
