//! Prompt-width routed NVFP4 experts: one counting sort of the route table per `MoE` layer, then
//! expert-grouped BF16 tensor-core GEMM tiles over the sorted `(token, rank)` pairs
//! (`grouped_prompt.cuh`). Narrower batches keep the per-output and compacted grouped kernels.
use super::packed::{Entries, index};
use crate::aot::driver::Function;
use crate::aot::runtime::{Argument, LaunchSpec};
use crate::contract::buffer::Buffer;
use crate::contract::kernels::{ExpertStaging, ExpertSwigluRecorded, RouteCompaction};
use crate::contract::plan::ExpertPlan;
use crate::contract::recording::Recording;
use infer_core::{Error, Result};
use std::sync::Arc;

/// Weight rows one GEMM tile takes; `rows` must be a multiple (`PROMPT_TILE_ROWS`).
const TILE_ROWS: usize = 128;
/// Input columns of one GEMM step; `input` must be a multiple (`PROMPT_TILE_K`).
const TILE_K: usize = 64;
/// Threads of one GEMM block (`PROMPT_THREADS`).
const THREADS: u32 = 256;
/// Threads of the single sort block (`PROMPT_SORT_THREADS`), one expert each.
const SORT_THREADS: u32 = 512;
/// Experts the sort block can count (`PROMPT_MAX_EXPERTS`).
const MAX_EXPERTS: usize = 512;
/// Routed pairs, and padded tiles, the sort scans in one packed 16-bit field each.
const MAX_SORTED: usize = (1 << 15) - 1;
/// Columns per NVFP4 scale.
const NVFP4_GROUP: usize = 16;

/// Sizes of one prompt-width batch's sorted route table.
#[derive(Clone, Copy, Debug)]
struct PromptRoutes {
    /// Routed `(token, rank)` pairs.
    pairs: usize,
    /// Upper bound on GEMM tiles: every expert's pairs padded to whole tiles.
    max_tiles: usize,
    /// Ints the sorted table occupies at the front of scratch.
    meta_len: usize,
}

impl PromptRoutes {
    /// The table for `tokens` routed tokens under `plan`, or `None` when its shape does not tile.
    fn new(plan: &ExpertPlan, tokens: usize) -> Option<Self> {
        let pairs = tokens.checked_mul(plan.active)?;
        if plan.experts == 0
            || plan.experts > MAX_EXPERTS
            || !plan.rows.is_multiple_of(TILE_ROWS)
            || !plan.input.is_multiple_of(TILE_K)
        {
            return None;
        }
        let max_tiles = plan.sorted_route_tiles(pairs)?;
        if pairs > MAX_SORTED || max_tiles > MAX_SORTED {
            return None;
        }
        let meta_len = plan.sorted_routes_elements(tokens)?;
        i32::try_from(meta_len).ok()?;
        Some(Self {
            pairs,
            max_tiles,
            meta_len,
        })
    }

    /// The front of `scratch` holding the table, when it fits.
    fn meta<'a>(&self, scratch: Option<Buffer<'a, f32>>) -> Option<Buffer<'a, f32>> {
        scratch
            .filter(|s| s.len() >= self.meta_len)
            .and_then(|s| s.slice(0..self.meta_len).ok())
    }

    fn grid(&self, rows: usize) -> Result<(u32, u32)> {
        let x =
            u32::try_from(rows / TILE_ROWS).map_err(|_| Error::invalid("prompt expert grid"))?;
        let y = u32::try_from(self.max_tiles).map_err(|_| Error::invalid("prompt expert grid"))?;
        Ok((x, y))
    }
}

fn function(entries: &Entries, name: &'static str) -> Result<Arc<Function>> {
    entries
        .functions
        .get(name)
        .cloned()
        .ok_or_else(|| Error::invariant("prompt expert entry missing"))
}

/// Record the counting sort of `routes` (`[tokens, active]` ids then weights) into `meta`.
fn record_sort(
    recording: &Recording<'_>,
    entries: &Entries,
    table: &PromptRoutes,
    (meta, routes): (Buffer<'_, f32>, Buffer<'_, f32>),
    (tokens, active, experts): (usize, usize, usize),
) -> Result<()> {
    recording.retain(meta);
    recording.retain(routes);
    LaunchSpec::grid_1d(
        function(entries, "expert_sort_routes")?,
        1,
        SORT_THREADS,
        vec![
            Argument::buffer(meta),
            Argument::buffer(routes),
            Argument::I32(index(tokens)?),
            Argument::I32(index(active)?),
            Argument::I32(index(experts)?),
            Argument::I32(index(table.max_tiles)?),
        ],
    )
    .with_dependent(entries.pdl)
    .record(recording, Vec::new())
}

/// One NVFP4 bank: codes, scales and per-expert factors.
pub(super) type Nvfp4Bank<'a> = (Buffer<'a, u8>, Buffer<'a, u8>, Buffer<'a, f32>);
/// Output, input and `[tokens, active]` route operands of one routed projection.
pub(super) type Operands<'a> = (Buffer<'a, f32>, Buffer<'a, f32>, Buffer<'a, f32>);

fn push_bank(
    arguments: &mut Vec<Argument>,
    recording: &Recording<'_>,
    (codes, scales, factors): Nvfp4Bank<'_>,
) {
    recording.retain(codes);
    recording.retain(scales);
    recording.retain(factors);
    arguments.push(Argument::buffer(codes));
    arguments.push(Argument::buffer(scales));
    arguments.push(Argument::buffer(factors));
}

fn push_shape(
    arguments: &mut Vec<Argument>,
    plan: &ExpertPlan,
    table: &PromptRoutes,
) -> Result<()> {
    arguments.push(Argument::I32(index(plan.active)?));
    arguments.push(Argument::I32(index(plan.rows)?));
    arguments.push(Argument::I32(index(plan.input)?));
    arguments.push(Argument::I32(i32::from(plan.routed_input)));
    arguments.push(Argument::I32(index(plan.experts)?));
    arguments.push(Argument::I32(index(table.max_tiles)?));
    Ok(())
}

fn check_bank(plan: &ExpertPlan, (codes, scales, factors): Nvfp4Bank<'_>) -> Result<()> {
    let cells = plan.experts * plan.rows;
    if codes.len() != cells * plan.input / 2
        || scales.len() != cells * plan.input / NVFP4_GROUP
        || factors.len() != plan.experts
    {
        return Err(Error::invalid("prompt NVFP4 expert bank"));
    }
    Ok(())
}

/// Record fused `silu(gate(x)) * up(x)` for every sorted pair into `out[pair, rows]`; `meta`
/// must hold the table `record_sort` wrote for this batch.
fn record_swiglu(
    recording: &Recording<'_>,
    entries: &Entries,
    (plan, table): (&ExpertPlan, &PromptRoutes),
    (out, x, meta): (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
    (gate, up): (Nvfp4Bank<'_>, Nvfp4Bank<'_>),
) -> Result<()> {
    check_bank(plan, gate)?;
    check_bank(plan, up)?;
    if out.len() != table.pairs * plan.rows {
        return Err(Error::invalid("prompt expert swiglu output"));
    }
    let (grid_x, grid_y) = table.grid(plan.rows)?;
    recording.retain(out);
    recording.retain(x);
    recording.retain(meta);
    let mut arguments = vec![
        Argument::buffer(out),
        Argument::buffer(x),
        Argument::buffer(meta),
    ];
    push_bank(&mut arguments, recording, gate);
    push_bank(&mut arguments, recording, up);
    push_shape(&mut arguments, plan, table)?;
    LaunchSpec::new(
        function(entries, "expert_prompt_swiglu_nvfp4")?,
        (grid_x, grid_y, 1),
        (THREADS, 1, 1),
        arguments,
    )
    .with_dependent(entries.pdl)
    .record(recording, Vec::new())
}

/// Record the routed projection of every sorted pair into `pairs[pair, rows]`, then the
/// deterministic weighted combine into `out[token, rows]`.
fn record_down_combine(
    recording: &Recording<'_>,
    entries: &Entries,
    (plan, table): (&ExpertPlan, &PromptRoutes),
    (out, x, routes): Operands<'_>,
    (meta, pairs): (Buffer<'_, f32>, Buffer<'_, f32>),
    bank: Nvfp4Bank<'_>,
) -> Result<()> {
    check_bank(plan, bank)?;
    let tokens = table.pairs / plan.active;
    if pairs.len() != table.pairs * plan.rows || out.len() != tokens * plan.rows {
        return Err(Error::invalid("prompt expert down operands"));
    }
    let (grid_x, grid_y) = table.grid(plan.rows)?;
    recording.retain(out);
    recording.retain(x);
    recording.retain(routes);
    recording.retain(meta);
    recording.retain(pairs);
    let mut arguments = vec![
        Argument::buffer(pairs),
        Argument::buffer(x),
        Argument::buffer(meta),
    ];
    push_bank(&mut arguments, recording, bank);
    push_shape(&mut arguments, plan, table)?;
    LaunchSpec::new(
        function(entries, "expert_prompt_nvfp4")?,
        (grid_x, grid_y, 1),
        (THREADS, 1, 1),
        arguments,
    )
    .with_dependent(entries.pdl)
    .record(recording, Vec::new())?;
    let combine_grid = u32::try_from((tokens * plan.rows).div_ceil(THREADS as usize))
        .map_err(|_| Error::invalid("prompt expert combine grid"))?;
    LaunchSpec::grid_1d(
        function(entries, "expert_combine_routes")?,
        combine_grid,
        THREADS,
        vec![
            Argument::buffer(out),
            Argument::buffer(pairs),
            Argument::buffer(routes),
            Argument::I32(index(tokens)?),
            Argument::I32(index(plan.active)?),
            Argument::I32(index(plan.rows)?),
        ],
    )
    .with_dependent(entries.pdl)
    .record(recording, Vec::new())
}

/// Record prompt-width fused `silu(gate(x)) * up(x)` over `tokens` routed tokens, sorting the
/// routes into the front of `scratch` unless `compaction` says the table is already there;
/// [`ExpertSwigluRecorded::Unsupported`] when the shape does not tile or `scratch` is too small.
pub(super) fn swiglu(
    recording: &Recording<'_>,
    entries: &Entries,
    (plan, tokens): (&ExpertPlan, usize),
    (out, x, routes): Operands<'_>,
    (gate, up): (Nvfp4Bank<'_>, Nvfp4Bank<'_>),
    (scratch, compaction): (Option<Buffer<'_, f32>>, RouteCompaction),
) -> Result<ExpertSwigluRecorded> {
    let Some(table) = PromptRoutes::new(plan, tokens) else {
        return Ok(ExpertSwigluRecorded::Unsupported);
    };
    let Some(meta) = table.meta(scratch) else {
        return Ok(ExpertSwigluRecorded::Unsupported);
    };
    let x_rows = if plan.routed_input {
        table.pairs
    } else {
        tokens
    };
    if x.len() != x_rows * plan.input || routes.len() != table.pairs * 2 {
        return Err(Error::invalid("prompt expert swiglu operands"));
    }
    if compaction == RouteCompaction::Compact {
        record_sort(
            recording,
            entries,
            &table,
            (meta, routes),
            (tokens, plan.active, plan.experts),
        )?;
    }
    record_swiglu(
        recording,
        entries,
        (plan, &table),
        (out, x, meta),
        (gate, up),
    )?;
    Ok(ExpertSwigluRecorded::GroupedCompacted)
}

/// Record the prompt-width routed down projection of `tokens` tokens into `staging.pairs`, then
/// its weighted combine into `out`; `false` when the shape does not tile or staging is missing.
pub(super) fn down_combine(
    recording: &Recording<'_>,
    entries: &Entries,
    (plan, tokens): (&ExpertPlan, usize),
    (out, x, routes): Operands<'_>,
    bank: Nvfp4Bank<'_>,
    (staging, compaction): (ExpertStaging<'_>, RouteCompaction),
) -> Result<bool> {
    let Some(table) = PromptRoutes::new(plan, tokens) else {
        return Ok(false);
    };
    let (Some(meta), Some(pairs)) = (table.meta(staging.scratch), staging.pairs) else {
        return Ok(false);
    };
    if x.len() != table.pairs * plan.input || routes.len() != table.pairs * 2 {
        return Err(Error::invalid("prompt expert down operands"));
    }
    if compaction == RouteCompaction::Compact {
        record_sort(
            recording,
            entries,
            &table,
            (meta, routes),
            (tokens, plan.active, plan.experts),
        )?;
    }
    record_down_combine(
        recording,
        entries,
        (plan, &table),
        (out, x, routes),
        (meta, pairs),
        bank,
    )?;
    Ok(true)
}
