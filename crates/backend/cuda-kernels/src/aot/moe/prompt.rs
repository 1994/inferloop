//! Prompt-width routed NVFP4 experts: one counting sort of the route table per `MoE` layer, then
//! expert-grouped BF16 tensor-core GEMM tiles over the sorted `(token, rank)` pairs
//! (`grouped_prompt.cuh`, `grouped_prompt_rows.cuh`), narrow or wide by how many pairs each
//! expert sees. When the checkpoint calibrated the bank against NVFP4 activations and the device
//! has SM120 FP4 tensor cores, wide tables quantize their input to NVFP4 and run W4A4
//! (`grouped_prompt_fp4.cuh`). Narrower batches
//! keep the per-output and compacted grouped kernels.
use super::packed::{Entries, index};
use crate::aot::driver::Function;
use crate::aot::runtime::{Argument, LaunchSpec};
use crate::contract::buffer::Buffer;
use crate::contract::kernels::{ExpertStaging, ExpertSwigluRecorded, Nvfp4Inputs, RouteCompaction};
use crate::contract::plan::{ExpertPlan, Fp4InputLayout, RouteTile};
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
/// Byte alignment of the 16-byte `cp.async` reads of codes and inputs.
const COPY_ALIGN: u64 = 16;
/// Byte alignment of the 4-byte `cp.async` reads of scales.
const SCALE_ALIGN: u64 = 4;
/// Byte alignment of the 8-byte `cp.async` reads of scales in the W4A4 kernels.
const FP4_SCALE_ALIGN: u64 = 8;
/// Input columns of one narrow `SwiGLU` step (`PROMPT_NARROW_SWIGLU_K`); narrow tables also
/// need their weight rows a multiple, since the layer's down projection reads them as input.
const NARROW_K: usize = 256;
/// Dynamic shared memory of the narrow `SwiGLU` kernel (`PROMPT_NARROW_SWIGLU_SMEM`).
const NARROW_SWIGLU_SMEM: u32 = 90_112;
/// Dynamic shared memory of the narrow projection kernel (`PROMPT_NARROW_PROJECT_SMEM`).
const NARROW_PROJECT_SMEM: u32 = 39_936;
/// Input columns of one wide `SwiGLU` step (`PROMPT_WIDE_SWIGLU_K`); other inputs take the
/// 64-column kernel.
const WIDE_SWIGLU_K: usize = 128;
/// Dynamic shared memory of the wide `SwiGLU` kernel (`PROMPT_WIDE_SWIGLU_SMEM`).
const WIDE_SWIGLU_SMEM: u32 = 69_632;
/// Dynamic shared memory of the 64-column wide `SwiGLU` kernel (`PROMPT_WIDE_SWIGLU_K64_SMEM`).
const WIDE_SWIGLU_K64_SMEM: u32 = 52_224;
/// Entry names of the row-split kernels with more than 48 KiB of dynamic shared memory.
const WIDE_SWIGLU: &str = "expert_prompt_swiglu_nvfp4";
const WIDE_SWIGLU_K64: &str = "expert_prompt_swiglu_nvfp4_k64";
const NARROW_SWIGLU: &str = "expert_prompt_swiglu_nvfp4_narrow";
const FP4_SWIGLU: &str = "expert_prompt_swiglu_w4a4";
const FP4_PROJECT: &str = "expert_prompt_w4a4";
const FP4_COMBINE: &str = "expert_combine_routes_bf16";
/// Adjacent columns one combine thread sums; the staged rows are a multiple.
const FP4_COMBINE_COLUMNS: usize = 2;
<<<<<<< HEAD
/// Alignment of the pair of `f32` columns one combine thread stores.
const FP4_COMBINE_ALIGN: u64 = 8;
=======
>>>>>>> origin/main
const FP4_QUANTIZE: &str = "expert_quantize_nvfp4_rows";
/// Dynamic shared memory of the W4A4 `SwiGLU` kernel (`PROMPT_FP4_SWIGLU_SMEM`).
const FP4_SWIGLU_SMEM: u32 = 62_208;
/// Dynamic shared memory of the W4A4 projection kernel (`PROMPT_FP4_PROJECT_SMEM`).
const FP4_PROJECT_SMEM: u32 = 34_560;
/// Input columns of one W4A4 step (`FP4_STEP`); W4A4 needs `input` a multiple.
const FP4_STEP: usize = 128;
/// How many times as many narrow tiles as wide ones a batch may take and still run narrow: a
/// narrow tile decodes each weight once and reads whole runs of every weight row, so it streams
/// an expert's weights about twice as fast as a wide tile, which pays only while experts see
/// enough pairs to fill its 32 slots.
const NARROW_TILE_RATE: usize = 2;

/// Sizes of one prompt-width batch's sorted route table.
#[derive(Clone, Copy, Debug)]
struct PromptRoutes {
    /// Pairs per tile, and so which kernels read the table.
    tile: RouteTile,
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
        if pairs == 0
            || plan.rows == 0
            || plan.input == 0
            || plan.experts == 0
            || plan.experts > MAX_EXPERTS
            || !plan.rows.is_multiple_of(TILE_ROWS)
            || !plan.input.is_multiple_of(TILE_K)
        {
            return None;
        }
        let tile = Self::tile(plan, pairs)?;
        let max_tiles = plan.sorted_route_tiles(pairs, tile)?;
        if pairs > MAX_SORTED || max_tiles > MAX_SORTED {
            return None;
        }
        let meta_len = plan.sorted_routes_elements_in(tokens, tile)?;
        i32::try_from(meta_len).ok()?;
        Some(Self {
            tile,
            pairs,
            max_tiles,
            meta_len,
        })
    }

    /// The tile `pairs` routed pairs sort into. A layer's down projection reads the table its
    /// gate/up projection sorted, and its `(rows, input)` is gate/up's `(input, rows)`, so this
    /// reads only what both see alike: the pair count and the unordered pair of extents.
    fn tile(plan: &ExpertPlan, pairs: usize) -> Option<RouteTile> {
        let narrow_shape =
            plan.rows.is_multiple_of(NARROW_K) && plan.input.is_multiple_of(NARROW_K);
        let narrow = plan.sorted_route_tiles(pairs, RouteTile::Narrow)?;
        let wide = plan.sorted_route_tiles(pairs, RouteTile::Wide)?;
        Some(
            if narrow_shape && narrow < wide.checked_mul(NARROW_TILE_RATE)? {
                RouteTile::Narrow
            } else {
                RouteTile::Wide
            },
        )
    }

    /// The `(name, dynamic shared memory)` of the kernel for this table over `input` columns:
    /// the fused `SwiGLU` when `swiglu`, else the single projection.
    const fn kernel(&self, swiglu: bool, input: usize) -> (&'static str, u32) {
        match (self.tile, swiglu) {
            (RouteTile::Narrow, true) => (NARROW_SWIGLU, NARROW_SWIGLU_SMEM),
            (RouteTile::Narrow, false) => ("expert_prompt_nvfp4_narrow", NARROW_PROJECT_SMEM),
            (RouteTile::Wide, true) if input.is_multiple_of(WIDE_SWIGLU_K) => {
                (WIDE_SWIGLU, WIDE_SWIGLU_SMEM)
            }
            (RouteTile::Wide, true) => (WIDE_SWIGLU_K64, WIDE_SWIGLU_K64_SMEM),
            (RouteTile::Wide, false) => ("expert_prompt_nvfp4", 0),
        }
    }

    /// Elements of a `[pairs, width]` tensor.
    fn pair_elements(&self, width: usize) -> Result<usize> {
        self.pairs
            .checked_mul(width)
            .ok_or_else(|| Error::invalid("prompt expert extent overflows"))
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

/// Dynamic shared memory entry `name` must be allowed beyond the default 48 KiB when it loads,
/// or zero.
pub(super) fn dynamic_shared_limit(name: &str) -> u32 {
    match name {
        NARROW_SWIGLU => NARROW_SWIGLU_SMEM,
        WIDE_SWIGLU => WIDE_SWIGLU_SMEM,
        WIDE_SWIGLU_K64 => WIDE_SWIGLU_K64_SMEM,
        FP4_SWIGLU => FP4_SWIGLU_SMEM,
        _ => 0,
    }
}

fn function(entries: &Entries, name: &'static str) -> Result<Arc<Function>> {
    entries
        .functions
        .get(name)
        .cloned()
        .ok_or_else(|| Error::invariant("prompt expert entry missing"))
}

/// One NVFP4 bank: codes, scales and per-expert factors.
pub(super) type Nvfp4Bank<'a> = (Buffer<'a, u8>, Buffer<'a, u8>, Buffer<'a, f32>);
/// Output, input and `[tokens, active]` route operands of one routed projection.
pub(super) type Operands<'a> = (Buffer<'a, f32>, Buffer<'a, f32>, Buffer<'a, f32>);

/// Launches of one prompt-width projection, built and checked before any is recorded so a
/// rejected shape leaves the recording untouched.
struct Launches<'r, 'a> {
    recording: &'r Recording<'a>,
    entries: &'r Entries,
    specs: Vec<LaunchSpec>,
}

impl<'r, 'a> Launches<'r, 'a> {
    const fn new(recording: &'r Recording<'a>, entries: &'r Entries) -> Self {
        Self {
            recording,
            entries,
            specs: Vec::new(),
        }
    }

    fn retain<T>(&self, buffer: Buffer<'_, T>) {
        self.recording.retain(buffer);
    }

    fn push(
        &mut self,
        (name, shared): (&'static str, u32),
        grid: (u32, u32),
        threads: u32,
        arguments: Vec<Argument>,
    ) -> Result<()> {
        let spec = LaunchSpec::new(
            function(self.entries, name)?,
            (grid.0, grid.1, 1),
            (threads, 1, 1),
            arguments,
        )
        .with_shared_mem(shared)
        .with_dependent(self.entries.pdl);
        self.specs.push(spec);
        Ok(())
    }

    fn record(self) -> Result<()> {
        for spec in self.specs {
            spec.record(self.recording, Vec::new())?;
        }
        Ok(())
    }
}

/// Add the counting sort of `routes` (`[tokens, active]` ids then weights) into `meta`.
fn push_sort(
    launches: &mut Launches<'_, '_>,
    (plan, table, tokens): (&ExpertPlan, &PromptRoutes, usize),
    (meta, routes): (Buffer<'_, f32>, Buffer<'_, f32>),
) -> Result<()> {
    let arguments = vec![
        Argument::buffer(meta),
        Argument::buffer(routes),
        Argument::I32(index(tokens)?),
        Argument::I32(index(plan.active)?),
        Argument::I32(index(plan.experts)?),
        Argument::I32(index(table.max_tiles)?),
        Argument::I32(index(table.tile.pairs())?),
    ];
    launches.retain(meta);
    launches.retain(routes);
    launches.push(("expert_sort_routes", 0), (1, 1), SORT_THREADS, arguments)
}

fn push_bank(
    arguments: &mut Vec<Argument>,
    launches: &Launches<'_, '_>,
    (codes, scales, factors): Nvfp4Bank<'_>,
) {
    launches.retain(codes);
    launches.retain(scales);
    launches.retain(factors);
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

/// Whether `bank` holds `plan`'s experts and its codes and scales meet the `cp.async` alignment,
/// `scale_align` bytes for scales.
fn bank_fits(
    plan: &ExpertPlan,
    (codes, scales, factors): Nvfp4Bank<'_>,
    scale_align: u64,
) -> Result<bool> {
    let extent = |per_cell: usize| {
        plan.experts
            .checked_mul(plan.rows)
            .and_then(|cells| cells.checked_mul(per_cell))
            .ok_or_else(|| Error::invalid("prompt NVFP4 expert bank overflows"))
    };
    if codes.len() != extent(plan.input / 2)?
        || scales.len() != extent(plan.input / NVFP4_GROUP)?
        || factors.len() != plan.experts
    {
        return Err(Error::invalid("prompt NVFP4 expert bank"));
    }
    Ok(codes.address().is_multiple_of(COPY_ALIGN) && scales.address().is_multiple_of(scale_align))
}

/// The sorted table and checked input of one batch, or `None` when its shape does not tile,
/// scratch is too small, or the input misses the `cp.async` alignment.
fn prepare<'a>(
    (plan, tokens): (&ExpertPlan, usize),
    x: Buffer<'_, f32>,
    routes: Buffer<'_, f32>,
    scratch: Option<Buffer<'a, f32>>,
) -> Result<Option<Prepared<'a>>> {
    let Some(table) = PromptRoutes::new(plan, tokens) else {
        return Ok(None);
    };
    let Some(meta) = table.meta(scratch) else {
        return Ok(None);
    };
    let x_rows = if plan.routed_input {
        table.pairs
    } else {
        tokens
    };
    let x_len = x_rows
        .checked_mul(plan.input)
        .ok_or_else(|| Error::invalid("prompt expert input overflows"))?;
    if x.len() != x_len || routes.len() != table.pair_elements(2)? {
        return Err(Error::invalid("prompt expert operands"));
    }
    if !x.address().is_multiple_of(COPY_ALIGN) {
        return Ok(None);
    }
    let fp4 = scratch.and_then(|scratch| Fp4Input::carve(plan, tokens, &table, scratch));
    Ok(Some(Prepared { table, meta, fp4 }))
}

/// One batch's sorted table, the scratch front holding it, and the scratch carved for the NVFP4
/// encoding of its input when the table is wide and scratch holds both.
struct Prepared<'a> {
    table: PromptRoutes,
    meta: Buffer<'a, f32>,
    fp4: Option<Fp4Input<'a>>,
}

/// Scratch for the NVFP4 encoding of a wide table's input rows: E2M1 codes, E4M3 group scales
/// and F32 row scales, after the table (`ExpertPlan::wide_fp4_layout`).
#[derive(Clone, Copy)]
struct Fp4Input<'a> {
    rows: usize,
    codes: Buffer<'a, f32>,
    scales: Buffer<'a, f32>,
    row_scales: Buffer<'a, f32>,
}

impl<'a> Fp4Input<'a> {
    /// The encoding's parts in `scratch`, or `None` when the table is narrow, `input` is not a
    /// whole number of W4A4 steps, or `scratch` is too small.
    fn carve(
        plan: &ExpertPlan,
        tokens: usize,
        table: &PromptRoutes,
        scratch: Buffer<'a, f32>,
    ) -> Option<Self> {
        if table.tile != RouteTile::Wide || !plan.input.is_multiple_of(FP4_STEP) {
            return None;
        }
        let Fp4InputLayout {
            codes,
            scales,
            row_scales,
            end,
        } = plan.wide_fp4_layout(tokens)?;
        if scratch.len() < end || !scratch.address().is_multiple_of(COPY_ALIGN) {
            return None;
        }
        Some(Self {
            rows: if plan.routed_input {
                table.pairs
            } else {
                tokens
            },
            codes: scratch.slice(codes..scales).ok()?,
            scales: scratch.slice(scales..row_scales).ok()?,
            row_scales: scratch.slice(row_scales..end).ok()?,
        })
    }

    fn retain(&self, launches: &Launches<'_, '_>) {
        launches.retain(self.codes);
        launches.retain(self.scales);
        launches.retain(self.row_scales);
    }

    /// Add the quantization of `x[rows, input]` into this encoding.
    fn push_quantize(
        &self,
        launches: &mut Launches<'_, '_>,
        x: Buffer<'_, f32>,
        input: usize,
    ) -> Result<()> {
        let blocks =
            u32::try_from(self.rows).map_err(|_| Error::invalid("prompt FP4 quantize grid"))?;
        let arguments = vec![
            Argument::buffer(self.codes),
            Argument::buffer(self.scales),
            Argument::buffer(self.row_scales),
            Argument::buffer(x),
            Argument::I32(index(self.rows)?),
            Argument::I32(index(input)?),
        ];
        self.retain(launches);
        launches.retain(x);
        launches.push((FP4_QUANTIZE, 0), (blocks, 1), THREADS, arguments)
    }

    /// The leading W4A4 kernel arguments: output, this encoding and the table.
    fn arguments(&self, out: Buffer<'_, f32>, meta: Buffer<'_, f32>) -> Vec<Argument> {
        vec![
            Argument::buffer(out),
            Argument::buffer(self.codes),
            Argument::buffer(self.scales),
            Argument::buffer(self.row_scales),
            Argument::buffer(meta),
        ]
    }
}

/// Whether a bank calibrated against `inputs` may run W4A4 on this device.
const fn w4a4(entries: &Entries, inputs: Nvfp4Inputs) -> bool {
    matches!(inputs, Nvfp4Inputs::Nvfp4) && entries.native_fp4_mma
}

/// Whether `bank`'s scales meet the W4A4 kernels' 8-byte copies.
const fn fp4_scales_fit((_, scales, _): Nvfp4Bank<'_>) -> bool {
    scales.address().is_multiple_of(FP4_SCALE_ALIGN)
}

/// Grid of the W4A4 kernels: tiles on x, so the tiles of one expert run while its weights are in
/// L2; weight row blocks on y.
fn fp4_grid(table: &PromptRoutes, rows: usize) -> Result<(u32, u32)> {
    let (row_blocks, tiles) = table.grid(rows)?;
    Ok((tiles, row_blocks))
}

/// Record prompt-width fused `silu(gate(x)) * up(x)` for every routed pair of `tokens` tokens
/// into `out[pair, rows]`, sorting the routes into the front of `scratch` unless `compaction`
/// says this layer's table is already there; [`ExpertSwigluRecorded::Unsupported`] when the
/// shape does not tile, `scratch` is too small, or an operand misses the copy alignment.
pub(super) fn swiglu(
    recording: &Recording<'_>,
    entries: &Entries,
    (plan, tokens): (&ExpertPlan, usize),
    (out, x, routes): Operands<'_>,
    (gate, up, inputs): (Nvfp4Bank<'_>, Nvfp4Bank<'_>, Nvfp4Inputs),
    (scratch, compaction): (Option<Buffer<'_, f32>>, RouteCompaction),
) -> Result<ExpertSwigluRecorded> {
    let Some(Prepared { table, meta, fp4 }) = prepare((plan, tokens), x, routes, scratch)? else {
        return Ok(ExpertSwigluRecorded::Unsupported);
    };
    let fp4 = fp4.filter(|_| w4a4(entries, inputs) && fp4_scales_fit(gate) && fp4_scales_fit(up));
    // The narrow `SwiGLU` kernel copies a row's 16 scale bytes of each step at once.
    let scale_align = match table.tile {
        RouteTile::Narrow => COPY_ALIGN,
        RouteTile::Wide => SCALE_ALIGN,
    };
    if !bank_fits(plan, gate, scale_align)? || !bank_fits(plan, up, scale_align)? {
        return Ok(ExpertSwigluRecorded::Unsupported);
    }
    if out.len() != table.pair_elements(plan.rows)? {
        return Err(Error::invalid("prompt expert swiglu output"));
    }
    let grid = table.grid(plan.rows)?;
    let mut launches = Launches::new(recording, entries);
    if compaction == RouteCompaction::Compact {
        push_sort(&mut launches, (plan, &table, tokens), (meta, routes))?;
    }
    launches.retain(out);
    launches.retain(meta);
    if let Some(fp4) = fp4 {
        fp4.push_quantize(&mut launches, x, plan.input)?;
        let mut arguments = fp4.arguments(out, meta);
        push_bank(&mut arguments, &launches, gate);
        push_bank(&mut arguments, &launches, up);
        push_shape(&mut arguments, plan, &table)?;
        let grid = fp4_grid(&table, plan.rows)?;
        launches.push((FP4_SWIGLU, FP4_SWIGLU_SMEM), grid, THREADS, arguments)?;
        launches.record()?;
        return Ok(ExpertSwigluRecorded::GroupedCompacted);
    }
    let mut arguments = vec![
        Argument::buffer(out),
        Argument::buffer(x),
        Argument::buffer(meta),
    ];
    push_bank(&mut arguments, &launches, gate);
    push_bank(&mut arguments, &launches, up);
    push_shape(&mut arguments, plan, &table)?;
    launches.retain(x);
    launches.push(table.kernel(true, plan.input), grid, THREADS, arguments)?;
    launches.record()?;
    Ok(ExpertSwigluRecorded::GroupedCompacted)
}

/// Record the prompt-width routed down projection of `tokens` tokens into `staging.pairs`, then
/// its deterministic weighted combine into `out`; `false` when the shape does not tile, staging
/// is missing or too small, or an operand misses the copy alignment.
pub(super) fn down_combine(
    recording: &Recording<'_>,
    entries: &Entries,
    (plan, tokens): (&ExpertPlan, usize),
    (out, x, routes): Operands<'_>,
    (bank, inputs): (Nvfp4Bank<'_>, Nvfp4Inputs),
    (staging, compaction): (ExpertStaging<'_>, RouteCompaction),
) -> Result<bool> {
    let Some(pairs) = staging.pairs else {
        return Ok(false);
    };
    let Some(Prepared { table, meta, fp4 }) = prepare((plan, tokens), x, routes, staging.scratch)?
    else {
        return Ok(false);
    };
    let fp4 = fp4.filter(|_| {
        w4a4(entries, inputs)
            && fp4_scales_fit(bank)
            && out.address().is_multiple_of(FP4_COMBINE_ALIGN)
    });
    if !bank_fits(plan, bank, SCALE_ALIGN)? {
        return Ok(false);
    }
    let out_len = tokens
        .checked_mul(plan.rows)
        .ok_or_else(|| Error::invalid("prompt expert output overflows"))?;
    if pairs.len() != table.pair_elements(plan.rows)? || out.len() != out_len {
        return Err(Error::invalid("prompt expert down operands"));
    }
    let grid = table.grid(plan.rows)?;
    // The W4A4 kernel stages BF16 pairs, which the combine reads two columns per thread.
    let (combine_entry, columns) = if fp4.is_some() {
        (FP4_COMBINE, FP4_COMBINE_COLUMNS)
    } else {
        ("expert_combine_routes", 1)
    };
    let combine_grid = u32::try_from(out_len.div_ceil(columns * THREADS as usize))
        .map_err(|_| Error::invalid("prompt expert combine grid"))?;
    let mut launches = Launches::new(recording, entries);
    if compaction == RouteCompaction::Compact {
        push_sort(&mut launches, (plan, &table, tokens), (meta, routes))?;
    }
    launches.retain(pairs);
    launches.retain(meta);
    if let Some(fp4) = fp4 {
        fp4.push_quantize(&mut launches, x, plan.input)?;
        let mut arguments = fp4.arguments(pairs, meta);
        push_bank(&mut arguments, &launches, bank);
        push_shape(&mut arguments, plan, &table)?;
        let grid = fp4_grid(&table, plan.rows)?;
        launches.push((FP4_PROJECT, FP4_PROJECT_SMEM), grid, THREADS, arguments)?;
    } else {
        let mut arguments = vec![
            Argument::buffer(pairs),
            Argument::buffer(x),
            Argument::buffer(meta),
        ];
        push_bank(&mut arguments, &launches, bank);
        push_shape(&mut arguments, plan, &table)?;
        launches.retain(x);
        launches.push(table.kernel(false, plan.input), grid, THREADS, arguments)?;
    }
    let combine = vec![
        Argument::buffer(out),
        Argument::buffer(pairs),
        Argument::buffer(routes),
        Argument::I32(index(tokens)?),
        Argument::I32(index(plan.active)?),
        Argument::I32(index(plan.rows)?),
    ];
    launches.retain(out);
    launches.retain(routes);
    launches.push((combine_entry, 0), (combine_grid, 1), THREADS, combine)?;
    launches.record()?;
    Ok(true)
}
