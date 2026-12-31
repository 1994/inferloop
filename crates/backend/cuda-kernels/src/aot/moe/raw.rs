//! Routed experts over raw GGML blocks: one warp per output for a token or a few (`quant_ggml_entries.cuh`),
//! tensor-core tiles of the pairs that share an expert for every wider batch (`raw_tile.cuh`),
//! so a batch decodes each weight once per tile rather than once per pair.
use super::packed::{Entries, index};
use super::prompt::{Launches, Operands, push_combine, push_sort};
use crate::aot::runtime::Argument;
use crate::contract::buffer::Buffer;
use crate::contract::kernels::{ExpertSwigluRecorded, RouteCompaction};
use crate::contract::plan::ExpertPlan;
use crate::contract::raw_experts::{RawExpertForm, RawExpertTile, raw_expert_block};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};
use infer_ir::GroupedIntFormat;

/// Threads of one block (`RAW_THREADS`).
const THREADS: u32 = 256;
/// Threads of one down block that computes one output per warp; its narrower blocks spread one
/// token's outputs over more of the device.
const ROW_DOWN_THREADS: u32 = 128;
/// Threads that compute one output (`WARP`).
const WARP: u32 = 32;
/// Alignment of the vector loads of inputs and of a bank's first block.
const VECTOR_BYTES: u64 = 16;

/// Entry names of one projection: one warp per output, then by [`RawExpertTile`].
struct Names {
    rows: &'static str,
    tiles: [&'static str; 2],
}

/// Entry names of one format.
struct FormatNames {
    swiglu: Names,
    down: Names,
}

/// The entries `quant_ggml_entries.cuh` and `raw_tile.cuh` compile for the format tag `$tag`.
macro_rules! format_names {
    ($tag:literal) => {
        FormatNames {
            swiglu: Names {
                rows: concat!("expert_swiglu_", $tag),
                tiles: [
                    concat!("expert_tile_swiglu_", $tag, "_p16"),
                    concat!("expert_tile_swiglu_", $tag, "_p32"),
                ],
            },
            down: Names {
                rows: concat!("expert_down_combine_", $tag),
                tiles: [
                    concat!("expert_tile_", $tag, "_p16"),
                    concat!("expert_tile_", $tag, "_p32"),
                ],
            },
        }
    };
}

fn names(format: GroupedIntFormat) -> Result<FormatNames> {
    Ok(match format {
        GroupedIntFormat::Q4K => format_names!("q4_k"),
        GroupedIntFormat::Q5K => format_names!("q5_k"),
        GroupedIntFormat::Q6K => format_names!("q6_k"),
        GroupedIntFormat::Q8_0 => format_names!("q8_0"),
        GroupedIntFormat::Iq4Nl => format_names!("iq4_nl"),
        GroupedIntFormat::Iq4Xs => format_names!("iq4_xs"),
        _ => return Err(Error::invariant("raw expert format without kernels")),
    })
}

/// The tiles of one batch and its sorted route table.
#[derive(Clone, Copy)]
struct Tiles<'s> {
    tile: RawExpertTile,
    /// Upper bound on the tiles.
    bound: usize,
    table: Buffer<'s, f32>,
}

/// The checked shape of one batch.
struct Batch<'p, 's> {
    plan: &'p ExpertPlan,
    tokens: usize,
    /// `None` when every output has its own warp.
    tiles: Option<Tiles<'s>>,
}

fn blocks(count: usize) -> Result<u32> {
    u32::try_from(count).map_err(|_| Error::invalid("raw expert grid"))
}

impl<'p, 's> Batch<'p, 's> {
    /// `None` when no kernel takes the shape, scratch is short, or an operand is unaligned.
    fn new(
        (plan, tokens, format): (&'p ExpertPlan, usize, GroupedIntFormat),
        (x, routes): (Buffer<'_, f32>, Buffer<'_, f32>),
        banks: &[Buffer<'_, u8>],
        scratch: Option<Buffer<'s, f32>>,
    ) -> Result<Option<Self>> {
        let Some(form) = plan.raw_form(format, tokens, scratch.map_or(0, Buffer::len)) else {
            return Ok(None);
        };
        let tiles = match (form, scratch) {
            (RawExpertForm::Rows, _) => None,
            (
                RawExpertForm::Tiles {
                    tile,
                    max_tiles,
                    table,
                },
                Some(scratch),
            ) => Some(Tiles {
                tile,
                bound: max_tiles,
                table: scratch.slice(0..table)?,
            }),
            (RawExpertForm::Tiles { .. }, None) => return Ok(None),
        };
        let block = raw_expert_block(format)
            .ok_or_else(|| Error::invariant("raw expert format without blocks"))?;
        let bank_bytes = plan
            .experts
            .checked_mul(plan.rows)
            .and_then(|cells| cells.checked_mul(plan.input / block.values))
            .and_then(|blocks| blocks.checked_mul(block.bytes))
            .ok_or_else(|| Error::invalid("raw expert bank overflows"))?;
        let pairs = tokens * plan.active;
        let x_rows = if plan.routed_input { pairs } else { tokens };
        if Some(x.len()) != x_rows.checked_mul(plan.input)
            || routes.len() != pairs * 2
            || banks.iter().any(|bank| bank.len() != bank_bytes)
        {
            return Err(Error::invalid("raw expert operands"));
        }
        let aligned = x.address().is_multiple_of(VECTOR_BYTES)
            && banks
                .iter()
                .all(|bank| bank.address().is_multiple_of(VECTOR_BYTES));
        Ok(aligned.then_some(Self {
            plan,
            tokens,
            tiles,
        }))
    }

    /// Elements of one output row per pair.
    fn pair_elements(&self) -> Result<usize> {
        self.tokens
            .checked_mul(self.plan.active)
            .and_then(|pairs| pairs.checked_mul(self.plan.rows))
            .ok_or_else(|| Error::invalid("raw expert output overflows"))
    }

    /// Add the kernel that reads `banks` with one warp per element of `out`.
    fn push_rows(
        &self,
        launches: &mut Launches<'_, '_>,
        name: &'static str,
        (out, x, routes): Operands<'_>,
        banks: &[Buffer<'_, u8>],
    ) -> Result<()> {
        let fused = banks.len() > 1;
        let threads = if fused { THREADS } else { ROW_DOWN_THREADS };
        let grid = blocks(out.len())?.div_ceil(threads / WARP);
        launches.retain(out);
        launches.retain(x);
        launches.retain(routes);
        let mut arguments = vec![
            Argument::buffer(out),
            Argument::buffer(x),
            Argument::buffer(routes),
        ];
        for &bank in banks {
            launches.retain(bank);
            arguments.push(Argument::buffer(bank));
        }
        arguments.extend([
            Argument::I32(index(self.tokens)?),
            Argument::I32(index(self.plan.active)?),
            Argument::I32(index(self.plan.rows)?),
            Argument::I32(index(self.plan.input)?),
        ]);
        // The down kernel always reads one input row per pair.
        if fused {
            arguments.push(Argument::I32(i32::from(self.plan.routed_input)));
        }
        arguments.push(Argument::I32(index(self.plan.experts)?));
        launches.push((name, 0), (grid, 1), threads, arguments)
    }

    fn push_sort(
        &self,
        launches: &mut Launches<'_, '_>,
        tiles: Tiles<'_>,
        routes: Buffer<'_, f32>,
    ) -> Result<()> {
        push_sort(
            launches,
            (self.plan, self.tokens),
            (tiles.bound, tiles.tile.pairs()),
            (tiles.table, routes),
        )
    }

    /// Add the tiles of `banks` into `out[pair, rows]`.
    fn push_tiles(
        &self,
        launches: &mut Launches<'_, '_>,
        (names, tiles): (&Names, Tiles<'_>),
        (out, x): (Buffer<'_, f32>, Buffer<'_, f32>),
        banks: &[Buffer<'_, u8>],
    ) -> Result<()> {
        let name = match tiles.tile {
            RawExpertTile::Few => names.tiles[0],
            RawExpertTile::Many => names.tiles[1],
        };
        let grid = (
            blocks(tiles.bound)?,
            blocks(self.plan.rows.div_ceil(tiles.tile.outputs(banks.len())))?,
        );
        launches.retain(out);
        launches.retain(x);
        launches.retain(tiles.table);
        let mut arguments = vec![
            Argument::buffer(out),
            Argument::buffer(x),
            Argument::buffer(tiles.table),
        ];
        for &bank in banks {
            launches.retain(bank);
            arguments.push(Argument::buffer(bank));
        }
        arguments.extend([
            Argument::I32(index(self.plan.active)?),
            Argument::I32(index(self.plan.rows)?),
            Argument::I32(index(self.plan.input)?),
            Argument::I32(i32::from(self.plan.routed_input)),
            Argument::I32(index(self.plan.experts)?),
            Argument::I32(index(tiles.bound)?),
        ]);
        launches.push((name, 0), grid, THREADS, arguments)
    }
}

/// Record fused `silu(gate(x)) * up(x)` of `tokens` tokens into `out[pair, rows]`, leaving the
/// batch's sorted route table, if it has one, in `scratch`.
pub(super) fn swiglu(
    recording: &Recording<'_>,
    entries: &Entries,
    (plan, tokens, format): (&ExpertPlan, usize, GroupedIntFormat),
    (out, x, routes): Operands<'_>,
    banks: [Buffer<'_, u8>; 2],
    scratch: Option<Buffer<'_, f32>>,
) -> Result<ExpertSwigluRecorded> {
    let Some(batch) = Batch::new((plan, tokens, format), (x, routes), &banks, scratch)? else {
        return Ok(ExpertSwigluRecorded::Unsupported);
    };
    if out.len() != batch.pair_elements()? {
        return Err(Error::invalid("raw expert swiglu output"));
    }
    let names = names(format)?.swiglu;
    let mut launches = Launches::new(recording, entries);
    let recorded = match batch.tiles {
        None => {
            batch.push_rows(&mut launches, names.rows, (out, x, routes), &banks)?;
            ExpertSwigluRecorded::Standard
        }
        Some(tiles) => {
            batch.push_sort(&mut launches, tiles, routes)?;
            batch.push_tiles(&mut launches, (&names, tiles), (out, x), &banks)?;
            ExpertSwigluRecorded::GroupedCompacted
        }
    };
    launches.record()?;
    Ok(recorded)
}

/// Record the routed down projection of `tokens` tokens and its weighted combine into `out`,
/// staging tiles through `pairs`; `false` when no kernel takes the shape.
/// [`RouteCompaction::ReuseScratch`] says [`swiglu`] left this layer's route table in `scratch`.
pub(super) fn down_combine(
    recording: &Recording<'_>,
    entries: &Entries,
    (plan, tokens, format): (&ExpertPlan, usize, GroupedIntFormat),
    (out, x, routes): Operands<'_>,
    bank: Buffer<'_, u8>,
    (pairs, scratch, compaction): (Buffer<'_, f32>, Option<Buffer<'_, f32>>, RouteCompaction),
) -> Result<bool> {
    let Some(batch) = Batch::new((plan, tokens, format), (x, routes), &[bank], scratch)? else {
        return Ok(false);
    };
    if pairs.len() != batch.pair_elements()? || Some(out.len()) != tokens.checked_mul(plan.rows) {
        return Err(Error::invalid("raw expert down operands"));
    }
    let names = names(format)?.down;
    let mut launches = Launches::new(recording, entries);
    match batch.tiles {
        None => batch.push_rows(&mut launches, names.rows, (out, x, routes), &[bank])?,
        Some(tiles) => {
            if compaction == RouteCompaction::Compact {
                batch.push_sort(&mut launches, tiles, routes)?;
            }
            batch.push_tiles(&mut launches, (&names, tiles), (pairs, x), &[bank])?;
            push_combine(&mut launches, (plan, tokens), (out, pairs, routes), false)?;
        }
    }
    launches.record()?;
    Ok(true)
}
