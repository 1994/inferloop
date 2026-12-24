//! Stacked tensor-core split-KV attention: one CTA per KV head, split and sequence holds every
//! query row that reads that head, so a verification step reads each page once for all its
//! candidates instead of once per lane group.
use super::super::core_module::{CoreEntries, idx, u32_of};
use super::super::driver::Function;
use super::super::runtime::{Argument, LaunchSpec};
use super::{Bf16Merge, FatbinAttention, META_STRIDE, attention_entries, retain_kv};
use crate::contract::attention::{
    DecodeBf16Buffers, DecodeBuffers, KvCache, LanesDecodePlan, Partials, STACKED_MMA_ROWS,
    stacked_mma_serves, stacks_lanes,
};
use crate::contract::draft::{DraftAttention, DraftContextSplit};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};
use infer_ir::KvCacheEncoding;
use std::sync::Arc;

/// Query rows of one `mma.sync.m16n8k16` tile; each warp owns one.
const TILE_ROWS: usize = 16;
/// Threads of one warp.
const WARP_THREADS: usize = 32;
/// BF16 elements padding each shared-memory row, matching `STACKED_PAD` in the kernel.
const SHARED_PAD: usize = 8;
/// K/V pipeline stages, matching `STACKED_STAGES`.
const STAGES: usize = 2;
/// Head width from which the kernel stages 16 keys per tile instead of 32.
const WIDE_DIM: usize = 256;
/// Keys per K/V tile below [`WIDE_DIM`].
const NARROW_TILE_KEYS: usize = 32;
/// Keys per K/V tile at [`WIDE_DIM`].
const WIDE_TILE_KEYS: usize = 16;

/// Keys per K/V tile at head width `dim`.
const fn tile_keys(dim: usize) -> usize {
    if dim >= WIDE_DIM {
        WIDE_TILE_KEYS
    } else {
        NARROW_TILE_KEYS
    }
}

/// Warps and dynamic shared bytes of a CTA stacking `rows` query rows of width `dim`.
pub(super) fn launch_shape(rows: usize, dim: usize) -> Result<(u32, u32)> {
    if rows == 0 || rows > STACKED_MMA_ROWS {
        return Err(Error::invalid("stacked attention rows out of range"));
    }
    let tiles = rows.div_ceil(TILE_ROWS);
    let keys = tile_keys(dim);
    let stride = (dim + SHARED_PAD) * size_of::<u16>();
    let bytes = (tiles * TILE_ROWS + STAGES * 2 * keys) * stride;
    Ok((u32_of(tiles * WARP_THREADS)?, u32_of(bytes)?))
}

/// Opt `function` into the dynamic shared memory of its widest launch. The attribute belongs to
/// the process-wide function, so a narrower launch recorded later must not lower it below a node
/// already captured with more rows.
fn opt_into_shared(function: &Function, dim: usize) -> Result<()> {
    let (_, widest) = launch_shape(STACKED_MMA_ROWS, dim)?;
    function.set_max_dynamic_shared_memory(widest)
}

/// The verification kernel for a head width, query precision and cache encoding.
fn verify_entry(wide: bool, bf16_query: bool, encoding: KvCacheEncoding) -> Result<&'static str> {
    const ENTRIES: [[[&str; 3]; 2]; 2] = [
        [
            [
                "attn_stacked_verify_d128",
                "attn_stacked_verify_d128_fp8",
                "attn_stacked_verify_d128_nvfp4",
            ],
            [
                "attn_stacked_verify_d128_bf16",
                "attn_stacked_verify_d128_bf16_fp8",
                "attn_stacked_verify_d128_bf16_nvfp4",
            ],
        ],
        [
            [
                "attn_stacked_verify_d256",
                "attn_stacked_verify_d256_fp8",
                "attn_stacked_verify_d256_nvfp4",
            ],
            [
                "attn_stacked_verify_d256_bf16",
                "attn_stacked_verify_d256_bf16_fp8",
                "attn_stacked_verify_d256_bf16_nvfp4",
            ],
        ],
    ];
    let format = match encoding {
        KvCacheEncoding::Bf16 => 0,
        KvCacheEncoding::Fp8E4m3 => 1,
        KvCacheEncoding::NvFp4 => 2,
        _ => return Err(Error::invalid("stacked attention cache encoding")),
    };
    Ok(ENTRIES[usize::from(wide)][usize::from(bf16_query)][format])
}

/// The partial row stride of a stacked launch: one row per query head of a KV head's group.
pub(super) const fn row_stride(group: usize) -> usize {
    group
}

/// Query and output of a lane batch in either activation precision.
pub(super) enum StackedIo<'a> {
    F32(DecodeBuffers<'a>),
    Bf16(DecodeBf16Buffers<'a>),
}

impl StackedIo<'_> {
    const fn cache(&self) -> KvCache<'_> {
        match self {
            Self::F32(buffers) => buffers.cache,
            Self::Bf16(buffers) => buffers.cache,
        }
    }
}

impl FatbinAttention {
    /// Record a lane batch whose sequences each stack `plan.table_group` lanes; see
    /// [`stacks_lanes`].
    ///
    /// # Errors
    /// Rejects a plan the stacked kernels do not serve, short buffers, or a failed launch.
    pub(super) fn record_stacked_lanes(
        &self,
        recording: &Recording<'_>,
        plan: LanesDecodePlan,
        partials: Partials<'_>,
        io: &StackedIo<'_>,
    ) -> Result<()> {
        let decode = plan.decode;
        let cache = io.cache();
        if !stacks_lanes(
            &decode,
            plan.table_group,
            plan.per_lane,
            cache.buffers.encoding(),
        ) || plan.parts == 0
            || plan.lanes == 0
            || plan.table_rows == 0
            || !plan.lanes.is_multiple_of(plan.table_group)
            || plan.lanes / plan.table_group > plan.table_rows
            || (cache.dim, cache.groups) != (decode.dim, decode.kv_heads)
            || decode.block == 0
            // The kernel resolves one page per staged tile.
            || !decode.block.is_multiple_of(tile_keys(decode.dim))
        {
            return Err(Error::invalid("stacked attention plan invalid"));
        }
        let (heads, kv_heads, dim) = (decode.heads, decode.kv_heads, decode.dim);
        let group = heads / kv_heads;
        let sequences = plan.lanes / plan.table_group;
        let stride = row_stride(group);
        let rows = plan.lanes * kv_heads * plan.parts * stride;
        let _ = partials
            .numerator
            .require("stacked numerator", rows * dim)?;
        let _ = partials.maxima.require("stacked maxima", rows)?;
        let _ = partials.sums.require("stacked sums", rows)?;
        let elements = plan.lanes * heads * dim;
        let (query, metadata, table, bf16_query) = match io {
            StackedIo::F32(b) => {
                let _ = b.output.require("stacked output", elements)?;
                let _ = b.query.require("stacked query", elements)?;
                recording.retain(b.output);
                recording.retain(b.query);
                (Argument::buffer(b.query), b.metadata, b.table, false)
            }
            StackedIo::Bf16(b) => {
                let _ = b.output.require("stacked output", elements)?;
                let _ = b.query.require("stacked query", elements)?;
                recording.retain(b.output);
                recording.retain(b.query);
                (Argument::buffer(b.query), b.metadata, b.table, true)
            }
        };
        let entry = verify_entry(dim == WIDE_DIM, bf16_query, cache.buffers.encoding())?;
        if !table.len().is_multiple_of(plan.table_rows) {
            return Err(Error::invalid("stacked attention table invalid"));
        }
        let table_cols = table.len() / plan.table_rows;
        let _ = metadata.require("stacked metadata", plan.lanes * META_STRIDE)?;
        let (keys, values, _, capacity) = retain_kv(recording, cache)?;
        for buf in [partials.numerator, partials.maxima, partials.sums] {
            recording.retain(buf);
        }
        recording.retain(metadata);
        recording.retain(table);

        let entries = attention_entries(self.ordinal)?;
        let (threads, shared) = launch_shape(plan.table_group * group, dim)?;
        let function = entries.function(entry)?;
        opt_into_shared(function, dim)?;
        LaunchSpec::new(
            Arc::clone(function),
            (u32_of(kv_heads)?, u32_of(plan.parts)?, u32_of(sequences)?),
            (threads, 1, 1),
            vec![
                Argument::buffer(partials.numerator),
                Argument::buffer(partials.maxima),
                Argument::buffer(partials.sums),
                query,
                keys,
                values,
                Argument::buffer(metadata),
                Argument::buffer(table),
                Argument::I32(idx(heads)?),
                Argument::I32(idx(kv_heads)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(decode.window),
                Argument::F32(cache.scales[0]),
                Argument::F32(cache.scales[1]),
                Argument::I32(idx(decode.block)?),
                Argument::I32(idx(plan.parts)?),
                Argument::I32(idx(stride)?),
                Argument::I32(idx(table_cols)?),
                Argument::I32(idx(plan.table_group)?),
                Argument::I32(idx(META_STRIDE)?),
            ],
        )
        .with_shared_mem(shared)
        .record(recording, Vec::new())?;
        merge(&entries, recording, partials, io, (plan, stride))
    }
}

/// Combine the stacked partials into each lane's output in its activation precision.
fn merge(
    entries: &CoreEntries,
    recording: &Recording<'_>,
    partials: Partials<'_>,
    io: &StackedIo<'_>,
    (plan, stride): (LanesDecodePlan, usize),
) -> Result<()> {
    let decode = plan.decode;
    let group = decode.heads / decode.kv_heads;
    match io {
        StackedIo::Bf16(b) => FatbinAttention::record_split_merge_bf16(
            recording,
            entries,
            partials,
            b.output,
            Bf16Merge {
                total_heads: plan.lanes * decode.heads,
                group,
                parts: plan.parts,
                dim: decode.dim,
                row_stride: stride,
                row_offset: 0,
            },
        ),
        StackedIo::F32(b) => FatbinAttention::record_split_merge(
            recording,
            entries,
            partials,
            b.output,
            plan.lanes * decode.heads,
            group,
            plan.parts,
            decode.dim,
            stride,
            0,
        ),
    }
}

/// Record a block-draft attention whose slots each split their context `split.parts` ways: one
/// stacked CTA per KV head, part and slot holds the block's rows times the query group, then the
/// split merge writes the F32 output.
///
/// # Errors
/// Rejects a geometry the stacked kernels do not serve, short scratch, or a failed launch.
pub(in crate::aot) fn record_stacked_draft(
    ordinal: usize,
    recording: &Recording<'_>,
    attention: &DraftAttention<'_>,
    split: DraftContextSplit<'_>,
) -> Result<()> {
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
        ..
    } = *attention;
    let stacked = block.checked_mul(group).unwrap_or(0);
    if !stacked_mma_serves(stacked, dim, KvCacheEncoding::Bf16)
        || split.parts == 0
        || block == 0
        || !rows.is_multiple_of(block)
    {
        return Err(Error::invalid("stacked draft attention geometry invalid"));
    }
    let slots = rows / block;
    let partial_rows = rows * kv_heads * group * split.parts;
    let partials = split.partials;
    let _ = partials
        .numerator
        .require("draft numerator", partial_rows * dim)?;
    let _ = partials.maxima.require("draft maxima", partial_rows)?;
    let _ = partials.sums.require("draft sums", partial_rows)?;
    for buf in [
        partials.numerator,
        partials.maxima,
        partials.sums,
        out,
        queries,
    ] {
        recording.retain(buf);
    }
    recording.retain(keys);
    recording.retain(values);
    recording.retain(bases);
    recording.retain(rings);
    let entries = attention_entries(ordinal)?;
    let entry = if dim == WIDE_DIM {
        "attn_stacked_draft_d256"
    } else {
        "attn_stacked_draft_d128"
    };
    let (threads, shared) = launch_shape(stacked, dim)?;
    let function = entries.function(entry)?;
    opt_into_shared(function, dim)?;
    LaunchSpec::new(
        Arc::clone(function),
        (u32_of(kv_heads)?, u32_of(split.parts)?, u32_of(slots)?),
        (threads, 1, 1),
        vec![
            Argument::buffer(partials.numerator),
            Argument::buffer(partials.maxima),
            Argument::buffer(partials.sums),
            Argument::buffer(queries),
            Argument::buffer(keys),
            Argument::buffer(values),
            Argument::buffer(bases),
            Argument::buffer(rings),
            Argument::I32(idx(kv_heads)?),
            Argument::I32(idx(group)?),
            Argument::I32(idx(capacity)?),
            Argument::I32(idx(block)?),
            Argument::I32(idx(ring_rows)?),
            Argument::I32(idx(window)?),
            Argument::I32(i32::from(causal)),
            Argument::I32(idx(split.parts)?),
        ],
    )
    .with_shared_mem(shared)
    .record(recording, Vec::new())?;
    FatbinAttention::record_split_merge(
        recording,
        &entries,
        partials,
        out,
        rows * kv_heads * group,
        group,
        split.parts,
        dim,
        row_stride(group),
        0,
    )
}
