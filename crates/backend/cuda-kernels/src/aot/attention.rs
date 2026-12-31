//! Driver-only fatbin implementation of KV append, dense SDPA, paged decode, split-KV
//! verification, and pooled speculative attention (`attention-ops.fatbin`).
use super::core_module::{
    CoreEntries, FatbinPart, ModuleCache, idx, load_cached_bundle, record_3d, u32_of,
};
use super::runtime::Argument;
use crate::contract::attention::{
    AppendBf16Buffers, AppendBuffers, Attention, DecodeBf16Buffers, DecodeBuffers, DecodePlan,
    DenseBuffers, DensePlan, GROUPED_ROWS, KvBuffers, KvCache, LanesAppendPlan, LanesDecodePlan,
    Partials, PooledAppendBuffers, PooledDecodeBuffers, PooledPlan, PrefillAppendPlan,
    PrefillDecodePlan, RaggedAppendBf16Buffers, RaggedAppendBuffers, RaggedAppendPlan,
    STACKED_LANE_ROWS, STACKED_ROWS, SplitDecodePlan, TreeDecodeBf16Buffers, TreeDecodeBuffers,
    TreeDecodePlan, TreeKvCompactBuffers, TreeKvCompactPlan, VERIFY_LANES, VerifyDecodeBf16Buffers,
    VerifyDecodeBuffers, kv_row_len, stacks_lanes,
};
use crate::contract::buffer::{Bf16, Buffer};
use crate::contract::catalog::CANONICAL_MAX_HEAD_DIM;
use crate::contract::recording::Recording;
use infer_core::{Error, Result};
use infer_ir::KvCacheEncoding;
use std::sync::{Arc, OnceLock};

mod stacked;
use stacked::StackedIo;
pub(super) use stacked::record_stacked_draft;

const ATTENTION_KV_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attention-kv.fatbin"));
const ATTENTION_SPLIT_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attention-split.fatbin"));
const ATTENTION_STACKED_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attention-stacked.fatbin"));
const THREADS: u32 = 256;
const WARP_THREADS: u32 = 32;
const FAST_SPLIT_THREADS: u32 = 128;
const FAST_SPLIT_MAX_GROUP: usize = 4;
/// Queries sharing staged KV per `attn_tree_decode` block (`TREE_ATTN_WARPS`), one warp each.
const TREE_ATTN_WARPS: usize = 4;
const TREE_ATTN_THREADS: u32 = 128;
const FAST_SPLIT_DIM_128: usize = 128;
const FAST_SPLIT_DIM_256: usize = 256;
/// Rows of the largest unit `split_fast.cuh` reads through one page-table entry.
const FAST_SPLIT_UNIT: usize = 16;
const MAX_CTA_WARPS: usize = 8;
/// Maximum warps per CTA for `attn_split_partial` when co-scheduling candidate lanes of one
/// sequence (`16 * 32 = 512` threads; keeps `<= 128` regs/thread within SM80+ CTA limits and
/// lets `group = 4, verify = 3` share KV loads across all 3 candidates in 12 warps / 384 threads).
const MAX_SPLIT_CTA_WARPS: usize = 16;
const POOLED_BLOCK_SIZE: usize = 32;
const META_STRIDE: usize = 4;
const MAX_DIM: usize = CANONICAL_MAX_HEAD_DIM;
const TREE_MAX_NODES: usize = 32;
const NVFP4_BLOCK_ELEMENTS: usize = 16;

const FMT_F32: i32 = 0;
const FMT_FP8: i32 = 1;
const FMT_F16: i32 = 2;
const FMT_BF16: i32 = 3;
const FMT_NVFP4: i32 = 4;

const KV_ENTRIES: [&str; 27] = [
    "attn_append",
    "attn_append_bf16",
    "attn_append_prefill",
    "attn_append_prefill_bf16",
    "attn_append_lanes",
    "attn_append_lanes_bf16",
    "attn_append_ragged",
    "attn_append_ragged_bf16",
    "attn_dense",
    "attn_decode_paged",
    "attn_decode_paged_bf16",
    "attn_pack_control",
    "attn_append_nvfp4",
    "attn_append_bf16_nvfp4",
    "attn_append_prefill_nvfp4",
    "attn_append_prefill_bf16_nvfp4",
    "attn_append_lanes_nvfp4",
    "attn_append_lanes_bf16_nvfp4",
    "attn_append_ragged_nvfp4",
    "attn_append_ragged_bf16_nvfp4",
    "attn_decode_paged_nvfp4",
    "attn_decode_paged_bf16_nvfp4",
    "attn_tree_decode",
    "attn_tree_decode_bf16",
    "attn_tree_decode_nvfp4",
    "attn_tree_decode_bf16_nvfp4",
    "attn_kv_compact_tree",
];

const SPLIT_ENTRIES: [&str; 19] = [
    "attn_split_partial",
    "attn_split_partial_bf16",
    "attn_split_partial_fast_d128",
    "attn_split_partial_fast_d256",
    "attn_split_partial_fast_d128_bf16",
    "attn_split_partial_fast_d256_bf16",
    "attn_split_merge",
    "attn_split_merge_bf16",
    "attn_append_pooled",
    "attn_pooled_partial",
    "attn_pooled_merge",
    "attn_split_partial_nvfp4",
    "attn_split_partial_bf16_nvfp4",
    "attn_split_partial_fast_d128_nvfp4",
    "attn_split_partial_fast_d256_nvfp4",
    "attn_split_partial_fast_d128_bf16_nvfp4",
    "attn_split_partial_fast_d256_bf16_nvfp4",
    "attn_append_pooled_nvfp4",
    "attn_pooled_partial_nvfp4",
];

const STACKED_ENTRIES: [&str; 14] = [
    "attn_stacked_verify_d128_fp8",
    "attn_stacked_verify_d128_nvfp4",
    "attn_stacked_verify_d128_bf16_fp8",
    "attn_stacked_verify_d128_bf16_nvfp4",
    "attn_stacked_verify_d256_fp8",
    "attn_stacked_verify_d256_nvfp4",
    "attn_stacked_verify_d256_bf16_fp8",
    "attn_stacked_verify_d256_bf16_nvfp4",
    "attn_stacked_verify_d128",
    "attn_stacked_verify_d256",
    "attn_stacked_verify_d128_bf16",
    "attn_stacked_verify_d256_bf16",
    "attn_stacked_draft_d128",
    "attn_stacked_draft_d256",
];

/// Each kernel that reads or writes cache pages and its NVFP4 entry: the same parameters,
/// compiled for NVFP4 pages alone so the other encodings keep their registers and shared memory.
const NVFP4_ENTRIES: [(&str, &str); 20] = [
    ("attn_append", "attn_append_nvfp4"),
    ("attn_append_bf16", "attn_append_bf16_nvfp4"),
    ("attn_append_prefill", "attn_append_prefill_nvfp4"),
    ("attn_append_prefill_bf16", "attn_append_prefill_bf16_nvfp4"),
    ("attn_append_lanes", "attn_append_lanes_nvfp4"),
    ("attn_append_lanes_bf16", "attn_append_lanes_bf16_nvfp4"),
    ("attn_append_ragged", "attn_append_ragged_nvfp4"),
    ("attn_append_ragged_bf16", "attn_append_ragged_bf16_nvfp4"),
    ("attn_decode_paged", "attn_decode_paged_nvfp4"),
    ("attn_decode_paged_bf16", "attn_decode_paged_bf16_nvfp4"),
    ("attn_split_partial", "attn_split_partial_nvfp4"),
    ("attn_split_partial_bf16", "attn_split_partial_bf16_nvfp4"),
    (
        "attn_split_partial_fast_d128",
        "attn_split_partial_fast_d128_nvfp4",
    ),
    (
        "attn_split_partial_fast_d256",
        "attn_split_partial_fast_d256_nvfp4",
    ),
    (
        "attn_split_partial_fast_d128_bf16",
        "attn_split_partial_fast_d128_bf16_nvfp4",
    ),
    (
        "attn_split_partial_fast_d256_bf16",
        "attn_split_partial_fast_d256_bf16_nvfp4",
    ),
    ("attn_append_pooled", "attn_append_pooled_nvfp4"),
    ("attn_pooled_partial", "attn_pooled_partial_nvfp4"),
    ("attn_tree_decode", "attn_tree_decode_nvfp4"),
    ("attn_tree_decode_bf16", "attn_tree_decode_bf16_nvfp4"),
];

/// The entry of kernel `entry` for cache encoding `fmt`.
fn for_format(entry: &'static str, fmt: i32) -> Result<&'static str> {
    if fmt != FMT_NVFP4 {
        return Ok(entry);
    }
    NVFP4_ENTRIES
        .iter()
        .find(|(plain, _)| *plain == entry)
        .map(|(_, nvfp4)| *nvfp4)
        .ok_or_else(|| Error::unsupported(format!("{entry} has no NVFP4 KV entry")))
}

fn attention_entries(ordinal: usize) -> Result<Arc<CoreEntries>> {
    static LOADED: ModuleCache = OnceLock::new();
    const PARTS: [FatbinPart; 3] = [
        FatbinPart {
            label: "attention-kv",
            image: ATTENTION_KV_FATBIN,
            entries: &KV_ENTRIES,
        },
        FatbinPart {
            label: "attention-split",
            image: ATTENTION_SPLIT_FATBIN,
            entries: &SPLIT_ENTRIES,
        },
        FatbinPart {
            label: "attention-stacked",
            image: ATTENTION_STACKED_FATBIN,
            entries: &STACKED_ENTRIES,
        },
    ];
    load_cached_bundle(&LOADED, ordinal, "attention-ops", &PARTS)
}

/// Preload `attention-ops` fatbin entries on `ordinal` outside stream capture.
pub(super) fn preload(ordinal: usize) {
    let _ = attention_entries(ordinal);
}

fn retain_kv(
    recording: &Recording<'_>,
    cache: KvCache<'_>,
) -> Result<(Argument, Argument, i32, usize)> {
    let capacity = cache
        .rows()
        .ok_or_else(|| Error::invalid("attention kv cache geometry invalid"))?;
    let (keys_arg, values_arg, fmt) = match cache.buffers {
        KvBuffers::F32 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
            (Argument::buffer(keys), Argument::buffer(values), FMT_F32)
        }
        KvBuffers::Fp8 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
            (Argument::buffer(keys), Argument::buffer(values), FMT_FP8)
        }
        KvBuffers::F16 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
            (Argument::buffer(keys), Argument::buffer(values), FMT_F16)
        }
        KvBuffers::Bf16 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
            (Argument::buffer(keys), Argument::buffer(values), FMT_BF16)
        }
        KvBuffers::NvFp4 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
            (Argument::buffer(keys), Argument::buffer(values), FMT_NVFP4)
        }
    };
    Ok((keys_arg, values_arg, fmt, capacity))
}

/// The pool's paged keys and values as the pooled kernels take them.
struct PooledPages<'a> {
    keys: Argument,
    values: Argument,
    fmt: i32,
    /// Physical rows per head.
    physical: usize,
    buffers: KvBuffers<'a>,
}

impl<'a> PooledPages<'a> {
    /// # Errors
    /// Rejects a cache the pooled kernels do not read (only FP8 and NVFP4 pages) and buffers
    /// that do not hold whole rows of `kv_heads` heads of `dim` values.
    fn of(buffers: KvBuffers<'a>, kv_heads: usize, dim: usize) -> Result<Self> {
        let (keys, values, fmt) = match buffers {
            KvBuffers::Fp8 { keys, values } => {
                (Argument::buffer(keys), Argument::buffer(values), FMT_FP8)
            }
            KvBuffers::NvFp4 { keys, values } => {
                (Argument::buffer(keys), Argument::buffer(values), FMT_NVFP4)
            }
            _ => return Err(Error::invalid("pooled attention reads FP8 or NVFP4 pages")),
        };
        let row = kv_row_len(buffers.encoding(), dim)
            .and_then(|row| row.checked_mul(kv_heads))
            .filter(|&row| row > 0)
            .ok_or_else(|| Error::invalid("pooled page geometry invalid"))?;
        let [key_len, value_len] = buffers.lens();
        if key_len != value_len || !key_len.is_multiple_of(row) {
            return Err(Error::invalid("pooled page geometry invalid"));
        }
        Ok(Self {
            keys,
            values,
            fmt,
            physical: key_len / row,
            buffers,
        })
    }

    fn retain(&self, recording: &Recording<'_>) {
        match self.buffers {
            KvBuffers::Fp8 { keys, values } => {
                recording.retain(keys);
                recording.retain(values);
            }
            KvBuffers::NvFp4 { keys, values } => {
                recording.retain(keys);
                recording.retain(values);
            }
            KvBuffers::F32 { .. } | KvBuffers::F16 { .. } | KvBuffers::Bf16 { .. } => {}
        }
    }
}

fn validate_decode_plan(decode: DecodePlan) -> Result<(usize, usize, usize, usize)> {
    if decode.heads == 0
        || decode.kv_heads == 0
        || !decode.heads.is_multiple_of(decode.kv_heads)
        || decode.dim == 0
        || decode.dim > MAX_DIM
        || decode.block == 0
    {
        return Err(Error::invalid("attention decode plan invalid"));
    }
    Ok((decode.heads, decode.kv_heads, decode.dim, decode.block))
}

fn validate_ragged_append(
    plan: RaggedAppendPlan,
    cache: KvCache<'_>,
    row_meta: Buffer<'_, i32>,
    table: Buffer<'_, i32>,
) -> Result<usize> {
    if plan.kv_heads == 0
        || plan.rows == 0
        || plan.block == 0
        || plan.table_rows == 0
        || cache.dim == 0
        || cache.groups != plan.kv_heads
        || table.is_empty()
        || !table.len().is_multiple_of(plan.table_rows)
    {
        return Err(Error::invalid("append ragged plan invalid"));
    }
    let meta_needed = plan
        .rows
        .checked_mul(META_STRIDE)
        .ok_or_else(|| Error::invalid("append ragged metadata overflow"))?;
    let _ = row_meta.require("append ragged metadata", meta_needed)?;
    plan.rows
        .checked_mul(plan.kv_heads)
        .and_then(|n| n.checked_mul(cache.dim))
        .ok_or_else(|| Error::invalid("append ragged operand overflow"))
}

/// Attention kernels backed by `attention-ops.fatbin`.
pub struct FatbinAttention {
    ordinal: usize,
}

impl FatbinAttention {
    /// Build the attention launcher for `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    fn record_dense_inner(
        &self,
        recording: &Recording<'_>,
        plan: DensePlan,
        buffers: DenseBuffers<'_>,
    ) -> Result<()> {
        if plan.head_width == 0
            || plan.head_width > MAX_DIM
            || plan.value_width == 0
            || plan.value_width > MAX_DIM
            || plan.group == 0
            || plan.query_rows == 0
            || plan.key_rows == 0
            || !buffers
                .query
                .len()
                .is_multiple_of(plan.query_rows * plan.head_width)
            || buffers.query.is_empty()
        {
            return Err(Error::invalid("dense attention geometry invalid"));
        }
        let heads = buffers.query.len() / (plan.query_rows * plan.head_width);
        if !heads.is_multiple_of(plan.group) {
            return Err(Error::invalid("dense attention heads must divide by group"));
        }
        let kv_heads = heads / plan.group;
        let _ = buffers
            .out
            .require("dense output", plan.query_rows * heads * plan.value_width)?;
        let _ = buffers
            .key
            .require("dense key", plan.key_rows * kv_heads * plan.head_width)?;
        let _ = buffers
            .value
            .require("dense value", plan.key_rows * kv_heads * plan.value_width)?;
        for buf in [buffers.out, buffers.query, buffers.key, buffers.value] {
            recording.retain(buf);
        }
        let entries = attention_entries(self.ordinal)?;
        let function = entries.function("attn_dense")?;
        record_3d(
            recording,
            function,
            (u32_of(plan.query_rows)?, u32_of(heads)?, 1),
            WARP_THREADS,
            false,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.query),
                Argument::buffer(buffers.key),
                Argument::buffer(buffers.value),
                Argument::I32(idx(plan.query_rows)?),
                Argument::I32(idx(plan.key_rows)?),
                Argument::I32(idx(heads)?),
                Argument::I32(idx(kv_heads)?),
                Argument::I32(idx(plan.head_width)?),
                Argument::I32(idx(plan.value_width)?),
                Argument::I32(plan.tokens),
                Argument::I32(plan.queries),
                Argument::F32(plan.scale),
                Argument::I32(plan.frame_tokens),
                Argument::I32(plan.query_start),
                Argument::I32(plan.left),
                Argument::I32(plan.right),
                Argument::I32(plan.mask),
            ],
        )
    }

    fn record_paged_decode(
        &self,
        recording: &Recording<'_>,
        decode: DecodePlan,
        lanes: usize,
        prefill_mode: bool,
        buffers: DecodeBuffers<'_>,
    ) -> Result<()> {
        let (heads, kv_heads, dim, block) = validate_decode_plan(decode)?;
        if lanes == 0 || buffers.cache.groups != kv_heads || buffers.cache.dim != dim {
            return Err(Error::invalid("paged decode cache mismatch"));
        }
        let (keys_arg, values_arg, fmt, capacity) = retain_kv(recording, buffers.cache)?;
        let expected_qo = lanes * heads * dim;
        let _ = buffers.output.require("decode output", expected_qo)?;
        let _ = buffers.query.require("decode query", expected_qo)?;
        recording.retain(buffers.output);
        recording.retain(buffers.query);
        recording.retain(buffers.metadata);
        recording.retain(buffers.table);

        let group = heads / kv_heads;
        let (grid_y, threads) = if group <= MAX_CTA_WARPS {
            (u32_of(kv_heads)?, u32_of(group)? * WARP_THREADS)
        } else {
            (u32_of(heads)?, WARP_THREADS)
        };
        let entries = attention_entries(self.ordinal)?;
        let function = entries.function(for_format("attn_decode_paged", fmt)?)?;
        record_3d(
            recording,
            function,
            (u32_of(lanes)?, grid_y, 1),
            threads,
            false,
            vec![
                Argument::buffer(buffers.output),
                Argument::buffer(buffers.query),
                keys_arg,
                values_arg,
                Argument::buffer(buffers.metadata),
                Argument::buffer(buffers.table),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(heads)?),
                Argument::I32(idx(kv_heads)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(idx(dim)?),
                Argument::I32(decode.window),
                Argument::F32(buffers.cache.scales[0]),
                Argument::F32(buffers.cache.scales[1]),
                Argument::I32(idx(block)?),
                Argument::I32(i32::from(prefill_mode)),
                Argument::I32(fmt),
            ],
        )
    }

    fn record_paged_decode_bf16(
        &self,
        recording: &Recording<'_>,
        decode: DecodePlan,
        lanes: usize,
        prefill_mode: bool,
        buffers: DecodeBf16Buffers<'_>,
    ) -> Result<()> {
        let (heads, kv_heads, dim, block) = validate_decode_plan(decode)?;
        if lanes == 0 || buffers.cache.groups != kv_heads || buffers.cache.dim != dim {
            return Err(Error::invalid("paged decode cache mismatch"));
        }
        let (keys_arg, values_arg, fmt, capacity) = retain_kv(recording, buffers.cache)?;
        let expected_qo = lanes * heads * dim;
        let _ = buffers.output.require("decode output", expected_qo)?;
        let _ = buffers.query.require("decode query", expected_qo)?;
        recording.retain(buffers.output);
        recording.retain(buffers.query);
        recording.retain(buffers.metadata);
        recording.retain(buffers.table);

        let group = heads / kv_heads;
        let (grid_y, threads) = if group <= MAX_CTA_WARPS {
            (u32_of(kv_heads)?, u32_of(group)? * WARP_THREADS)
        } else {
            (u32_of(heads)?, WARP_THREADS)
        };
        let entries = attention_entries(self.ordinal)?;
        let function = entries.function(for_format("attn_decode_paged_bf16", fmt)?)?;
        record_3d(
            recording,
            function,
            (u32_of(lanes)?, grid_y, 1),
            threads,
            false,
            vec![
                Argument::buffer(buffers.output),
                Argument::buffer(buffers.query),
                keys_arg,
                values_arg,
                Argument::buffer(buffers.metadata),
                Argument::buffer(buffers.table),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(heads)?),
                Argument::I32(idx(kv_heads)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(idx(dim)?),
                Argument::I32(decode.window),
                Argument::F32(buffers.cache.scales[0]),
                Argument::F32(buffers.cache.scales[1]),
                Argument::I32(idx(block)?),
                Argument::I32(i32::from(prefill_mode)),
                Argument::I32(fmt),
            ],
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Forwards split-KV partial parameters shared by split, verify, and lanes decode"
    )]
    fn record_split_partial_and_merge(
        &self,
        recording: &Recording<'_>,
        decode: DecodePlan,
        partials: Partials<'_>,
        buffers: DecodeBuffers<'_>,
        parts: usize,
        lanes: usize,
        row_stride: usize,
        row_offset: usize,
        per_lane: bool,
        table_rows: usize,
        table_group: usize,
    ) -> Result<()> {
        let (heads, kv_heads, dim, block) = validate_decode_plan(decode)?;
        if parts == 0
            || lanes == 0
            || table_rows == 0
            || table_group == 0
            || !lanes.is_multiple_of(table_group)
            || lanes / table_group > table_rows
            || !buffers.table.len().is_multiple_of(table_rows)
            || buffers.cache.dim != dim
            || buffers.cache.groups != kv_heads * if per_lane { lanes } else { 1 }
        {
            return Err(Error::invalid("split decode geometry invalid"));
        }
        let table_cols = buffers.table.len() / table_rows;
        let blocks = if row_stride <= 1 {
            heads * parts
        } else {
            lanes * kv_heads * parts * row_stride
        };
        let _ = partials
            .numerator
            .require("split numerator", blocks * dim)?;
        let _ = partials.maxima.require("split maxima", blocks)?;
        let _ = partials.sums.require("split sums", blocks)?;
        let _ = buffers
            .output
            .require("split output", lanes * heads * dim)?;
        let _ = buffers.query.require("split query", lanes * heads * dim)?;
        let (keys_arg, values_arg, fmt, capacity) = retain_kv(recording, buffers.cache)?;
        for buf in [
            partials.numerator,
            partials.maxima,
            partials.sums,
            buffers.output,
            buffers.query,
        ] {
            recording.retain(buf);
        }
        recording.retain(buffers.metadata);
        recording.retain(buffers.table);

        let (partial_entry, grid_x, threads) =
            split_partial_launch(decode, lanes, per_lane, table_group)?;
        let entries = attention_entries(self.ordinal)?;
        let partial_fn = entries.function(for_format(partial_entry, fmt)?)?;
        record_3d(
            recording,
            partial_fn,
            (grid_x, u32_of(parts)?, 1),
            threads,
            false,
            vec![
                Argument::buffer(partials.numerator),
                Argument::buffer(partials.maxima),
                Argument::buffer(partials.sums),
                Argument::buffer(buffers.query),
                keys_arg,
                values_arg,
                Argument::buffer(buffers.metadata),
                Argument::buffer(buffers.table),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(heads)?),
                Argument::I32(idx(kv_heads)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(idx(dim)?),
                Argument::I32(decode.window),
                Argument::F32(buffers.cache.scales[0]),
                Argument::F32(buffers.cache.scales[1]),
                Argument::I32(idx(block)?),
                Argument::I32(idx(parts)?),
                Argument::I32(idx(row_stride)?),
                Argument::I32(idx(row_offset)?),
                Argument::I32(i32::from(per_lane)),
                Argument::I32(idx(table_cols)?),
                Argument::I32(idx(table_group)?),
                Argument::I32(idx(META_STRIDE)?),
                Argument::I32(fmt),
            ],
        )?;

        Self::record_split_merge(
            recording,
            &entries,
            partials,
            buffers.output,
            lanes * heads,
            heads / kv_heads,
            parts,
            dim,
            row_stride,
            row_offset,
        )
    }

    fn record_split_merge_bf16(
        recording: &Recording<'_>,
        entries: &CoreEntries,
        partials: Partials<'_>,
        output: Buffer<'_, Bf16>,
        merge: Bf16Merge,
    ) -> Result<()> {
        let Bf16Merge {
            total_heads,
            group,
            parts,
            dim,
            row_stride,
            row_offset,
        } = merge;
        let merge_fn = entries.function("attn_split_merge_bf16")?;
        let merge_threads = if dim >= FAST_SPLIT_DIM_128 {
            FAST_SPLIT_THREADS
        } else {
            WARP_THREADS
        };
        record_3d(
            recording,
            merge_fn,
            (u32_of(total_heads)?, 1, 1),
            merge_threads,
            false,
            vec![
                Argument::buffer(output),
                Argument::buffer(partials.numerator),
                Argument::buffer(partials.maxima),
                Argument::buffer(partials.sums),
                Argument::I32(idx(total_heads)?),
                Argument::I32(idx(group)?),
                Argument::I32(idx(parts)?),
                Argument::I32(idx(dim)?),
                Argument::I32(idx(row_stride)?),
                Argument::I32(idx(row_offset)?),
            ],
        )
    }

    fn record_split_partial_and_merge_bf16(
        &self,
        recording: &Recording<'_>,
        plan: Bf16SplitPlan,
        partials: Partials<'_>,
        buffers: DecodeBf16Buffers<'_>,
    ) -> Result<()> {
        let Bf16SplitPlan {
            decode,
            parts,
            lanes,
            row_stride,
            row_offset,
            per_lane,
            table_rows,
            table_group,
        } = plan;
        let (heads, kv_heads, dim, block) = validate_decode_plan(decode)?;
        if parts == 0
            || lanes == 0
            || table_rows == 0
            || table_group == 0
            || !lanes.is_multiple_of(table_group)
            || lanes / table_group > table_rows
            || !buffers.table.len().is_multiple_of(table_rows)
            || buffers.cache.dim != dim
            || buffers.cache.groups != kv_heads * if per_lane { lanes } else { 1 }
        {
            return Err(Error::invalid("split decode geometry invalid"));
        }
        let table_cols = buffers.table.len() / table_rows;
        let blocks = if row_stride <= 1 {
            heads * parts
        } else {
            lanes * kv_heads * parts * row_stride
        };
        let _ = partials
            .numerator
            .require("split numerator", blocks * dim)?;
        let _ = partials.maxima.require("split maxima", blocks)?;
        let _ = partials.sums.require("split sums", blocks)?;
        let _ = buffers
            .output
            .require("split output", lanes * heads * dim)?;
        let _ = buffers.query.require("split query", lanes * heads * dim)?;
        let (keys_arg, values_arg, fmt, capacity) = retain_kv(recording, buffers.cache)?;
        for buf in [partials.numerator, partials.maxima, partials.sums] {
            recording.retain(buf);
        }
        for buf in [buffers.output, buffers.query] {
            recording.retain(buf);
        }
        recording.retain(buffers.metadata);
        recording.retain(buffers.table);

        let (partial_entry, grid_x, threads) =
            split_partial_launch_bf16(decode, lanes, per_lane, table_group)?;
        let entries = attention_entries(self.ordinal)?;
        let partial_fn = entries.function(for_format(partial_entry, fmt)?)?;
        record_3d(
            recording,
            partial_fn,
            (grid_x, u32_of(parts)?, 1),
            threads,
            false,
            vec![
                Argument::buffer(partials.numerator),
                Argument::buffer(partials.maxima),
                Argument::buffer(partials.sums),
                Argument::buffer(buffers.query),
                keys_arg,
                values_arg,
                Argument::buffer(buffers.metadata),
                Argument::buffer(buffers.table),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(heads)?),
                Argument::I32(idx(kv_heads)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(idx(dim)?),
                Argument::I32(decode.window),
                Argument::F32(buffers.cache.scales[0]),
                Argument::F32(buffers.cache.scales[1]),
                Argument::I32(idx(block)?),
                Argument::I32(idx(parts)?),
                Argument::I32(idx(row_stride)?),
                Argument::I32(idx(row_offset)?),
                Argument::I32(i32::from(per_lane)),
                Argument::I32(idx(table_cols)?),
                Argument::I32(idx(table_group)?),
                Argument::I32(idx(META_STRIDE)?),
                Argument::I32(fmt),
            ],
        )?;

        Self::record_split_merge_bf16(
            recording,
            &entries,
            partials,
            buffers.output,
            Bf16Merge {
                total_heads: lanes * heads,
                group: heads / kv_heads,
                parts,
                dim,
                row_stride,
                row_offset,
            },
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Forwards split-KV merge parameters matching the split partial launch"
    )]
    fn record_split_merge(
        recording: &Recording<'_>,
        entries: &CoreEntries,
        partials: Partials<'_>,
        output: Buffer<'_, f32>,
        total_heads: usize,
        group: usize,
        parts: usize,
        dim: usize,
        row_stride: usize,
        row_offset: usize,
    ) -> Result<()> {
        let merge_fn = entries.function("attn_split_merge")?;
        let merge_threads = if dim >= FAST_SPLIT_DIM_128 {
            FAST_SPLIT_THREADS
        } else {
            WARP_THREADS
        };
        record_3d(
            recording,
            merge_fn,
            (u32_of(total_heads)?, 1, 1),
            merge_threads,
            false,
            vec![
                Argument::buffer(output),
                Argument::buffer(partials.numerator),
                Argument::buffer(partials.maxima),
                Argument::buffer(partials.sums),
                Argument::I32(idx(total_heads)?),
                Argument::I32(idx(group)?),
                Argument::I32(idx(parts)?),
                Argument::I32(idx(dim)?),
                Argument::I32(idx(row_stride)?),
                Argument::I32(idx(row_offset)?),
            ],
        )
    }
}

#[derive(Clone, Copy)]
struct Bf16SplitPlan {
    decode: DecodePlan,
    parts: usize,
    lanes: usize,
    row_stride: usize,
    row_offset: usize,
    per_lane: bool,
    table_rows: usize,
    table_group: usize,
}

#[derive(Clone, Copy)]
struct Bf16Merge {
    total_heads: usize,
    group: usize,
    parts: usize,
    dim: usize,
    row_stride: usize,
    row_offset: usize,
}

impl Attention for FatbinAttention {
    fn append(&self, recording: &Recording<'_>, buffers: AppendBuffers<'_>) -> Result<()> {
        let kv_heads = buffers.cache.groups;
        let dim = buffers.cache.dim;
        if kv_heads == 0 || dim == 0 {
            return Err(Error::invalid("append kv geometry invalid"));
        }
        let _ = buffers.keys.require("append keys", kv_heads * dim)?;
        let _ = buffers.values.require("append values", kv_heads * dim)?;
        let (keys_arg, values_arg, fmt, capacity) = retain_kv(recording, buffers.cache)?;
        let block = capacity.clamp(1, POOLED_BLOCK_SIZE);
        recording.retain(buffers.keys);
        recording.retain(buffers.values);
        recording.retain(buffers.metadata);
        recording.retain(buffers.table);
        let entries = attention_entries(self.ordinal)?;
        let function = entries.function(for_format("attn_append", fmt)?)?;
        let blocks = u32_of((kv_heads * dim).div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                keys_arg,
                values_arg,
                Argument::buffer(buffers.keys),
                Argument::buffer(buffers.values),
                Argument::buffer(buffers.metadata),
                Argument::buffer(buffers.table),
                Argument::I32(idx(kv_heads)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(idx(dim)?),
                Argument::F32(buffers.cache.scales[0]),
                Argument::F32(buffers.cache.scales[1]),
                Argument::I32(idx(block)?),
                Argument::I32(fmt),
            ],
        )
    }

    fn append_bf16(&self, recording: &Recording<'_>, buffers: AppendBf16Buffers<'_>) -> Result<()> {
        let kv_heads = buffers.cache.groups;
        let dim = buffers.cache.dim;
        if kv_heads == 0 || dim == 0 {
            return Err(Error::invalid("append kv geometry invalid"));
        }
        let _ = buffers.keys.require("append keys", kv_heads * dim)?;
        let _ = buffers.values.require("append values", kv_heads * dim)?;
        let (keys_arg, values_arg, fmt, capacity) = retain_kv(recording, buffers.cache)?;
        let block = capacity.clamp(1, POOLED_BLOCK_SIZE);
        recording.retain(buffers.keys);
        recording.retain(buffers.values);
        recording.retain(buffers.metadata);
        recording.retain(buffers.table);
        let entries = attention_entries(self.ordinal)?;
        let function = entries.function(for_format("attn_append_bf16", fmt)?)?;
        let blocks = u32_of((kv_heads * dim).div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                keys_arg,
                values_arg,
                Argument::buffer(buffers.keys),
                Argument::buffer(buffers.values),
                Argument::buffer(buffers.metadata),
                Argument::buffer(buffers.table),
                Argument::I32(idx(kv_heads)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(idx(dim)?),
                Argument::F32(buffers.cache.scales[0]),
                Argument::F32(buffers.cache.scales[1]),
                Argument::I32(idx(block)?),
                Argument::I32(fmt),
            ],
        )
    }

    fn append_prefill(
        &self,
        recording: &Recording<'_>,
        plan: PrefillAppendPlan,
        buffers: AppendBuffers<'_>,
    ) -> Result<()> {
        let kv_heads = buffers.cache.groups;
        let dim = buffers.cache.dim;
        if plan.lanes == 0 || plan.block == 0 || kv_heads == 0 || dim == 0 {
            return Err(Error::invalid("append prefill plan invalid"));
        }
        let _ = buffers
            .keys
            .require("append prefill keys", plan.lanes * kv_heads * dim)?;
        let _ = buffers
            .values
            .require("append prefill values", plan.lanes * kv_heads * dim)?;
        let (keys_arg, values_arg, fmt, capacity) = retain_kv(recording, buffers.cache)?;
        recording.retain(buffers.keys);
        recording.retain(buffers.values);
        recording.retain(buffers.metadata);
        recording.retain(buffers.table);
        let entries = attention_entries(self.ordinal)?;
        let function = entries.function(for_format("attn_append_prefill", fmt)?)?;
        let blocks = u32_of((plan.lanes * kv_heads * dim).div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                keys_arg,
                values_arg,
                Argument::buffer(buffers.keys),
                Argument::buffer(buffers.values),
                Argument::buffer(buffers.metadata),
                Argument::buffer(buffers.table),
                Argument::I32(idx(plan.lanes)?),
                Argument::I32(idx(kv_heads)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(idx(dim)?),
                Argument::F32(buffers.cache.scales[0]),
                Argument::F32(buffers.cache.scales[1]),
                Argument::I32(idx(plan.block)?),
                Argument::I32(fmt),
            ],
        )
    }

    fn append_prefill_bf16(
        &self,
        recording: &Recording<'_>,
        plan: PrefillAppendPlan,
        buffers: AppendBf16Buffers<'_>,
    ) -> Result<()> {
        let kv_heads = buffers.cache.groups;
        let dim = buffers.cache.dim;
        if plan.lanes == 0 || plan.block == 0 || kv_heads == 0 || dim == 0 {
            return Err(Error::invalid("append bf16 prefill plan invalid"));
        }
        let _ = buffers
            .keys
            .require("append bf16 prefill keys", plan.lanes * kv_heads * dim)?;
        let _ = buffers
            .values
            .require("append bf16 prefill values", plan.lanes * kv_heads * dim)?;
        let (keys_arg, values_arg, fmt, capacity) = retain_kv(recording, buffers.cache)?;
        recording.retain(buffers.keys);
        recording.retain(buffers.values);
        recording.retain(buffers.metadata);
        recording.retain(buffers.table);
        let entries = attention_entries(self.ordinal)?;
        let function = entries.function(for_format("attn_append_prefill_bf16", fmt)?)?;
        let blocks = u32_of((plan.lanes * kv_heads * dim).div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                keys_arg,
                values_arg,
                Argument::buffer(buffers.keys),
                Argument::buffer(buffers.values),
                Argument::buffer(buffers.metadata),
                Argument::buffer(buffers.table),
                Argument::I32(idx(plan.lanes)?),
                Argument::I32(idx(kv_heads)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(idx(dim)?),
                Argument::F32(buffers.cache.scales[0]),
                Argument::F32(buffers.cache.scales[1]),
                Argument::I32(idx(plan.block)?),
                Argument::I32(fmt),
            ],
        )
    }

    fn append_lanes(
        &self,
        recording: &Recording<'_>,
        plan: LanesAppendPlan,
        buffers: AppendBuffers<'_>,
    ) -> Result<()> {
        let dim = buffers.cache.dim;
        if plan.kv_heads == 0
            || plan.lanes == 0
            || plan.table_rows == 0
            || plan.table_group == 0
            || dim == 0
            || !plan.lanes.is_multiple_of(plan.table_group)
            || plan.lanes / plan.table_group > plan.table_rows
            || !buffers.table.len().is_multiple_of(plan.table_rows)
            || buffers.cache.groups != plan.kv_heads * if plan.per_lane { plan.lanes } else { 1 }
        {
            return Err(Error::invalid("append lanes plan invalid"));
        }
        let table_cols = buffers.table.len() / plan.table_rows;
        let _ = buffers
            .keys
            .require("append lanes keys", plan.lanes * plan.kv_heads * dim)?;
        let _ = buffers
            .values
            .require("append lanes values", plan.lanes * plan.kv_heads * dim)?;
        let (keys_arg, values_arg, fmt, capacity) = retain_kv(recording, buffers.cache)?;
        let block = capacity.clamp(1, POOLED_BLOCK_SIZE);
        recording.retain(buffers.keys);
        recording.retain(buffers.values);
        recording.retain(buffers.metadata);
        recording.retain(buffers.table);
        let entries = attention_entries(self.ordinal)?;
        let function = entries.function(for_format("attn_append_lanes", fmt)?)?;
        let blocks = u32_of((plan.lanes * plan.kv_heads * dim).div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                keys_arg,
                values_arg,
                Argument::buffer(buffers.keys),
                Argument::buffer(buffers.values),
                Argument::buffer(buffers.metadata),
                Argument::buffer(buffers.table),
                Argument::I32(idx(plan.lanes)?),
                Argument::I32(idx(plan.kv_heads)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(idx(dim)?),
                Argument::F32(buffers.cache.scales[0]),
                Argument::F32(buffers.cache.scales[1]),
                Argument::I32(idx(block)?),
                Argument::I32(i32::from(plan.per_lane)),
                Argument::I32(idx(table_cols)?),
                Argument::I32(idx(plan.table_group)?),
                Argument::I32(fmt),
            ],
        )
    }

    fn append_lanes_bf16(
        &self,
        recording: &Recording<'_>,
        plan: LanesAppendPlan,
        buffers: AppendBf16Buffers<'_>,
    ) -> Result<()> {
        let dim = buffers.cache.dim;
        if plan.kv_heads == 0
            || plan.lanes == 0
            || plan.table_rows == 0
            || plan.table_group == 0
            || dim == 0
            || !plan.lanes.is_multiple_of(plan.table_group)
            || plan.lanes / plan.table_group > plan.table_rows
            || !buffers.table.len().is_multiple_of(plan.table_rows)
            || buffers.cache.groups != plan.kv_heads * if plan.per_lane { plan.lanes } else { 1 }
        {
            return Err(Error::invalid("append lanes plan invalid"));
        }
        let table_cols = buffers.table.len() / plan.table_rows;
        let _ = buffers
            .keys
            .require("append lanes keys", plan.lanes * plan.kv_heads * dim)?;
        let _ = buffers
            .values
            .require("append lanes values", plan.lanes * plan.kv_heads * dim)?;
        let (keys_arg, values_arg, fmt, capacity) = retain_kv(recording, buffers.cache)?;
        let block = capacity.clamp(1, POOLED_BLOCK_SIZE);
        recording.retain(buffers.keys);
        recording.retain(buffers.values);
        recording.retain(buffers.metadata);
        recording.retain(buffers.table);
        let entries = attention_entries(self.ordinal)?;
        let function = entries.function(for_format("attn_append_lanes_bf16", fmt)?)?;
        let blocks = u32_of((plan.lanes * plan.kv_heads * dim).div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                keys_arg,
                values_arg,
                Argument::buffer(buffers.keys),
                Argument::buffer(buffers.values),
                Argument::buffer(buffers.metadata),
                Argument::buffer(buffers.table),
                Argument::I32(idx(plan.lanes)?),
                Argument::I32(idx(plan.kv_heads)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(idx(dim)?),
                Argument::F32(buffers.cache.scales[0]),
                Argument::F32(buffers.cache.scales[1]),
                Argument::I32(idx(block)?),
                Argument::I32(i32::from(plan.per_lane)),
                Argument::I32(idx(table_cols)?),
                Argument::I32(idx(plan.table_group)?),
                Argument::I32(fmt),
            ],
        )
    }

    fn append_ragged(
        &self,
        recording: &Recording<'_>,
        plan: RaggedAppendPlan,
        buffers: RaggedAppendBuffers<'_>,
    ) -> Result<()> {
        let dim = buffers.cache.dim;
        let expected =
            validate_ragged_append(plan, buffers.cache, buffers.row_meta, buffers.table)?;
        let _ = buffers.keys.require("append ragged keys", expected)?;
        let _ = buffers.values.require("append ragged values", expected)?;
        let table_cols = buffers.table.len() / plan.table_rows;
        let (keys_arg, values_arg, fmt, capacity) = retain_kv(recording, buffers.cache)?;
        recording.retain(buffers.keys);
        recording.retain(buffers.values);
        recording.retain(buffers.row_meta);
        recording.retain(buffers.table);
        let entries = attention_entries(self.ordinal)?;
        let function = entries.function(for_format("attn_append_ragged", fmt)?)?;
        let blocks = u32_of(expected.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                keys_arg,
                values_arg,
                Argument::buffer(buffers.keys),
                Argument::buffer(buffers.values),
                Argument::buffer(buffers.row_meta),
                Argument::buffer(buffers.table),
                Argument::I32(idx(plan.rows)?),
                Argument::I32(idx(plan.kv_heads)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(idx(dim)?),
                Argument::F32(buffers.cache.scales[0]),
                Argument::F32(buffers.cache.scales[1]),
                Argument::I32(idx(plan.block)?),
                Argument::I32(idx(plan.table_rows)?),
                Argument::I32(idx(table_cols)?),
                Argument::I32(fmt),
            ],
        )
    }

    fn append_ragged_bf16(
        &self,
        recording: &Recording<'_>,
        plan: RaggedAppendPlan,
        buffers: RaggedAppendBf16Buffers<'_>,
    ) -> Result<()> {
        let dim = buffers.cache.dim;
        let expected =
            validate_ragged_append(plan, buffers.cache, buffers.row_meta, buffers.table)?;
        let _ = buffers.keys.require("append ragged keys", expected)?;
        let _ = buffers.values.require("append ragged values", expected)?;
        let table_cols = buffers.table.len() / plan.table_rows;
        let (keys_arg, values_arg, fmt, capacity) = retain_kv(recording, buffers.cache)?;
        recording.retain(buffers.keys);
        recording.retain(buffers.values);
        recording.retain(buffers.row_meta);
        recording.retain(buffers.table);
        let entries = attention_entries(self.ordinal)?;
        let function = entries.function(for_format("attn_append_ragged_bf16", fmt)?)?;
        let blocks = u32_of(expected.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                keys_arg,
                values_arg,
                Argument::buffer(buffers.keys),
                Argument::buffer(buffers.values),
                Argument::buffer(buffers.row_meta),
                Argument::buffer(buffers.table),
                Argument::I32(idx(plan.rows)?),
                Argument::I32(idx(plan.kv_heads)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(idx(dim)?),
                Argument::F32(buffers.cache.scales[0]),
                Argument::F32(buffers.cache.scales[1]),
                Argument::I32(idx(plan.block)?),
                Argument::I32(idx(plan.table_rows)?),
                Argument::I32(idx(table_cols)?),
                Argument::I32(fmt),
            ],
        )
    }

    fn dense(
        &self,
        recording: &Recording<'_>,
        plan: DensePlan,
        buffers: DenseBuffers<'_>,
    ) -> Result<()> {
        self.record_dense_inner(recording, plan, buffers)
    }

    fn dense_decode(
        &self,
        recording: &Recording<'_>,
        plan: DensePlan,
        buffers: DenseBuffers<'_>,
    ) -> Result<()> {
        self.record_dense_inner(recording, plan, buffers)
    }

    fn decode_bf16(
        &self,
        recording: &Recording<'_>,
        plan: DecodePlan,
        buffers: DecodeBf16Buffers<'_>,
    ) -> Result<()> {
        self.record_paged_decode_bf16(recording, plan, 1, false, buffers)
    }

    fn decode_prefill_bf16(
        &self,
        recording: &Recording<'_>,
        plan: PrefillDecodePlan,
        buffers: DecodeBf16Buffers<'_>,
    ) -> Result<()> {
        self.record_paged_decode_bf16(recording, plan.decode, plan.lanes, true, buffers)
    }

    fn decode(
        &self,
        recording: &Recording<'_>,
        plan: DecodePlan,
        buffers: DecodeBuffers<'_>,
    ) -> Result<()> {
        self.record_paged_decode(recording, plan, 1, false, buffers)
    }

    fn decode_prefill(
        &self,
        recording: &Recording<'_>,
        plan: PrefillDecodePlan,
        buffers: DecodeBuffers<'_>,
    ) -> Result<()> {
        self.record_paged_decode(recording, plan.decode, plan.lanes, true, buffers)
    }

    fn decode_prefill_tiled(
        &self,
        recording: &Recording<'_>,
        plan: PrefillDecodePlan,
        _query_tile: usize,
        buffers: DecodeBuffers<'_>,
    ) -> Result<()> {
        self.record_paged_decode(recording, plan.decode, plan.lanes, true, buffers)
    }

    fn decode_split_bf16(
        &self,
        recording: &Recording<'_>,
        plan: SplitDecodePlan,
        partials: Partials<'_>,
        buffers: DecodeBf16Buffers<'_>,
    ) -> Result<()> {
        let row_stride = plan.groups.map_or(1, |_| GROUPED_ROWS);
        self.record_split_partial_and_merge_bf16(
            recording,
            Bf16SplitPlan {
                decode: plan.decode,
                parts: plan.parts,
                lanes: 1,
                row_stride,
                row_offset: 0,
                per_lane: false,
                table_rows: 1,
                table_group: 1,
            },
            partials,
            buffers,
        )
    }

    fn stacks_lanes(
        &self,
        decode: &DecodePlan,
        table_group: usize,
        per_lane: bool,
        encoding: KvCacheEncoding,
    ) -> bool {
        stacks_lanes(decode, table_group, per_lane, encoding)
    }

    fn decode_tree(
        &self,
        recording: &Recording<'_>,
        plan: TreeDecodePlan,
        buffers: TreeDecodeBuffers<'_>,
    ) -> Result<()> {
        let rows = plan.slots * plan.nodes;
        let elems = rows * plan.decode.heads * plan.decode.dim;
        let _ = buffers.output.require("tree decode output", elems)?;
        let _ = buffers.query.require("tree decode query", elems)?;
        recording.retain(buffers.output);
        recording.retain(buffers.query);
        self.record_tree_decode(
            recording,
            "attn_tree_decode",
            plan,
            (
                Argument::buffer(buffers.output),
                Argument::buffer(buffers.query),
            ),
            buffers.cache,
            (
                buffers.table,
                buffers.prefix_lens,
                buffers.depths,
                buffers.ancestor_masks,
            ),
        )
    }

    fn decode_tree_bf16(
        &self,
        recording: &Recording<'_>,
        plan: TreeDecodePlan,
        buffers: TreeDecodeBf16Buffers<'_>,
    ) -> Result<()> {
        let rows = plan.slots * plan.nodes;
        let elems = rows * plan.decode.heads * plan.decode.dim;
        let _ = buffers.output.require("tree decode output", elems)?;
        let _ = buffers.query.require("tree decode query", elems)?;
        recording.retain(buffers.output);
        recording.retain(buffers.query);
        self.record_tree_decode(
            recording,
            "attn_tree_decode_bf16",
            plan,
            (
                Argument::buffer(buffers.output),
                Argument::buffer(buffers.query),
            ),
            buffers.cache,
            (
                buffers.table,
                buffers.prefix_lens,
                buffers.depths,
                buffers.ancestor_masks,
            ),
        )
    }

    fn compact_tree_kv(
        &self,
        recording: &Recording<'_>,
        plan: TreeKvCompactPlan,
        buffers: TreeKvCompactBuffers<'_>,
    ) -> Result<()> {
        if plan.slots == 0
            || plan.nodes == 0
            || plan.nodes > TREE_MAX_NODES
            || plan.kv_heads == 0
            || plan.dim == 0
            || plan.block == 0
            || plan.table_cols == 0
        {
            return Err(Error::invalid("tree KV compact geometry invalid"));
        }
        let cache = buffers.cache;
        if (cache.dim, cache.groups) != (plan.dim, plan.kv_heads) {
            return Err(Error::invalid("tree KV compact cache geometry mismatch"));
        }
        let row_bytes = tree_kv_row_bytes(cache.buffers.encoding(), plan.dim)?;
        let (keys, values, _, capacity) = retain_kv(recording, cache)?;
        let rows = plan.slots * plan.nodes;
        let _ = buffers
            .table
            .require("tree compact table", plan.slots * plan.table_cols)?;
        let _ = buffers
            .prefix_lens
            .require("tree compact prefix_lens", plan.slots)?;
        let _ = buffers
            .accepted_path
            .require("tree compact accepted_path", rows)?;
        let _ = buffers
            .accepted_len
            .require("tree compact accepted_len", plan.slots)?;
        recording.retain(buffers.table);
        recording.retain(buffers.prefix_lens);
        recording.retain(buffers.accepted_path);
        recording.retain(buffers.accepted_len);
        let entries = attention_entries(self.ordinal)?;
        let func = entries.function("attn_kv_compact_tree")?;
        record_3d(
            recording,
            func,
            (u32_of(plan.slots)?, u32_of(plan.kv_heads)?, 1),
            THREADS,
            false,
            vec![
                keys,
                values,
                Argument::buffer(buffers.table),
                Argument::buffer(buffers.prefix_lens),
                Argument::buffer(buffers.accepted_path),
                Argument::buffer(buffers.accepted_len),
                Argument::I32(idx(plan.slots)?),
                Argument::I32(idx(plan.nodes)?),
                Argument::I32(idx(plan.kv_heads)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(idx(row_bytes)?),
                Argument::I32(idx(plan.block)?),
                Argument::I32(idx(plan.table_cols)?),
            ],
        )
    }

    fn decode_lanes_bf16(
        &self,
        recording: &Recording<'_>,
        plan: LanesDecodePlan,
        partials: Partials<'_>,
        buffers: DecodeBf16Buffers<'_>,
    ) -> Result<()> {
        if plan.stacked {
            return self.record_stacked_lanes(recording, plan, partials, &StackedIo::Bf16(buffers));
        }
        self.record_split_partial_and_merge_bf16(
            recording,
            Bf16SplitPlan {
                decode: plan.decode,
                parts: plan.parts,
                lanes: plan.lanes,
                row_stride: GROUPED_ROWS,
                row_offset: 0,
                per_lane: plan.per_lane,
                table_rows: plan.table_rows,
                table_group: plan.table_group,
            },
            partials,
            buffers,
        )
    }

    fn decode_split(
        &self,
        recording: &Recording<'_>,
        plan: SplitDecodePlan,
        partials: Partials<'_>,
        buffers: DecodeBuffers<'_>,
    ) -> Result<()> {
        let row_stride = plan.groups.map_or(1, |_| GROUPED_ROWS);
        self.record_split_partial_and_merge(
            recording,
            plan.decode,
            partials,
            buffers,
            plan.parts,
            1,
            row_stride,
            0,
            false,
            1,
            1,
        )
    }

    fn decode_verify(
        &self,
        recording: &Recording<'_>,
        plan: SplitDecodePlan,
        partials: Partials<'_>,
        buffers: VerifyDecodeBuffers<'_>,
    ) -> Result<()> {
        let _ = plan
            .groups
            .ok_or_else(|| Error::invalid("grouped verification requires group count"))?;
        for lane in 0..VERIFY_LANES {
            self.record_split_partial_and_merge(
                recording,
                plan.decode,
                partials,
                DecodeBuffers {
                    output: buffers.outputs[lane],
                    query: buffers.queries[lane],
                    cache: buffers.cache,
                    metadata: buffers.metadata[lane],
                    table: buffers.table,
                },
                plan.parts,
                1,
                STACKED_ROWS,
                lane * STACKED_LANE_ROWS,
                false,
                1,
                1,
            )?;
        }
        Ok(())
    }

    fn decode_lanes(
        &self,
        recording: &Recording<'_>,
        plan: LanesDecodePlan,
        partials: Partials<'_>,
        buffers: DecodeBuffers<'_>,
    ) -> Result<()> {
        if plan.stacked {
            return self.record_stacked_lanes(recording, plan, partials, &StackedIo::F32(buffers));
        }
        self.record_split_partial_and_merge(
            recording,
            plan.decode,
            partials,
            buffers,
            plan.parts,
            plan.lanes,
            GROUPED_ROWS,
            0,
            plan.per_lane,
            plan.table_rows,
            plan.table_group,
        )
    }

    fn decode_verify_bf16(
        &self,
        recording: &Recording<'_>,
        plan: SplitDecodePlan,
        partials: Partials<'_>,
        buffers: VerifyDecodeBf16Buffers<'_>,
    ) -> Result<()> {
        let _ = plan
            .groups
            .ok_or_else(|| Error::invalid("grouped BF16 verification requires group count"))?;
        for lane in 0..VERIFY_LANES {
            self.record_split_partial_and_merge_bf16(
                recording,
                Bf16SplitPlan {
                    decode: plan.decode,
                    parts: plan.parts,
                    lanes: 1,
                    row_stride: STACKED_ROWS,
                    row_offset: lane * STACKED_LANE_ROWS,
                    per_lane: false,
                    table_rows: 1,
                    table_group: 1,
                },
                partials,
                DecodeBf16Buffers {
                    output: buffers.outputs[lane],
                    query: buffers.queries[lane],
                    cache: buffers.cache,
                    metadata: buffers.metadata[lane],
                    table: buffers.table,
                },
            )?;
        }
        Ok(())
    }

    fn append_pooled(
        &self,
        recording: &Recording<'_>,
        plan: PooledPlan,
        buffers: PooledAppendBuffers<'_>,
    ) -> Result<()> {
        if plan.dim == 0
            || plan.kv_heads == 0
            || plan.columns == 0
            || plan.batch == 0
            || !buffers.control.len().is_multiple_of(plan.columns)
        {
            return Err(Error::invalid("pooled append plan invalid"));
        }
        let pages = PooledPages::of(buffers.kv, plan.kv_heads, plan.dim)?;
        let lanes = plan.batch * VERIFY_LANES;
        let first_lane = plan.first * VERIFY_LANES;
        let control_rows = buffers.control.len() / plan.columns;
        let physical = pages.physical;
        let meta_frag = buffers
            .metadata
            .slice(first_lane * plan.fields..(first_lane + lanes) * plan.fields)?;
        let row_range =
            first_lane * plan.kv_heads * plan.dim..(first_lane + lanes) * plan.kv_heads * plan.dim;
        let key_rows = buffers.key_rows.slice(row_range.clone())?;
        let value_rows = buffers.value_rows.slice(row_range)?;

        recording.retain(buffers.control);
        for tbl in buffers.tables {
            recording.retain(tbl);
        }
        recording.retain(buffers.header);
        recording.retain(meta_frag);
        pages.retain(recording);
        recording.retain(key_rows);
        recording.retain(value_rows);

        let entries = attention_entries(self.ordinal)?;
        let pack_fn = entries.function("attn_pack_control")?;
        record_3d(
            recording,
            pack_fn,
            (u32_of(control_rows)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(buffers.control),
                Argument::buffer(buffers.tables[0]),
                Argument::buffer(buffers.tables[1]),
                Argument::buffer(buffers.tables[2]),
                Argument::buffer(buffers.tables[3]),
                Argument::buffer(buffers.header),
                Argument::buffer(meta_frag),
                Argument::I32(idx(control_rows)?),
                Argument::I32(idx(plan.columns)?),
                Argument::I32(idx(buffers.tables[0].len())?),
                Argument::I32(idx(buffers.tables[1].len())?),
                Argument::I32(idx(buffers.tables[2].len())?),
                Argument::I32(idx(buffers.tables[3].len())?),
                Argument::I32(idx(buffers.header.len())?),
                Argument::I32(idx(meta_frag.len())?),
            ],
        )?;

        let append_fn = entries.function(for_format("attn_append_pooled", pages.fmt)?)?;
        let blocks = u32_of((lanes * plan.kv_heads * plan.dim).div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            append_fn,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                pages.keys,
                pages.values,
                Argument::buffer(key_rows),
                Argument::buffer(value_rows),
                Argument::buffer(buffers.control),
                Argument::I32(idx(plan.columns)?),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(plan.kv_heads)?),
                Argument::I32(idx(physical)?),
                Argument::I32(idx(plan.dim)?),
                Argument::I32(idx(plan.fields)?),
            ],
        )
    }

    fn decode_pooled(
        &self,
        recording: &Recording<'_>,
        plan: PooledPlan,
        buffers: PooledDecodeBuffers<'_>,
    ) -> Result<()> {
        if plan.dim == 0
            || plan.dim > MAX_DIM
            || plan.heads == 0
            || plan.kv_heads == 0
            || !plan.heads.is_multiple_of(plan.kv_heads)
            || plan.parts == 0
            || plan.columns == 0
            || plan.batch == 0
        {
            return Err(Error::invalid("pooled decode plan invalid"));
        }
        let pages = PooledPages::of(buffers.kv, plan.kv_heads, plan.dim)?;
        let physical = pages.physical;
        let lanes = plan.batch * VERIFY_LANES;
        let first_row = plan.first * VERIFY_LANES * plan.heads * plan.dim;
        let queries = buffers
            .queries
            .slice(first_row..first_row + lanes * plan.heads * plan.dim)?;
        let partial_blocks = plan.full_batch * plan.kv_heads * plan.parts * STACKED_ROWS;
        let _ = buffers
            .partials
            .numerator
            .require("pooled numerator", partial_blocks * plan.dim)?;
        let _ = buffers
            .partials
            .maxima
            .require("pooled maxima", partial_blocks)?;
        let _ = buffers
            .partials
            .sums
            .require("pooled sums", partial_blocks)?;

        for buf in [
            buffers.partials.numerator,
            buffers.partials.maxima,
            buffers.partials.sums,
            buffers.output,
            queries,
        ] {
            recording.retain(buf);
        }
        pages.retain(recording);
        recording.retain(buffers.control);

        let group = plan.heads / plan.kv_heads;
        let (grid_x, threads) = if group <= MAX_CTA_WARPS {
            (
                u32_of(plan.batch * plan.kv_heads)?,
                u32_of(group)? * WARP_THREADS,
            )
        } else {
            (u32_of(lanes * plan.heads)?, WARP_THREADS)
        };
        let entries = attention_entries(self.ordinal)?;
        let partial_fn = entries.function(for_format("attn_pooled_partial", pages.fmt)?)?;
        record_3d(
            recording,
            partial_fn,
            (grid_x, u32_of(plan.parts)?, 1),
            threads,
            false,
            vec![
                Argument::buffer(buffers.partials.numerator),
                Argument::buffer(buffers.partials.maxima),
                Argument::buffer(buffers.partials.sums),
                Argument::buffer(queries),
                pages.keys,
                pages.values,
                Argument::buffer(buffers.control),
                Argument::I32(idx(plan.columns)?),
                Argument::I32(idx(plan.batch)?),
                Argument::I32(idx(plan.heads)?),
                Argument::I32(idx(plan.kv_heads)?),
                Argument::I32(idx(physical)?),
                Argument::I32(idx(plan.dim)?),
                Argument::I32(idx(plan.parts)?),
                Argument::I32(idx(plan.fields)?),
            ],
        )?;

        Self::record_pooled_merge(recording, &entries, plan, lanes, &buffers)
    }
}

/// Whether the one-row split kernels take `decode`. They resolve a page once per unit of 16
/// (`dim == 128`) or 8 rows, so a block must hold whole units.
const fn fast_split(decode: DecodePlan, lanes: usize) -> bool {
    let group = decode.heads / decode.kv_heads;
    lanes == 1
        && (group == 1 || group == 2 || group == FAST_SPLIT_MAX_GROUP)
        && (decode.dim == FAST_SPLIT_DIM_128 || decode.dim == FAST_SPLIT_DIM_256)
        && decode.block.is_multiple_of(FAST_SPLIT_UNIT)
}

pub(super) fn split_partial_launch(
    decode: DecodePlan,
    lanes: usize,
    per_lane: bool,
    table_group: usize,
) -> Result<(&'static str, u32, u32)> {
    let DecodePlan {
        heads,
        kv_heads,
        dim,
        ..
    } = decode;
    if fast_split(decode, lanes) {
        let entry = if dim == FAST_SPLIT_DIM_128 {
            "attn_split_partial_fast_d128"
        } else {
            "attn_split_partial_fast_d256"
        };
        return Ok((entry, u32_of(kv_heads)?, FAST_SPLIT_THREADS));
    }
    let (grid_x, threads) =
        split_partial_launch_geometry(heads, kv_heads, lanes, per_lane, table_group)?;
    Ok(("attn_split_partial", grid_x, threads))
}

pub(super) fn split_partial_launch_bf16(
    decode: DecodePlan,
    lanes: usize,
    per_lane: bool,
    table_group: usize,
) -> Result<(&'static str, u32, u32)> {
    let DecodePlan {
        heads,
        kv_heads,
        dim,
        ..
    } = decode;
    if fast_split(decode, lanes) {
        let entry = if dim == FAST_SPLIT_DIM_128 {
            "attn_split_partial_fast_d128_bf16"
        } else {
            "attn_split_partial_fast_d256_bf16"
        };
        return Ok((entry, u32_of(kv_heads)?, FAST_SPLIT_THREADS));
    }
    let (grid_x, threads) =
        split_partial_launch_geometry(heads, kv_heads, lanes, per_lane, table_group)?;
    Ok(("attn_split_partial_bf16", grid_x, threads))
}

pub(super) fn split_partial_launch_geometry(
    heads: usize,
    kv_heads: usize,
    lanes: usize,
    per_lane: bool,
    table_group: usize,
) -> Result<(u32, u32)> {
    let group = heads / kv_heads;
    if group <= MAX_CTA_WARPS {
        let max_lanes = MAX_SPLIT_CTA_WARPS / group;
        let lanes_per_cta = if !per_lane && table_group > 1 {
            (1..=max_lanes)
                .rev()
                .find(|&count| table_group.is_multiple_of(count) && lanes.is_multiple_of(count))
                .unwrap_or(1)
        } else {
            1
        };
        return Ok((
            u32_of((lanes / lanes_per_cta) * kv_heads)?,
            u32_of(lanes_per_cta * group)? * WARP_THREADS,
        ));
    }
    Ok((u32_of(lanes * heads)?, WARP_THREADS))
}

fn tree_kv_row_bytes(encoding: KvCacheEncoding, dim: usize) -> Result<usize> {
    match encoding {
        KvCacheEncoding::F32 => dim
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| Error::invalid("tree KV row bytes overflow")),
        KvCacheEncoding::F16 | KvCacheEncoding::Bf16 => dim
            .checked_mul(size_of::<u16>())
            .ok_or_else(|| Error::invalid("tree KV row bytes overflow")),
        KvCacheEncoding::Fp8E4m3 => Ok(dim),
        KvCacheEncoding::NvFp4 => {
            if !dim.is_multiple_of(NVFP4_BLOCK_ELEMENTS) {
                return Err(Error::invalid("NVFP4 tree KV dim must be a multiple of 16"));
            }
            Ok(dim / 2 + dim / NVFP4_BLOCK_ELEMENTS)
        }
    }
}

impl FatbinAttention {
    fn record_tree_decode(
        &self,
        recording: &Recording<'_>,
        entry: &'static str,
        plan: TreeDecodePlan,
        (output, query): (Argument, Argument),
        cache: KvCache<'_>,
        (table, prefix_lens, depths, ancestor_masks): (
            Buffer<'_, i32>,
            Buffer<'_, i32>,
            Buffer<'_, i32>,
            Buffer<'_, i32>,
        ),
    ) -> Result<()> {
        let d = plan.decode;
        if plan.slots == 0
            || plan.nodes == 0
            || plan.nodes > TREE_MAX_NODES
            || d.heads == 0
            || d.kv_heads == 0
            || !d.heads.is_multiple_of(d.kv_heads)
            || d.dim == 0
            || d.dim > MAX_DIM
            || d.block == 0
            || plan.table_cols == 0
            || (cache.dim, cache.groups) != (d.dim, d.kv_heads)
        {
            return Err(Error::invalid("tree decode geometry invalid"));
        }
        let rows = plan.slots * plan.nodes;
        let _ = table.require("tree decode table", plan.slots * plan.table_cols)?;
        let _ = prefix_lens.require("tree decode prefix_lens", plan.slots)?;
        let _ = depths.require("tree decode depths", rows)?;
        let _ = ancestor_masks.require("tree decode ancestor_masks", rows)?;
        let (keys, values, fmt, capacity) = retain_kv(recording, cache)?;
        recording.retain(table);
        recording.retain(prefix_lens);
        recording.retain(depths);
        recording.retain(ancestor_masks);
        let entries = attention_entries(self.ordinal)?;
        let func = entries.function(for_format(entry, fmt)?)?;
        let group = d.heads / d.kv_heads;
        let q_blocks = (plan.nodes * group).div_ceil(TREE_ATTN_WARPS);
        record_3d(
            recording,
            func,
            (u32_of(plan.slots * d.kv_heads)?, u32_of(q_blocks)?, 1),
            TREE_ATTN_THREADS,
            false,
            vec![
                output,
                query,
                keys,
                values,
                Argument::buffer(table),
                Argument::buffer(prefix_lens),
                Argument::buffer(depths),
                Argument::buffer(ancestor_masks),
                Argument::I32(idx(plan.slots)?),
                Argument::I32(idx(plan.nodes)?),
                Argument::I32(idx(d.heads)?),
                Argument::I32(idx(d.kv_heads)?),
                Argument::I32(idx(d.dim)?),
                Argument::I32(idx(capacity)?),
                Argument::I32(d.window),
                Argument::F32(cache.scales[0]),
                Argument::F32(cache.scales[1]),
                Argument::I32(idx(d.block)?),
                Argument::I32(idx(plan.table_cols)?),
                Argument::I32(fmt),
            ],
        )
    }

    fn record_pooled_merge(
        recording: &Recording<'_>,
        entries: &CoreEntries,
        plan: PooledPlan,
        lanes: usize,
        buffers: &PooledDecodeBuffers<'_>,
    ) -> Result<()> {
        let merge_fn = entries.function("attn_pooled_merge")?;
        let merge_threads = if plan.dim >= FAST_SPLIT_DIM_128 {
            FAST_SPLIT_THREADS
        } else {
            WARP_THREADS
        };
        record_3d(
            recording,
            merge_fn,
            (u32_of(lanes * plan.heads)?, 1, 1),
            merge_threads,
            false,
            vec![
                Argument::buffer(buffers.output),
                Argument::buffer(buffers.partials.numerator),
                Argument::buffer(buffers.partials.maxima),
                Argument::buffer(buffers.partials.sums),
                Argument::I32(idx(plan.first)?),
                Argument::I32(idx(plan.batch)?),
                Argument::I32(idx(plan.heads)?),
                Argument::I32(idx(plan.kv_heads)?),
                Argument::I32(idx(plan.parts)?),
                Argument::I32(idx(plan.dim)?),
            ],
        )
    }
}
