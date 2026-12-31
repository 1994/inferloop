//! Typed dispatch selection policies for Metal compute pipelines.
use crate::constants::{
    ATTENTION_BLOCK_DIMS, ATTENTION_BLOCK_PAGE_STEP, ATTENTION_GQA_MAX, ATTENTION_GQA_MAX_HEAD_DIM,
    ATTENTION_GQA_WIDE_MAX_HEAD_DIM, ATTENTION_HEAD_LINES, ATTENTION_LANE_DIMS,
    ATTENTION_SIMDGROUPS, ATTENTION_VECTOR_WIDTH, DELTA_BLOCK_COLUMNS, DELTA_BLOCK_KEY_STEP,
    DELTA_BLOCK_THREADS, DELTA_BLOCK_VALUE_STEP, DELTA_MAX_KEY_DIM, DELTA_TILE_ELEMS,
    DELTA_TILE_V_NARROW, DELTA_TILE_V_WIDE, SIMD_LANES,
};
use crate::device::Pipeline;
use infer_core::{Error, Result};
use infer_kernel_api::abi::{AttentionArgs, DeltaArgs, RopeArgs};

/// Selected Metal attention kernel route for a causal attention node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionRoute {
    /// Grouped-query vectorized decode sharing KV loads across up to `ATTENTION_GQA_MAX` heads (`head_dim <= 128`).
    GqaVector { groups: u32, threads: u64 },
    /// Wide grouped-query vectorized decode (`128 < head_dim <= 256`).
    GqaVectorWide { groups: u32, threads: u64 },
    /// Every query head of a KV head at once on the matrix units, for compiled head widths.
    Heads { groups: u32, threads: u64 },
    /// General per-(row, `query_head`) attention covering large head widths and relative bias.
    PerRow { groups: u32, threads: u64 },
}

impl AttentionRoute {
    /// Select the decode/tail attention launch geometry for `args`. `hosts_lines` says whether the
    /// device runs the shared-heads pipeline of this head width at its full thread count, which it
    /// needs.
    /// # Errors
    /// Rejects `head_dim` above `ATTENTION_MAX_HEAD_DIM` or zero/indivisible KV head counts.
    pub fn select(args: &AttentionArgs, hosts_lines: bool) -> Result<Self> {
        if u64::from(args.head_dim) > ATTENTION_LANE_DIMS * SIMD_LANES {
            return Err(Error::unsupported("Metal attention head_dim above 256"));
        }
        let threads = ATTENTION_SIMDGROUPS * SIMD_LANES;
        let gqa_cap = u32::try_from(ATTENTION_GQA_MAX)
            .map_err(|_| Error::invalid("attention GQA cap overflow"))?;
        let gqa_max_dim = u32::try_from(ATTENTION_GQA_MAX_HEAD_DIM)
            .map_err(|_| Error::invalid("attention GQA head_dim cap overflow"))?;
        let gqa_wide_max_dim = u32::try_from(ATTENTION_GQA_WIDE_MAX_HEAD_DIM)
            .map_err(|_| Error::invalid("attention wide GQA head_dim cap overflow"))?;
        if args.rank == 0
            && args.head_dim <= gqa_wide_max_dim
            && args.head_dim.is_multiple_of(ATTENTION_VECTOR_WIDTH)
            && args.kv_heads > 0
            && args.query_heads > args.kv_heads
            && args.query_heads.is_multiple_of(args.kv_heads)
        {
            let q_per_kv = args.query_heads / args.kv_heads;
            if hosts_lines
                && args.query_heads >= ATTENTION_HEAD_LINES
                && ATTENTION_BLOCK_DIMS.contains(&args.head_dim)
                && args.page_tokens.is_multiple_of(ATTENTION_BLOCK_PAGE_STEP)
            {
                return Ok(Self::Heads {
                    groups: args.kv_heads * q_per_kv.div_ceil(ATTENTION_HEAD_LINES),
                    threads: u64::from(args.head_dim),
                });
            }
            let groups = args
                .kv_heads
                .checked_mul(q_per_kv.div_ceil(gqa_cap))
                .ok_or_else(|| Error::invalid("Metal attention GQA group count overflow"))?;
            return Ok(if args.head_dim <= gqa_max_dim {
                Self::GqaVector { groups, threads }
            } else {
                Self::GqaVectorWide { groups, threads }
            });
        }
        Ok(Self::PerRow {
            groups: args.query_heads,
            threads,
        })
    }

    /// Clamp a SIMD-group-cooperative threadgroup width to the pipeline's hardware maximum,
    /// rounding down to whole SIMD groups so online softmax reductions stay warp-aligned.
    ///
    /// # Errors
    /// Returns [`Error::unsupported`] when the pipeline cannot even host a single SIMD group.
    pub fn clamp_threads(desired: u64, pipeline_max: u64) -> Result<u64> {
        let clamped = (desired.min(pipeline_max) / SIMD_LANES) * SIMD_LANES;
        if clamped == 0 {
            return Err(Error::unsupported(
                "Metal threadgroup exceeds the pipeline's thread limit",
            ));
        }
        Ok(clamped)
    }
}

/// Launch geometry for SRAM-tiled GDN delta-rule state execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaLaunch {
    pub groups: u32,
    pub threads: u64,
}

impl DeltaLaunch {
    /// Select `(groups, threads)` tiling across `(value_heads, ceil(value_dim / tile_v))`.
    /// # Errors
    /// Rejects `key_dim > DELTA_MAX_KEY_DIM` or overflowing group counts.
    pub fn select(args: &DeltaArgs) -> Result<Self> {
        if u64::from(args.key_dim) > DELTA_MAX_KEY_DIM {
            return Err(Error::unsupported("Metal delta-rule key_dim above 256"));
        }
        let tile_limit = DELTA_TILE_ELEMS / DELTA_TILE_V_WIDE;
        let tile_v = u32::try_from(if u64::from(args.key_dim) <= tile_limit {
            DELTA_TILE_V_WIDE
        } else {
            DELTA_TILE_V_NARROW
        })
        .map_err(|_| Error::invalid("delta tile width overflow"))?;
        let v_tiles = args.value_dim.max(1).div_ceil(tile_v);
        let groups = args
            .value_heads
            .checked_mul(v_tiles)
            .ok_or_else(|| Error::invalid("Metal delta group count overflow"))?;
        Ok(Self {
            groups,
            threads: SIMD_LANES,
        })
    }
}

impl DeltaLaunch {
    /// The blocked prompt kernel and the launch it shares with the row-by-row
    /// [`Pipeline::DeltaStep`], for shapes they load as whole tiles.
    pub fn blocked(args: &DeltaArgs) -> Option<(Pipeline, Self)> {
        let tiled = args.key_dim.is_multiple_of(DELTA_BLOCK_KEY_STEP)
            && args.value_dim.is_multiple_of(DELTA_BLOCK_VALUE_STEP)
            && args.key_dim > 0
            && args.value_dim > 0
            && u64::from(args.key_dim) <= DELTA_MAX_KEY_DIM;
        let columns = u32::try_from(DELTA_BLOCK_COLUMNS).ok()?;
        let groups = args
            .value_heads
            .checked_mul(args.value_dim.div_ceil(columns))?;
        let pipeline = if args.key_dim <= columns {
            Pipeline::DeltaBlock
        } else {
            Pipeline::DeltaBlockWide
        };
        tiled.then_some((
            pipeline,
            Self {
                groups,
                threads: DELTA_BLOCK_THREADS,
            },
        ))
    }
}

/// Pair-wise launch count for rotary position embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RopeLaunch {
    pub items: u32,
}

impl RopeLaunch {
    /// Compute per-row pair work-items covering all heads (`ceil(head_dim / 2) * heads`).
    /// # Errors
    /// Rejects zero `head_dim` or overflowing item counts.
    pub fn select(args: &RopeArgs) -> Result<Self> {
        if args.head_dim == 0 || !args.width.is_multiple_of(args.head_dim) {
            return Err(Error::invalid("Metal rope head geometry mismatch"));
        }
        let pairs_per_head = args.head_dim.div_ceil(2);
        let heads = args.width / args.head_dim;
        let items = heads
            .checked_mul(pairs_per_head)
            .ok_or_else(|| Error::invalid("Metal rope work-item overflow"))?;
        Ok(Self { items })
    }
}
