//! Admission quote of a slot pool: its slots' state, and the storage of every graph width.
use super::{Rung, SlotPool, SlotStates, pool_rungs, pool_widths};
use crate::constants::{F32_BYTES, KV_BLOCK_TOKENS, MAX_POOL_SLOTS};
use crate::device::DeviceProfile;
use crate::launch::ragged_batch::RAGGED_BUCKETS;
use crate::resident::extent::{bytes_of, elements, total};
use crate::resident::planning::state_recipe::recurrent_state_bytes;
use crate::resident::ragged_program::{
    MAX_LOGITS_READBACK_BYTES, RaggedAttentionInfo, RaggedConfig, RaggedProgram,
    check_eligible_for_profile,
};
use crate::resident::readout::sample_readout::SampleReadout;
use crate::resident::readout::token_readout::TokenReadout;
use crate::resident::states::{paged_bytes, sparse_pool_bytes};
use crate::resident::{
    ActivationArena, ProgramWeights, attention_decode, fusion_batch, nvfp4_gemm,
};
use infer_core::{Error, Result};
use infer_ir::{DataflowGraph, StateRecipe};

/// Conservative control words per pooled lane, covering metadata and token readout.
const POOLED_CONTROL_WORDS: usize = 16;
/// Fewest slots a unified ragged step co-schedules (`executor::ragged::MIN_RAGGED_TASKS`).
const MIN_RAGGED_SLOTS: usize = 2;
/// Default descriptor page headroom per slot when KV staging does not scale with page count.
const DEFAULT_RAGGED_KV_PAGES_PER_SLOT: usize = 128;

/// A pooled graph's storage by item, so capacity work can name its largest one.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct PoolStorage {
    /// Recurrent state of every slot.
    pub recurrent: u64,
    /// Attention KV at the funded token count.
    pub kv: u64,
    /// Activation arena of the widest graph.
    pub arena: u64,
    /// Snapshots verification rolls back to.
    pub rollback: u64,
    /// Attention split workspaces.
    pub attention: u64,
    /// Arenas and buffers of the narrower captured widths.
    pub narrow: u64,
    /// Unified multi-bucket ragged batch program captured over this pool's shared state.
    pub ragged: u64,
    /// Parameters, projection and quantization workspaces, controls and readout.
    pub other: u64,
}

impl PoolStorage {
    /// # Errors
    /// Rejects arithmetic overflow.
    pub fn total(&self) -> Result<u64> {
        total(
            [
                self.recurrent,
                self.kv,
                self.arena,
                self.rollback,
                self.attention,
                self.narrow,
                self.ragged,
                self.other,
            ]
            .map(Ok),
        )
    }
}

impl SlotPool {
    /// Storage of a pool of `width` slots of `capacity` positions over `kv_tokens` shared ones,
    /// whose graphs run `verify` rows per slot, and `tree` rows per slot when the target drafts for
    /// itself. `recipe` holds one sequence's fixed states. When `ragged` is `Some((vocabulary,
    /// prompt_width))`, also prices the unified ragged batch program when the pool and graph are
    /// eligible for ragged capture.
    /// # Errors
    /// Rejects invalid graphs and arithmetic overflow.
    pub(crate) fn required_bytes(
        recipe: &StateRecipe,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (width, capacity, kv_tokens): (usize, usize, usize),
        (verify, tree): (usize, Option<usize>),
        (hidden, ragged): (usize, Option<(usize, usize)>),
        profile: &DeviceProfile,
    ) -> Result<PoolStorage> {
        let lanes = elements(&[width, verify])?;
        let narrow = pool_rungs(graph, width, verify);
        let table = elements(&[width, capacity.div_ceil(KV_BLOCK_TOKENS)])?;
        let widths = pool_widths(lanes, &narrow, tree.map(|rows| (width, rows)));
        let widest = lanes.max(elements(&[width, tree.unwrap_or(0)])?);
        let other = total([
            nvfp4_gemm::required_bytes(graph, weights, &widths, lanes),
            Ok(
                attention_decode::cell_scratch(graph, weights, &profile.architecture, 0)?
                    .fixed_bytes,
            ),
            Self::lane_input_bytes(weights, hidden, widest),
            bytes_of::<i32>([table]),
            Self::graph_bytes(
                graph,
                weights,
                (
                    Rung {
                        slots: width,
                        lanes: verify,
                    },
                    verify,
                ),
                profile,
            ),
        ])?;
        let ragged_bytes = match ragged {
            Some((vocabulary, prompt_width)) => Self::ragged_bytes(
                graph,
                weights,
                (width, capacity, kv_tokens),
                (verify, tree),
                (hidden, vocabulary, prompt_width),
                profile,
            )?,
            None => 0,
        };
        Ok(PoolStorage {
            recurrent: recurrent_state_bytes(recipe, 0)?
                .checked_mul(width as u64)
                .ok_or_else(|| Error::invalid("pooled state byte overflow"))?,
            kv: Self::kv_bytes(graph, weights, (width, capacity, kv_tokens))?,
            arena: Self::arena_bytes(graph, weights, lanes)?,
            rollback: Self::rollback_bytes(graph, weights, width, verify)?,
            attention: Self::attention_bytes(graph, weights, (width, verify, capacity), profile)?,
            // Narrow graphs alias pool state and share its quantization buffers.
            narrow: total(narrow.into_iter().map(|rung| {
                total([
                    Self::arena_bytes(graph, weights, elements(&[rung.slots, rung.lanes])?),
                    Self::narrow_rollback_bytes(graph, weights, rung, verify),
                    Self::graph_bytes(graph, weights, (rung, verify), profile),
                ])
            }))?,
            ragged: ragged_bytes,
            other,
        })
    }

    /// KV token counts where a pool's ragged descriptor or NVFP4 staging slope changes, clamped
    /// to `maximum_kv_tokens` and rounded to whole KV blocks so piecewise-affine KV funding stays
    /// exact on every segment.
    #[must_use]
    pub(crate) fn ragged_kv_knees(width: usize, maximum_kv_tokens: usize) -> [usize; 2] {
        let round =
            |tokens: usize| tokens.min(maximum_kv_tokens) / KV_BLOCK_TOKENS * KV_BLOCK_TOKENS;
        let min_pool_tokens = width.saturating_mul(KV_BLOCK_TOKENS);
        let default_pages_tokens = width
            .saturating_mul(DEFAULT_RAGGED_KV_PAGES_PER_SLOT)
            .saturating_mul(KV_BLOCK_TOKENS);
        [round(min_pool_tokens), round(default_pages_tokens)]
    }

    /// Device bytes of the unified multi-bucket [`RaggedProgram`] captured over this pool when
    /// eligible, or zero when the pool, graph, KV encoding, or prompt width cannot use ragged.
    ///
    /// Delegates eligibility and byte sizing directly to [`check_eligible_for_profile`] and
    /// [`RaggedProgram::required_bytes`] so admission and capture share one quote.
    fn ragged_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (width, capacity, kv_tokens): (usize, usize, usize),
        (verify, tree): (usize, Option<usize>),
        (hidden, vocabulary, prompt_width): (usize, usize, usize),
        profile: &DeviceProfile,
    ) -> Result<u64> {
        if width < MIN_RAGGED_SLOTS
            || verify >= 2
            || tree.is_some()
            || weights.kv_scales.is_empty()
            || hidden == 0
            || vocabulary == 0
            || u32::try_from(vocabulary).is_err()
            || capacity == 0
            || !capacity.is_multiple_of(KV_BLOCK_TOKENS)
        {
            return Ok(0);
        }
        let Ok(attn) = check_eligible_for_profile(profile, graph, weights) else {
            return Ok(0);
        };
        let Some(config) =
            ragged_config((width, kv_tokens), (hidden, vocabulary, prompt_width), attn)
        else {
            return Ok(0);
        };
        RaggedProgram::required_bytes(graph, weights, &config, attn)
    }

    /// Pages shared by the slots, and what each slot keeps for its whole capacity: every
    /// position of a pool without scaled KV, and F32 KV in any pool.
    fn kv_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (width, capacity, kv_tokens): (usize, usize, usize),
    ) -> Result<u64> {
        let whole = elements(&[width, capacity])?;
        total([
            paged_bytes(graph, weights, kv_tokens),
            SlotStates::plain_kv_bytes(graph, weights, whole),
            if weights.kv_scales.is_empty() {
                // Each slot rounds its own capacity up to whole pages.
                sparse_pool_bytes(
                    graph,
                    elements(&[width, capacity.next_multiple_of(KV_BLOCK_TOKENS)])?,
                )
            } else {
                Ok(0)
            },
        ])
    }

    fn arena_bytes(graph: &DataflowGraph, weights: &ProgramWeights, lanes: usize) -> Result<u64> {
        let dtype = weights.activation_dtype;
        bytes_of::<u8>([
            ActivationArena::required_bytes_for(graph, lanes, dtype)?,
            ActivationArena::required_bridge_bytes(graph, weights, dtype, lanes)?,
        ])
    }

    /// What each captured rung of a `verify`-wide pool owns beside its arena and rollback: parameters, library GEMM
    /// storage, draft fusion rows, readouts, and scalar and per-lane control words.
    fn graph_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (rung, verify): (Rung, usize),
        profile: &DeviceProfile,
    ) -> Result<u64> {
        let lanes = elements(&[rung.slots, rung.lanes])?;
        total([
            Self::parameter_bytes(graph, verify),
            Ok(Self::vendor_bytes(graph, weights, rung.slots, rung.lanes)),
            Ok(fusion_batch::required_bytes(weights, lanes, profile)),
            TokenReadout::required_bytes(graph, weights, lanes),
            SampleReadout::required_bytes(lanes),
            bytes_of::<i32>([elements(&[1 + lanes, POOLED_CONTROL_WORDS])?]),
        ])
    }
}

fn ragged_config(
    (width, kv_tokens): (usize, usize),
    (hidden, vocabulary, prompt_width): (usize, usize, usize),
    attn: RaggedAttentionInfo,
) -> Option<RaggedConfig> {
    let buckets: Vec<usize> = RAGGED_BUCKETS
        .iter()
        .copied()
        .filter(|&bucket| bucket <= prompt_width)
        .collect();
    let &largest = buckets.last()?;
    let max_segments = width.min(MAX_POOL_SLOTS);
    let max_readouts_cap =
        (MAX_LOGITS_READBACK_BYTES / vocabulary.saturating_mul(F32_BYTES).max(1)).max(1);
    let max_readouts = max_segments.min(largest).min(max_readouts_cap).max(1);
    let pool_pages = kv_tokens.div_ceil(KV_BLOCK_TOKENS).max(width).max(1);
    let max_kv_pages = if attn.uses_nvfp4_kv {
        pool_pages
    } else {
        pool_pages.max(width.saturating_mul(DEFAULT_RAGGED_KV_PAGES_PER_SLOT))
    };
    Some(RaggedConfig {
        buckets,
        max_segments,
        max_readouts,
        max_kv_pages,
        hidden,
        vocabulary,
    })
}
