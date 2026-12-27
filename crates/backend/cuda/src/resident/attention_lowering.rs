//! One lowering for every attention node. The node's classified kind, the tuned choice, what
//! the workspace prepared at load and whether the pool's operands fit the selected kernel
//! decide what records before anything does, so single-lane decode, slot decode, grouped
//! verification, slot verification and prompt tiles cannot drift apart: each passes its mode
//! and records the decision.
use crate::constants::{ATTENTION_SPLIT_THRESHOLD, KV_BLOCK_TOKENS};
use crate::device::device_error as error;
use crate::resident::attention_lanes::Workspace as LanesWorkspace;
use crate::resident::dense_attention::{AttentionKind, AttentionNode, DenseAttention};
use crate::resident::narrow_kv::NarrowCaches;
use crate::resident::states::States;
use crate::resident::weights::ProgramWeights;
use crate::tuning::attention::Choice;
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{DecodePlan, KvCache, VERIFY_LANES};
use infer_ir::{KvCacheEncoding, TensorNode};

/// What the attention workspace prepared at load for one `(heads, dim)` geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Prepared {
    /// Split partials exist for this geometry.
    pub split: bool,
    /// A grouped launch and its stacked partials serve three verification lanes.
    pub grouped_verify: bool,
}

/// Backing storage addressed by a lane-batched attention launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LanesBacking {
    /// Every slot shares one scaled paged KV cache (`per_lane = false`).
    SharedPaged,
    /// Unscaled pooled state root holding one row per lane (`per_lane = true`).
    PooledRoot,
}

/// Eligibility facts for lane-batched attention across `table_group` consecutive lanes per
/// page-table row (`1` for slot decode, `verify` for slot verification).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct LanesEligibility {
    /// Backing storage when node, workspace, table root, inputs and caches all qualify.
    pub backing: Option<LanesBacking>,
    /// Consecutive lanes reading each page-table row.
    pub table_group: usize,
    /// Whether the program's attention profile rounds queries to BF16.
    pub bf16_profile: bool,
    /// Whether the kernel source accepts a stacked launch for this geometry, group and cache.
    pub kernel_stacks: bool,
}

impl LanesEligibility {
    /// Whether a stacked launch is allowed for this group and profile.
    pub(super) const fn stacked(self) -> bool {
        (self.table_group > 1 || self.bf16_profile) && self.kernel_stacks
    }
}

/// Eligibility facts for one attention node in a pooled slot-verification graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SlotVerify {
    /// Whether the node is block-pooled sparse indexed attention.
    pub sparse: bool,
    /// Candidate lanes verified per slot.
    pub lanes: usize,
    /// Whether query and slot caches satisfy grouped verification (`Mode::Verify` operands).
    pub grouped_operands: bool,
    /// Lane-batched eligibility over the pool's slots and candidate lanes.
    pub lane: LanesEligibility,
}

/// How a capture mode presents an attention node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    /// One lane's query over its cache.
    Decode,
    /// Slot-pool decode over one lane per slot.
    Slots(LanesEligibility),
    /// The lanes of one verification step. `operands` says whether the node's query and cache
    /// can be shared across them: a dynamic query, an FP8 cache with scales, no checkpoints.
    Verify { lanes: usize, operands: bool },
    /// Pooled slot verification over `lanes` candidates per slot.
    SlotVerify(SlotVerify),
    /// Prompt tiles of the batched prefill. `selected` is the tuned choice for this output and
    /// lane count, `quantized` whether the cache holds FP8 or NVFP4 pages, and `fits` whether
    /// the selected kernel was loaded and accepts the pool's operands.
    Prefill {
        selected: Option<Choice>,
        quantized: bool,
        fits: bool,
    },
}

/// What records one attention node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lowering {
    /// Split-KV decode through the geometry's partials.
    Split,
    /// The contract's single-pass decode.
    Decode,
    /// One lane-batched launch across the pool's lanes.
    Lanes {
        backing: LanesBacking,
        stacked: bool,
    },
    /// One grouped launch reads each KV block once for the three verification lanes.
    Grouped,
    /// Block-pooled sparse indexed attention across the pool's slots.
    Sparse,
    /// Each lane records its own attention launch.
    PerLane,
    /// The selected tensor-core prefill kernel.
    Mma,
    /// The selected Rust SIMT prefill kernel.
    Simt,
    /// The contract's prefill decode with a tuned query tile.
    Tiled(usize),
    /// The contract's prefill decode.
    Prefill,
}

/// Build the kernel [`DecodePlan`] of a dense attention node.
pub(super) fn decode_plan(attention: DenseAttention) -> Result<DecodePlan> {
    Ok(DecodePlan {
        heads: attention.query_heads,
        kv_heads: attention.kv_heads,
        dim: attention.head_dim,
        window: i32::try_from(attention.window.unwrap_or(0)).map_err(error)?,
        block: KV_BLOCK_TOKENS,
    })
}

/// Validate that `attention` and `cache` form a launchable dense attention step.
pub(super) fn check_decode_eligibility(
    attention: DenseAttention,
    cache: KvCache<'_>,
) -> Result<()> {
    check_decode_geometry(attention, (cache.groups, cache.dim), cache.rows().is_some())
}

/// Validate dense attention head geometry against cache groups, head dimension and row validity.
pub(super) fn check_decode_geometry(
    attention: DenseAttention,
    (cache_groups, cache_dim): (usize, usize),
    has_rows: bool,
) -> Result<()> {
    if attention.kv_heads == 0
        || !attention.query_heads.is_multiple_of(attention.kv_heads)
        || !attention.head_dim.is_power_of_two()
    {
        return Err(error("resident attention dimensions"));
    }
    if (cache_groups, cache_dim) != (attention.kv_heads, attention.head_dim) || !has_rows {
        return Err(error("attention cache layout"));
    }
    Ok(())
}

/// Shared paged cache encoding when `state` uses scaled narrow KV and every slot shares one
/// backing allocation.
fn shared_paged_encoding(
    state: TensorId,
    scales: [f32; 2],
    caches: &[NarrowCaches],
) -> Option<KvCacheEncoding> {
    let (first, rest) = caches.split_first()?;
    let shared = first.get(&state)?;
    if rest.iter().any(|slot| {
        !slot
            .get(&state)
            .is_some_and(|cache| cache.same_memory(shared))
    }) {
        return None;
    }
    Some(shared.cache(scales).buffers.encoding())
}

fn lanes_eligibility_for(
    node: &TensorNode,
    attention: AttentionNode,
    weights: &ProgramWeights,
    (states, caches): (&States, &[NarrowCaches]),
    (has_table_root, lanes_workspace): (bool, Option<&LanesWorkspace>),
    table_group: usize,
) -> LanesEligibility {
    let bf16_profile = weights.attention_profile.is_bf16();
    let ineligible = LanesEligibility {
        backing: None,
        table_group,
        bf16_profile,
        kernel_stacks: false,
    };
    let AttentionNode {
        kind: AttentionKind::Dense(dense),
        bidirectional: false,
        scale: None,
    } = attention
    else {
        return ineligible;
    };
    let Some(state) = dense.state else {
        return ineligible;
    };
    if !has_table_root
        || node
            .inputs
            .iter()
            .any(|id| weights.constants.contains_key(id))
        || !lanes_workspace
            .is_some_and(|work| work.covers(dense.query_heads, dense.kv_heads, dense.head_dim))
    {
        return ineligible;
    }
    let (backing, encoding) = if let Some(scales) = weights.kv_scales.get(&state).copied() {
        // Only paged slots share one cache; separate slot caches keep their own launches.
        let Some(encoding) = shared_paged_encoding(state, scales, caches) else {
            return ineligible;
        };
        (LanesBacking::SharedPaged, Some(encoding))
    } else {
        // A pooled root holds one row per lane; candidate lanes must share their sequence's cache.
        if table_group > 1 || !states.contains_key(&state) {
            return ineligible;
        }
        (LanesBacking::PooledRoot, None)
    };
    let kernel_stacks = encoding.is_some_and(|encoding| {
        let decode = DecodePlan {
            heads: dense.query_heads,
            kv_heads: dense.kv_heads,
            dim: dense.head_dim,
            window: 0,
            block: KV_BLOCK_TOKENS,
        };
        weights
            .kernels
            .attention
            .stacks_lanes(&decode, table_group, false, encoding)
    });
    LanesEligibility {
        backing: Some(backing),
        table_group,
        bf16_profile,
        kernel_stacks,
    }
}

/// Gather the lane-batched attention eligibility of `node` over `table_group` lanes per
/// page-table row, or `None` for non-attention operators.
pub(super) fn lanes_eligibility(
    node: &TensorNode,
    weights: &ProgramWeights,
    (states, caches): (&States, &[NarrowCaches]),
    (has_table_root, lanes_workspace): (bool, Option<&LanesWorkspace>),
    table_group: usize,
) -> Option<(AttentionNode, LanesEligibility)> {
    let attention = AttentionNode::of(node)?;
    let eligibility = lanes_eligibility_for(
        node,
        attention,
        weights,
        (states, caches),
        (has_table_root, lanes_workspace),
        table_group,
    );
    Some((attention, eligibility))
}

/// Gather the pooled slot-verification eligibility of `node`, or `None` for non-attention
/// operators.
pub(super) fn slot_verify_eligibility(
    node: &TensorNode,
    weights: &ProgramWeights,
    (states, caches): (&States, &[NarrowCaches]),
    (has_table_root, lanes_workspace): (bool, Option<&LanesWorkspace>),
    verify: usize,
) -> Option<(AttentionNode, SlotVerify)> {
    let attention = AttentionNode::of(node)?;
    let verify_eligibility = match attention.kind {
        AttentionKind::Sparse(_) => SlotVerify {
            sparse: true,
            lanes: verify,
            grouped_operands: false,
            lane: LanesEligibility::default(),
        },
        AttentionKind::Biased(_) => SlotVerify {
            sparse: false,
            lanes: verify,
            grouped_operands: false,
            lane: LanesEligibility::default(),
        },
        AttentionKind::Dense(dense) => {
            let grouped_operands = dense.state.is_some_and(|state| {
                node.inputs
                    .first()
                    .is_some_and(|query| !weights.constants.contains_key(query))
                    && weights.kv_scales.contains_key(&state)
                    && caches
                        .iter()
                        .all(|cache| cache.get(&state).is_some_and(|kv| kv.pooled().is_some()))
            });
            let lane = lanes_eligibility_for(
                node,
                attention,
                weights,
                (states, caches),
                (has_table_root, lanes_workspace),
                verify,
            );
            SlotVerify {
                sparse: false,
                lanes: verify,
                grouped_operands,
                lane,
            }
        }
    };
    Some((attention, verify_eligibility))
}

const fn lower_slots(lane: LanesEligibility, spans: bool) -> Lowering {
    if !spans {
        return Lowering::PerLane;
    }
    match lane.backing {
        Some(backing) => Lowering::Lanes {
            backing,
            stacked: lane.stacked(),
        },
        None => Lowering::PerLane,
    }
}

const fn lower_slot_verify(verify: SlotVerify, spans: bool, prepared: Prepared) -> Lowering {
    if verify.sparse {
        return Lowering::Sparse;
    }
    if !spans {
        return Lowering::PerLane;
    }
    match verify.lane.backing {
        Some(backing) if verify.lane.bf16_profile && verify.lane.stacked() => Lowering::Lanes {
            backing,
            stacked: true,
        },
        _ if verify.lanes == VERIFY_LANES && prepared.grouped_verify && verify.grouped_operands => {
            Lowering::Grouped
        }
        Some(backing) => Lowering::Lanes {
            backing,
            stacked: verify.lane.stacked(),
        },
        None => Lowering::PerLane,
    }
}

/// Lower an attention node over a sliding `window` (none for full attention) in `mode`.
pub(super) fn lower(mode: Mode, window: Option<usize>, prepared: Prepared) -> Lowering {
    // Split partials only pay for their reduction over a long enough span.
    let spans = window.is_none_or(|w| w >= ATTENTION_SPLIT_THRESHOLD);
    match mode {
        Mode::Decode => {
            if prepared.split && spans {
                Lowering::Split
            } else {
                Lowering::Decode
            }
        }
        Mode::Slots(lane) => lower_slots(lane, spans),
        Mode::Verify { lanes, operands } => {
            if lanes == VERIFY_LANES && spans && prepared.grouped_verify && operands {
                Lowering::Grouped
            } else {
                Lowering::PerLane
            }
        }
        Mode::SlotVerify(verify) => lower_slot_verify(verify, spans, prepared),
        Mode::Prefill {
            selected,
            quantized,
            fits,
        } => match selected {
            Some(Choice::Mma { .. } | Choice::MmaF16) if fits => Lowering::Mma,
            Some(choice) if choice.uses_oxide() && fits => Lowering::Simt,
            // The tiled kernel reads quantized pages only.
            Some(choice) if quantized => choice
                .query_tile()
                .map_or(Lowering::Prefill, Lowering::Tiled),
            _ => Lowering::Prefill,
        },
    }
}
