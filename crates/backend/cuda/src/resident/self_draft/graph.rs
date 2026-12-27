//! Captured Pass-1 (adapter draft + tree scorer), Pass-2 (target tree verify), and commit graphs.
use super::buffers::{LoraScratch, SelfDraftBuffers, TREE_OUT_ARRAYS};
use super::scorer::{TreeScorer, TreeScorerInputs};
use super::weights::{AdapterOverlay, OverlayBuffers, SelfDraftWeights};
use crate::buffers::{RowMajor, buffer, kv_cache};
use crate::constants::{KV_BLOCK_TOKENS, METADATA_FIELDS};
use crate::device::cublaslt::Support;
use crate::device::{CudaDevice, ReadbackSource, Readbacks, device_error as error};
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::resident::attention_decode;
use crate::resident::capture::FusionWorkspace;
use crate::resident::capture::{Capture, CaptureMode};
use crate::resident::lowered::facts::{ModelFacts, PreparedFacts};
use crate::resident::lowered::{
    AttentionPlan, FusedLaunch, LoweredGraph, LoweringMode, NodePlan, ProjectionPlan,
    RecurrentPlan, lower_node_args,
};
use crate::resident::narrow_kv::NarrowCaches;
use crate::resident::nvfp4_gemm::mlp_plan::MlpPlan;
use crate::resident::pool_vendor;
use crate::resident::readout::activations::{readout_graph, take_readout, take_result};
use crate::resident::readout::token_readout::TokenReadout;
use crate::resident::rope;
use crate::resident::states::States;
use crate::resident::walk::{GraphWalk, MlpMerging, QuantReuse};
use crate::resident::weights::exact_lm_head::matches_hidden_lm_head;
use crate::resident::{
    ActivationArena, ActivationDtype, ProgramWeights, batch_projection, nvfp4_gemm,
};
use infer_core::{Error, OpId, Result, TensorId};
use infer_cuda_kernels::contract::{
    AppendBf16Buffers, AppendBuffers, DecodePlan, DraftTreeLogSoftmaxTopK, DraftTreePrepareVerify,
    KvCache, LMHEAD_MAX_BATCH_ROWS, LanesAppendPlan, NARROW_GRANULE, Recording, TreeConvCommit,
    TreeConvPlan, TreeConvVerify, TreeDecodeBf16Buffers, TreeDecodeBuffers, TreeDecodePlan,
    TreeDeltaCommit, TreeDeltaPlan, TreeDeltaVerify, TreeKvCompactBuffers, TreeKvCompactPlan,
};
use infer_ir::{DataflowGraph, TensorNode};
use infer_kernel_api::abi::NodeArgs;
use std::collections::BTreeSet;
use std::slice::from_ref;

/// Slot index of the reserved fourth field in per-lane metadata records.
const META_UNUSED_OFFSET: usize = 3;

/// Host-supplied input for one active slot participating in a two-pass self-draft step.
#[derive(Clone, Copy, Debug)]
pub struct SelfDraftSlotInput {
    pub slot: usize,
    pub root_token: u32,
    pub prefix_len: usize,
    pub rotary_base: usize,
}

/// Device outputs returned by one back-to-back Pass-1 + Pass-2 plain-greedy replay.
pub struct SelfDraftStepOutput {
    pub tokens: Vec<Vec<u32>>,
    pub parents: Vec<Vec<i32>>,
    pub depths: Vec<Vec<u32>>,
    /// Plain-greedy next-token prediction per `(slot, node)`.
    pub predictions: Vec<Vec<u32>>,
}

/// Unpacked drafted tree arrays `(tokens, parents, depths)` across all pool slots.
type UnpackedTree = (Vec<Vec<u32>>, Vec<Vec<i32>>, Vec<Vec<u32>>);

/// Borrowed pool resources shared by [`SelfDraftGraph`]'s captured graphs.
pub(in crate::resident) struct SelfDraftPoolRefs<'a> {
    pub(in crate::resident) graph: &'a DataflowGraph,
    pub(in crate::resident) weights: &'a ProgramWeights,
    pub(in crate::resident) draft: &'a SelfDraftWeights,
    pub(in crate::resident) lane_states: &'a mut [States],
    pub(in crate::resident) roots: &'a mut States,
    pub(in crate::resident) lane_fp8: &'a mut [NarrowCaches],
    pub(in crate::resident) table_root: RowMajor<'a, i32>,
    pub(in crate::resident) tables: &'a [Allocation<i32>],
    pub(in crate::resident) external: &'a Allocation<f32>,
    pub(in crate::resident) lane_external: &'a [Allocation<f32>],
    pub(in crate::resident) lane_fusion: &'a mut [Option<FusionWorkspace>],
    pub(in crate::resident) nvfp4: &'a mut nvfp4_gemm::Workspace,
    pub(in crate::resident) attention: &'a mut attention_decode::Workspace,
    pub(in crate::resident) vendor: &'a mut Support,
    pub(in crate::resident) capacity: usize,
    pub(in crate::resident) vocab: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PassKind {
    Draft,
    Verify { include_logits: bool },
}

/// Captured two-pass self-drafting engine for `slots` concurrent sequences at fixed `budget`.
pub(in crate::resident) struct SelfDraftGraph {
    draft_graph: Graph,
    draft_tail_graph: Graph,
    verify_graph: Graph,
    verify_state_only: Option<Graph>,
    verify_readout: Option<Graph>,
    commit_graph: Graph,
    /// Empty marker graph so `tree_readbacks` drains stream-ordered `tree_out` without re-running
    /// `verify_graph`.
    readback_fence: Graph,
    token_readout: TokenReadout,
    tree_readbacks: Readbacks<i32>,
    _hidden: Allocation<f32>,
    _logits: Allocation<f32>,
    pub(in crate::resident) slots: usize,
    pub(in crate::resident) budget: usize,
    mask_token_id: i32,
    cursors: Vec<usize>,
    pending: Vec<usize>,
    buffers: SelfDraftBuffers,
    // Shared arena outlives all graphs that address its slots.
    _arena: ActivationArena,
}

fn slot_kv_cache<'a>(
    weights: &ProgramWeights,
    roots: &'a States,
    caches: &'a [NarrowCaches],
    kv_id: TensorId,
    (kv_heads, head_dim): (usize, usize),
) -> Result<KvCache<'a>> {
    if let Some(first) = caches.first()
        && let Some(narrow) = first.get(&kv_id)
    {
        return Ok(narrow.cache(weights.kv_scales[&kv_id]));
    }
    let [keys, values] = roots
        .get(&kv_id)
        .ok_or_else(|| error("missing KV state root for tree attention"))?
        .as_slice()
    else {
        return Err(error("unexpected KV state root layout"));
    };
    kv_cache((keys, values), kv_heads, head_dim, [1.0, 1.0])
}

fn delta_params(buffers: &SelfDraftBuffers, op_id: OpId) -> Result<&Allocation<f32>> {
    buffers
        .recurrent
        .parameters
        .get(&op_id)
        .ok_or_else(|| error("missing delta parameters for tree verify"))
}

fn stage_input(
    scope: &Recording<'_>,
    weights: &ProgramWeights,
    arena: &ActivationArena,
    input_id: TensorId,
    dst: &Allocation<f32>,
) -> Result<()> {
    if let Ok(src) = arena.activation_bf16(input_id) {
        weights
            .kernels
            .state
            .widen_bf16(scope, buffer(dst)?, src)
            .map_err(error)
    } else {
        scope
            .copy(buffer(dst)?, arena.activation(input_id).map_err(error)?)
            .map_err(error)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Applies one non-aliasing adapter overlay to a linear node in Pass 1"
)]
fn record_lora_overlay(
    device: &CudaDevice,
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    adapter: &AdapterOverlay,
    target_key: &str,
    lora: &LoraScratch,
    vendor: &Support,
    lanes: usize,
) -> Result<()> {
    let Some(pair) = adapter.get(target_key) else {
        return Ok(());
    };
    let in_len = lanes * pair.in_dim;
    let out_len = lanes * pair.out_dim;
    let mid_len = lanes * adapter.rank;
    let proj_k = &device.kernels().projection;
    let mid_bf16 = lora
        .mid_bf16
        .bf16_buffer()
        .slice(0..mid_len)
        .map_err(error)?;
    if arena.activation_bf16(node.outputs[0]).is_ok() {
        let src_in = arena.activation_bf16(node.inputs[0]).map_err(error)?;
        let dst_out = arena.activation_bf16(node.outputs[0]).map_err(error)?;
        let ran_a = vendor.record_bf16_gemm(
            scope,
            src_in,
            pair.a.bf16_buffer(),
            mid_bf16,
            (lanes, adapter.rank, pair.in_dim),
            false,
        )?;
        if ran_a
            && vendor.record_bf16_gemm(
                scope,
                mid_bf16,
                pair.b.bf16_buffer(),
                dst_out,
                (lanes, pair.out_dim, adapter.rank),
                true,
            )?
        {
            return Ok(());
        }
        return record_lora_overlay_f32_fallback(
            device,
            scope,
            node,
            arena,
            adapter,
            target_key,
            lora,
            (lanes, in_len, out_len, mid_len),
        );
    }
    let src_in = arena.activation(node.inputs[0]).map_err(error)?;
    let dst_out = arena.activation(node.outputs[0]).map_err(error)?;
    if in_len.is_multiple_of(NARROW_GRANULE) {
        let in_bf16 = lora
            .input_bf16
            .bf16_buffer()
            .slice(0..in_len)
            .map_err(error)?;
        proj_k.narrow_bf16(scope, in_bf16, src_in).map_err(error)?;
        let ran_a = vendor.record_bf16_gemm(
            scope,
            in_bf16,
            pair.a.bf16_buffer(),
            mid_bf16,
            (lanes, adapter.rank, pair.in_dim),
            false,
        )?;
        if ran_a
            && vendor.record_bf16_f32_gemm(
                scope,
                mid_bf16,
                pair.b.bf16_buffer(),
                dst_out,
                (lanes, pair.out_dim, adapter.rank),
                true,
            )?
        {
            return Ok(());
        }
    }
    let base_f32 = buffer(&lora.base)?.slice(0..out_len).map_err(error)?;
    let mid_f32 = buffer(&lora.mid)?.slice(0..mid_len).map_err(error)?;
    let delta_f32 = buffer(&lora.delta)?.slice(0..out_len).map_err(error)?;
    scope.copy(base_f32, dst_out).map_err(error)?;
    let _ = adapter.record_overlay_f32(
        device,
        scope,
        target_key,
        lanes,
        OverlayBuffers {
            input: src_in,
            base_out: base_f32,
            out: dst_out,
            mid_scratch: mid_f32,
            delta_scratch: delta_f32,
        },
    )?;
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "BF16 arena fallback when cuBLAS is unavailable for a LoRA pair"
)]
fn record_lora_overlay_f32_fallback(
    device: &CudaDevice,
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    adapter: &AdapterOverlay,
    target_key: &str,
    lora: &LoraScratch,
    (lanes, in_len, out_len, mid_len): (usize, usize, usize, usize),
) -> Result<()> {
    let state_k = &device.kernels().state;
    let proj_k = &device.kernels().projection;
    let src_in = arena.activation_bf16(node.inputs[0]).map_err(error)?;
    let dst_out = arena.activation_bf16(node.outputs[0]).map_err(error)?;
    let in_f32 = buffer(&lora.input)?.slice(0..in_len).map_err(error)?;
    let base_f32 = buffer(&lora.base)?.slice(0..out_len).map_err(error)?;
    let out_f32 = buffer(&lora.output)?.slice(0..out_len).map_err(error)?;
    let mid_f32 = buffer(&lora.mid)?.slice(0..mid_len).map_err(error)?;
    let delta_f32 = buffer(&lora.delta)?.slice(0..out_len).map_err(error)?;
    state_k.widen_bf16(scope, in_f32, src_in).map_err(error)?;
    state_k
        .widen_bf16(scope, base_f32, dst_out)
        .map_err(error)?;
    let _ = adapter.record_overlay_f32(
        device,
        scope,
        target_key,
        lanes,
        OverlayBuffers {
            input: in_f32,
            base_out: base_f32,
            out: out_f32,
            mid_scratch: mid_f32,
            delta_scratch: delta_f32,
        },
    )?;
    proj_k.narrow_bf16(scope, dst_out, out_f32).map_err(error)?;
    Ok(())
}

fn record_tree_attention_append(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    refs: &SelfDraftPoolRefs<'_>,
    cache: KvCache<'_>,
    metadata: &Allocation<i32>,
    (kv_heads, slots, budget): (usize, usize, usize),
) -> Result<()> {
    let plan = LanesAppendPlan {
        kv_heads,
        lanes: slots * budget,
        per_lane: false,
        table_rows: refs.table_root.rows,
        table_group: budget,
    };
    let attn = &refs.weights.kernels.attention;
    if arena.activation_bf16(node.outputs[0]).is_ok() {
        attn.append_lanes_bf16(
            scope,
            plan,
            AppendBf16Buffers {
                cache,
                keys: arena.activation_bf16(node.inputs[1]).map_err(error)?,
                values: arena.activation_bf16(node.inputs[2]).map_err(error)?,
                metadata: buffer(metadata)?,
                table: refs.table_root.buffer,
            },
        )
        .map_err(error)
    } else {
        attn.append_lanes(
            scope,
            plan,
            AppendBuffers {
                cache,
                keys: arena.activation(node.inputs[1]).map_err(error)?,
                values: arena.activation(node.inputs[2]).map_err(error)?,
                metadata: buffer(metadata)?,
                table: refs.table_root.buffer,
            },
        )
        .map_err(error)
    }
}

fn record_tree_attention(
    scope: &Recording<'_>,
    (node, args): (&TensorNode, &NodeArgs),
    arena: &ActivationArena,
    refs: &SelfDraftPoolRefs<'_>,
    buffers: &SelfDraftBuffers,
    (pass, slots, budget): (PassKind, usize, usize),
) -> Result<()> {
    let NodeArgs::Attention { attention, .. } = args else {
        return Err(error("expected attention node"));
    };
    let query_heads = attention.query_heads as usize;
    let kv_heads = attention.kv_heads as usize;
    let head_dim = attention.head_dim as usize;
    let cache = slot_kv_cache(
        refs.weights,
        refs.roots,
        refs.lane_fp8,
        node.states[0],
        (kv_heads, head_dim),
    )?;
    let lanes = slots * budget;
    let (metadata, depths_buf, masks) = match pass {
        PassKind::Draft => (
            &buffers.draft_metadata,
            buffer(&buffers.draft_depths)?,
            &buffers.draft_masks,
        ),
        PassKind::Verify { .. } => (
            &buffers.verify_metadata,
            buffer(&buffers.tree_out)?
                .slice(2 * lanes..TREE_OUT_ARRAYS * lanes)
                .map_err(error)?,
            &buffers.verify_masks,
        ),
    };
    record_tree_attention_append(
        scope,
        node,
        arena,
        refs,
        cache,
        metadata,
        (kv_heads, slots, budget),
    )?;
    let decode_plan = TreeDecodePlan {
        decode: DecodePlan {
            heads: query_heads,
            kv_heads,
            dim: head_dim,
            window: i32::try_from(attention.window).map_err(error)?,
            block: KV_BLOCK_TOKENS,
        },
        slots,
        nodes: budget,
        table_cols: refs.table_root.columns,
    };
    let attn = &refs.weights.kernels.attention;
    if arena.activation_bf16(node.outputs[0]).is_ok() {
        attn.decode_tree_bf16(
            scope,
            decode_plan,
            TreeDecodeBf16Buffers {
                output: arena.activation_bf16(node.outputs[0]).map_err(error)?,
                query: arena.activation_bf16(node.inputs[0]).map_err(error)?,
                cache,
                table: refs.table_root.buffer,
                prefix_lens: buffer(&buffers.prefix_lens)?,
                depths: depths_buf,
                ancestor_masks: buffer(masks)?,
            },
        )
        .map_err(error)
    } else {
        attn.decode_tree(
            scope,
            decode_plan,
            TreeDecodeBuffers {
                output: arena.activation(node.outputs[0]).map_err(error)?,
                query: arena.activation(node.inputs[0]).map_err(error)?,
                cache,
                table: refs.table_root.buffer,
                prefix_lens: buffer(&buffers.prefix_lens)?,
                depths: depths_buf,
                ancestor_masks: buffer(masks)?,
            },
        )
        .map_err(error)
    }
}

fn record_tree_conv(
    scope: &Recording<'_>,
    (index, node, args): (usize, &TensorNode, &NodeArgs),
    arena: &ActivationArena,
    refs: &SelfDraftPoolRefs<'_>,
    buffers: &SelfDraftBuffers,
    (stage, slots, budget): (bool, usize, usize),
) -> Result<()> {
    let NodeArgs::Conv(conv) = args else {
        return Err(error("expected conv node"));
    };
    let channels = conv.channels as usize;
    let [h0, h1, h2] = refs
        .roots
        .get(&node.states[0])
        .ok_or_else(|| error("missing conv root"))?
        .as_slice()
    else {
        return Err(error("unexpected conv root layout"));
    };
    let weight = refs
        .weights
        .constants
        .get(&node.inputs[1])
        .ok_or_else(|| error("missing conv weight"))?;
    let lanes = slots * budget;
    let parents = if stage {
        buffer(&buffers.tree_out)?
            .slice(lanes..2 * lanes)
            .map_err(error)?
    } else {
        buffer(&buffers.draft_parents)?
    };
    let plan = TreeConvPlan {
        slots,
        nodes: budget,
        channels,
    };
    let pool = &refs.weights.kernels.recurrent_pool;
    if arena.activation_bf16(node.outputs[0]).is_ok() {
        pool.conv_tree_verify_bf16(
            scope,
            plan,
            TreeConvVerify {
                out: arena.activation_bf16(node.outputs[0]).map_err(error)?,
                history: [buffer(h0)?, buffer(h1)?, buffer(h2)?],
                input: arena.activation_bf16(node.inputs[0]).map_err(error)?,
                weight: buffer(weight)?,
                parents,
                active: buffer(&buffers.prefix_lens)?,
            },
        )
        .map_err(error)?;
    } else {
        pool.conv_tree_verify(
            scope,
            plan,
            TreeConvVerify {
                out: arena.activation(node.outputs[0]).map_err(error)?,
                history: [buffer(h0)?, buffer(h1)?, buffer(h2)?],
                input: arena.activation(node.inputs[0]).map_err(error)?,
                weight: buffer(weight)?,
                parents,
                active: buffer(&buffers.prefix_lens)?,
            },
        )
        .map_err(error)?;
    }
    if stage && let Some(dst) = buffers.recurrent.conv.get(&index) {
        stage_input(scope, refs.weights, arena, node.inputs[0], dst)?;
    }
    Ok(())
}

fn record_tree_delta(
    scope: &Recording<'_>,
    (index, node, args): (usize, &TensorNode, &NodeArgs),
    arena: &ActivationArena,
    refs: &SelfDraftPoolRefs<'_>,
    buffers: &SelfDraftBuffers,
    (stage, slots, budget): (bool, usize, usize),
) -> Result<()> {
    let NodeArgs::Delta(delta) = args else {
        return Err(error("expected delta node"));
    };
    let [delta_state] = refs
        .roots
        .get(&node.states[0])
        .ok_or_else(|| error("missing delta root"))?
        .as_slice()
    else {
        return Err(error("unexpected delta root layout"));
    };
    let lanes = slots * budget;
    let parents = if stage {
        buffer(&buffers.tree_out)?
            .slice(lanes..2 * lanes)
            .map_err(error)?
    } else {
        buffer(&buffers.draft_parents)?
    };
    let params = delta_params(buffers, node.id)?;
    let plan = TreeDeltaPlan {
        slots,
        nodes: budget,
        key_heads: delta.key_heads as usize,
        value_heads: delta.value_heads as usize,
        key_run: delta.key_run as usize,
        dim: delta.key_dim as usize,
    };
    let pool = &refs.weights.kernels.recurrent_pool;
    if arena.activation_bf16(node.outputs[0]).is_ok() {
        pool.delta_tree_verify_bf16(
            scope,
            plan,
            TreeDeltaVerify {
                out: arena.activation_bf16(node.outputs[0]).map_err(error)?,
                state: delta_state.buffer(),
                qkv: arena.activation_bf16(node.inputs[0]).map_err(error)?,
                beta: arena.activation_bf16(node.inputs[1]).map_err(error)?,
                alpha: arena.activation_bf16(node.inputs[2]).map_err(error)?,
                parameters: buffer(params)?,
                parents,
                active: buffer(&buffers.prefix_lens)?,
            },
        )
        .map_err(error)?;
    } else {
        pool.delta_tree_verify(
            scope,
            plan,
            TreeDeltaVerify {
                out: arena.activation(node.outputs[0]).map_err(error)?,
                state: delta_state.buffer(),
                qkv: arena.activation(node.inputs[0]).map_err(error)?,
                beta: arena.activation(node.inputs[1]).map_err(error)?,
                alpha: arena.activation(node.inputs[2]).map_err(error)?,
                parameters: buffer(params)?,
                parents,
                active: buffer(&buffers.prefix_lens)?,
            },
        )
        .map_err(error)?;
    }
    if stage && let Some([qkv, beta, alpha]) = buffers.recurrent.delta.get(&index) {
        stage_input(scope, refs.weights, arena, node.inputs[0], qkv)?;
        stage_input(scope, refs.weights, arena, node.inputs[1], beta)?;
        stage_input(scope, refs.weights, arena, node.inputs[2], alpha)?;
    }
    Ok(())
}

fn record_batched_node(
    device: &CudaDevice,
    scope: &Recording<'_>,
    (node, args): (&TensorNode, &NodeArgs),
    arena: &mut ActivationArena,
    refs: &mut SelfDraftPoolRefs<'_>,
    metadata: &Allocation<i32>,
    slots: usize,
) -> Result<()> {
    if let NodeArgs::Rope(rope) = args {
        if !rope::record(scope, node, rope, arena, refs.weights, metadata)? {
            return Err(error("lowered self-draft rope declined"));
        }
        return Ok(());
    }
    let meta_all = buffer(metadata)?;
    Capture {
        device,
        scope,
        arena,
        weights: refs.weights,
        nvfp4: refs.nvfp4,
        attention: refs.attention,
        states: &mut refs.lane_states[0],
        fp8_states: &mut refs.lane_fp8[0],
        metadata: meta_all.slice(0..METADATA_FIELDS).map_err(error)?,
        table: buffer(&refs.tables[0])?,
        external: buffer(refs.external)?,
        capacity: refs.capacity,
        fusion: &mut refs.lane_fusion[0],
        mode: CaptureMode::Verification { slots },
    }
    .record(node, args)
}

fn record_per_lane_node(
    device: &CudaDevice,
    scope: &Recording<'_>,
    (node, args): (&TensorNode, &NodeArgs),
    arena: &mut ActivationArena,
    refs: &mut SelfDraftPoolRefs<'_>,
    metadata: &Allocation<i32>,
    (slots, budget): (usize, usize),
) -> Result<()> {
    let meta_all = buffer(metadata)?;
    for lane in 0..(slots * budget) {
        let slot = lane / budget;
        let off = lane * METADATA_FIELDS;
        Capture {
            device,
            scope,
            arena,
            weights: refs.weights,
            nvfp4: refs.nvfp4,
            attention: refs.attention,
            states: &mut refs.lane_states[slot],
            fp8_states: &mut refs.lane_fp8[slot],
            metadata: meta_all.slice(off..off + METADATA_FIELDS).map_err(error)?,
            table: buffer(&refs.tables[slot])?,
            external: buffer(&refs.lane_external[lane])?,
            capacity: refs.capacity,
            fusion: &mut refs.lane_fusion[lane],
            mode: CaptureMode::Row(lane),
        }
        .record_row(node, args, lane)?;
    }
    Ok(())
}

fn lower_self_draft_pass(
    device: &CudaDevice,
    refs: &SelfDraftPoolRefs<'_>,
    buffers: &SelfDraftBuffers,
    (slots, budget, pass): (usize, usize, PassKind),
) -> Result<LoweredGraph> {
    let profile = device.profile().map_err(error)?;
    let model = ModelFacts::from_weights(refs.weights, profile);
    let mut prepared = PreparedFacts::from_workspaces(
        refs.graph,
        &model,
        refs.nvfp4,
        refs.attention,
        slots * budget,
    );
    prepared.pool_vendor_enabled = refs.vendor.is_enabled();
    LoweredGraph::lower(
        refs.graph,
        &model,
        &prepared,
        &LoweringMode::SelfDraft {
            slots,
            budget,
            is_draft: matches!(pass, PassKind::Draft),
            include_logits: !matches!(
                pass,
                PassKind::Verify {
                    include_logits: false
                }
            ),
            lora_targets: buffers.lora_targets.keys().copied().collect(),
        },
    )
}

fn maybe_record_lora_overlay(
    device: &CudaDevice,
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    refs: &SelfDraftPoolRefs<'_>,
    buffers: &SelfDraftBuffers,
    lanes: usize,
) -> Result<()> {
    if let Some(target_key) = buffers.lora_targets.get(&node.inputs[1])
        && let Some(lora) = buffers.lora.as_ref()
    {
        record_lora_overlay(
            device,
            scope,
            node,
            arena,
            &refs.draft.adapter,
            target_key,
            lora,
            refs.vendor,
            lanes,
        )?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Emits one lowered node in a self-draft tree pass across shared pool buffers"
)]
fn emit_pass_node(
    device: &CudaDevice,
    scope: &Recording<'_>,
    (index, node, args, plan): (usize, &TensorNode, &NodeArgs, NodePlan),
    arena: &mut ActivationArena,
    refs: &mut SelfDraftPoolRefs<'_>,
    buffers: &SelfDraftBuffers,
    (mlp, metadata): (&MlpPlan, &Allocation<i32>),
    (pass, slots, budget): (PassKind, usize, usize),
) -> Result<()> {
    let lanes = slots * budget;
    match plan {
        NodePlan::Fused(FusedLaunch::MlpGateUp { .. } | FusedLaunch::MlpDown { .. }) => {
            if !mlp.record(
                scope,
                (index, &refs.graph.nodes),
                arena,
                refs.weights,
                refs.nvfp4,
                None,
            )? {
                return Err(error("lowered self-draft MLP declined"));
            }
            if matches!(pass, PassKind::Draft) {
                maybe_record_lora_overlay(device, scope, node, arena, refs, buffers, lanes)?;
            }
            Ok(())
        }
        NodePlan::Projection(ProjectionPlan::Slots {
            vendor,
            lora_overlay,
            ..
        }) => {
            let vendor_ref = vendor.then_some(&mut *refs.vendor);
            batch_projection::record_slots(
                scope,
                node,
                arena,
                refs.weights,
                (refs.nvfp4, vendor_ref),
                None,
            )?;
            if lora_overlay {
                maybe_record_lora_overlay(device, scope, node, arena, refs, buffers, lanes)?;
            }
            Ok(())
        }
        NodePlan::Attention(AttentionPlan::Tree) => record_tree_attention(
            scope,
            (node, args),
            arena,
            refs,
            buffers,
            (pass, slots, budget),
        ),
        NodePlan::Recurrent(RecurrentPlan::TreeConv { stage }) => record_tree_conv(
            scope,
            (index, node, args),
            arena,
            refs,
            buffers,
            (stage, slots, budget),
        ),
        NodePlan::Recurrent(RecurrentPlan::TreeDelta { stage }) => record_tree_delta(
            scope,
            (index, node, args),
            arena,
            refs,
            buffers,
            (stage, slots, budget),
        ),
        NodePlan::Batched => {
            record_batched_node(device, scope, (node, args), arena, refs, metadata, slots)
        }
        NodePlan::PerLane => record_per_lane_node(
            device,
            scope,
            (node, args),
            arena,
            refs,
            metadata,
            (slots, budget),
        ),
        NodePlan::Fused(_)
        | NodePlan::Projection(_)
        | NodePlan::Attention(_)
        | NodePlan::Recurrent(_) => Err(error("unexpected self-draft node plan")),
        NodePlan::Omitted | NodePlan::Covered { .. } => Ok(()),
    }
}

fn capture_pass(
    device: &CudaDevice,
    refs: &mut SelfDraftPoolRefs<'_>,
    arena: &mut ActivationArena,
    buffers: &SelfDraftBuffers,
    (slots, budget, pass): (usize, usize, PassKind),
) -> Result<Graph> {
    let metadata = match pass {
        PassKind::Draft => &buffers.draft_metadata,
        PassKind::Verify { .. } => &buffers.verify_metadata,
    };
    let graph = refs.graph;
    let mlp = GraphWalk::prepare_mlp(
        (device, graph),
        refs.weights,
        arena,
        refs.nvfp4,
        MlpMerging::Resident,
    )?;
    let lowered = lower_self_draft_pass(device, refs, buffers, (slots, budget, pass))?;
    let mut walk =
        GraphWalk::from_lowered(graph, refs.weights, lowered, mlp, QuantReuse::Enabled, None);
    refs.nvfp4.begin_quant_capture();
    let result = device.tile().capture(|scope| {
        while let Some((index, node, plan)) = walk.next(scope, refs.nvfp4)? {
            let args = walk.args(index)?;
            emit_pass_node(
                device,
                scope,
                (index, node, args, plan),
                arena,
                refs,
                buffers,
                (&walk.mlp, metadata),
                (pass, slots, budget),
            )?;
        }
        Ok(())
    });
    refs.nvfp4.end_quant_capture();
    result
}

fn record_draft_tail(
    device: &CudaDevice,
    scope: &Recording<'_>,
    refs: &SelfDraftPoolRefs<'_>,
    buffers: &SelfDraftBuffers,
    (hidden, logits): (&Allocation<f32>, &Allocation<f32>),
    (slots, budget, vocab, mask_token_id): (usize, usize, usize, i32),
) -> Result<()> {
    let scorer_w = refs
        .draft
        .scorer
        .as_ref()
        .ok_or_else(|| error("missing tree scorer weights"))?;
    let cfg = scorer_w.config;
    let depth = cfg.depth;
    let cands = cfg.candidates;
    let hidden_dim = cfg.hidden_input_dim;
    let draft_k = &device.kernels().draft;
    draft_k
        .tree_log_softmax_topk(
            scope,
            DraftTreeLogSoftmaxTopK {
                out_ids: buffer(&buffers.top_ids)?,
                out_log_probs: buffer(&buffers.top_log_probs)?,
                logits: buffer(logits)?,
                prefix_lens: buffer(&buffers.prefix_lens)?,
                slots,
                depth,
                budget,
                vocab,
                candidates: cands,
                mask_token_id,
            },
        )
        .map_err(error)?;
    let lanes = slots * budget;
    let tree_all = buffer(&buffers.tree_out)?;
    for slot in 0..slots {
        let h_start = (slot * budget + 1) * hidden_dim;
        let h_end = (slot + 1) * budget * hidden_dim;
        let t_start = slot * depth * cands;
        let t_end = (slot + 1) * depth * cands;
        TreeScorer::record_score_and_build(
            device,
            scope,
            scorer_w,
            &buffers.scorer,
            TreeScorerInputs {
                hidden: buffer(hidden)?.slice(h_start..h_end).map_err(error)?,
                log_probs: buffer(&buffers.top_log_probs)?
                    .slice(t_start..t_end)
                    .map_err(error)?,
                ids: buffer(&buffers.top_ids)?
                    .slice(t_start..t_end)
                    .map_err(error)?,
                root: buffer(&buffers.root_tokens)?
                    .slice(slot..slot + 1)
                    .map_err(error)?,
            },
        )?;
        let dst = slot * budget..(slot + 1) * budget;
        scope
            .copy(
                tree_all.slice(dst.clone()).map_err(error)?,
                buffer(&buffers.scorer.out_tokens)?,
            )
            .map_err(error)?;
        scope
            .copy(
                tree_all
                    .slice(lanes + dst.start..lanes + dst.end)
                    .map_err(error)?,
                buffer(&buffers.scorer.out_parents)?,
            )
            .map_err(error)?;
        scope
            .copy(
                tree_all
                    .slice(2 * lanes + dst.start..2 * lanes + dst.end)
                    .map_err(error)?,
                buffer(&buffers.scorer.out_depths)?,
            )
            .map_err(error)?;
    }
    draft_k
        .tree_prepare_verify(
            scope,
            DraftTreePrepareVerify {
                out_ancestor_masks: buffer(&buffers.verify_masks)?,
                out_verify_metadata: buffer(&buffers.verify_metadata)?,
                tree_tokens: tree_all.slice(0..lanes).map_err(error)?,
                tree_parents: tree_all.slice(lanes..2 * lanes).map_err(error)?,
                tree_depths: tree_all
                    .slice(2 * lanes..TREE_OUT_ARRAYS * lanes)
                    .map_err(error)?,
                prefix_lens: buffer(&buffers.prefix_lens)?,
                rotary_bases: buffer(&buffers.rotary_bases)?,
                slots,
                budget,
            },
        )
        .map_err(error)
}

fn record_commit_attention(
    scope: &Recording<'_>,
    (node, args): (&TensorNode, &NodeArgs),
    refs: &SelfDraftPoolRefs<'_>,
    buffers: &SelfDraftBuffers,
    (slots, budget): (usize, usize),
) -> Result<()> {
    let NodeArgs::Attention { attention, .. } = args else {
        return Ok(());
    };
    let kv_heads = attention.kv_heads as usize;
    let head_dim = attention.head_dim as usize;
    let cache = slot_kv_cache(
        refs.weights,
        refs.roots,
        refs.lane_fp8,
        node.states[0],
        (kv_heads, head_dim),
    )?;
    refs.weights
        .kernels
        .attention
        .compact_tree_kv(
            scope,
            TreeKvCompactPlan {
                slots,
                nodes: budget,
                kv_heads,
                dim: head_dim,
                block: KV_BLOCK_TOKENS,
                table_cols: refs.table_root.columns,
            },
            TreeKvCompactBuffers {
                cache,
                table: refs.table_root.buffer,
                prefix_lens: buffer(&buffers.prefix_lens)?,
                accepted_path: buffer(&buffers.accepted_path)?,
                accepted_len: buffer(&buffers.accepted_len)?,
            },
        )
        .map_err(error)
}

fn record_commit_recurrent(
    scope: &Recording<'_>,
    (index, node, args): (usize, &TensorNode, &NodeArgs),
    refs: &SelfDraftPoolRefs<'_>,
    buffers: &SelfDraftBuffers,
    (slots, budget): (usize, usize),
) -> Result<()> {
    match args {
        NodeArgs::Conv(conv) => {
            let Some(staged) = buffers.recurrent.conv.get(&index) else {
                return Ok(());
            };
            let [h0, h1, h2] = refs
                .roots
                .get(&node.states[0])
                .ok_or_else(|| error("missing conv root for commit"))?
                .as_slice()
            else {
                return Err(error("unexpected conv root layout for commit"));
            };
            refs.weights
                .kernels
                .recurrent_pool
                .conv_tree_commit(
                    scope,
                    TreeConvPlan {
                        slots,
                        nodes: budget,
                        channels: conv.channels as usize,
                    },
                    TreeConvCommit {
                        history: [buffer(h0)?, buffer(h1)?, buffer(h2)?],
                        input: buffer(staged)?,
                        accepted_path: buffer(&buffers.accepted_path)?,
                        accepted_len: buffer(&buffers.accepted_len)?,
                    },
                )
                .map_err(error)
        }
        NodeArgs::Delta(delta) => {
            let Some([qkv, beta, alpha]) = buffers.recurrent.delta.get(&index) else {
                return Ok(());
            };
            let [delta_state] = refs
                .roots
                .get(&node.states[0])
                .ok_or_else(|| error("missing delta root for commit"))?
                .as_slice()
            else {
                return Err(error("unexpected delta root layout for commit"));
            };
            let params = delta_params(buffers, node.id)?;
            refs.weights
                .kernels
                .recurrent_pool
                .delta_tree_commit(
                    scope,
                    TreeDeltaPlan {
                        slots,
                        nodes: budget,
                        key_heads: delta.key_heads as usize,
                        value_heads: delta.value_heads as usize,
                        key_run: delta.key_run as usize,
                        dim: delta.key_dim as usize,
                    },
                    TreeDeltaCommit {
                        state: delta_state.buffer(),
                        qkv: buffer(qkv)?,
                        beta: buffer(beta)?,
                        alpha: buffer(alpha)?,
                        parameters: buffer(params)?,
                        accepted_path: buffer(&buffers.accepted_path)?,
                        accepted_len: buffer(&buffers.accepted_len)?,
                    },
                )
                .map_err(error)
        }
        _ => Ok(()),
    }
}

fn record_commit_node(
    scope: &Recording<'_>,
    (index, node, args): (usize, &TensorNode, &NodeArgs),
    refs: &SelfDraftPoolRefs<'_>,
    buffers: &SelfDraftBuffers,
    dims: (usize, usize),
) -> Result<()> {
    match args {
        NodeArgs::Attention { .. } => {
            record_commit_attention(scope, (node, args), refs, buffers, dims)
        }
        NodeArgs::Conv(_) | NodeArgs::Delta(_) => {
            record_commit_recurrent(scope, (index, node, args), refs, buffers, dims)
        }
        _ => Ok(()),
    }
}

fn unpack_tree_output(flat_tree: &[i32], slots: usize, budget: usize) -> Result<UnpackedTree> {
    let lanes = slots * budget;
    let mut tokens = Vec::with_capacity(slots);
    let mut parents = Vec::with_capacity(slots);
    let mut depths = Vec::with_capacity(slots);
    for slot in 0..slots {
        let base = slot * budget;
        tokens.push(
            flat_tree[base..base + budget]
                .iter()
                .map(|&v| u32::try_from(v).map_err(error))
                .collect::<Result<_>>()?,
        );
        parents.push(flat_tree[lanes + base..lanes + base + budget].to_vec());
        depths.push(
            flat_tree[2 * lanes + base..2 * lanes + base + budget]
                .iter()
                .map(|&v| u32::try_from(v).map_err(error))
                .collect::<Result<_>>()?,
        );
    }
    Ok((tokens, parents, depths))
}

fn allocate_self_draft_arena(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    lanes: usize,
) -> Result<ActivationArena> {
    let arena_budget = usize::try_from(device.profile()?.arena_budget_bytes()).map_err(error)?;
    let mut arena = ActivationArena::new_batched_with_dtype(
        device,
        graph,
        lanes,
        arena_budget,
        weights.activation_dtype,
    )?;
    arena.allocate_bridge(
        device,
        ActivationArena::bridge_elements_for(graph, weights, weights.activation_dtype, lanes)?,
    )?;
    Ok(arena)
}

fn build_verify_readout_pair(
    device: &CudaDevice,
    refs: &SelfDraftPoolRefs<'_>,
    hidden: &Allocation<f32>,
    logits: &Allocation<f32>,
    lanes: usize,
) -> Result<(TokenReadout, bool)> {
    let exact_lm_head = refs
        .weights
        .exact_lm_head
        .as_ref()
        .filter(|index| lanes <= LMHEAD_MAX_BATCH_ROWS && matches_hidden_lm_head(refs.graph, index))
        .cloned();
    let uses_exact = exact_lm_head.is_some();
    let readout = if let Some(index) = exact_lm_head {
        TokenReadout::exact_lm_head(device, hidden, lanes, index)?
    } else {
        TokenReadout::new(device, from_ref(logits), lanes, refs.vocab, refs.weights)?
    }
    .ok_or_else(|| Error::unsupported("two-pass self-drafting requires a device token readout"))?;
    Ok((readout, uses_exact))
}

fn capture_verify_pair(
    device: &CudaDevice,
    refs: &mut SelfDraftPoolRefs<'_>,
    arena: &mut ActivationArena,
    buffers: &SelfDraftBuffers,
    (hidden, logits): (&Allocation<f32>, &Allocation<f32>),
    (slots, budget): (usize, usize),
) -> Result<(Graph, Option<Graph>, TokenReadout)> {
    let verify_graph = capture_pass(
        device,
        refs,
        arena,
        buffers,
        (
            slots,
            budget,
            PassKind::Verify {
                include_logits: true,
            },
        ),
    )?;
    let (token_readout, uses_exact) =
        build_verify_readout_pair(device, refs, hidden, logits, slots * budget)?;
    let verify_state_only = if uses_exact {
        Some(capture_pass(
            device,
            refs,
            arena,
            buffers,
            (
                slots,
                budget,
                PassKind::Verify {
                    include_logits: false,
                },
            ),
        )?)
    } else {
        None
    };
    Ok((verify_graph, verify_state_only, token_readout))
}

/// Warm the vendor GEMM shapes a `lanes`-row self-draft graph records, the adapter's included.
fn warm_self_draft_vendor(refs: &mut SelfDraftPoolRefs<'_>, lanes: usize) -> Result<()> {
    let narrows = refs.weights.activation_dtype == ActivationDtype::F32;
    pool_vendor::warm(refs.vendor, refs.graph, refs.weights, lanes)?;
    let rank = refs.draft.adapter.rank;
    let mut lora_shapes = BTreeSet::new();
    for (_, pair) in refs.draft.adapter.iter_pairs() {
        if lora_shapes.insert((pair.in_dim, rank, false)) {
            refs.vendor
                .warm_bf16_buffer(lanes, pair.a.bf16_buffer(), rank, pair.in_dim, false)?;
        }
        if lora_shapes.insert((rank, pair.out_dim, narrows)) {
            refs.vendor.warm_bf16_buffer(
                lanes,
                pair.b.bf16_buffer(),
                pair.out_dim,
                rank,
                narrows,
            )?;
        }
    }
    Ok(())
}

impl SelfDraftGraph {
    /// Allocate the shared arena, buffers, and capture Pass-1, Pass-2, and commit graphs.
    pub(in crate::resident) fn build(
        device: &CudaDevice,
        refs: &mut SelfDraftPoolRefs<'_>,
        slots: usize,
    ) -> Result<Self> {
        let mask_token_id = i32::try_from(
            refs.draft
                .mask_token_id
                .ok_or_else(|| Error::invalid("self-draft package missing resolved mask token"))?,
        )
        .map_err(error)?;
        let budget = refs.draft.tree_budget;
        let lanes = slots
            .checked_mul(budget)
            .ok_or_else(|| Error::invalid("self-draft lane overflow"))?;
        let mut arena = allocate_self_draft_arena(device, refs.graph, refs.weights, lanes)?;
        let buffers = SelfDraftBuffers::allocate(
            device,
            refs.graph,
            refs.weights,
            refs.draft,
            &arena,
            slots,
        )?;
        let mut readout_entries = Vec::new();
        let hidden = take_readout(device, &arena, refs.graph.hidden, &mut readout_entries)?;
        let logits = take_result(&arena, refs.graph.logits)?;
        let readout_refs: Vec<_> = readout_entries
            .iter()
            .map(|(id, out)| (&arena, *id, out))
            .collect();
        let verify_readout = readout_graph(device, refs.weights, &readout_refs)?;
        warm_self_draft_vendor(refs, lanes)?;
        let draft_graph = capture_pass(
            device,
            refs,
            &mut arena,
            &buffers,
            (slots, budget, PassKind::Draft),
        )?;
        let draft_tail_graph = device.tile().capture(|scope| {
            record_draft_tail(
                device,
                scope,
                refs,
                &buffers,
                (&hidden, &logits),
                (slots, budget, refs.vocab, mask_token_id),
            )
        })?;
        let readback_fence = device.tile().capture(|_| Ok(()))?;
        let (verify_graph, verify_state_only, token_readout) = capture_verify_pair(
            device,
            refs,
            &mut arena,
            &buffers,
            (&hidden, &logits),
            (slots, budget),
        )?;
        let node_args = lower_node_args(refs.graph);
        let commit_graph = device.tile().capture(|scope| {
            for (index, (node, args)) in refs.graph.nodes.iter().zip(node_args.iter()).enumerate() {
                if let Some(args) = args {
                    record_commit_node(
                        scope,
                        (index, node, args),
                        refs,
                        &buffers,
                        (slots, budget),
                    )?;
                }
            }
            Ok(())
        })?;
        Ok(Self {
            draft_graph,
            draft_tail_graph,
            verify_graph,
            verify_state_only,
            verify_readout,
            commit_graph,
            readback_fence,
            token_readout,
            tree_readbacks: Readbacks::allocated(device, lanes * TREE_OUT_ARRAYS)?,
            _hidden: hidden,
            _logits: logits,
            slots,
            budget,
            mask_token_id,
            cursors: vec![0; slots],
            pending: vec![0; slots],
            buffers,
            _arena: arena,
        })
    }

    pub(in crate::resident) fn set_cursor(&mut self, slot: usize, rows: usize) -> Result<()> {
        let cursor = self
            .cursors
            .get_mut(slot)
            .ok_or_else(|| Error::invalid("self-draft slot out of bounds"))?;
        *cursor = rows;
        self.pending[slot] = 0;
        Ok(())
    }

    pub(in crate::resident) fn discard(&mut self, slot: usize) {
        if let Some(p) = self.pending.get_mut(slot) {
            *p = 0;
        }
    }

    pub(in crate::resident) fn barrier(&self) -> Result<()> {
        self.commit_graph.drain()
    }

    fn upload_step_inputs(
        &mut self,
        device: &CudaDevice,
        inputs: &[SelfDraftSlotInput],
    ) -> Result<()> {
        let lanes = self.slots * self.budget;
        let mut prefix = vec![-1_i32; self.slots];
        let mut rotary = vec![0_i32; self.slots];
        let mut roots = vec![0_i32; self.slots];
        let mut meta = vec![0_i32; lanes * METADATA_FIELDS];
        for lane in 0..lanes {
            meta[lane * METADATA_FIELDS + 2] = -1;
        }
        for item in inputs {
            if item.slot >= self.slots {
                return Err(Error::invalid("self-draft slot out of range"));
            }
            let p_i32 = i32::try_from(item.prefix_len).map_err(error)?;
            let r_i32 = i32::try_from(item.rotary_base).map_err(error)?;
            let t_i32 = i32::try_from(item.root_token).map_err(error)?;
            prefix[item.slot] = p_i32;
            rotary[item.slot] = r_i32;
            roots[item.slot] = t_i32;
            for n in 0..self.budget {
                let n_i32 = i32::try_from(n).map_err(error)?;
                let base = (item.slot * self.budget + n) * METADATA_FIELDS;
                meta[base] = r_i32 + n_i32;
                meta[base + 1] = if n == 0 { t_i32 } else { self.mask_token_id };
                meta[base + 2] = p_i32 + n_i32;
                meta[base + META_UNUSED_OFFSET] = 0;
            }
            self.pending[item.slot] = self.budget;
        }
        self.buffers
            .upload_prefix
            .copy(device, &self.buffers.prefix_lens, &prefix)?;
        self.buffers
            .upload_rotary
            .copy(device, &self.buffers.rotary_bases, &rotary)?;
        self.buffers
            .upload_roots
            .copy(device, &self.buffers.root_tokens, &roots)?;
        self.buffers
            .upload_draft_meta
            .copy(device, &self.buffers.draft_metadata, &meta)
    }

    /// Execute Pass 1 + tree scorer + Pass 2 on one stream with zero mid-step host sync.
    pub(in crate::resident) async fn run_step_async(
        &mut self,
        device: &CudaDevice,
        inputs: &[SelfDraftSlotInput],
    ) -> Result<SelfDraftStepOutput> {
        if self.pending.iter().any(|&p| p != 0) {
            return Err(Error::invalid("uncommitted self-draft tree step"));
        }
        self.upload_step_inputs(device, inputs)?;
        device.tile().submit(&self.draft_graph)?;
        if let Some(widen) = self.verify_readout.as_ref() {
            device.tile().submit(widen)?;
        }
        device.tile().submit(&self.draft_tail_graph)?;
        let base = if self.token_readout.uses_exact_lm_head() {
            self.verify_state_only
                .as_ref()
                .ok_or_else(|| Error::invariant("self-draft state-only graph missing"))?
        } else {
            &self.verify_graph
        };
        let budget = self.budget;
        let active: Vec<usize> = inputs
            .iter()
            .flat_map(|item| (0..budget).map(move |n| item.slot * budget + n))
            .collect();
        let mut empty_readbacks = Readbacks::default();
        let (_, selected) = self
            .token_readout
            .run_async(
                device,
                base,
                self.verify_readout.as_ref(),
                &mut empty_readbacks,
                &[],
                &active,
            )
            .await?;
        let mut predictions = vec![vec![0_u32; budget]; self.slots];
        for (&row, tok) in active.iter().zip(selected) {
            predictions[row / budget][row % budget] = tok;
        }
        let tree_src = [Some(ReadbackSource::whole(self.buffers.tree_out.clone()))];
        let tree_raw = self
            .tree_readbacks
            .run_async(device, &self.readback_fence, None, &tree_src)
            .await?;
        let flat_tree = tree_raw
            .into_iter()
            .next()
            .ok_or_else(|| Error::invariant("self-draft tree readback missing"))?;
        let (tokens, parents, depths) = unpack_tree_output(&flat_tree, self.slots, budget)?;
        Ok(SelfDraftStepOutput {
            tokens,
            parents,
            depths,
            predictions,
        })
    }

    /// Commit accepted branches for every participating slot in-place.
    pub(in crate::resident) fn commit_many(
        &mut self,
        device: &CudaDevice,
        commits: &[(usize, &[usize])],
    ) -> Result<()> {
        let mut path_buf = vec![0_i32; self.slots * self.budget];
        let mut len_buf = vec![0_i32; self.slots];
        for &(slot, path) in commits {
            if slot >= self.slots || path.is_empty() || path.len() > self.budget {
                return Err(Error::invalid("self-draft commit slot or path length"));
            }
            len_buf[slot] = i32::try_from(path.len()).map_err(error)?;
            for (t, &node) in path.iter().enumerate() {
                path_buf[slot * self.budget + t] = i32::try_from(node).map_err(error)?;
            }
            self.cursors[slot] = self.cursors[slot]
                .checked_add(path.len())
                .ok_or_else(|| Error::invalid("self-draft cursor overflow"))?;
            self.pending[slot] = 0;
        }
        self.buffers
            .upload_path
            .copy(device, &self.buffers.accepted_path, &path_buf)?;
        self.buffers
            .upload_len
            .copy(device, &self.buffers.accepted_len, &len_buf)?;
        device.tile().submit(&self.commit_graph)
    }
}
