//! Host and RTX 5090 parity tests for [`RaggedProgram`] multi-bucket CUDA Graphs.
use crate::buffers::RowMajor;
use crate::constants::{CONV_KERNEL_SIZE, KV_BLOCK_TOKENS};
use crate::device::CudaDevice;
use crate::diagnostics::GraphProfileScope;
use crate::kernel_source::kernels as tile_kernels;
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::launch::ragged_batch::{
    PackedRaggedBuffers, RAGGED_BATCH_INFO_STRIDE, RAGGED_HEADER_WORDS,
    RAGGED_META_POSITION_OFFSET, RAGGED_META_STRIDE, SegmentInput, SegmentRole, pack_into,
};
use crate::mlp::{Matrix, ProjectionWeight};
use crate::resident::narrow_kv::{KvLayout, NarrowCaches, NarrowElement, NarrowState};
use crate::resident::ragged_program::{
    DescriptorLayout, RaggedAttentionInfo, RaggedConfig, RaggedProgram, RaggedStateBinding,
    check_eligible, readout_rungs,
};
use crate::resident::slot_batch::states::SlotStates;
use crate::resident::weights::activation::ActivationDtype;
use crate::resident::{DeviceProgram, ProgramWeights, PromptBoundary, PromptScratchRegistry};
use crate::tuning::resident_gemm::ResidentTuningSession;
use crate::{AttentionProfile, RecurrentProfile};
use infer_core::{Error, ErrorCode, OpId, Result, TensorId};
use infer_ir::{
    DType, DataflowGraph, DeviceTimingMode, StateKind, TensorNode, TensorOp, TensorSpec,
    TensorStorage, ValueHeadOrder,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const HIDDEN: usize = 256;
const MLP_DIM: usize = 256;
const VOCAB: usize = 64;
const ATTN_Q_HEADS: usize = 4;
const ATTN_KV_HEADS: usize = 2;
const ATTN_HEAD_DIM: usize = 128;
const ATTN_Q_WIDTH: usize = ATTN_Q_HEADS * ATTN_HEAD_DIM;
const ATTN_KV_WIDTH: usize = ATTN_KV_HEADS * ATTN_HEAD_DIM;
const ATTN_ROTARY_DIM: usize = 64;
const GDN_KEY_HEADS: usize = 2;
const GDN_VALUE_HEADS: usize = 4;
const GDN_HEAD_DIM: usize = 32;
const GDN_QKV_WIDTH: usize = (2 * GDN_KEY_HEADS + GDN_VALUE_HEADS) * GDN_HEAD_DIM;
const GDN_OUT_WIDTH: usize = GDN_VALUE_HEADS * GDN_HEAD_DIM;
const NORM_EPS: f32 = 1e-6;
const NORM_OFFSET: f32 = 0.0;
const ROPE_THETA: f64 = 10_000.0;
const ROPE_THETA_F32: f32 = 10_000.0;
const POOL_SLOTS: usize = 4;
const SEQ_CAPACITY: usize = 64;
const PAGES_PER_SLOT: usize = SEQ_CAPACITY / KV_BLOCK_TOKENS;
const PHYSICAL_PAGES: usize = 8;
const STATE_BUDGET_BYTES: u64 = 128 * 1024 * 1024;
const MAX_READOUTS: usize = 8;
const BF16_KV_TOL: f32 = 0.03;
const BF16_ACT_TOL: f32 = 0.02;
const FP8_KV_TOL: f32 = 0.04;
const BF16_NVFP4_KV_TOL: f32 = 0.12;
/// F32 batched GEMM vs M=1 GEMV rounding can cross an E2M1 nibble boundary in NVFP4 KV append.
const F32_NVFP4_KV_TOL: f32 = 0.16;
const MIN_ABS_TOL: f32 = 0.01;
const SMALL_BF16_DIM: usize = 64;
const BF16_TILE_Q: usize = 64;
const FP8_TILE_Q: usize = 16;

/// Non-identity shuffled physical page mapping for 4 slots (2 pages per slot, 8 physical pages).
const SLOT_PAGES: [[u32; PAGES_PER_SLOT]; POOL_SLOTS] = [[5, 2], [7, 0], [3, 6], [1, 4]];

struct IdGen {
    tensor: u64,
    op: u64,
}

impl IdGen {
    const fn new() -> Self {
        Self { tensor: 1, op: 1 }
    }

    const fn next_t(&mut self) -> u64 {
        let id = self.tensor;
        self.tensor += 1;
        id
    }

    const fn next_o(&mut self) -> u64 {
        let id = self.op;
        self.op += 1;
        id
    }
}

fn synth_f32(len: usize, salt: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let bucket = u16::try_from((i.wrapping_mul(29).wrapping_add(salt * 17)) % 101)
                .unwrap_or_default();
            (f32::from(bucket) - 50.0) * 0.003
        })
        .collect()
}

fn synth_bf16(len: usize, salt: usize) -> Vec<bf16> {
    synth_f32(len, salt)
        .into_iter()
        .map(bf16::from_f32)
        .collect()
}

fn upload_proj(
    device: &CudaDevice,
    rows: usize,
    cols: usize,
    salt: usize,
) -> Result<ProjectionWeight> {
    Ok(ProjectionWeight::Dense(Matrix::upload(
        device,
        synth_bf16(rows * cols, salt),
        &[rows, cols],
    )?))
}

fn base_weights(activation_dtype: ActivationDtype, kv_element: NarrowElement) -> ProgramWeights {
    ProgramWeights {
        kernels: Arc::new(tile_kernels(0)),
        mrope: false,
        autotune: false,
        resident_tuning: Arc::new(ResidentTuningSession::with_machine_table()),
        chunked_recurrent: false,
        batch_width: 1,
        prefill_width: 1,
        narrow_prefill_width: 0,
        attention_profile: AttentionProfile::Canonical,
        recurrent_profile: RecurrentProfile::F32,
        prompt_boundary: PromptBoundary::SplitsReplay,
        activation_dtype,
        fusion: None,
        kv_scales: BTreeMap::new(),
        kv_element,
        tiling: BTreeMap::new(),
        embeddings: BTreeMap::new(),
        fp8_inputs: BTreeSet::new(),
        input_scales: BTreeMap::new(),
        reencoded_fp4: BTreeSet::new(),
        projections: BTreeMap::new(),
        test_formats: BTreeMap::new(),
        expert_banks: BTreeMap::new(),
        constants: BTreeMap::new(),
        rope_axes: BTreeMap::new(),
        rope_frequencies: BTreeMap::new(),
        ple_staging: None,
        exact_lm_head: None,
        device_timing: DeviceTimingMode::Off,
        graph_profile: None,
        graph_scope: GraphProfileScope::Node,
    }
}

fn push_tensor(
    graph: &mut DataflowGraph,
    id: u64,
    shape: Vec<usize>,
    storage: TensorStorage,
) -> Result<TensorId> {
    let id = TensorId::new(id)?;
    graph.tensors.push(TensorSpec {
        id,
        shape,
        dtype: DType::F32,
        storage,
    });
    Ok(id)
}

fn push_act(graph: &mut DataflowGraph, id: u64, len: usize) -> Result<TensorId> {
    push_tensor(graph, id, vec![len], TensorStorage::Activation)
}

fn push_weight(
    graph: &mut DataflowGraph,
    id: u64,
    shape: Vec<usize>,
    slot: &str,
) -> Result<TensorId> {
    push_tensor(
        graph,
        id,
        shape,
        TensorStorage::Weight { slot: slot.into() },
    )
}

fn push_state(
    graph: &mut DataflowGraph,
    id: u64,
    shape: Vec<usize>,
    kind: StateKind,
) -> Result<TensorId> {
    push_tensor(graph, id, shape, TensorStorage::State { layer: 0, kind })
}

fn push_node(
    graph: &mut DataflowGraph,
    id: u64,
    op: TensorOp,
    inputs: Vec<TensorId>,
    outputs: Vec<TensorId>,
    states: Vec<TensorId>,
) -> Result<()> {
    graph.nodes.push(TensorNode {
        id: OpId::new(id)?,
        layer: Some(0),
        op,
        inputs,
        outputs,
        states,
    });
    Ok(())
}

fn rope_freqs(device: &CudaDevice, rotary_dim: usize) -> Result<Allocation<f32>> {
    let half = rotary_dim / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|i| {
            let exp = f32::from(u16::try_from(i).unwrap_or_default())
                / f32::from(u16::try_from(half).unwrap_or(1));
            ROPE_THETA_F32.powf(-exp)
        })
        .collect();
    device.runtime().upload(freqs)
}

fn unit_norm(device: &CudaDevice, len: usize, salt: usize) -> Result<Allocation<f32>> {
    let vals: Vec<f32> = synth_f32(len, salt).into_iter().map(|v| 1.0 + v).collect();
    device.runtime().upload(vals)
}

fn add_norm(
    device: &CudaDevice,
    graph: &mut DataflowGraph,
    weights: &mut ProgramWeights,
    ids: &mut IdGen,
    input: TensorId,
    (slot, salt): (&str, usize),
) -> Result<TensorId> {
    let nw = push_weight(graph, ids.next_t(), vec![HIDDEN], slot)?;
    let out = push_act(graph, ids.next_t(), HIDDEN)?;
    weights
        .constants
        .insert(nw, unit_norm(device, HIDDEN, salt)?);
    let op = TensorOp::Norm {
        epsilon: NORM_EPS,
        offset: NORM_OFFSET,
        head_dim: HIDDEN,
    };
    push_node(graph, ids.next_o(), op, vec![input, nw], vec![out], vec![])?;
    Ok(out)
}

fn add_linear(
    device: &CudaDevice,
    graph: &mut DataflowGraph,
    weights: &mut ProgramWeights,
    ids: &mut IdGen,
    input: TensorId,
    (rows, cols): (usize, usize),
    (slot, salt): (&str, usize),
) -> Result<TensorId> {
    let w = push_weight(graph, ids.next_t(), vec![rows, cols], slot)?;
    let out = push_act(graph, ids.next_t(), rows)?;
    weights
        .projections
        .insert(w, upload_proj(device, rows, cols, salt)?);
    push_node(
        graph,
        ids.next_o(),
        TensorOp::Linear,
        vec![input, w],
        vec![out],
        vec![],
    )?;
    Ok(out)
}

fn add_head_norm(
    device: &CudaDevice,
    graph: &mut DataflowGraph,
    weights: &mut ProgramWeights,
    ids: &mut IdGen,
    input: TensorId,
    width: usize,
    (slot, salt): (&str, usize),
) -> Result<TensorId> {
    let nw = push_weight(graph, ids.next_t(), vec![ATTN_HEAD_DIM], slot)?;
    let out = push_act(graph, ids.next_t(), width)?;
    weights
        .constants
        .insert(nw, unit_norm(device, ATTN_HEAD_DIM, salt)?);
    let op = TensorOp::Norm {
        epsilon: NORM_EPS,
        offset: NORM_OFFSET,
        head_dim: ATTN_HEAD_DIM,
    };
    push_node(graph, ids.next_o(), op, vec![input, nw], vec![out], vec![])?;
    Ok(out)
}

fn add_rope(
    device: &CudaDevice,
    graph: &mut DataflowGraph,
    weights: &mut ProgramWeights,
    ids: &mut IdGen,
    input: TensorId,
    heads: usize,
) -> Result<TensorId> {
    let out = push_act(graph, ids.next_t(), heads * ATTN_HEAD_DIM)?;
    let op_id = ids.next_o();
    weights
        .rope_frequencies
        .insert(OpId::new(op_id)?, rope_freqs(device, ATTN_ROTARY_DIM)?);
    let op = TensorOp::Rope {
        heads,
        head_dim: ATTN_HEAD_DIM,
        rotary_dim: ATTN_ROTARY_DIM,
        theta: ROPE_THETA,
    };
    push_node(graph, op_id, op, vec![input], vec![out], vec![])?;
    Ok(out)
}

struct ModelFixture {
    graph: DataflowGraph,
    weights: ProgramWeights,
    kv_state_ids: Vec<TensorId>,
    conv_state_id: Option<TensorId>,
    delta_state_id: Option<TensorId>,
}

fn add_qk_norm_rope(
    device: &CudaDevice,
    graph: &mut DataflowGraph,
    weights: &mut ProgramWeights,
    ids: &mut IdGen,
    (q_raw, k_raw): (TensorId, TensorId),
    salt: usize,
) -> Result<(TensorId, TensorId)> {
    let q_norm = add_head_norm(
        device,
        graph,
        weights,
        ids,
        q_raw,
        ATTN_Q_WIDTH,
        ("q_norm", salt),
    )?;
    let k_norm = add_head_norm(
        device,
        graph,
        weights,
        ids,
        k_raw,
        ATTN_KV_WIDTH,
        ("k_norm", salt + 1),
    )?;
    let q_rope = add_rope(device, graph, weights, ids, q_norm, ATTN_Q_HEADS)?;
    let k_rope = add_rope(device, graph, weights, ids, k_norm, ATTN_KV_HEADS)?;
    Ok((q_rope, k_rope))
}

fn append_attention_block(
    device: &CudaDevice,
    graph: &mut DataflowGraph,
    weights: &mut ProgramWeights,
    ids: &mut IdGen,
    input: TensorId,
    (scales, salt): ([f32; 2], usize),
) -> Result<(TensorId, TensorId)> {
    let normed = add_norm(device, graph, weights, ids, input, ("attn_norm", salt))?;
    let q_raw = add_linear(
        device,
        graph,
        weights,
        ids,
        normed,
        (ATTN_Q_WIDTH, HIDDEN),
        ("wq", salt + 1),
    )?;
    let k_raw = add_linear(
        device,
        graph,
        weights,
        ids,
        normed,
        (ATTN_KV_WIDTH, HIDDEN),
        ("wk", salt + 2),
    )?;
    let v = add_linear(
        device,
        graph,
        weights,
        ids,
        normed,
        (ATTN_KV_WIDTH, HIDDEN),
        ("wv", salt + 3),
    )?;
    let (q_rope, k_rope) = add_qk_norm_rope(device, graph, weights, ids, (q_raw, k_raw), salt + 5)?;
    let kv_state = push_state(
        graph,
        ids.next_t(),
        vec![SEQ_CAPACITY, ATTN_KV_WIDTH],
        StateKind::AttentionKv,
    )?;
    weights.kv_scales.insert(kv_state, scales);
    let attn_out = push_act(graph, ids.next_t(), ATTN_Q_WIDTH)?;
    let op = TensorOp::Attention {
        query_heads: ATTN_Q_HEADS,
        kv_heads: ATTN_KV_HEADS,
        head_dim: ATTN_HEAD_DIM,
        window: None,
        bias: None,
        sinks: false,
        bidirectional: false,
        scale: None,
        sparse: None,
    };
    push_node(
        graph,
        ids.next_o(),
        op,
        vec![q_rope, k_rope, v],
        vec![attn_out],
        vec![kv_state],
    )?;
    let projected = add_linear(
        device,
        graph,
        weights,
        ids,
        attn_out,
        (HIDDEN, ATTN_Q_WIDTH),
        ("wo", salt + 4),
    )?;
    let out = push_act(graph, ids.next_t(), HIDDEN)?;
    push_node(
        graph,
        ids.next_o(),
        TensorOp::Add,
        vec![input, projected],
        vec![out],
        vec![],
    )?;
    Ok((out, kv_state))
}

fn append_mlp_block(
    device: &CudaDevice,
    graph: &mut DataflowGraph,
    weights: &mut ProgramWeights,
    ids: &mut IdGen,
    input: TensorId,
    (prefix, salt): (&str, usize),
) -> Result<TensorId> {
    let norm_slot = format!("{prefix}_mlp_norm");
    let gate_slot = format!("{prefix}_wgate");
    let up_slot = format!("{prefix}_wup");
    let down_slot = format!("{prefix}_wdown");
    let normed = add_norm(device, graph, weights, ids, input, (&norm_slot, salt))?;
    let gate = add_linear(
        device,
        graph,
        weights,
        ids,
        normed,
        (MLP_DIM, HIDDEN),
        (&gate_slot, salt + 1),
    )?;
    let up = add_linear(
        device,
        graph,
        weights,
        ids,
        normed,
        (MLP_DIM, HIDDEN),
        (&up_slot, salt + 2),
    )?;
    let act = push_act(graph, ids.next_t(), MLP_DIM)?;
    let prod = push_act(graph, ids.next_t(), MLP_DIM)?;
    push_node(
        graph,
        ids.next_o(),
        TensorOp::Silu,
        vec![gate],
        vec![act],
        vec![],
    )?;
    push_node(
        graph,
        ids.next_o(),
        TensorOp::Multiply,
        vec![act, up],
        vec![prod],
        vec![],
    )?;
    let down = add_linear(
        device,
        graph,
        weights,
        ids,
        prod,
        (HIDDEN, MLP_DIM),
        (&down_slot, salt + 3),
    )?;
    let out = push_act(graph, ids.next_t(), HIDDEN)?;
    push_node(
        graph,
        ids.next_o(),
        TensorOp::Add,
        vec![input, down],
        vec![out],
        vec![],
    )?;
    Ok(out)
}

fn add_gdn_conv(
    device: &CudaDevice,
    graph: &mut DataflowGraph,
    weights: &mut ProgramWeights,
    ids: &mut IdGen,
    qkv: TensorId,
    salt: usize,
) -> Result<(TensorId, TensorId)> {
    let conv_w = push_weight(
        graph,
        ids.next_t(),
        vec![GDN_QKV_WIDTH, CONV_KERNEL_SIZE],
        "conv_w",
    )?;
    weights.constants.insert(
        conv_w,
        device
            .runtime()
            .upload(synth_f32(GDN_QKV_WIDTH * CONV_KERNEL_SIZE, salt))?,
    );
    let conv_state = push_state(
        graph,
        ids.next_t(),
        vec![GDN_QKV_WIDTH, CONV_KERNEL_SIZE],
        StateKind::Conv,
    )?;
    let conv_out = push_act(graph, ids.next_t(), GDN_QKV_WIDTH)?;
    let conv_op = TensorOp::Conv {
        channels: GDN_QKV_WIDTH,
        kernel: CONV_KERNEL_SIZE,
    };
    push_node(
        graph,
        ids.next_o(),
        conv_op,
        vec![qkv, conv_w],
        vec![conv_out],
        vec![conv_state],
    )?;
    Ok((conv_out, conv_state))
}

fn append_gdn_block(
    device: &CudaDevice,
    graph: &mut DataflowGraph,
    weights: &mut ProgramWeights,
    ids: &mut IdGen,
    input: TensorId,
    salt: usize,
) -> Result<(TensorId, TensorId, TensorId)> {
    let normed = add_norm(device, graph, weights, ids, input, ("gdn_norm", salt))?;
    let qkv = add_linear(
        device,
        graph,
        weights,
        ids,
        normed,
        (GDN_QKV_WIDTH, HIDDEN),
        ("gdn_qkv", salt + 1),
    )?;
    let beta = add_linear(
        device,
        graph,
        weights,
        ids,
        normed,
        (GDN_VALUE_HEADS, HIDDEN),
        ("gdn_beta", salt + 2),
    )?;
    let alpha = add_linear(
        device,
        graph,
        weights,
        ids,
        normed,
        (GDN_VALUE_HEADS, HIDDEN),
        ("gdn_alpha", salt + 3),
    )?;
    let (conv_out, conv_state) = add_gdn_conv(device, graph, weights, ids, qkv, salt + 4)?;
    let decay = push_weight(graph, ids.next_t(), vec![GDN_VALUE_HEADS], "gdn_decay")?;
    let bias = push_weight(graph, ids.next_t(), vec![GDN_VALUE_HEADS], "gdn_bias")?;
    weights.constants.insert(
        decay,
        device.runtime().upload(vec![-0.4, -0.2, -0.6, -0.3])?,
    );
    weights
        .constants
        .insert(bias, device.runtime().upload(vec![0.1, -0.1, 0.2, 0.0])?);
    let delta_state = push_state(
        graph,
        ids.next_t(),
        vec![GDN_VALUE_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM],
        StateKind::LinearAttention,
    )?;
    let delta_out = push_act(graph, ids.next_t(), GDN_OUT_WIDTH)?;
    let delta_op = TensorOp::Delta {
        key_heads: GDN_KEY_HEADS,
        value_heads: GDN_VALUE_HEADS,
        key_dim: GDN_HEAD_DIM,
        value_dim: GDN_HEAD_DIM,
        value_order: ValueHeadOrder::Grouped,
    };
    push_node(
        graph,
        ids.next_o(),
        delta_op,
        vec![conv_out, beta, alpha, decay, bias],
        vec![delta_out],
        vec![delta_state],
    )?;
    let proj = add_linear(
        device,
        graph,
        weights,
        ids,
        delta_out,
        (HIDDEN, GDN_OUT_WIDTH),
        ("gdn_out", salt + 5),
    )?;
    let out = push_act(graph, ids.next_t(), HIDDEN)?;
    push_node(
        graph,
        ids.next_o(),
        TensorOp::Add,
        vec![input, proj],
        vec![out],
        vec![],
    )?;
    Ok((out, conv_state, delta_state))
}

fn build_fixture(
    device: &CudaDevice,
    activation_dtype: ActivationDtype,
    kv_element: NarrowElement,
    kv_scales: [f32; 2],
    hybrid: bool,
) -> Result<ModelFixture> {
    let mut graph = DataflowGraph::default();
    let mut weights = base_weights(activation_dtype, kv_element);
    let mut ids = IdGen::new();
    let emb_w = push_weight(&mut graph, ids.next_t(), vec![VOCAB, HIDDEN], "embed")?;
    let h0 = push_act(&mut graph, ids.next_t(), HIDDEN)?;
    weights.embeddings.insert(
        emb_w,
        device.runtime().upload(synth_bf16(VOCAB * HIDDEN, 1))?,
    );
    push_node(
        &mut graph,
        ids.next_o(),
        TensorOp::Embedding,
        vec![emb_w],
        vec![h0],
        vec![],
    )?;
    let (mut cur, conv_state_id, delta_state_id) = if hybrid {
        let (gdn, conv_id, delta_id) =
            append_gdn_block(device, &mut graph, &mut weights, &mut ids, h0, 10)?;
        let after_mlp =
            append_mlp_block(device, &mut graph, &mut weights, &mut ids, gdn, ("l0", 20))?;
        (after_mlp, Some(conv_id), Some(delta_id))
    } else {
        (h0, None, None)
    };
    let (attn, kv_id) = append_attention_block(
        device,
        &mut graph,
        &mut weights,
        &mut ids,
        cur,
        (kv_scales, 30),
    )?;
    cur = append_mlp_block(device, &mut graph, &mut weights, &mut ids, attn, ("l1", 40))?;
    let hidden_out = add_norm(
        device,
        &mut graph,
        &mut weights,
        &mut ids,
        cur,
        ("final_norm", 50),
    )?;
    let logits = add_linear(
        device,
        &mut graph,
        &mut weights,
        &mut ids,
        hidden_out,
        (VOCAB, HIDDEN),
        ("lm_head", 51),
    )?;
    graph.hidden = Some(hidden_out);
    graph.logits = Some(logits);
    Ok(ModelFixture {
        graph,
        weights,
        kv_state_ids: vec![kv_id],
        conv_state_id,
        delta_state_id,
    })
}

fn allocate_pool_kv(
    device: &CudaDevice,
    kv_state_ids: &[TensorId],
    element: NarrowElement,
) -> Result<NarrowCaches> {
    let mut caches = NarrowCaches::new();
    let layout = KvLayout {
        heads: ATTN_KV_HEADS,
        rows: PHYSICAL_PAGES * KV_BLOCK_TOKENS,
        dim: ATTN_HEAD_DIM,
    };
    for &id in kv_state_ids {
        caches.insert(id, NarrowState::zeros(device, layout, element)?);
    }
    Ok(caches)
}

fn upload_table(device: &CudaDevice) -> Result<Allocation<i32>> {
    let mut flat = Vec::with_capacity(POOL_SLOTS * PAGES_PER_SLOT);
    for row in SLOT_PAGES {
        for page in row {
            flat.push(i32::try_from(page).unwrap_or(0));
        }
    }
    device.runtime().upload(flat)
}

fn assert_logits_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length mismatch");
    let peak = expected.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let limit = MIN_ABS_TOL.max(tol * peak);
    for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && e.is_finite(),
            "{label}[{idx}] non-finite: {a} vs {e}"
        );
        let err = (a - e).abs();
        assert!(
            err <= limit,
            "{label}[{idx}] {a} vs {e} (err={err}, limit={limit})"
        );
    }
}

fn run_ref_tokens(prog: &mut DeviceProgram, tokens: &[u32], start: usize) -> Result<Vec<Vec<f32>>> {
    let mut rows = Vec::with_capacity(tokens.len());
    for (offset, &tok) in tokens.iter().enumerate() {
        let (_, logits) = prog.step(tok, start + offset, start + offset, None, true)?;
        rows.push(logits);
    }
    Ok(rows)
}

fn snapshot_slot_f32(
    device: &CudaDevice,
    states: &SlotStates,
    state_id: TensorId,
    slot: usize,
) -> Result<Vec<Vec<f32>>> {
    let lane = states.lane(slot)?;
    let tensors = lane
        .get(&state_id)
        .ok_or_else(|| Error::invalid("missing state id"))?;
    let mut out = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        out.push(device.runtime().read(tensor.f32()?.memory())?);
    }
    Ok(out)
}

fn assert_bits_eq(actual: &[Vec<f32>], expected: &[Vec<f32>], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} tensor count");
    for (ti, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.len(), e.len(), "{label}[{ti}] len");
        for (i, (&av, &ev)) in a.iter().zip(e).enumerate() {
            assert_eq!(
                av.to_bits(),
                ev.to_bits(),
                "{label}[{ti}][{i}]: {av} != {ev}"
            );
        }
    }
}

struct TestHarness {
    ragged: RaggedProgram,
    refs: Vec<DeviceProgram>,
    roots: SlotStates,
    fixture: ModelFixture,
    _kv: NarrowCaches,
    _table: Allocation<i32>,
}

fn make_seg<'a>(
    slot_id: u32,
    role: SegmentRole,
    tokens: &'a [u32],
    rotary_positions: &'a [u32],
    readout_count: usize,
    kv_len: usize,
) -> SegmentInput<'a> {
    SegmentInput {
        slot_id,
        role,
        tokens,
        rotary_positions,
        readout_count,
        kv_len,
        pages: &SLOT_PAGES[usize::try_from(slot_id).unwrap_or(0)],
    }
}

fn setup_harness(
    device: &CudaDevice,
    act_dtype: ActivationDtype,
    kv_element: NarrowElement,
    kv_scales: [f32; 2],
    hybrid: bool,
    buckets: Vec<usize>,
) -> Result<TestHarness> {
    let fixture = build_fixture(device, act_dtype, kv_element, kv_scales, hybrid)?;
    let kv_caches = allocate_pool_kv(device, &fixture.kv_state_ids, kv_element)?;
    let table_alloc = upload_table(device)?;
    let roots = SlotStates::allocate(
        device,
        &fixture.graph,
        &fixture.weights,
        (POOL_SLOTS, SEQ_CAPACITY),
        None,
        STATE_BUDGET_BYTES,
    )?;
    let binding = RaggedStateBinding {
        slots: POOL_SLOTS,
        capacity: SEQ_CAPACITY,
        table_root: RowMajor::new(table_alloc.buffer(), POOL_SLOTS, PAGES_PER_SLOT)?,
        kv_caches: &kv_caches,
        recurrent_roots: &roots.roots,
    };
    let config = RaggedConfig {
        buckets,
        max_segments: POOL_SLOTS,
        max_readouts: MAX_READOUTS,
        max_kv_pages: PHYSICAL_PAGES,
        hidden: HIDDEN,
        vocabulary: VOCAB,
    };
    let ragged = RaggedProgram::new(device, &fixture.graph, &fixture.weights, &binding, &config)?;
    let refs: Vec<DeviceProgram> = (0..3)
        .map(|_| {
            DeviceProgram::new(
                device,
                &fixture.graph,
                &fixture.weights,
                &PromptScratchRegistry::default(),
                SEQ_CAPACITY,
                HIDDEN,
                VOCAB,
            )
        })
        .collect::<Result<_>>()?;
    Ok(TestHarness {
        ragged,
        refs,
        roots,
        fixture,
        _kv: kv_caches,
        _table: table_alloc,
    })
}

fn check_mixed_step(
    device: &CudaDevice,
    h: &mut TestHarness,
    packed: &mut PackedRaggedBuffers,
    (s0, s1, s2_prefix, s2_verify): (&[u32], &[u32], &[u32], &[u32]),
    (p0, p1, p2): (usize, usize, usize),
    (tol, label): (f32, &str),
) -> Result<()> {
    let r0 = run_ref_tokens(&mut h.refs[0], s0, p0)?;
    let r1 = run_ref_tokens(&mut h.refs[1], s1, p1)?;
    let mut verify_ref = DeviceProgram::new(
        device,
        &h.fixture.graph,
        &h.fixture.weights,
        &PromptScratchRegistry::default(),
        SEQ_CAPACITY,
        HIDDEN,
        VOCAB,
    )?;
    let _ = run_ref_tokens(&mut verify_ref, s2_prefix, 0)?;
    let r2 = run_ref_tokens(&mut verify_ref, s2_verify, p2)?;
    let pos0: Vec<u32> = (p0..p0 + s0.len())
        .map(|v| u32::try_from(v).unwrap_or(0))
        .collect();
    let pos1: Vec<u32> = (p1..p1 + s1.len())
        .map(|v| u32::try_from(v).unwrap_or(0))
        .collect();
    let pos2: Vec<u32> = (p2..p2 + s2_verify.len())
        .map(|v| u32::try_from(v).unwrap_or(0))
        .collect();
    let segs = [
        make_seg(0, SegmentRole::Prefill, s0, &pos0, 1, p0 + s0.len()),
        make_seg(1, SegmentRole::Decode, s1, &pos1, 1, p1 + s1.len()),
        make_seg(
            2,
            SegmentRole::Verify,
            s2_verify,
            &pos2,
            s2_verify.len(),
            p2 + s2_verify.len(),
        ),
    ];
    pack_into(&segs, h.ragged.geometry_for(16)?, packed)?;
    let out = h.ragged.execute(device, packed)?;
    assert_logits_close(
        &out[..VOCAB],
        &r0[r0.len() - 1],
        tol,
        &format!("{label} s0"),
    );
    assert_logits_close(&out[VOCAB..2 * VOCAB], &r1[0], tol, &format!("{label} s1"));
    for (vi, want) in r2.iter().enumerate() {
        let slice = &out[(2 + vi) * VOCAB..(3 + vi) * VOCAB];
        assert_logits_close(slice, want, tol, &format!("{label} s2 v{vi}"));
    }
    Ok(())
}

fn check_decode_step(
    device: &CudaDevice,
    h: &mut TestHarness,
    packed: &mut PackedRaggedBuffers,
    tokens: [u32; 3],
    positions: [usize; 3],
    (tol, label): (f32, &str),
) -> Result<()> {
    let r0 = run_ref_tokens(&mut h.refs[0], &[tokens[0]], positions[0])?;
    let r1 = run_ref_tokens(&mut h.refs[1], &[tokens[1]], positions[1])?;
    let r2 = run_ref_tokens(&mut h.refs[2], &[tokens[2]], positions[2])?;
    let pos: [u32; 3] = positions.map(|p| u32::try_from(p).unwrap_or(0));
    let segs = [
        make_seg(
            0,
            SegmentRole::Decode,
            &tokens[0..1],
            &pos[0..1],
            1,
            positions[0] + 1,
        ),
        make_seg(
            1,
            SegmentRole::Decode,
            &tokens[1..2],
            &pos[1..2],
            1,
            positions[1] + 1,
        ),
        make_seg(
            2,
            SegmentRole::Decode,
            &tokens[2..3],
            &pos[2..3],
            1,
            positions[2] + 1,
        ),
    ];
    pack_into(&segs, h.ragged.geometry_for(16)?, packed)?;
    let out = h.ragged.execute(device, packed)?;
    assert_logits_close(&out[..VOCAB], &r0[0], tol, &format!("{label} s0"));
    assert_logits_close(&out[VOCAB..2 * VOCAB], &r1[0], tol, &format!("{label} s1"));
    assert_logits_close(
        &out[2 * VOCAB..3 * VOCAB],
        &r2[0],
        tol,
        &format!("{label} s2"),
    );
    Ok(())
}

fn run_attention_case(
    device: &CudaDevice,
    act_dtype: ActivationDtype,
    kv_element: NarrowElement,
    kv_scales: [f32; 2],
    tol: f32,
    label: &str,
) -> Result<()> {
    let mut h = setup_harness(
        device,
        act_dtype,
        kv_element,
        kv_scales,
        false,
        vec![16, 32],
    )?;
    let mut packed = PackedRaggedBuffers::default();
    let (s0_p1, s1_p1, s2_p1) = ([2u32, 5, 9, 14, 21], [7u32, 11, 13, 19], [3u32, 8, 12]);
    let r0_p1 = run_ref_tokens(&mut h.refs[0], &s0_p1, 0)?;
    let r1_p1 = run_ref_tokens(&mut h.refs[1], &s1_p1, 0)?;
    let r2_p1 = run_ref_tokens(&mut h.refs[2], &s2_p1, 0)?;
    let segs1 = [
        make_seg(0, SegmentRole::Prefill, &s0_p1, &[0, 1, 2, 3, 4], 1, 5),
        make_seg(1, SegmentRole::Prefill, &s1_p1, &[0, 1, 2, 3], 1, 4),
        make_seg(2, SegmentRole::Prefill, &s2_p1, &[0, 1, 2], 1, 3),
    ];
    pack_into(&segs1, h.ragged.geometry_for(16)?, &mut packed)?;
    let out1 = h.ragged.execute(device, &packed)?;
    assert_logits_close(&out1[..VOCAB], &r0_p1[4], tol, &format!("{label} step1 s0"));
    assert_logits_close(
        &out1[VOCAB..2 * VOCAB],
        &r1_p1[3],
        tol,
        &format!("{label} step1 s1"),
    );
    assert_logits_close(
        &out1[2 * VOCAB..3 * VOCAB],
        &r2_p1[2],
        tol,
        &format!("{label} step1 s2"),
    );

    check_mixed_step(
        device,
        &mut h,
        &mut packed,
        (&[25, 30, 35], &[22], &s2_p1, &[40, 41, 42]),
        (5, 4, 3),
        (tol, &format!("{label} step2")),
    )?;
    check_decode_step(
        device,
        &mut h,
        &mut packed,
        [44, 45, 46],
        [8, 5, 3],
        (tol, &format!("{label} step3")),
    )?;

    let s0_p4: Vec<u32> = (10..20).collect();
    let s1_p4: Vec<u32> = (20..28).collect();
    let p0_4: Vec<u32> = (9..19).collect();
    let p1_4: Vec<u32> = (6..14).collect();
    let r0_p4 = run_ref_tokens(&mut h.refs[0], &s0_p4, 9)?;
    let r1_p4 = run_ref_tokens(&mut h.refs[1], &s1_p4, 6)?;
    let segs4 = [
        make_seg(0, SegmentRole::Prefill, &s0_p4, &p0_4, 1, 19),
        make_seg(1, SegmentRole::Prefill, &s1_p4, &p1_4, 1, 14),
    ];
    pack_into(&segs4, h.ragged.geometry_for(32)?, &mut packed)?;
    let out4 = h.ragged.execute(device, &packed)?;
    assert_logits_close(&out4[..VOCAB], &r0_p4[9], tol, &format!("{label} step4 s0"));
    assert_logits_close(
        &out4[VOCAB..2 * VOCAB],
        &r1_p4[7],
        tol,
        &format!("{label} step4 s1"),
    );
    check_readout_free_and_validation(device, &mut h, &mut packed, tol, label)
}

fn check_readout_free_and_validation(
    device: &CudaDevice,
    h: &mut TestHarness,
    packed: &mut PackedRaggedBuffers,
    tol: f32,
    label: &str,
) -> Result<()> {
    let s0_p5 = [3u32, 4];
    let _ = run_ref_tokens(&mut h.refs[0], &s0_p5, 19)?;
    let segs5 = [make_seg(0, SegmentRole::Prefill, &s0_p5, &[19, 20], 0, 21)];
    pack_into(&segs5, h.ragged.geometry_for(16)?, packed)?;
    let out5 = h.ragged.execute(device, packed)?;
    assert!(
        out5.is_empty(),
        "{label} readout_count=0 must return empty vec"
    );
    let greedy5 = h.ragged.execute_greedy(device, packed)?;
    assert!(
        greedy5.is_empty(),
        "{label} greedy readout_count=0 must return empty vec"
    );

    let mut bad_batch_info = packed.clone();
    bad_batch_info.batch_info.pop();
    assert!(
        h.ragged.execute(device, &bad_batch_info).is_err(),
        "{label} truncated batch_info must be rejected"
    );
    let mut bad_row_meta = packed.clone();
    bad_row_meta.row_meta.truncate(4);
    assert!(
        h.ragged.execute(device, &bad_row_meta).is_err(),
        "{label} truncated row_meta must be rejected"
    );

    let r0_p6 = run_ref_tokens(&mut h.refs[0], &[7], 21)?;
    let segs6 = [make_seg(0, SegmentRole::Decode, &[7], &[21], 1, 22)];
    pack_into(&segs6, h.ragged.geometry_for(16)?, packed)?;
    let out6 = h.ragged.execute(device, packed)?;
    assert_logits_close(&out6[..VOCAB], &r0_p6[0], tol, &format!("{label} step6 s0"));

    // Verify segment leaves KV/recurrent positions unchanged so execute and execute_greedy
    // evaluate identical inputs across multiple readout rows.
    let segs7 = [
        make_seg(0, SegmentRole::Verify, &[9, 11], &[22, 23], 2, 24),
        make_seg(1, SegmentRole::Verify, &[13], &[14], 1, 15),
    ];
    pack_into(&segs7, h.ragged.geometry_for(16)?, packed)?;
    let out7 = h.ragged.execute(device, packed)?;
    let greedy7 = h.ragged.execute_greedy(device, packed)?;
    assert_eq!(greedy7.len(), 3, "{label} step7 greedy row count");
    for row in 0..3 {
        let slice = &out7[row * VOCAB..(row + 1) * VOCAB];
        let expected = slice
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| u32::try_from(idx).unwrap_or(u32::MAX))
            .ok_or_else(|| Error::invariant("empty logits row"))?;
        assert_eq!(
            greedy7[row], expected,
            "{label} step7 greedy mismatch row {row}"
        );
    }
    Ok(())
}

fn run_hybrid_case(
    device: &CudaDevice,
    act_dtype: ActivationDtype,
    tol: f32,
    label: &str,
) -> Result<()> {
    let mut h = setup_harness(
        device,
        act_dtype,
        NarrowElement::Bf16,
        [1.0, 1.0],
        true,
        vec![16],
    )?;
    let conv_id = h
        .fixture
        .conv_state_id
        .ok_or_else(|| Error::invalid("conv id"))?;
    let delta_id = h
        .fixture
        .delta_state_id
        .ok_or_else(|| Error::invalid("delta id"))?;
    let mut packed = PackedRaggedBuffers::default();
    let (s0_p1, s1_p1, s2_p1) = ([4u32, 8, 15, 16], [2u32, 7, 11], [1u32, 5]);
    let _ = run_ref_tokens(&mut h.refs[0], &s0_p1, 0)?;
    let _ = run_ref_tokens(&mut h.refs[1], &s1_p1, 0)?;
    let _ = run_ref_tokens(&mut h.refs[2], &s2_p1, 0)?;
    let segs1 = [
        make_seg(0, SegmentRole::Prefill, &s0_p1, &[0, 1, 2, 3], 1, 4),
        make_seg(1, SegmentRole::Prefill, &s1_p1, &[0, 1, 2], 1, 3),
        make_seg(2, SegmentRole::Prefill, &s2_p1, &[0, 1], 1, 2),
    ];
    pack_into(&segs1, h.ragged.geometry_for(16)?, &mut packed)?;
    let _ = h.ragged.execute(device, &packed)?;

    let s2_conv_before = snapshot_slot_f32(device, &h.roots, conv_id, 2)?;
    let s2_delta_before = snapshot_slot_f32(device, &h.roots, delta_id, 2)?;
    check_mixed_step(
        device,
        &mut h,
        &mut packed,
        (&[23, 42, 12], &[19], &s2_p1, &[31, 32, 33]),
        (4, 3, 2),
        (tol, &format!("{label} step2")),
    )?;
    let s2_conv_after = snapshot_slot_f32(device, &h.roots, conv_id, 2)?;
    let s2_delta_after = snapshot_slot_f32(device, &h.roots, delta_id, 2)?;
    assert_bits_eq(
        &s2_conv_after,
        &s2_conv_before,
        &format!("{label} conv immutable"),
    );
    assert_bits_eq(
        &s2_delta_after,
        &s2_delta_before,
        &format!("{label} delta immutable"),
    );
    check_decode_step(
        device,
        &mut h,
        &mut packed,
        [50, 51, 52],
        [7, 4, 2],
        (tol, &format!("{label} step3")),
    )?;
    let segs_verify = [
        make_seg(0, SegmentRole::Verify, &[60, 61], &[8, 9], 2, 10),
        make_seg(1, SegmentRole::Verify, &[62], &[5], 1, 6),
    ];
    pack_into(&segs_verify, h.ragged.geometry_for(16)?, &mut packed)?;
    let logits_v = h.ragged.execute(device, &packed)?;
    let greedy_v = h.ragged.execute_greedy(device, &packed)?;
    assert_eq!(greedy_v.len(), 3, "{label} hybrid greedy row count");
    for row in 0..3 {
        let slice = &logits_v[row * VOCAB..(row + 1) * VOCAB];
        let expected = slice
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| u32::try_from(idx).unwrap_or(u32::MAX))
            .ok_or_else(|| Error::invariant("empty hybrid logits row"))?;
        assert_eq!(
            greedy_v[row], expected,
            "{label} hybrid greedy mismatch row {row}"
        );
    }
    Ok(())
}

#[test]
fn readout_rungs_forms_power_of_two_ladder() {
    assert_eq!(readout_rungs(0), [] as [usize; 0]);
    assert_eq!(readout_rungs(1), vec![1]);
    assert_eq!(readout_rungs(2), vec![1, 2]);
    assert_eq!(readout_rungs(6), vec![1, 2, 4, 6]);
    assert_eq!(readout_rungs(8), vec![1, 2, 4, 8]);
}

#[test]
fn descriptor_layout_packs_all_arrays_without_overlap() -> Result<()> {
    let config = RaggedConfig {
        buckets: vec![16, 64],
        max_segments: 4,
        max_readouts: 12,
        max_kv_pages: 10,
        hidden: HIDDEN,
        vocabulary: VOCAB,
    };
    let bf16_layout = DescriptorLayout::new(
        &config,
        RaggedAttentionInfo {
            has_attention: true,
            group_size: 4,
            cta_tile_q: BF16_TILE_Q,
            max_q_width: ATTN_Q_WIDTH,
            max_kv_width: ATTN_KV_WIDTH,
            uses_nvfp4_kv: false,
        },
    )?;
    assert_eq!(bf16_layout.header.offset, 0);
    assert_eq!(bf16_layout.header.len, RAGGED_HEADER_WORDS);
    assert_eq!(
        bf16_layout.row_meta.len,
        64 * RAGGED_META_STRIDE + RAGGED_META_POSITION_OFFSET
    );
    assert_eq!(bf16_layout.batch_info.len, 4 * RAGGED_BATCH_INFO_STRIDE);
    assert_eq!(bf16_layout.readout_rows.len, 12);
    assert_eq!(
        bf16_layout.max_ctas,
        (64 * 4usize).div_ceil(BF16_TILE_Q) + 4
    );
    let spans = [
        bf16_layout.header,
        bf16_layout.row_meta,
        bf16_layout.batch_info,
        bf16_layout.readout_rows,
        bf16_layout.q_indptr,
        bf16_layout.kv_indptr,
        bf16_layout.kv_indices,
        bf16_layout.kv_last_page_len,
        bf16_layout.kv_len_arr,
        bf16_layout.request_indices,
        bf16_layout.qo_tile_indices,
        bf16_layout.kv_tile_indices,
    ];
    for pair in spans.windows(2) {
        assert_eq!(pair[0].offset + pair[0].len, pair[1].offset);
    }
    assert_eq!(spans[11].offset + spans[11].len, bf16_layout.total_words);
    let fp8_layout = DescriptorLayout::new(
        &config,
        RaggedAttentionInfo {
            has_attention: true,
            group_size: 4,
            cta_tile_q: FP8_TILE_Q,
            max_q_width: ATTN_Q_WIDTH,
            max_kv_width: ATTN_KV_WIDTH,
            uses_nvfp4_kv: false,
        },
    )?;
    assert_eq!(fp8_layout.max_ctas, (64 * 4usize).div_ceil(FP8_TILE_Q) + 4);
    assert!(fp8_layout.max_ctas > bf16_layout.max_ctas);
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn ragged_program_attention_matches_device_program_across_kv_encodings() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    run_attention_case(
        &device,
        ActivationDtype::F32,
        NarrowElement::Bf16,
        [1.0, 1.0],
        BF16_KV_TOL,
        "f32_bf16kv",
    )?;
    run_attention_case(
        &device,
        ActivationDtype::Bf16,
        NarrowElement::Bf16,
        [1.0, 1.0],
        BF16_ACT_TOL,
        "bf16_bf16kv",
    )?;
    run_attention_case(
        &device,
        ActivationDtype::F32,
        NarrowElement::Fp8,
        [0.02, 0.02],
        FP8_KV_TOL,
        "f32_fp8kv",
    )?;
    run_attention_case(
        &device,
        ActivationDtype::Bf16,
        NarrowElement::Fp8,
        [0.02, 0.02],
        FP8_KV_TOL,
        "bf16_fp8kv",
    )?;
    run_attention_case(
        &device,
        ActivationDtype::F32,
        NarrowElement::NvFp4,
        [0.25 / 6.0, 0.5 / 6.0],
        F32_NVFP4_KV_TOL,
        "f32_nvfp4kv",
    )?;
    run_attention_case(
        &device,
        ActivationDtype::Bf16,
        NarrowElement::NvFp4,
        [0.25 / 6.0, 0.5 / 6.0],
        BF16_NVFP4_KV_TOL,
        "bf16_nvfp4kv",
    )?;
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn ragged_program_hybrid_matches_sequential_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    run_hybrid_case(&device, ActivationDtype::F32, BF16_KV_TOL, "hybrid_f32")?;
    run_hybrid_case(&device, ActivationDtype::Bf16, BF16_ACT_TOL, "hybrid_bf16")?;
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn ragged_program_eligibility_rejects_unsupported_graphs() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let table_alloc = upload_table(&device)?;
    let empty_roots = BTreeMap::new();
    let f16_fixture = build_fixture(
        &device,
        ActivationDtype::F32,
        NarrowElement::F16,
        [1.0, 1.0],
        false,
    )?;
    let f16_kv = allocate_pool_kv(&device, &f16_fixture.kv_state_ids, NarrowElement::F16)?;
    let err = check_eligible(
        &device,
        &f16_fixture.graph,
        &f16_fixture.weights,
        &RaggedStateBinding {
            slots: POOL_SLOTS,
            capacity: SEQ_CAPACITY,
            table_root: RowMajor::new(table_alloc.buffer(), POOL_SLOTS, PAGES_PER_SLOT)?,
            kv_caches: &f16_kv,
            recurrent_roots: &empty_roots,
        },
    )
    .expect_err("F16 KV must be rejected");
    assert_eq!(err.code, ErrorCode::Unsupported);

    let mut no_logits = f16_fixture.graph.clone();
    no_logits.logits = None;
    let err = check_eligible(
        &device,
        &no_logits,
        &f16_fixture.weights,
        &RaggedStateBinding {
            slots: POOL_SLOTS,
            capacity: SEQ_CAPACITY,
            table_root: RowMajor::new(table_alloc.buffer(), POOL_SLOTS, PAGES_PER_SLOT)?,
            kv_caches: &f16_kv,
            recurrent_roots: &empty_roots,
        },
    )
    .expect_err("missing logits must be rejected");
    assert_eq!(err.code, ErrorCode::Unsupported);

    let mut fp8_d64_fixture = build_fixture(
        &device,
        ActivationDtype::F32,
        NarrowElement::Fp8,
        [0.02, 0.02],
        false,
    )?;
    for node in &mut fp8_d64_fixture.graph.nodes {
        if let TensorOp::Attention { head_dim, .. } = &mut node.op {
            *head_dim = SMALL_BF16_DIM;
        }
    }
    let narrow_kv_cache =
        allocate_pool_kv(&device, &fp8_d64_fixture.kv_state_ids, NarrowElement::Fp8)?;
    let err = check_eligible(
        &device,
        &fp8_d64_fixture.graph,
        &fp8_d64_fixture.weights,
        &RaggedStateBinding {
            slots: POOL_SLOTS,
            capacity: SEQ_CAPACITY,
            table_root: RowMajor::new(table_alloc.buffer(), POOL_SLOTS, PAGES_PER_SLOT)?,
            kv_caches: &narrow_kv_cache,
            recurrent_roots: &empty_roots,
        },
    )
    .expect_err("FP8 d=64 must be rejected");
    assert_eq!(err.code, ErrorCode::Unsupported);
    Ok(())
}
