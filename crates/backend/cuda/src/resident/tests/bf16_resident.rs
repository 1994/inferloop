//! End-to-end resident BF16 GPU fixtures covering bridged FP8 projections, pooled FP8 KV
//! verification, GDN recurrent verification, device-side greedy readout, sparse attention, and
//! routed experts between hyper-connection streams.
use crate::AttentionProfile;
use crate::RecurrentProfile;
use crate::buffers::buffer;
use crate::constants::{CONV_KERNEL_SIZE, KV_BLOCK_TOKENS, METADATA_FIELDS};
use crate::device::CudaDevice;
use crate::device::asynchronous::block_on;
use crate::diagnostics::GraphProfileScope;
use crate::kernel_source::kernels as tile_kernels;
use crate::kernel_source::runtime::{bf16, f8e4m3fn};
use crate::mlp::{Matrix, ProjectionWeight};
use crate::resident::attention_decode;
use crate::resident::batch_projection;
use crate::resident::capture::{Capture, CaptureMode};
use crate::resident::lowered::lower_node_args;
use crate::resident::narrow_kv::NarrowCaches;
use crate::resident::slot_batch::SlotPool;
use crate::resident::states::States;
use crate::resident::weights::activation::{ActivationDtype, BlockFp8Bf16};
use crate::resident::weights::experts::{ExpertBank, ExpertStorage};
use crate::resident::{
    ActivationArena, DeviceProgram, NarrowElement, ProgramWeights, PromptBoundary,
    PromptScratchRegistry, nvfp4_gemm,
};
use crate::tuning::resident_gemm::ResidentTuningSession;
use infer_core::{Error, OpId, Result, TensorId};
use infer_ir::{
    DType, DataflowGraph, DeviceTimingMode, RouteScoring, SparseAttention, StateKind, TensorNode,
    TensorOp, TensorSpec, TensorStorage, ValueHeadOrder,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const HIDDEN_DIM: usize = 64;
const VOCAB_SIZE: usize = 64;
const ATTN_QUERY_HEADS: usize = 4;
const ATTN_KV_HEADS: usize = 2;
const ATTN_HEAD_DIM: usize = 32;
const ATTN_Q_WIDTH: usize = ATTN_QUERY_HEADS * ATTN_HEAD_DIM;
const ATTN_KV_WIDTH: usize = ATTN_KV_HEADS * ATTN_HEAD_DIM;
const ATTN_QKV_WIDTH: usize = ATTN_Q_WIDTH + 2 * ATTN_KV_WIDTH;
const SPARSE_HEAD_DIM: usize = 64;
const SPARSE_Q_WIDTH: usize = ATTN_QUERY_HEADS * SPARSE_HEAD_DIM;
const SPARSE_KV_WIDTH: usize = ATTN_KV_HEADS * SPARSE_HEAD_DIM;
const SPARSE_IDX_HEADS: usize = 4;
const SPARSE_IDX_DIM: usize = 32;
const SPARSE_COMPRESS_RATIO: usize = 4;
const SPARSE_BUDGET: usize = 16;
const SPARSE_ROTARY_DIM: usize = 16;
const SPARSE_ROPE_THETA: f64 = 10_000.0;
const SPARSE_NORM_EPS: f32 = 1e-6;
const SPARSE_NORM_OFFSET: f32 = 1.0;
const GDN_KEY_HEADS: usize = 2;
const GDN_VALUE_HEADS: usize = 4;
const GDN_HEAD_DIM: usize = 16;
const GDN_QKV_WIDTH: usize = (2 * GDN_KEY_HEADS + GDN_VALUE_HEADS) * GDN_HEAD_DIM;
const STREAMS: usize = 2;
const EXPERTS: usize = 4;
const ACTIVE_EXPERTS: usize = 2;
const EXPERT_WIDTH: usize = 32;
/// Columns one E4M3 scale byte covers in an NVFP4 expert row.
const NVFP4_SCALE_COLUMNS: usize = 16;
const ARENA_BUDGET_BYTES: usize = 32 * 1024 * 1024;
const FP8_REL_TOL: f32 = 0.02;
const FP8_KV_REL_TOL: f32 = 0.03;
const BF16_REL_TOL: f32 = 0.02;
const MIN_ABS_TOL: f32 = 0.005;
const SLOT_WIDTH: usize = 2;
const VERIFY_WIDTH: usize = 3;
const KV_CAPACITY: usize = 64;

fn tid(value: u64) -> Result<TensorId> {
    TensorId::new(value)
}

fn oid(value: u64) -> Result<OpId> {
    OpId::new(value)
}

fn synth_f32(len: usize, salt: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let bucket = u16::try_from((i.wrapping_mul(29).wrapping_add(salt * 17)) % 103)
                .unwrap_or_default();
            (f32::from(bucket) - 51.0) * 0.012
        })
        .collect()
}

fn synth_bf16(len: usize, salt: usize) -> Vec<bf16> {
    synth_f32(len, salt)
        .into_iter()
        .map(bf16::from_f32)
        .collect()
}

fn upload_dense(
    device: &CudaDevice,
    rows: usize,
    cols: usize,
    salt: usize,
) -> Result<Matrix<bf16>> {
    Matrix::upload(device, synth_bf16(rows * cols, salt), &[rows, cols])
}

fn synth_fp8_weight(
    device: &CudaDevice,
    rows: usize,
    cols: usize,
    salt: usize,
) -> Result<ProjectionWeight> {
    let codes = (0..rows * cols)
        .map(|i| {
            let mag = u8::try_from((i.wrapping_mul(13).wrapping_add(salt * 7)) % 40).unwrap_or(0);
            let sign = if (i + salt) % 5 < 2 { 128 } else { 0 };
            f8e4m3fn(32 + mag + sign)
        })
        .collect();
    let scales = (0..rows)
        .map(|i| {
            let bucket = u16::try_from((i.wrapping_mul(11) + salt) % 13 + 1).unwrap_or(1);
            f32::from(bucket) / 160.0
        })
        .collect();
    Ok(ProjectionWeight::Fp8(
        Matrix::upload(device, codes, &[rows, cols])?,
        device.runtime().upload(scales)?,
    ))
}

fn base_weights(
    activation_dtype: ActivationDtype,
    attention_profile: AttentionProfile,
    batch_width: usize,
) -> ProgramWeights {
    ProgramWeights {
        kernels: Arc::new(tile_kernels(0)),
        mrope: false,
        autotune: false,
        resident_tuning: Arc::new(ResidentTuningSession::with_machine_table()),
        chunked_recurrent: false,
        batch_width,
        prefill_width: 1,
        narrow_prefill_width: 0,
        attention_profile,
        recurrent_profile: RecurrentProfile::F32,
        prompt_boundary: PromptBoundary::SplitsReplay,
        activation_dtype,
        fusion: None,
        kv_scales: BTreeMap::new(),
        kv_element: NarrowElement::default(),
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
    let id = tid(id)?;
    graph.tensors.push(TensorSpec {
        id,
        shape,
        dtype: DType::F32,
        storage,
    });
    Ok(id)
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

fn push_act(graph: &mut DataflowGraph, id: u64, len: usize) -> Result<TensorId> {
    push_tensor(graph, id, vec![len], TensorStorage::Activation)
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
        id: oid(id)?,
        layer: Some(0),
        op,
        inputs,
        outputs,
        states,
    });
    Ok(())
}

fn compare_rows(
    actual: &[(Vec<f32>, Vec<f32>)],
    expected: &[(Vec<f32>, Vec<f32>)],
    rel_tol: f32,
    label: &str,
) {
    assert_eq!(actual.len(), expected.len(), "{label} row count");
    for (row, (got, want)) in actual.iter().zip(expected).enumerate() {
        let peak = want
            .0
            .iter()
            .chain(&want.1)
            .fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let limit = MIN_ABS_TOL.max(rel_tol * peak);
        for (idx, (&g, &w)) in got
            .0
            .iter()
            .chain(&got.1)
            .zip(want.0.iter().chain(&want.1))
            .enumerate()
        {
            assert!(g.is_finite(), "{label} row {row} idx {idx} non-finite: {g}");
            assert!(
                (g - w).abs() <= limit,
                "{label} row {row} idx {idx}: got {g}, want {w} (diff {} > {limit}, peak {peak})",
                (g - w).abs()
            );
        }
    }
}

fn check_same_vectors(got: &[f32], want: &[f32], rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label} len");
    let peak = want.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let limit = MIN_ABS_TOL.max(rel_tol * peak);
    for (idx, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{label} idx {idx} non-finite: {g}");
        assert!(
            (g - w).abs() <= limit,
            "{label} idx {idx}: got {g}, want {w} (diff {} > {limit}, peak {peak})",
            (g - w).abs()
        );
    }
}

fn fp8_linear_graph() -> Result<(DataflowGraph, TensorId, TensorId, TensorId, TensorId)> {
    let mut graph = DataflowGraph::default();
    let input = push_act(&mut graph, 1, HIDDEN_DIM)?;
    let w1 = push_weight(&mut graph, 2, vec![HIDDEN_DIM, HIDDEN_DIM], "w1")?;
    let hidden = push_act(&mut graph, 3, HIDDEN_DIM)?;
    let w2 = push_weight(&mut graph, 4, vec![HIDDEN_DIM, HIDDEN_DIM], "w2")?;
    let logits = push_act(&mut graph, 5, HIDDEN_DIM)?;
    push_node(
        &mut graph,
        1,
        TensorOp::Linear,
        vec![input, w1],
        vec![hidden],
        vec![],
    )?;
    push_node(
        &mut graph,
        2,
        TensorOp::Linear,
        vec![hidden, w2],
        vec![logits],
        vec![],
    )?;
    graph.input = Some(input);
    graph.hidden = Some(hidden);
    graph.logits = Some(logits);
    Ok((graph, input, w1, w2, logits))
}

fn run_fp8_single_nodes(
    device: &CudaDevice,
    graph: &DataflowGraph,
    arena: &mut ActivationArena,
    weights: &ProgramWeights,
    logits: TensorId,
    fused: bool,
) -> Result<Vec<f32>> {
    let mut states = States::new();
    let mut fp8_states = NarrowCaches::new();
    let mut nvfp4 = nvfp4_gemm::Workspace::new(device, graph, weights, &[])?;
    let mut attention = attention_decode::Workspace::new(device, graph, KV_CAPACITY)?;
    let metadata = device.runtime().zeros::<i32>(METADATA_FIELDS)?;
    let table = device.runtime().zeros::<i32>(1)?;
    let external = device.runtime().zeros::<f32>(HIDDEN_DIM)?;
    let mut fusion = None;
    let captured = device.tile().capture(|scope| {
        let mut capture = Capture {
            scope,
            device,
            arena,
            weights,
            nvfp4: &mut nvfp4,
            attention: &mut attention,
            fp8_states: &mut fp8_states,
            states: &mut states,
            metadata: buffer(&metadata)?,
            table: buffer(&table)?,
            external: buffer(&external)?,
            capacity: KV_CAPACITY,
            fusion: &mut fusion,
            mode: CaptureMode::Flat,
        };
        if fused {
            capture.record_program(graph, false, None)
        } else {
            let node_args = lower_node_args(graph);
            for (node, args) in graph.nodes.iter().zip(node_args.iter()) {
                let args = args
                    .as_ref()
                    .ok_or_else(|| Error::invariant("missing lowered node args"))?;
                capture.record(node, args)?;
            }
            Ok(())
        }
    })?;
    block_on(device.tile().run(captured.launch()))?;
    device.read_buffer(arena.activation(logits)?)
}

fn run_fp8_single(
    device: &CudaDevice,
    graph: &DataflowGraph,
    arena: &mut ActivationArena,
    weights: &ProgramWeights,
    logits: TensorId,
) -> Result<Vec<f32>> {
    run_fp8_single_nodes(device, graph, arena, weights, logits, true)
}

fn run_fp8_slots(
    device: &CudaDevice,
    graph: &DataflowGraph,
    arena: &ActivationArena,
    weights: &ProgramWeights,
    logits: TensorId,
) -> Result<Vec<f32>> {
    let mut nvfp4 = nvfp4_gemm::Workspace::new(device, graph, weights, &[])?;
    let captured = device.tile().capture(|scope| {
        for node in &graph.nodes {
            batch_projection::record_slots(scope, node, arena, weights, (&mut nvfp4, None), None)?;
        }
        Ok(())
    })?;
    block_on(device.tile().run(captured.launch()))?;
    device.read_buffer(arena.activation(logits)?)
}

#[test]
#[ignore = "cuda-device: requires an NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn bf16_fp8_projection_capture_and_slot_replay_match_f32() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let lanes = 2usize;
    let (graph, input, w1, w2, logits) = fp8_linear_graph()?;
    let fp8_w1 = synth_fp8_weight(&device, HIDDEN_DIM, HIDDEN_DIM, 3)?;
    let fp8_w2 = synth_fp8_weight(&device, HIDDEN_DIM, HIDDEN_DIM, 9)?;
    let mut f32_weights = base_weights(ActivationDtype::F32, AttentionProfile::Canonical, lanes);
    f32_weights.projections.insert(w1, fp8_w1.clone());
    f32_weights.projections.insert(w2, fp8_w2.clone());
    let mut bf16_weights = base_weights(ActivationDtype::Bf16, AttentionProfile::Bf16, lanes);
    bf16_weights.projections.insert(w1, fp8_w1);
    bf16_weights.projections.insert(w2, fp8_w2);

    let x_host = synth_f32(lanes * HIDDEN_DIM, 5);
    let x_f32 = device.runtime().upload(x_host.clone())?;
    let x_bf16 = device.runtime().upload(
        x_host
            .iter()
            .copied()
            .map(bf16::from_f32)
            .collect::<Vec<_>>(),
    )?;

    let mut f32_single =
        ActivationArena::new_with_dtype(&device, &graph, ARENA_BUDGET_BYTES, ActivationDtype::F32)?;
    let mut bf16_single = ActivationArena::new_with_dtype(
        &device,
        &graph,
        ARENA_BUDGET_BYTES,
        ActivationDtype::Bf16,
    )?;
    let bridge =
        ActivationArena::bridge_elements_for(&graph, &bf16_weights, ActivationDtype::Bf16, 1)?;
    assert!(
        bridge > 0,
        "FP8 projection must reserve BF16 bridge scratch"
    );
    bf16_single.allocate_bridge(&device, bridge)?;
    device.runtime().enqueue(|transfers| {
        transfers.copy(
            f32_single.activation(input)?,
            x_f32.buffer().slice(0..HIDDEN_DIM)?,
        )?;
        transfers.copy(
            bf16_single.activation_bf16(input)?,
            x_bf16.bf16_buffer().slice(0..HIDDEN_DIM)?,
        )
    })?;
    let single_f32 = run_fp8_single(&device, &graph, &mut f32_single, &f32_weights, logits)?;
    let single_bf16 = run_fp8_single(&device, &graph, &mut bf16_single, &bf16_weights, logits)?;
    check_same_vectors(&single_bf16, &single_f32, FP8_REL_TOL, "single fp8 bridged");

    let f32_slots = ActivationArena::new_batched_with_dtype(
        &device,
        &graph,
        lanes,
        ARENA_BUDGET_BYTES,
        ActivationDtype::F32,
    )?;
    let mut bf16_slots = ActivationArena::new_batched_with_dtype(
        &device,
        &graph,
        lanes,
        ARENA_BUDGET_BYTES,
        ActivationDtype::Bf16,
    )?;
    let slot_bridge =
        ActivationArena::bridge_elements_for(&graph, &bf16_weights, ActivationDtype::Bf16, lanes)?;
    bf16_slots.allocate_bridge(&device, slot_bridge)?;
    device.runtime().enqueue(|transfers| {
        transfers.copy(f32_slots.activation(input)?, x_f32.buffer())?;
        transfers.copy(bf16_slots.activation_bf16(input)?, x_bf16.bf16_buffer())
    })?;
    let slots_f32 = run_fp8_slots(&device, &graph, &f32_slots, &f32_weights, logits)?;
    let slots_bf16 = run_fp8_slots(&device, &graph, &bf16_slots, &bf16_weights, logits)?;
    check_same_vectors(&slots_bf16, &slots_f32, FP8_REL_TOL, "slot fp8 bridged");
    Ok(())
}

fn attention_graph() -> Result<(DataflowGraph, [TensorId; 5])> {
    let mut graph = DataflowGraph::default();
    let emb_w = push_weight(&mut graph, 1, vec![VOCAB_SIZE, HIDDEN_DIM], "embedding")?;
    let x = push_act(&mut graph, 2, HIDDEN_DIM)?;
    let qkv_w = push_weight(&mut graph, 3, vec![ATTN_QKV_WIDTH, HIDDEN_DIM], "qkv")?;
    let qkv = push_act(&mut graph, 4, ATTN_QKV_WIDTH)?;
    let q = push_act(&mut graph, 5, ATTN_Q_WIDTH)?;
    let k = push_act(&mut graph, 6, ATTN_KV_WIDTH)?;
    let v = push_act(&mut graph, 7, ATTN_KV_WIDTH)?;
    let kv_state = push_state(
        &mut graph,
        8,
        vec![KV_CAPACITY, ATTN_KV_WIDTH],
        StateKind::AttentionKv,
    )?;
    let attn_out = push_act(&mut graph, 9, ATTN_Q_WIDTH)?;
    let o_w = push_weight(&mut graph, 10, vec![HIDDEN_DIM, ATTN_Q_WIDTH], "o")?;
    let hidden = push_act(&mut graph, 11, HIDDEN_DIM)?;
    let lm_w = push_weight(&mut graph, 12, vec![VOCAB_SIZE, HIDDEN_DIM], "lm_head")?;
    let logits = push_act(&mut graph, 13, VOCAB_SIZE)?;
    push_node(
        &mut graph,
        1,
        TensorOp::Embedding,
        vec![emb_w],
        vec![x],
        vec![],
    )?;
    push_node(
        &mut graph,
        2,
        TensorOp::Linear,
        vec![x, qkv_w],
        vec![qkv],
        vec![],
    )?;
    push_node(
        &mut graph,
        3,
        TensorOp::Split {
            widths: vec![ATTN_Q_WIDTH, ATTN_KV_WIDTH, ATTN_KV_WIDTH],
            heads: 1,
        },
        vec![qkv],
        vec![q, k, v],
        vec![],
    )?;
    push_node(
        &mut graph,
        4,
        TensorOp::Attention {
            query_heads: ATTN_QUERY_HEADS,
            kv_heads: ATTN_KV_HEADS,
            head_dim: ATTN_HEAD_DIM,
            window: None,
            bias: None,
            sinks: false,
            bidirectional: false,
            scale: None,
            sparse: None,
        },
        vec![q, k, v],
        vec![attn_out],
        vec![kv_state],
    )?;
    push_node(
        &mut graph,
        5,
        TensorOp::Linear,
        vec![attn_out, o_w],
        vec![hidden],
        vec![],
    )?;
    push_node(
        &mut graph,
        6,
        TensorOp::Linear,
        vec![hidden, lm_w],
        vec![logits],
        vec![],
    )?;
    graph.hidden = Some(hidden);
    graph.logits = Some(logits);
    Ok((graph, [emb_w, qkv_w, o_w, lm_w, kv_state]))
}

fn attention_fixture(
    device: &CudaDevice,
    activation_dtype: ActivationDtype,
    attention_profile: AttentionProfile,
    fp8_kv: bool,
) -> Result<(DataflowGraph, ProgramWeights)> {
    let (graph, [emb_w, qkv_w, o_w, lm_w, kv_state]) = attention_graph()?;
    let mut weights = base_weights(activation_dtype, attention_profile, VERIFY_WIDTH);
    let emb = upload_dense(device, VOCAB_SIZE, HIDDEN_DIM, 2)?;
    weights.embeddings.insert(emb_w, emb.allocation().clone());
    weights.projections.insert(
        qkv_w,
        ProjectionWeight::Dense(upload_dense(device, ATTN_QKV_WIDTH, HIDDEN_DIM, 4)?),
    );
    weights.projections.insert(
        o_w,
        ProjectionWeight::Dense(upload_dense(device, HIDDEN_DIM, ATTN_Q_WIDTH, 6)?),
    );
    weights
        .projections
        .insert(lm_w, ProjectionWeight::Dense(emb));
    if fp8_kv {
        weights.kv_element = NarrowElement::Fp8;
        weights.kv_scales.insert(kv_state, [1.0 / 64.0, 1.0 / 64.0]);
    }
    Ok((graph, weights))
}

#[test]
#[ignore = "cuda-device: requires an NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn bf16_pooled_verify_shared_fp8_kv_matches_f32() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let (graph, f32_weights) = attention_fixture(
        &device,
        ActivationDtype::F32,
        AttentionProfile::Canonical,
        true,
    )?;
    let (_, bf16_weights) =
        attention_fixture(&device, ActivationDtype::Bf16, AttentionProfile::Bf16, true)?;
    let mut f32_pool = SlotPool::new(
        &device,
        &graph,
        &f32_weights,
        SLOT_WIDTH,
        KV_CAPACITY,
        HIDDEN_DIM,
        (VOCAB_SIZE, VERIFY_WIDTH),
        Some(SLOT_WIDTH * KV_BLOCK_TOKENS),
    )?;
    let mut bf16_pool = SlotPool::new(
        &device,
        &graph,
        &bf16_weights,
        SLOT_WIDTH,
        KV_CAPACITY,
        HIDDEN_DIM,
        (VOCAB_SIZE, VERIFY_WIDTH),
        Some(SLOT_WIDTH * KV_BLOCK_TOKENS),
    )?;
    // Paged KV has no rows until a slot leases pages; unleased slots would share page zero.
    for pool in [&mut f32_pool, &mut bf16_pool] {
        for slot in 0..SLOT_WIDTH {
            assert!(pool.assign(slot, KV_CAPACITY, &device)?);
        }
    }
    let lanes = [
        (0usize, 0usize, 1u32, 0usize, 0usize),
        (0, 1, 2, 1, 1),
        (0, 2, 3, 2, 2),
        (1, 0, 7, 0, 0),
        (1, 1, 8, 1, 1),
    ];
    let want = f32_pool.run_verify(&device, &lanes)?;
    let got = bf16_pool.run_verify(&device, &lanes)?;
    compare_rows(
        &got[..VERIFY_WIDTH],
        &want[..VERIFY_WIDTH],
        FP8_KV_REL_TOL,
        "fp8 kv slot0",
    );
    compare_rows(
        &got[VERIFY_WIDTH..VERIFY_WIDTH + 2],
        &want[VERIFY_WIDTH..VERIFY_WIDTH + 2],
        FP8_KV_REL_TOL,
        "fp8 kv slot1",
    );
    f32_pool.commit_verify(&device, 0, 1)?;
    bf16_pool.commit_verify(&device, 0, 1)?;
    f32_pool.commit_verify(&device, 1, 0)?;
    bf16_pool.commit_verify(&device, 1, 0)?;
    assert_eq!(bf16_pool.cursors(), f32_pool.cursors());
    let next = [
        (0usize, 0usize, 4u32, 2usize, 2usize),
        (0, 1, 5, 3, 3),
        (1, 0, 9, 1, 1),
    ];
    let want2 = f32_pool.run_verify(&device, &next)?;
    let got2 = bf16_pool.run_verify(&device, &next)?;
    compare_rows(
        &got2[..2],
        &want2[..2],
        FP8_KV_REL_TOL,
        "fp8 kv step2 slot0",
    );
    compare_rows(
        &got2[VERIFY_WIDTH..=VERIFY_WIDTH],
        &want2[VERIFY_WIDTH..=VERIFY_WIDTH],
        FP8_KV_REL_TOL,
        "fp8 kv step2 slot1",
    );
    Ok(())
}

fn push_gdn_nodes(
    graph: &mut DataflowGraph,
    [emb_w, x, in_w, proj, conv_w, conv_state, conv_out]: [TensorId; 7],
    [
        beta_w,
        alpha_w,
        beta,
        alpha,
        a_log,
        dt_bias,
        delta_state,
        delta_out,
        lm_w,
        logits,
    ]: [TensorId; 10],
) -> Result<()> {
    push_node(graph, 1, TensorOp::Embedding, vec![emb_w], vec![x], vec![])?;
    push_node(
        graph,
        2,
        TensorOp::Linear,
        vec![x, in_w],
        vec![proj],
        vec![],
    )?;
    push_node(
        graph,
        3,
        TensorOp::Conv {
            channels: GDN_QKV_WIDTH,
            kernel: CONV_KERNEL_SIZE,
        },
        vec![proj, conv_w],
        vec![conv_out],
        vec![conv_state],
    )?;
    push_node(
        graph,
        4,
        TensorOp::Linear,
        vec![x, beta_w],
        vec![beta],
        vec![],
    )?;
    push_node(
        graph,
        5,
        TensorOp::Linear,
        vec![x, alpha_w],
        vec![alpha],
        vec![],
    )?;
    push_node(
        graph,
        6,
        TensorOp::Delta {
            key_heads: GDN_KEY_HEADS,
            value_heads: GDN_VALUE_HEADS,
            key_dim: GDN_HEAD_DIM,
            value_dim: GDN_HEAD_DIM,
            value_order: ValueHeadOrder::Grouped,
        },
        vec![conv_out, beta, alpha, a_log, dt_bias],
        vec![delta_out],
        vec![delta_state],
    )?;
    push_node(
        graph,
        7,
        TensorOp::Linear,
        vec![delta_out, lm_w],
        vec![logits],
        vec![],
    )
}

fn gdn_graph() -> Result<(DataflowGraph, [TensorId; 8])> {
    let mut graph = DataflowGraph::default();
    let emb_w = push_weight(&mut graph, 1, vec![VOCAB_SIZE, HIDDEN_DIM], "embedding")?;
    let x = push_act(&mut graph, 2, HIDDEN_DIM)?;
    let in_w = push_weight(&mut graph, 3, vec![GDN_QKV_WIDTH, HIDDEN_DIM], "in_qkv")?;
    let proj = push_act(&mut graph, 4, GDN_QKV_WIDTH)?;
    let conv_w = push_weight(&mut graph, 5, vec![GDN_QKV_WIDTH, CONV_KERNEL_SIZE], "conv")?;
    let conv_state = push_state(
        &mut graph,
        6,
        vec![GDN_QKV_WIDTH, CONV_KERNEL_SIZE],
        StateKind::Conv,
    )?;
    let conv_out = push_act(&mut graph, 7, GDN_QKV_WIDTH)?;
    let beta_w = push_weight(&mut graph, 8, vec![GDN_VALUE_HEADS, HIDDEN_DIM], "beta")?;
    let alpha_w = push_weight(&mut graph, 9, vec![GDN_VALUE_HEADS, HIDDEN_DIM], "alpha")?;
    let beta = push_act(&mut graph, 10, GDN_VALUE_HEADS)?;
    let alpha = push_act(&mut graph, 11, GDN_VALUE_HEADS)?;
    let a_log = push_weight(&mut graph, 12, vec![GDN_VALUE_HEADS], "a_log")?;
    let dt_bias = push_weight(&mut graph, 13, vec![GDN_VALUE_HEADS], "dt_bias")?;
    let delta_state = push_state(
        &mut graph,
        14,
        vec![GDN_VALUE_HEADS * GDN_HEAD_DIM, GDN_HEAD_DIM],
        StateKind::LinearAttention,
    )?;
    let delta_out = push_act(&mut graph, 15, GDN_VALUE_HEADS * GDN_HEAD_DIM)?;
    let lm_w = push_weight(
        &mut graph,
        16,
        vec![VOCAB_SIZE, GDN_VALUE_HEADS * GDN_HEAD_DIM],
        "lm_head",
    )?;
    let logits = push_act(&mut graph, 17, VOCAB_SIZE)?;
    push_gdn_nodes(
        &mut graph,
        [emb_w, x, in_w, proj, conv_w, conv_state, conv_out],
        [
            beta_w,
            alpha_w,
            beta,
            alpha,
            a_log,
            dt_bias,
            delta_state,
            delta_out,
            lm_w,
            logits,
        ],
    )?;
    graph.hidden = Some(delta_out);
    graph.logits = Some(logits);
    Ok((
        graph,
        [emb_w, in_w, conv_w, beta_w, alpha_w, a_log, dt_bias, lm_w],
    ))
}

fn gdn_fixture(
    device: &CudaDevice,
    activation_dtype: ActivationDtype,
    attention_profile: AttentionProfile,
) -> Result<(DataflowGraph, ProgramWeights)> {
    let (graph, [emb_w, in_w, conv_w, beta_w, alpha_w, a_log, dt_bias, lm_w]) = gdn_graph()?;
    let mut weights = base_weights(activation_dtype, attention_profile, VERIFY_WIDTH);
    let emb = upload_dense(device, VOCAB_SIZE, HIDDEN_DIM, 3)?;
    weights.embeddings.insert(emb_w, emb.allocation().clone());
    weights.projections.insert(
        in_w,
        ProjectionWeight::Dense(upload_dense(device, GDN_QKV_WIDTH, HIDDEN_DIM, 5)?),
    );
    weights.projections.insert(
        beta_w,
        ProjectionWeight::Dense(upload_dense(device, GDN_VALUE_HEADS, HIDDEN_DIM, 7)?),
    );
    weights.projections.insert(
        alpha_w,
        ProjectionWeight::Dense(upload_dense(device, GDN_VALUE_HEADS, HIDDEN_DIM, 11)?),
    );
    weights.projections.insert(
        lm_w,
        ProjectionWeight::Dense(upload_dense(
            device,
            VOCAB_SIZE,
            GDN_VALUE_HEADS * GDN_HEAD_DIM,
            13,
        )?),
    );
    weights.constants.insert(
        conv_w,
        device
            .runtime()
            .upload(synth_f32(GDN_QKV_WIDTH * CONV_KERNEL_SIZE, 15))?,
    );
    weights.constants.insert(
        a_log,
        device.runtime().upload(vec![-1.0f32; GDN_VALUE_HEADS])?,
    );
    weights.constants.insert(
        dt_bias,
        device.runtime().upload(vec![0.1f32; GDN_VALUE_HEADS])?,
    );
    Ok((graph, weights))
}

#[test]
#[ignore = "cuda-device: requires an NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn bf16_pooled_verify_gdn_conv_delta_matches_f32() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let (graph, f32_weights) =
        gdn_fixture(&device, ActivationDtype::F32, AttentionProfile::Canonical)?;
    let (_, bf16_weights) = gdn_fixture(&device, ActivationDtype::Bf16, AttentionProfile::Bf16)?;
    let mut f32_pool = SlotPool::new(
        &device,
        &graph,
        &f32_weights,
        SLOT_WIDTH,
        KV_CAPACITY,
        GDN_VALUE_HEADS * GDN_HEAD_DIM,
        (VOCAB_SIZE, VERIFY_WIDTH),
        None,
    )?;
    let mut bf16_pool = SlotPool::new(
        &device,
        &graph,
        &bf16_weights,
        SLOT_WIDTH,
        KV_CAPACITY,
        GDN_VALUE_HEADS * GDN_HEAD_DIM,
        (VOCAB_SIZE, VERIFY_WIDTH),
        None,
    )?;
    for (round, (lanes, commits)) in [
        (
            vec![
                (0, 0, 1u32, 0, 0),
                (0, 1, 2, 1, 1),
                (0, 2, 3, 2, 2),
                (1, 0, 5, 0, 0),
                (1, 1, 6, 1, 1),
            ],
            vec![(0usize, 1usize), (1, 0)],
        ),
        (
            vec![
                (0, 0, 4, 2, 2),
                (0, 1, 7, 3, 3),
                (1, 0, 8, 1, 1),
                (1, 1, 9, 2, 2),
                (1, 2, 10, 3, 3),
            ],
            vec![(0, 0), (1, 2)],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let want = f32_pool.run_verify(&device, &lanes)?;
        let got = bf16_pool.run_verify(&device, &lanes)?;
        for (slot, offset, _, _, _) in lanes {
            let idx = slot * VERIFY_WIDTH + offset;
            compare_rows(
                &got[idx..=idx],
                &want[idx..=idx],
                BF16_REL_TOL,
                &format!("gdn round {round} slot {slot} off {offset}"),
            );
        }
        for (slot, accepted) in commits {
            f32_pool.commit_verify(&device, slot, accepted)?;
            bf16_pool.commit_verify(&device, slot, accepted)?;
        }
        assert_eq!(bf16_pool.cursors(), f32_pool.cursors());
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires an NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn bf16_program_device_tokens_greedy_fast_path_matches_f32() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let (graph, f32_weights) = attention_fixture(
        &device,
        ActivationDtype::F32,
        AttentionProfile::Canonical,
        false,
    )?;
    let (_, bf16_weights) = attention_fixture(
        &device,
        ActivationDtype::Bf16,
        AttentionProfile::Bf16,
        false,
    )?;
    let mut f32_prog = DeviceProgram::new(
        &device,
        &graph,
        &f32_weights,
        &PromptScratchRegistry::default(),
        KV_CAPACITY,
        HIDDEN_DIM,
        VOCAB_SIZE,
    )?;
    let mut bf16_prog = DeviceProgram::new(
        &device,
        &graph,
        &bf16_weights,
        &PromptScratchRegistry::default(),
        KV_CAPACITY,
        HIDDEN_DIM,
        VOCAB_SIZE,
    )?;
    for (pos, token, read_hidden) in [(0usize, 3u32, false), (1, 7, true), (2, 11, false)] {
        let want = f32_prog.step_selected(token, pos, read_hidden)?;
        let got = bf16_prog.step_selected(token, pos, read_hidden)?;
        let want_tok = want
            .tokens
            .as_ref()
            .and_then(|v| v.first().copied().flatten())
            .ok_or_else(|| Error::invariant("F32 greedy readout missing token"))?;
        let got_tok = got
            .tokens
            .as_ref()
            .and_then(|v| v.first().copied().flatten())
            .ok_or_else(|| Error::invariant("BF16 greedy readout missing token"))?;
        assert_eq!(got_tok, want_tok, "greedy token mismatch at pos {pos}");
        if read_hidden {
            check_same_vectors(
                &got.rows[0].0,
                &want.rows[0].0,
                BF16_REL_TOL,
                &format!("read_hidden pos {pos}"),
            );
        } else {
            assert!(
                got.rows[0].0.is_empty(),
                "read_hidden=false must not read hidden"
            );
        }
    }
    Ok(())
}

fn push_sparse_nodes(
    graph: &mut DataflowGraph,
    [
        emb_w,
        x,
        q_w,
        k_w,
        v_w,
        index_query_w,
        index_key_w,
        k_norm_w,
    ]: [TensorId; 8],
    [q, k, v, qi, ki, kv_state, idx_state, attn_out, lm_w, logits]: [TensorId; 10],
) -> Result<()> {
    push_node(graph, 1, TensorOp::Embedding, vec![emb_w], vec![x], vec![])?;
    push_node(graph, 2, TensorOp::Linear, vec![x, q_w], vec![q], vec![])?;
    push_node(graph, 3, TensorOp::Linear, vec![x, k_w], vec![k], vec![])?;
    push_node(graph, 4, TensorOp::Linear, vec![x, v_w], vec![v], vec![])?;
    push_node(
        graph,
        5,
        TensorOp::Linear,
        vec![x, index_query_w],
        vec![qi],
        vec![],
    )?;
    push_node(
        graph,
        6,
        TensorOp::Linear,
        vec![x, index_key_w],
        vec![ki],
        vec![],
    )?;
    push_node(
        graph,
        7,
        TensorOp::Attention {
            query_heads: ATTN_QUERY_HEADS,
            kv_heads: ATTN_KV_HEADS,
            head_dim: SPARSE_HEAD_DIM,
            window: None,
            bias: None,
            sinks: false,
            bidirectional: false,
            scale: None,
            sparse: Some(SparseAttention {
                query_heads: SPARSE_IDX_HEADS,
                kv_heads: 1,
                head_dim: SPARSE_IDX_DIM,
                compress_ratio: SPARSE_COMPRESS_RATIO,
                budget: SPARSE_BUDGET,
                rotary_dim: SPARSE_ROTARY_DIM,
                rope_theta: SPARSE_ROPE_THETA,
                norm_epsilon: SPARSE_NORM_EPS,
                norm_offset: SPARSE_NORM_OFFSET,
            }),
        },
        vec![q, k, v, qi, ki, k_norm_w],
        vec![attn_out],
        vec![kv_state, idx_state],
    )?;
    push_node(
        graph,
        8,
        TensorOp::Linear,
        vec![attn_out, lm_w],
        vec![logits],
        vec![],
    )
}

fn sparse_graph() -> Result<(DataflowGraph, [TensorId; 8])> {
    let mut graph = DataflowGraph::default();
    let emb_w = push_weight(&mut graph, 1, vec![VOCAB_SIZE, HIDDEN_DIM], "embedding")?;
    let x = push_act(&mut graph, 2, HIDDEN_DIM)?;
    let q_w = push_weight(&mut graph, 3, vec![SPARSE_Q_WIDTH, HIDDEN_DIM], "q")?;
    let k_w = push_weight(&mut graph, 4, vec![SPARSE_KV_WIDTH, HIDDEN_DIM], "k")?;
    let v_w = push_weight(&mut graph, 5, vec![SPARSE_KV_WIDTH, HIDDEN_DIM], "v")?;
    let index_query_w = push_weight(
        &mut graph,
        6,
        vec![SPARSE_IDX_HEADS * SPARSE_IDX_DIM, HIDDEN_DIM],
        "qi",
    )?;
    let index_key_w = push_weight(&mut graph, 7, vec![SPARSE_IDX_DIM, HIDDEN_DIM], "ki")?;
    let k_norm_w = push_weight(&mut graph, 8, vec![SPARSE_IDX_DIM], "k_norm")?;
    let q = push_act(&mut graph, 9, SPARSE_Q_WIDTH)?;
    let k = push_act(&mut graph, 10, SPARSE_KV_WIDTH)?;
    let v = push_act(&mut graph, 11, SPARSE_KV_WIDTH)?;
    let qi = push_act(&mut graph, 12, SPARSE_IDX_HEADS * SPARSE_IDX_DIM)?;
    let ki = push_act(&mut graph, 13, SPARSE_IDX_DIM)?;
    let kv_state = push_state(
        &mut graph,
        14,
        vec![KV_CAPACITY, SPARSE_KV_WIDTH],
        StateKind::AttentionKv,
    )?;
    let idx_state = push_state(
        &mut graph,
        15,
        vec![SPARSE_COMPRESS_RATIO, SPARSE_IDX_DIM],
        StateKind::SparseIndex,
    )?;
    let attn_out = push_act(&mut graph, 16, SPARSE_Q_WIDTH)?;
    let lm_w = push_weight(&mut graph, 17, vec![VOCAB_SIZE, SPARSE_Q_WIDTH], "lm_head")?;
    let logits = push_act(&mut graph, 18, VOCAB_SIZE)?;
    push_sparse_nodes(
        &mut graph,
        [
            emb_w,
            x,
            q_w,
            k_w,
            v_w,
            index_query_w,
            index_key_w,
            k_norm_w,
        ],
        [q, k, v, qi, ki, kv_state, idx_state, attn_out, lm_w, logits],
    )?;
    graph.hidden = Some(attn_out);
    graph.logits = Some(logits);
    Ok((
        graph,
        [
            emb_w,
            q_w,
            k_w,
            v_w,
            index_query_w,
            index_key_w,
            k_norm_w,
            lm_w,
        ],
    ))
}

fn sparse_fixture(
    device: &CudaDevice,
    activation_dtype: ActivationDtype,
    attention_profile: AttentionProfile,
) -> Result<(DataflowGraph, ProgramWeights)> {
    let (
        graph,
        [
            emb_w,
            q_w,
            k_w,
            v_w,
            index_query_w,
            index_key_w,
            k_norm_w,
            lm_w,
        ],
    ) = sparse_graph()?;
    let mut weights = base_weights(activation_dtype, attention_profile, VERIFY_WIDTH);
    let emb = upload_dense(device, VOCAB_SIZE, HIDDEN_DIM, 2)?;
    weights.embeddings.insert(emb_w, emb.allocation().clone());
    for (w_id, rows, salt) in [
        (q_w, SPARSE_Q_WIDTH, 3usize),
        (k_w, SPARSE_KV_WIDTH, 5),
        (v_w, SPARSE_KV_WIDTH, 7),
        (index_query_w, SPARSE_IDX_HEADS * SPARSE_IDX_DIM, 11),
        (index_key_w, SPARSE_IDX_DIM, 13),
    ] {
        weights.projections.insert(
            w_id,
            ProjectionWeight::Dense(upload_dense(device, rows, HIDDEN_DIM, salt)?),
        );
    }
    weights.projections.insert(
        lm_w,
        ProjectionWeight::Dense(upload_dense(device, VOCAB_SIZE, SPARSE_Q_WIDTH, 17)?),
    );
    weights.constants.insert(
        k_norm_w,
        device.runtime().upload(synth_f32(SPARSE_IDX_DIM, 19))?,
    );
    Ok((graph, weights))
}

#[test]
#[ignore = "cuda-device: requires an NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn bf16_sparse_attention_single_and_pooled_verify_match_f32() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let (graph, f32_weights) =
        sparse_fixture(&device, ActivationDtype::F32, AttentionProfile::Canonical)?;
    let (_, bf16_weights) = sparse_fixture(&device, ActivationDtype::Bf16, AttentionProfile::Bf16)?;

    let mut f32_prog = DeviceProgram::new(
        &device,
        &graph,
        &f32_weights,
        &PromptScratchRegistry::default(),
        KV_CAPACITY,
        HIDDEN_DIM,
        VOCAB_SIZE,
    )?;
    let mut bf16_prog = DeviceProgram::new(
        &device,
        &graph,
        &bf16_weights,
        &PromptScratchRegistry::default(),
        KV_CAPACITY,
        HIDDEN_DIM,
        VOCAB_SIZE,
    )?;
    for pos in 0..4usize {
        let token = u32::try_from(pos + 1).unwrap_or(1);
        let want = f32_prog.step(token, pos, pos, None, true)?;
        let got = bf16_prog.step(token, pos, pos, None, true)?;
        check_same_vectors(
            &got.0,
            &want.0,
            BF16_REL_TOL,
            &format!("sparse single hidden pos {pos}"),
        );
        check_same_vectors(
            &got.1,
            &want.1,
            BF16_REL_TOL,
            &format!("sparse single logits pos {pos}"),
        );
    }

    let mut f32_pool = SlotPool::new(
        &device,
        &graph,
        &f32_weights,
        SLOT_WIDTH,
        KV_CAPACITY,
        HIDDEN_DIM,
        (VOCAB_SIZE, VERIFY_WIDTH),
        Some(KV_BLOCK_TOKENS),
    )?;
    let mut bf16_pool = SlotPool::new(
        &device,
        &graph,
        &bf16_weights,
        SLOT_WIDTH,
        KV_CAPACITY,
        HIDDEN_DIM,
        (VOCAB_SIZE, VERIFY_WIDTH),
        Some(KV_BLOCK_TOKENS),
    )?;
    let lanes = [
        (0usize, 0usize, 1u32, 0usize, 0usize),
        (0, 1, 2, 1, 1),
        (0, 2, 3, 2, 2),
        (1, 0, 5, 0, 0),
        (1, 1, 6, 1, 1),
    ];
    let want = f32_pool.run_verify(&device, &lanes)?;
    let got = bf16_pool.run_verify(&device, &lanes)?;
    compare_rows(
        &got[..VERIFY_WIDTH],
        &want[..VERIFY_WIDTH],
        BF16_REL_TOL,
        "sparse verify slot0",
    );
    compare_rows(
        &got[VERIFY_WIDTH..VERIFY_WIDTH + 2],
        &want[VERIFY_WIDTH..VERIFY_WIDTH + 2],
        BF16_REL_TOL,
        "sparse verify slot1",
    );
    Ok(())
}

/// Appends nodes whose output is a new activation; weights and activations share one id sequence.
#[derive(Default)]
struct GraphBuilder {
    graph: DataflowGraph,
    next: u64,
}

impl GraphBuilder {
    const fn id(&mut self) -> u64 {
        self.next += 1;
        self.next
    }

    fn act(&mut self, len: usize) -> Result<TensorId> {
        let id = self.id();
        push_act(&mut self.graph, id, len)
    }

    fn weight(&mut self, shape: [usize; 2]) -> Result<TensorId> {
        let id = self.id();
        push_weight(&mut self.graph, id, shape.to_vec(), &format!("weight{id}"))
    }

    fn node(&mut self, op: TensorOp, inputs: Vec<TensorId>, len: usize) -> Result<TensorId> {
        let output = self.act(len)?;
        let id = self.id();
        push_node(&mut self.graph, id, op, inputs, vec![output], vec![])?;
        Ok(output)
    }

    fn linear(&mut self, x: TensorId, rows: usize) -> Result<TensorId> {
        let weight = self.weight([rows, HIDDEN_DIM])?;
        self.node(TensorOp::Linear, vec![x, weight], rows)
    }

    /// One routed projection and the bank its first weight names.
    fn experts(&mut self, x: TensorId, routes: TensorId, per_expert: bool) -> Result<TensorId> {
        let (input, output) = if per_expert {
            (EXPERT_WIDTH, HIDDEN_DIM)
        } else {
            (HIDDEN_DIM, EXPERT_WIDTH)
        };
        let mut inputs = vec![x, routes];
        for _ in 0..EXPERTS {
            inputs.push(self.weight([output, input])?);
        }
        let op = TensorOp::ExpertLinear {
            experts: EXPERTS,
            active: ACTIVE_EXPERTS,
            input,
            output,
            routed_input: per_expert,
        };
        self.node(op, inputs, ACTIVE_EXPERTS * output)
    }
}

/// One hyper-connection block around a routed and a shared expert, as the Qwen4 decoder has it.
fn expert_stream_graph() -> Result<DataflowGraph> {
    let mut b = GraphBuilder::default();
    let streams = STREAMS;
    let mean = || TensorOp::StreamGateMean { streams };
    let input = b.act(HIDDEN_DIM)?;
    let total = STREAMS * HIDDEN_DIM;
    let residual = b.node(TensorOp::StreamBroadcast { streams }, vec![input], total)?;
    let gamma = b.weight([1, total])?;
    let norm = TensorOp::GroupedRmsNorm {
        streams,
        head_dim: HIDDEN_DIM,
        epsilon: SPARSE_NORM_EPS,
        offset: 0.0,
    };
    let normed = b.node(norm, vec![residual, gamma], total)?;
    let mixed = b.node(mean(), vec![normed, normed], HIDDEN_DIM)?;
    let scores = b.linear(mixed, EXPERTS)?;
    let shared = b.linear(mixed, HIDDEN_DIM)?;
    let scalar = b.linear(mixed, 1)?;
    let inject = b.linear(mixed, STREAMS)?;
    let route = TensorOp::MoeRoute {
        experts: EXPERTS,
        active: ACTIVE_EXPERTS,
        normalize: true,
        scoring: RouteScoring::Softmax,
    };
    let routes = b.node(route, vec![scores], 2 * ACTIVE_EXPERTS)?;
    let gate = b.experts(mixed, routes, false)?;
    let up = b.experts(mixed, routes, false)?;
    let width = ACTIVE_EXPERTS * EXPERT_WIDTH;
    let gate = b.node(TensorOp::Silu, vec![gate], width)?;
    let product = b.node(TensorOp::Multiply, vec![gate, up], width)?;
    let down = b.experts(product, routes, true)?;
    let combine = TensorOp::MoeCombine {
        active: ACTIVE_EXPERTS,
        hidden: HIDDEN_DIM,
    };
    let combined = b.node(combine, vec![down, routes], HIDDEN_DIM)?;
    let scalar = b.node(TensorOp::Sigmoid, vec![scalar], 1)?;
    let shared = b.node(TensorOp::Scale, vec![shared, scalar], HIDDEN_DIM)?;
    let block = b.node(TensorOp::Add, vec![combined, shared], HIDDEN_DIM)?;
    let scatter = TensorOp::StreamScatterAdd { streams };
    let output = b.node(scatter, vec![residual, block, inject], total)?;
    // The next block's norm. Its weights hold the declared offset, as the loader leaves them.
    let gamma = b.weight([1, total])?;
    let norm = TensorOp::GroupedRmsNorm {
        streams,
        head_dim: HIDDEN_DIM,
        epsilon: SPARSE_NORM_EPS,
        offset: 1.0,
    };
    let normed = b.node(norm, vec![output, gamma], total)?;
    let hidden = b.node(mean(), vec![normed, output], HIDDEN_DIM)?;
    let logits = b.linear(hidden, VOCAB_SIZE)?;
    let mut graph = b.graph;
    graph.input = Some(input);
    graph.hidden = Some(hidden);
    graph.logits = Some(logits);
    graph.plan_lifetimes()?;
    Ok(graph)
}

fn nvfp4_bank(device: &CudaDevice, rows: usize, columns: usize, salt: usize) -> Result<ExpertBank> {
    let elements = EXPERTS * rows * columns;
    let codes = (0..elements / 2)
        .map(|i| u8::try_from((i * 37 + salt * 13) % 256).unwrap_or(0))
        .collect();
    // E4M3 bytes around 1.0, so a block's codes keep their magnitude.
    let scales = (0..elements / NVFP4_SCALE_COLUMNS)
        .map(|i| u8::try_from(52 + (i + salt) % 8).unwrap_or(0))
        .collect();
    Ok(ExpertBank {
        projection: ExpertStorage::Nvfp4 {
            codes: device.runtime().upload(codes)?,
            scales: device.runtime().upload(scales)?,
            factors: device.runtime().upload(vec![0.125f32; EXPERTS])?,
        },
        experts: EXPERTS,
        rows,
        columns,
        quantized_inputs: false,
    })
}

fn expert_stream_weights(
    device: &CudaDevice,
    graph: &DataflowGraph,
    dtype: ActivationDtype,
) -> Result<ProgramWeights> {
    let mut weights = base_weights(dtype, AttentionProfile::Bf16, SLOT_WIDTH);
    for (salt, node) in graph.nodes.iter().enumerate() {
        match node.op {
            TensorOp::Linear => {
                let rows = graph
                    .tensors
                    .iter()
                    .find(|tensor| tensor.id == node.inputs[1])
                    .map_or(0, |tensor| tensor.shape[0]);
                let weight = upload_dense(device, rows, HIDDEN_DIM, salt)?;
                weights
                    .projections
                    .insert(node.inputs[1], ProjectionWeight::Dense(weight));
            }
            TensorOp::GroupedRmsNorm { .. } => {
                let gamma = vec![1.0f32; STREAMS * HIDDEN_DIM];
                weights
                    .constants
                    .insert(node.inputs[1], device.runtime().upload(gamma)?);
            }
            TensorOp::ExpertLinear { input, output, .. } => {
                let bank = nvfp4_bank(device, output, input, salt)?;
                weights.expert_banks.insert(node.inputs[2], bank);
            }
            _ => {}
        }
    }
    Ok(weights)
}

/// Capture `graph` over a fresh arena, whole runs at a time when `fused`, and read its logits.
fn run_expert_streams(
    device: &CudaDevice,
    graph: &DataflowGraph,
    dtype: ActivationDtype,
    fused: bool,
) -> Result<Vec<f32>> {
    let weights = expert_stream_weights(device, graph, dtype)?;
    let resolved = ActivationDtype::resolve(
        graph,
        &weights,
        AttentionProfile::Bf16,
        BlockFp8Bf16::Unsupported,
        None,
    );
    assert_eq!(resolved, ActivationDtype::Bf16, "the graph has a BF16 form");
    let mut arena = ActivationArena::new_with_dtype(device, graph, ARENA_BUDGET_BYTES, dtype)?;
    let bridge = ActivationArena::bridge_elements_for(graph, &weights, dtype, 1)?;
    arena.allocate_bridge(device, bridge)?;
    let input = graph.input.ok_or_else(|| Error::invalid("graph input"))?;
    let logits = graph.logits.ok_or_else(|| Error::invalid("graph logits"))?;
    let values = synth_bf16(HIDDEN_DIM, 5);
    let wide = values.iter().map(|value| value.to_f32()).collect();
    let (narrow, wide) = (
        device.runtime().upload(values)?,
        device.runtime().upload(wide)?,
    );
    device.runtime().enqueue(|transfers| match dtype {
        ActivationDtype::F32 => transfers.copy(arena.activation(input)?, wide.buffer()),
        ActivationDtype::Bf16 => {
            transfers.copy(arena.activation_bf16(input)?, narrow.bf16_buffer())
        }
    })?;
    run_fp8_single_nodes(device, graph, &mut arena, &weights, logits, fused)
}

#[test]
#[ignore = "cuda-device: requires an NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn bf16_expert_streams_match_f32_fused_and_node_by_node() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let graph = expert_stream_graph()?;
    let want = run_expert_streams(&device, &graph, ActivationDtype::F32, false)?;
    for (dtype, fused, label) in [
        (ActivationDtype::F32, true, "F32 fused"),
        (ActivationDtype::Bf16, false, "BF16 node by node"),
        (ActivationDtype::Bf16, true, "BF16 fused"),
    ] {
        let got = run_expert_streams(&device, &graph, dtype, fused)?;
        check_same_vectors(&got, &want, BF16_REL_TOL, label);
    }
    Ok(())
}
