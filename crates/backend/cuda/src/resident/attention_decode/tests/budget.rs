//! Host tests verifying catalog-formula scratch quoting across prefill, decode, and pooled verify.
use crate::AttentionProfile;
use crate::device::DeviceProfile;
use crate::diagnostics::GraphProfileScope;
use crate::kernel_source::kernels as tile_kernels;
use crate::resident::attention_decode::{Workspace, cell_scratch};
use crate::resident::weights::activation::ActivationDtype;
use crate::resident::{NarrowElement, ProgramWeights, PromptBoundary};
use crate::tuning::attention::decode::{GROUPED_ROWS, grouped_parts, lanes_parts_for, partitions};
use crate::tuning::resident_gemm::ResidentTuningSession;
use infer_core::{Error, OpId, Result, TensorId};
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_DECODE_SPLIT_KV, ATTENTION_VERIFY_GROUPED, ATTENTION_VERIFY_POOLED,
};
use infer_cuda_kernels::contract::{STACKED_ROWS, VERIFY_LANES};
use infer_ir::{
    DType, DataflowGraph, DeviceTimingMode, StateKind, TensorNode, TensorOp, TensorSpec,
    TensorStorage,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const HEAD_DIM_128: usize = 128;
const HEAD_DIM_256: usize = 256;
const PROMPT_LANES_128: usize = 128;
const ALIGNMENT: u64 = 256;

fn weights_for(profile: AttentionProfile, fp8_state: Option<TensorId>) -> ProgramWeights {
    let mut kv_scales = BTreeMap::new();
    if let Some(state) = fp8_state {
        kv_scales.insert(state, [1.0, 1.0]);
    }
    ProgramWeights {
        kernels: Arc::new(tile_kernels(0)),
        mrope: false,
        autotune: false,
        resident_tuning: Arc::new(ResidentTuningSession::with_machine_table()),
        chunked_recurrent: false,
        batch_width: VERIFY_LANES,
        prefill_width: PROMPT_LANES_128,
        narrow_prefill_width: 0,
        fusion: None,
        attention_profile: profile,
        recurrent_profile: crate::RecurrentProfile::F32,
        prompt_boundary: PromptBoundary::SplitsReplay,
        activation_dtype: ActivationDtype::F32,
        projections: BTreeMap::new(),
        test_formats: BTreeMap::new(),
        fp8_inputs: BTreeSet::new(),
        input_scales: BTreeMap::new(),
        reencoded_fp4: BTreeSet::new(),
        kv_scales,
        kv_element: NarrowElement::default(),
        tiling: BTreeMap::new(),
        expert_banks: BTreeMap::new(),
        constants: BTreeMap::new(),
        embeddings: BTreeMap::new(),
        rope_axes: BTreeMap::new(),
        rope_frequencies: BTreeMap::new(),
        ple_staging: None,
        exact_lm_head: None,
        device_timing: DeviceTimingMode::Off,
        graph_profile: None,
        graph_scope: GraphProfileScope::Node,
    }
}

fn single_dense_graph(
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<(DataflowGraph, TensorId)> {
    let state = TensorId::new(1)?;
    let q = TensorId::new(2)?;
    let k = TensorId::new(3)?;
    let v = TensorId::new(4)?;
    let out = TensorId::new(5)?;
    let act = |id, elems| TensorSpec {
        id,
        shape: vec![elems],
        dtype: DType::F32,
        storage: TensorStorage::Activation,
    };
    let graph = DataflowGraph {
        tensors: vec![
            TensorSpec {
                id: state,
                shape: vec![64, kv_heads * head_dim],
                dtype: DType::F32,
                storage: TensorStorage::State {
                    layer: 0,
                    kind: StateKind::AttentionKv,
                },
            },
            act(q, query_heads * head_dim),
            act(k, kv_heads * head_dim),
            act(v, kv_heads * head_dim),
            act(out, query_heads * head_dim),
        ],
        nodes: vec![TensorNode {
            id: OpId::new(1)?,
            layer: Some(0),
            op: TensorOp::Attention {
                query_heads,
                kv_heads,
                head_dim,
                window: None,
                bias: None,
                sinks: false,
                bidirectional: false,
                scale: None,
                sparse: None,
            },
            inputs: vec![q, k, v],
            outputs: vec![out],
            states: vec![state],
        }],
        ..DataflowGraph::default()
    };
    Ok((graph, state))
}

#[test]
fn hopper_bf16_cell_scratch_prices_fa3_lse_beyond_flashinfer_staging() -> Result<()> {
    const Q_HEADS: usize = 24;
    const KV_HEADS: usize = 4;
    let (graph, state) = single_dense_graph(Q_HEADS, KV_HEADS, HEAD_DIM_256)?;
    let bf16 = weights_for(AttentionProfile::Bf16, Some(state));
    let sm120 = cell_scratch(&graph, &bf16, "sm_120", PROMPT_LANES_128)?;
    let sm89 = cell_scratch(&graph, &bf16, "sm_89", PROMPT_LANES_128)?;
    let hopper = cell_scratch(&graph, &bf16, "sm_90", PROMPT_LANES_128)?;
    let lse_bytes = (PROMPT_LANES_128 * Q_HEADS * size_of::<f32>()) as u64;
    assert_eq!(sm89, sm120);
    assert_eq!(hopper.fixed_bytes - sm120.fixed_bytes, lse_bytes);
    assert_eq!(hopper.per_token_bytes, sm120.per_token_bytes);

    // FP16 profile does not use FA3 LSE scratch on Hopper.
    let fp16 = weights_for(AttentionProfile::Fp16, Some(state));
    let fp16_sm90 = cell_scratch(&graph, &fp16, "sm_90", PROMPT_LANES_128)?;
    assert_eq!(fp16_sm90, sm120);
    Ok(())
}

#[test]
fn cell_scratch_never_underquotes_split_decode_and_verify_allocations() -> Result<()> {
    for (q_heads, kv_heads, dim) in [
        (8, 2, HEAD_DIM_256),
        (24, 4, HEAD_DIM_256),
        (32, 8, HEAD_DIM_128),
        (64, 2, HEAD_DIM_128),
    ] {
        let (graph, state) = single_dense_graph(q_heads, kv_heads, dim)?;
        let weights = weights_for(AttentionProfile::Canonical, Some(state));
        let quoted = cell_scratch(&graph, &weights, "sm_120", 0)?.fixed_bytes;
        for sms in [4, 80, 132, 170] {
            let parts = partitions(q_heads, None, sms);
            if parts == 1 {
                continue;
            }
            let actual = if let Some(grouped) = grouped_parts(q_heads, kv_heads, sms) {
                let decode_rows = kv_heads * grouped * GROUPED_ROWS;
                let decode_bytes = ATTENTION_DECODE_SPLIT_KV
                    .scratch()
                    .quote_partial_rows(decode_rows, dim)?;
                let verify_bytes = if q_heads / kv_heads <= 8 {
                    ATTENTION_VERIFY_GROUPED
                        .scratch()
                        .quote_partial_rows(kv_heads * grouped * STACKED_ROWS, dim)?
                } else {
                    0
                };
                decode_bytes + verify_bytes
            } else {
                ATTENTION_DECODE_SPLIT_KV
                    .scratch()
                    .quote_partial_rows(q_heads * parts, dim)?
            };
            assert!(
                actual <= quoted,
                "cell_scratch under-quoted ({q_heads}/{kv_heads} d{dim} sms={sms}): \
                 actual {actual} > quoted {quoted}"
            );
        }
    }
    Ok(())
}

#[test]
fn pooled_verify_bytes_match_catalog_partial_planes_plus_controls() -> Result<()> {
    const Q_HEADS: usize = 8;
    const KV_HEADS: usize = 2;
    const SLOTS: usize = 4;
    const CAPACITY: usize = 256;
    let (graph, state) = single_dense_graph(Q_HEADS, KV_HEADS, HEAD_DIM_128)?;
    let weights = weights_for(AttentionProfile::Canonical, Some(state));
    let profile = DeviceProfile {
        name: "fixture".into(),
        architecture: "sm_120".into(),
        multiprocessors: 170,
        total_memory_bytes: 0,
        memory_clock_khz: 0,
        memory_bus_width_bits: 0,
        l2_cache_bytes: 0,
    };
    let quoted =
        Workspace::pooled_bytes(&graph, &weights, (SLOTS, VERIFY_LANES, CAPACITY), &profile)?;
    let parts = lanes_parts_for(Q_HEADS, KV_HEADS, 170, SLOTS)
        .ok_or_else(|| Error::invariant("missing lanes_parts_for"))?;
    let rows = SLOTS * KV_HEADS * parts * STACKED_ROWS;
    let (num, scalar, planes) = ATTENTION_VERIFY_POOLED
        .scratch()
        .quote_partial_planes(rows, HEAD_DIM_128)?
        .ok_or_else(|| Error::invariant("missing pooled verify planes"))?;
    let align = |bytes: u64| bytes.div_ceil(ALIGNMENT) * ALIGNMENT;
    let columns = (CAPACITY / 32)
        .max(SLOTS * VERIFY_LANES * 3)
        .max(32)
        .next_power_of_two() as u64;
    let control = align(6 * columns * 4);
    let header = align(32 * 4);
    assert_eq!(
        quoted,
        align(num) + align(scalar) * planes + control + header
    );
    assert_eq!(
        Workspace::pooled_bytes(&graph, &weights, (SLOTS, 1, CAPACITY), &profile)?,
        0
    );
    Ok(())
}
