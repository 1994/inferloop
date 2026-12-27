use super::super::budget::{GraphHeadroom, PooledServingQuote, funded_pooled_serving_with};
use super::{F32, attention_graph, fixture_profile, fixture_weights};
use crate::constants::{GIB, KV_BLOCK_TOKENS, MAX_POOL_SLOTS, MIB, WIDER_PREFILL_LANES};
use crate::device::DeviceProfile;
use crate::launch::attention_mma::Arithmetic;
use crate::launch::attention_mma::catalog::{self, DIM, HEADS, KV_HEADS};
use crate::launch::ragged_batch::RAGGED_BUCKETS;
use crate::resident::planning::state_recipe::tensor_state_recipe;
use crate::resident::ragged_program::{
    DescriptorLayout, MAX_LOGITS_READBACK_BYTES, RaggedAttentionInfo, RaggedConfig, RaggedProgram,
    check_eligible_for_profile, readout_rungs,
};
use crate::resident::slot_batch::{SlotPool, narrow_widths};
use crate::resident::{
    ActivationArena, ActivationDtype, DeviceProgram, NarrowElement, ProgramGeometry, ProgramWeights,
};
use infer_core::{Error, ErrorCode, OpId, Result, TensorId};
use infer_ir::{
    DType, DataflowGraph, SparseAttention, StateKind, TensorNode, TensorOp, TensorSpec,
    TensorStorage, ValueHeadOrder,
};

const POOL_WIDTH_STEP: usize = 8;

/// Build a single-layer ragged-eligible paged attention graph with explicit hidden & vocabulary.
fn ragged_attention_fixture(
    hidden: usize,
    vocabulary: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<(DataflowGraph, TensorId)> {
    let mut b = GraphBuilder::new();
    let q_width = query_heads * head_dim;
    let kv_width = kv_heads * head_dim;
    let state = b.tensor(
        vec![64, kv_width],
        TensorStorage::State {
            layer: 0,
            kind: StateKind::AttentionKv,
        },
    )?;
    let emb_w = b.weight(vec![vocabulary, hidden], "embedding")?;
    let q = b.act(q_width)?;
    let k = b.act(kv_width)?;
    let v = b.act(kv_width)?;
    let out = b.act(hidden)?;
    let logits_w = b.weight(vec![vocabulary, hidden], "lm_head")?;
    let logits = b.act(vocabulary)?;
    for target in [q, k, v] {
        b.node(None, TensorOp::Embedding, vec![emb_w], vec![target], vec![])?;
    }
    b.node(
        Some(0),
        TensorOp::Attention {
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
        vec![q, k, v],
        vec![out],
        vec![state],
    )?;
    b.node(
        None,
        TensorOp::Linear,
        vec![out, logits_w],
        vec![logits],
        vec![],
    )?;
    b.graph.hidden = Some(out);
    b.graph.logits = Some(logits);
    Ok((b.graph, state))
}

#[test]
fn slot_pool_ragged_quote_tracks_components_and_pool_preconditions() -> Result<()> {
    let (graph, state) = ragged_attention_fixture(2048, 32_768, HEADS, KV_HEADS, DIM)?;
    let mut weights = fixture_weights();
    weights.activation_dtype = ActivationDtype::Bf16;
    weights.kv_element = NarrowElement::Fp8;
    weights.kv_scales.insert(state, [1.0, 1.0]);
    let recipe = tensor_state_recipe(&graph, &weights)?;
    let profile = fixture_profile();

    let with_ragged = SlotPool::required_bytes(
        &recipe,
        &graph,
        &weights,
        (8, 4096, 4096),
        (1, None),
        (2048, Some((32_768, 256))),
        &profile,
    )?;
    let without_ragged = SlotPool::required_bytes(
        &recipe,
        &graph,
        &weights,
        (8, 4096, 4096),
        (1, None),
        (2048, None),
        &profile,
    )?;
    assert!(with_ragged.ragged > 0);
    assert_eq!(without_ragged.ragged, 0);
    assert_eq!(
        with_ragged.total()? - without_ragged.total()?,
        with_ragged.ragged
    );

    let buckets = vec![16, 32, 64, 128, 256];
    let config = RaggedConfig {
        buckets: buckets.clone(),
        max_segments: 8,
        max_readouts: 8,
        max_kv_pages: 8 * 128,
        hidden: 2048,
        vocabulary: 32_768,
    };
    let attn = check_eligible_for_profile(&profile, &graph, &weights)?;
    assert_eq!(
        with_ragged.ragged,
        RaggedProgram::required_bytes(&graph, &weights, &config, attn)?
    );
    let layout = DescriptorLayout::new(&config, attn)?;
    let expected = ActivationArena::required_bytes_for(&graph, 256, ActivationDtype::Bf16)? as u64
        + ActivationArena::required_bridge_bytes(&graph, &weights, ActivationDtype::Bf16, 256)?
            as u64
        + catalog::workspace_bytes_for(
            Arithmetic::Bf16,
            KV_BLOCK_TOKENS,
            256,
            HEADS * DIM,
            KV_HEADS * DIM,
        )? as u64
        + (256 * HEADS * DIM * 2) as u64 * F32
        + (8 * 2048) as u64 * F32
        + (8 * 32_768) as u64 * F32
        + (layout.total_words as u64) * 4
        + (buckets.len() as u64) * (2 * MIB as u64 + graph.nodes.len() as u64 * 8 * 1024)
        + (readout_rungs(8).len() as u64) * 2 * 512 * 1024
        + 16 * MIB as u64;
    assert_eq!(with_ragged.ragged, expected);

    for (width, verify, tree, prompt_width) in [
        (1, 1, None, 256),
        (8, 3, None, 256),
        (8, 1, Some(8), 256),
        (8, 1, None, 8),
    ] {
        let storage = SlotPool::required_bytes(
            &recipe,
            &graph,
            &weights,
            (width, 4096, 4096),
            (verify, tree),
            (2048, Some((32_768, prompt_width))),
            &profile,
        )?;
        assert_eq!(storage.ragged, 0);
    }
    let mut unpaged = weights;
    unpaged.kv_scales.clear();
    assert_eq!(
        SlotPool::required_bytes(
            &tensor_state_recipe(&graph, &unpaged)?,
            &graph,
            &unpaged,
            (8, 4096, 4096),
            (1, None),
            (2048, Some((32_768, 256))),
            &profile,
        )?
        .ragged,
        0
    );
    Ok(())
}

fn assert_ragged_rejected(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    profile: &DeviceProfile,
) -> Result<()> {
    let err = check_eligible_for_profile(profile, graph, weights)
        .expect_err("expected ragged eligibility check to reject graph");
    assert_eq!(err.code, ErrorCode::Unsupported);
    let recipe = tensor_state_recipe(graph, weights)?;
    let ragged = SlotPool::required_bytes(
        &recipe,
        graph,
        weights,
        (4, 2048, 2048),
        (1, None),
        (1024, Some((16_384, 128))),
        profile,
    )?
    .ragged;
    assert_eq!(ragged, 0);
    Ok(())
}

#[test]
fn slot_pool_ragged_quote_rejects_unsupported_kv_arch_and_ops() -> Result<()> {
    let (graph, state) = ragged_attention_fixture(1024, 16_384, HEADS, KV_HEADS, DIM)?;
    let profile = fixture_profile();

    let mut half_kv = fixture_weights();
    half_kv.kv_element = NarrowElement::F16;
    half_kv.kv_scales.insert(state, [1.0, 1.0]);
    assert_ragged_rejected(&graph, &half_kv, &profile)?;

    let mut fp8_kv = fixture_weights();
    fp8_kv.kv_element = NarrowElement::Fp8;
    fp8_kv.kv_scales.insert(state, [1.0, 1.0]);
    let mut sm80 = profile.clone();
    sm80.architecture = "sm_80".into();
    assert_ragged_rejected(&graph, &fp8_kv, &sm80)?;
    assert!(check_eligible_for_profile(&profile, &graph, &fp8_kv).is_ok());

    let mut bf16_kv = fixture_weights();
    bf16_kv.kv_element = NarrowElement::Bf16;
    bf16_kv.kv_scales.insert(state, [2.0, 1.0]);
    assert_ragged_rejected(&graph, &bf16_kv, &profile)?;
    bf16_kv.kv_scales.insert(state, [1.0, 1.0]);
    assert!(check_eligible_for_profile(&profile, &graph, &bf16_kv).is_ok());

    let mut ple_graph = graph.clone();
    let ple_out = TensorId::new(20)?;
    ple_graph.tensors.push(TensorSpec {
        id: ple_out,
        shape: vec![1024],
        dtype: DType::F32,
        storage: TensorStorage::Activation,
    });
    ple_graph.nodes.push(TensorNode {
        id: OpId::new(20)?,
        layer: Some(0),
        op: TensorOp::PleEmbed { width: 1024 },
        inputs: vec![],
        outputs: vec![ple_out],
        states: vec![],
    });
    assert_ragged_rejected(&ple_graph, &fp8_kv, &profile)?;

    let mut sink_graph = graph.clone();
    sink_graph.nodes[3].inputs.push(TensorId::new(2)?);
    if let TensorOp::Attention { sinks, .. } = &mut sink_graph.nodes[3].op {
        *sinks = true;
    }
    assert_ragged_rejected(&sink_graph, &fp8_kv, &profile)?;

    let mut scaled_graph = graph.clone();
    if let TensorOp::Attention { scale, .. } = &mut scaled_graph.nodes[3].op {
        *scale = Some(0.1);
    }
    assert_ragged_rejected(&scaled_graph, &fp8_kv, &profile)?;

    let mut sparse_graph = graph;
    if let TensorOp::Attention { sparse, .. } = &mut sparse_graph.nodes[3].op {
        *sparse = Some(SparseAttention {
            query_heads: 4,
            kv_heads: 1,
            head_dim: 64,
            compress_ratio: 16,
            budget: 128,
            rotary_dim: 64,
            rope_theta: 10_000.0,
            norm_epsilon: 1e-6,
            norm_offset: 0.0,
        });
    }
    assert_ragged_rejected(&sparse_graph, &fp8_kv, &profile)?;
    Ok(())
}

fn append_delta_node(graph: &mut DataflowGraph) -> Result<()> {
    let spec = |id, shape, storage| TensorSpec {
        id,
        shape,
        dtype: DType::F32,
        storage,
    };
    let (delta_state, decay, bias, delta_out) = (
        TensorId::new(40)?,
        TensorId::new(41)?,
        TensorId::new(42)?,
        TensorId::new(43)?,
    );
    graph.tensors.extend([
        spec(
            delta_state,
            vec![4, 32, 32],
            TensorStorage::State {
                layer: 1,
                kind: StateKind::LinearAttention,
            },
        ),
        spec(
            decay,
            vec![4],
            TensorStorage::Weight {
                slot: "l1.dec".into(),
            },
        ),
        spec(
            bias,
            vec![4],
            TensorStorage::Weight {
                slot: "l1.bias".into(),
            },
        ),
        spec(delta_out, vec![128], TensorStorage::Activation),
    ]);
    graph.nodes.push(TensorNode {
        id: OpId::new(40)?,
        layer: Some(1),
        op: TensorOp::Delta {
            key_heads: 2,
            value_heads: 4,
            key_dim: 32,
            value_dim: 32,
            value_order: ValueHeadOrder::Grouped,
        },
        inputs: vec![
            TensorId::new(3)?,
            TensorId::new(4)?,
            TensorId::new(5)?,
            decay,
            bias,
        ],
        outputs: vec![delta_out],
        states: vec![delta_state],
    });
    Ok(())
}

#[test]
fn ragged_eligibility_enforces_delta_constants_and_conv_kernel() -> Result<()> {
    let profile = fixture_profile();
    let (mut graph, state) = ragged_attention_fixture(1024, 16_384, HEADS, KV_HEADS, DIM)?;
    let mut weights = fixture_weights();
    weights.kv_element = NarrowElement::Fp8;
    weights.kv_scales.insert(state, [1.0, 1.0]);

    let mut bad_conv = graph.clone();
    let (conv_state, conv_out) = (TensorId::new(30)?, TensorId::new(31)?);
    bad_conv.tensors.extend([
        TensorSpec {
            id: conv_state,
            shape: vec![1024, 3],
            dtype: DType::F32,
            storage: TensorStorage::State {
                layer: 1,
                kind: StateKind::Conv,
            },
        },
        TensorSpec {
            id: conv_out,
            shape: vec![1024],
            dtype: DType::F32,
            storage: TensorStorage::Activation,
        },
    ]);
    bad_conv.nodes.push(TensorNode {
        id: OpId::new(30)?,
        layer: Some(1),
        op: TensorOp::Conv {
            channels: 1024,
            kernel: 3,
        },
        inputs: vec![TensorId::new(3)?],
        outputs: vec![conv_out],
        states: vec![conv_state],
    });
    assert_ragged_rejected(&bad_conv, &weights, &profile)?;

    // Delta nodes without bound decay and bias constants in `weights.constants` must be rejected
    // by `check_eligible_for_profile` just as `check_eligible` rejects them at capture time.
    append_delta_node(&mut graph)?;
    assert_ragged_rejected(&graph, &weights, &profile)?;

    // Once eligible at capture time (with constants uploaded on GPU), `RaggedProgram::required_bytes`
    // sizes the hybrid graph directly without needing a `CudaDevice`.
    let attn = RaggedAttentionInfo {
        has_attention: true,
        group_size: HEADS / KV_HEADS,
        cta_tile_q: 16,
        max_q_width: HEADS * DIM,
        max_kv_width: KV_HEADS * DIM,
        uses_nvfp4_kv: false,
    };
    let config = RaggedConfig {
        buckets: vec![16, 32, 64, 128],
        max_segments: 4,
        max_readouts: 4,
        max_kv_pages: 4 * 128,
        hidden: 1024,
        vocabulary: 16_384,
    };
    assert!(RaggedProgram::required_bytes(&graph, &weights, &config, attn)? > 0);
    Ok(())
}

/// Evaluate a target-only pooled serving quote without a live `CudaDevice`.
fn synthetic_pool_quote(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    (hidden, vocabulary): (usize, usize),
    (width, capacity, kv_tokens, prompt_width): (usize, usize, usize, usize),
    include_ragged: bool,
    profile: &DeviceProfile,
) -> Result<PooledServingQuote> {
    let recipe = tensor_state_recipe(graph, weights)?;
    let ragged = include_ragged.then_some((vocabulary, prompt_width));
    let target_pool = SlotPool::required_bytes(
        &recipe,
        graph,
        weights,
        (width, capacity, kv_tokens),
        (1, None),
        (hidden, ragged),
        profile,
    )?;
    let target_pool_bytes = target_pool.total()?;
    let target_homes_bytes = DeviceProgram::target_slot_homes_bytes(
        graph,
        weights,
        (capacity, hidden, vocabulary),
        width,
        profile,
    )?;
    let target_worker_bytes = DeviceProgram::worker_storage_bytes(
        &recipe,
        graph,
        weights,
        (capacity, hidden, vocabulary),
        (prompt_width, kv_tokens),
        profile,
    )?;
    let narrow_count = narrow_widths(graph, width, 1).len();
    let steps = ProgramGeometry::worker(weights, prompt_width).stepped_graphs();
    let graph_headroom_bytes = GraphHeadroom::pooled_with_steps(
        profile,
        graph.nodes.len(),
        width,
        narrow_count,
        false,
        steps,
    )?;
    let total_bytes =
        target_pool_bytes + target_homes_bytes + target_worker_bytes + graph_headroom_bytes;
    Ok(PooledServingQuote {
        width,
        capacity,
        kv_tokens,
        prompt_width,
        target_pool,
        target_pool_bytes,
        draft_pool_bytes: 0,
        target_worker_bytes,
        draft_worker_bytes: 0,
        target_homes_bytes,
        draft_homes_bytes: 0,
        graph_headroom_bytes,
        total_bytes,
    })
}

#[test]
fn funded_pooled_serving_with_ragged_respects_envelope_across_all_knees() -> Result<()> {
    let (graph, state) = attention_graph(1)?;
    let mut profile = fixture_profile();
    profile.total_memory_bytes = 32 * GIB as u64;
    let arena_limit = profile.arena_budget_bytes();
    let (width, capacity, prompt_width) = (4, 2048, 256);
    let max_kv = width * 16_384;

    for kv_element in [
        NarrowElement::Bf16,
        NarrowElement::Fp8,
        NarrowElement::NvFp4,
    ] {
        let mut weights = fixture_weights();
        weights.prefill_width = 1024;
        weights.narrow_prefill_width = 64;
        weights.activation_dtype = ActivationDtype::Bf16;
        weights.attention_profile = crate::AttentionProfile::Bf16;
        weights.kv_element = kv_element;
        weights.kv_scales.insert(state, [1.0, 1.0]);

        let quote_at = |kv_tokens| {
            synthetic_pool_quote(
                &graph,
                &weights,
                (HEADS * DIM, HEADS * DIM),
                (width, capacity, kv_tokens, prompt_width),
                true,
                &profile,
            )
        };
        for target_tokens in [
            width * prompt_width,
            width * prompt_width + 3 * KV_BLOCK_TOKENS,
            capacity + 5 * KV_BLOCK_TOKENS,
            width * 128 * KV_BLOCK_TOKENS + 7 * KV_BLOCK_TOKENS,
        ] {
            let exact = quote_at(target_tokens)?;
            for slack in [0u64, 1, 17] {
                let envelope = exact.total_bytes + slack;
                let funded = funded_pooled_serving_with(
                    (width, capacity, capacity),
                    (max_kv, 0, prompt_width),
                    (envelope, arena_limit),
                    quote_at,
                )?
                .ok_or_else(|| Error::invariant("expected funded pool"))?;
                assert!(funded.total_bytes <= envelope);
                assert!(funded.kv_tokens >= target_tokens);
                if funded.kv_tokens + KV_BLOCK_TOKENS <= max_kv {
                    assert!(quote_at(funded.kv_tokens + KV_BLOCK_TOKENS)?.total_bytes > envelope);
                }
            }
        }
    }
    Ok(())
}

struct RepresentativeModel {
    name: &'static str,
    hidden: usize,
    intermediate: usize,
    vocabulary: usize,
    attn_layers: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_element: NarrowElement,
    capacity: usize,
    prompt_width: usize,
    envelope_gib: u64,
}

const REPRESENTATIVE_MODELS: &[RepresentativeModel] = &[
    RepresentativeModel {
        name: "Dense-3B FP8-KV (24 GiB env)",
        hidden: 2048,
        intermediate: 11_008,
        vocabulary: 151_936,
        attn_layers: 36,
        query_heads: 16,
        kv_heads: 2,
        head_dim: 128,
        kv_element: NarrowElement::Fp8,
        capacity: 32_768,
        prompt_width: 1024,
        envelope_gib: 24,
    },
    RepresentativeModel {
        name: "Dense-3B FP8-KV (4 GiB tight env)",
        hidden: 2048,
        intermediate: 11_008,
        vocabulary: 151_936,
        attn_layers: 36,
        query_heads: 16,
        kv_heads: 2,
        head_dim: 128,
        kv_element: NarrowElement::Fp8,
        capacity: 32_768,
        prompt_width: 1024,
        envelope_gib: 4,
    },
    RepresentativeModel {
        name: "Dense-8B FP8-KV (12 GiB env)",
        hidden: 4096,
        intermediate: 14_336,
        vocabulary: 128_256,
        attn_layers: 32,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        kv_element: NarrowElement::Fp8,
        capacity: 32_768,
        prompt_width: 1024,
        envelope_gib: 12,
    },
    RepresentativeModel {
        name: "Dense-8B BF16-KV (12 GiB env)",
        hidden: 4096,
        intermediate: 14_336,
        vocabulary: 128_256,
        attn_layers: 32,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        kv_element: NarrowElement::Bf16,
        capacity: 32_768,
        prompt_width: 1024,
        envelope_gib: 12,
    },
    RepresentativeModel {
        name: "Dense-8B NVFP4-KV (12 GiB env)",
        hidden: 4096,
        intermediate: 14_336,
        vocabulary: 128_256,
        attn_layers: 32,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        kv_element: NarrowElement::NvFp4,
        capacity: 32_768,
        prompt_width: 1024,
        envelope_gib: 12,
    },
    RepresentativeModel {
        name: "Dense-8B FP8-KV (4 GiB tight env)",
        hidden: 4096,
        intermediate: 14_336,
        vocabulary: 128_256,
        attn_layers: 32,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        kv_element: NarrowElement::Fp8,
        capacity: 32_768,
        prompt_width: 1024,
        envelope_gib: 4,
    },
    RepresentativeModel {
        name: "Dense-27B FP8-KV (12 GiB env)",
        hidden: 5120,
        intermediate: 17_408,
        vocabulary: 248_320,
        attn_layers: 64,
        query_heads: 24,
        kv_heads: 4,
        head_dim: 256,
        kv_element: NarrowElement::Fp8,
        capacity: 32_768,
        prompt_width: 1024,
        envelope_gib: 12,
    },
    RepresentativeModel {
        name: "Dense-27B FP8-KV (6 GiB tight env)",
        hidden: 5120,
        intermediate: 17_408,
        vocabulary: 248_320,
        attn_layers: 64,
        query_heads: 24,
        kv_heads: 4,
        head_dim: 256,
        kv_element: NarrowElement::Fp8,
        capacity: 32_768,
        prompt_width: 1024,
        envelope_gib: 6,
    },
];

struct GraphBuilder {
    graph: DataflowGraph,
    next_t: u64,
    next_o: u64,
}

impl GraphBuilder {
    fn new() -> Self {
        Self {
            graph: DataflowGraph::default(),
            next_t: 1,
            next_o: 1,
        }
    }

    fn tensor(&mut self, shape: Vec<usize>, storage: TensorStorage) -> Result<TensorId> {
        let id = TensorId::new(self.next_t)?;
        self.next_t += 1;
        self.graph.tensors.push(TensorSpec {
            id,
            shape,
            dtype: DType::F32,
            storage,
        });
        Ok(id)
    }

    fn act(&mut self, len: usize) -> Result<TensorId> {
        self.tensor(vec![len], TensorStorage::Activation)
    }

    fn weight(&mut self, shape: Vec<usize>, slot: impl Into<String>) -> Result<TensorId> {
        self.tensor(shape, TensorStorage::Weight { slot: slot.into() })
    }

    fn node(
        &mut self,
        layer: Option<usize>,
        op: TensorOp,
        inputs: Vec<TensorId>,
        outputs: Vec<TensorId>,
        states: Vec<TensorId>,
    ) -> Result<()> {
        let id = OpId::new(self.next_o)?;
        self.next_o += 1;
        self.graph.nodes.push(TensorNode {
            id,
            layer,
            op,
            inputs,
            outputs,
            states,
        });
        Ok(())
    }

    fn add_attention_layer(
        &mut self,
        weights: &mut ProgramWeights,
        spec: &RepresentativeModel,
        layer: usize,
        cur: TensorId,
    ) -> Result<TensorId> {
        let q_width = spec.query_heads * spec.head_dim;
        let kv_width = spec.kv_heads * spec.head_dim;
        let state = self.tensor(
            vec![64, kv_width],
            TensorStorage::State {
                layer,
                kind: StateKind::AttentionKv,
            },
        )?;
        weights.kv_scales.insert(state, [1.0, 1.0]);
        let q = self.act(q_width)?;
        let k = self.act(kv_width)?;
        let v = self.act(kv_width)?;
        let attn_out = self.act(q_width)?;
        let ffn = self.act(spec.intermediate)?;
        let next = self.act(spec.hidden)?;
        let wq = self.weight(vec![q_width, spec.hidden], format!("l{layer}.q"))?;
        let wk = self.weight(vec![kv_width, spec.hidden], format!("l{layer}.k"))?;
        let wv = self.weight(vec![kv_width, spec.hidden], format!("l{layer}.v"))?;
        let wup = self.weight(vec![spec.intermediate, q_width], format!("l{layer}.up"))?;
        let wdn = self.weight(vec![spec.hidden, spec.intermediate], format!("l{layer}.dn"))?;
        self.node(
            Some(layer),
            TensorOp::Linear,
            vec![cur, wq],
            vec![q],
            vec![],
        )?;
        self.node(
            Some(layer),
            TensorOp::Linear,
            vec![cur, wk],
            vec![k],
            vec![],
        )?;
        self.node(
            Some(layer),
            TensorOp::Linear,
            vec![cur, wv],
            vec![v],
            vec![],
        )?;
        self.node(
            Some(layer),
            TensorOp::Attention {
                query_heads: spec.query_heads,
                kv_heads: spec.kv_heads,
                head_dim: spec.head_dim,
                window: None,
                bias: None,
                sinks: false,
                bidirectional: false,
                scale: None,
                sparse: None,
            },
            vec![q, k, v],
            vec![attn_out],
            vec![state],
        )?;
        self.node(
            Some(layer),
            TensorOp::Linear,
            vec![attn_out, wup],
            vec![ffn],
            vec![],
        )?;
        self.node(
            Some(layer),
            TensorOp::Linear,
            vec![ffn, wdn],
            vec![next],
            vec![],
        )?;
        Ok(next)
    }
}

fn build_representative_graph(
    spec: &RepresentativeModel,
) -> Result<(DataflowGraph, ProgramWeights)> {
    let mut builder = GraphBuilder::new();
    let mut weights = fixture_weights();
    weights.activation_dtype = ActivationDtype::Bf16;
    weights.recurrent_profile = crate::RecurrentProfile::Bf16;
    weights.attention_profile = crate::AttentionProfile::Bf16;
    weights.kv_element = spec.kv_element;
    weights.prefill_width = spec.prompt_width;
    weights.narrow_prefill_width = 64;

    let emb_w = builder.weight(vec![spec.vocabulary, spec.hidden], "emb")?;
    let mut cur = builder.act(spec.hidden)?;
    builder.node(None, TensorOp::Embedding, vec![emb_w], vec![cur], vec![])?;
    for layer in 0..spec.attn_layers {
        cur = builder.add_attention_layer(&mut weights, spec, layer, cur)?;
    }
    let head_w = builder.weight(vec![spec.vocabulary, spec.hidden], "head")?;
    let logits = builder.act(spec.vocabulary)?;
    builder.node(
        None,
        TensorOp::Linear,
        vec![cur, head_w],
        vec![logits],
        vec![],
    )?;
    builder.graph.hidden = Some(cur);
    builder.graph.logits = Some(logits);
    Ok((builder.graph, weights))
}

fn plan_widest(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    spec: &RepresentativeModel,
    include_ragged: bool,
    profile: &DeviceProfile,
) -> Result<Option<PooledServingQuote>> {
    let maximum = MAX_POOL_SLOTS;
    let envelope = spec.envelope_gib * GIB as u64;
    let arena_limit = profile.arena_budget_bytes();
    let minimum_prompt = (spec.prompt_width / 2)
        .max(WIDER_PREFILL_LANES)
        .min(spec.prompt_width);
    let ladder = move |width: &usize| {
        *width == maximum || *width < POOL_WIDTH_STEP || width.is_multiple_of(POOL_WIDTH_STEP)
    };
    for width in (1..=maximum).rev().filter(ladder) {
        let mut prompt_width = spec.prompt_width;
        loop {
            let max_kv = width.saturating_mul(spec.capacity);
            let quote = funded_pooled_serving_with(
                (width, spec.capacity, spec.capacity),
                (max_kv, 0, prompt_width),
                (envelope, arena_limit),
                |kv_tokens| {
                    synthetic_pool_quote(
                        graph,
                        weights,
                        (spec.hidden, spec.vocabulary),
                        (width, spec.capacity, kv_tokens, prompt_width),
                        include_ragged,
                        profile,
                    )
                },
            )?;
            if let Some(quote) = quote {
                return Ok(Some(quote));
            }
            if prompt_width <= minimum_prompt {
                break;
            }
            prompt_width = (prompt_width / 2).max(minimum_prompt);
        }
    }
    Ok(None)
}

#[test]
fn ragged_quote_accounts_for_slot_and_kv_impact_on_representative_models() -> Result<()> {
    let mut profile = fixture_profile();
    profile.total_memory_bytes = 32 * GIB as u64;
    let mut saw_slot_reduction = false;
    let mut saw_kv_reduction = false;
    for spec in REPRESENTATIVE_MODELS {
        let (graph, weights) = build_representative_graph(spec)?;
        let before = plan_widest(&graph, &weights, spec, false, &profile)?
            .ok_or_else(|| Error::invariant(format!("before plan missing for {}", spec.name)))?;
        let after = plan_widest(&graph, &weights, spec, true, &profile)?
            .ok_or_else(|| Error::invariant(format!("after plan missing for {}", spec.name)))?;
        assert!(after.target_pool.ragged > 0 || after.width < 2);
        assert!(after.width <= before.width);
        assert!(after.total_bytes <= spec.envelope_gib * GIB as u64);
        if after.width < before.width {
            saw_slot_reduction = true;
        } else {
            assert!(after.kv_tokens <= before.kv_tokens);
            if after.kv_tokens < before.kv_tokens {
                saw_kv_reduction = true;
            }
        }
    }
    assert!(saw_slot_reduction);
    assert!(saw_kv_reduction);
    let max_readouts_cap = (MAX_LOGITS_READBACK_BYTES / (248_320 * 4)).max(1);
    assert_eq!(max_readouts_cap, 67);
    assert_eq!(RAGGED_BUCKETS.last(), Some(&1024));
    Ok(())
}
