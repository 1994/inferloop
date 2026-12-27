use super::super::super::budget::{
    GraphHeadroom, PooledServingModel, plans_allow_wider_prefill, pooled_serving_quote_for,
    widest_funded_at_prompt_width,
};
use super::super::super::{PromptHeadroomContext, select_prompt_width};
use super::fixture_weights;
use crate::AttentionProfile;
use crate::RecurrentProfile;
use crate::constants::{BASE_WIDEST_PREFILL_LANES, GIB, MAX_POOL_SLOTS, WIDEST_PREFILL_LANES};
use crate::device::DeviceProfile;
use crate::resident::block_draft::{Geometry as DraftGeometry, GeometryQuote};
use crate::resident::planning::draft_quote::DraftQuote;
use crate::resident::planning::state_recipe::tensor_state_recipe;
use crate::resident::weights::activation::ActivationDtype;
use crate::resident::weights::format::Format;
use crate::resident::{NarrowElement, ProgramGeometry, ProgramWeights, PromptBoundary};
use infer_core::{ModelId, OpId, Result, TensorId};
use infer_ir::{
    BackboneKind, DType, DataflowGraph, FeedForward, Head, Modality, ModelIr, PositionSpec, Rotary,
    StateKind, TensorNode, TensorOp, TensorSpec, TensorStorage, ValueHeadOrder,
};
use infer_speculation::DraftPooling;

struct HybridSpec {
    hidden: usize,
    intermediate: usize,
    vocabulary: usize,
    max_sequence: usize,
    attn_layers: usize,
    delta_layers: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    key_heads: usize,
    value_heads: usize,
    gdn_dim: usize,
    conv_channels: usize,
    activation_dtype: ActivationDtype,
    kv_element: NarrowElement,
    has_features: bool,
    fp8_inputs: bool,
    fp4_inputs: bool,
}

const QWEN_27B_FP8: HybridSpec = HybridSpec {
    hidden: 5120,
    intermediate: 17_408,
    vocabulary: 248_320,
    max_sequence: 131_072,
    attn_layers: 16,
    delta_layers: 48,
    query_heads: 24,
    kv_heads: 4,
    head_dim: 256,
    key_heads: 16,
    value_heads: 48,
    gdn_dim: 128,
    conv_channels: 10_240,
    activation_dtype: ActivationDtype::Bf16,
    kv_element: NarrowElement::Bf16,
    has_features: true,
    fp8_inputs: true,
    fp4_inputs: false,
};

const QWEN_27B_NVFP4: HybridSpec = HybridSpec {
    activation_dtype: ActivationDtype::F32,
    kv_element: NarrowElement::NvFp4,
    fp8_inputs: false,
    fp4_inputs: true,
    ..QWEN_27B_FP8
};

const QWEN_2B_FP8: HybridSpec = HybridSpec {
    hidden: 2048,
    intermediate: 6144,
    vocabulary: 248_320,
    max_sequence: 262_144,
    attn_layers: 6,
    delta_layers: 18,
    query_heads: 8,
    kv_heads: 2,
    head_dim: 256,
    key_heads: 16,
    value_heads: 16,
    gdn_dim: 128,
    conv_channels: 6144,
    activation_dtype: ActivationDtype::Bf16,
    kv_element: NarrowElement::Fp8,
    has_features: false,
    fp8_inputs: true,
    fp4_inputs: false,
};

fn h200_profile() -> DeviceProfile {
    DeviceProfile {
        name: "NVIDIA H200".into(),
        architecture: "sm_90".into(),
        multiprocessors: 132,
        total_memory_bytes: 141 * GIB as u64,
        memory_clock_khz: 2_619_000,
        memory_bus_width_bits: 4608,
        l2_cache_bytes: 50 * 1024 * 1024,
    }
}

fn rtx5090_profile() -> DeviceProfile {
    DeviceProfile {
        name: "NVIDIA GeForce RTX 5090".into(),
        architecture: "sm_120".into(),
        multiprocessors: 170,
        total_memory_bytes: 32 * GIB as u64,
        memory_clock_khz: 14_001_000,
        memory_bus_width_bits: 512,
        l2_cache_bytes: 96 * 1024 * 1024,
    }
}

fn dflash2_27b_quote() -> GeometryQuote {
    GeometryQuote {
        geometry: DraftGeometry {
            hidden: 5120,
            intermediate: 17_408,
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            vocabulary: 248_320,
            block: 8,
            window: 2048,
            rank: 16,
            top_k: 16,
            groups: 32,
            group_size: 160,
            mask_token: 0,
            epsilon: 1e-6,
            causal: false,
            spine: None,
        },
        layers: 5,
    }
}

struct HybridGraphBuilder<'a> {
    spec: &'a HybridSpec,
    graph: DataflowGraph,
    weights: ProgramWeights,
    next_t: u64,
    next_o: u64,
}

impl<'a> HybridGraphBuilder<'a> {
    fn new(spec: &'a HybridSpec) -> Self {
        let mut weights = fixture_weights();
        weights.activation_dtype = spec.activation_dtype;
        weights.attention_profile = AttentionProfile::Bf16;
        weights.recurrent_profile = RecurrentProfile::Bf16;
        weights.kv_element = spec.kv_element;
        weights.prompt_boundary = if spec.has_features {
            PromptBoundary::InsideGraph
        } else {
            PromptBoundary::SplitsReplay
        };
        Self {
            spec,
            graph: DataflowGraph::default(),
            weights,
            next_t: 1,
            next_o: 1,
        }
    }

    fn push_tensor(&mut self, shape: Vec<usize>, storage: TensorStorage) -> Result<TensorId> {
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

    fn push_node(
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

    fn register_proj(&mut self, w: TensorId) {
        if self.spec.fp8_inputs {
            self.weights.fp8_inputs.insert(w);
            self.weights.test_formats.insert(w, Format::Fp8Block);
        } else if self.spec.fp4_inputs {
            self.weights.input_scales.insert(w, 1.0);
            self.weights.test_formats.insert(w, Format::Fp4);
        } else {
            self.weights.test_formats.insert(w, Format::Dense);
        }
    }

    fn add_linear(
        &mut self,
        layer: Option<usize>,
        input: TensorId,
        rows: usize,
        cols: usize,
        slot: String,
    ) -> Result<TensorId> {
        let w = self.push_tensor(vec![rows, cols], TensorStorage::Weight { slot })?;
        self.register_proj(w);
        let out = self.push_tensor(vec![rows], TensorStorage::Activation)?;
        self.push_node(layer, TensorOp::Linear, vec![input, w], vec![out], vec![])?;
        Ok(out)
    }

    fn add_attention_layer(&mut self, layer: usize, cur: TensorId) -> Result<TensorId> {
        let q_width = self.spec.query_heads * self.spec.head_dim;
        let kv_width = self.spec.kv_heads * self.spec.head_dim;
        let kv_state = self.push_tensor(
            vec![64, kv_width],
            TensorStorage::State {
                layer,
                kind: StateKind::AttentionKv,
            },
        )?;
        self.weights.kv_scales.insert(kv_state, [1.0, 1.0]);
        let q = self.add_linear(
            Some(layer),
            cur,
            q_width,
            self.spec.hidden,
            format!("l{layer}.q"),
        )?;
        let k = self.add_linear(
            Some(layer),
            cur,
            kv_width,
            self.spec.hidden,
            format!("l{layer}.k"),
        )?;
        let v = self.add_linear(
            Some(layer),
            cur,
            kv_width,
            self.spec.hidden,
            format!("l{layer}.v"),
        )?;
        let attn_out = self.push_tensor(vec![q_width], TensorStorage::Activation)?;
        self.push_node(
            Some(layer),
            TensorOp::Attention {
                query_heads: self.spec.query_heads,
                kv_heads: self.spec.kv_heads,
                head_dim: self.spec.head_dim,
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
        self.add_linear(
            Some(layer),
            attn_out,
            self.spec.hidden,
            q_width,
            format!("l{layer}.o"),
        )
    }

    fn add_delta_layer(&mut self, layer: usize, cur: TensorId) -> Result<TensorId> {
        let conv_state = self.push_tensor(
            vec![self.spec.conv_channels, 4],
            TensorStorage::State {
                layer,
                kind: StateKind::Conv,
            },
        )?;
        let delta_state = self.push_tensor(
            vec![self.spec.value_heads, self.spec.gdn_dim, self.spec.gdn_dim],
            TensorStorage::State {
                layer,
                kind: StateKind::LinearAttention,
            },
        )?;
        let qkv_in = self.add_linear(
            Some(layer),
            cur,
            self.spec.conv_channels,
            self.spec.hidden,
            format!("l{layer}.qkv"),
        )?;
        let conv_out =
            self.push_tensor(vec![self.spec.conv_channels], TensorStorage::Activation)?;
        let beta = self.add_linear(
            Some(layer),
            cur,
            self.spec.value_heads,
            self.spec.hidden,
            format!("l{layer}.beta"),
        )?;
        let alpha = self.add_linear(
            Some(layer),
            cur,
            self.spec.value_heads,
            self.spec.hidden,
            format!("l{layer}.alpha"),
        )?;
        let delta_out = self.push_tensor(
            vec![self.spec.value_heads * self.spec.gdn_dim],
            TensorStorage::Activation,
        )?;
        self.push_node(
            Some(layer),
            TensorOp::Conv {
                channels: self.spec.conv_channels,
                kernel: 4,
            },
            vec![qkv_in],
            vec![conv_out],
            vec![conv_state],
        )?;
        self.push_node(
            Some(layer),
            TensorOp::Delta {
                key_heads: self.spec.key_heads,
                value_heads: self.spec.value_heads,
                key_dim: self.spec.gdn_dim,
                value_dim: self.spec.gdn_dim,
                value_order: ValueHeadOrder::Grouped,
            },
            vec![conv_out, beta, alpha],
            vec![delta_out],
            vec![delta_state],
        )?;
        self.add_linear(
            Some(layer),
            delta_out,
            self.spec.hidden,
            self.spec.value_heads * self.spec.gdn_dim,
            format!("l{layer}.out"),
        )
    }

    fn add_mlp(&mut self, layer: usize, mixer_out: TensorId) -> Result<TensorId> {
        let gate = self.add_linear(
            Some(layer),
            mixer_out,
            self.spec.intermediate,
            self.spec.hidden,
            format!("l{layer}.gate"),
        )?;
        let up = self.add_linear(
            Some(layer),
            mixer_out,
            self.spec.intermediate,
            self.spec.hidden,
            format!("l{layer}.up"),
        )?;
        let mul = self.push_tensor(vec![self.spec.intermediate], TensorStorage::Activation)?;
        self.push_node(
            Some(layer),
            TensorOp::Multiply,
            vec![gate, up],
            vec![mul],
            vec![],
        )?;
        self.add_linear(
            Some(layer),
            mul,
            self.spec.hidden,
            self.spec.intermediate,
            format!("l{layer}.dn"),
        )
    }

    fn build(mut self) -> Result<(ModelIr, DataflowGraph, ProgramWeights)> {
        let emb_w = self.push_tensor(
            vec![self.spec.vocabulary, self.spec.hidden],
            TensorStorage::Weight { slot: "emb".into() },
        )?;
        let mut cur = self.push_tensor(vec![self.spec.hidden], TensorStorage::Activation)?;
        self.push_node(None, TensorOp::Embedding, vec![emb_w], vec![cur], vec![])?;
        let mut taps = Vec::new();
        let total_layers = self.spec.attn_layers + self.spec.delta_layers;
        let mut attn_added = 0usize;
        for layer in 0..total_layers {
            let is_attn = attn_added < self.spec.attn_layers
                && (layer % 4 == 3 || layer >= self.spec.delta_layers);
            let mixer_out = if is_attn {
                attn_added += 1;
                self.add_attention_layer(layer, cur)?
            } else {
                self.add_delta_layer(layer, cur)?
            };
            cur = self.add_mlp(layer, mixer_out)?;
            if self.spec.has_features && taps.len() < 5 && layer % 12 == 0 {
                taps.push(cur);
            }
        }
        let head_w = self.push_tensor(
            vec![self.spec.vocabulary, self.spec.hidden],
            TensorStorage::Weight {
                slot: "lm_head".into(),
            },
        )?;
        self.weights.test_formats.insert(head_w, Format::Dense);
        let logits = self.push_tensor(vec![self.spec.vocabulary], TensorStorage::Activation)?;
        self.push_node(
            None,
            TensorOp::Linear,
            vec![cur, head_w],
            vec![logits],
            vec![],
        )?;
        self.graph.hidden = Some(cur);
        self.graph.logits = Some(logits);
        if self.spec.has_features {
            let features = self.push_tensor(
                vec![taps.len() * self.spec.hidden],
                TensorStorage::Activation,
            )?;
            self.push_node(None, TensorOp::Concat, taps, vec![features], vec![])?;
            self.graph.features = Some(features);
        }
        let model = ModelIr {
            id: ModelId::new(1)?,
            backbone: BackboneKind::Hybrid,
            vocab_size: self.spec.vocabulary,
            hidden_size: self.spec.hidden,
            max_sequence: self.spec.max_sequence,
            mixers: Vec::new(),
            feed_forward: FeedForward::Dense {
                intermediate: self.spec.intermediate,
            },
            position: PositionSpec::Rotary(Rotary {
                rope_theta: 10_000_000.0,
                rotary_fraction: 0.25,
                multimodal_sections: Vec::new(),
                interleaved: false,
            }),
            norm_epsilon: 1e-6,
            norm_weight_offset: 1.0,
            heads: vec![Head::LanguageModel],
            modalities: vec![Modality::Text],
            state: Vec::new(),
            tied_embeddings: false,
            media_features: 0,
            embedding_dim: None,
            default_pooling: None,
            topology: None,
            ple: None,
        };
        Ok((model, self.graph, self.weights))
    }
}

fn build_hybrid_model(spec: &HybridSpec) -> Result<(ModelIr, DataflowGraph, ProgramWeights)> {
    HybridGraphBuilder::new(spec).build()
}

#[test]
fn h200_27b_fp8_dflash2_unlocks_4096_while_preserving_serving_slots_and_margin() -> Result<()> {
    let profile = h200_profile();
    let (model, graph, mut weights) = build_hybrid_model(&QWEN_27B_FP8)?;
    let recipe = tensor_state_recipe(&graph, &weights)?;
    let draft = dflash2_27b_quote();
    // 141 GiB H200 at 0.90 util (~126.9 GiB ceiling) minus ~33 GiB (27B FP8 + DFlash2 + driver).
    let remaining_vram = 93 * GIB as u64;
    let headroom = PromptHeadroomContext {
        state_recipe: &recipe,
        model: &model,
        draft_quote: Some(&draft),
        verify: 8,
        self_draft_tree_budget: None,
        pooling: DraftPooling::Pooled,
        ragged_eligible: false,
        slot_capacity: model.max_sequence,
        remaining_vram,
    };
    select_prompt_width(&graph, true, &profile, &headroom, None, &mut weights)?;
    assert_eq!(weights.prefill_width, WIDEST_PREFILL_LANES);
    assert_eq!(weights.narrow_prefill_width, 64);

    // Verify 4096 preserves full serving concurrency and fits cleanly inside 141 GiB with margin.
    let maximum = profile.resident_states().min(MAX_POOL_SLOTS);
    let rings = draft.fixed_bytes(maximum)?;
    let envelope = remaining_vram - rings;
    let quote_4096 = widest_funded_at_prompt_width(
        &PooledServingModel {
            state_recipe: &recipe,
            graph: &graph,
            weights: &weights,
            draft: None,
            draft_quote: Some(&draft),
            hidden: model.hidden_size,
            vocabulary: model.vocab_size,
            verify: 8,
            self_draft_tree_budget: None,
            ragged_eligible: false,
        },
        &profile,
        DraftPooling::Pooled,
        (model.max_sequence, model.max_sequence, maximum),
        envelope,
        WIDEST_PREFILL_LANES,
    )?
    .expect("H200 27B-FP8+DFlash2 must fund a pooled serving plan at 4096");
    weights.prefill_width = BASE_WIDEST_PREFILL_LANES;
    let quote_2048 = widest_funded_at_prompt_width(
        &PooledServingModel {
            state_recipe: &recipe,
            graph: &graph,
            weights: &weights,
            draft: None,
            draft_quote: Some(&draft),
            hidden: model.hidden_size,
            vocabulary: model.vocab_size,
            verify: 8,
            self_draft_tree_budget: None,
            ragged_eligible: false,
        },
        &profile,
        DraftPooling::Pooled,
        (model.max_sequence, model.max_sequence, maximum),
        envelope,
        BASE_WIDEST_PREFILL_LANES,
    )?
    .expect("H200 27B-FP8+DFlash2 must fund a pooled serving plan at 2048");
    assert_eq!(quote_4096.width, quote_2048.width);
    assert!(quote_4096.target_worker_bytes > quote_2048.target_worker_bytes);
    assert!(quote_4096.graph_headroom_bytes > quote_2048.graph_headroom_bytes);
    let weights_and_driver = 33 * GIB as u64;
    assert!(
        weights_and_driver + rings + quote_4096.total_bytes < profile.total_memory_bytes,
        "H200 4096 serving footprint must stay strictly below 141 GiB"
    );
    Ok(())
}

#[test]
fn rtx5090_27b_nvfp4_dflash2_stays_at_2048_to_protect_kv_and_slots() -> Result<()> {
    let profile = rtx5090_profile();
    let (model, graph, mut weights) = build_hybrid_model(&QWEN_27B_NVFP4)?;
    let recipe = tensor_state_recipe(&graph, &weights)?;
    let draft = dflash2_27b_quote();
    // 32 GiB RTX 5090 at 0.90 util (~28.8 GiB) and 0.95 util (~30.4 GiB) minus ~21 GiB weights.
    for remaining_vram in [6 * GIB as u64, 7 * GIB as u64, 9 * GIB as u64] {
        weights.prefill_width = 32;
        weights.narrow_prefill_width = 0;
        let headroom = PromptHeadroomContext {
            state_recipe: &recipe,
            model: &model,
            draft_quote: Some(&draft),
            verify: 8,
            self_draft_tree_budget: None,
            pooling: DraftPooling::Pooled,
            ragged_eligible: false,
            slot_capacity: model.max_sequence,
            remaining_vram,
        };
        select_prompt_width(&graph, true, &profile, &headroom, None, &mut weights)?;
        assert!(
            weights.prefill_width <= BASE_WIDEST_PREFILL_LANES,
            "RTX 5090 27B-NVFP4+DFlash2 with {} GiB remaining must not widen past 2048 (got {})",
            remaining_vram / GIB as u64,
            weights.prefill_width
        );
    }
    Ok(())
}

#[test]
fn rtx5090_2b_fp8_block_unlocks_4096_cleanly() -> Result<()> {
    let profile = rtx5090_profile();
    let (model, graph, mut weights) = build_hybrid_model(&QWEN_2B_FP8)?;
    let recipe = tensor_state_recipe(&graph, &weights)?;
    // 32 GiB RTX 5090 at 0.90 util (~28.8 GiB) minus ~3.2 GiB (2B FP8 weights + driver).
    let remaining_vram = 25 * GIB as u64;
    let headroom = PromptHeadroomContext {
        state_recipe: &recipe,
        model: &model,
        draft_quote: None,
        verify: 1,
        self_draft_tree_budget: None,
        pooling: DraftPooling::Separate,
        ragged_eligible: true,
        slot_capacity: model.max_sequence,
        remaining_vram,
    };
    select_prompt_width(&graph, true, &profile, &headroom, None, &mut weights)?;
    assert_eq!(weights.prefill_width, WIDEST_PREFILL_LANES);
    assert_eq!(weights.narrow_prefill_width, 64);

    // Verify `DeviceProgram`, `PromptScratch`, and `GraphHeadroom` accurately quote 4096 vs 2048.
    let quote_4096 = pooled_serving_quote_for(
        &PooledServingModel {
            state_recipe: &recipe,
            graph: &graph,
            weights: &weights,
            draft: None,
            draft_quote: None,
            hidden: model.hidden_size,
            vocabulary: model.vocab_size,
            verify: 1,
            self_draft_tree_budget: None,
            ragged_eligible: true,
        },
        &profile,
        (64, model.max_sequence, 64 * 4096, WIDEST_PREFILL_LANES),
    )?;
    let quote_2048 = pooled_serving_quote_for(
        &PooledServingModel {
            state_recipe: &recipe,
            graph: &graph,
            weights: &weights,
            draft: None,
            draft_quote: None,
            hidden: model.hidden_size,
            vocabulary: model.vocab_size,
            verify: 1,
            self_draft_tree_budget: None,
            ragged_eligible: true,
        },
        &profile,
        (64, model.max_sequence, 64 * 4096, BASE_WIDEST_PREFILL_LANES),
    )?;
    assert_eq!(quote_4096.prompt_width, WIDEST_PREFILL_LANES);
    assert!(quote_4096.target_worker_bytes > quote_2048.target_worker_bytes);
    assert!(quote_4096.graph_headroom_bytes > quote_2048.graph_headroom_bytes);
    assert!(quote_4096.total_bytes < remaining_vram);

    // Short `--max-model-len` below 4096 must stay at 2048 instead of capturing dead 4096 graphs.
    let mut capped_weights = build_hybrid_model(&QWEN_2B_FP8)?.2;
    let capped = PromptHeadroomContext {
        slot_capacity: BASE_WIDEST_PREFILL_LANES,
        ..headroom
    };
    select_prompt_width(&graph, true, &profile, &capped, None, &mut capped_weights)?;
    assert_eq!(capped_weights.prefill_width, BASE_WIDEST_PREFILL_LANES);
    Ok(())
}

#[test]
fn headroom_guardrail_rejects_any_slot_shrinkage_or_excessive_kv_displacement() -> Result<()> {
    let profile = rtx5090_profile();
    let (model, graph, mut weights) = build_hybrid_model(&QWEN_2B_FP8)?;
    let recipe = tensor_state_recipe(&graph, &weights)?;
    weights.prefill_width = BASE_WIDEST_PREFILL_LANES;
    weights.narrow_prefill_width = 64;
    let base_quote = pooled_serving_quote_for(
        &PooledServingModel {
            state_recipe: &recipe,
            graph: &graph,
            weights: &weights,
            draft: None,
            draft_quote: None,
            hidden: model.hidden_size,
            vocabulary: model.vocab_size,
            verify: 1,
            self_draft_tree_budget: None,
            ragged_eligible: true,
        },
        &profile,
        (16, 32_768, 65_536, BASE_WIDEST_PREFILL_LANES),
    )?;
    let mut shrunk_slots = base_quote;
    shrunk_slots.width = 12;
    shrunk_slots.prompt_width = WIDEST_PREFILL_LANES;
    assert!(!plans_allow_wider_prefill(
        &base_quote,
        &shrunk_slots,
        100 * GIB as u64,
        BASE_WIDEST_PREFILL_LANES,
        WIDEST_PREFILL_LANES,
    ));

    let mut starved_kv = base_quote;
    starved_kv.prompt_width = WIDEST_PREFILL_LANES;
    starved_kv.kv_tokens = base_quote.kv_tokens - base_quote.kv_tokens / 8;
    assert!(!plans_allow_wider_prefill(
        &base_quote,
        &starved_kv,
        100 * GIB as u64,
        BASE_WIDEST_PREFILL_LANES,
        WIDEST_PREFILL_LANES,
    ));

    // Pooled worker graph headroom charges the extra 4096 graphs on top of stepped graphs.
    let g_2048 = ProgramGeometry::from_flags(1, BASE_WIDEST_PREFILL_LANES, 64, false, true);
    let g_4096 = ProgramGeometry::from_flags(1, WIDEST_PREFILL_LANES, 64, false, true);
    let hr_2048 =
        GraphHeadroom::pooled_for_worker(&profile, graph.nodes.len(), 16, 3, false, g_2048)?;
    let hr_4096 =
        GraphHeadroom::pooled_for_worker(&profile, graph.nodes.len(), 16, 3, false, g_4096)?;
    assert!(hr_4096 > hr_2048);
    Ok(())
}
