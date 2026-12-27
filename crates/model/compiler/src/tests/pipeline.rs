use crate::{
    CompileContext, PassPipeline, compile, lower, plan_graph, sibling_projection_pairs,
    validate_precision,
};
use infer_core::{DeviceId, ErrorCode, KernelId, ModelId, OpId, ProgramId, Result, TensorId};
use infer_ir::{
    BackboneKind, BackendKind, CapabilityRequirements, DType, DataflowGraph, DeviceBackend,
    DeviceCapabilities, DispatchTrack, FeedForward, FusedRegionKind, Head, Mixer, Modality,
    ModelIr, NvidiaArchitecture, NvidiaCapabilities, Operation, PlanStep, PositionSpec,
    PrecisionPlan, Rotary, RouteScoring, ScaleGranularity, ScaleSpec, SpeculationCapability,
    TensorLayout, TensorNode, TensorOp, TensorSpec, TensorStorage, ValueHeadOrder,
};
use infer_kernel_api::KernelRegistry;
use infer_spi::{KernelProvider, KernelRegistration, SourceLocation};
use std::collections::BTreeSet;

struct F32SiluProvider;

impl KernelProvider for F32SiluProvider {
    fn kernels(&self) -> Vec<KernelRegistration> {
        vec![KernelRegistration {
            backend: BackendKind::Cuda,
            id: KernelId::ONE,
            operation: Operation::Silu,
            precision: PrecisionPlan::f32(),
            requirements: CapabilityRequirements {
                compute_dtypes: vec![DType::F32],
                ..CapabilityRequirements::default()
            },
            max_shape_elements: 1024,
            workspace_bytes: 0,
            priority: 0,
            estimated_ns: 1,
            source: SourceLocation {
                crate_name: env!("CARGO_PKG_NAME").into(),
                file: file!().into(),
                function: "F32SiluProvider::kernels".into(),
            },
        }]
    }
}

fn device_caps() -> DeviceCapabilities {
    DeviceCapabilities {
        backend: DeviceBackend::Cuda(NvidiaCapabilities {
            architecture: NvidiaArchitecture {
                compute_major: 9,
                compute_minor: 0,
                multiprocessors: 132,
            },
            tensor_core_generation: None,
            warp_size: 32,
            graphs: true,
            tma: true,
            clusters: false,
            pinned_transfer: true,
            cuda_ipc: false,
            nvlink: false,
            gpu_direct: false,
        }),
        device: DeviceId::ONE,
        compute_dtypes: vec![DType::F32, DType::Bf16],
        memory_bytes: 1 << 30,
        unified_memory: false,
        profiling: false,
        speculation: SpeculationCapability::default(),
    }
}

fn minimal_model() -> ModelIr {
    ModelIr {
        id: ModelId::ONE,
        backbone: BackboneKind::Decoder,
        vocab_size: 16,
        hidden_size: 64,
        max_sequence: 128,
        mixers: vec![Mixer::Attention {
            query_heads: 4,
            kv_heads: 2,
            head_dim: 16,
            sliding_window: None,
            output_gate: false,
            qk_norm: false,
            sparse_indexer: None,
        }],
        feed_forward: FeedForward::Dense { intermediate: 128 },
        position: PositionSpec::Rotary(Rotary {
            rope_theta: 10_000.0,
            rotary_fraction: 1.0,
            multimodal_sections: Vec::new(),
            interleaved: false,
        }),
        norm_epsilon: 1e-6,
        norm_weight_offset: 0.0,
        heads: vec![Head::LanguageModel],
        modalities: vec![Modality::Text],
        state: Vec::new(),
        tied_embeddings: false,
        media_features: 0,
        embedding_dim: None,
        default_pooling: None,
        topology: None,
        ple: None,
    }
}

struct GraphBuilder {
    next_tensor: u64,
    next_op: u64,
    tensors: Vec<TensorSpec>,
    nodes: Vec<TensorNode>,
}

impl GraphBuilder {
    fn new() -> Self {
        Self {
            next_tensor: 1,
            next_op: 1,
            tensors: Vec::new(),
            nodes: Vec::new(),
        }
    }

    fn tensor(&mut self, shape: &[usize], storage: TensorStorage) -> Result<TensorId> {
        let id = TensorId::new(self.next_tensor)?;
        self.next_tensor += 1;
        self.tensors.push(TensorSpec {
            id,
            shape: shape.to_vec(),
            dtype: DType::F32,
            storage,
        });
        Ok(id)
    }

    fn act(&mut self, width: usize) -> Result<TensorId> {
        self.tensor(&[width], TensorStorage::Activation)
    }

    fn weight(&mut self, slot: &str, shape: &[usize]) -> Result<TensorId> {
        self.tensor(
            shape,
            TensorStorage::Weight {
                slot: slot.to_owned(),
            },
        )
    }

    fn push(
        &mut self,
        layer: Option<usize>,
        op: TensorOp,
        inputs: Vec<TensorId>,
        width: usize,
    ) -> Result<TensorId> {
        let out = self.act(width)?;
        let id = OpId::new(self.next_op)?;
        self.next_op += 1;
        self.nodes.push(TensorNode {
            id,
            layer,
            op,
            inputs,
            outputs: vec![out],
            states: Vec::new(),
        });
        Ok(out)
    }

    fn finish(self, hidden: TensorId, logits: Option<TensorId>) -> Result<DataflowGraph> {
        let mut graph = DataflowGraph {
            tensors: self.tensors,
            nodes: self.nodes,
            hidden: Some(hidden),
            logits,
            features: None,
            ..DataflowGraph::default()
        };
        graph.plan_lifetimes()?;
        Ok(graph)
    }
}

fn assert_complete_partition(total_nodes: usize, plan: &infer_ir::CompiledGraphPlan) {
    let mut covered = BTreeSet::new();
    for entry in &plan.steps {
        match &entry.step {
            PlanStep::Single { node } => {
                assert!(covered.insert(*node), "duplicate node {node}");
            }
            PlanStep::Fused(region) => {
                for &member in &region.nodes {
                    assert!(covered.insert(member), "duplicate member {member}");
                }
            }
        }
    }
    assert_eq!(covered.len(), total_nodes);
}

#[test]
fn precision_validation_accepts_quantized_plans_and_rejects_malformed_scales() -> Result<()> {
    for valid in [
        PrecisionPlan::f32(),
        PrecisionPlan::bf16(),
        PrecisionPlan::fp8_channel(),
        PrecisionPlan::nvfp4_block(),
    ] {
        validate_precision(&valid)?;
    }

    let missing_fp8_scale = PrecisionPlan {
        scale: None,
        ..PrecisionPlan::fp8_channel()
    };
    assert_eq!(
        validate_precision(&missing_fp8_scale).err().map(|e| e.code),
        Some(ErrorCode::InvalidInput)
    );

    let bad_fp4_scale = PrecisionPlan {
        scale: Some(ScaleSpec {
            dtype: DType::Fp8E4M3,
            granularity: ScaleGranularity::Channel,
            layout: TensorLayout::RowMajor,
        }),
        ..PrecisionPlan::nvfp4_block()
    };
    assert_eq!(
        validate_precision(&bad_fp4_scale).err().map(|e| e.code),
        Some(ErrorCode::InvalidInput)
    );
    Ok(())
}

#[test]
fn compile_enforces_kernel_support_when_precision_lowers_bf16() -> Result<()> {
    let mut b = GraphBuilder::new();
    let input = b.weight("x", &[64])?;
    let act = b.push(Some(0), TensorOp::Silu, vec![input], 64)?;
    let graph = b.finish(act, Some(act))?;

    let ir = lower(&minimal_model(), graph, PrecisionPlan::bf16())?;
    let mut registry = KernelRegistry::default();
    registry.register(&F32SiluProvider)?;

    let err = compile(ProgramId::ONE, ir, &registry, &device_caps(), 1 << 20)
        .err()
        .map(|e| e.code);
    assert_eq!(err, Some(ErrorCode::Unsupported));
    Ok(())
}

#[test]
fn partitioner_recognizes_norm_qkv_uniform_kv_pair_elementwise_chain_and_last_row_head()
-> Result<()> {
    let mut b = GraphBuilder::new();
    let emb_w = b.weight("embed", &[16, 64])?;
    let x0 = b.push(None, TensorOp::Embedding, vec![emb_w], 64)?;

    // Norm -> Q (64), K (32), V (32): K and V share [32, 64] while Q is [64, 64].
    let nw = b.weight("l0.norm", &[64])?;
    let norm_out = b.push(
        Some(0),
        TensorOp::Norm {
            epsilon: 1e-6,
            offset: 0.0,
            head_dim: 64,
        },
        vec![x0, nw],
        64,
    )?;
    let wq = b.weight("l0.q", &[64, 64])?;
    let wk = b.weight("l0.k", &[32, 64])?;
    let wv = b.weight("l0.v", &[32, 64])?;
    let _q = b.push(Some(0), TensorOp::Linear, vec![norm_out, wq], 64)?;
    let _k = b.push(Some(0), TensorOp::Linear, vec![norm_out, wk], 32)?;
    let v = b.push(Some(0), TensorOp::Linear, vec![norm_out, wv], 32)?;

    // Elementwise chain: Silu -> ScaleConst over v (nodes 5, 6), then standalone Silu on logits-bound hidden.
    let e1 = b.push(Some(0), TensorOp::Silu, vec![v], 32)?;
    let e2 = b.push(Some(0), TensorOp::ScaleConst { scale: 0.5 }, vec![e1], 32)?;
    let nw_final = b.weight("norm.final", &[32])?;
    let hidden = b.push(
        None,
        TensorOp::Norm {
            epsilon: 1e-6,
            offset: 0.0,
            head_dim: 32,
        },
        vec![e2, nw_final],
        32,
    )?;
    let w_head = b.weight("lm_head", &[16, 32])?;
    let raw_logits = b.push(None, TensorOp::Linear, vec![hidden, w_head], 16)?;
    let capped = b.push(None, TensorOp::Softcap { cap: 30.0 }, vec![raw_logits], 16)?;

    let graph = b.finish(hidden, Some(capped))?;
    let (plan, report) = plan_graph(
        Some(&minimal_model()),
        &graph,
        &PrecisionPlan::bf16(),
        &device_caps(),
    )?;
    assert_complete_partition(graph.nodes.len(), &plan);

    // Check NormProjection at node 1 (absorbing Q, K, V) and sibling pair (K=3, V=4).
    let norm_step = plan.step_at(1).expect("norm_projection anchor at node 1");
    match &norm_step.step {
        PlanStep::Fused(region) => {
            assert_eq!(region.kind_label(), "norm_projection");
            assert_eq!(region.nodes, vec![1, 2, 3, 4]);
            if let FusedRegionKind::NormProjection(run) = &region.kind {
                assert_eq!(run.uniform_pairs, vec![(3, 4)]);
            }
        }
        PlanStep::Single { .. } => panic!("expected NormProjection at node 1"),
    }
    assert_eq!(plan.sibling_projection_pairs(), vec![(3, 4)]);
    assert_eq!(sibling_projection_pairs(&graph, graph.logits), vec![(3, 4)]);

    // Check ElementwiseChain at node 5 (nodes 5, 6 -> TrackBFusedCodegen).
    let chain_step = plan.step_at(5).expect("elementwise chain anchor at node 5");
    assert_eq!(chain_step.track, DispatchTrack::TrackBFusedCodegen);
    match &chain_step.step {
        PlanStep::Fused(region) => {
            assert_eq!(region.kind_label(), "elementwise_chain");
            assert_eq!(region.nodes, vec![5, 6]);
        }
        PlanStep::Single { .. } => panic!("expected ElementwiseChain at node 5"),
    }

    // Check LastRowHead at node 8 (Linear 8 -> Softcap 9), not swallowed into Norm at 7 (since 7 outputs graph.hidden!).
    let head = plan.last_row_head().expect("last_row_head chain");
    assert_eq!(head.linear_node, 8);
    assert_eq!(head.logits_node, 9);

    assert_eq!(report.total_nodes, graph.nodes.len());
    assert_eq!(report.fused_regions, 3);
    assert_eq!(report.track_b_steps, 1);
    assert_eq!(report.pass_trace.len(), 4);
    Ok(())
}

#[test]
fn standalone_glue_and_irregular_delta_trigger_scalar_fallback_and_warnings() -> Result<()> {
    let mut b = GraphBuilder::new();
    let x_w = b.weight("x_in", &[48])?;
    // Irregular non-power-of-two Delta (key_dim = 48) + standalone Softcap glue op consuming it.
    let s_w = b.weight("s_in", &[48])?;
    let d = b.push(
        Some(0),
        TensorOp::Delta {
            key_heads: 1,
            value_heads: 1,
            key_dim: 48,
            value_dim: 48,
            value_order: ValueHeadOrder::Grouped,
        },
        vec![x_w, s_w],
        48,
    )?;
    let out = b.push(Some(0), TensorOp::Softcap { cap: 20.0 }, vec![d], 48)?;
    let graph = b.finish(out, None)?;

    let model = minimal_model();
    let precision = PrecisionPlan::f32();
    let caps = device_caps();
    let mut ctx = CompileContext::new(Some(&model), &graph, &precision, &caps);
    PassPipeline::default_pipeline().run(&mut ctx)?;
    let report = ctx.report.expect("compile report populated");
    assert_eq!(report.fallback_steps, 2);
    assert!(report.glue_share_pct_tenths > 150);
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.code == "GLUE_OVERHEAD_HIGH")
    );
    assert!(report.warnings.iter().any(|w| w.code == "SCALAR_FALLBACK"));
    Ok(())
}

#[test]
fn partitioner_recognizes_stream_gate_projection() -> Result<()> {
    let mut b = GraphBuilder::new();
    let x = b.weight("x", &[16])?;
    let up = b.weight("up", &[16, 16])?;
    let residual = b.weight("residual", &[16])?;
    let gate = b.push(Some(0), TensorOp::Linear, vec![x, up], 16)?;
    let out = b.push(
        Some(0),
        TensorOp::StreamGateMean { streams: 2 },
        vec![residual, gate],
        16,
    )?;
    let graph = b.finish(out, None)?;
    let (plan, _) = plan_graph(None, &graph, &PrecisionPlan::f32(), &device_caps())?;
    let step = plan.step_at(0).expect("stream gate anchor at node 0");
    match &step.step {
        PlanStep::Fused(region) => {
            assert_eq!(region.kind_label(), "stream_gate_projection");
            assert_eq!(region.nodes, vec![0, 1]);
        }
        PlanStep::Single { .. } => panic!("expected StreamGateProjection at node 0"),
    }
    Ok(())
}

#[test]
fn partitioner_recognizes_depth_mix_norm() -> Result<()> {
    let mut b = GraphBuilder::new();
    let query = b.weight("query", &[16])?;
    let source = b.weight("source", &[16])?;
    let weight = b.weight("norm", &[16])?;
    let mixed = b.push(
        Some(0),
        TensorOp::DepthMix {
            queries: 1,
            hidden: 16,
            epsilon: 1e-6,
        },
        vec![query, source],
        16,
    )?;
    let out = b.push(
        Some(0),
        TensorOp::Norm {
            epsilon: 1e-6,
            offset: 0.0,
            head_dim: 16,
        },
        vec![mixed, weight],
        16,
    )?;
    let graph = b.finish(out, None)?;
    let (plan, _) = plan_graph(None, &graph, &PrecisionPlan::f32(), &device_caps())?;
    let step = plan.step_at(0).expect("depth mix norm anchor at node 0");
    match &step.step {
        PlanStep::Fused(region) => {
            assert_eq!(region.kind_label(), "depth_mix_norm");
            assert_eq!(region.nodes, vec![0, 1]);
        }
        PlanStep::Single { .. } => panic!("expected DepthMixNorm at node 0"),
    }
    Ok(())
}

#[test]
fn partitioner_recognizes_gated_add_scatter() -> Result<()> {
    let mut b = GraphBuilder::new();
    let gate = b.weight("gate", &[16])?;
    let shared = b.weight("shared", &[16])?;
    let moe = b.weight("moe", &[16])?;
    let residual = b.weight("residual", &[16])?;
    let inject = b.weight("inject", &[16])?;
    let sig = b.push(Some(0), TensorOp::Sigmoid, vec![gate], 16)?;
    let scaled = b.push(Some(0), TensorOp::Scale, vec![shared, sig], 16)?;
    let sum = b.push(Some(0), TensorOp::Add, vec![moe, scaled], 16)?;
    let out = b.push(
        Some(0),
        TensorOp::StreamScatterAdd { streams: 2 },
        vec![residual, sum, inject],
        16,
    )?;
    let graph = b.finish(out, None)?;
    let (plan, _) = plan_graph(None, &graph, &PrecisionPlan::f32(), &device_caps())?;
    let step = plan.step_at(0).expect("gated add scatter anchor at node 0");
    match &step.step {
        PlanStep::Fused(region) => {
            assert_eq!(region.kind_label(), "gated_add_scatter");
            assert_eq!(region.nodes, vec![0, 1, 2, 3]);
        }
        PlanStep::Single { .. } => panic!("expected GatedAddScatter at node 0"),
    }
    Ok(())
}

#[test]
fn partitioner_joins_a_scatter_with_the_next_norm() -> Result<()> {
    let mut b = GraphBuilder::new();
    let block = b.weight("block", &[16])?;
    let residual = b.weight("residual", &[16])?;
    let inject = b.weight("inject", &[16])?;
    let weight = b.weight("norm", &[8])?;
    let updated = b.push(
        Some(0),
        TensorOp::StreamScatterAdd { streams: 2 },
        vec![residual, block, inject],
        16,
    )?;
    let normalized = b.push(
        Some(1),
        TensorOp::GroupedRmsNorm {
            streams: 2,
            head_dim: 8,
            epsilon: 1e-6,
            offset: 0.0,
        },
        vec![updated, weight],
        16,
    )?;
    // A later node still reads the residual the run writes.
    let out = b.push(Some(1), TensorOp::Add, vec![normalized, updated], 16)?;
    let graph = b.finish(out, None)?;
    let (plan, _) = plan_graph(None, &graph, &PrecisionPlan::f32(), &device_caps())?;
    let step = plan.step_at(0).expect("scatter norm anchor at node 0");
    match &step.step {
        PlanStep::Fused(region) => {
            assert_eq!(region.kind_label(), "scatter_norm");
            assert_eq!(region.nodes, vec![0, 1]);
            assert_eq!(region.outputs, vec![updated, normalized]);
        }
        PlanStep::Single { .. } => panic!("expected ScatterNorm at node 0"),
    }
    Ok(())
}

#[test]
fn partitioner_recognizes_scaled_silu() -> Result<()> {
    let mut b = GraphBuilder::new();
    let input = b.weight("input", &[16])?;
    let scaled = b.push(
        Some(0),
        TensorOp::ScaleConst { scale: 2.0 },
        vec![input],
        16,
    )?;
    let out = b.push(Some(0), TensorOp::Silu, vec![scaled], 16)?;
    let graph = b.finish(out, None)?;
    let (plan, _) = plan_graph(None, &graph, &PrecisionPlan::f32(), &device_caps())?;
    let step = plan.step_at(0).expect("scaled silu anchor at node 0");
    match &step.step {
        PlanStep::Fused(region) => {
            assert_eq!(region.kind_label(), "scaled_silu");
            assert_eq!(region.nodes, vec![0, 1]);
        }
        PlanStep::Single { .. } => panic!("expected ScaledSilu at node 0"),
    }
    Ok(())
}

#[test]
fn partitioner_recognizes_expert_down_combine() -> Result<()> {
    let mut b = GraphBuilder::new();
    let input = b.weight("input", &[16])?;
    let routes = b.weight("routes", &[4])?;
    let bank = b.weight("bank", &[16])?;
    let bank_b = b.weight("bank_b", &[16])?;
    let down = b.push(
        Some(0),
        TensorOp::ExpertLinear {
            experts: 2,
            active: 2,
            input: 1,
            output: 2,
            routed_input: true,
        },
        vec![input, routes, bank, bank_b],
        16,
    )?;
    let out = b.push(
        Some(0),
        TensorOp::MoeCombine {
            active: 2,
            hidden: 2,
        },
        vec![down, routes],
        16,
    )?;
    let graph = b.finish(out, None)?;
    let (plan, _) = plan_graph(None, &graph, &PrecisionPlan::f32(), &device_caps())?;
    let step = plan
        .step_at(0)
        .expect("expert down combine anchor at node 0");
    match &step.step {
        PlanStep::Fused(region) => {
            assert_eq!(region.kind_label(), "expert_down_combine");
            assert_eq!(region.nodes, vec![0, 1]);
        }
        PlanStep::Single { .. } => panic!("expected ExpertDownCombine at node 0"),
    }
    Ok(())
}

#[test]
fn partitioner_recognizes_expert_swiglu() -> Result<()> {
    let mut b = GraphBuilder::new();
    let input = b.weight("input", &[16])?;
    let routes = b.weight("routes", &[4])?;
    let gate_bank = b.weight("gate", &[16])?;
    let up_bank = b.weight("up", &[16])?;
    let gate_bank_b = b.weight("gate_b", &[16])?;
    let up_bank_b = b.weight("up_b", &[16])?;
    let linear = TensorOp::ExpertLinear {
        experts: 2,
        active: 2,
        input: 1,
        output: 2,
        routed_input: true,
    };
    let gate = b.push(
        Some(0),
        linear.clone(),
        vec![input, routes, gate_bank, gate_bank_b],
        16,
    )?;
    let up = b.push(Some(0), linear, vec![input, routes, up_bank, up_bank_b], 16)?;
    let silu = b.push(Some(0), TensorOp::Silu, vec![gate], 16)?;
    let out = b.push(Some(0), TensorOp::Multiply, vec![silu, up], 16)?;
    let graph = b.finish(out, None)?;
    let (plan, _) = plan_graph(None, &graph, &PrecisionPlan::f32(), &device_caps())?;
    let step = plan.step_at(0).expect("expert swiglu anchor at node 0");
    match &step.step {
        PlanStep::Fused(region) => {
            assert_eq!(region.kind_label(), "expert_swiglu");
            assert_eq!(region.nodes, vec![0, 1, 2, 3]);
        }
        PlanStep::Single { .. } => panic!("expected ExpertSwiGLU at node 0"),
    }
    Ok(())
}

#[test]
fn partitioner_recognizes_route_expert_swiglu() -> Result<()> {
    let mut b = GraphBuilder::new();
    let scores = b.weight("scores", &[4])?;
    let input = b.weight("input", &[16])?;
    let gate_a = b.weight("gate_a", &[16])?;
    let gate_b = b.weight("gate_b", &[16])?;
    let up_a = b.weight("up_a", &[16])?;
    let up_b = b.weight("up_b", &[16])?;
    let down_a = b.weight("down_a", &[16])?;
    let down_b = b.weight("down_b", &[16])?;
    let routes = b.push(
        Some(0),
        TensorOp::MoeRoute {
            experts: 2,
            active: 2,
            normalize: true,
            scoring: RouteScoring::Softmax,
        },
        vec![scores],
        4,
    )?;
    let linear = TensorOp::ExpertLinear {
        experts: 2,
        active: 2,
        input: 1,
        output: 2,
        routed_input: true,
    };
    let gate = b.push(
        Some(0),
        linear.clone(),
        vec![input, routes, gate_a, gate_b],
        16,
    )?;
    let up = b.push(Some(0), linear, vec![input, routes, up_a, up_b], 16)?;
    let silu = b.push(Some(0), TensorOp::Silu, vec![gate], 16)?;
    let swiglu = b.push(Some(0), TensorOp::Multiply, vec![silu, up], 16)?;
    let down = b.push(
        Some(0),
        TensorOp::ExpertLinear {
            experts: 2,
            active: 2,
            input: 2,
            output: 3,
            routed_input: true,
        },
        vec![swiglu, routes, down_a, down_b],
        16,
    )?;
    let out = b.push(
        Some(0),
        TensorOp::MoeCombine {
            active: 2,
            hidden: 3,
        },
        vec![down, routes],
        16,
    )?;
    let graph = b.finish(out, None)?;
    let (plan, _) = plan_graph(None, &graph, &PrecisionPlan::f32(), &device_caps())?;
    let step = plan
        .step_at(0)
        .expect("route expert swiglu anchor at node 0");
    match &step.step {
        PlanStep::Fused(region) => {
            assert_eq!(region.kind_label(), "route_expert_swiglu");
            assert_eq!(region.nodes, vec![0, 1, 2, 3, 4, 5, 6]);
        }
        PlanStep::Single { .. } => panic!("expected RouteExpertSwiGLU at node 0"),
    }
    Ok(())
}

#[test]
fn partitioner_recognizes_norm_rope() -> Result<()> {
    let mut b = GraphBuilder::new();
    let input = b.weight("input", &[16])?;
    let weight = b.weight("weight", &[16])?;
    let norm = b.push(
        Some(0),
        TensorOp::Norm {
            head_dim: 4,
            epsilon: 1e-6,
            offset: 0.0,
        },
        vec![input, weight],
        16,
    )?;
    let out = b.push(
        Some(0),
        TensorOp::Rope {
            heads: 2,
            head_dim: 4,
            rotary_dim: 4,
            theta: 10_000.0,
        },
        vec![norm],
        16,
    )?;
    let graph = b.finish(out, None)?;
    let (plan, _) = plan_graph(None, &graph, &PrecisionPlan::f32(), &device_caps())?;
    let step = plan.step_at(0).expect("norm rope anchor at node 0");
    match &step.step {
        PlanStep::Fused(region) => {
            assert_eq!(region.kind_label(), "norm_rope");
            assert_eq!(region.nodes, vec![0, 1]);
        }
        PlanStep::Single { .. } => panic!("expected NormRope at node 0"),
    }
    Ok(())
}

#[test]
fn partitioner_recognizes_attention_inputs() -> Result<()> {
    let mut b = GraphBuilder::new();
    let input = b.weight("input", &[16])?;
    let weight = b.weight("weight", &[16])?;
    let clip = TensorOp::HeadClip {
        heads: 1,
        head_dim: 4,
        threshold: 1.0,
        scaled: true,
        log_scale: None,
    };
    let first = b.push(Some(0), clip.clone(), vec![input, weight], 16)?;
    let second = b.push(Some(0), clip, vec![input, weight], 16)?;
    let graph = b.finish(first, None)?;
    let (plan, _) = plan_graph(None, &graph, &PrecisionPlan::f32(), &device_caps())?;
    let step = plan.step_at(0).expect("attention inputs anchor at node 0");
    match &step.step {
        PlanStep::Fused(region) => {
            assert_eq!(region.kind_label(), "attention_inputs");
            assert_eq!(region.nodes, vec![0, 1]);
        }
        PlanStep::Single { .. } => panic!("expected AttentionInputs at node 0"),
    }
    assert_eq!(second, second);
    Ok(())
}

#[test]
fn partitioner_recognizes_norm_consumer_with_residual_add() -> Result<()> {
    let mut b = GraphBuilder::new();
    let lhs = b.weight("lhs", &[16])?;
    let rhs = b.weight("rhs", &[16])?;
    let norm_w = b.weight("norm", &[16])?;
    let w_q = b.weight("wq", &[16, 16])?;
    let w_k = b.weight("wk", &[16, 16])?;
    let updated = b.push(Some(0), TensorOp::Add, vec![lhs, rhs], 16)?;
    let normed = b.push(
        Some(0),
        TensorOp::Norm {
            head_dim: 16,
            epsilon: 1e-6,
            offset: 0.0,
        },
        vec![updated, norm_w],
        16,
    )?;
    let q = b.push(Some(0), TensorOp::Linear, vec![normed, w_q], 16)?;
    let k = b.push(Some(0), TensorOp::Linear, vec![normed, w_k], 16)?;
    let out = b.push(Some(0), TensorOp::Add, vec![q, k], 16)?;
    let graph = b.finish(out, None)?;
    let (plan, _) = plan_graph(None, &graph, &PrecisionPlan::f32(), &device_caps())?;
    assert_complete_partition(graph.nodes.len(), &plan);
    let step = plan.step_at(0).expect("norm consumer anchor at node 0");
    match &step.step {
        PlanStep::Fused(region) => {
            assert_eq!(region.kind_label(), "norm_consumer");
            assert_eq!(region.nodes, vec![0, 1]);
            assert_eq!(region.outputs, vec![updated, normed]);
        }
        PlanStep::Single { .. } => panic!("expected NormConsumer at node 0"),
    }
    assert_eq!(plan.sibling_projection_pairs(), vec![(2, 3)]);
    Ok(())
}
