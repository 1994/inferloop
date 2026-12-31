//! Fused runs are recognized from graph structure alone, and only where fusing keeps the meaning
//! of the nodes it covers.
use infer_core::{OpId, Result, TensorId};
use infer_ir::{
    AttentionInputKind, DType, DataflowGraph, DenseGroup, DepthMixNorm, ExpertDownCombine,
    FusedRun, GateActivation, GatedAddScatter, GatedProduct, NormConsumer, NormGroup, ResidualNorm,
    RouteScoring, ScalePairSilu, ScaleSplitSilu, ScaledSilu, ScatterNorm, SigmoidGatedNorm,
    StateKind, StreamGateProjection, TensorNode, TensorOp, TensorSpec, TensorStorage,
};

const WIDTH: usize = 16;
const HEAD_DIM: usize = 4;
const EPSILON: f32 = 1e-6;

#[derive(Default)]
struct Graph(DataflowGraph);

impl Graph {
    fn tensor(&mut self, width: usize, storage: TensorStorage) -> Result<TensorId> {
        let id = TensorId::new(u64::try_from(self.0.tensors.len() + 1).unwrap_or(u64::MAX))?;
        self.0.tensors.push(TensorSpec {
            id,
            shape: vec![width],
            dtype: DType::F32,
            storage,
        });
        Ok(id)
    }

    fn input(&mut self, width: usize) -> Result<TensorId> {
        let slot = format!("input.{}", self.0.tensors.len());
        self.tensor(width, TensorStorage::Weight { slot })
    }

    fn node(&mut self, op: TensorOp, inputs: &[TensorId], width: usize) -> Result<TensorId> {
        let output = self.tensor(width, TensorStorage::Activation)?;
        let id = OpId::new(u64::try_from(self.0.nodes.len() + 1).unwrap_or(u64::MAX))?;
        self.0.nodes.push(TensorNode {
            id,
            layer: Some(0),
            op,
            inputs: inputs.to_vec(),
            outputs: vec![output],
            states: vec![],
        });
        Ok(output)
    }

    fn node_multi(
        &mut self,
        op: TensorOp,
        inputs: &[TensorId],
        widths: &[usize],
    ) -> Result<Vec<TensorId>> {
        let outputs = widths
            .iter()
            .map(|width| self.tensor(*width, TensorStorage::Activation))
            .collect::<Result<Vec<_>>>()?;
        let id = OpId::new(u64::try_from(self.0.nodes.len() + 1).unwrap_or(u64::MAX))?;
        self.0.nodes.push(TensorNode {
            id,
            layer: Some(0),
            op,
            inputs: inputs.to_vec(),
            outputs: outputs.clone(),
            states: vec![],
        });
        Ok(outputs)
    }

    fn finish(mut self, result: TensorId) -> Result<DataflowGraph> {
        self.0.hidden = Some(result);
        self.0.plan_lifetimes()?;
        Ok(self.0)
    }
}

const fn norm(offset: f32) -> TensorOp {
    TensorOp::Norm {
        epsilon: EPSILON,
        offset,
        head_dim: HEAD_DIM,
    }
}

#[test]
fn a_swiglu_product_fuses_whichever_factor_comes_first() -> Result<()> {
    for gate_first in [true, false] {
        let mut graph = Graph::default();
        let (gate, value) = (graph.input(WIDTH)?, graph.input(WIDTH)?);
        let activated = graph.node(TensorOp::Silu, &[gate], WIDTH)?;
        let factors = if gate_first {
            [activated, value]
        } else {
            [value, activated]
        };
        let output = graph.node(TensorOp::Multiply, &factors, WIDTH)?;
        let graph = graph.finish(output)?;
        let run = FusedRun::at(&graph, 0);
        assert_eq!(
            run,
            Some(FusedRun::GatedProduct(GatedProduct {
                activation: GateActivation::Silu,
                gate,
                value,
                output,
            }))
        );
        assert_eq!(
            run.map(|run| (run.nodes(), run.inputs())),
            Some((2, vec![gate, value]))
        );
        assert_eq!(FusedRun::at(&graph, 1), None);
    }
    Ok(())
}

#[test]
fn an_activation_read_after_the_product_stays_unfused() -> Result<()> {
    let mut graph = Graph::default();
    let (gate, value) = (graph.input(WIDTH)?, graph.input(WIDTH)?);
    let activated = graph.node(TensorOp::Sigmoid, &[gate], WIDTH)?;
    let product = graph.node(TensorOp::Multiply, &[activated, value], WIDTH)?;
    let output = graph.node(TensorOp::Add, &[product, activated], WIDTH)?;
    assert_eq!(FusedRun::at(&graph.finish(output)?, 0), None);
    Ok(())
}

#[test]
fn a_broadcast_or_squared_product_stays_unfused() -> Result<()> {
    let mut graph = Graph::default();
    let (gate, narrow) = (graph.input(WIDTH)?, graph.input(HEAD_DIM)?);
    let activated = graph.node(TensorOp::Silu, &[gate], WIDTH)?;
    let output = graph.node(TensorOp::Multiply, &[activated, narrow], WIDTH)?;
    assert_eq!(FusedRun::at(&graph.finish(output)?, 0), None);

    let mut graph = Graph::default();
    let gate = graph.input(WIDTH)?;
    let activated = graph.node(TensorOp::Silu, &[gate], WIDTH)?;
    let output = graph.node(TensorOp::Multiply, &[activated, activated], WIDTH)?;
    assert_eq!(FusedRun::at(&graph.finish(output)?, 0), None);
    Ok(())
}

#[test]
fn a_sigmoid_gated_norm_fuses_and_its_gate_alone_remains_a_product() -> Result<()> {
    let mut graph = Graph::default();
    let (input, weight, gate) = (
        graph.input(WIDTH)?,
        graph.input(HEAD_DIM)?,
        graph.input(WIDTH)?,
    );
    let normed = graph.node(norm(0.0), &[input, weight], WIDTH)?;
    let gated = graph.node(TensorOp::Sigmoid, &[gate], WIDTH)?;
    let output = graph.node(TensorOp::Multiply, &[gated, normed], WIDTH)?;
    let graph = graph.finish(output)?;
    let run = FusedRun::at(&graph, 0);
    assert_eq!(
        run,
        Some(FusedRun::SigmoidGatedNorm(SigmoidGatedNorm {
            input,
            weight,
            gate,
            output,
            head_dim: HEAD_DIM,
            epsilon: EPSILON,
        }))
    );
    assert_eq!(
        run.map(|run| (run.nodes(), run.inputs())),
        Some((3, vec![input, gate, weight]))
    );
    // A backend whose kernel does not cover the norm still fuses the gate after it.
    assert_eq!(
        FusedRun::at(&graph, 1),
        Some(FusedRun::GatedProduct(GatedProduct {
            activation: GateActivation::Sigmoid,
            gate,
            value: normed,
            output,
        }))
    );
    Ok(())
}

#[test]
fn a_norm_with_an_offset_or_a_gate_computed_inside_the_run_stays_unfused() -> Result<()> {
    let mut graph = Graph::default();
    let (input, weight, gate) = (
        graph.input(WIDTH)?,
        graph.input(HEAD_DIM)?,
        graph.input(WIDTH)?,
    );
    let normed = graph.node(norm(1.0), &[input, weight], WIDTH)?;
    let gated = graph.node(TensorOp::Sigmoid, &[gate], WIDTH)?;
    let output = graph.node(TensorOp::Multiply, &[normed, gated], WIDTH)?;
    assert_eq!(FusedRun::at(&graph.finish(output)?, 0), None);

    let mut graph = Graph::default();
    let input = graph.input(WIDTH)?;
    let weight = graph.input(HEAD_DIM)?;
    let normed = graph.node(norm(0.0), &[input, weight], WIDTH)?;
    let gated = graph.node(TensorOp::Sigmoid, &[normed], WIDTH)?;
    let output = graph.node(TensorOp::Multiply, &[normed, gated], WIDTH)?;
    assert_eq!(FusedRun::at(&graph.finish(output)?, 0), None);
    Ok(())
}

#[test]
fn a_stream_gate_projection_fuses_only_while_its_gate_is_dead() -> Result<()> {
    let mut graph = Graph::default();
    let (input, weight, residual) = (
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let gate = graph.node(TensorOp::Linear, &[input, weight], WIDTH)?;
    let output = graph.node(
        TensorOp::StreamGateMean { streams: 2 },
        &[residual, gate],
        WIDTH,
    )?;
    let graph = graph.finish(output)?;
    assert_eq!(
        FusedRun::at(&graph, 0),
        Some(FusedRun::StreamGateProjection(StreamGateProjection {
            input,
            weight,
            residual,
            gate,
            output,
            streams: 2,
        }))
    );
    assert_eq!(
        FusedRun::at(&graph, 0).map(|run| (run.nodes(), run.inputs())),
        Some((2, vec![input, weight, residual]))
    );
    assert_eq!(
        FusedRun::dense_group_at(&graph, 0),
        Some(DenseGroup {
            input,
            weights: vec![weight],
            outputs: vec![gate],
        })
    );

    let mut graph = Graph::default();
    let (input, weight, residual) = (
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let gate = graph.node(TensorOp::Linear, &[input, weight], WIDTH)?;
    let output = graph.node(
        TensorOp::StreamGateMean { streams: 2 },
        &[residual, gate],
        WIDTH,
    )?;
    let result = graph.node(TensorOp::Add, &[output, gate], WIDTH)?;
    assert!(!matches!(
        FusedRun::at(&graph.finish(result)?, 0),
        Some(FusedRun::StreamGateProjection(_))
    ));
    Ok(())
}

#[test]
fn a_stream_gate_projection_whose_projection_is_logits_stays_unfused() -> Result<()> {
    let mut graph = Graph::default();
    let (input, weight, residual) = (
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let gate = graph.node(TensorOp::Linear, &[input, weight], WIDTH)?;
    graph.0.logits = Some(gate);
    let output = graph.node(
        TensorOp::StreamGateMean { streams: 2 },
        &[residual, gate],
        WIDTH,
    )?;
    assert_eq!(FusedRun::at(&graph.finish(output)?, 0), None);
    Ok(())
}

#[test]
fn a_one_query_depth_mix_and_its_norm_fuse() -> Result<()> {
    let mut graph = Graph::default();
    let (query, first, second, weight) = (
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let mixed = graph.node(
        TensorOp::DepthMix {
            queries: 1,
            hidden: WIDTH,
            epsilon: EPSILON,
        },
        &[query, first, second],
        WIDTH,
    )?;
    let output = graph.node(
        TensorOp::Norm {
            epsilon: EPSILON,
            offset: 0.0,
            head_dim: WIDTH,
        },
        &[mixed, weight],
        WIDTH,
    )?;
    let graph = graph.finish(output)?;
    assert_eq!(
        FusedRun::at(&graph, 0),
        Some(FusedRun::DepthMixNorm(DepthMixNorm {
            query,
            sources: vec![first, second],
            weight,
            output,
            hidden: WIDTH,
            epsilon: EPSILON,
            norm_epsilon: EPSILON,
            offset: 0.0,
            head_dim: WIDTH,
        }))
    );
    assert_eq!(
        FusedRun::at(&graph, 0).map(|run| (run.nodes(), run.inputs())),
        Some((2, vec![query, first, second, weight]))
    );
    Ok(())
}

#[test]
fn a_multi_query_depth_mix_or_live_gate_does_not_fuse() -> Result<()> {
    let mut graph = Graph::default();
    let (query, source, weight) = (
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let mixed = graph.node(
        TensorOp::DepthMix {
            queries: 2,
            hidden: WIDTH,
            epsilon: EPSILON,
        },
        &[query, source],
        WIDTH,
    )?;
    let output = graph.node(
        TensorOp::Norm {
            epsilon: EPSILON,
            offset: 0.0,
            head_dim: WIDTH,
        },
        &[mixed, weight],
        WIDTH,
    )?;
    assert_eq!(FusedRun::at(&graph.finish(output)?, 0), None);

    let mut graph = Graph::default();
    let (query, source, weight) = (
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let mixed = graph.node(
        TensorOp::DepthMix {
            queries: 1,
            hidden: WIDTH,
            epsilon: EPSILON,
        },
        &[query, source],
        WIDTH,
    )?;
    let output = graph.node(
        TensorOp::Norm {
            epsilon: EPSILON,
            offset: 0.0,
            head_dim: WIDTH,
        },
        &[mixed, weight],
        WIDTH,
    )?;
    let result = graph.node(TensorOp::Add, &[output, mixed], WIDTH)?;
    assert_eq!(FusedRun::at(&graph.finish(result)?, 0), None);
    Ok(())
}

#[test]
fn a_gated_add_scatter_fuses_while_its_intermediates_are_dead() -> Result<()> {
    let mut graph = Graph::default();
    let (gate, shared, moe, residual, inject) = (
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let sig = graph.node(TensorOp::Sigmoid, &[gate], WIDTH)?;
    let scaled = graph.node(TensorOp::Scale, &[shared, sig], WIDTH)?;
    let sum = graph.node(TensorOp::Add, &[moe, scaled], WIDTH)?;
    let output = graph.node(
        TensorOp::StreamScatterAdd { streams: 2 },
        &[residual, sum, inject],
        WIDTH,
    )?;
    let graph = graph.finish(output)?;
    assert_eq!(
        FusedRun::at(&graph, 0),
        Some(FusedRun::GatedAddScatter(GatedAddScatter {
            gate,
            shared,
            moe,
            residual,
            inject,
            output,
            streams: 2,
        }))
    );
    assert_eq!(
        FusedRun::at(&graph, 0).map(|run| (run.nodes(), run.inputs())),
        Some((4, vec![gate, shared, moe, residual, inject]))
    );

    let mut graph = Graph::default();
    let (gate, shared, moe, residual, inject) = (
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let sig = graph.node(TensorOp::Sigmoid, &[gate], WIDTH)?;
    let scaled = graph.node(TensorOp::Scale, &[shared, sig], WIDTH)?;
    let sum = graph.node(TensorOp::Add, &[moe, scaled], WIDTH)?;
    let output = graph.node(
        TensorOp::StreamScatterAdd { streams: 2 },
        &[residual, sum, inject],
        WIDTH,
    )?;
    let result = graph.node(TensorOp::Add, &[output, sig], WIDTH)?;
    assert_eq!(FusedRun::at(&graph.finish(result)?, 0), None);
    Ok(())
}

#[test]
fn scale_silu_variants_fuse_and_dead_intermediates_stay_required() -> Result<()> {
    let mut graph = Graph::default();
    let input = graph.input(WIDTH)?;
    let scaled = graph.node(TensorOp::ScaleConst { scale: 2.0 }, &[input], WIDTH)?;
    let output = graph.node(TensorOp::Silu, &[scaled], WIDTH)?;
    let graph = graph.finish(output)?;
    assert_eq!(
        FusedRun::at(&graph, 0),
        Some(FusedRun::ScaledSilu(ScaledSilu {
            input,
            output,
            scale: 2.0,
        }))
    );

    let mut graph = Graph::default();
    let (input, second_input) = (graph.input(WIDTH)?, graph.input(WIDTH)?);
    let scaled = graph.node(TensorOp::ScaleConst { scale: 2.0 }, &[input], WIDTH)?;
    let silu = graph.node(TensorOp::Silu, &[scaled], WIDTH)?;
    let pair = graph.node(TensorOp::ScaleConst { scale: 2.0 }, &[second_input], WIDTH)?;
    let graph = graph.finish(silu)?;
    assert_eq!(
        FusedRun::at(&graph, 0),
        Some(FusedRun::ScalePairSilu(ScalePairSilu {
            input,
            second_input,
            silu_output: silu,
            pair_output: pair,
            scale: 2.0,
        }))
    );

    let mut graph = Graph::default();
    let input = graph.input(WIDTH)?;
    let scaled = graph.node(TensorOp::ScaleConst { scale: 2.0 }, &[input], WIDTH)?;
    let split = graph.node_multi(
        TensorOp::Split {
            widths: vec![WIDTH / 2, WIDTH / 2],
            heads: 1,
        },
        &[scaled],
        &[WIDTH / 2, WIDTH / 2],
    )?;
    let silu = graph.node(TensorOp::Silu, &[split[0]], WIDTH / 2)?;
    let graph = graph.finish(silu)?;
    assert_eq!(
        FusedRun::at(&graph, 0),
        Some(FusedRun::ScaleSplitSilu(ScaleSplitSilu {
            input,
            silu_output: silu,
            split_output: split[1],
            scale: 2.0,
            split_width: WIDTH / 2,
        }))
    );

    // A third ScaleConst that reads the Silu output cannot close the pair, so the shorter
    // ScaledSilu run remains the first closed match.
    let mut graph = Graph::default();
    let input = graph.input(WIDTH)?;
    let scaled = graph.node(TensorOp::ScaleConst { scale: 2.0 }, &[input], WIDTH)?;
    let silu = graph.node(TensorOp::Silu, &[scaled], WIDTH)?;
    let _ = graph.node(TensorOp::ScaleConst { scale: 2.0 }, &[silu], WIDTH)?;
    let graph = graph.finish(silu)?;
    assert_eq!(
        FusedRun::at(&graph, 0),
        Some(FusedRun::ScaledSilu(ScaledSilu {
            input,
            output: silu,
            scale: 2.0,
        }))
    );

    // A later reader of the scaled intermediate keeps the two nodes unfused.
    let mut graph = Graph::default();
    let input = graph.input(WIDTH)?;
    let scaled = graph.node(TensorOp::ScaleConst { scale: 2.0 }, &[input], WIDTH)?;
    let silu = graph.node(TensorOp::Silu, &[scaled], WIDTH)?;
    let result = graph.node(TensorOp::Add, &[silu, scaled], WIDTH)?;
    assert_eq!(FusedRun::at(&graph.finish(result)?, 0), None);
    Ok(())
}

#[test]
fn a_routed_expert_down_and_combine_fuse_while_the_down_output_dies() -> Result<()> {
    let mut graph = Graph::default();
    let (input, routes, bank, bank_b) = (
        graph.input(WIDTH)?,
        graph.input(HEAD_DIM)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let down = graph.node(
        TensorOp::ExpertLinear {
            experts: 2,
            active: 2,
            input: 1,
            output: 2,
            routed_input: true,
        },
        &[input, routes, bank, bank_b],
        WIDTH,
    )?;
    let output = graph.node(
        TensorOp::MoeCombine {
            active: 2,
            hidden: 2,
        },
        &[down, routes],
        WIDTH,
    )?;
    let graph = graph.finish(output)?;
    assert_eq!(
        FusedRun::at(&graph, 0),
        Some(FusedRun::ExpertDownCombine(ExpertDownCombine {
            experts: 2,
            active: 2,
            rows: 2,
            input,
            expert_input: 1,
            routes,
            weights: vec![bank, bank_b],
            output,
        }))
    );

    let mut graph = Graph::default();
    let (input, routes, bank, bank_b) = (
        graph.input(WIDTH)?,
        graph.input(HEAD_DIM)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let down = graph.node(
        TensorOp::ExpertLinear {
            experts: 2,
            active: 2,
            input: 1,
            output: 2,
            routed_input: true,
        },
        &[input, routes, bank, bank_b],
        WIDTH,
    )?;
    let output = graph.node(
        TensorOp::MoeCombine {
            active: 2,
            hidden: 2,
        },
        &[down, routes],
        WIDTH,
    )?;
    let result = graph.node(TensorOp::Add, &[output, down], WIDTH)?;
    assert_eq!(FusedRun::at(&graph.finish(result)?, 0), None);
    Ok(())
}

#[test]
fn a_routed_expert_swiglu_fuses_while_its_gate_up_and_silu_die() -> Result<()> {
    let mut graph = Graph::default();
    let (input, routes, gate_bank, gate_bank_b, up_bank, up_bank_b) = (
        graph.input(WIDTH)?,
        graph.input(HEAD_DIM)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let linear = TensorOp::ExpertLinear {
        experts: 2,
        active: 2,
        input: 1,
        output: 2,
        routed_input: true,
    };
    let gate = graph.node(
        linear.clone(),
        &[input, routes, gate_bank, gate_bank_b],
        WIDTH,
    )?;
    let up = graph.node(linear, &[input, routes, up_bank, up_bank_b], WIDTH)?;
    let silu = graph.node(TensorOp::Silu, &[gate], WIDTH)?;
    let output = graph.node(TensorOp::Multiply, &[silu, up], WIDTH)?;
    let graph = graph.finish(output)?;
    let Some(FusedRun::ExpertSwiGLU(run)) = FusedRun::at(&graph, 0) else {
        panic!("expected ExpertSwiGLU");
    };
    assert_eq!(run.experts, 2);
    assert_eq!(run.active, 2);
    assert_eq!(run.rows, 2);
    assert_eq!(run.input, input);
    assert_eq!(run.expert_input, 1);
    assert_eq!(run.routes, routes);
    assert_eq!(run.gate_weights, [gate_bank, gate_bank_b]);
    assert_eq!(run.up_weights, [up_bank, up_bank_b]);
    assert_eq!(run.output, output);
    assert!(run.routed_input);

    let mut graph = Graph::default();
    let (input, routes, gate_bank, gate_bank_b, up_bank, up_bank_b) = (
        graph.input(WIDTH)?,
        graph.input(HEAD_DIM)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let linear = TensorOp::ExpertLinear {
        experts: 2,
        active: 2,
        input: 1,
        output: 2,
        routed_input: true,
    };
    let gate = graph.node(
        linear.clone(),
        &[input, routes, gate_bank, gate_bank_b],
        WIDTH,
    )?;
    let up = graph.node(linear, &[input, routes, up_bank, up_bank_b], WIDTH)?;
    let silu = graph.node(TensorOp::Silu, &[gate], WIDTH)?;
    let output = graph.node(TensorOp::Multiply, &[silu, up], WIDTH)?;
    let result = graph.node(TensorOp::Add, &[output, gate], WIDTH)?;
    assert_eq!(FusedRun::at(&graph.finish(result)?, 0), None);
    Ok(())
}

#[test]
fn consecutive_same_input_projections_form_a_dense_group() -> Result<()> {
    let mut graph = Graph::default();
    let (input, first_weight, second_weight) = (
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let first = graph.node(TensorOp::Linear, &[input, first_weight], WIDTH)?;
    let second = graph.node(TensorOp::Linear, &[input, second_weight], WIDTH)?;
    // A different input ends the run.
    let other = graph.input(WIDTH)?;
    let _ = graph.node(TensorOp::Linear, &[other, first_weight], WIDTH)?;
    let graph = graph.finish(first)?;
    assert_eq!(
        FusedRun::at(&graph, 0),
        Some(FusedRun::DenseGroup(DenseGroup {
            input,
            weights: vec![first_weight, second_weight],
            outputs: vec![first, second],
        }))
    );
    assert_eq!(
        FusedRun::at(&graph, 0).map(|run| (run.nodes(), run.inputs())),
        Some((2, vec![input, first_weight, second_weight]))
    );
    Ok(())
}

#[test]
fn a_norm_and_its_same_input_projections_form_a_norm_group() -> Result<()> {
    let mut graph = Graph::default();
    let (input, norm_weight, first_weight, second_weight) = (
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let intermediate = graph.node(
        TensorOp::Norm {
            epsilon: EPSILON,
            offset: 0.0,
            head_dim: WIDTH,
        },
        &[input, norm_weight],
        WIDTH,
    )?;
    let first = graph.node(TensorOp::Linear, &[intermediate, first_weight], WIDTH)?;
    let second = graph.node(TensorOp::Linear, &[intermediate, second_weight], WIDTH)?;
    let graph = graph.finish(first)?;
    assert_eq!(
        FusedRun::at(&graph, 0),
        Some(FusedRun::NormGroup(NormGroup {
            input,
            norm_weight,
            intermediate,
            weights: vec![first_weight, second_weight],
            outputs: vec![first, second],
            epsilon: EPSILON,
            offset: 0.0,
            head_dim: WIDTH,
        }))
    );
    assert_eq!(
        FusedRun::at(&graph, 0).map(|run| (run.nodes(), run.inputs())),
        Some((3, vec![input, norm_weight, first_weight, second_weight]))
    );
    Ok(())
}

#[test]
fn a_norm_group_stops_at_logits_and_rejects_a_live_norm_output() -> Result<()> {
    let mut graph = Graph::default();
    let (input, norm_weight, first_weight, second_weight) = (
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let intermediate = graph.node(
        TensorOp::Norm {
            epsilon: EPSILON,
            offset: 0.0,
            head_dim: WIDTH,
        },
        &[input, norm_weight],
        WIDTH,
    )?;
    let first = graph.node(TensorOp::Linear, &[intermediate, first_weight], WIDTH)?;
    let second = graph.node(TensorOp::Linear, &[intermediate, second_weight], WIDTH)?;
    graph.0.logits = Some(first);
    let graph = graph.finish(first)?;
    let _ = (first, second);
    assert!(!matches!(
        FusedRun::at(&graph, 0),
        Some(FusedRun::NormGroup(_))
    ));

    let mut graph = Graph::default();
    let (input, norm_weight, first_weight) = (
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let intermediate = graph.node(
        TensorOp::Norm {
            epsilon: EPSILON,
            offset: 0.0,
            head_dim: WIDTH,
        },
        &[input, norm_weight],
        WIDTH,
    )?;
    let first = graph.node(TensorOp::Linear, &[intermediate, first_weight], WIDTH)?;
    let first = graph.node(TensorOp::Add, &[first, intermediate], WIDTH)?;
    let graph = graph.finish(first)?;
    assert!(!matches!(
        FusedRun::at(&graph, 0),
        Some(FusedRun::NormGroup(_))
    ));
    Ok(())
}

#[test]
fn a_route_and_compacted_expert_swiglu_fuse() -> Result<()> {
    let mut graph = Graph::default();
    let (scores, input, gate_weight, gate_weight_b, up_weight, up_weight_b) = (
        graph.input(HEAD_DIM)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let routes = graph.node(
        TensorOp::MoeRoute {
            experts: 2,
            active: 2,
            normalize: true,
            scoring: RouteScoring::Softmax,
        },
        &[scores],
        HEAD_DIM,
    )?;
    let linear = TensorOp::ExpertLinear {
        experts: 2,
        active: 2,
        input: 1,
        output: 2,
        routed_input: true,
    };
    let gate = graph.node(
        linear.clone(),
        &[input, routes, gate_weight, gate_weight_b],
        WIDTH,
    )?;
    let up = graph.node(linear, &[input, routes, up_weight, up_weight_b], WIDTH)?;
    let silu = graph.node(TensorOp::Silu, &[gate], WIDTH)?;
    let output = graph.node(TensorOp::Multiply, &[silu, up], WIDTH)?;
    let graph = graph.finish(output)?;
    let Some(FusedRun::RouteExpertSwiGLU(run)) = FusedRun::at(&graph, 0) else {
        panic!("expected RouteExpertSwiGLU");
    };
    assert_eq!(run.scores, scores);
    assert_eq!(run.experts, 2);
    assert_eq!(run.active, 2);
    assert!(run.normalize);
    assert_eq!(run.input, input);
    assert_eq!(run.expert_input, 1);
    assert_eq!(run.routes, routes);
    assert_eq!(run.gate_weights, [gate_weight, gate_weight_b]);
    assert_eq!(run.up_weights, [up_weight, up_weight_b]);
    assert_eq!(run.swiglu_output, output);
    assert_eq!(run.output, output);
    assert!(run.routed_input);
    assert!(run.down.is_none());

    let mut mismatched = graph.clone();
    mismatched.nodes[2].inputs[1] = scores;
    assert!(FusedRun::at(&mismatched, 0).is_none());
    let mut extra = graph;
    extra.nodes[3].inputs.push(input);
    assert!(FusedRun::at(&extra, 0).is_none());
    Ok(())
}

#[test]
fn a_route_and_compacted_expert_swiglu_fuse_with_down() -> Result<()> {
    let mut graph = Graph::default();
    let (scores, input, gate_weight, gate_weight_b, up_weight, up_weight_b) = (
        graph.input(HEAD_DIM)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let routes = graph.node(
        TensorOp::MoeRoute {
            experts: 2,
            active: 2,
            normalize: true,
            scoring: RouteScoring::Softmax,
        },
        &[scores],
        HEAD_DIM,
    )?;
    let gate = graph.node(
        TensorOp::ExpertLinear {
            experts: 2,
            active: 2,
            input: 1,
            output: 2,
            routed_input: true,
        },
        &[input, routes, gate_weight, gate_weight_b],
        WIDTH,
    )?;
    let up = graph.node(
        TensorOp::ExpertLinear {
            experts: 2,
            active: 2,
            input: 1,
            output: 2,
            routed_input: true,
        },
        &[input, routes, up_weight, up_weight_b],
        WIDTH,
    )?;
    let silu = graph.node(TensorOp::Silu, &[gate], WIDTH)?;
    let swiglu = graph.node(TensorOp::Multiply, &[silu, up], WIDTH)?;
    let down_weight = graph.input(WIDTH)?;
    let down_weight_b = graph.input(WIDTH)?;
    let down = graph.node(
        TensorOp::ExpertLinear {
            experts: 2,
            active: 2,
            input: 2,
            output: 3,
            routed_input: true,
        },
        &[swiglu, routes, down_weight, down_weight_b],
        WIDTH,
    )?;
    let output = graph.node(
        TensorOp::MoeCombine {
            active: 2,
            hidden: 3,
        },
        &[down, routes],
        WIDTH,
    )?;
    let graph = graph.finish(output)?;
    let Some(FusedRun::RouteExpertSwiGLU(run)) = FusedRun::at(&graph, 0) else {
        panic!("expected RouteExpertSwiGLU with down");
    };
    assert_eq!(run.down.as_ref().map(|down| down.rows), Some(3));
    assert_eq!(run.output, output);
    assert_eq!(FusedRun::at(&graph, 0).map(|run| run.nodes()), Some(7));
    Ok(())
}

#[test]
fn independent_attention_inputs_are_batched() -> Result<()> {
    let mut graph = Graph::default();
    let (input, weight) = (graph.input(WIDTH)?, graph.input(WIDTH)?);
    let clip = TensorOp::HeadClip {
        heads: 1,
        head_dim: HEAD_DIM,
        threshold: 1.0,
        scaled: true,
        log_scale: None,
    };
    let first = graph.node(clip.clone(), &[input, weight], WIDTH)?;
    let second = graph.node(clip, &[input, weight], WIDTH)?;
    let graph = graph.finish(first)?;
    let Some(FusedRun::AttentionInputs(run)) = FusedRun::at(&graph, 0) else {
        panic!("expected AttentionInputs");
    };
    assert_eq!(run.kind, AttentionInputKind::HeadClip);
    assert_eq!(run.outputs, vec![first, second]);
    assert_eq!(FusedRun::at(&graph, 0).map(|run| run.nodes()), Some(2));
    Ok(())
}

#[test]
fn an_adjacent_norm_and_rope_form_one_run() -> Result<()> {
    let mut graph = Graph::default();
    let (input, weight) = (graph.input(WIDTH)?, graph.input(WIDTH)?);
    let norm = graph.node(
        TensorOp::Norm {
            epsilon: EPSILON,
            offset: 0.0,
            head_dim: HEAD_DIM,
        },
        &[input, weight],
        WIDTH,
    )?;
    let output = graph.node(
        TensorOp::Rope {
            heads: 2,
            head_dim: HEAD_DIM,
            rotary_dim: HEAD_DIM,
            theta: 10000.0,
        },
        &[norm],
        WIDTH,
    )?;
    let graph = graph.finish(output)?;
    let Some(FusedRun::NormRope(run)) = FusedRun::at(&graph, 0) else {
        panic!("expected NormRope");
    };
    assert_eq!(run.pairs.len(), 1);
    let pair = &run.pairs[0];
    assert_eq!(pair.input, input);
    assert_eq!(pair.norm_weight, weight);
    assert_eq!(pair.output, output);
    assert_eq!(pair.heads, 2);
    assert_eq!(pair.head_dim, HEAD_DIM);
    assert_eq!(pair.half, HEAD_DIM / 2);
    assert_eq!(FusedRun::at(&graph, 0).map(|run| run.nodes()), Some(2));
    Ok(())
}

#[test]
fn paired_qk_norm_and_rope_form_one_run() -> Result<()> {
    let mut graph = Graph::default();
    let (q, k, qw, kw) = (
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let qn = graph.node(
        TensorOp::Norm {
            epsilon: EPSILON,
            offset: 0.0,
            head_dim: HEAD_DIM,
        },
        &[q, qw],
        WIDTH,
    )?;
    let kn = graph.node(
        TensorOp::Norm {
            epsilon: EPSILON,
            offset: 0.0,
            head_dim: HEAD_DIM,
        },
        &[k, kw],
        WIDTH,
    )?;
    let qr = graph.node(
        TensorOp::Rope {
            heads: 2,
            head_dim: HEAD_DIM,
            rotary_dim: HEAD_DIM,
            theta: 10000.0,
        },
        &[qn],
        WIDTH,
    )?;
    let kr = graph.node(
        TensorOp::Rope {
            heads: 2,
            head_dim: HEAD_DIM,
            rotary_dim: HEAD_DIM,
            theta: 10000.0,
        },
        &[kn],
        WIDTH,
    )?;
    let graph = graph.finish(qr)?;
    let Some(FusedRun::NormRope(run)) = FusedRun::at(&graph, 0) else {
        panic!("expected paired NormRope");
    };
    assert_eq!(run.pairs.len(), 2);
    assert_eq!(run.pairs[0].output, qr);
    assert_eq!(run.pairs[1].output, kr);
    assert_eq!(FusedRun::at(&graph, 0).map(|run| run.nodes()), Some(4));
    Ok(())
}

#[test]
fn independent_stateful_short_convs_are_batched() -> Result<()> {
    let mut graph = Graph::default();
    let (a, b, aw, bw) = (
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let ah = graph.tensor(
        HEAD_DIM,
        TensorStorage::State {
            layer: 0,
            kind: StateKind::Conv,
        },
    )?;
    let bh = graph.tensor(
        HEAD_DIM,
        TensorStorage::State {
            layer: 0,
            kind: StateKind::Conv,
        },
    )?;
    let conv = TensorOp::ShortConv {
        channels: 2,
        kernel: 3,
        dynamic_heads: None,
    };
    let first = graph.node(conv.clone(), &[a, aw], WIDTH)?;
    let second = graph.node(conv, &[b, bw], WIDTH)?;
    graph.0.nodes[0].states = vec![ah];
    graph.0.nodes[1].states = vec![bh];
    let graph = graph.finish(first)?;
    let Some(FusedRun::AttentionInputs(run)) = FusedRun::at(&graph, 0) else {
        panic!("expected stateful ShortConv batch");
    };
    assert_eq!(run.outputs, vec![first, second]);
    assert_eq!(FusedRun::at(&graph, 0).map(|run| run.nodes()), Some(2));
    Ok(())
}

/// A scatter joins the norm that opens the next hyper-connection, whatever reads the updated
/// residual later, and the narrower gated scatter stays available on its own.
#[test]
fn a_scatter_fuses_with_the_norm_of_its_result() -> Result<()> {
    let streams = 2;
    let norm = TensorOp::GroupedRmsNorm {
        streams,
        head_dim: WIDTH / streams,
        epsilon: 1e-6,
        offset: 0.0,
    };
    for gated in [false, true] {
        let mut graph = Graph::default();
        let (gate, shared, moe) = (
            graph.input(WIDTH)?,
            graph.input(WIDTH)?,
            graph.input(WIDTH)?,
        );
        let (residual, inject, weight) = (
            graph.input(WIDTH)?,
            graph.input(WIDTH)?,
            graph.input(WIDTH)?,
        );
        let block = if gated {
            let sig = graph.node(TensorOp::Sigmoid, &[gate], WIDTH)?;
            let scaled = graph.node(TensorOp::Scale, &[shared, sig], WIDTH)?;
            graph.node(TensorOp::Add, &[moe, scaled], WIDTH)?
        } else {
            moe
        };
        let updated = graph.node(
            TensorOp::StreamScatterAdd { streams },
            &[residual, block, inject],
            WIDTH,
        )?;
        let normalized = graph.node(norm.clone(), &[updated, weight], WIDTH)?;
        let output = graph.node(TensorOp::Add, &[normalized, updated], WIDTH)?;
        let graph = graph.finish(output)?;
        let run = FusedRun::at(&graph, 0);
        assert_eq!(
            run,
            Some(FusedRun::ScatterNorm(ScatterNorm {
                block: moe,
                shared: gated.then_some((shared, gate)),
                residual,
                inject,
                weight,
                updated,
                normalized,
                streams,
                head_dim: WIDTH / streams,
                epsilon: 1e-6,
            }))
        );
        assert_eq!(
            run.map(|run| (run.nodes(), run.outputs())),
            Some((if gated { 5 } else { 2 }, vec![updated, normalized]))
        );
        assert_eq!(FusedRun::gated_add_scatter_at(&graph, 0).is_some(), gated);
    }
    Ok(())
}

#[test]
fn a_residual_add_and_norm_absorb_a_gated_shared_output() -> Result<()> {
    for (gated, sum_first) in [(false, false), (true, false), (true, true)] {
        let mut graph = Graph::default();
        let (block, shared, gate) = (graph.input(WIDTH)?, graph.input(WIDTH)?, graph.input(1)?);
        let (residual, weight) = (graph.input(WIDTH)?, graph.input(WIDTH)?);
        let sum = if gated {
            let coefficient = graph.node(TensorOp::Sigmoid, &[gate], 1)?;
            let scaled = graph.node(TensorOp::Scale, &[shared, coefficient], WIDTH)?;
            graph.node(TensorOp::Add, &[block, scaled], WIDTH)?
        } else {
            block
        };
        let operands = if sum_first {
            [sum, residual]
        } else {
            [residual, sum]
        };
        let updated = graph.node(TensorOp::Add, &operands, WIDTH)?;
        let normalized = graph.node(
            TensorOp::Norm {
                epsilon: EPSILON,
                offset: 0.0,
                head_dim: WIDTH,
            },
            &[updated, weight],
            WIDTH,
        )?;
        let result = graph.node(TensorOp::Add, &[updated, normalized], WIDTH)?;
        let graph = graph.finish(result)?;
        let expected = ResidualNorm {
            block,
            shared: gated.then_some((shared, gate)),
            residual,
            weight,
            updated,
            normalized,
            head_dim: WIDTH,
            epsilon: EPSILON,
            offset: 0.0,
        };
        assert_eq!(FusedRun::residual_norm_at(&graph, 0), Some(expected));
        let run = FusedRun::at(&graph, 0);
        assert_eq!(run, Some(FusedRun::ResidualNorm(expected)));
        assert_eq!(
            run.map(|run| (run.nodes(), run.outputs())),
            Some((if gated { 5 } else { 2 }, vec![updated, normalized]))
        );
    }
    Ok(())
}

#[test]
fn a_norm_and_optional_residual_add_feeding_a_projection_form_a_norm_consumer() -> Result<()> {
    let mut graph = Graph::default();
    let (lhs, rhs, norm_weight, linear_weight) = (
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
        graph.input(WIDTH)?,
    );
    let updated = graph.node(TensorOp::Add, &[lhs, rhs], WIDTH)?;
    let normed = graph.node(
        TensorOp::Norm {
            epsilon: EPSILON,
            offset: 1.0,
            head_dim: WIDTH,
        },
        &[updated, norm_weight],
        WIDTH,
    )?;
    let projected = graph.node(TensorOp::Linear, &[normed, linear_weight], WIDTH)?;
    // Both the updated residual and normalized output remain live after the run.
    let result = graph.node(TensorOp::Add, &[projected, updated], WIDTH)?;
    let graph = graph.finish(result)?;

    let expected_add = NormConsumer {
        residual: Some((lhs, rhs, updated)),
        input: updated,
        weight: norm_weight,
        output: normed,
        consumer_weight: linear_weight,
        consumer_output: projected,
        norm_node: 1,
        consumer_node: 2,
        head_dim: WIDTH,
        epsilon: EPSILON,
        offset: 1.0,
    };
    assert_eq!(
        FusedRun::at(&graph, 0),
        Some(FusedRun::NormConsumer(expected_add))
    );
    assert_eq!(
        FusedRun::at(&graph, 0).map(|run| (run.nodes(), run.inputs(), run.outputs())),
        Some((2, vec![lhs, rhs, norm_weight], vec![updated, normed]))
    );
    assert_eq!(FusedRun::norm_consumer_at(&graph, 0), Some(expected_add));

    // At the `Norm` node itself, `FusedRun::at` prefers `NormGroup`, while `norm_consumer_at`
    // still exposes the single-node norm consumer without an absorbed residual add.
    assert!(matches!(
        FusedRun::at(&graph, 1),
        Some(FusedRun::NormGroup(_))
    ));
    assert_eq!(
        FusedRun::norm_consumer_at(&graph, 1),
        Some(NormConsumer {
            residual: None,
            ..expected_add
        })
    );

    // When `norm_out` stays live past the linear, `NormGroup` declines and `FusedRun::at` falls
    // through directly to the 1-node `NormConsumer`.
    let mut live_graph = Graph::default();
    let (input, nw, lw) = (
        live_graph.input(WIDTH)?,
        live_graph.input(WIDTH)?,
        live_graph.input(WIDTH)?,
    );
    let normed = live_graph.node(
        TensorOp::Norm {
            epsilon: EPSILON,
            offset: 0.0,
            head_dim: WIDTH,
        },
        &[input, nw],
        WIDTH,
    )?;
    let projected = live_graph.node(TensorOp::Linear, &[normed, lw], WIDTH)?;
    let out = live_graph.node(TensorOp::Add, &[projected, normed], WIDTH)?;
    let live_graph = live_graph.finish(out)?;
    assert_eq!(
        FusedRun::at(&live_graph, 0),
        Some(FusedRun::NormConsumer(NormConsumer {
            residual: None,
            input,
            weight: nw,
            output: normed,
            consumer_weight: lw,
            consumer_output: projected,
            norm_node: 0,
            consumer_node: 1,
            head_dim: WIDTH,
            epsilon: EPSILON,
            offset: 0.0,
        }))
    );
    assert_eq!(
        FusedRun::at(&live_graph, 0).map(|run| (run.nodes(), run.inputs(), run.outputs())),
        Some((1, vec![input, nw], vec![normed]))
    );
    Ok(())
}
