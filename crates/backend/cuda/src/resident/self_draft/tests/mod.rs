use super::*;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::bf16;
use crate::resident::lowered::facts::{KernelSupport, ModelFacts, PreparedFacts, ProjectionFact};
use crate::resident::lowered::{
    FusedLaunch, LoweredGraph, LoweringMode, MlpDownKind, MlpGateUpKind, NodePlan, ProjectionPlan,
};
use crate::resident::planning::draft_quote::DraftQuote;
use crate::resident::weights::ActivationQuantization;
use crate::resident::weights::activation::ActivationDtype;
use crate::resident::weights::format::Format;
use infer_core::{OpId, Result, TensorId};
use infer_ir::{
    BufferLifetime, DType, DataflowGraph, TensorNode, TensorOp, TensorSpec, TensorStorage,
};
use infer_models::{LiteTreeConfig, TensorDtype};
use std::collections::{BTreeMap, BTreeSet};

fn sample_config() -> LiteTreeConfig {
    LiteTreeConfig {
        candidates: 20,
        embed_dim: 5120,
        hidden_input_dim: 5120,
        depth: 31,
        mlp_hidden: 512,
        hidden_features: 32,
        proj_rank: 512,
        drop: 0.5,
        drop_h: 0.1,
    }
}

#[test]
fn scratch_bytes_matches_exact_official_geometry() {
    let cfg = sample_config();
    let d = 31_u64;
    let k = 20_u64;
    let ns = 21_u64;
    let budget = 32_u64;
    let lattice = d * ns * k; // 13_020
    let f32_elems = d * 5120 + d + 3 * d * 512 + d * 32 + 2 * lattice;
    let i32_elems = lattice + 3 * budget;
    let want = (f32_elems + i32_elems) * 4;
    let got = TreeScorerScratch::scratch_bytes(cfg).expect("scratch bytes");
    assert_eq!(got, want);
}

#[test]
fn pooled_quote_covers_all_rungs_graph_bytes_and_metadata() {
    let cfg = sample_config();
    let slots = 4_usize;
    let budget = 32_usize;
    let per_slot_graph_bytes = 100_000_000_u64;
    // Rungs for width 4 are [1, 2, 4]: 3 scorer scratches and 1 + 2 + 4 = 7 slot-equivalents.
    let rung_count = 3_u64;
    let rung_slots = 7_u64;
    let per_slot_meta = (budget as u64) * (4 + 2 * 4 + 3) * 4;
    let per_slot_topk = (cfg.depth as u64) * (cfg.candidates as u64) * 8;
    let want = TreeScorerScratch::scratch_bytes(cfg).expect("scratch") * rung_count
        + (per_slot_graph_bytes + per_slot_meta + per_slot_topk) * rung_slots;
    let got = weights::pooled_quote_bytes(Some(cfg), budget, per_slot_graph_bytes, slots)
        .expect("quote bytes");
    assert_eq!(got, want);
    assert_eq!(
        DraftQuote::fixed_bytes(
            &weights::QuoteOnly {
                cfg: Some(cfg),
                budget,
                per_slot_graph_bytes,
            },
            16
        )
        .expect("fixed"),
        0
    );
}

#[test]
fn scale_and_pack_bf16_folds_lora_scale_exactly() {
    let vals = [1.5_f32, -0.25, 3.0, 0.0];
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let packed = weights::scale_and_pack_bf16(&raw, TensorDtype::F32, 2.0).expect("pack scaled");
    let got: Vec<f32> = packed.iter().map(|h| h.to_f32()).collect();
    assert_eq!(got, vec![3.0, -0.5, 6.0, 0.0]);
}

#[test]
fn scratch_bytes_rejects_overflow() {
    let mut cfg = sample_config();
    cfg.depth = usize::MAX;
    assert!(TreeScorerScratch::scratch_bytes(cfg).is_err());
}

#[expect(
    clippy::cast_precision_loss,
    reason = "synthetic test dimensions fit exactly in f32 mantissa"
)]
fn scalar_vocab_reference(
    embed: &[f32],
    (vocab, dim, rank): (usize, usize, usize),
    (w_vec, wv, wu): (&[f32], &[f32], &[f32]),
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    const EPS: f32 = 1e-5;
    let round = |v: f32| bf16::from_f32(v).to_f32();
    let w_vec: Vec<f32> = w_vec.iter().copied().map(round).collect();
    let wv: Vec<f32> = wv.iter().copied().map(round).collect();
    let wu: Vec<f32> = wu.iter().copied().map(round).collect();
    let mut unary = vec![0.0_f32; vocab];
    let mut child = vec![0.0_f32; vocab * rank];
    let mut parent = vec![0.0_f32; vocab * rank];
    for tok in 0..vocab {
        let row = &embed[tok * dim..(tok + 1) * dim];
        let sum_sq: f32 = row.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / dim as f32 + EPS).sqrt();
        let normed: Vec<f32> = row.iter().map(|&v| round(v * inv_rms)).collect();
        unary[tok] = normed.iter().zip(&w_vec).map(|(&a, &b)| a * b).sum();
        let mut p_row = vec![0.0_f32; rank];
        for r in 0..rank {
            child[tok * rank + r] = normed
                .iter()
                .zip(&wv[r * dim..(r + 1) * dim])
                .map(|(&a, &b)| a * b)
                .sum();
            p_row[r] = normed
                .iter()
                .zip(&wu[r * dim..(r + 1) * dim])
                .map(|(&a, &b)| a * b)
                .sum();
        }
        let mean = p_row.iter().sum::<f32>() / rank as f32;
        let var = p_row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / rank as f32;
        let inv_std = 1.0 / (var + EPS).sqrt();
        for r in 0..rank {
            parent[tok * rank + r] = (p_row[r] - mean) * inv_std;
        }
    }
    (unary, child, parent)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "synthetic test indices fit exactly in f32 mantissa"
)]
fn synth_value(idx: usize, scale: f32) -> f32 {
    (((idx * 37 + 13) % 97) as f32 - 48.0) * scale
}

fn check_gpu_vocab_case(dtype: TensorDtype, vocab: usize) {
    let device = CudaDevice::new(0).expect("cuda device");
    let (dim, rank) = (64_usize, 16_usize);
    let embed_f32: Vec<f32> = (0..vocab * dim).map(|i| synth_value(i, 0.02)).collect();
    let w_vec: Vec<f32> = (0..dim).map(|i| synth_value(i + 5, 0.03)).collect();
    let wv: Vec<f32> = (0..rank * dim).map(|i| synth_value(i + 11, 0.02)).collect();
    let wu: Vec<f32> = (0..rank * dim).map(|i| synth_value(i + 23, 0.02)).collect();
    let (embed_ref, embed_raw): (Vec<f32>, Vec<u8>) = match dtype {
        TensorDtype::BF16 => {
            let rounded: Vec<bf16> = embed_f32.iter().copied().map(bf16::from_f32).collect();
            let as_f32 = rounded.iter().map(|h| h.to_f32()).collect();
            let bytes = rounded.iter().flat_map(|h| h.to_le_bytes()).collect();
            (as_f32, bytes)
        }
        TensorDtype::F32 => {
            let bytes = embed_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
            (embed_f32, bytes)
        }
        other => panic!("unexpected dtype {other:?}"),
    };
    let (want_u, want_c, want_p) =
        scalar_vocab_reference(&embed_ref, (vocab, dim, rank), (&w_vec, &wv, &wu));
    let (gpu_u, gpu_c, gpu_p) = weights::project_vocab_tables_gpu(
        &device,
        &embed_raw,
        dtype,
        (vocab, dim, rank),
        (&w_vec, &wv, &wu),
    )
    .expect("gpu vocab projection");
    let rt = device.tile();
    let got_u = rt.read(&gpu_u).expect("read unary");
    let got_c = rt.read(&gpu_c).expect("read child");
    let got_p = rt.read(&gpu_p).expect("read parent");
    for (name, got, want) in [
        ("unary", got_u.as_slice(), want_u.as_slice()),
        ("child", got_c.as_slice(), want_c.as_slice()),
        ("parent", got_p.as_slice(), want_p.as_slice()),
    ] {
        for (idx, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-3,
                "{dtype:?} {name}[{idx}]: got {g}, want {w}"
            );
        }
    }
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn project_vocab_tables_gpu_matches_scalar_reference() {
    // 32 * 64 = 2048 hits the cuBLAS path; 19 * 64 = 1216 exercises the tail fallback.
    check_gpu_vocab_case(TensorDtype::BF16, 32);
    check_gpu_vocab_case(TensorDtype::F32, 32);
    check_gpu_vocab_case(TensorDtype::BF16, 19);
    check_gpu_vocab_case(TensorDtype::F32, 19);
}

fn gated_mlp_facts(
    columns: usize,
    hidden: usize,
    lanes: usize,
) -> Result<(ModelFacts, PreparedFacts)> {
    let mut projections = BTreeMap::new();
    let mut constants = BTreeSet::from([TensorId::new(9)?]);
    let embeddings = BTreeSet::from([TensorId::new(9)?]);
    for (id, shape) in [
        (10, [hidden, columns]),
        (11, [hidden, columns]),
        (12, [columns, hidden]),
    ] {
        let tid = TensorId::new(id)?;
        constants.insert(tid);
        projections.insert(
            tid,
            ProjectionFact {
                format: Format::Fp4,
                shape,
                activation: Some(ActivationQuantization::Fp4(1.0)),
                fp8_input: false,
                has_compact_fp8_scale: false,
                grouped_int_format: None,
                grouped_int_has_biases: false,
            },
        );
    }
    let model = ModelFacts {
        constants,
        projections,
        embeddings,
        expert_banks: BTreeMap::new(),
        rope_frequencies: BTreeSet::new(),
        kv_scales: BTreeMap::new(),
        activation_dtype: ActivationDtype::F32,
        attention_profile: crate::AttentionProfile::Bf16,
        bf16_attention_profile: true,
        kv_encoding: infer_ir::KvCacheEncoding::F32,
        has_fusion: false,
        fusion_shape: None,
        fusion_tiling: None,
        architecture: String::new(),
        cell_target: None,
        block_fp8_lt: false,
        kernels: KernelSupport::default(),
    };
    let mut prepared = PreparedFacts {
        native_fp4_mma: true,
        ..PreparedFacts::default()
    };
    prepared.fp4_buffers.insert((lanes, columns));
    prepared.fp4_buffers.insert((lanes, hidden));
    Ok((model, prepared))
}

fn gated_mlp_graph() -> Result<(DataflowGraph, ModelFacts, PreparedFacts)> {
    const COLUMNS: usize = 128;
    const HIDDEN: usize = 256;
    const LANES: usize = 32;
    const ACTIVATIONS: [(u64, usize); 6] = [
        (1, COLUMNS),
        (2, HIDDEN),
        (3, HIDDEN),
        (4, HIDDEN),
        (5, HIDDEN),
        (6, COLUMNS),
    ];
    let mut graph = DataflowGraph {
        hidden: Some(TensorId::new(6)?),
        logits: None,
        ..DataflowGraph::default()
    };
    for (id, elements) in ACTIVATIONS {
        graph.tensors.push(TensorSpec {
            id: TensorId::new(id)?,
            shape: vec![elements],
            dtype: DType::F32,
            storage: TensorStorage::Activation,
        });
    }
    graph.tensors.push(TensorSpec {
        id: TensorId::new(9)?,
        shape: vec![COLUMNS, COLUMNS],
        dtype: DType::F32,
        storage: TensorStorage::Weight {
            slot: "embed".to_owned(),
        },
    });
    for (slot, (id, shape)) in [
        (10, vec![HIDDEN, COLUMNS]),
        (11, vec![HIDDEN, COLUMNS]),
        (12, vec![COLUMNS, HIDDEN]),
    ]
    .into_iter()
    .enumerate()
    {
        graph.tensors.push(TensorSpec {
            id: TensorId::new(id)?,
            shape,
            dtype: DType::F32,
            storage: TensorStorage::Weight {
                slot: format!("w{slot}"),
            },
        });
    }
    for (id, op, inputs, output) in [
        (1, TensorOp::Embedding, vec![9], 1),
        (2, TensorOp::Linear, vec![1, 10], 2),
        (3, TensorOp::Linear, vec![1, 11], 3),
        (4, TensorOp::Silu, vec![2], 4),
        (5, TensorOp::Multiply, vec![4, 3], 5),
        (6, TensorOp::Linear, vec![5, 12], 6),
    ] {
        graph.nodes.push(TensorNode {
            id: OpId::new(id)?,
            layer: None,
            op,
            inputs: inputs
                .into_iter()
                .map(TensorId::new)
                .collect::<Result<_>>()?,
            outputs: vec![TensorId::new(output)?],
            states: vec![],
        });
    }
    graph.lifetimes = ACTIVATIONS
        .into_iter()
        .enumerate()
        .map(|(slot, (id, elements))| {
            Ok(BufferLifetime {
                tensor: TensorId::new(id)?,
                first_node: 0,
                last_node: 5,
                slot,
                elements,
            })
        })
        .collect::<Result<_>>()?;
    let (model, prepared) = gated_mlp_facts(COLUMNS, HIDDEN, LANES)?;
    Ok((graph, model, prepared))
}

#[test]
fn draft_lora_on_absorbed_linear_clears_mlp_plan_and_unwritten() -> Result<()> {
    let (graph, model, prepared) = gated_mlp_graph()?;
    let lora_targets = BTreeSet::from([TensorId::new(11)?]);
    let lowered = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::SelfDraft {
            slots: 8,
            budget: 4,
            is_draft: true,
            include_logits: true,
            lora_targets,
        },
    )?;

    assert_eq!(
        lowered.nodes(),
        &[
            NodePlan::PerLane,
            NodePlan::Projection(ProjectionPlan::Slots {
                bf16_input: false,
                vendor: false,
                arithmetic_rows: None,
                lora_overlay: false,
            }),
            NodePlan::Projection(ProjectionPlan::Slots {
                bf16_input: false,
                vendor: false,
                arithmetic_rows: None,
                lora_overlay: true,
            }),
            NodePlan::Batched,
            NodePlan::Batched,
            NodePlan::Projection(ProjectionPlan::Slots {
                bf16_input: false,
                vendor: false,
                arithmetic_rows: None,
                lora_overlay: false,
            }),
        ]
    );
    Ok(())
}

#[test]
fn verify_pass_and_unabsorbed_lora_preserve_mlp_plan() -> Result<()> {
    let (graph, model, prepared) = gated_mlp_graph()?;
    let absorbed_lora = BTreeSet::from([TensorId::new(11)?]);
    let expected_fused = &[
        NodePlan::PerLane,
        NodePlan::Fused(FusedLaunch::MlpGateUp {
            kind: MlpGateUpKind::NativeNvfp4,
        }),
        NodePlan::Covered { by: 1 },
        NodePlan::Covered { by: 1 },
        NodePlan::Covered { by: 1 },
        NodePlan::Fused(FusedLaunch::MlpDown {
            kind: MlpDownKind::NativePrequantized,
        }),
    ];
    for include_logits in [true, false] {
        let lowered = LoweredGraph::lower(
            &graph,
            &model,
            &prepared,
            &LoweringMode::SelfDraft {
                slots: 8,
                budget: 4,
                is_draft: false,
                include_logits,
                lora_targets: absorbed_lora.clone(),
            },
        )?;
        assert_eq!(lowered.nodes(), expected_fused);
    }

    let non_absorbed_lora = BTreeSet::from([TensorId::new(10)?]);
    let lowered = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::SelfDraft {
            slots: 8,
            budget: 4,
            is_draft: true,
            include_logits: true,
            lora_targets: non_absorbed_lora,
        },
    )?;
    assert_eq!(lowered.nodes(), expected_fused);
    Ok(())
}
