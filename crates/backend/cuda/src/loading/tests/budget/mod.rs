use super::super::budget::*;
use crate::constants::{F32_BYTES, KV_BLOCK_TOKENS, MIB, PREFILL_SPLIT_K};
use crate::diagnostics::GraphProfileScope;
use crate::kernel_source::kernels as tile_kernels;
use crate::kernel_source::runtime::bf16;
use crate::launch::attention_mma::catalog::DIM;
use crate::launch::attention_mma::catalog::HEADS;
use crate::launch::attention_mma::catalog::KV_HEADS;
use crate::launch::attention_mma::catalog::workspace_bytes;
use crate::resident::DeviceProgram;
use crate::resident::NarrowElement;
use crate::resident::PromptScratchRegistry;
use crate::resident::arena::ActivationArena;
use crate::resident::launch_eligibility::eligible;
use crate::resident::launch_eligibility::eligible_with_role;
use crate::resident::launch_eligibility::node_eligible;
use crate::resident::planning::state_recipe::{kv_block_bytes, tensor_state_recipe};
use crate::resident::slot_batch::PoolStorage;
use crate::resident::slot_batch::SlotPool;
use crate::resident::slot_batch::{Rung, pool_widths};
use crate::resident::weights::ActivationQuantization;
use crate::resident::weights::activation::{ActivationDtype, BlockFp8Bf16};
use crate::resident::{batch_projection, lane_inputs, nvfp4_gemm, prompt_scratch};
use crate::tests::support::fixture_graph;
use crate::tuning::resident_gemm::ResidentTuningSession;
use crate::{
    device::DeviceProfile,
    resident::{ProgramGeometry, ProgramWeights, PromptBoundary},
};
use infer_core::{Error, Result};
use infer_core::{OpId, TensorId};
use infer_ir::{DType, TensorNode, TensorSpec};
use infer_ir::{
    DataflowGraph, DeviceTimingMode, OutputReadout, StateKind, TensorOp, TensorStorage,
};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::sync::Arc;

const F32: u64 = F32_BYTES as u64;
const READBACK_COPIES: u64 = 2;

fn fixture_weights() -> ProgramWeights {
    ProgramWeights {
        kernels: Arc::new(tile_kernels(0)),
        mrope: false,
        autotune: false,
        resident_tuning: Arc::new(ResidentTuningSession::with_machine_table()),
        chunked_recurrent: false,
        batch_width: 3,
        prefill_width: 32,
        narrow_prefill_width: 0,
        fusion: None,
        attention_profile: crate::AttentionProfile::Canonical,
        recurrent_profile: crate::RecurrentProfile::F32,
        prompt_boundary: PromptBoundary::SplitsReplay,
        activation_dtype: ActivationDtype::F32,
        projections: BTreeMap::new(),
        test_formats: BTreeMap::new(),
        fp8_inputs: BTreeSet::new(),
        input_scales: BTreeMap::new(),
        reencoded_fp4: BTreeSet::new(),
        kv_scales: BTreeMap::new(),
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

/// A BF16 recurrent profile stores only the gated-delta states in two bytes: the per-sequence
/// recurrent charge and the verification snapshots of them halve, convolution stays F32.
#[test]
fn bf16_recurrent_profile_halves_only_the_delta_state_charges() -> Result<()> {
    let (delta, conv) = (TensorId::new(1)?, TensorId::new(2)?);
    let mut graph = DataflowGraph::default();
    for (id, shape, kind) in [
        (delta, vec![4, 128, 128], StateKind::LinearAttention),
        (conv, vec![96, 4], StateKind::Conv),
    ] {
        graph.tensors.push(TensorSpec {
            id,
            shape,
            dtype: DType::F32,
            storage: TensorStorage::State { layer: 0, kind },
        });
    }
    // A snapshot-taking consumer: verification copies these states instead of fusing them.
    graph.nodes.push(TensorNode {
        id: OpId::new(1)?,
        layer: Some(0),
        op: TensorOp::Linear,
        inputs: vec![],
        outputs: vec![],
        states: vec![delta, conv],
    });
    let (delta_elements, conv_elements) = (4 * 128 * 128, 96 * 3);
    let (width, verify) = (3, 4);
    let mut weights = fixture_weights();
    for (profile, delta_bytes) in [
        (crate::RecurrentProfile::F32, F32),
        (crate::RecurrentProfile::Bf16, 2),
    ] {
        weights.recurrent_profile = profile;
        let sequence = delta_elements * delta_bytes + conv_elements * F32;
        let recipe = tensor_state_recipe(&graph, &weights)?;
        assert_eq!(recurrent_state_bytes(&recipe, 0)?, sequence);
        assert_eq!(
            SlotPool::rollback_bytes(&graph, &weights, width, verify)?,
            sequence * (verify - 1) as u64 * width as u64
        );
    }
    Ok(())
}

/// Quantization buffers and pack/unpack pairs of one private program.
fn projection_workspace(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    geometry: ProgramGeometry,
) -> Result<u64> {
    let widths = geometry.widths();
    let widest = widths.iter().copied().max().unwrap_or(0);
    Ok(nvfp4_gemm::required_bytes(graph, weights, &widths, widest)?
        + batch_projection::required_bytes(graph, geometry.verification)?)
}

#[test]
fn admission_charges_shared_projection_geometry_once() -> Result<()> {
    let mut weights = fixture_weights();
    let mut graph = DataflowGraph::default();
    for (id, size) in [(1, 128), (2, 256), (3, 128), (4, 256)] {
        graph.tensors.push(TensorSpec {
            id: TensorId::new(id)?,
            shape: vec![size],
            dtype: DType::F32,
            storage: TensorStorage::Activation,
        });
    }
    for (id, input, output, weight) in [(1, 1, 2, 10), (2, 3, 4, 11)] {
        graph.nodes.push(TensorNode {
            id: OpId::new(id)?,
            layer: None,
            op: TensorOp::Linear,
            inputs: vec![TensorId::new(input)?, TensorId::new(weight)?],
            outputs: vec![TensorId::new(output)?],
            states: vec![],
        });
    }
    // Repeated layers share one [3, K] / [3, N] pair. Prefill has zero-copy views.
    assert_eq!(
        projection_workspace(&graph, &weights, ProgramGeometry::new(&weights, true))?,
        (128 + 256) * 3 * F32
    );
    weights.input_scales.insert(TensorId::new(10)?, 1.0);
    weights.input_scales.insert(TensorId::new(11)?, 1.0);
    assert_eq!(
        projection_workspace(&graph, &weights, ProgramGeometry::new(&weights, true))?,
        (128 + 256) * 3 * F32 + (128 / 2 + 128 / 16) * (1 + 3 + 32)
    );
    // Wider verification batches also share one pack/unpack pair per geometry.
    weights.batch_width = 5;
    assert_eq!(
        projection_workspace(&graph, &weights, ProgramGeometry::new(&weights, true))?,
        (128 + 256) * 5 * F32 + (128 / 2 + 128 / 16) * (1 + 5 + 32)
    );
    // Without a private verification graph its pack/unpack pairs and staging rows vanish.
    assert_eq!(
        projection_workspace(&graph, &weights, ProgramGeometry::new(&weights, false))?,
        (128 / 2 + 128 / 16) * (1 + 32)
    );
    // The BF16 profile runs NVFP4 projections on cuBLASLt, whose tiled scales pad 256 output rows
    // and 32 prompt rows to whole 128-row tiles of 128 / 16 groups. One pair serves every layer.
    weights.attention_profile = crate::AttentionProfile::Bf16;
    assert_eq!(
        projection_workspace(&graph, &weights, ProgramGeometry::new(&weights, false))?,
        (128 / 2 + 128 / 16) * (1 + 32) + (256 + 128) * (128 / 16)
    );
    Ok(())
}

/// Everything that plans a projection reads its operands, activation format, shape and role here.
#[test]
fn a_projection_reads_its_format_shape_and_role() -> Result<()> {
    let mut graph = fixture_graph(48)?;
    let (input, weight, output) = (TensorId::new(20)?, TensorId::new(21)?, TensorId::new(22)?);
    for (id, width) in [(input, 128), (output, 32)] {
        graph.tensors.push(TensorSpec {
            id,
            shape: vec![width],
            dtype: DType::F32,
            storage: TensorStorage::Activation,
        });
    }
    let other = graph.nodes[0].clone();
    let mut linear = other.clone();
    linear.op = TensorOp::Linear;
    linear.states.clear();
    linear.inputs = vec![input, weight];
    linear.outputs = vec![output];
    graph.nodes = vec![other, linear];
    graph.logits = None;
    let mut weights = fixture_weights();
    assert!(weights.projection(&graph, &graph.nodes[0]).is_none());
    assert!(weights.head(&graph).is_none(), "no logits, no head");

    graph.logits = Some(output);
    weights.fp8_inputs.insert(weight);
    let head = weights
        .head(&graph)
        .ok_or_else(|| Error::invariant("head"))?;
    assert_eq!((head.input, head.weight_id), (input, weight));
    assert_eq!(head.shape(3)?, [3, 32, 128]);
    assert_eq!(head.activation, Some(ActivationQuantization::Fp8Token));
    assert!(head.weight.is_none() && !head.constant_input);
    Ok(())
}

/// The graphs of a pool share one quantization workspace, so each row count is charged once
/// however many graphs run it.
#[test]
fn a_pool_charges_quantization_rows_once() -> Result<()> {
    let mut graph = fixture_graph(48)?;
    let (input, weight) = (TensorId::new(7)?, TensorId::new(8)?);
    graph.tensors.push(TensorSpec {
        id: input,
        shape: vec![128],
        dtype: DType::F32,
        storage: TensorStorage::Activation,
    });
    let quote = |scaled: bool| -> Result<u64> {
        let mut graph = graph.clone();
        let mut weights = fixture_weights();
        if scaled {
            graph.nodes[1].op = TensorOp::Linear;
            graph.nodes[1].inputs = vec![input, weight];
            weights.input_scales.insert(weight, 1.0);
        }
        nvfp4_gemm::required_bytes(
            &graph,
            &weights,
            &pool_widths(
                4,
                &[Rung { slots: 1, lanes: 1 }, Rung { slots: 2, lanes: 1 }],
                None,
            ),
            4,
        )
    };
    assert_eq!(quote(false)?, 0);
    // One, two and four rows of 128 codes at half a byte and a scale per 16.
    assert_eq!(quote(true)?, (128 / 2 + 128 / 16) * (1 + 2 + 4));
    Ok(())
}

/// Slots that page nothing hold whole pages of sparse-index keys each, even below one page.
#[test]
fn unpaged_slots_round_sparse_keys_up_separately() -> Result<()> {
    let mut graph = fixture_graph(48)?;
    let quote = |graph: &DataflowGraph, width| -> Result<u64> {
        let weights = fixture_weights();
        let recipe = tensor_state_recipe(graph, &weights)?;
        let geometry = (width, 16, 0);
        let profile = fixture_profile();
        Ok(SlotPool::required_bytes(
            &recipe,
            graph,
            &weights,
            geometry,
            (1, None),
            (48, None),
            &profile,
        )?
        .kv)
    };
    assert_eq!(quote(&graph, 4)?, 0);
    graph.tensors.push(TensorSpec {
        id: TensorId::new(9)?,
        shape: vec![4, 64],
        dtype: DType::F32,
        storage: TensorStorage::State {
            layer: 0,
            kind: StateKind::SparseIndex,
        },
    });
    // Four slots of one 32-token page: eight BF16 keys of 64 values per slot.
    assert_eq!(quote(&graph, 4)?, 4 * 8 * 64 * 2);
    Ok(())
}

#[test]
fn kv_block_bytes_counts_attention_states_in_storage_bytes() -> Result<()> {
    let mut weights = fixture_weights();
    let mut graph = DataflowGraph::default();
    let kv = |id| {
        Ok(TensorSpec {
            id: TensorId::new(id)?,
            // [capacity, kv_heads * head_dim], one spec covering keys and values.
            shape: vec![64, 512],
            dtype: DType::F32,
            storage: TensorStorage::State {
                layer: usize::try_from(id).expect("fixture layer index fits usize"),
                kind: StateKind::AttentionKv,
            },
        })
    };
    graph.tensors.push(kv(1)?);
    graph.tensors.push(kv(2)?);
    // A conv state and an activation are not KV and must not be priced per block.
    graph.tensors.push(TensorSpec {
        id: TensorId::new(3)?,
        shape: vec![128, 4],
        dtype: DType::F32,
        storage: TensorStorage::State {
            layer: 3,
            kind: StateKind::Conv,
        },
    });
    graph.tensors.push(TensorSpec {
        id: TensorId::new(4)?,
        shape: vec![512],
        dtype: DType::F32,
        storage: TensorStorage::Activation,
    });
    let block = KV_BLOCK_TOKENS as u64;
    // Unscaled: 2 layers * 32 tokens * 512 columns * (K+V) * f32.
    assert_eq!(kv_block_bytes(&graph, &weights)?, 2 * block * 512 * 2 * F32);
    // An fp8-packed cache stores one byte per element.
    weights.kv_scales.insert(TensorId::new(1)?, [1.0, 1.0]);
    assert_eq!(
        kv_block_bytes(&graph, &weights)?,
        block * 512 * 2 * (F32 + 1)
    );
    Ok(())
}

#[test]
fn half_precision_kv_pages_cost_two_bytes_per_element() -> Result<()> {
    let (graph, state) = attention_graph(128)?;
    let mut weights = fixture_weights();
    weights.kv_scales.insert(state, [1.0, 1.0]);
    let fp8 = kv_block_bytes(&graph, &weights)?;
    for element in [NarrowElement::F16, NarrowElement::Bf16] {
        weights.kv_element = element;
        assert_eq!(kv_block_bytes(&graph, &weights)?, 2 * fp8);
    }
    Ok(())
}

#[test]
fn half_precision_kv_only_excludes_fp16_attention_profile() -> Result<()> {
    let (graph, state) = attention_graph(128)?;
    let mut weights = fixture_weights();
    weights.prefill_width = 128;
    weights.kv_scales.insert(state, [1.0, 1.0]);
    for element in [NarrowElement::F16, NarrowElement::Bf16] {
        weights.kv_element = element;
        assert!(!weights.fp8_kv(&state));
        weights.attention_profile = crate::AttentionProfile::Fp16;
        for architecture in ["sm_100", "sm_120"] {
            assert!(!eligible(architecture, &graph, &weights, 128));
        }
        weights.attention_profile = crate::AttentionProfile::Bf16;
        for architecture in ["sm_100", "sm_120"] {
            assert_eq!(
                eligible(architecture, &graph, &weights, 128),
                cfg!(target_os = "linux")
            );
        }
    }
    Ok(())
}

#[test]
fn pooled_admission_excludes_uncaptured_wide_prompt_and_private_readback() -> Result<()> {
    let mut weights = fixture_weights();
    weights.prefill_width = 256;
    weights.narrow_prefill_width = 64;
    let graph = fixture_graph(48)?;
    let quote = |private| {
        program_price(
            &tensor_state_recipe(&graph, &weights)?,
            &graph,
            &weights,
            (48, 48),
            OutputReadout::Logits,
            ProgramGeometry::new(&weights, private),
            &fixture_profile(),
        )?
        .at(256)
    };
    // Two live F32 activation rows per graph lane; external rows follow the captured
    // narrow geometry, and prompt readback stages only its final row. Prompt arenas are shared by
    // every sequence and priced once (`resident::prompt_scratch`), never per sequence.
    let pooled = (2 * 48) * F32 + (1 + 64) * 48 * F32 + 2 * (48 + 48) * F32;
    assert_eq!(quote(false)?, pooled);
    // Private capture adds the wide external rows, verification arena and readback rows.
    assert_eq!(
        quote(true)? - quote(false)?,
        (256 - 64) * 48 * F32 + 3 * (2 * 48) * F32 + 3 * (48 + 48) * F32
    );
    // The shared scratch holds the widest prompt's arena once; the 128-row rung and the narrow
    // graph capture against views of it.
    assert_eq!(
        ProgramGeometry::new(&weights, true).prompt_widths(),
        vec![256, 128, 64]
    );
    assert_eq!(
        prompt_scratch::required_bytes(
            &graph,
            &weights,
            None,
            ProgramGeometry::new(&weights, true),
            &fixture_profile()
        )?,
        256 * (2 * 48) * F32
    );
    Ok(())
}

#[test]
fn pooled_admission_keeps_verification_required_by_prompt_fallback() -> Result<()> {
    let mut weights = fixture_weights();
    weights.prefill_width = 3;
    let graph = fixture_graph(48)?;
    let quote = |private| {
        program_price(
            &tensor_state_recipe(&graph, &weights)?,
            &graph,
            &weights,
            (48, 48),
            OutputReadout::Logits,
            ProgramGeometry::new(&weights, private),
            &fixture_profile(),
        )?
        .at(256)
    };
    // Without a prompt graph, prefill uses the private verification graph even when the
    // caller requests pooled decode; its activations and readback must remain charged.
    let expected = (1 + 3) * (2 * 48) * F32 + (1 + 3) * 48 * F32 + (1 + 3) * (48 + 48) * F32;
    assert_eq!(quote(false)?, expected);
    assert_eq!(quote(true)?, expected);
    Ok(())
}

mod prefill_headroom;
mod ragged;
mod recurrent;

#[test]
fn affine_admission_rejects_both_product_and_total_overflow() {
    let price = SequencePrice {
        fixed: 1,
        per_token: u64::MAX / 2,
        per_page: 0,
    };
    assert_eq!(price.at(2).unwrap(), u64::MAX);
    assert!(price.at(3).is_err());
    assert!(SequencePrice { fixed: 2, ..price }.at(2).is_err());
    assert!(
        price
            .combine(SequencePrice {
                fixed: 0,
                per_token: u64::MAX,
                per_page: 0,
            })
            .is_err()
    );
}

#[test]
fn affine_admission_counts_fp8_and_f32_kv_and_full_history() -> Result<()> {
    let mut weights = fixture_weights();
    let graph = fixture_graph(48)?;
    let mut with_kv = graph.clone();
    for (id, columns) in [(4, 128), (5, 256)] {
        with_kv.tensors.push(TensorSpec {
            id: TensorId::new(id)?,
            shape: vec![64, columns],
            dtype: DType::F32,
            storage: TensorStorage::State {
                layer: usize::try_from(id).expect("small fixture layer"),
                kind: StateKind::AttentionKv,
            },
        });
    }
    weights.kv_scales.insert(TensorId::new(4)?, [1.0, 1.0]);
    for private in [true, false] {
        let base = program_price(
            &tensor_state_recipe(&graph, &weights)?,
            &graph,
            &weights,
            (48, 48),
            OutputReadout::Logits,
            ProgramGeometry::new(&weights, private),
            &fixture_profile(),
        )?
        .at(1)?;
        for readout in [
            OutputReadout::None,
            OutputReadout::Logits,
            OutputReadout::Full,
        ] {
            let price = program_price(
                &tensor_state_recipe(&with_kv, &weights)?,
                &with_kv,
                &weights,
                (48, 48),
                readout,
                ProgramGeometry::new(&weights, private),
                &fixture_profile(),
            )?;
            // Key and value storage: one FP8 and one F32 state, priced by whole pages as the
            // ledger counts them. Full history adds a device staging copy and a host copy for
            // each 48-element row.
            let page = KV_BLOCK_TOKENS as u64;
            let kv = 2 * (128 + 256 * F32);
            let history = if readout == OutputReadout::Full {
                48 * READBACK_COPIES * F32
            } else {
                0
            };
            for power in 0..=15 {
                let capacity = 1_u64 << power;
                let pages = capacity.div_ceil(page);
                assert_eq!(
                    price.at(capacity)?,
                    base + kv * page * pages + history * capacity
                );
            }
        }
    }
    Ok(())
}

fn fixture_profile() -> DeviceProfile {
    DeviceProfile {
        name: "CPU budget fixture".into(),
        architecture: "sm_120".into(),
        multiprocessors: 0,
        total_memory_bytes: 0,
        memory_clock_khz: 0,
        memory_bus_width_bits: 0,
        l2_cache_bytes: 0,
    }
}

/// A valid attention graph for admission arithmetic: three embedding producers feed one
/// FA4-shaped attention node whose KV state is either FP8-packed or F32 by scale presence.
fn attention_graph(lanes: usize) -> Result<(DataflowGraph, TensorId)> {
    let state = TensorId::new(1)?;
    let embedding = TensorId::new(2)?;
    let query = TensorId::new(3)?;
    let key = TensorId::new(4)?;
    let value = TensorId::new(5)?;
    let output = TensorId::new(6)?;
    let width = HEADS * DIM;
    let kv_width = KV_HEADS * DIM;
    let activation = |id, elements| TensorSpec {
        id,
        shape: vec![elements],
        dtype: DType::F32,
        storage: TensorStorage::Activation,
    };
    let graph = DataflowGraph {
        tensors: vec![
            TensorSpec {
                id: state,
                shape: vec![64, kv_width],
                dtype: DType::F32,
                storage: TensorStorage::State {
                    layer: 0,
                    kind: StateKind::AttentionKv,
                },
            },
            TensorSpec {
                id: embedding,
                shape: vec![1, 1],
                dtype: DType::Bf16,
                storage: TensorStorage::Weight {
                    slot: "embedding".into(),
                },
            },
            activation(query, lanes * width),
            activation(key, lanes * kv_width),
            activation(value, lanes * kv_width),
            activation(output, lanes * width),
        ],
        nodes: vec![
            TensorNode {
                id: OpId::new(1)?,
                layer: None,
                op: TensorOp::Embedding,
                inputs: vec![embedding],
                outputs: vec![query],
                states: vec![],
            },
            TensorNode {
                id: OpId::new(2)?,
                layer: None,
                op: TensorOp::Embedding,
                inputs: vec![embedding],
                outputs: vec![key],
                states: vec![],
            },
            TensorNode {
                id: OpId::new(3)?,
                layer: None,
                op: TensorOp::Embedding,
                inputs: vec![embedding],
                outputs: vec![value],
                states: vec![],
            },
            TensorNode {
                id: OpId::new(4)?,
                layer: None,
                op: TensorOp::Attention {
                    query_heads: HEADS,
                    kv_heads: KV_HEADS,
                    head_dim: DIM,
                    window: None,
                    bias: None,
                    sinks: false,
                    bidirectional: false,
                    scale: None,
                    sparse: None,
                },
                inputs: vec![query, key, value],
                outputs: vec![output],
                states: vec![state],
            },
        ],
        hidden: Some(output),
        logits: Some(output),
        features: None,
        ..DataflowGraph::default()
    };
    Ok((graph, state))
}

#[test]
fn target_attention_profile_eligibility_matrix_is_explicit() -> Result<()> {
    let (graph, state) = attention_graph(128)?;
    let compiled = cfg!(target_os = "linux");
    for architecture in ["sm_80", "sm_89", "sm_90", "sm_100", "sm_103", "sm_120"] {
        for fp8 in [false, true] {
            let mut weights = fixture_weights();
            weights.prefill_width = 128;
            if fp8 {
                weights.kv_scales.insert(state, [1.0, 1.0]);
            }
            for profile in [
                crate::AttentionProfile::Canonical,
                crate::AttentionProfile::Bf16,
                crate::AttentionProfile::Fp16,
            ] {
                weights.attention_profile = profile;
                let target = compiled
                    && match profile {
                        crate::AttentionProfile::Canonical => false,
                        crate::AttentionProfile::Bf16 => true,
                        crate::AttentionProfile::Fp16 => fp8,
                    };
                assert_eq!(eligible(architecture, &graph, &weights, 128,), target);
                for draft in [false, true] {
                    assert_eq!(
                        eligible_with_role(architecture, &graph, &weights, draft, 128,),
                        draft || target
                    );
                }
            }
        }
    }
    // Unsupported geometry falls back for the draft too, not only for the target.
    let mut weights = fixture_weights();
    weights.prefill_width = 128;
    weights.kv_scales.insert(state, [1.0, 1.0]);
    weights.attention_profile = crate::AttentionProfile::Bf16;
    let mut unsupported = graph;
    if let TensorOp::Attention { query_heads, .. } = &mut unsupported.nodes[3].op {
        *query_heads = 7;
    }
    assert!(!eligible("sm_120", &unsupported, &weights, 128,));
    assert!(!eligible_with_role(
        "sm_120",
        &unsupported,
        &weights,
        true,
        128,
    ));
    Ok(())
}

#[test]
fn mixed_fp8_and_f32_graph_is_decided_per_attention_node() -> Result<()> {
    let (mut graph, fp8_state) = attention_graph(128)?;
    let compiled = cfg!(target_os = "linux");
    // Keep the FP8 node (index 3) and add a sibling F32 target node. Under `Bf16`, both nodes
    // are eligible (`FlashInfer` runs the model's own KV dtype). Under `Fp16`, only the FP8
    // node is eligible.
    let float_state = TensorId::new(7)?;
    let mut f32_node = graph.nodes[3].clone();
    f32_node.id = OpId::new(5)?;
    f32_node.states = vec![float_state];
    f32_node.outputs = vec![TensorId::new(8)?];
    graph.nodes.push(f32_node);

    let mut weights = fixture_weights();
    weights.prefill_width = 128;
    weights.attention_profile = crate::AttentionProfile::Bf16;
    weights.kv_scales.insert(fp8_state, [1.0, 1.0]);
    assert_eq!(eligible("sm_120", &graph, &weights, 128), compiled);
    assert_eq!(
        node_eligible("sm_120", &graph.nodes[3], &weights, false, 128),
        compiled
    );
    assert_eq!(
        node_eligible("sm_120", &graph.nodes[4], &weights, false, 128),
        compiled
    );
    weights.attention_profile = crate::AttentionProfile::Fp16;
    assert_eq!(eligible("sm_120", &graph, &weights, 128), compiled);
    assert_eq!(
        node_eligible("sm_120", &graph.nodes[3], &weights, false, 128),
        compiled
    );
    assert!(!node_eligible(
        "sm_120",
        &graph.nodes[4],
        &weights,
        false,
        128
    ));
    // The draft proposal keeps its existing F32-KV behavior in the same graph.
    weights.attention_profile = crate::AttentionProfile::Bf16;
    for node in &graph.nodes[3..] {
        assert_eq!(node_eligible("sm_120", node, &weights, true, 128), compiled);
    }
    // Canonical never routes either node to the BF16 target path, even with FP8 KV.
    weights.attention_profile = crate::AttentionProfile::Canonical;
    assert!(!eligible("sm_120", &graph, &weights, 128));
    for node in &graph.nodes[3..] {
        assert!(!node_eligible("sm_120", node, &weights, false, 128));
    }
    Ok(())
}

#[test]
fn target_bf16_profile_admission_quotes_the_same_eligibility_decision() -> Result<()> {
    let (graph, state) = attention_graph(128)?;
    let quote = |fp8: bool, profile| -> Result<u64> {
        let mut weights = fixture_weights();
        weights.prefill_width = 128;
        weights.attention_profile = profile;
        if fp8 {
            weights.kv_scales.insert(state, [1.0, 1.0]);
        }
        program_price(
            &tensor_state_recipe(&graph, &weights)?,
            &graph,
            &weights,
            (48, 48),
            OutputReadout::Logits,
            ProgramGeometry::new(&weights, false),
            &fixture_profile(),
        )?
        .at(256)
    };
    let canonical_fp8 = quote(true, crate::AttentionProfile::Canonical)?;
    let bf16_fp8 = quote(true, crate::AttentionProfile::Bf16)?;
    let fp16_fp8 = quote(true, crate::AttentionProfile::Fp16)?;
    let workspace = workspace_bytes(0, 128)? as u64;
    let token = (KV_HEADS * DIM * 2 * size_of::<bf16>()) as u64;
    assert_eq!(bf16_fp8 - canonical_fp8, workspace + token * 256);
    // FP16 uses the same 16-bit staging size and the same target-only admission rule.
    assert_eq!(fp16_fp8, bf16_fp8);
    // `Bf16` stages Q/O rows and K/V positions of an F32 KV too; `Fp16` remains FP8-KV only.
    let bf16_float_kv = quote(false, crate::AttentionProfile::Bf16)?;
    assert_eq!(
        bf16_float_kv - quote(false, crate::AttentionProfile::Canonical)?,
        workspace + token * 256
    );
    assert_eq!(
        quote(false, crate::AttentionProfile::Fp16)?,
        quote(false, crate::AttentionProfile::Canonical)?
    );
    Ok(())
}

/// Pooled worker quotes follow the capture width, without changing private sequence geometry.
#[test]
fn worker_quote_uses_actual_prompt_rows_and_keeps_unscaled_kv() -> Result<()> {
    let mut weights = fixture_weights();
    weights.prefill_width = 2048;
    weights.narrow_prefill_width = 32;
    let graph = fixture_graph(48)?;
    let profile = fixture_profile();
    let geometry = ProgramGeometry::worker(&weights, 256);
    assert_eq!(geometry.prompts, [256, 32]);
    assert_eq!(ProgramGeometry::new(&weights, true).prompts, [2048, 32]);
    assert_eq!(
        lane_inputs::required_bytes(&weights, 48, geometry, &profile)?,
        257 * 48 * F32
    );
    let quote = |graph: &DataflowGraph, weights: &ProgramWeights| {
        DeviceProgram::worker_storage_bytes(
            &tensor_state_recipe(graph, weights)?,
            graph,
            weights,
            (8192, 48, 48),
            (256, 8192),
            &profile,
        )
    };
    let plain = quote(&graph, &weights)?;
    let mut with_kv = graph;
    let id = TensorId::new(9)?;
    with_kv.tensors.push(TensorSpec {
        id,
        shape: vec![64, 128],
        dtype: DType::F32,
        storage: TensorStorage::State {
            layer: 0,
            kind: StateKind::AttentionKv,
        },
    });
    // No FP8 scale: the shared paged FP8 pool does not hold this F32 KV, so the worker owns it.
    assert_eq!(quote(&with_kv, &weights)? - plain, 8192 * 128 * 2 * F32);
    // A scaled state lives in the pool's pages; the worker owns none of it.
    weights.kv_scales.insert(id, [1.0, 1.0]);
    assert_eq!(quote(&with_kv, &weights)?, plain);
    Ok(())
}

#[test]
fn pending_prompt_scratch_prices_only_uncached_captured_widths() -> Result<()> {
    let mut weights = fixture_weights();
    weights.prefill_width = 2048;
    weights.narrow_prefill_width = 64;
    let graph = fixture_graph(48)?;
    let profile = fixture_profile();
    for private in [false, true] {
        let geometry = ProgramGeometry::new(&weights, private);
        assert_eq!(
            prompt_scratch::required_bytes(
                &graph,
                &weights,
                Some(&PromptScratchRegistry::default()),
                geometry,
                &profile
            )?,
            prompt_scratch::required_bytes(&graph, &weights, None, geometry, &profile)?
        );
    }
    assert_eq!(
        prompt_scratch::required_bytes(
            &graph,
            &weights,
            Some(&PromptScratchRegistry::default()),
            ProgramGeometry {
                verification: 0,
                prompts: [0, 0]
            },
            &profile
        )?,
        0
    );
    Ok(())
}

/// Physical-page budgeting must preserve useful per-slot capacity and round to whole pages.
#[test]
fn funded_kv_rounds_down_without_changing_logical_capacity() -> Result<()> {
    let width = 16;
    let capacity = 8192;
    let maximum = width * 6144;
    let fixed = 5_200_689_152;
    let block_bytes = 1_048_576;
    let envelope = 7_569_557_647;
    let tokens = funded_kv_tokens(
        minimum_kv_tokens(width, capacity, (0, 0))?,
        maximum,
        block_bytes,
        fixed,
        envelope,
    )
    .ok_or_else(|| Error::invariant("funded fixture"))?;
    assert_eq!(tokens, 72_288);
    assert_eq!(tokens % KV_BLOCK_TOKENS, 0);
    assert!(fixed + (tokens / KV_BLOCK_TOKENS) as u64 * block_bytes <= envelope);
    assert!(fixed + (tokens / KV_BLOCK_TOKENS + 1) as u64 * block_bytes > envelope);
    assert!(tokens >= capacity);
    // A known request length must fit every selected lane, including page rounding.
    assert_eq!(
        funded_kv_tokens(
            minimum_kv_tokens(width, capacity, (capacity / 2 + 1, 0))?,
            maximum,
            block_bytes,
            fixed,
            fixed + (width * capacity / 2 / KV_BLOCK_TOKENS) as u64 * block_bytes
        ),
        None
    );
    assert_eq!(
        funded_kv_tokens(capacity, maximum, 0, fixed, envelope),
        None
    );
    assert_eq!(
        funded_kv_tokens(capacity, maximum, block_bytes, fixed, fixed),
        None
    );
    Ok(())
}

/// Short requests can share physical pages without a half-capacity allotment per slot.
#[test]
fn funded_kv_admits_short_requests_without_per_slot_half_capacity() -> Result<()> {
    let width = 4;
    let capacity = 8192;
    let maximum = width * capacity;
    let block_bytes = 1024;
    let fixed = 100_000;
    // One full-context request, or four 512-token requests with ample spare pages.
    let physical_tokens = capacity;
    let envelope = fixed + (physical_tokens / KV_BLOCK_TOKENS) as u64 * block_bytes;
    assert_eq!(
        funded_kv_tokens(
            minimum_kv_tokens(width, capacity, (0, 0))?,
            maximum,
            block_bytes,
            fixed,
            envelope
        ),
        Some(physical_tokens)
    );
    Ok(())
}

/// A slot's capacity costs no pages: an idle pool funds one prompt chunk per slot, however long
/// the context it can address, and its remaining budget becomes shared pages.
#[test]
fn idle_pool_minimum_is_one_chunk_per_slot_at_any_capacity() -> Result<()> {
    let width = 32;
    for capacity in [8192, 262_144] {
        assert_eq!(
            minimum_kv_tokens(width, capacity, (0, 0))?,
            width * KV_BLOCK_TOKENS
        );
        // Every slot holds one prompt chunk; a longer known request funds its own length.
        assert_eq!(minimum_kv_tokens(width, capacity, (0, 1000))?, width * 1024);
        assert_eq!(
            minimum_kv_tokens(width, capacity, (4352, 1024))?,
            width * 4352
        );
    }
    // A chunk wider than the slot is bounded by the slot.
    assert_eq!(minimum_kv_tokens(4, 128, (0, 1024))?, 4 * 128);
    let block_bytes = 1024;
    let fixed = 100_000;
    let pages: usize = 797;
    let envelope = fixed + pages as u64 * block_bytes;
    assert_eq!(
        funded_kv_tokens(
            minimum_kv_tokens(width, 262_144, (0, 0))?,
            width * 262_144,
            block_bytes,
            fixed,
            envelope
        ),
        Some(pages * KV_BLOCK_TOKENS)
    );
    Ok(())
}

#[test]
fn real_request_kv_rounding_and_bounds_are_checked() -> Result<()> {
    assert_eq!(minimum_kv_tokens(4, 128, (1, 0))?, 128);
    assert_eq!(minimum_kv_tokens(4, 128, (32, 0))?, 128);
    assert_eq!(minimum_kv_tokens(4, 128, (33, 0))?, 256);
    assert_eq!(minimum_kv_tokens(4, 128, (128, 0))?, 512);
    assert!(minimum_kv_tokens(4, 128, (129, 0)).is_err());
    assert!(minimum_kv_tokens(usize::MAX, 128, (33, 0)).is_err());
    assert_eq!(funded_kv_tokens(256, 512, 10, 100, 179), None);
    assert_eq!(funded_kv_tokens(256, 512, 10, 100, 180), Some(256));
    Ok(())
}

/// Every captured target arena must be funded even though the graphs alias one state pool.
#[test]
fn pooled_quote_covers_all_narrow_verification_arenas() -> Result<()> {
    let graph = fixture_graph(48)?;
    let weights = fixture_weights();
    let storage = SlotPool::required_bytes(
        &tensor_state_recipe(&graph, &weights)?,
        &graph,
        &weights,
        (8, 256, 2048),
        (8, None),
        (48, None),
        &fixture_profile(),
    )?;
    let arenas = [1, 2, 4, 8]
        .into_iter()
        .map(|slots| ActivationArena::required_bytes(&graph, slots * 8))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .sum::<usize>() as u64;
    // The widest arena and the narrow graphs' arenas are reported apart.
    let captured = storage.arena + storage.narrow;
    assert!(
        captured >= arenas,
        "quote {captured} omits captured arenas {arenas}"
    );
    Ok(())
}

/// Wide verification pools (`verify = 8` under `DFlash2`) must step down in slot width rather than
/// passing a quote whose batched activation arena exceeds `arena_budget_bytes`.
#[test]
fn base_pool_fits_rejects_arenas_exceeding_device_arena_budget() -> Result<()> {
    let graph = fixture_graph(48)?;
    let weights = fixture_weights();
    let profile = fixture_profile();
    let recipe = tensor_state_recipe(&graph, &weights)?;
    let wide = SlotPool::required_bytes(
        &recipe,
        &graph,
        &weights,
        (64, 256, 2048),
        (8, None),
        (48, None),
        &profile,
    )?;
    let narrow = SlotPool::required_bytes(
        &recipe,
        &graph,
        &weights,
        (8, 256, 2048),
        (8, None),
        (48, None),
        &profile,
    )?;
    let quote_of = |width, target_pool: PoolStorage| PooledServingQuote {
        width,
        capacity: 256,
        kv_tokens: 0,
        prompt_width: 128,
        target_pool,
        target_pool_bytes: target_pool.total().unwrap_or(0),
        draft_pool_bytes: 0,
        target_worker_bytes: 0,
        draft_worker_bytes: 0,
        target_homes_bytes: 0,
        draft_homes_bytes: 0,
        graph_headroom_bytes: 0,
        total_bytes: target_pool.total().unwrap_or(0),
    };
    let tight_limit = wide.arena - 1;
    assert!(tight_limit >= narrow.arena);
    assert!(!base_pool_fits(&quote_of(64, wide), u64::MAX, tight_limit));
    assert!(base_pool_fits(&quote_of(8, narrow), u64::MAX, tight_limit));
    Ok(())
}

#[test]
fn pooled_graph_headroom_scales_with_draft_homes_and_stays_capped() -> Result<()> {
    let profile = fixture_profile();
    let no_draft = GraphHeadroom::pooled(&profile, 200, 16, 3, false)?;
    let with_draft = GraphHeadroom::pooled(&profile, 200, 64, 5, true)?;
    assert!(with_draft > no_draft);
    assert!(no_draft > profile.graph_headroom_bytes());
    let capped = GraphHeadroom::pooled(&profile, 100_000, 1024, 16, true)?;
    assert_eq!(
        capped,
        profile.graph_headroom_bytes() + GraphHeadroom::OVERHEAD_CAP
    );
    Ok(())
}

#[test]
fn private_graph_headroom_scales_with_captured_graphs_and_stays_capped() -> Result<()> {
    let profile = fixture_profile();
    let decode_only = ProgramGeometry {
        verification: 0,
        prompts: [0, 0],
    };
    let with_verify = ProgramGeometry {
        verification: 3,
        prompts: [0, 0],
    };
    let with_prompts = ProgramGeometry {
        verification: 3,
        prompts: [1024, 64],
    };
    let base = GraphHeadroom::private(&profile, 200, None, decode_only, None)?;
    let more_nodes = GraphHeadroom::private(&profile, 400, None, decode_only, None)?;
    let verified = GraphHeadroom::private(&profile, 200, None, with_verify, None)?;
    let prompted = GraphHeadroom::private(&profile, 200, None, with_prompts, None)?;
    let with_draft =
        GraphHeadroom::private(&profile, 200, Some(50), with_prompts, Some(with_prompts))?;
    assert!(base > profile.graph_headroom_bytes());
    assert!(more_nodes > base);
    assert!(verified > base);
    assert!(prompted > verified);
    assert!(with_draft > prompted);
    let capped = GraphHeadroom::private(
        &profile,
        100_000,
        Some(100_000),
        with_prompts,
        Some(with_prompts),
    )?;
    assert_eq!(
        capped,
        profile.graph_headroom_bytes() + GraphHeadroom::OVERHEAD_CAP
    );
    Ok(())
}

#[test]
fn readout_allocator_quotes_are_byte_identical() -> Result<()> {
    let (hidden, vocabulary) = (2048, 32_768);
    // Readout staging: 1 decode lane + private verify lanes (when > 1) + 1 final prompt lane.
    for (verify, prompts, expected_lanes) in [
        (0, [0, 0], 1u64),
        (1, [0, 0], 1),
        (3, [0, 0], 4),
        (0, [256, 64], 2),
        (3, [256, 64], 5),
        (8, [1024, 64], 10),
    ] {
        let geometry = ProgramGeometry {
            verification: verify,
            prompts,
        };
        assert_eq!(
            DeviceProgram::readout_bytes((hidden, vocabulary), geometry)?,
            (hidden as u64 + vocabulary as u64) * expected_lanes * F32
        );
    }
    assert!(
        DeviceProgram::readout_bytes(
            (usize::MAX, 1),
            ProgramGeometry {
                verification: 0,
                prompts: [0, 0],
            },
        )
        .is_err()
    );
    assert_eq!(
        DeviceProgram::full_readback_per_token_bytes(hidden, OutputReadout::None)?,
        0
    );
    assert_eq!(
        DeviceProgram::full_readback_per_token_bytes(hidden, OutputReadout::Logits)?,
        0
    );
    assert_eq!(
        DeviceProgram::full_readback_per_token_bytes(hidden, OutputReadout::Full)?,
        hidden as u64 * READBACK_COPIES * F32
    );
    assert_eq!(DeviceProgram::identity_table_per_token_bytes(), F32);
    Ok(())
}

#[test]
fn slot_home_allocator_quotes_are_byte_identical() -> Result<()> {
    let (vocabulary, capacity, width) = (32_768, 4096, 16);
    let profile = fixture_profile();
    let slot_geometry = ProgramGeometry {
        verification: 0,
        prompts: [0, 0],
    };

    // Target slot homes: (1-lane arena + bridge + lane_inputs + table + readout + prime_previous) * width.
    let graph = fixture_graph(48)?;
    for dtype in [ActivationDtype::F32, ActivationDtype::Bf16] {
        let mut weights = fixture_weights();
        weights.activation_dtype = dtype;
        let expected_one = ActivationArena::required_bytes_for(&graph, 1, dtype)? as u64
            + ActivationArena::required_bridge_bytes(&graph, &weights, dtype, 1)? as u64
            + lane_inputs::required_bytes(&weights, 48, slot_geometry, &profile)?
            + capacity as u64 * F32
            + (48u64 + vocabulary as u64) * F32
            + 48u64 * F32;
        assert_eq!(
            DeviceProgram::target_slot_home_bytes(
                &graph,
                &weights,
                (capacity, 48, vocabulary),
                &profile
            )?,
            expected_one
        );
        assert_eq!(
            DeviceProgram::target_slot_homes_bytes(
                &graph,
                &weights,
                (capacity, 48, vocabulary),
                width,
                &profile
            )?,
            expected_one * width as u64
        );
    }

    // Draft slot homes: (slot-home program fixed - recurrent_state_bytes(0)) * width.
    let mut draft_graph = fixture_graph(48)?;
    draft_graph.tensors.push(TensorSpec {
        id: TensorId::new(10)?,
        shape: vec![4, 64, 64],
        dtype: DType::F32,
        storage: TensorStorage::State {
            layer: 0,
            kind: StateKind::LinearAttention,
        },
    });
    let weights = fixture_weights();
    let recipe = tensor_state_recipe(&draft_graph, &weights)?;
    let expected_home = program_price(
        &recipe,
        &draft_graph,
        &weights,
        (48, vocabulary),
        OutputReadout::Logits,
        slot_geometry,
        &profile,
    )?
    .fixed
    .saturating_sub(recurrent_state_bytes(&recipe, 0)?);
    assert_eq!(
        DeviceProgram::draft_slot_homes_bytes(
            &recipe,
            &draft_graph,
            &weights,
            (48, vocabulary),
            width,
            &profile
        )?,
        expected_home * width as u64
    );
    Ok(())
}

#[test]
fn graph_headroom_matches_legacy_driver_overhead_byte_for_byte() -> Result<()> {
    let profile = fixture_profile();
    let base = profile.graph_headroom_bytes();
    let mib = MIB as u64;
    let kib = 1024u64;
    let cap = 2 * 1024 * mib;
    assert_eq!(GraphHeadroom::OVERHEAD_CAP, cap);

    // Pooled without draft: (2 + narrow) * (2 MiB + nodes * 20 KiB) + steps * nodes * 12 KiB.
    let (nodes, width, narrow, steps) = (320usize, 32usize, 3usize, 7usize);
    let per_graph = 2 * mib + nodes as u64 * 20 * kib;
    let expected_pooled = base + (2 + narrow as u64) * per_graph;
    assert_eq!(
        GraphHeadroom::pooled(&profile, nodes, width, narrow, false)?,
        expected_pooled
    );
    let expected_stepped = nodes as u64 * 12 * kib * steps as u64;
    assert_eq!(
        GraphHeadroom::pooled_with_steps(&profile, nodes, width, narrow, false, steps)?,
        expected_pooled + expected_stepped
    );

    // Pooled with draft adds (2 + narrow) * 2 MiB + width * 8 MiB before cap; steps stay outside cap.
    let expected_draft =
        expected_pooled + (2 + narrow as u64) * (2 * mib) + width as u64 * (8 * mib);
    assert_eq!(
        GraphHeadroom::pooled(&profile, nodes, width, narrow, true)?,
        expected_draft
    );
    assert_eq!(
        GraphHeadroom::pooled_with_steps(&profile, 100_000, 1024, 16, true, steps)?,
        base + cap + 100_000u64 * 12 * kib * steps as u64
    );

    // Private includes stepped graphs inside the cap.
    let target = ProgramGeometry {
        verification: 3,
        prompts: [1024, 64],
    };
    let target_steps = target.stepped_graphs();
    let target_widths = target.prompt_widths().len() - target_steps;
    let target_count = 1 + 1 + target_widths as u64 * 2;
    let expected_private =
        base + target_count * per_graph + nodes as u64 * 12 * kib * target_steps as u64;
    assert_eq!(
        GraphHeadroom::private(&profile, nodes, None, target, None)?,
        expected_private
    );
    Ok(())
}

/// Admission charges the verification partials only where the decode workspace allocates them:
/// a query group wider than one verification lane's stacked rows keeps only decode partials.
#[test]
fn verification_partials_follow_the_grouped_verify_geometry() -> Result<()> {
    let (mut graph, _) = attention_graph(128)?;
    let fixed = |graph: &DataflowGraph| -> Result<u64> {
        let mut weights = fixture_weights();
        weights.prefill_width = 128;
        weights.attention_profile = crate::AttentionProfile::Canonical;
        Ok(program_price(
            &tensor_state_recipe(graph, &weights)?,
            graph,
            &weights,
            (48, 48),
            OutputReadout::Logits,
            ProgramGeometry::new(&weights, false),
            &fixture_profile(),
        )?
        .fixed)
    };
    let grouped = fixed(&graph)?;
    for node in &mut graph.nodes {
        if let TensorOp::Attention { kv_heads, .. } = &mut node.op {
            *kv_heads = KV_HEADS / 2;
        }
    }
    let wide_group = fixed(&graph)?;
    // Each partial row holds the head's values plus a running maximum and sum, in F32.
    let row = (DIM as u64 + 2) * 4;
    // Grouped decode keeps 64 partitions of 16 padded rows per KV head and verification 64 of
    // 32 stacked rows; past eight query heads per KV head verification keeps none.
    let decode_rows = |kv_heads: usize| (kv_heads * 64 * 16) as u64;
    let verify_rows = (KV_HEADS * 64 * 32) as u64;
    assert_eq!(
        grouped - wide_group,
        (decode_rows(KV_HEADS) + verify_rows - decode_rows(KV_HEADS / 2)) * row
    );
    Ok(())
}

#[test]
fn bf16_activation_arena_halves_the_f32_byte_plan() -> Result<()> {
    let graph = fixture_graph(128)?;
    let f32 = ActivationArena::required_bytes(&graph, 4)?;
    let bf16 = ActivationArena::required_bytes_for(&graph, 4, ActivationDtype::Bf16)?;
    assert_eq!(bf16, 3072);
    let prompt_bf16 = ActivationArena::required_prompt_bytes_for(&graph, 4, ActivationDtype::Bf16)?;
    assert_eq!(prompt_bf16, 1536);
    assert!(f32 > bf16);
    assert!(ActivationArena::required_prompt_bytes(&graph, 4)? > prompt_bf16);
    Ok(())
}

#[test]
fn bf16_activation_dtype_bridge_and_resolution_follow_graph_coverage() -> Result<()> {
    let graph = fixture_graph(128)?;
    let weights = fixture_weights();
    assert_eq!(
        ActivationDtype::resolve(
            &graph,
            &weights,
            crate::AttentionProfile::Canonical,
            BlockFp8Bf16::Unsupported,
            None,
        ),
        ActivationDtype::F32
    );
    assert_eq!(
        ActivationDtype::resolve(
            &graph,
            &weights,
            crate::AttentionProfile::Canonical,
            BlockFp8Bf16::Unsupported,
            Some(ActivationDtype::Bf16),
        ),
        ActivationDtype::Bf16
    );
    assert_eq!(
        ActivationArena::required_bridge_bytes(&graph, &weights, ActivationDtype::F32, 4)?,
        0
    );
    assert_eq!(
        ActivationArena::required_bridge_bytes(&graph, &weights, ActivationDtype::Bf16, 4)?,
        0
    );
    Ok(())
}

#[test]
fn bf16_pooled_attention_bridge_covers_fp8_and_nvfp4() -> Result<()> {
    let q = TensorId::new(1)?;
    let k = TensorId::new(2)?;
    let v = TensorId::new(3)?;
    let out = TensorId::new(4)?;
    let state = TensorId::new(5)?;
    let graph = DataflowGraph {
        tensors: vec![
            TensorSpec {
                id: q,
                shape: vec![512],
                dtype: DType::F32,
                storage: TensorStorage::Activation,
            },
            TensorSpec {
                id: k,
                shape: vec![256],
                dtype: DType::F32,
                storage: TensorStorage::Activation,
            },
            TensorSpec {
                id: v,
                shape: vec![256],
                dtype: DType::F32,
                storage: TensorStorage::Activation,
            },
            TensorSpec {
                id: out,
                shape: vec![512],
                dtype: DType::F32,
                storage: TensorStorage::Activation,
            },
            TensorSpec {
                id: state,
                shape: vec![1, 256],
                dtype: DType::F32,
                storage: TensorStorage::State {
                    layer: 0,
                    kind: StateKind::AttentionKv,
                },
            },
        ],
        nodes: vec![TensorNode {
            id: OpId::new(1)?,
            layer: Some(0),
            op: TensorOp::Attention {
                query_heads: 4,
                kv_heads: 2,
                head_dim: 128,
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
        ..Default::default()
    };
    let mut weights = fixture_weights();
    weights.kv_element = NarrowElement::Fp8;
    let fp8 = ActivationArena::required_bridge_bytes(&graph, &weights, ActivationDtype::Bf16, 4)?;
    weights.kv_element = NarrowElement::NvFp4;
    let nvfp4 = ActivationArena::required_bridge_bytes(&graph, &weights, ActivationDtype::Bf16, 4)?;
    weights.kv_element = NarrowElement::Bf16;
    let bf16 = ActivationArena::required_bridge_bytes(&graph, &weights, ActivationDtype::Bf16, 4)?;
    assert!(fp8 > 0);
    assert_eq!(fp8, nvfp4);
    assert_eq!(bf16, 0);
    Ok(())
}

#[test]
fn nvfp4_legacy_split_cell_formula_matches_prefill_split_k_layout() -> Result<()> {
    use infer_cuda_kernels::contract::catalog::PROJECTION_NVFP4_LEGACY_SPLIT;
    use infer_ir::kernel_catalog::{ProjectionGeometry, ScratchPlan};

    let mut plan = ScratchPlan::default();
    let shape_a = ProjectionGeometry {
        rows: 32,
        outputs: 256,
        columns: 1024,
    };
    let shape_b = ProjectionGeometry {
        rows: 32,
        outputs: 512,
        columns: 1024,
    };
    plan.add_projection(&PROJECTION_NVFP4_LEGACY_SPLIT, shape_a)?;
    plan.add_projection(&PROJECTION_NVFP4_LEGACY_SPLIT, shape_a)?;
    plan.add_projection(&PROJECTION_NVFP4_LEGACY_SPLIT, shape_b)?;
    let expected = (PREFILL_SPLIT_K * 32 * (256 + 512)) as u64 * F32;
    assert_eq!(plan.quote()?.fixed_bytes, expected);
    Ok(())
}

#[test]
fn a_pool_shape_is_quoted_once() -> Result<()> {
    let quotes = PooledQuotes::default();
    let computed = Cell::new(0);
    let quote = |shape: PoolShape| {
        quotes.get(shape, || {
            computed.set(computed.get() + 1);
            Ok(PooledServingQuote {
                width: shape.0,
                capacity: shape.1,
                kv_tokens: shape.2,
                prompt_width: shape.3,
                target_pool: PoolStorage::default(),
                target_pool_bytes: 0,
                draft_pool_bytes: 0,
                target_worker_bytes: 0,
                draft_worker_bytes: 0,
                target_homes_bytes: 0,
                draft_homes_bytes: 0,
                graph_headroom_bytes: 0,
                total_bytes: 0,
            })
        })
    };
    for _ in 0..2 {
        assert_eq!(quote((4, 8192, 0, 1024))?.width, 4);
        assert_eq!(quote((4, 8192, 0, 2048))?.prompt_width, 2048);
        assert_eq!(quote((8, 8192, 0, 1024))?.width, 8);
    }
    assert_eq!(computed.get(), 3);
    let failing = quotes.get((1, 1, 1, 1), || Err(Error::invalid("no quote")));
    assert!(failing.is_err());
    assert_eq!(quote((1, 1, 1, 1))?.width, 1, "a failure is not kept");
    Ok(())
}
