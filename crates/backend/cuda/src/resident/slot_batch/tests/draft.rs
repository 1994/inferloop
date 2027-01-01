use super::super::*;
use crate::diagnostics::GraphProfileScope;
use crate::kernel_source::kernels as tile_kernels;
use crate::kernel_source::runtime::{Watch, bf16};
use crate::mlp::Matrix;
use crate::mlp::ProjectionWeight;
use crate::resident::lanes_attention_recorded;
use crate::resident::{ActivationDtype, NarrowElement};
use crate::resident::{DeviceProgram, FusionWeights, PromptBoundary, PromptScratchRegistry};
use crate::strategy::default_tiling;
use crate::tuning::resident_gemm::ResidentTuningSession;
use infer_core::OpId;
use infer_ir::{DType, DeviceTimingMode, TensorNode, TensorOp, TensorSpec};
use std::assert_matches;
use std::collections::{BTreeMap, BTreeSet};
use std::iter::once;
use std::sync::Arc;

/// Embedding, one attention layer and a residual add over a 32-wide hidden state.
fn fixture_graph() -> Result<DataflowGraph> {
    let mut graph = DataflowGraph::default();
    for (id, shape, storage) in [
        (
            1,
            vec![32, 32],
            TensorStorage::Weight {
                slot: "embedding".into(),
            },
        ),
        (2, vec![32], TensorStorage::Activation),
        (3, vec![32], TensorStorage::Activation),
        (
            4,
            vec![1, 32],
            TensorStorage::State {
                layer: 0,
                kind: StateKind::AttentionKv,
            },
        ),
        (5, vec![32], TensorStorage::Activation),
    ] {
        graph.tensors.push(TensorSpec {
            id: TensorId::new(id)?,
            shape,
            dtype: DType::F32,
            storage,
        });
    }
    for (id, op, inputs, output, states) in [
        (1, TensorOp::Embedding, vec![1], 2, vec![]),
        (
            2,
            TensorOp::Attention {
                query_heads: 1,
                kv_heads: 1,
                head_dim: 32,
                window: None,
                bias: None,
                sinks: false,
                bidirectional: false,
                scale: None,
                sparse: None,
            },
            vec![2, 2, 2],
            3,
            vec![4],
        ),
        (3, TensorOp::Add, vec![3, 3], 5, vec![]),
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
            states: states
                .into_iter()
                .map(TensorId::new)
                .collect::<Result<_>>()?,
        });
    }
    graph.hidden = Some(TensorId::new(3)?);
    graph.logits = Some(TensorId::new(5)?);
    Ok(graph)
}

fn fixture(device: &CudaDevice) -> Result<(DataflowGraph, ProgramWeights)> {
    let graph = fixture_graph()?;
    let values = |n| {
        (0..n)
            .map(|i| bf16::from_f32(f32::from(u16::try_from(i % 31).unwrap()) / 31.0 - 0.5))
            .collect()
    };
    let weights = ProgramWeights {
        kernels: Arc::new(tile_kernels(0)),
        mrope: false,
        autotune: false,
        resident_tuning: Arc::new(ResidentTuningSession::with_machine_table()),
        chunked_recurrent: false,
        batch_width: 0,
        prefill_width: 1,
        narrow_prefill_width: 0,
        attention_profile: crate::AttentionProfile::Canonical,
        recurrent_profile: crate::RecurrentProfile::F32,
        prompt_boundary: PromptBoundary::SplitsReplay,
        activation_dtype: ActivationDtype::F32,
        fusion: Some(FusionWeights {
            projection: ProjectionWeight::Dense(Matrix::upload(
                device,
                values(32 * 64),
                &[32, 64],
            )?),
            tiling: default_tiling()?,
            norms: device.runtime().upload(vec![1.0; 64])?,
            epsilon: 1e-6,
            offset: 0.0,
        }),
        embeddings: BTreeMap::from([(TensorId::ONE, device.runtime().upload(values(32 * 32))?)]),
        projections: BTreeMap::new(),
        test_formats: BTreeMap::new(),
        expert_banks: BTreeMap::new(),
        constants: BTreeMap::new(),
        fp8_inputs: BTreeSet::new(),
        input_scales: BTreeMap::new(),
        reencoded_fp4: BTreeSet::new(),
        kv_scales: BTreeMap::new(),
        kv_element: NarrowElement::default(),
        tiling: BTreeMap::new(),
        rope_axes: BTreeMap::new(),
        rope_frequencies: BTreeMap::new(),
        ple_staging: None,
        exact_lm_head: None,
        device_timing: DeviceTimingMode::Off,
        graph_profile: None,
        graph_scope: GraphProfileScope::Node,
    };
    Ok((graph, weights))
}
fn external(slot: usize, step: usize) -> Vec<f32> {
    (0..32)
        .map(|i| f32::from(u16::try_from((i + slot * 7 + step * 3) % 29).unwrap()) / 17.0 - 0.5)
        .collect()
}
fn close(a: &(Vec<f32>, Vec<f32>), b: &(Vec<f32>, Vec<f32>)) {
    assert_eq!(a.0.len(), b.0.len());
    assert_eq!(a.1.len(), b.1.len());
    for (a, b) in a.0.iter().chain(&a.1).zip(b.0.iter().chain(&b.1)) {
        assert!((a - b).abs() < 0.00002, "{a} != {b}");
    }
}
#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn external_hidden_batch_preserves_private_kv_and_rollback() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let (graph, weights) = fixture(&device)?;
    let mut pool = SlotPool::new(&device, &graph, &weights, 4, 64, 32, (32, 0), None)?;
    let mut references = (0..4)
        .map(|_| {
            DeviceProgram::new(
                &device,
                &graph,
                &weights,
                &PromptScratchRegistry::default(),
                128,
                32,
                32,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    for (slot, reference) in references.iter_mut().enumerate() {
        for position in 0..slot + 2 {
            reference.step(
                u32::try_from(position).unwrap(),
                position + 1,
                position,
                Some(&external(slot, position)),
                true,
            )?;
        }
        pool.bind(
            slot,
            reference.states(),
            reference.fp8_states(),
            reference.position(),
            &device,
        )?;
    }
    for active in [vec![0, 1, 2, 3], vec![2, 0], vec![1], vec![3, 1, 0]] {
        let hidden: Vec<_> = active
            .iter()
            .map(|&slot| external(slot, references[slot].position()))
            .collect();
        let lanes: Vec<_> = active
            .iter()
            .map(|&slot| {
                let p = references[slot].position();
                (slot, u32::try_from(p % 32).unwrap(), p + 1, p)
            })
            .collect();
        let actual = pool.run_external(
            &device,
            &lanes,
            &hidden.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        )?;
        for ((&slot, h), actual) in active.iter().zip(&hidden).zip(&actual) {
            let p = references[slot].position();
            let expected =
                references[slot].step(u32::try_from(p % 32).unwrap(), p + 1, p, Some(h), true)?;
            close(actual, &expected);
        }
    }
    // Different rejection depths share one catch-up replay. Inactive slots must
    // retain their timeline, and rewound rows must overwrite the rejected suffix.
    for (slot, reference) in references.iter_mut().enumerate() {
        let position = reference.position() - slot.min(2);
        pool.rewind_external(slot, position)?;
        reference.rewind_attention(position)?;
    }
    assert!(pool.rewind_external(0, 65).is_err());
    assert!(pool.rewind_external(4, 0).is_err());
    for active in [vec![0, 1, 2, 3], vec![1, 3]] {
        let hidden: Vec<_> = active.iter().map(|&slot| external(slot, 37)).collect();
        let lanes: Vec<_> = active
            .iter()
            .map(|&slot| {
                let p = references[slot].position();
                (slot, 23, p + 1, p)
            })
            .collect();
        let actual = pool.run_external(
            &device,
            &lanes,
            &hidden.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        )?;
        for ((&slot, h), actual) in active.iter().zip(&hidden).zip(&actual) {
            let p = references[slot].position();
            close(actual, &references[slot].step(23, p + 1, p, Some(h), true)?);
        }
    }
    check_state_only(&device, &mut pool, &mut references)?;
    check_exported_attention(&device, &graph, &weights, &pool, &mut references)
}

fn check_exported_attention(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    pool: &SlotPool,
    references: &mut [DeviceProgram],
) -> Result<()> {
    for (slot, reference) in references.iter_mut().enumerate() {
        let mut restored = DeviceProgram::new(
            device,
            graph,
            weights,
            &PromptScratchRegistry::default(),
            128,
            32,
            32,
        )?;
        pool.export_attention(slot, &mut restored, device)?;
        let p = reference.position() - 1;
        reference.rewind_attention(p)?;
        restored.rewind_attention(p)?;
        let h = external(slot, 19);
        close(
            &reference.step(17, p + 1, p, Some(&h), true)?,
            &restored.step(17, p + 1, p, Some(&h), true)?,
        );
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn accepted_draft_tokens_refresh_kv_with_target_hidden_rows() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let (graph, weights) = fixture(&device)?;
    let mut pool = SlotPool::new(&device, &graph, &weights, 2, 64, 32, (32, 0), None)?;
    let mut reference = DeviceProgram::new(
        &device,
        &graph,
        &weights,
        &PromptScratchRegistry::default(),
        128,
        32,
        32,
    )?;
    for position in 0..3 {
        reference.step(
            2,
            position + 1,
            position,
            Some(&external(0, position)),
            false,
        )?;
    }
    pool.bind(0, reference.states(), reference.fp8_states(), 3, &device)?;
    let submitted_hidden = external(0, 3);
    let draft = pool.run_external(&device, &[(0, 5, 4, 3)], &[&submitted_hidden])?;
    reference.step(5, 4, 3, Some(&submitted_hidden), false)?;
    // Simulate two accepted proposals. The second draft step used its own hidden
    // row, whereas the committed draft context must use the target's row.
    pool.run_external(&device, &[(0, 7, 5, 4)], &[&draft[0].0])?;
    pool.rewind_external(0, 4)?;
    for (offset, token) in [7, 9].into_iter().enumerate() {
        let target_hidden = external(1, offset + 21);
        pool.run_external_readout(
            &device,
            &[(0, token, 5 + offset, 4 + offset)],
            &[&target_hidden],
            false,
        )?;
        reference.step(token, 5 + offset, 4 + offset, Some(&target_hidden), false)?;
    }
    let next = external(1, 30);
    let actual = pool.run_external(&device, &[(0, 11, 7, 6)], &[&next])?;
    close(&actual[0], &reference.step(11, 7, 6, Some(&next), true)?);
    Ok(())
}

fn check_state_only(
    device: &CudaDevice,
    pool: &mut SlotPool,
    references: &mut [DeviceProgram],
) -> Result<()> {
    // State-only catch-up omits the vocabulary head and host readout. Its next
    // ordinary decode must still match independently executed private programs.
    for read_logits in [false, true] {
        let active = [3, 0, 2];
        let hidden: Vec<_> = active.iter().map(|&slot| external(slot, 43)).collect();
        let lanes: Vec<_> = active
            .iter()
            .map(|&slot| {
                let p = references[slot].position();
                (slot, 11, p + 1, p)
            })
            .collect();
        let actual = pool.run_external_readout(
            device,
            &lanes,
            &hidden.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            read_logits,
        )?;
        for ((&slot, h), actual) in active.iter().zip(&hidden).zip(&actual) {
            let p = references[slot].position();
            let expected = references[slot].step(11, p + 1, p, Some(h), true)?;
            if read_logits {
                close(actual, &expected);
            } else {
                assert!(actual.0.is_empty() && actual.1.is_empty());
            }
        }
    }
    Ok(())
}

/// Non-identity block tables must scatter a private prefix, isolate live slots, and
/// overwrite a released slot's old data before its blocks serve another request.
#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn paged_kv_scatter_survives_exhaustion_and_block_reuse() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let (graph, mut weights) = fixture(&device)?;
    weights.fusion = None;
    weights.kv_scales.insert(TensorId::new(4)?, [0.01, 0.02]);
    let mut pool = SlotPool::new(&device, &graph, &weights, 3, 96, 32, (32, 0), Some(160))?;
    assert_eq!(pool.kv_pages(), (5, 5));
    let mut references = (0..3)
        .map(|_| {
            DeviceProgram::new(
                &device,
                &graph,
                &weights,
                &PromptScratchRegistry::default(),
                96,
                32,
                32,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    for (slot, count) in [(0, 33), (1, 65)] {
        assert!(pool.take_slot(slot));
        assert!(pool.assign(slot, count + 1, &device)?);
        for position in 0..count {
            references[slot].step(
                u32::try_from((position + slot * 7) % 32).unwrap(),
                position,
                position,
                None,
                false,
            )?;
        }
        pool.bind(
            slot,
            references[slot].states(),
            references[slot].fp8_states(),
            count,
            &device,
        )?;
    }
    assert!(pool.take_slot(2));
    assert_eq!(pool.kv_pages(), (5, 0));
    assert!(!pool.assign(2, 1, &device)?);
    assert_eq!(pool.kv_pages(), (5, 0));
    assert!(pool.assign(0, pool.capacity() + 1, &device).is_err());
    let table = device.runtime().read(&pool.tables[1])?;
    assert_ne!(&table[..2], &[0, 1], "slot 1 must read through its table");
    for active in [vec![1, 0], vec![0], vec![1]] {
        let lanes: Vec<_> = active
            .iter()
            .map(|&slot| {
                let position = references[slot].position();
                (
                    slot,
                    u32::try_from((position + slot * 7) % 32).unwrap(),
                    position,
                    position,
                )
            })
            .collect();
        let actual = pool.run_lanes(&device, &lanes)?;
        for ((&slot, &(.., token, position, _)), actual) in active.iter().zip(&lanes).zip(&actual) {
            let expected = references[slot].step(token, position, position, None, true)?;
            close(actual, &(Vec::new(), expected.1));
        }
    }
    pool.release(0);
    assert_eq!(pool.kv_pages(), (5, 2));
    assert!(pool.assign(2, 34, &device)?);
    assert_eq!(pool.kv_pages(), (5, 0));
    for position in 0..33 {
        references[2].step(
            u32::try_from((position * 3 + 5) % 32).unwrap(),
            position,
            position,
            None,
            false,
        )?;
    }
    pool.bind(
        2,
        references[2].states(),
        references[2].fp8_states(),
        33,
        &device,
    )?;
    let actual = pool.run_lanes(&device, &[(2, 17, 33, 33), (1, 19, 67, 67)])?;
    let expected = references[2].step(17, 33, 33, None, true)?;
    close(&actual[0], &(Vec::new(), expected.1));
    let expected = references[1].step(19, 67, 67, None, true)?;
    close(&actual[1], &(Vec::new(), expected.1));
    pool.release(1);
    pool.release(2);
    assert_eq!(pool.paging.as_ref().unwrap().pages.free_blocks(), 5);
    assert_eq!(pool.free_slots(), 3);
    Ok(())
}

fn paged_attention_reuse_fixture(device: &CudaDevice) -> Result<(DataflowGraph, ProgramWeights)> {
    let (mut graph, mut weights) = fixture(device)?;
    // Make the attention output temporary: the final Add reuses its physical arena slot.
    // Keeping owned shared row aliases would panic when that slot is written again.
    graph.tensors.push(TensorSpec {
        id: TensorId::new(6)?,
        shape: vec![32],
        dtype: DType::F32,
        storage: TensorStorage::Activation,
    });
    graph.nodes.push(TensorNode {
        id: OpId::new(4)?,
        layer: None,
        op: TensorOp::Add,
        inputs: vec![TensorId::new(5)?, TensorId::new(5)?],
        outputs: vec![TensorId::new(6)?],
        states: Vec::new(),
    });
    graph.hidden = Some(TensorId::new(5)?);
    graph.logits = Some(TensorId::new(6)?);
    weights.fusion = None;
    weights.kv_scales.insert(TensorId::new(4)?, [0.01, 0.02]);
    graph.plan_lifetimes()?;
    let slot = |id| {
        graph
            .lifetimes
            .iter()
            .find(|life| life.tensor == id)
            .unwrap()
            .slot
    };
    assert_eq!(slot(TensorId::new(3)?), slot(TensorId::new(6)?));
    Ok((graph, weights))
}

/// Candidate chains of up to `verify` tokens per slot: slot, tokens and accepted count.
type VerifyRound = Vec<(usize, Vec<u32>, usize)>;

/// Candidates read one paged cache while preserving each candidate's causal prefix, against a
/// serial decode of the same tokens; then a released slot is reused.
fn paged_verify_matches_serial(verify: usize, rounds: Vec<VerifyRound>) -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let (graph, weights) = paged_attention_reuse_fixture(&device)?;
    let mut pool = SlotPool::new(
        &device,
        &graph,
        &weights,
        4,
        128,
        32,
        (32, verify),
        Some(384),
    )?;
    let mut serial = (0..4)
        .map(|_| {
            DeviceProgram::new(
                &device,
                &graph,
                &weights,
                &PromptScratchRegistry::default(),
                128,
                32,
                32,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    for (slot, prefix) in [17, 33, 65, 97].into_iter().enumerate() {
        assert!(pool.take_slot(slot));
        assert!(pool.assign(slot, prefix + 16, &device)?);
        for position in 0..prefix {
            serial[slot].step(
                u32::try_from((position * 3 + slot * 7) % 32).unwrap(),
                position,
                position,
                None,
                false,
            )?;
        }
        pool.bind(
            slot,
            serial[slot].states(),
            serial[slot].fp8_states(),
            prefix,
            &device,
        )?;
    }
    assert_ne!(&device.runtime().read(&pool.tables[1])?[..2], &[0, 1]);
    for plans in rounds {
        let mut lanes = Vec::new();
        let mut expected = Vec::new();
        for (slot, tokens, accepted) in &plans {
            let start = serial[*slot].position();
            let mut output = Vec::new();
            for (offset, &token) in tokens.iter().enumerate() {
                let position = start + offset;
                lanes.push((*slot, offset, token, position, position));
                output.push(serial[*slot].step(token, position, position, None, true)?);
            }
            serial[*slot].rewind_attention(start + accepted + 1)?;
            expected.push(output);
        }
        let chain = plans.iter().map(|(_, tokens, _)| tokens.len()).max();
        let shape = pool.round_shape(plans.iter().map(|plan| plan.0), chain.unwrap_or(1));
        let actual = pool.run_verify(&device, &lanes)?;
        for ((slot, tokens, accepted), expected) in plans.into_iter().zip(expected) {
            for (row, expected) in expected.iter().enumerate() {
                close(&actual[slot * shape.lanes + row], expected);
            }
            assert_eq!(tokens.len(), expected.len());
            pool.commit_verify(&device, slot, accepted)?;
            assert_eq!(pool.cursors()[slot], serial[slot].position());
        }
    }
    pool.release(1);
    serial[1].reset()?;
    serial[1].step(29, 0, 0, None, false)?;
    assert!(pool.take_slot(1));
    assert!(pool.assign(1, 4, &device)?);
    pool.bind(1, serial[1].states(), serial[1].fp8_states(), 1, &device)?;
    let shape = pool.round_shape(once(1), 2);
    let actual = pool.run_verify(&device, &[(1, 0, 2, 1, 1), (1, 1, 28, 2, 2)])?;
    close(&actual[shape.lanes], &serial[1].step(2, 1, 1, None, true)?);
    close(
        &actual[shape.lanes + 1],
        &serial[1].step(28, 2, 2, None, true)?,
    );
    pool.commit_verify(&device, 1, 1)?;
    Ok(())
}

/// Three candidates take the grouped verification kernel.
#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn paged_verify_attention_matches_scalar_causality_and_reuse() -> Result<()> {
    paged_verify_matches_serial(
        3,
        vec![
            vec![
                (3, vec![3, 7, 11], 2),
                (1, vec![9, 13, 17], 0),
                (0, vec![1, 5], 1),
            ],
            vec![
                (2, vec![19, 23, 27], 1),
                (3, vec![4], 0),
                (1, vec![10, 14], 1),
            ],
            vec![
                (0, vec![6, 12, 18], 0),
                (2, vec![20], 0),
                (3, vec![8, 16, 24], 2),
            ],
        ],
    )
}

/// A wider block attends every candidate lane in one lane-batched launch, each through its own
/// slot's page table, in the pool-wide and the narrower verify graphs.
#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn wide_paged_verify_attends_every_lane_in_one_launch() -> Result<()> {
    let before = lanes_attention_recorded();
    paged_verify_matches_serial(
        8,
        vec![
            vec![
                (3, vec![3, 7, 11, 2, 9, 30, 1, 4], 5),
                (1, vec![9, 13, 17, 21], 0),
                (0, vec![1, 5], 1),
                (2, vec![12, 6, 18, 24, 0, 31, 15, 8], 7),
            ],
            vec![
                (2, vec![19, 23, 27], 1),
                (3, vec![4], 0),
                (1, vec![10, 14, 26, 22, 3, 5], 3),
            ],
            // Two busy slots replay a narrower verify graph.
            vec![(1, vec![7, 2, 30, 11, 19], 4), (0, vec![13, 25, 6], 2)],
        ],
    )?;
    assert!(
        lanes_attention_recorded() > before,
        "the wide verify graph recorded no lane-batched attention"
    );
    Ok(())
}

/// Kernels address weights by device pointer, so a program must keep them alive itself: a sequence
/// can outlive the `LoadedModel` that built it, and a pool drops after its executor's model.
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn programs_and_pools_keep_their_weights_after_the_owner_drops_them() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let (graph, mut weights) = fixture(&device)?;
    let weight = device.runtime().upload(vec![0.0f32; 32])?;
    let held = [weight.watch()];
    weights.constants.insert(TensorId::new(999)?, weight);
    let program = DeviceProgram::new(
        &device,
        &graph,
        &weights,
        &PromptScratchRegistry::default(),
        128,
        32,
        32,
    )?;
    let pool = SlotPool::new(&device, &graph, &weights, 4, 64, 32, (32, 0), None)?;
    drop(weights);
    assert!(held.iter().all(Watch::is_live));
    drop(program);
    assert!(held.iter().all(Watch::is_live));
    drop(pool);
    assert!(held.iter().all(|weight| !weight.is_live()));
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn bf16_narrow_kv_scatters_and_gathers_across_paged_blocks() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let runtime = device.runtime();
    let (heads, dim, rows, pages) = (2, 16, 41, 4);
    let physical = pages * KV_BLOCK_TOKENS;
    let id = TensorId::new(7)?;
    let src_keys: Vec<_> = (0..heads * rows * dim)
        .map(|i| bf16::from_f32((f32::from(u16::try_from(i % 113).unwrap()) - 56.0) * 11.0))
        .collect();
    let src_values: Vec<_> = src_keys.iter().copied().rev().collect();
    let src = NarrowState::Bf16(KvState {
        keys: runtime.upload(src_keys.clone())?,
        values: runtime.upload(src_values.clone())?,
        layout: KvLayout { heads, rows, dim },
    });
    let pool_state = NarrowState::zeros(
        &device,
        KvLayout {
            heads,
            rows: physical,
            dim,
        },
        NarrowElement::Bf16,
    )?;
    let blocks = [3_i32, 1];
    let mut dst_map = BTreeMap::new();
    dst_map.insert(id, pool_state);
    let mut src_map = BTreeMap::new();
    src_map.insert(id, src);
    runtime.enqueue(|transfers| {
        SlotPool::scatter_kv_narrow(&dst_map, &src_map, id, (rows, &blocks), transfers)
    })?;
    let gathered = gather_narrow(&dst_map[&id], rows, Some(&blocks), &device)?;
    let NarrowState::Bf16(state) = gathered else {
        panic!("expected a BF16 gathered cache");
    };
    assert_eq!(runtime.read(&state.keys)?, src_keys);
    assert_eq!(runtime.read(&state.values)?, src_values);
    Ok(())
}

/// A paged slot moved to a free low slot keeps its KV pages, state and cursor, and its
/// next verification matches the serial reference. The lease ledger moves with it when the
/// source is leased, while a draft-pool move leaves the ledger alone.
fn paged_relocation_preserves_verify_state(leased: bool) -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let (graph, weights) = paged_attention_reuse_fixture(&device)?;
    let mut pool = SlotPool::new(&device, &graph, &weights, 4, 128, 32, (32, 3), Some(384))?;
    let prefix = 33usize;
    let mut reference = DeviceProgram::new(
        &device,
        &graph,
        &weights,
        &PromptScratchRegistry::default(),
        128,
        32,
        32,
    )?;
    for position in 0..prefix {
        reference.step(
            u32::try_from((position * 5 + 3) % 32).unwrap(),
            position,
            position,
            None,
            false,
        )?;
    }
    if leased {
        assert!(pool.take_slot(3));
    }
    assert!(pool.assign(3, prefix + 16, &device)?);
    pool.bind(
        3,
        reference.states(),
        reference.fp8_states(),
        prefix,
        &device,
    )?;
    let free_pages = pool.paging.as_ref().unwrap().pages.free_blocks();
    if leased {
        pool.move_leased_slot(3, 0, prefix, &device)?;
        assert_eq!(pool.leased_slots(), vec![0]);
        assert_eq!(pool.free_slots(), 3);
    } else {
        pool.relocate_slot(3, 0, prefix, &device)?;
        assert_matches!(pool.leased_slots().as_slice(), []);
    }
    assert_eq!(
        pool.paging.as_ref().unwrap().pages.free_blocks(),
        free_pages
    );
    assert_eq!(pool.cursors()[0], prefix);
    assert_eq!(pool.cursors()[3], 0);
    assert_eq!(pool.narrow_rung(1), Some(1));
    assert_eq!(pool.narrow_rung(2), Some(2));
    assert_eq!(pool.narrow_rung(3), None);
    let token = 7u32;
    let actual = pool.run_verify(&device, &[(0, 0, token, prefix, prefix)])?;
    let expected = reference.step(token, prefix, prefix, None, true)?;
    close(&actual[0], &expected);
    pool.commit_verify(&device, 0, 0)?;
    assert_eq!(pool.cursors()[0], prefix + 1);
    if leased {
        let pages = pool.paging.as_ref().unwrap().pages.free_blocks();
        pool.release(0);
        assert!(pool.paging.as_ref().unwrap().pages.free_blocks() > pages);
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn paged_leased_relocation_preserves_verify_state() -> Result<()> {
    paged_relocation_preserves_verify_state(true)
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn paged_draft_pool_relocation_preserves_verify_state() -> Result<()> {
    paged_relocation_preserves_verify_state(false)
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn unpaged_relocation_moves_recurrent_state_and_kv() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let (graph, weights) = paged_attention_reuse_fixture(&device)?;
    let mut pool = SlotPool::new(&device, &graph, &weights, 4, 128, 32, (32, 0), None)?;
    let prefix = 33usize;
    let mut reference = DeviceProgram::new(
        &device,
        &graph,
        &weights,
        &PromptScratchRegistry::default(),
        128,
        32,
        32,
    )?;
    for position in 0..prefix {
        reference.step(
            u32::try_from((position * 7 + 1) % 32).unwrap(),
            position,
            position,
            None,
            false,
        )?;
    }
    assert!(pool.take_slot(3));
    pool.bind(
        3,
        reference.states(),
        reference.fp8_states(),
        prefix,
        &device,
    )?;
    pool.move_leased_slot(3, 0, prefix, &device)?;
    assert_eq!(pool.leased_slots(), vec![0]);
    assert_eq!(pool.cursors()[0], prefix);
    assert_eq!(pool.cursors()[3], 0);
    assert_eq!(pool.narrow_rung(1), Some(1));
    let token = 11u32;
    let actual = pool.run_lanes(&device, &[(0, token, prefix, prefix)])?;
    let expected = reference.step(token, prefix, prefix, None, true)?;
    close(&actual[0], &(Vec::new(), expected.1));
    assert_eq!(pool.cursors()[0], prefix + 1);
    Ok(())
}
