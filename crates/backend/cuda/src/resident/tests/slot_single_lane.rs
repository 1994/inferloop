//! One busy slot decodes FP8 weights like a private program: the row every projection reads must
//! have been written by the kernels before it.
use super::super::slot_batch::SlotPool;
use super::super::*;
use crate::AttentionProfile;
use crate::constants::FP8_BLOCK_COLUMNS;
use crate::device::CudaDevice;
use crate::diagnostics::GraphProfileScope;
use crate::kernel_source::kernels as tile_kernels;
use crate::kernel_source::runtime::{bf16, f8e4m3fn};
use crate::mlp::{Matrix, ProjectionWeight};
use crate::tuning::resident_gemm::ResidentTuningSession;
use infer_core::{OpId, Result, TensorId};
use infer_ir::{
    DType, DataflowGraph, DeviceTimingMode, TensorNode, TensorOp, TensorSpec, TensorStorage,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const HIDDEN: usize = 128;
const INNER: usize = 256;
const VOCABULARY: usize = 32;
/// Decoded in order, one per position.
const TOKENS: [u32; 6] = [3, 10, 17, 24, 31, 6];
const CAPACITY: usize = 32;
/// A private program reads the activations unquantized: half a unit in the last place of the three
/// mantissa bits of E4M3.
const TOLERANCE: f32 = 1.0 / 16.0;

const EMBEDDING: u64 = 1;
const NORM: u64 = 2;
const GATE: u64 = 3;
const UP: u64 = 4;
const DOWN: u64 = 5;
const OUTPUT_NORM: u64 = 6;
const HEAD: u64 = 7;
const MIX: u64 = 8;
const LOGITS: u64 = 19;

/// How the fixture's FP8 weights are scaled.
#[derive(Clone, Copy, Debug)]
enum Scaling {
    Block,
    Channel,
}

/// A gated MLP between two norms: the second norm feeds one projection alone.
fn fixture_graph() -> Result<DataflowGraph> {
    let mut graph = DataflowGraph::default();
    let weights = [
        (EMBEDDING, vec![VOCABULARY, HIDDEN]),
        (NORM, vec![HIDDEN]),
        (GATE, vec![INNER, HIDDEN]),
        (UP, vec![INNER, HIDDEN]),
        (DOWN, vec![HIDDEN, INNER]),
        (OUTPUT_NORM, vec![HIDDEN]),
        (HEAD, vec![VOCABULARY, HIDDEN]),
        (MIX, vec![HIDDEN, HIDDEN]),
    ];
    for (id, shape) in weights {
        graph.tensors.push(TensorSpec {
            id: TensorId::new(id)?,
            shape,
            dtype: DType::F32,
            storage: TensorStorage::Weight {
                slot: format!("weight{id}"),
            },
        });
    }
    let norm = || TensorOp::Norm {
        head_dim: HIDDEN,
        epsilon: 1.0e-6,
        offset: 0.0,
    };
    let nodes = [
        (TensorOp::Embedding, vec![EMBEDDING], 10, HIDDEN),
        (norm(), vec![10, NORM], 11, HIDDEN),
        (TensorOp::Linear, vec![11, GATE], 12, INNER),
        (TensorOp::Linear, vec![11, UP], 13, INNER),
        (TensorOp::Silu, vec![12], 14, INNER),
        (TensorOp::Multiply, vec![14, 13], 15, INNER),
        (TensorOp::Linear, vec![15, DOWN], 16, HIDDEN),
        (norm(), vec![16, OUTPUT_NORM], 17, HIDDEN),
        (TensorOp::Linear, vec![17, MIX], 18, HIDDEN),
        (TensorOp::Linear, vec![18, HEAD], LOGITS, VOCABULARY),
    ];
    for (id, (op, inputs, output, width)) in (1..).zip(nodes) {
        let output = TensorId::new(output)?;
        graph.tensors.push(TensorSpec {
            id: output,
            shape: vec![width],
            dtype: DType::F32,
            storage: TensorStorage::Activation,
        });
        graph.nodes.push(TensorNode {
            id: OpId::new(id)?,
            layer: None,
            op,
            inputs: inputs
                .into_iter()
                .map(TensorId::new)
                .collect::<Result<_>>()?,
            outputs: vec![output],
            states: Vec::new(),
        });
    }
    graph.hidden = Some(TensorId::new(16)?);
    graph.logits = Some(TensorId::new(LOGITS)?);
    graph.plan_lifetimes()?;
    Ok(graph)
}

/// Deterministic values in `[-0.5, 0.5)`.
fn values(length: usize, salt: usize) -> Vec<f32> {
    (0..length)
        .map(|index| f32::from(u8::try_from((index * 37 + salt * 11) % 251).unwrap_or(0)) / 251.0)
        .map(|value| value - 0.5)
        .collect()
}

/// A finite E4M3 bit pattern: magnitudes from 1/4 to 15/8 of either sign.
fn code(index: usize) -> u8 {
    let magnitude = u8::try_from(index % 24).unwrap_or(0) + 40;
    let sign = if index % 7 < 3 { 0x80 } else { 0 };
    sign | magnitude
}

fn projection(
    device: &CudaDevice,
    [outputs, columns]: [usize; 2],
    salt: usize,
    scaling: Scaling,
) -> Result<ProjectionWeight> {
    let codes = (0..outputs * columns)
        .map(|index| f8e4m3fn(code(index * 13 + salt)))
        .collect();
    let codes = Matrix::upload(device, codes, &[outputs, columns])?;
    let blocks = columns / FP8_BLOCK_COLUMNS;
    Ok(match scaling {
        Scaling::Block => ProjectionWeight::Fp8Block(
            codes,
            Matrix::upload(device, vec![0.5; outputs * blocks], &[outputs, blocks])?,
            None,
        ),
        Scaling::Channel => {
            ProjectionWeight::Fp8(codes, device.runtime().upload(vec![0.5; outputs])?)
        }
    })
}

fn fixture(
    device: &CudaDevice,
    scaling: Scaling,
    attention_profile: AttentionProfile,
) -> Result<ProgramWeights> {
    let id = TensorId::new;
    let mut projections = BTreeMap::new();
    for (weight, shape) in [
        (GATE, [INNER, HIDDEN]),
        (UP, [INNER, HIDDEN]),
        (DOWN, [HIDDEN, INNER]),
        (HEAD, [VOCABULARY, HIDDEN]),
        (MIX, [HIDDEN, HIDDEN]),
    ] {
        let salt = projections.len();
        projections.insert(id(weight)?, projection(device, shape, salt, scaling)?);
    }
    let fp8_inputs: BTreeSet<_> = projections.keys().copied().collect();
    let embedding = values(VOCABULARY * HIDDEN, 1)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    Ok(ProgramWeights {
        kernels: Arc::new(tile_kernels(0)),
        mrope: false,
        autotune: false,
        resident_tuning: Arc::new(ResidentTuningSession::with_machine_table()),
        chunked_recurrent: false,
        batch_width: 0,
        prefill_width: 1,
        narrow_prefill_width: 0,
        attention_profile,
        recurrent_profile: crate::RecurrentProfile::F32,
        prompt_boundary: PromptBoundary::SplitsReplay,
        activation_dtype: ActivationDtype::F32,
        fusion: None,
        embeddings: BTreeMap::from([(id(EMBEDDING)?, device.runtime().upload(embedding)?)]),
        projections,
        test_formats: BTreeMap::new(),
        expert_banks: BTreeMap::new(),
        constants: BTreeMap::from([
            (id(NORM)?, device.runtime().upload(vec![1.0; HIDDEN])?),
            (
                id(OUTPUT_NORM)?,
                device.runtime().upload(vec![1.5; HIDDEN])?,
            ),
        ]),
        fp8_inputs,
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
    })
}

/// The largest difference from `expected`, relative to its largest magnitude.
fn deviation(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let peak = expected.iter().fold(0.0_f32, |peak, v| peak.max(v.abs()));
    assert!(peak > 0.0, "the reference is empty");
    let error = actual.iter().zip(expected).map(|(a, e)| (a - e).abs());
    error.fold(0.0, f32::max) / peak
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn one_busy_slot_decodes_fp8_like_a_private_program() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let graph = fixture_graph()?;
    for scaling in [Scaling::Block, Scaling::Channel] {
        for profile in [AttentionProfile::Canonical, AttentionProfile::Bf16] {
            let weights = fixture(&device, scaling, profile)?;
            let pool = |width| {
                let output = (VOCABULARY, 0);
                SlotPool::new(
                    &device, &graph, &weights, width, CAPACITY, HIDDEN, output, None,
                )
            };
            let mut private = DeviceProgram::new(
                &device,
                &graph,
                &weights,
                &PromptScratchRegistry::default(),
                CAPACITY,
                HIDDEN,
                VOCABULARY,
            )?;
            // The narrow rung of a two-slot pool and the only graph of a one-slot pool.
            let (mut both, mut rung, mut lone) = (pool(2)?, pool(2)?, pool(1)?);
            for (position, token) in TOKENS.into_iter().enumerate() {
                let busy = |slot| (slot, token, position, position);
                let float = private.step(token, position, position, None, true)?.1;
                let pair = both.run_lanes(&device, &[busy(0), busy(1)])?;
                let label = format!("{scaling:?} {profile:?} position {position}");
                let error = deviation(&pair[0].1, &float);
                assert!(error <= TOLERANCE, "{label}: {error}");
                for pool in [&mut rung, &mut lone] {
                    let actual = pool.run_lanes(&device, &[busy(0)])?;
                    let error = deviation(&actual[0].1, &float);
                    assert!(error <= TOLERANCE, "{label}: {error}");
                }
            }
        }
    }
    Ok(())
}
