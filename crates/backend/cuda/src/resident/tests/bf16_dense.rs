//! BF16 dense projection capture/replay fixture.
use super::batch::{fixture, id};
use crate::AttentionProfile;
use crate::buffers::buffer;
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::CudaDevice;
use crate::device::asynchronous::block_on;
use crate::device::cublaslt::Support;
use crate::diagnostics::GraphProfileScope;
use crate::kernel_source::kernels as tile_kernels;
use crate::kernel_source::runtime::bf16;
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::mlp::{Matrix, ProjectionWeight};
use crate::resident::attention_decode;
use crate::resident::batch_projection;
use crate::resident::capture::{Capture, CaptureMode};
use crate::resident::narrow_kv::NarrowCaches;
use crate::resident::pool_vendor::pool_vendor_extents;
use crate::resident::readout::activations::{readout_graph, take_readout};
use crate::resident::shaped::{Shaped, StateTensor};
use crate::resident::states::States;
use crate::resident::weights::activation::ActivationDtype;
use crate::resident::{ActivationArena, NarrowElement, ProgramWeights, PromptBoundary, nvfp4_gemm};
use crate::tuning::resident_gemm::ResidentTuningSession;
use infer_cuda_kernels::contract::MAX_DENSE_SEGMENT_ROWS;
use infer_ir::{
    DType as IrDType, DeviceTimingMode, StateKind, TensorNode, TensorOp, TensorSpec, TensorStorage,
};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::sync::Arc;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn values(count: usize, salt: usize) -> Vec<f32> {
    (0..count)
        .map(|i| f32::from(u16::try_from((i * salt + 7) % 103).unwrap()) / 103.0 - 0.5)
        .collect()
}

struct Fixture {
    graph: infer_ir::DataflowGraph,
    weights: ProgramWeights,
    arena: ActivationArena,
    original_weights: [Vec<bf16>; 2],
    shape: [usize; 3],
}

fn fixture_with_embedding(rows: usize, columns: usize) -> TestResult<infer_ir::DataflowGraph> {
    let mut graph = fixture(rows, columns);
    graph
        .tensors
        .iter_mut()
        .find(|s| s.id == id(6))
        .unwrap()
        .storage = TensorStorage::Weight {
        slot: "unused-qkv".into(),
    };
    graph.tensors.push(TensorSpec {
        id: id(11),
        shape: vec![1, columns],
        dtype: IrDType::F32,
        storage: TensorStorage::Weight {
            slot: "embedding".into(),
        },
    });
    graph.nodes.insert(
        0,
        TensorNode {
            id: infer_core::OpId::new(4)?,
            layer: Some(3),
            op: TensorOp::Embedding,
            inputs: vec![id(11)],
            outputs: vec![id(1)],
            states: Vec::new(),
        },
    );
    graph.hidden = Some(id(3));
    graph.logits = Some(id(5));
    Ok(graph)
}

impl Fixture {
    fn new(device: &CudaDevice, [lanes, rows, columns]: [usize; 3]) -> TestResult<Self> {
        let graph = fixture_with_embedding(rows, columns)?;
        let arena = ActivationArena::new_batched_with_dtype(
            device,
            &graph,
            lanes,
            16 * 1024 * 1024,
            ActivationDtype::Bf16,
        )?;
        let input = values(lanes * columns, 17);
        let source = device.runtime().upload(
            input
                .iter()
                .map(|value| bf16::from_f32(*value))
                .collect::<Vec<_>>(),
        )?;
        device.runtime().enqueue(|transfers| {
            transfers.copy(arena.activation_bf16(id(1))?, source.bf16_buffer())
        })?;
        let original_weights = [7, 13].map(|salt| {
            values(rows * columns, salt)
                .into_iter()
                .map(bf16::from_f32)
                .collect::<Vec<_>>()
        });
        let projections = BTreeMap::from([
            (
                id(2),
                ProjectionWeight::Dense(Matrix::upload(
                    device,
                    original_weights[0].clone(),
                    &[rows, columns],
                )?),
            ),
            (
                id(4),
                ProjectionWeight::Dense(Matrix::upload(
                    device,
                    original_weights[1].clone(),
                    &[rows, columns],
                )?),
            ),
        ]);
        let weights = ProgramWeights {
            kernels: Arc::new(tile_kernels(0)),
            autotune: false,
            resident_tuning: Arc::new(ResidentTuningSession::with_machine_table()),
            batch_width: 3,
            prefill_width: lanes,
            narrow_prefill_width: 0,
            kv_scales: BTreeMap::new(),
            kv_element: NarrowElement::default(),
            tiling: BTreeMap::new(),
            fusion: None,
            attention_profile: AttentionProfile::Canonical,
            recurrent_profile: crate::RecurrentProfile::F32,
            prompt_boundary: PromptBoundary::SplitsReplay,
            activation_dtype: ActivationDtype::F32,
            projections,
            test_formats: BTreeMap::new(),
            input_scales: BTreeMap::new(),
            reencoded_fp4: BTreeSet::new(),
            fp8_inputs: BTreeSet::new(),
            chunked_recurrent: false,
            expert_banks: BTreeMap::new(),
            constants: BTreeMap::new(),
            embeddings: BTreeMap::new(),
            rope_axes: BTreeMap::new(),
            rope_frequencies: BTreeMap::new(),
            ple_staging: None,
            exact_lm_head: None,
            mrope: false,
            device_timing: DeviceTimingMode::Off,
            graph_profile: None,
            graph_scope: GraphProfileScope::Node,
        };
        Ok(Self {
            graph,
            weights,
            arena,
            original_weights,
            shape: [lanes, rows, columns],
        })
    }
}

#[test]
#[ignore = "cuda-device: BF16 dense slot projection capture/replay"]
fn bf16_dense_slot_projection_matches_reference() -> TestResult {
    let device = CudaDevice::new(0)?;
    let fixture = Fixture::new(&device, [3, 5, 32])?;
    let mut nvfp4 = nvfp4_gemm::Workspace::new(&device, &fixture.graph, &fixture.weights, &[])?;
    let graph = device.tile().capture(|scope| {
        batch_projection::record_slots(
            scope,
            &fixture.graph.nodes[1],
            &fixture.arena,
            &fixture.weights,
            (&mut nvfp4, None),
            None,
        )?;
        batch_projection::record_slots(
            scope,
            &fixture.graph.nodes[2],
            &fixture.arena,
            &fixture.weights,
            (&mut nvfp4, None),
            None,
        )
    })?;
    block_on(device.tile().run(graph.launch()))?;
    let [lanes, rows, columns] = fixture.shape;
    let input: Vec<bf16> = device.read_buffer(fixture.arena.activation_bf16(id(1))?)?;
    for (output, weight) in [(3usize, 0usize), (5usize, 1usize)] {
        let got: Vec<f32> = if output == 5 {
            device.read_buffer(fixture.arena.activation(id(5))?)?
        } else {
            device
                .read_buffer::<bf16>(fixture.arena.activation_bf16(id(output as u64))?)?
                .into_iter()
                .map(bf16::to_f32)
                .collect()
        };
        for lane in 0..lanes {
            for row in 0..rows {
                let mut want = 0.0f32;
                for column in 0..columns {
                    want = input[lane * columns + column].to_f32().mul_add(
                        fixture.original_weights[weight][row * columns + column].to_f32(),
                        want,
                    );
                }
                let actual = got[lane * rows + row];
                assert!(
                    (actual - want).abs() <= 0.05,
                    "bf16 slot projection lane {lane} row {row}: {actual} vs {want}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: BF16 pooled verify vendor projection"]
fn bf16_pool_vendor_projection_matches_reference() -> TestResult {
    let device = CudaDevice::new(0)?;
    let [lanes, rows, columns] = [48, 64, 2048];
    let mut fixture = Fixture::new(&device, [lanes, rows, columns])?;
    fixture.weights.activation_dtype = ActivationDtype::Bf16;
    let (hidden, head) = (1, 2);
    let extents = |node: usize, lanes| {
        let projection = fixture
            .weights
            .projection(&fixture.graph, &fixture.graph.nodes[node])?;
        pool_vendor_extents(&fixture.weights, &projection, lanes)
    };
    assert_eq!(extents(hidden, lanes), Some((lanes, rows, columns)));
    assert!(extents(head, lanes).is_some(), "a BF16 head is delegated");
    assert_eq!(extents(hidden, MAX_DENSE_SEGMENT_ROWS), None);
    let dense = fixture.weights.projections[&id(2)]
        .dense()
        .ok_or("dense hidden projection")?;
    let mut vendor = Support::new(&device);
    vendor.warm_bf16(lanes, dense, rows, columns)?;
    let mut nvfp4 = nvfp4_gemm::Workspace::new(&device, &fixture.graph, &fixture.weights, &[])?;
    let graph = device.tile().capture(|scope| {
        batch_projection::record_slots(
            scope,
            &fixture.graph.nodes[hidden],
            &fixture.arena,
            &fixture.weights,
            (&mut nvfp4, Some(&mut vendor)),
            None,
        )
    })?;
    block_on(device.tile().run(graph.launch()))?;
    let input: Vec<bf16> = device.read_buffer(fixture.arena.activation_bf16(id(1))?)?;
    let got: Vec<bf16> = device.read_buffer(fixture.arena.activation_bf16(id(3))?)?;
    for lane in 0..lanes {
        for row in 0..rows {
            let want: f64 = (0..columns)
                .map(|column| {
                    f64::from(input[lane * columns + column].to_f32())
                        * f64::from(fixture.original_weights[0][row * columns + column].to_f32())
                })
                .sum();
            let actual = f64::from(got[lane * rows + row].to_f32());
            // One BF16 rounding of the output dominates the error.
            assert!(
                (actual - want).abs() <= 1e-2 * want.abs().max(1.0),
                "vendor verify projection lane {lane} row {row}: {actual} vs {want}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: BF16 dense Capture::record_program"]
fn bf16_dense_record_program_matches_reference() -> TestResult {
    let device = CudaDevice::new(0)?;
    let mut fixture = Fixture::new(&device, [1, 5, 32])?;
    let mut graph = fixture.graph.clone();
    graph.nodes.remove(0);
    graph.nodes.truncate(2);
    graph.input = Some(id(1));
    let mut nvfp4 = nvfp4_gemm::Workspace::new(&device, &graph, &fixture.weights, &[])?;
    let mut attention = attention_decode::Workspace::new(&device, &graph, 32)?;
    let mut states = BTreeMap::new();
    let mut fp8_states = BTreeMap::new();
    let metadata = device.runtime().zeros::<i32>(4)?;
    let table = device.runtime().zeros::<i32>(1)?;
    let external = device.runtime().zeros::<f32>(32)?;
    let mut fusion = None;
    let captured = device.tile().capture(|scope| {
        let mut capture = Capture {
            scope,
            device: &device,
            arena: &mut fixture.arena,
            weights: &fixture.weights,
            nvfp4: &mut nvfp4,
            attention: &mut attention,
            states: &mut states,
            fp8_states: &mut fp8_states,
            metadata: buffer(&metadata)?,
            table: buffer(&table)?,
            external: buffer(&external)?,
            capacity: 32,
            fusion: &mut fusion,
            mode: CaptureMode::Flat,
        };
        capture.record_program(&graph, false, None)
    })?;
    block_on(device.tile().run(captured.launch()))?;
    let [lanes, rows, columns] = fixture.shape;
    let input: Vec<bf16> = device.read_buffer(fixture.arena.activation_bf16(id(1))?)?;
    for (output, weight) in [(3usize, 0usize), (5usize, 1usize)] {
        let got: Vec<f32> = if output == 5 {
            device.read_buffer(fixture.arena.activation(id(5))?)?
        } else {
            device
                .read_buffer::<bf16>(fixture.arena.activation_bf16(id(output as u64))?)?
                .into_iter()
                .map(bf16::to_f32)
                .collect()
        };
        for lane in 0..lanes {
            for row in 0..rows {
                let mut want = 0.0f32;
                for column in 0..columns {
                    want = input[lane * columns + column].to_f32().mul_add(
                        fixture.original_weights[weight][row * columns + column].to_f32(),
                        want,
                    );
                }
                let actual = got[lane * rows + row];
                assert!(
                    (actual - want).abs() <= 0.05,
                    "bf16 record_program lane {lane} row {row}: {actual} vs {want}"
                );
            }
        }
    }
    Ok(())
}

const HEADS: usize = 4;
const KV_HEADS: usize = 4;
const DIM: usize = 64;
const CAPACITY: usize = 128;

fn attention_fixture_graph() -> TestResult<infer_ir::DataflowGraph> {
    let mut graph = infer_ir::DataflowGraph::default();
    for (index, shape, storage) in [
        (1u64, vec![HEADS * DIM], TensorStorage::Activation),
        (2, vec![KV_HEADS * DIM], TensorStorage::Activation),
        (3, vec![KV_HEADS * DIM], TensorStorage::Activation),
        (4, vec![HEADS * DIM], TensorStorage::Activation),
        (
            5,
            vec![KV_HEADS, CAPACITY, DIM],
            TensorStorage::State {
                layer: 0,
                kind: StateKind::AttentionKv,
            },
        ),
    ] {
        graph.tensors.push(TensorSpec {
            id: infer_core::TensorId::new(index)?,
            shape,
            dtype: IrDType::F32,
            storage,
        });
    }
    for (index, output) in [(2u64, 2u64), (3, 3)] {
        graph.nodes.push(TensorNode {
            id: infer_core::OpId::new(index)?,
            layer: None,
            op: TensorOp::Add,
            inputs: vec![infer_core::TensorId::new(1)?, infer_core::TensorId::new(1)?],
            outputs: vec![infer_core::TensorId::new(output)?],
            states: Vec::new(),
        });
    }
    graph.nodes.push(TensorNode {
        id: infer_core::OpId::new(1)?,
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
        inputs: vec![
            infer_core::TensorId::new(1)?,
            infer_core::TensorId::new(2)?,
            infer_core::TensorId::new(3)?,
        ],
        outputs: vec![infer_core::TensorId::new(4)?],
        states: vec![infer_core::TensorId::new(5)?],
    });
    graph.hidden = Some(infer_core::TensorId::new(4)?);
    graph.input = Some(infer_core::TensorId::new(1)?);
    Ok(graph)
}

fn check_two_token_attention(query1: &[bf16], query2: &[bf16], output: &[bf16]) {
    let query1: Vec<f32> = query1.iter().map(|value| value.to_f32()).collect();
    let query2: Vec<f32> = query2.iter().map(|value| value.to_f32()).collect();
    let to_value = |values: &[f32]| -> Vec<f32> {
        values
            .iter()
            .map(|value| bf16::from_f32(*value * 2.0).to_f32())
            .collect()
    };
    let (value1, value2) = (to_value(&query1), to_value(&query2));
    let dot = |head: usize, query: &[f32], value: &[f32]| -> f32 {
        let base = head * DIM;
        let mut sum = 0.0f32;
        for index in base..base + DIM {
            sum = query[index].mul_add(value[index], sum);
        }
        sum * 0.125
    };
    for head in 0..HEADS {
        let base = head * DIM;
        let (score1, score2) = (dot(head, &query2, &value1), dot(head, &query2, &value2));
        let maximum = score1.max(score2);
        let (weight1, weight2) = ((score1 - maximum).exp(), (score2 - maximum).exp());
        let total = weight1 + weight2;
        let (p1, p2) = (weight1 / total, weight2 / total);
        for index in base..base + DIM {
            let want = p2.mul_add(value2[index], p1 * value1[index]);
            let actual = output[index].to_f32();
            assert!(
                (actual - want).abs() <= 0.05,
                "two-token attention head {head} index {index}: {actual} vs {want}"
            );
        }
    }
}

struct AttentionSetup {
    weights: ProgramWeights,
    graph: infer_ir::DataflowGraph,
    arena: ActivationArena,
    states: States,
    fp8_states: NarrowCaches,
    metadata: Allocation<i32>,
    table: Allocation<i32>,
    external: Allocation<f32>,
    nvfp4: nvfp4_gemm::Workspace,
    attention: attention_decode::Workspace,
}

fn attention_setup(device: &CudaDevice, prefill: bool) -> TestResult<AttentionSetup> {
    let Fixture { weights, .. } = Fixture::new(device, [1, 5, 32])?;
    let graph = attention_fixture_graph()?;
    let arena = if prefill {
        ActivationArena::new_prompt_with_dtype(device, &graph, 1, 1 << 22, ActivationDtype::Bf16)?
    } else {
        ActivationArena::new_with_dtype(device, &graph, 1 << 22, ActivationDtype::Bf16)?
    };
    let query_host: Vec<bf16> = values(HEADS * DIM, 3)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let query = device.runtime().upload(query_host)?;
    device.runtime().enqueue(|transfers| {
        transfers.copy(
            arena.activation_bf16(infer_core::TensorId::new(1)?)?,
            query.bf16_buffer(),
        )
    })?;
    let state_id = infer_core::TensorId::new(5)?;
    let states = BTreeMap::from([(
        state_id,
        vec![
            StateTensor::F32(Shaped::zeros(device, vec![KV_HEADS, CAPACITY, DIM])?),
            StateTensor::F32(Shaped::zeros(device, vec![KV_HEADS, CAPACITY, DIM])?),
        ],
    )]);
    if let Some(tensors) = states.get(&state_id) {
        for (index, tensor) in tensors.iter().enumerate() {
            let data = values(tensor.len(), 5 + index);
            let source = device.runtime().upload(data)?;
            device.copy_d2d_at(tensor.f32()?.memory(), &source, 0, 0, tensor.len())?;
        }
    }
    let nvfp4 = nvfp4_gemm::Workspace::new(device, &graph, &weights, &[])?;
    let attention = attention_decode::Workspace::new(device, &graph, CAPACITY)?;
    Ok(AttentionSetup {
        weights,
        graph,
        arena,
        states,
        fp8_states: BTreeMap::new(),
        metadata: device.runtime().upload(vec![0i32, 1, 0, 0])?,
        table: device.runtime().zeros::<i32>(CAPACITY / KV_BLOCK_TOKENS)?,
        external: device.runtime().zeros::<f32>(HEADS * DIM)?,
        nvfp4,
        attention,
    })
}

impl AttentionSetup {
    fn capture(&mut self, device: &CudaDevice, mode: CaptureMode) -> TestResult<Graph> {
        let mut fusion = None;
        let Self {
            weights,
            graph,
            arena,
            states,
            fp8_states,
            metadata,
            table,
            external,
            nvfp4,
            attention,
        } = self;
        Ok(device.tile().capture(|scope| {
            let mut capture = Capture {
                scope,
                device,
                arena,
                weights,
                nvfp4,
                attention,
                states,
                fp8_states,
                metadata: buffer(&*metadata)?,
                table: buffer(&*table)?,
                external: buffer(&*external)?,
                capacity: CAPACITY,
                fusion: &mut fusion,
                mode,
            };
            capture.record_program(graph, false, None)
        })?)
    }
}

#[test]
#[ignore = "cuda-device: BF16 dense attention capture"]
fn bf16_dense_attention_capture_replays() -> TestResult {
    let device = CudaDevice::new(0)?;
    let mut setup = attention_setup(&device, false)?;
    let query_host: Vec<bf16> = values(HEADS * DIM, 3)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let captured = setup.capture(&device, CaptureMode::Flat)?;
    block_on(device.tile().run(captured.launch()))?;
    let output: Vec<bf16> =
        device.read_buffer(setup.arena.activation_bf16(infer_core::TensorId::new(4)?)?)?;
    let expected: Vec<bf16> =
        device.read_buffer(setup.arena.activation_bf16(infer_core::TensorId::new(3)?)?)?;
    assert_eq!(output.len(), HEADS * DIM);
    assert!(output.iter().all(|value| value.to_f32().is_finite()));
    assert!(output.iter().any(|value| value.to_f32() != 0.0));
    for (actual, want) in output.iter().zip(&expected) {
        assert!(
            (actual.to_f32() - want.to_f32()).abs() <= 0.02,
            "bf16 attention output: {} vs {}",
            actual.to_f32(),
            want.to_f32()
        );
    }
    let query2: Vec<bf16> = values(HEADS * DIM, 7)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let query2_device = device.runtime().upload(query2.clone())?;
    device.runtime().enqueue(|transfers| {
        transfers.copy(
            setup.arena.activation_bf16(infer_core::TensorId::new(1)?)?,
            query2_device.bf16_buffer(),
        )
    })?;
    let metadata2 = device.runtime().upload(vec![0i32, 1, 1, 0])?;
    device.copy_d2d_at(&setup.metadata, &metadata2, 0, 0, 4)?;
    block_on(device.tile().run(captured.launch()))?;
    let output2: Vec<bf16> =
        device.read_buffer(setup.arena.activation_bf16(infer_core::TensorId::new(4)?)?)?;
    check_two_token_attention(&query_host, &query2, &output2);
    Ok(())
}

#[test]
#[ignore = "cuda-device: BF16 dense attention prefill capture"]
fn bf16_dense_attention_prefill_capture_replays() -> TestResult {
    let device = CudaDevice::new(0)?;
    let mut setup = attention_setup(&device, true)?;
    let captured = setup.capture(&device, CaptureMode::Prefill)?;
    block_on(device.tile().run(captured.launch()))?;
    let output: Vec<bf16> =
        device.read_buffer(setup.arena.activation_bf16(infer_core::TensorId::new(4)?)?)?;
    let expected: Vec<bf16> =
        device.read_buffer(setup.arena.activation_bf16(infer_core::TensorId::new(3)?)?)?;
    assert_eq!(output.len(), HEADS * DIM);
    for (actual, want) in output.iter().zip(&expected) {
        assert!(
            (actual.to_f32() - want.to_f32()).abs() <= 0.02,
            "bf16 prefill attention output: {} vs {}",
            actual.to_f32(),
            want.to_f32()
        );
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: BF16 readout widen tail graph"]
fn bf16_dense_readout_widen_graph_matches_reference() -> TestResult {
    let device = CudaDevice::new(0)?;
    let fixture = Fixture::new(&device, [1, 5, 32])?;
    let hidden = id(1);
    let mut entries = Vec::new();
    let out = take_readout(&device, &fixture.arena, Some(hidden), &mut entries)?;
    assert_eq!(entries.len(), 1);
    let refs = [(&fixture.arena, hidden, &out)];
    let graph = readout_graph(&device, &fixture.weights, &refs)?.expect("widen graph");
    block_on(device.tile().run(graph.launch()))?;
    let got: Vec<f32> = device.read_buffer(out.buffer())?;
    let want = values(fixture.shape[2], 17);
    assert_eq!(got.len(), want.len());
    for (actual, value) in got.iter().zip(want) {
        assert_eq!(*actual, bf16::from_f32(value).to_f32());
    }
    Ok(())
}

fn check_bf16_norm_reference(host: &[bf16], got: &[bf16]) {
    let dimension = f32::from(u16::try_from(host.len()).expect("norm dimension"));
    let mean = host
        .iter()
        .map(|value| value.to_f32() * value.to_f32())
        .sum::<f32>()
        / dimension;
    let inverse = (mean + 1e-6).sqrt().recip();
    for (actual, value) in got.iter().zip(host) {
        let want = value.to_f32() * inverse;
        assert!(
            (actual.to_f32() - want).abs() <= 0.05,
            "bf16 norm: {} vs {}",
            actual.to_f32(),
            want
        );
    }
}

#[test]
#[ignore = "cuda-device: BF16 dense norm capture"]
fn bf16_dense_norm_capture_matches_reference() -> TestResult {
    const DIM: usize = 64;
    let device = CudaDevice::new(0)?;
    let mut fixture = Fixture::new(&device, [1, 5, 32])?;
    let input = infer_core::TensorId::new(1)?;
    let weight = infer_core::TensorId::new(2)?;
    let output = infer_core::TensorId::new(3)?;
    fixture
        .weights
        .constants
        .insert(weight, device.runtime().upload(vec![1.0f32; DIM])?);
    let graph = infer_ir::DataflowGraph {
        tensors: vec![
            TensorSpec {
                id: input,
                shape: vec![DIM],
                dtype: IrDType::F32,
                storage: TensorStorage::Activation,
            },
            TensorSpec {
                id: weight,
                shape: vec![DIM],
                dtype: IrDType::F32,
                storage: TensorStorage::Weight {
                    slot: "norm".into(),
                },
            },
            TensorSpec {
                id: output,
                shape: vec![DIM],
                dtype: IrDType::F32,
                storage: TensorStorage::Activation,
            },
        ],
        nodes: vec![TensorNode {
            id: infer_core::OpId::new(1)?,
            layer: None,
            op: TensorOp::Norm {
                head_dim: DIM,
                epsilon: 1e-6,
                offset: 0.0,
            },
            inputs: vec![input, weight],
            outputs: vec![output],
            states: Vec::new(),
        }],
        hidden: Some(output),
        input: Some(input),
        ..Default::default()
    };
    let mut arena =
        ActivationArena::new_with_dtype(&device, &graph, 1 << 20, ActivationDtype::Bf16)?;
    let host: Vec<bf16> = values(DIM, 9).into_iter().map(bf16::from_f32).collect();
    let source = device.runtime().upload(host.clone())?;
    device
        .runtime()
        .enqueue(|transfers| transfers.copy(arena.activation_bf16(input)?, source.bf16_buffer()))?;
    let metadata = device.runtime().upload(vec![0i32, 1, 0, 0])?;
    let table = device.runtime().zeros::<i32>(1)?;
    let external = device.runtime().zeros::<f32>(DIM)?;
    let mut states = BTreeMap::new();
    let mut fp8_states = BTreeMap::new();
    let mut nvfp4 = nvfp4_gemm::Workspace::new(&device, &graph, &fixture.weights, &[])?;
    let mut attention = attention_decode::Workspace::new(&device, &graph, 64)?;
    let mut fusion = None;
    let captured = device.tile().capture(|scope| {
        let mut capture = Capture {
            scope,
            device: &device,
            arena: &mut arena,
            weights: &fixture.weights,
            nvfp4: &mut nvfp4,
            attention: &mut attention,
            states: &mut states,
            fp8_states: &mut fp8_states,
            metadata: buffer(&metadata)?,
            table: buffer(&table)?,
            external: buffer(&external)?,
            capacity: 64,
            fusion: &mut fusion,
            mode: CaptureMode::Flat,
        };
        capture.record_program(&graph, false, None)
    })?;
    block_on(device.tile().run(captured.launch()))?;
    let got: Vec<bf16> = device.read_buffer(arena.activation_bf16(output)?)?;
    check_bf16_norm_reference(&host, &got);
    Ok(())
}

#[test]
#[ignore = "cuda-device: BF16 dense Rope capture"]
fn bf16_dense_rope_capture_replays() -> TestResult {
    const HEADS: usize = 2;
    const HEAD_DIM: usize = 16;
    const ROTARY_DIM: usize = 16;
    const HALF: usize = ROTARY_DIM / 2;
    const LEN: usize = HEADS * HEAD_DIM;
    let device = CudaDevice::new(0)?;
    let mut fixture = Fixture::new(&device, [1, 5, 32])?;
    let input = infer_core::TensorId::new(1)?;
    let output = infer_core::TensorId::new(2)?;
    let op = infer_core::OpId::new(1)?;
    fixture
        .weights
        .rope_frequencies
        .insert(op, device.runtime().upload(vec![1.0f32; HALF])?);
    let graph = infer_ir::DataflowGraph {
        tensors: vec![
            TensorSpec {
                id: input,
                shape: vec![LEN],
                dtype: IrDType::F32,
                storage: TensorStorage::Activation,
            },
            TensorSpec {
                id: output,
                shape: vec![LEN],
                dtype: IrDType::F32,
                storage: TensorStorage::Activation,
            },
        ],
        nodes: vec![TensorNode {
            id: op,
            layer: None,
            op: TensorOp::Rope {
                heads: HEADS,
                head_dim: HEAD_DIM,
                rotary_dim: ROTARY_DIM,
                theta: 10_000.0,
            },
            inputs: vec![input],
            outputs: vec![output],
            states: Vec::new(),
        }],
        hidden: Some(output),
        input: Some(input),
        ..Default::default()
    };
    let mut arena =
        ActivationArena::new_with_dtype(&device, &graph, 1 << 20, ActivationDtype::Bf16)?;
    let host: Vec<bf16> = values(LEN, 11).into_iter().map(bf16::from_f32).collect();
    let source = device.runtime().upload(host.clone())?;
    device
        .runtime()
        .enqueue(|transfers| transfers.copy(arena.activation_bf16(input)?, source.bf16_buffer()))?;
    let metadata = device.runtime().upload(vec![0i32, 1, 0, 0])?;
    let table = device.runtime().zeros::<i32>(1)?;
    let external = device.runtime().zeros::<f32>(LEN)?;
    let mut states = BTreeMap::new();
    let mut fp8_states = BTreeMap::new();
    let mut nvfp4 = nvfp4_gemm::Workspace::new(&device, &graph, &fixture.weights, &[])?;
    let mut attention = attention_decode::Workspace::new(&device, &graph, 64)?;
    let mut fusion = None;
    let captured = device.tile().capture(|scope| {
        let mut capture = Capture {
            scope,
            device: &device,
            arena: &mut arena,
            weights: &fixture.weights,
            nvfp4: &mut nvfp4,
            attention: &mut attention,
            states: &mut states,
            fp8_states: &mut fp8_states,
            metadata: buffer(&metadata)?,
            table: buffer(&table)?,
            external: buffer(&external)?,
            capacity: 64,
            fusion: &mut fusion,
            mode: CaptureMode::Flat,
        };
        capture.record_program(&graph, false, None)
    })?;
    block_on(device.tile().run(captured.launch()))?;
    let got: Vec<bf16> = device.read_buffer(arena.activation_bf16(output)?)?;
    assert_eq!(got, host);
    Ok(())
}

#[test]
#[ignore = "cuda-device: BF16 dense binary+unary capture"]
fn bf16_dense_binary_swiglu_capture_matches_reference() -> TestResult {
    const DIM: usize = 64;
    // input -> Add -> Silu -> Multiply (SwiGLU product)
    let device = CudaDevice::new(0)?;
    let fixture = Fixture::new(&device, [1, 5, 32])?;
    let input = infer_core::TensorId::new(1)?;
    let doubled = infer_core::TensorId::new(2)?;
    let output = infer_core::TensorId::new(3)?;
    let product = infer_core::TensorId::new(4)?;
    let graph = infer_ir::DataflowGraph {
        tensors: [input, doubled, output, product]
            .into_iter()
            .map(|id| TensorSpec {
                id,
                shape: vec![DIM],
                dtype: IrDType::F32,
                storage: TensorStorage::Activation,
            })
            .collect(),
        nodes: vec![
            TensorNode {
                id: infer_core::OpId::new(1)?,
                layer: None,
                op: TensorOp::Add,
                inputs: vec![input, input],
                outputs: vec![doubled],
                states: Vec::new(),
            },
            TensorNode {
                id: infer_core::OpId::new(2)?,
                layer: None,
                op: TensorOp::Silu,
                inputs: vec![doubled],
                outputs: vec![output],
                states: Vec::new(),
            },
            TensorNode {
                id: infer_core::OpId::new(3)?,
                layer: None,
                op: TensorOp::Multiply,
                inputs: vec![output, doubled],
                outputs: vec![product],
                states: Vec::new(),
            },
        ],
        hidden: Some(product),
        input: Some(input),
        ..Default::default()
    };
    let mut arena =
        ActivationArena::new_with_dtype(&device, &graph, 1 << 20, ActivationDtype::Bf16)?;
    let host: Vec<bf16> = values(DIM, 21).into_iter().map(bf16::from_f32).collect();
    let source = device.runtime().upload(host.clone())?;
    device
        .runtime()
        .enqueue(|transfers| transfers.copy(arena.activation_bf16(input)?, source.bf16_buffer()))?;
    let metadata = device.runtime().upload(vec![0i32, 1, 0, 0])?;
    let table = device.runtime().zeros::<i32>(1)?;
    let external = device.runtime().zeros::<f32>(DIM)?;
    let mut states = BTreeMap::new();
    let mut fp8_states = BTreeMap::new();
    let mut nvfp4 = nvfp4_gemm::Workspace::new(&device, &graph, &fixture.weights, &[])?;
    let mut attention = attention_decode::Workspace::new(&device, &graph, 64)?;
    let mut fusion = None;
    let captured = device.tile().capture(|scope| {
        let mut capture = Capture {
            scope,
            device: &device,
            arena: &mut arena,
            weights: &fixture.weights,
            nvfp4: &mut nvfp4,
            attention: &mut attention,
            states: &mut states,
            fp8_states: &mut fp8_states,
            metadata: buffer(&metadata)?,
            table: buffer(&table)?,
            external: buffer(&external)?,
            capacity: 64,
            fusion: &mut fusion,
            mode: CaptureMode::Flat,
        };
        capture.record_program(&graph, false, None)
    })?;
    block_on(device.tile().run(captured.launch()))?;
    let got: Vec<bf16> = device.read_buffer(arena.activation_bf16(product)?)?;
    for (actual, value) in got.iter().zip(&host) {
        let middle = bf16::from_f32(value.to_f32() * 2.0).to_f32();
        let silu = bf16::from_f32(middle / (1.0 + (-middle).exp())).to_f32();
        let want = bf16::from_f32(silu * middle).to_f32();
        assert!(
            (actual.to_f32() - want).abs() <= 0.02,
            "bf16 SwiGLU: {} vs {}",
            actual.to_f32(),
            want
        );
    }
    Ok(())
}
