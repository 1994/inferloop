//! Actual graph-role recorders compared with original Dense MMA and an independent scalar dot.
use super::{fixture, id};
use crate::AttentionProfile;
use crate::device::asynchronous::block_on;
use crate::device::device_error;
use crate::diagnostics::GraphProfileScope;
use crate::kernel_source::kernels as tile_kernels;
use crate::kernel_source::runtime::Graph;
use crate::mlp::Matrix;
use crate::resident::arena::ActivationDtype;
use crate::resident::batch_projection;
use crate::resident::buffers::cutile;
use crate::resident::capture::error as capture_error;
use crate::resident::prefill_projection::DensePlan;
use crate::resident::{NarrowElement, nvfp4_gemm};
use crate::{
    device::CudaDevice,
    mlp::ProjectionWeight,
    resident::{
        ActivationArena, ProgramWeights, PromptScratchRegistry, prefill_gemm::gemm,
        prefill_projection,
    },
    tuning::{median, resident_gemm::ResidentTuningSession},
};
use cutile::{
    bench::{BenchOptions, do_bench_paired},
    error::tensor_error,
    half::bf16,
    prelude::*,
};
use infer_core::OpId;
use infer_ir::{
    DType as IrDType, DeviceTimingMode, TensorNode, TensorOp, TensorSpec, TensorStorage,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    time::Duration,
};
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
    input: Vec<f32>,
    original_weights: [Vec<bf16>; 2],
    shape: [usize; 3],
}

fn upload_fixture_input(
    device: &CudaDevice,
    arena: &ActivationArena,
    input: &[f32],
    dtype: ActivationDtype,
) -> TestResult {
    if dtype == ActivationDtype::Bf16 {
        let values: Vec<bf16> = input.iter().map(|value| bf16::from_f32(*value)).collect();
        let source = device.runtime().upload(values)?;
        device.runtime().enqueue(|transfers| {
            transfers.copy(arena.activation_bf16(id(1))?, source.bf16_buffer())
        })?;
    } else {
        let input_slot = arena.slot(id(1))?;
        device.copy_host_slice(&mut arena.output(input_slot)?, input)?;
    }
    Ok(())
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
            id: OpId::new(4)?,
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
    fn new(device: &CudaDevice, shape: [usize; 3]) -> TestResult<Self> {
        Self::new_with_dtype(device, shape, ActivationDtype::F32)
    }

    fn new_with_dtype(
        device: &CudaDevice,
        [lanes, rows, columns]: [usize; 3],
        dtype: ActivationDtype,
    ) -> TestResult<Self> {
        let graph = fixture_with_embedding(rows, columns)?;
        let arena = ActivationArena::new_batched_with_dtype(
            device,
            &graph,
            lanes,
            16 * 1024 * 1024,
            dtype,
        )?;
        let input = values(lanes * columns, 17);
        upload_fixture_input(device, &arena, &input, dtype)?;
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
            projections,
            input_scales: BTreeMap::new(),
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
            prompt_scratch: PromptScratchRegistry::default(),
            device_timing: DeviceTimingMode::Off,
            graph_profile: None,
            graph_scope: GraphProfileScope::Node,
        };
        Ok(Self {
            graph,
            weights,
            arena,
            input,
            original_weights,
            shape: [lanes, rows, columns],
        })
    }

    fn original(&self, device: &CudaDevice) -> TestResult<Graph> {
        Ok(device.tile().capture(|scope| {
            for index in [1, 2] {
                let node = &self.graph.nodes[index];
                let output_slot = self.arena.slot(node.outputs[0]).map_err(capture_error)?;
                let [lanes, rows, columns] = self.shape;
                let output = self.arena.output(output_slot).map_err(capture_error)?;
                let mut output = output.reshape(&[lanes, rows]).map_err(device_error)?;
                let input_slot = self.arena.slot(id(1)).map_err(capture_error)?;
                let input = self
                    .arena
                    .output(input_slot)
                    .map_err(capture_error)?
                    .reshape(&[lanes, columns])
                    .map_err(device_error)?;
                let ProjectionWeight::Dense(weight) = &self.weights.projections[&node.inputs[1]]
                else {
                    unreachable!()
                };
                let weight = weight.tensor().map_err(capture_error)?;
                cutile(scope)?.record(
                    gemm::dense((&mut output).partition([32, 64]), &input, &weight)
                        .generics(vec![columns.to_string()]),
                )?;
            }
            Ok(())
        })?)
    }

    fn candidate(&self, device: &CudaDevice) -> TestResult<Graph> {
        let plan = DensePlan::new(&self.graph, None);
        assert_eq!(plan.pair(1), Some(2));
        Ok(device.tile().capture(|scope| {
            let profile = device.profile().map_err(capture_error)?;
            if !prefill_projection::record_pair(
                scope,
                &self.graph.nodes[1],
                &self.graph.nodes[2],
                &self.arena,
                (&self.weights, profile),
            )? {
                for index in [1, 2] {
                    assert!(plan.narrow(index));
                    assert!(
                        prefill_projection::record_narrow(
                            scope,
                            &self.graph.nodes[index],
                            &self.arena,
                            (&self.weights, profile)
                        )?,
                        "selected graph control must use narrow recorder"
                    );
                }
            }
            Ok(())
        })?)
    }

    fn outputs(&self, device: &CudaDevice) -> TestResult<Vec<Vec<f32>>> {
        [3, 5]
            .into_iter()
            .map(|output| Ok(device.read_buffer(self.arena.activation(id(output))?)?))
            .collect()
    }

    fn scalar(&self, output: usize) -> Vec<f64> {
        let [lanes, rows, columns] = self.shape;
        (0..lanes * rows)
            .map(|index| {
                let lane = index / rows;
                let row = index % rows;
                (0..columns)
                    .map(|column| {
                        f64::from(bf16::from_f32(self.input[lane * columns + column]).to_f32())
                            * f64::from(
                                self.original_weights[output][row * columns + column].to_f32(),
                            )
                    })
                    .sum()
            })
            .collect()
    }
}

fn pair(
    device: &CudaDevice,
    baseline: &Graph,
    candidate: &Graph,
    options: &BenchOptions,
    reverse: bool,
) -> TestResult<(Vec<f32>, Vec<f32>)> {
    let launch = |graph: &Graph| {
        graph
            .launch()
            .sync_on(device.stream())
            .map_err(|error| tensor_error(&error.to_string()))
    };
    let (first, second) = if reverse {
        (candidate, baseline)
    } else {
        (baseline, candidate)
    };
    let (before, after) = do_bench_paired(
        device.stream(),
        options,
        |_| launch(first),
        |_| launch(second),
    )?;
    let result = (before.times_ms().to_vec(), after.times_ms().to_vec());
    Ok(if reverse {
        (result.1, result.0)
    } else {
        result
    })
}

fn performance(
    device: &CudaDevice,
    baseline: &Graph,
    candidate: &Graph,
    shape: [usize; 3],
) -> TestResult {
    if shape[1..] == [48, 5120] {
        println!(
            "{}",
            serde_json::json!({"kind":"existing_model_control","shape":shape})
        );
        return Ok(());
    }
    let mut options = BenchOptions {
        warmup: Duration::from_millis(50),
        rep: Duration::ZERO,
        min_reps: 3,
        max_reps: 3,
        clear_l2: true,
    };
    let (before, after) = pair(device, baseline, candidate, &options, false)?;
    println!(
        "{}",
        serde_json::json!({"kind":"gdn_geometry_canary","shape":shape,"baseline_ms":before,"candidate_ms":after})
    );
    if median(&after) > median(&before) * 1.10 {
        return Err("GDN geometry gross performance regression".into());
    }
    options.rep = Duration::from_millis(100);
    options.min_reps = 10;
    options.max_reps = 30;
    for reverse in [false, true] {
        for cold in [true, false] {
            options.clear_l2 = cold;
            let (before, after) = pair(device, baseline, candidate, &options, reverse)?;
            println!(
                "{}",
                serde_json::json!({"kind":"gdn_geometry_timing","shape":shape,"reverse":reverse,"cold":cold,"baseline_ms":before,"candidate_ms":after})
            );
            if median(&after) > median(&before) * 1.02 {
                return Err("GDN geometry paired median regression exceeds two percent".into());
            }
        }
    }
    Ok(())
}

fn case(device: &CudaDevice, shape: [usize; 3]) -> TestResult {
    let fixture = Fixture::new(device, shape)?;
    let original = fixture.original(device)?;
    let before_captures = prefill_projection::narrow_dense_captures();
    let candidate = fixture.candidate(device)?;
    let narrow = prefill_projection::narrow_dense_captures() - before_captures;
    if shape[0] == 64 && shape[1] <= 64 {
        assert!(narrow > 0);
    } else {
        assert_eq!(narrow, 0);
    }
    original.launch().sync_on(device.stream())?;
    let expected = fixture.outputs(device)?;
    candidate.launch().sync_on(device.stream())?;
    let actual = fixture.outputs(device)?;
    for (output, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        let scalar = fixture.scalar(output);
        assert_eq!(actual.len(), scalar.len());
        for ((&actual, &expected), reference) in actual.iter().zip(expected).zip(scalar) {
            assert!(actual.is_finite() && expected.is_finite() && reference.is_finite());
            assert_eq!(actual.to_bits(), expected.to_bits(), "shape {shape:?}");
            assert!((f64::from(actual) - reference).abs() <= 1e-5 * reference.abs().max(1.0));
        }
    }
    assert_eq!(
        device.read_buffer::<f32>(fixture.arena.activation(id(1))?)?,
        fixture.input
    );
    println!(
        "{}",
        serde_json::json!({"kind":"gdn_geometry_numerical","shape":shape,"narrow_captures":narrow,"full_bits_equal":true,"scalar_reference_passed":true})
    );
    performance(device, &original, &candidate, shape)
}

#[test]
#[ignore = "cuda-bench: CUDA release; actual graph-role capture, full Dense/scalar comparison, bounded operator timing"]
fn graph_derived_gdn_recorders_match_reference_and_performance() -> TestResult {
    if cfg!(debug_assertions) {
        return Err("release required".into());
    }
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for shape in [
        [32, 16, 96],
        [64, 16, 96],
        [64, 48, 5120],
        [128, 48, 5120],
        [64, 13, 127],
        [128, 128, 192],
        [64, 128, 96],
    ] {
        case(&device, shape)?;
    }
    Ok(())
}

#[test]
#[ignore = "cuda-bench: CUDA release; BF16 dense slot projection capture/replay"]
fn bf16_dense_slot_projection_matches_reference() -> TestResult {
    let device = CudaDevice::new(0)?;
    let fixture = Fixture::new_with_dtype(&device, [3, 5, 32], ActivationDtype::Bf16)?;
    let mut nvfp4 = nvfp4_gemm::Workspace::new(&device, &fixture.graph, &fixture.weights, &[])?;
    let graph = device.tile().capture(|scope| {
        batch_projection::record_slots(
            scope,
            &fixture.graph.nodes[1],
            &fixture.arena,
            &fixture.weights,
            &mut nvfp4,
            None,
        )?;
        batch_projection::record_slots(
            scope,
            &fixture.graph.nodes[2],
            &fixture.arena,
            &fixture.weights,
            &mut nvfp4,
            None,
        )
    })?;
    block_on(device.tile().run(graph.launch()))?;
    let [lanes, rows, columns] = fixture.shape;
    let input: Vec<bf16> = device.read_buffer(fixture.arena.activation_bf16(id(1))?)?;
    for (output, weight) in [(3usize, 0usize), (5usize, 1usize)] {
        let got: Vec<bf16> =
            device.read_buffer(fixture.arena.activation_bf16(id(output as u64))?)?;
        for lane in 0..lanes {
            for row in 0..rows {
                let mut want = 0.0f32;
                for column in 0..columns {
                    want = input[lane * columns + column].to_f32().mul_add(
                        fixture.original_weights[weight][row * columns + column].to_f32(),
                        want,
                    );
                }
                let actual = got[lane * rows + row].to_f32();
                assert!(
                    (actual - want).abs() <= 0.05,
                    "bf16 slot projection lane {lane} row {row}: {actual} vs {want}"
                );
            }
        }
    }
    Ok(())
}
