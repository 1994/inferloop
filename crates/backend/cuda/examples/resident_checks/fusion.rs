use infer_backend_cuda::diagnostics::GraphProfileScope;
use infer_backend_cuda::mlp::Matrix;
use infer_backend_cuda::resident::{ActivationDtype, NarrowElement};
use infer_backend_cuda::strategy::default_tiling;
use infer_backend_cuda::tuning::resident_gemm::ResidentTuningSession;
use infer_backend_cuda::tuning::{TuningStore, table_path_from};
use infer_backend_cuda::{
    device::CudaDevice,
    mlp::ProjectionWeight,
    resident::{
        DeviceProgram, FusionWeights, ProgramWeights, PromptBoundary, PromptScratchRegistry,
    },
};
use infer_core::{Error, OpId, Result, TensorId};
use infer_cuda_kernels::runtime::bf16;
use infer_ir::{
    DType, DataflowGraph, DeviceTimingMode, TensorNode, TensorOp, TensorSpec, TensorStorage,
};
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::env::var_os;
use std::sync::Arc;

pub fn run(device: &CudaDevice) -> Result<()> {
    let d = 48;
    let id = TensorId::ONE;
    let hidden = TensorId::new(2)?;
    let logits = TensorId::new(3)?;
    let graph = DataflowGraph {
        tensors: vec![
            TensorSpec {
                id,
                shape: vec![2, d],
                dtype: DType::Bf16,
                storage: TensorStorage::Weight {
                    slot: "embedding".into(),
                },
            },
            TensorSpec {
                id: hidden,
                shape: vec![d],
                dtype: DType::F32,
                storage: TensorStorage::Activation,
            },
            TensorSpec {
                id: logits,
                shape: vec![d],
                dtype: DType::F32,
                storage: TensorStorage::Activation,
            },
        ],
        nodes: vec![
            TensorNode {
                id: OpId::ONE,
                layer: None,
                op: TensorOp::Embedding,
                inputs: vec![id],
                outputs: vec![hidden],
                states: vec![],
            },
            TensorNode {
                id: OpId::new(2)?,
                layer: None,
                op: TensorOp::Add,
                inputs: vec![hidden, hidden],
                outputs: vec![logits],
                states: vec![],
            },
        ],
        hidden: Some(hidden),
        logits: Some(logits),
        features: None,
        ..Default::default()
    };
    let weights = weights(device, d, id)?;
    let mut program = DeviceProgram::new(
        device,
        &graph,
        &weights,
        &PromptScratchRegistry::default(),
        16,
        d,
        2,
    )?;
    for position in 0usize..16 {
        let token = u32::from(!position.is_multiple_of(2));
        let embedded: f32 = if token == 0 { 0.25 } else { -0.5 };
        let previous: f32 = if position.is_multiple_of(3) {
            -0.1
        } else {
            0.3
        };
        let expected = (embedded / embedded.mul_add(embedded, 1e-6).sqrt()
            + previous / previous.mul_add(previous, 1e-6).sqrt())
            * 1.5;
        let (actual, _) =
            program.step(token, position, position, Some(&vec![previous; d]), true)?;
        if actual
            .iter()
            .any(|v| !v.is_finite() || (v - expected).abs() > 1e-4)
        {
            return Err(Error::invariant(format!(
                "MTP fusion mismatch: actual={}, expected={expected}",
                actual[0]
            )));
        }
    }
    println!("PASS MTP embedding + dual norm + FC: 16 varied token/hidden replays");
    Ok(())
}

fn weights(device: &CudaDevice, d: usize, id: TensorId) -> Result<ProgramWeights> {
    let embedding: Vec<_> = [0.25, -0.5]
        .into_iter()
        .flat_map(|v| vec![bf16::from_f32(v); d])
        .collect();
    Ok(ProgramWeights {
        kernels: device.kernels(),
        mrope: false,
        autotune: false,
        resident_tuning: Arc::new(ResidentTuningSession::with_store(TuningStore::at(
            table_path_from(var_os),
        ))),
        chunked_recurrent: false,
        batch_width: 0,
        prefill_width: 1,
        narrow_prefill_width: 0,
        prompt_boundary: PromptBoundary::SplitsReplay,
        attention_profile: infer_backend_cuda::AttentionProfile::Canonical,
        recurrent_profile: infer_backend_cuda::RecurrentProfile::F32,
        activation_dtype: ActivationDtype::F32,
        kv_scales: BTreeMap::new(),
        kv_element: NarrowElement::default(),
        tiling: BTreeMap::new(),
        fusion: Some(FusionWeights {
            projection: ProjectionWeight::Dense(Matrix::upload(
                device,
                vec![bf16::from_f32(0.03125); d * 2 * d],
                &[d, 2 * d],
            )?),
            // This synthetic check measures nothing, so it uses the hardware-independent tile.
            tiling: default_tiling()?,
            norms: device.runtime().upload(vec![0.0; 2 * d])?,
            epsilon: 1e-6,
            offset: 1.0,
        }),
        reencoded_fp4: BTreeSet::new(),
        fp8_inputs: BTreeSet::new(),
        input_scales: BTreeMap::new(),
        projections: BTreeMap::new(),
        expert_banks: BTreeMap::new(),
        constants: BTreeMap::new(),
        rope_frequencies: BTreeMap::new(),
        rope_axes: BTreeMap::new(),
        embeddings: BTreeMap::from([(id, device.runtime().upload(embedding)?)]),
        ple_staging: None,
        exact_lm_head: None,
        device_timing: DeviceTimingMode::Off,
        graph_profile: None,
        graph_scope: GraphProfileScope::Node,
    })
}
