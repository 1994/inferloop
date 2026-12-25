//! Model bindings for the CUDA-resident token graph.
use super::Model;
use infer_backend_cuda::diagnostics::GraphProfileScope;
use infer_backend_cuda::loading::load_kv_scales;
use infer_backend_cuda::resident::{
    ActivationDtype, DeviceProgram, FusionWeights, NarrowElement, ProgramWeights, PromptBoundary,
    PromptScratchRegistry,
};
use infer_backend_cuda::strategy::default_tiling;
use infer_backend_cuda::tuning::projection_key;
use infer_backend_cuda::tuning::resident_gemm::ResidentTuningSession;
use infer_backend_cuda::tuning::{TuningStore, table_path_from};
use infer_core::{Error, Result};
use infer_cuda_kernels::runtime::Allocation;
use infer_cuda_kernels::runtime::bf16;
use infer_ir::{DeviceTimingMode, TensorOp};
use infer_models::TensorDtype;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::env::var_os;
use std::sync::Arc;

pub type Embeddings = BTreeMap<infer_core::TensorId, Allocation<bf16>>;

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Bounded rotary dimensions, intentionally rounded F32 device frequencies"
)]
pub fn prepare(
    model: &mut Model,
    shared: Option<&Embeddings>,
    fusion: Option<FusionWeights>,
) -> Result<()> {
    let mut weights = ProgramWeights {
        kernels: model.device.kernels(),
        mrope: false,
        prompt_scratch: PromptScratchRegistry::default(),
        autotune: false,
        resident_tuning: Arc::new(ResidentTuningSession::with_store(TuningStore::at(
            table_path_from(var_os),
        ))),
        chunked_recurrent: false,
        batch_width: model.verify_width,
        prefill_width: model.prefill_width,
        narrow_prefill_width: 0,
        prompt_boundary: PromptBoundary::SplitsReplay,
        attention_profile: infer_backend_cuda::AttentionProfile::Canonical,
        recurrent_profile: infer_backend_cuda::RecurrentProfile::F32,
        activation_dtype: ActivationDtype::F32,
        kv_scales: BTreeMap::new(),
        kv_element: NarrowElement::default(),
        tiling: BTreeMap::new(),
        fusion,
        reencoded_fp4: BTreeSet::new(),
        fp8_inputs: BTreeSet::new(),
        input_scales: BTreeMap::new(),
        projections: model
            .projections
            .iter()
            .map(|(id, p)| (*id, p.clone()))
            .collect(),
        expert_banks: BTreeMap::new(),
        constants: BTreeMap::new(),
        embeddings: BTreeMap::new(),
        rope_frequencies: BTreeMap::new(),
        rope_axes: BTreeMap::new(),
        ple_staging: None,
        exact_lm_head: None,
        device_timing: DeviceTimingMode::Off,
        graph_profile: None,
        graph_scope: GraphProfileScope::Node,
    };
    if model.fp8_kv {
        weights.kv_scales = kv_scales(model)?;
    }
    for (id, projection) in &weights.projections {
        let (key, _, _) = projection_key(projection)?;
        let tiling = model.tuning.get(&key).copied().unwrap_or(default_tiling()?);
        weights.tiling.insert(*id, tiling);
    }
    for (id, data) in &model.constants {
        weights
            .constants
            .insert(*id, model.device.runtime().upload(data.clone())?);
    }
    prepare_embeddings(model, shared, &mut weights)?;
    for node in &model.package.graph.nodes {
        if let TensorOp::Rope {
            rotary_dim, theta, ..
        } = node.op
        {
            let half = rotary_dim / 2;
            let frequencies = (0..half)
                .map(|i| theta.powf(-((2 * i) as f64) / rotary_dim as f64) as f32)
                .collect();
            weights
                .rope_frequencies
                .insert(node.id, model.device.runtime().upload(frequencies)?);
        }
    }
    let config = &model.package.imported.model;
    model.resident = Some(DeviceProgram::new(
        &model.device,
        &model.package.graph,
        &weights,
        model.capacity,
        config.hidden_size,
        config.vocab_size,
    )?);
    model.device_embeddings = weights.embeddings;
    model.state.clear();
    eprintln!(
        "prepared resident token graph: {} nodes, {} activation bytes",
        model.package.graph.nodes.len(),
        model
            .resident
            .as_ref()
            .map_or(0, |program| program.activation_bytes)
    );
    Ok(())
}

fn prepare_embeddings(
    model: &mut Model,
    shared: Option<&Embeddings>,
    weights: &mut ProgramWeights,
) -> Result<()> {
    for (id, source) in &model.embeddings {
        if let Some(embedding) = shared.and_then(|weights| weights.get(id)) {
            weights.embeddings.insert(*id, embedding.clone());
            continue;
        }
        if source.dtype != TensorDtype::BF16 {
            return Err(Error::unsupported("resident embedding requires BF16"));
        }
        if let Some(projection) = model.projections.get(id) {
            let super::ProjectionWeight::Dense(embedding) = projection else {
                return Err(Error::unsupported(
                    "tied embedding requires a dense projection",
                ));
            };
            weights
                .embeddings
                .insert(*id, embedding.allocation().clone());
            continue;
        }
        // Explicit bounded staging: this model's embedding is larger than 2 GiB.
        let bytes = model.package.read(source, 4 * 1024 * 1024 * 1024)?;
        let values = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| bf16::from_bits(u16::from_le_bytes(*v)))
            .collect();
        drop(bytes);
        weights
            .embeddings
            .insert(*id, model.device.runtime().upload(values)?);
    }
    Ok(())
}

fn kv_scales(model: &mut Model) -> Result<BTreeMap<infer_core::TensorId, [f32; 2]>> {
    load_kv_scales(&mut model.package)
}
