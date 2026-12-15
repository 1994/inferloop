//! Engine CLI support.
use super::read_json;
use super::serving;
use crate::backend;
use crate::backend::SelectedBackend;
use infer_core::{Error, Result};
use infer_ir::PrecisionPlan;
use infer_models::gguf::gguf_requirements;
use infer_models::{READOUTS_FILE, TensorSet};
use infer_runtime::{Engine, RuntimeConfig};
use infer_workloads::ProjectionWorkloads;
use std::path::Path;

pub fn selected_engine(
    config: RuntimeConfig,
    model: Option<&Path>,
    package: Option<&Path>,
    memory_mib: u64,
    choice: backend::Selection,
) -> Result<Engine<SelectedBackend>> {
    configured_engine(Some(config), model, package, memory_mib, choice)
}

pub fn configured_engine(
    config: Option<RuntimeConfig>,
    model: Option<&Path>,
    package: Option<&Path>,
    memory_mib: u64,
    choice: backend::Selection,
) -> Result<Engine<SelectedBackend>> {
    let automatic = config.is_none();
    let mut config = config.unwrap_or_default();
    config.block_size = choice.block_size.unwrap_or(config.block_size);
    if let Some(tokens) = choice.max_num_batched_tokens {
        config.max_num_batched_tokens = tokens;
    }
    if let Some(tokens) = choice.max_model_len {
        config.max_model_len = Some(tokens);
    }
    if let Some(tokens) = choice.max_output_tokens {
        config.max_output_tokens = Some(tokens);
    }
    if let Some(sequences) = choice.max_num_seqs {
        config.max_num_seqs = sequences;
    }
    if let Some(name) = choice.served_model_name.clone() {
        config.served_model_name = Some(name);
    }
    // The refined selection is the only one the backend sees, and building it here consumes the
    // caller's value on every path instead of leaving it borrowed in host-only builds.
    let choice = backend::Selection {
        block_size: Some(config.block_size),
        ..choice
    };
    if let Some(package) = package {
        if package
            .extension()
            .is_some_and(|extension| extension == "gguf")
        {
            let required = gguf_requirements(package)?;
            backend::formats(choice.kind)?.require(required.checkpoint, &required.encodings)?;
        }
        let backend = config
            .cpu
            .placement
            .device
            .scope(|| backend::load(package, memory_mib, &choice))?;
        let ir = backend.model_ir().clone();
        let registry = backend.registry()?;
        if automatic {
            serving::derive_config(&mut config, &backend, &ir, &registry)?;
        }
        let mut engine = Engine::new(backend, ir, PrecisionPlan::f32(), &registry, config)?;
        if let Some(mut readouts) = TensorSet::open_optional(package, READOUTS_FILE)? {
            let weights = readouts.read_all_f32(
                ProjectionWorkloads::TENSOR_NAMES,
                ProjectionWorkloads::MAX_BYTES,
            )?;
            let model = engine.model();
            let provider = ProjectionWorkloads::new(weights, model.hidden_size, model.vocab_size)?;
            engine = engine.with_workloads(provider)?;
        }
        Ok(engine)
    } else {
        let _ = model;
        Err(Error::invalid("a device backend requires --package"))
    }
}
pub fn config(path: Option<&Path>) -> Result<RuntimeConfig> {
    path.map(read_json)
        .transpose()
        .map(Option::unwrap_or_default)
}
