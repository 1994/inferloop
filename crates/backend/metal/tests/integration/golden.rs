use infer_backend_metal::{MetalBackend, MetalConfig, MetalKernels};
use infer_core::*;
use infer_ir::*;
use infer_kernel_api::KernelRegistry;
use infer_model_providers::default_registry;
use infer_model_recipes::decoder::lower;
use infer_models::{ModelPackage, QuantizedPackage};
use infer_spi::{BackendProvider, StateReservation};
use std::collections::BTreeMap;
use std::env::temp_dir;
use std::error::Error;
use std::fs::{copy, create_dir_all, read, remove_dir_all, write};
use std::process::id as process_id;
use std::result::Result;
use std::sync::Arc;
use std::thread::sleep;
use std::{path::Path, path::PathBuf, time::Duration, time::Instant};

/// The references keep keys and values in F32.
fn reference_config() -> MetalConfig {
    MetalConfig {
        kv_cache: KvCacheEncoding::F32,
        ..MetalConfig::default()
    }
}

#[test]
fn actual_metal_gpu_matches_official_layer_hidden_logits_for_both_hybrid_configs() {
    if !MetalBackend::available() {
        eprintln!("No Metal device; GPU test skipped");
        return;
    }
    for name in ["qwen-hybrid-tiny", "qwen-hybrid-grouped"] {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../examples")
            .join(name);
        let golden: serde_json::Value =
            serde_json::from_slice(&read(root.join("golden.json")).unwrap()).unwrap();
        let mut package =
            ModelPackage::open_with(default_registry().unwrap(), &root, ModelId::new(1).unwrap())
                .unwrap();
        let mut backend = MetalBackend::from_package(&mut package, reference_config()).unwrap();
        backend.enable_layer_probes(1024 * 1024).unwrap();
        let model = backend.model().clone();
        let mut registry = KernelRegistry::default();
        registry.register(&MetalKernels).unwrap();
        let program = infer_compiler::compile(
            ProgramId::new(1).unwrap(),
            infer_compiler::lower(&model, lower(&model).unwrap(), PrecisionPlan::f32()).unwrap(),
            &registry,
            &backend.description().capabilities,
            1 << 20,
        )
        .unwrap();
        let state = StateId::new(1).unwrap();
        backend
            .reserve_state(state, StateReservation::new(32))
            .unwrap();
        for prefix in golden["prefixes"].as_array().unwrap() {
            check_prefix(&mut backend, &program, &model, state, prefix, name).unwrap();
        }

        assert_eq!(backend.inspect().tokens_executed, 6);
        assert!(
            backend.profile()["traceEvents"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e["dur"].as_f64().unwrap() > 0.0)
        );
        backend.release_state(state).unwrap();
        assert_eq!(backend.inspect().allocated_bytes, 0);
    }
}

/// Absolute and relative tolerance of the Qwen goldens, whose operators Metal runs in the
/// reference's order.
const EXACT: (f64, f64) = (2e-6, 2e-5);
/// The Inkling 2 golden: float32 Transformers modules against f32 kernels whose `tanh`, `exp`
/// and reductions round differently, as the CPU reference's own comparison allows.
const INKLING: (f64, f64) = (1e-4, 1e-3);

/// How one prefix is submitted and compared.
#[derive(Clone, Copy)]
struct Comparison {
    /// Absolute and relative tolerance.
    tolerance: (f64, f64),
    /// Tokens the step adds to the state: one when the state holds the rest of the prefix.
    new_tokens: usize,
}

fn check_prefix(
    backend: &mut MetalBackend,
    program: &ExecutionProgram,
    model: &ModelIr,
    state: StateId,
    prefix: &serde_json::Value,
    name: &str,
) -> Result<(), Box<dyn Error>> {
    let comparison = Comparison {
        tolerance: EXACT,
        new_tokens: 1,
    };
    check_prefix_within(backend, program, model, state, prefix, name, comparison)
}

fn check_prefix_within(
    backend: &mut MetalBackend,
    program: &ExecutionProgram,
    model: &ModelIr,
    state: StateId,
    prefix: &serde_json::Value,
    name: &str,
    comparison: Comparison,
) -> Result<(), Box<dyn Error>> {
    let (absolute, relative) = comparison.tolerance;
    let tokens: Vec<u32> = serde_json::from_value(prefix["tokens"].clone())?;
    let request = RequestId::new(1)?;
    let step = StepPlan {
        id: StepId::new(tokens.len() as u64)?,
        decision: DecisionId::new(1)?,
        program: program.id,
        role: ExecutionRole::Prefill,
        work: vec![PlannedWork {
            request,
            state,
            token_count: comparison.new_tokens,
            role: ExecutionRole::Prefill,
        }],
        cost: CostEstimate::default(),
        graph: None,
        quantum_overrun: false,
        stage: StageId::ONE,
    };
    let mut ticket = backend.submit(
        program,
        &Arc::new(step),
        &[ExecutionTask {
            next_prefix: None,
            generated_tokens: 0,
            plain_greedy: false,
            publish_prefix: None,
            request,
            state,
            tokens: tokens.into(),

            sampling: None,

            media: None,
            stage: StageId::ONE,
        }],
    )?;
    let deadline = Instant::now() + Duration::from_secs(10);
    let output = loop {
        if let Some(mut result) = backend.poll(&mut ticket)? {
            break result.remove(0).output;
        }
        assert!(Instant::now() < deadline, "Metal completion timeout");
        sleep(Duration::from_millis(1));
    };
    let expected_hidden = serde_json::from_value::<Vec<Vec<f32>>>(prefix["hidden"].clone())?;
    let hidden_rows = expected_hidden.len();
    for (label, expected, actual) in [
        (
            "logits",
            serde_json::from_value::<Vec<f32>>(prefix["logits"].clone())?,
            output.logits,
        ),
        (
            "hidden",
            expected_hidden.into_iter().flatten().collect(),
            // A golden may hold only the prefix's last rows (Inkling 2 keeps its final one).
            output.hidden[output.hidden.len().saturating_sub(hidden_rows)..]
                .iter()
                .flatten()
                .copied()
                .collect(),
        ),
    ] {
        let metric = infer_quality::compare(&expected, &actual, absolute, relative)?;
        if !metric.passed {
            return Err(format!("{name} {label}: {metric:?}").into());
        }
    }
    let probes = backend.drain_layer_probes();
    if prefix.get("layers").is_none() {
        // Goldens without per-layer hidden states compare only logits and final hidden states.
        assert!(probes.is_empty());
        return Ok(());
    }
    assert_eq!(probes.len(), model.mixers.len());
    for probe in probes {
        let expected: Vec<f32> =
            serde_json::from_value(prefix["layers"][probe.layer][probe.position].clone())?;
        let metric = infer_quality::compare(&expected, &probe.hidden, absolute, relative)?;
        assert!(metric.passed, "{name} layer {}: {metric:?}", probe.layer);
    }
    Ok(())
}

#[test]
fn actual_metal_gpu_matches_official_hidden_logits_for_moe_configs() {
    if !MetalBackend::available() {
        eprintln!("No Metal device; GPU test skipped");
        return;
    }
    for name in ["qwen-moe-tiny", "qwen-next-moe-tiny"] {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../examples")
            .join(name);
        let golden: serde_json::Value =
            serde_json::from_slice(&read(root.join("golden.json")).unwrap()).unwrap();
        let mut package = QuantizedPackage::open_with(
            default_registry().unwrap(),
            &root,
            ModelId::new(1).unwrap(),
        )
        .unwrap();
        let mut backend = MetalBackend::from_quantized(&mut package, reference_config()).unwrap();
        let model = backend.model().clone();
        let mut registry = KernelRegistry::default();
        registry.register(&MetalKernels).unwrap();
        let program = infer_compiler::compile(
            ProgramId::new(1).unwrap(),
            infer_compiler::lower(&model, lower(&model).unwrap(), PrecisionPlan::f32()).unwrap(),
            &registry,
            &backend.description().capabilities,
            1 << 20,
        )
        .unwrap();
        let state = StateId::new(1).unwrap();
        backend
            .reserve_state(state, StateReservation::new(32))
            .unwrap();
        let prefixes = golden["prefixes"].as_array().unwrap();
        assert!(!prefixes.is_empty(), "{name} golden has no prefixes");
        for prefix in prefixes {
            check_prefix(&mut backend, &program, &model, state, prefix, name).unwrap();
        }
        backend.release_state(state).unwrap();
        assert_eq!(backend.inspect().allocated_bytes, 0);
    }
}

#[test]
fn actual_metal_gpu_matches_official_hidden_logits_for_inkling2_tiny() -> Result<(), Box<dyn Error>>
{
    if !MetalBackend::available() {
        eprintln!("No Metal device; GPU test skipped");
        return Ok(());
    }
    let name = "inkling2-tiny";
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../examples")
        .join(name);
    let golden: serde_json::Value = serde_json::from_slice(&read(root.join("golden.json"))?)?;
    // The quantized package binds the leading rows of the padded vocabulary tables.
    let mut package = QuantizedPackage::open_with(default_registry()?, &root, ModelId::ONE)?;
    let mut backend = MetalBackend::from_quantized(&mut package, reference_config())?;
    let model = backend.model().clone();
    let mut registry = KernelRegistry::default();
    registry.register(&MetalKernels)?;
    let program = infer_compiler::compile(
        ProgramId::ONE,
        infer_compiler::lower(
            &model,
            backend.execution_graph(&model)?,
            PrecisionPlan::f32(),
        )?,
        &registry,
        &backend.description().capabilities,
        1 << 20,
    )?;
    let state = StateId::ONE;
    backend.reserve_state(state, StateReservation::new(32))?;
    let prefixes = golden["prefixes"].as_array().ok_or("golden prefixes")?;
    assert!(!prefixes.is_empty(), "{name} golden has no prefixes");
    for prefix in prefixes {
        check_prefix_within(
            &mut backend,
            &program,
            &model,
            state,
            prefix,
            name,
            Comparison {
                tolerance: INKLING,
                new_tokens: 1,
            },
        )?;
    }
    backend.release_state(state)?;
    // Each prefix again as one prompt: convolutions, clips, mixes and attention over many rows
    // of one run in a single pass, and the logits head over its last row.
    for prefix in prefixes {
        let prompt = prefix["tokens"].as_array().ok_or("golden tokens")?.len();
        backend.reserve_state(state, StateReservation::new(32))?;
        check_prefix_within(
            &mut backend,
            &program,
            &model,
            state,
            prefix,
            name,
            Comparison {
                tolerance: INKLING,
                new_tokens: prompt,
            },
        )?;
        backend.release_state(state)?;
    }
    assert_eq!(backend.inspect().allocated_bytes, 0);
    Ok(())
}

/// `examples/{name}` rewritten the way `mlx_lm` stores `qwen3_moe`: each layer's routed experts
/// stacked into `mlp.switch_mlp.{projection}` banks `[experts, rows, columns]`, and a
/// `quantization` entry the tiny projections are too narrow for (MLX then keeps them as floats).
fn mlx_layout(name: &str) -> Result<PathBuf, Box<dyn Error>> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../examples")
        .join(name);
    let bytes = read(source.join("model.safetensors"))?;
    let header_len = usize::try_from(u64::from_le_bytes(bytes[..8].try_into()?))?;
    let header: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..8 + header_len])?;
    let data = &bytes[8 + header_len..];
    let span = |entry: &serde_json::Value| -> Result<&[u8], Box<dyn Error>> {
        let offsets: [usize; 2] = serde_json::from_value(entry["data_offsets"].clone())?;
        Ok(&data[offsets[0]..offsets[1]])
    };
    let mut tensors: BTreeMap<String, (String, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    for (tensor, entry) in header.iter().filter(|(key, _)| *key != "__metadata__") {
        let dtype: String = serde_json::from_value(entry["dtype"].clone())?;
        let shape: Vec<usize> = serde_json::from_value(entry["shape"].clone())?;
        let Some((prefix, rest)) = tensor.split_once(".mlp.experts.") else {
            tensors.insert(tensor.clone(), (dtype, shape, span(entry)?.to_vec()));
            continue;
        };
        let (expert, projection) = rest.split_once('.').ok_or("expert tensor name")?;
        let expert: usize = expert.parse()?;
        let bank = format!("{prefix}.mlp.switch_mlp.{projection}");
        let stacked = tensors.entry(bank).or_insert_with(|| {
            let mut bank_shape = vec![0];
            bank_shape.extend(&shape);
            (dtype.clone(), bank_shape, Vec::new())
        });
        if stacked.1[0] != expert {
            return Err(format!("{tensor}: experts must be read in order").into());
        }
        stacked.1[0] += 1;
        stacked.2.extend_from_slice(span(entry)?);
    }
    let mut layout = BTreeMap::new();
    let mut payload = Vec::new();
    for (tensor, (dtype, shape, values)) in tensors {
        let start = payload.len();
        payload.extend(values);
        layout.insert(
            tensor,
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
        );
    }
    let mut encoded = serde_json::to_vec(&layout)?;
    while !encoded.len().is_multiple_of(8) {
        encoded.push(b' ');
    }
    let root = temp_dir().join(format!("infer-mlx-{name}-{}", process_id()));
    create_dir_all(&root)?;
    let mut file = (encoded.len() as u64).to_le_bytes().to_vec();
    file.extend(encoded);
    file.extend(payload);
    write(root.join("model.safetensors"), file)?;
    let mut config: serde_json::Value = serde_json::from_slice(&read(source.join("config.json"))?)?;
    config["quantization"] = serde_json::json!({"group_size": 32, "bits": 4});
    write(root.join("config.json"), serde_json::to_vec(&config)?)?;
    copy(source.join("tokenizer.json"), root.join("tokenizer.json"))?;
    Ok(root)
}

#[test]
fn actual_metal_gpu_matches_official_hidden_logits_for_an_mlx_stacked_moe() {
    if !MetalBackend::available() {
        eprintln!("No Metal device; GPU test skipped");
        return;
    }
    let name = "qwen-moe-tiny";
    let root = mlx_layout(name).unwrap();
    let golden: serde_json::Value = serde_json::from_slice(
        &read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../../examples")
                .join(name)
                .join("golden.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let mut package =
        QuantizedPackage::open_with(default_registry().unwrap(), &root, ModelId::new(1).unwrap())
            .unwrap();
    let mut backend = MetalBackend::from_quantized(&mut package, reference_config()).unwrap();
    let model = backend.model().clone();
    let mut registry = KernelRegistry::default();
    registry.register(&MetalKernels).unwrap();
    let program = infer_compiler::compile(
        ProgramId::new(1).unwrap(),
        infer_compiler::lower(&model, lower(&model).unwrap(), PrecisionPlan::f32()).unwrap(),
        &registry,
        &backend.description().capabilities,
        1 << 20,
    )
    .unwrap();
    let state = StateId::new(1).unwrap();
    backend
        .reserve_state(state, StateReservation::new(32))
        .unwrap();
    let prefixes = golden["prefixes"].as_array().unwrap();
    assert!(!prefixes.is_empty(), "{name} golden has no prefixes");
    for prefix in prefixes {
        check_prefix(&mut backend, &program, &model, state, prefix, name).unwrap();
    }
    backend.release_state(state).unwrap();
    remove_dir_all(root).unwrap();
}
