use infer_backend_metal::{MetalBackend, MetalConfig, MetalKernels};
use infer_core::{Error, ModelId, RequestId};
use infer_ir::{
    CanonicalRequest, FinishedState, KernelTierStatus, PrecisionPlan, Qos, RequestInput, Sampling,
    Workload, WorkloadOutput,
};
use infer_kernel_api::KernelRegistry;
use infer_model_providers::default_registry;
use infer_models::{QuantizedPackage, SafetensorsFile, TensorHeader};
use infer_runtime::{Engine, RuntimeConfig};
use infer_spi::{BackendFeature, BackendProvider, FeatureSupport};
use std::collections::BTreeMap;
use std::env::temp_dir;
use std::error::Error as StdError;
use std::fs::{create_dir_all, read, remove_dir_all, write};
use std::path::{Path, PathBuf};
use std::process::id as process_id;
use std::result::Result as StdResult;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::sleep;
use std::time::{Duration, Instant};

type TestResult<T = ()> = StdResult<T, Box<dyn StdError>>;

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TempCheckpoint(PathBuf);

impl Drop for TempCheckpoint {
    fn drop(&mut self) {
        let _ = remove_dir_all(&self.0);
    }
}

fn source_model() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/qwen-hybrid-tiny")
}

/// Clone `examples/qwen-hybrid-tiny` with a 1-layer MTP head so `from_quantized` loads it.
fn build_mtp_checkpoint() -> TestResult<TempCheckpoint> {
    let root = temp_dir().join(format!(
        "infer-metal-mtp-{}-{}",
        process_id(),
        NEXT_DIR.fetch_add(1, Ordering::Relaxed)
    ));
    create_dir_all(&root)?;
    let src = source_model();
    let mut config: serde_json::Value = serde_json::from_slice(&read(src.join("config.json"))?)?;
    config["mtp_num_hidden_layers"] = serde_json::json!(1);
    write(
        root.join("config.json"),
        serde_json::to_vec_pretty(&config)?,
    )?;

    let mut safetensors = SafetensorsFile::open(src.join("model.safetensors"))?;
    let hidden = usize::try_from(
        config["hidden_size"]
            .as_u64()
            .ok_or_else(|| Error::invalid("missing hidden_size in config"))?,
    )?;
    let names: Vec<String> = safetensors.tensors.keys().cloned().collect();
    let mut entries: Vec<(String, TensorHeader, Vec<u8>)> = Vec::new();
    let mut offset = 0u64;

    let mut push = |name: String, dtype, shape: Vec<usize>, raw: Vec<u8>| {
        let start = offset;
        let end = start + raw.len() as u64;
        offset = end;
        entries.push((
            name,
            TensorHeader {
                dtype,
                shape,
                data_offsets: [start, end],
            },
            raw,
        ));
    };

    for name in &names {
        let header = safetensors.tensors[name].clone();
        let floats = safetensors.read_f32(name, 1 << 20)?.data;
        let raw: Vec<u8> = floats.iter().flat_map(|v| v.to_le_bytes()).collect();
        push(
            name.clone(),
            header.dtype,
            header.shape.clone(),
            raw.clone(),
        );

        if name == "model.norm.weight" {
            push(
                "mtp.pre_fc_norm_embedding.weight".into(),
                header.dtype,
                header.shape.clone(),
                raw.clone(),
            );
            push(
                "mtp.pre_fc_norm_hidden.weight".into(),
                header.dtype,
                header.shape.clone(),
                raw.clone(),
            );
            push("mtp.norm.weight".into(), header.dtype, header.shape, raw);
        } else if let Some(suffix) = name.strip_prefix("model.layers.1.") {
            push(
                format!("mtp.layers.0.{suffix}"),
                header.dtype,
                header.shape,
                raw,
            );
        }
    }

    // Deterministic [hidden, 2 * hidden] fusion projection mixing embedding and hidden halves.
    let mut fc_bytes = Vec::with_capacity(hidden * hidden * 2 * size_of::<f32>());
    for row in 0..hidden {
        for col in 0..(hidden * 2) {
            let value = if col == row {
                0.75_f32
            } else if col == hidden + row {
                0.25_f32
            } else {
                0.0_f32
            };
            fc_bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    let norm_dtype = safetensors.tensors["model.norm.weight"].dtype;
    push(
        "mtp.fc.weight".into(),
        norm_dtype,
        vec![hidden, hidden * 2],
        fc_bytes,
    );

    write_safetensors(&root.join("model.safetensors"), entries, offset)?;
    Ok(TempCheckpoint(root))
}

fn write_safetensors(
    path: &Path,
    entries: Vec<(String, TensorHeader, Vec<u8>)>,
    total_bytes: u64,
) -> TestResult {
    let mut headers = BTreeMap::new();
    let mut payload = Vec::with_capacity(usize::try_from(total_bytes)?);
    for (name, header, raw) in entries {
        headers.insert(name, header);
        payload.extend_from_slice(&raw);
    }
    let mut header_bytes = serde_json::to_vec(&headers)?;
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }
    let mut file_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    write(path, file_bytes)?;
    Ok(())
}

fn load_engine(
    root: &Path,
    mtp_depth: usize,
    prefill_chunk_tokens: usize,
) -> TestResult<Engine<MetalBackend>> {
    let mut package = QuantizedPackage::open_with(default_registry()?, root, ModelId::ONE)?;
    let config = MetalConfig {
        block_size: 2,
        prefill_chunk_tokens,
        explicit_prefill_chunk: true,
        mtp_depth,
        ..Default::default()
    };
    let backend = MetalBackend::from_quantized(&mut package, config)?;
    let model = backend.model().clone();
    let mut kernels = KernelRegistry::default();
    kernels.register(&MetalKernels)?;
    Ok(Engine::new(
        backend,
        model,
        PrecisionPlan::f32(),
        &kernels,
        RuntimeConfig {
            max_num_batched_tokens: prefill_chunk_tokens,
            ..Default::default()
        },
    )?)
}

fn make_request(
    id: u64,
    prompt: &[u32],
    max_new_tokens: usize,
    sampling: Sampling,
) -> TestResult<CanonicalRequest> {
    Ok(CanonicalRequest {
        id: RequestId::new(id)?,
        model: ModelId::ONE,
        session: None,
        input: RequestInput::Sequence {
            tokens: prompt.to_vec().into(),
            media: Vec::new(),
        },
        workload: Workload::Generate { max_new_tokens },
        qos: Qos::default(),
        sampling,
        prefix_boundary: None,
        on_finish: FinishedState::default(),
        extensions: BTreeMap::new(),
    })
}

fn run_request(engine: &mut Engine<MetalBackend>, req: CanonicalRequest) -> TestResult<Vec<u32>> {
    let id = req.id;
    engine.submit(req)?;
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut now = engine.now_us() + 1;
    loop {
        if engine.is_idle() {
            break;
        }
        engine.tick(now)?;
        engine.drain_events();
        if Instant::now() >= deadline {
            return Err("Metal MTP runtime progress timeout".into());
        }
        now += 1;
        sleep(Duration::from_micros(100));
    }
    let completed = engine
        .request(id)?
        .completed
        .as_ref()
        .ok_or_else(|| Error::invariant("completed request missing"))?;
    match completed.output.as_ref() {
        Some(WorkloadOutput::Tokens(tokens)) => Ok(tokens.to_vec()),
        other => {
            Err(format!("expected token output, got {other:?} (completed={completed:?})").into())
        }
    }
}

#[test]
fn metal_mtp_capabilities_and_feature_matrix() -> TestResult {
    if !MetalBackend::available() {
        return Ok(());
    }
    let checkpoint = build_mtp_checkpoint()?;
    let engine = load_engine(&checkpoint.0, 2, 16)?;
    assert_eq!(
        engine
            .backend()
            .description()
            .features
            .support(BackendFeature::Speculation),
        FeatureSupport::Implemented
    );
    let cap = engine.backend().description().capabilities.speculation;
    assert_eq!(cap.draft_depth, 2);
    assert!(!cap.greedy_only);
    let profile = engine
        .backend()
        .execution_profile()
        .ok_or_else(|| Error::invariant("missing execution profile"))?;
    assert_eq!(profile.draft_depth, 2);
    let matrix = engine
        .backend()
        .description()
        .kernel_matrix
        .as_ref()
        .ok_or_else(|| Error::invariant("missing kernel matrix"))?;
    let spec_tier = matrix
        .tiers
        .iter()
        .find(|tier| tier.tier == "speculation")
        .ok_or_else(|| Error::invariant("missing speculation tier"))?;
    assert_eq!(spec_tier.status, KernelTierStatus::Active);
    Ok(())
}

#[test]
fn metal_mtp_matches_plain_greedy_stochastic_and_prefix_reuse() -> TestResult {
    if !MetalBackend::available() {
        return Ok(());
    }
    let checkpoint = build_mtp_checkpoint()?;
    let prompt = [1, 2, 3, 5, 8, 13];
    let shared_prefix_prompt = [1, 2, 3, 5, 8, 13, 4, 7];

    // Greedy parity over 10 new tokens (exercises both KV truncation and GDN replay rollback).
    let mut plain = load_engine(&checkpoint.0, 0, 16)?;
    let mut speculative = load_engine(&checkpoint.0, 2, 16)?;

    let plain_greedy = run_request(
        &mut plain,
        make_request(1, &prompt, 10, Sampling::default())?,
    )?;
    let spec_greedy = run_request(
        &mut speculative,
        make_request(1, &prompt, 10, Sampling::default())?,
    )?;
    assert_eq!(spec_greedy.len(), 10);
    assert_eq!(spec_greedy, plain_greedy);
    assert_eq!(speculative.backend().inspect().allocated_bytes, 0);

    // Greedy parity with repetition penalty produces non-constant tokens, exercising rejections
    // and GDN recurrent state snapshot/replay rollback on hybrid layers.
    let penalized = Sampling {
        repetition_penalty: 1.5,
        ..Sampling::default()
    };
    let plain_penalized =
        run_request(&mut plain, make_request(4, &prompt, 10, penalized.clone())?)?;
    let spec_penalized = run_request(&mut speculative, make_request(4, &prompt, 10, penalized)?)?;
    assert_eq!(spec_penalized.len(), 10);
    assert_eq!(spec_penalized, plain_penalized);
    assert_eq!(speculative.backend().inspect().allocated_bytes, 0);

    // Seeded stochastic sampling uses domain-separated accept/correction streams, so it preserves
    // the target distribution and is deterministically reproducible for the same seed and request.
    let stochastic = Sampling {
        temperature: 0.8,
        seed: 42,
        ..Sampling::default()
    };
    let mut speculative_replay = load_engine(&checkpoint.0, 2, 16)?;
    let spec_sampled = run_request(
        &mut speculative,
        make_request(2, &prompt, 10, stochastic.clone())?,
    )?;
    let spec_sampled_replay = run_request(
        &mut speculative_replay,
        make_request(2, &prompt, 10, stochastic)?,
    )?;
    assert_eq!(spec_sampled.len(), 10);
    assert_eq!(spec_sampled, spec_sampled_replay);
    assert_eq!(speculative.backend().inspect().allocated_bytes, 0);
    assert_eq!(speculative_replay.backend().inspect().allocated_bytes, 0);

    // Prefix-sharing second request completes cleanly with bit-identical tokens and no leaks.
    let plain_prefix = run_request(
        &mut plain,
        make_request(3, &shared_prefix_prompt, 8, Sampling::default())?,
    )?;
    let spec_prefix = run_request(
        &mut speculative,
        make_request(3, &shared_prefix_prompt, 8, Sampling::default())?,
    )?;
    assert_eq!(spec_prefix.len(), 8);
    assert_eq!(spec_prefix, plain_prefix);
    assert_eq!(speculative.backend().inspect().allocated_bytes, 0);
    Ok(())
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Builds a compact synthetic draft checkpoint for end-to-end Metal verification"
)]
fn synthetic_tensor(shape: Vec<usize>, seed: f32) -> infer_format::HostTensor {
    let len: usize = shape.iter().product();
    let data = (0..len)
        .map(|i| ((i as f32 + seed) * 0.17).sin() * 0.25)
        .collect();
    infer_format::HostTensor { shape, data }
}

fn synthetic_ones(shape: Vec<usize>) -> infer_format::HostTensor {
    let len: usize = shape.iter().product();
    infer_format::HostTensor {
        shape,
        data: vec![1.0; len],
    }
}

fn insert_draft_layer(tensors: &mut BTreeMap<String, infer_format::HostTensor>) {
    for (suffix, shape, is_norm, seed) in [
        ("input_layernorm.weight", vec![8], true, 0.0),
        ("post_attention_layernorm.weight", vec![8], true, 0.0),
        ("self_attn.q_norm.weight", vec![4], true, 0.0),
        ("self_attn.k_norm.weight", vec![4], true, 0.0),
        ("self_attn.q_proj.weight", vec![8, 8], false, 5.0),
        ("self_attn.k_proj.weight", vec![4, 8], false, 6.0),
        ("self_attn.v_proj.weight", vec![4, 8], false, 7.0),
        ("self_attn.o_proj.weight", vec![8, 8], false, 8.0),
        ("mlp.gate_proj.weight", vec![12, 8], false, 9.0),
        ("mlp.up_proj.weight", vec![12, 8], false, 10.0),
        ("mlp.down_proj.weight", vec![8, 12], false, 11.0),
        (
            "attention_conv.kernel_projection.weight",
            vec![8, 8],
            false,
            12.0,
        ),
        ("attention_conv.base_kernel", vec![2, 2, 8], false, 13.0),
        ("mlp_conv.kernel_projection.weight", vec![8, 8], false, 14.0),
        ("mlp_conv.base_kernel", vec![2, 2, 8], false, 15.0),
    ] {
        tensors.insert(
            format!("layers.0.{suffix}"),
            if is_norm {
                synthetic_ones(shape)
            } else {
                synthetic_tensor(shape, seed)
            },
        );
    }
}

fn build_block_draft_checkpoint() -> TestResult<TempCheckpoint> {
    use infer_models::write_safetensors;
    let root = temp_dir().join(format!(
        "infer-metal-block-draft-{}-{}",
        process_id(),
        NEXT_DIR.fetch_add(1, Ordering::Relaxed)
    ));
    create_dir_all(&root)?;
    let config = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 8,
        "intermediate_size": 12,
        "vocab_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "sliding_window": 16,
        "num_target_layers": 2,
        "is_causal": false,
        "tie_word_embeddings": false,
        "eos_token_id": 31,
        "pad_token_id": null,
        "rms_norm_eps": 1e-6,
        "rope_parameters": { "rope_theta": 10000.0 },
        "dflash_config": {
            "block_size": 4,
            "conv_group_size": 4,
            "conv_kernel_size": 2,
            "selector_rank": 4,
            "selector_top_k": 4,
            "mask_token_id": 0,
            "target_layer_ids": [0, 1]
        }
    });
    write(
        root.join("config.json"),
        serde_json::to_vec_pretty(&config)?,
    )?;
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "candidate_selector.hidden_projection.weight".into(),
        synthetic_tensor(vec![4, 8], 1.0),
    );
    tensors.insert(
        "candidate_selector.predecessor_codebook".into(),
        synthetic_tensor(vec![32, 4], 2.0),
    );
    tensors.insert(
        "candidate_selector.successor_codebook".into(),
        synthetic_tensor(vec![32, 4], 3.0),
    );
    tensors.insert("fc.weight".into(), synthetic_tensor(vec![8, 16], 4.0));
    tensors.insert("hidden_norm.weight".into(), synthetic_ones(vec![8]));
    tensors.insert("norm.weight".into(), synthetic_ones(vec![8]));
    insert_draft_layer(&mut tensors);
    write_safetensors(root.join("model.safetensors"), &tensors)?;
    Ok(TempCheckpoint(root))
}

fn load_block_draft_engine(draft_dir: &Path) -> TestResult<Engine<MetalBackend>> {
    let mut package =
        QuantizedPackage::open_with(default_registry()?, source_model(), ModelId::ONE)?;
    infer_model_providers::attach_draft(default_registry()?, &mut package, draft_dir)?;
    let backend = MetalBackend::from_quantized(
        &mut package,
        MetalConfig {
            memory_bytes: 256 * 1024 * 1024,
            block_size: 2,
            prefix_cache_bytes: Some(0),
            prefill_chunk_tokens: 16,
            explicit_prefill_chunk: true,
            ..Default::default()
        },
    )?;
    let model = backend.model().clone();
    let mut kernels = KernelRegistry::default();
    kernels.register(&MetalKernels)?;
    Ok(Engine::new(
        backend,
        model,
        PrecisionPlan::f32(),
        &kernels,
        RuntimeConfig {
            max_num_batched_tokens: 16,
            ..Default::default()
        },
    )?)
}

#[test]
fn metal_block_draft_matches_plain_greedy_and_cleans_up_state() -> TestResult {
    if !MetalBackend::available() {
        return Ok(());
    }
    let draft = build_block_draft_checkpoint()?;
    let mut plain = load_engine(&source_model(), 0, 16)?;
    let mut speculative = load_block_draft_engine(&draft.0)?;
    assert_eq!(
        speculative
            .backend()
            .description()
            .capabilities
            .speculation
            .draft_depth,
        3
    );
    assert_eq!(
        speculative
            .backend()
            .execution_profile()
            .map(|p| p.draft_depth),
        Some(3)
    );

    let prompt = [1, 2, 3, 5, 8, 13];
    let plain_tokens = run_request(
        &mut plain,
        make_request(1, &prompt, 12, Sampling::default())?,
    )?;
    let spec_tokens = run_request(
        &mut speculative,
        make_request(1, &prompt, 12, Sampling::default())?,
    )?;
    assert_eq!(spec_tokens.len(), 12);
    assert_eq!(spec_tokens, plain_tokens);
    assert_eq!(speculative.backend().inspect().allocated_bytes, 0);

    // Penalized greedy triggers rejections + hybrid GDN snapshot/replay rollback.
    let penalized = Sampling {
        repetition_penalty: 1.5,
        ..Sampling::default()
    };
    let plain_pen = run_request(&mut plain, make_request(2, &prompt, 12, penalized.clone())?)?;
    let spec_pen = run_request(&mut speculative, make_request(2, &prompt, 12, penalized)?)?;
    assert_eq!(spec_pen, plain_pen);
    assert_eq!(speculative.backend().inspect().allocated_bytes, 0);
    Ok(())
}
