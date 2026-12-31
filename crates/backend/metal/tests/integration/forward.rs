use infer_backend_metal::{MetalBackend, MetalConfig, MetalKernels, MetalTicket};
use infer_core::*;
use infer_format::HostTensor;
use infer_ir::*;
use infer_kernel_api::KernelRegistry;
use infer_model_providers::default_registry;
use infer_model_recipes::hyper_connection;
use infer_models::{ModelPackage, PleHostTable, SafetensorsFile, TensorDtype, TensorHeader};
use infer_reference_ops::reference_operation;
use infer_spi::{BackendProvider, StateReservation};
use infer_state::physical::{PagedRows, PhysicalTensor};
use std::env::temp_dir;
use std::error::Error;
use std::fs::copy;
use std::fs::create_dir_all;
use std::fs::read;
use std::fs::remove_dir_all;
use std::fs::write;
use std::process::id as process_id;
use std::result::Result as StdResult;
use std::thread::sleep;
use std::{
    collections::BTreeMap, collections::BTreeSet, path::Path, path::PathBuf, sync::Arc,
    sync::atomic::AtomicU64, sync::atomic::Ordering, time::Duration, time::Instant,
};

static NEXT: AtomicU64 = AtomicU64::new(0);
type TestResult<T = ()> = StdResult<T, Box<dyn Error>>;
fn original(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../examples")
        .join(name)
}
fn fixture(name: &str, dtype: TensorDtype) -> TestResult<PathBuf> {
    let root = temp_dir().join(format!(
        "infer-native-{}-{}",
        process_id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    create_dir_all(&root)?;
    copy(original(name).join("config.json"), root.join("config.json"))?;
    let mut source = SafetensorsFile::open(original(name).join("model.safetensors"))?;
    let tensors = source.tensors.clone();
    let mut shards = [BTreeMap::new(), BTreeMap::new()];
    let mut payloads = [Vec::new(), Vec::new()];
    let mut weight_map = BTreeMap::new();
    for (i, (name, tensor)) in tensors.into_iter().enumerate() {
        let at = i % 2;
        let data = source.read_f32(&name, 1 << 20)?.data;
        let payload = &mut payloads[at];
        let start = payload.len() as u64;
        for value in data {
            payload.extend_from_slice(&native_bits(value, dtype)?);
        }
        shards[at].insert(
            name.clone(),
            TensorHeader {
                dtype,
                shape: tensor.shape,
                data_offsets: [start, payload.len() as u64],
            },
        );
        weight_map.insert(name, format!("weights-{at}.safetensors"));
    }
    for (at, (headers, payload)) in shards.into_iter().zip(&payloads).enumerate() {
        let mut header = serde_json::to_vec(&headers)?;
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(payload);
        write(root.join(format!("weights-{at}.safetensors")), bytes)?;
    }
    let index = serde_json::json!({"metadata":{"total_size":payloads.iter().map(Vec::len).sum::<usize>()},"weight_map":weight_map});
    write(
        root.join("model.safetensors.index.json"),
        serde_json::to_vec(&index)?,
    )?;
    Ok(root)
}
fn native_bits(value: f32, dtype: TensorDtype) -> TestResult<[u8; 2]> {
    let bits = value.to_bits();
    if dtype == TensorDtype::BF16 {
        return Ok(u16::try_from(bits >> 16)?.to_le_bytes());
    }
    let sign = (bits >> 16) & 0x8000;
    let exponent = i32::try_from((bits >> 23) & 0xff)? - 127 + 15;
    let mantissa = bits & 0x007f_ffff;
    let half = if exponent <= -10 {
        sign
    } else if exponent <= 0 {
        sign | ((mantissa | 0x0080_0000) >> u32::try_from(14 - exponent)?)
    } else {
        if exponent >= 31 {
            return Err("fixture F16 overflow".into());
        }
        sign | (u32::try_from(exponent)? << 10) | (mantissa >> 13)
    };
    Ok(u16::try_from(half)?.to_le_bytes())
}
fn program(backend: &MetalBackend) -> Result<ExecutionProgram> {
    let mut registry = KernelRegistry::default();
    registry.register(&MetalKernels)?;
    infer_compiler::compile(
        ProgramId::ONE,
        infer_compiler::lower(
            backend.model(),
            backend.execution_graph(backend.model())?,
            PrecisionPlan::f32(),
        )?,
        &registry,
        &backend.description().capabilities,
        1 << 20,
    )
}
fn execute(
    backend: &mut MetalBackend,
    program: &ExecutionProgram,
    tokens: &[u32],
    added: usize,
) -> TestResult<ModelOutput> {
    Ok(complete(backend, program, tokens, added)?.1)
}
/// Runs one step to completion and returns its ticket with the output.
fn complete(
    backend: &mut MetalBackend,
    program: &ExecutionProgram,
    tokens: &[u32],
    added: usize,
) -> TestResult<(MetalTicket, ModelOutput)> {
    complete_task(backend, program, tokens.to_vec().into(), added, false)
}
/// [`complete`] for any input, optionally letting the backend decide a plain-greedy token.
fn complete_task(
    backend: &mut MetalBackend,
    program: &ExecutionProgram,
    input: ExecutionInput,
    added: usize,
    plain_greedy: bool,
) -> TestResult<(MetalTicket, ModelOutput)> {
    let step_id = StepId::new(NEXT.fetch_add(1, Ordering::Relaxed) + 1)?;
    let role = if added == 1 {
        ExecutionRole::Decode
    } else {
        ExecutionRole::Prefill
    };
    let step = StepPlan {
        id: step_id,
        decision: DecisionId::ONE,
        program: program.id,
        role,
        work: vec![PlannedWork {
            request: RequestId::ONE,
            state: StateId::ONE,
            token_count: added,
            role,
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
            plain_greedy,
            publish_prefix: None,
            request: RequestId::ONE,
            state: StateId::ONE,
            tokens: input,

            sampling: None,

            media: None,
            stage: StageId::ONE,
        }],
    )?;
    let limit = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(mut outputs) = backend.poll(&mut ticket)? {
            return Ok((ticket, outputs.remove(0).output));
        }
        assert!(Instant::now() < limit, "GPU completion timeout");
        sleep(Duration::from_micros(100));
    }
}
fn compare(expected: &ModelOutput, actual: &ModelOutput) -> TestResult {
    for (expected, actual) in [
        (expected.logits.clone(), actual.logits.clone()),
        (
            expected.hidden.iter().flatten().copied().collect(),
            actual.hidden.iter().flatten().copied().collect(),
        ),
    ] {
        let metric = infer_quality::compare(&expected, &actual, 2e-6, 2e-5)?;
        assert!(metric.passed, "forward mismatch: {metric:?}");
    }
    Ok(())
}
#[test]
fn sharded_bf16_and_f16_remain_native_and_match_f32_execution() -> TestResult {
    if !MetalBackend::available() {
        return Ok(());
    }
    for name in ["qwen-hybrid-tiny", "qwen-hybrid-grouped"] {
        for dtype in [TensorDtype::BF16, TensorDtype::F16] {
            let root = fixture(name, dtype)?;
            let mut package = ModelPackage::open_with(default_registry()?, &root, ModelId::ONE)?;
            let config = MetalConfig {
                prefix_cache_bytes: Some(0),
                upload_staging_bytes: 12,
                ..Default::default()
            };
            let mut native = MetalBackend::from_package(&mut package, config.clone())?;
            assert_eq!(
                native.load_plan().resident_bytes * 2,
                package.manifest.host_f32_bytes
            );
            assert_eq!(native.load_plan().staging_bytes, 12);
            assert!(native.load_plan().tensors.iter().all(|t| t.dtype == dtype));
            let mut expected = MetalBackend::new(
                package.imported.model.clone(),
                package.graph.clone(),
                package.load_host_weights(1 << 20)?,
                config,
            )?;
            let program = program(&native)?;
            native.reserve_state(StateId::ONE, StateReservation::new(32))?;
            expected.reserve_state(StateId::ONE, StateReservation::new(32))?;
            for (tokens, added) in [
                (vec![1, 2, 3, 5, 8, 13], 6),
                (vec![1, 2, 3, 5, 8, 13, 2], 1),
            ] {
                compare(
                    &execute(&mut expected, &program, &tokens, added)?,
                    &execute(&mut native, &program, &tokens, added)?,
                )?;
            }
            let mut fresh = native.fresh()?;
            assert_eq!(fresh.load_plan(), native.load_plan());
            fresh.reserve_state(StateId::ONE, StateReservation::new(32))?;
            let mut independent = expected.fresh()?;
            independent.reserve_state(StateId::ONE, StateReservation::new(32))?;
            let tokens = [1, 2, 3, 5, 8, 13, 2];
            compare(
                &execute(&mut independent, &program, &tokens, tokens.len())?,
                &execute(&mut fresh, &program, &tokens, tokens.len())?,
            )?;
            remove_dir_all(root)?;
        }
    }
    Ok(())
}
#[test]
fn layer_major_chunks_match_official_golden_and_reduce_dispatches() -> TestResult {
    if !MetalBackend::available() {
        return Ok(());
    }
    for name in ["qwen-hybrid-tiny", "qwen-hybrid-grouped"] {
        let golden: serde_json::Value =
            serde_json::from_slice(&read(original(name).join("golden.json"))?)?;
        let prefix = &golden["prefixes"][5];
        let tokens: Vec<u32> = serde_json::from_value(prefix["tokens"].clone())?;
        let expected = ModelOutput {
            next_token: None,
            logits: serde_json::from_value(prefix["logits"].clone())?,
            hidden: serde_json::from_value(prefix["hidden"].clone())?,

            tokens: Vec::new(),
            audio_pcm24k: Vec::new(),
        };
        let mut dispatches = Vec::new();
        for chunk in [1, 2, 3, 32] {
            let mut package =
                ModelPackage::open_with(default_registry()?, original(name), ModelId::ONE)?;
            let mut backend = MetalBackend::from_package(
                &mut package,
                MetalConfig {
                    prefix_cache_bytes: Some(0),
                    prefill_chunk_tokens: chunk,
                    kv_cache: KvCacheEncoding::F32,
                    ..Default::default()
                },
            )?;
            let program = program(&backend)?;
            backend.reserve_state(StateId::ONE, StateReservation::new(32))?;
            compare(
                &expected,
                &execute(&mut backend, &program, &tokens, tokens.len())?,
            )?;
            let profile = backend.profile();
            dispatches.push(
                profile["traceEvents"][0]["args"]["encoded_dispatches"]
                    .as_u64()
                    .ok_or("dispatch count")?,
            );
            let traces = backend.traces();
            let heads: Vec<_> = traces
                .iter()
                .filter(|t| {
                    program
                        .operations
                        .iter()
                        .any(|op| op.kernel == t.kernel && op.op.operation == Operation::LmHead)
                })
                .collect();
            assert_eq!(
                heads.len(),
                1,
                "LM head should execute only for final readout"
            );
            assert_eq!(heads[0].position, tokens.len() - 1);
        }
        assert!(dispatches[3] * 4 < dispatches[0], "batched {dispatches:?}");
    }
    Ok(())
}

#[test]
fn moe_models_default_to_prefill_chunks_that_fill_expert_tiles() {
    let (model, _) = synthetic_qwen4_model();
    let dense_chunk = MetalConfig::default().prefill_chunk_tokens;
    let moe = |experts: usize, active: usize| FeedForward::Moe {
        experts,
        active,
        intermediate: 16,
        normalize_topk: true,
        shared_intermediate: None,
        dense_layers: Vec::new(),
        dense_intermediate: 0,
    };
    let chunk = |backbone: &BackboneKind, feed_forward: FeedForward| {
        let model = ModelIr {
            backbone: backbone.clone(),
            feed_forward,
            ..model.clone()
        };
        MetalBackend::default_prefill_chunk_tokens(&model)
    };
    let decoder = BackboneKind::Hybrid;
    let dense = FeedForward::Dense { intermediate: 16 };
    assert_eq!(chunk(&decoder, dense.clone()), dense_chunk);
    // Few experts per active one already fill tiles at the dense default.
    assert_eq!(chunk(&decoder, moe(4, 2)), dense_chunk);
    // 128 experts, 8 active (Inkling-2-Mini): 512 rows give each expert 32 tasks on average.
    assert_eq!(chunk(&decoder, moe(128, 8)), 512);
    // Sparser routing asks for longer chunks, up to the rows the expert kernel accepts.
    let sparse = chunk(&decoder, moe(256, 8));
    assert!(sparse > 512, "{sparse}");
    assert_eq!(chunk(&decoder, moe(4096, 1)), chunk(&decoder, moe(8192, 1)));
    assert!(chunk(&BackboneKind::Encoder, dense) > dense_chunk);
}

fn synthetic_qwen4_model() -> (ModelIr, PleNgram) {
    let ple = PleNgram {
        layer: 1,
        ngram_size: 3,
        heads_per_ngram: 2,
        head_dim: 4,
        conv_kernel: 4,
        eos_token_id: 7,
        image_token_id: 7,
        layer_multipliers: vec![17, 31, 53],
        head_offsets: vec![0, 5, 10, 15],
        head_vocab_sizes: vec![5, 5, 5, 5],
    };
    let model = ModelIr {
        id: ModelId::ONE,
        backbone: BackboneKind::Hybrid,
        vocab_size: 16,
        hidden_size: 32,
        max_sequence: 32,
        norm_epsilon: 1e-6,
        norm_weight_offset: 0.0,
        feed_forward: FeedForward::Moe {
            experts: 4,
            active: 2,
            intermediate: 16,
            normalize_topk: true,
            shared_intermediate: Some(16),
            dense_layers: Vec::new(),
            dense_intermediate: 0,
        },
        position: PositionSpec::Rotary(Rotary {
            rope_theta: 10_000.0,
            rotary_fraction: 0.5,
            multimodal_sections: Vec::new(),
            interleaved: false,
        }),
        tied_embeddings: false,
        mixers: vec![
            Mixer::LinearAttention {
                key_heads: 2,
                value_heads: 2,
                key_dim: 8,
                value_dim: 8,
                conv_kernel: 4,
                value_order: ValueHeadOrder::Grouped,
            },
            Mixer::Attention {
                query_heads: 2,
                kv_heads: 2,
                head_dim: 16,
                sliding_window: None,
                output_gate: true,
                qk_norm: true,
                sparse_indexer: None,
            },
        ],
        heads: vec![Head::LanguageModel],
        modalities: vec![Modality::Text],
        state: vec![
            StateRequirement {
                layer: 0,
                kind: StateKind::Conv,
                dtype: DType::F32,
                elements: 48 * 3,
                per_token: false,
            },
            StateRequirement {
                layer: 0,
                kind: StateKind::LinearAttention,
                dtype: DType::F32,
                elements: 2 * 8 * 8,
                per_token: false,
            },
            StateRequirement {
                layer: 1,
                kind: StateKind::Conv,
                dtype: DType::F32,
                elements: 128 * ple.conv_history(),
                per_token: false,
            },
            StateRequirement {
                layer: 1,
                kind: StateKind::AttentionKv,
                dtype: DType::F32,
                elements: 2 * 32,
                per_token: true,
            },
        ],
        media_features: 0,
        embedding_dim: None,
        default_pooling: None,
        topology: Some(Topology::HyperConnection(HyperConnection {
            streams: 4,
            low_rank: 8,
            fused_down_inject: true,
            fused_linear_projections: true,
            sparse_attention_budget: Some(8),
        })),
        ple: Some(ple.clone()),
    };
    (model, ple)
}

fn synthetic_qwen4_weights(
    graph: &DataflowGraph,
    ple: &PleNgram,
) -> TestResult<(BTreeMap<String, HostTensor>, PleHostTable)> {
    let mut weights = BTreeMap::new();
    let mut seed = 1u64;
    let mut next_val = |scale: f32| -> f32 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let bits = f32::from(u16::try_from((seed >> 33) % 1000).unwrap_or(0)) / 1000.0 - 0.5;
        bits * scale
    };
    for spec in &graph.tensors {
        let TensorStorage::Weight { slot } = &spec.storage else {
            continue;
        };
        let count = spec.elements()?;
        let data: Vec<f32> = if slot.contains("norm") {
            (0..count).map(|_| 1.0 + next_val(0.2)).collect()
        } else {
            (0..count).map(|_| next_val(0.25)).collect()
        };
        weights.insert(
            slot.clone(),
            HostTensor {
                shape: spec.shape.clone(),
                data,
            },
        );
    }
    let ple_rows = ple.min_table_rows();
    let ple_data: Vec<f32> = (0..ple_rows * ple.head_dim)
        .map(|_| next_val(0.3))
        .collect();
    let ple_table = PleHostTable::from_f32(ple_rows, ple.head_dim, ple_data.clone())?;
    weights.insert(
        "per_layer_token_embd.weight".into(),
        HostTensor {
            shape: vec![ple_rows, ple.head_dim],
            data: ple_data,
        },
    );
    Ok((weights, ple_table))
}

fn reference_qwen4_run(
    graph: &DataflowGraph,
    weights: &BTreeMap<String, HostTensor>,
    ple: &PleNgram,
    ple_table: &PleHostTable,
    tokens: &[u32],
) -> TestResult<ModelOutput> {
    let mut states: BTreeMap<TensorId, PhysicalTensor> = BTreeMap::new();
    for spec in &graph.tensors {
        let TensorStorage::State { kind, .. } = &spec.storage else {
            continue;
        };
        let tensor = match kind {
            StateKind::AttentionKv => PhysicalTensor::Kv {
                keys: PagedRows::new(spec.shape[1], 16, tokens.len())?,
                values: PagedRows::new(spec.shape[1], 16, tokens.len())?,
            },
            StateKind::Conv => PhysicalTensor::Conv {
                channels: spec.shape[0],
                kernel: spec.shape[1],
                history: vec![0.0; spec.shape[0] * (spec.shape[1] - 1)],
            },
            StateKind::LinearAttention => PhysicalTensor::Delta {
                heads: spec.shape[0],
                key_dim: spec.shape[1],
                value_dim: spec.shape[2],
                recurrent: vec![0.0; spec.elements()?],
            },
            other => return Err(format!("unexpected state kind {other:?}").into()),
        };
        states.insert(spec.id, tensor);
    }
    let mut values: BTreeMap<TensorId, Vec<f32>> = BTreeMap::new();
    for spec in &graph.tensors {
        if let TensorStorage::Weight { slot } = &spec.storage {
            values.insert(spec.id, weights[slot].data.clone());
        }
    }
    let hidden_id = graph.hidden.ok_or("hidden")?;
    let mut all_hidden = Vec::with_capacity(tokens.len());
    let mut ple_buf = vec![0.0f32; ple.width()];
    for (pos, &token) in tokens.iter().enumerate() {
        let prev_start = pos.saturating_sub(ple.ngram_size - 1);
        ple_table.lookup_token(ple, token, &tokens[prev_start..pos], &mut ple_buf)?;
        for node in &graph.nodes {
            let outs = if matches!(node.op, TensorOp::PleEmbed { .. }) {
                reference_operation(&node.op, &[&ple_buf], None, token, pos)?
            } else if node.op == TensorOp::Embedding {
                let table = &values[&node.inputs[0]];
                let out_dim = graph
                    .tensors
                    .iter()
                    .find(|t| t.id == node.outputs[0])
                    .ok_or("embedding spec")?
                    .elements()?;
                let row = &table[token as usize * out_dim..(token as usize + 1) * out_dim];
                reference_operation(&node.op, &[row], None, token, pos)?
            } else {
                let inputs: Vec<&[f32]> =
                    node.inputs.iter().map(|id| values[id].as_slice()).collect();
                let state = node.states.first().and_then(|id| states.get_mut(id));
                reference_operation(&node.op, &inputs, state, token, pos)?
            };
            for (id, out) in node.outputs.iter().zip(outs) {
                values.insert(*id, out);
            }
        }
        all_hidden.push(values[&hidden_id].clone());
    }
    Ok(ModelOutput {
        next_token: None,
        logits: values[&graph.logits.ok_or("logits")?].clone(),
        hidden: all_hidden,
        tokens: Vec::new(),
        audio_pcm24k: Vec::new(),
    })
}

#[test]
fn hyper_connection_ple_matches_scalar_reference_and_enforces_sparse_budget() -> TestResult {
    if !MetalBackend::available() {
        return Ok(());
    }
    let (model, ple) = synthetic_qwen4_model();
    let graph = hyper_connection::lower(&model)?;
    let (weights, ple_table) = synthetic_qwen4_weights(&graph, &ple)?;
    let tokens = [1u32, 3, 7, 2, 5, 4, 6, 2];
    let expected = reference_qwen4_run(&graph, &weights, &ple, &ple_table, &tokens)?;
    for chunk in [1usize, 6] {
        let mut backend = MetalBackend::new(
            model.clone(),
            graph.clone(),
            weights.clone(),
            MetalConfig {
                kv_cache: KvCacheEncoding::F32,
                prefix_cache_bytes: Some(0),
                prefill_chunk_tokens: chunk,
                ..Default::default()
            },
        )?;
        let prog = program(&backend)?;
        backend.reserve_state(StateId::ONE, StateReservation::new(16))?;
        execute(&mut backend, &prog, &tokens[..6], 6)?;
        execute(&mut backend, &prog, &tokens[..7], 1)?;
        let actual = execute(&mut backend, &prog, &tokens, 1)?;
        compare(&expected, &actual)?;
        // Exceeding sparse_attention_budget (8) must return an explicit Unsupported error.
        let over = [1u32, 3, 7, 2, 5, 4, 6, 2, 1];
        let err = execute(&mut backend, &prog, &over, 1)
            .expect_err("tokens past sparse_attention_budget must be rejected");
        assert!(
            err.to_string().contains("sparse attention budget"),
            "unexpected error: {err}"
        );
    }
    Ok(())
}

#[test]
fn node_timing_attributes_every_dispatching_node_inside_the_step() -> TestResult {
    if !MetalBackend::available() {
        return Ok(());
    }
    let mut package = ModelPackage::open_with(
        default_registry()?,
        original("qwen-hybrid-tiny"),
        ModelId::ONE,
    )?;
    let timing = |mode| MetalConfig {
        device_timing: DeviceTimingConfig {
            mode,
            sample_every: 1,
        },
        ..Default::default()
    };
    let mut timed = match MetalBackend::from_package(&mut package, timing(DeviceTimingMode::Node)) {
        Err(error) if error.code == ErrorCode::Unsupported => {
            // Virtualized GPUs (hosted CI) cannot sample timestamps; loading must say so.
            eprintln!("skipping: {error}");
            return Ok(());
        }
        loaded => loaded?,
    };
    let mut plain = MetalBackend::from_package(&mut package, timing(DeviceTimingMode::Off))?;
    let program = program(&timed)?;
    timed.reserve_state(StateId::ONE, StateReservation::new(32))?;
    plain.reserve_state(StateId::ONE, StateReservation::new(32))?;
    let nodes = timed.execution_graph(timed.model())?.nodes.len();
    for (tokens, added, phase) in [
        (vec![1, 2, 3, 5, 8], 5, TimedPhase::Prefill),
        (vec![1, 2, 3, 5, 8, 13], 1, TimedPhase::Decode),
    ] {
        let (ticket, output) = complete(&mut timed, &program, &tokens, added)?;
        // Separate timed passes change no result.
        let (unmeasured, expected) = complete(&mut plain, &program, &tokens, added)?;
        assert_eq!(output.logits, expected.logits);
        assert!(plain.device_timing(&unmeasured).is_none());
        let sample = timed
            .device_timing(&ticket)
            .ok_or("sampled step has a timeline")?;
        assert_eq!(sample.rows, 1);
        assert_eq!(sample.intervals.len(), 1);
        assert_eq!(sample.intervals[0].phase, phase);
        let total = sample.total_ns();
        assert!(total > 0);
        assert!(!sample.segments.is_empty() && sample.segments.len() <= nodes);
        let mut seen = BTreeSet::new();
        for segment in &sample.segments {
            assert_eq!(segment.phase, phase);
            assert!(seen.insert(segment.node), "one segment per node");
            assert!(segment.duration_ns > 0, "{segment:?}");
            assert!(
                segment.start_ns + segment.duration_ns <= total,
                "{segment:?} beyond {total}"
            );
        }
    }
    Ok(())
}

#[test]
fn a_completed_step_wakes_the_owner() -> TestResult {
    if !MetalBackend::available() {
        return Ok(());
    }
    let mut package = ModelPackage::open_with(
        default_registry()?,
        original("qwen-hybrid-tiny"),
        ModelId::ONE,
    )?;
    let mut backend = MetalBackend::from_package(&mut package, MetalConfig::default())?;
    let wakes = Arc::new(AtomicU64::new(0));
    let counter = Arc::clone(&wakes);
    backend.set_waker(Arc::new(move || {
        counter.fetch_add(1, Ordering::Relaxed);
    }));
    let program = program(&backend)?;
    backend.reserve_state(StateId::ONE, StateReservation::new(32))?;
    complete(&mut backend, &program, &[1, 2, 3], 3)?;
    // The handler runs on a Metal thread right after completion; allow it a bounded moment.
    let limit = Instant::now() + Duration::from_secs(5);
    while wakes.load(Ordering::Relaxed) == 0 {
        assert!(Instant::now() < limit, "completion never woke the owner");
        sleep(Duration::from_millis(1));
    }
    Ok(())
}

#[test]
fn a_plain_greedy_step_returns_the_logits_argmax_instead_of_logits() -> TestResult {
    if !MetalBackend::available() {
        return Ok(());
    }
    let mut package = ModelPackage::open_with(
        default_registry()?,
        original("qwen-hybrid-tiny"),
        ModelId::ONE,
    )?;
    let mut greedy = MetalBackend::from_package(&mut package, MetalConfig::default())?;
    let mut full = MetalBackend::from_package(&mut package, MetalConfig::default())?;
    let program = program(&greedy)?;
    for backend in [&mut greedy, &mut full] {
        backend.reserve_state(
            StateId::ONE,
            StateReservation::for_readout(32, OutputReadout::Logits),
        )?;
    }
    let prompt: TokenBuffer = vec![1, 2, 3, 5, 8].into();
    let inputs = || -> Result<[(ExecutionInput, usize); 2]> {
        Ok([
            (
                ExecutionInput::Prefill {
                    span: prompt.span(0..5)?,
                    readout: OutputReadout::Logits,
                },
                5,
            ),
            (
                ExecutionInput::Decode {
                    position: 5,
                    token: 13,
                },
                1,
            ),
        ])
    };
    for ((input, added), (same, _)) in inputs()?.into_iter().zip(inputs()?) {
        let (_, decided) = complete_task(&mut greedy, &program, input, added, true)?;
        let (_, expected) = complete_task(&mut full, &program, same, added, false)?;
        assert_eq!(decided.logits.len(), 0);
        assert!(expected.next_token.is_none());
        let argmax = expected
            .logits
            .iter()
            .enumerate()
            .fold(0, |best, (index, value)| {
                if value.total_cmp(&expected.logits[best]).is_gt() {
                    index
                } else {
                    best
                }
            });
        assert_eq!(decided.next_token, Some(u32::try_from(argmax)?));
    }
    Ok(())
}

#[test]
fn execution_profile_exposes_compile_report_and_kernel_dispatches() -> TestResult {
    if !MetalBackend::available() {
        return Ok(());
    }
    let mut package = ModelPackage::open_with(
        default_registry()?,
        original("qwen-hybrid-tiny"),
        ModelId::ONE,
    )?;
    let backend = MetalBackend::from_package(&mut package, MetalConfig::default())?;
    let profile = backend.execution_profile().ok_or("missing Metal profile")?;
    let report = profile
        .compile_report
        .ok_or("missing Metal CompileReport")?;
    assert!(report.total_nodes > 0);
    assert!(report.fused_regions > 0);
    assert!(report.absorbed_nodes > 0);
    assert_eq!(report.pass_trace.len(), 4);
    assert_ne!(profile.kernel_dispatches, Vec::new());
    assert!(
        profile
            .kernel_dispatches
            .iter()
            .any(|d| d.graph == "metal_forward" && d.variant == "attention_gqa")
    );
    assert!(profile.kernel_dispatches.iter().any(|d| {
        d.graph == "metal_forward"
            && d.variant == "attention_gqa"
            && d.cell.as_deref() == Some("attention.decode.gqa_vector")
            && d.framework.as_deref() == Some("msl")
            && d.source.is_some()
    }));
    assert!(profile.kernel_dispatches.iter().any(|d| {
        d.graph == "metal_forward"
            && d.op == "linear"
            && d.cell.is_some()
            && d.framework.as_deref() == Some("msl")
            && d.source.is_some()
    }));
    assert!(
        profile
            .kernel_dispatches
            .iter()
            .any(|d| d.graph == "metal_forward" && d.variant == "delta_sram_tiled")
    );
    Ok(())
}
