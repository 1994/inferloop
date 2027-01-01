//! Host validation and real-GPU round-trip tests for CUDA execution checkpoints.
use super::super::checkpoint::{
    CudaCheckpoint, ExportPreconditions, SavedCudaSequence, SequenceExportKind,
    validate_and_stage_checkpoint, validate_export_preconditions,
};
use super::super::prefix_state::{
    HostProgramSnapshot, SerializedNarrowState, SerializedStateTensor,
};
use infer_core::{Error, ErrorCode, Result, StateId, TensorId};
use infer_executor::SequenceRecord;
use infer_ir::{MediaItem, MediaPlan, Modality, OutputReadout, TokenBuffer};
use std::collections::BTreeMap;

#[test]
fn checkpoint_serialization_round_trips_all_tensor_and_narrow_kv_variants() -> Result<()> {
    let original = HostProgramSnapshot::synthetic_for_test();
    let encoded = original.to_serialized()?;
    let json = serde_json::to_vec(&encoded).map_err(|e| Error::invalid(e.to_string()))?;
    let decoded_wire = serde_json::from_slice(&json).map_err(|e| Error::invalid(e.to_string()))?;
    let restored = HostProgramSnapshot::from_serialized(&decoded_wire)?;
    let reencoded = restored.to_serialized()?;
    assert_eq!(reencoded, encoded);
    assert_eq!(reencoded.position, 4);
    assert_eq!(reencoded.fp8.len(), 4);
    Ok(())
}

#[test]
fn checkpoint_validation_rejects_bad_schema_identity_nan_dims_and_mismatch() -> Result<()> {
    let valid_program = HostProgramSnapshot::synthetic_for_test().to_serialized()?;
    let valid_seq = SavedCudaSequence {
        capacity: 16,
        readout: OutputReadout::Logits,
        allow_speculation: false,
        session: None,
        history: vec![1, 2, 3, 4],
        hidden_bits: vec![vec![1.0_f32.to_bits(), 2.0_f32.to_bits()]],
        rotary_base: 0,
        media_prompt_len: 0,
        target: Some(valid_program.clone()),
        draft: None,
    };
    let checkpoint = CudaCheckpoint {
        schema: 1,
        identity: "model-a".to_owned(),
        sequences: BTreeMap::from([(StateId::ONE, valid_seq)]),
    };
    assert!(validate_and_stage_checkpoint(&checkpoint, "model-a", 4, 100).is_ok());

    // Wrong schema.
    let mut bad_schema = checkpoint.clone();
    bad_schema.schema = 99;
    assert_eq!(
        validate_and_stage_checkpoint(&bad_schema, "model-a", 4, 100)
            .err()
            .map(|e| e.code),
        Some(ErrorCode::InvalidInput)
    );
    // Wrong identity.
    assert_eq!(
        validate_and_stage_checkpoint(&checkpoint, "model-b", 4, 100)
            .err()
            .map(|e| e.code),
        Some(ErrorCode::InvalidInput)
    );
    // Exceeds maximum states.
    assert_eq!(
        validate_and_stage_checkpoint(&checkpoint, "model-a", 0, 100)
            .err()
            .map(|e| e.code),
        Some(ErrorCode::Capacity)
    );
    // Non-finite hidden value.
    let mut nan_hidden = checkpoint.clone();
    if let Some(seq) = nan_hidden.sequences.get_mut(&StateId::ONE) {
        seq.hidden_bits = vec![vec![f32::NAN.to_bits()]];
    }
    assert!(validate_and_stage_checkpoint(&nan_hidden, "model-a", 4, 100).is_err());

    // History/target mismatch.
    let mut bad_pos = checkpoint;
    if let Some(seq) = bad_pos.sequences.get_mut(&StateId::ONE)
        && let Some(target) = &mut seq.target
    {
        target.position = 3;
    }
    assert!(validate_and_stage_checkpoint(&bad_pos, "model-a", 4, 100).is_err());

    // Bad F32 tensor dims.
    let mut bad_dims = valid_program.clone();
    if let Some(tensors) = bad_dims.states.get_mut(&TensorId::ONE) {
        tensors[0] = SerializedStateTensor::F32 {
            bits: vec![1.0_f32.to_bits()],
            dims: vec![2, 2],
        };
    }
    assert!(HostProgramSnapshot::from_serialized(&bad_dims).is_err());

    // Bad narrow KV payload length.
    let mut bad_kv = valid_program;
    if let Some(SerializedNarrowState::NvFp4 { keys, .. }) = bad_kv.fp8.get_mut(&TensorId::new(5)?)
    {
        keys.pop();
    }
    assert!(HostProgramSnapshot::from_serialized(&bad_kv).is_err());
    Ok(())
}

#[test]
fn checkpoint_validation_rejects_media_prompt_len_past_history() -> Result<()> {
    let valid_program = HostProgramSnapshot::synthetic_for_test().to_serialized()?;
    let seq = SavedCudaSequence {
        capacity: 16,
        readout: OutputReadout::Logits,
        allow_speculation: false,
        session: None,
        history: vec![1, 2, 3, 4],
        hidden_bits: vec![vec![1.0_f32.to_bits(), 2.0_f32.to_bits()]],
        rotary_base: 0,
        media_prompt_len: 4,
        target: Some(valid_program),
        draft: None,
    };
    let at_bound = CudaCheckpoint {
        schema: 1,
        identity: "model-a".to_owned(),
        sequences: BTreeMap::from([(StateId::ONE, seq.clone())]),
    };
    assert!(validate_and_stage_checkpoint(&at_bound, "model-a", 4, 100).is_ok());

    let mut past_history = seq;
    past_history.media_prompt_len = 5;
    let invalid = CudaCheckpoint {
        schema: 1,
        identity: "model-a".to_owned(),
        sequences: BTreeMap::from([(StateId::ONE, past_history)]),
    };
    assert_eq!(
        validate_and_stage_checkpoint(&invalid, "model-a", 4, 100)
            .err()
            .map(|e| e.code),
        Some(ErrorCode::InvalidInput)
    );
    Ok(())
}

#[test]
fn checkpoint_restore_rejects_media_tagged_prefix_keys() -> Result<()> {
    let valid_program = HostProgramSnapshot::synthetic_for_test().to_serialized()?;
    let prompt = TokenBuffer::from(vec![1, 2, 3, 4]);
    let plan = MediaPlan::from_items(
        &prompt,
        [(
            MediaItem {
                modality: Modality::Image,
                pixels: vec![1.0_f32; 4].into(),
                grid: (1, 2, 2),
                span: 1..3,
            },
            "sha256:checkpoint-media-prefix",
        )],
    )?;
    for media_prompt_len in [0, 3] {
        let seq = SavedCudaSequence {
            capacity: 16,
            readout: OutputReadout::Logits,
            allow_speculation: false,
            session: None,
            history: plan.identity().to_vec(),
            hidden_bits: vec![vec![1.0_f32.to_bits(), 2.0_f32.to_bits()]],
            rotary_base: 0,
            media_prompt_len,
            target: Some(valid_program.clone()),
            draft: None,
        };
        let checkpoint = CudaCheckpoint {
            schema: 1,
            identity: "model-a".to_owned(),
            sequences: BTreeMap::from([(StateId::ONE, seq)]),
        };
        assert_eq!(
            validate_and_stage_checkpoint(&checkpoint, "model-a", 4, 100)
                .err()
                .map(|e| e.code),
            Some(ErrorCode::InvalidInput)
        );
    }
    Ok(())
}

#[test]
fn checkpoint_export_rejects_multimodal_and_media_tagged_sequences() -> Result<()> {
    let prompt = TokenBuffer::from(vec![1, 2, 3, 4]);
    let plan = MediaPlan::from_items(
        &prompt,
        [(
            MediaItem {
                modality: Modality::Image,
                pixels: vec![1.0_f32; 4].into(),
                grid: (1, 2, 2),
                span: 1..3,
            },
            "sha256:checkpoint-export-media",
        )],
    )?;
    let text_record = SequenceRecord {
        tokens: vec![1, 2, 3, 4],
        ..SequenceRecord::new(16, OutputReadout::Logits)
    };
    validate_export_preconditions(ExportPreconditions {
        record: &text_record,
        vocab_size: 100,
        media_prompt_len: 0,
        kind: SequenceExportKind::Plain,
    })?;

    let live_media = validate_export_preconditions(ExportPreconditions {
        record: &text_record,
        vocab_size: 100,
        media_prompt_len: 0,
        kind: SequenceExportKind::LiveMedia,
    })
    .err()
    .map(|e| e.code);
    assert_eq!(live_media, Some(ErrorCode::Unsupported));

    let post_prefill_media = validate_export_preconditions(ExportPreconditions {
        record: &text_record,
        vocab_size: 100,
        media_prompt_len: 3,
        kind: SequenceExportKind::Plain,
    })
    .err()
    .map(|e| e.code);
    assert_eq!(post_prefill_media, Some(ErrorCode::Unsupported));

    // 1D media prefix reuse can leave `media` None and `media_prompt_len == 0` while still
    // carrying media-tagged prefix keys in `record.tokens`.
    let tagged_history = SequenceRecord {
        tokens: plan.identity().to_vec(),
        ..SequenceRecord::new(16, OutputReadout::Logits)
    };
    let reused_media_prefix = validate_export_preconditions(ExportPreconditions {
        record: &tagged_history,
        vocab_size: 100,
        media_prompt_len: 0,
        kind: SequenceExportKind::Plain,
    })
    .err()
    .map(|e| e.code);
    assert_eq!(reused_media_prefix, Some(ErrorCode::Unsupported));

    let draft_ring = validate_export_preconditions(ExportPreconditions {
        record: &text_record,
        vocab_size: 100,
        media_prompt_len: 0,
        kind: SequenceExportKind::DraftRing,
    })
    .err()
    .map(|e| e.code);
    assert_eq!(draft_ring, Some(ErrorCode::Unsupported));

    let poisoned = validate_export_preconditions(ExportPreconditions {
        record: &text_record,
        vocab_size: 100,
        media_prompt_len: 0,
        kind: SequenceExportKind::Poisoned,
    })
    .err()
    .map(|e| e.code);
    assert_eq!(poisoned, Some(ErrorCode::Invariant));

    let corrupt_oov = SequenceRecord {
        tokens: vec![1, 100],
        ..SequenceRecord::new(16, OutputReadout::Logits)
    };
    let corrupt = validate_export_preconditions(ExportPreconditions {
        record: &corrupt_oov,
        vocab_size: 100,
        media_prompt_len: 0,
        kind: SequenceExportKind::Plain,
    })
    .err()
    .map(|e| e.code);
    assert_eq!(corrupt, Some(ErrorCode::Invariant));
    Ok(())
}

#[cfg(feature = "cuda")]
mod gpu {
    use super::super::super::CudaBackend;
    use crate::AttentionProfile;
    use crate::constants::MAX_POOL_SLOTS;
    use crate::device::{ColdPath, CudaDevice};
    use crate::loading::{LoadOptions, LoadedModel};
    use infer_core::{
        DecisionId, Error, ErrorCode, ModelId, ProgramId, RequestId, Result, StateId, StepId,
    };
    use infer_ir::{
        CostEstimate, ExecutionInput, ExecutionProgram, ExecutionRole, ExecutionTask,
        OutputReadout, PlannedWork, Sampling, StepPlan, TaskOutput, TokenBuffer,
    };
    use infer_model_providers::default_registry;
    use infer_spi::{BackendFeature, BackendProvider, StateReservation, media::MediaLimits};
    use std::env::var;
    use std::slice::from_ref;
    use std::sync::Arc;

    const PROMPT: [u32; 6] = [101, 202, 303, 404, 505, 606];
    const CAPACITY: usize = 64;
    const DECODE_STEPS: usize = 3;

    fn backend() -> Result<CudaBackend> {
        backend_with_depth(0)
    }

    fn backend_with_depth(mtp_depth: usize) -> Result<CudaBackend> {
        CudaDevice::enable_kernel_cache()?;
        let loaded = LoadedModel::open(
            default_registry()?,
            CudaDevice::new(0)?,
            var("INFER_TEST_MODEL").map_err(|error| Error::invalid(error.to_string()))?,
            ModelId::ONE,
            LoadOptions {
                prefill_width: 0,
                mtp_depth,
                autotune: false,
                attention_profile: AttentionProfile::Canonical,
                media: MediaLimits::NONE,
                ..LoadOptions::with_machine_table()
            },
        )?;
        let budget = loaded
            .device()
            .allocatable_memory_bytes(ColdPath::for_test())?
            .saturating_sub(loaded.device().profile()?.device_headroom_bytes())
            .saturating_sub(loaded.shared_scratch_bytes()?);
        let backend = CudaBackend::new_automatic(loaded, budget, MAX_POOL_SLOTS)?;
        backend.with_pool_captured()
    }

    fn run_one(
        backend: &mut CudaBackend,
        program: &ExecutionProgram,
        step_id: u64,
        role: ExecutionRole,
        task: ExecutionTask,
    ) -> Result<Vec<f32>> {
        let outputs = run_step(backend, program, step_id, role, &[task])?;
        Ok(outputs[0].output.logits.clone())
    }

    fn run_step(
        backend: &mut CudaBackend,
        program: &ExecutionProgram,
        step_id: u64,
        role: ExecutionRole,
        tasks: &[ExecutionTask],
    ) -> Result<Vec<TaskOutput>> {
        let work = tasks
            .iter()
            .map(|task| PlannedWork {
                request: task.request,
                state: task.state,
                token_count: task.tokens.len().saturating_sub(match &task.tokens {
                    ExecutionInput::Prefill { .. }
                    | ExecutionInput::Full(_)
                    | ExecutionInput::LinkRows { .. } => 0,
                    ExecutionInput::Decode { position, .. } => *position,
                }),
                role,
            })
            .collect();
        let plan = StepPlan {
            id: StepId::new(step_id)?,
            decision: DecisionId::ONE,
            program: program.id,
            role,
            work,
            cost: CostEstimate {
                gpu_us: 0,
                workspace_bytes: 0,
                num_gpu_blocks: 0,
                logical_pages: 0,
                state_bytes: 0,
                transfer_us: 0,
                encoder_us: 0,
            },
            graph: None,
            quantum_overrun: false,
            stage: infer_core::StageId::ONE,
        };
        let mut ticket = backend.submit(program, &Arc::new(plan), tasks)?;
        loop {
            if let Some(done) = backend.poll(&mut ticket)? {
                return Ok(done);
            }
        }
    }

    fn argmax(logits: &[f32]) -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .and_then(|(index, _)| u32::try_from(index).ok())
            .unwrap_or(0)
    }

    /// An unsampled first-stage text task of the test's one request.
    fn task(tokens: ExecutionInput, generated_tokens: usize) -> ExecutionTask {
        ExecutionTask {
            next_prefix: None,
            generated_tokens,
            plain_greedy: false,
            publish_prefix: None,
            request: RequestId::ONE,
            state: StateId::ONE,
            tokens,
            sampling: None,
            media: None,
            stage: infer_core::StageId::ONE,
        }
    }

    fn exercise_readout(backend: &mut CudaBackend, readout: OutputReadout) -> Result<()> {
        let program = backend.compile(ProgramId::ONE)?;
        let state = StateId::ONE;
        backend.reserve_state(
            state,
            StateReservation {
                capacity_tokens: CAPACITY,
                readout,
                session: None,
                media: None,
                stage: infer_core::StageId::ONE,
            },
        )?;
        let prompt = TokenBuffer::from(PROMPT.to_vec());
        let prefill = task(
            ExecutionInput::Prefill {
                span: prompt.span(0..PROMPT.len())?,
                readout,
            },
            0,
        );
        let initial = run_one(backend, &program, 1, ExecutionRole::Prefill, prefill)?;
        let snapshot = backend
            .capture_execution_state()?
            .ok_or_else(|| Error::invariant("checkpoint payload missing"))?;

        let mut expected = Vec::with_capacity(DECODE_STEPS);
        let mut next = argmax(&initial);
        for step in 0..DECODE_STEPS {
            let logits = run_one(
                backend,
                &program,
                u64::try_from(step + 2).unwrap_or(2),
                ExecutionRole::Decode,
                ExecutionTask {
                    next_prefix: None,
                    generated_tokens: step + 1,
                    plain_greedy: false,
                    publish_prefix: None,
                    request: RequestId::ONE,
                    state,
                    tokens: ExecutionInput::Decode {
                        token: next,
                        position: PROMPT.len() + step,
                    },
                    sampling: None,
                    media: None,
                    stage: infer_core::StageId::ONE,
                },
            )?;
            next = argmax(&logits);
            expected.push(logits);
        }

        // Corrupt restore must fail without perturbing live state.
        let corrupt = backend.restore_execution_state(Some(b"{not-valid-json"));
        assert_eq!(corrupt.err().map(|e| e.code), Some(ErrorCode::InvalidInput));
        backend.validate_state_ownership(from_ref(&(
            state,
            CAPACITY,
            PROMPT.len() + DECODE_STEPS,
        )))?;

        // Valid restore returns state to PROMPT.len() and reproduces bit-identical logits.
        backend.restore_execution_state(Some(&snapshot))?;
        backend.validate_state_ownership(from_ref(&(state, CAPACITY, PROMPT.len())))?;

        let mut replayed = argmax(&initial);
        for (step, want) in expected.iter().enumerate() {
            let got = run_one(
                backend,
                &program,
                u64::try_from(step + 10).unwrap_or(10),
                ExecutionRole::Decode,
                ExecutionTask {
                    next_prefix: None,
                    generated_tokens: step + 1,
                    plain_greedy: false,
                    publish_prefix: None,
                    request: RequestId::ONE,
                    state,
                    tokens: ExecutionInput::Decode {
                        token: replayed,
                        position: PROMPT.len() + step,
                    },
                    sampling: None,
                    media: None,
                    stage: infer_core::StageId::ONE,
                },
            )?;
            assert_eq!(got.len(), want.len());
            for (index, (a, b)) in got.iter().zip(want).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "readout={readout:?} step={step} idx={index}: {a} != {b}"
                );
            }
            replayed = argmax(&got);
        }
        backend.release_state(state)?;
        backend.validate_state_ownership(&[])
    }

    #[test]
    #[ignore = "cuda-model: requires CUDA device and INFER_TEST_MODEL"]
    fn cuda_backend_checkpoint_round_trip_matches_decode_bit_for_bit() -> Result<()> {
        let mut backend = backend()?;
        assert!(
            backend
                .description()
                .features
                .implements(BackendFeature::ControlCheckpoint)
        );
        let empty = backend
            .capture_execution_state()?
            .ok_or_else(|| Error::invariant("empty checkpoint payload missing"))?;
        assert!(backend.restore_execution_state(Some(b"bad")).is_err());
        backend.restore_execution_state(Some(&empty))?;
        exercise_readout(&mut backend, OutputReadout::Logits)?;
        exercise_readout(&mut backend, OutputReadout::Full)?;
        Ok(())
    }

    /// One pooled sequence's decode cursor: the next input token and its position.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct Cursor {
        request: RequestId,
        state: StateId,
        token: u32,
        position: usize,
        generated: usize,
    }

    /// Run one pooled plain-greedy decode step over `cursors`, advancing each by its decided
    /// tokens (accepted drafts, then the next token), and return them.
    fn speculate(
        backend: &mut CudaBackend,
        program: &ExecutionProgram,
        step_id: u64,
        cursors: &mut [Cursor],
    ) -> Result<Vec<Vec<u32>>> {
        let tasks: Vec<_> = cursors
            .iter()
            .map(|cursor| ExecutionTask {
                next_prefix: None,
                generated_tokens: cursor.generated,
                plain_greedy: true,
                publish_prefix: None,
                request: cursor.request,
                state: cursor.state,
                tokens: ExecutionInput::Decode {
                    token: cursor.token,
                    position: cursor.position,
                },
                sampling: Some(Sampling::default()),
                media: None,
                stage: infer_core::StageId::ONE,
            })
            .collect();
        let outputs = run_step(backend, program, step_id, ExecutionRole::Decode, &tasks)?;
        let mut decided = Vec::with_capacity(cursors.len());
        for cursor in cursors.iter_mut() {
            let output = &outputs
                .iter()
                .find(|output| output.request == cursor.request)
                .ok_or_else(|| Error::invariant("pooled decode output missing"))?
                .output;
            let mut tokens = output.tokens.clone();
            tokens.push(output.next_token.unwrap_or_else(|| argmax(&output.logits)));
            cursor.position += tokens.len();
            cursor.generated += tokens.len();
            cursor.token = *tokens
                .last()
                .ok_or_else(|| Error::invariant("no decided token"))?;
            decided.push(tokens);
        }
        Ok(decided)
    }

    /// A pooled MTP verification defers recurrent commits as replay records; a checkpoint taken
    /// between decode steps folds them, and decoding resumed from it matches the live run.
    #[test]
    #[ignore = "cuda-model: requires CUDA device and an MTP INFER_TEST_MODEL"]
    fn pooled_mtp_checkpoint_after_decode_resumes_identically() -> Result<()> {
        const POOLED_STEPS: usize = 3;
        // Several KV pages: a restored slot must lease all of them, not only its first.
        const LONG_PROMPT: usize = 100;
        const LONG_CAPACITY: usize = 192;
        let mut backend = backend_with_depth(2)?;
        let program = backend.compile(ProgramId::ONE)?;
        let mut cursors = Vec::with_capacity(2);
        for index in 0..2_u64 {
            let state = StateId::new(index + 1)?;
            let request = RequestId::new(index + 1)?;
            backend.reserve_state(
                state,
                StateReservation {
                    capacity_tokens: LONG_CAPACITY,
                    readout: OutputReadout::Logits,
                    session: None,
                    media: None,
                    stage: infer_core::StageId::ONE,
                },
            )?;
            let prompt = TokenBuffer::from(
                PROMPT
                    .iter()
                    .cycle()
                    .take(LONG_PROMPT)
                    .map(|t| t + u32::try_from(index).unwrap_or(0))
                    .collect::<Vec<_>>(),
            );
            let logits = run_one(
                &mut backend,
                &program,
                index + 1,
                ExecutionRole::Prefill,
                ExecutionTask {
                    next_prefix: None,
                    generated_tokens: 0,
                    plain_greedy: true,
                    publish_prefix: None,
                    request,
                    state,
                    tokens: ExecutionInput::Prefill {
                        span: prompt.span(0..LONG_PROMPT)?,
                        readout: OutputReadout::Logits,
                    },
                    sampling: Some(Sampling::default()),
                    media: None,
                    stage: infer_core::StageId::ONE,
                },
            )?;
            cursors.push(Cursor {
                request,
                state,
                token: argmax(&logits),
                position: LONG_PROMPT,
                generated: 1,
            });
        }
        for step in 0..POOLED_STEPS {
            speculate(&mut backend, &program, 10 + step as u64, &mut cursors)?;
        }
        let snapshot = backend
            .capture_execution_state()?
            .ok_or_else(|| Error::invariant("checkpoint payload missing"))?;
        let saved = cursors.clone();
        // The measured draft depth is no part of a checkpoint.
        backend.ready.as_mut().unwrap().pace.forget();
        let mut expected = Vec::with_capacity(POOLED_STEPS);
        for step in 0..POOLED_STEPS {
            expected.push(speculate(
                &mut backend,
                &program,
                20 + step as u64,
                &mut cursors,
            )?);
        }
        backend.restore_execution_state(Some(&snapshot))?;
        backend.ready.as_mut().unwrap().pace.forget();
        let mut resumed = saved;
        for (step, want) in expected.iter().enumerate() {
            let got = speculate(&mut backend, &program, 30 + step as u64, &mut resumed)?;
            assert_eq!(&got, want, "resumed pooled step {step}");
        }
        assert_eq!(resumed, cursors);
        for cursor in &cursors {
            backend.release_state(cursor.state)?;
        }
        backend.validate_state_ownership(&[])
    }
}
