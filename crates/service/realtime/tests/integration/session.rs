use crate::support::{MockEngine, RecordedCall, silence_frames, speech_frames, test_session_id};
use infer_core::{CancelSource, FinishReason, RequestId};
use infer_realtime::{
    ClientEvent, ConversationTurn, EngineEvent, RealtimeSession, ResponseDoneReason, ServerEvent,
    SessionConfig, SessionEffects, SessionState, TALKER_FRAME_SAMPLES_24K, VadConfig,
    WINDOW_SAMPLES_16K,
};

fn extend_segments_id(call: &RecordedCall, expected_count: usize) -> RequestId {
    match call {
        RecordedCall::Extend {
            request_id,
            snapshot,
        } => {
            assert_eq!(snapshot.turns.len(), 1);
            assert!(matches!(
                snapshot.turns.first(),
                Some(ConversationTurn::UserAudio { segments }) if segments.len() == expected_count
            ));
            *request_id
        }
        other => {
            assert!(
                matches!(other, RecordedCall::Extend { .. }),
                "expected Extend, got {other:?}"
            );
            RequestId::ONE
        }
    }
}

fn generate_lengths_id(call: &RecordedCall, expected: &[usize]) -> RequestId {
    if let RecordedCall::Generate {
        request_id,
        reply_id,
        snapshot,
        speaker,
        ..
    } = call
    {
        assert_eq!(reply_id.get(), 1);
        assert_eq!(speaker, "chelsie");
        let lens: Vec<_> = match snapshot.turns.first() {
            Some(ConversationTurn::UserAudio { segments }) => {
                segments.iter().map(|s| s.len()).collect()
            }
            _ => Vec::new(),
        };
        assert_eq!(lens, expected);
        return *request_id;
    }
    assert!(
        matches!(call, RecordedCall::Generate { .. }),
        "expected Generate, got {call:?}"
    );
    RequestId::ONE
}

fn assert_reply_streams_to_done(
    session: &mut RealtimeSession,
    engine: &mut MockEngine,
    effects: &mut SessionEffects,
    gen_id: RequestId,
) {
    assert!(
        session
            .on_engine_event(
                EngineEvent::TranscriptDelta {
                    request_id: gen_id,
                    token_id: 11,
                    text: "hello".to_owned(),
                },
                engine,
                effects,
            )
            .is_ok()
    );
    assert_eq!(
        effects.events,
        vec![ServerEvent::TranscriptDelta {
            reply_id: 1,
            delta: "hello".to_owned(),
        }]
    );
    assert!(
        session
            .on_engine_event(
                EngineEvent::AudioFrame {
                    request_id: gen_id,
                    pcm24k: vec![7i16; TALKER_FRAME_SAMPLES_24K],
                },
                engine,
                effects,
            )
            .is_ok()
    );
    assert_eq!(effects.audio.len(), 1);
    assert_eq!(effects.audio[0].reply_id.get(), 1);
    assert_eq!(effects.audio[0].frame_seq, 0);
    assert!(
        session
            .on_engine_event(
                EngineEvent::TurnFinished {
                    request_id: gen_id,
                    reason: FinishReason::Completed,
                },
                engine,
                effects,
            )
            .is_ok()
    );
    assert_eq!(
        effects.events,
        vec![ServerEvent::ResponseDone {
            reply_id: 1,
            reason: ResponseDoneReason::Completed,
        }]
    );
}

#[test]
fn manual_commit_mode_extends_per_8s_window_and_commits_segments() {
    let mut config = SessionConfig::default();
    config.vad.enabled = false;
    let (mut session, ready) = RealtimeSession::new(test_session_id(), config).unwrap();
    assert!(matches!(ready, ServerEvent::SessionReady { .. }));

    let mut engine = MockEngine::default();
    let mut effects = SessionEffects::default();

    session
        .on_audio_pcm16(&vec![100i16; WINDOW_SAMPLES_16K], &mut engine, &mut effects)
        .unwrap();
    assert_eq!(effects.events, Vec::new());
    let extend_1 = extend_segments_id(&engine.calls[0], 1);

    session
        .on_audio_pcm16(&vec![200i16; WINDOW_SAMPLES_16K], &mut engine, &mut effects)
        .unwrap();
    // In-flight Extend is NOT cancelled when the next window arrives; runtime prefix convergence reuses it.
    let extend_2 = extend_segments_id(&engine.calls[1], 2);
    session
        .on_engine_event(
            EngineEvent::ExtendFinished {
                request_id: extend_1,
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    session
        .on_engine_event(
            EngineEvent::ExtendFinished {
                request_id: extend_2,
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();

    session
        .on_audio_pcm16(
            &vec![300i16; WINDOW_SAMPLES_16K / 2],
            &mut engine,
            &mut effects,
        )
        .unwrap();
    session
        .on_client_event(ClientEvent::InputCommit, &mut engine, &mut effects)
        .unwrap();
    assert_eq!(
        effects.events,
        vec![ServerEvent::ResponseStarted { reply_id: 1 }]
    );
    let gen_id = generate_lengths_id(
        &engine.calls[2],
        &[
            WINDOW_SAMPLES_16K,
            WINDOW_SAMPLES_16K,
            WINDOW_SAMPLES_16K / 2,
        ],
    );
    assert_reply_streams_to_done(&mut session, &mut engine, &mut effects, gen_id);
    assert_eq!(session.state(), SessionState::Listening);
}

#[test]
fn vad_mode_auto_commits_and_reconfigures_speaker_across_turns() {
    let config = SessionConfig {
        vad: VadConfig {
            enabled: true,
            energy_threshold: 0.05,
            start_frames: 2,
            hangover_ms: 60, // 3 frames
        },
        ..SessionConfig::default()
    };
    let (mut session, _) = RealtimeSession::new(test_session_id(), config).unwrap();
    let mut engine = MockEngine::default();
    let mut effects = SessionEffects::default();

    session
        .on_audio_pcm16(&speech_frames(5, 5_000), &mut engine, &mut effects)
        .unwrap();
    assert_eq!(effects.events, vec![ServerEvent::SpeechStarted]);

    session
        .on_audio_pcm16(&silence_frames(3), &mut engine, &mut effects)
        .unwrap();
    assert_eq!(
        effects.events,
        vec![
            ServerEvent::SpeechStopped,
            ServerEvent::ResponseStarted { reply_id: 1 },
        ]
    );
    let gen_1 = match &engine.calls[0] {
        RecordedCall::Generate { request_id, .. } => *request_id,
        other => panic!("unexpected call {other:?}"),
    };
    session
        .on_engine_event(
            EngineEvent::TranscriptDelta {
                request_id: gen_1,
                token_id: 5,
                text: "ok".to_owned(),
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    session
        .on_engine_event(
            EngineEvent::TurnFinished {
                request_id: gen_1,
                reason: FinishReason::Completed,
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();

    // Reconfigure speaker for Turn 2 and send text turn.
    session
        .on_client_event(
            ClientEvent::SessionConfigure {
                speaker: Some("aiden".to_owned()),
                turn_detection: None,
                vad: None,
                generation: None,
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    session
        .on_client_event(
            ClientEvent::InputText {
                text: "follow up".to_owned(),
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    match &engine.calls[1] {
        RecordedCall::Generate {
            reply_id,
            snapshot,
            speaker,
            ..
        } => {
            assert_eq!(reply_id.get(), 2);
            assert_eq!(speaker, "aiden");
            assert_eq!(snapshot.turns.len(), 3);
            assert!(matches!(
                snapshot.turns[0],
                ConversationTurn::UserAudio { .. }
            ));
            assert!(matches!(
                snapshot.turns[1],
                ConversationTurn::Assistant { .. }
            ));
            assert_eq!(
                snapshot.turns[2],
                ConversationTurn::UserText("follow up".to_owned())
            );
        }
        other => panic!("unexpected call {other:?}"),
    }
}

#[test]
fn disconnect_cancels_active_generate_and_extend_and_capacity_rejects_oversize_turn() {
    let mut config = SessionConfig {
        max_turn_audio_samples: 1_000,
        ..SessionConfig::default()
    };
    config.vad.enabled = false;
    let (mut session, _) = RealtimeSession::new(test_session_id(), config).unwrap();
    let mut engine = MockEngine::default();
    let mut effects = SessionEffects::default();

    session
        .on_audio_pcm16(&[10i16; 1_001], &mut engine, &mut effects)
        .unwrap();
    assert!(matches!(
        &effects.events[0],
        ServerEvent::Error { code, .. } if code == "capacity"
    ));

    session
        .on_client_event(
            ClientEvent::InputText {
                text: "hi".to_owned(),
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    let req_id = match &engine.calls[0] {
        RecordedCall::Generate { request_id, .. } => *request_id,
        other => panic!("unexpected call {other:?}"),
    };
    session.on_disconnect(&mut engine).unwrap();
    assert!(matches!(
        &engine.calls[1],
        RecordedCall::Cancel { request_id, source: CancelSource::ClientDisconnected }
            if *request_id == req_id
    ));
}

#[test]
fn extend_requests_complete_without_cancellation_across_windows_and_commit() {
    let mut config = SessionConfig::default();
    config.vad.enabled = false;
    let (mut session, _) = RealtimeSession::new(test_session_id(), config).unwrap();
    let mut engine = MockEngine::default();
    let mut effects = SessionEffects::default();

    session
        .on_audio_pcm16(&vec![100i16; WINDOW_SAMPLES_16K], &mut engine, &mut effects)
        .unwrap();
    let extend_1 = extend_segments_id(&engine.calls[0], 1);
    session
        .on_audio_pcm16(&vec![200i16; WINDOW_SAMPLES_16K], &mut engine, &mut effects)
        .unwrap();
    let extend_2 = extend_segments_id(&engine.calls[1], 2);
    session
        .on_client_event(ClientEvent::InputCommit, &mut engine, &mut effects)
        .unwrap();
    assert!(matches!(engine.calls[2], RecordedCall::Generate { .. }));
    assert!(
        engine
            .calls
            .iter()
            .all(|call| !matches!(call, RecordedCall::Cancel { .. })),
        "in-flight Extend must not be cancelled across windows or commit"
    );

    // Disconnect cancels still-pending Extend requests (extend_1 and extend_2) plus Generate.
    session
        .on_engine_event(
            EngineEvent::ExtendFinished {
                request_id: extend_1,
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    session.on_disconnect(&mut engine).unwrap();
    assert!(engine.calls.iter().any(|call| matches!(
        call,
        RecordedCall::Cancel {
            request_id,
            source: CancelSource::ClientDisconnected
        } if *request_id == extend_2
    )));
    assert!(engine.calls.iter().all(|call| !matches!(
        call,
        RecordedCall::Cancel {
            request_id,
            ..
        } if *request_id == extend_1
    )));
}

#[test]
fn interrupted_reply_error_still_commits_pending_user_speech() {
    let config = SessionConfig {
        vad: VadConfig {
            enabled: true,
            energy_threshold: 0.05,
            start_frames: 2,
            hangover_ms: 40,
        },
        ..SessionConfig::default()
    };
    let (mut session, _) = RealtimeSession::new(test_session_id(), config).unwrap();
    let mut engine = MockEngine::default();
    let mut effects = SessionEffects::default();

    session
        .on_client_event(
            ClientEvent::InputText {
                text: "initial".to_owned(),
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    let req_1 = match &engine.calls[0] {
        RecordedCall::Generate { request_id, .. } => *request_id,
        other => panic!("unexpected call {other:?}"),
    };

    // Barge-in speech followed by silence marks pending_commit_after_interrupt = true.
    session
        .on_audio_pcm16(&speech_frames(2, 6_000), &mut engine, &mut effects)
        .unwrap();
    session
        .on_audio_pcm16(&silence_frames(2), &mut engine, &mut effects)
        .unwrap();
    assert!(matches!(
        engine.calls[1],
        RecordedCall::Cancel { request_id, source: CancelSource::Requested } if request_id == req_1
    ));

    // Active interrupted reply fails instead of returning TurnFinished.
    session
        .on_engine_event(
            EngineEvent::Error {
                request_id: req_1,
                message: "simulated backend failure".to_owned(),
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    assert!(effects.events.iter().any(|e| matches!(
        e,
        ServerEvent::ResponseDone {
            reply_id: 1,
            reason: ResponseDoneReason::Failed,
        }
    )));
    assert!(
        effects
            .events
            .iter()
            .any(|e| matches!(e, ServerEvent::ResponseStarted { reply_id: 2 }))
    );
    assert!(matches!(
        engine.calls.get(2),
        Some(RecordedCall::Generate { reply_id, .. }) if reply_id.get() == 2
    ));
}

#[test]
fn empty_text_delta_preserves_token_frame_alignment_for_truncation() {
    let config = SessionConfig {
        vad: VadConfig {
            enabled: false,
            ..VadConfig::default()
        },
        ..SessionConfig::default()
    };
    let (mut session, _) = RealtimeSession::new(test_session_id(), config).unwrap();
    let mut engine = MockEngine::default();
    let mut effects = SessionEffects::default();

    session
        .on_client_event(
            ClientEvent::InputText {
                text: "count".to_owned(),
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    let req_1 = match engine.calls[0] {
        RecordedCall::Generate { request_id, .. } => request_id,
        ref other => panic!("expected Generate, got {other:?}"),
    };

    // Token 10 is an incomplete UTF-8 lead byte producing an empty string delta.
    for (token_id, text) in [(10, ""), (11, "a"), (12, "b"), (13, "c")] {
        session
            .on_engine_event(
                EngineEvent::TranscriptDelta {
                    request_id: req_1,
                    token_id,
                    text: text.to_owned(),
                },
                &mut engine,
                &mut effects,
            )
            .unwrap();
        if text.is_empty() {
            assert!(
                effects.events.is_empty(),
                "empty UTF-8 lead delta must not be emitted to clients"
            );
        } else {
            assert_eq!(effects.events.len(), 1);
        }
        session
            .on_engine_event(
                EngineEvent::AudioFrame {
                    request_id: req_1,
                    pcm24k: vec![0; TALKER_FRAME_SAMPLES_24K],
                },
                &mut engine,
                &mut effects,
            )
            .unwrap();
    }

    // 240 ms = 3 frames (tokens 10, 11, 12 retained; token 13 dropped).
    session
        .on_client_event(
            ClientEvent::PlaybackPosition {
                reply_id: 1,
                played_ms: 240,
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    session
        .on_client_event(ClientEvent::ResponseCancel, &mut engine, &mut effects)
        .unwrap();
    session
        .on_engine_event(
            EngineEvent::TurnFinished {
                request_id: req_1,
                reason: FinishReason::Cancelled,
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();

    match session.history().turns().last() {
        Some(ConversationTurn::Assistant {
            text,
            token_ids,
            interrupted,
        }) => {
            assert!(*interrupted);
            assert_eq!(token_ids, &[10, 11, 12]);
            assert_eq!(text, "ab");
        }
        other => panic!("expected truncated Assistant turn, got {other:?}"),
    }
}

#[test]
fn vad_barge_in_truncates_previous_reply_and_recomputes_next_turn() {
    let config = SessionConfig {
        vad: VadConfig {
            enabled: true,
            start_frames: 2,
            hangover_ms: 40,
            ..VadConfig::default()
        },
        ..SessionConfig::default()
    };
    let (mut session, _) = RealtimeSession::new(test_session_id(), config).unwrap();
    let mut engine = MockEngine::default();
    let mut effects = SessionEffects::default();

    session
        .on_client_event(
            ClientEvent::InputText {
                text: "list fruits".to_owned(),
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    let req_1 = match engine.calls[0] {
        RecordedCall::Generate { request_id, .. } => request_id,
        ref other => panic!("expected Generate, got {other:?}"),
    };

    for (token_id, text) in [(1, "apple"), (2, " banana"), (3, " cherry"), (4, " date")] {
        session
            .on_engine_event(
                EngineEvent::TranscriptDelta {
                    request_id: req_1,
                    token_id,
                    text: text.to_owned(),
                },
                &mut engine,
                &mut effects,
            )
            .unwrap();
        session
            .on_engine_event(
                EngineEvent::AudioFrame {
                    request_id: req_1,
                    pcm24k: vec![0; TALKER_FRAME_SAMPLES_24K],
                },
                &mut engine,
                &mut effects,
            )
            .unwrap();
    }

    // Barge in with speech, report playback at 160 ms (2 frames), then stop speaking.
    session
        .on_audio_pcm16(&speech_frames(3, 6_000), &mut engine, &mut effects)
        .unwrap();
    assert!(matches!(session.state(), SessionState::Interrupted { .. }));
    session
        .on_client_event(
            ClientEvent::PlaybackPosition {
                reply_id: 1,
                played_ms: 160,
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    session
        .on_audio_pcm16(&silence_frames(2), &mut engine, &mut effects)
        .unwrap();
    session
        .on_engine_event(
            EngineEvent::TurnFinished {
                request_id: req_1,
                reason: FinishReason::Cancelled,
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();

    match engine.calls.get(2) {
        Some(RecordedCall::Generate {
            reply_id, snapshot, ..
        }) => {
            assert_eq!(reply_id.get(), 2);
            assert_eq!(snapshot.turns.len(), 3);
            assert!(matches!(
                &snapshot.turns[1],
                ConversationTurn::Assistant {
                    text,
                    token_ids,
                    interrupted: true,
                } if text == "apple banana" && token_ids == &[1, 2]
            ));
            assert!(matches!(
                &snapshot.turns[2],
                ConversationTurn::UserAudio { .. }
            ));
        }
        other => panic!("expected Generate reply 2 with truncated history, got {other:?}"),
    }
}
