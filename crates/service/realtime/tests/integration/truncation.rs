use crate::support::{MockEngine, RecordedCall, silence_frames, speech_frames, test_session_id};
use infer_core::{CancelSource, FinishReason, RequestId};
use infer_realtime::{
    ClientEvent, ConversationTurn, EngineEvent, RealtimeSession, ResponseDoneReason, ServerEvent,
    SessionConfig, SessionEffects, SessionState, TALKER_FRAME_SAMPLES_24K, VadConfig,
    spoken_tokens_for_playback,
};
use std::assert_matches;

#[test]
fn spoken_token_mapping_accounts_for_preamble_and_clamps_to_emitted() {
    assert_eq!(spoken_tokens_for_playback(0, 10, 2, 8), 0);
    assert_eq!(spoken_tokens_for_playback(159, 10, 2, 8), 0);
    assert_eq!(spoken_tokens_for_playback(160, 10, 2, 8), 0);
    assert_eq!(spoken_tokens_for_playback(240, 10, 2, 8), 1);
    assert_eq!(spoken_tokens_for_playback(400, 12, 2, 10), 3);
    assert_eq!(spoken_tokens_for_playback(10_000, 7, 2, 10), 5);
}

fn emit_reply_chunks(
    session: &mut RealtimeSession,
    engine: &mut MockEngine,
    effects: &mut SessionEffects,
    request_id: RequestId,
    token_count: u32,
    frame_count: usize,
) -> infer_core::Result<()> {
    for idx in 0..token_count {
        session.on_engine_event(
            EngineEvent::TranscriptDelta {
                request_id,
                token_id: 100 + idx,
                text: format!("t{idx} "),
            },
            engine,
            effects,
        )?;
    }
    for _ in 0..frame_count {
        session.on_engine_event(
            EngineEvent::AudioFrame {
                request_id,
                pcm24k: vec![1i16; TALKER_FRAME_SAMPLES_24K],
            },
            engine,
            effects,
        )?;
    }
    Ok(())
}

fn assert_stale_events_dropped(
    session: &mut RealtimeSession,
    engine: &mut MockEngine,
    effects: &mut SessionEffects,
    request_id: RequestId,
) -> infer_core::Result<()> {
    session.on_engine_event(
        EngineEvent::TranscriptDelta {
            request_id,
            token_id: 999,
            text: "STALE".to_owned(),
        },
        engine,
        effects,
    )?;
    assert_eq!(effects.events, Vec::new());
    session.on_engine_event(
        EngineEvent::AudioFrame {
            request_id,
            pcm24k: vec![9i16; TALKER_FRAME_SAMPLES_24K],
        },
        engine,
        effects,
    )?;
    assert_eq!(effects.audio, Vec::new());
    Ok(())
}

#[test]
fn barge_in_cancels_active_reply_drops_stale_deltas_and_truncates_history() {
    let config = SessionConfig {
        vad: VadConfig {
            enabled: true,
            energy_threshold: 0.05,
            start_frames: 2,
            hangover_ms: 40, // 2 frames
        },
        talker_preamble_frames: 2,
        ..SessionConfig::default()
    };
    let (mut session, _) = RealtimeSession::new(test_session_id(), config).unwrap();
    let mut engine = MockEngine::default();
    let mut effects = SessionEffects::default();

    session
        .on_client_event(
            ClientEvent::InputText {
                text: "tell me a story".to_owned(),
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    let RecordedCall::Generate {
        request_id: req_1, ..
    } = engine.calls[0]
    else {
        panic!("expected Generate");
    };
    emit_reply_chunks(&mut session, &mut engine, &mut effects, req_1, 6, 8).unwrap();

    // Client starts speaking (barge-in!).
    let barge_audio = speech_frames(2, 6_000);
    session
        .on_audio_pcm16(&barge_audio, &mut engine, &mut effects)
        .unwrap();
    assert_eq!(effects.events, vec![ServerEvent::SpeechStarted]);
    assert_matches!(
        session.state(),
        SessionState::Interrupted { request_id, .. } if request_id == req_1
    );
    assert_eq!(
        engine.calls[1],
        RecordedCall::Cancel {
            request_id: req_1,
            source: CancelSource::Requested,
        }
    );
    assert_stale_events_dropped(&mut session, &mut engine, &mut effects, req_1).unwrap();

    session
        .on_client_event(
            ClientEvent::PlaybackPosition {
                reply_id: 1,
                played_ms: 400,
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    session
        .on_audio_pcm16(&silence_frames(2), &mut engine, &mut effects)
        .unwrap();
    assert_eq!(effects.events, vec![ServerEvent::SpeechStopped]);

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
    assert_eq!(
        effects.events,
        vec![
            ServerEvent::ResponseDone {
                reply_id: 1,
                reason: ResponseDoneReason::Interrupted,
            },
            ServerEvent::ResponseStarted { reply_id: 2 },
        ]
    );
    assert_turn_2_snapshot(
        &engine.calls[2],
        barge_audio.len() + silence_frames(2).len(),
    );
}

fn assert_turn_2_snapshot(call: &RecordedCall, expected_user_samples: usize) {
    if let RecordedCall::Generate {
        reply_id, snapshot, ..
    } = call
    {
        assert_eq!(reply_id.get(), 2);
        assert_eq!(snapshot.turns.len(), 3);
        assert_eq!(
            snapshot.turns[1],
            ConversationTurn::Assistant {
                text: "t0 t1 t2 ".to_owned(),
                token_ids: vec![100, 101, 102],
                interrupted: true,
            }
        );
        assert_matches!(
            snapshot.turns.get(2),
            Some(ConversationTurn::UserAudio { segments })
                if segments.len() == 1 && segments[0].len() == expected_user_samples
        );
    } else {
        assert_matches!(call, RecordedCall::Generate { .. });
    }
}

#[test]
fn late_playback_position_retruncates_and_zero_played_omits_reply() {
    let mut config = SessionConfig {
        talker_preamble_frames: 2,
        ..SessionConfig::default()
    };
    config.vad.enabled = false;
    let (mut session, _) = RealtimeSession::new(test_session_id(), config).unwrap();
    let mut engine = MockEngine::default();
    let mut effects = SessionEffects::default();

    session
        .on_client_event(
            ClientEvent::InputText {
                text: "first".to_owned(),
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    let req_1 = match &engine.calls[0] {
        RecordedCall::Generate { request_id, .. } => *request_id,
        other => panic!("unexpected call {other:?}"),
    };
    for idx in 0..4u32 {
        session
            .on_engine_event(
                EngineEvent::TranscriptDelta {
                    request_id: req_1,
                    token_id: 10 + idx,
                    text: format!("w{idx}"),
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
    assert_eq!(
        effects.events,
        vec![ServerEvent::ResponseDone {
            reply_id: 1,
            reason: ResponseDoneReason::Cancelled,
        }]
    );
    // Without playback.position yet, nothing of assistant turn is kept.
    assert_eq!(session.history().turns().len(), 1);

    // Late playback.position arrives before next turn commits (320ms -> 4 frames - 2 preamble = 2 tokens).
    session
        .on_client_event(
            ClientEvent::PlaybackPosition {
                reply_id: 1,
                played_ms: 320,
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    assert_eq!(session.history().turns().len(), 2);
    assert_eq!(
        session.history().turns()[1],
        ConversationTurn::Assistant {
            text: "w0w1".to_owned(),
            token_ids: vec![10, 11],
            interrupted: true,
        }
    );

    // Updating playback.position to 80ms (< preamble) drops the assistant turn again.
    session
        .on_client_event(
            ClientEvent::PlaybackPosition {
                reply_id: 1,
                played_ms: 80,
            },
            &mut engine,
            &mut effects,
        )
        .unwrap();
    assert_eq!(session.history().turns().len(), 1);
}
