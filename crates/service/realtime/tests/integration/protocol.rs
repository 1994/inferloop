use infer_realtime::{
    AudioOutFrame, ClientEvent, GenerationOptions, ReplyId, ResponseDoneReason, ServerEvent,
    VadPatch, decode_pcm16_le_into,
};

#[test]
fn client_events_round_trip_with_expected_type_tags() {
    let cases = [
        (
            ClientEvent::SessionConfigure {
                speaker: Some("aiden".to_owned()),
                turn_detection: Some(false),
                vad: Some(VadPatch {
                    energy_threshold: Some(0.03),
                    start_frames: Some(4),
                    hangover_ms: Some(400),
                }),
                generation: Some(GenerationOptions {
                    max_tokens: 512,
                    temperature: Some(0.7),
                    top_p: Some(0.9),
                    top_k: Some(40),
                    seed: Some(99),
                }),
            },
            "session.configure",
        ),
        (ClientEvent::InputCommit, "input.commit"),
        (
            ClientEvent::InputText {
                text: "hello omni".to_owned(),
            },
            "input.text",
        ),
        (ClientEvent::ResponseCancel, "response.cancel"),
        (
            ClientEvent::PlaybackPosition {
                reply_id: 2,
                played_ms: 480,
            },
            "playback.position",
        ),
    ];

    for (event, expected_type) in cases {
        let json = serde_json::to_string(&event).unwrap();
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(value["type"].as_str(), Some(expected_type));
        let decoded: ClientEvent = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, event);
    }
}

#[test]
fn server_events_round_trip_with_expected_type_tags() {
    let cases = [
        (
            ServerEvent::SessionReady {
                session_id: "7".to_owned(),
                input_sample_rate_hz: 16_000,
                output_sample_rate_hz: 24_000,
                frame_duration_ms: 80,
            },
            "session.ready",
        ),
        (ServerEvent::SpeechStarted, "speech.started"),
        (ServerEvent::SpeechStopped, "speech.stopped"),
        (
            ServerEvent::ResponseStarted { reply_id: 1 },
            "response.started",
        ),
        (
            ServerEvent::TranscriptDelta {
                reply_id: 1,
                delta: "hi".to_owned(),
            },
            "transcript.delta",
        ),
        (
            ServerEvent::ResponseDone {
                reply_id: 1,
                reason: ResponseDoneReason::Interrupted,
            },
            "response.done",
        ),
        (
            ServerEvent::Error {
                code: "invalid_input".to_owned(),
                message: "bad".to_owned(),
            },
            "error",
        ),
    ];

    for (event, expected_type) in cases {
        let json = serde_json::to_string(&event).unwrap();
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(value["type"].as_str(), Some(expected_type));
        let decoded: ServerEvent = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, event);
    }
}

#[test]
fn outbound_audio_frame_and_pcm16_decode_validate_framing() {
    let frame = AudioOutFrame {
        reply_id: ReplyId::new(3).unwrap(),
        frame_seq: 42,
        pcm24k: vec![-32_768, -1, 0, 123, 32_767],
    };
    let wire = frame.to_bytes();
    assert_eq!(wire.len(), 8 + frame.pcm24k.len() * 2);
    let decoded = AudioOutFrame::decode(&wire).unwrap();
    assert_eq!(decoded, frame);

    let mut samples = Vec::new();
    decode_pcm16_le_into(&wire[8..], &mut samples).unwrap();
    assert_eq!(samples, frame.pcm24k);

    // Reject odd PCM byte length, zero reply_id, and truncated header.
    assert!(decode_pcm16_le_into(&[1, 2, 3], &mut samples).is_err());
    assert!(AudioOutFrame::decode(&[0; 7]).is_err());
    assert!(AudioOutFrame::decode(&[0; 10]).is_err());
}
