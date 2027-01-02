use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use futures_util::{SinkExt, StreamExt};
use infer_core::{
    CancelSource, Error, FinishReason, IdAllocator, ModelId, RequestId, Result, SessionId,
};
use infer_frontdoor::{FrontdoorServer, OmniSessionBackend, RuntimeHandle};
use infer_ir::PrecisionPlan;
use infer_kernel_api::KernelRegistry;
use infer_realtime::{
    AudioOutFrame, ClientEvent, ConversationSnapshot, ConversationTurn, EngineEvent,
    GenerationOptions, ReplyId, ResponseDoneReason, ServerEvent, SessionEngine,
    TALKER_FRAME_SAMPLES_24K, VAD_FRAME_SAMPLES_16K, VadPatch, WINDOW_SAMPLES_16K,
};
use infer_runtime::{Engine, RuntimeConfig};
use infer_test_support::fixtures as support;
use std::assert_matches;
use std::collections::BTreeMap;
use std::io::Error as IoError;
use std::result::Result as StdResult;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::{Error as WsError, Message as WsMessage};
use tower::ServiceExt;

#[derive(Debug, Clone)]
enum RecordedOp {
    Extend {
        request_id: RequestId,
        snapshot: ConversationSnapshot,
    },
    Generate {
        request_id: RequestId,
        speaker: String,
        snapshot: ConversationSnapshot,
    },
    Cancel {
        request_id: RequestId,
        source: CancelSource,
    },
}

struct SessionHandle {
    tx: mpsc::Sender<EngineEvent>,
    ops: Arc<Mutex<Vec<RecordedOp>>>,
    notify: Arc<Notify>,
}

#[derive(Default)]
struct MockOmniBackend {
    sessions: Arc<Mutex<BTreeMap<SessionId, SessionHandle>>>,
    opened: Arc<Notify>,
}

impl MockOmniBackend {
    async fn wait_session(&self) -> (SessionId, SessionHandle) {
        loop {
            if let Ok(guard) = self.sessions.lock()
                && let Some((&id, handle)) = guard.iter().next_back()
            {
                return (
                    id,
                    SessionHandle {
                        tx: handle.tx.clone(),
                        ops: Arc::clone(&handle.ops),
                        notify: Arc::clone(&handle.notify),
                    },
                );
            }
            self.opened.notified().await;
        }
    }
}

struct MockEngine {
    ids: IdAllocator,
    ops: Arc<Mutex<Vec<RecordedOp>>>,
    notify: Arc<Notify>,
}

impl SessionEngine for MockEngine {
    fn allocate_request_id(&mut self) -> Result<RequestId> {
        self.ids.allocate()
    }

    fn submit_extend(
        &mut self,
        request_id: RequestId,
        snapshot: ConversationSnapshot,
    ) -> Result<()> {
        if let Ok(mut guard) = self.ops.lock() {
            guard.push(RecordedOp::Extend {
                request_id,
                snapshot,
            });
        }
        self.notify.notify_waiters();
        Ok(())
    }

    fn submit_generate(
        &mut self,
        request_id: RequestId,
        _reply_id: ReplyId,
        snapshot: ConversationSnapshot,
        speaker: &str,
        _generation: &GenerationOptions,
    ) -> Result<()> {
        if let Ok(mut guard) = self.ops.lock() {
            guard.push(RecordedOp::Generate {
                request_id,
                speaker: speaker.to_owned(),
                snapshot,
            });
        }
        self.notify.notify_waiters();
        Ok(())
    }

    fn cancel(&mut self, request_id: RequestId, source: CancelSource) -> Result<()> {
        if let Ok(mut guard) = self.ops.lock() {
            guard.push(RecordedOp::Cancel { request_id, source });
        }
        self.notify.notify_waiters();
        Ok(())
    }
}

impl OmniSessionBackend for MockOmniBackend {
    fn open_session(
        &self,
        session_id: SessionId,
    ) -> Result<(Box<dyn SessionEngine + Send>, mpsc::Receiver<EngineEvent>)> {
        let (tx, rx) = mpsc::channel(256);
        let ops = Arc::new(Mutex::new(Vec::new()));
        let notify = Arc::new(Notify::new());
        if let Ok(mut guard) = self.sessions.lock() {
            guard.insert(
                session_id,
                SessionHandle {
                    tx,
                    ops: Arc::clone(&ops),
                    notify: Arc::clone(&notify),
                },
            );
        }
        self.opened.notify_waiters();
        Ok((
            Box::new(MockEngine {
                ids: IdAllocator::default(),
                ops,
                notify,
            }),
            rx,
        ))
    }
}

fn runtime_handle() -> Result<RuntimeHandle> {
    let ir = support::model(ModelId::ONE);
    let mut registry = KernelRegistry::default();
    registry.register(&support::DeclaredKernels)?;
    RuntimeHandle::start(Engine::new(
        support::ProtocolBackend::new(16, 8, &ir)?,
        ir,
        PrecisionPlan::f32(),
        &registry,
        RuntimeConfig::default(),
    )?)
}

async fn spawn_server(app: Router) -> Result<(String, JoinHandle<()>)> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|e| Error::invalid(e.to_string()))?;
    let addr = listener
        .local_addr()
        .map_err(|e| Error::invalid(e.to_string()))?;
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok((format!("ws://{addr}/v1/omni/sessions"), task))
}

async fn wait_for_op<F, T>(handle: &SessionHandle, mut extract: F) -> Result<T>
where
    F: FnMut(&[RecordedOp]) -> Option<T>,
{
    timeout(Duration::from_secs(3), async {
        loop {
            if let Ok(guard) = handle.ops.lock()
                && let Some(found) = extract(&guard)
            {
                return found;
            }
            handle.notify.notified().await;
        }
    })
    .await
    .map_err(|_| Error::invariant("timed out waiting for mock engine op"))
}

async fn next_ws_msg<S>(stream: &mut S) -> Result<WsMessage>
where
    S: StreamExt<Item = StdResult<WsMessage, WsError>> + Unpin,
{
    timeout(Duration::from_secs(3), stream.next())
        .await
        .map_err(|_| Error::invariant("timed out reading websocket frame"))?
        .ok_or_else(|| Error::invariant("websocket stream closed unexpectedly"))?
        .map_err(|e| Error::invariant(e.to_string()))
}

async fn recv_server_event<S>(stream: &mut S) -> Result<ServerEvent>
where
    S: StreamExt<Item = StdResult<WsMessage, WsError>> + Unpin,
{
    let WsMessage::Text(text) = next_ws_msg(stream).await? else {
        return Err(Error::invariant("expected text ServerEvent"));
    };
    serde_json::from_str(text.as_str()).map_err(|e| Error::invalid(e.to_string()))
}

async fn send_client_event<S>(sink: &mut S, event: &ClientEvent) -> Result<()>
where
    S: SinkExt<WsMessage> + Unpin,
    S::Error: ToString,
{
    let text = serde_json::to_string(event).map_err(|e| Error::invalid(e.to_string()))?;
    sink.send(WsMessage::Text(text.into()))
        .await
        .map_err(|e| Error::invariant(e.to_string()))
}

async fn send_pcm_samples<S>(sink: &mut S, samples: &[i16]) -> Result<()>
where
    S: SinkExt<WsMessage> + Unpin,
    S::Error: ToString,
{
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    sink.send(WsMessage::Binary(bytes.into()))
        .await
        .map_err(|e| Error::invariant(e.to_string()))
}

async fn start_mock_server() -> Result<(RuntimeHandle, Arc<MockOmniBackend>, String, JoinHandle<()>)>
{
    let handle = runtime_handle()?;
    let backend = Arc::new(MockOmniBackend::default());
    let app = FrontdoorServer::new(handle.clone())
        .with_omni(Arc::clone(&backend) as Arc<dyn OmniSessionBackend>)
        .into_router();
    let (url, task) = spawn_server(app).await?;
    Ok((handle, backend, url, task))
}

#[tokio::test]
async fn server_answers_over_tcp_and_stops_on_shutdown() -> Result<()> {
    let io = |error: IoError| Error::invalid(error.to_string());
    let handle = runtime_handle()?;
    let listener = TcpListener::bind("127.0.0.1:0").await.map_err(io)?;
    let address = listener.local_addr().map_err(io)?;
    let (stop, stopped) = oneshot::channel::<()>();
    let server = tokio::spawn(FrontdoorServer::new(handle.clone()).serve(listener, async {
        let _ = stopped.await;
    }));
    let request = async {
        let mut client = TcpStream::connect(address).await?;
        client
            .write_all(b"GET /health HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n")
            .await?;
        let mut reply = String::new();
        client.read_to_string(&mut reply).await?;
        Ok(reply)
    };
    let reply = timeout(Duration::from_secs(5), request)
        .await
        .map_err(|_| Error::invalid("the server did not close the connection"))?
        .map_err(io)?;
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    let _ = stop.send(());
    assert_matches!(
        timeout(Duration::from_secs(5), server).await,
        Ok(Ok(Ok(())))
    );
    handle.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn unconfigured_endpoint_returns_explicit_not_implemented() -> Result<()> {
    let handle = runtime_handle()?;
    let app = FrontdoorServer::new(handle.clone()).into_router();
    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/omni/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
    handle.shutdown().await?;
    Ok(())
}

async fn assert_malformed_frames_return_error<S>(ws: &mut S) -> Result<()>
where
    S: SinkExt<WsMessage> + StreamExt<Item = StdResult<WsMessage, WsError>> + Unpin,
    S::Error: ToString,
{
    ws.send(WsMessage::Text("{bad-json".into()))
        .await
        .map_err(|e| Error::invariant(e.to_string()))?;
    assert_matches!(recv_server_event(ws).await?, ServerEvent::Error { .. });
    ws.send(WsMessage::Binary(vec![1, 2, 3].into()))
        .await
        .map_err(|e| Error::invariant(e.to_string()))?;
    assert_matches!(recv_server_event(ws).await?, ServerEvent::Error { .. });
    Ok(())
}

#[tokio::test]
async fn full_duplex_protocol_round_trip_and_invalid_frame_errors() -> Result<()> {
    let (handle, backend, url, server_task) = start_mock_server().await?;
    let (mut ws, _) = connect_async(&url).await.unwrap();
    assert_matches!(
        recv_server_event(&mut ws).await?,
        ServerEvent::SessionReady {
            input_sample_rate_hz: 16_000,
            output_sample_rate_hz: 24_000,
            frame_duration_ms: 80,
            ..
        }
    );
    let (_sid, sh) = backend.wait_session().await;
    assert_malformed_frames_return_error(&mut ws).await?;

    send_client_event(
        &mut ws,
        &ClientEvent::SessionConfigure {
            speaker: Some("ethan".to_owned()),
            turn_detection: Some(false),
            vad: None,
            generation: None,
        },
    )
    .await?;
    for _ in 0..8 {
        send_pcm_samples(&mut ws, &vec![100i16; WINDOW_SAMPLES_16K / 8]).await?;
    }
    let ext_id = wait_for_op(&sh, |ops| {
        ops.iter().find_map(|op| match op {
            RecordedOp::Extend {
                request_id,
                snapshot,
            } => {
                assert_matches!(
                    snapshot.turns.as_slice(),
                    [ConversationTurn::UserAudio { segments }]
                        if segments.len() == 1 && segments[0].len() == WINDOW_SAMPLES_16K
                );
                Some(*request_id)
            }
            _ => None,
        })
    })
    .await?;
    sh.tx
        .send(EngineEvent::ExtendFinished { request_id: ext_id })
        .await
        .unwrap();

    send_client_event(&mut ws, &ClientEvent::InputCommit).await?;
    assert_eq!(
        recv_server_event(&mut ws).await?,
        ServerEvent::ResponseStarted { reply_id: 1 }
    );
    let gen_id = wait_for_op(&sh, |ops| {
        ops.iter().find_map(|op| match op {
            RecordedOp::Generate {
                request_id,
                speaker,
                ..
            } if speaker == "ethan" => Some(*request_id),
            _ => None,
        })
    })
    .await?;

    assert_round_trip_reply(&mut ws, &sh, gen_id).await?;
    let _ = ws.close(None).await;
    server_task.abort();
    handle.shutdown().await?;
    Ok(())
}

async fn assert_round_trip_reply<S>(ws: &mut S, sh: &SessionHandle, gen_id: RequestId) -> Result<()>
where
    S: StreamExt<Item = StdResult<WsMessage, WsError>> + Unpin,
{
    sh.tx
        .send(EngineEvent::TranscriptDelta {
            request_id: gen_id,
            token_id: 7,
            text: "hi".to_owned(),
        })
        .await
        .map_err(|e| Error::invariant(e.to_string()))?;
    assert_eq!(
        recv_server_event(ws).await?,
        ServerEvent::TranscriptDelta {
            reply_id: 1,
            delta: "hi".to_owned(),
        }
    );
    let pcm_out = vec![42i16; TALKER_FRAME_SAMPLES_24K];
    sh.tx
        .send(EngineEvent::AudioFrame {
            request_id: gen_id,
            pcm24k: pcm_out.clone(),
        })
        .await
        .map_err(|e| Error::invariant(e.to_string()))?;
    let WsMessage::Binary(bin) = next_ws_msg(ws).await? else {
        return Err(Error::invariant("expected binary PCM frame"));
    };
    let decoded = AudioOutFrame::decode(&bin)?;
    assert_eq!((decoded.reply_id.get(), decoded.frame_seq), (1, 0));
    assert_eq!(decoded.pcm24k, pcm_out);

    sh.tx
        .send(EngineEvent::TurnFinished {
            request_id: gen_id,
            reason: FinishReason::Completed,
        })
        .await
        .map_err(|e| Error::invariant(e.to_string()))?;
    assert_eq!(
        recv_server_event(ws).await?,
        ServerEvent::ResponseDone {
            reply_id: 1,
            reason: ResponseDoneReason::Completed,
        }
    );
    Ok(())
}

async fn emit_and_drain_reply_chunks<S>(
    ws: &mut S,
    sh: &SessionHandle,
    req_1: RequestId,
) -> Result<()>
where
    S: StreamExt<Item = StdResult<WsMessage, WsError>> + Unpin,
{
    for idx in 0..4u32 {
        sh.tx
            .send(EngineEvent::TranscriptDelta {
                request_id: req_1,
                token_id: 10 + idx,
                text: format!("a{idx}"),
            })
            .await
            .map_err(|e| Error::invariant(e.to_string()))?;
        let _ = recv_server_event(ws).await?;
        sh.tx
            .send(EngineEvent::AudioFrame {
                request_id: req_1,
                pcm24k: vec![1i16; TALKER_FRAME_SAMPLES_24K],
            })
            .await
            .map_err(|e| Error::invariant(e.to_string()))?;
        let _ = next_ws_msg(ws).await?;
    }
    Ok(())
}

#[tokio::test]
async fn barge_in_and_playback_truncation_over_live_websocket() -> Result<()> {
    let (handle, backend, url, server_task) = start_mock_server().await?;
    let (mut ws, _) = connect_async(&url).await.unwrap();
    let _ = recv_server_event(&mut ws).await?;
    let (_sid, sh) = backend.wait_session().await;

    send_client_event(
        &mut ws,
        &ClientEvent::SessionConfigure {
            speaker: None,
            turn_detection: Some(true),
            vad: Some(VadPatch {
                energy_threshold: Some(0.05),
                start_frames: Some(2),
                hangover_ms: Some(40),
            }),
            generation: None,
        },
    )
    .await?;
    send_client_event(
        &mut ws,
        &ClientEvent::InputText {
            text: "turn1".to_owned(),
        },
    )
    .await?;
    assert_eq!(
        recv_server_event(&mut ws).await?,
        ServerEvent::ResponseStarted { reply_id: 1 }
    );
    let req_1 = wait_for_op(&sh, |ops| match ops.first() {
        Some(RecordedOp::Generate { request_id, .. }) => Some(*request_id),
        _ => None,
    })
    .await?;
    emit_and_drain_reply_chunks(&mut ws, &sh, req_1).await?;

    // Barge-in speech binary frames + playback.position = 160ms (2 tokens).
    send_pcm_samples(&mut ws, &vec![6_000i16; 2 * VAD_FRAME_SAMPLES_16K]).await?;
    assert_eq!(
        recv_server_event(&mut ws).await?,
        ServerEvent::SpeechStarted
    );
    let _ = wait_for_op(&sh, |ops| {
        ops.iter().find_map(|op| match op {
            RecordedOp::Cancel { request_id, .. } if *request_id == req_1 => Some(*request_id),
            _ => None,
        })
    })
    .await?;
    send_client_event(
        &mut ws,
        &ClientEvent::PlaybackPosition {
            reply_id: 1,
            played_ms: 160,
        },
    )
    .await?;
    send_pcm_samples(&mut ws, &vec![0i16; 2 * VAD_FRAME_SAMPLES_16K]).await?;
    assert_eq!(
        recv_server_event(&mut ws).await?,
        ServerEvent::SpeechStopped
    );

    sh.tx
        .send(EngineEvent::TurnFinished {
            request_id: req_1,
            reason: FinishReason::Cancelled,
        })
        .await
        .unwrap();
    assert_eq!(
        recv_server_event(&mut ws).await?,
        ServerEvent::ResponseDone {
            reply_id: 1,
            reason: ResponseDoneReason::Interrupted,
        }
    );
    assert_eq!(
        recv_server_event(&mut ws).await?,
        ServerEvent::ResponseStarted { reply_id: 2 }
    );
    let turn2_tokens = wait_for_op(&sh, |ops| {
        ops.iter().skip(2).find_map(|op| match op {
            RecordedOp::Generate { snapshot, .. } => match snapshot.turns.get(1) {
                Some(ConversationTurn::Assistant { token_ids, .. }) => Some(token_ids.clone()),
                _ => None,
            },
            _ => None,
        })
    })
    .await?;
    assert_eq!(turn2_tokens, vec![10, 11]);
    let _ = ws.close(None).await;
    server_task.abort();
    handle.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn disconnect_cancels_active_request() -> Result<()> {
    let (handle, backend, url, server_task) = start_mock_server().await?;
    let (mut ws, _) = connect_async(&url).await.unwrap();
    let _ = recv_server_event(&mut ws).await?;
    let (_sid, sh) = backend.wait_session().await;

    send_client_event(
        &mut ws,
        &ClientEvent::InputText {
            text: "cancel me on drop".to_owned(),
        },
    )
    .await?;
    let req_1 = wait_for_op(&sh, |ops| match ops.first() {
        Some(RecordedOp::Generate { request_id, .. }) => Some(*request_id),
        _ => None,
    })
    .await?;
    drop(ws);

    wait_for_op(&sh, |ops| {
        ops.iter().find_map(|op| match op {
            RecordedOp::Cancel { request_id, source }
                if *request_id == req_1 && *source == CancelSource::ClientDisconnected =>
            {
                Some(())
            }
            _ => None,
        })
    })
    .await?;
    server_task.abort();
    handle.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn slow_reader_backpressure_isolates_to_its_own_session() -> Result<()> {
    let (handle, backend, url, server_task) = start_mock_server().await?;
    let (mut slow_ws, _) = connect_async(&url).await.unwrap();
    let _ = recv_server_event(&mut slow_ws).await?;
    let (_slow_sid, slow_sh) = backend.wait_session().await;

    let (mut ok_ws, _) = connect_async(&url).await.unwrap();
    let _ = recv_server_event(&mut ok_ws).await?;
    let (_ok_sid, ok_sh) = backend.wait_session().await;

    send_client_event(
        &mut slow_ws,
        &ClientEvent::InputText {
            text: "flood".to_owned(),
        },
    )
    .await?;
    let slow_req = wait_for_op(&slow_sh, |ops| match ops.first() {
        Some(RecordedOp::Generate { request_id, .. }) => Some(*request_id),
        _ => None,
    })
    .await?;

    let slow_tx = slow_sh.tx.clone();
    let flood_task = tokio::spawn(async move {
        let chunk = vec![1i16; 16_384];
        for _ in 0..512 {
            if slow_tx
                .send(EngineEvent::AudioFrame {
                    request_id: slow_req,
                    pcm24k: chunk.clone(),
                })
                .await
                .is_err()
            {
                break;
            }
        }
    });

    assert_healthy_turn_completes(&mut ok_ws, &ok_sh).await?;

    // Slow reader must NOT be disconnected while backpressured; verify no ClientDisconnected cancel arrived.
    let ops = slow_sh.ops.lock().unwrap().clone();
    assert!(
        ops.iter().all(|op| !matches!(
            op,
            RecordedOp::Cancel {
                source: CancelSource::ClientDisconnected,
                ..
            }
        )),
        "slow reader was unexpectedly disconnected under backpressure: {ops:?}"
    );

    // Control path (response.cancel) remains immediately serviceable under credit backpressure.
    send_client_event(&mut slow_ws, &ClientEvent::ResponseCancel).await?;
    wait_for_op(&slow_sh, |ops| {
        ops.iter().find_map(|op| match op {
            RecordedOp::Cancel { request_id, source }
                if *request_id == slow_req && *source == CancelSource::Requested =>
            {
                Some(())
            }
            _ => None,
        })
    })
    .await?;
    flood_task.abort();
    let _ = ok_ws.close(None).await;
    drop(slow_ws);
    server_task.abort();
    handle.shutdown().await?;
    Ok(())
}

async fn assert_healthy_turn_completes<S>(ok_ws: &mut S, ok_sh: &SessionHandle) -> Result<()>
where
    S: StreamExt<Item = StdResult<WsMessage, WsError>> + SinkExt<WsMessage> + Unpin,
    S::Error: ToString,
{
    send_client_event(
        ok_ws,
        &ClientEvent::InputText {
            text: "healthy".to_owned(),
        },
    )
    .await?;
    assert_eq!(
        recv_server_event(ok_ws).await?,
        ServerEvent::ResponseStarted { reply_id: 1 }
    );
    let ok_req = wait_for_op(ok_sh, |ops| match ops.first() {
        Some(RecordedOp::Generate { request_id, .. }) => Some(*request_id),
        _ => None,
    })
    .await?;
    ok_sh
        .tx
        .send(EngineEvent::TranscriptDelta {
            request_id: ok_req,
            token_id: 3,
            text: "good".to_owned(),
        })
        .await
        .map_err(|e| Error::invariant(e.to_string()))?;
    ok_sh
        .tx
        .send(EngineEvent::TurnFinished {
            request_id: ok_req,
            reason: FinishReason::Completed,
        })
        .await
        .map_err(|e| Error::invariant(e.to_string()))?;
    assert_eq!(
        recv_server_event(ok_ws).await?,
        ServerEvent::TranscriptDelta {
            reply_id: 1,
            delta: "good".to_owned(),
        }
    );
    assert_eq!(
        recv_server_event(ok_ws).await?,
        ServerEvent::ResponseDone {
            reply_id: 1,
            reason: ResponseDoneReason::Completed,
        }
    );
    Ok(())
}
