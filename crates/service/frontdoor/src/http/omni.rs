//! WebSocket full-duplex adapter for `/v1/omni/sessions`.
use super::HttpError;
use axum::Router;
use axum::extract::State;
use axum::extract::ws::rejection::WebSocketUpgradeRejection;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::Response;
use axum::routing::get;
use futures_util::stream::{SplitSink, SplitStream};
use futures_util::{SinkExt, StreamExt};
use infer_core::{CancelSource, Error, ErrorCode, RequestId, Result, SessionId};
use infer_realtime::{
    ClientEvent, ConversationSnapshot, EngineEvent, GenerationOptions, RealtimeSession, ReplyId,
    ServerEvent, SessionConfig, SessionEffects, SessionEngine, decode_pcm16_le_into,
};
use std::result::Result as StdResult;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use tokio::time::timeout;
use tracing::{debug, info, warn};

/// Maximum incoming WebSocket message/frame size in kibibytes (`256 KiB`, >8 s of 16 kHz PCM16).
const MAX_WS_MESSAGE_KIB: usize = 256;
const KIBIBYTE: usize = 1024;
const MAX_WS_MESSAGE_BYTES: usize = MAX_WS_MESSAGE_KIB * KIBIBYTE;
/// Bounded per-session outbound WebSocket queue (leaves headroom for control events above credits).
const OUTBOUND_QUEUE_CAPACITY: usize = 64;
/// Maximum in-flight engine-produced outbound frames per session before backpressuring `engine_rx`.
const ENGINE_OUTBOUND_CREDITS: usize = 32;
/// Maximum time allowed for flushing queued outbound messages on clean disconnect.
const WRITER_FLUSH_TIMEOUT_MS: u64 = 2_000;
/// Route path mounted for full-duplex omni voice sessions.
const OMNI_SESSIONS_PATH: &str = "/v1/omni/sessions";

struct OutboundMessage {
    msg: Message,
    credit: Option<OwnedSemaphorePermit>,
}

static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(1);

/// Engine-side session runner backing `GET /v1/omni/sessions`.
pub trait OmniSessionBackend: Send + Sync + 'static {
    /// Allocate an engine controller and its event stream for one WebSocket connection.
    ///
    /// # Errors
    /// Returns an error if the session cannot be admitted or initialized.
    fn open_session(
        &self,
        session_id: SessionId,
    ) -> Result<(Box<dyn SessionEngine + Send>, mpsc::Receiver<EngineEvent>)>;
}

struct BoxedEngine(Box<dyn SessionEngine + Send>);

impl SessionEngine for BoxedEngine {
    fn allocate_request_id(&mut self) -> Result<RequestId> {
        self.0.allocate_request_id()
    }

    fn submit_extend(
        &mut self,
        request_id: RequestId,
        snapshot: ConversationSnapshot,
    ) -> Result<()> {
        self.0.submit_extend(request_id, snapshot)
    }

    fn submit_generate(
        &mut self,
        request_id: RequestId,
        reply_id: ReplyId,
        snapshot: ConversationSnapshot,
        speaker: &str,
        generation: &GenerationOptions,
    ) -> Result<()> {
        self.0
            .submit_generate(request_id, reply_id, snapshot, speaker, generation)
    }

    fn cancel(&mut self, request_id: RequestId, source: CancelSource) -> Result<()> {
        self.0.cancel(request_id, source)
    }
}

#[derive(Clone)]
struct OmniState {
    backend: Option<Arc<dyn OmniSessionBackend>>,
}

/// Router exposing `GET /v1/omni/sessions`.
pub(super) fn routes(backend: Option<Arc<dyn OmniSessionBackend>>) -> Router {
    Router::new()
        .route(OMNI_SESSIONS_PATH, get(upgrade_session))
        .with_state(OmniState { backend })
}

async fn upgrade_session(
    State(state): State<OmniState>,
    upgrade: StdResult<WebSocketUpgrade, WebSocketUpgradeRejection>,
) -> StdResult<Response, HttpError> {
    let backend = state.backend.ok_or_else(|| {
        HttpError::from(Error::unsupported(
            "omni voice sessions require an omni pipeline model",
        ))
    })?;
    let upgrade = upgrade.map_err(|err| HttpError::from(Error::invalid(err.to_string())))?;
    let raw_id = NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed);
    let session_id = SessionId::new(raw_id)?;
    let (engine, engine_rx) = backend.open_session(session_id)?;
    Ok(upgrade
        .max_message_size(MAX_WS_MESSAGE_BYTES)
        .max_frame_size(MAX_WS_MESSAGE_BYTES)
        .on_upgrade(move |socket| run_session(socket, session_id, engine, engine_rx)))
}

async fn run_session(
    socket: WebSocket,
    session_id: SessionId,
    engine: Box<dyn SessionEngine + Send>,
    engine_rx: mpsc::Receiver<EngineEvent>,
) {
    let (session, ready) = match RealtimeSession::new(session_id, SessionConfig::default()) {
        Ok(pair) => pair,
        Err(err) => {
            warn!(session = %session_id, error = %err, "failed to initialize realtime session");
            return;
        }
    };
    let (ws_tx, ws_rx) = socket.split();
    let (outbound_tx, outbound_rx) = mpsc::channel::<OutboundMessage>(OUTBOUND_QUEUE_CAPACITY);
    let engine_credits = Arc::new(Semaphore::new(ENGINE_OUTBOUND_CREDITS));

    let mut runner = SessionDriver {
        session_id,
        session,
        engine: BoxedEngine(engine),
        effects: SessionEffects::default(),
        pcm_in: Vec::new(),
        wire_out: Vec::new(),
        outbound_tx,
        engine_credits,
    };
    if let Some(msg) = serialize_event(&ready)
        && runner
            .outbound_tx
            .try_send(OutboundMessage { msg, credit: None })
            .is_err()
    {
        let _ = runner.session.on_disconnect(&mut runner.engine);
        drop(runner);
        return;
    }

    let driver = async {
        let close_reason = runner.drive(ws_rx, engine_rx).await;
        if let Err(err) = runner.session.on_disconnect(&mut runner.engine) {
            warn!(session = %session_id, error = %err, "error cancelling session work on disconnect");
        }
        drop(runner);
        info!(session = %session_id, reason = close_reason.as_str(), "omni session closed");
    };
    let writer = run_writer(ws_tx, outbound_rx);
    tokio::join!(driver, writer);
}

#[derive(Clone, Copy)]
enum CloseReason {
    ClientClosed,
    ReadError,
    EngineClosed,
    WriterClosed,
    SessionError,
}

impl CloseReason {
    const fn as_str(self) -> &'static str {
        match self {
            Self::ClientClosed => "client_closed",
            Self::ReadError => "read_error",
            Self::EngineClosed => "engine_closed",
            Self::WriterClosed => "writer_closed",
            Self::SessionError => "session_error",
        }
    }
}

struct SessionDriver {
    session_id: SessionId,
    session: RealtimeSession,
    engine: BoxedEngine,
    effects: SessionEffects,
    pcm_in: Vec<i16>,
    wire_out: Vec<u8>,
    outbound_tx: mpsc::Sender<OutboundMessage>,
    engine_credits: Arc<Semaphore>,
}

async fn recv_engine_with_credit(
    credits: &Arc<Semaphore>,
    engine_rx: &mut mpsc::Receiver<EngineEvent>,
) -> Option<(OwnedSemaphorePermit, EngineEvent)> {
    let permit = Arc::clone(credits).acquire_owned().await.ok()?;
    let event = engine_rx.recv().await?;
    Some((permit, event))
}

impl SessionDriver {
    async fn drive(
        &mut self,
        mut ws_rx: SplitStream<WebSocket>,
        mut engine_rx: mpsc::Receiver<EngineEvent>,
    ) -> CloseReason {
        loop {
            tokio::select! {
                biased;
                incoming = ws_rx.next() => {
                    match incoming {
                        Some(Ok(msg)) => {
                            if let Some(reason) = self.handle_ws_message(msg).await {
                                return reason;
                            }
                        }
                        Some(Err(err)) => {
                            debug!(session = %self.session_id, error = %err, "websocket read error");
                            return CloseReason::ReadError;
                        }
                        None => return CloseReason::ClientClosed,
                    }
                }
                next_engine = recv_engine_with_credit(&self.engine_credits, &mut engine_rx) => {
                    let Some((permit, ev)) = next_engine else {
                        return CloseReason::EngineClosed;
                    };
                    if let Err(err) = self.session.on_engine_event(ev, &mut self.engine, &mut self.effects) {
                        warn!(session = %self.session_id, error = %err, "engine event handling failed");
                        return CloseReason::SessionError;
                    }
                    if !self.enqueue_effects(Some(permit)).await {
                        return CloseReason::WriterClosed;
                    }
                }
            }
        }
    }

    async fn handle_ws_message(&mut self, msg: Message) -> Option<CloseReason> {
        match msg {
            Message::Binary(bytes) => {
                if let Err(err) = decode_pcm16_le_into(&bytes, &mut self.pcm_in) {
                    self.effects.clear();
                    self.effects.events.push(protocol_error(err));
                } else if let Err(err) =
                    self.session
                        .on_audio_pcm16(&self.pcm_in, &mut self.engine, &mut self.effects)
                {
                    warn!(session = %self.session_id, error = %err, "audio handling failed");
                    return Some(CloseReason::SessionError);
                }
                (!self.enqueue_effects(None).await).then_some(CloseReason::WriterClosed)
            }
            Message::Text(text) => {
                match serde_json::from_str::<ClientEvent>(text.as_str()) {
                    Ok(event) => {
                        if let Err(err) =
                            self.session
                                .on_client_event(event, &mut self.engine, &mut self.effects)
                        {
                            warn!(session = %self.session_id, error = %err, "client event failed");
                            return Some(CloseReason::SessionError);
                        }
                    }
                    Err(err) => {
                        self.effects.clear();
                        self.effects
                            .events
                            .push(protocol_error(Error::invalid(err.to_string())));
                    }
                }
                (!self.enqueue_effects(None).await).then_some(CloseReason::WriterClosed)
            }
            Message::Ping(payload) => (self
                .outbound_tx
                .send(OutboundMessage {
                    msg: Message::Pong(payload),
                    credit: None,
                })
                .await
                .is_err())
            .then_some(CloseReason::WriterClosed),
            Message::Pong(_) => None,
            Message::Close(_) => Some(CloseReason::ClientClosed),
        }
    }

    async fn enqueue_effects(&mut self, mut engine_credit: Option<OwnedSemaphorePermit>) -> bool {
        for event in &self.effects.events {
            let Some(msg) = serialize_event(event) else {
                return false;
            };
            let item = OutboundMessage {
                msg,
                credit: engine_credit.take(),
            };
            if self.outbound_tx.send(item).await.is_err() {
                return false;
            }
        }
        for frame in &self.effects.audio {
            frame.encode_into(&mut self.wire_out);
            let item = OutboundMessage {
                msg: Message::binary(self.wire_out.clone()),
                credit: engine_credit.take(),
            };
            if self.outbound_tx.send(item).await.is_err() {
                return false;
            }
        }
        true
    }
}

fn serialize_event(event: &ServerEvent) -> Option<Message> {
    serde_json::to_string(event).ok().map(Message::text)
}

fn protocol_error(err: Error) -> ServerEvent {
    ServerEvent::Error {
        code: ErrorCode::InvalidInput.as_str().to_owned(),
        message: err.message,
    }
}

async fn run_writer(
    mut ws_tx: SplitSink<WebSocket, Message>,
    mut outbound_rx: mpsc::Receiver<OutboundMessage>,
) {
    let mut failed = false;
    while let Some(item) = outbound_rx.recv().await {
        let send_res = ws_tx.send(item.msg).await;
        // Release the engine outbound credit only after the frame is handed to the transport.
        drop(item.credit);
        if send_res.is_err() {
            failed = true;
            break;
        }
    }
    if !failed {
        let _ = timeout(
            Duration::from_millis(WRITER_FLUSH_TIMEOUT_MS),
            ws_tx.close(),
        )
        .await;
    }
}
