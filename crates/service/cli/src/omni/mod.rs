//! End-to-end turn-based `/v1/omni/sessions` bridge connecting `thinker`, `talker`, and `code2wav`.
#[cfg(cuda_backend)]
mod batch;
mod embeddings;
mod speech;

pub use self::speech::{SpeechJob, SpeechWorker, TextSpecialIds};
use infer_core::{Error, FinishReason, MediaId, RequestId, Result, SessionId};
use infer_frontdoor::{MediaIngest, OmniSessionBackend, RuntimeHandle};
use infer_ir::{
    CanonicalRequest, FinishedState, MediaInput, Qos, RequestInput, Sampling, Workload,
};
use infer_model_input::{MultimodalAssets, SamplingOverrides, TextAssets};
use infer_realtime::{
    ConversationSnapshot, ConversationTurn, EngineEvent, GenerationOptions, ReplyId, SessionEngine,
};
use infer_runtime::EngineOutput;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::{mpsc, oneshot};
use tracing::{debug, warn};

const COMMAND_QUEUE_CAPACITY: usize = 32;
const EVENT_QUEUE_CAPACITY: usize = 32;
const TOKEN_PIPE_CAPACITY: usize = 128;
const PCM16_INV_SCALE: f32 = 1.0 / 32_768.0;
const TALKER_DIR: &str = "talker";
const CODE2WAV_DIR: &str = "code2wav";
const THINKER_DIR: &str = "thinker";
const CONFIG_FILE: &str = "config.json";
const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const AUDIO_START: &str = "<|audio_start|>";
const AUDIO_END: &str = "<|audio_end|>";
const AUDIO_PAD: &str = "<|audio_pad|>";
const SYSTEM_PROMPT: &str = "You are a helpful voice assistant. Reply concisely and naturally.";

/// Detect a split-directory omni package containing `thinker`, `talker`, and `code2wav`.
#[must_use]
pub fn detect_package_dirs(package: &Path) -> Option<(PathBuf, PathBuf, PathBuf)> {
    let talker = package.join(TALKER_DIR);
    let code2wav = package.join(CODE2WAV_DIR);
    if !talker.join(CONFIG_FILE).is_file() || !code2wav.join(CONFIG_FILE).is_file() {
        return None;
    }
    let thinker = package.join(THINKER_DIR);
    let thinker_dir = if thinker.join(CONFIG_FILE).is_file() {
        thinker
    } else {
        package.to_path_buf()
    };
    Some((thinker_dir, talker, code2wav))
}

/// Shared omni session runner implementing [`OmniSessionBackend`].
pub struct OmniSessions {
    handle: RuntimeHandle,
    assets: Arc<TextAssets>,
    media: Option<Arc<MediaIngest>>,
    speech_tx: mpsc::Sender<SpeechJob>,
    _speech_worker: Arc<SpeechWorker>,
}

impl OmniSessions {
    /// Wrap an already-loaded [`SpeechWorker`] and construct the session backend.
    #[must_use]
    pub fn from_worker(
        handle: RuntimeHandle,
        assets: Arc<TextAssets>,
        media: Option<Arc<MediaIngest>>,
        worker: SpeechWorker,
        speech_tx: mpsc::Sender<SpeechJob>,
    ) -> Self {
        Self {
            handle,
            assets,
            media,
            speech_tx,
            _speech_worker: Arc::new(worker),
        }
    }
}

enum SessionCommand {
    Extend {
        request_id: RequestId,
        snapshot: ConversationSnapshot,
    },
    Generate {
        request_id: RequestId,
        reply_id: ReplyId,
        snapshot: ConversationSnapshot,
        speaker: String,
        generation: GenerationOptions,
    },
    Cancel {
        request_id: RequestId,
    },
}

struct OmniEngineHandle {
    handle: RuntimeHandle,
    cmd_tx: mpsc::Sender<SessionCommand>,
    cancel_flags: Arc<Mutex<HashMap<RequestId, Arc<AtomicBool>>>>,
}

impl SessionEngine for OmniEngineHandle {
    fn allocate_request_id(&mut self) -> Result<RequestId> {
        self.handle.allocate_request_id()
    }

    fn submit_extend(
        &mut self,
        request_id: RequestId,
        snapshot: ConversationSnapshot,
    ) -> Result<()> {
        let flag = Arc::new(AtomicBool::new(false));
        if let Ok(mut map) = self.cancel_flags.lock() {
            map.insert(request_id, flag);
        }
        self.cmd_tx
            .try_send(SessionCommand::Extend {
                request_id,
                snapshot,
            })
            .map_err(|e| Error::invalid(format!("omni command queue unavailable: {e}")))
    }

    fn submit_generate(
        &mut self,
        request_id: RequestId,
        reply_id: ReplyId,
        snapshot: ConversationSnapshot,
        speaker: &str,
        generation: &GenerationOptions,
    ) -> Result<()> {
        let flag = Arc::new(AtomicBool::new(false));
        if let Ok(mut map) = self.cancel_flags.lock() {
            map.insert(request_id, flag);
        }
        self.cmd_tx
            .try_send(SessionCommand::Generate {
                request_id,
                reply_id,
                snapshot,
                speaker: speaker.to_owned(),
                generation: generation.clone(),
            })
            .map_err(|e| Error::invalid(format!("omni command queue unavailable: {e}")))
    }

    fn cancel(&mut self, request_id: RequestId, _source: infer_core::CancelSource) -> Result<()> {
        if let Ok(map) = self.cancel_flags.lock()
            && let Some(flag) = map.get(&request_id)
        {
            flag.store(true, Ordering::Release);
        }
        self.cmd_tx
            .try_send(SessionCommand::Cancel { request_id })
            .map_err(|e| Error::invalid(format!("omni cancel queue unavailable: {e}")))
    }
}

impl OmniSessionBackend for OmniSessions {
    fn open_session(
        &self,
        session_id: SessionId,
    ) -> Result<(Box<dyn SessionEngine + Send>, mpsc::Receiver<EngineEvent>)> {
        let (cmd_tx, cmd_rx) = mpsc::channel(COMMAND_QUEUE_CAPACITY);
        let (event_tx, event_rx) = mpsc::channel(EVENT_QUEUE_CAPACITY);
        let cancel_flags = Arc::new(Mutex::new(HashMap::new()));
        let ctx = Arc::new(SessionRunner {
            session_id,
            handle: self.handle.clone(),
            assets: Arc::clone(&self.assets),
            media: self.media.clone(),
            speech_tx: self.speech_tx.clone(),
            event_tx,
            cancel_flags: Arc::clone(&cancel_flags),
        });
        tokio::spawn(run_session_commands(ctx, cmd_rx));
        let engine = OmniEngineHandle {
            handle: self.handle.clone(),
            cmd_tx,
            cancel_flags,
        };
        Ok((Box::new(engine), event_rx))
    }
}

struct SessionRunner {
    session_id: SessionId,
    handle: RuntimeHandle,
    assets: Arc<TextAssets>,
    media: Option<Arc<MediaIngest>>,
    speech_tx: mpsc::Sender<SpeechJob>,
    event_tx: mpsc::Sender<EngineEvent>,
    cancel_flags: Arc<Mutex<HashMap<RequestId, Arc<AtomicBool>>>>,
}

impl SessionRunner {
    fn cancel_flag(&self, request_id: RequestId) -> Arc<AtomicBool> {
        self.cancel_flags
            .lock()
            .ok()
            .and_then(|map| map.get(&request_id).cloned())
            .unwrap_or_else(|| Arc::new(AtomicBool::new(false)))
    }

    fn clear_flag(&self, request_id: RequestId) {
        if let Ok(mut map) = self.cancel_flags.lock() {
            map.remove(&request_id);
        }
    }
}

async fn run_session_commands(ctx: Arc<SessionRunner>, mut cmd_rx: mpsc::Receiver<SessionCommand>) {
    while let Some(cmd) = cmd_rx.recv().await {
        match cmd {
            SessionCommand::Cancel { request_id } => {
                // Cancel executes directly on the command loop so it never blocks behind Generate.
                if let Err(err) = ctx.handle.cancel(request_id).await {
                    debug!(
                        session = %ctx.session_id,
                        request = request_id.get(),
                        error = %err,
                        "thinker cancel returned error"
                    );
                }
            }
            SessionCommand::Extend {
                request_id,
                snapshot,
            } => {
                let runner = Arc::clone(&ctx);
                tokio::spawn(async move {
                    let res = run_extend(&runner, request_id, &snapshot).await;
                    runner.clear_flag(request_id);
                    let ev = match res {
                        Ok(()) => EngineEvent::ExtendFinished { request_id },
                        Err(err) => EngineEvent::Error {
                            request_id,
                            message: err.to_string(),
                        },
                    };
                    let _ = runner.event_tx.send(ev).await;
                });
            }
            SessionCommand::Generate {
                request_id,
                reply_id,
                snapshot,
                speaker,
                generation,
            } => {
                let runner = Arc::clone(&ctx);
                tokio::spawn(async move {
                    debug!(
                        session = %runner.session_id,
                        request = request_id.get(),
                        reply_id = reply_id.get(),
                        "starting omni turn generate"
                    );
                    let res =
                        run_generate(&runner, request_id, &snapshot, speaker, &generation).await;
                    runner.clear_flag(request_id);
                    if let Err(err) = res {
                        warn!(
                            session = %runner.session_id,
                            request = request_id.get(),
                            error = %err,
                            "omni turn generate failed"
                        );
                        let _ = runner
                            .event_tx
                            .send(EngineEvent::Error {
                                request_id,
                                message: err.to_string(),
                            })
                            .await;
                    }
                });
            }
        }
    }
}

fn format_prompt_and_audio(
    snapshot: &ConversationSnapshot,
    for_extend: bool,
) -> (String, Vec<Vec<f32>>) {
    let mut prompt = format!("{IM_START}system\n{SYSTEM_PROMPT}{IM_END}\n");
    let mut audio_clips = Vec::new();
    let last_idx = snapshot.turns.len().saturating_sub(1);
    for (idx, turn) in snapshot.turns.iter().enumerate() {
        let is_open_extend = for_extend && idx == last_idx;
        match turn {
            ConversationTurn::UserText(text) => {
                prompt.push_str(IM_START);
                prompt.push_str("user\n");
                prompt.push_str(text);
                prompt.push_str(IM_END);
                prompt.push('\n');
            }
            ConversationTurn::UserAudio { segments } => {
                let mut pcm_f32 = Vec::new();
                for seg in segments {
                    pcm_f32.reserve(seg.len());
                    for &sample in seg.iter() {
                        pcm_f32.push(f32::from(sample) * PCM16_INV_SCALE);
                    }
                }
                audio_clips.push(pcm_f32);
                prompt.push_str(IM_START);
                prompt.push_str("user\n");
                prompt.push_str(AUDIO_START);
                prompt.push_str(AUDIO_PAD);
                if !is_open_extend {
                    prompt.push_str(AUDIO_END);
                    prompt.push_str(IM_END);
                    prompt.push('\n');
                }
            }
            ConversationTurn::Assistant { text, .. } => {
                prompt.push_str(IM_START);
                prompt.push_str("assistant\n");
                prompt.push_str(text);
                prompt.push_str(IM_END);
                prompt.push('\n');
            }
        }
    }
    if !for_extend {
        prompt.push_str(IM_START);
        prompt.push_str("assistant\n");
    }
    (prompt, audio_clips)
}

fn encode_turn_inputs(
    assets: &TextAssets,
    multimodal: Option<&MultimodalAssets>,
    snapshot: &ConversationSnapshot,
    for_extend: bool,
) -> Result<(Vec<u32>, Vec<MediaInput>)> {
    let (prompt, clips) = format_prompt_and_audio(snapshot, for_extend);
    if clips.is_empty() {
        return Ok((assets.encode(&prompt, false)?, Vec::new()));
    }
    let mm = multimodal
        .ok_or_else(|| Error::unsupported("model package does not support audio input"))?;
    let refs: Vec<&[f32]> = clips.iter().map(Vec::as_slice).collect();
    let prepared = mm.prepare_segmented_audio(assets, &prompt, &refs)?;
    let mut media = Vec::with_capacity(prepared.clips.len());
    for (idx, (clip, span)) in prepared.clips.into_iter().zip(prepared.spans).enumerate() {
        let raw_id = u64::try_from(idx + 1).map_err(|_| Error::invalid("media id overflow"))?;
        media.push(clip.into_media_input(MediaId::new(raw_id)?, span)?);
    }
    Ok((prepared.tokens, media))
}

async fn run_extend(
    ctx: &SessionRunner,
    request_id: RequestId,
    snapshot: &ConversationSnapshot,
) -> Result<()> {
    let cancel_flag = ctx.cancel_flag(request_id);
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(());
    }
    let (tokens, media) = encode_turn_inputs(
        &ctx.assets,
        ctx.media.as_deref().map(MediaIngest::assets),
        snapshot,
        true,
    )?;
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(());
    }
    let req = CanonicalRequest {
        id: request_id,
        model: ctx.handle.served().model,
        session: Some(ctx.session_id),
        input: RequestInput::Sequence {
            tokens: tokens.into(),
            media,
        },
        workload: Workload::Extend,
        qos: Qos::default(),
        sampling: Sampling::default(),
        prefix_boundary: None,
        on_finish: FinishedState::PublishPrefix,
        extensions: BTreeMap::new(),
    };
    let mut stream = ctx.handle.submit(req).await?;
    if cancel_flag.load(Ordering::Acquire) {
        let _ = ctx.handle.cancel(request_id).await;
    }
    while let Some(item) = stream.recv().await {
        let _ = item?;
    }
    Ok(())
}

async fn emit_cancelled(ctx: &SessionRunner, request_id: RequestId) {
    let _ = ctx
        .event_tx
        .send(EngineEvent::TurnFinished {
            request_id,
            reason: FinishReason::Cancelled,
        })
        .await;
}

async fn run_generate(
    ctx: &SessionRunner,
    request_id: RequestId,
    snapshot: &ConversationSnapshot,
    speaker: String,
    generation: &GenerationOptions,
) -> Result<()> {
    let cancel_flag = ctx.cancel_flag(request_id);
    if cancel_flag.load(Ordering::Acquire) {
        emit_cancelled(ctx, request_id).await;
        return Ok(());
    }
    let (tokens, media) = encode_turn_inputs(
        &ctx.assets,
        ctx.media.as_deref().map(MediaIngest::assets),
        snapshot,
        false,
    )?;
    if cancel_flag.load(Ordering::Acquire) {
        emit_cancelled(ctx, request_id).await;
        return Ok(());
    }
    let top_k = generation
        .top_k
        .map(|k| usize::try_from(k).map_err(|_| Error::invalid("top_k exceeds usize")))
        .transpose()?;
    let resolved = ctx.assets.resolve_chat_generation(&SamplingOverrides {
        temperature: generation.temperature,
        top_p: generation.top_p,
        top_k,
        seed: generation.seed,
        ..SamplingOverrides::default()
    })?;
    let eos_tokens = resolved.sampling.eos_tokens.clone();
    let max_new_tokens = usize::try_from(generation.max_tokens)
        .map_err(|_| Error::invalid("max_tokens exceeds usize"))?;
    let req = CanonicalRequest {
        id: request_id,
        model: ctx.handle.served().model,
        session: Some(ctx.session_id),
        input: RequestInput::Sequence {
            tokens: tokens.clone().into(),
            media,
        },
        workload: Workload::Generate { max_new_tokens },
        qos: Qos::default(),
        sampling: resolved.sampling,
        prefix_boundary: None,
        on_finish: FinishedState::Release,
        extensions: BTreeMap::new(),
    };
    let mut stream = ctx.handle.submit(req).await?;
    if cancel_flag.load(Ordering::Acquire) {
        let _ = ctx.handle.cancel(request_id).await;
    }
    let (token_tx, token_rx) = mpsc::channel::<u32>(TOKEN_PIPE_CAPACITY);
    let (speech_done_tx, speech_done_rx) = oneshot::channel::<Result<()>>();
    ctx.speech_tx
        .send(SpeechJob {
            request_id,
            speaker,
            user_prompt_tokens: tokens,
            token_rx,
            event_tx: ctx.event_tx.clone(),
            cancel_flag: Arc::clone(&cancel_flag),
            done_tx: speech_done_tx,
        })
        .await
        .map_err(|_| Error::invalid("omni speech worker stopped"))?;

    let finish_reason = forward_thinker_stream(
        ctx,
        request_id,
        &mut stream,
        &token_tx,
        &eos_tokens,
        &cancel_flag,
    )
    .await?;
    drop(token_tx);
    if let Ok(Err(err)) = speech_done_rx.await
        && !cancel_flag.load(Ordering::Acquire)
    {
        return Err(err);
    }
    let _ = ctx
        .event_tx
        .send(EngineEvent::TurnFinished {
            request_id,
            reason: finish_reason,
        })
        .await;
    Ok(())
}

async fn forward_thinker_stream(
    ctx: &SessionRunner,
    request_id: RequestId,
    stream: &mut mpsc::Receiver<Result<EngineOutput>>,
    token_tx: &mpsc::Sender<u32>,
    eos_tokens: &[u32],
    cancel_flag: &AtomicBool,
) -> Result<FinishReason> {
    let mut decoder = ctx.assets.reply_stream_decoder();
    let mut finish_reason = FinishReason::Completed;
    while let Some(item) = stream.recv().await {
        match item? {
            EngineOutput::Token { token, .. } => {
                if eos_tokens.contains(&token) {
                    continue;
                }
                // Always emit one event per token so realtime history keeps exact 1:1 token-to-frame
                // alignment across multi-byte UTF-8 boundaries.
                let piece = decoder.push(token).unwrap_or_default();
                let _ = ctx
                    .event_tx
                    .send(EngineEvent::TranscriptDelta {
                        request_id,
                        token_id: token,
                        text: piece,
                    })
                    .await;
                let _ = token_tx.send(token).await;
            }
            EngineOutput::AudioFrame { pcm24k, .. } => {
                let _ = ctx
                    .event_tx
                    .send(EngineEvent::AudioFrame { request_id, pcm24k })
                    .await;
            }
            EngineOutput::Finished(done) => {
                if matches!(done.reason, FinishReason::Cancelled) {
                    cancel_flag.store(true, Ordering::Release);
                }
                finish_reason = done.reason;
            }
        }
    }
    let _ = decoder.finish();
    Ok(finish_reason)
}

#[cfg(test)]
mod tests;
