//! Transport-independent full-duplex session state machine.
use crate::constants::{
    INPUT_SAMPLE_RATE_HZ, OUTPUT_SAMPLE_RATE_HZ, TALKER_FRAME_DURATION_MS, WINDOW_SAMPLES_16K,
};
use crate::history::{AssistantToken, ConversationLog, ConversationSnapshot};
use crate::protocol::{AudioOutFrame, ClientEvent, ServerEvent, VadPatch};
use crate::types::{
    GenerationOptions, ReplyId, ResponseDoneReason, SessionConfig, SessionState, VadConfig,
};
use crate::vad::{EnergyVad, VadEvent};
use infer_core::{CancelSource, ErrorCode, FinishReason, RequestId, Result, SessionId};
use std::mem::take;
use std::sync::Arc;
use tracing::{debug, info, warn};

/// Narrow engine interface driven by [`RealtimeSession`].
///
/// Every method is called synchronously from the async session driver loop, so implementations
/// **must** be non-blocking command enqueues and must never wait on device work, I/O, or channel
/// capacity.
pub trait SessionEngine {
    /// Allocate a fresh monotonic request identifier without blocking.
    ///
    /// # Errors
    /// Returns an invariant error if request identities are exhausted.
    fn allocate_request_id(&mut self) -> Result<RequestId>;

    /// Enqueue a prefill-only `Workload::Extend` request over complete 8 s audio windows without
    /// blocking.
    ///
    /// # Errors
    /// Returns a scheduling, capacity, or lifecycle error if the engine rejects submission.
    fn submit_extend(
        &mut self,
        request_id: RequestId,
        snapshot: ConversationSnapshot,
    ) -> Result<()>;

    /// Enqueue an assistant `Generate` turn producing interleaved text tokens and audio frames
    /// without blocking.
    ///
    /// # Errors
    /// Returns a scheduling, capacity, or lifecycle error if the engine rejects submission.
    fn submit_generate(
        &mut self,
        request_id: RequestId,
        reply_id: ReplyId,
        snapshot: ConversationSnapshot,
        speaker: &str,
        generation: &GenerationOptions,
    ) -> Result<()>;

    /// Enqueue cancellation for an active or queued `Extend` / `Generate` request without
    /// blocking.
    ///
    /// # Errors
    /// Returns an error if the cancellation command could not be delivered.
    fn cancel(&mut self, request_id: RequestId, source: CancelSource) -> Result<()>;
}

/// Engine events delivered back into [`RealtimeSession`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineEvent {
    /// A background `Extend` prefill finished.
    ExtendFinished {
        /// Request ID returned to `submit_extend`.
        request_id: RequestId,
    },
    /// Thinker committed one text token for the active `Generate` turn.
    TranscriptDelta {
        /// Request ID of the `Generate` turn.
        request_id: RequestId,
        /// Vocabulary token ID produced by thinker.
        token_id: u32,
        /// Decoded UTF-8 text piece for this token.
        text: String,
    },
    /// Vocoder finalized one 24 kHz audio frame (`1920` samples / 80 ms) for `Generate`.
    AudioFrame {
        /// Request ID of the `Generate` turn.
        request_id: RequestId,
        /// Finalized 24 kHz mono PCM16 samples.
        pcm24k: Vec<i16>,
    },
    /// Active `Generate` turn reached a terminal state inside the engine.
    TurnFinished {
        /// Request ID of the `Generate` turn.
        request_id: RequestId,
        /// Engine termination reason.
        reason: FinishReason,
    },
    /// Engine failed while executing an `Extend` or `Generate` request.
    Error {
        /// Failed engine request ID.
        request_id: RequestId,
        /// Diagnostic failure description.
        message: String,
    },
}

/// Reusable outbound buffer filled by [`RealtimeSession`] transitions.
#[derive(Debug, Default)]
pub struct SessionEffects {
    /// JSON control events to transmit to the client in order.
    pub events: Vec<ServerEvent>,
    /// Binary PCM16 audio frames to transmit to the client in order.
    pub audio: Vec<AudioOutFrame>,
}

impl SessionEffects {
    /// Clear previously accumulated outbound events and audio while retaining vector capacities.
    pub fn clear(&mut self) {
        self.events.clear();
        self.audio.clear();
    }
}

struct ActiveReply {
    reply_id: ReplyId,
    tokens: Vec<AssistantToken>,
    audio_frames: usize,
    frame_seq: u32,
    played_ms: Option<u64>,
    cancel_cause: ResponseDoneReason,
}

/// Stateful controller coordinating VAD, `Extend` prefill windows, `Generate` replies, and barge-in.
pub struct RealtimeSession {
    session_id: SessionId,
    config: SessionConfig,
    state: SessionState,
    vad: EnergyVad,
    vad_events: Vec<VadEvent>,
    history: ConversationLog,
    next_reply_id: ReplyId,
    in_flight_extends: Vec<RequestId>,
    pending_windows: Vec<Arc<[i16]>>,
    tail_samples: Vec<i16>,
    uncommitted_samples: usize,
    speech_active: bool,
    pending_commit_after_interrupt: bool,
    active_reply: Option<ActiveReply>,
}

impl RealtimeSession {
    /// Create a validated session controller together with its initial `session.ready` event.
    ///
    /// # Errors
    /// Rejects invalid [`SessionConfig`] settings.
    pub fn new(session_id: SessionId, config: SessionConfig) -> Result<(Self, ServerEvent)> {
        config.validate()?;
        let vad = EnergyVad::new(config.vad)?;
        let ready = ServerEvent::SessionReady {
            session_id: session_id.to_string(),
            input_sample_rate_hz: INPUT_SAMPLE_RATE_HZ,
            output_sample_rate_hz: OUTPUT_SAMPLE_RATE_HZ,
            frame_duration_ms: TALKER_FRAME_DURATION_MS,
        };
        let session = Self {
            session_id,
            config,
            state: SessionState::Listening,
            vad,
            vad_events: Vec::new(),
            history: ConversationLog::default(),
            next_reply_id: ReplyId::ONE,
            in_flight_extends: Vec::new(),
            pending_windows: Vec::new(),
            tail_samples: Vec::new(),
            uncommitted_samples: 0,
            speech_active: false,
            pending_commit_after_interrupt: false,
            active_reply: None,
        };
        Ok((session, ready))
    }

    /// Current high-level session state.
    #[must_use]
    pub const fn state(&self) -> SessionState {
        self.state
    }

    /// Current validated session configuration.
    #[must_use]
    pub const fn config(&self) -> &SessionConfig {
        &self.config
    }

    /// Committed conversation log for inspection or testing.
    #[must_use]
    pub const fn history(&self) -> &ConversationLog {
        &self.history
    }

    /// Handle an upstream chunk of 16 kHz mono PCM16 audio samples.
    ///
    /// # Errors
    /// Propagates unexpected engine submission/cancellation errors; protocol-level capacity
    /// limits on a single audio turn are surfaced as [`ServerEvent::Error`].
    pub fn on_audio_pcm16(
        &mut self,
        samples: &[i16],
        engine: &mut impl SessionEngine,
        effects: &mut SessionEffects,
    ) -> Result<()> {
        effects.clear();
        if samples.is_empty() {
            return Ok(());
        }
        if !self.config.vad.enabled {
            return self.push_manual_audio(samples, engine, effects);
        }
        self.vad.push_into(samples, &mut self.vad_events);
        let events = take(&mut self.vad_events);
        for event in &events {
            self.handle_vad_event(event, engine, effects)?;
        }
        self.vad_events = events;
        self.vad_events.clear();
        Ok(())
    }

    /// Handle one decoded [`ClientEvent`].
    ///
    /// # Errors
    /// Propagates engine submission or cancellation errors.
    pub fn on_client_event(
        &mut self,
        event: ClientEvent,
        engine: &mut impl SessionEngine,
        effects: &mut SessionEffects,
    ) -> Result<()> {
        effects.clear();
        match event {
            ClientEvent::SessionConfigure {
                speaker,
                turn_detection,
                vad,
                generation,
            } => {
                self.configure(speaker, turn_detection, vad, generation, effects);
            }
            ClientEvent::InputCommit => self.handle_input_commit(engine, effects)?,
            ClientEvent::InputText { text } => self.handle_input_text(text, engine, effects)?,
            ClientEvent::ResponseCancel => self.handle_response_cancel(engine)?,
            ClientEvent::PlaybackPosition {
                reply_id,
                played_ms,
            } => self.handle_playback_position(reply_id, played_ms),
        }
        Ok(())
    }

    /// Handle one asynchronous [`EngineEvent`].
    ///
    /// # Errors
    /// Propagates engine submission/cancellation failures triggered by queued user turns.
    pub fn on_engine_event(
        &mut self,
        event: EngineEvent,
        engine: &mut impl SessionEngine,
        effects: &mut SessionEffects,
    ) -> Result<()> {
        effects.clear();
        match event {
            EngineEvent::ExtendFinished { request_id } => {
                self.in_flight_extends.retain(|id| *id != request_id);
            }
            EngineEvent::TranscriptDelta {
                request_id,
                token_id,
                text,
            } => self.handle_transcript_delta(request_id, token_id, text, effects),
            EngineEvent::AudioFrame { request_id, pcm24k } => {
                self.handle_audio_frame(request_id, pcm24k, effects);
            }
            EngineEvent::TurnFinished { request_id, reason } => {
                self.handle_turn_finished(request_id, &reason, engine, effects)?;
            }
            EngineEvent::Error {
                request_id,
                message,
            } => self.handle_engine_error(request_id, message, engine, effects)?,
        }
        Ok(())
    }

    /// Cancel all in-flight engine work when the client transport disconnects.
    ///
    /// # Errors
    /// Propagates engine cancellation delivery failures.
    pub fn on_disconnect(&mut self, engine: &mut impl SessionEngine) -> Result<()> {
        for extend_id in take(&mut self.in_flight_extends) {
            engine.cancel(extend_id, CancelSource::ClientDisconnected)?;
        }
        match self.state {
            SessionState::Responding { request_id, .. }
            | SessionState::Interrupted { request_id, .. } => {
                engine.cancel(request_id, CancelSource::ClientDisconnected)?;
            }
            SessionState::Listening => {}
        }
        self.clear_uncommitted_audio();
        self.active_reply = None;
        self.state = SessionState::Listening;
        self.pending_commit_after_interrupt = false;
        self.vad.reset();
        Ok(())
    }

    fn push_manual_audio(
        &mut self,
        samples: &[i16],
        engine: &mut impl SessionEngine,
        effects: &mut SessionEffects,
    ) -> Result<()> {
        match self.state {
            SessionState::Listening | SessionState::Interrupted { .. } => {
                let emit_extend = matches!(self.state, SessionState::Listening);
                self.append_turn_audio(samples, emit_extend, engine, effects)?;
            }
            SessionState::Responding { .. } => {
                push_error(
                    effects,
                    ErrorCode::Conflict,
                    "cannot stream manual audio while response is active without response.cancel",
                );
            }
        }
        Ok(())
    }

    fn handle_vad_event(
        &mut self,
        event: &VadEvent,
        engine: &mut impl SessionEngine,
        effects: &mut SessionEffects,
    ) -> Result<()> {
        match event {
            VadEvent::SpeechStarted { preroll } => {
                self.speech_active = true;
                match self.state {
                    SessionState::Listening => {
                        effects.events.push(ServerEvent::SpeechStarted);
                        self.append_turn_audio(preroll, true, engine, effects)?;
                    }
                    SessionState::Responding {
                        reply_id,
                        request_id,
                    } => {
                        info!(session = %self.session_id, reply_id = reply_id.get(), "barge-in interrupted reply");
                        if let Some(active) = &mut self.active_reply {
                            active.cancel_cause = ResponseDoneReason::Interrupted;
                        }
                        self.state = SessionState::Interrupted {
                            reply_id,
                            request_id,
                        };
                        effects.events.push(ServerEvent::SpeechStarted);
                        self.append_turn_audio(preroll, false, engine, effects)?;
                        engine.cancel(request_id, CancelSource::Requested)?;
                    }
                    SessionState::Interrupted { .. } => {
                        self.pending_commit_after_interrupt = false;
                        effects.events.push(ServerEvent::SpeechStarted);
                        self.append_turn_audio(preroll, false, engine, effects)?;
                    }
                }
            }
            VadEvent::SpeechAudio(samples) => {
                if self.speech_active {
                    let emit_extend = matches!(self.state, SessionState::Listening);
                    self.append_turn_audio(samples, emit_extend, engine, effects)?;
                }
            }
            VadEvent::SpeechStopped => {
                self.speech_active = false;
                effects.events.push(ServerEvent::SpeechStopped);
                if matches!(self.state, SessionState::Listening) {
                    self.commit_audio_turn(engine, effects)?;
                } else if matches!(self.state, SessionState::Interrupted { .. }) {
                    self.pending_commit_after_interrupt = true;
                }
            }
        }
        Ok(())
    }

    fn append_turn_audio(
        &mut self,
        samples: &[i16],
        emit_extend: bool,
        engine: &mut impl SessionEngine,
        effects: &mut SessionEffects,
    ) -> Result<()> {
        let Some(new_total) = self.uncommitted_samples.checked_add(samples.len()) else {
            push_error(
                effects,
                ErrorCode::Capacity,
                "uncommitted user audio turn exceeds size limit",
            );
            return Ok(());
        };
        if new_total > self.config.max_turn_audio_samples {
            push_error(
                effects,
                ErrorCode::Capacity,
                format!(
                    "uncommitted user audio turn exceeds {} samples",
                    self.config.max_turn_audio_samples
                ),
            );
            return Ok(());
        }
        self.uncommitted_samples = new_total;
        self.tail_samples.extend_from_slice(samples);
        let mut new_windows = false;
        while self.tail_samples.len() >= WINDOW_SAMPLES_16K {
            let remainder = self.tail_samples.split_off(WINDOW_SAMPLES_16K);
            let window = take(&mut self.tail_samples);
            self.pending_windows.push(Arc::from(window));
            self.tail_samples = remainder;
            new_windows = true;
        }
        if emit_extend && new_windows {
            self.submit_extend_windows(engine)?;
        }
        Ok(())
    }

    fn submit_extend_windows(&mut self, engine: &mut impl SessionEngine) -> Result<()> {
        if self.pending_windows.is_empty() {
            return Ok(());
        }
        // Let earlier in-flight Extend requests complete so runtime prefix convergence reuses them.
        let request_id = engine.allocate_request_id()?;
        let snapshot = self
            .history
            .snapshot_with_audio_windows(&self.pending_windows);
        engine.submit_extend(request_id, snapshot)?;
        self.in_flight_extends.push(request_id);
        debug!(
            session = %self.session_id,
            request_id = request_id.get(),
            windows = self.pending_windows.len(),
            "submitted Extend audio windows"
        );
        Ok(())
    }

    fn configure(
        &mut self,
        speaker: Option<String>,
        turn_detection: Option<bool>,
        vad_patch: Option<VadPatch>,
        generation: Option<GenerationOptions>,
        effects: &mut SessionEffects,
    ) {
        let mut updated = self.config.clone();
        if let Some(name) = speaker {
            updated.speaker = name;
        }
        if let Some(enabled) = turn_detection {
            updated.vad.enabled = enabled;
        }
        if let Some(patch) = vad_patch {
            apply_vad_patch(&mut updated.vad, patch);
        }
        if let Some(options) = generation {
            updated.generation = options;
        }
        if let Err(err) = updated.validate() {
            push_error(effects, err.code, err.message);
            return;
        }
        if let Err(err) = self.vad.reconfigure(updated.vad) {
            push_error(effects, err.code, err.message);
            return;
        }
        if !updated.vad.enabled {
            self.speech_active = false;
        }
        self.config = updated;
    }

    fn handle_input_commit(
        &mut self,
        engine: &mut impl SessionEngine,
        effects: &mut SessionEffects,
    ) -> Result<()> {
        if self.config.vad.enabled {
            let trailing = self.vad.take_pending();
            if !trailing.is_empty() {
                self.append_turn_audio(&trailing, false, engine, effects)?;
            }
            self.vad.reset();
            self.speech_active = false;
        }
        match self.state {
            SessionState::Listening => {
                if self.uncommitted_samples == 0 {
                    push_error(
                        effects,
                        ErrorCode::InvalidInput,
                        "input.commit requires non-empty audio",
                    );
                    return Ok(());
                }
                self.commit_audio_turn(engine, effects)?;
            }
            SessionState::Interrupted { .. } => {
                if self.uncommitted_samples == 0 {
                    push_error(
                        effects,
                        ErrorCode::InvalidInput,
                        "input.commit requires non-empty audio",
                    );
                    return Ok(());
                }
                self.pending_commit_after_interrupt = true;
            }
            SessionState::Responding { .. } => {
                push_error(
                    effects,
                    ErrorCode::Conflict,
                    "cannot commit audio while a response is active",
                );
            }
        }
        Ok(())
    }

    fn handle_input_text(
        &mut self,
        text: String,
        engine: &mut impl SessionEngine,
        effects: &mut SessionEffects,
    ) -> Result<()> {
        if text.trim().is_empty() {
            push_error(
                effects,
                ErrorCode::InvalidInput,
                "input.text must not be empty",
            );
            return Ok(());
        }
        if !matches!(self.state, SessionState::Listening) {
            push_error(
                effects,
                ErrorCode::Conflict,
                "cannot submit input.text while a response is active",
            );
            return Ok(());
        }
        self.clear_uncommitted_audio();
        self.vad.reset();
        self.speech_active = false;
        self.history.commit_user_text(text);
        self.start_generate(engine, effects)
    }

    fn handle_response_cancel(&mut self, engine: &mut impl SessionEngine) -> Result<()> {
        if let SessionState::Responding {
            reply_id,
            request_id,
        } = self.state
        {
            if let Some(active) = &mut self.active_reply {
                active.cancel_cause = ResponseDoneReason::Cancelled;
            }
            self.state = SessionState::Interrupted {
                reply_id,
                request_id,
            };
            engine.cancel(request_id, CancelSource::Requested)?;
        }
        Ok(())
    }

    fn handle_playback_position(&mut self, reply_id_raw: u32, played_ms: u64) {
        let Ok(reply_id) = ReplyId::new(reply_id_raw) else {
            warn!(session = %self.session_id, reply_id = reply_id_raw, "ignoring invalid playback reply_id");
            return;
        };
        if let Some(active) = &mut self.active_reply
            && active.reply_id == reply_id
        {
            active.played_ms = Some(played_ms);
            return;
        }
        let _ = self
            .history
            .apply_late_playback_position(reply_id, played_ms);
    }

    fn handle_transcript_delta(
        &mut self,
        request_id: RequestId,
        token_id: u32,
        text: String,
        effects: &mut SessionEffects,
    ) {
        let SessionState::Responding {
            reply_id,
            request_id: active_id,
        } = self.state
        else {
            return;
        };
        if active_id != request_id {
            return;
        }
        if let Some(active) = &mut self.active_reply {
            active.tokens.push(AssistantToken {
                token_id,
                text: text.clone(),
            });
        }
        if !text.is_empty() {
            effects.events.push(ServerEvent::TranscriptDelta {
                reply_id: reply_id.get(),
                delta: text,
            });
        }
    }

    fn handle_audio_frame(
        &mut self,
        request_id: RequestId,
        pcm24k: Vec<i16>,
        effects: &mut SessionEffects,
    ) {
        let SessionState::Responding {
            reply_id,
            request_id: active_id,
        } = self.state
        else {
            return;
        };
        if active_id != request_id {
            return;
        }
        let Some(active) = &mut self.active_reply else {
            return;
        };
        let frame_seq = active.frame_seq;
        active.frame_seq = frame_seq.saturating_add(1);
        active.audio_frames += 1;
        effects.audio.push(AudioOutFrame {
            reply_id,
            frame_seq,
            pcm24k,
        });
    }

    fn handle_turn_finished(
        &mut self,
        request_id: RequestId,
        reason: &FinishReason,
        engine: &mut impl SessionEngine,
        effects: &mut SessionEffects,
    ) -> Result<()> {
        let matches_active = matches!(
            self.state,
            SessionState::Responding { request_id: id, .. }
                | SessionState::Interrupted { request_id: id, .. }
                if id == request_id
        );
        if !matches_active {
            return Ok(());
        }
        let Some(active) = self.active_reply.take() else {
            self.state = SessionState::Listening;
            return Ok(());
        };
        let done_reason = if matches!(self.state, SessionState::Interrupted { .. }) {
            self.history.commit_assistant_interrupted(
                active.reply_id,
                active.tokens,
                active.audio_frames,
                self.config.talker_preamble_frames,
                active.played_ms,
            );
            active.cancel_cause
        } else {
            self.history.commit_assistant_complete(&active.tokens);
            map_finish_reason(reason)
        };
        effects.events.push(ServerEvent::ResponseDone {
            reply_id: active.reply_id.get(),
            reason: done_reason,
        });
        self.state = SessionState::Listening;
        if take(&mut self.pending_commit_after_interrupt) && self.uncommitted_samples > 0 {
            self.commit_audio_turn(engine, effects)?;
        } else if !self.pending_windows.is_empty() {
            self.submit_extend_windows(engine)?;
        }
        Ok(())
    }

    fn handle_engine_error(
        &mut self,
        request_id: RequestId,
        message: String,
        engine: &mut impl SessionEngine,
        effects: &mut SessionEffects,
    ) -> Result<()> {
        if let Some(pos) = self
            .in_flight_extends
            .iter()
            .position(|id| *id == request_id)
        {
            self.in_flight_extends.swap_remove(pos);
            push_error(effects, ErrorCode::Backend, message);
            return Ok(());
        }
        let matches_active = matches!(
            self.state,
            SessionState::Responding { request_id: id, .. }
                | SessionState::Interrupted { request_id: id, .. }
                if id == request_id
        );
        if !matches_active {
            return Ok(());
        }
        if let Some(active) = self.active_reply.take() {
            push_error(effects, ErrorCode::Backend, message);
            effects.events.push(ServerEvent::ResponseDone {
                reply_id: active.reply_id.get(),
                reason: ResponseDoneReason::Failed,
            });
        }
        self.state = SessionState::Listening;
        if take(&mut self.pending_commit_after_interrupt) && self.uncommitted_samples > 0 {
            self.commit_audio_turn(engine, effects)?;
        } else if !self.pending_windows.is_empty() {
            self.submit_extend_windows(engine)?;
        }
        Ok(())
    }

    fn commit_audio_turn(
        &mut self,
        engine: &mut impl SessionEngine,
        effects: &mut SessionEffects,
    ) -> Result<()> {
        let mut segments = take(&mut self.pending_windows);
        if !self.tail_samples.is_empty() {
            segments.push(Arc::from(take(&mut self.tail_samples)));
        }
        self.uncommitted_samples = 0;
        if segments.is_empty() {
            return Ok(());
        }
        self.history.commit_user_audio(segments);
        self.start_generate(engine, effects)
    }

    fn start_generate(
        &mut self,
        engine: &mut impl SessionEngine,
        effects: &mut SessionEffects,
    ) -> Result<()> {
        let reply_id = self.next_reply_id;
        self.next_reply_id = reply_id.next()?;
        let request_id = engine.allocate_request_id()?;
        let snapshot = self.history.snapshot();
        engine.submit_generate(
            request_id,
            reply_id,
            snapshot,
            &self.config.speaker,
            &self.config.generation,
        )?;
        self.active_reply = Some(ActiveReply {
            reply_id,
            tokens: Vec::new(),
            audio_frames: 0,
            frame_seq: 0,
            played_ms: None,
            cancel_cause: ResponseDoneReason::Interrupted,
        });
        self.state = SessionState::Responding {
            reply_id,
            request_id,
        };
        effects.events.push(ServerEvent::ResponseStarted {
            reply_id: reply_id.get(),
        });
        Ok(())
    }

    fn clear_uncommitted_audio(&mut self) {
        self.pending_windows.clear();
        self.tail_samples.clear();
        self.uncommitted_samples = 0;
    }
}

const fn apply_vad_patch(vad: &mut VadConfig, patch: VadPatch) {
    if let Some(threshold) = patch.energy_threshold {
        vad.energy_threshold = threshold;
    }
    if let Some(start_frames) = patch.start_frames {
        vad.start_frames = start_frames;
    }
    if let Some(hangover_ms) = patch.hangover_ms {
        vad.hangover_ms = hangover_ms;
    }
}

const fn map_finish_reason(reason: &FinishReason) -> ResponseDoneReason {
    match reason {
        FinishReason::Completed | FinishReason::Eos | FinishReason::Length => {
            ResponseDoneReason::Completed
        }
        FinishReason::Cancelled => ResponseDoneReason::Cancelled,
        FinishReason::Deadline | FinishReason::Failed(_) => ResponseDoneReason::Failed,
    }
}

fn push_error(effects: &mut SessionEffects, code: ErrorCode, message: impl Into<String>) {
    effects.events.push(ServerEvent::Error {
        code: code.as_str().to_owned(),
        message: message.into(),
    });
}
