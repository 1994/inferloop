//! Pure-host full-duplex omni session state machine, VAD, protocol types, and turn log.
//!
//! `infer-realtime` owns the session semantics (`Listening -> Responding -> Interrupted`), energy
//! VAD, 8 s `Extend` window staging, and playback-position truncation independently of HTTP,
//! WebSocket framing, and GPU execution backends.
mod constants;
mod history;
mod protocol;
mod session;
mod types;
mod vad;

pub use constants::{
    AUDIO_HEADER_BYTES, DEFAULT_MAX_TOKENS, DEFAULT_MAX_TURN_AUDIO_SAMPLES,
    DEFAULT_MAX_TURN_AUDIO_SECONDS, DEFAULT_SPEAKER, DEFAULT_VAD_ENERGY_THRESHOLD,
    DEFAULT_VAD_HANGOVER_MS, DEFAULT_VAD_START_FRAMES, INPUT_SAMPLE_RATE_HZ, MEL_HOP_SAMPLES_16K,
    OUTPUT_SAMPLE_RATE_HZ, PCM16_MAX_ABS, TALKER_FRAME_DURATION_MS, TALKER_FRAME_SAMPLES_24K,
    VAD_FRAME_MS, VAD_FRAME_SAMPLES_16K, WINDOW_MEL_FRAMES, WINDOW_SAMPLES_16K,
};
pub use history::{
    AssistantToken, ConversationLog, ConversationSnapshot, ConversationTurn,
    spoken_tokens_for_playback,
};
pub use protocol::{AudioOutFrame, ClientEvent, ServerEvent, VadPatch, decode_pcm16_le_into};
pub use session::{EngineEvent, RealtimeSession, SessionEffects, SessionEngine};
pub use types::{
    GenerationOptions, ReplyId, ResponseDoneReason, SessionConfig, SessionState, VadConfig,
};
pub use vad::{EnergyVad, VadEvent};
