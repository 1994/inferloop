//! Timing, audio framing, and default VAD/session constants for `infer-realtime`.

/// Upstream client audio sample rate in Hz (matches `AuT` encoder input).
pub const INPUT_SAMPLE_RATE_HZ: u32 = 16_000;

/// Downstream server audio sample rate in Hz (matches code2wav output).
pub const OUTPUT_SAMPLE_RATE_HZ: u32 = 24_000;

/// Output samples emitted per talker/code2wav frame at 12.5 Hz.
pub const TALKER_FRAME_SAMPLES_24K: usize = 1_920;

/// Duration of one talker/code2wav audio frame in milliseconds.
pub const TALKER_FRAME_DURATION_MS: u64 = 80;

/// Whisper log-mel STFT hop length in 16 kHz samples (10 ms).
pub const MEL_HOP_SAMPLES_16K: usize = 160;

/// Mel frames per full 8 s audio encoder window.
pub const WINDOW_MEL_FRAMES: usize = 800;

/// 16 kHz PCM samples spanned by one full 8 s audio encoder window.
pub const WINDOW_SAMPLES_16K: usize = WINDOW_MEL_FRAMES * MEL_HOP_SAMPLES_16K;

/// Analysis frame duration for the energy VAD in milliseconds.
pub const VAD_FRAME_MS: u32 = 20;

/// 16 kHz PCM samples per 20 ms VAD analysis frame.
pub const VAD_FRAME_SAMPLES_16K: usize = 320;

/// Default normalized RMS threshold above which a 20 ms frame counts as speech.
pub const DEFAULT_VAD_ENERGY_THRESHOLD: f32 = 0.015;

/// Default number of consecutive active frames required to confirm speech onset.
pub const DEFAULT_VAD_START_FRAMES: usize = 3;

/// Default trailing silence duration before closing a user speech turn.
pub const DEFAULT_VAD_HANGOVER_MS: u32 = 500;

/// Maximum buffered duration for a single uncommitted user audio turn in seconds.
pub const DEFAULT_MAX_TURN_AUDIO_SECONDS: usize = 120;

/// Upstream client audio sample rate as `usize`.
const INPUT_SAMPLE_RATE_SAMPLES_PER_SECOND: usize = 16_000;

/// Maximum buffered 16 kHz samples for a single uncommitted user audio turn.
pub const DEFAULT_MAX_TURN_AUDIO_SAMPLES: usize =
    INPUT_SAMPLE_RATE_SAMPLES_PER_SECOND * DEFAULT_MAX_TURN_AUDIO_SECONDS;

/// Peak amplitude divisor for normalizing signed 16-bit PCM into `[-1.0, 1.0]`.
pub const PCM16_MAX_ABS: f32 = 32_768.0;

/// Fixed little-endian binary header size on downstream PCM frames (`reply_id` + `frame_seq`).
pub const AUDIO_HEADER_BYTES: usize = 8;

/// Default talker voice preset.
pub const DEFAULT_SPEAKER: &str = "chelsie";

/// Default maximum assistant generation tokens per turn.
pub const DEFAULT_MAX_TOKENS: u32 = 1_024;
