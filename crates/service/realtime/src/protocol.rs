//! Typed WebSocket control events and binary PCM16 framing for `/v1/omni/sessions`.
use crate::constants::AUDIO_HEADER_BYTES;
use crate::types::{GenerationOptions, ReplyId, ResponseDoneReason};
use infer_core::{Error, Result};
use serde::{Deserialize, Serialize};

/// Width in bytes of one 16-bit signed PCM sample.
const PCM16_SAMPLE_BYTES: usize = 2;
/// Width in bytes of one little-endian `u32` audio frame header field.
const HEADER_U32_BYTES: usize = 4;

/// Partial VAD configuration update accepted inside `session.configure`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct VadPatch {
    /// Optional updated normalized RMS threshold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_threshold: Option<f32>,
    /// Optional updated onset debounce frame count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_frames: Option<usize>,
    /// Optional updated trailing silence hangover duration in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hangover_ms: Option<u32>,
}

/// Control messages sent from client to server over WebSocket text frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ClientEvent {
    /// Update speaker, turn-detection mode, VAD thresholds, or generation parameters.
    #[serde(rename = "session.configure")]
    SessionConfigure {
        /// Optional updated speaker preset.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        speaker: Option<String>,
        /// Enable or disable automatic VAD turn detection.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        turn_detection: Option<bool>,
        /// Partial VAD parameter overrides.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        vad: Option<VadPatch>,
        /// Full generation parameter replacement.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        generation: Option<GenerationOptions>,
    },
    /// Commit buffered user audio when `turn_detection` is disabled (or commit early).
    #[serde(rename = "input.commit")]
    InputCommit,
    /// Submit a text user turn directly.
    #[serde(rename = "input.text")]
    InputText {
        /// User prompt text.
        text: String,
    },
    /// Cancel any currently active assistant reply.
    #[serde(rename = "response.cancel")]
    ResponseCancel,
    /// Report how many milliseconds of audio for `reply_id` the client has actually played.
    #[serde(rename = "playback.position")]
    PlaybackPosition {
        /// Reply ID being played.
        reply_id: u32,
        /// Elapsed audio playback position in milliseconds.
        played_ms: u64,
    },
}

/// Control messages sent from server to client over WebSocket text frames.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ServerEvent {
    /// Session handshake emitted immediately after WebSocket setup.
    #[serde(rename = "session.ready")]
    SessionReady {
        /// Unique identifier assigned to this session.
        session_id: String,
        /// Expected upstream client PCM16 sample rate in Hz (`16_000`).
        input_sample_rate_hz: u32,
        /// Server outbound PCM16 sample rate in Hz (`24_000`).
        output_sample_rate_hz: u32,
        /// Duration of one outbound talker frame in milliseconds (`80`).
        frame_duration_ms: u64,
    },
    /// Server VAD detected the beginning of user speech.
    #[serde(rename = "speech.started")]
    SpeechStarted,
    /// Server VAD detected the end of a user speech turn and committed generation.
    #[serde(rename = "speech.stopped")]
    SpeechStopped,
    /// Server started generating an assistant reply.
    #[serde(rename = "response.started")]
    ResponseStarted {
        /// Reply ID tagged on all subsequent deltas, audio frames, and `response.done`.
        reply_id: u32,
    },
    /// Incremental text piece of an active assistant reply.
    #[serde(rename = "transcript.delta")]
    TranscriptDelta {
        /// Active reply ID.
        reply_id: u32,
        /// Newly decoded UTF-8 text fragment.
        delta: String,
    },
    /// Terminal event closing one assistant reply.
    #[serde(rename = "response.done")]
    ResponseDone {
        /// Reply ID being closed.
        reply_id: u32,
        /// Completion or interruption cause.
        reason: ResponseDoneReason,
    },
    /// Actionable protocol or session error that does not close the WebSocket unless fatal.
    #[serde(rename = "error")]
    Error {
        /// Machine-readable error code.
        code: String,
        /// Human-readable diagnostic summary.
        message: String,
    },
}

/// Downbound 24 kHz mono PCM16 audio frame with its 8-byte header (`reply_id` + `frame_seq`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioOutFrame {
    /// Monotonic reply identity so clients drop stale frames after cancel/barge-in.
    pub reply_id: ReplyId,
    /// Zero-based sequential frame index within `reply_id`.
    pub frame_seq: u32,
    /// Little-endian 24 kHz mono PCM16 audio samples.
    pub pcm24k: Vec<i16>,
}

impl AudioOutFrame {
    /// Encode `[reply_id: u32 LE][frame_seq: u32 LE][pcm24k: i16 LE...]` into caller storage.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(AUDIO_HEADER_BYTES + self.pcm24k.len() * PCM16_SAMPLE_BYTES);
        out.extend_from_slice(&self.reply_id.get().to_le_bytes());
        out.extend_from_slice(&self.frame_seq.to_le_bytes());
        for sample in &self.pcm24k {
            out.extend_from_slice(&sample.to_le_bytes());
        }
    }

    /// Allocate and encode this frame into a new binary payload.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_into(&mut out);
        out
    }

    /// Decode one downstream binary frame.
    ///
    /// # Errors
    /// Returns an invalid-input error if the header is truncated, `reply_id` is zero, or the
    /// PCM payload byte count is not even.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < AUDIO_HEADER_BYTES {
            return Err(Error::invalid("outbound audio frame header is truncated"));
        }
        let (header, payload) = bytes.split_at(AUDIO_HEADER_BYTES);
        let (reply_bytes, seq_bytes) = header.split_at(HEADER_U32_BYTES);
        let reply_raw = u32::from_le_bytes(
            reply_bytes
                .try_into()
                .map_err(|_| Error::invalid("invalid reply_id header"))?,
        );
        let frame_seq = u32::from_le_bytes(
            seq_bytes
                .try_into()
                .map_err(|_| Error::invalid("invalid frame_seq header"))?,
        );
        let reply_id = ReplyId::new(reply_raw)?;
        let mut pcm24k = Vec::new();
        decode_pcm16_le_into(payload, &mut pcm24k)?;
        Ok(Self {
            reply_id,
            frame_seq,
            pcm24k,
        })
    }
}

/// Decode little-endian mono signed 16-bit PCM bytes into caller-owned sample storage.
///
/// # Errors
/// Returns an invalid-input error when `bytes.len()` is not a multiple of 2 bytes.
pub fn decode_pcm16_le_into(bytes: &[u8], out: &mut Vec<i16>) -> Result<()> {
    if !bytes.len().is_multiple_of(PCM16_SAMPLE_BYTES) {
        return Err(Error::invalid(
            "PCM16 binary frame byte length must be a multiple of 2",
        ));
    }
    out.clear();
    out.reserve(bytes.len() / PCM16_SAMPLE_BYTES);
    let (chunks, _) = bytes.as_chunks::<PCM16_SAMPLE_BYTES>();
    for &[lo, hi] in chunks {
        out.push(i16::from_le_bytes([lo, hi]));
    }
    Ok(())
}
