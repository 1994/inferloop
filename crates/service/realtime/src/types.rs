//! Core state, configuration, and reply-identity types for `infer-realtime`.
use crate::constants::{
    DEFAULT_MAX_TOKENS, DEFAULT_MAX_TURN_AUDIO_SAMPLES, DEFAULT_SPEAKER,
    DEFAULT_VAD_ENERGY_THRESHOLD, DEFAULT_VAD_HANGOVER_MS, DEFAULT_VAD_START_FRAMES, VAD_FRAME_MS,
};
use infer_core::{Error, RequestId, Result};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::num::NonZeroU32;

/// Monotonic per-session identifier for an assistant reply stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ReplyId(NonZeroU32);

impl ReplyId {
    /// First reply identity allocated in a new session (`1`).
    pub const ONE: Self = Self(NonZeroU32::MIN);

    /// Construct a reply ID from a raw nonzero integer.
    ///
    /// # Errors
    /// Returns an invalid-input error when `raw` is zero.
    pub fn new(raw: u32) -> Result<Self> {
        NonZeroU32::new(raw)
            .map(Self)
            .ok_or_else(|| Error::invalid("reply_id must be nonzero"))
    }

    /// Raw nonzero integer value.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }

    /// Allocate the strictly next reply ID.
    ///
    /// # Errors
    /// Returns an invariant error if the 32-bit reply counter overflows.
    pub fn next(self) -> Result<Self> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or_else(|| Error::invariant("session reply identities exhausted"))
    }
}

impl fmt::Display for ReplyId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Lifecycle state of a full-duplex voice session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionState {
    /// Accepting user audio/text and issuing background `Extend` prefills per 8 s window.
    Listening,
    /// Streaming one active assistant generation (`Generate`) back to the client.
    Responding {
        /// Monotonic ID attached to outbound text deltas and PCM frames.
        reply_id: ReplyId,
        /// Engine request handle for the in-flight `Generate` request.
        request_id: RequestId,
    },
    /// Barge-in or client cancellation requested; draining cancel completion before next reply.
    Interrupted {
        /// ID of the reply being cancelled.
        reply_id: ReplyId,
        /// Engine request handle being cancelled.
        request_id: RequestId,
    },
}

/// Terminal reason reported on `response.done`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseDoneReason {
    /// Assistant generation completed normally (or stopped cleanly at token budget).
    Completed,
    /// Client speech barge-in cancelled the active reply.
    Interrupted,
    /// Client requested `response.cancel` explicitly.
    Cancelled,
    /// Engine returned an execution error while generating the reply.
    Failed,
}

/// Configuration for server-side voice activity detection (VAD).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VadConfig {
    /// Whether server VAD automatically opens and commits speech turns.
    pub enabled: bool,
    /// Normalized RMS threshold in `(0.0, 1.0]` for classifying a 20 ms frame as speech.
    pub energy_threshold: f32,
    /// Consecutive active 20 ms frames required to trigger `speech.started`.
    pub start_frames: usize,
    /// Trailing silence duration in milliseconds before triggering `speech.stopped`.
    pub hangover_ms: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            energy_threshold: DEFAULT_VAD_ENERGY_THRESHOLD,
            start_frames: DEFAULT_VAD_START_FRAMES,
            hangover_ms: DEFAULT_VAD_HANGOVER_MS,
        }
    }
}

impl VadConfig {
    /// Validate VAD parameters.
    ///
    /// # Errors
    /// Rejects non-finite/out-of-range thresholds, zero `start_frames`, or sub-frame hangover.
    pub fn validate(&self) -> Result<()> {
        if !self.energy_threshold.is_finite()
            || self.energy_threshold <= 0.0
            || self.energy_threshold > 1.0
        {
            return Err(Error::invalid(
                "vad energy_threshold must be finite and within (0.0, 1.0]",
            ));
        }
        if self.start_frames == 0 {
            return Err(Error::invalid("vad start_frames must be positive"));
        }
        if self.hangover_ms < VAD_FRAME_MS {
            return Err(Error::invalid(format!(
                "vad hangover_ms must be at least {VAD_FRAME_MS}"
            )));
        }
        Ok(())
    }
}

/// Sampling and token-budget options for assistant generation turns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationOptions {
    /// Maximum output tokens per reply.
    pub max_tokens: u32,
    /// Optional sampling temperature (`>= 0.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Optional nucleus sampling mass in `(0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Optional top-k shortlist size (`>= 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// Optional deterministic base seed for the session/turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            max_tokens: DEFAULT_MAX_TOKENS,
            temperature: None,
            top_p: None,
            top_k: None,
            seed: None,
        }
    }
}

impl GenerationOptions {
    /// Validate generation options.
    ///
    /// # Errors
    /// Rejects zero `max_tokens`, negative/non-finite temperature, invalid `top_p`, or zero `top_k`.
    pub fn validate(&self) -> Result<()> {
        if self.max_tokens == 0 {
            return Err(Error::invalid("generation max_tokens must be positive"));
        }
        if let Some(temperature) = self.temperature
            && (!temperature.is_finite() || temperature < 0.0)
        {
            return Err(Error::invalid(
                "generation temperature must be finite and non-negative",
            ));
        }
        if let Some(top_p) = self.top_p
            && (!top_p.is_finite() || top_p <= 0.0 || top_p > 1.0)
        {
            return Err(Error::invalid(
                "generation top_p must be finite and within (0.0, 1.0]",
            ));
        }
        if self.top_k == Some(0) {
            return Err(Error::invalid("generation top_k must be positive"));
        }
        Ok(())
    }
}

/// Session-level voice, VAD, and truncation parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionConfig {
    /// Active talker voice preset identifier (part of talker prompt).
    pub speaker: String,
    /// Server-side VAD settings.
    pub vad: VadConfig,
    /// Assistant generation defaults for this session.
    pub generation: GenerationOptions,
    /// Number of talker preamble frames preceding the first text token frame.
    pub talker_preamble_frames: usize,
    /// Maximum 16 kHz samples retained for one uncommitted user turn.
    pub max_turn_audio_samples: usize,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            speaker: DEFAULT_SPEAKER.to_owned(),
            vad: VadConfig::default(),
            generation: GenerationOptions::default(),
            talker_preamble_frames: 0,
            max_turn_audio_samples: DEFAULT_MAX_TURN_AUDIO_SAMPLES,
        }
    }
}

impl SessionConfig {
    /// Validate the complete session configuration.
    ///
    /// # Errors
    /// Rejects an empty speaker name, zero audio cap, or invalid nested VAD/generation settings.
    pub fn validate(&self) -> Result<()> {
        if self.speaker.trim().is_empty() {
            return Err(Error::invalid("session speaker must not be empty"));
        }
        if self.max_turn_audio_samples == 0 {
            return Err(Error::invalid(
                "session max_turn_audio_samples must be positive",
            ));
        }
        self.vad.validate()?;
        self.generation.validate()?;
        Ok(())
    }
}
