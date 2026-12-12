//! Fixed-frame RMS energy voice activity detector with onset debounce and hangover.
use crate::constants::{PCM16_MAX_ABS, VAD_FRAME_MS, VAD_FRAME_SAMPLES_16K};
use crate::types::VadConfig;
use infer_core::Result;
use std::collections::VecDeque;
use std::mem::take;

/// Output events produced by feeding audio into [`EnergyVad`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VadEvent {
    /// Speech confirmed after `start_frames` active 20 ms frames; includes all buffered onset samples.
    SpeechStarted {
        /// Samples spanning the onset debounce window so speech starts unclipped.
        preroll: Vec<i16>,
    },
    /// Audio samples belonging to an already-active speech segment.
    SpeechAudio(Vec<i16>),
    /// Speech ended after `hangover_ms` of trailing silence.
    SpeechStopped,
}

/// Stateful RMS energy VAD operating on 20 ms frames (`320` samples at 16 kHz).
#[derive(Debug, Clone)]
pub struct EnergyVad {
    config: VadConfig,
    hangover_frames: u32,
    pending: Vec<i16>,
    preroll: VecDeque<[i16; VAD_FRAME_SAMPLES_16K]>,
    speaking: bool,
    onset_frames: usize,
    silence_frames: u32,
}

impl EnergyVad {
    /// Construct a validated [`EnergyVad`].
    ///
    /// # Errors
    /// Rejects invalid VAD parameters.
    pub fn new(config: VadConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            hangover_frames: config.hangover_ms.div_ceil(VAD_FRAME_MS),
            config,
            pending: Vec::with_capacity(VAD_FRAME_SAMPLES_16K),
            preroll: VecDeque::with_capacity(config.start_frames),
            speaking: false,
            onset_frames: 0,
            silence_frames: 0,
        })
    }

    /// Current VAD configuration.
    #[must_use]
    pub const fn config(&self) -> &VadConfig {
        &self.config
    }

    /// Whether the detector is currently inside an active speech segment.
    #[must_use]
    pub const fn is_speaking(&self) -> bool {
        self.speaking
    }

    /// Clear buffered partial frames, pre-roll history, and speech/silence counters.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.preroll.clear();
        self.speaking = false;
        self.onset_frames = 0;
        self.silence_frames = 0;
    }

    /// Take any sub-frame trailing samples accumulated since the last complete 20 ms frame.
    pub fn take_pending(&mut self) -> Vec<i16> {
        take(&mut self.pending)
    }

    /// Update configuration cleanly, preserving speech state if still enabled or resetting if disabled.
    ///
    /// # Errors
    /// Leaves existing configuration intact and returns an error if `config` is invalid.
    pub fn reconfigure(&mut self, config: VadConfig) -> Result<()> {
        config.validate()?;
        self.hangover_frames = config.hangover_ms.div_ceil(VAD_FRAME_MS);
        self.config = config;
        if config.enabled {
            while self.preroll.len() > config.start_frames {
                let _ = self.preroll.pop_front();
            }
        } else {
            self.reset();
        }
        Ok(())
    }

    /// Process an arbitrary slice of 16 kHz mono PCM16 samples and emit VAD transitions.
    pub fn push_into(&mut self, samples: &[i16], events: &mut Vec<VadEvent>) {
        events.clear();
        if !self.config.enabled || samples.is_empty() {
            return;
        }
        let mut cursor = samples;
        if !self.pending.is_empty() {
            let needed = VAD_FRAME_SAMPLES_16K - self.pending.len();
            let take_len = needed.min(cursor.len());
            self.pending.extend_from_slice(&cursor[..take_len]);
            cursor = &cursor[take_len..];
            if self.pending.len() == VAD_FRAME_SAMPLES_16K {
                let mut frame = [0i16; VAD_FRAME_SAMPLES_16K];
                frame.copy_from_slice(&self.pending);
                self.pending.clear();
                self.step_frame(&frame, events);
            }
        }
        let (frames, rem) = cursor.as_chunks::<VAD_FRAME_SAMPLES_16K>();
        for frame in frames {
            self.step_frame(frame, events);
        }
        if !rem.is_empty() {
            self.pending.extend_from_slice(rem);
        }
    }

    /// Convenience allocating form of [`Self::push_into`].
    #[must_use]
    pub fn push(&mut self, samples: &[i16]) -> Vec<VadEvent> {
        let mut events = Vec::new();
        self.push_into(samples, &mut events);
        events
    }

    fn step_frame(&mut self, frame: &[i16; VAD_FRAME_SAMPLES_16K], events: &mut Vec<VadEvent>) {
        let threshold = f64::from(self.config.energy_threshold);
        let active = frame_mean_sq_normalized(frame) >= threshold * threshold;
        if !self.speaking {
            if self.preroll.len() == self.config.start_frames {
                let _ = self.preroll.pop_front();
            }
            self.preroll.push_back(*frame);
            if active {
                self.onset_frames += 1;
                if self.onset_frames >= self.config.start_frames {
                    let preroll = drain_preroll(&mut self.preroll);
                    self.speaking = true;
                    self.onset_frames = 0;
                    self.silence_frames = 0;
                    events.push(VadEvent::SpeechStarted { preroll });
                }
            } else {
                self.onset_frames = 0;
            }
            return;
        }
        append_speech_audio(events, frame);
        if active {
            self.silence_frames = 0;
        } else {
            self.silence_frames += 1;
            if self.silence_frames >= self.hangover_frames {
                self.speaking = false;
                self.silence_frames = 0;
                events.push(VadEvent::SpeechStopped);
            }
        }
    }
}

fn drain_preroll(preroll: &mut VecDeque<[i16; VAD_FRAME_SAMPLES_16K]>) -> Vec<i16> {
    let mut out = Vec::with_capacity(preroll.len() * VAD_FRAME_SAMPLES_16K);
    while let Some(frame) = preroll.pop_front() {
        out.extend_from_slice(&frame);
    }
    out
}

fn append_speech_audio(events: &mut Vec<VadEvent>, frame: &[i16; VAD_FRAME_SAMPLES_16K]) {
    if let Some(VadEvent::SpeechAudio(buf)) = events.last_mut() {
        buf.extend_from_slice(frame);
    } else {
        events.push(VadEvent::SpeechAudio(frame.to_vec()));
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "VAD energy threshold compares 20ms mean-square normalized PCM amplitude"
)]
fn frame_mean_sq_normalized(frame: &[i16; VAD_FRAME_SAMPLES_16K]) -> f64 {
    let sum_sq: f64 = frame
        .iter()
        .map(|&s| {
            let norm = f64::from(s) / f64::from(PCM16_MAX_ABS);
            norm * norm
        })
        .sum();
    sum_sq / (VAD_FRAME_SAMPLES_16K as f64)
}
