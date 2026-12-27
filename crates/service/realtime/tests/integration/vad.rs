use crate::support::{silence_frames, speech_frames};
use infer_realtime::{EnergyVad, VAD_FRAME_SAMPLES_16K, VadConfig, VadEvent};
use std::assert_matches;
use std::iter::repeat_n;

#[test]
fn silence_and_short_impulses_do_not_trigger_speech() {
    let config = VadConfig {
        enabled: true,
        energy_threshold: 0.05,
        start_frames: 3,
        hangover_ms: 100,
    };
    let mut vad = EnergyVad::new(config).unwrap();
    assert_eq!(vad.push(&silence_frames(10)), Vec::new());
    // Two active frames (< start_frames = 3) followed by silence reset onset counter.
    assert_eq!(vad.push(&speech_frames(2, 4_000)), Vec::new());
    assert_eq!(vad.push(&silence_frames(1)), Vec::new());
    assert!(!vad.is_speaking());
    assert_eq!(vad.push(&speech_frames(2, 4_000)), Vec::new());
    assert!(!vad.is_speaking());
}

#[test]
fn speech_onset_emits_preroll_and_hangover_delays_stop() {
    let config = VadConfig {
        enabled: true,
        energy_threshold: 0.05,
        start_frames: 3,
        hangover_ms: 100, // 5 frames
    };
    let mut vad = EnergyVad::new(config).unwrap();

    // Distinguishable onset amplitudes per 20ms frame.
    let mut onset = Vec::new();
    for amp in [3_000i16, 4_000, 5_000] {
        onset.extend(repeat_n(amp, VAD_FRAME_SAMPLES_16K));
    }
    let events = vad.push(&onset);
    assert!(vad.is_speaking());
    assert_eq!(events.len(), 1);
    let VadEvent::SpeechStarted { preroll } = &events[0] else {
        panic!("expected SpeechStarted");
    };
    assert_eq!(preroll, &onset);

    // 4 silence frames (< 5 hangover frames) keep speaking active.
    let short_pause = vad.push(&silence_frames(4));
    assert!(vad.is_speaking());
    assert!(
        !short_pause
            .iter()
            .any(|e| matches!(e, VadEvent::SpeechStopped))
    );

    // 1 active frame resets hangover counter, then 5 silence frames close the segment.
    let _ = vad.push(&speech_frames(1, 4_000));
    assert!(vad.is_speaking());
    let stop = vad.push(&silence_frames(5));
    assert!(!vad.is_speaking());
    assert_matches!(stop.last(), Some(VadEvent::SpeechStopped));
}

#[test]
fn arbitrary_chunk_boundaries_match_frame_aligned_behavior() {
    let config = VadConfig {
        enabled: true,
        energy_threshold: 0.05,
        start_frames: 3,
        hangover_ms: 80, // 4 frames
    };
    let mut full = Vec::new();
    full.extend(silence_frames(4));
    full.extend(speech_frames(5, 6_000));
    full.extend(silence_frames(4));

    let mut aligned = EnergyVad::new(config).unwrap();
    let aligned_events = aligned.push(&full);

    let mut chunked = EnergyVad::new(config).unwrap();
    let mut chunked_events = Vec::new();
    for slice in full.chunks(113) {
        chunked_events.extend(chunked.push(slice));
    }

    let collect_summary = |events: &[VadEvent]| {
        let mut started = 0usize;
        let mut stopped = 0usize;
        let mut samples = Vec::new();
        for ev in events {
            match ev {
                VadEvent::SpeechStarted { preroll } => {
                    started += 1;
                    samples.extend_from_slice(preroll);
                }
                VadEvent::SpeechAudio(chunk) => samples.extend_from_slice(chunk),
                VadEvent::SpeechStopped => stopped += 1,
            }
        }
        (started, stopped, samples)
    };

    assert_eq!(
        collect_summary(&aligned_events),
        collect_summary(&chunked_events)
    );
}
