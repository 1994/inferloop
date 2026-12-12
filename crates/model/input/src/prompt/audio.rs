//! Audio prompts: log-mel features per clip and one placeholder token per encoder row.
use super::reject_foreign_placeholders;
use super::{ExpandedPrompt, MediaLayout, MediaSpan, expand_placeholders, placeholders};
use crate::audio::LogMel;
use crate::text::TextAssets;
use infer_core::digest::lower_hex;
use infer_core::{Error, MediaId, Result};
use infer_ir::{MediaInput, MediaItem, MediaPixels, MediaSegment, Modality};
use infer_spi::{EncoderTower, ImportedModel};
use sha2::{Digest, Sha256};
use std::ops::Range;
use std::sync::Arc;

/// Identity domain for one segmented PCM-to-log-mel chunk.
const SEGMENT_PCM_DOMAIN: &[u8] = b"inferloop-audio-segment-pcm-logmel-v1\0";

/// One clip's features attached to a prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptAudio {
    /// Row-major `[bins, frames]` log-mel features.
    pub features: Vec<f32>,
    pub bins: usize,
    pub frames: usize,
}

/// A tokenized prompt whose audio placeholders are expanded, with the clips in prompt order.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedAudio {
    pub tokens: Vec<u32>,
    pub clips: Vec<PromptAudio>,
    /// Token range each clip's encoder rows occupy.
    pub spans: Vec<Range<usize>>,
}

/// One independently extracted segment of a segmented audio clip.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedAudioSegment {
    /// Row-major `[bins, frames]` log-mel features for this segment alone.
    pub features: Vec<f32>,
    pub bins: usize,
    pub frames: usize,
    /// Number of encoder placeholder tokens this segment contributes.
    pub rows: usize,
    /// Content digest of this segment's geometry and samples.
    pub digest: String,
}

/// One clip partitioned into fixed attention-window segments plus an optional tail segment.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentedClip {
    pub segments: Vec<PreparedAudioSegment>,
    pub bins: usize,
    pub total_frames: usize,
    pub total_rows: usize,
}

impl SegmentedClip {
    /// Build a segmented `MediaInput` occupying `span` in the expanded prompt.
    ///
    /// # Errors
    /// Rejects an empty clip or a span whose length disagrees with `self.total_rows`.
    pub fn into_media_input(self, id: MediaId, span: Range<usize>) -> Result<MediaInput> {
        if self.segments.is_empty() || span.len() != self.total_rows {
            return Err(Error::invalid(
                "segmented audio clip span disagrees with its encoder row count",
            ));
        }
        let mut cursor = span.start;
        let mut media_segments = Vec::with_capacity(self.segments.len());
        let mut clip_digest = Sha256::new();
        clip_digest.update(SEGMENT_PCM_DOMAIN);
        for segment in self.segments {
            let seg_end = cursor
                .checked_add(segment.rows)
                .ok_or_else(|| Error::invalid("audio segment span overflow"))?;
            clip_digest.update(segment.digest.as_bytes());
            clip_digest.update([0]);
            media_segments.push(MediaSegment {
                pixels: Arc::from(segment.features),
                grid: (1, segment.bins, segment.frames),
                span: cursor..seg_end,
                content_digest: segment.digest,
            });
            cursor = seg_end;
        }
        Ok(MediaInput {
            id,
            modality: Modality::Audio,
            content_digest: format!("sha256-segclip-v1:{}", lower_hex(&clip_digest.finalize())),
            item: Some(MediaItem {
                modality: Modality::Audio,
                pixels: MediaPixels::Segments(Arc::from(media_segments)),
                grid: (1, self.bins, self.total_frames),
                span,
            }),
        })
    }
}

/// Extracted segments for one or more clips without tokenization.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentedAudio {
    pub clips: Vec<SegmentedClip>,
}

/// A tokenized prompt whose audio placeholders are expanded for segmented clips.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedSegmentedAudio {
    pub tokens: Vec<u32>,
    pub clips: Vec<SegmentedClip>,
    /// Token range each clip's encoder rows occupy.
    pub spans: Vec<Range<usize>>,
}

/// The encoder tower a modality declares.
///
/// # Errors
/// Returns an unsupported error naming the modality when the family declares no tower for it.
pub fn require_tower<'a>(
    imported: &'a ImportedModel,
    modality: &Modality,
) -> Result<&'a EncoderTower> {
    imported
        .modalities
        .iter()
        .find(|plan| &plan.modality == modality)
        .and_then(|plan| plan.tower.as_ref())
        .ok_or_else(|| {
            Error::unsupported(format!(
                "model declares no {modality:?} encoder, yet the request carries {modality:?} media"
            ))
        })
}

/// Extract every clip's features and expand the audio placeholders of `text`.
///
/// `clips` hold mono samples at the extractor's sample rate, in prompt order.
///
/// # Errors
/// Rejects a model without an audio tower, an extractor whose bins disagree with the tower,
/// clips too short for one frame, and a placeholder count that disagrees with the clips.
pub fn prepare_audio(
    assets: &TextAssets,
    extractor: &LogMel,
    imported: &ImportedModel,
    text: &str,
    clips: &[&[f32]],
) -> Result<PreparedAudio> {
    let tokens = assets.encode(text, false)?;
    let modality = Modality::Audio;
    reject_foreign_placeholders(imported, &tokens, &modality)?;
    let tower = require_tower(imported, &modality)?;
    if extractor.bins() != tower.stem.height {
        return Err(Error::invalid(
            "audio feature bins disagree with the declared encoder",
        ));
    }
    let placeholder = *placeholders(imported, &modality)?
        .first()
        .ok_or_else(|| Error::invalid("audio declares no placeholder token"))?;
    let mut prepared = Vec::with_capacity(clips.len());
    let mut counts = Vec::with_capacity(clips.len());
    for samples in clips {
        let mut features = Vec::new();
        let frames = extractor.extract_into(samples, &mut features)?;
        counts.push(tower.stem.rows(frames)?);
        prepared.push(PromptAudio {
            features,
            bins: extractor.bins(),
            frames,
        });
    }
    let ExpandedPrompt { tokens, spans } = expand_placeholders(&tokens, &counts, placeholder)?;
    Ok(PreparedAudio {
        tokens,
        clips: prepared,
        spans,
    })
}

/// Segment each clip into `tower.window_frames()` windows and extract per-segment log-mel
/// features independently so completed prefix windows stay invariant as clips grow.
///
/// # Errors
/// Rejects a model without an audio tower, mismatched mel bins, short clips or non-finite samples.
pub fn prepare_segmented_audio(
    extractor: &LogMel,
    imported: &ImportedModel,
    clips: &[&[f32]],
) -> Result<SegmentedAudio> {
    let tower = require_tower(imported, &Modality::Audio)?;
    if extractor.bins() != tower.stem.height {
        return Err(Error::invalid(
            "audio feature bins disagree with the declared encoder",
        ));
    }
    let window_frames = tower.window_frames()?;
    let window_samples = extractor
        .samples_for_frames(window_frames)
        .ok_or_else(|| Error::invalid("audio window sample count overflow"))?;
    let mut prepared = Vec::with_capacity(clips.len());
    for samples in clips {
        prepared.push(segment_clip(extractor, tower, samples, window_samples)?);
    }
    Ok(SegmentedAudio { clips: prepared })
}

/// Segment audio clips into attention-window chunks, extract features, and expand placeholders.
///
/// # Errors
/// Rejects a missing audio tower, mismatched bins, short clips or placeholder count mismatch.
pub fn prepare_segmented_audio_prompt(
    assets: &TextAssets,
    extractor: &LogMel,
    imported: &ImportedModel,
    text: &str,
    clips: &[&[f32]],
) -> Result<PreparedSegmentedAudio> {
    let tokens = assets.encode(text, false)?;
    let modality = Modality::Audio;
    reject_foreign_placeholders(imported, &tokens, &modality)?;
    let placeholder = *placeholders(imported, &modality)?
        .first()
        .ok_or_else(|| Error::invalid("audio declares no placeholder token"))?;
    let segmented = prepare_segmented_audio(extractor, imported, clips)?;
    let counts: Vec<usize> = segmented.clips.iter().map(|c| c.total_rows).collect();
    let ExpandedPrompt { tokens, spans } = expand_placeholders(&tokens, &counts, placeholder)?;
    Ok(PreparedSegmentedAudio {
        tokens,
        clips: segmented.clips,
        spans,
    })
}

fn segment_clip(
    extractor: &LogMel,
    tower: &EncoderTower,
    samples: &[f32],
    window_samples: usize,
) -> Result<SegmentedClip> {
    let pad = extractor.n_fft() / 2;
    if samples.len() <= pad {
        return Err(Error::invalid(format!(
            "audio clip of {} samples is shorter than one analysis frame",
            samples.len()
        )));
    }
    let mut segments = Vec::with_capacity(samples.len().div_ceil(window_samples));
    let mut total_frames = 0usize;
    let mut total_rows = 0usize;
    let mut offset = 0usize;
    while offset < samples.len() {
        let end = offset.saturating_add(window_samples).min(samples.len());
        let slice = &samples[offset..end];
        offset = end;
        if slice.len() <= pad {
            if extractor.frames(slice.len()) == 0 {
                break;
            }
            let padded = reflect_tail_for_single_frame(slice, pad, extractor.hop())?;
            let segment = extract_segment(extractor, tower, &padded, slice)?;
            total_frames += segment.frames;
            total_rows += segment.rows;
            segments.push(segment);
            break;
        }
        let segment = extract_segment(extractor, tower, slice, slice)?;
        total_frames += segment.frames;
        total_rows += segment.rows;
        segments.push(segment);
    }
    Ok(SegmentedClip {
        segments,
        bins: extractor.bins(),
        total_frames,
        total_rows,
    })
}

fn extract_segment(
    extractor: &LogMel,
    tower: &EncoderTower,
    extraction_samples: &[f32],
    digest_samples: &[f32],
) -> Result<PreparedAudioSegment> {
    let mut features = Vec::new();
    let frames = extractor.extract_into(extraction_samples, &mut features)?;
    let rows = tower.stem.rows(frames)?;
    let digest = segment_digest(extractor, digest_samples)?;
    Ok(PreparedAudioSegment {
        features,
        bins: extractor.bins(),
        frames,
        rows,
        digest,
    })
}

fn reflect_tail_for_single_frame(slice: &[f32], pad: usize, hop: usize) -> Result<Vec<f32>> {
    let target = pad + 1;
    if target / hop != slice.len() / hop {
        return Err(Error::invalid(
            "audio tail segment cannot form a single analysis frame",
        ));
    }
    let mut extended = Vec::with_capacity(target);
    extended.extend_from_slice(slice);
    while extended.len() < target {
        let back = extended.len() - slice.len();
        let mirror = slice.len().saturating_sub(2 + back);
        extended.push(slice[mirror]);
    }
    Ok(extended)
}

fn segment_digest(extractor: &LogMel, samples: &[f32]) -> Result<String> {
    let mut hasher = Sha256::new();
    hasher.update(SEGMENT_PCM_DOMAIN);
    for value in [
        extractor.sampling_rate(),
        extractor.bins(),
        extractor.hop(),
        extractor.n_fft(),
    ] {
        hasher.update(
            u64::try_from(value)
                .map_err(|_| Error::invalid("audio segment geometry overflow"))?
                .to_le_bytes(),
        );
    }
    for &sample in samples {
        let canonical = if sample == 0.0 { 0.0f32 } else { sample };
        hasher.update(canonical.to_le_bytes());
    }
    Ok(format!("sha256-seg-v1:{}", lower_hex(&hasher.finalize())))
}

/// Align audio spans: each `(span, (1, bins, frames))` must hold one placeholder per encoder row.
/// Audio advances positions like text, so the layout carries no rotary coordinates.
pub(super) fn audio_layout<'a>(
    tokens: &[u32],
    grids: impl ExactSizeIterator<Item = (&'a Range<usize>, (usize, usize, usize))>,
    tower: &EncoderTower,
    placeholder: u32,
) -> Result<MediaLayout> {
    let mut spans = Vec::with_capacity(grids.len());
    let mut previous_end = 0usize;
    let mut aligned = 0usize;
    for (span, (temporal, bins, frames)) in grids {
        if span.start < previous_end || span.start >= span.end || span.end > tokens.len() {
            return Err(Error::invalid(
                "media spans must be ordered, disjoint and inside the prompt",
            ));
        }
        if temporal != 1 || bins != tower.stem.height || tower.stem.rows(frames)? != span.len() {
            return Err(Error::invalid("audio span disagrees with its features"));
        }
        if tokens[span.clone()]
            .iter()
            .any(|token| *token != placeholder)
        {
            return Err(Error::invalid(
                "media span does not hold the modality placeholder token",
            ));
        }
        aligned += span.len();
        previous_end = span.end;
        spans.push(MediaSpan {
            range: span.clone(),
            rotary: None,
        });
    }
    let declared = tokens.iter().filter(|token| **token == placeholder).count();
    if declared != aligned {
        return Err(Error::invalid(format!(
            "prompt holds {declared} media placeholders for {aligned} aligned tokens"
        )));
    }
    Ok(MediaLayout {
        spans,
        next_rotary: tokens.len(),
        positions: None,
    })
}

#[cfg(test)]
mod tests;
