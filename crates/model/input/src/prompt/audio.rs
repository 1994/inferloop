//! Audio prompts: log-mel features per clip and one placeholder token per encoder row.
use super::reject_foreign_placeholders;
use super::{ExpandedPrompt, MediaLayout, MediaSpan, expand_placeholders, placeholders};
use crate::audio::LogMel;
use crate::text::TextAssets;
use infer_core::{Error, Result};
use infer_ir::Modality;
use infer_spi::{EncoderTower, ImportedModel};
use std::ops::Range;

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
