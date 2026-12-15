//! Media in a prepared prompt: the data a backend receives and the alignment of every media item
//! with its placeholder tokens and rotary coordinates.
use super::mrope::{ROTARY_AXES, positions_from_grids};
use super::vision::merge_unit;
use crate::{EncoderTower, ImportedModel, ModalityEncoder};
use infer_core::{Error, Result};
use infer_ir::{MediaPlan, Modality};
use std::ops::Range;

/// One preprocessed image attached to a prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptImage {
    /// Patch vectors from an image processor.
    pub pixels: Vec<f32>,
    /// `(temporal, height, width)` patch grid.
    pub grid: (usize, usize, usize),
}

/// Number of merged visual tokens an image contributes.
/// # Errors
/// Rejects grids that do not divide by the merge unit or overflow.
pub fn visual_tokens(grid: (usize, usize, usize), encoder: &ModalityEncoder) -> Result<usize> {
    let unit = merge_unit(encoder)?;
    let patches = grid
        .0
        .checked_mul(grid.1)
        .and_then(|value| value.checked_mul(grid.2))
        .ok_or_else(|| Error::invalid("patch grid overflow"))?;
    if !patches.is_multiple_of(unit) {
        return Err(Error::invalid(
            "patch grid does not divide by the merge unit",
        ));
    }
    Ok(patches / unit)
}

/// Encoder of one modality, or an explicit failure when the model has none.
///
/// # Errors
/// Returns an unsupported error naming the modality when the family declares no encoder.
pub fn require_encoder<'a>(
    imported: &'a ImportedModel,
    modality: &Modality,
) -> Result<&'a ModalityEncoder> {
    imported
        .modalities
        .iter()
        .find(|plan| &plan.modality == modality)
        .and_then(|plan| plan.encoder.as_ref())
        .ok_or_else(|| {
            Error::unsupported(format!(
                "model declares no {modality:?} encoder, yet the request carries {modality:?} media"
            ))
        })
}

/// Placeholder token ids of one modality.
/// # Errors
/// Returns an unsupported error naming the modality when the family declares no placeholders.
pub fn placeholders<'a>(imported: &'a ImportedModel, modality: &Modality) -> Result<&'a [u32]> {
    imported
        .modalities
        .iter()
        .find(|plan| &plan.modality == modality)
        .map(|plan| plan.placeholder_tokens.as_slice())
        .filter(|tokens| !tokens.is_empty())
        .ok_or_else(|| {
            Error::unsupported(format!("model declares no {modality:?} placeholder tokens"))
        })
}

/// Reject placeholders of a modality the caller is not preparing.
///
/// A prompt may carry one modality per preparation call. Without this check a video token in an
/// image prompt would survive expansion and reach the model as ordinary text.
///
/// # Errors
/// Returns an unsupported error naming both modalities when a foreign placeholder is present.
pub fn reject_foreign_placeholders(
    imported: &ImportedModel,
    tokens: &[u32],
    modality: &Modality,
) -> Result<()> {
    for plan in &imported.modalities {
        if &plan.modality != modality
            && plan
                .placeholder_tokens
                .iter()
                .any(|token| tokens.contains(token))
        {
            return Err(Error::unsupported(format!(
                "prompt carries {:?} media while preparing {modality:?}",
                plan.modality
            )));
        }
    }
    Ok(())
}

/// One media item aligned with the prompt span it occupies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaSpan {
    /// Token range the item's embeddings replace.
    pub range: Range<usize>,
    /// Absolute three-axis rotary coordinate of every token in the span; absent for 1-D `RoPE`.
    pub rotary: Option<Vec<[usize; ROTARY_AXES]>>,
}

/// Media alignment of a prepared prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaLayout {
    /// Media spans, in placeholder order.
    pub spans: Vec<MediaSpan>,
    /// Next rotary coordinate after the prompt: where the first decoded token starts.
    pub next_rotary: usize,
    /// Three-axis coordinate of every prompt token; absent for 1-D `RoPE`.
    pub positions: Option<Vec<[usize; ROTARY_AXES]>>,
}

/// Align every media span with the placeholder tokens and rotary geometry of the model.
///
/// The embeddings themselves are validated and placed by [`place_visual_embeddings`]; callers
/// that already hold device tensors use this narrower contract to avoid copying them to the host.
///
/// # Errors
/// Rejects inconsistent span/media counts, a span that does not hold the modality placeholder, a
/// model without declared placeholders or a geometry that disagrees with the encoder.
pub fn media_layout(
    prepared: &PreparedPrompt,
    imported: &ImportedModel,
    modality: &Modality,
) -> Result<MediaLayout> {
    if prepared.spans.len() != prepared.images.len() {
        return Err(Error::invalid(
            "prepared prompt holds inconsistent media spans",
        ));
    }
    let grids = prepared
        .spans
        .iter()
        .zip(&prepared.images)
        .map(|(span, image)| (span, image.grid));
    media_layout_from_grids(&prepared.tokens, grids, imported, modality)
}

/// Align a request's retained media without copying its pixel payloads.
///
/// Only token and geometry metadata are read; the request retains all pixel ownership.
/// # Errors
/// Rejects invalid spans, placeholders, or media geometry.
pub fn media_plan_layout(plan: &MediaPlan, imported: &ImportedModel) -> Result<MediaLayout> {
    let grids = plan.items().iter().map(|item| (&item.span, item.grid));
    media_layout_from_grids(plan.prompt(), grids, imported, plan.modality())
}

fn media_layout_from_grids<'a, I>(
    tokens: &[u32],
    grids: I,
    imported: &ImportedModel,
    modality: &Modality,
) -> Result<MediaLayout>
where
    I: Iterator<Item = (&'a Range<usize>, (usize, usize, usize))> + Clone + ExactSizeIterator,
{
    if grids.len() == 0 {
        // A prompt that carries placeholders but no media would run them as ordinary text.
        if let Ok(declared) = placeholders(imported, modality)
            && let Some(placeholder) = declared.first()
            && tokens.contains(placeholder)
        {
            return Err(Error::invalid(
                "prompt holds media placeholders without media",
            ));
        }
        return Ok(MediaLayout {
            spans: Vec::new(),
            next_rotary: tokens.len(),
            positions: None,
        });
    }
    if let Ok(tower) = require_tower(imported, modality) {
        let placeholder = *placeholders(imported, modality)?
            .first()
            .ok_or_else(|| Error::invalid("media modality declares no placeholder token"))?;
        return audio_layout(tokens, grids, tower, placeholder);
    }
    let encoder = require_encoder(imported, modality)?;
    let merge = encoder.spatial_merge_size;
    if merge == 0 {
        return Err(Error::invalid("media encoder merge size must be nonzero"));
    }
    let placeholder = *placeholders(imported, modality)?
        .first()
        .ok_or_else(|| Error::invalid("media modality declares no placeholder token"))?;
    let (mut spans, expanded) = validate_spans(tokens, grids.clone(), placeholder, merge)?;
    let declared = tokens.iter().filter(|token| **token == placeholder).count();
    if declared != expanded {
        return Err(Error::invalid(format!(
            "prompt holds {declared} media placeholders for {expanded} aligned tokens"
        )));
    }
    let positions = if imported.model.position.multimodal_sections().is_empty() {
        None
    } else {
        Some(positions_from_grids(tokens.len(), grids, merge)?)
    };
    if let Some(positions) = &positions {
        for span in &mut spans {
            span.rotary = Some(positions[span.range.clone()].to_vec());
        }
    }
    let next_rotary = positions.as_ref().map_or(tokens.len(), |positions| {
        positions
            .iter()
            .filter_map(|coordinates| coordinates.iter().max().copied())
            .max()
            .unwrap_or(0)
            .saturating_add(1)
    });
    Ok(MediaLayout {
        spans,
        next_rotary,
        positions,
    })
}

/// Validate media spans against their grids and placeholder tokens.
fn validate_spans<'a>(
    tokens: &[u32],
    grids: impl ExactSizeIterator<Item = (&'a Range<usize>, (usize, usize, usize))>,
    placeholder: u32,
    merge: usize,
) -> Result<(Vec<MediaSpan>, usize)> {
    let mut spans = Vec::with_capacity(grids.len());
    let mut expanded = 0usize;
    let mut previous_end = 0usize;
    for (span, (temporal, height, width)) in grids {
        if span.start < previous_end || span.start >= span.end || span.end > tokens.len() {
            return Err(Error::invalid(
                "media spans must be ordered, disjoint and inside the prompt",
            ));
        }
        if tokens[span.clone()]
            .iter()
            .any(|token| *token != placeholder)
        {
            return Err(Error::invalid(
                "media span does not hold the modality placeholder token",
            ));
        }
        if temporal == 0
            || height == 0
            || width == 0
            || !height.is_multiple_of(merge)
            || !width.is_multiple_of(merge)
        {
            return Err(Error::invalid("media grid disagrees with the encoder"));
        }
        let expected = temporal
            .checked_mul(height / merge)
            .and_then(|value| value.checked_mul(width / merge))
            .ok_or_else(|| Error::invalid("media token count overflow"))?;
        if expected != span.len() {
            return Err(Error::invalid(format!(
                "media span holds {} tokens for a grid of {expected}",
                span.len()
            )));
        }
        expanded = expanded
            .checked_add(span.len())
            .ok_or_else(|| Error::invalid("media token count overflow"))?;
        previous_end = span.end;
        spans.push(MediaSpan {
            range: span.clone(),
            rotary: None,
        });
    }
    Ok((spans, expanded))
}

/// Visual token counts of every image, validated against the declared encoder.
/// # Errors
/// Rejects a model without an image encoder or a grid that disagrees with the merge unit.
pub fn image_token_counts(imported: &ImportedModel, images: &[PromptImage]) -> Result<Vec<usize>> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    let encoder = require_encoder(imported, &Modality::Image)?;
    images
        .iter()
        .map(|image| visual_tokens(image.grid, encoder))
        .collect()
}

/// A prompt with its media preprocessed and its placeholders expanded.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedPrompt {
    /// Token stream the model consumes.
    pub tokens: Vec<u32>,
    /// Preprocessed visual media (images or video clips), in placeholder order.
    pub images: Vec<PromptImage>,
    /// Token range each image's embeddings replace, in the same order.
    pub spans: Vec<Range<usize>>,
}

/// One visual embedding destined for a prompt position.
#[derive(Debug, Clone, PartialEq)]
pub struct VisualPlacement {
    /// Token position the embedding replaces.
    pub position: usize,
    /// Hidden state of that visual token.
    pub embedding: Vec<f32>,
    /// Absolute three-axis rotary coordinate; absent for ordinary one-dimensional `RoPE`.
    pub rotary_position: Option<[usize; ROTARY_AXES]>,
}

/// Align encoded media with the expanded prompt.
///
/// `embeddings[i]` is the flattened `tokens × hidden` output of the `i`-th media item's encoder.
/// Every span must hold exactly the placeholder tokens of that item and every embedding must match
/// its span length: a mismatch would silently shift the media relative to the text.
///
/// # Errors
/// Rejects a media/embedding count mismatch, a wrong embedding width, a span that does not hold the
/// placeholder token, or a model without declared placeholders.
pub fn place_visual_embeddings(
    prepared: &PreparedPrompt,
    imported: &ImportedModel,
    modality: &Modality,
    embeddings: &[Vec<f32>],
    hidden: usize,
) -> Result<Vec<VisualPlacement>> {
    let layout = media_layout(prepared, imported, modality)?;
    if layout.spans.len() != embeddings.len() {
        return Err(Error::invalid(format!(
            "prompt holds {} media spans for {} encodings",
            layout.spans.len(),
            embeddings.len()
        )));
    }
    let mut placements = Vec::new();
    for (span, encoded) in layout.spans.iter().zip(embeddings) {
        let tokens = span.range.len();
        let expected = tokens
            .checked_mul(hidden)
            .ok_or_else(|| Error::invalid("media encoding width overflow"))?;
        if encoded.len() != expected {
            return Err(Error::invalid(format!(
                "encoding holds {} values for {tokens} tokens of width {hidden}",
                encoded.len()
            )));
        }
        for offset in 0..tokens {
            placements.push(VisualPlacement {
                position: span.range.start + offset,
                rotary_position: span.rotary.as_ref().map(|rotary| rotary[offset]),
                embedding: encoded[offset * hidden..(offset + 1) * hidden].to_vec(),
            });
        }
    }
    Ok(placements)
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

/// Align audio spans: each `(span, (1, bins, frames))` must hold one placeholder per encoder row.
/// Audio advances positions like text, so the layout carries no rotary coordinates.
fn audio_layout<'a>(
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
