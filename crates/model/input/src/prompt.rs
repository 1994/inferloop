//! Multimodal prompt assembly: media placeholders, expansion and encoder gating.
//!
//! The chat template emits one placeholder token per image. The processor then expands each
//! placeholder into one token per *merged* visual patch, so the token stream and the vision
//! embeddings line up one-to-one. Every mismatch is an error: a prompt that cannot be aligned
//! with its media must never fall back to the text-only path.
use crate::image::ImageProcessor;
use crate::image::SharedPreprocessedImage;
use crate::text::TextAssets;
use crate::video::{PreprocessedVideo, RawVideo, VideoProcessor};
use infer_core::{Error, Result};
use infer_ir::{ImageTransform, Modality};
use infer_spi::ImportedModel;
use infer_spi::media::{PreparedPrompt, PromptImage, placeholders, require_encoder, visual_tokens};
use std::iter::repeat_n;
use std::mem::take;
use std::ops::Range;

/// Reject placeholders of a modality the caller is not preparing.
///
/// A prompt may carry one modality per preparation call. Without this check a video token in an
/// image prompt would survive expansion and reach the model as ordinary text.
///
/// # Errors
/// Returns an unsupported error naming both modalities when a foreign placeholder is present.
fn reject_foreign_placeholders(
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

/// Result of expanding media placeholders in a token stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandedPrompt {
    /// Token stream with every placeholder replaced by its media's token run.
    pub tokens: Vec<u32>,
    /// Token range each image's embeddings occupy, in media order.
    pub spans: Vec<Range<usize>>,
}

/// Expand every media placeholder into one token per merged patch.
///
/// `counts[i]` is the token count of the `i`-th media item. The stream must hold exactly
/// `counts.len()` placeholders: a different number means the prompt and its media disagree.
///
/// # Errors
/// Rejects a placeholder count that disagrees with the media count, an empty media list or
/// overflowing token counts.
pub fn expand_placeholders(
    tokens: &[u32],
    counts: &[usize],
    placeholder: u32,
) -> Result<ExpandedPrompt> {
    if counts.is_empty() {
        return Err(Error::invalid("no media to expand"));
    }
    let found = tokens.iter().filter(|token| **token == placeholder).count();
    if found != counts.len() {
        return Err(Error::invalid(format!(
            "prompt holds {found} media placeholders for {} media items",
            counts.len()
        )));
    }
    let capacity = tokens.len()
        + counts
            .iter()
            .try_fold(0usize, |sum, count| sum.checked_add(*count))
            .ok_or_else(|| Error::invalid("expanded prompt overflow"))?;
    let mut expanded = Vec::with_capacity(capacity);
    let mut spans = Vec::with_capacity(counts.len());
    let mut media = counts.iter();
    for token in tokens {
        if *token != placeholder {
            expanded.push(*token);
            continue;
        }
        let count = *media
            .next()
            .ok_or_else(|| Error::invariant("media placeholders were counted inconsistently"))?;
        if count == 0 {
            return Err(Error::invalid("media contributes no visual tokens"));
        }
        let start = expanded.len();
        expanded.extend(repeat_n(placeholder, count));
        spans.push(start..expanded.len());
    }
    Ok(ExpandedPrompt {
        tokens: expanded,
        spans,
    })
}

/// One decoded image attached to a prompt.
///
/// Decoding compressed formats is deliberately out of scope: the caller hands over RGB8 bytes and
/// their dimensions, so this crate stays free of image codecs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawImage {
    pub height: usize,
    pub width: usize,
    /// `height × width × 3` bytes, red first.
    pub pixels: Vec<u8>,
}

/// An image prompt whose patch buffers can be shared without copying.
#[derive(Debug, Clone, PartialEq)]
pub struct SharedPreparedPrompt {
    /// Token stream the model consumes.
    pub tokens: Vec<u32>,
    /// Shared preprocessed images, in placeholder order.
    pub images: Vec<SharedPreprocessedImage>,
    /// Token range each image's embeddings replace, in the same order.
    pub spans: Vec<Range<usize>>,
}

/// Tokenize `text`, preprocess `images` and expand every placeholder.
///
/// Text-only prompts take the ordinary path. A prompt carrying media fails loudly when the model
/// declares no encoder, no placeholder, or a placeholder count that disagrees with the media —
/// there is no silent fall back to interpreting the placeholders as text.
///
/// # Errors
/// Rejects a missing encoder or placeholder, a placeholder/media mismatch, malformed image buffers
/// or a preprocessing failure.
pub fn prepare(
    assets: &TextAssets,
    processor: &ImageProcessor,
    imported: &ImportedModel,
    text: &str,
    images: &[RawImage],
    modality: &Modality,
) -> Result<PreparedPrompt> {
    let prepared = prepare_with(assets, imported, text, images, modality, |image| {
        let processed = processor.preprocess_rgb(image.height, image.width, &image.pixels)?;
        let grid = processed.grid;
        Ok((PromptImage::from(processed), grid))
    })?;
    Ok(PreparedPrompt {
        tokens: prepared.tokens,
        images: prepared.images,
        spans: prepared.spans,
    })
}

/// Tokenize an image prompt and preprocess directly into shared patch buffers.
///
/// The result owns the buffers and can hand them to a backend without copying their elements.
/// # Errors
/// Rejects a missing encoder or placeholder, a placeholder/media mismatch, malformed image buffers
/// or a preprocessing failure.
pub fn prepare_shared(
    assets: &TextAssets,
    processor: &ImageProcessor,
    imported: &ImportedModel,
    text: &str,
    images: &[RawImage],
    modality: &Modality,
) -> Result<SharedPreparedPrompt> {
    let prepared = prepare_with(assets, imported, text, images, modality, |image| {
        let processed =
            processor.preprocess_rgb_shared(image.height, image.width, &image.pixels)?;
        let grid = processed.grid;
        Ok((processed, grid))
    })?;
    Ok(SharedPreparedPrompt {
        tokens: prepared.tokens,
        images: prepared.images,
        spans: prepared.spans,
    })
}

struct PreparedImages<T> {
    tokens: Vec<u32>,
    images: Vec<T>,
    spans: Vec<Range<usize>>,
}

/// Expand an image prompt from validated transforms without materializing host patch buffers.
/// # Errors
/// Rejects a placeholder mismatch, unsupported modality, or incompatible encoder geometry.
pub fn prepare_image_geometry(
    assets: &TextAssets,
    imported: &ImportedModel,
    text: &str,
    transforms: &[ImageTransform],
) -> Result<ExpandedPrompt> {
    let prepared = prepare_with(
        assets,
        imported,
        text,
        transforms,
        &Modality::Image,
        |transform| Ok(((), transform.grid())),
    )?;
    Ok(ExpandedPrompt {
        tokens: prepared.tokens,
        spans: prepared.spans,
    })
}

fn prepare_with<T, I>(
    assets: &TextAssets,
    imported: &ImportedModel,
    text: &str,
    images: &[I],
    modality: &Modality,
    preprocess: impl Fn(&I) -> Result<(T, (usize, usize, usize))>,
) -> Result<PreparedImages<T>> {
    let tokens = assets.encode(text, false)?;
    reject_foreign_placeholders(imported, &tokens, modality)?;
    if images.is_empty() {
        return Ok(PreparedImages {
            tokens,
            images: Vec::new(),
            spans: Vec::new(),
        });
    }
    let encoder = require_encoder(imported, modality)?;
    let placeholder = *placeholders(imported, modality)?
        .first()
        .ok_or_else(|| Error::invalid("media modality declares no placeholder token"))?;
    let mut prepared = Vec::with_capacity(images.len());
    let mut counts = Vec::with_capacity(images.len());
    for image in images {
        let (processed, grid) = preprocess(image)?;
        counts.push(visual_tokens(grid, encoder)?);
        prepared.push(processed);
    }
    let expanded = expand_placeholders(&tokens, &counts, placeholder)?;
    Ok(PreparedImages {
        tokens: expanded.tokens,
        images: prepared,
        spans: expanded.spans,
    })
}

/// Tokenize a video prompt, preprocess the clips and expand every placeholder.
///
/// The marker and timestamp layout is the Qwen3-VL processor contract
/// (`<t seconds><|vision_start|>pads<|vision_end|>` per temporal group). A video family with a
/// different prompt format needs its own assembler rather than a silent reinterpretation.
/// Clips go through the same alignment contract as images: a missing encoder, a missing
/// placeholder or a placeholder count that disagrees with the clips is an error, never a silent
/// fall back to text.
///
/// # Errors
/// Rejects a missing encoder or placeholder, a placeholder/media mismatch, malformed frames or a
/// preprocessing failure.
pub fn prepare_video(
    assets: &TextAssets,
    processor: &VideoProcessor,
    imported: &ImportedModel,
    text: &str,
    videos: &[RawVideo],
    modality: &Modality,
) -> Result<PreparedPrompt> {
    prepare_video_parts(
        assets,
        processor,
        imported,
        text,
        videos
            .iter()
            .map(|video| processor.preprocess(video).map(|part| vec![part])),
        modality,
    )
}

/// Assemble videos whose temporal groups have already been processed independently.
///
/// The outer vector is in prompt order and each inner vector is in clip timestamp order. A part
/// may contain one or more complete temporal groups and is consumed without copying single-group
/// patch buffers.
///
/// # Errors
/// Rejects a missing encoder or placeholder, mismatched media counts or malformed group geometry.
pub fn prepare_preprocessed_video(
    assets: &TextAssets,
    processor: &VideoProcessor,
    imported: &ImportedModel,
    text: &str,
    videos: Vec<Vec<PreprocessedVideo>>,
    modality: &Modality,
) -> Result<PreparedPrompt> {
    prepare_video_parts(
        assets,
        processor,
        imported,
        text,
        videos.into_iter().map(Ok),
        modality,
    )
}

fn prepare_video_parts(
    assets: &TextAssets,
    processor: &VideoProcessor,
    imported: &ImportedModel,
    text: &str,
    videos: impl ExactSizeIterator<Item = Result<Vec<PreprocessedVideo>>>,
    modality: &Modality,
) -> Result<PreparedPrompt> {
    let tokens = assets.encode(text, false)?;
    reject_foreign_placeholders(imported, &tokens, modality)?;
    if videos.len() == 0 {
        return Ok(PreparedPrompt {
            tokens,
            images: Vec::new(),
            spans: Vec::new(),
        });
    }
    let encoder = require_encoder(imported, modality)?;
    let merge = encoder.spatial_merge_size;
    if processor.patch_size != encoder.patch_size
        || processor.temporal_patch_size != encoder.temporal_patch_size
        || processor.merge_size != merge
    {
        return Err(Error::invalid(
            "video processor geometry disagrees with the declared encoder",
        ));
    }
    let placeholder = *placeholders(imported, modality)?
        .first()
        .ok_or_else(|| Error::invalid("media modality declares no placeholder token"))?;
    let vision_start = single_token(assets, "<|vision_start|>")?;
    let vision_end = single_token(assets, "<|vision_end|>")?;
    let mut prepared = Vec::new();
    let mut segments = Vec::with_capacity(videos.len());
    for video in videos {
        let parts = video?;
        if parts.is_empty() {
            return Err(Error::invalid("video has no processed temporal groups"));
        }
        let mut group_tokens = Vec::new();
        let mut geometry = None;
        let mut last_time = None;
        for processed in parts {
            let (_, height, width) = processed.image.grid;
            if geometry.is_some_and(|value| value != (height, width))
                || processed
                    .timestamps
                    .array_windows()
                    .any(|[left, right]| left > right)
                || last_time
                    .zip(processed.timestamps.first())
                    .is_some_and(|(last, first)| last > *first)
            {
                return Err(Error::invalid(
                    "video groups are inconsistent or out of order",
                ));
            }
            geometry = Some((height, width));
            last_time = processed.timestamps.last().copied();
            append_video_part(
                assets,
                processor,
                merge,
                processed,
                &mut prepared,
                &mut group_tokens,
            )?;
        }
        segments.push(group_tokens);
    }
    let (tokens, spans) =
        expand_video_tokens(&tokens, placeholder, vision_start, vision_end, &segments)?;
    Ok(PreparedPrompt {
        tokens,
        images: prepared,
        spans,
    })
}

fn append_video_part(
    assets: &TextAssets,
    processor: &VideoProcessor,
    merge: usize,
    mut processed: PreprocessedVideo,
    prepared: &mut Vec<PromptImage>,
    group_tokens: &mut Vec<VideoSegment>,
) -> Result<()> {
    let (groups, height, width) = processed.image.grid;
    if merge == 0
        || height == 0
        || width == 0
        || !height.is_multiple_of(merge)
        || !width.is_multiple_of(merge)
    {
        return Err(Error::invalid("video patch grid"));
    }
    let frame_seqlen = (height / merge)
        .checked_mul(width / merge)
        .ok_or_else(|| Error::invalid("video frame sequence overflow"))?;
    let chunk = height
        .checked_mul(width)
        .and_then(|patches| patches.checked_mul(processor.patch_width()))
        .ok_or_else(|| Error::invalid("video group width overflow"))?;
    let expected_pixels = groups
        .checked_mul(chunk)
        .ok_or_else(|| Error::invalid("video group split overflow"))?;
    if groups == 0
        || processed.image.pixels.len() != expected_pixels
        || processed.timestamps.len() != groups
        || processed.timestamps.iter().any(|t| !t.is_finite())
    {
        return Err(Error::invalid("video preprocessing split"));
    }
    for (group, seconds) in processed.timestamps.into_iter().enumerate() {
        let start = group * chunk;
        let pixels = if groups == 1 {
            take(&mut processed.image.pixels)
        } else {
            processed.image.pixels[start..start + chunk].to_vec()
        };
        prepared.push(PromptImage {
            pixels,
            grid: (1, height, width),
        });
        let timestamp = assets.encode(&format!("<{seconds:.1} seconds>"), false)?;
        if timestamp.is_empty() {
            return Err(Error::invalid("video timestamp tokenization"));
        }
        group_tokens.push(VideoSegment {
            timestamp,
            count: frame_seqlen,
        });
    }
    Ok(())
}

/// One timestamped segment of a video, in prompt order.
struct VideoSegment {
    /// `<t seconds>` tokenized with the package tokenizer.
    timestamp: Vec<u32>,
    /// Video placeholder tokens this segment covers.
    count: usize,
}

/// Splice each video placeholder into timestamped, marker-delimited segments.
///
/// Qwen3-VL's processor replaces one `<|video_pad|>` with one
/// `<t seconds><|vision_start|>pads<|vision_end|>` run per temporal group. The outer
/// `vision_start`/`vision_end` the caller wrote stay in place, exactly like the reference
/// processor, and the prompt's token stream therefore matches the checkpoint's training format.
fn expand_video_tokens(
    tokens: &[u32],
    placeholder: u32,
    vision_start: u32,
    vision_end: u32,
    videos: &[Vec<VideoSegment>],
) -> Result<(Vec<u32>, Vec<Range<usize>>)> {
    let found = tokens.iter().filter(|token| **token == placeholder).count();
    if found != videos.len() {
        return Err(Error::invalid(format!(
            "prompt holds {found} video placeholders for {} clips",
            videos.len()
        )));
    }
    let mut expanded = Vec::with_capacity(tokens.len());
    let mut spans = Vec::new();
    let mut videos = videos.iter();
    for token in tokens {
        if *token != placeholder {
            expanded.push(*token);
            continue;
        }
        let segments = videos
            .next()
            .ok_or_else(|| Error::invariant("video placeholders were counted inconsistently"))?;
        for segment in segments {
            if segment.count == 0 {
                return Err(Error::invalid("video segment contributes no tokens"));
            }
            expanded.extend_from_slice(&segment.timestamp);
            expanded.push(vision_start);
            let start = expanded.len();
            expanded.extend(repeat_n(placeholder, segment.count));
            spans.push(start..expanded.len());
            expanded.push(vision_end);
        }
    }
    Ok((expanded, spans))
}

/// Tokenize a single literal that must map to exactly one token.
fn single_token(assets: &TextAssets, literal: &str) -> Result<u32> {
    let ids = assets.encode(literal, false)?;
    match ids.as_slice() {
        [token] => Ok(*token),
        _ => Err(Error::invalid(format!(
            "{literal} does not tokenize to one token"
        ))),
    }
}

mod audio;
#[cfg(test)]
mod tests;

pub use audio::{
    PreparedAudio, PreparedAudioSegment, PreparedSegmentedAudio, PromptAudio, SegmentedAudio,
    SegmentedClip, prepare_audio, prepare_segmented_audio, prepare_segmented_audio_prompt,
};
