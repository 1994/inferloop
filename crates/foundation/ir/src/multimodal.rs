use crate::{EncodedImageInput, ImageInput, TokenBuffer};
use infer_core::{Error, MediaId, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Arc;

mod identity;
pub use identity::is_media_key;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Modality {
    Text,
    Image,
    Video,
    Audio,
    Extension(String),
}
/// One independently prepared segment of a segmented media item.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaSegment {
    /// Prepared features for this segment (row-major `[bins, frames]` for audio).
    pub pixels: Arc<[f32]>,
    /// `(temporal, height, width)` grid of this segment.
    pub grid: (usize, usize, usize),
    /// Prompt token positions replaced by this segment's embeddings.
    pub span: Range<usize>,
    /// Opaque content digest of this segment alone, chained into the item's prefix identity.
    pub content_digest: String,
}

/// Request-owned media pixels, either prepared patches or an RGB8 image for backend preparation.
#[derive(Debug, Clone, PartialEq)]
pub enum MediaPixels {
    /// Normalized, patch-ordered floating-point values.
    Patches(Arc<[f32]>),
    /// Segmented prepared features for incremental audio prefill and prefix reuse.
    Segments(Arc<[MediaSegment]>),
    /// Decoded image bytes and their validated transformation.
    Image(ImageInput),
    /// Compressed image retained for a capable backend decoder.
    EncodedImage(EncodedImageInput),
}

impl MediaPixels {
    /// Borrow already-prepared patches, if present.
    #[must_use]
    pub fn patches(&self) -> Option<&[f32]> {
        match self {
            Self::Patches(pixels) => Some(pixels),
            Self::Segments(_) | Self::Image(_) | Self::EncodedImage(_) => None,
        }
    }

    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        match self {
            Self::Patches(pixels) => pixels.len().saturating_mul(size_of::<f32>()),
            Self::Segments(segments) => segments.iter().fold(0usize, |sum, segment| {
                sum.saturating_add(size_of::<MediaSegment>())
                    .saturating_add(segment.content_digest.capacity())
                    .saturating_add(segment.pixels.len().saturating_mul(size_of::<f32>()))
            }),
            Self::Image(image) => image.retained_bytes(),
            Self::EncodedImage(image) => image.retained_bytes(),
        }
    }
}

impl From<Arc<[f32]>> for MediaPixels {
    fn from(pixels: Arc<[f32]>) -> Self {
        Self::Patches(pixels)
    }
}

impl From<Vec<f32>> for MediaPixels {
    fn from(pixels: Vec<f32>) -> Self {
        Self::Patches(pixels.into())
    }
}

/// Pixels for one media item, owned by the request until its device work completes.
///
/// The payload is never serialized into a checkpoint: a media request cannot be checkpointed
/// while its pixels are in flight.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaItem {
    pub modality: Modality,
    pub pixels: MediaPixels,
    /// `(temporal, height, width)` patch grid.
    pub grid: (usize, usize, usize),
    /// Prompt token positions replaced by this item's embeddings.
    pub span: Range<usize>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaInput {
    pub id: MediaId,
    pub modality: Modality,
    /// Opaque, versioned content identity; consumers must not assume a specific hash algorithm.
    /// Image identities include the source and preprocessing configuration, and are not a
    /// replacement for model, backend, revision, or precision compatibility checks.
    pub content_digest: String,
    /// Bounded prepared payload; retained until the request's device frame completes.
    #[serde(skip)]
    pub item: Option<MediaItem>,
}
impl MediaInput {
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(self.content_digest.capacity())
            .saturating_add(self.item.as_ref().map_or(0, |item| {
                size_of::<MediaItem>().saturating_add(item.pixels.retained_bytes())
            }))
    }
}
/// Fully prepared media attached to one prompt.
///
/// `prompt` is the expanded token stream the backend executes; items carry either prepared patches
/// or decoded image data and its transform, not model topology. Keeping the whole prompt lets a
/// chunked scheduler replay media chunks without re-tokenizing or re-preprocessing.
///
/// `identity` is the prompt's prefix-cache key: text positions keep their token ids and every
/// media position carries a key derived from its item's content digest, so two prompts share a
/// prefix only where their tokens and their media content agree.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaPlan {
    modality: Modality,
    prompt: TokenBuffer,
    items: Vec<MediaItem>,
    identity: TokenBuffer,
}
impl MediaPlan {
    /// Validate the media descriptors and retain their prepared payloads.
    /// # Errors
    /// Rejects missing payloads plus everything [`Self::from_items`] rejects.
    pub fn from_sequence(prompt: &TokenBuffer, media: &[MediaInput]) -> Result<Option<Self>> {
        if media.is_empty() {
            return Ok(None);
        }
        let mut items = Vec::with_capacity(media.len());
        for input in media {
            let item = input
                .item
                .clone()
                .ok_or_else(|| Error::invalid("media input has no prepared payload"))?;
            if item.modality != input.modality {
                return Err(Error::invalid(
                    "media payload modality differs from its input",
                ));
            }
            items.push((item, input.content_digest.as_str()));
        }
        Self::from_items(prompt, items).map(Some)
    }
    /// Build a plan from prepared items, each paired with its opaque content digest.
    /// # Errors
    /// Rejects an empty prompt or item list, prompt tokens that collide with media keys, the text
    /// modality, mixed modalities, empty/inverted/overlapping spans, out-of-range spans, empty
    /// grids and empty pixel buffers.
    pub fn from_items<'a>(
        prompt: &TokenBuffer,
        items: impl IntoIterator<Item = (MediaItem, &'a str)>,
    ) -> Result<Self> {
        if prompt.is_empty() {
            return Err(Error::invalid("media prompt has no tokens"));
        }
        let mut identity = identity::text_keys(prompt)?;
        let mut validated = Vec::new();
        let mut modality: Option<Modality> = None;
        let mut previous_end = 0usize;
        for (item, digest) in items {
            let expected = modality.get_or_insert_with(|| item.modality.clone());
            validate_item(&item, expected, previous_end, prompt.len())?;
            previous_end = item.span.end;
            if let MediaPixels::Segments(segments) = &item.pixels {
                validate_segments(&item, segments)?;
                identity::fill_segmented_media(
                    &mut identity[item.span.clone()],
                    item.span.start,
                    segments,
                );
                for segment in segments.iter() {
                    validated.push(MediaItem {
                        modality: item.modality.clone(),
                        pixels: MediaPixels::Patches(Arc::clone(&segment.pixels)),
                        grid: segment.grid,
                        span: segment.span.clone(),
                    });
                }
            } else {
                identity::fill_media(&mut identity[item.span.clone()], digest);
                validated.push(item);
            }
        }
        let modality = modality.ok_or_else(|| Error::invalid("media prompt is empty"))?;
        Ok(Self {
            modality,
            prompt: prompt.clone(),
            items: validated,
            identity: identity.into(),
        })
    }
    #[must_use]
    pub const fn modality(&self) -> &Modality {
        &self.modality
    }
    /// The expanded token stream the backend executes.
    #[must_use]
    pub const fn prompt(&self) -> &TokenBuffer {
        &self.prompt
    }
    #[must_use]
    pub fn items(&self) -> &[MediaItem] {
        &self.items
    }
    /// The prompt's prefix-cache key, one entry per prompt token.
    #[must_use]
    pub const fn identity(&self) -> &TokenBuffer {
        &self.identity
    }
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    #[must_use]
    pub fn media_tokens(&self) -> usize {
        self.items.iter().map(|item| item.span.len()).sum()
    }
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(self.items.capacity().saturating_mul(size_of::<MediaItem>()))
            .saturating_add(
                self.items
                    .iter()
                    .map(|item| item.pixels.retained_bytes())
                    .fold(0usize, usize::saturating_add),
            )
    }
}
/// Check one item against the plan's modality, the previous span end and the prompt length.
fn validate_item(
    item: &MediaItem,
    modality: &Modality,
    previous_end: usize,
    prompt_len: usize,
) -> Result<()> {
    if *modality == Modality::Text {
        return Err(Error::invalid("media input cannot use the text modality"));
    }
    if item.modality != *modality {
        return Err(Error::unsupported(
            "mixed media modalities in one prompt are not supported",
        ));
    }
    if item.span.is_empty() || item.span.start < previous_end || item.span.end > prompt_len {
        return Err(Error::invalid(
            "media spans must be ordered, disjoint and inside the prompt",
        ));
    }
    let (temporal, height, width) = item.grid;
    if temporal
        .checked_mul(height)
        .and_then(|n| n.checked_mul(width))
        .is_none_or(|patches| patches == 0)
    {
        return Err(Error::invalid("media patch grid is empty or overflows"));
    }
    match &item.pixels {
        MediaPixels::Patches(pixels) if pixels.is_empty() => {
            Err(Error::invalid("media pixel payload is empty"))
        }
        MediaPixels::Segments(_) if *modality != Modality::Audio => Err(Error::unsupported(
            "segmented media items are only supported for audio",
        )),
        MediaPixels::Segments(segments) if segments.is_empty() => {
            Err(Error::invalid("segmented media item has no segments"))
        }
        MediaPixels::Image(image)
            if *modality != Modality::Image || image.transform().grid() != item.grid =>
        {
            Err(Error::invalid("raw image grid or modality mismatch"))
        }
        MediaPixels::EncodedImage(image)
            if *modality != Modality::Image || image.transform().grid() != item.grid =>
        {
            Err(Error::invalid("compressed image grid or modality mismatch"))
        }
        MediaPixels::Patches(_)
        | MediaPixels::Segments(_)
        | MediaPixels::Image(_)
        | MediaPixels::EncodedImage(_) => Ok(()),
    }
}

/// Validate that segments partition `item.span` contiguously and sum to `item.grid`.
fn validate_segments(item: &MediaItem, segments: &[MediaSegment]) -> Result<()> {
    let (_, bins, _) = item.grid;
    let mut cursor = item.span.start;
    let mut total_frames = 0usize;
    for segment in segments {
        if segment.content_digest.is_empty() || segment.pixels.is_empty() {
            return Err(Error::invalid(
                "audio segment requires non-empty features and content digest",
            ));
        }
        if segment.span.is_empty()
            || segment.span.start != cursor
            || segment.span.end > item.span.end
        {
            return Err(Error::invalid(
                "audio segment spans must contiguously partition their item span",
            ));
        }
        let (temporal, seg_bins, seg_frames) = segment.grid;
        if temporal != 1 || seg_bins != bins || seg_frames == 0 {
            return Err(Error::invalid("audio segment grid disagrees with its item"));
        }
        cursor = segment.span.end;
        total_frames = total_frames
            .checked_add(seg_frames)
            .ok_or_else(|| Error::invalid("audio segment frame count overflow"))?;
    }
    if cursor != item.span.end || (1, bins, total_frames) != item.grid {
        return Err(Error::invalid(
            "audio segments do not cover the declared item span and grid",
        ));
    }
    Ok(())
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MediaStage {
    Fetch,
    Decode,
    Preprocess,
    Encode,
    Fusion,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaNode {
    pub id: u32,
    pub stage: MediaStage,
    pub inputs: Vec<u32>,
    pub modality: Modality,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultimodalGraph {
    pub nodes: Vec<MediaNode>,
}
impl MultimodalGraph {
    /// Serialized order is topological; future or duplicate dependencies are invalid.
    ///
    /// # Errors
    /// Returns an invalid-input or invariant error if dimensions, identities, ranges, or ownership are inconsistent.
    pub fn validate(&self) -> Result<()> {
        let mut seen = BTreeSet::new();
        for node in &self.nodes {
            if node.inputs.iter().any(|input| !seen.contains(input)) || !seen.insert(node.id) {
                return Err(Error::invalid(
                    "multimodal graph is not a unique topological ordering",
                ));
            }
        }
        Ok(())
    }
}
