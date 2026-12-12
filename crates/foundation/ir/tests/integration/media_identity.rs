//! Prefix identity of media prompts.

use infer_core::Result;
use infer_ir::{MediaItem, MediaPixels, MediaPlan, MediaSegment, Modality, TokenBuffer};
use std::iter::repeat_n;
use std::ops::Range;
use std::sync::Arc;

const TEXT: u32 = 7;
const PLACEHOLDER: u32 = 151_675;
const BINS: usize = 4;
const SPAN: Range<usize> = 2..10;

fn prompt() -> TokenBuffer {
    let mut tokens = vec![TEXT, TEXT + 1];
    tokens.extend(SPAN.map(|_| PLACEHOLDER));
    tokens.push(TEXT + 2);
    TokenBuffer::from(tokens)
}

fn segmented_prompt(total_media: usize) -> TokenBuffer {
    let mut tokens = vec![TEXT, TEXT + 1];
    tokens.extend(repeat_n(PLACEHOLDER, total_media));
    tokens.push(TEXT + 2);
    TokenBuffer::from(tokens)
}

fn segment(span: Range<usize>, frames: usize, digest: &str) -> MediaSegment {
    MediaSegment {
        pixels: Arc::from(vec![0.5; BINS * frames]),
        grid: (1, BINS, frames),
        span,
        content_digest: digest.to_owned(),
    }
}

fn segmented_audio(segments: Vec<MediaSegment>) -> MediaItem {
    let start = segments.first().map_or(0, |s| s.span.start);
    let end = segments.last().map_or(0, |s| s.span.end);
    let frames: usize = segments.iter().map(|s| s.grid.2).sum();
    MediaItem {
        modality: Modality::Audio,
        pixels: MediaPixels::Segments(Arc::from(segments)),
        grid: (1, BINS, frames),
        span: start..end,
    }
}

fn audio(span: Range<usize>) -> MediaItem {
    MediaItem {
        modality: Modality::Audio,
        pixels: vec![0.5; BINS * 8].into(),
        grid: (1, BINS, 8),
        span,
    }
}

fn plan(digest: &str) -> Result<MediaPlan> {
    MediaPlan::from_items(&prompt(), [(audio(SPAN), digest)])
}

#[test]
fn text_positions_keep_their_tokens() -> Result<()> {
    let plan = plan("sha256:aa")?;
    let prompt = prompt();
    let identity = plan.identity();
    assert_eq!(identity.len(), prompt.len());
    assert_eq!(identity[..SPAN.start], prompt[..SPAN.start]);
    assert_eq!(identity[SPAN.end..], prompt[SPAN.end..]);
    Ok(())
}

#[test]
fn equal_length_media_with_different_content_never_share_a_key() -> Result<()> {
    let first = plan("sha256:aa")?;
    let second = plan("sha256:ab")?;
    for position in SPAN {
        assert_ne!(
            first.identity()[position],
            second.identity()[position],
            "position {position} would let different audio share a prefix"
        );
        assert_ne!(first.identity()[position], PLACEHOLDER);
    }
    Ok(())
}

#[test]
fn equal_content_yields_equal_keys() -> Result<()> {
    assert_eq!(plan("sha256:aa")?.identity(), plan("sha256:aa")?.identity());
    Ok(())
}

#[test]
fn keys_within_one_item_differ_by_offset() -> Result<()> {
    let plan = plan("sha256:aa")?;
    let keys = &plan.identity()[SPAN];
    for (index, key) in keys.iter().enumerate() {
        assert!(
            !keys[index + 1..].contains(key),
            "repeated key at offset {index}"
        );
    }
    Ok(())
}

#[test]
fn media_keys_never_equal_an_accepted_token() -> Result<()> {
    let mut tokens = prompt().to_vec();
    tokens[0] = u32::MAX;
    assert!(MediaPlan::from_items(&TokenBuffer::from(tokens), [(audio(SPAN), "d")]).is_err());
    let plan = plan("sha256:aa")?;
    let largest_token = prompt().iter().copied().max().unwrap_or_default();
    assert!(plan.identity()[SPAN].iter().all(|&key| key > largest_token));
    Ok(())
}

#[test]
fn rejects_overlapping_spans_and_mixed_modalities() {
    let overlapping = [(audio(2..6), "a"), (audio(5..10), "b")];
    assert!(MediaPlan::from_items(&prompt(), overlapping).is_err());
    let mut image = audio(6..10);
    image.modality = Modality::Image;
    assert!(MediaPlan::from_items(&prompt(), [(audio(2..6), "a"), (image, "b")]).is_err());
}

#[test]
fn segmented_audio_prefix_keys_stay_identical_when_segments_grow() -> Result<()> {
    let s0 = segment(2..6, 8, "seg0");
    let s1 = segment(6..10, 8, "seg1");
    let s2 = segment(10..13, 5, "seg2");

    let plan1 = MediaPlan::from_items(
        &segmented_prompt(4),
        [(segmented_audio(vec![s0.clone()]), "clip-1")],
    )?;
    let plan2 = MediaPlan::from_items(
        &segmented_prompt(8),
        [(segmented_audio(vec![s0.clone(), s1.clone()]), "clip-2")],
    )?;
    let plan3 = MediaPlan::from_items(
        &segmented_prompt(11),
        [(segmented_audio(vec![s0, s1, s2]), "clip-3")],
    )?;

    assert_eq!(plan1.identity()[2..6], plan2.identity()[2..6]);
    assert_eq!(plan2.identity()[2..10], plan3.identity()[2..10]);
    assert_eq!(plan3.items().len(), 3);
    assert_eq!(plan3.media_tokens(), 11);
    Ok(())
}

#[test]
fn segmented_audio_chains_earlier_segments_and_diverges_on_content_changes() -> Result<()> {
    let a = MediaPlan::from_items(
        &segmented_prompt(8),
        [(
            segmented_audio(vec![segment(2..6, 8, "s0-a"), segment(6..10, 8, "s1")]),
            "clip-a",
        )],
    )?;
    let b = MediaPlan::from_items(
        &segmented_prompt(8),
        [(
            segmented_audio(vec![segment(2..6, 8, "s0-b"), segment(6..10, 8, "s1")]),
            "clip-b",
        )],
    )?;
    let c = MediaPlan::from_items(
        &segmented_prompt(8),
        [(
            segmented_audio(vec![segment(2..6, 8, "s0-a"), segment(6..10, 8, "s1-c")]),
            "clip-c",
        )],
    )?;

    // Changing segment 0 changes both segment 0 and segment 1 via the chained seed.
    assert_ne!(a.identity()[2..6], b.identity()[2..6]);
    assert_ne!(a.identity()[6..10], b.identity()[6..10]);
    // Changing segment 1 preserves segment 0 and invalidates only segment 1.
    assert_eq!(a.identity()[2..6], c.identity()[2..6]);
    assert_ne!(a.identity()[6..10], c.identity()[6..10]);
    Ok(())
}

#[test]
fn segmented_media_validation_rejects_malformed_segments() {
    let tokens = segmented_prompt(8);
    // Empty segment list.
    let empty = MediaItem {
        modality: Modality::Audio,
        pixels: MediaPixels::Segments(Arc::from([])),
        grid: (1, BINS, 0),
        span: 2..10,
    };
    assert!(MediaPlan::from_items(&tokens, [(empty, "e")]).is_err());

    // Non-audio modality with segments.
    let mut image = segmented_audio(vec![segment(2..6, 8, "a"), segment(6..10, 8, "b")]);
    image.modality = Modality::Image;
    assert!(MediaPlan::from_items(&tokens, [(image, "i")]).is_err());

    // Gapped segment spans.
    let gapped = MediaItem {
        modality: Modality::Audio,
        pixels: MediaPixels::Segments(Arc::from([segment(2..5, 8, "a"), segment(6..10, 8, "b")])),
        grid: (1, BINS, 16),
        span: 2..10,
    };
    assert!(MediaPlan::from_items(&tokens, [(gapped, "g")]).is_err());

    // Empty digest.
    let empty_digest = segmented_audio(vec![segment(2..6, 8, ""), segment(6..10, 8, "b")]);
    assert!(MediaPlan::from_items(&tokens, [(empty_digest, "d")]).is_err());

    // Grid frames mismatch.
    let mut bad_grid = segmented_audio(vec![segment(2..6, 8, "a"), segment(6..10, 8, "b")]);
    bad_grid.grid = (1, BINS, 17);
    assert!(MediaPlan::from_items(&tokens, [(bad_grid, "m")]).is_err());
}
