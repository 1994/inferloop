//! Prefix identity of media prompts.

use infer_core::Result;
use infer_ir::{MediaItem, MediaPlan, Modality, TokenBuffer};
use std::ops::Range;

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
