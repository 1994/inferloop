//! Multimodal message preprocessing for `POST /v1/embeddings` (`image_url` + `text` parts).
use super::super::error::RequestError;
use super::request::{EmbeddingContent, EmbeddingMessage, EmbeddingPart};
use super::{ApiResult, TextState};
use crate::cpu::CpuContext;
use infer_core::digest::lower_hex;
use infer_core::{Error, MediaId, Result};
use infer_ir::{MediaInput, MediaItem, MediaPixels, Modality, PleVision};
use infer_media_input::{decode_data_uri, decode_rgb8};
use infer_model_input::{TextAssets, vision::prepare_encoder_image};
use sha2::{Digest, Sha256};
use std::result::Result as StdResult;

/// Maximum decoded image bytes accepted per inline `data:` URI (32 MiB).
const MAX_INLINE_IMAGE_BYTES: usize = 32 << 20;
/// Staging budget per multimodal message on the bounded CPU preparation pool (8 MiB).
const MULTIMODAL_STAGE_BYTES: usize = 8 << 20;
/// Temporal extent of a still image grid `(1, ph, pw)`.
const STILL_IMAGE_FRAMES: usize = 1;

/// One prepared embedding sequence with optional preprocessed image patches.
pub(super) struct PreparedSequence {
    pub(super) tokens: Vec<u32>,
    pub(super) media: Vec<MediaInput>,
}

/// Convert multimodal embedding `messages` into one prepared `(tokens, media)` sequence
/// following the loaded encoder's vision token layout:
/// `[bos, (boi, image_token_id * soft_tokens, eoi | text_tokens)*, eos]`.
///
/// # Errors
/// Rejects unsupported image URL schemes, invalid image bytes, or image inputs sent to a
/// text-only model without vision geometry.
pub(super) async fn prepare_messages(
    state: &TextState,
    messages: Vec<EmbeddingMessage>,
) -> ApiResult<Vec<PreparedSequence>> {
    let vision = state.handle.encoder_vision().cloned();
    let assets = state.assets.clone();
    let budget = messages
        .len()
        .saturating_mul(MULTIMODAL_STAGE_BYTES)
        .max(MULTIMODAL_STAGE_BYTES);
    let prepared = state
        .handle
        .cpu_pool()
        .run(budget, move |context| {
            context.check()?;
            Ok(build_multimodal_sequence(
                &messages,
                &assets,
                vision.as_ref(),
                context,
            ))
        })
        .await??;
    Ok(vec![prepared])
}

fn build_multimodal_sequence(
    messages: &[EmbeddingMessage],
    assets: &TextAssets,
    vision: Option<&PleVision>,
    context: &CpuContext,
) -> StdResult<PreparedSequence, RequestError> {
    let has_images = messages.iter().any(|msg| match &msg.content {
        EmbeddingContent::Text(_) => false,
        EmbeddingContent::Parts(parts) => parts
            .iter()
            .any(|part| matches!(part, EmbeddingPart::ImageUrl { .. })),
    });
    if !has_images {
        let mut combined = String::new();
        for msg in messages {
            let _ = msg.role.as_str();
            match &msg.content {
                EmbeddingContent::Text(text) => combined.push_str(text),
                EmbeddingContent::Parts(parts) => {
                    for part in parts {
                        if let EmbeddingPart::Text { text } = part {
                            combined.push_str(text);
                        }
                    }
                }
            }
        }
        let tokens = assets.encode(&combined, true)?;
        if tokens.is_empty() {
            return Err(RequestError::new(
                "messages",
                "embedding messages encoded to zero tokens",
            ));
        }
        return Ok(PreparedSequence {
            tokens,
            media: Vec::new(),
        });
    }
    let vision = vision.ok_or_else(|| {
        RequestError::unsupported(
            "messages",
            "loaded embedding model does not declare vision modality support",
        )
    })?;
    let mut tokens = vec![vision.bos_token_id];
    let mut media = Vec::new();
    let mut next_media_id = 1u64;
    for (message_index, msg) in messages.iter().enumerate() {
        context.check()?;
        let _ = msg.role.as_str();
        match &msg.content {
            EmbeddingContent::Text(text) => {
                if !text.is_empty() {
                    let path = format!("messages[{message_index}].content");
                    tokens.extend(
                        assets
                            .encode(text, false)
                            .map_err(|error| RequestError::at(path, error))?,
                    );
                }
            }
            EmbeddingContent::Parts(parts) => {
                for (part_index, part) in parts.iter().enumerate() {
                    context.check()?;
                    let path = format!("messages[{message_index}].content[{part_index}]");
                    match part {
                        EmbeddingPart::Text { text } => {
                            if !text.is_empty() {
                                tokens.extend(assets.encode(text, false).map_err(|error| {
                                    RequestError::at(format!("{path}.text"), error)
                                })?);
                            }
                        }
                        EmbeddingPart::ImageUrl { image_url } => {
                            let item = decode_and_patchify(
                                image_url.as_url(),
                                vision,
                                next_media_id,
                                &mut tokens,
                            )
                            .map_err(|error| {
                                RequestError::at(format!("{path}.image_url"), error)
                            })?;
                            next_media_id = next_media_id.saturating_add(1);
                            media.push(item);
                        }
                    }
                }
            }
        }
    }
    tokens.push(vision.eos_token_id);
    Ok(PreparedSequence { tokens, media })
}

fn decode_and_patchify(
    url: &str,
    vision: &PleVision,
    media_id: u64,
    tokens: &mut Vec<u32>,
) -> Result<MediaInput> {
    let raw = if url.starts_with("data:") {
        decode_data_uri(url, Some(MAX_INLINE_IMAGE_BYTES))?
    } else {
        return Err(Error::unsupported(
            "embedding image_url currently requires an inline data: URI",
        ));
    };
    let digest = lower_hex(&Sha256::digest(&raw));
    let decoded = decode_rgb8(&raw)?;
    let (width, height, rgb) = decoded.into_parts();
    let (patches, ph, pw) = prepare_encoder_image(&rgb, width as usize, height as usize, vision)?;
    let k_pool = vision.pooling_kernel_size;
    let soft_tokens = (ph / k_pool) * (pw / k_pool);
    tokens.push(vision.boi_token_id);
    let span_start = tokens.len();
    tokens.resize(span_start + soft_tokens, vision.image_token_id);
    let span_end = tokens.len();
    tokens.push(vision.eoi_token_id);
    Ok(MediaInput {
        id: MediaId::new(media_id)?,
        modality: Modality::Image,
        content_digest: digest,
        item: Some(MediaItem {
            modality: Modality::Image,
            pixels: MediaPixels::from(patches),
            grid: (STILL_IMAGE_FRAMES, ph, pw),
            span: span_start..span_end,
        }),
    })
}
