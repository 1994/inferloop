//! `POST /v1/embeddings`: OpenAI-compatible dense vector embeddings.
//!
//! Batched inputs are tokenized together on the bounded CPU preparation pool and submitted to the
//! runtime actor in a window matching the backend's step capacity so the scheduler packs the
//! whole batch into a single device forward pass.
mod multimodal;
mod request;
#[cfg(test)]
mod tests;

pub(super) use request::EmbeddingRequest;

use super::error::{ApiError, RequestError};
use super::execution::finish_reason;
use super::{ApiResult, TextState};
use crate::constants::{TEXT_STAGING_EXPANSION, TEXT_STAGING_OVERHEAD_BYTES};
use axum::http::HeaderMap;
use futures_util::future::try_join_all;
use infer_core::{Error, ErrorCode, ModelId, RequestId};
use infer_ir::{
    CanonicalRequest, FinishedState, MediaInput, Pooling, Qos, RequestInput, Sampling, Workload,
    WorkloadOutput,
};
use infer_observe::trace::TraceContext;
use infer_runtime::EngineOutput;
use multimodal::{PreparedSequence, prepare_messages};
use request::{EncodingFormat, PreparedInputs, ValidatedRequest};
use serde::Serialize;
use std::collections::BTreeMap;
use tokio::sync::mpsc::Receiver;

/// Maximum concurrent embedding requests submitted together when the backend reports no pool
/// concurrency cap.
const DEFAULT_EMBED_BATCH_WINDOW: usize = 256;
/// Minimum texts in a batch before sharding tokenization across the bounded CPU pool.
const MIN_PARALLEL_TOKENIZE_TEXTS: usize = 8;
/// Maximum parallel tokenization shards dispatched to the bounded CPU pool per batch.
const MAX_TOKENIZE_SHARDS: usize = 4;
/// Bytes per little-endian `f32` value when base64-encoding an embedding.
const F32_BYTES: usize = size_of::<f32>();
/// Standard RFC 4648 base64 alphabet.
const BASE64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
/// Base64 sextet bit mask (`0b0011_1111`).
const BASE64_MASK: u32 = 0x3F;
/// Input byte stride encoded per 4-character base64 quantum.
const BASE64_INPUT_STRIDE: usize = 3;
/// Output characters emitted per base64 quantum.
const BASE64_OUTPUT_STRIDE: usize = 4;
/// Bit shifts for extracting the four 6-bit indices of a 24-bit base64 quantum.
const BASE64_SHIFT_0: u32 = 18;
const BASE64_SHIFT_1: u32 = 12;
const BASE64_SHIFT_2: u32 = 6;
/// Bit shifts for packing three bytes into a 24-bit base64 quantum.
const BYTE_SHIFT_HI: u32 = 16;
const BYTE_SHIFT_MID: u32 = 8;

#[derive(Serialize)]
pub(super) struct EmbeddingResponse {
    object: &'static str,
    data: Vec<EmbeddingObject>,
    model: String,
    usage: EmbeddingUsage,
}

#[derive(Serialize)]
struct EmbeddingObject {
    object: &'static str,
    embedding: EmbeddingVector,
    index: usize,
}

#[derive(Serialize)]
#[serde(untagged)]
enum EmbeddingVector {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Serialize)]
struct EmbeddingUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

/// Handle one `POST /v1/embeddings` request.
///
/// # Errors
/// Returns an API error for invalid inputs, unknown models, tokenization errors, or backend
/// failures.
pub(super) async fn embed(
    state: TextState,
    headers: HeaderMap,
    request: EmbeddingRequest,
) -> ApiResult<EmbeddingResponse> {
    let served = state.handle.served();
    let (validated, inputs) = request.validate(served.default_pooling)?;
    tracing::debug!(
        target: "infer::openai",
        model = validated.model.as_str(),
        dimensions = ?validated.dimensions,
        user = ?validated.user,
        "embedding request"
    );
    if validated.model != served.model_name {
        return Err(Error::new(ErrorCode::NotFound, "model is not served; see /v1/models").into());
    }
    let sequences = prepare_sequences(&state, inputs).await?;
    let prompt_tokens: usize = sequences.iter().map(|s| s.tokens.len()).sum();
    let window = served
        .concurrency
        .map_or(DEFAULT_EMBED_BATCH_WINDOW, |selected| {
            selected.clamp(1, DEFAULT_EMBED_BATCH_WINDOW)
        });
    let trace = super::super::trace_parent(&headers);
    let data = execute_batches(
        &state,
        served.model,
        &validated,
        sequences,
        window,
        trace.as_ref(),
    )
    .await?;
    Ok(EmbeddingResponse {
        object: "list",
        data,
        model: served.model_name.clone(),
        usage: EmbeddingUsage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    })
}

async fn prepare_sequences(
    state: &TextState,
    inputs: PreparedInputs,
) -> ApiResult<Vec<PreparedSequence>> {
    match inputs {
        PreparedInputs::Tokens(batches) => Ok(batches
            .into_iter()
            .map(|tokens| PreparedSequence {
                tokens,
                media: Vec::new(),
            })
            .collect()),
        PreparedInputs::Texts(texts) => {
            let tokenized = tokenize_texts(state, texts).await?;
            Ok(tokenized
                .into_iter()
                .map(|tokens| PreparedSequence {
                    tokens,
                    media: Vec::new(),
                })
                .collect())
        }
        PreparedInputs::Messages(messages) => prepare_messages(state, messages).await,
    }
}

async fn tokenize_texts(state: &TextState, texts: Vec<String>) -> ApiResult<Vec<Vec<u32>>> {
    if texts.len() < MIN_PARALLEL_TOKENIZE_TEXTS {
        return tokenize_chunk(state, texts).await;
    }
    let shard_size = texts.len().div_ceil(MAX_TOKENIZE_SHARDS);
    let mut futures = Vec::with_capacity(MAX_TOKENIZE_SHARDS);
    let mut iter = texts.into_iter();
    loop {
        let chunk: Vec<String> = iter.by_ref().take(shard_size).collect();
        if chunk.is_empty() {
            break;
        }
        futures.push(tokenize_chunk(state, chunk));
    }
    let chunks = try_join_all(futures).await?;
    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for chunk in chunks {
        out.extend(chunk);
    }
    Ok(out)
}

async fn tokenize_chunk(state: &TextState, texts: Vec<String>) -> ApiResult<Vec<Vec<u32>>> {
    let text_bytes: usize = texts.iter().map(String::len).sum();
    let budget = text_bytes
        .checked_mul(TEXT_STAGING_EXPANSION)
        .and_then(|bytes| bytes.checked_add(TEXT_STAGING_OVERHEAD_BYTES))
        .ok_or_else(|| Error::invalid("embedding preparation size overflow"))?;
    let assets = state.assets.clone();
    let tokenized = state
        .handle
        .cpu_pool()
        .run(budget, move |context| {
            let mut out = Vec::with_capacity(texts.len());
            for (index, text) in texts.iter().enumerate() {
                context.check()?;
                let ids = assets.encode(text, true)?;
                if ids.is_empty() {
                    return Ok(Err(RequestError::new(
                        format!("input[{index}]"),
                        "text encoded to zero tokens",
                    )));
                }
                out.push(ids);
            }
            Ok(Ok(out))
        })
        .await??;
    Ok(tokenized)
}

fn take_batch(
    state: &TextState,
    model: ModelId,
    validated: &ValidatedRequest,
    iter: &mut impl Iterator<Item = PreparedSequence>,
    window: usize,
) -> ApiResult<Vec<CanonicalRequest>> {
    let mut batch = Vec::with_capacity(window);
    for seq in iter.take(window) {
        let id = state.handle.allocate_request_id()?;
        batch.push(canonical_request(
            id,
            model,
            seq.tokens,
            seq.media,
            validated.pooling,
            validated.dimensions,
            validated.normalize,
        ));
    }
    Ok(batch)
}

async fn collect_batch(
    receivers: Vec<Receiver<infer_core::Result<EngineOutput>>>,
    index_base: usize,
    format: EncodingFormat,
) -> ApiResult<Vec<EmbeddingObject>> {
    let mut out = Vec::with_capacity(receivers.len());
    for (offset, mut receiver) in receivers.into_iter().enumerate() {
        let vector = await_embedding(&mut receiver).await?;
        out.push(EmbeddingObject {
            object: "embedding",
            embedding: encode_vector(vector, format),
            index: index_base + offset,
        });
    }
    Ok(out)
}

async fn execute_batches(
    state: &TextState,
    model: ModelId,
    validated: &ValidatedRequest,
    sequences: Vec<PreparedSequence>,
    window: usize,
    trace: Option<&TraceContext>,
) -> ApiResult<Vec<EmbeddingObject>> {
    let mut data = Vec::with_capacity(sequences.len());
    let mut iter = sequences.into_iter();
    let first = take_batch(state, model, validated, &mut iter, window)?;
    if first.is_empty() {
        return Ok(data);
    }
    let mut current = state
        .handle
        .submit_batch_with_trace(first, trace.cloned())
        .await?;
    loop {
        let next_batch = take_batch(state, model, validated, &mut iter, window)?;
        let index_base = data.len();
        if next_batch.is_empty() {
            data.extend(collect_batch(current, index_base, validated.encoding_format).await?);
            break;
        }
        let (chunk, next_receivers) = tokio::try_join!(
            collect_batch(current, index_base, validated.encoding_format),
            async {
                state
                    .handle
                    .submit_batch_with_trace(next_batch, trace.cloned())
                    .await
                    .map_err(ApiError::from)
            }
        )?;
        data.extend(chunk);
        current = next_receivers;
    }
    Ok(data)
}

fn canonical_request(
    id: RequestId,
    model: ModelId,
    tokens: Vec<u32>,
    media: Vec<MediaInput>,
    pooling: Pooling,
    dimensions: Option<usize>,
    normalize: bool,
) -> CanonicalRequest {
    CanonicalRequest {
        id,
        model,
        session: None,
        input: RequestInput::Sequence {
            tokens: tokens.into(),
            media,
        },
        workload: Workload::Embed {
            pooling,
            dimensions,
            normalize,
        },
        qos: Qos::default(),
        sampling: Sampling::default(),
        prefix_boundary: None,
        on_finish: FinishedState::Release,
        extensions: BTreeMap::new(),
    }
}

async fn await_embedding(
    receiver: &mut Receiver<infer_core::Result<EngineOutput>>,
) -> ApiResult<Vec<f32>> {
    while let Some(event) = receiver.recv().await {
        if let EngineOutput::Finished(result) = event? {
            finish_reason(&result.reason)?;
            let Some(WorkloadOutput::Embedding(values)) = result.output else {
                return Err(Error::invariant("embedding completed without vector output").into());
            };
            return Ok(values.as_slice().to_vec());
        }
    }
    Err(Error::new(
        ErrorCode::Backend,
        "embedding stream closed before completion",
    )
    .into())
}

fn encode_vector(values: Vec<f32>, format: EncodingFormat) -> EmbeddingVector {
    match format {
        EncodingFormat::Float => EmbeddingVector::Float(values),
        EncodingFormat::Base64 => {
            let mut bytes = Vec::with_capacity(values.len().saturating_mul(F32_BYTES));
            for value in values {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            EmbeddingVector::Base64(encode_base64(&bytes))
        }
    }
}

pub(super) fn encode_base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(
        bytes
            .len()
            .div_ceil(BASE64_INPUT_STRIDE)
            .saturating_mul(BASE64_OUTPUT_STRIDE),
    );
    for chunk in bytes.chunks(BASE64_INPUT_STRIDE) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().map_or(0, u32::from);
        let b2 = chunk.get(2).copied().map_or(0, u32::from);
        let triple = (b0 << BYTE_SHIFT_HI) | (b1 << BYTE_SHIFT_MID) | b2;
        out.push(char::from(
            BASE64_ALPHABET[((triple >> BASE64_SHIFT_0) & BASE64_MASK) as usize],
        ));
        out.push(char::from(
            BASE64_ALPHABET[((triple >> BASE64_SHIFT_1) & BASE64_MASK) as usize],
        ));
        if chunk.len() > 1 {
            out.push(char::from(
                BASE64_ALPHABET[((triple >> BASE64_SHIFT_2) & BASE64_MASK) as usize],
            ));
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(char::from(BASE64_ALPHABET[(triple & BASE64_MASK) as usize]));
        } else {
            out.push('=');
        }
    }
    out
}
