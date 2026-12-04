//! Wire DTOs and validation for `POST /v1/embeddings`.
use infer_core::{Error, Result};
use infer_ir::Pooling;
use serde::Deserialize;

/// Maximum input items accepted in one `/v1/embeddings` request.
const MAX_EMBEDDING_INPUTS: usize = 2048;

/// `OpenAI` `/v1/embeddings` request payload.
#[derive(Deserialize)]
pub(in super::super) struct EmbeddingRequest {
    pub(super) model: String,
    pub(super) input: EmbeddingInput,
    #[serde(default)]
    pub(super) dimensions: Option<usize>,
    #[serde(default)]
    pub(super) encoding_format: Option<EncodingFormat>,
    #[serde(default)]
    pub(super) normalize: Option<bool>,
    #[serde(default)]
    pub(super) pooling: Option<PoolingMode>,
    #[serde(default)]
    pub(super) user: Option<String>,
}

/// Text or pre-tokenized input accepted by `/v1/embeddings`.
#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum EmbeddingInput {
    Text(String),
    Texts(Vec<String>),
    Tokens(Vec<u32>),
    TokenBatches(Vec<Vec<u32>>),
}

/// Wire encoding of each returned embedding vector.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum EncodingFormat {
    #[default]
    Float,
    Base64,
}

/// Optional pooling override on `/v1/embeddings`.
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum PoolingMode {
    Mean,
    Last,
}

impl From<PoolingMode> for Pooling {
    fn from(mode: PoolingMode) -> Self {
        match mode {
            PoolingMode::Mean => Self::Mean,
            PoolingMode::Last => Self::Last,
        }
    }
}

/// Validated input items ready for tokenization or direct execution.
pub(super) enum PreparedInputs {
    Texts(Vec<String>),
    Tokens(Vec<Vec<u32>>),
}

impl EmbeddingRequest {
    /// Validate wire fields and normalize single-item inputs into a batch.
    ///
    /// # Errors
    /// Rejects empty inputs, zero dimensions, or batches exceeding [`MAX_EMBEDDING_INPUTS`].
    pub(super) fn validate(self) -> Result<(ValidatedRequest, PreparedInputs)> {
        if self.dimensions == Some(0) {
            return Err(Error::invalid("dimensions must be positive"));
        }
        let inputs = match self.input {
            EmbeddingInput::Text(text) => PreparedInputs::Texts(vec![text]),
            EmbeddingInput::Texts(texts) => {
                if texts.is_empty() || texts.len() > MAX_EMBEDDING_INPUTS {
                    return Err(Error::invalid("embedding input batch size out of range"));
                }
                PreparedInputs::Texts(texts)
            }
            EmbeddingInput::Tokens(tokens) => {
                if tokens.is_empty() {
                    return Err(Error::invalid("embedding token input must not be empty"));
                }
                PreparedInputs::Tokens(vec![tokens])
            }
            EmbeddingInput::TokenBatches(batches) => {
                if batches.is_empty()
                    || batches.len() > MAX_EMBEDDING_INPUTS
                    || batches.iter().any(Vec::is_empty)
                {
                    return Err(Error::invalid(
                        "embedding token batch size or empty sequence invalid",
                    ));
                }
                PreparedInputs::Tokens(batches)
            }
        };
        let validated = ValidatedRequest {
            model: self.model,
            dimensions: self.dimensions,
            encoding_format: self.encoding_format.unwrap_or_default(),
            normalize: self.normalize.unwrap_or(true),
            pooling: self.pooling.map_or(Pooling::Mean, Pooling::from),
            user: self.user,
        };
        Ok((validated, inputs))
    }
}

pub(super) struct ValidatedRequest {
    pub(super) model: String,
    pub(super) dimensions: Option<usize>,
    pub(super) encoding_format: EncodingFormat,
    pub(super) normalize: bool,
    pub(super) pooling: Pooling,
    pub(super) user: Option<String>,
}
