//! Wire DTOs and validation for `POST /v1/embeddings` (text, token IDs, and multimodal messages).
use super::super::error::RequestError;
use infer_ir::Pooling;
use serde::Deserialize;
use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde_json::Value;
use std::convert::Infallible;
use std::fmt;
use std::result::Result as StdResult;

/// Maximum input items accepted in one `/v1/embeddings` request.
const MAX_EMBEDDING_INPUTS: usize = 2048;

/// `OpenAI` / vLLM-compatible `/v1/embeddings` request payload.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(in super::super) struct EmbeddingRequest {
    pub(super) model: String,
    #[serde(default)]
    pub(super) input: Option<EmbeddingInput>,
    #[serde(default)]
    pub(super) messages: Option<Vec<EmbeddingMessage>>,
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
pub(super) enum EmbeddingInput {
    Text(String),
    Texts(Vec<String>),
    Tokens(Vec<u32>),
    TokenBatches(Vec<Vec<u32>>),
}

impl<'de> Deserialize<'de> for EmbeddingInput {
    fn deserialize<D>(deserializer: D) -> StdResult<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct InputVisitor;

        impl<'de> Visitor<'de> for InputVisitor {
            type Value = EmbeddingInput;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(
                    "a string, a list of strings, a list of token ids, or a list of token-id lists",
                )
            }

            fn visit_str<E: de::Error>(self, value: &str) -> StdResult<Self::Value, E> {
                Ok(EmbeddingInput::Text(value.to_owned()))
            }

            fn visit_string<E: de::Error>(self, value: String) -> StdResult<Self::Value, E> {
                Ok(EmbeddingInput::Text(value))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> StdResult<Self::Value, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element::<Value>()? {
                    items.push(item);
                }
                classify_input(items).map_err(de::Error::custom)
            }
        }

        deserializer.deserialize_any(InputVisitor)
    }
}

/// Classify one array-form input, rejecting mixed shapes with the entry that first differs.
fn classify_input(items: Vec<Value>) -> StdResult<EmbeddingInput, String> {
    if items.is_empty() {
        return Ok(EmbeddingInput::Texts(Vec::new()));
    }
    if items.iter().all(Value::is_string) {
        return Ok(EmbeddingInput::Texts(
            items
                .into_iter()
                .map(|item| item.as_str().unwrap_or_default().to_owned())
                .collect(),
        ));
    }
    if items.iter().all(|item| item.as_u64().is_some()) {
        return items
            .into_iter()
            .map(|item| {
                item.as_u64()
                    .and_then(|value| u32::try_from(value).ok())
                    .ok_or_else(|| "input token ids must be 32-bit unsigned integers".to_owned())
            })
            .collect::<StdResult<Vec<u32>, String>>()
            .map(EmbeddingInput::Tokens);
    }
    if items.iter().all(Value::is_array) {
        let mut batches = Vec::with_capacity(items.len());
        for (index, item) in items.into_iter().enumerate() {
            let Some(sequence) = item.as_array() else {
                return Err(format!("input[{index}] must be a list of token ids"));
            };
            let tokens = sequence
                .iter()
                .map(|token| {
                    token
                        .as_u64()
                        .and_then(|value| u32::try_from(value).ok())
                        .ok_or_else(|| {
                            format!("input[{index}] must contain only 32-bit unsigned token ids")
                        })
                })
                .collect::<StdResult<Vec<u32>, String>>()?;
            batches.push(tokens);
        }
        return Ok(EmbeddingInput::TokenBatches(batches));
    }
    Err("input entries must be all strings, all token ids, or all token-id lists".to_owned())
}

/// One multimodal embedding message (`messages` field, compatible with vLLM multimodal embeddings).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EmbeddingMessage {
    #[serde(default)]
    pub(super) role: String,
    pub(super) content: EmbeddingContent,
}

/// Text or structured content parts inside one multimodal embedding message.
pub(super) enum EmbeddingContent {
    Text(String),
    Parts(Vec<EmbeddingPart>),
}

impl<'de> Deserialize<'de> for EmbeddingContent {
    fn deserialize<D>(deserializer: D) -> StdResult<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ContentVisitor;

        impl<'de> Visitor<'de> for ContentVisitor {
            type Value = EmbeddingContent;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a string or a list of content parts")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> StdResult<Self::Value, E> {
                Ok(EmbeddingContent::Text(value.to_owned()))
            }

            fn visit_string<E: de::Error>(self, value: String) -> StdResult<Self::Value, E> {
                Ok(EmbeddingContent::Text(value))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> StdResult<Self::Value, A::Error> {
                let mut parts = Vec::new();
                while let Some(part) = seq.next_element::<EmbeddingPart>()? {
                    parts.push(part);
                }
                Ok(EmbeddingContent::Parts(parts))
            }
        }

        deserializer.deserialize_any(ContentVisitor)
    }
}

/// One content part inside a multimodal embedding message.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum EmbeddingPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrlRef },
}

/// Enters an unknown key's value so the tracked path includes the key, then rejects it.
struct UnknownFieldSeed<'a>(&'a str);

impl<'de> DeserializeSeed<'de> for UnknownFieldSeed<'_> {
    type Value = Infallible;

    fn deserialize<D>(self, _: D) -> StdResult<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Err(de::Error::unknown_field(self.0, &["url"]))
    }
}

/// Image URL reference (`{"url": "..."}` or plain string URL).
pub(super) enum ImageUrlRef {
    Object { url: String },
    Url(String),
}

impl<'de> Deserialize<'de> for ImageUrlRef {
    fn deserialize<D>(deserializer: D) -> StdResult<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ImageUrlVisitor;

        impl<'de> Visitor<'de> for ImageUrlVisitor {
            type Value = ImageUrlRef;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a URL string or an object with exactly a `url` field")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> StdResult<Self::Value, E> {
                Ok(ImageUrlRef::Url(value.to_owned()))
            }

            fn visit_string<E: de::Error>(self, value: String) -> StdResult<Self::Value, E> {
                Ok(ImageUrlRef::Url(value))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> StdResult<Self::Value, A::Error> {
                let mut url = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key != "url" {
                        // Raised while the value is entered so `serde_path_to_error` records the
                        // key in the reported path.
                        let _ = map.next_value_seed(UnknownFieldSeed(&key))?;
                    }
                    if url.is_some() {
                        return Err(de::Error::duplicate_field("url"));
                    }
                    url = Some(map.next_value::<String>()?);
                }
                url.map(|url| ImageUrlRef::Object { url })
                    .ok_or_else(|| de::Error::missing_field("url"))
            }
        }

        deserializer.deserialize_any(ImageUrlVisitor)
    }
}

impl ImageUrlRef {
    pub(super) const fn as_url(&self) -> &str {
        match self {
            Self::Object { url } | Self::Url(url) => url.as_str(),
        }
    }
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
    Messages(Vec<EmbeddingMessage>),
}

impl EmbeddingRequest {
    /// Validate wire fields and normalize single-item inputs into a batch.
    ///
    /// # Errors
    /// Rejects empty inputs, zero dimensions, mutually exclusive `input`/`messages`, or batches
    /// exceeding [`MAX_EMBEDDING_INPUTS`].
    pub(super) fn validate(
        self,
        default_pooling: Pooling,
    ) -> StdResult<(ValidatedRequest, PreparedInputs), RequestError> {
        if self.model.is_empty() {
            return Err(RequestError::missing(
                "model",
                "model must be a nonempty string",
            ));
        }
        if self.dimensions == Some(0) {
            return Err(RequestError::value("dimensions", "at least 1", 0));
        }
        let inputs = match (self.input, self.messages) {
            (Some(_), Some(_)) => {
                return Err(RequestError::new(
                    "messages",
                    "provide either input or messages, not both",
                ));
            }
            (None, None) => {
                return Err(RequestError::missing(
                    "input",
                    "input is required when messages is absent",
                ));
            }
            (Some(EmbeddingInput::Text(text)), None) => PreparedInputs::Texts(vec![text]),
            (Some(EmbeddingInput::Texts(texts)), None) => {
                if texts.is_empty() || texts.len() > MAX_EMBEDDING_INPUTS {
                    return Err(RequestError::value(
                        "input",
                        format!("1..{MAX_EMBEDDING_INPUTS} texts"),
                        texts.len(),
                    ));
                }
                PreparedInputs::Texts(texts)
            }
            (Some(EmbeddingInput::Tokens(tokens)), None) => {
                if tokens.is_empty() {
                    return Err(RequestError::missing(
                        "input",
                        "token input must contain at least one token",
                    ));
                }
                PreparedInputs::Tokens(vec![tokens])
            }
            (Some(EmbeddingInput::TokenBatches(batches)), None) => {
                if batches.is_empty() || batches.len() > MAX_EMBEDDING_INPUTS {
                    return Err(RequestError::value(
                        "input",
                        format!("1..{MAX_EMBEDDING_INPUTS} token sequences"),
                        batches.len(),
                    ));
                }
                if let Some(index) = batches.iter().position(Vec::is_empty) {
                    return Err(RequestError::missing(
                        format!("input[{index}]"),
                        "token sequence must not be empty",
                    ));
                }
                PreparedInputs::Tokens(batches)
            }
            (None, Some(messages)) => {
                if messages.is_empty() {
                    return Err(RequestError::missing(
                        "messages",
                        "messages must contain at least one message",
                    ));
                }
                PreparedInputs::Messages(messages)
            }
        };
        let validated = ValidatedRequest {
            model: self.model,
            dimensions: self.dimensions,
            encoding_format: self.encoding_format.unwrap_or_default(),
            normalize: self.normalize.unwrap_or(true),
            pooling: self.pooling.map_or(default_pooling, Pooling::from),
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
