use super::error::RequestError;
use crate::constants::GENERATED_TOKEN_STAGING_BYTES;
use crate::constants::TEXT_STAGING_EXPANSION;
use crate::constants::TEXT_STAGING_OVERHEAD_BYTES;
use crate::media::MediaRequest;
use infer_core::{Error, Result};
use infer_ir::Modality;
use infer_model_input::{ChatMessage, ToolCall};
use serde::de::{self, MapAccess, Visitor};
use serde_json::Value;
use std::collections::BTreeSet;
use std::fmt;
use std::io;
use std::result::Result as StdResult;

/// Zero-allocation writer that counts serialized UTF-8 byte lengths.
struct ByteCounter(usize);

impl io::Write for ByteCounter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0 = self.0.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn serialized_json_len<T: serde::Serialize>(value: &T) -> usize {
    let mut counter = ByteCounter(0);
    if serde_json::to_writer(&mut counter, value).is_ok() {
        counter.0
    } else {
        0
    }
}

/// Maximum chat messages accepted in one generation request.
const MAX_CHAT_MESSAGES: usize = 256;
/// Output budget of a `/v1/completions` request that omits `max_tokens`, as `OpenAI` defines it.
const DEFAULT_COMPLETION_TOKENS: usize = 16;
/// Output budget of a chat that omits its limit: room for a long answer with its reasoning. It is
/// not the rest of the context, because admission reserves state and host memory for the budget.
const DEFAULT_CHAT_TOKENS: usize = 4096;
/// Largest number of function tools accepted in one request.
const MAX_TOOLS: usize = 128;
/// `OpenAI` function names contain at most 64 ASCII characters.
const MAX_TOOL_NAME_BYTES: usize = 64;
/// Longest `prompt_cache_key` accepted on `OpenAI` generation routes.
pub(super) const MAX_CACHE_KEY_BYTES: usize = 256;

/// An opaque protocol-defined JSON value (tool schema, request input item, ...).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub(super) struct OpaqueJson(pub(super) Value);

/// The generated-token budget a request asked for, before the service cap and remaining
/// context apply.
#[derive(Clone, Copy)]
pub(super) enum RequestedOutput {
    /// The client set `max_tokens` or `max_completion_tokens`.
    Explicit(usize),
    /// The route's own budget, lowered to the service cap and to what the prompt leaves of the
    /// context.
    Default(usize),
}

/// Tool calling enabled by one request.
///
/// Strict schemas, required/named choices and single-call requests carry a generation matcher.
#[derive(Debug)]
pub(super) enum ToolPolicy {
    /// No `tools`, or `tool_choice: "none"`. Structured calls are not published.
    Disabled,
    /// Calls are parsed from the completed response and published when they name a declared tool.
    Auto {
        declared: BTreeSet<String>,
        /// The declared tools as the chat template expects them.
        template: Option<OpaqueJson>,
        constraint: Option<infer_model_input::ToolConstraints>,
    },
}

impl ToolPolicy {
    pub(super) const fn constraint(&self) -> Option<&infer_model_input::ToolConstraints> {
        match self {
            Self::Disabled => None,
            Self::Auto { constraint, .. } => constraint.as_ref(),
        }
    }

    /// Take ownership of the generation constraint without cloning the tool schema tree.
    pub(super) const fn take_constraint(&mut self) -> Option<infer_model_input::ToolConstraints> {
        match self {
            Self::Disabled => None,
            Self::Auto { constraint, .. } => constraint.take(),
        }
    }

    /// Declared names for the parser, if any call may be published.
    pub(super) const fn declared(&self) -> Option<&BTreeSet<String>> {
        match self {
            Self::Disabled => None,
            Self::Auto { declared, .. } => Some(declared),
        }
    }
    /// Declared tools for the chat template.
    #[cfg(test)]
    pub(super) const fn template(&self) -> Option<&OpaqueJson> {
        match self {
            Self::Disabled => None,
            Self::Auto { template, .. } => template.as_ref(),
        }
    }
    /// Take ownership of the template tools without cloning the tool schema tree.
    pub(super) const fn take_template(&mut self) -> Option<OpaqueJson> {
        match self {
            Self::Disabled => None,
            Self::Auto { template, .. } => template.take(),
        }
    }
    /// Whether a completed response should be parsed for calls.
    pub(super) const fn parses(&self) -> bool {
        matches!(self, Self::Auto { .. })
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GenerationRequest {
    pub model: String,
    pub messages: Option<Vec<WireMessage>>,
    pub prompt: Option<String>,
    pub max_tokens: Option<usize>,
    pub max_completion_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub seed: Option<u64>,
    pub stream: Option<bool>,
    pub n: Option<usize>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub enable_thinking: Option<bool>,
    pub chat_template_kwargs: Option<ChatTemplateOptions>,
    pub tools: Option<Vec<WireTool>>,
    pub tool_choice: Option<WireToolChoice>,
    pub parallel_tool_calls: Option<bool>,
    pub stream_options: Option<StreamOptions>,
    pub mm_processor_kwargs: Option<crate::ImageProcessingOptions>,
    pub prompt_cache_key: Option<String>,
}

/// Template variables in the nested form that other servers accept.
#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ChatTemplateOptions {
    pub enable_thinking: Option<bool>,
}

/// Streaming modifiers accepted alongside `stream=true`.
#[derive(Debug, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

impl GenerationRequest {
    /// Check the wire parameters and return the requested output budget.
    ///
    /// # Errors
    /// Rejects a prompt shape the route does not accept, a role the template cannot render, an
    /// out-of-range sampling value, and a token limit the service cannot honour. Each rejection
    /// names the offending wire field and states the accepted value.
    pub(super) fn validate(&self, chat: bool) -> StdResult<RequestedOutput, RequestError> {
        if let Some(options) = &self.mm_processor_kwargs {
            options
                .validate()
                .map_err(|error| RequestError::new("mm_processor_kwargs", error.message))?;
        }
        if let Some(key) = &self.prompt_cache_key
            && key.len() > MAX_CACHE_KEY_BYTES
        {
            return Err(RequestError::value(
                "prompt_cache_key",
                format!("at most {MAX_CACHE_KEY_BYTES} bytes"),
                key.len(),
            ));
        }
        if self.model.is_empty() {
            return Err(RequestError::new("model", "model must not be empty"));
        }
        if chat {
            self.check_chat()?;
        } else {
            self.check_completions()?;
        }
        let output = self.check_token_limit(chat)?;
        self.check_sampling()?;
        if self.stream_options.is_some() && self.stream != Some(true) {
            return Err(RequestError::new(
                "stream_options",
                "stream_options requires stream=true",
            ));
        }
        Ok(output)
    }

    /// The thinking mode the request asks for, in either form.
    pub(super) fn thinking(&self) -> Option<bool> {
        self.enable_thinking.or_else(|| {
            self.chat_template_kwargs
                .as_ref()
                .and_then(|options| options.enable_thinking)
        })
    }

    /// Reject a chat body the template cannot render.
    fn check_chat(&self) -> StdResult<(), RequestError> {
        if let (Some(field), Some(nested)) = (
            self.enable_thinking,
            self.chat_template_kwargs
                .as_ref()
                .and_then(|options| options.enable_thinking),
        ) && field != nested
        {
            return Err(RequestError::new(
                "chat_template_kwargs",
                "enable_thinking and chat_template_kwargs.enable_thinking disagree",
            ));
        }
        if self.prompt.is_some() {
            return Err(RequestError::new(
                "prompt",
                "the chat route accepts messages and rejects prompt",
            ));
        }
        let messages = self.messages.as_deref().unwrap_or_default();
        if messages.is_empty() {
            return Err(RequestError::new(
                "messages",
                "messages must contain at least one message",
            ));
        }
        if messages.len() > MAX_CHAT_MESSAGES {
            return Err(RequestError::value(
                "messages",
                format!("at most {MAX_CHAT_MESSAGES} entries"),
                messages.len(),
            ));
        }
        if let Some((index, message)) = messages.iter().enumerate().find(|(_, message)| {
            !["system", "user", "assistant", "tool"].contains(&message.role.as_str())
        }) {
            return Err(RequestError::value(
                format!("messages[{index}].role"),
                "one of system, user, assistant or tool",
                &message.role,
            ));
        }
        Ok(())
    }

    /// Reject generation fields that only the chat route accepts, and a missing prompt.
    fn check_completions(&self) -> StdResult<(), RequestError> {
        if self.messages.is_some() {
            return Err(RequestError::new(
                "messages",
                "the completions route accepts prompt and rejects messages",
            ));
        }
        if self.prompt.as_ref().is_none_or(String::is_empty) {
            return Err(RequestError::new(
                "prompt",
                "prompt must be a nonempty string",
            ));
        }
        for (present, param, message) in [
            (
                self.max_completion_tokens.is_some(),
                "max_completion_tokens",
                "use max_tokens on the completions route",
            ),
            (
                self.tools.is_some(),
                "tools",
                "tools are only accepted on the chat route",
            ),
            (
                self.tool_choice.is_some(),
                "tool_choice",
                "tool_choice is only accepted on the chat route",
            ),
            (
                self.parallel_tool_calls.is_some(),
                "parallel_tool_calls",
                "parallel_tool_calls is only accepted on the chat route",
            ),
            (
                self.chat_template_kwargs.is_some(),
                "chat_template_kwargs",
                "chat_template_kwargs is only accepted on the chat route",
            ),
            (
                self.mm_processor_kwargs.is_some(),
                "mm_processor_kwargs",
                "mm_processor_kwargs is only accepted on the chat route",
            ),
        ] {
            if present {
                return Err(RequestError::new(param, message));
            }
        }
        Ok(())
    }

    /// Resolve the generated-token budget and reject an ambiguous or empty limit.
    fn check_token_limit(&self, chat: bool) -> StdResult<RequestedOutput, RequestError> {
        if self.max_tokens.is_some() && self.max_completion_tokens.is_some() {
            return Err(RequestError::new(
                "max_tokens",
                "provide only one of max_tokens and max_completion_tokens",
            ));
        }
        let Some(tokens) = self.max_completion_tokens.or(self.max_tokens) else {
            return Ok(RequestedOutput::Default(if chat {
                DEFAULT_CHAT_TOKENS
            } else {
                DEFAULT_COMPLETION_TOKENS
            }));
        };
        if tokens == 0 {
            let param = if self.max_completion_tokens.is_some() {
                "max_completion_tokens"
            } else {
                "max_tokens"
            };
            return Err(RequestError::value(param, "at least 1", tokens));
        }
        Ok(RequestedOutput::Explicit(tokens))
    }

    /// Reject sampling values the sampler cannot honour.
    fn check_sampling(&self) -> StdResult<(), RequestError> {
        if self.n == Some(0) {
            return Err(RequestError::value("n", "at least 1", 0));
        }
        if let Some(temperature) = self.temperature
            && (!temperature.is_finite() || !(0.0..=2.0).contains(&temperature))
        {
            return Err(RequestError::value(
                "temperature",
                "a finite number between 0 and 2",
                temperature,
            ));
        }
        if let Some(top_p) = self.top_p
            && (!top_p.is_finite() || !(0.0..=1.0).contains(&top_p))
        {
            return Err(RequestError::value(
                "top_p",
                "a finite number between 0 and 1",
                top_p,
            ));
        }
        if self.n.is_some_and(|n| n != 1) {
            return Err(RequestError::unsupported("n", "only n=1 is supported"));
        }
        Ok(())
    }

    /// Resolve the request's tool-calling mode.
    ///
    /// # Errors
    /// Rejects a malformed declaration or a
    /// `tool_choice` that names a tool the request did not declare.
    pub(super) fn tool_policy(&self, chat: bool) -> StdResult<ToolPolicy, RequestError> {
        if !chat {
            return Ok(ToolPolicy::Disabled);
        }
        let declared_tools = self.tools.as_deref().unwrap_or_default();
        let (names, template) = declared_tool_set(declared_tools)?;
        let parallel = self.parallel_tool_calls.unwrap_or(true);
        let (enabled, required, selected) =
            self.tool_choice_mode(&names, declared_tools.is_empty())?;
        if !enabled {
            return Ok(ToolPolicy::Disabled);
        }
        if names.is_empty() && required {
            return Err(RequestError::new(
                "tool_choice",
                "required tool choice needs declared tools",
            ));
        }
        let template = Value::Array(template);
        let constrained = required
            || selected.is_some()
            || !parallel
            || declared_tools
                .iter()
                .any(|tool| tool.function.strict == Some(true));
        let constraint = constrained.then(|| infer_model_input::ToolConstraints {
            tools: template.clone(),
            required,
            named: selected,
            parallel,
        });
        Ok(ToolPolicy::Auto {
            declared: names,
            template: Some(OpaqueJson(template)),
            constraint,
        })
    }

    /// Resolve `tool_choice` against the declared tool names.
    fn tool_choice_mode(
        &self,
        names: &BTreeSet<String>,
        none_declared: bool,
    ) -> StdResult<(bool, bool, Option<String>), RequestError> {
        let mut required = false;
        let mut selected = None;
        let enabled = match &self.tool_choice {
            None => !none_declared,
            Some(WireToolChoice::Mode(mode)) => match mode.as_str() {
                "auto" => !none_declared,
                "none" => false,
                "required" => {
                    required = true;
                    true
                }
                _ => {
                    return Err(RequestError::value(
                        "tool_choice",
                        "one of auto, none or required",
                        format!("{mode:?}"),
                    ));
                }
            },
            Some(WireToolChoice::Named { kind, function }) => {
                if kind != "function" || !names.contains(&function.name) {
                    return Err(RequestError::new(
                        "tool_choice.function.name",
                        "tool_choice must name a declared function tool",
                    ));
                }
                selected = Some(function.name.clone());
                true
            }
        };
        Ok((enabled, required, selected))
    }

    /// Convert the wire messages into the internal history, checking result association.
    ///
    /// # Errors
    /// Rejects unsupported content parts, an assistant call without an identifier, a duplicated
    /// call identifier, and a `tool` result that does not answer an earlier assistant call.
    pub(super) fn chat_messages(
        &mut self,
    ) -> StdResult<(Vec<ChatMessage>, Vec<MediaRequest>), RequestError> {
        let wire = self.messages.take().unwrap_or_default();
        let mut call_ids = BTreeSet::new();
        let mut out = Vec::with_capacity(wire.len());
        let mut media_requests = Vec::new();
        for (index, mut message) in wire.into_iter().enumerate() {
            let (text, media) = message.take_rendered(index)?;
            if !media.is_empty() && message.role != "user" {
                return Err(RequestError::new(
                    format!("messages[{index}].content"),
                    "only a user message may carry media",
                ));
            }
            media_requests.extend(media);
            let mut history = ChatMessage::new(message.role.as_str(), text);
            if message.reasoning_content.is_some() && message.role != "assistant" {
                return Err(RequestError::new(
                    format!("messages[{index}].reasoning_content"),
                    "only an assistant message may carry reasoning_content",
                ));
            }
            history.reasoning = message
                .reasoning_content
                .take()
                .filter(|reasoning| !reasoning.is_empty());
            if !message.tool_calls.is_empty() && message.role != "assistant" {
                return Err(RequestError::new(
                    format!("messages[{index}].tool_calls"),
                    "only an assistant message may carry tool_calls",
                ));
            }
            for (call_index, call) in message.tool_calls.into_iter().enumerate() {
                let call_path = format!("messages[{index}].tool_calls[{call_index}]");
                if call.id.trim().is_empty() {
                    return Err(RequestError::missing(
                        format!("{call_path}.id"),
                        "tool call id must not be empty",
                    ));
                }
                if call.function.name.trim().is_empty() {
                    return Err(RequestError::missing(
                        format!("{call_path}.function.name"),
                        "tool call name must not be empty",
                    ));
                }
                if call.kind.as_deref().is_some_and(|kind| kind != "function") {
                    return Err(RequestError::unsupported(
                        format!("{call_path}.type"),
                        "only function tool calls are supported",
                    ));
                }
                if !call_ids.insert(call.id.clone()) {
                    return Err(RequestError::value(
                        format!("{call_path}.id"),
                        "unique across the request's tool calls",
                        format!("{:?}", call.id),
                    ));
                }
                history.tool_calls.push(ToolCall {
                    id: call.id,
                    name: call.function.name,
                    arguments: call.function.arguments,
                });
            }
            if let Some(id) = message.tool_call_id.take() {
                if message.role != "tool" {
                    return Err(RequestError::new(
                        format!("messages[{index}].tool_call_id"),
                        "only a tool message may carry tool_call_id",
                    ));
                }
                // A result must answer a call the same history contains. History may reference
                // tools that are no longer declared; it just cannot invent an association.
                if !call_ids.contains(&id) {
                    return Err(RequestError::new(
                        format!("messages[{index}].tool_call_id"),
                        "tool result must answer an earlier assistant tool call",
                    ));
                }
                history.tool_call_id = Some(id);
            } else if message.role == "tool" {
                return Err(RequestError::missing(
                    format!("messages[{index}].tool_call_id"),
                    "a tool message requires tool_call_id",
                ));
            }
            out.push(history);
        }
        if out.is_empty() {
            return Err(RequestError::missing(
                "messages",
                "chat requires nonempty messages",
            ));
        }
        Ok((out, media_requests))
    }

    pub(super) fn preparation_bytes(&self, generated: usize) -> Result<usize> {
        let text = self
            .messages
            .as_ref()
            .map_or(Some(0), |messages| {
                messages
                    .iter()
                    .enumerate()
                    .try_fold(0usize, |sum, (index, message)| {
                        sum.checked_add(message.text_len(index))
                    })
            })
            .and_then(|bytes| bytes.checked_add(self.prompt.as_ref().map_or(0, String::len)))
            .and_then(|bytes| {
                bytes.checked_add(self.tools.as_deref().map_or(0, |tools| {
                    tools.iter().fold(0usize, |sum, tool| {
                        sum.saturating_add(serialized_json_len(tool))
                    })
                }))
            });
        text.and_then(|n| n.checked_mul(TEXT_STAGING_EXPANSION))
            .and_then(|n| n.checked_add(TEXT_STAGING_OVERHEAD_BYTES))
            .and_then(|n| {
                generated
                    .checked_mul(GENERATED_TOKEN_STAGING_BYTES)
                    .and_then(|tail| n.checked_add(tail))
            })
            .ok_or_else(|| Error::invalid("text preparation budget overflow"))
    }
}

/// Validate the declared tools and return their names and template form.
fn declared_tool_set(
    tools: &[WireTool],
) -> StdResult<(BTreeSet<String>, Vec<Value>), RequestError> {
    if tools.len() > MAX_TOOLS {
        return Err(RequestError::value(
            "tools",
            format!("at most {MAX_TOOLS} entries"),
            tools.len(),
        ));
    }
    let mut names = BTreeSet::new();
    let mut template = Vec::with_capacity(tools.len());
    for (index, tool) in tools.iter().enumerate() {
        if tool.kind != "function" {
            return Err(RequestError::unsupported(
                format!("tools[{index}].type"),
                "only function tools are supported",
            ));
        }
        let name = &tool.function.name;
        if name.is_empty()
            || name.len() > MAX_TOOL_NAME_BYTES
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
        {
            return Err(RequestError::value(
                format!("tools[{index}].function.name"),
                "1..64 ASCII letters, digits, underscores or dashes",
                format!("{name:?}"),
            ));
        }
        if !names.insert(name.clone()) {
            return Err(RequestError::value(
                format!("tools[{index}].function.name"),
                "unique across the declared tools",
                format!("{name:?}"),
            ));
        }
        template.push(
            serde_json::to_value(TemplateTool {
                kind: "function",
                function: &tool.function,
            })
            .map_err(|error| {
                Error::invalid(format!("tool declaration could not be encoded: {error}"))
            })?,
        );
    }
    Ok((names, template))
}

/// One assistant or tool message on the wire.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WireMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default, deserialize_with = "nullable_tool_calls")]
    pub tool_calls: Vec<WireToolCall>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    /// Reasoning text this service published for an earlier assistant turn.
    ///
    /// Clients replay it with the assistant message, and it reaches the template's reasoning
    /// slot, so the prompt shows the model the reasoning it generated.
    #[serde(default)]
    pub reasoning_content: Option<String>,
}

/// SDK message serialization can include `tool_calls: null`.
fn nullable_tool_calls<'de, D>(deserializer: D) -> StdResult<Vec<WireToolCall>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    Ok(Option::<Vec<WireToolCall>>::deserialize(deserializer)?.unwrap_or_default())
}

impl WireMessage {
    /// The message parts in order, validating each one.
    fn parts(&self, message: usize) -> StdResult<Vec<WirePart<'_>>, RequestError> {
        match &self.content {
            None | Some(Value::Null) => Ok(Vec::new()),
            Some(Value::String(text)) => Ok(vec![WirePart::Text(text.as_str())]),
            Some(Value::Array(parts)) => parts
                .iter()
                .enumerate()
                .map(|(index, part)| wire_part(part, &part_path(message, index)))
                .collect(),
            Some(_) => Err(RequestError::new(
                format!("messages[{message}].content"),
                "message content must be a string, null, or a list of content parts",
            )),
        }
    }
    /// Total text, URL and call bytes used to estimate staging.
    fn text_len(&self, message: usize) -> usize {
        let content = self.parts(message).map_or(0, |parts| {
            parts.iter().fold(0usize, |sum, part| match part {
                WirePart::Text(text) => sum.saturating_add(text.len()),
                WirePart::Media(media) => sum.saturating_add(media.url.len()),
            })
        });
        self.tool_calls.iter().fold(content, |sum, call| {
            sum.saturating_add(call.id.len())
                .saturating_add(call.function.name.len())
                .saturating_add(call.function.arguments.len())
        })
    }
    /// Rendered text with media placeholders plus the media requests in content order.
    fn take_rendered(
        &mut self,
        message: usize,
    ) -> StdResult<(String, Vec<MediaRequest>), RequestError> {
        let mut text = String::new();
        let mut media = Vec::new();
        let parts = match self.content.take() {
            None | Some(Value::Null) => return Ok((text, media)),
            Some(Value::String(value)) => return Ok((value, media)),
            Some(Value::Array(parts)) => parts,
            Some(_) => {
                return Err(RequestError::new(
                    format!("messages[{message}].content"),
                    "message content must be a string, null, or a list of content parts",
                ));
            }
        };
        for (index, mut part) in parts.into_iter().enumerate() {
            let path = part_path(message, index);
            let modality = match wire_part(&part, &path)? {
                WirePart::Text(value) => {
                    text.push_str(value);
                    continue;
                }
                WirePart::Media(request) => request.modality,
            };
            let (field, key) = match modality {
                Modality::Image => ("image_url", "url"),
                Modality::Video => ("video_url", "url"),
                Modality::Audio if part.get(INPUT_AUDIO).is_some() => (INPUT_AUDIO, "data"),
                Modality::Audio => ("audio_url", "url"),
                _ => return Err(Error::invariant("validated media modality changed").into()),
            };
            let url = part
                .as_object_mut()
                .and_then(|object| object.get_mut(field))
                .and_then(Value::as_object_mut)
                .and_then(|object| object.remove(key))
                .map(|value| match value {
                    // Inline audio is bare base64; a data URI lets it share the URL decoder.
                    Value::String(data) if field == INPUT_AUDIO => {
                        Value::String(format!("{WAV_DATA_URI}{data}"))
                    }
                    other => other,
                });
            if let Some(Value::String(url)) = url {
                text.push_str(placeholder(&modality));
                media.push(MediaRequest { modality, url });
            } else {
                return Err(Error::invariant("validated media URL changed").into());
            }
        }
        Ok((text, media))
    }
}

/// One accepted content part.
enum WirePart<'a> {
    Text(&'a str),
    Media(WireMedia<'a>),
}

struct WireMedia<'a> {
    modality: Modality,
    url: &'a str,
}

const fn placeholder(modality: &Modality) -> &'static str {
    match modality {
        Modality::Image => "<|vision_start|><|image_pad|><|vision_end|>",
        Modality::Video => "<|vision_start|><|video_pad|><|vision_end|>",
        Modality::Audio => "<|audio_start|><|audio_pad|><|audio_end|>",
        Modality::Text | Modality::Extension(_) => "",
    }
}

/// The `OpenAI` inline audio part and its object field.
const INPUT_AUDIO: &str = "input_audio";
/// Data URI prefix of an inline base64 WAV clip.
const WAV_DATA_URI: &str = "data:audio/wav;base64,";

/// JSON path of one content part inside `messages`.
fn part_path(message: usize, index: usize) -> String {
    format!("messages[{message}].content[{index}]")
}

/// Validate one content part and return its text or media reference.
fn wire_part<'a>(part: &'a Value, path: &str) -> StdResult<WirePart<'a>, RequestError> {
    let object = part
        .as_object()
        .ok_or_else(|| RequestError::new(path, "message content part must be an object"))?;
    let kind = object.get("type").and_then(Value::as_str).ok_or_else(|| {
        RequestError::missing(
            format!("{path}.type"),
            "message content part requires a type",
        )
    })?;
    match kind {
        "text" => {
            if let Some(key) = object
                .keys()
                .find(|key| !["type", "text"].contains(&key.as_str()))
            {
                return Err(RequestError::unknown(
                    format!("{path}.{key}"),
                    format!("unknown message content part field {key:?}"),
                ));
            }
            let text = object.get("text").and_then(Value::as_str).ok_or_else(|| {
                RequestError::new(
                    format!("{path}.text"),
                    "text content part requires a string text field",
                )
            })?;
            Ok(WirePart::Text(text))
        }
        "image_url" | "input_image" => Ok(WirePart::Media(image_request(object, path)?)),
        "video_url" | "input_video" => Ok(WirePart::Media(video_request(object, path)?)),
        INPUT_AUDIO => Ok(WirePart::Media(input_audio_request(object, path)?)),
        "audio_url" => Ok(WirePart::Media(audio_url_request(object, path)?)),
        _ => Err(RequestError::unsupported(
            format!("{path}.type"),
            "only text, image_url, video_url, input_audio and audio_url message content parts are supported",
        )),
    }
}

fn validate_public_media_url(url: &str, path: String) -> StdResult<(), RequestError> {
    (url.starts_with("data:") || url.starts_with("http://") || url.starts_with("https://"))
        .ok_or_else(|| {
            RequestError::unsupported(
                path,
                "public media URLs must be data:, http:// or https://; server-local paths are not allowed",
            )
        })
}

fn image_request<'a>(
    object: &'a serde_json::Map<String, Value>,
    path: &str,
) -> StdResult<WireMedia<'a>, RequestError> {
    let field = format!("{path}.image_url");
    let Some(value) = object.get("image_url") else {
        return Err(RequestError::missing(
            format!("{field}.url"),
            "image_url requires a URL",
        ));
    };
    let detail = value
        .as_object()
        .ok_or_else(|| RequestError::new(format!("{field}.url"), "image_url must be an object"))?;
    if let Some(key) = detail
        .keys()
        .find(|key| !["url", "detail"].contains(&key.as_str()))
    {
        return Err(RequestError::unknown(
            format!("{field}.{key}"),
            format!("unknown image_url field {key:?}"),
        ));
    }
    if let Some(detail) = detail.get("detail") {
        let detail = detail.as_str().ok_or_else(|| {
            RequestError::new(format!("{field}.detail"), "image detail must be a string")
        })?;
        if !["auto", "low", "high"].contains(&detail) {
            return Err(RequestError::value(
                format!("{field}.detail"),
                "one of auto, low or high",
                format!("{detail:?}"),
            ));
        }
    }
    let url = detail
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| RequestError::missing(format!("{field}.url"), "image_url requires a URL"))?;
    validate_public_media_url(url, format!("{field}.url"))?;
    Ok(WireMedia {
        modality: Modality::Image,
        url,
    })
}

/// `{"type": "input_audio", "input_audio": {"data": <base64>, "format": "wav"}}`.
fn input_audio_request<'a>(
    object: &'a serde_json::Map<String, Value>,
    path: &str,
) -> StdResult<WireMedia<'a>, RequestError> {
    let field = format!("{path}.{INPUT_AUDIO}");
    let detail = object
        .get(INPUT_AUDIO)
        .and_then(Value::as_object)
        .ok_or_else(|| RequestError::new(&field, "input_audio must be an object"))?;
    if let Some(key) = detail
        .keys()
        .find(|key| !["data", "format"].contains(&key.as_str()))
    {
        return Err(RequestError::unknown(
            format!("{field}.{key}"),
            format!("unknown input_audio field {key:?}"),
        ));
    }
    match detail.get("format").and_then(Value::as_str) {
        Some("wav") => {}
        Some(other) => {
            return Err(RequestError::unsupported(
                format!("{field}.format"),
                format!("input_audio format {other:?} is not supported; send wav"),
            ));
        }
        None => {
            return Err(RequestError::missing(
                format!("{field}.format"),
                "input_audio requires a format",
            ));
        }
    }
    let data = detail
        .get("data")
        .and_then(Value::as_str)
        .filter(|data| !data.is_empty())
        .ok_or_else(|| {
            RequestError::missing(format!("{field}.data"), "input_audio requires data")
        })?;
    Ok(WireMedia {
        modality: Modality::Audio,
        url: data,
    })
}

/// `{"type": "audio_url", "audio_url": {"url": ...}}`, the vLLM spelling of a linked clip.
fn audio_url_request<'a>(
    object: &'a serde_json::Map<String, Value>,
    path: &str,
) -> StdResult<WireMedia<'a>, RequestError> {
    let field = format!("{path}.audio_url");
    let detail = object
        .get("audio_url")
        .and_then(Value::as_object)
        .ok_or_else(|| RequestError::new(&field, "audio_url must be an object"))?;
    if let Some(key) = detail.keys().find(|key| key.as_str() != "url") {
        return Err(RequestError::unknown(
            format!("{field}.{key}"),
            format!("unknown audio_url field {key:?}"),
        ));
    }
    let url = detail
        .get("url")
        .and_then(Value::as_str)
        .filter(|url| !url.is_empty())
        .ok_or_else(|| RequestError::missing(format!("{field}.url"), "audio_url requires a URL"))?;
    validate_public_media_url(url, format!("{field}.url"))?;
    Ok(WireMedia {
        modality: Modality::Audio,
        url,
    })
}

fn video_request<'a>(
    object: &'a serde_json::Map<String, Value>,
    path: &str,
) -> StdResult<WireMedia<'a>, RequestError> {
    let field = format!("{path}.video_url");
    let value = object
        .get("video_url")
        .ok_or_else(|| RequestError::missing(format!("{field}.url"), "video_url requires a URL"))?;
    let detail = value
        .as_object()
        .ok_or_else(|| RequestError::new(format!("{field}.url"), "video_url must be an object"))?;
    if let Some(key) = detail.keys().find(|key| !["url"].contains(&key.as_str())) {
        return Err(RequestError::unknown(
            format!("{field}.{key}"),
            format!("unknown video_url field {key:?}"),
        ));
    }
    let url = detail
        .get("url")
        .and_then(Value::as_str)
        .filter(|url| !url.is_empty())
        .ok_or_else(|| RequestError::missing(format!("{field}.url"), "video_url requires a URL"))?;
    validate_public_media_url(url, format!("{field}.url"))?;
    Ok(WireMedia {
        modality: Modality::Video,
        url,
    })
}

/// An assistant tool call in the history.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WireToolCall {
    pub id: String,
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    pub function: WireToolCallFunction,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WireToolCallFunction {
    pub name: String,
    /// Raw JSON text exactly as the caller received it.
    pub arguments: String,
}

/// One declared function tool.
#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WireTool {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: WireToolFunction,
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WireToolFunction {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

#[derive(serde::Serialize)]
struct TemplateTool<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    function: &'a WireToolFunction,
}

/// `tool_choice` as either a mode string or a named function.
pub(super) enum WireToolChoice {
    Mode(String),
    Named {
        kind: String,
        function: WireToolName,
    },
}

impl<'de> serde::Deserialize<'de> for WireToolChoice {
    fn deserialize<D>(deserializer: D) -> StdResult<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ChoiceVisitor;

        impl<'de> Visitor<'de> for ChoiceVisitor {
            type Value = WireToolChoice;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter
                    .write_str("a tool choice mode string or an object with `type` and `function`")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> StdResult<Self::Value, E> {
                Ok(WireToolChoice::Mode(value.to_owned()))
            }

            fn visit_string<E: de::Error>(self, value: String) -> StdResult<Self::Value, E> {
                Ok(WireToolChoice::Mode(value))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> StdResult<Self::Value, A::Error> {
                let mut kind = None;
                let mut function = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "type" => {
                            if kind.is_some() {
                                return Err(de::Error::duplicate_field("type"));
                            }
                            kind = Some(map.next_value::<String>()?);
                        }
                        "function" => {
                            if function.is_some() {
                                return Err(de::Error::duplicate_field("function"));
                            }
                            function = Some(map.next_value::<WireToolName>()?);
                        }
                        other => {
                            return Err(de::Error::unknown_field(other, &["type", "function"]));
                        }
                    }
                }
                Ok(WireToolChoice::Named {
                    kind: kind.ok_or_else(|| de::Error::missing_field("type"))?,
                    function: function.ok_or_else(|| de::Error::missing_field("function"))?,
                })
            }
        }

        deserializer.deserialize_any(ChoiceVisitor)
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WireToolName {
    pub name: String,
}
