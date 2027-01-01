//! Wire form, validation and conversion of an `OpenAI` Responses request.
//!
//! The Responses protocol describes the same generation the chat route runs, with a different
//! request and output vocabulary. Validation therefore happens here, once, and the result is the
//! internal [`GenerationRequest`] the existing admission and encoding path already understands.
use super::super::error::RequestError;
use super::super::request::OpaqueJson;
use super::super::request::{
    GenerationRequest, WireMessage, WireTool, WireToolCall, WireToolCallFunction, WireToolChoice,
    WireToolFunction, WireToolName,
};
use infer_core::{Error, Result};
use infer_service_spi::ResponseStoreCapabilities;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::result::Result as StdResult;

/// Metadata entries one request may attach.
const MAX_METADATA_ENTRIES: usize = 16;
/// Longest metadata key, as the published contract allows.
const MAX_METADATA_KEY_BYTES: usize = 64;
/// Longest metadata value, as the published contract allows.
const MAX_METADATA_VALUE_BYTES: usize = 512;
/// Longest `prompt_cache_key` the contract accepts.
const MAX_CACHE_KEY_BYTES: usize = 64;
/// Longest `safety_identifier` the contract accepts.
const MAX_SAFETY_IDENTIFIER_BYTES: usize = 128;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ResponsesRequest {
    pub model: String,
    /// A string or a list of input items.
    pub input: Option<Value>,
    pub instructions: Option<Value>,
    pub max_output_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub stream: Option<bool>,
    pub stream_options: Option<StreamOptions>,
    pub store: Option<bool>,
    pub tools: Option<Vec<ResponsesTool>>,
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    pub reasoning: Option<ReasoningRequest>,
    pub text: Option<TextRequest>,
    pub metadata: Option<Map<String, Value>>,
    pub previous_response_id: Option<String>,
    pub background: Option<bool>,
    pub include: Option<Vec<String>>,
    pub truncation: Option<String>,
    pub service_tier: Option<String>,
    pub user: Option<String>,
    pub safety_identifier: Option<String>,
    pub prompt_cache_key: Option<String>,
    pub prompt_cache_retention: Option<String>,
    pub prompt_cache_options: Option<Value>,
    pub top_logprobs: Option<usize>,
    pub max_tool_calls: Option<usize>,
    pub prompt: Option<Value>,
    pub conversation: Option<Value>,
    pub context_management: Option<Value>,
    pub moderation: Option<Value>,
    pub access_programs: Option<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StreamOptions {
    pub include_obfuscation: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ReasoningRequest {
    pub effort: Option<String>,
    pub summary: Option<String>,
    pub generate_summary: Option<String>,
    pub context: Option<String>,
    pub mode: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct TextRequest {
    pub format: Option<Value>,
    pub verbosity: Option<String>,
}

/// One declared tool. Only the `function` family has an execution path here; the remaining
/// current tool families are parsed enough to reject them explicitly.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ResponsesTool {
    #[serde(rename = "type")]
    pub kind: String,
    pub name: Option<String>,
    pub description: Option<String>,
    pub parameters: Option<Value>,
    pub strict: Option<bool>,
    pub output_schema: Option<Value>,
    pub defer_loading: Option<bool>,
    #[serde(rename = "allowed_callers")]
    pub allowed_callers: Option<Value>,
    #[serde(rename = "async")]
    pub asynchronous: Option<bool>,
}

/// The Responses-specific values a generated response echoes and prices.
#[derive(Clone)]
pub(super) struct Spec {
    /// Response id; admission sets `resp_<instance>_<request>` before the first event.
    pub(super) response_id: Option<String>,
    pub(super) store: bool,
    pub(super) background: bool,
    pub(super) previous_response_id: Option<String>,
    pub(super) instructions: Option<String>,
    /// Declared tools in Responses shape, for the response object.
    pub(super) tools: Vec<FunctionToolEcho>,
    /// The normalized `tool_choice` value for the response object.
    pub(super) tool_choice: ToolChoiceEcho,
    pub(super) parallel_tool_calls: bool,
    /// The requested reasoning effort, echoed when present.
    pub(super) reasoning_effort: Option<String>,
    pub(super) text: TextConfigEcho,
    pub(super) metadata: BTreeMap<String, String>,
    pub(super) max_output_tokens: Option<usize>,
    pub(super) user: Option<String>,
}

/// A validated request split into the internal generation and the response metadata.
pub(super) struct Prepared {
    pub(super) generation: GenerationRequest,
    pub(super) spec: Spec,
    /// Effective input items, serialized by the frontdoor for a response store.
    pub(super) request_input: Vec<u8>,
}

/// Installed Responses state support and its advertised capabilities.
#[derive(Clone, Copy, Default)]
pub(super) struct StoreOptions {
    pub(super) installed: bool,
    pub(super) capabilities: ResponseStoreCapabilities,
}

/// The prior response state needed to continue a chained request.
pub(super) struct PriorState {
    pub(super) input: Vec<OpaqueJson>,
    pub(super) output: Vec<OpaqueJson>,
    pub(super) model: String,
}

impl ResponsesRequest {
    /// Validate the request and convert it into the internal chat-shaped generation.
    ///
    /// # Errors
    /// Rejects malformed input items and any option this deployment cannot honor. Unsupported
    /// options are refused rather than ignored.
    pub(super) fn prepare(
        self,
        store: StoreOptions,
        prior: Option<PriorState>,
    ) -> StdResult<Prepared, RequestError> {
        self.reject_unimplemented(store)?;
        self.validate_hints()?;
        let instructions = instructions(self.instructions)?;
        let input = self
            .input
            .ok_or_else(|| RequestError::missing("input", "responses requires an input"))?;
        let mut input_items = normalize_input(input)?;
        if let Some(previous_id) = self.previous_response_id.as_deref() {
            let prior = prior.ok_or_else(|| {
                RequestError::new(
                    "previous_response_id",
                    format!("previous response {previous_id:?} has no retained input"),
                )
            })?;
            if prior.model != self.model {
                return Err(RequestError::new(
                    "previous_response_id",
                    "previous_response_id belongs to a different model",
                ));
            }
            let mut combined: Vec<Value> = prior.input.into_iter().map(|item| item.0).collect();
            combined.extend(prior.output.into_iter().map(|item| item.0));
            combined.extend(input_items);
            input_items = combined;
        }
        let request_input = serde_json::to_vec(&input_items)
            .map_err(|error| Error::invalid(format!("response input serialization: {error}")))?;
        let messages = input_messages(Value::Array(input_items), instructions.as_deref())?;
        let stream = self.stream.unwrap_or(false);
        if self.stream_options.is_some() && !stream {
            return Err(RequestError::new(
                "stream_options",
                "stream_options requires stream=true",
            ));
        }
        let (tools, declared) = declared_tools(self.tools)?;
        let tool_choice = tool_choice(self.tool_choice.as_ref())?;
        let reasoning_effort = self
            .reasoning
            .as_ref()
            .and_then(|reasoning| reasoning.effort.clone());
        let text = text_config(self.text.as_ref())?;
        let metadata = metadata(self.metadata)?;
        let effective_store = store.installed && self.store.unwrap_or(true);
        let spec = Spec {
            response_id: None,
            store: effective_store,
            background: self.background.unwrap_or(false),
            previous_response_id: self.previous_response_id.clone(),
            instructions,
            tool_choice: tool_choice.echo(),
            tools,
            parallel_tool_calls: self.parallel_tool_calls.unwrap_or(true),
            reasoning_effort: reasoning_effort.clone(),
            text,
            metadata,
            max_output_tokens: self.max_output_tokens,
            user: self.user.clone(),
        };
        let generation = GenerationRequest {
            model: self.model,
            messages: Some(messages),
            prompt: None,
            max_tokens: None,
            max_completion_tokens: self.max_output_tokens,
            temperature: self.temperature,
            seed: None,
            stream: Some(stream),
            n: Some(1),
            top_p: self.top_p,
            top_k: None,
            min_p: None,
            presence_penalty: None,
            repetition_penalty: None,
            enable_thinking: thinking_override(reasoning_effort.as_deref())?,
            chat_template_kwargs: None,
            tools: (!declared.is_empty()).then_some(declared),
            tool_choice: Some(tool_choice.wire()),
            parallel_tool_calls: self.parallel_tool_calls,
            stream_options: None,
            mm_processor_kwargs: None,
            prompt_cache_key: self.prompt_cache_key,
        };
        Ok(Prepared {
            generation,
            spec,
            request_input,
        })
    }

    /// Refuse current fields whose behavior this deployment does not implement.
    fn reject_unimplemented(&self, store: StoreOptions) -> StdResult<(), RequestError> {
        let store_ready = store.installed && store.capabilities.retrieve;
        if self.previous_response_id.is_some()
            && !(store_ready && store.capabilities.previous_response_id)
        {
            return Err(RequestError::unsupported(
                "previous_response_id",
                "previous_response_id needs an installed response store with chaining support",
            ));
        }
        if present(self.conversation.as_ref()) {
            return Err(RequestError::unsupported(
                "conversation",
                "conversation needs server-side response storage",
            ));
        }
        if self.background == Some(true) {
            if !(store_ready && store.capabilities.background) {
                return Err(RequestError::unsupported(
                    "background",
                    "background responses need an installed response store with background support",
                ));
            }
            if self.store == Some(false) {
                return Err(RequestError::new(
                    "background",
                    "background=true requires store=true",
                ));
            }
            if self.stream == Some(true) {
                return Err(RequestError::unsupported(
                    "background",
                    "background streaming is not supported; poll the stored response instead",
                ));
            }
        }
        if self.store == Some(true) && !store_ready {
            return Err(RequestError::unsupported(
                "store",
                "store=true needs an installed response store",
            ));
        }
        self.reject_unsupported_options()
    }

    /// Refuse optional fields whose behavior this deployment does not implement.
    fn reject_unsupported_options(&self) -> StdResult<(), RequestError> {
        if self
            .include
            .as_ref()
            .is_some_and(|include| !include.is_empty())
        {
            return Err(RequestError::unsupported(
                "include",
                "include is not supported",
            ));
        }
        match self.truncation.as_deref() {
            None | Some("disabled") => {}
            Some("auto") => {
                return Err(RequestError::unsupported(
                    "truncation",
                    "truncation=auto needs input truncation; this deployment rejects oversized input",
                ));
            }
            Some(_) => {
                return Err(RequestError::new(
                    "truncation",
                    "truncation must be auto or disabled",
                ));
            }
        }
        match self.service_tier.as_deref() {
            None | Some("auto" | "default") => {}
            Some(_) => {
                return Err(RequestError::unsupported(
                    "service_tier",
                    "only the default service tier is supported",
                ));
            }
        }
        for (field, value) in [
            ("prompt", &self.prompt),
            ("context_management", &self.context_management),
            ("moderation", &self.moderation),
            ("access_programs", &self.access_programs),
        ] {
            if present(value.as_ref()) {
                return Err(RequestError::unsupported(
                    field,
                    format!("{field} is not supported"),
                ));
            }
        }
        for (field, set) in [
            ("top_logprobs", self.top_logprobs.is_some()),
            ("max_tool_calls", self.max_tool_calls.is_some()),
        ] {
            if set {
                return Err(RequestError::unsupported(
                    field,
                    format!("{field} is not supported"),
                ));
            }
        }
        let unsupported_reasoning = self.reasoning.as_ref().is_some_and(|reasoning| {
            reasoning.summary.is_some()
                || reasoning.generate_summary.is_some()
                || reasoning.context.is_some()
                || reasoning.mode.is_some()
        });
        if unsupported_reasoning {
            return Err(RequestError::unsupported(
                "reasoning",
                "reasoning summaries and reasoning context are not supported; reasoning text is returned as a reasoning item",
            ));
        }
        if self
            .text
            .as_ref()
            .is_some_and(|text| text.verbosity.is_some())
        {
            return Err(RequestError::unsupported(
                "text.verbosity",
                "text.verbosity is not supported",
            ));
        }
        Ok(())
    }

    /// Validate advisory identifiers that do not change the generation.
    fn validate_hints(&self) -> StdResult<(), RequestError> {
        if self
            .prompt_cache_options
            .as_ref()
            .is_some_and(|options| !options.is_object() && !options.is_null())
        {
            return Err(RequestError::new(
                "prompt_cache_options",
                "prompt_cache_options must be an object",
            ));
        }
        if self
            .stream_options
            .as_ref()
            .is_some_and(|options| options.include_obfuscation == Some(true))
        {
            return Err(RequestError::unsupported(
                "stream_options.include_obfuscation",
                "stream obfuscation is not supported; set include_obfuscation to false",
            ));
        }
        if self
            .prompt_cache_key
            .as_ref()
            .is_some_and(|key| key.len() > MAX_CACHE_KEY_BYTES)
        {
            return Err(RequestError::new(
                "prompt_cache_key",
                format!("prompt_cache_key must be at most {MAX_CACHE_KEY_BYTES} bytes"),
            ));
        }
        if self
            .safety_identifier
            .as_ref()
            .is_some_and(|identifier| identifier.len() > MAX_SAFETY_IDENTIFIER_BYTES)
        {
            return Err(RequestError::new(
                "safety_identifier",
                format!("safety_identifier must be at most {MAX_SAFETY_IDENTIFIER_BYTES} bytes"),
            ));
        }
        match self.prompt_cache_retention.as_deref() {
            None | Some("in_memory" | "24h") => {}
            Some(_) => {
                return Err(RequestError::new(
                    "prompt_cache_retention",
                    "prompt_cache_retention must be in_memory or 24h",
                ));
            }
        }
        Ok(())
    }
}

/// Instructions are a system message in front of the input.
pub(super) fn instructions(value: Option<Value>) -> StdResult<Option<String>, RequestError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text)),
        Some(Value::Array(_)) => Err(RequestError::unsupported(
            "instructions",
            "instructions as a list of input items is not supported",
        )),
        Some(_) => Err(RequestError::new(
            "instructions",
            "instructions must be a string",
        )),
    }
}

#[derive(Serialize)]
struct UserInputEcho<'a> {
    role: &'static str,
    content: &'a str,
}

#[derive(Serialize)]
struct ChatTextPartEcho<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    text: &'a str,
}

#[derive(Serialize)]
struct ImageUrlEcho<'a> {
    url: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<&'a str>,
}

#[derive(Serialize)]
struct ChatImagePartEcho<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    image_url: ImageUrlEcho<'a>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct FunctionToolEcho {
    #[serde(rename = "type")]
    pub(super) kind: String,
    pub(super) name: String,
    pub(super) description: Option<String>,
    pub(super) parameters: Option<OpaqueJson>,
    pub(super) strict: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub(super) enum ToolChoiceEcho {
    Mode(String),
    Named {
        #[serde(rename = "type")]
        kind: String,
        name: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct TextFormatEcho {
    #[serde(rename = "type")]
    pub(super) kind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct TextConfigEcho {
    pub(super) format: TextFormatEcho,
}

pub(super) fn to_value<T: Serialize>(value: T) -> Result<Value> {
    serde_json::to_value(value).map_err(|error| Error::invalid(error.to_string()))
}

/// Normalize the wire input into an item list. A bare string is one user message.
fn normalize_input(input: Value) -> StdResult<Vec<Value>, RequestError> {
    match input {
        Value::String(text) => Ok(vec![to_value(UserInputEcho {
            role: "user",
            content: &text,
        })?]),
        Value::Array(items) if !items.is_empty() => Ok(items),
        Value::Array(_) => Err(RequestError::missing(
            "input",
            "input requires at least one item",
        )),
        _ => Err(RequestError::new(
            "input",
            "input must be a string or a list of input items",
        )),
    }
}

/// One complete request's messages: instructions, then the input items.
fn input_messages(
    input: Value,
    instructions: Option<&str>,
) -> StdResult<Vec<WireMessage>, RequestError> {
    let mut messages = Vec::new();
    if let Some(text) = instructions.filter(|text| !text.is_empty()) {
        messages.push(message("system", Value::String(text.to_string())));
    }
    match input {
        Value::String(text) => messages.push(message("user", Value::String(text))),
        Value::Array(items) => {
            if items.is_empty() {
                return Err(RequestError::missing(
                    "input",
                    "input requires at least one item",
                ));
            }
            for (index, item) in items.iter().enumerate() {
                push_item(item, index, &mut messages)?;
            }
        }
        _ => {
            return Err(RequestError::new(
                "input",
                "input must be a string or a list of input items",
            ));
        }
    }
    if !messages.iter().any(|message| message.role != "system") {
        return Err(RequestError::missing(
            "input",
            "input requires at least one user, assistant or tool item",
        ));
    }
    Ok(messages)
}

pub(super) fn message(role: &str, content: Value) -> WireMessage {
    WireMessage {
        role: role.to_string(),
        content: Some(content),
        tool_calls: Vec::new(),
        tool_call_id: None,
        reasoning_content: None,
    }
}

/// Dispatch one input item by its `type`. A missing type is the plain message form.
fn push_item(
    item: &Value,
    index: usize,
    messages: &mut Vec<WireMessage>,
) -> StdResult<(), RequestError> {
    let path = format!("input[{index}]");
    let object = item
        .as_object()
        .ok_or_else(|| RequestError::new(&path, format!("input item {index} must be an object")))?;
    match object.get("type") {
        None | Some(Value::Null) => push_message(object, index, messages),
        Some(Value::String(kind)) => match kind.as_str() {
            "message" => push_message(object, index, messages),
            "function_call" => push_function_call(object, index, messages),
            "function_call_output" => push_function_call_output(object, index, messages),
            "reasoning" => push_reasoning(object, index, messages),
            "item_reference" => Err(RequestError::unsupported(
                format!("{path}.type"),
                "item_reference needs server-side response storage",
            )),
            other => Err(RequestError::unsupported(
                format!("{path}.type"),
                format!("input item type {other:?} is not supported"),
            )),
        },
        Some(_) => Err(RequestError::new(
            format!("{path}.type"),
            format!("input item {index} type must be a string"),
        )),
    }
}

fn push_message(
    object: &Map<String, Value>,
    index: usize,
    messages: &mut Vec<WireMessage>,
) -> StdResult<(), RequestError> {
    let path = format!("input[{index}]");
    check_keys(
        object,
        &["type", "role", "content", "id", "status", "phase"],
        index,
        &path,
    )?;
    let role = match string_field(object, "role", index, &path)? {
        "developer" => "system",
        role @ ("system" | "user" | "assistant") => role,
        _ => {
            return Err(RequestError::new(
                format!("{path}.role"),
                format!("input item {index} role must be user, assistant, system or developer"),
            ));
        }
    };
    let content = message_content(object.get("content"), index)?;
    // Reasoning replayed just before belongs to this assistant message.
    if role == "assistant"
        && let Some(last) = messages
            .last_mut()
            .filter(|last| holds_only_reasoning(last))
    {
        last.content = Some(content);
        return Ok(());
    }
    messages.push(message(role, content));
    Ok(())
}

/// An assistant message started by a reasoning item and not yet given content or calls.
fn holds_only_reasoning(message: &WireMessage) -> bool {
    message.role == "assistant"
        && message.reasoning_content.is_some()
        && message.tool_calls.is_empty()
        && message
            .content
            .as_ref()
            .is_none_or(|content| content.as_str().is_some_and(str::is_empty))
}

/// Replay a reasoning item onto the assistant turn that follows it.
///
/// Only `reasoning_text` content is what the model generated; a summary or encrypted content is
/// not, so it is accepted and left out of the prompt.
fn push_reasoning(
    object: &Map<String, Value>,
    index: usize,
    messages: &mut Vec<WireMessage>,
) -> StdResult<(), RequestError> {
    check_reasoning(object, index)?;
    let text: String = object
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|part| part.get("type").and_then(Value::as_str) == Some("reasoning_text"))
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .collect();
    if text.is_empty() {
        return Ok(());
    }
    if let Some(last) = messages
        .last_mut()
        .filter(|last| holds_only_reasoning(last))
    {
        last.reasoning_content
            .get_or_insert_default()
            .push_str(&text);
        return Ok(());
    }
    let mut turn = message("assistant", Value::String(String::new()));
    turn.reasoning_content = Some(text);
    messages.push(turn);
    Ok(())
}

/// A message's content as chat wire content: a string, or text and media parts.
fn message_content(content: Option<&Value>, index: usize) -> StdResult<Value, RequestError> {
    match content {
        None | Some(Value::Null) => Ok(Value::String(String::new())),
        Some(Value::String(text)) => Ok(Value::String(text.clone())),
        Some(Value::Array(parts)) => content_parts(parts, index),
        Some(_) => Err(RequestError::new(
            format!("input[{index}].content"),
            format!("input item {index} content must be a string, null or a list of parts"),
        )),
    }
}

fn content_parts(parts: &[Value], item: usize) -> StdResult<Value, RequestError> {
    let mut converted = Vec::with_capacity(parts.len());
    let mut text = String::new();
    let mut has_media = false;
    for (index, part) in parts.iter().enumerate() {
        let path = format!("input[{item}].content[{index}]");
        let object = part.as_object().ok_or_else(|| {
            RequestError::new(
                &path,
                format!("input item {item} content part {index} must be an object"),
            )
        })?;
        let kind = string_field(object, "type", index, &path)?;
        match kind {
            "output_text" => {
                // A message item copied from `response.output` carries these two fields.
                check_keys(
                    object,
                    &["type", "text", "annotations", "logprobs"],
                    index,
                    &path,
                )?;
                let value = string_field(object, "text", index, &path)?;
                text.push_str(value);
                converted.push(to_value(ChatTextPartEcho {
                    kind: "text",
                    text: value,
                })?);
            }
            "input_text" | "text" => {
                check_keys(object, &["type", "text"], index, &path)?;
                let value = string_field(object, "text", index, &path)?;
                text.push_str(value);
                converted.push(to_value(ChatTextPartEcho {
                    kind: "text",
                    text: value,
                })?);
            }
            "input_image" => {
                has_media = true;
                converted.push(image_part(object, index, &path)?);
            }
            "input_file" | "input_audio" | "input_video" => {
                return Err(RequestError::unsupported(
                    format!("{path}.type"),
                    format!("input content type {kind:?} is not supported"),
                ));
            }
            other => {
                return Err(RequestError::unsupported(
                    format!("{path}.type"),
                    format!("input content type {other:?} is not supported"),
                ));
            }
        }
    }
    if has_media {
        Ok(Value::Array(converted))
    } else {
        Ok(Value::String(text))
    }
}

/// Normalize a Responses image part into the chat image part the media path accepts.
fn image_part(
    object: &Map<String, Value>,
    index: usize,
    path: &str,
) -> StdResult<Value, RequestError> {
    check_keys(
        object,
        &["type", "image_url", "detail", "file_id"],
        index,
        path,
    )?;
    if object.get("file_id").is_some_and(|value| !value.is_null()) {
        return Err(RequestError::unsupported(
            format!("{path}.file_id"),
            "input_image.file_id is not supported",
        ));
    }
    let url = match object.get("image_url") {
        Some(Value::String(url)) => url.as_str(),
        Some(Value::Object(detail)) => {
            detail.get("url").and_then(Value::as_str).ok_or_else(|| {
                RequestError::missing(
                    format!("{path}.image_url.url"),
                    "input_image.image_url requires a URL",
                )
            })?
        }
        None | Some(Value::Null) => {
            return Err(RequestError::missing(
                format!("{path}.image_url"),
                "input_image requires an image_url",
            ));
        }
        Some(_) => {
            return Err(RequestError::new(
                format!("{path}.image_url"),
                "input_image requires an image_url",
            ));
        }
    };
    let detail = match object.get("detail") {
        None | Some(Value::Null) => None,
        Some(Value::String(detail)) => Some(detail.as_str()),
        Some(_) => {
            return Err(RequestError::new(
                format!("{path}.detail"),
                "input_image.detail must be a string",
            ));
        }
    };
    let image = ImageUrlEcho { url, detail };
    Ok(to_value(ChatImagePartEcho {
        kind: "image_url",
        image_url: image,
    })?)
}

fn push_function_call(
    object: &Map<String, Value>,
    index: usize,
    messages: &mut Vec<WireMessage>,
) -> StdResult<(), RequestError> {
    let path = format!("input[{index}]");
    check_keys(
        object,
        &[
            "type",
            "id",
            "call_id",
            "name",
            "arguments",
            "status",
            "caller",
        ],
        index,
        &path,
    )?;
    if object.get("caller").is_some_and(|caller| !caller.is_null()) {
        return Err(RequestError::unsupported(
            format!("{path}.caller"),
            "function_call.caller is not supported",
        ));
    }
    let call_id = string_field(object, "call_id", index, &path)?;
    let name = string_field(object, "name", index, &path)?;
    if call_id.trim().is_empty() {
        return Err(RequestError::missing(
            format!("{path}.call_id"),
            format!("function_call item {index} requires a call_id and name"),
        ));
    }
    if name.trim().is_empty() {
        return Err(RequestError::missing(
            format!("{path}.name"),
            format!("function_call item {index} requires a call_id and name"),
        ));
    }
    let arguments = string_field(object, "arguments", index, &path)?;
    let call = WireToolCall {
        id: call_id.to_string(),
        kind: Some("function".to_string()),
        function: WireToolCallFunction {
            name: name.to_string(),
            arguments: arguments.to_string(),
        },
    };
    // Calls belong to the assistant turn that produced them. A preceding assistant message is
    // that turn, even when it carried content before the call.
    if let Some(last) = messages.last_mut().filter(|last| last.role == "assistant") {
        last.tool_calls.push(call);
    } else {
        let mut assistant = message("assistant", Value::String(String::new()));
        assistant.tool_calls.push(call);
        messages.push(assistant);
    }
    Ok(())
}

fn push_function_call_output(
    object: &Map<String, Value>,
    index: usize,
    messages: &mut Vec<WireMessage>,
) -> StdResult<(), RequestError> {
    let path = format!("input[{index}]");
    check_keys(
        object,
        &[
            "type", "id", "call_id", "output", "status", "name", "caller",
        ],
        index,
        &path,
    )?;
    if object.get("caller").is_some_and(|caller| !caller.is_null()) {
        return Err(RequestError::unsupported(
            format!("{path}.caller"),
            "function_call_output.caller is not supported",
        ));
    }
    let call_id = string_field(object, "call_id", index, &path)?;
    if call_id.trim().is_empty() {
        return Err(RequestError::missing(
            format!("{path}.call_id"),
            format!("function_call_output item {index} requires a call_id"),
        ));
    }
    let output = match object.get("output") {
        Some(Value::String(output)) => output.clone(),
        Some(Value::Array(parts)) => output_text(parts, index, &path)?,
        Some(_) => {
            return Err(RequestError::new(
                format!("{path}.output"),
                format!("function_call_output item {index} output must be a string or text parts"),
            ));
        }
        None => {
            return Err(RequestError::missing(
                format!("{path}.output"),
                format!("function_call_output item {index} requires an output"),
            ));
        }
    };
    let mut result = message("tool", Value::String(output));
    result.tool_call_id = Some(call_id.to_string());
    messages.push(result);
    Ok(())
}

pub(super) fn output_text(
    parts: &[Value],
    item: usize,
    item_path: &str,
) -> StdResult<String, RequestError> {
    let mut text = String::new();
    for (index, part) in parts.iter().enumerate() {
        let path = format!("{item_path}.output[{index}]");
        let object = part.as_object().ok_or_else(|| {
            RequestError::new(
                &path,
                format!("function_call_output item {item} output part {index} must be an object"),
            )
        })?;
        match string_field(object, "type", index, &path)? {
            "input_text" | "output_text" | "text" => {
                check_keys(object, &["type", "text"], index, &path)?;
                text.push_str(string_field(object, "text", index, &path)?);
            }
            other => {
                return Err(RequestError::unsupported(
                    format!("{path}.type"),
                    format!("function_call_output content type {other:?} is not supported"),
                ));
            }
        }
    }
    Ok(text)
}

/// A reasoning item carries no prompt content for this model family. It is accepted for a full
/// output round trip and skipped, because the package templates have no reasoning-history slot.
fn check_reasoning(object: &Map<String, Value>, index: usize) -> StdResult<(), RequestError> {
    let path = format!("input[{index}]");
    check_keys(
        object,
        &[
            "type",
            "id",
            "summary",
            "content",
            "encrypted_content",
            "status",
        ],
        index,
        &path,
    )?;
    for field in ["summary", "content"] {
        if object
            .get(field)
            .is_some_and(|value| !value.is_array() && !value.is_null())
        {
            return Err(RequestError::new(
                format!("{path}.{field}"),
                format!("reasoning item {index} {field} must be a list"),
            ));
        }
    }
    if object
        .get("encrypted_content")
        .is_some_and(|value| !value.is_string() && !value.is_null())
    {
        return Err(RequestError::new(
            format!("{path}.encrypted_content"),
            format!("reasoning item {index} encrypted_content must be a string"),
        ));
    }
    Ok(())
}

/// Convert the declared tools into the internal form and the response echo.
fn declared_tools(
    tools: Option<Vec<ResponsesTool>>,
) -> StdResult<(Vec<FunctionToolEcho>, Vec<WireTool>), RequestError> {
    let mut echo = Vec::new();
    let mut wire = Vec::new();
    for (index, tool) in tools.unwrap_or_default().into_iter().enumerate() {
        if tool.kind != "function" {
            return Err(RequestError::unsupported(
                format!("tools[{index}].type"),
                format!(
                    "tool type {:?} is not supported; only function tools are supported",
                    tool.kind
                ),
            ));
        }
        if tool
            .output_schema
            .as_ref()
            .is_some_and(|value| !value.is_null())
            || tool.defer_loading == Some(true)
            || tool
                .allowed_callers
                .as_ref()
                .is_some_and(|value| !value.is_null())
            || tool.asynchronous == Some(true)
        {
            let field = if tool
                .output_schema
                .as_ref()
                .is_some_and(|value| !value.is_null())
            {
                "output_schema"
            } else if tool.defer_loading == Some(true) {
                "defer_loading"
            } else if tool
                .allowed_callers
                .as_ref()
                .is_some_and(|value| !value.is_null())
            {
                "allowed_callers"
            } else {
                "async"
            };
            return Err(RequestError::unsupported(
                format!("tools[{index}].{field}"),
                "function tool output_schema, defer_loading, allowed_callers and async are not supported",
            ));
        }
        let name = tool.name.ok_or_else(|| {
            RequestError::missing(
                format!("tools[{index}].name"),
                format!("declared tool {index} requires a function name"),
            )
        })?;
        let strict = tool.strict;
        echo.push(FunctionToolEcho {
            kind: "function".to_string(),
            name: name.clone(),
            description: tool.description.clone(),
            parameters: tool.parameters.clone().map(OpaqueJson),
            strict: strict.unwrap_or(false),
        });
        wire.push(WireTool {
            kind: "function".to_string(),
            function: WireToolFunction {
                name,
                description: tool.description,
                parameters: tool.parameters,
                strict,
            },
        });
    }
    Ok((echo, wire))
}

/// The request's tool choice after validation.
pub(super) enum Choice {
    /// Explicitly disabled by `"none"`.
    Disabled,
    /// Omitted or `"auto"`.
    Auto,
    Required,
    Named(String),
}

impl Choice {
    fn echo(&self) -> ToolChoiceEcho {
        match self {
            Self::Named(name) => ToolChoiceEcho::Named {
                kind: "function".to_string(),
                name: name.clone(),
            },
            Self::Disabled => ToolChoiceEcho::Mode("none".to_string()),
            Self::Auto => ToolChoiceEcho::Mode("auto".to_string()),
            Self::Required => ToolChoiceEcho::Mode("required".to_string()),
        }
    }
    fn wire(&self) -> WireToolChoice {
        match self {
            Self::Disabled => WireToolChoice::Mode("none".to_string()),
            Self::Auto => WireToolChoice::Mode("auto".to_string()),
            Self::Required => WireToolChoice::Mode("required".to_string()),
            Self::Named(name) => WireToolChoice::Named {
                kind: "function".to_string(),
                function: WireToolName { name: name.clone() },
            },
        }
    }
}

/// Validate `tool_choice`. The declaration itself is checked together with the tools by the
/// shared chat policy.
pub(super) fn tool_choice(value: Option<&Value>) -> StdResult<Choice, RequestError> {
    match value {
        None | Some(Value::Null) => Ok(Choice::Auto),
        Some(Value::String(mode)) => match mode.as_str() {
            "none" => Ok(Choice::Disabled),
            "auto" => Ok(Choice::Auto),
            "required" => Ok(Choice::Required),
            _ => Err(RequestError::new("tool_choice", "unknown tool_choice mode")),
        },
        Some(Value::Object(object)) => {
            check_keys(object, &["type", "name", "allowed_tools"], 0, "tool_choice")?;
            if object
                .get("allowed_tools")
                .is_some_and(|allowed| !allowed.is_null())
            {
                return Err(RequestError::unsupported(
                    "tool_choice.allowed_tools",
                    "tool_choice.allowed_tools is not supported",
                ));
            }
            if string_field(object, "type", 0, "tool_choice")? != "function" {
                return Err(RequestError::unsupported(
                    "tool_choice.type",
                    "only a named function tool_choice is supported",
                ));
            }
            Ok(Choice::Named(
                string_field(object, "name", 0, "tool_choice")?.to_string(),
            ))
        }
        Some(_) => Err(RequestError::new(
            "tool_choice",
            "tool_choice must be a mode string or a function object",
        )),
    }
}

fn thinking_override(effort: Option<&str>) -> StdResult<Option<bool>, RequestError> {
    match effort {
        None => Ok(None),
        Some("none" | "minimal") => Ok(Some(false)),
        Some("low" | "medium" | "high" | "xhigh" | "max") => Ok(Some(true)),
        Some(_) => Err(RequestError::new(
            "reasoning.effort",
            "reasoning.effort must be none, minimal, low, medium, high, xhigh or max",
        )),
    }
}

fn text_config(value: Option<&TextRequest>) -> StdResult<TextConfigEcho, RequestError> {
    let Some(text) = value else {
        return Ok(TextConfigEcho {
            format: TextFormatEcho {
                kind: "text".to_string(),
            },
        });
    };
    let format = match text.format.as_ref() {
        None | Some(Value::Null) => TextFormatEcho {
            kind: "text".to_string(),
        },
        Some(Value::Object(object)) => {
            check_keys(
                object,
                &["type", "name", "schema", "strict", "description"],
                0,
                "text.format",
            )?;
            match string_field(object, "type", 0, "text.format")? {
                "text" => TextFormatEcho {
                    kind: "text".to_string(),
                },
                "json_object" | "json_schema" => {
                    return Err(RequestError::unsupported(
                        "text.format.type",
                        "structured text formats are not supported; only text is available",
                    ));
                }
                _ => {
                    return Err(RequestError::new(
                        "text.format.type",
                        "unknown text.format type",
                    ));
                }
            }
        }
        Some(_) => {
            return Err(RequestError::new(
                "text.format",
                "text.format must be an object",
            ));
        }
    };
    Ok(TextConfigEcho { format })
}

pub(super) fn metadata(
    value: Option<Map<String, Value>>,
) -> StdResult<BTreeMap<String, String>, RequestError> {
    let Some(metadata) = value else {
        return Ok(BTreeMap::new());
    };
    if metadata.len() > MAX_METADATA_ENTRIES {
        return Err(RequestError::new(
            "metadata",
            format!("metadata allows at most {MAX_METADATA_ENTRIES} entries"),
        ));
    }
    for (key, value) in &metadata {
        if key.len() > MAX_METADATA_KEY_BYTES {
            return Err(RequestError::new(
                format!("metadata.{key}"),
                format!("metadata keys must be at most {MAX_METADATA_KEY_BYTES} bytes"),
            ));
        }
        let value = value.as_str().ok_or_else(|| {
            RequestError::new(format!("metadata.{key}"), "metadata values must be strings")
        })?;
        if value.len() > MAX_METADATA_VALUE_BYTES {
            return Err(RequestError::new(
                format!("metadata.{key}"),
                format!("metadata values must be at most {MAX_METADATA_VALUE_BYTES} bytes"),
            ));
        }
    }
    metadata
        .into_iter()
        .map(|(key, value)| {
            let value = value.as_str().ok_or_else(|| {
                RequestError::new(format!("metadata.{key}"), "metadata values must be strings")
            })?;
            Ok((key, value.to_string()))
        })
        .collect::<StdResult<BTreeMap<_, _>, _>>()
}

fn string_field<'a>(
    object: &'a Map<String, Value>,
    field: &str,
    index: usize,
    path: &str,
) -> StdResult<&'a str, RequestError> {
    let message = || format!("input item {index} requires a string {field} field");
    match object.get(field) {
        Some(Value::String(value)) => Ok(value),
        None | Some(Value::Null) => {
            Err(RequestError::missing(format!("{path}.{field}"), message()))
        }
        Some(_) => Err(RequestError::new(format!("{path}.{field}"), message())),
    }
}

/// Whether an optional JSON field was actually supplied.
fn present(value: Option<&Value>) -> bool {
    value.is_some_and(|value| !value.is_null())
}

fn check_keys(
    object: &Map<String, Value>,
    allowed: &[&str],
    index: usize,
    path: &str,
) -> StdResult<(), RequestError> {
    if let Some(key) = object.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(RequestError::unknown(
            format!("{path}.{key}"),
            format!("input item {index} has unknown field {key:?}"),
        ));
    }
    Ok(())
}
