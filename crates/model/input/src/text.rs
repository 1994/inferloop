use crate::constants::MIB;
use crate::constraint::GrammarCache;
use crate::tool::{
    MAX_TOOL_CALLS, REASONING_CLOSE, REASONING_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN, ToolCall,
    ToolDialect,
};
use infer_core::digest::lower_hex;
use infer_core::{Error, ErrorCode, Result};
use minijinja::value::Serde;
use minijinja::{Environment, UndefinedBehavior};
use minijinja_contrib::pycompat::unknown_method_callback;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::mem::take;
use std::result::Result as StdResult;
use std::sync::{Arc, Mutex, OnceLock};
use tokenizers::Tokenizer;

/// Raw tokenizer, template, and generation metadata read from a package container.
pub struct RawTextAssets<'a> {
    pub tokenizer_json: &'a [u8],
    pub tokenizer_config: Option<&'a [u8]>,
    pub chat_template_jinja: Option<&'a [u8]>,
    pub chat_template: Option<String>,
    pub generation: crate::GenerationDefaults,
    pub max_tokens: usize,
}

/// Maximum accepted chat or input text size.
const TEXT_MAX_BYTES: usize = 2 * MIB;
/// Maximum chat messages accepted by the template renderer.
const MAX_CHAT_MESSAGES: usize = 256;
/// Template evaluation fuel bounding render work per chat request.
const TEMPLATE_FUEL: u64 = 100_000;
/// What a request can say about thinking: nothing, off, or on.
const THINKING_MODES: usize = 3;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessage {
    pub role: String,
    /// Message text. `null` is accepted and stored as empty so an assistant message that only
    /// calls a tool keeps its nullable content contract.
    #[serde(default, deserialize_with = "nullable_text")]
    pub content: String,
    /// Assistant calls, kept so a full tool round can be replayed into the template.
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    /// Identifier associating a `tool` result with the assistant call it answers.
    #[serde(default)]
    pub tool_call_id: Option<String>,
    /// The reasoning an assistant message was generated with. Templates that keep reasoning in
    /// history (both shipped Qwen templates do, for the current turn or all of it) render it, so
    /// the model keeps its own chain of thought between tool steps and the prompt matches what
    /// it generated, which the prefix cache needs.
    #[serde(default)]
    pub reasoning: Option<String>,
}
impl ChatMessage {
    /// A message carrying text only, which is the common case for callers that do not use tools.
    #[must_use]
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning: None,
        }
    }
}
/// Deserialize a text field that may be `null`.
fn nullable_text<'de, D>(deserializer: D) -> StdResult<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Serialize)]
struct TemplateToolFunction<'a> {
    name: &'a str,
    arguments: serde_json::Value,
}

#[derive(Serialize)]
struct TemplateToolCall<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    function: TemplateToolFunction<'a>,
}

#[derive(Serialize)]
struct TemplateMessage<'a> {
    role: &'a str,
    content: &'a str,
    tool_calls: Vec<TemplateToolCall<'a>>,
    tool_call_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
}

#[derive(Serialize)]
struct TemplateContext<'a> {
    #[serde(flatten)]
    special: &'a BTreeMap<String, serde_json::Value>,
    messages: Vec<TemplateMessage<'a>>,
    add_generation_prompt: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    enable_thinking: Option<bool>,
    tools: Option<&'a serde_json::Value>,
}

/// Build the borrowed template view of the message history without copying message text.
///
/// The wire protocol carries tool arguments as a JSON string, but both shipped templates require
/// an object: they iterate its entries to render `<parameter=>` blocks. Decoding here keeps the
/// prompt format and the parser dialect in agreement without changing the published contract.
fn template_messages(messages: &[ChatMessage]) -> Result<Vec<TemplateMessage<'_>>> {
    let mut out = Vec::with_capacity(messages.len());
    for message in messages {
        let mut tool_calls = Vec::with_capacity(message.tool_calls.len());
        for call in &message.tool_calls {
            tool_calls.push(TemplateToolCall {
                id: call.id.as_str(),
                kind: "function",
                function: TemplateToolFunction {
                    name: call.name.as_str(),
                    arguments: call.argument_object()?,
                },
            });
        }
        out.push(TemplateMessage {
            role: message.role.as_str(),
            content: message.content.as_str(),
            tool_calls,
            tool_call_id: message.tool_call_id.as_deref(),
            // Absent rather than null: templates test `reasoning_content is string` and otherwise
            // recover reasoning from the content, which is what they do without history.
            reasoning_content: message.reasoning.as_deref(),
        });
    }
    Ok(out)
}

/// Pre-compile a package's Jinja chat template once at load time.
fn compile_chat_template(template: &str) -> StdResult<Environment<'static>, String> {
    let mut env = Environment::new();
    // Published templates are written against Jinja's default, where an omitted variable such as
    // `enable_thinking` is false, compares unequal to everything, and prints as nothing.
    env.set_undefined_behavior(UndefinedBehavior::Lenient);
    env.set_fuel(Some(TEMPLATE_FUEL));
    env.set_unknown_method_callback(unknown_method_callback);
    env.add_function(
        "raise_exception",
        |message: String| -> StdResult<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                message,
            ))
        },
    );
    env.add_filter("tojson", tojson::tojson);
    env.add_template_owned("chat", generation_blocks(template))
        .map_err(|e| e.to_string())?;
    Ok(env)
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ChatOptions {
    pub add_generation_prompt: bool,
    /// Mode the template sees; `None` leaves the variable undefined, so its own default applies.
    pub enable_thinking: Option<bool>,
    pub tools: Option<serde_json::Value>,
}
impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: None,
            tools: None,
        }
    }
}
pub struct TextAssets {
    pub(super) constraint_cache: Mutex<GrammarCache>,
    pub(super) tokenizer: Arc<Tokenizer>,
    template: Option<StdResult<Environment<'static>, String>>,
    special: BTreeMap<String, serde_json::Value>,
    pub fingerprint: String,
    max_tokens: usize,
    pub generation: crate::GenerationDefaults,
    /// Tool-call dialect this package's template asks the model to emit.
    tool_dialect: ToolDialect,
    /// Whether the template lets a request switch reasoning, so its default may be to reason.
    template_switches_reasoning: bool,
    /// Whether the tokenizer's decoder can be applied to a token sub-list independently.
    streaming_decode: bool,
    tool_supported: bool,
    /// [`Self::generation_prompt_tokens`] per thinking mode: unset, off, on.
    generation_prompt: [OnceLock<usize>; THINKING_MODES],
}
impl TextAssets {
    /// Resolve chat generation settings, including the tokenizer's end-of-message token.
    /// Explicit EOS overrides replace the defaults, including the tokenizer token.
    ///
    /// # Errors
    /// Returns an error if sampling settings are invalid or the declared tokenizer EOS is
    /// malformed or absent from the tokenizer vocabulary.
    pub fn resolve_chat_generation(
        &self,
        overrides: &crate::SamplingOverrides,
    ) -> Result<crate::ResolvedGeneration> {
        let mut resolved = self.generation.resolve(overrides)?;
        if overrides.eos_token.is_some() || overrides.eos_tokens.is_some() {
            return Ok(resolved);
        }
        let Some(value) = self
            .special
            .get("eos_token")
            .filter(|value| !value.is_null())
        else {
            return Ok(resolved);
        };
        let token = value
            .as_str()
            .ok_or_else(|| Error::invalid("invalid tokenizer EOS token"))?;
        let id = self
            .tokenizer
            .token_to_id(token)
            .ok_or_else(|| Error::invalid("tokenizer EOS token is absent from vocabulary"))?;
        if !resolved.sampling.is_eos(id) {
            resolved.sampling.eos_tokens.push(id);
            let source = resolved
                .sources
                .get("eos_tokens")
                .map_or("runtime fallback", String::as_str);
            resolved.sources.insert(
                "eos_tokens".into(),
                format!("{source} and tokenizer_config.json"),
            );
        }
        Ok(resolved)
    }

    /// Build text assets from already-read tokenizer, template, and generation metadata.
    /// # Errors
    /// Returns an invalid-input error for empty budgets or malformed tokenizer/config payloads.
    pub fn from_raw(raw: RawTextAssets<'_>) -> Result<Self> {
        if raw.max_tokens == 0 {
            return Err(Error::invalid("empty text token budget"));
        }
        let mut hash = Sha256::new();
        let mut special = BTreeMap::new();
        hash.update(raw.tokenizer_json);
        let mut tokenizer = load_tokenizer(raw.tokenizer_json)?;
        tokenizer
            .with_truncation(None)
            .map_err(|e| Error::invalid(e.to_string()))?;
        tokenizer.with_padding(None);
        if let Some(config_bytes) = raw.tokenizer_config {
            hash.update(config_bytes);
            let value: serde_json::Value =
                serde_json::from_slice(config_bytes).map_err(|e| Error::invalid(e.to_string()))?;
            for key in ["bos_token", "eos_token", "pad_token", "unk_token"] {
                if let Some(v) = value.get(key) {
                    special.insert(key.into(), v.get("content").unwrap_or(v).clone());
                }
            }
        }
        if let Some(bytes) = raw.chat_template_jinja {
            hash.update(bytes);
        }
        let tool_supported = raw
            .chat_template
            .as_deref()
            .is_some_and(|template| ToolDialect::from_template(template).is_some());
        let tool_dialect = raw
            .chat_template
            .as_deref()
            .map_or(ToolDialect::JsonBlock, ToolDialect::detect);
        let template_switches_reasoning = raw
            .chat_template
            .as_deref()
            .is_some_and(|template| template.contains("enable_thinking"));
        let template = raw.chat_template.as_deref().map(compile_chat_template);
        // Word-piece style decoders insert a separator between consecutive tokens, so decoding
        // pieces independently loses it. Only byte-level concatenation is decomposable.
        let streaming_decode = byte_level_decoder(raw.tokenizer_json);
        Ok(Self {
            constraint_cache: Mutex::new(GrammarCache::default()),
            generation: raw.generation,
            tokenizer: Arc::new(tokenizer),
            template,
            special,
            fingerprint: lower_hex(&hash.finalize()),
            max_tokens: raw.max_tokens,
            tool_dialect,
            template_switches_reasoning,
            streaming_decode,
            tool_supported,
            generation_prompt: Default::default(),
        })
    }
    /// Whether the package declares a recognized tool-call envelope.
    #[must_use]
    pub const fn supports_tool_calls(&self) -> bool {
        self.tool_supported
    }
    /// Whether a reply may carry reasoning: as chosen, or when nobody chose, whether the template
    /// has a mode that could turn it on.
    #[must_use]
    pub const fn may_reason(&self, chosen: Option<bool>) -> bool {
        match chosen {
            Some(enabled) => enabled,
            None => self.template_switches_reasoning,
        }
    }
    /// Tool-call dialect bound to this package's template.
    #[must_use]
    pub const fn tool_dialect(&self) -> ToolDialect {
        self.tool_dialect
    }
    /// Whether this package can publish a stable incremental decode.
    ///
    /// False for a tokenizer whose decoder inserts separators between tokens: pieces decoded
    /// separately would not match the one-shot decode, so the service refuses to stream rather
    /// than publish text it would have to rewrite.
    #[must_use]
    pub const fn supports_streaming_decode(&self) -> bool {
        self.streaming_decode
    }
    /// Create an incremental decoder for one streamed response.
    #[must_use]
    pub fn stream_decoder(&self) -> TextStreamDecoder {
        TextStreamDecoder {
            tokenizer: Arc::clone(&self.tokenizer),
            pending: Vec::new(),
            skip_special: true,
        }
    }
    /// Create an incremental decoder for one streamed chat reply: it keeps special tokens when
    /// the reply dialect carries its structure in them, for the reply parser to remove.
    #[must_use]
    pub fn reply_stream_decoder(&self) -> TextStreamDecoder {
        TextStreamDecoder {
            skip_special: !self.tool_dialect.keeps_special_tokens(),
            ..self.stream_decoder()
        }
    }
    /// Decode one complete chat reply for the reply parser; see [`Self::reply_stream_decoder`].
    ///
    /// # Errors
    /// Returns an invalid-input error if the token count exceeds the limit or decoding fails.
    pub fn decode_reply(&self, tokens: &[u32]) -> Result<String> {
        self.decode(tokens, !self.tool_dialect.keeps_special_tokens())
    }
    /// # Errors
    /// Returns an invalid-input or capacity error if tokenization fails or the token limit is exceeded.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        if text.len() > TEXT_MAX_BYTES {
            return Err(Error::new(ErrorCode::Capacity, "text input exceeds 2 MiB"));
        }
        let encoded = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(|e| Error::invalid(e.to_string()))?;
        let tokens = encoded.get_ids().to_vec();
        if tokens.is_empty() || tokens.len() > self.max_tokens {
            return Err(Error::new(
                ErrorCode::Capacity,
                "text token count exceeds context budget",
            ));
        }
        Ok(tokens)
    }
    /// # Errors
    /// Returns an invalid-input error if token IDs cannot be decoded.
    pub fn decode(&self, tokens: &[u32], skip_special: bool) -> Result<String> {
        if tokens.len() > self.max_tokens {
            return Err(Error::new(
                ErrorCode::Capacity,
                "decode exceeds token budget",
            ));
        }
        self.tokenizer
            .decode(tokens, skip_special)
            .map_err(|e| Error::invalid(e.to_string()))
    }
    /// # Errors
    /// Returns an invalid-input or unsupported error for invalid messages, template errors, or exhausted template fuel.
    pub fn render_chat(&self, messages: &[ChatMessage], options: &ChatOptions) -> Result<String> {
        let env = match self.template.as_ref() {
            Some(Ok(env)) => env,
            Some(Err(message)) => return Err(Error::invalid(message.clone())),
            None => return Err(Error::unsupported("package has no chat template")),
        };
        let bytes = messages
            .iter()
            .try_fold(0usize, |sum, m| {
                let calls = m.tool_calls.iter().try_fold(0usize, |calls, call| {
                    calls
                        .checked_add(call.id.len())
                        .and_then(|n| n.checked_add(call.name.len()))
                        .and_then(|n| n.checked_add(call.arguments.len()))
                })?;
                sum.checked_add(m.content.len())
                    .and_then(|n| n.checked_add(calls))
                    .and_then(|n| n.checked_add(m.tool_call_id.as_ref().map_or(0, String::len)))
                    .and_then(|n| n.checked_add(m.reasoning.as_ref().map_or(0, String::len)))
            })
            .ok_or_else(|| Error::invalid("chat length overflow"))?;
        if messages.is_empty()
            || messages.len() > MAX_CHAT_MESSAGES
            || bytes > TEXT_MAX_BYTES
            || messages.iter().any(|m| {
                !["system", "user", "assistant", "tool"].contains(&m.role.as_str())
                    // Calls belong to the assistant turn that produced them, and only a `tool`
                    // result carries the identifier it answers.
                    || (!m.tool_calls.is_empty() && m.role != "assistant")
                    || (m.tool_call_id.is_some() && m.role != "tool")
                    || (m.reasoning.is_some() && m.role != "assistant")
                    || m.tool_calls.len() > MAX_TOOL_CALLS
            })
        {
            return Err(Error::invalid("invalid/budget-exceeding chat messages"));
        }
        let context = TemplateContext {
            special: &self.special,
            messages: template_messages(messages)?,
            add_generation_prompt: options.add_generation_prompt,
            enable_thinking: options.enable_thinking,
            tools: options.tools.as_ref(),
        };
        let rendered = env
            .get_template("chat")
            .map_err(|e| Error::invalid(e.to_string()))?
            .render(Serde(&context))
            .map_err(|e| Error::invalid(e.to_string()))?;
        if rendered.len() > TEXT_MAX_BYTES {
            return Err(Error::new(
                ErrorCode::Capacity,
                "rendered chat exceeds budget",
            ));
        }
        Ok(rendered)
    }
    /// Tokens the template appends after the last message to open the reply, such as the role
    /// header and an empty reasoning block. The next turn of the conversation renders the reply in
    /// their place, so only the prompt before them is sure to come back.
    ///
    /// Zero when the template adds none, or not simply at the end.
    #[must_use]
    pub fn generation_prompt_tokens(&self, enable_thinking: Option<bool>) -> usize {
        let mode = enable_thinking.map_or(0, |on| 1 + usize::from(on));
        *self.generation_prompt[mode].get_or_init(|| {
            let message = [ChatMessage {
                role: "user".into(),
                content: "a".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning: None,
            }];
            let render = |add_generation_prompt| {
                self.render_chat(
                    &message,
                    &ChatOptions {
                        add_generation_prompt,
                        enable_thinking,
                        tools: None,
                    },
                )
            };
            let (Ok(open), Ok(closed)) = (render(true), render(false)) else {
                return 0;
            };
            if !open.starts_with(&closed) {
                return 0;
            }
            let (Ok(open), Ok(closed)) = (self.encode(&open, false), self.encode(&closed, false))
            else {
                return 0;
            };
            // The last token of the message may have merged with the first of the opening.
            let kept = open.iter().zip(&closed).take_while(|(a, b)| a == b);
            open.len() - kept.count()
        })
    }
    /// # Errors
    /// Returns a template, tokenization, or capacity error if chat rendering or encoding fails.
    pub fn encode_chat(&self, messages: &[ChatMessage], options: &ChatOptions) -> Result<Vec<u32>> {
        self.encode(&self.render_chat(messages, options)?, false)
    }
}

/// Whether the tokenizer's decoder is a pure byte-level concatenation.
fn byte_level_decoder(bytes: &[u8]) -> bool {
    #[derive(serde::Deserialize)]
    struct Probe {
        #[serde(default)]
        decoder: Option<Kind>,
    }
    #[derive(serde::Deserialize)]
    struct Kind {
        #[serde(rename = "type")]
        kind: String,
    }
    serde_json::from_slice::<Probe>(bytes)
        .ok()
        .and_then(|probe| probe.decoder)
        .is_some_and(|decoder| decoder.kind == "ByteLevel")
}

/// Tags that structure a reply: the parser splits it at them, and tool grammars spell them out.
const REPLY_TAGS: [&str; 4] = [
    REASONING_OPEN,
    REASONING_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_CALL_CLOSE,
];

/// Load a tokenizer whose [`REPLY_TAGS`] are ordinary added tokens.
///
/// Packages disagree on whether these tags are special. Decoding drops special tokens, which would
/// join the reasoning to the answer and hide every tool call, so they lose the flag here. Encoding
/// matches an added token the same way with or without it.
fn load_tokenizer(json: &[u8]) -> Result<Tokenizer> {
    let load = |json: &[u8]| Tokenizer::from_bytes(json).map_err(|e| Error::invalid(e.to_string()));
    let tokenizer = load(json)?;
    let hidden = |content: &str, special: bool| special && REPLY_TAGS.contains(&content);
    if !tokenizer
        .get_added_tokens_decoder()
        .values()
        .any(|token| hidden(&token.content, token.special))
    {
        return Ok(tokenizer);
    }
    let mut value: serde_json::Value =
        serde_json::from_slice(json).map_err(|e| Error::invalid(e.to_string()))?;
    let added = value
        .get_mut("added_tokens")
        .and_then(serde_json::Value::as_array_mut)
        .ok_or_else(|| Error::invalid("tokenizer added tokens"))?;
    for token in added {
        let content = token.get("content").and_then(serde_json::Value::as_str);
        if content.is_some_and(|content| hidden(content, true)) {
            token["special"] = serde_json::Value::Bool(false);
        }
    }
    load(&serde_json::to_vec(&value).map_err(|e| Error::invalid(e.to_string()))?)
}

/// Incremental detokenizer over committed tokens.
///
/// A response is published token by token, and a token boundary can fall inside a UTF-8
/// sequence. The decoder therefore holds the tail of an incomplete sequence until more tokens
/// arrive, which keeps every published prefix stable: nothing already sent is ever rewritten.
/// The decode cost is bounded by the bytes of one character rather than by the whole response.
pub struct TextStreamDecoder {
    pub(super) tokenizer: Arc<Tokenizer>,
    /// Tokens whose decoded text is not yet known to be complete.
    pending: Vec<u32>,
    skip_special: bool,
}

/// Tokens retained before an unfinished character is published anyway.
///
/// Four bytes are enough for any UTF-8 sequence; the bound stops a tokenizer that legitimately
/// emits a replacement character from stalling the stream.
const MAX_PENDING_TOKENS: usize = 8;

impl TextStreamDecoder {
    /// Feed one committed token, returning the text that is stable now.
    ///
    /// # Errors
    /// Returns an invalid-input error if the token cannot be decoded.
    pub fn push(&mut self, token: u32) -> Result<String> {
        self.pending.push(token);
        let text = self.decode(&self.pending)?;
        // A trailing replacement character means the sequence is still incomplete.
        if text.ends_with('\u{FFFD}') && self.pending.len() < MAX_PENDING_TOKENS {
            return Ok(String::new());
        }
        self.pending.clear();
        Ok(text)
    }
    /// Flush the last tokens at end of stream.
    ///
    /// # Errors
    /// Returns an invalid-input error if the remaining tokens cannot be decoded.
    pub fn finish(&mut self) -> Result<String> {
        if self.pending.is_empty() {
            return Ok(String::new());
        }
        let pending = take(&mut self.pending);
        self.decode(&pending)
    }
    fn decode(&self, tokens: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(tokens, self.skip_special)
            .map_err(|e| Error::invalid(e.to_string()))
    }
}

/// Transformers' `{% generation %}...{% endgeneration %}` marks the assistant's tokens for a
/// training mask and renders its body unchanged; as an always-taken `if` block it does the same
/// here. Each tag keeps its whitespace control.
fn generation_blocks(template: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find("{%") {
        let Some(length) = rest[start..].find("%}") else {
            break;
        };
        let tag = &rest[start..start + length + 2];
        let inner =
            tag[2..tag.len() - 2].trim_matches(|c: char| c == '-' || c == '+' || c.is_whitespace());
        out.push_str(&rest[..start]);
        match inner {
            "generation" => out.push_str(&tag.replacen("generation", "if true", 1)),
            "endgeneration" => out.push_str(&tag.replacen("endgeneration", "endif", 1)),
            _ => out.push_str(tag),
        }
        rest = &rest[start + length + 2..];
    }
    out.push_str(rest);
    out
}

mod tojson;

#[cfg(test)]
mod tests;
