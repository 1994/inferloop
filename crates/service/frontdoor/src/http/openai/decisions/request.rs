//! Wire form and validation of an `OpenAI` Decisions request.
//!
//! Validation turns the request into the text a language model reads: the shared evidence once,
//! and each question as the options it must label. Nothing here touches the tokenizer, so a
//! malformed request is rejected before any request identity or CPU credit is spent.
use super::super::error::RequestError;
use infer_core::Error;
use serde::de::{self, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::fmt;
use std::result::Result as StdResult;

/// Questions one request may ask, as the published contract allows.
const MAX_QUESTIONS: usize = 400;
/// Fewest options a choice or score question offers.
const MIN_OPTIONS: usize = 2;
/// Most choices the published contract allows; this backend's label alphabet is narrower.
const MAX_PROTOCOL_CHOICES: usize = 255;
/// Most ordered levels one score question defines.
const MAX_LEVELS: usize = 10;
/// Most bytes in a `prompt_cache_key`.
const MAX_CACHE_KEY_BYTES: usize = 64;
/// Most bytes in a `safety_identifier`.
const MAX_SAFETY_IDENTIFIER_BYTES: usize = 128;
/// Deepest container nesting one `input_json` part may use.
const MAX_JSON_DEPTH: usize = 32;
/// Most JSON values one `input_json` part may hold.
const MAX_JSON_VALUES: usize = 10_000;
/// Most compact UTF-8 bytes one `input_json` part may render to.
const MAX_JSON_BYTES: usize = 256 * 1024;
/// The only prompt cache lifetime the contract defines.
const CACHE_TTL: &str = "30m";

/// Labels a reply starts with, one per option in order. Each is checked to be a single token
/// at the start of this package's reply before a request uses it.
pub(super) const LABELS: [&str; 26] = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y", "Z",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(in super::super) struct DecisionRequest {
    pub model: String,
    pub input: Value,
    pub questions: Vec<WireQuestion>,
    /// Accepted for compatibility; reuse follows identical prefixes rather than a caller key.
    pub prompt_cache_key: Option<String>,
    pub prompt_cache_options: Option<CacheOptions>,
    /// Opaque caller metadata; it is never an identity and does not change the answers.
    pub safety_identifier: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(in super::super) struct CacheOptions {
    pub mode: Option<CacheMode>,
    pub ttl: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub(in super::super) enum CacheMode {
    Implicit,
    Explicit,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(in super::super) enum WireQuestion {
    Predicate {
        instructions: Instructions,
        name: Option<String>,
    },
    Choice {
        instructions: Instructions,
        choices: Vec<WireChoice>,
        name: Option<String>,
    },
    Score {
        instructions: Instructions,
        levels: Vec<WireLevel>,
        name: Option<String>,
    },
}

pub(in super::super) enum Instructions {
    Text(String),
    Parts(Vec<Value>),
}

impl<'de> Deserialize<'de> for Instructions {
    fn deserialize<D>(deserializer: D) -> StdResult<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct InstructionsVisitor;

        impl<'de> Visitor<'de> for InstructionsVisitor {
            type Value = Instructions;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a string or a list of content parts")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> StdResult<Self::Value, E> {
                Ok(Instructions::Text(value.to_owned()))
            }

            fn visit_string<E: de::Error>(self, value: String) -> StdResult<Self::Value, E> {
                Ok(Instructions::Text(value))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> StdResult<Self::Value, A::Error> {
                let mut parts = Vec::new();
                while let Some(part) = seq.next_element::<Value>()? {
                    parts.push(part);
                }
                Ok(Instructions::Parts(parts))
            }
        }

        deserializer.deserialize_any(InstructionsVisitor)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(in super::super) struct WireChoice {
    pub value: ChoiceValue,
    pub description: Option<String>,
}

/// A choice value keeps its JSON type: the string `"true"` and the boolean `true` differ.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(untagged)]
pub(in super::super) enum ChoiceValue {
    Bool(bool),
    Text(String),
}

impl<'de> Deserialize<'de> for ChoiceValue {
    fn deserialize<D>(deserializer: D) -> StdResult<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ChoiceValueVisitor;

        impl Visitor<'_> for ChoiceValueVisitor {
            type Value = ChoiceValue;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a boolean or a string")
            }

            fn visit_bool<E: de::Error>(self, value: bool) -> StdResult<Self::Value, E> {
                Ok(ChoiceValue::Bool(value))
            }

            fn visit_str<E: de::Error>(self, value: &str) -> StdResult<Self::Value, E> {
                Ok(ChoiceValue::Text(value.to_owned()))
            }

            fn visit_string<E: de::Error>(self, value: String) -> StdResult<Self::Value, E> {
                Ok(ChoiceValue::Text(value))
            }
        }

        deserializer.deserialize_any(ChoiceValueVisitor)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(in super::super) struct WireLevel {
    pub label: String,
    pub description: Option<String>,
}

/// What a question returns once its labels are read.
#[derive(Debug, PartialEq, Eq)]
pub(in super::super) enum Answering {
    /// The probability of the second option, `true`.
    Predicate,
    /// The value of the most probable option.
    Choice(Vec<ChoiceValue>),
    /// The expected level index, with each level's label.
    Score(Vec<String>),
}

/// One question ready to render after the shared evidence.
#[derive(Debug)]
pub(in super::super) struct ReadQuestion {
    pub name: Option<String>,
    pub answering: Answering,
    /// The question, its labeled options and the reply instruction.
    pub text: String,
    pub options: usize,
}

/// The request as a model reads it.
#[derive(Debug)]
pub(in super::super) struct ReadPlan {
    /// Developer and system messages, kept as the chat's system turn.
    pub system: Option<String>,
    /// Shared evidence every question is asked about.
    pub evidence: String,
    pub questions: Vec<ReadQuestion>,
}

impl DecisionRequest {
    /// Whether the caller asked for explicit cache boundaries only.
    ///
    /// Reuse here follows identical token prefixes automatically, so the mode is recorded rather
    /// than enforced.
    pub(in super::super) fn explicit_cache(&self) -> bool {
        self.prompt_cache_options
            .as_ref()
            .is_some_and(|options| matches!(options.mode, Some(CacheMode::Explicit)))
    }

    /// Validate the request and render what each question reads.
    ///
    /// # Errors
    /// Returns a parameter error naming the offending wire field for a malformed request or one
    /// over this backend's label limit, and an unsupported error for image inputs, which this
    /// release does not read.
    pub(in super::super) fn plan(&self) -> StdResult<ReadPlan, RequestError> {
        if self.model.is_empty() {
            return Err(RequestError::new("model", "model must not be empty"));
        }
        if self
            .prompt_cache_key
            .as_ref()
            .is_some_and(|key| key.len() > MAX_CACHE_KEY_BYTES)
        {
            return Err(RequestError::new(
                "prompt_cache_key",
                format!("prompt_cache_key exceeds {MAX_CACHE_KEY_BYTES} bytes"),
            ));
        }
        if self
            .prompt_cache_options
            .as_ref()
            .and_then(|options| options.ttl.as_deref())
            .is_some_and(|ttl| ttl != CACHE_TTL)
        {
            return Err(RequestError::new(
                "prompt_cache_options.ttl",
                format!("prompt_cache_options.ttl must be {CACHE_TTL:?}"),
            ));
        }
        if self
            .safety_identifier
            .as_ref()
            .is_some_and(|id| id.len() > MAX_SAFETY_IDENTIFIER_BYTES)
        {
            return Err(RequestError::new(
                "safety_identifier",
                format!("safety_identifier exceeds {MAX_SAFETY_IDENTIFIER_BYTES} bytes"),
            ));
        }
        if self.questions.is_empty() {
            return Err(RequestError::missing(
                "questions",
                format!("questions must contain 1 to {MAX_QUESTIONS} items"),
            ));
        }
        if self.questions.len() > MAX_QUESTIONS {
            return Err(RequestError::new(
                "questions",
                format!("questions must contain 1 to {MAX_QUESTIONS} items"),
            ));
        }
        let (system, evidence) = evidence(&self.input)?;
        let questions = self
            .questions
            .iter()
            .enumerate()
            .map(|(index, question)| read_question(index, question))
            .collect::<StdResult<Vec<_>, _>>()?;
        Ok(ReadPlan {
            system,
            evidence,
            questions,
        })
    }
}

fn read_question(index: usize, question: &WireQuestion) -> StdResult<ReadQuestion, RequestError> {
    let (name, instructions, answering, options) = match question {
        WireQuestion::Predicate { instructions, name } => (
            name,
            instructions,
            Answering::Predicate,
            vec![("false".to_owned(), None), ("true".to_owned(), None)],
        ),
        WireQuestion::Choice {
            instructions,
            choices,
            name,
        } => {
            if !(MIN_OPTIONS..=MAX_PROTOCOL_CHOICES).contains(&choices.len()) {
                return Err(RequestError::new(
                    format!("questions[{index}].choices"),
                    format!(
                        "question {index}: choices must contain {MIN_OPTIONS} to {MAX_PROTOCOL_CHOICES} items"
                    ),
                ));
            }
            let mut seen = BTreeSet::new();
            let mut options = Vec::with_capacity(choices.len());
            for (choice_index, choice) in choices.iter().enumerate() {
                if !seen.insert(&choice.value) {
                    return Err(RequestError::new(
                        format!("questions[{index}].choices[{choice_index}].value"),
                        format!("question {index}: choice values must be unique"),
                    ));
                }
                // The value is shown as JSON so a string and a boolean of the same text stay
                // distinguishable to the model as they are to the caller.
                let shown = serde_json::to_string(&choice.value)
                    .map_err(|error| Error::invalid(error.to_string()))?;
                options.push((shown, choice.description.clone()));
            }
            (
                name,
                instructions,
                Answering::Choice(choices.iter().map(|c| c.value.clone()).collect()),
                options,
            )
        }
        WireQuestion::Score {
            instructions,
            levels,
            name,
        } => {
            if !(MIN_OPTIONS..=MAX_LEVELS).contains(&levels.len()) {
                return Err(RequestError::new(
                    format!("questions[{index}].levels"),
                    format!(
                        "question {index}: levels must contain {MIN_OPTIONS} to {MAX_LEVELS} items"
                    ),
                ));
            }
            (
                name,
                instructions,
                Answering::Score(levels.iter().map(|l| l.label.clone()).collect()),
                levels
                    .iter()
                    .map(|l| (l.label.clone(), l.description.clone()))
                    .collect(),
            )
        }
    };
    if options.len() > LABELS.len() {
        let param = match question {
            WireQuestion::Predicate { .. } => format!("questions[{index}]"),
            WireQuestion::Choice { .. } => format!("questions[{index}].choices"),
            WireQuestion::Score { .. } => format!("questions[{index}].levels"),
        };
        return Err(RequestError::new(
            param,
            format!(
                "question {index}: this deployment labels at most {} options",
                LABELS.len()
            ),
        ));
    }
    let instructions = instruction_text(index, instructions)?;
    let text = question_text(&instructions, &options);
    Ok(ReadQuestion {
        name: name.clone(),
        answering,
        text,
        options: options.len(),
    })
}

/// Render the question, its lettered options and the reply instruction.
fn question_text(instructions: &str, options: &[(String, Option<String>)]) -> String {
    let mut text = String::new();
    if !instructions.is_empty() {
        text.push_str("Question: ");
        text.push_str(instructions);
        text.push('\n');
    }
    for (label, (option, description)) in LABELS.iter().zip(options) {
        text.push_str(label);
        text.push_str(": ");
        text.push_str(option);
        if let Some(description) = description.as_deref().filter(|d| !d.is_empty()) {
            text.push_str(" - ");
            text.push_str(description);
        }
        text.push('\n');
    }
    text.push_str("Answer with the letter of one option only.");
    text
}

fn instruction_text(index: usize, instructions: &Instructions) -> StdResult<String, RequestError> {
    match instructions {
        Instructions::Text(text) => Ok(text.clone()),
        Instructions::Parts(parts) => {
            if parts.is_empty() {
                return Err(RequestError::missing(
                    format!("questions[{index}].instructions"),
                    format!("question {index}: instructions parts must not be empty"),
                ));
            }
            let texts = parts
                .iter()
                .enumerate()
                .map(|(part_index, part)| {
                    let at = format!("questions[{index}].instructions[{part_index}]");
                    let object = part_object(part, &at)?;
                    match part_type(object, &at)? {
                        "input_text" => {
                            known_fields(object, &["type", "text"], &at)?;
                            string_field(object, "text", &at)
                        }
                        "input_image" => Err(image_unsupported(&at)),
                        other => Err(RequestError::new(
                            format!("{at}.type"),
                            format!("question {index}: unknown instructions part type {other:?}"),
                        )),
                    }
                })
                .collect::<StdResult<Vec<_>, _>>()?;
            Ok(texts.join("\n"))
        }
    }
}

/// One conversation entry, rendered for the transcript.
enum Entry {
    User(String),
    Assistant(String),
    Call {
        kind: &'static str,
        name: String,
        id: String,
        body: String,
    },
    Output {
        kind: &'static str,
        id: String,
        body: String,
    },
}

/// The system turn and the evidence text from `input`.
fn evidence(input: &Value) -> StdResult<(Option<String>, String), RequestError> {
    let items = match input {
        Value::String(text) => return Ok((None, text.clone())),
        Value::Array(items) => items,
        _ => {
            return Err(RequestError::new(
                "input",
                "input must be a string or an array of input items",
            ));
        }
    };
    let mut system = Vec::new();
    let mut entries = Vec::with_capacity(items.len());
    let mut calls = BTreeSet::new();
    for (index, item) in items.iter().enumerate() {
        let at = format!("input[{index}]");
        let object = item.as_object().ok_or_else(|| {
            RequestError::new(&at, format!("input item {index} must be an object"))
        })?;
        let kind = match object.get("type") {
            Some(Value::String(kind)) => kind.as_str(),
            None if object.contains_key("role") => "message",
            None => {
                return Err(RequestError::missing(
                    format!("{at}.type"),
                    format!("input item {index} requires a string type"),
                ));
            }
            Some(_) => {
                return Err(RequestError::new(
                    format!("{at}.type"),
                    format!("input item {index} requires a string type"),
                ));
            }
        };
        match kind {
            "message" => message(index, &at, object, &mut system, &mut entries)?,
            "function_call" | "custom_tool_call" => {
                entries.push(tool_call(
                    index,
                    &at,
                    object,
                    kind == "custom_tool_call",
                    &mut calls,
                )?);
            }
            "function_call_output" | "custom_tool_call_output" => {
                let custom = kind == "custom_tool_call_output";
                entries.push(tool_result(index, &at, object, custom, &calls)?);
            }
            "item_reference" => {
                return Err(RequestError::unsupported(
                    format!("{at}.type"),
                    "item references are not supported by /v1/decisions",
                ));
            }
            other => {
                return Err(RequestError::new(
                    format!("{at}.type"),
                    format!("input item {index} has unknown type {other:?}"),
                ));
            }
        }
    }
    let system = (!system.is_empty()).then(|| system.join("\n\n"));
    Ok((system, transcript(&entries)))
}

/// One tool call, whose identifier later outputs must name.
fn tool_call(
    index: usize,
    at: &str,
    object: &Map<String, Value>,
    custom: bool,
    calls: &mut BTreeSet<(bool, String)>,
) -> StdResult<Entry, RequestError> {
    let body = if custom { "input" } else { "arguments" };
    known_fields(
        object,
        &["type", "call_id", "name", body, "id", "namespace", "status"],
        at,
    )?;
    let id = string_field(object, "call_id", at)?;
    if id.is_empty() || !calls.insert((custom, id.clone())) {
        return Err(RequestError::new(
            format!("{at}.call_id"),
            format!("input item {index}: call_id must be nonempty and unique"),
        ));
    }
    Ok(Entry::Call {
        kind: if custom {
            "Custom tool call"
        } else {
            "Function call"
        },
        name: string_field(object, "name", at)?,
        id,
        body: string_field(object, body, at)?,
    })
}

/// One tool output, which must answer an earlier call of the same kind.
fn tool_result(
    index: usize,
    at: &str,
    object: &Map<String, Value>,
    custom: bool,
    calls: &BTreeSet<(bool, String)>,
) -> StdResult<Entry, RequestError> {
    known_fields(object, &["type", "call_id", "output", "id", "status"], at)?;
    let id = string_field(object, "call_id", at)?;
    if !calls.contains(&(custom, id.clone())) {
        return Err(RequestError::new(
            format!("{at}.call_id"),
            format!("input item {index}: output call_id {id:?} matches no earlier call"),
        ));
    }
    Ok(Entry::Output {
        kind: if custom {
            "Custom tool output"
        } else {
            "Function output"
        },
        id,
        body: tool_output(index, at, object.get("output"))?,
    })
}

/// Plain user evidence reads as written; any other turn needs its speaker to be legible.
fn transcript(entries: &[Entry]) -> String {
    if entries.iter().all(|entry| matches!(entry, Entry::User(_))) {
        return entries
            .iter()
            .filter_map(|entry| match entry {
                Entry::User(text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n\n");
    }
    entries
        .iter()
        .map(|entry| match entry {
            Entry::User(text) => format!("User: {text}"),
            Entry::Assistant(text) => format!("Assistant: {text}"),
            Entry::Call {
                kind,
                name,
                id,
                body,
            } => format!("{kind} {name} ({id}): {body}"),
            Entry::Output { kind, id, body } => format!("{kind} ({id}): {body}"),
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn message(
    index: usize,
    at: &str,
    object: &Map<String, Value>,
    system: &mut Vec<String>,
    entries: &mut Vec<Entry>,
) -> StdResult<(), RequestError> {
    let role = string_field(object, "role", at)?;
    let allowed: &[&str] = if role == "assistant" {
        &["type", "role", "content", "phase", "id", "status"]
    } else {
        &["type", "role", "content"]
    };
    known_fields(object, allowed, at)?;
    let content = object.get("content").ok_or_else(|| {
        RequestError::missing(
            format!("{at}.content"),
            format!("input item {index} requires content"),
        )
    })?;
    match role.as_str() {
        "user" => entries.push(Entry::User(content_text(
            index,
            at,
            content,
            ContentRole::User,
        )?)),
        // System messages are treated as developer messages, which instruct the reader.
        "developer" | "system" => {
            system.push(content_text(index, at, content, ContentRole::Developer)?);
        }
        "assistant" => entries.push(Entry::Assistant(content_text(
            index,
            at,
            content,
            ContentRole::Assistant,
        )?)),
        other => {
            return Err(RequestError::new(
                format!("{at}.role"),
                format!("input item {index} has unsupported role {other:?}"),
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ContentRole {
    User,
    Developer,
    Assistant,
}

fn content_text(
    index: usize,
    at: &str,
    content: &Value,
    role: ContentRole,
) -> StdResult<String, RequestError> {
    let parts = match content {
        Value::String(text) => return Ok(text.clone()),
        Value::Array(parts) => parts,
        _ => {
            return Err(RequestError::new(
                format!("{at}.content"),
                format!("input item {index} content must be a string or an array of parts"),
            ));
        }
    };
    let texts = parts
        .iter()
        .enumerate()
        .map(|(part_index, part)| {
            let part_at = format!("{at}.content[{part_index}]");
            let object = part_object(part, &part_at)?;
            match (role, part_type(object, &part_at)?) {
                (ContentRole::User | ContentRole::Developer, "input_text") => {
                    known_fields(
                        object,
                        &["type", "text", "prompt_cache_breakpoint"],
                        &part_at,
                    )?;
                    breakpoint(object, &part_at)?;
                    string_field(object, "text", &part_at)
                }
                (ContentRole::User, "input_json") => {
                    known_fields(object, &["type", "data"], &part_at)?;
                    json_text(index, &part_at, object.get("data"))
                }
                (ContentRole::User, "input_image") => Err(image_unsupported(&part_at)),
                (ContentRole::Assistant, "output_text") => {
                    known_fields(
                        object,
                        &["type", "text", "annotations", "logprobs"],
                        &part_at,
                    )?;
                    string_field(object, "text", &part_at)
                }
                (ContentRole::Assistant, "refusal") => {
                    known_fields(object, &["type", "refusal"], &part_at)?;
                    Ok(format!(
                        "(refused) {}",
                        string_field(object, "refusal", &part_at)?
                    ))
                }
                (_, kind) => Err(RequestError::new(
                    format!("{part_at}.type"),
                    format!(
                        "input item {index}: content part {kind:?} is not accepted for this role"
                    ),
                )),
            }
        })
        .collect::<StdResult<Vec<_>, _>>()?;
    Ok(texts.join("\n"))
}

fn tool_output(index: usize, at: &str, output: Option<&Value>) -> StdResult<String, RequestError> {
    let param = || format!("{at}.output");
    let message = || format!("input item {index} output must be a string or an array of parts");
    match output {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => Ok(parts
            .iter()
            .enumerate()
            .map(|(part_index, part)| {
                let part_at = format!("{at}.output[{part_index}]");
                let object = part_object(part, &part_at)?;
                match part_type(object, &part_at)? {
                    "input_text" => {
                        known_fields(
                            object,
                            &["type", "text", "prompt_cache_breakpoint"],
                            &part_at,
                        )?;
                        breakpoint(object, &part_at)?;
                        string_field(object, "text", &part_at)
                    }
                    "input_image" => Err(image_unsupported(&part_at)),
                    other => Err(RequestError::new(
                        format!("{part_at}.type"),
                        format!("input item {index}: tool output part {other:?} is not accepted"),
                    )),
                }
            })
            .collect::<StdResult<Vec<_>, _>>()?
            .join("\n")),
        Some(_) => Err(RequestError::new(param(), message())),
        None => Err(RequestError::missing(param(), message())),
    }
}

/// Render `input_json` data as compact text, within the contract's size bounds.
fn json_text(index: usize, at: &str, data: Option<&Value>) -> StdResult<String, RequestError> {
    let param = || format!("{at}.data");
    let data = data.ok_or_else(|| {
        RequestError::missing(
            param(),
            format!("input item {index}: input_json requires data"),
        )
    })?;
    let objects = match data {
        Value::Object(_) => true,
        Value::Array(items) => items.iter().all(Value::is_object),
        _ => false,
    };
    if !objects {
        return Err(RequestError::new(
            param(),
            format!("input item {index}: input_json data must be an object or an array of objects"),
        ));
    }
    let mut values = 0usize;
    if !json_within(data, 1, &mut values) {
        return Err(RequestError::new(
            param(),
            format!(
                "input item {index}: input_json exceeds {MAX_JSON_DEPTH} levels or {MAX_JSON_VALUES} values"
            ),
        ));
    }
    let text = serde_json::to_string(data).map_err(|error| Error::invalid(error.to_string()))?;
    if text.len() > MAX_JSON_BYTES {
        return Err(RequestError::new(
            param(),
            format!("input item {index}: input_json exceeds {MAX_JSON_BYTES} bytes"),
        ));
    }
    Ok(text)
}

/// Whether `value` stays within the depth and value-count bounds, counting as it walks.
fn json_within(value: &Value, depth: usize, values: &mut usize) -> bool {
    *values += 1;
    if *values > MAX_JSON_VALUES {
        return false;
    }
    match value {
        Value::Array(items) => {
            depth <= MAX_JSON_DEPTH && items.iter().all(|v| json_within(v, depth + 1, values))
        }
        Value::Object(fields) => {
            depth <= MAX_JSON_DEPTH && fields.values().all(|v| json_within(v, depth + 1, values))
        }
        _ => true,
    }
}

/// A breakpoint is accepted where the contract allows one; it marks no boundary here.
fn breakpoint(object: &Map<String, Value>, at: &str) -> StdResult<(), RequestError> {
    match object.get("prompt_cache_breakpoint") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Object(fields))
            if fields.len() == 1 && fields.get("mode") == Some(&Value::from("explicit")) =>
        {
            Ok(())
        }
        Some(_) => Err(RequestError::new(
            format!("{at}.prompt_cache_breakpoint"),
            "prompt_cache_breakpoint must be {\"mode\":\"explicit\"}",
        )),
    }
}

fn part_object<'a>(part: &'a Value, at: &str) -> StdResult<&'a Map<String, Value>, RequestError> {
    part.as_object()
        .ok_or_else(|| RequestError::new(at, "content parts must be objects"))
}

fn part_type<'a>(object: &'a Map<String, Value>, at: &str) -> StdResult<&'a str, RequestError> {
    object.get("type").and_then(Value::as_str).ok_or_else(|| {
        RequestError::new(format!("{at}.type"), "content parts require a string type")
    })
}

fn string_field(
    object: &Map<String, Value>,
    field: &str,
    at: &str,
) -> StdResult<String, RequestError> {
    object
        .get(field)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            RequestError::new(format!("{at}.{field}"), format!("{field} must be a string"))
        })
}

fn known_fields(
    object: &Map<String, Value>,
    allowed: &[&str],
    at: &str,
) -> StdResult<(), RequestError> {
    object
        .keys()
        .find(|key| !allowed.contains(&key.as_str()))
        .map_or(Ok(()), |key| {
            Err(RequestError::unknown(
                format!("{at}.{key}"),
                format!("unknown field {key:?}"),
            ))
        })
}

fn image_unsupported(at: &str) -> RequestError {
    RequestError::unsupported(
        format!("{at}.type"),
        "image inputs are not supported by /v1/decisions in this release",
    )
}
