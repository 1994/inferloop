//! Server-sent events for the `OpenAI` chat and completion protocols.
//!
//! Both the streamed and the complete reply come from [`prepare`], so they accept the same
//! requests and resolve the same limits. Text is decoded and parsed incrementally on the CPU
//! pool: each committed token is detokenized once and fed to the parser once, and no published
//! delta is ever rewritten.
use super::error::ApiError;
use super::execution::{CompletionUsage, completion_reason, finish_reason, prepare};
use super::ids;
use super::{ApiResult, GenerationRequest, TextState};
use crate::cpu::CpuPool;
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::stream::unfold;
use infer_core::{Error, ErrorCode};
use infer_model_input::{OutputStreamParser, StreamEvent, TextStreamDecoder};
use infer_runtime::EngineOutput;
use serde::Serialize;
use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::Arc,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};
use tokio::sync::mpsc;

/// Terminal marker of an `OpenAI` event stream.
pub(super) const DONE: &str = "[DONE]";
/// Initial byte capacity for one serialized SSE JSON chunk.
const SSE_JSON_CAPACITY: usize = 256;

/// Lifecycle of one event stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Phase {
    /// The role has not been published yet.
    Start,
    Running,
    /// The terminator has been queued.
    Done,
}

/// One streamed generation in progress.
pub(super) struct Stream {
    pub(super) receiver: mpsc::Receiver<infer_core::Result<EngineOutput>>,
    pub(super) delivery: CpuPool,
    /// The decoder and parser leave this owner for the duration of a CPU job and come back.
    pub(super) decoder: Option<TextStreamDecoder>,
    pub(super) parser: Option<OutputStreamParser>,
    /// Set by prompt encoding before the first engine event; consumed once.
    pub(super) prompt_reasoning: Option<Arc<AtomicBool>>,
    /// Serialized event payloads waiting to be written.
    pub(super) queue: VecDeque<String>,
    pub(super) id: String,
    pub(super) object: &'static str,
    pub(super) model: String,
    pub(super) created: u64,
    pub(super) chat: bool,
    pub(super) include_usage: bool,
    /// Whether generated text is split into content, reasoning and calls. False publishes the
    /// decoded text unchanged, which is what the complete reply does when neither tools nor
    /// thinking mode are in play.
    pub(super) parse: bool,
    pub(super) prompt_tokens: Arc<AtomicUsize>,
    pub(super) completion_tokens: usize,
    pub(super) call_index: usize,
    pub(super) phase: Phase,
}

#[derive(Serialize)]
#[serde(untagged)]
enum UsageValue {
    Null(()),
    Present(CompletionUsage),
}

#[derive(Serialize, Default)]
struct ChatDelta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    tool_calls: &'a [ToolCallDelta<'a>],
}

#[derive(Serialize)]
struct ToolCallDelta<'a> {
    index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<&'a str>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    kind: Option<&'static str>,
    function: ToolFunctionDelta<'a>,
}

#[derive(Serialize)]
struct ToolFunctionDelta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<&'a str>,
    arguments: &'a str,
}

#[derive(Serialize)]
struct ChatChunkChoice<'a> {
    index: usize,
    delta: ChatDelta<'a>,
    finish_reason: Option<&'a str>,
    logprobs: Option<()>,
}

#[derive(Serialize)]
struct TextChunkChoice<'a> {
    index: usize,
    text: &'a str,
    finish_reason: Option<&'a str>,
    logprobs: Option<()>,
}

#[derive(Serialize)]
struct ChatChunk<'a> {
    id: &'a str,
    object: &'a str,
    created: u64,
    model: &'a str,
    choices: &'a [ChatChunkChoice<'a>],
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<UsageValue>,
}

#[derive(Serialize)]
struct TextChunk<'a> {
    id: &'a str,
    object: &'a str,
    created: u64,
    model: &'a str,
    choices: &'a [TextChunkChoice<'a>],
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<UsageValue>,
}

pub(super) fn encode<T: Serialize>(value: &T) -> String {
    let mut out = Vec::with_capacity(SSE_JSON_CAPACITY);
    if serde_json::to_writer(&mut out, value).is_err() {
        return String::new();
    }
    String::from_utf8(out).unwrap_or_default()
}

impl Stream {
    fn usage_field(&self) -> Option<UsageValue> {
        self.include_usage.then_some(UsageValue::Null(()))
    }

    fn chat_chunk(&self, delta: ChatDelta<'_>, finish_reason: Option<&str>) -> String {
        let choices = [ChatChunkChoice {
            index: 0,
            delta,
            finish_reason,
            logprobs: None,
        }];
        encode(&ChatChunk {
            id: &self.id,
            object: self.object,
            created: self.created,
            model: &self.model,
            choices: &choices,
            usage: self.usage_field(),
        })
    }

    fn text_chunk(&self, text: &str, finish_reason: Option<&str>) -> String {
        let choices = [TextChunkChoice {
            index: 0,
            text,
            finish_reason,
            logprobs: None,
        }];
        encode(&TextChunk {
            id: &self.id,
            object: self.object,
            created: self.created,
            model: &self.model,
            choices: &choices,
            usage: self.usage_field(),
        })
    }

    fn queue_chat(&mut self, delta: ChatDelta<'_>, finish_reason: Option<&str>) {
        self.queue.push_back(self.chat_chunk(delta, finish_reason));
    }

    fn queue_text(&mut self, text: &str, finish_reason: Option<&str>) {
        self.queue.push_back(self.text_chunk(text, finish_reason));
    }

    /// Publish one parser event as a delta.
    pub(super) fn publish(&mut self, event: StreamEvent) {
        match event {
            StreamEvent::Text(text) => {
                if self.chat {
                    self.queue_chat(
                        ChatDelta {
                            content: Some(&text),
                            ..Default::default()
                        },
                        None,
                    );
                } else {
                    self.queue_text(&text, None);
                }
            }
            StreamEvent::Reasoning(text) => {
                self.queue_chat(
                    ChatDelta {
                        reasoning_content: Some(&text),
                        ..Default::default()
                    },
                    None,
                );
            }
            StreamEvent::CallStart { index, name } => {
                let id = ids::tool_call();
                let calls = [ToolCallDelta {
                    index,
                    id: Some(&id),
                    kind: Some("function"),
                    function: ToolFunctionDelta {
                        name: Some(&name),
                        arguments: "",
                    },
                }];
                self.queue_chat(
                    ChatDelta {
                        tool_calls: &calls,
                        ..Default::default()
                    },
                    None,
                );
            }
            StreamEvent::CallArguments { index, arguments } => {
                let calls = [ToolCallDelta {
                    index,
                    id: None,
                    kind: None,
                    function: ToolFunctionDelta {
                        name: None,
                        arguments: &arguments,
                    },
                }];
                self.queue_chat(
                    ChatDelta {
                        tool_calls: &calls,
                        ..Default::default()
                    },
                    None,
                );
            }
            StreamEvent::CallEnd { index } => {
                self.call_index = index + 1;
            }
            StreamEvent::Call(call) => {
                // Completed-only fallback, for string-wrapped JSON argument objects.
                let id = ids::tool_call();
                let calls = [ToolCallDelta {
                    index: self.call_index,
                    id: Some(&id),
                    kind: Some("function"),
                    function: ToolFunctionDelta {
                        name: Some(&call.name),
                        arguments: &call.arguments,
                    },
                }];
                self.queue_chat(
                    ChatDelta {
                        tool_calls: &calls,
                        ..Default::default()
                    },
                    None,
                );
                self.call_index += 1;
            }
        }
    }
    /// Queue an error event and end the stream.
    pub(super) fn fail(&mut self, error: &Error) {
        self.queue.push_back(encode(
            &ApiError::from(Error::new(error.code, error.message.clone())).envelope(),
        ));
        self.queue.push_back(DONE.to_string());
        self.phase = Phase::Done;
    }
    /// Terminal chunks: the finish reason, optional usage, and the stream terminator.
    pub(super) fn finish(&mut self, reason: &str, cached_tokens: usize) {
        if self.chat {
            self.queue_chat(ChatDelta::default(), Some(reason));
        } else {
            self.queue_text("", Some(reason));
        }
        if self.include_usage {
            let prompt = self.prompt_tokens.load(Ordering::Relaxed);
            let usage = CompletionUsage::new(prompt, self.completion_tokens, cached_tokens);
            self.queue.push_back(encode(&ChatChunk {
                id: &self.id,
                object: self.object,
                created: self.created,
                model: &self.model,
                choices: &[],
                usage: Some(UsageValue::Present(usage)),
            }));
        }
        self.queue.push_back(DONE.to_string());
        self.phase = Phase::Done;
    }
    /// Publish everything produced by one engine event.
    ///
    /// # Errors
    /// Returns a decoding or parsing error for a response that cannot be published incrementally.
    pub(super) async fn advance(&mut self, event: EngineOutput) -> infer_core::Result<()> {
        if let Some(open) = self.prompt_reasoning.take() {
            let parser = self
                .parser
                .take()
                .ok_or_else(|| Error::invariant("stream parser missing"))?;
            let open = open.load(Ordering::Acquire);
            // The prompt is rendered after the stream is built, so only now is it known whether the
            // template opened a reasoning region by its own default.
            self.parse |= open && self.chat;
            self.parser = Some(parser.with_open_reasoning(open));
        }
        match event {
            EngineOutput::Token { token, .. } => {
                self.completion_tokens += 1;
                let parse = self.parse;
                let delivery = self.delivery.clone();
                let decoder = self
                    .decoder
                    .take()
                    .ok_or_else(|| Error::invariant("stream decoder missing"))?;
                let parser = self
                    .parser
                    .take()
                    .ok_or_else(|| Error::invariant("stream parser missing"))?;
                let (decoder, parser, events) = delivery
                    .run(0, move |_| {
                        let mut decoder = decoder;
                        let mut parser = parser;
                        let text = decoder.push(token)?;
                        let events = if text.is_empty() {
                            Vec::new()
                        } else if parse {
                            parser.feed(&text)?
                        } else {
                            vec![StreamEvent::Text(text.clone())]
                        };
                        Ok((decoder, parser, events))
                    })
                    .await?;
                self.decoder = Some(decoder);
                self.parser = Some(parser);

                for event in events {
                    self.publish(event);
                }
            }
            EngineOutput::AudioFrame { .. } => {}
            EngineOutput::Finished(result) => {
                let reason = finish_reason(&result.reason)?;
                let parse = self.parse;
                let delivery = self.delivery.clone();
                let decoder = self
                    .decoder
                    .take()
                    .ok_or_else(|| Error::invariant("stream decoder missing"))?;
                let parser = self
                    .parser
                    .take()
                    .ok_or_else(|| Error::invariant("stream parser missing"))?;
                let (decoder, parser, events) = delivery
                    .run(0, move |_| {
                        let mut decoder = decoder;
                        let mut parser = parser;
                        // Flush the held tail, then finish the parser so a withheld block is
                        // reported as truncated rather than published.
                        let tail = decoder.finish()?;
                        let mut events = if tail.is_empty() {
                            Vec::new()
                        } else if parse {
                            parser.feed(&tail)?
                        } else {
                            vec![StreamEvent::Text(tail.clone())]
                        };
                        if parse {
                            events.extend(parser.finish()?);
                        }
                        Ok((decoder, parser, events))
                    })
                    .await?;
                self.decoder = Some(decoder);
                self.parser = Some(parser);

                for event in events {
                    self.publish(event);
                }
                let reason = completion_reason(
                    reason,
                    self.parser
                        .as_ref()
                        .is_some_and(OutputStreamParser::truncated),
                    self.call_index > 0,
                )?;
                self.finish(reason, result.measurement.cached_tokens);
            }
        }
        Ok(())
    }
}

/// Stream one chat or completion request as server-sent events.
///
/// # Errors
/// Returns the same validation errors as the complete reply, plus `unsupported` when the package
/// cannot publish a stable incremental decode.
pub(super) async fn stream(
    state: TextState,
    headers: HeaderMap,
    request: GenerationRequest,
    chat: bool,
) -> ApiResult<Response> {
    let include_usage = request
        .stream_options
        .as_ref()
        .is_some_and(|options| options.include_usage);
    let prepared = prepare(&state, &headers, request, chat).await?;
    let prefix = if chat { "chatcmpl" } else { "cmpl" };
    let object = if chat {
        "chat.completion.chunk"
    } else {
        "text_completion"
    };
    let events = unfold(
        Stream {
            receiver: prepared.receiver,
            delivery: state.delivery.clone(),
            decoder: Some(if chat {
                state.assets.reply_stream_decoder()
            } else {
                state.assets.stream_decoder()
            }),
            parser: Some(
                OutputStreamParser::new(prepared.dialect, prepared.policy.declared().cloned())
                    .with_tools(prepared.policy.parses())
                    .with_argument_deltas(),
            ),
            prompt_reasoning: Some(prepared.reasoning_open),
            queue: VecDeque::new(),
            id: format!("{prefix}-{}", prepared.request),
            object,
            model: prepared.model_name.clone(),
            created: prepared.created,
            chat,
            include_usage,
            parse: chat
                && (prepared.policy.parses()
                    || prepared.enable_thinking
                    || prepared.dialect.keeps_special_tokens()),
            prompt_tokens: prepared.prompt_tokens,
            completion_tokens: 0,
            call_index: 0,
            phase: Phase::Start,
        },
        |mut stream| async move {
            loop {
                if let Some(data) = stream.queue.pop_front() {
                    return Some((Ok::<_, Infallible>(Event::default().data(data)), stream));
                }
                if stream.phase == Phase::Done {
                    return None;
                }
                if stream.phase == Phase::Start {
                    // The role is published before any content, as the protocol requires.
                    stream.phase = Phase::Running;
                    if stream.chat {
                        stream.queue_chat(
                            ChatDelta {
                                role: Some("assistant"),
                                ..Default::default()
                            },
                            None,
                        );
                    }
                    continue;
                }
                match stream.receiver.recv().await {
                    None => {
                        let error = Error::new(
                            ErrorCode::Backend,
                            "request stream closed before completion",
                        );
                        stream.fail(&error);
                    }
                    Some(Err(error)) => stream.fail(&error),
                    Some(Ok(event)) => {
                        if let Err(error) = stream.advance(event).await {
                            stream.fail(&error);
                        }
                    }
                }
            }
        },
    );
    Ok(Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response())
}
