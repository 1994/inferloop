//! Inkling 2's message envelope: a response is a run of messages, each a role marker (and an
//! optional name), a content marker and a body closed by `<|end_message|>`, ended by
//! `<|content_model_end_sampling|>`. Thinking bodies are reasoning, text bodies are text, and a
//! tool body is one `{"name": ..., "args": {...}}` call.
use super::types::{MAX_TOOL_ARGUMENT_BYTES, MAX_TOOL_CALLS, ParsedToolCall, StreamEvent};
use infer_core::{Error, Result};
use serde::Deserialize;
use std::mem::take;

/// Opens every content marker; its kind follows up to `|>`.
const CONTENT: &str = "<|content_";
/// Closes one message body.
const END_MESSAGE: &str = "<|end_message|>";
/// The content kind that ends the response (`<|content_model_end_sampling|>`).
const END_SAMPLING: &str = "model_end_sampling";
/// Closes a marker's name.
const MARKER_CLOSE: &str = "|>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Thinking,
    Text,
    Tool,
    /// A content kind with no API field (an image placeholder): dropped.
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Between messages: a role marker and name, up to the next content marker.
    Header,
    Body(Kind),
    Done,
}

#[derive(Deserialize)]
struct Invocation {
    name: String,
    #[serde(default)]
    args: serde_json::Value,
}

/// Incremental parser of one response in the message envelope.
#[derive(Debug, Clone)]
pub struct MessageParser {
    state: State,
    buffer: String,
    calls: usize,
    truncated: bool,
}

impl MessageParser {
    pub const fn new() -> Self {
        Self {
            state: State::Header,
            buffer: String::new(),
            calls: 0,
            truncated: false,
        }
    }

    pub const fn truncated(&self) -> bool {
        self.truncated
    }

    /// Consume newly decoded text.
    /// # Errors
    /// Rejects a tool body that is not one JSON invocation, or more calls or argument bytes than
    /// the limits allow.
    pub fn feed(&mut self, chunk: &str) -> Result<Vec<StreamEvent>> {
        self.buffer.push_str(chunk);
        self.drain(false)
    }

    /// Flush the end of the response.
    /// # Errors
    /// See [`Self::feed`].
    pub fn finish(&mut self) -> Result<Vec<StreamEvent>> {
        self.drain(true)
    }

    fn drain(&mut self, last: bool) -> Result<Vec<StreamEvent>> {
        let mut events = Vec::new();
        loop {
            match self.state {
                State::Done => {
                    self.buffer.clear();
                    return Ok(events);
                }
                State::Header => {
                    let Some(start) = self.buffer.find(CONTENT) else {
                        return Ok(events);
                    };
                    let name_start = start + CONTENT.len();
                    let Some(close) = self.buffer[name_start..].find(MARKER_CLOSE) else {
                        return Ok(events);
                    };
                    let name_end = name_start + close;
                    self.state = match &self.buffer[name_start..name_end] {
                        END_SAMPLING => State::Done,
                        "thinking" => State::Body(Kind::Thinking),
                        "text" => State::Body(Kind::Text),
                        "invoke_tool_json" => State::Body(Kind::Tool),
                        _ => State::Body(Kind::Other),
                    };
                    self.buffer.drain(..name_end + MARKER_CLOSE.len());
                }
                State::Body(kind) => {
                    if let Some(end) = self.buffer.find(END_MESSAGE) {
                        let body: String = self.buffer.drain(..end).collect();
                        self.buffer.drain(..END_MESSAGE.len());
                        self.publish(kind, body, &mut events)?;
                        self.state = State::Header;
                        continue;
                    }
                    if last {
                        let body = take(&mut self.buffer);
                        if kind == Kind::Tool {
                            // An unclosed call is withheld, as the other dialects do.
                            self.truncated = true;
                        } else {
                            self.publish(kind, body, &mut events)?;
                        }
                        return Ok(events);
                    }
                    if kind != Kind::Tool {
                        // Publish all but a tail that could start the closing marker.
                        let keep = held_back(&self.buffer);
                        let ready: String = self.buffer.drain(..self.buffer.len() - keep).collect();
                        self.publish(kind, ready, &mut events)?;
                    } else if self.buffer.len() > MAX_TOOL_ARGUMENT_BYTES {
                        return Err(Error::invalid("tool call arguments exceed the limit"));
                    }
                    return Ok(events);
                }
            }
        }
    }

    fn publish(&mut self, kind: Kind, body: String, events: &mut Vec<StreamEvent>) -> Result<()> {
        match kind {
            Kind::Thinking if !body.is_empty() => events.push(StreamEvent::Reasoning(body)),
            Kind::Text if !body.is_empty() => events.push(StreamEvent::Text(body)),
            Kind::Tool => {
                if self.calls >= MAX_TOOL_CALLS {
                    return Err(Error::invalid("too many tool calls"));
                }
                let invocation: Invocation = serde_json::from_str(&body).map_err(|error| {
                    Error::invalid(format!("tool invocation is not JSON: {error}"))
                })?;
                let arguments = if invocation.args.is_null() {
                    "{}".to_owned()
                } else {
                    serde_json::to_string(&invocation.args)
                        .map_err(|error| Error::invalid(error.to_string()))?
                };
                self.calls += 1;
                events.push(StreamEvent::Call(ParsedToolCall {
                    name: invocation.name,
                    arguments,
                }));
            }
            _ => {}
        }
        Ok(())
    }
}

/// Bytes at the end of `buffer` that could begin a marker, so they wait for the next chunk.
fn held_back(buffer: &str) -> usize {
    let bytes = buffer.as_bytes();
    (1..END_MESSAGE.len().min(bytes.len() + 1))
        .rev()
        .find(|&n| {
            buffer.is_char_boundary(buffer.len() - n)
                && END_MESSAGE.starts_with(&buffer[buffer.len() - n..])
        })
        .unwrap_or(0)
}

#[cfg(test)]
mod tests;
