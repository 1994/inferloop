//! Typed error codes and results shared by engine layers.
use crate::Fault;
use crate::step::STEP_TARGET;
use serde::{Deserialize, Serialize};
use std::error::Error as StdError;
use std::fmt;
use std::result::Result as StdResult;
use tracing_error::{SpanTrace, SpanTraceStatus};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErrorCode {
    InvalidInput,
    Unsupported,
    Capacity,
    NotFound,
    Conflict,
    Invariant,
    Backend,
}

impl ErrorCode {
    /// Every code, in the order metrics count them.
    pub const ALL: &[Self] = &[
        Self::InvalidInput,
        Self::Unsupported,
        Self::Capacity,
        Self::NotFound,
        Self::Conflict,
        Self::Invariant,
        Self::Backend,
    ];
    /// Stable field and label value for structured logs and metrics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidInput => "invalid_input",
            Self::Unsupported => "unsupported",
            Self::Capacity => "capacity",
            Self::NotFound => "not_found",
            Self::Conflict => "conflict",
            Self::Invariant => "invariant",
            Self::Backend => "backend",
        }
    }
    /// Position in [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// The engine's one error type: a stable code, a message, and optional structured detail.
///
/// The detail lives behind one box, so an `Error` is one pointer larger than its code and
/// message. It holds a typed [`Fault`] when the failure is classified, steps added by
/// [`Error::with_context`] at outer boundaries, and the [steps](crate::enter_step) that were running
/// when the error was created. Those are captured from the current span automatically, so code
/// running inside a platform step needs no error plumbing of its own to be named in a report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Error {
    pub code: ErrorCode,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    detail: Option<Box<Detail>>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(into = "DetailWire", from = "DetailWire")]
struct Detail {
    /// Steps added at outer boundaries, outermost first.
    context: Vec<String>,
    fault: Option<Fault>,
    /// The steps that were running at creation; resolved to text when read or serialized.
    trace: Option<SpanTrace>,
}

impl Detail {
    /// Every step, outermost first: boundary steps enclose the steps captured at creation.
    fn steps(&self) -> Vec<String> {
        let mut steps = self.context.clone();
        if let Some(trace) = &self.trace {
            let start = steps.len();
            trace.with_spans(|metadata, fields| {
                if metadata.target() == STEP_TARGET {
                    steps.push(fields.to_owned());
                }
                true
            });
            steps[start..].reverse();
        }
        steps
    }

    /// Detail for an error created now: the running steps, if a step layer records them.
    fn captured(fault: Option<Fault>) -> Option<Box<Self>> {
        let trace = SpanTrace::capture();
        let trace = (trace.status() == SpanTraceStatus::CAPTURED).then_some(trace);
        (trace.is_some() || fault.is_some()).then(|| {
            Box::new(Self {
                context: Vec::new(),
                fault,
                trace,
            })
        })
    }
}

impl PartialEq for Detail {
    fn eq(&self, other: &Self) -> bool {
        self.fault == other.fault && self.steps() == other.steps()
    }
}

impl Eq for Detail {}

/// The serialized detail: steps resolved to text, so a parent process or a log keeps them.
#[derive(Serialize, Deserialize)]
struct DetailWire {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    context: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fault: Option<Fault>,
}

impl From<Detail> for DetailWire {
    fn from(detail: Detail) -> Self {
        Self {
            context: detail.steps(),
            fault: detail.fault,
        }
    }
}

impl From<DetailWire> for Detail {
    fn from(wire: DetailWire) -> Self {
        Self {
            context: wire.context,
            fault: wire.fault,
            trace: None,
        }
    }
}

impl Error {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            detail: Detail::captured(None),
        }
    }
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::InvalidInput, message)
    }
    pub fn invariant(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::Invariant, message)
    }
    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::Unsupported, message)
    }
    /// The error for a classified failure: its code and message come from the fault.
    ///
    /// Deliberately not a `From` impl: a second conversion into `Error` would make `?` inside
    /// closures and async blocks ambiguous across the workspace.
    #[must_use]
    pub fn from_fault(fault: Fault) -> Self {
        Self {
            code: fault.code(),
            message: fault.summary(),
            detail: Detail::captured(Some(fault)),
        }
    }
    /// The typed fault, when this failure is one the engine classifies.
    #[must_use]
    pub fn fault(&self) -> Option<&Fault> {
        self.detail
            .as_ref()
            .and_then(|detail| detail.fault.as_ref())
    }
    /// Steps that were running when the failure happened, outermost first.
    #[must_use]
    pub fn context(&self) -> Vec<String> {
        self.detail
            .as_ref()
            .map_or_else(Vec::new, |detail| detail.steps())
    }
    /// Record that the failure happened while `step` was running, outside any step already noted.
    #[must_use]
    pub fn with_context(mut self, step: impl Into<String>) -> Self {
        self.detail
            .get_or_insert_with(Box::default)
            .context
            .insert(0, step.into());
        self
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?}: ", self.code)?;
        for step in &self.context() {
            write!(formatter, "{step}: ")?;
        }
        formatter.write_str(&self.message)
    }
}

impl StdError for Error {}

pub type Result<T> = StdResult<T, Error>;
