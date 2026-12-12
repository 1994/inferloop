//! Typed error codes and results shared by engine layers.
use crate::Fault;
use serde::{Deserialize, Serialize};
use std::error::Error as StdError;
use std::fmt;
use std::result::Result as StdResult;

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
/// The detail (the steps that were running and a typed [`Fault`]) lives behind one box, so an
/// `Error` is one pointer larger than its code and message, and the success path never allocates
/// for it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Error {
    pub code: ErrorCode,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    detail: Option<Box<Detail>>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Detail {
    /// Steps that were running, outermost first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    context: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fault: Option<Fault>,
}

impl Error {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            detail: None,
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
            detail: Some(Box::new(Detail {
                context: Vec::new(),
                fault: Some(fault),
            })),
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
    pub fn context(&self) -> &[String] {
        self.detail
            .as_ref()
            .map_or(&[], |detail| detail.context.as_slice())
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
        for step in self.context() {
            write!(formatter, "{step}: ")?;
        }
        formatter.write_str(&self.message)
    }
}

impl StdError for Error {}

pub type Result<T> = StdResult<T, Error>;

/// Attach the running step to a failure at a boundary, without allocating on success.
pub trait ResultExt<T> {
    /// Note that a failure happened while the step `step` names was running.
    /// # Errors
    /// Returns the original error with the step added outside any step it already records.
    fn context<S: Into<String>>(self, step: impl FnOnce() -> S) -> Result<T>;
}

impl<T> ResultExt<T> for Result<T> {
    fn context<S: Into<String>>(self, step: impl FnOnce() -> S) -> Self {
        self.map_err(|error| error.with_context(step()))
    }
}
