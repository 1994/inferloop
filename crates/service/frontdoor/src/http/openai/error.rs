use axum::extract::rejection::JsonRejection;
use axum::{Json, http::StatusCode, response::IntoResponse, response::Response};
use infer_core::{Error, ErrorCode};
use serde::Serialize;
use std::error::Error as StdError;
use std::fmt::Display;

/// Which rule a request parameter broke; decides the status and the stable `error.code`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ParameterProblem {
    /// The field is present but its value is outside what the request accepts.
    InvalidValue,
    /// A required field is absent.
    Missing,
    /// A field the request does not define was sent.
    Unknown,
    /// A field this deployment does not implement.
    Unsupported,
}

impl ParameterProblem {
    const fn status(self) -> StatusCode {
        match self {
            Self::InvalidValue | Self::Missing | Self::Unknown => StatusCode::BAD_REQUEST,
            Self::Unsupported => StatusCode::NOT_IMPLEMENTED,
        }
    }

    const fn code(self) -> &'static str {
        match self {
            Self::InvalidValue => "invalid_value",
            Self::Missing => "missing_required_parameter",
            Self::Unknown => "unknown_parameter",
            Self::Unsupported => "unsupported_feature",
        }
    }
}

/// A rejected request parameter: the wire field it belongs to, which rule it broke, and why.
///
/// The field is part of the wire contract (`error.param`), so the reason is built from the
/// parameter name and the rejected value instead of being restated by each call site.
#[derive(Debug)]
pub(super) struct InvalidParameter {
    pub(super) param: String,
    pub(super) problem: ParameterProblem,
    pub(super) message: String,
}

impl InvalidParameter {
    /// A field whose value is structurally invalid.
    pub(super) fn new(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            param: param.into(),
            problem: ParameterProblem::InvalidValue,
            message: message.into(),
        }
    }

    /// A field whose value lies outside the accepted domain.
    pub(super) fn value(
        param: impl Into<String>,
        expected: impl Display,
        value: impl Display,
    ) -> Self {
        let param = param.into();
        let message = format!("{param} must be {expected}, got {value}");
        Self {
            param,
            problem: ParameterProblem::InvalidValue,
            message,
        }
    }

    /// A required field the request did not send.
    pub(super) fn missing(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            param: param.into(),
            problem: ParameterProblem::Missing,
            message: message.into(),
        }
    }

    /// A field the request type does not define.
    pub(super) fn unknown(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            param: param.into(),
            problem: ParameterProblem::Unknown,
            message: message.into(),
        }
    }

    /// A field this deployment does not implement.
    pub(super) fn unsupported(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            param: param.into(),
            problem: ParameterProblem::Unsupported,
            message: message.into(),
        }
    }
}

/// Why a request body was refused before admission.
#[derive(Debug)]
pub(super) enum RequestError {
    /// A request field the client can fix; becomes `error.param` and a precise `error.code`.
    Parameter(InvalidParameter),
    /// Any other validation failure, mapped by its [`ErrorCode`] as before.
    Other(Error),
}

impl RequestError {
    /// A field whose value is structurally invalid.
    pub(super) fn new(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Parameter(InvalidParameter::new(param, message))
    }

    /// A field whose value lies outside the accepted domain.
    pub(super) fn value(
        param: impl Into<String>,
        expected: impl Display,
        value: impl Display,
    ) -> Self {
        Self::Parameter(InvalidParameter::value(param, expected, value))
    }

    /// A required field the request did not send.
    pub(super) fn missing(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Parameter(InvalidParameter::missing(param, message))
    }

    /// A field the request type does not define.
    pub(super) fn unknown(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Parameter(InvalidParameter::unknown(param, message))
    }

    /// A field this deployment does not implement.
    pub(super) fn unsupported(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Parameter(InvalidParameter::unsupported(param, message))
    }

    /// Attribute a lower-layer failure to a request field without changing its class.
    ///
    /// Invalid input and unsupported capabilities become field-scoped; capacity, backend and
    /// invariant failures keep their own status and code, because a field path cannot fix them.
    pub(super) fn at(param: impl Into<String>, error: Error) -> Self {
        let problem = match error.code {
            ErrorCode::InvalidInput => Some(ParameterProblem::InvalidValue),
            ErrorCode::Unsupported => Some(ParameterProblem::Unsupported),
            _ => None,
        };
        match problem {
            Some(problem) => Self::Parameter(InvalidParameter {
                param: param.into(),
                problem,
                message: error.message,
            }),
            None => Self::Other(error),
        }
    }
}

impl From<InvalidParameter> for RequestError {
    fn from(error: InvalidParameter) -> Self {
        Self::Parameter(error)
    }
}

impl From<Error> for RequestError {
    fn from(error: Error) -> Self {
        Self::Other(error)
    }
}

impl From<RequestError> for ApiError {
    fn from(error: RequestError) -> Self {
        match error {
            RequestError::Parameter(error) => error.into(),
            RequestError::Other(error) => error.into(),
        }
    }
}

pub(super) struct ApiError {
    status: StatusCode,
    kind: &'static str,
    code: &'static str,
    param: Option<String>,
    message: String,
}

#[derive(Serialize)]
pub(super) struct ErrorEnvelope<'a> {
    pub(super) error: ErrorBody<'a>,
}

#[derive(Serialize)]
pub(super) struct ErrorBody<'a> {
    message: &'a str,
    #[serde(rename = "type")]
    kind: &'a str,
    param: Option<&'a str>,
    code: &'a str,
}

impl ApiError {
    pub(super) fn envelope(&self) -> ErrorEnvelope<'_> {
        ErrorEnvelope {
            error: ErrorBody {
                message: &self.message,
                kind: self.kind,
                param: self.param.as_deref(),
                code: self.code,
            },
        }
    }
}

impl From<Error> for ApiError {
    fn from(error: Error) -> Self {
        let (status, kind, code) = match error.code {
            ErrorCode::InvalidInput => (
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_request",
            ),
            ErrorCode::Unsupported => (
                StatusCode::NOT_IMPLEMENTED,
                "invalid_request_error",
                "unsupported_feature",
            ),
            ErrorCode::NotFound => (
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "model_not_found",
            ),
            ErrorCode::Conflict => (
                StatusCode::CONFLICT,
                "invalid_request_error",
                "request_conflict",
            ),
            ErrorCode::Capacity => (
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "capacity_exceeded",
            ),
            ErrorCode::Backend => (
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "backend_error",
            ),
            ErrorCode::Invariant => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "internal_error",
            ),
        };
        Self {
            status,
            kind,
            code,
            param: None,
            message: error.message,
        }
    }
}

impl From<InvalidParameter> for ApiError {
    fn from(error: InvalidParameter) -> Self {
        Self {
            status: error.problem.status(),
            kind: "invalid_request_error",
            code: error.problem.code(),
            param: Some(error.param),
            message: error.message,
        }
    }
}

impl From<JsonRejection> for ApiError {
    fn from(rejection: JsonRejection) -> Self {
        match &rejection {
            JsonRejection::JsonDataError(_) => data_rejection(&rejection),
            JsonRejection::JsonSyntaxError(_) => Self {
                status: StatusCode::BAD_REQUEST,
                kind: "invalid_request_error",
                code: "invalid_request",
                param: None,
                message: rejection_message(&rejection),
            },
            _ => Self {
                status: rejection.status(),
                kind: "invalid_request_error",
                code: "invalid_request",
                param: None,
                message: rejection.body_text(),
            },
        }
    }
}

/// A body that is valid JSON but does not fit the request type.
///
/// axum deserializes through `serde_path_to_error`, so the rejection knows the JSON path
/// (`messages[0].role`) the failure belongs to. The path is reported as `param`; the
/// deserializer's own reason becomes the message. `serde` has no structured discriminant for
/// `deny_unknown_fields`, so its diagnostic prefix decides only the wire `code`, never behavior.
fn data_rejection(rejection: &JsonRejection) -> ApiError {
    let Some((message, path)) = rejection_detail(rejection) else {
        return ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            code: "invalid_request",
            param: None,
            message: rejection.body_text(),
        };
    };
    let (problem, param) = if let Some(field) = field_after(&message, "unknown field `") {
        (ParameterProblem::Unknown, Some(append_field(path, field)))
    } else if let Some(field) = field_after(&message, "missing field `") {
        (ParameterProblem::Missing, Some(append_field(path, field)))
    } else {
        (ParameterProblem::InvalidValue, path)
    };
    ApiError {
        status: problem.status(),
        kind: "invalid_request_error",
        code: problem.code(),
        param,
        message,
    }
}

/// Add a field `serde` names in its message to the path already tracked for the failure.
///
/// The derive for a struct field already includes the key in the path; errors raised by a manual
/// visitor (or by a manually checked map) report the containing object, so the key is appended.
fn append_field(path: Option<String>, field: &str) -> String {
    match path {
        Some(path) if path == field || path.ends_with(&format!(".{field}")) => path,
        Some(path) => format!("{path}.{field}"),
        None => field.to_owned(),
    }
}

/// The field name `serde` embeds in its `unknown field` and `missing field` diagnostics.
fn field_after<'a>(message: &'a str, prefix: &str) -> Option<&'a str> {
    let rest = message.strip_prefix(prefix)?;
    rest.split('`').next().filter(|field| !field.is_empty())
}

fn rejection_message(rejection: &JsonRejection) -> String {
    rejection_detail(rejection).map_or_else(|| rejection.body_text(), |(message, _)| message)
}

/// The deserializer's reason and body path, when axum kept them in the rejection's source chain.
///
/// Walking the chain keeps this independent of the exact `JsonRejection` variant. An axum
/// upgrade that stops wrapping the error degrades to the rejection's own body text.
fn rejection_detail(rejection: &JsonRejection) -> Option<(String, Option<String>)> {
    let mut source: &(dyn StdError + 'static) = rejection;
    while let Some(next) = source.source() {
        if let Some(error) = next.downcast_ref::<serde_path_to_error::Error<serde_json::Error>>() {
            // A syntax error has no named location, so only report a path that reached a field.
            let path = error.path();
            let named = path
                .iter()
                .any(|segment| !matches!(segment, serde_path_to_error::Segment::Unknown));
            let param = named.then(|| path.to_string());
            return Some((error.inner().to_string(), param));
        }
        source = next;
    }
    None
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.envelope())).into_response()
    }
}
