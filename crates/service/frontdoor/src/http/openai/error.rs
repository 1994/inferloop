use axum::extract::rejection::JsonRejection;
use axum::{Json, http::StatusCode, response::IntoResponse, response::Response};
use infer_core::{Error, ErrorCode};
use serde::Serialize;
use std::error::Error as StdError;
use std::fmt::Display;

/// A rejected request parameter: the wire field it belongs to, the error class, and the reason.
///
/// The field is part of the wire contract (`error.param`), so the reason is built from the
/// parameter name and the rejected value instead of being restated by each call site.
#[derive(Debug)]
pub(super) struct InvalidParameter {
    pub(super) param: String,
    pub(super) code: ErrorCode,
    pub(super) message: String,
}

impl InvalidParameter {
    /// A parameter whose value is structurally invalid.
    pub(super) fn new(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            param: param.into(),
            code: ErrorCode::InvalidInput,
            message: message.into(),
        }
    }

    /// A parameter this deployment does not implement.
    pub(super) fn unsupported(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            param: param.into(),
            code: ErrorCode::Unsupported,
            message: message.into(),
        }
    }

    /// A parameter whose value lies outside the accepted domain.
    pub(super) fn value(
        param: impl Into<String>,
        expected: impl Display,
        value: impl Display,
    ) -> Self {
        let param = param.into();
        let message = format!("{param} must be {expected}, got {value}");
        Self {
            param,
            code: ErrorCode::InvalidInput,
            message,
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
        let mut api = Self::from(Error::new(error.code, error.message));
        api.param = Some(error.param);
        api
    }
}

impl From<JsonRejection> for ApiError {
    fn from(rejection: JsonRejection) -> Self {
        // axum deserializes through `serde_path_to_error`, so the rejection knows the JSON path
        // (`messages[0].role`) the failure belongs to. Report that path as `param` and the
        // deserializer's own reason as the message instead of the rejection's boilerplate
        // sentence. Rejections without a body location (content type, size limit) keep their text.
        let (message, param) = match rejection_detail(&rejection) {
            Some((message, param)) => (message, param),
            None => (rejection.body_text(), None),
        };
        Self {
            status: if rejection.status() == StatusCode::UNPROCESSABLE_ENTITY {
                StatusCode::BAD_REQUEST
            } else {
                rejection.status()
            },
            kind: "invalid_request_error",
            code: "invalid_request",
            param,
            message,
        }
    }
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
