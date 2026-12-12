//! Error HTTP adapter.
use axum::extract::rejection::JsonRejection;
use axum::{Json, http::StatusCode, response::IntoResponse, response::Response};
use infer_core::{Error, ErrorCode, Fault};
use serde::Serialize;

pub(super) type HttpResult<T> = Result<T, HttpError>;
pub struct HttpError(Error, Option<StatusCode>);
impl From<Error> for HttpError {
    fn from(error: Error) -> Self {
        Self(error, None)
    }
}
impl IntoResponse for HttpError {
    fn into_response(self) -> Response {
        let status = match self.0.code {
            ErrorCode::InvalidInput => StatusCode::BAD_REQUEST,
            ErrorCode::Unsupported => StatusCode::NOT_IMPLEMENTED,
            ErrorCode::Capacity => StatusCode::TOO_MANY_REQUESTS,
            ErrorCode::NotFound => StatusCode::NOT_FOUND,
            ErrorCode::Conflict => StatusCode::CONFLICT,
            ErrorCode::Invariant => StatusCode::INTERNAL_SERVER_ERROR,
            ErrorCode::Backend => StatusCode::SERVICE_UNAVAILABLE,
        };
        (self.1.unwrap_or(status), Json(ErrorBody::from(&self.0))).into_response()
    }
}

/// The wire error: code, message and fault kind. Steps and fault facts stay in the server's own
/// report, since they can name host paths and internal stages.
/// A classified failure adds its stable `kind` so clients can branch on it without parsing text.
#[derive(Serialize)]
pub(super) struct ErrorBody<'a> {
    code: ErrorCode,
    message: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    kind: Option<&'static str>,
}

impl<'a> From<&'a Error> for ErrorBody<'a> {
    fn from(error: &'a Error) -> Self {
        Self {
            code: error.code,
            message: &error.message,
            kind: error.fault().map(Fault::kind),
        }
    }
}
impl From<JsonRejection> for HttpError {
    fn from(rejection: JsonRejection) -> Self {
        Self(
            Error::invalid(rejection.body_text()),
            Some(rejection.status()),
        )
    }
}
