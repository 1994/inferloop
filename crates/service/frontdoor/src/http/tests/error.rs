use super::super::HttpError;
use axum::body::to_bytes;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use infer_core::{Error, Fault};

/// Response bodies here are a few hundred bytes.
const BODY_LIMIT: usize = 1 << 16;

async fn body(error: Error) -> (StatusCode, serde_json::Value) {
    let response = HttpError::from(error).into_response();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), BODY_LIMIT).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

#[tokio::test]
async fn a_fault_sends_its_kind_but_not_its_steps_or_facts() {
    let error = Error::from_fault(Fault::TensorMissing {
        tensor: "lm_head.weight".to_owned(),
    })
    .with_context("load /srv/models/private-path");
    let (status, json) = body(error).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        json,
        serde_json::json!({
            "code": "InvalidInput",
            "message": "missing tensor lm_head.weight",
            "kind": "tensor_missing",
        })
    );
}

#[tokio::test]
async fn a_plain_error_keeps_the_existing_wire_shape() {
    let (_, json) = body(Error::invalid("bad request")).await;
    assert_eq!(
        json,
        serde_json::json!({"code": "InvalidInput", "message": "bad request"})
    );
}
