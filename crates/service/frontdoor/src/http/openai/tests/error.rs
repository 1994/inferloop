use super::super::error::ApiError;
use super::super::request::GenerationRequest;
use axum::Json;
use axum::extract::rejection::JsonRejection;
use serde_json::Value;

fn rejection(body: &str) -> JsonRejection {
    match Json::<GenerationRequest>::from_bytes(body.as_bytes()) {
        Ok(_) => panic!("fixture body must be rejected: {body}"),
        Err(rejection) => rejection,
    }
}

fn envelope(rejection: JsonRejection) -> Value {
    serde_json::to_value(ApiError::from(rejection).envelope()).expect("error body must serialize")
}

#[test]
fn an_unknown_parameter_names_the_field_and_drops_the_adapter_boilerplate() {
    let body = envelope(rejection(
        r#"{"model":"1","messages":[{"role":"user","content":"hi"}],"bogus":true}"#,
    ));
    assert_eq!(body["error"]["param"], "bogus");
    assert_eq!(body["error"]["code"], "invalid_request");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    let message = body["error"]["message"].as_str().expect("message is text");
    assert!(message.contains("unknown field `bogus`"), "{message}");
    assert!(!message.contains("Failed to deserialize"), "{message}");
}

#[test]
fn a_nested_parameter_failure_reports_its_body_path() {
    let body = envelope(rejection(
        r#"{"model":"1","messages":[{"role":"user","content":"hi"}],"mm_processor_kwargs":{"bogus":1}}"#,
    ));
    assert_eq!(body["error"]["param"], "mm_processor_kwargs.bogus");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("unknown field `bogus`")),
        "{body}"
    );

    let body = envelope(rejection(r#"{"model":"1","messages":[{"role":3}]}"#));
    assert_eq!(body["error"]["param"], "messages[0].role");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("expected a string")),
        "{body}"
    );
}

#[test]
fn a_syntax_error_keeps_its_reason_and_reports_no_parameter() {
    let body = envelope(rejection("{"));
    assert!(body["error"]["param"].is_null(), "{body}");
    assert_eq!(body["error"]["code"], "invalid_request");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("EOF while parsing")),
        "{body}"
    );
}
