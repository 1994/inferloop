mod error;
mod execution;
mod ids;
mod request;
mod stream;

use axum::body::to_bytes;
use axum::{Router, body::Body, http::Request, http::StatusCode};
use infer_core::ModelId;
use infer_ir::PrecisionPlan;
use infer_kernel_api::KernelRegistry;
use infer_runtime::{Engine, RuntimeConfig};
use serde_json::{Value, json};
use std::env::temp_dir;
use std::fs::copy;
use std::fs::create_dir_all;
use std::fs::read;
use std::fs::read_dir;
use std::fs::remove_dir_all;
use std::fs::write;
use std::future::pending;
use std::path::Path;
use std::process::id;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::{sync::Arc, time::Duration};
use tokio::sync::oneshot;
use tokio::time::sleep;
use tokio::time::timeout;
use tower::ServiceExt;

use super::request::MAX_CACHE_KEY_BYTES;
use crate::constants::MAX_REQUEST_BODY_BYTES;
use crate::{FrontdoorServer, RuntimeHandle};

// The native HTTP module already mounts the shared protocol double; this module is a sibling
// test and reuses it rather than loading the same file into the crate a second time.
use super::super::tests::support;
use support::ProtocolBackend;

fn fixture() -> (RuntimeHandle, Arc<infer_model_input::TextAssets>) {
    fixture_with(RuntimeConfig::default())
}

fn fixture_with(config: RuntimeConfig) -> (RuntimeHandle, Arc<infer_model_input::TextAssets>) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/qwen-hybrid-tiny");
    let model = support::model(ModelId::ONE);
    let assets =
        Arc::new(infer_model_providers::open_text_assets(root, model.max_sequence).unwrap());
    let mut kernels = KernelRegistry::default();
    kernels.register(&support::DeclaredKernels).unwrap();
    let engine = Engine::new(
        ProtocolBackend::peaking_at(3, 16, 8, &model).unwrap(),
        model,
        PrecisionPlan::f32(),
        &kernels,
        config,
    )
    .unwrap();
    (RuntimeHandle::start(engine).unwrap(), assets)
}

#[tokio::test]
async fn cancelling_async_source_wakes_without_a_cpu_worker() {
    let (handle, _) = fixture();
    let id = infer_core::RequestId::new(123).unwrap();
    let (entered, started) = oneshot::channel();
    let request_handle = handle.clone();
    let job = tokio::spawn(async move {
        let source = async move {
            entered.send(()).unwrap();
            pending::<infer_core::Result<((), usize)>>().await
        };
        request_handle
            .submit_with_source(id, 0, None, source, |_, ()| {
                Err(infer_core::Error::invariant(
                    "cancelled source ran CPU work",
                ))
            })
            .await
    });
    timeout(Duration::from_secs(2), started)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(handle.cpu_inspection().active_workers, 0);
    handle.cancel(id).await.unwrap();
    assert!(
        timeout(Duration::from_secs(2), job)
            .await
            .unwrap()
            .unwrap()
            .is_err()
    );
    assert_eq!(handle.inspect().await.unwrap().active_requests, 0);
    handle.shutdown().await.unwrap();
}

/// Copy the fixture package with a byte-level tokenizer, which is what the served packages use
/// and the only decoder the streaming path accepts.
fn streaming_fixture() -> (RuntimeHandle, Arc<infer_model_input::TextAssets>) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/qwen-hybrid-tiny");
    let package = temp_dir().join(format!(
        "infer-stream-{}-{}",
        id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    create_dir_all(&package).unwrap();
    for entry in read_dir(&root).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            copy(entry.path(), package.join(entry.file_name())).unwrap();
        }
    }
    let mut tokenizer: Value =
        serde_json::from_slice(&read(root.join("tokenizer.json")).unwrap()).unwrap();
    let byte_level = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true
    });
    tokenizer["decoder"] = byte_level.clone();
    tokenizer["pre_tokenizer"] = byte_level;
    write(
        package.join("tokenizer.json"),
        serde_json::to_vec(&tokenizer).unwrap(),
    )
    .unwrap();
    let model = support::model(ModelId::ONE);
    let assets =
        Arc::new(infer_model_providers::open_text_assets(&package, model.max_sequence).unwrap());
    assert!(assets.supports_streaming_decode());
    let mut kernels = KernelRegistry::default();
    kernels.register(&support::DeclaredKernels).unwrap();
    let engine = Engine::new(
        ProtocolBackend::peaking_at(3, 16, 8, &model).unwrap(),
        model,
        PrecisionPlan::f32(),
        &kernels,
        RuntimeConfig::default(),
    )
    .unwrap();
    (RuntimeHandle::start(engine).unwrap(), assets)
}

/// Read one SSE body into `(event_data, ...)` strings.
async fn call_stream(app: Router, path: &str, payload: Value) -> (StatusCode, String) {
    let request = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(payload.to_string()))
        .unwrap();
    let response = timeout(Duration::from_secs(20), app.oneshot(request))
        .await
        .unwrap()
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// The `data:` payloads of an event stream.
fn stream_data(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| {
            if data.trim() == "[DONE]" {
                Value::String("[DONE]".into())
            } else {
                serde_json::from_str(data).unwrap()
            }
        })
        .collect()
}

async fn call(app: Router, path: &str, payload: Option<Value>) -> (StatusCode, Value) {
    let request = Request::builder().uri(path);
    let request = if let Some(payload) = payload {
        request
            .method("POST")
            .header("content-type", "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap()
    } else {
        request.body(Body::empty()).unwrap()
    };
    let response = timeout(Duration::from_secs(10), app.oneshot(request))
        .await
        .unwrap()
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

#[tokio::test]
async fn completions_follow_the_served_model_and_report_usage() {
    let (handle, assets) = fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let (status, models) = call(app.clone(), "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(models["data"][0]["id"], "1");
    let (status, result) = call(
        app,
        "/v1/completions",
        Some(json!({
            "model":"1", "prompt":"hello world system assistant token8 token13", "max_tokens":5
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{result}");
    assert_eq!(result["object"], "text_completion");
    // The declared peak is token 3, which this fixture's tokenizer decodes as "system", and the
    // budget is five tokens. The earlier "token25 ..." was the host executor's arithmetic; the
    // model's own goldens are checked where the fixture's text is registered.
    assert_eq!(
        result["choices"][0]["text"],
        "system system system system system"
    );
    assert_eq!(result["choices"][0]["finish_reason"], "length");
    assert_eq!(
        result["usage"],
        json!({"prompt_tokens":6,"completion_tokens":5,"total_tokens":11})
    );
    let inspection = handle.inspect().await.unwrap();
    assert_eq!(inspection.active_requests, 0);
    assert_eq!(inspection.state.allocated_pages, 0);
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn chat_stops_at_tokenizer_eos_without_changing_completion() {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let fixture_root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/qwen-hybrid-tiny");
    let package = temp_dir().join(format!(
        "infer-chat-eos-{}-{}",
        id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    create_dir_all(&package).unwrap();
    for name in ["tokenizer.json", "config.json"] {
        copy(fixture_root.join(name), package.join(name)).unwrap();
    }
    let mut config: Value =
        serde_json::from_slice(&read(fixture_root.join("tokenizer_config.json")).unwrap()).unwrap();
    config["eos_token"] = json!("system");
    write(
        package.join("tokenizer_config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let (handle, _) = fixture();
    let assets = Arc::new(infer_model_providers::open_text_assets(&package, 4096).unwrap());
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let (status, chat) = call(
        app.clone(),
        "/v1/chat/completions",
        Some(json!({
            "model":"1", "messages":[{"role":"user","content":"hello world"}], "max_tokens":3
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{chat}");
    assert_eq!(chat["choices"][0]["finish_reason"], "stop");
    let (status, completion) = call(
        app,
        "/v1/completions",
        Some(json!({
            "model":"1", "prompt":"hello world", "max_tokens":3
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{completion}");
    assert_eq!(completion["choices"][0]["finish_reason"], "length");
    assert_eq!(completion["choices"][0]["text"], "system system system");
    handle.shutdown().await.unwrap();
    remove_dir_all(package).unwrap();
}

#[tokio::test]
async fn chat_matches_native_template_and_ids_survive_router_rebuilds() {
    let (handle, assets) = fixture();
    let messages = json!([{"role":"user","content":"hello world"}]);
    let native = json!({"id":100,"model":1,"messages":messages,
        "workload":{"Generate":{"max_new_tokens":3}}});
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets.clone())
        .into_router();
    let (status, expected) = call(app.clone(), "/native/v1/text", Some(native)).await;
    assert_eq!(status, StatusCode::OK);
    let payload = json!({"model":"1","messages":messages,"max_completion_tokens":3});
    let rebuilt = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let (a, b) = tokio::join!(
        call(app, "/v1/chat/completions", Some(payload.clone())),
        call(rebuilt, "/v1/chat/completions", Some(payload))
    );
    assert_eq!(a.0, StatusCode::OK, "{}", a.1);
    assert_eq!(b.0, StatusCode::OK, "{}", b.1);
    assert_ne!(a.1["id"], b.1["id"]);
    for result in [a.1, b.1] {
        assert_eq!(result["choices"][0]["message"]["content"], expected["text"]);
        assert_eq!(result["choices"][0]["message"]["role"], "assistant");
        assert_eq!(result["object"], "chat.completion");
        assert_eq!(result["usage"]["prompt_tokens"], 4);
        assert!(result["created"].as_u64().unwrap() > 0);
    }
    assert_eq!(handle.allocate_request_id().unwrap().get(), 103);
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn chat_accepts_a_replayed_assistant_message_with_reasoning_content() {
    let (handle, assets) = fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    // Second turn of a thinking conversation: the client echoes the assistant message it got
    // back, including the reasoning text this service published.
    let payload = json!({
        "model": "1",
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi", "reasoning_content": "weigh the options"},
            {"role": "user", "content": "again"}
        ],
        "max_tokens": 2
    });
    let (status, body) = call(app, "/v1/chat/completions", Some(payload)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn invalid_and_unsupported_requests_return_errors_without_admission() {
    let (handle, assets) = fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let payload =
        json!({"model":"1","messages":[{"role":"user","content":"hello"}],"max_tokens":2});
    let cases = [
        ("model", json!("missing"), StatusCode::NOT_FOUND),
        ("stream", json!(true), StatusCode::NOT_IMPLEMENTED),
        ("n", json!(2), StatusCode::NOT_IMPLEMENTED),
        ("top_p", json!(0.0), StatusCode::BAD_REQUEST),
        ("n", json!(0), StatusCode::BAD_REQUEST),
        ("max_tokens", json!(0), StatusCode::BAD_REQUEST),
        ("temperature", json!(-1), StatusCode::BAD_REQUEST),
        ("temperature", json!(3), StatusCode::BAD_REQUEST),
        ("messages", json!([]), StatusCode::BAD_REQUEST),
        (
            "messages",
            json!([{"role":"tool","content":"hello"}]),
            StatusCode::BAD_REQUEST,
        ),
        ("prompt", json!("hello"), StatusCode::BAD_REQUEST),
        // An empty declaration is a valid request with no tools; a malformed one is not.
        ("tools", json!("not-a-list"), StatusCode::BAD_REQUEST),
        (
            "tools",
            json!([{"type": "function"}]),
            StatusCode::BAD_REQUEST,
        ),
        ("tool_choice", json!("required"), StatusCode::BAD_REQUEST),
        ("max_completion_tokens", json!(3), StatusCode::BAD_REQUEST),
    ];
    for (field, value, expected) in cases {
        let mut invalid = payload.clone();
        invalid[field] = value;
        let (status, body) = call(app.clone(), "/v1/chat/completions", Some(invalid)).await;
        assert_eq!(status, expected, "{field}: {body}");
        assert!(body["error"]["message"].is_string());
        assert!(body["error"]["type"].is_string());
        assert!(body["error"]["code"].is_string());
    }
    assert_eq!(handle.inspect().await.unwrap().active_requests, 0);
    assert_eq!(handle.allocate_request_id().unwrap().get(), 1);
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn an_explicit_output_budget_over_the_service_cap_is_a_parameter_error() {
    let (handle, assets) = fixture_with(RuntimeConfig {
        max_model_len: Some(8),
        max_output_tokens: Some(3),
        ..Default::default()
    });
    let inspection = handle.inspect().await.unwrap();
    assert_eq!(inspection.lengths.total, 8);
    assert_eq!(inspection.lengths.output_cap, 3);
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let payload = json!({
        "model":"1", "messages":[{"role":"user","content":"hello"}], "max_completion_tokens":4
    });
    let (status, body) = call(app, "/v1/chat/completions", Some(payload)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["param"], "max_completion_tokens", "{body}");
    assert_eq!(body["error"]["code"], "invalid_value", "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("at most 3 tokens"),
        "{body}"
    );
    // The rejected request never consumed a request identity.
    assert_eq!(handle.allocate_request_id().unwrap().get(), 1);
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_chat_without_a_limit_runs_to_the_end_of_a_short_context() {
    let (handle, assets) = fixture_with(RuntimeConfig {
        max_model_len: Some(32),
        ..Default::default()
    });
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let payload = json!({"model":"1", "messages":[{"role":"user","content":"hello"}]});
    let (status, body) = call(app, "/v1/chat/completions", Some(payload)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["choices"][0]["finish_reason"], "length", "{body}");
    assert_eq!(body["usage"]["total_tokens"], 32, "{body}");
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn prompt_plus_output_over_the_total_context_is_rejected_after_tokenization() {
    let (handle, assets) = fixture_with(RuntimeConfig {
        max_model_len: Some(8),
        ..Default::default()
    });
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    // Six encoded prompt tokens plus a three-token budget exceeds the eight-token total.
    let payload = json!({
        "model":"1",
        "prompt":"hello world system assistant token8 token13",
        "max_tokens":3
    });
    let (status, body) = call(app.clone(), "/v1/completions", Some(payload.clone())).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("total context"),
        "{body}"
    );
    // The same prompt fits when the budget leaves room, so the check is not a blanket rejection.
    let mut fitting = payload;
    fitting["max_tokens"] = json!(2);
    let (status, body) = call(app, "/v1/completions", Some(fitting)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn malformed_and_oversized_bodies_use_the_compatibility_error_envelope() {
    let (handle, assets) = fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    for (path, body, expected) in [
        ("/v1/chat/completions", "{".into(), StatusCode::BAD_REQUEST),
        (
            "/v1/completions",
            " ".repeat(2 * 1024 * 1024 + 1),
            StatusCode::PAYLOAD_TOO_LARGE,
        ),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), expected);
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let error: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(error["error"]["type"], "invalid_request_error");
    }
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn large_inline_image_reaches_media_validation() {
    let (handle, assets) = fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let url = format!(
        "data:image/png;base64,{}",
        "A".repeat(MAX_REQUEST_BODY_BYTES)
    );
    let (status, body) = call(
        app,
        "/v1/chat/completions",
        Some(json!({
            "model":"1",
            "messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":url}}]}],
            "max_tokens":1
        })),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    assert_eq!(body["error"]["message"], "this deployment is text-only");
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn the_served_name_addresses_the_deployment() {
    let (handle, assets) = fixture_with(RuntimeConfig {
        served_model_name: Some("qwen3-8-27b".into()),
        ..Default::default()
    });
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let (status, models) = call(app.clone(), "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(models["data"][0]["id"], "qwen3-8-27b");
    // The internal identity is not addressable once a deployment name is configured.
    let prompt = "hello world system assistant token8 token13";
    let (status, _) = call(
        app.clone(),
        "/v1/completions",
        Some(json!({"model":"1", "prompt":prompt, "max_tokens":2})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, body) = call(
        app,
        "/v1/completions",
        Some(json!({"model":"qwen3-8-27b", "prompt":prompt, "max_tokens":2})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn streaming_completions_agree_with_the_complete_reply() {
    let (handle, assets) = streaming_fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let payload = json!({
        "model":"1", "prompt":"hello world system assistant token8 token13", "max_tokens":5
    });
    let (status, complete) = call(app.clone(), "/v1/completions", Some(payload.clone())).await;
    assert_eq!(status, StatusCode::OK, "{complete}");
    let mut streamed = payload;
    streamed["stream"] = json!(true);
    let (status, body) = call_stream(app, "/v1/completions", streamed).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let chunks = stream_data(&body);
    assert_eq!(
        chunks.last(),
        Some(&Value::String("[DONE]".into())),
        "{chunks:?}"
    );
    let text: String = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(text, complete["choices"][0]["text"]);
    assert_eq!(chunks[0]["object"], "text_completion");
    // The finish reason is published once, immediately before the terminator.
    assert_eq!(
        chunks[chunks.len() - 2]["choices"][0]["finish_reason"],
        complete["choices"][0]["finish_reason"]
    );
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn streaming_chat_publishes_role_content_and_finish_in_order() {
    let (handle, assets) = streaming_fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let payload = json!({
        "model":"1", "messages":[{"role":"user","content":"hello"}],
        "max_completion_tokens":4, "stream":true
    });
    let (status, body) = call_stream(app, "/v1/chat/completions", payload).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let chunks = stream_data(&body);
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(chunks[0]["object"], "chat.completion.chunk");
    let content: String = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert!(!content.is_empty(), "{chunks:?}");
    assert_eq!(
        chunks[chunks.len() - 2]["choices"][0]["finish_reason"],
        "length"
    );
    // No content delta may arrive after the finish reason.
    let finish = chunks.len() - 2;
    assert!(
        chunks[..finish]
            .iter()
            .all(|chunk| chunk["choices"][0]["finish_reason"].is_null())
    );
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_streamed_reply_reports_usage_only_when_asked() {
    let (handle, assets) = streaming_fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let base = json!({
        "model":"1", "messages":[{"role":"user","content":"hello"}],
        "max_completion_tokens":2, "stream":true
    });
    let (_, plain) = call_stream(app.clone(), "/v1/chat/completions", base.clone()).await;
    assert!(
        stream_data(&plain)
            .iter()
            .all(|chunk| chunk["usage"].is_null()),
        "{plain}"
    );
    let mut asked = base;
    asked["stream_options"] = json!({"include_usage": true});
    let (_, with_usage) = call_stream(app, "/v1/chat/completions", asked).await;
    let chunks = stream_data(&with_usage);
    let usage = &chunks[chunks.len() - 2];
    assert_eq!(
        usage["choices"].as_array().unwrap().len(),
        0,
        "{with_usage}"
    );
    // The prompt was tokenized to four tokens by the byte-level fixture.
    assert!(usage["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
    assert_eq!(usage["usage"]["completion_tokens"], 2);
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_package_without_a_streamable_decoder_refuses_streaming() {
    // The plain fixture joins tokens with a separator, so a partial decode would not match.
    let (handle, assets) = fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let payload = json!({
        "model":"1", "messages":[{"role":"user","content":"hello"}],
        "max_completion_tokens":2, "stream":true
    });
    let (status, body) = call(app, "/v1/chat/completions", Some(payload)).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn stream_options_without_streaming_are_rejected() {
    let (handle, assets) = fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let payload = json!({
        "model":"1", "messages":[{"role":"user","content":"hello"}],
        "max_completion_tokens":2, "stream_options":{"include_usage":true}
    });
    let (status, body) = call(app, "/v1/chat/completions", Some(payload)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_long_chat_history_is_rejected_by_the_prompt_budget() {
    let (handle, assets) = fixture_with(RuntimeConfig {
        // A single short message fits; a many-turn history does not.
        max_model_len: Some(24),
        ..Default::default()
    });
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let short = json!({
        "model":"1", "messages":[{"role":"user","content":"hello world"}], "max_tokens":2
    });
    let (status, body) = call(app.clone(), "/v1/chat/completions", Some(short)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    // Tool definitions and a full round both add to the encoded prompt, so extra turns consume
    // the same budget a longer prompt would.
    let mut messages = vec![json!({"role":"user","content":"hello world system"})];
    for _ in 0..8 {
        messages.push(json!({"role":"assistant","content":"token8 token13 hello world"}));
        messages.push(json!({"role":"user","content":"token8 token13 hello world"}));
    }
    let long = json!({"model":"1", "messages":messages, "max_tokens":2});
    let (status, body) = call(app, "/v1/chat/completions", Some(long)).await;
    // An oversized prompt is a capacity rejection, not a silent truncation.
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_disconnected_stream_is_cancelled_and_freed() {
    let (handle, assets) = streaming_fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let payload = json!({
        "model":"1", "messages":[{"role":"user","content":"hello"}],
        "max_completion_tokens":8, "stream":true
    });
    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(payload.to_string()))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    // Dropping the body closes the stream while the engine is still generating.
    drop(response);
    timeout(Duration::from_secs(10), async {
        loop {
            if handle.inspect().await.unwrap().active_requests == 0 {
                break;
            }
            sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(handle.inspect().await.unwrap().state.allocated_pages, 0);
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn tool_history_without_new_tools_returns_a_normal_completion() {
    let (handle, assets) = fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    // The client declares a tool, returns the result of the call it received, and the model
    // continues in the same conversation.
    let payload = json!({
        "model":"1",
        "messages":[
            {"role":"user","content":"what is the weather?"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_1","type":"function",
                 "function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}
            ]},
            {"role":"tool","content":"{\"temp_c\":21}","tool_call_id":"call_1"}
        ],
        "max_completion_tokens":3
    });
    let (status, body) = call(app, "/v1/chat/completions", Some(payload)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(
        body["choices"][0]["message"]["content"].is_string(),
        "{body}"
    );
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn auto_tools_require_a_package_bound_output_dialect() {
    let (handle, assets) = fixture();
    assert!(!assets.supports_tool_calls());
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let payload = json!({"model":"fixture", "messages":[{"role":"user","content":"hi"}],
        "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]});
    let model = handle.inspect().await.unwrap().model_name;
    let mut payload = payload;
    payload["model"] = json!(model);
    let (status, _) = call(app, "/v1/chat/completions", Some(payload)).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn retrieve_model_matches_list_and_rejects_unknown_names() {
    let (handle, assets) = fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let (_, list) = call(app.clone(), "/v1/models", None).await;
    let (status, model) = call(app.clone(), "/v1/models/1", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(model, list["data"][0]);
    let (status, error) = call(app, "/v1/models/missing", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(error["error"]["code"], "model_not_found");
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn completion_stream_uses_sdk_choice_schema_and_reports_usage() {
    let (handle, assets) = streaming_fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let payload = json!({"model":"1", "prompt":"hello", "max_tokens":2,
        "stream":true, "stream_options":{"include_usage":true}});
    let (status, body) = call_stream(app, "/v1/completions", payload).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let chunks = stream_data(&body);
    for chunk in &chunks[..chunks.len() - 2] {
        assert!(chunk["choices"][0]["text"].is_string(), "{chunk}");
        assert!(chunk["choices"][0].get("delta").is_none());
        assert!(chunk.get("usage").unwrap().is_null());
    }
    let usage = &chunks[chunks.len() - 2];
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["completion_tokens"], 2);
    assert_eq!(chunks.last().unwrap(), "[DONE]");
    handle.shutdown().await.unwrap();
}

/// Assert one rejected request's status and the parameter and reason it reports.
async fn assert_rejected(
    app: Router,
    path: &str,
    payload: Value,
    expected: StatusCode,
    param: &str,
    needle: &str,
) {
    let (status, body) = call(app, path, Some(payload.clone())).await;
    assert_eq!(status, expected, "{payload}: {body}");
    assert_eq!(body["error"]["param"], param, "{payload}: {body}");
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(message.contains(needle), "{payload}: {body}");
}

#[tokio::test]
async fn completion_parameters_name_the_field_and_the_reason() {
    let (handle, assets) = fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let prompt = "hello world system assistant token8 token13";
    let cases = [
        (
            json!({"model":"1","prompt":prompt,"max_tokens":0}),
            StatusCode::BAD_REQUEST,
            "max_tokens",
            "at least 1",
        ),
        (
            json!({"model":"1","prompt":prompt,"temperature":3.5}),
            StatusCode::BAD_REQUEST,
            "temperature",
            "between 0 and 2",
        ),
        (
            json!({"model":"1","prompt":prompt,"top_p":-1.0}),
            StatusCode::BAD_REQUEST,
            "top_p",
            "between 0 and 1",
        ),
        (
            json!({"model":"1","prompt":prompt,"stream_options":{"include_usage":true}}),
            StatusCode::BAD_REQUEST,
            "stream_options",
            "stream=true",
        ),
        (
            json!({"model":"1","prompt":"","max_tokens":1}),
            StatusCode::BAD_REQUEST,
            "prompt",
            "nonempty",
        ),
        (
            json!({"model":"1","messages":[{"role":"user","content":"hi"}]}),
            StatusCode::BAD_REQUEST,
            "messages",
            "completions route",
        ),
        (
            json!({"model":"1","prompt":prompt,"n":2}),
            StatusCode::NOT_IMPLEMENTED,
            "n",
            "only n=1",
        ),
    ];
    for (payload, expected, param, needle) in cases {
        assert_rejected(
            app.clone(),
            "/v1/completions",
            payload,
            expected,
            param,
            needle,
        )
        .await;
    }
    assert_eq!(handle.inspect().await.unwrap().active_requests, 0);
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn chat_parameters_name_the_field_and_the_reason() {
    let (handle, assets) = fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let messages = json!([{"role": "user", "content": "hi"}]);
    let prompt = "hello world system assistant token8 token13";
    let cases = [
        (
            json!({"model":"1","messages":messages,"prompt_cache_key":"x".repeat(MAX_CACHE_KEY_BYTES + 1)}),
            StatusCode::BAD_REQUEST,
            "prompt_cache_key",
            "at most 256 bytes",
        ),
        (
            json!({"model":"1","prompt":prompt}),
            StatusCode::BAD_REQUEST,
            "prompt",
            "chat route",
        ),
        (
            json!({"model":"1","messages":[]}),
            StatusCode::BAD_REQUEST,
            "messages",
            "at least one",
        ),
        (
            json!({"model":"1","messages":[{"role":"guest","content":"hi"}]}),
            StatusCode::BAD_REQUEST,
            "messages[0].role",
            "one of",
        ),
        (
            json!({"model":"1","messages":messages,"max_tokens":4,"max_completion_tokens":4}),
            StatusCode::BAD_REQUEST,
            "max_tokens",
            "only one",
        ),
        (
            json!({"model":"1","messages":messages,"max_completion_tokens":0}),
            StatusCode::BAD_REQUEST,
            "max_completion_tokens",
            "at least 1",
        ),
        (
            json!({"model":"1","messages":messages,"tool_choice":3}),
            StatusCode::BAD_REQUEST,
            "tool_choice",
            "tool choice mode string",
        ),
        (
            json!({"model":"1","messages":messages,"mm_processor_kwargs":{"bogus":1}}),
            StatusCode::BAD_REQUEST,
            "mm_processor_kwargs.bogus",
            "unknown field",
        ),
        (
            json!({"model":"1","messages":messages,"bogus":true}),
            StatusCode::BAD_REQUEST,
            "bogus",
            "unknown field",
        ),
    ];
    for (payload, expected, param, needle) in cases {
        assert_rejected(
            app.clone(),
            "/v1/chat/completions",
            payload,
            expected,
            param,
            needle,
        )
        .await;
    }
    assert_eq!(handle.inspect().await.unwrap().active_requests, 0);
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn parameter_codes_distinguish_unknown_missing_and_invalid_values() {
    let (handle, assets) = fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let messages = json!([{"role": "user", "content": "hi"}]);
    let cases = [
        (
            json!({"model":"1","messages":messages,"bogus":true}),
            "unknown_parameter",
            "bogus",
        ),
        (
            json!({"messages":messages}),
            "missing_required_parameter",
            "model",
        ),
        (
            json!({"model":"1","messages":messages,"temperature":3.5}),
            "invalid_value",
            "temperature",
        ),
    ];
    for (payload, code, param) in cases {
        let (status, body) = call(app.clone(), "/v1/chat/completions", Some(payload.clone())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{payload}: {body}");
        assert_eq!(body["error"]["code"], code, "{payload}: {body}");
        assert_eq!(body["error"]["param"], param, "{payload}: {body}");
    }
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn embeddings_reject_unknown_and_missing_fields() {
    let (handle, assets) = fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let (status, body) = call(
        app.clone(),
        "/v1/embeddings",
        Some(json!({"model":"1","input":"hi","bogus":true})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["param"], "bogus", "{body}");
    assert_eq!(body["error"]["code"], "unknown_parameter", "{body}");

    let (status, body) = call(
        app.clone(),
        "/v1/embeddings",
        Some(json!({
            "model":"1",
            "messages":[{"role":"user","content":[
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA","bogus":1}}
            ]}]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body["error"]["param"], "messages[0].content[0].bogus",
        "{body}"
    );
    assert_eq!(body["error"]["code"], "unknown_parameter", "{body}");

    let (status, body) = call(
        app.clone(),
        "/v1/embeddings",
        Some(json!({"model":"1","input":3})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["param"], "input", "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("a string, a list of strings")),
        "{body}"
    );

    let (status, body) = call(app, "/v1/embeddings", Some(json!({"model":"1"}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["param"], "input", "{body}");
    assert_eq!(
        body["error"]["code"], "missing_required_parameter",
        "{body}"
    );
    handle.shutdown().await.unwrap();
}

mod strict_tools;

#[tokio::test]
async fn image_parts_are_rejected_on_a_text_only_deployment() {
    let (handle, assets) = fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    let (status, body) = call(
        app,
        "/v1/chat/completions",
        Some(json!({
            "model":"1",
            "messages":[{"role":"user","content":[
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}
            ]}],
            "max_tokens":2
        })),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    assert_eq!(body["error"]["code"], "unsupported_feature");
    assert_eq!(handle.inspect().await.unwrap().active_requests, 0);
    handle.shutdown().await.unwrap();
}

#[tokio::test]
async fn public_chat_rejects_server_local_media_paths() {
    let (handle, assets) = fixture();
    let app = FrontdoorServer::new(handle.clone())
        .with_text(assets)
        .into_router();
    for url in ["file:///etc/passwd", "/etc/passwd"] {
        let (status, body) = call(
            app.clone(),
            "/v1/chat/completions",
            Some(json!({
                "model":"1",
                "messages":[{"role":"user","content":[
                    {"type":"image_url","image_url":{"url":url}}
                ]}],
                "max_tokens":2
            })),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{url}: {body}");
        assert_eq!(body["error"]["code"], "unsupported_feature");
    }
    assert_eq!(handle.inspect().await.unwrap().active_requests, 0);
    handle.shutdown().await.unwrap();
}

mod decisions;
