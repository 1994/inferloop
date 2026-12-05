//! A deliberately bounded subset of the `OpenAI` text generation and embedding protocol.
mod decisions;
mod embeddings;
mod error;
mod execution;
mod ids;
mod request;
mod responses;
mod stream;
#[cfg(test)]
mod tests;

use super::text::TextState;
use axum::body::Bytes;
use axum::extract::rejection::{JsonRejection, MissingJsonContentType};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, FromRequest, Path, Request, State},
    http::{HeaderMap, header::CONTENT_TYPE},
    response::{IntoResponse, Response},
    routing::get,
    routing::post,
};
use error::ApiError;
use request::{GenerationRequest, ToolPolicy};
use serde::Serialize;
use serde::de::DeserializeOwned;

type ApiResult<T> = Result<T, ApiError>;
type Payload = Result<Json<GenerationRequest>, JsonRejection>;

pub(super) fn routes() -> Router<TextState> {
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/models/{model}", get(retrieve_model))
        .route(
            "/v1/chat/completions",
            post(chat).layer(DefaultBodyLimit::disable()),
        )
        .route("/v1/completions", post(completion))
        .route(
            "/v1/embeddings",
            post(embedding).layer(DefaultBodyLimit::disable()),
        )
        .route("/v1/decisions", post(decision))
        .route("/v1/responses", post(responses::create))
        .route("/v1/responses/{id}", get(responses::retrieve))
        .route("/v1/responses/{id}/cancel", post(responses::cancel))
}

#[derive(Serialize)]
struct ModelObject {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
}

#[derive(Serialize)]
struct ModelList {
    object: &'static str,
    data: Vec<ModelObject>,
}

async fn models(State(state): State<TextState>) -> ApiResult<Json<ModelList>> {
    // The served name is configuration, not the internal model identity.
    let model = state.handle.inspect().await?.model_name;
    Ok(Json(ModelList {
        object: "list",
        data: vec![ModelObject {
            id: model,
            object: "model",
            created: 0,
            owned_by: "inference.rs",
        }],
    }))
}

async fn retrieve_model(
    State(state): State<TextState>,
    Path(model): Path<String>,
) -> ApiResult<Json<ModelObject>> {
    let served = state.handle.inspect().await?.model_name;
    if model != served {
        return Err(infer_core::Error::new(
            infer_core::ErrorCode::NotFound,
            "model is not served; see /v1/models",
        )
        .into());
    }
    Ok(Json(ModelObject {
        id: served,
        object: "model",
        created: 0,
        owned_by: "inference.rs",
    }))
}

async fn chat(
    State(state): State<TextState>,
    headers: HeaderMap,
    request: Request,
) -> ApiResult<Response> {
    let request = parse_json_body::<GenerationRequest>(&state, request).await?;
    reply(state, headers, request, true).await
}

/// Parse one JSON body on the bounded preparation pool.
///
/// Chat and Responses both carry enough text and inline media to make the parse worth moving
/// off an async worker; the content type is checked here so a missing header keeps the
/// compatibility 415 response.
async fn parse_json_body<T>(state: &TextState, request: Request) -> ApiResult<T>
where
    T: DeserializeOwned + Send + 'static,
{
    let is_json = request
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<mime::Mime>().ok())
        .is_some_and(|value| {
            value.type_() == "application"
                && (value.subtype() == "json" || value.suffix().is_some_and(|name| name == "json"))
        });
    if !is_json {
        return Err(ApiError::from(JsonRejection::from(
            MissingJsonContentType::default(),
        )));
    }
    let bytes = Bytes::from_request(request, state)
        .await
        .map_err(JsonRejection::from)
        .map_err(ApiError::from)?;
    let parsed = state
        .handle
        .cpu_pool()
        .run(bytes.len(), move |_| Ok(Json::<T>::from_bytes(&bytes)))
        .await?;
    let Json(request) = parsed.map_err(ApiError::from)?;
    Ok(request)
}

async fn completion(
    State(state): State<TextState>,
    headers: HeaderMap,
    request: Payload,
) -> ApiResult<Response> {
    let Json(request) = request.map_err(ApiError::from)?;
    reply(state, headers, request, false).await
}

async fn embedding(
    State(state): State<TextState>,
    headers: HeaderMap,
    request: Request,
) -> ApiResult<Json<embeddings::EmbeddingResponse>> {
    let request = parse_json_body::<embeddings::EmbeddingRequest>(&state, request).await?;
    embeddings::embed(state, headers, request).await.map(Json)
}

async fn decision(
    State(state): State<TextState>,
    headers: HeaderMap,
    request: Result<Json<decisions::DecisionRequest>, JsonRejection>,
) -> ApiResult<Json<decisions::DecisionResponse>> {
    let Json(request) = request.map_err(ApiError::from)?;
    decisions::decide(state, headers, request).await.map(Json)
}

/// Route one validated request to the complete or the streamed reply.
async fn reply(
    state: TextState,
    headers: HeaderMap,
    request: GenerationRequest,
    chat: bool,
) -> ApiResult<Response> {
    if request.stream == Some(true) {
        stream::stream(state, headers, request, chat).await
    } else {
        execution::generate(state, headers, request, chat)
            .await
            .map(|value| Json(value).into_response())
    }
}
