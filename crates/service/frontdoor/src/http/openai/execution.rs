use super::error::RequestError;
use super::ids;
use super::request::{OpaqueJson, RequestedOutput};
use super::{ApiResult, GenerationRequest, TextState, ToolPolicy};
use crate::constants::TOKEN_STAGING_BYTES;
use crate::cpu::CpuContext;
use crate::media::{MediaIngest, MediaRequest, ResolvedMedia};
use axum::http::HeaderMap;
use infer_core::{Error, ErrorCode, FinishReason, RequestId, SessionId};
use infer_ir::{CanonicalRequest, FinishedState, RequestInput, Workload, WorkloadOutput};
use infer_observe::trace::TraceContext;
use infer_runtime::{CompletedRequest, EngineOutput, ResolvedLengthLimits};
use serde::Serialize;
use std::mem::take;
use std::result::Result as StdResult;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;
use std::{
    collections::BTreeMap,
    sync::Arc,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};
use tokio::sync::mpsc;

/// One admitted generation, shared by the complete and the streamed reply so both are produced
/// from exactly the same validation, limits and preparation.
pub(super) struct Prepared {
    pub(super) request: RequestId,
    pub(super) receiver: mpsc::Receiver<infer_core::Result<EngineOutput>>,
    pub(super) prompt_tokens: Arc<AtomicUsize>,
    pub(super) model_name: String,
    pub(super) created: u64,
    /// Effective sampling values after package defaults, mode presets and request overrides.
    pub(super) temperature: f32,
    pub(super) top_p: f32,
    pub(super) chat: bool,
    pub(super) policy: ToolPolicy,
    /// Whether the reply may carry reasoning to split out; see `TextAssets::may_reason`.
    pub(super) enable_thinking: bool,
    pub(super) reasoning_open: Arc<AtomicBool>,
    pub(super) dialect: infer_model_input::ToolDialect,
}

/// Everything the preparation closure needs to encode one request.
struct Encoding {
    constraint: Option<infer_model_input::ToolConstraints>,
    vocabulary: usize,
    assets: Arc<infer_model_input::TextAssets>,
    messages: Option<Vec<infer_model_input::ChatMessage>>,
    media_requests: Vec<MediaRequest>,
    media: Option<Arc<MediaIngest>>,
    image_options: Option<crate::ImageProcessingOptions>,
    prompt: Option<String>,
    tools: Option<OpaqueJson>,
    enable_thinking: Option<bool>,
    reasoning_open: Arc<AtomicBool>,
    count: Arc<AtomicUsize>,
    id: RequestId,
    model: infer_core::ModelId,
    session: Option<SessionId>,
    output: RequestedOutput,
    limits: ResolvedLengthLimits,
    sampling: infer_ir::Sampling,
}

impl Encoding {
    /// Encode the prompt and describe the workload to run over it.
    fn encode(
        self,
        context: &CpuContext,
        downloads: Vec<ResolvedMedia>,
    ) -> infer_core::Result<(CanonicalRequest, Option<infer_spi::ConstraintHandle>)> {
        context.check()?;
        let chat = self.messages.is_some();
        // A turn of a tool-using conversation is very likely continued by its next turn.
        let tool_turn = self.tools.is_some()
            || self.messages.as_ref().is_some_and(|messages| {
                messages
                    .iter()
                    .any(|message| message.role == "tool" || !message.tool_calls.is_empty())
            });
        let (tokens, media) = if let Some(messages) = self.messages {
            let rendered = self.assets.render_chat(
                &messages,
                &infer_model_input::ChatOptions {
                    enable_thinking: self.enable_thinking,
                    tools: self.tools.as_ref().map(|tools| tools.0.clone()),
                    ..Default::default()
                },
            )?;
            self.reasoning_open.store(
                self.enable_thinking != Some(false)
                    && infer_model_input::OutputStreamParser::prompt_opens_reasoning(&rendered),
                Ordering::Release,
            );
            if self.media_requests.is_empty() {
                (self.assets.encode(&rendered, false)?, Vec::new())
            } else {
                let media = self
                    .media
                    .as_ref()
                    .ok_or_else(|| Error::unsupported("this deployment is text-only"))?;
                let (tokens, inputs) = media.prepare_resolved(
                    &self.assets,
                    &rendered,
                    &self.media_requests,
                    downloads,
                    self.image_options.as_ref(),
                    context,
                )?;
                (tokens, inputs)
            }
        } else {
            (
                self.assets
                    .encode(self.prompt.as_deref().unwrap_or_default(), true)?,
                Vec::new(),
            )
        };
        self.count.store(tokens.len(), Ordering::Relaxed);
        let max_new_tokens = match self.output {
            RequestedOutput::Explicit(budget) => budget,
            RequestedOutput::Default(budget) => {
                budget.min(self.limits.remaining_output(tokens.len())?)
            }
        };
        let constraint = self
            .constraint
            .as_ref()
            .map(|spec| {
                let open = self.reasoning_open.load(Ordering::Acquire);
                self.assets.tool_constraint(
                    spec,
                    &self.sampling,
                    open || self.assets.may_reason(self.enable_thinking),
                    open,
                    self.vocabulary,
                )
            })
            .transpose()?;
        context.check()?;
        let prefix_boundary = if chat {
            let opening = self.assets.generation_prompt_tokens(self.enable_thinking);
            conversation_breakpoint(tokens.len(), opening)
        } else {
            None
        };
        let on_finish = if chat && (tool_turn || self.session.is_some()) {
            FinishedState::PublishPrefix
        } else {
            FinishedState::Release
        };
        Ok((
            CanonicalRequest {
                id: self.id,
                model: self.model,
                session: self.session,
                input: RequestInput::Sequence {
                    tokens: tokens.into(),
                    media,
                },
                workload: Workload::Generate { max_new_tokens },
                qos: infer_ir::Qos::default(),
                sampling: self.sampling,
                prefix_boundary,
                on_finish,
                extensions: BTreeMap::new(),
            },
            constraint,
        ))
    }
}

/// Where a chat prompt of `tokens` tokens should leave a reusable snapshot: after its last message,
/// so the next turn of the conversation (these messages, the reply, and new input) recomputes only
/// the reply and the new input. The `opening` tokens that follow it only open the reply; the next
/// turn may render them differently. The engine rounds the position down to a page and keeps the snapshot only while the
/// prefix cache has room, so a conversation that never continues costs one snapshot publish.
///
/// Media prompts qualify too: their prefix keys carry each item's content identity, so a snapshot
/// never serves a prompt whose media differ.
fn conversation_breakpoint(tokens: usize, opening: usize) -> Option<usize> {
    // The boundary must fall strictly inside the prompt.
    tokens
        .checked_sub(opening.max(1))
        .filter(|boundary| *boundary > 0)
}

/// Parse and validate chat media before an identity is consumed.
fn chat_media(
    state: &TextState,
    request: &mut GenerationRequest,
    chat: bool,
) -> StdResult<
    (
        Option<Vec<infer_model_input::ChatMessage>>,
        Vec<MediaRequest>,
    ),
    RequestError,
> {
    let (messages, media) = if chat {
        let (messages, media) = request.chat_messages()?;
        (Some(messages), media)
    } else {
        (None, Vec::new())
    };
    if !media.is_empty() && state.media.is_none() {
        return Err(RequestError::unsupported(
            "messages",
            "this deployment is text-only",
        ));
    }
    if let Some(first) = media.first() {
        if media
            .iter()
            .any(|request| request.modality != first.modality)
        {
            return Err(RequestError::unsupported(
                "messages",
                "mixed media modalities in one prompt are not supported",
            ));
        }
        if let Some(service) = &state.media {
            service.limits().check(&first.modality, media.len())?;
        }
    }
    Ok((messages, media))
}

/// Validate, price and submit one generation.
///
/// # Errors
/// Returns a parameter, capacity or model-resolution error before a request identity is consumed.
pub(super) async fn prepare(
    state: &TextState,
    headers: &HeaderMap,
    request: GenerationRequest,
    chat: bool,
) -> ApiResult<Prepared> {
    let requested = request.validate(chat)?;
    let mut policy = request.tool_policy(chat)?;
    validate_capabilities(state, &request, &policy)?;
    let inspection = state.handle.inspect().await?;
    let limits = inspection.lengths;
    // An explicit budget over the service cap is a parameter error; an omitted budget is only
    // lowered by the cap. Neither silently truncates the prompt.
    if let RequestedOutput::Explicit(tokens) = requested
        && tokens > limits.output_cap
    {
        let param = if request.max_completion_tokens.is_some() {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        return Err(RequestError::value(
            param,
            format!("at most {} tokens", limits.output_cap),
            tokens,
        )
        .into());
    }
    let (RequestedOutput::Explicit(budget) | RequestedOutput::Default(budget)) = requested;
    let bytes = request
        .preparation_bytes(budget.min(limits.output_cap))?
        .checked_add(if policy.constraint().is_some() {
            infer_model_input::CONSTRAINT_REQUEST_BYTES
        } else {
            0
        })
        .ok_or_else(|| Error::invalid("constraint preparation budget overflow"))?;
    // Move inline media out of the wire history on a CPU worker before consuming an identity.
    let (mut request, messages, media_requests) =
        prepare_media_on_cpu(state, request, chat, bytes).await?;
    if request.model != inspection.model_name {
        return Err(Error::new(ErrorCode::NotFound, "model is not served; see /v1/models").into());
    }
    let model = inspection.model;
    let prompt = request.prompt.take();
    let tools = policy.take_template();
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| Error::new(ErrorCode::Backend, e.to_string()))?
        .as_secs();
    let prompt_tokens = Arc::new(AtomicUsize::new(0));
    let count = prompt_tokens.clone();
    let reasoning_open = Arc::new(AtomicBool::new(false));
    let assets = state.assets.clone();
    let resolved = resolve_generation(&assets, &request, chat)?;
    let enable_thinking = resolved.enable_thinking;
    let temperature = resolved.sampling.temperature;
    let top_p = resolved.sampling.top_p;
    let id = state.handle.allocate_request_id()?;
    let session = ids::prompt_cache_session(request.prompt_cache_key.as_deref());
    // Which layer produced each effective sampling parameter is the difference between two
    // apparently identical baselines, so it is recorded per request rather than inferred.
    tracing::debug!(
        target: "infer::openai",
        request = id.get(),
        sources = ?resolved.sources,
        "resolved sampling parameters"
    );
    // Boxed: it lives across the submission and would otherwise size the whole request future.
    let encoding = Box::new(Encoding {
        constraint: policy.take_constraint(),
        vocabulary: state.handle.vocabulary(),
        assets,
        messages,
        media_requests,
        media: state.media.clone(),
        image_options: request.mm_processor_kwargs.take(),
        prompt,
        tools,
        enable_thinking,
        reasoning_open: reasoning_open.clone(),
        count,
        id,
        model,
        session,
        output: requested,
        limits,
        sampling: resolved.sampling,
    });
    let trace = super::super::trace_parent(headers);
    let receiver = submit_encoding(state, id, bytes, trace, encoding).await?;
    Ok(Prepared {
        request: id,
        receiver,
        prompt_tokens,
        model_name: inspection.model_name.clone(),
        created,
        temperature,
        top_p,
        chat,
        policy,
        enable_thinking: state.assets.may_reason(enable_thinking),
        reasoning_open,
        dialect: state.assets.tool_dialect(),
    })
}

fn resolve_generation(
    assets: &infer_model_input::TextAssets,
    request: &GenerationRequest,
    chat: bool,
) -> infer_core::Result<infer_model_input::ResolvedGeneration> {
    let overrides = infer_model_input::SamplingOverrides {
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        min_p: request.min_p,
        presence_penalty: request.presence_penalty,
        repetition_penalty: request.repetition_penalty,
        seed: request.seed,
        enable_thinking: request.thinking(),
        ..Default::default()
    };
    if chat {
        assets.resolve_chat_generation(&overrides)
    } else {
        assets.generation.resolve(&overrides)
    }
}

async fn prepare_media_on_cpu(
    state: &TextState,
    mut request: GenerationRequest,
    chat: bool,
    bytes: usize,
) -> StdResult<
    (
        GenerationRequest,
        Option<Vec<infer_model_input::ChatMessage>>,
        Vec<MediaRequest>,
    ),
    RequestError,
> {
    if !chat {
        return Ok((request, None, Vec::new()));
    }
    let state_for_work = state.clone();
    // The pool reports its own deadline and cancellation failures as `infer_core::Error`; the
    // closure therefore returns the body rejection nested inside the pool's success value.
    state
        .handle
        .cpu_pool()
        .run(bytes, move |context| {
            context.check()?;
            Ok(chat_media(&state_for_work, &mut request, true)
                .map(|(messages, media)| (request, messages, media)))
        })
        .await?
}

async fn submit_encoding(
    state: &TextState,
    id: RequestId,
    bytes: usize,
    trace: Option<TraceContext>,
    encoding: Box<Encoding>,
) -> infer_core::Result<mpsc::Receiver<infer_core::Result<EngineOutput>>> {
    if encoding.media_requests.is_empty() {
        return state
            .handle
            .submit_constrained_preparing(id, bytes, trace, None, move |context| {
                encoding.encode(context, Vec::new())
            })
            .await;
    }
    let pool = state.handle.cpu_pool();
    let source = async move {
        let mut encoding = encoding;
        let requests = take(&mut encoding.media_requests);
        let media = encoding
            .media
            .as_ref()
            .ok_or_else(|| Error::unsupported("this deployment is text-only"))?;
        let (requests, downloads) = media.resolve(requests, &pool).await?;
        encoding.media_requests = requests;
        let retained = downloads.iter().try_fold(0usize, |total, value| {
            total
                .checked_add(value.retained_bytes()?)
                .ok_or_else(|| Error::invalid("media download size overflow"))
        })?;
        Ok(((encoding, downloads), retained))
    };
    state
        .handle
        .submit_with_source(
            id,
            bytes,
            trace,
            source,
            move |context, (encoding, downloads)| encoding.encode(context, downloads),
        )
        .await
}

#[derive(Serialize)]
pub(super) struct PromptTokensDetails {
    cached_tokens: usize,
}

#[derive(Serialize)]
pub(super) struct CompletionUsage {
    #[serde(rename = "prompt_tokens")]
    prompt: usize,
    #[serde(rename = "completion_tokens")]
    completion: usize,
    #[serde(rename = "total_tokens")]
    total: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_tokens_details: Option<PromptTokensDetails>,
}

impl CompletionUsage {
    pub(super) const fn new(prompt: usize, completion: usize, cached_tokens: usize) -> Self {
        let prompt_tokens_details = if cached_tokens > 0 {
            Some(PromptTokensDetails { cached_tokens })
        } else {
            None
        };
        Self {
            prompt,
            completion,
            total: prompt + completion,
            prompt_tokens_details,
        }
    }
}

#[derive(Serialize)]
pub(super) struct ChatFunctionCall {
    name: String,
    arguments: String,
}

#[derive(Serialize)]
pub(super) struct ChatToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: ChatFunctionCall,
}

#[derive(Serialize)]
pub(super) struct ChatMessage {
    role: &'static str,
    content: Option<String>,
    refusal: Option<()>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<ChatToolCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
}

#[derive(Serialize)]
pub(super) struct ChatChoice {
    index: usize,
    message: ChatMessage,
    finish_reason: &'static str,
    logprobs: Option<()>,
}

#[derive(Serialize)]
pub(super) struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: CompletionUsage,
}

#[derive(Serialize)]
pub(super) struct TextChoice {
    index: usize,
    text: String,
    finish_reason: &'static str,
    logprobs: Option<()>,
}

#[derive(Serialize)]
pub(super) struct TextCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<TextChoice>,
    usage: CompletionUsage,
}

/// One complete Chat Completions or Completions response.
#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum CompletionResponse {
    Chat(ChatCompletionResponse),
    Text(TextCompletionResponse),
}

/// # Errors
/// Returns a validation, capacity or backend error.
pub(super) async fn generate(
    state: TextState,
    headers: HeaderMap,
    request: GenerationRequest,
    chat: bool,
) -> ApiResult<CompletionResponse> {
    let mut prepared = prepare(&state, &headers, request, chat).await?;
    while let Some(event) = prepared.receiver.recv().await {
        if let EngineOutput::Finished(result) = event? {
            return response(
                &state,
                result,
                prepared.prompt_tokens.load(Ordering::Relaxed),
                &prepared.model_name,
                prepared.created,
                prepared.chat,
                &prepared.policy,
                prepared.enable_thinking,
                prepared.reasoning_open.load(Ordering::Acquire),
            )
            .await;
        }
    }
    Err(Error::new(
        ErrorCode::Backend,
        "request stream closed before completion",
    )
    .into())
}
#[expect(
    clippy::too_many_arguments,
    reason = "The response assembles one protocol object from the request context it was generated under"
)]
async fn response(
    state: &TextState,
    result: CompletedRequest,
    prompt_tokens: usize,
    model: &str,
    created: u64,
    chat: bool,
    policy: &ToolPolicy,
    enable_thinking: bool,
    reasoning_open: bool,
) -> ApiResult<CompletionResponse> {
    let reason = finish_reason(&result.reason)?;
    let Some(WorkloadOutput::Tokens(tokens)) = result.output else {
        return Err(Error::invariant("generation completed without tokens").into());
    };
    let completion_tokens = tokens.len();
    tracing::debug!(target: "infer::openai", request = result.request.get(), ?tokens, "generated completion token ids");
    let assets = state.assets.clone();
    let text = state
        .delivery
        .run(
            tokens.len().saturating_mul(TOKEN_STAGING_BYTES),
            move |_| {
                if chat {
                    assets.decode_reply(&tokens)
                } else {
                    assets.decode(&tokens, true)
                }
            },
        )
        .await?;
    // Text is only split when the request could have produced a structured region: a declared
    // tool set for calls, or thinking mode for reasoning. Otherwise the decoded text is the
    // content, exactly as before.
    let usage = CompletionUsage::new(
        prompt_tokens,
        completion_tokens,
        result.measurement.cached_tokens,
    );
    if chat {
        let choice = chat_choice(
            &text,
            state.assets.tool_dialect(),
            policy,
            enable_thinking,
            reason,
            reasoning_open,
        )?;
        Ok(CompletionResponse::Chat(ChatCompletionResponse {
            id: format!("chatcmpl-{}", result.request),
            object: "chat.completion",
            created,
            model: model.to_string(),
            choices: vec![choice],
            usage,
        }))
    } else {
        Ok(CompletionResponse::Text(TextCompletionResponse {
            id: format!("cmpl-{}", result.request),
            object: "text_completion",
            created,
            model: model.to_string(),
            choices: vec![TextChoice {
                index: 0,
                text,
                finish_reason: reason,
                logprobs: None,
            }],
            usage,
        }))
    }
}

/// Split a decoded completion into text, reasoning and calls in the package dialect.
///
/// # Errors
/// Returns an invalid-input error when the response must be parsed but its generated region does
/// not decode in the package dialect.
pub(super) fn parse_reply(
    text: &str,
    dialect: infer_model_input::ToolDialect,
    policy: &ToolPolicy,
    enable_thinking: bool,
    reasoning_open: bool,
) -> infer_core::Result<infer_model_input::ParsedOutput> {
    // A dialect that marks its regions with special tokens is always parsed: unparsed, its
    // markers would reach the content.
    if policy.parses() || enable_thinking || reasoning_open || dialect.keeps_special_tokens() {
        let mut parser =
            infer_model_input::OutputStreamParser::new(dialect, policy.declared().cloned())
                .with_tools(policy.parses())
                .with_open_reasoning(reasoning_open);
        let mut events = parser.feed(text)?;
        events.extend(parser.finish()?);
        Ok(infer_model_input::assemble(events, parser.truncated()))
    } else {
        Ok(infer_model_input::ParsedOutput {
            content: text.to_string(),
            ..Default::default()
        })
    }
}

/// Assemble one chat choice from a decoded completion.
///
/// # Errors
/// Returns an invalid-input error when the response must be parsed but its generated region does
/// not decode in the package dialect.
pub(super) fn chat_choice(
    text: &str,
    dialect: infer_model_input::ToolDialect,
    policy: &ToolPolicy,
    enable_thinking: bool,
    reason: &'static str,
    reasoning_open: bool,
) -> infer_core::Result<ChatChoice> {
    let parsed = parse_reply(text, dialect, policy, enable_thinking, reasoning_open)?;
    let reason = completion_reason(reason, parsed.truncated, parsed.has_calls())?;
    let infer_model_input::ParsedOutput {
        content,
        reasoning,
        calls,
        ..
    } = parsed;
    let tool_calls: Vec<ChatToolCall> = if policy.parses() {
        calls
            .iter()
            .map(|call| ChatToolCall {
                // Unique per call, so a later `tool` result can name it across restarts.
                id: ids::tool_call(),
                kind: "function",
                function: ChatFunctionCall {
                    name: call.name.clone(),
                    arguments: call.arguments.clone(),
                },
            })
            .collect()
    } else {
        Vec::new()
    };
    let content = if content.is_empty() && !tool_calls.is_empty() {
        None
    } else {
        Some(content)
    };
    Ok(ChatChoice {
        index: 0,
        message: ChatMessage {
            role: "assistant",
            content,
            refusal: None,
            tool_calls,
            reasoning_content: reasoning,
        },
        finish_reason: reason,
        logprobs: None,
    })
}

/// A partial structural region is successful only when the engine reported its length cap.
pub(super) fn completion_reason(
    reason: &'static str,
    truncated: bool,
    has_calls: bool,
) -> infer_core::Result<&'static str> {
    if truncated && reason != "length" {
        return Err(Error::new(
            ErrorCode::Backend,
            "model output ended inside a structured region",
        ));
    }
    Ok(if has_calls && reason != "length" {
        "tool_calls"
    } else {
        reason
    })
}

pub(super) fn finish_reason(reason: &FinishReason) -> infer_core::Result<&'static str> {
    match reason {
        FinishReason::Length => Ok("length"),
        FinishReason::Eos | FinishReason::Completed => Ok("stop"),
        FinishReason::Failed(message) => Err(Error::new(ErrorCode::Backend, message.clone())),
        FinishReason::Cancelled | FinishReason::Deadline => Err(Error::new(
            ErrorCode::Backend,
            "generation cancelled or deadline exceeded",
        )),
    }
}

fn validate_capabilities(
    state: &TextState,
    request: &GenerationRequest,
    policy: &ToolPolicy,
) -> StdResult<(), RequestError> {
    if policy.parses() && !state.assets.supports_tool_calls() {
        return Err(RequestError::unsupported(
            "tools",
            "the model template has no supported tool-call dialect",
        ));
    }
    // Streaming publishes text incrementally, so it needs a decoder that never rewrites a
    // published prefix. Packages without one are refused rather than degraded silently.
    if request.stream == Some(true) && !state.assets.supports_streaming_decode() {
        return Err(RequestError::unsupported(
            "stream",
            "streaming needs a byte-level tokenizer decoder; this package cannot publish a stable incremental decode",
        ));
    }
    Ok(())
}
