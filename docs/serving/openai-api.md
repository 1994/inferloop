# 19. OpenAI-compatible API

English | [简体中文](../zh/serving/openai-api.md)

A model with a `tokenizer.json` gets the `/v1` routes; Chat Completions also needs a chat template in the package. This chapter covers only what differs from the OpenAI specification or is specific to inferloop. For the general meaning of a field, see the OpenAI documentation.

## 19.1 Routes

| Route | Notes |
|---|---|
| `GET /v1/models`, `GET /v1/models/{model}` | One model. Its ID is the deployment name from `--served-model-name`, by default the internal ModelId as a decimal string |
| `POST /v1/chat/completions`, `POST /v1/completions` | Text generation, with SSE |
| `POST /v1/embeddings` | Models with an embedding head |
| `POST /v1/responses`, `GET` / `POST …/{id}/cancel` | A subset of Responses. Stateful features need a store; see [chapter 20](responses-and-storage.md) |
| `POST /v1/decisions` | Predicate, choice and score questions answered with the generation weights; see 19.6 |

## 19.2 Common rules

- **Unknown fields are rejected**, except in JSON that the protocol defines as opaque, such as tool schemas. Options that are known but not implemented return 501. Not supported: `stop`, `response_format`, `logprobs`, `n > 1`, built-in tools, structured output and authentication.
- **Errors** use the OpenAI envelope. `param` names the field on the wire (nested positions read `messages[0].role`). `code` is `unknown_parameter`, `missing_required_parameter`, `invalid_value` or `unsupported_feature`, or the original code for errors that are not about a field, such as a missing model or a backend failure. Status codes: 400 input, 404 model, 413 body over 2 MiB, 429 capacity, 501 not implemented, 503 backend failure.
- **Sampling defaults** resolve in three layers: the package's `generation_config.json`, then the model family's preset for the mode, then the fields of the request. Omitting the sampling parameters does not mean greedy. Chat requests stop at the `eos_token` of `tokenizer_config.json` as well as at the model's EOS.
- **Default output limit.** Chat and Responses default to 4096 tokens, and `/v1/completions` to OpenAI's 16. Both are lowered to fit `--max-output-tokens` and the context left after the prompt. The default is not the whole remaining context, because admission reserves state and host memory for the output limit, and taking it all would make concurrent requests queue. Set a limit explicitly for longer output.
- **The thinking switch** may be a top-level `enable_thinking` or `chat_template_kwargs.enable_thinking`. Giving both with different values returns 400, and other keys of `chat_template_kwargs` are rejected.
- **Length budget.** `--max-model-len` is the whole context of a sequence (prompt plus output), `--max-output-tokens` caps the output and `--max-num-seqs` caps concurrent sequences. Admission checks `P ≤ input cap`, `G ≤ output cap` and `P + G ≤ L`. An explicit output budget over the cap returns 400; a prompt is never truncated silently. The `lengths` field of `/native/v1/runtime` shows the effective values and where they came from.
- **Request IDs** come from the monotonic allocator of `RuntimeHandle`. Use `RuntimeHandle::allocate_request_id` when mixing the native and compatible APIs. Encoding and decoding run in bounded preparation and delivery pools, and inherit native admission, backpressure and cancellation on disconnect.
- **QoS.** The compatible API uses the default QoS, which has no deadline.

## 19.3 Tool calls

**History.** `tool_calls[].function.arguments` in an assistant message is raw JSON text. A `tool` message must use `tool_call_id` to name an earlier call in the same history. Duplicate IDs, unknown references and fields on the wrong role return 400. An assistant message may return the `reasoning_content` of the previous turn. It is rendered in the template's reasoning slot, so the model keeps its own reasoning and the prompt matches the tokens that were generated, which lets the prefix cache continue.

**Dialects.** Model output is parsed in the dialect bound to the template: JSON (`<tool_call>{"name":…,"arguments":{…}}</tool_call>`) or function-parameter (`<tool_call><function=F><parameter=K>v</parameter></function></tool_call>`). If the template has no supported dialect, an `auto` request with tools returns 501 before admission. Parsing rules:

- Argument values are never filled in. An unclosed block is withheld, and an undeclared name stays in `content` as text. When the function dialect lacks `</function>`, completed parameters are kept and the unclosed one is dropped, so published arguments are always valid JSON.
- If a block is still open at a normal stop, a complete response returns 503 and SSE publishes an error. If the engine stopped at the length limit, `finish_reason` stays `length` even when complete calls were produced. Callers should execute calls only when the final reason is `tool_calls`.
- Call IDs are UUIDv7 (`call_<uuid>`), identical in streaming and complete responses, and do not collide with older IDs after a restart.

**Strict constraints.** With `strict: true`, `tool_choice: "required"`, a named function or `parallel_tool_calls: false`, the CPU preparation pool compiles an llguidance grammar, and invalid candidates are masked before each token is sampled. Top-k, top-p and min-p are computed over the valid set.

- Supported schemas: object, array, string, number, integer, boolean, null, nullable type arrays, enum and nested anyOf. A strict object must set `additionalProperties: false` and list every property in `required`. `$ref`, `$defs`, patterns, numeric and length bounds and others return 501 and are never ignored.
- Resource limits: 64 KiB of tool declarations in total, schema depth 16, 256 nodes per schema, 32 MiB of host credit per request and 4096 bytes of constrained output. The shared cache holds up to 4 compiled grammars, and each request has its own matcher.
- Needs a byte-level decoder, a supported dialect in the template and the tokenizer's special EOS. Combining it with speculative decoding, and checkpointing or replaying an active matcher, are refused explicitly. Strict mode guarantees the format, not that the arguments make sense or that the right tool was chosen.

## 19.4 Streaming

- Chat and Completions send `data:` JSON chunks and end with `data: [DONE]`. `stream_options.include_usage` adds a usage chunk after the final one.
- Responses sends typed SSE: each event has an `event:` line with its name and an increasing `sequence_number`, and there is no `[DONE]`. A failure sends `error`, then `response.failed`.
- Published IDs, indexes and argument prefixes are never rewritten. Once the name is certain, the JSON dialect appends the argument bytes scanned so far; the function dialect appends a JSON field as each parameter closes. Joining the pieces of content, of reasoning and of each call's arguments gives exactly the complete response. Usage counts the tokens the engine committed.
- Thinking is taken from the request's `enable_thinking`, then the model profile, then the chat template. If neither of the first two sets it, the variable is not passed and the template's own default applies. Reasoning in the reply is separated from content either way.
- Streaming text needs a byte-level decoder; otherwise decoding in pieces would differ from decoding the whole. Packages without one return 501 for `stream=true`.

## 19.5 Responses subset

Responses shares admission, template encoding, generation constraints and output parsing with Chat. It supports `input` (a string, or message, function_call, function_call_output and reasoning items), `instructions` (a string), `max_output_tokens`, `temperature`, `top_p`, `tools` (functions), `tool_choice`, `parallel_tool_calls`, `reasoning.effort` (`none` and `minimal` turn thinking off), `metadata`, `store`, `previous_response_id` and `background`.

- Message parts may be `input_text`, `output_text`, `text` or `input_image`. Files, audio, video and `file_id` return 501.
- `reasoning_text` in a reasoning item joins the assistant turn that follows. `summary` and `encrypted_content` are accepted but do not enter the prompt.
- Output is published in the order reasoning, message, function_call. Item IDs are namespaced by the response ID (for example `msg_resp_<uuid>_<index>`) and do not collide after a restart.
- `usage.output_tokens_details.reasoning_tokens` is always 0; reasoning is already counted in `output_tokens`.
- `background=true` together with `stream=true` returns 501.
- Fields such as `user`, `safety_identifier` and `prompt_cache_key` are validated and accepted without changing behavior. `conversation`, a non-empty `include`, `prompt`, `max_tool_calls` and others return 501.

## 19.6 Decisions

`/v1/decisions` needs no separate decision model and no extra head. Each question is a read that only runs a prefill: the shared `input` comes first, then the question and its options labelled A, B, C and so on, and the prompt stops where the reply would begin, with thinking off. The engine reads the LM logits at the last position, normalizes them over the option letters and generates no token.

| Type | Options | Returns |
|---|---|---|
| `predicate` | `false` / `true` | Probability of `true` |
| `choice` | 2 to 26 values | The chosen value, the probability of each and `confidence` |
| `score` | 2 to 10 levels, low to high | The probability-weighted level, the probability of each and `confidence` |

- **The shared prefix is prefilled once.** The service sets it as the request's `prefix_boundary`. The first question publishes a snapshot there; the others restore it and prefill only their own text. `cached_tokens` reports the tokens restored. The snapshot stays in the GPU prefix cache for later requests with the same prefix.
- `confidence` is the winning option's probability over the whole vocabulary. It is not calibrated, so choose thresholds with your own labelled data.
- The reply prefix must end on a token boundary and each option letter must be a token of its own. The service probes this with the package's template and returns 501 otherwise. Image input returns 501.

## 19.7 Validation

[tools/validation/openai-tools.py](../../tools/validation/openai-tools.py) uses the OpenAI Python SDK against a running service to check `none` and `auto`, argument prefixes, usage, agreement between streaming and complete responses, and returning tool results.
