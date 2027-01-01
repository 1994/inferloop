# 第 19 章 OpenAI 兼容接口

[English](../../serving/openai-api.md) | 简体中文

模型包含 `tokenizer.json` 时，服务启用 `/v1` 兼容路由（Chat Completions 还需要包内聊天模板）。本章只写与 OpenAI 规范不同或 inferloop 特有的行为；字段的通用含义以 OpenAI 官方文档为准。

## 19.1 路由

| 路由 | 说明 |
|---|---|
| `GET /v1/models`、`GET /v1/models/{model}` | 单个模型，ID 为部署名（`--served-model-name`，默认是内部 ModelId 的十进制字符串） |
| `POST /v1/chat/completions`、`POST /v1/completions` | 文本生成，支持 SSE |
| `POST /v1/embeddings` | 带 embedding head 的模型 |
| `POST /v1/responses`，`GET` / `POST …/{id}/cancel` | Responses 子集；状态能力需要安装 store，见[第 20 章](responses-and-storage.md) |
| `POST /v1/decisions` | 用同一份生成权重回答 predicate / choice / score 问题，见 19.5 |

## 19.2 共同约定

- **未知字段一律拒绝**（工具 schema 等协议规定的不透明 JSON 除外），已知但未实现的选项返回 501。不支持的有 `stop`、`response_format`、`logprobs`、`n > 1`、内置工具、结构化输出与鉴权。
- **错误**沿用 OpenAI envelope：`param` 指出出错的线上字段（嵌套位置写成 `messages[0].role`），`code` 为 `unknown_parameter`、`missing_required_parameter`、`invalid_value`、`unsupported_feature` 之一，或模型不存在、backend 失败等非字段错误的原有码。状态码：400 输入、404 模型、413 body 超过 2 MiB、429 容量、501 未实现、503 backend 失败。
- **采样默认值**按“包内 `generation_config.json` → 模型家族的模式预设 → 请求显式字段”三层解析，省略采样参数不等于 greedy。chat 请求把 `tokenizer_config.json` 的 `eos_token` 与模型 EOS 并列作为停止条件。
- **输出上限的默认值。** Chat 与 Responses 省略上限时为 4096，`/v1/completions` 沿用 OpenAI 的 16；两者都会降到 `--max-output-tokens` 与 prompt 之后剩余的上下文以内。默认值不取整个剩余上下文，因为准入按输出上限预留状态与主机内存，取满会让并发请求排队。需要更长的输出时显式给出上限。
- **思考开关**可以写成顶层的 `enable_thinking`，也可以写成 `chat_template_kwargs.enable_thinking`；两处都给且不一致时返回 400，`chat_template_kwargs` 中的其他键被拒绝。
- **长度预算。** `--max-model-len` 是单序列总上下文（prompt + output），`--max-output-tokens` 是输出 cap，`--max-num-seqs` 是并发序列 cap；准入检查 `P ≤ input cap`、`G ≤ output cap`、`P + G ≤ L`。显式输出预算超过 cap 返回 400，不静默截短 prompt。生效值与来源从 `/native/v1/runtime` 的 `lengths` 读回。
- **请求 ID** 来自 `RuntimeHandle` 的单调分配器；混用原生接口与兼容接口时用 `RuntimeHandle::allocate_request_id`。编码与解码在有界的 preparation / delivery 池中运行，继承原生的准入、背压与断连取消。
- **QoS**：兼容接口使用默认 QoS（无 deadline）。

## 19.3 工具调用

**历史。** assistant 消息的 `tool_calls[].function.arguments` 是原始 JSON 文本；`tool` 消息必须用 `tool_call_id` 关联同一段历史中更早的调用，id 重复、关联不存在或字段放错 role 返回 400。assistant 消息可以回传上一轮的 `reasoning_content`，它按模板的 reasoning 槽位渲染，让模型保有自己的推理，也让 prompt 与上一轮实际生成的 token 一致（前缀缓存因此能接上）。

**方言。** 模型输出按模板绑定的方言解析：JSON 方言（`<tool_call>{"name":…,"arguments":{…}}</tool_call>`）与 function-parameter 方言（`<tool_call><function=F><parameter=K>v</parameter></function></tool_call>`）。模板没有受支持方言时，带工具的 `auto` 请求在准入前返回 501。解析规则：

- 不回填参数值：未闭合的块被扣留，未声明的名称留在 `content` 中作为文本。function 方言缺失 `</function>` 时保留已完成的参数、丢弃未闭合的参数，发布的参数始终是合法 JSON。
- 正常停止时仍有未闭合的块：完整返回报 503，SSE 发布错误。引擎因长度上限停止时 `finish_reason` 仍为 `length`，即使已产生完整调用，调用方应只在终末原因为 `tool_calls` 时执行。
- 调用 id 是 UUIDv7（`call_<uuid>`），流式与完整返回一致，跨重启不会撞上旧 id。

**严格约束。** `strict: true`、`tool_choice: "required"`、指定 function 或 `parallel_tool_calls: false` 时，在 CPU 准备池中编译 llguidance grammar，逐 token 在采样前屏蔽非法候选；top-k / top-p / min-p 在合法集合上计算。

- 支持的 schema：object、array、string、number、integer、boolean、null、nullable 类型数组、enum、嵌套 anyOf；严格 object 必须 `additionalProperties: false` 并在 `required` 中列出全部属性。`$ref`、`$defs`、pattern、数值 / 长度边界等返回 501，不会被忽略。
- 资源上限：工具声明合计 64 KiB、schema 深度 16、每个 schema 256 个节点、每请求 32 MiB 主机信用、受约束输出 4096 字节；共享缓存最多 4 个已编译 grammar，每个请求独立 matcher。
- 需要 byte-level decoder、模板中的受支持方言与 tokenizer 的特殊 EOS。与推测解码组合、活动 matcher 的 checkpoint / replay 都显式拒绝。严格模式保证格式，不保证参数语义或工具选择正确。

## 19.4 流式

- Chat / Completions：`data:` JSON chunk，以 `data: [DONE]` 结束；`stream_options.include_usage` 在终末 chunk 后追加 usage chunk。
- Responses：typed SSE，每个事件带同名 `event:` 行与递增 `sequence_number`，没有 `[DONE]`；失败时先发 `error` 再发 `response.failed`。
- 已发布的 id、index 与参数前缀不会回写。JSON 方言在名称确定后直接追加已扫描的参数字节；function 方言在每个参数闭合时追加对应 JSON 字段。content、reasoning 与每个调用的 arguments 分别拼接后与完整返回相同；usage 按引擎提交的 token 计数。
- thinking 的取值依次来自请求的 `enable_thinking`、模型 profile、聊天模板。前两者都没有指定时不向模板传这个变量，由模板自己的默认决定；回复中的 reasoning 仍会与 content 分开。
- 文本流式要求 byte-level decoder，否则分段解码与整体解码不一致，这类包请求 `stream=true` 返回 501。

## 19.5 Responses 子集

与 Chat 共用准入、模板编码、生成约束与输出解析。支持 `input`（字符串或 message / function_call / function_call_output / reasoning item）、`instructions`（字符串）、`max_output_tokens`、`temperature`、`top_p`、`tools`（function）、`tool_choice`、`parallel_tool_calls`、`reasoning.effort`（`none` / `minimal` 关闭 thinking）、`metadata`、`store`、`previous_response_id`、`background`。

- message part 支持 `input_text`、`output_text`、`text` 与 `input_image`；文件、音频、视频与 `file_id` 返回 501。
- reasoning item 中的 `reasoning_text` 并入随后的 assistant 轮；`summary` 与 `encrypted_content` 接受但不进入 prompt。
- 输出按 reasoning、message、function_call 的顺序发布；item id 以响应 id 为 namespace（`msg_resp_<uuid>_<index>` 等），跨重启不冲突。
- `usage.output_tokens_details.reasoning_tokens` 恒为 0（reasoning 已计入 `output_tokens`）。
- `background=true` 与 `stream=true` 同时出现返回 501。
- `user`、`safety_identifier`、`prompt_cache_key` 等字段校验后接受，不改变行为；`conversation`、非空 `include`、`prompt`、`max_tool_calls` 等返回 501。

## 19.6 决策

`/v1/decisions` 不需要单独的决策模型或额外 head。每个问题是一次只做 prefill 的读取：共享 `input` 在前，问题与按 A、B、C… 标注的选项在后，prompt 停在回复开始处（thinking 关闭）；读取最后位置的 LM logits，在选项字母上归一化，不生成 token。

| 类型 | 选项 | 返回 |
|---|---|---|
| `predicate` | `false` / `true` | `true` 的概率 |
| `choice` | 2..26 个值 | 选中值、各值概率、`confidence` |
| `score` | 2..10 个由低到高的档位 | 按概率加权的档位期望、各档概率、`confidence` |

- **共享前缀只 prefill 一次。** 服务把共享 token 前缀设为请求的 `prefix_boundary`，第一个问题在该处发布快照，其余问题从快照恢复后只 prefill 自己的问题文本；`cached_tokens` 报告恢复的 token 数。快照留在 GPU 前缀缓存中，可被之后的相同前缀复用。
- `confidence` 是胜出选项在整个词表上的概率，未经校准，阈值要用自己的标注数据确定。
- 回复前缀必须结束在 token 边界、每个选项字母是独立 token，服务按包内模板实际探测，否则返回 501。图片输入返回 501。

## 19.7 验收

[tools/validation/openai-tools.py](../../../tools/validation/openai-tools.py) 用 OpenAI Python SDK 在已启动的服务上验证 `none` / `auto`、参数前缀、usage、流式与完整返回一致及工具结果回传。
