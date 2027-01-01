# 30. Measured results

English | [简体中文](../zh/performance/results.md)

This chapter gives results measured with version 0.1.0, on Linux and macOS, beside other engines on the same machine, including the cases where inferloop is behind. Numbers hold only for the models, hardware and workloads named. [Chapter 27](methodology.md) has the measurement rules, and [`benchmarks/releases/0.1.0`](../../benchmarks/releases/0.1.0/README.md) the versions and settings of each engine and the per-run GGUF aggregates. Each measurement has few samples, so treat differences within 5% as a tie. Nothing has been measured on a Windows GPU.

Unless stated otherwise, both sides use default settings, greedy sampling and streaming requests. In each cell, inferloop is left of the “/” and the other engine right of it. “—” means not recorded.

## 30.1 Safetensors chat models (RTX 5090, against SGLang)

Prompts of about 1.8K tokens, 256 output tokens, no prefix reuse; median of three rounds. Both sides use the DFlash2 draft model with the NVFP4 models. KV precision is each engine's default: on 27B, 4-bit in inferloop and FP8 in SGLang; on 35B, 4-bit in both; on 2B, BF16 in both.

| Model | Users | tok/s | ms per token | First token ms |
|---|---:|---:|---:|---:|
| Qwen3.5-2B (BF16) | 1 | 563 / 418 to 451 | 1.64 / — | 36 / — |
| Qwen3.5-2B (BF16) | 32 | 3856 / 3954 to 4197 | 6.6 / — | 168 / — |
| Qwen3.8-27B NVFP4 | 1 | 162 / 159 | 5.5 / 5.6 | 190 / 196 |
| Qwen3.8-27B NVFP4 | 16 | 708 / 496 | 16.6 / — | 1050 / about 6200 |
| Qwen4-35B-A3B NVFP4 | 1 | 524 / 419 | 1.6 / 1.9 | 81 / 91 |
| Qwen4-35B-A3B NVFP4 | 16 | 1554 / 1554 | 7.9 / — | 355 / — |

On 2B with 32 users, inferloop is about 2% to 8% slower than SGLang. The three rounds of 27B with 16 users were 563, 708 and 734 tok/s, which varies much more than the other rows.

## 30.2 Long chats of several turns (RTX 5090, against SGLang)

Questions about articles of about 25K tokens, with thinking and the prefix cache on and the model's recommended sampling. KV precision is as above, so inferloop can keep more tokens resident on 27B.

| Model | Users | First token, first turn ms | First token, later turns ms | ms per token | Correct |
|---|---:|---:|---:|---:|---:|
| 27B NVFP4 | 1 | 3093 / 2920 | 118 / 109 | 7.3 / 7.6 | 18 / 20 |
| 27B NVFP4 | 4 | 7646 | 244 | 8.0 | 20 / 20 |
| 35B-A3B NVFP4 | 1 | 1310 | 70 | 3.2 | 18 / 20 |
| 35B-A3B NVFP4 | 4 | 3234 | 101 | 4.6 | 20 / 20 |

“Correct” is the number of questions inferloop answered correctly out of the total; a cell with one number lists inferloop only. With four users, SGLang admitted one chat at a time at this memory size and the others waited 13 to 24 seconds. The price is pauses in the output: inferloop streams while it works through other users' long prompts, and the median longest pause on 27B was about 0.37 s, against about 0.03 s for SGLang.

## 30.3 GGUF (RTX 5090, against llama.cpp)

Each user holds two chats. Each chat summarizes an article of about 1.4K tokens and then asks one follow-up, with 128 tokens an answer. llama.cpp has as many slots as users and 65,536 tokens of context in total. With many slots, each gets too little context to keep every chat, so the “cached” column for 16 and 32 users also reflects cache capacity. “Cached” repeats the same chats. First-token and per-token times are from the new prompts.

A community fine-tune of Qwen3.5-35B-A3B, Q4_K_M:

| Users | New prompts tok/s | Cached prompts tok/s | First token ms | ms per token |
|---:|---:|---:|---:|---:|
| 1 | 303 / 284 | 334 / 329 | 104 / 151 | 2.76 / 2.71 |
| 4 | 578 / 529 | 778 / 718 | 437 / 532 | 4.88 / 4.64 |
| 8 | 699 / 604 | 1020 / 898 | 543 / 837 | 7.65 / 8.57 |
| 16 | 818 / 667 | 1355 / 772 | 1018 / 1154 | 13.60 / 16.61 |

Qwen3.5-2B Q4_K_M (inferloop uses the model's own MTP head by default; llama.cpp ran without speculative decoding):

| Users | New prompts tok/s | Cached prompts tok/s | First token ms | ms per token |
|---:|---:|---:|---:|---:|
| 1 | 637 / 571 | 740 / 635 | 55 / 52 | 1.29 / 1.47 |
| 4 | 1445 / 1309 | 1887 / 1613 | 152 / 175 | 1.83 / 2.14 |
| 8 | 1922 / 1768 | 2847 / 2520 | 259 / 257 | 2.80 / 3.13 |
| 16 | 2355 / 2044 | 3892 / 3128 | 401 / 329 | 4.33 / 5.61 |
| 32 | 2548 / 2076 | 4318 / 2896 | 691 / 382 | 8.70 / 12.16 |

When 16 or 32 users send new prompts at once, the first token on 2B comes later than in llama.cpp, in exchange for less time per token. inferloop reserves the whole card for KV by default and llama.cpp allocates only the given context, so memory use cannot be compared directly.

## 30.4 GGUF (Apple M4 with 16 GB, against llama.cpp)

The workload is the same as above.

| Model | Users | tok/s | First token, first turn ms | First token, follow-up ms | ms per token |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B Q8_0 | 1 | 72 / 69 | 647 / 651 | 117 / 114 | 11.0 / 11.5 |
| Qwen3.5-0.8B Q8_0 | 4 | 164 / 146 | 834 / 1980 | 185 / 357 | 18.4 / 18.2 |
| Qwen3.5-2B Q4_K_M | 1 | 42 / 43 | 1563 / 1500 | 266 / 233 | 16.8 / 16.6 |
| Qwen3.5-2B Q4_K_M | 4 | 85 / 82 | 2026 / 4702 | 366 / 750 | 32.5 / 27.7 |

With four users the first token comes earlier, because prompts and decode are interleaved. The price is more time per token on 2B.

## 30.5 Images (RTX 5090, against SGLang)

Ten images, with two questions about each. In the Qwen3.5-2B rows inferloop uses its MTP head by default and SGLang, by its defaults, no speculative decoding; most of the difference comes from that.

| Model | Users | tok/s | ms per token | First token, first question / follow-up ms |
|---|---:|---:|---:|---:|
| Qwen3-VL-2B | 1 | — | 2.86 / 5.28 | follow-up 15 / 17 |
| Qwen3-VL-2B | 8 | 1578 / 1101 | — | 29, 34 / 29, 28 |
| Qwen3.5-2B (MTP) | 1 | 323 / 149 | — | — |
| Qwen3.5-2B (MTP) | 8 | 1841 / 828 | — | — |

With 8 users on Qwen3-VL-2B, the first token of a follow-up comes about 6 ms later than in SGLang.

## 30.6 Embeddings (EmbeddingGemma 2, RTX 5090, against vLLM)

| Scenario | Concurrency | Texts/s | Median latency ms |
|---|---:|---:|---:|
| Queries | 1 | — | 1.7 / 3.9 |
| Queries | 16 | 1617 / 1604 | 8.0 / 8.8 |
| Passages | 1 | — | 4.1 / 5.1 |
| Passages | 16 | 804 / 731 | — |
| Indexing, 32 passages per request | 4 | 843 / 924 | — |

In a retrieval spot check, both engines ranked the right passage first for 51 of 60 questions. With 16 concurrent queries the p95 was 23.6 / 14.4 ms, and indexing is about 9% slower. Time from start to ready was 22 / 59 s, and device memory 2.2 / 3.4 GB.
