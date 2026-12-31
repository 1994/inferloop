# 0.1.0 measurements

Summaries behind [the results chapter](../../../docs/performance/results.md). They are per-run aggregates; request texts and server logs are not kept.

| File | Content |
|---|---|
| `gguf-rtx5090.json` | inferloop and llama.cpp on two GGUF models, one record per run |

Setup of the GGUF runs:

- RTX 5090 at stock power, CPU limited to 125 W; Linux; one server at a time, nothing else running.
- llama.cpp `43f93ee8f` with `-ngl 99 -c 65536 -np <users>`; inferloop with defaults and the vision tower off.
- The 35B file is a community fine-tune of Qwen3.5-35B-A3B in Q4_K_M; the 2B file carries its MTP head.
- Greedy, thinking off, 128 tokens an answer. Each user holds two chats of two turns about a news-length article. `new` is the first pass after the previous user count, `cached` the same chats again.

The other tables of the chapter come from the same machine (the Apple table from an M4 with 16 GB) with the workload that each section states. They compare against SGLang and vLLM built from source or nightly packages.
