# 0.1.0 measurements

Setup and summaries behind [the results chapter](../../../docs/performance/results.md). Only the GGUF comparison keeps per-run aggregates; the other tables are recorded in the chapter alone.

| File | Content |
|---|---|
| `gguf-rtx5090.json` | inferloop and llama.cpp on two GGUF models, one record per run |

Setup of the GGUF runs:

- RTX 5090 at stock power, CPU limited to 125 W; Linux; one server at a time, nothing else running.
- llama.cpp `43f93ee8f` with `-ngl 99 -c 65536 -np <users>`; inferloop with defaults and the vision tower off.
- The 35B file is a community fine-tune of Qwen3.5-35B-A3B in Q4_K_M; the 2B file carries its MTP head.
- Greedy, thinking off, 128 tokens an answer. Each user holds two chats of two turns about a news-length article. `new` is the first pass after the previous user count, `cached` the same chats again.

The other tables of the chapter come from the same machine (the Apple table from an M4 with 16 GB) with the workload that each section states. Reference engines: SGLang at commit `f69448b1b` and vLLM `0.35.0rc1`.
