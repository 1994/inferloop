# 1. Overview

English | [简体中文](zh/introduction.md)

inferloop is a GPU inference engine for NVIDIA CUDA and Apple Metal. It separates models, scheduling, state, device execution and service protocols into layers with clear boundaries, and pursues end-to-end performance without giving up numerical contracts or resource safety. This chapter introduces its purpose, the design principles behind the whole book and the overall structure; later chapters cover each layer.

## 1.1 Purpose

- **The GPU is the only production device.** CUDA and Metal are the supported backends. CPU operators are independent numerical references for tests and are not registered as an inference backend. An unsupported capability returns an explicit error instead of silently taking a fallback path.
- **One process, strongly typed.** Model topology, scheduling policy, KV lifetimes and device execution live in one Rust process and meet through typed contracts, with no cross-process serialization and no GIL.
- **The service sits next to the engine.** The OpenAI-compatible API, Responses state, the server-side tool loop and the diagnostic interface are layers on top of the engine. They can use prefix snapshots, state retained at an exact position and scheduling priority directly, which an external gateway cannot.

## 1.2 Design principles

- **Performance is an acceptance criterion.** Every change is assessed for throughput, TTFT and TPOT, tail latency, peak memory and startup cost. Correctness, numerical contracts and memory safety are not traded for it.
- **Single ownership, explicit lifetimes.** Cancellation, timeout and disconnect do not prove that the device has finished. Resources are kept until the fences and readers are done.
- **Hot paths execute and never parse.** Extensions and configuration are resolved into a static program at load time.
- **The engine decides, the device reports facts.** Code that both backends would write with the same meaning belongs to the platform layer.
- **Derive first, measure second, hard-code last.** Performance gains become default behavior, not environment-variable switches.
- **Select by capability, not by name.** Common layers contain no model names, GPU models or algorithm-specific branches.

The full engineering rules are in [AGENTS.md](../AGENTS.md).

## 1.3 Structure

```text
Client    ── HTTP / SSE / JSON-RPC
  │
Service   frontdoor (protocol and connections) · agentic (Responses lifecycle, tool loop) · storage
  │
Engine    runtime (request ownership and phase progress)
          ├─ scheduler (queues, fairness, batches and the cost model)
          ├─ state (logical pages, KV, prefixes and StateRecipe)
          └─ workloads (sampling, embedding, rerank, decision, speculation semantics)
  │       BackendProvider / KernelProvider (SPI)
Device    CUDA · Metal (physical buffers, kernel selection, graph capture and execution)
  │
Model     provider (topology, weight semantics, position encoding, draft graph) → compiler (validate and lower)
Base      core (IDs, errors, lifetimes) · ir (requests, models, execution) · spi (extension contracts)
```

A request enters through the frontdoor, then passes input preparation, admission, scheduling, device submission and completion, and CPU output before delivery to the client. The model provider decides the graph, the compiler validates and lowers it, and the backend binds the weights and executes it on the device. The runtime takes the bound graph from the backend and never rebuilds the topology itself.

See the [contents](README.md) for all chapters.
