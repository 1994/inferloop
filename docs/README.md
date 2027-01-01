# inferloop: design and practice

English | [简体中文](zh/README.md)

This book explains how inferloop is designed, used and developed. Each chapter describes the contracts and limits of the current implementation. The source is authoritative for implementation details, and `--help` for command options.

- **Using inferloop?** Read [Build and run](getting-started.md), then the [OpenAI-compatible API](serving/openai-api.md).
- **Adding support for a model?** Follow [Adding a model](models/adding-a-model.md).
- **Changing the code?** Start with [CONTRIBUTING](../CONTRIBUTING.md) and [Quality gates](engineering/quality-gates.md).

Chapters for users and contributors are in English with a [Chinese translation](zh/README.md). Chapters marked *(Chinese)* cover internals and exist only in Chinese.

## Contents

**Getting started**

1. [Overview](introduction.md): purpose, design principles and structure
2. [Build and run](getting-started.md): build, default startup, CLI, native HTTP API, checkpoints and measurement

**Part 1. Engine architecture**

3. [Code layout and dependencies](architecture/layout.md) *(Chinese)*: crate responsibilities, dependency direction and call paths
4. [Runtime execution and observability](architecture/runtime.md) *(Chinese)*: execution pipeline, fault isolation and observability layers
5. [CPU control and resource lifetimes](architecture/cpu-runtime.md) *(Chinese)*: owners, bounded queues, memory and reclamation
6. [Request lifecycle](architecture/request-lifecycle.md) *(Chinese)*: phases, state commits, cancellation and checkpoints
7. [Scheduling, queues and resource budgets](architecture/scheduling.md) *(Chinese)*: admission, batch selection and the cost model
8. [KV cache and prefix reuse](architecture/kv-manager.md) *(Chinese)*: page ownership, StateRecipe, copy-on-write and the prefix cache
9. [Speculative decoding](architecture/speculation.md) *(Chinese)*: algorithm and device layers, the verify-and-commit protocol, and rollback
10. [Diagnostics and error reports](architecture/diagnostics.md) *(Chinese)*: JSON-RPC diagnostics, configuration experiments and human-readable failures

**Part 2. Device backends**

11. [Backend contracts and extension](backends/overview.md) *(Chinese)*: capabilities, selection, execution contracts, the kernel ABI and adding a backend
12. [CUDA backend](backends/cuda.md) *(Chinese)*: layers, kernel sources and artifacts, and where to make a change
13. [Metal backend](backends/metal.md) *(Chinese)*: execution model, storage and the split with the platform layer
14. [Multiple GPUs](backends/parallelism.md) *(Chinese)*: data parallelism and rank-group tensor parallelism

**Part 3. Models**

15. [Loading and execution](models/execution.md): package format, loading, precision, prefill and decode, and MoE
16. **[Adding a model](models/adding-a-model.md)**: from a checkpoint to a pull request, with a minimal family to copy
17. [Weight and KV encodings](models/weight-formats.md) *(Chinese)*: GGUF, MLX, grouped integers, low-bit formats and KV encodings
18. [Multimodal input](models/multimodal.md): the vision path, video and serving limits

**Part 4. Serving**

19. [OpenAI-compatible API](serving/openai-api.md): routes, parameters, tool calls, Responses and decisions
20. [Responses state and storage](serving/responses-and-storage.md): ResponseStore, record primitives and storage backends
21. [Agentic service layer](serving/agentic.md) *(Chinese)*: the tool loop, state continuity across turns and context policy
22. [Omni and realtime speech](serving/omni.md) *(Chinese)*: multi-stage pipelines, links between stages and the full-duplex session API
23. [Operations](serving/operations.md): failure radius, queueing and overload, terminal logs and CPU placement

**Part 5. Engineering practice**

24. [Build and packaging](engineering/build-and-packaging.md): the build plan, cross-platform packages, CI and releases
25. [Test organization](engineering/testing.md): layout, resource categories and the collection gate
26. [Quality gates](engineering/quality-gates.md): checks, entry points, the CPU allocation gate and acceptance terms

**Part 6. [Performance](performance/README.md)**

27. [Measurement methodology](performance/methodology.md): release principles, aligned configurations, statistics and quality non-inferiority
28. [CUDA performance and tuning](performance/cuda-tuning.md) *(Chinese)*: autotuning, derived values, and checklists for new hardware and models
29. [Verified findings and rejected approaches](performance/findings.md) *(Chinese)*: bottleneck patterns, what worked and what did not
30. [Measured results](performance/results.md): version 0.1.0 against other engines

**Appendices**

- [A. Key design decisions](appendix/design-decisions.md) *(Chinese)*
- [B. Roadmap](appendix/roadmap.md)

## Related directories

- [Tools](../tools/README.md) *(Chinese)*: gates, reference exporters and benchmark entry points
- [Backend crates](../crates/backend/README.md) *(Chinese)*: layout and registration rules for a new backend
- [Baselines](../benchmarks/baselines/README.md) *(Chinese)*: reusable measurement data

## Maintaining this book

The Documentation section of [AGENTS.md](../AGENTS.md#documentation) defines how chapters are written, where content belongs and when to update it.
