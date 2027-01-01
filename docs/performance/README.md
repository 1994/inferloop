# Part 6. Performance

English | [简体中文](../zh/performance/README.md)

| Chapter | Content |
|---|---|
| [27 Measurement methodology](methodology.md) | Release principles, aligned configurations, statistics, process pairs and quality non-inferiority |
| [28 CUDA performance and tuning](cuda-tuning.md) *(Chinese)* | Autotuning at load, derived values, checklists for new hardware and models, diagnostic tools |
| [29 Verified findings and rejected approaches](findings.md) *(Chinese)* | Bottleneck patterns, what worked, precision, capacity and startup, and the archive of rejected ideas |
| [30 Measured results](results.md) | Results by kind of model, against SGLang, vLLM and llama.cpp |

The gates for iteration and release are in [Quality gates](../engineering/quality-gates.md#263-iteration-and-release-levels), and the layers of the CUDA backend in [CUDA backend](../backends/cuda.md) *(Chinese)*. A new tuning conclusion goes into chapter 29 once verified: the pattern and its cause, not a run log.
