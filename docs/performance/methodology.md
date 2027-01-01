# 27. Measurement methodology

English | [简体中文](../zh/performance/methodology.md)

This chapter is the common contract of every performance comparison. A module adds only its own acceptance of numerics, state and resources, and does not set other sampling rules or thresholds.

## 27.1 Release principles

- **An optimization that does not change numerics is released on bitwise evidence.** GPU unit tests compare the output bytes of the old and new kernels, and the token digests of end-to-end runs are identical.
- **An optimization that changes numerics is released through the quality gate.** Differences caused by precision, accumulation order or batch width must pass the paired non-inferiority test in 27.6.
- **Performance conclusions come only from fresh processes on one machine in alternating order.** A profiling run disturbs the timing and serves only to locate bottlenecks. A faster operator is not a faster service.
- **Reports are per scenario.** An overall speedup may not hide a slower workload or lower concurrency. An intended trade-off quantifies its cost and names the workloads affected. If something cannot be measured, report the risk and the missing evidence rather than claim that nothing regressed.

## 27.2 Aligning builds and configurations

Formal tests, comparisons and device acceptance always use release builds, and keep the build command, source version, features, target, compiler, actual profile settings and binary hash. Runs with a profiler or synchronous debugging are kept apart.

A comparison with another engine, such as vLLM, needs equivalent work, quality conditions and resource limits, not a copy of the other engine's command-line options:

| Aligned | Requirement |
|---|---|
| Model and numerics | The same artifact and revision; explicit weight handling, compute and accumulation precision, and KV and state precision |
| Requests | The same input tokens, output policy, sampling parameters, seed, stop conditions, concurrency and arrival pattern |
| Speculation | Off on both sides for plain decode. Comparisons with speculation use the same method, depth and draft artifact, and verify that it was active |
| Scheduling and capacity | Context limit, maximum sequences and tokens per step; the actual graph width and resident capacity are recorded |
| Cache and resources | Cache setting, cold or warm preparation, memory limit in bytes; the actual reuse and recomputation are verified |

Effective settings on both sides are read back from the server and must match the manifest. Parameters typed by hand do not prove what took effect, and equal memory fractions do not mean equal resources. Changing a shared constraint, such as speculation depth, token budget or precision, creates a new profile; do not divide a new configuration by an old number.

Three kinds of comparison have fixed identities, and their conclusions may not be mixed:

| Comparison | Purpose |
|---|---|
| This engine before and after a change | The gain of this work; only the declared policy changes |
| Engines compared on compute and scheduling | Where a gap comes from; the same token work and recomputed length |
| Engines compared as services | User experience and capacity; equivalent interfaces, quality requirements and resource limits |

## 27.3 Batch composition and identical output

Greedy output depends on the number of rows in the decode batch. The same request may diverge after hundreds of tokens between running alone and running in a large batch. Under the same schedule the result is reproducible and does not depend on the content of the other requests in the batch. "Output and state are bitwise identical" therefore holds only under the same schedule: with a single request, or with the same load on both sides producing the same batches.

## 27.4 Timing and statistics

- Payloads are prepared in advance. Concurrent groups start at a common barrier and record when each request was actually sent. TTFT, the time of the last visible token, completion time and group makespan have one definition, and throughput is the total output over the common window.
- Client latency, CPU phases and GPU cycles are recorded separately. Requests that failed, were cancelled, timed out, were truncated or are missing are reported and never dropped from the denominator.
- Cold runs need the cache to be off, with zero reuse verified for each request. Warm runs fill the cache from the manifest first. Loading, JIT, graph capture and steady state are reported separately, and an experiment that changes resource planning also reports time to ready and time of the first warmup.
- A result is pass, fail or undecided. Only an interval that supports the threshold as a whole passes; an interval that crosses it is undecided. The main metric, accepted trade-offs and stopping rule are fixed before the run. Thresholds are not moved afterwards, and the fastest round is not picked.

## 27.5 Process pairs

A formal candidate uses fresh process pairs that were frozen in advance: at least five, and exactly the number declared. By default pairs alternate AB and BA. `measurement.process_pair_orders` can register another order beforehand, in which the counts of AB and BA differ by at most one pair. Every process has a unique run ID, and both sides share the model, input and output, arrival pattern, tuning and resource limits. `tools/bench/process-pair-gate.py` decides. A candidate that changes only numerics and must not change physical resources sets `measurement.require_identical_resources: true`, which also checks execution geometry and physical KV capacity.

To find the direction of an effect, two fresh processes per arm in BAAB order are enough, each discarding one warmup group and taking the median of three. That is not a formal release.

Every formal run keeps a manifest: identity (source, build, binary hash, model fingerprint), numerical and quality conditions, hardware and environment (GPU UUID, driver, toolchain, clocks and utilization), effective settings, work (raw tokens and actual lengths), and measurement and decision (timing boundaries, raw samples, pair order and intervals). A comparison without the required information is invalid.

## 27.6 Non-inferiority of task quality

`tools/bench/run-task-quality.py` collects the complete output of a fixed, pre-tokenized task set from one service process. `tools/bench/score-task-quality.py` scores it against the baseline:

- Answers are extracted again from the raw text, and question IDs, input, finish reason, zero prefix reuse, profile, model and device identity are verified. Samples cut off by length stay in the denominator.
- **Main decision.** The change in accuracy, candidate minus baseline: the one-sided lower confidence bound of the Tango score must not be below `-margin`. Both right-to-wrong and wrong-to-right changes count. The question is whether accuracy fell, not whether each answer is the same.
- **Clusters.** Variants of one source question widen the variance through a Rao–Scott design effect.
- **Consistency between variants.** The point estimate of each variant must not be below `-margin`.
- With a baseline, checkpoints at 16, 64 and 256 questions can fail a candidate early but never pass it early. They share one error budget.

The margin and the number of questions are fixed together before the candidate runs. `required_tasks(discordance, margin, confidence, power)` gives the number needed: with about 3% changed answers, one-sided 95% confidence and 90% power, a 2% margin needs about 650 questions and a 1% margin about 2,600. Every quality run of a candidate is kept; repeating until one passes is not allowed. Before reusing a baseline, check the hash of the task set, the model identity, device and driver, numerical contract and collection settings. Rebuild it when the model package changes.

## 27.7 Evidence

The manifest, input, raw samples and reproducible summary of a formal baseline are kept in `benchmarks/` and are never overwritten. Temporary runs and profiler output go in `artifacts/`, which is not committed. Old evidence is not rewritten for new conditions; a new shared configuration, algorithm or precision needs a new profile.
