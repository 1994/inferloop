# 23. Operations

English | [简体中文](../zh/serving/operations.md)

This chapter describes how the service behaves on failures, overload and disconnects, the stable contract of its logs and metrics, and CPU placement on Linux.

## 23.1 Failure radius

| Failure | What it affects | Mechanism |
|---|---|---|
| Malformed request (JSON, parameters, too long, unknown model) | That request only (400/404/413/429/501) | Validated by the frontdoor and again at engine admission |
| Not enough resources at admission | That request only (429) | Lack of capacity is always backpressure, never a fault |
| Error in output or preparation (sampling panic, non-finite logits) | That request only | Output workers and the preparation pool wrap every task in `catch_unwind`; errors that break no invariant do not isolate the engine |
| Device error during execution (graph replay, kernel launch) | Every request in the step; the engine is isolated permanently | The step is marked poisoned, and a failed drain isolates the engine. New submissions and `/health` return 503 |
| Broken internal invariant | The engine is isolated | Any tick error isolates it |
| Panic in the engine actor or device worker thread | The engine is unavailable, the process survives | New requests return 503 once the channel closes; the submission timeout isolates steps in flight |
| Panic in an HTTP task | That connection only | Tokio task isolation |

**Isolation fails closed on purpose.** After a device error, state may be corrupt, and the engine stops serving rather than reuse it. There is no recovery inside the process: it has to be restarted. A deployment therefore needs a liveness probe and automatic restarts from its orchestrator.

Lints keep `unwrap`, `expect` and `panic` out of production code, and client input cannot reach the invariant assertions that remain.

## 23.2 Queues and backpressure

Every stage is bounded; there is no unbounded queue.

| Queue | When full |
|---|---|
| Ingress admission credit, CPU preparation pool (with a timeout) | 429 |
| Actor command and control channels, device control channel | 429 |
| Request table and scheduler queue | 429 |
| Device submission ring | Soft backpressure; retried in the next round |
| Output channel of a request | The slow consumer is cancelled |

The scheduler ensures fairness and prevents starvation (aging, urgent deadlines and weighted fair queueing by tenant; see [Scheduling](../architecture/scheduling.md) *(Chinese)*). Queue waiting has a limit, after which a request fails instead of hanging. `qos.deadline_us` is enforced; `ttft_slo_us` and `tpot_slo_us` only affect ordering; `reject_infeasible_slo` is off by default. The native API can set QoS, and the OpenAI API uses the default.

Nothing hangs: the submission watchdog turns a stuck step into isolation, resource acknowledgements have a fallback timeout, a dropped ticket is compensated, every engine and actor tick is non-blocking, and repeated empty scheduling rounds trigger isolation (ProgressGuard). A client disconnect cancels its requests. Requests in flight are marked to end, and KV and state are released as soon as the fence lands.

## 23.3 What clients see under overload

| Stage | Behavior |
|---|---|
| Entry (ingress, preparation pool, channels or quota full) | Fast 429 |
| Timeout waiting for a resource quote | 503 |
| Admitted and waiting for resources | TTFT grows until the queue limit, then the request fails |
| Device stuck | After the watchdog, everything in flight fails, the engine is isolated and every route returns 503 |

## 23.4 Terminal log lines and metrics

Every request has exactly one terminal line. All have the target `infer::request` and a `phase` field, so one query covers every outcome. A request that the engine accepts also logs an earlier line with `phase="accepted"`, which is not a terminal line. Field names are a stable contract for grep and alerts.

| Field | Values | Meaning |
|---|---|---|
| `request` | u64 | Request ID, also on `infer::http` lines |
| `session` | u64 | Optional anchor ID of a workspace or cache session, derived deterministically from `prompt_cache_key`; does not contain the original key |
| `phase` | `finished` / `rejected` / `abandoned` | `finished`: a request in the engine reached a terminal state. `rejected`: refused during preparation or admission, so the engine has no record. `abandoned`: given up during preparation |
| `reason` | `Length` / `Eos` / `Completed` / `Cancelled` / `Deadline` / `Failed(..)` | The `FinishReason`, on `finished` lines only |
| `cancel` | `client_disconnected` / `shutdown` / `requested` / `backpressure` / `none` | Who cancelled: the output stream closed, the runtime shut down, the cancel endpoint was called, or the client read too slowly and the bounded output queue overflowed |
| `stage` | `media` / `preparing` / `admission` / `queued` / `prefill` / `decode` / `output` | Where the request was when its outcome was decided, even if it completed only after a later fence |
| `error_code` | `invalid_input` / `unsupported` / `capacity` / `not_found` / `conflict` / `invariant` / `backend` / `none` | The error code behind `Failed` or a rejection, not flattened into text |
| `output_tokens` / `cached_tokens` | usize | Tokens generated / tokens served from a reused prefix |
| `ttft_us` / `max_tpot_us` / `e2e_us` | u64 | From the request measurement |
| `queue_us` | u64 | From acceptance to first dispatch; absent if the request never left the queue |
| `coalesce_wait_us` | u64 | Total time spent waiting for a leader to publish a shared prefix (prefix coalescing) |
| `last_token_age_us` | u64 | From the last token to the terminal state; tells a stuck request from a client that just left |
| `elapsed_us` / `bytes` | u64 / usize | Only on lines from the preparation stage: time spent preparing, and ingress bytes still held |

The terminal line of each way out:

| Path | `phase` | `cancel` | `stage` | `error_code` |
|---|---|---|---|---|
| Client disconnects (admitted, streaming) | `finished` | `client_disconnected` | Stage at the time | `none` |
| Server shutdown | `finished` | `shutdown` | Stage at the time | `none` |
| Explicit cancel (admitted) | `finished` | `requested` | Stage at the time | `none` |
| Slow consumer overflows the bounded output queue | `finished` | `backpressure` | Stage at the time | `none` |
| Client disconnects during preparation | `abandoned` | `client_disconnected` | `media` / `preparing` | `none` |
| Explicit cancel during preparation | `abandoned` | `requested` | `media` / `preparing` | `none` |
| Preparation fails (encoding, building constraints and so on) | `rejected` | `none` | `media` / `preparing` | The matching code |
| Admission refuses (quarantine, capacity, unsupported) | `rejected` | `none` | `admission` | The matching code |
| Submitted to the engine; client disconnects before the admission reply | `finished` | `client_disconnected` | `queued` or later | `none` (the engine admits it, finds nobody to reply to and cancels it; if the engine refuses it, the row above applies) |
| Queue timeout | `finished` | `none` | `queued`, or the stage at the time for a request queued again after preemption | `capacity` |
| Deadline | `finished` | `none` | Stage at the time | `none` (`reason=Deadline`, with a `DeadlineExceeded` diagnostic) |
| Backend error during execution, failed submission, invalid completion | `finished` | `none` | `prefill` / `decode` | The backend's code |
| Drain on isolation | `finished` | `none` | Stage at the time | The code of the fault |
| Output worker or resource preparation fails or times out | `finished` | `none` | `output` or the stage at the time | The matching code (`backend` for a timeout) |

An `infer::http` line has a `request` field if the exchange reserved a request ID, and also `stream`, `client_gone`, `headers_ms` and `elapsed_ms`. A response of known length is logged when its headers are ready. A streaming response (SSE) is logged when its body ends; if the client left early, the line is at warn level with `client_gone=true`.

Metrics are counted from the `Finished` event, with no second record:

- `infer_requests_cancelled_total{backend,cause}` counts by the value of `cancel`.
- `infer_request_failures_total{backend,code}` counts by the error code of `Failed`.
- `infer_requests_failed_total{backend}` counts every outcome that is not a success, including cancellation and deadlines. Counts by error code have the separate name above so that the meaning of this series does not change.

Examples:

```sh
# The accepted, terminal and HTTP lines of one request
grep -E 'request=13( |$)' server.log
# Requests that ended because the client disconnected, by the stage they were in
grep 'infer::request' server.log | grep 'cancel="client_disconnected"' | grep -o 'stage="[a-z]*"' | sort | uniq -c
```

Limits:

- These diagnostic fields serve only the log and are not checkpointed. For a request restored from a checkpoint they start again at the time of the restore.
- A request refused before it reserves an ID (ingress budget full, duplicate request ID) has no `infer::request` line, only the 429 or 409 on its `infer::http` line.
- Once a submit command reaches the engine, the engine writes the terminal line and the frontdoor does not, so a request never has two. If the command does not arrive because the actor has stopped, it is logged as a preparation failure in the stage `preparing`.

## 23.5 CPU placement and NUMA

`RuntimeConfig.cpu.placement` configures the three owners `scheduler`, `device` and `output` separately, and the frontdoor's preparation workers use `CpuConfig.placement`. By default no cores are named and the topology is not guessed. Windows does not support placement, and configuring it there is an error.

```json
{
  "cpu": {
    "placement": {
      "scheduler": {"cpus": [2], "numa": {"Bind": 0}},
      "device": {"cpus": [4], "numa": {"Bind": 0}},
      "output": {"cpus": [6, 8], "numa": {"Prefer": 0}}
    }
  }
}
```

The core and node numbers are only an illustration; use values that the target machine allows. Embedders can call `OwnerPlacement::for_gpu("<PCI address>")` to resolve the GPU's NUMA node and pick two different physical cores for the scheduler and the device within the inherited cpuset.

- The engine reads the thread's actual affinity, `Mems_allowed_list`, SMT siblings and the GPU's PCI `numa_node`. CPU and NUMA bitmaps are sized dynamically as the kernel requires.
- Startup fails with an error, and the container's resource set is never widened, if the GPU's node is unknown or outside the memory cpuset, if there are too few cores, or if the configuration goes beyond the inherited CPU mask.
- `ThreadPlacement::scope` sets affinity and memory policy before cold initialization and restores them at the end or on failure. `spawn` completes its startup handshake only after the thread has applied its policy.
- A NUMA policy affects only pages first touched afterwards. Resident pages and pages the allocator reuses do not move, so "the configuration took effect" and "the pages are on the target node" have to be verified separately. macOS offers only QoS hints.

`make check-linux` covers native core binding, refusal of an invalid cpuset and recovery from failure. `make check-linux-numa` checks the actual thread policy and page residency on the target machine, using the query mode of `move_pages`. Both hardware tests are ignored in ordinary CI.
