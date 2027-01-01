# Appendix B. Roadmap

English | [简体中文](../zh/appendix/roadmap.md)

This appendix lists designs whose direction is settled but that are not implemented, and how they fit the existing structure. Once implemented, they move to the chapter that owns them. Status and schedules are tracked in issues and pull requests, not here.

## Execution and kernels

- **Ahead-of-time coverage and portable targets.** Precompile kernels for stable shapes to remove JIT at run time and frontend compilation at cold start. Match capabilities by architecture feature rather than by architecture name, and give kernels that exist for one architecture multi-architecture artifacts, so that CUDA does not depend on a path validated on one GPU. Driver environments that can only JIT older PTX accept SASS only.
- **Converging the platform layer.** Move what both backends would write with the same meaning into the platform layer: graph replay policy, sampling and the derivation of concurrency. The physical state of a sequence stays in each backend. Metal's `StateArena` holds buffers by tensor, while a CUDA sequence holds captured graphs, slots and compressed KV; what they share is `SequenceRecord` and its validation, not the memory layout. `StepPlan` and the task list remain logical batches, and ragged packing and graph sizes are decided by the backend inside its executor. CUDA will take parameters from `NodeArgs`, and the hand-written fusion matchers left in capture move to `FusedRun`. Each part that moves deletes its backend implementation; two copies do not live side by side. Afterwards a new backend, such as ROCm, only has to implement device primitives and kernels.
- **Interpreting the graph once.** At load time, compute the decision for every node (omitted, covered by which fusion, which lowering, which kernel) into one `LoweredGraph`. Capture emits from it, and the dispatch audit and capability report read the same copy instead of matching operators and lowering again. It builds on `GraphWalk` (visiting order), operator views (node geometry) and the lowering of each operator family (selection rules), has one copy per capture mode, and is computed only at load and recapture.
- **Low-bit formats on CUDA.** Decode the raw blocks of IQ, Q2_0, MXFP4 and similar formats in the CUDA expert kernels and multiply by the output scale of each expert. The PTX of existing formats does not change.
- **Block-quantized KV.** Q8_0 and Q4_0 KV encodings, chosen separately for K and V, with inspection reporting the actual encoding.

## Sliding-window KV

Group attention layers by window and let all groups share one pool of physical pages. Each group has `S` layers, where `S` is the greatest common divisor of the layer counts, so there are physically only `S` KV planes, and a physical page belongs to one group at a time. The page table of a window group is indexed by logical block; entries outside the window are marked invalid and their pages returned. Attention kernels already read only positions inside the window, so the numbers stay bitwise the same. Page arithmetic moves into `PageModel` in the state layer (`pages`, `growth`, `released`), replacing the scattered `tokens.div_ceil(block_size)`, and with a single group it is exactly equivalent to today. Prefix snapshots and checkpoints record block lists by group.

## Tiering and archiving session state

- **Keeping sessions.** A `previous_response_id` chain tells the engine that this turn is likely to continue soon, which raises the retention priority of its prefix. Sessions that wait for long (for approval or slow tools) move to host memory and are prefetched on continuation, and the scheduler favors TTFT for continued turns. The engine issues these hints with an owner, index and generation, and ignores stale ones.
- **Asynchronous snapshots.** Snapshots at the end of decode and of the prompt are queued on the completion path. Fences keep the source pages and recurrent state until the copy finishes, and the owner thread does not wait for the device. Full pages are shared by reference; only the tail of less than a page and the recurrent state are copied.
- **`StateArchive`.** Prefix and session state can move on to local disk or remote storage. Manifests and indexes go into the record primitives, and segment data into a new primitive for large objects, `BlobStore` (written once and immutable, range reads, invisible before commit, crc32c verified). Reads and writes transfer ownership of an `IoBuffer`: if the future is dropped, the store holds the buffer until the underlying IO ends, in line with the rule that cancellation does not prove completion. The buffer can wrap the backend's pinned host memory. The scheduler decides between restoring and recomputing by comparing bytes over measured read bandwidth with the cost of prefill. Spilling is best effort; it is given up when the IO pool is full and never blocks admission. Archives have a namespace for each tenant, and only public prefixes declared as such are shared.

## Agentic serving

- **One SSE lifecycle for the server-side loop.** Several turns share one stream, one ledger assigns sequence numbers, and terminal events are sent after they are persisted. A background stream replays from the stored log: a reader first reads what is on disk and then switches to the in-memory ring.
- **Approvals and Conversations.** Tools with side effects need approval by default. After approval the run resumes by continuation, with its state parked in the meantime. `ConversationStore` has the same structure as Responses and builds on the record primitives.
- **Context views.** A long session does not compress its history. Each turn chooses a persistent view: the record is lossless, and the view only decides which items are rendered in full. Omitted items become mechanically generated placeholders, and the model can fetch the original with the read-only tool `recall`, which appends to the end and does not change the prefix. Pruning runs in batches at a watermark. Candidates are scored by decisions on the snapshot of the current session (each question prefills only tens of tokens), and scoring and recomputation under the new view happen while waiting for tools, with a double-buffered switch. Once a view changes at position p, everything after p is recomputed; no holes are cut in the KV. Whether this beats ordinary summarization has to be shown by a quality evaluation.
- **An MCP executor and memory retrieval** will be designed separately when needed.

## Speculative decoding

- Bring complete resource quotes and state rollback of DFlash2 and DSpine into the common protocol, and choose the provider by request or turn.
- DSpine2 (`Qwen4DSpine2DraftModel`): read the target's QSA KV and GDN state, keep no draft KV ring, add `QSP-Bridge` and `CausalTailCorrector`, and use the existing `DraftStrategy` and shared-state boundary.
- Tree verification, drafting by copying from the context and speculation with random sampling require, respectively, a stable linear verifier, complete layout and state capabilities, and access to the actual proposal distribution.
- A combination within one round must beat the best single provider that uses the same rollback policy.
- Output-only steps and delayed flushes across rounds in plain decode become persistent sequence state, which needs extended recipes, exports and prefix-restore contracts.

## Multiple GPUs

Device collectives, sharded loading and isolation of a single failed rank for tensor parallelism will be accepted on real multi-GPU machines. Pipeline parallelism, and separating prefill from decode with `StateManifest` as the state transfer, are decided afterwards.

## Operations

- Deadlines per request in the OpenAI API, mapped to the existing `qos.deadline_us`, and 429 with `Retry-After` when a resource quote times out.
- Early rejection based on the TTFT predicted from queue depth, and enforcing TTFT and TPOT SLOs instead of only ordering by them.
- Rebuilding an isolated engine inside the process, and making queue position and expected wait visible.
- An overload soak test that saturates the service with many clients and asserts the rejection rate and TTFT distribution.
