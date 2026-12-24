//! Derive cold-start service limits from the loaded graph and backend contracts.
use infer_core::map::MAX_MAP_CAPACITY;
use infer_core::{ProgramId, Result};
use infer_ir::{BackboneKind, BackendKind, ModelIr, PrecisionPlan};
use infer_kernel_api::KernelRegistry;
use infer_runtime::RuntimeConfig;
use infer_spi::BackendProvider;

/// Fallback logical CUDA prefill chunk when the backend does not report graph geometry.
const CUDA_PREFILL_CHUNK_TOKENS: usize = 64;
/// Default token budget packed into one bidirectional encoder step (e.g. 64 x 512 tokens).
const ENCODER_MAX_BATCHED_TOKENS: usize = 32_768;
/// Default sequences packed into one bidirectional encoder step (matches submission ABI limit).
const ENCODER_BATCH_SEQS: usize = 64;

/// Step GPU-time budget for device serving: wide enough that the scheduler packs every ready
/// decode and a prompt chunk, and leaves `max_num_batched_tokens` to bound a step. The
/// calibrated per-token cost mixes decode and prompt steps, so it prices a 2048-token chunk
/// at tens of seconds; any tighter budget trims or defers prompt work. Under the generic
/// 10 ms budget a device whose decode step alone exceeds it (a large model on CUDA, any model
/// on Metal today) found no prompt chunk that fit and fed the prompt one token per step.
const DEVICE_STEP_BUDGET_US: u64 = 60_000_000;

/// Acknowledgement bound for a CUDA resource command. The serving pool is captured for actual
/// request lengths inside the reservation that first needs it, so that reservation waits for
/// every pooled graph width. The serving process reuses cached tuning and never searches, and
/// a 27B hybrid model on one RTX 5090 captured in 34 to 52 s, past the 30 s submission bound;
/// this leaves about twice that. A reservation whose owner never answers still fails.
const CUDA_RESOURCE_TIMEOUT_US: u64 = 120_000_000;

/// Tokens of one sequence in the backend's multi-sequence prompt graph. An automatic round
/// funds one for every sequence, so a burst of short prompts enters together and shares one
/// weight pass; a model whose chunk is already that wide keeps its one-chunk round.
pub(super) const CUDA_PROMPT_SEGMENT_TOKENS: usize = 64;

/// What a program's workspace is checked against: the device's state capacity. What a pool already
/// captured is not a limit on the program, or a pool funded to its envelope would refuse to start.
pub(super) fn program_workspace_limit(
    capacity: Option<u64>,
    free: Option<u64>,
    memory: u64,
) -> u64 {
    capacity.or(free).unwrap_or(memory)
}

pub fn derive_config(
    config: &mut RuntimeConfig,
    backend: &impl BackendProvider,
    model: &ModelIr,
    registry: &KernelRegistry,
) -> Result<()> {
    config.resolve_concurrency(backend.execution_profile().as_ref())?;
    let capabilities = backend.capabilities();
    let budget = program_workspace_limit(
        backend.state_capacity_bytes()?,
        backend.free_state_bytes()?,
        capabilities.memory_bytes,
    );
    let program = infer_compiler::compile(
        ProgramId::ONE,
        infer_compiler::lower(model, backend.execution_graph(model)?, PrecisionPlan::f32())?,
        registry,
        &capabilities,
        budget,
    )?;
    config.workspace_bytes = program.workspace_bytes.max(1);
    // Preserve the backend's prompt chunk width. A smaller pooled worker splits it internally;
    // reporting that smaller width globally would make long private graphs replay half-filled.
    // CUDA without a reported profile keeps its fixed fallback width.
    let profile = backend.execution_profile();
    let width = match &profile {
        Some(profile) => Some(profile.prefill_width),
        None if capabilities.backend_kind() == BackendKind::Cuda => Some(CUDA_PREFILL_CHUNK_TOKENS),
        None => None,
    };
    if model.backbone == BackboneKind::Encoder {
        encoder_limits(config, model);
    } else if let Some(width) = width {
        let automatic = profile
            .as_ref()
            .is_some_and(|profile| profile.automatic_prefill);
        // Only CUDA replays several prompts through one multi-sequence graph.
        let segment = if capabilities.backend_kind() == BackendKind::Cuda {
            CUDA_PROMPT_SEGMENT_TOKENS
        } else {
            0
        };
        prefill_limits(config, width.max(1), automatic, segment);
    }
    // A device step often exceeds the generic 10 ms budget, and the cost model prices an unseen
    // batch shape linearly, so a second decode was always deferred and a prompt chunk was cut to
    // one token. Batched decode is bandwidth-bound, so the token budget is the real limit.
    config.gpu_budget_us = config.gpu_budget_us.max(DEVICE_STEP_BUDGET_US);
    // Cold graph capture can take as long as a device submission. The generic resource
    // default is intended for already-warm pools and is too short for JIT-backed loading.
    config.resource_timeout_us = config.submission_timeout_us;
    if capabilities.backend_kind() == BackendKind::Cuda {
        config.resource_timeout_us = config.resource_timeout_us.max(CUDA_RESOURCE_TIMEOUT_US);
    }
    if let Some(cache) = backend.kv_cache() {
        config.num_gpu_blocks = logical_pages(cache.total_blocks);
        // The engine's logical pages mirror the backend's physical blocks one for one; keeping
        // a different page size would silently re-denominate every page-based limit.
        config.block_size = cache.block_size.max(1);
    }
    config.validate()
}

/// Logical pages to track for a backend whose sequences could address `blocks` in all.
///
/// Many sequences at a long model context address far more pages than the device holds, and more
/// than the fixed ledger can. The ledger's limit is still tens of millions of resident tokens, so
/// stopping there defers no request that device memory would have admitted.
pub(super) fn logical_pages(blocks: usize) -> usize {
    if blocks > MAX_MAP_CAPACITY {
        tracing::info!(target: "infer::load", blocks, limit = MAX_MAP_CAPACITY,
            "tracking fewer logical pages than the sequences could address");
    }
    blocks.clamp(1, MAX_MAP_CAPACITY)
}

/// Keep one fixed-width prompt replay whole beside the round's ready decode requests.
/// Without this headroom a single decode trims a full chunk by one token and creates
/// another padded prompt replay for the remainder, or, when the chunk fills the whole
/// budget, every decode waits until the prompt finishes. Explicit token limits are retained.
/// An automatic round also funds `segment` prompt tokens per sequence when the backend
/// replays several prompts through one graph (zero otherwise).
pub(super) fn prefill_limits(
    config: &mut RuntimeConfig,
    width: usize,
    automatic: bool,
    segment: usize,
) {
    config.scheduler.prefill_chunk_tokens = config.scheduler.prefill_chunk_tokens.max(width);
    let decode_slots = if automatic {
        config.max_num_seqs.saturating_sub(1)
    } else {
        0
    };
    let complete_round = config
        .scheduler
        .prefill_chunk_tokens
        .saturating_add(decode_slots);
    let minimum = if automatic {
        complete_round.max(
            config
                .max_num_seqs
                .saturating_mul(segment)
                .saturating_add(decode_slots),
        )
    } else {
        complete_round
    };
    config.max_num_batched_tokens = config.max_num_batched_tokens.max(minimum);
}

/// Configure whole-sequence atomic packing for bidirectional encoder models.
fn encoder_limits(config: &mut RuntimeConfig, model: &ModelIr) {
    let token_budget = config
        .max_num_batched_tokens
        .max(ENCODER_MAX_BATCHED_TOKENS);
    config.scheduler.atomic_forward = true;
    config.scheduler.forward_chunk_tokens = model.max_sequence.min(token_budget).max(1);
    config.scheduler.max_singleton_gpu_us = config
        .scheduler
        .max_singleton_gpu_us
        .max(DEVICE_STEP_BUDGET_US);
    config.max_num_batched_tokens = token_budget;
    config.max_num_seqs = config.max_num_seqs.clamp(1, ENCODER_BATCH_SEQS);
    // Encoders hold no physical KV cache; keep enough logical pages for a full ragged batch.
    let needed_pages = token_budget
        .div_ceil(config.block_size.max(1))
        .saturating_add(ENCODER_BATCH_SEQS);
    config.num_gpu_blocks = config.num_gpu_blocks.max(needed_pages);
}
