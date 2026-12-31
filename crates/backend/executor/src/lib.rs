//! Device-independent physical state ownership and KV page orchestration for backends.
mod arena;
mod checkpoint;
mod completion;
mod concurrency;
mod executor;
mod flight;
mod io;
mod kv;
mod probes;
mod readout;
mod record;
mod replay;
mod sampling;
mod sequence;
mod speculation;
#[cfg(test)]
mod tests;

pub use arena::{
    EncodingUndo, KvAllocation, StateArena, StateArenaConfig, allocate_kv, kv_block_layout,
};
pub use checkpoint::{
    CHECKPOINT_SIZE_LIMIT_FACTOR, Checkpoint, RestoredBlock, SavedSequence, capture_sequence,
    check_checkpoint_size, restore_sequence,
};
pub use completion::{
    CompletionFlight, CompletionNotification, CompletionTicket, FAULT_PROBE_INTERVAL,
    validate_step_batch,
};
pub use concurrency::{
    EncoderConcurrency, MAX_ENCODER_CONCURRENT_SEQS, PoolCaptureFallback, candidate_pool_capacity,
    derive_encoder_concurrency, effective_pool_envelope, logical_kv_blocks, pool_capture_fallback,
    pool_retry_budget, pooled_envelope, prefix_reserve, roofline_concurrency_bound,
    should_restore_baseline_pool, widest_self_funded,
};
pub use executor::{Executor, ModelBinding, RuntimeState};
pub use flight::{CompletedStep, FlightId, StepCommit, StepFlight, StepPoll, StepTicket};
pub use io::IdleBufferIo;
pub use kv::KvElement;
pub use probes::ProbeRing;
pub use readout::{
    COMPLETION_POOL_SIZE, GREEDY_WORDS, MAX_TICKET_TASKS, OutputPool, ReadoutTask, greedy_readout,
    greedy_readout_for_record,
};
pub use record::{
    SavedRecord, SequenceRecord, check_ownership, check_saved_record, check_saved_tokens,
    has_media_prefix_keys,
};
pub use replay::{
    BatchDispatch, CutTasks, MIN_PLAIN_BATCH_DECODES, MIN_RAGGED_TASKS, RaggedItem, RaggedLimits,
    RaggedRole, RaggedSequenceState, SequenceDispatchFacts, SlotBinding, SlotPoolDispatch,
    TaskDispatch, classify_dispatch_task, is_compact_readout, next_prefill_chunk, pending_run,
    select_batched_decode_indices, select_dispatch, task_token_reach,
};
pub use sampling::{
    SAMPLE_DRAFT_WORDS, decode_sample_decisions, decode_sample_decisions_into, decode_sample_rows,
    device_sample_token, draft_sample_rows, greedy_argmax, pack_draft_rows_into,
    pack_sample_rows_into, verify_sample_rows, verify_target_decisions,
};
pub use sequence::{CachedPrefix, PendingPrefix, SequenceState};
pub use speculation::{
    BLOCK_DRAFT_BREAKEVEN_MILLIS, DEFAULT_BREAKEVEN_MILLIS, SpeculationSession, TargetRollback,
    VerifyTransition, committed_len_after_verify, draft_ingest_skip, draft_window_end,
    settle_verify, unaccepted_tail, verified_model_output, window_boundary,
};
