use super::super::serving::*;
use infer_core::map::BoundedMap;
use infer_runtime::RuntimeConfig;

#[test]
fn cuda_round_funds_a_full_prompt_chunk_beside_decodes() {
    let mut config = RuntimeConfig {
        max_num_seqs: 16,
        max_num_batched_tokens: 64,
        ..RuntimeConfig::default()
    };
    prefill_limits(&mut config, 1024, true, CUDA_PROMPT_SEGMENT_TOKENS);
    assert_eq!(config.scheduler.prefill_chunk_tokens, 1024);
    assert_eq!(config.max_num_batched_tokens, 1039);
    assert_eq!(config.max_num_seqs, 16);
}

#[test]
fn cuda_round_preserves_a_larger_budget_and_single_sequence_geometry() {
    let mut config = RuntimeConfig {
        max_num_seqs: 16,
        max_num_batched_tokens: 4096,
        ..RuntimeConfig::default()
    };
    prefill_limits(&mut config, 1024, true, CUDA_PROMPT_SEGMENT_TOKENS);
    assert_eq!(config.max_num_batched_tokens, 4096);
    config.max_num_seqs = 1;
    config.max_num_batched_tokens = 64;
    prefill_limits(&mut config, 1024, true, CUDA_PROMPT_SEGMENT_TOKENS);
    assert_eq!(config.max_num_batched_tokens, 1024);
}

#[test]
fn pooled_worker_reporting_does_not_reduce_private_prompt_chunks() {
    let profile = infer_ir::ExecutionProfileInspection {
        concurrency: None,
        prefill_width: 2048,
        pooled_prefill_width: Some(1024),
        batch_width: 3,
        draft_depth: 2,
        automatic_prefill: true,
        arena_budget_bytes: 0,
        attention_profile: "bf16".into(),
        precise_prefix_positions: Some(2048),
        kernel_dispatches: Vec::new(),
        vendor_libraries: Vec::new(),
        compile_report: None,
    };
    let mut config = RuntimeConfig {
        max_num_seqs: 16,
        ..RuntimeConfig::default()
    };
    prefill_limits(
        &mut config,
        profile.prefill_width,
        profile.automatic_prefill,
        CUDA_PROMPT_SEGMENT_TOKENS,
    );
    assert_eq!(config.scheduler.prefill_chunk_tokens, 2048);
    assert_eq!(config.max_num_batched_tokens, 2063);
}

#[test]
fn explicit_cuda_token_limit_does_not_gain_decode_headroom() {
    let mut config = RuntimeConfig {
        max_num_seqs: 16,
        max_num_batched_tokens: 1024,
        ..RuntimeConfig::default()
    };
    prefill_limits(&mut config, 1024, false, CUDA_PROMPT_SEGMENT_TOKENS);
    assert_eq!(config.max_num_batched_tokens, 1024);
}

#[test]
fn automatic_round_funds_one_prompt_segment_per_sequence() {
    let mut config = RuntimeConfig {
        max_num_seqs: 16,
        ..RuntimeConfig::default()
    };
    prefill_limits(&mut config, 128, true, CUDA_PROMPT_SEGMENT_TOKENS);
    assert_eq!(config.max_num_batched_tokens, 16 * 64 + 15);
    let mut explicit = RuntimeConfig {
        max_num_seqs: 16,
        ..RuntimeConfig::default()
    };
    prefill_limits(&mut explicit, 128, false, CUDA_PROMPT_SEGMENT_TOKENS);
    assert_eq!(explicit.max_num_batched_tokens, 128);
}

#[test]
fn a_single_graph_backend_funds_its_decodes_beside_one_prompt_chunk() {
    // Metal: a derived 256-row chunk alone used to fill the round, so every decode waited
    // for the whole prompt. Without multi-sequence segments the round holds one chunk plus
    // one row per other sequence, not a second prompt chunk.
    let mut config = RuntimeConfig {
        max_num_seqs: 16,
        ..RuntimeConfig::default()
    };
    prefill_limits(&mut config, 256, true, 0);
    assert_eq!(config.scheduler.prefill_chunk_tokens, 256);
    assert_eq!(config.max_num_batched_tokens, 256 + 15);
}

#[test]
fn a_fully_funded_pool_does_not_shrink_the_program_workspace_limit() {
    assert_eq!(program_workspace_limit(Some(1000), Some(0), 9), 1000);
    assert_eq!(program_workspace_limit(None, Some(5), 9), 5);
    assert_eq!(program_workspace_limit(None, None, 9), 9);
}

/// 62 sequences at a million-token context address about two million 32-token pages, which the
/// page ledger refused, so the model could not load (#529).
#[test]
fn a_long_context_model_gets_a_ledger_that_can_be_built() {
    let addressable = 62 * (1_048_576 / 32);
    assert!(BoundedMap::<usize, ()>::new(addressable).is_err());
    let pages = logical_pages(addressable);
    assert!(BoundedMap::<usize, ()>::new(pages).is_ok());
    // One sequence's whole context still fits, and smaller pools are tracked exactly.
    assert!(pages >= 1_048_576 / 32);
    assert_eq!(logical_pages(5000), 5000);
    assert_eq!(logical_pages(0), 1);
}
