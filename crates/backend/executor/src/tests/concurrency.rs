use crate::{
    EncoderConcurrency, MAX_ENCODER_CONCURRENT_SEQS, PoolCaptureFallback, candidate_pool_capacity,
    derive_encoder_concurrency, effective_pool_envelope, logical_kv_blocks, pool_capture_fallback,
    pool_retry_budget, pooled_envelope, prefix_reserve, roofline_concurrency_bound,
    should_restore_baseline_pool, widest_self_funded,
};
use infer_core::Result;
use infer_ir::OutputReadout;

#[test]
fn roofline_concurrency_bound_scales_monotonically_and_guards_bounds() -> Result<()> {
    assert_eq!(roofline_concurrency_bound(160, 20, 100, 10, 1)?, Some(80));
    assert_eq!(roofline_concurrency_bound(160, 20, 200, 10, 1)?, Some(160));
    assert_eq!(roofline_concurrency_bound(160, 20, 100, 20, 1)?, Some(40));
    assert_eq!(roofline_concurrency_bound(160, 20, 100, 10, 3)?, Some(27));
    assert_eq!(roofline_concurrency_bound(1, 1000, 1, 1000, 8)?, Some(1));
    assert_eq!(roofline_concurrency_bound(0, 0, 0, 0, 0)?, None);

    for invalid in [
        (0, 1, 1, 1, 1),
        (1, 1, 0, 1, 1),
        (1, 1, 1, 0, 1),
        (1, 1, 1, 1, 0),
        (u128::MAX, 1, 2, 1, 1),
    ] {
        assert!(
            roofline_concurrency_bound(invalid.0, invalid.1, invalid.2, invalid.3, invalid.4)
                .is_err()
        );
    }
    Ok(())
}

/// A 2B model reaches its crossover while a step is still far below a millisecond; a 27B one
/// spends long enough on its weights that the crossover stays the bound.
#[test]
fn short_steps_widen_the_bound_past_the_crossover() -> Result<()> {
    const PEAK: u128 = 400_000_000_000_000;
    const BANDWIDTH: u128 = 1_800_000_000_000;
    let bound = |parameters: u128| {
        roofline_concurrency_bound(parameters / 2, 2 * parameters, PEAK, BANDWIDTH, 3)
    };
    let crossover = 19;
    assert!(bound(2_000_000_000)? > Some(10 * crossover));
    assert_eq!(bound(27_000_000_000)?, Some(crossover));
    Ok(())
}

#[test]
fn derive_encoder_concurrency_clamps_by_memory_compute_and_protocol_cap() -> Result<()> {
    const GIB: u64 = 1024 * 1024 * 1024;
    let bytes_per_tok = 57_352;

    let small = derive_encoder_concurrency(6 * GIB, 46, bytes_per_tok)?;
    assert_eq!(small.compute_bound, 128);
    assert!(small.memory_bound < small.compute_bound);
    assert_eq!(small.selected, small.memory_bound);

    let mid = derive_encoder_concurrency(14 * GIB, 58, bytes_per_tok)?;
    assert_eq!(mid.compute_bound, 128);
    assert_eq!(mid.selected, 128);

    let high = derive_encoder_concurrency(27 * GIB, 170, bytes_per_tok)?;
    assert_eq!(
        high,
        EncoderConcurrency {
            selected: MAX_ENCODER_CONCURRENT_SEQS,
            memory_bound: high.memory_bound,
            compute_bound: MAX_ENCODER_CONCURRENT_SEQS,
        }
    );

    assert!(derive_encoder_concurrency(0, 64, bytes_per_tok).is_err());
    assert!(derive_encoder_concurrency(8 * GIB, 64, 0).is_err());
    assert!(derive_encoder_concurrency(8 * GIB, 64, usize::MAX).is_err());
    Ok(())
}

#[test]
fn pool_capacity_envelope_retry_and_fallback_policies_hold() {
    const LIMIT: usize = 8192;
    assert_eq!(
        candidate_pool_capacity(
            [(128, OutputReadout::Logits), (129, OutputReadout::Full)].into_iter(),
            LIMIT,
        ),
        None
    );
    assert_eq!(
        candidate_pool_capacity(
            [
                (128, OutputReadout::Logits),
                (LIMIT + 1, OutputReadout::Logits),
                (129, OutputReadout::Logits),
            ]
            .into_iter(),
            LIMIT,
        ),
        Some(256)
    );
    assert_eq!(
        candidate_pool_capacity(
            [
                (40_959, OutputReadout::Logits),
                (40_959, OutputReadout::Logits)
            ]
            .into_iter(),
            40_960,
        ),
        Some(40_960)
    );

    assert_eq!(pooled_envelope(1_000, 100, 40, 20), 60);
    assert_eq!(pooled_envelope(1_000, 100, 0, 20), 120);
    assert_eq!(pooled_envelope(50, 100, 0, 20), 50);
    assert_eq!(pooled_envelope(1_000, 100, 101, 20), 0);

    // Retry budget does not double-subtract unquoted overhead across attempts and shrinks monotonically.
    let first = pool_retry_budget(100, 100, 99, 119, 8);
    assert_eq!(first, 80);
    let second = pool_retry_budget(100, first, 79, 99, 8);
    assert_eq!(second, 72);
    assert_eq!(pool_retry_budget(100, 100, 100, 100, 0), 99);

    assert_eq!(effective_pool_envelope(true, 100, 80), 100);
    assert_eq!(effective_pool_envelope(false, 100, 80), 80);

    assert_eq!(
        pool_capture_fallback(true, false),
        PoolCaptureFallback::Fatal
    );
    assert_eq!(
        pool_capture_fallback(false, true),
        PoolCaptureFallback::RejectCapacity
    );
    assert_eq!(
        pool_capture_fallback(false, false),
        PoolCaptureFallback::ContinuePrivate
    );

    assert!(!should_restore_baseline_pool(0, true, false));
    assert!(should_restore_baseline_pool(512, true, true));
    assert!(should_restore_baseline_pool(512, false, false));
    assert!(!should_restore_baseline_pool(512, false, true));

    assert_eq!(logical_kv_blocks(0, Some((16, 8192)), 32_768, 32), 4096);
    assert_eq!(logical_kv_blocks(5000, None, 32_768, 32), 5000);
    assert_eq!(logical_kv_blocks(0, None, 32_768, 32), 1024);
    assert_eq!(logical_kv_blocks(42, Some((4, 64)), 64, 0), 42);
}

/// A pool of up to eight 100-byte slots (four-slot ladder) sharing 1000 bytes of funding.
fn slots_of(slot: u64) -> impl Fn(u64) -> Option<(usize, usize)> {
    move |funding| {
        [8_usize, 4, 1]
            .into_iter()
            .find(|width| *width as u64 * slot <= funding)
            .map(|width| (width, 2048))
    }
}

#[test]
fn a_prefix_reserve_that_costs_no_slot_is_kept_whole() {
    assert_eq!(prefix_reserve((200, 20), 1000, true, slots_of(100)), 200);
    assert_eq!(prefix_reserve((200, 20), 1000, false, slots_of(100)), 200);
}

#[test]
fn a_prefix_reserve_halves_before_it_narrows_the_pool() {
    // 8 * 115 = 920 leaves 80: 200 -> 100 -> 60, three snapshots.
    assert_eq!(prefix_reserve((200, 20), 1000, true, slots_of(115)), 60);
}

#[test]
fn only_a_long_request_narrows_the_pool_for_a_working_cache() {
    // Eight slots leave room for one snapshot, or for none.
    assert_eq!(prefix_reserve((200, 20), 1000, true, slots_of(122)), 60);
    assert_eq!(prefix_reserve((200, 20), 1000, false, slots_of(124)), 0);
    // A short request settles for the one.
    assert_eq!(prefix_reserve((200, 20), 1000, false, slots_of(122)), 20);
}

#[test]
fn no_prefix_reserve_leaves_a_request_without_a_pool() {
    // One slot takes all the memory there is.
    let single = |funding: u64| (funding >= 1000).then_some((1, 2048));
    assert_eq!(prefix_reserve((200, 20), 1000, true, single), 0);
    assert_eq!(prefix_reserve((0, 0), 1000, true, slots_of(100)), 0);
}

#[test]
fn states_are_bounded_by_the_slots_their_own_reservations_leave() -> Result<()> {
    // Each state reserves 40 bytes and each slot takes 60 of 1000.
    let beside = |budget: usize| move |states: usize| Ok(budget.saturating_sub(states * 40) / 60);
    assert_eq!(widest_self_funded(62, beside(1000))?, 10);
    assert_eq!(widest_self_funded(8, beside(1000))?, 8);
    assert_eq!(widest_self_funded(62, beside(50))?, 0);
    assert_eq!(widest_self_funded(0, beside(1000))?, 0);
    Ok(())
}

#[test]
fn a_reserve_holds_whole_snapshots_or_nothing() {
    // The device allows less than one snapshot: keeping it would only shrink the pool.
    assert_eq!(prefix_reserve((90, 100), 1_000, true, |_| Some((4, 1))), 0);
    // Three snapshots leave no pool at all, one does.
    let shape = |funding: u64| (funding >= 850).then_some((2, 1));
    assert_eq!(prefix_reserve((300, 100), 1_000, true, shape), 100);
}
