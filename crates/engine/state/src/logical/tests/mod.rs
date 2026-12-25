use infer_core::ErrorCode;

use super::*;
fn req(id: u64) -> RequestId {
    RequestId::new(id).unwrap()
}
#[test]
fn cache_miss_does_not_claim_uninitialized_tokens() {
    let mut state = SequenceStates::new(4, 4).unwrap();
    let id = state
        .reserve(req(1), StateKind::AttentionKv, 8, Some(&prefix()))
        .unwrap();
    assert_eq!(state.get(id).unwrap().committed_tokens, 0);
    state.check_invariants().unwrap();
}
fn prefix() -> PrefixKey {
    PrefixKey {
        model: ModelId::new(1).unwrap(),
        revision: "a".into(),
        precision: "bf16".into(),
        layout: "kv-v1".into(),
        tokens: vec![1, 2, 3, 4],
    }
}
#[test]
fn failed_reservation_is_atomic_and_release_is_exact() {
    let mut m = SequenceStates::new(2, 4).unwrap();
    let s = m.reserve(req(1), StateKind::AttentionKv, 8, None).unwrap();
    assert_eq!(
        m.reserve(req(2), StateKind::LinearAttention, 1, None)
            .unwrap_err()
            .code,
        ErrorCode::Capacity
    );
    m.check_invariants().unwrap();
    assert_eq!(m.snapshot().sequence_count, 1);
    m.release(s).unwrap();
    assert!(m.release(s).is_err());
    assert_eq!(m.snapshot().free_pages, 2);
}
#[test]
fn shared_prefix_survives_owner_and_cache_release() {
    let mut m = SequenceStates::new(3, 4).unwrap();
    let s = m.reserve(req(1), StateKind::AttentionKv, 8, None).unwrap();
    m.commit(s, 4).unwrap();
    m.cache_prefix(s, prefix()).unwrap();
    let t = m
        .reserve(req(2), StateKind::AttentionKv, 8, Some(&prefix()))
        .unwrap();
    m.check_invariants().unwrap();
    // Two pages each, one of them shared, plus the cached prefix's own reference to it.
    assert_eq!(m.snapshot().allocated_pages, 3);
    assert_eq!(m.snapshot().references, 5);
    m.release(s).unwrap();
    assert!(m.evict_prefix(&prefix()));
    m.check_invariants().unwrap();
    assert_eq!(m.get(t).unwrap().committed_tokens, 4);
    m.release(t).unwrap();
    m.check_invariants().unwrap();
    assert_eq!(m.snapshot().allocated_pages, 0);
    assert_eq!(m.snapshot().references, 0);
}
#[test]
fn long_reserve_cancel_sequence_has_no_leak() {
    let mut m = SequenceStates::new(256, 8).unwrap();
    let mut live = Vec::new();
    for id in 1..1000 {
        if id % 3 == 0 && !live.is_empty() {
            m.release(live.remove(0)).unwrap();
        }
        if let Ok(s) = m.reserve(
            req(id),
            StateKind::Conv,
            (usize::try_from(id % 19).unwrap_or_default()) + 1,
            None,
        ) {
            live.push(s);
        }
        m.check_invariants().unwrap();
    }
    for s in live {
        m.release(s).unwrap();
    }
    assert_eq!(m.snapshot().allocated_pages, 0);
}
#[test]
fn batch_growth_validates_all_states_before_committing_pages_or_ids() {
    let mut state = SequenceStates::new(3, 4).unwrap();
    let first = state
        .reserve_incremental(req(1), StateKind::AttentionKv, 12)
        .unwrap();
    let second = state
        .reserve_incremental(req(2), StateKind::AttentionKv, 12)
        .unwrap();
    let before = serde_json::to_value(&state).unwrap();
    assert_eq!(
        state
            .ensure_batch(&[(first, 8), (second, 8)])
            .unwrap_err()
            .code,
        ErrorCode::Capacity
    );
    assert_eq!(serde_json::to_value(&state).unwrap(), before);
    assert!(state.ensure_batch(&[(first, 4), (second, 13)]).is_err());
    assert_eq!(serde_json::to_value(&state).unwrap(), before);
    assert!(state.ensure_batch(&[(first, 4), (first, 4)]).is_err());
    assert_eq!(serde_json::to_value(&state).unwrap(), before);
    state.ensure_batch(&[(first, 8), (second, 4)]).unwrap();
    assert_eq!(state.get(first).unwrap().pages.len(), 2);
    assert_eq!(state.get(second).unwrap().pages.len(), 1);
    state.check_invariants().unwrap();
    state.release(first).unwrap();
    state.release(second).unwrap();
    assert_eq!(state.snapshot().allocated_pages, 0);
}

fn stage_two() -> StageId {
    StageId::new(2).unwrap()
}

fn pipeline_spec(carried_bytes: u64) -> Vec<StageLaneSpec> {
    vec![
        StageLaneSpec {
            stage: StageId::ONE,
            kind: StageKind::Autoregressive,
            state_kind: StateKind::AttentionKv,
            capacity_tokens: 8,
            prefix: None,
        },
        StageLaneSpec {
            stage: stage_two(),
            kind: StageKind::Streaming { carried_bytes },
            state_kind: StateKind::Conv,
            capacity_tokens: 8,
            prefix: None,
        },
    ]
}

#[test]
fn pipeline_reservation_tracks_streaming_bytes_and_rolls_back_atomically() {
    let mut state = SequenceStates::new(4, 4).unwrap();
    state.set_carried_bytes_budget(4096).unwrap();

    // Streaming carried bytes exhaustion leaves pages, bytes, and allocator cursor untouched.
    let before = serde_json::to_value(&state).unwrap();
    assert_eq!(
        state
            .reserve_pipeline(req(1), &pipeline_spec(8192))
            .unwrap_err()
            .code,
        ErrorCode::Capacity
    );
    assert_eq!(serde_json::to_value(&state).unwrap(), before);

    // Valid reservation allocates both lanes and accounts carried bytes.
    let lanes = state
        .reserve_pipeline(req(1), &pipeline_spec(4096))
        .unwrap();
    assert_eq!(lanes.len(), 2);
    assert_eq!(state.carried_bytes_used(), 4096);
    assert_eq!(state.free_carried_bytes(), 0);
    assert_eq!(state.free_pages(), 2);
    state.check_invariants().unwrap();

    // Page exhaustion on a second pipeline request rolls back cleanly.
    let mid = serde_json::to_value(&state).unwrap();
    let mut big = pipeline_spec(1024);
    big[0].capacity_tokens = 12;
    assert_eq!(
        state.reserve_pipeline(req(2), &big).unwrap_err().code,
        ErrorCode::Capacity
    );
    assert_eq!(serde_json::to_value(&state).unwrap(), mid);

    state.release_pipeline(req(1)).unwrap();
    assert_eq!(state.carried_bytes_used(), 0);
    assert_eq!(state.free_carried_bytes(), 4096);
    assert_eq!(state.snapshot().allocated_pages, 0);
    assert_eq!(state.snapshot().sequence_count, 0);
    state.check_invariants().unwrap();
}

#[test]
fn composite_pipeline_prefix_caches_and_evicts_all_stages_atomically() {
    let mut state = SequenceStates::new(10, 4).unwrap();
    let specs = vec![
        StageLaneSpec {
            stage: StageId::ONE,
            kind: StageKind::Autoregressive,
            state_kind: StateKind::AttentionKv,
            capacity_tokens: 8,
            prefix: None,
        },
        StageLaneSpec {
            stage: stage_two(),
            kind: StageKind::Autoregressive,
            state_kind: StateKind::AttentionKv,
            capacity_tokens: 8,
            prefix: None,
        },
    ];
    let lanes = state.reserve_pipeline(req(1), &specs).unwrap();
    state.commit(lanes[0].1, 4).unwrap();
    state.commit(lanes[1].1, 4).unwrap();
    let key = prefix();
    state
        .cache_pipeline_prefix(
            key.clone(),
            &[(StageId::ONE, lanes[0].1, 4), (stage_two(), lanes[1].1, 4)],
        )
        .unwrap();
    state.check_invariants().unwrap();
    // 4 owned pages (2 per stage) + 2 cached references (1 per stage).
    assert_eq!(state.snapshot().allocated_pages, 4);
    assert_eq!(state.snapshot().references, 6);

    let mut reuse_specs = specs;
    reuse_specs[0].prefix = Some(key.clone());
    reuse_specs[1].prefix = Some(key.clone());
    let lanes2 = state.reserve_pipeline(req(2), &reuse_specs).unwrap();
    assert_eq!(state.get(lanes2[0].1).unwrap().committed_tokens, 4);
    assert_eq!(state.get(lanes2[1].1).unwrap().committed_tokens, 4);
    state.check_invariants().unwrap();

    state.release_pipeline(req(1)).unwrap();
    assert!(state.evict_prefix(&key));
    state.check_invariants().unwrap();
    assert_eq!(state.snapshot().allocated_pages, 4);

    state.release_pipeline(req(2)).unwrap();
    assert_eq!(state.snapshot().allocated_pages, 0);
    assert_eq!(state.snapshot().references, 0);
    state.check_invariants().unwrap();
}
