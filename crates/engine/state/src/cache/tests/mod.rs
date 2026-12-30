use super::{
    ColdRestore, EvictionPolicy, PrefixCache, PrefixDemote, PrefixId, PrefixRecency,
    PrefixSnapshot, PrefixTier, SnapshotScan, TieredPrefixCache,
};
#[test]
fn clock_rollover_keeps_eviction_order_independent_of_hash_iteration() {
    let mut cache = PrefixCache::new(b"rollover", 2, 100, 16).unwrap();
    for value in 0..16_u32 {
        cache.insert(vec![value, value], value, 4).unwrap();
    }
    assert_eq!(cache.lookup(&[0, 0], 2), Some(0));
    cache.clock = u64::MAX;
    assert_eq!(cache.lookup(&[2, 2], 2), Some(2));
    let expected = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 2];
    for value in expected {
        assert_eq!(cache.evict_oldest(), Some(value));
    }
    assert!(cache.is_empty());
    assert_eq!(cache.bytes(), 0);
}

#[test]
fn forced_fingerprint_collision_cannot_restore_different_tokens() {
    let mut cache = PrefixCache::new(b"collision", 2, 100, 16).unwrap();
    cache.insert(vec![1, 2], 10, 4).unwrap();
    let original = cache.key(&[1, 2]);
    let collision = cache.key(&[9, 8]);
    // Put a real entry under the other tokens' fingerprint to force the index collision.
    let entry = cache.entries.remove(&original).unwrap();
    cache.lru.remove(PrefixId(original), entry.touched);
    cache.lru.insert(PrefixId(collision), entry.touched);
    cache.entries.insert(collision, entry);
    assert!(!cache.contains(&[9, 8]));
    assert!(!cache.contains_where(&[9, 8], |_| panic!("token mismatch must short-circuit")));
    assert_eq!(cache.matched_tokens(&[9, 8, 7], 3), 0);
    assert_eq!(
        cache.lookup_where(&[9, 8], 2, |_| panic!("token mismatch must short-circuit")),
        None
    );
    assert_eq!(cache.hits, 0);
    assert_eq!(cache.bytes(), 4);
    assert_eq!(cache.insert(vec![9, 8], 20, 8).unwrap(), vec![10]);
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.bytes(), 8);
    assert_eq!(cache.lookup(&[9, 8], 2), Some(20));
    assert_eq!(cache.evict_oldest(), Some(20));
    assert!(cache.is_empty());
    assert_eq!(cache.bytes(), 0);
}

#[test]
fn incremental_boundaries_match_publication_for_partial_and_long_prefixes() {
    let tokens: Vec<u32> = (0..257).map(|i| i % 17).collect();
    for block_size in [1, 2, 16, 64] {
        let cache = PrefixCache::<u32>::new(b"boundaries", block_size, 100, 16).unwrap();
        for (length, key) in cache.keys(&tokens) {
            assert_eq!(key, cache.key(&tokens[..length]));
        }
    }
    let mut cache = PrefixCache::new(b"long", 16, 100, 16).unwrap();
    for length in [16, 32, 128, 256] {
        cache.insert(tokens[..length].to_vec(), length, 4).unwrap();
    }
    assert_eq!(cache.lookup(&tokens, 257), Some(256));
    assert_eq!(cache.lookup(&tokens, 255), Some(128));
    assert_eq!(cache.lookup(&tokens, 15), None);
    assert_eq!(
        cache.lookup_where(&tokens, 257, |length| *length <= 32),
        Some(32)
    );
    let mut changed = tokens;
    changed[16] = 99;
    assert_eq!(cache.lookup(&changed, 257), Some(16));
}

#[test]
fn snapshot_queue_keeps_lru_order_across_clock_rollover() {
    use super::SnapshotScan;
    let mut cache = PrefixCache::with_policy(b"rollover-scan", 2, 100, 16, SnapshotScan).unwrap();
    for value in 0..16_u32 {
        cache.insert(vec![value, value], value, 4).unwrap();
    }
    assert_eq!(cache.lookup(&[0, 0], 2), Some(0));
    cache.clock = u64::MAX;
    assert_eq!(cache.lookup(&[2, 2], 2), Some(2));
    for value in [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 2] {
        assert_eq!(cache.evict_oldest(), Some(value));
    }
    assert!(cache.is_empty());
}

#[test]
fn exhausted_snapshot_ids_preserve_live_entries_and_allow_replacement() {
    use super::SnapshotScan;
    let mut cache = PrefixCache::with_policy(b"ids", 2, 8, 2, SnapshotScan).unwrap();
    cache.insert(vec![1, 2], 10, 4).unwrap();
    cache.next_id = [u64::MAX; 2];
    assert!(cache.insert(vec![3, 4], 20, 4).is_err());
    assert_eq!(
        (cache.len(), cache.bytes(), cache.cached_tokens()),
        (1, 4, 2)
    );
    assert_eq!(cache.lookup(&[1, 2], 2), Some(10));
    assert_eq!(cache.insert(vec![1, 2], 30, 4).unwrap(), vec![10]);
    assert_eq!(cache.evict_oldest(), Some(30));
}

#[test]
fn a_snapshot_scan_keeps_exact_positions_and_a_block_index_does_not() {
    // A turn ends wherever its last generated token falls, not on a block.
    let mut scan = PrefixCache::with_policy(b"exact", 4, 100, 4, SnapshotScan).unwrap();
    assert_eq!(
        scan.insert(vec![1, 2, 3, 4, 5, 6], 7, 4).unwrap(),
        Vec::<u32>::new()
    );
    assert_eq!(scan.lookup(&[1, 2, 3, 4, 5, 6, 9, 9], 7), Some(7));
    assert_eq!(
        scan.lookup(&[1, 2, 3, 4, 5, 9], 6),
        None,
        "a shorter partial match is not a hit"
    );
    assert_eq!(
        scan.lookup(&[1, 2, 3, 4, 5, 6, 9], 5),
        None,
        "beyond the maximum"
    );
    let mut blocks = PrefixCache::new(b"blocks", 4, 100, 4).unwrap();
    assert!(blocks.insert(vec![1, 2, 3, 4, 5, 6], 7, 4).is_err());
    assert!(scan.insert(Vec::new(), 8, 4).is_err());
}

#[test]
fn pinned_and_reused_entries_resist_cold_eviction_scans() {
    let mut cache = PrefixCache::with_policy(b"gov", 4, 200, 2, SnapshotScan)
        .unwrap()
        .with_eviction_policy(EvictionPolicy::ReuseAware);
    assert_eq!(
        cache.insert(vec![1, 2, 3, 4], 10, 50).unwrap(),
        Vec::<u32>::new()
    );
    assert_eq!(
        cache.insert(vec![5, 6, 7, 8], 20, 50).unwrap(),
        Vec::<u32>::new()
    );
    // Reusing entry 10 gives it heat; a new cold entry 30 evicts un-reused 20 first.
    assert_eq!(cache.lookup(&[1, 2, 3, 4], 4), Some(10));
    let evicted = cache.insert(vec![9, 10, 11, 12], 30, 50).unwrap();
    assert_eq!(evicted, vec![20]);
    assert!(cache.contains(&[1, 2, 3, 4]));

    // Pinning protects entry 10 even when another cold entry arrives.
    assert!(cache.pin(&[1, 2, 3, 4]));
    assert_eq!(cache.pinned_count(), 1);
    let evicted = cache.insert(vec![13, 14, 15, 16], 40, 50).unwrap();
    assert_eq!(evicted, vec![30]);
    assert!(cache.contains(&[1, 2, 3, 4]));

    // When all entries are pinned, new publications are gracefully rejected without panic.
    assert!(cache.pin(&[13, 14, 15, 16]));
    let rejected = cache.insert(vec![17, 18, 19, 20], 50, 50).unwrap();
    assert_eq!(rejected, vec![50]);
    assert!(cache.unpin(&[1, 2, 3, 4]));
    assert!(cache.unpin(&[13, 14, 15, 16]));
    assert_eq!(cache.pinned_count(), 0);
}

#[test]
fn tiered_prefix_cache_demotes_hot_victims_and_promotes_cold_hits() {
    struct MockDemote;
    impl PrefixDemote<u32, u32> for MockDemote {
        type Error = infer_core::Error;
        fn demote(&mut self, _tokens: &[u32], hot: u32) -> Result<Option<(u32, u64)>, Self::Error> {
            Ok(Some((hot + 1000, 10)))
        }
    }
    struct MockTier;
    impl PrefixTier<u32, u32> for MockTier {
        type Output = u32;
        type Error = infer_core::Error;
        fn compatible_hot(&self, _: &[u32], _: &u32) -> bool {
            true
        }
        fn compatible_cold(&self, _: &[u32], _: &u32) -> bool {
            true
        }
        fn reuse_hot(&mut self, _: &[u32], hot: &u32) -> Result<u32, Self::Error> {
            Ok(*hot)
        }
        fn reuse_cold(
            &mut self,
            _: &[u32],
            cold: &u32,
        ) -> Result<ColdRestore<u32, u32>, Self::Error> {
            Ok(ColdRestore {
                output: *cold,
                promoted: Some((*cold - 1000, 10)),
            })
        }
    }

    let mut tiered =
        TieredPrefixCache::with_policy(b"tier", 4, (10, 1), (100, 4), SnapshotScan).unwrap();
    let mut demoter = MockDemote;
    let _ = tiered
        .publish_with(
            PrefixSnapshot {
                tokens: vec![1, 2, 3, 4],
                value: 1,
                bytes: 10,
            },
            &mut demoter,
        )
        .unwrap();
    // Publishing a second entry evicts the first from hot and demotes it into cold.
    let _ = tiered
        .publish_with(
            PrefixSnapshot {
                tokens: vec![5, 6, 7, 8],
                value: 2,
                bytes: 10,
            },
            &mut demoter,
        )
        .unwrap();
    assert_eq!(tiered.demotions, 1);
    assert_eq!(tiered.hot().len(), 1);
    assert_eq!(tiered.cold().len(), 1);

    // Querying the demoted prefix restores from cold. The hot tier is full, and its entry has no
    // copy in the host tier, so the restored one is not promoted over it.
    let mut tier = MockTier;
    let hit = tiered
        .reuse_tiered(&[1, 2, 3, 4, 99], 5, &mut tier)
        .unwrap();
    assert_eq!(hit, Some(1001));
    assert_eq!((tiered.cold_hits, tiered.promotions), (1, 0));
    assert!(tiered.hot().contains(&[5, 6, 7, 8]));
    // Once the hot tier has room, the next restore is promoted.
    assert!(tiered.evict_hot_with(&mut demoter).unwrap());
    let again = tiered
        .reuse_tiered(&[1, 2, 3, 4, 99], 5, &mut tier)
        .unwrap();
    assert_eq!(again, Some(1001));
    assert_eq!((tiered.cold_hits, tiered.promotions), (2, 1));
    let hot_hit = tiered
        .reuse_tiered(&[1, 2, 3, 4, 99], 5, &mut tier)
        .unwrap();
    assert_eq!(hot_hit, Some(1));
    assert_eq!(tiered.hot_hits, 1);
}

/// Republishing a prefix replaces its hot snapshot in place. The replaced one is not demoted: a
/// demoter would release storage the new snapshot shares with it.
#[test]
fn republishing_a_prefix_does_not_demote_the_snapshot_it_replaces() {
    struct Demoted(Vec<Vec<u32>>);
    impl PrefixDemote<u32, u32> for Demoted {
        type Error = infer_core::Error;
        fn demote(&mut self, tokens: &[u32], hot: u32) -> Result<Option<(u32, u64)>, Self::Error> {
            self.0.push(tokens.to_vec());
            Ok(Some((hot, 10)))
        }
    }
    let mut tiered =
        TieredPrefixCache::with_policy(b"tier", 4, (100, 4), (100, 4), SnapshotScan).unwrap();
    let mut demoted = Demoted(Vec::new());
    for value in [1, 2] {
        let _ = tiered
            .publish_with(
                PrefixSnapshot {
                    tokens: vec![1, 2, 3, 4],
                    value,
                    bytes: 10,
                },
                &mut demoted,
            )
            .unwrap();
    }
    assert_eq!(demoted.0, Vec::<Vec<u32>>::new());
    assert_eq!(tiered.hot().values().collect::<Vec<_>>(), [&2]);
    assert_eq!(tiered.cold().len(), 0);
}

#[test]
fn reuse_aware_eviction_prefers_evicting_shorter_cold_prefix_over_longer_prefix() {
    let mut cache = PrefixCache::with_policy(b"cost-aware", 4, 300, 2, SnapshotScan)
        .unwrap()
        .with_eviction_policy(EvictionPolicy::ReuseAware);
    let long_prefix: Vec<u32> = (1..=16).collect();
    let short_prefix: Vec<u32> = vec![101, 102, 103, 104];
    let newcomer: Vec<u32> = vec![201, 202, 203, 204];
    // Insert the expensive 16-token prefix first (older in LRU), then the cheap 4-token prefix.
    assert_eq!(
        cache.insert(long_prefix.clone(), 1_u32, 100).unwrap(),
        Vec::<u32>::new()
    );
    assert_eq!(
        cache.insert(short_prefix, 2_u32, 100).unwrap(),
        Vec::<u32>::new()
    );
    assert!(cache.has_evictable());
    // Neither entry has hits yet; cost-weighted ReuseAware must evict the cheaper 4-token entry.
    let evicted = cache.insert(newcomer.clone(), 3, 100).unwrap();
    assert_eq!(evicted, vec![2]);
    assert!(cache.contains(&long_prefix));
    assert!(cache.contains(&newcomer));
    // Pinning all entries rejects new publications and tracks pin_rejections.
    assert!(cache.pin(&long_prefix));
    assert!(cache.pin(&newcomer));
    assert!(!cache.has_evictable());
    let rejected = cache.insert(vec![301, 302, 303, 304], 4, 100).unwrap();
    assert_eq!(rejected, vec![4]);
    assert_eq!(cache.pin_rejections, 1);
}

#[test]
fn tiered_publish_pinned_protects_until_follower_reuse_and_bounds_ring() {
    struct NoColdDemote;
    impl PrefixDemote<u32, u32> for NoColdDemote {
        type Error = infer_core::Error;
        fn demote(&mut self, _: &[u32], _: u32) -> Result<Option<(u32, u64)>, Self::Error> {
            Ok(None)
        }
    }
    struct DirectHotTier;
    impl PrefixTier<u32, u32> for DirectHotTier {
        type Output = u32;
        type Error = infer_core::Error;
        fn compatible_hot(&self, _: &[u32], _: &u32) -> bool {
            true
        }
        fn compatible_cold(&self, _: &[u32], _: &u32) -> bool {
            false
        }
        fn reuse_hot(&mut self, _: &[u32], hot: &u32) -> Result<u32, Self::Error> {
            Ok(*hot)
        }
        fn reuse_cold(&mut self, _: &[u32], _: &u32) -> Result<ColdRestore<u32, u32>, Self::Error> {
            unreachable!("cold tier unused in this test")
        }
    }

    let mut tiered =
        TieredPrefixCache::with_policy(b"pin-ring", 4, (20, 2), (100, 4), SnapshotScan).unwrap();
    let mut demoter = NoColdDemote;
    let shared = vec![1, 2, 3, 4];
    let _ = tiered
        .publish_pinned_with(
            PrefixSnapshot {
                tokens: shared.clone(),
                value: 11,
                bytes: 10,
            },
            &mut demoter,
        )
        .unwrap();
    assert_eq!(tiered.hot().pinned_count(), 1);
    // Two unrelated unpinned publishes fill and evict each other without evicting the pinned shared prefix.
    for (idx, val) in [(20_u32, 22_u32), (30_u32, 33_u32)] {
        let _ = tiered
            .publish_with(
                PrefixSnapshot {
                    tokens: vec![idx, idx + 1, idx + 2, idx + 3],
                    value: val,
                    bytes: 10,
                },
                &mut demoter,
            )
            .unwrap();
    }
    assert!(tiered.hot().contains(&shared));
    assert!(tiered.has_evictable_hot());
    // First follower hot reuse automatically releases the coalesce pin.
    let mut tier = DirectHotTier;
    assert_eq!(
        tiered
            .reuse_tiered(&[1, 2, 3, 4, 99], 5, &mut tier)
            .unwrap(),
        Some(11)
    );
    assert_eq!(tiered.hot().pinned_count(), 0);

    // Bounded pin ring rotates oldest pins out so cancelled followers never leak pins.
    let mut wide =
        TieredPrefixCache::with_policy(b"ring-cap", 4, (200, 20), (100, 4), SnapshotScan).unwrap();
    for idx in 0..12_u32 {
        let _ = wide
            .publish_pinned_with(
                PrefixSnapshot {
                    tokens: vec![idx, idx + 1, idx + 2, idx + 3],
                    value: idx,
                    bytes: 10,
                },
                &mut demoter,
            )
            .unwrap();
    }
    assert_eq!(wide.hot().pinned_count(), 8);
    assert!(wide.has_evictable_hot());
}

#[test]
fn memory_pressure_reclaims_prefixes_held_for_followers() -> Result<(), infer_core::Error> {
    struct KeepCold;
    impl PrefixDemote<u32, u32> for KeepCold {
        type Error = infer_core::Error;
        fn demote(&mut self, _: &[u32], hot: u32) -> Result<Option<(u32, u64)>, Self::Error> {
            Ok(Some((hot, 10)))
        }
    }

    let mut tiered =
        TieredPrefixCache::with_policy(b"pressure", 4, (200, 20), (200, 20), SnapshotScan)?;
    let prefix = |idx: u32| vec![idx, idx + 1, idx + 2, idx + 3];
    for idx in [10, 20, 30] {
        let _ = tiered.publish_pinned_with(
            PrefixSnapshot {
                tokens: prefix(idx),
                value: idx,
                bytes: 10,
            },
            &mut KeepCold,
        )?;
    }
    assert!(tiered.pin_hot(&prefix(30)));
    assert_eq!(tiered.hot().pinned_count(), 3);

    // Oldest first, each demoted so its follower can still restore it.
    assert!(tiered.has_evictable_hot());
    assert!(tiered.evict_hot_with(&mut KeepCold)?);
    assert!(!tiered.hot().contains(&prefix(10)));
    assert!(tiered.hot().contains(&prefix(20)));
    assert!(tiered.cold().contains(&prefix(10)));
    assert!(tiered.evict_hot_with(&mut KeepCold)?);
    // An entry an active owner pins stays, and eviction ends instead of looping.
    assert!(!tiered.evict_hot_with(&mut KeepCold)?);
    assert!(tiered.hot().contains(&prefix(30)));
    assert!(!tiered.has_evictable_hot());
    Ok(())
}

#[test]
fn set_budget_evicts_oldest_unpinned_entries() -> Result<(), infer_core::Error> {
    let mut cache = PrefixCache::new(b"shrink-budget", 4, 100, 16)?;
    let _ = cache.insert(vec![1, 2, 3, 4], 1_u32, 30)?;
    let _ = cache.insert(vec![5, 6, 7, 8], 2_u32, 30)?;
    let _ = cache.insert(vec![9, 10, 11, 12], 3_u32, 30)?;
    assert_eq!(cache.bytes(), 90);
    let evicted = cache.set_budget(60);
    assert_eq!(evicted, vec![1]);
    assert_eq!(cache.bytes(), 60);
    assert_eq!(cache.cached_tokens(), 8);
    assert!(!cache.contains(&[1, 2, 3, 4]));
    assert!(cache.contains(&[5, 6, 7, 8]));
    assert!(cache.contains(&[9, 10, 11, 12]));
    Ok(())
}

#[test]
fn retain_entries_prunes_unmatched_and_updates_accounting() -> Result<(), infer_core::Error> {
    let mut cache = PrefixCache::new(b"retain-entries", 4, 200, 16)?;
    let _ = cache.insert(vec![1, 2, 3, 4], true, 20)?;
    let _ = cache.insert(vec![5, 6, 7, 8], false, 30)?;
    let _ = cache.insert(vec![9, 10, 11, 12], false, 40)?;
    let removed = cache.retain_entries(|_, keep| *keep);
    assert_eq!(removed.len(), 2);
    assert_eq!(cache.bytes(), 20);
    assert_eq!(cache.cached_tokens(), 4);
    assert_eq!(cache.evictions, 2);
    assert!(cache.contains(&[1, 2, 3, 4]));
    assert!(!cache.contains(&[5, 6, 7, 8]));
    assert!(!cache.contains(&[9, 10, 11, 12]));
    Ok(())
}

/// Publish the steps of a prompt of `blocks` two-token blocks that starts with `lead`.
fn publish_steps(cache: &mut PrefixCache<u32>, lead: u32, blocks: u32) {
    let prompt: Vec<u32> = (0..2 * blocks).map(|index| lead + index).collect();
    for end in (2..=prompt.len()).step_by(2) {
        cache.insert(prompt[..end].to_vec(), lead, 1).unwrap();
    }
}

#[test]
fn the_steps_of_one_long_prompt_do_not_push_out_other_conversations() {
    for policy in [EvictionPolicy::Lru, EvictionPolicy::ReuseAware] {
        // Room for six snapshots; every prompt leaves five.
        let mut cache = PrefixCache::new(b"steps", 2, 6, 64)
            .unwrap()
            .with_eviction_policy(policy);
        for lead in [100, 200, 300, 400] {
            publish_steps(&mut cache, lead, 5);
        }
        for lead in [100, 200, 300, 400] {
            let next: Vec<u32> = (lead..lead + 12).collect();
            assert_eq!(cache.matched_tokens(&next, 12), 10, "{policy:?} {lead}");
        }
    }
}

#[test]
fn a_prefix_that_requests_branch_from_outlives_the_steps_past_it() {
    let mut cache = PrefixCache::new(b"branch", 2, 3, 64).unwrap();
    cache.insert(vec![1, 2], 0, 1).unwrap();
    for lead in 10..20 {
        assert_eq!(cache.lookup(&[1, 2, lead, lead], 4), Some(0), "{lead}");
        cache.insert(vec![1, 2, lead, lead], lead, 1).unwrap();
    }
    assert!(cache.contains(&[1, 2]));
}

#[test]
fn the_next_turn_replaces_its_own_conversation_first() {
    let mut cache = PrefixCache::new(b"turns", 2, 3, 64).unwrap();
    for lead in [10, 20, 30] {
        cache.insert(vec![lead, lead], lead, 1).unwrap();
    }
    assert_eq!(cache.insert(vec![30, 30, 1, 1], 31, 1).unwrap(), vec![30]);
    assert!(cache.contains(&[10, 10]) && cache.contains(&[20, 20]));
}

#[test]
fn a_shared_prefix_spared_by_an_eviction_is_not_the_next_victim() {
    let mut cache = PrefixCache::new(b"spared", 2, 100, 64)
        .unwrap()
        .with_eviction_policy(EvictionPolicy::ReuseAware);
    cache.insert(vec![1, 2], 0, 1).unwrap();
    cache.lookup(&[1, 2, 3, 3], 4).unwrap();
    cache.lookup(&[1, 2, 4, 4], 4).unwrap();
    cache.insert(vec![1, 2, 3, 3], 3, 1).unwrap();
    cache.insert(vec![1, 2, 4, 4], 4, 1).unwrap();
    cache.evict_oldest().unwrap();
    cache.evict_oldest().unwrap();
    assert!(cache.contains(&[1, 2]));
}

#[test]
fn a_prefix_whose_longer_snapshot_is_gone_is_an_end_again() {
    let mut cache = PrefixCache::new(b"gone", 2, 100, 64).unwrap();
    cache.insert(vec![7, 7], 7, 1).unwrap();
    cache.insert(vec![1, 2], 0, 1).unwrap();
    cache.insert(vec![1, 2, 3, 4], 1, 1).unwrap();
    cache.retain_entries(|tokens, _| tokens.len() == 2);
    assert_eq!(cache.evict_oldest(), Some(7));
}
