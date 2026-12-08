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

    // Querying the demoted prefix restores from cold and promotes back into hot.
    let mut tier = MockTier;
    let hit = tiered
        .reuse_tiered(&[1, 2, 3, 4, 99], 5, &mut tier)
        .unwrap();
    assert_eq!(hit, Some(1001));
    assert_eq!(tiered.cold_hits, 1);
    assert_eq!(tiered.promotions, 1);
    let hot_hit = tiered
        .reuse_tiered(&[1, 2, 3, 4, 99], 5, &mut tier)
        .unwrap();
    assert_eq!(hot_hit, Some(1));
    assert_eq!(tiered.hot_hits, 1);
}
