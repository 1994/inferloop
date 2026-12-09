use infer_core::*;
use infer_ir::*;
use infer_state::{
    SequenceStates,
    blocks::BlockPool,
    cache::{
        ColdRestore, PrefixCache, PrefixDemote, PrefixSnapshot, PrefixTier, SnapshotScan,
        TieredPrefixCache,
    },
};
use std::iter::empty;
use std::iter::once;
use std::result::Result as StdResult;

#[test]
fn pool_capacity_stale_leases_and_cow_have_exact_ownership() {
    let mut p = BlockPool::new(3).unwrap();
    let mut parent = p.allocate(2).unwrap();
    assert!(p.allocate(2).is_err());
    assert_eq!(p.free_blocks(), 1);
    p.retain(&parent).unwrap();
    let mut child = parent.clone();
    let old = child[1];
    let (source, destination) = p.writable_tail(&mut child, 3, 2).unwrap().unwrap();
    assert_eq!(source, old);
    assert_ne!(destination, old);
    assert_eq!(parent[1], old);
    assert_eq!(p.references(old).unwrap(), 1);
    p.check_owners([parent.as_slice(), child.as_slice()].into_iter())
        .unwrap();
    assert_eq!(p.cow_copies, 1);
    assert!(p.writable_tail(&mut parent, 4, 2).unwrap().is_none());
    p.release(&parent).unwrap();
    p.release(&child).unwrap();
    assert_eq!(p.free_blocks(), 3);
    let new = p.allocate(3).unwrap();
    assert!(p.retain(&[old]).is_err());
    p.check_owners(once(new.as_slice())).unwrap();
    p.release(&new).unwrap();
}
#[test]
fn hash_chain_matches_longest_complete_prefix_and_isolates_namespaces() {
    let mut c = PrefixCache::new(b"model-revision-layout", 2, 100, 10).unwrap();
    c.insert(vec![1, 2], 10, 4).unwrap();
    c.insert(vec![1, 2, 3, 4], 20, 8).unwrap();
    assert_eq!(c.lookup(&[1, 2, 3, 4, 5], 4), Some(20));
    assert_eq!(c.lookup(&[1, 2, 8, 9, 5], 4), Some(10));
    assert_eq!(c.lookup(&[9, 8, 3, 4, 5], 4), None);
    assert_eq!(c.lookup(&[1, 2, 3, 4], 3), Some(10));
    let isolated: PrefixCache<u32> = PrefixCache::new(b"other-weights", 2, 100, 10).unwrap();
    assert_eq!(isolated.matched_tokens(&[1, 2, 3, 4], 4), 0);
    assert!(c.insert(vec![1], 30, 4).is_err());
}
#[test]
fn lru_touches_and_byte_eviction_are_bounded() {
    let mut c = PrefixCache::new(b"binding", 2, 8, 10).unwrap();
    c.insert(vec![1, 2], 1, 4).unwrap();
    c.insert(vec![3, 4], 2, 4).unwrap();
    assert_eq!(c.lookup(&[1, 2, 9], 2), Some(1));
    assert_eq!(c.insert(vec![5, 6], 3, 4).unwrap(), vec![2]);
    assert!(c.contains(&[1, 2]));
    assert!(!c.contains(&[3, 4]));
    assert_eq!(c.bytes(), 8);
    assert_eq!(c.evictions, 1);
    assert_eq!(c.insert(vec![7, 8], 4, 9).unwrap(), vec![4]);
    assert_eq!(c.bytes(), 8);
}
#[test]
fn cache_pressure_never_recycles_pages_pinned_by_an_active_sequence() {
    let mut pool = BlockPool::new(4).unwrap();
    let active = pool.allocate(2).unwrap();
    pool.retain(&active).unwrap();
    let mut cache = PrefixCache::new(b"binding", 2, 4, 4).unwrap();
    for evicted in cache.insert(vec![1, 2, 3, 4], active.clone(), 4).unwrap() {
        pool.release(&evicted).unwrap();
    }
    for id in 5..1005u32 {
        let pages = pool.allocate(1).unwrap();
        for evicted in cache.insert(vec![id, id], pages, 4).unwrap() {
            pool.release(&evicted).unwrap();
        }
        pool.check_owners(once(active.as_slice()).chain(cache.values().map(Vec::as_slice)))
            .unwrap();
        assert!(pool.references(active[0]).is_ok());
    }
    while let Some(v) = cache.evict_oldest() {
        pool.release(&v).unwrap();
    }
    pool.release(&active).unwrap();
    assert_eq!(pool.free_blocks(), 4);
}
#[test]
fn logical_pages_grow_on_demand_and_failed_growth_is_atomic() {
    let mut s = SequenceStates::new(2, 2).unwrap();
    let id = s
        .reserve_incremental(RequestId::new(1).unwrap(), StateKind::AttentionKv, 8)
        .unwrap();
    assert_eq!(s.snapshot().allocated_pages, 0);
    s.ensure_tokens(id, 3).unwrap();
    s.commit(id, 3).unwrap();
    assert!(s.ensure_tokens(id, 5).is_err());
    assert_eq!(s.get(id).unwrap().pages.len(), 2);
    s.check_invariants().unwrap();
    s.reset(id).unwrap();
    assert_eq!(s.snapshot().free_pages, 2);
    s.ensure_tokens(id, 1).unwrap();
    s.release(id).unwrap();
    assert_eq!(s.snapshot().free_pages, 2);
}

#[test]
fn fixed_page_output_rejects_capacity_and_duplicate_tables_before_reference_changes() -> Result<()>
{
    let mut pool = BlockPool::new(4)?;
    let mut leases = Vec::with_capacity(2);
    let pointer = leases.as_ptr();
    assert_eq!(
        pool.allocate_into(3, &mut leases)
            .err()
            .map(|error| error.code),
        Some(ErrorCode::Capacity)
    );
    assert_eq!(pool.free_blocks(), 4);
    assert_eq!(leases, []);
    pool.allocate_into(2, &mut leases)?;
    assert_eq!(leases.as_ptr(), pointer);
    let duplicates = [leases[0], leases[0]];
    assert!(pool.retain(&duplicates).is_err());
    assert!(pool.release(&duplicates).is_err());
    assert_eq!(pool.references(leases[0])?, 1);
    pool.retain(&leases)?;
    assert_eq!(pool.references(leases[0])?, 2);
    pool.release(&leases)?;
    pool.release(&leases)?;
    pool.check_owners(empty())?;
    assert_eq!(pool.free_blocks(), 4);
    Ok(())
}

#[test]
fn independent_physical_pools_reject_matching_foreign_page_generations() -> Result<()> {
    let mut first = BlockPool::new(1)?;
    let mut second = BlockPool::new(1)?;
    let left = first.allocate(1)?;
    let right = second.allocate(1)?;
    assert_eq!(
        (left[0].index, left[0].generation),
        (right[0].index, right[0].generation)
    );
    assert_ne!(left[0].owner, right[0].owner);
    assert!(second.references(left[0]).is_err());
    assert!(second.retain(&left).is_err());
    assert!(second.release(&left).is_err());
    assert_eq!(second.references(right[0])?, 1);
    first.release(&left)?;
    second.release(&right)?;
    Ok(())
}

#[test]
fn cache_churn_matches_lru_oracle_across_hash_iteration_orders() {
    use std::collections::VecDeque;
    let mut cache = PrefixCache::new(b"churn", 2, 28, 7).unwrap();
    let mut order = VecDeque::<(u32, u64)>::new();
    let mut random = 42_u64;
    for i in 0..10_000_u64 {
        random = random
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let key = u32::try_from(random % 19).unwrap();
        let tokens = [key, key];
        let position = order.iter().position(|(k, _)| *k == key);
        if random & 128 == 0 {
            let expected = position.map(|p| {
                let entry = order.remove(p).unwrap();
                order.push_back(entry);
                entry.1
            });
            assert_eq!(cache.lookup(&tokens, 2), expected);
        } else {
            let mut expected = Vec::new();
            if let Some(p) = position {
                expected.push(order.remove(p).unwrap().1);
            }
            if order.len() == 7 {
                expected.push(order.pop_front().unwrap().1);
            }
            order.push_back((key, i));
            assert_eq!(cache.insert(tokens.to_vec(), i, 4).unwrap(), expected);
        }
        assert_eq!(cache.len(), order.len());
        assert_eq!(cache.bytes(), order.len() as u64 * 4);
        assert_eq!(cache.cached_tokens(), order.len() * 2);
        for key in 0..19 {
            assert_eq!(
                cache.contains(&[key, key]),
                order.iter().any(|(k, _)| *k == key)
            );
        }
        let mut values: Vec<_> = cache.values().copied().collect();
        let mut expected: Vec<_> = order.iter().map(|(_, v)| *v).collect();
        values.sort_unstable();
        expected.sort_unstable();
        assert_eq!(values, expected);
    }
    while let Some((_, value)) = order.pop_front() {
        assert_eq!(cache.evict_oldest(), Some(value));
    }
    assert!(cache.evict_oldest().is_none());
}

struct CountDemote {
    calls: u64,
}

impl PrefixDemote<u32, u32> for CountDemote {
    type Error = Error;

    fn demote(&mut self, _: &[u32], hot: u32) -> StdResult<Option<(u32, u64)>, Error> {
        self.calls += 1;
        Ok(Some((hot + 1_000, 10)))
    }
}

struct DummyTier;

impl PrefixTier<u32, u32> for DummyTier {
    type Output = u32;
    type Error = Error;

    fn compatible_hot(&self, _: &[u32], _: &u32) -> bool {
        true
    }

    fn compatible_cold(&self, _: &[u32], _: &u32) -> bool {
        true
    }

    fn reuse_hot(&mut self, _: &[u32], hot: &u32) -> StdResult<u32, Error> {
        Ok(*hot)
    }

    fn reuse_cold(&mut self, _: &[u32], cold: &u32) -> StdResult<ColdRestore<u32, u32>, Error> {
        Ok(ColdRestore {
            output: *cold,
            promoted: None,
        })
    }
}

#[test]
fn session_prefix_supersession_retires_obsolete_turns_and_preserves_other_sessions() -> Result<()> {
    let workspace_a = SessionId::new(101)?;
    let workspace_b = SessionId::new(202)?;
    let mut cache = PrefixCache::with_policy(b"workspace-v1", 2, 1_000, 16, SnapshotScan)?;

    // Workspace B caches its prefix first; Workspace A then advances across 3 turns.
    assert!(
        cache
            .publish_for_session(
                PrefixSnapshot {
                    tokens: vec![50, 51, 52, 53],
                    value: 900_u32,
                    bytes: 40,
                },
                Some(workspace_b),
            )?
            .is_empty()
    );
    assert!(
        cache
            .publish_for_session(
                PrefixSnapshot {
                    tokens: vec![1, 2, 3, 4],
                    value: 1,
                    bytes: 40,
                },
                Some(workspace_a),
            )?
            .is_empty()
    );
    let retired_t2: Vec<u32> = cache
        .publish_for_session(
            PrefixSnapshot {
                tokens: vec![1, 2, 3, 4, 5, 6],
                value: 2,
                bytes: 60,
            },
            Some(workspace_a),
        )?
        .into_iter()
        .collect();
    assert_eq!(retired_t2, vec![1]);
    let retired_t3: Vec<u32> = cache
        .publish_for_session(
            PrefixSnapshot {
                tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
                value: 3,
                bytes: 80,
            },
            Some(workspace_a),
        )?
        .into_iter()
        .collect();
    assert_eq!(retired_t3, vec![2]);
    assert_eq!(cache.superseded_evictions, 2);
    assert_eq!(cache.len(), 2);
    assert!(cache.contains(&[50, 51, 52, 53]));
    assert!(cache.contains(&[1, 2, 3, 4, 5, 6, 7, 8]));

    // A divergent branch in Workspace A must NOT supersede the longer linear turn.
    assert!(
        cache
            .publish_for_session(
                PrefixSnapshot {
                    tokens: vec![1, 2, 99, 100],
                    value: 4,
                    bytes: 40,
                },
                Some(workspace_a),
            )?
            .is_empty()
    );
    assert_eq!(cache.len(), 3);

    // Explicit session invalidation drops only Workspace A entries and preserves Workspace B.
    let mut dropped: Vec<u32> = cache.invalidate_session(workspace_a).into_iter().collect();
    dropped.sort_unstable();
    assert_eq!(dropped, vec![3, 4]);
    assert_eq!(cache.len(), 1);
    assert!(cache.contains(&[50, 51, 52, 53]));
    Ok(())
}

#[test]
fn tiered_session_supersession_skips_cold_demotion() -> Result<()> {
    let workspace_a = SessionId::new(101)?;
    let mut tiered =
        TieredPrefixCache::with_policy(b"tier-session", 2, (200, 4), (200, 4), SnapshotScan)?;
    let mut demoter = CountDemote { calls: 0 };
    let _ = tiered.publish_pinned_with_session(
        PrefixSnapshot {
            tokens: vec![1, 2, 3, 4],
            value: 10,
            bytes: 40,
        },
        Some(workspace_a),
        &mut demoter,
    )?;
    assert_eq!(tiered.hot().pinned_count(), 1);
    let _ = tiered.publish_pinned_with_session(
        PrefixSnapshot {
            tokens: vec![1, 2, 3, 4, 5, 6],
            value: 20,
            bytes: 60,
        },
        Some(workspace_a),
        &mut demoter,
    )?;
    assert_eq!(
        demoter.calls, 0,
        "superseded turns of the same session must not pollute cold RAM"
    );
    assert_eq!(tiered.hot().len(), 1);
    assert_eq!(tiered.hot().pinned_count(), 1);
    assert_eq!(tiered.hot().superseded_evictions, 1);
    let mut tier = DummyTier;
    assert_eq!(
        tiered.reuse_tiered(&[1, 2, 3, 4, 5, 6, 7], 6, &mut tier)?,
        Some(20)
    );
    let (hot_removed, _) = tiered.invalidate_session(workspace_a);
    assert_eq!(hot_removed, 1);
    assert!(tiered.hot().is_empty());
    Ok(())
}
