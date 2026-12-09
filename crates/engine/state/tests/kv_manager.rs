use infer_core::{ErrorCode, Result};
use std::iter::empty;
use std::iter::once;

use infer_state::{blocks::BlockLease, kv::*};
#[derive(Clone)]
struct Prefix {
    tokens: Vec<u32>,
    blocks: Vec<BlockLease>,
    bytes: u64,
}
impl KvPrefix for Prefix {
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    fn blocks(&self) -> &[BlockLease] {
        &self.blocks
    }
    fn bytes(&self) -> u64 {
        self.bytes
    }
}
fn manager(blocks: usize) -> Result<KvPages<Prefix>> {
    KvPages::new(KvCacheConfig {
        namespace: b"model-weights-layout-v1".to_vec(),
        block_size: 2,
        blocks,
        bytes_per_block: 32,
        prefix_bytes: 128,
        max_prefixes: 4,
    })
}
#[test]
fn prefix_ownership_attachment_growth_and_cow_use_one_ledger() -> Result<()> {
    let mut manager = manager(5)?;
    let mut table = vec![];
    assert!(manager.prepare_append(&mut table, 0, 3)?.is_none());
    assert!(manager.publish_prefix(Prefix {
        tokens: vec![1, 2],
        blocks: table[..1].to_vec(),
        bytes: 32
    })?);
    let attached = manager
        .attach_prefix(&[1, 2, 3], 2)?
        .ok_or_else(|| infer_core::Error::invariant("prefix expected"))?;
    let mut child = attached.blocks;
    manager.check_owners([table.as_slice(), child.as_slice()].into_iter())?;
    let view = manager.inspect([table.as_slice(), child.as_slice()].into_iter());
    assert_eq!(
        (view.active_blocks, view.cached_blocks, view.shared_blocks),
        (2, 1, 1)
    );
    assert!(manager.prepare_append(&mut child, 2, 3)?.is_none());
    let sibling = table.clone();
    manager.retain(&sibling)?;
    let growth = manager.page_growth(&table, 3)?;
    assert!(growth.cow_tail);
    assert_eq!(growth.required_pages(4), Some(1));
    let copy = manager
        .prepare_append(&mut table, 3, 4)?
        .ok_or_else(|| infer_core::Error::invariant("copy expected"))?;
    assert_eq!(copy.source, sibling[1]);
    assert_eq!(copy.destination, table[1]);
    assert_ne!(copy.source, copy.destination);
    manager.check_owners([table.as_slice(), child.as_slice(), sibling.as_slice()].into_iter())?;
    manager.release(&table)?;
    manager.release(&child)?;
    manager.release(&sibling)?;
    manager.check_owners(empty())?;
    assert_eq!(manager.inspect(empty()).cached_blocks, 1);
    manager.reclaim(5)?;
    assert_eq!(manager.free_blocks(), 5);
    assert_eq!(manager.prefix_count(), 0);
    Ok(())
}
#[test]
fn active_pages_cannot_be_evicted_and_recycled_generations_reject_stale_leases() -> Result<()> {
    let mut manager = manager(2)?;
    let active = manager.allocate(2)?;
    manager.publish_prefix(Prefix {
        tokens: vec![1, 2],
        blocks: active[..1].to_vec(),
        bytes: 32,
    })?;
    assert_eq!(
        manager.allocate(1).err().map(|e| e.code),
        Some(ErrorCode::Capacity)
    );
    assert_eq!(manager.free_blocks(), 0);
    manager.check_owners(once(active.as_slice()))?;
    manager.release(&active)?;
    let recycled = manager.allocate(2)?;
    assert!(recycled.iter().all(|l| l.generation > 1));
    assert!(manager.retain(&active).is_err());
    assert!(manager.release(&active).is_err());
    manager.check_owners(once(recycled.as_slice()))?;
    Ok(())
}
#[test]
fn invalid_prefix_and_budget_rejection_do_not_leak_cache_references() -> Result<()> {
    let mut manager = manager(2)?;
    let pages = manager.allocate(1)?;
    assert!(
        manager
            .publish_prefix(Prefix {
                tokens: vec![1],
                blocks: pages.clone(),
                bytes: 32
            })
            .is_err()
    );
    assert!(
        manager
            .publish_prefix(Prefix {
                tokens: vec![1, 2, 3, 4],
                blocks: pages.clone(),
                bytes: 32
            })
            .is_err()
    );
    assert!(!manager.publish_prefix(Prefix {
        tokens: vec![1, 2],
        blocks: pages.clone(),
        bytes: 129
    })?);
    assert_eq!(manager.references(pages[0])?, 1);
    assert_eq!(manager.prefix_count(), 0);
    assert!(manager.attach_prefix(&[1, 2], 2)?.is_none());
    assert!(manager.page_growth(&pages, 0).is_err());
    manager.check_owners(once(pages.as_slice()))?;
    Ok(())
}

#[test]
fn pinned_and_reuse_aware_kv_pages_protect_coalesced_prefixes_without_oom_deadlock() -> Result<()> {
    use infer_state::cache::EvictionPolicy;
    let mut manager = KvPages::new(KvCacheConfig {
        namespace: b"metal-and-cuda-pages-v1".to_vec(),
        block_size: 2,
        blocks: 3,
        bytes_per_block: 32,
        prefix_bytes: 64,
        max_prefixes: 2,
    })?
    .with_eviction_policy(EvictionPolicy::ReuseAware);
    let shared_pages = manager.allocate(1)?;
    let other_pages = manager.allocate(1)?;
    let third_pages = manager.allocate(1)?;
    // Publish a coalesced prefix with follower-attach pin protection.
    assert!(manager.publish_pinned_prefix(Prefix {
        tokens: vec![1, 2],
        blocks: shared_pages.clone(),
        bytes: 32,
    })?);
    assert_eq!(manager.pinned_prefix_count(), 1);
    // Unrelated publishes evict each other without evicting the pinned coalesced prefix.
    assert!(manager.publish_prefix(Prefix {
        tokens: vec![3, 4],
        blocks: other_pages.clone(),
        bytes: 32,
    })?);
    assert!(manager.publish_prefix(Prefix {
        tokens: vec![5, 6],
        blocks: third_pages.clone(),
        bytes: 32,
    })?);
    assert!(manager.contains_prefix(&[1, 2]));
    // First follower attachment automatically releases the coalesce pin.
    let attached = manager
        .attach_prefix(&[1, 2, 9], 2)?
        .ok_or_else(|| infer_core::Error::invariant("pinned prefix must survive"))?;
    assert_eq!(manager.pinned_prefix_count(), 0);
    manager.release(attached.blocks())?;
    manager.release(&shared_pages)?;
    manager.release(&other_pages)?;
    manager.release(&third_pages)?;
    // Even if a freshly pinned prefix is the only resident entry, physical reclamation releases
    // its coalesce pin before returning Capacity so active sequences never deadlock on small pools.
    let single = manager.allocate(1)?;
    assert!(manager.publish_pinned_prefix(Prefix {
        tokens: vec![7, 8],
        blocks: single.clone(),
        bytes: 32,
    })?);
    manager.release(&single)?;
    manager.reclaim(3)?;
    assert_eq!(manager.free_blocks(), 3);
    assert_eq!(manager.prefix_count(), 0);
    manager.check_owners(empty())?;
    Ok(())
}

#[test]
fn session_kv_prefix_supersession_and_invalidation_release_physical_blocks() -> Result<()> {
    use infer_core::SessionId;
    use infer_state::cache::EvictionPolicy;
    let session_a = SessionId::new(11)?;
    let session_b = SessionId::new(22)?;
    let mut manager = KvPages::new(KvCacheConfig {
        namespace: b"kv-session-v1".to_vec(),
        block_size: 2,
        blocks: 6,
        bytes_per_block: 32,
        prefix_bytes: 192,
        max_prefixes: 6,
    })?
    .with_eviction_policy(EvictionPolicy::ReuseAware);

    let b_pages = manager.allocate(1)?;
    assert!(manager.publish_prefix_for_session(
        Prefix {
            tokens: vec![90, 91],
            blocks: b_pages.clone(),
            bytes: 32,
        },
        Some(session_b),
    )?);

    let a_turn1 = manager.allocate(1)?;
    assert!(manager.publish_pinned_prefix_for_session(
        Prefix {
            tokens: vec![1, 2],
            blocks: a_turn1.clone(),
            bytes: 32,
        },
        Some(session_a),
    )?);
    let a_turn2_extra = manager.allocate(1)?;
    let a_turn2 = vec![a_turn1[0], a_turn2_extra[0]];
    assert!(manager.publish_pinned_prefix_for_session(
        Prefix {
            tokens: vec![1, 2, 3, 4],
            blocks: a_turn2,
            bytes: 64,
        },
        Some(session_a),
    )?);
    // Turn 1 of session A was superseded and unpinned; only session B and turn 2 of session A remain.
    assert_eq!(manager.prefix_count(), 2);
    assert!(!manager.contains_prefix(&[1, 2]));
    assert!(manager.contains_prefix(&[1, 2, 3, 4]));
    assert!(manager.contains_prefix(&[90, 91]));

    // Release active leases, attach turn 2 once to clear coalesce pin, then invalidate session A.
    let attached = manager
        .attach_prefix(&[1, 2, 3, 4, 5], 4)?
        .ok_or_else(|| infer_core::Error::invariant("turn 2 expected"))?;
    manager.release(attached.blocks())?;
    manager.release(&a_turn1)?;
    manager.release(&a_turn2_extra)?;
    manager.release(&b_pages)?;

    assert_eq!(manager.invalidate_session(session_a)?, 1);
    assert!(!manager.contains_prefix(&[1, 2, 3, 4]));
    assert!(manager.contains_prefix(&[90, 91]));
    assert_eq!(manager.free_blocks(), 5);
    manager.check_owners(empty())?;
    Ok(())
}
