use super::super::{KvPages, KvPrefix};
use crate::{blocks::BlockLease, kv::KvCacheConfig};
#[derive(Clone)]
struct PageSnapshot {
    tokens: Vec<u32>,
    blocks: Vec<BlockLease>,
}
impl KvPrefix for PageSnapshot {
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    fn blocks(&self) -> &[BlockLease] {
        &self.blocks
    }
    fn bytes(&self) -> u64 {
        4
    }
}
#[test]
fn stale_page_acquisition_does_not_commit_a_cache_hit() {
    let mut manager = KvPages::new(KvCacheConfig {
        namespace: b"pages".to_vec(),
        block_size: 2,
        blocks: 2,
        bytes_per_block: 4,
        prefix_bytes: 8,
        max_prefixes: 2,
    })
    .unwrap();
    let pages = manager.allocate(1).unwrap();
    manager
        .publish_prefix(PageSnapshot {
            tokens: vec![1, 2],
            blocks: pages.clone(),
        })
        .unwrap();
    manager.release(&pages).unwrap();
    // Fault injection: invalidate the cache's lease after publication.
    manager.pool.release(&pages).unwrap();
    assert!(manager.attach_prefix(&[1, 2], 2).is_err());
    assert_eq!(
        (
            manager.prefixes.lookups,
            manager.prefixes.hits,
            manager.prefixes.reused_tokens
        ),
        (1, 0, 0)
    );
    assert_eq!((manager.prefix_count(), manager.prefix_bytes()), (1, 4));
}
#[test]
fn dropping_a_prefix_returns_only_its_own_pages() {
    let mut manager = KvPages::new(KvCacheConfig {
        namespace: b"pages".to_vec(),
        block_size: 2,
        blocks: 4,
        bytes_per_block: 4,
        prefix_bytes: 16,
        max_prefixes: 4,
    })
    .unwrap();
    for tokens in [vec![1, 2], vec![3, 4]] {
        let blocks = manager.allocate(1).unwrap();
        manager
            .publish_prefix(PageSnapshot {
                tokens,
                blocks: blocks.clone(),
            })
            .unwrap();
        manager.release(&blocks).unwrap();
    }
    assert_eq!((manager.free_blocks(), manager.prefix_count()), (2, 2));
    manager.drop_prefix(&[1, 2]).unwrap();
    // A prefix the ledger no longer knows changes nothing.
    manager.drop_prefix(&[1, 2]).unwrap();
    assert_eq!((manager.free_blocks(), manager.prefix_count()), (3, 1));
    assert!(manager.attach_prefix(&[1, 2], 2).unwrap().is_none());
    let held = manager.attach_prefix(&[3, 4], 2).unwrap().unwrap();
    // Pages a sequence still maps outlive the cached prefix.
    manager.retain_prefixes(|_| false).unwrap();
    assert_eq!((manager.free_blocks(), manager.prefix_count()), (3, 0));
    manager.release(&held.blocks).unwrap();
    assert_eq!(manager.free_blocks(), 4);
}

/// Two turns of one conversation are cached over the same first page.
#[test]
fn prefixes_that_share_pages_are_dropped_together() {
    let mut manager = KvPages::new(KvCacheConfig {
        namespace: b"pages".to_vec(),
        block_size: 2,
        blocks: 4,
        bytes_per_block: 4,
        prefix_bytes: 64,
        max_prefixes: 4,
    })
    .unwrap();
    let blocks = manager.allocate(2).unwrap();
    for (tokens, count) in [(vec![1, 2], 1), (vec![1, 2, 3, 4], 2)] {
        manager
            .publish_prefix(PageSnapshot {
                tokens,
                blocks: blocks[..count].to_vec(),
            })
            .unwrap();
    }
    manager.release(&blocks).unwrap();
    assert_eq!((manager.free_blocks(), manager.prefix_count()), (2, 2));
    manager.retain_prefixes(|_| false).unwrap();
    assert_eq!((manager.free_blocks(), manager.prefix_count()), (4, 0));
}
