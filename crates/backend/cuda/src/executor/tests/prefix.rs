use super::super::prefix::*;
use crate::executor::prefix_state::ProgramSnapshot;
use infer_core::{Error, ErrorCode, Fault, Result};
use infer_state::cache::{PrefixReuse, SnapshotScan};
use std::result::Result as StdResult;

fn entry(tokens: &[u32], bytes: u64) -> CachedPrefix {
    CachedPrefix {
        tokens: tokens.to_vec(),
        value: Snapshot {
            target: ProgramSnapshot::default(),
            draft: None,
            ring: None,
            rotary_base: tokens.len(),
        },
        bytes,
    }
}
fn cache(bytes: u64) -> Result<PrefixCache> {
    // Small fixture boundaries; production uses PREFIX_GRANULARITY.
    PrefixCache::with_policy(b"cuda-fixture", 1, bytes, usize::MAX, SnapshotScan)
}
struct ReadTokens;
impl PrefixReuse<Snapshot> for ReadTokens {
    type Output = Vec<u32>;
    type Error = !;
    fn compatible(&self, _: &[u32], _: &Snapshot) -> bool {
        true
    }
    fn reuse(&mut self, tokens: &[u32], _: &Snapshot) -> StdResult<Vec<u32>, !> {
        Ok(tokens.to_vec())
    }
}
#[test]
fn the_host_tier_follows_host_memory_rather_than_the_device() {
    const GIB: u64 = 1 << 30;
    let budget = |state, host| host_prefix_cache_bytes(1, state, host);
    // The same device beside more host memory keeps more conversations.
    assert_eq!(budget(4 * GIB, Some(64 << 30)), 16 * GIB);
    assert_eq!(budget(4 * GIB, Some(512 << 30)), 128 * GIB);
    // Without a known spare amount the tier stays small, and no hot cache means no host tier.
    assert_eq!(budget(GIB, None), 2 * GIB);
    assert_eq!(budget(100 * GIB, None), 4 * GIB);
    assert_eq!(host_prefix_cache_bytes(0, 4 * GIB, Some(64 << 30)), 0);
}
#[test]
fn restores_only_complete_snapshots_within_the_cap() {
    let mut cache = cache(1024).unwrap();
    cache.publish(entry(&[1, 2, 3, 4], 10)).unwrap();
    cache.publish(entry(&[1, 2, 9], 10)).unwrap();
    assert_eq!(cache.matched_tokens(&[1, 2, 3, 5], 4), 0);
    assert_eq!(cache.matched_tokens(&[1, 2, 3, 4, 5], 4), 4);
    assert_eq!(cache.matched_tokens(&[1, 2, 3, 4, 5], 2), 0);
    assert!(
        cache
            .reuse(&[1, 2, 3, 5], 4, &mut ReadTokens)
            .unwrap()
            .is_none()
    );
    assert_eq!(cache.matched_tokens(&[7, 7], 4), 0);
}
#[test]
fn successful_reuse_counts_after_the_hook_and_keeps_the_snapshot_published() {
    let mut cache = cache(1024).unwrap();
    cache.publish(entry(&[4, 5, 6], 10)).unwrap();
    assert_eq!(
        cache.reuse(&[4, 5, 6, 7], 4, &mut ReadTokens).unwrap(),
        Some(vec![4, 5, 6])
    );
    assert_eq!((cache.lookups, cache.hits, cache.reused_tokens), (1, 1, 3));
    assert_eq!(
        (cache.len(), cache.bytes(), cache.cached_tokens()),
        (1, 10, 3)
    );
    assert_eq!(cache.matched_tokens(&[4, 5, 6, 7], 4), 3);
}
#[test]
fn insert_deduplicates_and_evicts_by_capacity() {
    let mut cache = cache(20).unwrap();
    cache.publish(entry(&[1], 10)).unwrap();
    assert_eq!(cache.publish(entry(&[1], 10)).unwrap().len(), 1);
    assert_eq!(cache.len(), 1);
    cache.publish(entry(&[2], 10)).unwrap();
    cache.publish(entry(&[3], 10)).unwrap();
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.bytes(), 20);
    assert_eq!(cache.matched_tokens(&[1], 1), 0);
    assert_eq!(cache.publish(entry(&[9], 21)).unwrap().len(), 1);
    assert_eq!((cache.len(), cache.cached_tokens()), (2, 2));
}

#[test]
fn best_effort_prefix_demote_drops_capacity_oom_and_propagates_backend_fault() {
    assert!(classify_best_effort_prefix_error(&Error::new(
        ErrorCode::Capacity,
        "pool full",
    )));
    assert!(!classify_best_effort_prefix_error(&Error::new(
        ErrorCode::Backend,
        "device lost",
    )));
    assert!(!classify_best_effort_prefix_error(&Error::new(
        ErrorCode::Invariant,
        "corrupt metadata",
    )));

    let mut cleaned = false;
    let oom = Error::from_fault(Fault::DeviceOutOfMemory {
        requested: Some(1 << 20),
        driver: "CUDA_ERROR_OUT_OF_MEMORY".to_owned(),
    });
    let dropped: Option<u32> = handle_demote_result(Err(oom), |_| {
        cleaned = true;
        Ok(())
    })
    .unwrap();
    assert_eq!(dropped, None);
    assert!(cleaned);

    let mut fault_cleaned = false;
    let err =
        handle_demote_result::<u32>(Err(Error::new(ErrorCode::Backend, "device lost")), |_| {
            fault_cleaned = true;
            Ok(())
        })
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::Backend);
    assert!(!fault_cleaned);
}

#[test]
fn restored_rotary_distinguishes_media_shifted_and_1d_prefixes() {
    let mut shifted = entry(&[1, 2, 3, 4], 16);
    shifted.value.rotary_base = 12;
    assert_eq!(
        restored_rotary_pair(shifted.tokens.len(), shifted.value.rotary_base),
        (12, 4)
    );
    let plain = entry(&[1, 2, 3, 4], 16);
    assert_eq!(
        restored_rotary_pair(plain.tokens.len(), plain.value.rotary_base),
        (0, 0)
    );
}
