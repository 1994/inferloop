use crate::constants::{ATTENTION_SIMDGROUPS, SIMD_LANES};
use crate::executor::dispatch_policy::{AttentionRoute, DeltaLaunch, RopeLaunch};
use infer_kernel_api::abi::{AttentionArgs, DeltaArgs, RopeArgs};

fn attention_args(query_heads: u32, kv_heads: u32, head_dim: u32, rank: u32) -> AttentionArgs {
    AttentionArgs {
        width: query_heads * head_dim,
        query_heads,
        kv_heads,
        head_dim,
        window: 0,
        page_tokens: 16,
        pool_pages: 4,
        rank,
        extent: 0,
        sinks: 0,
        encodings: 0,
    }
}

#[test]
fn attention_route_selects_gqa_and_falls_back_cleanly() {
    let threads = ATTENTION_SIMDGROUPS * SIMD_LANES;
    // 12 query heads / 2 kv heads = 6 -> 2 subgroups of (4 + 2) per KV head => 4 total groups.
    assert_eq!(
        AttentionRoute::select(&attention_args(12, 2, 96, 0), true).unwrap(),
        AttentionRoute::GqaVector { groups: 4, threads }
    );
    // Compiled widths take up to eight heads of a KV head at once, one thread per dimension.
    for (heads, dim, groups) in [(12, 128, 2), (20, 64, 4), (8, 256, 2)] {
        assert_eq!(
            AttentionRoute::select(&attention_args(heads, 2, dim, 0), true).unwrap(),
            AttentionRoute::Heads {
                groups,
                threads: u64::from(dim)
            }
        );
    }
    assert_eq!(
        AttentionRoute::select(&attention_args(8, 2, 256, 0), false).unwrap(),
        AttentionRoute::GqaVectorWide { groups: 2, threads }
    );
    // Relative bias forces general per-row kernel.
    assert_eq!(
        AttentionRoute::select(&attention_args(12, 2, 128, 8), true).unwrap(),
        AttentionRoute::PerRow {
            groups: 12,
            threads
        }
    );
    // Head dim <= 128 uses narrow GQA, 128..=256 uses wide GQA; > 256 is unsupported by Metal attention.
    assert_eq!(
        AttentionRoute::select(&attention_args(6, 2, 256, 0), true).unwrap(),
        AttentionRoute::GqaVectorWide { groups: 2, threads }
    );
    assert_eq!(
        AttentionRoute::clamp_threads(threads, threads).unwrap(),
        threads
    );
    assert_eq!(
        AttentionRoute::clamp_threads(threads, threads * 2).unwrap(),
        threads
    );
    assert_eq!(AttentionRoute::clamp_threads(threads, 384).unwrap(), 384);
    assert_eq!(AttentionRoute::clamp_threads(threads, 300).unwrap(), 288);
    assert!(AttentionRoute::clamp_threads(threads, 16).is_err());
    assert!(AttentionRoute::select(&attention_args(12, 2, 320, 0), true).is_err());
    // MHA (q == kv) and non-multiple-of-4 dims fall back to per-row.
    assert_eq!(
        AttentionRoute::select(&attention_args(8, 8, 64, 0), true).unwrap(),
        AttentionRoute::PerRow { groups: 8, threads }
    );
    assert_eq!(
        AttentionRoute::select(&attention_args(8, 2, 6, 0), true).unwrap(),
        AttentionRoute::PerRow { groups: 8, threads }
    );
    assert!(AttentionRoute::select(&attention_args(4, 2, 512, 0), true).is_err());
}

#[test]
fn delta_and_rope_launch_geometries_tile_and_validate() {
    let d128 = DeltaArgs {
        width: 128,
        key_heads: 4,
        value_heads: 8,
        key_dim: 128,
        value_dim: 64,
        key_run: 2,
        encodings: 0,
    };
    assert_eq!(
        DeltaLaunch::select(&d128).unwrap(),
        DeltaLaunch {
            groups: 16,
            threads: SIMD_LANES
        }
    );
    let d192 = DeltaArgs {
        key_dim: 192,
        value_dim: 48,
        ..d128
    };
    assert_eq!(
        DeltaLaunch::select(&d192).unwrap(),
        DeltaLaunch {
            groups: 24,
            threads: SIMD_LANES
        }
    );
    assert!(
        DeltaLaunch::select(&DeltaArgs {
            key_dim: 320,
            ..d128
        })
        .is_err()
    );

    let rope = RopeArgs {
        width: 4 * 64,
        head_dim: 64,
        rotary_dim: 32,
        theta: 10_000.0,
    };
    assert_eq!(
        RopeLaunch::select(&rope).unwrap(),
        RopeLaunch { items: 128 }
    );
    assert!(
        RopeLaunch::select(&RopeArgs {
            width: 100,
            head_dim: 64,
            rotary_dim: 32,
            theta: 10_000.0
        })
        .is_err()
    );
}
