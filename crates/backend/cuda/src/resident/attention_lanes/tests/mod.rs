//! Lane attention scratch covers every launch a pool records, whatever its width and layout.
use super::{launch_split, partial_rows};

/// Every launch of up to `slots` sequences of `table_group` lanes, stacked or per lane, fits the
/// pool's scratch.
#[test]
fn every_launch_fits_the_pool_scratch() {
    // 27B DFlash2 (24/4, d256, 8 lanes), its plain decode, 2B MTP (8/2, d256, 3 lanes) and a d128
    // draft-like head.
    let shapes = [
        (24, 4, 256, 8),
        (24, 4, 256, 1),
        (8, 2, 256, 3),
        (32, 8, 128, 4),
    ];
    for multiprocessors in [132, 170] {
        for (heads, kv_heads, dim, table_group) in shapes {
            for slots in 1..=16 {
                let pool = partial_rows(
                    (heads, kv_heads, dim),
                    (slots, table_group),
                    multiprocessors,
                )
                .expect("pool rows");
                for active in 1..=slots {
                    let lanes = active * table_group;
                    for stacked in [false, true] {
                        let (_, rows) = launch_split(
                            (heads, kv_heads),
                            (lanes, table_group, stacked),
                            multiprocessors,
                        )
                        .expect("launch split");
                        assert!(
                            rows <= pool * kv_heads,
                            "{heads}/{kv_heads} d{dim} {active} of {slots} slots, stacked \
                             {stacked}: {rows} rows over {}",
                            pool * kv_heads
                        );
                    }
                }
            }
        }
    }
}
