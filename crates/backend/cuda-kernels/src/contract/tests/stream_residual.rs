//! Split count and partial extent of Tensor-Core sparse attention.
use crate::contract::{qsa_partial_rows, qsa_splits};

#[test]
fn partials_hold_every_narrower_launch() {
    for multiprocessors in [1, 128, 132, 170] {
        for kv_heads in [1, 2, 4, 8] {
            for rows in [1, 8, 16, 64, 128, 512, 1024, 2048] {
                let widest = (1..=rows)
                    .map(|narrow| narrow * qsa_splits(multiprocessors, narrow, kv_heads))
                    .max()
                    .unwrap_or(0);
                let held = qsa_partial_rows(multiprocessors, rows, kv_heads);
                assert!(held >= widest, "{multiprocessors} {rows} {kv_heads}");
            }
        }
    }
}

#[test]
fn a_prompt_launch_needs_two_splits() {
    assert_eq!(qsa_splits(170, 2048, 4), 2);
    assert_eq!(qsa_partial_rows(170, 2048, 4), 4096);
    assert_eq!(qsa_splits(170, 1, 4), 16);
}
