//! Split count and partial extent of Tensor-Core sparse attention.
use crate::contract::{
    SELECTION_LISTS, qsa_partial_rows, qsa_selection_partials, qsa_selection_splits, qsa_splits,
};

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

#[test]
fn selection_partials_hold_every_split_launch() {
    for multiprocessors in [1, 128, 132, 170] {
        for rows in [1, 7, 16, 64, 128, 340, 512, 2048] {
            let held = qsa_selection_partials(multiprocessors, rows);
            for narrow in 1..=rows {
                let splits = qsa_selection_splits(multiprocessors, narrow);
                assert!(
                    splits == 1 || held >= SELECTION_LISTS * narrow * splits,
                    "{multiprocessors} {rows} {narrow}"
                );
            }
        }
    }
    assert_eq!(qsa_selection_splits(170, 8), 16);
    assert_eq!(qsa_selection_splits(170, 2048), 1);
}
