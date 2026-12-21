//! Run coalescing merges only copies contiguous on both sides.
use super::super::coalesce_runs;

#[test]
fn coalesced_runs_merge_only_runs_contiguous_on_both_sides() {
    // Two heads of three 32-row pages: pages 4, 5 and 7 hold the prefix, so each head's first
    // two pages merge, the third starts a new copy, and heads never merge across their strides.
    let runs = [
        (4 * 32, 0, 32),
        (5 * 32, 32, 32),
        (7 * 32, 64, 32),
        (1_000 + 4 * 32, 500, 32),
        (1_000 + 5 * 32, 532, 32),
        (1_000 + 6 * 32, 564, 0),
        (1_000 + 6 * 32, 564, 20),
    ];
    let merged: Vec<_> = coalesce_runs(runs).collect();
    assert_eq!(
        merged,
        [(4 * 32, 0, 64), (7 * 32, 64, 32), (1_000 + 4 * 32, 500, 84),]
    );
    assert_eq!(coalesce_runs([]).count(), 0);
    // A run contiguous on the destination only stays separate.
    assert_eq!(coalesce_runs([(0, 0, 8), (8, 100, 8)]).count(), 2);
}
