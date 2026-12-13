use super::super::sampling::validate_output_bounds;

#[test]
fn greedy_finish_output_bounds_allow_multi_lane_slices_and_reject_short_or_unaligned() {
    // 3-lane MTP verification allocates 6 elements and captures offset=0..3 with plan.rows=1 each.
    assert!(validate_output_bounds(6, 0, 1).is_ok());
    assert!(validate_output_bounds(6, 2, 1).is_ok());
    assert!(validate_output_bounds(6, 0, 3).is_ok());

    assert!(validate_output_bounds(6, 3, 1).is_err());
    assert!(validate_output_bounds(5, 0, 1).is_err());
    assert!(validate_output_bounds(6, usize::MAX, 1).is_err());
}
