use super::super::preparation::{pool_dense_eligible, prompt_dense_eligible};

#[test]
fn pool_dense_eligibility_matches_slot_lowering() {
    assert!(!pool_dense_eligible([60, 2048, 2048], true));
    assert!(pool_dense_eligible([60, 2048, 2048], false));
    assert!(pool_dense_eligible([60, 128, 4096], true));
    assert!(!pool_dense_eligible([1, 2048, 2048], false));
    assert!(!pool_dense_eligible([1, 128, 4096], false));
    assert!(pool_dense_eligible([1, 128, 4096], true));
}

#[test]
fn prompt_dense_eligibility_skips_delegated_and_moe_shapes() {
    assert!(!prompt_dense_eligible([64, 2048, 2048], false, true));
    assert!(prompt_dense_eligible([64, 2048, 2048], false, false));
    assert!(!prompt_dense_eligible([64, 16, 2048], false, true));
    assert!(prompt_dense_eligible([64, 16, 512], false, true));
    assert!(!prompt_dense_eligible([64, 16, 2048], true, false));
    assert!(!prompt_dense_eligible([16, 2048, 2048], false, false));
}
