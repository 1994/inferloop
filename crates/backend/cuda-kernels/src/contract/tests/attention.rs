use crate::contract::attention::{DecodePlan, stacks_lanes};
use infer_ir::KvCacheEncoding;

/// The kernel resolves one page per staged tile, so a page that splits a tile must fall back to
/// the scalar path here instead of failing when the launch is recorded.
#[test]
fn lanes_stack_only_over_pages_that_hold_whole_tiles() {
    let stacks = |dim, block| {
        let decode = DecodePlan {
            heads: 16,
            kv_heads: 2,
            dim,
            window: 0,
            block,
        };
        stacks_lanes(&decode, 1, false, KvCacheEncoding::Bf16)
    };
    assert!(stacks(128, 32) && stacks(256, 32) && stacks(256, 16));
    assert!(!stacks(128, 16) && !stacks(256, 8) && !stacks(128, 48));
    assert!(!stacks(128, 0));
}
