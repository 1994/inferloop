use super::super::decode::{
    grouped_parts, grouped_parts_for, lanes_parts_for, lanes_scratch_groups, partitions,
    stacked_parts_for, stacked_scratch_groups,
};
use infer_cuda_kernels::contract::MAX_GROUPED_PARTS;
use infer_cuda_kernels::contract::MAX_STACKED_PARTS;
#[test]
fn partition_tree_obeys_hardware_and_window_without_storage_capacity() {
    assert_eq!(partitions(16, Some(512), 170), 1);
    assert_eq!(partitions(16, None, 8), 1);
    assert_eq!(partitions(16, None, 64), 4);
    assert_eq!(partitions(16, None, 170), 8);
    assert_eq!(partitions(8, None, 170), 16);
    assert_eq!(partitions(24, None, 170), 8);
}

#[test]
fn grouped_partitions_scale_with_hardware_and_stay_inside_admission_bound() {
    // Preserve the measured 5090 layout while avoiding 64-way splits on small devices.
    assert_eq!(grouped_parts(32, 4, 170), Some(64));
    assert_eq!(grouped_parts(32, 4, 16), Some(8));
    assert_eq!(grouped_parts(32, 4, 1), Some(1));
    assert_eq!(grouped_parts(32, 4, 1000), Some(64));
    for sms in 1..512 {
        for kv_heads in [1, 2, 4, 8, 16] {
            let parts = grouped_parts(kv_heads * 8, kv_heads, sms).unwrap();
            assert!(parts.is_power_of_two());
            assert!((1..=MAX_GROUPED_PARTS).contains(&parts));
        }
    }
}

#[test]
fn grouped_partitions_reject_invalid_or_unrepresentable_head_groups() {
    for (heads, kv_heads) in [(0, 4), (32, 0), (31, 4), (68, 4)] {
        assert_eq!(grouped_parts(heads, kv_heads, 170), None);
    }
}

#[test]
fn pooled_launch_shares_the_wave_target_across_slots() {
    // 170 SMs: 255 CTAs over 4 KV heads; four slots per launch need a quarter of the parts.
    assert_eq!(grouped_parts_for(24, 4, 170, 1), grouped_parts(24, 4, 170));
    assert_eq!(grouped_parts_for(24, 4, 170, 4), Some(16));
    assert_eq!(grouped_parts_for(24, 4, 170, 64), Some(1));
    assert_eq!(grouped_parts_for(24, 4, 170, 0), None);
}

#[test]
fn narrow_launches_keep_their_own_split_inside_the_pool_scratch() {
    // An H200 (132 SMs) pool of eight 8-lane verify slots: a one-slot graph splits eight ways
    // rather than inheriting the single split of the 64-lane graph.
    assert_eq!(grouped_parts_for(24, 4, 132, 64), Some(1));
    assert_eq!(grouped_parts_for(24, 4, 132, 8), Some(8));
    for sms in [16, 82, 132, 170] {
        for lanes in [1, 3, 8, 16, 24, 64] {
            let groups = lanes_scratch_groups(24, 4, sms, lanes).unwrap();
            for width in 1..=lanes {
                let parts = grouped_parts_for(24, 4, sms, width).unwrap();
                assert!(
                    width * parts <= groups,
                    "{sms} SMs, {width} of {lanes} lanes"
                );
            }
        }
    }
    assert_eq!(lanes_scratch_groups(24, 4, 132, 0), None);
    assert_eq!(lanes_scratch_groups(31, 4, 132, 8), None);
}

#[test]
fn stacked_launches_keep_several_ctas_per_multiprocessor() {
    // A one-sequence verify on two KV heads: each stacked CTA is one warp, so the split fills
    // every multiprocessor of a 170-SM device at least once and stops at the merge bound.
    for sms in [16, 82, 132, 170] {
        for kv_heads in [1, 2, 4, 8] {
            let parts = stacked_parts_for(kv_heads, sms, 1).unwrap();
            assert!(parts.is_power_of_two() && parts <= MAX_STACKED_PARTS);
            assert!(
                kv_heads * parts >= sms || parts == MAX_STACKED_PARTS,
                "{sms} SMs, {kv_heads} KV heads: {parts} parts"
            );
            for slots in [1, 3, 8, 16, 64] {
                let groups = stacked_scratch_groups(kv_heads, sms, slots).unwrap();
                for width in 1..=slots {
                    let split = stacked_parts_for(kv_heads, sms, width).unwrap();
                    assert!(
                        width * split <= groups,
                        "{sms} SMs, {width} of {slots} slots"
                    );
                }
            }
        }
    }
    assert_eq!(stacked_parts_for(2, 170, 0), None);
    assert_eq!(stacked_scratch_groups(0, 170, 4), None);
}

#[test]
fn multi_lane_launches_keep_several_ctas_per_multiprocessor() {
    for sms in [16, 82, 132, 170] {
        for (heads, kv_heads) in [(8, 2), (16, 4), (32, 8)] {
            // One lane is the measured single-sequence split.
            assert_eq!(
                lanes_parts_for(heads, kv_heads, sms, 1),
                grouped_parts_for(heads, kv_heads, sms, 1)
            );
            for lanes in [2, 3, 8, 16, 32] {
                let parts = lanes_parts_for(heads, kv_heads, sms, lanes).unwrap();
                assert!(parts.is_power_of_two() && parts <= MAX_GROUPED_PARTS);
                // Several resident CTAs per multiprocessor, unless the merge bound stops it.
                assert!(
                    lanes * kv_heads * parts >= 4 * sms || parts == MAX_GROUPED_PARTS,
                    "{sms} SMs, {heads}/{kv_heads} heads, {lanes} lanes: {parts} parts"
                );
                assert!(parts >= grouped_parts_for(heads, kv_heads, sms, lanes).unwrap());
                let groups = lanes_scratch_groups(heads, kv_heads, sms, lanes).unwrap();
                for width in 1..=lanes {
                    let split = lanes_parts_for(heads, kv_heads, sms, width).unwrap();
                    assert!(
                        width * split <= groups,
                        "{sms} SMs, {width} of {lanes} lanes"
                    );
                }
            }
        }
    }
    assert_eq!(lanes_parts_for(8, 2, 170, 0), None);
    assert_eq!(lanes_scratch_groups(8, 0, 170, 4), None);
}
