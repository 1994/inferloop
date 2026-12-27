use super::super::attention_lowering::*;
use super::super::capture::sparse_attention::sparse_plan;
use super::super::dense_attention::{DenseAttention, SparseNode};
use crate::constants::{ATTENTION_SPLIT_THRESHOLD, KV_BLOCK_TOKENS};
use crate::launch::attention_mma::catalog::Variant;
use crate::tuning::attention::Choice;
use infer_cuda_kernels::contract::VERIFY_LANES;
use infer_ir::SparseAttention;

const SHORT_WINDOW: usize = ATTENTION_SPLIT_THRESHOLD - 1;
const PREPARED: Prepared = Prepared {
    split: true,
    grouped_verify: true,
};

fn prefill(selected: Choice, quantized: bool, fits: bool) -> Lowering {
    let mode = Mode::Prefill {
        selected: Some(selected),
        quantized,
        fits,
    };
    lower(mode, None, Prepared::default())
}

#[test]
fn decode_splits_only_prepared_geometries_over_a_long_enough_span() {
    assert_eq!(lower(Mode::Decode, None, PREPARED), Lowering::Split);
    assert_eq!(
        lower(Mode::Decode, Some(ATTENTION_SPLIT_THRESHOLD), PREPARED),
        Lowering::Split
    );
    assert_eq!(
        lower(Mode::Decode, Some(SHORT_WINDOW), PREPARED),
        Lowering::Decode
    );
    assert_eq!(
        lower(Mode::Decode, None, Prepared::default()),
        Lowering::Decode
    );
}

#[test]
fn verification_groups_exactly_three_lanes_with_shared_operands() {
    let verify = |lanes, operands| Mode::Verify { lanes, operands };
    assert_eq!(
        lower(verify(VERIFY_LANES, true), None, PREPARED),
        Lowering::Grouped
    );
    for (mode, window, prepared) in [
        (verify(VERIFY_LANES - 1, true), None, PREPARED),
        (verify(VERIFY_LANES, false), None, PREPARED),
        (verify(VERIFY_LANES, true), Some(SHORT_WINDOW), PREPARED),
        (
            verify(VERIFY_LANES, true),
            None,
            Prepared {
                grouped_verify: false,
                ..PREPARED
            },
        ),
    ] {
        assert_eq!(lower(mode, window, prepared), Lowering::PerLane, "{mode:?}");
    }
}

#[test]
fn a_selected_prefill_kernel_records_only_when_it_fits_the_pool() {
    let mma = Choice::Mma {
        variant: Variant::FlashInfer,
    };
    for kernel in [mma, Choice::MmaF16] {
        assert_eq!(prefill(kernel, true, true), Lowering::Mma);
        assert_eq!(prefill(kernel, true, false), Lowering::Prefill);
    }
    for kernel in [
        Choice::RustSimt,
        Choice::SharedKv,
        Choice::VectorSharedKv,
        Choice::VectorSharedKvCombined,
    ] {
        assert_eq!(prefill(kernel, true, true), Lowering::Simt);
        assert_eq!(prefill(kernel, true, false), Lowering::Prefill);
    }
}

#[test]
fn the_query_tile_applies_only_to_quantized_pages() {
    let tiled = Choice::Tiled { query_tile: 32 };
    assert_eq!(prefill(tiled, true, true), Lowering::Tiled(32));
    assert_eq!(prefill(tiled, false, true), Lowering::Prefill);
    assert_eq!(prefill(Choice::Simt, true, true), Lowering::Prefill);
    let untuned = Mode::Prefill {
        selected: None,
        quantized: true,
        fits: true,
    };
    assert_eq!(lower(untuned, None, PREPARED), Lowering::Prefill);
}

#[test]
fn batched_lanes_allocates_verify_workspace_for_non_fp8_kv() {
    use super::super::slot_batch::batched_lanes;

    assert_eq!(batched_lanes(20, 0, true), Some(20));
    assert_eq!(batched_lanes(20, 1, true), Some(20));
    assert_eq!(batched_lanes(20, VERIFY_LANES, true), None);
    assert_eq!(batched_lanes(20, VERIFY_LANES, false), Some(60));
    assert_eq!(batched_lanes(20, 4, true), Some(80));
}

#[test]
fn slots_lowers_shared_paged_and_pooled_root_across_profiles_and_windows() {
    let shared_bf16 = LanesEligibility {
        backing: Some(LanesBacking::SharedPaged),
        table_group: 1,
        bf16_profile: true,
        kernel_stacks: true,
    };
    assert_eq!(
        lower(Mode::Slots(shared_bf16), None, Prepared::default()),
        Lowering::Lanes {
            backing: LanesBacking::SharedPaged,
            stacked: true,
        }
    );
    assert_eq!(
        lower(
            Mode::Slots(LanesEligibility {
                bf16_profile: false,
                ..shared_bf16
            }),
            None,
            Prepared::default(),
        ),
        Lowering::Lanes {
            backing: LanesBacking::SharedPaged,
            stacked: false,
        }
    );
    let pooled = LanesEligibility {
        backing: Some(LanesBacking::PooledRoot),
        table_group: 1,
        bf16_profile: true,
        kernel_stacks: false,
    };
    assert_eq!(
        lower(
            Mode::Slots(pooled),
            Some(ATTENTION_SPLIT_THRESHOLD),
            Prepared::default()
        ),
        Lowering::Lanes {
            backing: LanesBacking::PooledRoot,
            stacked: false,
        }
    );
    assert_eq!(
        lower(
            Mode::Slots(shared_bf16),
            Some(SHORT_WINDOW),
            Prepared::default()
        ),
        Lowering::PerLane
    );
    assert_eq!(
        lower(
            Mode::Slots(LanesEligibility {
                backing: None,
                ..shared_bf16
            }),
            None,
            Prepared::default(),
        ),
        Lowering::PerLane
    );
}

#[test]
fn slot_verify_preserves_stacked_grouped_lanes_and_sparse_precedence() {
    for bf16_profile in [false, true] {
        for lanes_eligible in [false, true] {
            for grouped_operands in [false, true] {
                for kernel_stacks in [false, true] {
                    let verify = SlotVerify {
                        sparse: false,
                        lanes: VERIFY_LANES,
                        grouped_operands,
                        lane: LanesEligibility {
                            backing: lanes_eligible.then_some(LanesBacking::SharedPaged),
                            table_group: VERIFY_LANES,
                            bf16_profile,
                            kernel_stacks,
                        },
                    };
                    let expected = if bf16_profile && lanes_eligible && kernel_stacks {
                        Lowering::Lanes {
                            backing: LanesBacking::SharedPaged,
                            stacked: true,
                        }
                    } else if grouped_operands {
                        Lowering::Grouped
                    } else if lanes_eligible {
                        Lowering::Lanes {
                            backing: LanesBacking::SharedPaged,
                            stacked: kernel_stacks,
                        }
                    } else {
                        Lowering::PerLane
                    };
                    assert_eq!(
                        lower(Mode::SlotVerify(verify), None, PREPARED),
                        expected,
                        "bf16={bf16_profile} lanes={lanes_eligible} grouped={grouped_operands} stacks={kernel_stacks}"
                    );
                    assert_eq!(
                        lower(Mode::SlotVerify(verify), Some(SHORT_WINDOW), PREPARED),
                        Lowering::PerLane,
                        "short window must fall back to per-lane"
                    );
                }
            }
        }
    }

    // Sparse attention always lowers to Sparse, even with a short window.
    let sparse = SlotVerify {
        sparse: true,
        lanes: VERIFY_LANES,
        grouped_operands: false,
        lane: LanesEligibility::default(),
    };
    assert_eq!(
        lower(Mode::SlotVerify(sparse), Some(SHORT_WINDOW), PREPARED),
        Lowering::Sparse
    );

    // Non-3-lane verify skips Grouped and uses Lanes (stacked when the kernel supports it) even
    // under the canonical profile.
    let wide = SlotVerify {
        sparse: false,
        lanes: VERIFY_LANES + 1,
        grouped_operands: true,
        lane: LanesEligibility {
            backing: Some(LanesBacking::SharedPaged),
            table_group: VERIFY_LANES + 1,
            bf16_profile: false,
            kernel_stacks: true,
        },
    };
    assert_eq!(
        lower(Mode::SlotVerify(wide), None, PREPARED),
        Lowering::Lanes {
            backing: LanesBacking::SharedPaged,
            stacked: true,
        }
    );
}

#[test]
fn decode_plan_and_geometry_check_validate_heads_dim_window_and_cache() -> infer_core::Result<()> {
    let valid = DenseAttention {
        query_heads: 16,
        kv_heads: 4,
        head_dim: 128,
        window: Some(4096),
        state: None,
    };
    let plan = decode_plan(valid)?;
    assert_eq!(plan.heads, 16);
    assert_eq!(plan.kv_heads, 4);
    assert_eq!(plan.dim, 128);
    assert_eq!(plan.window, 4096);
    assert_eq!(plan.block, KV_BLOCK_TOKENS);
    check_decode_geometry(valid, (4, 128), true)?;

    let overflow_window = DenseAttention {
        window: Some(usize::MAX),
        ..valid
    };
    assert!(decode_plan(overflow_window).is_err());

    assert!(
        check_decode_geometry(
            DenseAttention {
                kv_heads: 0,
                ..valid
            },
            (0, 128),
            true
        )
        .is_err()
    );
    assert!(
        check_decode_geometry(
            DenseAttention {
                query_heads: 15,
                ..valid
            },
            (4, 128),
            true
        )
        .is_err()
    );
    assert!(
        check_decode_geometry(
            DenseAttention {
                head_dim: 96,
                ..valid
            },
            (4, 96),
            true
        )
        .is_err()
    );
    assert!(check_decode_geometry(valid, (2, 128), true).is_err());
    assert!(check_decode_geometry(valid, (4, 64), true).is_err());
    assert!(check_decode_geometry(valid, (4, 128), false).is_err());
    Ok(())
}

#[test]
fn sparse_plan_uses_explicit_scale_or_default_inverse_sqrt_head_dim() {
    let sparse = SparseNode {
        query_heads: 16,
        kv_heads: 2,
        head_dim: 64,
        window: Some(256),
        spec: SparseAttention {
            query_heads: 4,
            kv_heads: 1,
            head_dim: 32,
            compress_ratio: 4,
            budget: 32,
            rotary_dim: 16,
            rope_theta: 10_000.0,
            norm_epsilon: 1e-6,
            norm_offset: 1.0,
        },
        bias: None,
        sinks: false,
        state: None,
        index_state: None,
    };
    let default_plan = sparse_plan(sparse, None, 1, (32, 1));
    assert_eq!(default_plan.rule, 1);
    assert_eq!(default_plan.rows, 32);
    assert_eq!(default_plan.groups, 1);
    assert_eq!(default_plan.window, 256);
    assert_eq!(default_plan.top_blocks, 8);
    assert!((default_plan.attn_scale - 0.125).abs() < 1e-6);

    let custom_plan = sparse_plan(sparse, Some(0.25), 0, (12, 4));
    assert_eq!(custom_plan.rule, 0);
    assert_eq!(custom_plan.rows, 12);
    assert_eq!(custom_plan.groups, 4);
    assert!((custom_plan.attn_scale - 0.25).abs() < 1e-6);
}
