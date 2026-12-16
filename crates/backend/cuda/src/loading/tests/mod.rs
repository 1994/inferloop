use super::*;
use crate::constants::MAX_MTP_DEPTH;
#[test]
fn attention_profile_defaults_to_canonical() {
    let options = LoadOptions::with_machine_table();
    assert_eq!(
        options.attention_profile,
        crate::AttentionProfile::Canonical
    );
    assert!(!options.attention_profile.is_bf16());
    assert!(!options.attention_profile.is_fp16());
    assert!(!options.attention_profile.is_target_mma());
}
#[test]
fn mtp_depth_controls_the_actual_verification_width() -> Result<()> {
    for depth in [1, 2, 4, 8] {
        let mut options = LoadOptions {
            mtp_depth: depth,
            prefill_width: 32,
            ..LoadOptions::with_machine_table()
        };
        options.resolve_verification()?;
        assert_eq!(options.verification_width, depth + 1);
    }
    let mut mismatch = LoadOptions {
        mtp_depth: 4,
        verification_width: 3,
        ..LoadOptions::with_machine_table()
    };
    assert!(mismatch.resolve_verification().is_err());
    Ok(())
}
#[test]
fn mtp_depth_bounds_are_validated() {
    assert!(
        LoadOptions {
            mtp_depth: 0,
            ..LoadOptions::with_machine_table()
        }
        .validate()
        .is_ok()
    );
    assert!(
        LoadOptions {
            mtp_depth: MAX_MTP_DEPTH,
            ..LoadOptions::with_machine_table()
        }
        .validate()
        .is_ok()
    );
    assert!(
        LoadOptions {
            mtp_depth: MAX_MTP_DEPTH + 1,
            ..LoadOptions::with_machine_table()
        }
        .validate()
        .is_err()
    );
}

#[cfg(feature = "cuda-tile")]
mod attention_prefill_model;
#[cfg(feature = "cuda-tile")]
mod budget;
mod concurrency;
mod decode_path;
#[cfg(feature = "cuda-tile")]
mod gated_norm_model;
mod grouped_int_tiled;
mod head_padding;
mod norm_fp4_model;
#[cfg(feature = "cuda-tile")]
mod norm_fp4_quant;
mod norm_maximum_model;
#[cfg(feature = "cuda-tile")]
pub mod nvfp4_fixture;
mod oxide_attention;
mod parallel_quant;
mod parallel_quant_pool;
mod phase;
mod ple;
#[cfg(feature = "cuda-tile")]
mod pool_gemv_cost;
mod pool_gemv_model;
mod pool_greedy_lifecycle;
#[cfg(feature = "cuda-tile")]
mod prefill_demand_model;
#[cfg(feature = "cuda-tile")]
mod prefill_width;
mod prompt_width_bucket;
mod quant_reuse_model;
mod shape_ab;
mod staging;
mod support;
#[cfg(feature = "cuda-tile")]
mod tower;
mod vendor_fp4_model;
mod weights;
