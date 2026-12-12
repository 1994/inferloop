use super::super::f16::*;
use crate::resident::attention_mma::artifact_identity as attention_mma_artifact_identity;
use crate::resident::attention_mma::catalog::{DIM, HEADS, KV_HEADS, Variant};
use crate::tuning::attention::Choice;
use crate::tuning::attention::SCHEMA as ATTENTION_SCHEMA;
use crate::tuning::attention::mma::SCHEMA as MMA_SCHEMA;

#[test]
fn fp16_selection_identity_is_distinct_from_bf16_and_canonical() {
    assert_ne!(SCHEMA, MMA_SCHEMA);
    assert_ne!(SCHEMA, ATTENTION_SCHEMA);
    assert!(SCHEMA.contains("flashinfer-f16"));
    assert!(MMA_SCHEMA.contains("flashinfer-bf16"));
    assert!(ATTENTION_SCHEMA.contains("prefill-fp8-kv"));
    assert_ne!(artifact_identity(), attention_mma_artifact_identity());
    assert_ne!(
        Choice::MmaF16,
        Choice::Mma {
            variant: Variant::FlashInfer
        }
    );
    assert_eq!(
        serde_json::to_string(&Choice::MmaF16).unwrap(),
        "\"MmaF16\""
    );
}

#[test]
fn fp16_support_matches_flashinfer_geometry_bounds() {
    let compiled = cfg!(target_os = "linux");
    for arch in ["sm_80", "sm_89", "sm_90", "sm_100", "sm_103", "sm_120"] {
        assert_eq!(supported(arch, HEADS, KV_HEADS, DIM, 128, 0), compiled);
        assert_eq!(supported(arch, 16, 2, 128, 128, 2048), compiled);
    }
    assert!(!supported("sm_75", HEADS, KV_HEADS, DIM, 128, 0));
    assert!(!supported("sm_120", 7, 4, DIM, 128, 0));
    assert!(!supported("sm_120", HEADS, KV_HEADS, 192, 128, 0));
    assert!(!supported("sm_120", HEADS, KV_HEADS, DIM, 0, 0));
    assert!(!supported("sm_120", HEADS, KV_HEADS, DIM, 65, 0));
}

#[test]
fn fp16_choice_never_takes_the_bf16_tiled_or_oxide_paths() {
    assert!(!Choice::MmaF16.uses_oxide());
    assert_eq!(Choice::MmaF16.query_tile(), None);
}
