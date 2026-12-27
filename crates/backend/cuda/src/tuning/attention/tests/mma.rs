use super::super::mma::*;
use crate::device::device_error;
use crate::launch::attention_mma::f16;
use crate::tuning::MIN_REPS;
use crate::tuning::attention::SCHEMA as ATTENTION_SCHEMA;
use crate::tuning::attention::{
    Choice, Key, Shape,
    reference::{self},
};
use crate::tuning::qualify::Times;
use crate::tuning::scope::DeviceScope;
use crate::{
    device::CudaDevice,
    launch::attention_mma::{
        self,
        catalog::{self, Variant},
    },
    tuning::resident_gemm::ResidentTuningSession,
};
use infer_core::{Error, Result};
fn entry_for(architecture: &str, dim: usize) -> Entry {
    let shape = Shape {
        heads: 24,
        kv_heads: 4,
        dim,
        lanes: 256,
        window: 0,
    };
    let case = |history| Case {
        case: history,
        cold: Times {
            baseline_ms: vec![1.0; 10],
            candidate_ms: vec![0.5; 10],
        },
        warm: Times {
            baseline_ms: vec![1.0; 10],
            candidate_ms: vec![0.5; 10],
        },
    };
    let trial = |variant| Trial {
        variant,
        fixtures: reference::FIXTURES,
        elements: reference::FIXTURES * shape.lanes * shape.heads * shape.dim,
        max_f64_error: 0.002,
        forward: histories(shape, capacity(shape))
            .into_iter()
            .map(case)
            .collect(),
        reverse: histories(shape, capacity(shape))
            .into_iter()
            .map(case)
            .collect(),
    };
    Entry {
        key: Key::scoped(
            DeviceScope {
                hardware: format!(r#"{{"architecture":"{architecture}"}}"#),
                driver_version: 13040,
                driver_build: Some("test-driver".into()),
            },
            "a".repeat(64),
            schema_for(architecture, dim),
            shape,
        ),
        architecture: architecture.into(),
        profile: catalog::profile_for(architecture, dim).into(),
        baseline: Choice::Simt,
        selected: Choice::Mma {
            variant: Variant::FlashInfer,
        },
        trials: vec![trial(Variant::FlashInfer)],
        cell: None,
    }
}

fn entry() -> Entry {
    entry_for("sm_100", 256)
}

#[test]
fn bf16_profile_has_its_own_tuning_identity() {
    // The BF16 FlashInfer choice uses its independent schema/table section, never the canonical
    // FP8-KV cache. A canonical entry therefore cannot satisfy this profile.
    assert_ne!(SCHEMA, ATTENTION_SCHEMA);
    assert!(SCHEMA.contains("flashinfer-bf16"));
    assert!(ATTENTION_SCHEMA.contains("prefill-fp8-kv"));
    assert!(catalog::PROFILE.contains("flashinfer-bf16-qkv"));
    // FP8-MMA has its own schema and profile; neither BF16 nor FP16 entries can satisfy it.
    assert_ne!(FP8_SCHEMA, SCHEMA);
    assert_ne!(FP8_SCHEMA, ATTENTION_SCHEMA);
    assert_ne!(FP8_SCHEMA, f16::SCHEMA);
    assert!(FP8_SCHEMA.contains("flashinfer-fp8"));
    assert!(catalog::FP8_PROFILE.contains("flashinfer-fp8-qkv"));
    // FP16 has its own schema and artifact identity; a BF16 entry can never satisfy it.
    assert_ne!(f16::SCHEMA, SCHEMA);
    assert!(f16::SCHEMA.contains("flashinfer-f16"));
    assert_ne!(f16::artifact_identity(), attention_mma::artifact_identity());
    let mut entry = entry_for("sm_80", 256);
    entry.key = Key::scoped(
        entry.key.device.clone(),
        entry.key.kernels.clone(),
        ATTENTION_SCHEMA,
        entry.key.shape,
    );
    assert!(!entry.valid());
    let mut fp8_as_bf16 = entry_for("sm_100", 256);
    fp8_as_bf16.profile = catalog::PROFILE.into();
    fp8_as_bf16.key = Key::scoped(
        fp8_as_bf16.key.device.clone(),
        fp8_as_bf16.key.kernels.clone(),
        SCHEMA,
        fp8_as_bf16.key.shape,
    );
    assert!(!fp8_as_bf16.valid());
    let mut bf16_as_fp8 = entry_for("sm_80", 256);
    bf16_as_fp8.profile = catalog::FP8_PROFILE.into();
    bf16_as_fp8.key = Key::scoped(
        bf16_as_fp8.key.device.clone(),
        bf16_as_fp8.key.kernels.clone(),
        FP8_SCHEMA,
        bf16_as_fp8.key.shape,
    );
    assert!(!bf16_as_fp8.valid());
}

#[test]
fn fp8_mma_and_bf16_mma_enforce_their_own_error_bounds() {
    let mut bf16 = entry_for("sm_80", 256);
    assert!(bf16.valid());
    bf16.trials[0].max_f64_error = 0.0473;
    assert!(!bf16.valid());

    let mut d64 = entry_for("sm_100", 64);
    assert_eq!(d64.profile, catalog::PROFILE);
    assert!(d64.valid());
    d64.trials[0].max_f64_error = 0.0473;
    assert!(!d64.valid());

    let mut fp8 = entry_for("sm_100", 256);
    assert_eq!(fp8.profile, catalog::FP8_PROFILE);
    fp8.trials[0].max_f64_error = 0.0473;
    assert!(fp8.valid());
    fp8.trials[0].max_f64_error = FP8_MAX_ERROR;
    assert!(!fp8.valid());
}

#[test]
fn cluster_selection_requires_complete_independent_profile_evidence() {
    assert!(entry().valid());
    let mut e = entry();
    e.trials.pop();
    assert!(!e.valid());
    let mut e = entry();
    e.architecture = "sm_70".into();
    assert!(!e.valid());
    let mut e = entry();
    e.trials[0].reverse.pop();
    assert!(!e.valid());
    let mut e = entry();
    e.trials[0].fixtures -= 1;
    assert!(!e.valid());
    let mut e = entry();
    e.trials[0].max_f64_error = f64::NAN;
    assert!(!e.valid());
    let mut e = entry();
    e.profile = "canonical-f32".into();
    assert!(!e.valid());
}
#[test]
fn fast_long_case_cannot_hide_a_short_regression() {
    let mut e = entry();
    e.trials[0].forward[0].cold.candidate_ms.fill(1.2);
    assert!(!e.valid());
    e.selected = Choice::Simt;
    assert!(e.valid());
}

#[test]
#[ignore = "cuda-bench: requires CUDA and safe-run; AOT ABI, full BF16-profile F64 sanity and measured architecture/cluster selection"]
fn hardware_mma_aot_graph_and_tuning() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let shape = Shape {
        heads: 24,
        kv_heads: 4,
        dim: 256,
        lanes: 256,
        window: 0,
    };
    let session = ResidentTuningSession::with_machine_table();
    let selected = select(&device, shape, true, &session, Choice::Simt);
    let entry = memo()
        .lock()
        .map_err(|_| Error::invariant("test MMA memo poisoned"))?
        .values()
        .find(|e| e.key.shape == shape)
        .cloned()
        .ok_or_else(|| Error::invalid("MMA numerical and cluster search did not complete"))?;
    assert!(entry.valid());
    assert_eq!(
        select(&device, shape, false, &session, Choice::Simt),
        selected
    );
    println!(
        "MMA_ATTENTION_TUNING {}",
        serde_json::to_string(&entry).map_err(device_error)?
    );
    Ok(())
}
#[test]
fn stored_history_cases_read_as_shared_cases() -> Result<()> {
    let samples = |ms: f32| serde_json::json!(vec![ms; MIN_REPS]);
    let times = serde_json::json!({ "baseline_ms": samples(1.0), "candidate_ms": samples(0.5) });
    let stored = serde_json::json!({ "history": 8192, "cold": times, "warm": times }).to_string();
    let case: Case = serde_json::from_str(&stored).map_err(device_error)?;
    assert_eq!(case.case, 8192);
    assert!(accepted(&case));
    Ok(())
}

/// An entry whose only trial is `variant`, twice as slow as the baseline.
fn slower(architecture: &str, variant: Variant) -> Entry {
    let mut entry = entry_for(architecture, 256);
    entry.selected = Choice::Mma { variant };
    entry.trials[0].variant = variant;
    let trial = &mut entry.trials[0];
    for case in trial.forward.iter_mut().chain(&mut trial.reverse) {
        case.cold.candidate_ms.fill(2.0);
        case.warm.candidate_ms.fill(2.0);
    }
    entry
}

#[test]
fn hopper_keeps_fa3_on_numerics_alone() {
    let mut fa3 = slower("sm_90", Variant::FlashInferFa3);
    assert!(fa3.valid());
    fa3.trials[0].max_f64_error = f64::INFINITY;
    assert!(!fa3.valid());
    // A record from a search over other variants does not stand in for the settled choice.
    assert!(!slower("sm_90", Variant::FlashInfer).valid());
    // Elsewhere a variant that loses the timing is still refused.
    assert!(!slower("sm_120", Variant::FlashInfer).valid());
}

#[test]
fn mma_entry_rejects_mismatched_catalog_cell_evidence() {
    use infer_cuda_kernels::contract::catalog::{
        ATTENTION_PREFILL_FA3_BF16, ATTENTION_PREFILL_FLASHINFER_BF16,
    };
    use infer_ir::kernel_catalog::MeasuredEvidence;

    let mut matching = entry();
    matching.cell = Some(MeasuredEvidence::new(
        ATTENTION_PREFILL_FLASHINFER_BF16.id(),
        Some("digest-v1".to_owned()),
    ));
    assert!(matching.valid());

    let mut mismatched = entry();
    mismatched.cell = Some(MeasuredEvidence::new(
        ATTENTION_PREFILL_FA3_BF16.id(),
        Some("digest-v1".to_owned()),
    ));
    assert!(!mismatched.valid());
}
