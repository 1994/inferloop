use super::super::mma::*;
use crate::device::device_error;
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
    resident::attention_mma::{
        self,
        catalog::{self, Variant},
    },
    tuning::resident_gemm::ResidentTuningSession,
};
use attention_mma::f16;
use infer_core::{Error, Result};
fn entry() -> Entry {
    let shape = Shape {
        heads: 24,
        kv_heads: 4,
        dim: 256,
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
                hardware: r#"{"architecture":"sm_100"}"#.into(),
                driver_version: 13040,
                driver_build: Some("test-driver".into()),
            },
            "a".repeat(64),
            SCHEMA,
            shape,
        ),
        architecture: "sm_100".into(),
        profile: catalog::PROFILE.into(),
        baseline: Choice::Simt,
        selected: Choice::Mma {
            variant: Variant::FlashInfer,
        },
        trials: vec![trial(Variant::FlashInfer)],
    }
}
#[test]
fn bf16_profile_has_its_own_tuning_identity() {
    // The BF16 FlashInfer choice uses its independent schema/table section, never the canonical
    // FP8-KV cache. A canonical entry therefore cannot satisfy this profile.
    assert_ne!(SCHEMA, ATTENTION_SCHEMA);
    assert!(SCHEMA.contains("flashinfer-bf16"));
    assert!(ATTENTION_SCHEMA.contains("prefill-fp8-kv"));
    assert!(catalog::PROFILE.contains("flashinfer-bf16-qkv"));
    // FP16 has its own schema and artifact identity; a BF16 entry can never satisfy it.
    assert_ne!(f16::SCHEMA, SCHEMA);
    assert!(f16::SCHEMA.contains("flashinfer-f16"));
    assert_ne!(f16::artifact_identity(), attention_mma::artifact_identity());
    let mut entry = entry();
    entry.key = Key::scoped(
        entry.key.device.clone(),
        entry.key.kernels.clone(),
        ATTENTION_SCHEMA,
        entry.key.shape,
    );
    assert!(!entry.valid());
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
