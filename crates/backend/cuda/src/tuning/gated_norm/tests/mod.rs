//! Cache integrity and actual automatic profiling of native gated norms.
use super::*;
use crate::device::device_error;
use crate::device::paired_timing::paired_times;
use crate::tuning::MIN_REPS;
use crate::tuning::resident_gemm::MeasurementOrder;
use crate::tuning::scope::DeviceScope;
use crate::tuning::search::Evidence;
use evidence::Trial;
use std::fs::read;
#[test]
#[ignore = "cuda-bench: requires CUDA/safe-run and a private frozen tuning table; seeds measured profile"]
fn gated_norm_profile_preserves_all_other_entries() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let path = super::super::machine_table_path()
        .ok_or_else(|| Error::invalid("private tuning table required"))?;
    let before: serde_json::Value =
        serde_json::from_slice(&read(&path).map_err(device_error)?).map_err(device_error)?;
    let device = CudaDevice::new(0)?;
    let session = ResidentTuningSession::with_machine_table();
    for rows in [3072, 12288] {
        let shape = Shape::new(rows, 128, 1e-6f32).ok_or_else(|| Error::invalid("norm fixture"))?;
        resolve(&device, shape, false, &session)?;
        assert_eq!(
            options(device.ordinal(), 128, rows, 1e-6).occupancy_hint(),
            Some(UNMEASURED)
        );
        resolve(&device, shape, true, &session)?;
    }
    let after: serde_json::Value =
        serde_json::from_slice(&read(&path).map_err(device_error)?).map_err(device_error)?;
    let before = before
        .as_object()
        .ok_or_else(|| Error::invariant("tuning table object"))?;
    for (key, value) in before {
        if key != "records" {
            assert_eq!(after[key], *value, "old tuning field {key}");
        }
    }
    let records = before["records"]
        .as_object()
        .ok_or_else(|| Error::invariant("tuning records object"))?;
    for (family, value) in records {
        if family != FAMILY {
            assert_eq!(after["records"][family], *value, "{family} records");
        }
    }
    let table = super::super::TilingTable::load(&path)?;
    // A private table may already hold other geometries; these two must be among them.
    let measured: Vec<_> = search::records::<Key, i32>(&table, FAMILY)
        .into_iter()
        .filter(|entry| {
            [3072, 12288].contains(&entry.key.shape.rows) && entry.key.shape.dimension == 128
        })
        .collect();
    assert!(measured.len() >= 2, "both geometries measured");
    for entry in measured {
        assert!(entry.valid());
        assert_ne!(
            entry.evidence.selected, BASELINE,
            "known profiled prefill should improve"
        );
        let mut bad = entry.clone();
        bad.evidence.exact_candidates_verified = false;
        assert!(!bad.valid());
        let mut bad = entry.clone();
        bad.evidence.confirmation.order = MeasurementOrder::BaselineFirst;
        assert!(!bad.valid());
        let mut bad = entry.clone();
        bad.key.shape.rows = usize::MAX;
        assert!(!bad.valid());
        let mut bad = entry.clone();
        bad.evidence.trials.pop();
        assert!(!bad.valid());
        let mut bad = entry.clone();
        bad.evidence.confirmation.warm.candidate_ms[0] = f32::NAN;
        assert!(!bad.valid());
        println!(
            "{}",
            serde_json::json!({"norm_profile":true,"shape":entry.key.shape,
            "selected_occupancy":entry.evidence.selected,"complete_evidence":true,
            "other_tuning_fields_unchanged":true})
        );
    }
    Ok(())
}
#[test]
fn malformed_norm_shapes_are_rejected() {
    assert!(Shape::new(0, 128, 1e-6).is_none());
    assert!(Shape::new(3072, 256, 1e-6).is_none());
    assert!(Shape::new(usize::MAX, 128, 1e-6).is_none());
    assert!(Shape::new(3072, 128, f32::NAN).is_none());
    assert!(Shape::new(3072, 128, 0.0).is_none());
}
/// A current record selecting `selected` after measuring every candidate on the full output.
fn entry(selected: i32) -> Entry {
    let times = paired_times(&[2.0; MIN_REPS], &[1.0; MIN_REPS]).unwrap();
    let trial = |choice, order| Trial {
        choice,
        order,
        cold: times.clone(),
        warm: times.clone(),
    };
    Entry {
        key: Key::scoped(
            DeviceScope {
                hardware: "device".into(),
                driver_version: 13000,
                driver_build: Some("build".into()),
            },
            "kernels".into(),
            SCHEMA,
            Shape::new(3072, 128, 1e-6).unwrap(),
        ),
        evidence: Evidence {
            selected,
            exact_candidates_verified: true,
            trials: CANDIDATES
                .map(|occupancy| trial(occupancy, MeasurementOrder::BaselineFirst))
                .to_vec(),
            rejected: Some(Vec::new()),
            confirmation: trial(selected, MeasurementOrder::CandidateFirst),
            max_error: None,
            cell: None,
        },
    }
}
#[test]
fn norm_records_hold_only_complete_evidence_under_the_current_protocol() {
    let good = entry(4);
    assert!(good.valid());
    let mut short = good.clone();
    short.evidence.confirmation.cold.baseline_ms.pop();
    assert!(!short.valid());
    let mut slow = good.clone();
    slow.evidence.confirmation.warm.candidate_ms[0] = 0.0;
    assert!(!slow.valid());
    let mut partial = good.clone();
    partial.evidence.exact_candidates_verified = false;
    assert!(!partial.valid());
    assert!(!entry(32).valid());
    let mut former = good.clone();
    former.key = Key::scoped(
        good.key.device,
        good.key.kernels,
        "former-protocol",
        good.key.shape,
    );
    assert!(!former.valid());
}
