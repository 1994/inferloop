use super::super::engine::{FamilyMemo, ResolutionSource, TunableFamily, TuningEngine};
use super::super::hardware::HardwareContext;
use super::super::measure::{MIN_REPS, MeasurementOrder};
use super::super::search::{Evidence, Record, Trial};
use super::super::store::{SCHEMA_VERSION, TilingTable, TuningStore, update_table};
use crate::device::paired_timing::paired_times;
use crate::device::{DeviceProfile, device_error};
use infer_core::Result;
use infer_cuda_kernels::contract::catalog::{
    PROJECTION_FP8_CHANNEL_CUBLASLT, PROJECTION_FP8_CHANNEL_MMA,
};
use infer_cuda_kernels::contract::target::{Arch, CUDA_12_8};
use infer_ir::VendorLibAvailability;
use infer_ir::kernel_catalog::{CellFamily, CellScenario, KernelCell, NumericProfile, Phase};
use std::env::temp_dir;
use std::fs::{create_dir, remove_dir_all, write};
use std::path::PathBuf;
use std::process::id;
use std::sync::atomic::{AtomicU64, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = temp_dir().join(format!(
            "infer-cuda-engine-test-{}-{}",
            id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        create_dir(&path).map_err(device_error)?;
        Ok(Self(path))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = remove_dir_all(&self.0);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
struct MockKey {
    id: u32,
    persistable: bool,
}

struct MockFamily {
    permits: bool,
    reject_invalid: bool,
    measure_calls: usize,
    measured_choice: u8,
    default_choice: u8,
}

impl Default for MockFamily {
    fn default() -> Self {
        Self {
            permits: true,
            reject_invalid: false,
            measure_calls: 0,
            measured_choice: 42,
            default_choice: 7,
        }
    }
}

impl TunableFamily for MockFamily {
    type Key = MockKey;
    type Choice = u8;

    fn family_name(&self) -> &'static str {
        "mock_family"
    }

    fn is_persistable(&self, key: &Self::Key) -> bool {
        key.persistable
    }

    fn hardware_default(&self, _hw: &HardwareContext) -> Self::Choice {
        self.default_choice
    }

    fn validate_record(&self, record: &Record<Self::Key, Self::Choice>) -> bool {
        record.evidence.exact_candidates_verified
    }

    fn reject_invalid_cached(&self) -> bool {
        self.reject_invalid
    }

    fn invalid_cache_error(&self) -> &'static str {
        "corrupt mock record"
    }

    fn permits_search(&self) -> bool {
        self.permits
    }

    fn measure(
        &mut self,
        _hw: &HardwareContext,
        key: Self::Key,
    ) -> Result<Option<Record<Self::Key, Self::Choice>>> {
        self.measure_calls += 1;
        let times = paired_times(&[2.0; MIN_REPS], &[1.0; MIN_REPS]).unwrap();
        let make_trial = |order| Trial {
            choice: self.measured_choice,
            order,
            cold: times.clone(),
            warm: times.clone(),
        };
        Ok(Some(Record {
            key,
            evidence: Evidence {
                selected: self.measured_choice,
                exact_candidates_verified: true,
                trials: vec![make_trial(MeasurementOrder::BaselineFirst)],
                rejected: Some(Vec::new()),
                confirmation: make_trial(MeasurementOrder::CandidateFirst),
                max_error: None,
                cell: None,
            },
        }))
    }
}

fn mock_hw() -> Result<HardwareContext> {
    HardwareContext::from_parts(
        DeviceProfile {
            name: "mock-gpu".into(),
            architecture: "sm_90".into(),
            multiprocessors: 132,
            total_memory_bytes: 80 << 30,
            memory_clock_khz: 1_593_000,
            memory_bus_width_bits: 5120,
            l2_cache_bytes: 50 << 20,
        },
        Arch::Sm90,
        CUDA_12_8,
        Some("driver-570".into()),
        VendorLibAvailability::all(),
    )
}

#[test]
fn engine_respects_autotune_flag_budget_and_versioned_persistence() -> Result<()> {
    let dir = TempDir::new()?;
    let path = dir.0.join("tuning.json");
    let hw = mock_hw()?;
    let memo: FamilyMemo<MockKey, u8> = FamilyMemo::new("mock memo poisoned");
    let key = MockKey {
        id: 1,
        persistable: true,
    };

    // Autotune disabled -> returns hardware default without measuring or writing.
    let mut family = MockFamily::default();
    let disabled = TuningEngine::new(&hw, TuningStore::at(Some(path.clone())), false);
    let outcome = disabled.resolve(&mut family, key.clone(), Some(&memo))?;
    assert_eq!(outcome.choice, 7);
    assert_eq!(outcome.source, ResolutionSource::HardwareDefault);
    assert!(!outcome.persisted);
    assert_eq!(family.measure_calls, 0);
    assert!(!path.exists());

    // Budget exhausted -> returns hardware default without measuring.
    family.permits = false;
    let enabled = TuningEngine::new(&hw, TuningStore::at(Some(path.clone())), true);
    let outcome = enabled.resolve(&mut family, key.clone(), Some(&memo))?;
    assert_eq!(outcome.choice, 7);
    assert_eq!(outcome.source, ResolutionSource::HardwareDefault);
    assert_eq!(family.measure_calls, 0);

    // Autotune enabled & permitted -> measures, persists versioned TilingTable, fills memo.
    family.permits = true;
    let outcome = enabled.resolve(&mut family, key.clone(), Some(&memo))?;
    assert_eq!(outcome.choice, 42);
    assert_eq!(outcome.source, ResolutionSource::Measured);
    assert!(outcome.persisted);
    assert_eq!(family.measure_calls, 1);
    let saved = TilingTable::load(&path)?;
    assert_eq!(saved.schema_version, SCHEMA_VERSION);

    // Process memo hit skips table/measurement.
    let outcome = enabled.resolve(&mut family, key, Some(&memo))?;
    assert_eq!(outcome.choice, 42);
    assert_eq!(outcome.source, ResolutionSource::ProcessMemo);
    assert_eq!(family.measure_calls, 1);
    Ok(())
}

#[test]
fn rewriting_an_older_table_stamps_the_current_layout_and_drops_former_sections() -> Result<()> {
    let dir = TempDir::new()?;
    let path = dir.0.join("tuning.json");
    let older = r#"{"schema_version": 2, "records": {}, "resident_gemm": [{"key": {}}]}"#;
    write(&path, older).map_err(device_error)?;
    assert!(update_table(Some(&path), |_| {}));
    let saved = TilingTable::load(&path)?;
    assert_eq!(saved.schema_version, SCHEMA_VERSION);
    assert!(saved.records.is_empty());
    Ok(())
}

#[test]
fn engine_hits_table_cache_and_keeps_ephemeral_keys_in_memo() -> Result<()> {
    let dir = TempDir::new()?;
    let path = dir.0.join("tuning.json");
    let hw = mock_hw()?;
    let persisted_key = MockKey {
        id: 1,
        persistable: true,
    };
    let mut family = MockFamily::default();
    let enabled = TuningEngine::new(&hw, TuningStore::at(Some(path.clone())), true);
    assert_eq!(
        enabled
            .resolve_uncached(&mut family, persisted_key.clone())?
            .source,
        ResolutionSource::Measured
    );

    // Fresh memo hits persisted table cache even when autotune=false.
    let fresh_memo: FamilyMemo<MockKey, u8> = FamilyMemo::new("mock fresh memo");
    let disabled = TuningEngine::new(&hw, TuningStore::at(Some(path)), false);
    let outcome = disabled.resolve(&mut family, persisted_key, Some(&fresh_memo))?;
    assert_eq!(outcome.choice, 42);
    assert_eq!(outcome.source, ResolutionSource::TableCache);
    assert_eq!(family.measure_calls, 1);

    // Non-persistable key measures once into process memo without writing to disk.
    let ephem = MockKey {
        id: 2,
        persistable: false,
    };
    let outcome = enabled.resolve(&mut family, ephem.clone(), Some(&fresh_memo))?;
    assert_eq!(outcome.choice, 42);
    assert_eq!(outcome.source, ResolutionSource::Measured);
    assert!(!outcome.persisted);
    assert_eq!(family.measure_calls, 2);
    let outcome = enabled.resolve(&mut family, ephem, Some(&fresh_memo))?;
    assert_eq!(outcome.source, ResolutionSource::ProcessMemo);
    assert_eq!(family.measure_calls, 2);
    Ok(())
}

#[test]
fn engine_rejects_or_remeasures_invalid_cached_records_per_policy() -> Result<()> {
    let dir = TempDir::new()?;
    let path = dir.0.join("tuning.json");
    let hw = mock_hw()?;
    let times = paired_times(&[2.0; MIN_REPS], &[1.0; MIN_REPS]).unwrap();
    let make_trial = |order| Trial {
        choice: 99,
        order,
        cold: times.clone(),
        warm: times.clone(),
    };
    let key = MockKey {
        id: 7,
        persistable: true,
    };
    let invalid_record = Record {
        key: key.clone(),
        evidence: Evidence {
            selected: 99,
            exact_candidates_verified: false,
            trials: vec![make_trial(MeasurementOrder::BaselineFirst)],
            rejected: Some(Vec::new()),
            confirmation: make_trial(MeasurementOrder::CandidateFirst),
            max_error: None,
            cell: None,
        },
    };
    let mut table = TilingTable::default();
    table.records.insert(
        "mock_family".into(),
        vec![serde_json::to_value(invalid_record).unwrap()],
    );
    write(
        &path,
        serde_json::to_string_pretty(&table).map_err(device_error)?,
    )
    .map_err(device_error)?;

    let engine = TuningEngine::new(&hw, TuningStore::at(Some(path)), true);

    // Strict family fails explicitly on corrupt record.
    let mut strict = MockFamily {
        reject_invalid: true,
        ..MockFamily::default()
    };
    assert!(engine.resolve_uncached(&mut strict, key.clone()).is_err());

    // Lenient family ignores corrupt record and re-measures a valid choice.
    let mut lenient = MockFamily {
        reject_invalid: false,
        ..MockFamily::default()
    };
    let outcome = engine.resolve_uncached(&mut lenient, key)?;
    assert_eq!(outcome.choice, 42);
    assert_eq!(outcome.source, ResolutionSource::Measured);
    Ok(())
}

/// Catalog-backed mock family selecting between FP8 channel cuBLASLt (0) and native MMA (1).
struct CatalogMockFamily {
    digest: String,
    measured_choice: u8,
    measure_calls: usize,
    reject_invalid: bool,
}

impl TunableFamily for CatalogMockFamily {
    type Key = MockKey;
    type Choice = u8;

    fn family_name(&self) -> &'static str {
        "catalog_mock"
    }

    fn catalog_scenario(&self, _key: &Self::Key) -> Option<CellScenario> {
        Some(CellScenario::new(
            CellFamily::PROJECTION,
            Phase::Prefill,
            NumericProfile::FP8_CHANNEL,
        ))
    }

    fn choice_cell(&self, choice: Self::Choice) -> Option<&'static KernelCell> {
        Some(if choice == 0 {
            &PROJECTION_FP8_CHANNEL_CUBLASLT
        } else {
            &PROJECTION_FP8_CHANNEL_MMA
        })
    }

    fn artifact_digest(&self, _key: &Self::Key, _choice: Self::Choice) -> Option<String> {
        Some(self.digest.clone())
    }

    fn is_persistable(&self, key: &Self::Key) -> bool {
        key.persistable
    }

    fn hardware_default(&self, _hw: &HardwareContext) -> Self::Choice {
        1
    }

    fn validate_record(&self, record: &Record<Self::Key, Self::Choice>) -> bool {
        record.evidence.exact_candidates_verified
    }

    fn reject_invalid_cached(&self) -> bool {
        self.reject_invalid
    }

    fn permits_search(&self) -> bool {
        true
    }

    fn measure(
        &mut self,
        _hw: &HardwareContext,
        key: Self::Key,
    ) -> Result<Option<Record<Self::Key, Self::Choice>>> {
        self.measure_calls += 1;
        let times = paired_times(&[2.0; MIN_REPS], &[1.0; MIN_REPS]).unwrap();
        let make_trial = |order| Trial {
            choice: self.measured_choice,
            order,
            cold: times.clone(),
            warm: times.clone(),
        };
        Ok(Some(Record {
            key,
            evidence: Evidence {
                selected: self.measured_choice,
                exact_candidates_verified: true,
                trials: vec![make_trial(MeasurementOrder::BaselineFirst)],
                rejected: Some(Vec::new()),
                confirmation: make_trial(MeasurementOrder::CandidateFirst),
                max_error: None,
                cell: None,
            },
        }))
    }
}

#[test]
fn engine_stamps_catalog_evidence_invalidates_stale_digests_and_rejects_ineligible_cells()
-> Result<()> {
    let dir = TempDir::new()?;
    let path = dir.0.join("tuning.json");
    let hw = mock_hw()?;
    let key = MockKey {
        id: 11,
        persistable: true,
    };

    // Measure choice 1 (MMA) on H200 where cuBLASLt is baseline: stamps MeasuredEvidence.
    let mut family = CatalogMockFamily {
        digest: "kernel-v1".into(),
        measured_choice: 1,
        measure_calls: 0,
        reject_invalid: false,
    };
    let engine = TuningEngine::new(&hw, TuningStore::at(Some(path.clone())), true);
    let measured = engine.resolve_uncached(&mut family, key.clone())?;
    assert_eq!(measured.choice, 1);
    assert_eq!(measured.source, ResolutionSource::Measured);
    assert!(measured.persisted);
    let table = TilingTable::load(&path)?;
    let stored = table.records["catalog_mock"][0].clone();
    assert_eq!(
        stored["cell"]["cell"],
        PROJECTION_FP8_CHANNEL_MMA.id().as_str()
    );
    assert_eq!(stored["cell"]["artifact_digest"], "kernel-v1");

    // Matching digest hits table cache without re-measuring.
    let cached = engine.resolve_uncached(&mut family, key.clone())?;
    assert_eq!(cached.choice, 1);
    assert_eq!(cached.source, ResolutionSource::TableCache);
    assert_eq!(family.measure_calls, 1);

    // Changing kernel/artifact digest invalidates the cached record (lenient re-measures; strict errors).
    family.digest = "kernel-v2".into();
    family.reject_invalid = true;
    assert!(engine.resolve_uncached(&mut family, key.clone()).is_err());
    family.reject_invalid = false;
    let remeasured = engine.resolve_uncached(&mut family, key)?;
    assert_eq!(remeasured.source, ResolutionSource::Measured);
    assert_eq!(family.measure_calls, 2);

    // Cache cuBLASLt (choice 0) on H200, then resolve on H200 without cublasLt -> ineligible!
    family.measured_choice = 0;
    let lt_key = MockKey {
        id: 12,
        persistable: true,
    };
    let lt_measured = engine.resolve_uncached(&mut family, lt_key.clone())?;
    assert_eq!(lt_measured.choice, 0);
    let no_lt_hw = HardwareContext::from_parts(
        hw.profile().clone(),
        Arch::Sm90,
        CUDA_12_8,
        Some("driver-570".into()),
        VendorLibAvailability {
            cublas: true,
            cublas_lt: false,
        },
    )?;
    family.reject_invalid = true;
    let no_lt_engine = TuningEngine::new(&no_lt_hw, TuningStore::at(Some(path)), false);
    assert!(no_lt_engine.resolve_uncached(&mut family, lt_key).is_err());
    Ok(())
}
