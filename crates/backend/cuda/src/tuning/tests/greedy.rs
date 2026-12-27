use super::super::greedy::*;
use crate::device::paired_timing::paired_times;
use crate::tuning::MIN_REPS;
use crate::tuning::TilingTable;
use crate::tuning::greedy::SCHEMA;
use crate::tuning::resident_gemm::{MeasurementOrder, ResidentTuningSession};
use crate::tuning::scope::DeviceScope;
use crate::tuning::search::{self, Evidence};
use crate::{
    device::{CudaDevice, device_error},
    launch::greedy::TILE_SEARCH,
};
use infer_core::{Error, Result};

fn entry(hardware: &str, tile: usize) -> Entry {
    let times = paired_times(&[2.0; MIN_REPS], &[1.0; MIN_REPS]).unwrap();
    let trial = |order| Trial {
        choice: tile,
        order,
        cold: times.clone(),
        warm: times.clone(),
    };
    let rejected = protocol()
        .candidates
        .into_iter()
        .filter(|candidate| *candidate != tile)
        .map(|candidate| (candidate, "rejected".to_owned()))
        .collect();
    Entry {
        key: Key::scoped(
            DeviceScope {
                hardware: hardware.into(),
                driver_version: 13020,
                driver_build: Some("driver-build".into()),
            },
            "kernel-A".into(),
            SCHEMA,
            Shape {
                rows: 1,
                vocabulary: 248_320,
            },
        ),
        evidence: Evidence {
            selected: tile,
            exact_candidates_verified: true,
            trials: vec![trial(MeasurementOrder::BaselineFirst)],
            rejected: Some(rejected),
            confirmation: trial(MeasurementOrder::CandidateFirst),
            max_error: None,
            cell: None,
        },
    }
}
fn table(entries: &[Entry]) -> TilingTable {
    let mut table = TilingTable::default();
    let records = table.records.entry(FAMILY.into()).or_default();
    records.extend(
        entries
            .iter()
            .map(|entry| serde_json::to_value(entry).unwrap()),
    );
    table
}
fn cached(table: &TilingTable, key: &Key) -> Option<usize> {
    search::lookup(table, FAMILY, key, Entry::valid).map(|entry| entry.evidence.selected)
}
#[test]
fn persisted_greedy_decisions_require_exact_device_driver_kernel_and_geometry() {
    let first = entry("GPU-A", TILE_SEARCH[1]);
    let second = entry("GPU-B", TILE_SEARCH[2]);
    let entries = table(&[first.clone(), second.clone()]);
    assert_eq!(cached(&entries, &first.key), Some(TILE_SEARCH[1]));
    assert_eq!(cached(&entries, &second.key), Some(TILE_SEARCH[2]));
    for changed in 0..6 {
        let mut key = first.key.clone();
        match changed {
            0 => key.device.driver_version += 1,
            1 => key.device.driver_build = Some("other-build".into()),
            2 => key.kernels = "other-kernel".into(),
            3 => key.shape.rows += 1,
            4 => key.shape.vocabulary += 1,
            _ => key.protocol.push_str(":other-policy"),
        }
        assert_eq!(cached(&entries, &key), None);
    }
}
#[test]
fn persisted_greedy_decisions_reject_missing_confirmation_or_bad_cold_warm_samples() {
    let good = entry("GPU-A", TILE_SEARCH[1]);
    assert!(good.valid());
    let encoded = serde_json::to_string(&good).unwrap();
    let restored: Entry = serde_json::from_str(&encoded).unwrap();
    assert!(restored.valid());
    for bad in 0..6 {
        let mut entry = good.clone();
        let evidence = &mut entry.evidence;
        match bad {
            0 => evidence.confirmation.order = MeasurementOrder::BaselineFirst,
            1 => evidence.confirmation.cold.candidate_ms[0] = f32::NAN,
            2 => {
                evidence.confirmation.warm =
                    paired_times(&[2.0; MIN_REPS], &[3.0; MIN_REPS]).unwrap();
            }
            3 => evidence.trials.clear(),
            4 => {
                evidence.confirmation.cold = paired_times(&[2.0; 2], &[1.0; 2]).unwrap();
            }
            _ => {
                evidence.confirmation.cold.candidate_ms.pop();
            }
        }
        assert_eq!(cached(&table(&[entry]), &good.key), None);
    }
}
#[test]
#[ignore = "cuda-bench: requires CUDA hardware and a writable tuning cache; run under safe-run"]
fn greedy_real_vocabulary_search_records_verified_cold_and_warm_confirmation() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let session = ResidentTuningSession::with_machine_table();
    for rows in [1, 4, 12] {
        let key = key(&device, rows, 248_320)?;
        let entry = tune(&device, key, &session)?
            .ok_or_else(|| Error::invalid("greedy search did not complete"))?;
        assert!(entry.valid());
        let path = super::super::machine_table_path()
            .ok_or_else(|| Error::invalid("greedy test requires tuning table path"))?;
        assert!(search::store(Some(&path), FAMILY, &entry));
        println!("{}", serde_json::to_string(&entry).map_err(device_error)?);
    }
    Ok(())
}
