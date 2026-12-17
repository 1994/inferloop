use crate::tuning::scope::{DeviceScope, ScenarioKey};

fn device(build: Option<&str>) -> DeviceScope {
    DeviceScope {
        hardware: r#"{"architecture":"sm_120"}"#.to_owned(),
        driver_version: 13_020,
        driver_build: build.map(str::to_owned),
    }
}

fn key(build: Option<&str>) -> ScenarioKey<[usize; 2]> {
    ScenarioKey::scoped(device(build), "kernels".to_owned(), "family-v1", [1, 2])
}

#[test]
fn a_key_is_current_only_under_its_own_protocol_with_complete_identity() {
    let current = key(Some("build"));
    assert!(current.current("family-v1"));
    assert!(!current.current("family-v2"));
    let mut anonymous = current.clone();
    anonymous.kernels.clear();
    assert!(!anonymous.current("family-v1"));
    let blank = key(Some(""));
    assert!(!blank.current("family-v1"));
    assert!(key(None).current("family-v1"));
    let mut unnamed = current;
    unnamed.device.hardware.clear();
    assert!(!unnamed.current("family-v1"));
}

#[test]
fn only_a_known_driver_build_lets_a_record_outlive_the_process() {
    assert!(key(Some("build")).is_persistable());
    assert!(!key(None).is_persistable());
    assert!(!key(Some("")).is_persistable());
}

#[test]
fn a_stored_key_reads_back_equal_with_the_device_beside_the_scenario() {
    let stored = serde_json::to_value(key(Some("build"))).unwrap();
    assert_eq!(stored["driver_version"], 13_020);
    assert_eq!(stored["shape"], serde_json::json!([1, 2]));
    let restored: ScenarioKey<[usize; 2]> = serde_json::from_value(stored).unwrap();
    assert_eq!(restored, key(Some("build")));
}
