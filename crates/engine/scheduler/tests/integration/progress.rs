use infer_scheduler::ProgressGuard;

#[test]
fn progress_guard_only_trips_for_feasible_runnable_work() {
    let mut g = ProgressGuard::new(2).unwrap();
    g.observe(1, false, false).unwrap();
    g.observe(1, true, false).unwrap();
    assert!(g.observe(1, true, false).is_err());
    g.observe(1, true, true).unwrap();
}

#[test]
fn progress_guard_rejects_a_zero_limit_and_checks_restored_limits() {
    assert!(ProgressGuard::new(0).is_err());
    let g = ProgressGuard::new(3).unwrap();
    assert!(g.valid_for(3));
    assert!(!g.valid_for(2));
}

/// Checkpoints store the guard as JSON; a stored guard keeps restoring and counting.
#[test]
fn a_checkpointed_guard_restores_from_its_wire_form() {
    let mut restored: ProgressGuard =
        serde_json::from_str(r#"{"limit":2,"empty_plans":1}"#).unwrap();
    assert!(restored.valid_for(2));
    assert!(restored.observe(1, true, false).is_err());
    let stored = serde_json::to_string(&ProgressGuard::new(2).unwrap()).unwrap();
    assert_eq!(stored, r#"{"limit":2,"empty_plans":0}"#);
}
