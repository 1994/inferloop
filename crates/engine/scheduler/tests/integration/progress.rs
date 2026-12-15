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
