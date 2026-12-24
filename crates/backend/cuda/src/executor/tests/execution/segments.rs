//! Which tasks a pooled decode segment may run after a mixed step completed some of them.
use super::super::super::execution::pending_run;

const DONE: Option<()> = Some(());

#[test]
fn run_stops_before_a_completed_task() {
    assert_eq!(pending_run(0, &[true; 3], &[None, DONE, None]), 0..1);
    assert_eq!(pending_run(2, &[true; 3], &[None, DONE, None]), 2..3);
}

#[test]
fn run_stops_before_a_task_the_pool_cannot_decode() {
    let eligible = [true, true, false, true];
    assert_eq!(pending_run(0, &eligible, &[None::<()>; 4]), 0..2);
    assert_eq!(pending_run(3, &eligible, &[None::<()>; 4]), 3..4);
}
