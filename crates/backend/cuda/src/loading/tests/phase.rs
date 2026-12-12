use super::super::phase::{bytes_to_mib, progress_percent, transfer_rate_mib_s};
use std::time::Duration;

#[test]
fn bytes_to_mib_rounds_down() {
    assert_eq!(bytes_to_mib(0), 0);
    assert_eq!(bytes_to_mib(1024 * 1024 - 1), 0);
    assert_eq!(bytes_to_mib(1024 * 1024), 1);
    assert_eq!(bytes_to_mib(16 * 1024 * 1024 * 1024), 16 * 1024);
}

#[test]
fn progress_percent_handles_zero_partial_and_overflow() {
    assert_eq!(progress_percent(0, 0), 100);
    assert_eq!(progress_percent(50, 0), 100);
    assert_eq!(progress_percent(0, 1000), 0);
    assert_eq!(progress_percent(250, 1000), 25);
    assert_eq!(progress_percent(1500, 1000), 100);
    assert_eq!(progress_percent(u64::MAX / 2, u64::MAX), 49);
}

#[test]
fn transfer_rate_mib_s_handles_zero_duration_and_typical_speeds() {
    assert_eq!(transfer_rate_mib_s(1024 * 1024, Duration::ZERO), 0);
    assert_eq!(
        transfer_rate_mib_s(10 * 1024 * 1024 * 1024, Duration::from_secs(2)),
        5 * 1024
    );
    assert_eq!(
        transfer_rate_mib_s(512 * 1024 * 1024, Duration::from_millis(250)),
        2 * 1024
    );
}
