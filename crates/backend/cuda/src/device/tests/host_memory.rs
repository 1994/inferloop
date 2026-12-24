use super::super::host_memory::{meminfo_available, pinned_ahead};

#[test]
fn available_memory_is_read_from_its_own_line() {
    let info = "MemTotal:       65536 kB\nMemFree:            7 kB\nMemAvailable:   1024 kB\n";
    assert_eq!(meminfo_available(info), Some(1024 * 1024));
    assert_eq!(meminfo_available("MemTotal: 65536 kB\n"), None);
    assert_eq!(meminfo_available("MemAvailable: many kB\n"), None);
}

#[test]
fn pinning_ahead_leaves_most_of_the_free_memory_alone() {
    const GIB: u64 = 1 << 30;
    let host = |gib: u64| Some(usize::try_from(gib * GIB).unwrap());
    assert_eq!(pinned_ahead(4 * GIB, host(48)), 4 * GIB);
    assert_eq!(pinned_ahead(4 * GIB, host(8)), 2 * GIB);
    assert_eq!(pinned_ahead(4 * GIB, None), 0);
    assert_eq!(pinned_ahead(0, host(48)), 0);
}
