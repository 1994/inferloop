//! How much memory the host can still give this process.
use std::fs::read_to_string;

/// Unit of the values in `/proc/meminfo`.
const KIB: usize = 1024;
/// Memory limit of the control group this process sees as its root, which is a container's own.
const CGROUP_LIMIT: &str = "/sys/fs/cgroup/memory.max";
/// Page-locked memory taken ahead of use stays within this fraction (`1 / 4`) of what is available.
const PINNED_AHEAD_DIVISOR: usize = 4;

/// Memory this process can still take without swapping, within its container's limit if any.
pub fn available_bytes() -> Option<usize> {
    let host = meminfo_available(&read_to_string("/proc/meminfo").ok()?)?;
    // No limit reads as `max`, and a host without control groups has no such file.
    let limit = read_to_string(CGROUP_LIMIT)
        .ok()
        .and_then(|limit| limit.trim().parse().ok());
    Some(limit.map_or(host, |limit| host.min(limit)))
}

/// The `MemAvailable` line of `/proc/meminfo`, in bytes.
pub(super) fn meminfo_available(meminfo: &str) -> Option<usize> {
    let line = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?;
    let kib: usize = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    kib.checked_mul(KIB)
}

/// How much of `wanted` to page-lock before it is used: locked pages cannot be swapped or
/// reclaimed, so a host with little memory left, or an unknown amount, keeps them for others.
#[must_use]
pub fn pinned_ahead(wanted: u64, available: Option<usize>) -> u64 {
    let share = available.map_or(0, |bytes| bytes / PINNED_AHEAD_DIVISOR);
    wanted.min(u64::try_from(share).unwrap_or(u64::MAX))
}
