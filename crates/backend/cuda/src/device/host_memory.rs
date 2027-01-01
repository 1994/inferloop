//! How much memory the host can still give this process.
#[cfg(target_os = "windows")]
mod windows;
#[cfg(target_os = "windows")]
pub use windows::available_bytes;

#[cfg(target_os = "linux")]
use std::fs::read_to_string;

/// Unit of the values in `/proc/meminfo`.
#[cfg(any(target_os = "linux", test))]
const KIB: usize = 1024;
/// Memory limit of the control group this process sees as its root, which is a container's own.
#[cfg(target_os = "linux")]
const CGROUP_LIMIT: &str = "/sys/fs/cgroup/memory.max";
/// Memory that control group has charged, file cache included.
#[cfg(target_os = "linux")]
const CGROUP_USAGE: &str = "/sys/fs/cgroup/memory.current";
/// Breakdown of that memory.
#[cfg(target_os = "linux")]
const CGROUP_BREAKDOWN: &str = "/sys/fs/cgroup/memory.stat";
/// Page-locked memory taken ahead of use stays within this fraction (`1 / 4`) of what is available.
const PINNED_AHEAD_DIVISOR: usize = 4;

/// Memory this process can still take without swapping, within its container's limit if any.
#[cfg(target_os = "linux")]
pub fn available_bytes() -> Option<usize> {
    let host = meminfo_available(&read_to_string("/proc/meminfo").ok()?)?;
    // No limit reads as `max`, and a host without control groups has no such file.
    let limit = read_to_string(CGROUP_LIMIT)
        .ok()
        .and_then(|limit| limit.trim().parse().ok());
    let Some(limit) = limit else {
        return Some(host);
    };
    let usage = read_to_string(CGROUP_USAGE).ok();
    let used = usage.and_then(|usage| usage.trim().parse().ok());
    let breakdown = read_to_string(CGROUP_BREAKDOWN).unwrap_or_default();
    Some(host.min(cgroup_available(limit, used.unwrap_or(0), &breakdown)))
}

/// What a control group limited to `limit` bytes can still take with `used` charged: file cache
/// it has not touched lately, per its `breakdown`, is reclaimed before the limit is enforced.
#[cfg(any(target_os = "linux", test))]
pub(super) fn cgroup_available(limit: usize, used: usize, breakdown: &str) -> usize {
    let reclaimable = breakdown
        .lines()
        .find_map(|line| line.strip_prefix("inactive_file ")?.trim().parse().ok())
        .unwrap_or(0);
    limit.saturating_sub(used.saturating_sub(reclaimable))
}

/// The `MemAvailable` line of `/proc/meminfo`, in bytes.
#[cfg(any(target_os = "linux", test))]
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
