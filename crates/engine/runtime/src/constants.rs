//! Named bounds shared by the runtime's bounded collectors, owners and snapshots.

/// Largest capacity accepted for one bounded collector (events, history records or device states).
pub const MAX_BOUNDED_CAPACITY: usize = 1_048_576;
/// Largest poll interval a CPU owner may configure, in microseconds.
pub const MAX_POLL_INTERVAL_US: u64 = 1_000_000;
/// Upper bound on CPUs or NUMA nodes representable in an OS topology bitmap.
pub const MAX_TOPOLOGY_CPUS: usize = 1_048_576;
