//! What a completed tuning preparation measured, and the device identity it is valid for.
//!
//! Platform differences stay here: callers name their invocation in opaque bytes and never see
//! how this backend identifies a driver or device.
use crate::device::{ColdPath, CudaDevice};
use std::fs::{read_to_string, rename, write};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io;
use std::path::{Path, PathBuf};
use std::process::id;

/// Build line of the kernel driver. Where it is unavailable, tuning decisions stay in the
/// process instead of persisting without a driver identity.
#[cfg(target_os = "linux")]
pub(crate) fn driver_build() -> Option<String> {
    read_to_string("/proc/driver/nvidia/version")
        .ok()?
        .lines()
        .find(|line| line.starts_with("NVRM version:"))
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn driver_build() -> Option<String> {
    None
}

/// Driver version and build; `None` when the driver cannot be named, so nothing is reused. Kernel
/// identities carry their device in their own key, so the driver alone scopes them.
pub(crate) fn driver_identity() -> Option<Vec<u8>> {
    let version = CudaDevice::driver_version().ok()?;
    Some(format!("{version}:{}", driver_build()?).into_bytes())
}

/// Hardware of device `ordinal` and the driver identity.
pub(super) fn device_identity(ordinal: usize) -> Option<Vec<u8>> {
    let device = CudaDevice::new(ordinal).ok()?;
    let hardware = serde_json::to_string(device.profile().ok()?).ok()?;
    let mut identity = hardware.into_bytes();
    identity.push(b':');
    identity.extend(driver_identity()?);
    Some(identity)
}

/// The stamp lives beside the table it describes, so removing the cache removes both.
pub(super) fn stamp_path(table: &Path, identity: &[Vec<u8>]) -> PathBuf {
    let mut hasher = DefaultHasher::new();
    identity.hash(&mut hasher);
    table.with_file_name(format!("prepared-{:016x}", hasher.finish()))
}

/// What a completed preparation measured, and how much device memory it started from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prepared {
    /// Pool width the preparation captured and measured.
    pub width: usize,
    /// Allocatable device memory when the preparation started, measured by the process that
    /// launched it ([`allocatable_bytes`]).
    pub free_bytes: u64,
}
impl Prepared {
    fn parse(text: &str) -> Option<Self> {
        let mut fields = text.split_whitespace();
        let width = fields.next()?.parse().ok().filter(|&width| width > 0)?;
        let free_bytes = fields.next()?.parse().ok()?;
        fields
            .next()
            .is_none()
            .then_some(Self { width, free_bytes })
    }

    fn render(self) -> String {
        format!("{} {}", self.width, self.free_bytes)
    }

    /// Whether this preparation still describes a device with `free_bytes` allocatable now.
    ///
    /// Its width is bounded by the memory it saw: a preparation that ran beside another
    /// process's allocation captured a narrower pool, or none, and serving under its width would
    /// cap concurrency long after that memory was released. More free memory than one device
    /// headroom beyond what it saw makes it stale; less only narrows the server's own plan.
    pub(super) const fn covers(self, free_bytes: u64, headroom: u64) -> bool {
        free_bytes <= self.free_bytes.saturating_add(headroom)
    }
}

pub(super) fn read_stamp(table: &Path, stamp: &Path) -> Option<Prepared> {
    if !table.exists() {
        return None;
    }
    Prepared::parse(&read_to_string(stamp).ok()?)
}

pub(super) fn write_stamp(stamp: &Path, prepared: Prepared) -> io::Result<()> {
    let temporary = stamp.with_extension(format!("{}.tmp", id()));
    write(&temporary, prepared.render())?;
    rename(&temporary, stamp)
}

/// Allocatable memory of device `ordinal` as this process sees it.
///
/// `None` when the device cannot be opened. A launcher measures before it starts a preparation
/// and again before it reuses one, so both readings see the same process state.
#[must_use]
pub fn allocatable_bytes(ordinal: usize) -> Option<u64> {
    CudaDevice::new(ordinal)
        .ok()?
        .allocatable_memory_bytes(ColdPath::tuning())
        .ok()
}

fn stamp_for(table: &Path, invocation: &[Vec<u8>], ordinal: usize) -> Option<PathBuf> {
    let mut identity = invocation.to_vec();
    identity.push(device_identity(ordinal)?);
    Some(stamp_path(table, &identity))
}

/// The pool width a completed preparation of this invocation measured on device `ordinal`,
/// stamped next to the machine-local tuning `table`.
///
/// `None` when there is none, or when the device has since gained more free memory than the
/// preparation could use ([`Prepared`]), so it must run again.
#[must_use]
pub fn prepared_width(table: &Path, invocation: &[Vec<u8>], ordinal: usize) -> Option<usize> {
    let stamp = stamp_for(table, invocation, ordinal)?;
    let prepared = read_stamp(table, &stamp)?;
    let device = CudaDevice::new(ordinal).ok()?;
    let free_bytes = device.allocatable_memory_bytes(ColdPath::tuning()).ok()?;
    let headroom = device.profile().ok()?.device_headroom_bytes();
    if prepared.covers(free_bytes, headroom) {
        return Some(prepared.width);
    }
    tracing::info!(target: "infer::tuning", width = prepared.width,
        prepared_free_bytes = prepared.free_bytes, free_bytes, headroom,
        "CUDA preparation ran with less free memory than the device has now; preparing again");
    None
}

/// Record a finished preparation on device `ordinal` next to the tuning `table`. A failure only
/// means the next start prepares again.
pub fn record_prepared(table: &Path, invocation: &[Vec<u8>], ordinal: usize, prepared: Prepared) {
    let Some(stamp) = stamp_for(table, invocation, ordinal) else {
        return;
    };
    if let Err(error) = write_stamp(&stamp, prepared) {
        tracing::warn!(target: "infer::tuning", %error, "CUDA preparation stamp not written");
    }
}
