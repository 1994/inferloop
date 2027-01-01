//! Identity of the running kernel driver, which scopes everything a process may reuse on disk.
use super::CudaDevice;
#[cfg(target_os = "linux")]
use std::fs::read_to_string;
#[cfg(target_os = "windows")]
use {super::toolkit_paths::system_directory, std::fs::metadata};

/// Build line of the kernel driver. Where it is unavailable, tuning decisions stay in the
/// process instead of persisting without a driver identity.
#[cfg(target_os = "linux")]
pub fn driver_build() -> Option<String> {
    read_to_string("/proc/driver/nvidia/version")
        .ok()?
        .lines()
        .find(|line| line.starts_with("NVRM version:"))
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
}

/// As above. Windows names no build, so the size and time of the driver's library, which every
/// installation replaces, stand for it.
#[cfg(target_os = "windows")]
pub fn driver_build() -> Option<String> {
    let library = metadata(system_directory()?.join("nvcuda.dll")).ok()?;
    Some(format!("{}:{:?}", library.len(), library.modified().ok()?))
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub fn driver_build() -> Option<String> {
    None
}

/// Driver version and build; `None` when the driver cannot be named, so nothing is reused. Kernel
/// identities carry their device in their own key, so the driver alone scopes them.
pub fn driver_identity() -> Option<Vec<u8>> {
    let version = CudaDevice::driver_version().ok()?;
    Some(format!("{version}:{}", driver_build()?).into_bytes())
}
