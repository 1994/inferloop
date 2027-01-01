//! Available memory as Windows reports it.
#![expect(
    unsafe_code,
    reason = "The system call that reports memory fills a structure its caller owns"
)]
use std::mem::size_of;
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

/// Physical memory this process can still take without paging, file cache included.
pub fn available_bytes() -> Option<usize> {
    let mut status = MEMORYSTATUSEX {
        dwLength: u32::try_from(size_of::<MEMORYSTATUSEX>()).ok()?,
        ..MEMORYSTATUSEX::default()
    };
    // SAFETY: `status` is writable for the call and its length field states its size.
    let reported = unsafe { GlobalMemoryStatusEx(&raw mut status) };
    if reported == 0 {
        return None;
    }
    usize::try_from(status.ullAvailPhys).ok()
}
