//! Page-locked host memory for a device that is busy.
//!
//! No thread can launch while the driver allocates locked memory, and most of that time goes into
//! the operating system finding and clearing pages. Here this process does that part first, with
//! huge pages where the system has them, so the driver only has to lock and map them.
use super::{CuResult, Device, Pinned, Session, no_locked_memory};
use infer_core::Result;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::Arc;

pub(super) type MemHostRegister = unsafe extern "C" fn(*mut c_void, usize, u32) -> CuResult;
pub(super) type MemHostUnregister = unsafe extern "C" fn(*mut c_void) -> CuResult;

/// Largest page size a supported host is built with (64 KiB on some Arm servers). Memory is
/// locked in whole pages, so an allocation aligned to this shares none with its neighbours.
const PAGE_BYTES: usize = 64 * 1024;
/// `cuMemHostRegister` without flags: memory for copies only.
const REGISTER_DEFAULT: u32 = 0;

/// Zeroed host memory that is resident before the driver sees it.
pub(super) struct HostPages {
    memory: Vec<u8>,
    /// Offset of the first whole page.
    start: usize,
    /// Bytes of the whole pages from there.
    bytes: usize,
}

impl HostPages {
    /// At least `bytes` bytes, or `None` when the host has no room.
    fn resident(bytes: usize) -> Option<Self> {
        let bytes = bytes.max(1).checked_next_multiple_of(PAGE_BYTES)?;
        let total = bytes.checked_add(PAGE_BYTES)?;
        let mut memory: Vec<u8> = Vec::new();
        memory.try_reserve_exact(total).ok()?;
        let start = memory.as_ptr().align_offset(PAGE_BYTES);
        // Only speed depends on the answer, so a refusal is fine.
        #[cfg(target_os = "linux")]
        // SAFETY: the pages lie in this live allocation, and the advice does not change contents.
        let _ = unsafe {
            libc::madvise(
                memory.as_mut_ptr().wrapping_add(start).cast(),
                bytes,
                libc::MADV_HUGEPAGE,
            )
        };
        memory.resize(total, 0);
        Some(Self {
            memory,
            start,
            bytes,
        })
    }

    fn pointer(&mut self) -> *mut c_void {
        self.memory[self.start..].as_mut_ptr().cast()
    }
}

impl Device {
    /// As [`Self::pinned`], for memory locked while the device is busy.
    /// # Errors
    /// Fails when the host has no room or the driver cannot lock the memory.
    pub(crate) fn pinned_beside_launches(&self, bytes: usize) -> Result<Pinned> {
        self.session.bind()?;
        let mut pages =
            HostPages::resident(bytes).ok_or_else(|| no_locked_memory(bytes, &"out of memory"))?;
        let pointer = pages.pointer();
        let locked = pages.bytes;
        // SAFETY: the range is one live allocation, which `Pinned` frees only after it is
        // unregistered.
        let status =
            unsafe { (self.session.driver.mem_host_register)(pointer, locked, REGISTER_DEFAULT) };
        let checked = self.session.driver.check(status);
        checked.map_err(|error| no_locked_memory(bytes, &error))?;
        Ok(Pinned {
            session: Arc::clone(&self.session),
            pointer,
            bytes: locked,
            registered: Some(ManuallyDrop::new(pages)),
        })
    }
}

impl Session {
    /// Unlock and free memory no copy uses any more. Memory the driver keeps mapped leaks.
    pub(super) fn unregister(&self, mut pages: ManuallyDrop<HostPages>) {
        // SAFETY: the memory was registered once and `pages` is its only owner.
        let status = unsafe { (self.driver.mem_host_unregister)(pages.pointer()) };
        if self.driver.check(status).is_ok() {
            drop(ManuallyDrop::into_inner(pages));
        }
    }
}
