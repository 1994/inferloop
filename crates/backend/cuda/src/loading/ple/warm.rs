//! Background read of a host-mapped table into the page cache.
use crate::constants::MIB;
use infer_core::{Error, ErrorCode, Result};
use infer_models::PleFileRange;
use std::fs::{File, read_to_string};
use std::io;
use std::os::unix::fs::FileExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{Builder, JoinHandle};

/// Bytes read between two checks for cancellation.
const WARM_CHUNK_BYTES: usize = MIB;
/// The table may take at most this fraction (`1 / 2`) of the memory the host can still give.
const AVAILABLE_DIVISOR: usize = 2;
/// Unit of the values in `/proc/meminfo`.
const KIB: usize = 1024;
/// Memory limit of the control group this process sees as its root, which is a container's own.
const CGROUP_LIMIT: &str = "/sys/fs/cgroup/memory.max";

/// Reads a mapped table's files once, front to back, on its own thread.
///
/// Loading reads every weight file, which pushes the table's pages out of the page cache. A step
/// then waits for the disk on each cold n-gram row while the GPU idles. The pages stay
/// reclaimable, so this costs no memory the host needs elsewhere. It reads through its own file
/// handles, so the mapping keeps the random-access advice that concurrent lookups rely on.
/// Dropping the value stops the read.
pub(super) struct TableWarmer {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl TableWarmer {
    /// Start reading `files`, or return `None` for an in-memory table and for one that would crowd
    /// the host's memory.
    /// # Errors
    /// Fails when the host refuses another thread.
    pub(super) fn start(files: &[PleFileRange]) -> Result<Option<Self>> {
        let bytes: usize = files.iter().map(|range| range.byte_len).sum();
        if bytes == 0 || available_bytes().is_none_or(|free| free / AVAILABLE_DIVISOR < bytes) {
            return Ok(None);
        }
        let stop = Arc::new(AtomicBool::new(false));
        let cancelled = Arc::clone(&stop);
        let files = files.to_vec();
        let thread = Builder::new()
            .name("infer-ple-warm".into())
            .spawn(move || match read_through(&files, &cancelled) {
                Ok(bytes) => {
                    tracing::info!(target: "infer::load", bytes, "PLE table read into page cache");
                }
                Err(error) => {
                    tracing::warn!(target: "infer::load", %error, "PLE warm-up failed");
                }
            })
            .map_err(|error| {
                Error::new(ErrorCode::Backend, format!("PLE warm-up thread: {error}"))
            })?;
        Ok(Some(Self {
            stop,
            thread: Some(thread),
        }))
    }
}

impl Drop for TableWarmer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if self
            .thread
            .take()
            .is_some_and(|thread| thread.join().is_err())
        {
            tracing::warn!(target: "infer::load", "PLE warm-up thread panicked");
        }
    }
}

/// Read `files` until `stop` is set, and return how many bytes that covered.
fn read_through(files: &[PleFileRange], stop: &AtomicBool) -> io::Result<usize> {
    let mut chunk = vec![0; WARM_CHUNK_BYTES];
    let mut covered = 0;
    for range in files {
        let file = File::open(&range.path)?;
        let mut done = 0;
        while done < range.byte_len {
            if stop.load(Ordering::Relaxed) {
                return Ok(covered);
            }
            let want = (range.byte_len - done).min(chunk.len());
            let at = u64::try_from(range.offset + done).map_err(io::Error::other)?;
            file.read_exact_at(&mut chunk[..want], at)?;
            done += want;
            covered += want;
        }
    }
    Ok(covered)
}

/// Memory this process can still take without swapping, within its container's limit if any.
fn available_bytes() -> Option<usize> {
    let host = meminfo_available(&read_to_string("/proc/meminfo").ok()?)?;
    // No limit reads as `max`, and a host without control groups has no such file.
    let limit = read_to_string(CGROUP_LIMIT)
        .ok()
        .and_then(|limit| limit.trim().parse().ok());
    Some(limit.map_or(host, |limit| host.min(limit)))
}

/// The `MemAvailable` line of `/proc/meminfo`, in bytes.
fn meminfo_available(meminfo: &str) -> Option<usize> {
    let line = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?;
    let kib: usize = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    kib.checked_mul(KIB)
}

#[cfg(test)]
mod tests;
