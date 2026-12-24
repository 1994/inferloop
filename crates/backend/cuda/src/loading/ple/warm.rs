//! Background read of a host-mapped table into the page cache.
use super::PleHostTable;
use crate::constants::MIB;
use infer_core::{Error, ErrorCode, Result};
use std::fs::read_to_string;
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{Builder, JoinHandle};

/// Bytes read between two checks for cancellation.
const WARM_CHUNK_BYTES: usize = 4 * MIB;
/// Distance between touched bytes; no supported host has smaller pages.
const PAGE_BYTES: usize = 4096;
/// The table may take at most this fraction (`1 / 2`) of the memory the host can still give.
const AVAILABLE_DIVISOR: usize = 2;
/// Unit of the values in `/proc/meminfo`.
const KIB: usize = 1024;

/// Reads a mapped table once, front to back, on its own thread.
///
/// Loading reads every weight file, which pushes the table's pages out of the page cache. A step
/// then waits for the disk on each cold n-gram row while the GPU idles. The pages stay
/// reclaimable, so this costs no memory the host needs elsewhere. Dropping the value stops the
/// read.
pub(super) struct TableWarmer {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl TableWarmer {
    /// Start reading `table`, or return `None` when it would crowd the host's memory.
    /// # Errors
    /// Fails when the host refuses another thread.
    pub(super) fn start(table: PleHostTable) -> Result<Option<Self>> {
        let available = read_to_string("/proc/meminfo")
            .ok()
            .and_then(|info| available_bytes(&info));
        if available.is_none_or(|bytes| bytes / AVAILABLE_DIVISOR < table.raw_byte_len()) {
            return Ok(None);
        }
        let stop = Arc::new(AtomicBool::new(false));
        let cancelled = Arc::clone(&stop);
        let thread = Builder::new()
            .name("infer-ple-warm".into())
            .spawn(move || match touch(&table, &cancelled) {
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

/// Read one byte of every page until `stop` is set, and return how many bytes that covered.
fn touch(table: &PleHostTable, stop: &AtomicBool) -> Result<usize> {
    let mut covered = 0;
    table.for_each_raw_chunk(WARM_CHUNK_BYTES, |chunk| {
        if !stop.load(Ordering::Relaxed) {
            for byte in chunk.iter().step_by(PAGE_BYTES) {
                black_box(*byte);
            }
            covered += chunk.len();
        }
        Ok(())
    })?;
    Ok(covered)
}

/// Memory the kernel can give without swapping, from the text of `/proc/meminfo`.
fn available_bytes(meminfo: &str) -> Option<usize> {
    let line = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?;
    let kib: usize = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    kib.checked_mul(KIB)
}

#[cfg(test)]
mod tests;
