//! Background read and mapping of a host table, so lookups neither wait for the disk nor fault.
use crate::constants::MIB;
use crate::device::host_memory::available_bytes;
use infer_core::{Error, ErrorCode, Result};
use infer_models::PleHostTable;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{Builder, JoinHandle};

/// Bytes read between two checks for cancellation.
const WARM_CHUNK_BYTES: usize = MIB;
/// The table may take at most this fraction (`1 / 2`) of the memory the host can still give.
const AVAILABLE_DIVISOR: usize = 2;

/// Reads a mapped table's files once, front to back, on its own thread.
///
/// Loading reads every weight file, which pushes the table's pages out of the page cache. A step
/// then waits for the disk on each cold n-gram row while the GPU idles. The pages stay
/// reclaimable, so this costs no memory the host needs elsewhere. It reads through its own file
/// handles, so the mapping keeps the random-access advice that concurrent lookups rely on. Each
/// chunk is then mapped: a cached page still faults on its first touch, which costs a step of
/// about a thousand random rows more than a millisecond.
/// Dropping the value stops the read.
pub(super) struct TableWarmer {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl TableWarmer {
    /// Start reading the files of `table`, or return `None` for an in-memory table and for one
    /// that would crowd the host's memory.
    /// # Errors
    /// Fails when the host refuses another thread.
    pub(super) fn start(table: &PleHostTable) -> Result<Option<Self>> {
        let bytes: usize = table.file_ranges().iter().map(|range| range.byte_len).sum();
        if bytes == 0 || available_bytes().is_none_or(|free| free / AVAILABLE_DIVISOR < bytes) {
            return Ok(None);
        }
        let stop = Arc::new(AtomicBool::new(false));
        let cancelled = Arc::clone(&stop);
        let table = table.clone();
        let thread = Builder::new()
            .name("infer-ple-warm".into())
            .spawn(move || match read_through(&table, &cancelled) {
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

/// Read and map the files of `table` until `stop` is set, and return how many bytes that covered.
fn read_through(table: &PleHostTable, stop: &AtomicBool) -> io::Result<usize> {
    let mut chunk = vec![0; WARM_CHUNK_BYTES];
    let mut covered = 0;
    let mut mapping = true;
    for (index, range) in table.file_ranges().iter().enumerate() {
        let mut file = File::open(&range.path)?;
        file.seek(SeekFrom::Start(
            u64::try_from(range.offset).map_err(io::Error::other)?,
        ))?;
        let mut done = 0;
        while done < range.byte_len {
            if stop.load(Ordering::Relaxed) {
                return Ok(covered);
            }
            let want = (range.byte_len - done).min(chunk.len());
            file.read_exact(&mut chunk[..want])?;
            // A host that cannot map ahead refuses the first chunk; the read alone still helps.
            mapping = mapping && table.map_ahead(index, done, want);
            done += want;
            covered += want;
        }
    }
    Ok(covered)
}

#[cfg(test)]
mod tests;
