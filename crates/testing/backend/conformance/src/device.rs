//! [`Device`] conformance checks every backend's device primitives must pass.
use infer_core::{Error, Result};
use infer_gpu_api::{BufferCopy, CompletionWaker, CopyRun, Device, DeviceBuffer, FenceStatus};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::sleep;
use std::time::{Duration, Instant};

/// Bytes in the buffers the checks allocate: several runs fit with gaps between them.
const BUFFER_BYTES: u64 = 4096;
/// Offset of the second run, past the first run's end, so the runs stay disjoint.
const SECOND_RUN_OFFSET: u64 = 1024;
/// Bytes each run copies.
const RUN_BYTES: u64 = 256;
/// Longest wait for a completion callback that a driver thread delivers after the fence.
const WAKE_TIMEOUT: Duration = Duration::from_secs(10);
/// Pause between checks for a late completion callback.
const WAKE_BACKOFF: Duration = Duration::from_micros(200);

/// Run every device check against `device`.
///
/// # Errors
/// Returns the first violated [`Device`] contract expectation.
pub fn suite<D: Device>(device: &D) -> Result<()> {
    check_allocation(device)?;
    check_write_read(device)?;
    check_batched_copy(device)?;
    check_rejected_copies(device)?;
    check_dropped_buffers_outlive_their_copy(device)?;
    device.synchronize()
}

fn expect(condition: bool, message: &'static str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(Error::invariant(message))
    }
}

/// A byte pattern distinct at every offset of a run, so a misplaced copy cannot match.
fn pattern(bytes: u64, seed: u8) -> Result<Vec<u8>> {
    let len = usize::try_from(bytes).map_err(|_| Error::invalid("pattern length"))?;
    Ok((0..len)
        .map(|i| u8::try_from(i % usize::from(u8::MAX)).unwrap_or_default() ^ seed)
        .collect())
}

fn read_all<D: Device>(device: &D, buffer: &D::Buffer) -> Result<Vec<u8>> {
    let len = usize::try_from(buffer.byte_len()).map_err(|_| Error::invalid("buffer length"))?;
    let mut bytes = vec![0; len];
    device.read(buffer, 0, &mut bytes)?;
    Ok(bytes)
}

fn check_allocation<D: Device>(device: &D) -> Result<()> {
    let properties = device.properties();
    expect(
        properties.max_buffer_bytes > 0,
        "device reports no buffer capacity",
    )?;
    expect(
        device.allocate(0).is_err(),
        "a zero-byte allocation must be rejected",
    )?;
    if let Some(over) = properties.max_buffer_bytes.checked_add(1) {
        expect(
            device.allocate(over).is_err(),
            "an allocation over the device limit must be rejected",
        )?;
    }
    let buffer = device.allocate(BUFFER_BYTES)?;
    expect(buffer.byte_len() == BUFFER_BYTES, "allocation length")?;
    expect(
        read_all(device, &buffer)?.iter().all(|&byte| byte == 0),
        "a new allocation must be zero-filled",
    )
}

fn check_write_read<D: Device>(device: &D) -> Result<()> {
    let buffer = device.allocate(BUFFER_BYTES)?;
    let data = pattern(RUN_BYTES, 0x5a)?;
    device.write(&buffer, SECOND_RUN_OFFSET, &data)?;
    let mut back = vec![0; data.len()];
    device.read(&buffer, SECOND_RUN_OFFSET, &mut back)?;
    expect(back == data, "read must return the written bytes")?;
    let mut head = vec![0xff; data.len()];
    device.read(&buffer, 0, &mut head)?;
    expect(
        head.iter().all(|&b| b == 0),
        "a write must not touch other ranges",
    )?;
    expect(
        device.write(&buffer, BUFFER_BYTES, &[1]).is_err(),
        "a write past the end must be rejected",
    )?;
    expect(
        device.write(&buffer, u64::MAX, &[1]).is_err(),
        "an overflowing write offset must be rejected",
    )?;
    expect(
        device.read(&buffer, BUFFER_BYTES - 1, &mut [0; 2]).is_err(),
        "a read past the end must be rejected",
    )
}

/// Counts completion callbacks, so the checks can require exactly one per fence.
fn counting_waker() -> (CompletionWaker, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    let waker: CompletionWaker = Arc::new(move || {
        counted.fetch_add(1, Ordering::AcqRel);
    });
    (waker, calls)
}

fn await_wake(calls: &AtomicUsize) -> Result<()> {
    let deadline = Instant::now() + WAKE_TIMEOUT;
    while calls.load(Ordering::Acquire) == 0 {
        if Instant::now() > deadline {
            return Err(Error::invariant("completion callback never ran"));
        }
        sleep(WAKE_BACKOFF);
    }
    expect(
        calls.load(Ordering::Acquire) == 1,
        "completion callback ran more than once",
    )
}

fn check_batched_copy<D: Device>(device: &D) -> Result<()> {
    let source = device.allocate(BUFFER_BYTES)?;
    let other = device.allocate(BUFFER_BYTES)?;
    let destination = device.allocate(BUFFER_BYTES)?;
    let first = pattern(RUN_BYTES, 0x11)?;
    let second = pattern(RUN_BYTES, 0x22)?;
    device.write(&source, 0, &first)?;
    device.write(&other, SECOND_RUN_OFFSET, &second)?;
    let runs = [
        CopyRun {
            source_offset: 0,
            destination_offset: SECOND_RUN_OFFSET,
            bytes: RUN_BYTES,
        },
        CopyRun {
            source_offset: 0,
            destination_offset: 0,
            bytes: RUN_BYTES,
        },
    ];
    let from_other = [CopyRun {
        source_offset: SECOND_RUN_OFFSET,
        destination_offset: BUFFER_BYTES - RUN_BYTES,
        bytes: RUN_BYTES,
    }];
    let (waker, calls) = counting_waker();
    let fence = device.copy(
        &[
            BufferCopy {
                source: &source,
                destination: &destination,
                runs: &runs,
            },
            BufferCopy {
                source: &other,
                destination: &destination,
                runs: &from_other,
            },
        ],
        Some(waker),
    )?;
    device.wait(&fence)?;
    expect(
        device.poll(&fence)? == FenceStatus::Complete,
        "a waited fence must poll complete",
    )?;
    await_wake(&calls)?;
    let bytes = read_all(device, &destination)?;
    let at = |offset: u64| -> Result<&[u8]> {
        let start = usize::try_from(offset).map_err(|_| Error::invalid("offset"))?;
        let end = usize::try_from(offset + RUN_BYTES).map_err(|_| Error::invalid("offset"))?;
        bytes.get(start..end).ok_or_else(|| Error::invalid("range"))
    };
    expect(at(0)? == first, "first run")?;
    expect(at(SECOND_RUN_OFFSET)? == first, "repeated source run")?;
    expect(
        at(BUFFER_BYTES - RUN_BYTES)? == second,
        "second buffer's run",
    )?;
    expect(
        at(RUN_BYTES)?.iter().all(|&b| b == 0),
        "bytes between runs must stay untouched",
    )
}

fn check_rejected_copies<D: Device>(device: &D) -> Result<()> {
    let buffer = device.allocate(BUFFER_BYTES)?;
    let destination = device.allocate(BUFFER_BYTES)?;
    let data = pattern(RUN_BYTES, 0x33)?;
    device.write(&buffer, 0, &data)?;
    let reject = |source: &D::Buffer, destination: &D::Buffer, run: CopyRun| {
        device
            .copy(
                &[BufferCopy {
                    source,
                    destination,
                    runs: &[run],
                }],
                None,
            )
            .is_err()
    };
    let run = |source_offset, destination_offset, bytes| CopyRun {
        source_offset,
        destination_offset,
        bytes,
    };
    expect(
        device.copy(&[], None).is_err(),
        "an empty batch must be rejected",
    )?;
    expect(
        reject(&buffer, &destination, run(0, 0, 0)),
        "an empty run must be rejected",
    )?;
    expect(
        reject(&buffer, &destination, run(BUFFER_BYTES - 1, 0, 2)),
        "a source range past the end must be rejected",
    )?;
    expect(
        reject(&buffer, &destination, run(0, u64::MAX, 1)),
        "an overflowing destination range must be rejected",
    )?;
    let alias = buffer.clone();
    expect(
        reject(&buffer, &alias, run(0, RUN_BYTES / 2, RUN_BYTES)),
        "overlapping ranges in one buffer must be rejected",
    )?;
    device.synchronize()?;
    expect(
        read_all(device, &destination)?.iter().all(|&b| b == 0),
        "a rejected copy must submit nothing",
    )
}

fn check_dropped_buffers_outlive_their_copy<D: Device>(device: &D) -> Result<()> {
    let data = pattern(RUN_BYTES, 0x44)?;
    let kept;
    let fence = {
        let source = device.allocate(BUFFER_BYTES)?;
        let destination = device.allocate(BUFFER_BYTES)?;
        device.write(&source, 0, &data)?;
        kept = destination.clone();
        device.copy(
            &[BufferCopy {
                source: &source,
                destination: &destination,
                runs: &[CopyRun {
                    source_offset: 0,
                    destination_offset: 0,
                    bytes: RUN_BYTES,
                }],
            }],
            None,
        )?
        // `source` and this `destination` handle drop here, while the copy may be pending.
    };
    device.wait(&fence)?;
    let mut back = vec![0; data.len()];
    device.read(&kept, 0, &mut back)?;
    expect(
        back == data,
        "a copy must complete after its buffers' handles drop",
    )
}
