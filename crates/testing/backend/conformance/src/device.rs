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
/// Bytes of each copy queued ahead of a retention check, so the checked copy is still pending
/// when its handles drop.
const BACKLOG_BYTES: u64 = 1 << 20;
/// Copies queued ahead of a retention check.
const BACKLOG_COPIES: usize = 8;
/// Fresh allocations made after dropping handles, to tempt an allocator into reusing storage.
const REUSE_ALLOCATIONS: usize = 4;
/// Longest wait for a completion callback that a driver thread delivers after the fence.
const WAKE_TIMEOUT: Duration = Duration::from_secs(10);
/// Pause between checks for a late completion callback.
const WAKE_BACKOFF: Duration = Duration::from_micros(200);

/// Run every device check against `device`; `foreign` is another device whose buffers and
/// fences `device` must reject.
///
/// # Errors
/// Returns the first violated [`Device`] contract expectation.
pub fn suite<D: Device>(device: &D, foreign: &D) -> Result<()> {
    check_allocation(device)?;
    check_write_read(device)?;
    check_batched_copy(device)?;
    check_submission_order(device)?;
    check_rejected_copies(device)?;
    check_same_buffer_copy(device)?;
    check_retention(device)?;
    check_foreign_handles(device, foreign)?;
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

fn read_range<D: Device>(
    device: &D,
    buffer: &D::Buffer,
    offset: u64,
    bytes: u64,
) -> Result<Vec<u8>> {
    let len = usize::try_from(bytes).map_err(|_| Error::invalid("read length"))?;
    let mut out = vec![0; len];
    device.read(buffer, offset, &mut out)?;
    Ok(out)
}

fn read_all<D: Device>(device: &D, buffer: &D::Buffer) -> Result<Vec<u8>> {
    read_range(device, buffer, 0, buffer.byte_len())
}

const fn run(source_offset: u64, destination_offset: u64, bytes: u64) -> CopyRun {
    CopyRun {
        source_offset,
        destination_offset,
        bytes,
    }
}

/// Submit one copy of `runs` from `source` to `destination`.
fn copy<D: Device>(
    device: &D,
    source: &D::Buffer,
    destination: &D::Buffer,
    runs: &[CopyRun],
    wake: Option<CompletionWaker>,
) -> Result<D::Fence> {
    device.copy(
        &[BufferCopy {
            source,
            destination,
            runs,
        }],
        wake,
    )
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
    expect(
        read_range(device, &buffer, SECOND_RUN_OFFSET, RUN_BYTES)? == data,
        "read must return the written bytes",
    )?;
    expect(
        read_range(device, &buffer, 0, RUN_BYTES)?
            .iter()
            .all(|&b| b == 0),
        "a write must not touch other ranges",
    )?;
    let tail = BUFFER_BYTES - RUN_BYTES;
    device.write(&buffer, tail, &data)?;
    expect(
        read_range(device, &buffer, tail, RUN_BYTES)? == data,
        "a range ending exactly at the buffer's end must round-trip",
    )?;
    device.write(&buffer, BUFFER_BYTES, &[])?;
    device.read(&buffer, BUFFER_BYTES, &mut [])?;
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
    )?;
    expect(
        device.write(&buffer, BUFFER_BYTES + 1, &[]).is_err()
            && device.read(&buffer, BUFFER_BYTES + 1, &mut []).is_err(),
        "an empty transfer past the end must still be rejected",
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
    let runs = [run(0, SECOND_RUN_OFFSET, RUN_BYTES), run(0, 0, RUN_BYTES)];
    let from_other = [run(SECOND_RUN_OFFSET, BUFFER_BYTES - RUN_BYTES, RUN_BYTES)];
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
    device.wait(&fence)?;
    expect(
        device.poll(&fence)? == FenceStatus::Complete,
        "a waited fence must poll complete, repeatedly",
    )?;
    device.elapsed_ns(&fence)?;
    await_wake(&calls)?;
    expect(
        read_range(device, &destination, 0, RUN_BYTES)? == first,
        "first run",
    )?;
    expect(
        read_range(device, &destination, SECOND_RUN_OFFSET, RUN_BYTES)? == first,
        "a source range may feed several runs",
    )?;
    expect(
        read_range(device, &destination, BUFFER_BYTES - RUN_BYTES, RUN_BYTES)? == second,
        "second buffer's run",
    )?;
    expect(
        read_range(device, &destination, RUN_BYTES, RUN_BYTES)?
            .iter()
            .all(|&b| b == 0),
        "bytes between runs must stay untouched",
    )
}

/// Dependent submissions complete in order, and reads and writes wait for earlier copies.
fn check_submission_order<D: Device>(device: &D) -> Result<()> {
    let (origin, middle, last) = (
        device.allocate(BUFFER_BYTES)?,
        device.allocate(BUFFER_BYTES)?,
        device.allocate(BUFFER_BYTES)?,
    );
    let data = pattern(BUFFER_BYTES, 0x66)?;
    device.write(&origin, 0, &data)?;
    let whole = [run(0, 0, BUFFER_BYTES)];
    let first = copy(device, &origin, &middle, &whole, None)?;
    let second = copy(device, &middle, &last, &whole, None)?;
    // Waiting on the later fence alone must complete the earlier one.
    device.wait(&second)?;
    expect(
        device.poll(&first)? == FenceStatus::Complete,
        "an earlier submission completes no later than a later one",
    )?;
    expect(
        read_all(device, &last)? == data,
        "dependent copies run in order",
    )?;
    let (relay, relayed) = (
        device.allocate(BUFFER_BYTES)?,
        device.allocate(BUFFER_BYTES)?,
    );
    drop(copy(device, &origin, &relay, &whole, None)?);
    drop(copy(device, &relay, &relayed, &whole, None)?);
    // Neither fence is waited: the read must order itself after both copies.
    expect(
        read_all(device, &relayed)? == data,
        "a read must wait for every earlier copy",
    )?;
    let fresh = device.allocate(BUFFER_BYTES)?;
    drop(copy(device, &origin, &fresh, &whole, None)?);
    device.write(&origin, 0, &pattern(BUFFER_BYTES, 0x77)?)?;
    expect(
        read_all(device, &fresh)? == data,
        "a write must wait for an earlier copy that reads its range",
    )
}

fn check_rejected_copies<D: Device>(device: &D) -> Result<()> {
    let buffer = device.allocate(BUFFER_BYTES)?;
    let destination = device.allocate(BUFFER_BYTES)?;
    device.write(&buffer, 0, &pattern(BUFFER_BYTES, 0x33)?)?;
    let alias = buffer.clone();
    let valid = [run(0, 0, RUN_BYTES)];
    let rejected: [(&[CopyRun], &D::Buffer, &str); 9] = [
        (&[], &destination, "a copy without runs must be rejected"),
        (
            &[run(0, 0, 0)],
            &destination,
            "an empty run must be rejected",
        ),
        (
            &[run(BUFFER_BYTES - 1, 0, 2)],
            &destination,
            "a source range past the end must be rejected",
        ),
        (
            &[run(0, u64::MAX, 1)],
            &destination,
            "an overflowing destination range must be rejected",
        ),
        (
            &[run(0, RUN_BYTES / 2, RUN_BYTES)],
            &alias,
            "a run overlapping itself in one buffer must be rejected",
        ),
        (
            &[
                run(0, SECOND_RUN_OFFSET, RUN_BYTES),
                run(RUN_BYTES, SECOND_RUN_OFFSET, RUN_BYTES),
            ],
            &destination,
            "runs writing overlapping ranges must be rejected",
        ),
        (
            &[run(RUN_BYTES, RUN_BYTES / 2, RUN_BYTES)],
            &destination,
            "a copy writing a range an earlier copy of the batch writes must be rejected",
        ),
        (
            &[run(SECOND_RUN_OFFSET, RUN_BYTES / 2, RUN_BYTES)],
            &alias,
            "a copy writing a range an earlier copy of the batch reads must be rejected",
        ),
        (
            &[
                run(0, SECOND_RUN_OFFSET, RUN_BYTES),
                run(SECOND_RUN_OFFSET, 2 * SECOND_RUN_OFFSET, RUN_BYTES),
            ],
            &alias,
            "a run reading a range another run of the copy writes must be rejected",
        ),
    ];
    let (waker, calls) = counting_waker();
    expect(
        device.copy(&[], Some(Arc::clone(&waker))).is_err(),
        "an empty batch must be rejected",
    )?;
    for (runs, target, message) in rejected {
        // A valid copy first: an implementation that submits as it validates leaves it behind.
        let batch = [
            BufferCopy {
                source: &buffer,
                destination: &destination,
                runs: &valid,
            },
            BufferCopy {
                source: &buffer,
                destination: target,
                runs,
            },
        ];
        expect(
            device.copy(&batch, Some(Arc::clone(&waker))).is_err(),
            message,
        )?;
    }
    device.synchronize()?;
    sleep(WAKE_BACKOFF);
    expect(
        calls.load(Ordering::Acquire) == 0,
        "a rejected copy must not call its waker",
    )?;
    expect(
        read_all(device, &destination)?.iter().all(|&b| b == 0),
        "a rejected batch must submit none of its copies",
    )
}

fn check_same_buffer_copy<D: Device>(device: &D) -> Result<()> {
    let buffer = device.allocate(BUFFER_BYTES)?;
    let data = pattern(RUN_BYTES, 0x55)?;
    device.write(&buffer, 0, &data)?;
    let fence = copy(
        device,
        &buffer,
        &buffer,
        &[
            run(0, SECOND_RUN_OFFSET, RUN_BYTES),
            run(0, BUFFER_BYTES - RUN_BYTES, RUN_BYTES),
        ],
        None,
    )?;
    device.wait(&fence)?;
    expect(
        read_range(device, &buffer, SECOND_RUN_OFFSET, RUN_BYTES)? == data
            && read_range(device, &buffer, BUFFER_BYTES - RUN_BYTES, RUN_BYTES)? == data,
        "disjoint runs within one buffer must copy",
    )
}

/// Buffers stay alive until the device finishes with them, after every handle and fence drops.
fn check_retention<D: Device>(device: &D) -> Result<()> {
    let backlog_bytes = BACKLOG_BYTES.min(device.properties().max_buffer_bytes);
    let (big_source, big_target) = (
        device.allocate(backlog_bytes)?,
        device.allocate(backlog_bytes)?,
    );
    let whole_big = [run(0, 0, backlog_bytes)];
    let data = pattern(RUN_BYTES, 0x44)?;
    let source = device.allocate(BUFFER_BYTES)?;
    let destination = device.allocate(BUFFER_BYTES)?;
    device.write(&source, 0, &data)?;
    for _ in 0..BACKLOG_COPIES {
        drop(copy(device, &big_source, &big_target, &whole_big, None)?);
    }
    {
        let staging = device.allocate(BUFFER_BYTES)?;
        let one = [run(0, 0, RUN_BYTES)];
        drop(copy(device, &source, &staging, &one, None)?);
        drop(copy(device, &staging, &destination, &one, None)?);
        // The last handle of `staging` and both fences drop while the copies may be pending.
    }
    drop(source);
    // Allocation zero-fills without draining the queue, so storage freed early and reused here
    // would feed zeros to the pending copies.
    let fresh = (0..REUSE_ALLOCATIONS)
        .map(|_| device.allocate(BUFFER_BYTES))
        .collect::<Result<Vec<_>>>()?;
    device.synchronize()?;
    drop(fresh);
    expect(
        read_range(device, &destination, 0, RUN_BYTES)? == data,
        "a copy must complete after its buffers' handles and fence drop",
    )
}

fn check_foreign_handles<D: Device>(device: &D, foreign: &D) -> Result<()> {
    let (source, destination) = (
        foreign.allocate(BUFFER_BYTES)?,
        foreign.allocate(BUFFER_BYTES)?,
    );
    let local = device.allocate(BUFFER_BYTES)?;
    let one = [run(0, 0, RUN_BYTES)];
    expect(
        device.write(&source, 0, &[1]).is_err()
            && device.read(&source, 0, &mut [0]).is_err()
            && copy(device, &source, &local, &one, None).is_err()
            && copy(device, &local, &destination, &one, None).is_err(),
        "a buffer from another device must be rejected",
    )?;
    let fence = copy(foreign, &source, &destination, &one, None)?;
    expect(
        device.poll(&fence).is_err()
            && device.wait(&fence).is_err()
            && device.elapsed_ns(&fence).is_err(),
        "a fence from another device must be rejected",
    )?;
    foreign.wait(&fence)
}
