//! The AOT runtime on a real device: memory, copies, queries, graph replay, PTX launches, pinned
//! memory and timing.
use super::*;
use std::pin::pin;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{Thread, current, park_timeout, sleep, spawn};
use std::time::{Duration, Instant};

/// Longest a test waits for one wake-up; a missing one fails here instead of hanging.
const WAKE_LIMIT: Duration = Duration::from_secs(10);

/// How long a dropped wait must hold on before the device is let go.
const DROP_HOLD: Duration = Duration::from_millis(100);

struct Unpark(Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// Drive `future`, sleeping between polls until its waker runs.
fn now<T>(future: impl Future<Output = T>) -> T {
    let waker = Waker::from(Arc::new(Unpark(current())));
    let mut future = pin!(future);
    let deadline = Instant::now() + WAKE_LIMIT;
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut Context::from_waker(&waker)) {
            return value;
        }
        assert!(Instant::now() < deadline, "device work never woke its task");
        park_timeout(WAKE_LIMIT);
    }
}

fn ramp(len: u16) -> Vec<f32> {
    (0..len).map(f32::from).collect()
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn memory_round_trips_through_slices_rows_and_reinterpretation() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let values = device.upload(ramp(64))?;
    assert_eq!(device.read(&values)?, ramp(64));
    let rows = values.rows(4)?;
    assert_eq!(device.read(&rows[2])?, ramp(64)[32..48]);
    assert_eq!(device.read(&values.slice(5..9)?)?, ramp(64)[5..9]);
    assert!(values.slice(60..70).is_err());
    let bits = values.reinterpret::<u32>()?;
    assert_eq!(device.read(&bits)?[3], 3.0_f32.to_bits());
    let zeros = now(device.zeroed::<f32>(16))?;
    assert_eq!(device.read(&zeros)?, vec![0.0; 16]);
    assert!(values.watch().watches(&rows[1]));
    assert_eq!(values.identity(), rows[3].identity());
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn transfers_copy_buffers_and_head_prefixes() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let source = device.upload(ramp(64))?;
    let target = device.zeros::<f32>(16)?;
    let rows = source.rows(4)?;
    device.enqueue(|transfers| transfers.copy(target.operand(), rows[1].operand()))?;
    assert_eq!(device.read(&target)?, ramp(64)[16..32]);
    // Two heads of eight positions of width four, copied as three positions into capacity four.
    let heads = device.zeros::<f32>(2 * 4 * 4)?;
    device.enqueue(|transfers| {
        transfers.copy_heads(
            HeadMajor::new(heads.operand(), [2, 4, 4])?,
            HeadMajor::new(source.operand(), [2, 8, 4])?,
            3,
        )
    })?;
    let copied = device.read(&heads)?;
    assert_eq!(copied[..12], ramp(64)[..12]);
    assert_eq!(copied[12..16], [0.0; 4]);
    assert_eq!(copied[16..28], ramp(64)[32..44]);
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn queries_describe_the_device_and_driver() -> Result<()> {
    let (device, arch) = Device::open(0)?;
    assert!(device.attribute(Attribute::ComputeMajor)? >= 7);
    assert_eq!(device.attribute(Attribute::WarpSize)?, 32);
    assert!(device.attribute(Attribute::Multiprocessors)? > 0);
    assert_ne!(device.name()?, "");
    let (free, total) = device.memory_info()?;
    assert!(free <= total && total > 0);
    assert!(driver_version()? >= 12_000);
    assert_eq!(
        arch,
        Arch::from_sm(
            device.attribute(Attribute::ComputeMajor)?,
            device.attribute(Attribute::ComputeMinor)?
        )
    );
    assert!(device.shares_stream(&device.clone()));
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn a_captured_graph_replays_on_its_own_stream() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let (other, _) = Device::open(0)?;
    let graph = device.capture(|_| Ok(()))?;
    assert!(graph.runs_on(&device) && !graph.runs_on(&other));
    now(device.run(graph.launch().followed_by(|| graph.launch())))?;
    device.submit(&graph)?;
    assert!(other.submit(&graph).is_err());
    graph.drain()?;
    now(device.fence())
}

/// Stores `value` at `out[threadIdx.x]`; the driver compiles it for whatever device runs it.
const FILL_PTX: &str = r"
.version 7.0
.target sm_52
.address_size 64
.visible .entry fill(.param .u64 out, .param .u32 value)
{
    .reg .b32 %r<3>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r1, [value];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd3, %r2, 4;
    add.s64 %rd2, %rd2, %rd3;
    st.global.u32 [%rd2], %r1;
    ret;
}
";

/// Threads of one fill launch, and the elements it writes.
const FILL_LEN: u32 = 32;

fn fill(
    device: &Device,
    function: &Arc<Function>,
    out: &Allocation<u32>,
    value: u32,
) -> KernelLaunch {
    // SAFETY: `fill` takes an address and a u32, and writes `FILL_LEN` u32s at the address, which
    // `out` holds; every caller keeps `out` alive until the launch or its graph has run.
    unsafe {
        KernelLaunch::new(
            Arc::clone(function),
            device.stream_id(),
            1,
            FILL_LEN,
            vec![Argument::buffer(out.buffer()), Argument::U32(value)],
        )
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn ptx_launches_run_in_operations_and_captures() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let (other, _) = Device::open(0)?;
    let function = Arc::new(device.load_ptx(FILL_PTX)?.function("fill")?);
    assert!(device.load_ptx(FILL_PTX)?.function("missing").is_err());
    let out = device.zeros::<u32>(FILL_LEN as usize)?;
    let launch = fill(&device, &function, &out, 7);
    now(device.operation(move |operation| operation.launch(launch)))?;
    assert_eq!(device.read(&out)?, vec![7; FILL_LEN as usize]);
    let made = now(device.operation(|operation| {
        // SAFETY: the launch below writes every element before the host reads it.
        let made = unsafe { operation.overwritten::<u32>(FILL_LEN as usize) }?;
        operation.launch(fill(&device, &function, &made, 8))?;
        Ok(made)
    }))?;
    assert_eq!(device.read(&made)?, vec![8; FILL_LEN as usize]);
    let launch = fill(&device, &function, &out, 9);
    let owner = launch.owner();
    let graph = device.capture(|recording| recording.foreign(launch, vec![owner]))?;
    device.sync(graph.launch())?;
    assert_eq!(device.read(&out)?, vec![9; FILL_LEN as usize]);
    let stray = fill(&device, &function, &out, 1);
    assert!(now(other.operation(move |operation| operation.launch(stray))).is_err());
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn readbacks_and_uploads_move_through_pinned_memory() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let source = device.upload((0..16).collect::<Vec<u32>>())?;
    let pinned = Arc::new(Mutex::new(device.pinned::<u32>(8)?));
    assert!(Readback::new(source.clone(), 12..20, Arc::clone(&pinned), 0).is_err());
    let mut copies = Copies::with_capacity(2);
    copies.push(Readback::new(source.clone(), 4..8, Arc::clone(&pinned), 2)?);
    copies.push(Readback::new(
        source.clone(),
        15..16,
        Arc::clone(&pinned),
        7,
    )?);
    now(device.read_back(copies))?;
    let expected = [0, 0, 4, 5, 6, 7, 0, 15];
    assert_eq!(
        pinned
            .lock()
            .map_err(|_| Error::invariant("poisoned"))?
            .as_slice(),
        expected
    );
    let mut overflowing = Copies::with_capacity(1);
    overflowing.push(Readback::new(source, 0..4, Arc::clone(&pinned), 6)?);
    assert!(now(device.read_back(overflowing)).is_err());

    let target = device.zeros::<u32>(4)?;
    let mut staging = device.staging::<u32>(4, 2)?;
    device.enqueue(|transfers| transfers.upload(&mut staging, target.operand(), &[1, 2, 3, 4]))?;
    assert_eq!(device.read(&target)?, [1, 2, 3, 4]);
    assert!(
        device
            .enqueue(|transfers| transfers.upload(&mut staging, target.operand(), &[1, 2]))
            .is_err()
    );
    assert!(device.staging::<u32>(4, 0).is_err());

    let mut host = device.pinned::<u32>(4)?;
    host.as_mut_slice().copy_from_slice(&[5, 6, 7, 8]);
    now(device.operation(|operation| {
        // SAFETY: `host` is borrowed unchanged until the operation has completed.
        unsafe { operation.upload(&target, &host, 3) }
    }))?;
    assert_eq!(device.read(&target)?, [5, 6, 7, 4]);

    for base in 1..=5u32 {
        let slice = [base, base + 1, base + 2, base + 3];
        device.enqueue(|transfers| transfers.upload(&mut staging, target.operand(), &slice))?;
    }
    assert_eq!(device.read(&target)?, [5, 6, 7, 8]);
    device.reap()?;

    let retained_src = device.upload(vec![9u32, 8, 7, 6])?;
    let watch = retained_src.watch();
    device.enqueue(|transfers| transfers.copy(target.operand(), retained_src.operand()))?;
    drop(retained_src);
    assert!(watch.is_live());
    device.synchronize()?;
    assert!(!watch.is_live());
    assert_eq!(device.read(&target)?, [9, 8, 7, 6]);
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn events_time_replays_and_captured_records() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let function = Arc::new(device.load_ptx(FILL_PTX)?.function("fill")?);
    let out = device.zeros::<u32>(FILL_LEN as usize)?;
    let (start, end) = (timing_event(&device)?, timing_event(&device)?);
    let launch = fill(&device, &function, &out, 3);
    let owner = launch.owner();
    let graph = device.capture(|recording| {
        record_event(recording, &start)?;
        recording.foreign(launch, vec![owner])?;
        record_event(recording, &end)
    })?;
    device.sync(graph.launch())?;
    assert!(start.elapsed_ms(&end)? >= 0.0);

    let timing = Timing {
        warmup: Duration::from_millis(1),
        rep: Duration::from_millis(5),
        min_reps: 3,
        max_reps: 50,
        clear_l2: true,
    };
    let (a, b) = device.time_paired(
        &timing,
        || device.sync(graph.launch()),
        || device.sync(graph.launch().followed_by(|| graph.launch())),
    )?;
    assert_eq!(a.times_ms().len(), b.times_ms().len());
    assert!((3..=50).contains(&a.times_ms().len()));
    let mut sorted = a.times_ms().to_vec();
    sorted.sort_by(f32::total_cmp);
    let within = |low: Option<&f32>, high: Option<&f32>| {
        low.zip(high)
            .is_some_and(|(low, high)| (*low..=*high).contains(&a.median_ms()))
    };
    assert!(within(sorted.first(), sorted.last()));
    assert!(a.median_ms().is_finite() && b.median_ms() >= 0.0);
    let bounds = Timing {
        min_reps: 0,
        ..timing
    };
    assert!(device.time_paired(&bounds, || Ok(()), || Ok(())).is_err());
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn a_fence_wakes_once_and_refuses_a_callback_inside_a_capture() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let woken = Arc::new(Mutex::new(0_usize));
    let counted = Arc::clone(&woken);
    let wake = Box::new(move || {
        if let Ok(mut count) = counted.lock() {
            *count += 1;
        }
    });
    let ((), fence) = device.fenced(|| Ok(()), Some(wake))?;
    fence.wait()?;
    device.synchronize()?;
    assert!(fence.is_complete()?);
    assert!(fence.elapsed_ms()?.is_some());
    assert_eq!(*woken.lock().map_err(|_| Error::invariant("poisoned"))?, 1);
    // Inside a capture the callback would become a graph node that frees itself on every replay.
    let mut refused = false;
    let graph = device.capture(|_| {
        refused = device.fenced(|| Ok(()), Some(Box::new(|| {}))).is_err();
        Ok(())
    });
    assert!(refused, "a host callback inside a capture must be refused");
    drop(graph);
    // Outside the capture the gate is open again.
    let ((), after) = device.fenced(|| Ok(()), Some(Box::new(|| {})))?;
    after.wait()
}

/// Counts how often a wait asked to be polled again.
#[derive(Default)]
struct Asked(AtomicUsize);

impl Wake for Asked {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

/// Hold `device`'s stream until the returned sender is used or dropped.
fn hold(device: &Device) -> Result<mpsc::Sender<()>> {
    let (release, held) = mpsc::channel::<()>();
    device.driver.after_completion(Box::new(move || {
        let _ = held.recv_timeout(WAKE_LIMIT);
    }))?;
    Ok(release)
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn waits_return_while_the_stream_is_busy_and_ask_to_be_polled_again() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let source = device.upload(vec![3u32, 4])?;
    let pinned = Arc::new(Mutex::new(device.pinned::<u32>(2)?));
    let release = hold(&device)?;
    let mut copies = Copies::with_capacity(1);
    copies.push(Readback::new(source, 0..2, Arc::clone(&pinned), 0)?);
    let mut readback = pin!(device.read_back(copies));
    let mut fence = pin!(device.fence());
    let asked = Arc::new(Asked::default());
    let waker = Waker::from(Arc::clone(&asked));
    let mut context = Context::from_waker(&waker);
    assert!(readback.as_mut().poll(&mut context).is_pending());
    assert_eq!(asked.0.load(Ordering::Relaxed), 1);
    assert!(fence.as_mut().poll(&mut context).is_pending());
    assert_eq!(asked.0.load(Ordering::Relaxed), 2);
    drop(release);
    now(readback)?;
    now(fence)?;
    let pinned = pinned.lock().map_err(|_| Error::invariant("poisoned"))?;
    assert_eq!(pinned.as_slice(), [3, 4]);
    drop(pinned);
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn dropping_an_unfinished_readback_waits_for_the_device() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let source = device.upload(vec![5u32, 6])?;
    let pinned = Arc::new(Mutex::new(device.pinned::<u32>(2)?));
    let release = hold(&device)?;
    let mut copies = Copies::with_capacity(1);
    copies.push(Readback::new(source, 0..2, Arc::clone(&pinned), 0)?);
    let mut readback = Box::pin(device.read_back(copies));
    let mut idle = Context::from_waker(Waker::noop());
    assert!(readback.as_mut().poll(&mut idle).is_pending());
    // The device is released only while the drop below is already waiting for it.
    let releaser = spawn(move || {
        sleep(DROP_HOLD);
        release.send(())
    });
    let start = Instant::now();
    drop(readback);
    assert!(start.elapsed() >= DROP_HOLD / 2, "drop did not wait");
    releaser
        .join()
        .map_err(|_| Error::invariant("releasing thread panicked"))?
        .map_err(|_| Error::invariant("stream hold ended early"))?;
    let pinned = pinned.lock().map_err(|_| Error::invariant("poisoned"))?;
    assert_eq!(pinned.as_slice(), [5, 6]);
    drop(pinned);
    Ok(())
}

/// Elements of a parked allocation that spans several host blocks and ends inside one.
const PARKED_ELEMENTS: usize = 3 * 1024 * 1024 + 7;

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn parking_and_restoring_never_wait_for_a_busy_device() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let shelf = HostShelf::new(&device, 0, 0)?;
    let values: Vec<u32> = (0..).take(PARKED_ELEMENTS).collect();
    let uploaded = device.upload(values.clone())?;
    let small = device.upload(vec![5u32, 6, 7])?;
    // The first use of a block pins it, so pin them all before timing.
    let mut packer = shelf.pack();
    drop((packer.park(&uploaded)?, packer.park(&small)?));
    drop(packer);
    let release = hold(&device)?;
    let start = Instant::now();
    let copy = device.zeros_ordered::<u32>(PARKED_ELEMENTS)?;
    device.enqueue(|transfers| transfers.copy(copy.operand(), uploaded.operand()))?;
    let mut packer = shelf.pack();
    let parked = (packer.park(&copy)?, packer.park(&small)?);
    drop((packer, copy));
    let restored = (parked.0.restore(&device)?, parked.1.restore(&device)?);
    drop(parked);
    assert!(start.elapsed() < WAKE_LIMIT / 2, "a queued copy waited");
    drop(release);
    assert_eq!(device.read(&restored.0)?, values);
    assert_eq!(device.read(&restored.1)?, [5, 6, 7]);
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn a_block_given_back_with_copies_queued_can_be_refilled() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let shelf = HostShelf::new(&device, 0, 0)?;
    let sources = [vec![1u32; 4], vec![2; 4], vec![3; 4]];
    let uploaded = sources
        .iter()
        .map(|values| device.upload(values.clone()))
        .collect::<Result<Vec<_>>>()?;
    let release = hold(&device)?;
    let mut restored = Vec::new();
    for source in &uploaded {
        // The block returns to the shelf before any copy of this round ran, and the next round
        // takes it again.
        let parked = shelf.pack().park(source)?;
        restored.push(parked.restore(&device)?);
    }
    drop(release);
    for (memory, values) in restored.iter().zip(&sources) {
        assert_eq!(&device.read(memory)?, values);
    }
    Ok(())
}

/// Budget of a shelf that holds two blocks.
const TWO_BLOCKS: u64 = 8 * 1024 * 1024;

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn a_shelf_pins_its_budget_ahead_and_the_rest_on_demand() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let shelf = HostShelf::new(&device, TWO_BLOCKS, TWO_BLOCKS)?;
    assert_eq!(shelf.ready()?, 2);
    let values: Vec<u32> = (0..).take(PARKED_ELEMENTS).collect();
    let uploaded = device.upload(values.clone())?;
    // Four blocks: the two in stock, and two pinned past the budget.
    let parked = shelf.pack().park(&uploaded)?;
    assert_eq!(shelf.ready()?, 0);
    let restored = parked.restore(&device)?;
    drop(parked);
    assert_eq!(shelf.ready()?, 4);
    assert_eq!(device.read(&restored)?, values);
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn a_shelf_grows_to_its_budget_in_the_background() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let shelf = HostShelf::new(&device, 0, TWO_BLOCKS)?;
    let deadline = Instant::now() + WAKE_LIMIT;
    while shelf.ready()? < 2 {
        assert!(Instant::now() < deadline, "blocks were not pinned ahead");
        sleep(Duration::from_millis(1));
    }
    // Two blocks are the whole budget, so a third is pinned by its user.
    let uploaded = device.upload(vec![7u8; 9 * 1024 * 1024])?;
    drop(shelf.pack().park(&uploaded)?);
    assert_eq!(shelf.ready()?, 3);
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn ordinary_allocations_get_memory_dropped_in_stream_order() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let (free, _) = device.memory_info()?;
    let most = usize::try_from(free / 4 * 3)
        .map_err(|_| Error::invariant("free memory exceeds the address space"))?;
    let before = device.pool_reclaimable_bytes()?;
    drop(device.zeros_ordered::<u8>(most)?);
    let unused = device.pool_reclaimable_bytes()? - before;
    assert!(
        unused >= most as u64,
        "{unused} of {most} bytes reclaimable"
    );
    // Three quarters are still with the pool, so this fits only after taking them back.
    let memory = device.zeros::<u8>(most)?;
    assert_eq!(memory.len(), most);
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn memory_dropped_on_a_busy_device_counts_as_available_at_once() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let memory = device.zeros_ordered::<u8>(PARKED_ELEMENTS)?;
    let before = device.pool_reclaimable_bytes()?;
    let release = hold(&device)?;
    drop(memory);
    let after = device.pool_reclaimable_bytes()?;
    drop(release);
    assert!(
        after >= before + PARKED_ELEMENTS as u64,
        "{before} reclaimable bytes became {after}"
    );
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn stream_ordered_memory_keeps_out_of_a_capture() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let memory = device.zeros_ordered::<u8>(PARKED_ELEMENTS)?;
    let before = device.pool_reclaimable_bytes()?;
    let mut refused = false;
    // Capturing succeeds only if neither the drop nor the refused allocation touches the stream.
    let graph = device.capture(|_| {
        drop(memory);
        refused = device.zeros_ordered::<u8>(PARKED_ELEMENTS).is_err();
        Ok(())
    })?;
    assert!(refused, "allocated in stream order during a capture");
    assert!(
        device.pool_reclaimable_bytes()? >= before + PARKED_ELEMENTS as u64,
        "memory dropped during the capture was not freed after it"
    );
    device.submit(&graph)?;
    device.drain_stream()
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn releasing_unused_memory_returns_it_to_the_driver() -> Result<()> {
    let (device, _) = Device::open(0)?;
    drop(device.zeros_ordered::<u8>(PARKED_ELEMENTS)?);
    assert!(device.pool_reclaimable_bytes()? >= PARKED_ELEMENTS as u64);
    device.release_unused()?;
    assert_eq!(device.pool_reclaimable_bytes()?, 0);
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn memory_moved_to_the_host_is_read_in_place() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let values: Vec<u32> = (0..).take(PARKED_ELEMENTS).collect();
    let source = device.upload(values.clone())?;
    let part = source.slice(1..PARKED_ELEMENTS)?;
    let hosted = device.to_host(&part)?;
    drop((source, part));
    let copy = device.zeros::<u32>(hosted.len())?;
    let graph = device.capture(|recording| recording.copy(copy.operand(), hosted.operand()))?;
    device.submit(&graph)?;
    assert_eq!(device.read(&copy)?, values[1..]);
    assert!(
        device.to_host(&hosted).is_err(),
        "it is in host RAM already"
    );
    Ok(())
}
