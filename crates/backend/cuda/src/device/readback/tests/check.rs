use super::super::*;
use crate::device::device_error;
use crate::kernel_source::runtime::Allocation;
use crate::kernel_source::runtime::Graph;
use infer_core::Error;
use std::hint::black_box;
use std::thread::yield_now;
use std::time::{Duration, Instant};

type Allocations = Vec<Allocation<f32>>;

#[test]
#[ignore = "cuda-device: requires NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn tensor_readback_poll_does_not_wait_for_prior_stream_work() -> Result<()> {
    use std::future::{Future, poll_fn};
    use std::pin::pin;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::task::Poll;

    let device = CudaDevice::new(0)?;
    let source = device.runtime().upload(vec![1.0_f32, 2.0])?;
    let mut readbacks = Readbacks::allocated(&device, source.len())?;
    let released = Arc::new(AtomicBool::new(false));
    let timed_out = Arc::new(AtomicBool::new(false));
    let (gate, expired) = (released.clone(), timed_out.clone());
    queue_test_gate(&device, move || {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !gate.load(Ordering::Acquire) {
            if Instant::now() >= deadline {
                expired.store(true, Ordering::Release);
                break;
            }
            yield_now();
        }
    })?;
    let mut future = pin!(device.read_allocation(&source, &mut readbacks));
    let first = asynchronous::block_on(poll_fn(|context| {
        Poll::Ready(future.as_mut().poll(context))
    }));
    released.store(true, Ordering::Release);
    assert!(
        !timed_out.load(Ordering::Acquire),
        "readback poll waited for GPU"
    );
    assert!(first.is_pending());
    let result = asynchronous::block_on(future)?;
    assert_eq!(result, vec![1.0, 2.0]);
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn large_logit_geometry_preserves_hidden_only_readback() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let runtime = device.runtime();
    let hidden = runtime.upload(vec![1.0_f32; 2])?;
    let count = MAX_READBACK_STAGING_BYTES / size_of::<f32>();
    let logits = runtime.zeros::<f32>(count)?;
    let mut readbacks = Readbacks::contiguous(&device, &hidden, &logits, 2)?;
    let destination = runtime.zeros::<f32>(2)?;
    let graph = device
        .tile()
        .capture(|scope| scope.copy(destination.buffer(), hidden.buffer()))?;
    let sources = [
        Some(ReadbackSource::slice(&hidden, 0, 1)),
        None,
        Some(ReadbackSource::slice(&hidden, 1, 1)),
        None,
    ];
    let rows = readbacks.run(&device, &graph, &sources)?;
    assert_eq!(rows, vec![vec![1.0], vec![], vec![1.0], vec![]]);
    let arena = readbacks.arena.clone().unwrap();
    for lane in [1, 3, 1, 3] {
        let mut selected = sources.clone();
        selected[lane] = Some(ReadbackSource::slice(&logits, 0, count / 2));
        let rows = readbacks.run(&device, &graph, &selected)?;
        assert_eq!(rows[lane].len(), count / 2);
        assert!(rows[lane].iter().all(|&value| value == 0.0));
        assert!(Arc::ptr_eq(&arena, readbacks.arena.as_ref().unwrap()));
        assert!(readbacks.buffers.is_empty());
    }
    assert_eq!(
        readbacks
            .prepare(
                &device,
                &[sources[0].clone(), Some(ReadbackSource::all(&logits))]
            )
            .err()
            .map(|error| error.code),
        Some(ErrorCode::Capacity)
    );
    Ok(())
}

fn fixtures(device: &CudaDevice) -> Result<(Allocations, Allocations)> {
    let runtime = device.runtime();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for lane in 0..33_u16 {
        let size = if lane == 32 { 248_320 } else { 5120 };
        inputs.push(runtime.upload(vec![f32::from(lane); size])?);
        outputs.push(runtime.zeros::<f32>(size)?);
    }
    Ok((inputs, outputs))
}

#[test]
#[ignore = "cuda-device: requires NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn pinned_readbacks_ordering_and_overhead() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let runtime = device.runtime();
    let (inputs, outputs) = fixtures(&device)?;
    let graph = device.tile().capture(|scope| {
        for (output, input) in outputs.iter().zip(&inputs) {
            scope.copy(output.buffer(), input.buffer())?;
        }
        Ok(())
    })?;
    let sources = outputs
        .iter()
        .map(|output| Some(ReadbackSource::all(output)))
        .collect::<Vec<_>>();
    let mut readbacks = Readbacks::default();
    for token in 0..8_u16 {
        let data = runtime.upload(vec![f32::from(token); 5120])?;
        runtime.enqueue(|transfers| transfers.copy(inputs[0].buffer(), data.buffer()))?;
        let mut selected = sources.clone();
        if token % 2 == 0 {
            selected[1] = None;
        }
        let results = readbacks.run(&device, &graph, &selected)?;
        for (lane, row) in results.iter().enumerate() {
            if selected[lane].is_none() {
                assert_eq!(row.as_slice(), &[0.0_f32; 0]);
                continue;
            }
            let expected = if lane == 0 {
                token
            } else {
                u16::try_from(lane).map_err(device_error)?
            };
            assert!(
                row.iter()
                    .all(|value| value.to_bits() == f32::from(expected).to_bits())
            );
            assert_eq!(row.len(), if lane == 32 { 248_320 } else { 5120 });
        }
    }
    let retained = Arc::clone(
        readbacks.buffers[0]
            .as_ref()
            .ok_or_else(|| Error::invariant("pinned reuse"))?,
    );
    let _ = readbacks.run(&device, &graph, &sources)?;
    assert!(Arc::ptr_eq(
        &retained,
        readbacks.buffers[0]
            .as_ref()
            .ok_or_else(|| Error::invariant("pinned reuse"))?
    ));
    let over_budget = vec![sources[32].clone(); 68];
    assert_eq!(
        readbacks
            .run(&device, &graph, &over_budget)
            .err()
            .map(|e| e.code),
        Some(ErrorCode::Capacity)
    );
    let other = CudaDevice::new(0)?;
    assert!(readbacks.run(&other, &graph, &sources).is_err());
    measure(&device, &graph, (&sources, &outputs), &mut readbacks)?;
    let mut single = Readbacks::default();
    let _ = single.run(&device, &graph, &sources[32..])?;
    measure(
        &device,
        &graph,
        (&sources[32..], &outputs[32..]),
        &mut single,
    )?;
    let empty = readbacks.run(&device, &graph, &[None, None])?;
    assert_eq!(empty, vec![Vec::<f32>::new(), Vec::new()]);
    partial_readback(&device, &graph, &mut readbacks)?;
    readbacks.poisoned = true;
    assert!(readbacks.run(&device, &graph, &sources).is_err());
    Ok(())
}

/// A mid-tensor range copies exactly those elements; out-of-bounds is rejected.
fn partial_readback(device: &CudaDevice, graph: &Graph, readbacks: &mut Readbacks) -> Result<()> {
    let ramp = device
        .runtime()
        .upload((0..8192_u16).map(f32::from).collect::<Vec<f32>>())?;
    let partial = [Some(ReadbackSource::slice(&ramp, 999, 2345))];
    let rows = readbacks.run(device, graph, &partial)?;
    let expected: Vec<f32> = (999..3344_u16).map(f32::from).collect();
    assert_eq!(rows.len(), 1);
    assert!(
        rows[0]
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    let overflow = [Some(ReadbackSource::slice(&ramp, 8000, 193))];
    assert!(readbacks.run(device, graph, &overflow).is_err());
    Ok(())
}

fn measure(
    device: &CudaDevice,
    graph: &Graph,
    (sources, allocations): (&[Option<ReadbackSource>], &[Allocation<f32>]),
    readbacks: &mut Readbacks,
) -> Result<()> {
    let runtime = device.runtime();
    let mut legacy = Vec::new();
    let mut pinned = Vec::new();
    for round in 0..6 {
        for offset in 0..2 {
            let old = (round + offset) % 2 == 0;
            let start = Instant::now();
            for _ in 0..100 {
                let rows = if old {
                    runtime.sync(graph.launch())?;
                    allocations
                        .iter()
                        .map(|allocation| runtime.read(allocation))
                        .collect::<Result<Vec<_>>>()?
                } else {
                    readbacks.run(device, graph, sources)?
                };
                black_box(rows);
            }
            let us = start.elapsed().as_secs_f64() * 1e6 / 100.0;
            if old {
                legacy.push(us);
            } else {
                pinned.push(us);
            }
        }
    }
    println!(
        "{}",
        serde_json::json!({
            "device": device.name()?, "rows": sources.len(), "iterations_per_round": 100,
            "legacy_wall_us": legacy, "pinned_wall_us": pinned,
            "scope": "33 graph D2D copies plus selected output D2H, including host Vec materialization; rows=33 is prefill Full, rows=1 is logits only; not model throughput"
        })
    );
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn pinned_float_and_integer_graphs_complete_in_order_and_reuse_buffers() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let runtime = device.runtime();
    let float_input = runtime.upload(vec![3.5_f32; 5])?;
    let integer_input = runtime.upload(vec![0_i32; 6])?;
    let middle = runtime.zeros::<i32>(6)?;
    let integer_output = runtime.zeros::<i32>(6)?;
    let float_output = runtime.zeros::<f32>(5)?;
    let graph = device.tile().capture(|scope| {
        scope.copy(float_output.buffer(), float_input.buffer())?;
        scope.copy(middle.buffer(), integer_input.buffer())?;
        Ok(())
    })?;
    let tail = device
        .tile()
        .capture(|scope| scope.copy(integer_output.buffer(), middle.buffer()))?;
    let floats = [Some(ReadbackSource::all(&float_output)), None];
    let mut float_reads = Readbacks::default();
    let mut token_reads = Readbacks::<i32>::default();
    for round in 0..8 {
        if round == 4 {
            float_reads = Readbacks::packed(
                &device,
                float_output.len() * size_of::<f32>(),
                integer_output.len() * size_of::<i32>(),
            )?;
        }
        let expected = vec![round, 0, i32::MAX - round, 1, -round, 0];
        let input = runtime.upload(expected.clone())?;
        runtime.enqueue(|transfers| transfers.copy(integer_input.buffer(), input.buffer()))?;
        let (rows, tokens) = float_reads.run_with_tokens(
            &device,
            &graph,
            &floats,
            (&tail, &mut token_reads, integer_output.clone()),
        )?;
        assert_eq!(rows, vec![vec![3.5; 5], Vec::new()]);
        assert_eq!(tokens, vec![expected.clone()]);
        float_reads.submit_with_tokens_and_middle(
            &device,
            &graph,
            None,
            &floats,
            (&tail, &mut token_reads, integer_output.clone()),
        )?;
        let (rows, tokens) = poll_pair(&mut float_reads, &mut token_reads)?;
        assert_eq!(rows, vec![vec![3.5; 5], Vec::new()]);
        assert_eq!(tokens, vec![expected]);
    }
    let retained = Arc::clone(
        token_reads.buffers[0]
            .as_ref()
            .ok_or_else(|| Error::invariant("integer pinned reuse"))?,
    );
    let _ = float_reads.run_with_tokens(
        &device,
        &graph,
        &floats,
        (&tail, &mut token_reads, integer_output.clone()),
    )?;
    assert!(Arc::ptr_eq(
        &retained,
        token_reads.buffers[0]
            .as_ref()
            .ok_or_else(|| Error::invariant("integer pinned reuse"))?
    ));
    let other = CudaDevice::new(0)?;
    assert!(
        float_reads
            .run_with_tokens(
                &other,
                &graph,
                &floats,
                (&tail, &mut token_reads, integer_output.clone()),
            )
            .is_err()
    );
    token_reads.poisoned = true;
    assert!(
        float_reads
            .run_with_tokens(
                &device,
                &graph,
                &floats,
                (&tail, &mut token_reads, integer_output),
            )
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn split_readback_is_pending_until_stream_completion_and_rejects_reuse() -> Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread::yield_now;
    use std::time::Duration;

    let device = CudaDevice::new(0)?;
    let runtime = device.runtime();
    let input = runtime.upload(vec![1.0_f32, 2.0, 3.0, 4.0])?;
    let output = runtime.zeros::<f32>(4)?;
    let graph = device
        .tile()
        .capture(|scope| scope.copy(output.buffer(), input.buffer()))?;
    let sources = [Some(ReadbackSource::all(&output)), None];
    let mut reads = Readbacks::default();
    // Allocate before gating: pinned allocation is allowed to synchronize at startup.
    reads.prepare(&device, &sources)?;
    let released = Arc::new(AtomicBool::new(false));
    let timed_out = Arc::new(AtomicBool::new(false));
    let gate = Arc::clone(&released);
    let expired = Arc::clone(&timed_out);
    queue_test_gate(&device, move || {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !gate.load(Ordering::Acquire) {
            if Instant::now() >= deadline {
                expired.store(true, Ordering::Release);
                break;
            }
            yield_now();
        }
    })?;
    reads.submit(&device, &graph, None, &sources)?;
    assert!(
        !timed_out.load(Ordering::Acquire),
        "submit waited for GPU completion"
    );
    assert!(reads.poll()?.is_none());
    assert!(reads.submit(&device, &graph, None, &sources).is_err());
    assert!(reads.run(&device, &graph, &sources).is_err());
    released.store(true, Ordering::Release);
    // The submission must retain captured resources after the public graph is dropped.
    drop(graph);
    let deadline = Instant::now() + Duration::from_secs(5);
    let rows = loop {
        if let Some(rows) = reads.poll()? {
            break rows;
        }
        assert!(Instant::now() < deadline, "readback failed to complete");
        yield_now();
    };
    assert_eq!(rows, vec![vec![1.0, 2.0, 3.0, 4.0], Vec::new()]);
    assert!(reads.poll().is_err());
    assert!(!reads.poisoned);
    Ok(())
}

fn poll_pair(
    float_reads: &mut Readbacks,
    token_reads: &mut Readbacks<i32>,
) -> Result<(Rows<f32>, Rows<i32>)> {
    let mut foreign = Readbacks::<i32>::default();
    assert!(float_reads.poll_with_tokens(&mut foreign).is_err());
    assert!(float_reads.poll().is_err());
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(output) = float_reads.poll_with_tokens(token_reads)? {
            return Ok(output);
        }
        assert!(Instant::now() < deadline);
        yield_now();
    }
}
