use super::super::metadata::update;
use super::super::metadata::update_rotary;
use crate::buffers::buffer;
use crate::device::{CudaDevice, device_error};
use infer_core::Result;
use std::time::Instant;

#[test]
#[ignore = "cuda-device: requires an NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn metadata_ordering_and_overhead() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let runtime = device.runtime();
    let input = runtime.zeros::<i32>(4)?;
    let output = runtime.zeros::<i32>(4)?;
    let graph = device
        .tile()
        .capture(|scope| scope.copy(output.buffer(), input.buffer()))?;
    // Alternating fields check stale updates, negative inactive lanes and MTP flags.
    for values in [
        [0, 248_319, -1, 0],
        [32_767, 0, 3, 1],
        [61, 18, 61, 0],
        [i32::MIN, i32::MAX, 0x7fa0_0001, -1],
    ] {
        update(&graph, buffer(&input).map_err(device_error)?, values)?;
        runtime.sync(graph.launch())?;
        let actual = runtime.read(&output)?;
        assert_eq!(actual, values);
    }
    let mut legacy = Vec::new();
    let mut asynchronous = Vec::new();
    for round in 0..6 {
        // Alternate order to limit clock/thermal ordering bias.
        for offset in 0..2 {
            let old = (round + offset) % 2 == 0;
            let start = Instant::now();
            for token in 0..200 {
                let values = [token, token + 1, token, token % 2];
                if old {
                    let uploaded = runtime.upload(values.to_vec())?;
                    runtime
                        .enqueue(|transfers| transfers.copy(input.buffer(), uploaded.buffer()))?;
                } else {
                    update(&graph, buffer(&input).map_err(device_error)?, values)?;
                }
                runtime.sync(graph.launch())?;
            }
            let elapsed = start.elapsed().as_secs_f64() * 1e6 / 200.0;
            if old {
                legacy.push(elapsed);
            } else {
                asynchronous.push(elapsed);
            }
            let actual = runtime.read(&output)?;
            assert_eq!(actual, [199, 200, 199, 1]);
        }
    }
    println!(
        "{}",
        serde_json::json!({
            "device": device.name()?, "iterations_per_round": 200,
            "legacy_wall_us": legacy, "async_scalar_wall_us": asynchronous,
            "scope": "metadata update plus empty copy graph and final sync; not model throughput"
        })
    );
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires an NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn rotary_metadata_preserves_independent_axes() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let runtime = device.runtime();
    let input = runtime.zeros::<i32>(8)?;
    let output = runtime.zeros::<i32>(8)?;
    let graph = device
        .tile()
        .capture(|scope| scope.copy(output.buffer(), input.buffer()))?;
    for (control, coordinates) in [
        ([4, 17, 81, 1], [4, 9, 14]),
        ([29, 151_645, 95, 0], [29, 29, 29]),
    ] {
        update_rotary(
            &graph,
            buffer(&input).map_err(device_error)?,
            control,
            coordinates,
        )?;
        runtime.sync(graph.launch())?;
        let actual = runtime.read(&output)?;
        assert_eq!(&actual[..4], &control);
        assert_eq!(actual[4], control[0]);
        assert_eq!(actual[5], i32::try_from(coordinates[1]).unwrap());
        assert_eq!(actual[6], i32::try_from(coordinates[2]).unwrap());
    }
    Ok(())
}
