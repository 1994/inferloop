//! Exhaustive decode and complete append/attention output gates before paired timing.
use super::super::super::{
    Choice, Shape,
    capture::Captured,
    reference::{self, FIXTURES, Fixture},
};
use crate::device::ColdPath;
use crate::kernel_source::runtime::{Argument, Graph, LaunchSpec};
use crate::{
    device::{CudaDevice, device_error},
    resident::attention_oxide::Support,
};
use cuda_core::f8e4m3fn;
use cutile::bench::BenchOptions;
use cutile::bench::do_bench_paired;
use cutile::error::tensor_error;
use cutile::prelude::*;
use infer_core::{Error, Result};
use std::env::var;
use std::fs::read_to_string;
use std::sync::Arc;
use std::time::Duration;

fn conversion_gate(device: &CudaDevice, ptx: &str) -> Result<()> {
    let input = device.runtime().upload((u8::MIN..=u8::MAX).collect())?;
    let output = device.runtime().zeros::<f32>(256)?;
    let module = device.runtime().load_ptx(ptx)?;
    let function = Arc::new(module.function("fp8_conversion_all_codes")?);
    let graph = device.runtime().capture(|recording| {
        let input_buffer = input.buffer();
        let output_buffer = output.buffer();
        let owners = input_buffer
            .owner()
            .into_iter()
            .chain(output_buffer.owner())
            .cloned()
            .collect();
        LaunchSpec::grid_1d(
            Arc::clone(&function),
            1,
            256,
            vec![
                Argument::buffer(input_buffer),
                Argument::buffer(output_buffer),
            ],
        )
        .record(recording, owners)
    })?;
    device.runtime().submit(&graph)?;
    device.synchronize(ColdPath::for_test())?;
    let actual = device.runtime().read(&output)?;
    for (i, value) in actual.iter().enumerate() {
        let expected = reference::decode(f8e4m3fn(u8::try_from(i).map_err(device_error)?));
        assert_eq!(value.to_bits(), expected.to_bits(), "FP8 code {i}");
    }
    println!("FP8_ALL_CODES bits_identical=256 signed_zero=true reserved_codes_preserved=true");
    Ok(())
}
fn ptx() -> Result<String> {
    let path = var("INFER_TEST_ATTENTION_PTX").map_err(|e| Error::invalid(e.to_string()))?;
    read_to_string(path).map_err(|e| Error::invalid(e.to_string()))
}
#[test]
#[ignore = "cuda-bench: requires CUDA/safe-run; exhaustive codes and full bits/F64 before any timing"]
fn fp8_hardware_complete_bits_gate() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let ptx = ptx()?;
    conversion_gate(&device, &ptx)?;
    for lanes in [64, 256] {
        let shape = Shape {
            heads: 24,
            kv_heads: 4,
            dim: 256,
            lanes,
            window: 0,
        };
        for index in 0..FIXTURES {
            let fixture = Fixture::new(shape, index)?;
            let baseline = Captured::new(&device, &fixture, Choice::RustSimt)?;
            let candidate =
                Captured::candidate(&device, &fixture, Support::load_test_ptx(&device, &ptx)?)?;
            let bits = candidate.exact_match(&device, &baseline)?;
            let error = candidate.verify(&device, &fixture)?;
            println!(
                "{}",
                serde_json::json!({"kind":"fp8_hardware_bits","lanes":lanes,"fixture":index,"elements":bits,"bit_differences":0,"f64_error":error})
            );
        }
    }
    Ok(())
}
#[test]
#[ignore = "cuda-bench: requires CUDA/safe-run; complete pipeline cold/warm AB/BA with pre/post bits"]
fn fp8_hardware_complete_pipeline_cost() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let ptx = ptx()?;
    conversion_gate(&device, &ptx)?;
    for lanes in [64, 256] {
        let shape = Shape {
            heads: 24,
            kv_heads: 4,
            dim: 256,
            lanes,
            window: 0,
        };
        for index in [0, 1] {
            let fixture = Fixture::new(shape, index)?;
            let baseline = Captured::new(&device, &fixture, Choice::RustSimt)?;
            let support = Support::load_test_ptx(&device, &ptx)?;
            let candidate = baseline.graph_variant(&device, &fixture, &support)?;
            baseline.verify_variant(&device, &fixture, &candidate)?;
            for reverse in [false, true] {
                for cold in [true, false] {
                    let options = BenchOptions {
                        warmup: Duration::from_millis(50),
                        rep: Duration::from_millis(100),
                        min_reps: 10,
                        max_reps: 30,
                        clear_l2: cold,
                    };
                    let (left, right) = if reverse {
                        (&candidate, &baseline.graph)
                    } else {
                        (&baseline.graph, &candidate)
                    };
                    let run = |graph: &Graph| {
                        graph
                            .launch()
                            .sync_on(device.stream())
                            .map_err(|e| tensor_error(&e.to_string()))
                    };
                    let (a, b) =
                        do_bench_paired(device.stream(), &options, |_| run(left), |_| run(right))
                            .map_err(device_error)?;
                    let (a, b) = if reverse { (b, a) } else { (a, b) };
                    println!(
                        "{}",
                        serde_json::json!({"kind":"fp8_hardware_cost","lanes":lanes,
                        "fixture":index,"candidate_first":reverse,"clear_l2":cold,"same_addresses":true,
                        "baseline_ms":a.times_ms(),"candidate_ms":b.times_ms()})
                    );
                }
            }
            baseline.verify_variant(&device, &fixture, &candidate)?;
        }
    }
    Ok(())
}
