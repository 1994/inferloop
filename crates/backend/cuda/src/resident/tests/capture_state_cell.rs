//! Recurrent step cells, through the kernel contract, against the shared cases.
pub use infer_cuda_acceptance::recurrent as acceptance;

use crate::buffers::buffer;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{Allocation, DType, Element, Graph, bf16};

use acceptance::{Conv, Delta};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    Buffer, ConvBuffers, ConvKernel, DeltaBuffers, DeltaStepPlan, FloatBuffer,
};
use std::time::Instant;

/// Replays timed per case after the checked one.
const TIMED_REPLAYS: u32 = 200;

fn replay(device: &CudaDevice, graph: &Graph) -> Result<()> {
    device.runtime().sync(graph.launch())
}

fn time(device: &CudaDevice, graph: &Graph, label: &str) -> Result<()> {
    let start = Instant::now();
    for _ in 0..TIMED_REPLAYS {
        replay(device, graph)?;
    }
    eprintln!(
        "RECURRENT_CELL {label} {:.2} us/replay",
        start.elapsed().as_secs_f64() * 1e6 / f64::from(TIMED_REPLAYS)
    );
    Ok(())
}

fn check_conv(device: &CudaDevice, case: Conv) -> Result<()> {
    let runtime = device.runtime();
    let channels = case.channels;
    let input = runtime.upload(case.input())?;
    let [h0, h1, h2] = case.history().map(|rows| runtime.upload(rows));
    let (h0, h1, h2) = (h0?, h1?, h2?);
    let weight = runtime.upload(case.weight())?;
    let metadata = runtime.upload(case.metadata())?;
    let output = runtime.upload(vec![f32::NAN; channels])?;
    let kernels = device.kernels();
    let graph = device.tile().capture(|scope| {
        kernels
            .recurrent
            .conv(
                scope,
                ConvKernel::Step,
                channels,
                ConvBuffers {
                    output: buffer(&output)?,
                    history: [buffer(&h0)?, buffer(&h1)?, buffer(&h2)?],
                    input: buffer(&input)?,
                    weight: buffer(&weight)?,
                    metadata: buffer(&metadata)?,
                },
            )
            .map_err(device_error)
    })?;
    replay(device, &graph)?;
    let [h0, h1, h2] = [h0, h1, h2].map(|rows| runtime.read(&rows));
    case.check(
        &runtime.read(&output)?,
        [h0?.as_slice(), h1?.as_slice(), h2?.as_slice()],
    )
    .map_err(Error::invariant)?;
    time(device, &graph, &format!("{case:?}"))
}

/// Advance `state` by one step of `case` and hand the output to `inspect`, then time replays
/// under `label` when given.
fn run_delta<T, R>(
    device: &CudaDevice,
    (case, state): (Delta, &Allocation<T>),
    inspect: impl FnOnce(Vec<f32>) -> Result<R>,
    label: Option<&str>,
) -> Result<R>
where
    T: DType + Element,
    for<'a> Buffer<'a, T::Marker>: Into<FloatBuffer<'a>>,
{
    let runtime = device.runtime();
    let (heads, dim) = (case.value_heads, case.dim);
    let qkv = runtime.upload(case.qkv())?;
    let [beta, alpha, decay, bias] = case.gates().map(|gate| runtime.upload(gate));
    let (beta, alpha, decay, bias) = (beta?, alpha?, decay?, bias?);
    let metadata = runtime.upload(case.metadata())?;
    let output = runtime.upload(vec![f32::NAN; heads * dim])?;
    let plan = DeltaStepPlan {
        key_heads: case.key_heads,
        value_heads: heads,
        key_run: case.key_run,
        dim,
        block: dim,
        lanes: None,
    };
    let kernels = device.kernels();
    let graph = device.tile().capture(|scope| {
        kernels
            .recurrent
            .delta_step(
                scope,
                &plan,
                DeltaBuffers {
                    state: buffer(state)?.into(),
                    output: buffer(&output)?,
                    qkv: buffer(&qkv)?,
                    beta: buffer(&beta)?,
                    alpha: buffer(&alpha)?,
                    decay: buffer(&decay)?,
                    bias: buffer(&bias)?,
                    metadata: buffer(&metadata)?,
                },
            )
            .map_err(device_error)
    })?;
    replay(device, &graph)?;
    let inspected = inspect(runtime.read(&output)?)?;
    if let Some(label) = label {
        time(device, &graph, label)?;
    }
    Ok(inspected)
}

fn check_delta(device: &CudaDevice, case: Delta) -> Result<()> {
    let runtime = device.runtime();
    let state = runtime.upload(case.state())?;
    let check = |output: Vec<f32>| {
        case.check(&output, &runtime.read(&state)?)
            .map_err(Error::invariant)
    };
    run_delta(device, (case, &state), check, Some(&format!("{case:?}")))
}

/// A BF16 state starts from the case's values, which are exact in BF16, so the step's output
/// meets the F32 tolerance and the stored state is off the reference by at most one more rounding.
/// Neither compares bit for bit with the F32 state: the compiler may order the F32 reductions
/// differently once the state's loads change type.
fn check_bf16_delta(device: &CudaDevice, case: Delta) -> Result<()> {
    let runtime = device.runtime();
    let initial = case.state();
    let narrow: Vec<bf16> = initial.iter().copied().map(bf16::from_f32).collect();
    if narrow
        .iter()
        .zip(&initial)
        .any(|(n, w)| n.to_f32().to_bits() != w.to_bits())
    {
        return Err(Error::invariant("the case's state is not exact in BF16"));
    }
    let state = runtime.upload(narrow)?;
    let (expected, next) = case.expected();
    let check = |output: Vec<f32>| {
        let stored: Vec<f32> = runtime
            .read(&state)?
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        acceptance::compare(&format!("{case:?} BF16 output"), &output, &expected)
            .and_then(|()| {
                acceptance::compare_bf16(&format!("{case:?} BF16 state"), &stored, &next)
            })
            .map_err(Error::invariant)
    };
    run_delta(
        device,
        (case, &state),
        check,
        Some(&format!("{case:?} BF16")),
    )
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn tile_sources_pass_the_shared_cases() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for active in [true, false] {
        check_conv(
            &device,
            Conv {
                channels: 1024,
                active,
            },
        )?;
        // Grouped heads (HF order) and tiled heads (llama.cpp order) read different key heads.
        for key_run in [2, 1] {
            let delta = Delta {
                key_heads: 2,
                value_heads: 4,
                key_run,
                dim: 128,
                active,
            };
            check_delta(&device, delta)?;
            check_bf16_delta(&device, delta)?;
        }
    }
    Ok(())
}
