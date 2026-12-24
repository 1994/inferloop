//! A prompt chunk that stores its recurrent state at a boundary inside it must store exactly
//! what a chunk ending at that boundary leaves behind.
use crate::aot::kernels;
use crate::aot::runtime::{Allocation, Device, bf16};
use crate::contract::buffer::FloatBuffer;
use crate::contract::kernels::{CONV_HISTORY, ChunkBuffers, ConvBuffers, GateBuffers, Kernels};
use crate::contract::plan::{ConvKernel, RecurrentShape};
use crate::contract::ple::DilatedConvPlan;
use crate::contract::recording::Recording;
use infer_core::Result;

const LANES: usize = 192;
const COUNT: usize = 131;
/// First row, inside a block, both sides of a block end, and the chunk's own end.
const BOUNDARIES: [usize; 6] = [1, 48, 64, 65, 112, COUNT];
const CHUNK: usize = 64;
const SHAPE: RecurrentShape = RecurrentShape {
    key_heads: 2,
    value_heads: 4,
    key_run: 2,
    dim: 128,
    lanes: LANES,
};

fn wave(len: usize, modulus: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let step = i32::try_from((i * 58) % (2 * modulus)).expect("small modulus");
            let centre = i32::try_from(modulus).expect("small modulus");
            f32::from(i16::try_from(step - centre).expect("small modulus")) * 0.5 * scale
        })
        .collect()
}

fn run(device: &Device, record: impl FnOnce(&Recording<'_>, &Kernels) -> Result<()>) -> Result<()> {
    // Loading a module during a capture is unsupported.
    let kernels = kernels(0);
    let graph = device.capture(|recording| record(recording, &kernels))?;
    device.submit(&graph)?;
    device.synchronize()
}

/// `[base, rows, state offset, boundary rows]`.
fn metadata(device: &Device, rows: usize, boundary: usize) -> Result<Allocation<i32>> {
    let fields = [0, rows, 0, boundary].map(|field| i32::try_from(field).expect("small chunk"));
    device.upload(fields.to_vec())
}

fn nonzero(values: &[f32]) -> bool {
    values.iter().any(|&value| value != 0.0)
}

struct Delta {
    qkv: Allocation<f32>,
    betas: Allocation<f32>,
    decays: Allocation<f32>,
    halves: [Allocation<bf16>; 5],
    cumulative: Allocation<f32>,
    output: Allocation<f32>,
}

impl Delta {
    fn new(device: &Device) -> Result<Self> {
        let RecurrentShape {
            key_heads,
            value_heads,
            dim,
            ..
        } = SHAPE;
        let gate = |modulus, scale| device.upload(wave(LANES * value_heads, modulus, scale));
        let (beta, alpha) = (gate(41, 0.03)?, gate(31, 0.04)?);
        let head = |scale| device.upload(wave(value_heads, 7, scale));
        let (decay, bias) = (head(0.1)?, head(0.05)?);
        let (betas, decays) = (
            device.zeros(LANES * value_heads)?,
            device.zeros(LANES * value_heads)?,
        );
        run(device, |recording, kernels| {
            kernels.recurrent.gates(
                recording,
                SHAPE,
                GateBuffers {
                    betas: betas.buffer(),
                    decays: decays.buffer(),
                    beta: beta.buffer(),
                    alpha: alpha.buffer(),
                    decay: decay.buffer(),
                    bias: bias.buffer(),
                },
            )
        })?;
        let (keys, values) = (key_heads * LANES, value_heads * LANES);
        Ok(Self {
            qkv: device.upload(wave(LANES * (2 * key_heads + value_heads) * dim, 97, 0.01))?,
            betas,
            decays,
            halves: [
                device.zeros(keys * dim)?,
                device.zeros(keys * dim)?,
                device.zeros(values * dim)?,
                device.zeros(values * dim)?,
                device.zeros(values * CHUNK)?,
            ],
            cumulative: device.zeros(values)?,
            output: device.zeros(values * dim)?,
        })
    }

    /// Run the first `rows` tokens over `state`.
    fn chunk(
        &self,
        device: &Device,
        state: FloatBuffer<'_>,
        boundary: Option<(usize, FloatBuffer<'_>)>,
        rows: usize,
    ) -> Result<()> {
        let metadata = metadata(device, rows, boundary.map_or(0, |(at, _)| at))?;
        let [queries, keys, u, w, p] = self.halves.each_ref().map(Allocation::bf16_buffer);
        run(device, |recording, kernels| {
            kernels.recurrent.chunk(
                recording,
                SHAPE,
                CHUNK,
                ChunkBuffers {
                    queries,
                    keys,
                    u,
                    w,
                    p,
                    cumulative: self.cumulative.buffer(),
                    qkv: self.qkv.buffer(),
                    betas: self.betas.buffer(),
                    decays: self.decays.buffer(),
                    state,
                    boundary: boundary.map(|(_, buffer)| buffer),
                    output: self.output.buffer(),
                    metadata: metadata.buffer(),
                },
            )
        })
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn delta_boundary_state_equals_a_chunk_that_ends_there() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let delta = Delta::new(&device)?;
    let elements = SHAPE.value_heads * SHAPE.dim * SHAPE.dim;
    let start = wave(elements, 53, 0.002);
    let whole = device.upload(start.clone())?;
    delta.chunk(&device, FloatBuffer::F32(whole.buffer()), None, COUNT)?;
    let (whole, output) = (device.read(&whole)?, device.read(&delta.output)?);
    for rows in BOUNDARIES {
        let (state, boundary) = (device.upload(start.clone())?, device.zeros(elements)?);
        let target = Some((rows, FloatBuffer::F32(boundary.buffer())));
        delta.chunk(&device, FloatBuffer::F32(state.buffer()), target, COUNT)?;
        assert_eq!(device.read(&state)?, whole, "final state, boundary {rows}");
        assert_eq!(device.read(&delta.output)?, output, "rows, boundary {rows}");
        let ended = device.upload(start.clone())?;
        delta.chunk(&device, FloatBuffer::F32(ended.buffer()), None, rows)?;
        let ended = device.read(&ended)?;
        assert!(nonzero(&ended));
        assert_eq!(device.read(&boundary)?, ended, "boundary {rows}");
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn delta_boundary_state_keeps_bf16_storage() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let delta = Delta::new(&device)?;
    let elements = SHAPE.value_heads * SHAPE.dim * SHAPE.dim;
    let start: Vec<bf16> = wave(elements, 53, 0.002)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let (state, boundary) = (
        device.upload(start.clone())?,
        device.zeros::<bf16>(elements)?,
    );
    let target = Some((112, FloatBuffer::Bf16(boundary.bf16_buffer())));
    delta.chunk(
        &device,
        FloatBuffer::Bf16(state.bf16_buffer()),
        target,
        COUNT,
    )?;
    let ended = device.upload(start)?;
    delta.chunk(&device, FloatBuffer::Bf16(ended.bf16_buffer()), None, 112)?;
    assert_eq!(device.read(&boundary)?, device.read(&ended)?);
    // No boundary in this chunk: the buffer keeps what it held.
    let kept = device.read(&boundary)?;
    let target = Some((0, FloatBuffer::Bf16(boundary.bf16_buffer())));
    delta.chunk(
        &device,
        FloatBuffer::Bf16(state.bf16_buffer()),
        target,
        COUNT,
    )?;
    assert_eq!(device.read(&boundary)?, kept);
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn convolution_boundary_equals_a_chunk_that_ends_there() -> Result<()> {
    const CHANNELS: usize = 200;
    let (device, _) = Device::open(0)?;
    let input = device.upload(wave(LANES * CHANNELS, 89, 0.02))?;
    let weight = device.upload(wave(CHANNELS * (CONV_HISTORY + 1), 11, 0.1))?;
    let output = device.zeros::<f32>(LANES * CHANNELS)?;
    let taps = |shift: usize| -> Result<Vec<Allocation<f32>>> {
        (0..CONV_HISTORY)
            .map(|tap| device.upload(wave(CHANNELS, 17 + tap + shift, 0.1)))
            .collect()
    };
    for rows in [1, 2, 3, 64, COUNT] {
        let (history, boundary, ended) = (taps(0)?, taps(30)?, taps(0)?);
        let (at, end) = (metadata(&device, COUNT, rows)?, metadata(&device, rows, 0)?);
        run(&device, |recording, kernels| {
            let rec = &kernels.recurrent;
            let history = [0, 1, 2].map(|tap| history[tap].buffer());
            rec.conv_boundary(
                recording,
                CHANNELS,
                [[0, 1, 2].map(|tap| boundary[tap].buffer()), history],
                FloatBuffer::F32(input.buffer()),
                at.buffer(),
            )?;
            for (history, metadata) in [
                (history, at.buffer()),
                ([0, 1, 2].map(|tap| ended[tap].buffer()), end.buffer()),
            ] {
                rec.conv(
                    recording,
                    ConvKernel::Prefill { lanes: LANES },
                    CHANNELS,
                    ConvBuffers {
                        output: output.buffer(),
                        history,
                        input: input.buffer(),
                        weight: weight.buffer(),
                        metadata,
                    },
                )?;
            }
            Ok(())
        })?;
        for (stored, ended) in boundary.iter().zip(&ended) {
            assert_eq!(device.read(stored)?, device.read(ended)?, "boundary {rows}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn dilated_convolution_boundary_equals_a_chunk_that_ends_there() -> Result<()> {
    const PLAN: DilatedConvPlan = DilatedConvPlan {
        channels: 96,
        kernel: 4,
        dilation: 2,
    };
    const HISTORY: usize = (PLAN.kernel - 1) * PLAN.dilation;
    let (device, _) = Device::open(0)?;
    let input = device.upload(wave(LANES * PLAN.channels, 89, 0.02))?;
    let weight = device.upload(wave(PLAN.channels * PLAN.kernel, 11, 0.1))?;
    let output = device.zeros::<f32>(LANES * PLAN.channels)?;
    let start = wave(PLAN.channels * HISTORY, 19, 0.1);
    for rows in [1, HISTORY - 1, HISTORY, 64, COUNT] {
        let (state, ended) = (device.upload(start.clone())?, device.upload(start.clone())?);
        let boundary = device.zeros::<f32>(start.len())?;
        let (at, end) = (metadata(&device, COUNT, rows)?, metadata(&device, rows, 0)?);
        run(&device, |recording, kernels| {
            let ple = &kernels.ple;
            let x = FloatBuffer::F32(input.buffer());
            ple.ple_dilated_conv_boundary(
                recording,
                [boundary.buffer(), state.buffer()],
                x,
                at.buffer(),
                PLAN,
            )?;
            for (state, metadata) in [(&state, at.buffer()), (&ended, end.buffer())] {
                ple.ple_dilated_conv_prefill(
                    recording,
                    FloatBuffer::F32(output.buffer()),
                    state.buffer(),
                    x,
                    weight.buffer(),
                    metadata,
                    PLAN,
                )?;
            }
            Ok(())
        })?;
        assert_eq!(
            device.read(&boundary)?,
            device.read(&ended)?,
            "boundary {rows}"
        );
    }
    Ok(())
}
