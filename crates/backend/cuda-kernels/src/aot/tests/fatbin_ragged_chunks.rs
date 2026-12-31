//! A ragged batch gives each prompt segment what its own prompt graph would, and each decode or
//! verification row what the kernel that walks rows does.
use crate::aot::kernels;
use crate::aot::runtime::{Allocation, Device, bf16};
use crate::contract::buffer::FloatBuffer;
use crate::contract::kernels::{
    ChunkBf16Buffers, ChunkBuffers, GateBf16Buffers, GateBuffers, RaggedChunkScratch,
    RaggedDeltaBf16Buffers, RaggedDeltaBuffers, Recurrent,
};
use crate::contract::plan::{RaggedDeltaPlan, RecurrentShape};
use crate::contract::recording::Recording;
use infer_core::Result;
use std::ops::Range;

const KEY_HEADS: usize = 2;
const VALUE_HEADS: usize = 4;
/// Neighbouring value heads share a key head.
const KEY_RUN: usize = 2;
const DIM: usize = 128;
const CHUNK: usize = 64;
const SLOTS: usize = 14;
const ROWS: usize = 512;
const MAX_SEGMENTS: usize = 14;
const META: usize = 4;
const PREFILL: i32 = 0;
const DECODE: i32 = 1;
const VERIFY: i32 = 2;
/// `(slot, rows, role, whether it runs as chunks)`, one after another: prompts of several chunk
/// remainders between rows that must stay on the serial kernel, and one prompt more than a batch
/// may chunk.
const SEGMENTS: [(usize, usize, i32, bool); MAX_SEGMENTS] = [
    (4, 1, DECODE, false),
    (0, 100, PREFILL, true),
    (5, 3, VERIFY, false),
    (2, 64, PREFILL, true),
    (6, 20, VERIFY, false),
    (1, 16, PREFILL, false),
    (3, 17, PREFILL, true),
    (13, 18, PREFILL, true),
    (12, 19, PREFILL, true),
    (11, 20, PREFILL, true),
    (10, 21, PREFILL, true),
    (9, 65, PREFILL, true),
    (8, 22, PREFILL, false),
    (7, 1, DECODE, false),
];

fn noise(elements: usize, salt: u32, scale: f32) -> Vec<bf16> {
    let mut state = 0x9E37_79B9_u32 ^ salt;
    (0..elements)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let unit = f32::from(u16::try_from(state >> 16).expect("16 bits")) / 65_536.0;
            bf16::from_f32((unit - 0.5) * scale)
        })
        .collect()
}

/// One array in the storage under test.
enum Values {
    F32(Allocation<f32>),
    Bf16(Allocation<bf16>),
}

impl Values {
    fn upload(device: &Device, values: &[bf16], wide: bool) -> Result<Self> {
        Ok(if wide {
            Self::F32(device.upload(values.iter().map(|value| value.to_f32()).collect())?)
        } else {
            Self::Bf16(device.upload(values.to_vec())?)
        })
    }

    fn state(&self) -> FloatBuffer<'_> {
        match self {
            Self::F32(values) => FloatBuffer::F32(values.buffer()),
            Self::Bf16(values) => FloatBuffer::Bf16(values.bf16_buffer()),
        }
    }

    fn read(&self, device: &Device) -> Result<Vec<f32>> {
        Ok(match self {
            Self::F32(values) => device.read(values)?,
            Self::Bf16(values) => {
                let values = device.read(values)?;
                values.into_iter().map(bf16::to_f32).collect()
            }
        })
    }
}

struct Batch {
    qkv: Vec<bf16>,
    beta: Vec<bf16>,
    alpha: Vec<bf16>,
    decay: Allocation<f32>,
    bias: Allocation<f32>,
    header: Allocation<i32>,
    row_meta: Allocation<i32>,
    segments: Allocation<i32>,
    state: Vec<bf16>,
    /// F32 activations and state rather than BF16.
    wide: bool,
}

impl Batch {
    fn new(device: &Device, wide: bool) -> Result<Self> {
        let int = |value: usize| i32::try_from(value).expect("small");
        let mut row_meta = [0, -1, -1, -1].repeat(ROWS);
        let mut batch_info = Vec::new();
        let mut row = 0;
        for (slot, rows, role, _) in SEGMENTS {
            batch_info.extend([int(row), int(rows), int(rows), int(slot)]);
            for position in 0..rows {
                let at = (row + position) * META;
                row_meta[at..at + META].copy_from_slice(&[1, int(slot), int(position), role]);
            }
            row += rows;
        }
        Ok(Self {
            qkv: noise(ROWS * (2 * KEY_HEADS + VALUE_HEADS) * DIM, 1, 2.0),
            beta: noise(ROWS * VALUE_HEADS, 2, 3.0),
            alpha: noise(ROWS * VALUE_HEADS, 3, 3.0),
            decay: device.upload(vec![-3.0, -2.0, -4.0, -1.5])?,
            bias: device.upload(vec![0.1, -0.2, 0.3, 0.0])?,
            header: device.upload(vec![0, int(MAX_SEGMENTS), 0, int(row)])?,
            row_meta: device.upload(row_meta)?,
            segments: device.upload(batch_info)?,
            state: noise(SLOTS * VALUE_HEADS * DIM * DIM, 4, 0.2),
            wide,
        })
    }

    /// Every row's output and every slot's state after the batch.
    fn run(
        &self,
        (device, recurrent): (&Device, &dyn Recurrent),
        chunked: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let plan = RaggedDeltaPlan {
            key_heads: KEY_HEADS,
            value_heads: VALUE_HEADS,
            key_run: KEY_RUN,
            dim: DIM,
            rows: ROWS,
            slots: SLOTS,
            max_segments: MAX_SEGMENTS,
        };
        let [halves, floats] = plan.chunk_scratch().expect("the batch may hold chunks");
        // Stale scratch must not reach the result.
        let halves = device.upload(vec![bf16::NAN; halves])?;
        let floats = device.upload(vec![f32::NAN; floats])?;
        let load = |values: &[bf16]| Values::upload(device, values, self.wide);
        let out = load(&vec![bf16::NAN; ROWS * VALUE_HEADS * DIM])?;
        let state = load(&self.state)?;
        let (qkv, beta, alpha) = (load(&self.qkv)?, load(&self.beta)?, load(&self.alpha)?);
        let chunks = chunked.then(|| RaggedChunkScratch {
            halves: halves.bf16_buffer(),
            floats: floats.buffer(),
        });
        run_graph(device, |recording| match (&out, &qkv, &beta, &alpha) {
            (Values::F32(out), Values::F32(qkv), Values::F32(beta), Values::F32(alpha)) => {
                let buffers = RaggedDeltaBuffers {
                    out: out.buffer(),
                    state: state.state(),
                    qkv: qkv.buffer(),
                    beta: beta.buffer(),
                    alpha: alpha.buffer(),
                    decay: self.decay.buffer(),
                    bias: self.bias.buffer(),
                    header: self.header.buffer(),
                    row_meta: self.row_meta.buffer(),
                    batch_info: self.segments.buffer(),
                    chunks,
                };
                recurrent.delta_ragged(recording, &plan, &buffers)
            }
            (Values::Bf16(out), Values::Bf16(qkv), Values::Bf16(beta), Values::Bf16(alpha)) => {
                let buffers = RaggedDeltaBf16Buffers {
                    out: out.bf16_buffer(),
                    state: state.state(),
                    qkv: qkv.bf16_buffer(),
                    beta: beta.bf16_buffer(),
                    alpha: alpha.bf16_buffer(),
                    decay: self.decay.buffer(),
                    bias: self.bias.buffer(),
                    header: self.header.buffer(),
                    row_meta: self.row_meta.buffer(),
                    batch_info: self.segments.buffer(),
                    chunks,
                };
                recurrent.delta_ragged_bf16(recording, &plan, &buffers)
            }
            _ => unreachable!("one storage per batch"),
        })?;
        Ok((out.read(device)?, state.read(device)?))
    }

    /// The output and state of the `count` rows from `first` on `slot`, as a prompt graph.
    fn prompt(
        &self,
        (device, recurrent): (&Device, &dyn Recurrent),
        (slot, first, count): (usize, usize, usize),
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let lanes = count.next_multiple_of(CHUNK);
        let rows = |values: &[bf16], width: usize| {
            let mut rows = values[first * width..(first + count) * width].to_vec();
            rows.resize(lanes * width, bf16::ZERO);
            Values::upload(device, &rows, self.wide)
        };
        let qkv = rows(&self.qkv, (2 * KEY_HEADS + VALUE_HEADS) * DIM)?;
        let [beta, alpha] = [
            rows(&self.beta, VALUE_HEADS)?,
            rows(&self.alpha, VALUE_HEADS)?,
        ];
        let state = Values::upload(device, &self.state[slot_state(slot)], self.wide)?;
        let halves = |elements: usize| device.upload(vec![bf16::ZERO; elements]);
        let floats = |elements: usize| device.upload(vec![0.0_f32; elements]);
        let [queries, keys] = [KEY_HEADS; 2].map(|heads| halves(heads * lanes * DIM));
        let [u, w] = [VALUE_HEADS; 2].map(|heads| halves(heads * lanes * DIM));
        let (queries, keys, u, w) = (queries?, keys?, u?, w?);
        let p = halves(VALUE_HEADS * lanes * CHUNK)?;
        let (betas, decays) = (floats(lanes * VALUE_HEADS)?, floats(lanes * VALUE_HEADS)?);
        let cumulative = floats(lanes * VALUE_HEADS)?;
        let output = floats(VALUE_HEADS * lanes * DIM)?;
        let out = Values::upload(
            device,
            &vec![bf16::ZERO; VALUE_HEADS * lanes * DIM],
            self.wide,
        )?;
        let metadata = device.upload(vec![0, i32::try_from(count).expect("small"), 0, 0])?;
        let shape = RecurrentShape {
            key_heads: KEY_HEADS,
            value_heads: VALUE_HEADS,
            key_run: KEY_RUN,
            dim: DIM,
            lanes,
        };
        run_graph(device, |recording| match (&out, &qkv, &beta, &alpha) {
            (Values::F32(out), Values::F32(qkv), Values::F32(beta), Values::F32(alpha)) => {
                let gates = GateBuffers {
                    betas: betas.buffer(),
                    decays: decays.buffer(),
                    beta: beta.buffer(),
                    alpha: alpha.buffer(),
                    decay: self.decay.buffer(),
                    bias: self.bias.buffer(),
                };
                recurrent.gates(recording, shape, gates)?;
                let chunk = ChunkBuffers {
                    queries: queries.bf16_buffer(),
                    keys: keys.bf16_buffer(),
                    u: u.bf16_buffer(),
                    w: w.bf16_buffer(),
                    p: p.bf16_buffer(),
                    cumulative: cumulative.buffer(),
                    qkv: qkv.buffer(),
                    betas: betas.buffer(),
                    decays: decays.buffer(),
                    state: state.state(),
                    boundary: None,
                    output: output.buffer(),
                    metadata: metadata.buffer(),
                };
                recurrent.chunk(recording, shape, CHUNK, chunk)?;
                recurrent.transpose(recording, shape, out.buffer(), output.buffer())
            }
            (Values::Bf16(out), Values::Bf16(qkv), Values::Bf16(beta), Values::Bf16(alpha)) => {
                let gates = GateBf16Buffers {
                    betas: betas.buffer(),
                    decays: decays.buffer(),
                    beta: beta.bf16_buffer(),
                    alpha: alpha.bf16_buffer(),
                    decay: self.decay.buffer(),
                    bias: self.bias.buffer(),
                };
                recurrent.gates_bf16(recording, shape, gates)?;
                let chunk = ChunkBf16Buffers {
                    queries: queries.bf16_buffer(),
                    keys: keys.bf16_buffer(),
                    u: u.bf16_buffer(),
                    w: w.bf16_buffer(),
                    p: p.bf16_buffer(),
                    cumulative: cumulative.buffer(),
                    qkv: qkv.bf16_buffer(),
                    betas: betas.buffer(),
                    decays: decays.buffer(),
                    state: state.state(),
                    boundary: None,
                    output: output.buffer(),
                    metadata: metadata.buffer(),
                };
                recurrent.chunk_bf16(recording, shape, CHUNK, chunk)?;
                recurrent.transpose_bf16(recording, shape, out.bf16_buffer(), output.buffer())
            }
            _ => unreachable!("one storage per batch"),
        })?;
        let mut out = out.read(device)?;
        out.truncate(count * VALUE_HEADS * DIM);
        Ok((out, state.read(device)?))
    }
}

fn run_graph(device: &Device, record: impl FnOnce(&Recording<'_>) -> Result<()>) -> Result<()> {
    let graph = device.capture(record)?;
    device.submit(&graph)?;
    device.synchronize()
}

fn slot_state(slot: usize) -> Range<usize> {
    let elements = VALUE_HEADS * DIM * DIM;
    slot * elements..(slot + 1) * elements
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn check_segments(wide: bool) -> Result<()> {
    let (device, _) = Device::open(0)?;
    let kernels = kernels(0);
    let on = (&device, &*kernels.recurrent);
    let batch = Batch::new(&device, wide)?;
    let (out, state) = batch.run(on, true)?;
    let (serial_out, serial_state) = batch.run(on, false)?;
    let width = VALUE_HEADS * DIM;
    let mut first = 0;
    for (slot, count, _, chunked) in SEGMENTS {
        let rows = first * width..(first + count) * width;
        let (want_out, want_state) = if chunked {
            batch.prompt(on, (slot, first, count))?
        } else {
            (
                serial_out[rows.clone()].to_vec(),
                serial_state[slot_state(slot)].to_vec(),
            )
        };
        assert!(want_out.iter().all(|value| value.is_finite()));
        assert_eq!(bits(&out[rows]), bits(&want_out), "output of slot {slot}");
        assert_eq!(
            bits(&state[slot_state(slot)]),
            bits(&want_state),
            "state of slot {slot}"
        );
        first += count;
    }
    assert!(out[first * width..].iter().all(|value| *value == 0.0));
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn bf16_segments_match_their_own_graphs_bit_for_bit() -> Result<()> {
    check_segments(false)
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn f32_segments_match_their_own_graphs_bit_for_bit() -> Result<()> {
    check_segments(true)
}
