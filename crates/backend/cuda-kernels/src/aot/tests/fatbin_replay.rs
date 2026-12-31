//! `ReplaySSM` GDN verification and settle against a scalar recurrence across many rounds:
//! padded and idle slots, seed-only through full acceptance, repeated folds and ring wrap.
use crate::aot::kernels;
use crate::aot::ops::pack_parameters;
use crate::aot::runtime::{Allocation, Device, bf16};
use crate::contract::buffer::FloatBuffer;
use crate::contract::kernels::{
    PoolDeltaBf16Buffers, PoolDeltaBuffers, REPLAY_CURSOR_FIELDS, ReplayBuffers,
};
use crate::contract::plan::PoolDeltaPlan;
use crate::contract::recording::Recording;
use infer_core::Result;

const DIM: usize = 128;
const KH: usize = 2;
const VH: usize = 4;
const KR: usize = VH / KH;
const SLOTS: usize = 3;
/// Verification widths covered: the three-lane MTP width and a wide one.
const WIDTHS: [usize; 2] = [3, 4];
/// Committed rounds a ring holds before folding, as the backend's replay window.
const COMMITTED_ROUNDS: usize = 2;
const FIELDS: usize = 4;
const ROUNDS: usize = 9;
const QKV: usize = (2 * KH + VH) * DIM;
const TOL_F32: f32 = 1e-4;
const TOL_BF16: f32 = 3e-2;

/// Lanes per round and the ring geometry they imply.
#[derive(Clone, Copy)]
struct Window {
    lanes: usize,
    committed: usize,
    capacity: usize,
}

impl Window {
    const fn new(lanes: usize) -> Self {
        let committed = COMMITTED_ROUNDS * lanes;
        Self {
            lanes,
            committed,
            capacity: committed + lanes,
        }
    }
}

/// Active lanes and committed lanes of each slot per round: slot 1 pads its tail, slot 2
/// idles every third round, and commits range from the seed alone to the whole round.
fn schedule(window: Window, round: usize, slot: usize) -> (usize, usize) {
    let active = match slot {
        1 => (2 + round % 3).min(window.lanes),
        2 if round % 3 == 2 => 0,
        _ => window.lanes,
    };
    let committed = if active == 0 {
        0
    } else {
        1 + (round * 7 + slot * 3) % active
    };
    (active, committed)
}

fn pseudo(count: usize, salt: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let bucket = u16::try_from((i * salt + 11) % 97).expect("bucket");
            (f32::from(bucket) / 97.0 - 0.5) * scale
        })
        .collect()
}

fn scalar_token(
    state: &mut [f32],
    head: usize,
    (beta_raw, alpha_raw, rate, bias): (f32, f32, f32, f32),
    (q, k, v): (&[f32], &[f32], &[f32]),
) -> Vec<f32> {
    let norm = |x: &[f32]| 1.0 / (x.iter().map(|&e| e * e).sum::<f32>() + 1e-6).sqrt();
    let q_scale = norm(q) / f32::from(u16::try_from(DIM).expect("dim")).sqrt();
    let k_scale = norm(k);
    let bt = 1.0 / (1.0 + (-beta_raw).exp());
    let at = alpha_raw + bias;
    let soft = if at > 20.0 { at } else { at.exp().ln_1p() };
    let decay = (-(rate.exp() * soft)).exp();
    let base = head * DIM * DIM;
    let mut out = vec![0.0; DIM];
    for (column, value) in out.iter_mut().enumerate() {
        let mut pred = 0.0f32;
        for d in 0..DIM {
            let cell = &mut state[base + d * DIM + column];
            *cell *= decay;
            pred = cell.mul_add(k[d] * k_scale, pred);
        }
        let diff = (v[column] - pred) * bt;
        let mut readout = 0.0f32;
        for d in 0..DIM {
            let cell = &mut state[base + d * DIM + column];
            *cell = (k[d] * k_scale).mul_add(diff, *cell);
            readout = cell.mul_add(q[d] * q_scale, readout);
        }
        *value = readout;
    }
    out
}

/// Scalar outputs of one slot's lanes, advancing `state` through all of them.
fn scalar_lanes(
    state: &mut [f32],
    (window, slot): (Window, usize),
    active: usize,
    (qkv, beta, alpha, parameters): (&[f32], &[f32], &[f32], &[f32]),
) -> Vec<f32> {
    let mut out = vec![0.0; window.lanes * VH * DIM];
    for lane in 0..active {
        let row = slot * window.lanes + lane;
        let base = row * QKV;
        for head in 0..VH {
            let key = head / KR;
            let lane_out = scalar_token(
                state,
                head,
                (
                    beta[row * VH + head],
                    alpha[row * VH + head],
                    parameters[head],
                    parameters[VH + head],
                ),
                (
                    &qkv[base + key * DIM..base + (key + 1) * DIM],
                    &qkv[base + (KH + key) * DIM..base + (KH + key + 1) * DIM],
                    &qkv[base + (2 * KH + head) * DIM..base + (2 * KH + head + 1) * DIM],
                ),
            );
            let offset = (lane * VH + head) * DIM;
            out[offset..offset + DIM].copy_from_slice(&lane_out);
        }
    }
    out
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            got.is_finite() && (got - want).abs() <= tol * want.abs().max(1.0),
            "{label}[{index}]: got {got}, expected {want}"
        );
    }
}

fn run(device: &Device, record: impl FnOnce(&Recording<'_>) -> Result<bool>) {
    // The first use loads the modules, which synchronizes and so cannot happen while capturing.
    let _loaded = kernels(0);
    let mut recorded = false;
    let graph = device
        .capture(|scope| {
            recorded = record(scope)?;
            Ok(())
        })
        .expect("capture");
    assert!(recorded, "replay kernel unavailable");
    device.submit(&graph).expect("submit");
    device.synchronize().expect("synchronize");
}

/// Host twin of the backend's cursor policy: fold when the round would overflow the window.
#[derive(Clone, Copy, Default)]
struct Cursor {
    start: usize,
    held: usize,
}

fn upload_cursors(
    cursors: &mut [Cursor],
    capacity: usize,
    fold: impl Fn(&Cursor) -> bool,
) -> Vec<i32> {
    let mut upload = Vec::with_capacity(SLOTS * REPLAY_CURSOR_FIELDS);
    for cursor in cursors {
        let folds = fold(cursor);
        upload.extend([
            i32::try_from(cursor.start).expect("start"),
            i32::try_from(cursor.held).expect("held"),
            i32::from(folds),
        ]);
        if folds {
            cursor.start = (cursor.start + cursor.held) % capacity;
            cursor.held = 0;
        }
    }
    upload
}

struct Rings {
    u: Allocation<f32>,
    k: Allocation<f32>,
    g: Allocation<f32>,
    capacity: usize,
}

impl Rings {
    fn new(device: &Device, capacity: usize) -> Self {
        Self {
            u: device.zeros(SLOTS * capacity * VH * DIM).expect("u ring"),
            k: device.zeros(SLOTS * capacity * KH * DIM).expect("k ring"),
            g: device.zeros(SLOTS * capacity * VH).expect("g ring"),
            capacity,
        }
    }

    fn buffers<'a>(&'a self, cursors: &'a Allocation<i32>) -> ReplayBuffers<'a> {
        ReplayBuffers {
            u: self.u.buffer(),
            k: self.k.buffer(),
            g: self.g.buffer(),
            cursors: cursors.buffer(),
            capacity: self.capacity,
        }
    }
}

/// Device operands of one replay run and the scalar timeline they must follow.
struct Fixture {
    window: Window,
    bf16_state: bool,
    host_parameters: Vec<f32>,
    parameters: Allocation<f32>,
    state_f32: Allocation<f32>,
    state_bf16: Allocation<bf16>,
    rings: Rings,
    output: Allocation<f32>,
    reference: Vec<f32>,
    cursors: [Cursor; SLOTS],
    plan: PoolDeltaPlan,
}

impl Fixture {
    fn new(device: &Device, window: Window, bf16_state: bool) -> Self {
        let host_parameters = [pseudo(VH, 5, 0.6), pseudo(VH, 3, 0.4)].concat();
        let rate = device.upload(host_parameters[..VH].to_vec()).expect("rate");
        let bias = device.upload(host_parameters[VH..].to_vec()).expect("bias");
        let parameters = device.zeros::<f32>(2 * VH).expect("parameters");
        pack_parameters(device, parameters.buffer(), rate.buffer(), bias.buffer()).expect("pack");
        device.synchronize().expect("pack sync");
        let initial = pseudo(SLOTS * VH * DIM * DIM, 13, 0.2);
        let rounded: Vec<bf16> = initial.iter().copied().map(bf16::from_f32).collect();
        let reference = if bf16_state {
            rounded.iter().copied().map(bf16::to_f32).collect()
        } else {
            initial.clone()
        };
        Self {
            window,
            bf16_state,
            host_parameters,
            parameters,
            state_f32: device.upload(initial).expect("state"),
            state_bf16: device.upload(rounded).expect("state bf16"),
            rings: Rings::new(device, window.capacity),
            output: device
                .zeros(SLOTS * window.lanes * VH * DIM)
                .expect("output"),
            reference,
            cursors: [Cursor::default(); SLOTS],
            plan: PoolDeltaPlan {
                key_heads: KH,
                value_heads: VH,
                key_run: KR,
                dim: DIM,
                block: DIM,
                slots: SLOTS,
                lanes: window.lanes,
                fields: FIELDS,
                fused: false,
            },
        }
    }

    fn state(&self) -> FloatBuffer<'_> {
        if self.bf16_state {
            FloatBuffer::Bf16(self.state_bf16.bf16_buffer())
        } else {
            FloatBuffer::F32(self.state_f32.buffer())
        }
    }

    fn tolerance(&self) -> (f32, &'static str) {
        if self.bf16_state {
            (TOL_BF16, "bf16")
        } else {
            (TOL_F32, "f32")
        }
    }

    fn verify_round(&mut self, device: &Device, round: usize) {
        let window = self.window;
        let qkv = pseudo(SLOTS * window.lanes * QKV, 17 + round, 1.0);
        let beta = pseudo(SLOTS * window.lanes * VH, 7 + round, 3.0);
        let alpha = pseudo(SLOTS * window.lanes * VH, 11 + round, 2.0);
        let metadata: Vec<i32> = (0..SLOTS * window.lanes)
            .flat_map(|row| {
                let active = schedule(window, round, row / window.lanes).0 > row % window.lanes;
                let position = if active {
                    i32::try_from(row).expect("row")
                } else {
                    -1
                };
                [position, 0, position, 0]
            })
            .collect();
        let upload = upload_cursors(&mut self.cursors, window.capacity, |cursor| {
            cursor.held + window.lanes > window.committed
        });
        let cursors = device.upload(upload).expect("cursor upload");
        let inputs = (
            device.upload(qkv.clone()).expect("qkv"),
            device.upload(beta.clone()).expect("beta"),
            device.upload(alpha.clone()).expect("alpha"),
            device.upload(metadata).expect("metadata"),
        );
        run(device, |scope| {
            kernels(0).recurrent_pool.delta_verify_pool_replay(
                scope,
                &self.plan,
                self.output.buffer(),
                PoolDeltaBuffers {
                    state: self.state(),
                    qkv: inputs.0.buffer(),
                    beta: inputs.1.buffer(),
                    alpha: inputs.2.buffer(),
                    parameters: self.parameters.buffer(),
                    metadata: inputs.3.buffer(),
                },
                self.rings.buffers(&cursors),
            )
        });
        let got = device.read(&self.output).expect("read output");
        let (tol, label) = self.tolerance();
        let host = (&qkv[..], &beta[..], &alpha[..], &self.host_parameters[..]);
        let slot_state = VH * DIM * DIM;
        for (slot, cursor) in self.cursors.iter_mut().enumerate() {
            let (active, committed) = schedule(window, round, slot);
            let span = slot * slot_state..(slot + 1) * slot_state;
            let mut scratch = self.reference[span.clone()].to_vec();
            let expected = scalar_lanes(&mut scratch, (window, slot), active, host);
            let lanes = slot * window.lanes * VH * DIM..(slot + 1) * window.lanes * VH * DIM;
            let what = format!("{label} lanes {} round {round} slot {slot}", window.lanes);
            assert_close(&got[lanes], &expected, tol, &what);
            if committed > 0 {
                let mut advanced = self.reference[span.clone()].to_vec();
                scalar_lanes(&mut advanced, (window, slot), committed, host);
                self.reference[span].copy_from_slice(&advanced);
                cursor.held += committed;
            }
        }
    }

    fn verify_round_bf16_act(&mut self, device: &Device, round: usize) {
        let window = self.window;
        let qkv_f = pseudo(SLOTS * window.lanes * QKV, 17 + round, 1.0);
        let beta_f = pseudo(SLOTS * window.lanes * VH, 7 + round, 3.0);
        let alpha_f = pseudo(SLOTS * window.lanes * VH, 11 + round, 2.0);
        let qkv_b: Vec<bf16> = qkv_f.into_iter().map(bf16::from_f32).collect();
        let beta_b: Vec<bf16> = beta_f.into_iter().map(bf16::from_f32).collect();
        let alpha_b: Vec<bf16> = alpha_f.into_iter().map(bf16::from_f32).collect();
        let qkv: Vec<f32> = qkv_b.iter().map(|v| v.to_f32()).collect();
        let beta: Vec<f32> = beta_b.iter().map(|v| v.to_f32()).collect();
        let alpha: Vec<f32> = alpha_b.iter().map(|v| v.to_f32()).collect();
        let metadata: Vec<i32> = (0..SLOTS * window.lanes)
            .flat_map(|row| {
                let active = schedule(window, round, row / window.lanes).0 > row % window.lanes;
                let position = if active {
                    i32::try_from(row).expect("row")
                } else {
                    -1
                };
                [position, 0, position, 0]
            })
            .collect();
        let upload = upload_cursors(&mut self.cursors, window.capacity, |cursor| {
            cursor.held + window.lanes > window.committed
        });
        let cursors = device.upload(upload).expect("cursor upload");
        let output_bf16 = device
            .zeros::<bf16>(SLOTS * window.lanes * VH * DIM)
            .expect("out_bf16");
        let inputs = (
            device.upload(qkv_b).expect("qkv"),
            device.upload(beta_b).expect("beta"),
            device.upload(alpha_b).expect("alpha"),
            device.upload(metadata).expect("metadata"),
        );
        run(device, |scope| {
            kernels(0).recurrent_pool.delta_verify_pool_replay_bf16(
                scope,
                &self.plan,
                output_bf16.bf16_buffer(),
                PoolDeltaBf16Buffers {
                    state: self.state(),
                    qkv: inputs.0.bf16_buffer(),
                    beta: inputs.1.bf16_buffer(),
                    alpha: inputs.2.bf16_buffer(),
                    parameters: self.parameters.buffer(),
                    metadata: inputs.3.buffer(),
                },
                self.rings.buffers(&cursors),
            )
        });
        let got: Vec<f32> = device
            .read(&output_bf16)
            .expect("read bf16 output")
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let (_, label) = self.tolerance();
        let host = (&qkv[..], &beta[..], &alpha[..], &self.host_parameters[..]);
        let slot_state = VH * DIM * DIM;
        for (slot, cursor) in self.cursors.iter_mut().enumerate() {
            let (active, committed) = schedule(window, round, slot);
            let span = slot * slot_state..(slot + 1) * slot_state;
            let mut scratch = self.reference[span.clone()].to_vec();
            let expected = scalar_lanes(&mut scratch, (window, slot), active, host);
            let lanes = slot * window.lanes * VH * DIM..(slot + 1) * window.lanes * VH * DIM;
            let what = format!(
                "{label}_act_bf16 lanes {} round {round} slot {slot}",
                window.lanes
            );
            assert_close(&got[lanes], &expected, 2.5e-2, &what);
            if committed > 0 {
                let mut advanced = self.reference[span.clone()].to_vec();
                scalar_lanes(&mut advanced, (window, slot), committed, host);
                self.reference[span].copy_from_slice(&advanced);
                cursor.held += committed;
            }
        }
    }

    fn settle(&mut self, device: &Device) {
        let upload = upload_cursors(&mut self.cursors, self.window.capacity, |cursor| {
            cursor.held > 0
        });
        let cursors = device.upload(upload).expect("settle upload");
        run(device, |scope| {
            kernels(0).recurrent_pool.delta_replay_flush(
                scope,
                &self.plan,
                self.state(),
                self.rings.buffers(&cursors),
            )
        });
        let settled: Vec<f32> = if self.bf16_state {
            let state = device.read(&self.state_bf16).expect("read bf16 state");
            state.into_iter().map(bf16::to_f32).collect()
        } else {
            device.read(&self.state_f32).expect("read state")
        };
        let (tol, label) = self.tolerance();
        assert_close(
            &settled,
            &self.reference,
            tol,
            &format!("{label} lanes {} settled", self.window.lanes),
        );
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_replay_verify_and_settle_match_scalar_recurrence() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    for (lanes, bf16_state) in WIDTHS.into_iter().flat_map(|w| [(w, false), (w, true)]) {
        let mut fixture = Fixture::new(&device, Window::new(lanes), bf16_state);
        for round in 0..ROUNDS {
            fixture.verify_round(&device, round);
        }
        fixture.settle(&device);
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_replay_bf16_act_verify_and_settle_match_scalar_recurrence() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    for (lanes, bf16_state) in WIDTHS.into_iter().flat_map(|w| [(w, false), (w, true)]) {
        let mut fixture = Fixture::new(&device, Window::new(lanes), bf16_state);
        for round in 0..ROUNDS {
            fixture.verify_round_bf16_act(&device, round);
        }
        fixture.settle(&device);
    }
}
