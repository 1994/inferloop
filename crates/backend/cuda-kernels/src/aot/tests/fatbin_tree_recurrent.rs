use crate::aot::kernels;
use crate::aot::runtime::{Allocation, Device};
use crate::contract::buffer::FloatBuffer;
use crate::contract::kernels::{
    TreeConvCommit, TreeConvPlan, TreeConvVerify, TreeDeltaCommit, TreeDeltaPlan, TreeDeltaVerify,
};
use crate::contract::recording::Recording;
use infer_core::Result;

const TOL: f32 = 1e-4;
const NORM_EPS: f32 = 1e-6;
const SLOTS: usize = 2;
const NODES: usize = 5;
const CHANNELS: usize = 8;
const KH: usize = 2;
const VH: usize = 2;
const KEY_RUN: usize = 1;
const DIM: usize = 8;

fn run_graph(device: &Device, record: impl FnOnce(&Recording<'_>) -> Result<()>) -> Result<()> {
    let graph = device.capture(record)?;
    device.submit(&graph)?;
    device.synchronize()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn wave(len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let bucket = f32::from(u16::try_from((i * 29 + 7) % 73).expect("bucket"));
            (bucket - 36.0) * scale
        })
        .collect()
}

fn assert_close(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.is_finite() && (g - w).abs() <= TOL,
            "{label}[{i}]: got {g}, want {w}"
        );
    }
}

fn conv_step_ref(state: &mut [Vec<f32>; 3], x: &[f32], w: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; CHANNELS];
    for c in 0..CHANNELS {
        let wb = c * 4;
        let val = state[0][c].mul_add(
            w[wb],
            state[1][c].mul_add(w[wb + 1], state[2][c].mul_add(w[wb + 2], x[c] * w[wb + 3])),
        );
        out[c] = silu(val);
        state[0][c] = state[1][c];
        state[1][c] = state[2][c];
        state[2][c] = x[c];
    }
    out
}

fn delta_step_ref(
    state: &mut [f32],
    qkv: &[f32],
    beta: &[f32],
    alpha: &[f32],
    params: &[f32],
) -> Vec<f32> {
    let stride = 2 * KH + VH;
    let mut out = vec![0.0_f32; VH * DIM];
    let dim_f = f32::from(u16::try_from(DIM).expect("dim fits"));
    for head in 0..VH {
        let key = (head / KEY_RUN) % KH;
        let q_raw = &qkv[key * DIM..(key + 1) * DIM];
        let k_raw = &qkv[(KH + key) * DIM..(KH + key + 1) * DIM];
        let v_row = &qkv[(2 * KH + head) * DIM..(2 * KH + head + 1) * DIM];
        let q_norm =
            1.0 / (q_raw.iter().map(|v| v * v).sum::<f32>() + NORM_EPS).sqrt() / dim_f.sqrt();
        let k_norm = 1.0 / (k_raw.iter().map(|v| v * v).sum::<f32>() + NORM_EPS).sqrt();
        let q: Vec<f32> = q_raw.iter().map(|v| v * q_norm).collect();
        let k: Vec<f32> = k_raw.iter().map(|v| v * k_norm).collect();
        let bt = 1.0 / (1.0 + (-beta[head]).exp());
        let at = alpha[head] + params[VH + head];
        let soft = if at > 20.0 { at } else { at.exp().ln_1p() };
        let dec = (-params[head].exp() * soft).exp();
        let _ = stride;
        let st = &mut state[head * DIM * DIM..(head + 1) * DIM * DIM];
        for v_col in 0..DIM {
            let mut pred = 0.0_f32;
            for d in 0..DIM {
                st[d * DIM + v_col] *= dec;
                pred = st[d * DIM + v_col].mul_add(k[d], pred);
            }
            let diff = (v_row[v_col] - pred) * bt;
            let mut acc = 0.0_f32;
            for d in 0..DIM {
                st[d * DIM + v_col] = k[d].mul_add(diff, st[d * DIM + v_col]);
                acc = st[d * DIM + v_col].mul_add(q[d], acc);
            }
            out[head * DIM + v_col] = acc;
        }
    }
    out
}

fn ancestor_chain(parents: &[i32], node: usize) -> Vec<usize> {
    let mut chain = vec![node];
    let mut cur = parents[node];
    while cur >= 0 {
        let idx = usize::try_from(cur).expect("parent");
        chain.push(idx);
        cur = parents[idx];
    }
    chain.reverse();
    chain
}

fn verify_conv_tree(
    device: &Device,
    parents: &[i32],
    d_parents: &Allocation<i32>,
    d_active: &Allocation<i32>,
    d_path: &Allocation<i32>,
    d_len: &Allocation<i32>,
) {
    let pool = kernels(0).recurrent_pool;
    let h0 = wave(SLOTS * CHANNELS, 0.02);
    let h1 = wave(SLOTS * CHANNELS, 0.015);
    let h2 = wave(SLOTS * CHANNELS, 0.01);
    let x = wave(SLOTS * NODES * CHANNELS, 0.02);
    let w = wave(CHANNELS * 4, 0.02);
    let mut want_conv = vec![0.0_f32; SLOTS * NODES * CHANNELS];
    let mut want_h = [h0.clone(), h1.clone(), h2.clone()];
    for node in 0..NODES {
        let chain = ancestor_chain(parents, node);
        let mut st = [
            h0[..CHANNELS].to_vec(),
            h1[..CHANNELS].to_vec(),
            h2[..CHANNELS].to_vec(),
        ];
        let mut last = vec![0.0_f32; CHANNELS];
        for &n in &chain {
            last = conv_step_ref(&mut st, &x[n * CHANNELS..(n + 1) * CHANNELS], &w);
        }
        want_conv[node * CHANNELS..(node + 1) * CHANNELS].copy_from_slice(&last);
        if node == 4 {
            for s in 0..3 {
                want_h[s][..CHANNELS].copy_from_slice(&st[s]);
            }
        }
    }

    let d_h0 = device.upload(h0).expect("h0");
    let d_h1 = device.upload(h1).expect("h1");
    let d_h2 = device.upload(h2).expect("h2");
    let d_x = device.upload(x).expect("x");
    let d_w = device.upload(w).expect("w");
    let d_conv_out = device
        .zeros::<f32>(SLOTS * NODES * CHANNELS)
        .expect("conv out");
    let conv_plan = TreeConvPlan {
        slots: SLOTS,
        nodes: NODES,
        channels: CHANNELS,
    };
    run_graph(device, |rec| {
        pool.conv_tree_verify(
            rec,
            conv_plan,
            TreeConvVerify {
                out: d_conv_out.buffer(),
                history: [d_h0.buffer(), d_h1.buffer(), d_h2.buffer()],
                input: d_x.buffer(),
                weight: d_w.buffer(),
                parents: d_parents.buffer(),
                active: d_active.buffer(),
            },
        )?;
        pool.conv_tree_commit(
            rec,
            conv_plan,
            TreeConvCommit {
                history: [d_h0.buffer(), d_h1.buffer(), d_h2.buffer()],
                input: d_x.buffer(),
                accepted_path: d_path.buffer(),
                accepted_len: d_len.buffer(),
            },
        )
    })
    .expect("conv tree graph");
    assert_close(
        &device.read(&d_conv_out).expect("conv out"),
        &want_conv,
        "conv_tree_verify",
    );
    assert_close(
        &device.read(&d_h0).expect("h0"),
        &want_h[0],
        "conv_commit h0",
    );
    assert_close(
        &device.read(&d_h1).expect("h1"),
        &want_h[1],
        "conv_commit h1",
    );
    assert_close(
        &device.read(&d_h2).expect("h2"),
        &want_h[2],
        "conv_commit h2",
    );
}

fn verify_delta_tree(
    device: &Device,
    parents: &[i32],
    d_parents: &Allocation<i32>,
    d_active: &Allocation<i32>,
    d_path: &Allocation<i32>,
    d_len: &Allocation<i32>,
) {
    let pool = kernels(0).recurrent_pool;
    let qkv_stride = (2 * KH + VH) * DIM;
    let init_state = wave(SLOTS * VH * DIM * DIM, 0.005);
    let qkv = wave(SLOTS * NODES * qkv_stride, 0.01);
    let beta = wave(SLOTS * NODES * VH, 0.01);
    let alpha = wave(SLOTS * NODES * VH, 0.01);
    let params = vec![-0.5_f32, -0.3, 0.1, -0.1];
    let mut want_delta = vec![0.0_f32; SLOTS * NODES * VH * DIM];
    let mut want_state = init_state.clone();
    let slot_st = VH * DIM * DIM;
    for node in 0..NODES {
        let chain = ancestor_chain(parents, node);
        let mut st = init_state[..slot_st].to_vec();
        let mut last = vec![0.0_f32; VH * DIM];
        for &n in &chain {
            last = delta_step_ref(
                &mut st,
                &qkv[n * qkv_stride..(n + 1) * qkv_stride],
                &beta[n * VH..(n + 1) * VH],
                &alpha[n * VH..(n + 1) * VH],
                &params,
            );
        }
        want_delta[node * VH * DIM..(node + 1) * VH * DIM].copy_from_slice(&last);
        if node == 4 {
            want_state[..slot_st].copy_from_slice(&st);
        }
    }

    let d_state = device.upload(init_state).expect("state");
    let d_qkv = device.upload(qkv).expect("qkv");
    let d_beta = device.upload(beta).expect("beta");
    let d_alpha = device.upload(alpha).expect("alpha");
    let d_params = device.upload(params).expect("params");
    let d_delta_out = device
        .zeros::<f32>(SLOTS * NODES * VH * DIM)
        .expect("delta out");
    let delta_plan = TreeDeltaPlan {
        slots: SLOTS,
        nodes: NODES,
        key_heads: KH,
        value_heads: VH,
        key_run: KEY_RUN,
        dim: DIM,
    };
    run_graph(device, |rec| {
        pool.delta_tree_verify(
            rec,
            delta_plan,
            TreeDeltaVerify {
                out: d_delta_out.buffer(),
                state: FloatBuffer::F32(d_state.buffer()),
                qkv: d_qkv.buffer(),
                beta: d_beta.buffer(),
                alpha: d_alpha.buffer(),
                parameters: d_params.buffer(),
                parents: d_parents.buffer(),
                active: d_active.buffer(),
            },
        )?;
        pool.delta_tree_commit(
            rec,
            delta_plan,
            TreeDeltaCommit {
                state: FloatBuffer::F32(d_state.buffer()),
                qkv: d_qkv.buffer(),
                beta: d_beta.buffer(),
                alpha: d_alpha.buffer(),
                parameters: d_params.buffer(),
                accepted_path: d_path.buffer(),
                accepted_len: d_len.buffer(),
            },
        )
    })
    .expect("delta tree graph");
    assert_close(
        &device.read(&d_delta_out).expect("delta out"),
        &want_delta,
        "delta_tree_verify",
    );
    assert_close(
        &device.read(&d_state).expect("state"),
        &want_state,
        "delta_tree_commit",
    );
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn fatbin_tree_conv_and_delta_match_branch_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    // Tree: 0 -> {1 -> 3, 2 -> 4}; slot 0 active, slot 1 inactive.
    let parents: Vec<i32> = vec![-1, 0, 0, 1, 2, -1, 0, 0, 1, 2];
    let active: Vec<i32> = vec![0, -1];
    let accepted_path: Vec<i32> = vec![0, 2, 4, 0, 0, 0, 0, 0, 0, 0];
    let accepted_len: Vec<i32> = vec![3, 0];
    let d_parents = device.upload(parents.clone()).expect("parents");
    let d_active = device.upload(active).expect("active");
    let d_path = device.upload(accepted_path).expect("path");
    let d_len = device.upload(accepted_len).expect("len");

    verify_conv_tree(&device, &parents, &d_parents, &d_active, &d_path, &d_len);
    verify_delta_tree(&device, &parents, &d_parents, &d_active, &d_path, &d_len);
}
