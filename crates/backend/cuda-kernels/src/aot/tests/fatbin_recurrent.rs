use crate::aot::kernels;
use crate::aot::ops::pack_parameters;
use crate::aot::runtime::{Allocation, Device, bf16};
use crate::contract::kernels::{
    ChunkBuffers, ConvBuffers, DeltaBuffers, FusedConvBuffers, FusedDeltaBuffers, GateBuffers,
    PoolDeltaBuffers, PreparedDeltaBuffers, StateBuffer,
};
use crate::contract::plan::{
    ConvKernel, DeltaKernel, DeltaStepPlan, PoolConvPlan, PoolDeltaPlan, RecurrentShape,
};
use crate::contract::recording::Recording;
use infer_core::Result;

const TOL_F32: f32 = 1e-4;
const TOL_BF16: f32 = 2e-2;
const META_FIELDS: usize = 4;

fn idx_f32(index: usize) -> f32 {
    f32::from(u16::try_from(index).expect("small test index"))
}

fn run_graph(device: &Device, record: impl FnOnce(&Recording<'_>) -> Result<()>) -> Result<()> {
    let graph = device.capture(record)?;
    device.submit(&graph)?;
    device.synchronize()
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (got - want).abs();
        assert!(
            diff <= tol,
            "{label} mismatch at {idx}: got {got}, expected {want} (diff {diff} > {tol})"
        );
    }
}

fn silu(val: f32) -> f32 {
    val / (1.0 + (-val).exp())
}

fn scalar_conv_step(
    hist: &mut [Vec<f32>; 3],
    input: &[f32],
    weights: &[f32],
    active: bool,
) -> Vec<f32> {
    let channels = input.len();
    let mut out = vec![0.0f32; channels];
    if !active {
        return out;
    }
    for ch in 0..channels {
        let w = &weights[ch * 4..(ch + 1) * 4];
        let val = input[ch].mul_add(
            w[3],
            hist[2][ch].mul_add(w[2], hist[1][ch].mul_add(w[1], hist[0][ch] * w[0])),
        );
        out[ch] = silu(val);
        hist[0][ch] = hist[1][ch];
        hist[1][ch] = hist[2][ch];
        hist[2][ch] = input[ch];
    }
    out
}

fn scalar_delta_token(
    state: &mut [f32],
    head: usize,
    params: (f32, f32, f32, f32),
    (q_vec, k_vec, v_vec): (&[f32], &[f32], &[f32]),
    dim: usize,
) -> Vec<f32> {
    let (beta_raw, alpha_raw, decay_rate, bias) = params;
    let q_sum: f32 = q_vec.iter().map(|&x| x * x).sum();
    let k_sum: f32 = k_vec.iter().map(|&x| x * x).sum();
    let q_scale = 1.0 / (q_sum + 1e-6).sqrt() / idx_f32(dim).sqrt();
    let k_scale = 1.0 / (k_sum + 1e-6).sqrt();
    let q_norm: Vec<f32> = q_vec.iter().map(|&x| x * q_scale).collect();
    let k_norm: Vec<f32> = k_vec.iter().map(|&x| x * k_scale).collect();
    let bt = 1.0 / (1.0 + (-beta_raw).exp());
    let at = alpha_raw + bias;
    let soft = if at > 20.0 { at } else { at.exp().ln_1p() };
    let dec = (-(decay_rate.exp() * soft)).exp();
    let st_base = head * dim * dim;
    let mut out = vec![0.0f32; dim];
    for v_col in 0..dim {
        let mut pred = 0.0f32;
        for (d, &k_val) in k_norm.iter().enumerate().take(dim) {
            let idx = st_base + d * dim + v_col;
            state[idx] *= dec;
            pred = state[idx].mul_add(k_val, pred);
        }
        let diff = (v_vec[v_col] - pred) * bt;
        let mut readout = 0.0f32;
        for d in 0..dim {
            let idx = st_base + d * dim + v_col;
            state[idx] = k_norm[d].mul_add(diff, state[idx]);
            readout = state[idx].mul_add(q_norm[d], readout);
        }
        out[v_col] = readout;
    }
    out
}

fn verify_conv_ckpt(
    device: &Device,
    channels: usize,
    w_dev: &Allocation<f32>,
    w_host: &[f32],
) -> [Allocation<f32>; 3] {
    let rec_family = &kernels(0).recurrent;
    let h_oldest: Vec<f32> = (0..channels).map(|i| idx_f32(i) * 0.05).collect();
    let h_middle: Vec<f32> = (0..channels)
        .map(|i| idx_f32(i).mul_add(0.03, 0.1))
        .collect();
    let h_newest: Vec<f32> = (0..channels)
        .map(|i| idx_f32(i).mul_add(0.02, -0.1))
        .collect();
    let x_step: Vec<f32> = (0..channels)
        .map(|i| idx_f32(i).mul_add(0.1, -0.2))
        .collect();
    let h_devs = [
        device.upload(h_oldest.clone()).expect("h0"),
        device.upload(h_middle.clone()).expect("h1"),
        device.upload(h_newest.clone()).expect("h2"),
    ];
    let c_devs = [
        device.zeros::<f32>(channels).expect("c0"),
        device.zeros::<f32>(channels).expect("c1"),
        device.zeros::<f32>(channels).expect("c2"),
    ];
    let x_dev = device.upload(x_step.clone()).expect("x");
    let out_dev = device.zeros::<f32>(channels).expect("out");
    let meta_dev = device.upload(vec![0i32, 1, 0, 0]).expect("meta");
    run_graph(device, |rec| {
        rec_family.conv_checkpoint(
            rec,
            channels,
            [c_devs[0].buffer(), c_devs[1].buffer(), c_devs[2].buffer()],
            ConvBuffers {
                output: out_dev.buffer(),
                history: [h_devs[0].buffer(), h_devs[1].buffer(), h_devs[2].buffer()],
                input: x_dev.buffer(),
                weight: w_dev.buffer(),
                metadata: meta_dev.buffer(),
            },
        )
    })
    .expect("conv_checkpoint");
    let mut ref_hist = [h_oldest, h_middle, h_newest];
    let ref_out = scalar_conv_step(&mut ref_hist, &x_step, w_host, true);
    assert_close(
        &device.read(&out_dev).expect("read out"),
        &ref_out,
        TOL_F32,
        "conv_ckpt",
    );
    assert_close(
        &device.read(&c_devs[0]).expect("read c0"),
        &ref_hist[0],
        TOL_F32,
        "conv_snap0",
    );
    h_devs
}

fn verify_conv_prefill(device: &Device, channels: usize, w_dev: &Allocation<f32>, w_host: &[f32]) {
    let rec_family = &kernels(0).recurrent;
    let h_devs = verify_conv_ckpt(device, channels, w_dev, w_host);
    let mut ref_hist = [
        device.read(&h_devs[0]).expect("h0"),
        device.read(&h_devs[1]).expect("h1"),
        device.read(&h_devs[2]).expect("h2"),
    ];
    let lanes = 4usize;
    let x_pref: Vec<f32> = (0..lanes * channels)
        .map(|i| idx_f32(i).mul_add(0.04, -0.3))
        .collect();
    let x_pref_dev = device.upload(x_pref.clone()).expect("xp");
    let out_pref = device.zeros::<f32>(lanes * channels).expect("op");
    let meta_pref = device.upload(vec![0i32, 3, -1, 0]).expect("mp");
    run_graph(device, |rec| {
        rec_family.conv(
            rec,
            ConvKernel::Prefill { lanes },
            channels,
            ConvBuffers {
                output: out_pref.buffer(),
                history: [h_devs[0].buffer(), h_devs[1].buffer(), h_devs[2].buffer()],
                input: x_pref_dev.buffer(),
                weight: w_dev.buffer(),
                metadata: meta_pref.buffer(),
            },
        )
    })
    .expect("conv_prefill");
    let mut ref_pref = vec![0.0f32; lanes * channels];
    for lane in 1..3 {
        let row_out = scalar_conv_step(
            &mut ref_hist,
            &x_pref[lane * channels..(lane + 1) * channels],
            w_host,
            true,
        );
        ref_pref[lane * channels..(lane + 1) * channels].copy_from_slice(&row_out);
    }
    assert_close(
        &device.read(&out_pref).expect("read pref"),
        &ref_pref,
        TOL_F32,
        "conv_prefill",
    );
    assert_close(
        &device.read(&h_devs[2]).expect("read h2"),
        &ref_hist[2],
        TOL_F32,
        "conv_prefill_h2",
    );
}

fn assert_conv_pool_parity(
    x_host: &[f32],
    w_host: &[f32],
    meta_host: &[i32],
    (got_out, got_h2): (&[f32], &[f32]),
    (slots, lanes, channels): (usize, usize, usize),
) {
    let mut ref_out = vec![0.0f32; x_host.len()];
    let mut exp_h2 = vec![0.75f32; slots * channels];
    for slot in 0..slots {
        let mut ref_h = [
            vec![0.25f32; channels],
            vec![0.5f32; channels],
            vec![0.75f32; channels],
        ];
        for lane in 0..lanes {
            let row = slot * lanes + lane;
            let mut tmp_h = ref_h.clone();
            let row_out = scalar_conv_step(
                &mut tmp_h,
                &x_host[row * channels..(row + 1) * channels],
                w_host,
                meta_host[row * META_FIELDS + 2] >= 0,
            );
            ref_out[row * channels..(row + 1) * channels].copy_from_slice(&row_out);
            ref_h[0] = ref_h[1].clone();
            ref_h[1] = ref_h[2].clone();
            ref_h[2] = x_host[row * channels..(row + 1) * channels].to_vec();
        }
        let commit_lane = usize::from(slot != 0);
        let src_off = (slot * lanes + commit_lane) * channels;
        exp_h2[slot * channels..(slot + 1) * channels]
            .copy_from_slice(&x_host[src_off..src_off + channels]);
    }
    assert_close(got_out, &ref_out, TOL_F32, "conv_verify_pool");
    assert_close(got_h2, &exp_h2, TOL_F32, "conv_commit_pool_h2");
}

fn verify_conv_pool_ops(device: &Device, channels: usize) {
    let rec_family = &kernels(0).recurrent;
    let pool = &kernels(0).recurrent_pool;
    let (slots, lanes) = (2usize, 3usize);
    let hist_devs = [
        device.upload(vec![0.25f32; slots * channels]).expect("ph0"),
        device.upload(vec![0.5f32; slots * channels]).expect("ph1"),
        device.upload(vec![0.75f32; slots * channels]).expect("ph2"),
    ];
    let x_host: Vec<f32> = (0..slots * lanes * channels)
        .map(|i| idx_f32(i).mul_add(0.02, 0.1))
        .collect();
    let w_host = vec![0.5f32; channels * 4];
    let mut meta_host = vec![0i32; slots * lanes * META_FIELDS];
    meta_host[2 * META_FIELDS + 2] = -1;
    let x_dev = device.upload(x_host.clone()).expect("px");
    let staged_dev = device.zeros::<f32>(x_host.len()).expect("ps");
    let w_dev = device.upload(w_host.clone()).expect("pw");
    let meta_dev = device.upload(meta_host.clone()).expect("pm");
    let out_dev = device.zeros::<f32>(x_host.len()).expect("po");
    let counts_dev = device.upload(vec![1i32, 2]).expect("counts");

    run_graph(device, |rec| {
        let bufs = ConvBuffers {
            output: out_dev.buffer(),
            history: [
                hist_devs[0].buffer(),
                hist_devs[1].buffer(),
                hist_devs[2].buffer(),
            ],
            input: x_dev.buffer(),
            weight: w_dev.buffer(),
            metadata: meta_dev.buffer(),
        };
        let verify_k = ConvKernel::Verify {
            slots,
            lanes,
            fields: META_FIELDS,
            fused: true,
        };
        let _ =
            rec_family.conv_verify_staged(rec, verify_k, channels, bufs, staged_dev.buffer())?;
        rec_family.conv(rec, verify_k, channels, bufs)?;
        pool.conv_commit_pool(
            rec,
            &PoolConvPlan {
                channels,
                lanes,
                fields: META_FIELDS,
                fused: true,
            },
            [
                hist_devs[0].buffer(),
                hist_devs[1].buffer(),
                hist_devs[2].buffer(),
            ],
            x_dev.buffer(),
            meta_dev.buffer(),
            counts_dev.buffer(),
        )
    })
    .expect("pool conv");

    assert_conv_pool_parity(
        &x_host,
        &w_host,
        &meta_host,
        (
            &device.read(&out_dev).expect("read p out"),
            &device.read(&hist_devs[2]).expect("read h2"),
        ),
        (slots, lanes, channels),
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_recurrent_conv_variants() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let ch = 6usize;
    let w_host: Vec<f32> = (0..ch * 4)
        .map(|i| idx_f32(i).mul_add(0.07, -0.3))
        .collect();
    let w_dev = device.upload(w_host.clone()).expect("w");
    verify_conv_prefill(&device, ch, &w_dev, &w_host);
    verify_conv_pool_ops(&device, 8);
    verify_conv_pool_ops(&device, 6);
}

fn scalar_delta_seq_ref(
    qkv_host: &[f32],
    beta_host: &[f32],
    alpha_host: &[f32],
    decay_host: &[f32],
    bias_host: &[f32],
    (kh, vh, kr, dim, lanes, active_count): (usize, usize, usize, usize, usize, usize),
) -> (Vec<f32>, Vec<f32>) {
    let qkv_stride = 2 * kh + vh;
    let mut ref_state = vec![0.0f32; vh * dim * dim];
    let mut ref_scan = vec![0.0f32; vh * lanes * dim];
    let mut ref_trans = vec![0.0f32; lanes * vh * dim];
    for lane in 0..active_count {
        let base = lane * qkv_stride;
        for head in 0..vh {
            let key = (head / kr) % kh;
            let row = scalar_delta_token(
                &mut ref_state,
                head,
                (
                    beta_host[lane * vh + head],
                    alpha_host[lane * vh + head],
                    decay_host[head],
                    bias_host[head],
                ),
                (
                    &qkv_host[(base + key) * dim..(base + key + 1) * dim],
                    &qkv_host[(base + kh + key) * dim..(base + kh + key + 1) * dim],
                    &qkv_host[(base + 2 * kh + head) * dim..(base + 2 * kh + head + 1) * dim],
                ),
                dim,
            );
            ref_scan[(head * lanes + lane) * dim..(head * lanes + lane + 1) * dim]
                .copy_from_slice(&row);
            ref_trans[(lane * vh + head) * dim..(lane * vh + head + 1) * dim].copy_from_slice(&row);
        }
    }
    (ref_scan, ref_trans)
}

fn select_state<'a>(
    bf16_state: bool,
    f_alloc: &'a Allocation<f32>,
    b_alloc: &'a Allocation<bf16>,
) -> StateBuffer<'a> {
    if bf16_state {
        StateBuffer::Bf16(b_alloc.bf16_buffer())
    } else {
        StateBuffer::F32(f_alloc.buffer())
    }
}

fn verify_chunk_path(
    device: &Device,
    shape: RecurrentShape,
    bf16_state: bool,
    inputs: [&Allocation<f32>; 3],
    meta_dev: &Allocation<i32>,
    ref_scan: &[f32],
) {
    const CHUNK: usize = 4;
    let rec_family = &kernels(0).recurrent;
    let [qkv_dev, g_betas, g_decays] = inputs;
    let (kh, vh, dim, lanes) = (shape.key_heads, shape.value_heads, shape.dim, shape.lanes);
    let st_f = device.zeros::<f32>(vh * dim * dim).expect("cf");
    let st_b = device.zeros::<bf16>(vh * dim * dim).expect("cb");
    let out_chunk = device.zeros::<f32>(vh * lanes * dim).expect("ochunk");
    let c_q = device.zeros::<bf16>(kh * lanes * dim).expect("cq");
    let c_k = device.zeros::<bf16>(kh * lanes * dim).expect("ck");
    let c_u = device.zeros::<bf16>(vh * lanes * dim).expect("cu");
    let c_w = device.zeros::<bf16>(vh * lanes * dim).expect("cw");
    let c_p = device.zeros::<bf16>(vh * lanes * CHUNK).expect("cp");
    let c_cum = device.zeros::<f32>(vh * lanes).expect("ccum");
    run_graph(device, |rec| {
        rec_family.chunk(
            rec,
            shape,
            CHUNK,
            ChunkBuffers {
                queries: c_q.bf16_buffer(),
                keys: c_k.bf16_buffer(),
                u: c_u.bf16_buffer(),
                w: c_w.bf16_buffer(),
                p: c_p.bf16_buffer(),
                cumulative: c_cum.buffer(),
                qkv: qkv_dev.buffer(),
                betas: g_betas.buffer(),
                decays: g_decays.buffer(),
                state: select_state(bf16_state, &st_f, &st_b),
                output: out_chunk.buffer(),
                metadata: meta_dev.buffer(),
            },
        )
    })
    .expect("chunk");
    assert_close(
        &device.read(&out_chunk).expect("chunk"),
        ref_scan,
        TOL_BF16,
        "chunk",
    );
}

struct DeltaSeqDevs {
    qkv: Allocation<f32>,
    beta: Allocation<f32>,
    alpha: Allocation<f32>,
    decay: Allocation<f32>,
    bias: Allocation<f32>,
    meta: Allocation<i32>,
}

fn verify_delta_prepared_and_scan(
    device: &Device,
    shape: RecurrentShape,
    bf16_state: bool,
    devs: &DeltaSeqDevs,
    (ref_scan, ref_trans): (&[f32], &[f32]),
) -> [Allocation<f32>; 2] {
    let rec_family = &kernels(0).recurrent;
    let st_elems = shape.value_heads * shape.dim * shape.dim;
    let st_f = [
        device.zeros::<f32>(st_elems).expect("sf"),
        device.zeros::<f32>(st_elems).expect("pf"),
    ];
    let st_b = [
        device.zeros::<bf16>(st_elems).expect("sb"),
        device.zeros::<bf16>(st_elems).expect("pb"),
    ];
    let out_scan = device
        .zeros::<f32>(shape.value_heads * shape.lanes * shape.dim)
        .expect("oscan");
    let out_prep = device
        .zeros::<f32>(shape.value_heads * shape.lanes * shape.dim)
        .expect("oprep");
    let out_trans = device
        .zeros::<f32>(shape.lanes * shape.value_heads * shape.dim)
        .expect("otrans");
    let norm_dev = device
        .zeros::<f32>(shape.lanes * 2 * shape.key_heads * shape.dim)
        .expect("norm");
    let g_betas = device
        .zeros::<f32>(shape.lanes * shape.value_heads)
        .expect("gb");
    let g_decays = device
        .zeros::<f32>(shape.lanes * shape.value_heads)
        .expect("gd");
    run_graph(device, |rec| {
        rec_family.normalize(rec, shape, norm_dev.buffer(), devs.qkv.buffer())?;
        rec_family.gates(
            rec,
            shape,
            GateBuffers {
                betas: g_betas.buffer(),
                decays: g_decays.buffer(),
                beta: devs.beta.buffer(),
                alpha: devs.alpha.buffer(),
                decay: devs.decay.buffer(),
                bias: devs.bias.buffer(),
            },
        )?;
        rec_family.delta_prepared(
            rec,
            shape,
            shape.dim,
            PreparedDeltaBuffers {
                state: select_state(bf16_state, &st_f[1], &st_b[1]),
                output: out_prep.buffer(),
                qkv: devs.qkv.buffer(),
                normalized: norm_dev.buffer(),
                betas: g_betas.buffer(),
                decays: g_decays.buffer(),
                metadata: devs.meta.buffer(),
            },
        )?;
        rec_family.delta(
            rec,
            DeltaKernel::Scan,
            shape,
            shape.dim,
            DeltaBuffers {
                state: select_state(bf16_state, &st_f[0], &st_b[0]),
                output: out_scan.buffer(),
                qkv: devs.qkv.buffer(),
                beta: devs.beta.buffer(),
                alpha: devs.alpha.buffer(),
                decay: devs.decay.buffer(),
                bias: devs.bias.buffer(),
                metadata: devs.meta.buffer(),
            },
        )?;
        rec_family.transpose(rec, shape, out_trans.buffer(), out_scan.buffer())
    })
    .expect("delta + prepared + transpose");
    let tol = if bf16_state { TOL_BF16 } else { TOL_F32 };
    assert_close(
        &device.read(&out_scan).expect("scan"),
        ref_scan,
        tol,
        "scan",
    );
    assert_close(
        &device.read(&out_prep).expect("prep"),
        ref_scan,
        tol,
        "prep",
    );
    assert_close(
        &device.read(&out_trans).expect("trans"),
        ref_trans,
        tol,
        "trans",
    );
    [g_betas, g_decays]
}

fn verify_delta_paths_for_state(device: &Device, bf16_state: bool) {
    const KH: usize = 2;
    const VH: usize = 2;
    const KR: usize = 1;
    const DIM: usize = 8;
    const LANES: usize = 4;
    let qkv_host: Vec<f32> = (0..LANES * (2 * KH + VH) * DIM)
        .map(|i| idx_f32(i).mul_add(0.03, -0.4))
        .collect();
    let beta_host: Vec<f32> = (0..LANES * VH)
        .map(|i| idx_f32(i).mul_add(0.2, -0.3))
        .collect();
    let alpha_host: Vec<f32> = (0..LANES * VH)
        .map(|i| idx_f32(i).mul_add(0.15, -0.2))
        .collect();
    let (decay_host, bias_host) = (vec![-0.5f32, -0.2], vec![0.1f32, -0.1]);
    let devs = DeltaSeqDevs {
        qkv: device.upload(qkv_host.clone()).expect("qkv"),
        beta: device.upload(beta_host.clone()).expect("beta"),
        alpha: device.upload(alpha_host.clone()).expect("alpha"),
        decay: device.upload(decay_host.clone()).expect("decay"),
        bias: device.upload(bias_host.clone()).expect("bias"),
        meta: device.upload(vec![0i32, 3, 0, 0]).expect("meta"),
    };
    let shape = RecurrentShape {
        key_heads: KH,
        value_heads: VH,
        key_run: KR,
        dim: DIM,
        lanes: LANES,
    };
    let (ref_scan, ref_trans) = scalar_delta_seq_ref(
        &qkv_host,
        &beta_host,
        &alpha_host,
        &decay_host,
        &bias_host,
        (KH, VH, KR, DIM, LANES, 3),
    );
    let [g_betas, g_decays] =
        verify_delta_prepared_and_scan(device, shape, bf16_state, &devs, (&ref_scan, &ref_trans));
    verify_chunk_path(
        device,
        shape,
        bf16_state,
        [&devs.qkv, &g_betas, &g_decays],
        &devs.meta,
        &ref_scan,
    );
}

fn chunk_mma_dim128_inputs(device: &Device, shape: RecurrentShape) -> DeltaSeqDevs {
    let (kh, vh, dim, lanes) = (shape.key_heads, shape.value_heads, shape.dim, shape.lanes);
    let qkv_host: Vec<f32> = (0..lanes * (2 * kh + vh) * dim)
        .map(|i| (idx_f32((i * 17) % 97) - 48.0) * 0.01)
        .collect();
    let beta_host: Vec<f32> = (0..lanes * vh)
        .map(|i| (idx_f32((i * 13) % 41) - 20.0) * 0.03)
        .collect();
    let alpha_host: Vec<f32> = (0..lanes * vh)
        .map(|i| (idx_f32((i * 7) % 31) - 15.0) * 0.04)
        .collect();
    let decay_host: Vec<f32> = (0..vh).map(|h| idx_f32(h).mul_add(0.08, -0.6)).collect();
    let bias_host: Vec<f32> = (0..vh).map(|h| idx_f32(h).mul_add(0.05, -0.2)).collect();
    DeltaSeqDevs {
        qkv: device.upload(qkv_host).expect("qkv"),
        beta: device.upload(beta_host).expect("beta"),
        alpha: device.upload(alpha_host).expect("alpha"),
        decay: device.upload(decay_host).expect("decay"),
        bias: device.upload(bias_host).expect("bias"),
        meta: device.upload(vec![0i32, 129, -1, 0]).expect("meta"),
    }
}

fn verify_chunk_mma_dim128(device: &Device, bf16_state: bool) {
    const KH: usize = 2;
    const VH: usize = 6;
    const KR: usize = 3;
    const DIM: usize = 128;
    const LANES: usize = 131;
    const CHUNK: usize = 64;
    let rec_family = &kernels(0).recurrent;
    let shape = RecurrentShape {
        key_heads: KH,
        value_heads: VH,
        key_run: KR,
        dim: DIM,
        lanes: LANES,
    };
    let devs = chunk_mma_dim128_inputs(device, shape);
    let g_betas = device.zeros::<f32>(LANES * VH).expect("gb");
    let g_decays = device.zeros::<f32>(LANES * VH).expect("gd");
    let st_elems = VH * DIM * DIM;
    let st_scan_f = device.zeros::<f32>(st_elems).expect("ssf");
    let st_scan_b = device.zeros::<bf16>(st_elems).expect("ssb");
    let st_chunk_f = device.zeros::<f32>(st_elems).expect("scf");
    let st_chunk_b = device.zeros::<bf16>(st_elems).expect("scb");
    let out_scan = device.zeros::<f32>(VH * LANES * DIM).expect("oscan");
    let out_chunk = device.zeros::<f32>(VH * LANES * DIM).expect("ochunk");
    let c_q = device.zeros::<bf16>(KH * LANES * DIM).expect("cq");
    let c_k = device.zeros::<bf16>(KH * LANES * DIM).expect("ck");
    let c_u = device.zeros::<bf16>(VH * LANES * DIM).expect("cu");
    let c_w = device.zeros::<bf16>(VH * LANES * DIM).expect("cw");
    let c_p = device.zeros::<bf16>(VH * LANES * CHUNK).expect("cp");
    let c_cum = device.zeros::<f32>(VH * LANES).expect("ccum");
    run_graph(device, |rec| {
        rec_family.gates(
            rec,
            shape,
            GateBuffers {
                betas: g_betas.buffer(),
                decays: g_decays.buffer(),
                beta: devs.beta.buffer(),
                alpha: devs.alpha.buffer(),
                decay: devs.decay.buffer(),
                bias: devs.bias.buffer(),
            },
        )?;
        rec_family.delta(
            rec,
            DeltaKernel::Scan,
            shape,
            DIM,
            DeltaBuffers {
                state: select_state(bf16_state, &st_scan_f, &st_scan_b),
                output: out_scan.buffer(),
                qkv: devs.qkv.buffer(),
                beta: devs.beta.buffer(),
                alpha: devs.alpha.buffer(),
                decay: devs.decay.buffer(),
                bias: devs.bias.buffer(),
                metadata: devs.meta.buffer(),
            },
        )?;
        rec_family.chunk(
            rec,
            shape,
            CHUNK,
            ChunkBuffers {
                queries: c_q.bf16_buffer(),
                keys: c_k.bf16_buffer(),
                u: c_u.bf16_buffer(),
                w: c_w.bf16_buffer(),
                p: c_p.bf16_buffer(),
                cumulative: c_cum.buffer(),
                qkv: devs.qkv.buffer(),
                betas: g_betas.buffer(),
                decays: g_decays.buffer(),
                state: select_state(bf16_state, &st_chunk_f, &st_chunk_b),
                output: out_chunk.buffer(),
                metadata: devs.meta.buffer(),
            },
        )
    })
    .expect("chunk_mma_dim128");
    let got_out = device.read(&out_chunk).expect("read out_chunk");
    let want_out = device.read(&out_scan).expect("read out_scan");
    assert_close(&got_out, &want_out, TOL_BF16, "chunk_mma_dim128_out");
    if !bf16_state {
        let got_st = device.read(&st_chunk_f).expect("read st_chunk_f");
        let want_st = device.read(&st_scan_f).expect("read st_scan_f");
        assert_close(&got_st, &want_st, TOL_BF16, "chunk_mma_dim128_state");
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_recurrent_delta_and_chunk() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    verify_delta_paths_for_state(&device, false);
    verify_delta_paths_for_state(&device, true);
    verify_chunk_mma_dim128(&device, false);
    verify_chunk_mma_dim128(&device, true);
}

fn assert_pool_delta_parity(
    qkv_host: &[f32],
    (beta_host, alpha_host, meta_host): (&[f32], &[f32], &[i32]),
    got_out: &[f32],
    (slots, lanes, kh, vh, dim): (usize, usize, usize, usize, usize),
) {
    let qkv_stride = 2 * kh + vh;
    let mut ref_state = vec![0.0f32; slots * vh * dim * dim];
    let mut ref_out = vec![0.0f32; slots * lanes * vh * dim];
    for slot in 0..slots {
        let slot_off = slot * vh * dim * dim;
        for lane in 0..lanes {
            let row = slot * lanes + lane;
            if meta_host[row * META_FIELDS + 2] < 0 {
                continue;
            }
            let base = row * qkv_stride;
            for head in 0..vh {
                let row_out = scalar_delta_token(
                    &mut ref_state[slot_off..slot_off + vh * dim * dim],
                    head,
                    (
                        beta_host[row * vh + head],
                        alpha_host[row * vh + head],
                        if head == 0 { -0.4 } else { -0.3 },
                        if head == 0 { 0.1 } else { -0.2 },
                    ),
                    (
                        &qkv_host[base * dim..(base + 1) * dim],
                        &qkv_host[(base + kh) * dim..(base + kh + 1) * dim],
                        &qkv_host[(base + 2 * kh + head) * dim..(base + 2 * kh + head + 1) * dim],
                    ),
                    dim,
                );
                let out_off = (row * vh + head) * dim;
                ref_out[out_off..out_off + dim].copy_from_slice(&row_out);
            }
        }
    }
    assert_close(got_out, &ref_out, TOL_F32, "delta_verify_pool");
}

fn verify_pool_dim(device: &Device, dim: usize) {
    const SLOTS: usize = 2;
    const LANES: usize = 3;
    const KH: usize = 1;
    const VH: usize = 2;
    const KR: usize = 2;
    let pool = &kernels(0).recurrent_pool;
    let total_lanes = SLOTS * LANES;
    let rate_dev = device.upload(vec![-0.4f32, -0.3]).expect("rate");
    let bias_dev = device.upload(vec![0.1f32, -0.2]).expect("bias");
    let params_dev = device.zeros::<f32>(2 * VH).expect("params");
    pack_parameters(
        device,
        params_dev.buffer(),
        rate_dev.buffer(),
        bias_dev.buffer(),
    )
    .expect("pack");
    assert_close(
        &device.read(&params_dev).expect("read"),
        &[-0.4, -0.3, 0.1, -0.2],
        TOL_F32,
        "pack",
    );

    let qkv_host: Vec<f32> = (0..total_lanes * (2 * KH + VH) * dim)
        .map(|i| idx_f32(i).mul_add(0.017, -0.3))
        .collect();
    let beta_host = vec![0.25f32; total_lanes * VH];
    let alpha_host = vec![-0.1f32; total_lanes * VH];
    let mut meta_host = vec![0i32; total_lanes * META_FIELDS];
    meta_host[2 * META_FIELDS + 2] = -1;
    meta_host[4 * META_FIELDS + 2] = -1;

    let state_dev = device.zeros::<f32>(SLOTS * VH * dim * dim).expect("pst");
    let (qkv_dev, beta_dev, alpha_dev, meta_dev, out_dev, counts_dev) = (
        device.upload(qkv_host.clone()).expect("pqkv"),
        device.upload(beta_host.clone()).expect("pbeta"),
        device.upload(alpha_host.clone()).expect("palpha"),
        device.upload(meta_host.clone()).expect("pmeta"),
        device.zeros::<f32>(total_lanes * VH * dim).expect("pout"),
        device.upload(vec![2i32, 1]).expect("counts"),
    );
    let plan = PoolDeltaPlan {
        key_heads: KH,
        value_heads: VH,
        key_run: KR,
        dim,
        block: dim,
        slots: SLOTS,
        lanes: LANES,
        fields: META_FIELDS,
        fused: true,
    };
    run_graph(device, |rec| {
        let bufs = PoolDeltaBuffers {
            state: StateBuffer::F32(state_dev.buffer()),
            qkv: qkv_dev.buffer(),
            beta: beta_dev.buffer(),
            alpha: alpha_dev.buffer(),
            parameters: params_dev.buffer(),
            metadata: meta_dev.buffer(),
        };
        pool.delta_verify_pool(rec, &plan, out_dev.buffer(), bufs)?;
        pool.delta_commit_pool(rec, &plan, counts_dev.buffer(), bufs)
    })
    .expect("pool delta");

    assert_pool_delta_parity(
        &qkv_host,
        (&beta_host, &alpha_host, &meta_host),
        &device.read(&out_dev).expect("read pout"),
        (SLOTS, LANES, KH, VH, dim),
    );
}

fn verify_fused_delta_slot(device: &Device) {
    const DIM: usize = 8;
    let rec_family = &kernels(0).recurrent;
    let pool = &kernels(0).recurrent_pool;
    let step_plan = DeltaStepPlan {
        key_heads: 1,
        value_heads: 1,
        key_run: 1,
        dim: DIM,
        block: DIM,
        lanes: None,
    };
    let state_dev = device.zeros::<f32>(DIM * DIM).expect("fst");
    let snap_dev = device.zeros::<f32>(DIM * DIM).expect("fsnap");
    let q_arr = [
        device.upload(vec![0.3f32; 3 * DIM]).expect("fq0"),
        device.upload(vec![0.4f32; 3 * DIM]).expect("fq1"),
        device.upload(vec![0.5f32; 3 * DIM]).expect("fq2"),
    ];
    let b_arr = [
        device.upload(vec![0.1f32]).expect("fb0"),
        device.upload(vec![0.2f32]).expect("fb1"),
        device.upload(vec![0.3f32]).expect("fb2"),
    ];
    let a_arr = [
        device.upload(vec![-0.1f32]).expect("fa0"),
        device.upload(vec![0.0f32]).expect("fa1"),
        device.upload(vec![0.1f32]).expect("fa2"),
    ];
    let m_arr = [
        device.upload(vec![0i32, 1, 0, 0]).expect("fm0"),
        device.upload(vec![0i32, 1, 1, 0]).expect("fm1"),
        device.upload(vec![0i32, 1, -1, 0]).expect("fm2"),
    ];
    let o_arr = [
        device.zeros::<f32>(DIM).expect("fo0"),
        device.zeros::<f32>(DIM).expect("fo1"),
        device.zeros::<f32>(DIM).expect("fo2"),
    ];
    let decay = device.upload(vec![-0.5f32]).expect("fdec");
    let bias = device.upload(vec![0.1f32]).expect("fbias");

    run_graph(device, |rec| {
        rec_family.delta_checkpoint(
            rec,
            &step_plan,
            StateBuffer::F32(snap_dev.buffer()),
            DeltaBuffers {
                state: StateBuffer::F32(state_dev.buffer()),
                output: o_arr[0].buffer(),
                qkv: q_arr[0].buffer(),
                beta: b_arr[0].buffer(),
                alpha: a_arr[0].buffer(),
                decay: decay.buffer(),
                bias: bias.buffer(),
                metadata: m_arr[0].buffer(),
            },
        )?;
        let fused_bufs = FusedDeltaBuffers {
            state: StateBuffer::F32(state_dev.buffer()),
            qkv: [q_arr[0].buffer(), q_arr[1].buffer(), q_arr[2].buffer()],
            beta: [b_arr[0].buffer(), b_arr[1].buffer(), b_arr[2].buffer()],
            alpha: [a_arr[0].buffer(), a_arr[1].buffer(), a_arr[2].buffer()],
            decay: decay.buffer(),
            bias: bias.buffer(),
            metadata: [m_arr[0].buffer(), m_arr[1].buffer(), m_arr[2].buffer()],
        };
        pool.delta_verify_fused(
            rec,
            &step_plan,
            [o_arr[0].buffer(), o_arr[1].buffer(), o_arr[2].buffer()],
            fused_bufs,
        )?;
        pool.delta_commit_fused(rec, &step_plan, 1, fused_bufs)
    })
    .expect("fused delta");
    assert_eq!(device.read(&o_arr[2]).expect("read o2"), vec![0.0f32; DIM]);
}

fn verify_fused_conv_slot(device: &Device) {
    let pool = &kernels(0).recurrent_pool;
    let ch = 8usize;
    let m_arr = [
        device.upload(vec![0i32, 1, 0, 0]).expect("cm0"),
        device.upload(vec![0i32, 1, 1, 0]).expect("cm1"),
        device.upload(vec![0i32, 1, -1, 0]).expect("cm2"),
    ];
    let ch_in = [
        device.upload(vec![0.3f32; ch]).expect("ci0"),
        device.upload(vec![0.4f32; ch]).expect("ci1"),
        device.upload(vec![0.5f32; ch]).expect("ci2"),
    ];
    let ch_hist = [
        device.upload(vec![0.2f32; ch]).expect("ch0"),
        device.upload(vec![0.4f32; ch]).expect("ch1"),
        device.upload(vec![0.6f32; ch]).expect("ch2"),
    ];
    let ch_w = device.upload(vec![0.25f32; ch * 4]).expect("cw");
    let ch_out = [
        device.zeros::<f32>(ch).expect("co0"),
        device.zeros::<f32>(ch).expect("co1"),
        device.zeros::<f32>(ch).expect("co2"),
    ];
    run_graph(device, |rec| {
        let conv_in = [ch_in[0].buffer(), ch_in[1].buffer(), ch_in[2].buffer()];
        let conv_m = [m_arr[0].buffer(), m_arr[1].buffer(), m_arr[2].buffer()];
        pool.conv_verify_fused(
            rec,
            ch,
            [ch_out[0].buffer(), ch_out[1].buffer(), ch_out[2].buffer()],
            FusedConvBuffers {
                history: [
                    ch_hist[0].buffer(),
                    ch_hist[1].buffer(),
                    ch_hist[2].buffer(),
                ],
                inputs: conv_in,
                weight: ch_w.buffer(),
                metadata: conv_m,
            },
        )?;
        pool.conv_commit_fused(
            rec,
            1,
            [
                ch_hist[0].buffer(),
                ch_hist[1].buffer(),
                ch_hist[2].buffer(),
            ],
            conv_in,
            conv_m,
        )
    })
    .expect("fused conv");
    assert_eq!(device.read(&ch_out[2]).expect("read co2"), vec![0.0f32; ch]);
    assert_close(
        &device.read(&ch_hist[2]).expect("read h2"),
        &vec![0.3f32; ch],
        TOL_F32,
        "conv_commit_fused_h2",
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_recurrent_pool_verify_and_commit() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    verify_pool_dim(&device, 128);
    verify_pool_dim(&device, 8);
    verify_fused_delta_slot(&device);
    verify_fused_conv_slot(&device);
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_recurrent_chunk_handles_zero_decay_underflow() {
    const KH: usize = 1;
    const VH: usize = 2;
    const KR: usize = 2;
    const DIM: usize = 128;
    const LANES: usize = 64;
    const CHUNK: usize = 64;
    const ZERO_DECAY_TOL: f32 = 5e-2;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let rec_family = &kernels(0).recurrent;
    let qkv_host: Vec<f32> = (0..LANES * (2 * KH + VH) * DIM)
        .map(|i| idx_f32(i % 41).mul_add(0.025, -0.5))
        .collect();
    let beta_host: Vec<f32> = (0..LANES * VH)
        .map(|i| idx_f32(i % 7).mul_add(0.25, -0.5))
        .collect();
    let alpha_host: Vec<f32> = (0..LANES * VH)
        .map(|i| if i % 5 == 0 { 1.5 } else { -8.0 })
        .collect();
    let (decay_host, bias_host) = (vec![6.0f32; VH], vec![2.5f32; VH]);
    let shape = RecurrentShape {
        key_heads: KH,
        value_heads: VH,
        key_run: KR,
        dim: DIM,
        lanes: LANES,
    };
    let (ref_scan, _) = scalar_delta_seq_ref(
        &qkv_host,
        &beta_host,
        &alpha_host,
        &decay_host,
        &bias_host,
        (KH, VH, KR, DIM, LANES, LANES),
    );
    let qkv_dev = device.upload(qkv_host).expect("qkv");
    let beta_dev = device.upload(beta_host).expect("beta");
    let alpha_dev = device.upload(alpha_host).expect("alpha");
    let decay_dev = device.upload(decay_host).expect("decay");
    let bias_dev = device.upload(bias_host).expect("bias");
    let meta_dev = device.upload(vec![0i32, 64, 0, 0]).expect("meta");
    let g_betas = device.zeros::<f32>(LANES * VH).expect("gb");
    let g_decays = device.zeros::<f32>(LANES * VH).expect("gd");
    let st_f = device.zeros::<f32>(VH * DIM * DIM).expect("sf");
    let out_chunk = device.zeros::<f32>(VH * LANES * DIM).expect("ochunk");
    let c_q = device.zeros::<bf16>(KH * LANES * DIM).expect("cq");
    let c_k = device.zeros::<bf16>(KH * LANES * DIM).expect("ck");
    let c_u = device.zeros::<bf16>(VH * LANES * DIM).expect("cu");
    let c_w = device.zeros::<bf16>(VH * LANES * DIM).expect("cw");
    let c_p = device.zeros::<bf16>(VH * LANES * CHUNK).expect("cp");
    let c_cum = device.zeros::<f32>(VH * LANES).expect("ccum");
    run_graph(&device, |rec| {
        rec_family.gates(
            rec,
            shape,
            GateBuffers {
                betas: g_betas.buffer(),
                decays: g_decays.buffer(),
                beta: beta_dev.buffer(),
                alpha: alpha_dev.buffer(),
                decay: decay_dev.buffer(),
                bias: bias_dev.buffer(),
            },
        )?;
        rec_family.chunk(
            rec,
            shape,
            CHUNK,
            ChunkBuffers {
                queries: c_q.bf16_buffer(),
                keys: c_k.bf16_buffer(),
                u: c_u.bf16_buffer(),
                w: c_w.bf16_buffer(),
                p: c_p.bf16_buffer(),
                cumulative: c_cum.buffer(),
                qkv: qkv_dev.buffer(),
                betas: g_betas.buffer(),
                decays: g_decays.buffer(),
                state: StateBuffer::F32(st_f.buffer()),
                output: out_chunk.buffer(),
                metadata: meta_dev.buffer(),
            },
        )
    })
    .expect("chunk with zero decay");
    let got_out = device.read(&out_chunk).expect("read out_chunk");
    let got_state = device.read(&st_f).expect("read st_f");
    assert!(
        got_out.iter().all(|v| v.is_finite()),
        "non-finite chunk output"
    );
    assert!(
        got_state.iter().all(|v| v.is_finite()),
        "non-finite chunk state"
    );
    assert_close(&got_out, &ref_scan, ZERO_DECAY_TOL, "chunk_zero_decay");
}
