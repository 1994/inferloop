use crate::aot::kernels;
use crate::aot::ops::pack_parameters;
use crate::aot::runtime::{Allocation, Device, bf16};
use crate::contract::buffer::FloatBuffer;
use crate::contract::kernels::{
    ChunkBf16Buffers, ChunkBuffers, ConvBf16Buffers, ConvBuffers, DeltaBuffers,
    DeltaScanBf16Buffers, FusedConvBf16Buffers, FusedConvBuffers, FusedDeltaBuffers,
    GateBf16Buffers, GateBuffers, PoolDeltaBf16Buffers, PoolDeltaBuffers, PreparedDeltaBuffers,
    RaggedConvBf16Buffers, RaggedConvBuffers, RaggedDeltaBf16Buffers, RaggedDeltaBuffers,
    Recurrent, RecurrentPool,
};
use crate::contract::plan::{
    ConvKernel, DeltaKernel, DeltaStepPlan, PoolConvPlan, PoolDeltaPlan, RaggedConvPlan,
    RaggedDeltaPlan, RecurrentShape,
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
    // More rows than one thread covers, a skipped first row and one row past the active count.
    const LANES: usize = 20;
    const ACTIVE: usize = LANES - 1;
    let rec_family = &kernels(0).recurrent;
    let h_devs = verify_conv_ckpt(device, channels, w_dev, w_host);
    let mut ref_hist = [
        device.read(&h_devs[0]).expect("h0"),
        device.read(&h_devs[1]).expect("h1"),
        device.read(&h_devs[2]).expect("h2"),
    ];
    let lanes = LANES;
    let x_pref: Vec<f32> = (0..lanes * channels)
        .map(|i| idx_f32(i % 97).mul_add(0.04, -0.3))
        .collect();
    let x_pref_dev = device.upload(x_pref.clone()).expect("xp");
    let out_pref = device.zeros::<f32>(lanes * channels).expect("op");
    let meta_pref = device
        .upload(vec![
            0i32,
            i32::try_from(ACTIVE).expect("active rows"),
            -1,
            0,
        ])
        .expect("mp");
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
    for lane in 1..ACTIVE {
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
    let ch = 8usize;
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
) -> FloatBuffer<'a> {
    if bf16_state {
        FloatBuffer::Bf16(b_alloc.bf16_buffer())
    } else {
        FloatBuffer::F32(f_alloc.buffer())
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
    const CHUNK: usize = 8;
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
                boundary: None,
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
                boundary: None,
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
    (got_out, got_state, counts): (&[f32], &[f32], &[i32]),
    (slots, lanes, kh, vh, dim): (usize, usize, usize, usize, usize),
) {
    let qkv_stride = 2 * kh + vh;
    let mut ref_state = vec![0.0f32; slots * vh * dim * dim];
    let mut ref_out = vec![0.0f32; slots * lanes * vh * dim];
    // Verification reads the state without writing it; the commit then folds each slot's
    // accepted lanes, stopping at its count or its first masked lane.
    let mut ref_commit = vec![0.0f32; slots * vh * dim * dim];
    for (slot, &count) in counts.iter().enumerate().take(slots) {
        let slot_off = slot * vh * dim * dim;
        let accepted = usize::try_from(count).expect("non-negative count");
        let mut committing = true;
        for lane in 0..lanes {
            let row = slot * lanes + lane;
            if meta_host[row * META_FIELDS + 2] < 0 {
                committing = false;
                continue;
            }
            if committing && lane < accepted {
                let base = row * qkv_stride;
                for head in 0..vh {
                    let _ = scalar_delta_token(
                        &mut ref_commit[slot_off..slot_off + vh * dim * dim],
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
                            &qkv_host
                                [(base + 2 * kh + head) * dim..(base + 2 * kh + head + 1) * dim],
                        ),
                        dim,
                    );
                }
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
    assert_close(got_state, &ref_commit, TOL_F32, "delta_commit_pool");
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
            state: FloatBuffer::F32(state_dev.buffer()),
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
        (
            &device.read(&out_dev).expect("read pout"),
            &device.read(&state_dev).expect("read pool state"),
            &[2, 1],
        ),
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
            FloatBuffer::F32(snap_dev.buffer()),
            DeltaBuffers {
                state: FloatBuffer::F32(state_dev.buffer()),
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
            state: FloatBuffer::F32(state_dev.buffer()),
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
                state: FloatBuffer::F32(st_f.buffer()),
                boundary: None,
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

#[test]
#[ignore = "cuda-device: requires an NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn bf16_conv_and_delta_match_scalar_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let rec = &kernels(0).recurrent;
    let pool = &kernels(0).recurrent_pool;
    let (channels, lanes) = (16usize, 3usize);
    let m3: Vec<i32> = [0, 1, 2].into_iter().flat_map(|p| [p, 1, p, 0]).collect();
    let m3_dev = device.upload(m3).expect("m3");
    check_bf16_conv_and_verify(
        &device,
        rec.as_ref(),
        pool.as_ref(),
        (channels, lanes),
        &m3_dev,
    );
    check_bf16_delta_staged(&device, pool.as_ref(), lanes, &m3_dev);
    check_bf16_chunk_vs_scan(&device, rec.as_ref());
}

fn check_bf16_conv_and_verify(
    device: &Device,
    rec: &dyn Recurrent,
    pool: &dyn RecurrentPool,
    (channels, lanes): (usize, usize),
    m3_dev: &Allocation<i32>,
) {
    let h0_f: Vec<f32> = (0..channels).map(|i| idx_f32(i) * 0.04).collect();
    let h1_f: Vec<f32> = (0..channels)
        .map(|i| idx_f32(i).mul_add(0.02, -0.05))
        .collect();
    let h2_f: Vec<f32> = (0..channels)
        .map(|i| idx_f32(i).mul_add(-0.03, 0.08))
        .collect();
    let w_f: Vec<f32> = (0..channels * 4)
        .map(|i| (idx_f32(i % 13) - 6.0) * 0.05)
        .collect();
    let x_bf16: Vec<bf16> = (0..channels)
        .map(|i| bf16::from_f32((idx_f32(i) - 7.5) * 0.1))
        .collect();
    let x_f32: Vec<f32> = x_bf16.iter().map(|v| v.to_f32()).collect();
    let mut ref_hist = [h0_f.clone(), h1_f.clone(), h2_f.clone()];
    let ref_step = scalar_conv_step(&mut ref_hist, &x_f32, &w_f, true);
    let h0 = device.upload(h0_f.clone()).expect("h0");
    let h1 = device.upload(h1_f.clone()).expect("h1");
    let h2 = device.upload(h2_f.clone()).expect("h2");
    let c0 = device.zeros::<f32>(channels).expect("c0");
    let c1 = device.zeros::<f32>(channels).expect("c1");
    let c2 = device.zeros::<f32>(channels).expect("c2");
    let w_buf = device.upload(w_f.clone()).expect("w");
    let x_buf = device.upload(x_bf16).expect("x");
    let out = device.zeros::<bf16>(channels).expect("out");
    let meta = device.upload(vec![0i32, 1, 0, 0]).expect("meta");
    run_graph(device, |scope| {
        rec.conv_checkpoint_bf16(
            scope,
            channels,
            [c0.buffer(), c1.buffer(), c2.buffer()],
            ConvBf16Buffers {
                output: out.bf16_buffer(),
                history: [h0.buffer(), h1.buffer(), h2.buffer()],
                input: x_buf.bf16_buffer(),
                weight: w_buf.buffer(),
                metadata: meta.buffer(),
            },
        )
    })
    .expect("conv_checkpoint_bf16");
    let got_step: Vec<f32> = device
        .read(&out)
        .expect("read out")
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    assert_close(&got_step, &ref_step, TOL_BF16, "conv_checkpoint_bf16");
    assert_close(&device.read(&h0).expect("h0"), &ref_hist[0], TOL_F32, "h0");
    assert_close(&device.read(&c2).expect("c2"), &ref_hist[2], TOL_F32, "c2");
    check_bf16_conv_verify_lanes(
        device,
        rec,
        pool,
        (channels, lanes),
        ([h0_f, h1_f, h2_f], w_f),
        (&w_buf, m3_dev),
    );
}

fn check_bf16_conv_verify_lanes(
    device: &Device,
    rec: &dyn Recurrent,
    pool: &dyn RecurrentPool,
    (channels, lanes): (usize, usize),
    ([h0_f, h1_f, h2_f], w_f): ([Vec<f32>; 3], Vec<f32>),
    (w_buf, m3_dev): (&Allocation<f32>, &Allocation<i32>),
) {
    let verify_in_bf16: Vec<bf16> = (0..lanes * channels)
        .map(|i| bf16::from_f32((idx_f32(i % 19) - 9.0) * 0.08))
        .collect();
    let verify_in_f32: Vec<f32> = verify_in_bf16.iter().map(|v| v.to_f32()).collect();
    let verify_in = device.upload(verify_in_bf16).expect("verify_in");
    let out3 = device.zeros::<bf16>(lanes * channels).expect("out3");
    let staged = device.zeros::<f32>(lanes * channels).expect("staged");
    let h0v = device.upload(h0_f.clone()).expect("h0v");
    let h1v = device.upload(h1_f.clone()).expect("h1v");
    let h2v = device.upload(h2_f.clone()).expect("h2v");
    let mut staged_ok = false;
    run_graph(device, |scope| {
        staged_ok = rec.conv_verify_staged_bf16(
            scope,
            ConvKernel::Verify {
                slots: 1,
                lanes,
                fields: META_FIELDS,
                fused: true,
            },
            channels,
            ConvBf16Buffers {
                output: out3.bf16_buffer(),
                history: [h0v.buffer(), h1v.buffer(), h2v.buffer()],
                input: verify_in.bf16_buffer(),
                weight: w_buf.buffer(),
                metadata: m3_dev.buffer(),
            },
            staged.buffer(),
        )?;
        Ok(())
    })
    .expect("conv_verify_staged_bf16");
    assert!(staged_ok, "expected gdn_conv_verify_lanes_bf16");
    let mut ref_vh = [h0_f, h1_f, h2_f];
    let mut ref_v = Vec::new();
    for lane in 0..lanes {
        ref_v.extend(scalar_conv_step(
            &mut ref_vh,
            &verify_in_f32[lane * channels..(lane + 1) * channels],
            &w_f,
            true,
        ));
    }
    let got_v: Vec<f32> = device
        .read(&out3)
        .expect("read out3")
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    assert_close(&got_v, &ref_v, TOL_BF16, "conv_verify_staged_bf16");
    assert_close(
        &device.read(&staged).expect("read staged"),
        &verify_in_f32,
        TOL_F32,
        "conv_verify_staged_bf16_staging",
    );
    let o0 = device.zeros::<bf16>(channels).expect("o0");
    let o1 = device.zeros::<bf16>(channels).expect("o1");
    let o2 = device.zeros::<bf16>(channels).expect("o2");
    run_graph(device, |scope| {
        pool.conv_verify_fused_bf16(
            scope,
            channels,
            [o0.bf16_buffer(), o1.bf16_buffer(), o2.bf16_buffer()],
            FusedConvBf16Buffers {
                history: [h0v.buffer(), h1v.buffer(), h2v.buffer()],
                inputs: [
                    verify_in.bf16_buffer().slice(0..channels)?,
                    verify_in.bf16_buffer().slice(channels..2 * channels)?,
                    verify_in.bf16_buffer().slice(2 * channels..3 * channels)?,
                ],
                weight: w_buf.buffer(),
                metadata: [
                    m3_dev.buffer().slice(0..META_FIELDS)?,
                    m3_dev.buffer().slice(META_FIELDS..2 * META_FIELDS)?,
                    m3_dev.buffer().slice(2 * META_FIELDS..3 * META_FIELDS)?,
                ],
            },
        )
    })
    .expect("conv_verify_fused_bf16");
    for (lane, buf) in [o0, o1, o2].iter().enumerate() {
        let got_l: Vec<f32> = device
            .read(buf)
            .expect("read o")
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        assert_close(
            &got_l,
            &ref_v[lane * channels..(lane + 1) * channels],
            TOL_BF16,
            "conv_verify_fused_bf16",
        );
    }
}

fn bf16_pattern(n: usize, modulus: usize, offset: f32, scale: f32) -> Vec<bf16> {
    (0..n)
        .map(|i| bf16::from_f32((idx_f32(i % modulus) - offset) * scale))
        .collect()
}

fn bf16_to_f32(xs: &[bf16]) -> Vec<f32> {
    xs.iter().map(|v| v.to_f32()).collect()
}

fn assert_delta_staged_matches_scalar(
    device: &Device,
    (kh, vh, dim, lanes): (usize, usize, usize, usize),
    (mut ref_st, decay_h, bias_h): (Vec<f32>, Vec<f32>, Vec<f32>),
    (qkv_f, beta_f, alpha_f): (&[f32], &[f32], &[f32]),
    (d_out, sq): (&Allocation<bf16>, &Allocation<f32>),
) {
    let qkv_len = (2 * kh + vh) * dim;
    let mut ref_d = vec![0.0f32; lanes * vh * dim];
    for lane in 0..lanes {
        for head in 0..vh {
            let b = lane * qkv_len;
            let qkv_t = (
                &qkv_f[b + head * dim..b + (head + 1) * dim],
                &qkv_f[b + (kh + head) * dim..b + (kh + head + 1) * dim],
                &qkv_f[b + (2 * kh + head) * dim..b + (2 * kh + head + 1) * dim],
            );
            let gp = (
                beta_f[lane * vh + head],
                alpha_f[lane * vh + head],
                decay_h[head],
                bias_h[head],
            );
            let dst = (lane * vh + head) * dim;
            ref_d[dst..dst + dim].copy_from_slice(&scalar_delta_token(
                &mut ref_st,
                head,
                gp,
                qkv_t,
                dim,
            ));
        }
    }
    assert_close(
        &bf16_to_f32(&device.read(d_out).expect("read d_out")),
        &ref_d,
        TOL_BF16,
        "delta_verify_pool_staged_bf16",
    );
    assert_close(&device.read(sq).expect("sq"), qkv_f, TOL_F32, "staged_qkv");
}

fn check_bf16_delta_staged(
    device: &Device,
    pool: &dyn RecurrentPool,
    lanes: usize,
    m3_dev: &Allocation<i32>,
) {
    let (kh, vh, dim) = (2usize, 2usize, 128usize);
    let qkv_len = (2 * kh + vh) * dim;
    let st_init: Vec<f32> = (0..vh * dim * dim)
        .map(|i| (idx_f32(i % 29) - 14.0) * 0.005)
        .collect();
    let (decay_h, bias_h) = (vec![-0.5f32, -0.3], vec![0.1f32, -0.2]);
    let qkv_h = bf16_pattern(lanes * qkv_len, 23, 11.0, 0.08);
    let beta_h = bf16_pattern(lanes * vh, 7, 3.0, 0.25);
    let alpha_h = bf16_pattern(lanes * vh, 5, 2.0, 0.3);
    let (qkv_f, beta_f, alpha_f) = (
        bf16_to_f32(&qkv_h),
        bf16_to_f32(&beta_h),
        bf16_to_f32(&alpha_h),
    );
    let qkv_dev = device.upload(qkv_h).expect("qkv_dev");
    let beta_dev = device.upload(beta_h).expect("beta_dev");
    let alpha_dev = device.upload(alpha_h).expect("alpha_dev");
    let decay_dev = device.upload(decay_h.clone()).expect("decay_dev");
    let bias_dev = device.upload(bias_h.clone()).expect("bias_dev");
    let params_dev = device.zeros::<f32>(2 * vh).expect("params");
    pack_parameters(
        device,
        params_dev.buffer(),
        decay_dev.buffer(),
        bias_dev.buffer(),
    )
    .expect("pack");
    let st_dev = device.upload(st_init.clone()).expect("st_dev");
    let d_out = device.zeros::<bf16>(lanes * vh * dim).expect("d_out");
    let sq = device.zeros::<f32>(lanes * qkv_len).expect("sq");
    let sb = device.zeros::<f32>(lanes * vh).expect("sb");
    let sa = device.zeros::<f32>(lanes * vh).expect("sa");
    let plan = PoolDeltaPlan {
        key_heads: kh,
        value_heads: vh,
        key_run: 1,
        dim,
        block: dim,
        slots: 1,
        lanes,
        fields: META_FIELDS,
        fused: true,
    };
    let mut dstaged_ok = false;
    run_graph(device, |scope| {
        dstaged_ok = pool.delta_verify_pool_staged_bf16(
            scope,
            &plan,
            d_out.bf16_buffer(),
            PoolDeltaBf16Buffers {
                state: FloatBuffer::F32(st_dev.buffer()),
                qkv: qkv_dev.bf16_buffer(),
                beta: beta_dev.bf16_buffer(),
                alpha: alpha_dev.bf16_buffer(),
                parameters: params_dev.buffer(),
                metadata: m3_dev.buffer(),
            },
            [sq.buffer(), sb.buffer(), sa.buffer()],
        )?;
        Ok(())
    })
    .expect("delta_verify_pool_staged_bf16");
    assert!(dstaged_ok, "expected gdn_delta_verify_lanes_f32_act_bf16");
    assert_delta_staged_matches_scalar(
        device,
        (kh, vh, dim, lanes),
        (st_init, decay_h, bias_h),
        (&qkv_f, &beta_f, &alpha_f),
        (&d_out, &sq),
    );
}

fn check_bf16_chunk_vs_scan(device: &Device, rec: &dyn Recurrent) {
    let (kh, vh, dim, chunk) = (2usize, 2usize, 128usize, 64usize);
    let qkv_len = (2 * kh + vh) * dim;
    let st_init: Vec<f32> = (0..vh * dim * dim)
        .map(|i| (idx_f32(i % 29) - 14.0) * 0.005)
        .collect();
    let decay_dev = device.upload(vec![-0.5f32, -0.3]).expect("decay");
    let bias_dev = device.upload(vec![0.1f32, -0.2]).expect("bias");
    let c_qkv = device
        .upload(bf16_pattern(chunk * qkv_len, 17, 8.0, 0.05))
        .expect("c_qkv");
    let c_beta = device
        .upload(bf16_pattern(chunk * vh, 7, 3.0, 0.2))
        .expect("c_beta");
    let c_alpha = device
        .upload(bf16_pattern(chunk * vh, 5, 2.0, 0.2))
        .expect("c_alpha");
    let chunk_meta = device
        .upload(vec![0i32, i32::try_from(chunk).expect("lanes"), 0, 0])
        .expect("meta");
    let c_shape = RecurrentShape {
        key_heads: kh,
        value_heads: vh,
        key_run: 1,
        dim,
        lanes: chunk,
    };
    let st_chunk = device.upload(st_init.clone()).expect("st_chunk");
    let st_scan = device.upload(st_init).expect("st_scan");
    let g_b = device.zeros::<f32>(chunk * vh).expect("gb");
    let g_d = device.zeros::<f32>(chunk * vh).expect("gd");
    let ccum = device.zeros::<f32>(vh * chunk).expect("ccum");
    let cq = device.zeros::<bf16>(kh * chunk * dim).expect("cq");
    let ck = device.zeros::<bf16>(kh * chunk * dim).expect("ck");
    let cu = device.zeros::<bf16>(vh * chunk * dim).expect("cu");
    let cw = device.zeros::<bf16>(vh * chunk * dim).expect("cw");
    let cp = device.zeros::<bf16>(vh * chunk * chunk).expect("cp");
    let c_scr = device.zeros::<f32>(vh * chunk * dim).expect("c_scr");
    let s_scr = device.zeros::<f32>(vh * chunk * dim).expect("s_scr");
    let c_out = device.zeros::<bf16>(vh * chunk * dim).expect("c_out");
    let s_out = device.zeros::<bf16>(vh * chunk * dim).expect("s_out");
    run_graph(device, |scope| {
        rec.gates_bf16(
            scope,
            c_shape,
            GateBf16Buffers {
                betas: g_b.buffer(),
                decays: g_d.buffer(),
                beta: c_beta.bf16_buffer(),
                alpha: c_alpha.bf16_buffer(),
                decay: decay_dev.buffer(),
                bias: bias_dev.buffer(),
            },
        )?;
        rec.chunk_bf16(
            scope,
            c_shape,
            chunk,
            ChunkBf16Buffers {
                queries: cq.bf16_buffer(),
                keys: ck.bf16_buffer(),
                u: cu.bf16_buffer(),
                w: cw.bf16_buffer(),
                p: cp.bf16_buffer(),
                cumulative: ccum.buffer(),
                qkv: c_qkv.bf16_buffer(),
                betas: g_b.buffer(),
                decays: g_d.buffer(),
                state: FloatBuffer::F32(st_chunk.buffer()),
                boundary: None,
                output: c_scr.buffer(),
                metadata: chunk_meta.buffer(),
            },
        )?;
        rec.transpose_bf16(scope, c_shape, c_out.bf16_buffer(), c_scr.buffer())?;
        rec.delta_bf16(
            scope,
            DeltaKernel::Scan,
            c_shape,
            dim,
            DeltaScanBf16Buffers {
                state: FloatBuffer::F32(st_scan.buffer()),
                output: s_scr.buffer(),
                qkv: c_qkv.bf16_buffer(),
                beta: c_beta.bf16_buffer(),
                alpha: c_alpha.bf16_buffer(),
                decay: decay_dev.buffer(),
                bias: bias_dev.buffer(),
                metadata: chunk_meta.buffer(),
            },
        )?;
        rec.transpose_bf16(scope, c_shape, s_out.bf16_buffer(), s_scr.buffer())
    })
    .expect("chunk_and_scan_bf16");
    let c_host = bf16_to_f32(&device.read(&c_out).expect("read c_out"));
    let s_host = bf16_to_f32(&device.read(&s_out).expect("read s_out"));
    assert_close(&c_host, &s_host, TOL_BF16, "chunk_bf16_vs_scan_bf16");
}

const RAGGED_ROLE_PREFILL: i32 = 0;
const RAGGED_ROLE_DECODE: i32 = 1;
const RAGGED_ROLE_VERIFY: i32 = 2;
const RAGGED_TEST_ROWS: usize = 12;
const RAGGED_TEST_SLOTS: usize = 5;
const RAGGED_TEST_MAX_SEGS: usize = 4;

struct RaggedFixture {
    header: Allocation<i32>,
    row_meta: Allocation<i32>,
    batch_info: Allocation<i32>,
    /// `(slot, q_start, q_len, role)` for each active segment.
    segments: [(usize, usize, usize, i32); 3],
}

fn upload_ragged_fixture(device: &Device) -> RaggedFixture {
    // Active segments: Prefill(slot=3, rows 0..4), Decode(slot=0, row 4..5), Verify(slot=2, rows 5..8).
    // Slots 1 and 4 are untouched; rows 8..12 are inactive tail.
    let segments = [
        (3usize, 0usize, 4usize, RAGGED_ROLE_PREFILL),
        (0usize, 4usize, 1usize, RAGGED_ROLE_DECODE),
        (2usize, 5usize, 3usize, RAGGED_ROLE_VERIFY),
    ];
    let header = device.upload(vec![0i32, 3, 12, 8]).expect("header");
    let mut row_meta = [0i32, -1, -1, -1].repeat(RAGGED_TEST_ROWS);
    let mut batch_info = vec![0i32; RAGGED_TEST_MAX_SEGS * META_FIELDS];
    for (seg_idx, &(slot, q_start, q_len, role)) in segments.iter().enumerate() {
        let b = seg_idx * META_FIELDS;
        batch_info[b] = i32::try_from(q_start).expect("q_start");
        batch_info[b + 1] = i32::try_from(q_len).expect("q_len");
        batch_info[b + 2] = i32::try_from(q_len + 4).expect("kv_len");
        batch_info[b + 3] = i32::try_from(slot).expect("slot");
        for offset in 0..q_len {
            let m = (q_start + offset) * META_FIELDS;
            row_meta[m] = i32::try_from(q_start + offset + 1).expect("tok");
            row_meta[m + 1] = i32::try_from(slot).expect("slot");
            row_meta[m + 2] = i32::try_from(offset + 2).expect("pos");
            row_meta[m + 3] = role;
        }
    }
    RaggedFixture {
        header,
        row_meta: device.upload(row_meta).expect("row_meta"),
        batch_info: device.upload(batch_info).expect("batch_info"),
        segments,
    }
}

fn check_conv_ragged_case(device: &Device, fixture: &RaggedFixture, use_bf16: bool) {
    const CHANNELS: usize = 16;
    let rec = &*kernels(0).recurrent;
    let init_hist: [Vec<f32>; 3] = [
        (0..RAGGED_TEST_SLOTS * CHANNELS)
            .map(|i| idx_f32(i).mul_add(0.03, -0.4))
            .collect(),
        (0..RAGGED_TEST_SLOTS * CHANNELS)
            .map(|i| idx_f32(i).mul_add(0.02, 0.1))
            .collect(),
        (0..RAGGED_TEST_SLOTS * CHANNELS)
            .map(|i| idx_f32(i).mul_add(-0.025, 0.3))
            .collect(),
    ];
    let weights_host: Vec<f32> = (0..CHANNELS * 4)
        .map(|i| idx_f32(i % 13).mul_add(0.05, -0.25))
        .collect();
    let input_raw: Vec<f32> = (0..RAGGED_TEST_ROWS * CHANNELS)
        .map(|i| idx_f32(i % 19).mul_add(0.07, -0.6))
        .collect();
    let input_ref: Vec<f32> = if use_bf16 {
        input_raw
            .iter()
            .map(|&v| bf16::from_f32(v).to_f32())
            .collect()
    } else {
        input_raw.clone()
    };

    let h0 = device.upload(init_hist[0].clone()).expect("h0");
    let h1 = device.upload(init_hist[1].clone()).expect("h1");
    let h2 = device.upload(init_hist[2].clone()).expect("h2");
    let weight_dev = device.upload(weights_host.clone()).expect("weight");
    let plan = RaggedConvPlan {
        channels: CHANNELS,
        rows: RAGGED_TEST_ROWS,
        slots: RAGGED_TEST_SLOTS,
        max_segments: RAGGED_TEST_MAX_SEGS,
    };

    let actual_out = launch_conv_ragged(
        device,
        rec,
        &plan,
        fixture,
        (&h0, &h1, &h2, &weight_dev),
        &input_raw,
        use_bf16,
    );
    verify_conv_ragged_result(
        fixture,
        CHANNELS,
        (&init_hist, &weights_host, &input_ref),
        &actual_out,
        (
            &device.read(&h0).expect("read h0"),
            &device.read(&h1).expect("read h1"),
            &device.read(&h2).expect("read h2"),
        ),
        use_bf16,
    );
}

fn launch_conv_ragged(
    device: &Device,
    rec: &dyn Recurrent,
    plan: &RaggedConvPlan,
    fixture: &RaggedFixture,
    (h0, h1, h2, weight_dev): (
        &Allocation<f32>,
        &Allocation<f32>,
        &Allocation<f32>,
        &Allocation<f32>,
    ),
    input_raw: &[f32],
    use_bf16: bool,
) -> Vec<f32> {
    let total = plan.rows * plan.channels;
    if use_bf16 {
        let in_bf16 = device
            .upload(
                input_raw
                    .iter()
                    .copied()
                    .map(bf16::from_f32)
                    .collect::<Vec<_>>(),
            )
            .expect("in_bf16");
        let out_bf16 = device
            .upload(vec![bf16::from_f32(-9.0); total])
            .expect("out_bf16");
        run_graph(device, |scope| {
            rec.conv_ragged_bf16(
                scope,
                plan,
                &RaggedConvBf16Buffers {
                    output: out_bf16.bf16_buffer(),
                    history: [h0.buffer(), h1.buffer(), h2.buffer()],
                    input: in_bf16.bf16_buffer(),
                    weight: weight_dev.buffer(),
                    header: fixture.header.buffer(),
                    row_meta: fixture.row_meta.buffer(),
                    batch_info: fixture.batch_info.buffer(),
                },
            )
        })
        .expect("conv_ragged_bf16");
        bf16_to_f32(&device.read(&out_bf16).expect("read out_bf16"))
    } else {
        let in_f32 = device.upload(input_raw.to_vec()).expect("in_f32");
        let out_f32 = device.upload(vec![-9.0f32; total]).expect("out_f32");
        run_graph(device, |scope| {
            rec.conv_ragged(
                scope,
                plan,
                &RaggedConvBuffers {
                    output: out_f32.buffer(),
                    history: [h0.buffer(), h1.buffer(), h2.buffer()],
                    input: in_f32.buffer(),
                    weight: weight_dev.buffer(),
                    header: fixture.header.buffer(),
                    row_meta: fixture.row_meta.buffer(),
                    batch_info: fixture.batch_info.buffer(),
                },
            )
        })
        .expect("conv_ragged");
        device.read(&out_f32).expect("read out_f32")
    }
}

fn verify_conv_ragged_result(
    fixture: &RaggedFixture,
    channels: usize,
    (init_hist, weights, input_ref): (&[Vec<f32>; 3], &[f32], &[f32]),
    actual_out: &[f32],
    (got_h0, got_h1, got_h2): (&[f32], &[f32], &[f32]),
    use_bf16: bool,
) {
    let mut want_out = vec![0.0f32; RAGGED_TEST_ROWS * channels];
    let mut want_hist = init_hist.clone();
    for &(slot, q_start, q_len, role) in &fixture.segments {
        let span = slot * channels..(slot + 1) * channels;
        let mut ring = [
            init_hist[0][span.clone()].to_vec(),
            init_hist[1][span.clone()].to_vec(),
            init_hist[2][span.clone()].to_vec(),
        ];
        for offset in 0..q_len {
            let row = q_start + offset;
            let row_span = row * channels..(row + 1) * channels;
            let step_out = scalar_conv_step(&mut ring, &input_ref[row_span.clone()], weights, true);
            want_out[row_span].copy_from_slice(&step_out);
        }
        if role != RAGGED_ROLE_VERIFY {
            want_hist[0][span.clone()].copy_from_slice(&ring[0]);
            want_hist[1][span.clone()].copy_from_slice(&ring[1]);
            want_hist[2][span].copy_from_slice(&ring[2]);
        }
    }
    let tol = if use_bf16 { TOL_BF16 } else { TOL_F32 };
    assert_close(actual_out, &want_out, tol, "conv_ragged output");
    assert_close(got_h0, &want_hist[0], TOL_F32, "conv_ragged h0");
    assert_close(got_h1, &want_hist[1], TOL_F32, "conv_ragged h1");
    assert_close(got_h2, &want_hist[2], TOL_F32, "conv_ragged h2");
    for row in 8..RAGGED_TEST_ROWS {
        assert!(
            actual_out[row * channels..(row + 1) * channels]
                .iter()
                .all(|&v| v == 0.0),
            "inactive conv tail row {row} must be zero"
        );
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_conv_ragged_matches_reference() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let fixture = upload_ragged_fixture(&device);
    check_conv_ragged_case(&device, &fixture, false);
    check_conv_ragged_case(&device, &fixture, true);
}

fn check_delta_ragged_case(
    device: &Device,
    fixture: &RaggedFixture,
    use_bf16_act: bool,
    use_bf16_state: bool,
) {
    const KH: usize = 2;
    const VH: usize = 4;
    const KEY_RUN: usize = 2;
    const DIM: usize = 64;
    let rec = &*kernels(0).recurrent;
    let qkv_stride = 2 * KH + VH;
    let state_elems = RAGGED_TEST_SLOTS * VH * DIM * DIM;
    let qkv_raw: Vec<f32> = (0..RAGGED_TEST_ROWS * qkv_stride * DIM)
        .map(|i| idx_f32(i % 23).mul_add(0.04, -0.44))
        .collect();
    let beta_raw: Vec<f32> = (0..RAGGED_TEST_ROWS * VH)
        .map(|i| idx_f32(i % 11).mul_add(0.15, -0.75))
        .collect();
    let alpha_raw: Vec<f32> = (0..RAGGED_TEST_ROWS * VH)
        .map(|i| idx_f32(i % 9).mul_add(0.12, -0.5))
        .collect();
    let decay_host: Vec<f32> = (0..VH).map(|i| idx_f32(i).mul_add(0.2, -1.2)).collect();
    let bias_host: Vec<f32> = (0..VH).map(|i| idx_f32(i).mul_add(0.08, -0.1)).collect();
    let init_state_raw: Vec<f32> = (0..state_elems)
        .map(|i| idx_f32(i % 17).mul_add(0.015, -0.12))
        .collect();

    let round_act = |vals: &[f32]| -> Vec<f32> {
        if use_bf16_act {
            vals.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
        } else {
            vals.to_vec()
        }
    };
    let init_state_ref: Vec<f32> = if use_bf16_state {
        init_state_raw
            .iter()
            .map(|&v| bf16::from_f32(v).to_f32())
            .collect()
    } else {
        init_state_raw.clone()
    };
    let decay_dev = device.upload(decay_host.clone()).expect("decay");
    let bias_dev = device.upload(bias_host.clone()).expect("bias");
    let plan = RaggedDeltaPlan {
        key_heads: KH,
        value_heads: VH,
        key_run: KEY_RUN,
        dim: DIM,
        rows: RAGGED_TEST_ROWS,
        slots: RAGGED_TEST_SLOTS,
        max_segments: RAGGED_TEST_MAX_SEGS,
    };

    let (actual_out, actual_state) = launch_delta_ragged(
        device,
        rec,
        &plan,
        fixture,
        (&qkv_raw, &beta_raw, &alpha_raw, &init_state_raw),
        (&decay_dev, &bias_dev),
        (use_bf16_act, use_bf16_state),
    );
    verify_delta_ragged_result(
        fixture,
        (KH, VH, KEY_RUN, DIM),
        (
            &round_act(&qkv_raw),
            &round_act(&beta_raw),
            &round_act(&alpha_raw),
        ),
        (&decay_host, &bias_host, &init_state_ref),
        (&actual_out, &actual_state),
        use_bf16_act || use_bf16_state,
    );
}

fn launch_delta_ragged(
    device: &Device,
    rec: &dyn Recurrent,
    plan: &RaggedDeltaPlan,
    fixture: &RaggedFixture,
    (qkv_raw, beta_raw, alpha_raw, init_state): (&[f32], &[f32], &[f32], &[f32]),
    (decay_dev, bias_dev): (&Allocation<f32>, &Allocation<f32>),
    (use_bf16_act, use_bf16_state): (bool, bool),
) -> (Vec<f32>, Vec<f32>) {
    let out_elems = plan.rows * plan.value_heads * plan.dim;
    let state_f32 = device.upload(init_state.to_vec()).expect("st_f32");
    let state_bf16 = device
        .upload(
            init_state
                .iter()
                .copied()
                .map(bf16::from_f32)
                .collect::<Vec<_>>(),
        )
        .expect("st_bf16");
    let state_buf = if use_bf16_state {
        FloatBuffer::Bf16(state_bf16.bf16_buffer())
    } else {
        FloatBuffer::F32(state_f32.buffer())
    };
    let actual_out = if use_bf16_act {
        let to_bf16 =
            |vals: &[f32]| -> Vec<bf16> { vals.iter().copied().map(bf16::from_f32).collect() };
        let qkv_dev = device.upload(to_bf16(qkv_raw)).expect("qkv");
        let beta_dev = device.upload(to_bf16(beta_raw)).expect("beta");
        let alpha_dev = device.upload(to_bf16(alpha_raw)).expect("alpha");
        let out_dev = device
            .upload(vec![bf16::from_f32(-9.0); out_elems])
            .expect("out");
        run_graph(device, |scope| {
            rec.delta_ragged_bf16(
                scope,
                plan,
                &RaggedDeltaBf16Buffers {
                    out: out_dev.bf16_buffer(),
                    state: state_buf,
                    qkv: qkv_dev.bf16_buffer(),
                    beta: beta_dev.bf16_buffer(),
                    alpha: alpha_dev.bf16_buffer(),
                    decay: decay_dev.buffer(),
                    bias: bias_dev.buffer(),
                    header: fixture.header.buffer(),
                    row_meta: fixture.row_meta.buffer(),
                    batch_info: fixture.batch_info.buffer(),
                    chunks: None,
                },
            )
        })
        .expect("delta_ragged_bf16");
        bf16_to_f32(&device.read(&out_dev).expect("read out"))
    } else {
        let qkv_dev = device.upload(qkv_raw.to_vec()).expect("qkv");
        let beta_dev = device.upload(beta_raw.to_vec()).expect("beta");
        let alpha_dev = device.upload(alpha_raw.to_vec()).expect("alpha");
        let out_dev = device.upload(vec![-9.0f32; out_elems]).expect("out");
        run_graph(device, |scope| {
            rec.delta_ragged(
                scope,
                plan,
                &RaggedDeltaBuffers {
                    out: out_dev.buffer(),
                    state: state_buf,
                    qkv: qkv_dev.buffer(),
                    beta: beta_dev.buffer(),
                    alpha: alpha_dev.buffer(),
                    decay: decay_dev.buffer(),
                    bias: bias_dev.buffer(),
                    header: fixture.header.buffer(),
                    row_meta: fixture.row_meta.buffer(),
                    batch_info: fixture.batch_info.buffer(),
                    chunks: None,
                },
            )
        })
        .expect("delta_ragged");
        device.read(&out_dev).expect("read out")
    };
    let actual_state = if use_bf16_state {
        bf16_to_f32(&device.read(&state_bf16).expect("read st_bf16"))
    } else {
        device.read(&state_f32).expect("read st_f32")
    };
    (actual_out, actual_state)
}

fn verify_delta_ragged_result(
    fixture: &RaggedFixture,
    (kh, vh, key_run, dim): (usize, usize, usize, usize),
    (qkv_ref, beta_ref, alpha_ref): (&[f32], &[f32], &[f32]),
    (decay, bias, init_state): (&[f32], &[f32], &[f32]),
    (actual_out, actual_state): (&[f32], &[f32]),
    loose_tol: bool,
) {
    let qkv_stride = 2 * kh + vh;
    let slot_state_len = vh * dim * dim;
    let mut want_out = vec![0.0f32; RAGGED_TEST_ROWS * vh * dim];
    let mut want_state = init_state.to_vec();
    for &(slot, q_start, q_len, role) in &fixture.segments {
        let st_span = slot * slot_state_len..(slot + 1) * slot_state_len;
        let mut scratch_state = init_state[st_span.clone()].to_vec();
        for offset in 0..q_len {
            let row = q_start + offset;
            let row_base = row * qkv_stride * dim;
            for head in 0..vh {
                let key = (head / key_run) % kh;
                let q_vec = &qkv_ref[row_base + key * dim..row_base + (key + 1) * dim];
                let k_vec = &qkv_ref[row_base + (kh + key) * dim..row_base + (kh + key + 1) * dim];
                let v_vec = &qkv_ref
                    [row_base + (2 * kh + head) * dim..row_base + (2 * kh + head + 1) * dim];
                let p_idx = row * vh + head;
                let head_out = scalar_delta_token(
                    &mut scratch_state,
                    head,
                    (beta_ref[p_idx], alpha_ref[p_idx], decay[head], bias[head]),
                    (q_vec, k_vec, v_vec),
                    dim,
                );
                let out_span = (row * vh + head) * dim..(row * vh + head + 1) * dim;
                want_out[out_span].copy_from_slice(&head_out);
            }
        }
        if role != RAGGED_ROLE_VERIFY {
            want_state[st_span].copy_from_slice(&scratch_state);
        }
    }
    let tol = if loose_tol { TOL_BF16 } else { TOL_F32 };
    assert_close(actual_out, &want_out, tol, "delta_ragged output");
    assert_close(actual_state, &want_state, tol, "delta_ragged state");
    for row in 8..RAGGED_TEST_ROWS {
        let span = row * vh * dim..(row + 1) * vh * dim;
        assert!(
            actual_out[span].iter().all(|&v| v == 0.0),
            "inactive delta tail row {row} must be zero"
        );
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_delta_ragged_matches_reference() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let fixture = upload_ragged_fixture(&device);
    for use_bf16_act in [false, true] {
        for use_bf16_state in [false, true] {
            check_delta_ragged_case(&device, &fixture, use_bf16_act, use_bf16_state);
        }
    }
}
