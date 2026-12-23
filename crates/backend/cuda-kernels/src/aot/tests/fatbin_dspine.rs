use crate::aot::kernels;
use crate::aot::runtime::{Allocation, Device, bf16, f8e4m3fn};
use crate::contract::draft::{
    DraftCandBase, DraftCausalWalk, DraftFactorScores, DraftGatedMsg, DraftGatherExactPred,
    DraftL2ScaleNorm, DraftPlainRmsNorm, DraftPreparePred, DraftPrepareRead, DraftProjection,
    DraftRefineScores, DraftRmsResidual, DraftWeight,
};
use crate::contract::recording::Recording;
use infer_core::Result;

const TOL: f32 = 1e-3;
/// MMA projections convert F32 activations to BF16 in SMEM before tensor-core accumulation,
/// matching `fatbin_wave2::COARSE_TOL`.
const MMA_COARSE_TOL: f32 = 5e-3;
const EPS: f32 = 1e-6;
const SLOTS: usize = 2;
const BLOCK: usize = 4;
const STEPS: usize = BLOCK - 1;
const TOP_K: usize = 3;
const HIDDEN: usize = 16;
const TRANSFER: usize = 8;
const MSG_DIM: usize = 12;
const VOCAB: usize = 16;

fn idx_f32(index: usize) -> f32 {
    f32::from(u16::try_from(index).expect("small test index"))
}

fn bf16_vec(values: Vec<f32>) -> (Vec<bf16>, Vec<f32>) {
    let encoded: Vec<bf16> = values.into_iter().map(bf16::from_f32).collect();
    let decoded: Vec<f32> = encoded.iter().map(|&v| f32::from(v)).collect();
    (encoded, decoded)
}

fn bf16_matrix(len: usize, modulus: usize, scale: f32, bias: f32) -> (Vec<bf16>, Vec<f32>) {
    bf16_vec(
        (0..len)
            .map(|i| idx_f32((i * 3 + 1) % modulus).mul_add(scale, bias))
            .collect(),
    )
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

fn l2_scale_ref(rows: &[f32], count: usize, dim: usize, scale_num: f32, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; count * dim];
    for r in 0..count {
        let slice = &rows[r * dim..(r + 1) * dim];
        let norm = slice.iter().map(|v| v * v).sum::<f32>().sqrt();
        let inv = scale_num / (norm + eps);
        for d in 0..dim {
            out[r * dim + d] = slice[d] * inv;
        }
    }
    out
}

fn plain_rms_ref(rows: &[f32], count: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; count * dim];
    for r in 0..count {
        let slice = &rows[r * dim..(r + 1) * dim];
        let mean_sq =
            (slice.iter().map(|v| v * v).sum::<f32>() / idx_f32(dim)).max(f32::MIN_POSITIVE);
        let inv = 1.0 / (mean_sq.sqrt() + eps);
        for d in 0..dim {
            out[r * dim + d] = slice[d] * inv;
        }
    }
    out
}

fn matmul_ref(input: &[f32], weight: &[f32], rows: usize, outs: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * outs];
    for r in 0..rows {
        for o in 0..outs {
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc = input[r * cols + c].mul_add(weight[o * cols + c], acc);
            }
            out[r * outs + o] = acc;
        }
    }
    out
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

struct BridgeWeights {
    cb_f32: Vec<f32>,
    readout_f32: Vec<f32>,
    recv_gate_f32: Vec<f32>,
    pred_gate_f32: Vec<f32>,
    msg_f32: Vec<f32>,
    write_f32: Vec<f32>,
    bias: Vec<f32>,
    d_cb: Allocation<bf16>,
    d_readout: Allocation<bf16>,
    d_recv_gate: Allocation<bf16>,
    d_pred_gate: Allocation<bf16>,
    d_msg_proj: Allocation<bf16>,
    d_write_proj: Allocation<bf16>,
    d_bias: Allocation<f32>,
}

impl BridgeWeights {
    fn upload(device: &Device) -> Self {
        let (cb_bf16, cb_f32) = bf16_matrix(VOCAB * TRANSFER, 17, 0.07, -0.5);
        let (readout_bf16, readout_f32) = bf16_matrix(TRANSFER * HIDDEN, 13, 0.04, -0.2);
        let (recv_gate_bf16, recv_gate_f32) = bf16_matrix(MSG_DIM * TRANSFER, 11, 0.03, -0.15);
        let (pred_gate_bf16, pred_gate_f32) = bf16_matrix(MSG_DIM * TRANSFER, 9, 0.05, -0.2);
        let (msg_bf16, msg_f32) = bf16_matrix(MSG_DIM * TRANSFER, 15, 0.04, -0.25);
        let (write_bf16, write_f32) = bf16_matrix(HIDDEN * MSG_DIM, 17, 0.03, -0.2);
        let bias: Vec<f32> = (0..MSG_DIM)
            .map(|i| idx_f32(i).mul_add(0.02, -0.1))
            .collect();
        Self {
            cb_f32,
            readout_f32,
            recv_gate_f32,
            pred_gate_f32,
            msg_f32,
            write_f32,
            bias: bias.clone(),
            d_cb: device.upload(cb_bf16).expect("cb"),
            d_readout: device.upload(readout_bf16).expect("readout"),
            d_recv_gate: device.upload(recv_gate_bf16).expect("recv_gate"),
            d_pred_gate: device.upload(pred_gate_bf16).expect("pred_gate"),
            d_msg_proj: device.upload(msg_bf16).expect("msg_proj"),
            d_write_proj: device.upload(write_bf16).expect("write_proj"),
            d_bias: device.upload(bias).expect("bias"),
        }
    }
}

fn gated_msg_ref(
    recv_gate: &[f32],
    pred_gate: &[f32],
    msg: &[f32],
    bias: &[f32],
    repeat: usize,
) -> Vec<f32> {
    let rows = SLOTS * STEPS * repeat;
    let mut out = vec![0.0f32; rows * MSG_DIM];
    for s in 0..SLOTS {
        for st in 0..STEPS {
            let rr = s * BLOCK + st + 1;
            for pk in 0..repeat {
                let sr = (s * STEPS + st) * repeat + pk;
                for m in 0..MSG_DIM {
                    let g = sigmoid(
                        recv_gate[rr * MSG_DIM + m] + pred_gate[sr * MSG_DIM + m] + bias[m],
                    );
                    out[sr * MSG_DIM + m] = g * msg[sr * MSG_DIM + m];
                }
            }
        }
    }
    out
}

fn record_recv_features(
    rec: &Recording<'_>,
    bw: &BridgeWeights,
    d_pre: &Allocation<f32>,
    (d_pre_rms, d_pred_feat, d_pred_norm, d_recv_gate): (
        &Allocation<f32>,
        &Allocation<f32>,
        &Allocation<f32>,
        &Allocation<f32>,
    ),
) -> Result<()> {
    let draft = &kernels(0).draft;
    let rows = SLOTS * BLOCK;
    let scale_num = idx_f32(TRANSFER).sqrt();
    draft.plain_rms_norm(
        rec,
        DraftPlainRmsNorm {
            out: d_pre_rms.buffer(),
            input: d_pre.buffer(),
            rows,
            dim: HIDDEN,
            eps: EPS,
        },
    )?;
    draft.project(
        rec,
        DraftWeight::Dense(bw.d_readout.bf16_buffer()),
        DraftProjection {
            out: d_pred_feat.buffer(),
            input: d_pre_rms.buffer(),
            rows,
            columns: HIDDEN,
        },
    )?;
    draft.l2_scale_norm(
        rec,
        DraftL2ScaleNorm {
            out: d_pred_norm.buffer(),
            input: d_pred_feat.buffer(),
            rows,
            dim: TRANSFER,
            scale_num,
            eps: EPS,
        },
    )?;
    draft.project(
        rec,
        DraftWeight::Dense(bw.d_recv_gate.bf16_buffer()),
        DraftProjection {
            out: d_recv_gate.buffer(),
            input: d_pred_norm.buffer(),
            rows,
            columns: TRANSFER,
        },
    )
}

fn record_gate_and_write(
    rec: &Recording<'_>,
    bw: &BridgeWeights,
    (d_pred_in, d_recv_gate): (&Allocation<f32>, &Allocation<f32>),
    (d_pred_gate, d_msg, d_gated, d_write): (
        &Allocation<f32>,
        &Allocation<f32>,
        &Allocation<f32>,
        &Allocation<f32>,
    ),
    repeat: usize,
) -> Result<()> {
    let draft = &kernels(0).draft;
    let rows = SLOTS * STEPS * repeat;
    draft.project(
        rec,
        DraftWeight::Dense(bw.d_pred_gate.bf16_buffer()),
        DraftProjection {
            out: d_pred_gate.buffer(),
            input: d_pred_in.buffer(),
            rows,
            columns: TRANSFER,
        },
    )?;
    draft.project(
        rec,
        DraftWeight::Dense(bw.d_msg_proj.bf16_buffer()),
        DraftProjection {
            out: d_msg.buffer(),
            input: d_pred_in.buffer(),
            rows,
            columns: TRANSFER,
        },
    )?;
    draft.gated_msg(
        rec,
        DraftGatedMsg {
            out: d_gated.buffer(),
            recv_gate: d_recv_gate.buffer(),
            pred_gate: d_pred_gate.buffer(),
            msg: d_msg.buffer(),
            bias: bw.d_bias.buffer(),
            slots: SLOTS,
            steps: STEPS,
            recv_block: BLOCK,
            recv_offset: 1,
            recv_repeat: repeat,
            msg_dim: MSG_DIM,
        },
    )?;
    draft.project(
        rec,
        DraftWeight::Dense(bw.d_write_proj.bf16_buffer()),
        DraftProjection {
            out: d_write.buffer(),
            input: d_gated.buffer(),
            rows,
            columns: MSG_DIM,
        },
    )
}

fn run_injection_graph(
    device: &Device,
    bw: &BridgeWeights,
    d_pre: &Allocation<f32>,
    d_anc: &Allocation<i32>,
    d_out: &Allocation<f32>,
) {
    let draft = &kernels(0).draft;
    let rows = SLOTS * BLOCK;
    let step_rows = SLOTS * STEPS;
    let scale_num = idx_f32(TRANSFER).sqrt();

    let d_pre_rms = device.zeros::<f32>(rows * HIDDEN).expect("pre_rms");
    let d_pred_feat = device.zeros::<f32>(rows * TRANSFER).expect("pred_feat");
    let d_pred_norm = device.zeros::<f32>(rows * TRANSFER).expect("pred_norm");
    let d_pred_step = device
        .zeros::<f32>(step_rows * TRANSFER)
        .expect("pred_step");
    let d_recv_gate = device.zeros::<f32>(rows * MSG_DIM).expect("recv_gate");
    let d_pred_gate = device.zeros::<f32>(step_rows * MSG_DIM).expect("pred_gate");
    let d_msg = device.zeros::<f32>(step_rows * MSG_DIM).expect("msg");
    let d_gated = device.zeros::<f32>(step_rows * MSG_DIM).expect("gated");
    let d_write = device.zeros::<f32>(step_rows * HIDDEN).expect("write");

    run_graph(device, |rec| {
        record_recv_features(
            rec,
            bw,
            d_pre,
            (&d_pre_rms, &d_pred_feat, &d_pred_norm, &d_recv_gate),
        )?;
        draft.prepare_pred(
            rec,
            DraftPreparePred {
                out: d_pred_step.buffer(),
                features: d_pred_norm.buffer(),
                codebook: bw.d_cb.bf16_buffer(),
                anchors: d_anc.buffer(),
                slots: SLOTS,
                block: BLOCK,
                transfer_dim: TRANSFER,
                scale_num,
            },
        )?;
        record_gate_and_write(
            rec,
            bw,
            (&d_pred_step, &d_recv_gate),
            (&d_pred_gate, &d_msg, &d_gated, &d_write),
            1,
        )?;
        draft.rms_residual(
            rec,
            DraftRmsResidual {
                out: d_out.buffer(),
                pre: d_pre.buffer(),
                write_out: d_write.buffer(),
                slots: SLOTS,
                block: BLOCK,
                hidden: HIDDEN,
            },
        )
    })
    .expect("dspine injection graph");
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_dspine_adjacent_injection_parity() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let bw = BridgeWeights::upload(&device);
    let rows = SLOTS * BLOCK;
    let step_rows = SLOTS * STEPS;
    let scale_num = idx_f32(TRANSFER).sqrt();

    let pre: Vec<f32> = (0..rows * HIDDEN)
        .map(|i| idx_f32(i % 19).mul_add(0.05, -0.4))
        .collect();
    let anchors = vec![2i32, 7i32];
    let d_pre = device.upload(pre.clone()).expect("pre");
    let d_anc = device.upload(anchors.clone()).expect("anc");
    let d_out = device.zeros::<f32>(rows * HIDDEN).expect("out");
    run_injection_graph(&device, &bw, &d_pre, &d_anc, &d_out);

    let ref_pre_rms = plain_rms_ref(&pre, rows, HIDDEN, EPS);
    let ref_pred_feat = matmul_ref(&ref_pre_rms, &bw.readout_f32, rows, TRANSFER, HIDDEN);
    let ref_pred_norm = l2_scale_ref(&ref_pred_feat, rows, TRANSFER, scale_num, EPS);
    let mut ref_pred_step = vec![0.0f32; step_rows * TRANSFER];
    for s in 0..SLOTS {
        for st in 0..STEPS {
            for d in 0..TRANSFER {
                ref_pred_step[(s * STEPS + st) * TRANSFER + d] = if st == 0 {
                    bw.cb_f32[usize::try_from(anchors[s]).expect("anc") * TRANSFER + d] * scale_num
                } else {
                    ref_pred_norm[(s * BLOCK + st) * TRANSFER + d]
                };
            }
        }
    }
    let ref_recv_gate = matmul_ref(&ref_pred_norm, &bw.recv_gate_f32, rows, MSG_DIM, TRANSFER);
    let ref_pred_gate = matmul_ref(
        &ref_pred_step,
        &bw.pred_gate_f32,
        step_rows,
        MSG_DIM,
        TRANSFER,
    );
    let ref_msg = matmul_ref(&ref_pred_step, &bw.msg_f32, step_rows, MSG_DIM, TRANSFER);
    let ref_gated = gated_msg_ref(&ref_recv_gate, &ref_pred_gate, &ref_msg, &bw.bias, 1);
    let ref_write = matmul_ref(&ref_gated, &bw.write_f32, step_rows, HIDDEN, MSG_DIM);
    let mut ref_out = pre.clone();
    for s in 0..SLOTS {
        for st in 0..STEPS {
            let b = st + 1;
            let r = s * BLOCK + b;
            let pre_row = &pre[r * HIDDEN..(r + 1) * HIDDEN];
            let rms = (pre_row.iter().map(|v| v * v).sum::<f32>() / idx_f32(HIDDEN))
                .max(f32::MIN_POSITIVE)
                .sqrt();
            let wr = s * STEPS + st;
            for h in 0..HIDDEN {
                ref_out[r * HIDDEN + h] = rms.mul_add(ref_write[wr * HIDDEN + h], pre_row[h]);
            }
        }
    }

    let got = device.read(&d_out).expect("read out");
    assert_close(&got, &ref_out, MMA_COARSE_TOL, "dspine_adjacent_injection");
}

fn run_transition_graph(
    device: &Device,
    bw: &BridgeWeights,
    (d_pre, d_anc, d_cands): (&Allocation<f32>, &Allocation<i32>, &Allocation<i32>),
    (d_nw, d_lm): (&Allocation<f32>, &Allocation<bf16>),
    (d_scores, d_tokens): (&Allocation<f32>, &Allocation<i32>),
) {
    let draft = &kernels(0).draft;
    let rows = SLOTS * BLOCK;
    let exact_rows = SLOTS * STEPS * TOP_K;
    let scale_num = idx_f32(TRANSFER).sqrt();

    let d_pre_rms = device.zeros::<f32>(rows * HIDDEN).expect("pre_rms");
    let d_pred_feat = device.zeros::<f32>(rows * TRANSFER).expect("pred_feat");
    let d_pred_norm = device.zeros::<f32>(rows * TRANSFER).expect("pred_norm");
    let d_recv_gate = device.zeros::<f32>(rows * MSG_DIM).expect("recv_gate");
    let d_exact_pred = device.zeros::<f32>(exact_rows * TRANSFER).expect("ex_pred");
    let d_pred_gate = device
        .zeros::<f32>(exact_rows * MSG_DIM)
        .expect("pred_gate");
    let d_msg = device.zeros::<f32>(exact_rows * MSG_DIM).expect("msg");
    let d_gated = device.zeros::<f32>(exact_rows * MSG_DIM).expect("gated");
    let d_delta = device.zeros::<f32>(exact_rows * HIDDEN).expect("delta");

    run_graph(device, |rec| {
        record_recv_features(
            rec,
            bw,
            d_pre,
            (&d_pre_rms, &d_pred_feat, &d_pred_norm, &d_recv_gate),
        )?;
        draft.gather_exact_pred(
            rec,
            DraftGatherExactPred {
                out: d_exact_pred.buffer(),
                codebook: bw.d_cb.bf16_buffer(),
                anchors: d_anc.buffer(),
                candidates: d_cands.buffer(),
                slots: SLOTS,
                block: BLOCK,
                top_k: TOP_K,
                transfer_dim: TRANSFER,
                scale_num,
            },
        )?;
        record_gate_and_write(
            rec,
            bw,
            (&d_exact_pred, &d_recv_gate),
            (&d_pred_gate, &d_msg, &d_gated, &d_delta),
            TOP_K,
        )?;
        draft.refine_scores(
            rec,
            DraftRefineScores {
                scores: d_scores.buffer(),
                pre_final: d_pre.buffer(),
                delta: d_delta.buffer(),
                norm_w: d_nw.buffer(),
                lm_head: d_lm.bf16_buffer(),
                candidates: d_cands.buffer(),
                slots: SLOTS,
                block: BLOCK,
                top_k: TOP_K,
                hidden: HIDDEN,
                rms_eps: EPS,
            },
        )?;
        draft.causal_walk(
            rec,
            DraftCausalWalk {
                tokens: d_tokens.buffer(),
                anchors: d_anc.buffer(),
                candidates: d_cands.buffer(),
                scores: d_scores.buffer(),
                slots: SLOTS,
                block: BLOCK,
                top_k: TOP_K,
            },
        )
    })
    .expect("dspine transition walk");
}

fn transition_scores_ref(
    bw: &BridgeWeights,
    pre_final: &[f32],
    anchors: &[i32],
    candidates: &[i32],
    norm_w: &[f32],
    lm_f32: &[f32],
) -> Vec<f32> {
    let rows = SLOTS * BLOCK;
    let exact_rows = SLOTS * STEPS * TOP_K;
    let scale_num = idx_f32(TRANSFER).sqrt();
    let ref_pre_rms = plain_rms_ref(pre_final, rows, HIDDEN, EPS);
    let ref_pred_feat = matmul_ref(&ref_pre_rms, &bw.readout_f32, rows, TRANSFER, HIDDEN);
    let ref_pred_norm = l2_scale_ref(&ref_pred_feat, rows, TRANSFER, scale_num, EPS);
    let ref_recv_gate = matmul_ref(&ref_pred_norm, &bw.recv_gate_f32, rows, MSG_DIM, TRANSFER);
    let mut ref_exact_pred = vec![0.0f32; exact_rows * TRANSFER];
    for s in 0..SLOTS {
        for st in 0..STEPS {
            for pk in 0..TOP_K {
                let tid = if st == 0 {
                    anchors[s]
                } else {
                    candidates[(s * BLOCK + st) * TOP_K + pk]
                };
                let tid_u = usize::try_from(tid).expect("cid");
                for d in 0..TRANSFER {
                    ref_exact_pred[((s * STEPS + st) * TOP_K + pk) * TRANSFER + d] =
                        bw.cb_f32[tid_u * TRANSFER + d] * scale_num;
                }
            }
        }
    }
    let ref_pred_gate = matmul_ref(
        &ref_exact_pred,
        &bw.pred_gate_f32,
        exact_rows,
        MSG_DIM,
        TRANSFER,
    );
    let ref_msg = matmul_ref(&ref_exact_pred, &bw.msg_f32, exact_rows, MSG_DIM, TRANSFER);
    let ref_gated = gated_msg_ref(&ref_recv_gate, &ref_pred_gate, &ref_msg, &bw.bias, TOP_K);
    let ref_delta = matmul_ref(&ref_gated, &bw.write_f32, exact_rows, HIDDEN, MSG_DIM);
    let mut ref_scores = vec![0.0f32; exact_rows * TOP_K];
    for s in 0..SLOTS {
        for st in 0..STEPS {
            let pre_row = &pre_final[(s * BLOCK + st + 1) * HIDDEN..(s * BLOCK + st + 2) * HIDDEN];
            let rms_pre = (pre_row.iter().map(|v| v * v).sum::<f32>() / idx_f32(HIDDEN))
                .max(f32::MIN_POSITIVE)
                .sqrt();
            for pk in 0..TOP_K {
                let er = (s * STEPS + st) * TOP_K + pk;
                let d_row = &ref_delta[er * HIDDEN..(er + 1) * HIDDEN];
                let refined: Vec<f32> = (0..HIDDEN)
                    .map(|h| rms_pre.mul_add(d_row[h], pre_row[h]))
                    .collect();
                let inv_ref = 1.0
                    / (refined.iter().map(|v| v * v).sum::<f32>() / idx_f32(HIDDEN) + EPS).sqrt();
                for ck in 0..TOP_K {
                    let cid = usize::try_from(candidates[(s * BLOCK + st + 1) * TOP_K + ck])
                        .expect("cid");
                    let dot: f32 = (0..HIDDEN)
                        .map(|h| refined[h] * inv_ref * norm_w[h] * lm_f32[cid * HIDDEN + h])
                        .sum();
                    ref_scores[er * TOP_K + ck] = dot;
                }
            }
        }
    }
    ref_scores
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_dspine_transition_walk_parity() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let bw = BridgeWeights::upload(&device);
    let rows = SLOTS * BLOCK;
    let exact_rows = SLOTS * STEPS * TOP_K;

    let pre_final: Vec<f32> = (0..rows * HIDDEN)
        .map(|i| idx_f32(i % 17).mul_add(0.05, -0.35))
        .collect();
    let anchors = vec![1i32, 4i32];
    let candidates: Vec<i32> = (0..rows * TOP_K)
        .map(|i| i32::try_from((i * 5 + 3) % VOCAB).expect("cid"))
        .collect();
    let norm_w: Vec<f32> = (0..HIDDEN).map(|i| idx_f32(i).mul_add(0.02, 0.9)).collect();
    let (lm_bf16, lm_f32) = bf16_matrix(VOCAB * HIDDEN, 23, 0.04, -0.45);

    let d_pre = device.upload(pre_final.clone()).expect("pre");
    let d_anc = device.upload(anchors.clone()).expect("anc");
    let d_cands = device.upload(candidates.clone()).expect("cands");
    let d_nw = device.upload(norm_w.clone()).expect("nw");
    let d_lm = device.upload(lm_bf16).expect("lm");
    let d_scores = device.zeros::<f32>(exact_rows * TOP_K).expect("scores");
    let d_tokens = device.zeros::<i32>(rows).expect("tokens");

    run_transition_graph(
        &device,
        &bw,
        (&d_pre, &d_anc, &d_cands),
        (&d_nw, &d_lm),
        (&d_scores, &d_tokens),
    );
    let ref_scores =
        transition_scores_ref(&bw, &pre_final, &anchors, &candidates, &norm_w, &lm_f32);
    let mut ref_tokens = vec![0i32; rows];
    for s in 0..SLOTS {
        ref_tokens[s * BLOCK] = anchors[s];
        let mut prev_k = 0;
        for st in 0..STEPS {
            let base = ((s * STEPS + st) * TOP_K + prev_k) * TOP_K;
            let best_k = (1..TOP_K).fold(0usize, |best, ck| {
                if ref_scores[base + ck] > ref_scores[base + best] {
                    ck
                } else {
                    best
                }
            });
            ref_tokens[s * BLOCK + st + 1] = candidates[(s * BLOCK + st + 1) * TOP_K + best_k];
            prev_k = best_k;
        }
    }

    let got_scores = device.read(&d_scores).expect("read scores");
    let got_tokens = device.read(&d_tokens).expect("read tokens");
    assert_close(
        &got_scores,
        &ref_scores,
        MMA_COARSE_TOL,
        "dspine_refine_scores",
    );
    assert_eq!(got_tokens, ref_tokens, "dspine_causal_walk mismatch");
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_dspine_refine_scores_exact_f32_parity() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let draft = &kernels(0).draft;
    let rows = SLOTS * BLOCK;
    let exact_rows = SLOTS * STEPS * TOP_K;
    let pre_final: Vec<f32> = (0..rows * HIDDEN)
        .map(|i| idx_f32(i % 17).mul_add(0.05, -0.35))
        .collect();
    let delta: Vec<f32> = (0..exact_rows * HIDDEN)
        .map(|i| idx_f32((i * 3) % 19).mul_add(0.03, -0.25))
        .collect();
    let norm_w: Vec<f32> = (0..HIDDEN).map(|i| idx_f32(i).mul_add(0.02, 0.9)).collect();
    let candidates: Vec<i32> = (0..rows * TOP_K)
        .map(|i| i32::try_from((i * 5 + 3) % VOCAB).expect("cid"))
        .collect();
    let (lm_bf16, lm_f32) = bf16_matrix(VOCAB * HIDDEN, 23, 0.04, -0.45);

    let d_pre = device.upload(pre_final.clone()).expect("pre");
    let d_delta = device.upload(delta.clone()).expect("delta");
    let d_nw = device.upload(norm_w.clone()).expect("nw");
    let d_lm = device.upload(lm_bf16).expect("lm");
    let d_cands = device.upload(candidates.clone()).expect("cands");
    let d_scores = device.zeros::<f32>(exact_rows * TOP_K).expect("scores");

    run_graph(&device, |rec| {
        draft.refine_scores(
            rec,
            DraftRefineScores {
                scores: d_scores.buffer(),
                pre_final: d_pre.buffer(),
                delta: d_delta.buffer(),
                norm_w: d_nw.buffer(),
                lm_head: d_lm.bf16_buffer(),
                candidates: d_cands.buffer(),
                slots: SLOTS,
                block: BLOCK,
                top_k: TOP_K,
                hidden: HIDDEN,
                rms_eps: EPS,
            },
        )
    })
    .expect("refine_scores");

    let mut expected = vec![0.0f32; exact_rows * TOP_K];
    for s in 0..SLOTS {
        for st in 0..STEPS {
            let pre_row = &pre_final[(s * BLOCK + st + 1) * HIDDEN..(s * BLOCK + st + 2) * HIDDEN];
            let rms_pre = (pre_row.iter().map(|v| v * v).sum::<f32>() / idx_f32(HIDDEN))
                .max(f32::MIN_POSITIVE)
                .sqrt();
            for pk in 0..TOP_K {
                let er = (s * STEPS + st) * TOP_K + pk;
                let refined: Vec<f32> = (0..HIDDEN)
                    .map(|h| rms_pre.mul_add(delta[er * HIDDEN + h], pre_row[h]))
                    .collect();
                let inv_ref = 1.0
                    / (refined.iter().map(|v| v * v).sum::<f32>() / idx_f32(HIDDEN) + EPS).sqrt();
                for ck in 0..TOP_K {
                    let cid = usize::try_from(candidates[(s * BLOCK + st + 1) * TOP_K + ck])
                        .expect("cid");
                    expected[er * TOP_K + ck] = (0..HIDDEN)
                        .map(|h| refined[h] * inv_ref * norm_w[h] * lm_f32[cid * HIDDEN + h])
                        .sum();
                }
            }
        }
    }
    let got = device.read(&d_scores).expect("read scores");
    assert_close(&got, &expected, TOL, "refine_scores_exact_f32");
}

struct FactorInputs {
    raw_input: Vec<f32>,
    w_last_f32: Vec<f32>,
    gated: Vec<f32>,
    norm_w: Vec<f32>,
    candidates: Vec<i32>,
    lm_bf16: Vec<bf16>,
    lm_f32: Vec<f32>,
    proj_x: Vec<f32>,
    proj_head: Vec<f32>,
    proj_msg: Vec<f32>,
}

fn build_factor_inputs(raw_input: Vec<f32>) -> FactorInputs {
    let rows = SLOTS * BLOCK;
    let exact_rows = SLOTS * STEPS * TOP_K;
    let (_, w_last_f32) = bf16_matrix(HIDDEN * MSG_DIM, 17, 0.03, -0.3);
    let gated: Vec<f32> = (0..exact_rows * MSG_DIM)
        .map(|i| idx_f32((i * 7) % 23).mul_add(0.04, -0.45))
        .collect();
    let norm_w: Vec<f32> = (0..HIDDEN).map(|i| idx_f32(i).mul_add(0.02, 0.9)).collect();
    let candidates: Vec<i32> = (0..rows * TOP_K)
        .map(|i| i32::try_from((i * 5 + 3) % VOCAB).expect("cid"))
        .collect();
    let (lm_bf16, lm_f32) = bf16_matrix(VOCAB * HIDDEN, 23, 0.04, -0.45);
    let mut proj_x = vec![0.0_f32; rows * MSG_DIM];
    for r in 0..rows {
        for m in 0..MSG_DIM {
            proj_x[r * MSG_DIM + m] = (0..HIDDEN)
                .map(|h| raw_input[r * HIDDEN + h] * w_last_f32[h * MSG_DIM + m])
                .sum();
        }
    }
    let mut proj_head = vec![0.0_f32; exact_rows * MSG_DIM];
    for er in 0..exact_rows {
        let step_idx = er / TOP_K;
        let ck = er % TOP_K;
        let pre_row = (step_idx / STEPS) * BLOCK + (step_idx % STEPS) + 1;
        let cid = usize::try_from(candidates[pre_row * TOP_K + ck]).expect("cid");
        for m in 0..MSG_DIM {
            proj_head[er * MSG_DIM + m] = (0..HIDDEN)
                .map(|h| lm_f32[cid * HIDDEN + h] * norm_w[h] * w_last_f32[h * MSG_DIM + m])
                .sum();
        }
    }
    let mut gram = vec![0.0_f64; MSG_DIM * MSG_DIM];
    for i in 0..MSG_DIM {
        for j in 0..MSG_DIM {
            gram[i * MSG_DIM + j] = (0..HIDDEN)
                .map(|h| {
                    f64::from(w_last_f32[h * MSG_DIM + i]) * f64::from(w_last_f32[h * MSG_DIM + j])
                })
                .sum();
        }
    }
    let mut proj_msg = vec![0.0_f32; exact_rows * MSG_DIM];
    for er in 0..exact_rows {
        for j in 0..MSG_DIM {
            let acc: f64 = (0..MSG_DIM)
                .map(|i| f64::from(gated[er * MSG_DIM + i]) * gram[i * MSG_DIM + j])
                .sum();
            #[expect(
                clippy::cast_possible_truncation,
                reason = "converting F64 reference dot product to F32 for comparison"
            )]
            {
                proj_msg[er * MSG_DIM + j] = acc as f32;
            }
        }
    }
    FactorInputs {
        raw_input,
        w_last_f32,
        gated,
        norm_w,
        candidates,
        lm_bf16,
        lm_f32,
        proj_x,
        proj_head,
        proj_msg,
    }
}

fn factor_scores_f64_ref(inputs: &FactorInputs) -> Vec<f32> {
    let exact_rows = SLOTS * STEPS * TOP_K;
    let mut expected = vec![0.0_f32; exact_rows * TOP_K];
    for s in 0..SLOTS {
        for st in 0..STEPS {
            let pre_row =
                &inputs.raw_input[(s * BLOCK + st + 1) * HIDDEN..(s * BLOCK + st + 2) * HIDDEN];
            let rms_pre = (pre_row
                .iter()
                .map(|v| f64::from(*v) * f64::from(*v))
                .sum::<f64>()
                / f64::from(idx_f32(HIDDEN)))
            .max(f64::from(f32::MIN_POSITIVE))
            .sqrt();
            for pk in 0..TOP_K {
                let er = (s * STEPS + st) * TOP_K + pk;
                let refined: Vec<f64> = (0..HIDDEN)
                    .map(|h| {
                        let d: f64 = (0..MSG_DIM)
                            .map(|m| {
                                f64::from(inputs.gated[er * MSG_DIM + m])
                                    * f64::from(inputs.w_last_f32[h * MSG_DIM + m])
                            })
                            .sum();
                        f64::mul_add(rms_pre, d, f64::from(pre_row[h]))
                    })
                    .collect();
                let inv_ref = 1.0
                    / (refined.iter().map(|v| v * v).sum::<f64>() / f64::from(idx_f32(HIDDEN))
                        + f64::from(EPS))
                    .sqrt();
                for ck in 0..TOP_K {
                    let cid = usize::try_from(inputs.candidates[(s * BLOCK + st + 1) * TOP_K + ck])
                        .expect("cid");
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "converting F64 scalar reference score to F32 for comparison"
                    )]
                    {
                        expected[er * TOP_K + ck] = (0..HIDDEN)
                            .map(|h| {
                                refined[h]
                                    * inv_ref
                                    * f64::from(inputs.norm_w[h])
                                    * f64::from(inputs.lm_f32[cid * HIDDEN + h])
                            })
                            .sum::<f64>()
                            as f32;
                    }
                }
            }
        }
    }
    expected
}

fn check_factor_scores(device: &Device, d_raw: &Allocation<f32>, raw_input: Vec<f32>) {
    let draft = &kernels(0).draft;
    let step_rows = SLOTS * STEPS;
    let exact_rows = step_rows * TOP_K;
    let inputs = build_factor_inputs(raw_input);
    let d_norm_w = device.upload(inputs.norm_w.clone()).expect("nw");
    let d_lm = device.upload(inputs.lm_bf16.clone()).expect("lm");
    let d_cands = device.upload(inputs.candidates.clone()).expect("cands");
    let d_cand_norm = device.zeros::<f32>(exact_rows * HIDDEN).expect("cand_norm");
    let d_base = device.zeros::<f32>(exact_rows).expect("base");
    let d_sq = device.zeros::<f32>(step_rows).expect("sq");
    let d_row_rms = device.zeros::<f32>(step_rows).expect("rms");
    let d_proj_x = device.upload(inputs.proj_x.clone()).expect("xw");
    let d_proj_head = device.upload(inputs.proj_head.clone()).expect("tg");
    let d_proj_msg = device.upload(inputs.proj_msg.clone()).expect("mg");
    let d_gated = device.upload(inputs.gated.clone()).expect("gated");
    let d_scores = device.zeros::<f32>(exact_rows * TOP_K).expect("scores");
    run_graph(device, |rec| {
        draft.cand_base(
            rec,
            DraftCandBase {
                head_cand_norm: d_cand_norm.buffer(),
                base_scores: d_base.buffer(),
                raw_sq: d_sq.buffer(),
                raw_rms: d_row_rms.buffer(),
                pre_final: d_raw.buffer(),
                norm_w: d_norm_w.buffer(),
                lm_head: DraftWeight::Dense(d_lm.bf16_buffer()),
                candidates: d_cands.buffer(),
                slots: SLOTS,
                block: BLOCK,
                top_k: TOP_K,
                hidden: HIDDEN,
            },
        )?;
        draft.factor_scores(
            rec,
            DraftFactorScores {
                scores: d_scores.buffer(),
                base_scores: d_base.buffer(),
                raw_sq: d_sq.buffer(),
                raw_rms: d_row_rms.buffer(),
                xw: d_proj_x.buffer(),
                tg: d_proj_head.buffer(),
                mg: d_proj_msg.buffer(),
                gated: d_gated.buffer(),
                slots: SLOTS,
                block: BLOCK,
                top_k: TOP_K,
                hidden: HIDDEN,
                msg_dim: MSG_DIM,
                rms_eps: EPS,
            },
        )
    })
    .expect("factor_scores");
    let expected = factor_scores_f64_ref(&inputs);
    let got = device.read(&d_scores).expect("read factor scores");
    assert_close(&got, &expected, TOL, "factor_scores_f64_ref");
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_dspine_prepare_read_and_factor_scores_parity() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let draft = &kernels(0).draft;
    let rows = SLOTS * BLOCK;
    let residual: Vec<f32> = (0..rows * HIDDEN)
        .map(|i| idx_f32(i % 13).mul_add(0.07, -0.4))
        .collect();
    let delta: Vec<f32> = (0..rows * HIDDEN)
        .map(|i| idx_f32((i * 5) % 11).mul_add(0.05, -0.25))
        .collect();
    let d_residual = device.upload(residual.clone()).expect("res");
    let d_delta = device.upload(delta.clone()).expect("dlt");
    let d_raw = device.zeros::<f32>(rows * HIDDEN).expect("raw");
    let d_normed = device.zeros::<f32>(rows * HIDDEN).expect("nrm");
    run_graph(&device, |rec| {
        draft.prepare_read(
            rec,
            DraftPrepareRead {
                raw: d_raw.buffer(),
                normed: d_normed.buffer(),
                residual: d_residual.buffer(),
                delta: d_delta.buffer(),
                rows,
                dim: HIDDEN,
                eps: EPS,
            },
        )
    })
    .expect("prepare_read");
    let ref_raw: Vec<f32> = residual.iter().zip(&delta).map(|(a, b)| a + b).collect();
    let ref_normed = plain_rms_ref(&ref_raw, rows, HIDDEN, EPS);
    assert_close(
        &device.read(&d_raw).expect("read raw"),
        &ref_raw,
        TOL,
        "prepare_read_raw",
    );
    assert_close(
        &device.read(&d_normed).expect("read nrm"),
        &ref_normed,
        TOL,
        "prepare_read_normed",
    );
    check_factor_scores(&device, &d_raw, ref_raw);
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_dspine_cand_base_fp8_matches_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let draft = &kernels(0).draft;
    let step_rows = SLOTS * STEPS;
    let exact_rows = step_rows * TOP_K;
    // Simple exact E4M3FN byte values: 0x38 = 1.0, 0x40 = 2.0, 0x30 = 0.5, 0xB8 = -1.0.
    let fp8_lut: [(u8, f32); 4] = [(0x38, 1.0), (0x40, 2.0), (0x30, 0.5), (0xB8, -1.0)];
    let lm_codes: Vec<f8e4m3fn> = (0..VOCAB * HIDDEN)
        .map(|i| f8e4m3fn::from_bits(fp8_lut[(i * 7 + 3) % fp8_lut.len()].0))
        .collect();
    let lm_f32: Vec<f32> = (0..VOCAB * HIDDEN)
        .map(|i| fp8_lut[(i * 7 + 3) % fp8_lut.len()].1)
        .collect();
    let scales: Vec<f32> = (0..VOCAB)
        .map(|v| idx_f32(v % 5).mul_add(0.125, 0.5))
        .collect();
    let norm_w: Vec<f32> = (0..HIDDEN)
        .map(|h| idx_f32(h % 7).mul_add(0.1, 0.5))
        .collect();
    let pre_final: Vec<f32> = (0..SLOTS * BLOCK * HIDDEN)
        .map(|i| idx_f32(i % 9).mul_add(0.1, -0.4))
        .collect();
    let candidates: Vec<i32> = (0..SLOTS * BLOCK * TOP_K)
        .map(|i| i32::try_from((i * 5 + 1) % VOCAB).expect("vocab idx"))
        .collect();

    let d_lm = device.upload(lm_codes).expect("lm fp8");
    let d_scales = device.upload(scales.clone()).expect("scales");
    let d_norm_w = device.upload(norm_w.clone()).expect("nw");
    let d_pre = device.upload(pre_final.clone()).expect("pre");
    let d_cands = device.upload(candidates.clone()).expect("cands");
    let d_cand_norm = device.zeros::<f32>(exact_rows * HIDDEN).expect("cand_norm");
    let d_base = device.zeros::<f32>(exact_rows).expect("base");
    let d_sq = device.zeros::<f32>(step_rows).expect("sq");
    let d_rms = device.zeros::<f32>(step_rows).expect("rms");

    run_graph(&device, |rec| {
        draft.cand_base(
            rec,
            DraftCandBase {
                head_cand_norm: d_cand_norm.buffer(),
                base_scores: d_base.buffer(),
                raw_sq: d_sq.buffer(),
                raw_rms: d_rms.buffer(),
                pre_final: d_pre.buffer(),
                norm_w: d_norm_w.buffer(),
                lm_head: DraftWeight::Fp8 {
                    weight: d_lm.operand(),
                    scales: d_scales.buffer(),
                },
                candidates: d_cands.buffer(),
                slots: SLOTS,
                block: BLOCK,
                top_k: TOP_K,
                hidden: HIDDEN,
            },
        )
    })
    .expect("cand_base fp8");

    let mut want_norm = vec![0.0f32; exact_rows * HIDDEN];
    let mut want_base = vec![0.0f32; exact_rows];
    for row in 0..exact_rows {
        let step_idx = row / TOP_K;
        let ck = row % TOP_K;
        let s = step_idx / STEPS;
        let st = step_idx % STEPS;
        let pre_row = s * BLOCK + st + 1;
        let cid = usize::try_from(candidates[pre_row * TOP_K + ck]).expect("cid");
        let mut dot = 0.0f32;
        for h in 0..HIDDEN {
            let v = lm_f32[cid * HIDDEN + h] * scales[cid] * norm_w[h];
            want_norm[row * HIDDEN + h] = v;
            dot = pre_final[pre_row * HIDDEN + h].mul_add(v, dot);
        }
        want_base[row] = dot;
    }
    assert_close(
        &device.read(&d_cand_norm).expect("read norm"),
        &want_norm,
        TOL,
        "cand_base_fp8_norm",
    );
    assert_close(
        &device.read(&d_base).expect("read base"),
        &want_base,
        TOL,
        "cand_base_fp8_scores",
    );
}
