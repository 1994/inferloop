use crate::aot::kernels;
use crate::aot::runtime::{Allocation, Device, bf16, f4e2m1fnx2, f8e4m3fn};
use crate::contract::kernels::{
    FusionNormBuffers, GreedyPartials, Norm, NormBf16Buffers, NormBuffers, NormFp4Buffers,
    NormFp8BlockBuffers, NormFp8RowBuffers, NormMaximumBuffers, NormRopeBf16Buffers,
    NormRopeBuffers, ProductBf16Buffers, ProductBuffers, RopeBf16Buffers, RopeBuffers, WeightRef,
};
use crate::contract::plan::{
    DownPlan, Fp8QuantKind, Fp8QuantPlan, FusionNormPlan, FusionShape, GreedyPlan,
    NORM_ROPE_MAX_HEAD_DIM, NormLayout, NormPlan, NormRopePlan, QuantNormPlan, RopeMode, RopePlan,
    RowNormPlan,
};
use crate::contract::recording::Recording;
use infer_core::Result;
use std::iter;

const EPSILON: f32 = 1e-5;
const PARITY_TOL: f32 = 1e-4;
const ONE: f32 = 1.0;

fn idx_f32(index: usize) -> f32 {
    f32::from(u16::try_from(index).expect("small test index"))
}

fn small_i32_f32(value: i32) -> f32 {
    f32::from(i16::try_from(value).expect("small test int"))
}

fn small_i32(value: usize) -> i32 {
    i32::try_from(value).expect("small test int")
}

fn run_graph(device: &Device, record: impl FnOnce(&Recording<'_>) -> Result<()>) -> Result<()> {
    let graph = device.capture(record)?;
    device.submit(&graph)?;
    device.synchronize()
}

fn fp8_e4m3_to_f32(raw: u8) -> f32 {
    let sign = if (raw & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (raw >> 3) & 0x0f;
    let mant = raw & 0x07;
    if (raw & 0x7f) == 0x7f {
        return sign * 448.0;
    }
    if exp == 0 {
        return sign * f32::from(mant) * (1.0 / 512.0);
    }
    let bits =
        ((u32::from(raw & 0x80)) << 24) | ((u32::from(exp) + 120) << 23) | (u32::from(mant) << 20);
    f32::from_bits(bits)
}

fn e2m1_nibble_to_f32(nibble: u8) -> f32 {
    const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mag = LUT[usize::from(nibble & 0x07)];
    if (nibble & 0x08) != 0 { -mag } else { mag }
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

fn rms_norm_ref(input: &[f32], weight: &[f32], eps: f32, offset: f32) -> Vec<f32> {
    let mean_sq = input.iter().map(|val| val * val).sum::<f32>() / idx_f32(input.len());
    let inv = 1.0 / (mean_sq + eps).sqrt();
    input
        .iter()
        .zip(weight.iter())
        .map(|(&val, &scale)| val * inv * (scale + offset))
        .collect()
}

fn rope_reference(
    input: &[f32],
    freqs: &[f32],
    positions: &[f32],
    rows: usize,
    head_dim: usize,
    half: usize,
) -> Vec<f32> {
    let mut out = input.to_vec();
    for row in 0..rows {
        let base = row * head_dim;
        for pair in 0..half {
            let angle = freqs[pair] * positions[row * half + pair];
            let (sine, cosine) = angle.sin_cos();
            let first = input[base + pair];
            let second = input[base + pair + half];
            out[base + pair] = first.mul_add(cosine, -(second * sine));
            out[base + pair + half] = second.mul_add(cosine, first * sine);
        }
    }
    out
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_rope_matches_scalar_reference() {
    const HEADS: usize = 2;
    const ROWS: usize = 4;
    const DIM: usize = 10;
    const HALF: usize = 4;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let rope = &kernels(0).rope;

    let x_host: Vec<f32> = (0..ROWS * DIM)
        .map(|i| idx_f32(i).mul_add(0.15, -1.2))
        .collect();
    let freq_host = vec![0.25f32, 0.5, 0.125, 0.75];
    let axes_host = vec![0i32, 1, 2, 0];
    let meta_host = vec![3i32, 10, 20, 30, 5, 7, 11, 0];

    let d_x = device.upload(x_host.clone()).expect("upload x");
    let d_freq = device.upload(freq_host.clone()).expect("upload freqs");
    let d_axes = device.upload(axes_host.clone()).expect("upload axes");
    let d_meta = device.upload(meta_host.clone()).expect("upload metadata");

    let cases = [
        (RopeMode::Single, vec![3.0f32; ROWS * HALF], "single"),
        (
            RopeMode::Prompt,
            (0..ROWS * HALF)
                .map(|i| 3.0 + idx_f32((i / HALF) / HEADS))
                .collect(),
            "prompt",
        ),
        (
            RopeMode::SingleAxes,
            (0..ROWS * HALF)
                .map(|i| match axes_host[i % HALF] {
                    1 => small_i32_f32(meta_host[5]),
                    2 => small_i32_f32(meta_host[6]),
                    _ => small_i32_f32(meta_host[4]),
                })
                .collect(),
            "single_axes",
        ),
        (
            RopeMode::Pooled { fields: 2 },
            (0..ROWS * HALF)
                .map(|i| small_i32_f32(meta_host[((i / HALF) / HEADS) * 2]))
                .collect(),
            "pooled",
        ),
    ];

    for (mode, positions, label) in cases {
        let d_out = device.zeros::<f32>(ROWS * DIM).expect("alloc out");
        let plan = RopePlan {
            mode,
            rows: ROWS,
            heads: HEADS,
            head_dim: DIM,
            half: HALF,
        };
        let axes_buf = if matches!(mode, RopeMode::SingleAxes | RopeMode::PromptAxes) {
            Some(d_axes.buffer())
        } else {
            None
        };
        run_graph(&device, |rec| {
            rope.rope(
                rec,
                &plan,
                RopeBuffers {
                    out: d_out.buffer(),
                    x: d_x.buffer(),
                    frequencies: d_freq.buffer(),
                    axes: axes_buf,
                    metadata: d_meta.buffer(),
                },
            )
        })
        .expect("run rope");

        let got = device.read(&d_out).expect("read out");
        let want = rope_reference(&x_host, &freq_host, &positions, ROWS, DIM, HALF);
        assert_close(&got, &want, PARITY_TOL, label);
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_sampling_greedy_ties_and_non_finite() {
    const ROWS: usize = 3;
    const VOCAB: usize = 20;
    const TILE: usize = 8;
    const BLOCKS: usize = 3;
    const OFFSET_ROWS: usize = 1;
    const TOTAL_OUT_ROWS: usize = 4;
    const COLS_PER_OUT: usize = 2;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let sampling = &kernels(0).sampling;

    let mut logits = vec![-10.0f32; ROWS * VOCAB];
    logits[2] = 3.5;
    logits[14] = 3.5;
    logits[7] = 1.25;
    for val in &mut logits[VOCAB..2 * VOCAB] {
        *val = -8.0;
    }
    logits[VOCAB + 11] = -1.25;
    logits[2 * VOCAB + 3] = f32::NEG_INFINITY;
    logits[2 * VOCAB + 17] = f32::NAN;

    let d_logits = device.upload(logits).expect("upload logits");
    let d_keys = device.zeros::<u32>(ROWS * BLOCKS).expect("keys");
    let d_indices = device.zeros::<i32>(ROWS * BLOCKS).expect("indices");
    let d_invalid = device.zeros::<i32>(ROWS * BLOCKS).expect("invalid");
    let d_out = device
        .upload(vec![-99i32; TOTAL_OUT_ROWS * COLS_PER_OUT])
        .expect("out");

    let plan = GreedyPlan {
        rows: ROWS,
        vocabulary: VOCAB,
        tile: TILE,
        blocks: BLOCKS,
    };

    run_graph(&device, |rec| {
        let partials = GreedyPartials {
            keys: d_keys.buffer(),
            indices: d_indices.buffer(),
            invalid: d_invalid.buffer(),
        };
        sampling.greedy_partials(rec, &plan, partials, d_logits.buffer())?;
        sampling.greedy_finish(rec, &plan, OFFSET_ROWS, d_out.buffer(), partials)
    })
    .expect("run sampling");

    let got = device.read(&d_out).expect("read out");
    assert_eq!(&got[0..2], &[-99, -99]);
    assert_eq!(&got[2..4], &[2, 0]);
    assert_eq!(&got[4..6], &[11, 0]);
    assert_eq!(got[7], 1);
}

fn verify_gated_and_fusion_norm(
    device: &Device,
    x_host: &[f32],
    w_host: &[f32],
    gate_host: &[f32],
    rows: usize,
    dim: usize,
) {
    let norm = &kernels(0).norm;
    let d_x = device.upload(x_host.to_vec()).expect("x");
    let d_w = device.upload(w_host.to_vec()).expect("w");
    let d_gate = device.upload(gate_host.to_vec()).expect("gate");
    let d_out = device.zeros::<f32>(rows * dim).expect("out");

    run_graph(device, |rec| {
        norm.norm(
            rec,
            &NormPlan {
                layout: NormLayout::Block,
                rows,
                dimension: dim,
                gated: true,
                epsilon: EPSILON,
                offset: ONE,
                occupancy: Some(1),
            },
            NormBuffers {
                out: d_out.buffer(),
                x: d_x.buffer(),
                weight: d_w.buffer(),
                gate: d_gate.buffer(),
            },
        )
    })
    .expect("gated norm");
    let got_gated = device.read(&d_out).expect("read gated");
    let mut want_gated = Vec::with_capacity(rows * dim);
    for row in 0..rows {
        let base = rms_norm_ref(&x_host[row * dim..(row + 1) * dim], w_host, EPSILON, ONE);
        for (col, &val) in base.iter().enumerate() {
            let gate_val = gate_host[row * dim + col];
            want_gated.push(val * (gate_val / (1.0 + (-gate_val).exp())));
        }
    }
    assert_close(&got_gated, &want_gated, PARITY_TOL, "gated_norm");

    let d_norms = device.upload([w_host, w_host].concat()).expect("norms");
    let d_fusion_out = device.zeros::<f32>(rows * 2 * dim).expect("fusion_out");
    run_graph(device, |rec| {
        norm.fusion(
            rec,
            &FusionNormPlan {
                shape: FusionShape::Lanes { lanes: rows },
                dimension: dim,
                epsilon: EPSILON,
                offset: 0.0,
            },
            FusionNormBuffers {
                out: d_fusion_out.buffer(),
                embedding: d_x.buffer(),
                hidden: d_gate.buffer(),
                norms: d_norms.buffer(),
            },
        )
    })
    .expect("fusion norm");
    let got_fusion = device.read(&d_fusion_out).expect("read fusion");
    for lane in 0..rows {
        let emb_ref = rms_norm_ref(&x_host[lane * dim..(lane + 1) * dim], w_host, EPSILON, 0.0);
        let hid_ref = rms_norm_ref(
            &gate_host[lane * dim..(lane + 1) * dim],
            w_host,
            EPSILON,
            0.0,
        );
        assert_close(
            &got_fusion[(lane * 2) * dim..(lane * 2 + 1) * dim],
            &emb_ref,
            PARITY_TOL,
            "fusion_emb",
        );
        assert_close(
            &got_fusion[(lane * 2 + 1) * dim..(lane * 2 + 2) * dim],
            &hid_ref,
            PARITY_TOL,
            "fusion_hid",
        );
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_norm_variants_and_fp4_quantization() {
    const ROWS: usize = 2;
    const DIM: usize = 32;
    const FP4_GROUP: usize = 16;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let norm = &kernels(0).norm;

    let x_host: Vec<f32> = (0..ROWS * DIM)
        .map(|i| (idx_f32(i) * 0.23).sin() * 2.5)
        .collect();
    let w_host: Vec<f32> = (0..DIM).map(|i| idx_f32(i).mul_add(0.02, 0.5)).collect();
    let gate_host: Vec<f32> = (0..ROWS * DIM)
        .map(|i| idx_f32(i).mul_add(0.05, -0.8))
        .collect();

    verify_gated_and_fusion_norm(&device, &x_host, &w_host, &gate_host, ROWS, DIM);

    let d_x = device.upload(x_host.clone()).expect("x");
    let d_w = device.upload(w_host.clone()).expect("w");
    let d_out = device.zeros::<f32>(ROWS * DIM).expect("out");
    let d_max = device.zeros::<f32>(ROWS).expect("max");
    let d_codes = device.zeros::<f4e2m1fnx2>(ROWS * (DIM / 2)).expect("codes");
    let d_scales = device
        .zeros::<f8e4m3fn>(ROWS * (DIM / FP4_GROUP))
        .expect("scales");
    let input_global = 2.0f32;
    run_graph(&device, |rec| {
        let qplan = QuantNormPlan {
            rows: ROWS,
            dimension: DIM,
            epsilon: EPSILON,
            offset: 0.0,
        };
        norm.maximum(
            rec,
            &qplan,
            NormMaximumBuffers {
                out: d_out.buffer(),
                maximum: d_max.buffer(),
                x: d_x.buffer(),
                weight: d_w.buffer(),
            },
        )?;
        norm.fp4(
            rec,
            &qplan,
            (input_global, true),
            NormFp4Buffers {
                out: d_out.buffer(),
                codes: d_codes.operand(),
                scales: d_scales.operand(),
                x: d_x.buffer(),
                weight: d_w.buffer(),
                residual: None,
            },
        )
    })
    .expect("maximum + fp4");

    let got_max = device.read(&d_max).expect("read max");
    let got_out = device.read(&d_out).expect("read norm out");
    let got_codes = device.read(&d_codes).expect("read codes");
    let got_scales = device.read(&d_scales).expect("read scales");
    for row in 0..ROWS {
        let row_ref = rms_norm_ref(&x_host[row * DIM..(row + 1) * DIM], &w_host, EPSILON, 0.0);
        assert_close(
            &got_out[row * DIM..(row + 1) * DIM],
            &row_ref,
            PARITY_TOL,
            "fp4_norm",
        );
        let row_max = row_ref.iter().map(|val| val.abs()).fold(0.0f32, f32::max);
        let want_max = (row_max / 448.0f32).max(1.0e-12f32);
        assert!(
            (got_max[row] - want_max).abs() <= PARITY_TOL,
            "norm maximum mismatch at row {row}: got {}, expected {want_max}",
            got_max[row]
        );

        for grp in 0..(DIM / FP4_GROUP) {
            let scale =
                fp8_e4m3_to_f32(got_scales[row * (DIM / FP4_GROUP) + grp].to_bits()) / input_global;
            for pair in 0..(FP4_GROUP / 2) {
                let packed = got_codes[row * (DIM / 2) + grp * (FP4_GROUP / 2) + pair].to_bits();
                let dec0 = e2m1_nibble_to_f32(packed & 0x0f) * scale;
                let dec1 = e2m1_nibble_to_f32((packed >> 4) & 0x0f) * scale;
                let col0 = grp * FP4_GROUP + pair * 2;
                assert!((dec0 - row_ref[col0]).abs() <= 0.55 * row_ref[col0].abs().max(0.25));
                assert!(
                    (dec1 - row_ref[col0 + 1]).abs() <= 0.55 * row_ref[col0 + 1].abs().max(0.25)
                );
            }
        }
    }
}

fn verify_fp8_block_norm(
    norm_inputs: &[f32],
    w_host: &[f32],
    got_codes: &[f8e4m3fn],
    got_scales: &[f32],
    (rows, dim, block, epsilon, offset): (usize, usize, usize, f32, f32),
) {
    let blocks = dim / block;
    for row in 0..rows {
        let row_ref = rms_norm_ref(
            &norm_inputs[row * dim..(row + 1) * dim],
            w_host,
            epsilon,
            offset,
        );
        for blk in 0..blocks {
            let b_slice = &row_ref[blk * block..(blk + 1) * block];
            let amax = b_slice.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let want_scale = (amax / 448.0f32).max(1.0e-12f32);
            let got_s = got_scales[row * blocks + blk];
            assert!(
                (got_s - want_scale).abs() <= PARITY_TOL,
                "scale mismatch ({row},{blk}): got {got_s} vs {want_scale}"
            );
            for (c, &expected) in b_slice.iter().enumerate() {
                let code = got_codes[row * dim + blk * block + c].to_bits();
                let deq = fp8_e4m3_to_f32(code) * got_s;
                let tol = (expected.abs() * 0.08).max(got_s * 0.55);
                assert!(
                    (deq - expected).abs() <= tol,
                    "deq mismatch ({row},{blk},{c}): {deq} vs {expected}"
                );
            }
        }
    }
}

fn verify_standalone_norm_fp8_block(
    device: &Device,
    norm: &dyn Norm,
    qplan: &QuantNormPlan,
    (x_host, w_host): (&[f32], &[f32]),
    (rows, dim, block): (usize, usize, usize),
) {
    let blocks = dim / block;
    let d_x = device.upload(x_host.to_vec()).expect("x");
    let d_w = device.upload(w_host.to_vec()).expect("w");
    let d_out = device.zeros::<f32>(rows * dim).expect("out");
    let d_codes_rm = device.zeros::<f8e4m3fn>(rows * dim).expect("codes_rm");
    let d_scales_rm = device.zeros::<f32>(rows * blocks).expect("scales_rm");
    let d_codes_t = device.zeros::<f8e4m3fn>(rows * dim).expect("codes_t");
    let d_scales_t = device.zeros::<f32>(blocks * rows).expect("scales_t");
    run_graph(device, |rec| {
        norm.fp8_block(
            rec,
            qplan,
            (false, true),
            NormFp8BlockBuffers {
                out: d_out.buffer(),
                codes: d_codes_rm.operand(),
                scales: d_scales_rm.buffer(),
                x: d_x.buffer(),
                weight: d_w.buffer(),
                residual: None,
            },
        )?;
        norm.fp8_block(
            rec,
            qplan,
            (true, true),
            NormFp8BlockBuffers {
                out: d_out.buffer(),
                codes: d_codes_t.operand(),
                scales: d_scales_t.buffer(),
                x: d_x.buffer(),
                weight: d_w.buffer(),
                residual: None,
            },
        )
    })
    .expect("norm fp8_block standalone");

    let got_out = device.read(&d_out).expect("out");
    let got_codes_rm = device.read(&d_codes_rm).expect("codes_rm");
    let got_scales_rm = device.read(&d_scales_rm).expect("scales_rm");
    let got_scales_t = device.read(&d_scales_t).expect("scales_t");
    assert_eq!(got_codes_rm, device.read(&d_codes_t).expect("codes_t"));
    for row in 0..rows {
        let row_ref = rms_norm_ref(
            &x_host[row * dim..(row + 1) * dim],
            w_host,
            qplan.epsilon,
            qplan.offset,
        );
        assert_close(
            &got_out[row * dim..(row + 1) * dim],
            &row_ref,
            PARITY_TOL,
            "fp8_block_norm_out",
        );
        for blk in 0..blocks {
            assert_eq!(
                got_scales_t[blk * rows + row].to_bits(),
                got_scales_rm[row * blocks + blk].to_bits()
            );
        }
    }
    verify_fp8_block_norm(
        x_host,
        w_host,
        &got_codes_rm,
        &got_scales_rm,
        (rows, dim, block, qplan.epsilon, qplan.offset),
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_core_norm_fp8_block_parity() {
    const ROWS: usize = 3;
    const DIM: usize = 2048;
    const BLOCK: usize = 128;
    const BLOCKS: usize = DIM / BLOCK;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let norm = &*kernels(0).norm;

    let x_host: Vec<f32> = (0..ROWS * DIM)
        .map(|i| (idx_f32(i) * 0.17).sin() * 2.5)
        .collect();
    let res_host: Vec<f32> = (0..ROWS * DIM)
        .map(|i| (idx_f32(i) * 0.11).cos() * 1.25)
        .collect();
    let w_host: Vec<f32> = (0..DIM)
        .map(|i| idx_f32(i % 64).mul_add(0.02, 0.5))
        .collect();
    let qplan = QuantNormPlan {
        rows: ROWS,
        dimension: DIM,
        epsilon: EPSILON,
        offset: 0.25,
    };

    verify_standalone_norm_fp8_block(
        &device,
        norm,
        &qplan,
        (&x_host, &w_host),
        (ROWS, DIM, BLOCK),
    );

    let d_w = device.upload(w_host.clone()).expect("w");
    let d_x_inplace = device.upload(x_host.clone()).expect("x_inplace");
    let d_res = device.upload(res_host.clone()).expect("res");
    let d_sentinel = device.upload(vec![-99.0f32; ROWS * DIM]).expect("sentinel");
    let d_codes_fused = device.zeros::<f8e4m3fn>(ROWS * DIM).expect("codes_fused");
    let d_scales_fused = device.zeros::<f32>(ROWS * BLOCKS).expect("scales_fused");
    run_graph(&device, |rec| {
        norm.fp8_block(
            rec,
            &qplan,
            (false, false),
            NormFp8BlockBuffers {
                out: d_sentinel.buffer(),
                codes: d_codes_fused.operand(),
                scales: d_scales_fused.buffer(),
                x: d_x_inplace.buffer(),
                weight: d_w.buffer(),
                residual: Some((d_res.buffer(), d_x_inplace.buffer())),
            },
        )
    })
    .expect("norm fp8_block add inplace");

    let sum_ref: Vec<f32> = x_host
        .iter()
        .zip(res_host.iter())
        .map(|(a, b)| a + b)
        .collect();
    assert_close(
        &device.read(&d_x_inplace).expect("res_out"),
        &sum_ref,
        PARITY_TOL,
        "fp8_block_res_out",
    );
    assert_eq!(
        device.read(&d_sentinel).expect("sentinel"),
        vec![-99.0f32; ROWS * DIM]
    );
    verify_fp8_block_norm(
        &sum_ref,
        &w_host,
        &device.read(&d_codes_fused).expect("codes_fused"),
        &device.read(&d_scales_fused).expect("scales_fused"),
        (ROWS, DIM, BLOCK, EPSILON, qplan.offset),
    );
}

fn verify_quant_mlp_down(
    device: &Device,
    down_plan: &DownPlan,
    prod_ref: &[f32],
    d_prod: &Allocation<f32>,
    out_rows: usize,
    cols: usize,
    fp4_group: usize,
) {
    let mlp = &kernels(0).mlp;
    let d_down = device.zeros::<f32>(out_rows).expect("down");

    let fp8_w: Vec<f8e4m3fn> = (0..out_rows * cols)
        .map(|i| f8e4m3fn::from_bits(if i % 3 == 0 { 0x38 } else { 0xc0 }))
        .collect();
    let fp8_scales = vec![0.5f32, 1.0, 1.5, 2.0];
    let d_fp8_w = device.upload(fp8_w.clone()).expect("fp8_w");
    let d_fp8_s = device.upload(fp8_scales.clone()).expect("fp8_s");
    run_graph(device, |rec| {
        mlp.down_after_product(
            rec,
            down_plan,
            d_down.buffer(),
            d_prod.buffer(),
            WeightRef::Fp8 {
                weight: d_fp8_w.operand(),
                scales: d_fp8_s.buffer(),
            },
        )
    })
    .expect("fp8 down");
    let fp8_ref: Vec<f32> = (0..out_rows)
        .map(|row| {
            let dot: f32 = (0..cols)
                .map(|col| fp8_e4m3_to_f32(fp8_w[row * cols + col].to_bits()) * prod_ref[col])
                .sum();
            dot * fp8_scales[row]
        })
        .collect();
    assert_close(
        &device.read(&d_down).expect("read fp8"),
        &fp8_ref,
        PARITY_TOL,
        "fp8_down",
    );

    let fp4_codes = vec![f4e2m1fnx2::from_bits(0x92); out_rows * (cols / 2)];
    let fp4_scales = vec![f8e4m3fn::from_bits(0x38); out_rows * (cols / fp4_group)];
    let inv_global = 0.25f32;
    let d_fp4_w = device.upload(fp4_codes.clone()).expect("fp4_w");
    let d_fp4_s = device.upload(fp4_scales.clone()).expect("fp4_s");
    run_graph(device, |rec| {
        mlp.down_after_product(
            rec,
            down_plan,
            d_down.buffer(),
            d_prod.buffer(),
            WeightRef::Fp4 {
                weight: d_fp4_w.operand(),
                scales: d_fp4_s.operand(),
                inverse_global: inv_global,
            },
        )
    })
    .expect("nvfp4 down");
    let fp4_ref: Vec<f32> = (0..out_rows)
        .map(|row| {
            let mut dot = 0.0f32;
            for pair in 0..(cols / 2) {
                let byte = fp4_codes[row * (cols / 2) + pair].to_bits();
                let scale = fp8_e4m3_to_f32(
                    fp4_scales[row * (cols / fp4_group) + (pair * 2) / fp4_group].to_bits(),
                );
                let lo = e2m1_nibble_to_f32(byte & 0x0f) * scale;
                let hi = e2m1_nibble_to_f32((byte >> 4) & 0x0f) * scale;
                dot = lo.mul_add(prod_ref[pair * 2], dot);
                dot = hi.mul_add(prod_ref[pair * 2 + 1], dot);
            }
            dot * inv_global
        })
        .collect();
    assert_close(
        &device.read(&d_down).expect("read fp4"),
        &fp4_ref,
        PARITY_TOL,
        "nvfp4_down",
    );
}

fn verify_bf16_mlp_sequence(
    device: &Device,
    down_plan: &DownPlan,
    prod_ref: &[f32],
    d_prod_pdl: &Allocation<f32>,
    out_rows: usize,
    cols: usize,
) {
    let mlp = &kernels(0).mlp;
    let res_in = vec![0.25f32; out_rows];
    let d_down = device.zeros::<f32>(out_rows).expect("down");
    let d_res_in = device.upload(res_in.clone()).expect("res_in");
    let d_res_out = device.zeros::<f32>(out_rows).expect("res_out");
    let bf16_w: Vec<bf16> = (0..out_rows * cols)
        .map(|i| bf16::from_f32((idx_f32(i) * 0.07).sin()))
        .collect();
    let d_bf16_w = device.upload(bf16_w.clone()).expect("bf16_w");

    run_graph(device, |rec| {
        mlp.down_after_product(
            rec,
            down_plan,
            d_down.buffer(),
            d_prod_pdl.buffer(),
            WeightRef::Dense(d_bf16_w.bf16_buffer()),
        )?;
        mlp.residual(rec, d_res_out.buffer(), d_down.buffer(), d_res_in.buffer())
    })
    .expect("bf16 down + residual");

    let bf16_ref: Vec<f32> = (0..out_rows)
        .map(|row| {
            (0..cols)
                .map(|col| bf16_w[row * cols + col].to_f32() * prod_ref[col])
                .sum::<f32>()
                + res_in[row]
        })
        .collect();
    assert_close(
        &device.read(&d_res_out).expect("read res"),
        &bf16_ref,
        5e-3,
        "bf16_down_res",
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_mlp_sequence_bf16_fp8_nvfp4() {
    const COLS: usize = 32;
    const OUT_ROWS: usize = 4;
    const FP4_GROUP: usize = 16;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let mlp = &kernels(0).mlp;

    let x_in: Vec<f32> = (0..COLS).map(|i| idx_f32(i).mul_add(0.1, -1.5)).collect();
    let norm_w = vec![1.25f32; COLS];
    let gate_in: Vec<f32> = (0..COLS).map(|i| (idx_f32(i) * 0.2).cos()).collect();
    let up_in: Vec<f32> = (0..COLS).map(|i| idx_f32(i).mul_add(0.03, 0.5)).collect();

    let d_x = device.upload(x_in.clone()).expect("x");
    let d_nw = device.upload(norm_w.clone()).expect("nw");
    let d_norm = device.zeros::<f32>(COLS).expect("norm");
    let d_gate = device.upload(gate_in.clone()).expect("gate");
    let d_up = device.upload(up_in.clone()).expect("up");
    let d_prod = device.zeros::<f32>(COLS).expect("prod");
    let d_prod_pdl = device.zeros::<f32>(COLS).expect("prod_pdl");

    let norm_ref = rms_norm_ref(&x_in, &norm_w, EPSILON, 0.0);
    let prod_ref: Vec<f32> = gate_in
        .iter()
        .zip(up_in.iter())
        .map(|(&gate_v, &up_v)| (gate_v / (1.0 + (-gate_v).exp())) * up_v)
        .collect();

    run_graph(&device, |rec| {
        mlp.row_norm(
            rec,
            &RowNormPlan {
                dimension: COLS,
                epsilon: EPSILON,
                offset: 0.0,
            },
            d_norm.buffer(),
            d_x.buffer(),
            d_nw.buffer(),
        )?;
        mlp.product(
            rec,
            ProductBuffers {
                out: d_prod.buffer(),
                gate: d_gate.buffer(),
                up: d_up.buffer(),
            },
        )?;
        mlp.signalling_product(
            rec,
            ProductBuffers {
                out: d_prod_pdl.buffer(),
                gate: d_gate.buffer(),
                up: d_up.buffer(),
            },
        )
    })
    .expect("norm + product");

    assert_close(
        &device.read(&d_norm).expect("read norm"),
        &norm_ref,
        PARITY_TOL,
        "row_norm",
    );
    assert_close(
        &device.read(&d_prod).expect("read prod"),
        &prod_ref,
        PARITY_TOL,
        "product",
    );
    assert_close(
        &device.read(&d_prod_pdl).expect("read pdl"),
        &prod_ref,
        PARITY_TOL,
        "signalling_product",
    );

    let down_plan = DownPlan {
        tile_rows: 16,
        tile_columns: 32,
        columns: COLS,
    };
    verify_bf16_mlp_sequence(&device, &down_plan, &prod_ref, &d_prod_pdl, OUT_ROWS, COLS);
    verify_quant_mlp_down(
        &device, &down_plan, &prod_ref, &d_prod, OUT_ROWS, COLS, FP4_GROUP,
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_rms_norm_warp_matches_scalar_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    for (rows, dim) in [(8usize, 64usize), (8, 128), (512, 128), (512, 256)] {
        let x: Vec<f32> = (0..rows * dim)
            .map(|i| (idx_f32(i % 37) - 18.0) * 0.05)
            .collect();
        let w: Vec<f32> = (0..dim)
            .map(|i| idx_f32(i % 13).mul_add(0.03, 0.5))
            .collect();
        let gate: Vec<f32> = (0..rows * dim)
            .map(|i| (idx_f32(i % 29) - 14.0) * 0.07)
            .collect();
        verify_gated_and_fusion_norm(&device, &x, &w, &gate, rows, dim);
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_rope_warp_matches_scalar_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let rope = &kernels(0).rope;
    for (heads, head_dim, half, lanes) in [(4usize, 128usize, 64usize, 128usize), (4, 256, 32, 128)]
    {
        let rows = lanes * heads;
        let x: Vec<f32> = (0..rows * head_dim)
            .map(|i| (idx_f32(i % 41) - 20.0) * 0.04)
            .collect();
        let freqs: Vec<f32> = (0..half).map(|p| 0.02 * idx_f32(p + 1)).collect();
        let meta = [17i32];

        let d_x = device.upload(x.clone()).expect("x");
        let d_freqs = device.upload(freqs.clone()).expect("freqs");
        let d_meta = device.upload(meta.to_vec()).expect("meta");
        let d_out = device.zeros::<f32>(rows * head_dim).expect("out");

        run_graph(&device, |rec| {
            rope.rope(
                rec,
                &RopePlan {
                    mode: RopeMode::Prompt,
                    rows,
                    heads,
                    head_dim,
                    half,
                },
                RopeBuffers {
                    out: d_out.buffer(),
                    x: d_x.buffer(),
                    frequencies: d_freqs.buffer(),
                    axes: None,
                    metadata: d_meta.buffer(),
                },
            )
        })
        .expect("run rope_warp");

        let positions: Vec<f32> = (0..rows)
            .flat_map(|r| iter::repeat_n(small_i32_f32(meta[0] + small_i32(r / heads)), half))
            .collect();
        let want = rope_reference(&x, &freqs, &positions, rows, head_dim, half);
        let got = device.read(&d_out).expect("read out");
        assert_close(&got, &want, PARITY_TOL, "rope_warp_prompt");
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_norm_rope_matches_scalar_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let rope = &kernels(0).rope;
    for (heads, head_dim, half, lanes, use_axes) in [
        (4usize, 64usize, 32usize, 8usize, false),
        (4, 128, 64, 128, false),
        (4, NORM_ROPE_MAX_HEAD_DIM, 32, 128, false),
        (4, 32, 8, 2, false),
        (4, 128, 64, 64, true),
    ] {
        let rows = lanes * heads;
        let x: Vec<f32> = (0..rows * head_dim)
            .map(|i| (idx_f32(i % 43) - 21.0) * 0.05)
            .collect();
        let weight: Vec<f32> = (0..head_dim)
            .map(|i| idx_f32(i % 11).mul_add(0.04, 0.7))
            .collect();
        let freqs: Vec<f32> = (0..half).map(|p| 0.015 * idx_f32(p + 1)).collect();
        let axes: Vec<i32> = (0..half).map(|p| small_i32(p % 3)).collect();
        let metadata: Vec<i32> = if use_axes {
            (0..lanes)
                .flat_map(|l| {
                    let li = small_i32(l);
                    [li + 3, li * 2 + 5, li + 9]
                })
                .collect()
        } else {
            vec![13]
        };

        let d_x = device.upload(x.clone()).expect("x");
        let d_w = device.upload(weight.clone()).expect("weight");
        let d_freqs = device.upload(freqs.clone()).expect("freqs");
        let d_axes = device.upload(axes.clone()).expect("axes");
        let d_meta = device.upload(metadata.clone()).expect("meta");
        let d_out = device.zeros::<f32>(rows * head_dim).expect("out");

        let mode = if use_axes {
            RopeMode::PromptAxes
        } else {
            RopeMode::Prompt
        };
        run_graph(&device, |rec| {
            rope.norm_rope(
                rec,
                &NormRopePlan {
                    rope: RopePlan {
                        mode,
                        rows,
                        heads,
                        head_dim,
                        half,
                    },
                    epsilon: EPSILON,
                    offset: ONE,
                },
                NormRopeBuffers {
                    out: d_out.buffer(),
                    x: d_x.buffer(),
                    weight: d_w.buffer(),
                    frequencies: d_freqs.buffer(),
                    axes: use_axes.then(|| d_axes.buffer()),
                    metadata: d_meta.buffer(),
                },
            )
        })
        .expect("run norm_rope");

        let mut normed = Vec::with_capacity(rows * head_dim);
        for row in 0..rows {
            normed.extend(rms_norm_ref(
                &x[row * head_dim..(row + 1) * head_dim],
                &weight,
                EPSILON,
                ONE,
            ));
        }
        let positions: Vec<f32> = (0..rows)
            .flat_map(|r| {
                let lane = r / heads;
                let meta = &metadata;
                let ax = &axes;
                (0..half).map(move |p| {
                    if use_axes {
                        small_i32_f32(meta[lane * 3 + usize::try_from(ax[p]).expect("axis")])
                    } else {
                        small_i32_f32(meta[0] + small_i32(lane))
                    }
                })
            })
            .collect();
        let want = rope_reference(&normed, &freqs, &positions, rows, head_dim, half);
        let got = device.read(&d_out).expect("read norm_rope");
        assert_close(&got, &want, PARITY_TOL, "norm_rope");
    }
}

fn verify_bf16_norm(device: &Device, rows: usize, dim: usize, gated: bool) {
    let x_bf16: Vec<bf16> = (0..rows * dim)
        .map(|i| bf16::from_f32(idx_f32(i).mul_add(0.01, -0.5)))
        .collect();
    let x_host: Vec<f32> = x_bf16.iter().map(|value| value.to_f32()).collect();
    let weight: Vec<f32> = (0..dim).map(|i| idx_f32(i).mul_add(0.002, 1.0)).collect();
    let gate_bf16: Vec<bf16> = (0..rows * dim)
        .map(|i| bf16::from_f32(idx_f32(i).mul_add(0.02, -0.25)))
        .collect();
    let gate_host: Vec<f32> = gate_bf16.iter().map(|value| value.to_f32()).collect();
    let d_x = device.upload(x_bf16).expect("bf16 x");
    let d_weight = device.upload(weight.clone()).expect("bf16 weight");
    let d_gate = device.upload(gate_bf16).expect("bf16 gate");
    let d_out = device.zeros::<bf16>(rows * dim).expect("bf16 norm out");
    let norm = &kernels(0).norm;
    run_graph(device, |rec| {
        norm.norm_bf16(
            rec,
            &NormPlan {
                layout: NormLayout::Block,
                rows,
                dimension: dim,
                gated,
                epsilon: EPSILON,
                offset: 1.0,
                occupancy: Some(1),
            },
            NormBf16Buffers {
                out: d_out.bf16_buffer(),
                x: d_x.bf16_buffer(),
                weight: d_weight.buffer(),
                gate: d_gate.bf16_buffer(),
            },
        )
    })
    .expect("bf16 norm");
    let got = device.read(&d_out).expect("read bf16 norm");
    for row in 0..rows {
        let base = rms_norm_ref(&x_host[row * dim..(row + 1) * dim], &weight, EPSILON, 1.0);
        for col in 0..dim {
            let mut expected = base[col];
            if gated {
                let gate = gate_host[row * dim + col];
                expected *= gate / (1.0 + (-gate).exp());
            }
            // The output is stored in BF16, so the reference rounds like it.
            let expected = bf16::from_f32(expected).to_f32();
            let actual = got[row * dim + col].to_f32();
            assert!(
                (actual - expected).abs() <= 0.05,
                "bf16 norm {rows}x{dim} gated={gated} at {row},{col}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_bf16_norm_matches_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    verify_bf16_norm(&device, 3, 8, false);
    verify_bf16_norm(&device, 130, 8, false);
    verify_bf16_norm(&device, 2, 300, true);
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_bf16_norm_rope_matches_scalar_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let rope = &kernels(0).rope;
    for (heads, head_dim, half, lanes, use_axes) in [
        (4usize, 64usize, 32usize, 8usize, false),
        (4, 128, 64, 128, false),
        (4, 32, 8, 2, true),
    ] {
        let rows = lanes * heads;
        let x_bf16: Vec<bf16> = (0..rows * head_dim)
            .map(|i| bf16::from_f32((idx_f32(i % 43) - 21.0) * 0.05))
            .collect();
        let x: Vec<f32> = x_bf16.iter().map(|value| value.to_f32()).collect();
        let weight: Vec<f32> = (0..head_dim)
            .map(|i| idx_f32(i % 11).mul_add(0.04, 0.7))
            .collect();
        let freqs: Vec<f32> = (0..half).map(|p| 0.015 * idx_f32(p + 1)).collect();
        let axes: Vec<i32> = (0..half).map(|p| small_i32(p % 3)).collect();
        let metadata: Vec<i32> = if use_axes {
            (0..lanes)
                .flat_map(|l| {
                    let li = small_i32(l);
                    [li + 3, li * 2 + 5, li + 9]
                })
                .collect()
        } else {
            vec![13]
        };
        let d_x = device.upload(x_bf16).expect("bf16 norm rope x");
        let d_w = device.upload(weight.clone()).expect("weight");
        let d_freqs = device.upload(freqs.clone()).expect("freqs");
        let d_axes = device.upload(axes.clone()).expect("axes");
        let d_meta = device.upload(metadata.clone()).expect("meta");
        let d_out = device.zeros::<bf16>(rows * head_dim).expect("out");
        let mode = if use_axes {
            RopeMode::PromptAxes
        } else {
            RopeMode::Prompt
        };
        run_graph(&device, |rec| {
            rope.norm_rope_bf16(
                rec,
                &NormRopePlan {
                    rope: RopePlan {
                        mode,
                        rows,
                        heads,
                        head_dim,
                        half,
                    },
                    epsilon: EPSILON,
                    offset: ONE,
                },
                NormRopeBf16Buffers {
                    out: d_out.bf16_buffer(),
                    x: d_x.bf16_buffer(),
                    weight: d_w.buffer(),
                    frequencies: d_freqs.buffer(),
                    axes: use_axes.then(|| d_axes.buffer()),
                    metadata: d_meta.buffer(),
                },
            )
        })
        .expect("run bf16 norm_rope");
        let mut normed = Vec::with_capacity(rows * head_dim);
        for row in 0..rows {
            normed.extend(rms_norm_ref(
                &x[row * head_dim..(row + 1) * head_dim],
                &weight,
                EPSILON,
                ONE,
            ));
        }
        let meta = &metadata;
        let ax = &axes;
        let positions: Vec<f32> = (0..rows)
            .flat_map(|r| {
                let lane = r / heads;
                (0..half).map(move |p| {
                    if use_axes {
                        small_i32_f32(meta[lane * 3 + usize::try_from(ax[p]).expect("axis")])
                    } else {
                        small_i32_f32(meta[0] + small_i32(lane))
                    }
                })
            })
            .collect();
        let want: Vec<f32> = rope_reference(&normed, &freqs, &positions, rows, head_dim, half)
            .into_iter()
            .map(|value| bf16::from_f32(value).to_f32())
            .collect();
        let got: Vec<f32> = device
            .read(&d_out)
            .expect("read bf16 norm_rope")
            .iter()
            .map(|value| value.to_f32())
            .collect();
        assert_close(&got, &want, 0.02, "bf16 norm_rope");
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_bf16_rope_matches_scalar_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let rope = &kernels(0).rope;
    for (dim, half, mode) in [
        (10usize, 4usize, RopeMode::Single),
        (600, 4, RopeMode::Prompt),
    ] {
        const ROWS: usize = 4;
        const HEADS: usize = 2;
        let x_bf16: Vec<bf16> = (0..ROWS * dim)
            .map(|i| bf16::from_f32(idx_f32(i % 43).mul_add(0.15, -1.2)))
            .collect();
        let x: Vec<f32> = x_bf16.iter().map(|value| value.to_f32()).collect();
        let freqs: Vec<f32> = (0..half).map(|p| idx_f32(p).mul_add(0.25, 0.125)).collect();
        let metadata = vec![3i32];
        let d_x = device.upload(x_bf16).expect("bf16 rope x");
        let d_freq = device.upload(freqs.clone()).expect("freq");
        let d_meta = device.upload(metadata).expect("meta");
        let d_out = device.zeros::<bf16>(ROWS * dim).expect("bf16 rope out");
        let plan = RopePlan {
            mode,
            rows: ROWS,
            heads: HEADS,
            head_dim: dim,
            half,
        };
        run_graph(&device, |rec| {
            rope.rope_bf16(
                rec,
                &plan,
                RopeBf16Buffers {
                    out: d_out.bf16_buffer(),
                    x: d_x.bf16_buffer(),
                    frequencies: d_freq.buffer(),
                    axes: None,
                    metadata: d_meta.buffer(),
                },
            )
        })
        .expect("run bf16 rope");
        let positions: Vec<f32> = if mode == RopeMode::Prompt {
            (0..ROWS * half)
                .map(|i| 3.0 + idx_f32((i / half) / HEADS))
                .collect()
        } else {
            vec![3.0; ROWS * half]
        };
        let want: Vec<f32> = rope_reference(&x, &freqs, &positions, ROWS, dim, half)
            .into_iter()
            .map(|value| bf16::from_f32(value).to_f32())
            .collect();
        let got: Vec<f32> = device
            .read(&d_out)
            .expect("read bf16 rope")
            .iter()
            .map(|value| value.to_f32())
            .collect();
        assert_close(&got, &want, 0.02, "bf16 rope");
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_bf16_mlp_product_matches_reference() {
    const LEN: usize = 257;
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let gate_host: Vec<bf16> = (0..LEN)
        .map(|i| bf16::from_f32(idx_f32(i % 43).mul_add(0.05, -1.0)))
        .collect();
    let up_host: Vec<bf16> = (0..LEN)
        .map(|i| bf16::from_f32(idx_f32(i % 41).mul_add(0.03, 0.5)))
        .collect();
    let d_gate = device.upload(gate_host.clone()).expect("gate");
    let d_up = device.upload(up_host.clone()).expect("up");
    let d_out = device.zeros::<bf16>(LEN).expect("out");
    let mlp = &kernels(0).mlp;
    run_graph(&device, |rec| {
        mlp.product_bf16(
            rec,
            ProductBf16Buffers {
                out: d_out.bf16_buffer(),
                gate: d_gate.bf16_buffer(),
                up: d_up.bf16_buffer(),
            },
        )
    })
    .expect("bf16 mlp product");
    let got = device.read(&d_out).expect("read bf16 mlp product");
    for (index, (actual, (gate, up))) in got.iter().zip(gate_host.iter().zip(&up_host)).enumerate()
    {
        let g = gate.to_f32();
        let want = bf16::from_f32((g / (1.0 + (-g).exp())) * up.to_f32());
        assert!(
            (actual.to_f32() - want.to_f32()).abs() <= 0.02,
            "bf16 mlp product index {index}: {} vs {}",
            actual.to_f32(),
            want.to_f32()
        );
    }
}

fn verify_fp4_norm_outputs(
    (rows, dim, input_global): (usize, usize, f32),
    (with_residual, write_dense): (bool, bool),
    (norm_src, w_host): (&[f32], &[f32]),
    (got_out, got_codes, got_scales): (&[f32], &[f4e2m1fnx2], &[f8e4m3fn]),
) {
    const FP4_GROUP: usize = 16;
    for row in 0..rows {
        let row_ref = rms_norm_ref(
            &norm_src[row * dim..(row + 1) * dim],
            w_host,
            EPSILON,
            1.0f32,
        );
        if write_dense {
            assert_close(
                &got_out[row * dim..(row + 1) * dim],
                &row_ref,
                PARITY_TOL,
                "fp4 dense",
            );
        } else {
            assert!(
                got_out[row * dim..(row + 1) * dim]
                    .iter()
                    .all(|&v| v.to_bits() == (-99.0f32).to_bits()),
                "write_dense=false must not write dense output"
            );
        }
        for grp in 0..(dim / FP4_GROUP) {
            let group_slice = &row_ref[grp * FP4_GROUP..(grp + 1) * FP4_GROUP];
            let group_max = group_slice.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let want_scale_f32 = (group_max * input_global / 6.0f32).min(448.0f32);
            let got_scale_f32 =
                fp8_e4m3_to_f32(got_scales[row * (dim / FP4_GROUP) + grp].to_bits());
            let scale_tol = (want_scale_f32 * 0.08).max(1.0e-3);
            assert!(
                (got_scale_f32 - want_scale_f32).abs() <= scale_tol,
                "fp4 scale mismatch ({rows}x{dim} res={with_residual} dense={write_dense}) row={row} grp={grp}: got={got_scale_f32} want={want_scale_f32}"
            );
            let scale = got_scale_f32 / input_global;
            let check_val = |dec: f32, expected: f32, col: usize| {
                let q = if scale > 0.0 {
                    (expected / scale).abs()
                } else {
                    0.0
                };
                let step_tol = if q <= 2.0 {
                    0.26 * scale
                } else if q <= 4.0 {
                    0.52 * scale
                } else {
                    1.02 * scale
                };
                let tol = step_tol.max(1.0e-3);
                assert!(
                    (dec - expected).abs() <= tol,
                    "fp4 dec mismatch ({rows}x{dim} res={with_residual} dense={write_dense}) row={row} grp={grp} col={col}: dec={dec} ref={expected} scale={scale} tol={tol}"
                );
            };
            for pair in 0..(FP4_GROUP / 2) {
                let packed = got_codes[row * (dim / 2) + grp * (FP4_GROUP / 2) + pair].to_bits();
                let dec0 = e2m1_nibble_to_f32(packed & 0x0f) * scale;
                let dec1 = e2m1_nibble_to_f32((packed >> 4) & 0x0f) * scale;
                let col0 = grp * FP4_GROUP + pair * 2;
                check_val(dec0, row_ref[col0], col0);
                check_val(dec1, row_ref[col0 + 1], col0 + 1);
            }
        }
    }
}

fn check_fp4_norm_case(
    device: &Device,
    (rows, dim, input_global): (usize, usize, f32),
    with_residual: bool,
    write_dense: bool,
) {
    const FP4_GROUP: usize = 16;
    let norm = kernels(0).norm;
    let elems = rows * dim;
    let x_host: Vec<f32> = (0..elems)
        .map(|i| idx_f32((i * 7 + 3) % 29).mul_add(0.11, -1.4))
        .collect();
    let r_host: Vec<f32> = (0..elems)
        .map(|i| idx_f32((i * 5 + 1) % 23).mul_add(0.09, -0.9))
        .collect();
    let w_host: Vec<f32> = (0..dim)
        .map(|i| idx_f32((i * 3 + 2) % 17).mul_add(0.06, 0.4))
        .collect();
    let d_x = device.upload(x_host.clone()).expect("x");
    let d_r = device.upload(r_host.clone()).expect("r");
    let d_res_out = device.zeros::<f32>(elems).expect("res_out");
    let d_w = device.upload(w_host.clone()).expect("w");
    let d_out = device.upload(vec![-99.0f32; elems]).expect("out sentinel");
    let d_codes = device.zeros::<f4e2m1fnx2>(rows * (dim / 2)).expect("codes");
    let d_scales = device
        .zeros::<f8e4m3fn>(rows * (dim / FP4_GROUP))
        .expect("scales");
    let qplan = QuantNormPlan {
        rows,
        dimension: dim,
        epsilon: EPSILON,
        offset: 1.0f32,
    };
    run_graph(device, |rec| {
        norm.fp4(
            rec,
            &qplan,
            (input_global, write_dense),
            NormFp4Buffers {
                out: d_out.buffer(),
                codes: d_codes.operand(),
                scales: d_scales.operand(),
                x: d_x.buffer(),
                weight: d_w.buffer(),
                residual: with_residual.then_some((d_r.buffer(), d_res_out.buffer())),
            },
        )
    })
    .expect("core_norm_fp4");

    let norm_src: Vec<f32> = if with_residual {
        let want_res: Vec<f32> = x_host.iter().zip(&r_host).map(|(a, b)| a + b).collect();
        let got_res = device.read(&d_res_out).expect("read res_out");
        assert_close(&got_res, &want_res, PARITY_TOL, "fp4 res_out");
        want_res
    } else {
        x_host
    };
    let got_out = device.read(&d_out).expect("read out");
    let got_codes = device.read(&d_codes).expect("read codes");
    let got_scales = device.read(&d_scales).expect("read scales");
    verify_fp4_norm_outputs(
        (rows, dim, input_global),
        (with_residual, write_dense),
        (&norm_src, &w_host),
        (&got_out, &got_codes, &got_scales),
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_core_norm_fp4_fused_residual_and_no_dense_parity() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    // Vectorized float4 register-cached fast path (dim = 5120).
    check_fp4_norm_case(&device, (1, 5120, 2.0), false, true);
    check_fp4_norm_case(&device, (3, 5120, 2.0), true, false);
    check_fp4_norm_case(&device, (64, 5120, 1.5), true, true);
    // Scalar fallback (dim = 8208 > NORM_CACHE_VECS * 256 * 4 = 8192).
    check_fp4_norm_case(&device, (2, 8208, 2.0), true, false);
}

fn verify_fp8_row_outputs(
    device: &Device,
    (rows, dim, with_residual, write_dense): (usize, usize, bool, bool),
    ref_in_host: &[f32],
    (d_res_out, d_out, d_scales, d_codes): (
        &Allocation<f32>,
        &Allocation<f32>,
        &Allocation<f32>,
        &Allocation<f8e4m3fn>,
    ),
    (d_want_out, d_want_scales, d_want_codes): (
        &Allocation<f32>,
        &Allocation<f32>,
        &Allocation<f8e4m3fn>,
    ),
) {
    if with_residual {
        let got_res = device.read(d_res_out).expect("read res_out");
        assert_close(&got_res, ref_in_host, PARITY_TOL, "fp8_row res_out");
    }
    let got_out = device.read(d_out).expect("read out");
    if write_dense {
        let want_out = device.read(d_want_out).expect("read ref_out");
        assert_close(&got_out, &want_out, PARITY_TOL, "fp8_row out");
    } else {
        let sentinel = (-99.0f32).to_bits();
        assert!(
            got_out.iter().all(|v| v.to_bits() == sentinel),
            "fp8_row out modified when write_dense=false"
        );
    }
    let got_scales = device.read(d_scales).expect("read scales");
    let want_scales = device.read(d_want_scales).expect("read ref_scales");
    assert_close(&got_scales, &want_scales, PARITY_TOL, "fp8_row scales");
    let got_codes: Vec<u8> = device
        .read(d_codes)
        .expect("read codes")
        .into_iter()
        .map(|v| v.0)
        .collect();
    let want_codes: Vec<u8> = device
        .read(d_want_codes)
        .expect("read ref_codes")
        .into_iter()
        .map(|v| v.0)
        .collect();
    assert_eq!(
        got_codes, want_codes,
        "fp8_row codes mismatch ({rows}x{dim} res={with_residual} dense={write_dense})"
    );
}

fn check_fp8_row_norm_case(
    device: &Device,
    (rows, dim): (usize, usize),
    with_residual: bool,
    write_dense: bool,
) {
    let norm = kernels(0).norm;
    let proj = kernels(0).projection;
    let elems = rows * dim;
    let x_host: Vec<f32> = (0..elems)
        .map(|i| idx_f32((i * 7 + 3) % 29).mul_add(0.11, -1.4))
        .collect();
    let r_host: Vec<f32> = (0..elems)
        .map(|i| idx_f32((i * 5 + 1) % 23).mul_add(0.09, -0.9))
        .collect();
    let w_host: Vec<f32> = (0..dim)
        .map(|i| idx_f32((i * 3 + 2) % 17).mul_add(0.06, 0.4))
        .collect();
    let d_x = device.upload(x_host.clone()).expect("x");
    let d_r = device.upload(r_host.clone()).expect("r");
    let d_res_out = device.zeros::<f32>(elems).expect("res_out");
    let d_w = device.upload(w_host).expect("w");
    let d_out = device.upload(vec![-99.0f32; elems]).expect("out sentinel");
    let d_codes = device.zeros::<f8e4m3fn>(elems).expect("codes");
    let d_scales = device.zeros::<f32>(rows).expect("scales");
    let ref_in_host: Vec<f32> = if with_residual {
        x_host.iter().zip(&r_host).map(|(a, b)| a + b).collect()
    } else {
        x_host
    };
    let d_ref_in = device.upload(ref_in_host.clone()).expect("ref_in");
    let d_want_out = device.zeros::<f32>(elems).expect("ref_out");
    let d_want_codes = device.zeros::<f8e4m3fn>(elems).expect("ref_codes");
    let d_want_scales = device.zeros::<f32>(rows).expect("ref_scales");
    let qplan = QuantNormPlan {
        rows,
        dimension: dim,
        epsilon: EPSILON,
        offset: 1.0f32,
    };
    run_graph(device, |rec| {
        norm.fp8_row(
            rec,
            &qplan,
            write_dense,
            NormFp8RowBuffers {
                out: d_out.buffer(),
                codes: d_codes.operand(),
                scales: d_scales.buffer(),
                x: d_x.buffer(),
                weight: d_w.buffer(),
                residual: with_residual.then_some((d_r.buffer(), d_res_out.buffer())),
            },
        )?;
        norm.maximum(
            rec,
            &qplan,
            NormMaximumBuffers {
                out: d_want_out.buffer(),
                maximum: d_want_scales.buffer(),
                x: d_ref_in.buffer(),
                weight: d_w.buffer(),
            },
        )?;
        proj.quantize_fp8(
            rec,
            &Fp8QuantPlan {
                kind: Fp8QuantKind::Whole,
                rows,
                columns: dim,
            },
            d_want_codes.operand(),
            d_want_scales.buffer(),
            d_want_out.buffer(),
        )
    })
    .expect("core_norm_fp8_row parity graph");
    verify_fp8_row_outputs(
        device,
        (rows, dim, with_residual, write_dense),
        &ref_in_host,
        (&d_res_out, &d_out, &d_scales, &d_codes),
        (&d_want_out, &d_want_scales, &d_want_codes),
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_core_norm_fp8_row_fused_residual_and_no_dense_parity() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    // Vectorized float4 register-cached fast path (dim = 5120).
    check_fp8_row_norm_case(&device, (1, 5120), false, true);
    check_fp8_row_norm_case(&device, (3, 5120), true, false);
    check_fp8_row_norm_case(&device, (64, 5120), true, true);
    // Scalar fallback (dim = 8208 > NORM_CACHE_VECS * 256 * 4 = 8192).
    check_fp8_row_norm_case(&device, (2, 8208), true, false);
}
