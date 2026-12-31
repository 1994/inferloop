use crate::aot::kernels;
use crate::aot::runtime::{Allocation, Device, bf16, f8e4m3fn};
use crate::contract::draft::{
    DRAFT_ROW_TILE, DraftAddNorm, DraftAttention, DraftConv, DraftDraws, DraftNorm,
    DraftProjection, DraftRingStore, DraftRope, DraftSplit, DraftTop, DraftWalk,
};
use crate::contract::kernels::{ExpertWeight, Moe};
use crate::contract::plan::{
    BinaryOp, ExpertPlan, MediaFeatureRowsPlan, RoutePlan, SplitPlan, UnaryOp,
};
use crate::contract::recording::Recording;
use crate::contract::vision::{Gelu, Pack, VisionDense, VisionNorm, VisionRope};
use infer_core::Result;

const TOL: f32 = 1e-4;
const COARSE_TOL: f32 = 5e-3;
const EPS: f32 = 1e-5;

fn idx_f32(index: usize) -> f32 {
    f32::from(u16::try_from(index).expect("small test index"))
}

fn route_expert_idx(value: f32, experts: usize) -> usize {
    (0..experts)
        .find(|&expert| (idx_f32(expert) - value).abs() < 0.01)
        .expect("valid routed expert index")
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

fn rms_norm_ref(input: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = input.iter().map(|val| val * val).sum::<f32>() / idx_f32(input.len());
    let inv = 1.0 / (mean_sq + eps).sqrt();
    input
        .iter()
        .zip(weight.iter())
        .map(|(&val, &scale)| val * inv * scale)
        .collect()
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_state_ops() {
    const ROWS: usize = 3;
    const DIM: usize = 8;
    const FIELDS: usize = 5;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let state = &kernels(0).state;

    let input: Vec<f32> = (0..ROWS * DIM)
        .map(|i| idx_f32(i).mul_add(0.15, -1.5))
        .collect();
    let other: Vec<f32> = (0..ROWS * DIM)
        .map(|i| idx_f32(i).mul_add(0.1, 0.25))
        .collect();
    let metadata = vec![0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0];
    let d_in = device.upload(input.clone()).expect("in");
    let d_other = device.upload(other.clone()).expect("other");
    let d_feat = device.upload(vec![2.5f32; ROWS * DIM]).expect("feat");
    let d_meta = device.upload(metadata).expect("meta");
    let d_scalar = device.upload(vec![2.5f32]).expect("scalar");
    let d_out = device.zeros::<f32>(ROWS * DIM).expect("out");
    let d_split_out = device.zeros::<f32>(ROWS * 4).expect("split_out");

    run_graph(&device, |rec| {
        state.unary(rec, UnaryOp::Silu, d_out.buffer(), d_in.buffer())
    })
    .expect("unary silu");
    let silu_ref: Vec<f32> = input.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
    assert_close(&device.read(&d_out).expect("read"), &silu_ref, TOL, "silu");

    run_graph(&device, |rec| {
        state.binary(
            rec,
            BinaryOp::Multiply,
            d_out.buffer(),
            d_in.buffer(),
            d_other.buffer(),
        )
    })
    .expect("binary mul");
    let mul_ref: Vec<f32> = input
        .iter()
        .zip(other.iter())
        .map(|(&a, &b)| a * b)
        .collect();
    assert_close(&device.read(&d_out).expect("read"), &mul_ref, TOL, "mul");

    run_graph(&device, |rec| {
        state.media_feature_rows(
            rec,
            &MediaFeatureRowsPlan {
                rows: ROWS,
                dimension: DIM,
                fields: FIELDS,
            },
            d_out.buffer(),
            d_in.buffer(),
            (d_feat.buffer(), d_meta.buffer()),
        )
    })
    .expect("media_feature_rows");
    let got_media = device.read(&d_out).expect("read media");
    for row in 0..ROWS {
        let delta = if row == 1 { 0.0 } else { 2.5 };
        for col in 0..DIM {
            let idx = row * DIM + col;
            assert!((got_media[idx] - (input[idx] + delta)).abs() <= TOL);
        }
    }

    run_graph(&device, |rec| {
        state.scale(rec, d_out.buffer(), d_in.buffer(), d_scalar.buffer())?;
        state.split(
            rec,
            &SplitPlan {
                rows: ROWS,
                stride: DIM,
                width: 4,
                part: 1,
            },
            d_split_out.buffer(),
            d_out.buffer(),
        )?;
        state.clear(rec, d_out.buffer())
    })
    .expect("scale + split + clear");
    let got_split = device.read(&d_split_out).expect("read split");
    for row in 0..ROWS {
        for col in 0..4 {
            let expected = input[row * DIM + 4 + col] * 2.5;
            assert!((got_split[row * 4 + col] - expected).abs() <= TOL);
        }
    }
    assert_eq!(
        device.read(&d_out).expect("read clear"),
        vec![0.0f32; ROWS * DIM]
    );
}

fn verify_vision_dense_and_gelu(device: &Device) {
    const ROWS: usize = 2;
    const COLS: usize = 20;
    const OUTS: usize = 6;

    let vision = &kernels(0).vision;
    let x_host: Vec<f32> = (0..ROWS * COLS)
        .map(|i| idx_f32(i).mul_add(0.05, -0.8))
        .collect();
    let w_host: Vec<bf16> = (0..OUTS * COLS)
        .map(|i| bf16::from_f32((idx_f32(i) * 0.1).sin()))
        .collect();
    let b_host: Vec<bf16> = (0..OUTS)
        .map(|i| bf16::from_f32(idx_f32(i) * 0.1))
        .collect();

    let d_x = device.upload(x_host.clone()).expect("x");
    let d_w = device.upload(w_host.clone()).expect("w");
    let d_b = device.upload(b_host.clone()).expect("b");
    let d_dense_out = device.zeros::<f32>(ROWS * OUTS).expect("dense_out");

    run_graph(device, |rec| {
        vision.dense_bias(
            rec,
            VisionDense {
                out: d_dense_out.buffer(),
                input: d_x.buffer(),
                weight: d_w.bf16_buffer(),
                bias: d_b.bf16_buffer(),
                columns: COLS,
            },
        )
    })
    .expect("dense_bias");
    let mut dense_ref = vec![0.0f32; ROWS * OUTS];
    for row in 0..ROWS {
        for col in 0..OUTS {
            let dot: f32 = (0..COLS)
                .map(|k| x_host[row * COLS + k] * w_host[col * COLS + k].to_f32())
                .sum();
            dense_ref[row * OUTS + col] = dot + b_host[col].to_f32();
        }
    }
    assert_close(
        &device.read(&d_dense_out).expect("read dense"),
        &dense_ref,
        COARSE_TOL,
        "vision_dense_bias",
    );

    let d_gelu = device.zeros::<f32>(ROWS * COLS).expect("gelu");
    run_graph(device, |rec| {
        vision.gelu(rec, Gelu::Tanh, COLS, d_gelu.buffer(), d_x.buffer())
    })
    .expect("gelu tanh");
    let gelu_ref: Vec<f32> = x_host
        .iter()
        .map(|&v| {
            let cubic = 0.044_715f32 * v * v * v;
            0.5 * v * (1.0 + ((v + cubic) * 0.797_884_6f32).tanh())
        })
        .collect();
    assert_close(
        &device.read(&d_gelu).expect("read gelu"),
        &gelu_ref,
        TOL,
        "vision_gelu_tanh",
    );
}

fn verify_vision_layernorm_and_rope(device: &Device) {
    const ROWS: usize = 2;
    const TILE: usize = 32;
    const LN_DIM: usize = 18;
    const HALF: usize = 16;

    let vision = &kernels(0).vision;
    let mut ln_in = vec![0.0f32; ROWS * TILE];
    for row in 0..ROWS {
        for col in 0..LN_DIM {
            ln_in[row * TILE + col] = idx_f32(row * LN_DIM + col).mul_add(0.1, -0.5);
        }
    }
    let mut ln_w = vec![bf16::ZERO; TILE];
    let mut ln_b = vec![bf16::ZERO; TILE];
    for col in 0..LN_DIM {
        ln_w[col] = bf16::from_f32(idx_f32(col).mul_add(0.02, 1.0));
        ln_b[col] = bf16::from_f32(0.1);
    }
    let d_ln_in = device.upload(ln_in.clone()).expect("ln_in");
    let d_ln_w = device.upload(ln_w.clone()).expect("ln_w");
    let d_ln_b = device.upload(ln_b.clone()).expect("ln_b");
    let d_ln_out = device.zeros::<f32>(ROWS * TILE).expect("ln_out");
    run_graph(device, |rec| {
        vision.layernorm(
            rec,
            VisionNorm {
                out: d_ln_out.buffer(),
                input: d_ln_in.buffer(),
                weight: d_ln_w.bf16_buffer(),
                bias: d_ln_b.bf16_buffer(),
                dim: LN_DIM,
                tile: TILE,
                epsilon: EPS,
            },
        )
    })
    .expect("layernorm");
    let got_ln = device.read(&d_ln_out).expect("read ln");
    for row in 0..ROWS {
        let slice = &ln_in[row * TILE..row * TILE + LN_DIM];
        let mean = slice.iter().sum::<f32>() / idx_f32(LN_DIM);
        let var = slice.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / idx_f32(LN_DIM);
        let inv = 1.0 / (var + EPS).sqrt();
        for col in 0..LN_DIM {
            let want = ((slice[col] - mean) * inv).mul_add(ln_w[col].to_f32(), ln_b[col].to_f32());
            assert!((got_ln[row * TILE + col] - want).abs() <= COARSE_TOL);
        }
        assert!((got_ln[row * TILE + TILE - 1]).abs() <= TOL);
    }

    let rope_in = vec![1.0f32; ROWS * 2 * HALF];
    let cos_tbl = vec![0.0f32; ROWS * 2 * HALF];
    let sin_tbl = vec![1.0f32; ROWS * 2 * HALF];
    let d_rope_in = device.upload(rope_in).expect("rin");
    let d_cos_tbl = device.upload(cos_tbl).expect("cos");
    let d_sin_tbl = device.upload(sin_tbl).expect("sin");
    let d_rope_out = device.zeros::<f32>(ROWS * 2 * HALF).expect("rout");
    run_graph(device, |rec| {
        vision.rope(
            rec,
            VisionRope {
                out: d_rope_out.buffer(),
                input: d_rope_in.buffer(),
                cosines: d_cos_tbl.buffer(),
                sines: d_sin_tbl.buffer(),
                rows: ROWS,
                half: HALF,
                real_half: Some(4),
            },
        )
    })
    .expect("vision rope");
    let got_rope = device.read(&d_rope_out).expect("read rope");
    assert!((got_rope[0] + 1.0).abs() <= TOL);
    assert!((got_rope[HALF] - 1.0).abs() <= TOL);
    assert!((got_rope[4]).abs() <= TOL);
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_vision_ops() {
    const COMPACT_W: usize = 96;
    const WIDE_W: usize = 128;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let vision = &kernels(0).vision;
    verify_vision_dense_and_gelu(&device);
    verify_vision_layernorm_and_rope(&device);

    let compact_in: Vec<f32> = (0..2 * COMPACT_W)
        .map(|i| idx_f32(i % COMPACT_W) + 1.0)
        .collect();
    let d_cmp = device.upload(compact_in.clone()).expect("cmp");
    let d_wide = device.zeros::<f32>(2 * WIDE_W).expect("wide");
    let d_roundtrip = device.zeros::<f32>(2 * COMPACT_W).expect("rt");
    run_graph(&device, |rec| {
        vision.pack(rec, Pack::Wide, 2, d_wide.buffer(), d_cmp.buffer())?;
        vision.pack(rec, Pack::Compact, 2, d_roundtrip.buffer(), d_wide.buffer())
    })
    .expect("pack wide/compact");
    let got_wide = device.read(&d_wide).expect("read wide");
    let got_roundtrip = device.read(&d_roundtrip).expect("read rt");
    for row in 0..2 {
        for col in 0..36 {
            assert!(
                (got_wide[row * WIDE_W + col] - compact_in[row * COMPACT_W + col]).abs() <= TOL
            );
            assert!(
                (got_roundtrip[row * COMPACT_W + col] - compact_in[row * COMPACT_W + col]).abs()
                    <= TOL
            );
        }
        assert!((got_wide[row * WIDE_W + 40]).abs() <= TOL);
        for col in 48..84 {
            assert!(
                (got_wide[row * WIDE_W + col + 16] - compact_in[row * COMPACT_W + col]).abs()
                    <= TOL
            );
            assert!(
                (got_roundtrip[row * COMPACT_W + col] - compact_in[row * COMPACT_W + col]).abs()
                    <= TOL
            );
        }
    }
}

fn verify_moe_fp8_block(
    device: &Device,
    d_x: &Allocation<f32>,
    d_routes: &Allocation<f32>,
    x_host: &[f32],
    got_routes: &[f32],
    plan: &ExpertPlan,
) {
    let moe = &kernels(0).moe;
    let d_exp_out = device
        .zeros::<f32>(2 * plan.active * plan.rows)
        .expect("exp_out");
    let fp8_w = vec![f8e4m3fn::from_bits(0x38); plan.experts * plan.rows * plan.input];
    let fp8_s: Vec<f32> = (0..plan.experts * plan.rows * 2)
        .map(|i| idx_f32(i).mul_add(0.1, 0.5))
        .collect();
    let d_fp8_w = device.upload(fp8_w).expect("fp8_w");
    let d_fp8_s = device.upload(fp8_s.clone()).expect("fp8_s");
    for quantized_inputs in [false, true] {
        run_graph(device, |rec| {
            moe.experts(
                rec,
                plan,
                d_exp_out.buffer(),
                d_x.buffer(),
                d_routes.buffer(),
                ExpertWeight::Fp8Block {
                    weight: d_fp8_w.operand(),
                    scales: d_fp8_s.buffer(),
                    block_columns: 16,
                    quantized_inputs,
                },
            )
        })
        .expect("moe fp8 block");
        let got_fp8 = device.read(&d_exp_out).expect("read fp8");
        for token in 0..2 {
            for slot in 0..plan.active {
                let exp = route_expert_idx(got_routes[token * 4 + slot], plan.experts);
                let act_idx = token * plan.active + slot;
                for out_r in 0..plan.rows {
                    let mut ref_val = 0.0f32;
                    let mut abs_bound = 0.0f32;
                    for blk in 0..2 {
                        let s = &x_host[act_idx * plan.input + blk * 16
                            ..act_idx * plan.input + (blk + 1) * 16];
                        let scale = fp8_s[(exp * plan.rows + out_r) * 2 + blk];
                        let dot: f32 = s.iter().map(|&v| fp8_e4m3_to_f32(0x38) * v).sum();
                        let blk_max = s.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                        let err = blk_max * scale * 1.28;
                        abs_bound += err;
                        ref_val = dot.mul_add(scale, ref_val);
                    }
                    let tol = if quantized_inputs {
                        abs_bound.max(0.05)
                    } else {
                        TOL
                    };
                    let got = got_fp8[act_idx * plan.rows + out_r];
                    assert!(
                        (got - ref_val).abs() <= tol,
                        "moe fp8 block (quant={quantized_inputs}) tok={token} slot={slot} row={out_r}: got {got}, ref {ref_val} (tol {tol})"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_moe_ops() {
    const TOKENS: usize = 2;
    const EXPERTS: usize = 4;
    const ACTIVE: usize = 2;
    const ROWS: usize = 3;
    const INPUT: usize = 32;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let moe = &kernels(0).moe;

    let scores = vec![1.0, 2.0, 2.0, 0.5, 0.1, 0.2, 3.0, 1.5];
    let d_scores = device.upload(scores).expect("scores");
    let d_routes = device.zeros::<f32>(TOKENS * ACTIVE * 2).expect("routes");
    run_graph(&device, |rec| {
        moe.route(
            rec,
            &RoutePlan {
                experts: EXPERTS,
                active: ACTIVE,
                normalize: true,
            },
            d_routes.buffer(),
            d_scores.buffer(),
        )
    })
    .expect("moe route");
    let got_routes = device.read(&d_routes).expect("read routes");
    assert!((got_routes[0] - 1.0).abs() <= TOL && (got_routes[1] - 2.0).abs() <= TOL);
    assert!((got_routes[2] - 0.5).abs() <= TOL && (got_routes[3] - 0.5).abs() <= TOL);
    assert!((got_routes[4] - 2.0).abs() <= TOL && (got_routes[5] - 3.0).abs() <= TOL);

    let x_host: Vec<f32> = (0..TOKENS * ACTIVE * INPUT)
        .map(|i| idx_f32(i).mul_add(0.02, -0.4))
        .collect();
    let w_bf16: Vec<bf16> = (0..EXPERTS * ROWS * INPUT)
        .map(|i| bf16::from_f32((idx_f32(i % 29) * 0.1).sin()))
        .collect();
    let d_x = device.upload(x_host.clone()).expect("x");
    let d_w_bf16 = device.upload(w_bf16.clone()).expect("w_bf16");
    let d_exp_out = device
        .zeros::<f32>(TOKENS * ACTIVE * ROWS)
        .expect("exp_out");
    let d_comb_out = device.zeros::<f32>(TOKENS * ROWS).expect("comb_out");
    let plan = ExpertPlan {
        experts: EXPERTS,
        active: ACTIVE,
        rows: ROWS,
        input: INPUT,
        routed_input: true,
    };
    run_graph(&device, |rec| {
        moe.experts(
            rec,
            &plan,
            d_exp_out.buffer(),
            d_x.buffer(),
            d_routes.buffer(),
            ExpertWeight::Dense(d_w_bf16.bf16_buffer()),
        )?;
        moe.combine(
            rec,
            (ACTIVE, ROWS),
            d_comb_out.buffer(),
            d_exp_out.buffer(),
            d_routes.buffer(),
        )
    })
    .expect("moe dense + combine");
    let got_comb = device.read(&d_comb_out).expect("read combine");
    for token in 0..TOKENS {
        for out_r in 0..ROWS {
            let mut sum = 0.0f32;
            for slot in 0..ACTIVE {
                let exp = route_expert_idx(got_routes[token * 4 + slot], EXPERTS);
                let wt = got_routes[token * 4 + ACTIVE + slot];
                let act_idx = token * ACTIVE + slot;
                let dot: f32 = (0..INPUT)
                    .map(|col| {
                        w_bf16[(exp * ROWS + out_r) * INPUT + col].to_f32()
                            * x_host[act_idx * INPUT + col]
                    })
                    .sum();
                sum = dot.mul_add(wt, sum);
            }
            assert!((got_comb[token * ROWS + out_r] - sum).abs() <= COARSE_TOL);
        }
    }

    verify_moe_fp8_block(&device, &d_x, &d_routes, &x_host, &got_routes, &plan);
}

/// Route scores where few or no experts are finite: one finite score, all `-inf`, NaN mixed with
/// finite, and finite with ties.
fn degenerate_route_scores(experts: usize) -> Vec<f32> {
    let mut scores = vec![f32::NEG_INFINITY; 4 * experts];
    scores[3] = 1.0;
    for (expert, score) in scores[2 * experts..3 * experts].iter_mut().enumerate() {
        *score = if expert % 3 == 0 {
            f32::NAN
        } else {
            idx_f32(expert % 5)
        };
    }
    for (expert, score) in scores[3 * experts..].iter_mut().enumerate() {
        *score = idx_f32(expert % 7);
    }
    scores
}

/// Every rank of a route names a distinct expert, whatever the scores, through the top-k kernel
/// (64 experts) and the general fallback (600); a finite row picks the highest scores, lowest
/// expert first on ties; more active than experts is rejected.
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_route_names_distinct_experts_for_any_scores() {
    const ACTIVE: usize = 8;
    const ROWS: usize = 4;
    const EXPERTS_BY_KERNEL: [usize; 2] = [64, 600];

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let moe = &kernels(0).moe;
    for experts in EXPERTS_BY_KERNEL {
        let d_scores = device
            .upload(degenerate_route_scores(experts))
            .expect("scores");
        let d_routes = device.zeros::<f32>(ROWS * ACTIVE * 2).expect("routes");
        let plan = RoutePlan {
            experts,
            active: ACTIVE,
            normalize: true,
        };
        run_graph(&device, |rec| {
            moe.route(rec, &plan, d_routes.buffer(), d_scores.buffer())
        })
        .expect("route");
        let routes = device.read(&d_routes).expect("read routes");
        for row in 0..ROWS {
            let ids: Vec<f32> = routes[row * ACTIVE * 2..row * ACTIVE * 2 + ACTIVE].to_vec();
            for (rank, id) in ids.iter().enumerate() {
                assert!(
                    id.fract() == 0.0 && *id >= 0.0 && *id < idx_f32(experts),
                    "{experts} experts row {row} rank {rank}: id {id}"
                );
                assert!(
                    !ids[..rank].contains(id),
                    "{experts} experts row {row}: expert {id} routed twice in {ids:?}"
                );
            }
        }
        // Row 3 scores `expert % 7`: experts scoring 6 come first, lowest id first.
        let finite = &routes[3 * ACTIVE * 2..3 * ACTIVE * 2 + ACTIVE];
        let expected: Vec<f32> = [6usize, 13, 20, 27, 34, 41, 48, 55]
            .iter()
            .map(|&id| idx_f32(id))
            .collect();
        assert_eq!(finite, expected.as_slice(), "{experts} experts finite row");
    }
    let d_scores = device.zeros::<f32>(4).expect("few scores");
    let d_routes = device.zeros::<f32>(ACTIVE * 2).expect("routes");
    let too_many = RoutePlan {
        experts: 4,
        active: ACTIVE,
        normalize: true,
    };
    let result = run_graph(&device, |rec| {
        moe.route(rec, &too_many, d_routes.buffer(), d_scores.buffer())
    });
    assert!(
        result.is_err(),
        "more active experts than experts must be rejected"
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_dense_experts_match_reference() {
    const EXPERTS: usize = 4;
    const ACTIVE: usize = 2;
    const ROWS: usize = 48;
    const INPUT: usize = 256;
    // Routed pairs from which the launcher takes the expert-major form.
    const MAJOR_PAIRS: usize = 64;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let moe = &kernels(0).moe;
    // A bank whose BF16 values are exactly the F32 reference's operands.
    let weights: Vec<bf16> = (0..EXPERTS * ROWS * INPUT)
        .map(|index| bf16::from_f32((idx_f32(index % 29) * 0.1).sin()))
        .collect();
    let d_weights = device.upload(weights.clone()).expect("dense expert bank");
    // Three routed pairs stay on the warp-per-output path; eighty take expert-major. At 1500
    // tokens one launch gathers about 750 pairs per expert, past `tokens * active` = 2048.
    for tokens in [3usize, 40, 1500] {
        for routed_input in [false, true] {
            let x_rows = tokens * if routed_input { ACTIVE } else { 1 };
            let x: Vec<f32> = (0..x_rows * INPUT)
                .map(|index| idx_f32(index % 97).mul_add(0.013, -0.6))
                .collect();
            let routes: Vec<f32> = (0..tokens)
                .flat_map(|token| {
                    [
                        idx_f32((token + 1) % EXPERTS),
                        idx_f32((token + 3) % EXPERTS),
                        1.0,
                        1.0,
                    ]
                })
                .collect();
            let d_x = device.upload(x.clone()).expect("x");
            let d_routes = device.upload(routes).expect("routes");
            let d_out = device
                .zeros::<f32>(tokens * ACTIVE * ROWS)
                .expect("expert output");
            run_graph(&device, |record| {
                moe.experts(
                    record,
                    &ExpertPlan {
                        experts: EXPERTS,
                        active: ACTIVE,
                        rows: ROWS,
                        input: INPUT,
                        routed_input,
                    },
                    d_out.buffer(),
                    d_x.buffer(),
                    d_routes.buffer(),
                    ExpertWeight::Dense(d_weights.bf16_buffer()),
                )
            })
            .expect("dense expert projection");
            let actual = device.read(&d_out).expect("read dense expert output");
            let major = tokens * ACTIVE >= MAJOR_PAIRS;
            let mut expected = Vec::with_capacity(actual.len());
            for token in 0..tokens {
                for slot in 0..ACTIVE {
                    let expert = (token + if slot == 0 { 1 } else { 3 }) % EXPERTS;
                    let x_row = if routed_input {
                        token * ACTIVE + slot
                    } else {
                        token
                    };
                    for row in 0..ROWS {
                        let mut sum = 0.0f32;
                        for column in 0..INPUT {
                            let value = x[x_row * INPUT + column];
                            // Expert-major stages every input row in BF16.
                            let value = if major {
                                bf16::from_f32(value).to_f32()
                            } else {
                                value
                            };
                            sum = weights[(expert * ROWS + row) * INPUT + column]
                                .to_f32()
                                .mul_add(value, sum);
                        }
                        expected.push(sum);
                    }
                }
            }
            let peak = expected.iter().fold(1.0f32, |peak, v| peak.max(v.abs()));
            for (index, (got, want)) in actual.iter().zip(&expected).enumerate() {
                let diff = (got - want).abs();
                assert!(
                    diff <= 1e-4 * peak,
                    "dense expert output {index} at {tokens} tokens (routed {routed_input}, \
                     major {major}): {got} vs {want} (diff {diff})"
                );
            }
        }
    }
}

struct Fp8ExpertCase<'a> {
    tokens: usize,
    routed_input: bool,
    is_block: bool,
    block_cols: usize,
    major_pairs: usize,
    plan: &'a ExpertPlan,
    codes: &'a [f8e4m3fn],
    scales: &'a [f32],
    x: &'a [f32],
}

fn verify_fp8_expert_case(
    device: &Device,
    moe: &dyn Moe,
    case: &Fp8ExpertCase<'_>,
    activations: (&Allocation<f32>, &Allocation<f32>, &Allocation<f32>),
    weights: (&Allocation<f8e4m3fn>, &Allocation<f32>),
) {
    let (d_out, d_x, d_routes) = activations;
    let (d_codes, d_scales) = weights;
    let ExpertPlan {
        experts,
        active,
        rows,
        input,
        ..
    } = *case.plan;
    let major = case.tokens * active >= case.major_pairs;
    let weight = if case.is_block {
        ExpertWeight::Fp8Block {
            weight: d_codes.operand(),
            scales: d_scales.buffer(),
            block_columns: case.block_cols,
            quantized_inputs: false,
        }
    } else {
        ExpertWeight::Fp8Channel {
            weight: d_codes.operand(),
            scales: d_scales.buffer(),
            quantized_inputs: false,
        }
    };
    run_graph(device, |rec| {
        moe.experts(
            rec,
            case.plan,
            d_out.buffer(),
            d_x.buffer(),
            d_routes.buffer(),
            weight,
        )
    })
    .expect("fp8 expert projection");
    let actual = device.read(d_out).expect("read fp8 expert output");
    let mut expected = Vec::with_capacity(actual.len());
    for token in 0..case.tokens {
        for slot in 0..active {
            let expert = (token + if slot == 0 { 1 } else { 3 }) % experts;
            let x_row = if case.routed_input {
                token * active + slot
            } else {
                token
            };
            for row in 0..rows {
                let mut sum = 0.0f32;
                for col in 0..input {
                    let x_val = if major {
                        bf16::from_f32(case.x[x_row * input + col]).to_f32()
                    } else {
                        case.x[x_row * input + col]
                    };
                    let raw_w =
                        fp8_e4m3_to_f32(case.codes[(expert * rows + row) * input + col].to_bits());
                    let scale = if case.is_block {
                        case.scales[(expert * rows + row) * (input / case.block_cols)
                            + col / case.block_cols]
                    } else {
                        case.scales[expert * rows + row]
                    };
                    let w_val = if major {
                        bf16::from_f32(raw_w * scale).to_f32()
                    } else {
                        raw_w * scale
                    };
                    sum = w_val.mul_add(x_val, sum);
                }
                expected.push(sum);
            }
        }
    }
    let peak = expected.iter().fold(1.0f32, |peak, v| peak.max(v.abs()));
    for (index, (got, want)) in actual.iter().zip(&expected).enumerate() {
        let diff = (got - want).abs();
        assert!(
            diff <= 1e-2 * peak,
            "fp8 expert output {index} (block={}, tok={}, routed={}, major={major}): {got} vs {want} (diff {diff})",
            case.is_block,
            case.tokens,
            case.routed_input
        );
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_fp8_experts_match_reference() {
    const EXPERTS: usize = 4;
    const ACTIVE: usize = 2;
    const ROWS: usize = 48;
    const INPUT: usize = 256;
    const BLOCK_COLS: usize = 128;
    const MAJOR_PAIRS: usize = 64;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let moe = &kernels(0).moe;
    let codes: Vec<f8e4m3fn> = (0..EXPERTS * ROWS * INPUT)
        .map(|i| f8e4m3fn::from_bits(0x30 + u8::try_from(i % 13).expect("small mod")))
        .collect();
    let ch_scales: Vec<f32> = (0..EXPERTS * ROWS)
        .map(|i| idx_f32(i % 19).mul_add(0.05, 0.25))
        .collect();
    let blk_scales: Vec<f32> = (0..EXPERTS * ROWS * (INPUT / BLOCK_COLS))
        .map(|i| idx_f32(i % 23).mul_add(0.04, 0.2))
        .collect();
    let d_codes = device.upload(codes.clone()).expect("fp8 codes");
    let d_ch_scales = device.upload(ch_scales.clone()).expect("channel scales");
    let d_blk_scales = device.upload(blk_scales.clone()).expect("block scales");

    for tokens in [3usize, 40] {
        for routed_input in [false, true] {
            let x_rows = tokens * if routed_input { ACTIVE } else { 1 };
            let x: Vec<f32> = (0..x_rows * INPUT)
                .map(|i| idx_f32(i % 97).mul_add(0.013, -0.6))
                .collect();
            let routes: Vec<f32> = (0..tokens)
                .flat_map(|tok| {
                    [
                        idx_f32((tok + 1) % EXPERTS),
                        idx_f32((tok + 3) % EXPERTS),
                        1.0,
                        1.0,
                    ]
                })
                .collect();
            let d_x = device.upload(x.clone()).expect("x");
            let d_routes = device.upload(routes).expect("routes");
            let d_out = device
                .zeros::<f32>(tokens * ACTIVE * ROWS)
                .expect("expert output");
            let plan = ExpertPlan {
                experts: EXPERTS,
                active: ACTIVE,
                rows: ROWS,
                input: INPUT,
                routed_input,
            };
            for (is_block, scales, d_scales) in [
                (false, ch_scales.as_slice(), &d_ch_scales),
                (true, blk_scales.as_slice(), &d_blk_scales),
            ] {
                let case = Fp8ExpertCase {
                    tokens,
                    routed_input,
                    is_block,
                    block_cols: BLOCK_COLS,
                    major_pairs: MAJOR_PAIRS,
                    plan: &plan,
                    codes: &codes,
                    scales,
                    x: &x,
                };
                verify_fp8_expert_case(
                    &device,
                    moe.as_ref(),
                    &case,
                    (&d_out, &d_x, &d_routes),
                    (&d_codes, d_scales),
                );
            }
        }
    }
}

fn verify_draft_part1(device: &Device) {
    const ROWS: usize = 4;
    const COLS: usize = 16;
    const OUTS: usize = 8;

    let draft = &kernels(0).draft;
    let x_host: Vec<f32> = (0..ROWS * COLS)
        .map(|i| idx_f32(i).mul_add(0.03, -0.5))
        .collect();
    let res_host = vec![0.25f32; ROWS * COLS];
    let norm_w = vec![1.0f32; COLS];
    let w_fp8 = vec![f8e4m3fn::from_bits(0x38); OUTS * COLS];
    let scales = vec![0.5f32; OUTS];

    let d_x = device.upload(x_host.clone()).expect("x");
    let d_res = device.upload(res_host.clone()).expect("res");
    let d_nw = device.upload(norm_w.clone()).expect("nw");
    let d_stream = device.zeros::<f32>(ROWS * COLS).expect("stream");
    let d_norm_out = device.zeros::<f32>(ROWS * COLS).expect("norm_out");
    let d_fp8 = device.upload(w_fp8).expect("fp8");
    let d_scales = device.upload(scales).expect("scales");
    let d_proj = device.zeros::<f32>(ROWS * OUTS).expect("proj");
    let d_parts = device
        .zeros::<f32>(2 * DRAFT_ROW_TILE * OUTS)
        .expect("parts");

    run_graph(device, |rec| {
        draft.add_norm(
            rec,
            DraftAddNorm {
                norm: DraftNorm {
                    out: d_norm_out.buffer(),
                    input: d_res.buffer(),
                    weight: d_nw.buffer(),
                    dim: COLS,
                    tile: COLS,
                    epsilon: EPS,
                },
                stream: d_stream.buffer(),
                delta: d_x.buffer(),
            },
        )?;
        draft.project_split(
            rec,
            DraftSplit {
                projection: DraftProjection {
                    out: d_proj.buffer(),
                    input: d_x.buffer(),
                    rows: ROWS,
                    columns: COLS,
                },
                weight: d_fp8.operand(),
                scales: d_scales.buffer(),
                partials: d_parts.buffer(),
                splits: 2,
                k_tiles: 1,
            },
        )
    })
    .expect("draft add_norm + split");

    let got_stream = device.read(&d_stream).expect("read stream");
    let got_norm = device.read(&d_norm_out).expect("read norm");
    let got_proj = device.read(&d_proj).expect("read proj");
    for row in 0..ROWS {
        let sum_slice: Vec<f32> = (0..COLS)
            .map(|c| res_host[row * COLS + c] + x_host[row * COLS + c])
            .collect();
        assert_close(
            &got_stream[row * COLS..(row + 1) * COLS],
            &sum_slice,
            TOL,
            "add_norm_stream",
        );
        let n_ref = rms_norm_ref(&sum_slice, &norm_w, EPS);
        assert_close(
            &got_norm[row * COLS..(row + 1) * COLS],
            &n_ref,
            TOL,
            "add_norm_out",
        );
        let dot: f32 = x_host[row * COLS..(row + 1) * COLS].iter().sum::<f32>() * 0.5;
        for c in 0..OUTS {
            assert!((got_proj[row * OUTS + c] - dot).abs() <= COARSE_TOL);
        }
    }
}

fn verify_draft_conv_rope(device: &Device) {
    let draft = &kernels(0).draft;
    let conv_in = vec![1.0f32, 2.0, 3.0, 4.0];
    let d_cin = device.upload(conv_in).expect("cin");
    let d_coeffs = device.upload(vec![0.5f32; 2 * 4]).expect("coeffs");
    let d_cbase = device.upload(vec![1.0f32; 4 * 2]).expect("cbase");
    let d_conv_out = device.zeros::<f32>(4).expect("conv_out");
    let d_rpos = device.upload(vec![1i32]).expect("rpos");
    let d_rfreq = device.upload(vec![0.5f32]).expect("rfreq");
    let d_rope_out = device.zeros::<f32>(4).expect("rope_out");
    run_graph(device, |rec| {
        draft.conv(
            rec,
            DraftConv {
                out: d_conv_out.buffer(),
                input: d_cin.buffer(),
                coefficients: d_coeffs.buffer(),
                base: d_cbase.buffer(),
                rows: 2,
                hidden: 2,
                tile: 2,
                group_size: 2,
                groups: 1,
                block: 2,
                side: 0,
            },
        )?;
        draft.rope(
            rec,
            DraftRope {
                out: d_rope_out.buffer(),
                input: d_cin.buffer(),
                frequencies: d_rfreq.buffer(),
                positions: d_rpos.buffer(),
                dim: 2,
                heads: 2,
            },
        )
    })
    .expect("draft conv + rope");
    assert_close(
        &device.read(&d_conv_out).expect("conv_out"),
        &[1.5, 3.0, 6.0, 9.0],
        TOL,
        "conv",
    );
    let (sine, cosine) = 0.5f32.sin_cos();
    assert_close(
        &device.read(&d_rope_out).expect("rope_out"),
        &[
            1.0f32.mul_add(cosine, -(2.0 * sine)),
            2.0f32.mul_add(cosine, 1.0 * sine),
            3.0f32.mul_add(cosine, -(4.0 * sine)),
            4.0f32.mul_add(cosine, 3.0 * sine),
        ],
        TOL,
        "draft_rope",
    );
}

fn verify_draft_ring_and_attend(device: &Device) {
    let draft = &kernels(0).draft;
    let dim = 4;
    let ring_rows = 4;
    let ring_in = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
    let d_ring_in = device.upload(ring_in).expect("ring_in");
    let d_key_ring = device.zeros::<bf16>(ring_rows * dim).expect("key_ring");
    let d_val_ring = device.zeros::<bf16>(ring_rows * dim).expect("val_ring");
    let d_rings = device.upload(vec![0i32, 0]).expect("rings");
    let d_pos = device.upload(vec![0i32, 1]).expect("pos");
    let d_q = device.upload(vec![1.0f32; 2 * dim]).expect("q");
    let d_attn_out = device.zeros::<f32>(2 * dim).expect("attn_out");
    let d_bases = device.upload(vec![0i32]).expect("bases");
    let d_slot_rings = device.upload(vec![0i32]).expect("slot_rings");

    run_graph(device, |rec| {
        draft.ring_store(
            rec,
            DraftRingStore {
                ring: d_key_ring.bf16_buffer(),
                input: d_ring_in.buffer(),
                rings: d_rings.buffer(),
                positions: d_pos.buffer(),
                rows: 2,
                heads: 1,
                dim,
                capacity: ring_rows,
                ring_rows,
            },
        )?;
        draft.ring_store(
            rec,
            DraftRingStore {
                ring: d_val_ring.bf16_buffer(),
                input: d_ring_in.buffer(),
                rings: d_rings.buffer(),
                positions: d_pos.buffer(),
                rows: 2,
                heads: 1,
                dim,
                capacity: ring_rows,
                ring_rows,
            },
        )?;
        draft.attend(
            rec,
            DraftAttention {
                out: d_attn_out.buffer(),
                queries: d_q.buffer(),
                keys: d_key_ring.bf16_buffer(),
                values: d_val_ring.bf16_buffer(),
                bases: d_bases.buffer(),
                rings: d_slot_rings.buffer(),
                rows: 2,
                kv_heads: 1,
                group: 1,
                dim,
                capacity: ring_rows,
                block: 2,
                ring_rows,
                window: 4,
                causal: true,
                split: None,
            },
        )
    })
    .expect("draft ring_store + attend");

    let got_attn = device.read(&d_attn_out).expect("read attn");
    assert_close(&got_attn[0..4], &[1.0, 0.0, 0.0, 0.0], TOL, "causal_pos0");
    let w1 = 1.0f32.exp();
    let w0 = 0.5f32.exp();
    let denom = w0 + w1;
    assert_close(
        &got_attn[4..8],
        &[w0 / denom, 2.0 * w1 / denom, 0.0, 0.0],
        COARSE_TOL,
        "causal_pos1",
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_draft_ops() {
    const SLOTS: usize = 1;
    const BLOCK: usize = 3;
    const RANK: usize = 4;
    const TOP_K: usize = 2;
    const VOCAB: usize = 6;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let draft = &kernels(0).draft;
    verify_draft_part1(&device);
    verify_draft_conv_rope(&device);
    verify_draft_ring_and_attend(&device);

    let rows = SLOTS * BLOCK;
    let logits = vec![
        0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, // row 0
        0.0, 3.0, 2.0, 0.0, 0.0, 0.0, // row 1
        0.0, 0.0, 1.0, 4.0, 0.0, 0.0, // row 2
    ];
    let d_logits = device.upload(logits).expect("logits");
    let d_part_vals = device.zeros::<f32>(rows * 2 * TOP_K).expect("part_vals");
    let d_part_ids = device.zeros::<i32>(rows * 2 * TOP_K).expect("part_ids");
    let d_unary = device.zeros::<f32>(rows * TOP_K).expect("unary");
    let d_cands = device.zeros::<i32>(rows * TOP_K).expect("cands");
    let d_tokens = device.zeros::<i32>(SLOTS * BLOCK).expect("tokens");
    let d_sel = device.upload(vec![1.0f32; rows * RANK]).expect("sel");
    let d_pred = device
        .upload(vec![bf16::from_f32(0.1); VOCAB * RANK])
        .expect("pred");
    let d_succ = device
        .upload(vec![bf16::from_f32(0.1); VOCAB * RANK])
        .expect("succ");
    let d_anc = device.upload(vec![0i32; SLOTS]).expect("anc");
    let d_temperatures = device.zeros::<i32>(SLOTS).expect("temperatures");
    let d_top_ps = device.zeros::<i32>(SLOTS).expect("top_p");
    let d_uniforms = device.zeros::<i32>(rows).expect("uniforms");
    let d_support = device.zeros::<i32>(rows * 2 * TOP_K).expect("support");

    run_graph(&device, |rec| {
        draft.top_candidates(
            rec,
            DraftTop {
                partial_values: d_part_vals.buffer(),
                partial_ids: d_part_ids.buffer(),
                unary: d_unary.buffer(),
                candidates: d_cands.buffer(),
                logits: d_logits.buffer(),
                rows,
                vocabulary: VOCAB,
                top_block: 4,
                top_k: TOP_K,
            },
        )?;
        draft.walk(
            rec,
            DraftWalk {
                tokens: d_tokens.buffer(),
                candidates: d_cands.buffer(),
                unary: d_unary.buffer(),
                selector: d_sel.buffer(),
                predecessor: d_pred.bf16_buffer(),
                successor: d_succ.bf16_buffer(),
                anchors: d_anc.buffer(),
                draws: DraftDraws {
                    temperatures: d_temperatures.buffer(),
                    top_ps: d_top_ps.buffer(),
                    uniforms: d_uniforms.buffer(),
                    support: d_support.buffer(),
                },
                rows,
                slots: SLOTS,
                rank: RANK,
                top_k: TOP_K,
                block: BLOCK,
            },
        )
    })
    .expect("draft top + walk");
    assert_eq!(device.read(&d_tokens).expect("read walk"), vec![0, 1, 3]);
}

/// Four slots over the same scores: one takes the best candidate, two draw at both ends of the
/// distribution and one from its nucleus, and each drawn row leaves the softmax it drew from.
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn the_draft_walk_draws_from_the_softmax_of_its_scores() {
    const SLOTS: usize = 4;
    const BLOCK: usize = 2;
    const TOP_K: usize = 3;
    const TEMPERATURE: f32 = 0.5;
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let rows = SLOTS * BLOCK;
    let scores = [1.0f32, 2.0, 1.5];
    let d_tokens = device.zeros::<i32>(rows).expect("tokens");
    let d_candidates = device
        .upload([4i32, 2, 5].repeat(rows))
        .expect("candidates");
    let d_unary = device.upload(scores.repeat(rows)).expect("unary");
    let d_selector = device.zeros::<f32>(rows).expect("selector");
    let d_pairs = device.upload(vec![bf16::ZERO; 6]).expect("pairs");
    let d_anchors = device.upload(vec![1i32; SLOTS]).expect("anchors");
    let bits = |value: f32| value.to_bits().cast_signed();
    let d_temperatures = device
        .upload([[0].as_slice(), &[bits(TEMPERATURE); SLOTS - 1]].concat())
        .expect("temperatures");
    let d_top_ps = device
        .upload([1.0, 1.0, 1.0, 0.8].map(bits).to_vec())
        .expect("top_p");
    let d_uniforms = device
        .upload(vec![0, 0, 0, bits(0.0), 0, bits(1.0), 0, bits(0.0)])
        .expect("uniforms");
    let d_support = device
        .upload(vec![bits(0.5); rows * 2 * TOP_K])
        .expect("support");
    let draft = &kernels(0).draft;
    run_graph(&device, |rec| {
        draft.walk(
            rec,
            DraftWalk {
                tokens: d_tokens.buffer(),
                candidates: d_candidates.buffer(),
                unary: d_unary.buffer(),
                selector: d_selector.buffer(),
                predecessor: d_pairs.bf16_buffer(),
                successor: d_pairs.bf16_buffer(),
                anchors: d_anchors.buffer(),
                draws: DraftDraws {
                    temperatures: d_temperatures.buffer(),
                    top_ps: d_top_ps.buffer(),
                    uniforms: d_uniforms.buffer(),
                    support: d_support.buffer(),
                },
                rows,
                slots: SLOTS,
                rank: 1,
                top_k: TOP_K,
                block: BLOCK,
            },
        )
    })
    .expect("draft walk");
    assert_eq!(
        device.read(&d_tokens).expect("tokens"),
        [1, 2, 1, 4, 1, 5, 1, 2],
        "best, first and last candidate, first of the nucleus"
    );
    let support = device.read(&d_support).expect("support");
    let row = |slot: usize| {
        let (ids, words) = support[(slot * BLOCK + 1) * 2 * TOP_K..][..2 * TOP_K].split_at(TOP_K);
        let probabilities: Vec<f32> = words
            .iter()
            .map(|word| f32::from_bits(word.cast_unsigned()))
            .collect();
        (ids.to_vec(), probabilities)
    };
    assert_eq!(row(0).1, [0.0; TOP_K], "the best candidate was not drawn");
    let weights = scores.map(|score| (f64::from(score) / f64::from(TEMPERATURE)).exp());
    let total: f64 = weights.iter().sum();
    // The two best candidates reach a mass of 0.8 together; neither does alone.
    let nucleus = [0.0, weights[1], weights[2]];
    let cut = weights[1] + weights[2];
    for (slot, weights, total) in [(1, weights, total), (2, weights, total), (3, nucleus, cut)] {
        let (ids, probabilities) = row(slot);
        assert_eq!(ids, [4, 2, 5]);
        for (probability, weight) in probabilities.iter().zip(weights) {
            assert!((f64::from(*probability) - weight / total).abs() < 1e-6);
        }
    }
}

/// The best `k` columns of `row`, best first, lower columns first among equals.
fn host_top(row: &[f32], k: usize) -> (Vec<f32>, Vec<i32>) {
    let mut order: Vec<usize> = (0..row.len()).filter(|&i| !row[i].is_nan()).collect();
    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
    order.truncate(k);
    let ids = order.iter().map(|&i| i32::try_from(i).expect("id"));
    (order.iter().map(|&i| row[i]).collect(), ids.collect())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn draft_top_candidates_match_a_host_sort_with_ties_and_a_short_tail() {
    const ROWS: usize = 3;
    const TOP_K: usize = 16;
    const TOP_BLOCK: usize = 2048;
    const VOCAB: usize = 2 * TOP_BLOCK + 37;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let draft = &kernels(0).draft;
    let segments = VOCAB.div_ceil(TOP_BLOCK);
    let logits: Vec<f32> = (0..ROWS * VOCAB)
        .map(|i| match i {
            100 => f32::NAN,
            // Few distinct values, both signs: every row's candidates hold ties.
            _ => idx_f32((i * 7919 + 13) % 1009).mul_add(0.25, -200.0),
        })
        .collect();
    let d_logits = device.upload(logits.clone()).expect("logits");
    let partials = ROWS * segments * TOP_K;
    let d_values = device.zeros::<f32>(partials).expect("partial values");
    let d_ids = device.zeros::<i32>(partials).expect("partial ids");
    let d_unary = device.zeros::<f32>(ROWS * TOP_K).expect("unary");
    let d_candidates = device.zeros::<i32>(ROWS * TOP_K).expect("candidates");
    run_graph(&device, |rec| {
        draft.top_candidates(
            rec,
            DraftTop {
                partial_values: d_values.buffer(),
                partial_ids: d_ids.buffer(),
                unary: d_unary.buffer(),
                candidates: d_candidates.buffer(),
                logits: d_logits.buffer(),
                rows: ROWS,
                vocabulary: VOCAB,
                top_block: TOP_BLOCK,
                top_k: TOP_K,
            },
        )
    })
    .expect("draft top");
    let values = device.read(&d_unary).expect("read unary");
    let ids = device.read(&d_candidates).expect("read candidates");
    for (row, logits) in logits.as_chunks::<VOCAB>().0.iter().enumerate() {
        let (want_values, want_ids) = host_top(logits, TOP_K);
        let range = row * TOP_K..(row + 1) * TOP_K;
        assert_eq!(&ids[range.clone()], &want_ids[..], "row {row}");
        assert_eq!(&values[range], &want_values[..], "row {row}");
    }
}

struct DraftMmaInputs {
    x: Vec<f32>,
    weight_bf16: Vec<bf16>,
    weight_fp8: Vec<f8e4m3fn>,
    ch_scales: Vec<f32>,
    blk_scales: Vec<f32>,
}

fn draft_mma_inputs(
    rows: usize,
    outputs: usize,
    columns: usize,
    scale_columns: usize,
) -> DraftMmaInputs {
    DraftMmaInputs {
        x: (0..rows * columns)
            .map(|i| idx_f32((i * 11 + 3) % 41).mul_add(0.025, -0.5))
            .collect(),
        weight_bf16: (0..outputs * columns)
            .map(|i| bf16::from_f32(idx_f32((i * 7 + 5) % 37).mul_add(0.03, -0.55)))
            .collect(),
        weight_fp8: (0..outputs * columns)
            .map(|i| f8e4m3fn::from_bits(0x30 + u8::try_from(i % 15).expect("mod")))
            .collect(),
        ch_scales: (0..outputs)
            .map(|i| idx_f32(i % 19).mul_add(0.04, 0.25))
            .collect(),
        blk_scales: (0..outputs * scale_columns)
            .map(|i| idx_f32(i % 23).mul_add(0.04, 0.2))
            .collect(),
    }
}

fn assert_draft_mma_shape(
    device: &Device,
    rows: usize,
    outputs: usize,
    columns: usize,
    block_cols: usize,
) {
    use crate::contract::draft::{DraftProjection, DraftSplit, DraftWeight};

    let draft = &kernels(0).draft;
    let scale_columns = columns / block_cols;
    let inputs = draft_mma_inputs(rows, outputs, columns, scale_columns);
    let d_x = device.upload(inputs.x.clone()).expect("x");
    let d_wbf = device
        .upload(inputs.weight_bf16.clone())
        .expect("weight_bf16");
    let d_wfp8 = device
        .upload(inputs.weight_fp8.clone())
        .expect("weight_fp8");
    let dev_channel_scales = device
        .upload(inputs.ch_scales.clone())
        .expect("channel scales");
    let dev_block_scales = device
        .upload(inputs.blk_scales.clone())
        .expect("block scales");
    let d_out_bf = device.zeros::<f32>(rows * outputs).expect("out_bf");
    let d_out_f8 = device.zeros::<f32>(rows * outputs).expect("out_f8");
    let d_out_blk = device.zeros::<f32>(rows * outputs).expect("out_blk");

    run_graph(device, |rec| {
        let proj = DraftProjection {
            out: d_out_bf.buffer(),
            input: d_x.buffer(),
            rows,
            columns,
        };
        draft.project(rec, DraftWeight::Dense(d_wbf.bf16_buffer()), proj)?;
        draft.project(
            rec,
            DraftWeight::Fp8 {
                weight: d_wfp8.operand(),
                scales: dev_channel_scales.buffer(),
            },
            DraftProjection {
                out: d_out_f8.buffer(),
                ..proj
            },
        )?;
        draft.project(
            rec,
            DraftWeight::Fp8Block {
                weight: d_wfp8.operand(),
                scales: dev_block_scales.buffer(),
                scale_columns,
            },
            DraftProjection {
                out: d_out_blk.buffer(),
                ..proj
            },
        )
    })
    .expect("draft MMA projections");

    let got_bf = device.read(&d_out_bf).expect("read bf16");
    let got_f8 = device.read(&d_out_f8).expect("read fp8");
    let got_blk = device.read(&d_out_blk).expect("read fp8 block");
    let (ref_bf, ref_f8, ref_blk) = draft_mma_references(
        &inputs.x,
        &inputs.weight_bf16,
        &inputs.weight_fp8,
        &inputs.ch_scales,
        &inputs.blk_scales,
        (rows, outputs, columns, block_cols),
    );
    assert_close(&got_bf, &ref_bf, COARSE_TOL, "draft_mma_bf16");
    assert_close(&got_f8, &ref_f8, COARSE_TOL, "draft_mma_fp8");
    assert_close(&got_blk, &ref_blk, COARSE_TOL, "draft_mma_fp8_block");

    if rows <= DRAFT_ROW_TILE && columns.is_multiple_of(64) {
        let splits = 2usize;
        let k_tiles = (columns / 64).div_ceil(splits);
        let d_part = device
            .zeros::<f32>(splits * DRAFT_ROW_TILE * outputs)
            .expect("partials");
        let d_out_sp = device.zeros::<f32>(rows * outputs).expect("out_sp");
        run_graph(device, |rec| {
            draft.project_split(
                rec,
                DraftSplit {
                    projection: DraftProjection {
                        out: d_out_sp.buffer(),
                        input: d_x.buffer(),
                        rows,
                        columns,
                    },
                    weight: d_wfp8.operand(),
                    scales: dev_channel_scales.buffer(),
                    partials: d_part.buffer(),
                    splits,
                    k_tiles,
                },
            )
        })
        .expect("draft MMA fp8 split");
        let got_sp = device.read(&d_out_sp).expect("read split");
        assert_close(&got_sp, &ref_f8, COARSE_TOL, "draft_mma_fp8_split");
    }
}

fn draft_mma_references(
    x: &[f32],
    weight_bf16: &[bf16],
    weight_fp8: &[f8e4m3fn],
    ch_scales: &[f32],
    blk_scales: &[f32],
    (rows, outputs, columns, block_cols): (usize, usize, usize, usize),
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let scale_columns = columns / block_cols;
    let (mut ref_bf, mut ref_f8, mut ref_blk) = (
        Vec::with_capacity(rows * outputs),
        Vec::with_capacity(rows * outputs),
        Vec::with_capacity(rows * outputs),
    );
    for r in 0..rows {
        for c in 0..outputs {
            let (mut sum_bf, mut sum_f8, mut sum_blk) = (0.0f32, 0.0f32, 0.0f32);
            for k in 0..columns {
                let xv = bf16::from_f32(x[r * columns + k]).to_f32();
                let bf16_val = weight_bf16[c * columns + k].to_f32();
                let fp8_val = fp8_e4m3_to_f32(weight_fp8[c * columns + k].to_bits());
                let sc = blk_scales[c * scale_columns + k / block_cols];
                sum_bf = bf16_val.mul_add(xv, sum_bf);
                sum_f8 = fp8_val.mul_add(xv, sum_f8);
                sum_blk = (fp8_val * sc).mul_add(xv, sum_blk);
            }
            ref_bf.push(sum_bf);
            ref_f8.push(sum_f8 * ch_scales[c]);
            ref_blk.push(sum_blk);
        }
    }
    (ref_bf, ref_f8, ref_blk)
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_draft_mma_projections_match_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    for &(rows, outputs, columns, block_cols) in &[
        (7usize, 73usize, 48usize, 16usize),
        (17, 73, 128, 64),
        (65, 140, 256, 128),
    ] {
        assert_draft_mma_shape(&device, rows, outputs, columns, block_cols);
    }
}

fn bf16_state_inputs(len: usize) -> (Vec<bf16>, Vec<bf16>) {
    let input = (0..len)
        .map(|i| bf16::from_f32(idx_f32(i).mul_add(0.03, -2.0)))
        .collect();
    let other = (0..len)
        .map(|i| bf16::from_f32(idx_f32(i).mul_add(0.01, 0.5)))
        .collect();
    (input, other)
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_state_bf16_ops() {
    const LEN: usize = 257;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let state = &kernels(0).state;
    let (input, other) = bf16_state_inputs(LEN);
    let d_in = device.upload(input.clone()).expect("bf16 in");
    let d_other = device.upload(other.clone()).expect("bf16 other");
    let d_out = device.zeros::<bf16>(LEN).expect("bf16 out");

    run_graph(&device, |rec| {
        state.unary_bf16(rec, UnaryOp::Silu, d_out.bf16_buffer(), d_in.bf16_buffer())
    })
    .expect("bf16 silu");
    let silu_ref: Vec<f32> = input
        .iter()
        .map(|value| {
            let x = value.to_f32();
            x / (1.0 + (-x).exp())
        })
        .collect();
    let got = device.read(&d_out).expect("read bf16 silu");
    for (index, (value, reference)) in got.iter().zip(&silu_ref).enumerate() {
        assert!(
            (value.to_f32() - reference).abs() <= 0.02,
            "bf16 silu index {index}: {} vs {reference}",
            value.to_f32()
        );
    }

    run_graph(&device, |rec| {
        state.unary_bf16(
            rec,
            UnaryOp::Sigmoid,
            d_out.bf16_buffer(),
            d_in.bf16_buffer(),
        )
    })
    .expect("bf16 sigmoid");
    let sigmoid_ref: Vec<f32> = input
        .iter()
        .map(|value| 1.0 / (1.0 + (-value.to_f32()).exp()))
        .collect();
    let got = device.read(&d_out).expect("read bf16 sigmoid");
    for (index, (value, reference)) in got.iter().zip(&sigmoid_ref).enumerate() {
        assert!(
            (value.to_f32() - reference).abs() <= 0.02,
            "bf16 sigmoid index {index}: {} vs {reference}",
            value.to_f32()
        );
    }

    run_graph(&device, |rec| {
        state.binary_bf16(
            rec,
            BinaryOp::Add,
            d_out.bf16_buffer(),
            d_in.bf16_buffer(),
            d_other.bf16_buffer(),
        )
    })
    .expect("bf16 add");
    let got = device.read(&d_out).expect("read bf16 add");
    for (index, (value, (a, b))) in got.iter().zip(input.iter().zip(&other)).enumerate() {
        // Exact in F32 for two BF16 operands, so the kernel's one rounding must match.
        let reference = bf16::from_f32(a.to_f32() + b.to_f32());
        assert_eq!(*value, reference, "bf16 add index {index}");
    }

    run_graph(&device, |rec| {
        state.binary_bf16(
            rec,
            BinaryOp::Multiply,
            d_out.bf16_buffer(),
            d_in.bf16_buffer(),
            d_other.bf16_buffer(),
        )
    })
    .expect("bf16 multiply");
    let got = device.read(&d_out).expect("read bf16 multiply");
    for (index, (value, (a, b))) in got.iter().zip(input.iter().zip(&other)).enumerate() {
        // Exact in F32 for two BF16 operands, so the kernel's one rounding must match.
        let reference = bf16::from_f32(a.to_f32() * b.to_f32());
        assert_eq!(*value, reference, "bf16 multiply index {index}");
    }

    let d_empty = device.zeros::<bf16>(0).expect("empty out");
    run_graph(&device, |rec| {
        state.binary_bf16(
            rec,
            BinaryOp::Add,
            d_empty.bf16_buffer(),
            d_empty.bf16_buffer(),
            d_empty.bf16_buffer(),
        )
    })
    .expect("empty bf16 binary");
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_state_bf16_copy_scale_split() {
    const LEN: usize = 257;
    const ROWS: usize = 3;
    const WIDTH: usize = 4;
    const STRIDE: usize = 8;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let state = &kernels(0).state;
    let input: Vec<bf16> = (0..LEN)
        .map(|i| bf16::from_f32(idx_f32(i).mul_add(0.02, -1.0)))
        .collect();
    let d_in = device.upload(input.clone()).expect("bf16 in");
    let d_out = device.zeros::<bf16>(LEN).expect("bf16 out");
    run_graph(&device, |rec| {
        state.copy_bf16(rec, d_out.bf16_buffer(), d_in.bf16_buffer())
    })
    .expect("bf16 copy");
    assert_eq!(device.read(&d_out).expect("read copy"), input);

    let scalar = 1.5f32;
    let d_scalar = device.upload(vec![scalar]).expect("scalar");
    run_graph(&device, |rec| {
        state.scale_bf16(
            rec,
            d_out.bf16_buffer(),
            d_in.bf16_buffer(),
            d_scalar.buffer(),
        )
    })
    .expect("bf16 scale");
    let got = device.read(&d_out).expect("read scale");
    for (index, (value, source)) in got.iter().zip(&input).enumerate() {
        let reference = bf16::from_f32(source.to_f32() * scalar);
        assert_eq!(*value, reference, "bf16 scale index {index}");
    }

    let split_in: Vec<bf16> = (0..ROWS * STRIDE)
        .map(|i| bf16::from_f32(idx_f32(i)))
        .collect();
    let d_split_in = device.upload(split_in.clone()).expect("split in");
    let d_split_out = device.zeros::<bf16>(ROWS * WIDTH).expect("split out");
    let plan = SplitPlan {
        rows: ROWS,
        stride: STRIDE,
        width: WIDTH,
        part: 1,
    };
    run_graph(&device, |rec| {
        state.split_bf16(
            rec,
            &plan,
            d_split_out.bf16_buffer(),
            d_split_in.bf16_buffer(),
        )
    })
    .expect("bf16 split");
    let got = device.read(&d_split_out).expect("read split");
    for row in 0..ROWS {
        for col in 0..WIDTH {
            assert_eq!(got[row * WIDTH + col], split_in[row * STRIDE + WIDTH + col]);
        }
    }

    let d_empty = device.zeros::<bf16>(0).expect("empty copy out");
    run_graph(&device, |rec| {
        state.copy_bf16(rec, d_empty.bf16_buffer(), d_empty.bf16_buffer())
    })
    .expect("empty bf16 copy");
}

/// One scalar per row scales that row only, in F32 and BF16; empty scalars, a scalar count that
/// does not divide the buffer, and an input of another length are rejected.
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_state_scale_by_row_matches_reference() {
    const ROWS: usize = 5;
    const WIDTH: usize = 72;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let state = &kernels(0).state;
    let input: Vec<f32> = (0..ROWS * WIDTH)
        .map(|i| idx_f32(i).mul_add(0.01, -1.5))
        .collect();
    let scalars: Vec<f32> = (0..ROWS)
        .map(|row| idx_f32(row).mul_add(-0.75, 2.0))
        .collect();
    let d_in = device.upload(input.clone()).expect("f32 in");
    let d_out = device.zeros::<f32>(ROWS * WIDTH).expect("f32 out");
    let d_scalars = device.upload(scalars.clone()).expect("row scalars");
    run_graph(&device, |rec| {
        state.scale(rec, d_out.buffer(), d_in.buffer(), d_scalars.buffer())
    })
    .expect("f32 row scale");
    let got = device.read(&d_out).expect("read f32 row scale");
    for (index, (&value, &source)) in got.iter().zip(&input).enumerate() {
        assert_eq!(
            value,
            source * scalars[index / WIDTH],
            "f32 row scale index {index}"
        );
    }

    let input_bf16: Vec<bf16> = input.iter().map(|&v| bf16::from_f32(v)).collect();
    let d_in_bf16 = device.upload(input_bf16.clone()).expect("bf16 in");
    let d_out_bf16 = device.zeros::<bf16>(ROWS * WIDTH).expect("bf16 out");
    run_graph(&device, |rec| {
        state.scale_bf16(
            rec,
            d_out_bf16.bf16_buffer(),
            d_in_bf16.bf16_buffer(),
            d_scalars.buffer(),
        )
    })
    .expect("bf16 row scale");
    let got = device.read(&d_out_bf16).expect("read bf16 row scale");
    for (index, (value, source)) in got.iter().zip(&input_bf16).enumerate() {
        let reference = bf16::from_f32(source.to_f32() * scalars[index / WIDTH]);
        assert_eq!(*value, reference, "bf16 row scale index {index}");
    }

    let d_uneven = device
        .upload(vec![1.0f32; ROWS + 2])
        .expect("uneven scalars");
    let d_empty = device.zeros::<f32>(0).expect("empty scalars");
    let d_short = device.zeros::<f32>(WIDTH).expect("short input");
    let rejected = [
        (d_in.buffer(), d_uneven.buffer(), "uneven scalars"),
        (d_in.buffer(), d_empty.buffer(), "empty scalars"),
        (d_short.buffer(), d_scalars.buffer(), "short input"),
    ];
    for (x, scalar, case) in rejected {
        let result = run_graph(&device, |rec| state.scale(rec, d_out.buffer(), x, scalar));
        assert!(result.is_err(), "f32 scale must reject {case}");
    }
    let result = run_graph(&device, |rec| {
        state.scale_bf16(
            rec,
            d_out_bf16.bf16_buffer(),
            d_in_bf16.bf16_buffer(),
            d_uneven.buffer(),
        )
    });
    assert!(result.is_err(), "bf16 scale must reject uneven scalars");
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_state_bf16_widen_matches_reference() {
    const LEN: usize = 257;
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let state = &kernels(0).state;
    let input: Vec<bf16> = (0..LEN)
        .map(|i| bf16::from_f32(idx_f32(i).mul_add(0.02, -1.0)))
        .collect();
    let d_in = device.upload(input.clone()).expect("bf16 in");
    let d_out = device.zeros::<f32>(LEN).expect("f32 out");
    run_graph(&device, |rec| {
        state.widen_bf16(rec, d_out.buffer(), d_in.bf16_buffer())
    })
    .expect("bf16 widen");
    let got = device.read(&d_out).expect("read widen");
    for (index, (actual, source)) in got.iter().zip(&input).enumerate() {
        assert_eq!(*actual, source.to_f32(), "bf16 widen index {index}");
    }
}
