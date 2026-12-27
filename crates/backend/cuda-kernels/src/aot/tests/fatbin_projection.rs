use crate::aot::identity::{
    AttentionShape, DenseSearch, Fp4Search, SwigluSearch, attention_candidates, dense_candidates,
    dense_prompt_candidates, exact_recurrence, fp4_candidates, fp8_candidates,
    gated_norm_candidates, greedy_reductions, recurrent_wy, swiglu_candidates,
};
use crate::aot::jit::validate_dependent_launch;
use crate::aot::kernels;
use crate::aot::ops::{
    dense_matvec, fp8_matvec, initialize_fp4_probe, load_rotary, nvfp4_matvec, update_metadata,
    update_rotary,
};
use crate::aot::runtime::{Allocation, Device, bf16, f4e2m1fnx2, f8e4m3fn, f16};
use crate::contract::grouped_int::{
    CodePacking, GROUPED_INT_TILE_ROWS, GroupedIntLayout, GroupedIntPlan, GroupedIntWeight,
};
use crate::contract::kernels::{
    DenseBf16Out, DenseBf16Segment, DenseSegment, InputNorm, LMHEAD_MAX_SURVIVORS,
    LMHEAD_TOP_BLOCKS, LmHeadExactScratch, LmHeadIndexBuffers, LmHeadTopKBuffers, SegmentBf16Input,
    SegmentInput, SegmentWeight, WeightRef,
};
use crate::contract::plan::{
    DenseKernel, DenseRowsPlan, EmbeddingBatchPlan, EmbeddingPlan, Fp4QuantKind, Fp4QuantPlan,
    Fp4ScalePlan, Fp8QuantKind, Fp8QuantPlan, GemmLoop, GemmPlan, GreedyPlan, LastRowsKind,
    LastRowsPlan, LinearRowsPlan, NARROW_GRANULE, PoolGemvPlan, PromptPlan, RowsKernel, RowsPlan,
    SplitGemmPlan, THREE_ROWS,
};
use crate::contract::recording::Recording;
use crate::contract::target::Arch;
use crate::contract::{Buffer, Fp8, MatvecGeometry, ProbeGeometry, Projection};
use infer_core::Result;
use infer_ir::{CodeOffset, GroupedIntFormat};

const TOL_F32: f32 = 1e-4;
const TOL_BF16: f32 = 2e-2;
const TOL_FP8: f32 = 5e-2;
const TOL_DOT_INT8: f32 = 2.0;

fn idx_f32(index: usize) -> f32 {
    f32::from(u16::try_from(index).expect("small test index"))
}

fn signed_f32(value: i32) -> f32 {
    f32::from(i16::try_from(value).expect("small signed value"))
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

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn fp8_to_f32(bits: u8) -> f32 {
    let sign = u32::from(bits & 0x80) << 24;
    let exp = u32::from((bits >> 3) & 0x0f);
    let mant = u32::from(bits & 0x07);
    if exp == 0 && mant == 0 {
        return f32::from_bits(sign);
    }
    if exp == 15 && mant == 7 {
        return f32::from_bits(sign | 0x7fc0_0000);
    }
    if exp == 0 {
        let mag = idx_f32(mant as usize) * 2.0f32.powi(-9);
        return if sign != 0 { -mag } else { mag };
    }
    f32::from_bits(sign | ((exp + 120) << 23) | (mant << 20))
}

#[expect(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "Scalar E4M3FN reference mirrors exact GPU encoder bit operations"
)]
fn f32_to_fp8(val: f32) -> u8 {
    let bits = val.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7fff_ffff;
    if abs_bits > 0x7f80_0000 {
        return sign | 0x7f;
    }
    if val.abs() >= 448.0 {
        return sign | 0x7e;
    }
    let f32_exp = ((abs_bits >> 23) & 0xff).cast_signed();
    let f32_mant = abs_bits & 0x007f_ffff;
    let e = f32_exp - 127;
    if e >= -6 {
        let mut exp4 = (e + 7) as u32;
        let mut mant3 = f32_mant >> 20;
        let rem = f32_mant & 0x000f_ffff;
        let half = 0x0008_0000;
        if rem > half || (rem == half && (mant3 & 1) != 0) {
            mant3 += 1;
            if mant3 == 8 {
                mant3 = 0;
                exp4 += 1;
            }
        }
        if exp4 > 15 || (exp4 == 15 && mant3 > 6) {
            return sign | 0x7e;
        }
        return sign | (((exp4 << 3) | mant3) as u8);
    }
    let m24 = if f32_exp == 0 {
        f32_mant
    } else {
        0x0080_0000 | f32_mant
    };
    let shift = if f32_exp == 0 { 14 - (-126) } else { 14 - e };
    if shift >= 25 {
        return sign;
    }
    let mut quot = m24 >> shift;
    let mask = (1u32 << shift) - 1;
    let rem = m24 & mask;
    let half = 1u32 << (shift - 1);
    if rem > half || (rem == half && (quot & 1) != 0) {
        quot += 1;
    }
    if quot >= 8 {
        return sign | 0x08;
    }
    sign | (quot as u8)
}

fn fp4_to_f32(nibble: u8) -> f32 {
    const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mag = LUT[usize::from(nibble & 7)];
    if (nibble & 8) != 0 { -mag } else { mag }
}

fn f32_to_fp4(val: f32) -> u8 {
    let sign = u8::from(val.is_sign_negative()) << 3;
    let mag = val.abs();
    let code = if mag <= 0.25 {
        0
    } else if mag < 0.75 {
        1
    } else if mag <= 1.25 {
        2
    } else if mag < 1.75 {
        3
    } else if mag <= 2.5 {
        4
    } else if mag < 3.5 {
        5
    } else if mag <= 5.0 {
        6
    } else {
        7
    };
    sign | code
}

fn scalar_quant_fp4(
    rows: usize,
    cols: usize,
    input: &[f32],
    global_scale: f32,
) -> (Vec<u8>, Vec<u8>) {
    let groups = cols / 16;
    let mut codes = vec![0u8; rows * (cols / 2)];
    let mut scales = vec![0u8; rows * groups];
    for r in 0..rows {
        for g in 0..groups {
            let base = r * cols + g * 16;
            let amax = input[base..base + 16]
                .iter()
                .fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let raw_scale = (amax * (global_scale / 6.0)).min(448.0);
            let s_code = f32_to_fp8(raw_scale);
            let s_val = fp8_to_f32(s_code);
            let denom = if s_val == 0.0 { 1.0 } else { s_val };
            scales[r * groups + g] = s_code;
            for i in 0..8 {
                let v0 = (input[base + 2 * i] * (global_scale / denom)).clamp(-6.0, 6.0);
                let v1 = (input[base + 2 * i + 1] * (global_scale / denom)).clamp(-6.0, 6.0);
                let c0 = f32_to_fp4(v0);
                let c1 = f32_to_fp4(v1);
                codes[r * (cols / 2) + g * 8 + i] = (c0 & 0x0f) | ((c1 & 0x0f) << 4);
            }
        }
    }
    (codes, scales)
}

fn pack_grouped_int_weights(
    format: GroupedIntFormat,
    outputs: usize,
    columns: usize,
    raw_codes: &[u8],
) -> Vec<u8> {
    let layout = GroupedIntLayout::new(format, outputs, columns).expect("grouped-int layout");
    let tiles = outputs / GROUPED_INT_TILE_ROWS;
    let spans = columns / 256;
    let packing = CodePacking::of(format);
    let mut packed = vec![0u8; layout.codes];
    let nibble_plane = packing.nibble_plane(outputs * columns).unwrap_or(0);
    for tile in 0..tiles {
        for row_in_tile in 0..GROUPED_INT_TILE_ROWS {
            let out_row = tile * GROUPED_INT_TILE_ROWS + row_in_tile;
            for s in 0..spans {
                let tile_span = tile * spans + s;
                for v in 0..256 {
                    let code = raw_codes[out_row * columns + s * 256 + v];
                    match packing {
                        CodePacking::Byte => {
                            packed[(tile_span * 256 + v) * 16 + row_in_tile] = code;
                        }
                        CodePacking::Nibble => {
                            let g64 = v / 64;
                            let r64 = v % 64;
                            let lane = r64 % 32;
                            let dst = (tile_span * 128 + g64 * 32 + lane) * 16 + row_in_tile;
                            if r64 >= 32 {
                                packed[dst] |= (code & 0x0f) << 4;
                            } else {
                                packed[dst] |= code & 0x0f;
                            }
                        }
                        CodePacking::NibbleHigh { high_bits } => {
                            let g64 = v / 64;
                            let r64 = v % 64;
                            let lane = r64 % 32;
                            let dst = (tile_span * 128 + g64 * 32 + lane) * 16 + row_in_tile;
                            if r64 >= 32 {
                                packed[dst] |= (code & 0x0f) << 4;
                            } else {
                                packed[dst] |= code & 0x0f;
                            }
                            let hb = usize::try_from(high_bits).expect("high_bits");
                            let wide = 32 * hb;
                            let wk = v / wide;
                            let wj = v % wide;
                            let w = row_in_tile / 4;
                            let b = row_in_tile % 4;
                            let hi_val = (code >> 4) & ((1u8 << hb) - 1);
                            let shift = 4 * hb * wk + hb * b;
                            let word_idx = (tile_span * wide + wj) * 4 + w;
                            let byte_off = nibble_plane + word_idx * 4;
                            let mut word = u32::from_le_bytes([
                                packed[byte_off],
                                packed[byte_off + 1],
                                packed[byte_off + 2],
                                packed[byte_off + 3],
                            ]);
                            word |= u32::from(hi_val) << shift;
                            packed[byte_off..byte_off + 4].copy_from_slice(&word.to_le_bytes());
                        }
                    }
                }
            }
        }
    }
    packed
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_pack_and_scale_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;

    let cols = 300;
    let r0: Vec<f32> = (0..cols).map(|i| idx_f32(i).mul_add(0.25, -1.0)).collect();
    let r1: Vec<f32> = (0..cols).map(|i| idx_f32(i).mul_add(0.5, 2.0)).collect();
    let r2: Vec<f32> = (0..cols).map(|i| -(idx_f32(i) * 0.1)).collect();
    let row_a = device.upload(r0.clone()).expect("r0");
    let row_b = device.upload(r1.clone()).expect("r1");
    let row_c = device.upload(r2).expect("r2");
    let d_packed = device.zeros::<f32>(THREE_ROWS * cols).expect("packed");
    let out_a = device.zeros::<f32>(cols).expect("u0");
    let out_b = device.zeros::<f32>(cols).expect("u1");
    let out_c = device.zeros::<f32>(cols).expect("u2");
    let d_single = device.zeros::<f32>(cols).expect("single");
    run_graph(&device, |rec| {
        proj.pack_three(
            rec,
            cols,
            d_packed.buffer(),
            [row_a.buffer(), row_b.buffer(), row_c.buffer()],
        )?;
        proj.pack_row(
            rec,
            (THREE_ROWS, cols),
            d_packed.buffer(),
            row_b.buffer(),
            2,
        )?;
        proj.unpack_row(
            rec,
            (THREE_ROWS, cols),
            d_single.buffer(),
            d_packed.buffer(),
            2,
        )?;
        proj.unpack_three(
            rec,
            cols,
            [out_a.buffer(), out_b.buffer(), out_c.buffer()],
            d_packed.buffer(),
        )
    })
    .expect("pack/unpack");
    assert_close(&device.read(&out_a).expect("u0"), &r0, TOL_F32, "unpack0");
    assert_close(&device.read(&out_b).expect("u1"), &r1, TOL_F32, "unpack1");
    assert_close(&device.read(&out_c).expect("u2"), &r1, TOL_F32, "unpack2");
    assert_close(
        &device.read(&d_single).expect("single"),
        &r1,
        TOL_F32,
        "unpack_single",
    );

    let narrow_in: Vec<f32> = (0..NARROW_GRANULE)
        .map(|i| (idx_f32(i % 29) - 14.0) * 0.3)
        .collect();
    let d_narrow_in = device.upload(narrow_in.clone()).expect("nin");
    let d_narrow_out = device.zeros::<bf16>(NARROW_GRANULE).expect("nout");
    let cs_rows = 3;
    let cs_cols = 7;
    let cs_init: Vec<f32> = (0..cs_rows * cs_cols).map(|i| idx_f32(i) + 0.5).collect();
    let row_s = vec![2.0f32, -1.5, 0.5];
    let col_scale: Vec<f32> = (0..cs_cols).map(|c| 0.25 * (idx_f32(c) + 1.0)).collect();
    let d_cs_out = device.upload(cs_init.clone()).expect("cs_out");
    let row_factor = device.upload(row_s.clone()).expect("rs");
    let col_factor = device.upload(col_scale.clone()).expect("cs");
    run_graph(&device, |rec| {
        proj.narrow_bf16(rec, d_narrow_out.bf16_buffer(), d_narrow_in.buffer())?;
        proj.channel_scale(
            rec,
            cs_cols,
            d_cs_out.buffer(),
            row_factor.buffer(),
            col_factor.buffer(),
        )
    })
    .expect("narrow/channel_scale");
    let got_bf16: Vec<f32> = device
        .read(&d_narrow_out)
        .expect("nb")
        .into_iter()
        .map(f32::from)
        .collect();
    let exp_bf16: Vec<f32> = narrow_in
        .iter()
        .map(|&v| f32::from(bf16::from_f32(v)))
        .collect();
    assert_close(&got_bf16, &exp_bf16, 1e-6, "narrow_bf16");
    let mut exp_cs = vec![0.0f32; cs_rows * cs_cols];
    for r in 0..cs_rows {
        for c in 0..cs_cols {
            exp_cs[r * cs_cols + c] = (cs_init[r * cs_cols + c] * row_s[r]) * col_scale[c];
        }
    }
    assert_close(
        &device.read(&d_cs_out).expect("cs"),
        &exp_cs,
        TOL_F32,
        "channel_scale",
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn tiled_scales_follow_the_library_layout_and_pad_with_zeros() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    for rows in [16, 128, 200] {
        let plan = Fp4ScalePlan { rows, groups: 8 };
        let scales: Vec<f8e4m3fn> = (0..rows * plan.groups)
            .map(|i| f8e4m3fn::from_bits(u8::try_from((i * 3 + 7) % 120).expect("fp8")))
            .collect();
        let tiled = plan.tiled_bytes().expect("whole tiles");
        // Stale bytes past the last row must not survive.
        let out = device
            .upload(vec![f8e4m3fn::from_bits(0x55); tiled])
            .expect("tiles");
        let source = device.upload(scales.clone()).expect("scales");
        run_graph(&device, |rec| {
            proj.tile_fp4_scales(rec, &plan, out.operand(), source.operand())
        })
        .expect("tile scales");
        let got = device.read(&out).expect("tiles");
        for (offset, value) in got.into_iter().enumerate() {
            // cuBLASLt: `(row % 32) * 16 + (row / 32) * 4 + group` inside a 128 x 4 tile.
            let (tile, inside) = (offset / 512, offset % 512);
            let row = tile / 2 * 128 + (inside % 16) / 4 * 32 + inside / 16;
            let group = tile % 2 * 4 + inside % 4;
            let want = if row < rows {
                scales[row * plan.groups + group].to_bits()
            } else {
                0
            };
            assert_eq!(
                value.to_bits(),
                want,
                "rows {rows}: row {row} group {group}"
            );
        }
    }
}

/// The BF16 forms take the same codes and factors as the F32 ones and round only the result.
#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn bf16_fp8_quantizer_and_channel_scale_match_the_f32_kernels() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    // Columns on both sides of a block's thread count, one row all zero.
    let (rows, columns) = (3, 700);
    let wide: Vec<bf16> = (0..rows * columns)
        .map(|i| {
            let value = (idx_f32(i * 37 % 211) - 105.0) * 0.173;
            bf16::from_f32(if i / columns == 1 { 0.0 } else { value })
        })
        .collect();
    let widened: Vec<f32> = wide.iter().copied().map(f32::from).collect();
    let row: Vec<f32> = vec![2.0, -1.5, 0.37];
    let column: Vec<f32> = (0..columns).map(|c| 0.01 * (idx_f32(c) + 1.0)).collect();
    let (d_in, d_wide) = (
        device.upload(wide).expect("bf16 input"),
        device.upload(widened.clone()).expect("f32 input"),
    );
    let codes = [0, 1].map(|_| device.zeros::<f8e4m3fn>(rows * columns).expect("codes"));
    let scales = [0, 1].map(|_| device.zeros::<f32>(rows).expect("scales"));
    let (d_row, d_column) = (
        device.upload(row.clone()).expect("row"),
        device.upload(column.clone()).expect("column"),
    );
    let d_out = device.zeros::<bf16>(rows * columns).expect("out");
    run_graph(&device, |rec| {
        let plan = Fp8QuantPlan {
            kind: Fp8QuantKind::Whole,
            rows,
            columns,
        };
        proj.quantize_fp8(
            rec,
            &plan,
            codes[0].operand(),
            scales[0].operand(),
            d_wide.operand(),
        )?;
        proj.quantize_fp8_rows_bf16(
            rec,
            columns,
            codes[1].operand(),
            scales[1].operand(),
            d_in.operand(),
        )?;
        proj.channel_scale_bf16(
            rec,
            d_out.operand(),
            d_wide.operand(),
            d_row.operand(),
            d_column.operand(),
        )
    })
    .expect("BF16 forms");
    let [from_f32, from_bf16] = codes.map(|codes| device.read(&codes).expect("read codes"));
    assert_eq!(from_f32, from_bf16);
    let [from_f32, from_bf16] = scales.map(|scales| device.read(&scales).expect("read scales"));
    assert_eq!(from_f32, from_bf16);
    let expected: Vec<bf16> = widened
        .iter()
        .enumerate()
        .map(|(i, &value)| bf16::from_f32((value * row[i / columns]) * column[i % columns]))
        .collect();
    assert_eq!(device.read(&d_out).expect("read out"), expected);
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn bf16_fp4_codes_match_the_f32_quantizer() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    // The width leaves the last block partly empty; one row is zero.
    let (rows, columns) = (3, 1104);
    let narrow: Vec<bf16> = (0..rows * columns)
        .map(|i| {
            let value = (idx_f32(i * 37 % 211) - 105.0) * 0.173;
            bf16::from_f32(if i / columns == 1 { 0.0 } else { value })
        })
        .collect();
    let wide: Vec<f32> = narrow.iter().copied().map(f32::from).collect();
    let (d_narrow, d_wide) = (
        device.upload(narrow).expect("bf16 input"),
        device.upload(wide).expect("f32 input"),
    );
    let codes = [0, 1].map(|_| {
        device
            .zeros::<f4e2m1fnx2>(rows * columns / 2)
            .expect("codes")
    });
    let scales = [0, 1].map(|_| {
        device
            .zeros::<f8e4m3fn>(rows * columns / 16)
            .expect("scales")
    });
    let plan = Fp4QuantPlan {
        kind: Fp4QuantKind::Whole,
        rows,
        columns,
        codes_tile: [1, columns / 2],
        scales_tile: [1, columns / 16],
    };
    run_graph(&device, |rec| {
        let wide = (codes[0].operand(), scales[0].operand());
        let narrow = (codes[1].operand(), scales[1].operand());
        proj.quantize_fp4(rec, &plan, wide.0, wide.1, d_wide.operand(), 2.625)?;
        proj.quantize_fp4_bf16(rec, &plan, narrow.0, narrow.1, d_narrow.operand(), 2.625)
    })
    .expect("quantizers");
    let [from_f32, from_bf16] = codes.map(|codes| device.read(&codes).expect("read codes"));
    assert_eq!(from_f32, from_bf16);
    let [from_f32, from_bf16] = scales.map(|scales| device.read(&scales).expect("read scales"));
    assert_eq!(from_f32, from_bf16);
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn bf16_swiglu_codes_match_the_f32_quantizer() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    // The width leaves the last block partly empty.
    let (rows, columns) = (3, 1104);
    let factor = |salt: usize| -> Vec<bf16> {
        (0..rows * columns)
            .map(|i| bf16::from_f32(idx_f32((i * 37 + salt) % 201) / 40.0 - 2.5))
            .collect()
    };
    let (gate, up) = (factor(5), factor(83));
    let wide = |values: &[bf16]| {
        device
            .upload(values.iter().map(|v| v.to_f32()).collect::<Vec<f32>>())
            .expect("factor")
    };
    let (gate_f32, up_f32) = (wide(&gate), wide(&up));
    let (gate, up) = (
        device.upload(gate).expect("gate"),
        device.upload(up).expect("up"),
    );
    let plan = Fp4QuantPlan {
        kind: Fp4QuantKind::Whole,
        rows,
        columns,
        codes_tile: [1, columns / 2],
        scales_tile: [1, columns / 16],
    };
    let outputs = || {
        (
            device
                .zeros::<f4e2m1fnx2>(rows * columns / 2)
                .expect("codes"),
            device
                .zeros::<f8e4m3fn>(rows * columns / 16)
                .expect("scales"),
        )
    };
    let (want, got) = (outputs(), outputs());
    run_graph(&device, |rec| {
        proj.quantize_swiglu(
            rec,
            &plan,
            want.0.operand(),
            want.1.operand(),
            (gate_f32.operand(), up_f32.operand()),
            1.5,
        )?;
        proj.quantize_swiglu_bf16(
            rec,
            &plan,
            got.0.operand(),
            got.1.operand(),
            (gate.operand(), up.operand()),
            1.5,
        )
    })
    .expect("quantize");
    assert_eq!(
        device.read(&got.0).expect("codes"),
        device.read(&want.0).expect("codes")
    );
    assert_eq!(
        device.read(&got.1).expect("scales"),
        device.read(&want.1).expect("scales")
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_embedding_and_last_rows_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let dim = 260;
    let vocab = 6;
    let w_emb: Vec<bf16> = (0..vocab * dim)
        .map(|i| bf16::from_f32(idx_f32(i % 41).mul_add(0.1, -1.0)))
        .collect();
    let ext_row: Vec<f32> = (0..dim).map(|c| 100.0 + idx_f32(c)).collect();
    let batch_ext: Vec<f32> = (0..2 * dim).map(|i| 50.0 + idx_f32(i)).collect();
    let d_w_emb = device.upload(w_emb.clone()).expect("w_emb");
    let single_ext = device.upload(ext_row.clone()).expect("ext");
    let d_meta = device.upload(vec![0i32, 3, 0, 1]).expect("meta");
    let single_emb_out = device.zeros::<f32>(dim).expect("emb_out");
    let batch_ext_dev = device.upload(batch_ext.clone()).expect("bext");
    let batch_meta_dev = device
        .upload(vec![0i32, 2, 0, 0, 0, 4, 0, 1])
        .expect("bmeta");
    let batch_emb_out = device.zeros::<f32>(2 * dim).expect("bemb_out");
    let lr_rows: Vec<f32> = (0..8 * dim).map(|i| idx_f32(i) * 0.5).collect();
    let d_lr_rows = device.upload(lr_rows.clone()).expect("lr_rows");
    let d_lr_meta = device
        .upload(vec![0i32, 2, 0, 0, 0, 0, 0, 0])
        .expect("lr_meta");
    let d_lr_out = device.zeros::<f32>(2 * dim).expect("lr_out");
    run_graph(&device, |rec| {
        proj.embedding(
            rec,
            &EmbeddingPlan {
                dimension: dim,
                external: true,
            },
            single_emb_out.buffer(),
            d_w_emb.bf16_buffer(),
            single_ext.buffer(),
            d_meta.buffer(),
        )?;
        proj.embedding_batch(
            rec,
            &EmbeddingBatchPlan {
                dimension: dim,
                fields: 4,
                tile: 256,
            },
            batch_emb_out.buffer(),
            d_w_emb.bf16_buffer(),
            Some(batch_ext_dev.buffer()),
            batch_meta_dev.buffer(),
        )?;
        proj.last_rows(
            rec,
            &LastRowsPlan {
                kind: LastRowsKind::Segments { segment_rows: 4 },
                lanes: 8,
                hidden: dim,
            },
            d_lr_out.buffer(),
            d_lr_rows.buffer(),
            d_lr_meta.buffer(),
        )
    })
    .expect("embedding/last_rows");
    assert_close(
        &device.read(&single_emb_out).expect("eo"),
        &ext_row,
        TOL_F32,
        "embedding_override",
    );
    let mut exp_bemb = Vec::with_capacity(2 * dim);
    exp_bemb.extend((0..dim).map(|c| f32::from(w_emb[2 * dim + c])));
    exp_bemb.extend_from_slice(&batch_ext[dim..2 * dim]);
    assert_close(
        &device.read(&batch_emb_out).expect("beo"),
        &exp_bemb,
        TOL_F32,
        "embedding_batch",
    );
    let mut exp_lr = Vec::with_capacity(2 * dim);
    exp_lr.extend_from_slice(&lr_rows[dim..2 * dim]);
    exp_lr.extend_from_slice(&lr_rows[4 * dim..5 * dim]);
    assert_close(
        &device.read(&d_lr_out).expect("lro"),
        &exp_lr,
        TOL_F32,
        "last_rows",
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_dense_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let (rows, outputs, cols) = (3, 19, 64);
    let x: Vec<f32> = (0..rows * cols)
        .map(|i| (idx_f32(i % 13) - 6.0) * 0.25)
        .collect();
    let w_bf16: Vec<bf16> = (0..outputs * cols)
        .map(|i| bf16::from_f32((idx_f32(i % 11) - 5.0) * 0.125))
        .collect();
    let mut exp_dense = vec![0.0f32; rows * outputs];
    for r in 0..rows {
        for o in 0..outputs {
            let mut sum = 0.0f32;
            for c in 0..cols {
                sum = x[r * cols + c].mul_add(f32::from(w_bf16[o * cols + c]), sum);
            }
            exp_dense[r * outputs + o] = sum;
        }
    }
    let d_x = device.upload(x).expect("x");
    let d_w = device.upload(w_bf16).expect("w");
    let d_out = device.zeros::<f32>(rows * outputs).expect("out");
    let d_out2 = device.zeros::<f32>(rows * outputs).expect("out2");
    run_graph(&device, |rec| {
        proj.dense(
            rec,
            &DenseRowsPlan {
                kernel: DenseKernel::Prompt { tile: [16, 16] },
                rows,
                outputs,
                columns: cols,
            },
            d_out.buffer(),
            d_x.buffer(),
            d_w.bf16_buffer(),
        )?;
        proj.dense_pair(
            rec,
            &PromptPlan {
                rows,
                outputs,
                columns: cols,
                tile: [16, 16],
            },
            (d_out.buffer(), d_out2.buffer()),
            d_x.buffer(),
            (d_w.bf16_buffer(), d_w.bf16_buffer()),
        )?;
        proj.pool_gemv_bf16(
            rec,
            &PoolGemvPlan {
                rows,
                outputs,
                columns: cols,
                tile_rows: 16,
                tile_columns: 32,
            },
            d_out.buffer(),
            d_x.buffer(),
            d_w.bf16_buffer(),
        )?;
        proj.linear_rows(
            rec,
            &LinearRowsPlan {
                rows,
                row_tile: 4,
                output_tile: 16,
                depth: 32,
                columns: cols,
            },
            d_out2.buffer(),
            d_x.buffer(),
            d_w.bf16_buffer(),
        )
    })
    .expect("dense variants");
    assert_close(
        &device.read(&d_out).expect("d_out"),
        &exp_dense,
        TOL_BF16,
        "dense",
    );
    assert_close(
        &device.read(&d_out2).expect("d_out2"),
        &exp_dense,
        TOL_BF16,
        "linear_rows",
    );
}

/// Runs the native dense projection over `rows` rows of a fixed input and returns its outputs.
fn native_dense(device: &Device, (rows, outputs, cols): (usize, usize, usize)) -> Vec<f32> {
    let proj = kernels(0).projection;
    let d_x = device.upload(skinny_input(rows, cols)).expect("x");
    let d_w = device.upload(skinny_weight(outputs, cols)).expect("w");
    let d_out = device.upload(vec![f32::NAN; rows * outputs]).expect("out");
    run_graph(device, |rec| {
        proj.dense(
            rec,
            &DenseRowsPlan {
                kernel: DenseKernel::Native,
                rows,
                outputs,
                columns: cols,
            },
            d_out.buffer(),
            d_x.buffer(),
            d_w.bf16_buffer(),
        )
    })
    .expect("native dense");
    device.read(&d_out).expect("read")
}

fn skinny_input(rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| (idx_f32(i % 251) - 125.0).mul_add(0.0037, idx_f32(i % 7) * 1e-5))
        .collect()
}

fn skinny_weight(outputs: usize, cols: usize) -> Vec<bf16> {
    (0..outputs * cols)
        .map(|i| bf16::from_f32((idx_f32(i % 97) - 48.0) * 0.011))
        .collect()
}

/// Many-row projections with at most eight outputs (hyper-connection mixing, expert gates)
/// against an F64 reference over the exact F32 inputs, with every output a function of its
/// own row alone whatever the batch width.
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_dense_skinny_matches_reference() {
    let (device, _) = Device::open(0).expect("CUDA device");
    for (rows, outputs, cols) in [(37, 4, 8192), (128, 1, 2048), (9, 8, 260), (33, 3, 262)] {
        let got = native_dense(&device, (rows, outputs, cols));
        let x = skinny_input(rows, cols);
        let w = skinny_weight(outputs, cols);
        let want: Vec<f64> = (0..rows * outputs)
            .map(|i| {
                let (r, o) = (i / outputs, i % outputs);
                (0..cols)
                    .map(|c| f64::from(x[r * cols + c]) * f64::from(f32::from(w[o * cols + c])))
                    .sum()
            })
            .collect();
        let peak = want.iter().fold(1.0f64, |p, v| p.max(v.abs()));
        // Columns that are not a multiple of four take the tensor-core tile, which rounds the
        // input to BF16.
        let tolerance = if cols.is_multiple_of(4) { 1e-5 } else { 1e-2 };
        for (index, (&g, &e)) in got.iter().zip(&want).enumerate() {
            assert!(
                (f64::from(g) - e).abs() <= tolerance * peak,
                "skinny {rows}x{outputs}x{cols} at {index}: {g} vs {e}"
            );
        }
    }
    let narrow = native_dense(&device, (37, 4, 8192));
    let wide = native_dense(&device, (300, 4, 8192));
    assert!(
        narrow
            .iter()
            .zip(&wide)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "skinny rows depend on the batch width"
    );
}

/// The BF16 form of the many-row projection with at most eight outputs, past the rows the
/// matrix-vector kernels take, against an F64 reference over the same BF16 inputs.
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_dense_skinny_bf16_matches_reference() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    for (rows, outputs, cols) in [(37, 4, 8192), (128, 1, 2048), (300, 8, 260)] {
        let x: Vec<bf16> = skinny_input(rows, cols)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let w = skinny_weight(outputs, cols);
        let d_x = device.upload(x.clone()).expect("x");
        let d_w = device.upload(w.clone()).expect("w");
        let d_out = device
            .upload(vec![bf16::from_f32(f32::NAN); rows * outputs])
            .expect("out");
        run_graph(&device, |rec| {
            let plan = DenseRowsPlan {
                kernel: DenseKernel::Native,
                rows,
                outputs,
                columns: cols,
            };
            let (out, x) = (d_out.bf16_buffer(), d_x.bf16_buffer());
            proj.dense_bf16(rec, &plan, out, x, d_w.bf16_buffer())
        })
        .expect("skinny bf16");
        let got = device.read(&d_out).expect("read");
        for (index, value) in got.iter().enumerate() {
            let (r, o) = (index / outputs, index % outputs);
            let want: f64 = (0..cols)
                .map(|c| f64::from(x[r * cols + c].to_f32()) * f64::from(w[o * cols + c].to_f32()))
                .sum();
            // Half a BF16 unit in the last place, plus the F32 accumulation.
            let limit = want.abs().mul_add(1.0 / 256.0, 1e-3);
            assert!(
                (f64::from(value.to_f32()) - want).abs() <= limit,
                "skinny bf16 {rows}x{outputs}x{cols} at {index}: {value:?} vs {want}"
            );
        }
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_dense_segments_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let (outputs, cols) = (19, 64);
    let x: Vec<f32> = (0..2 * cols)
        .map(|i| (idx_f32(i % 13) - 6.0) * 0.25)
        .collect();
    let w_bf16: Vec<bf16> = (0..outputs * cols)
        .map(|i| bf16::from_f32((idx_f32(i % 11) - 5.0) * 0.125))
        .collect();
    let mut exp_dense = vec![0.0f32; 2 * outputs];
    for r in 0..2 {
        for o in 0..outputs {
            let mut sum = 0.0f32;
            for c in 0..cols {
                sum = x[r * cols + c].mul_add(f32::from(w_bf16[o * cols + c]), sum);
            }
            exp_dense[r * outputs + o] = sum;
        }
    }
    let d_w = device.upload(w_bf16).expect("w");
    let d_x1 = device.upload(x[..cols].to_vec()).expect("x1");
    let d_seg1 = device.zeros::<f32>(outputs).expect("seg1");
    let d_seg2 = device.zeros::<f32>(outputs).expect("seg2");
    let d_seg_rows = device.zeros::<f32>(2 * outputs).expect("seg_rows");
    let d_x2 = device.upload(x).expect("x2");
    let (streams, hidden) = (2, 8);
    let d_hc_w = device
        .upload(vec![bf16::from_f32(0.5); streams * hidden * cols])
        .expect("hc_w");
    let d_hc_xn = device
        .upload(vec![1.25f32; 2 * streams * hidden])
        .expect("hc_xn");
    let d_hc_out = device.zeros::<f32>(2 * hidden).expect("hc_out");
    run_graph(&device, |rec| {
        assert!(proj.dense_segments(
            rec,
            SegmentInput {
                first: d_x1.buffer(),
                norm: None,
            },
            &[
                DenseSegment {
                    out: d_seg1.buffer(),
                    weight: SegmentWeight::Bf16(d_w.bf16_buffer()),
                },
                DenseSegment {
                    out: d_seg2.buffer(),
                    weight: SegmentWeight::Bf16(d_w.bf16_buffer()),
                },
            ],
        )?);
        assert!(proj.dense_segments_rows(
            rec,
            2,
            d_x2.buffer(),
            &[DenseSegment {
                out: d_seg_rows.buffer(),
                weight: SegmentWeight::Bf16(d_w.bf16_buffer()),
            }],
            None,
        )?);
        assert!(proj.dense_hc_up_gate(
            rec,
            2,
            d_hc_out.buffer().into(),
            d_x2.buffer().into(),
            d_hc_w.bf16_buffer(),
            d_hc_xn.buffer().into(),
            streams,
        )?);
        Ok(())
    })
    .expect("dense_segments");
    assert_close(
        &device.read(&d_seg1).expect("s1"),
        &exp_dense[..outputs],
        TOL_BF16,
        "dense_segments",
    );
    assert_close(
        &device.read(&d_seg_rows).expect("sr"),
        &exp_dense,
        TOL_BF16,
        "dense_segments_rows",
    );
    assert!(
        device
            .read(&d_hc_out)
            .expect("hc_out")
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_dense_segments_fp8_block_and_channel_with_norm() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let (cols, out_blk, out_ch, block, eps, norm_off) = (256, 24, 17, 128, 1e-6f32, 0.25f32);
    let x: Vec<f32> = (0..cols)
        .map(|i| (idx_f32(i % 29) - 14.0) * 0.125)
        .collect();
    let norm_w: Vec<f32> = (0..cols)
        .map(|i| idx_f32(i % 13).mul_add(0.05, 0.5))
        .collect();
    let w_blk_fp8: Vec<f8e4m3fn> = (0..out_blk * cols)
        .map(|i| f8e4m3fn::from_bits(f32_to_fp8((idx_f32(i % 17) - 8.0) * 0.125)))
        .collect();
    let w_ch_fp8: Vec<f8e4m3fn> = (0..out_ch * cols)
        .map(|i| f8e4m3fn::from_bits(f32_to_fp8((idx_f32(i % 19) - 9.0) * 0.125)))
        .collect();
    let blk_scales: Vec<f32> = (0..out_blk * (cols / block))
        .map(|i| idx_f32(i % 7).mul_add(0.1, 0.2))
        .collect();
    let ch_scales: Vec<f32> = (0..out_ch)
        .map(|i| idx_f32(i % 5).mul_add(0.1, 0.3))
        .collect();

    let sq_mean = x.iter().map(|v| v * v).sum::<f32>() / idx_f32(cols);
    let inv_rms = 1.0f32 / (sq_mean + eps).sqrt();
    let normed: Vec<f32> = x
        .iter()
        .zip(norm_w.iter())
        .map(|(&xv, &wv)| xv * inv_rms * (wv + norm_off))
        .collect();

    let mut exp_blk = vec![0.0f32; out_blk];
    for o in 0..out_blk {
        let mut total = 0.0f32;
        for b in 0..(cols / block) {
            let mut part = 0.0f32;
            for c in 0..block {
                let k = b * block + c;
                part = normed[k].mul_add(fp8_to_f32(w_blk_fp8[o * cols + k].to_bits()), part);
            }
            total = part.mul_add(blk_scales[o * (cols / block) + b], total);
        }
        exp_blk[o] = total;
    }

    let mut exp_ch = vec![0.0f32; out_ch];
    for o in 0..out_ch {
        let mut part = 0.0f32;
        for k in 0..cols {
            part = normed[k].mul_add(fp8_to_f32(w_ch_fp8[o * cols + k].to_bits()), part);
        }
        exp_ch[o] = part * ch_scales[o];
    }

    let d_x = device.upload(x).expect("x");
    let d_nw = device.upload(norm_w).expect("nw");
    let d_weight_blk = device.upload(w_blk_fp8).expect("wb");
    let d_scales_blk = device.upload(blk_scales).expect("sb");
    let d_weight_ch = device.upload(w_ch_fp8).expect("wc");
    let d_scales_ch = device.upload(ch_scales).expect("sc");
    let d_out_blk = device.zeros::<f32>(out_blk).expect("ob");
    let d_out_ch = device.zeros::<f32>(out_ch).expect("oc");

    run_graph(&device, |rec| {
        assert!(proj.dense_segments(
            rec,
            SegmentInput {
                first: d_x.buffer(),
                norm: Some(InputNorm {
                    epsilon: eps,
                    scale: (d_nw.buffer(), norm_off),
                }),
            },
            &[
                DenseSegment {
                    out: d_out_blk.buffer(),
                    weight: SegmentWeight::Fp8Block {
                        weight: d_weight_blk.operand(),
                        scales: d_scales_blk.buffer(),
                        block,
                    },
                },
                DenseSegment {
                    out: d_out_ch.buffer(),
                    weight: SegmentWeight::Fp8Channel {
                        weight: d_weight_ch.operand(),
                        scales: d_scales_ch.buffer(),
                    },
                },
            ],
        )?);
        Ok(())
    })
    .expect("dense_segments_fp8");

    assert_close(
        &device.read(&d_out_blk).expect("ob"),
        &exp_blk,
        TOL_FP8,
        "fp8_blk_seg",
    );
    assert_close(
        &device.read(&d_out_ch).expect("oc"),
        &exp_ch,
        TOL_FP8,
        "fp8_ch_seg",
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_fp8_quant_and_gemm_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let (rows, outputs, cols, block) = (3, 19, 64, 16);
    let x: Vec<f32> = (0..rows * cols)
        .map(|i| (idx_f32(i % 13) - 6.0) * 0.25)
        .collect();
    let w_fp8: Vec<f8e4m3fn> = (0..outputs * cols)
        .map(|i| f8e4m3fn::from_bits(f32_to_fp8((idx_f32(i % 11) - 5.0) * 0.125)))
        .collect();
    let ch_scales = vec![0.75f32; outputs];
    let blk_scales = vec![0.5f32; outputs * (cols / block)];
    let d_x = device.upload(x.clone()).expect("x");
    let d_fp8_c = device.zeros::<f8e4m3fn>(rows * cols).expect("fp8_c");
    let row_scale_dev = device.zeros::<f32>(rows).expect("fp8_rs");
    let blk_scale_dev = device.zeros::<f32>(rows * (cols / block)).expect("fp8_bs");
    let d_w_fp8 = device.upload(w_fp8.clone()).expect("w_fp8");
    let ch_scale_dev = device.upload(ch_scales.clone()).expect("w_cs");
    let fp8_wscale_dev = device.upload(blk_scales).expect("w_bs");
    let d_gemm_row = device.zeros::<f32>(rows * outputs).expect("g_row");
    let d_gemm_blk = device.zeros::<f32>(rows * outputs).expect("g_blk");
    let d_w8a32 = device.zeros::<f32>(rows * outputs).expect("w8a32");
    run_fp8_suite(
        &device,
        proj.as_ref(),
        (rows, outputs, cols, block),
        (
            d_x.buffer(),
            d_fp8_c.operand(),
            row_scale_dev.buffer(),
            blk_scale_dev.buffer(),
        ),
        (
            d_w_fp8.operand(),
            ch_scale_dev.buffer(),
            fp8_wscale_dev.buffer(),
        ),
        (d_gemm_row.buffer(), d_gemm_blk.buffer(), d_w8a32.buffer()),
    );

    let mut exp_w8a32 = vec![0.0f32; rows * outputs];
    let mut exp_g_row = vec![0.0f32; rows * outputs];
    for r in 0..rows {
        let amax = x[r * cols..(r + 1) * cols]
            .iter()
            .fold(0.0f32, |a, &v| a.max(v.abs()));
        let xs = (amax / 448.0).max(1.0e-12);
        for o in 0..outputs {
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            for c in 0..cols {
                let wv = fp8_to_f32(w_fp8[o * cols + c].to_bits());
                s1 = x[r * cols + c].mul_add(wv, s1);
                let xc = fp8_to_f32(f32_to_fp8((x[r * cols + c] / xs).clamp(-448.0, 448.0)));
                s2 = xc.mul_add(wv, s2);
            }
            exp_w8a32[r * outputs + o] = s1 * ch_scales[o];
            exp_g_row[r * outputs + o] = s2 * xs * ch_scales[o];
        }
    }
    assert_close(
        &device.read(&d_w8a32).expect("w8a32"),
        &exp_w8a32,
        TOL_F32,
        "prompt_fp8",
    );
    assert_close(
        &device.read(&d_gemm_row).expect("gr"),
        &exp_g_row,
        TOL_FP8,
        "gemm_fp8_row",
    );
    assert!(
        device
            .read(&d_gemm_blk)
            .expect("gb")
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_fp8_gemv_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let (outputs, cols, block) = (17usize, 256usize, 128usize);
    let w_fp8: Vec<f8e4m3fn> = (0..outputs * cols)
        .map(|i| f8e4m3fn::from_bits(0x30 + u8::try_from(i % 15).expect("small mod")))
        .collect();
    let ch_scales: Vec<f32> = (0..outputs)
        .map(|i| idx_f32(i % 9).mul_add(0.1, 0.4))
        .collect();
    let blk_scales: Vec<f32> = (0..outputs * (cols / block))
        .map(|i| idx_f32(i % 11).mul_add(0.08, 0.3))
        .collect();
    let d_w = device.upload(w_fp8.clone()).expect("w_fp8");
    let d_ch = device.upload(ch_scales.clone()).expect("ch_s");
    let d_blk = device.upload(blk_scales.clone()).expect("blk_s");

    for rows in [1usize, 4] {
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| (idx_f32(i % 19) - 9.0) * 0.15)
            .collect();
        let d_x = device.upload(x.clone()).expect("x");
        let d_q = device.zeros::<f8e4m3fn>(rows * cols).expect("q");
        let d_xs_row = device.zeros::<f32>(rows).expect("xs_row");
        let d_xs_blk = device.zeros::<f32>(rows * (cols / block)).expect("xs_blk");
        let d_out_row = device.zeros::<f32>(rows * outputs).expect("out_row");
        let d_out_blk = device.zeros::<f32>(rows * outputs).expect("out_blk");
        run_fp8_suite(
            &device,
            proj.as_ref(),
            (rows, outputs, cols, block),
            (
                d_x.buffer(),
                d_q.operand(),
                d_xs_row.buffer(),
                d_xs_blk.buffer(),
            ),
            (d_w.operand(), d_ch.buffer(), d_blk.buffer()),
            (
                d_out_row.buffer(),
                d_out_blk.buffer(),
                device.zeros::<f32>(rows * outputs).expect("w8a32").buffer(),
            ),
        );
        let got_row = device.read(&d_out_row).expect("read out_row");
        let got_blk = device.read(&d_out_blk).expect("read out_blk");
        let blocks = cols / block;
        let mut exp_row = vec![0.0f32; rows * outputs];
        let mut exp_blk = vec![0.0f32; rows * outputs];
        for r in 0..rows {
            let amax = x[r * cols..(r + 1) * cols]
                .iter()
                .fold(0.0f32, |a, &v| a.max(v.abs()));
            let xs_ch = (amax / 448.0).max(1.0e-12);
            let xs_b: Vec<f32> = (0..blocks)
                .map(|b| {
                    let slice = &x[r * cols + b * block..r * cols + (b + 1) * block];
                    (slice.iter().fold(0.0f32, |a, &v| a.max(v.abs())) / 448.0).max(1.0e-12)
                })
                .collect();
            for o in 0..outputs {
                let mut sum_ch = 0.0f32;
                let mut sum_blk = 0.0f32;
                for b in 0..blocks {
                    let mut part = 0.0f32;
                    for c in (b * block)..((b + 1) * block) {
                        let wv = fp8_to_f32(w_fp8[o * cols + c].to_bits());
                        let q_ch =
                            fp8_to_f32(f32_to_fp8((x[r * cols + c] / xs_ch).clamp(-448.0, 448.0)));
                        let q_blk = fp8_to_f32(f32_to_fp8(
                            (x[r * cols + c] / xs_b[b]).clamp(-448.0, 448.0),
                        ));
                        sum_ch = q_ch.mul_add(wv, sum_ch);
                        part = q_blk.mul_add(wv, part);
                    }
                    sum_blk = (part * xs_b[b]).mul_add(blk_scales[o * blocks + b], sum_blk);
                }
                exp_row[r * outputs + o] = sum_ch * xs_ch * ch_scales[o];
                exp_blk[r * outputs + o] = sum_blk;
            }
        }
        assert_close(&got_row, &exp_row, TOL_FP8, "fp8_gemv_channel");
        assert_close(&got_blk, &exp_blk, TOL_FP8, "fp8_gemv_block");
    }
}

fn run_fp8_suite(
    device: &Device,
    proj: &dyn Projection,
    (rows, outputs, cols, block): (usize, usize, usize, usize),
    act: (
        Buffer<'_, f32>,
        Buffer<'_, Fp8>,
        Buffer<'_, f32>,
        Buffer<'_, f32>,
    ),
    weights: (Buffer<'_, Fp8>, Buffer<'_, f32>, Buffer<'_, f32>),
    outs: (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
) {
    run_graph(device, |rec| {
        let gplan = GemmPlan {
            main_loop: GemmLoop::Plain,
            rows,
            outputs,
            columns: cols,
            tile: [16, 16],
        };
        proj.quantize_fp8(
            rec,
            &Fp8QuantPlan {
                kind: Fp8QuantKind::Whole,
                rows,
                columns: cols,
            },
            act.1,
            act.2,
            act.0,
        )?;
        proj.gemm_fp8(
            rec,
            &gplan,
            outs.0,
            (act.1, act.2),
            WeightRef::Fp8 {
                weight: weights.0,
                scales: weights.1,
            },
            None,
        )?;
        proj.quantize_fp8(
            rec,
            &Fp8QuantPlan {
                kind: Fp8QuantKind::Block { block },
                rows,
                columns: cols,
            },
            act.1,
            act.3,
            act.0,
        )?;
        proj.gemm_fp8(
            rec,
            &gplan,
            outs.1,
            (act.1, act.3),
            WeightRef::Fp8 {
                weight: weights.0,
                scales: weights.2,
            },
            Some(block),
        )?;
        proj.prompt_fp8(
            rec,
            &PromptPlan {
                rows,
                outputs,
                columns: cols,
                tile: [16, 16],
            },
            outs.2,
            act.0,
            WeightRef::Fp8 {
                weight: weights.0,
                scales: weights.1,
            },
        )
    })
    .expect("fp8 gemm");
}

fn fp8_reference_entry(
    x_codes: &[f8e4m3fn],
    x_scales: &[f32],
    w_codes: &[f8e4m3fn],
    w_scales: &[f32],
    (r, o, cols, block): (usize, usize, usize, Option<usize>),
) -> f32 {
    block.map_or_else(
        || {
            let mut sum = 0.0f32;
            for c in 0..cols {
                let xv = fp8_to_f32(x_codes[r * cols + c].to_bits());
                let wv = fp8_to_f32(w_codes[o * cols + c].to_bits());
                sum = xv.mul_add(wv, sum);
            }
            (sum * x_scales[r]) * w_scales[o]
        },
        |b| {
            let blocks = cols / b;
            let mut total = 0.0f32;
            for blk in 0..blocks {
                let mut part = 0.0f32;
                for c in (blk * b)..((blk + 1) * b) {
                    let xv = fp8_to_f32(x_codes[r * cols + c].to_bits());
                    let wv = fp8_to_f32(w_codes[o * cols + c].to_bits());
                    part = xv.mul_add(wv, part);
                }
                total = part.mul_add(
                    x_scales[r * blocks + blk] * w_scales[o * blocks + blk],
                    total,
                );
            }
            total
        },
    )
}

fn run_fp8_mma_case(
    device: &Device,
    proj: &dyn Projection,
    rows: usize,
    outputs: usize,
    cols: usize,
    block: Option<usize>,
    sample_only: bool,
) {
    let blocks = block.map_or(1, |b| cols / b);
    let x_codes: Vec<f8e4m3fn> = (0..rows * cols)
        .map(|i| f8e4m3fn::from_bits(f32_to_fp8((idx_f32(i % 13) - 6.0) * 0.125)))
        .collect();
    let w_codes: Vec<f8e4m3fn> = (0..outputs * cols)
        .map(|i| f8e4m3fn::from_bits(f32_to_fp8((idx_f32((i * 3) % 11) - 5.0) * 0.125)))
        .collect();
    let x_scales: Vec<f32> = (0..rows * blocks)
        .map(|i| idx_f32(i % 7).mul_add(0.1, 0.4))
        .collect();
    let w_scales: Vec<f32> = (0..outputs * blocks)
        .map(|i| idx_f32(i % 9).mul_add(0.08, 0.3))
        .collect();

    let x_codes_dev = device.upload(x_codes.clone()).expect("x_codes");
    let act_scales_dev = device.upload(x_scales.clone()).expect("x_scales");
    let w_codes_dev = device.upload(w_codes.clone()).expect("w_codes");
    let wt_scales_dev = device.upload(w_scales.clone()).expect("w_scales");
    let out_dev = device.zeros::<f32>(rows * outputs).expect("out");

    run_graph(device, |rec| {
        let plan = GemmPlan {
            main_loop: GemmLoop::Plain,
            rows,
            outputs,
            columns: cols,
            tile: [32, 64],
        };
        proj.gemm_fp8_mma(
            rec,
            &plan,
            out_dev.buffer(),
            (x_codes_dev.operand(), act_scales_dev.buffer()),
            WeightRef::Fp8 {
                weight: w_codes_dev.operand(),
                scales: wt_scales_dev.buffer(),
            },
            block,
        )
    })
    .expect("gemm_fp8_mma");

    let got = device.read(&out_dev).expect("read mma out");
    assert!(
        got.iter().all(|v| v.is_finite()),
        "non-finite output for ({rows}, {outputs}, {cols}, {block:?})"
    );
    if sample_only {
        let sample_rows = [0usize, 15, 16, 63, 64, 65, rows / 2, rows - 1];
        let sample_cols = [
            0usize,
            7,
            8,
            63,
            64,
            127,
            128,
            129,
            outputs / 2,
            outputs - 1,
        ];
        for &r in &sample_rows {
            for &o in &sample_cols {
                let want = fp8_reference_entry(
                    &x_codes,
                    &x_scales,
                    &w_codes,
                    &w_scales,
                    (r, o, cols, block),
                );
                let diff = (got[r * outputs + o] - want).abs();
                assert!(
                    diff <= TOL_FP8,
                    "mma({rows}x{outputs}x{cols},{block:?})[{r},{o}] got={}, want={want}, diff={diff}",
                    got[r * outputs + o]
                );
            }
        }
    } else {
        let mut expected = vec![0.0f32; rows * outputs];
        for r in 0..rows {
            for o in 0..outputs {
                expected[r * outputs + o] = fp8_reference_entry(
                    &x_codes,
                    &x_scales,
                    &w_codes,
                    &w_scales,
                    (r, o, cols, block),
                );
            }
        }
        assert_close(&got, &expected, TOL_FP8, "gemm_fp8_mma");
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_fp8_mma_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    for block in [Some(128usize), None] {
        // m16 small-M tile, m32 base tile, and saturated m64 tile.
        run_fp8_mma_case(&device, proj.as_ref(), 13, 71, 256, block, false);
        run_fp8_mma_case(&device, proj.as_ref(), 35, 131, 256, block, false);
        run_fp8_mma_case(&device, proj.as_ref(), 515, 2051, 256, block, true);
    }
    // Non-64 block size and unaligned K fallbacks on SM89+ and Ampere paths.
    run_fp8_mma_case(&device, proj.as_ref(), 11, 37, 48, Some(16), false);
    run_fp8_mma_case(&device, proj.as_ref(), 11, 37, 52, None, false);

    // Vectorized 4-block uint4 FP8 block-128 GEMV path (rows = 1, 4, 8; cols = 512).
    let (outputs, cols, block) = (35usize, 512usize, 128usize);
    let blocks = cols / block;
    let w_codes: Vec<f8e4m3fn> = (0..outputs * cols)
        .map(|i| f8e4m3fn::from_bits(f32_to_fp8((idx_f32((i * 5) % 11) - 5.0) * 0.125)))
        .collect();
    let w_scales: Vec<f32> = (0..outputs * blocks)
        .map(|i| idx_f32(i % 9).mul_add(0.08, 0.3))
        .collect();
    let wt_codes_dev = device.upload(w_codes.clone()).expect("w_codes");
    let wt_scales_dev = device.upload(w_scales.clone()).expect("w_scales");
    for rows in [1usize, 4, 8] {
        let x_codes: Vec<f8e4m3fn> = (0..rows * cols)
            .map(|i| f8e4m3fn::from_bits(f32_to_fp8((idx_f32(i % 13) - 6.0) * 0.125)))
            .collect();
        let x_scales: Vec<f32> = (0..rows * blocks)
            .map(|i| idx_f32(i % 7).mul_add(0.1, 0.4))
            .collect();
        let act_codes_dev = device.upload(x_codes.clone()).expect("act_codes");
        let act_scales_dev = device.upload(x_scales.clone()).expect("act_scales");
        let out_dev = device.zeros::<f32>(rows * outputs).expect("out");
        run_graph(&device, |rec| {
            let plan = GemmPlan {
                main_loop: GemmLoop::Plain,
                rows,
                outputs,
                columns: cols,
                tile: [16, 16],
            };
            proj.gemm_fp8(
                rec,
                &plan,
                out_dev.buffer(),
                (act_codes_dev.operand(), act_scales_dev.buffer()),
                WeightRef::Fp8 {
                    weight: wt_codes_dev.operand(),
                    scales: wt_scales_dev.buffer(),
                },
                Some(block),
            )
        })
        .expect("gemv_fp8_4block");
        let got = device.read(&out_dev).expect("read gemv4");
        let mut expected = vec![0.0f32; rows * outputs];
        for r in 0..rows {
            for o in 0..outputs {
                expected[r * outputs + o] = fp8_reference_entry(
                    &x_codes,
                    &x_scales,
                    &w_codes,
                    &w_scales,
                    (r, o, cols, Some(block)),
                );
            }
        }
        assert_close(&got, &expected, TOL_FP8, "gemv_fp8_4block");
    }
}

fn run_fp8_mma_blk128_case(
    device: &Device,
    proj: &dyn Projection,
    (rows, outputs, cols, stride): (usize, usize, usize, usize),
    sample_only: bool,
) {
    let blocks = cols / 128;
    let row_blocks = outputs.div_ceil(128);
    let x_codes: Vec<f8e4m3fn> = (0..rows * cols)
        .map(|i| f8e4m3fn::from_bits(f32_to_fp8((idx_f32(i % 13) - 6.0) * 0.125)))
        .collect();
    let w_codes: Vec<f8e4m3fn> = (0..outputs * cols)
        .map(|i| f8e4m3fn::from_bits(f32_to_fp8((idx_f32((i * 3) % 11) - 5.0) * 0.125)))
        .collect();
    let x_scales: Vec<f32> = (0..rows * blocks)
        .map(|i| idx_f32(i % 7).mul_add(0.1, 0.4))
        .collect();
    let mut w_scales_compact = vec![0.0_f32; row_blocks * stride];
    let mut w_scales_expanded = Vec::with_capacity(outputs * blocks);
    for rb in 0..row_blocks {
        for b in 0..blocks {
            w_scales_compact[rb * stride + b] = idx_f32((rb * blocks + b) % 9).mul_add(0.08, 0.3);
        }
    }
    for o in 0..outputs {
        let rb = o / 128;
        w_scales_expanded.extend_from_slice(&w_scales_compact[rb * stride..rb * stride + blocks]);
    }

    let x_codes_dev = device.upload(x_codes).expect("x_codes");
    let x_scales_dev = device.upload(x_scales).expect("x_scales");
    let w_codes_dev = device.upload(w_codes).expect("w_codes");
    let w_compact_dev = device.upload(w_scales_compact).expect("w_compact");
    let w_expanded_dev = device.upload(w_scales_expanded).expect("w_expanded");
    let out_compact = device.zeros::<f32>(rows * outputs).expect("out_compact");
    let out_expanded = device.zeros::<f32>(rows * outputs).expect("out_expanded");

    run_graph(device, |rec| {
        let plan = GemmPlan {
            main_loop: GemmLoop::Plain,
            rows,
            outputs,
            columns: cols,
            tile: [32, 64],
        };
        proj.gemm_fp8_mma(
            rec,
            &plan,
            out_compact.buffer(),
            (x_codes_dev.operand(), x_scales_dev.buffer()),
            WeightRef::Fp8Block128 {
                weight: w_codes_dev.operand(),
                scales: w_compact_dev.buffer(),
                scale_stride: stride,
            },
            Some(128),
        )?;
        proj.gemm_fp8_mma(
            rec,
            &plan,
            out_expanded.buffer(),
            (x_codes_dev.operand(), x_scales_dev.buffer()),
            WeightRef::Fp8 {
                weight: w_codes_dev.operand(),
                scales: w_expanded_dev.buffer(),
            },
            Some(128),
        )
    })
    .expect("gemm_fp8_mma blk128 parity");

    let got_compact = device.read(&out_compact).expect("read compact");
    let got_expanded = device.read(&out_expanded).expect("read expanded");
    if sample_only {
        for r in [0usize, 15, 63, 64, rows - 1] {
            for o in [0usize, 63, 127, 128, outputs - 1] {
                let idx_out = r * outputs + o;
                assert!(
                    (got_compact[idx_out] - got_expanded[idx_out]).abs() <= 1e-5,
                    "blk128 compact vs expanded ({rows}x{outputs}x{cols})[{r},{o}]: {} vs {}",
                    got_compact[idx_out],
                    got_expanded[idx_out]
                );
            }
        }
    } else {
        assert_close(
            &got_compact,
            &got_expanded,
            1e-5,
            "fp8_mma_blk128_compact_vs_expanded",
        );
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_fp8_mma_blk128_compact_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    // m16 (16 rows), m32 (64 rows), m64 interior (512x2048, 128 CTAs), and m64 boundary (515x2051, 153 CTAs).
    run_fp8_mma_blk128_case(&device, proj.as_ref(), (16, 192, 256, 4), false);
    run_fp8_mma_blk128_case(&device, proj.as_ref(), (64, 256, 256, 4), false);
    run_fp8_mma_blk128_case(&device, proj.as_ref(), (512, 2048, 256, 4), true);
    run_fp8_mma_blk128_case(&device, proj.as_ref(), (515, 2051, 256, 4), false);
}

fn upload_compact_fp8_weight(
    device: &Device,
    outputs: usize,
    cols: usize,
    stride: usize,
    seed: usize,
) -> (Allocation<f8e4m3fn>, Allocation<f32>) {
    let blocks = cols / 128;
    let row_blocks = outputs.div_ceil(128);
    let w_codes: Vec<f8e4m3fn> = (0..outputs * cols)
        .map(|i| f8e4m3fn::from_bits(f32_to_fp8((idx_f32((i * 3 + seed) % 13) - 6.0) * 0.125)))
        .collect();
    let mut w_scales = vec![0.0_f32; row_blocks * stride];
    for rb in 0..row_blocks {
        for b in 0..blocks {
            w_scales[rb * stride + b] = idx_f32((rb * blocks + b + seed) % 9).mul_add(0.08, 0.3);
        }
    }
    (
        device.upload(w_codes).expect("w_codes"),
        device.upload(w_scales).expect("w_scales"),
    )
}

struct Fused3ParityOutputs<'a> {
    reference: &'a [Allocation<f32>; 3],
    fused_full: &'a [Allocation<f32>; 3],
    fused_active: &'a [Allocation<f32>; 3],
    single_active: &'a Allocation<f32>,
}

fn assert_fused3_parity(
    device: &Device,
    ns: [usize; 3],
    active_count: usize,
    outputs: &Fused3ParityOutputs<'_>,
    sentinel: f32,
) {
    let active_single = device
        .read(outputs.single_active)
        .expect("read active single");
    let ref0 = device.read(&outputs.reference[0]).expect("read ref0");
    assert_close(
        &active_single[..active_count * ns[0]],
        &ref0[..active_count * ns[0]],
        1e-5,
        "blk128_active_single_prefix",
    );
    assert!(
        active_single[256 * ns[0]..]
            .iter()
            .all(|v| (v - sentinel).abs() < 1e-6),
        "padded M-tiles must stay untouched when active_rows[1] < rows"
    );
    for (i, &n) in ns.iter().enumerate() {
        let full = device.read(&outputs.fused_full[i]).expect("read full");
        let got = device.read(&outputs.fused_active[i]).expect("read fused");
        let exp = device.read(&outputs.reference[i]).expect("read ref");
        assert_close(&full, &exp, 1e-5, "blk128_fused3_full");
        assert_close(
            &got[..active_count * n],
            &exp[..active_count * n],
            1e-5,
            "blk128_fused3_prefix",
        );
        assert!(
            got[256 * n..].iter().all(|v| (v - sentinel).abs() < 1e-6),
            "fused3 padded M-tiles must stay untouched"
        );
    }
}

fn verify_fused3_outputs(
    device: &Device,
    proj: &dyn Projection,
    (rows, cols, ns): (usize, usize, [usize; 3]),
    (d_x_codes, d_x_scales): (&Allocation<f8e4m3fn>, &Allocation<f32>),
    weight_refs: &[WeightRef<'_>; 3],
    active_count: usize,
) {
    let sentinel = -99.0_f32;
    let d_ref = ns.map(|n| device.zeros::<f32>(rows * n).expect("ref"));
    let d_fused_full = ns.map(|n| device.zeros::<f32>(rows * n).expect("fused_full"));
    let d_fused = ns.map(|n| device.upload(vec![sentinel; rows * n]).expect("fused"));
    let d_active_single = device
        .upload(vec![sentinel; rows * ns[0]])
        .expect("active_single");
    let d_meta = device
        .upload(vec![0i32, i32::try_from(active_count).expect("i32"), 0])
        .expect("meta");
    run_graph(device, |rec| {
        for i in 0..3 {
            proj.gemm_fp8_mma(
                rec,
                &GemmPlan {
                    main_loop: GemmLoop::Plain,
                    rows,
                    outputs: ns[i],
                    columns: cols,
                    tile: [64, 128],
                },
                d_ref[i].buffer(),
                (d_x_codes.operand(), d_x_scales.buffer()),
                weight_refs[i],
                Some(128),
            )?;
        }
        proj.gemm_fp8_mma_active(
            rec,
            &GemmPlan {
                main_loop: GemmLoop::Plain,
                rows,
                outputs: ns[0],
                columns: cols,
                tile: [64, 128],
            },
            d_active_single.buffer(),
            (d_x_codes.operand(), d_x_scales.buffer()),
            weight_refs[0],
            (Some(128), Some(d_meta.buffer())),
        )?;
        let fused_plan = GemmPlan {
            main_loop: GemmLoop::Plain,
            rows,
            outputs: ns.iter().sum(),
            columns: cols,
            tile: [64, 128],
        };
        proj.gemm_fp8_mma_fused3(
            rec,
            &fused_plan,
            [
                d_fused_full[0].buffer(),
                d_fused_full[1].buffer(),
                d_fused_full[2].buffer(),
            ],
            (d_x_codes.operand(), d_x_scales.buffer()),
            *weight_refs,
            None,
        )?;
        proj.gemm_fp8_mma_fused3(
            rec,
            &fused_plan,
            [
                d_fused[0].buffer(),
                d_fused[1].buffer(),
                d_fused[2].buffer(),
            ],
            (d_x_codes.operand(), d_x_scales.buffer()),
            *weight_refs,
            Some(d_meta.buffer()),
        )
    })
    .expect("fused3 and active_rows parity");

    assert_fused3_parity(
        device,
        ns,
        active_count,
        &Fused3ParityOutputs {
            reference: &d_ref,
            fused_full: &d_fused_full,
            fused_active: &d_fused,
            single_active: &d_active_single,
        },
        sentinel,
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_fp8_mma_blk128_fused3_and_active_rows() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let (rows, cols) = (512usize, 512usize);
    let blocks = cols / 128;
    let ns = [2048usize, 1024usize, 1024usize];
    let strides = [6usize, 5usize, 4usize];
    let x_codes: Vec<f8e4m3fn> = (0..rows * cols)
        .map(|i| f8e4m3fn::from_bits(f32_to_fp8((idx_f32(i % 13) - 6.0) * 0.125)))
        .collect();
    let x_scales: Vec<f32> = (0..rows * blocks)
        .map(|i| idx_f32(i % 7).mul_add(0.1, 0.4))
        .collect();
    let d_x_codes = device.upload(x_codes).expect("x_codes");
    let d_x_scales = device.upload(x_scales).expect("x_scales");
    let w0 = upload_compact_fp8_weight(&device, ns[0], cols, strides[0], 1);
    let w1 = upload_compact_fp8_weight(&device, ns[1], cols, strides[1], 3);
    let w2 = upload_compact_fp8_weight(&device, ns[2], cols, strides[2], 7);
    let weight_refs = [
        WeightRef::Fp8Block128 {
            weight: w0.0.operand(),
            scales: w0.1.buffer(),
            scale_stride: strides[0],
        },
        WeightRef::Fp8Block128 {
            weight: w1.0.operand(),
            scales: w1.1.buffer(),
            scale_stride: strides[1],
        },
        WeightRef::Fp8Block128 {
            weight: w2.0.operand(),
            scales: w2.1.buffer(),
            scale_stride: strides[2],
        },
    ];
    verify_fused3_outputs(
        &device,
        proj.as_ref(),
        (rows, cols, ns),
        (&d_x_codes, &d_x_scales),
        &weight_refs,
        193,
    );
}

fn verify_fused2_outputs(
    device: &Device,
    proj: &dyn Projection,
    (rows, cols, ns): (usize, usize, [usize; 2]),
    (d_x_codes, d_x_scales): (&Allocation<f8e4m3fn>, &Allocation<f32>),
    weight_refs: &[WeightRef<'_>; 2],
    active_count: usize,
) {
    let sentinel = -99.0_f32;
    let d_ref = ns.map(|n| device.zeros::<f32>(rows * n).expect("ref"));
    let d_fused_full = ns.map(|n| device.zeros::<f32>(rows * n).expect("fused2_full"));
    let d_fused = ns.map(|n| device.upload(vec![sentinel; rows * n]).expect("fused2"));
    let d_meta = device
        .upload(vec![0i32, i32::try_from(active_count).expect("i32"), 0])
        .expect("meta");
    run_graph(device, |rec| {
        for i in 0..2 {
            proj.gemm_fp8_mma(
                rec,
                &GemmPlan {
                    main_loop: GemmLoop::Plain,
                    rows,
                    outputs: ns[i],
                    columns: cols,
                    tile: [64, 128],
                },
                d_ref[i].buffer(),
                (d_x_codes.operand(), d_x_scales.buffer()),
                weight_refs[i],
                Some(128),
            )?;
        }
        let fused_plan = GemmPlan {
            main_loop: GemmLoop::Plain,
            rows,
            outputs: ns.iter().sum(),
            columns: cols,
            tile: [64, 128],
        };
        proj.gemm_fp8_mma_fused2(
            rec,
            &fused_plan,
            [d_fused_full[0].buffer(), d_fused_full[1].buffer()],
            (d_x_codes.operand(), d_x_scales.buffer()),
            *weight_refs,
            None,
        )?;
        proj.gemm_fp8_mma_fused2(
            rec,
            &fused_plan,
            [d_fused[0].buffer(), d_fused[1].buffer()],
            (d_x_codes.operand(), d_x_scales.buffer()),
            *weight_refs,
            Some(d_meta.buffer()),
        )
    })
    .expect("fused2 parity");
    for (i, &n) in ns.iter().enumerate() {
        let full = device.read(&d_fused_full[i]).expect("read full");
        let got = device.read(&d_fused[i]).expect("read active");
        let exp = device.read(&d_ref[i]).expect("read ref");
        assert_close(&full, &exp, 1e-5, "blk128_fused2_full");
        assert_close(
            &got[..active_count * n],
            &exp[..active_count * n],
            1e-5,
            "blk128_fused2_prefix",
        );
        assert!(
            got[256 * n..].iter().all(|v| (v - sentinel).abs() < 1e-6),
            "fused2 padded M-tiles must stay untouched"
        );
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_fp8_mma_blk128_fused2_and_active_rows() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let (rows, cols) = (512usize, 512usize);
    let blocks = cols / 128;
    let ns = [6144usize, 6144usize];
    let strides = [4usize, 5usize];
    let x_codes: Vec<f8e4m3fn> = (0..rows * cols)
        .map(|i| f8e4m3fn::from_bits(f32_to_fp8((idx_f32(i % 13) - 6.0) * 0.125)))
        .collect();
    let x_scales: Vec<f32> = (0..rows * blocks)
        .map(|i| idx_f32(i % 7).mul_add(0.1, 0.4))
        .collect();
    let d_x_codes = device.upload(x_codes).expect("x_codes");
    let d_x_scales = device.upload(x_scales).expect("x_scales");
    let w0 = upload_compact_fp8_weight(&device, ns[0], cols, strides[0], 2);
    let w1 = upload_compact_fp8_weight(&device, ns[1], cols, strides[1], 5);
    let weight_refs = [
        WeightRef::Fp8Block128 {
            weight: w0.0.operand(),
            scales: w0.1.buffer(),
            scale_stride: strides[0],
        },
        WeightRef::Fp8Block128 {
            weight: w1.0.operand(),
            scales: w1.1.buffer(),
            scale_stride: strides[1],
        },
    ];
    verify_fused2_outputs(
        &device,
        proj.as_ref(),
        (rows, cols, ns),
        (&d_x_codes, &d_x_scales),
        &weight_refs,
        193,
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_fp8_swiglu_block_quant_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let (rows, cols, block) = (17usize, 512usize, 128usize);
    let blocks = cols / block;
    let gate: Vec<f32> = (0..rows * cols)
        .map(|i| (idx_f32((i * 7) % 29) - 14.0) * 0.25)
        .collect();
    let up: Vec<f32> = (0..rows * cols)
        .map(|i| (idx_f32((i * 11) % 23) - 11.0) * 0.25)
        .collect();
    let mut exp_scales = vec![0.0f32; rows * blocks];
    let mut exp_codes = vec![0u8; rows * cols];
    for r in 0..rows {
        for b in 0..blocks {
            let base = r * cols + b * block;
            let mut vals = Vec::with_capacity(block);
            let mut amax = 0.0f32;
            for c in 0..block {
                let v = silu(gate[base + c]) * up[base + c];
                amax = amax.max(v.abs());
                vals.push(v);
            }
            let scale = (amax / 448.0f32).max(1.0e-12f32);
            exp_scales[r * blocks + b] = scale;
            let inv = 1.0f32 / scale;
            for (c, &v) in vals.iter().enumerate() {
                exp_codes[base + c] = f32_to_fp8((v * inv).clamp(-448.0f32, 448.0f32));
            }
        }
    }

    let d_gate = device.upload(gate).expect("gate");
    let d_up = device.upload(up).expect("up");
    let d_codes_rm = device.zeros::<f8e4m3fn>(rows * cols).expect("codes_rm");
    let d_scales_rm = device.zeros::<f32>(rows * blocks).expect("scales_rm");
    let d_codes_t = device.zeros::<f8e4m3fn>(rows * cols).expect("codes_t");
    let d_scales_t = device.zeros::<f32>(blocks * rows).expect("scales_t");

    run_graph(&device, |rec| {
        proj.quantize_swiglu_fp8(
            rec,
            &Fp8QuantPlan {
                kind: Fp8QuantKind::Block { block },
                rows,
                columns: cols,
            },
            d_codes_rm.operand(),
            d_scales_rm.buffer(),
            (d_gate.buffer(), d_up.buffer()),
        )?;
        proj.quantize_swiglu_fp8(
            rec,
            &Fp8QuantPlan {
                kind: Fp8QuantKind::BlockTransposed { block },
                rows,
                columns: cols,
            },
            d_codes_t.operand(),
            d_scales_t.buffer(),
            (d_gate.buffer(), d_up.buffer()),
        )
    })
    .expect("quantize_swiglu_fp8_block");

    let read_codes = |buf: &Allocation<f8e4m3fn>| -> Vec<u8> {
        device
            .read(buf)
            .expect("read codes")
            .into_iter()
            .map(f8e4m3fn::to_bits)
            .collect()
    };
    let codes_rm = read_codes(&d_codes_rm);
    let codes_t = read_codes(&d_codes_t);
    assert_eq!(codes_t, codes_rm);
    for (idx, (&got_bits, &exp_bits)) in codes_rm.iter().zip(exp_codes.iter()).enumerate() {
        let got_val = fp8_to_f32(got_bits);
        let exp_val = fp8_to_f32(exp_bits);
        assert!(
            (got_val - exp_val).abs() <= 0.125,
            "swiglu fp8 code mismatch at {idx}: got {got_val} (0x{got_bits:02x}) vs exp {exp_val} (0x{exp_bits:02x})"
        );
    }
    let scales_rm = device.read(&d_scales_rm).expect("read scales_rm");
    let scales_t = device.read(&d_scales_t).expect("read scales_t");
    assert_close(&scales_rm, &exp_scales, 1e-6, "swiglu_fp8_block_scales");
    for r in 0..rows {
        for b in 0..blocks {
            assert_eq!(
                scales_t[b * rows + r].to_bits(),
                scales_rm[r * blocks + b].to_bits(),
                "swiglu transposed scale mismatch at ({r}, {b})"
            );
        }
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_fp8_block_transposed_quant_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let (rows, cols, block) = (17usize, 512usize, 128usize);
    let blocks = cols / block;
    let x: Vec<f32> = (0..rows * cols)
        .map(|i| (idx_f32((i * 7) % 29) - 14.0) * 0.25)
        .collect();
    let d_x = device.upload(x).expect("x");
    let d_codes_rm = device.zeros::<f8e4m3fn>(rows * cols).expect("codes_rm");
    let d_scales_rm = device.zeros::<f32>(rows * blocks).expect("scales_rm");
    let d_codes_t = device.zeros::<f8e4m3fn>(rows * cols).expect("codes_t");
    let d_scales_t = device.zeros::<f32>(blocks * rows).expect("scales_t");

    run_graph(&device, |rec| {
        proj.quantize_fp8(
            rec,
            &Fp8QuantPlan {
                kind: Fp8QuantKind::Block { block },
                rows,
                columns: cols,
            },
            d_codes_rm.operand(),
            d_scales_rm.buffer(),
            d_x.buffer(),
        )?;
        proj.quantize_fp8(
            rec,
            &Fp8QuantPlan {
                kind: Fp8QuantKind::BlockTransposed { block },
                rows,
                columns: cols,
            },
            d_codes_t.operand(),
            d_scales_t.buffer(),
            d_x.buffer(),
        )
    })
    .expect("quantize_fp8_block transposed");

    let codes_rm: Vec<u8> = device
        .read(&d_codes_rm)
        .expect("read codes_rm")
        .into_iter()
        .map(f8e4m3fn::to_bits)
        .collect();
    let codes_t: Vec<u8> = device
        .read(&d_codes_t)
        .expect("read codes_t")
        .into_iter()
        .map(f8e4m3fn::to_bits)
        .collect();
    assert_eq!(codes_rm, codes_t);
    let scales_rm = device.read(&d_scales_rm).expect("read scales_rm");
    let scales_t = device.read(&d_scales_t).expect("read scales_t");
    for r in 0..rows {
        for b in 0..blocks {
            assert_eq!(
                scales_t[b * rows + r].to_bits(),
                scales_rm[r * blocks + b].to_bits(),
                "transposed scale mismatch at ({r}, {b})"
            );
        }
    }
}

fn read_fp8_bits(device: &Device, alloc: &Allocation<f8e4m3fn>) -> Vec<u8> {
    device
        .read(alloc)
        .expect("read fp8")
        .into_iter()
        .map(f8e4m3fn::to_bits)
        .collect()
}

fn check_fp8_block_bf16_case(
    device: &Device,
    proj: &dyn Projection,
    (rows, cols, block, transposed): (usize, usize, usize, bool),
    (d_gate_bf16, d_up_bf16): (&Allocation<bf16>, &Allocation<bf16>),
    (d_gate_f32, d_up_f32): (&Allocation<f32>, &Allocation<f32>),
) {
    let blocks = cols / block;
    let kind = if transposed {
        Fp8QuantKind::BlockTransposed { block }
    } else {
        Fp8QuantKind::Block { block }
    };
    let plan = Fp8QuantPlan {
        kind,
        rows,
        columns: cols,
    };
    let plain_codes_ref = device.zeros::<f8e4m3fn>(rows * cols).expect("codes");
    let plain_scales_ref = device.zeros::<f32>(rows * blocks).expect("scales");
    let plain_codes_bf16 = device.zeros::<f8e4m3fn>(rows * cols).expect("codes");
    let plain_scales_bf16 = device.zeros::<f32>(rows * blocks).expect("scales");
    let swiglu_codes_ref = device.zeros::<f8e4m3fn>(rows * cols).expect("codes");
    let swiglu_scales_ref = device.zeros::<f32>(rows * blocks).expect("scales");
    let swiglu_codes_bf16 = device.zeros::<f8e4m3fn>(rows * cols).expect("codes");
    let swiglu_scales_bf16 = device.zeros::<f32>(rows * blocks).expect("scales");
    run_graph(device, |rec| {
        proj.quantize_fp8(
            rec,
            &plan,
            plain_codes_ref.operand(),
            plain_scales_ref.buffer(),
            d_gate_f32.buffer(),
        )?;
        proj.quantize_fp8_block_bf16(
            rec,
            &plan,
            plain_codes_bf16.operand(),
            plain_scales_bf16.buffer(),
            d_gate_bf16.operand(),
        )?;
        proj.quantize_swiglu_fp8(
            rec,
            &plan,
            swiglu_codes_ref.operand(),
            swiglu_scales_ref.buffer(),
            (d_gate_f32.buffer(), d_up_f32.buffer()),
        )?;
        proj.quantize_swiglu_fp8_bf16(
            rec,
            &plan,
            swiglu_codes_bf16.operand(),
            swiglu_scales_bf16.buffer(),
            (d_gate_bf16.operand(), d_up_bf16.operand()),
        )
    })
    .expect("bf16 block fp8 quantize");
    assert_eq!(
        read_fp8_bits(device, &plain_codes_ref),
        read_fp8_bits(device, &plain_codes_bf16)
    );
    assert_eq!(
        device.read(&plain_scales_ref).expect("r"),
        device.read(&plain_scales_bf16).expect("r")
    );
    assert_eq!(
        read_fp8_bits(device, &swiglu_codes_ref),
        read_fp8_bits(device, &swiglu_codes_bf16)
    );
    assert_eq!(
        device.read(&swiglu_scales_ref).expect("r"),
        device.read(&swiglu_scales_bf16).expect("r")
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_proj_quantize_fp8_block_bf16_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    for (rows, cols, block) in [(3, 256, 128), (5, 192, 64)] {
        let gate_bf16: Vec<bf16> = (0..rows * cols)
            .map(|i| bf16::from_f32((idx_f32(i % 29) - 14.0) * 0.25))
            .collect();
        let up_bf16: Vec<bf16> = (0..rows * cols)
            .map(|i| bf16::from_f32((idx_f32(i % 19) - 9.0) * 0.3))
            .collect();
        let gate_f32: Vec<f32> = gate_bf16.iter().map(|v| v.to_f32()).collect();
        let up_f32: Vec<f32> = up_bf16.iter().map(|v| v.to_f32()).collect();
        let d_gate_bf16 = device.upload(gate_bf16).expect("gate_bf16");
        let d_up_bf16 = device.upload(up_bf16).expect("up_bf16");
        let d_gate_f32 = device.upload(gate_f32).expect("gate_f32");
        let d_up_f32 = device.upload(up_f32).expect("up_f32");
        for transposed in [false, true] {
            check_fp8_block_bf16_case(
                &device,
                proj.as_ref(),
                (rows, cols, block, transposed),
                (&d_gate_bf16, &d_up_bf16),
                (&d_gate_f32, &d_up_f32),
            );
        }
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_fp4_quant_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let (rows, cols) = (3, 32);
    let x: Vec<f32> = (0..rows * cols)
        .map(|i| (idx_f32(i % 9) - 4.0) * 0.5)
        .collect();
    let up: Vec<f32> = (0..rows * cols)
        .map(|i| (idx_f32(i % 5) - 2.0) * 0.5)
        .collect();
    let (exp_q_codes, exp_q_scales) = scalar_quant_fp4(rows, cols, &x, 1.0);
    let sw_in: Vec<f32> = x
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| silu(g) * u)
        .collect();
    let (exp_sw_codes, exp_sw_scales) = scalar_quant_fp4(rows, cols, &sw_in, 1.0);
    let d_x = device.upload(x).expect("x");
    let d_up = device.upload(up).expect("up");
    let q_codes_dev = device.zeros::<f4e2m1fnx2>(rows * (cols / 2)).expect("qc");
    let q_scales_dev = device.zeros::<f8e4m3fn>(rows * (cols / 16)).expect("qs");
    let sw_codes_dev = device.zeros::<f4e2m1fnx2>(rows * (cols / 2)).expect("swc");
    let sw_scales_dev = device.zeros::<f8e4m3fn>(rows * (cols / 16)).expect("sws");
    run_graph(&device, |rec| {
        let qplan = Fp4QuantPlan {
            kind: Fp4QuantKind::RowGroups { rows: 16 },
            rows,
            columns: cols,
            codes_tile: [16, 16],
            scales_tile: [16, 2],
        };
        proj.quantize_fp4(
            rec,
            &qplan,
            q_codes_dev.operand(),
            q_scales_dev.operand(),
            d_x.buffer(),
            1.0,
        )?;
        proj.quantize_swiglu(
            rec,
            &qplan,
            sw_codes_dev.operand(),
            sw_scales_dev.operand(),
            (d_x.buffer(), d_up.buffer()),
            1.0,
        )
    })
    .expect("fp4 quant");
    assert_eq!(
        device
            .read(&q_codes_dev)
            .expect("qc")
            .into_iter()
            .map(f4e2m1fnx2::to_bits)
            .collect::<Vec<_>>(),
        exp_q_codes
    );
    assert_eq!(
        device
            .read(&q_scales_dev)
            .expect("qs")
            .into_iter()
            .map(f8e4m3fn::to_bits)
            .collect::<Vec<_>>(),
        exp_q_scales
    );
    assert_eq!(
        device
            .read(&sw_codes_dev)
            .expect("swc")
            .into_iter()
            .map(f4e2m1fnx2::to_bits)
            .collect::<Vec<_>>(),
        exp_sw_codes
    );
    assert_eq!(
        device
            .read(&sw_scales_dev)
            .expect("sws")
            .into_iter()
            .map(f8e4m3fn::to_bits)
            .collect::<Vec<_>>(),
        exp_sw_scales
    );
}

fn scalar_gemm_fp4(
    (rows, outputs, cols): (usize, usize, usize),
    (a_codes, a_scales): (&[u8], &[u8]),
    (w_codes, w_scales): (&[u8], &[u8]),
    alpha: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * outputs];
    for r in 0..rows {
        for o in 0..outputs {
            let mut sum = 0.0f32;
            for k in 0..cols {
                let ab = a_codes[r * (cols / 2) + k / 2];
                let av = fp4_to_f32(if k % 2 == 0 { ab & 0x0f } else { ab >> 4 })
                    * fp8_to_f32(a_scales[r * (cols / 16) + k / 16]);
                let wb = w_codes[o * (cols / 2) + k / 2];
                let wv = fp4_to_f32(if k % 2 == 0 { wb & 0x0f } else { wb >> 4 })
                    * fp8_to_f32(w_scales[o * (cols / 16) + k / 16]);
                sum = av.mul_add(wv, sum);
            }
            out[r * outputs + o] = sum * alpha;
        }
    }
    out
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_fp4_gemm_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let (rows, outputs, cols) = (3, 16, 32);
    let x: Vec<f32> = (0..rows * cols)
        .map(|i| (idx_f32(i % 9) - 4.0) * 0.5)
        .collect();
    let w_src: Vec<f32> = (0..outputs * cols)
        .map(|i| (idx_f32(i % 7) - 3.0) * 0.5)
        .collect();
    let (w_c, w_s) = scalar_quant_fp4(outputs, cols, &w_src, 1.0);
    let (exp_q_codes, exp_q_scales) = scalar_quant_fp4(rows, cols, &x, 1.0);
    let d_x = device.upload(x).expect("x");
    let up_fp4 = |v: &[u8]| device.upload(v.iter().map(|&b| f4e2m1fnx2::from_bits(b)).collect());
    let up_fp8 = |v: &[u8]| device.upload(v.iter().map(|&b| f8e4m3fn::from_bits(b)).collect());
    let q_codes_dev = up_fp4(&exp_q_codes).expect("qc");
    let q_scales_dev = up_fp8(&exp_q_scales).expect("qs");
    let w_codes_dev = up_fp4(&w_c).expect("wc");
    let d_ws = up_fp8(&w_s).expect("ws");
    let d_fp4_out = device.zeros::<f32>(rows * outputs).expect("fp4_out");
    let d_w4a32_out = device.zeros::<f32>(rows * outputs).expect("w4a32_out");
    let d_partial = device.zeros::<f32>(rows * outputs).expect("partial");
    let d_sg_c = device
        .zeros::<f4e2m1fnx2>(rows * (outputs / 2))
        .expect("sg_c");
    let d_sg_s = device
        .zeros::<f8e4m3fn>(rows * (outputs / 16))
        .expect("sg_s");
    run_graph(&device, |rec| {
        let gplan = GemmPlan {
            main_loop: GemmLoop::Plain,
            rows,
            outputs,
            columns: cols,
            tile: [16, 16],
        };
        let w_ref = WeightRef::Fp4 {
            weight: w_codes_dev.operand(),
            scales: d_ws.operand(),
            inverse_global: 1.0,
        };
        proj.gemm_fp4(
            rec,
            &gplan,
            d_fp4_out.buffer(),
            (q_codes_dev.operand(), q_scales_dev.operand()),
            w_ref,
            0.5,
        )?;
        proj.prompt_fp4_split(
            rec,
            &SplitGemmPlan {
                prompt: PromptPlan {
                    rows,
                    outputs,
                    columns: cols,
                    tile: [16, 16],
                },
                k_tiles: 1,
                splits: 1,
            },
            d_w4a32_out.buffer(),
            d_partial.buffer(),
            d_x.buffer(),
            WeightRef::Fp4 {
                weight: w_codes_dev.operand(),
                scales: d_ws.operand(),
                inverse_global: 0.5,
            },
        )?;
        proj.gemm_swiglu(
            rec,
            &gplan,
            (d_sg_c.operand(), d_sg_s.operand()),
            (q_codes_dev.operand(), q_scales_dev.operand()),
            (w_ref, w_ref),
            (0.5, 0.25, 1.0),
        )
    })
    .expect("fp4 gemm");
    let exp_gemm_fp4 = scalar_gemm_fp4(
        (rows, outputs, cols),
        (&exp_q_codes, &exp_q_scales),
        (&w_c, &w_s),
        0.5,
    );
    assert_close(
        &device.read(&d_fp4_out).expect("f4"),
        &exp_gemm_fp4,
        TOL_F32,
        "gemm_fp4",
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn gemm_fp4_vectorized_gemv_matches_scalar_reference() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let alpha = 0.25f32;
    for &(rows, outputs, cols) in &[
        (1usize, 67usize, 32usize),
        (2, 128, 128),
        (3, 67, 512),
        (4, 128, 128),
        (5, 67, 128),
        (8, 128, 512),
    ] {
        let a_src: Vec<f32> = (0..rows * cols)
            .map(|i| (idx_f32((i * 11 + 3) % 13) - 6.0) * 0.25)
            .collect();
        let w_src: Vec<f32> = (0..outputs * cols)
            .map(|i| (idx_f32((i * 7 + 5) % 11) - 5.0) * 0.25)
            .collect();
        let (a_c, a_s) = scalar_quant_fp4(rows, cols, &a_src, 1.0);
        let (w_c, w_s) = scalar_quant_fp4(outputs, cols, &w_src, 1.0);
        let up_fp4 =
            |v: &[u8]| device.upload(v.iter().map(|&b| f4e2m1fnx2::from_bits(b)).collect());
        let up_fp8 = |v: &[u8]| device.upload(v.iter().map(|&b| f8e4m3fn::from_bits(b)).collect());
        let act_codes = up_fp4(&a_c).expect("ac");
        let act_scales = up_fp8(&a_s).expect("as");
        let weight_codes = up_fp4(&w_c).expect("wc");
        let weight_scales = up_fp8(&w_s).expect("ws");
        let d_out = device.zeros::<f32>(rows * outputs).expect("out");
        run_graph(&device, |rec| {
            let plan = GemmPlan {
                main_loop: GemmLoop::Plain,
                rows,
                outputs,
                columns: cols,
                tile: [16, 16],
            };
            let w_ref = WeightRef::Fp4 {
                weight: weight_codes.operand(),
                scales: weight_scales.operand(),
                inverse_global: 1.0,
            };
            proj.gemm_fp4(
                rec,
                &plan,
                d_out.buffer(),
                (act_codes.operand(), act_scales.operand()),
                w_ref,
                alpha,
            )
        })
        .expect("gemv fp4");
        let got = device.read(&d_out).expect("read");
        let want = scalar_gemm_fp4((rows, outputs, cols), (&a_c, &a_s), (&w_c, &w_s), alpha);
        let label = format!("gemv_fp4 m={rows} n={outputs} k={cols}");
        assert_close(&got, &want, TOL_F32, &label);
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn gemm_fp4_mma_native_tiles_match_scalar_reference() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let alpha = 0.25f32;
    for &(rows, outputs, cols) in &[
        (9usize, 64usize, 128usize),
        (16, 131, 256),
        (19, 64, 512),
        (32, 131, 256),
        (64, 256, 256),
        (128, 131, 512),
        (131, 256, 128),
    ] {
        let a_src: Vec<f32> = (0..rows * cols)
            .map(|i| (idx_f32((i * 13 + 1) % 15) - 7.0) * 0.2)
            .collect();
        let w_src: Vec<f32> = (0..outputs * cols)
            .map(|i| (idx_f32((i * 5 + 9) % 13) - 6.0) * 0.2)
            .collect();
        let (a_c, a_s) = scalar_quant_fp4(rows, cols, &a_src, 1.0);
        let (w_c, w_s) = scalar_quant_fp4(outputs, cols, &w_src, 1.0);
        let up_fp4 =
            |v: &[u8]| device.upload(v.iter().map(|&b| f4e2m1fnx2::from_bits(b)).collect());
        let up_fp8 = |v: &[u8]| device.upload(v.iter().map(|&b| f8e4m3fn::from_bits(b)).collect());
        let act_codes = up_fp4(&a_c).expect("ac");
        let act_scales = up_fp8(&a_s).expect("as");
        let weight_codes = up_fp4(&w_c).expect("wc");
        let weight_scales = up_fp8(&w_s).expect("ws");
        let d_out = device.zeros::<f32>(rows * outputs).expect("out");
        run_graph(&device, |rec| {
            let plan = GemmPlan {
                main_loop: GemmLoop::Plain,
                rows,
                outputs,
                columns: cols,
                tile: [128, 64],
            };
            let w_ref = WeightRef::Fp4 {
                weight: weight_codes.operand(),
                scales: weight_scales.operand(),
                inverse_global: 1.0,
            };
            proj.gemm_fp4_mma(
                rec,
                &plan,
                d_out.buffer(),
                (act_codes.operand(), act_scales.operand()),
                w_ref,
                alpha,
            )
        })
        .expect("mma fp4");
        let got = device.read(&d_out).expect("read");
        let want = scalar_gemm_fp4((rows, outputs, cols), (&a_c, &a_s), (&w_c, &w_s), alpha);
        let label = format!("mma_fp4 m={rows} n={outputs} k={cols}");
        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let tol = 1e-3f32.max(1e-3 * w.abs());
            let diff = (g - w).abs();
            assert!(
                g.is_finite() && diff <= tol,
                "{label} mismatch at {idx}: got {g}, expected {w} (diff {diff} > {tol})"
            );
        }
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn nvfp4_w4a32_m1_vectorized_matches_scalar_reference() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let (rows, outputs, cols) = (1usize, 67usize, 128usize);
    let inverse_global = 0.5f32;
    let x: Vec<f32> = (0..cols)
        .map(|i| (idx_f32((i * 17 + 2) % 19) - 9.0) * 0.25)
        .collect();
    let w_src: Vec<f32> = (0..outputs * cols)
        .map(|i| (idx_f32((i * 7 + 3) % 13) - 6.0) * 0.25)
        .collect();
    let (w_c, w_s) = scalar_quant_fp4(outputs, cols, &w_src, 1.0);
    let d_x = device.upload(x.clone()).expect("x");
    let weight_codes = device
        .upload(w_c.iter().map(|&b| f4e2m1fnx2::from_bits(b)).collect())
        .expect("wc");
    let weight_scales = device
        .upload(w_s.iter().map(|&b| f8e4m3fn::from_bits(b)).collect())
        .expect("ws");
    let d_out = device.zeros::<f32>(outputs).expect("out");
    let d_partial = device.zeros::<f32>(outputs).expect("partial");
    run_graph(&device, |rec| {
        proj.prompt_fp4_split(
            rec,
            &SplitGemmPlan {
                prompt: PromptPlan {
                    rows,
                    outputs,
                    columns: cols,
                    tile: [16, 16],
                },
                k_tiles: 1,
                splits: 1,
            },
            d_out.buffer(),
            d_partial.buffer(),
            d_x.buffer(),
            WeightRef::Fp4 {
                weight: weight_codes.operand(),
                scales: weight_scales.operand(),
                inverse_global,
            },
        )
    })
    .expect("w4a32 m1");
    let got = device.read(&d_out).expect("read");
    let mut want = vec![0.0f32; outputs];
    for (o, slot) in want.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for (k, &xv) in x.iter().enumerate() {
            let wb = w_c[o * (cols / 2) + k / 2];
            let nibble = if k % 2 == 0 { wb & 0x0f } else { wb >> 4 };
            let wv = fp4_to_f32(nibble) * fp8_to_f32(w_s[o * (cols / 16) + k / 16]);
            sum = wv.mul_add(xv, sum);
        }
        *slot = sum * inverse_global;
    }
    assert_close(&got, &want, TOL_F32, "nvfp4_w4a32_m1");
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn gemm_fp4_mma_active_rows_skips_inactive_tiles() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let (rows, outputs, cols) = (64usize, 128usize, 256usize);
    let alpha = 0.25f32;
    let a_src: Vec<f32> = (0..rows * cols)
        .map(|i| (idx_f32((i * 13 + 1) % 15) - 7.0) * 0.2)
        .collect();
    let w_src: Vec<f32> = (0..outputs * cols)
        .map(|i| (idx_f32((i * 5 + 9) % 13) - 6.0) * 0.2)
        .collect();
    let (a_c, a_s) = scalar_quant_fp4(rows, cols, &a_src, 1.0);
    let (w_c, w_s) = scalar_quant_fp4(outputs, cols, &w_src, 1.0);
    let up_fp4 = |v: &[u8]| device.upload(v.iter().map(|&b| f4e2m1fnx2::from_bits(b)).collect());
    let up_fp8 = |v: &[u8]| device.upload(v.iter().map(|&b| f8e4m3fn::from_bits(b)).collect());
    let act_codes = up_fp4(&a_c).expect("act_codes");
    let act_scales = up_fp8(&a_s).expect("act_scales");
    let weight_codes = up_fp4(&w_c).expect("weight_codes");
    let weight_scales = up_fp8(&w_s).expect("weight_scales");
    let active_meta = device.upload(vec![0i32, 32i32]).expect("active_meta");
    let out_buf = device.zeros::<f32>(rows * outputs).expect("out");
    run_graph(&device, |rec| {
        let plan = GemmPlan {
            main_loop: GemmLoop::Plain,
            rows,
            outputs,
            columns: cols,
            tile: [32, 64],
        };
        let w_ref = WeightRef::Fp4 {
            weight: weight_codes.operand(),
            scales: weight_scales.operand(),
            inverse_global: 1.0,
        };
        proj.gemm_fp4_mma_active(
            rec,
            &plan,
            out_buf.buffer(),
            (act_codes.operand(), act_scales.operand()),
            w_ref,
            (alpha, Some(active_meta.buffer())),
        )
    })
    .expect("mma fp4 active_rows");
    let got = device.read(&out_buf).expect("read");
    let want = scalar_gemm_fp4((rows, outputs, cols), (&a_c, &a_s), (&w_c, &w_s), alpha);
    for row in 0..rows {
        for col in 0..outputs {
            let idx = row * outputs + col;
            let g = got[idx];
            if row < 32 {
                let w = want[idx];
                let tol = 1e-3f32.max(1e-3 * w.abs());
                let diff = (g - w).abs();
                assert!(
                    g.is_finite() && diff <= tol,
                    "active mismatch at ({row},{col}): got {g}, want {w} (diff {diff})"
                );
            } else {
                assert!(
                    g == 0.0,
                    "inactive row ({row},{col}) was written with {g} instead of staying 0.0"
                );
            }
        }
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn gemm_fp4_mma_fused2_matches_scalar_reference() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let up_fp4 = |v: &[u8]| device.upload(v.iter().map(|&b| f4e2m1fnx2::from_bits(b)).collect());
    let up_fp8 = |v: &[u8]| device.upload(v.iter().map(|&b| f8e4m3fn::from_bits(b)).collect());
    let (rows, cols, n0, n1) = (64usize, 256usize, 64usize, 128usize);
    let (alpha0, alpha1) = (0.25f32, 0.5f32);
    let a_src: Vec<f32> = (0..rows * cols)
        .map(|i| (idx_f32((i * 11 + 3) % 15) - 7.0) * 0.2)
        .collect();
    let w0_src: Vec<f32> = (0..n0 * cols)
        .map(|i| (idx_f32((i * 7 + 1) % 13) - 6.0) * 0.2)
        .collect();
    let w1_src: Vec<f32> = (0..n1 * cols)
        .map(|i| (idx_f32((i * 5 + 9) % 11) - 5.0) * 0.2)
        .collect();
    let (a_c, a_s) = scalar_quant_fp4(rows, cols, &a_src, 1.0);
    let (w0_c, w0_s) = scalar_quant_fp4(n0, cols, &w0_src, 1.0);
    let (w1_c, w1_s) = scalar_quant_fp4(n1, cols, &w1_src, 1.0);
    let act_codes = up_fp4(&a_c).expect("act_codes");
    let act_scales = up_fp8(&a_s).expect("act_scales");
    let w0_codes = up_fp4(&w0_c).expect("w0_codes");
    let w0_scales = up_fp8(&w0_s).expect("w0_scales");
    let w1_codes = up_fp4(&w1_c).expect("w1_codes");
    let w1_scales = up_fp8(&w1_s).expect("w1_scales");
    let active_meta = device.upload(vec![0i32, 32i32]).expect("active_meta");
    let out0 = device.zeros::<f32>(rows * n0).expect("out0");
    let out1 = device.zeros::<f32>(rows * n1).expect("out1");
    let res = run_graph(&device, |rec| {
        let plan = GemmPlan {
            main_loop: GemmLoop::Plain,
            rows,
            outputs: n0 + n1,
            columns: cols,
            tile: [32, 64],
        };
        let ref0 = WeightRef::Fp4 {
            weight: w0_codes.operand(),
            scales: w0_scales.operand(),
            inverse_global: 1.0,
        };
        let ref1 = WeightRef::Fp4 {
            weight: w1_codes.operand(),
            scales: w1_scales.operand(),
            inverse_global: 1.0,
        };
        proj.gemm_fp4_mma_fused2(
            rec,
            &plan,
            [out0.buffer(), out1.buffer()],
            (act_codes.operand(), act_scales.operand()),
            [ref0, ref1],
            [alpha0, alpha1],
            Some(active_meta.buffer()),
        )
    });
    if matches!(res, Err(ref e) if e.code == infer_core::ErrorCode::Unsupported) {
        return;
    }
    res.expect("fused2");
    let got0 = device.read(&out0).expect("read0");
    let got1 = device.read(&out1).expect("read1");
    let want0 = scalar_gemm_fp4((rows, n0, cols), (&a_c, &a_s), (&w0_c, &w0_s), alpha0);
    let want1 = scalar_gemm_fp4((rows, n1, cols), (&a_c, &a_s), (&w1_c, &w1_s), alpha1);
    for (label, got, want, cols_out) in [
        ("fused2_o0", &got0, &want0, n0),
        ("fused2_o1", &got1, &want1, n1),
    ] {
        for row in 0..rows {
            for col in 0..cols_out {
                let idx = row * cols_out + col;
                let g = got[idx];
                if row < 32 {
                    let w = want[idx];
                    let tol = 1e-3f32.max(1e-3 * w.abs());
                    assert!(
                        g.is_finite() && (g - w).abs() <= tol,
                        "{label} ({row},{col}): {g} vs {w}"
                    );
                } else {
                    assert!(g == 0.0, "{label} inactive ({row},{col}): {g}");
                }
            }
        }
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn gemm_fp4_mma_fused3_matches_scalar_reference() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let up_fp4 = |v: &[u8]| device.upload(v.iter().map(|&b| f4e2m1fnx2::from_bits(b)).collect());
    let up_fp8 = |v: &[u8]| device.upload(v.iter().map(|&b| f8e4m3fn::from_bits(b)).collect());
    let (rows, cols, n0, n1, n2) = (128usize, 256usize, 128usize, 128usize, 256usize);
    let (alpha0, alpha1, alpha2) = (0.25f32, 0.5f32, 0.125f32);
    let a_src: Vec<f32> = (0..rows * cols)
        .map(|i| (idx_f32((i * 13 + 5) % 15) - 7.0) * 0.2)
        .collect();
    let w0_src: Vec<f32> = (0..n0 * cols)
        .map(|i| (idx_f32((i * 3 + 1) % 13) - 6.0) * 0.2)
        .collect();
    let w1_src: Vec<f32> = (0..n1 * cols)
        .map(|i| (idx_f32((i * 7 + 4) % 11) - 5.0) * 0.2)
        .collect();
    let w2_src: Vec<f32> = (0..n2 * cols)
        .map(|i| (idx_f32((i * 11 + 2) % 9) - 4.0) * 0.2)
        .collect();
    let (a_c, a_s) = scalar_quant_fp4(rows, cols, &a_src, 1.0);
    let (w0_c, w0_s) = scalar_quant_fp4(n0, cols, &w0_src, 1.0);
    let (w1_c, w1_s) = scalar_quant_fp4(n1, cols, &w1_src, 1.0);
    let (w2_c, w2_s) = scalar_quant_fp4(n2, cols, &w2_src, 1.0);
    let act_codes = up_fp4(&a_c).expect("act_codes");
    let act_scales = up_fp8(&a_s).expect("act_scales");
    let w0_codes = up_fp4(&w0_c).expect("w0_codes");
    let w0_scales = up_fp8(&w0_s).expect("w0_scales");
    let w1_codes = up_fp4(&w1_c).expect("w1_codes");
    let w1_scales = up_fp8(&w1_s).expect("w1_scales");
    let w2_codes = up_fp4(&w2_c).expect("w2_codes");
    let w2_scales = up_fp8(&w2_s).expect("w2_scales");
    let out0 = device.zeros::<f32>(rows * n0).expect("out0");
    let out1 = device.zeros::<f32>(rows * n1).expect("out1");
    let out2 = device.zeros::<f32>(rows * n2).expect("out2");
    let res = run_graph(&device, |rec| {
        let plan = GemmPlan {
            main_loop: GemmLoop::Plain,
            rows,
            outputs: n0 + n1 + n2,
            columns: cols,
            tile: [64, 128],
        };
        let ref0 = WeightRef::Fp4 {
            weight: w0_codes.operand(),
            scales: w0_scales.operand(),
            inverse_global: 1.0,
        };
        let ref1 = WeightRef::Fp4 {
            weight: w1_codes.operand(),
            scales: w1_scales.operand(),
            inverse_global: 1.0,
        };
        let ref2 = WeightRef::Fp4 {
            weight: w2_codes.operand(),
            scales: w2_scales.operand(),
            inverse_global: 1.0,
        };
        proj.gemm_fp4_mma_fused3(
            rec,
            &plan,
            [out0.buffer(), out1.buffer(), out2.buffer()],
            (act_codes.operand(), act_scales.operand()),
            [ref0, ref1, ref2],
            [alpha0, alpha1, alpha2],
            None,
        )
    });
    if matches!(res, Err(ref e) if e.code == infer_core::ErrorCode::Unsupported) {
        return;
    }
    res.expect("fused3");
    let got0 = device.read(&out0).expect("read0");
    let got1 = device.read(&out1).expect("read1");
    let got2 = device.read(&out2).expect("read2");
    let want0 = scalar_gemm_fp4((rows, n0, cols), (&a_c, &a_s), (&w0_c, &w0_s), alpha0);
    let want1 = scalar_gemm_fp4((rows, n1, cols), (&a_c, &a_s), (&w1_c, &w1_s), alpha1);
    let want2 = scalar_gemm_fp4((rows, n2, cols), (&a_c, &a_s), (&w2_c, &w2_s), alpha2);
    for (label, got, want) in [
        ("fused3_o0", &got0, &want0),
        ("fused3_o1", &got1, &want1),
        ("fused3_o2", &got2, &want2),
    ] {
        for (idx, (&g, &w)) in got.iter().zip(want).enumerate() {
            let tol = 1e-3f32.max(1e-3 * w.abs());
            assert!(
                g.is_finite() && (g - w).abs() <= tol,
                "{label}[{idx}]: {g} vs {w}"
            );
        }
    }
}

fn check_swiglu_bytes(
    device: &Device,
    got: (&Allocation<f4e2m1fnx2>, &Allocation<f8e4m3fn>),
    want: (&Allocation<f4e2m1fnx2>, &Allocation<f8e4m3fn>),
    (rows, outputs, active_limit): (usize, usize, Option<i32>),
) {
    let got_c: Vec<u8> = device
        .read(got.0)
        .expect("got_c")
        .into_iter()
        .map(f4e2m1fnx2::to_bits)
        .collect();
    let got_s: Vec<u8> = device
        .read(got.1)
        .expect("got_s")
        .into_iter()
        .map(|v| v.0)
        .collect();
    let want_c: Vec<u8> = device
        .read(want.0)
        .expect("want_c")
        .into_iter()
        .map(f4e2m1fnx2::to_bits)
        .collect();
    let want_s: Vec<u8> = device
        .read(want.1)
        .expect("want_s")
        .into_iter()
        .map(|v| v.0)
        .collect();
    let checked_rows =
        active_limit.map_or(rows, |lim| usize::try_from(lim).unwrap_or(rows).min(rows));
    let code_row = outputs / 2;
    let scale_row = outputs / 16;
    assert_eq!(
        &got_c[..checked_rows * code_row],
        &want_c[..checked_rows * code_row],
        "codes mismatch rows={rows} outputs={outputs}"
    );
    assert_eq!(
        &got_s[..checked_rows * scale_row],
        &want_s[..checked_rows * scale_row],
        "scales mismatch rows={rows} outputs={outputs}"
    );
    if checked_rows < rows {
        assert!(
            got_c[checked_rows * code_row..].iter().all(|&b| b == 0),
            "inactive codes dirty"
        );
        assert!(
            got_s[checked_rows * scale_row..].iter().all(|&b| b == 0),
            "inactive scales dirty"
        );
    }
}

fn upload_fp4_matrix(
    device: &Device,
    rows: usize,
    cols: usize,
    (mul, add, modulus): (usize, usize, usize),
) -> (Allocation<f4e2m1fnx2>, Allocation<f8e4m3fn>) {
    let src: Vec<f32> = (0..rows * cols)
        .map(|i| (idx_f32((i * mul + add) % modulus) - 6.0) * 0.2)
        .collect();
    let (codes, scales) = scalar_quant_fp4(rows, cols, &src, 1.0);
    let dev_c = device
        .upload(codes.into_iter().map(f4e2m1fnx2::from_bits).collect())
        .expect("codes");
    let dev_s = device
        .upload(scales.into_iter().map(f8e4m3fn::from_bits).collect())
        .expect("scales");
    (dev_c, dev_s)
}

fn verify_fp4_swiglu_case(
    device: &Device,
    proj: &dyn Projection,
    (rows, outputs, cols): (usize, usize, usize),
    (gate_alpha, up_alpha, down_global): (f32, f32, f32),
    active_limit: Option<i32>,
) {
    let (act_c, act_s) = upload_fp4_matrix(device, rows, cols, (11, 3, 15));
    let (gate_c, gate_s) = upload_fp4_matrix(device, outputs, cols, (7, 1, 13));
    let (w_up_codes, w_up_scales) = upload_fp4_matrix(device, outputs, cols, (5, 9, 11));
    let out_c = device
        .zeros::<f4e2m1fnx2>(rows * (outputs / 2))
        .expect("out_c");
    let out_s = device
        .zeros::<f8e4m3fn>(rows * (outputs / 16))
        .expect("out_s");
    let ref_c = device
        .zeros::<f4e2m1fnx2>(rows * (outputs / 2))
        .expect("ref_c");
    let ref_s = device
        .zeros::<f8e4m3fn>(rows * (outputs / 16))
        .expect("ref_s");
    let active_meta = active_limit.map(|lim| device.upload(vec![0i32, lim]).expect("active_meta"));
    let ref_g = device.zeros::<f32>(rows * outputs).expect("ref_g");
    let ref_u = device.zeros::<f32>(rows * outputs).expect("ref_u");
    let plan = GemmPlan {
        main_loop: GemmLoop::Plain,
        rows,
        outputs,
        columns: cols,
        tile: [32, 64],
    };
    let g_ref = WeightRef::Fp4 {
        weight: gate_c.operand(),
        scales: gate_s.operand(),
        inverse_global: 1.0,
    };
    let u_ref = WeightRef::Fp4 {
        weight: w_up_codes.operand(),
        scales: w_up_scales.operand(),
        inverse_global: 1.0,
    };
    let res = run_graph(device, |rec| {
        proj.gemm_fp4_mma_swiglu(
            rec,
            &plan,
            (out_c.operand(), out_s.operand()),
            (act_c.operand(), act_s.operand()),
            (g_ref, u_ref),
            (gate_alpha, up_alpha, down_global),
            active_meta.as_ref().map(Allocation::buffer),
        )
    });
    if matches!(res, Err(ref e) if e.code == infer_core::ErrorCode::Unsupported) {
        return;
    }
    res.expect("gemm_fp4_mma_swiglu");
    run_graph(device, |rec| {
        proj.gemm_fp4_mma_active(
            rec,
            &plan,
            ref_g.buffer(),
            (act_c.operand(), act_s.operand()),
            g_ref,
            (gate_alpha, None),
        )?;
        proj.gemm_fp4_mma_active(
            rec,
            &plan,
            ref_u.buffer(),
            (act_c.operand(), act_s.operand()),
            u_ref,
            (up_alpha, None),
        )?;
        proj.quantize_swiglu(
            rec,
            &Fp4QuantPlan {
                kind: Fp4QuantKind::RowGroups { rows: 16 },
                rows,
                columns: outputs,
                codes_tile: [16, 16],
                scales_tile: [16, 2],
            },
            ref_c.operand(),
            ref_s.operand(),
            (ref_g.buffer(), ref_u.buffer()),
            down_global,
        )
    })
    .expect("reference swiglu");
    check_swiglu_bytes(
        device,
        (&out_c, &out_s),
        (&ref_c, &ref_s),
        (rows, outputs, active_limit),
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn gemm_fp4_mma_swiglu_matches_scalar_reference() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    for (rows, outputs, cols, active) in [
        (16usize, 128usize, 256usize, None),
        (32, 128, 256, None),
        (64, 128, 256, None),
        (96, 128, 256, None),
        (128, 128, 256, Some(64)),
    ] {
        verify_fp4_swiglu_case(
            &device,
            proj.as_ref(),
            (rows, outputs, cols),
            (0.25, 0.5, 1.5),
            active,
        );
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_grouped_int_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let gi_out = 16;
    let gi_cols = 256;
    for (format, gi_rows) in [
        (GroupedIntFormat::Q4_0, 1usize),
        (GroupedIntFormat::Q4K, 3),
        (GroupedIntFormat::Q5_0, 3),
        (GroupedIntFormat::Q6K, 3),
        (GroupedIntFormat::Q8_0, 10),
    ] {
        let layout = GroupedIntLayout::new(format, gi_out, gi_cols).expect("gi_layout");
        let modulus = 1usize << format.code_bits();
        let raw_codes: Vec<u8> = (0..gi_out * gi_cols)
            .map(|i| u8::try_from((i * 7 + 3) % modulus).expect("code"))
            .collect();
        let factors = vec![0.125f32; layout.terms];
        let biases = format.has_biases().then(|| vec![0.25f32; layout.terms]);
        let packed = pack_grouped_int_weights(format, gi_out, gi_cols, &raw_codes);
        let d_codes = device.upload(packed).expect("gi_codes");
        let d_factors = device.upload(factors).expect("gi_factors");
        let d_biases = biases
            .as_ref()
            .map(|b| device.upload(b.clone()).expect("gi_biases"));
        let gi_x: Vec<f32> = (0..gi_rows * gi_cols)
            .map(|i| (idx_f32(i % 7) - 3.0) * 0.5)
            .collect();
        let d_gi_x = device.upload(gi_x.clone()).expect("gi_x");
        let d_gi_out = device.zeros::<f32>(gi_rows * gi_out).expect("gi_out");
        run_graph(&device, |rec| {
            let weight = GroupedIntWeight {
                format,
                codes: d_codes.buffer(),
                factors: d_factors.buffer(),
                biases: d_biases.as_ref().map(Allocation::buffer),
            };
            if gi_rows == 1 {
                proj.grouped_int(
                    rec,
                    &GroupedIntPlan {
                        tile_rows: GROUPED_INT_TILE_ROWS,
                        columns: gi_cols,
                    },
                    d_gi_out.buffer(),
                    d_gi_x.buffer(),
                    weight,
                )
            } else {
                proj.rows(
                    rec,
                    &RowsPlan {
                        kernel: RowsKernel::GroupedInt,
                        rows: gi_rows,
                        outputs: gi_out,
                        columns: gi_cols,
                    },
                    d_gi_out.buffer(),
                    d_gi_x.buffer(),
                    WeightRef::GroupedInt(weight),
                )
            }
        })
        .expect("grouped_int");

        let zero = match format.offset() {
            CodeOffset::Zero(z) => i32::from(z),
            CodeOffset::Bias => 0,
        };
        let mut exp_gi = vec![0.0f32; gi_rows * gi_out];
        for r in 0..gi_rows {
            for o in 0..gi_out {
                let mut sum = 0.0f32;
                for c in 0..gi_cols {
                    let code = raw_codes[o * gi_cols + c];
                    let wv = if format.has_biases() {
                        0.125f32.mul_add(f32::from(code), -0.25)
                    } else {
                        0.125 * signed_f32(i32::from(code) - zero)
                    };
                    sum = gi_x[r * gi_cols + c].mul_add(wv, sum);
                }
                exp_gi[r * gi_out + o] = sum;
            }
        }
        let tol = if (2..=8).contains(&gi_rows) {
            TOL_DOT_INT8
        } else {
            TOL_F32
        };
        assert_close(
            &device.read(&d_gi_out).expect("gi_out"),
            &exp_gi,
            tol,
            &format!("grouped_int_{}", format.label()),
        );
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_matvec_ops_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let (rows, cols) = (5, 32);
    let x: Vec<f32> = (0..cols).map(|i| idx_f32(i).mul_add(0.1, -1.0)).collect();
    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (idx_f32(i % 11) - 5.0) * 0.2)
        .collect();
    let d_x = device.upload(x.clone()).expect("x");
    let d_wf32 = device.upload(w_f32.clone()).expect("wf32");
    let d_wbf16 = device
        .upload(w_f32.iter().map(|&v| bf16::from_f32(v)).collect())
        .expect("wbf16");
    let w_half_dev = device
        .upload(w_f32.iter().map(|&v| f16::from_f32(v)).collect())
        .expect("wf16");
    let geom = MatvecGeometry {
        rows,
        columns: cols,
        tile_rows: 16,
        tile_columns: 16,
    };
    let exp_f32: Vec<f32> = (0..rows)
        .map(|r| (0..cols).fold(0.0f32, |acc, c| x[c].mul_add(w_f32[r * cols + c], acc)))
        .collect();
    assert_close(
        &device
            .read(&dense_matvec(&device, d_x.buffer(), d_wf32.buffer(), geom).expect("f32"))
            .expect("rf32"),
        &exp_f32,
        TOL_F32,
        "dense_matvec_f32",
    );
    assert_close(
        &device
            .read(&dense_matvec(&device, d_x.buffer(), d_wbf16.buffer(), geom).expect("bf16"))
            .expect("rbf16"),
        &exp_f32,
        TOL_BF16,
        "dense_matvec_bf16",
    );
    assert_close(
        &device
            .read(&dense_matvec(&device, d_x.buffer(), w_half_dev.buffer(), geom).expect("f16"))
            .expect("rf16"),
        &exp_f32,
        TOL_BF16,
        "dense_matvec_f16",
    );
    let fp8_mat_dev = device
        .upload(
            w_f32
                .iter()
                .map(|&v| f8e4m3fn::from_bits(f32_to_fp8(v)))
                .collect(),
        )
        .expect("w_fp8");
    let s_fp8 = device.upload(vec![0.5f32; rows]).expect("s_fp8");
    let got_fp8_mv = device
        .read(
            &fp8_matvec(
                &device,
                d_x.buffer(),
                (fp8_mat_dev.buffer(), s_fp8.buffer()),
                geom,
            )
            .expect("m"),
        )
        .expect("rfp8");
    assert_close(
        &got_fp8_mv,
        &exp_f32.iter().map(|v| v * 0.5).collect::<Vec<_>>(),
        TOL_FP8,
        "fp8_matvec",
    );
    let (fc, fs) = scalar_quant_fp4(rows, cols, &w_f32, 1.0);
    let fp4_codes_dev = device
        .upload(fc.into_iter().map(f4e2m1fnx2::from_bits).collect())
        .expect("fc");
    let fp4_scales_dev = device
        .upload(fs.into_iter().map(f8e4m3fn::from_bits).collect())
        .expect("fs");
    let got_fp4_mv = device
        .read(
            &nvfp4_matvec(
                &device,
                d_x.buffer(),
                (fp4_codes_dev.buffer(), fp4_scales_dev.buffer()),
                (1.0, 16),
                geom,
            )
            .expect("fp4_mv"),
        )
        .expect("rfp4");
    assert!(got_fp4_mv.iter().all(|v| v.is_finite()));
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_probe_and_metadata_ops_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let (rows, cols) = (5, 32);
    let p_in = device.zeros::<f32>(rows * cols).expect("p_in");
    let p_c = device.zeros::<f4e2m1fnx2>(rows * (cols / 2)).expect("p_c");
    let p_s = device.zeros::<f8e4m3fn>(rows * (cols / 16)).expect("p_s");
    initialize_fp4_probe(
        &device,
        p_in.buffer(),
        (p_c.buffer(), p_s.buffer()),
        1.0,
        ProbeGeometry {
            rows,
            columns: cols,
            code_tile: 16,
            scale_tile: 2,
        },
    )
    .expect("probe");
    for (idx, &val) in device.read(&p_in).expect("p_in").iter().enumerate() {
        let want = (idx_f32((idx * 17) % 131) - 65.0) / 37.0;
        assert!((val - want).abs() <= TOL_F32, "probe mismatch at {idx}");
    }
    let d_m4 = device.zeros::<i32>(4).expect("m4");
    let d_m8 = device.zeros::<i32>(8).expect("m8");
    load_rotary(&device, d_m8.buffer()).expect("load_rotary");
    let noop_graph = device.capture(|_| Ok(())).expect("noop");
    update_metadata(&noop_graph, d_m4.buffer(), [7, 11, 13, 1]).expect("update_meta");
    update_rotary(&noop_graph, d_m8.buffer(), [9, 21, 33, 0], [5, 19, 23]).expect("update_rot");
    device.synchronize().expect("sync");
    assert_eq!(device.read(&d_m4).expect("m4"), vec![7, 11, 13, 1]);
    assert_eq!(
        device.read(&d_m8).expect("m8"),
        vec![9, 21, 33, 0, 9, 19, 23, 9]
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_identity_and_jit_parity() {
    let (device, arch) = Device::open(0).expect("CUDA device");
    // Every identity names the build's kernel binaries, so a record measured against other
    // fatbins never matches.
    // Every identity names the kernel binaries it measured, as a 128-bit digest.
    let digest = |id: &str| {
        id.strip_prefix("fatbin:")
            .and_then(|rest| rest.split(':').next())
            .is_some_and(|hex| hex.len() == 32 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()))
    };
    let check = |ids: Vec<String>| {
        assert!(!ids.is_empty() && ids.iter().all(|id| digest(id)));
    };
    check(recurrent_wy(&device, [2, 4, 16, 8], 2, &[1, 2]).expect("rw"));
    check(fp8_candidates(&device, [1, 16, 32], &[16], &[16], 16).expect("f8"));
    let fp4 = Fp4Search {
        group: 16,
        codes_tile: [16, 16],
        scales_tile: [16, 2],
        tile_m: &[16],
        tile_n: &[16],
    };
    check(fp4_candidates(&device, [1, 16, 32], fp4).expect("f4"));
    check(dense_prompt_candidates(&device, [1, 16, 32], &[[16, 16]]).expect("dp"));
    let dense_s = DenseSearch {
        tile_rows: 16,
        tile_columns: 16,
        shared_rows: 4,
        native_tile: [16, 16],
        wide_rows: 16,
        wide: &[],
    };
    check(dense_candidates(&device, [1, 16, 32], dense_s).expect("dc"));
    let sw_s = SwigluSearch {
        group: 16,
        codes_tile: [16, 16],
        scales_tile: [16, 2],
        tiles: &[[16, 16]],
    };
    check(swiglu_candidates(&device, [1, 16, 32], sw_s).expect("sg"));
    check(gated_norm_candidates(&device, [2, 64], 1e-6, &[None, Some(2)]).expect("gn"));
    check(exact_recurrence(&device, [2, 4, 16, 8], 2, 16, 4).expect("er"));
    let attn_s = AttentionShape {
        heads: 8,
        kv_heads: 2,
        dim: 64,
        lanes: 4,
        capacity: 64,
        block: 16,
        window: 64,
        scales: [1.0, 1.0],
        metadata_fields: 4,
    };
    check(attention_candidates::<f8e4m3fn>(&device, &attn_s, Some(16)).expect("attn"));
    let greedy_p = GreedyPlan {
        rows: 1,
        vocabulary: 64,
        tile: 16,
        blocks: 4,
    };
    assert!(digest(&greedy_reductions(&device, &greedy_p).expect("gr")));
    if !matches!(
        arch,
        Arch::Sm70 | Arch::Sm75 | Arch::Sm80 | Arch::Sm86 | Arch::Sm89
    ) {
        validate_dependent_launch(0).expect("PDL supported on SM90+");
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_projection_lm_head_parity() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let vocab = 64;
    let lh_cols = 128;
    let lh_w: Vec<bf16> = (0..vocab * lh_cols)
        .map(|i| bf16::from_f32((idx_f32(i % 19) - 9.0) * 0.25))
        .collect();
    let d_lh_w = device.upload(lh_w.clone()).expect("lh_w");
    let d_lh_c = device.zeros::<u8>(vocab * lh_cols).expect("lh_c");
    let d_lh_s = device.zeros::<f32>(vocab).expect("lh_s");
    let d_lh_n = device.zeros::<f32>(vocab).expect("lh_n");
    let idx_bufs = LmHeadIndexBuffers {
        vocab,
        columns: lh_cols,
        codes: d_lh_c.buffer(),
        scales: d_lh_s.buffer(),
        res_norm: d_lh_n.buffer(),
        weight: d_lh_w.bf16_buffer(),
    };
    let lh_x: Vec<f32> = (0..lh_cols)
        .map(|c| if c == 0 { 4.0 } else { 0.1 * idx_f32(c % 7) })
        .collect();
    let d_lh_x = device.upload(lh_x.clone()).expect("lh_x");
    let d_tok = device.zeros::<i32>(2).expect("tok");
    let d_xs = device.zeros::<f32>(2).expect("xs");
    let d_lb = device.zeros::<u32>(1).expect("lb");
    let surv_count_dev = device.zeros::<i32>(1).expect("sc");
    let surv_ids_dev = device.zeros::<i32>(LMHEAD_MAX_SURVIVORS).expect("si");
    let surv_ubs_dev = device.zeros::<f32>(LMHEAD_MAX_SURVIVORS).expect("su");
    let blocks = LMHEAD_TOP_BLOCKS.min(vocab.div_ceil(16));
    let top_k = 4;
    let d_un = device.zeros::<f32>(top_k).expect("un");
    let d_ca = device.zeros::<i32>(top_k).expect("ca");
    let part_vals_dev = device.zeros::<f32>(blocks * top_k).expect("pv");
    let part_ids_dev = device.zeros::<i32>(blocks * top_k).expect("pi");
    run_graph(&device, |rec| {
        assert!(proj.quantize_lm_head_int8(rec, idx_bufs)?);
        assert!(proj.exact_greedy_lm_head(
            rec,
            d_tok.buffer(),
            d_lh_x.buffer(),
            1,
            idx_bufs,
            LmHeadExactScratch {
                x_stats: d_xs.buffer(),
                max_lb_bits: d_lb.buffer(),
                surv_count: surv_count_dev.buffer(),
                surv_ids: surv_ids_dev.buffer(),
                surv_ubs: surv_ubs_dev.buffer(),
            },
        )?);
        assert!(proj.draft_lm_head_topk(
            rec,
            idx_bufs,
            LmHeadTopKBuffers {
                rows: 1,
                top_k,
                unary: d_un.buffer(),
                candidates: d_ca.buffer(),
                x: d_lh_x.buffer(),
                x_stats: d_xs.buffer(),
                partial_values: part_vals_dev.buffer(),
                partial_ids: part_ids_dev.buffer(),
            },
        )?);
        Ok(())
    })
    .expect("lm_head");
    let tok = device.read(&d_tok).expect("tok");
    let exp_best = (0..vocab)
        .max_by(|&a, &b| {
            let dot = |row: usize| -> f32 {
                (0..lh_cols).fold(0.0f32, |acc, c| {
                    lh_x[c].mul_add(f32::from(lh_w[row * lh_cols + c]), acc)
                })
            };
            dot(a).total_cmp(&dot(b)).then_with(|| b.cmp(&a))
        })
        .expect("best");
    let exp_best_i32 = i32::try_from(exp_best).expect("best i32");
    assert_eq!(tok[0], exp_best_i32);
    assert_eq!(device.read(&d_ca).expect("ca")[0], exp_best_i32);
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_embedding_bf16_matches_reference() {
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let dim = 260;
    let vocab = 6;
    let weight: Vec<bf16> = (0..vocab * dim)
        .map(|i| bf16::from_f32(idx_f32(i % 41).mul_add(0.1, -1.0)))
        .collect();
    let external = device
        .upload(
            (0..2 * dim)
                .map(|i| 50.5 + idx_f32(i))
                .collect::<Vec<f32>>(),
        )
        .expect("bf16 embedding external");
    let d_weight = device
        .upload(weight.clone())
        .expect("bf16 embedding weight");
    let single_meta = device.upload(vec![0i32, 3, 0, 0]).expect("single meta");
    let override_meta = device.upload(vec![0i32, 4, 0, 1]).expect("override meta");
    let batch_meta = device
        .upload(vec![0i32, 2, 0, 0, 0, 4, 0, 1])
        .expect("batch meta");
    let single_out = device.zeros::<bf16>(dim).expect("bf16 embedding out");
    let override_out = device
        .zeros::<bf16>(dim)
        .expect("bf16 embedding override out");
    let batch_out = device
        .zeros::<bf16>(2 * dim)
        .expect("bf16 embedding batch out");
    run_graph(&device, |rec| {
        proj.embedding_bf16(
            rec,
            &EmbeddingPlan {
                dimension: dim,
                external: true,
            },
            single_out.bf16_buffer(),
            d_weight.bf16_buffer(),
            external.buffer().slice(0..dim)?,
            single_meta.buffer(),
        )?;
        proj.embedding_bf16(
            rec,
            &EmbeddingPlan {
                dimension: dim,
                external: true,
            },
            override_out.bf16_buffer(),
            d_weight.bf16_buffer(),
            external.buffer().slice(dim..2 * dim)?,
            override_meta.buffer(),
        )?;
        proj.embedding_batch_bf16(
            rec,
            &EmbeddingBatchPlan {
                dimension: dim,
                fields: 4,
                tile: 256,
            },
            batch_out.bf16_buffer(),
            d_weight.bf16_buffer(),
            Some(external.buffer()),
            batch_meta.buffer(),
        )
    })
    .expect("bf16 embedding");
    let single = device.read(&single_out).expect("read bf16 embedding");
    let override_out = device.read(&override_out).expect("read bf16 override");
    let batch = device.read(&batch_out).expect("read bf16 embedding batch");
    assert_eq!(single, weight[3 * dim..4 * dim]);
    for (col, value) in override_out.iter().enumerate() {
        assert_eq!(*value, bf16::from_f32(50.5 + idx_f32(dim + col)));
    }
    assert_eq!(&batch[..dim], &weight[2 * dim..3 * dim]);
    for (col, value) in batch[dim..].iter().enumerate() {
        assert_eq!(*value, bf16::from_f32(50.5 + idx_f32(dim + col)));
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_embedding_ragged_f32_and_bf16_match_reference() {
    let vocab = 6usize;
    let dim = 260usize;
    let rows = 5usize;
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let weight: Vec<bf16> = (0..vocab * dim)
        .map(|i| bf16::from_f32(idx_f32(i % 97).mul_add(0.125, -3.5)))
        .collect();
    // [token_id, slot_id, position, role]; role=1 must NOT trigger external override, pos<0 zeroes.
    let meta: Vec<i32> = vec![
        3, 0, 0, 0, // prefill row
        1, 2, 7, 1, // decode row (role == 1)
        5, 1, 12, 2, // verify row
        0, -1, -1, -1, // inactive tail row
        2, 0, -1, 0, // negative pos zeros regardless of token
    ];
    let d_weight = device.upload(weight.clone()).expect("weight");
    let d_meta = device.upload(meta).expect("meta");
    let d_out_f32 = device.zeros::<f32>(rows * dim).expect("out f32");
    let d_out_bf16 = device.zeros::<bf16>(rows * dim).expect("out bf16");
    let plan = EmbeddingBatchPlan {
        dimension: dim,
        fields: 4,
        tile: 256,
    };
    run_graph(&device, |rec| {
        proj.embedding_ragged(
            rec,
            &plan,
            d_out_f32.buffer(),
            d_weight.bf16_buffer(),
            d_meta.buffer(),
        )?;
        proj.embedding_ragged_bf16(
            rec,
            &plan,
            d_out_bf16.bf16_buffer(),
            d_weight.bf16_buffer(),
            d_meta.buffer(),
        )
    })
    .expect("ragged embedding");
    let got_f32 = device.read(&d_out_f32).expect("read f32");
    let got_bf16 = device.read(&d_out_bf16).expect("read bf16");
    let expected_tokens: [Option<usize>; 5] = [Some(3), Some(1), Some(5), None, None];
    for (row, token) in expected_tokens.iter().enumerate() {
        for col in 0..dim {
            let expected = token.map_or(bf16::from_f32(0.0), |tok| weight[tok * dim + col]);
            assert_eq!(
                got_bf16[row * dim + col],
                expected,
                "bf16 row={row} col={col}"
            );
            assert_eq!(
                got_f32[row * dim + col].to_bits(),
                f32::from(expected).to_bits(),
                "f32 row={row} col={col}"
            );
        }
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_dense_bf16_io_matches_reference() {
    const OUTPUTS: usize = 8;
    const COLUMNS: usize = 32;
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    for rows in [1usize, 17usize] {
        let x_host: Vec<bf16> = (0..rows * COLUMNS)
            .map(|i| bf16::from_f32(idx_f32(i % 43).mul_add(0.05, -1.0)))
            .collect();
        let w_host: Vec<bf16> = (0..OUTPUTS * COLUMNS)
            .map(|i| bf16::from_f32(idx_f32(i % 41).mul_add(0.03, -0.5)))
            .collect();
        let d_x = device.upload(x_host.clone()).expect("x");
        let d_w = device.upload(w_host.clone()).expect("w");
        let d_bf16 = device.zeros::<bf16>(rows * OUTPUTS).expect("outb");
        let d_f32 = device.zeros::<f32>(rows * OUTPUTS).expect("outf");
        let plan = DenseRowsPlan {
            kernel: DenseKernel::Compensated,
            rows,
            outputs: OUTPUTS,
            columns: COLUMNS,
        };
        run_graph(&device, |rec| {
            proj.dense_bf16(
                rec,
                &plan,
                d_bf16.bf16_buffer(),
                d_x.bf16_buffer(),
                d_w.bf16_buffer(),
            )?;
            proj.dense_bf16_f32(
                rec,
                &plan,
                d_f32.buffer(),
                d_x.bf16_buffer(),
                d_w.bf16_buffer(),
            )
        })
        .expect("dense bf16");
        let got_bf16 = device.read(&d_bf16).expect("read bf16 out");
        let got_f32 = device.read(&d_f32).expect("read f32 out");
        for row in 0..rows {
            for out in 0..OUTPUTS {
                let mut want = 0.0f32;
                for col in 0..COLUMNS {
                    want = x_host[row * COLUMNS + col]
                        .to_f32()
                        .mul_add(w_host[out * COLUMNS + col].to_f32(), want);
                }
                let index = row * OUTPUTS + out;
                assert!((got_f32[index] - want).abs() <= 0.05, "f32 dense mismatch");
                assert!(
                    (got_bf16[index].to_f32() - want).abs() <= 0.05,
                    "bf16 dense mismatch"
                );
            }
        }
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_dense_bf16_mma_io_matches_reference() {
    const OUTPUTS: usize = 70;
    const COLUMNS: usize = 132;
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    for rows in [32usize, 37usize] {
        let x_host: Vec<bf16> = (0..rows * COLUMNS)
            .map(|i| bf16::from_f32(idx_f32(i % 43).mul_add(0.02, -0.4)))
            .collect();
        let w_host: Vec<bf16> = (0..OUTPUTS * COLUMNS)
            .map(|i| bf16::from_f32(idx_f32(i % 41).mul_add(0.02, -0.3)))
            .collect();
        let d_x = device.upload(x_host.clone()).expect("x");
        let d_w = device.upload(w_host.clone()).expect("w");
        let d_bf16 = device.zeros::<bf16>(rows * OUTPUTS).expect("outb");
        let d_f32 = device.zeros::<f32>(rows * OUTPUTS).expect("outf");
        let plan = DenseRowsPlan {
            kernel: DenseKernel::Native,
            rows,
            outputs: OUTPUTS,
            columns: COLUMNS,
        };
        run_graph(&device, |rec| {
            proj.dense_bf16(
                rec,
                &plan,
                d_bf16.bf16_buffer(),
                d_x.bf16_buffer(),
                d_w.bf16_buffer(),
            )?;
            proj.dense_bf16_f32(
                rec,
                &plan,
                d_f32.buffer(),
                d_x.bf16_buffer(),
                d_w.bf16_buffer(),
            )
        })
        .expect("dense bf16 mma");
        let got_bf16 = device.read(&d_bf16).expect("read bf16 out");
        let got_f32 = device.read(&d_f32).expect("read f32 out");
        for row in 0..rows {
            for out in 0..OUTPUTS {
                let mut want = 0.0f32;
                for col in 0..COLUMNS {
                    want = x_host[row * COLUMNS + col]
                        .to_f32()
                        .mul_add(w_host[out * COLUMNS + col].to_f32(), want);
                }
                let index = row * OUTPUTS + out;
                assert!(
                    (got_f32[index] - want).abs() <= 0.05,
                    "mma f32 dense mismatch"
                );
                assert!(
                    (got_bf16[index].to_f32() - want).abs() <= 0.05,
                    "mma bf16 dense mismatch"
                );
            }
        }
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_last_rows_bf16_matches_reference() {
    const HIDDEN: usize = 8;
    const LANES: usize = 4;
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let rows_host: Vec<bf16> = (0..LANES * HIDDEN)
        .map(|i| bf16::from_f32(idx_f32(i).mul_add(0.125, -0.5)))
        .collect();
    let d_rows = device.upload(rows_host.clone()).expect("rows");
    let d_out = device.zeros::<f32>(HIDDEN).expect("one out");
    let one_meta = device.upload(vec![0i32, 3, 0, 0]).expect("one meta");
    run_graph(&device, |rec| {
        proj.last_rows_bf16(
            rec,
            &LastRowsPlan {
                kind: LastRowsKind::One,
                lanes: LANES,
                hidden: HIDDEN,
            },
            d_out.buffer(),
            d_rows.bf16_buffer(),
            one_meta.buffer(),
        )
    })
    .expect("bf16 last rows one");
    let got = device.read(&d_out).expect("read one");
    for col in 0..HIDDEN {
        assert_eq!(got[col], rows_host[2 * HIDDEN + col].to_f32());
    }

    let segments_out = device.zeros::<f32>(2 * HIDDEN).expect("segments out");
    let segments_meta = device
        .upload(vec![0i32, 2, 0, 0, 0, 1, 0, 0])
        .expect("segments meta");
    run_graph(&device, |rec| {
        proj.last_rows_bf16(
            rec,
            &LastRowsPlan {
                kind: LastRowsKind::Segments { segment_rows: 2 },
                lanes: LANES,
                hidden: HIDDEN,
            },
            segments_out.buffer(),
            d_rows.bf16_buffer(),
            segments_meta.buffer(),
        )
    })
    .expect("bf16 last rows segments");
    let got_segments = device.read(&segments_out).expect("read segments");
    for col in 0..HIDDEN {
        assert_eq!(got_segments[col], rows_host[HIDDEN + col].to_f32());
        assert_eq!(
            got_segments[HIDDEN + col],
            rows_host[2 * HIDDEN + col].to_f32()
        );
    }
}

fn scalar_bf16_gemm(
    rows: usize,
    outputs: usize,
    columns: usize,
    x: &[bf16],
    w: &[bf16],
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * outputs];
    for r in 0..rows {
        for o in 0..outputs {
            let mut sum = 0.0f32;
            for c in 0..columns {
                sum = x[r * columns + c]
                    .to_f32()
                    .mul_add(w[o * columns + c].to_f32(), sum);
            }
            out[r * outputs + o] = sum;
        }
    }
    out
}

fn assert_bf16_or_f32_close(actual: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), want.len(), "{label}: len");
    for (idx, (&got, &exp)) in actual.iter().zip(want.iter()).enumerate() {
        let diff = (got - exp).abs();
        let limit = tol.max(exp.abs() * 0.02);
        assert!(
            diff <= limit,
            "{label} mismatch at {idx}: got {got}, want {exp} (diff {diff} > {limit})"
        );
    }
}

fn bf16_pattern(count: usize, period: usize, center: f32, scale: f32) -> Vec<bf16> {
    (0..count)
        .map(|index| bf16::from_f32((idx_f32(index % period) - center) * scale))
        .collect()
}

fn check_single_row_segments_bf16(device: &Device, normed: bool) {
    const COLS: usize = 256;
    const OUT_FIRST: usize = 32;
    const OUT_SECOND: usize = 48;
    const EPS: f32 = 1e-6;
    const OFFSET: f32 = 0.5;
    let proj = kernels(0).projection;
    let input_host = bf16_pattern(COLS, 17, 8.0, 0.125);
    let weight_first = bf16_pattern(OUT_FIRST * COLS, 13, 6.0, 0.0625);
    let weight_second = bf16_pattern(OUT_SECOND * COLS, 11, 5.0, 0.0625);
    let scale_host: Vec<f32> = (0..COLS)
        .map(|index| idx_f32(index % 7).mul_add(0.1, 0.5))
        .collect();
    let d_input = device.upload(input_host.clone()).expect("input");
    let d_first_w = device.upload(weight_first.clone()).expect("first weight");
    let d_second_w = device.upload(weight_second.clone()).expect("second weight");
    let d_scale = device.upload(scale_host.clone()).expect("scale");
    let d_first_out = device.zeros::<bf16>(OUT_FIRST).expect("first out");
    let d_second_out = device.zeros::<f32>(OUT_SECOND).expect("second out");

    let mut launched = false;
    run_graph(device, |rec| {
        let segs = [
            DenseBf16Segment {
                weight: d_first_w.bf16_buffer(),
                out: DenseBf16Out::Bf16(d_first_out.bf16_buffer()),
            },
            DenseBf16Segment {
                weight: d_second_w.bf16_buffer(),
                out: DenseBf16Out::F32(d_second_out.buffer()),
            },
        ];
        let input = SegmentBf16Input {
            first: d_input.bf16_buffer(),
            norm: normed.then(|| InputNorm {
                epsilon: EPS,
                scale: (d_scale.buffer(), OFFSET),
            }),
        };
        launched = proj.dense_segments_bf16(rec, input, &segs)?;
        Ok(())
    })
    .expect("single bf16");
    assert!(
        launched,
        "dense_segments_bf16 normed={normed} should launch"
    );

    let x_ref: Vec<f32> = if normed {
        let mean_sq = input_host
            .iter()
            .map(|v| {
                let f = v.to_f32();
                f * f
            })
            .sum::<f32>()
            / idx_f32(COLS);
        let inv = 1.0 / (mean_sq + EPS).sqrt();
        input_host
            .iter()
            .zip(&scale_host)
            .map(|(v, &sw)| v.to_f32() * inv * (sw + OFFSET))
            .collect()
    } else {
        input_host.iter().map(|v| v.to_f32()).collect()
    };
    let dot_all = |weight: &[bf16], rows: usize| -> Vec<f32> {
        (0..rows)
            .map(|o| {
                (0..COLS).fold(0.0f32, |s, c| {
                    x_ref[c].mul_add(weight[o * COLS + c].to_f32(), s)
                })
            })
            .collect()
    };
    let got_first: Vec<f32> = device
        .read(&d_first_out)
        .expect("read first")
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    let got_second = device.read(&d_second_out).expect("read second");
    let f32_tol = if normed { 1e-3 } else { TOL_F32 };
    assert_bf16_or_f32_close(
        &got_first,
        &dot_all(&weight_first, OUT_FIRST),
        TOL_BF16,
        &format!("single normed={normed} bf16 out"),
    );
    assert_bf16_or_f32_close(
        &got_second,
        &dot_all(&weight_second, OUT_SECOND),
        f32_tol,
        &format!("single normed={normed} f32 out"),
    );
}

/// Whether a multi-row BF16 launch may use Split-K partials.
#[derive(Clone, Copy, Debug)]
enum SplitScratch {
    Provided,
    Absent,
}

fn check_multi_row_segments_bf16(device: &Device, cols: usize, rows: usize) {
    check_multi_row_segments_bf16_with(device, cols, rows, SplitScratch::Provided);
}

fn check_multi_row_segments_bf16_with(
    device: &Device,
    cols: usize,
    rows: usize,
    split: SplitScratch,
) {
    const OUT_FIRST: usize = 32;
    const OUT_SECOND: usize = 48;
    const SPLIT_SCRATCH_EXTRA: usize = 2048;
    let proj = kernels(0).projection;
    let weight_first = bf16_pattern(OUT_FIRST * cols, 13, 6.0, 0.0625);
    let weight_second = bf16_pattern(OUT_SECOND * cols, 11, 5.0, 0.0625);
    let input_host = bf16_pattern(rows * cols, 17, 8.0, 0.125);
    let d_first_w = device.upload(weight_first.clone()).expect("first weight");
    let d_second_w = device.upload(weight_second.clone()).expect("second weight");
    let d_input = device.upload(input_host.clone()).expect("input");
    let d_first_out = device
        .zeros::<bf16>(rows * OUT_FIRST)
        .expect("first row out");
    let d_second_out = device
        .zeros::<f32>(rows * OUT_SECOND)
        .expect("second row out");
    let d_scratch = device
        .zeros::<f32>(16 * rows * (OUT_FIRST + OUT_SECOND) + SPLIT_SCRATCH_EXTRA)
        .expect("split scratch");
    let mut launched = false;
    run_graph(device, |rec| {
        let segs = [
            DenseBf16Segment {
                weight: d_first_w.bf16_buffer(),
                out: DenseBf16Out::Bf16(d_first_out.bf16_buffer()),
            },
            DenseBf16Segment {
                weight: d_second_w.bf16_buffer(),
                out: DenseBf16Out::F32(d_second_out.buffer()),
            },
        ];
        launched = proj.dense_segments_rows_bf16(
            rec,
            rows,
            d_input.bf16_buffer(),
            &segs,
            match split {
                SplitScratch::Provided => Some(d_scratch.buffer()),
                SplitScratch::Absent => None,
            },
        )?;
        Ok(())
    })
    .expect("multi-row bf16");
    assert!(
        launched,
        "dense_segments_rows_bf16 rows={rows} cols={cols} {split:?} should launch"
    );
    let actual_first: Vec<f32> = device
        .read(&d_first_out)
        .expect("read first row out")
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    let actual_second = device.read(&d_second_out).expect("read second row out");
    assert_bf16_or_f32_close(
        &actual_first,
        &scalar_bf16_gemm(rows, OUT_FIRST, cols, &input_host, &weight_first),
        TOL_BF16,
        &format!("rows={rows} cols={cols} {split:?} bf16 out"),
    );
    assert_bf16_or_f32_close(
        &actual_second,
        &scalar_bf16_gemm(rows, OUT_SECOND, cols, &input_host, &weight_second),
        2e-2,
        &format!("rows={rows} cols={cols} {split:?} f32 out"),
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_dense_segments_bf16_and_rows_match_reference() {
    let (device, _) = Device::open(0).expect("CUDA device");
    check_single_row_segments_bf16(&device, false);
    check_single_row_segments_bf16(&device, true);
    for &cols in &[512usize, 72usize] {
        for &rows in &[3usize, 8usize, 12usize] {
            check_multi_row_segments_bf16(&device, cols, rows);
        }
    }
    // Wide verify batches: every tensor-core row bucket and its tail, with and without Split-K.
    // 192 columns is a multiple of 64 but not of 128: the odd K step runs alone.
    for &cols in &[192usize, 512, 2048] {
        for &rows in &[17usize, 24, 32, 33, 48, 64] {
            check_multi_row_segments_bf16(&device, cols, rows);
            check_multi_row_segments_bf16_with(&device, cols, rows, SplitScratch::Absent);
        }
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_last_rows_indices_f32_and_bf16_match_reference() {
    const LANES: usize = 6;
    const HIDDEN: usize = 19;
    let (device, _) = Device::open(0).expect("CUDA device");
    let proj = kernels(0).projection;
    let indices = vec![4i32, 0, -1, 6, 99, 2];
    let picked = indices.len();
    let d_indices = device.upload(indices.clone()).expect("indices");

    let f32_rows: Vec<f32> = (0..LANES * HIDDEN)
        .map(|i| idx_f32(i).mul_add(0.25, -1.0))
        .collect();
    let d_f32_rows = device.upload(f32_rows.clone()).expect("f32 rows");
    let d_f32_out = device
        .upload(vec![-99.0f32; picked * HIDDEN])
        .expect("f32 out");
    run_graph(&device, |rec| {
        proj.last_rows(
            rec,
            &LastRowsPlan {
                kind: LastRowsKind::Indices,
                lanes: LANES,
                hidden: HIDDEN,
            },
            d_f32_out.buffer(),
            d_f32_rows.buffer(),
            d_indices.buffer(),
        )
    })
    .expect("f32 last_rows indices");
    let got_f32 = device.read(&d_f32_out).expect("read f32 out");
    for (p, &src) in indices.iter().enumerate() {
        for col in 0..HIDDEN {
            let expected = if src >= 0 && src < i32::try_from(LANES).expect("lanes fit i32") {
                f32_rows[usize::try_from(src).expect("non-negative") * HIDDEN + col]
            } else {
                0.0
            };
            assert_eq!(got_f32[p * HIDDEN + col], expected, "f32 p={p} col={col}");
        }
    }

    let bf16_rows: Vec<bf16> = (0..LANES * HIDDEN)
        .map(|i| bf16::from_f32(idx_f32(i).mul_add(0.125, -0.5)))
        .collect();
    let d_bf16_rows = device.upload(bf16_rows.clone()).expect("bf16 rows");
    let d_bf16_out = device
        .upload(vec![-99.0f32; picked * HIDDEN])
        .expect("bf16 out");
    run_graph(&device, |rec| {
        proj.last_rows_bf16(
            rec,
            &LastRowsPlan {
                kind: LastRowsKind::Indices,
                lanes: LANES,
                hidden: HIDDEN,
            },
            d_bf16_out.buffer(),
            d_bf16_rows.bf16_buffer(),
            d_indices.buffer(),
        )
    })
    .expect("bf16 last_rows indices");
    let got_bf16 = device.read(&d_bf16_out).expect("read bf16 out");
    for (p, &src) in indices.iter().enumerate() {
        for col in 0..HIDDEN {
            let expected = if src >= 0 && src < i32::try_from(LANES).expect("lanes fit i32") {
                bf16_rows[usize::try_from(src).expect("non-negative") * HIDDEN + col].to_f32()
            } else {
                0.0
            };
            assert_eq!(got_bf16[p * HIDDEN + col], expected, "bf16 p={p} col={col}");
        }
    }
}

fn assert_fp8_blk128_rows_parity(
    (m, n, k): (usize, usize, usize),
    scale_stride: usize,
    (x_bytes, x_scales): (&[u8], &[f32]),
    (w_bytes, w_scales): (&[u8], &[f32]),
    first: &[f32],
) {
    const BLOCK: usize = 128;
    let blocks = k / BLOCK;
    let (mut max_err, mut max_ref) = (0.0_f64, 0.0_f64);
    for row in 0..m {
        for col in (0..n).step_by((n / 32).max(1)) {
            let mut expected = 0.0_f64;
            for b in 0..blocks {
                let mut part = 0.0_f64;
                let k0 = b * BLOCK;
                for j in 0..BLOCK {
                    part = f64::from(fp8_to_f32(x_bytes[row * k + k0 + j]))
                        .mul_add(f64::from(fp8_to_f32(w_bytes[col * k + k0 + j])), part);
                }
                let ws = w_scales[(col / BLOCK) * scale_stride + b];
                expected = part.mul_add(f64::from(x_scales[row * blocks + b] * ws), expected);
            }
            let got = first[row * n + col];
            assert!(got.is_finite(), "{m}x{n}x{k} [{row},{col}] non-finite");
            max_err = max_err.max((f64::from(got) - expected).abs());
            max_ref = max_ref.max(expected.abs());
        }
    }
    assert!(
        max_err <= max_ref.mul_add(1.0 / 128.0, 1e-3),
        "{m}x{n}x{k}: max_err={max_err} max_ref={max_ref}"
    );
}

fn check_fp8_blk128_rows_shape(
    device: &Device,
    proj: &dyn Projection,
    scratch: &Allocation<f32>,
    (m, n, k): (usize, usize, usize),
) {
    const BLOCK: usize = 128;
    const SCALE_ALIGN: usize = 4;
    let blocks = k / BLOCK;
    let scale_stride = blocks.next_multiple_of(SCALE_ALIGN);
    let row_blocks = n.div_ceil(BLOCK);
    let x_bytes: Vec<u8> = (0..m * k)
        .map(|i| {
            let sign = if i % 2 == 0 { 0u8 } else { 0x80u8 };
            0x30u8.wrapping_add(u8::try_from((i * 5) % 15).expect("small")) | sign
        })
        .collect();
    let w_bytes: Vec<u8> = (0..n * k)
        .map(|i| {
            let sign = if i % 3 == 0 { 0x80u8 } else { 0u8 };
            0x30u8.wrapping_add(u8::try_from((i * 3) % 15).expect("small")) | sign
        })
        .collect();
    let x_scales: Vec<f32> = (0..m * blocks)
        .map(|i| 0.125_f32.mul_add(idx_f32(i % 7), 0.25))
        .collect();
    let mut w_scales = vec![0.0_f32; row_blocks * scale_stride];
    for rb in 0..row_blocks {
        for b in 0..blocks {
            w_scales[rb * scale_stride + b] =
                0.15_f32.mul_add(idx_f32((rb * blocks + b) % 5), 0.25);
        }
    }
    let to_fp8 = |b: &[u8]| {
        b.iter()
            .copied()
            .map(f8e4m3fn::from_bits)
            .collect::<Vec<_>>()
    };
    let d_x = device.upload(to_fp8(&x_bytes)).expect("upload x");
    let d_act_scales = device.upload(x_scales.clone()).expect("upload xs");
    let d_w = device.upload(to_fp8(&w_bytes)).expect("upload w");
    let d_weight_scales = device.upload(w_scales.clone()).expect("upload ws");
    let d_out = device.upload(vec![-999.0_f32; m * n]).expect("alloc out");
    let plan = GemmPlan {
        main_loop: GemmLoop::Plain,
        rows: m,
        outputs: n,
        columns: k,
        tile: [32, 64],
    };
    let mut ran = false;
    let graph = device
        .capture(|rec| {
            ran = proj.gemm_fp8_blk128_rows(
                rec,
                &plan,
                d_out.buffer(),
                (d_x.operand(), d_act_scales.buffer()),
                WeightRef::Fp8Block128 {
                    weight: d_w.operand(),
                    scales: d_weight_scales.buffer(),
                    scale_stride,
                },
                Some(scratch.buffer()),
            )?;
            Ok(())
        })
        .expect("capture fp8_blk128_rows");
    assert!(ran, "shape {m}x{n}x{k} should dispatch fp8_blk128_rows");
    device.submit(&graph).expect("submit 1");
    device.synchronize().expect("sync 1");
    let first = device.read(&d_out).expect("read 1");
    device.submit(&graph).expect("submit 2");
    device.synchronize().expect("sync 2");
    let second = device.read(&d_out).expect("read 2");
    assert_eq!(first, second, "shape {m}x{n}x{k} must be deterministic");
    assert_fp8_blk128_rows_parity(
        (m, n, k),
        scale_stride,
        (&x_bytes, &x_scales),
        (&w_bytes, &w_scales),
        &first,
    );
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn fp8_blk128_rows_matches_scalar_reference_and_is_deterministic() {
    const SCRATCH_LEN: usize = 8 * 16 * 4096;
    let (device, _) = Device::open(0).expect("open CUDA device");
    let proj = kernels(0).projection;
    let scratch = device
        .upload(vec![0.0_f32; SCRATCH_LEN])
        .expect("alloc scratch");
    for shape in [
        (2_usize, 48_usize, 128_usize),
        (3, 144, 512),
        (7, 256, 2048),
        (8, 1024, 5120),
        (8, 6144, 2048),
        (9, 144, 1024),
        (16, 1024, 2048),
    ] {
        check_fp8_blk128_rows_shape(&device, proj.as_ref(), &scratch, shape);
    }
}
