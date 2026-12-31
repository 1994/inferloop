use crate::aot::kernels;
use crate::aot::runtime::{Allocation, Device, bf16, f8e4m3fn, f16};
use crate::contract::Attention;
use crate::contract::attention::{
    AppendBf16Buffers, AppendBuffers, DecodeBf16Buffers, DecodeBuffers, DecodePlan, DenseBuffers,
    DensePlan, GROUPED_ROWS, KvBuffers, KvCache, LanesAppendPlan, LanesDecodePlan, Partials,
    PooledAppendBuffers, PooledDecodeBuffers, PooledPlan, PrefillAppendPlan, PrefillDecodePlan,
    RaggedAppendBf16Buffers, RaggedAppendBuffers, RaggedAppendPlan, STACKED_ROWS, SplitDecodePlan,
    VERIFY_LANES, VerifyDecodeBuffers,
};
use crate::contract::recording::Recording;
use infer_core::Result;

use super::nvfp4_reference;

const TOL_F32: f32 = 1e-4;
const TOL_HALF: f32 = 5e-4;
const TOL_FP8: f32 = 5e-4;
const BLOCK_CAP: usize = 32;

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

fn scalar_gqa_ref(
    q: &[f32],
    k_hist: &[f32],
    v_hist: &[f32],
    [heads, kv_heads, dim]: [usize; 3],
    [start_pos, end_pos]: [usize; 2],
) -> Vec<f32> {
    let group = heads / kv_heads;
    let scale = 1.0 / idx_f32(dim).sqrt();
    let mut out = vec![0.0f32; heads * dim];
    for head in 0..heads {
        let kv = head / group;
        let q_vec = &q[head * dim..(head + 1) * dim];
        let scores: Vec<f32> = (start_pos..=end_pos)
            .map(|pos| {
                let k_vec = &k_hist[(kv * BLOCK_CAP + pos) * dim..(kv * BLOCK_CAP + pos + 1) * dim];
                let dot: f32 = q_vec.iter().zip(k_vec.iter()).map(|(&a, &b)| a * b).sum();
                dot * scale
            })
            .collect();
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let sum_w: f32 = weights.iter().sum();
        for col in 0..dim {
            let mut acc = 0.0f32;
            for (step, pos) in (start_pos..=end_pos).enumerate() {
                let v_val = v_hist[(kv * BLOCK_CAP + pos) * dim + col];
                acc = weights[step].mul_add(v_val, acc);
            }
            out[head * dim + col] = acc / sum_w;
        }
    }
    out
}

fn fp8_e4m3_round(val: f32) -> f32 {
    let sign = if val.is_sign_negative() { -1.0 } else { 1.0 };
    let mag = val.abs().min(448.0);
    let rounded = if mag < (1.0 / 64.0) {
        (mag * 512.0).round_ties_even() / 512.0
    } else {
        let exp = mag.log2().floor().clamp(-6.0, 8.0);
        let step = (exp - 3.0).exp2();
        ((mag / step).round_ties_even() * step).min(448.0)
    };
    sign * rounded
}

fn fp8_e4m3_bits_to_f32(raw: u8) -> f32 {
    let sign = if (raw & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (raw >> 3) & 0x0f;
    let mant = raw & 0x07;
    if exp == 0 {
        return sign * f32::from(mant) * (1.0f32 / 512.0f32);
    }
    if exp == 15 && mant == 7 {
        return sign * 448.0f32;
    }
    let scale = 2.0f32.powi(i32::from(exp) - 7);
    sign * (1.0f32 + f32::from(mant) / 8.0f32) * scale
}

/// The values a reader sees for `rows`, each `dim` long, after a round trip through the cache.
fn quantize_rows_ref(buffers: KvBuffers<'_>, rows: &[f32], dim: usize, scale: f32) -> Vec<f32> {
    match buffers {
        KvBuffers::Bf16 { .. } => rows.iter().map(|&v| bf16::from_f32(v).to_f32()).collect(),
        KvBuffers::F16 { .. } => rows.iter().map(|&v| f16::from_f32(v).to_f32()).collect(),
        KvBuffers::Fp8 { .. } => rows
            .iter()
            .map(|&v| fp8_e4m3_round(v / scale) * scale)
            .collect(),
        KvBuffers::NvFp4 { .. } => nvfp4_reference::round_trip(rows, dim, scale),
        KvBuffers::F32 { .. } => rows.to_vec(),
    }
}

fn assert_cache_parity(
    device: &Device,
    cache: KvCache<'_>,
    (dec_buf, split_buf): (&Allocation<f32>, &Allocation<f32>),
    (k_in, v_in, q_host): (&[f32], &[f32], &[f32]),
    [heads, kv_heads, dim]: [usize; 3],
    tol: f32,
) {
    let mut hist_k = vec![0.0f32; kv_heads * BLOCK_CAP * dim];
    let mut hist_v = vec![0.0f32; kv_heads * BLOCK_CAP * dim];
    for kv in 0..kv_heads {
        for pos in 0..2 {
            let src = (pos * kv_heads + kv) * dim..(pos * kv_heads + kv + 1) * dim;
            let dst = (kv * BLOCK_CAP + pos) * dim..(kv * BLOCK_CAP + pos + 1) * dim;
            hist_k[dst.clone()].copy_from_slice(&quantize_rows_ref(
                cache.buffers,
                &k_in[src.clone()],
                dim,
                cache.scales[0],
            ));
            hist_v[dst].copy_from_slice(&quantize_rows_ref(
                cache.buffers,
                &v_in[src],
                dim,
                cache.scales[1],
            ));
        }
    }
    let want = scalar_gqa_ref(q_host, &hist_k, &hist_v, [heads, kv_heads, dim], [0, 1]);
    assert_close(
        &device.read(dec_buf).expect("read decode"),
        &want,
        tol,
        "decode_fmt",
    );
    assert_close(
        &device.read(split_buf).expect("read split"),
        &want,
        tol,
        "split_fmt",
    );
}

fn verify_cache_ops(
    device: &Device,
    cache: KvCache<'_>,
    (k_in, v_in, q_host): (&[f32], &[f32], &[f32]),
    [heads, kv_heads, dim]: [usize; 3],
    tol: f32,
) {
    let attn = &*kernels(0).attention;
    let first_k = device.upload(k_in[..kv_heads * dim].to_vec()).expect("fk");
    let first_v = device.upload(v_in[..kv_heads * dim].to_vec()).expect("fv");
    let second_k = device.upload(k_in[kv_heads * dim..].to_vec()).expect("sk");
    let second_v = device.upload(v_in[kv_heads * dim..].to_vec()).expect("sv");
    let pos_zero_meta = device.upload(vec![0i32, 1, 0, 0]).expect("mz");
    let pos_one_meta = device.upload(vec![0i32, 1, 1, 0]).expect("mo");
    let page_table = device.upload(vec![0i32]).expect("tbl");
    let query_dev = device.upload(q_host.to_vec()).expect("q");
    let dec_dev = device.zeros::<f32>(heads * dim).expect("out");
    let split_dev = device.zeros::<f32>(heads * dim).expect("split_out");
    let parts = 2;
    let p_blocks = kv_heads * parts * GROUPED_ROWS;
    let part_num = device.zeros::<f32>(p_blocks * dim).expect("num");
    let part_max = device.zeros::<f32>(p_blocks).expect("max");
    let part_den = device.zeros::<f32>(p_blocks).expect("sum");
    let plan = DecodePlan {
        heads,
        kv_heads,
        dim,
        window: 2,
        block: BLOCK_CAP,
    };
    let s_plan = SplitDecodePlan {
        decode: plan,
        parts,
        groups: Some(kv_heads),
    };
    run_graph(device, |rec| {
        attn.append(
            rec,
            AppendBuffers {
                cache,
                keys: first_k.buffer(),
                values: first_v.buffer(),
                metadata: pos_zero_meta.buffer(),
                table: page_table.buffer(),
            },
        )?;
        attn.append(
            rec,
            AppendBuffers {
                cache,
                keys: second_k.buffer(),
                values: second_v.buffer(),
                metadata: pos_one_meta.buffer(),
                table: page_table.buffer(),
            },
        )?;
        attn.decode(
            rec,
            plan,
            DecodeBuffers {
                output: dec_dev.buffer(),
                query: query_dev.buffer(),
                cache,
                metadata: pos_one_meta.buffer(),
                table: page_table.buffer(),
            },
        )?;
        attn.decode_split(
            rec,
            s_plan,
            Partials {
                numerator: part_num.buffer(),
                maxima: part_max.buffer(),
                sums: part_den.buffer(),
            },
            DecodeBuffers {
                output: split_dev.buffer(),
                query: query_dev.buffer(),
                cache,
                metadata: pos_one_meta.buffer(),
                table: page_table.buffer(),
            },
        )
    })
    .expect("append+decode+split");

    assert_cache_parity(
        device,
        cache,
        (&dec_dev, &split_dev),
        (k_in, v_in, q_host),
        [heads, kv_heads, dim],
        tol,
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_attention_append_and_decode_all_kv_formats() {
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const DIM: usize = 8;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let total_kv = KV_HEADS * BLOCK_CAP * DIM;
    let k_in: Vec<f32> = (0..2 * KV_HEADS * DIM)
        .map(|i| idx_f32(i).mul_add(0.08, -0.5))
        .collect();
    let v_in: Vec<f32> = (0..2 * KV_HEADS * DIM)
        .map(|i| idx_f32(i).mul_add(0.11, -0.4))
        .collect();
    let q_host: Vec<f32> = (0..HEADS * DIM)
        .map(|i| idx_f32(i).mul_add(0.05, 0.2))
        .collect();

    let f32_keys = device.zeros::<f32>(total_kv).expect("kf");
    let f32_vals = device.zeros::<f32>(total_kv).expect("vf");
    verify_cache_ops(
        &device,
        KvCache {
            buffers: KvBuffers::F32 {
                keys: f32_keys.buffer(),
                values: f32_vals.buffer(),
            },
            groups: KV_HEADS,
            dim: DIM,
            scales: [1.0, 1.0],
        },
        (&k_in, &v_in, &q_host),
        [HEADS, KV_HEADS, DIM],
        TOL_F32,
    );

    let bf16_keys = device.zeros::<bf16>(total_kv).expect("kb");
    let bf16_vals = device.zeros::<bf16>(total_kv).expect("vb");
    verify_cache_ops(
        &device,
        KvCache {
            buffers: KvBuffers::Bf16 {
                keys: bf16_keys.bf16_buffer(),
                values: bf16_vals.bf16_buffer(),
            },
            groups: KV_HEADS,
            dim: DIM,
            scales: [1.0, 1.0],
        },
        (&k_in, &v_in, &q_host),
        [HEADS, KV_HEADS, DIM],
        TOL_HALF,
    );

    let half_keys = device.zeros::<f16>(total_kv).expect("kh");
    let half_vals = device.zeros::<f16>(total_kv).expect("vh");
    verify_cache_ops(
        &device,
        KvCache {
            buffers: KvBuffers::F16 {
                keys: half_keys.operand(),
                values: half_vals.operand(),
            },
            groups: KV_HEADS,
            dim: DIM,
            scales: [1.0, 1.0],
        },
        (&k_in, &v_in, &q_host),
        [HEADS, KV_HEADS, DIM],
        TOL_HALF,
    );

    let quant8_keys = device.zeros::<f8e4m3fn>(total_kv).expect("k8");
    let quant8_vals = device.zeros::<f8e4m3fn>(total_kv).expect("v8");
    verify_cache_ops(
        &device,
        KvCache {
            buffers: KvBuffers::Fp8 {
                keys: quant8_keys.operand(),
                values: quant8_vals.operand(),
            },
            groups: KV_HEADS,
            dim: DIM,
            scales: [0.25, 0.25],
        },
        (&k_in, &v_in, &q_host),
        [HEADS, KV_HEADS, DIM],
        TOL_FP8,
    );
}

/// The NVFP4 global scale tests use: an FP8 checkpoint scale of 0.25 over the E2M1 range.
const NVFP4_GLOBAL: f32 = 0.25 / 6.0;
/// Decoded NVFP4 values are exact, so attention over them differs from the scalar reference
/// only by accumulation order.
const TOL_NVFP4: f32 = 2e-3;

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_attention_append_and_decode_nvfp4_kv() {
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    for dim in [64, 128, 256] {
        let k_in = synthetic_values(2 * KV_HEADS * dim, 13, 7, 29, 14.0);
        let v_in = synthetic_values(2 * KV_HEADS * dim, 17, 5, 31, 15.0);
        let q_host = synthetic_values(HEADS * dim, 11, 3, 23, 11.0);
        let bytes = KV_HEADS * BLOCK_CAP * nvfp4_reference::row_bytes(dim);
        let keys = device.zeros::<u8>(bytes).expect("k4");
        let values = device.zeros::<u8>(bytes).expect("v4");
        verify_cache_ops(
            &device,
            KvCache {
                buffers: KvBuffers::NvFp4 {
                    keys: keys.buffer().nvfp4_kv(),
                    values: values.buffer().nvfp4_kv(),
                },
                groups: KV_HEADS,
                dim,
                scales: [NVFP4_GLOBAL, NVFP4_GLOBAL],
            },
            (&k_in, &v_in, &q_host),
            [HEADS, KV_HEADS, dim],
            TOL_NVFP4,
        );
    }
}

fn verify_decode_verify(
    device: &Device,
    cache: KvCache<'_>,
    page_table: &Allocation<i32>,
    got_pref: &[f32],
    dplan: DecodePlan,
) {
    let attn = &*kernels(0).attention;
    let v_queries = [
        device
            .upload(vec![0.5f32; dplan.heads * dplan.dim])
            .expect("vq0"),
        device
            .upload(vec![0.5f32; dplan.heads * dplan.dim])
            .expect("vq1"),
        device
            .upload(vec![0.5f32; dplan.heads * dplan.dim])
            .expect("vq2"),
    ];
    let v_outs = [
        device.zeros::<f32>(dplan.heads * dplan.dim).expect("vo0"),
        device.zeros::<f32>(dplan.heads * dplan.dim).expect("vo1"),
        device.zeros::<f32>(dplan.heads * dplan.dim).expect("vo2"),
    ];
    let v_metas = [
        device.upload(vec![0, 0, 0, 0]).expect("vm0"),
        device.upload(vec![0, 0, 1, 0]).expect("vm1"),
        device.upload(vec![0, 0, -1, 0]).expect("vm2"),
    ];
    let v_blocks = dplan.kv_heads * STACKED_ROWS;
    let ver_num = device.zeros::<f32>(v_blocks * dplan.dim).expect("vn");
    let ver_max = device.zeros::<f32>(v_blocks).expect("vx");
    let ver_den = device.zeros::<f32>(v_blocks).expect("vs");
    run_graph(device, |rec| {
        attn.decode_verify(
            rec,
            SplitDecodePlan {
                decode: dplan,
                parts: 1,
                groups: Some(dplan.kv_heads),
            },
            Partials {
                numerator: ver_num.buffer(),
                maxima: ver_max.buffer(),
                sums: ver_den.buffer(),
            },
            VerifyDecodeBuffers {
                outputs: [v_outs[0].buffer(), v_outs[1].buffer(), v_outs[2].buffer()],
                queries: [
                    v_queries[0].buffer(),
                    v_queries[1].buffer(),
                    v_queries[2].buffer(),
                ],
                metadata: [
                    v_metas[0].buffer(),
                    v_metas[1].buffer(),
                    v_metas[2].buffer(),
                ],
                cache,
                table: page_table.buffer(),
            },
        )
    })
    .expect("verify");
    let stride = dplan.heads * dplan.dim;
    assert_close(
        &device.read(&v_outs[0]).expect("vo0"),
        &got_pref[0..stride],
        TOL_F32,
        "ver0",
    );
    assert_close(
        &device.read(&v_outs[1]).expect("vo1"),
        &got_pref[stride..2 * stride],
        TOL_F32,
        "ver1",
    );
    assert_eq!(device.read(&v_outs[2]).expect("vo2"), vec![0.0f32; stride]);
}

fn verify_decode_lanes(
    device: &Device,
    cache: KvCache<'_>,
    [key_rows, val_rows, query_dev]: [&Allocation<f32>; 3],
    page_table: &Allocation<i32>,
    got_pref: &[f32],
    dplan: DecodePlan,
) {
    let attn = &*kernels(0).attention;
    let stride = dplan.heads * dplan.dim;
    let lane_meta = device.upload(vec![0, 0, 0, 0, 0, 0, 1, 0]).expect("lmeta");
    let l_blocks = 2 * dplan.kv_heads * GROUPED_ROWS;
    let lane_num = device.zeros::<f32>(l_blocks * dplan.dim).expect("ln");
    let lane_max = device.zeros::<f32>(l_blocks).expect("lx");
    let lane_den = device.zeros::<f32>(l_blocks).expect("ls");
    let lane_out = device.zeros::<f32>(2 * stride).expect("lout");
    run_graph(device, |rec| {
        attn.append_lanes(
            rec,
            LanesAppendPlan {
                kv_heads: dplan.kv_heads,
                lanes: 2,
                per_lane: false,
                table_rows: 1,
                table_group: 2,
            },
            AppendBuffers {
                cache,
                keys: key_rows.buffer(),
                values: val_rows.buffer(),
                metadata: lane_meta.buffer(),
                table: page_table.buffer(),
            },
        )?;
        attn.decode_lanes(
            rec,
            LanesDecodePlan {
                decode: dplan,
                parts: 1,
                lanes: 2,
                per_lane: false,
                table_rows: 1,
                table_group: 2,
                stacked: false,
            },
            Partials {
                numerator: lane_num.buffer(),
                maxima: lane_max.buffer(),
                sums: lane_den.buffer(),
            },
            DecodeBuffers {
                output: lane_out.buffer(),
                query: query_dev.buffer(),
                cache,
                metadata: lane_meta.buffer(),
                table: page_table.buffer(),
            },
        )
    })
    .expect("lanes");
    assert_close(
        &device.read(&lane_out).expect("read lanes"),
        got_pref,
        TOL_F32,
        "lanes",
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_attention_prefill_lanes_and_verify() {
    const HEADS: usize = 2;
    const KV_HEADS: usize = 1;
    const DIM: usize = 8;
    const LANES: usize = 2;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let attn = &*kernels(0).attention;
    let key_cache = device.zeros::<f32>(KV_HEADS * BLOCK_CAP * DIM).expect("kc");
    let val_cache = device.zeros::<f32>(KV_HEADS * BLOCK_CAP * DIM).expect("vc");
    let k_rows = vec![1.0f32; LANES * KV_HEADS * DIM];
    let v_rows: Vec<f32> = (0..LANES * KV_HEADS * DIM)
        .map(|i| idx_f32(i % DIM) + 1.0)
        .collect();
    let key_rows = device.upload(k_rows).expect("kr");
    let val_rows = device.upload(v_rows).expect("vr");
    let meta_buf = device.upload(vec![0i32, 2, 0, 0]).expect("meta");
    let page_table = device.upload(vec![0i32]).expect("tbl");
    let query_dev = device.upload(vec![0.5f32; LANES * HEADS * DIM]).expect("q");
    let out_dev = device.zeros::<f32>(LANES * HEADS * DIM).expect("out");
    let tiled_dev = device.zeros::<f32>(LANES * HEADS * DIM).expect("tiled");
    let cache = KvCache {
        buffers: KvBuffers::F32 {
            keys: key_cache.buffer(),
            values: val_cache.buffer(),
        },
        groups: KV_HEADS,
        dim: DIM,
        scales: [1.0, 1.0],
    };
    let dplan = DecodePlan {
        heads: HEADS,
        kv_heads: KV_HEADS,
        dim: DIM,
        window: 0,
        block: BLOCK_CAP,
    };
    run_graph(&device, |rec| {
        attn.append_prefill(
            rec,
            PrefillAppendPlan {
                lanes: LANES,
                rows: BLOCK_CAP,
                block: BLOCK_CAP,
            },
            AppendBuffers {
                cache,
                keys: key_rows.buffer(),
                values: val_rows.buffer(),
                metadata: meta_buf.buffer(),
                table: page_table.buffer(),
            },
        )?;
        attn.decode_prefill(
            rec,
            PrefillDecodePlan {
                decode: dplan,
                lanes: LANES,
            },
            DecodeBuffers {
                output: out_dev.buffer(),
                query: query_dev.buffer(),
                cache,
                metadata: meta_buf.buffer(),
                table: page_table.buffer(),
            },
        )?;
        attn.decode_prefill_tiled(
            rec,
            PrefillDecodePlan {
                decode: dplan,
                lanes: LANES,
            },
            LANES,
            DecodeBuffers {
                output: tiled_dev.buffer(),
                query: query_dev.buffer(),
                cache,
                metadata: meta_buf.buffer(),
                table: page_table.buffer(),
            },
        )
    })
    .expect("prefill");
    let got_pref = device.read(&out_dev).expect("read pref");
    assert_close(
        &got_pref,
        &device.read(&tiled_dev).expect("read tiled"),
        TOL_F32,
        "prefill_tiled",
    );
    verify_decode_verify(&device, cache, &page_table, &got_pref, dplan);
    verify_decode_lanes(
        &device,
        cache,
        [&key_rows, &val_rows, &query_dev],
        &page_table,
        &got_pref,
        dplan,
    );
}

fn verify_dense_sdpa(device: &Device, heads: usize, kv_heads: usize, dim: usize) {
    let attn = &*kernels(0).attention;
    let q_dense = vec![1.0f32; 2 * heads * dim];
    let k_dense = vec![0.5f32; 2 * kv_heads * dim];
    let mut v_dense = vec![0.0f32; 2 * kv_heads * dim];
    v_dense[0..dim].fill(1.0);
    v_dense[dim..2 * dim].fill(3.0);
    let queries_dev = device.upload(q_dense).expect("qd");
    let keys_dev = device.upload(k_dense).expect("kd");
    let vals_dev = device.upload(v_dense).expect("vd");
    let out_dev = device.zeros::<f32>(2 * heads * dim).expect("od");
    run_graph(device, |rec| {
        attn.dense(
            rec,
            DensePlan {
                head_width: dim,
                online: true,
                tiles: [1, 1, 1],
                group: heads / kv_heads,
                value_width: dim,
                mask: 1,
                query_rows: 2,
                key_rows: 2,
                tokens: 2,
                scale: 1.0 / idx_f32(dim).sqrt(),
                frame_tokens: 2,
                queries: 2,
                query_start: 0,
                left: 0,
                right: 0,
            },
            DenseBuffers {
                out: out_dev.buffer(),
                query: queries_dev.buffer(),
                key: keys_dev.buffer(),
                value: vals_dev.buffer(),
            },
        )
    })
    .expect("dense");
    let got_d = device.read(&out_dev).expect("read dense");
    assert_close(&got_d[0..heads * dim], &[1.0f32; 16], TOL_F32, "dense_row0");
    assert_close(&got_d[heads * dim..], &[2.0f32; 16], TOL_F32, "dense_row1");
}

/// The cache encodings the paged decode tests cover.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PageKind {
    Bf16,
    Fp8,
    NvFp4,
}

impl PageKind {
    /// The per-tensor scale tests store this encoding under.
    const fn global(self) -> f32 {
        match self {
            Self::Bf16 => 1.0,
            Self::Fp8 => 0.25,
            Self::NvFp4 => NVFP4_GLOBAL,
        }
    }
}

/// Key and value pages of one encoding, `[heads, rows, row]` each.
enum TestPages {
    Bf16([Allocation<bf16>; 2]),
    Fp8([Allocation<f8e4m3fn>; 2]),
    NvFp4([Allocation<u8>; 2]),
}

impl TestPages {
    fn zeros(device: &Device, kind: PageKind, [heads, rows, dim]: [usize; 3]) -> Self {
        let elements = heads * rows * dim;
        match kind {
            PageKind::Bf16 => Self::Bf16([0, 1].map(|_| device.zeros(elements).expect("pages"))),
            PageKind::Fp8 => Self::Fp8([0, 1].map(|_| device.zeros(elements).expect("pages"))),
            PageKind::NvFp4 => Self::NvFp4([0, 1].map(|_| {
                device
                    .zeros(heads * rows * nvfp4_reference::row_bytes(dim))
                    .expect("pages")
            })),
        }
    }

    /// Pages holding `rows`, laid out `[position, kv_heads, dim]`, at their positions; `None`
    /// for FP8, which no test uploads.
    fn upload(
        device: &Device,
        kind: PageKind,
        (k_rows, v_rows): (&[f32], &[f32]),
        [kv_heads, capacity, dim]: [usize; 3],
    ) -> Option<Self> {
        let row_len = match kind {
            PageKind::Bf16 => dim,
            PageKind::NvFp4 => nvfp4_reference::row_bytes(dim),
            PageKind::Fp8 => return None,
        };
        let layout = |rows: &[f32]| {
            let mut bf16_pages = vec![bf16::from_f32(0.0); kv_heads * capacity * row_len];
            let mut nvfp4_pages = vec![0u8; kv_heads * capacity * row_len];
            for (index, row) in rows.chunks_exact(dim).enumerate() {
                let (pos, kv) = (index / kv_heads, index % kv_heads);
                let at = (kv * capacity + pos) * row_len..(kv * capacity + pos + 1) * row_len;
                if kind == PageKind::NvFp4 {
                    nvfp4_pages[at]
                        .copy_from_slice(&nvfp4_reference::encode_row(row, NVFP4_GLOBAL));
                } else {
                    for (slot, &value) in bf16_pages[at].iter_mut().zip(row) {
                        *slot = bf16::from_f32(value);
                    }
                }
            }
            (bf16_pages, nvfp4_pages)
        };
        let ((k_bf16, k_nvfp4), (v_bf16, v_nvfp4)) = (layout(k_rows), layout(v_rows));
        Some(if kind == PageKind::NvFp4 {
            Self::NvFp4([k_nvfp4, v_nvfp4].map(|pages| device.upload(pages).expect("pages")))
        } else {
            Self::Bf16([k_bf16, v_bf16].map(|pages| device.upload(pages).expect("pages")))
        })
    }

    fn buffers(&self) -> KvBuffers<'_> {
        match self {
            Self::Bf16([keys, values]) => KvBuffers::Bf16 {
                keys: keys.operand(),
                values: values.operand(),
            },
            Self::Fp8([keys, values]) => KvBuffers::Fp8 {
                keys: keys.operand(),
                values: values.operand(),
            },
            Self::NvFp4([keys, values]) => KvBuffers::NvFp4 {
                keys: keys.buffer().nvfp4_kv(),
                values: values.buffer().nvfp4_kv(),
            },
        }
    }
}

/// Check that `pages` hold the reference NVFP4 encoding of `rows`, laid out
/// `[position, kv_heads, dim]` (keys, then values) and appended through the page `table` of `block` rows.
fn assert_nvfp4_pages(
    device: &Device,
    pages: &TestPages,
    rows: [&[f32]; 2],
    (table, block, capacity): (&[usize], usize, usize),
    [kv_heads, dim]: [usize; 2],
) {
    let TestPages::NvFp4(stored) = pages else {
        return;
    };
    let row_bytes = nvfp4_reference::row_bytes(dim);
    for (rows, stored) in rows.into_iter().zip(stored) {
        let bytes = device.read(stored).expect("read pages");
        for pos in 0..rows.len() / (kv_heads * dim) {
            let physical = table[pos / block] * block + pos % block;
            for kv in 0..kv_heads {
                let row = &rows[(pos * kv_heads + kv) * dim..][..dim];
                let at = (kv * capacity + physical) * row_bytes;
                assert_eq!(
                    &bytes[at..at + row_bytes],
                    nvfp4_reference::encode_row(row, NVFP4_GLOBAL).as_slice(),
                    "NVFP4 append bytes at position {pos}, head {kv}"
                );
            }
        }
    }
}

fn verify_pooled_slot(
    device: &Device,
    (heads, kv_heads, dim): (usize, usize, usize),
    kind: PageKind,
) {
    let attn = &*kernels(0).attention;
    let (cols, fields, tbl_slots) = (16, 4, 4);
    let ctrl_dev = device.zeros::<i32>(6 * cols).expect("ctrl");
    let t0 = device.zeros::<i32>(tbl_slots).expect("t0");
    let t1 = device.zeros::<i32>(tbl_slots).expect("t1");
    let t2 = device.zeros::<i32>(tbl_slots).expect("t2");
    let t3 = device.zeros::<i32>(tbl_slots).expect("t3");
    let global = kind.global();
    let hdr_bits = i32::from_ne_bytes(global.to_ne_bytes());
    let hdr_dev = device.upload(vec![hdr_bits, hdr_bits, 4]).expect("hdr");
    let mut meta = vec![-1i32; VERIFY_LANES * fields];
    meta[2] = 0;
    meta[fields + 2] = 1;
    let meta_dev = device.upload(meta).expect("pmeta");
    let pages = TestPages::zeros(device, kind, [kv_heads, BLOCK_CAP, dim]);
    let kv = pages.buffers();
    let k_rows = device
        .upload(vec![1.0f32; VERIFY_LANES * kv_heads * dim])
        .expect("pkr");
    let mut pv_vals = vec![2.0f32; VERIFY_LANES * kv_heads * dim];
    pv_vals[kv_heads * dim..2 * kv_heads * dim].fill(4.0);
    let v_rows = device.upload(pv_vals).expect("pvr");
    let q_dev = device
        .upload(vec![0.5f32; VERIFY_LANES * heads * dim])
        .expect("pq");
    let out_dev = device.zeros::<f32>(VERIFY_LANES * heads * dim).expect("po");
    let p_blocks = kv_heads * STACKED_ROWS;
    let num_part = device.zeros::<f32>(p_blocks * dim).expect("pnum");
    let max_part = device.zeros::<f32>(p_blocks).expect("pmax");
    let den_part = device.zeros::<f32>(p_blocks).expect("psum");

    let pooled_plan = PooledPlan {
        heads,
        kv_heads,
        dim,
        parts: 1,
        columns: cols,
        fields,
        full_batch: 1,
        first: 0,
        batch: 1,
    };
    run_graph(device, |rec| {
        attn.append_pooled(
            rec,
            pooled_plan,
            PooledAppendBuffers {
                control: ctrl_dev.buffer(),
                tables: [t0.buffer(), t1.buffer(), t2.buffer(), t3.buffer()],
                header: hdr_dev.buffer(),
                metadata: meta_dev.buffer(),
                kv,
                key_rows: k_rows.buffer(),
                value_rows: v_rows.buffer(),
            },
        )?;
        attn.decode_pooled(
            rec,
            pooled_plan,
            PooledDecodeBuffers {
                output: out_dev.buffer(),
                partials: Partials {
                    numerator: num_part.buffer(),
                    maxima: max_part.buffer(),
                    sums: den_part.buffer(),
                },
                queries: q_dev.buffer(),
                kv,
                control: ctrl_dev.buffer(),
            },
        )
    })
    .expect("pooled");
    let got_po = device.read(&out_dev).expect("read po");
    let row_elems = heads * dim;
    // Uniform keys weigh every visible position alike: lane 0 sees V = 2, lane 1 averages 2
    // and 4, each as the cache stores them.
    let stored = |value: f32| quantize_rows_ref(kv, &vec![value; dim], dim, global)[0];
    let (two, four) = (stored(2.0), stored(4.0));
    assert_close(
        &got_po[0..row_elems],
        &vec![two; row_elems],
        TOL_FP8,
        "pooled_l0",
    );
    assert_close(
        &got_po[row_elems..2 * row_elems],
        &vec![f32::midpoint(two, four); row_elems],
        TOL_FP8,
        "pooled_l1",
    );
    assert_eq!(&got_po[2 * row_elems..], &vec![0.0f32; row_elems]);
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_attention_dense_and_pooled() {
    const HEADS: usize = 2;
    const KV_HEADS: usize = 1;
    const DIM: usize = 8;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    verify_dense_sdpa(&device, HEADS, KV_HEADS, DIM);
    verify_pooled_slot(&device, (HEADS, KV_HEADS, DIM), PageKind::Fp8);
    verify_pooled_slot(
        &device,
        (HEADS, KV_HEADS, NVFP4_POOLED_DIM),
        PageKind::NvFp4,
    );
}

/// The smallest head the pooled NVFP4 test exercises: whole scale blocks per control tile.
const NVFP4_POOLED_DIM: usize = 64;

#[test]
fn split_partial_launch_geometry_shares_verify_candidates_within_warp_budget() {
    use crate::aot::attention::{
        split_partial_launch, split_partial_launch_bf16, split_partial_launch_geometry,
    };

    assert_eq!(
        split_partial_launch_geometry(8, 2, 60, false, 3).expect("gqa4 60 lanes"),
        (40, 384)
    );
    assert_eq!(
        split_partial_launch_geometry(8, 2, 3, false, 3).expect("gqa4 3 lanes"),
        (2, 384)
    );
    assert_eq!(
        split_partial_launch_geometry(16, 2, 12, false, 3).expect("gqa8 12 lanes"),
        (24, 256)
    );
    assert_eq!(
        split_partial_launch_geometry(8, 2, 4, true, 1).expect("per_lane 4 lanes"),
        (8, 128)
    );
    let plan = |heads, kv_heads, dim, block| DecodePlan {
        heads,
        kv_heads,
        dim,
        window: 0,
        block,
    };
    // A block smaller than the unit the fast kernel resolves a page for.
    assert_eq!(
        split_partial_launch(plan(16, 8, 128, 8), 1, false, 1).expect("short blocks"),
        ("attn_split_partial", 8, 64)
    );
    assert_eq!(
        split_partial_launch(plan(16, 8, 128, 64), 1, false, 1).expect("fast split gqa2 d128"),
        ("attn_split_partial_fast_d128", 8, 128)
    );
    assert_eq!(
        split_partial_launch(plan(8, 2, 256, 64), 1, false, 1).expect("fast split gqa4 d256"),
        ("attn_split_partial_fast_d256", 2, 128)
    );
    assert_eq!(
        split_partial_launch(plan(16, 2, 128, 64), 1, false, 1)
            .expect("gqa8 falls back to general"),
        ("attn_split_partial", 2, 256)
    );
    assert_eq!(
        split_partial_launch_bf16(plan(16, 8, 128, 64), 1, false, 1)
            .expect("fast bf16 split gqa2 d128"),
        ("attn_split_partial_fast_d128_bf16", 8, 128)
    );
    assert_eq!(
        split_partial_launch_bf16(plan(8, 2, 256, 64), 1, false, 1)
            .expect("fast bf16 split gqa4 d256"),
        ("attn_split_partial_fast_d256_bf16", 2, 128)
    );
    assert_eq!(
        split_partial_launch_bf16(plan(16, 2, 128, 64), 1, false, 1)
            .expect("bf16 gqa8 falls back to general"),
        ("attn_split_partial_bf16", 2, 256)
    );
}

/// Windowed GQA attention over `k_rows`/`v_rows` as the cache stores them.
fn scalar_split_decode_ref(
    (q_host, k_rows, v_rows): (&[f32], &[f32], &[f32]),
    (heads, kv_heads, dim, seq_len, window): (usize, usize, usize, usize, i32),
) -> Vec<f32> {
    let group = heads / kv_heads;
    let start = usize::try_from(window)
        .ok()
        .filter(|&w| w > 0 && seq_len > w)
        .map_or(0, |w| seq_len - w);
    let scale = 1.0 / idx_f32(dim).sqrt();
    let mut want = vec![0.0f32; heads * dim];
    for head in 0..heads {
        let kv = head / group;
        let q_vec = &q_host[head * dim..(head + 1) * dim];
        let mut scores = Vec::with_capacity(seq_len - start);
        for pos in start..seq_len {
            let mut dot = 0.0f32;
            let k_off = (pos * kv_heads + kv) * dim;
            for c in 0..dim {
                dot = q_vec[c].mul_add(k_rows[k_off + c], dot);
            }
            scores.push(dot * scale);
        }
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let denom: f32 = weights.iter().sum();
        for col in 0..dim {
            let mut acc = 0.0f32;
            for (step, pos) in (start..seq_len).enumerate() {
                let v_off = (pos * kv_heads + kv) * dim + col;
                acc = weights[step].mul_add(v_rows[v_off], acc);
            }
            want[head * dim + col] = acc / denom;
        }
    }
    want
}

fn run_fast_split_decode_case(
    device: &Device,
    attn: &dyn Attention,
    (heads, kv_heads, dim, window, kind): (usize, usize, usize, i32, PageKind),
) {
    const SEQ_LEN: usize = 53; // Spans multiple 16-token blocks plus a partial tail block.
    const PAGES: usize = 4;
    const PAGE_CAP: usize = 16;
    const PARTS: usize = 8;

    let cap = PAGES * PAGE_CAP;
    let k_rows = synthetic_values(SEQ_LEN * kv_heads * dim, 13, 7, 29, 14.0);
    let v_rows = synthetic_values(SEQ_LEN * kv_heads * dim, 17, 5, 31, 15.0);
    let q_host = synthetic_values(heads * dim, 11, 3, 23, 11.0);
    let key_rows = device.upload(k_rows.clone()).expect("kr");
    let val_rows = device.upload(v_rows.clone()).expect("vr");
    let q_dev = device.upload(q_host.clone()).expect("q");
    let out_dev = device.zeros::<f32>(heads * dim).expect("out");
    let page_table = device.upload(vec![2i32, 0, 3, 1]).expect("tbl");
    let meta = device
        .upload(vec![0i32, i32::try_from(SEQ_LEN).expect("seq"), 0i32, 0i32])
        .expect("pm");
    let dec_meta = device
        .upload(vec![0i32, 1, i32::try_from(SEQ_LEN - 1).expect("pos"), 0])
        .expect("dm");
    let p_blocks = kv_heads * PARTS * GROUPED_ROWS;
    let p_num = device.zeros::<f32>(p_blocks * dim).expect("pnum");
    let p_max = device.zeros::<f32>(p_blocks).expect("pmax");
    let p_den = device.zeros::<f32>(p_blocks).expect("pden");

    let pages = TestPages::zeros(device, kind, [kv_heads, cap, dim]);
    let (buffers, scales) = (pages.buffers(), [kind.global(); 2]);
    let cache = KvCache {
        buffers,
        groups: kv_heads,
        dim,
        scales,
    };
    let dplan = DecodePlan {
        heads,
        kv_heads,
        dim,
        window,
        block: PAGE_CAP,
    };
    run_graph(device, |rec| {
        attn.append_prefill(
            rec,
            PrefillAppendPlan {
                lanes: SEQ_LEN,
                rows: cap,
                block: PAGE_CAP,
            },
            AppendBuffers {
                cache,
                keys: key_rows.buffer(),
                values: val_rows.buffer(),
                metadata: meta.buffer(),
                table: page_table.buffer(),
            },
        )?;
        attn.decode_split(
            rec,
            SplitDecodePlan {
                decode: dplan,
                parts: PARTS,
                groups: Some(kv_heads),
            },
            Partials {
                numerator: p_num.buffer(),
                maxima: p_max.buffer(),
                sums: p_den.buffer(),
            },
            DecodeBuffers {
                output: out_dev.buffer(),
                query: q_dev.buffer(),
                cache,
                metadata: dec_meta.buffer(),
                table: page_table.buffer(),
            },
        )
    })
    .expect("fast split decode");

    assert_nvfp4_pages(
        device,
        &pages,
        [&k_rows, &v_rows],
        (&[2, 0, 3, 1], PAGE_CAP, cap),
        [kv_heads, dim],
    );
    let got = device.read(&out_dev).expect("read out");
    let want = scalar_split_decode_ref(
        (
            &q_host,
            &quantize_rows_ref(buffers, &k_rows, dim, scales[0]),
            &quantize_rows_ref(buffers, &v_rows, dim, scales[1]),
        ),
        (heads, kv_heads, dim, SEQ_LEN, window),
    );
    let tol = match kind {
        PageKind::Bf16 => TOL_HALF,
        PageKind::Fp8 | PageKind::NvFp4 => 2e-3,
    };
    assert_close(&got, &want, tol, "fast_split");
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn split_partial_fast_d128_and_d256_match_scalar_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let family = kernels(0);
    let attn = family.attention.as_ref();
    for case in [
        (16, 8, 128, 0, PageKind::Bf16),
        (8, 2, 128, 29, PageKind::Fp8),
        (8, 2, 256, 0, PageKind::Bf16),
        (4, 4, 256, 35, PageKind::Fp8),
        (8, 2, 128, 29, PageKind::NvFp4),
        (6, 1, 256, 0, PageKind::NvFp4),
    ] {
        run_fast_split_decode_case(&device, attn, case);
    }
}

fn synthetic_values(len: usize, mul: usize, add: usize, period: usize, center: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (idx_f32((i * mul + add) % period) - center) * 0.05)
        .collect()
}

fn assert_bf16_verify_slots(
    got: &[f32],
    (k_host, v_host, q_host): (&[f32], &[f32], &[f32]),
    (heads, kv_heads, dim): (usize, usize, usize),
    slot_positions: &[(usize, usize)],
) {
    let row_elems = heads * dim;
    for &(slot, positions) in slot_positions {
        let mut hist_k = vec![0.0f32; kv_heads * BLOCK_CAP * dim];
        let mut hist_v = vec![0.0f32; kv_heads * BLOCK_CAP * dim];
        for pos in 0..positions {
            let lane = slot * VERIFY_LANES + pos;
            for kv in 0..kv_heads {
                let src = (lane * kv_heads + kv) * dim;
                let dst = (kv * BLOCK_CAP + pos) * dim;
                for col in 0..dim {
                    hist_k[dst + col] = bf16::from_f32(k_host[src + col]).to_f32();
                    hist_v[dst + col] = bf16::from_f32(v_host[src + col]).to_f32();
                }
            }
        }
        for pos in 0..VERIFY_LANES {
            let lane = slot * VERIFY_LANES + pos;
            let slice = &got[lane * row_elems..(lane + 1) * row_elems];
            if pos >= positions {
                assert_close(slice, &vec![0.0f32; row_elems], TOL_HALF, "bf16 inactive");
            } else {
                let want = scalar_gqa_ref(
                    &q_host[lane * row_elems..(lane + 1) * row_elems],
                    &hist_k,
                    &hist_v,
                    [heads, kv_heads, dim],
                    [0, pos],
                );
                assert_close(slice, &want, TOL_HALF, "bf16 verify lane");
            }
        }
    }
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn lanes_bf16_verify_gqa4_dim256_matches_scalar_reference() {
    const HEADS: usize = 8;
    const KV_HEADS: usize = 2;
    const DIM: usize = 256;
    const SLOTS: usize = 2;
    const LANES: usize = SLOTS * VERIFY_LANES;
    const PAGES: usize = 2;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let attn = &*kernels(0).attention;
    let pages = || {
        let elements = KV_HEADS * PAGES * BLOCK_CAP * DIM;
        device.zeros::<bf16>(elements).expect("KV pages")
    };
    let (key_cache, val_cache) = (pages(), pages());
    let cache = KvCache {
        buffers: KvBuffers::Bf16 {
            keys: key_cache.operand(),
            values: val_cache.operand(),
        },
        scales: [1.0, 1.0],
        groups: KV_HEADS,
        dim: DIM,
    };
    let k_host = synthetic_values(LANES * KV_HEADS * DIM, 7, 3, 19, 9.0);
    let v_host = synthetic_values(LANES * KV_HEADS * DIM, 11, 5, 23, 11.0);
    let q_host = synthetic_values(LANES * HEADS * DIM, 5, 1, 17, 8.0);
    let key_rows = device.upload(k_host.clone()).expect("bkr");
    let val_rows = device.upload(v_host.clone()).expect("bvr");
    let query_dev = device.upload(q_host.clone()).expect("bq");
    // Slot 0 uses physical page 0 for positions 0, 1, 2; slot 1 uses page 1 for pos 0, 1 and -1.
    let meta = vec![
        0, 0, 0, 0, // slot 0 lane 0 -> pos 0
        0, 0, 1, 0, // slot 0 lane 1 -> pos 1
        0, 0, 2, 0, // slot 0 lane 2 -> pos 2
        0, 0, 0, 0, // slot 1 lane 0 -> pos 0
        0, 0, 1, 0, // slot 1 lane 1 -> pos 1
        0, 0, -1, 0, // slot 1 lane 2 -> inactive
    ];
    let lane_meta = device.upload(meta).expect("bmeta");
    let page_table = device.upload(vec![0i32, 1i32]).expect("btable");
    let blocks = LANES * KV_HEADS * GROUPED_ROWS;
    let lane_num = device.zeros::<f32>(blocks * DIM).expect("bnum");
    let lane_max = device.zeros::<f32>(blocks).expect("bmax");
    let lane_den = device.zeros::<f32>(blocks).expect("bden");
    let lane_out = device.zeros::<f32>(LANES * HEADS * DIM).expect("bout");
    run_graph(&device, |rec| {
        attn.append_lanes(
            rec,
            LanesAppendPlan {
                kv_heads: KV_HEADS,
                lanes: LANES,
                per_lane: false,
                table_rows: SLOTS,
                table_group: VERIFY_LANES,
            },
            AppendBuffers {
                cache,
                keys: key_rows.buffer(),
                values: val_rows.buffer(),
                metadata: lane_meta.buffer(),
                table: page_table.buffer(),
            },
        )?;
        attn.decode_lanes(
            rec,
            LanesDecodePlan {
                decode: DecodePlan {
                    heads: HEADS,
                    kv_heads: KV_HEADS,
                    dim: DIM,
                    window: 0,
                    block: BLOCK_CAP,
                },
                parts: 1,
                lanes: LANES,
                per_lane: false,
                table_rows: SLOTS,
                table_group: VERIFY_LANES,
                stacked: false,
            },
            Partials {
                numerator: lane_num.buffer(),
                maxima: lane_max.buffer(),
                sums: lane_den.buffer(),
            },
            DecodeBuffers {
                output: lane_out.buffer(),
                query: query_dev.buffer(),
                cache,
                metadata: lane_meta.buffer(),
                table: page_table.buffer(),
            },
        )
    })
    .expect("bf16 verify lanes");

    let got = device.read(&lane_out).expect("read bf16 lanes");
    assert_bf16_verify_slots(
        &got,
        (&k_host, &v_host, &q_host),
        (HEADS, KV_HEADS, DIM),
        &[(0, 3), (1, 2)],
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_bf16_append_prefill_writes_bf16_cache() {
    const KV_HEADS: usize = 2;
    const DIM: usize = 8;
    const LANES: usize = 2;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let attn = &*kernels(0).attention;
    let capacity = 2 * BLOCK_CAP;
    let key_cache = device.zeros::<bf16>(KV_HEADS * capacity * DIM).expect("kb");
    let val_cache = device.zeros::<bf16>(KV_HEADS * capacity * DIM).expect("vb");
    let k_in: Vec<bf16> = (0..LANES * KV_HEADS * DIM)
        .map(|i| bf16::from_f32(idx_f32(i).mul_add(0.25, -1.0)))
        .collect();
    let v_in: Vec<bf16> = (0..LANES * KV_HEADS * DIM)
        .map(|i| bf16::from_f32(idx_f32(i).mul_add(0.125, 0.5)))
        .collect();
    let d_k = device.upload(k_in.clone()).expect("ki");
    let d_v = device.upload(v_in.clone()).expect("vi");
    let meta = device.upload(vec![0i32, 1, 0, 0]).expect("meta");
    let table = device.upload(vec![0i32]).expect("table");
    let cache = KvCache {
        buffers: KvBuffers::Bf16 {
            keys: key_cache.bf16_buffer(),
            values: val_cache.bf16_buffer(),
        },
        groups: KV_HEADS,
        dim: DIM,
        scales: [1.0, 1.0],
    };
    run_graph(&device, |rec| {
        attn.append_prefill_bf16(
            rec,
            PrefillAppendPlan {
                lanes: LANES,
                rows: capacity,
                block: BLOCK_CAP,
            },
            AppendBf16Buffers {
                cache,
                keys: d_k.bf16_buffer(),
                values: d_v.bf16_buffer(),
                metadata: meta.buffer(),
                table: table.buffer(),
            },
        )
    })
    .expect("bf16 append");
    let got_keys = device.read(&key_cache).expect("read keys");
    let got_vals = device.read(&val_cache).expect("read vals");
    for kv in 0..KV_HEADS {
        for col in 0..DIM {
            assert_eq!(got_keys[kv * capacity * DIM + col], k_in[kv * DIM + col]);
            assert_eq!(got_vals[kv * capacity * DIM + col], v_in[kv * DIM + col]);
        }
    }
    for kv in 0..KV_HEADS {
        assert!(
            got_keys[kv * capacity * DIM + DIM..(kv + 1) * capacity * DIM]
                .iter()
                .all(|v| *v == bf16::from_f32(0.0))
        );
    }

    let negative = device.upload(vec![-1i32, 1, 0, 0]).expect("negative meta");
    let zero_keys = device.zeros::<bf16>(KV_HEADS * capacity * DIM).expect("zk");
    let zero_vals = device.zeros::<bf16>(KV_HEADS * capacity * DIM).expect("zv");
    let zero_cache = KvCache {
        buffers: KvBuffers::Bf16 {
            keys: zero_keys.bf16_buffer(),
            values: zero_vals.bf16_buffer(),
        },
        groups: KV_HEADS,
        dim: DIM,
        scales: [1.0, 1.0],
    };
    run_graph(&device, |rec| {
        attn.append_prefill_bf16(
            rec,
            PrefillAppendPlan {
                lanes: LANES,
                rows: capacity,
                block: BLOCK_CAP,
            },
            AppendBf16Buffers {
                cache: zero_cache,
                keys: d_k.bf16_buffer(),
                values: d_v.bf16_buffer(),
                metadata: negative.buffer(),
                table: table.buffer(),
            },
        )
    })
    .expect("negative position append");
    assert!(
        device
            .read(&zero_keys)
            .expect("read zero keys")
            .iter()
            .all(|v| *v == bf16::from_f32(0.0))
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_bf16_append_and_lanes_write_bf16_cache() {
    const KV_HEADS: usize = 2;
    const DIM: usize = 8;
    const CAPACITY: usize = 64;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let attn = &*kernels(0).attention;
    let k_in: Vec<bf16> = (0..KV_HEADS * DIM)
        .map(|i| bf16::from_f32(idx_f32(i).mul_add(0.25, -1.0)))
        .collect();
    let v_in: Vec<bf16> = (0..KV_HEADS * DIM)
        .map(|i| bf16::from_f32(idx_f32(i).mul_add(0.125, 0.5)))
        .collect();
    let d_k = device.upload(k_in.clone()).expect("k");
    let d_v = device.upload(v_in).expect("v");
    let table = device.upload(vec![0i32]).expect("table");

    let kv = device.zeros::<bf16>(KV_HEADS * CAPACITY * DIM).expect("kv");
    let vv = device.zeros::<bf16>(KV_HEADS * CAPACITY * DIM).expect("vv");
    let cache = KvCache {
        buffers: KvBuffers::Bf16 {
            keys: kv.bf16_buffer(),
            values: vv.bf16_buffer(),
        },
        groups: KV_HEADS,
        dim: DIM,
        scales: [1.0, 1.0],
    };
    let meta = device.upload(vec![0i32, 0, 5, 0]).expect("meta");
    run_graph(&device, |rec| {
        attn.append_bf16(
            rec,
            AppendBf16Buffers {
                cache,
                keys: d_k.bf16_buffer(),
                values: d_v.bf16_buffer(),
                metadata: meta.buffer(),
                table: table.buffer(),
            },
        )
    })
    .expect("append bf16");
    let keys = device.read(&kv).expect("read append keys");
    for head in 0..KV_HEADS {
        for col in 0..DIM {
            let idx = (head * CAPACITY + 5) * DIM + col;
            assert_eq!(keys[idx], k_in[head * DIM + col]);
        }
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_bf16_append_lanes_write_bf16_cache() {
    const KV_HEADS: usize = 2;
    const DIM: usize = 8;
    const CAPACITY: usize = 64;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let attn = &*kernels(0).attention;
    let table = device.upload(vec![0i32]).expect("table");
    let lk = device.zeros::<bf16>(KV_HEADS * CAPACITY * DIM).expect("lk");
    let lv = device.zeros::<bf16>(KV_HEADS * CAPACITY * DIM).expect("lv");
    let lanes_cache = KvCache {
        buffers: KvBuffers::Bf16 {
            keys: lk.bf16_buffer(),
            values: lv.bf16_buffer(),
        },
        groups: KV_HEADS,
        dim: DIM,
        scales: [1.0, 1.0],
    };
    let lane_meta = device
        .upload(vec![0i32, 0, 2, 0, 0, 0, 5, 0, 0, 0, -1, 0])
        .expect("lane meta");
    let lane_keys_host: Vec<bf16> = (0..3 * KV_HEADS * DIM)
        .map(|i| bf16::from_f32(idx_f32(i)))
        .collect();
    let lane_vals_host: Vec<bf16> = (0..3 * KV_HEADS * DIM)
        .map(|i| bf16::from_f32(idx_f32(i) + 1.0))
        .collect();
    let lane_keys = device.upload(lane_keys_host.clone()).expect("lane k");
    let lane_vals = device.upload(lane_vals_host.clone()).expect("lane v");
    run_graph(&device, |rec| {
        attn.append_lanes_bf16(
            rec,
            LanesAppendPlan {
                kv_heads: KV_HEADS,
                lanes: 3,
                per_lane: false,
                table_rows: 1,
                table_group: 3,
            },
            AppendBf16Buffers {
                cache: lanes_cache,
                keys: lane_keys.bf16_buffer(),
                values: lane_vals.bf16_buffer(),
                metadata: lane_meta.buffer(),
                table: table.buffer(),
            },
        )
    })
    .expect("append lanes bf16");
    let lane_out = device.read(&lk).expect("read lanes keys");
    let lane_vals_out = device.read(&lv).expect("read lanes vals");
    for lane in 0..2 {
        let position = [2usize, 5][lane];
        for head in 0..KV_HEADS {
            for col in 0..DIM {
                let src = (lane * KV_HEADS + head) * DIM + col;
                let dst = (head * CAPACITY + position) * DIM + col;
                assert_eq!(lane_out[dst], lane_keys_host[src]);
                assert_eq!(lane_vals_out[dst], lane_vals_host[src]);
            }
        }
    }
    for head in 0..KV_HEADS {
        for col in 0..DIM {
            assert_eq!(lane_out[(head * CAPACITY) * DIM + col], bf16::from_f32(0.0));
            assert_eq!(
                lane_out[(head * CAPACITY + 3) * DIM + col],
                bf16::from_f32(0.0)
            );
        }
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_bf16_decode_paged_matches_reference() {
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const DIM: usize = 8;
    const CAPACITY: usize = 32;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let attn = &*kernels(0).attention;
    let mut keys_host = vec![bf16::from_f32(0.0); KV_HEADS * CAPACITY * DIM];
    let mut vals_host = vec![bf16::from_f32(0.0); KV_HEADS * CAPACITY * DIM];
    for kv in 0..KV_HEADS {
        for col in 0..DIM {
            vals_host[(kv * CAPACITY) * DIM + col] =
                bf16::from_f32(idx_f32(kv * DIM + col).mul_add(0.25, 0.5));
            vals_host[(kv * CAPACITY + 1) * DIM + col] =
                bf16::from_f32(idx_f32(kv * DIM + col).mul_add(0.5, 1.0));
            keys_host[((kv * CAPACITY + 1) * DIM) + col] = bf16::from_f32(0.0);
        }
    }
    let keys = device.upload(keys_host).expect("keys");
    let vals = device.upload(vals_host).expect("vals");
    let cache = KvCache {
        buffers: KvBuffers::Bf16 {
            keys: keys.bf16_buffer(),
            values: vals.bf16_buffer(),
        },
        groups: KV_HEADS,
        dim: DIM,
        scales: [1.0, 1.0],
    };
    let q = device
        .upload(vec![bf16::from_f32(0.5); HEADS * DIM])
        .expect("q");
    let table = device.upload(vec![0i32]).expect("table");
    let single_meta = device.upload(vec![0i32, 0, 0, 0]).expect("single meta");
    let out = device.zeros::<bf16>(HEADS * DIM).expect("out");
    run_graph(&device, |rec| {
        attn.decode_bf16(
            rec,
            DecodePlan {
                heads: HEADS,
                kv_heads: KV_HEADS,
                dim: DIM,
                window: 0,
                block: BLOCK_CAP,
            },
            DecodeBf16Buffers {
                output: out.bf16_buffer(),
                query: q.bf16_buffer(),
                cache,
                metadata: single_meta.buffer(),
                table: table.buffer(),
            },
        )
    })
    .expect("bf16 decode");
    let got = device.read(&out).expect("read decode");
    for head in 0..HEADS {
        let kv = head / (HEADS / KV_HEADS);
        for col in 0..DIM {
            let want = bf16::from_f32(idx_f32(kv * DIM + col).mul_add(0.25, 0.5));
            assert_eq!(got[head * DIM + col], want);
        }
    }

    let prefill_meta = device.upload(vec![0i32, 1, 0, 0]).expect("prefill meta");
    let lanes = 2;
    let q_batch = device
        .upload(vec![bf16::from_f32(0.5); lanes * HEADS * DIM])
        .expect("qb");
    let out_batch = device.zeros::<bf16>(lanes * HEADS * DIM).expect("outb");
    run_graph(&device, |rec| {
        attn.decode_prefill_bf16(
            rec,
            PrefillDecodePlan {
                decode: DecodePlan {
                    heads: HEADS,
                    kv_heads: KV_HEADS,
                    dim: DIM,
                    window: 0,
                    block: BLOCK_CAP,
                },
                lanes,
            },
            DecodeBf16Buffers {
                output: out_batch.bf16_buffer(),
                query: q_batch.bf16_buffer(),
                cache,
                metadata: prefill_meta.buffer(),
                table: table.buffer(),
            },
        )
    })
    .expect("bf16 prefill decode");
    let got_batch = device.read(&out_batch).expect("read prefill decode");
    for index in 0..HEADS * DIM {
        assert_eq!(got_batch[index], got[index]);
    }
    assert!(
        got_batch[HEADS * DIM..]
            .iter()
            .all(|value| *value == bf16::from_f32(0.0))
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_bf16_split_decode_matches_reference() {
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const DIM: usize = 8;
    const CAPACITY: usize = 32;
    const PARTS: usize = 2;

    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let attn = &*kernels(0).attention;
    let mut vals_host = vec![bf16::from_f32(0.0); KV_HEADS * CAPACITY * DIM];
    for kv in 0..KV_HEADS {
        for col in 0..DIM {
            vals_host[(kv * CAPACITY) * DIM + col] =
                bf16::from_f32(idx_f32(kv * DIM + col).mul_add(0.25, 0.5));
        }
    }
    let keys = device
        .zeros::<bf16>(KV_HEADS * CAPACITY * DIM)
        .expect("keys");
    let vals = device.upload(vals_host).expect("vals");
    let cache = KvCache {
        buffers: KvBuffers::Bf16 {
            keys: keys.bf16_buffer(),
            values: vals.bf16_buffer(),
        },
        groups: KV_HEADS,
        dim: DIM,
        scales: [1.0, 1.0],
    };
    let q = device
        .upload(vec![bf16::from_f32(0.5); HEADS * DIM])
        .expect("q");
    let table = device.upload(vec![0i32]).expect("table");
    let meta = device.upload(vec![0i32, 0, 0, 0]).expect("meta");
    let out = device.zeros::<bf16>(HEADS * DIM).expect("out");
    let numerator = device.zeros::<f32>(HEADS * PARTS * DIM).expect("num");
    let maxima = device.zeros::<f32>(HEADS * PARTS).expect("max");
    let sums = device.zeros::<f32>(HEADS * PARTS).expect("sum");
    run_graph(&device, |rec| {
        attn.decode_split_bf16(
            rec,
            SplitDecodePlan {
                decode: DecodePlan {
                    heads: HEADS,
                    kv_heads: KV_HEADS,
                    dim: DIM,
                    window: 0,
                    block: BLOCK_CAP,
                },
                parts: PARTS,
                groups: None,
            },
            Partials {
                numerator: numerator.buffer(),
                maxima: maxima.buffer(),
                sums: sums.buffer(),
            },
            DecodeBf16Buffers {
                output: out.bf16_buffer(),
                query: q.bf16_buffer(),
                cache,
                metadata: meta.buffer(),
                table: table.buffer(),
            },
        )
    })
    .expect("bf16 split decode");
    let got = device.read(&out).expect("read split decode");
    for head in 0..HEADS {
        let kv = head / (HEADS / KV_HEADS);
        for col in 0..DIM {
            let want = bf16::from_f32(idx_f32(kv * DIM + col).mul_add(0.25, 0.5));
            assert_eq!(got[head * DIM + col], want);
        }
    }
}

fn check_fast_split_decode_bf16(
    device: &Device,
    (heads, kv_heads, dim): (usize, usize, usize),
    kind: PageKind,
) {
    const BLOCK_CAP: usize = 16;
    const BLOCKS: usize = 3;
    const PARTS: usize = 2;
    const SEQ_LEN: usize = 37;
    const CAPACITY: usize = BLOCKS * BLOCK_CAP;
    const FAST_SPLIT_BF16_TOL: f32 = 2e-2;
    let attn = &*kernels(0).attention;
    let q_f32: Vec<f32> = (0..heads * dim)
        .map(|i| {
            let raw = (idx_f32(i % 13) - 6.0) * 0.125;
            bf16::from_f32(raw).to_f32()
        })
        .collect();
    let q_bf16: Vec<bf16> = q_f32.iter().map(|&v| bf16::from_f32(v)).collect();
    let k_rows: Vec<f32> = (0..SEQ_LEN * kv_heads * dim)
        .map(|i| {
            let raw = (idx_f32(i % 17) - 8.0) * 0.0625;
            bf16::from_f32(raw).to_f32()
        })
        .collect();
    let v_rows: Vec<f32> = (0..SEQ_LEN * kv_heads * dim)
        .map(|i| {
            let raw = (idx_f32(i % 11) - 5.0) * 0.125;
            bf16::from_f32(raw).to_f32()
        })
        .collect();
    let pages = TestPages::upload(device, kind, (&k_rows, &v_rows), [kv_heads, CAPACITY, dim])
        .expect("BF16 or NVFP4 pages");
    let stored = |rows: &[f32]| quantize_rows_ref(pages.buffers(), rows, dim, kind.global());
    let (k_stored, v_stored) = (stored(&k_rows), stored(&v_rows));
    let (buffers, scales) = (pages.buffers(), [kind.global(); 2]);
    let d_q = device.upload(q_bf16).expect("q");
    let table = device.upload(vec![0i32, 1, 2]).expect("table");
    let pos_i32 = i32::try_from(SEQ_LEN - 1).expect("seq pos");
    let meta = device.upload(vec![0i32, 0, pos_i32, 0]).expect("meta");
    let d_out = device.zeros::<bf16>(heads * dim).expect("out");
    let d_numerator = device.zeros::<f32>(heads * PARTS * dim).expect("num");
    let d_max = device.zeros::<f32>(heads * PARTS).expect("max");
    let d_sums = device.zeros::<f32>(heads * PARTS).expect("sum");
    let cache = KvCache {
        buffers,
        groups: kv_heads,
        dim,
        scales,
    };
    run_graph(device, |rec| {
        attn.decode_split_bf16(
            rec,
            SplitDecodePlan {
                decode: DecodePlan {
                    heads,
                    kv_heads,
                    dim,
                    window: 0,
                    block: BLOCK_CAP,
                },
                parts: PARTS,
                groups: None,
            },
            Partials {
                numerator: d_numerator.buffer(),
                maxima: d_max.buffer(),
                sums: d_sums.buffer(),
            },
            DecodeBf16Buffers {
                output: d_out.bf16_buffer(),
                query: d_q.bf16_buffer(),
                cache,
                metadata: meta.buffer(),
                table: table.buffer(),
            },
        )
    })
    .expect("fast bf16 split decode");
    let got: Vec<f32> = device
        .read(&d_out)
        .expect("read out")
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    let want = scalar_split_decode_ref(
        (&q_f32, &k_stored, &v_stored),
        (heads, kv_heads, dim, SEQ_LEN, 0),
    );
    assert_close(&got, &want, FAST_SPLIT_BF16_TOL, "fast bf16 split decode");
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_fast_split_decode_bf16_matches_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    check_fast_split_decode_bf16(&device, (16, 8, 128), PageKind::Bf16);
    check_fast_split_decode_bf16(&device, (8, 2, 256), PageKind::Bf16);
    check_fast_split_decode_bf16(&device, (16, 8, 128), PageKind::NvFp4);
    check_fast_split_decode_bf16(&device, (8, 2, 256), PageKind::NvFp4);
}

#[derive(Clone, Copy)]
enum RaggedCacheKind {
    F32,
    Bf16,
    Fp8,
    NvFp4,
}

impl RaggedCacheKind {
    const fn scales(self) -> [f32; 2] {
        match self {
            Self::F32 | Self::Bf16 => [1.0, 1.0],
            Self::Fp8 => [0.25, 0.5],
            Self::NvFp4 => [NVFP4_GLOBAL, NVFP4_GLOBAL],
        }
    }

    const fn tol(self) -> f32 {
        match self {
            Self::Fp8 => TOL_FP8,
            Self::F32 | Self::Bf16 | Self::NvFp4 => 0.0,
        }
    }
}

const RAGGED_KV_HEADS: usize = 2;
const RAGGED_DIM: usize = 64;
const RAGGED_BLOCK: usize = 4;
const RAGGED_TABLE_ROWS: usize = 3;
const RAGGED_TABLE_COLS: usize = 2;
const RAGGED_PHYS_PAGES: usize = 6;
const RAGGED_CAPACITY: usize = RAGGED_PHYS_PAGES * RAGGED_BLOCK;
const RAGGED_ROWS: usize = 9;
const RAGGED_TOTAL_ELEMS: usize = RAGGED_KV_HEADS * RAGGED_CAPACITY * RAGGED_DIM;

struct RaggedAppendInputs {
    keys_f32: Allocation<f32>,
    values_f32: Allocation<f32>,
    keys_bf16: Allocation<bf16>,
    values_bf16: Allocation<bf16>,
    row_meta: Allocation<i32>,
    table: Allocation<i32>,
}

enum RaggedCacheReadback {
    Float { keys: Vec<f32>, values: Vec<f32> },
    NvFp4 { keys: Vec<u8>, values: Vec<u8> },
}

fn read_ragged_f32_or_bf16(
    device: &Device,
    kind: RaggedCacheKind,
    plan: RaggedAppendPlan,
    inputs: &RaggedAppendInputs,
    use_bf16_inputs: bool,
) -> RaggedCacheReadback {
    let attn = &*kernels(0).attention;
    let scales = kind.scales();
    if matches!(kind, RaggedCacheKind::F32) {
        let cache_k = device.zeros::<f32>(RAGGED_TOTAL_ELEMS).expect("ck");
        let cache_v = device.zeros::<f32>(RAGGED_TOTAL_ELEMS).expect("cv");
        let cache = KvCache {
            buffers: KvBuffers::F32 {
                keys: cache_k.buffer(),
                values: cache_v.buffer(),
            },
            groups: RAGGED_KV_HEADS,
            dim: RAGGED_DIM,
            scales,
        };
        run_ragged_append(device, attn, plan, cache, inputs, use_bf16_inputs);
        RaggedCacheReadback::Float {
            keys: device.read(&cache_k).expect("read ck"),
            values: device.read(&cache_v).expect("read cv"),
        }
    } else {
        let cache_k = device.zeros::<bf16>(RAGGED_TOTAL_ELEMS).expect("ck");
        let cache_v = device.zeros::<bf16>(RAGGED_TOTAL_ELEMS).expect("cv");
        let cache = KvCache {
            buffers: KvBuffers::Bf16 {
                keys: cache_k.bf16_buffer(),
                values: cache_v.bf16_buffer(),
            },
            groups: RAGGED_KV_HEADS,
            dim: RAGGED_DIM,
            scales,
        };
        run_ragged_append(device, attn, plan, cache, inputs, use_bf16_inputs);
        RaggedCacheReadback::Float {
            keys: device
                .read(&cache_k)
                .expect("read ck")
                .into_iter()
                .map(bf16::to_f32)
                .collect(),
            values: device
                .read(&cache_v)
                .expect("read cv")
                .into_iter()
                .map(bf16::to_f32)
                .collect(),
        }
    }
}

fn run_and_read_ragged_cache(
    device: &Device,
    kind: RaggedCacheKind,
    inputs: &RaggedAppendInputs,
    use_bf16_inputs: bool,
) -> RaggedCacheReadback {
    let attn = &*kernels(0).attention;
    let plan = RaggedAppendPlan {
        kv_heads: RAGGED_KV_HEADS,
        rows: RAGGED_ROWS,
        block: RAGGED_BLOCK,
        table_rows: RAGGED_TABLE_ROWS,
    };
    let scales = kind.scales();
    match kind {
        RaggedCacheKind::F32 | RaggedCacheKind::Bf16 => {
            read_ragged_f32_or_bf16(device, kind, plan, inputs, use_bf16_inputs)
        }
        RaggedCacheKind::Fp8 => {
            let cache_k = device.zeros::<f8e4m3fn>(RAGGED_TOTAL_ELEMS).expect("ck");
            let cache_v = device.zeros::<f8e4m3fn>(RAGGED_TOTAL_ELEMS).expect("cv");
            let cache = KvCache {
                buffers: KvBuffers::Fp8 {
                    keys: cache_k.operand(),
                    values: cache_v.operand(),
                },
                groups: RAGGED_KV_HEADS,
                dim: RAGGED_DIM,
                scales,
            };
            run_ragged_append(device, attn, plan, cache, inputs, use_bf16_inputs);
            RaggedCacheReadback::Float {
                keys: device
                    .read(&cache_k)
                    .expect("read ck")
                    .into_iter()
                    .map(|item| fp8_e4m3_bits_to_f32(item.to_bits()) * scales[0])
                    .collect(),
                values: device
                    .read(&cache_v)
                    .expect("read cv")
                    .into_iter()
                    .map(|item| fp8_e4m3_bits_to_f32(item.to_bits()) * scales[1])
                    .collect(),
            }
        }
        RaggedCacheKind::NvFp4 => {
            let total_bytes =
                RAGGED_KV_HEADS * RAGGED_CAPACITY * nvfp4_reference::row_bytes(RAGGED_DIM);
            let cache_k = device.zeros::<u8>(total_bytes).expect("ck");
            let cache_v = device.zeros::<u8>(total_bytes).expect("cv");
            let cache = KvCache {
                buffers: KvBuffers::NvFp4 {
                    keys: cache_k.buffer().nvfp4_kv(),
                    values: cache_v.buffer().nvfp4_kv(),
                },
                groups: RAGGED_KV_HEADS,
                dim: RAGGED_DIM,
                scales,
            };
            run_ragged_append(device, attn, plan, cache, inputs, use_bf16_inputs);
            RaggedCacheReadback::NvFp4 {
                keys: device.read(&cache_k).expect("read ck"),
                values: device.read(&cache_v).expect("read cv"),
            }
        }
    }
}

fn verify_ragged_cache_output(
    kind: RaggedCacheKind,
    actual: RaggedCacheReadback,
    (want_keys, want_values): (Vec<f32>, Vec<f32>),
    written_rows: &[bool; RAGGED_KV_HEADS * RAGGED_CAPACITY],
    use_bf16_inputs: bool,
) {
    let scales = kind.scales();
    match actual {
        RaggedCacheReadback::NvFp4 { keys, values } => {
            let row_bytes = nvfp4_reference::row_bytes(RAGGED_DIM);
            for (row, &written) in written_rows.iter().enumerate() {
                let start = row * row_bytes;
                let got_keys = nvfp4_reference::decode_row(
                    &keys[start..start + row_bytes],
                    RAGGED_DIM,
                    scales[0],
                );
                let got_values = nvfp4_reference::decode_row(
                    &values[start..start + row_bytes],
                    RAGGED_DIM,
                    scales[1],
                );
                let span = row * RAGGED_DIM..(row + 1) * RAGGED_DIM;
                let exp_keys = if written {
                    nvfp4_reference::round_trip(&want_keys[span.clone()], RAGGED_DIM, scales[0])
                } else {
                    vec![0.0f32; RAGGED_DIM]
                };
                let exp_values = if written {
                    nvfp4_reference::round_trip(&want_values[span], RAGGED_DIM, scales[1])
                } else {
                    vec![0.0f32; RAGGED_DIM]
                };
                assert_eq!(
                    got_keys, exp_keys,
                    "nvfp4 k mismatch row={row} bf16={use_bf16_inputs}"
                );
                assert_eq!(
                    got_values, exp_values,
                    "nvfp4 v mismatch row={row} bf16={use_bf16_inputs}"
                );
            }
        }
        RaggedCacheReadback::Float { keys, values } => {
            let (exp_keys, exp_values) = match kind {
                RaggedCacheKind::F32 => (want_keys, want_values),
                RaggedCacheKind::Bf16 => (
                    want_keys
                        .into_iter()
                        .map(|val| bf16::from_f32(val).to_f32())
                        .collect(),
                    want_values
                        .into_iter()
                        .map(|val| bf16::from_f32(val).to_f32())
                        .collect(),
                ),
                RaggedCacheKind::Fp8 => (
                    want_keys
                        .into_iter()
                        .map(|val| fp8_e4m3_round(val / scales[0]) * scales[0])
                        .collect(),
                    want_values
                        .into_iter()
                        .map(|val| fp8_e4m3_round(val / scales[1]) * scales[1])
                        .collect(),
                ),
                RaggedCacheKind::NvFp4 => unreachable!(),
            };
            assert_close(&keys, &exp_keys, kind.tol(), "ragged append keys");
            assert_close(&values, &exp_values, kind.tol(), "ragged append values");
        }
    }
}

fn check_append_ragged_case(device: &Device, kind: RaggedCacheKind, use_bf16_inputs: bool) {
    // Scrambled two-axis page table across 3 slots (6 unique physical pages).
    let table_host = vec![4i32, 1, 5, 0, 2, 3];
    // Mixed prefill (slot 0 crossing page 0->1), decode (slot 1 at page 1), verify (slot 2),
    // negative position on valid slot, negative slot on valid position, and inactive tail.
    let meta_host = vec![
        10i32, 0, 3, 0, 11, 0, 4, 0, 12, 1, 5, 1, 13, 2, 1, 2, 14, 2, 2, 2, 15, 0, -1, 0, 16, -1,
        2, 1, 0, -1, -1, -1, 0, -1, -1, -1,
    ];
    let active_rows: &[(usize, usize, usize)] =
        &[(0, 0, 3), (1, 0, 4), (2, 1, 5), (3, 2, 1), (4, 2, 2)];
    let key_floats = synthetic_values(RAGGED_ROWS * RAGGED_KV_HEADS * RAGGED_DIM, 13, 7, 29, 14.0);
    let value_floats =
        synthetic_values(RAGGED_ROWS * RAGGED_KV_HEADS * RAGGED_DIM, 17, 5, 31, 15.0);
    let inputs = RaggedAppendInputs {
        keys_f32: device.upload(key_floats.clone()).expect("k_f32"),
        values_f32: device.upload(value_floats.clone()).expect("v_f32"),
        keys_bf16: device
            .upload(
                key_floats
                    .iter()
                    .copied()
                    .map(bf16::from_f32)
                    .collect::<Vec<_>>(),
            )
            .expect("k_bf16"),
        values_bf16: device
            .upload(
                value_floats
                    .iter()
                    .copied()
                    .map(bf16::from_f32)
                    .collect::<Vec<_>>(),
            )
            .expect("v_bf16"),
        row_meta: device.upload(meta_host).expect("row_meta"),
        table: device.upload(table_host.clone()).expect("table"),
    };
    let actual = run_and_read_ragged_cache(device, kind, &inputs, use_bf16_inputs);
    let round_src = |vals: Vec<f32>| -> Vec<f32> {
        if use_bf16_inputs {
            vals.into_iter()
                .map(|val| bf16::from_f32(val).to_f32())
                .collect()
        } else {
            vals
        }
    };
    let src_keys = round_src(key_floats);
    let src_values = round_src(value_floats);
    let mut want_keys = vec![0.0f32; RAGGED_TOTAL_ELEMS];
    let mut want_values = vec![0.0f32; RAGGED_TOTAL_ELEMS];
    let mut written_rows = [false; RAGGED_KV_HEADS * RAGGED_CAPACITY];
    for &(row, slot, pos) in active_rows {
        let phys = usize::try_from(table_host[slot * RAGGED_TABLE_COLS + (pos / RAGGED_BLOCK)])
            .expect("valid physical page");
        let dst_row = phys * RAGGED_BLOCK + (pos % RAGGED_BLOCK);
        for kv in 0..RAGGED_KV_HEADS {
            written_rows[kv * RAGGED_CAPACITY + dst_row] = true;
            let src_start = (row * RAGGED_KV_HEADS + kv) * RAGGED_DIM;
            let dst_start = (kv * RAGGED_CAPACITY + dst_row) * RAGGED_DIM;
            want_keys[dst_start..dst_start + RAGGED_DIM]
                .copy_from_slice(&src_keys[src_start..src_start + RAGGED_DIM]);
            want_values[dst_start..dst_start + RAGGED_DIM]
                .copy_from_slice(&src_values[src_start..src_start + RAGGED_DIM]);
        }
    }
    verify_ragged_cache_output(
        kind,
        actual,
        (want_keys, want_values),
        &written_rows,
        use_bf16_inputs,
    );
}

fn run_ragged_append(
    device: &Device,
    attn: &dyn Attention,
    plan: RaggedAppendPlan,
    cache: KvCache<'_>,
    inputs: &RaggedAppendInputs,
    use_bf16_inputs: bool,
) {
    if use_bf16_inputs {
        run_graph(device, |rec| {
            attn.append_ragged_bf16(
                rec,
                plan,
                RaggedAppendBf16Buffers {
                    cache,
                    keys: inputs.keys_bf16.bf16_buffer(),
                    values: inputs.values_bf16.bf16_buffer(),
                    row_meta: inputs.row_meta.buffer(),
                    table: inputs.table.buffer(),
                },
            )
        })
        .expect("append_ragged_bf16");
    } else {
        run_graph(device, |rec| {
            attn.append_ragged(
                rec,
                plan,
                RaggedAppendBuffers {
                    cache,
                    keys: inputs.keys_f32.buffer(),
                    values: inputs.values_f32.buffer(),
                    row_meta: inputs.row_meta.buffer(),
                    table: inputs.table.buffer(),
                },
            )
        })
        .expect("append_ragged");
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_append_ragged_matches_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    for kind in [
        RaggedCacheKind::F32,
        RaggedCacheKind::Bf16,
        RaggedCacheKind::Fp8,
        RaggedCacheKind::NvFp4,
    ] {
        check_append_ragged_case(&device, kind, false);
        check_append_ragged_case(&device, kind, true);
    }
}
