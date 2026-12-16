//! CUDA encoder PTX kernel tests against independent F64 CPU scalar references.
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Scalar test references intentionally narrow F64 intermediates and bounded test dimensions to F32/F64"
)]
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::bf16;
use crate::tuning::encoder::cutlass_accepts;
use infer_core::Result;
use infer_cuda_kernels::contract::catalog::ENCODER_ATTENTION_CUTLASS;
use infer_cuda_kernels::contract::{
    ENCODER_ATTN_BR, EncoderAttentionBuffers, EncoderAttentionChoice, EncoderAttentionKernel,
    EncoderAttentionSpec, EncoderAttentionTile, EncoderBlockThreads, EncoderNormVariant,
    EncoderPoolMode, EncoderQkvBuffers, EncoderQkvNormRope, EncoderQkvVariant,
    EncoderVisionRopeWarps,
};

fn to_bf16(values: &[f32]) -> Vec<bf16> {
    values.iter().copied().map(bf16::from_f32).collect()
}

fn from_bf16(values: &[bf16]) -> Vec<f32> {
    values.iter().copied().map(bf16::to_f32).collect()
}

fn pattern(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i.wrapping_mul(37).wrapping_add(seed * 17)) % 101) as f32 - 50.0;
            bf16::from_f32(x * scale).to_f32()
        })
        .collect()
}

fn assert_close(label: &str, got: &[f32], expected: &[f32], atol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    let mut max_diff = 0.0f32;
    let mut max_idx = 0usize;
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(g.is_finite(), "{label}: non-finite output at {i}: {g}");
        let diff = (g - e).abs();
        if diff > max_diff {
            max_diff = diff;
            max_idx = i;
        }
    }
    assert!(
        max_diff <= atol,
        "{label}: max_diff={max_diff} > {atol} at index {max_idx} (got={}, expected={})",
        got[max_idx],
        expected[max_idx]
    );
}

fn ref_gelu_tanh(x: f64) -> f64 {
    let inner = 0.797_884_560_802_865_4 * (0.044_715 * x * x).mul_add(x, x);
    0.5 * x * (1.0 + inner.tanh())
}

fn ref_bidir_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seqlens: &[usize],
    (q_heads, kv_heads, head_dim, window): (usize, usize, usize, usize),
    scale: f32,
) -> Vec<f32> {
    let total: usize = seqlens.iter().sum();
    let mut out = vec![0.0f32; total * q_heads * head_dim];
    let ratio = q_heads / kv_heads;
    let mut offset = 0usize;
    for &seq_len in seqlens {
        for qi in 0..seq_len {
            for qh in 0..q_heads {
                let kvh = qh / ratio;
                let q_row = &q[((offset + qi) * q_heads + qh) * head_dim..][..head_dim];
                let mut scores = Vec::with_capacity(seq_len);
                let mut max_s = f64::NEG_INFINITY;
                for ki in 0..seq_len {
                    if window > 0 && qi.abs_diff(ki) > window {
                        scores.push(f64::NEG_INFINITY);
                        continue;
                    }
                    let k_row = &k[((offset + ki) * kv_heads + kvh) * head_dim..][..head_dim];
                    let dot: f64 = q_row
                        .iter()
                        .zip(k_row)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    let s = dot * f64::from(scale);
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut denom = 0.0f64;
                let mut acc = vec![0.0f64; head_dim];
                for (ki, &s) in scores.iter().enumerate() {
                    if !s.is_finite() {
                        continue;
                    }
                    let p = (s - max_s).exp();
                    denom += p;
                    let v_row = &v[((offset + ki) * kv_heads + kvh) * head_dim..][..head_dim];
                    for (dst, &vv) in acc.iter_mut().zip(v_row) {
                        *dst = p.mul_add(f64::from(vv), *dst);
                    }
                }
                let dst = &mut out[((offset + qi) * q_heads + qh) * head_dim..][..head_dim];
                for (d, a) in dst.iter_mut().zip(acc) {
                    *d = (a / denom) as f32;
                }
            }
        }
        offset += seq_len;
    }
    out
}

fn check_bidir_attention_case(
    device: &CudaDevice,
    seqlens: &[usize],
    (q_heads, kv_heads, head_dim, window): (usize, usize, usize, usize),
    scale: f32,
) -> Result<()> {
    let rt = device.runtime();
    let stream = device.tile().stream_id();
    let kernels = device.kernels();
    let total: usize = seqlens.iter().sum();
    let q_host = pattern(total * q_heads * head_dim, 1, 0.02);
    let k_host = pattern(total * kv_heads * head_dim, 2, 0.02);
    let v_host = pattern(total * kv_heads * head_dim, 3, 0.03);
    let expected = ref_bidir_attention(
        &q_host,
        &k_host,
        &v_host,
        seqlens,
        (q_heads, kv_heads, head_dim, window),
        scale,
    );

    let mut cu = vec![0u32];
    let mut work_seq = Vec::new();
    let mut work_qtile = Vec::new();
    for (s_idx, &len) in seqlens.iter().enumerate() {
        let next = *cu.last().unwrap_or(&0) + u32::try_from(len).unwrap_or(0);
        cu.push(next);
        for qt in 0..len.div_ceil(ENCODER_ATTN_BR) {
            work_seq.push(u32::try_from(s_idx).unwrap_or(0));
            work_qtile.push(u32::try_from(qt).unwrap_or(0));
        }
    }
    let num_tiles = work_seq.len();

    let q_dev = rt.upload(to_bf16(&q_host)).map_err(device_error)?;
    let k_dev = rt.upload(to_bf16(&k_host)).map_err(device_error)?;
    let v_dev = rt.upload(to_bf16(&v_host)).map_err(device_error)?;
    let cu_dev = rt.upload(cu).map_err(device_error)?;
    let seq_idx_dev = rt.upload(work_seq).map_err(device_error)?;
    let qtile_idx_dev = rt.upload(work_qtile).map_err(device_error)?;

    kernels.encoder.preload()?;
    let tiles = [EncoderAttentionTile::Wide, EncoderAttentionTile::Compact];
    let mut kinds = vec![EncoderAttentionKernel::Native];
    if cutlass_accepts(q_heads, kv_heads, head_dim, window) {
        // The precompiled source carries the CUTLASS artifact on every supported device, so a
        // missing cell there is a failure rather than a skip; the cuTile source carries none.
        let admitted = ENCODER_ATTENTION_CUTLASS.runs_on(&device.cell_target());
        assert!(
            admitted || cfg!(feature = "cuda-tile"),
            "the CUTLASS encoder attention cell must run on this device"
        );
        if admitted {
            kinds.push(EncoderAttentionKernel::CutlassFmha);
        }
    }
    let mut wide_bits = Vec::new();
    for choice in kinds
        .into_iter()
        .flat_map(|kernel| tiles.map(|tile| EncoderAttentionChoice { kernel, tile }))
    {
        let out_dev = rt
            .zeros::<bf16>(total * q_heads * head_dim)
            .map_err(device_error)?;
        kernels.encoder.bidirectional_attention(
            stream,
            EncoderAttentionBuffers {
                out: out_dev.operand(),
                q: q_dev.operand(),
                k: k_dev.operand(),
                v: v_dev.operand(),
                cu_seqlens: cu_dev.operand(),
                work_seq: seq_idx_dev.operand(),
                work_qtile: qtile_idx_dev.operand(),
            },
            EncoderAttentionSpec {
                rows: total,
                num_tiles,
                q_heads,
                kv_heads,
                head_dim,
                window,
                scale,
                choice,
            },
        )?;
        rt.synchronize().map_err(device_error)?;
        let raw = rt.read(&out_dev).map_err(device_error)?;
        let got = from_bf16(&raw);
        assert_close(
            &format!("bidir_attn d={head_dim} win={window} {choice:?}"),
            &got,
            &expected,
            2e-2,
        );
        // Only the native tiles promise each other's bits; CUTLASS reduces in its own order.
        if choice.kernel != EncoderAttentionKernel::Native {
            continue;
        }
        if choice.tile == EncoderAttentionTile::Wide {
            wide_bits = raw.iter().map(|v| v.to_bits()).collect();
        } else {
            let compact_bits: Vec<u16> = raw.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                compact_bits, wide_bits,
                "Compact tile must be bit-for-bit identical to Wide for d={head_dim} win={window}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware"]
fn encoder_bidir_attention_d256_sliding_and_d512_full_match_reference() -> Result<()> {
    let device = CudaDevice::new(0)?;
    // Ragged multi-sequence batch verifies zero cross-sequence leakage, multi-tile BR=64/32/16,
    // both unmasked fast paths and sliding |q-k| <= window, plus bitwise Wide == Compact equality.
    check_bidir_attention_case(&device, &[5, 73, 137], (4, 4, 64, 0), 1.0)?;
    // Grouped heads and a non-unit scale through the CUTLASS cell's index mapping; empty
    // sequences and lengths around the 32- and 64-row block edges.
    check_bidir_attention_case(&device, &[1, 64, 200], (8, 2, 64, 0), 0.125)?;
    check_bidir_attention_case(
        &device,
        &[0, 32, 33, 63, 64, 65, 0, 1],
        (4, 2, 64, 0),
        0.125,
    )?;
    check_bidir_attention_case(&device, &[5, 73, 137], (4, 2, 256, 40), 1.0)?;
    check_bidir_attention_case(&device, &[5, 73, 137], (4, 2, 256, 0), 1.0)?;
    check_bidir_attention_case(&device, &[5, 73, 137], (4, 1, 512, 0), 1.0)?;
    Ok(())
}

fn bits_vec(values: &[bf16]) -> Vec<u16> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn check_rmsnorm_variants(device: &CudaDevice, rows: usize, dim: usize) -> Result<()> {
    let rt = device.runtime();
    let stream = device.tile().stream_id();
    let kernels = device.kernels();
    let (eps, pre_scale) = (1e-6f32, 0.044_194_174f32);
    let x_host = pattern(rows * dim, 5, 0.05);
    let w_host = pattern(dim, 6, 0.02);
    let x_dev = rt.upload(to_bf16(&x_host)).map_err(device_error)?;
    let w_dev = rt.upload(to_bf16(&w_host)).map_err(device_error)?;
    let out_dev = rt.zeros::<bf16>(rows * dim).map_err(device_error)?;
    let mut ref_norm = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x_host[r * dim..(r + 1) * dim];
        let sq: f64 = row
            .iter()
            .map(|&v| (f64::from(v) * f64::from(pre_scale)).powi(2))
            .sum();
        let inv = (sq / dim as f64 + f64::from(eps)).sqrt().recip();
        for c in 0..dim {
            ref_norm[r * dim + c] =
                (f64::from(row[c]) * f64::from(pre_scale) * inv * f64::from(w_host[c])) as f32;
        }
    }
    let mut v128_bits = Vec::new();
    for variant in [
        EncoderNormVariant::Block256,
        EncoderNormVariant::Block128Vec,
        EncoderNormVariant::Paired256Vec,
    ] {
        kernels.encoder.rmsnorm(
            stream,
            out_dev.operand(),
            x_dev.operand(),
            w_dev.operand(),
            (rows, dim),
            (pre_scale, eps, variant),
        )?;
        rt.synchronize().map_err(device_error)?;
        let raw = rt.read(&out_dev).map_err(device_error)?;
        assert_close(
            &format!("rmsnorm {variant:?}"),
            &from_bf16(&raw),
            &ref_norm,
            2e-2,
        );
        if variant == EncoderNormVariant::Block128Vec {
            v128_bits = bits_vec(&raw);
        } else if variant == EncoderNormVariant::Paired256Vec {
            assert_eq!(
                bits_vec(&raw),
                v128_bits,
                "Paired256Vec must match Block128Vec bit-for-bit"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware"]
fn encoder_norm_activation_and_pool_kernels_match_reference() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let rt = device.runtime();
    let stream = device.tile().stream_id();
    let kernels = device.kernels();
    let (rows, dim) = (7usize, 512usize);

    check_rmsnorm_variants(&device, rows, dim)?;

    let inter = 128usize;
    let gu_host = pattern(rows * 2 * inter, 7, 0.05);
    let gu_dev = rt.upload(to_bf16(&gu_host)).map_err(device_error)?;
    let gelu_dev = rt.zeros::<bf16>(rows * inter).map_err(device_error)?;
    let mut ref_gelu = vec![0.0f32; rows * inter];
    for r in 0..rows {
        for c in 0..inter {
            let g = f64::from(gu_host[r * 2 * inter + c]);
            let u = f64::from(gu_host[r * 2 * inter + inter + c]);
            ref_gelu[r * inter + c] = (ref_gelu_tanh(g) * u) as f32;
        }
    }
    let mut base_gelu_bits = Vec::new();
    for threads in [
        EncoderBlockThreads::Threads256,
        EncoderBlockThreads::Threads128,
        EncoderBlockThreads::Threads512,
    ] {
        kernels.encoder.gelu_tanh_mul(
            stream,
            gelu_dev.operand(),
            gu_dev.operand(),
            (rows, inter),
            threads,
        )?;
        rt.synchronize().map_err(device_error)?;
        let raw = rt.read(&gelu_dev).map_err(device_error)?;
        assert_close(
            &format!("gelu_tanh_mul {threads:?}"),
            &from_bf16(&raw),
            &ref_gelu,
            2e-2,
        );
        let bits = bits_vec(&raw);
        if threads == EncoderBlockThreads::Threads256 {
            base_gelu_bits = bits;
        } else {
            assert_eq!(
                bits, base_gelu_bits,
                "gelu_tanh_mul {threads:?} bit mismatch"
            );
        }
    }

    let x_host = pattern(rows * dim, 5, 0.05);
    let x_dev = rt.upload(to_bf16(&x_host)).map_err(device_error)?;
    let cu_dev = rt.upload(vec![0u32, 2, 7]).map_err(device_error)?;
    let pool_dev = rt.zeros::<bf16>(2 * dim).map_err(device_error)?;
    let mut ref_pool = vec![0.0f32; 2 * dim];
    for (s, (start, end)) in [(0usize, 2usize), (2, 7)].into_iter().enumerate() {
        for c in 0..dim {
            let sum: f64 = (start..end).map(|r| f64::from(x_host[r * dim + c])).sum();
            ref_pool[s * dim + c] = (sum / (end - start) as f64) as f32;
        }
    }
    for threads in [
        EncoderBlockThreads::Threads256,
        EncoderBlockThreads::Threads128,
        EncoderBlockThreads::Threads512,
    ] {
        kernels.encoder.pool(
            stream,
            pool_dev.operand(),
            x_dev.operand(),
            cu_dev.operand(),
            (rows, 2, dim),
            (EncoderPoolMode::Mean, threads),
        )?;
        rt.synchronize().map_err(device_error)?;
        let got_pool = from_bf16(&rt.read(&pool_dev).map_err(device_error)?);
        assert_close(
            &format!("pool_mean {threads:?}"),
            &got_pool,
            &ref_pool,
            2e-2,
        );
    }
    Ok(())
}

fn ref_qkv_norm_rope(
    qkv_host: &[f32],
    qn_host: &[f32],
    kn_host: &[f32],
    pos_host: &[u32],
    (rows, q_heads, kv_heads, head_dim): (usize, usize, usize, usize),
    (theta, eps): (f32, f32),
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let total_heads = q_heads + 2 * kv_heads;
    let mut ref_q = vec![0.0f32; rows * q_heads * head_dim];
    let mut ref_k = vec![0.0f32; rows * kv_heads * head_dim];
    let mut ref_v = vec![0.0f32; rows * kv_heads * head_dim];
    let half = head_dim / 2;
    for r in 0..rows {
        let pos = f64::from(pos_host[r]);
        for h in 0..total_heads {
            let src = &qkv_host[(r * total_heads + h) * head_dim..][..head_dim];
            let sq: f64 = src.iter().map(|&v| f64::from(v).powi(2)).sum();
            let inv = (sq / head_dim as f64 + f64::from(eps)).sqrt().recip();
            if h >= q_heads + kv_heads {
                let vh = h - q_heads - kv_heads;
                let dst = &mut ref_v[(r * kv_heads + vh) * head_dim..][..head_dim];
                for (d, &v) in dst.iter_mut().zip(src) {
                    *d = (f64::from(v) * inv) as f32;
                }
            } else {
                let (w, dst) = if h < q_heads {
                    (
                        qn_host,
                        &mut ref_q[(r * q_heads + h) * head_dim..][..head_dim],
                    )
                } else {
                    (
                        kn_host,
                        &mut ref_k[(r * kv_heads + (h - q_heads)) * head_dim..][..head_dim],
                    )
                };
                for j in 0..half {
                    let x0 = f64::from(src[j]) * inv * f64::from(w[j]);
                    let x1 = f64::from(src[j + half]) * inv * f64::from(w[j + half]);
                    let angle = pos / f64::from(theta).powf((2 * j) as f64 / head_dim as f64);
                    let (sn, cs) = angle.sin_cos();
                    dst[j] = x1.mul_add(-sn, x0 * cs) as f32;
                    dst[j + half] = x0.mul_add(sn, x1 * cs) as f32;
                }
            }
        }
    }
    (ref_q, ref_k, ref_v)
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware"]
fn encoder_qkv_norm_rope_matches_reference() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let rt = device.runtime();
    let stream = device.tile().stream_id();
    let kernels = device.kernels();

    let (rows, q_heads, kv_heads, head_dim) = (4usize, 4usize, 2usize, 256usize);
    let total_heads = q_heads + 2 * kv_heads;
    let (theta, eps) = (10_000.0f32, 1e-6f32);
    let qkv_host = pattern(rows * total_heads * head_dim, 9, 0.04);
    let qn_host = pattern(head_dim, 10, 0.03);
    let kn_host = pattern(head_dim, 11, 0.03);
    let pos_host = vec![0u32, 3, 17, 129];

    let qkv_dev = rt.upload(to_bf16(&qkv_host)).map_err(device_error)?;
    let q_norm_dev = rt.upload(to_bf16(&qn_host)).map_err(device_error)?;
    let k_norm_dev = rt.upload(to_bf16(&kn_host)).map_err(device_error)?;
    let pos_dev = rt.upload(pos_host.clone()).map_err(device_error)?;
    let q_dev = rt
        .zeros::<bf16>(rows * q_heads * head_dim)
        .map_err(device_error)?;
    let k_dev = rt
        .zeros::<bf16>(rows * kv_heads * head_dim)
        .map_err(device_error)?;
    let v_dev = rt
        .zeros::<bf16>(rows * kv_heads * head_dim)
        .map_err(device_error)?;

    let run = |variant| -> Result<(Vec<bf16>, Vec<bf16>, Vec<bf16>)> {
        kernels.encoder.qkv_norm_rope(
            stream,
            EncoderQkvBuffers {
                q_out: q_dev.operand(),
                k_out: k_dev.operand(),
                v_out: v_dev.operand(),
                qkv: qkv_dev.operand(),
                q_norm: q_norm_dev.operand(),
                k_norm: k_norm_dev.operand(),
                pos_ids: pos_dev.operand(),
            },
            EncoderQkvNormRope {
                rows,
                q_heads,
                kv_heads,
                head_dim,
                theta,
                eps,
                variant,
                vision_warps: EncoderVisionRopeWarps::default(),
            },
        )?;
        rt.synchronize().map_err(device_error)?;
        Ok((
            rt.read(&q_dev).map_err(device_error)?,
            rt.read(&k_dev).map_err(device_error)?,
            rt.read(&v_dev).map_err(device_error)?,
        ))
    };

    let (query_raw, key_raw, value_raw) = run(EncoderQkvVariant::RowBlock)?;
    let (head_query, head_key, head_value) = run(EncoderQkvVariant::HeadBlock)?;
    assert_eq!(bits_vec(&head_query), bits_vec(&query_raw));
    assert_eq!(bits_vec(&head_key), bits_vec(&key_raw));
    assert_eq!(bits_vec(&head_value), bits_vec(&value_raw));

    let (ref_q, ref_k, ref_v) = ref_qkv_norm_rope(
        &qkv_host,
        &qn_host,
        &kn_host,
        &pos_host,
        (rows, q_heads, kv_heads, head_dim),
        (theta, eps),
    );
    assert_close("qkv_norm_rope Q", &from_bf16(&query_raw), &ref_q, 2e-2);
    assert_close("qkv_norm_rope K", &from_bf16(&key_raw), &ref_k, 2e-2);
    assert_close("qkv_norm_rope V", &from_bf16(&value_raw), &ref_v, 2e-2);
    Ok(())
}

/// The CUTLASS cell rejects every shape and operand outside its contract before launching.
#[test]
#[ignore = "cuda-device: requires CUDA hardware"]
fn cutlass_encoder_attention_rejects_unsupported_shapes_and_operands() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let rt = device.runtime();
    let stream = device.tile().stream_id();
    let kernels = device.kernels();
    kernels.encoder.preload()?;
    let (rows, heads, head_dim) = (64, 2, 64);
    let len = rows * heads * head_dim;
    let data = rt.zeros::<bf16>(len + 1).map_err(device_error)?;
    let cu = rt.upload(vec![0_u32, 64]).map_err(device_error)?;
    let tiles = rt.upload(vec![0_u32]).map_err(device_error)?;
    let launch =
        |offset: usize, head_dim: usize, window: usize, (q_heads, kv_heads): (usize, usize)| {
            let operand = data.operand().slice(offset..offset + len)?;
            kernels.encoder.bidirectional_attention(
                stream,
                EncoderAttentionBuffers {
                    out: operand,
                    q: operand,
                    k: operand,
                    v: operand,
                    cu_seqlens: cu.operand(),
                    work_seq: tiles.operand(),
                    work_qtile: tiles.operand(),
                },
                EncoderAttentionSpec {
                    rows,
                    num_tiles: 1,
                    q_heads,
                    kv_heads,
                    head_dim,
                    window,
                    scale: 1.0,
                    choice: EncoderAttentionChoice {
                        kernel: EncoderAttentionKernel::CutlassFmha,
                        tile: EncoderAttentionTile::Wide,
                    },
                },
            )
        };
    // The same operands launch once every constraint holds.
    launch(0, head_dim, 0, (heads, heads))?;
    rt.synchronize().map_err(device_error)?;
    assert!(
        launch(1, head_dim, 0, (heads, heads)).is_err(),
        "unaligned operands"
    );
    assert!(
        launch(0, head_dim, 16, (heads, heads)).is_err(),
        "sliding window"
    );
    assert!(launch(0, 2 * head_dim, 0, (1, 1)).is_err(), "head_dim 128");
    assert!(
        launch(0, head_dim, 0, (0, heads)).is_err(),
        "no query heads"
    );
    Ok(())
}
