use super::super::catalog::Variant;
use super::super::ragged::{RaggedBf16Buffers, RaggedBuffers, RaggedDescriptor};
use super::super::{Arithmetic, Support, UsedHeader};
use crate::buffers::{buffer, kv_cache};
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::{Allocation, bf16, f8e4m3fn};
use crate::launch::ragged_batch::{
    PackedRaggedBuffers, RaggedGeometry, SegmentInput, SegmentRole, pack_into,
};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{DecodeBf16Buffers, DecodeBuffers, KvBuffers, KvCache};
use infer_cuda_kernels::runtime::capture_trace;

#[derive(Clone, Copy)]
struct Case {
    heads: usize,
    kv_heads: usize,
    dim: usize,
    lanes: usize,
    capacity: usize,
    start: i32,
    count: i32,
    offset: i32,
    window: i32,
}

fn deterministic_value(index: usize, scale: f32) -> f32 {
    let bucket = i16::try_from((index * 17 + 5) % 41).expect("bounded modulus") - 20;
    f32::from(bucket) * scale
}

fn scrambled_table(capacity: usize) -> Vec<i32> {
    let blocks = capacity / KV_BLOCK_TOKENS;
    (0..blocks)
        .map(|i| {
            let block = (blocks - 1 - i) ^ (i & 1);
            let clamped = block.min(blocks - 1);
            i32::try_from(clamped).expect("block fits i32")
        })
        .collect()
}

fn ensure_bijection(blocks: usize) -> Vec<i32> {
    let mut table: Vec<i32> = (0..blocks)
        .map(|i| i32::try_from(i).expect("block fits i32"))
        .collect();
    let mut i = 0;
    while i + 1 < table.len() {
        table.swap(i, i + 1);
        i += 2;
    }
    table.reverse();
    table
}

fn causal_window_reference(
    q: &[f32],
    k: &[bf16],
    v: &[bf16],
    table: &[i32],
    case: Case,
) -> Vec<f64> {
    let count = usize::try_from(case.count.max(0)).expect("non-negative count");
    let end = if count == 0 {
        0
    } else {
        usize::try_from((case.start + case.offset + case.count).max(0))
            .expect("non-negative end")
            .min(case.capacity)
    };
    let group_size = case.heads / case.kv_heads;
    let inv_sqrt_d = 1.0f64 / f64::from(u16::try_from(case.dim).expect("dim fits u16")).sqrt();
    let mut out = vec![0.0f64; case.lanes * case.heads * case.dim];

    for row in 0..count {
        let q_pos_signed = case.start + case.offset + i32::try_from(row).expect("row fits i32");
        if q_pos_signed < 0 {
            continue;
        }
        let q_pos = usize::try_from(q_pos_signed).expect("non-negative position");
        if q_pos >= end {
            continue;
        }
        let min_pos = if case.window > 0 {
            let win = usize::try_from(case.window).expect("window positive");
            (q_pos + 1).saturating_sub(win)
        } else {
            0
        };
        for h in 0..case.heads {
            let kvh = h / group_size;
            let q_base = (row * case.heads + h) * case.dim;
            let mut scores = Vec::with_capacity(q_pos - min_pos + 1);
            let mut max_score = f64::NEG_INFINITY;
            for kv_pos in min_pos..=q_pos {
                let block =
                    usize::try_from(table[kv_pos / KV_BLOCK_TOKENS]).expect("valid physical page");
                let physical = block * KV_BLOCK_TOKENS + (kv_pos % KV_BLOCK_TOKENS);
                let k_base = (kvh * case.capacity + physical) * case.dim;
                let mut dot = 0.0f64;
                for d in 0..case.dim {
                    dot = f64::mul_add(
                        f64::from(bf16::from_f32(q[q_base + d]).to_f32()),
                        f64::from(k[k_base + d].to_f32()),
                        dot,
                    );
                }
                let scaled = dot * inv_sqrt_d;
                if scaled > max_score {
                    max_score = scaled;
                }
                scores.push((kv_pos, scaled));
            }
            let mut sum_exp = 0.0f64;
            for (_, s) in &mut scores {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            for d in 0..case.dim {
                let mut acc = 0.0f64;
                for &(kv_pos, weight) in &scores {
                    let block = usize::try_from(table[kv_pos / KV_BLOCK_TOKENS])
                        .expect("valid physical page");
                    let physical = block * KV_BLOCK_TOKENS + (kv_pos % KV_BLOCK_TOKENS);
                    let v_base = (kvh * case.capacity + physical) * case.dim;
                    acc = f64::mul_add(weight, f64::from(v[v_base + d].to_f32()), acc);
                }
                out[q_base + d] = acc / sum_exp;
            }
        }
    }
    out
}

fn assert_parity(dim: usize, paged: &[f32], legacy: &[f32], expected: &[f64]) {
    let mut max_vs_ref = 0.0f64;
    let mut max_vs_legacy = 0.0f32;
    for (idx, ((&p, &l), &r)) in paged.iter().zip(legacy).zip(expected).enumerate() {
        assert!(p.is_finite(), "non-finite paged output at {idx}: {p}");
        max_vs_ref = max_vs_ref.max((f64::from(p) - r).abs());
        max_vs_legacy = max_vs_legacy.max((p - l).abs());
    }
    assert!(
        max_vs_ref <= 1.5e-2,
        "paged FlashInfer prefill drifted from f64 reference: dim={dim} max_vs_ref={max_vs_ref}",
    );
    assert!(
        max_vs_legacy <= 1.5e-2,
        "paged FlashInfer prefill drifted from contiguous SinglePrefill: dim={dim} max_vs_legacy={max_vs_legacy}",
    );
}

/// What serving runs on this architecture: FA3 on Hopper, FA2 elsewhere.
fn settled(device: &CudaDevice) -> Result<Variant> {
    Variant::contenders(&device.profile()?.architecture)
        .first()
        .copied()
        .ok_or_else(|| Error::unsupported("no FlashInfer prefill on this architecture"))
}

fn verify_direct_bf16(device: &CudaDevice, support: &Support, case: Case) -> Result<()> {
    let q_host: Vec<f32> = (0..case.lanes * case.heads * case.dim)
        .map(|i| deterministic_value(i + 3, 0.05))
        .collect();
    let k_host: Vec<bf16> = (0..case.kv_heads * case.capacity * case.dim)
        .map(|i| bf16::from_f32(deterministic_value(i * 3 + 7, 0.04)))
        .collect();
    let v_host: Vec<bf16> = (0..case.kv_heads * case.capacity * case.dim)
        .map(|i| bf16::from_f32(deterministic_value(i * 5 + 11, 0.05)))
        .collect();
    let table_host = ensure_bijection(case.capacity / KV_BLOCK_TOKENS);
    let q_bf16: Vec<bf16> = q_host.iter().map(|&v| bf16::from_f32(v)).collect();
    let q_dev = device.runtime().upload(q_bf16)?;
    let k_dev = device.runtime().upload(k_host.clone())?;
    let v_dev = device.runtime().upload(v_host.clone())?;
    let table_dev = device.runtime().upload(table_host.clone())?;
    let meta_dev = device
        .runtime()
        .upload(vec![case.start, case.count, case.offset])?;
    let out = device.runtime().upload(vec![
        bf16::from_f32(123.0);
        case.lanes * case.heads * case.dim
    ])?;
    let geometry = (
        case.heads,
        case.kv_heads,
        case.dim,
        case.lanes,
        case.capacity,
    );
    let graph = device.tile().capture(|scope| {
        support.record_bf16(
            scope,
            DecodeBf16Buffers {
                output: buffer(&out)?,
                query: buffer(&q_dev)?,
                cache: kv_cache((&k_dev, &v_dev), case.kv_heads, case.dim, [1.0, 1.0])?,
                metadata: buffer(&meta_dev)?,
                table: buffer(&table_dev)?,
            },
            geometry,
            case.window,
            settled(device)?,
            UsedHeader::Emit,
        )
    })?;
    device.tile().sync(graph.launch())?;
    let actual = device.runtime().read(&out)?;
    let expected = causal_window_reference(&q_host, &k_host, &v_host, &table_host, case);
    for (index, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (f64::from(got.to_f32()) - want).abs() <= 0.05,
            "direct BF16 prefill drift at {index}: {} vs {want}",
            got.to_f32()
        );
    }
    Ok(())
}

fn verify_case(device: &CudaDevice, case: Case) -> Result<()> {
    let q_host: Vec<f32> = (0..case.lanes * case.heads * case.dim)
        .map(|i| deterministic_value(i + 3, 0.05))
        .collect();
    let k_host: Vec<bf16> = (0..case.kv_heads * case.capacity * case.dim)
        .map(|i| bf16::from_f32(deterministic_value(i * 3 + 7, 0.04)))
        .collect();
    let v_host: Vec<bf16> = (0..case.kv_heads * case.capacity * case.dim)
        .map(|i| bf16::from_f32(deterministic_value(i * 5 + 11, 0.05)))
        .collect();
    let table_host = if scrambled_table(case.capacity).len() <= 2 {
        scrambled_table(case.capacity)
    } else {
        ensure_bijection(case.capacity / KV_BLOCK_TOKENS)
    };

    let q_dev = device.runtime().upload(q_host.clone())?;
    let k_dev = device.runtime().upload(k_host.clone())?;
    let v_dev = device.runtime().upload(v_host.clone())?;
    let table_dev = device.runtime().upload(table_host.clone())?;
    let meta_dev = device
        .runtime()
        .upload(vec![case.start, case.count, case.offset])?;
    let paged_out = device
        .runtime()
        .zeros::<f32>(case.lanes * case.heads * case.dim)?;
    let legacy_out = device
        .runtime()
        .zeros::<f32>(case.lanes * case.heads * case.dim)?;

    let mut support = Support::load(
        device,
        case.capacity,
        case.lanes,
        case.heads * case.dim,
        case.kv_heads * case.dim,
        Arithmetic::Bf16,
    )?;
    let geometry = (
        case.heads,
        case.kv_heads,
        case.dim,
        case.lanes,
        case.capacity,
    );

    let paged_graph = device.tile().capture(|scope| {
        support.record(
            scope,
            DecodeBuffers {
                output: buffer(&paged_out)?,
                query: buffer(&q_dev)?,
                cache: kv_cache((&k_dev, &v_dev), case.kv_heads, case.dim, [1.0, 1.0])?,
                metadata: buffer(&meta_dev)?,
                table: buffer(&table_dev)?,
            },
            geometry,
            case.window,
            settled(device)?,
        )
    })?;
    device.tile().sync(paged_graph.launch())?;

    verify_direct_bf16(device, &support, case)?;
    support.paged_bf16 = None;
    let legacy_graph = device.tile().capture(|scope| {
        support.record(
            scope,
            DecodeBuffers {
                output: buffer(&legacy_out)?,
                query: buffer(&q_dev)?,
                cache: kv_cache((&k_dev, &v_dev), case.kv_heads, case.dim, [1.0, 1.0])?,
                metadata: buffer(&meta_dev)?,
                table: buffer(&table_dev)?,
            },
            geometry,
            case.window,
            settled(device)?,
        )
    })?;
    device.tile().sync(legacy_graph.launch())?;

    let paged_actual = device.runtime().read(&paged_out)?;
    let legacy_actual = device.runtime().read(&legacy_out)?;
    let expected = causal_window_reference(&q_host, &k_host, &v_host, &table_host, case);
    assert_parity(case.dim, &paged_actual, &legacy_actual, &expected);
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires CUDA; run inside safe-run with --test-threads 1"]
fn paged_bf16_flashinfer_prefill_matches_reference_across_geometries_and_windows() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for case in [
        Case {
            heads: 8,
            kv_heads: 2,
            dim: 64,
            lanes: 64,
            capacity: 256,
            start: 65,
            count: 48,
            offset: 0,
            window: 0,
        },
        Case {
            heads: 16,
            kv_heads: 8,
            dim: 128,
            lanes: 64,
            capacity: 256,
            start: 64,
            count: 64,
            offset: 0,
            window: 0,
        },
        Case {
            heads: 16,
            kv_heads: 8,
            dim: 128,
            lanes: 64,
            capacity: 256,
            start: 35,
            count: 48,
            offset: -1,
            window: 32,
        },
        Case {
            heads: 24,
            kv_heads: 4,
            dim: 256,
            lanes: 64,
            capacity: 256,
            start: 65,
            count: 48,
            offset: 0,
            window: 0,
        },
        Case {
            heads: 16,
            kv_heads: 8,
            dim: 128,
            lanes: 64,
            capacity: 256,
            start: 10,
            count: 0,
            offset: 0,
            window: 0,
        },
    ] {
        verify_case(&device, case)?;
    }
    Ok(())
}

fn fp8_decode(code: u8) -> f32 {
    if code & 0x7f == 0x7f {
        return if code & 0x80 == 0 { 480.0 } else { -480.0 };
    }
    let exponent = (code >> 3) & 0x0f;
    let mantissa = code & 0x07;
    let value = if exponent == 0 {
        f32::from(mantissa) / 512.0
    } else {
        (1.0 + f32::from(mantissa) / 8.0) * 2.0_f32.powi(i32::from(exponent) - 7)
    };
    if code & 0x80 == 0 { value } else { -value }
}

fn fp8_encode(value: f32) -> f8e4m3fn {
    let magnitude = f64::from(value.abs().min(448.0));
    let mut best = 0_u8;
    let mut distance = f64::INFINITY;
    for code in 0_u8..=126 {
        let error = (f64::from(fp8_decode(code)) - magnitude).abs();
        if error < distance || (error.total_cmp(&distance).is_eq() && code.is_multiple_of(2)) {
            best = code;
            distance = error;
        }
    }
    f8e4m3fn(best | if value.is_sign_negative() { 0x80 } else { 0 })
}

fn fp8_causal_window_reference(
    q: &[f32],
    k: &[f8e4m3fn],
    v: &[f8e4m3fn],
    table: &[i32],
    scales: [f32; 2],
    case: Case,
) -> Vec<f64> {
    let [key_scale, value_scale] = scales;
    let count = usize::try_from(case.count.max(0)).expect("non-negative count");
    let end = if count == 0 {
        0
    } else {
        usize::try_from((case.start + case.offset + case.count).max(0))
            .expect("non-negative end")
            .min(case.capacity)
    };
    let group_size = case.heads / case.kv_heads;
    let inv_sqrt_d = 1.0f64 / f64::from(u16::try_from(case.dim).expect("dim fits u16")).sqrt();
    let mut out = vec![0.0f64; case.lanes * case.heads * case.dim];
    for row in 0..count {
        let q_pos_signed = case.start + case.offset + i32::try_from(row).expect("row fits i32");
        if q_pos_signed < 0 {
            continue;
        }
        let q_pos = usize::try_from(q_pos_signed).expect("non-negative position");
        if q_pos >= end {
            continue;
        }
        let min_pos = if case.window > 0 {
            (q_pos + 1).saturating_sub(usize::try_from(case.window).expect("window positive"))
        } else {
            0
        };
        for h in 0..case.heads {
            let kvh = h / group_size;
            let q_base = (row * case.heads + h) * case.dim;
            let mut scores = Vec::with_capacity(q_pos - min_pos + 1);
            let mut max_score = f64::NEG_INFINITY;
            for kv_pos in min_pos..=q_pos {
                let block =
                    usize::try_from(table[kv_pos / KV_BLOCK_TOKENS]).expect("valid physical page");
                let physical = block * KV_BLOCK_TOKENS + (kv_pos % KV_BLOCK_TOKENS);
                let k_base = (kvh * case.capacity + physical) * case.dim;
                let mut dot = 0.0f64;
                for d in 0..case.dim {
                    let qv = f64::from(fp8_decode(fp8_encode(q[q_base + d]).0));
                    let kv = f64::from(fp8_decode(k[k_base + d].0)) * f64::from(key_scale);
                    dot = f64::mul_add(qv, kv, dot);
                }
                let logit = dot * inv_sqrt_d;
                max_score = max_score.max(logit);
                scores.push((kv_pos, logit));
            }
            let mut sum_exp = 0.0f64;
            for (_, s) in &mut scores {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            for d in 0..case.dim {
                let mut acc = 0.0f64;
                for &(kv_pos, weight) in &scores {
                    let block = usize::try_from(table[kv_pos / KV_BLOCK_TOKENS])
                        .expect("valid physical page");
                    let physical = block * KV_BLOCK_TOKENS + (kv_pos % KV_BLOCK_TOKENS);
                    let v_base = (kvh * case.capacity + physical) * case.dim;
                    let vv = f64::from(fp8_decode(v[v_base + d].0)) * f64::from(value_scale);
                    acc = f64::mul_add(weight, vv, acc);
                }
                out[q_base + d] = acc / sum_exp;
            }
        }
    }
    out
}

fn verify_fp8_case(device: &CudaDevice, case: Case, scales: [f32; 2]) -> Result<()> {
    let q_host: Vec<f32> = (0..case.lanes * case.heads * case.dim)
        .map(|i| deterministic_value(i + 3, 0.1))
        .collect();
    let k_host: Vec<f8e4m3fn> = (0..case.kv_heads * case.capacity * case.dim)
        .map(|i| fp8_encode(deterministic_value(i * 3 + 7, 0.15)))
        .collect();
    let v_host: Vec<f8e4m3fn> = (0..case.kv_heads * case.capacity * case.dim)
        .map(|i| fp8_encode(deterministic_value(i * 5 + 11, 0.12)))
        .collect();
    let table_host = ensure_bijection(case.capacity / KV_BLOCK_TOKENS);
    let q_dev = device.runtime().upload(q_host.clone())?;
    let k_dev = device.runtime().upload(k_host.clone())?;
    let v_dev = device.runtime().upload(v_host.clone())?;
    let table_dev = device.runtime().upload(table_host.clone())?;
    let meta_dev = device
        .runtime()
        .upload(vec![case.start, case.count, case.offset])?;
    let paged_out = device
        .runtime()
        .zeros::<f32>(case.lanes * case.heads * case.dim)?;
    let legacy_out = device
        .runtime()
        .zeros::<f32>(case.lanes * case.heads * case.dim)?;
    let mut support = Support::load(
        device,
        case.capacity,
        case.lanes,
        case.heads * case.dim,
        case.kv_heads * case.dim,
        Arithmetic::Bf16,
    )?;
    assert!(
        support.paged_fp8.is_some(),
        "expected native FP8-MMA kernels on this SM89+ GPU"
    );
    let geometry = (
        case.heads,
        case.kv_heads,
        case.dim,
        case.lanes,
        case.capacity,
    );
    let paged_graph = device.tile().capture(|scope| {
        support.record(
            scope,
            DecodeBuffers {
                output: buffer(&paged_out)?,
                query: buffer(&q_dev)?,
                cache: kv_cache((&k_dev, &v_dev), case.kv_heads, case.dim, scales)?,
                metadata: buffer(&meta_dev)?,
                table: buffer(&table_dev)?,
            },
            geometry,
            case.window,
            settled(device)?,
        )
    })?;
    device.tile().sync(paged_graph.launch())?;

    support.paged_fp8 = None;
    let legacy_graph = device.tile().capture(|scope| {
        support.record(
            scope,
            DecodeBuffers {
                output: buffer(&legacy_out)?,
                query: buffer(&q_dev)?,
                cache: kv_cache((&k_dev, &v_dev), case.kv_heads, case.dim, scales)?,
                metadata: buffer(&meta_dev)?,
                table: buffer(&table_dev)?,
            },
            geometry,
            case.window,
            settled(device)?,
        )
    })?;
    device.tile().sync(legacy_graph.launch())?;

    let paged_actual = device.runtime().read(&paged_out)?;
    let legacy_actual = device.runtime().read(&legacy_out)?;
    let expected =
        fp8_causal_window_reference(&q_host, &k_host, &v_host, &table_host, scales, case);
    assert_fp8_parity(case, &paged_actual, &legacy_actual, &expected);
    Ok(())
}

fn assert_fp8_parity(case: Case, paged_actual: &[f32], legacy_actual: &[f32], expected: &[f64]) {
    let row_elems = case.heads * case.dim;
    let mut max_vs_ref = 0.0f64;
    let mut max_vs_legacy = 0.0f32;
    let mut worst = (0usize, 0.0f32, 0.0f32, 0.0f64);
    for (idx, ((&got, &leg), &want)) in paged_actual
        .iter()
        .zip(legacy_actual)
        .zip(expected)
        .enumerate()
    {
        assert!(
            got.is_finite(),
            "non-finite FP8 paged output at {idx}: {got}"
        );
        let row = i32::try_from(idx / row_elems).expect("row fits i32");
        if row >= case.count || case.start + case.offset + row < 0 {
            assert_eq!(got, 0.0, "inactive row {row} must be exact zero at {idx}");
        }
        let err = (f64::from(got) - want).abs();
        if err > max_vs_ref {
            max_vs_ref = err;
            worst = (idx, got, leg, want);
        }
        max_vs_legacy = max_vs_legacy.max((got - leg).abs());
    }
    let wrow = worst.0 / row_elems;
    let wh = (worst.0 % row_elems) / case.dim;
    let wd = worst.0 % case.dim;
    let (tol_ref, tol_leg) = if case.dim == 64 {
        // `head_dim = 64` falls back to the legacy BF16 bridge because FlashInfer's FP8 path
        // requires `SwizzleMode::k128B`; keep strict parity against that bridge as well.
        (2.5e-2, 1.0e-6)
    } else {
        (2.5e-2, 2.5e-2)
    };
    assert!(
        max_vs_ref <= tol_ref,
        "paged FP8-MMA drifted from f64 reference: dim={} window={} max_vs_ref={max_vs_ref} worst=(row={wrow},h={wh},d={wd},got={},leg={},want={})",
        case.dim,
        case.window,
        worst.1,
        worst.2,
        worst.3,
    );
    assert!(
        max_vs_legacy <= tol_leg,
        "paged FP8-MMA drifted from legacy BF16-bridge: dim={} window={} max_vs_legacy={max_vs_legacy}",
        case.dim,
        case.window,
    );
}

#[test]
#[ignore = "cuda-device: requires CUDA; run inside safe-run with --test-threads 1"]
fn paged_fp8_flashinfer_prefill_matches_reference_across_geometries_and_windows() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let scales = [0.25f32, 0.5f32];
    for case in [
        Case {
            heads: 8,
            kv_heads: 2,
            dim: 64,
            lanes: 64,
            capacity: 256,
            start: 65,
            count: 48,
            offset: 0,
            window: 0,
        },
        Case {
            heads: 16,
            kv_heads: 8,
            dim: 128,
            lanes: 64,
            capacity: 256,
            start: 64,
            count: 64,
            offset: 0,
            window: 0,
        },
        Case {
            heads: 16,
            kv_heads: 8,
            dim: 128,
            lanes: 64,
            capacity: 256,
            start: 35,
            count: 48,
            offset: -1,
            window: 32,
        },
        Case {
            heads: 24,
            kv_heads: 4,
            dim: 256,
            lanes: 64,
            capacity: 256,
            start: 65,
            count: 48,
            offset: 0,
            window: 0,
        },
        Case {
            heads: 16,
            kv_heads: 8,
            dim: 128,
            lanes: 64,
            capacity: 256,
            start: 10,
            count: 0,
            offset: 0,
            window: 0,
        },
    ] {
        verify_fp8_case(&device, case, scales)?;
    }
    Ok(())
}

/// E2M1 magnitudes by code.
const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
/// What the NVFP4 staging kernel divides decoded values by before rounding them to FP8.
const NVFP4_STAGE_DIVISOR: f32 = 8.0;
const NVFP4_BLOCK: usize = 16;

/// Deterministic NVFP4 pages `[kv_heads, capacity, dim * 9 / 16]`, and the FP8 values the
/// staging kernel derives from them, `[kv_heads, capacity, dim]`, scaled by
/// `NVFP4_STAGE_DIVISOR` times the global scale.
fn nvfp4_pages(case: Case, salt: usize) -> (Vec<u8>, Vec<f8e4m3fn>) {
    let row_bytes = case.dim / 2 + case.dim / NVFP4_BLOCK;
    let rows = case.kv_heads * case.capacity;
    let mut bytes = vec![0u8; rows * row_bytes];
    let mut staged = Vec::with_capacity(rows * case.dim);
    for (row, encoded) in bytes.chunks_exact_mut(row_bytes).enumerate() {
        for (index, byte) in encoded.iter_mut().enumerate() {
            let seed = (row * row_bytes + index) * 37 + salt;
            *byte = if index < case.dim / 2 {
                u8::try_from(seed % 256).expect("a byte")
            } else {
                // Normal UE4M3 scales from 1/8 to 1.875: values span the FP8 case's range.
                u8::try_from(0x28 + seed % 0x18).expect("a scale")
            };
        }
        for column in 0..case.dim {
            let code = (encoded[column / 2] >> ((column % 2) * 4)) & 0xF;
            let scale = fp8_decode(encoded[case.dim / 2 + column / NVFP4_BLOCK]);
            let magnitude = E2M1[usize::from(code & 7)] * scale / NVFP4_STAGE_DIVISOR;
            staged.push(fp8_encode(if code & 8 == 0 {
                magnitude
            } else {
                -magnitude
            }));
        }
    }
    (bytes, staged)
}

fn verify_nvfp4_case(device: &CudaDevice, case: Case, globals: [f32; 2]) -> Result<()> {
    let q_host: Vec<f32> = (0..case.lanes * case.heads * case.dim)
        .map(|i| deterministic_value(i + 3, 0.1))
        .collect();
    let (k_bytes, k_staged) = nvfp4_pages(case, 7);
    let (v_bytes, v_staged) = nvfp4_pages(case, 11);
    let table_host = ensure_bijection(case.capacity / KV_BLOCK_TOKENS);
    let q_dev = device.runtime().upload(q_host.clone())?;
    let k_dev = device.runtime().upload(k_bytes)?;
    let v_dev = device.runtime().upload(v_bytes)?;
    let table_dev = device.runtime().upload(table_host.clone())?;
    let meta_dev = device
        .runtime()
        .upload(vec![case.start, case.count, case.offset])?;
    let out = device
        .runtime()
        .zeros::<f32>(case.lanes * case.heads * case.dim)?;
    let support = Support::load(
        device,
        case.capacity,
        case.lanes,
        case.heads * case.dim,
        case.kv_heads * case.dim,
        Arithmetic::Bf16,
    )?;
    let cache = KvCache {
        buffers: KvBuffers::NvFp4 {
            keys: buffer(&k_dev)?.nvfp4_kv(),
            values: buffer(&v_dev)?.nvfp4_kv(),
        },
        groups: case.kv_heads,
        dim: case.dim,
        scales: globals,
    };
    let geometry = (
        case.heads,
        case.kv_heads,
        case.dim,
        case.lanes,
        case.capacity,
    );
    let graph = device.tile().capture(|scope| {
        support.record(
            scope,
            DecodeBuffers {
                output: buffer(&out)?,
                query: buffer(&q_dev)?,
                cache,
                metadata: buffer(&meta_dev)?,
                table: buffer(&table_dev)?,
            },
            geometry,
            case.window,
            settled(device)?,
        )
    })?;
    device.tile().sync(graph.launch())?;
    let actual = device.runtime().read(&out)?;
    let expected = fp8_causal_window_reference(
        &q_host,
        &k_staged,
        &v_staged,
        &table_host,
        globals.map(|global| global * NVFP4_STAGE_DIVISOR),
        case,
    );
    let row_elems = case.heads * case.dim;
    for (index, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            got.is_finite(),
            "non-finite NVFP4 prefill output at {index}"
        );
        let row = i32::try_from(index / row_elems).expect("row fits i32");
        if row >= case.count || case.start + case.offset + row < 0 {
            assert_eq!(got, 0.0, "inactive row {row} must be exact zero at {index}");
        }
        assert!(
            (f64::from(got) - want).abs() <= 2.5e-2,
            "NVFP4 staged prefill drift at {index} (dim {}): {got} vs {want}",
            case.dim
        );
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires CUDA; run inside safe-run with --test-threads 1"]
fn nvfp4_staged_flashinfer_prefill_matches_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let globals = [0.25f32 / 6.0, 0.5f32 / 6.0];
    for case in [
        Case {
            heads: 16,
            kv_heads: 8,
            dim: 128,
            lanes: 64,
            capacity: 256,
            start: 35,
            count: 48,
            offset: -1,
            window: 32,
        },
        Case {
            heads: 24,
            kv_heads: 4,
            dim: 256,
            lanes: 64,
            capacity: 256,
            start: 65,
            count: 48,
            offset: 0,
            window: 0,
        },
        Case {
            heads: 16,
            kv_heads: 8,
            dim: 128,
            lanes: 64,
            capacity: 256,
            start: 10,
            count: 0,
            offset: 0,
            window: 0,
        },
    ] {
        verify_nvfp4_case(&device, case, globals)?;
    }
    Ok(())
}

struct RaggedDeviceDesc {
    header: Allocation<i32>,
    row_meta: Allocation<i32>,
    q_indptr: Allocation<i32>,
    kv_indptr: Allocation<i32>,
    kv_indices: Allocation<i32>,
    kv_last_page_len: Allocation<i32>,
    kv_len_arr: Allocation<i32>,
    request_indices: Allocation<i32>,
    qo_tile_indices: Allocation<i32>,
    kv_tile_indices: Allocation<i32>,
}

impl RaggedDeviceDesc {
    fn upload(device: &CudaDevice, packed: &PackedRaggedBuffers) -> Result<Self> {
        let rt = device.runtime();
        Ok(Self {
            header: rt.upload(packed.header.to_vec())?,
            row_meta: rt.upload(packed.row_meta.clone())?,
            q_indptr: rt.upload(packed.q_indptr.clone())?,
            kv_indptr: rt.upload(packed.kv_indptr.clone())?,
            kv_indices: rt.upload(packed.kv_indices.clone())?,
            kv_last_page_len: rt.upload(packed.kv_last_page_len.clone())?,
            kv_len_arr: rt.upload(packed.kv_len_arr.clone())?,
            request_indices: rt.upload(packed.request_indices.clone())?,
            qo_tile_indices: rt.upload(packed.qo_tile_indices.clone())?,
            kv_tile_indices: rt.upload(packed.kv_tile_indices.clone())?,
        })
    }

    fn as_descriptor(&self) -> Result<RaggedDescriptor<'_>> {
        Ok(RaggedDescriptor {
            header: buffer(&self.header)?,
            row_meta: buffer(&self.row_meta)?,
            q_indptr: buffer(&self.q_indptr)?,
            kv_indptr: buffer(&self.kv_indptr)?,
            kv_indices: buffer(&self.kv_indices)?,
            kv_last_page_len: buffer(&self.kv_last_page_len)?,
            kv_len_arr: buffer(&self.kv_len_arr)?,
            request_indices: buffer(&self.request_indices)?,
            qo_tile_indices: buffer(&self.qo_tile_indices)?,
            kv_tile_indices: buffer(&self.kv_tile_indices)?,
        })
    }
}

fn build_mixed_ragged_batch(
    (heads, kv_heads, lanes, capacity, cta_tile_q): (usize, usize, usize, usize, usize),
) -> PackedRaggedBuffers {
    let total_pages = capacity / KV_BLOCK_TOKENS;
    let perm = ensure_bijection(total_pages);
    let p0: Vec<u32> = perm[0..3]
        .iter()
        .map(|&p| u32::try_from(p).expect("page fits u32"))
        .collect();
    let p1: Vec<u32> = perm[3..6]
        .iter()
        .map(|&p| u32::try_from(p).expect("page fits u32"))
        .collect();
    let p2: Vec<u32> = perm[6..8]
        .iter()
        .map(|&p| u32::try_from(p).expect("page fits u32"))
        .collect();
    let t0: Vec<u32> = (0..19u32).collect();
    let pos0: Vec<u32> = (50..69u32).collect();
    let t1 = [42u32];
    let pos1 = [72u32];
    let t2: Vec<u32> = (100..104u32).collect();
    let pos2: Vec<u32> = (40..44u32).collect();
    let inputs = [
        SegmentInput {
            slot_id: 2,
            role: SegmentRole::Prefill,
            tokens: &t0,
            rotary_positions: &pos0,
            readout_count: 1,
            kv_len: 69,
            pages: &p0,
        },
        SegmentInput {
            slot_id: 0,
            role: SegmentRole::Decode,
            tokens: &t1,
            rotary_positions: &pos1,
            readout_count: 1,
            kv_len: 73,
            pages: &p1,
        },
        SegmentInput {
            slot_id: 1,
            role: SegmentRole::Verify,
            tokens: &t2,
            rotary_positions: &pos2,
            readout_count: 4,
            kv_len: 44,
            pages: &p2,
        },
    ];
    let mut packed = PackedRaggedBuffers::default();
    let geometry = RaggedGeometry {
        max_rows: lanes,
        max_readouts: 8,
        page_tokens: KV_BLOCK_TOKENS,
        vocabulary: 256,
        group_size: heads / kv_heads,
        cta_tile_q,
    };
    let _ = pack_into(&inputs, geometry, &mut packed).expect("pack mixed ragged batch");
    packed
}

fn ragged_causal_window_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    packed: &PackedRaggedBuffers,
    (heads, kv_heads, dim, lanes, capacity): (usize, usize, usize, usize, usize),
    window: i32,
) -> Vec<f64> {
    let group_size = heads / kv_heads;
    let inv_sqrt_d = 1.0f64 / f64::from(u16::try_from(dim).expect("dim fits u16")).sqrt();
    let mut out = vec![0.0f64; lanes * heads * dim];
    for (seg_idx, seg) in packed.segments.iter().enumerate() {
        let page_start = usize::try_from(packed.kv_indptr[seg_idx]).expect("page start");
        let page_end = usize::try_from(packed.kv_indptr[seg_idx + 1]).expect("page end");
        let pages = &packed.kv_indices[page_start..page_end];
        for local_q in 0..seg.q_len {
            let row = seg.q_start + local_q;
            let q_pos = seg.kv_len - seg.q_len + local_q;
            let min_pos = if window > 0 {
                let win = usize::try_from(window).expect("positive window");
                (q_pos + 1).saturating_sub(win)
            } else {
                0
            };
            for h in 0..heads {
                let kvh = h / group_size;
                let q_base = (row * heads + h) * dim;
                let mut scores = Vec::with_capacity(q_pos - min_pos + 1);
                let mut max_score = f64::NEG_INFINITY;
                for kv_pos in min_pos..=q_pos {
                    let phys_page =
                        usize::try_from(pages[kv_pos / KV_BLOCK_TOKENS]).expect("phys page");
                    let phys_row = phys_page * KV_BLOCK_TOKENS + (kv_pos % KV_BLOCK_TOKENS);
                    let k_base = (kvh * capacity + phys_row) * dim;
                    let mut dot = 0.0f64;
                    for d in 0..dim {
                        dot = f64::mul_add(f64::from(q[q_base + d]), f64::from(k[k_base + d]), dot);
                    }
                    let scaled = dot * inv_sqrt_d;
                    if scaled > max_score {
                        max_score = scaled;
                    }
                    scores.push((phys_row, scaled));
                }
                let mut sum_exp = 0.0f64;
                for (_, s) in &mut scores {
                    *s = (*s - max_score).exp();
                    sum_exp += *s;
                }
                let o_base = (row * heads + h) * dim;
                for d in 0..dim {
                    let mut acc = 0.0f64;
                    for &(phys_row, weight) in &scores {
                        let v_base = (kvh * capacity + phys_row) * dim;
                        acc = f64::mul_add(weight, f64::from(v[v_base + d]), acc);
                    }
                    out[o_base + d] = acc / sum_exp;
                }
            }
        }
    }
    out
}

fn check_ragged_bf16_case(
    device: &CudaDevice,
    (heads, kv_heads, dim, lanes, capacity): (usize, usize, usize, usize, usize),
    window: i32,
    direct_bf16: bool,
) -> Result<()> {
    let packed = build_mixed_ragged_batch((heads, kv_heads, lanes, capacity, 64));
    let desc_dev = RaggedDeviceDesc::upload(device, &packed)?;
    let q_f32: Vec<f32> = (0..lanes * heads * dim)
        .map(|i| deterministic_value(i + 5, 0.1))
        .collect();
    let k_bf16: Vec<bf16> = (0..kv_heads * capacity * dim)
        .map(|i| bf16::from_f32(deterministic_value(i + 13, 0.08)))
        .collect();
    let v_bf16: Vec<bf16> = (0..kv_heads * capacity * dim)
        .map(|i| bf16::from_f32(deterministic_value(i + 29, 0.08)))
        .collect();
    let k_dev = device.runtime().upload(k_bf16.clone())?;
    let v_dev = device.runtime().upload(v_bf16.clone())?;
    let support = Support::load(
        device,
        capacity,
        lanes,
        heads * dim,
        kv_heads * dim,
        Arithmetic::Bf16,
    )?;
    let cache = kv_cache((&k_dev, &v_dev), kv_heads, dim, [1.0, 1.0])?;
    let actual: Vec<f32> = if direct_bf16 {
        let q_bf16: Vec<bf16> = q_f32.iter().copied().map(bf16::from_f32).collect();
        let q_dev = device.runtime().upload(q_bf16)?;
        let out_dev = device
            .runtime()
            .upload(vec![bf16::from_f32(-7.0); lanes * heads * dim])?;
        let graph = device.tile().capture(|scope| {
            support.record_ragged_bf16(
                scope,
                &RaggedBf16Buffers {
                    output: buffer(&out_dev)?,
                    query: buffer(&q_dev)?,
                    cache,
                    descriptor: desc_dev.as_descriptor()?,
                },
                (heads, kv_heads, dim, lanes),
                window,
            )
        })?;
        device.tile().sync(graph.launch())?;
        device
            .runtime()
            .read(&out_dev)?
            .into_iter()
            .map(bf16::to_f32)
            .collect()
    } else {
        let q_dev = device.runtime().upload(q_f32.clone())?;
        let out_dev = device
            .runtime()
            .upload(vec![-7.0f32; lanes * heads * dim])?;
        let graph = device.tile().capture(|scope| {
            support.record_ragged(
                scope,
                &RaggedBuffers {
                    output: buffer(&out_dev)?,
                    query: buffer(&q_dev)?,
                    cache,
                    descriptor: desc_dev.as_descriptor()?,
                },
                (heads, kv_heads, dim, lanes),
                window,
            )
        })?;
        device.tile().sync(graph.launch())?;
        device.runtime().read(&out_dev)?
    };
    let q_ref: Vec<f32> = q_f32.iter().map(|&x| bf16::from_f32(x).to_f32()).collect();
    let k_ref: Vec<f32> = k_bf16.iter().copied().map(bf16::to_f32).collect();
    let v_ref: Vec<f32> = v_bf16.iter().copied().map(bf16::to_f32).collect();
    let expected = ragged_causal_window_reference(
        &q_ref,
        &k_ref,
        &v_ref,
        &packed,
        (heads, kv_heads, dim, lanes, capacity),
        window,
    );
    let total_tokens = usize::try_from(packed.header[3]).expect("total tokens");
    let row_elems = heads * dim;
    for (idx, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
        assert!(got.is_finite(), "non-finite ragged BF16 output at {idx}");
        let row = idx / row_elems;
        if row >= total_tokens {
            assert_eq!(got, 0.0, "inactive ragged row {row} must be exact zero");
        } else {
            assert!(
                (f64::from(got) - want).abs() <= 1.2e-2,
                "ragged BF16 mismatch d={dim} win={window} direct={direct_bf16} idx={idx}: {got} vs {want}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires CUDA; run inside safe-run with --test-threads 1"]
fn ragged_paged_bf16_flashinfer_matches_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for &dim in &[64usize, 128, 256] {
        let shape = (16, 4, dim, 32, 256);
        check_ragged_bf16_case(&device, shape, 0, false)?;
        check_ragged_bf16_case(&device, shape, 0, true)?;
        check_ragged_bf16_case(&device, shape, 24, false)?;
    }
    Ok(())
}

fn assert_ragged_fp8_parity(
    actual: &[f32],
    (q_host, k_ref, v_ref): (&[f32], &[f32], &[f32]),
    packed: &PackedRaggedBuffers,
    (heads, kv_heads, dim, lanes, capacity): (usize, usize, usize, usize, usize),
    window: i32,
    label: &str,
) {
    let q_ref: Vec<f32> = q_host
        .iter()
        .map(|&v| fp8_decode(fp8_encode(v).0))
        .collect();
    let expected = ragged_causal_window_reference(
        &q_ref,
        k_ref,
        v_ref,
        packed,
        (heads, kv_heads, dim, lanes, capacity),
        window,
    );
    let total_tokens = usize::try_from(packed.header[3]).expect("total tokens");
    let row_elems = heads * dim;
    for (idx, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
        assert!(got.is_finite(), "non-finite {label} output at {idx}");
        let row = idx / row_elems;
        if row >= total_tokens {
            assert_eq!(got, 0.0, "inactive ragged row {row} must be exact zero");
        } else {
            assert!(
                (f64::from(got) - want).abs() <= 3.5e-2,
                "{label} mismatch d={dim} win={window} idx={idx}: {got} vs {want}"
            );
        }
    }
}

fn check_ragged_nvfp4_case(device: &CudaDevice, dim: usize, window: i32) -> Result<()> {
    let (heads, kv_heads, lanes, capacity) = (16, 4, 32, 256);
    let packed = build_mixed_ragged_batch((heads, kv_heads, lanes, capacity, 16));
    let desc_dev = RaggedDeviceDesc::upload(device, &packed)?;
    let q_host: Vec<f32> = (0..lanes * heads * dim)
        .map(|i| deterministic_value(i + 3, 0.1))
        .collect();
    let q_dev = device.runtime().upload(q_host.clone())?;
    let out_dev = device
        .runtime()
        .upload(vec![-7.0f32; lanes * heads * dim])?;
    let support = Support::load(
        device,
        capacity,
        lanes,
        heads * dim,
        kv_heads * dim,
        Arithmetic::Bf16,
    )?;
    let globals = [0.25f32 / 6.0, 0.5f32 / 6.0];
    let case_geom = Case {
        heads,
        kv_heads,
        dim,
        lanes,
        capacity,
        start: 0,
        count: 0,
        offset: 0,
        window,
    };
    let (k_bytes, k_staged) = nvfp4_pages(case_geom, 7);
    let (v_bytes, v_staged) = nvfp4_pages(case_geom, 11);
    let k_dev = device.runtime().upload(k_bytes)?;
    let v_dev = device.runtime().upload(v_bytes)?;
    let cache = KvCache {
        buffers: KvBuffers::NvFp4 {
            keys: buffer(&k_dev)?.nvfp4_kv(),
            values: buffer(&v_dev)?.nvfp4_kv(),
        },
        groups: kv_heads,
        dim,
        scales: globals,
    };
    let graph = device.tile().capture(|scope| {
        support.record_ragged(
            scope,
            &RaggedBuffers {
                output: buffer(&out_dev)?,
                query: buffer(&q_dev)?,
                cache,
                descriptor: desc_dev.as_descriptor()?,
            },
            (heads, kv_heads, dim, lanes),
            window,
        )
    })?;
    device.tile().sync(graph.launch())?;
    let actual = device.runtime().read(&out_dev)?;
    let (eff_k, eff_v) = (
        globals[0] * NVFP4_STAGE_DIVISOR,
        globals[1] * NVFP4_STAGE_DIVISOR,
    );
    let k_ref: Vec<f32> = k_staged
        .into_iter()
        .map(|b| fp8_decode(b.0) * eff_k)
        .collect();
    let v_ref: Vec<f32> = v_staged
        .into_iter()
        .map(|b| fp8_decode(b.0) * eff_v)
        .collect();
    assert_ragged_fp8_parity(
        &actual,
        (&q_host, &k_ref, &v_ref),
        &packed,
        (heads, kv_heads, dim, lanes, capacity),
        window,
        "ragged NVFP4",
    );
    Ok(())
}

fn check_ragged_fp8_case(device: &CudaDevice, dim: usize, window: i32) -> Result<()> {
    let (heads, kv_heads, lanes, capacity) = (16, 4, 32, 256);
    let packed = build_mixed_ragged_batch((heads, kv_heads, lanes, capacity, 16));
    let desc_dev = RaggedDeviceDesc::upload(device, &packed)?;
    let q_host: Vec<f32> = (0..lanes * heads * dim)
        .map(|i| deterministic_value(i + 3, 0.1))
        .collect();
    let q_dev = device.runtime().upload(q_host.clone())?;
    let out_dev = device
        .runtime()
        .upload(vec![-7.0f32; lanes * heads * dim])?;
    let support = Support::load(
        device,
        capacity,
        lanes,
        heads * dim,
        kv_heads * dim,
        Arithmetic::Bf16,
    )?;
    let scales = [0.25f32, 0.5f32];
    let k_fp8: Vec<f8e4m3fn> = (0..kv_heads * capacity * dim)
        .map(|i| fp8_encode(deterministic_value(i + 17, 0.12)))
        .collect();
    let v_fp8: Vec<f8e4m3fn> = (0..kv_heads * capacity * dim)
        .map(|i| fp8_encode(deterministic_value(i + 31, 0.12)))
        .collect();
    let k_dev = device.runtime().upload(k_fp8.clone())?;
    let v_dev = device.runtime().upload(v_fp8.clone())?;
    let cache = kv_cache((&k_dev, &v_dev), kv_heads, dim, scales)?;
    let graph = device.tile().capture(|scope| {
        support.record_ragged(
            scope,
            &RaggedBuffers {
                output: buffer(&out_dev)?,
                query: buffer(&q_dev)?,
                cache,
                descriptor: desc_dev.as_descriptor()?,
            },
            (heads, kv_heads, dim, lanes),
            window,
        )
    })?;
    device.tile().sync(graph.launch())?;
    let actual = device.runtime().read(&out_dev)?;
    let k_ref: Vec<f32> = k_fp8
        .into_iter()
        .map(|b| fp8_decode(b.0) * scales[0])
        .collect();
    let v_ref: Vec<f32> = v_fp8
        .into_iter()
        .map(|b| fp8_decode(b.0) * scales[1])
        .collect();
    assert_ragged_fp8_parity(
        &actual,
        (&q_host, &k_ref, &v_ref),
        &packed,
        (heads, kv_heads, dim, lanes, capacity),
        window,
        "ragged FP8",
    );
    Ok(())
}

fn verify_hoisted_bf16_case(
    device: &CudaDevice,
    support: &Support,
    (q_host, k_host, v_host, table_host): (&[f32], &[bf16], &[bf16], &[i32]),
    (q_dev, k_dev, v_dev, table_dev): (
        &Allocation<bf16>,
        &Allocation<bf16>,
        &Allocation<bf16>,
        &Allocation<i32>,
    ),
    case: Case,
    variant: Variant,
) -> Result<()> {
    let geometry = (
        case.heads,
        case.kv_heads,
        case.dim,
        case.lanes,
        case.capacity,
    );
    let meta_dev = device
        .runtime()
        .upload(vec![case.start, case.count, case.offset])?;
    let sentinel = vec![bf16::from_f32(77.0); case.lanes * case.heads * case.dim];
    let out_layer0 = device.runtime().upload(sentinel.clone())?;
    let out_layer1 = device.runtime().upload(sentinel)?;
    let (graph_res, trace) = capture_trace::record(|| {
        device.tile().capture(|scope| {
            let cache0 = kv_cache((k_dev, v_dev), case.kv_heads, case.dim, [1.0, 1.0])?;
            support.record_bf16(
                scope,
                DecodeBf16Buffers {
                    output: buffer(&out_layer0)?,
                    query: buffer(q_dev)?,
                    cache: cache0,
                    metadata: buffer(&meta_dev)?,
                    table: buffer(table_dev)?,
                },
                geometry,
                case.window,
                variant,
                UsedHeader::Emit,
            )?;
            let cache1 = kv_cache((k_dev, v_dev), case.kv_heads, case.dim, [1.0, 1.0])?;
            support.record_bf16(
                scope,
                DecodeBf16Buffers {
                    output: buffer(&out_layer1)?,
                    query: buffer(q_dev)?,
                    cache: cache1,
                    metadata: buffer(&meta_dev)?,
                    table: buffer(table_dev)?,
                },
                geometry,
                case.window,
                variant,
                UsedHeader::Prepared,
            )
        })
    });
    let graph = graph_res?;
    // Layer 0 emits [prepare_fi_used, prefill, zero_inactive] (3) and layer 1 skips prepare_fi_used (2).
    assert_eq!(
        trace.total_launches(),
        5,
        "expected hoisted prepare_fi_used to reduce 2-layer BF16 graph from 6 to 5 launches"
    );
    device.tile().sync(graph.launch())?;
    let actual0 = device.runtime().read(&out_layer0)?;
    let actual1 = device.runtime().read(&out_layer1)?;
    assert_eq!(
        actual0, actual1,
        "hoisted UsedHeader::Prepared diverged from UsedHeader::Emit for count={} offset={}",
        case.count, case.offset
    );
    let expected = causal_window_reference(q_host, k_host, v_host, table_host, case);
    let row_elems = case.heads * case.dim;
    for (idx, (&got, &want)) in actual1.iter().zip(&expected).enumerate() {
        let row = i32::try_from(idx / row_elems).expect("row fits i32");
        let pos = case.start + case.offset + row;
        if row >= case.count || pos < 0 {
            assert_eq!(
                got.to_bits(),
                0,
                "inactive row {row} pos {pos} not zeroed at {idx}: {}",
                got.to_f32()
            );
        } else {
            assert!(
                (f64::from(got.to_f32()) - want).abs() <= 0.05,
                "active row {row} pos {pos} drift at {idx}: {} vs {want}",
                got.to_f32()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires CUDA; run inside safe-run with --test-threads 1"]
fn direct_bf16_hoisted_prepare_used_and_zero_inactive_fast_path_match_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let (heads, kv_heads, dim, lanes, capacity) = (16, 4, 128, 64, 256);
    let support = Support::load(
        &device,
        capacity,
        lanes,
        heads * dim,
        kv_heads * dim,
        Arithmetic::Bf16,
    )?;
    let q_host: Vec<f32> = (0..lanes * heads * dim)
        .map(|i| deterministic_value(i + 5, 0.05))
        .collect();
    let k_host: Vec<bf16> = (0..kv_heads * capacity * dim)
        .map(|i| bf16::from_f32(deterministic_value(i * 3 + 11, 0.04)))
        .collect();
    let v_host: Vec<bf16> = (0..kv_heads * capacity * dim)
        .map(|i| bf16::from_f32(deterministic_value(i * 7 + 13, 0.05)))
        .collect();
    let table_host = ensure_bijection(capacity / KV_BLOCK_TOKENS);
    let q_dev = device
        .runtime()
        .upload(q_host.iter().map(|&v| bf16::from_f32(v)).collect())?;
    let k_dev = device.runtime().upload(k_host.clone())?;
    let v_dev = device.runtime().upload(v_host.clone())?;
    let table_dev = device.runtime().upload(table_host.clone())?;
    let variant = settled(&device)?;
    // Covers: full chunk (fast-path early exit), partial tail, negative offset with non-negative
    // base position, all-negative lead positions (both lead == count and lead > count), and empty.
    for (start, count, offset) in [
        (64, 64, 0),
        (32, 37, 0),
        (16, 48, -3),
        (0, 3, -3),
        (0, 1, -5),
        (0, 0, 0),
    ] {
        let case = Case {
            heads,
            kv_heads,
            dim,
            lanes,
            capacity,
            start,
            count,
            offset,
            window: 0,
        };
        verify_hoisted_bf16_case(
            &device,
            &support,
            (&q_host, &k_host, &v_host, &table_host),
            (&q_dev, &k_dev, &v_dev, &table_dev),
            case,
            variant,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires CUDA; run inside safe-run with --test-threads 1"]
fn ragged_paged_fp8_and_nvfp4_flashinfer_matches_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for &dim in &[128usize, 256] {
        for &window in &[0i32, 24] {
            check_ragged_fp8_case(&device, dim, window)?;
            check_ragged_nvfp4_case(&device, dim, window)?;
        }
    }
    Ok(())
}
