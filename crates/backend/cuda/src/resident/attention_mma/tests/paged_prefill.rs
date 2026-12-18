use super::super::catalog::Variant;
use super::super::{Arithmetic, Support};
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::bf16;
use crate::resident::buffers::{buffer, kv_cache};
use infer_core::Result;
use infer_cuda_kernels::contract::{DecodeBf16Buffers, DecodeBuffers};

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
    let out = device
        .runtime()
        .zeros::<bf16>(case.lanes * case.heads * case.dim)?;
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
            Variant::FlashInfer,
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
            Variant::FlashInfer,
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
            Variant::FlashInfer,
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
