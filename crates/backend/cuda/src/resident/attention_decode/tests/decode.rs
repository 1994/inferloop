use super::super::kernels;
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::CudaDevice;
use crate::device::device_error;
use crate::kernel_source::kernels as tile_kernels;
use crate::kernel_source::runtime::Allocation;
use crate::resident::buffers::cutile;
use cuda_core::f8e4m3fn;
use cutile::bench::BenchOptions as CutileBenchOptions;
use cutile::cutile_compiler::hints::CompileOptions;
use cutile::error::tensor_error;
use cutile::half::bf16;
use cutile::prelude::*;
use infer_cuda_kernels::contract::{
    AppendBuffers, DecodeBuffers, DecodePlan, Kernels, KvBuffers, KvCache, LanesAppendPlan,
    LanesDecodePlan, Partials, SplitDecodePlan,
};
use std::error::Error;

/// Identity block table for a KV arena of `capacity` tokens.
fn block_table(device: &CudaDevice, capacity: usize) -> Result<Arc<Tensor<i32>>, Box<dyn Error>> {
    let blocks = capacity.div_ceil(KV_BLOCK_TOKENS);
    let values: Vec<i32> = (0..blocks)
        .map(|b| i32::try_from(b).unwrap_or(i32::MAX))
        .collect();
    Ok(device.upload(values, &[blocks])?)
}

fn decoded(code: u8) -> f32 {
    let magnitude = code & 127;
    let x = (1.0 + f32::from(magnitude & 7) / 8.0) * 2.0_f32.powi(i32::from(magnitude >> 3) - 7);
    if code & 128 == 0 { x } else { -x }
}
#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn split_kv_matches_independent_causal_window_reference() -> Result<(), Box<dyn Error>> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for (heads, kv_heads, dim) in [(4, 2, 32), (8, 8, 64), (16, 8, 128), (24, 4, 256)] {
        check_geometry(&device, heads, kv_heads, dim)?;
    }
    Ok(())
}

fn check_geometry(
    device: &CudaDevice,
    heads: usize,
    kv_heads: usize,
    dim: usize,
) -> Result<(), Box<dyn Error>> {
    let capacity = 1024;
    let scale = f64::from(u32::try_from(dim)?).sqrt();
    let query: Vec<f32> = (0..heads * dim)
        .map(|i| (f32::from(u16::try_from(i % 15).unwrap()) - 7.0) / 8.0)
        .collect();
    let codes: Vec<u8> = (0..kv_heads * capacity * dim)
        .map(|i| 32 + u8::try_from(i % 31).unwrap() + if i % 3 == 0 { 128 } else { 0 })
        .collect();
    let value_codes: Vec<u8> = codes.iter().copied().rev().collect();
    let keys: Vec<f32> = codes.iter().copied().map(decoded).collect();
    let values: Vec<f32> = value_codes.iter().copied().map(decoded).collect();
    let q = device.upload(query.clone(), &[heads, dim])?;
    let k = device.upload(keys.clone(), &[kv_heads, capacity, dim])?;
    let v = device.upload(values.clone(), &[kv_heads, capacity, dim])?;
    let k8 = device.upload(
        codes.into_iter().map(f8e4m3fn).collect(),
        &[kv_heads, capacity, dim],
    )?;
    let v8 = device.upload(
        value_codes.into_iter().map(f8e4m3fn).collect(),
        &[kv_heads, capacity, dim],
    )?;
    for (position, window) in [
        (-1, 0),
        (0, 0),
        (31, 0),
        (32, 17),
        (511, 0),
        (1023, 0),
        (1023, 17),
    ] {
        let mut expected = vec![0.0_f64; heads * dim];
        if position >= 0 {
            let end = usize::try_from(position + 1)?;
            let start = if window == 0 {
                0
            } else {
                end.saturating_sub(usize::try_from(window)?)
            };
            for head in 0..heads {
                let offset = head / (heads / kv_heads) * capacity * dim;
                let mut scores: Vec<f64> = (start..end)
                    .map(|row| {
                        (0..dim)
                            .map(|d| {
                                f64::from(query[head * dim + d])
                                    * f64::from(keys[offset + row * dim + d])
                                    * 0.5
                            })
                            .sum::<f64>()
                            / scale
                    })
                    .collect();
                let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                for score in &mut scores {
                    *score = (*score - maximum).exp();
                }
                let total: f64 = scores.iter().sum();
                for d in 0..dim {
                    expected[head * dim + d] = scores
                        .iter()
                        .enumerate()
                        .map(|(i, s)| s * f64::from(values[offset + (start + i) * dim + d]) * 2.0)
                        .sum::<f64>()
                        / total;
                }
            }
        }
        for parts in [1, 2, 8, 16] {
            for actual in [
                run(device, &q, &k, &v, position, window, parts)?,
                run(device, &q, &k8, &v8, position, window, parts)?,
            ] {
                for (a, b) in actual.iter().zip(&expected) {
                    assert!(
                        (f64::from(*a) - b).abs() < 2e-5,
                        "position={position} window={window} parts={parts}: {a} != {b}"
                    );
                }
            }
        }
    }
    Ok(())
}
#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn stacked_verification_matches_split_reference() -> Result<(), Box<dyn Error>> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let (heads, kv_heads, dim, capacity, parts) = (24, 4, 256, 1024, 8);
    let codes: Vec<u8> = (0..kv_heads * capacity * dim)
        .map(|i| 32 + u8::try_from(i % 31).unwrap() + if i % 3 == 0 { 128 } else { 0 })
        .collect();
    let v8 = device.upload(
        codes.iter().copied().rev().map(f8e4m3fn).collect(),
        &[kv_heads, capacity, dim],
    )?;
    let k8 = device.upload(
        codes.into_iter().map(f8e4m3fn).collect(),
        &[kv_heads, capacity, dim],
    )?;
    let table = block_table(&device, capacity)?;
    let queries = (0..3)
        .map(|lane| {
            let values: Vec<f32> = (0..heads * dim)
                .map(|i| (f32::from(u16::try_from((i + 5 * lane) % 15).unwrap()) - 7.0) / 8.0)
                .collect();
            device.upload(values, &[heads, dim])
        })
        .collect::<Result<Vec<_>, _>>()?;
    // The three lanes straddle a KV block boundary, start the context, or end it under a window.
    for (first, window) in [(0, 0), (30, 0), (510, 0), (1021, 0), (40, 17)] {
        let positions = [first, first + 1, first + 2];
        let metadata = positions
            .iter()
            .map(|&p| device.upload(vec![p, 0, p, 0], &[4]))
            .collect::<Result<Vec<_>, _>>()?;
        let blocks = kv_heads * parts;
        let mut numerator = api::zeros::<f32>(&[blocks, 32, dim]).sync_on(device.stream())?;
        let mut maxima = api::zeros::<f32>(&[blocks, 32]).sync_on(device.stream())?;
        let mut sums = api::zeros::<f32>(&[blocks, 32]).sync_on(device.stream())?;
        let views = queries
            .iter()
            .map(|q| q.view(&[kv_heads, heads / kv_heads, dim]))
            .collect::<Result<Vec<_>, _>>()?;
        kernels::partial_gqa3(
            (&mut numerator).partition([1, 32, dim]),
            (&mut maxima).partition([1, 32]),
            (&mut sums).partition([1, 32]),
            &views[0],
            &views[1],
            &views[2],
            &metadata[0],
            &metadata[1],
            &metadata[2],
            &k8,
            &v8,
            &table,
            window,
            0.5,
            2.0,
        )
        .generics(vec![
            f8e4m3fn::DTYPE.as_str().into(),
            dim.to_string(),
            parts.to_string(),
            KV_BLOCK_TOKENS.to_string(),
        ])
        .sync_on(device.stream())?;
        for (lane, q) in queries.iter().enumerate() {
            let actual = kernels::merge_gqa(
                api::zeros::<f32>(&[heads, dim]).partition([1, dim]),
                &numerator.view(&[kv_heads, parts, 32, dim])?,
                &maxima.view(&[kv_heads, parts, 32])?,
                &sums.view(&[kv_heads, parts, 32])?,
                i32::try_from(lane * 8)?,
            )
            .generics(vec![
                dim.to_string(),
                parts.to_string(),
                (heads / kv_heads).to_string(),
                "32".into(),
            ])
            .first()
            .unpartition()
            .sync_on(device.stream())?
            .to_host_vec()
            .sync_on(device.stream())?;
            let expected = run(&device, q, &k8, &v8, positions[lane], window, 1)?;
            for (index, (a, b)) in actual.iter().zip(&expected).enumerate() {
                // BF16 query and probability products against the F32 per-head reference.
                assert!(
                    (a - b).abs() <= 2e-2 * b.abs().max(1.0),
                    "first={first} window={window} lane={lane} index={index}: {a} != {b}"
                );
            }
        }
    }
    Ok(())
}

fn run<E: DType>(
    device: &CudaDevice,
    q: &Tensor<f32>,
    k: &Tensor<E>,
    v: &Tensor<E>,
    position: i32,
    window: i32,
    parts: usize,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let heads = usize::try_from(q.shape()[0])?;
    let dim = usize::try_from(q.shape()[1])?;
    let kv_heads = usize::try_from(k.shape()[0])?;
    let meta = device.upload(vec![position, 0, position, 0], &[4])?;
    let mut numerator = api::zeros::<f32>(&[heads * parts, dim]).sync_on(device.stream())?;
    let mut maxima = api::zeros::<f32>(&[heads * parts, 1]).sync_on(device.stream())?;
    let mut sums = api::zeros::<f32>(&[heads * parts, 1]).sync_on(device.stream())?;
    // Step 1 of the KV refactor: every KV read resolves its block through this table.
    let table = block_table(device, usize::try_from(k.shape()[1])?)?;
    kernels::partial(
        (&mut numerator).partition([1, dim]),
        (&mut maxima).partition([1, 1]),
        (&mut sums).partition([1, 1]),
        q,
        k,
        v,
        &meta,
        &table,
        window,
        0.5,
        2.0,
    )
    .generics(vec![
        E::DTYPE.as_str().into(),
        dim.to_string(),
        (heads / kv_heads).to_string(),
        parts.to_string(),
        KV_BLOCK_TOKENS.to_string(),
    ])
    .sync_on(device.stream())?;
    let output = kernels::merge(
        api::zeros::<f32>(&[heads, dim]).partition([1, dim]),
        &numerator.view(&[heads, parts, dim])?,
        &maxima.view(&[heads, parts])?,
        &sums.view(&[heads, parts])?,
    )
    .generics(vec![dim.to_string(), parts.to_string()])
    .first()
    .unpartition()
    .sync_on(device.stream())?;
    Ok(output.to_host_vec().sync_on(device.stream())?)
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn split_kv_performance() -> Result<(), Box<dyn Error>> {
    use cutile::bench::BenchOptions;
    use std::time::Duration;
    if cfg!(debug_assertions) {
        return Err("performance requires release".into());
    }
    let compile = CompileOptions::default();
    if compile.device_debug || compile.opt_level.is_some_and(|x| x != 3) {
        return Err("performance requires CUDA O3".into());
    }
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let options = BenchOptions {
        warmup: Duration::from_millis(50),
        rep: Duration::from_millis(100),
        min_reps: 10,
        max_reps: 100,
        clear_l2: true,
    };
    for (heads, kv_heads, dim) in [(16, 8, 128), (32, 4, 128), (8, 2, 64)] {
        bench_case(&device, &options, heads, kv_heads, dim)?;
    }
    Ok(())
}

fn bench_case(
    device: &CudaDevice,
    options: &CutileBenchOptions,
    heads: usize,
    kv_heads: usize,
    dim: usize,
) -> Result<(), Box<dyn Error>> {
    use cutile::bench::do_bench_paired;
    for capacity in [128, 512, 4096, 16384] {
        let q = device.upload(vec![0.125_f32; heads * dim], &[heads, dim])?;
        let k = device.upload(
            vec![0.25_f32; kv_heads * capacity * dim],
            &[kv_heads, capacity, dim],
        )?;
        let v = device.upload(
            vec![0.375_f32; kv_heads * capacity * dim],
            &[kv_heads, capacity, dim],
        )?;
        let position = i32::try_from(capacity - 1)?;
        let meta = device.upload(vec![position, 0, position, 0], &[4])?;
        let mut output = zeros(device, &[heads, dim])?;
        let table = block_table(device, capacity)?;
        let baseline = device.tile().capture(|scope| {
            cutile(scope)?.record(
                super::super::super::attention::attention::decode(
                    (&mut output).partition([1, dim]),
                    &q,
                    &k,
                    &v,
                    &meta,
                    &table,
                    0,
                    1.0,
                    1.0,
                )
                .generics(vec![
                    f32::DTYPE.as_str().into(),
                    dim.to_string(),
                    (heads / kv_heads).to_string(),
                    KV_BLOCK_TOKENS.to_string(),
                ]),
            )?;
            Ok(())
        })?;
        for parts in [2, 8, 16] {
            let mut numerator = zeros(device, &[heads * parts, dim])?;
            let mut maxima = zeros(device, &[heads * parts, 1])?;
            let mut sums = zeros(device, &[heads * parts, 1])?;
            let candidate = device.tile().capture(|scope| {
                cutile(scope)?.record(
                    kernels::partial(
                        (&mut numerator).partition([1, dim]),
                        (&mut maxima).partition([1, 1]),
                        (&mut sums).partition([1, 1]),
                        &q,
                        &k,
                        &v,
                        &meta,
                        &table,
                        0,
                        1.0,
                        1.0,
                    )
                    .generics(vec![
                        f32::DTYPE.as_str().into(),
                        dim.to_string(),
                        (heads / kv_heads).to_string(),
                        parts.to_string(),
                        KV_BLOCK_TOKENS.to_string(),
                    ]),
                )?;
                cutile(scope)?.record(
                    kernels::merge(
                        (&mut output).partition([1, dim]),
                        &numerator.view(&[heads, parts, dim]).map_err(device_error)?,
                        &maxima.view(&[heads, parts]).map_err(device_error)?,
                        &sums.view(&[heads, parts]).map_err(device_error)?,
                    )
                    .generics(vec![dim.to_string(), parts.to_string()]),
                )?;
                Ok(())
            })?;
            let (old, new) = do_bench_paired(
                device.stream(),
                options,
                |_| {
                    baseline
                        .launch()
                        .sync_on(device.stream())
                        .map_err(|e| tensor_error(&e.to_string()))
                },
                |_| {
                    candidate
                        .launch()
                        .sync_on(device.stream())
                        .map_err(|e| tensor_error(&e.to_string()))
                },
            )?;
            println!(
                "heads={heads} kv_heads={kv_heads} dim={dim} tokens={capacity} parts={parts} old_ms={} new_ms={} speedup={}",
                old.median_ms(),
                new.median_ms(),
                old.median_ms() / new.median_ms()
            );
        }
    }
    Ok(())
}

// Rust compilation does not specialize the cuTile DSL bodies. Compile Tile IR on
// header-only CI as well, so missing operand types fail before a device serves a request.
#[test]
fn grouped_decode_helpers_compile_without_a_device() -> Result<(), Box<dyn Error>> {
    use cutile::cutile_compiler::compile_api::KernelCompiler;
    let single: Vec<(&str, &[i32])> = vec![
        ("out0", &[4096, 256, 1]),
        ("maxima0", &[16, 1]),
        ("sums0", &[16, 1]),
        ("q0", &[1536, 256, 1]),
        ("metadata0", &[1]),
    ];
    let stacked: Vec<(&str, &[i32])> = vec![
        ("out", &[8192, 256, 1]),
        ("maxima", &[32, 1]),
        ("sums", &[32, 1]),
        ("q0", &[1536, 256, 1]),
        ("q1", &[1536, 256, 1]),
        ("q2", &[1536, 256, 1]),
        ("metadata0", &[1]),
        ("metadata1", &[1]),
        ("metadata2", &[1]),
    ];
    for (entry, lanes) in [("partial_gqa", single), ("partial_gqa3", stacked)] {
        let mut strides: Vec<(&str, &[i32])> = vec![
            ("keys", &[32768, 256, 1]),
            ("values", &[32768, 256, 1]),
            ("table", &[1]),
        ];
        strides.extend(lanes);
        for dtype in [
            f32::DTYPE.as_str(),
            f8e4m3fn::DTYPE.as_str(),
            bf16::DTYPE.as_str(),
        ] {
            let compiled = KernelCompiler::new(kernels::__module_ast_self, "kernels", entry)
                .target("sm_120")
                .generics(vec![dtype.into(), "256".into(), "64".into(), "32".into()])
                .strides(&strides)
                .compile()?;
            assert!(compiled.ir_text().contains("mma"));
        }
    }
    for rows in ["16", "32"] {
        let row_stride: i32 = rows.parse()?;
        let numerator = [64 * row_stride * 256, row_stride * 256, 256, 1];
        let partials = [64 * row_stride, row_stride, 1];
        let strides: Vec<(&str, &[i32])> = vec![
            ("out", &[256, 1]),
            ("numerator", &numerator),
            ("maxima", &partials),
            ("sums", &partials),
        ];
        KernelCompiler::new(kernels::__module_ast_self, "kernels", "merge_gqa")
            .target("sm_120")
            .generics(vec!["256".into(), "64".into(), "6".into(), rows.into()])
            .strides(&strides)
            .compile()?;
    }
    Ok(())
}

/// A zeroed F32 tensor of `shape`, ready on the device's stream.
fn zeros(device: &CudaDevice, shape: &[usize]) -> Result<Tensor<f32>, Box<dyn Error>> {
    Ok(api::zeros::<f32>(shape).sync_on(device.stream())?)
}

fn bf16_row(len: usize, step: usize, scale: f32, value: bool) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let raw = if value {
                ((f32::from(u16::try_from((i * 3 + step) % 15).unwrap()) - 7.0) / 8.0) * scale
            } else {
                ((f32::from(u16::try_from((i + step * 7) % 17).unwrap()) - 8.0) / 8.0) * scale
            };
            bf16::from_f32(raw).to_f32()
        })
        .collect()
}

fn bf16_cache_pair<'a>(
    k_f32: &'a Allocation<f32>,
    v_f32: &'a Allocation<f32>,
    k_bf16: &'a Allocation<bf16>,
    v_bf16: &'a Allocation<bf16>,
    kv_heads: usize,
    dim: usize,
) -> (KvCache<'a>, KvCache<'a>) {
    (
        KvCache {
            buffers: KvBuffers::F32 {
                keys: k_f32.operand(),
                values: v_f32.operand(),
            },
            groups: kv_heads,
            dim,
            scales: [1.0, 1.0],
        },
        KvCache {
            buffers: KvBuffers::Bf16 {
                keys: k_bf16.operand(),
                values: v_bf16.operand(),
            },
            groups: kv_heads,
            dim,
            scales: [1.0, 1.0],
        },
    )
}

fn check_bf16_decode_outputs(expected: &[f32], cases: &[(&str, Vec<f32>, f32)]) {
    for (name, actual, rel_tol) in cases {
        for (idx, (&got, &want)) in actual.iter().zip(expected).enumerate() {
            assert!(got.is_finite(), "{name}[{idx}] not finite");
            let bound = rel_tol * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= bound,
                "{name}[{idx}]: got {got}, want {want} (bound {bound})"
            );
        }
    }
}

/// BF16 KV cache append, decode, split-GQA and lane-batched launches match the F32 cache
/// reference under non-identity paging and preserve values past FP8's ±448 range.
#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn bf16_kv_append_and_decode_match_f32_reference_with_paging_and_tails()
-> Result<(), Box<dyn Error>> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let kernels = tile_kernels(device.ordinal());
    let runtime = device.runtime();
    let (heads, kv_heads, dim, pages, tokens, parts) = (8, 2, 64, 4, 41, 2);
    let capacity = pages * KV_BLOCK_TOKENS;
    let table = runtime.upload(vec![2_i32, 0, 3, 1])?;
    let query = runtime.upload(
        (0..heads * dim)
            .map(|i| (f32::from(u16::try_from(i % 19).unwrap()) - 9.0) / 16.0)
            .collect(),
    )?;
    let k_f32 = runtime.zeros::<f32>(kv_heads * capacity * dim)?;
    let v_f32 = runtime.zeros::<f32>(kv_heads * capacity * dim)?;
    let k_bf16 = runtime.zeros::<bf16>(kv_heads * capacity * dim)?;
    let v_bf16 = runtime.zeros::<bf16>(kv_heads * capacity * dim)?;
    let (f32_cache, bf16_cache) = bf16_cache_pair(&k_f32, &v_f32, &k_bf16, &v_bf16, kv_heads, dim);
    let mut k_step = runtime.zeros::<f32>(kv_heads * dim)?;
    let mut v_step = runtime.zeros::<f32>(kv_heads * dim)?;
    let mut metadata = runtime.zeros::<i32>(4)?;
    for step in 0..tokens {
        // Include magnitudes well above 448.0 so an accidental FP8 clamp would fail loudly.
        let scale = if step == tokens - 1 { 520.0 } else { 0.5 };
        k_step = runtime.upload(bf16_row(kv_heads * dim, step, scale, false))?;
        v_step = runtime.upload(bf16_row(kv_heads * dim, step, scale, true))?;
        metadata = runtime.upload(vec![0, 0, i32::try_from(step)?, 0])?;
        for cache in [f32_cache, bf16_cache] {
            let graph = runtime.capture(|scope| {
                kernels.attention.append(
                    scope,
                    AppendBuffers {
                        cache,
                        keys: k_step.operand(),
                        values: v_step.operand(),
                        metadata: metadata.operand(),
                        table: table.operand(),
                    },
                )
            })?;
            device.tile().sync(graph.launch())?;
        }
    }
    let stored_k: Vec<bf16> = runtime.read(&k_bf16)?;
    let last_phys = ((tokens - 1) % KV_BLOCK_TOKENS) * dim;
    assert!(
        stored_k[last_phys..last_phys + dim]
            .iter()
            .any(|v| v.to_f32().abs() > 450.0),
        "BF16 KV cache must not clamp values to FP8's ±448 range"
    );
    let (out_f32, out_bf16, out_split, out_lanes) = run_bf16_decode_suite(
        &device,
        &kernels,
        (heads, kv_heads, dim, parts),
        &Bf16SuiteInputs {
            query: &query,
            k_step: &k_step,
            v_step: &v_step,
            metadata: &metadata,
            table: &table,
        },
        (f32_cache, bf16_cache),
    )?;
    check_bf16_decode_outputs(
        &out_f32,
        &[
            ("decode", out_bf16, 1e-4_f32),
            ("split_gqa", out_split, 2e-2_f32),
            ("decode_lanes", out_lanes, 2e-2_f32),
        ],
    );
    Ok(())
}

type Bf16SuiteOutputs = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

struct Bf16SuiteInputs<'a> {
    query: &'a Allocation<f32>,
    k_step: &'a Allocation<f32>,
    v_step: &'a Allocation<f32>,
    metadata: &'a Allocation<i32>,
    table: &'a Allocation<i32>,
}

fn run_bf16_decode_suite(
    device: &CudaDevice,
    kernels: &Kernels,
    (heads, kv_heads, dim, parts): (usize, usize, usize, usize),
    inputs: &Bf16SuiteInputs<'_>,
    (f32_cache, bf16_cache): (KvCache<'_>, KvCache<'_>),
) -> Result<Bf16SuiteOutputs, Box<dyn Error>> {
    let &Bf16SuiteInputs {
        query,
        k_step,
        v_step,
        metadata,
        table,
    } = inputs;
    let runtime = device.runtime();
    let (out_f32, out_bf16, out_split, out_lanes) = (
        runtime.zeros::<f32>(heads * dim)?,
        runtime.zeros::<f32>(heads * dim)?,
        runtime.zeros::<f32>(heads * dim)?,
        runtime.zeros::<f32>(heads * dim)?,
    );
    let partial_num = runtime.zeros::<f32>(kv_heads * parts * 16 * dim)?;
    let partial_max = runtime.zeros::<f32>(kv_heads * parts * 16)?;
    let partial_den = runtime.zeros::<f32>(kv_heads * parts * 16)?;
    let plan = DecodePlan {
        heads,
        kv_heads,
        dim,
        window: 0,
        block: KV_BLOCK_TOKENS,
    };
    let partials = Partials {
        numerator: partial_num.operand(),
        maxima: partial_max.operand(),
        sums: partial_den.operand(),
    };
    let decode_buf = |output, cache| DecodeBuffers {
        output,
        query: query.operand(),
        cache,
        metadata: metadata.operand(),
        table: table.operand(),
    };
    let graph = runtime.capture(|scope| {
        kernels
            .attention
            .decode(scope, plan, decode_buf(out_f32.operand(), f32_cache))?;
        kernels
            .attention
            .decode(scope, plan, decode_buf(out_bf16.operand(), bf16_cache))?;
        kernels.attention.decode_split(
            scope,
            SplitDecodePlan {
                decode: plan,
                parts,
                groups: Some(kv_heads),
            },
            partials,
            decode_buf(out_split.operand(), bf16_cache),
        )?;
        kernels.attention.decode_lanes(
            scope,
            LanesDecodePlan {
                decode: plan,
                parts,
                lanes: 1,
                per_lane: false,
                table_rows: 1,
                table_group: 1,
                stacked: false,
            },
            partials,
            decode_buf(out_lanes.operand(), bf16_cache),
        )?;
        kernels.attention.append_lanes(
            scope,
            LanesAppendPlan {
                kv_heads,
                lanes: 1,
                per_lane: false,
                table_rows: 1,
                table_group: 1,
            },
            AppendBuffers {
                cache: bf16_cache,
                keys: k_step.operand(),
                values: v_step.operand(),
                metadata: metadata.operand(),
                table: table.operand(),
            },
        )
    })?;
    device.tile().sync(graph.launch())?;
    Ok((
        runtime.read(&out_f32)?,
        runtime.read(&out_bf16)?,
        runtime.read(&out_split)?,
        runtime.read(&out_lanes)?,
    ))
}
