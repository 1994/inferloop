//! GPU verification of `ExactLmHeadIndex`: 100% bit-exact BF16 argmax parity (including ties,
//! zero inputs, non-finite rejection, and survivor-buffer overflow fallback) plus `DFlash2` INT8
//! top-k candidate agreement against an independent F64 reference.
use super::super::readout::exact_lm_head::{ExactLmHeadIndex, ExactLmHeadScratch};
use crate::device::asynchronous::block_on;
use crate::device::{CudaDevice, PinnedUpload};
use crate::kernel_source::runtime::bf16;
use crate::resident::buffers::buffer;
use crate::resident::capture::error;
use crate::resident::readout::greedy::Greedy;
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{LMHEAD_TOP_BLOCKS, LmHeadTopKBuffers};
use std::cmp::Ordering;
use std::num::NonZeroU64;
use std::sync::Arc;

fn tid(raw: u64) -> TensorId {
    TensorId::from_nonzero(NonZeroU64::new(raw).unwrap_or(NonZeroU64::MIN))
}

fn deterministic_bf16_weights(vocab: usize, columns: usize, seed: u64) -> Vec<bf16> {
    let mut state = seed;
    let mut out = Vec::with_capacity(vocab * columns);
    for _ in 0..vocab * columns {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = ((state >> 32) as u32) & 0xffff;
        let val = (f32::from(bits as u16) / 32_768.0 - 1.0) * 0.25;
        out.push(bf16::from_f32(val));
    }
    out
}

fn deterministic_inputs(rows: usize, columns: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(rows * columns);
    for _ in 0..rows * columns {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let bits = ((state >> 33) as u32) & 0x7fff;
        let val = (f32::from(bits as u16) / 16_384.0 - 1.0) * 2.0;
        out.push(val);
    }
    out
}

fn reference_bf16_argmax(
    weights: &[bf16],
    x: &[f32],
    rows: usize,
    vocab: usize,
    columns: usize,
) -> Vec<u32> {
    let mut best = Vec::with_capacity(rows);
    for m in 0..rows {
        let xr = &x[m * columns..(m + 1) * columns];
        let mut best_val = f64::NEG_INFINITY;
        let mut best_id = 0usize;
        for r in 0..vocab {
            let wr = &weights[r * columns..(r + 1) * columns];
            let dot: f64 = wr
                .iter()
                .zip(xr)
                .map(|(w, &xv)| f64::from(w.to_f32()) * f64::from(xv))
                .sum();
            match dot.total_cmp(&best_val) {
                Ordering::Greater => {
                    best_val = dot;
                    best_id = r;
                }
                Ordering::Equal if r < best_id => {
                    best_id = r;
                }
                _ => {}
            }
        }
        best.push(u32::try_from(best_id).unwrap_or(u32::MAX));
    }
    best
}

fn run_exact_greedy(
    device: &CudaDevice,
    index: Arc<ExactLmHeadIndex>,
    x_host: &[f32],
    rows: usize,
) -> Result<Vec<i32>> {
    let runtime = device.runtime();
    let x_dev = runtime.upload(x_host.to_vec())?;
    let tokens = runtime.zeros::<i32>(rows * 2)?;
    let scratch = ExactLmHeadScratch::new(device, rows, index)?;
    let mut recorded = false;
    let graph = device.tile().capture(|scope| {
        recorded = scratch.record(device, scope, buffer(&x_dev)?, buffer(&tokens)?)?;
        Ok(())
    })?;
    assert!(recorded, "expected exact_greedy_lm_head to record");
    block_on(device.tile().run(graph.launch()))?;
    runtime.read(&tokens)
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn exact_lm_head_matches_bf16_reference_for_single_and_batched_rows() -> Result<()> {
    let device = CudaDevice::new(0)?;
    for columns in [256usize, 384usize] {
        let vocab = 2048usize;
        let weights_host = deterministic_bf16_weights(vocab, columns, 0x51a7_u64 + columns as u64);
        let weight_dev = device.runtime().upload(weights_host.clone())?;
        let index = Arc::new(
            ExactLmHeadIndex::from_weight(&device, tid(1), weight_dev, vocab, columns)?
                .ok_or_else(|| error("expected ExactLmHeadIndex"))?,
        );
        for rows in [1usize, 8usize] {
            let x_host = deterministic_inputs(rows, columns, 0x99a1_u64 + rows as u64);
            let pairs = run_exact_greedy(&device, Arc::clone(&index), &x_host, rows)?;
            let expected = reference_bf16_argmax(&weights_host, &x_host, rows, vocab, columns);
            for (m, &exp) in expected.iter().enumerate() {
                let got = Greedy::decode(&pairs[m * 2..m * 2 + 2], vocab)?;
                assert_eq!(got, exp, "columns={columns} rows={rows} row={m}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn exact_lm_head_handles_ties_zero_nonfinite_and_overflow_fallback() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let columns = 256usize;
    // Larger than LMHEAD_MAX_SURVIVORS (8192) with identical winning rows forces overflow fallback.
    let vocab = 9000usize;
    let mut weights_host = vec![bf16::from_f32(0.0); vocab * columns];
    for r in 0..vocab {
        weights_host[r * columns] = bf16::from_f32(1.0);
    }
    // Give rows 1234 and 5678 an identical strictly higher score so lowest-ID tie-breaking picks 1234.
    weights_host[1234 * columns] = bf16::from_f32(2.0);
    weights_host[5678 * columns] = bf16::from_f32(2.0);
    let weight_dev = device.runtime().upload(weights_host)?;
    let index = Arc::new(
        ExactLmHeadIndex::from_weight(&device, tid(2), weight_dev, vocab, columns)?
            .ok_or_else(|| error("expected ExactLmHeadIndex"))?,
    );

    let mut x_batch = vec![0.0f32; 3 * columns];
    // Row 0: positive input -> tie between 1234 and 5678 -> must pick 1234.
    x_batch[0] = 1.0;
    // Row 1: all zeros -> lowest-ID tie-breaking -> must pick 0.
    // Row 2: NaN input -> must flag invalid != 0.
    x_batch[2 * columns + 7] = f32::NAN;

    let pairs = run_exact_greedy(&device, index, &x_batch, 3)?;
    assert_eq!(Greedy::decode(&pairs[0..2], vocab)?, 1234);
    assert_eq!(Greedy::decode(&pairs[2..4], vocab)?, 0);
    assert!(Greedy::decode(&pairs[4..6], vocab).is_err());
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn exact_lm_head_handles_extreme_outliers_and_repeated_graph_replays() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let (vocab, columns, rows) = (2048usize, 256usize, 8usize);
    let weights_host = deterministic_bf16_weights(vocab, columns, 0x77cc_3311);
    let weight_dev = device.runtime().upload(weights_host.clone())?;
    let index = Arc::new(
        ExactLmHeadIndex::from_weight(&device, tid(4), weight_dev, vocab, columns)?
            .ok_or_else(|| error("expected ExactLmHeadIndex"))?,
    );
    let runtime = device.runtime();
    let x_dev = runtime.zeros::<f32>(rows * columns)?;
    let tokens = runtime.zeros::<i32>(rows * 2)?;
    let scratch = ExactLmHeadScratch::new(&device, rows, index)?;
    let mut recorded = false;
    let graph = device.tile().capture(|scope| {
        recorded = scratch.record(&device, scope, buffer(&x_dev)?, buffer(&tokens)?)?;
        Ok(())
    })?;
    assert!(recorded, "expected exact_greedy_lm_head to record");

    // Replay the same captured graph across wildly different input scales and extreme outliers
    // to verify coherent reads of `x_stats` and mathematically sound FP16 activation bounds.
    let mut upload = PinnedUpload::single(&device, rows * columns)?;
    for (step, scale) in [1.0f32, 5_000.0f32, 0.01f32].into_iter().enumerate() {
        let mut x_host = deterministic_inputs(rows, columns, 0x1010_u64 + step as u64);
        for m in 0..rows {
            for c in 0..columns {
                x_host[m * columns + c] *= 0.05;
            }
            x_host[m * columns + (m * 17) % columns] = scale * if m % 2 == 0 { 1.0 } else { -1.0 };
        }
        upload.copy(&device, &x_dev, &x_host)?;
        block_on(device.tile().run(graph.launch()))?;
        let pairs = runtime.read(&tokens)?;
        let expected = reference_bf16_argmax(&weights_host, &x_host, rows, vocab, columns);
        for (m, &exp) in expected.iter().enumerate() {
            let got = Greedy::decode(&pairs[m * 2..m * 2 + 2], vocab)?;
            assert_eq!(got, exp, "step={step} scale={scale} row={m}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn dflash_lm_head_topk_int8_matches_reference() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let (vocab, columns, rows, top_k) = (2048usize, 256usize, 8usize, 16usize);
    let weights_host = deterministic_bf16_weights(vocab, columns, 0xbeef_1234);
    let weight_dev = device.runtime().upload(weights_host)?;
    let index = ExactLmHeadIndex::from_weight(&device, tid(3), weight_dev, vocab, columns)?
        .ok_or_else(|| error("expected ExactLmHeadIndex"))?;
    let x_host = deterministic_inputs(rows, columns, 0xfeed_5678);
    let runtime = device.runtime();
    let x_dev = runtime.upload(x_host.clone())?;
    let x_stats = runtime.zeros::<f32>(rows * 2)?;
    let blocks = LMHEAD_TOP_BLOCKS.min(vocab.div_ceil(16));
    let partial_values = runtime.zeros::<f32>(rows * blocks * top_k)?;
    let partial_ids = runtime.zeros::<i32>(rows * blocks * top_k)?;
    let unary = runtime.zeros::<f32>(rows * top_k)?;
    let candidates = runtime.zeros::<i32>(rows * top_k)?;
    let kernels = device.kernels();
    let mut recorded = false;
    let graph = device.tile().capture(|scope| {
        recorded = kernels
            .projection
            .dflash_lm_head_topk(
                scope,
                index.buffers()?,
                LmHeadTopKBuffers {
                    unary: buffer(&unary)?,
                    candidates: buffer(&candidates)?,
                    x: buffer(&x_dev)?,
                    x_stats: buffer(&x_stats)?,
                    partial_values: buffer(&partial_values)?,
                    partial_ids: buffer(&partial_ids)?,
                    rows,
                    top_k,
                },
            )
            .map_err(error)?;
        Ok(())
    })?;
    assert!(recorded, "expected dflash_lm_head_topk to record");
    block_on(device.tile().run(graph.launch()))?;

    // Independent F64 reference over the exact quantized INT8 codes & scales stored on device.
    let codes = runtime.read(&index.codes)?;
    let scales = runtime.read(&index.scales)?;
    let got_vals = runtime.read(&unary)?;
    let got_ids = runtime.read(&candidates)?;
    for m in 0..rows {
        let xr = &x_host[m * columns..(m + 1) * columns];
        let mut scored: Vec<(f64, usize)> = (0..vocab)
            .map(|r| {
                let row_codes = &codes[r * columns..(r + 1) * columns];
                let dot: f64 = row_codes
                    .iter()
                    .zip(xr)
                    .map(|(&c, &xv)| f64::from(i32::from(c) - 128) * f64::from(xv))
                    .sum();
                (dot * f64::from(scales[r]), r)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        // Check that top-1 matches exactly and descending values agree within FP16 MMA tolerance.
        let expected_top1 = i32::try_from(scored[0].1).unwrap_or(i32::MAX);
        assert_eq!(got_ids[m * top_k], expected_top1, "row {m} top-1 mismatch");
        for k in 0..top_k {
            let v = got_vals[m * top_k + k];
            let expected_v = scored[k].0;
            assert!(
                (f64::from(v) - expected_v).abs() <= 5e-3 * expected_v.abs().max(1.0),
                "row {m} rank {k}: {v} vs {expected_v}"
            );
            if k > 0 {
                assert!(got_vals[m * top_k + k - 1] >= v, "row {m} not descending");
            }
        }
    }
    Ok(())
}
