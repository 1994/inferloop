use super::{
    AttentionCase, AttentionInputs, PAGE_TOKENS, bindings, reference_attention, spread, values,
};
use crate::constants::{
    ATTENTION_BLOCK_DIMS, ATTENTION_BLOCK_PAGE_STEP, NORM_MAX_THREADS, SIMD_LANES,
};
use crate::device::{Bindings, Bound, Dispatch, MetalDevice, Pipeline, RowTables};
use crate::executor::dispatch_policy::{AttentionRoute, DeltaLaunch, RopeLaunch};
use half::f16;
use infer_core::{Error, Result};
use infer_executor::KvElement;
use infer_ir::{TensorOp, ValueHeadOrder};
use infer_kernel_api::abi::{
    AttentionArgs, DeltaArgs, GatedNormArgs, NormArgs, RopeArgs, RowInfo, RowSpan, RunInfo,
    UnaryFunction,
};
use infer_reference_ops::reference_operation;
use infer_state::physical::PhysicalTensor;
use metal::{Buffer, MTLCommandBufferStatus, MTLResourceUsage};
use objc::rc::autoreleasepool;

fn word(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| Error::invalid("test size exceeds u32"))
}

fn check_tolerance(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let diff = (a - e).abs();
        assert!(
            diff <= tol * (1.0 + e.abs()),
            "{label} [{idx}]: got {a} expected {e} diff {diff}"
        );
    }
}

fn upload_kv_pool(gpu: &MetalDevice, element: KvElement, data: &[f32]) -> Result<Buffer> {
    match element {
        KvElement::F32 => gpu.upload(data),
        KvElement::F16 => {
            let bytes = gpu.allocate_bytes((data.len() * element.bytes()) as u64)?;
            MetalDevice::write_kv_idle(&bytes, element, 0, data)?;
            Ok(bytes)
        }
    }
}

struct GqaPoolBuffers {
    pool: Vec<f32>,
    table: Vec<u32>,
    infos: Vec<u32>,
    pages: usize,
}

fn build_gqa_pool(case: &AttentionCase) -> Result<GqaPoolBuffers> {
    let kv_width = case.kv_width();
    let run_pages: Vec<usize> = case
        .runs
        .iter()
        .map(|&(rows, first)| (first + rows).div_ceil(PAGE_TOKENS))
        .collect();
    let pages: usize = run_pages.iter().sum();
    let table: Vec<u32> = (0..pages)
        .map(|p| word(pages - 1 - p))
        .collect::<Result<_>>()?;
    let mut pool = vec![0.0f32; 2 * pages * PAGE_TOKENS * kv_width];
    let (mut infos, mut offset) = (Vec::new(), 0);
    for (run, &(rows, first)) in case.runs.iter().enumerate() {
        for pos in 0..first + rows {
            let page = table[offset + pos / PAGE_TOKENS] as usize;
            let row = page * PAGE_TOKENS + pos % PAGE_TOKENS;
            pool[row * kv_width..][..kv_width].copy_from_slice(&case.kv(0, run, pos));
            pool[(pages * PAGE_TOKENS + row) * kv_width..][..kv_width]
                .copy_from_slice(&case.kv(1, run, pos));
        }
        for pos in first..first + rows {
            infos.extend(
                RowInfo {
                    position: word(pos)?,
                    token: 0,
                    pages: word(offset)?,
                    run: word(run)?,
                }
                .words(),
            );
        }
        offset += run_pages[run];
    }
    Ok(GqaPoolBuffers {
        pool,
        table,
        infos,
        pages,
    })
}

fn run_gqa_case(
    gpu: &MetalDevice,
    case: &AttentionCase,
    inputs: &AttentionInputs,
    element: KvElement,
    thread_cap: Option<u64>,
) -> Result<Vec<f32>> {
    let (query_heads, kv_heads, head_dim) = case.heads;
    let GqaPoolBuffers {
        pool,
        table,
        infos,
        pages,
    } = build_gqa_pool(case)?;
    let args = AttentionArgs {
        width: word(query_heads * head_dim)?,
        query_heads: word(query_heads)?,
        kv_heads: word(kv_heads)?,
        head_dim: word(head_dim)?,
        window: word(case.window.unwrap_or(0))?,
        page_tokens: word(PAGE_TOKENS)?,
        pool_pages: word(pages)?,
        rank: 0,
        extent: 0,
        sinks: u32::from(case.sinks),
        encodings: 0,
    };
    let (pipeline, groups, threads) = match AttentionRoute::select(&args, thread_cap.is_none())? {
        AttentionRoute::GqaVector { groups, threads } => {
            (Pipeline::AttentionGqa(element), groups, threads)
        }
        AttentionRoute::GqaVectorWide { groups, threads } => {
            (Pipeline::AttentionGqaWide(element), groups, threads)
        }
        AttentionRoute::Heads { groups, threads } => (
            Pipeline::AttentionHeads(element, args.head_dim),
            groups,
            threads,
        ),
        AttentionRoute::PerRow { .. } => {
            return Err(Error::invariant("expected vectorized GQA route"));
        }
    };
    let max_threads = gpu
        .max_threads(pipeline)
        .min(thread_cap.unwrap_or(u64::MAX));
    let threads = AttentionRoute::clamp_threads(threads, max_threads)?;
    let (q, unused) = (gpu.upload(&inputs.query)?, gpu.zeros(1)?);
    let u = gpu.upload(&inputs.sinks)?;
    let (state, page_table) = (
        upload_kv_pool(gpu, element, &pool)?,
        gpu.upload_indices(&table)?,
    );
    let rows = gpu.upload_indices(&infos)?;
    let output = gpu.zeros(inputs.query.len())?;
    let slots = [&*q, &*unused, &*unused, &*unused, &*unused, &*u];
    let pass_bindings = Bindings {
        inputs: &slots,
        state: Bound::whole(&state),
        output: &output,
        dummy: &unused,
        tables: RowTables {
            pages: Bound::whole(&page_table),
            rows: Bound::whole(&rows),
            runs: Bound::whole(&unused),
        },
    };
    let mut launches = vec![Dispatch::grouped(
        pipeline,
        &args.words(),
        groups as usize,
        threads,
    )?];
    if ATTENTION_BLOCK_DIMS.contains(&args.head_dim)
        && args.page_tokens.is_multiple_of(ATTENTION_BLOCK_PAGE_STEP)
    {
        launches.push(Dispatch::grouped(
            Pipeline::AttentionBlock(element, args.head_dim),
            &args.words(),
            query_heads,
            u64::from(args.head_dim),
        )?);
    }
    let command = gpu.queue.new_command_buffer();
    let encoder = command.new_compute_command_encoder();
    let span = RowSpan {
        rows: word(case.rows())?,
        first_row: 0,
        runs: word(case.runs.len())?,
    };
    for launch in &launches {
        gpu.encode(encoder, launch, &pass_bindings, span)?;
    }
    encoder.end_encoding();
    command.commit();
    command.wait_until_completed();
    if command.status() != MTLCommandBufferStatus::Completed {
        return Err(Error::invariant("Metal GQA command buffer failed"));
    }
    MetalDevice::read_idle(&output, inputs.query.len())
}

#[test]
fn gqa_attention_matches_reference_across_f32_f16_windows_and_sinks() -> Result<()> {
    if metal::Device::system_default().is_none() {
        return Ok(());
    }
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        for heads in [
            (16, 2, 64),
            (12, 2, 64),
            (6, 2, 128),
            (20, 2, 128),
            (6, 2, 256),
            (8, 2, 256),
        ] {
            for runs in [vec![(1, 35)], vec![(1, 23), (1, 5)]] {
                for (element, tol) in [(KvElement::F32, 1e-4), (KvElement::F16, 5e-3)] {
                    for (window, sinks) in [(None, false), (Some(8), true)] {
                        let case = AttentionCase {
                            heads,
                            runs: runs.clone(),
                            window,
                            bias: None,
                            sinks,
                        };
                        let mut inputs = case.inputs();
                        if element == KvElement::F16 {
                            inputs
                                .query
                                .iter_mut()
                                .for_each(|x| *x = f16::from_f32(*x).to_f32());
                        }
                        let actual = run_gqa_case(&gpu, &case, &inputs, element, None)?;
                        let expected = reference_attention(&case, &inputs)?;
                        check_tolerance("attention_gqa", &actual, &expected, tol);
                        if heads.2 > 128 {
                            let reduced = run_gqa_case(&gpu, &case, &inputs, element, Some(256))?;
                            check_tolerance("attention_gqa_reduced", &reduced, &expected, tol);
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

struct DeltaTestInputs<'a> {
    qkv: &'a [f32],
    beta: &'a [f32],
    alpha: &'a [f32],
    decay: &'a [f32],
    bias: &'a [f32],
    init_state: &'a [f32],
}

fn run_delta_device(
    gpu: &MetalDevice,
    (key_heads, value_heads, key_dim, value_dim): (usize, usize, usize, usize),
    rows: usize,
    inputs: &DeltaTestInputs<'_>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let state_buf = gpu.upload(inputs.init_state)?;
    let addr_words: Vec<u32> = state_buf
        .gpu_address()
        .to_le_bytes()
        .as_chunks::<{ size_of::<u32>() }>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk))
        .collect();
    let state_table = gpu.upload_indices(&addr_words)?;
    let run_table = gpu.upload_indices(
        &RunInfo {
            first_row: 0,
            rows: word(rows)?,
        }
        .words(),
    )?;
    let qkv_buf = gpu.upload(inputs.qkv)?;
    let beta_buf = gpu.upload(inputs.beta)?;
    let alpha_buf = gpu.upload(inputs.alpha)?;
    let decay_buf = gpu.upload(inputs.decay)?;
    let bias_buf = gpu.upload(inputs.bias)?;
    let output = gpu.zeros(rows * value_heads * value_dim)?;
    let dummy = gpu.zeros(1)?;
    let args = DeltaArgs {
        width: word(value_heads * value_dim)?,
        key_heads: word(key_heads)?,
        value_heads: word(value_heads)?,
        key_dim: word(key_dim)?,
        value_dim: word(value_dim)?,
        key_run: word(value_heads / key_heads)?,
        encodings: 0,
    };
    let grouped = |pipeline, launch: DeltaLaunch| {
        Dispatch::grouped(
            pipeline,
            &args.words(),
            launch.groups as usize,
            launch.threads,
        )
    };
    let dispatch = match DeltaLaunch::blocked(&args) {
        Some((long, launch)) => grouped(Pipeline::DeltaStep, launch)?.with_long_runs(
            long,
            launch.groups as usize,
            launch.threads,
        )?,
        None => grouped(Pipeline::Delta, DeltaLaunch::select(&args)?)?,
    };
    let command = gpu.queue.new_command_buffer();
    let encoder = command.new_compute_command_encoder();
    encoder.use_resource(&state_buf, MTLResourceUsage::Read | MTLResourceUsage::Write);
    gpu.encode(
        encoder,
        &dispatch,
        &Bindings {
            inputs: &[&qkv_buf, &beta_buf, &alpha_buf, &decay_buf, &bias_buf],
            state: Bound::whole(&state_table),
            output: &output,
            dummy: &dummy,
            tables: RowTables {
                pages: Bound::whole(&dummy),
                rows: Bound::whole(&dummy),
                runs: Bound::whole(&run_table),
            },
        },
        RowSpan {
            rows: word(rows)?,
            first_row: 0,
            runs: 1,
        },
    )?;
    encoder.end_encoding();
    command.commit();
    command.wait_until_completed();
    Ok((
        MetalDevice::read_idle(&output, rows * value_heads * value_dim)?,
        MetalDevice::read_idle(&state_buf, inputs.init_state.len())?,
    ))
}

fn check_delta_shape(
    gpu: &MetalDevice,
    shape: (usize, usize, usize, usize),
    rows: usize,
) -> Result<()> {
    let (key_heads, value_heads, key_dim, value_dim) = shape;
    let channels = 2 * key_heads * key_dim + value_heads * value_dim;
    let qkv: Vec<f32> = (0..rows * channels).map(|i| spread(11, i, 1.5)).collect();
    let beta: Vec<f32> = (0..rows * value_heads)
        .map(|i| spread(12, i, 2.0))
        .collect();
    let alpha: Vec<f32> = (0..rows * value_heads)
        .map(|i| spread(13, i, 2.0))
        .collect();
    let decay: Vec<f32> = (0..value_heads).map(|i| spread(14, i, 1.0)).collect();
    let bias: Vec<f32> = (0..value_heads).map(|i| spread(15, i, 1.0)).collect();
    let init_state: Vec<f32> = (0..value_heads * key_dim * value_dim)
        .map(|i| spread(16, i, 0.5))
        .collect();
    let test_inputs = DeltaTestInputs {
        qkv: &qkv,
        beta: &beta,
        alpha: &alpha,
        decay: &decay,
        bias: &bias,
        init_state: &init_state,
    };
    let (gpu_out, gpu_state) = run_delta_device(gpu, shape, rows, &test_inputs)?;
    let op = TensorOp::Delta {
        key_heads,
        value_heads,
        key_dim,
        value_dim,
        value_order: ValueHeadOrder::Grouped,
    };
    let mut ref_state = PhysicalTensor::Delta {
        heads: value_heads,
        key_dim,
        value_dim,
        recurrent: init_state,
    };
    let mut expected_out = Vec::with_capacity(gpu_out.len());
    for r in 0..rows {
        let mut outs = reference_operation(
            &op,
            &[
                &qkv[r * channels..(r + 1) * channels],
                &beta[r * value_heads..(r + 1) * value_heads],
                &alpha[r * value_heads..(r + 1) * value_heads],
                &decay,
                &bias,
            ],
            Some(&mut ref_state),
            0,
            r,
        )?;
        expected_out.extend(outs.remove(0));
    }
    let PhysicalTensor::Delta {
        recurrent: ref_final,
        ..
    } = ref_state
    else {
        return Err(Error::invariant("delta state kind"));
    };
    check_tolerance("delta output", &gpu_out, &expected_out, 5e-4);
    check_tolerance("delta final state", &gpu_state, &ref_final, 5e-4);
    Ok(())
}

#[test]
fn delta_sram_tiling_matches_reference_across_key_dims_and_rows() -> Result<()> {
    if metal::Device::system_default().is_none() {
        return Ok(());
    }
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        for (kd, vd) in [
            (64, 32),
            (128, 32),
            (192, 32),
            (128, 160),
            (256, 128),
            (60, 40),
        ] {
            for rows in [1, 3, 4, 16, 37] {
                check_delta_shape(&gpu, (2, 4, kd, vd), rows)?;
            }
        }
        Ok(())
    })
}

#[test]
fn rope_sincos_matches_reference() -> Result<()> {
    if metal::Device::system_default().is_none() {
        return Ok(());
    }
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        let dummy = gpu.zeros(1)?;
        for (heads, head_dim, rotary_dim, rows) in [(3, 64, 32, 5), (2, 64, 64, 4)] {
            let width = heads * head_dim;
            let x = values(rows * width, 21)?;
            let mut infos = Vec::new();
            for r in 0..rows {
                infos.extend(
                    RowInfo {
                        position: word(r * 7 + 3)?,
                        token: 0,
                        pages: 0,
                        run: 0,
                    }
                    .words(),
                );
            }
            let args = RopeArgs {
                width: word(width)?,
                head_dim: word(head_dim)?,
                rotary_dim: word(rotary_dim)?,
                theta: 10_000.0,
            };
            let launch = RopeLaunch::select(&args)?;
            let (in_b, row_b, out_b) = (
                gpu.upload(&x)?,
                gpu.upload_indices(&infos)?,
                gpu.zeros(x.len())?,
            );
            let cmd = gpu.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            gpu.encode(
                enc,
                &Dispatch::new(Pipeline::Rope, &args.words(), launch.items as usize)?,
                &Bindings {
                    inputs: &[&in_b],
                    state: Bound::whole(&dummy),
                    output: &out_b,
                    dummy: &dummy,
                    tables: RowTables {
                        pages: Bound::whole(&dummy),
                        rows: Bound::whole(&row_b),
                        runs: Bound::whole(&dummy),
                    },
                },
                RowSpan {
                    rows: word(rows)?,
                    first_row: 0,
                    runs: 1,
                },
            )?;
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            let got = MetalDevice::read_idle(&out_b, x.len())?;
            let op = TensorOp::Rope {
                heads,
                head_dim,
                rotary_dim,
                theta: 10_000.0,
            };
            let mut expected = Vec::with_capacity(x.len());
            for r in 0..rows {
                expected.extend(
                    reference_operation(
                        &op,
                        &[&x[r * width..(r + 1) * width]],
                        None,
                        0,
                        r * 7 + 3,
                    )?
                    .remove(0),
                );
            }
            check_tolerance("rope", &got, &expected, 2e-5);
        }
        Ok(())
    })
}

#[test]
fn vector_norm_matches_reference() -> Result<()> {
    if metal::Device::system_default().is_none() {
        return Ok(());
    }
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        let dummy = gpu.zeros(1)?;
        for (rows, head_dim) in [(4, 128), (3, 34)] {
            let x = values(rows * head_dim, 31)?;
            let weight = values(head_dim, 33)?;
            let (xb, wb, ob) = (gpu.upload(&x)?, gpu.upload(&weight)?, gpu.zeros(x.len())?);
            let threads = u64::from(word(head_dim)?)
                .next_multiple_of(SIMD_LANES)
                .clamp(SIMD_LANES, NORM_MAX_THREADS);
            let norm_args = NormArgs {
                width: word(head_dim)?,
                head_dim: word(head_dim)?,
                epsilon: 1e-6,
                offset: 0.25,
                encodings: 0,
            };
            let cmd = gpu.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            gpu.encode(
                enc,
                &Dispatch::grouped(Pipeline::Norm, &norm_args.words(), 1, threads)?,
                &bindings(&[&xb, &wb], &ob, &dummy, &dummy),
                RowSpan {
                    rows: word(rows)?,
                    first_row: 0,
                    runs: 1,
                },
            )?;
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            let norm_got = MetalDevice::read_idle(&ob, x.len())?;
            let norm_op = TensorOp::Norm {
                epsilon: 1e-6,
                offset: 0.25,
                head_dim,
            };
            let mut norm_exp = Vec::with_capacity(x.len());
            for r in 0..rows {
                norm_exp.extend(
                    reference_operation(
                        &norm_op,
                        &[&x[r * head_dim..(r + 1) * head_dim], &weight],
                        None,
                        0,
                        0,
                    )?
                    .remove(0),
                );
            }
            check_tolerance("norm", &norm_got, &norm_exp, 2e-5);
        }
        Ok(())
    })
}

#[test]
fn gated_norm_matches_reference() -> Result<()> {
    if metal::Device::system_default().is_none() {
        return Ok(());
    }
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        let dummy = gpu.zeros(1)?;
        for (rows, head_dim) in [(4, 128), (3, 34)] {
            let x = values(rows * head_dim, 31)?;
            let gate = values(rows * head_dim, 32)?;
            let weight = values(head_dim, 33)?;
            let (xb, gb, wb, ob) = (
                gpu.upload(&x)?,
                gpu.upload(&gate)?,
                gpu.upload(&weight)?,
                gpu.zeros(x.len())?,
            );
            let threads = u64::from(word(head_dim)?)
                .next_multiple_of(SIMD_LANES)
                .clamp(SIMD_LANES, NORM_MAX_THREADS);
            let gn_args = GatedNormArgs {
                width: word(head_dim)?,
                head_dim: word(head_dim)?,
                epsilon: 1e-6,
                encodings: 0,
                gate: UnaryFunction::Silu.code(),
            };
            let cmd = gpu.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            gpu.encode(
                enc,
                &Dispatch::grouped(Pipeline::GatedNorm, &gn_args.words(), 1, threads)?,
                &bindings(&[&xb, &gb, &wb], &ob, &dummy, &dummy),
                RowSpan {
                    rows: word(rows)?,
                    first_row: 0,
                    runs: 1,
                },
            )?;
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            let gn_got = MetalDevice::read_idle(&ob, x.len())?;
            let gn_op = TensorOp::GatedNorm {
                epsilon: 1e-6,
                head_dim,
            };
            let mut gn_exp = Vec::with_capacity(x.len());
            for r in 0..rows {
                gn_exp.extend(
                    reference_operation(
                        &gn_op,
                        &[
                            &x[r * head_dim..(r + 1) * head_dim],
                            &gate[r * head_dim..(r + 1) * head_dim],
                            &weight,
                        ],
                        None,
                        0,
                        0,
                    )?
                    .remove(0),
                );
            }
            check_tolerance("gated_norm", &gn_got, &gn_exp, 2e-5);
        }
        Ok(())
    })
}
