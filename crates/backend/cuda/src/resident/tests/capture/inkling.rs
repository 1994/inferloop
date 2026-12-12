//! The block-residual decoder kernels against the scalar references of the same operators.
use crate::device::{CudaDevice, device_error};
use crate::resident::buffers::buffer;
use crate::resident::capture::error;
use cutile::prelude::*;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    AttentionOperands, BiasedAttention, BlockResidual, HeadClip, Kernels, KvBuffers, KvCache,
    LogGain, MixNorm, Positions, Recording, Rows, ShortConv, ShortConvOperands,
};
use infer_ir::{LogScale, RelativeBias, RouteScoring, TensorOp};
use infer_reference_ops::reference_operation;
use infer_state::physical::{PagedRows, PhysicalTensor};
use std::sync::Arc;

/// F32 kernels against F64 references: relative to the value, floored at one.
const TOLERANCE: f32 = 2e-4;
/// Rows of one KV block in these cases.
const BLOCK: usize = 32;

/// Deterministic values in roughly [-scale, scale].
fn values(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let step = u16::try_from((i * 7919 + seed * 104_729) % 2003).unwrap_or(0);
            (f32::from(step) / 1001.0 - 1.0) * scale
        })
        .collect()
}

fn close(actual: &[f32], expected: &[f32], what: &str) -> Result<()> {
    if actual.len() != expected.len() {
        return Err(Error::invariant(format!("{what}: length")));
    }
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        if (a - e).abs() > TOLERANCE * e.abs().max(1.0) {
            return Err(Error::invariant(format!("{what}[{index}]: {a} vs {e}")));
        }
    }
    Ok(())
}

struct Bench {
    device: CudaDevice,
    kernels: Arc<Kernels>,
}

impl Bench {
    fn new() -> Result<Self> {
        CudaDevice::enable_kernel_cache()?;
        let device = CudaDevice::new(0)?;
        let kernels = device.kernels();
        Ok(Self { device, kernels })
    }

    fn f32s(&self, values: Vec<f32>) -> Result<Arc<Tensor<f32>>> {
        let len = values.len();
        self.device.upload(values, &[len])
    }

    fn i32s(&self, values: Vec<i32>) -> Result<Arc<Tensor<i32>>> {
        let len = values.len();
        self.device.upload(values, &[len])
    }

    fn run(&self, record: impl FnOnce(&Recording<'_>) -> Result<()>) -> Result<()> {
        let graph = self.device.tile().capture(record)?;
        graph
            .launch()
            .sync_on(self.device.stream())
            .map_err(device_error)
    }

    fn read(&self, tensor: &Tensor<f32>) -> Result<Vec<f32>> {
        self.device.read_borrowed(tensor)
    }
}

fn reference(op: &TensorOp, inputs: &[&[f32]], position: usize) -> Result<Vec<f32>> {
    Ok(reference_operation(op, inputs, None, 0, position)?.remove(0))
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn element_wise_and_row_kernels_match_the_references() -> Result<()> {
    let bench = Bench::new()?;
    let (rows, width) = (3, 384);
    let x = values(rows * width, 1, 40.0);
    let y = values(rows * width, 2, 3.0);
    let (xs, ys) = (bench.f32s(x.clone())?, bench.f32s(y.clone())?);
    let capped = bench.f32s(vec![f32::NAN; rows * width])?;
    let difference = bench.f32s(vec![f32::NAN; rows * width])?;
    let joined = bench.f32s(vec![f32::NAN; 2 * rows * width])?;
    let normed = bench.f32s(vec![f32::NAN; rows * width])?;
    bench.run(|scope| {
        let k: &dyn BlockResidual = &*bench.kernels.block_residual;
        k.softcap(scope, buffer(&capped)?, buffer(&xs)?, 30.0)
            .map_err(error)?;
        k.subtract(scope, buffer(&difference)?, buffer(&xs)?, buffer(&ys)?)
            .map_err(error)?;
        k.concat(scope, buffer(&joined)?, buffer(&xs)?, buffer(&ys)?, rows)
            .map_err(error)?;
        k.unit_norm(scope, buffer(&normed)?, &[buffer(&xs)?], rows, 128, 1e-6)
            .map_err(error)
    })?;
    close(
        &bench.read(&capped)?,
        &reference(&TensorOp::Softcap { cap: 30.0 }, &[&x], 0)?,
        "softcap",
    )?;
    close(
        &bench.read(&difference)?,
        &reference(&TensorOp::Subtract, &[&x, &y], 0)?,
        "subtract",
    )?;
    let expected: Vec<f32> = (0..rows)
        .flat_map(|row| {
            reference(
                &TensorOp::Concat,
                &[
                    &x[row * width..(row + 1) * width],
                    &y[row * width..(row + 1) * width],
                ],
                0,
            )
            .unwrap_or_default()
        })
        .collect();
    close(&bench.read(&joined)?, &expected, "concat")?;
    let op = TensorOp::UnitNorm {
        head_dim: 128,
        epsilon: 1e-6,
    };
    close(
        &bench.read(&normed)?,
        &reference(&op, &[&x], 0)?,
        "unit norm",
    )
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn message_gate_kernels_match_the_references() -> Result<()> {
    let bench = Bench::new()?;
    let (rows, width) = (3, 384);
    let x = values(rows * width, 6, 40.0);
    let message = values(rows * width, 7, 3.0);
    // Pre-activations past tanh saturation on both sides.
    let forget = values(rows * width, 8, 6.0);
    let gain = values(rows * width, 9, 6.0);
    let tensors = [&x, &message, &forget, &gain].map(|values| bench.f32s(values.clone()));
    let [xs, ms, fs, gs] = tensors;
    let (xs, ms, fs, gs) = (xs?, ms?, fs?, gs?);
    let paired = bench.f32s(vec![f32::NAN; 2 * rows * width])?;
    let updated = bench.f32s(vec![f32::NAN; rows * width])?;
    bench.run(|scope| {
        let k: &dyn BlockResidual = &*bench.kernels.block_residual;
        k.unit_norm(
            scope,
            buffer(&paired)?,
            &[buffer(&xs)?, buffer(&ms)?],
            rows,
            width,
            1e-6,
        )
        .map_err(error)?;
        k.gated_update(
            scope,
            buffer(&updated)?,
            [buffer(&xs)?, buffer(&ms)?, buffer(&fs)?, buffer(&gs)?],
        )
        .map_err(error)
    })?;
    let op = TensorOp::UnitNorm {
        head_dim: width,
        epsilon: 1e-6,
    };
    let actual = bench.read(&paired)?;
    for row in 0..rows {
        let span = row * width..(row + 1) * width;
        let expected = reference(&op, &[&x[span.clone()], &message[span]], 0)?;
        close(
            &actual[2 * row * width..2 * (row + 1) * width],
            &expected,
            &format!("unit norm pair row {row}"),
        )?;
    }
    close(
        &bench.read(&updated)?,
        &reference(&TensorOp::GatedUpdate, &[&x, &message, &forget, &gain], 0)?,
        "gated update",
    )
}

/// Three clips in one launch: a scaled clip whose log gain changes inside the chunk, an unscaled
/// one and a scaled one of other head shapes.
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn head_clips_read_each_rows_position() -> Result<()> {
    let bench = Bench::new()?;
    let rows = 4;
    let shapes = [
        (3, 16, true, true),
        (2, 32, false, false),
        (5, 8, true, false),
    ];
    let log = LogScale {
        alpha: 0.1,
        floor: 8192.0,
    };
    // A chunk starting at 8190: the gain changes inside it.
    let metadata = bench.i32s(vec![8190, 4, 0])?;
    let inputs: Vec<(Vec<f32>, Vec<f32>)> = shapes
        .iter()
        .enumerate()
        .map(|(c, &(heads, dim, _, _))| {
            (
                values(rows * heads * dim, 3 + c, 20.0),
                values(heads * dim, 9 + c, 1.5),
            )
        })
        .collect();
    let uploaded = inputs
        .iter()
        .map(|(x, scale)| {
            Ok::<_, Error>((
                bench.f32s(x.clone())?,
                bench.f32s(scale.clone())?,
                bench.f32s(vec![f32::NAN; x.len()])?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    bench.run(|scope| {
        let positions = Positions {
            metadata: buffer(&metadata)?,
            rows: Rows::Prefill,
        };
        let clips = shapes
            .iter()
            .zip(&uploaded)
            .map(|(&(heads, dim, scaled, gain), (xs, ss, out))| {
                Ok(HeadClip {
                    out: buffer(out)?,
                    x: buffer(xs)?,
                    scale: scaled.then(|| buffer(ss)).transpose()?,
                    heads,
                    dim,
                    threshold: 8.0,
                    log_scale: gain.then_some(LogGain {
                        alpha: log.alpha,
                        floor: log.floor,
                        positions,
                    }),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        bench
            .kernels
            .block_residual
            .head_clip(scope, &clips)
            .map_err(error)
    })?;
    for (c, (&(heads, dim, scaled, gain), ((x, scale), (_, _, out)))) in
        shapes.iter().zip(inputs.iter().zip(&uploaded)).enumerate()
    {
        let op = TensorOp::HeadClip {
            heads,
            head_dim: dim,
            threshold: 8.0,
            scaled,
            log_scale: gain.then_some(log),
        };
        let actual = bench.read(out)?;
        for row in 0..rows {
            let span = row * heads * dim..(row + 1) * heads * dim;
            let mut operands: Vec<&[f32]> = vec![&x[span.clone()]];
            if scaled {
                operands.push(scale);
            }
            let expected = reference(&op, &operands, 8190 + row)?;
            close(&actual[span], &expected, &format!("clip {c} row {row}"))?;
        }
    }
    Ok(())
}

/// A static and a dynamic convolution of one prompt chunk in one launch.
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn paired_short_convolutions_match_the_reference() -> Result<()> {
    let bench = Bench::new()?;
    let (channels, steps) = CONV;
    let cases = [ConvCase::new(None), ConvCase::new(Some(8))];
    let metadata = bench.i32s(vec![0, i32::try_from(steps).map_err(error)?, 0])?;
    let mut uploads = Vec::new();
    for case in &cases {
        let history = (0..3)
            .map(|_| bench.f32s(vec![0.0; channels]))
            .collect::<Result<Vec<_>>>()?;
        let taps = case
            .taps
            .as_ref()
            .map(|(taps, heads)| Ok::<_, Error>((bench.f32s(taps.clone())?, *heads)))
            .transpose()?;
        uploads.push((
            bench.f32s(case.x.clone())?,
            bench.f32s(case.weight.clone())?,
            taps,
            history,
            bench.f32s(vec![f32::NAN; case.x.len()])?,
        ));
    }
    bench.run(|scope| {
        let convolutions = uploads
            .iter()
            .map(|(xs, ws, taps, history, out)| {
                let operands = ShortConvOperands {
                    out: buffer(out)?,
                    history: [
                        buffer(&history[0])?,
                        buffer(&history[1])?,
                        buffer(&history[2])?,
                    ],
                    x: buffer(xs)?,
                    weight: buffer(ws)?,
                    taps: taps
                        .as_ref()
                        .map(|(t, heads)| Ok::<_, Error>((buffer(t)?, *heads)))
                        .transpose()?,
                };
                Ok(ShortConv { operands, channels })
            })
            .collect::<Result<Vec<_>>>()?;
        let positions = Positions {
            metadata: buffer(&metadata)?,
            rows: Rows::Prefill,
        };
        bench
            .kernels
            .block_residual
            .short_conv(scope, &convolutions, positions)
            .map_err(error)
    })?;
    for (c, (case, (_, _, _, history, out))) in cases.iter().zip(&uploads).enumerate() {
        let (expected, reference_history) = case.reference()?;
        close(&bench.read(out)?, &expected, &format!("paired conv {c}"))?;
        for (slot, tensor) in history.iter().enumerate() {
            let expected: Vec<f32> = (0..channels)
                .map(|ch| reference_history[ch * 3 + slot])
                .collect();
            close(
                &bench.read(tensor)?,
                &expected,
                &format!("paired conv {c} history {slot}"),
            )?;
        }
    }
    Ok(())
}

/// The softcapped gated linear unit over interleaved pairs and over runs of seven gates, three
/// rows of 8 heads each.
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn softcapped_glu_matches_the_reference() -> Result<()> {
    let bench = Bench::new()?;
    let caps = [10.0, 30.0];
    for run in [1, 7] {
        let pairs = 3 * 8 * run * 4;
        let x = values(2 * pairs, 60 + run, 25.0);
        let xs = bench.f32s(x.clone())?;
        let out = bench.f32s(vec![f32::NAN; pairs])?;
        bench.run(|scope| {
            bench
                .kernels
                .block_residual
                .softcap_glu(scope, buffer(&out)?, buffer(&xs)?, run, caps)
                .map_err(error)
        })?;
        let op = TensorOp::SoftcapGlu {
            gate_cap: caps[0],
            up_cap: caps[1],
            run,
        };
        close(
            &bench.read(&out)?,
            &reference(&op, &[&x], 0)?,
            &format!("softcapped GLU run {run}"),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn depth_mix_and_sigmoid_routing_match_the_references() -> Result<()> {
    let bench = Bench::new()?;
    let (rows, hidden, sources) = (2, 512, 5);
    let query = values(hidden, 5, 1.0);
    let rows_of: Vec<Vec<f32>> = (0..sources)
        .map(|s| {
            values(
                rows * hidden,
                10 + s,
                2.0 + f32::from(u8::try_from(s).unwrap_or(0)),
            )
        })
        .collect();
    let q = bench.f32s(query.clone())?;
    let uploaded: Vec<_> = rows_of
        .iter()
        .map(|r| bench.f32s(r.clone()))
        .collect::<Result<_>>()?;
    let mixed = bench.f32s(vec![f32::NAN; rows * hidden])?;
    let (experts, active) = (128, 8);
    let logits = values(rows * experts, 20, 3.0);
    let bias = values(experts, 21, 0.3);
    let (ls, bs) = (bench.f32s(logits.clone())?, bench.f32s(bias.clone())?);
    let routes = bench.f32s(vec![f32::NAN; rows * active * 2])?;
    // The chunk's last row is padding: it must route to no expert with no weight.
    let real = rows - 1;
    let metadata = bench.i32s(vec![0, i32::try_from(real).map_err(error)?, 0])?;
    bench.run(|scope| {
        let sources: Vec<_> = uploaded.iter().map(buffer).collect::<Result<_>>()?;
        bench
            .kernels
            .block_residual
            .depth_mix(scope, &[buffer(&mixed)?], buffer(&q)?, &sources, 1e-6, None)
            .map_err(error)?;
        bench
            .kernels
            .block_residual
            .sigmoid_route(
                scope,
                buffer(&routes)?,
                buffer(&ls)?,
                buffer(&bs)?,
                active,
                true,
                8.0,
                Some(Positions {
                    metadata: buffer(&metadata)?,
                    rows: Rows::Prefill,
                }),
            )
            .map_err(error)
    })?;
    let mix = TensorOp::DepthMix {
        queries: 1,
        hidden,
        epsilon: 1e-6,
    };
    let route = TensorOp::MoeRoute {
        experts,
        active,
        normalize: true,
        scoring: RouteScoring::Sigmoid { scale: 8.0 },
    };
    let (mixed, routes) = (bench.read(&mixed)?, bench.read(&routes)?);
    for row in 0..rows {
        let span = row * hidden..(row + 1) * hidden;
        let mut inputs: Vec<&[f32]> = vec![&query];
        inputs.extend(rows_of.iter().map(|r| &r[span.clone()]));
        close(
            &mixed[span.clone()],
            &reference(&mix, &inputs, 0)?,
            &format!("mix row {row}"),
        )?;
        let expected = if row < real {
            reference(
                &route,
                &[&logits[row * experts..(row + 1) * experts], &bias],
                0,
            )?
        } else {
            [vec![-1.0; active], vec![0.0; active]].concat()
        };
        close(
            &routes[row * 2 * active..(row + 1) * 2 * active],
            &expected,
            &format!("route row {row}"),
        )?;
    }
    Ok(())
}

/// A depth mix that applies the following RMS norm itself, over a row whose last thread holds a
/// partial set of values, and routing over more experts than one value per lane.
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn normed_depth_mix_and_wide_routing_match_the_references() -> Result<()> {
    let bench = Bench::new()?;
    let (rows, hidden, sources) = (2, 2312, 7);
    let query = values(hidden, 40, 1.0);
    let rows_of: Vec<Vec<f32>> = (0..sources)
        .map(|s| values(rows * hidden, 41 + s, 1.5))
        .collect();
    let scale = values(hidden, 50, 0.4);
    let (epsilon, offset) = (1e-5, 1.0);
    let (experts, active) = (300, 6);
    let logits = values(rows * experts, 51, 3.0);
    let bias = values(experts, 52, 0.3);
    let q = bench.f32s(query.clone())?;
    let uploaded: Vec<_> = rows_of
        .iter()
        .map(|r| bench.f32s(r.clone()))
        .collect::<Result<_>>()?;
    let weight = bench.f32s(scale.clone())?;
    let normed = bench.f32s(vec![f32::NAN; rows * hidden])?;
    let (ls, bs) = (bench.f32s(logits.clone())?, bench.f32s(bias.clone())?);
    let routes = bench.f32s(vec![f32::NAN; rows * active * 2])?;
    bench.run(|scope| {
        let sources: Vec<_> = uploaded.iter().map(buffer).collect::<Result<_>>()?;
        let norm = MixNorm {
            weight: buffer(&weight)?,
            epsilon,
            offset,
        };
        let kernels = &bench.kernels.block_residual;
        kernels
            .depth_mix(
                scope,
                &[buffer(&normed)?],
                buffer(&q)?,
                &sources,
                1e-6,
                Some(norm),
            )
            .map_err(error)?;
        kernels
            .sigmoid_route(
                scope,
                buffer(&routes)?,
                buffer(&ls)?,
                buffer(&bs)?,
                active,
                false,
                2.0,
                None,
            )
            .map_err(error)
    })?;
    let mix = TensorOp::DepthMix {
        queries: 1,
        hidden,
        epsilon: 1e-6,
    };
    let norm = TensorOp::Norm {
        epsilon,
        offset,
        head_dim: hidden,
    };
    let route = TensorOp::MoeRoute {
        experts,
        active,
        normalize: false,
        scoring: RouteScoring::Sigmoid { scale: 2.0 },
    };
    let (normed, routes) = (bench.read(&normed)?, bench.read(&routes)?);
    for row in 0..rows {
        let span = row * hidden..(row + 1) * hidden;
        let mut inputs: Vec<&[f32]> = vec![&query];
        inputs.extend(rows_of.iter().map(|r| &r[span.clone()]));
        let mixed = reference(&mix, &inputs, 0)?;
        let expected = reference(&norm, &[&mixed, &scale], 0)?;
        close(&normed[span], &expected, &format!("normed mix row {row}"))?;
        let expected = reference(
            &route,
            &[&logits[row * experts..(row + 1) * experts], &bias],
            0,
        )?;
        close(
            &routes[row * 2 * active..(row + 1) * 2 * active],
            &expected,
            &format!("wide route row {row}"),
        )?;
    }
    Ok(())
}

/// Prompt-chunk rows take one CTA per row (decode rows a cluster each): the plain and the normed
/// mix over 20 rows.
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn depth_mix_over_prompt_rows_matches_the_reference() -> Result<()> {
    let bench = Bench::new()?;
    let (rows, hidden, sources) = (20, 2312, 5);
    let query = values(hidden, 70, 1.0);
    let rows_of: Vec<Vec<f32>> = (0..sources)
        .map(|s| values(rows * hidden, 71 + s, 1.5))
        .collect();
    let scale = values(hidden, 80, 0.4);
    let q = bench.f32s(query.clone())?;
    let uploaded: Vec<_> = rows_of
        .iter()
        .map(|r| bench.f32s(r.clone()))
        .collect::<Result<_>>()?;
    let weight = bench.f32s(scale.clone())?;
    let mixed = bench.f32s(vec![f32::NAN; rows * hidden])?;
    let normed = bench.f32s(vec![f32::NAN; rows * hidden])?;
    bench.run(|scope| {
        let sources: Vec<_> = uploaded.iter().map(buffer).collect::<Result<_>>()?;
        let kernels = &bench.kernels.block_residual;
        kernels
            .depth_mix(scope, &[buffer(&mixed)?], buffer(&q)?, &sources, 1e-6, None)
            .map_err(error)?;
        let norm = MixNorm {
            weight: buffer(&weight)?,
            epsilon: 1e-5,
            offset: 1.0,
        };
        kernels
            .depth_mix(
                scope,
                &[buffer(&normed)?],
                buffer(&q)?,
                &sources,
                1e-6,
                Some(norm),
            )
            .map_err(error)
    })?;
    let mix = TensorOp::DepthMix {
        queries: 1,
        hidden,
        epsilon: 1e-6,
    };
    let norm = TensorOp::Norm {
        epsilon: 1e-5,
        offset: 1.0,
        head_dim: hidden,
    };
    let (mixed, normed) = (bench.read(&mixed)?, bench.read(&normed)?);
    for row in 0..rows {
        let span = row * hidden..(row + 1) * hidden;
        let mut inputs: Vec<&[f32]> = vec![&query];
        inputs.extend(rows_of.iter().map(|r| &r[span.clone()]));
        let expected = reference(&mix, &inputs, 0)?;
        close(
            &mixed[span.clone()],
            &expected,
            &format!("prompt mix row {row}"),
        )?;
        let expected = reference(&norm, &[&expected, &scale], 0)?;
        close(
            &normed[span],
            &expected,
            &format!("prompt normed mix row {row}"),
        )?;
    }
    Ok(())
}

/// Six queries of one depth mix, over decode rows (a cluster per row, four queries per launch) and
/// over prompt rows (one launch per query).
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn multi_query_depth_mix_matches_the_reference() -> Result<()> {
    let bench = Bench::new()?;
    let (hidden, sources, queries) = (2312, 6, 6);
    for rows in [2, 20] {
        let query = values(queries * hidden, 90 + rows, 1.0);
        let rows_of: Vec<Vec<f32>> = (0..sources)
            .map(|s| values(rows * hidden, 91 + s, 1.5))
            .collect();
        let q = bench.f32s(query.clone())?;
        let uploaded: Vec<_> = rows_of
            .iter()
            .map(|r| bench.f32s(r.clone()))
            .collect::<Result<_>>()?;
        let outs = (0..queries)
            .map(|_| bench.f32s(vec![f32::NAN; rows * hidden]))
            .collect::<Result<Vec<_>>>()?;
        bench.run(|scope| {
            let sources: Vec<_> = uploaded.iter().map(buffer).collect::<Result<_>>()?;
            let targets: Vec<_> = outs.iter().map(buffer).collect::<Result<_>>()?;
            bench
                .kernels
                .block_residual
                .depth_mix(scope, &targets, buffer(&q)?, &sources, 1e-6, None)
                .map_err(error)
        })?;
        let op = TensorOp::DepthMix {
            queries,
            hidden,
            epsilon: 1e-6,
        };
        let actual = outs
            .iter()
            .map(|out| bench.read(out))
            .collect::<Result<Vec<_>>>()?;
        for row in 0..rows {
            let span = row * hidden..(row + 1) * hidden;
            let mut inputs: Vec<&[f32]> = vec![&query];
            inputs.extend(rows_of.iter().map(|r| &r[span.clone()]));
            let expected = reference_operation(&op, &inputs, None, 0, 0)?;
            for (k, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                close(
                    &actual[span.clone()],
                    expected,
                    &format!("{rows}-row mix query {k} row {row}"),
                )?;
            }
        }
    }
    Ok(())
}

/// Channels and tokens of the short-convolution cases.
const CONV: (usize, usize) = (256, 6);

/// One case's inputs: activation rows, static taps and optional per-row taps.
struct ConvCase {
    x: Vec<f32>,
    weight: Vec<f32>,
    taps: Option<(Vec<f32>, usize)>,
}

impl ConvCase {
    fn new(dynamic: Option<usize>) -> Self {
        let (channels, steps) = CONV;
        Self {
            x: values(steps * channels, 30, 2.0),
            weight: values(channels * 4, 31, 0.7),
            taps: dynamic.map(|heads| (values(steps * heads * 4, 32, 0.5), heads)),
        }
    }

    fn row_taps(&self, step: usize) -> Option<(&[f32], usize)> {
        self.taps
            .as_ref()
            .map(|(taps, heads)| (&taps[step * heads * 4..(step + 1) * heads * 4], *heads))
    }

    /// The reference outputs of every step and the history it commits.
    fn reference(&self) -> Result<(Vec<f32>, Vec<f32>)> {
        let (channels, steps) = CONV;
        let op = TensorOp::ShortConv {
            channels,
            kernel: 4,
            dynamic_heads: self.taps.as_ref().map(|(_, heads)| *heads),
        };
        let mut state = PhysicalTensor::Conv {
            channels,
            kernel: 4,
            history: vec![0.0; channels * 3],
        };
        let mut outputs = Vec::with_capacity(self.x.len());
        for step in 0..steps {
            let mut inputs: Vec<&[f32]> = vec![
                &self.x[step * channels..(step + 1) * channels],
                &self.weight,
            ];
            if let Some((taps, _)) = self.row_taps(step) {
                inputs.push(taps);
            }
            outputs.extend(reference_operation(&op, &inputs, Some(&mut state), 0, step)?.remove(0));
        }
        let PhysicalTensor::Conv { history, .. } = state else {
            return Err(Error::invariant("conv state"));
        };
        Ok((outputs, history))
    }

    /// One launch over `x` rows against `history`, with `metadata` and per-row `taps`.
    fn launch(
        &self,
        bench: &Bench,
        history: &[Arc<Tensor<f32>>],
        (x, taps): (&[f32], Option<(&[f32], usize)>),
        positions: (Vec<i32>, Rows),
    ) -> Result<Vec<f32>> {
        let (xs, out) = (
            bench.f32s(x.to_vec())?,
            bench.f32s(vec![f32::NAN; x.len()])?,
        );
        let (ws, metadata) = (bench.f32s(self.weight.clone())?, bench.i32s(positions.0)?);
        let ts = taps
            .map(|(taps, heads)| Ok::<_, Error>((bench.f32s(taps.to_vec())?, heads)))
            .transpose()?;
        bench.run(|scope| {
            let operands = ShortConvOperands {
                out: buffer(&out)?,
                history: [
                    buffer(&history[0])?,
                    buffer(&history[1])?,
                    buffer(&history[2])?,
                ],
                x: buffer(&xs)?,
                weight: buffer(&ws)?,
                taps: ts
                    .as_ref()
                    .map(|(t, heads)| Ok::<_, Error>((buffer(t)?, *heads)))
                    .transpose()?,
            };
            let positions = Positions {
                metadata: buffer(&metadata)?,
                rows: positions.1,
            };
            let convolution = ShortConv {
                operands,
                channels: CONV.0,
            };
            bench
                .kernels
                .block_residual
                .short_conv(scope, &[convolution], positions)
                .map_err(error)
        })?;
        bench.read(&out)
    }
}

/// The short convolution over the case's tokens, decode lane by lane or as one prefill chunk.
fn short_conv_case(bench: &Bench, dynamic: Option<usize>, rows: Rows) -> Result<()> {
    let (channels, steps) = CONV;
    let case = ConvCase::new(dynamic);
    let (expected, reference_history) = case.reference()?;
    let history: Vec<_> = (0..3)
        .map(|_| bench.f32s(vec![0.0; channels]))
        .collect::<Result<_>>()?;
    let actual = match rows {
        Rows::Prefill => {
            let metadata = vec![0, i32::try_from(steps).map_err(error)?, 0];
            let taps = case
                .taps
                .as_ref()
                .map(|(taps, heads)| (taps.as_slice(), *heads));
            case.launch(bench, &history, (&case.x, taps), (metadata, rows))?
        }
        Rows::Lanes => {
            let mut actual = Vec::new();
            for step in 0..steps {
                let metadata = vec![0, 0, i32::try_from(step).map_err(error)?, 0];
                let x = &case.x[step * channels..(step + 1) * channels];
                actual.extend(case.launch(
                    bench,
                    &history,
                    (x, case.row_taps(step)),
                    (metadata, rows),
                )?);
            }
            actual
        }
    };
    close(
        &actual,
        &expected,
        &format!("short conv {dynamic:?} {rows:?}"),
    )?;
    // The committed history is the last three inputs, oldest first.
    for (slot, tensor) in history.iter().enumerate() {
        let expected: Vec<f32> = (0..channels)
            .map(|c| reference_history[c * 3 + slot])
            .collect();
        close(&bench.read(tensor)?, &expected, &format!("history {slot}"))?;
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn short_convolutions_match_the_reference_in_decode_and_prefill() -> Result<()> {
    let bench = Bench::new()?;
    for dynamic in [None, Some(4)] {
        for rows in [Rows::Lanes, Rows::Prefill] {
            short_conv_case(&bench, dynamic, rows)?;
        }
    }
    Ok(())
}

/// Attention geometry of the biased-attention cases: heads, KV heads, head dimension, rank.
const HEADS: (usize, usize, usize, usize) = (4, 2, 128, 16);
/// Tokens of the biased-attention cases.
const STEPS: usize = 70;

/// One case's per-token operands.
struct AttentionCase {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    relative: Vec<f32>,
    bank: Vec<f32>,
    sinks: Vec<f32>,
}

impl AttentionCase {
    fn new(extent: usize) -> Self {
        let (heads, kv_heads, dim, rank) = HEADS;
        Self {
            q: values(STEPS * heads * dim, 40, 1.0),
            k: values(STEPS * kv_heads * dim, 41, 1.0),
            v: values(STEPS * kv_heads * dim, 42, 1.0),
            relative: values(STEPS * heads * rank, 43, 0.5),
            bank: values(rank * extent, 44, 0.5),
            sinks: values(STEPS * heads, 45, 1.0),
        }
    }

    fn reference(&self, window: Option<usize>, extent: usize) -> Result<Vec<f32>> {
        let (heads, kv_heads, dim, rank) = HEADS;
        let width = kv_heads * dim;
        let op = TensorOp::Attention {
            query_heads: heads,
            kv_heads,
            head_dim: dim,
            window,
            bias: Some(RelativeBias { rank, extent }),
            sinks: true,
            bidirectional: false,
            scale: None,
            sparse: None,
        };
        let mut state = PhysicalTensor::Kv {
            keys: PagedRows::new(width, BLOCK, STEPS)?,
            values: PagedRows::new(width, BLOCK, STEPS)?,
        };
        let mut expected = Vec::new();
        for step in 0..STEPS {
            let inputs: [&[f32]; 6] = [
                &self.q[step * heads * dim..(step + 1) * heads * dim],
                &self.k[step * width..(step + 1) * width],
                &self.v[step * width..(step + 1) * width],
                &self.relative[step * heads * rank..(step + 1) * heads * rank],
                &self.bank,
                &self.sinks[step * heads..(step + 1) * heads],
            ];
            expected
                .extend(reference_operation(&op, &inputs, Some(&mut state), 0, step)?.remove(0));
        }
        Ok(expected)
    }

    /// The `[kv_heads, rows, dim]` cache holding every step behind a reversed block table.
    fn paged(&self) -> (Vec<f32>, Vec<f32>, Vec<i32>) {
        let (_, kv_heads, dim, _) = HEADS;
        let width = kv_heads * dim;
        let cache_rows = STEPS.div_ceil(BLOCK) * BLOCK;
        let table: Vec<i32> = (0..cache_rows / BLOCK)
            .rev()
            .map(|b| i32::try_from(b).unwrap_or(0))
            .collect();
        let mut keys = vec![0.0; kv_heads * cache_rows * dim];
        let mut vals = vec![0.0; kv_heads * cache_rows * dim];
        for step in 0..STEPS {
            let physical = usize::try_from(table[step / BLOCK]).unwrap_or(0) * BLOCK + step % BLOCK;
            for g in 0..kv_heads {
                let (source, target) = (step * width + g * dim, (g * cache_rows + physical) * dim);
                keys[target..target + dim].copy_from_slice(&self.k[source..source + dim]);
                vals[target..target + dim].copy_from_slice(&self.v[source..source + dim]);
            }
        }
        (keys, vals, table)
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn biased_attention_with_sinks_matches_the_reference() -> Result<()> {
    let bench = Bench::new()?;
    let (heads, kv_heads, dim, rank) = HEADS;
    // A sliding window shorter than the sequence, and a bias extent shorter than the window.
    for (window, extent) in [(Some(40), 24), (None, 64)] {
        let case = AttentionCase::new(extent);
        let expected = case.reference(window, extent)?;
        let (keys, vals, table) = case.paged();
        let (ks, vs, ts) = (bench.f32s(keys)?, bench.f32s(vals)?, bench.i32s(table)?);
        let (qs, rs) = (
            bench.f32s(case.q.clone())?,
            bench.f32s(case.relative.clone())?,
        );
        let (bk, sk) = (
            bench.f32s(case.bank.clone())?,
            bench.f32s(case.sinks.clone())?,
        );
        let out = bench.f32s(vec![f32::NAN; STEPS * heads * dim])?;
        let metadata = bench.i32s(vec![0, i32::try_from(STEPS).map_err(error)?, 0])?;
        bench.run(|scope| {
            let plan = BiasedAttention {
                heads,
                kv_heads,
                dim,
                window: window.unwrap_or(0),
                rank,
                extent,
                block: BLOCK,
                table_stride: 0,
            };
            let cache = KvCache {
                buffers: KvBuffers::F32 {
                    keys: buffer(&ks)?,
                    values: buffer(&vs)?,
                },
                groups: kv_heads,
                dim,
                scales: [1.0, 1.0],
            };
            let operands = AttentionOperands {
                out: buffer(&out)?,
                query: buffer(&qs)?,
                cache,
                relative: buffer(&rs)?,
                bank: buffer(&bk)?,
                sinks: buffer(&sk)?,
                table: buffer(&ts)?,
            };
            let positions = Positions {
                metadata: buffer(&metadata)?,
                rows: Rows::Prefill,
            };
            bench
                .kernels
                .block_residual
                .attention(scope, plan, operands, positions)
                .map_err(error)
        })?;
        close(
            &bench.read(&out)?,
            &expected,
            &format!("attention window {window:?}"),
        )?;
    }
    Ok(())
}

/// Fields of one lane's metadata row and the field holding its position.
const LANE_FIELDS: usize = 4;
const LANE_POSITION: usize = 2;

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn biased_attention_over_decode_lanes_matches_the_reference() -> Result<()> {
    let bench = Bench::new()?;
    let (heads, kv_heads, dim, rank) = HEADS;
    let (window, extent) = (Some(40), 24);
    let case = AttentionCase::new(extent);
    let expected = case.reference(window, extent)?;
    let (keys, vals, table) = case.paged();
    // Two busy lanes, one past the window and one inside it, and an idle lane.
    let lanes: [Option<usize>; 3] = [Some(STEPS - 1), Some(10), None];
    let row = |values: &[f32], width: usize, step: Option<usize>| {
        step.map_or_else(
            || vec![0.0; width],
            |step| values[step * width..(step + 1) * width].to_vec(),
        )
    };
    let gather = |values: &[f32], width: usize| -> Vec<f32> {
        lanes
            .iter()
            .flat_map(|step| row(values, width, *step))
            .collect()
    };
    let mut metadata = vec![0; lanes.len() * LANE_FIELDS];
    for (lane, step) in lanes.iter().enumerate() {
        metadata[lane * LANE_FIELDS + LANE_POSITION] =
            step.map_or(Ok(-1), i32::try_from).map_err(error)?;
    }
    let stride = table.len();
    let tables: Vec<i32> = lanes.iter().flat_map(|_| table.clone()).collect();
    let (ks, vs, ts) = (bench.f32s(keys)?, bench.f32s(vals)?, bench.i32s(tables)?);
    let qs = bench.f32s(gather(&case.q, heads * dim))?;
    let rs = bench.f32s(gather(&case.relative, heads * rank))?;
    let sk = bench.f32s(gather(&case.sinks, heads))?;
    let bk = bench.f32s(case.bank)?;
    let md = bench.i32s(metadata)?;
    let out = bench.f32s(vec![f32::NAN; lanes.len() * heads * dim])?;
    bench.run(|scope| {
        let plan = BiasedAttention {
            heads,
            kv_heads,
            dim,
            window: window.unwrap_or(0),
            rank,
            extent,
            block: BLOCK,
            table_stride: stride,
        };
        let cache = KvCache {
            buffers: KvBuffers::F32 {
                keys: buffer(&ks)?,
                values: buffer(&vs)?,
            },
            groups: kv_heads,
            dim,
            scales: [1.0, 1.0],
        };
        let operands = AttentionOperands {
            out: buffer(&out)?,
            query: buffer(&qs)?,
            cache,
            relative: buffer(&rs)?,
            bank: buffer(&bk)?,
            sinks: buffer(&sk)?,
            table: buffer(&ts)?,
        };
        let positions = Positions {
            metadata: buffer(&md)?,
            rows: Rows::Lanes,
        };
        bench
            .kernels
            .block_residual
            .attention(scope, plan, operands, positions)
            .map_err(error)
    })?;
    close(
        &bench.read(&out)?,
        &gather(&expected, heads * dim),
        "attention over decode lanes",
    )
}

struct BiasedLaunch<'a> {
    qs: &'a Tensor<f32>,
    rs: &'a Tensor<f32>,
    bk: &'a Tensor<f32>,
    sk: &'a Tensor<f32>,
    md: &'a Tensor<i32>,
    out: &'a Tensor<f32>,
}

fn run_bf16_biased_attention(
    bench: &Bench,
    cache: KvCache<'_>,
    table: &Arc<Tensor<i32>>,
    (window, extent, rows, stride): (usize, usize, Rows, usize),
    launch: &BiasedLaunch<'_>,
) -> Result<()> {
    let (heads, kv_heads, dim, rank) = HEADS;
    bench.run(|scope| {
        let plan = BiasedAttention {
            heads,
            kv_heads,
            dim,
            window,
            rank,
            extent,
            block: BLOCK,
            table_stride: stride,
        };
        let operands = AttentionOperands {
            out: buffer(launch.out)?,
            query: buffer(launch.qs)?,
            cache,
            relative: buffer(launch.rs)?,
            bank: buffer(launch.bk)?,
            sinks: buffer(launch.sk)?,
            table: buffer(table)?,
        };
        let positions = Positions {
            metadata: buffer(launch.md)?,
            rows,
        };
        bench
            .kernels
            .block_residual
            .attention(scope, plan, operands, positions)
            .map_err(error)
    })
}

fn gather_lane_rows(values: &[f32], width: usize, lanes: &[Option<usize>]) -> Vec<f32> {
    lanes
        .iter()
        .flat_map(|step| {
            let s = step.unwrap_or(0);
            values[s * width..(s + 1) * width].to_vec()
        })
        .collect()
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn bf16_biased_attention_matches_reference_in_prefill_and_lanes() -> Result<()> {
    use crate::kernel_source::runtime::bf16;

    let bench = Bench::new()?;
    let (heads, kv_heads, dim, rank) = HEADS;
    let (window, extent) = (Some(40), 24);
    let mut case = AttentionCase::new(extent);
    for v in case.k.iter_mut().chain(case.v.iter_mut()) {
        *v = bf16::from_f32(*v).to_f32();
    }
    let expected = case.reference(window, extent)?;
    let (keys, vals, table) = case.paged();
    let runtime = bench.device.runtime();
    let ks = runtime.upload(keys.iter().copied().map(bf16::from_f32).collect())?;
    let vs = runtime.upload(vals.iter().copied().map(bf16::from_f32).collect())?;
    let ts = bench.i32s(table.clone())?;
    let (qs, rs) = (
        bench.f32s(case.q.clone())?,
        bench.f32s(case.relative.clone())?,
    );
    let (bk, sk) = (
        bench.f32s(case.bank.clone())?,
        bench.f32s(case.sinks.clone())?,
    );
    let out = bench.f32s(vec![f32::NAN; STEPS * heads * dim])?;
    let md = bench.i32s(vec![0, i32::try_from(STEPS).map_err(error)?, 0])?;
    let cache = KvCache {
        buffers: KvBuffers::Bf16 {
            keys: ks.operand(),
            values: vs.operand(),
        },
        groups: kv_heads,
        dim,
        scales: [1.0, 1.0],
    };
    let w = window.unwrap_or(0);
    run_bf16_biased_attention(
        &bench,
        cache,
        &ts,
        (w, extent, Rows::Prefill, 0),
        &BiasedLaunch {
            qs: &qs,
            rs: &rs,
            bk: &bk,
            sk: &sk,
            md: &md,
            out: &out,
        },
    )?;
    close(&bench.read(&out)?, &expected, "bf16 prefill attention")?;

    let lanes = [Some(STEPS - 1), Some(10)];
    let mut lane_meta = vec![0; lanes.len() * LANE_FIELDS];
    for (lane, step) in lanes.iter().enumerate() {
        lane_meta[lane * LANE_FIELDS + LANE_POSITION] =
            step.map_or(Ok(-1), i32::try_from).map_err(error)?;
    }
    let tables = bench.i32s(lanes.iter().flat_map(|_| table.clone()).collect())?;
    let q_lanes = bench.f32s(gather_lane_rows(&case.q, heads * dim, &lanes))?;
    let r_lanes = bench.f32s(gather_lane_rows(&case.relative, heads * rank, &lanes))?;
    let s_lanes = bench.f32s(gather_lane_rows(&case.sinks, heads, &lanes))?;
    let md_lanes = bench.i32s(lane_meta)?;
    let out_lanes = bench.f32s(vec![f32::NAN; lanes.len() * heads * dim])?;
    run_bf16_biased_attention(
        &bench,
        cache,
        &tables,
        (w, extent, Rows::Lanes, table.len()),
        &BiasedLaunch {
            qs: &q_lanes,
            rs: &r_lanes,
            bk: &bk,
            sk: &s_lanes,
            md: &md_lanes,
            out: &out_lanes,
        },
    )?;
    close(
        &bench.read(&out_lanes)?,
        &gather_lane_rows(&expected, heads * dim, &lanes),
        "bf16 decode lanes attention",
    )
}
