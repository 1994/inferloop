//! Stream-residual and PLE entries against scalar references, over F32 and BF16 activations.
use crate::aot::kernels;
use crate::aot::runtime::{Allocation, Device, bf16};
use crate::contract::buffer::FloatBuffer;
use crate::contract::kernels::Kernels;
use crate::contract::ple::DilatedConvPlan;
use crate::contract::recording::Recording;
use crate::contract::stream_residual::{ScatterNormBuffers, StreamShape};
use infer_core::Result;

const ROWS: usize = 3;
const STREAMS: usize = 4;
/// A width the four-element paths serve, and one only the scalar tails do.
const WIDTHS: [usize; 2] = [64, 6];
const EPSILON: f32 = 1e-6;
const SCALE: f32 = 0.25;
/// Relative slack of the F32 entries, whose sums run in another order than the reference.
const F32_SLACK: f32 = 1e-5;
/// One BF16 result differs from the exact value by at most half a unit in its eighth bit.
const BF16_SLACK: f32 = 1.0 / 256.0 + F32_SLACK;
const PLE_CLAMP: f32 = 1e-6;

fn number(value: usize) -> f32 {
    f32::from(u16::try_from(value).expect("small test value"))
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Values BF16 holds exactly, so both element types start from the same inputs.
fn pattern(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (number((i * 37 + seed * 11) % 61) - 30.0) / 16.0)
        .collect()
}

enum Values {
    F32(Allocation<f32>),
    Bf16(Allocation<bf16>),
}

impl Values {
    fn buffer(&self) -> FloatBuffer<'_> {
        match self {
            Self::F32(values) => values.buffer().into(),
            Self::Bf16(values) => values.bf16_buffer().into(),
        }
    }
}

struct Bench {
    device: Device,
    kernels: Kernels,
    narrow: bool,
}

impl Bench {
    fn upload(&self, values: &[f32]) -> Values {
        if self.narrow {
            let values = values
                .iter()
                .map(|&v| bf16::from_f32(v))
                .collect::<Vec<_>>();
            Values::Bf16(self.device.upload(values).expect("upload"))
        } else {
            Values::F32(self.device.upload(values.to_vec()).expect("upload"))
        }
    }

    fn zeros(&self, len: usize) -> Values {
        self.upload(&vec![0.0; len])
    }

    fn run(&self, record: impl FnOnce(&Recording<'_>, &Kernels) -> Result<()>) {
        let graph = self
            .device
            .capture(|recording| record(recording, &self.kernels))
            .expect("capture");
        self.device.submit(&graph).expect("submit");
        self.device.synchronize().expect("synchronize");
    }

    fn check(&self, actual: &Values, expected: &[f32], label: &str) {
        let (actual, slack) = match actual {
            Values::F32(values) => (self.device.read(values).expect("read"), F32_SLACK),
            Values::Bf16(values) => {
                let values = self.device.read(values).expect("read");
                (values.iter().map(|v| v.to_f32()).collect(), BF16_SLACK)
            }
        };
        assert_eq!(actual.len(), expected.len(), "{label} length");
        for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (got - want).abs() <= want.abs().mul_add(slack, F32_SLACK),
                "{label} at {index}: got {got}, expected {want}, narrow {}",
                self.narrow
            );
        }
    }
}

fn each_case(check: impl Fn(&Bench, usize)) {
    for narrow in [false, true] {
        let (device, _) = Device::open(0).expect("CUDA device");
        let bench = Bench {
            device,
            kernels: kernels(0),
            narrow,
        };
        for width in WIDTHS {
            check(&bench, width);
        }
    }
}

const fn shape(width: usize) -> StreamShape {
    StreamShape {
        rows: ROWS,
        streams: STREAMS,
        width,
    }
}

/// `x / rms(x) * weight` of one normalized group.
fn normalized(x: &[f32], weight: &[f32]) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / number(x.len());
    let rms = (mean + EPSILON).sqrt();
    x.iter().zip(weight).map(|(v, w)| v / rms * w).collect()
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn stream_broadcast_and_scale_match_the_scalar_reference() {
    each_case(|bench, width| {
        let x = pattern(ROWS * width, 1);
        let input = bench.upload(&x);
        let copies = bench.zeros(ROWS * STREAMS * width);
        let scaled = bench.zeros(ROWS * width);
        bench.run(|recording, kernels| {
            let ops = &kernels.stream_residual;
            ops.stream_broadcast(recording, copies.buffer(), input.buffer(), shape(width))?;
            ops.scale_const(recording, scaled.buffer(), input.buffer(), SCALE)
        });
        let expected: Vec<f32> = x
            .chunks_exact(width)
            .flat_map(|row| row.repeat(STREAMS))
            .collect();
        bench.check(&copies, &expected, "broadcast");
        let expected: Vec<f32> = x.iter().map(|v| v * SCALE).collect();
        bench.check(&scaled, &expected, "scale");
    });
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn stream_norms_match_the_scalar_reference() {
    each_case(|bench, width| {
        let total = ROWS * STREAMS * width;
        let (x, gate) = (pattern(total, 1), pattern(total, 2));
        let weight = pattern(STREAMS * width, 3);
        let (input, gates) = (bench.upload(&x), bench.upload(&gate));
        let weights = bench.device.upload(weight.clone()).expect("weight");
        let (norm, product) = (bench.zeros(total), bench.zeros(total));
        let head = weights.buffer().slice(0..width).expect("head weight");
        bench.run(|recording, kernels| {
            let ops = &kernels.stream_residual;
            ops.grouped_rms_norm(
                recording,
                norm.buffer(),
                input.buffer(),
                weights.buffer(),
                shape(width),
                EPSILON,
            )?;
            ops.gated_rms_norm_sigmoid(
                recording,
                product.buffer(),
                input.buffer(),
                head,
                gates.buffer(),
                shape(width),
                EPSILON,
            )
        });
        let groups = || x.chunks_exact(width);
        let expected: Vec<f32> = groups()
            .zip(weight.chunks_exact(width).cycle())
            .flat_map(|(group, weight)| normalized(group, weight))
            .collect();
        bench.check(&norm, &expected, "grouped norm");
        let expected: Vec<f32> = groups()
            .flat_map(|group| normalized(group, &weight[..width]))
            .zip(&gate)
            .map(|(value, gate)| value * sigmoid(*gate))
            .collect();
        bench.check(&product, &expected, "gated norm");
    });
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn stream_gates_match_the_scalar_reference() {
    each_case(|bench, width| {
        let total = ROWS * STREAMS * width;
        let (x, gate) = (pattern(total, 1), pattern(total, 2));
        let (block, shared) = (pattern(ROWS * width, 3), pattern(ROWS * width, 4));
        let (inject, scalar) = (pattern(ROWS * STREAMS, 5), pattern(ROWS, 6));
        let [d_x, d_gate, d_block, d_shared, d_inject, d_scalar] =
            [&x, &gate, &block, &shared, &inject, &scalar].map(|values| bench.upload(values));
        let mean = bench.zeros(ROWS * width);
        let [scatter, fused, product] = [(); 3].map(|()| bench.zeros(total));
        bench.run(|recording, kernels| {
            let ops = &kernels.stream_residual;
            ops.stream_gate_mean(
                recording,
                mean.buffer(),
                d_x.buffer(),
                d_gate.buffer(),
                shape(width),
            )?;
            ops.stream_scatter_add(
                recording,
                scatter.buffer(),
                d_x.buffer(),
                d_block.buffer(),
                d_inject.buffer(),
                shape(width),
            )?;
            ops.gated_add_scatter(
                recording,
                fused.buffer(),
                d_x.buffer(),
                d_block.buffer(),
                d_shared.buffer(),
                d_scalar.buffer(),
                d_inject.buffer(),
                shape(width),
            )?;
            ops.sigmoid_mul(recording, product.buffer(), d_x.buffer(), d_gate.buffer())
        });
        let at = |row: usize, stream: usize, d: usize| (row * STREAMS + stream) * width + d;
        let expected: Vec<f32> = (0..ROWS * width)
            .map(|i| {
                (0..STREAMS)
                    .map(|s| at(i / width, s, i % width))
                    .map(|i| x[i] * sigmoid(gate[i]))
                    .sum::<f32>()
                    / number(STREAMS)
            })
            .collect();
        bench.check(&mean, &expected, "gate mean");
        let scattered = |added: &dyn Fn(usize, usize) -> f32| -> Vec<f32> {
            (0..total)
                .map(|i| {
                    let stream = i / width;
                    let row = stream / STREAMS;
                    (2.0 * sigmoid(inject[stream]))
                        .mul_add(added(row, row * width + i % width), x[i])
                })
                .collect()
        };
        bench.check(&scatter, &scattered(&|_, i| block[i]), "scatter add");
        let gated = |row: usize, i: usize| sigmoid(scalar[row]).mul_add(shared[i], block[i]);
        bench.check(&fused, &scattered(&gated), "gated add scatter");
        let expected: Vec<f32> = x.iter().zip(&gate).map(|(x, g)| x * sigmoid(*g)).collect();
        bench.check(&product, &expected, "sigmoid product");
    });
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn scaled_silu_fusions_match_the_scalar_reference() {
    each_case(|bench, width| {
        let split = width - 2;
        let (x, second) = (pattern(ROWS * width, 1), pattern(ROWS * STREAMS, 2));
        let (d_x, d_second) = (bench.upload(&x), bench.upload(&second));
        let (head, tail) = (bench.zeros(ROWS * split), bench.zeros(ROWS * 2));
        let (first, pair) = (bench.zeros(ROWS * width), bench.zeros(ROWS * STREAMS));
        bench.run(|recording, kernels| {
            let ops = &kernels.stream_residual;
            ops.scale_split_silu(
                recording,
                head.buffer(),
                Some(tail.buffer()),
                d_x.buffer(),
                SCALE,
                ROWS,
                width,
                split,
            )?;
            ops.scale_pair_silu(
                recording,
                first.buffer(),
                pair.buffer(),
                d_x.buffer(),
                d_second.buffer(),
                SCALE,
                ROWS,
                width,
                STREAMS,
            )
        });
        let rows = || x.chunks_exact(width);
        let heads: Vec<f32> = rows()
            .flat_map(|r| &r[..split])
            .map(|v| silu(v * SCALE))
            .collect();
        bench.check(&head, &heads, "split head");
        let tails: Vec<f32> = rows()
            .flat_map(|r| &r[split..])
            .map(|v| v * SCALE)
            .collect();
        bench.check(&tail, &tails, "split tail");
        let expected: Vec<f32> = x.iter().map(|v| silu(v * SCALE)).collect();
        bench.check(&first, &expected, "pair head");
        let expected: Vec<f32> = second.iter().map(|v| v * SCALE).collect();
        bench.check(&pair, &expected, "pair tail");
    });
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn ple_operators_match_the_scalar_reference() {
    const PLAN: DilatedConvPlan = DilatedConvPlan {
        channels: 24,
        kernel: 3,
        dilation: 2,
    };
    const HISTORY: usize = 4;
    each_case(|bench, width| {
        let total = ROWS * STREAMS * width;
        let (key, query) = (pattern(total, 1), pattern(total, 2));
        let value = pattern(ROWS * width, 3);
        let [d_key, d_query, d_value] = [&key, &query, &value].map(|v| bench.upload(v));
        let gated = bench.zeros(total);
        let channels = PLAN.channels;
        let x = pattern(ROWS * channels, 4);
        let weight = pattern(channels * PLAN.kernel, 5);
        let d_x = bench.upload(&x);
        let d_weight = bench.device.upload(weight.clone()).expect("weight");
        let state = bench
            .device
            .zeros::<f32>(channels * HISTORY)
            .expect("state");
        // Position, active rows, state offset.
        let prompt = vec![0, i32::try_from(ROWS).expect("rows"), 0, 0];
        let metadata = bench.device.upload(prompt).expect("metadata");
        let convolved = bench.zeros(ROWS * channels);
        let continued = bench.zeros(ROWS * channels);
        bench.run(|recording, kernels| {
            kernels.ple.ple_gate(
                recording,
                gated.buffer(),
                d_key.buffer(),
                d_query.buffer(),
                d_value.buffer(),
                shape(width),
            )?;
            kernels.ple.ple_dilated_conv_prefill(
                recording,
                convolved.buffer(),
                state.buffer(),
                d_x.buffer(),
                d_weight.buffer(),
                metadata.buffer(),
                PLAN,
            )?;
            // The same rows again, now behind the history the first chunk committed.
            kernels.ple.ple_dilated_conv_prefill(
                recording,
                continued.buffer(),
                state.buffer(),
                d_x.buffer(),
                d_weight.buffer(),
                metadata.buffer(),
                PLAN,
            )
        });
        let expected: Vec<f32> = (0..total)
            .map(|i| {
                let group = i / width;
                let span = group * width..(group + 1) * width;
                let dot: f32 = key[span.clone()]
                    .iter()
                    .zip(&query[span])
                    .map(|(k, q)| k * q)
                    .sum();
                let score = dot / number(width).sqrt();
                let sign = if score == 0.0 { 0.0 } else { score.signum() };
                let gate = sigmoid(sign * score.abs().max(PLE_CLAMP).sqrt());
                value[group / STREAMS * width + i % width] * gate
            })
            .collect();
        bench.check(&gated, &expected, "ple gate");
        let twice: Vec<f32> = x.iter().chain(&x).copied().collect();
        let expected: Vec<f32> = (0..twice.len())
            .map(|i| {
                let (row, channel) = (i / channels, i % channels);
                let sum = (0..PLAN.kernel)
                    .filter_map(|tap| {
                        let back = (PLAN.kernel - 1 - tap) * PLAN.dilation;
                        let source = row.checked_sub(back)?;
                        let value = twice[source * channels + channel];
                        Some(value * weight[channel * PLAN.kernel + tap])
                    })
                    .sum();
                silu(sum)
            })
            .collect();
        let (first, second) = expected.split_at(x.len());
        bench.check(&convolved, first, "dilated convolution");
        bench.check(&continued, second, "continued dilated convolution");
    });
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fused_up_gate_matches_the_scalar_reference() {
    const HIDDEN: usize = 40;
    const COLUMNS: [usize; 2] = [64, 256];
    for narrow in [false, true] {
        let (device, _) = Device::open(0).expect("CUDA device");
        let bench = Bench {
            device,
            kernels: kernels(0),
            narrow,
        };
        for (rows, columns) in [1, 3, 8, 13]
            .into_iter()
            .flat_map(|rows| COLUMNS.map(|columns| (rows, columns)))
        {
            let low = pattern(rows * columns, 1);
            let x = pattern(rows * STREAMS * HIDDEN, 2);
            let weight: Vec<f32> = pattern(STREAMS * HIDDEN * columns, 3)
                .iter()
                .map(|v| v / 16.0)
                .collect();
            let (d_low, d_x) = (bench.upload(&low), bench.upload(&x));
            let codes: Vec<bf16> = weight.iter().map(|&v| bf16::from_f32(v)).collect();
            let d_weight = bench.device.upload(codes).expect("weight");
            let out = bench.zeros(rows * HIDDEN);
            bench.run(|recording, kernels| {
                let recorded = kernels.projection.dense_hc_up_gate(
                    recording,
                    rows,
                    out.buffer(),
                    d_low.buffer(),
                    d_weight.bf16_buffer(),
                    d_x.buffer(),
                    STREAMS,
                )?;
                assert!(recorded, "the device has the fused up gate");
                Ok(())
            });
            let gate = |row: usize, output: usize| {
                let low = &low[row * columns..][..columns];
                let weight = &weight[output * columns..][..columns];
                sigmoid(low.iter().zip(weight).map(|(x, w)| x * w).sum())
            };
            let expected: Vec<f32> = (0..rows * HIDDEN)
                .map(|i| {
                    let (row, d) = (i / HIDDEN, i % HIDDEN);
                    (0..STREAMS)
                        .map(|s| s * HIDDEN + d)
                        .map(|at| x[row * STREAMS * HIDDEN + at] * gate(row, at))
                        .sum::<f32>()
                        / number(STREAMS)
                })
                .collect();
            bench.check(&out, &expected, "up gate");
        }
    }
}

/// The fused scatter and norm equal the two operators, also when the residual is updated in place.
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn scatter_norm_matches_the_scalar_reference() {
    // The third width needs both element groups of a thread.
    for width in [64, 100, 256] {
        for narrow in [false, true] {
            for gated in [false, true] {
                for injected in [false, true] {
                    check_scatter_norm(width, narrow, gated, injected);
                }
            }
        }
    }
}

fn check_scatter_norm(width: usize, narrow: bool, gated: bool, injected: bool) {
    let (device, _) = Device::open(0).expect("CUDA device");
    let bench = Bench {
        device,
        kernels: kernels(0),
        narrow,
    };
    let total = ROWS * STREAMS * width;
    let (x, weight) = (pattern(total, 1), pattern(STREAMS * width, 2));
    // The injected form also covers a stored weight that is an offset from one.
    let offset = if injected { 1.0 } else { 0.0 };
    let scale: Vec<f32> = weight.iter().map(|value| value + offset).collect();
    let (block, shared) = (pattern(ROWS * width, 3), pattern(ROWS * width, 4));
    let (inject, scalar) = (pattern(ROWS * STREAMS, 5), pattern(ROWS, 6));
    let [residual, d_block, d_shared, d_inject, d_scalar] =
        [&x, &block, &shared, &inject, &scalar].map(|values| bench.upload(values));
    let gamma = bench.device.upload(weight).expect("upload");
    let normalized_out = bench.zeros(total);
    bench.run(|recording, kernels| {
        let covered = kernels.stream_residual.scatter_norm(
            recording,
            ScatterNormBuffers {
                updated: residual.buffer(),
                normalized: normalized_out.buffer(),
                residual: residual.buffer(),
                block: d_block.buffer(),
                shared: gated.then(|| (d_shared.buffer(), d_scalar.buffer())),
                inject: injected.then(|| d_inject.buffer()),
                weight: (gamma.buffer(), offset),
            },
            shape(width),
            EPSILON,
        )?;
        assert!(covered, "width {width} has no fused kernel");
        Ok(())
    });
    let kept = |value: f32| {
        if narrow {
            bf16::from_f32(value).to_f32()
        } else {
            value
        }
    };
    let updated: Vec<f32> = (0..total)
        .map(|i| {
            let stream = i / width;
            let row = stream / STREAMS;
            let at = row * width + i % width;
            let extra = if gated {
                sigmoid(scalar[row]) * shared[at]
            } else {
                0.0
            };
            let weight = if injected {
                2.0 * sigmoid(inject[stream])
            } else {
                1.0
            };
            kept(weight.mul_add(block[at] + extra, x[i]))
        })
        .collect();
    bench.check(&residual, &updated, "updated residual");
    let expected: Vec<f32> = updated
        .chunks_exact(width)
        .enumerate()
        .flat_map(|(group, values)| {
            let at = group % STREAMS * width;
            normalized(values, &scale[at..at + width])
        })
        .collect();
    bench.check(&normalized_out, &expected, "normalized residual");
}
