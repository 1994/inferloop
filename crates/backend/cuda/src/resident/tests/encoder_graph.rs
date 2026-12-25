//! One pre-norm Whisper-style encoder layer through the CUDA encoder graph program against an
//! independent `f64` scalar reference, over two packed sequences of different lengths.
#![expect(
    clippy::cast_precision_loss,
    reason = "test patterns, widths and positions are small integers"
)]
use super::super::encoder::graph::{EncoderGraph, VisionRopeBuffers, padded_head_dim};
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::bf16;
use infer_core::{OpId, Result, TensorId};
use infer_ir::{DType, DataflowGraph, TensorNode, TensorOp, TensorSpec, TensorStorage};
use std::collections::BTreeMap;

const HIDDEN: usize = 128;
const HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const FFN: usize = 256;
const EPSILON: f32 = 1e-5;
/// Two sequences; the second spans two 64-row attention tiles.
const SEQUENCES: [usize; 2] = [3, 70];

/// Deterministic values already rounded to BF16, so host and device read identical weights.
fn pattern(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = (i.wrapping_mul(37).wrapping_add(seed * 17) % 101) as f32 - 50.0;
            bf16::from_f32(x * scale).to_f32()
        })
        .collect()
}

struct Spec {
    graph: DataflowGraph,
    weights: BTreeMap<String, Vec<f32>>,
}

/// Builder of a small graph: tensors are numbered in creation order.
#[derive(Default)]
struct Graph {
    tensors: Vec<TensorSpec>,
    nodes: Vec<TensorNode>,
    weights: BTreeMap<String, Vec<f32>>,
}

impl Graph {
    fn tensor(&mut self, shape: Vec<usize>, storage: TensorStorage) -> Result<TensorId> {
        let id = TensorId::new(u64::try_from(self.tensors.len() + 1).unwrap_or(u64::MAX))?;
        self.tensors.push(TensorSpec {
            id,
            shape,
            dtype: DType::F32,
            storage,
        });
        Ok(id)
    }
    fn weight(&mut self, slot: &str, shape: Vec<usize>, scale: f32) -> Result<TensorId> {
        let len = shape.iter().product();
        let seed = self.weights.len() + 1;
        self.weights
            .insert(slot.to_owned(), pattern(len, seed, scale));
        self.tensor(
            shape,
            TensorStorage::Weight {
                slot: slot.to_owned(),
            },
        )
    }
    fn node(&mut self, op: TensorOp, inputs: Vec<TensorId>, width: usize) -> Result<TensorId> {
        let output = self.tensor(vec![width], TensorStorage::Activation)?;
        let id = OpId::new(u64::try_from(self.nodes.len() + 1).unwrap_or(u64::MAX))?;
        self.nodes.push(TensorNode {
            id,
            layer: Some(0),
            op,
            inputs,
            outputs: vec![output],
            states: vec![],
        });
        Ok(output)
    }
    fn linear(&mut self, name: &str, x: TensorId, from: usize, to: usize) -> Result<TensorId> {
        let w = self.weight(&format!("{name}.weight"), vec![to, from], 0.002)?;
        let b = self.weight(&format!("{name}.bias"), vec![to], 0.004)?;
        let y = self.node(TensorOp::Linear, vec![x, w], to)?;
        self.node(TensorOp::Bias, vec![y, b], to)
    }
    fn norm(&mut self, name: &str, x: TensorId) -> Result<TensorId> {
        let w = self.weight(&format!("{name}.weight"), vec![HIDDEN], 0.02)?;
        let b = self.weight(&format!("{name}.bias"), vec![HIDDEN], 0.01)?;
        self.node(
            TensorOp::LayerNorm { epsilon: EPSILON },
            vec![x, w, b],
            HIDDEN,
        )
    }
}

fn layer() -> Result<Spec> {
    let mut builder = Graph::default();
    let rows = builder.tensor(vec![HIDDEN], TensorStorage::Activation)?;
    let n1 = builder.norm("ln1", rows)?;
    let query = builder.linear("query", n1, HIDDEN, HIDDEN)?;
    let key = builder.linear("key", n1, HIDDEN, HIDDEN)?;
    let value = builder.linear("value", n1, HIDDEN, HIDDEN)?;
    let attention = TensorOp::Attention {
        query_heads: HEADS,
        kv_heads: HEADS,
        head_dim: HEAD_DIM,
        window: None,
        bias: None,
        sinks: false,
        bidirectional: true,
        scale: None,
        sparse: None,
    };
    let attended = builder.node(attention, vec![query, key, value], HIDDEN)?;
    let projected = builder.linear("projected", attended, HIDDEN, HIDDEN)?;
    let residual = builder.node(TensorOp::Add, vec![rows, projected], HIDDEN)?;
    let n2 = builder.norm("ln2", residual)?;
    let f1 = builder.linear("fc1", n2, HIDDEN, FFN)?;
    let act = builder.node(TensorOp::GeluErf, vec![f1], FFN)?;
    let f2 = builder.linear("fc2", act, FFN, HIDDEN)?;
    let out = builder.node(TensorOp::Add, vec![residual, f2], HIDDEN)?;
    Ok(Spec {
        graph: DataflowGraph {
            tensors: builder.tensors,
            nodes: builder.nodes,
            hidden: Some(out),
            input: Some(rows),
            ..DataflowGraph::default()
        },
        weights: builder.weights,
    })
}

/// Independent scalar reference of the same layer.
struct Reference<'a>(&'a BTreeMap<String, Vec<f32>>);

impl Reference<'_> {
    fn w(&self, slot: &str) -> Vec<f64> {
        self.0[slot].iter().map(|v| f64::from(*v)).collect()
    }
    fn linear(&self, name: &str, x: &[Vec<f64>], to: usize) -> Vec<Vec<f64>> {
        let (w, b) = (
            self.w(&format!("{name}.weight")),
            self.w(&format!("{name}.bias")),
        );
        let from = x[0].len();
        x.iter()
            .map(|row| {
                (0..to)
                    .map(|o| b[o] + (0..from).map(|i| w[o * from + i] * row[i]).sum::<f64>())
                    .collect()
            })
            .collect()
    }
    fn norm(&self, name: &str, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let (w, b) = (
            self.w(&format!("{name}.weight")),
            self.w(&format!("{name}.bias")),
        );
        x.iter()
            .map(|row| {
                let n = row.len() as f64;
                let mean = row.iter().sum::<f64>() / n;
                let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
                let inv = 1.0 / (var + f64::from(EPSILON)).sqrt();
                row.iter()
                    .enumerate()
                    .map(|(c, v)| ((v - mean) * inv).mul_add(w[c], b[c]))
                    .collect()
            })
            .collect()
    }
    fn attention(q: &[Vec<f64>], k: &[Vec<f64>], v: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        let mut out = vec![vec![0.0; HIDDEN]; q.len()];
        let mut start = 0;
        for length in SEQUENCES {
            for i in start..start + length {
                for h in 0..HEADS {
                    let span = h * HEAD_DIM..(h + 1) * HEAD_DIM;
                    let scores: Vec<f64> = (start..start + length)
                        .map(|j| span.clone().map(|d| q[i][d] * k[j][d]).sum::<f64>() * scale)
                        .collect();
                    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                    let total: f64 = weights.iter().sum();
                    for d in span.clone() {
                        out[i][d] = (start..start + length)
                            .zip(&weights)
                            .map(|(j, w)| w * v[j][d])
                            .sum::<f64>()
                            / total;
                    }
                }
            }
            start += length;
        }
        out
    }
    fn layer(&self, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let add = |a: &[Vec<f64>], b: &[Vec<f64>]| -> Vec<Vec<f64>> {
            a.iter()
                .zip(b)
                .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a + b).collect())
                .collect()
        };
        let n1 = self.norm("ln1", x);
        let attended = Self::attention(
            &self.linear("query", &n1, HIDDEN),
            &self.linear("key", &n1, HIDDEN),
            &self.linear("value", &n1, HIDDEN),
        );
        let r = add(x, &self.linear("projected", &attended, HIDDEN));
        let mut f = self.linear("fc1", &self.norm("ln2", &r), FFN);
        for value in f.iter_mut().flatten() {
            *value = 0.5 * *value * (1.0 + infer_reference_ops::erf(*value / 2f64.sqrt()));
        }
        add(&r, &self.linear("fc2", &f, HIDDEN))
    }
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn an_encoder_layer_matches_the_scalar_reference_across_packed_sequences() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let spec = layer()?;
    let program = EncoderGraph::new(&device, &spec.graph, |_, slot| {
        Ok(spec.weights[slot].clone())
    })?;
    let rows: usize = SEQUENCES.iter().sum();
    let input = pattern(rows * HIDDEN, 99, 0.02);
    let mut workspace = EncoderGraph::workspace();
    let staged = program.input_rows(&device, &mut workspace, rows)?;
    let runtime = device.runtime();
    let host = runtime
        .upload(input.iter().map(|v| bf16::from_f32(*v)).collect())
        .map_err(device_error)?;
    runtime
        .enqueue(|transfers| transfers.copy(staged, host.operand()))
        .map_err(device_error)?;
    let output = program.run(&device, &mut workspace, &SEQUENCES)?;
    runtime.synchronize().map_err(device_error)?;
    let got: Vec<f32> = runtime
        .read_buffer(output)
        .map_err(device_error)?
        .iter()
        .map(|v: &bf16| v.to_f32())
        .collect();
    let x: Vec<Vec<f64>> = input
        .chunks(HIDDEN)
        .map(|row| row.iter().map(|v| f64::from(*v)).collect())
        .collect();
    let expected: Vec<f64> = Reference(&spec.weights)
        .layer(&x)
        .into_iter()
        .flatten()
        .collect();
    let worst = got
        .iter()
        .zip(&expected)
        .map(|(g, e)| (f64::from(*g) - e).abs())
        .fold(0.0f64, f64::max);
    let scale = expected.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    assert!(
        worst <= 2e-2 * scale.max(1.0),
        "worst {worst} of scale {scale}"
    );
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn unsupported_operators_are_rejected_when_the_graph_binds() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let mut spec = layer()?;
    spec.graph.nodes[0].op = TensorOp::Norm {
        epsilon: EPSILON,
        offset: 0.0,
        head_dim: 0,
    };
    assert!(
        EncoderGraph::new(&device, &spec.graph, |_, slot| Ok(
            spec.weights[slot].clone()
        ))
        .is_err()
    );
    Ok(())
}

#[test]
fn padded_head_dim_maps_even_sub128_and_preserves_native_widths() {
    assert_eq!(padded_head_dim(64), Some(64));
    assert_eq!(padded_head_dim(128), Some(128));
    assert_eq!(padded_head_dim(256), Some(256));
    assert_eq!(padded_head_dim(512), Some(512));
    assert_eq!(padded_head_dim(72), Some(128));
    assert_eq!(padded_head_dim(73), None);
    assert_eq!(padded_head_dim(0), None);
    assert_eq!(padded_head_dim(160), None);
}

fn build_vision_ops_spec(heads: usize, hd: usize) -> Result<Spec> {
    let width = heads * hd;
    let mut builder = Graph::default();
    let input = builder.tensor(vec![width], TensorStorage::Activation)?;
    let qkv = builder.linear("qkv", input, width, width * 3)?;
    let split = TensorNode {
        id: OpId::new(u64::try_from(builder.nodes.len() + 1).unwrap_or(u64::MAX))?,
        layer: Some(0),
        op: TensorOp::Split {
            widths: vec![width, width, width],
            heads: 1,
        },
        inputs: vec![qkv],
        outputs: vec![
            builder.tensor(vec![width], TensorStorage::Activation)?,
            builder.tensor(vec![width], TensorStorage::Activation)?,
            builder.tensor(vec![width], TensorStorage::Activation)?,
        ],
        states: vec![],
    };
    let (q, k, v) = (split.outputs[0], split.outputs[1], split.outputs[2]);
    builder.nodes.push(split);
    let attn = builder.node(
        TensorOp::Attention {
            query_heads: heads,
            kv_heads: heads,
            head_dim: hd,
            window: None,
            bias: None,
            sinks: false,
            bidirectional: true,
            scale: None,
            sparse: None,
        },
        vec![q, k, v],
        width,
    )?;
    let gelu = builder.node(TensorOp::GeluTanh, vec![attn], width)?;
    let out = builder.node(TensorOp::Silu, vec![gelu], width)?;
    Ok(Spec {
        graph: DataflowGraph {
            tensors: builder.tensors,
            nodes: builder.nodes,
            hidden: Some(out),
            input: Some(input),
            ..DataflowGraph::default()
        },
        weights: builder.weights,
    })
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn vision_ops_split_rope_and_padded_head_dim_match_scalar_reference() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let (rows, heads, hd) = (8usize, 2usize, 72usize);
    let width = heads * hd;
    let spec = build_vision_ops_spec(heads, hd)?;
    let program = EncoderGraph::new(&device, &spec.graph, |_, slot| {
        Ok(spec.weights[slot].clone())
    })?;
    // Workspace must reserve the 4 padded scratch buffers (heads * 128 per row each).
    let ws_bytes = program.workspace_bytes(rows)?;
    let min_pad_bytes = (rows * heads * 128 * 4 * size_of::<bf16>()) as u64;
    assert!(
        ws_bytes > min_pad_bytes,
        "workspace_bytes {ws_bytes} missing padded attention scratch ({min_pad_bytes})"
    );
    let rt = device.runtime();
    let half = hd / 2;
    let (cos_host, sin_host): (Vec<f32>, Vec<f32>) = (0..rows * half)
        .map(|i| {
            let angle = (i % 13) as f32 * 0.17;
            (angle.cos(), angle.sin())
        })
        .unzip();
    let cos = rt.upload(cos_host.clone()).map_err(device_error)?;
    let sin = rt.upload(sin_host.clone()).map_err(device_error)?;
    let input_host = pattern(rows * width, 7, 0.05);
    let input_dev = rt
        .upload(input_host.iter().copied().map(bf16::from_f32).collect())
        .map_err(device_error)?;
    let mut ws = EncoderGraph::workspace();
    let staged = program.input_rows(&device, &mut ws, rows)?;
    rt.enqueue(|t| t.copy(staged, input_dev.operand()))
        .map_err(device_error)?;
    let rope = VisionRopeBuffers {
        cos: cos.operand(),
        sin: sin.operand(),
        heads,
        head_dim: hd,
    };
    let (out_buf, _) = program.run_with_taps(&device, &mut ws, &[rows], Some(rope), &[])?;
    rt.synchronize().map_err(device_error)?;
    let got: Vec<f32> = rt
        .read_buffer(out_buf)
        .map_err(device_error)?
        .iter()
        .map(|val: &bf16| val.to_f32())
        .collect();
    let expected = vision_ops_reference(
        &spec.weights,
        &input_host,
        &cos_host,
        &sin_host,
        (rows, heads, hd),
    );
    assert_eq!(got.len(), expected.len());
    let worst = got
        .iter()
        .zip(&expected)
        .map(|(g, e)| (f64::from(*g) - e).abs())
        .fold(0.0f64, f64::max);
    let scale = expected.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    assert!(
        worst <= 2e-2 * scale.max(1.0),
        "worst {worst} of scale {scale}"
    );
    Ok(())
}

fn vision_ops_reference(
    weights: &BTreeMap<String, Vec<f32>>,
    input: &[f32],
    cos: &[f32],
    sin: &[f32],
    (rows, heads, hd): (usize, usize, usize),
) -> Vec<f64> {
    let width = heads * hd;
    let half = hd / 2;
    let input_rows: Vec<Vec<f64>> = input
        .chunks(width)
        .map(|row| row.iter().map(|val| f64::from(*val)).collect())
        .collect();
    let qkv = Reference(weights).linear("qkv", &input_rows, width * 3);
    let mut query = vec![vec![0.0f64; width]; rows];
    let mut key = vec![vec![0.0f64; width]; rows];
    let mut value = vec![vec![0.0f64; width]; rows];
    for row in 0..rows {
        for head in 0..heads {
            let dst = head * hd;
            for lane in 0..half {
                let cs = f64::from(cos[row * half + lane]);
                let sn = f64::from(sin[row * half + lane]);
                let (q0, q1) = (qkv[row][dst + lane], qkv[row][dst + lane + half]);
                let (k0, k1) = (
                    qkv[row][width + dst + lane],
                    qkv[row][width + dst + lane + half],
                );
                query[row][dst + lane] = q0.mul_add(cs, -(q1 * sn));
                query[row][dst + lane + half] = q1.mul_add(cs, q0 * sn);
                key[row][dst + lane] = k0.mul_add(cs, -(k1 * sn));
                key[row][dst + lane + half] = k1.mul_add(cs, k0 * sn);
                value[row][dst + lane] = qkv[row][2 * width + dst + lane];
                value[row][dst + lane + half] = qkv[row][2 * width + dst + lane + half];
            }
        }
    }
    let scale = (hd as f64).sqrt().recip();
    let mut out = Vec::with_capacity(rows * width);
    for query_row in &query {
        for head in 0..heads {
            let span = head * hd..(head + 1) * hd;
            let scores: Vec<f64> = key
                .iter()
                .map(|key_row| {
                    span.clone()
                        .map(|dim| query_row[dim] * key_row[dim])
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let ws: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
            let denom: f64 = ws.iter().sum();
            for dim in span {
                let attended = value
                    .iter()
                    .zip(&ws)
                    .map(|(val_row, weight)| weight * val_row[dim])
                    .sum::<f64>()
                    / denom;
                let inner = 0.797_884_560_802_865_4_f64
                    * (0.044_715_f64 * attended * attended).mul_add(attended, attended);
                let gelu_val = 0.5 * attended * (1.0 + inner.tanh());
                out.push(gelu_val / (1.0 + (-gelu_val).exp()));
            }
        }
    }
    out
}
