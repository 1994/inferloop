//! The Inkling 2 operators' scalar references against the Transformers modules.
//!
//! `examples/inkling-operators/golden.json` comes from
//! `tools/fixtures/export-inkling-operators.py`, which runs the model's own modules on random
//! parameters; each case here feeds the same values through one IR operator, token by token.
use infer_ir::{LogScale, RelativeBias, RouteScoring, TensorOp};
use infer_reference_ops::reference_operation;
use infer_state::physical::{PagedRows, PhysicalTensor};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::error::Error;
use std::fs::read;
use std::path::Path;

type TestResult = Result<(), Box<dyn Error>>;

/// Float32 modules against an F64-accumulating reference: relative to the value, floored at one.
const TOLERANCE: f32 = 1e-4;
/// Rows a test KV page holds.
const PAGE_ROWS: usize = 4;

#[derive(Deserialize)]
struct Golden {
    short_conv: StaticConv,
    dynamic_conv: DynamicConv,
    depth_mix: DepthMix,
    head_clip: HeadClips,
    unit_norm: UnitNorm,
    softcap: Vec<Softcap>,
    attention: Vec<Attention>,
    route: Route,
}

#[derive(Deserialize)]
struct StaticConv {
    channels: usize,
    kernel: usize,
    weight: Vec<f32>,
    inputs: Vec<Vec<f32>>,
    outputs: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct DynamicConv {
    channels: usize,
    heads: usize,
    kernel: usize,
    #[serde(rename = "static")]
    fixed: Vec<f32>,
    dynamic: Vec<Vec<f32>>,
    inputs: Vec<Vec<f32>>,
    outputs: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct DepthMix {
    queries: usize,
    hidden: usize,
    epsilon: f32,
    weight: Vec<f32>,
    sources: Vec<Vec<Vec<f32>>>,
    outputs: Vec<Vec<Vec<f32>>>,
}

#[derive(Deserialize)]
struct HeadClips {
    positions: Vec<usize>,
    inputs: Vec<Vec<f32>>,
    cases: Vec<HeadClip>,
}

#[derive(Deserialize)]
struct HeadClip {
    heads: usize,
    head_dim: usize,
    threshold: f32,
    scale: Option<Vec<f32>>,
    log_scale: Option<LogScale>,
    outputs: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct UnitNorm {
    head_dim: usize,
    epsilon: f32,
    inputs: Vec<Vec<f32>>,
    outputs: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct Softcap {
    cap: f32,
    input: Vec<f32>,
    output: Vec<f32>,
}

#[derive(Deserialize)]
struct Attention {
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: Option<usize>,
    rank: usize,
    extent: usize,
    bank: Vec<f32>,
    query: Vec<Vec<f32>>,
    key: Vec<Vec<f32>>,
    value: Vec<Vec<f32>>,
    relative: Vec<Vec<f32>>,
    sinks: Vec<Vec<f32>>,
    outputs: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct Route {
    experts: usize,
    active: usize,
    scale: f32,
    bias: Vec<f32>,
    logits: Vec<Vec<f32>>,
    ids: Vec<Vec<usize>>,
    weights: Vec<Vec<f32>>,
}

fn golden() -> Result<Golden, Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../examples/inkling-operators/golden.json");
    Ok(serde_json::from_slice(&read(path)?)?)
}

fn assert_close(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= TOLERANCE * e.abs().max(1.0),
            "{what}[{index}]: {a} vs {e}"
        );
    }
}

fn history(channels: usize, kernel: usize) -> PhysicalTensor {
    PhysicalTensor::Conv {
        channels,
        kernel,
        history: vec![0.0; channels * (kernel - 1)],
    }
}

#[test]
fn static_short_convolution_matches_transformers() -> TestResult {
    let case = golden()?.short_conv;
    let op = TensorOp::ShortConv {
        channels: case.channels,
        kernel: case.kernel,
        dynamic_heads: None,
    };
    let mut state = history(case.channels, case.kernel);
    for (token, (x, expected)) in case.inputs.iter().zip(&case.outputs).enumerate() {
        let out = reference_operation(&op, &[x, &case.weight], Some(&mut state), 0, token)?;
        assert_close(&out[0], expected, &format!("token {token}"));
    }
    Ok(())
}

#[test]
fn dynamic_short_convolution_matches_transformers() -> TestResult {
    let case = golden()?.dynamic_conv;
    let op = TensorOp::ShortConv {
        channels: case.channels,
        kernel: case.kernel,
        dynamic_heads: Some(case.heads),
    };
    let mut state = history(case.channels, case.kernel);
    for (token, ((x, taps), expected)) in case
        .inputs
        .iter()
        .zip(&case.dynamic)
        .zip(&case.outputs)
        .enumerate()
    {
        let out = reference_operation(&op, &[x, &case.fixed, taps], Some(&mut state), 0, token)?;
        assert_close(&out[0], expected, &format!("token {token}"));
    }
    Ok(())
}

#[test]
fn depth_mix_matches_block_attention_residual() -> TestResult {
    let case = golden()?.depth_mix;
    let op = TensorOp::DepthMix {
        queries: case.queries,
        hidden: case.hidden,
        epsilon: case.epsilon,
    };
    for token in 0..case.outputs[0].len() {
        let mut inputs: Vec<&[f32]> = vec![&case.weight];
        inputs.extend(case.sources.iter().map(|source| source[token].as_slice()));
        let out = reference_operation(&op, &inputs, None, 0, token)?;
        assert_eq!(out.len(), case.queries);
        for (query, mix) in out.iter().enumerate() {
            assert_close(
                mix,
                &case.outputs[query][token],
                &format!("token {token} query {query}"),
            );
        }
    }
    Ok(())
}

#[test]
fn head_clip_matches_scaled_and_log_scaled_clips() -> TestResult {
    let clips = golden()?.head_clip;
    for (index, case) in clips.cases.iter().enumerate() {
        let op = TensorOp::HeadClip {
            heads: case.heads,
            head_dim: case.head_dim,
            threshold: case.threshold,
            scaled: case.scale.is_some(),
            log_scale: case.log_scale,
        };
        for ((x, expected), position) in
            clips.inputs.iter().zip(&case.outputs).zip(&clips.positions)
        {
            let mut inputs: Vec<&[f32]> = vec![x];
            inputs.extend(case.scale.as_deref());
            let out = reference_operation(&op, &inputs, None, 0, *position)?;
            assert_close(
                &out[0],
                expected,
                &format!("case {index} position {position}"),
            );
        }
    }
    Ok(())
}

#[test]
fn unit_norm_matches_unweighted_rms_norm() -> TestResult {
    let case = golden()?.unit_norm;
    let op = TensorOp::UnitNorm {
        head_dim: case.head_dim,
        epsilon: case.epsilon,
    };
    for (token, (x, expected)) in case.inputs.iter().zip(&case.outputs).enumerate() {
        let out = reference_operation(&op, &[x], None, 0, token)?;
        assert_close(&out[0], expected, &format!("token {token}"));
    }
    Ok(())
}

#[test]
fn softcap_matches_transformers() -> TestResult {
    for case in golden()?.softcap {
        let out = reference_operation(
            &TensorOp::Softcap { cap: case.cap },
            &[&case.input],
            None,
            0,
            0,
        )?;
        assert_close(&out[0], &case.output, &format!("cap {}", case.cap));
    }
    Ok(())
}

#[test]
fn biased_attention_with_sinks_matches_eager_attention() -> TestResult {
    for case in golden()?.attention {
        let op = TensorOp::Attention {
            query_heads: case.query_heads,
            kv_heads: case.kv_heads,
            head_dim: case.head_dim,
            window: case.window,
            bias: Some(RelativeBias {
                rank: case.rank,
                extent: case.extent,
            }),
            sinks: true,
            bidirectional: false,
            scale: None,
            sparse: None,
        };
        let tokens = case.query.len();
        let width = case.kv_heads * case.head_dim;
        let mut state = PhysicalTensor::Kv {
            keys: PagedRows::new(width, PAGE_ROWS, tokens)?,
            values: PagedRows::new(width, PAGE_ROWS, tokens)?,
        };
        for token in 0..tokens {
            let inputs: [&[f32]; 6] = [
                &case.query[token],
                &case.key[token],
                &case.value[token],
                &case.relative[token],
                &case.bank,
                &case.sinks[token],
            ];
            let out = reference_operation(&op, &inputs, Some(&mut state), 0, token)?;
            assert_close(
                &out[0],
                &case.outputs[token],
                &format!("window {:?} token {token}", case.window),
            );
        }
    }
    Ok(())
}

#[test]
fn sigmoid_routing_matches_the_top_k_router() -> TestResult {
    let case = golden()?.route;
    let op = TensorOp::MoeRoute {
        experts: case.experts,
        active: case.active,
        normalize: true,
        scoring: RouteScoring::Sigmoid { scale: case.scale },
    };
    for (token, logits) in case.logits.iter().enumerate() {
        let out = reference_operation(&op, &[logits, &case.bias], None, 0, token)?;
        let (ids, weights) = out[0].split_at(case.active);
        // The router does not sort its choices; compare the chosen experts and their weights.
        let actual: BTreeMap<u32, f32> = ids
            .iter()
            .zip(weights)
            .map(|(id, weight)| (id.to_bits(), *weight))
            .collect();
        let mut expected = BTreeMap::new();
        for (id, weight) in case.ids[token].iter().zip(&case.weights[token]) {
            expected.insert(f32::from(u16::try_from(*id)?).to_bits(), *weight);
        }
        assert_eq!(
            actual.keys().collect::<Vec<_>>(),
            expected.keys().collect::<Vec<_>>(),
            "token {token} experts"
        );
        let (a, e): (Vec<f32>, Vec<f32>) = actual.values().zip(expected.values()).unzip();
        assert_close(&a, &e, &format!("token {token} weights"));
    }
    Ok(())
}
