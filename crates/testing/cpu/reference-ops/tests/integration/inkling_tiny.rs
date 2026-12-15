//! The reduced Inkling 2 model (`examples/inkling2-tiny`) through its provider's graph, every node
//! on the scalar references, against the Transformers goldens of every prefix.
use infer_core::ModelId;
use infer_ir::{StateKind, TensorOp, TensorStorage};
use infer_model_providers::default_registry;
use infer_models::{QuantizedPackage, convert_float_bytes};
use infer_reference_ops::reference_operation;
use infer_state::physical::{PagedRows, PhysicalTensor};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::error::Error;
use std::fs::read;
use std::path::{Path, PathBuf};

type TestResult = Result<(), Box<dyn Error>>;

/// Error against the golden row's largest magnitude: BF16 weights, F32 Torch against F64 here.
const RELATIVE_TOLERANCE: f32 = 1e-3;
/// Rows of one reference KV page.
const PAGE_ROWS: usize = 4;
/// Bytes one weight read may stage.
const READ_BUDGET: u64 = 1 << 24;

#[derive(Deserialize)]
struct Golden {
    prefixes: Vec<Prefix>,
}

#[derive(Deserialize)]
struct Prefix {
    tokens: Vec<u32>,
    logits: Vec<f32>,
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../examples/inkling2-tiny")
}

#[test]
fn the_reduced_model_matches_transformers_on_every_prefix() -> TestResult {
    let golden: Golden = serde_json::from_slice(&read(root().join("golden.json"))?)?;
    let mut package = QuantizedPackage::open_with(default_registry()?, root(), ModelId::ONE)?;
    let mut weights = BTreeMap::new();
    for (slot, source) in package.weights.clone() {
        let bytes = package.read(source.data(), READ_BUDGET)?;
        let floats = convert_float_bytes(&bytes, source.data().dtype)?;
        let values: Vec<f32> = floats
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        weights.insert(slot, values);
    }
    let graph = package.graph.clone();
    let hidden = package.imported.model.hidden_size;
    let capacity = golden
        .prefixes
        .iter()
        .map(|p| p.tokens.len())
        .max()
        .unwrap_or(1);
    for prefix in &golden.prefixes {
        let mut values = BTreeMap::new();
        let mut states = BTreeMap::new();
        for spec in &graph.tensors {
            match &spec.storage {
                TensorStorage::Weight { slot } => {
                    values.insert(spec.id, weights[slot].clone());
                }
                TensorStorage::State {
                    kind: StateKind::AttentionKv,
                    ..
                } => {
                    let state = PhysicalTensor::Kv {
                        keys: PagedRows::new(spec.shape[1], PAGE_ROWS, capacity)?,
                        values: PagedRows::new(spec.shape[1], PAGE_ROWS, capacity)?,
                    };
                    states.insert(spec.id, state);
                }
                TensorStorage::State {
                    kind: StateKind::Conv,
                    ..
                } => {
                    let state = PhysicalTensor::Conv {
                        channels: spec.shape[0],
                        kernel: spec.shape[1],
                        history: vec![0.0; spec.shape[0] * (spec.shape[1] - 1)],
                    };
                    states.insert(spec.id, state);
                }
                TensorStorage::State { .. } => return Err("unexpected state kind".into()),
                TensorStorage::Activation => {}
            }
        }
        for (position, token) in prefix.tokens.iter().enumerate() {
            for node in &graph.nodes {
                let mut inputs: Vec<&[f32]> =
                    node.inputs.iter().map(|id| values[id].as_slice()).collect();
                if node.op == TensorOp::Embedding {
                    let start = usize::try_from(*token)? * hidden;
                    inputs = vec![&inputs[0][start..start + hidden]];
                }
                let state = node.states.first().and_then(|id| states.get_mut(id));
                let outputs = reference_operation(&node.op, &inputs, state, *token, position)?;
                for (id, output) in node.outputs.iter().zip(outputs) {
                    values.insert(*id, output);
                }
            }
        }
        let logits = &values[&graph.logits.ok_or("graph logits")?];
        let scale = prefix
            .logits
            .iter()
            .fold(0.0f32, |peak, v| peak.max(v.abs()));
        for (index, (actual, expected)) in logits.iter().zip(&prefix.logits).enumerate() {
            assert!(
                (actual - expected).abs() <= scale * RELATIVE_TOLERANCE,
                "prefix {} logit {index}: {actual} vs {expected}",
                prefix.tokens.len()
            );
        }
        assert_eq!(logits.len(), prefix.logits.len());
    }
    Ok(())
}
