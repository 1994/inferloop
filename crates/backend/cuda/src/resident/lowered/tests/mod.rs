//! Pure host unit tests for [`LoweredGraph`](super::LoweredGraph) across every capture mode,
//! fused run, catalog cell resolution, and converted shape-eligibility check.
mod cells;
mod fused;
mod modes;
mod shapes;

use super::facts::{
    ExpertAuditStorage, ExpertBankFact, ExpertBankKind, KernelSupport, ModelFacts, PreparedFacts,
    ProjectionFact,
};
use crate::AttentionProfile;
use crate::resident::weights::ActivationQuantization;
use crate::resident::weights::activation::ActivationDtype;
use crate::resident::weights::format::Format;
use infer_core::{OpId, Result, TensorId};
use infer_ir::{
    BufferLifetime, DType, DataflowGraph, KvCacheEncoding, StateKind, TensorNode, TensorOp,
    TensorSpec, TensorStorage,
};
use std::collections::{BTreeMap, BTreeSet};

/// Standard hidden dimension used across synthetic unit-test graphs (multiple of 128).
const HIDDEN: usize = 256;
/// Standard intermediate MLP width (multiple of 128).
const INTERMEDIATE: usize = 512;
/// Standard dense attention query head count.
const Q_HEADS: usize = 8;
/// Standard dense attention KV head count.
const KV_HEADS: usize = 2;
/// Standard dense attention head dimension.
const HEAD_DIM: usize = 64;
/// Standard `RMSNorm` epsilon.
const NORM_EPSILON: f32 = 1e-6;
/// Standard NVFP4 activation scale factor.
const FP4_SCALE: f32 = 1.5;

/// Minimal builder for valid synthetic [`DataflowGraph`] fixtures with automatic lifetimes.
struct GraphFixture {
    next_tensor: u64,
    next_op: u64,
    graph: DataflowGraph,
}

impl GraphFixture {
    fn new() -> Self {
        Self {
            next_tensor: 1,
            next_op: 1,
            graph: DataflowGraph::default(),
        }
    }

    fn tensor(&mut self, shape: &[usize], storage: TensorStorage) -> Result<TensorId> {
        let id = TensorId::new(self.next_tensor)?;
        self.next_tensor += 1;
        self.graph.tensors.push(TensorSpec {
            id,
            shape: shape.to_vec(),
            dtype: DType::F32,
            storage,
        });
        Ok(id)
    }

    fn activation(&mut self, width: usize) -> Result<TensorId> {
        self.tensor(&[width], TensorStorage::Activation)
    }

    /// Declare a single graph input activation (zero extra nodes).
    fn input_activation(&mut self, width: usize) -> Result<TensorId> {
        let id = self.activation(width)?;
        self.graph.input = Some(id);
        Ok(id)
    }

    /// Declare `N` seed activations via one `graph.input` and one leading `TensorOp::Split` node
    /// (node index `0`) so `DataflowGraph::validate` sees every input defined before use.
    fn seed_split<const N: usize>(&mut self, widths: [usize; N]) -> Result<[TensorId; N]> {
        let total: usize = widths.iter().sum();
        let root = self.input_activation(total)?;
        let mut outs = Vec::with_capacity(N);
        for width in widths {
            outs.push(self.activation(width)?);
        }
        self.node(
            TensorOp::Split {
                widths: widths.to_vec(),
                heads: 1,
            },
            &[root],
            &outs,
            &[],
        )?;
        Ok(outs
            .try_into()
            .expect("split outputs match fixed array length"))
    }

    fn activation_shape(&mut self, shape: &[usize]) -> Result<TensorId> {
        self.tensor(shape, TensorStorage::Activation)
    }

    fn constant(&mut self, shape: &[usize]) -> Result<TensorId> {
        let slot = format!("w.{}", self.next_tensor);
        self.tensor(shape, TensorStorage::Weight { slot })
    }

    fn state(&mut self, shape: &[usize]) -> Result<TensorId> {
        self.tensor(
            shape,
            TensorStorage::State {
                layer: 0,
                kind: StateKind::AttentionKv,
            },
        )
    }

    fn node(
        &mut self,
        op: TensorOp,
        inputs: &[TensorId],
        outputs: &[TensorId],
        states: &[TensorId],
    ) -> Result<(usize, OpId)> {
        let id = OpId::new(self.next_op)?;
        self.next_op += 1;
        let index = self.graph.nodes.len();
        self.graph.nodes.push(TensorNode {
            id,
            layer: Some(0),
            op,
            inputs: inputs.to_vec(),
            outputs: outputs.to_vec(),
            states: states.to_vec(),
        });
        Ok((index, id))
    }

    fn finish(mut self, hidden: Option<TensorId>, logits: Option<TensorId>) -> DataflowGraph {
        self.graph.hidden = hidden;
        self.graph.logits = logits;
        let mut first: BTreeMap<TensorId, usize> = BTreeMap::new();
        let mut last: BTreeMap<TensorId, usize> = BTreeMap::new();
        for (idx, node) in self.graph.nodes.iter().enumerate() {
            for &id in node.inputs.iter().chain(node.outputs.iter()) {
                first.entry(id).or_insert(idx);
                last.insert(id, idx);
            }
        }
        let mut slot = 0usize;
        self.graph.lifetimes = self
            .graph
            .tensors
            .iter()
            .filter(|spec| spec.storage == TensorStorage::Activation)
            .filter_map(|spec| {
                let start = *first.get(&spec.id)?;
                let end = *last.get(&spec.id)?;
                let elements: usize = spec.shape.iter().product();
                let assigned = slot;
                slot += 1;
                Some(BufferLifetime {
                    tensor: spec.id,
                    first_node: start,
                    last_node: end,
                    slot: assigned,
                    elements,
                })
            })
            .collect();
        self.graph
    }
}

/// Default [`ModelFacts`] with full SM120 kernel capabilities and F32 activations.
fn default_model() -> ModelFacts {
    ModelFacts {
        constants: BTreeSet::new(),
        projections: BTreeMap::new(),
        embeddings: BTreeSet::new(),
        expert_banks: BTreeMap::new(),
        rope_frequencies: BTreeSet::new(),
        kv_scales: BTreeMap::new(),
        activation_dtype: ActivationDtype::F32,
        attention_profile: AttentionProfile::Bf16,
        bf16_attention_profile: true,
        kv_encoding: KvCacheEncoding::F32,
        has_fusion: false,
        fusion_shape: None,
        fusion_tiling: None,
        architecture: String::new(),
        cell_target: None,
        block_fp8_lt: false,
        kernels: KernelSupport {
            fp8_row_norm: true,
            dense_segments: true,
            packed_moe: true,
            scatter_norm: true,
            conv_verify_staged: true,
            delta_verify_staged: true,
            stacks_lanes: true,
        },
    }
}

fn dense_fact(outputs: usize, columns: usize) -> ProjectionFact {
    ProjectionFact {
        format: Format::Dense,
        shape: [outputs, columns],
        activation: None,
        fp8_input: false,
        has_compact_fp8_scale: false,
        grouped_int_format: None,
        grouped_int_has_biases: false,
    }
}

fn fp8_block_fact(outputs: usize, columns: usize) -> ProjectionFact {
    ProjectionFact {
        format: Format::Fp8Block,
        shape: [outputs, columns],
        activation: Some(ActivationQuantization::Fp8Token),
        fp8_input: false,
        has_compact_fp8_scale: true,
        grouped_int_format: None,
        grouped_int_has_biases: false,
    }
}

fn fp4_fact(outputs: usize, columns: usize) -> ProjectionFact {
    ProjectionFact {
        format: Format::Fp4,
        shape: [outputs, columns],
        activation: Some(ActivationQuantization::Fp4(FP4_SCALE)),
        fp8_input: false,
        has_compact_fp8_scale: false,
        grouped_int_format: None,
        grouped_int_has_biases: false,
    }
}

fn nvfp4_bank(experts: usize) -> ExpertBankFact {
    ExpertBankFact {
        kind: ExpertBankKind::Nvfp4,
        audit_storage: ExpertAuditStorage::Nvfp4,
        experts,
        quantized_inputs: true,
        batched_dispatch: true,
    }
}

fn default_prepared() -> PreparedFacts {
    PreparedFacts::default()
}

fn dense_attention_op(window: Option<usize>) -> TensorOp {
    TensorOp::Attention {
        query_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        window,
        bias: None,
        sinks: false,
        bidirectional: false,
        scale: None,
        sparse: None,
    }
}
