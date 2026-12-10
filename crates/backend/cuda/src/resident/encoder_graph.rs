//! KV-free execution of a provider's encoder graph over packed variable-length sequences.
//!
//! The graph's one activation that no node produces is the input rows; `graph.hidden` is the
//! output. Every node runs over all packed rows at once in BF16 storage with F32 accumulation,
//! and attention is bidirectional within each sequence (block-diagonal across the batch).
//! Activations reuse the slots `DataflowGraph::plan_lifetimes` assigns.
use crate::device::cublaslt::gemm_bf16_out;
use crate::device::{CudaDevice, device_error};
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    Bf16, Buffer, ENCODER_ATTN_BR, EncoderAttentionBuffers, EncoderAttentionSpec,
    EncoderAttentionTile,
};
use infer_cuda_kernels::runtime::{Allocation, bf16};
use infer_ir::{DataflowGraph, TensorNode, TensorOp, TensorSpec, TensorStorage};
use std::collections::BTreeMap;

/// Immutable encoder graph with its resident BF16 weights.
pub struct EncoderGraph {
    graph: DataflowGraph,
    weights: BTreeMap<TensorId, Allocation<bf16>>,
    /// Elements per row of every activation.
    widths: BTreeMap<TensorId, usize>,
    /// Planned slot of every produced activation.
    slots: BTreeMap<TensorId, usize>,
    /// Widest row any activation in a slot holds.
    slot_widths: Vec<usize>,
    input: TensorId,
    output: TensorId,
}

/// Reusable device buffers of one encoder graph, grown to the largest batch seen.
///
/// The last run's sequence metadata lives here too: kernels read it after `run` returns, so it
/// is released only when the next run replaces it or the workspace drops, after the caller has
/// waited for the stream.
pub struct EncoderGraphWorkspace {
    rows: usize,
    input: Allocation<bf16>,
    slots: Vec<Allocation<bf16>>,
    packing: Option<DevicePacking>,
}

/// Device copies of a [`Packing`].
struct DevicePacking {
    cu_seqlens: Allocation<u32>,
    work_seq: Allocation<u32>,
    work_qtile: Allocation<u32>,
    tiles: usize,
}

/// Sequence boundaries and the attention work list of one packed batch.
struct Packing {
    cu_seqlens: Vec<u32>,
    work_seq: Vec<u32>,
    work_qtile: Vec<u32>,
}

impl Packing {
    fn new(sequences: &[usize]) -> Result<Self> {
        let mut cu_seqlens = Vec::with_capacity(sequences.len() + 1);
        cu_seqlens.push(0u32);
        let mut work_seq = Vec::new();
        let mut work_qtile = Vec::new();
        let mut total = 0usize;
        for (index, &length) in sequences.iter().enumerate() {
            if length == 0 {
                return Err(Error::invalid("encoder sequences must be nonempty"));
            }
            total = total
                .checked_add(length)
                .ok_or_else(|| Error::invalid("encoder batch rows overflow"))?;
            cu_seqlens.push(u32::try_from(total).map_err(|_| Error::invalid("encoder rows"))?);
            let sequence = u32::try_from(index).map_err(|_| Error::invalid("encoder batch"))?;
            for tile in 0..length.div_ceil(ENCODER_ATTN_BR) {
                work_seq.push(sequence);
                work_qtile.push(u32::try_from(tile).map_err(|_| Error::invalid("query tile"))?);
            }
        }
        Ok(Self {
            cu_seqlens,
            work_seq,
            work_qtile,
        })
    }
}

fn elements(spec: &TensorSpec) -> Result<usize> {
    spec.elements()
}

/// Reject any node the program cannot execute, at load rather than at the first request.
fn check(node: &TensorNode) -> Result<()> {
    let supported = match &node.op {
        TensorOp::Linear
        | TensorOp::Bias
        | TensorOp::LayerNorm { .. }
        | TensorOp::GeluErf
        | TensorOp::Add => true,
        TensorOp::Attention {
            bidirectional,
            bias,
            sinks,
            sparse,
            ..
        } => *bidirectional && bias.is_none() && !sinks && sparse.is_none(),
        _ => false,
    };
    if supported {
        Ok(())
    } else {
        Err(Error::unsupported(format!(
            "CUDA encoder graphs do not execute {}",
            node.op.label()
        )))
    }
}

impl EncoderGraph {
    /// Bind `graph`, reading each weight's values in row-major `f32` through `read`.
    ///
    /// # Errors
    /// Rejects a graph with an operator the program cannot run, without exactly one input
    /// activation or an output, a weight whose values disagree with its shape, or a failed
    /// upload.
    pub fn new(
        device: &CudaDevice,
        graph: &DataflowGraph,
        mut read: impl FnMut(&TensorSpec, &str) -> Result<Vec<f32>>,
    ) -> Result<Self> {
        let mut graph = graph.clone();
        graph.plan_lifetimes()?;
        graph.nodes.iter().try_for_each(check)?;
        let output = graph
            .hidden
            .ok_or_else(|| Error::invalid("encoder graph has no output"))?;
        let produced: Vec<TensorId> = graph
            .nodes
            .iter()
            .flat_map(|node| node.outputs.iter().copied())
            .collect();
        let mut weights = BTreeMap::new();
        let mut widths = BTreeMap::new();
        let mut inputs = Vec::new();
        for spec in &graph.tensors {
            match &spec.storage {
                TensorStorage::Weight { slot } => {
                    let values = read(spec, slot)?;
                    if values.len() != elements(spec)? {
                        return Err(Error::invalid(format!("encoder weight {slot} shape")));
                    }
                    let values = values.into_iter().map(bf16::from_f32).collect();
                    weights.insert(
                        spec.id,
                        device.runtime().upload(values).map_err(device_error)?,
                    );
                }
                TensorStorage::Activation => {
                    widths.insert(spec.id, elements(spec)?);
                    if !produced.contains(&spec.id) {
                        inputs.push(spec.id);
                    }
                }
                TensorStorage::State { .. } => {
                    return Err(Error::unsupported("encoder graphs carry no state"));
                }
            }
        }
        let [input] = inputs.as_slice() else {
            return Err(Error::invalid(
                "encoder graph needs exactly one input activation",
            ));
        };
        let mut slots = BTreeMap::new();
        let mut slot_widths = Vec::new();
        for lifetime in &graph.lifetimes {
            let width = widths
                .get(&lifetime.tensor)
                .copied()
                .ok_or_else(|| Error::invariant("planned tensor is an activation"))?;
            if slot_widths.len() <= lifetime.slot {
                slot_widths.resize(lifetime.slot + 1, 0);
            }
            slot_widths[lifetime.slot] = slot_widths[lifetime.slot].max(width);
            slots.insert(lifetime.tensor, lifetime.slot);
        }
        Ok(Self {
            input: *input,
            output,
            graph,
            weights,
            widths,
            slots,
            slot_widths,
        })
    }

    /// Elements per row of the input and output.
    ///
    /// # Errors
    /// Fails only on an inconsistent graph, which construction rejects.
    pub fn widths(&self) -> Result<(usize, usize)> {
        Ok((self.width(self.input)?, self.width(self.output)?))
    }

    fn width(&self, id: TensorId) -> Result<usize> {
        self.widths
            .get(&id)
            .copied()
            .ok_or_else(|| Error::invariant("encoder activation width"))
    }

    /// An empty workspace; [`Self::input_rows`] grows it.
    #[must_use]
    pub const fn workspace() -> Option<EncoderGraphWorkspace> {
        None
    }

    /// The device rows the caller fills with `rows` input rows before [`Self::run`], growing
    /// `workspace` when it is smaller.
    ///
    /// # Errors
    /// Rejects overflowing sizes or a failed allocation.
    pub fn input_rows<'w>(
        &self,
        device: &CudaDevice,
        workspace: &'w mut Option<EncoderGraphWorkspace>,
        rows: usize,
    ) -> Result<Buffer<'w, Bf16>> {
        if workspace.as_ref().is_none_or(|ws| ws.rows < rows) {
            let runtime = device.runtime();
            let zeros = |width: usize| {
                let elements = width
                    .checked_mul(rows)
                    .ok_or_else(|| Error::invalid("encoder workspace overflow"))?;
                runtime.zeros::<bf16>(elements.max(1)).map_err(device_error)
            };
            *workspace = Some(EncoderGraphWorkspace {
                rows,
                input: zeros(self.width(self.input)?)?,
                slots: self
                    .slot_widths
                    .iter()
                    .map(|width| zeros(*width))
                    .collect::<Result<_>>()?,
                packing: None,
            });
        }
        let ws = workspace
            .as_ref()
            .ok_or_else(|| Error::invariant("encoder workspace allocated"))?;
        ws.input.operand().slice(0..rows * self.width(self.input)?)
    }

    fn rows<'w>(
        &self,
        ws: &'w EncoderGraphWorkspace,
        id: TensorId,
        rows: usize,
    ) -> Result<Buffer<'w, Bf16>> {
        let extent = rows * self.width(id)?;
        if id == self.input {
            return ws.input.operand().slice(0..extent);
        }
        let slot = *self
            .slots
            .get(&id)
            .ok_or_else(|| Error::invariant("encoder activation has no slot"))?;
        ws.slots[slot].operand().slice(0..extent)
    }

    fn weight(&self, id: TensorId) -> Result<Buffer<'_, Bf16>> {
        Ok(self
            .weights
            .get(&id)
            .ok_or_else(|| Error::invalid("encoder operator expects a weight input"))?
            .operand())
    }

    /// Run every node over the input rows of `sequences` (lengths in packing order) and return
    /// the output rows. Work is enqueued on the device stream; read the result after the stream
    /// completes.
    ///
    /// # Errors
    /// Rejects sequences that disagree with the filled input, and reports kernel failures.
    pub fn run<'w>(
        &self,
        device: &CudaDevice,
        workspace: &'w mut Option<EncoderGraphWorkspace>,
        sequences: &[usize],
    ) -> Result<Buffer<'w, Bf16>> {
        let ws = workspace
            .as_mut()
            .ok_or_else(|| Error::invalid("encoder input rows were never filled"))?;
        let rows = sequences
            .iter()
            .try_fold(0usize, |sum, length| sum.checked_add(*length))
            .ok_or_else(|| Error::invalid("encoder batch rows overflow"))?;
        if rows > ws.rows {
            return Err(Error::invalid(
                "encoder sequences exceed the filled input rows",
            ));
        }
        let packing = Packing::new(sequences)?;
        let runtime = device.runtime();
        let tiles = packing.work_seq.len();
        ws.packing = Some(DevicePacking {
            cu_seqlens: runtime.upload(packing.cu_seqlens).map_err(device_error)?,
            work_seq: runtime.upload(packing.work_seq).map_err(device_error)?,
            work_qtile: runtime.upload(packing.work_qtile).map_err(device_error)?,
            tiles,
        });
        let ws: &'w EncoderGraphWorkspace = ws;
        let packed = ws
            .packing
            .as_ref()
            .ok_or_else(|| Error::invariant("encoder packing uploaded"))?;
        let kernels = device.kernels();
        let stream = device.tile().stream_id();
        for node in &self.graph.nodes {
            let [out] = node.outputs.as_slice() else {
                return Err(Error::invalid("encoder operators have one output"));
            };
            let width = self.width(*out)?;
            let out = self.rows(ws, *out, rows)?;
            let data = |index: usize| self.rows(ws, node.inputs[index], rows);
            match &node.op {
                TensorOp::Linear => {
                    let input = self.width(node.inputs[0])?;
                    gemm_bf16_out(
                        device,
                        [rows, width, input],
                        data(0)?,
                        self.weight(node.inputs[1])?,
                        out,
                    )?;
                }
                TensorOp::Bias => kernels.encoder.bias_add(
                    stream,
                    (out, data(0)?),
                    self.weight(node.inputs[1])?,
                    (rows, width),
                )?,
                TensorOp::LayerNorm { epsilon } => kernels.encoder.layernorm_bias(
                    stream,
                    (out, data(0)?),
                    (self.weight(node.inputs[1])?, self.weight(node.inputs[2])?),
                    (rows, width),
                    *epsilon,
                )?,
                TensorOp::GeluErf => {
                    kernels
                        .encoder
                        .gelu_erf(stream, out, data(0)?, rows * width)?;
                }
                TensorOp::Add => {
                    kernels
                        .encoder
                        .add(stream, out, (data(0)?, data(1)?), rows * width)?;
                }
                TensorOp::Attention {
                    query_heads,
                    kv_heads,
                    head_dim,
                    window,
                    scale,
                    ..
                } => kernels.encoder.bidirectional_attention(
                    stream,
                    EncoderAttentionBuffers {
                        out,
                        q: data(0)?,
                        k: data(1)?,
                        v: data(2)?,
                        cu_seqlens: packed.cu_seqlens.operand(),
                        work_seq: packed.work_seq.operand(),
                        work_qtile: packed.work_qtile.operand(),
                    },
                    EncoderAttentionSpec {
                        rows,
                        num_tiles: packed.tiles,
                        q_heads: *query_heads,
                        kv_heads: *kv_heads,
                        head_dim: *head_dim,
                        window: window.unwrap_or(0),
                        scale: scale.unwrap_or_else(|| attention_scale(*head_dim)),
                        tile: EncoderAttentionTile::default(),
                    },
                )?,
                _ => return Err(Error::invariant("encoder operator passed the load check")),
            }
        }
        self.rows(ws, self.output, rows)
    }
}

fn attention_scale(head_dim: usize) -> f32 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "head dimensions are small exact integers"
    )]
    let dim = head_dim as f32;
    dim.sqrt().recip()
}

#[cfg(test)]
#[cfg(feature = "cuda")]
mod tests;
