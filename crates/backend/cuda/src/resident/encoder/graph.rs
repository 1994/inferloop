//! KV-free execution of a provider's encoder graph over packed variable-length sequences.
//!
//! `graph.input` holds the rows the caller supplies and `graph.hidden` the output. Every node
//! runs over all packed rows at once in BF16 storage with F32 accumulation, and attention is
//! bidirectional within each sequence (block-diagonal across the batch).
//! Activations reuse the slots `DataflowGraph::plan_lifetimes` assigns.
use crate::device::cublaslt::gemm_bf16_out;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{Allocation, bf16};
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    Bf16, Buffer, ENCODER_ATTN_BR, EncoderAttentionBuffers, EncoderAttentionChoice,
    EncoderAttentionSpec,
};
use infer_ir::{DataflowGraph, TensorNode, TensorSpec, TensorStorage};
use infer_kernel_api::abi::{BinaryFunction, NodeArgs, PageGeometry, UnaryFunction};
use std::collections::BTreeMap;

/// Sequence boundary, tile sequence and tile index lists of one packed batch.
const PACKING_LISTS: usize = 3;
/// Number of projections packed in a QKV split node.
const QKV_SPLITS: usize = 3;
/// Head dimensions handled natively by bidirectional `FlashAttention-2` without padding.
const HEAD_DIM_64: usize = 64;
const HEAD_DIM_128: usize = 128;
const HEAD_DIM_256: usize = 256;
const HEAD_DIM_512: usize = 512;
/// Scratch buffers allocated for padded attention (`q`, `k`, `v`, `out`).
const PAD_SCRATCH_BUFFERS: usize = 4;

/// Optional per-row 2D axial `RoPE` tables applied during QKV split nodes.
#[derive(Clone, Copy)]
pub struct VisionRopeBuffers<'a> {
    pub cos: Buffer<'a, f32>,
    pub sin: Buffer<'a, f32>,
    pub heads: usize,
    pub head_dim: usize,
}

/// Immutable encoder graph with its resident BF16 weights.
pub struct EncoderGraph {
    graph: DataflowGraph,
    node_args: Box<[NodeArgs]>,
    weights: BTreeMap<TensorId, Allocation<bf16>>,
    /// Elements per row of every activation.
    widths: BTreeMap<TensorId, usize>,
    /// Planned slot of every produced activation.
    slots: BTreeMap<TensorId, usize>,
    /// Widest row any activation in a slot holds.
    slot_widths: Vec<usize>,
    /// Max padded attention row width (`heads * padded_head_dim`) when any layer needs head padding.
    padded_attn_width: usize,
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
    slots: Vec<Allocation<bf16>>,
    pad_scratch: Option<[Allocation<bf16>; PAD_SCRATCH_BUFFERS]>,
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
fn check_args(node: &TensorNode, args: &NodeArgs) -> Result<()> {
    let supported = match args {
        NodeArgs::Linear(_) | NodeArgs::Bias(_) | NodeArgs::LayerNorm(_) => true,
        NodeArgs::Unary(unary) => {
            unary.function == UnaryFunction::GeluErf.code()
                || unary.function == UnaryFunction::GeluTanh.code()
                || unary.function == UnaryFunction::Silu.code()
        }
        NodeArgs::Binary(binary) => binary.function == BinaryFunction::Add.code(),
        NodeArgs::Split(parts) => {
            parts.len() == QKV_SPLITS
                && parts.iter().all(|part| {
                    part.part_width > 0
                        && part.width == part.part_width
                        && part.part_width == parts[0].part_width
                })
        }
        NodeArgs::BidirectionalAttention(attn) => padded_head_dim(attn.head_dim as usize).is_some(),
        _ => false,
    };
    supported.ok_or_else(|| {
        Error::unsupported(format!(
            "CUDA encoder graphs do not execute {}",
            node.op.label()
        ))
    })
}

/// Return the native head dimension for `head_dim`, or `Some(128)` when padding is required.
pub const fn padded_head_dim(head_dim: usize) -> Option<usize> {
    match head_dim {
        HEAD_DIM_64 | HEAD_DIM_128 | HEAD_DIM_256 | HEAD_DIM_512 => Some(head_dim),
        1..HEAD_DIM_128 if head_dim.is_multiple_of(2) => Some(HEAD_DIM_128),
        _ => None,
    }
}

fn max_padded_attn_width(node_args: &[NodeArgs]) -> Result<usize> {
    let mut worst = 0usize;
    for args in node_args {
        if let NodeArgs::BidirectionalAttention(attn) = args {
            let head_dim = attn.head_dim as usize;
            if let Some(dst_dim) = padded_head_dim(head_dim)
                && dst_dim != head_dim
            {
                let heads = (attn.query_heads as usize).max(attn.kv_heads as usize);
                let width = heads
                    .checked_mul(dst_dim)
                    .ok_or_else(|| Error::invalid("encoder padded attention width overflow"))?;
                worst = worst.max(width);
            }
        }
    }
    Ok(worst)
}

impl EncoderGraph {
    /// Bind `graph`, reading each weight's values in row-major `f32` through `read`.
    ///
    /// # Errors
    /// Rejects a graph with an operator the program cannot run, without an input or an output,
    /// a weight whose values disagree with its shape, or a failed upload.
    pub fn new(
        device: &CudaDevice,
        graph: &DataflowGraph,
        mut read: impl FnMut(&TensorSpec, &str) -> Result<Vec<f32>>,
    ) -> Result<Self> {
        let mut graph = graph.clone();
        graph.plan_lifetimes()?;
        let specs: BTreeMap<_, _> = graph
            .tensors
            .iter()
            .map(|spec| (spec.id, spec.clone()))
            .collect();
        let pages = PageGeometry {
            page_tokens: 0,
            pool_pages: 0,
        };
        let node_args: Box<[NodeArgs]> = graph
            .nodes
            .iter()
            .map(|node| {
                let args = NodeArgs::lower_unencoded(node, &specs, pages)?;
                check_args(node, &args)?;
                Ok(args)
            })
            .collect::<Result<_>>()?;
        let output = graph
            .hidden
            .ok_or_else(|| Error::invalid("encoder graph has no output"))?;
        let input = graph
            .input
            .ok_or_else(|| Error::invalid("encoder graph has no input rows"))?;
        let mut weights = BTreeMap::new();
        let mut widths = BTreeMap::new();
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
                }
                TensorStorage::State { .. } => {
                    return Err(Error::unsupported("encoder graphs carry no state"));
                }
            }
        }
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
        let padded_attn_width = max_padded_attn_width(&node_args)?;
        Ok(Self {
            graph,
            node_args,
            weights,
            widths,
            slots,
            slot_widths,
            padded_attn_width,
            input,
            output,
        })
    }

    fn width(&self, id: TensorId) -> Result<usize> {
        self.widths
            .get(&id)
            .copied()
            .ok_or_else(|| Error::invariant("encoder activation width"))
    }

    /// Elements of every output row.
    ///
    /// # Errors
    /// Reports an output without a planned width.
    pub fn output_width(&self) -> Result<usize> {
        self.width(self.output)
    }

    /// Device bytes a workspace for `rows` rows holds, its sequence metadata included.
    ///
    /// # Errors
    /// Rejects overflow.
    pub fn workspace_bytes(&self, rows: usize) -> Result<u64> {
        let slot_total = self
            .slot_widths
            .iter()
            .try_fold(0usize, |sum, width| sum.checked_add(*width))
            .ok_or_else(|| Error::invalid("encoder workspace overflow"))?;
        let pad_total = self
            .padded_attn_width
            .checked_mul(PAD_SCRATCH_BUFFERS)
            .ok_or_else(|| Error::invalid("encoder pad scratch overflow"))?;
        let activations = slot_total
            .checked_add(pad_total)
            .and_then(|width| width.checked_mul(rows))
            .and_then(|n| n.checked_mul(size_of::<bf16>()));
        // Every sequence holds a row and every tile at least one: three `u32` lists of at most
        // `rows + 1` entries.
        let packing = rows
            .checked_add(1)
            .and_then(|n| n.checked_mul(PACKING_LISTS * size_of::<u32>()));
        activations
            .zip(packing)
            .and_then(|(a, p)| a.checked_add(p))
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| Error::invalid("encoder workspace overflow"))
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
            let pad_scratch = if self.padded_attn_width > 0 {
                let elems = self
                    .padded_attn_width
                    .checked_mul(rows)
                    .ok_or_else(|| Error::invalid("encoder pad scratch overflow"))?;
                let alloc = || runtime.zeros::<bf16>(elems.max(1)).map_err(device_error);
                Some([alloc()?, alloc()?, alloc()?, alloc()?])
            } else {
                None
            };
            *workspace = Some(EncoderGraphWorkspace {
                rows,
                slots: self
                    .slot_widths
                    .iter()
                    .map(|width| zeros(*width))
                    .collect::<Result<_>>()?,
                pad_scratch,
                packing: None,
            });
        }
        let ws = workspace
            .as_ref()
            .ok_or_else(|| Error::invariant("encoder workspace allocated"))?;
        self.rows(ws, self.input, rows)
    }

    fn rows<'w>(
        &self,
        ws: &'w EncoderGraphWorkspace,
        id: TensorId,
        rows: usize,
    ) -> Result<Buffer<'w, Bf16>> {
        let extent = rows * self.width(id)?;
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
        let (out, _) = self.run_with_taps(device, workspace, sequences, None, &[])?;
        Ok(out)
    }

    /// Run every node with optional 2D axial `RoPE` on QKV split nodes and copy out any requested
    /// intermediate tap tensors in `taps` order.
    ///
    /// # Errors
    /// Rejects sequences that disagree with the filled input, unknown taps, and kernel failures.
    pub fn run_with_taps<'w>(
        &self,
        device: &CudaDevice,
        workspace: &'w mut Option<EncoderGraphWorkspace>,
        sequences: &[usize],
        rope: Option<VisionRopeBuffers<'_>>,
        taps: &[TensorId],
    ) -> Result<(Buffer<'w, Bf16>, Vec<Allocation<bf16>>)> {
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
        let mut captured: Vec<Option<Allocation<bf16>>> = vec![None; taps.len()];
        for (node, args) in self.graph.nodes.iter().zip(self.node_args.iter()) {
            self.execute(device, ws, packed, (node, args), rows, rope)?;
            for (slot_idx, &tap_id) in taps.iter().enumerate() {
                if node.outputs.contains(&tap_id) {
                    let src = self.rows(ws, tap_id, rows)?;
                    let dst = runtime
                        .zeros::<bf16>(src.len().max(1))
                        .map_err(device_error)?;
                    runtime
                        .enqueue(|t| t.copy(dst.operand(), src))
                        .map_err(device_error)?;
                    captured[slot_idx] = Some(dst);
                }
            }
        }
        let tap_out = captured
            .into_iter()
            .map(|entry| entry.ok_or_else(|| Error::invariant("encoder tap tensor not produced")))
            .collect::<Result<Vec<_>>>()?;
        Ok((self.rows(ws, self.output, rows)?, tap_out))
    }

    /// Enqueue one node over `rows` packed rows.
    fn execute(
        &self,
        device: &CudaDevice,
        ws: &EncoderGraphWorkspace,
        packed: &DevicePacking,
        (node, args): (&TensorNode, &NodeArgs),
        rows: usize,
        rope: Option<VisionRopeBuffers<'_>>,
    ) -> Result<()> {
        let kernels = device.kernels();
        let stream = device.tile().stream_id();
        if let NodeArgs::Split(parts) = args {
            let hidden = parts
                .first()
                .ok_or_else(|| Error::invariant("encoder split passed the load check"))?
                .part_width as usize;
            return self.execute_split(device, ws, node, hidden, rows, rope);
        }
        let [out] = node.outputs.as_slice() else {
            return Err(Error::invalid("encoder operators have one output"));
        };
        let width = self.width(*out)?;
        let out = self.rows(ws, *out, rows)?;
        let data = |index: usize| self.rows(ws, node.inputs[index], rows);
        match args {
            NodeArgs::Linear(_) => {
                let input = self.width(node.inputs[0])?;
                gemm_bf16_out(
                    device,
                    [rows, width, input],
                    data(0)?,
                    self.weight(node.inputs[1])?,
                    out,
                )?;
            }
            NodeArgs::Bias(_) => kernels.encoder.bias_add(
                stream,
                (out, data(0)?),
                self.weight(node.inputs[1])?,
                (rows, width),
            )?,
            NodeArgs::LayerNorm(norm) => kernels.encoder.layernorm_bias(
                stream,
                (out, data(0)?),
                (self.weight(node.inputs[1])?, self.weight(node.inputs[2])?),
                (rows, width),
                norm.epsilon,
            )?,
            NodeArgs::Unary(unary) if unary.function == UnaryFunction::GeluErf.code() => {
                kernels
                    .encoder
                    .gelu_erf(stream, out, data(0)?, rows * width)?;
            }
            NodeArgs::Unary(unary) if unary.function == UnaryFunction::GeluTanh.code() => {
                kernels
                    .encoder
                    .gelu_tanh(stream, out, data(0)?, rows * width)?;
            }
            NodeArgs::Unary(unary) if unary.function == UnaryFunction::Silu.code() => {
                kernels.encoder.silu(stream, out, data(0)?, rows * width)?;
            }
            NodeArgs::Binary(binary) if binary.function == BinaryFunction::Add.code() => {
                kernels
                    .encoder
                    .add(stream, out, (data(0)?, data(1)?), rows * width)?;
            }
            NodeArgs::BidirectionalAttention(attn) => Self::execute_attention(
                device,
                ws,
                packed,
                (out, data(0)?, data(1)?, data(2)?),
                (
                    attn.query_heads as usize,
                    attn.kv_heads as usize,
                    attn.head_dim as usize,
                    attn.window as usize,
                ),
                attn.scale,
                rows,
            )?,
            _ => return Err(Error::invariant("encoder operator passed the load check")),
        }
        Ok(())
    }

    fn execute_split(
        &self,
        device: &CudaDevice,
        ws: &EncoderGraphWorkspace,
        node: &TensorNode,
        hidden: usize,
        rows: usize,
        rope: Option<VisionRopeBuffers<'_>>,
    ) -> Result<()> {
        let [q_id, k_id, v_id] = node.outputs.as_slice() else {
            return Err(Error::invalid("encoder QKV split requires 3 outputs"));
        };
        let (heads, head_dim, rope_pair) = rope.map_or((1, hidden, None), |r| {
            (r.heads, r.head_dim, Some((r.cos, r.sin)))
        });
        if heads.checked_mul(head_dim) != Some(hidden) {
            return Err(Error::invalid("encoder split RoPE width mismatch"));
        }
        device.kernels().encoder.split_qkv_rope(
            device.tile().stream_id(),
            (
                self.rows(ws, *q_id, rows)?,
                self.rows(ws, *k_id, rows)?,
                self.rows(ws, *v_id, rows)?,
            ),
            self.rows(ws, node.inputs[0], rows)?,
            rope_pair,
            (rows, heads, head_dim),
        )
    }

    fn execute_attention(
        device: &CudaDevice,
        ws: &EncoderGraphWorkspace,
        packed: &DevicePacking,
        (out, q, k, v): (
            Buffer<'_, Bf16>,
            Buffer<'_, Bf16>,
            Buffer<'_, Bf16>,
            Buffer<'_, Bf16>,
        ),
        (q_heads, kv_heads, head_dim, window): (usize, usize, usize, usize),
        scale: f32,
        rows: usize,
    ) -> Result<()> {
        let kernels = device.kernels();
        let stream = device.tile().stream_id();
        let dst_dim = padded_head_dim(head_dim)
            .ok_or_else(|| Error::unsupported("unsupported encoder attention head_dim"))?;
        if dst_dim == head_dim {
            return kernels.encoder.bidirectional_attention(
                stream,
                EncoderAttentionBuffers {
                    out,
                    q,
                    k,
                    v,
                    cu_seqlens: packed.cu_seqlens.operand(),
                    work_seq: packed.work_seq.operand(),
                    work_qtile: packed.work_qtile.operand(),
                },
                EncoderAttentionSpec {
                    rows,
                    num_tiles: packed.tiles,
                    q_heads,
                    kv_heads,
                    head_dim,
                    window,
                    scale,
                    choice: EncoderAttentionChoice::default(),
                },
            );
        }
        let [q_pad_all, k_pad_all, v_pad_all, out_pad_all] = ws
            .pad_scratch
            .as_ref()
            .ok_or_else(|| Error::invariant("encoder padded attention scratch missing"))?;
        let q_pad = q_pad_all.operand().slice(0..rows * q_heads * dst_dim)?;
        let k_pad = k_pad_all.operand().slice(0..rows * kv_heads * dst_dim)?;
        let v_pad = v_pad_all.operand().slice(0..rows * kv_heads * dst_dim)?;
        let out_pad = out_pad_all.operand().slice(0..rows * q_heads * dst_dim)?;
        kernels
            .encoder
            .pad_heads(stream, q_pad, q, (rows, q_heads, head_dim, dst_dim))?;
        kernels
            .encoder
            .pad_heads(stream, k_pad, k, (rows, kv_heads, head_dim, dst_dim))?;
        kernels
            .encoder
            .pad_heads(stream, v_pad, v, (rows, kv_heads, head_dim, dst_dim))?;
        kernels.encoder.bidirectional_attention(
            stream,
            EncoderAttentionBuffers {
                out: out_pad,
                q: q_pad,
                k: k_pad,
                v: v_pad,
                cu_seqlens: packed.cu_seqlens.operand(),
                work_seq: packed.work_seq.operand(),
                work_qtile: packed.work_qtile.operand(),
            },
            EncoderAttentionSpec {
                rows,
                num_tiles: packed.tiles,
                q_heads,
                kv_heads,
                head_dim: dst_dim,
                window,
                scale,
                choice: EncoderAttentionChoice::default(),
            },
        )?;
        kernels
            .encoder
            .unpad_heads(stream, out, out_pad, (rows, q_heads, head_dim, dst_dim))
    }
}
