use super::{EncodedOp, MetalBackend, Sequence, bytes, u32_size};
use crate::constants::{
    ATTENTION_LANE_DIMS, ATTENTION_SIMDGROUPS, DELTA_MAX_KEY_DIM, GEMV_OUTPUTS, GEMV_SIMDGROUPS,
    GEMV_VECTOR, K_BLOCK_VALUES, LEGACY_BLOCK_VALUES, MMA_DEPTH, NORM_MAX_THREADS, SIMD_LANES,
};
use crate::device::MetalDevice;
use crate::device::{Bindings, Dispatch, Pipeline, RowOffsets};
use infer_core::{Error, Result};
use infer_ir::{ExecutionProgram, ExecutionTask, GroupedIntFormat, StepPlan, TensorNode, TensorOp};
use infer_kernel_api::abi::{
    EXPERT_BANK_SLOT, ExpertLinearArgs, INPUT_SLOTS, LinearArgs, NodeArgs, PageGeometry, RowSpan,
    StorageEncoding,
};
use metal::Buffer;
use std::array::from_fn;
use std::{ops::Range, time::Instant};

pub(super) struct ForwardNode {
    inputs: [Buffer; INPUT_SLOTS],
    /// Bytes of one token row of each activation input; zero for weights and unused slots.
    input_row_bytes: [u64; INPUT_SLOTS],
    /// Launches in order; a KV append writes the pool and binds the shared dummy as output.
    dispatches: Vec<NodeDispatch>,
    state: Option<infer_core::TensorId>,
    pub(super) head: bool,
    /// Whether every launch is row-independent, so a decode batch shares one launch per node.
    pub(super) batched: bool,
}
struct NodeDispatch {
    dispatch: Dispatch,
    output: Buffer,
    /// Bytes of one token row of the output; zero for a launch that writes only state.
    output_row_bytes: u64,
}

impl MetalBackend {
    pub(super) fn encode_chunk(
        &mut self,
        command: &metal::CommandBufferRef,
        program: &ExecutionProgram,
        step: &StepPlan,
        task: &ExecutionTask,
        chunk: Range<usize>,
    ) -> Result<usize> {
        let logits = chunk.end == task.tokens.len()
            && task.tokens.readout() != infer_ir::OutputReadout::None
            || self.config.prefix_cache_bytes > 0
                && chunk.end.is_multiple_of(self.config.block_size);
        let mut dispatches = 0;
        // One compute pass carries every node of the chunk; it closes only around blit copies.
        let mut pass: Option<&metal::ComputeCommandEncoderRef> = None;
        for (index, ((node, prepared), compiled)) in self
            .graph
            .nodes
            .iter()
            .zip(&self.forward_nodes)
            .zip(&program.operations)
            .enumerate()
        {
            let s = &self.sequences[&task.state];
            let timestamp_ns = u64::try_from(self.origin.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let start = Instant::now();
            if prepared.head && !logits {
                continue;
            }
            let compute = *pass.get_or_insert_with(|| command.new_compute_command_encoder());
            let encoded =
                self.encode_node(compute, prepared, s, node_span(prepared, &chunk)?, 0)?;
            if encoded == 0 {
                continue;
            }
            dispatches += encoded;
            if let Some(probes) = &s.probes
                && let Some(layer) = self.layer_outputs.get(&node.id)
            {
                if let Some(encoder) = pass.take() {
                    encoder.end_encoding();
                }
                for (row, position) in chunk.clone().enumerate() {
                    MetalDevice::copy_range(
                        command,
                        &self.scratch[self.slots[&node.outputs[0]]],
                        row * self.model.hidden_size,
                        probes,
                        (position * self.model.mixers.len() + layer) * self.model.hidden_size,
                        self.model.hidden_size,
                    )?;
                }
            }
            if self.traces.len() == self.config.trace_capacity {
                self.traces.pop_front();
                self.trace_dropped += 1;
            }
            self.traces.push_back(EncodedOp {
                request: task.request,
                step: step.id,
                state: task.state,
                node: index,
                kernel: compiled.kernel,
                position: if prepared.head {
                    chunk.end - 1
                } else {
                    chunk.start
                },
                token_count: if prepared.head { 1 } else { chunk.len() },
                elapsed_ns: u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX),
                timestamp_ns,
            });
        }
        if let Some(encoder) = pass.take() {
            encoder.end_encoding();
        }
        self.encode_readout(command, &self.sequences[&task.state], chunk, logits, 0)?;
        Ok(dispatches)
    }

    pub(super) fn prepare_forward(&mut self) -> Result<()> {
        let pages = PageGeometry {
            page_tokens: self.config.block_size,
            pool_pages: self.kv.capacity(),
        };
        self.forward_nodes = self
            .graph
            .nodes
            .iter()
            .map(|node| self.prepare_node(node, pages))
            .collect::<Result<_>>()?;
        Ok(())
    }

    fn prepare_node(&self, node: &TensorNode, pages: PageGeometry) -> Result<ForwardNode> {
        // An expert projection binds its activation, routes and the bank that replaced its first
        // expert's buffer at load.
        let bound = if matches!(node.op, TensorOp::ExpertLinear { .. }) {
            node.inputs
                .get(..=EXPERT_BANK_SLOT)
                .ok_or_else(|| Error::invalid("expert projection without experts"))?
        } else {
            &node.inputs
        };
        if bound.len() > INPUT_SLOTS || node.states.len() > 1 {
            return Err(Error::unsupported("Metal forward binding capacity"));
        }
        let head = self
            .graph
            .logits
            .is_some_and(|id| node.outputs.contains(&id));
        let inputs = from_fn(|i| {
            bound.get(i).map_or_else(
                || self.dummy.clone(),
                |id| {
                    self.weights
                        .get(id)
                        .map_or_else(|| self.scratch[self.slots[id]].clone(), Clone::clone)
                },
            )
        });
        let storage = bound
            .iter()
            .map(|id| self.weight_formats.get(id).copied().unwrap_or_default())
            .collect::<Vec<_>>();
        let row_bytes = |id: &infer_core::TensorId| -> Result<u64> {
            let spec = self
                .specs
                .get(id)
                .ok_or_else(|| Error::invariant("dataflow tensor spec"))?;
            bytes(spec.elements()?)
        };
        let mut input_row_bytes = [0u64; INPUT_SLOTS];
        for (slot, id) in input_row_bytes.iter_mut().zip(bound) {
            if !self.weights.contains_key(id) {
                *slot = row_bytes(id)?;
            }
        }
        let outputs = node
            .outputs
            .iter()
            .map(|id| Ok((self.scratch[self.slots[id]].clone(), row_bytes(id)?)))
            .collect::<Result<Vec<_>>>()?;
        let dispatches = self.dispatches(
            NodeArgs::lower(node, &self.specs, &storage, pages)?,
            &outputs,
        )?;
        let batched = dispatches
            .iter()
            .all(|launch| launch.dispatch.pipeline().row_independent());
        Ok(ForwardNode {
            inputs,
            input_row_bytes,
            dispatches,
            state: node.states.first().copied(),
            head,
            batched,
        })
    }

    /// Metal launch geometry for a lowered node: per token row, either grid work items or
    /// threadgroups of a chosen width for the cooperative kernels.
    fn dispatches(&self, args: NodeArgs, outputs: &[(Buffer, u64)]) -> Result<Vec<NodeDispatch>> {
        let (columns, matrix) = match &args {
            NodeArgs::Linear(a) => (
                a.outputs as usize,
                u64::from(a.inputs)
                    .is_multiple_of(MMA_DEPTH)
                    .then(|| StorageEncoding::unpack(a.encodings, 1))
                    .transpose()?
                    .map(Pipeline::LinearMatrix),
            ),
            _ => (0, None),
        };
        let plan: Vec<(Pipeline, Vec<u32>, u32, u64)> = match args {
            NodeArgs::Embedding(a) => {
                if block_values(StorageEncoding::unpack(a.encodings, 0)?)
                    .is_some_and(|values| !a.width.is_multiple_of(values))
                {
                    return Err(Error::invalid("embedding width is not whole stored blocks"));
                }
                vec![(Pipeline::Embedding, a.words().into(), a.width, 0)]
            }
            NodeArgs::Linear(a) => vec![linear(a)?],
            NodeArgs::Norm(a) => {
                let (groups, threads) = norm_groups(a.width, a.head_dim);
                vec![(Pipeline::Norm, a.words().into(), groups, threads)]
            }
            NodeArgs::Split(parts) => parts
                .iter()
                .map(|part| (Pipeline::Split, part.words().into(), part.width, 0))
                .collect(),
            NodeArgs::Rope(a) => vec![(Pipeline::Rope, a.words().into(), a.width, 0)],
            NodeArgs::Attention { append, attention } => {
                if u64::from(attention.head_dim) > ATTENTION_LANE_DIMS * SIMD_LANES {
                    return Err(Error::unsupported("Metal attention head_dim above 256"));
                }
                vec![
                    (
                        Pipeline::KvAppend,
                        append.words().into(),
                        append.kv_width,
                        0,
                    ),
                    (
                        Pipeline::Attention,
                        attention.words().into(),
                        attention.query_heads,
                        ATTENTION_SIMDGROUPS * SIMD_LANES,
                    ),
                ]
            }
            NodeArgs::Conv(a) => vec![(Pipeline::Conv, a.words().into(), a.channels, 0)],
            NodeArgs::Delta(a) => {
                if u64::from(a.key_dim) > DELTA_MAX_KEY_DIM {
                    return Err(Error::unsupported("Metal delta-rule key_dim above 256"));
                }
                let threads = u64::from(a.value_dim).next_multiple_of(SIMD_LANES);
                vec![(Pipeline::Delta, a.words().into(), a.value_heads, threads)]
            }
            NodeArgs::GatedNorm(a) => {
                let (groups, threads) = norm_groups(a.width, a.head_dim);
                vec![(Pipeline::GatedNorm, a.words().into(), groups, threads)]
            }
            NodeArgs::Unary(a) => vec![(Pipeline::Unary, a.words().into(), a.width, 0)],
            NodeArgs::Binary(a) => vec![(Pipeline::Binary, a.words().into(), a.width, 0)],
            NodeArgs::MoeRoute(a) => vec![(Pipeline::MoeRoute, a.words().into(), 1, 0)],
            NodeArgs::ExpertLinear(a) => vec![expert(a)?],
            NodeArgs::MoeCombine(a) => vec![(Pipeline::MoeCombine, a.words().into(), a.hidden, 0)],
            NodeArgs::Scale(a) => vec![(Pipeline::Scale, a.words().into(), a.width, 0)],
        };
        let mut next_output = outputs.iter();
        plan.into_iter()
            .map(|(pipeline, words, items, threads)| {
                if threads > self.gpu.max_threads(pipeline) {
                    return Err(Error::unsupported(
                        "Metal threadgroup exceeds the pipeline's thread limit",
                    ));
                }
                let (output, output_row_bytes) = if pipeline.writes_state_only() {
                    (self.dummy.clone(), 0)
                } else {
                    next_output
                        .next()
                        .cloned()
                        .ok_or_else(|| Error::invariant("dataflow node output"))?
                };
                let mut dispatch = if threads == 0 {
                    Dispatch::new(pipeline, &words, items as usize)?
                } else {
                    Dispatch::grouped(pipeline, &words, items as usize, threads)?
                }
                .with_columns(columns);
                if let Some(matrix) = matrix {
                    dispatch = dispatch.with_matrix(matrix)?;
                }
                Ok(NodeDispatch {
                    dispatch,
                    output,
                    output_row_bytes,
                })
            })
            .collect()
    }

    /// Encodes a node's launches over `span`, with activations bound from token row `row` of the
    /// scratch slots (zero for a single-sequence chunk; the sequence's row in a decode batch).
    pub(super) fn encode_node(
        &self,
        encoder: &metal::ComputeCommandEncoderRef,
        node: &ForwardNode,
        s: &Sequence,
        span: RowSpan,
        row: u64,
    ) -> Result<usize> {
        let inputs = node.inputs.each_ref().map(|b| &**b);
        let state = node.state.map_or(&*self.dummy, |id| {
            self.kv_buffers
                .get(&id)
                .map_or_else(|| &*s.tensors[&id], |b| &**b)
        });
        let input_offsets = node.input_row_bytes.map(|bytes| bytes * row);
        for launch in &node.dispatches {
            self.gpu.encode(
                encoder,
                &launch.dispatch,
                &Bindings {
                    inputs: &inputs,
                    state,
                    output: &launch.output,
                    dummy: &self.dummy,
                    page_table: &s.page_table,
                    tokens: &s.token_buffer,
                    offsets: RowOffsets {
                        inputs: input_offsets,
                        output: launch.output_row_bytes * row,
                    },
                },
                span,
            )?;
        }
        Ok(node.dispatches.len())
    }

    /// Copies a chunk's hidden rows and, when computed, its logits from the scratch slots, where
    /// the chunk's first row sits at token row `row`.
    pub(super) fn encode_readout(
        &self,
        command: &metal::CommandBufferRef,
        s: &Sequence,
        chunk: Range<usize>,
        logits: bool,
        row: usize,
    ) -> Result<()> {
        let hidden = self
            .graph
            .hidden
            .ok_or_else(|| Error::invariant("compiled hidden"))?;
        let (source_offset, destination_offset, rows) =
            if s.readout == infer_ir::OutputReadout::Full {
                (
                    row * self.model.hidden_size,
                    chunk.start * self.model.hidden_size,
                    chunk.len(),
                )
            } else {
                ((row + chunk.len() - 1) * self.model.hidden_size, 0, 1)
            };
        MetalDevice::copy_range(
            command,
            &self.scratch[self.slots[&hidden]],
            source_offset,
            &s.hidden,
            destination_offset,
            rows * self.model.hidden_size,
        )?;
        if logits {
            let id = self
                .graph
                .logits
                .ok_or_else(|| Error::invariant("compiled logits"))?;
            MetalDevice::copy_range(
                command,
                &self.scratch[self.slots[&id]],
                row * self.model.vocab_size,
                &s.logits,
                0,
                self.model.vocab_size,
            )?;
        }
        Ok(())
    }

    /// The next layer-major chunk of `start..end`. With prefix caching, a chunk ends at the last
    /// block boundary it reaches that lies strictly before `end`, so it publishes one prefix
    /// snapshot there: every full chunk and the last boundary before the prompt end stay
    /// reusable by a longer or identical prompt, while a wide chunk is no longer split at every
    /// block (each split re-reads every weight).
    pub(super) fn next_chunk(&self, start: usize, end: usize) -> Range<usize> {
        let maximum = end.min(start.saturating_add(self.config.prefill_chunk_tokens));
        if self.config.prefix_cache_bytes == 0 {
            return start..maximum;
        }
        let limit = if maximum == end { end - 1 } else { maximum };
        let boundary = limit - limit % self.config.block_size;
        start..if boundary > start { boundary } else { maximum }
    }
}

/// Threadgroups and their width for a norm over `group`-wide slices of a `width`-wide row.
fn norm_groups(width: u32, group: u32) -> (u32, u64) {
    let threads = u64::from(group)
        .next_multiple_of(SIMD_LANES)
        .clamp(SIMD_LANES, NORM_MAX_THREADS);
    (width / group.max(1), threads)
}

/// The vectorized GEMV for the weight's storage when rows are 16-byte aligned; otherwise the
/// scalar SIMD-row kernel.
fn linear(args: LinearArgs) -> Result<(Pipeline, Vec<u32>, u32, u64)> {
    let encoding = StorageEncoding::unpack(args.encodings, 1)?;
    if encoding.is_dense() && !args.inputs.is_multiple_of(GEMV_VECTOR) {
        return Ok((Pipeline::Linear, args.words().into(), args.outputs, 0));
    }
    let pipeline = match encoding {
        StorageEncoding::F32 => Pipeline::LinearVectorF32,
        StorageEncoding::Bf16 => Pipeline::LinearVectorBf16,
        StorageEncoding::F16 => Pipeline::LinearVectorF16,
        blocks => {
            if block_values(blocks).is_some_and(|values| !args.inputs.is_multiple_of(values)) {
                return Err(Error::invalid(
                    "projection inputs are not whole stored blocks",
                ));
            }
            Pipeline::LinearBlocks(blocks)
        }
    };
    let per_group = GEMV_SIMDGROUPS * GEMV_OUTPUTS;
    let groups = u32::try_from(u64::from(args.outputs).div_ceil(per_group))
        .map_err(|_| Error::invalid("GEMV group count overflow"))?;
    Ok((
        pipeline,
        args.words().into(),
        groups,
        GEMV_SIMDGROUPS * SIMD_LANES,
    ))
}

/// Values in one stored block: a k-quant super-block, a legacy 32-value block or an MLX group;
/// `None` for dense storage.
const fn block_values(encoding: StorageEncoding) -> Option<u32> {
    match encoding {
        StorageEncoding::F32 | StorageEncoding::Bf16 | StorageEncoding::F16 => None,
        StorageEncoding::Grouped(
            GroupedIntFormat::Q4K | GroupedIntFormat::Q5K | GroupedIntFormat::Q6K,
        ) => Some(K_BLOCK_VALUES),
        StorageEncoding::Grouped(
            GroupedIntFormat::Q4_0
            | GroupedIntFormat::Q4_1
            | GroupedIntFormat::Q5_0
            | GroupedIntFormat::Q5_1
            | GroupedIntFormat::Q8_0,
        ) => Some(LEGACY_BLOCK_VALUES),
        StorageEncoding::Affine(format) => Some(format.group()),
    }
}

/// The rows a node covers in a single-sequence chunk: all of them, or only the last for the LM
/// head.
fn node_span(node: &ForwardNode, chunk: &Range<usize>) -> Result<RowSpan> {
    let rows = u32_size(chunk.len())?;
    let position = u32_size(chunk.start)?;
    Ok(if node.head {
        RowSpan {
            rows: 1,
            first_row: rows - 1,
            position,
        }
    } else {
        RowSpan {
            rows,
            first_row: 0,
            position,
        }
    })
}

/// The routed expert projection for its bank's storage: one threadgroup per (row, rank) and
/// output group, like the vector GEMV.
fn expert(args: ExpertLinearArgs) -> Result<(Pipeline, Vec<u32>, u32, u64)> {
    let encoding = StorageEncoding::unpack(args.encodings, EXPERT_BANK_SLOT)?;
    let aligned = block_values(encoding).unwrap_or(GEMV_VECTOR);
    if !args.inputs.is_multiple_of(aligned) {
        return Err(Error::unsupported(
            "Metal expert projections need inputs in whole blocks or multiples of four",
        ));
    }
    let per_group = GEMV_SIMDGROUPS * GEMV_OUTPUTS;
    let groups = u64::from(args.outputs)
        .div_ceil(per_group)
        .checked_mul(u64::from(args.active))
        .and_then(|groups| u32::try_from(groups).ok())
        .ok_or_else(|| Error::invalid("expert group count overflow"))?;
    Ok((
        Pipeline::ExpertLinear(encoding),
        args.words().into(),
        groups,
        GEMV_SIMDGROUPS * SIMD_LANES,
    ))
}
