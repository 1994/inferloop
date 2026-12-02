use super::{EncodedOp, MetalBackend, Sequence, u32_size};
use crate::constants::{
    ATTENTION_LANE_DIMS, ATTENTION_SIMDGROUPS, DELTA_MAX_KEY_DIM, GEMV_OUTPUTS, GEMV_SIMDGROUPS,
    GEMV_VECTOR, K_BLOCK_VALUES, LEGACY_BLOCK_VALUES, MMA_DEPTH, NORM_MAX_THREADS, SIMD_LANES,
};
use crate::device::MetalDevice;
use crate::device::{Bindings, Dispatch, Pipeline};
use infer_core::{Error, Result};
use infer_ir::{ExecutionProgram, ExecutionTask, GroupedIntFormat, StepPlan, TensorNode};
use infer_kernel_api::abi::{
    INPUT_SLOTS, LinearArgs, NodeArgs, PageGeometry, RowSpan, StorageEncoding,
};
use metal::Buffer;
use std::array::from_fn;
use std::{ops::Range, time::Instant};

pub(super) struct ForwardNode {
    inputs: [Buffer; INPUT_SLOTS],
    /// Launches in order; a KV append writes the pool and binds the shared dummy as output.
    dispatches: Vec<NodeDispatch>,
    state: Option<infer_core::TensorId>,
    head: bool,
}
struct NodeDispatch {
    dispatch: Dispatch,
    output: Buffer,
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
            let encoded = self.encode_node(compute, prepared, s, chunk.clone())?;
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
        self.encode_readout(command, &self.sequences[&task.state], chunk, logits)?;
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
        if node.inputs.len() > INPUT_SLOTS || node.states.len() > 1 {
            return Err(Error::unsupported("Metal forward binding capacity"));
        }
        let head = self
            .graph
            .logits
            .is_some_and(|id| node.outputs.contains(&id));
        let inputs = from_fn(|i| {
            node.inputs.get(i).map_or_else(
                || self.dummy.clone(),
                |id| {
                    self.weights
                        .get(id)
                        .map_or_else(|| self.scratch[self.slots[id]].clone(), Clone::clone)
                },
            )
        });
        let storage = node
            .inputs
            .iter()
            .map(|id| self.weight_formats.get(id).copied().unwrap_or_default())
            .collect::<Vec<_>>();
        let outputs = node
            .outputs
            .iter()
            .map(|id| self.scratch[self.slots[id]].clone())
            .collect::<Vec<_>>();
        let dispatches = self.dispatches(
            NodeArgs::lower(node, &self.specs, &storage, pages)?,
            &outputs,
        )?;
        Ok(ForwardNode {
            inputs,
            dispatches,
            state: node.states.first().copied(),
            head,
        })
    }

    /// Metal launch geometry for a lowered node: per token row, either grid work items or
    /// threadgroups of a chosen width for the cooperative kernels.
    fn dispatches(&self, args: NodeArgs, outputs: &[Buffer]) -> Result<Vec<NodeDispatch>> {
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
        };
        let mut next_output = outputs.iter();
        plan.into_iter()
            .map(|(pipeline, words, items, threads)| {
                if threads > self.gpu.max_threads(pipeline) {
                    return Err(Error::unsupported(
                        "Metal threadgroup exceeds the pipeline's thread limit",
                    ));
                }
                let output = if pipeline.writes_state_only() {
                    self.dummy.clone()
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
                Ok(NodeDispatch { dispatch, output })
            })
            .collect()
    }

    pub(super) fn encode_node(
        &self,
        encoder: &metal::ComputeCommandEncoderRef,
        node: &ForwardNode,
        s: &Sequence,
        chunk: Range<usize>,
    ) -> Result<usize> {
        let inputs = node.inputs.each_ref().map(|b| &**b);
        let state = node.state.map_or(&*self.dummy, |id| {
            self.kv_buffers
                .get(&id)
                .map_or_else(|| &*s.tensors[&id], |b| &**b)
        });
        let rows = u32_size(chunk.len())?;
        let span = if node.head {
            RowSpan {
                rows: 1,
                first_row: rows - 1,
                position: u32_size(chunk.start)?,
            }
        } else {
            RowSpan {
                rows,
                first_row: 0,
                position: u32_size(chunk.start)?,
            }
        };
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
                },
                span,
            )?;
        }
        Ok(node.dispatches.len())
    }

    pub(super) fn encode_readout(
        &self,
        command: &metal::CommandBufferRef,
        s: &Sequence,
        chunk: Range<usize>,
        logits: bool,
    ) -> Result<()> {
        let hidden = self
            .graph
            .hidden
            .ok_or_else(|| Error::invariant("compiled hidden"))?;
        let (source_offset, destination_offset, rows) =
            if s.readout == infer_ir::OutputReadout::Full {
                (0, chunk.start * self.model.hidden_size, chunk.len())
            } else {
                ((chunk.len() - 1) * self.model.hidden_size, 0, 1)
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
            MetalDevice::copy(
                command,
                &self.scratch[self.slots[&id]],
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
