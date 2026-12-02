use super::{EncodedOp, MetalBackend, Sequence, u32_size};
use crate::device::MetalDevice;
use crate::device::{Bindings, Dispatch, Pipeline};
use infer_core::{Error, Result};
use infer_ir::{DType, ExecutionProgram, ExecutionTask, StepPlan, TensorNode};
use infer_kernel_api::abi::{INPUT_SLOTS, NodeArgs, PageGeometry, RowSpan};
use infer_models::TensorDtype;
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
            let encoded = self.encode_node(command, prepared, s, chunk.clone(), logits)?;
            if encoded == 0 {
                continue;
            }
            dispatches += encoded;
            if let Some(probes) = &s.probes
                && let Some(layer) = self.layer_outputs.get(&node.id)
            {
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
            .map(|id| match self.weight_formats.get(id) {
                None | Some(TensorDtype::F32) => Ok(DType::F32),
                Some(TensorDtype::BF16) => Ok(DType::Bf16),
                Some(TensorDtype::F16) => Ok(DType::F16),
                Some(_) => Err(Error::unsupported("Metal weight storage format")),
            })
            .collect::<Result<Vec<_>>>()?;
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

    /// Metal launch geometry for a lowered node: work items per token row for each kernel.
    fn dispatches(&self, args: NodeArgs, outputs: &[Buffer]) -> Result<Vec<NodeDispatch>> {
        let groups = |width: u32, group: u32| width / group.max(1);
        let plan: Vec<(Pipeline, Vec<u32>, u32)> = match args {
            NodeArgs::Embedding(a) => vec![(Pipeline::Embedding, a.words().into(), a.width)],
            NodeArgs::Linear(a) => vec![(Pipeline::Linear, a.words().into(), a.outputs)],
            NodeArgs::Norm(a) => vec![(
                Pipeline::Norm,
                a.words().into(),
                groups(a.width, a.head_dim),
            )],
            NodeArgs::Split(parts) => parts
                .iter()
                .map(|part| (Pipeline::Split, part.words().into(), part.width))
                .collect(),
            NodeArgs::Rope(a) => vec![(Pipeline::Rope, a.words().into(), a.width)],
            NodeArgs::Attention { append, attention } => vec![
                (Pipeline::KvAppend, append.words().into(), append.kv_width),
                (
                    Pipeline::Attention,
                    attention.words().into(),
                    attention.query_heads,
                ),
            ],
            NodeArgs::Conv(a) => vec![(Pipeline::Conv, a.words().into(), a.channels)],
            NodeArgs::Delta(a) => vec![(Pipeline::Delta, a.words().into(), a.value_heads)],
            NodeArgs::GatedNorm(a) => {
                vec![(
                    Pipeline::GatedNorm,
                    a.words().into(),
                    groups(a.width, a.head_dim),
                )]
            }
            NodeArgs::Unary(a) => vec![(Pipeline::Unary, a.words().into(), a.width)],
            NodeArgs::Binary(a) => vec![(Pipeline::Binary, a.words().into(), a.width)],
        };
        let mut next_output = outputs.iter();
        plan.into_iter()
            .map(|(pipeline, words, items)| {
                let output = if pipeline.writes_state_only() {
                    self.dummy.clone()
                } else {
                    next_output
                        .next()
                        .cloned()
                        .ok_or_else(|| Error::invariant("dataflow node output"))?
                };
                Ok(NodeDispatch {
                    dispatch: Dispatch::new(pipeline, &words, items as usize)?,
                    output,
                })
            })
            .collect()
    }

    pub(super) fn encode_node(
        &self,
        command: &metal::CommandBufferRef,
        node: &ForwardNode,
        s: &Sequence,
        chunk: Range<usize>,
        compute_logits: bool,
    ) -> Result<usize> {
        if node.head && !compute_logits {
            return Ok(0);
        }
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
                command,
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

    pub(super) fn next_chunk(&self, start: usize, end: usize) -> Range<usize> {
        let maximum = end.min(start.saturating_add(self.config.prefill_chunk_tokens));
        let next = if self.config.prefix_cache_bytes == 0 {
            maximum
        } else {
            maximum
                .min(start.saturating_add(self.config.block_size - start % self.config.block_size))
        };
        start..next
    }
}
