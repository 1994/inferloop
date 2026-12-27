//! One layer-major pass over the token rows of one or more sequences.
//!
//! A pass covers either consecutive rows of one sequence (a prefill or decode chunk) or one new
//! token from each of several sequences (a decode batch). Every node launches once over all rows:
//! kernels read each row's position, token and page-table offset from the row table, and
//! recurrent kernels advance each run through the state its entry of the address table names.
use super::dispatch_policy::RopeLaunch;
use super::forward::{HeadRow, Readout};
use super::hazards::Hazards;
use super::vision::SequenceMedia;
use super::{EncodedOp, MetalBackend};
use crate::device::{Bindings, Bound, Dispatch, MetalDevice, PassTimestamps, Pipeline, RowTables};
use infer_core::{Error, Result};
use infer_executor::greedy_readout;
use infer_ir::{
    BackboneKind, ExecutionProgram, ExecutionTask, OutputReadout, PleNgram, StepPlan, TensorNode,
    TensorOp,
};
use infer_kernel_api::abi::{MediaFeatureArgs, MropeArgs, RopeArgs, RowInfo, RowSpan, RunInfo};
use infer_spi::media::mrope::ROTARY_AXES;
use metal::{Buffer, MTLDispatchType, MTLResourceUsage, ResourceRef};
use std::collections::VecDeque;
use std::mem::take;
use std::{ops::Range, time::Instant};

/// Token positions `chunk` of `task`'s sequence, covered by one pass.
pub(super) struct PassRun<'a> {
    pub task: &'a ExecutionTask,
    /// The task's position in its step, which indexes per-task readout slots.
    pub slot: usize,
    pub chunk: Range<usize>,
}

/// Bytes the step-table arena starts with; it grows to a step's bound when needed.
const INITIAL_TABLE_BYTES: u64 = 64 * 1024;
/// Tables every pass writes besides state addresses (pages, rows, runs); each push may skip up
/// to one 8-byte alignment.
const FIXED_TABLES: usize = 3;
/// Words one 64-bit device address occupies.
const ADDRESS_WORDS: usize = 2;

/// The per-step arena every pass's tables are written into. The executor runs one compute flight
/// at a time, so the arena is rewritten only while no submitted work reads it.
pub(super) struct StepTables {
    buffer: Buffer,
    cursor: usize,
}

impl StepTables {
    pub(super) fn new(gpu: &MetalDevice) -> Result<Self> {
        Ok(Self {
            buffer: gpu.allocate_bytes(INITIAL_TABLE_BYTES)?,
            cursor: 0,
        })
    }

    /// Rewinds the arena for a new step and grows it to hold `words` 32-bit words.
    pub(super) fn reset(&mut self, gpu: &MetalDevice, words: usize) -> Result<()> {
        let bytes = words
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| Error::invalid("step table size overflow"))? as u64;
        if bytes > self.buffer.length() {
            self.buffer = gpu.allocate_bytes(bytes.next_power_of_two())?;
        }
        self.cursor = 0;
        Ok(())
    }

    /// Appends `words` at the next 8-byte boundary; returns their byte offset.
    fn push(&mut self, words: &[u32]) -> Result<u64> {
        self.cursor = self.cursor.next_multiple_of(ADDRESS_WORDS);
        MetalDevice::write_indices_range_idle(&self.buffer, self.cursor, words)?;
        let offset = (self.cursor * size_of::<u32>()) as u64;
        self.cursor += words.len();
        Ok(offset)
    }
}

/// Where one pass's tables live.
pub(super) struct PassTables {
    pub pages: Buffer,
    pub pages_offset: u64,
    pub tables: Buffer,
    pub rows: u64,
    pub runs: u64,
    /// Per node: the byte offset of its runs' state-address table, for recurrent nodes.
    pub states: Vec<Option<u64>>,
    /// State buffers reached only through those addresses.
    pub resident: Vec<Buffer>,
}

impl MetalBackend {
    /// Words of table space a step needs at most: per new token one row entry, one run entry and
    /// one address per recurrent node, with alignment slack per table, plus every task's page
    /// table for a batched pass.
    pub(super) fn table_words(&self, tasks: &[ExecutionTask]) -> Result<usize> {
        let recurrent = self.recurrent_nodes();
        let ple_words = self
            .ple_config()
            .map_or(0, |ple| ple.width() + ADDRESS_WORDS);
        let per_row = RowInfo::WORDS
            + RunInfo::WORDS
            + ADDRESS_WORDS * recurrent
            + ADDRESS_WORDS * (recurrent + FIXED_TABLES)
            + ple_words;
        tasks.iter().try_fold(0usize, |sum, task| {
            let s = self
                .executor
                .arena
                .sequence(task.state)
                .ok_or_else(|| Error::invariant("step task sequence missing"))?;
            let new = task.tokens.len().saturating_sub(s.record.tokens.len());
            new.checked_mul(per_row)
                .and_then(|rows| rows.checked_add(s.table_mirror.len()))
                .and_then(|task_words| sum.checked_add(task_words))
                .ok_or_else(|| Error::invalid("step table size overflow"))
        })
    }

    fn recurrent_nodes(&self) -> usize {
        self.executor
            .graph
            .nodes
            .iter()
            .filter(|node| {
                node.states
                    .first()
                    .is_some_and(|id| self.executor.arena.kv_buffer(*id).is_none())
            })
            .count()
    }

    const fn ple_config(&self) -> Option<&PleNgram> {
        self.executor.model.ple.as_ref()
    }

    /// Stage one pass's PLE n-gram rows into `step_tables`, returning their byte offset.
    fn stage_ple_rows(&mut self, runs: &[PassRun<'_>]) -> Result<Option<u64>> {
        let Some(ple) = self.ple_config().cloned() else {
            return Ok(None);
        };
        let table = self
            .executor
            .backend
            .ple_table
            .as_ref()
            .ok_or_else(|| Error::invalid("PLE capability requires a loaded PLE host table"))?;
        let width = ple.width();
        let total_rows: usize = runs.iter().map(|run| run.chunk.len()).sum();
        let mut floats = take(&mut self.executor.backend.ple_scratch);
        let mut word_buf = take(&mut self.executor.backend.ple_words);
        floats.resize(width, 0.0);
        word_buf.clear();
        word_buf.reserve(total_rows * width);
        let max_prev = ple.ngram_size.saturating_sub(1);
        let mut prev_buf = [0u32; infer_ir::MAX_PLE_NGRAM];
        for run in runs {
            let s = self.sequence(run.task.state)?;
            let committed = s.record.tokens.len();
            let delta = run.task.tokens.delta(committed)?;
            for pos in run.chunk.clone() {
                let tok_at = |idx: usize| -> Result<u32> {
                    if idx < committed {
                        s.record
                            .tokens
                            .get(idx)
                            .copied()
                            .ok_or_else(|| Error::invariant("PLE committed token index"))
                    } else {
                        delta
                            .get(idx - committed)
                            .copied()
                            .ok_or_else(|| Error::invariant("PLE delta token index"))
                    }
                };
                let token = tok_at(pos)?;
                let count = pos.min(max_prev);
                let first = pos - count;
                for (slot, idx) in (first..pos).enumerate() {
                    prev_buf[slot] = tok_at(idx)?;
                }
                table.lookup_token(&ple, token, &prev_buf[..count], &mut floats)?;
                word_buf.extend(floats.iter().map(|v| v.to_bits()));
            }
        }
        let offset = self.executor.backend.step_tables.push(&word_buf)?;
        self.executor.backend.ple_scratch = floats;
        self.executor.backend.ple_words = word_buf;
        Ok(Some(offset))
    }

    /// Writes one pass's row, run, page and state-address tables into the step arena.
    pub(super) fn pass_tables(&mut self, runs: &[PassRun<'_>]) -> Result<PassTables> {
        let single = runs.len() == 1;
        let mut words = take(&mut self.executor.backend.table_scratch);
        let mut bases = Vec::with_capacity(runs.len());
        words.clear();
        for run in runs {
            let s = self.sequence(run.task.state)?;
            bases.push(if single {
                0
            } else {
                super::u32_size(words.len())?
            });
            if !single {
                words.extend_from_slice(&s.table_mirror);
            }
        }
        let (pages, pages_offset) = if single {
            (self.page_table_buffer(runs[0].task.state)?, 0)
        } else {
            (
                self.executor.backend.step_tables.buffer.clone(),
                self.executor.backend.step_tables.push(&words)?,
            )
        };
        words.clear();
        let mut first_row = 0u32;
        let mut run_words = Vec::with_capacity(runs.len() * RunInfo::WORDS);
        for (index, (run, base)) in runs.iter().zip(&bases).enumerate() {
            let s = self.sequence(run.task.state)?;
            let committed = s.record.tokens.len();
            let rotary_offset = self
                .executor
                .backend
                .media_rotary
                .get(&run.task.state)
                .copied();
            push_run_rows(&mut words, run, committed, index, *base, rotary_offset)?;
            let rows = super::u32_size(run.chunk.len())?;
            run_words.extend_from_slice(&RunInfo { first_row, rows }.words());
            first_row += rows;
        }
        let rows = self.executor.backend.step_tables.push(&words)?;
        let runs_offset = self.executor.backend.step_tables.push(&run_words)?;
        let ple_offset = self.stage_ple_rows(runs)?;
        let mut states = Vec::with_capacity(self.executor.graph.nodes.len());
        let mut resident = Vec::new();
        for node in &self.executor.graph.nodes {
            if matches!(node.op, TensorOp::PleEmbed { .. }) {
                states.push(ple_offset);
                continue;
            }
            let Some(id) = node
                .states
                .first()
                .filter(|id| self.executor.arena.kv_buffer(**id).is_none())
            else {
                states.push(None);
                continue;
            };
            words.clear();
            for run in runs {
                let buffer = &self
                    .executor
                    .arena
                    .sequence(run.task.state)
                    .ok_or_else(|| Error::invariant("step task sequence missing"))?
                    .tensors[id];
                // A device address is stored little-endian as two words.
                let address = buffer.raw().gpu_address().to_le_bytes();
                for half in address.as_chunks::<{ size_of::<u32>() }>().0 {
                    words.push(u32::from_le_bytes(*half));
                }
                resident.push(buffer.raw().clone());
            }
            states.push(Some(self.executor.backend.step_tables.push(&words)?));
        }
        self.executor.backend.table_scratch = words;
        Ok(PassTables {
            pages,
            pages_offset,
            tables: self.executor.backend.step_tables.buffer.clone(),
            rows,
            runs: runs_offset,
            states,
            resident,
        })
    }

    /// Encodes one pass; returns the dispatch count. Token rows of a multi-sequence pass are one
    /// per sequence.
    fn logits_requested(&self, runs: &[PassRun<'_>]) -> bool {
        self.executor.graph.logits.is_some()
            && runs.iter().any(|run| {
                run.chunk.end == run.task.tokens.len()
                    && !matches!(
                        run.task.tokens.readout(),
                        OutputReadout::None | OutputReadout::Pooled(_)
                    )
                    || self.executor.backend.config.prefix_cache_bytes > 0
                        && run
                            .chunk
                            .end
                            .is_multiple_of(self.executor.backend.config.block_size)
            })
    }

    pub(super) fn encode_pass(
        &mut self,
        command: &metal::CommandBufferRef,
        program: &ExecutionProgram,
        step: &StepPlan,
        runs: &[PassRun<'_>],
    ) -> Result<usize> {
        self.encode_pass_with_mode(command, program, step, runs, false)
    }

    pub(super) fn encode_pass_all_heads(
        &mut self,
        command: &metal::CommandBufferRef,
        program: &ExecutionProgram,
        step: &StepPlan,
        runs: &[PassRun<'_>],
    ) -> Result<usize> {
        self.encode_pass_with_mode(command, program, step, runs, true)
    }

    fn encode_pass_with_mode(
        &mut self,
        command: &metal::CommandBufferRef,
        program: &ExecutionProgram,
        step: &StepPlan,
        runs: &[PassRun<'_>],
        all_head_rows: bool,
    ) -> Result<usize> {
        let single = runs.len() == 1;
        let encoder_batch = self.executor.model.backbone == BackboneKind::Encoder;
        if !single && !encoder_batch && runs.iter().any(|run| run.chunk.len() != 1) {
            return Err(Error::invariant(
                "a multi-sequence pass covers one row per sequence",
            ));
        }
        let rows = super::u32_size(runs.iter().map(|run| run.chunk.len()).sum())?;
        let run_count = super::u32_size(runs.len())?;
        let logits = self.logits_requested(runs);
        let tables = self.pass_tables(runs)?;
        let probes = single
            .then(|| self.probe_buffer(runs[0].task.state))
            .flatten();
        let mut dispatches = 0;
        let mut pass = NodePasses {
            open: None,
            timed: false,
            hazards: take(&mut self.executor.backend.hazards),
        };
        for (index, ((node, prepared), compiled)) in self
            .executor
            .graph
            .nodes
            .iter()
            .zip(&self.executor.backend.forward_nodes)
            .zip(program.operations.iter())
            .enumerate()
        {
            if prepared.head.is_some() && !logits {
                continue;
            }
            let timestamp_ns = u64::try_from(self.executor.backend.origin.elapsed().as_nanos())
                .unwrap_or(u64::MAX);
            let start = Instant::now();
            let full = RowSpan {
                rows,
                first_row: 0,
                runs: run_count,
            };
            let span = prepared
                .head
                .filter(|_| single && !all_head_rows)
                .map_or(full, |head| RowSpan {
                    rows: 1,
                    first_row: match head {
                        HeadRow::Last => rows - 1,
                        HeadRow::Chained => 0,
                    },
                    runs: 1,
                });
            let override_encoded = if runs.len() == 1
                && self
                    .executor
                    .backend
                    .media_states
                    .contains_key(&runs[0].task.state)
            {
                self.try_encode_media_override(command, &mut pass, node, &tables, span, runs)?
            } else {
                None
            };
            let encoded = if let Some(count) = override_encoded {
                count
            } else {
                let compute = pass.open(
                    command,
                    &tables.resident,
                    self.executor.backend.timer.time_node(index),
                )?;
                self.encode_node(compute, prepared, &tables, index, span, &mut pass.hazards)?
            };
            self.executor.backend.timer.encoded(index, encoded);
            dispatches += encoded;
            self.maybe_inject_embeddings(command, &mut pass, single, node, runs)?;
            self.copy_layer_probe(command, &mut pass, probes.as_ref(), node, runs)?;
            let elapsed_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            record_pass_traces(
                &mut self.executor.backend.traces,
                &mut self.executor.backend.trace_dropped,
                self.executor.backend.config.trace_capacity,
                runs,
                step.id,
                index,
                compiled.kernel,
                prepared.head.is_some(),
                elapsed_ns,
                timestamp_ns,
            );
        }
        pass.close();
        self.executor.backend.hazards = take(&mut pass.hazards);
        self.encode_readouts(command, runs, logits)?;
        Ok(dispatches)
    }

    fn maybe_inject_embeddings(
        &self,
        command: &metal::CommandBufferRef,
        pass: &mut NodePasses<'_>,
        single: bool,
        node: &TensorNode,
        runs: &[PassRun<'_>],
    ) -> Result<()> {
        if single
            && matches!(node.op, TensorOp::Embedding)
            && let Some(media) = self.executor.backend.media_states.get(&runs[0].task.state)
        {
            pass.close();
            let embed_out =
                &self.executor.backend.scratch[self.executor.backend.slots[&node.outputs[0]]];
            media.inject_embeddings(command, runs[0].chunk.clone(), embed_out)?;
        }
        Ok(())
    }

    fn copy_layer_probe(
        &self,
        command: &metal::CommandBufferRef,
        pass: &mut NodePasses<'_>,
        probes: Option<&Buffer>,
        node: &TensorNode,
        runs: &[PassRun<'_>],
    ) -> Result<()> {
        if let Some(probes) = probes
            && let Some(layer) = self.executor.probes.layers().get(&node.id)
        {
            pass.close();
            for (row, position) in runs[0].chunk.clone().enumerate() {
                MetalDevice::copy_range(
                    command,
                    &self.executor.backend.scratch[self.executor.backend.slots[&node.outputs[0]]],
                    row * self.executor.model.hidden_size,
                    probes,
                    (position * self.executor.model.mixers.len() + layer)
                        * self.executor.model.hidden_size,
                    self.executor.model.hidden_size,
                )?;
            }
        }
        Ok(())
    }

    fn try_encode_media_override<'a>(
        &self,
        command: &'a metal::CommandBufferRef,
        pass: &mut NodePasses<'a>,
        node: &TensorNode,
        tables: &PassTables,
        span: RowSpan,
        runs: &[PassRun<'_>],
    ) -> Result<Option<usize>> {
        let Some(media) = self.executor.backend.media_states.get(&runs[0].task.state) else {
            return Ok(None);
        };
        if let TensorOp::MediaFeature { index: level } = node.op
            && self.encode_media_feature(command, pass, media, level, node, tables, span, runs)?
        {
            return Ok(Some(1));
        }
        if let TensorOp::Rope {
            head_dim,
            rotary_dim,
            theta,
            ..
        } = node.op
            && self.encode_mrope_node(
                command,
                pass,
                media,
                (head_dim, rotary_dim, theta),
                node,
                tables,
                span,
                runs,
            )?
        {
            return Ok(Some(1));
        }
        Ok(None)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Encodes one active deepstack MediaFeature residual override with explicit barriers"
    )]
    fn encode_media_feature<'a>(
        &self,
        command: &'a metal::CommandBufferRef,
        pass: &mut NodePasses<'a>,
        media: &SequenceMedia,
        level: usize,
        node: &TensorNode,
        tables: &PassTables,
        span: RowSpan,
        runs: &[PassRun<'_>],
    ) -> Result<bool> {
        pass.close();
        let Some(feat_buf) =
            media.stage_feature(&self.executor.device, command, level, runs[0].chunk.clone())?
        else {
            return Ok(false);
        };
        let width = self.executor.model.hidden_size;
        let args = MediaFeatureArgs {
            width: super::u32_size(width)?,
            active: 1,
            index: super::u32_size(level)?,
        };
        let dispatch = Dispatch::new(Pipeline::MediaFeature, &args.words(), width)?;
        let x = &self.executor.backend.scratch[self.executor.backend.slots[&node.inputs[0]]];
        let out = &self.executor.backend.scratch[self.executor.backend.slots[&node.outputs[0]]];
        let compute = pass.open(command, &tables.resident, None)?;
        self.executor.device.encode(
            compute,
            &dispatch,
            &Bindings {
                inputs: &[x, &feat_buf],
                state: Bound::whole(&self.executor.backend.dummy),
                output: out,
                dummy: &self.executor.backend.dummy,
                tables: pass_row_tables(tables),
            },
            span,
        )?;
        pass.close();
        Ok(true)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Stages the chunk's 3-axis MRoPE coordinates and encodes Pipeline::Mrope"
    )]
    fn encode_mrope_node<'a>(
        &self,
        command: &'a metal::CommandBufferRef,
        pass: &mut NodePasses<'a>,
        media: &SequenceMedia,
        rope: (usize, usize, f64),
        node: &TensorNode,
        tables: &PassTables,
        span: RowSpan,
        runs: &[PassRun<'_>],
    ) -> Result<bool> {
        let (Some(axes), Some(pos3)) = (
            self.executor.backend.mrope_axes.as_ref(),
            media.mrope_positions.as_ref(),
        ) else {
            return Ok(false);
        };
        let (head_dim, rotary_dim, theta) = rope;
        let width = self.executor.specs[&node.outputs[0]].elements()?;
        let args = MropeArgs {
            width: super::u32_size(width)?,
            head_dim: super::u32_size(head_dim)?,
            rotary_dim: super::u32_size(rotary_dim)?,
            theta: narrow_theta(theta),
        };
        let launch = RopeLaunch::select(&RopeArgs {
            width: args.width,
            head_dim: args.head_dim,
            rotary_dim: args.rotary_dim,
            theta: args.theta,
        })?;
        let dispatch = Dispatch::new(Pipeline::Mrope, &args.words(), launch.items as usize)?;
        let x = &self.executor.backend.scratch[self.executor.backend.slots[&node.inputs[0]]];
        let out = &self.executor.backend.scratch[self.executor.backend.slots[&node.outputs[0]]];
        let pos_words = runs[0].chunk.len() * ROTARY_AXES;
        let pos_offset = (runs[0].chunk.start * ROTARY_AXES * size_of::<u32>()) as u64;
        let chunk_pos = self.executor.device.zeros(pos_words)?;
        pass.close();
        let copy = command.new_blit_command_encoder();
        copy.copy_from_buffer(
            pos3,
            pos_offset,
            &chunk_pos,
            0,
            (pos_words * size_of::<u32>()) as u64,
        );
        copy.end_encoding();
        let compute = pass.open(command, &tables.resident, None)?;
        self.executor.device.encode(
            compute,
            &dispatch,
            &Bindings {
                inputs: &[x, &chunk_pos, axes],
                state: Bound::whole(&self.executor.backend.dummy),
                output: out,
                dummy: &self.executor.backend.dummy,
                tables: pass_row_tables(tables),
            },
            span,
        )?;
        pass.close();
        Ok(true)
    }

    /// Reads back each run's rows of the pass, in pass row order.
    fn encode_readouts(
        &self,
        command: &metal::CommandBufferRef,
        runs: &[PassRun<'_>],
        logits: bool,
    ) -> Result<()> {
        let mut row = 0usize;
        for run in runs {
            let s = self.sequence(run.task.state)?;
            let readout = Readout {
                chunk: run.chunk.clone(),
                row,
                logits,
                greedy: (logits && greedy_readout(run.task, s)).then_some(run.slot),
            };
            self.encode_readout(command, s, readout)?;
            row += run.chunk.len();
        }
        Ok(())
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Trace recording groups the encoded node's identity and timing fields"
)]
fn record_pass_traces(
    traces: &mut VecDeque<EncodedOp>,
    trace_dropped: &mut u64,
    trace_capacity: usize,
    runs: &[PassRun<'_>],
    step: infer_core::StepId,
    node: usize,
    kernel: infer_core::KernelId,
    head: bool,
    elapsed_ns: u64,
    timestamp_ns: u64,
) {
    for run in runs {
        if traces.len() == trace_capacity {
            traces.pop_front();
            *trace_dropped += 1;
        }
        traces.push_back(EncodedOp {
            request: run.task.request,
            step,
            state: run.task.state,
            node,
            kernel,
            position: if head {
                run.chunk.end - 1
            } else {
                run.chunk.start
            },
            token_count: if head { 1 } else { run.chunk.len() },
            elapsed_ns,
            timestamp_ns,
        });
    }
}

/// The compute pass the nodes of one graph pass encode into. A timed node gets a pass of its
/// own whose boundaries sample timestamps, so no other node shares its measurement.
struct NodePasses<'a> {
    open: Option<&'a metal::ComputeCommandEncoderRef>,
    timed: bool,
    /// Accesses since the open pass's last barrier; a new pass starts with none.
    hazards: Hazards,
}

impl<'a> NodePasses<'a> {
    /// The pass the next node encodes into: the open one, or a new one when there is none or
    /// either node is timed.
    fn open(
        &mut self,
        command: &'a metal::CommandBufferRef,
        resident: &[Buffer],
        timed: Option<(&PassTimestamps, usize)>,
    ) -> Result<&'a metal::ComputeCommandEncoderRef> {
        if self.timed || timed.is_some() {
            self.close();
        }
        self.timed = timed.is_some();
        match self.open {
            Some(encoder) => Ok(encoder),
            None => Ok(*self.open.insert(open_compute(command, resident, timed)?)),
        }
    }

    /// Ends the open pass, if any.
    fn close(&mut self) {
        if let Some(encoder) = self.open.take() {
            encoder.end_encoding();
        }
        self.timed = false;
        self.hazards.reset();
    }
}

/// Opens a compute pass with the state buffers that kernels reach only by address made resident;
/// a `timed` pass writes its boundary timestamps into that sample buffer slot.
fn open_compute<'a>(
    command: &'a metal::CommandBufferRef,
    resident: &[Buffer],
    timed: Option<(&PassTimestamps, usize)>,
) -> Result<&'a metal::ComputeCommandEncoderRef> {
    let encoder = match timed {
        Some((stamps, slot)) => stamps.open(command, slot)?,
        // Launches overlap unless a barrier orders them (see `hazards`).
        None => command.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent),
    };
    if !resident.is_empty() {
        let resources: Vec<&ResourceRef> = resident.iter().map(|buffer| &***buffer).collect();
        encoder.use_resources(&resources, MTLResourceUsage::Read | MTLResourceUsage::Write);
    }
    Ok(encoder)
}

const fn map_rotary_position(position: usize, offset: Option<(usize, usize)>) -> usize {
    match offset {
        Some((prompt_len, next_rotary)) if position >= prompt_len => {
            next_rotary + (position - prompt_len)
        }
        _ => position,
    }
}

fn push_run_rows(
    words: &mut Vec<u32>,
    run: &PassRun<'_>,
    committed: usize,
    run_index: usize,
    base: u32,
    rotary_offset: Option<(usize, usize)>,
) -> Result<()> {
    let tokens = run
        .task
        .tokens
        .delta(committed)?
        .get(run.chunk.start - committed..run.chunk.end - committed)
        .ok_or_else(|| Error::invariant("pass chunk outside the task's new tokens"))?;
    let run_id = super::u32_size(run_index)?;
    for (position, token) in run.chunk.clone().zip(tokens) {
        let mapped_pos = map_rotary_position(position, rotary_offset);
        words.extend_from_slice(
            &RowInfo {
                position: super::u32_size(mapped_pos)?,
                token: *token,
                pages: base,
                run: run_id,
            }
            .words(),
        );
    }
    Ok(())
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "RoPE kernels compute in F32; the F64 base is rounded once at dispatch"
)]
const fn narrow_theta(theta: f64) -> f32 {
    theta as f32
}

fn pass_row_tables(tables: &PassTables) -> RowTables<'_> {
    RowTables {
        pages: Bound {
            buffer: &tables.pages,
            offset: tables.pages_offset,
        },
        rows: Bound {
            buffer: &tables.tables,
            offset: tables.rows,
        },
        runs: Bound {
            buffer: &tables.tables,
            offset: tables.runs,
        },
    }
}
