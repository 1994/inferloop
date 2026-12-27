//! Multi-token prediction (MTP) draft loading and speculative propose/verify execution on Metal.
use super::block_draft::MetalBlockDraft;
use super::forward::{linear, norm_groups};
use super::loading::{
    BackendAttachments, ResidentWeights, affine_blocks, resident_size, storage_encoding,
    upload_bytes, upload_weight,
};
use super::pass::{PassRun, PassTables};
use super::{MetalBackend, MetalConfig, MetalStepBackend, MetalTicket, u32_size};
use crate::constants::{F32_BYTES, MAX_MTP_DEPTH, MIB, MTP_KV_OFFSET};
use crate::device::{Bindings, Bound, Dispatch, MetalDevice, Pipeline, RowTables};
use infer_core::{Error, ErrorCode, RequestId, Result, StageId, StateId, TensorId};
use infer_executor::{committed_len_after_verify, greedy_readout, unaccepted_tail};
use infer_ir::{
    DataflowGraph, ExecutionInput, ExecutionProgram, ExecutionTask, FeedForward, ModelIr,
    ModelOutput, OutputReadout, StepPlan, TaskOutput, TensorOp, TensorStorage, TokenBuffer,
};
use infer_kernel_api::abi::{LinearArgs, NormArgs, RowSpan, StorageEncoding};
use infer_models::{DeviceWeight, QuantizedPackage, WeightLoadPlan, convert_float_bytes};
use infer_speculation::TargetDecisions;
use infer_spi::DraftHead;
use metal::Buffer;
use objc::rc::autoreleasepool;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::mem::take;
use std::slice::from_ref;

/// Largest weight-upload chunk streamed into a staging buffer when binding draft layers.
const DRAFT_UPLOAD_CHUNK_BYTES: usize = 4 * MIB;
/// Lower bound on auto-sized draft KV cache blocks when `kv_cache_blocks` is unset.
const MIN_DRAFT_KV_BLOCKS: usize = 16;
/// Upper bound on auto-sized draft KV cache blocks when `kv_cache_blocks` is unset.
const MAX_DRAFT_KV_BLOCKS: usize = 2048;
/// Slot index for the embedding norm inside `FusionPlan::norms`.
const EMBED_NORM_SLOT: usize = 0;
/// Slot index for the target-hidden norm inside `FusionPlan::norms`.
const HIDDEN_NORM_SLOT: usize = 1;

/// Device weights and scratch buffers for fusing token embeddings with target hidden states.
struct MtpFusion {
    enorm: Buffer,
    hnorm: Buffer,
    eh_proj: Buffer,
    eh_proj_encoding: StorageEncoding,
    hidden: usize,
    epsilon: f32,
    offset: f32,
    hidden_in: Buffer,
    enorm_out: Buffer,
    hnorm_out: Buffer,
    concat: Buffer,
    weight_bytes: u64,
}

impl MtpFusion {
    fn load(
        gpu: &MetalDevice,
        package: &mut QuantizedPackage,
        model: &ModelIr,
        plan: &DraftHead,
        chunk: usize,
    ) -> Result<Self> {
        let fusion = plan
            .fusion
            .as_ref()
            .ok_or_else(|| Error::unsupported("MTP fusion projection is not declared"))?;
        let hidden = model.hidden_size;
        let fused_width = hidden
            .checked_mul(2)
            .ok_or_else(|| Error::invalid("MTP fusion hidden width overflow"))?;
        let enorm_w = draft_weight(package, &plan.prefix, &fusion.norms[EMBED_NORM_SLOT])?;
        let hnorm_w = draft_weight(package, &plan.prefix, &fusion.norms[HIDDEN_NORM_SLOT])?;
        let proj_w = draft_weight(package, &plan.prefix, &fusion.projection)?;
        if enorm_w.shape() != [hidden]
            || hnorm_w.shape() != [hidden]
            || proj_w.shape() != [hidden, fused_width]
        {
            return Err(Error::invalid("MTP fusion weight shapes"));
        }
        let enorm = upload_f32_weight(gpu, package, &enorm_w, chunk)?;
        let hnorm = upload_f32_weight(gpu, package, &hnorm_w, chunk)?;
        let eh_proj_encoding = storage_encoding(&proj_w, &fusion.projection)?;
        let eh_proj = upload_encoded_weight(gpu, package, &proj_w, chunk)?;
        let weight_bytes = enorm.length() + hnorm.length() + eh_proj.length();
        let hidden_in = gpu.zeros(hidden)?;
        let enorm_out = gpu.zeros(hidden)?;
        let hnorm_out = gpu.zeros(hidden)?;
        let concat = gpu.zeros(fused_width)?;
        Ok(Self {
            enorm,
            hnorm,
            eh_proj,
            eh_proj_encoding,
            hidden,
            epsilon: model.norm_epsilon,
            offset: model.norm_weight_offset,
            hidden_in,
            enorm_out,
            hnorm_out,
            concat,
            weight_bytes,
        })
    }

    fn fresh(&self, gpu: &MetalDevice) -> Result<Self> {
        let fused_width = self
            .hidden
            .checked_mul(2)
            .ok_or_else(|| Error::invalid("MTP fusion hidden width overflow"))?;
        Ok(Self {
            enorm: self.enorm.clone(),
            hnorm: self.hnorm.clone(),
            eh_proj: self.eh_proj.clone(),
            eh_proj_encoding: self.eh_proj_encoding,
            hidden: self.hidden,
            epsilon: self.epsilon,
            offset: self.offset,
            hidden_in: gpu.zeros(self.hidden)?,
            enorm_out: gpu.zeros(self.hidden)?,
            hnorm_out: gpu.zeros(self.hidden)?,
            concat: gpu.zeros(fused_width)?,
            weight_bytes: self.weight_bytes,
        })
    }

    fn encode_fuse(
        &self,
        gpu: &MetalDevice,
        command: &metal::CommandBufferRef,
        embed_in: &Buffer,
        fused_out: &Buffer,
        dummy: &Buffer,
    ) -> Result<()> {
        let hidden_u32 = u32_size(self.hidden)?;
        let fused_u32 = u32_size(
            self.hidden
                .checked_mul(2)
                .ok_or_else(|| Error::invalid("MTP fusion width overflow"))?,
        )?;
        let (norm_g, norm_t) = norm_groups(hidden_u32, hidden_u32);
        let norm_args = NormArgs {
            width: hidden_u32,
            head_dim: hidden_u32,
            epsilon: self.epsilon,
            offset: self.offset,
            encodings: StorageEncoding::pack(&[StorageEncoding::F32, StorageEncoding::F32])?,
        };
        let norm_dispatch =
            Dispatch::grouped(Pipeline::Norm, &norm_args.words(), norm_g as usize, norm_t)?;
        let dummy_bound = Bound::whole(dummy);
        let tables = RowTables {
            pages: dummy_bound,
            rows: dummy_bound,
            runs: dummy_bound,
        };
        let span = RowSpan {
            rows: 1,
            first_row: 0,
            runs: 1,
        };
        let encoder = command.new_compute_command_encoder();
        let e1 = gpu.encode(
            encoder,
            &norm_dispatch,
            &Bindings {
                inputs: &[embed_in, &self.enorm],
                state: dummy_bound,
                output: &self.enorm_out,
                dummy,
                tables,
            },
            span,
        );
        let e2 = gpu.encode(
            encoder,
            &norm_dispatch,
            &Bindings {
                inputs: &[&self.hidden_in, &self.hnorm],
                state: dummy_bound,
                output: &self.hnorm_out,
                dummy,
                tables,
            },
            span,
        );
        encoder.end_encoding();
        e1?;
        e2?;
        MetalDevice::copy_range(command, &self.enorm_out, 0, &self.concat, 0, self.hidden)?;
        MetalDevice::copy_range(
            command,
            &self.hnorm_out,
            0,
            &self.concat,
            self.hidden,
            self.hidden,
        )?;
        let proj_args = LinearArgs {
            inputs: fused_u32,
            outputs: hidden_u32,
            encodings: StorageEncoding::pack(&[StorageEncoding::F32, self.eh_proj_encoding])?,
        };
        let (pipeline, args, groups, threads) = linear(proj_args)?;
        let proj_dispatch = if threads > 0 {
            Dispatch::grouped(pipeline, &args, groups as usize, threads)?
        } else {
            Dispatch::new(pipeline, &args, groups as usize)?
        };
        let encoder = command.new_compute_command_encoder();
        let result = gpu.encode(
            encoder,
            &proj_dispatch,
            &Bindings {
                inputs: &[&self.concat, &self.eh_proj],
                state: dummy_bound,
                output: fused_out,
                dummy,
                tables,
            },
            span,
        );
        encoder.end_encoding();
        result
    }
}

/// Resident 1-layer multi-token prediction draft head executing on the same Metal queue.
pub(super) struct MetalMtpDraft {
    depth: usize,
    draft: MetalBackend,
    fusion: MtpFusion,
    resident_bytes: u64,
}

impl MetalMtpDraft {
    pub(super) fn load(
        gpu: &MetalDevice,
        package: &mut QuantizedPackage,
        target_model: &ModelIr,
        target_graph: &DataflowGraph,
        target_weights: &ResidentWeights,
        config: &MetalConfig,
    ) -> Result<Option<Self>> {
        if config.mtp_depth == 0 {
            return Ok(None);
        }
        if config.mtp_depth > MAX_MTP_DEPTH {
            return Err(Error::unsupported(format!(
                "Metal MTP depth {} exceeds maximum {MAX_MTP_DEPTH}",
                config.mtp_depth
            )));
        }
        if matches!(target_model.feed_forward, FeedForward::Moe { .. }) {
            return Err(Error::unsupported(
                "MoE MTP draft execution is not supported on Metal",
            ));
        }
        let plan = package
            .imported
            .speculation
            .clone()
            .ok_or_else(|| Error::unsupported("MTP draft head is not declared"))?;
        if plan.layers != 1 {
            return Err(Error::unsupported("MTP requires exactly one draft layer"));
        }
        let chunk = config.upload_staging_bytes.min(DRAFT_UPLOAD_CHUNK_BYTES);
        let fusion = MtpFusion::load(gpu, package, target_model, &plan, chunk)?;
        let (draft_model, draft_graph) = package.provider.draft_graph(target_model)?;
        if !matches!(
            draft_graph.nodes.first().map(|n| &n.op),
            Some(TensorOp::Embedding)
        ) {
            return Err(Error::unsupported(
                "MTP draft graph must start with Embedding",
            ));
        }
        let draft_weights = load_draft_weights(
            gpu,
            package,
            &plan,
            target_graph,
            target_weights,
            &draft_graph,
            chunk,
        )?;
        let draft_blocks = config.kv_cache_blocks.unwrap_or_else(|| {
            target_model
                .max_sequence
                .div_ceil(config.block_size)
                .clamp(MIN_DRAFT_KV_BLOCKS, MAX_DRAFT_KV_BLOCKS)
        });
        let draft_config = MetalConfig {
            prefill_chunk_tokens: 1,
            explicit_prefill_chunk: true,
            prefix_cache_bytes: 0,
            probe_bytes: 0,
            kv_cache_blocks: Some(draft_blocks),
            mtp_depth: 0,
            ..config.clone()
        };
        let draft = MetalBackend::assemble(
            draft_model,
            draft_graph,
            gpu.clone(),
            draft_weights,
            draft_config,
            BackendAttachments::default(),
        )?;
        let resident_bytes = fusion
            .weight_bytes
            .saturating_add(draft.executor.backend.scratch_bytes)
            .saturating_add(
                draft.executor.arena.kv_block_bytes() * draft.executor.arena.kv_capacity() as u64,
            );
        Ok(Some(Self {
            depth: config.mtp_depth,
            draft,
            fusion,
            resident_bytes,
        }))
    }

    pub(super) const fn depth(&self) -> usize {
        self.depth
    }

    pub(super) const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub(super) fn fresh(&self) -> Result<Self> {
        let draft = self.draft.fresh()?;
        let fusion = self.fusion.fresh(&draft.executor.device)?;
        Ok(Self {
            depth: self.depth,
            draft,
            fusion,
            resident_bytes: self.resident_bytes,
        })
    }

    pub(super) fn reserve_state(&mut self, id: StateId, capacity: usize) -> Result<()> {
        let seq = self.draft.executor.arena.empty(
            &self.draft.executor.device,
            capacity,
            OutputReadout::Logits,
        )?;
        self.draft.executor.arena.insert_sequence(id, seq)
    }

    pub(super) fn reset_state(&mut self, id: StateId) -> Result<()> {
        self.draft
            .executor
            .arena
            .reset(&self.draft.executor.device, id)
    }

    pub(super) fn release_state(&mut self, id: StateId) -> Result<()> {
        self.draft.executor.arena.release_sequence(id)
    }

    pub(super) fn fork_state(
        &mut self,
        source: StateId,
        target: StateId,
        capacity: usize,
    ) -> Result<()> {
        self.draft.executor.arena.fork_sequence(
            &self.draft.executor.device,
            source,
            target,
            capacity,
        )
    }

    pub(super) fn truncate_kv(&mut self, state: StateId, draft_len: usize) -> Result<()> {
        self.draft.executor.arena.truncate_sequence_kv(
            &self.draft.executor.device,
            state,
            draft_len,
        )
    }

    /// Run one draft step at `kv_pos`, fusing `token` embedding with `prev_hidden`.
    fn step_one(
        &mut self,
        state: StateId,
        token: u32,
        kv_pos: usize,
        prev_hidden: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let hidden_width = self.draft.executor.model.embedding_width();
        let vocab_size = self.draft.executor.model.vocab_size;
        if prev_hidden.len() != hidden_width {
            return Err(Error::invalid("MTP hidden width mismatch"));
        }
        self.draft.executor.arena.truncate_sequence_kv(
            &self.draft.executor.device,
            state,
            kv_pos,
        )?;
        let task = decode_task(RequestId::ONE, state, token, kv_pos);
        let (hidden_buf, logits_buf) = autoreleasepool(|| -> Result<(Buffer, Buffer)> {
            let command = self
                .draft
                .executor
                .device
                .queue
                .new_command_buffer()
                .to_owned();
            self.draft.grow_pages(state, kv_pos + 1, &command)?;
            MetalDevice::write_idle(&self.fusion.hidden_in, 0, prev_hidden)?;
            let run = PassRun {
                task: &task,
                slot: 0,
                chunk: kv_pos..kv_pos + 1,
            };
            let words = self.draft.table_words(from_ref(&task))?;
            self.draft
                .executor
                .backend
                .step_tables
                .reset(&self.draft.executor.device, words)?;
            let tables = self.draft.pass_tables(&[run])?;
            self.encode_draft_body(&command, &tables, state, hidden_width, vocab_size)
        })?;
        if let Some(seq) = self.draft.executor.arena.sequence_mut(state) {
            seq.record.tokens.push(token);
        }
        let hidden = read_f32(&hidden_buf, hidden_width)?;
        let logits = read_f32(&logits_buf, vocab_size)?;
        Ok((hidden, logits))
    }

    fn encode_draft_body(
        &mut self,
        command: &metal::CommandBufferRef,
        tables: &PassTables,
        state: StateId,
        hidden_width: usize,
        vocab_size: usize,
    ) -> Result<(Buffer, Buffer)> {
        let span = RowSpan {
            rows: 1,
            first_row: 0,
            runs: 1,
        };
        let mut hazards = take(&mut self.draft.executor.backend.hazards);
        hazards.reset();
        let encoder = command.new_compute_command_encoder();
        let r0 = self.draft.encode_node(
            encoder,
            &self.draft.executor.backend.forward_nodes[0],
            tables,
            0,
            span,
            &mut hazards,
        );
        encoder.end_encoding();
        r0?;
        let embed_id = self.draft.executor.graph.nodes[0].outputs[0];
        let embed_buf =
            &self.draft.executor.backend.scratch[self.draft.executor.backend.slots[&embed_id]];
        self.fusion.encode_fuse(
            &self.draft.executor.device,
            command,
            embed_buf,
            embed_buf,
            &self.draft.executor.backend.dummy,
        )?;
        hazards.reset();
        let encoder = command.new_compute_command_encoder();
        let mut rest_err = Ok(());
        for (index, node) in self
            .draft
            .executor
            .backend
            .forward_nodes
            .iter()
            .enumerate()
            .skip(1)
        {
            if let Err(error) =
                self.draft
                    .encode_node(encoder, node, tables, index, span, &mut hazards)
            {
                rest_err = Err(error);
                break;
            }
        }
        encoder.end_encoding();
        self.draft.executor.backend.hazards = hazards;
        rest_err?;
        let hidden_id = self
            .draft
            .executor
            .graph
            .hidden
            .ok_or_else(|| Error::invariant("draft hidden output missing"))?;
        let logits_id = self
            .draft
            .executor
            .graph
            .logits
            .ok_or_else(|| Error::invariant("draft logits output missing"))?;
        let seq = self.draft.sequence(state)?;
        let hidden_dst = seq.hidden.raw().clone();
        let logits_dst = seq.logits.raw().clone();
        MetalDevice::copy_range(
            command,
            &self.draft.executor.backend.scratch[self.draft.executor.backend.slots[&hidden_id]],
            0,
            &hidden_dst,
            0,
            hidden_width,
        )?;
        MetalDevice::copy_range(
            command,
            &self.draft.executor.backend.scratch[self.draft.executor.backend.slots[&logits_id]],
            0,
            &logits_dst,
            0,
            vocab_size,
        )?;
        command.commit();
        command.wait_until_completed();
        if command.status() == metal::MTLCommandBufferStatus::Error {
            return Err(Error::new(
                ErrorCode::Backend,
                "Metal MTP draft command buffer failed",
            ));
        }
        Ok((hidden_dst, logits_dst))
    }
}

fn draft_weight(package: &QuantizedPackage, prefix: &str, slot: &str) -> Result<DeviceWeight> {
    package
        .mtp
        .get(&format!("{prefix}{slot}"))
        .cloned()
        .ok_or_else(|| Error::invalid(format!("missing MTP binding {prefix}{slot}")))
}

pub(super) fn upload_f32_weight(
    gpu: &MetalDevice,
    package: &mut QuantizedPackage,
    weight: &DeviceWeight,
    chunk: usize,
) -> Result<Buffer> {
    let data = weight.data();
    let raw = package.read(data, u64::MAX)?;
    let converted = convert_float_bytes(&raw, data.dtype)?;
    let mut digest = Sha256::new();
    upload_bytes(gpu, &converted, chunk, &mut digest)
}

pub(super) fn upload_encoded_weight(
    gpu: &MetalDevice,
    package: &mut QuantizedPackage,
    weight: &DeviceWeight,
    chunk: usize,
) -> Result<Buffer> {
    let mut digest = Sha256::new();
    if let DeviceWeight::MlxAffine { format, .. } = weight {
        let blocks = affine_blocks(package, weight, *format)?;
        return upload_bytes(gpu, &blocks, chunk, &mut digest);
    }
    let mut plan = WeightLoadPlan {
        tensors: Vec::new(),
        source_bytes: 0,
        resident_bytes: 0,
        staging_bytes: 0,
        chunk_bytes: chunk,
    };
    upload_weight(gpu, package, weight.data(), chunk, &mut digest, &mut plan)
}

pub(super) fn target_weight_id(graph: &DataflowGraph, slot: &str) -> Result<TensorId> {
    graph
        .tensors
        .iter()
        .find_map(|spec| match &spec.storage {
            TensorStorage::Weight { slot: name } if name == slot => Some(spec.id),
            _ => None,
        })
        .ok_or_else(|| Error::invalid(format!("missing target weight slot {slot}")))
}

fn upload_f32_weight_with_offset(
    gpu: &MetalDevice,
    package: &mut QuantizedPackage,
    weight: &DeviceWeight,
    chunk: usize,
    offset: f32,
) -> Result<Buffer> {
    let data = weight.data();
    let raw = package.read(data, u64::MAX)?;
    let converted = convert_float_bytes(&raw, data.dtype)?;
    let mut digest = Sha256::new();
    if offset == 0.0 {
        return upload_bytes(gpu, &converted, chunk, &mut digest);
    }
    let shifted: Vec<u8> = converted
        .as_chunks::<{ F32_BYTES }>()
        .0
        .iter()
        .flat_map(|bytes| (f32::from_le_bytes(*bytes) + offset).to_le_bytes())
        .collect();
    upload_bytes(gpu, &shifted, chunk, &mut digest)
}

fn load_draft_weights(
    gpu: &MetalDevice,
    package: &mut QuantizedPackage,
    plan: &DraftHead,
    target_graph: &DataflowGraph,
    target_weights: &ResidentWeights,
    draft_graph: &DataflowGraph,
    chunk: usize,
) -> Result<ResidentWeights> {
    let grouped_norm_offsets: BTreeMap<TensorId, f32> = draft_graph
        .nodes
        .iter()
        .filter_map(|node| match node.op {
            TensorOp::GroupedRmsNorm { offset, .. } if offset != 0.0 => {
                node.inputs.get(1).map(|&id| (id, offset))
            }
            _ => None,
        })
        .collect();
    let mut buffers = BTreeMap::new();
    let mut formats = BTreeMap::new();
    let mut own_bytes = 0u64;
    for spec in &draft_graph.tensors {
        let TensorStorage::Weight { slot } = &spec.storage else {
            continue;
        };
        if matches!(slot.as_str(), "embed_tokens.weight" | "lm_head.weight") {
            let tid = target_weight_id(target_graph, slot)?;
            let buf = target_weights
                .buffers
                .get(&tid)
                .ok_or_else(|| Error::invalid(format!("missing target buffer for {slot}")))?
                .clone();
            let enc = target_weights
                .formats
                .get(&tid)
                .copied()
                .ok_or_else(|| Error::invalid(format!("missing target format for {slot}")))?;
            buffers.insert(spec.id, buf);
            formats.insert(spec.id, enc);
            continue;
        }
        let weight = draft_weight(package, &plan.prefix, slot)?;
        if weight.shape() != spec.shape {
            return Err(Error::invalid(format!(
                "MTP weight shape mismatch for {slot}"
            )));
        }
        let (buffer, encoding, res_bytes) =
            if let Some(&offset) = grouped_norm_offsets.get(&spec.id) {
                let buf = upload_f32_weight_with_offset(gpu, package, &weight, chunk, offset)?;
                let len = buf.length();
                (buf, StorageEncoding::F32, len)
            } else {
                let enc = storage_encoding(&weight, slot)?;
                let buf = upload_encoded_weight(gpu, package, &weight, chunk)?;
                (buf, enc, resident_size(&weight)?)
            };
        own_bytes = own_bytes
            .checked_add(res_bytes)
            .ok_or_else(|| Error::invalid("MTP draft size overflow"))?;
        buffers.insert(spec.id, buffer);
        formats.insert(spec.id, encoding);
    }
    Ok(ResidentWeights {
        buffers,
        formats,
        expert_scales: BTreeMap::new(),
        plan: WeightLoadPlan {
            tensors: Vec::new(),
            source_bytes: own_bytes,
            resident_bytes: own_bytes,
            staging_bytes: 0,
            chunk_bytes: chunk,
        },
        identity: format!("{}-mtp", target_weights.identity),
    })
}

pub(super) fn read_f32(buffer: &Buffer, count: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0_f32; count];
    MetalDevice::read_into_idle(buffer, 0, &mut out)?;
    Ok(out)
}

struct RawTargetOutput {
    hidden: Vec<Vec<f32>>,
    logits: Vec<Vec<f32>>,
    dispatches: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FeatureAction {
    None,
    Ingest,
    CopyVerified,
}

const fn decode_task(
    request: RequestId,
    state: StateId,
    token: u32,
    position: usize,
) -> ExecutionTask {
    ExecutionTask {
        plain_greedy: false,
        publish_prefix: None,
        request,
        state,
        tokens: ExecutionInput::Decode { token, position },
        sampling: None,
        generated_tokens: 0,
        media: None,
        stage: StageId::ONE,
    }
}

fn argmax_token(logits: &[f32]) -> Result<u32> {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::new(
                ErrorCode::InvalidInput,
                "non-finite logit in Metal greedy readout",
            ));
        }
        if value > best_val {
            best_val = value;
            best_idx = idx;
        }
    }
    u32::try_from(best_idx).map_err(|_| Error::invalid("token index overflow"))
}

impl MetalStepBackend {
    /// Draft tokens proposed per decode step; zero without a loaded draft.
    pub(super) fn draft_depth(&self) -> usize {
        self.mtp
            .as_deref()
            .map(MetalMtpDraft::depth)
            .or_else(|| self.block_draft.as_deref().map(MetalBlockDraft::depth))
            .unwrap_or(0)
    }
}

impl MetalBackend {
    pub(super) fn submit_speculative(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        tasks: &[ExecutionTask],
    ) -> Result<MetalTicket> {
        let active_sequences = tasks.len();
        let mut outputs = Vec::with_capacity(tasks.len());
        let mut states = Vec::with_capacity(tasks.len());
        let mut total_tokens = 0u64;
        let mut total_dispatches = 0usize;
        for task in tasks {
            let (output, tokens, dispatches) =
                self.execute_speculative_task(program, step, task, active_sequences)?;
            outputs.push(TaskOutput {
                request: task.request,
                output,
            });
            states.push(task.state);
            total_tokens += tokens as u64;
            total_dispatches += dispatches;
        }
        let command = self.executor.device.queue.new_command_buffer().to_owned();
        let fence = self.executor.device.commit_command(command, None);
        let ticket = self.executor.flight.commit_ready(
            step.id,
            states,
            total_tokens,
            total_dispatches,
            outputs,
            fence,
        )?;
        Ok(MetalTicket(ticket))
    }

    fn execute_speculative_task(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        task: &ExecutionTask,
        active_sequences: usize,
    ) -> Result<(ModelOutput, usize, usize)> {
        let (committed_len, capacity, candidates) = {
            let seq = self
                .executor
                .arena
                .sequence_mut(task.state)
                .ok_or_else(|| Error::invariant("speculative sequence missing"))?;
            let committed_len = seq.record.tokens.len();
            let capacity = seq.record.capacity;
            let candidates = seq.speculation.as_mut().map_or(0, |spec| {
                spec.draft_candidates(task, committed_len, capacity, active_sequences)
            });
            (committed_len, capacity, candidates)
        };
        let _ = capacity;
        if candidates == 0 {
            return self.execute_plain_with_prime(program, step, task);
        }
        if let Some(draft) = self.executor.backend.block_draft.as_deref() {
            let need = draft.depth();
            let synced = draft.context_len(task.state) == committed_len;
            if candidates < need || !synced {
                return self.execute_plain_with_prime(program, step, task);
            }
            return self.execute_block_draft_decode(program, step, task, committed_len);
        }
        self.execute_speculative_decode(program, step, task, candidates, committed_len)
    }

    fn execute_plain_with_prime(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        task: &ExecutionTask,
    ) -> Result<(ModelOutput, usize, usize)> {
        let (start, end, new_tokens) = {
            let seq = self.sequence(task.state)?;
            let start = seq.record.tokens.len();
            let delta = task.tokens.delta(start)?.to_vec();
            (start, task.tokens.len(), delta)
        };
        let block_synced = self
            .executor
            .backend
            .block_draft
            .as_deref()
            .is_some_and(|draft| draft.context_len(task.state) == start);
        let feature_action = if block_synced {
            FeatureAction::Ingest
        } else {
            FeatureAction::None
        };
        let RawTargetOutput {
            hidden: hidden_rows,
            logits: logit_rows,
            dispatches,
        } = self.run_target_raw(program, step, task, start, end, false, feature_action)?;
        let hidden_width = self.executor.model.embedding_width();
        let (prev_hidden, draft_synced, want_greedy, readout) = {
            let seq = self
                .executor
                .arena
                .sequence_mut(task.state)
                .ok_or_else(|| Error::invariant("sequence missing"))?;
            let (prev, draft_pos) = seq.speculation.as_ref().map_or_else(
                || (Vec::new(), 0),
                |spec| (spec.last_hidden().to_vec(), spec.draft_position()),
            );
            let synced = start == 0 || (draft_pos == start && prev.len() == hidden_width);
            task.tokens.commit(&mut seq.record.tokens)?;
            seq.pending_prefix = None;
            let want_greedy = self.executor.graph.logits.is_some() && greedy_readout(task, seq);
            (prev, synced, want_greedy, task.tokens.readout())
        };
        if block_synced
            && let Some(seq) = self.executor.arena.sequence_mut(task.state)
            && let Some(spec) = seq.speculation.as_mut()
        {
            spec.set_draft_position(end);
        }
        // Prime MTP only when the draft cursor matches `start`; prefix-hit sequences fall back to
        // plain target execution instead of failing on a missing previous hidden state.
        if !block_synced && draft_synced {
            if let Some(mtp) = self.executor.backend.mtp.as_mut() {
                for pos in start.max(MTP_KV_OFFSET)..end {
                    let token = new_tokens[pos - start];
                    let h = if pos == start {
                        &prev_hidden
                    } else {
                        &hidden_rows[pos - 1 - start]
                    };
                    let _ = mtp.step_one(task.state, token, pos - MTP_KV_OFFSET, h)?;
                }
            }
            if let Some(seq) = self.executor.arena.sequence_mut(task.state)
                && let Some(spec) = seq.speculation.as_mut()
                && let Some(last_h) = hidden_rows.last()
            {
                spec.set_draft_position(end);
                spec.set_last_hidden(last_h.clone());
            }
        }
        let has_logits = matches!(readout, OutputReadout::Logits | OutputReadout::Full)
            && !logit_rows.is_empty();
        let (next_token, logits) = if has_logits && want_greedy {
            (
                Some(argmax_token(&logit_rows[logit_rows.len() - 1])?),
                Vec::new(),
            )
        } else if has_logits {
            (None, logit_rows[logit_rows.len() - 1].clone())
        } else {
            (None, Vec::new())
        };
        let hidden = match readout {
            OutputReadout::Full => hidden_rows,
            OutputReadout::Pooled(_) => hidden_rows
                .last()
                .map_or_else(Vec::new, |last| vec![last.clone()]),
            OutputReadout::Logits | OutputReadout::None => Vec::new(),
        };
        Ok((
            ModelOutput {
                next_token,
                logits,
                hidden,
                tokens: Vec::new(),
                audio_pcm24k: Vec::new(),
            },
            end - start,
            dispatches,
        ))
    }

    fn execute_speculative_decode(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        task: &ExecutionTask,
        candidates: usize,
        committed_len: usize,
    ) -> Result<(ModelOutput, usize, usize)> {
        let ExecutionInput::Decode { token, .. } = task.tokens else {
            return Err(Error::invariant("speculative decode task expected"));
        };
        let (chain, draft_dispatches) =
            self.propose_chain(task, token, committed_len, candidates)?;
        let snapshot = self.snapshot_recurrent(task.state)?;
        let verify_tokens = {
            let seq = self.sequence(task.state)?;
            let mut tokens = Vec::with_capacity(seq.record.tokens.len() + chain.len());
            tokens.extend_from_slice(&seq.record.tokens);
            tokens.extend_from_slice(&chain);
            tokens
        };
        let verify_buf = TokenBuffer::from(verify_tokens);
        let verify_task = ExecutionTask {
            plain_greedy: task.plain_greedy,
            publish_prefix: None,
            request: task.request,
            state: task.state,
            tokens: ExecutionInput::Prefill {
                span: verify_buf.span(committed_len..verify_buf.len())?,
                readout: OutputReadout::Logits,
            },
            sampling: task.sampling.clone(),
            generated_tokens: task.generated_tokens,
            media: None,
            stage: StageId::ONE,
        };
        let RawTargetOutput {
            hidden: verify_hidden,
            logits: verify_logits,
            dispatches: verify_dispatches,
        } = self.run_target_raw(
            program,
            step,
            &verify_task,
            committed_len,
            committed_len + chain.len(),
            true,
            FeatureAction::None,
        )?;
        let (verdict, new_committed) = {
            let seq = self
                .executor
                .arena
                .sequence_mut(task.state)
                .ok_or_else(|| Error::invariant("speculative sequence missing"))?;
            let spec = seq
                .speculation
                .as_mut()
                .ok_or_else(|| Error::invariant("speculation session missing"))?;
            let verdict = spec.settle(
                task,
                &mut seq.record.tokens,
                &chain,
                TargetDecisions::Host,
                |idx| &verify_logits[idx],
            )?;
            let new_committed = committed_len_after_verify(committed_len, verdict.accepted.len());
            (verdict, new_committed)
        };
        let rollback = unaccepted_tail(chain.len(), verdict.accepted.len());
        let extra_dispatches = self.rollback_and_refresh_draft(
            program,
            step,
            &verify_task,
            &chain,
            &verdict.accepted,
            &verify_hidden,
            &snapshot,
            committed_len,
            new_committed,
            rollback,
        )?;
        let next_lane = verdict.next_lane();
        if let Some(seq) = self.executor.arena.sequence_mut(task.state)
            && let Some(spec) = seq.speculation.as_mut()
        {
            spec.set_draft_position(new_committed);
            spec.set_last_hidden(verify_hidden[next_lane].clone());
        }
        let logits = if verdict.next_token.is_some() {
            Vec::new()
        } else {
            verify_logits[next_lane].clone()
        };
        let committed_tokens = 1 + verdict.accepted.len();
        Ok((
            ModelOutput {
                next_token: verdict.next_token,
                logits,
                hidden: Vec::new(),
                tokens: verdict.accepted,
                audio_pcm24k: Vec::new(),
            },
            committed_tokens,
            draft_dispatches + verify_dispatches + extra_dispatches,
        ))
    }

    fn build_verify_task(
        &self,
        task: &ExecutionTask,
        chain: &[u32],
        committed_len: usize,
    ) -> Result<(TokenBuffer, ExecutionTask)> {
        let seq = self.sequence(task.state)?;
        let mut tokens = Vec::with_capacity(seq.record.tokens.len() + chain.len());
        tokens.extend_from_slice(&seq.record.tokens);
        tokens.extend_from_slice(chain);
        let buf = TokenBuffer::from(tokens);
        let verify_task = ExecutionTask {
            plain_greedy: task.plain_greedy,
            publish_prefix: None,
            request: task.request,
            state: task.state,
            tokens: ExecutionInput::Prefill {
                span: buf.span(committed_len..buf.len())?,
                readout: OutputReadout::Logits,
            },
            sampling: task.sampling.clone(),
            generated_tokens: task.generated_tokens,
            media: None,
            stage: StageId::ONE,
        };
        Ok((buf, verify_task))
    }

    fn execute_block_draft_decode(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        task: &ExecutionTask,
        committed_len: usize,
    ) -> Result<(ModelOutput, usize, usize)> {
        let ExecutionInput::Decode { token, .. } = task.tokens else {
            return Err(Error::invariant("speculative decode task expected"));
        };
        let chain = {
            let gpu = &self.executor.device;
            let backend = &self.executor.backend;
            let draft = backend
                .block_draft
                .as_deref()
                .ok_or_else(|| Error::invariant("block draft missing"))?;
            draft.propose(gpu, &backend.dummy, task.state, token, committed_len)?
        };
        let snapshot = self.snapshot_recurrent(task.state)?;
        let (_verify_buf, verify_task) = self.build_verify_task(task, &chain, committed_len)?;
        let RawTargetOutput {
            logits: verify_logits,
            dispatches: verify_dispatches,
            ..
        } = self.run_target_raw(
            program,
            step,
            &verify_task,
            committed_len,
            committed_len + chain.len(),
            true,
            FeatureAction::CopyVerified,
        )?;
        let (verdict, new_committed) = {
            let seq = self
                .executor
                .arena
                .sequence_mut(task.state)
                .ok_or_else(|| Error::invariant("speculative sequence missing"))?;
            let spec = seq
                .speculation
                .as_mut()
                .ok_or_else(|| Error::invariant("speculation session missing"))?;
            let verdict = spec.settle(
                task,
                &mut seq.record.tokens,
                &chain,
                TargetDecisions::Host,
                |idx| &verify_logits[idx],
            )?;
            let new_committed = committed_len_after_verify(committed_len, verdict.accepted.len());
            (verdict, new_committed)
        };
        let rollback = unaccepted_tail(chain.len(), verdict.accepted.len());
        let extra_dispatches = self.rollback_target_only(
            program,
            step,
            &verify_task,
            &chain,
            &verdict.accepted,
            &snapshot,
            committed_len,
            new_committed,
            rollback,
        )?;
        let accepted_rows = 1 + verdict.accepted.len();
        self.ingest_verified_block(task.state, committed_len, accepted_rows)?;
        if let Some(seq) = self.executor.arena.sequence_mut(task.state)
            && let Some(spec) = seq.speculation.as_mut()
        {
            spec.set_draft_position(new_committed);
        }
        let next_lane = verdict.next_lane();
        let logits = if verdict.next_token.is_some() {
            Vec::new()
        } else {
            verify_logits[next_lane].clone()
        };
        Ok((
            ModelOutput {
                next_token: verdict.next_token,
                logits,
                hidden: Vec::new(),
                tokens: verdict.accepted,
                audio_pcm24k: Vec::new(),
            },
            accepted_rows,
            1 + verify_dispatches + extra_dispatches,
        ))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Rollback coordinates target KV truncation and optional recurrent replay"
    )]
    fn rollback_target_only(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        verify_task: &ExecutionTask,
        chain: &[u32],
        accepted: &[u32],
        snapshot: &[(TensorId, Vec<u8>)],
        committed_len: usize,
        new_committed: usize,
        rollback: usize,
    ) -> Result<usize> {
        let state = verify_task.state;
        if rollback > 0 && !snapshot.is_empty() {
            self.executor.arena.truncate_sequence_kv(
                &self.executor.device,
                state,
                committed_len,
            )?;
            self.restore_recurrent(state, snapshot)?;
            let replay_slice = &chain[..=accepted.len()];
            let replay_tokens = {
                let seq = self.sequence(state)?;
                let mut tokens = Vec::with_capacity(seq.record.tokens.len() + replay_slice.len());
                tokens.extend_from_slice(&seq.record.tokens);
                tokens.extend_from_slice(replay_slice);
                tokens
            };
            let replay_buf = TokenBuffer::from(replay_tokens);
            let replay_task = ExecutionTask {
                tokens: ExecutionInput::Prefill {
                    span: replay_buf.span(committed_len..replay_buf.len())?,
                    readout: OutputReadout::None,
                },
                ..verify_task.clone()
            };
            let dispatches = self
                .run_target_raw(
                    program,
                    step,
                    &replay_task,
                    committed_len,
                    new_committed,
                    false,
                    FeatureAction::None,
                )?
                .dispatches;
            let seq = self
                .executor
                .arena
                .sequence_mut(state)
                .ok_or_else(|| Error::invariant("speculative sequence missing after replay"))?;
            seq.record.tokens.extend_from_slice(replay_slice);
            Ok(dispatches)
        } else {
            self.executor.arena.truncate_sequence_kv(
                &self.executor.device,
                state,
                new_committed,
            )?;
            Ok(0)
        }
    }

    fn ingest_verified_block(
        &mut self,
        state: StateId,
        start_pos: usize,
        rows: usize,
    ) -> Result<()> {
        let gpu = &self.executor.device;
        let command = gpu.queue.new_command_buffer().to_owned();
        let backend = &mut self.executor.backend;
        let draft = backend
            .block_draft
            .as_mut()
            .ok_or_else(|| Error::invariant("block draft missing"))?;
        let features = draft.verified_features().clone();
        draft.encode_ingest(
            gpu,
            &command,
            &backend.dummy,
            state,
            &features,
            (start_pos, rows),
        )?;
        command.commit();
        command.wait_until_completed();
        if command.status() == metal::MTLCommandBufferStatus::Error {
            return Err(Error::new(
                ErrorCode::Backend,
                "Metal block-draft verified ingest failed",
            ));
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Rollback coordinates target replay, draft KV refresh, and position bounds"
    )]
    fn rollback_and_refresh_draft(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        verify_task: &ExecutionTask,
        chain: &[u32],
        accepted: &[u32],
        verify_hidden: &[Vec<f32>],
        snapshot: &[(TensorId, Vec<u8>)],
        committed_len: usize,
        new_committed: usize,
        rollback: usize,
    ) -> Result<usize> {
        let state = verify_task.state;
        let extra_dispatches = if rollback > 0 && !snapshot.is_empty() {
            self.executor.arena.truncate_sequence_kv(
                &self.executor.device,
                state,
                committed_len,
            )?;
            self.restore_recurrent(state, snapshot)?;
            let replay_slice = &chain[..=accepted.len()];
            let replay_tokens = {
                let seq = self.sequence(state)?;
                let mut tokens = Vec::with_capacity(seq.record.tokens.len() + replay_slice.len());
                tokens.extend_from_slice(&seq.record.tokens);
                tokens.extend_from_slice(replay_slice);
                tokens
            };
            let replay_buf = TokenBuffer::from(replay_tokens);
            let replay_task = ExecutionTask {
                tokens: ExecutionInput::Prefill {
                    span: replay_buf.span(committed_len..replay_buf.len())?,
                    readout: OutputReadout::None,
                },
                ..verify_task.clone()
            };
            let dispatches = self
                .run_target_raw(
                    program,
                    step,
                    &replay_task,
                    committed_len,
                    new_committed,
                    false,
                    FeatureAction::None,
                )?
                .dispatches;
            let seq = self
                .executor
                .arena
                .sequence_mut(state)
                .ok_or_else(|| Error::invariant("speculative sequence missing after replay"))?;
            seq.record.tokens.extend_from_slice(replay_slice);
            dispatches
        } else {
            self.executor.arena.truncate_sequence_kv(
                &self.executor.device,
                state,
                new_committed,
            )?;
            0
        };
        // Refresh draft KV for the submitted token and accepted candidates with true target hidden rows.
        if let Some(mtp) = self.executor.backend.mtp.as_mut() {
            let last_h = self
                .executor
                .arena
                .sequence(state)
                .and_then(|s| s.speculation.as_ref())
                .map_or_default(|s| s.last_hidden().to_vec());
            let _ = mtp.step_one(state, chain[0], committed_len - MTP_KV_OFFSET, &last_h)?;
            for (j, &tok) in accepted.iter().enumerate() {
                let _ = mtp.step_one(state, tok, committed_len + j, &verify_hidden[j])?;
            }
            mtp.truncate_kv(state, new_committed.saturating_sub(MTP_KV_OFFSET))?;
        }
        Ok(extra_dispatches)
    }

    fn propose_chain(
        &mut self,
        task: &ExecutionTask,
        submitted: u32,
        committed_len: usize,
        candidates: usize,
    ) -> Result<(Vec<u32>, usize)> {
        let mut chain = Vec::with_capacity(1 + candidates);
        chain.push(submitted);
        let (history, mut cur_hidden) = {
            let seq = self.sequence(task.state)?;
            let hidden = seq
                .speculation
                .as_ref()
                .map_or_default(|s| s.last_hidden().to_vec());
            (seq.record.tokens.clone(), hidden)
        };
        let mut dispatches = 0usize;
        for step_idx in 0..candidates {
            let kv_pos = committed_len
                .checked_sub(MTP_KV_OFFSET)
                .and_then(|base| base.checked_add(step_idx))
                .ok_or_else(|| Error::invalid("MTP kv position overflow"))?;
            let (next_hidden, draft_logits) = {
                let mtp = self
                    .executor
                    .backend
                    .mtp
                    .as_mut()
                    .ok_or_else(|| Error::invariant("MTP draft missing"))?;
                mtp.step_one(task.state, chain[step_idx], kv_pos, &cur_hidden)?
            };
            dispatches += 1;
            let cand = {
                let seq = self
                    .executor
                    .arena
                    .sequence_mut(task.state)
                    .ok_or_else(|| Error::invariant("sequence missing"))?;
                let spec = seq
                    .speculation
                    .as_mut()
                    .ok_or_else(|| Error::invariant("speculation session missing"))?;
                spec.pick_draft_token(task, &history, &draft_logits, step_idx, &chain[1..])?
            };
            chain.push(cand);
            cur_hidden = next_hidden;
        }
        Ok((chain, dispatches))
    }

    fn apply_feature_action(
        &mut self,
        command: &metal::CommandBufferRef,
        state: StateId,
        chunk_start: usize,
        chunk_len: usize,
        feature_action: FeatureAction,
    ) -> Result<()> {
        let Some(feat_id) = self.executor.graph.features else {
            return Ok(());
        };
        let feat_slot = self.executor.backend.slots[&feat_id];
        let gpu = &self.executor.device;
        let backend = &mut self.executor.backend;
        let Some(draft) = backend.block_draft.as_mut() else {
            return Ok(());
        };
        let feat_buf = &backend.scratch[feat_slot];
        match feature_action {
            FeatureAction::Ingest => draft.encode_ingest(
                gpu,
                command,
                &backend.dummy,
                state,
                feat_buf,
                (chunk_start, chunk_len),
            ),
            FeatureAction::CopyVerified => {
                let elems = chunk_len.min(draft.block_size()) * draft.hidden_size();
                MetalDevice::copy_range(command, feat_buf, 0, draft.verified_features(), 0, elems)
            }
            FeatureAction::None => Ok(()),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Coordinates target pass execution, head readout, and optional draft feature ingestion"
    )]
    fn run_target_raw(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        task: &ExecutionTask,
        start: usize,
        end: usize,
        all_heads: bool,
        feature_action: FeatureAction,
    ) -> Result<RawTargetOutput> {
        let hidden_width = self.executor.model.embedding_width();
        let vocab_size = self.executor.model.vocab_size;
        let hidden_id = self
            .executor
            .graph
            .hidden
            .ok_or_else(|| Error::invariant("target hidden output missing"))?;
        let logits_id = self.executor.graph.logits;
        let read_hidden = self.executor.backend.mtp.is_some()
            || matches!(
                task.tokens.readout(),
                OutputReadout::Full | OutputReadout::Pooled(_)
            );
        let mut hidden_rows = if read_hidden {
            Vec::with_capacity(end - start)
        } else {
            Vec::new()
        };
        let mut logit_rows = Vec::new();
        let mut dispatches = 0usize;
        let mut position = start;
        while position < end {
            let chunk = if all_heads {
                position..end
            } else {
                let mut next = self.next_chunk(position, end);
                if feature_action == FeatureAction::Ingest
                    && let Some(draft) = self.executor.backend.block_draft.as_deref()
                {
                    next.end = next.end.min(next.start + draft.ingest_capacity());
                }
                next
            };
            let chunk_len = chunk.len();
            let command = self.executor.device.queue.new_command_buffer().to_owned();
            if position == start {
                self.grow_pages(task.state, end, &command)?;
            }
            let words = self.table_words(from_ref(task))?;
            self.executor
                .backend
                .step_tables
                .reset(&self.executor.device, words)?;
            let run = PassRun {
                task,
                slot: 0,
                chunk: chunk.clone(),
            };
            dispatches += if all_heads {
                self.encode_pass_all_heads(&command, program, step, &[run])?
            } else {
                self.encode_pass(&command, program, step, &[run])?
            };
            self.apply_feature_action(
                &command,
                task.state,
                chunk.start,
                chunk_len,
                feature_action,
            )?;
            command.commit();
            command.wait_until_completed();
            if command.status() == metal::MTLCommandBufferStatus::Error {
                return Err(Error::new(
                    ErrorCode::Backend,
                    "Metal speculative target command buffer failed",
                ));
            }
            if read_hidden {
                let h_buf = &self.executor.backend.scratch[self.executor.backend.slots[&hidden_id]];
                let flat_h = read_f32(h_buf, chunk_len * hidden_width)?;
                hidden_rows.extend(flat_h.chunks_exact(hidden_width).map(<[f32]>::to_vec));
            }
            if let Some(lid) = logits_id
                && (all_heads || chunk.end == end)
            {
                let l_buf = &self.executor.backend.scratch[self.executor.backend.slots[&lid]];
                let rows = if all_heads { chunk_len } else { 1 };
                let flat_l = read_f32(l_buf, rows * vocab_size)?;
                logit_rows.extend(flat_l.chunks_exact(vocab_size).map(<[f32]>::to_vec));
            }
            position = chunk.end;
        }
        Ok(RawTargetOutput {
            hidden: hidden_rows,
            logits: logit_rows,
            dispatches,
        })
    }

    fn snapshot_recurrent(&self, state: StateId) -> Result<Vec<(TensorId, Vec<u8>)>> {
        let seq = self.sequence(state)?;
        let mut out = Vec::with_capacity(seq.tensors.len());
        for (&id, buf) in &seq.tensors {
            let n = usize::try_from(buf.raw().length())
                .map_err(|_| Error::invalid("recurrent state size overflow"))?;
            let floats = read_f32(buf.raw(), n / F32_BYTES)?;
            let raw: Vec<u8> = floats.iter().flat_map(|v| v.to_le_bytes()).collect();
            out.push((id, raw));
        }
        Ok(out)
    }

    fn restore_recurrent(&self, state: StateId, snapshot: &[(TensorId, Vec<u8>)]) -> Result<()> {
        let seq = self.sequence(state)?;
        for (id, raw) in snapshot {
            if let Some(buf) = seq.tensors.get(id) {
                MetalDevice::write_bytes_idle(buf.raw(), 0, raw)?;
            }
        }
        Ok(())
    }
}
