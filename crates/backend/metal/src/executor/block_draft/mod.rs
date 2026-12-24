//! Convolution-based block-draft speculative decoding on Metal.
//!
//! Shares target embeddings and vocabulary head, keeps per-sequence BF16 sliding-window KV rings,
//! and runs feature ingestion and block proposal on the backend's Metal command queue.
mod propose;
mod weights;

use super::loading::ResidentWeights;
use super::{MetalConfig, u32_size};
use crate::constants::F32_BYTES;
use crate::device::MetalDevice;
use infer_core::{Error, Result, StateId};
use infer_ir::{DataflowGraph, ModelIr};
use infer_kernel_api::abi::RowInfo;
use infer_models::QuantizedPackage;
use metal::Buffer;
use std::collections::BTreeMap;
use std::sync::Arc;
use weights::{BF16_BYTES, CONV_PLANES, DraftGeometry, DraftWeights};

/// Vocabulary elements reduced by one threadgroup in first-stage top-k selection.
pub(super) const TOP_BLOCK: usize = 2048;
/// Threads per threadgroup in both top-k reduction stages.
pub(super) const TOP_THREADS: u64 = 128;

/// Per-sequence BF16 sliding-window K/V ring buffers for every draft layer.
pub(super) struct SequenceRing {
    pub(super) keys: Vec<Buffer>,
    pub(super) values: Vec<Buffer>,
    pub(super) context_len: usize,
}

impl SequenceRing {
    fn allocate(gpu: &MetalDevice, layers: usize, g: DraftGeometry) -> Result<Self> {
        let side_bytes = (g.kv_heads * g.ring_rows * g.head_dim * BF16_BYTES) as u64;
        let mut keys = Vec::with_capacity(layers);
        let mut values = Vec::with_capacity(layers);
        for _ in 0..layers {
            keys.push(gpu.allocate_bytes(side_bytes)?);
            values.push(gpu.allocate_bytes(side_bytes)?);
        }
        Ok(Self {
            keys,
            values,
            context_len: 0,
        })
    }
}

/// Reusable device scratch buffers for ingestion and block proposal.
pub(super) struct DraftScratch {
    pub(super) ingest_capacity: usize,
    pub(super) ingest_row_info: Buffer,
    pub(super) ingest_normed: Buffer,
    pub(super) ingest_k: Buffer,
    pub(super) ingest_v: Buffer,
    pub(super) ingest_k_normed: Buffer,
    pub(super) ingest_k_rot: Buffer,
    pub(super) propose_row_info: Buffer,
    pub(super) stream: [Buffer; 2],
    pub(super) normed: Buffer,
    pub(super) conv: Buffer,
    pub(super) coefficients: Buffer,
    pub(super) q: Buffer,
    pub(super) k: Buffer,
    pub(super) v: Buffer,
    pub(super) q_normed: Buffer,
    pub(super) k_normed: Buffer,
    pub(super) q_rot: Buffer,
    pub(super) k_rot: Buffer,
    pub(super) attn: Buffer,
    pub(super) proj: Buffer,
    pub(super) gate: Buffer,
    pub(super) up: Buffer,
    pub(super) activated: Buffer,
    pub(super) selector: Buffer,
    pub(super) logits: Buffer,
    pub(super) partial_values: Buffer,
    pub(super) partial_ids: Buffer,
    pub(super) unary: Buffer,
    pub(super) candidates: Buffer,
    pub(super) tokens: Buffer,
    /// Staged target tap features from a verify pass so recurrent replay cannot overwrite them.
    pub(super) verified_features: Buffer,
    pub(super) total_bytes: u64,
}

impl DraftScratch {
    fn allocate(gpu: &MetalDevice, g: DraftGeometry, ingest_capacity: usize) -> Result<Self> {
        let mut total = 0u64;
        let mut alloc = |elems: usize, zero: bool| -> Result<Buffer> {
            let buf = if zero {
                gpu.zeros(elems)?
            } else {
                gpu.allocate_bytes((elems * F32_BYTES) as u64)?
            };
            total = total.saturating_add(buf.length());
            Ok(buf)
        };
        let kv_width = g.kv_heads * g.head_dim;
        let q_width = g.heads * g.head_dim;
        let b = g.block;
        let top_blocks = g.vocab.div_ceil(TOP_BLOCK);
        Ok(Self {
            ingest_capacity,
            ingest_row_info: alloc(ingest_capacity * RowInfo::WORDS, false)?,
            ingest_normed: alloc(ingest_capacity * g.hidden, true)?,
            ingest_k: alloc(ingest_capacity * kv_width, true)?,
            ingest_v: alloc(ingest_capacity * kv_width, true)?,
            ingest_k_normed: alloc(ingest_capacity * kv_width, true)?,
            ingest_k_rot: alloc(ingest_capacity * kv_width, true)?,
            propose_row_info: alloc(b * RowInfo::WORDS, false)?,
            stream: [alloc(b * g.hidden, true)?, alloc(b * g.hidden, true)?],
            normed: alloc(b * g.hidden, true)?,
            conv: alloc(b * g.hidden, true)?,
            coefficients: alloc(b * CONV_PLANES * g.groups, true)?,
            q: alloc(b * q_width, true)?,
            k: alloc(b * kv_width, true)?,
            v: alloc(b * kv_width, true)?,
            q_normed: alloc(b * q_width, true)?,
            k_normed: alloc(b * kv_width, true)?,
            q_rot: alloc(b * q_width, true)?,
            k_rot: alloc(b * kv_width, true)?,
            attn: alloc(b * q_width, true)?,
            proj: alloc(b * g.hidden, true)?,
            gate: alloc(b * g.intermediate, true)?,
            up: alloc(b * g.intermediate, true)?,
            activated: alloc(b * g.intermediate, true)?,
            selector: alloc(b * g.rank, true)?,
            logits: alloc(b * g.vocab, true)?,
            partial_values: alloc(b * top_blocks * g.top_k, true)?,
            partial_ids: alloc(b * top_blocks * g.top_k, false)?,
            unary: alloc(b * g.top_k, true)?,
            candidates: alloc(b * g.top_k, false)?,
            tokens: alloc(b, false)?,
            verified_features: alloc(b * g.hidden, true)?,
            total_bytes: total,
        })
    }
}

/// Resident convolution-based block draft executing on the target backend's Metal queue.
pub(super) struct MetalBlockDraft {
    weights: Arc<DraftWeights>,
    scratch: DraftScratch,
    rings: BTreeMap<StateId, SequenceRing>,
    ring_bytes: u64,
}

impl MetalBlockDraft {
    pub(super) fn load(
        gpu: &MetalDevice,
        package: &mut QuantizedPackage,
        target_model: &ModelIr,
        target_graph: &DataflowGraph,
        target_weights: &ResidentWeights,
        config: &MetalConfig,
    ) -> Result<Option<Self>> {
        let Some(spec) = package.block_draft_spec()? else {
            return Ok(None);
        };
        if spec.has_bridge {
            return Err(Error::unsupported(
                "Metal block draft currently supports convolution drafts; bridge drafts are not yet implemented on Metal",
            ));
        }
        if config.mtp_depth > 0 {
            return Err(Error::invalid(
                "cannot enable built-in MTP together with an attached block draft on Metal",
            ));
        }
        if target_graph.features.is_none() {
            return Err(Error::invalid(
                "target graph is missing fused tap features for block draft",
            ));
        }
        let chunk = config.upload_staging_bytes;
        let weights = Arc::new(DraftWeights::load(
            gpu,
            package,
            &spec,
            target_model,
            target_graph,
            target_weights,
            chunk,
        )?);
        let ingest_cap = config.prefill_chunk_tokens.max(weights.geometry.block);
        let scratch = DraftScratch::allocate(gpu, weights.geometry, ingest_cap)?;
        let ring_bytes = weights.geometry.kv_ring_bytes(weights.layers.len())?;
        Ok(Some(Self {
            weights,
            scratch,
            rings: BTreeMap::new(),
            ring_bytes,
        }))
    }

    pub(super) fn fresh(&self, gpu: &MetalDevice) -> Result<Self> {
        let scratch =
            DraftScratch::allocate(gpu, self.weights.geometry, self.scratch.ingest_capacity)?;
        Ok(Self {
            weights: Arc::clone(&self.weights),
            scratch,
            rings: BTreeMap::new(),
            ring_bytes: self.ring_bytes,
        })
    }

    pub(super) fn depth(&self) -> usize {
        self.weights.geometry.block.saturating_sub(1)
    }

    pub(super) fn block_size(&self) -> usize {
        self.weights.geometry.block
    }

    pub(super) fn hidden_size(&self) -> usize {
        self.weights.geometry.hidden
    }

    pub(super) const fn ingest_capacity(&self) -> usize {
        self.scratch.ingest_capacity
    }

    pub(super) fn resident_bytes(&self) -> u64 {
        self.weights
            .own_bytes
            .saturating_add(self.scratch.total_bytes)
    }

    pub(super) const fn ring_bytes(&self) -> u64 {
        self.ring_bytes
    }

    pub(super) const fn verified_features(&self) -> &Buffer {
        &self.scratch.verified_features
    }

    pub(super) fn context_len(&self, state: StateId) -> usize {
        self.rings.get(&state).map_or(0, |r| r.context_len)
    }

    pub(super) fn reserve_state(&mut self, gpu: &MetalDevice, state: StateId) -> Result<()> {
        let ring = SequenceRing::allocate(gpu, self.weights.layers.len(), self.weights.geometry)?;
        self.rings.insert(state, ring);
        Ok(())
    }

    pub(super) fn reset_state(&mut self, state: StateId) {
        if let Some(ring) = self.rings.get_mut(&state) {
            ring.context_len = 0;
        }
    }

    pub(super) fn release_state(&mut self, state: StateId) {
        self.rings.remove(&state);
    }

    pub(super) fn fork_state(
        &mut self,
        gpu: &MetalDevice,
        source: StateId,
        target: StateId,
    ) -> Result<()> {
        let (src_keys, src_values, context_len) = {
            let src = self
                .rings
                .get(&source)
                .ok_or_else(|| Error::invalid("block-draft fork source missing"))?;
            (src.keys.clone(), src.values.clone(), src.context_len)
        };
        let mut dst =
            SequenceRing::allocate(gpu, self.weights.layers.len(), self.weights.geometry)?;
        let command = gpu.queue.new_command_buffer().to_owned();
        for idx in 0..self.weights.layers.len() {
            MetalDevice::copy_bytes(
                &command,
                &src_keys[idx],
                0,
                &dst.keys[idx],
                0,
                src_keys[idx].length(),
            )?;
            MetalDevice::copy_bytes(
                &command,
                &src_values[idx],
                0,
                &dst.values[idx],
                0,
                src_values[idx].length(),
            )?;
        }
        command.commit();
        command.wait_until_completed();
        dst.context_len = context_len;
        self.rings.insert(target, dst);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
