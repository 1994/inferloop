//! Paged checkpoint capture, validation and restoration over generic device I/O.
use super::arena::StateArena;
use super::io::IdleBufferIo;
use super::kv::KvElement;
use super::record::check_saved_tokens;
use super::sequence::SequenceState;
use infer_core::{Error, ErrorCode, Result, StateId, TensorId};
use infer_gpu_api::{Device, DeviceBuffer};
use infer_ir::{ModelIr, OutputReadout, StateKind, TensorSpec, TensorStorage};
use infer_state::blocks::BlockLease;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Serialized checkpoint bytes tolerated per byte of resident device memory.
pub const CHECKPOINT_SIZE_LIMIT_FACTOR: u64 = 16;

/// Reject a serialized checkpoint payload that exceeds the device memory budget cap.
/// # Errors
/// Returns a capacity error when `data_len` exceeds `budget * CHECKPOINT_SIZE_LIMIT_FACTOR`.
pub fn check_checkpoint_size(data_len: usize, budget: u64) -> Result<()> {
    if data_len as u64 > budget.saturating_mul(CHECKPOINT_SIZE_LIMIT_FACTOR) {
        return Err(Error::new(
            ErrorCode::Capacity,
            "checkpoint size exceeds budget",
        ));
    }
    Ok(())
}

#[derive(Clone, Serialize, Deserialize)]
pub struct SavedSequence {
    pub readout: OutputReadout,
    pub capacity: usize,
    pub tokens: Vec<u32>,
    pub tensors: BTreeMap<TensorId, Vec<f32>>,
    pub hidden: Vec<f32>,
    pub logits: Vec<f32>,
    pub blocks: Vec<BlockLease>,
}
#[derive(Serialize, Deserialize)]
pub struct Checkpoint {
    pub identity: String,
    pub sequences: BTreeMap<StateId, SavedSequence>,
    pub tokens_executed: u64,
    pub prefix_hits: u64,
    pub block_size: usize,
    pub pool_blocks: usize,
}
pub struct RestoredBlock {
    pub lease: BlockLease,
    pub payload: BTreeMap<TensorId, Vec<f32>>,
    pub tokens: Vec<u32>,
}

fn finite(values: &[f32], what: &'static str) -> Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::new(ErrorCode::Backend, what));
    }
    Ok(())
}

fn read_f32<D: IdleBufferIo>(device: &D, buffer: &D::Buffer, elements: usize) -> Result<Vec<f32>> {
    let mut values = vec![0.0; elements];
    device.read_f32_idle(buffer, 0, &mut values)?;
    finite(&values, "non-finite checkpoint tensor")?;
    Ok(values)
}

fn save_hidden<D: IdleBufferIo>(
    device: &D,
    arena: &StateArena<D>,
    sequence: &SequenceState<D::Buffer>,
    buffer: &D::Buffer,
) -> Result<Vec<f32>> {
    let count = arena.hidden_elements(sequence.record.tokens.len(), sequence.record.readout)?;
    let elements = usize::try_from(buffer.byte_len() / size_of::<f32>() as u64)
        .map_err(|_| Error::invalid("hidden buffer exceeds address space"))?;
    let data = read_f32(device, buffer, elements)?;
    if sequence
        .pending_prefix
        .as_ref()
        .is_some_and(|c| c.readout == OutputReadout::Full)
        && sequence.record.readout != OutputReadout::Full
    {
        Ok(data[data.len().saturating_sub(count)..].to_vec())
    } else {
        Ok(data[..count].to_vec())
    }
}

/// Capture one sequence's physical state into a serializable payload.
/// # Errors
/// Rejects multimodal media-tagged prefix keys, corrupt sequence cursors, missing KV buffers,
/// bounds/overflow or non-finite values.
pub fn capture_sequence<D: IdleBufferIo>(
    device: &D,
    arena: &StateArena<D>,
    specs: &BTreeMap<TensorId, TensorSpec>,
    model: &ModelIr,
    element: KvElement,
    sequence: &SequenceState<D::Buffer>,
) -> Result<SavedSequence> {
    sequence.record.check_checkpointable(model.vocab_size)?;
    let source_tensors = sequence
        .pending_prefix
        .as_ref()
        .map_or(&sequence.tensors, |cache| &cache.tensors);
    let mut tensors = source_tensors
        .iter()
        .map(|(id, buffer)| {
            let elements = usize::try_from(buffer.byte_len() / size_of::<f32>() as u64)
                .map_err(|_| Error::invalid("buffer exceeds address space"))?;
            Ok((*id, read_f32(device, buffer, elements)?))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    for spec in specs.values().filter(|spec| {
        matches!(
            spec.storage,
            TensorStorage::State {
                kind: StateKind::AttentionKv,
                ..
            }
        )
    }) {
        let width = spec.shape[1];
        let mut data = vec![0.0; sequence.record.capacity * width * 2];
        if !sequence.record.tokens.is_empty() {
            let buffer = arena
                .kv_buffer(spec.id)
                .ok_or_else(|| Error::invariant("KV pool missing"))?;
            let plane = arena.kv_capacity() * arena.block_size() * width;
            for row in 0..sequence.record.tokens.len() {
                let physical = sequence.blocks[row / arena.block_size()].index as usize
                    * arena.block_size()
                    + row % arena.block_size();
                for (destination, source) in [
                    (row * width, physical * width),
                    (
                        (sequence.record.capacity + row) * width,
                        plane + physical * width,
                    ),
                ] {
                    device.read_kv_f32_idle(
                        buffer,
                        element,
                        source,
                        &mut data[destination..destination + width],
                    )?;
                }
            }
        }
        tensors.insert(spec.id, data);
    }
    let hidden = sequence
        .pending_prefix
        .as_ref()
        .map_or(&sequence.hidden, |cache| &cache.hidden);
    let logits = sequence
        .pending_prefix
        .as_ref()
        .map_or(&sequence.logits, |cache| &cache.logits);
    let hidden = save_hidden(device, arena, sequence, hidden)?;
    let logits = if sequence.record.tokens.is_empty() {
        Vec::new()
    } else {
        read_f32(device, logits, model.vocab_size)?
    };
    Ok(SavedSequence {
        readout: sequence.record.readout,
        capacity: sequence.record.capacity,
        tokens: sequence.record.tokens.clone(),
        tensors,
        hidden,
        logits,
        blocks: sequence.blocks.clone(),
    })
}

/// Validate one restored sequence against the model and current pool.
/// # Errors
/// Rejects corrupt cursors, page tables, shape mismatches or a capacity overflow.
pub fn validate_saved_sequence<D: Device>(
    arena: &StateArena<D>,
    specs: &BTreeMap<TensorId, TensorSpec>,
    model: &ModelIr,
    saved: &SavedSequence,
    capacity: usize,
    shared: &BTreeMap<BlockLease, RestoredBlock>,
) -> Result<Vec<TensorSpec>> {
    check_saved_tokens(saved.capacity, &saved.tokens, model.vocab_size)?;
    if saved.capacity > model.max_sequence
        || saved.tokens.len() > capacity
        || saved.hidden.len() != arena.hidden_elements(saved.tokens.len(), saved.readout)?
        || saved.logits.len()
            != if saved.tokens.is_empty() {
                0
            } else {
                model.vocab_size
            }
        || saved
            .hidden
            .iter()
            .chain(&saved.logits)
            .any(|value| !value.is_finite())
    {
        return Err(Error::invalid("corrupt paged checkpoint cursor/output"));
    }
    let count = saved.tokens.len().div_ceil(arena.block_size());
    if saved.blocks.len() != count
        || saved.blocks.iter().any(|lease| lease.generation == 0)
        || saved
            .blocks
            .iter()
            .map(|lease| lease.index)
            .collect::<BTreeSet<_>>()
            .len()
            != count
    {
        return Err(Error::invalid(
            "checkpoint page table lease/cursor mismatch",
        ));
    }
    let needed = saved
        .blocks
        .iter()
        .filter(|lease| !shared.contains_key(lease))
        .count();
    if needed > arena.kv_free_blocks() {
        return Err(Error::new(
            ErrorCode::Capacity,
            "checkpoint KV pool exhausted",
        ));
    }
    let states: Vec<_> = specs
        .values()
        .filter(|spec| matches!(spec.storage, TensorStorage::State { .. }))
        .cloned()
        .collect();
    if saved.tensors.len() != states.len() {
        return Err(Error::invalid("checkpoint state bindings"));
    }
    for spec in &states {
        let data = saved
            .tensors
            .get(&spec.id)
            .ok_or_else(|| Error::invalid("checkpoint tensor missing"))?;
        if data.len() != StateArena::<D>::state_elements(spec, saved.capacity)?.max(1)
            || data.iter().any(|value| !value.is_finite())
        {
            return Err(Error::invalid("checkpoint state shape/numeric"));
        }
    }
    Ok(states)
}

/// Extract one page's KV payload from a saved sequence.
#[must_use]
pub fn saved_page_payload(
    block_size: usize,
    saved: &SavedSequence,
    states: &[TensorSpec],
    at: usize,
) -> BTreeMap<TensorId, Vec<f32>> {
    let mut payload = BTreeMap::new();
    for spec in states {
        if !matches!(
            spec.storage,
            TensorStorage::State {
                kind: StateKind::AttentionKv,
                ..
            }
        ) {
            continue;
        }
        let width = spec.shape[1];
        let n = block_size * width;
        let mut data = vec![0.0; n * 2];
        let source = &saved.tensors[&spec.id];
        for row in 0..block_size {
            let absolute = at * block_size + row;
            if absolute >= saved.tokens.len() {
                break;
            }
            data[row * width..(row + 1) * width]
                .copy_from_slice(&source[absolute * width..(absolute + 1) * width]);
            data[n + row * width..n + (row + 1) * width].copy_from_slice(
                &source[saved.capacity * width + absolute * width
                    ..saved.capacity * width + (absolute + 1) * width],
            );
        }
        payload.insert(spec.id, data);
    }
    payload
}

/// Restore one validated sequence into the arena.
/// # Errors
/// Rejects lease/table errors, missing KV buffers or device I/O failures.
#[expect(
    clippy::too_many_arguments,
    reason = "restore binds arena, specs, model, element and shared-page staging"
)]
pub fn restore_sequence<D: IdleBufferIo>(
    device: &D,
    arena: &mut StateArena<D>,
    specs: &BTreeMap<TensorId, TensorSpec>,
    model: &ModelIr,
    element: KvElement,
    saved: &SavedSequence,
    capacity: usize,
    shared: &mut BTreeMap<BlockLease, RestoredBlock>,
) -> Result<SequenceState<D::Buffer>> {
    let states = validate_saved_sequence(arena, specs, model, saved, capacity, shared)?;
    let readout = saved.readout;
    let mut sequence = arena.empty(device, capacity, readout)?;
    for (at, old) in saved.blocks.iter().enumerate() {
        let payload = saved_page_payload(arena.block_size(), saved, &states, at);
        let tokens =
            saved.tokens[..((at + 1) * arena.block_size()).min(saved.tokens.len())].to_vec();
        let lease = if let Some(existing) = shared.get(old) {
            if existing.payload != payload || existing.tokens != tokens {
                return Err(Error::invalid("shared checkpoint page payload differs"));
            }
            arena.retain_kv_blocks(&[existing.lease])?;
            existing.lease
        } else {
            let lease = arena.allocate_kv_blocks(1)?[0];
            for (id, data) in &payload {
                let n = arena.block_size() * specs[id].shape[1];
                let plane = arena.kv_capacity() * n;
                let buffer = arena
                    .kv_buffer(*id)
                    .ok_or_else(|| Error::invariant("KV pool missing"))?;
                device.write_kv_f32_idle(buffer, element, lease.index as usize * n, &data[..n])?;
                device.write_kv_f32_idle(
                    buffer,
                    element,
                    plane + lease.index as usize * n,
                    &data[n..],
                )?;
            }
            shared.insert(
                *old,
                RestoredBlock {
                    lease,
                    payload,
                    tokens,
                },
            );
            lease
        };
        sequence.blocks.push(lease);
    }
    sequence.table_mirror.fill(u32::MAX);
    for (at, lease) in sequence.blocks.iter().enumerate() {
        sequence.table_mirror[at] = lease.index;
    }
    device.write_u32_idle(&sequence.page_table, 0, &sequence.table_mirror)?;
    for spec in states {
        let data = &saved.tensors[&spec.id];
        if matches!(
            spec.storage,
            TensorStorage::State {
                kind: StateKind::AttentionKv,
                ..
            }
        ) {
            continue;
        }
        sequence.tensors.insert(spec.id, device.upload_f32(data)?);
    }
    let mut hidden = vec![0.0; arena.hidden_elements(capacity, readout)?];
    hidden[..saved.hidden.len()].copy_from_slice(&saved.hidden);
    sequence.hidden = device.upload_f32(&hidden)?;
    if !saved.logits.is_empty() {
        sequence.logits = device.upload_f32(&saved.logits)?;
    }
    sequence.record.tokens.clone_from(&saved.tokens);
    Ok(sequence)
}
