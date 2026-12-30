mod completion;
mod concurrency;
mod record;
mod replay;
mod sampling;
mod speculation;
use super::*;
use crate::checkpoint::validate_saved_sequence;
use infer_backend_conformance::host_device::{HostBuffer, HostDevice};
use infer_core::{Error, ErrorCode, ModelId, OpId, RequestId, Result, StateId, StepId, TensorId};
use infer_gpu_api::{BufferCopy, CopyRun, Device, DeviceBuffer};
use infer_ir::{
    BackboneKind, DType, DataflowGraph, ExecutionTask, FeedForward, Head, LayerProbe, MediaItem,
    MediaPlan, Modality, ModelIr, OutputReadout, PositionSpec, StateExtent, StateKind, StateMemory,
    StateRecipe, StateRegion, StateRegionKind, StateReset, TensorSpec, TensorStorage, TokenBuffer,
};
use std::collections::BTreeMap;
use std::slice::from_ref;

impl IdleBufferIo for HostDevice {
    fn clear_idle(&self, buffer: &HostBuffer) -> Result<()> {
        let length = usize::try_from(buffer.byte_len())
            .map_err(|_| Error::invalid("host buffer exceeds address space"))?;
        Device::write(self, buffer, 0, &vec![0_u8; length])
    }

    fn write_u32_idle(&self, buffer: &HostBuffer, offset: usize, values: &[u32]) -> Result<()> {
        let offset = offset
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| Error::invalid("host offset overflow"))?;
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        Device::write(self, buffer, offset as u64, &bytes)
    }

    fn read_f32_idle(&self, buffer: &HostBuffer, offset: usize, output: &mut [f32]) -> Result<()> {
        let offset = offset
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| Error::invalid("host offset overflow"))?;
        let length = output
            .len()
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| Error::invalid("host read overflow"))?;
        let mut bytes = vec![0_u8; length];
        Device::read(self, buffer, offset as u64, &mut bytes)?;
        for (index, value) in output.iter_mut().enumerate() {
            let start = index
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| Error::invalid("host read offset"))?;
            let end = start
                .checked_add(size_of::<f32>())
                .ok_or_else(|| Error::invalid("host read offset"))?;
            *value = f32::from_le_bytes(
                bytes[start..end]
                    .try_into()
                    .map_err(|_| Error::invalid("host read chunk"))?,
            );
        }
        Ok(())
    }

    fn read_kv_f32_idle(
        &self,
        buffer: &HostBuffer,
        element: KvElement,
        offset: usize,
        output: &mut [f32],
    ) -> Result<()> {
        let KvElement::F32 = element else {
            return Err(Error::unsupported("host KV double supports only F32"));
        };
        self.read_f32_idle(buffer, offset, output)?;
        if output.iter().any(|value| !value.is_finite()) {
            return Err(Error::new(ErrorCode::Backend, "non-finite host KV value"));
        }
        Ok(())
    }

    fn write_kv_f32_idle(
        &self,
        buffer: &HostBuffer,
        element: KvElement,
        offset: usize,
        values: &[f32],
    ) -> Result<()> {
        let KvElement::F32 = element else {
            return Err(Error::unsupported("host KV double supports only F32"));
        };
        if values.iter().any(|value| !value.is_finite()) {
            return Err(Error::new(ErrorCode::Backend, "non-finite host KV value"));
        }
        let offset = offset
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| Error::invalid("host offset overflow"))?;
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        Device::write(self, buffer, offset as u64, &bytes)
    }

    fn upload_f32(&self, values: &[f32]) -> Result<HostBuffer> {
        let length = values
            .len()
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| Error::invalid("host upload overflow"))?;
        let buffer = Device::allocate(
            self,
            u64::try_from(length).map_err(|_| Error::invalid("host upload overflow"))?,
        )?;
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        Device::write(self, &buffer, 0, &bytes)?;
        Ok(buffer)
    }
}

fn write_f32(device: &HostDevice, buffer: &HostBuffer, values: &[f32]) -> Result<()> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    Device::write(device, buffer, 0, &bytes)
}

fn read_f32(device: &HostDevice, buffer: &HostBuffer, values: &mut [f32]) -> Result<()> {
    let mut bytes = vec![0_u8; size_of_val(values)];
    Device::read(device, buffer, 0, &mut bytes)?;
    for (index, value) in values.iter_mut().enumerate() {
        let start = index
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| Error::invalid("host read offset"))?;
        let end = start
            .checked_add(size_of::<f32>())
            .ok_or_else(|| Error::invalid("host read offset"))?;
        *value = f32::from_le_bytes(
            bytes[start..end]
                .try_into()
                .map_err(|_| Error::invalid("host read chunk"))?,
        );
    }
    Ok(())
}

fn copy_now(
    device: &HostDevice,
) -> impl FnMut(&HostBuffer, &HostBuffer, CopyRun) -> Result<()> + '_ {
    move |source, destination, run| {
        let runs = [run];
        let fence = device.copy(
            &[BufferCopy {
                source,
                destination,
                runs: &runs,
            }],
            None,
        )?;
        device.wait(&fence)
    }
}

fn config() -> StateArenaConfig {
    StateArenaConfig {
        block_size: 2,
        memory_bytes: 1 << 20,
        prefix_cache_bytes: 1 << 20,
        probe_bytes: 0,
        max_prefixes: 4,
        namespace: b"arena-test".to_vec(),
        embedding_width: 2,
        hidden_size: 2,
        vocab_size: 3,
        has_lm_head: true,
        mixer_count: 0,
        kv_element_bytes: 4,
        kv_cache_blocks: Some(0),
    }
}

fn recipe() -> StateRecipe {
    StateRecipe {
        block_size: 2,
        max_tokens: 8,
        regions: vec![
            StateRegion {
                kind: StateRegionKind::Tensor {
                    tensor: TensorId::ONE,
                    kind: StateKind::LinearAttention,
                },
                memory: StateMemory::DevicePrivate,
                extent: StateExtent::Fixed(4),
                element_bytes: 4,
                reset: StateReset::Zero,
            },
            StateRegion {
                kind: StateRegionKind::Hidden,
                memory: StateMemory::DevicePrivate,
                extent: StateExtent::Hidden(2),
                element_bytes: 4,
                reset: StateReset::Zero,
            },
            StateRegion {
                kind: StateRegionKind::Logits,
                memory: StateMemory::DevicePrivate,
                extent: StateExtent::Fixed(3),
                element_bytes: 4,
                reset: StateReset::Zero,
            },
            StateRegion {
                kind: StateRegionKind::Tokens,
                memory: StateMemory::DevicePrivate,
                extent: StateExtent::Tokens(1),
                element_bytes: 4,
                reset: StateReset::Zero,
            },
            StateRegion {
                kind: StateRegionKind::PageTable,
                memory: StateMemory::DevicePrivate,
                extent: StateExtent::Pages,
                element_bytes: 4,
                reset: StateReset::InvalidPage,
            },
        ],
    }
}

fn arena() -> Result<StateArena<HostDevice>> {
    arena_with(config())
}

fn arena_with(config: StateArenaConfig) -> Result<StateArena<HostDevice>> {
    let allocation = KvAllocation {
        blocks: 0,
        buffers: BTreeMap::new(),
        widths: BTreeMap::new(),
        block_bytes: 0,
    };
    StateArena::new(recipe(), config, allocation)
}

#[test]
fn empty_allocates_every_private_region_and_reset_keeps_its_shape() -> Result<()> {
    let device = HostDevice::default();
    let mut arena = arena()?;
    for readout in [OutputReadout::Logits, OutputReadout::Full] {
        let sequence = arena.empty(&device, 8, readout)?;
        let bytes: u64 = sequence
            .tensors
            .values()
            .map(DeviceBuffer::byte_len)
            .chain([
                sequence.hidden.byte_len(),
                sequence.logits.byte_len(),
                sequence.page_table.byte_len(),
                sequence.token_buffer.byte_len(),
            ])
            .sum();
        let layout = arena.state_recipe().layout(8, readout)?;
        assert_eq!(layout.private_bytes, bytes);
        assert_eq!(layout.host_bytes, 0);
        arena.insert_sequence(StateId::ONE, sequence)?;
        arena.update_table(&device, StateId::ONE)?;
        arena.reset(&device, StateId::ONE)?;
        let sequence = &arena.sequences()[&StateId::ONE];
        assert_eq!(sequence.record.tokens.len(), 0);
        assert_eq!(sequence.blocks.len(), 0);
        assert!(sequence.table_mirror.iter().all(|entry| *entry == u32::MAX));
        arena.release_sequence(StateId::ONE)?;
    }
    Ok(())
}

#[test]
fn fork_copies_private_state_and_shares_page_leases() -> Result<()> {
    let device = HostDevice::default();
    let mut recipe = recipe();
    recipe.regions.push(StateRegion {
        kind: StateRegionKind::Tensor {
            tensor: TensorId::new(2)?,
            kind: StateKind::AttentionKv,
        },
        memory: StateMemory::KvBlock,
        extent: StateExtent::Fixed(2 * 4 * 2),
        element_bytes: 4,
        reset: StateReset::ReleaseLease,
    });
    let allocation = KvAllocation {
        blocks: 2,
        buffers: BTreeMap::from([(TensorId::new(2)?, device.allocate(2 * 2 * 4 * 2 * 4)?)]),
        widths: BTreeMap::from([(TensorId::new(2)?, 4)]),
        block_bytes: 64,
    };
    let mut arena = StateArena::new(recipe, config(), allocation)?;
    let source = arena.empty(&device, 8, OutputReadout::Logits)?;
    arena.insert_sequence(StateId::ONE, source)?;
    arena
        .sequence_mut(StateId::ONE)
        .ok_or_else(|| Error::invalid("source"))?
        .record
        .tokens = vec![1, 2];
    let lease = arena.allocate_kv_blocks(1)?;
    arena
        .sequence_mut(StateId::ONE)
        .ok_or_else(|| Error::invalid("source"))?
        .blocks = lease.clone();
    arena.update_table(&device, StateId::ONE)?;
    let target = StateId::new(2)?;
    arena.fork_sequence(&device, StateId::ONE, target, 8)?;
    let source = &arena.sequences()[&StateId::ONE];
    let child = &arena.sequences()[&target];
    assert_eq!(child.record.tokens, source.record.tokens);
    assert_eq!(child.blocks, source.blocks);
    assert_eq!(arena.kv_references(lease[0])?, 2);
    while arena.transfers_pending(&device)? {}
    Ok(())
}

#[test]
fn fork_from_pending_full_prefix_copies_the_last_hidden_row() -> Result<()> {
    let device = HostDevice::default();
    let mut arena = arena()?;
    let mut source = arena.empty(&device, 8, OutputReadout::Logits)?;
    source.record.tokens = vec![1, 2];
    let cached_hidden = device.allocate(8 * 2 * 4)?;
    write_f32(
        &device,
        &cached_hidden,
        &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    )?;
    let cached_logits = device.allocate(3 * 4)?;
    write_f32(&device, &cached_logits, &[9.0, 10.0, 11.0])?;
    let cached_tensors = source.tensors.clone();
    source.pending_prefix = Some(CachedPrefix {
        readout: OutputReadout::Full,
        tokens: vec![1, 2],
        blocks: Vec::new(),
        tensors: cached_tensors,
        hidden: cached_hidden,
        logits: cached_logits,
        bytes: 8 * 2 * 4 + 3 * 4,
    });
    arena.insert_sequence(StateId::ONE, source)?;
    let target = StateId::new(2)?;
    arena.fork_sequence(&device, StateId::ONE, target, 8)?;
    while arena.transfers_pending(&device)? {}
    let child = &arena.sequences()[&target];
    let mut hidden = [0.0_f32; 2];
    read_f32(&device, &child.hidden, &mut hidden)?;
    assert_eq!(hidden, [2.0, 3.0]);
    let mut logits = [0.0_f32; 3];
    read_f32(&device, &child.logits, &mut logits)?;
    assert_eq!(logits, [9.0, 10.0, 11.0]);
    Ok(())
}

#[test]
fn cache_boundary_publish_and_reuse_restore_private_state() -> Result<()> {
    let device = HostDevice::default();
    let mut recipe = recipe();
    recipe.regions.push(StateRegion {
        kind: StateRegionKind::Tensor {
            tensor: TensorId::new(2)?,
            kind: StateKind::AttentionKv,
        },
        memory: StateMemory::KvBlock,
        extent: StateExtent::Fixed(2 * 4 * 2),
        element_bytes: 4,
        reset: StateReset::ReleaseLease,
    });
    let allocation = KvAllocation {
        blocks: 4,
        buffers: BTreeMap::from([(TensorId::new(2)?, device.allocate(4 * 2 * 4 * 2 * 4)?)]),
        widths: BTreeMap::from([(TensorId::new(2)?, 4)]),
        block_bytes: 64,
    };
    let mut arena = StateArena::new(recipe, config(), allocation)?;
    let source = arena.empty(&device, 8, OutputReadout::Logits)?;
    arena.insert_sequence(StateId::ONE, source)?;
    let lease = arena.allocate_kv_blocks(1)?;
    let source = arena
        .sequence_mut(StateId::ONE)
        .ok_or_else(|| Error::invalid("source"))?;
    source.record.tokens = vec![1, 2];
    source.blocks = lease;
    let tensor = source
        .tensors
        .get(&TensorId::ONE)
        .ok_or_else(|| Error::invalid("state tensor"))?
        .clone();
    write_f32(&device, &tensor, &[1.0, 2.0, 3.0, 4.0])?;
    let hidden = source.hidden.clone();
    write_f32(&device, &hidden, &[10.0, 11.0])?;
    let logits = source.logits.clone();
    write_f32(&device, &logits, &[5.0, 6.0, 7.0])?;
    arena.update_table(&device, StateId::ONE)?;
    let source = arena
        .sequence(StateId::ONE)
        .ok_or_else(|| Error::invalid("source"))?;
    let cached = arena
        .cache_boundary(&device, source, &[1, 2], 1 << 20, copy_now(&device))?
        .ok_or_else(|| Error::invalid("prefix snapshot"))?;
    let mut pending = vec![PendingPrefix {
        cached,
        coalesce_pin: false,
        session: None,
    }];
    arena.publish_pending_prefixes(&mut pending)?;
    let target = StateId::new(2)?;
    let target_sequence = arena.empty(&device, 8, OutputReadout::Logits)?;
    arena.insert_sequence(target, target_sequence)?;
    assert_eq!(arena.reuse_prefix(&device, target, &[1, 2, 3, 4], 4)?, 2);
    let target_sequence = arena
        .sequence(target)
        .ok_or_else(|| Error::invalid("target"))?;
    arena.encode_pending_prefix(target_sequence, copy_now(&device))?;
    let target_sequence = arena
        .sequence(target)
        .ok_or_else(|| Error::invalid("target"))?;
    let target_hidden = target_sequence.hidden.clone();
    let mut hidden = [0.0_f32; 2];
    read_f32(&device, &target_hidden, &mut hidden)?;
    assert_eq!(hidden, [10.0, 11.0]);
    let target_logits = target_sequence.logits.clone();
    let mut logits = [0.0_f32; 3];
    read_f32(&device, &target_logits, &mut logits)?;
    assert_eq!(logits, [5.0, 6.0, 7.0]);
    let target_tensor = target_sequence
        .tensors
        .get(&TensorId::ONE)
        .ok_or_else(|| Error::invalid("target tensor"))?
        .clone();
    let mut state = [0.0_f32; 4];
    read_f32(&device, &target_tensor, &mut state)?;
    assert_eq!(state, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(arena.prefix_hits(), 1);
    Ok(())
}

#[test]
fn grow_pages_emits_cow_copies_and_rollback_restores_the_table() -> Result<()> {
    let device = HostDevice::default();
    let mut recipe = recipe();
    recipe.regions.push(StateRegion {
        kind: StateRegionKind::Tensor {
            tensor: TensorId::new(2)?,
            kind: StateKind::AttentionKv,
        },
        memory: StateMemory::KvBlock,
        extent: StateExtent::Fixed(2 * 4 * 2),
        element_bytes: 4,
        reset: StateReset::ReleaseLease,
    });
    let allocation = KvAllocation {
        blocks: 4,
        buffers: BTreeMap::from([(TensorId::new(2)?, device.allocate(4 * 2 * 4 * 2 * 4)?)]),
        widths: BTreeMap::from([(TensorId::new(2)?, 4)]),
        block_bytes: 64,
    };
    let mut arena = StateArena::new(recipe, config(), allocation)?;
    let first = arena.empty(&device, 8, OutputReadout::Logits)?;
    arena.insert_sequence(StateId::ONE, first)?;
    let lease = arena.allocate_kv_blocks(1)?;
    let sequence = arena
        .sequence_mut(StateId::ONE)
        .ok_or_else(|| Error::invalid("source"))?;
    sequence.record.tokens = vec![1];
    sequence.blocks = lease.clone();
    arena.update_table(&device, StateId::ONE)?;
    let second = StateId::new(2)?;
    arena.fork_sequence(&device, StateId::ONE, second, 8)?;
    while arena.transfers_pending(&device)? {}
    let task = ExecutionTask {
        next_prefix: None,
        plain_greedy: false,
        publish_prefix: None,
        request: RequestId::ONE,
        state: second,
        tokens: vec![1, 2].into(),
        sampling: None,
        generated_tokens: 0,
        media: None,
        stage: infer_core::StageId::ONE,
    };
    let undo = arena.begin_encoding(&[task])?;
    let mut copies = 0;
    arena.grow_pages(&device, second, 2, |_, _, _| {
        copies += 1;
        Ok(())
    })?;
    assert_eq!(copies, 2);
    assert_ne!(arena.sequences()[&second].blocks, lease);
    arena.rollback_encoding(&device, undo)?;
    assert_eq!(arena.sequences()[&second].blocks, lease);
    assert_eq!(arena.inflight_pins().len(), 0);
    Ok(())
}

#[test]
fn allocate_kv_prices_each_attention_state_at_the_configured_width() -> Result<()> {
    let device = HostDevice::default();
    let mut graph = DataflowGraph::default();
    let id = TensorId::new(3)?;
    graph.tensors.push(TensorSpec {
        id,
        shape: vec![2, 4],
        dtype: DType::F32,
        storage: TensorStorage::State {
            layer: 0,
            kind: StateKind::AttentionKv,
        },
    });
    let config = StateArenaConfig {
        kv_cache_blocks: Some(2),
        ..config()
    };
    let allocation = allocate_kv(&device, &graph, &config, 0, 0)?;
    assert_eq!(allocation.blocks, 2);
    assert_eq!(allocation.block_bytes, 2 * 4 * 2 * 4);
    assert_eq!(allocation.widths[&id], 4);
    assert_eq!(allocation.buffers[&id].byte_len(), 2 * 2 * 4 * 2 * 4);
    Ok(())
}

#[test]
fn greedy_readout_uses_finite_token_and_falls_back_to_logits() -> Result<()> {
    let device = HostDevice::default();
    let mut arena = arena()?;
    let sequence = arena.empty(&device, 8, OutputReadout::Logits)?;
    arena.insert_sequence(StateId::ONE, sequence)?;
    let sequence = arena
        .sequence_mut(StateId::ONE)
        .ok_or_else(|| Error::invalid("sequence"))?;
    sequence.record.tokens = vec![1, 2];
    let logits = sequence.logits.clone();
    write_f32(&device, &logits, &[5.0, 6.0, 7.0])?;
    let greedy = device.allocate((GREEDY_WORDS * 4 * 2) as u64)?;
    write_f32(&device, &greedy, &[f32::from_bits(11), 1.0])?;
    let mut pool = OutputPool::new(1, 4);
    let task = ReadoutTask {
        request: RequestId::ONE,
        state: StateId::ONE,
        readout: OutputReadout::Logits,
        start: 0,
        greedy: true,
    };
    let outputs = pool.read_outputs(
        &device,
        &mut arena,
        StepId::ONE,
        &[task],
        Some(&greedy),
        None,
    )?;
    assert_eq!(outputs[0].output.next_token, Some(11));
    assert_eq!(outputs[0].output.logits.len(), 0);

    write_f32(&device, &greedy, &[f32::from_bits(12), 0.0])?;
    let outputs = pool.read_outputs(
        &device,
        &mut arena,
        StepId::ONE,
        &[task],
        Some(&greedy),
        None,
    )?;
    assert_eq!(outputs[0].output.next_token, None);
    assert_eq!(outputs[0].output.logits, [5.0, 6.0, 7.0]);
    Ok(())
}

#[test]
fn probes_keep_fifo_eviction_order_and_hidden_layout() -> Result<()> {
    let device = HostDevice::default();
    let mut config = config();
    config.probe_bytes = 1 << 20;
    config.mixer_count = 2;
    let mut arena = arena_with(config)?;
    let sequence = arena.empty(&device, 8, OutputReadout::Logits)?;
    arena.insert_sequence(StateId::ONE, sequence)?;
    let sequence = arena
        .sequence_mut(StateId::ONE)
        .ok_or_else(|| Error::invalid("sequence"))?;
    sequence.record.tokens = vec![1, 2];
    let probes = sequence
        .probes
        .clone()
        .ok_or_else(|| Error::invalid("probe buffer"))?;
    write_f32(&device, &probes, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])?;
    let layers = BTreeMap::from([(OpId::new(1)?, 0), (OpId::new(2)?, 1)]);
    let sample_bytes = 2 * size_of::<f32>() + size_of::<LayerProbe>();
    let mut ring = ProbeRing::new(layers, sample_bytes as u64, 2, 2);
    let task = ReadoutTask {
        request: RequestId::ONE,
        state: StateId::ONE,
        readout: OutputReadout::Logits,
        start: 0,
        greedy: false,
    };
    let sequence = arena
        .sequence(StateId::ONE)
        .ok_or_else(|| Error::invalid("sequence"))?;
    ring.capture(&device, StepId::ONE, &task, sequence, 0)?;
    assert_eq!(ring.samples().len(), 1);
    assert_eq!(ring.dropped(), 3);
    let sample = ring
        .samples()
        .front()
        .ok_or_else(|| Error::invalid("sample"))?;
    assert_eq!(
        (sample.position, sample.layer, sample.hidden.as_slice()),
        (1, 1, &[6.0, 7.0][..])
    );

    let mut tail = ProbeRing::new(
        BTreeMap::from([(OpId::new(1)?, 0), (OpId::new(2)?, 1)]),
        1 << 20,
        2,
        2,
    );
    tail.capture(&device, StepId::ONE, &task, sequence, 1)?;
    assert_eq!(tail.samples().len(), 2);
    assert_eq!(
        tail.samples()
            .front()
            .ok_or_else(|| Error::invalid("sample"))?
            .position,
        1
    );

    write_f32(
        &device,
        &probes,
        &[0.0, 1.0, f32::NAN, 3.0, 4.0, 5.0, 6.0, 7.0],
    )?;
    let error = tail
        .capture(&device, StepId::ONE, &task, sequence, 0)
        .err()
        .ok_or_else(|| Error::invalid("non-finite probe expected"))?;
    assert_eq!(error.code, ErrorCode::Backend);
    Ok(())
}

#[test]
fn readout_modes_preserve_shapes_and_recycle_buffers() -> Result<()> {
    let device = HostDevice::default();
    for has_lm_head in [true, false] {
        let mut config = config();
        config.has_lm_head = has_lm_head;
        let mut arena = arena_with(config)?;
        let mut pool = OutputPool::new(2, 4);
        for (index, readout) in [
            OutputReadout::Full,
            OutputReadout::Pooled(infer_ir::Pooling::Mean),
            OutputReadout::None,
            OutputReadout::Logits,
        ]
        .into_iter()
        .enumerate()
        {
            let id = StateId::new(index as u64 + 1)?;
            let sequence = arena.empty(&device, 4, readout)?;
            arena.insert_sequence(id, sequence)?;
            let sequence = arena
                .sequence_mut(id)
                .ok_or_else(|| Error::invalid("sequence"))?;
            sequence.record.tokens = vec![1, 2, 3];
            let hidden = sequence.hidden.clone();
            let hidden_len = usize::try_from(hidden.byte_len() / 4)
                .map_err(|_| Error::invalid("hidden size"))?;
            let values = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
            write_f32(&device, &hidden, &values[..hidden_len])?;
            if has_lm_head {
                let logits = sequence.logits.clone();
                write_f32(&device, &logits, &[5.0, 6.0, 7.0])?;
            }
            let task = ReadoutTask {
                request: RequestId::ONE,
                state: id,
                readout,
                start: 0,
                greedy: false,
            };
            let outputs =
                pool.read_outputs(&device, &mut arena, StepId::ONE, &[task], None, None)?;
            let expected_rows = match readout {
                OutputReadout::Full => 3,
                OutputReadout::Pooled(_) => 1,
                OutputReadout::Logits | OutputReadout::None => 0,
            };
            assert_eq!(outputs[0].output.hidden.len(), expected_rows);
            let expected_logits =
                if has_lm_head && matches!(readout, OutputReadout::Full | OutputReadout::Logits) {
                    3
                } else {
                    0
                };
            assert_eq!(outputs[0].output.logits.len(), expected_logits);

            let output = outputs
                .into_iter()
                .next()
                .ok_or_else(|| Error::invalid("output"))?
                .output;
            pool.recycle_output(&mut arena, id, output);
            let sequence = arena
                .sequence(id)
                .ok_or_else(|| Error::invalid("sequence"))?;
            assert!(sequence.readback.is_some());
        }
    }

    let mut arena = arena()?;
    let sequence = arena.empty(&device, 4, OutputReadout::Logits)?;
    arena.insert_sequence(StateId::ONE, sequence)?;
    let mut pool = OutputPool::new(1, 4);
    pool.recycle_batch(Vec::with_capacity(32));
    let task = ReadoutTask {
        request: RequestId::ONE,
        state: StateId::ONE,
        readout: OutputReadout::Logits,
        start: 0,
        greedy: false,
    };
    let outputs = pool.read_outputs(&device, &mut arena, StepId::ONE, &[task], None, None)?;
    assert!(outputs.capacity() >= 32);
    Ok(())
}

#[test]
fn flight_commits_and_completes_one_ticket_with_cleanup() -> Result<()> {
    let device = HostDevice::default();
    let mut arena = arena()?;
    let sequence = arena.empty(&device, 8, OutputReadout::Full)?;
    arena.insert_sequence(StateId::ONE, sequence)?;
    let task = ExecutionTask {
        next_prefix: None,
        plain_greedy: false,
        publish_prefix: None,
        request: RequestId::ONE,
        state: StateId::ONE,
        tokens: vec![1, 2].into(),
        sampling: None,
        generated_tokens: 0,
        media: None,
        stage: infer_core::StageId::ONE,
    };
    let undo = arena.begin_encoding(from_ref(&task))?;
    let source = device.allocate(4)?;
    let destination = device.allocate(4)?;
    let run = [CopyRun {
        source_offset: 0,
        destination_offset: 0,
        bytes: 4,
    }];
    let fence = device.copy(
        &[BufferCopy {
            source: &source,
            destination: &destination,
            runs: &run,
        }],
        None,
    )?;
    let mut flight = StepFlight::new();
    let mut ticket = flight.commit_step(
        &mut arena,
        undo,
        StepCommit {
            step: StepId::ONE,
            tasks: from_ref(&task),
            starts: &[0],
            has_lm_head: true,
            dispatches: 1,
            pending_cache: Vec::new(),
        },
        move |_wake| fence,
    )?;
    assert!(flight.is_busy());
    assert_eq!(
        arena
            .sequence(StateId::ONE)
            .ok_or_else(|| Error::invalid("sequence"))?
            .record
            .tokens,
        [1, 2]
    );
    let mut pool = OutputPool::new(1, 4);
    let outputs = flight.poll(
        StepPoll {
            device: &device,
            arena: &mut arena,
            pool: &mut pool,
            greedy: None,
            probes: None,
        },
        &mut ticket,
        |_fence, _completed| Ok(None),
    )?;
    assert!(!flight.is_busy());
    assert!(ticket.is_done());
    assert_eq!(
        outputs.ok_or_else(|| Error::invalid("output"))?[0].request,
        RequestId::ONE
    );
    assert_eq!(flight.tokens_executed(), 2);
    let error = flight
        .poll(
            StepPoll {
                device: &device,
                arena: &mut arena,
                pool: &mut pool,
                greedy: None,
                probes: None,
            },
            &mut ticket,
            |_fence, _completed| Ok(None),
        )
        .err()
        .ok_or_else(|| Error::invalid("double poll expected to fail"))?;
    assert_eq!(error.code, ErrorCode::Invariant);
    Ok(())
}

#[test]
fn kv_idle_io_round_trips_f32_and_upload() -> Result<()> {
    let device = HostDevice::default();
    let buffer = device.allocate(16)?;
    device.write_kv_f32_idle(&buffer, KvElement::F32, 1, &[2.0, 3.0])?;
    let mut values = [0.0_f32; 2];
    device.read_kv_f32_idle(&buffer, KvElement::F32, 1, &mut values)?;
    assert_eq!(values, [2.0, 3.0]);
    assert!(
        device
            .write_kv_f32_idle(&buffer, KvElement::F32, 0, &[f32::NAN])
            .is_err()
    );
    let uploaded = device.upload_f32(&[4.0, 5.0])?;
    let mut values = [0.0_f32; 2];
    device.read_f32_idle(&uploaded, 0, &mut values)?;
    assert_eq!(values, [4.0, 5.0]);
    assert_eq!(
        KvElement::try_from(infer_ir::KvCacheEncoding::F32)?,
        KvElement::F32
    );
    Ok(())
}

fn checkpoint_model() -> ModelIr {
    ModelIr {
        id: ModelId::ONE,
        backbone: BackboneKind::Hybrid,
        vocab_size: 3,
        hidden_size: 2,
        max_sequence: 8,
        mixers: Vec::new(),
        feed_forward: FeedForward::Dense { intermediate: 4 },
        position: PositionSpec::Relative { relative_extent: 0 },
        norm_epsilon: 1e-6,
        norm_weight_offset: 1.0,
        heads: vec![Head::LanguageModel],
        modalities: vec![Modality::Text],
        state: Vec::new(),
        tied_embeddings: false,
        media_features: 0,
        embedding_dim: None,
        default_pooling: None,
        topology: None,
        ple: None,
    }
}

fn checkpoint_recipe() -> Result<(StateRecipe, TensorId)> {
    let mut recipe = recipe();
    let kv_id = TensorId::new(2)?;
    recipe.regions.push(StateRegion {
        kind: StateRegionKind::Tensor {
            tensor: kv_id,
            kind: StateKind::AttentionKv,
        },
        memory: StateMemory::KvBlock,
        extent: StateExtent::Fixed(2 * 4 * 2),
        element_bytes: 4,
        reset: StateReset::ReleaseLease,
    });
    Ok((recipe, kv_id))
}

fn checkpoint_allocation(device: &HostDevice, kv_id: TensorId) -> Result<KvAllocation<HostBuffer>> {
    Ok(KvAllocation {
        blocks: 4,
        buffers: BTreeMap::from([(kv_id, device.allocate(4 * 2 * 4 * 2 * 4)?)]),
        widths: BTreeMap::from([(kv_id, 4)]),
        block_bytes: 64,
    })
}

fn checkpoint_specs(kv_id: TensorId) -> BTreeMap<TensorId, TensorSpec> {
    BTreeMap::from([
        (
            TensorId::ONE,
            TensorSpec {
                id: TensorId::ONE,
                shape: vec![4],
                dtype: DType::F32,
                storage: TensorStorage::State {
                    layer: 0,
                    kind: StateKind::LinearAttention,
                },
            },
        ),
        (
            kv_id,
            TensorSpec {
                id: kv_id,
                shape: vec![4, 4],
                dtype: DType::F32,
                storage: TensorStorage::State {
                    layer: 0,
                    kind: StateKind::AttentionKv,
                },
            },
        ),
    ])
}

#[test]
fn checkpoint_capture_and_restore_round_trip_state_and_kv() -> Result<()> {
    let device = HostDevice::default();
    let (recipe, kv_id) = checkpoint_recipe()?;
    let config = config();
    let mut arena = StateArena::new(
        recipe.clone(),
        config.clone(),
        checkpoint_allocation(&device, kv_id)?,
    )?;
    let sequence = arena.empty(&device, 4, OutputReadout::Full)?;
    arena.insert_sequence(StateId::ONE, sequence)?;
    let sequence = arena
        .sequence_mut(StateId::ONE)
        .ok_or_else(|| Error::invalid("sequence"))?;
    sequence.record.tokens = vec![1, 2];
    let lease = arena.allocate_kv_blocks(1)?;
    let sequence = arena
        .sequence_mut(StateId::ONE)
        .ok_or_else(|| Error::invalid("sequence"))?;
    sequence.blocks = lease;
    let tensor = sequence.tensors[&TensorId::ONE].clone();
    write_f32(&device, &tensor, &[1.0, 2.0, 3.0, 4.0])?;
    let hidden = sequence.hidden.clone();
    write_f32(
        &device,
        &hidden,
        &[5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
    )?;
    let logits = sequence.logits.clone();
    write_f32(&device, &logits, &[13.0, 14.0, 15.0])?;
    arena.update_table(&device, StateId::ONE)?;
    let kv_buffer = arena
        .kv_buffer(kv_id)
        .ok_or_else(|| Error::invalid("kv"))?
        .clone();
    let kv_row = [1.0_f32, 2.0, 3.0, 4.0];
    let n = 2 * 4;
    let index = arena
        .sequence(StateId::ONE)
        .ok_or_else(|| Error::invalid("sequence"))?
        .blocks[0]
        .index as usize;
    device.write_kv_f32_idle(&kv_buffer, KvElement::F32, index * n, &kv_row)?;
    device.write_kv_f32_idle(
        &kv_buffer,
        KvElement::F32,
        arena.kv_capacity() * n + index * n,
        &kv_row,
    )?;
    let specs = checkpoint_specs(kv_id);
    let model = checkpoint_model();
    let saved = capture_sequence(
        &device,
        &arena,
        &specs,
        &model,
        KvElement::F32,
        arena
            .sequence(StateId::ONE)
            .ok_or_else(|| Error::invalid("sequence"))?,
    )?;
    assert_eq!(saved.tokens, [1, 2]);
    assert_eq!(saved.blocks.len(), 1);
    let mut restored_arena =
        StateArena::new(recipe, config, checkpoint_allocation(&device, kv_id)?)?;
    let mut shared = BTreeMap::new();
    let restored = restore_sequence(
        &device,
        &mut restored_arena,
        &specs,
        &model,
        KvElement::F32,
        &saved,
        4,
        &mut shared,
    )?;
    assert_eq!(restored.record.tokens, [1, 2]);
    assert_eq!(restored.blocks.len(), 1);
    let restored_tensor = restored.tensors[&TensorId::ONE].clone();
    let mut values = [0.0_f32; 4];
    read_f32(&device, &restored_tensor, &mut values)?;
    assert_eq!(values, [1.0, 2.0, 3.0, 4.0]);
    let restored_kv = restored_arena
        .kv_buffer(kv_id)
        .ok_or_else(|| Error::invalid("kv"))?
        .clone();
    let mut kv = [0.0_f32; 4];
    device.read_kv_f32_idle(
        &restored_kv,
        KvElement::F32,
        restored.blocks[0].index as usize * n,
        &mut kv,
    )?;
    assert_eq!(kv, kv_row);
    let mut invalid = saved.clone();
    invalid.hidden[0] = f32::NAN;
    assert!(
        validate_saved_sequence(&restored_arena, &specs, &model, &invalid, 4, &shared).is_err()
    );
    Ok(())
}

#[test]
fn checkpoint_capture_rejects_media_tagged_prefix_keys() -> Result<()> {
    let device = HostDevice::default();
    let (recipe, kv_id) = checkpoint_recipe()?;
    let config = config();
    let mut arena = StateArena::new(recipe, config, checkpoint_allocation(&device, kv_id)?)?;
    let prompt = TokenBuffer::from(vec![1, 2]);
    let plan = MediaPlan::from_items(
        &prompt,
        [(
            MediaItem {
                modality: Modality::Image,
                pixels: vec![1.0_f32; 4].into(),
                grid: (1, 2, 2),
                span: 1..2,
            },
            "sha256:checkpoint-media",
        )],
    )?;
    let sequence = arena.empty(&device, 4, OutputReadout::Full)?;
    arena.insert_sequence(StateId::ONE, sequence)?;
    let lease = arena.allocate_kv_blocks(1)?;
    let sequence = arena
        .sequence_mut(StateId::ONE)
        .ok_or_else(|| Error::invalid("sequence"))?;
    sequence.record.tokens = plan.identity().to_vec();
    sequence.blocks = lease;
    arena.update_table(&device, StateId::ONE)?;
    let specs = checkpoint_specs(kv_id);
    let model = checkpoint_model();
    let error = capture_sequence(
        &device,
        &arena,
        &specs,
        &model,
        KvElement::F32,
        arena
            .sequence(StateId::ONE)
            .ok_or_else(|| Error::invalid("sequence"))?,
    )
    .err()
    .ok_or_else(|| Error::invalid("media-tagged sequence must be rejected at save time"))?;
    assert_eq!(error.code, ErrorCode::Unsupported);

    // Restoring a foreign checkpoint containing media-tagged prefix keys is also rejected.
    let saved = SavedSequence {
        readout: OutputReadout::Full,
        capacity: 4,
        tokens: plan.identity().to_vec(),
        tensors: BTreeMap::new(),
        hidden: vec![0.0; 4],
        logits: vec![0.0; model.vocab_size],
        blocks: arena
            .sequence(StateId::ONE)
            .ok_or_else(|| Error::invalid("sequence"))?
            .blocks
            .clone(),
    };
    let shared = BTreeMap::new();
    let restore_err = validate_saved_sequence(&arena, &specs, &model, &saved, 4, &shared)
        .err()
        .ok_or_else(|| Error::invalid("media-tagged sequence must be rejected at restore time"))?;
    assert_eq!(restore_err.code, ErrorCode::InvalidInput);
    Ok(())
}

#[test]
fn executor_rejects_a_kv_element_width_mismatch() -> Result<()> {
    let make = |element: KvElement| {
        let device = HostDevice::default();
        let greedy = device.allocate(4)?;
        Executor::new(
            RuntimeState {
                device,
                arena: arena()?,
                flight: StepFlight::new(),
                completion_pool: OutputPool::new(1, 4),
                probes: ProbeRing::new(BTreeMap::new(), 1, 1, 1),
                greedy,
            },
            ModelBinding {
                model: checkpoint_model(),
                graph: DataflowGraph::default(),
                specs: BTreeMap::new(),
                identity: "host".to_owned(),
            },
            (),
            element,
        )
    };
    let executor = make(KvElement::F32)?;
    assert_eq!(executor.kv_element(), KvElement::F32);
    let error = make(KvElement::F16)
        .err()
        .ok_or_else(|| Error::invalid("width mismatch must be rejected"))?;
    assert_eq!(error.code, ErrorCode::InvalidInput);
    Ok(())
}
