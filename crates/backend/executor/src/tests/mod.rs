use super::*;
use infer_backend_conformance::host_device::{HostBuffer, HostDevice};
use infer_core::{Error, RequestId, Result, StateId, TensorId};
use infer_gpu_api::{BufferCopy, CopyRun, Device, DeviceBuffer};
use infer_ir::{
    DType, DataflowGraph, ExecutionTask, OutputReadout, StateExtent, StateKind, StateMemory,
    StateRecipe, StateRegion, StateRegionKind, StateReset, TensorSpec, TensorStorage,
};
use std::collections::BTreeMap;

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
    let allocation = KvAllocation {
        blocks: 0,
        buffers: BTreeMap::new(),
        widths: BTreeMap::new(),
        block_bytes: 0,
    };
    StateArena::new(recipe(), config(), allocation)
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
        assert_eq!(sequence.tokens.len(), 0);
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
    assert_eq!(child.tokens, source.tokens);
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
    source.tokens = vec![1, 2];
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
    source.tokens = vec![1, 2];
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
    sequence.tokens = vec![1];
    sequence.blocks = lease.clone();
    arena.update_table(&device, StateId::ONE)?;
    let second = StateId::new(2)?;
    arena.fork_sequence(&device, StateId::ONE, second, 8)?;
    while arena.transfers_pending(&device)? {}
    let task = ExecutionTask {
        plain_greedy: false,
        publish_prefix: None,
        request: RequestId::ONE,
        state: second,
        tokens: vec![1, 2].into(),
        sampling: None,
        generated_tokens: 0,
        media: None,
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
