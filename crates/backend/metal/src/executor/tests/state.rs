use super::super::*;
use infer_executor::KvElement;
use infer_ir::{OutputReadout, StateMemory};
use infer_model_providers::default_registry;
use infer_spi::{BackendProvider, StateReservation};
use std::path::Path;
#[test]
fn physical_recipe_matches_real_buffers_and_reset_keeps_allocations() -> Result<()> {
    // A half-precision KV pool next to F32 recurrent state must be quoted at its own width.
    for kv_cache in [KvCacheEncoding::F32, KvCacheEncoding::F16] {
        recipe_matches_buffers(kv_cache)?;
    }
    Ok(())
}

fn recipe_matches_buffers(kv_cache: KvCacheEncoding) -> Result<()> {
    let mut package = infer_models::ModelPackage::open_with(
        default_registry()?,
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/qwen-hybrid-tiny"),
        infer_core::ModelId::ONE,
    )?;
    let mut backend = MetalBackend::from_package(
        &mut package,
        MetalConfig {
            block_size: 2,
            prefix_cache_bytes: Some(0),
            probe_bytes: 1 << 20,
            kv_cache,
            ..MetalConfig::default()
        },
    )?;
    assert_eq!(
        backend.executor.kv_element(),
        KvElement::try_from(kv_cache)?,
        "the pool stores the configured precision"
    );
    for (index, readout) in [
        OutputReadout::None,
        OutputReadout::Logits,
        OutputReadout::Full,
    ]
    .into_iter()
    .enumerate()
    {
        let id = StateId::new(index as u64 + 1)?;
        backend.reserve_state(id, StateReservation::for_readout(8, readout))?;
        let sequence = &backend.executor.arena.sequences()[&id];
        let bytes: u64 = sequence
            .tensors
            .values()
            .map(|buffer| buffer.raw().length())
            .chain([
                sequence.hidden.raw().length(),
                sequence.logits.raw().length(),
                sequence.page_table.raw().length(),
                sequence.token_buffer.raw().length(),
            ])
            .chain(sequence.probes.iter().map(|buffer| buffer.raw().length()))
            .sum();
        let layout = backend.executor.arena.state_recipe().layout(8, readout)?;
        assert_eq!(layout.private_bytes, bytes);
        assert_eq!(
            layout.kv_block_bytes,
            backend.executor.arena.kv_block_bytes()
        );
        let mut host = 0;
        backend
            .executor
            .arena
            .state_recipe()
            .visit(8, readout, |region| {
                if region.region.memory == StateMemory::HostMirror {
                    host += region.bytes;
                }
                Ok(())
            })?;
        assert_eq!(host, layout.host_bytes);
        let hidden = sequence.hidden.raw().contents();
        let table = sequence.page_table.raw().contents();
        let tokens = sequence.record.tokens.as_ptr();
        backend.reset_state(id)?;
        let sequence = &backend.executor.arena.sequences()[&id];
        assert_eq!(sequence.hidden.raw().contents(), hidden);
        assert_eq!(sequence.page_table.raw().contents(), table);
        assert_eq!(sequence.record.tokens.as_ptr(), tokens);
        assert_eq!(sequence.blocks.len(), 0);
        assert!(sequence.table_mirror.iter().all(|index| *index == u32::MAX));
        backend.release_state(id)?;
    }
    Ok(())
}
