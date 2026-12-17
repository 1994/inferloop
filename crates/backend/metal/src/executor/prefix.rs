//! Prefix responsibilities.
use super::{CachedPrefix, MetalBackend, MetalDevice, Sequence};
use infer_core::Result;

impl MetalBackend {
    pub(super) fn encode_pending_prefix(
        &self,
        command: &metal::CommandBufferRef,
        s: &Sequence,
    ) -> Result<()> {
        self.executor
            .arena
            .encode_pending_prefix(s, |source, destination, run| {
                MetalDevice::copy_bytes(
                    command,
                    source.raw(),
                    run.source_offset,
                    destination.raw(),
                    run.destination_offset,
                    run.bytes,
                )
            })
    }
    pub(super) fn cache_boundary(
        &self,
        command: &metal::CommandBufferRef,
        s: &Sequence,
        tokens: &[u32],
        remaining_bytes: u64,
    ) -> Result<Option<CachedPrefix>> {
        self.executor.arena.cache_boundary(
            &self.executor.device,
            s,
            tokens,
            remaining_bytes,
            |source, destination, run| {
                MetalDevice::copy_bytes(
                    command,
                    source.raw(),
                    run.source_offset,
                    destination.raw(),
                    run.destination_offset,
                    run.bytes,
                )
            },
        )
    }
}
