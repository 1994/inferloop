//! [`Device`] over one Metal queue: shared buffers, blit copies and command-buffer fences.
use super::{MetalDevice, command_timing, wake_on_completion};
use infer_core::{Error, ErrorCode, Result};
use infer_gpu_api::{
    BufferCopy, CompletionWaker, Device, DeviceBuffer, DeviceProperties, FenceStatus,
    validate_copies,
};
use metal::{Buffer, BufferRef, CommandBuffer, CommandBufferRef, MTLCommandBufferStatus};
use std::ptr;

/// A shared-storage Metal buffer; clones retain the same allocation.
#[derive(Clone)]
pub struct MetalBuffer(Buffer);

impl DeviceBuffer for MetalBuffer {
    fn byte_len(&self) -> u64 {
        self.0.length()
    }
}

/// A committed command buffer. Metal retains every resource it references until completion.
pub struct MetalFence(CommandBuffer);

fn status(command: &CommandBufferRef) -> Result<FenceStatus> {
    match command.status() {
        MTLCommandBufferStatus::Completed => Ok(FenceStatus::Complete),
        MTLCommandBufferStatus::Error => Err(Error::new(
            ErrorCode::Backend,
            "Metal command buffer failed",
        )),
        _ => Ok(FenceStatus::Pending),
    }
}

fn same(a: &MetalBuffer, b: &MetalBuffer) -> bool {
    ptr::eq(
        ptr::from_ref::<BufferRef>(&a.0),
        ptr::from_ref::<BufferRef>(&b.0),
    )
}

impl Device for MetalDevice {
    type Buffer = MetalBuffer;
    type Fence = MetalFence;

    fn properties(&self) -> DeviceProperties {
        DeviceProperties {
            unified_memory: self.device.has_unified_memory(),
            max_buffer_bytes: self.device.max_buffer_length(),
        }
    }

    fn allocate(&self, bytes: u64) -> Result<MetalBuffer> {
        if bytes == 0 {
            return Err(Error::invalid("empty Metal allocation"));
        }
        let buffer = self.allocate_bytes(bytes)?;
        Self::clear_idle(&buffer)?;
        Ok(MetalBuffer(buffer))
    }

    fn write(&self, destination: &MetalBuffer, offset: u64, source: &[u8]) -> Result<()> {
        // Validate first, so a rejected write does not wait on the queue.
        infer_gpu_api::checked_range(offset, source.len() as u64, destination.byte_len())?;
        Device::synchronize(self)?;
        Self::write_bytes_idle(&destination.0, offset, source)
    }

    fn read(&self, source: &MetalBuffer, offset: u64, destination: &mut [u8]) -> Result<()> {
        infer_gpu_api::checked_range(offset, destination.len() as u64, source.byte_len())?;
        Device::synchronize(self)?;
        Self::read_bytes_idle(&source.0, offset, destination)
    }

    fn copy(
        &self,
        copies: &[BufferCopy<'_, MetalBuffer>],
        wake: Option<CompletionWaker>,
    ) -> Result<MetalFence> {
        validate_copies(copies, same)?;
        let command = self.queue.new_command_buffer().to_owned();
        let blit = command.new_blit_command_encoder();
        for copy in copies {
            for run in copy.runs {
                blit.copy_from_buffer(
                    &copy.source.0,
                    run.source_offset,
                    &copy.destination.0,
                    run.destination_offset,
                    run.bytes,
                );
            }
        }
        blit.end_encoding();
        if let Some(wake) = wake {
            wake_on_completion(&command, wake);
        }
        command.commit();
        Ok(MetalFence(command))
    }

    fn poll(&self, fence: &MetalFence) -> Result<FenceStatus> {
        status(&fence.0)
    }

    fn wait(&self, fence: &MetalFence) -> Result<()> {
        fence.0.wait_until_completed();
        status(&fence.0).map(|_| ())
    }

    fn elapsed_ns(&self, fence: &MetalFence) -> Option<u64> {
        (fence.0.status() == MTLCommandBufferStatus::Completed).then(|| command_timing(&fence.0).1)
    }

    /// Waits on an empty command buffer behind every earlier one; a failed earlier submission
    /// reports through its own fence.
    fn synchronize(&self) -> Result<()> {
        let command = self.queue.new_command_buffer();
        command.commit();
        command.wait_until_completed();
        status(command).map(|_| ())
    }
}
