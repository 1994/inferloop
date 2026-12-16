//! [`Device`] over one Metal queue: shared buffers, blit copies and command-buffer fences.
use super::{MetalDevice, command_timing, wake_on_completion};
use infer_core::{Error, ErrorCode, Result};
use infer_gpu_api::{
    BufferCopy, CompletionWaker, Device, DeviceBuffer, DeviceProperties, FenceStatus,
    checked_range, validate_copies,
};
use metal::{
    Buffer, BufferRef, CommandBuffer, CommandBufferRef, CommandQueueRef, DeviceRef,
    MTLCommandBufferStatus,
};
use objc::rc::autoreleasepool;
use std::ptr;

/// A shared-storage Metal buffer; clones retain the same allocation.
#[derive(Clone)]
pub struct MetalBuffer(Buffer);

impl DeviceBuffer for MetalBuffer {
    fn byte_len(&self) -> u64 {
        self.0.length()
    }
}

/// A committed command buffer. Its queue retains it, and every resource it references, until
/// it completes; dropping this handle changes nothing.
pub struct MetalFence {
    command: CommandBuffer,
    /// The submitting queue, compared by address only.
    queue: usize,
}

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

/// Wait for `command` and require that it completed.
fn completed(command: &CommandBufferRef) -> Result<()> {
    command.wait_until_completed();
    match status(command)? {
        FenceStatus::Complete => Ok(()),
        FenceStatus::Pending => Err(Error::invariant(
            "Metal command buffer pending after its wait",
        )),
    }
}

fn same(a: &MetalBuffer, b: &MetalBuffer) -> bool {
    ptr::eq(
        ptr::from_ref::<BufferRef>(&a.0),
        ptr::from_ref::<BufferRef>(&b.0),
    )
}

impl MetalDevice {
    fn queue_address(&self) -> usize {
        ptr::from_ref::<CommandQueueRef>(&self.queue).addr()
    }

    fn own_buffer(&self, buffer: &MetalBuffer) -> Result<()> {
        if ptr::eq(
            ptr::from_ref::<DeviceRef>(buffer.0.device()),
            ptr::from_ref::<DeviceRef>(&self.device),
        ) {
            Ok(())
        } else {
            Err(Error::invalid("buffer belongs to another Metal device"))
        }
    }

    fn own_fence<'a>(&self, fence: &'a MetalFence) -> Result<&'a CommandBufferRef> {
        if fence.queue == self.queue_address() {
            Ok(&fence.command)
        } else {
            Err(Error::invalid("fence belongs to another Metal queue"))
        }
    }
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
        self.own_buffer(destination)?;
        checked_range(offset, source.len() as u64, destination.byte_len())?;
        if source.is_empty() {
            return Ok(());
        }
        Device::synchronize(self)?;
        Self::write_bytes_idle(&destination.0, offset, source)
    }

    fn read(&self, source: &MetalBuffer, offset: u64, destination: &mut [u8]) -> Result<()> {
        self.own_buffer(source)?;
        checked_range(offset, destination.len() as u64, source.byte_len())?;
        if destination.is_empty() {
            return Ok(());
        }
        Device::synchronize(self)?;
        Self::read_bytes_idle(&source.0, offset, destination)
    }

    fn copy(
        &self,
        copies: &[BufferCopy<'_, MetalBuffer>],
        wake: Option<CompletionWaker>,
    ) -> Result<MetalFence> {
        for copy in copies {
            self.own_buffer(copy.source)?;
            self.own_buffer(copy.destination)?;
        }
        validate_copies(copies, same)?;
        // The command buffer and encoder are autoreleased; a long-lived owner thread has no
        // outer pool to drain them.
        let command = autoreleasepool(|| {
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
            command
        });
        Ok(MetalFence {
            command,
            queue: self.queue_address(),
        })
    }

    fn poll(&self, fence: &MetalFence) -> Result<FenceStatus> {
        status(self.own_fence(fence)?)
    }

    fn wait(&self, fence: &MetalFence) -> Result<()> {
        completed(self.own_fence(fence)?)
    }

    fn elapsed_ns(&self, fence: &MetalFence) -> Result<Option<u64>> {
        let command = self.own_fence(fence)?;
        Ok((command.status() == MTLCommandBufferStatus::Completed)
            .then(|| command_timing(command).1))
    }

    fn synchronize(&self) -> Result<()> {
        autoreleasepool(|| {
            let command = self.queue.new_command_buffer();
            command.commit();
            completed(command)
        })
    }
}
