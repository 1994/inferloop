//! [`Device`] over one Metal queue: shared buffers, blit copies and command-buffer fences.
use super::{MetalDevice, command_timing, wake_on_completion};
use infer_core::{Error, ErrorCode, Result};
use infer_executor::KvElement;
use infer_gpu_api::{
    BufferCopy, CompletionWaker, Device, DeviceBuffer, DeviceIdentity, DeviceProperties,
    FenceStatus, checked_range, validate_copies,
};
use metal::{Buffer, BufferRef, CommandBuffer, CommandBufferRef, MTLCommandBufferStatus};
use objc::rc::autoreleasepool;
use std::ptr;

/// Rejection for a buffer from another [`MetalDevice`], which a different queue may be using.
const FOREIGN_BUFFER: &str = "buffer belongs to another Metal device";
/// Rejection for a fence from another [`MetalDevice`].
const FOREIGN_FENCE: &str = "fence belongs to another Metal device";

/// A shared-storage Metal buffer; clones retain the same allocation.
#[derive(Clone)]
pub struct MetalBuffer {
    buffer: Buffer,
    owner: DeviceIdentity,
}

impl DeviceBuffer for MetalBuffer {
    fn byte_len(&self) -> u64 {
        self.buffer.length()
    }
}

impl MetalBuffer {
    /// The raw Metal allocation, for kernel bindings and same-command-buffer blits inside the
    /// Metal backend. Ownership remains with this shared `MetalBuffer` handle.
    pub(crate) const fn raw(&self) -> &Buffer {
        &self.buffer
    }

    /// Wrap an allocation this device just created.
    pub(crate) const fn from_buffer(buffer: Buffer, owner: DeviceIdentity) -> Self {
        Self { buffer, owner }
    }
}

/// A committed command buffer. Its queue retains it, and every resource it references, until
/// it completes; dropping this handle changes nothing.
pub struct MetalFence {
    command: CommandBuffer,
    owner: DeviceIdentity,
}

impl MetalFence {
    /// The committed command buffer, for backend timing and trace hooks.
    pub(crate) fn raw(&self) -> &CommandBufferRef {
        &self.command
    }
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
        ptr::from_ref::<BufferRef>(&a.buffer),
        ptr::from_ref::<BufferRef>(&b.buffer),
    )
}

impl MetalDevice {
    /// Attach the completion waker and commit one command buffer as this device's fence.
    pub(crate) fn commit_command(
        &self,
        command: CommandBuffer,
        wake: Option<CompletionWaker>,
    ) -> MetalFence {
        if let Some(wake) = wake {
            wake_on_completion(&command, wake);
        }
        command.commit();
        MetalFence {
            command,
            owner: self.identity,
        }
    }
    /// The command buffer behind a fence this device issued.
    fn own_fence<'a>(&self, fence: &'a MetalFence) -> Result<&'a CommandBufferRef> {
        self.identity.check(fence.owner, FOREIGN_FENCE)?;
        Ok(&fence.command)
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
        Ok(MetalBuffer {
            buffer,
            owner: self.identity,
        })
    }

    fn write(&self, destination: &MetalBuffer, offset: u64, source: &[u8]) -> Result<()> {
        self.identity.check(destination.owner, FOREIGN_BUFFER)?;
        checked_range(offset, source.len() as u64, destination.byte_len())?;
        if source.is_empty() {
            return Ok(());
        }
        Device::synchronize(self)?;
        Self::write_bytes_idle(&destination.buffer, offset, source)
    }

    fn read(&self, source: &MetalBuffer, offset: u64, destination: &mut [u8]) -> Result<()> {
        self.identity.check(source.owner, FOREIGN_BUFFER)?;
        checked_range(offset, destination.len() as u64, source.byte_len())?;
        if destination.is_empty() {
            return Ok(());
        }
        Device::synchronize(self)?;
        Self::read_bytes_idle(&source.buffer, offset, destination)
    }

    fn copy(
        &self,
        copies: &[BufferCopy<'_, MetalBuffer>],
        wake: Option<CompletionWaker>,
    ) -> Result<MetalFence> {
        for copy in copies {
            self.identity.check(copy.source.owner, FOREIGN_BUFFER)?;
            self.identity
                .check(copy.destination.owner, FOREIGN_BUFFER)?;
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
                        &copy.source.buffer,
                        run.source_offset,
                        &copy.destination.buffer,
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
            owner: self.identity,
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

impl infer_executor::IdleBufferIo for MetalDevice {
    fn clear_idle(&self, buffer: &MetalBuffer) -> Result<()> {
        self.identity.check(buffer.owner, FOREIGN_BUFFER)?;
        Self::clear_idle(&buffer.buffer)
    }

    fn write_u32_idle(&self, buffer: &MetalBuffer, offset: usize, values: &[u32]) -> Result<()> {
        self.identity.check(buffer.owner, FOREIGN_BUFFER)?;
        Self::write_indices_range_idle(&buffer.buffer, offset, values)
    }

    fn read_f32_idle(&self, buffer: &MetalBuffer, offset: usize, output: &mut [f32]) -> Result<()> {
        self.identity.check(buffer.owner, FOREIGN_BUFFER)?;
        Self::read_into_idle(&buffer.buffer, offset, output)
    }

    fn read_kv_f32_idle(
        &self,
        buffer: &MetalBuffer,
        element: KvElement,
        offset: usize,
        output: &mut [f32],
    ) -> Result<()> {
        self.identity.check(buffer.owner, FOREIGN_BUFFER)?;
        Self::read_kv_into_idle(&buffer.buffer, element, offset, output)
    }

    fn write_kv_f32_idle(
        &self,
        buffer: &MetalBuffer,
        element: KvElement,
        offset: usize,
        values: &[f32],
    ) -> Result<()> {
        self.identity.check(buffer.owner, FOREIGN_BUFFER)?;
        Self::write_kv_idle(&buffer.buffer, element, offset, values)
    }

    fn upload_f32(&self, values: &[f32]) -> Result<MetalBuffer> {
        if values.is_empty() {
            return Err(Error::invalid("empty F32 upload"));
        }
        self.upload_metal(values)
    }
}
