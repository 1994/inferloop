//! A launch of a loaded PTX kernel over contract buffers, recorded as a [`Foreign`] call.
//!
//! Hand-written kernels outside the kernel families launch through this, so their callers pass
//! buffers and the graph keeps their memory alive through each buffer's owner.
use super::super::driver::{Function, trace};
use crate::contract::buffer::{Buffer, Owner};
use crate::contract::recording::{Foreign, Recording};
use infer_core::{Error, Result};
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

/// One by-value kernel parameter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Argument {
    /// A device address, passed as a 64-bit pointer.
    Address(u64),
    U32(u32),
    I32(i32),
    F32(f32),
    /// Index into `KernelLaunch::blobs` for a by-value struct parameter.
    Blob(usize),
}

impl Argument {
    /// The address of `buffer`, whose constructor already guarantees the memory a launch needs.
    #[must_use]
    pub const fn buffer<T>(buffer: Buffer<'_, T>) -> Self {
        Self::Address(buffer.address())
    }
}

/// One launch of `function` on the stream it is pinned to.
pub struct KernelLaunch {
    function: Arc<Function>,
    stream: usize,
    grid: (u32, u32, u32),
    threads: (u32, u32, u32),
    shared_mem_bytes: u32,
    arguments: Vec<Argument>,
    blobs: Vec<Vec<u64>>,
    blob_bytes: Vec<usize>,
    dependent: bool,
}

impl KernelLaunch {
    /// A one-dimensional launch of `grid` blocks of `threads`, valid only on `stream`.
    ///
    /// # Safety
    /// `arguments` must match the kernel's parameters in number, order and type. Each
    /// [`Argument::Address`] must address memory the kernel may access as its signature implies,
    /// valid until every replay of the recording graph has finished; [`Argument::buffer`] of a
    /// buffer the graph keeps alive satisfies this.
    #[expect(
        unsafe_code,
        reason = "The constructor states the signature contract, so enqueueing can be safe"
    )]
    #[must_use]
    pub const unsafe fn new(
        function: Arc<Function>,
        stream: usize,
        grid: u32,
        threads: u32,
        arguments: Vec<Argument>,
    ) -> Self {
        Self {
            function,
            stream,
            grid: (grid, 1, 1),
            threads: (threads, 1, 1),
            shared_mem_bytes: 0,
            arguments,
            blobs: Vec::new(),
            blob_bytes: Vec::new(),
            dependent: false,
        }
    }

    /// Override the grid dimensions for 2D/3D launches.
    #[must_use]
    pub const fn with_grid_3d(mut self, grid: (u32, u32, u32)) -> Self {
        self.grid = grid;
        self
    }

    /// Override the thread-block dimensions for 2D/3D thread layouts.
    #[must_use]
    pub const fn with_threads_3d(mut self, threads: (u32, u32, u32)) -> Self {
        self.threads = threads;
        self
    }

    /// Request `bytes` of dynamic shared memory on launch.
    #[must_use]
    pub const fn with_shared_mem(mut self, bytes: u32) -> Self {
        self.shared_mem_bytes = bytes;
        self
    }

    /// Append a by-value struct parameter blob to the kernel argument list (8-byte aligned).
    ///
    /// # Safety
    /// `bytes` must match the next expected kernel parameter in size, alignment and layout.
    #[expect(
        unsafe_code,
        reason = "The caller states the by-value struct layout contract, so enqueueing can be safe"
    )]
    #[must_use]
    pub unsafe fn with_struct_argument(mut self, bytes: &[u8]) -> Self {
        let index = self.blobs.len();
        self.blobs.push(pack_aligned_words(bytes));
        self.blob_bytes.push(bytes.len());
        self.arguments.push(Argument::Blob(index));
        self
    }

    /// Request programmatic dependent launch serialization on `SM_90+`.
    ///
    /// # Safety
    /// As for [`Self::new`]; the kernel must execute `griddepcontrol.wait` before reading dependent
    /// predecessor outputs.
    #[expect(
        unsafe_code,
        reason = "Overlapping a grid with its predecessor is sound only for kernels that wait first"
    )]
    #[must_use]
    pub const unsafe fn dependent(mut self) -> Self {
        self.dependent = true;
        self
    }

    /// What a graph recording this launch must hold: the module behind its function.
    #[must_use]
    pub fn owner(&self) -> Owner {
        Arc::clone(&self.function) as Owner
    }

    /// Enqueue the launch on `stream`, which must be the stream it was made for.
    /// # Errors
    /// Rejects another stream, or returns the driver's refusal.
    #[expect(
        unsafe_code,
        reason = "Each parameter pointer addresses a live argument of this call, whose signature `new` made the caller vouch for"
    )]
    pub fn enqueue_on(self, stream: *mut c_void) -> Result<()> {
        let Self {
            function,
            stream: expected_stream,
            grid,
            threads,
            shared_mem_bytes,
            mut arguments,
            mut blobs,
            blob_bytes,
            dependent,
        } = self;
        if stream as usize != expected_stream {
            return Err(Error::invalid("kernel launch stream mismatch"));
        }
        let tracing = trace::is_capturing_stream(stream as usize);
        let recorded_args = tracing.then(|| recorded_arguments(&arguments, &blob_bytes));
        let mut parameters: Vec<*mut c_void> = arguments
            .iter_mut()
            .map(|argument| match argument {
                Argument::Address(value) => ptr::from_mut(value).cast(),
                Argument::U32(value) => ptr::from_mut(value).cast(),
                Argument::I32(value) => ptr::from_mut(value).cast(),
                Argument::F32(value) => ptr::from_mut(value).cast(),
                Argument::Blob(index) => blobs[*index].as_mut_ptr().cast(),
            })
            .collect();
        let typed_guard = tracing.then(trace::enter_typed_launch);
        // SAFETY: `parameters` points into `arguments` and `blobs`, both alive for the call, and
        // `new` / `with_struct_argument`'s contracts cover their types and addresses; the stream
        // is the one `new` was given, which its caller took from a live device.
        let outcome = unsafe {
            function.launch_on_with_options(
                stream.cast(),
                grid,
                threads,
                shared_mem_bytes,
                dependent,
                &mut parameters,
            )
        };
        drop(typed_guard);
        outcome?;
        if let Some(args) = recorded_args {
            trace::record_typed_launch(
                stream as usize,
                function.name(),
                grid,
                threads,
                shared_mem_bytes,
                dependent,
                args,
            );
        }
        Ok(())
    }
}

fn recorded_arguments(arguments: &[Argument], blob_bytes: &[usize]) -> Vec<trace::RecordedArg> {
    arguments
        .iter()
        .map(|argument| match *argument {
            Argument::Address(value) => trace::RecordedArg::Address {
                non_null: value != 0,
            },
            Argument::U32(value) => trace::RecordedArg::U32(value),
            Argument::I32(value) => trace::RecordedArg::I32(value),
            Argument::F32(value) => trace::RecordedArg::F32Bits(value.to_bits()),
            Argument::Blob(index) => {
                trace::RecordedArg::StructBytes(blob_bytes.get(index).copied().unwrap_or(0))
            }
        })
        .collect()
}

impl Foreign for KernelLaunch {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        self.enqueue_on(stream)
    }
}

/// Safe kernel launch specification recorded through [`Recording`] or [`super::Operation`].
///
/// The type keeps caller code above `aot/runtime` free of `unsafe` launch boilerplate while
/// holding the kernel [`Function`] and explicit owner list alive for the capture/operation.
pub struct LaunchSpec {
    function: Arc<Function>,
    expected_stream: Option<usize>,
    grid: (u32, u32, u32),
    threads: (u32, u32, u32),
    shared_mem_bytes: u32,
    arguments: Vec<Argument>,
    struct_args: Vec<Vec<u8>>,
    dependent: bool,
}

impl LaunchSpec {
    /// Construct a 3D launch specification over validated [`Argument`] operands.
    #[must_use]
    pub const fn new(
        function: Arc<Function>,
        grid: (u32, u32, u32),
        threads: (u32, u32, u32),
        arguments: Vec<Argument>,
    ) -> Self {
        Self {
            function,
            expected_stream: None,
            grid,
            threads,
            shared_mem_bytes: 0,
            arguments,
            struct_args: Vec::new(),
            dependent: false,
        }
    }

    /// Construct a 1D launch specification over validated [`Argument`] operands.
    #[must_use]
    pub const fn grid_1d(
        function: Arc<Function>,
        grid: u32,
        threads: u32,
        arguments: Vec<Argument>,
    ) -> Self {
        Self::new(function, (grid, 1, 1), (threads, 1, 1), arguments)
    }

    /// Require enqueueing on the exact stream identifier recorded by the caller.
    #[must_use]
    pub const fn pinned_to_stream(mut self, stream: usize) -> Self {
        self.expected_stream = Some(stream);
        self
    }

    /// Request `bytes` of dynamic shared memory for this launch.
    #[must_use]
    pub const fn with_shared_mem(mut self, bytes: u32) -> Self {
        self.shared_mem_bytes = bytes;
        self
    }

    /// Append a by-value struct parameter after `arguments` and the structs appended before it.
    #[must_use]
    pub fn with_struct_argument(mut self, bytes: Vec<u8>) -> Self {
        self.struct_args.push(bytes);
        self
    }

    /// Enable programmatic dependent launch serialization on `SM_90+` when `dependent` is true.
    #[must_use]
    pub const fn with_dependent(mut self, dependent: bool) -> Self {
        self.dependent = dependent;
        self
    }

    /// Module/function owner that captures and operations must retain for this launch.
    #[must_use]
    pub fn owner(&self) -> Owner {
        Arc::clone(&self.function) as Owner
    }

    /// Enqueue this launch directly on `stream`.
    ///
    /// # Errors
    /// Rejects a mismatched pinned stream or returns the driver's refusal.
    #[expect(
        unsafe_code,
        reason = "Centralizes KernelLaunch construction at the audited runtime launch boundary"
    )]
    pub fn enqueue_on_stream(self, stream: *mut c_void) -> Result<()> {
        let expected_stream = self.expected_stream.unwrap_or(stream as usize);
        // SAFETY: callers validate buffer operands and parameter layouts through contract types
        // and retain all operand owners across recording replay or async operation completion.
        let mut launch =
            unsafe { KernelLaunch::new(self.function, expected_stream, 1, 1, self.arguments) }
                .with_grid_3d(self.grid)
                .with_threads_3d(self.threads)
                .with_shared_mem(self.shared_mem_bytes);
        for bytes in self.struct_args {
            // SAFETY: struct parameter bytes match the kernel ABI's by-value parameter size/layout.
            launch = unsafe { launch.with_struct_argument(&bytes) };
        }
        let launch = if self.dependent {
            // SAFETY: caller sets `dependent` only when preceded by SM90+ PDL predecessor sync.
            unsafe { launch.dependent() }
        } else {
            launch
        };
        launch.enqueue_on(stream)
    }

    /// Enqueue this launch directly on `stream` identified by its integer handle.
    ///
    /// # Errors
    /// Returns driver launch failures.
    pub fn enqueue_on_stream_id(self, stream: usize) -> Result<()> {
        self.enqueue_on_stream(stream as *mut c_void)
    }

    /// Record this launch into `recording`, retaining `owners` plus the launch function owner.
    ///
    /// # Errors
    /// Returns recording or driver failures.
    pub fn record(self, recording: &Recording<'_>, mut owners: Vec<Owner>) -> Result<()> {
        owners.push(self.owner());
        recording.foreign(self, owners)
    }

    /// Record a sequence of launches as a single [`Foreign`] graph node, retaining `owners` plus
    /// every launch function owner.
    ///
    /// # Errors
    /// Returns recording or driver failures.
    pub fn record_sequence(
        launches: Vec<Self>,
        recording: &Recording<'_>,
        mut owners: Vec<Owner>,
    ) -> Result<()> {
        for launch in &launches {
            owners.push(launch.owner());
        }
        recording.foreign(LaunchSequence(launches), owners)
    }
}

impl Foreign for LaunchSpec {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        self.enqueue_on_stream(stream)
    }
}

struct LaunchSequence(Vec<LaunchSpec>);

impl Foreign for LaunchSequence {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        for launch in self.0 {
            launch.enqueue_on_stream(stream)?;
        }
        Ok(())
    }
}

fn pack_aligned_words(bytes: &[u8]) -> Vec<u64> {
    let word_bytes = size_of::<u64>();
    let mut words = Vec::with_capacity(bytes.len().div_ceil(word_bytes));
    let mut chunks = bytes.chunks_exact(word_bytes);
    for chunk in &mut chunks {
        let mut word = [0u8; size_of::<u64>()];
        word.copy_from_slice(chunk);
        words.push(u64::from_ne_bytes(word));
    }
    let remainder = chunks.remainder();
    if !remainder.is_empty() {
        let mut word = [0u8; size_of::<u64>()];
        word[..remainder.len()].copy_from_slice(remainder);
        words.push(u64::from_ne_bytes(word));
    }
    words
}
