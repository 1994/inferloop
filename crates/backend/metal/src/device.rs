//! The only raw shared-memory boundary; model/runtime code remains safe Rust.
#![allow(
    unsafe_code,
    reason = "Metal FFI and shared GPU buffers are confined to this audited device boundary"
)]
// objc 0.2's selector macro predates Cargo's checked feature names.
#![allow(
    unexpected_cfgs,
    reason = "objc 0.2 selector macros emit a legacy cargo-clippy feature check"
)]
use crate::constants::F32_BYTES;
use crate::constants::F32_BYTES_U64;
use crate::constants::MAX_DECODE_THREADGROUP;
use crate::constants::NANOS_PER_SECOND;
use crate::constants::TILED_PREFILL_SIMD_WIDTH;
use crate::constants::TILED_PREFILL_THREADGROUP;
use crate::constants::TILED_PREFILL_TILE_COLUMNS;
use crate::constants::TILED_PREFILL_TILE_ROWS;
use crate::constants::{
    ATTENTION_LANE_DIMS, ATTENTION_SIMDGROUPS, DELTA_MAX_KEY_DIM, GEMV_OUTPUTS, GEMV_ROWS,
    MAX_SIMDGROUPS, MMA_DEPTH, MMA_MIN_ROWS, MMA_OUTPUTS, MMA_THREADS, MMA_TOKENS, SIMD_LANES,
};
use infer_core::{Error, ErrorCode, Result};
use infer_ir::{AffineFormat, GroupedIntFormat};
use infer_kernel_api::abi::{Binding, INPUT_SLOTS, RowSpan, StorageEncoding, header};
use metal::{
    Buffer, BufferRef, CommandBufferRef, CommandQueue, CompileOptions, ComputeCommandEncoderRef,
    ComputePipelineState, Device, MTLResourceOptions, MTLSize, objc,
};
use std::borrow::Cow;
use std::fmt::Write as _;
use std::ptr::copy_nonoverlapping;
use std::ptr::write_bytes;
use std::slice::from_raw_parts;

/// The kernel-name suffix of a weight storage.
fn storage_label(encoding: StorageEncoding) -> String {
    match encoding {
        StorageEncoding::F32 => "f32".into(),
        StorageEncoding::Bf16 => "bf16".into(),
        StorageEncoding::F16 => "f16".into(),
        StorageEncoding::Grouped(format) => format.label().into(),
        StorageEncoding::Affine(format) => format.label(),
    }
}
/// Most parameter words any kernel ABI block holds.
const MAX_ARGS_WORDS: usize = 8;
/// Dense storages with a matrix-unit projection, in pipeline-table order before the grouped ones.
const MATRIX_DENSE: [StorageEncoding; 3] = [
    StorageEncoding::F32,
    StorageEncoding::Bf16,
    StorageEncoding::F16,
];

/// A compiled MSL entry point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pipeline {
    Embedding,
    Linear,
    LinearVectorF32,
    LinearVectorBf16,
    LinearVectorF16,
    LinearRowsF32,
    LinearRowsBf16,
    LinearRowsF16,
    LinearPrefill,
    Norm,
    Split,
    Rope,
    KvAppend,
    Attention,
    Conv,
    Delta,
    GatedNorm,
    Unary,
    Binary,
    MoeRoute,
    MoeCombine,
    Scale,
    /// Routed expert projection over an expert bank, by bank storage.
    ExpertLinear(StorageEncoding),
    /// Block-quantized (GGML grouped or MLX affine) projection over one token row per
    /// threadgroup row.
    LinearBlocks(StorageEncoding),
    /// Block-quantized projection over `GEMV_ROWS` token rows per threadgroup.
    LinearBlocksRows(StorageEncoding),
    /// Matrix-unit projection tile for multi-row dispatches, by weight storage.
    LinearMatrix(StorageEncoding),
}
/// Weight storages stored as whole blocks per row, in pipeline-table order.
fn block_encodings() -> impl Iterator<Item = StorageEncoding> {
    GroupedIntFormat::ALL
        .into_iter()
        .map(StorageEncoding::Grouped)
        .chain(AffineFormat::ALL.into_iter().map(StorageEncoding::Affine))
}
impl Pipeline {
    const DENSE: [Self; 22] = [
        Self::Embedding,
        Self::Linear,
        Self::LinearVectorF32,
        Self::LinearVectorBf16,
        Self::LinearVectorF16,
        Self::LinearRowsF32,
        Self::LinearRowsBf16,
        Self::LinearRowsF16,
        Self::LinearPrefill,
        Self::Norm,
        Self::Split,
        Self::Rope,
        Self::KvAppend,
        Self::Attention,
        Self::Conv,
        Self::Delta,
        Self::GatedNorm,
        Self::Unary,
        Self::Binary,
        Self::MoeRoute,
        Self::MoeCombine,
        Self::Scale,
    ];
    /// Every compiled entry point, in table order.
    fn all() -> impl Iterator<Item = Self> {
        Self::DENSE
            .into_iter()
            .chain(block_encodings().flat_map(|encoding| {
                [
                    Self::LinearBlocks(encoding),
                    Self::LinearBlocksRows(encoding),
                ]
            }))
            .chain(
                MATRIX_DENSE
                    .into_iter()
                    .chain(block_encodings())
                    .map(Self::LinearMatrix),
            )
            .chain(
                MATRIX_DENSE
                    .into_iter()
                    .chain(block_encodings())
                    .map(Self::ExpertLinear),
            )
    }
    /// Position in the compiled pipeline table; resolved when a dispatch is prepared.
    fn slot(self) -> Result<usize> {
        Self::all()
            .position(|candidate| candidate == self)
            .ok_or_else(|| Error::invariant("pipeline missing from the compiled table"))
    }
    /// Whether every work item advances all token rows itself, so the grid does not grow with
    /// the row count (recurrent kernels that must see rows in order).
    const fn sequential(self) -> bool {
        matches!(self, Self::Conv | Self::Delta)
    }
    /// Whether one threadgroup cooperates on each work item (`items` counts threadgroups).
    const fn grouped(self) -> bool {
        matches!(
            self,
            Self::LinearVectorF32
                | Self::LinearVectorBf16
                | Self::LinearVectorF16
                | Self::LinearRowsF32
                | Self::LinearRowsBf16
                | Self::LinearRowsF16
                | Self::LinearBlocks(_)
                | Self::LinearBlocksRows(_)
                | Self::ExpertLinear(_)
                | Self::Norm
                | Self::GatedNorm
                | Self::Attention
                | Self::Delta
        )
    }
    /// The kernel a multi-row dispatch runs instead, with the token rows one threadgroup covers:
    /// each projection pairs with a multi-row kernel of the same accumulation order.
    const fn multi_row(self) -> Option<(Self, u64)> {
        match self {
            Self::Linear => Some((Self::LinearPrefill, TILED_PREFILL_TILE_ROWS)),
            Self::LinearVectorF32 => Some((Self::LinearRowsF32, GEMV_ROWS)),
            Self::LinearVectorBf16 => Some((Self::LinearRowsBf16, GEMV_ROWS)),
            Self::LinearVectorF16 => Some((Self::LinearRowsF16, GEMV_ROWS)),
            Self::LinearBlocks(encoding) => Some((Self::LinearBlocksRows(encoding), GEMV_ROWS)),
            _ => None,
        }
    }
    /// Whether each output row depends only on the same input row and on weights, so rows of
    /// different sequences can share one launch. Kernels that read per-sequence tokens,
    /// positions, page tables or recurrent state launch once per sequence.
    pub const fn row_independent(self) -> bool {
        !matches!(
            self,
            Self::Embedding
                | Self::Rope
                | Self::KvAppend
                | Self::Attention
                | Self::Conv
                | Self::Delta
        )
    }
    /// Whether the kernel writes only the bound state (the KV append), not a node output.
    pub const fn writes_state_only(self) -> bool {
        matches!(self, Self::KvAppend)
    }
    fn function(self) -> Cow<'static, str> {
        Cow::Borrowed(match self {
            Self::LinearBlocks(encoding) => {
                return Cow::Owned(format!("linear_grouped_{}", storage_label(encoding)));
            }
            Self::LinearBlocksRows(encoding) => {
                return Cow::Owned(format!("linear_grouped_rows_{}", storage_label(encoding)));
            }
            Self::LinearMatrix(encoding) => {
                return Cow::Owned(format!("linear_matrix_{}", storage_label(encoding)));
            }
            Self::ExpertLinear(encoding) => {
                return Cow::Owned(format!("expert_{}", storage_label(encoding)));
            }
            Self::MoeRoute => "moe_route",
            Self::MoeCombine => "moe_combine",
            Self::Scale => "scale",
            Self::Embedding => "embedding",
            Self::Linear => "linear",
            Self::LinearVectorF32 => "linear_vector_f32",
            Self::LinearVectorBf16 => "linear_vector_bf16",
            Self::LinearVectorF16 => "linear_vector_f16",
            Self::LinearRowsF32 => "linear_rows_f32",
            Self::LinearRowsBf16 => "linear_rows_bf16",
            Self::LinearRowsF16 => "linear_rows_f16",
            Self::LinearPrefill => "linear_prefill",
            Self::Norm => "norm",
            Self::Split => "split",
            Self::Rope => "rope",
            Self::KvAppend => "kv_append",
            Self::Attention => "attention",
            Self::Conv => "conv",
            Self::Delta => "delta",
            Self::GatedNorm => "gated_norm",
            Self::Unary => "unary",
            Self::Binary => "binary",
        })
    }
}

/// One prepared kernel launch: the entry point, its operator parameter words and how many work
/// items it runs per token row.
#[derive(Debug, Clone, Copy)]
pub struct Dispatch {
    pipeline: Pipeline,
    /// Pipeline-table slots of the launch and of its multi-row kernel, resolved at preparation.
    slot: usize,
    multi_row: Option<(Pipeline, usize, u64)>,
    words: [u32; MAX_ARGS_WORDS],
    len: usize,
    items: usize,
    group_threads: u64,
    /// Output columns of a projection, for the tiled prefill grid when a dispatch covers rows.
    columns: usize,
    /// The matrix-unit projection (and its slot) a dispatch of at least `MMA_MIN_ROWS` rows
    /// runs instead.
    matrix: Option<usize>,
}
impl Dispatch {
    /// A launch of `items` work items per row.
    ///
    /// # Errors
    /// Rejects parameter blocks longer than the prepared word capacity.
    pub fn new(pipeline: Pipeline, args: &[u32], items: usize) -> Result<Self> {
        Self::with_threads(pipeline, args, items, 0)
    }
    /// A launch of `groups` threadgroups of `threads` threads per row of a grouped pipeline.
    ///
    /// # Errors
    /// Rejects parameter blocks longer than the prepared word capacity.
    pub fn grouped(pipeline: Pipeline, args: &[u32], groups: usize, threads: u64) -> Result<Self> {
        Self::with_threads(pipeline, args, groups, threads)
    }
    fn with_threads(
        pipeline: Pipeline,
        args: &[u32],
        items: usize,
        group_threads: u64,
    ) -> Result<Self> {
        let mut words = [0; MAX_ARGS_WORDS];
        words
            .get_mut(..args.len())
            .ok_or_else(|| Error::invariant("kernel parameter block exceeds dispatch capacity"))?
            .copy_from_slice(args);
        let multi_row = pipeline
            .multi_row()
            .map(|(rows, block)| Ok::<_, Error>((rows, rows.slot()?, block)))
            .transpose()?;
        Ok(Self {
            pipeline,
            slot: pipeline.slot()?,
            multi_row,
            words,
            len: args.len(),
            items,
            group_threads,
            columns: 0,
            matrix: None,
        })
    }
    /// Records a projection's output columns for the tiled multi-row GEMM.
    #[must_use]
    pub const fn with_columns(mut self, columns: usize) -> Self {
        self.columns = columns;
        self
    }
    /// Records the matrix-unit projection that serves multi-row dispatches of this projection.
    ///
    /// # Errors
    /// Rejects a pipeline missing from the compiled table.
    pub fn with_matrix(mut self, matrix: Pipeline) -> Result<Self> {
        self.matrix = Some(matrix.slot()?);
        Ok(self)
    }
    /// The launched pipeline.
    pub const fn pipeline(&self) -> Pipeline {
        self.pipeline
    }
    fn args(&self) -> &[u32] {
        &self.words[..self.len]
    }
}
#[expect(
    clippy::cast_possible_truncation,
    reason = "Metal timestamps are seconds as f64; nonnegative nanoseconds intentionally truncate sub-nanosecond fractions and saturate at u64 limits"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "Metal timestamps are seconds as f64; nonnegative nanoseconds intentionally truncate sub-nanosecond fractions and saturate at u64 limits"
)]
pub fn command_timing(command: &CommandBufferRef) -> (u64, u64) {
    use objc::{msg_send, sel, sel_impl};
    // SAFETY: MTLCommandBuffer implements these documented timing selectors;
    // this function is called only after status is Completed.
    let start: f64 = unsafe { msg_send![command, GPUStartTime] };
    // SAFETY: Same retained completed command and documented f64 return type.
    let end: f64 = unsafe { msg_send![command, GPUEndTime] };
    (
        (start * NANOS_PER_SECOND).max(0.0) as u64,
        ((end - start) * NANOS_PER_SECOND).max(0.0) as u64,
    )
}
#[derive(Clone)]
pub struct MetalDevice {
    pub device: Device,
    pub queue: CommandQueue,
    pipelines: Vec<ComputePipelineState>,
    tiled_prefill: bool,
}
pub struct Bindings<'a> {
    pub inputs: &'a [&'a BufferRef],
    pub state: &'a BufferRef,
    pub output: &'a BufferRef,
    pub dummy: &'a BufferRef,
    pub page_table: &'a BufferRef,
    pub tokens: &'a BufferRef,
    /// Byte offsets at which each input and the output are bound, so one sequence's rows of a
    /// batched activation look like row zero to a per-sequence kernel.
    pub offsets: RowOffsets,
}
/// Binding byte offsets of a launch's inputs and output.
#[derive(Debug, Clone, Copy, Default)]
pub struct RowOffsets {
    pub inputs: [u64; INPUT_SLOTS],
    pub output: u64,
}
impl MetalDevice {
    pub fn allocate_bytes(&self, bytes: u64) -> Result<Buffer> {
        if bytes == 0 || bytes > self.device.max_buffer_length() {
            return Err(Error::new(
                ErrorCode::Capacity,
                "Metal allocation exceeds device limit",
            ));
        }
        let buffer = self
            .device
            .new_buffer(bytes, MTLResourceOptions::StorageModeShared);
        if buffer.contents().is_null() {
            return Err(Error::new(ErrorCode::Capacity, "Metal allocation failed"));
        }
        Ok(buffer)
    }

    pub fn write_bytes_idle(buffer: &BufferRef, offset: u64, input: &[u8]) -> Result<()> {
        if offset
            .checked_add(input.len() as u64)
            .is_none_or(|n| n > buffer.length())
        {
            return Err(Error::invalid("weight upload bounds"));
        }
        let offset = usize::try_from(offset)
            .map_err(|_| Error::invalid("weight offset exceeds address space"))?;
        // SAFETY: Only the loader writes this newly allocated, unpublished shared buffer.
        // The retained allocation and checked destination range cannot overlap the input slice.
        let destination = unsafe { buffer.contents().cast::<u8>().add(offset) };
        // SAFETY: The source slice and checked, retained idle allocation have disjoint ranges.
        unsafe {
            copy_nonoverlapping(input.as_ptr(), destination, input.len());
        }
        Ok(())
    }
    pub fn open() -> Result<Self> {
        let device =
            Device::system_default().ok_or_else(|| Error::unsupported("no Metal GPU found"))?;
        if !device.has_unified_memory() {
            return Err(Error::unsupported(
                "current Metal shared-buffer executor requires unified memory",
            ));
        }
        let options = CompileOptions::new();
        options.set_fast_math_enabled(false);
        let source = shader_source();
        let library = device
            .new_library_with_source(&source, &options)
            .map_err(|e| Error::new(ErrorCode::Backend, format!("Metal shader compile: {e}")))?;
        let pipelines = Pipeline::all()
            .map(|pipeline| {
                let function = library
                    .get_function(&pipeline.function(), None)
                    .map_err(|e| Error::new(ErrorCode::Backend, e))?;
                device
                    .new_compute_pipeline_state_with_function(&function)
                    .map_err(|e| Error::new(ErrorCode::Backend, e))
            })
            .collect::<Result<Vec<_>>>()?;
        if Pipeline::all().zip(&pipelines).any(|(pipeline, state)| {
            pipeline.grouped() && state.thread_execution_width() != SIMD_LANES
        }) {
            return Err(Error::unsupported(
                "Metal group kernels require 32-lane SIMD groups",
            ));
        }
        let prefill = &pipelines[Pipeline::LinearPrefill.slot()?];
        let tiled_prefill = prefill.thread_execution_width() == TILED_PREFILL_SIMD_WIDTH
            && prefill.max_total_threads_per_threadgroup() >= TILED_PREFILL_THREADGROUP;
        let queue = device.new_command_queue();
        Ok(Self {
            device,
            queue,
            pipelines,
            tiled_prefill,
        })
    }
    pub fn upload(&self, data: &[f32]) -> Result<Buffer> {
        let bytes = data
            .len()
            .checked_mul(F32_BYTES)
            .ok_or_else(|| Error::invalid("Metal buffer size overflow"))?;
        if bytes == 0 || bytes as u64 > self.device.max_buffer_length() {
            return Err(Error::new(
                ErrorCode::Capacity,
                "Metal buffer size exceeds device limit",
            ));
        }
        Ok(self.device.new_buffer_with_data(
            data.as_ptr().cast(),
            bytes as u64,
            MTLResourceOptions::StorageModeShared,
        ))
    }
    pub fn upload_indices(&self, data: &[u32]) -> Result<Buffer> {
        let bytes = data
            .len()
            .checked_mul(F32_BYTES)
            .ok_or_else(|| Error::invalid("page table overflow"))?;
        if bytes == 0 || bytes as u64 > self.device.max_buffer_length() {
            return Err(Error::invalid("page table bounds"));
        }
        Ok(self.device.new_buffer_with_data(
            data.as_ptr().cast(),
            bytes as u64,
            MTLResourceOptions::StorageModeShared,
        ))
    }
    pub fn write_idle(buffer: &BufferRef, offset: usize, values: &[f32]) -> Result<()> {
        if offset
            .checked_add(values.len())
            .and_then(|n| n.checked_mul(F32_BYTES))
            .is_none_or(|n| n as u64 > buffer.length())
            || values.iter().any(|v| !v.is_finite())
        {
            return Err(Error::invalid("device page write bounds/numerics"));
        }
        // SAFETY: The checkpoint loader holds the completion gate, the shared
        // allocation is retained and bounds/alignment are checked above.
        let destination = unsafe { buffer.contents().cast::<f32>().add(offset) };
        // SAFETY: The retained, idle shared buffer and input slice do not overlap;
        // their complete ranges were checked above.
        unsafe {
            copy_nonoverlapping(values.as_ptr(), destination, values.len());
        }
        Ok(())
    }
    pub fn write_indices_idle(buffer: &BufferRef, values: &[u32]) -> Result<()> {
        Self::write_indices_range_idle(buffer, 0, values)
    }
    pub fn write_indices_range_idle(
        buffer: &BufferRef,
        offset: usize,
        values: &[u32],
    ) -> Result<()> {
        if values
            .len()
            .checked_add(offset)
            .and_then(|n| n.checked_mul(F32_BYTES))
            .is_none_or(|n| n as u64 > buffer.length())
        {
            return Err(Error::invalid("page table write bounds"));
        }
        // SAFETY: The submission owner holds the completion gate; page tables
        // are retained, u32-aligned shared allocations and the bounds are checked.
        unsafe {
            copy_nonoverlapping(
                values.as_ptr(),
                buffer.contents().cast::<u32>().wrapping_add(offset),
                values.len(),
            );
        }
        Ok(())
    }
    /// Caller has checked all execution and transfer fences for this private shared buffer.
    pub fn clear_idle(buffer: &BufferRef) -> Result<()> {
        let length = usize::try_from(buffer.length())
            .map_err(|_| Error::invalid("Metal clear exceeds address space"))?;
        // SAFETY: Retained shared storage has no device readers or writers under the owner's fence.
        unsafe {
            write_bytes(buffer.contents().cast::<u8>(), 0, length);
        }
        Ok(())
    }
    pub fn zeros(&self, n: usize) -> Result<Buffer> {
        if n.checked_mul(F32_BYTES)
            .is_none_or(|bytes| bytes as u64 > self.device.max_buffer_length())
        {
            return Err(Error::new(
                ErrorCode::Capacity,
                "Metal buffer exceeds device limit",
            ));
        }
        let buffer = self.allocate_bytes(n.max(1) as u64 * F32_BYTES_U64)?;
        let length = usize::try_from(buffer.length())
            .map_err(|_| Error::invalid("allocation exceeds address space"))?;
        // SAFETY: This unpublished shared allocation is idle, retained, and valid for its full byte length.
        unsafe {
            write_bytes(buffer.contents().cast::<u8>(), 0, length);
        }
        Ok(buffer)
    }
    pub fn simd_width(&self) -> u32 {
        Pipeline::Linear.slot().map_or(u32::MAX, |slot| {
            u32::try_from(self.pipelines[slot].thread_execution_width()).unwrap_or(u32::MAX)
        })
    }
    /// Read into startup/admission-reserved host storage, after its GPU fence.
    pub fn read_into_idle(buffer: &BufferRef, offset: usize, output: &mut [f32]) -> Result<()> {
        if offset
            .checked_add(output.len())
            .and_then(|n| n.checked_mul(F32_BYTES))
            .is_none_or(|bytes| bytes as u64 > buffer.length())
        {
            return Err(Error::invalid("Metal readback bounds"));
        }
        // SAFETY: Shared Metal storage is retained, F32-aligned and idle under the executor's fence.
        let values = unsafe {
            from_raw_parts(
                buffer.contents().cast::<f32>().wrapping_add(offset),
                output.len(),
            )
        };
        output.copy_from_slice(values);
        Ok(())
    }
    /// Caller holds the executor's completion gate: no GPU writer may be active.
    pub fn read_idle(buffer: &BufferRef, n: usize) -> Result<Vec<f32>> {
        if n.checked_mul(F32_BYTES)
            .is_none_or(|bytes| bytes as u64 > buffer.length())
        {
            return Err(Error::invalid("Metal readback bounds"));
        }
        // SAFETY: Shared Metal allocation is retained, aligned for f32, and the
        // executor calls this only after command completion (or for immutable weights).
        let values = unsafe { from_raw_parts(buffer.contents().cast::<f32>(), n) }.to_vec();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::new(ErrorCode::Backend, "non-finite Metal tensor"));
        }
        Ok(values)
    }
    /// Encodes one launch into an open compute pass. Dispatches in one pass run in order.
    pub fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        dispatch: &Dispatch,
        bindings: &Bindings<'_>,
        span: RowSpan,
    ) -> Result<()> {
        let rows = span.rows as usize;
        if let Some(matrix) = dispatch.matrix.filter(|_| span.rows >= MMA_MIN_ROWS) {
            return self.encode_matrix(encoder, matrix, dispatch, bindings, span);
        }
        let multi_row = dispatch.multi_row.filter(|(pipeline, ..)| {
            rows > 1 && (*pipeline != Pipeline::LinearPrefill || self.tiled_prefill)
        });
        let (selected, slot) = multi_row
            .map_or((dispatch.pipeline, dispatch.slot), |(pipeline, slot, _)| {
                (pipeline, slot)
            });
        let tiled = selected == Pipeline::LinearPrefill;
        let pipeline = &self.pipelines[slot];
        let per_row = match multi_row {
            Some((.., block)) => rows.div_ceil(
                usize::try_from(block)
                    .map_err(|_| Error::invalid("row block exceeds address space"))?,
            ),
            None if dispatch.pipeline.sequential() => 1,
            None => rows,
        };
        let threads = dispatch
            .items
            .checked_mul(per_row)
            .ok_or_else(|| Error::invalid("Metal dispatch shape overflow"))?;
        let threads = if selected == Pipeline::Linear {
            threads
                .checked_mul(
                    usize::try_from(pipeline.thread_execution_width())
                        .map_err(|_| Error::invalid("SIMD width exceeds address space"))?,
                )
                .ok_or_else(|| Error::invalid("linear dispatch shape overflow"))?
        } else {
            threads
        };
        encoder.set_compute_pipeline_state(pipeline);
        Self::bind(encoder, dispatch, bindings, span)?;
        if tiled {
            encoder.dispatch_thread_groups(
                MTLSize::new(
                    (dispatch.columns as u64).div_ceil(TILED_PREFILL_TILE_COLUMNS),
                    (rows as u64).div_ceil(TILED_PREFILL_TILE_ROWS),
                    1,
                ),
                MTLSize::new(TILED_PREFILL_THREADGROUP, 1, 1),
            );
        } else if selected.grouped() {
            encoder.dispatch_thread_groups(
                MTLSize::new(threads as u64, 1, 1),
                MTLSize::new(dispatch.group_threads, 1, 1),
            );
        } else {
            encoder.dispatch_threads(
                MTLSize::new(threads as u64, 1, 1),
                MTLSize::new(
                    (threads as u64)
                        .min(pipeline.max_total_threads_per_threadgroup())
                        .clamp(1, MAX_DECODE_THREADGROUP),
                    1,
                    1,
                ),
            );
        }
        Ok(())
    }
    /// Binds a launch's buffers and parameter blocks to the open pass.
    fn bind(
        encoder: &ComputeCommandEncoderRef,
        dispatch: &Dispatch,
        bindings: &Bindings<'_>,
        span: RowSpan,
    ) -> Result<()> {
        for index in 0..INPUT_SLOTS {
            encoder.set_buffer(
                u64::from(Binding::input(index)?.slot()),
                Some(
                    bindings
                        .inputs
                        .get(index)
                        .copied()
                        .unwrap_or(bindings.dummy),
                ),
                bindings.offsets.inputs[index],
            );
        }
        encoder.set_buffer(u64::from(Binding::State.slot()), Some(bindings.state), 0);
        encoder.set_buffer(
            u64::from(Binding::Output.slot()),
            Some(bindings.output),
            bindings.offsets.output,
        );
        encoder.set_buffer(
            u64::from(Binding::PageTable.slot()),
            Some(bindings.page_table),
            0,
        );
        encoder.set_buffer(u64::from(Binding::Tokens.slot()), Some(bindings.tokens), 0);
        let args = dispatch.args();
        encoder.set_bytes(
            u64::from(Binding::Args.slot()),
            size_of_val(args) as u64,
            args.as_ptr().cast(),
        );
        let span = span.words();
        encoder.set_bytes(
            u64::from(Binding::Span.slot()),
            size_of_val(&span) as u64,
            span.as_ptr().cast(),
        );
        Ok(())
    }
    /// Encodes a matrix-unit projection over every row of `span`.
    fn encode_matrix(
        &self,
        encoder: &ComputeCommandEncoderRef,
        matrix: usize,
        dispatch: &Dispatch,
        bindings: &Bindings<'_>,
        span: RowSpan,
    ) -> Result<()> {
        encoder.set_compute_pipeline_state(&self.pipelines[matrix]);
        Self::bind(encoder, dispatch, bindings, span)?;
        encoder.dispatch_thread_groups(
            MTLSize::new(
                (dispatch.columns as u64).div_ceil(MMA_OUTPUTS),
                u64::from(span.rows).div_ceil(MMA_TOKENS),
                1,
            ),
            MTLSize::new(MMA_THREADS, 1, 1),
        );
        Ok(())
    }
    /// Concatenate idle resident buffers into one new buffer, in order, with a device copy.
    ///
    /// # Errors
    /// Returns capacity errors for the allocation and a backend error if the copy fails.
    pub fn concatenate(&self, parts: &[&BufferRef]) -> Result<Buffer> {
        let total = parts.iter().try_fold(0u64, |sum, part| {
            sum.checked_add(part.length())
                .ok_or_else(|| Error::invalid("concatenated buffer overflow"))
        })?;
        let joined = self.allocate_bytes(total)?;
        let command = self.queue.new_command_buffer();
        let blit = command.new_blit_command_encoder();
        let mut offset = 0;
        for part in parts {
            blit.copy_from_buffer(part, 0, &joined, offset, part.length());
            offset += part.length();
        }
        blit.end_encoding();
        command.commit();
        command.wait_until_completed();
        if command.status() != metal::MTLCommandBufferStatus::Completed {
            return Err(Error::new(
                ErrorCode::Backend,
                "Metal buffer concatenation failed",
            ));
        }
        Ok(joined)
    }
    /// Largest threadgroup the compiled pipeline accepts.
    pub fn max_threads(&self, pipeline: Pipeline) -> u64 {
        pipeline.slot().map_or(0, |slot| {
            self.pipelines[slot].max_total_threads_per_threadgroup()
        })
    }
    pub fn copy(
        command: &CommandBufferRef,
        source: &BufferRef,
        destination: &BufferRef,
        offset: usize,
        count: usize,
    ) -> Result<()> {
        Self::copy_range(command, source, 0, destination, offset, count)
    }
    pub fn copy_range(
        command: &CommandBufferRef,
        source: &BufferRef,
        source_offset: usize,
        destination: &BufferRef,
        offset: usize,
        count: usize,
    ) -> Result<()> {
        let bytes = count
            .checked_mul(F32_BYTES)
            .ok_or_else(|| Error::invalid("Metal copy overflow"))? as u64;
        let offset = offset
            .checked_mul(F32_BYTES)
            .ok_or_else(|| Error::invalid("Metal copy overflow"))? as u64;
        let source_offset = (source_offset as u64)
            .checked_mul(F32_BYTES_U64)
            .ok_or_else(|| Error::invalid("copy source overflow"))?;
        if source_offset
            .checked_add(bytes)
            .is_none_or(|n| n > source.length())
            || offset
                .checked_add(bytes)
                .is_none_or(|end| end > destination.length())
        {
            return Err(Error::invalid("Metal copy bounds"));
        }
        let blit = command.new_blit_command_encoder();
        blit.copy_from_buffer(source, source_offset, destination, offset, bytes);
        blit.end_encoding();
        Ok(())
    }
    pub fn synchronize(&self) {
        let command = self.queue.new_command_buffer();
        command.commit();
        command.wait_until_completed();
    }
}

/// Repack MLX affine codes as the kernels read them: per group, the F32 scale and bias, then the
/// group's codes exactly as MLX packed them (little-endian within 32-bit words, so contiguous).
/// `scales` and `biases` hold one little-endian F32 per group in row order.
///
/// # Errors
/// Rejects scale or bias buffers shorter than the codes' group count.
pub fn pack_affine(
    format: AffineFormat,
    codes: &[u8],
    scales: &[u8],
    biases: &[u8],
) -> Result<Vec<u8>> {
    let group_codes = (format.group() * format.bits() / u8::BITS) as usize;
    let float = size_of::<f32>();
    let groups = codes.len() / group_codes.max(1);
    if scales.len() != groups * float || biases.len() != groups * float {
        return Err(Error::invalid(
            "MLX scales and biases disagree with the code groups",
        ));
    }
    let mut blocks = Vec::with_capacity(codes.len() + 2 * scales.len());
    for ((codes, scale), bias) in codes
        .chunks_exact(group_codes)
        .zip(scales.chunks_exact(float))
        .zip(biases.chunks_exact(float))
    {
        blocks.extend_from_slice(scale);
        blocks.extend_from_slice(bias);
        blocks.extend_from_slice(codes);
    }
    Ok(blocks)
}

/// The kernel ABI header, the host-chosen launch constants, then the MSL kernels.
fn shader_source() -> String {
    let mut source = header();
    for (name, value) in [
        ("ATTENTION_LANE_DIMS", ATTENTION_LANE_DIMS),
        ("ATTENTION_SIMDGROUPS", ATTENTION_SIMDGROUPS),
        ("ATTENTION_MAX_HEAD_DIM", ATTENTION_LANE_DIMS * SIMD_LANES),
        ("DELTA_MAX_KEY_DIM", DELTA_MAX_KEY_DIM),
        ("GEMV_OUTPUTS", GEMV_OUTPUTS),
        ("GEMV_ROWS", GEMV_ROWS),
        ("MMA_OUTPUTS", MMA_OUTPUTS),
        ("MMA_TOKENS", MMA_TOKENS),
        ("MMA_DEPTH", MMA_DEPTH),
        ("MMA_THREADS", MMA_THREADS),
        ("MAX_SIMDGROUPS", MAX_SIMDGROUPS),
    ] {
        // Writing to a String cannot fail.
        let _ = writeln!(source, "#define {name} {value}");
    }
    source.push_str(include_str!("kernels.metal"));
    source
}

#[cfg(test)]
mod tests;
