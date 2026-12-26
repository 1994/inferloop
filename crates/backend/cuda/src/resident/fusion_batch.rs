//! Exact prompt fusion: original row normalization, then shared-weight F32 projection.
use super::program;
use super::{
    ActivationArena, ProgramWeights,
    batch::BatchBuilder,
    capture::{Capture, CaptureMode, error},
};
use crate::buffers::buffer;
use crate::constants::AUX_KERNEL_TILE;
use crate::constants::METADATA_FIELDS;
use crate::kernel_source::runtime::Allocation;
use crate::kernel_source::runtime::bf16;
use crate::launch::projection_policy::{delegate_dense, fused_draft};
use crate::{
    device::{CudaDevice, DeviceProfile},
    launch::cublaslt::Support,
    mlp::{Matrix, ProjectionWeight},
    strategy::LinearTiling,
};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    Buffer, EmbeddingBatchPlan, FusionNormBuffers, FusionNormPlan, FusionShape, LinearRowsPlan,
    NARROW_GRANULE, Recording,
};
use infer_ir::{TensorNode, TensorOp};
#[cfg(test)]
use std::cell::Cell;
use std::ops::Range;

pub(super) const ROWS: usize = 128;
pub(super) const HIDDEN: usize = 5120;
pub(super) const COLUMNS: usize = HIDDEN * 2;
#[cfg(test)]
pub(super) const WEIGHT_SHAPE: [usize; 2] = [5120, 10240];
pub(super) const TILE: [usize; 2] = [4, 16];
pub(super) const DEPTH: usize = 256;
#[cfg(test)]
pub(super) const SCRATCH_BYTES: u64 = (5 * 1024 * 1024) + (ROWS as u64 * HIDDEN as u64 * 4);

const fn valid_shape(shape: Option<[usize; 2]>) -> Option<[usize; 2]> {
    let Some([hidden, columns]) = shape else {
        return None;
    };
    if hidden > 0 && columns == hidden.saturating_mul(2) && hidden.is_multiple_of(AUX_KERNEL_TILE) {
        Some([hidden, columns])
    } else {
        None
    }
}

const fn is_legacy_27b_prompt(width: usize, [hidden, columns]: [usize; 2]) -> bool {
    width == ROWS && hidden == HIDDEN && columns == COLUMNS
}

const fn legacy_rows_path(
    width: usize,
    [hidden, columns]: [usize; 2],
    tiling: LinearTiling,
) -> bool {
    is_legacy_27b_prompt(width, [hidden, columns])
        && tiling.rows() == TILE[1]
        && tiling.columns() == DEPTH
        && hidden.is_multiple_of(TILE[1])
        && columns.is_multiple_of(DEPTH)
}

/// Several rows cost one launch per step instead of three per row, so every width above one takes
/// it: prompt chunks and the draft graphs of a slot pool alike.
const fn uses_wide_path(width: usize, [hidden, columns]: [usize; 2]) -> bool {
    !is_legacy_27b_prompt(width, [hidden, columns])
        && width >= 2
        && delegate_dense(width, hidden, columns)
        && width.saturating_mul(columns).is_multiple_of(NARROW_GRANULE)
}

pub(super) fn layout_bytes(
    architecture: &str,
    width: usize,
    shape: Option<[usize; 2]>,
    tiling: LinearTiling,
) -> u64 {
    if !fused_draft(architecture) {
        return 0;
    }
    let Some([hidden, columns]) = valid_shape(shape) else {
        return 0;
    };
    if legacy_rows_path(width, [hidden, columns], tiling) {
        (width * (columns + hidden) * size_of::<f32>()) as u64
    } else if uses_wide_path(width, [hidden, columns]) {
        // F32 projection input and gathered embeddings, plus the BF16 copy the vendor GEMM reads.
        (width * (columns + hidden) * size_of::<f32>() + width * columns * size_of::<bf16>()) as u64
    } else {
        0
    }
}

/// Whether prompt chunks of `width` lanes take the fully batched fusion, which needs no
/// per-lane fusion workspace.
pub fn batched(weights: &ProgramWeights, width: usize, profile: &DeviceProfile) -> bool {
    let Some(fusion) = &weights.fusion else {
        return false;
    };
    let Some(shape) = valid_shape(fusion.projection.dense().map(Matrix::shape)) else {
        return false;
    };
    uses_wide_path(width, shape) && required_bytes(weights, width, profile) > 0
}

/// The allocation and sequence admission use the same bounded capability.
pub fn required_bytes(weights: &ProgramWeights, width: usize, profile: &DeviceProfile) -> u64 {
    #[cfg(test)]
    if DISABLED.get() {
        return 0;
    }
    let Some(fusion) = &weights.fusion else {
        return 0;
    };
    let Some(weight) = fusion.projection.dense() else {
        return 0;
    };
    layout_bytes(
        &profile.architecture,
        width,
        Some(weight.shape()),
        fusion.tiling,
    )
}

/// Prompt fusion rows: the `[rows, COLUMNS]` projection input and the `[rows, HIDDEN]` gathered
/// embeddings one gather kernel fills for every lane. Captures write through views cut from the
/// allocations, so a narrower prompt rung shares a wider rung's memory by viewing its leading rows.
pub(super) struct Workspace {
    input: Allocation<f32>,
    gathered: Allocation<f32>,
    rows: usize,
    hidden: usize,
    columns: usize,
}
impl Workspace {
    pub(super) fn allocate(
        device: &CudaDevice,
        weights: &ProgramWeights,
        width: usize,
    ) -> Result<Option<Self>> {
        if required_bytes(weights, width, device.profile()?) == 0 {
            return Ok(None);
        }
        let [hidden, columns] = valid_shape(
            weights
                .fusion
                .as_ref()
                .and_then(|fusion| fusion.projection.dense())
                .map(Matrix::shape),
        )
        .ok_or_else(|| Error::invariant("fusion batch weight shape"))?;
        let zeros =
            |cols: usize| -> Result<Allocation<f32>> { device.tile().zeros::<f32>(width * cols) };
        Ok(Some(Self {
            input: zeros(columns)?,
            gathered: zeros(hidden)?,
            rows: width,
            hidden,
            columns,
        }))
    }

    /// The leading `rows` rows, for a narrower prompt rung; the memory is shared.
    /// # Errors
    /// Rejects more rows than this workspace holds.
    pub(super) fn narrowed(&self, rows: usize) -> Result<Self> {
        if rows > self.rows {
            return Err(Error::invalid("narrowed fusion rows"));
        }
        Ok(Self {
            input: self.input.clone(),
            gathered: self.gathered.clone(),
            rows,
            hidden: self.hidden,
            columns: self.columns,
        })
    }

    #[cfg(test)]
    pub(super) const fn bytes(&self) -> usize {
        self.rows * (self.columns + self.hidden) * size_of::<f32>()
    }

    /// Projection input rows `lanes`.
    fn input_rows(&self, lanes: Range<usize>) -> Result<Buffer<'_, f32>> {
        self.rows_of(&self.input, self.columns, lanes)
    }

    /// Gathered embedding rows `lanes`.
    fn gathered_rows(&self, lanes: Range<usize>) -> Result<Buffer<'_, f32>> {
        self.rows_of(&self.gathered, self.hidden, lanes)
    }

    fn rows_of<'a>(
        &self,
        memory: &'a Allocation<f32>,
        columns: usize,
        lanes: Range<usize>,
    ) -> Result<Buffer<'a, f32>> {
        if lanes.end > self.rows {
            return Err(error("fusion batch rows"));
        }
        memory
            .operand()
            .slice(lanes.start * columns..lanes.end * columns)
            .map_err(error)
    }

    fn copy_row(
        &self,
        scope: &Recording<'_>,
        lane: usize,
        normalized: Buffer<'_, f32>,
    ) -> Result<()> {
        scope
            .copy(self.input_rows(lane..lane + 1)?, normalized)
            .map_err(error)
    }
}

/// Returns false before recording when this embedding is outside the validated capability.
/// Gather every lane's embedding row in one launch.
fn gather(
    builder: &BatchBuilder<'_>,
    scope: &Recording<'_>,
    node: &TensorNode,
    gathered: Buffer<'_, f32>,
    metadata_batch: Buffer<'_, i32>,
    dimension: usize,
) -> Result<()> {
    let weight = builder
        .weights
        .embeddings
        .get(&node.inputs[0])
        .ok_or_else(|| error("fusion batch embedding"))?;
    builder
        .weights
        .kernels
        .projection
        .embedding_batch(
            scope,
            &EmbeddingBatchPlan {
                dimension,
                fields: METADATA_FIELDS,
                tile: AUX_KERNEL_TILE,
            },
            gathered,
            buffer(weight)?,
            None,
            metadata_batch,
        )
        .map_err(error)
}

pub(super) fn record(
    builder: &mut BatchBuilder<'_>,
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &mut ActivationArena,
    metadata: &[Allocation<i32>],
    metadata_batch: &Allocation<i32>,
    workspace: &Workspace,
) -> Result<bool> {
    #[cfg(test)]
    if DISABLED.get() {
        return Ok(false);
    }
    if node.op != TensorOp::Embedding || node.outputs.len() != 1 {
        return Ok(false);
    }
    let Some(fusion) = &builder.weights.fusion else {
        return Ok(false);
    };
    let rows = arena.lanes();
    let shape = [workspace.hidden, workspace.columns];
    if uses_wide_path(rows, shape) {
        return record_wide(builder, scope, node, arena, metadata_batch, workspace);
    }
    if !legacy_rows_path(rows, shape, fusion.tiling) {
        return Ok(false);
    }
    let slot = arena.slot(node.outputs[0]).map_err(error)?;
    if arena.get(node.outputs[0]).map_err(error)?.len() != rows * workspace.hidden {
        return Ok(false);
    }
    if metadata.len() < rows || builder.lane_fusion.len() < rows {
        return Err(error("fusion batch lanes"));
    }
    let Some(weight) = fusion.projection.dense() else {
        return Err(error("fusion batch dense capability"));
    };
    let gathered = workspace.gathered_rows(0..rows)?;
    gather(
        builder,
        scope,
        node,
        gathered,
        buffer(metadata_batch)?,
        workspace.hidden,
    )?;
    let input = workspace.input_rows(0..rows)?;
    for (lane, meta) in metadata.iter().enumerate().take(rows) {
        let embedding = workspace.gathered_rows(lane..lane + 1)?;
        Capture {
            device: builder.device,
            scope,
            arena: &mut *arena,
            weights: builder.weights,
            nvfp4: builder.nvfp4,
            attention: builder.attention,
            states: builder.states,
            fp8_states: builder.fp8_states,
            metadata: buffer(meta)?,
            table: buffer(&builder.tables[0])?,
            external: buffer(&builder.lane_external[lane])?,
            capacity: builder.capacity,
            fusion: &mut builder.lane_fusion[lane],
            mode: CaptureMode::Row(lane),
        }
        .fusion_norm(workspace.hidden, embedding)?;
        let normalized = builder.lane_fusion[lane]
            .as_ref()
            .ok_or_else(|| error("fusion row owner"))?
            .normalized
            .operand();
        workspace.copy_row(scope, lane, normalized)?;
    }
    let output = arena.buffer(slot).map_err(error)?;
    builder
        .weights
        .kernels
        .projection
        .linear_rows(
            scope,
            &LinearRowsPlan {
                rows,
                row_tile: TILE[0],
                output_tile: TILE[1],
                depth: DEPTH,
                columns: workspace.columns,
            },
            output,
            input,
            buffer(weight)?,
        )
        .map_err(error)?;
    #[cfg(test)]
    CAPTURES.set(CAPTURES.get() + 1);
    Ok(true)
}

/// The enabled vendor support of `builder`: prompt graphs carry the program's, pooled graphs the
/// pool's.
fn vendor<'a>(builder: &'a mut BatchBuilder<'_>) -> Option<&'a mut Support> {
    let support = match &mut builder.delegated {
        Some(delegated) => &mut **delegated,
        None => builder.pool_vendor.as_deref_mut()?,
    };
    support.is_enabled().then_some(support)
}

/// Let the vendor GEMM see the fused projection of a `rows`-row pooled graph before capture.
/// # Errors
/// Reports allocation, driver and library failures.
pub(super) fn warm(builder: &mut BatchBuilder<'_>, rows: usize) -> Result<()> {
    if !batched(builder.weights, rows, builder.device.profile()?) {
        return Ok(());
    }
    let weights = builder.weights;
    let Some(weight) = weights
        .fusion
        .as_ref()
        .and_then(|fusion| fusion.projection.dense())
    else {
        return Ok(());
    };
    let [hidden, columns] = weight.shape();
    if let Some(vendor) = vendor(builder) {
        vendor.warm(rows, weight, hidden, columns)?;
    }
    Ok(())
}

/// Gather every embedding row, normalize every embedding and external hidden
/// row in one launch, then project the `[lanes, 2 * hidden]` input with one vendor GEMM.
fn record_wide(
    builder: &mut BatchBuilder<'_>,
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    metadata_batch: &Allocation<i32>,
    workspace: &Workspace,
) -> Result<bool> {
    let lanes = arena.lanes();
    let hidden = workspace.hidden;
    let columns = workspace.columns;
    let slot = arena.slot(node.outputs[0]).map_err(error)?;
    if arena.get(node.outputs[0]).map_err(error)?.len() != lanes * hidden {
        return Ok(false);
    }
    let Some(external) = builder.lane_external_owner else {
        return Ok(false);
    };
    if external.len() < lanes * hidden {
        return Err(error("fusion batch external rows"));
    }
    if vendor(builder).is_none() {
        return Ok(false);
    }
    // The owner holds the widest prompt's rows; a narrower rung's grid reads its leading lanes.
    let Some(program::FusionWeights {
        projection: ProjectionWeight::Dense(weight),
        norms,
        epsilon,
        offset,
        ..
    }) = &builder.weights.fusion
    else {
        return Err(error("fusion batch dense capability"));
    };
    let gathered = workspace.gathered_rows(0..lanes)?;
    gather(
        builder,
        scope,
        node,
        gathered,
        buffer(metadata_batch)?,
        hidden,
    )?;
    // Each lane's `columns` input row is its normalized embedding then its normalized hidden row.
    let rows = workspace.input_rows(0..lanes)?;
    let external = buffer(external)?.slice(0..lanes * hidden).map_err(error)?;
    builder
        .weights
        .kernels
        .norm
        .fusion(
            scope,
            &FusionNormPlan {
                shape: FusionShape::Lanes { lanes },
                dimension: hidden,
                epsilon: *epsilon,
                offset: *offset,
            },
            FusionNormBuffers {
                out: rows,
                embedding: gathered,
                hidden: external,
                norms: buffer(norms)?,
            },
        )
        .map_err(error)?;
    let output = arena.buffer(slot).map_err(error)?;
    let kernels = &builder.weights.kernels;
    let Some(vendor) = vendor(builder) else {
        return Ok(false);
    };
    // Every graph fills these rows itself, so none may reuse a narrowing another one recorded.
    vendor.clear_narrow_cache();
    let recorded = vendor.record_dense(
        (kernels, scope),
        rows,
        weight,
        output,
        (lanes, hidden, columns),
    )?;
    vendor.clear_narrow_cache();
    #[cfg(test)]
    CAPTURES.set(CAPTURES.get() + 1);
    if recorded {
        Ok(true)
    } else {
        Err(error("fusion batch vendor projection"))
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static DISABLED: Cell<bool> = const { Cell::new(false) };
    static CAPTURES: Cell<usize> = const { Cell::new(0) };
}
#[cfg(test)]
pub fn captures() -> usize {
    CAPTURES.get()
}
/// Builds the unchanged row reference on this thread; no production configuration exists.
#[cfg(test)]
pub fn with_row_reference<T>(run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DISABLED.set(self.0);
        }
    }
    let restore = Restore(DISABLED.replace(true));
    let value = run();
    drop(restore);
    value
}

/// Captured nodes per fused chunk after the batched gather: one gather, one projection,
/// and one norm + one memcpy per lane. The IR graph node count is unchanged.
#[cfg(test)]
pub(super) const fn captured_nodes(width: usize) -> usize {
    2 + 2 * width
}
