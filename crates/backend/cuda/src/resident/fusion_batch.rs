//! Exact prompt fusion: original row normalization, then shared-weight F32 projection.
use super::ProgramWeights;
use crate::constants::AUX_KERNEL_TILE;
use crate::device::device_error as error;
use crate::kernel_source::runtime::Allocation;
use crate::kernel_source::runtime::bf16;
use crate::strategy::projection::{delegate_dense, fused_draft};
use crate::{
    device::{CudaDevice, DeviceProfile},
    mlp::ProjectionWeight,
    strategy::LinearTiling,
};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{Buffer, NARROW_GRANULE, Recording};
#[cfg(test)]
use std::cell::Cell;
#[cfg(test)]
use std::mem::DropGuard;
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

/// Shape of a fused projection the batched paths take: BF16 through the vendor GEMM, grouped
/// integers through their rows kernel.
pub(in crate::resident) const fn batched_shape(
    projection: &ProjectionWeight,
) -> Option<[usize; 2]> {
    match projection {
        ProjectionWeight::Dense(_) | ProjectionWeight::GroupedInt { .. } => {
            valid_shape(Some(projection.shape()))
        }
        _ => None,
    }
}

const fn is_legacy_27b_prompt(width: usize, [hidden, columns]: [usize; 2]) -> bool {
    width == ROWS && hidden == HIDDEN && columns == COLUMNS
}

pub(in crate::resident) const fn legacy_rows_path(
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
pub(in crate::resident) const fn uses_wide_path(
    width: usize,
    [hidden, columns]: [usize; 2],
) -> bool {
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
    let Some(shape) = batched_shape(&fusion.projection) else {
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
    layout_bytes(
        &profile.architecture,
        width,
        batched_shape(&fusion.projection),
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
    pub(super) hidden: usize,
    pub(super) columns: usize,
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
        let [hidden, columns] = weights
            .fusion
            .as_ref()
            .and_then(|fusion| batched_shape(&fusion.projection))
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
    pub(super) fn input_rows(&self, lanes: Range<usize>) -> Result<Buffer<'_, f32>> {
        self.rows_of(&self.input, self.columns, lanes)
    }

    /// Gathered embedding rows `lanes`.
    pub(super) fn gathered_rows(&self, lanes: Range<usize>) -> Result<Buffer<'_, f32>> {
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

    pub(super) fn copy_row(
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

#[cfg(test)]
thread_local! {
    pub(in crate::resident) static DISABLED: Cell<bool> = const { Cell::new(false) };
    pub(super) static CAPTURES: Cell<usize> = const { Cell::new(0) };
}
#[cfg(test)]
pub fn captures() -> usize {
    CAPTURES.get()
}
/// Builds the unchanged row reference on this thread; no production configuration exists.
#[cfg(test)]
pub fn with_row_reference<T>(run: impl FnOnce() -> T) -> T {
    let _restore = DropGuard::new(DISABLED.replace(true), |prev| DISABLED.set(prev));
    run()
}

/// Captured nodes per fused chunk after the batched gather: one gather, one projection,
/// and one norm + one memcpy per lane. The IR graph node count is unchanged.
#[cfg(test)]
pub(super) const fn captured_nodes(width: usize) -> usize {
    2 + 2 * width
}
