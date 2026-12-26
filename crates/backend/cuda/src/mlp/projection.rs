//! Storage strategy shared by graph capture and model-specific binding adapters.
use crate::buffers::Operand;
use crate::buffers::buffer;
use crate::constants::FP8_BLOCK_COLUMNS;
use crate::constants::FP8_BLOCK_SCALE_K_ALIGN;
use crate::constants::NVFP4_GROUP_SIZE;
use crate::constants::{MATVEC_TILE_COLUMNS, MATVEC_TILE_ROWS};
use crate::device::CudaDevice;
use crate::device::device_error;
use crate::kernel_source::ops::dense_matvec;
use crate::kernel_source::runtime::DType;
use crate::kernel_source::runtime::bf16;
use crate::kernel_source::runtime::{Allocation, Element, Watch};
use crate::kernel_source::runtime::{f4e2m1fnx2, f8e4m3fn};
use crate::strategy::LinearTiling;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::MatvecGeometry;
use infer_cuda_kernels::contract::{
    Buffer, CodePacking, DownPlan, DraftWeight, ExpertWeight, GroupedIntWeight, Kernels, Owner,
    Recording, WeightRef,
};
use infer_ir::GroupedIntFormat;
use std::sync::Arc;

/// A row-major `[rows, columns]` matrix in device memory; a graph that records it keeps it alive.
pub struct Matrix<T: DType> {
    pub(super) memory: Allocation<T>,
    pub(super) rows: usize,
    pub(super) columns: usize,
}

impl<T: DType> Clone for Matrix<T> {
    fn clone(&self) -> Self {
        Self {
            memory: self.memory.clone(),
            rows: self.rows,
            columns: self.columns,
        }
    }
}

impl<T: DType> Matrix<T> {
    /// Wrap an already-uploaded row-major `[rows, columns]` device allocation.
    /// # Errors
    /// Rejects a `shape` that is not a matrix covering `memory`.
    pub fn from_allocation(memory: Allocation<T>, shape: &[usize]) -> Result<Self> {
        let &[rows, columns] = shape else {
            return Err(Error::invalid("weight matrix rank"));
        };
        if rows.checked_mul(columns) != Some(memory.len()) {
            return Err(Error::invalid("weight matrix shape"));
        }
        Ok(Self {
            memory,
            rows,
            columns,
        })
    }

    /// A copy of the row-major `values`, complete when this returns.
    /// # Errors
    /// Rejects a `shape` that is not a matrix covering `values`, or a failed allocation or
    /// transfer.
    pub fn upload(device: &CudaDevice, values: Vec<T>, shape: &[usize]) -> Result<Self> {
        Self::from_allocation(device.runtime().upload(values)?, shape)
    }

    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    #[must_use]
    pub const fn shape(&self) -> [usize; 2] {
        [self.rows, self.columns]
    }

    /// Elements, which for packed FP4 count byte pairs of codes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.memory.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.memory.is_empty()
    }

    #[must_use]
    pub const fn allocation(&self) -> &Allocation<T> {
        &self.memory
    }

    /// Identifies the weight's memory while it lives; see [`Allocation::identity`].
    #[must_use]
    pub fn identity(&self) -> usize {
        self.memory.identity()
    }

    /// A handle on the weight's memory that does not keep it alive.
    #[must_use]
    pub fn watch(&self) -> Watch {
        self.memory.watch()
    }
}

impl<T: DType + Element> Operand for Matrix<T> {
    type Marker = T::Marker;

    fn operand(&self) -> Result<Buffer<'_, T::Marker>> {
        Ok(self.memory.operand())
    }
}

/// Device bytes one NVFP4 global scale occupies.
const GLOBAL_SCALE_BYTES: usize = size_of::<f32>();

/// What a projection's storage asks of the compute path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeFormat {
    /// Dense BF16 tensor cores.
    Dense,
    /// FP8 tensor cores, with per-channel or block scales.
    Fp8,
    /// Native FP4 tensor cores, with block-16 scales.
    Fp4,
    /// Grouped-integer GEMV (`Q4_K`/`Q6_K`).
    GroupedInt,
}

/// A projection weight in the encoding its checkpoint stores, with the scales it needs.
#[derive(Clone)]
pub enum ProjectionWeight {
    Dense(Matrix<bf16>),
    /// One scale per output channel.
    Fp8(Matrix<f8e4m3fn>, Allocation<f32>),
    /// Block-scaled FP8: the second matrix holds `[N, K/128]` expanded scales for decode/expert/
    /// draft; the optional third matrix holds compact K-major `[ceil(N/128), round_up(K/128, 4)]`
    /// scales (zero-padded along `K/128` to a multiple of 4) when `block == [128, 128]`.
    Fp8Block(Matrix<f8e4m3fn>, Matrix<f32>, Option<Matrix<f32>>),
    /// Packed code pairs, one E4M3 scale per 16-column group, and the global scale.
    Fp4(Matrix<f4e2m1fnx2>, Matrix<f8e4m3fn>, f32),
    /// Grouped-int codes with per-group factors, and biases when the format has them.
    GroupedInt {
        codes: Matrix<u8>,
        factors: Allocation<f32>,
        biases: Option<Allocation<f32>>,
        format: GroupedIntFormat,
    },
}

impl ProjectionWeight {
    /// The dense matrix, when this weight is stored unquantized.
    pub(crate) const fn dense(&self) -> Option<&Matrix<bf16>> {
        match self {
            Self::Dense(weight) => Some(weight),
            _ => None,
        }
    }

    /// The channel-FP8 matrices, when this weight uses per-channel FP8.
    pub(crate) const fn fp8(&self) -> Option<(&Matrix<f8e4m3fn>, &Allocation<f32>)> {
        match self {
            Self::Fp8(weight, scales) => Some((weight, scales)),
            _ => None,
        }
    }

    /// Whether this weight's codes are packed E2M1 pairs.
    pub(crate) const fn is_nvfp4(&self) -> bool {
        matches!(self, Self::Fp4(..))
    }

    /// The tensor-core format this weight selects.
    pub(crate) const fn compute_format(&self) -> ComputeFormat {
        match self {
            Self::Dense(_) => ComputeFormat::Dense,
            Self::Fp8(..) | Self::Fp8Block(..) => ComputeFormat::Fp8,
            Self::Fp4(..) => ComputeFormat::Fp4,
            Self::GroupedInt { .. } => ComputeFormat::GroupedInt,
        }
    }

    /// Stable tuning dtype name and how many logical columns each stored column holds.
    pub(crate) const fn tuning_format(&self) -> (&'static str, usize) {
        match self {
            Self::Dense(_) => ("bf16", 1),
            Self::Fp8(..) => ("fp8-channel", 1),
            Self::Fp8Block(..) => ("fp8-block", 1),
            Self::Fp4(..) => ("nvfp4", 2),
            Self::GroupedInt { format, .. } => (format.label(), 1),
        }
    }

    /// Device bytes the weight and every scale it retains occupy.
    pub(crate) fn resident_bytes(&self) -> usize {
        self.bytes()
            + if self.is_nvfp4() {
                GLOBAL_SCALE_BYTES
            } else {
                0
            }
    }

    /// The projection in the form the `MoE` expert kernel takes.
    pub(crate) fn expert_weight(&self, quantized_inputs: bool) -> Result<ExpertWeight<'_>> {
        match self {
            Self::Dense(weight) => Ok(ExpertWeight::Dense(buffer(weight)?)),
            Self::Fp8(weight, scales) => Ok(ExpertWeight::Fp8Channel {
                weight: buffer(weight)?,
                scales: buffer(scales)?,
                quantized_inputs,
            }),
            Self::Fp8Block(weight, scales, _) => Ok(ExpertWeight::Fp8Block {
                weight: buffer(weight)?,
                scales: buffer(scales)?,
                block_columns: FP8_BLOCK_COLUMNS,
                quantized_inputs,
            }),
            Self::Fp4(..) | Self::GroupedInt { .. } => Err(device_error(
                "NVFP4 expert activation quantization requires an explicit numerical contract",
            )),
        }
    }

    /// The projection in the forms the block-draft kernel takes.
    pub(crate) fn draft_weight(&self) -> Result<DraftWeight<'_>> {
        match self {
            Self::Dense(weight) => Ok(DraftWeight::Dense(buffer(weight)?)),
            Self::Fp8(weight, scales) => Ok(DraftWeight::Fp8 {
                weight: buffer(weight)?,
                scales: buffer(scales)?,
            }),
            Self::Fp8Block(weight, scales, _) => Ok(DraftWeight::Fp8Block {
                weight: buffer(weight)?,
                scales: buffer(scales)?,
                scale_columns: scales.columns(),
            }),
            Self::Fp4(..) | Self::GroupedInt { .. } => {
                Err(device_error("block-draft projections do not support NVFP4"))
            }
        }
    }

    /// What keeps this weight's storage alive; the FP4 and FP8 forms also hold their scales.
    pub(crate) fn owner(&self) -> Owner {
        Arc::new(self.clone())
    }

    /// Bytes of device memory the weight and its scales occupy.
    pub(crate) fn bytes(&self) -> usize {
        fn bytes<T: DType>(memory: &Allocation<T>) -> usize {
            memory.len() * size_of::<T>()
        }
        match self {
            Self::Dense(w) => bytes(w.allocation()),
            Self::Fp8(w, s) => bytes(w.allocation()) + bytes(s),
            Self::Fp8Block(w, s, compact) => {
                bytes(w.allocation())
                    + bytes(s.allocation())
                    + compact.as_ref().map_or(0, |c| bytes(c.allocation()))
            }
            Self::Fp4(w, s, _) => bytes(w.allocation()) + bytes(s.allocation()),
            Self::GroupedInt {
                codes,
                factors,
                biases,
                ..
            } => bytes(codes.allocation()) + bytes(factors) + biases.as_ref().map_or(0, bytes),
        }
    }

    /// The stored `[rows, columns]` of the weight matrix; FP4 columns count packed pairs.
    pub(crate) const fn shape(&self) -> [usize; 2] {
        match self {
            Self::Dense(w) => w.shape(),
            Self::Fp8(w, _) | Self::Fp8Block(w, ..) => w.shape(),
            Self::Fp4(w, _, _) => w.shape(),
            Self::GroupedInt { codes, format, .. } => [
                codes.rows(),
                CodePacking::of(*format).code_values(codes.columns()),
            ],
        }
    }

    pub(crate) fn validate(&self, rows: usize, columns: usize) -> Result<()> {
        let valid = match self {
            Self::Dense(w) => w.shape() == [rows, columns],
            Self::Fp8(w, s) => w.shape() == [rows, columns] && s.len() == rows,
            Self::Fp8Block(w, s, compact) => {
                let compact_valid = compact.as_ref().is_none_or(|c| {
                    c.shape()
                        == [
                            rows.div_ceil(FP8_BLOCK_COLUMNS),
                            (columns / FP8_BLOCK_COLUMNS).next_multiple_of(FP8_BLOCK_SCALE_K_ALIGN),
                        ]
                });
                columns.is_multiple_of(FP8_BLOCK_COLUMNS)
                    && w.shape() == [rows, columns]
                    && s.shape() == [rows, columns / FP8_BLOCK_COLUMNS]
                    && compact_valid
            }
            Self::Fp4(w, s, g) => {
                columns.is_multiple_of(NVFP4_GROUP_SIZE)
                    && w.shape() == [rows, columns / 2]
                    && s.shape() == [rows, columns / NVFP4_GROUP_SIZE]
                    && g.is_finite()
                    && *g > 0.0
            }
            Self::GroupedInt { codes, format, .. } => {
                codes.shape() == code_shape(*format, rows, columns)
            }
        };
        if valid {
            Ok(())
        } else {
            Err(Error::invalid("MLP projection dimensions/scales"))
        }
    }

    /// The weight in the form the projection contract takes.
    pub(crate) fn weight_ref(&self) -> Result<WeightRef<'_>> {
        match self {
            Self::Dense(w) => Ok(WeightRef::Dense(buffer(w)?)),
            Self::Fp8(w, s) => Ok(WeightRef::Fp8 {
                weight: buffer(w)?,
                scales: buffer(s)?,
            }),
            Self::Fp8Block(..) => Err(device_error(
                "block FP8 requires the resident FP8 GEMM".to_string(),
            )),
            Self::Fp4(w, s, global) => Ok(WeightRef::Fp4 {
                weight: buffer(w)?,
                scales: buffer(s)?,
                inverse_global: global.recip(),
            }),
            Self::GroupedInt {
                codes,
                factors,
                biases,
                format,
            } => Ok(WeightRef::GroupedInt(GroupedIntWeight {
                format: *format,
                codes: buffer(codes)?,
                factors: buffer(factors)?,
                biases: biases.as_ref().map(buffer).transpose()?,
            })),
        }
    }

    pub(crate) fn record(
        &self,
        kernels: &Kernels,
        scope: &Recording<'_>,
        out: Buffer<'_, f32>,
        input: Buffer<'_, f32>,
        columns: usize,
        tile: LinearTiling,
    ) -> Result<()> {
        kernels
            .projection
            .row(
                scope,
                &DownPlan {
                    tile_rows: tile.rows(),
                    tile_columns: tile.columns(),
                    columns,
                },
                out,
                input,
                self.weight_ref()?,
            )
            .map_err(|error| device_error(error.to_string()))?;
        Ok(())
    }
}

/// `[rows, code columns]` of an `[rows, columns]` matrix of `format`.
#[must_use]
pub const fn code_shape(format: GroupedIntFormat, rows: usize, columns: usize) -> [usize; 2] {
    [rows, CodePacking::of(format).code_bytes(columns)]
}

/// Single matrix-vector products, for checks that need no captured graph.
impl CudaDevice {
    /// # Errors
    /// Returns a shape or device error for an invalid matrix-vector product.
    pub fn matvec<T: DType>(&self, x: &Allocation<f32>, w: &Matrix<T>) -> Result<Allocation<f32>> {
        self.matvec_tiled(
            x,
            w,
            LinearTiling::new(MATVEC_TILE_ROWS, MATVEC_TILE_COLUMNS)?,
        )
    }

    /// # Errors
    /// Returns a shape or device error for an invalid projection.
    pub fn matvec_tiled<T: DType>(
        &self,
        x: &Allocation<f32>,
        w: &Matrix<T>,
        tiling: LinearTiling,
    ) -> Result<Allocation<f32>> {
        let (rows, columns) = (w.rows(), w.columns());
        if rows == 0 || columns == 0 {
            return Err(Error::invalid("empty CUDA matrix"));
        }
        if x.len() != columns {
            return Err(Error::invalid("CUDA matrix-vector dimensions"));
        }
        dense_matvec(
            &self.runtime(),
            x.buffer(),
            w.allocation().buffer(),
            MatvecGeometry {
                rows,
                columns,
                tile_rows: tiling.rows(),
                tile_columns: tiling.columns(),
            },
        )
    }
}
