//! Expert banks as the device stores them.
use crate::buffers::buffer;
use crate::kernel_source::runtime::Allocation;
use crate::mlp::ProjectionWeight;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{ExpertWeight, Nvfp4Inputs, Owner};
use infer_ir::GroupedIntFormat;
use std::sync::Arc;

/// How an expert bank's matrices are stored on the device.
pub enum ExpertStorage {
    /// The projection encodings dense projections share.
    Projection(ProjectionWeight),
    /// Weight-only NVFP4: code pairs, E4M3 scale bytes per 16 columns, one factor per expert.
    Nvfp4 {
        codes: Allocation<u8>,
        scales: Allocation<u8>,
        factors: Allocation<f32>,
    },
    /// E4M3 bytes with one UE8M0 exponent per 32 columns.
    Mxfp8 {
        weight: Allocation<u8>,
        scales: Allocation<u8>,
    },
    /// GGML `Q8_0` rows.
    Q8_0 { blocks: Allocation<u8> },
    /// Raw GGML grouped-int blocks (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`).
    GroupedInt {
        blocks: Allocation<u8>,
        format: GroupedIntFormat,
    },
}

impl ExpertStorage {
    pub(crate) fn expert_weight(&self, quantized_inputs: bool) -> Result<ExpertWeight<'_>> {
        Ok(match self {
            Self::Projection(projection) => return projection.expert_weight(quantized_inputs),
            Self::Nvfp4 {
                codes,
                scales,
                factors,
            } => ExpertWeight::Nvfp4 {
                codes: buffer(codes)?,
                scales: buffer(scales)?,
                factors: buffer(factors)?,
                inputs: if quantized_inputs {
                    Nvfp4Inputs::Nvfp4
                } else {
                    Nvfp4Inputs::Float
                },
            },
            Self::Mxfp8 { weight, scales } => ExpertWeight::Mxfp8 {
                weight: buffer(weight)?,
                scales: buffer(scales)?,
            },
            Self::Q8_0 { blocks } => ExpertWeight::Q8_0 {
                blocks: buffer(blocks)?,
            },
            Self::GroupedInt { blocks, format } => ExpertWeight::GroupedInt {
                blocks: buffer(blocks)?,
                format: *format,
            },
        })
    }

    /// What a captured graph reads from this bank.
    pub(crate) fn owner(&self) -> Owner {
        match self {
            Self::Projection(projection) => projection.owner(),
            Self::Nvfp4 {
                codes,
                scales,
                factors,
            } => Arc::new((codes.clone(), scales.clone(), factors.clone())),
            Self::Mxfp8 { weight, scales } => Arc::new((weight.clone(), scales.clone())),
            Self::Q8_0 { blocks } | Self::GroupedInt { blocks, .. } => Arc::new(blocks.clone()),
        }
    }
}

/// Contiguous expert-major matrices. Routing indexes this bank on the GPU.
pub struct ExpertBank {
    pub projection: ExpertStorage,
    pub experts: usize,
    pub rows: usize,
    pub columns: usize,
    /// Follow the checkpoint activation quantization contract for selected experts.
    pub quantized_inputs: bool,
}

impl ExpertBank {
    pub(crate) fn validate(&self, experts: usize, rows: usize, columns: usize) -> Result<()> {
        if (self.experts, self.rows, self.columns) != (experts, rows, columns) {
            return Err(Error::invalid("expert bank geometry"));
        }
        let ExpertStorage::Projection(projection) = &self.projection else {
            // Packed banks are checked against these extents at every launch.
            return Ok(());
        };
        projection.validate(
            experts
                .checked_mul(rows)
                .ok_or_else(|| Error::invalid("expert bank overflow"))?,
            columns,
        )
    }
}
