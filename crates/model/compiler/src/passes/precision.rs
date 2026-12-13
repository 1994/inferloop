//! Pass 1: validate and accept supported checkpoint storage/compute precision plans.
use crate::pipeline::{CompileContext, GraphPass};
use infer_core::{Error, Result};
use infer_ir::{DType, NVFP4_BLOCK_ELEMENTS, PassSummary, PrecisionPlan, ScaleGranularity};

/// Validates [`CompileContext::precision`] before graph partitioning and kernel binding.
pub struct PrecisionValidationPass;

impl GraphPass for PrecisionValidationPass {
    fn name(&self) -> &'static str {
        "precision_validation"
    }

    fn run(&self, ctx: &mut CompileContext<'_>) -> Result<PassSummary> {
        validate_precision(ctx.precision)?;
        Ok(PassSummary {
            pass: self.name().to_owned(),
            transformations: 0,
        })
    }
}

/// Validate that `precision` forms a coherent dense or scaled quantization lowering plan.
///
/// # Errors
/// Returns `Unsupported` for unsupported storage/compute formats and `InvalidInput` for malformed
/// scale descriptors.
pub fn validate_precision(precision: &PrecisionPlan) -> Result<()> {
    match precision.storage {
        DType::F32 | DType::Bf16 | DType::F16 => {
            if precision.compute != precision.storage {
                return Err(Error::unsupported(
                    "mismatched floating storage and compute dtypes",
                ));
            }
            if precision.scale.is_some() {
                return Err(Error::invalid(
                    "dense floating precision cannot carry scales",
                ));
            }
        }
        DType::Fp8E4M3 | DType::Fp8E5M2 => {
            if precision.compute != precision.storage {
                return Err(Error::unsupported(
                    "FP8 storage requires matching compute dtype",
                ));
            }
            let Some(scale) = &precision.scale else {
                return Err(Error::invalid(
                    "FP8 precision requires channel or block scales",
                ));
            };
            if let ScaleGranularity::Block { elements } = scale.granularity
                && elements == 0
            {
                return Err(Error::invalid("FP8 block scale size must be positive"));
            }
        }
        DType::Fp4E2M1 => {
            if precision.compute != DType::Fp4E2M1 {
                return Err(Error::unsupported(
                    "NVFP4 storage requires FP4 compute dtype",
                ));
            }
            let Some(scale) = &precision.scale else {
                return Err(Error::invalid("NVFP4 precision requires block scales"));
            };
            if scale.dtype != DType::Fp8E4M3
                || scale.granularity
                    != (ScaleGranularity::Block {
                        elements: NVFP4_BLOCK_ELEMENTS,
                    })
            {
                return Err(Error::invalid(
                    "NVFP4 requires E4M3 scales with block size 16",
                ));
            }
        }
        DType::U32 => {
            return Err(Error::unsupported(
                "index dtype U32 is not a tensor compute precision",
            ));
        }
    }
    if !matches!(precision.accumulator, DType::F32 | DType::F16) {
        return Err(Error::unsupported(
            "precision plan requires F32 or F16 accumulation",
        ));
    }
    Ok(())
}
