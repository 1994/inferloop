//! Device-resident routing and selected-expert projections.
use super::arena::SlotMemory;
use super::buffers::buffer;
use super::capture::{Capture, error};
use crate::mlp::ProjectionWeight;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{ExpertPlan, RoutePlan};
use infer_cuda_kernels::contract::{ExpertWeight, Owner};
use infer_cuda_kernels::runtime::Allocation;
use infer_ir::{GroupedIntFormat, RouteScoring, TensorNode, TensorOp};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Existing supported routing reduction extent; this is a shape legality bound.
const MAX_ROUTING_EXPERTS: usize = 4096;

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

impl Capture<'_> {
    pub(super) fn record_moe(&self, node: &TensorNode, output: &SlotMemory) -> Result<()> {
        match node.op {
            TensorOp::MoeRoute {
                scoring: RouteScoring::Sigmoid { .. },
                ..
            } => self.record_sigmoid_route(node, output),
            TensorOp::MoeRoute {
                experts,
                active,
                normalize,
                scoring: RouteScoring::Softmax,
            } => self
                .weights
                .kernels
                .moe
                .route(
                    self.scope,
                    &RoutePlan {
                        experts,
                        active,
                        normalize,
                    },
                    buffer(output)?,
                    self.input_buffer(node.inputs[0])?,
                )
                .map_err(error),
            TensorOp::MoeCombine { active, hidden } => self
                .weights
                .kernels
                .moe
                .combine(
                    self.scope,
                    (active, hidden),
                    buffer(output)?,
                    self.input_buffer(node.inputs[0])?,
                    self.input_buffer(node.inputs[1])?,
                )
                .map_err(error),
            TensorOp::ExpertLinear {
                experts: _,
                active,
                input,
                output: rows,
                routed_input,
            } => self.record_experts(node, output, active, input, rows, routed_input),
            _ => Err(error("MoE capture operation")),
        }
    }
    fn record_experts(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        active: usize,
        input: usize,
        rows: usize,
        routed_input: bool,
    ) -> Result<()> {
        let bank = self
            .weights
            .expert_banks
            .get(&node.inputs[2])
            .ok_or_else(|| error("missing expert bank"))?;
        let weight = bank.projection.expert_weight(bank.quantized_inputs)?;
        self.weights
            .kernels
            .moe
            .experts(
                self.scope,
                &ExpertPlan {
                    experts: bank.experts,
                    active,
                    rows,
                    input,
                    routed_input,
                },
                buffer(output)?,
                self.input_buffer(node.inputs[0])?,
                self.input_buffer(node.inputs[1])?,
                weight,
            )
            .map_err(error)
    }
}

pub(super) fn validate_node(
    node: &TensorNode,
    specs: &BTreeMap<infer_core::TensorId, &infer_ir::TensorSpec>,
    weights: &super::ProgramWeights,
    input: usize,
    output: usize,
) -> Result<()> {
    if let TensorOp::ExpertLinear {
        experts,
        active,
        input: columns,
        output: rows,
        routed_input,
    } = node.op
    {
        if experts == 0
            || active == 0
            || active > experts
            || columns == 0
            || rows == 0
            || columns.checked_mul(if routed_input { active } else { 1 }) != Some(input)
            || active.checked_mul(rows) != Some(output)
            || active.checked_mul(2) != Some(specs[&node.inputs[1]].elements()?)
        {
            return Err(Error::invalid("expert projection geometry"));
        }
        weights
            .expert_banks
            .get(&node.inputs[2])
            .ok_or_else(|| Error::invalid("missing expert bank"))?
            .validate(experts, rows, columns)?;
    }
    if let TensorOp::MoeRoute {
        experts, active, ..
    } = node.op
        && (experts == 0
            || experts > MAX_ROUTING_EXPERTS
            || active == 0
            || active > experts
            || input != experts
            || active.checked_mul(2) != Some(output))
    {
        return Err(Error::invalid("routing geometry"));
    }
    if let TensorOp::MoeCombine { active, hidden } = node.op
        && (active == 0
            || hidden == 0
            || active.checked_mul(hidden) != Some(input)
            || output != hidden
            || active.checked_mul(2) != Some(specs[&node.inputs[1]].elements()?))
    {
        return Err(Error::invalid("expert combine geometry"));
    }
    if node.op == TensorOp::Scale && (input != output || specs[&node.inputs[1]].elements()? != 1) {
        return Err(Error::invalid("broadcast scale geometry"));
    }
    Ok(())
}

#[cfg(test)]
#[cfg(feature = "cuda")]
use infer_cuda_kernels::tile::moe::moe as kernels;

#[cfg(test)]
#[cfg(feature = "cuda")]
mod packed_tests;
#[cfg(test)]
#[cfg(feature = "cuda")]
mod tests;
