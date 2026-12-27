//! Cold-start roofline for the actual loaded linear graph, including mixed storage/compute.
//! Memory funding remains the complete pooled serving quote, not a weights-only estimate.
use super::LoadedModel;
use crate::device::device_error;
use crate::kernel_source::runtime::Attribute;
use crate::mlp::{ComputeFormat, ProjectionWeight};
use crate::tuning::pool_dense;
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::target::TensorRates;
use infer_executor::{EncoderConcurrency, derive_encoder_concurrency, roofline_concurrency_bound};
use infer_ir::TensorOp;

/// Clock attributes are in kilohertz.
const HZ_PER_KHZ: u128 = 1000;
/// Multiply and accumulate count as two operations.
const FLOPS_PER_MAC: u128 = 2;
/// Both supported SM families have 128 scalar F32 lanes, each executing an FMA.
const SCALAR_F32: u128 = 256;

/// Tensor core rates of the device, read by this graph's precisions.
#[derive(Clone, Copy)]
struct Rates(TensorRates);
impl Rates {
    fn compute(self, mode: Compute) -> Result<u128> {
        match mode {
            Compute::Fp4 => self
                .0
                .fp4
                .ok_or_else(|| Error::unsupported("native FP4 roofline on this architecture")),
            Compute::Fp8 => self
                .0
                .fp8
                .ok_or_else(|| Error::unsupported("native FP8 roofline on this architecture")),
            Compute::Dense => Ok(self.0.dense),
            Compute::Scalar => Ok(self.0.dense.min(SCALAR_F32)),
        }
    }
}
#[derive(Clone, Copy)]
enum Compute {
    Fp4,
    Fp8,
    Dense,
    Scalar,
}
fn extent(elements: usize) -> Result<u128> {
    u64::try_from(elements)
        .map(u128::from)
        .map_err(device_error)
}
fn mul(a: u128, b: u128) -> Result<u128> {
    a.checked_mul(b)
        .ok_or_else(|| Error::invalid("concurrency roofline overflow"))
}
fn add(a: u128, b: u128) -> Result<u128> {
    a.checked_add(b)
        .ok_or_else(|| Error::invalid("concurrency roofline overflow"))
}

impl LoadedModel {
    /// Derive default concurrent sequence slots for a KV-free bidirectional encoder from device
    /// memory budget, SM count, and model activation bytes per token.
    ///
    /// # Errors
    /// Rejects non-encoder models or zero memory budgets.
    pub fn encoder_concurrency_bound(&self, state_budget: u64) -> Result<usize> {
        let encoder = self
            .encoder
            .as_ref()
            .ok_or_else(|| Error::invalid("encoder concurrency requested for decoder model"))?;
        let bytes_per_token = encoder.activation_bytes_per_token();
        let EncoderConcurrency {
            selected,
            memory_bound,
            compute_bound: sm_bound,
        } = derive_encoder_concurrency(
            state_budget,
            self.profile.multiprocessors,
            bytes_per_token,
        )?;
        tracing::info!(
            target: "infer::load",
            architecture = %self.profile.architecture,
            multiprocessors = self.profile.multiprocessors,
            activation_bytes_per_token = bytes_per_token,
            memory_bound,
            sm_bound,
            selected,
            "derived encoder concurrency bound"
        );
        Ok(selected)
    }

    fn roofline_mode(
        &self,
        id: TensorId,
        weight: &ProjectionWeight,
        n: usize,
        k: usize,
    ) -> Compute {
        match weight.compute_format() {
            ComputeFormat::Fp4 if self.weights.input_scales.contains_key(&id) => Compute::Fp4,
            ComputeFormat::Fp8 if self.weights.fp8_inputs.contains(&id) => Compute::Fp8,
            _ if pool_dense::supported([1, n, k]) => Compute::Scalar,
            _ => Compute::Dense,
        }
    }
    pub(crate) fn concurrency_roofline(&self) -> Result<Option<usize>> {
        if self.is_encoder() {
            return Ok(None);
        }
        if self.graph.nodes.iter().any(|node| {
            matches!(
                node.op,
                TensorOp::MoeRoute { .. }
                    | TensorOp::ExpertLinear { .. }
                    | TensorOp::MoeCombine { .. }
            )
        }) {
            tracing::debug!(target:"infer::load","routed-expert roofline unavailable; concurrency uses memory bounds");
            return Ok(None);
        }
        let Some(rates) = self.device.target().tensor_rates().map(Rates) else {
            tracing::debug!(target:"infer::load",architecture=%self.profile.architecture,
                "compute roofline unavailable; concurrency uses memory and protocol bounds");
            return Ok(None);
        };
        let clock = u128::from(self.device.attribute(Attribute::ClockKhz)?);
        let chip_peak = mul(
            mul(u128::from(self.profile.multiprocessors), clock)?,
            mul(HZ_PER_KHZ, rates.0.normalization)?,
        )?;
        let mut memory_bytes = 0;
        let mut normalized_flops = 0;
        for projection in self.weights.projections_of(&self.graph) {
            if projection.constant_input {
                continue;
            }
            let weight = projection
                .weight
                .ok_or_else(|| Error::invariant("roofline projection weight"))?;
            let [_, n, k] = projection.shape(1)?;
            let rate = rates.compute(self.roofline_mode(projection.weight_id, weight, n, k))?;
            memory_bytes = add(memory_bytes, extent(weight.resident_bytes())?)?;
            let flops = mul(mul(extent(n)?, extent(k)?)?, FLOPS_PER_MAC)?;
            normalized_flops = add(normalized_flops, mul(flops, rates.0.normalization / rate)?)?;
        }
        let result = roofline_concurrency_bound(
            memory_bytes,
            normalized_flops,
            chip_peak,
            u128::from(self.profile.memory_bandwidth_bytes_per_second()),
            self.weights.batch_width.max(1),
        )?;
        tracing::debug!(target:"infer::load",roofline_bound=?result,
            weight_bytes=%memory_bytes,normalized_flops=%normalized_flops,clock_khz=%clock,
            target_rows=self.weights.batch_width.max(1),"default concurrency compute/bandwidth bound");
        Ok(result)
    }
}
