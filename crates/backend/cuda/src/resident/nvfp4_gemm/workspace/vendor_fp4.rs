//! Gated MLPs run as three cuBLASLt NVFP4 projections and one quantizer.
use super::{Workspace, fp4_quant_plan, norm_fp4};
use crate::device::CudaDevice;
use crate::device::vendor_fp8::GEMM_RANK;
use crate::device::vendor_fp8::nvfp4::{
    Gemm, PRODUCT_ALIGNMENT, Product, ProductType, tiled_bytes,
};
use crate::kernel_source::runtime::{Allocation, bf16, f8e4m3fn};
use crate::mlp::ProjectionWeight;
use crate::resident::ProgramWeights;
use crate::resident::arena::SlotMemory;
use crate::resident::buffers::RowMajor;
use crate::resident::capture::error;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{Buffer, Kernels, Recording};
use infer_ir::{DataflowGraph, TensorOp};
use std::collections::BTreeMap;

/// Extents of one gated MLP over `rows` token rows.
#[derive(Clone, Copy, Debug)]
pub struct MlpExtents {
    pub rows: usize,
    pub columns: usize,
    pub hidden: usize,
    pub outputs: usize,
}

/// Global activation scales of the gate and up input and of the down input.
#[derive(Clone, Copy, Debug)]
pub struct MlpScales {
    pub input: f32,
    pub down: f32,
}

/// Bytes of the scale tiles a workspace holds for graphs of at most `rows` rows.
/// # Errors
/// Fails when a projection's tensor is missing or an extent overflows.
pub fn scale_tile_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    rows: usize,
) -> Result<u64> {
    if !weights.attention_profile.is_bf16() {
        return Ok(0);
    }
    let extents = graph
        .tensors
        .iter()
        .map(|tensor| Ok((tensor.id, tensor.elements()?)))
        .collect::<Result<BTreeMap<_, _>>>()?;
    let extent = |id| {
        extents
            .get(id)
            .copied()
            .ok_or_else(|| Error::invariant("projection tensor budget"))
    };
    let mut widest = 0;
    for node in &graph.nodes {
        if node.op == TensorOp::Linear && weights.input_scales.contains_key(&node.inputs[1]) {
            let shape = [rows, extent(&node.outputs[0])?, extent(&node.inputs[0])?];
            widest = widest.max(tiled_bytes(shape).unwrap_or_default());
        }
    }
    u64::try_from(widest).map_err(|_| Error::invalid("FP4 scale tile budget"))
}

impl Workspace {
    /// Whether the library runs every projection of a gated MLP. Asks it for the algorithms, so it
    /// must run before capture.
    pub(crate) fn prepare_library_mlp(&mut self, extents: MlpExtents) -> bool {
        let MlpExtents {
            rows,
            columns,
            hidden,
            outputs,
        } = extents;
        // The up product starts where the gate product ends, and the library wants it aligned.
        (rows * hidden * size_of::<bf16>()).is_multiple_of(PRODUCT_ALIGNMENT)
            && self
                .vendor_fp4
                .prepare([rows, hidden, columns], ProductType::Bf16)
            && self
                .vendor_fp4
                .prepare([rows, outputs, hidden], ProductType::F32)
    }

    /// Hold scale tiles for every library projection of graphs up to `rows` rows. Captured graphs
    /// keep the tiles they recorded, so this sizes them for the widest graph and projection at
    /// once: [`scale_tile_bytes`].
    /// # Errors
    /// Fails when the tiles cannot be allocated.
    pub(crate) fn reserve_scale_tiles(
        &mut self,
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        rows: usize,
    ) -> Result<()> {
        self.library_rows = self.library_rows.max(rows);
        let need = usize::try_from(scale_tile_bytes(graph, weights, self.library_rows)?)
            .map_err(|_| Error::invalid("FP4 scale tile extent"))?;
        if self
            .fp4_scale_tiles
            .as_ref()
            .is_none_or(|tiles| tiles.len() < need)
        {
            self.fp4_scale_tiles = Some(device.tile().zeros::<f8e4m3fn>(need)?);
        }
        Ok(())
    }

    /// Record the gate and up projections of a prepared MLP and the quantizer that turns
    /// `silu(gate) * up` into the down projection's codes. `products` is an F32 slot of
    /// `[rows, hidden]` that nothing else holds live; both BF16 products fill it.
    /// # Errors
    /// Fails when an operand disagrees with the extents or a launch is rejected.
    pub(crate) fn record_library_swiglu(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        weights: [&ProjectionWeight; 2],
        scales: MlpScales,
        input: Buffer<'_, f32>,
        products: &SlotMemory,
        extents: MlpExtents,
    ) -> Result<()> {
        let MlpExtents {
            rows,
            columns,
            hidden,
            ..
        } = extents;
        self.quantize_swiglu_input((contract, scope), input, scales.input, (rows, columns))?;
        let products: Allocation<bf16> = products.allocation().map_err(error)?.reinterpret()?;
        let products = products.operand();
        let gate = products.slice(0..rows * hidden)?;
        let up = products.slice(rows * hidden..products.len())?;
        for (weight, product) in weights.into_iter().zip([gate, up]) {
            self.record_library_gemm(
                scope,
                (weight, scales.input),
                Product::Bf16(product),
                [rows, hidden, columns],
            )?;
        }
        let (codes, code_scales) = self
            .buffers
            .get(&(rows, hidden))
            .ok_or_else(|| error("FP4 quantization workspace missing"))?;
        contract.projection.quantize_swiglu_bf16(
            scope,
            &fp4_quant_plan(rows, hidden),
            codes.operand(),
            code_scales.operand(),
            (gate, up),
            scales.down,
        )
    }

    /// Record the down projection over the codes [`Self::record_library_swiglu`] wrote.
    /// # Errors
    /// Fails when an operand disagrees with the extents or a launch is rejected.
    pub(crate) fn record_library_down(
        &self,
        scope: &Recording<'_>,
        weight: &ProjectionWeight,
        scale: f32,
        output: RowMajor<'_, f32>,
        hidden: usize,
    ) -> Result<()> {
        self.record_library_gemm(
            scope,
            (weight, scale),
            Product::F32(output.buffer),
            [output.rows, output.columns, hidden],
        )
    }

    fn record_library_gemm(
        &self,
        scope: &Recording<'_>,
        (weight, scale): (&ProjectionWeight, f32),
        product: Product<'_>,
        extents: [usize; GEMM_RANK],
    ) -> Result<()> {
        let [rows, _, columns] = extents;
        let (codes, scales) = self
            .buffers
            .get(&(rows, columns))
            .ok_or_else(|| error("FP4 quantization workspace missing"))?;
        let tiles = self
            .fp4_scale_tiles
            .as_ref()
            .ok_or_else(|| error("FP4 scale tiles missing"))?;
        let recorded = self.vendor_fp4.record(
            scope,
            &Gemm {
                weight,
                scale,
                codes: codes.operand(),
                scales: scales.operand(),
                tiles: tiles.operand(),
                product,
                extents,
            },
        )?;
        if recorded {
            Ok(())
        } else {
            Err(error("FP4 library projection was not prepared"))
        }
    }

    /// Quantize the shared gate and up input, unless the norm before it already wrote the codes.
    pub(super) fn quantize_swiglu_input(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        input: Buffer<'_, f32>,
        scale: f32,
        (rows, columns): (usize, usize),
    ) -> Result<()> {
        let pending = self.norm_fp4.take();
        // The MLP overwrites shared quantization buffers; no reuse permit may span it.
        self.quant_reuse.clear();
        let (q, qs) = self
            .buffers
            .get(&(rows, columns))
            .ok_or_else(|| error("FP4 quantization workspace missing"))?;
        let (q, qs) = (q.operand(), qs.operand());
        let ready = pending.is_some_and(|pending| {
            pending.binding
                == norm_fp4::Binding {
                    pointer: input.address(),
                    rows,
                    columns,
                    scale_bits: scale.to_bits(),
                    codes: q.address(),
                    scales: qs.address(),
                }
        });
        #[cfg(test)]
        norm_fp4::record_consumption(ready);
        if ready {
            return Ok(());
        }
        contract
            .projection
            .quantize_fp4(scope, &fp4_quant_plan(rows, columns), q, qs, input, scale)
            .map_err(error)
    }
}
