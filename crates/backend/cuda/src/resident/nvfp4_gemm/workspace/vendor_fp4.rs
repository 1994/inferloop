//! Gated MLPs run as three cuBLASLt NVFP4 projections and one quantizer.
use super::super::QuantKind;
use super::{Extent, Workspace, fp4_quant_plan, norm_fp4, operand_key};
use crate::buffers::RowMajor;
use crate::device::CudaDevice;
use crate::device::device_error as error;
use crate::device::vendor_fp8::GEMM_RANK;
use crate::device::vendor_fp8::nvfp4::{
    Gemm, PRODUCT_ALIGNMENT, Product, ProductType, Weight, tiled_bytes,
};
use crate::kernel_source::runtime::{Allocation, bf16, f8e4m3fn};
use crate::mlp::ProjectionWeight;
use crate::resident::ProgramWeights;
use crate::resident::arena::SlotMemory;
use crate::resident::weights::ActivationQuantization;
use crate::resident::weights::activation::ActivationDtype;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{Bf16, Buffer, Kernels, Recording};
use infer_ir::DataflowGraph;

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

/// The operands the library reads of an NVFP4 projection weight.
fn library_weight(weight: &ProjectionWeight) -> Result<Weight<'_>> {
    let ProjectionWeight::Fp4(codes, scales, global) = weight else {
        return Err(error("FP4 projection weight"));
    };
    Ok(Weight {
        codes: codes.allocation().operand(),
        scales: scales.allocation().operand(),
        global: *global,
    })
}

/// Bytes of the scale tiles a workspace holds for graphs of at most `rows` rows.
/// # Errors
/// Fails when a projection's tensor is missing or an extent overflows.
pub fn scale_tile_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    rows: usize,
) -> Result<u64> {
    if !weights.attention_profile.is_bf16() && weights.activation_dtype != ActivationDtype::Bf16 {
        return Ok(0);
    }
    let mut widest = 0;
    for projection in weights.projections_of(graph) {
        if matches!(projection.activation, Some(ActivationQuantization::Fp4(_))) {
            widest = widest.max(tiled_bytes(projection.shape(rows)?).unwrap_or_default());
        }
    }
    u64::try_from(widest).map_err(|_| Error::invalid("FP4 scale tile budget"))
}

impl Workspace {
    /// Read-only check matching [`Self::prepare_library_mlp`] after preparation.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Consumed by LoweredGraph (T9 Step 1 parity, Step 2 production)"
        )
    )]
    pub(crate) fn library_mlp_prepared(&self, extents: MlpExtents) -> bool {
        let MlpExtents {
            rows,
            columns,
            hidden,
            outputs,
        } = extents;
        (rows * hidden * size_of::<bf16>()).is_multiple_of(PRODUCT_ALIGNMENT)
            && self
                .vendor_fp4
                .is_prepared([rows, hidden, columns], ProductType::Bf16)
            && self
                .vendor_fp4
                .is_prepared([rows, outputs, hidden], ProductType::F32)
    }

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
        let pending = self.norm_fp4.take();
        self.quantize_swiglu_input(
            (contract, scope),
            input,
            scales.input,
            (rows, columns),
            pending,
        )?;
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

    /// Ask the library for the BF16 projections of the prepared FP4 weights, and hold their scale
    /// tiles, when the graph keeps BF16 activations. Must run before capture.
    /// # Errors
    /// Fails when the tiles cannot be allocated.
    pub(super) fn prepare_library_bf16(
        &mut self,
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        shapes: &[[usize; GEMM_RANK]],
    ) -> Result<()> {
        if weights.activation_dtype != ActivationDtype::Bf16 {
            return Ok(());
        }
        let mut widest = 0;
        for &shape in shapes {
            // Wider graphs run no library FP4 projection, and no budget holds tiles for them.
            if shape[0] <= self.library_rows && self.vendor_fp4.prepare(shape, ProductType::Bf16) {
                widest = widest.max(shape[0]);
            }
        }
        if widest > 0 {
            self.reserve_scale_tiles(device, graph, weights, widest)?;
        }
        Ok(())
    }

    /// Record an NVFP4 projection of `rows` BF16 rows straight into BF16 rows. Sibling
    /// projections of one input share its codes.
    ///
    /// False means that the library does not run this shape, and nothing was recorded.
    /// # Errors
    /// Fails when the workspace was not prepared for the shape, or a launch is rejected.
    pub(super) fn record_fp4_bf16(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        (weight, scale): (&ProjectionWeight, f32),
        (input, columns): (Buffer<'_, Bf16>, usize),
        output: Buffer<'_, Bf16>,
        rows: usize,
    ) -> Result<bool> {
        let (Some(tiles), Some((codes, scales))) = (
            self.fp4_scale_tiles.as_ref(),
            self.buffers.get(&(rows, columns)),
        ) else {
            return Ok(false);
        };
        let (codes, scales) = (codes.operand(), scales.operand());
        let gemm = Gemm {
            weight: library_weight(weight)?,
            scale,
            codes,
            scales,
            tiles: tiles.operand(),
            product: Product::Bf16(output),
            extents: [rows, output.len() / rows.max(1), columns],
        };
        if !self.vendor_fp4.can_record(&gemm) {
            return Ok(false);
        }
        let extents = Extent::narrow(input).zip(Extent::narrow(output));
        let kind = QuantKind::Fp4(scale.to_bits());
        let key = extents.and_then(|extents| {
            operand_key(extents, [rows, columns], kind, (codes, scales), false)
        });
        let (reuse, ticket) = self.quant_reuse.prepare(key);
        let result = (|| {
            if !reuse {
                let plan = fp4_quant_plan(rows, columns);
                contract
                    .projection
                    .quantize_fp4_bf16(scope, &plan, codes, scales, input, scale)?;
            }
            self.vendor_fp4.record(scope, &gemm)
        })();
        self.quant_reuse.finish(ticket, matches!(result, Ok(true)));
        result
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
                weight: library_weight(weight)?,
                scale,
                codes: codes.operand(),
                scales: scales.operand(),
                tiles: tiles.operand(),
                product,
                extents,
            },
        )?;
        recorded.ok_or_else(|| error("FP4 library projection was not prepared"))
    }

    /// Quantize the shared gate and up input, unless the norm before it already wrote the codes.
    pub(super) fn quantize_swiglu_input(
        &mut self,
        (contract, scope): (&Kernels, &Recording<'_>),
        input: Buffer<'_, f32>,
        scale: f32,
        (rows, columns): (usize, usize),
        pending: Option<norm_fp4::Pending>,
    ) -> Result<()> {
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
