//! cuTile implementation of the element-wise and slicing family.
use super::aux;
use crate::tile::moe::moe as moe_kernels;
use crate::tile::runtime::Clear;
use crate::tile::{backend_error, borrowed, capture_scope};
use cuda_core::DType;
use cutile::prelude::*;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::buffer::Buffer;
use infer_cuda_kernels::contract::kernels::State;
use infer_cuda_kernels::contract::plan::{BinaryOp, MediaFeatureRowsPlan, SplitPlan, UnaryOp};
use infer_cuda_kernels::contract::recording::Recording;

/// Elements in one tile of these kernels.
const TILE: usize = 256;

/// State kernels compiled with cuTile.
pub struct TileState {
    ordinal: usize,
}

impl TileState {
    /// Build the implementation for one device ordinal.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    fn flat<T: DType>(
        &self,
        recording: &Recording<'_>,
        buffer: Buffer<'_, T>,
    ) -> Result<Tensor<T>> {
        recording.retain(buffer);
        borrowed(buffer, self.ordinal, &[buffer.len()])
    }

    /// Scale each row of `x` by its own scalar, rows being `out.len() / scalar.len()` wide; the
    /// caller has validated the extents. A row width the 2-D tile does not divide scales row by
    /// row through the 1-D kernel.
    fn scale_rows(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        scalar: Buffer<'_, f32>,
    ) -> Result<()> {
        let rows = scalar.len();
        let width = out.len() / rows;
        if !width.is_multiple_of(TILE) {
            for row in 0..rows {
                let span = row * width..(row + 1) * width;
                self.scale(
                    recording,
                    out.slice(span.clone())?,
                    x.slice(span)?,
                    scalar.slice(row..row + 1)?,
                )?;
            }
            return Ok(());
        }
        let scope = capture_scope(recording)?;
        let shape = [rows, width];
        recording.retain(out);
        recording.retain(x);
        let mut out = borrowed(out, self.ordinal, &shape)?;
        let x = borrowed(x, self.ordinal, &shape)?;
        let scalar = self.flat(recording, scalar)?;
        scope
            .record(
                aux::scale_rows((&mut out).partition([1, TILE]), &x, &scalar)
                    .generics(vec![width.to_string()]),
            )
            .map_err(backend_error)?;
        Ok(())
    }
}

impl State for TileState {
    fn unary(
        &self,
        recording: &Recording<'_>,
        op: UnaryOp,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let mut out = self.flat(recording, out)?;
        let x = self.flat(recording, x)?;
        scope
            .record(
                aux::unary((&mut out).partition([TILE]), &x)
                    .generics(vec![i32::from(op == UnaryOp::Sigmoid).to_string()]),
            )
            .map_err(backend_error)?;
        Ok(())
    }

    fn binary(
        &self,
        recording: &Recording<'_>,
        op: BinaryOp,
        out: Buffer<'_, f32>,
        a: Buffer<'_, f32>,
        b: Buffer<'_, f32>,
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let mut out = self.flat(recording, out)?;
        let a = self.flat(recording, a)?;
        let b = self.flat(recording, b)?;
        scope
            .record(
                aux::binary((&mut out).partition([TILE]), &a, &b)
                    .generics(vec![i32::from(op == BinaryOp::Multiply).to_string()]),
            )
            .map_err(backend_error)?;
        Ok(())
    }

    fn copy(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
    ) -> Result<()> {
        if out.len() != x.len() {
            return Err(Error::invalid("copy lengths"));
        }
        let scope = capture_scope(recording)?;
        let mut out = self.flat(recording, out)?;
        let x = self.flat(recording, x)?;
        scope
            .record(aux::copy((&mut out).partition([TILE]), &x))
            .map_err(backend_error)?;
        Ok(())
    }

    fn media_feature_rows(
        &self,
        recording: &Recording<'_>,
        plan: &MediaFeatureRowsPlan,
        out: Buffer<'_, f32>,
        a: Buffer<'_, f32>,
        (feature, metadata): (Buffer<'_, f32>, Buffer<'_, i32>),
    ) -> Result<()> {
        let MediaFeatureRowsPlan {
            rows,
            dimension,
            fields,
        } = *plan;
        let elements = rows
            .checked_mul(dimension)
            .ok_or_else(|| Error::invalid("media feature extent"))?;
        if rows == 0
            || dimension == 0
            || !dimension.is_multiple_of(TILE)
            || out.len() != elements
            || a.len() != elements
            || feature.len() != elements
            || metadata.len() < rows.saturating_mul(fields)
        {
            return Err(Error::invalid("media feature buffers"));
        }
        let scope = capture_scope(recording)?;
        let shape = [rows, dimension];
        recording.retain(out);
        recording.retain(a);
        recording.retain(feature);
        let mut out = borrowed(out, self.ordinal, &shape)?;
        let a = borrowed(a, self.ordinal, &shape)?;
        let feature = borrowed(feature, self.ordinal, &shape)?;
        let metadata = self.flat(recording, metadata)?;
        scope
            .record(
                aux::media_feature_rows((&mut out).partition([1, TILE]), &a, &feature, &metadata)
                    .generics(vec![dimension.to_string(), fields.to_string()]),
            )
            .map_err(backend_error)?;
        Ok(())
    }

    fn scale(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        scalar: Buffer<'_, f32>,
    ) -> Result<()> {
        if x.len() != out.len() || scalar.is_empty() || !out.len().is_multiple_of(scalar.len()) {
            return Err(Error::invalid("state scale buffers"));
        }
        if out.is_empty() {
            return Ok(());
        }
        if scalar.len() > 1 {
            return self.scale_rows(recording, out, x, scalar);
        }
        let scope = capture_scope(recording)?;
        let mut out = self.flat(recording, out)?;
        let x = self.flat(recording, x)?;
        let scalar = self.flat(recording, scalar)?;
        scope
            .record(moe_kernels::scale(
                (&mut out).partition([TILE]),
                &x,
                &scalar,
            ))
            .map_err(backend_error)?;
        Ok(())
    }

    fn split(
        &self,
        recording: &Recording<'_>,
        plan: &SplitPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let SplitPlan {
            rows,
            stride,
            width,
            part,
        } = *plan;
        recording.retain(out);
        recording.retain(x);
        let mut out = borrowed(
            out.require("split output", rows * width)?,
            self.ordinal,
            &[rows, width],
        )?;
        let x = borrowed(
            x.require("split input", rows * stride)?,
            self.ordinal,
            &[rows, stride],
        )?;
        let part = i32::try_from(part).map_err(|_| Error::invalid("split part exceeds i32"))?;
        scope
            .record(
                aux::split((&mut out).partition([1, width]), &x, part)
                    .generics(vec![stride.to_string(), width.to_string()]),
            )
            .map_err(backend_error)?;
        Ok(())
    }

    fn clear(&self, recording: &Recording<'_>, out: Buffer<'_, f32>) -> Result<()> {
        let scope = capture_scope(recording)?;
        let mut out = self.flat(recording, out)?;
        scope.record(Clear(&mut out)).map_err(backend_error)?;
        Ok(())
    }
}
