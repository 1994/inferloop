//! Driver-only fatbin implementation of element-wise and slicing kernels (`core-ops.fatbin`).
use super::core_module::{core_entries, idx, record_3d, u32_of};
use super::runtime::Argument;
use crate::contract::buffer::{Bf16, Buffer, Width};
use crate::contract::kernels::State;
use crate::contract::plan::{BinaryOp, MediaFeatureRowsPlan, SplitPlan, UnaryOp};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};

const THREADS: u32 = 256;
const MEDIA_FLAG_FIELD: usize = 3;

/// Element-wise and slicing kernels backed by `core-ops.fatbin`.
pub struct FatbinState {
    ordinal: usize,
}

impl FatbinState {
    /// Build the state launcher for `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    fn record_media_feature_rows<T: Width>(
        &self,
        recording: &Recording<'_>,
        name: &'static str,
        plan: &MediaFeatureRowsPlan,
        out: Buffer<'_, T>,
        a: Buffer<'_, T>,
        (feature, metadata): (Buffer<'_, f32>, Buffer<'_, i32>),
    ) -> Result<()> {
        let MediaFeatureRowsPlan {
            rows,
            dimension,
            fields,
        } = *plan;
        let elements = rows
            .checked_mul(dimension)
            .ok_or_else(|| Error::invalid("media feature extent overflow"))?;
        if rows == 0
            || dimension == 0
            || fields <= MEDIA_FLAG_FIELD
            || out.len() != elements
            || a.len() != elements
            || feature.len() != elements
            || metadata.len() < rows.saturating_mul(fields)
        {
            return Err(Error::invalid("media feature buffers"));
        }
        recording.retain(out);
        recording.retain(a);
        recording.retain(feature);
        recording.retain(metadata);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function(name)?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(a),
                Argument::buffer(feature),
                Argument::buffer(metadata),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(dimension)?),
                Argument::I32(idx(fields)?),
            ],
        )
    }
}

impl State for FatbinState {
    fn unary(
        &self,
        recording: &Recording<'_>,
        op: UnaryOp,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
    ) -> Result<()> {
        let len = out.len();
        let _ = x.require("state unary input", len)?;
        if len == 0 {
            return Ok(());
        }
        recording.retain(out);
        recording.retain(x);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_unary")?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::I32(idx(len)?),
                Argument::I32(i32::from(op == UnaryOp::Sigmoid)),
            ],
        )
    }

    fn binary(
        &self,
        recording: &Recording<'_>,
        op: BinaryOp,
        out: Buffer<'_, f32>,
        a: Buffer<'_, f32>,
        b: Buffer<'_, f32>,
    ) -> Result<()> {
        let len = out.len();
        let _ = a.require("state binary a", len)?;
        let _ = b.require("state binary b", len)?;
        if len == 0 {
            return Ok(());
        }
        recording.retain(out);
        recording.retain(a);
        recording.retain(b);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_binary")?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(a),
                Argument::buffer(b),
                Argument::I32(idx(len)?),
                Argument::I32(i32::from(op == BinaryOp::Multiply)),
            ],
        )
    }

    fn unary_bf16(
        &self,
        recording: &Recording<'_>,
        op: UnaryOp,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let len = out.len();
        let _ = x.require("state unary bf16 input", len)?;
        if len == 0 {
            return Ok(());
        }
        recording.retain(out);
        recording.retain(x);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_unary_bf16")?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::I32(idx(len)?),
                Argument::I32(i32::from(op == UnaryOp::Sigmoid)),
            ],
        )
    }

    fn binary_bf16(
        &self,
        recording: &Recording<'_>,
        op: BinaryOp,
        out: Buffer<'_, Bf16>,
        a: Buffer<'_, Bf16>,
        b: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let len = out.len();
        let _ = a.require("state binary bf16 a", len)?;
        let _ = b.require("state binary bf16 b", len)?;
        if len == 0 {
            return Ok(());
        }
        recording.retain(out);
        recording.retain(a);
        recording.retain(b);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_binary_bf16")?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(a),
                Argument::buffer(b),
                Argument::I32(idx(len)?),
                Argument::I32(i32::from(op == BinaryOp::Multiply)),
            ],
        )
    }

    fn copy(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
    ) -> Result<()> {
        let len = out.len();
        let _ = x.require("state copy input", len)?;
        if len == 0 {
            return Ok(());
        }
        recording.retain(out);
        recording.retain(x);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_copy")?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::I32(idx(len)?),
            ],
        )
    }

    fn copy_bf16(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let len = out.len();
        let _ = x.require("state copy bf16 input", len)?;
        if len == 0 {
            return Ok(());
        }
        recording.retain(out);
        recording.retain(x);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_copy_bf16")?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::I32(idx(len)?),
            ],
        )
    }

    fn widen_bf16(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let len = out.len();
        let _ = x.require("state widen bf16 input", len)?;
        if len == 0 {
            return Ok(());
        }
        recording.retain(out);
        recording.retain(x);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_widen_bf16")?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::I32(idx(len)?),
            ],
        )
    }

    fn scale_bf16(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        scalar: Buffer<'_, f32>,
    ) -> Result<()> {
        let len = out.len();
        let _ = x.require("state scale bf16 input", len)?;
        let span = scale_span(len, scalar.len())?;
        if len == 0 {
            return Ok(());
        }
        recording.retain(out);
        recording.retain(x);
        recording.retain(scalar);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_scale_bf16")?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(scalar),
                Argument::I32(idx(len)?),
                Argument::I32(idx(span)?),
            ],
        )
    }

    fn split_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &SplitPlan,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let SplitPlan {
            rows,
            stride,
            width,
            part,
        } = *plan;
        if rows == 0 || stride == 0 || width == 0 {
            return Err(Error::invalid("split bf16 extents must be positive"));
        }
        let end = part
            .checked_add(1)
            .and_then(|next| next.checked_mul(width))
            .ok_or_else(|| Error::invalid("split bf16 slice overflow"))?;
        if end > stride {
            return Err(Error::invalid("split bf16 part outside stride"));
        }
        let _ = out.require("split bf16 output", rows * width)?;
        let _ = x.require("split bf16 input", rows * stride)?;
        recording.retain(out);
        recording.retain(x);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_split_bf16")?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(stride)?),
                Argument::I32(idx(width)?),
                Argument::I32(idx(part)?),
            ],
        )
    }

    fn media_feature_rows(
        &self,
        recording: &Recording<'_>,
        plan: &MediaFeatureRowsPlan,
        out: Buffer<'_, f32>,
        a: Buffer<'_, f32>,
        media: (Buffer<'_, f32>, Buffer<'_, i32>),
    ) -> Result<()> {
        self.record_media_feature_rows(recording, "core_media_feature_rows", plan, out, a, media)
    }

    fn media_feature_rows_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &MediaFeatureRowsPlan,
        out: Buffer<'_, Bf16>,
        a: Buffer<'_, Bf16>,
        media: (Buffer<'_, f32>, Buffer<'_, i32>),
    ) -> Result<()> {
        self.record_media_feature_rows(
            recording,
            "core_media_feature_rows_bf16",
            plan,
            out,
            a,
            media,
        )
    }

    fn scale(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        scalar: Buffer<'_, f32>,
    ) -> Result<()> {
        let len = out.len();
        let _ = x.require("state scale input", len)?;
        let span = scale_span(len, scalar.len())?;
        if len == 0 {
            return Ok(());
        }
        recording.retain(out);
        recording.retain(x);
        recording.retain(scalar);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_scale")?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(scalar),
                Argument::I32(idx(len)?),
                Argument::I32(idx(span)?),
            ],
        )
    }

    fn split(
        &self,
        recording: &Recording<'_>,
        plan: &SplitPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
    ) -> Result<()> {
        let SplitPlan {
            rows,
            stride,
            width,
            part,
        } = *plan;
        if rows == 0 || stride == 0 || width == 0 {
            return Err(Error::invalid("split extents must be positive"));
        }
        let end = part
            .checked_add(1)
            .and_then(|next| next.checked_mul(width))
            .ok_or_else(|| Error::invalid("split slice overflow"))?;
        if end > stride {
            return Err(Error::invalid("split part outside stride"));
        }
        let _ = out.require("split output", rows * width)?;
        let _ = x.require("split input", rows * stride)?;
        recording.retain(out);
        recording.retain(x);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_split")?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(stride)?),
                Argument::I32(idx(width)?),
                Argument::I32(idx(part)?),
            ],
        )
    }

    fn clear(&self, recording: &Recording<'_>, out: Buffer<'_, f32>) -> Result<()> {
        let len = out.len();
        if len == 0 {
            return Ok(());
        }
        recording.retain(out);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_zero")?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![Argument::buffer(out), Argument::I32(idx(len)?)],
        )
    }
}

/// Elements each scale factor covers: the scalars split `len` into equal contiguous spans.
fn scale_span(len: usize, scalars: usize) -> Result<usize> {
    if scalars == 0 || !len.is_multiple_of(scalars) {
        return Err(Error::invalid(
            "state scale scalars do not divide the buffer",
        ));
    }
    Ok((len / scalars).max(1))
}
