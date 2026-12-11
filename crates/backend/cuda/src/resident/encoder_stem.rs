//! CUDA execution of a [`ConvStem`]: im2col plus a cuBLASLt GEMM per layer, then the row
//! projection and chunk positions, written straight into an encoder graph's input rows.
use crate::device::cublaslt::gemm_bf16_out;
use crate::device::{CudaDevice, device_error};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{Bf16, Buffer, Conv2dGeometry};
use infer_cuda_kernels::runtime::{Allocation, bf16};
use infer_ir::{ConvStem, StemActivation, StemPositions};

/// Immutable stem with its resident BF16 weights.
pub struct StemProgram {
    stem: ConvStem,
    /// Per layer: the `[out, in * kernel_h * kernel_w]` weight and the `[out]` bias.
    layers: Vec<(Allocation<bf16>, Allocation<bf16>)>,
    projection: Allocation<bf16>,
}

/// Device buffers of the last run, kept until the next run replaces them: kernels read them
/// after `run` returns, so the caller waits for the stream before running again.
#[derive(Default)]
pub struct StemWorkspace {
    buffers: Vec<Allocation<bf16>>,
}

impl StemWorkspace {
    /// Upload `values` into a buffer this workspace owns and return its index.
    fn keep(&mut self, device: &CudaDevice, values: Vec<bf16>) -> Result<usize> {
        self.buffers
            .push(device.runtime().upload(values).map_err(device_error)?);
        Ok(self.buffers.len() - 1)
    }
}

impl StemProgram {
    /// Bind `stem`, reading each slot's row-major `f32` values of the given shape through `read`.
    ///
    /// # Errors
    /// Rejects invalid stem geometry, a weight whose values disagree with its shape, or a failed
    /// upload.
    pub fn new(
        device: &CudaDevice,
        stem: &ConvStem,
        mut read: impl FnMut(&str, &[usize]) -> Result<Vec<f32>>,
    ) -> Result<Self> {
        stem.shapes(stem.chunk_frames)?;
        let mut upload = |slot: &str, shape: &[usize]| -> Result<Allocation<bf16>> {
            let values = read(slot, shape)?;
            let expected = shape
                .iter()
                .try_fold(1usize, |n, d| n.checked_mul(*d))
                .ok_or_else(|| Error::invalid("stem weight size overflow"))?;
            if values.len() != expected {
                return Err(Error::invalid(format!("stem weight {slot} shape")));
            }
            device
                .runtime()
                .upload(values.into_iter().map(bf16::from_f32).collect())
                .map_err(device_error)
        };
        let mut layers = Vec::with_capacity(stem.layers.len());
        for layer in &stem.layers {
            let [kernel_h, kernel_w] = layer.kernel;
            let weight = upload(
                &layer.weight,
                &[layer.out_channels, layer.in_channels, kernel_h, kernel_w],
            )?;
            layers.push((weight, upload(&layer.bias, &[layer.out_channels])?));
        }
        let projection = upload(&stem.projection, &[stem.width, stem.flattened()?])?;
        Ok(Self {
            stem: stem.clone(),
            layers,
            projection,
        })
    }

    /// Write the rows of the row-major `[height, frames]` `features` into `out`, which holds at
    /// least `stem.rows(frames) * stem.width` values, and return the row count. Work is enqueued
    /// on the device stream.
    ///
    /// # Errors
    /// Rejects features that disagree with the stem's height, an `out` that is too small,
    /// overflowing sizes, and kernel or allocation failures.
    pub fn run(
        &self,
        device: &CudaDevice,
        workspace: &mut StemWorkspace,
        (features, frames): (&[f32], usize),
        out: Buffer<'_, Bf16>,
    ) -> Result<usize> {
        let stem = &self.stem;
        if features.len() != stem.height * frames {
            return Err(Error::invalid(
                "stem features disagree with height and frames",
            ));
        }
        let rows = stem.rows(frames)?;
        let output = rows
            .checked_mul(stem.width)
            .ok_or_else(|| Error::invalid("stem output overflow"))?;
        if out.len() < output {
            return Err(Error::invalid("stem output buffer is too small"));
        }
        let (width, maps) = stem.chunks(frames)?;
        let runtime = device.runtime();
        let kernels = device.kernels();
        let stream = device.tile().stream_id();
        workspace.buffers.clear();
        let input = self.chunk_map(features, frames, (width, maps));
        let current = workspace.keep(device, input)?;
        let (current, (height, columns, channels)) =
            self.convolve(device, workspace, maps, (current, width))?;
        let flattened = channels * height;
        let tokens = workspace.keep(device, vec![bf16::ZERO; maps * columns * flattened])?;
        let projected = workspace.keep(device, vec![bf16::ZERO; maps * columns * stem.width])?;
        let positions = stem
            .positions
            .map(|positions| {
                workspace.keep(
                    device,
                    chunk_positions(positions, columns, rows, stem.width),
                )
            })
            .transpose()?;
        let ws = &workspace.buffers;
        kernels.encoder.map_tokens(
            stream,
            ws[tokens].operand(),
            ws[current].operand(),
            (maps, height, columns, channels),
        )?;
        gemm_bf16_out(
            device,
            [maps * columns, stem.width, flattened],
            ws[tokens].operand(),
            self.projection.operand(),
            ws[projected].operand(),
        )?;
        // Rows owed only to the last chunk's padding come last, so the kept rows are a prefix.
        let kept = ws[projected].operand().slice(0..output)?;
        let out = out.slice(0..output)?;
        match positions {
            Some(table) => kernels.encoder.add(
                stream,
                out,
                (kept, ws[table].operand().slice(0..output)?),
                output,
            )?,
            None => runtime
                .enqueue(|transfers| transfers.copy(out, kept))
                .map_err(device_error)?,
        }
        Ok(rows)
    }

    /// Channel-last `[maps, height, width, 1]` chunks of `features`, the last zero-padded.
    fn chunk_map(
        &self,
        features: &[f32],
        frames: usize,
        (width, maps): (usize, usize),
    ) -> Vec<bf16> {
        let height = self.stem.height;
        let mut input = vec![bf16::ZERO; maps * height * width];
        for map in 0..maps {
            for row in 0..height {
                for column in 0..width {
                    let frame = map * width + column;
                    if frame < frames {
                        input[(map * height + row) * width + column] =
                            bf16::from_f32(features[row * frames + frame]);
                    }
                }
            }
        }
        input
    }

    /// Enqueue every layer over the maps in buffer `current` of `width` columns; return the
    /// buffer holding the last map and its `(height, columns, channels)`.
    fn convolve(
        &self,
        device: &CudaDevice,
        workspace: &mut StemWorkspace,
        maps: usize,
        (mut current, width): (usize, usize),
    ) -> Result<(usize, (usize, usize, usize))> {
        let stem = &self.stem;
        let kernels = device.kernels();
        let stream = device.tile().stream_id();
        let (mut height, mut columns, mut channels) = (stem.height, width, 1);
        for (layer, (weight, bias)) in stem.layers.iter().zip(&self.layers) {
            let geometry = Conv2dGeometry {
                maps,
                height,
                width: columns,
                channels,
                kernel: layer.kernel,
                stride: layer.stride,
                padding: layer.padding,
            };
            let [out_h, out_w] = geometry.output()?;
            let positions = maps * out_h * out_w;
            let unfolded =
                workspace.keep(device, vec![bf16::ZERO; positions * geometry.columns()?])?;
            let mapped =
                workspace.keep(device, vec![bf16::ZERO; positions * layer.out_channels])?;
            let ws = &workspace.buffers;
            kernels.encoder.im2col(
                stream,
                ws[unfolded].operand(),
                ws[current].operand(),
                geometry,
            )?;
            gemm_bf16_out(
                device,
                [positions, layer.out_channels, geometry.columns()?],
                ws[unfolded].operand(),
                weight.operand(),
                ws[mapped].operand(),
            )?;
            let values = positions * layer.out_channels;
            kernels.encoder.bias_add(
                stream,
                (ws[mapped].operand(), ws[mapped].operand()),
                bias.operand(),
                (positions, layer.out_channels),
            )?;
            match stem.activation {
                StemActivation::GeluErf => kernels.encoder.gelu_erf(
                    stream,
                    ws[mapped].operand(),
                    ws[mapped].operand(),
                    values,
                )?,
            }
            (current, height, columns, channels) = (mapped, out_h, out_w, layer.out_channels);
        }
        Ok((current, (height, columns, channels)))
    }
}

/// `rows` rows of sinusoidal positions that restart every `columns` rows.
fn chunk_positions(
    positions: StemPositions,
    columns: usize,
    rows: usize,
    width: usize,
) -> Vec<bf16> {
    let half = width / 2;
    let increment = positions.max_timescale.ln() / index(half.saturating_sub(1).max(1));
    let mut table = Vec::with_capacity(rows * width);
    for row in 0..rows {
        let time = index(row % columns);
        let angles = (0..half).map(|i| time * (-increment * index(i)).exp());
        table.extend(angles.clone().map(|a| bf16::from_f64(a.sin())));
        table.extend(angles.map(|a| bf16::from_f64(a.cos())));
    }
    table
}

const fn index(value: usize) -> f64 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "row and channel indices are far below 2^52"
    )]
    let value = value as f64;
    value
}

#[cfg(test)]
#[cfg(feature = "cuda")]
mod tests;
