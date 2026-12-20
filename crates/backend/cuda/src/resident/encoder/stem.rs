//! CUDA execution of a [`ConvStem`]: im2col plus a cuBLASLt GEMM per layer, then the row
//! projection and chunk positions, written straight into an encoder graph's input rows.
use crate::device::cublaslt::gemm_bf16_out;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{Allocation, bf16};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{Bf16, Buffer, Conv2dGeometry};
use infer_ir::{ConvStem, StemActivation, StemPositions};
use std::ops::Range;

/// Immutable stem with its resident BF16 weights.
pub struct StemProgram {
    stem: ConvStem,
    /// Per layer: the `[out, in * kernel_h * kernel_w]` weight and the `[out]` bias.
    layers: Vec<(Allocation<bf16>, Allocation<bf16>)>,
    projection: Allocation<bf16>,
}

/// Scratch elements one stem pass may hold; longer inputs convolve in several passes of whole
/// chunks, so the im2col buffers stay bounded however long the audio is (256 MiB of BF16).
pub(in crate::resident) const PASS_ELEMENTS: usize = 128 << 20;

/// Device buffers of a run, kept until the caller has waited for the stream: kernels read them
/// after `run` returns.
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

    /// Allocate `elements` zeroed device values this workspace owns and return the index.
    fn scratch(&mut self, device: &CudaDevice, elements: usize) -> Result<usize> {
        self.buffers.push(
            device
                .runtime()
                .zeros(elements.max(1))
                .map_err(device_error)?,
        );
        Ok(self.buffers.len() - 1)
    }
}

/// Buffers one pass reuses: per layer the unfolded columns and the mapped output, then the
/// row tokens and their projection.
struct Pass {
    maps: usize,
    layers: Vec<(usize, usize)>,
    tokens: usize,
    projected: usize,
    positions: Option<usize>,
}

/// The last map's geometry: `(height, columns, channels)`.
type MapShape = (usize, usize, usize);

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

    /// Device bytes a run over `frames` frames allocates in its workspace.
    ///
    /// # Errors
    /// Rejects invalid geometry or overflow.
    pub fn workspace_bytes(&self, frames: usize) -> Result<u64> {
        let (width, maps) = self.stem.chunks(frames)?;
        let group = self.pass_maps(width, maps, PASS_ELEMENTS)?;
        let (scratch, columns) = self.map_elements(width)?;
        let inputs = maps
            .div_ceil(group)
            .checked_mul(group * self.stem.height * width)
            .ok_or_else(|| Error::invalid("stem workspace overflow"))?;
        let positions = group * columns * self.stem.width;
        let elements = (group * scratch)
            .checked_add(inputs)
            .and_then(|n| n.checked_add(positions))
            .ok_or_else(|| Error::invalid("stem workspace overflow"))?;
        u64::try_from(elements * size_of::<bf16>())
            .map_err(|_| Error::invalid("stem workspace overflow"))
    }

    /// Scratch elements one map of `width` frames needs, and its output columns.
    pub(in crate::resident) fn map_elements(&self, width: usize) -> Result<(usize, usize)> {
        let stem = &self.stem;
        let shapes = stem.shapes(width)?;
        let mut channels = 1;
        let mut elements = 0usize;
        for (layer, [height, columns]) in stem.layers.iter().zip(&shapes) {
            let [kernel_h, kernel_w] = layer.kernel;
            let unfolded = channels * kernel_h * kernel_w;
            elements = (height * columns)
                .checked_mul(unfolded + layer.out_channels)
                .and_then(|n| n.checked_add(elements))
                .ok_or_else(|| Error::invalid("stem workspace overflow"))?;
            channels = layer.out_channels;
        }
        let [height, columns] = shapes.last().copied().unwrap_or([stem.height, width]);
        let rows = columns * (channels * height + stem.width);
        Ok((elements + rows, columns))
    }

    /// Maps one pass convolves: as many as `budget` scratch elements hold, at least one.
    fn pass_maps(&self, width: usize, maps: usize, budget: usize) -> Result<usize> {
        let (per_map, _) = self.map_elements(width)?;
        Ok((budget / per_map.max(1)).clamp(1, maps))
    }

    /// Write the rows of the row-major `[height, frames]` `features` into `out`, which holds at
    /// least `stem.rows(frames) * stem.width` values, and return the row count. Work is enqueued
    /// on the device stream; `workspace` must outlive it.
    ///
    /// # Errors
    /// Rejects features that disagree with the stem's height, an `out` that is too small,
    /// overflowing sizes, and kernel or allocation failures.
    pub fn run(
        &self,
        device: &CudaDevice,
        workspace: &mut StemWorkspace,
        input: (&[f32], usize),
        out: Buffer<'_, Bf16>,
    ) -> Result<usize> {
        self.run_in_passes(device, workspace, input, out, PASS_ELEMENTS)
    }

    pub(in crate::resident) fn run_in_passes(
        &self,
        device: &CudaDevice,
        workspace: &mut StemWorkspace,
        (features, frames): (&[f32], usize),
        out: Buffer<'_, Bf16>,
        budget: usize,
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
        let group = self.pass_maps(width, maps, budget)?;
        let pass = self.allocate_pass(device, workspace, group, width)?;
        let mut start = 0;
        while start < maps {
            let count = group.min(maps - start);
            let input = self.chunk_map(features, frames, width, start..start + count);
            let input = workspace.keep(device, input)?;
            let shape = self.convolve(device, workspace, &pass, count, (input, width))?;
            let first = start * shape.1;
            let last = rows.min((start + count) * shape.1);
            let target = out.slice(first * stem.width..last * stem.width)?;
            self.project(device, workspace, &pass, (count, shape), target)?;
            start += count;
        }
        Ok(rows)
    }

    /// Allocate the buffers every pass of `maps` maps of `width` frames reuses.
    fn allocate_pass(
        &self,
        device: &CudaDevice,
        workspace: &mut StemWorkspace,
        maps: usize,
        width: usize,
    ) -> Result<Pass> {
        let stem = &self.stem;
        let shapes = stem.shapes(width)?;
        let mut channels = 1;
        let mut layers = Vec::with_capacity(stem.layers.len());
        for (layer, [height, columns]) in stem.layers.iter().zip(&shapes) {
            let [kernel_h, kernel_w] = layer.kernel;
            let positions = maps * height * columns;
            layers.push((
                workspace.scratch(device, positions * channels * kernel_h * kernel_w)?,
                workspace.scratch(device, positions * layer.out_channels)?,
            ));
            channels = layer.out_channels;
        }
        let [height, columns] = shapes.last().copied().unwrap_or([stem.height, width]);
        let tokens = workspace.scratch(device, maps * columns * channels * height)?;
        let projected = workspace.scratch(device, maps * columns * stem.width)?;
        let positions = stem
            .positions
            .map(|positions| {
                let table = chunk_positions(positions, columns, maps * columns, stem.width);
                workspace.keep(device, table)
            })
            .transpose()?;
        Ok(Pass {
            maps,
            layers,
            tokens,
            projected,
            positions,
        })
    }

    /// Channel-last `[maps, height, width, 1]` chunks `maps` of `features`, the last zero-padded.
    fn chunk_map(
        &self,
        features: &[f32],
        frames: usize,
        width: usize,
        maps: Range<usize>,
    ) -> Vec<bf16> {
        let height = self.stem.height;
        let mut input = vec![bf16::ZERO; maps.len() * height * width];
        for (slot, map) in maps.enumerate() {
            for row in 0..height {
                for column in 0..width {
                    let frame = map * width + column;
                    if frame < frames {
                        input[(slot * height + row) * width + column] =
                            bf16::from_f32(features[row * frames + frame]);
                    }
                }
            }
        }
        input
    }

    /// Enqueue every layer over `maps` maps in buffer `current` of `width` columns; return the
    /// buffer holding the last map and its shape.
    fn convolve(
        &self,
        device: &CudaDevice,
        workspace: &StemWorkspace,
        pass: &Pass,
        maps: usize,
        (mut current, width): (usize, usize),
    ) -> Result<MapShape> {
        let stem = &self.stem;
        if maps > pass.maps {
            return Err(Error::invariant("stem pass exceeds its buffers"));
        }
        let kernels = device.kernels();
        let stream = device.tile().stream_id();
        // Pass buffers fit the largest pass; a shorter last pass reads exact-length prefixes.
        let part = |index: usize, len: usize| workspace.buffers[index].operand().slice(0..len);
        let (mut height, mut columns, mut channels) = (stem.height, width, 1);
        let mut current_len = maps * height * width;
        let layers = stem.layers.iter().zip(&self.layers).zip(&pass.layers);
        for ((layer, (weight, bias)), &(unfolded, mapped)) in layers {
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
            let unfolded_len = positions * geometry.columns()?;
            let values = positions * layer.out_channels;
            kernels.encoder.im2col(
                stream,
                part(unfolded, unfolded_len)?,
                part(current, current_len)?,
                geometry,
            )?;
            gemm_bf16_out(
                device,
                [positions, layer.out_channels, geometry.columns()?],
                part(unfolded, unfolded_len)?,
                weight.operand(),
                part(mapped, values)?,
            )?;
            kernels.encoder.bias_add(
                stream,
                (part(mapped, values)?, part(mapped, values)?),
                bias.operand(),
                (positions, layer.out_channels),
            )?;
            match stem.activation {
                StemActivation::GeluErf => kernels.encoder.gelu_erf(
                    stream,
                    part(mapped, values)?,
                    part(mapped, values)?,
                    values,
                )?,
            }
            (current, height, columns, channels) = (mapped, out_h, out_w, layer.out_channels);
            current_len = values;
        }
        Ok((height, columns, channels))
    }

    /// Flatten the last maps of a pass into rows, project them and write the rows `out` holds
    /// (a prefix: rows owed only to the last chunk's padding come last) with their positions.
    fn project(
        &self,
        device: &CudaDevice,
        workspace: &StemWorkspace,
        pass: &Pass,
        (maps, (height, columns, channels)): (usize, MapShape),
        out: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let stem = &self.stem;
        let kernels = device.kernels();
        let stream = device.tile().stream_id();
        let part = |index: usize, len: usize| workspace.buffers[index].operand().slice(0..len);
        let current = pass
            .layers
            .last()
            .map(|layer| layer.1)
            .ok_or_else(|| Error::invariant("stem has layers"))?;
        let flattened = channels * height;
        let tokens = maps * columns * flattened;
        kernels.encoder.map_tokens(
            stream,
            part(pass.tokens, tokens)?,
            part(current, tokens)?,
            (maps, height, columns, channels),
        )?;
        gemm_bf16_out(
            device,
            [maps * columns, stem.width, flattened],
            part(pass.tokens, tokens)?,
            self.projection.operand(),
            part(pass.projected, maps * columns * stem.width)?,
        )?;
        let output = out.len();
        let kept = part(pass.projected, output)?;
        match pass.positions {
            Some(table) => {
                kernels
                    .encoder
                    .add(stream, out, (kept, part(table, output)?), output)?;
            }
            None => device
                .runtime()
                .enqueue(|transfers| transfers.copy(out, kept))
                .map_err(device_error)?,
        }
        Ok(())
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
