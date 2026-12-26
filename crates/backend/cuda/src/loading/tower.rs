//! Graph-described encoder towers: a convolution stem and a body graph per declared modality.
//!
//! A tower encodes every item of a media plan into rows at the language model's width. Its
//! workspace lives only for one encode and is dropped after the rows are read back, so the bytes a
//! request quotes ([`LoadedTower::footprint`]) are exactly the bytes it allocates.
use crate::device::{ColdPath, CudaDevice, device_error};
use crate::kernel_source::runtime::bf16;
use crate::resident::encoder::graph::EncoderGraph;
use crate::resident::encoder::stem::{StemProgram, StemWorkspace};
use infer_core::{Error, Result};
use infer_ir::{MediaPlan, Modality, TensorSpec};
use infer_models::{QuantizedPackage, TensorDtype};
use infer_spi::EncoderTower;
use std::time::Instant;

/// Staging bound for one tower tensor read from the package.
const STAGING_BYTES: u64 = 512 * 1024 * 1024;

/// One bound tower and the modality it encodes.
pub struct LoadedTower {
    modality: Modality,
    tower: EncoderTower,
    stem: StemProgram,
    body: EncoderGraph,
    /// Width of the rows the body emits.
    output: usize,
}

impl LoadedTower {
    /// Bind every tower the package declares, in modality order.
    ///
    /// # Errors
    /// Rejects a tower whose weights are missing, of an unsupported dtype or of the wrong size, a
    /// body with an operator the encoder graph program cannot run, or a body whose output is not
    /// the language model's width.
    pub fn bind_all(
        device: &CudaDevice,
        package: &mut QuantizedPackage,
        wanted: impl Fn(&Modality) -> bool,
    ) -> Result<Vec<Self>> {
        let declared = package.imported.modalities.clone();
        let hidden = package.imported.model.hidden_size;
        declared
            .into_iter()
            .filter(|plan| wanted(&plan.modality))
            .filter_map(|plan| Some((plan.modality, plan.tower?)))
            .map(|(modality, tower)| Self::bind(device, package, modality, tower, hidden))
            .collect()
    }

    fn bind(
        device: &CudaDevice,
        package: &mut QuantizedPackage,
        modality: Modality,
        tower: EncoderTower,
        hidden: usize,
    ) -> Result<Self> {
        let prefix = tower.prefix.clone();
        let stem = StemProgram::new(device, &tower.stem, |slot, _| {
            read(package, &format!("{prefix}{slot}"))
        })?;
        let body = EncoderGraph::new(device, &tower.body, |_: &TensorSpec, slot| {
            read(package, &format!("{prefix}{slot}"))
        })?;
        let output = body.output_width()?;
        if output != hidden {
            return Err(Error::invalid(format!(
                "{modality:?} tower emits rows of {output}, the language model reads {hidden}"
            )));
        }
        tracing::info!(target: "infer::load", modality = ?modality, prefix = %prefix,
            "bound encoder tower");
        let loaded = Self {
            modality,
            tower,
            stem,
            body,
            output,
        };
        loaded.warmup(device)?;
        Ok(loaded)
    }

    /// Run one minimal chunk through the stem and body at load time so cuBLASLt handles, kernels,
    /// and driver lazy setup do not stall the first media request.
    fn warmup(&self, device: &CudaDevice) -> Result<()> {
        let started = Instant::now();
        let frames = self.tower.stem.chunk_frames;
        let windows = self.tower.windows(frames)?;
        let rows: usize = windows.iter().sum();
        let features = vec![0.0_f32; self.tower.stem.height * frames];
        let mut stem_workspace = StemWorkspace::default();
        let mut workspace = EncoderGraph::workspace();
        let input = self.body.input_rows(device, &mut workspace, rows)?;
        let width = self.tower.stem.width;
        let item_rows = self.tower.stem.rows(frames)?;
        let out = input.slice(0..item_rows * width)?;
        self.stem
            .run(device, &mut stem_workspace, (&features, frames), out)?;
        let _ = self.body.run(device, &mut workspace, &windows)?;
        device.sync_stream(ColdPath::loading())?;
        drop(stem_workspace);
        drop(workspace);
        let warmup_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        tracing::info!(
            target: "infer::load",
            modality = ?self.modality,
            frames,
            rows,
            warmup_ms,
            "warmed encoder tower"
        );
        Ok(())
    }

    /// Modality this tower encodes.
    #[must_use]
    pub const fn modality(&self) -> &Modality {
        &self.modality
    }

    /// Stem frames and attention windows of every item of `plan`, in item order.
    fn items(&self, plan: &MediaPlan) -> Result<Vec<(usize, Vec<usize>)>> {
        plan.items()
            .iter()
            .map(|item| {
                let (temporal, height, frames) = item.grid;
                if item.modality != self.modality
                    || temporal != 1
                    || height != self.tower.stem.height
                {
                    return Err(Error::invalid(
                        "media item disagrees with its encoder tower",
                    ));
                }
                Ok((frames, self.tower.windows(frames)?))
            })
            .collect()
    }

    /// Device bytes one encode of `plan` allocates: the stem and body workspaces, plus the
    /// encoded rows the request retains.
    ///
    /// # Errors
    /// Rejects items that disagree with the tower, and overflow.
    pub fn footprint(&self, plan: &MediaPlan) -> Result<u64> {
        let mut rows = 0usize;
        let mut stem = 0u64;
        for (frames, windows) in self.items(plan)? {
            rows = rows
                .checked_add(windows.iter().sum())
                .ok_or_else(|| Error::invalid("tower rows overflow"))?;
            stem = stem
                .checked_add(self.stem.workspace_bytes(frames)?)
                .ok_or_else(|| Error::invalid("tower workspace overflow"))?;
        }
        let retained = rows
            .checked_mul(self.output)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| Error::invalid("tower rows overflow"))?;
        [stem, self.body.workspace_bytes(rows)?, retained]
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .ok_or_else(|| Error::invalid("tower footprint overflow"))
    }

    /// Encode the items of `plan` that reach `from` or later and return their rows,
    /// `[rows, hidden]` in item order, with the first row of each item. An item that ends before
    /// `from` already sits in a reused prefix, so it is not encoded and its base row is where the
    /// next encoded item starts. Waits for the device before returning.
    ///
    /// # Errors
    /// Rejects items that disagree with the tower or their payload, and reports device failures.
    pub fn encode(
        &self,
        device: &CudaDevice,
        plan: &MediaPlan,
        from: usize,
    ) -> Result<(Vec<f32>, Vec<usize>)> {
        let mut sequences = Vec::new();
        let mut bases = Vec::with_capacity(plan.items().len());
        let mut encoded = Vec::with_capacity(plan.items().len());
        for ((frames, windows), item) in self.items(plan)?.into_iter().zip(plan.items()) {
            let base = sequences.iter().sum();
            bases.push(base);
            if item.span.end > from {
                sequences.extend_from_slice(&windows);
                encoded.push((frames, item, base));
            }
        }
        let rows: usize = sequences.iter().sum();
        if rows == 0 {
            return Ok((Vec::new(), bases));
        }
        let mut stem_workspace = StemWorkspace::default();
        let mut workspace = EncoderGraph::workspace();
        let input = self.body.input_rows(device, &mut workspace, rows)?;
        let width = self.tower.stem.width;
        for (frames, item, base) in encoded {
            let features = item
                .pixels
                .patches()
                .ok_or_else(|| Error::invalid("audio media carries no features"))?;
            let item_rows = self.tower.stem.rows(frames)?;
            let out = input.slice(base * width..(base + item_rows) * width)?;
            self.stem
                .run(device, &mut stem_workspace, (features, frames), out)?;
        }
        let output = self.body.run(device, &mut workspace, &sequences)?;
        let runtime = device.runtime();
        device.sync_stream(ColdPath::legacy_step_boundary())?;
        let values = runtime
            .read_buffer(output)
            .map_err(device_error)?
            .iter()
            .map(|value: &bf16| value.to_f32())
            .collect();
        drop(stem_workspace);
        Ok((values, bases))
    }
}

/// Row-major `f32` values of one BF16 or F32 package tensor.
fn read(package: &mut QuantizedPackage, name: &str) -> Result<Vec<f32>> {
    let source = package.source(name)?;
    let bytes = package.read(&source, STAGING_BYTES)?;
    match source.dtype {
        TensorDtype::BF16 => Ok(bytes
            .as_chunks::<{ size_of::<u16>() }>()
            .0
            .iter()
            .map(|pair| bf16::from_bits(u16::from_le_bytes(*pair)).to_f32())
            .collect()),
        TensorDtype::F32 => Ok(bytes
            .as_chunks::<{ size_of::<f32>() }>()
            .0
            .iter()
            .map(|quad| f32::from_le_bytes(*quad))
            .collect()),
        other => Err(Error::unsupported(format!(
            "encoder tower tensor {name} is {other:?}; BF16 or F32 expected"
        ))),
    }
}
