//! External hidden rows a pool's draft heads read, one per lane.
use crate::constants::MAX_VERIFICATION_WIDTH;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{Allocation, Staging};
use crate::resident::buffers::buffer;
use infer_core::{Error, Result};
use std::ops::Range;

/// Pinned ring depth, so that uploads never wait: between two stream barriers lie at most a full
/// verify width of catch-up steps, then the idle and the proposing lanes of the first draft step.
const UPLOAD_RING: usize = MAX_VERIFICATION_WIDTH + 2;

/// Contiguous rows, viewed whole by batched kernels and one by one by per-lane kernels.
pub(in crate::resident) struct ExternalRows {
    pub(super) memory: Allocation<f32>,
    pub(super) lanes: Vec<Allocation<f32>>,
    /// Present when decode takes external rows.
    host: Option<HostRows>,
}

/// Host side of the rows. One copy carries a step's whole span of rows, so the rows between two
/// active ones are sent again and must be known here.
struct HostRows {
    staging: Staging<f32>,
    /// What each uploaded row holds on the device.
    mirror: Vec<f32>,
    /// Rows a caller has supplied.
    supplied: Vec<bool>,
}

impl ExternalRows {
    /// # Errors
    /// Rejects zero rows or an overflowing extent and reports allocation failures.
    pub(super) fn allocate(
        device: &CudaDevice,
        external_hidden: bool,
        lanes: usize,
        hidden: usize,
    ) -> Result<Self> {
        let elements = lanes
            .checked_mul(hidden)
            .ok_or_else(|| Error::invalid("external hidden rows overflow"))?;
        let runtime = device.runtime();
        let memory = runtime.zeros(elements)?;
        let host = external_hidden
            .then(|| {
                Ok::<_, Error>(HostRows {
                    staging: runtime.staging(elements, UPLOAD_RING)?,
                    mirror: vec![0.0; elements],
                    supplied: vec![false; lanes],
                })
            })
            .transpose()?;
        Ok(Self {
            lanes: memory.rows(lanes)?,
            memory,
            host,
        })
    }

    fn width(&self) -> usize {
        self.memory.len() / self.lanes.len()
    }

    /// Whether `lane` holds a row its head may read.
    pub(super) fn supplied(&self, lane: usize) -> bool {
        self.host
            .as_ref()
            .and_then(|host| host.supplied.get(lane))
            .is_some_and(|&supplied| supplied)
    }

    /// Enqueue `rows`, each a lane and its values, as one copy. A failure supplies none of them.
    ///
    /// Ordering comes from the shared stream; the ring waits only if it laps the device.
    /// # Errors
    /// Rejects unknown lanes, rows of another width and pools without external rows.
    pub(super) fn upload<'a>(
        &mut self,
        device: &CudaDevice,
        rows: impl Iterator<Item = (usize, &'a [f32])> + Clone,
    ) -> Result<()> {
        let width = self.width();
        let lanes = self.lanes.len();
        let host = self
            .host
            .as_mut()
            .ok_or_else(|| Error::invalid("external hidden staging"))?;
        let mut span: Option<Range<usize>> = None;
        for (lane, values) in rows.clone() {
            if lane >= lanes || values.len() != width {
                return Err(Error::invalid("external hidden slot or shape"));
            }
            span = Some(span.map_or(lane..lane + 1, |span| {
                span.start.min(lane)..span.end.max(lane + 1)
            }));
        }
        let Some(span) = span else {
            return Ok(());
        };
        let elements = span.start * width..span.end * width;
        let target = buffer(&self.memory)
            .map_err(device_error)?
            .slice(elements.clone())?;
        for (lane, values) in rows.clone() {
            host.mirror[lane * width..(lane + 1) * width].copy_from_slice(values);
            host.supplied[lane] = false;
        }
        let values = &host.mirror[elements];
        device.enqueue(|transfers| transfers.upload(&mut host.staging, target, values))?;
        for (lane, _) in rows {
            host.supplied[lane] = true;
        }
        Ok(())
    }

    /// Move the rows of slot `from` to slot `to`, `stride` lanes each.
    /// # Errors
    /// Rejects slots outside the pool and reports copy failures.
    pub(super) fn relocate(
        &mut self,
        device: &CudaDevice,
        (from, to, stride): (usize, usize, usize),
    ) -> Result<()> {
        let width = self.width();
        let Some(host) = self.host.as_mut() else {
            return Ok(());
        };
        let slots = self.lanes.len() / stride.max(1);
        if from == to || from.max(to) >= slots {
            return Err(Error::invariant("slot relocation external rows"));
        }
        for offset in 0..stride {
            let (source, target) = (from * stride + offset, to * stride + offset);
            if host.supplied[source] {
                let rows = (
                    buffer(&self.lanes[source]).map_err(device_error)?,
                    buffer(&self.lanes[target]).map_err(device_error)?,
                );
                device.enqueue(|transfers| transfers.copy(rows.1, rows.0))?;
                host.mirror
                    .copy_within(source * width..(source + 1) * width, target * width);
            }
            host.supplied[target] = host.supplied[source];
            host.supplied[source] = false;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
