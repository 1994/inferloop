//! External hidden rows a pool's draft heads read, one per lane.
use crate::buffers::buffer;
use crate::constants::MAX_VERIFICATION_WIDTH;
use crate::device::{CudaDevice, Readbacks, device_error};
use crate::kernel_source::runtime::{Allocation, Staging};
use crate::resident::extent::{bytes_of, elements};
use infer_core::{Error, Result};
use std::future::Future;
use std::ops::Range;

/// Pinned ring depth, so that uploads never wait: between two stream barriers lie at most a full
/// verify width of catch-up steps, then the idle and the proposing lanes of the first draft step.
const UPLOAD_RING: usize = MAX_VERIFICATION_WIDTH + 2;

/// Contiguous rows, viewed whole by batched kernels and one by one by per-lane kernels.
pub(in crate::resident) struct ExternalRows {
    pub(super) memory: Allocation<f32>,
    pub(super) lanes: Vec<Allocation<f32>>,
    /// Device-resident per-slot `last_hidden` register bank, allocated only for external-hidden
    /// draft pools so steady-state decode avoids hidden `DtoH`/`HtoD` round-trips.
    slot_hidden: Option<Allocation<f32>>,
    slot_hidden_lanes: Vec<Allocation<f32>>,
    /// Whether `slot_hidden_lanes[slot]` currently holds the authoritative latest hidden row.
    slot_ready: Vec<bool>,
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

/// Validate `(dst_slot, src_row)` pairs against bounds and merge adjacent runs `(dst, src, len)`.
fn validate_and_coalesce(
    pairs: &[(usize, usize)],
    dst_lanes: usize,
    src_len: usize,
    row_width: usize,
) -> Result<Vec<(usize, usize, usize)>> {
    let mut sorted = Vec::with_capacity(pairs.len());
    for &(dst, src) in pairs {
        if dst >= dst_lanes {
            return Err(Error::invalid("external hidden slot out of bounds"));
        }
        let end = src
            .checked_mul(row_width)
            .and_then(|start| start.checked_add(row_width))
            .ok_or_else(|| Error::invalid("external hidden device source overflow"))?;
        if end > src_len {
            return Err(Error::invalid(
                "external hidden device source out of bounds",
            ));
        }
        sorted.push((dst, src));
    }
    sorted.sort_unstable();
    let mut runs: Vec<(usize, usize, usize)> = Vec::with_capacity(sorted.len());
    for (dst, src) in sorted {
        if let Some(last) = runs.last_mut()
            && dst == last.0 + last.2
            && src == last.1 + last.2
        {
            last.2 += 1;
        } else if runs
            .last()
            .is_none_or(|last| dst != last.0 || src != last.1)
        {
            runs.push((dst, src, 1));
        }
    }
    Ok(runs)
}

impl ExternalRows {
    /// Elements of the device rows, and of the register bank kept beside them when decode takes
    /// external rows.
    fn extents(external_hidden: bool, lanes: usize, hidden: usize) -> Result<[usize; 2]> {
        let rows = elements(&[lanes, hidden])?;
        Ok([rows, if external_hidden { rows } else { 0 }])
    }

    /// Device bytes of [`Self::allocate`].
    /// # Errors
    /// Rejects a size past the byte range.
    pub(super) fn required_bytes(
        external_hidden: bool,
        lanes: usize,
        hidden: usize,
    ) -> Result<u64> {
        bytes_of::<f32>(Self::extents(external_hidden, lanes, hidden)?)
    }

    /// # Errors
    /// Rejects zero rows or an overflowing extent and reports allocation failures.
    pub(super) fn allocate(
        device: &CudaDevice,
        external_hidden: bool,
        lanes: usize,
        hidden: usize,
    ) -> Result<Self> {
        let [rows, registers] = Self::extents(external_hidden, lanes, hidden)?;
        let runtime = device.runtime();
        let memory = runtime.zeros(rows)?;
        let (slot_hidden, slot_hidden_lanes, slot_ready) = if external_hidden {
            let bank = runtime.zeros(registers)?;
            let views = bank.rows(lanes)?;
            (Some(bank), views, vec![false; lanes])
        } else {
            (None, Vec::new(), Vec::new())
        };
        let host = external_hidden
            .then(|| {
                Ok::<_, Error>(HostRows {
                    staging: runtime.staging(rows, UPLOAD_RING)?,
                    mirror: vec![0.0; rows],
                    supplied: vec![false; lanes],
                })
            })
            .transpose()?;
        Ok(Self {
            lanes: memory.rows(lanes)?,
            memory,
            slot_hidden,
            slot_hidden_lanes,
            slot_ready,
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

    /// Whether `slot_hidden[slot]` holds the authoritative latest hidden row on device.
    pub(super) fn has_device_hidden(&self, slot: usize) -> bool {
        self.slot_ready.get(slot).copied().unwrap_or(false)
    }

    /// Mark `slot`'s device hidden register stale so the next step seeds from the host.
    pub(super) fn clear_device_hidden(&mut self, slot: usize) {
        if let Some(ready) = self.slot_ready.get_mut(slot) {
            *ready = false;
        }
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

    /// Copy rows from a device allocation (`src[src_row * src_stride..]`) directly into
    /// `self.lanes[slot]` in one batched enqueue with contiguous runs coalesced.
    /// # Errors
    /// Rejects mismatched row widths, out-of-range slots/rows, or pools without external rows.
    pub(super) fn copy_from_device(
        &mut self,
        device: &CudaDevice,
        src: &Allocation<f32>,
        src_stride: usize,
        pairs: &[(usize, usize)],
    ) -> Result<()> {
        if pairs.is_empty() {
            return Ok(());
        }
        let width = self.width();
        if src_stride != width {
            return Err(Error::invalid("external hidden device copy stride"));
        }
        let host = self
            .host
            .as_mut()
            .ok_or_else(|| Error::invalid("external hidden staging"))?;
        let runs = validate_and_coalesce(pairs, self.lanes.len(), src.len(), width)?;
        let src_buf = buffer(src).map_err(device_error)?;
        let dst_buf = buffer(&self.memory).map_err(device_error)?;
        device.enqueue(|transfers| {
            for &(dst_start, src_start, len) in &runs {
                let elems = len * width;
                let src_slice = src_buf.slice(src_start * width..src_start * width + elems)?;
                let dst_slice = dst_buf.slice(dst_start * width..dst_start * width + elems)?;
                transfers.copy(dst_slice, src_slice)?;
            }
            Ok(())
        })?;
        for &(slot, _) in pairs {
            host.supplied[slot] = true;
        }
        Ok(())
    }

    /// Latch bonus target hidden rows from `src[src_row * src_stride..]` into the per-slot
    /// device register bank `slot_hidden_lanes[slot]` in one batched enqueue.
    /// # Errors
    /// Rejects mismatched widths, out-of-bounds indices, or pools without device hidden registers.
    pub(super) fn latch_slot_hidden(
        &mut self,
        device: &CudaDevice,
        src: &Allocation<f32>,
        src_stride: usize,
        pairs: &[(usize, usize)],
    ) -> Result<()> {
        if pairs.is_empty() {
            return Ok(());
        }
        let width = self.width();
        let Some(bank) = self.slot_hidden.as_ref() else {
            return Err(Error::invalid("slot hidden register unavailable"));
        };
        if src_stride != width {
            return Err(Error::invalid("slot hidden register stride"));
        }
        let runs = validate_and_coalesce(pairs, self.slot_hidden_lanes.len(), src.len(), width)?;
        let src_buf = buffer(src).map_err(device_error)?;
        let dst_buf = buffer(bank).map_err(device_error)?;
        device.enqueue(|transfers| {
            for &(dst_start, src_start, len) in &runs {
                let elems = len * width;
                let src_slice = src_buf.slice(src_start * width..src_start * width + elems)?;
                let dst_slice = dst_buf.slice(dst_start * width..dst_start * width + elems)?;
                transfers.copy(dst_slice, src_slice)?;
            }
            Ok(())
        })?;
        for &(slot, _) in pairs {
            self.slot_ready[slot] = true;
        }
        Ok(())
    }

    /// Stage each ready slot's `slot_hidden_lanes[slot]` into `self.lanes[slot]` via coalesced
    /// `DtoD` copies inside one enqueue.
    /// # Errors
    /// Rejects slots whose device hidden register is missing or stale.
    pub(super) fn stage_from_slot_hidden(
        &mut self,
        device: &CudaDevice,
        slots: &[usize],
    ) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let width = self.width();
        let Some(bank) = self.slot_hidden.as_ref() else {
            return Err(Error::invalid("slot hidden register unavailable"));
        };
        let host = self
            .host
            .as_mut()
            .ok_or_else(|| Error::invalid("external hidden staging"))?;
        let mut pairs = Vec::with_capacity(slots.len());
        for &slot in slots {
            if !self.slot_ready.get(slot).copied().unwrap_or(false) {
                return Err(Error::invalid("slot hidden register is not ready"));
            }
            pairs.push((slot, slot));
        }
        let runs = validate_and_coalesce(&pairs, self.lanes.len(), bank.len(), width)?;
        let src_buf = buffer(bank).map_err(device_error)?;
        let dst_buf = buffer(&self.memory).map_err(device_error)?;
        device.enqueue(|transfers| {
            for &(start, _, len) in &runs {
                let range = start * width..(start + len) * width;
                transfers.copy(dst_buf.slice(range.clone())?, src_buf.slice(range)?)?;
            }
            Ok(())
        })?;
        for &slot in slots {
            host.supplied[slot] = true;
        }
        Ok(())
    }

    /// Asynchronously read `slot`'s device hidden register back to the host for cold consumers
    /// (prefix snapshots, checkpoints, serial fallback).
    ///
    /// Clones the owning allocation before the returned future awaits so callers never hold
    /// `&ExternalRows` or `&SlotPool` across `.await` (`Send` futures).
    /// # Errors
    /// Rejects missing/unready slots or CUDA readback failures.
    pub(super) fn read_slot_hidden_async(
        &self,
        device: &CudaDevice,
        slot: usize,
    ) -> impl Future<Output = Result<Vec<f32>>> + Send + use<> {
        let ready = self.has_device_hidden(slot);
        let source = ready
            .then(|| self.slot_hidden_lanes.get(slot).cloned())
            .flatten();
        let device = device.clone();
        async move {
            let source =
                source.ok_or_else(|| Error::invalid("slot hidden register is not ready"))?;
            let mut readbacks = Readbacks::default();
            readbacks.read_async(&device, source).await
        }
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
            if self.slot_hidden.is_some() {
                if self.slot_ready[source] {
                    let regs = (
                        buffer(&self.slot_hidden_lanes[source]).map_err(device_error)?,
                        buffer(&self.slot_hidden_lanes[target]).map_err(device_error)?,
                    );
                    device.enqueue(|transfers| transfers.copy(regs.1, regs.0))?;
                }
                self.slot_ready[target] = self.slot_ready[source];
                self.slot_ready[source] = false;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
