//! Batched external-hidden execution and attention state transfer.
#[cfg(test)]
use super::BatchOutput;
use super::{SlotCopy, SlotLane, SlotPool};
use crate::device::CudaDevice;
#[cfg(test)]
use crate::device::asynchronous::block_on;
use crate::kernel_source::runtime::Allocation;
use crate::resident::batch::{BatchReadout, HiddenReadout, LaneReadout};
use infer_core::{Error, Result};
use std::future::Future;

impl SlotPool {
    /// Discard an unaccepted attention-only draft suffix without copying KV data.
    pub(crate) fn rewind_external(&mut self, slot: usize, position: usize) -> Result<()> {
        if self
            .plan
            .iter()
            .any(|(_, copy)| matches!(copy, SlotCopy::Whole))
            || self
                .cursors()
                .get(slot)
                .is_none_or(|&cursor| position > cursor)
        {
            return Err(Error::invalid("draft rewind range or recurrent state"));
        }
        let graph = self
            .decode
            .as_mut()
            .filter(|graph| graph.external_hidden)
            .ok_or_else(|| Error::invalid("draft rewind requires external decode"))?;
        graph.set_cursor(slot, position)
    }

    /// Supply one external hidden row per active lane in one copy.
    fn upload_lanes(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        hidden: &[&[f32]],
    ) -> Result<()> {
        let external = self
            .decode
            .as_ref()
            .ok_or_else(|| Error::invalid("external hidden requires a decode pool"))?
            .external_hidden;
        if !external || lanes.len() != hidden.len() {
            return Err(Error::invalid("external hidden lane count or graph"));
        }
        let rows = lanes.iter().zip(hidden);
        self.external_rows
            .upload(device, rows.map(|(&(slot, ..), &values)| (slot, values)))
    }

    /// Whether `slot` holds an authoritative device-resident `last_hidden` register.
    pub(crate) fn has_device_hidden(&self, slot: usize) -> bool {
        self.external_rows.has_device_hidden(slot)
    }

    /// Mark `slot`'s device hidden register stale so the next step uploads from the host.
    pub(crate) fn clear_device_hidden(&mut self, slot: usize) {
        self.external_rows.clear_device_hidden(slot);
    }

    /// Upload host-seeded external hidden rows for `lanes` in one contiguous copy.
    pub(crate) fn upload_external_lanes(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        hidden: &[&[f32]],
    ) -> Result<()> {
        self.upload_lanes(device, lanes, hidden)
    }

    /// Copy external hidden rows from a device allocation (`src[src_row * src_stride..]`)
    /// directly into `external_rows[slot]` on the CUDA stream without a host round-trip.
    pub(crate) fn copy_external_from_device(
        &mut self,
        device: &CudaDevice,
        src: &Allocation<f32>,
        src_stride: usize,
        pairs: &[(usize, usize)],
    ) -> Result<()> {
        self.external_rows
            .copy_from_device(device, src, src_stride, pairs)
    }

    /// Latch bonus target hidden rows from a device allocation into per-slot draft registers.
    pub(crate) fn latch_slot_hidden_from_device(
        &mut self,
        device: &CudaDevice,
        src: &Allocation<f32>,
        src_stride: usize,
        pairs: &[(usize, usize)],
    ) -> Result<()> {
        self.external_rows
            .latch_slot_hidden(device, src, src_stride, pairs)
    }

    /// Stage each ready slot's device hidden register into its external input row via `DtoD` copy.
    pub(crate) fn stage_external_from_slot_hidden(
        &mut self,
        device: &CudaDevice,
        slots: &[usize],
    ) -> Result<()> {
        self.external_rows.stage_from_slot_hidden(device, slots)
    }

    /// Copy the last-run decode graph's `hidden[slot]` straight into `external_rows[slot]` via
    /// `DtoD` copy between chained draft steps.
    pub(crate) fn copy_decode_hidden_to_external(
        &mut self,
        device: &CudaDevice,
        slots: &[usize],
    ) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let graph = self
            .active_decode
            .and_then(|index| self.narrow_decode.get(index))
            .or(self.decode.as_ref())
            .ok_or_else(|| Error::invariant("active decode graph"))?;
        let (src, stride) = graph.hidden_allocation();
        let pairs: Vec<(usize, usize)> = slots.iter().map(|&slot| (slot, slot)).collect();
        self.external_rows
            .copy_from_device(device, src, stride, &pairs)
    }

    /// Asynchronously read `slot`'s device hidden register back to the host for cold consumers.
    pub(crate) fn read_slot_hidden_async(
        &self,
        device: &CudaDevice,
        slot: usize,
    ) -> impl Future<Output = Result<Vec<f32>>> + Send + use<> {
        self.external_rows.read_slot_hidden_async(device, slot)
    }

    /// Supply one external hidden row per active lane, retaining upload owners for every
    /// graph update (including inactive slots on later replays).
    #[cfg(test)]
    #[cfg(feature = "cuda-tile")]
    pub(crate) fn run_external(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        hidden: &[&[f32]],
    ) -> Result<BatchOutput> {
        block_on(self.run_external_async(device, lanes, hidden))
    }

    #[cfg(all(test, feature = "cuda-tile"))]
    pub(crate) async fn run_external_async(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        hidden: &[&[f32]],
    ) -> Result<BatchOutput> {
        self.run_external_readout_async(device, lanes, hidden, true)
            .await
    }

    #[cfg(test)]
    pub(crate) fn run_external_readout(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        hidden: &[&[f32]],
        read_logits: bool,
    ) -> Result<BatchOutput> {
        block_on(self.run_external_readout_async(device, lanes, hidden, read_logits))
    }

    #[cfg(test)]
    pub(crate) async fn run_external_readout_async(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        hidden: &[&[f32]],
        read_logits: bool,
    ) -> Result<BatchOutput> {
        self.upload_lanes(device, lanes, hidden)?;
        self.decode
            .as_mut()
            .ok_or_else(|| Error::invariant("external decode graph"))?
            .run_lanes_async(device, lanes, self.capacity, self.vocabulary, read_logits)
            .await
    }

    /// Execute external-hidden decode using rows already staged in `external_rows` (via upload
    /// or `DtoD` copy), selecting device token/sample readout and hidden retention mode.
    pub(crate) async fn run_external_staged_selected_async(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        readout: LaneReadout<'_>,
        hidden_readout: HiddenReadout,
    ) -> Result<BatchReadout> {
        self.run_lanes_readout_async(device, lanes, readout, hidden_readout)
            .await
    }

    /// Execute the state-only graph using rows already staged in `external_rows` without a
    /// readback or stream sync.
    pub(crate) fn run_external_staged_detached(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
    ) -> Result<()> {
        let (capacity, vocabulary) = (self.capacity, self.vocabulary);
        self.decode
            .as_mut()
            .ok_or_else(|| Error::invariant("external decode graph"))?
            .replay_detached(device, lanes, capacity, vocabulary)
    }

    /// Copy a draft slot back to its private program before acceptance/rejection replay.
    /// Recurrent state requires checkpoints and is deliberately rejected here.
    pub(crate) fn export_attention(
        &self,
        slot: usize,
        target: &mut super::super::DeviceProgram,
        device: &CudaDevice,
    ) -> Result<()> {
        let rows = *self
            .cursors()
            .get(slot)
            .ok_or_else(|| Error::invalid("export slot"))?;
        let capacity = target.external_attention_capacity(rows)?;
        device.runtime().enqueue(|transfers| {
            for (id, copy) in &self.plan {
                match copy {
                    SlotCopy::Kv => Self::copy_kv_states(
                        target.states_mut(),
                        &self.states[slot],
                        *id,
                        rows,
                        capacity,
                        transfers,
                    )?,
                    SlotCopy::KvNarrow => Self::copy_kv_narrow(
                        target.fp8_states_mut(),
                        &self.fp8[slot],
                        *id,
                        rows,
                        capacity,
                        transfers,
                    )?,
                    SlotCopy::SparseIndex { .. } | SlotCopy::Whole => {
                        return Err(Error::unsupported(
                            "recurrent or sparse slot export requires full slot export",
                        ));
                    }
                }
            }
            Ok(())
        })?;
        target.adopt_attention_prefix(rows)
    }
}
