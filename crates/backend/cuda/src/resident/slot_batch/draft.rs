//! Batched external-hidden execution and attention state transfer.
use super::{BatchOutput, SlotCopy, SlotLane, SlotPool};
#[cfg(test)]
use crate::device::asynchronous::block_on;
use crate::device::{CudaDevice, device_error};
use crate::resident::batch::{BatchReadout, LaneReadout};
use crate::resident::buffers::buffer;
use infer_core::{Error, Result};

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

    /// Stage one lane's external hidden row through its pinned ring and enqueue the H2D copy;
    /// ordering comes from the shared stream, and the ring waits only if it laps the device.
    fn upload_external(&mut self, device: &CudaDevice, slot: usize, values: &[f32]) -> Result<()> {
        let staging = self
            .pinned_external
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| Error::invalid("external hidden staging"))?;
        let row = self
            .lane_external
            .get(slot)
            .ok_or_else(|| Error::invalid("external hidden slot"))?;
        if values.len() != row.len() {
            return Err(Error::invalid("external hidden shape"));
        }
        let row = buffer(row).map_err(device_error)?;
        device.enqueue(|transfers| transfers.upload(staging, row, values))?;
        self.external_uploaded[slot] = true;
        Ok(())
    }

    /// Supply one external hidden row per active lane through the pinned rings.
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
        for (&(slot, ..), values) in lanes.iter().zip(hidden) {
            self.upload_external(device, slot, values)?;
        }
        Ok(())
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

    pub(crate) async fn run_external_selected_async(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        hidden: &[&[f32]],
        readout: LaneReadout<'_>,
    ) -> Result<BatchReadout> {
        if matches!(readout, LaneReadout::Host) {
            return self
                .run_external_async(device, lanes, hidden)
                .await
                .map(BatchReadout::host);
        }
        self.upload_lanes(device, lanes, hidden)?;
        self.decode
            .as_mut()
            .ok_or_else(|| Error::invariant("external decode graph"))?
            .run_lanes_readout_async(
                device,
                lanes,
                (self.capacity, self.vocabulary),
                true,
                readout,
            )
            .await
    }

    /// Draft catch-up replay: the state-only graph's outputs are never read, so the
    /// launch detaches — no readback, no sync. Completion rides the next pool readback
    /// or the drop barrier; stream order keeps it ahead of any later replay.
    pub(crate) fn run_external_detached(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        hidden: &[&[f32]],
    ) -> Result<()> {
        self.upload_lanes(device, lanes, hidden)?;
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
