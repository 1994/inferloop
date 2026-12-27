//! Layer-probe collection over device-captured hidden rows.
use super::io::IdleBufferIo;
use infer_core::{Error, ErrorCode, OpId, Result, StepId};
use infer_ir::LayerProbe;
use std::collections::{BTreeMap, VecDeque};

/// Bounded FIFO of captured layer-probe rows, with a reusable read buffer.
pub struct ProbeRing {
    layers: BTreeMap<OpId, usize>,
    samples: VecDeque<LayerProbe>,
    dropped: u64,
    budget_bytes: u64,
    hidden_size: usize,
    mixer_count: usize,
    scratch: Vec<f32>,
}

impl ProbeRing {
    #[must_use]
    pub const fn new(
        layers: BTreeMap<OpId, usize>,
        budget_bytes: u64,
        hidden_size: usize,
        mixer_count: usize,
    ) -> Self {
        Self {
            layers,
            samples: VecDeque::new(),
            dropped: 0,
            budget_bytes,
            hidden_size,
            mixer_count,
            scratch: Vec::new(),
        }
    }

    #[must_use]
    pub const fn layers(&self) -> &BTreeMap<OpId, usize> {
        &self.layers
    }

    #[must_use]
    pub const fn samples(&self) -> &VecDeque<LayerProbe> {
        &self.samples
    }

    #[must_use]
    pub const fn dropped(&self) -> u64 {
        self.dropped
    }

    pub fn drain(&mut self) -> Vec<LayerProbe> {
        self.samples.drain(..).collect()
    }

    pub fn reset_budget(&mut self, budget_bytes: u64) {
        self.budget_bytes = budget_bytes;
        self.samples.clear();
        self.dropped = 0;
    }

    /// Read one task's probe rows and append them in position/layer order.
    /// # Errors
    /// Propagates an idle read failure.
    pub fn capture<D: IdleBufferIo>(
        &mut self,
        device: &D,
        step: StepId,
        task: &super::ReadoutTask,
        sequence: &super::SequenceState<D::Buffer>,
        start: usize,
    ) -> Result<()> {
        let Some(buffer) = &sequence.probes else {
            return Ok(());
        };
        let len = sequence
            .record
            .tokens
            .len()
            .checked_mul(self.mixer_count)
            .and_then(|n| n.checked_mul(self.hidden_size))
            .ok_or_else(|| Error::invalid("probe shape overflow"))?;
        self.scratch.resize(len, 0.0);
        device.read_f32_idle(buffer, 0, &mut self.scratch)?;
        if self.scratch.iter().any(|value| !value.is_finite()) {
            return Err(Error::new(ErrorCode::Backend, "non-finite probe tensor"));
        }
        let sample_bytes =
            self.hidden_size as u64 * size_of::<f32>() as u64 + size_of::<LayerProbe>() as u64;
        let capacity = self.budget_bytes / sample_bytes;
        if capacity == 0 {
            return Ok(());
        }
        for position in start..sequence.record.tokens.len() {
            for (op, layer) in &self.layers {
                let offset = (position * self.mixer_count + layer) * self.hidden_size;
                if self.samples.len() as u64 == capacity {
                    self.samples.pop_front();
                    self.dropped += 1;
                }
                self.samples.push_back(LayerProbe {
                    request: task.request,
                    step,
                    state: task.state,
                    op: *op,
                    layer: *layer,
                    position,
                    hidden: self.scratch[offset..offset + self.hidden_size].to_vec(),
                });
            }
        }
        Ok(())
    }
}
