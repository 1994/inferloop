//! Ordering inside a concurrent compute pass.
//!
//! Launches in one concurrent pass may overlap, so a launch waits only for earlier launches whose
//! accesses conflict with its own: it reads something written since the last barrier, or writes
//! something read or written since then. Independent nodes (the projections of one input, the
//! two convolutions before attention) then run side by side instead of one after another.
use infer_core::TensorId;
use metal::Buffer;

/// Storage a launch reads or writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Access {
    /// A scratch, weight or table buffer, by device address.
    Buffer(u64),
    /// A sequence state tensor, which kernels reach through per-sequence tables or pools.
    State(TensorId),
}

impl Access {
    pub(super) fn buffer(buffer: &Buffer) -> Self {
        Self::Buffer(buffer.gpu_address())
    }
}

/// Accesses since the open pass's last barrier.
#[derive(Debug, Default)]
pub(super) struct Hazards {
    read: Vec<Access>,
    written: Vec<Access>,
}

impl Hazards {
    /// Records a launch's accesses; returns whether it must wait behind a barrier first, in
    /// which case the earlier accesses are already ordered and forgotten.
    pub(super) fn admit(&mut self, reads: &[Access], writes: &[Access]) -> bool {
        let conflict = reads.iter().any(|access| self.written.contains(access))
            || writes
                .iter()
                .any(|access| self.written.contains(access) || self.read.contains(access));
        if conflict {
            self.reset();
        }
        self.read.extend_from_slice(reads);
        self.written.extend_from_slice(writes);
        conflict
    }

    /// Forgets every access, as when a pass ends or a barrier orders them.
    pub(super) fn reset(&mut self) {
        self.read.clear();
        self.written.clear();
    }
}

#[cfg(test)]
mod tests;
