//! Pure timing value types shared across CUDA profiling and resident execution.
use infer_ir::{OpClass, TimedSegment};
use serde::Serialize;
use std::time::Duration;

/// Milliseconds per second for `cuEventElapsedTime` conversion.
const MILLIS_PER_SECOND: f32 = 1000.0;

/// Convert a host [`Duration`] to saturated whole microseconds.
#[must_use]
pub fn duration_us(elapsed: Duration) -> u64 {
    u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX)
}

/// Convert a `cuEventElapsedTime` millisecond reading to non-negative whole microseconds.
#[must_use]
pub fn millis_to_micros(milliseconds: f32) -> u64 {
    if !milliseconds.is_finite() || milliseconds <= 0.0 {
        return 0;
    }
    Duration::try_from_secs_f32(milliseconds / MILLIS_PER_SECOND).map_or(0, duration_us)
}

/// Aggregated device nanoseconds per IR [`OpClass`] for one sampled step or prefill chunk.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct OpClassTotals {
    pub embedding: u64,
    pub projection: u64,
    pub attention: u64,
    pub recurrence: u64,
    pub convolution: u64,
    pub norm: u64,
    pub rope: u64,
    pub elementwise: u64,
    pub layout: u64,
    pub routing: u64,
    pub runtime: u64,
}

impl OpClassTotals {
    /// Add `duration_ns` into the bucket for `class`.
    pub const fn add(&mut self, class: OpClass, duration_ns: u64) {
        match class {
            OpClass::Embedding => self.embedding = self.embedding.saturating_add(duration_ns),
            OpClass::Projection => self.projection = self.projection.saturating_add(duration_ns),
            OpClass::Attention => self.attention = self.attention.saturating_add(duration_ns),
            OpClass::Recurrence => self.recurrence = self.recurrence.saturating_add(duration_ns),
            OpClass::Convolution => self.convolution = self.convolution.saturating_add(duration_ns),
            OpClass::Norm => self.norm = self.norm.saturating_add(duration_ns),
            OpClass::Rope => self.rope = self.rope.saturating_add(duration_ns),
            OpClass::Elementwise => self.elementwise = self.elementwise.saturating_add(duration_ns),
            OpClass::Layout => self.layout = self.layout.saturating_add(duration_ns),
            OpClass::Routing => self.routing = self.routing.saturating_add(duration_ns),
            OpClass::Runtime => self.runtime = self.runtime.saturating_add(duration_ns),
        }
    }

    /// Aggregate `segments` by [`OpClass`]; returns `None` when `segments` is empty.
    #[must_use]
    pub fn from_segments(segments: &[TimedSegment]) -> Option<Self> {
        if segments.is_empty() {
            return None;
        }
        let mut totals = Self::default();
        for segment in segments {
            totals.add(segment.op, segment.duration_ns);
        }
        Some(totals)
    }

    /// Sum of device nanoseconds across all operator classes.
    #[cfg(test)]
    #[must_use]
    pub const fn total_ns(&self) -> u64 {
        self.embedding
            .saturating_add(self.projection)
            .saturating_add(self.attention)
            .saturating_add(self.recurrence)
            .saturating_add(self.convolution)
            .saturating_add(self.norm)
            .saturating_add(self.rope)
            .saturating_add(self.elementwise)
            .saturating_add(self.layout)
            .saturating_add(self.routing)
            .saturating_add(self.runtime)
    }
}

/// Breakdown of one `prefill_boundary_async` / `BatchGraph` chunk replay (microseconds).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefillReplayTiming {
    pub reset_us: u64,
    pub host_prep_us: u64,
    pub graph_submit_us: u64,
    pub chunk_device_us: u64,
    pub cuda_wait_us: u64,
    pub readback_d2h_us: u64,
    pub profile_report_us: u64,
    pub op_class_ns: Option<OpClassTotals>,
}
