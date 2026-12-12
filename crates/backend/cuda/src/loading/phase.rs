//! Load-phase logging and error attribution.
//!
//! A checkpoint load can take minutes, so every phase reports when it starts and how long it
//! took, and names itself in any error it returns. That is what makes a bare driver failure
//! actionable: `out of memory` alone does not say whether the weights, the KV scales or the
//! vision tower ran out. Phase progress below the phase name (individual weights) is emitted at
//! `debug`, so a caller chooses how much detail it wants.
use infer_core::Error;
use std::time::{Duration, Instant};

/// Minimum wall-clock interval between periodic `info` progress logs inside a large upload phase.
const PROGRESS_REPORT_INTERVAL: Duration = Duration::from_secs(5);
/// Bytes per mebibyte, for human-readable progress and throughput fields.
const BYTES_PER_MIB: u64 = 1024 * 1024;
/// Multiplier converting a ratio into whole percentage points.
const PERCENT_SCALE: u64 = 100;
/// Milliseconds per second, for integer MiB/s throughput calculation.
const MILLIS_PER_SECOND: u64 = 1000;

/// One named load phase in flight.
pub(super) struct Phase {
    name: &'static str,
    description: String,
    started: Instant,
}

impl Phase {
    /// Start a phase and report it. `name` is the machine-readable phase for filtering; the
    /// description is what an operator reads.
    pub(super) fn start(name: &'static str, description: impl Into<String>) -> Self {
        let description = description.into();
        tracing::info!(target: "infer::load", phase = name, "{description}");
        Self {
            name,
            description,
            started: Instant::now(),
        }
    }

    /// Report the phase finished, with its duration.
    pub(super) fn finish(self) {
        tracing::info!(
            target: "infer::load",
            phase = self.name,
            elapsed_ms = elapsed_ms(self.started),
            "{} finished",
            self.description
        );
    }

    /// Name this phase in a failure, so the error says which step ran out of room or failed.
    pub(super) fn fail(&self, error: &Error) -> Error {
        Error::new(
            error.code,
            format!(
                "{} failed after {:.1}s: {}",
                self.description,
                self.started.elapsed().as_secs_f64(),
                error.message
            ),
        )
    }
}

/// Time-throttled progress tracker for multi-GiB weight and table upload phases.
pub(super) struct LoadProgress {
    name: &'static str,
    description: String,
    total_items: usize,
    done_items: usize,
    total_bytes: u64,
    uploaded_bytes: u64,
    started: Instant,
    last_report: Instant,
}

impl LoadProgress {
    /// Start a tracked upload phase and emit the initial `info` event.
    pub(super) fn start(
        name: &'static str,
        description: impl Into<String>,
        total_items: usize,
        total_bytes: u64,
    ) -> Self {
        let description = description.into();
        let now = Instant::now();
        tracing::info!(
            target: "infer::load",
            phase = name,
            total = total_items,
            total_mib = bytes_to_mib(total_bytes),
            "{description}"
        );
        Self {
            name,
            description,
            total_items,
            done_items: 0,
            total_bytes,
            uploaded_bytes: 0,
            started: now,
            last_report: now,
        }
    }

    /// Record `bytes` uploaded inside the current item and emit an `info` update if due.
    pub(super) fn advance_bytes(&mut self, bytes: u64) {
        self.uploaded_bytes = self.uploaded_bytes.saturating_add(bytes);
        self.maybe_report();
    }

    /// Mark one item finished and emit an `info` update if due.
    pub(super) fn mark_item_done(&mut self) {
        self.done_items = self.done_items.saturating_add(1);
        self.maybe_report();
    }

    /// Record both item count and uploaded bytes together.
    pub(super) fn advance_item(&mut self, items: usize, bytes: u64) {
        self.done_items = self.done_items.saturating_add(items);
        self.uploaded_bytes = self.uploaded_bytes.saturating_add(bytes);
        self.maybe_report();
    }

    /// Emit the completion event with total elapsed time and average throughput.
    pub(super) fn finish(self) {
        let elapsed = self.started.elapsed();
        tracing::info!(
            target: "infer::load",
            phase = self.name,
            done = self.done_items,
            total = self.total_items,
            uploaded_mib = bytes_to_mib(self.uploaded_bytes),
            total_mib = bytes_to_mib(self.total_bytes),
            rate_mib_s = transfer_rate_mib_s(self.uploaded_bytes, elapsed),
            elapsed_ms = elapsed_ms(self.started),
            "{} finished",
            self.description
        );
    }

    /// Name this phase and elapsed time in a failure.
    pub(super) fn fail(&self, error: &Error) -> Error {
        Error::new(
            error.code,
            format!(
                "{} failed after {:.1}s: {}",
                self.description,
                self.started.elapsed().as_secs_f64(),
                error.message
            ),
        )
    }

    fn maybe_report(&mut self) {
        if self.last_report.elapsed() < PROGRESS_REPORT_INTERVAL {
            return;
        }
        let elapsed = self.started.elapsed();
        tracing::info!(
            target: "infer::load",
            phase = self.name,
            done = self.done_items,
            total = self.total_items,
            uploaded_mib = bytes_to_mib(self.uploaded_bytes),
            total_mib = bytes_to_mib(self.total_bytes),
            percent = progress_percent(self.uploaded_bytes, self.total_bytes),
            rate_mib_s = transfer_rate_mib_s(self.uploaded_bytes, elapsed),
            elapsed_ms = elapsed_ms(self.started),
            "{} in progress",
            self.description
        );
        self.last_report = Instant::now();
    }
}

/// Whole mebibytes rounded down for progress fields.
pub(super) const fn bytes_to_mib(bytes: u64) -> u64 {
    bytes / BYTES_PER_MIB
}

/// Clamped completion percentage in `0..=100`.
pub(super) fn progress_percent(done: u64, total: u64) -> u64 {
    if total == 0 {
        return PERCENT_SCALE;
    }
    let scaled = u128::from(done.min(total)).saturating_mul(u128::from(PERCENT_SCALE));
    u64::try_from(scaled / u128::from(total)).unwrap_or(PERCENT_SCALE)
}

/// Whole-MiB/s transfer throughput over `elapsed`.
pub(super) fn transfer_rate_mib_s(bytes: u64, elapsed: Duration) -> u64 {
    let elapsed_ms = elapsed.as_millis();
    if elapsed_ms == 0 {
        return 0;
    }
    let numerator = u128::from(bytes).saturating_mul(u128::from(MILLIS_PER_SECOND));
    let denominator = u128::from(BYTES_PER_MIB).saturating_mul(elapsed_ms);
    u64::try_from(numerator / denominator).unwrap_or(u64::MAX)
}

/// Whole milliseconds since `started`, saturating at the `u64` bound.
fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests;
