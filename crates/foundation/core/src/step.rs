//! Steps: the platform's named units of work, which failure reports show as "while".
//!
//! A platform object that runs a unit of work (a load phase, binding one weight) enters a step
//! for its duration. Every [`Error`](crate::Error) created inside captures the running steps
//! itself, so code added inside a step is named in failure reports without error plumbing of
//! its own. Steps are `tracing` spans at TRACE level on [`STEP_TARGET`]: invisible in logs at the
//! default level, recorded by [`step_layer`] for errors.
use std::fmt::Display;
use tracing::span::EnteredSpan;
use tracing::{Subscriber, trace_span};
use tracing_error::ErrorLayer;
use tracing_subscriber::fmt::FormatFields;
use tracing_subscriber::fmt::format::debug_fn;
use tracing_subscriber::registry::LookupSpan;

/// Target of step spans; errors record only spans on it.
pub(crate) const STEP_TARGET: &str = "infer::step";

/// Enter the step `description` names until the returned guard drops.
///
/// Use it at platform boundaries that run a unit of work, not in per-token or per-kernel loops:
/// with [`step_layer`] installed, entering a step formats its description once.
#[must_use = "the step ends when the guard drops"]
pub fn enter_step(description: impl Display) -> EnteredSpan {
    trace_span!(target: STEP_TARGET, "step", step = %description).entered()
}

/// The subscriber layer that records step descriptions so errors can name them; a process
/// installs it once next to its log layer. Without it, errors carry no captured steps.
#[must_use]
pub fn step_layer<S>() -> ErrorLayer<S, impl for<'writer> FormatFields<'writer> + 'static>
where
    S: Subscriber + for<'span> LookupSpan<'span>,
{
    ErrorLayer::new(debug_fn(|writer, _field, value| {
        write!(writer, "{value:?}")
    }))
}
