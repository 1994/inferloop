//! Human-facing explanations of engine failures.
//!
//! Every sentence a person reads about a failure lives here: [`explain`] turns an
//! [`infer_core::Error`] into a [`Report`] saying what failed, what was running, the numbers that
//! decided it, the likely cause and what to do next. Typed faults get their own text, matched
//! exhaustively so a new fault cannot ship without one; unclassified errors get text by code.
mod bytes;
mod catalog;
mod report;

pub use bytes::human_bytes;
pub use catalog::explain;
pub use report::{Fact, Report};

#[cfg(test)]
mod tests;
