//! Numerical verification, benchmark summaries and reproducible experiment evidence.
#[cfg(test)]
mod tests;
mod verification;
pub use verification::{VerificationReport, compare};
mod calibration;
pub use calibration::{CalibrationReport, calibration};
mod benchmark;
pub use benchmark::{BenchmarkReport, benchmark};
mod experiment;
pub use experiment::{ExperimentVerdict, experiment};
