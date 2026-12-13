//! Typed command options and their execution paths.
use crate::{backend, support::print, support::read_json};
#[cfg(native_backend)]
use crate::{
    host_quality, support::axum_serve, support::config, support::example, support::results,
    support::run_requests, support::run_to_idle, support::selected_engine, support::write_json,
};

mod storage;
pub use storage::StorageBinding;
#[cfg(native_backend)]
use storage::locations as storage_locations;

mod options;
pub use options::{
    AgentOptions, BenchmarkOptions, CompareOptions, DiagnoseOptions, ImageDecoder,
    InspectModelOptions, InspectPackageOptions, ProfileOptions, ReplayOptions, RunOptions,
    ServeOptions, TokenizeOptions, TuningOptions, VerifyOptions,
};

#[cfg(any(all(test, unix), cuda_backend))]
mod tuning_worker;

/// Whether this process is a CUDA preparation worker, whose failures its parent reports: the
/// worker then writes only the machine-readable error line.
#[cfg(cuda_backend)]
#[must_use]
pub fn reports_to_parent() -> bool {
    tuning_worker::is_worker()
}

/// Whether this process is a CUDA preparation worker; without CUDA it never is.
#[cfg(not(cuda_backend))]
#[must_use]
pub const fn reports_to_parent() -> bool {
    false
}

#[cfg(native_backend)]
mod server;

#[cfg(native_backend)]
mod inference;

mod verification;

#[cfg(native_backend)]
mod replay;

mod measurement;

mod diagnose;
mod diagnose_render;
mod models;
mod tuning;

pub use diagnose::diagnose;
#[cfg(native_backend)]
pub use inference::run;
pub use measurement::compare;
#[cfg(native_backend)]
pub use measurement::{benchmark, profile};
pub use models::{inspect_model, inspect_package, tokenize};
#[cfg(native_backend)]
pub use replay::replay;
#[cfg(native_backend)]
pub use server::serve;
pub use tuning::tuning;
pub use verification::verify;

#[cfg(test)]
mod tests;
