//! Hardware-aware CUDA kernel tuning facade.
pub mod attention;
pub mod encoder;
pub mod engine;
pub mod fp8_gemm;
pub mod gated_norm;
pub mod greedy;
pub mod hardware;
mod jit_identity;
pub(crate) mod legacy_gemv;
pub(crate) mod measure;
pub(crate) mod memory;
pub mod nvfp4_lt;
pub mod pool_dense;
pub(crate) mod prefill;
pub mod preparation;
pub(crate) mod projection_budget;
pub mod qualify;
pub mod recurrent;
pub mod resident_gemm;
pub mod scope;
pub mod search;
pub(crate) mod store;
pub(crate) mod tiles;

pub use legacy_gemv::{MeasuredTiling, ProjectionTrial, TuningReport, projection_key, tune};
#[cfg(test)]
pub(crate) use store::machine_table_path;
pub use store::{
    TilingTable, TuningEntry, TuningStore, kernel_identity_dir_from, shipped_table, table_path_from,
};

pub(crate) use legacy_gemv::select_tiling;
pub(crate) use measure::{
    MAX_REPS, MIN_CONFIRM_SPEEDUP, MIN_REPS, REP_MS, WARMUP_MS, measure_canary, measure_graphs,
    median,
};
pub(crate) use store::{TilingSource, resolve_table, update_table};

#[cfg(test)]
mod tests;
