//! Projection kernel family: manifest-backed `AotProjection` and driver-only fatbin dispatch.
mod aot_manifest;
#[cfg(fatbin_kernels)]
mod dense_gemv;
#[cfg(fatbin_kernels)]
mod fatbin;
#[cfg(fatbin_kernels)]
mod grouped_int_tile;
#[cfg(fatbin_kernels)]
mod grouped_rows;

pub use aot_manifest::AotProjection;
#[cfg(fatbin_kernels)]
pub(super) use fatbin::{
    FatbinProjection, dense_matvec_direct, fp8_matvec_direct, initialize_fp4_probe_direct,
    load_rotary_direct, nvfp4_matvec_direct, preload, update_metadata_direct, update_rotary_direct,
};
