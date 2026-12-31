//! Projection kernel family: manifest-backed `AotProjection` and driver-only fatbin dispatch.
mod aot_manifest;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod dense_gemv;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod fatbin;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod grouped_int_dot;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod grouped_int_tile;

pub use aot_manifest::AotProjection;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
pub(super) use fatbin::{
    FatbinProjection, dense_matvec_direct, fp8_matvec_direct, initialize_fp4_probe_direct,
    load_rotary_direct, nvfp4_matvec_direct, preload, update_metadata_direct, update_rotary_direct,
};
