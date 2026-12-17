//! Native Metal backend and kernel registration.
//! Apple Metal device executor. CUDA remains a separate native execution API.
#[cfg(target_os = "macos")]
pub(crate) mod constants;
#[cfg(target_os = "macos")]
pub(crate) mod device;
#[cfg(target_os = "macos")]
mod executor;
#[cfg(target_os = "macos")]
mod features;
#[cfg(target_os = "macos")]
mod kv_element;
#[cfg(target_os = "macos")]
mod shaders;
#[cfg(target_os = "macos")]
pub use executor::{CommandTrace, MetalBackend, MetalConfig, MetalTicket};
mod registry;
pub use registry::MetalKernels;
