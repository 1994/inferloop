//! Backend-independent kernel selection, registration and device kernel ABI.
pub mod abi;
pub mod attention;
mod registry;
pub use registry::KernelRegistry;

#[cfg(test)]
mod tests;
