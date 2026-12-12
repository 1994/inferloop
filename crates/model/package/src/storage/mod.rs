//! Package metadata, weight bindings and bounded loading.
pub mod gguf;
pub mod index;
pub mod loader;
pub mod memory;
pub mod mlx;
pub mod package;
pub mod ple;
pub mod quantized;
pub mod safetensors;
pub mod source;
pub mod transform;

#[cfg(test)]
mod tests;
