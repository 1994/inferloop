//! Architecture registration and model-specific execution customization.
pub mod dflash2;
pub mod dspine;
pub mod family;
pub mod gemma;
pub mod gguf;
pub mod inkling;
pub mod mlx;
pub mod qwen;
pub mod registry;
pub mod spec;

#[cfg(test)]
mod tests;
