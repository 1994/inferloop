//! Model lowering and validated kernel/lifetime selection.
mod compilation;
pub use compilation::{compile, lower};

#[cfg(test)]
mod tests;
