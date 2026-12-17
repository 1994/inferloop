//! Model lowering, multi-pass fusion partitioning, analytical cost modeling, and kernel validation.
mod compilation;
mod passes;
mod pipeline;
mod selection;

pub use compilation::{compile, lower, plan_graph};
pub use passes::fusion::{FusionRule, sibling_projection_pairs};
pub use passes::precision::validate_precision;
pub use pipeline::{CompileContext, GraphPass, PassPipeline};

#[cfg(test)]
mod tests;
