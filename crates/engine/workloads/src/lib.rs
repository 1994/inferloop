//! Native planning and output semantics for four orthogonal workloads.
mod constants;
mod math;
mod native;
mod outputs;
mod readouts;
mod recurrent;
#[cfg(test)]
mod recurrent_reference_tests;
mod registry;
#[cfg(test)]
mod tests;

pub use math::{pool, softmax};
pub use native::NativeWorkloads;
use outputs::{decisions, embedding, ranking};
pub use readouts::ProjectionWorkloads;
pub use recurrent::{ConvGeometry, DeltaGeometry};
pub use registry::WorkloadRegistry;
