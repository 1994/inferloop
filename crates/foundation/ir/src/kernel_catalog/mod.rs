//! The kernel catalog: every implementation a backend can choose, declared once as a cell.
//!
//! A cell states what it computes (family, phases, numeric contract), which shapes it accepts,
//! and what the device must provide. Capability reports, compatibility summaries and
//! resolution are all evaluations of the same declarations, so adding an implementation means
//! declaring a cell rather than editing each consumer.
mod catalog;
mod cell;
mod evaluate;
mod provenance;
mod scratch;
mod selection;

pub use catalog::{
    KernelCatalog, KernelSelectionStatus, MeasuredEvidence, RejectedCell, Resolution,
};
pub use cell::{
    CellFamily, CellGeometry, CellId, CellRequirements, CudaCellRequirements, CudaTargets, DimSet,
    KernelCell, KernelFramework, MetalCellRequirements, NumericProfile, Phase, Phases,
};
pub use evaluate::{
    ArtifactSet, AttentionGeometry, CellScenario, CellTarget, CudaTarget, MetalTarget,
    ProjectionGeometry, Rejection, TargetDevice,
};
pub use provenance::{CellProvenance, CellSource};
pub use scratch::{ScratchFormula, ScratchPlan, ScratchQuote, ScratchShape, SparseScratchShape};
pub use selection::{AttentionConstraints, SelectionGroup};
