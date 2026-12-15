//! The kernel catalog: every implementation a backend can choose, declared once as a cell.
//!
//! A cell states what it computes (family, phases, numeric contract), which shapes it accepts,
//! and what the device must provide. Capability reports, compatibility summaries and load-time
//! resolution are all evaluations of the same declarations, so adding an implementation means
//! declaring a cell rather than editing each consumer. Resolution happens at load and plan time
//! only; recorded graphs replay the result without selection logic.
mod catalog;
mod cell;
mod evaluate;

pub use catalog::{
    Evidence, EvidenceSource, IgnoredEvidence, KernelCatalog, KernelSelectionStatus, RejectedCell,
    Resolution, ResolutionSource,
};
pub use cell::{
    CellFamily, CellGeometry, CellId, CellRequirements, CudaCellRequirements, CudaTargets, DimSet,
    Framework, KernelCell, NumericContract, Phase, Phases,
};
pub use evaluate::{
    ArtifactSet, AttentionGeometry, CellScenario, CellTarget, Rejection, TargetDevice,
};
