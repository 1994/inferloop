//! How the cell a dispatched step runs relates to the catalog's resolution of its scenario.
use super::cell::KernelCell;
use serde::{Deserialize, Serialize};

/// How the cell a step runs was chosen, relative to the catalog's baseline for its scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellSource {
    /// The catalog's first eligible cell for the scenario: declaration order chose it.
    Baseline,
    /// Another eligible cell, chosen by load-time measurement or by a dispatch rule the catalog
    /// does not declare, such as a shape threshold.
    Selected,
    /// A cell the catalog rejects for the scenario: the declarations and the dispatch disagree.
    Ineligible,
}

impl CellSource {
    /// The wire name of the source.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Selected => "selected",
            Self::Ineligible => "ineligible",
        }
    }
}

/// The cell one dispatched step runs, and how it relates to the catalog's choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellProvenance {
    pub cell: &'static KernelCell,
    pub source: CellSource,
}
