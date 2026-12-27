//! A backend's validated set of cells, and the one resolution rule every consumer shares.
use super::cell::{CellFamily, CellId, KernelCell};
use super::evaluate::{CellScenario, CellTarget, Rejection};
use super::provenance::{CellProvenance, CellSource};
use super::selection::{AttentionConstraints, SelectionGroup};
use crate::hardware::{KernelCompatibilityEntry, KernelTierStatus};
use infer_core::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// A cell excluded by hard constraints, with every reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RejectedCell {
    pub cell: CellId,
    pub reasons: Vec<Rejection>,
}

/// The cell a scenario resolved to, and why the family's other cells were excluded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolution {
    pub cell: &'static KernelCell,
    /// Cells of the family that failed a hard constraint, in declaration order.
    pub rejected: Vec<RejectedCell>,
}

/// How one `(family, phase, profile)` point resolves on a device, for
/// diagnostics: the chosen cell and why each other cell of the family was excluded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelSelectionStatus {
    pub family: String,
    pub phase: String,
    pub profile: String,
    /// The resolved cell, absent when the point is unsupported on this device.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub framework: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Excluded cells as `id: reason; reason`, in declaration order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rejected: Vec<String>,
}

/// The cells one backend can choose from, in baseline preference order.
///
/// Declaration order is the declared baseline: within a family, an earlier cell is preferred
/// when no evidence decides. Order is total, so resolution is deterministic without scores.
#[derive(Debug, Clone)]
pub struct KernelCatalog {
    cells: Box<[&'static KernelCell]>,
}

impl KernelCatalog {
    /// Validate declarations once, so selection never meets a malformed cell.
    /// # Errors
    /// Rejects duplicate or malformed ids, empty labels, cells serving no phase or profile,
    /// and dimension sets that hold no value.
    pub fn new(cells: impl IntoIterator<Item = &'static KernelCell>) -> Result<Self> {
        let cells: Box<[_]> = cells.into_iter().collect();
        let mut ids = BTreeSet::new();
        for cell in &cells {
            validate(cell)?;
            if !ids.insert(cell.id()) {
                return Err(Error::invalid(format!(
                    "duplicate kernel cell {}",
                    cell.id().as_str()
                )));
            }
        }
        Ok(Self { cells })
    }

    /// Every cell in declaration order.
    #[must_use]
    pub fn cells(&self) -> &[&'static KernelCell] {
        &self.cells
    }

    #[must_use]
    pub fn get(&self, id: &str) -> Option<&'static KernelCell> {
        self.cells
            .iter()
            .copied()
            .find(|cell| cell.id().as_str() == id)
    }

    /// Look up a cell by its typed [`CellId`].
    #[must_use]
    pub fn by_id(&self, id: CellId) -> Option<&'static KernelCell> {
        self.cells.iter().copied().find(|cell| cell.id() == id)
    }

    /// Every cell of `scenario.family` that passes all scenario and device hard constraints on
    /// `target`, in declaration order.
    #[must_use]
    pub fn eligible(
        &self,
        scenario: &CellScenario,
        target: &CellTarget,
    ) -> Vec<&'static KernelCell> {
        self.partition(scenario, target).0
    }

    /// Classify one already-chosen `cell` against `scenario` on `target`: [`CellSource::Baseline`]
    /// when it is the catalog's first eligible cell, [`CellSource::Selected`] when it is another
    /// eligible cell, or [`CellSource::Ineligible`] when declarations exclude it.
    #[must_use]
    pub fn classify(
        &self,
        cell: &'static KernelCell,
        scenario: &CellScenario,
        target: &CellTarget,
    ) -> CellProvenance {
        let (eligible, _) = self.partition(scenario, target);
        let source = if eligible
            .first()
            .is_some_and(|first| first.id() == cell.id())
        {
            CellSource::Baseline
        } else if eligible.iter().any(|ready| ready.id() == cell.id()) {
            CellSource::Selected
        } else {
            CellSource::Ineligible
        };
        CellProvenance { cell, source }
    }

    /// Baseline resolution of every `(family, phase, profile)` point some cell declares, in
    /// declaration order of its first cell.
    #[must_use]
    pub fn selections(&self, target: &CellTarget) -> Vec<KernelSelectionStatus> {
        let mut points = Vec::new();
        for cell in &self.cells {
            for phase in cell.phases().iter() {
                for &profile in cell.profiles() {
                    let point = (cell.family(), phase, profile);
                    if !points.contains(&point) {
                        points.push(point);
                    }
                }
            }
        }
        points
            .into_iter()
            .map(|(family, phase, profile)| {
                let scenario = CellScenario::new(family, phase, profile);
                let (eligible, rejected) = self.partition(&scenario, target);
                let chosen = eligible.first().copied();
                KernelSelectionStatus {
                    family: family.as_str().to_owned(),
                    phase: phase.label().to_owned(),
                    profile: profile.as_str().to_owned(),
                    cell: chosen.map(|cell| cell.id().as_str().to_owned()),
                    framework: chosen.map(|cell| cell.framework().label().to_owned()),
                    label: chosen.map(|cell| cell.label().to_owned()),
                    rejected: rejected
                        .iter()
                        // Cells of another phase or profile are not alternatives here.
                        .filter(|cell| {
                            !cell.reasons.iter().any(|reason| {
                                matches!(reason, Rejection::Phase(_) | Rejection::Profile(_))
                            })
                        })
                        .map(|cell| format!("{}: {}", cell.cell.as_str(), join(&cell.reasons)))
                        .collect(),
                }
            })
            .collect()
    }

    /// Resolve `scenario` on `target`: the first cell in declaration order that passes every
    /// hard constraint. Measured evidence joins this rule with the tuning migration, once cell
    /// artifacts carry digests that can invalidate it.
    /// # Errors
    /// Returns an unsupported error listing every cell's reasons when no cell is eligible; a
    /// cell of another numeric contract is never substituted.
    pub fn resolve(&self, scenario: &CellScenario, target: &CellTarget) -> Result<Resolution> {
        let (eligible, rejected) = self.partition(scenario, target);
        let Some(&cell) = eligible.first() else {
            return Err(Error::unsupported(format!(
                "no {} cell for {} {}: {}",
                scenario.family.as_str(),
                scenario.phase.label(),
                scenario.profile.as_str(),
                describe(&rejected)
            )));
        };
        Ok(Resolution { cell, rejected })
    }

    /// The cell a dispatch runs for `scenario` on `target`, and how it relates to the baseline.
    ///
    /// `candidates` are the cells the dispatch rule chooses among by device facts alone, in its
    /// own order; it runs the first one the catalog finds eligible. That cell is the baseline when
    /// it is also the catalog's first eligible cell, and selected otherwise. When no candidate is
    /// eligible the dispatch runs a cell the declarations rule out, reported as ineligible against
    /// the first candidate. Returns `None` when there are no candidates.
    #[must_use]
    pub fn provenance(
        &self,
        candidates: &[&'static KernelCell],
        scenario: &CellScenario,
        target: &CellTarget,
    ) -> Option<CellProvenance> {
        let (eligible, _) = self.partition(scenario, target);
        let chosen = candidates
            .iter()
            .copied()
            .find(|cell| eligible.iter().any(|ready| ready.id() == cell.id()));
        let Some(cell) = chosen else {
            return candidates.first().map(|&cell| CellProvenance {
                cell,
                source: CellSource::Ineligible,
            });
        };
        let source = if eligible
            .first()
            .is_some_and(|first| first.id() == cell.id())
        {
            CellSource::Baseline
        } else {
            CellSource::Selected
        };
        Some(CellProvenance { cell, source })
    }

    /// Whether any cell belongs to `family`; an operation of a family the catalog does not
    /// declare selects outside it.
    #[must_use]
    pub fn has_family(&self, family: CellFamily) -> bool {
        self.cells.iter().any(|cell| cell.family() == family)
    }

    /// Prove that `group` can run on `target`: every phase it names has a cell of its family
    /// that accepts its constraints and runs on the target. Numeric contract and launch geometry
    /// are left to load-time resolution.
    /// # Errors
    /// Returns an invalid-input error for a group that names no phase, and an unsupported error
    /// naming the first phase without a cell and every cell's reasons.
    pub fn prove(&self, group: &SelectionGroup, target: &CellTarget) -> Result<()> {
        if group.phases().is_empty() {
            return Err(Error::invalid(format!(
                "a {} selection names no phase",
                group.family().as_str()
            )));
        }
        let geometry = group.attention().map(AttentionConstraints::geometry);
        for phase in group.phases().iter() {
            let mut rejected = Vec::new();
            let mut eligible = false;
            for cell in self
                .cells
                .iter()
                .filter(|cell| cell.family() == group.family())
            {
                let mut reasons = Vec::new();
                if !cell.phases().contains(phase) {
                    reasons.push(Rejection::Phase(phase));
                }
                if let Some(shape) = &geometry {
                    cell.geometry().rejections(shape, &mut reasons);
                }
                reasons.extend(cell.device_rejections(target));
                if reasons.is_empty() {
                    eligible = true;
                    break;
                }
                rejected.push(RejectedCell {
                    cell: cell.id(),
                    reasons,
                });
            }
            if !eligible {
                return Err(Error::unsupported(format!(
                    "no {} cell for {}: {}",
                    group.family().as_str(),
                    phase.label(),
                    describe(&rejected)
                )));
            }
        }
        Ok(())
    }

    /// The family's cells split into eligible ones and rejected ones, both in declaration order.
    fn partition(
        &self,
        scenario: &CellScenario,
        target: &CellTarget,
    ) -> (Vec<&'static KernelCell>, Vec<RejectedCell>) {
        let mut eligible = Vec::new();
        let mut rejected = Vec::new();
        for cell in self.cells.iter().copied() {
            if cell.family() != scenario.family {
                continue;
            }
            let mut reasons = cell.scenario_rejections(scenario);
            reasons.extend(cell.device_rejections(target));
            if reasons.is_empty() {
                eligible.push(cell);
            } else {
                rejected.push(RejectedCell {
                    cell: cell.id(),
                    reasons,
                });
            }
        }
        (eligible, rejected)
    }
}

impl KernelCompatibilityEntry {
    /// Summarize ranked alternatives for one family on `target`: `Active` when the first runs,
    /// `Fallback` naming the first later one that runs, otherwise `Unsupported`. The reason is
    /// always why the first cannot run.
    #[must_use]
    pub fn from_cells(
        family: &str,
        recipe: &str,
        ranked: &[&KernelCell],
        target: &CellTarget,
    ) -> Self {
        let blockers = ranked
            .first()
            .map_or_default(|cell| cell.device_rejections(target));
        let (status, variant) = if !ranked.is_empty() && blockers.is_empty() {
            (KernelTierStatus::Active, ranked[0].label())
        } else if let Some(fallback) = ranked.iter().skip(1).find(|cell| cell.runs_on(target)) {
            (KernelTierStatus::Fallback, fallback.label())
        } else {
            (KernelTierStatus::Unsupported, "unsupported")
        };
        Self {
            family: family.to_owned(),
            recipe: recipe.to_owned(),
            status,
            variant: variant.to_owned(),
            reason: (!blockers.is_empty()).then(|| join(&blockers)),
        }
    }
}

fn join(reasons: &[Rejection]) -> String {
    reasons
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

fn describe(rejected: &[RejectedCell]) -> String {
    if rejected.is_empty() {
        return "the family has no cells".to_owned();
    }
    rejected
        .iter()
        .map(|cell| format!("{} ({})", cell.cell.as_str(), join(&cell.reasons)))
        .collect::<Vec<_>>()
        .join(", ")
}

fn validate(cell: &KernelCell) -> Result<()> {
    let id = cell.id().as_str();
    let well_formed = !id.is_empty()
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.' || b == b'_');
    if !well_formed
        || cell.family().as_str().is_empty()
        || cell.label().is_empty()
        || cell.profiles().is_empty()
        || cell.phases().is_empty()
        || !cell.geometry().well_formed()
        || cell.artifact().is_some_and(str::is_empty)
    {
        return Err(Error::invalid(format!("malformed kernel cell {id:?}")));
    }
    Ok(())
}
