//! A backend's validated set of cells, and the one resolution rule every consumer shares.
use super::cell::{CellId, DimSet, KernelCell};
use super::evaluate::{CellScenario, CellTarget, Rejection};
use crate::hardware::{KernelCompatibilityEntry, KernelTierStatus};
use infer_core::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::result::Result as Outcome;

/// Where a confirmed choice came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceSource {
    /// Complete, paired, numerically accepted measurement on this machine.
    Measured,
    /// A shipped or cached table record of such a measurement.
    TableCache,
}

/// A measured preference for one cell in one scenario, as tuning records it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Evidence {
    pub cell: String,
    pub source: EvidenceSource,
    /// Digest of the cell's artifact the measurement ran; absent for cells without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<String>,
}

/// How a resolution was decided.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResolutionSource {
    Measured,
    TableCache,
    /// The first eligible cell in declaration order.
    Baseline,
}

/// Why supplied evidence did not decide a resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IgnoredEvidence {
    /// The evidence names no cell of this catalog.
    UnknownCell,
    /// The named cell fails a hard constraint here.
    Ineligible,
    /// The cell's artifact changed, or its digest is unknown, since the measurement.
    StaleArtifact,
}

/// A cell excluded by hard constraints, with every reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RejectedCell {
    pub cell: CellId,
    pub reasons: Vec<Rejection>,
}

/// The cell a scenario resolved to, with its provenance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolution {
    pub cell: &'static KernelCell,
    pub source: ResolutionSource,
    /// Cells of the family that failed a hard constraint, in declaration order.
    pub rejected: Vec<RejectedCell>,
    pub ignored_evidence: Option<IgnoredEvidence>,
}

/// How one `(family, phase, profile)` point resolves on a device without evidence, for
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
    /// Rejects duplicate or malformed ids, empty labels or profiles, cells covering no phase,
    /// a zero lane multiple, and empty dimension sets.
    pub fn new(cells: impl IntoIterator<Item = &'static KernelCell>) -> Result<Self> {
        let cells: Box<[_]> = cells.into_iter().collect();
        let mut ids = BTreeSet::new();
        for cell in &cells {
            validate(cell)?;
            if !ids.insert(cell.id) {
                return Err(Error::invalid(format!(
                    "duplicate kernel cell {}",
                    cell.id.as_str()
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
            .find(|cell| cell.id.as_str() == id)
    }

    /// Baseline resolution of every `(family, phase, profile)` point some cell declares, in
    /// declaration order of its first cell.
    #[must_use]
    pub fn selections(&self, target: &CellTarget) -> Vec<KernelSelectionStatus> {
        let mut points = Vec::new();
        for cell in &self.cells {
            for phase in cell.phases.iter() {
                let point = (cell.family, phase, cell.contract.profile);
                if !points.contains(&point) {
                    points.push(point);
                }
            }
        }
        points
            .into_iter()
            .map(|(family, phase, profile)| {
                let scenario = CellScenario {
                    family,
                    phase,
                    profile,
                    kv: None,
                    attention: None,
                };
                let (chosen, rejected) = match self.resolve(&scenario, target, None) {
                    Ok(resolution) => (Some(resolution.cell), resolution.rejected),
                    Err(_) => (None, self.rejections(&scenario, target)),
                };
                KernelSelectionStatus {
                    family: family.as_str().to_owned(),
                    phase: phase.label().to_owned(),
                    profile: profile.to_owned(),
                    cell: chosen.map(|cell| cell.id.as_str().to_owned()),
                    framework: chosen.map(|cell| cell.framework.label().to_owned()),
                    label: chosen.map(|cell| cell.label.to_owned()),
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

    /// Resolve `scenario` on `target`: hard constraints first, then complete evidence for an
    /// eligible cell whose artifact is unchanged, then declaration order.
    /// # Errors
    /// Returns an unsupported error listing every cell's reasons when no cell is eligible; a
    /// cell of another numeric contract is never substituted.
    pub fn resolve(
        &self,
        scenario: &CellScenario<'_>,
        target: &CellTarget,
        evidence: Option<&Evidence>,
    ) -> Result<Resolution> {
        let (eligible, rejected) = self.partition(scenario, target);
        let Some(&baseline) = eligible.first() else {
            return Err(Error::unsupported(format!(
                "no {} cell for {} {}: {}",
                scenario.family.as_str(),
                scenario.phase.label(),
                scenario.profile,
                describe(&rejected)
            )));
        };
        let confirmed = evidence.map(|evidence| {
            self.confirm(evidence, &eligible, target)
                .map(|cell| (cell, ResolutionSource::from(evidence.source)))
        });
        let (cell, source, ignored_evidence) = match confirmed {
            Some(Ok((cell, source))) => (cell, source, None),
            Some(Err(ignored)) => (baseline, ResolutionSource::Baseline, Some(ignored)),
            None => (baseline, ResolutionSource::Baseline, None),
        };
        Ok(Resolution {
            cell,
            source,
            rejected,
            ignored_evidence,
        })
    }

    /// The family's cells split into eligible ones and rejected ones, both in declaration order.
    fn partition(
        &self,
        scenario: &CellScenario<'_>,
        target: &CellTarget,
    ) -> (Vec<&'static KernelCell>, Vec<RejectedCell>) {
        let mut eligible = Vec::new();
        let mut rejected = Vec::new();
        for cell in self.cells.iter().copied() {
            if cell.family != scenario.family {
                continue;
            }
            let mut reasons = cell.scenario_rejections(scenario);
            reasons.extend(cell.device_rejections(target));
            if reasons.is_empty() {
                eligible.push(cell);
            } else {
                rejected.push(RejectedCell {
                    cell: cell.id,
                    reasons,
                });
            }
        }
        (eligible, rejected)
    }

    fn rejections(&self, scenario: &CellScenario<'_>, target: &CellTarget) -> Vec<RejectedCell> {
        self.partition(scenario, target).1
    }

    fn confirm(
        &self,
        evidence: &Evidence,
        eligible: &[&'static KernelCell],
        target: &CellTarget,
    ) -> Outcome<&'static KernelCell, IgnoredEvidence> {
        let named = self
            .get(&evidence.cell)
            .ok_or(IgnoredEvidence::UnknownCell)?;
        let cell = eligible
            .iter()
            .copied()
            .find(|cell| cell.id == named.id)
            .ok_or(IgnoredEvidence::Ineligible)?;
        let current = cell.artifact.map(|name| target.artifacts.digest(name));
        let fresh = match (current, evidence.artifact.as_deref()) {
            (None, None) => true,
            (Some(Some(current)), Some(measured)) => current == measured,
            _ => false,
        };
        fresh.then_some(cell).ok_or(IgnoredEvidence::StaleArtifact)
    }
}

impl From<EvidenceSource> for ResolutionSource {
    fn from(source: EvidenceSource) -> Self {
        match source {
            EvidenceSource::Measured => Self::Measured,
            EvidenceSource::TableCache => Self::TableCache,
        }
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
            .map(|cell| cell.device_rejections(target))
            .unwrap_or_default();
        let (status, variant) = if !ranked.is_empty() && blockers.is_empty() {
            (KernelTierStatus::Active, ranked[0].label)
        } else if let Some(fallback) = ranked.iter().skip(1).find(|cell| cell.runs_on(target)) {
            (KernelTierStatus::Fallback, fallback.label)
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
    let id = cell.id.as_str();
    let well_formed = !id.is_empty()
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.' || b == b'_');
    let dims = |set: DimSet| !matches!(set, DimSet::OneOf(values) if values.is_empty());
    if !well_formed
        || cell.family.as_str().is_empty()
        || cell.label.is_empty()
        || cell.contract.profile.is_empty()
        || cell.phases.is_empty()
        || cell.geometry.lane_multiple == 0
        || !dims(cell.geometry.head_dims)
        || !dims(cell.geometry.page_tokens)
        || cell.artifact.is_some_and(str::is_empty)
    {
        return Err(Error::invalid(format!("malformed kernel cell {id:?}")));
    }
    Ok(())
}
