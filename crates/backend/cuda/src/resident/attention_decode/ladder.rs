//! The qualified prefill choices of one attention node and their demotion when a choice's
//! kernel cannot run.
use crate::tuning::attention::Choice;
use infer_ir::kernel_catalog::{CellTarget, KernelCell};

/// Prefill choices tuning qualified for one attention node, most preferred first.
///
/// Each stage of the tuning chain was measured against the one after it, so dropping the
/// leading choice always lands on a qualified one. The ladder ends with the canonical SIMT
/// prefill, which every node can run, so it is never empty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Ladder(Vec<Choice>);

impl Ladder {
    /// The ladder from tuning stages listed most preferred first. Repeated stages, where a
    /// stage kept its baseline, collapse; the canonical prefill closes the ladder, and any
    /// stage listed after it is dropped, so it is always the one last entry.
    pub(super) fn new(stages: impl IntoIterator<Item = Choice>) -> Self {
        let mut choices: Vec<Choice> = Vec::new();
        for choice in stages
            .into_iter()
            .take_while(|choice| *choice != Choice::Simt)
        {
            if !choices.contains(&choice) {
                choices.push(choice);
            }
        }
        choices.push(Choice::Simt);
        Self(choices)
    }

    /// The choice the node records.
    pub(super) fn choice(&self) -> Choice {
        self.0.first().copied().unwrap_or(Choice::Simt)
    }

    /// The artifact the current choice loads, if any.
    pub(super) fn artifact(&self) -> Option<&'static str> {
        self.choice().cell().and_then(KernelCell::artifact)
    }

    /// Drops leading choices whose cell does not run on `target`, whose artifact set holds
    /// only the artifacts that are built and have not failed to load. The last choice stays.
    pub(super) fn demote(&mut self, target: &CellTarget) {
        let runnable = self
            .0
            .iter()
            .position(|choice| choice.cell().is_none_or(|cell| cell.runs_on(target)))
            .unwrap_or_else(|| self.0.len().saturating_sub(1));
        self.0.drain(..runnable);
    }
}
