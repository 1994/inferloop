//! Scheduling progress invariant: feasible work must not keep receiving empty plans.
use infer_core::{Error, ErrorCode, Result};
use serde::{Deserialize, Serialize};

/// Counts consecutive empty plans while feasible work is runnable; the engine checkpoints it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressGuard {
    limit: usize,
    empty_plans: usize,
}
impl ProgressGuard {
    /// Whether a restored guard was built for `limit`, a positive starvation limit.
    #[must_use]
    pub const fn valid_for(&self, limit: usize) -> bool {
        self.limit == limit && limit > 0
    }
    /// A guard that trips after `limit` consecutive empty plans for feasible runnable work.
    /// # Errors
    /// Returns an invalid-input error when `limit` is zero.
    pub fn new(limit: usize) -> Result<Self> {
        if limit == 0 {
            return Err(Error::invalid("progress limit must be positive"));
        }
        Ok(Self {
            limit,
            empty_plans: 0,
        })
    }
    /// Records one scheduling step: whether work was runnable and feasible, and whether the plan
    /// scheduled any of it. A scheduled, idle or infeasible step resets the count.
    /// # Errors
    /// Returns an invariant error once feasible runnable work has received `limit` empty plans in
    /// a row.
    pub fn observe(&mut self, runnable: usize, feasible: bool, scheduled: bool) -> Result<()> {
        if scheduled || runnable == 0 || !feasible {
            self.empty_plans = 0;
            return Ok(());
        }
        self.empty_plans = self.empty_plans.saturating_add(1);
        if self.empty_plans >= self.limit {
            return Err(Error::new(
                ErrorCode::Invariant,
                "ProgressInvariantViolation: feasible runnable work repeatedly received an empty StepPlan",
            ));
        }
        Ok(())
    }
}
