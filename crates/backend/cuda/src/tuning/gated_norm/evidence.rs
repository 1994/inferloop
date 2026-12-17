use super::{BASELINE, CANDIDATES, SCHEMA, SUPPORTED_DIMENSION};
use crate::tuning::MIN_REPS;
use crate::tuning::scope::ScenarioKey;
use crate::tuning::search::{self, Protocol, Record};
use serde::{Deserialize, Serialize};
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Shape {
    pub rows: usize,
    pub dimension: usize,
    pub epsilon_bits: u32,
}
impl Shape {
    pub fn new(rows: usize, dimension: usize, epsilon: f32) -> Option<Self> {
        (rows > 0
            && rows.checked_mul(dimension).is_some()
            && i32::try_from(rows).is_ok()
            && dimension == SUPPORTED_DIMENSION
            && epsilon.is_finite()
            && epsilon > 0.0)
            .then_some(Self {
                rows,
                dimension,
                epsilon_bits: epsilon.to_bits(),
            })
    }
    fn valid(self) -> bool {
        Self::new(self.rows, self.dimension, f32::from_bits(self.epsilon_bits)) == Some(self)
    }
}
pub type Key = ScenarioKey<Shape>;
/// The family's records in the shared table section.
pub const FAMILY: &str = "gated_norm";
/// An occupancy measured against the compiler policy.
pub type Trial = search::Trial<i32>;
pub type Entry = Record<Key, i32>;
/// Every occupancy hint against the compiler policy.
pub fn protocol() -> Protocol<i32> {
    Protocol {
        baseline: BASELINE,
        candidates: CANDIDATES.to_vec(),
    }
}
impl Entry {
    #[must_use]
    pub fn valid(&self) -> bool {
        self.key.shape.valid()
            && self.key.current(SCHEMA)
            && self.evidence.sampled(MIN_REPS)
            && self.evidence.valid(&protocol(), |occupancy| {
                occupancy == BASELINE || CANDIDATES.contains(&occupancy)
            })
    }
}
