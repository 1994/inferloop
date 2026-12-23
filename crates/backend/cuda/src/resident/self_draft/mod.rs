//! Two-pass self-drafting support: low-rank adapter overlay weights, learned tree-scoring head
//! weights with preprojected vocabulary tables, reusable scoring scratch, and captured graphs.
mod buffers;
mod graph;
mod scorer;
mod weights;

#[expect(unused_imports, reason = "wired into SlotPool in Step 3C")]
pub(in crate::resident) use graph::{SelfDraftGraph, SelfDraftPoolRefs};
#[expect(unused_imports, reason = "wired into SlotPool in Step 3C")]
pub(crate) use graph::{SelfDraftSlotInput, SelfDraftStepOutput};
#[cfg(test)]
pub use scorer::TreeScorerScratch;
pub use weights::SelfDraftWeights;

#[cfg(test)]
mod tests;
