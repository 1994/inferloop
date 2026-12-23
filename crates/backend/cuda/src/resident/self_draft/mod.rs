//! Two-pass self-drafting support: low-rank adapter overlay weights, learned tree-scoring head
//! weights with preprojected vocabulary tables, reusable scoring scratch, and memory quotation.
mod scorer;
mod weights;

pub use scorer::{TreeScorer, TreeScorerScratch};
pub use weights::{AdapterLayerPair, AdapterOverlay, SelfDraftWeights, TreeScorerWeights};

#[cfg(test)]
mod tests;
