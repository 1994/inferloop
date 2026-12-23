//! Two-pass self-drafting support: low-rank adapter overlay weights, learned tree-scoring head
//! weights with preprojected vocabulary tables, reusable scoring scratch, and memory quotation.
mod scorer;
mod weights;

#[cfg(test)]
pub(crate) use scorer::TreeScorerScratch;

#[cfg(test)]
mod tests;
