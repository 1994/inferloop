//! Capacity, byte quotes, dispatch audit and validation of a resident graph before it is captured.

pub mod capacity;
pub mod dispatch_audit;
pub mod draft_quote;
pub mod state_recipe;
pub(in crate::resident) mod validation;

#[cfg(test)]
mod tests;
