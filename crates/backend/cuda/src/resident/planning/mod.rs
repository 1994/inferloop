//! Geometry, quote, capacity, metadata, audit, scratch, and validation planning for resident graphs.

pub mod capacity;
pub mod dispatch_audit;
pub mod draft_quote;
pub(in crate::resident) mod metadata;
pub mod profile;
pub(in crate::resident) mod prompt_scratch;
pub(in crate::resident) mod validation;
