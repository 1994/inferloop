//! Token, logits, and sampled readout paths for resident execution graphs.

pub(in crate::resident) mod activations;
pub mod prompt_logits;
pub mod sample_readout;
pub mod token_readout;
