//! Token, logits, and sampled readout paths for resident execution graphs.

pub(in crate::resident) mod activations;
pub mod prompt_logits;
pub(in crate::resident) mod sample_readout;
pub(in crate::resident) mod token_readout;
