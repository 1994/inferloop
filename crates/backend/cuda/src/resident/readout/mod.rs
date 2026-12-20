//! Token, logits, and sampled readout paths for resident execution graphs.

pub mod exact_lm_head;
pub mod greedy;
pub mod prompt_logits;
pub(in crate::resident) mod sample_readout;
pub(in crate::resident) mod token_readout;
