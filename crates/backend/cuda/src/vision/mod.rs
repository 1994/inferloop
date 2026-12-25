//! Vision-modality multimodal prompt session helpers.
mod session;
pub use session::{
    MediaPrefill, argmax, decode, generate, media_positions, placeholder_tokens, prefill,
    require_placements,
};

#[cfg(test)]
pub(crate) mod tests;
