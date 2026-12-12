//! Vision-modality execution: provider-declared geometry, bound weights, captured programs.
mod block_mlp;
mod device_tower;
mod footprint;
pub(crate) mod kernels;
mod launches;
pub(crate) mod program;
mod session;
mod weights;
pub(crate) use footprint::footprint;
pub use program::{
    AttentionMode, add, attention, attention_with, block, encode_media, gelu, layernorm, merger,
    mlp_width, patch_embed, patch_width, project, project_with, tower, tower_with_deepstack,
};
pub use session::{
    MediaPrefill, argmax, decode, generate, media_positions, placeholder_tokens, prefill,
    require_placements,
};
pub use weights::VisionWeights;

#[cfg(test)]
pub(crate) mod tests;
