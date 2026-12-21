//! Media geometry shared by input preparation and backends: prepared-prompt media, its layout
//! against placeholder tokens, multimodal rotary positions, encoder geometry and per-prompt limits.
mod limits;
pub mod mrope;
mod placement;
pub mod vision;
mod vision_graph;

#[cfg(test)]
mod tests;

pub use limits::MediaLimits;
pub use placement::{
    MediaLayout, MediaSpan, PreparedPrompt, PromptImage, VisualPlacement, image_token_counts,
    media_layout, media_plan_layout, place_visual_embeddings, placeholders, require_encoder,
    require_tower, visual_tokens,
};
