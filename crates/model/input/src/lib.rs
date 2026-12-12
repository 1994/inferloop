//! Model input preparation: tokenization, chat templates, tool parsing, grammar constraints,
//! generation override resolution, and multimodal image/video preprocessing.
//!
//! Kept independent of checkpoint containers (Safetensors, GGUF, MLX) and weight loading so
//! service layers such as `infer-frontdoor` never compile against weight storage stacks.
mod audio;
mod constants;
mod constraint;
mod generation;
mod image;
mod image_resize;
pub mod mrope;
mod multimodal;
mod prompt;
mod text;
mod tool;
mod video;
pub mod vision;

pub use audio::LogMel;
pub use constraint::{CONSTRAINT_REQUEST_BYTES, ToolConstraints};
pub use generation::{GenerationDefaults, ResolvedGeneration, SamplingOverrides, apply_preset};
pub use image::{ImageProcessor, PreprocessedImage, RgbImage, SharedPreprocessedImage};
pub use multimodal::{MediaLimits, MultimodalAssets};
pub use prompt::{
    ExpandedPrompt, MediaLayout, MediaSpan, PreparedAudio, PreparedAudioSegment, PreparedPrompt,
    PreparedSegmentedAudio, PromptAudio, PromptImage, RawImage, SegmentedAudio, SegmentedClip,
    SharedPreparedPrompt, VisualPlacement, expand_placeholders, image_token_counts, media_layout,
    media_plan_layout, place_visual_embeddings, placeholders, prepare, prepare_audio,
    prepare_image_geometry, prepare_preprocessed_video, prepare_segmented_audio,
    prepare_segmented_audio_prompt, prepare_shared, prepare_video, require_encoder, require_tower,
    visual_tokens,
};
pub use text::{ChatMessage, ChatOptions, RawTextAssets, TextAssets, TextStreamDecoder};
pub use tool::{
    OutputStreamParser, ParsedOutput, ParsedToolCall, StreamEvent, ToolCall, ToolDialect, assemble,
    parse as parse_model_output, parse_with as parse_model_output_with,
};
pub use video::{PreprocessedVideo, RawVideo, VideoPlan, VideoProcessor};

#[cfg(test)]
mod tests;
