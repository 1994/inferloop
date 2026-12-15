//! Bounded multimodal input assets: provider import, processors and per-prompt limits.
//!
//! URL/network/decode work belongs to the service input layer; this module owns only the
//! provider-declared model geometry and the deterministic preprocessors that turn RGB8 media
//! into prompt-aligned patches.
use crate::audio::LogMel;
use crate::image::ImageProcessor;
use crate::prompt::{
    PreparedAudio, PreparedSegmentedAudio, prepare, prepare_audio, prepare_preprocessed_video,
    prepare_segmented_audio_prompt, prepare_shared, prepare_video,
};
use crate::text::TextAssets;
use crate::video::VideoProcessor;
use infer_core::{Error, Result};
use infer_ir::Modality;
use infer_spi::ImportedModel;
use infer_spi::media::PreparedPrompt;

/// Provider import and the deterministic processors declared by a multimodal package.
pub struct MultimodalAssets {
    pub imported: ImportedModel,
    pub images: ImageProcessor,
    pub video: Option<VideoProcessor>,
    /// Log-mel extractor, present when the model declares audio.
    pub audio: Option<LogMel>,
}
impl MultimodalAssets {
    /// Construct multimodal assets from imported model geometry and its preprocessors.
    #[must_use]
    pub const fn new(
        imported: ImportedModel,
        images: ImageProcessor,
        video: Option<VideoProcessor>,
    ) -> Self {
        Self {
            imported,
            images,
            video,
            audio: None,
        }
    }

    /// Attach the audio feature extractor.
    #[must_use]
    pub fn with_audio(mut self, extractor: LogMel) -> Self {
        self.audio = Some(extractor);
        self
    }

    /// Extract audio features and expand their placeholders in `prompt`.
    ///
    /// `clips` hold mono samples at [`LogMel::sampling_rate`], in prompt order.
    /// # Errors
    /// Rejects a package without an audio extractor or tower, short clips and mismatched
    /// placeholder counts.
    pub fn prepare_audio(
        &self,
        assets: &TextAssets,
        prompt: &str,
        clips: &[&[f32]],
    ) -> Result<PreparedAudio> {
        let extractor = self
            .audio
            .as_ref()
            .ok_or_else(|| Error::unsupported("package declares no audio feature extractor"))?;
        prepare_audio(assets, extractor, &self.imported, prompt, clips)
    }

    /// Segment audio clips into attention-window chunks, extract features, and expand
    /// placeholders in `prompt`.
    ///
    /// # Errors
    /// Rejects a package without an audio extractor or tower, short clips and mismatched
    /// placeholder counts.
    pub fn prepare_segmented_audio(
        &self,
        assets: &TextAssets,
        prompt: &str,
        clips: &[&[f32]],
    ) -> Result<PreparedSegmentedAudio> {
        let extractor = self
            .audio
            .as_ref()
            .ok_or_else(|| Error::unsupported("package declares no audio feature extractor"))?;
        prepare_segmented_audio_prompt(assets, extractor, &self.imported, prompt, clips)
    }

    /// Preprocess images and expand their placeholders in `prompt`.
    /// # Errors
    /// Rejects mismatched placeholder counts, geometry or unsupported modality declarations.
    pub fn prepare_images(
        &self,
        assets: &TextAssets,
        prompt: &str,
        images: &[crate::RawImage],
    ) -> Result<PreparedPrompt> {
        prepare(
            assets,
            &self.images,
            &self.imported,
            prompt,
            images,
            &Modality::Image,
        )
    }

    /// Preprocess images into shared buffers and expand their prompt placeholders.
    ///
    /// The returned patch buffers can be passed to a backend without another full copy.
    /// # Errors
    /// Rejects mismatched placeholders, geometry or unsupported modality declarations.
    pub fn prepare_images_shared(
        &self,
        assets: &TextAssets,
        prompt: &str,
        images: &[crate::RawImage],
    ) -> Result<crate::SharedPreparedPrompt> {
        prepare_shared(
            assets,
            &self.images,
            &self.imported,
            prompt,
            images,
            &Modality::Image,
        )
    }

    /// Preprocess one clip and expand its timestamped placeholder groups.
    /// # Errors
    /// Rejects a package without a video processor, mismatched placeholder counts or geometry.
    pub fn prepare_video(
        &self,
        assets: &TextAssets,
        prompt: &str,
        videos: &[crate::RawVideo],
    ) -> Result<PreparedPrompt> {
        let processor = self
            .video
            .as_ref()
            .ok_or_else(|| Error::unsupported("package declares no video processor"))?;
        prepare_video(
            assets,
            processor,
            &self.imported,
            prompt,
            videos,
            &Modality::Video,
        )
    }

    /// Expand placeholders for independently preprocessed temporal groups, in clip order.
    /// # Errors
    /// Rejects a missing video processor, mismatched placeholders or malformed group geometry.
    pub fn prepare_preprocessed_video(
        &self,
        assets: &TextAssets,
        prompt: &str,
        videos: Vec<Vec<crate::PreprocessedVideo>>,
    ) -> Result<PreparedPrompt> {
        let processor = self
            .video
            .as_ref()
            .ok_or_else(|| Error::unsupported("package declares no video processor"))?;
        prepare_preprocessed_video(
            assets,
            processor,
            &self.imported,
            prompt,
            videos,
            &Modality::Video,
        )
    }

    /// The processor's preprocessed image shape, exposed for bounded decoding tests.
    #[must_use]
    pub const fn image_processor(&self) -> &ImageProcessor {
        &self.images
    }
}
