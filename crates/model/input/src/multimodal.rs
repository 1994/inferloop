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

/// Images are unrestricted by default; an explicit per-prompt limit is still honored.
const DEFAULT_IMAGE_LIMIT: usize = usize::MAX;
/// Default per-prompt video limit.
const DEFAULT_VIDEO_LIMIT: usize = 1;
/// Audio clips are unrestricted by default, like images: the request body bounds their bytes.
const DEFAULT_AUDIO_LIMIT: usize = usize::MAX;

/// Per-prompt media item limits, matching the `--limit-mm-per-prompt` contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaLimits {
    pub images: usize,
    pub videos: usize,
    pub audios: usize,
}
impl Default for MediaLimits {
    fn default() -> Self {
        Self {
            images: DEFAULT_IMAGE_LIMIT,
            videos: DEFAULT_VIDEO_LIMIT,
            audios: DEFAULT_AUDIO_LIMIT,
        }
    }
}
impl MediaLimits {
    /// No media of any modality: a text-only deployment.
    pub const NONE: Self = Self {
        images: 0,
        videos: 0,
        audios: 0,
    };

    /// Whether `modality` may appear in a prompt at all; an encoder whose modalities are all
    /// limited to zero is never needed. A model without a modality ignores its limit.
    #[must_use]
    pub const fn allows(self, modality: &Modality) -> bool {
        match modality {
            Modality::Image => self.images > 0,
            Modality::Video => self.videos > 0,
            Modality::Audio => self.audios > 0,
            Modality::Text | Modality::Extension(_) => false,
        }
    }

    /// Whether images or videos may appear, the inputs a vision tower encodes.
    #[must_use]
    pub const fn vision(self) -> bool {
        self.allows(&Modality::Image) || self.allows(&Modality::Video)
    }
    /// # Errors
    /// Rejects an unbounded video limit; images may be unlimited by default.
    pub fn validate(self) -> Result<()> {
        if self.videos == usize::MAX {
            return Err(Error::invalid("video limit is unbounded"));
        }
        Ok(())
    }
    /// # Errors
    /// Rejects a request above the configured image, video or audio limit.
    pub fn check(self, modality: &Modality, count: usize) -> Result<()> {
        let limit = match modality {
            Modality::Image => self.images,
            Modality::Video => self.videos,
            Modality::Audio => self.audios,
            Modality::Text | Modality::Extension(_) => {
                return Err(Error::unsupported("unsupported media modality"));
            }
        };
        if count > limit {
            return Err(Error::new(
                infer_core::ErrorCode::Capacity,
                format!("request carries {count} {modality:?} items, limit is {limit}"),
            ));
        }
        Ok(())
    }
}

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
    ) -> Result<crate::PreparedPrompt> {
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
    ) -> Result<crate::PreparedPrompt> {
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
    ) -> Result<crate::PreparedPrompt> {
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
