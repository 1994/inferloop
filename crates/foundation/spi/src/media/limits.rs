//! Per-prompt media limits a deployment admits.
use infer_core::{Error, ErrorCode, Result};
use infer_ir::Modality;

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
                ErrorCode::Capacity,
                format!("request carries {count} {modality:?} items, limit is {limit}"),
            ));
        }
        Ok(())
    }
}
